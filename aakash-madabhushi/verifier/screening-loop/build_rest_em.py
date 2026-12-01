"""Build Kaggle scripts/notebooks for the 24-task, 2-iteration ReST-EM verifier RL pipeline."""

from __future__ import annotations

import argparse
import ast
import base64
import gzip
from hashlib import sha256
import inspect
import json
from pathlib import Path
import re

from build_control import BENCHMARK, SEED, build as build_control, embedded_jail, replace_once
from build_grpo_preflight import (
    MANIFEST, load_splits, matching_testcases, ready, report_counts,
    snapshot_inputs, testcase_fingerprint, testcase_statuses, validate_split,
)
from build_grpo_reward import (
    MODEL_REFERENCE, PILOT_WHEEL_SOURCE, PILOT_WHEELS, install_pilot_wheels,
    package_grpo_submission, verify_model_mount,
)
from build_score import FILES, REPLAY_LOCK_SHA, TASK_KEYS
from rest_em_dataset import (
    REST_EM_MIN_DISTINCT_ISSUES, REST_EM_MIN_TRAJECTORIES, REST_EM_QUOTAS,
    REST_EM_RANKING_SEED, REST_EM_TRAIN_TARGET,
)
from rest_em_train import (
    REST_EM_DPO_BETA, REST_EM_DPO_LAMBDA, REST_EM_EPOCHS, REST_EM_GRAD_ACCUM,
    REST_EM_KL_COEF, REST_EM_LORA_ALPHA, REST_EM_LORA_R, REST_EM_LR,
)


HERE = Path(__file__).resolve().parent
OWNER = 'aakashv100'
ADAPTER_NAME = 'rest_em_lora'
SERVING_MODEL = 'google/gemma-4-31b-it-qat-w4a16-ct'
PREFLIGHT_SLUG = 'gemma-verifier-rest-em-preflight'
ESTEP_ROLLOUTS_K = 4
ESTEP_TEMPERATURE = 0.6


def _load_pinned_splits_and_lock() -> tuple[dict, dict, dict, str]:
    training = json.loads(MANIFEST.read_bytes())
    screening, holdout = load_splits(training)
    lock_bytes = (FILES / 'replay-lock.json').read_bytes()
    if sha256(lock_bytes).hexdigest() != REPLAY_LOCK_SHA:
        raise ValueError('Unexpected verification replay lock')
    lock = json.loads(lock_bytes)
    if training['source_manifest_sha256'] != lock['task_source_sha256']:
        raise ValueError('Training catalog differs from the pinned replay catalog')
    return screening, holdout, lock, lock['task_source_sha256']


def _embed_modules(names: tuple[str, ...]) -> dict[str, str]:
    modules = {name: (HERE / name).read_text(encoding='utf-8') for name in names}
    for code in modules.values():
        ast.parse(code)
    return modules


async def _run_preflight_and_stage(wheels: Path) -> None:
    from dataclasses import replace
    from zipfile import ZipFile
    from adk_submission import ModelRegistry
    from swegemma import EvalConfig, SubprocessManager, load_tasks, resolve_task_snapshot_paths
    from swegemma.graph.embedding_utils import resolve_local_file_path
    from rest_em_dataset import rank_disjoint_candidates

    tasks_path = DATA / 'tasks.jsonl'
    raw = tasks_path.read_bytes()
    if sha256(raw).hexdigest() != TASK_SOURCE_SHA:
        raise ValueError('Unexpected competition task catalog')
    catalog_rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ranked = rank_disjoint_candidates(
        catalog_rows, SCREENING, HOLDOUT,
        ranking_seed=RANKING_SEED, allowed_repos=tuple(QUOTAS),
    )
    tasks_by_id = {task.instance_id: task for task in load_tasks(tasks_path)}
    config = EvalConfig(
        tasks_path=tasks_path, snapshots_dir=DATA / 'snapshots', results_dir=OUTPUT,
        submission_dir=DATA / 'sample_submission', models=ModelRegistry(),
        sandbox='subprocess', wheels_dir=DATA / 'wheels', timeout_seconds=60,
        verification_timeout_seconds=300,
    )
    manager = SubprocessManager(timeout_seconds=60)
    quotas_left = dict(QUOTAS)
    admitted = []
    outcomes = []
    digests = {}

    for record in ranked:
        repo = record['repo']
        if quotas_left.get(repo, 0) <= 0:
            if all(v <= 0 for v in quotas_left.values()):
                break
            continue
        original = tasks_by_id[record['instance_id']]
        inputs = snapshot_inputs(config.snapshots_dir, record, resolve_task_snapshot_paths, digests)
        task = replace(original, patch='', hints_text='')
        deps = DEPENDENCIES.get(repo, [])
        base = await run_case(manager, config, task, record, 'base', b'', wheels, deps)
        patch = original.patch.encode('utf-8')
        if not patch.endswith(b'\n'):
            patch += b'\n'
        reference = await run_case(manager, config, task, record, 'reference', patch, wheels, deps)
        fp = matching_testcases(OUTPUT / task.instance_id, base, reference)
        ok = fp is not None
        outcomes.append({
            **record, 'admitted': ok, 'testcases_sha256': fp,
            'base_junit': base.get('junit'), 'ref_junit': reference.get('junit'),
        })
        if ok:
            admitted.append({
                **record,
                'snapshot_head': base['snapshot_head'],
                'snapshot_tree': base['snapshot_tree'],
                'snapshot_inputs': inputs,
                'testcases_sha256': fp,
            })
            quotas_left[repo] -= 1
        write_json(OUTPUT / 'rest-em-train-admission.json', {
            'ranking_seed': RANKING_SEED, 'quotas': QUOTAS, 'target': TRAIN_TARGET,
            'source_manifest_sha256': TASK_SOURCE_SHA,
            'admitted_tasks': admitted, 'outcomes': outcomes,
        })

    if len(admitted) != TRAIN_TARGET:
        raise RuntimeError(f'Admitted {len(admitted)}/{TRAIN_TARGET} disjoint training tasks; quotas_left={quotas_left}')
    validate_split(admitted, SCREENING, HOLDOUT, catalog_rows)

    # Stage leakage-free generation-inputs.zip for the 24 admitted training tasks.
    catalog_map = {row['instance_id']: row for row in catalog_rows}
    stub = []
    bundle_files = set()
    for record in admitted:
        row = catalog_map[record['instance_id']]
        stub.append({key: row[key] for key in (*TASK_KEYS, 'problem_statement', 'hints_text')})
        bundle_files.update(
            p for p in resolve_task_snapshot_paths(DATA / 'snapshots', row['instance_id'], row['repo'])
            if p is not None
        )
        for folder, ext in (('graphs', '.json'), ('embeddings', '.npz')):
            p = Path(resolve_local_file_path(str(DATA / folder), row['repo'], ext, row['base_commit']))
            if p.is_file():
                bundle_files.add(p)
    for folder, pat in (('sample_submission', '*'), ('wheels', '*.whl')):
        bundle_files.update(p for p in (DATA / folder).rglob(pat) if p.is_file())
    bundle_files.update(p for p in (DATA / 'setup.py', DATA / 'sandbox/setup.py') if p.is_file())

    archive_path = Path('/kaggle/working/generation-inputs.zip')
    with ZipFile(archive_path, 'w') as zf:
        zf.writestr('generation-tasks.jsonl', ''.join(json.dumps(r) + '\n' for r in stub))
        for path in sorted(bundle_files):
            zf.write(path, arcname=path.relative_to(DATA).as_posix())
    with archive_path.open('rb') as handle:
        gen_sha = file_digest(handle, 'sha256').hexdigest()

    admission = {
        'ranking_seed': RANKING_SEED,
        'quotas': QUOTAS,
        'target': TRAIN_TARGET,
        'source_manifest_sha256': TASK_SOURCE_SHA,
        'generation_inputs_sha256': gen_sha,
        'admitted_tasks': admitted,
        'outcomes': outcomes,
    }
    write_json(OUTPUT / 'rest-em-train-admission.json', admission)
    print(json.dumps({'admitted': len(admitted), 'generation_inputs_sha256': gen_sha}), flush=True)


def build_preflight(destination: Path) -> str:
    """Build 0-GPU CPU Kaggle script to admit 24 disjoint training tasks and stage generation-inputs.zip."""
    screening, holdout, lock, task_sha = _load_pinned_splits_and_lock()
    modules = _embed_modules((
        'build_control.py', 'build_grpo_preflight.py', 'build_grpo_reward.py',
        'build_score.py', 'rest_em_dataset.py',
    ))
    inherited = (FILES / 'replay.py').read_text(encoding='utf-8')
    imports = inherited.split('def unpack_inputs(', 1)[0].replace(
        'from hashlib import sha256', 'from hashlib import file_digest, sha256',
    ).replace('from tempfile import TemporaryDirectory', 'from tempfile import TemporaryDirectory, mkdtemp')
    runner = inherited[inherited.index('def install_harness('):inherited.index('async def replay(')]
    constants = {
        'TASK_KEYS': TASK_KEYS,
        'TASK_SOURCE_SHA': task_sha,
        'RANKING_SEED': REST_EM_RANKING_SEED,
        'QUOTAS': REST_EM_QUOTAS,
        'TRAIN_TARGET': REST_EM_TRAIN_TARGET,
        'SCREENING': screening,
        'HOLDOUT': holdout,
        'TEST_WHEELS': lock['test_wheels'],
        'DEPENDENCIES': lock['dependencies'],
    }
    values = '\n'.join(f'{k} = {v!r}' for k, v in constants.items())
    helpers = '\n\n'.join(inspect.getsource(fn) for fn in (
        validate_split, ready, testcase_statuses, testcase_fingerprint, report_counts,
        matching_testcases, snapshot_inputs, _run_preflight_and_stage,
    ))
    script = f"""{imports}
{values}

{runner}

{helpers}

os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
OUTPUT.mkdir(parents=True, exist_ok=True)
install_harness()
mod_dir = Path(mkdtemp(prefix='rest-em-preflight-mods-'))
for name, code in {modules!r}.items():
    (mod_dir / name).write_text(code, encoding='utf-8')
sys.path.insert(0, str(mod_dir))

roots = [INPUT / 'datasets' / 'aakashv100' / INPUT_SLUG, INPUT / INPUT_SLUG]
source = next(path for path in roots if path.is_dir())
with TemporaryDirectory(prefix='rest-em-wheels-') as directory:
    archive = source / 'replay-inputs.zip'
    if archive.is_file():
        if sha256(archive.read_bytes()).hexdigest() != BUNDLE_SHA:
            raise ValueError('Unexpected wheel bundle')
        with ZipFile(archive) as bundle:
            for name in TEST_WHEELS:
                bundle.extract('wheels/' + name, directory)
        source = Path(directory)
    wheels = source / 'wheels'
    for name, digest in TEST_WHEELS.items():
        if sha256((wheels / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected test wheel {{name}}')
    asyncio.run(_run_preflight_and_stage(wheels))
"""
    ast.parse(script)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    code_file = 'rest-em-preflight.py'
    (destination / code_file).write_text(script, encoding='utf-8')
    metadata = json.loads((FILES / 'kernel-metadata.json').read_bytes())
    metadata.update(
        id=f'{OWNER}/{PREFLIGHT_SLUG}',
        title='Gemma Verifier ReST-EM 24-Task Preflight',
        code_file=code_file,
    )
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    return sha256(script.encode('utf-8')).hexdigest()


async def _collect_e_step(evaluator, tasks, output, round_num, k_rollouts, base_seed):
    import json
    from pathlib import Path
    import re
    import time
    from hashlib import sha256
    from swegemma import resolve_task_snapshot_paths
    from swegemma.harness.agent_runner import run_agent_sandbox
    from swegemma.harness.verification import save_trace_artifact
    from jail_manager import JailContext
    from jail_runtime import runtime_fingerprint

    rows = []
    config = evaluator.config
    sampling_path = Path(config.submission_dir) / 'configs' / 'sampling.yaml'
    runtime_before = runtime_fingerprint(evaluator.docker.runtime)
    total_runs = len(tasks) * k_rollouts
    run_idx = 0
    for task in tasks:
        assert not task.patch and not task.test_patch
        assert not task.FAIL_TO_PASS and not task.PASS_TO_PASS
        snapshot, base, patch_path = resolve_task_snapshot_paths(
            config.snapshots_dir, task.instance_id, task.repo,
        )
        if not snapshot.is_file():
            raise RuntimeError(f'Missing snapshot for {task.instance_id}')
        for attempt in range(1, k_rollouts + 1):
            run_idx += 1
            seed_val = base_seed + 100 * (round_num - 1) + attempt
            if sampling_path.is_file():
                s_text = sampling_path.read_text(encoding='utf-8')
                if re.search(r'^seed:\s*\d+', s_text, flags=re.MULTILINE):
                    s_text = re.sub(r'^seed:\s*\d+', f'seed: {seed_val}', s_text, count=1, flags=re.MULTILINE)
                else:
                    s_text = s_text.rstrip('\n') + f'\nseed: {seed_val}\n'
                sampling_path.write_text(s_text, encoding='utf-8')
            print(f'[{run_idx}/{total_runs}] R{round_num} {task.instance_id} k={attempt} seed={seed_val}', flush=True)
            context = JailContext(
                docker_manager=evaluator.docker, container_id='',
                problem_statement=task.problem_statement, hints_text=task.hints_text,
                task=task, repo=task.repo, graph_dir=config.graph_dir,
                embeddings_dir=config.embeddings_dir, budget=config.budget, harness=config.harness,
            )
            started = time.perf_counter()
            candidate, error, trace = await run_agent_sandbox(
                evaluator.docker, config, task, snapshot, base_snapshot_path=base,
                patch_path=patch_path, task_index=run_idx, total_tasks=total_runs, context=context,
            )
            seconds = time.perf_counter() - started
            payload = candidate.encode('utf-8') if candidate and candidate.strip() else b''
            folder = output / task.instance_id
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f'a{attempt}.diff').write_bytes(payload)
            save_trace_artifact(trace, output, f'{task.instance_id}_k{attempt}')
            source = None
            if payload:
                source = 'submitted' if context.patch_submitted else 'recovered_at_deadline'
            row = {
                'round': round_num,
                'attempt': attempt,
                'seed': seed_val,
                'instance_id': task.instance_id,
                'repo': task.repo,
                'base_commit': task.base_commit,
                'patch_sha256': sha256(payload).hexdigest() if payload else None,
                'source': source,
                'timed_out': bool(error and 'session timeout' in error.lower()),
                'stop_reason': error or ('patch submitted' if context.patch_submitted else 'completed'),
                'tool_calls': context.tool_calls_used,
                'agent_seconds': context.agent_elapsed_seconds,
                'total_seconds': seconds,
            }
            rows.append(row)
            (folder / f'generation-k{attempt}.json').write_text(json.dumps(row, indent=2) + '\n')
            (output / 'e-step-metrics.json').write_text(json.dumps(rows, indent=2) + '\n')
            print(json.dumps(row), flush=True)
    if runtime_fingerprint(evaluator.docker.runtime) != runtime_before:
        raise RuntimeError('Shared jailed runtime changed during E-step')


def build_e_step(
    destination: Path,
    inputs_ref: str,
    inputs_sha: str,
    *,
    round_num: int = 1,
    k_rollouts: int = ESTEP_ROLLOUTS_K,
    adapter_ref: str | None = None,
    adapter_weights_sha256: str | None = None,
    lora_r: int = REST_EM_LORA_R,
    lora_alpha: int = REST_EM_LORA_ALPHA,
) -> str:
    """Build GPU vLLM multi-turn ADK E-step notebook (Round 1 from pi_0; Round 2 from pi_1 adapter)."""
    if round_num not in (1, 2):
        raise ValueError('round_num must be 1 or 2')
    if k_rollouts < 1:
        raise ValueError('k_rollouts must be >= 1')
    if round_num == 2 and (not adapter_ref or not adapter_weights_sha256):
        raise ValueError('Round 2 E-step requires --adapter-ref and --adapter-weights-sha256 from Round 1 M-step')

    destination = Path(destination)
    build_control(destination, inputs_ref, inputs_sha)
    old = destination / 'gemma-verifier-screening-control.ipynb'
    notebook = json.loads(old.read_bytes())

    def update(index: int, code: str) -> None:
        ast.parse(code)
        notebook['cells'][index]['source'] = code.splitlines(keepends=True)

    # Cell 5: use the dynamically staged 24 disjoint training tasks + E-step sampling (temp=0.6, think=2048).
    cell5 = ''.join(notebook['cells'][5]['source'])
    cell5 = replace_once(
        cell5,
        'assert tuple(tasks_by_id) == RUN_IDS\nSAMPLE_TASKS = [tasks_by_id[issue] for issue in RUN_IDS]',
        f'assert len(tasks) == {REST_EM_TRAIN_TARGET}, len(tasks)\n'
        'RUN_IDS = tuple(task.instance_id for task in tasks)\n'
        'SAMPLE_TASKS = list(tasks)',
    )
    cell5 = replace_once(
        cell5,
        'assert len(BENCHMARK) == 24 and PILOT.keys().isdisjoint(BENCHMARK)',
        f'assert len(tasks) == {REST_EM_TRAIN_TARGET} and PILOT.keys().isdisjoint(tasks_by_id) and BENCHMARK.keys().isdisjoint(tasks_by_id)',
    )
    cell5 = replace_once(
        cell5,
        'assert all(tasks_by_id[issue].base_commit == sha for issue, sha in BENCHMARK.items())',
        'assert len({(t.repo, t.base_commit) for t in tasks}) == len(tasks)',
    )
    sampling_patch = (
        f"sampling_text = sampling_file.read_text(encoding='utf-8')\n"
        f"sampling_text = re.sub(r'^temperature:\\s*[0-9.]+', 'temperature: {ESTEP_TEMPERATURE}', sampling_text, count=1, flags=re.MULTILINE)\n"
        f"sampling_text = re.sub(r'^max_output_tokens:\\s*\\d+', 'max_output_tokens: 8192', sampling_text, count=1, flags=re.MULTILINE)\n"
        f"sampling_text = re.sub(r'^(\\s+thinking_budget:\\s*)\\d+', r'\\g<1>2048', sampling_text, count=1, flags=re.MULTILINE)\n"
        f"sampling_file.write_text(sampling_text, encoding='utf-8')\n"
    )
    cell5 = replace_once(cell5, "with sampling_file.open('a', encoding='utf-8') as config_file:",
                         sampling_patch + "with sampling_file.open('a', encoding='utf-8') as config_file:")

    if adapter_ref is not None:
        owner_a, slug_a, _ = adapter_ref.split('/')
        serving_cfg = {
            'r': lora_r, 'lora_alpha': lora_alpha, 'lora_dropout': 0.0, 'bias': 'none',
            'peft_type': 'LORA', 'task_type': 'CAUSAL_LM',
            'target_modules': ['q_proj', 'o_proj'], 'inference_mode': True,
            'base_model_name_or_path': SERVING_MODEL,
        }
        install_adapter = f"""
adapter_mount = next(path for path in (
    Path('/kaggle/input/notebooks/{owner_a}/{slug_a}'),
    Path('/kaggle/input/{slug_a}'),
) if (path / 'results/training/adapter/adapter_model.safetensors').is_file())
weights = adapter_mount / 'results/training/adapter/adapter_model.safetensors'
assert hashlib.sha256(weights.read_bytes()).hexdigest() == {adapter_weights_sha256!r}
candidate_adapter = AGENT_DIR / 'adapters' / {ADAPTER_NAME!r}
candidate_adapter.mkdir(parents=True)
shutil.copyfile(weights, candidate_adapter / weights.name)
(candidate_adapter / 'adapter_config.json').write_text(json.dumps({serving_cfg!r}, indent=2) + '\\n')
with (AGENT_DIR / 'agent.yaml').open('a', encoding='utf-8') as main_cfg:
    main_cfg.write('\\nadapter: {ADAPTER_NAME}\\n')
"""
        cell5 = replace_once(cell5, "shutil.rmtree(AGENT_DIR / 'adapters')\n",
                             "shutil.rmtree(AGENT_DIR / 'adapters')\n" + install_adapter)
        cell10 = replace_once(''.join(notebook['cells'][10]['source']), 'assert not adapter_map',
                              f'assert set(adapter_map) == {{{ADAPTER_NAME!r}}}')
        cell10 += f"""
import requests
endpoint = server_instance.base_url
headers = {{'Authorization': 'Bearer ' + INFERENCE_API_KEY}}
ids = {{row['id'] for row in requests.get(endpoint + '/models', headers=headers, timeout=30).json()['data']}}
assert {ADAPTER_NAME!r} in ids and len(ids) == 2, ids
base_id, = ids - {{{ADAPTER_NAME!r}}}
def _probe(name):
    r = requests.post(endpoint + '/completions', headers=headers, timeout=90, json={{
        'model': name, 'prompt': 'def clamp(value, lower, upper):\\n    ',
        'max_tokens': 1, 'temperature': 0, 'logprobs': 5,
    }})
    r.raise_for_status()
    return r.json()['choices'][0]['logprobs']['top_logprobs'][0]
b_sc, a_sc = _probe(base_id), _probe({ADAPTER_NAME!r})
delta = max((abs(b_sc[t] - a_sc[t]) for t in (b_sc.keys() & a_sc.keys())), default=0.0)
assert (b_sc.keys() != a_sc.keys()) or delta > 1e-5, 'ReST-EM adapter did not alter token scores'
(RESULTS / 'rest-em-adapter-probe.json').write_text(json.dumps({{'delta': delta, 'changed': True}}, indent=2) + '\\n')
"""
        update(10, cell10)

    update(5, cell5)
    cell12 = (
        ''.join(notebook['cells'][12]['source']).split('async def collect(', 1)[0]
        + inspect.getsource(_collect_e_step)
        + '\n\nfrom types import SimpleNamespace\n'
        + 'assert eval_config.harness.command_timeout_seconds == manager.timeout_seconds\n'
        + 'evaluator = SimpleNamespace(config=eval_config, docker=manager)\n'
        + f'run_sync(_collect_e_step, evaluator, SAMPLE_TASKS, RESULTS, {round_num}, {k_rollouts}, {SEED})\n'
    )
    update(12, cell12)

    slug = f'gemma-verifier-rest-em-estep-r{round_num}'
    path = destination / f'{slug}.ipynb'
    path.write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8')
    old.unlink()
    meta_path = destination / 'kernel-metadata.json'
    meta = json.loads(meta_path.read_bytes())
    meta.update(id=f'{OWNER}/{slug}', title=slug.replace('-', ' ').title(), code_file=path.name)
    if adapter_ref is not None:
        meta['kernel_sources'].append(adapter_ref)
    meta_path.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    return sha256(path.read_bytes()).hexdigest()


async def _verify_e_step_and_freeze(wheels: Path) -> None:
    from dataclasses import replace
    from adk_submission import ModelRegistry
    from swegemma import EvalConfig, SubprocessManager, load_tasks
    from rest_em_dataset import (
        build_verified_rest_em_dataset, load_frozen_dataset, write_frozen_dataset,
    )

    def _locate(ref: str, rel: str) -> Path:
        owner, slug, _ = ref.split('/')
        for root in (INPUT / 'notebooks' / owner / slug, INPUT / slug):
            cand = root / rel
            if cand.exists():
                return cand
        raise FileNotFoundError(f'Missing {rel} in mounted kernel {ref}')

    admission = json.loads(_locate(PREFLIGHT_REF, 'results/rest-em-train-admission.json').read_bytes())
    admitted_by_id = {r['instance_id']: r for r in admission['admitted_tasks']}
    estep_dir = _locate(ESTEP_REF, 'results/e-step-metrics.json').parent
    estep_rows = json.loads((estep_dir / 'e-step-metrics.json').read_bytes())

    prior_trajectories = None
    if PRIOR_VERIFY_REF is not None:
        prior_manifest_path = _locate(PRIOR_VERIFY_REF, f'results/rest-em-r{ROUND_NUM - 1}-manifest.json')
        _, prior_trajectories, _ = load_frozen_dataset(prior_manifest_path)

    tasks_path = DATA / 'tasks.jsonl'
    if sha256(tasks_path.read_bytes()).hexdigest() != TASK_SOURCE_SHA:
        raise ValueError('Unexpected competition task catalog')
    tasks = {t.instance_id: t for t in load_tasks(tasks_path)}
    config = EvalConfig(
        tasks_path=tasks_path, snapshots_dir=DATA / 'snapshots', results_dir=OUTPUT,
        submission_dir=DATA / 'sample_submission', models=ModelRegistry(),
        sandbox='subprocess', wheels_dir=DATA / 'wheels', timeout_seconds=60,
        verification_timeout_seconds=300,
    )
    manager = SubprocessManager(timeout_seconds=60)
    rollout_records = []
    for row in estep_rows:
        issue = row['instance_id']
        attempt = int(row['attempt'])
        admitted = admitted_by_id[issue]
        diff_path = estep_dir / issue / f'a{attempt}.diff'
        diff_bytes = diff_path.read_bytes() if diff_path.is_file() else b''
        digest = sha256(diff_bytes).hexdigest() if diff_bytes else None
        if digest != row['patch_sha256']:
            raise ValueError(f'{issue} k={attempt}: diff SHA mismatch')
        trace_path = estep_dir / 'traces' / f'trace_{issue}_k{attempt}.json'
        trace = json.loads(trace_path.read_text(encoding='utf-8')) if trace_path.is_file() else {}

        if not diff_bytes:
            label, binary = 'empty', 0
        else:
            task = replace(tasks[issue], patch='', hints_text='')
            replay = await run_case(
                manager, config, task, admitted, f'r{ROUND_NUM}_k{attempt}', diff_bytes,
                wheels, DEPENDENCIES.get(task.repo, []),
            )
            junit_path = OUTPUT / issue / f'r{ROUND_NUM}_k{attempt}' / 'junit.xml'
            if replay.get('strict_apply_exit_code') not in (0, None):
                label, binary = 'apply_fail', 0
            elif replay.get('error') or not junit_path.is_file():
                label, binary = 'runner_error', None
            else:
                tests = testcase_statuses(junit_path)
                counts = report_counts(tests)
                if testcase_fingerprint(tests) != admitted['testcases_sha256'] or counts['errors'] or counts['tests'] == counts['skipped']:
                    label, binary = 'runner_error', None
                elif replay.get('resolved') and replay.get('test_exit_code') == 0 and not counts['failures']:
                    label, binary = 'solved', 1
                elif not replay.get('resolved') and replay.get('test_exit_code') == 1 and counts['failures']:
                    label, binary = 'assertion_fail', 0
                else:
                    label, binary = 'runner_error', None

        rollout_records.append({
            'instance_id': issue,
            'repo': row['repo'],
            'base_commit': row['base_commit'],
            'round': ROUND_NUM,
            'attempt': attempt,
            'label': label,
            'binary_reward': binary,
            'diff': diff_bytes.decode('utf-8', errors='replace'),
            'source': row.get('source'),
            'tool_calls': row.get('tool_calls', 0),
            'trace': trace,
        })

    dataset = build_verified_rest_em_dataset(
        rollout_records,
        prior_trajectories=prior_trajectories,
        min_distinct_issues=MIN_DISTINCT_ISSUES,
        min_trajectories=MIN_TRAJECTORIES,
    )
    manifest = write_frozen_dataset(dataset, OUTPUT, ROUND_NUM)
    print(json.dumps(manifest, indent=2), flush=True)


def build_verify(
    destination: Path,
    preflight_ref: str,
    estep_ref: str,
    *,
    round_num: int = 1,
    prior_verify_ref: str | None = None,
) -> str:
    """Build 0-GPU CPU jailed verifier script that scores E-step rollouts and freezes ReST-EM JSONL."""
    if round_num not in (1, 2):
        raise ValueError('round_num must be 1 or 2')
    if round_num == 2 and not prior_verify_ref:
        raise ValueError('Round 2 verify requires --prior-verify-ref to pool Round 1 U Round 2 trajectories')
    _, _, lock, task_sha = _load_pinned_splits_and_lock()
    modules = _embed_modules((
        'build_control.py', 'build_grpo_preflight.py', 'build_grpo_reward.py',
        'build_score.py', 'rest_em_dataset.py',
    ))
    inherited = (FILES / 'replay.py').read_text(encoding='utf-8')
    imports = inherited.split('def unpack_inputs(', 1)[0].replace(
        'from tempfile import TemporaryDirectory', 'from tempfile import TemporaryDirectory, mkdtemp',
    )
    runner = inherited[inherited.index('def install_harness('):inherited.index('async def replay(')]
    constants = {
        'TASK_SOURCE_SHA': task_sha,
        'PREFLIGHT_REF': preflight_ref,
        'ESTEP_REF': estep_ref,
        'PRIOR_VERIFY_REF': prior_verify_ref,
        'ROUND_NUM': round_num,
        'MIN_DISTINCT_ISSUES': REST_EM_MIN_DISTINCT_ISSUES,
        'MIN_TRAJECTORIES': REST_EM_MIN_TRAJECTORIES,
        'TEST_WHEELS': lock['test_wheels'],
        'DEPENDENCIES': lock['dependencies'],
    }
    values = '\n'.join(f'{k} = {v!r}' for k, v in constants.items())
    helpers = '\n\n'.join(inspect.getsource(fn) for fn in (
        testcase_statuses, testcase_fingerprint, report_counts, _verify_e_step_and_freeze,
    ))
    script = f"""{imports}
{values}

{runner}

{helpers}

os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
OUTPUT.mkdir(parents=True, exist_ok=True)
install_harness()
mod_dir = Path(mkdtemp(prefix='rest-em-verify-mods-'))
for name, code in {modules!r}.items():
    (mod_dir / name).write_text(code, encoding='utf-8')
sys.path.insert(0, str(mod_dir))

roots = [INPUT / 'datasets' / 'aakashv100' / INPUT_SLUG, INPUT / INPUT_SLUG]
source = next(path for path in roots if path.is_dir())
with TemporaryDirectory(prefix='rest-em-verify-wheels-') as directory:
    archive = source / 'replay-inputs.zip'
    if archive.is_file():
        if sha256(archive.read_bytes()).hexdigest() != BUNDLE_SHA:
            raise ValueError('Unexpected wheel bundle')
        with ZipFile(archive) as bundle:
            for name in TEST_WHEELS:
                bundle.extract('wheels/' + name, directory)
        source = Path(directory)
    wheels = source / 'wheels'
    for name, digest in TEST_WHEELS.items():
        if sha256((wheels / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected test wheel {{name}}')
    asyncio.run(_verify_e_step_and_freeze(wheels))
"""
    ast.parse(script)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    slug = f'gemma-verifier-rest-em-verify-r{round_num}'
    code_file = f'rest-em-verify-r{round_num}.py'
    (destination / code_file).write_text(script, encoding='utf-8')
    metadata = json.loads((FILES / 'kernel-metadata.json').read_bytes())
    kernel_sources = [preflight_ref, estep_ref]
    if prior_verify_ref:
        kernel_sources.append(prior_verify_ref)
    metadata.update(
        id=f'{OWNER}/{slug}',
        title=slug.replace('-', ' ').title(),
        code_file=code_file,
        kernel_sources=kernel_sources,
    )
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    return sha256(script.encode('utf-8')).hexdigest()


def build_m_step(
    destination: Path,
    verify_ref: str,
    *,
    round_num: int = 1,
    dpo_lambda: float | None = None,
    lora_r: int = REST_EM_LORA_R,
    lora_alpha: int = REST_EM_LORA_ALPHA,
    learning_rate: float = REST_EM_LR,
    kl_coef: float = REST_EM_KL_COEF,
    epochs: int = REST_EM_EPOCHS,
    grad_accum_steps: int = REST_EM_GRAD_ACCUM,
) -> str:
    """Build GPU 4xL4 NF4 ReST-EM M-step trainer script (fresh LoRA from pi_0 + submission.zip)."""
    if round_num not in (1, 2):
        raise ValueError('round_num must be 1 or 2')
    eff_dpo_lambda = (REST_EM_DPO_LAMBDA if round_num == 2 else 0.0) if dpo_lambda is None else float(dpo_lambda)
    readiness = json.loads((HERE / 'grpo-pilot-readiness.json').read_bytes())
    mount = readiness['kaggle_model_mount']
    modules = _embed_modules((
        'build_control.py', 'build_grpo_preflight.py', 'build_grpo_reward.py', 'build_score.py',
        'grpo_group.py', 'grpo_pilot.py', 'rest_em_dataset.py', 'rest_em_train.py',
    ))
    inherited = (FILES / 'replay.py').read_text(encoding='utf-8')
    imports = inherited.split('def unpack_inputs(', 1)[0].replace(
        'from hashlib import sha256', 'from hashlib import file_digest, sha256',
    ).replace('from tempfile import TemporaryDirectory', 'from tempfile import TemporaryDirectory, mkdtemp')
    install = inherited[inherited.index('def install_harness('):inherited.index('def junit_totals(')]
    helpers = '\n\n'.join(inspect.getsource(fn) for fn in (
        install_pilot_wheels, verify_model_mount, package_grpo_submission,
    ))
    owner_v, slug_v, _ = verify_ref.split('/')
    script = f"""{imports}
{install}
{helpers}

os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
install_harness()
install_pilot_wheels(INPUT, {PILOT_WHEEL_SOURCE!r}, {PILOT_WHEELS!r})
mod_dir = Path(mkdtemp(prefix='rest-em-mstep-mods-'))
for name, code in {modules!r}.items():
    (mod_dir / name).write_text(code, encoding='utf-8')
sys.path.insert(0, str(mod_dir))

from rest_em_train import run_rest_em_m_step

OUTPUT.mkdir(parents=True, exist_ok=True)
manifest_path = next(
    root / 'results' / 'rest-em-r{round_num}-manifest.json'
    for root in (INPUT / 'notebooks' / {owner_v!r} / {slug_v!r}, INPUT / {slug_v!r})
    if (root / 'results' / 'rest-em-r{round_num}-manifest.json').is_file()
)
checkpoint = verify_model_mount({mount!r})
evidence = run_rest_em_m_step(
    checkpoint, {mount['reference']!r}, manifest_path, OUTPUT / 'training',
    round_num={round_num}, lora_r={lora_r}, lora_alpha={lora_alpha},
    learning_rate={learning_rate}, epochs={epochs}, grad_accum_steps={grad_accum_steps},
    kl_coef={kl_coef}, dpo_lambda={eff_dpo_lambda}, dpo_beta={REST_EM_DPO_BETA},
)
submission_info = None
if evidence['status'] == 'trained':
    submission_info = package_grpo_submission(
        DATA / 'sample_submission', OUTPUT / 'training' / 'adapter', OUTPUT.parent / 'submission.zip',
    )
    (OUTPUT / 'rest-em-submission.json').write_text(json.dumps(submission_info, indent=2) + '\\n')
print(json.dumps({{'status': evidence['status'], 'gate1': evidence['gate1'], 'submission': submission_info}}), flush=True)
"""
    ast.parse(script)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    slug = f'gemma-verifier-rest-em-mstep-r{round_num}'
    code_file = f'rest-em-mstep-r{round_num}.py'
    (destination / code_file).write_text(script, encoding='utf-8')
    metadata = json.loads((FILES / 'kernel-metadata.json').read_bytes())
    metadata.update(
        id=f'{OWNER}/{slug}',
        title=slug.replace('-', ' ').title(),
        code_file=code_file,
        enable_gpu=True,
        machine_shape='NvidiaL4',
        model_sources=[MODEL_REFERENCE],
        kernel_sources=[verify_ref],
    )
    metadata['dataset_sources'].append(PILOT_WHEEL_SOURCE)
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    return sha256(script.encode('utf-8')).hexdigest()


def build_colab_m_step(
    destination: Path,
    dataset_dir: Path,
    *,
    round_num: int = 1,
    dpo_lambda: float | None = None,
    lora_r: int = REST_EM_LORA_R,
    lora_alpha: int = REST_EM_LORA_ALPHA,
    learning_rate: float = REST_EM_LR,
    kl_coef: float = REST_EM_KL_COEF,
    epochs: int = REST_EM_EPOCHS,
    grad_accum_steps: int = REST_EM_GRAD_ACCUM,
    max_seq_len: int = 4096,
    truncation: str = 'head',
) -> str:
    """Build a self-contained Google Colab (A100 40GB/80GB) notebook for ReST-EM M-step training."""
    if round_num not in (1, 2):
        raise ValueError('round_num must be 1 or 2')
    eff_dpo_lambda = (REST_EM_DPO_LAMBDA if round_num == 2 else 0.0) if dpo_lambda is None else float(dpo_lambda)

    dataset_dir = Path(dataset_dir).resolve(strict=True)
    manifest_name = f'rest-em-r{round_num}-manifest.json'
    manifest_bytes = (dataset_dir / manifest_name).read_bytes()
    manifest = json.loads(manifest_bytes)
    if not manifest.get('gate0', {}).get('passed'):
        raise ValueError(f"Gate 0 failed in {manifest_name}: {manifest.get('gate0')}")

    dataset_name = manifest['dataset_file']
    dpo_name = manifest['dpo_pairs_file']
    dataset_bytes = (dataset_dir / dataset_name).read_bytes()
    dpo_bytes = (dataset_dir / dpo_name).read_bytes()
    if sha256(dataset_bytes).hexdigest() != manifest['dataset_sha256']:
        raise ValueError(f'{dataset_name} sha256 does not match manifest')
    if sha256(dpo_bytes).hexdigest() != manifest['dpo_pairs_sha256']:
        raise ValueError(f'{dpo_name} sha256 does not match manifest')

    readiness = json.loads((HERE / 'grpo-pilot-readiness.json').read_bytes())
    mount = readiness['kaggle_model_mount']
    kagglehub_handle = 'google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2'
    modules = _embed_modules((
        'build_control.py', 'build_grpo_preflight.py', 'build_grpo_reward.py', 'build_score.py',
        'grpo_group.py', 'grpo_pilot.py', 'rest_em_dataset.py', 'rest_em_train.py',
    ))

    def _pack_b64_gz(blob: bytes) -> str:
        return base64.b64encode(gzip.compress(blob, compresslevel=9)).decode('ascii')

    embedded_data = {
        manifest_name: _pack_b64_gz(manifest_bytes),
        dataset_name: _pack_b64_gz(dataset_bytes),
        dpo_name: _pack_b64_gz(dpo_bytes),
    }
    embedded_mods_b64 = _pack_b64_gz(json.dumps(modules).encode('utf-8'))

    md_intro = (
        f"# Gemma 4 31B — ReST-EM Round {round_num} M-Step (Colab A100)\n\n"
        "Self-contained, bit-identical mirror of Kaggle `gemma-verifier-rest-em-mstep-r"
        f"{round_num}` v6 (`max_seq_len={max_seq_len}`, `r={lora_r}`, `alpha={lora_alpha}`, "
        f"`lr={learning_rate}`, `kl_coef={kl_coef}`, `epochs={epochs}`, `grad_accum={grad_accum_steps}`).\n\n"
        "### Before Running\n"
        "1. Select **Runtime → Change runtime type → A100 GPU** (40GB or 80GB; expected peak ~30 GiB VRAM, ~12–18 min total).\n"
        "2. Add Kaggle credentials in **Colab Secrets** (`KAGGLE_USERNAME` and `KAGGLE_KEY`) — or upload `kaggle.json` when Cell 2 prompts.\n"
        "3. Click **Runtime → Run all**. Cell 5 downloads `rest-em-mstep-r"
        f"{round_num}-colab-output.tar.gz` (~65 MB) containing the trained LoRA adapter + Gate 1 evidence.\n"
        "4. *(Optional)* Set `UPLOAD_TO_KAGGLE_DATASET = True` in Cell 6 to publish the adapter directly as a private Kaggle dataset for Screening."
    )

    cell_env = """import os, shutil, subprocess, sys

os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# Install exact Kaggle-pinned training stack BEFORE importing torch/transformers.
PKGS = [
    'transformers==5.5.4',
    'bitsandbytes==0.49.2',
    'peft==0.19.1',
    'accelerate==1.13.0',
    'kagglehub>=0.3.0',
    'safetensors>=0.4.3',
    'kaggle>=1.6.17',
    'six>=1.16.0',
]
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *PKGS], check=True)

import torch
assert torch.cuda.is_available(), 'CUDA GPU required — switch Colab runtime to A100 GPU.'
free_b, total_b = torch.cuda.mem_get_info(0)
cap = torch.cuda.get_device_capability(0)
disk_free_gib = shutil.disk_usage('/content').free / (1024 ** 3)
print({
    'gpu': torch.cuda.get_device_name(0),
    'free_gib': round(free_b / (1024 ** 3), 2),
    'total_gib': round(total_b / (1024 ** 3), 2),
    'bf16': cap[0] >= 8,
    'disk_free_gib': round(disk_free_gib, 1),
})
assert cap[0] >= 8 and free_b >= 28 * (1024 ** 3), 'Need >= 28 GiB free BF16 GPU (Colab A100 40GB or 80GB).'
assert disk_free_gib >= 80.0, f'Need >= 80 GiB free disk for Gemma 4 31B weights; found {disk_free_gib:.1f} GiB.'
"""

    cell_model = f"""import json, os
from hashlib import file_digest
from pathlib import Path

# 1. Authenticate with Kaggle via Colab Secrets, existing ~/.kaggle/kaggle.json, or file upload.
kaggle_json = Path.home() / '.kaggle' / 'kaggle.json'
if not (os.environ.get('KAGGLE_USERNAME') and os.environ.get('KAGGLE_KEY')) and not kaggle_json.is_file():
    try:
        from google.colab import userdata
        u = userdata.get('KAGGLE_USERNAME')
        k = userdata.get('KAGGLE_KEY')
        if u and k:
            os.environ['KAGGLE_USERNAME'] = u.strip()
            os.environ['KAGGLE_KEY'] = k.strip()
    except Exception:
        pass

if not (os.environ.get('KAGGLE_USERNAME') and os.environ.get('KAGGLE_KEY')) and not kaggle_json.is_file():
    from google.colab import files
    print('Upload your kaggle.json (or set KAGGLE_USERNAME / KAGGLE_KEY in Colab Secrets):')
    uploaded = files.upload()
    assert 'kaggle.json' in uploaded, 'Expected kaggle.json upload.'
    kaggle_json.parent.mkdir(parents=True, exist_ok=True)
    kaggle_json.write_bytes(uploaded['kaggle.json'])
    kaggle_json.chmod(0o600)

if os.environ.get('KAGGLE_USERNAME') and os.environ.get('KAGGLE_KEY') and not kaggle_json.is_file():
    kaggle_json.parent.mkdir(parents=True, exist_ok=True)
    kaggle_json.write_text(json.dumps({{'username': os.environ['KAGGLE_USERNAME'], 'key': os.environ['KAGGLE_KEY']}}))
    kaggle_json.chmod(0o600)

import kagglehub

MODEL_HANDLE = {kagglehub_handle!r}
MODEL_REFERENCE = {mount['reference']!r}
PINNED_FILES = {mount['files']!r}
PINNED_SHARDS = {mount['weight_shards']!r}

checkpoint_dir = Path(kagglehub.model_download(MODEL_HANDLE)).resolve(strict=True)
print('Downloaded checkpoint:', checkpoint_dir)

# Verify exact parity with the pinned Kaggle competition model mount.
for fname, info in PINNED_FILES.items():
    fpath = checkpoint_dir / fname
    assert fpath.is_file(), f'Missing pinned model file: {{fname}}'
    with fpath.open('rb') as handle:
        got = file_digest(handle, 'sha256').hexdigest()
    assert got == info['sha256'], f'SHA256 mismatch on {{fname}}: {{got}} != {{info["sha256"]}}'

for shard, expected_size in PINNED_SHARDS.items():
    spath = checkpoint_dir / shard
    assert spath.is_file() and spath.stat().st_size == expected_size, f'Unexpected weight shard {{shard}}'

print('Pinned Gemma 4 31B checkpoint verified OK (all config/tokenizer SHA256s + shard byte sizes match Kaggle).')
"""

    cell_unpack = f"""import base64, gzip, json, sys
from hashlib import sha256
from pathlib import Path

WORK_DIR = Path('/content/rest_em_work')
MOD_DIR = WORK_DIR / 'modules'
DATA_DIR = WORK_DIR / 'data'
OUT_DIR = WORK_DIR / 'output'
for d in (MOD_DIR, DATA_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

EMBEDDED_MODS_B64 = {embedded_mods_b64!r}
mods = json.loads(gzip.decompress(base64.b64decode(EMBEDDED_MODS_B64)).decode('utf-8'))
for name, src in mods.items():
    (MOD_DIR / name).write_text(src, encoding='utf-8')
if str(MOD_DIR) not in sys.path:
    sys.path.insert(0, str(MOD_DIR))

EMBEDDED_DATA = {embedded_data!r}
for fname, b64 in EMBEDDED_DATA.items():
    (DATA_DIR / fname).write_bytes(gzip.decompress(base64.b64decode(b64)))

MANIFEST_PATH = DATA_DIR / {manifest_name!r}
manifest = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
assert sha256((DATA_DIR / manifest['dataset_file']).read_bytes()).hexdigest() == manifest['dataset_sha256']
assert sha256((DATA_DIR / manifest['dpo_pairs_file']).read_bytes()).hexdigest() == manifest['dpo_pairs_sha256']
assert manifest['gate0']['passed'] is True
print({{
    'round': manifest['round'],
    'distinct_solved_issues': manifest['num_distinct_solved_issues'],
    'trajectories': manifest['num_trajectories'],
    'dpo_pairs': manifest['num_dpo_pairs'],
    'dataset_sha256': manifest['dataset_sha256'],
}})
"""

    cell_train = f"""import json
from rest_em_train import run_rest_em_m_step

# Keep 4096 for exact 1:1 parity with Kaggle M-Step v6 (fits A100 40GB ~30 GiB peak).
# On A100 80GB you may optionally raise MAX_SEQ_LEN to 6144.
MAX_SEQ_LEN = {max_seq_len}

evidence = run_rest_em_m_step(
    checkpoint_dir,
    MODEL_REFERENCE,
    MANIFEST_PATH,
    OUT_DIR / 'results' / 'training',
    round_num={round_num},
    lora_r={lora_r},
    lora_alpha={lora_alpha},
    learning_rate={learning_rate},
    epochs={epochs},
    grad_accum_steps={grad_accum_steps},
    kl_coef={kl_coef},
    dpo_lambda={eff_dpo_lambda},
    dpo_beta={REST_EM_DPO_BETA},
    max_seq_len=MAX_SEQ_LEN,
    truncation={truncation!r},
)

print(json.dumps({{
    'status': evidence['status'],
    'gate1': evidence['gate1'],
    'exported_adapter_sha256': evidence.get('exported_adapter_sha256'),
    'wall_seconds': round(evidence.get('wall_seconds', 0.0), 1),
    'optimizer_steps': evidence['optimizer_steps'],
}}, indent=2))
for s in evidence['steps']:
    print(f"step={{s['step']:2d}} epoch={{s['epoch']}} lr={{s['lr']:.2e}} nll={{s['nll_loss']:.4f}} kl={{s['approx_kl']:.5f}} grad={{s['gradient_norm']:.4f}}")
assert evidence['status'] == 'trained' and evidence['gate1']['passed'], f"Gate 1 FAILED: {{evidence['gate1']}}"
"""

    cell_export = f"""import json, tarfile
from hashlib import sha256
from pathlib import Path
import torch
from safetensors.torch import load_file

train_dir = OUT_DIR / 'results' / 'training'
adapter_path = train_dir / 'adapter' / 'adapter_model.safetensors'
assert adapter_path.is_file(), 'Adapter weights not found!'

# Spectral / Frobenius norm diagnostic across all 60 layers (q_proj vs o_proj).
sd = load_file(str(adapter_path))
q_norms, o_norms = [], []
for k, v in sd.items():
    if k.endswith('.lora_A.weight'):
        b_key = k.replace('.lora_A.weight', '.lora_B.weight')
        delta = (sd[b_key].float() @ v.float()) * ({lora_alpha} / {lora_r})
        fnorm = float(torch.linalg.norm(delta, ord='fro').item())
        (q_norms if '.q_proj.' in k else o_norms).append(fnorm)
print({{
    'adapter_sha256': sha256(adapter_path.read_bytes()).hexdigest(),
    'adapter_mb': round(adapter_path.stat().st_size / (1024 ** 2), 2),
    'q_proj_mean_fro': round(sum(q_norms) / max(1, len(q_norms)), 5),
    'o_proj_mean_fro': round(sum(o_norms) / max(1, len(o_norms)), 5),
    'max_layer_fro': round(max(q_norms + o_norms, default=0.0), 5),
}})

archive_path = Path(f'/content/rest-em-mstep-r{round_num}-colab-output.tar.gz')
with tarfile.open(archive_path, 'w:gz') as tar:
    tar.add(OUT_DIR / 'results', arcname='results')
print('Wrote archive:', archive_path, round(archive_path.stat().st_size / (1024 ** 2), 2), 'MB')

try:
    from google.colab import files
    files.download(str(archive_path))
except Exception as exc:
    print('Auto-download skipped (download manually from Files pane):', exc)
"""

    cell_upload = f"""# Optional: set True to publish the adapter directly as a private Kaggle Dataset for Screening.
UPLOAD_TO_KAGGLE_DATASET = False
DATASET_OWNER = {OWNER!r}
DATASET_SLUG = 'gemma-verifier-rest-em-mstep-r{round_num}-adapter'

if UPLOAD_TO_KAGGLE_DATASET:
    import json, shutil, subprocess
    from pathlib import Path

    stage = Path('/content/kaggle_adapter_dataset')
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(OUT_DIR / 'results', stage / 'results')
    meta = {{
        'title': DATASET_SLUG.replace('-', ' ').title(),
        'id': f'{{DATASET_OWNER}}/{{DATASET_SLUG}}',
        'licenses': [{{'name': 'other'}}],
    }}
    (stage / 'dataset-metadata.json').write_text(json.dumps(meta, indent=2) + '\\n', encoding='utf-8')
    res = subprocess.run(['kaggle', 'datasets', 'create', '-p', str(stage), '-r', 'tar'], capture_output=True, text=True)
    if res.returncode != 0 and 'already exists' in (res.stdout + res.stderr).lower():
        res = subprocess.run(
            ['kaggle', 'datasets', 'version', '-p', str(stage), '-r', 'tar', '-m', 'Update ReST-EM Colab adapter'],
            capture_output=True, text=True,
        )
    print(res.stdout)
    if res.returncode != 0:
        print(res.stderr)
        raise RuntimeError('Kaggle dataset upload failed')
    print(f'Published private Kaggle dataset: {{DATASET_OWNER}}/{{DATASET_SLUG}}')
"""

    for code in (cell_env, cell_model, cell_unpack, cell_train, cell_export, cell_upload):
        ast.parse(code)

    def _md_cell(text: str) -> dict:
        return {'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(keepends=True)}

    def _code_cell(code: str) -> dict:
        return {
            'cell_type': 'code',
            'execution_count': None,
            'metadata': {},
            'outputs': [],
            'source': code.splitlines(keepends=True),
        }

    notebook = {
        'nbformat': 4,
        'nbformat_minor': 5,
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12'},
            'accelerator': 'GPU',
            'colab': {'name': f'gemma-verifier-rest-em-mstep-r{round_num}-colab.ipynb', 'gpuType': 'A100'},
        },
        'cells': [
            _md_cell(md_intro),
            _code_cell(cell_env),
            _code_cell(cell_model),
            _code_cell(cell_unpack),
            _code_cell(cell_train),
            _code_cell(cell_export),
            _code_cell(cell_upload),
        ],
    }

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    out_path = destination / f'gemma-verifier-rest-em-mstep-r{round_num}-colab.ipynb'
    payload = json.dumps(notebook, indent=1) + '\n'
    out_path.write_text(payload, encoding='utf-8')
    return sha256(payload.encode('utf-8')).hexdigest()


def build_screening(
    destination: Path,
    screening_inputs_ref: str,
    screening_inputs_sha: str,
    mstep_ref: str,
    adapter_weights_sha256: str,
    *,
    round_num: int = 1,
    lora_r: int = REST_EM_LORA_R,
    lora_alpha: int = REST_EM_LORA_ALPHA,
    adapter_source_type: str = 'kernel',
) -> str:
    """Build matched 24-task Screening notebook evaluating a ReST-EM LoRA adapter against Control v2."""
    if adapter_source_type not in ('kernel', 'dataset'):
        raise ValueError("adapter_source_type must be 'kernel' or 'dataset'")
    destination = Path(destination)
    build_control(destination, screening_inputs_ref, screening_inputs_sha)
    old = destination / 'gemma-verifier-screening-control.ipynb'
    notebook = json.loads(old.read_bytes())

    def update(index: int, code: str) -> None:
        ast.parse(code)
        notebook['cells'][index]['source'] = code.splitlines(keepends=True)

    parts = mstep_ref.split('/')
    owner_m, slug_m = parts[0], parts[1]
    serving_cfg = {
        'r': lora_r, 'lora_alpha': lora_alpha, 'lora_dropout': 0.0, 'bias': 'none',
        'peft_type': 'LORA', 'task_type': 'CAUSAL_LM',
        'target_modules': ['q_proj', 'o_proj'], 'inference_mode': True,
        'base_model_name_or_path': SERVING_MODEL,
    }
    install = f"""import shutil
from adk_submission import validate_directory
from swegemma.config import build_submission_limits

rest_mount = next(path for path in (
    Path('/kaggle/input/notebooks/{owner_m}/{slug_m}'),
    Path('/kaggle/input/datasets/{owner_m}/{slug_m}'),
    Path('/kaggle/input/{slug_m}'),
) if (path / 'results/training/adapter/adapter_model.safetensors').is_file())
weights = rest_mount / 'results/training/adapter/adapter_model.safetensors'
assert hashlib.sha256(weights.read_bytes()).hexdigest() == {adapter_weights_sha256!r}
candidate = AGENT_DIR / 'adapters' / {ADAPTER_NAME!r}
candidate.mkdir(parents=True)
shutil.copyfile(weights, candidate / weights.name)
(candidate / 'adapter_config.json').write_text(json.dumps({serving_cfg!r}, indent=2) + '\\n')
with (AGENT_DIR / 'agent.yaml').open('a', encoding='utf-8') as main_cfg:
    main_cfg.write('\\nadapter: {ADAPTER_NAME}\\n')
limits, _ = build_submission_limits()
validate_directory(AGENT_DIR, limits=limits)
"""
    cell5 = replace_once(''.join(notebook['cells'][5]['source']),
                         "shutil.rmtree(AGENT_DIR / 'adapters')\n",
                         "shutil.rmtree(AGENT_DIR / 'adapters')\n" + install)
    update(5, cell5)
    cell10 = replace_once(''.join(notebook['cells'][10]['source']), 'assert not adapter_map',
                          f'assert set(adapter_map) == {{{ADAPTER_NAME!r}}}')
    update(10, cell10)

    slug = f'gemma-verifier-rest-em-screening-r{round_num}'
    path = destination / f'{slug}.ipynb'
    path.write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8')
    old.unlink()
    meta_path = destination / 'kernel-metadata.json'
    meta = json.loads(meta_path.read_bytes())
    meta.update(id=f'{OWNER}/{slug}', title=slug.replace('-', ' ').title(), code_file=path.name)
    if adapter_source_type == 'dataset':
        meta['dataset_sources'].append(mstep_ref)
    else:
        meta['kernel_sources'].append(mstep_ref)
    meta_path.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    return sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)

    p_pre = sub.add_parser('preflight')
    p_pre.add_argument('destination', type=Path)

    p_est = sub.add_parser('e-step')
    p_est.add_argument('destination', type=Path)
    p_est.add_argument('inputs_ref')
    p_est.add_argument('inputs_sha')
    p_est.add_argument('--round', type=int, default=1, choices=(1, 2))
    p_est.add_argument('--k', type=int, default=ESTEP_ROLLOUTS_K)
    p_est.add_argument('--adapter-ref')
    p_est.add_argument('--adapter-weights-sha256')

    p_ver = sub.add_parser('verify')
    p_ver.add_argument('destination', type=Path)
    p_ver.add_argument('preflight_ref')
    p_ver.add_argument('estep_ref')
    p_ver.add_argument('--round', type=int, default=1, choices=(1, 2))
    p_ver.add_argument('--prior-verify-ref')

    p_mst = sub.add_parser('m-step')
    p_mst.add_argument('destination', type=Path)
    p_mst.add_argument('verify_ref')
    p_mst.add_argument('--round', type=int, default=1, choices=(1, 2))
    p_mst.add_argument('--dpo-lambda', type=float)

    p_col = sub.add_parser('colab-m-step')
    p_col.add_argument('destination', type=Path)
    p_col.add_argument('dataset_dir', type=Path)
    p_col.add_argument('--round', type=int, default=1, choices=(1, 2))
    p_col.add_argument('--dpo-lambda', type=float)
    p_col.add_argument('--max-seq-len', type=int, default=4096)
    p_col.add_argument('--truncation', choices=('head', 'tail_preserve'), default='head')

    p_scr = sub.add_parser('screening')
    p_scr.add_argument('destination', type=Path)
    p_scr.add_argument('screening_inputs_ref')
    p_scr.add_argument('screening_inputs_sha')
    p_scr.add_argument('mstep_ref')
    p_scr.add_argument('adapter_weights_sha256')
    p_scr.add_argument('--round', type=int, default=1, choices=(1, 2))
    p_scr.add_argument('--adapter-source-type', choices=('kernel', 'dataset'), default='kernel')

    args = parser.parse_args(argv)
    if args.stage == 'preflight':
        print(build_preflight(args.destination))
    elif args.stage == 'e-step':
        print(build_e_step(
            args.destination, args.inputs_ref, args.inputs_sha,
            round_num=args.round, k_rollouts=args.k,
            adapter_ref=args.adapter_ref, adapter_weights_sha256=args.adapter_weights_sha256,
        ))
    elif args.stage == 'verify':
        print(build_verify(
            args.destination, args.preflight_ref, args.estep_ref,
            round_num=args.round, prior_verify_ref=args.prior_verify_ref,
        ))
    elif args.stage == 'm-step':
        print(build_m_step(args.destination, args.verify_ref, round_num=args.round, dpo_lambda=args.dpo_lambda))
    elif args.stage == 'colab-m-step':
        print(build_colab_m_step(
            args.destination, args.dataset_dir,
            round_num=args.round, dpo_lambda=args.dpo_lambda,
            max_seq_len=args.max_seq_len, truncation=args.truncation,
        ))
    else:
        print(build_screening(
            args.destination, args.screening_inputs_ref, args.screening_inputs_sha,
            args.mstep_ref, args.adapter_weights_sha256,
            round_num=args.round, adapter_source_type=args.adapter_source_type,
        ))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
