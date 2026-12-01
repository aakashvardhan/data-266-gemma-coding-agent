"""Build a private generation-only notebook for the pinned no-LoRA control."""

import argparse
import ast
from hashlib import sha256
import inspect
import json
from pathlib import Path
import re

from build_score import FILES, REPLAY_LOCK_SHA


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / 'benchmark-24'
STARTER_SHA = '22889c5c9da40067febb8c01b2edfd8d8d09cf7debb62ecdb18df8f15721ddcc'
SEED = 20261125
JAIL_MODULES = ('jail_exec.py', 'jail_manager.py', 'jail_runtime.py')
PUBLIC_TEST_WHEEL_INPUT = 'aakashv100/gemma-verifier-replay-inputs/1'


async def collect(evaluator, tasks, output):
    import json
    import time
    from hashlib import sha256
    from swegemma import resolve_task_snapshot_paths
    from swegemma.harness.agent_runner import run_agent_sandbox
    from swegemma.harness.verification import save_trace_artifact
    from jail_manager import JailContext
    from jail_runtime import runtime_fingerprint

    rows = []
    config = evaluator.config
    runtime_before = runtime_fingerprint(evaluator.docker.runtime)
    for index, task in enumerate(tasks, 1):
        assert not task.patch and not task.test_patch
        assert not task.FAIL_TO_PASS and not task.PASS_TO_PASS
        print(f'[{index}/{len(tasks)}] Generating {task.instance_id}', flush=True)
        context = JailContext(
            docker_manager=evaluator.docker, container_id='',
            problem_statement=task.problem_statement, hints_text=task.hints_text,
            task=task, repo=task.repo, graph_dir=config.graph_dir,
            embeddings_dir=config.embeddings_dir, budget=config.budget, harness=config.harness,
        )
        snapshot, base, patch_path = resolve_task_snapshot_paths(
            config.snapshots_dir, task.instance_id, task.repo,
        )
        if not snapshot.is_file():
            raise RuntimeError(f'Missing snapshot for {task.instance_id}')
        started = time.perf_counter()
        candidate, error, trace = await run_agent_sandbox(
            evaluator.docker, config, task, snapshot, base_snapshot_path=base,
            patch_path=patch_path, task_index=index, total_tasks=len(tasks), context=context,
        )
        seconds = time.perf_counter() - started
        payload = candidate.encode('utf-8') if candidate and candidate.strip() else b''
        folder = output / task.instance_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'a1.diff').write_bytes(payload)
        save_trace_artifact(trace, output, task.instance_id)
        source = None
        if payload:
            source = 'submitted' if context.patch_submitted else 'recovered_at_deadline'
        row = {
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
        (folder / 'generation.json').write_text(json.dumps(row, indent=2) + '\n')
        (output / 'generation-metrics.json').write_text(json.dumps(rows, indent=2) + '\n')
        print(json.dumps(row), flush=True)
    if runtime_fingerprint(evaluator.docker.runtime) != runtime_before:
        raise RuntimeError('Shared jailed runtime changed during generation')


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Starter source no longer has one occurrence of {old!r}')
    return source.replace(old, new, 1)


def embedded_jail():
    here = Path(__file__).resolve().parent
    modules = {name: (here / name).read_text() for name in JAIL_MODULES}
    lock = (FILES / 'replay-lock.json').read_bytes()
    if sha256(lock).hexdigest() != REPLAY_LOCK_SHA:
        raise ValueError('The public test wheel lock changed')
    prefixes = ('inline_snapshot-', 'dirty_equals-', 'asttokens-', 'executing-')
    test_wheels = {name: digest for name, digest in json.loads(lock)['test_wheels'].items()
                   if name.startswith(prefixes)}
    if len(test_wheels) != len(prefixes):
        raise ValueError('The pinned FastAPI test dependency set is incomplete')
    for module in modules.values():
        ast.parse(module)
    return f"""
jail_modules = Path(mkdtemp(prefix='screening-jail-modules-'))
for filename, module in {modules!r}.items():
    (jail_modules / filename).write_text(module)
sys.path.insert(0, str(jail_modules))
from jail_runtime import extract_inputs, stage_runtime
from jail_manager import SubprocessManager as JailedSubprocessManager
PUBLIC_TEST_WHEELS = {test_wheels!r}
"""


def build(destination, inputs_ref, inputs_sha):
    if not re.fullmatch(r'[a-z0-9_-]+/[a-z0-9_-]+/[1-9][0-9]*', inputs_ref):
        raise ValueError('Provide the exact owner, notebook slug and version of the generation inputs')
    if not re.fullmatch(r'[a-f0-9]{64}', inputs_sha):
        raise ValueError('Provide the generation input archive SHA-256 from the staging log')
    starter = (BENCHMARK / 'gemma-4-verifier-benchmark-24.ipynb').read_bytes()
    if sha256(starter).hexdigest() != STARTER_SHA:
        raise ValueError('Benchmark starter digest does not match its experiment record')
    notebook = json.loads(starter)

    def update(index, transform):
        cell = notebook['cells'][index]
        cell['source'] = transform(''.join(cell['source'])).splitlines(keepends=True)

    def task_catalog(source):
        source = replace_once(source, 'from swegemma.models import load_tasks', """\
import json
from tempfile import mkdtemp
from swegemma.models import Task""")
        source = replace_once(source, "DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')",
                              embedded_jail() + f"""\
DATA_DIR = Path(mkdtemp(prefix='generation-inputs-'))
extract_inputs({inputs_ref!r}, {inputs_sha!r}, DATA_DIR)
runtime_dir = DATA_DIR / 'jail-runtime'
jail_packages = stage_runtime(runtime_dir, DATA_DIR / 'wheels', PUBLIC_TEST_WHEELS)
manager = JailedSubprocessManager(runtime_dir)

sandbox_id = manager.start()
try:
    probe = manager.exec(
        sandbox_id,
        'test ! -e /kaggle && test ! -e /proc && python3 -m pytest --version',
    )
    assert probe.exit_code == 0, probe.stderr
finally:
    manager.stop(sandbox_id)
""".rstrip())
        source = replace_once(source, "TASKS_PATH = DATA_DIR / 'tasks.jsonl'",
                              "TASKS_PATH = DATA_DIR / 'generation-tasks.jsonl'")
        return replace_once(source, 'tasks = load_tasks(TASKS_PATH)', """
task_rows = [json.loads(line) for line in TASKS_PATH.read_text(encoding='utf-8').splitlines()]
assert all(set(row) == {'instance_id', 'repo', 'base_commit', 'problem_statement', 'hints_text'}
           for row in task_rows)
tasks = [Task(**row) for row in task_rows]
""".strip())

    def no_lora(source):
        source = replace_once(source, '(PILOT | BENCHMARK).items()', 'BENCHMARK.items()')
        source = replace_once(source, 'SAMPLE_TASKS = [tasks_by_id[issue] for issue in RUN_IDS]',
                              'assert tuple(tasks_by_id) == RUN_IDS\n'
                              'SAMPLE_TASKS = [tasks_by_id[issue] for issue in RUN_IDS]')
        return replace_once(source, 'raw_sampling = yaml.safe_load', f"""
# Leave the archived prompt in place and remove the sample adapters.
for agent_config in (AGENT_DIR / 'agent.yaml', AGENT_DIR / 'sub_agents/code_analyzer.yaml'):
    config_text = agent_config.read_text(encoding='utf-8')
    unadapted, count = re.subn(r'^adapter:[^\\n]*\\n', '', config_text, flags=re.MULTILINE)
    assert count == 1, agent_config
    agent_config.write_text(unadapted, encoding='utf-8')
shutil.rmtree(AGENT_DIR / 'adapters')
sampling_file = AGENT_DIR / 'configs/sampling.yaml'
assert 'seed' not in yaml.safe_load(sampling_file.read_text())
with sampling_file.open('a', encoding='utf-8') as config_file:
    config_file.write('\\nseed: {SEED}\\n')
raw_sampling = yaml.safe_load""".lstrip()).replace(
            "    'model': MODEL_NAME,",
            f"""    'model': MODEL_NAME,
    'lora_enabled': any((AGENT_DIR / 'adapters').glob('*')),
    'generation_inputs_sha256': {inputs_sha!r},
    'generation_inputs_ref': {inputs_ref!r},
    'sandbox': 'jailed-subprocess',
    'jail_packages': jail_packages,
    'jail_extra_test_wheels': PUBLIC_TEST_WHEELS,
    'agent_config_sha256': {{
        name: hashlib.sha256((AGENT_DIR / name).read_bytes()).hexdigest()
        for name in ('agent.yaml', 'sub_agents/code_analyzer.yaml', 'configs/sampling.yaml')
    }},""",
        )

    update(4, task_catalog)
    update(5, no_lora)
    notebook['cells'][6]['source'] = ['# This notebook runs generation only.\n']
    notebook['cells'][8]['source'] = [
        "GRAPH_DIR = str(DATA_DIR / 'graphs')\n",
        "EMBEDDINGS_DIR = str(DATA_DIR / 'embeddings')\n",
    ]
    update(10, lambda source: replace_once(
        source, "adapter_map = getattr(adapters, 'adapters', None) or {}",
        "adapter_map = getattr(adapters, 'adapters', None) or {}\nassert not adapter_map",
    ))
    notebook['cells'][11]['source'] = ['## Generate frozen candidates\n']
    update(12, lambda source: source.split('def write_json(', 1)[0] +
           inspect.getsource(collect) +
           '\n\nfrom types import SimpleNamespace\n'
           'assert eval_config.harness.command_timeout_seconds == manager.timeout_seconds\n'
           'evaluator = SimpleNamespace(config=eval_config, docker=manager)\n'
           'run_sync(collect, evaluator, SAMPLE_TASKS, RESULTS)\n')
    notebook['cells'] = notebook['cells'][:13]
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(''.join(cell['source']))

    destination.mkdir(parents=True, exist_ok=True)
    filename = 'gemma-verifier-screening-control.ipynb'
    raw = (json.dumps(notebook, indent=1) + '\n').encode('utf-8')
    (destination / filename).write_bytes(raw)
    metadata = json.loads((BENCHMARK / 'kernel-metadata.json').read_text())
    metadata.update(id='aakashv100/gemma-verifier-screening-control',
                    title='Gemma Verifier Screening Control', code_file=filename,
                    competition_sources=['gemma-4-developer-agent'], kernel_sources=[inputs_ref])
    metadata['dataset_sources'].append(PUBLIC_TEST_WHEEL_INPUT)
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return sha256(raw).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('inputs_ref')
    parser.add_argument('inputs_sha')
    args = parser.parse_args()
    print(build(args.destination, args.inputs_ref, args.inputs_sha))
