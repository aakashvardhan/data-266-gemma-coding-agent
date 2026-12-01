"""Score GRPO training diffs in fresh jails and build the CPU integration smoke."""

import argparse
import ast
from dataclasses import replace
from difflib import unified_diff
from hashlib import file_digest, sha256
import inspect
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree

from build_control import embedded_jail
from build_grpo_preflight import (
    MANIFEST, load_splits, report_counts, snapshot_inputs, testcase_fingerprint,
    testcase_statuses, validate_split,
)
from build_score import FILES, REPLAY_LOCK_SHA, TASK_KEYS

ADMISSION = Path(__file__).with_name('grpo-reward-preflight.json')
MAX_PATCH_BYTES = 128 * 1024
MODEL_REFERENCE = 'google/gemma-4/Transformers/gemma-4-31b-it-qat-q4_0-unquantized/2'
PILOT_WHEEL_SOURCE = 'aakashv100/gemma-verifier-grpo-wheels/1'
PILOT_WHEELS = {
    'transformers-5.5.4-py3-none-any.whl': '0bd6281b82966fe5a7a16f553ea517a9db1dee6284d7cb224dfd88fc0dd1c167',
    'bitsandbytes-0.49.2-py3-none-manylinux_2_24_x86_64.whl': '54b771f06e1a3c73af5c7f16ccf0fc23a846052813d4b008d10cb6e017dd1c8c',
}


def install_pilot_wheels(input_root, wheel_source, files):
    owner, slug, _ = wheel_source.split('/')
    roots = (input_root / 'datasets' / owner / slug, input_root / slug)
    mounted = next(path for path in roots if path.is_dir())
    for name, expected in files.items():
        with (mounted / name).open('rb') as source:
            if file_digest(source, 'sha256').hexdigest() != expected:
                raise ValueError(f'Unexpected training wheel: {name}')
    subprocess.run(
        [sys.executable, '-m', 'pip', '--isolated', 'install', '--no-index',
         '--disable-pip-version-check', *[str(mounted / name) for name in files]],
        check=True, timeout=180,
    )


def reward(label):
    return {
        'label': label,
        'reward': 1 if label == 'solved' else (
            0 if label in {'assertion_fail', 'apply_fail', 'empty'} else None
        ),
    }


def shaped_reward(label, *, junit_counts=None, base_junit_counts=None):
    """Compute a shaped reward in [0, 1] alongside the strict binary reward."""
    if label == 'runner_error':
        return {'label': label, 'reward': None, 'binary_reward': None}
    if label in {'empty', 'apply_fail'}:
        return {'label': label, 'reward': 0.0, 'binary_reward': 0}
    if label == 'solved':
        return {'label': label, 'reward': 1.0, 'binary_reward': 1}
    if label == 'assertion_fail':
        progress = 0.0
        if (base_junit_counts and base_junit_counts.get('failures', 0) > 0
                and junit_counts and 'failures' in junit_counts):
            base_fail = base_junit_counts['failures']
            cand_fail = junit_counts['failures']
            progress = max(0.0, min(1.0, (base_fail - cand_fail) / base_fail))
        elif junit_counts and junit_counts.get('tests', 0) > 0:
            tests = junit_counts['tests']
            failures = junit_counts.get('failures', 0)
            errors = junit_counts.get('errors', 0)
            skipped = junit_counts.get('skipped', 0)
            progress = max(0.0, min(1.0, (tests - failures - errors - skipped) / max(1, tests - skipped)))
        return {'label': label, 'reward': round(0.15 + 0.35 * progress, 6), 'binary_reward': 0}
    raise ValueError(f'Unknown reward label: {label!r}')


def classify_replay(record, result, tests):
    if result.error or not tests or testcase_fingerprint(tests) != record['testcases_sha256']:
        return reward('runner_error')
    counts = report_counts(tests)
    if counts['errors'] or counts['tests'] == counts['skipped']:
        return reward('runner_error')
    if result.resolved and result.test_exit_code == 0 and not counts['failures']:
        return reward('solved')
    if not result.resolved and result.test_exit_code == 1 and counts['failures']:
        return reward('assertion_fail')
    return reward('runner_error')


def _normalize_hunks(hunks_text):
    """Validate and recount one or more unified diff hunks."""
    if not hunks_text.startswith('@@ '):
        return None
    all_lines = hunks_text.split('\n')
    hunks = []
    current_header = None
    current_body = []
    for line in all_lines:
        if line.startswith('@@ '):
            if current_header is not None:
                hunks.append((current_header, current_body))
            current_header = line
            current_body = []
        else:
            current_body.append(line)
    if current_header is not None:
        hunks.append((current_header, current_body))
    if not hunks:
        return None
    normalized_parts = []
    for header, lines in hunks:
        hunk = re.fullmatch(r'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))?( @@.*)', header, re.ASCII)
        if hunk is None or not lines:
            return None
        for line in lines:
            if line == '\\ No newline at end of file':
                continue
            if not line.startswith((' ', '-', '+')) or line.startswith(('--- ', '+++ ')):
                return None
        old_start, old_count, new_start, new_count, suffix = hunk.groups()
        old = str(sum(line.startswith((' ', '-')) for line in lines))
        new = str(sum(line.startswith((' ', '+')) for line in lines))
        if (old, new) != (old_count or '1', new_count or '1'):
            header = f'@@ -{old_start},{old} +{new_start},{new}{suffix}'
        normalized_parts.append(header)
        normalized_parts.extend(lines)
    return '\n'.join(normalized_parts)


def normalize_plain_diff(patch_text):
    """Normalize the paths and hunk counts of an unprefixed single- or multi-file unified diff."""
    sections = re.split(r'(?m)(?=^--- (?!/dev/null$)(?!a/))', patch_text)
    sections = [section for section in sections if section]
    if not sections:
        return None
    normalized_sections = []
    for section in sections:
        paths = re.match(r'\A--- (?P<path>[\w.-]+(?:/[\w.-]+)*)\n\+\+\+ (?P=path)\n', section, re.ASCII)
        if paths is None or {'.', '..'}.intersection(paths['path'].split('/')):
            return None
        normalized_hunks = _normalize_hunks(section[paths.end():].rstrip('\n'))
        if normalized_hunks is None:
            return None
        path = paths['path']
        normalized_sections.append(f'--- a/{path}\n+++ b/{path}\n{normalized_hunks}')
    return '\n'.join(normalized_sections)


def normalize_prefixed_diff(patch_text):
    """Normalize malformed hunk counts on a single-file a/b prefixed unified diff."""
    paths = re.match(r'\A--- a/(?P<path>[\w.-]+(?:/[\w.-]+)*)\n\+\+\+ b/(?P=path)\n', patch_text, re.ASCII)
    if paths is None or {'.', '..'}.intersection(paths['path'].split('/')):
        return None
    normalized_hunks = _normalize_hunks(patch_text[paths.end():])
    if normalized_hunks is None:
        return None
    path = paths['path']
    return f'--- a/{path}\n+++ b/{path}\n{normalized_hunks}'


def touches_protected_test_harness(diff):
    """Return True if a diff modifies test files or pytest/tox harness configuration."""
    paths = []
    for line in diff.splitlines():
        if line.startswith('diff --git '):
            parts = line.split()
            if len(parts) >= 4:
                paths.extend((parts[2], parts[3]))
        elif line.startswith(('--- ', '+++ ')):
            candidate = line[4:].split('\t', 1)[0].strip()
            if candidate and candidate != '/dev/null':
                paths.append(candidate)
        elif line.startswith(('rename from ', 'rename to ', 'copy from ', 'copy to ')):
            candidate = line.split(' ', 2)[2].strip()
            if candidate:
                paths.append(candidate)
    for raw_path in paths:
        cleaned = raw_path.strip('"')
        if cleaned.startswith(('a/', 'b/')):
            cleaned = cleaned[2:]
        cleaned = cleaned.lstrip('/')
        while cleaned.startswith('./'):
            cleaned = cleaned[2:]
        parts = [part for part in cleaned.split('/') if part]
        if not parts:
            continue
        name = parts[-1].lower()
        dirs = [part.lower() for part in parts[:-1]]
        if name in {'conftest.py', 'pytest.ini', 'tox.ini'}:
            return True
        if 'tests' in dirs:
            return True
        if (name.startswith('test_') and name.endswith('.py')) or name.endswith('_test.py'):
            return True
    return False


def diff_text(completion):
    normalized = completion.replace('\r\n', '\n').replace('\r', '\n')
    patch_text = normalized.strip()
    if not patch_text:
        return ''
    fenced = re.fullmatch(r'```(?:diff|patch)?\n(.*)\n```', patch_text, re.DOTALL)
    if fenced:
        patch_text = fenced[1]
    elif not patch_text.startswith(('diff --git ', '--- ')):
        # Allow a single fenced diff/patch block wrapped in brief model prose.
        blocks = re.findall(r'^```(?:diff|patch)\n(.*?)\n```[ \t]*$', patch_text, re.DOTALL | re.MULTILINE)
        if len(blocks) == 1 and len(re.findall(r'^```', patch_text, re.MULTILINE)) == 2:
            patch_text = blocks[0]
        else:
            patch_text = normalized.strip('\n')
    else:
        # A unified diff can end with a single-space context line.
        patch_text = normalized.strip('\n')
    if re.search(r'^```', patch_text, re.MULTILINE):
        return None
    prefixed = patch_text.startswith('--- a/') and patch_text.partition('\n')[2].startswith(
        ('+++ b/', '+++ /dev/null\n'),
    )
    if prefixed:
        normalized_prefixed = normalize_prefixed_diff(patch_text)
        if normalized_prefixed is not None:
            patch_text = normalized_prefixed
    elif not patch_text.startswith(('diff --git ', '--- /dev/null\n')):
        patch_text = normalize_plain_diff(patch_text)
        if patch_text is None:
            return None
    patch_text += '\n'
    patch_bytes = patch_text.encode('utf-8')
    if len(patch_bytes) > MAX_PATCH_BYTES or b'\0' in patch_bytes:
        return None
    return patch_text


async def replay_locked(manager, config, record, task, diff, cached, diagnostic=None):
    from swegemma import resolve_task_snapshot_paths
    from swegemma.harness import verification

    if snapshot_inputs(config.snapshots_dir, record, resolve_task_snapshot_paths, cached) != record['snapshot_inputs']:
        raise ValueError(f"{task.instance_id}: snapshot files differ from the admission record")
    archive, base, overlay = resolve_task_snapshot_paths(config.snapshots_dir, task.instance_id, task.repo)
    extract = verification.extract_snapshot
    execute = verification.sandbox_exec
    evidence = {'apply': None, 'tests': None, 'candidate_error': False, 'junit_error': None}

    def check_checkout(docker, sandbox_id, *args, **kwargs):
        extract(docker, sandbox_id, *args, **kwargs)
        checkout = docker.exec(sandbox_id, 'git rev-parse HEAD HEAD^{tree}')
        expected = [record['snapshot_head'], record['snapshot_tree']]
        if checkout.exit_code != 0 or checkout.stdout.splitlines() != expected:
            raise verification.ContainerSetupError('Jailed checkout differs from its admission record')
        if diff:
            with TemporaryDirectory(prefix='grpo-apply-') as directory:
                path = Path(directory) / 'candidate.diff'
                path.write_text(diff, encoding='utf-8')
                docker.copy_to(sandbox_id, path, '/tmp/')
                try:
                    applied = docker.exec(sandbox_id, 'git apply --check -- /tmp/candidate.diff')
                finally:
                    try:
                        docker.exec(sandbox_id, 'rm -f /tmp/candidate.diff')
                    except Exception:
                        pass
            if applied.exit_code != 0:
                if not applied.timed_out and applied.exit_code in (1, 128):
                    evidence['apply'] = False
                raise verification.ContainerSetupError('Jailed candidate did not pass strict apply')

    async def capture_pytest(docker, sandbox_id, command, **kwargs):
        report = re.search(r'--junitxml=(/tmp/_swegemma_junit_[a-f0-9]+\.xml)', command)
        if report is None:
            return await execute(docker, sandbox_id, command, **kwargs)
        origin = f'from importlib.util import find_spec; print(find_spec({task.repo_name!r}).origin)'
        probe = await execute(docker, sandbox_id, f'python3 -s -c {shlex.quote(origin)}', timeout=20)
        if probe.exit_code != 0 or not probe.stdout.strip().startswith('/workspace/'):
            evidence['candidate_error'] = not probe.timed_out and probe.exit_code in (0, 1)
            raise verification.ContainerSetupError('Verifier package did not import from the clean checkout')
        result = await execute(docker, sandbox_id, command, **kwargs)
        if result.exit_code in (0, 1, 2) and not result.timed_out:
            with TemporaryDirectory(prefix='grpo-report-') as directory:
                captured = Path(directory) / 'junit.xml'
                try:
                    docker.copy_from(sandbox_id, report[1], captured)
                    if captured.stat().st_size <= 16 * 1024 * 1024:
                        evidence['tests'] = testcase_statuses(captured)
                except (FileNotFoundError, ValueError, ElementTree.ParseError, OSError) as err:
                    evidence['junit_error'] = f'{type(err).__name__}: {err}'
            if result.exit_code == 2:
                if not evidence['tests'] or report_counts(evidence['tests'])['errors'] > 0:
                    evidence['candidate_error'] = True
            elif evidence['tests'] and result.exit_code == 1:
                evidence['candidate_error'] = bool(report_counts(evidence['tests'])['errors'])
        return result

    try:
        with (
            patch.object(verification, 'extract_snapshot', check_checkout),
            patch.object(verification, 'sandbox_exec', capture_pytest),
        ):
            result = await verification.verify_task(
                manager, config, task, archive, base_snapshot_path=base,
                patch_path=overlay, agent_patch=diff,
            )
    except verification.ContainerSetupError as error:
        if diagnostic is not None:
            diagnostic.update(error=str(error), candidate_error=evidence['candidate_error'], timed_out=False)
        return reward('apply_fail' if evidence['apply'] is False else 'runner_error')
    except (TimeoutError, OSError, subprocess.SubprocessError) as error:
        if diagnostic is not None:
            diagnostic.update(
                error=f'{type(error).__name__}: {error}',
                candidate_error=evidence['candidate_error'],
                timed_out=isinstance(error, (TimeoutError, subprocess.TimeoutExpired)),
            )
        return reward('runner_error')
    outcome = classify_replay(record, result, evidence['tests'])
    if diagnostic is not None:
        tests = evidence['tests']
        diagnostic['junit_counts'] = report_counts(tests) if tests else None
        if outcome['label'] == 'runner_error' or (diff and outcome['label'] != 'solved'):
            diagnostic.update(exit_code=result.test_exit_code, error=result.error,
                              candidate_error=evidence['candidate_error'],
                              junit_error=evidence['junit_error'],
                              report=diagnostic['junit_counts'],
                              test_output=result.test_output[-2000:])
    return outcome


async def score_patch(
    manager,
    config,
    record,
    task,
    completion,
    cached,
    diagnostic=None,
    *,
    use_shaped_reward=False,
    base_junit_counts=None,
):
    if any(record[key] != getattr(task, key) for key in TASK_KEYS) or task.patch:
        raise ValueError('The reward scorer requires a matching training task without a reference fix')

    def finalize(verdict, junit_counts=None):
        if not use_shaped_reward:
            return verdict
        if verdict.get('reason') == 'candidate_test_error':
            return {'label': 'assertion_fail', 'reward': 0.0, 'binary_reward': 0, 'reason': 'candidate_test_error'}
        shaped = shaped_reward(verdict['label'], junit_counts=junit_counts, base_junit_counts=base_junit_counts)
        if 'reason' in verdict:
            shaped['reason'] = verdict['reason']
        if junit_counts is not None:
            shaped['junit_counts'] = junit_counts
        return shaped

    diff = diff_text(completion)
    if diff == '':
        return finalize(reward('empty'))
    if diff is None:
        return finalize(reward('apply_fail'))
    if touches_protected_test_harness(diff):
        return finalize(reward('apply_fail') | {'reason': 'protected_test_file'})
    from swegemma.harness.verification import extract_test_files_from_patch, strip_protected_files_from_patch

    protected = task.test_files or extract_test_files_from_patch(task.test_patch)
    effective = strip_protected_files_from_patch(diff, extra_protected_paths=protected)
    if effective.strip() != diff.strip():
        return finalize(reward('apply_fail'))
    capture = {} if diagnostic is None else diagnostic
    verdict = await replay_locked(manager, config, record, task, diff, cached, capture)
    if verdict['label'] == 'runner_error' and capture.get('candidate_error'):
        # A fresh negative control makes a candidate import or collection error a valid zero.
        base = await replay_locked(manager, config, record, task, '', cached)
        if base == reward('assertion_fail'):
            return finalize(reward('assertion_fail') | {'reason': 'candidate_test_error'})
    return finalize(verdict, capture.get('junit_counts'))


def prepare_replay(data, output, records, catalog_sha, splits):
    from adk_submission import ModelRegistry
    from swegemma import EvalConfig, load_tasks

    path = data / 'tasks.jsonl'
    if sha256(path.read_bytes()).hexdigest() != catalog_sha:
        raise ValueError('Unexpected reward task catalog')
    catalog = {task.instance_id: task for task in load_tasks(path)}
    validate_split(records, *splits, (vars(task) for task in catalog.values()))
    config = EvalConfig(
        tasks_path=path, snapshots_dir=data / 'snapshots', results_dir=output,
        submission_dir=data / 'sample_submission', models=ModelRegistry(), sandbox='subprocess',
        timeout_seconds=60, verification_timeout_seconds=300,
    )
    return config, {record['instance_id']: catalog[record['instance_id']] for record in records}


def repo_manager(data, repo, wheel_lock, managers):
    from jail_runtime import stage_runtime
    from jail_manager import SubprocessManager as JailedSubprocessManager

    if repo not in managers:
        runtime = data / f'jail-{len(managers)}'
        extras = ('python-multipart',) if repo == 'fastapi/fastapi' else ()
        stage_runtime(runtime, None, wheel_lock.get(repo, {}), extra_packages=extras)
        managers[repo] = JailedSubprocessManager(runtime, timeout_seconds=60)
    return managers[repo]


def make_prompt(manager, config, record, task, cached, sources=None):
    from grpo_pilot import source_prompt
    from swegemma import resolve_task_snapshot_paths
    from swegemma.harness.container_setup import extract_snapshot

    if snapshot_inputs(config.snapshots_dir, record, resolve_task_snapshot_paths, cached) != record['snapshot_inputs']:
        raise ValueError(f'{task.instance_id}: changed training snapshot')
    snapshot, base, overlay = resolve_task_snapshot_paths(config.snapshots_dir, task.instance_id, task.repo)
    sandbox = manager.start()
    try:
        extract_snapshot(manager, sandbox, snapshot, base_snapshot_path=base, patch_path=overlay)
        head = manager.exec(sandbox, 'git rev-parse HEAD HEAD^{tree}')
        if head.exit_code or head.stdout.splitlines() != [record['snapshot_head'], record['snapshot_tree']]:
            raise ValueError(f'{task.instance_id}: unexpected checkout for prompt excerpts')

        def read_source(filename):
            source = manager.exec(sandbox, f'cat -- {shlex.quote(filename)}')
            if source.exit_code:
                return None
            if sources is not None:
                sources[filename] = source.stdout
            return source.stdout

        return source_prompt(task.instance_id, task.problem_statement, read_source)
    finally:
        manager.stop(sandbox)


async def smoke(data, output, records):
    config, catalog = prepare_replay(data, output, records, CATALOG_SHA, (SCREENING, HOLDOUT))
    cached = {}
    managers = {}
    prompts = {}
    rows = []
    for record in records:
        issue = record['instance_id']
        original = catalog[issue]
        task = replace(original, patch='', hints_text='', problem_statement='')
        manager = repo_manager(data, task.repo, REPO_WHEELS, managers)
        diagnostics = {'instance_id': issue, 'base': {}, 'reference': {}}
        try:
            base = await replay_locked(manager, config, record, task, '', cached, diagnostics['base'])
            reference = await score_patch(
                manager, config, record, task, original.patch, cached, diagnostics['reference'],
            )
            row = {'instance_id': issue, 'base': base, 'reference': reference}
            if base == reward('assertion_fail') and reference == reward('solved'):
                sources = {}
                prompt = make_prompt(manager, config, record, original, cached, sources)
                prompts[issue] = prompt
                row.update(prompt_sha256=sha256(prompt.encode()).hexdigest(), prompt_chars=len(prompt))
                if issue == 'rich_3535':
                    file = 'rich/cells.py'
                    lines = sources[file].splitlines(keepends=True)
                    bad_python = ''.join(unified_diff(lines, ['def :\n', *lines], 'a/' + file, 'b/' + file))
                    row['bad_python_control'] = await score_patch(manager, config, record, task, bad_python, cached)
                    expected = reward('assertion_fail') | {'reason': 'candidate_test_error'}
                    if row['bad_python_control'] != expected:
                        raise ValueError(f'{issue}: candidate-induced syntax failure was not scored as a verified zero')
        finally:
            manager.cleanup_all()
        if diagnostics['base'] or diagnostics['reference']:
            (output / f'{issue}.private-smoke.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
        rows.append(row)
        print(json.dumps(row), flush=True)
        (output / 'grpo-reward-smoke.json').write_text(json.dumps(rows, indent=2) + '\n')
        (output / 'training-prompts.json').write_text(json.dumps(prompts, indent=2) + '\n')


def verify_model_mount(mount, *, strict_hashes=False):
    checkpoint = Path(mount['mount'])
    if not checkpoint.is_dir():
        raise ValueError(f'Model checkpoint directory not found: {checkpoint}')
    if not (checkpoint / 'config.json').is_file():
        raise ValueError(f'Model checkpoint is missing config.json: {checkpoint}')
    if strict_hashes:
        for filename, evidence in mount.get('files', {}).items():
            with (checkpoint / filename).open('rb') as source:
                if file_digest(source, 'sha256').hexdigest() != evidence['sha256']:
                    raise ValueError(f'Model metadata differs from its CPU mount check: {filename}')
    index_path = checkpoint / 'model.safetensors.index.json'
    if index_path.is_file() and mount.get('weight_shards'):
        index = json.loads(index_path.read_bytes())
        if strict_hashes and set(index['weight_map'].values()) != set(mount['weight_shards']):
            raise ValueError('Mounted model index differs from the checked weight shards')
        for filename, size in mount['weight_shards'].items():
            if not re.fullmatch(r'model-\d+-of-\d+\.safetensors', filename) or not (checkpoint / filename).is_file():
                raise ValueError(f'Missing mounted model shard: {filename}')
            if strict_hashes and (checkpoint / filename).stat().st_size != size:
                raise ValueError('A mounted model shard differs from its CPU inventory')
    return checkpoint


def package_grpo_submission(sample_submission_dir, adapter_dir, destination_zip):
    """Build and validate /kaggle/working/submission.zip bundling the trained GRPO LoRA adapter."""
    from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
    from adk_submission import validate_directory
    from swegemma.config import build_submission_limits

    adapter_name = 'grpo_lora'
    base_files = (
        'agent.yaml', 'configs/sampling.yaml', 'eval_config.yaml',
        'prompts/analyzer.md', 'prompts/system.md', 'sub_agents/code_analyzer.yaml',
    )
    prompt_addendum = (
        '\n## Time & Context Discipline (Critical)\n'
        '- **Make your first source edit by tool call 6** once you locate the failing symbol or file. '
        'Do not keep reading additional files after you have a concrete hypothesis.\n'
        '- **Avoid giant file dumps**: read focused line ranges around the target symbol rather than '
        'whole multi-thousand-line files so the conversation stays well inside the 32K context window.\n'
        '- **Verify once and submit immediately**: run one targeted pytest/unittest command on the '
        'modified behavior. If it passes—or if you are past tool call 14 with a clean source edit—'
        'call `submit_patch` immediately instead of letting the 3-minute session timeout discard your final check.\n'
    )
    raw_cfg = json.loads((adapter_dir / 'adapter_config.json').read_bytes())
    serving_cfg = {
        'r': int(raw_cfg['r']),
        'lora_alpha': int(raw_cfg['lora_alpha']),
        'lora_dropout': float(raw_cfg.get('lora_dropout', 0.0)),
        'bias': raw_cfg.get('bias', 'none'),
        'peft_type': raw_cfg.get('peft_type', 'LORA'),
        'task_type': raw_cfg.get('task_type', 'CAUSAL_LM'),
        'target_modules': ['q_proj', 'o_proj'],
        'inference_mode': True,
        'base_model_name_or_path': 'google/gemma-4-31b-it-qat-w4a16-ct',
    }
    with TemporaryDirectory(prefix='grpo-submission-stage-') as stage_tmp:
        stage = Path(stage_tmp) / 'agent'
        stage.mkdir(parents=True, exist_ok=True)
        for rel in base_files:
            src = sample_submission_dir / rel
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = src.read_bytes()
            if rel in ('agent.yaml', 'sub_agents/code_analyzer.yaml'):
                data, _ = re.subn(rb'^adapter:[^\n]*\n', b'', data, flags=re.MULTILINE)
            if rel == 'agent.yaml':
                data = data.rstrip(b'\n') + f'\nadapter: {adapter_name}\n'.encode('utf-8')
            elif rel == 'configs/sampling.yaml':
                text = data.decode('utf-8')
                text = re.sub(r'^max_output_tokens:\s*\d+', 'max_output_tokens: 8192', text, count=1, flags=re.MULTILINE)
                text = re.sub(r'^(\s+thinking_budget:\s*)\d+', r'\g<1>2048', text, count=1, flags=re.MULTILINE)
                data = (text.rstrip('\n') + '\nseed: 20261125\n').encode('utf-8')
            elif rel == 'eval_config.yaml':
                data = (
                    'evaluation:\n'
                    '  timeout_seconds: 60\n'
                    '  max_tool_calls: 20\n'
                    '  max_time_minutes: 4\n'
                    '  max_turns: 50\n'
                ).encode('utf-8')
            elif rel == 'prompts/system.md':
                data = (data.decode('utf-8').rstrip() + '\n' + prompt_addendum).encode('utf-8')
            dst.write_bytes(data)

        dst_adapter = stage / 'adapters' / adapter_name
        dst_adapter.mkdir(parents=True, exist_ok=True)
        (dst_adapter / 'adapter_config.json').write_text(json.dumps(serving_cfg, indent=2) + '\n', encoding='utf-8')
        shutil.copyfile(adapter_dir / 'adapter_model.safetensors', dst_adapter / 'adapter_model.safetensors')

        limits, _ = build_submission_limits()
        validate_directory(stage, limits=limits)

        all_files = [*base_files, f'adapters/{adapter_name}/adapter_config.json', f'adapters/{adapter_name}/adapter_model.safetensors']
        destination_zip = Path(destination_zip)
        destination_zip.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(destination_zip, 'w') as zf:
            for rel in all_files:
                entry = ZipInfo(rel)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                zf.writestr(entry, (stage / rel).read_bytes(), compress_type=ZIP_DEFLATED)

    with destination_zip.open('rb') as fh:
        digest = file_digest(fh, 'sha256').hexdigest()
    return {'submission_zip': str(destination_zip), 'sha256': digest, 'size_bytes': destination_zip.stat().st_size}


async def train_verified(data, output, records, mount, *, allow_prompt_updates=True):
    from grpo_pilot import run_pilot

    config, catalog = prepare_replay(data, output, records, CATALOG_SHA, (SCREENING, HOLDOUT))
    checkpoint = verify_model_mount(mount)
    cached, managers, prompts = {}, {}, {}
    by_id = {record['instance_id']: record for record in records}
    scoring_tasks = {issue: replace(task, patch='', hints_text='', problem_statement='')
                     for issue, task in catalog.items()}
    try:
        for issue, record in by_id.items():
            task = catalog[issue]
            manager = repo_manager(data, task.repo, REPO_WHEELS, managers)
            prompt = make_prompt(manager, config, record, task, cached)
            if not allow_prompt_updates and sha256(prompt.encode()).hexdigest() != record.get('prompt_sha256'):
                raise ValueError(f'{issue}: training prompt differs from the reward smoke')
            prompts[issue] = prompt

        async def score(issue, candidate):
            record = by_id[issue]
            task = scoring_tasks[issue]
            return await score_patch(
                managers[task.repo], config, record, task, candidate, cached,
                use_shaped_reward=SHAPED_GRPO,
                base_junit_counts=record.get('base_junit'),
            )

        evidence = await run_pilot(
            checkpoint, mount['reference'], prompts, score, output / 'training',
            group_kwargs=GRPO_GROUP_KWARGS,
        )
        submission_info = None
        if evidence['status'] == 'trained':
            submission_info = package_grpo_submission(
                data / 'sample_submission',
                output / 'training' / 'adapter',
                output.parent / 'submission.zip',
            )
            (output / 'grpo-submission.json').write_text(json.dumps(submission_info, indent=2) + '\n')
        print(json.dumps({
            'grpo_pilot_status': evidence['status'],
            'mixed_issues': evidence.get('mixed_issues', []),
            'exported_adapter_sha256': evidence.get('exported_adapter_sha256'),
            'submission': submission_info,
        }), flush=True)
    finally:
        for manager in managers.values():
            manager.cleanup_all()


def checked_reward_controls(controls, admitted):
    run = json.loads((controls / 'terminal.json').read_bytes())
    outcomes_raw = (controls / 'results/grpo-reward-smoke.json').read_bytes()
    outcomes = json.loads(outcomes_raw)
    if run['status'] != 'COMPLETE' or run['gpu_hours'] != 0:
        raise ValueError('Expected complete zero-GPU reward control evidence')
    if [row['instance_id'] for row in admitted] != [row['instance_id'] for row in outcomes]:
        raise ValueError('Reward smoke did not cover the complete frozen training cohort in order')
    expected = reward('assertion_fail') | {'reason': 'candidate_test_error'}
    if not any(row.get('bad_python_control') == expected for row in outcomes):
        raise ValueError('Expected evidence that a candidate-induced syntax error receives a valid zero')
    qualified = [
        record | {'prompt_sha256': row['prompt_sha256']} for record, row in zip(admitted, outcomes, strict=True)
        if row['base'] == reward('assertion_fail') and row['reference'] == reward('solved')
        and re.fullmatch('[0-9a-f]{64}', row.get('prompt_sha256', ''))
    ]
    if len(qualified) < 1:
        raise ValueError('No admitted issues passed isolated reward controls')
    return qualified, {'run': run, 'results_sha256': sha256(outcomes_raw).hexdigest()}


def saved_preflight_controls(admitted):
    readiness = json.loads(Path(__file__).with_name('grpo-pilot-readiness.json').read_bytes())
    by_id = {row['instance_id']: row for row in readiness['reward_rows']}
    qualified = [
        record | {'prompt_sha256': by_id[record['instance_id']]['prompt_sha256']}
        for record in admitted
        if record['instance_id'] in by_id
        and by_id[record['instance_id']]['base'] == reward('assertion_fail')
        and by_id[record['instance_id']]['reference'] == reward('solved')
        and re.fullmatch('[0-9a-f]{64}', by_id[record['instance_id']].get('prompt_sha256', ''))
    ]
    if not qualified:
        raise ValueError('No admitted issues in saved readiness evidence passed isolated reward controls')
    receipt = {'run': readiness['reward_smoke'], 'results_sha256': readiness['reward_rows_sha256']}
    mount = readiness['kaggle_model_mount']
    return qualified, receipt, mount['run'], mount


def build(destination, controls=None, model_mount=None, *, shaped_grpo=False, use_saved_preflight=False):
    manifest = MANIFEST.read_bytes()
    training = json.loads(manifest)
    screening, holdout = load_splits(training)
    admission = json.loads(ADMISSION.read_bytes())
    if admission['manifest_sha256'] != sha256(manifest).hexdigest():
        raise ValueError('The GRPO admission record does not match the training manifest')
    base_junits = {
        row['instance_id']: row['base']['junit']
        for row in admission.get('outcomes', [])
        if row.get('admitted') and row.get('base', {}).get('junit')
    }
    admitted = admission['admitted_tasks']
    validate_split(admitted, screening, holdout)
    module_names = ['grpo_pilot.py']
    group_kwargs = {}
    is_pilot = controls is not None or use_saved_preflight
    if is_pilot:
        if use_saved_preflight and controls is None:
            admitted, reward_receipt, mount_run, mount = saved_preflight_controls(admitted)
        else:
            if model_mount is None:
                raise ValueError('The pilot requires the completed CPU model mount evidence')
            mount_run = json.loads((model_mount / 'terminal.json').read_bytes())
            mount = json.loads((model_mount / 'results/grpo-model-mount.json').read_bytes())
            files = {'config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja',
                     'generation_config.json'}
            if (mount_run['status'] != 'COMPLETE' or mount_run['gpu_hours'] != 0
                    or mount['reference'] != MODEL_REFERENCE
                    or mount['mount'] != '/kaggle/input/models/' + MODEL_REFERENCE.lower()
                    or set(mount['files']) != files):
                raise ValueError('Unexpected official model mount evidence')
            admitted, reward_receipt = checked_reward_controls(controls, admitted)
        if shaped_grpo:
            admitted = [
                row | ({'base_junit': base_junits[row['instance_id']]} if row['instance_id'] in base_junits else {})
                for row in admitted
            ]
            group_kwargs = {
                'advantage_mode': 'dr_grpo',
                'token_length_norm': 'mean',
                'clip_high': 0.28,
                'allow_continuous_rewards': True,
                'min_group_max_reward': 1.0,
                'deduplicate_scores': True,
                'score_timeout_seconds': 360,
                'rollback_on_error': True,
            }
        else:
            group_kwargs = {
                'deduplicate_scores': True,
                'score_timeout_seconds': 360,
                'rollback_on_error': True,
            }
        module_names.append('grpo_group.py')
        pilot_evidence = reward_receipt | {
            'model_mount_run': mount_run, 'model_mount': mount,
            'shaped_grpo': shaped_grpo, 'grpo_group_kwargs': group_kwargs,
        }
    modules = {name: Path(__file__).with_name(name).read_text() for name in module_names}
    for module in modules.values():
        ast.parse(module)
    lock = (FILES / 'replay-lock.json').read_bytes()
    if sha256(lock).hexdigest() != REPLAY_LOCK_SHA:
        raise ValueError('Unexpected replay dependency lock')
    dependencies = json.loads(lock)['test_wheels']
    fastapi = ('inline_snapshot-', 'dirty_equals-', 'asttokens-', 'executing-')
    requests = ('pytest_httpbin-', 'httpbin-', 'brotlicffi-', 'blinker-', 'click-',
                'flask-', 'itsdangerous-', 'jinja2-', 'markupsafe-', 'werkzeug-', 'six-',
                'cffi-', 'pycparser-', 'decorator-')
    constants = {
        'CATALOG_SHA': training['source_manifest_sha256'], 'ADMITTED': admitted,
        'MAX_PATCH_BYTES': MAX_PATCH_BYTES, 'TASK_KEYS': TASK_KEYS, 'SCREENING': screening,
        'HOLDOUT': holdout, 'SHAPED_GRPO': shaped_grpo, 'GRPO_GROUP_KWARGS': group_kwargs,
        'REPO_WHEELS': {
            repo: {name: digest for name, digest in dependencies.items() if name.startswith(prefixes)}
            for repo, prefixes in [('fastapi/fastapi', fastapi), ('psf/requests', requests)]
        },
    }
    inherited = (FILES / 'replay.py').read_text()
    imports = inherited.split('def unpack_inputs(', 1)[0].replace(
        'from hashlib import sha256', 'from hashlib import file_digest, sha256',
    ).replace('from tempfile import TemporaryDirectory', 'from tempfile import TemporaryDirectory, mkdtemp')
    install = inherited[inherited.index('def install_harness('):inherited.index('def junit_totals(')]
    values = '\n'.join(f'{key} = {value!r}' for key, value in constants.items())
    target = (smoke,) if not is_pilot else (install_pilot_wheels, verify_model_mount, package_grpo_submission, train_verified)
    functions = '\n\n'.join(inspect.getsource(func) for func in (
        validate_split, snapshot_inputs, testcase_statuses, testcase_fingerprint, report_counts,
        reward, shaped_reward, classify_replay, _normalize_hunks, normalize_plain_diff,
        normalize_prefixed_diff, touches_protected_test_harness, diff_text, replay_locked,
        score_patch, prepare_replay, repo_manager, make_prompt,
        *target,
    ))
    invocation = 'asyncio.run(smoke(work, OUTPUT, ADMITTED))'
    install_training = ''
    if is_pilot:
        pilot_evidence['module_sha256'] = {name: sha256(code.encode()).hexdigest() for name, code in modules.items()}
        pilot_evidence['training_wheels'] = {'dataset': PILOT_WHEEL_SOURCE, 'hashes': PILOT_WHEELS}
        install_training = f"install_pilot_wheels(INPUT, {PILOT_WHEEL_SOURCE!r}, {PILOT_WHEELS!r})"
        invocation = f"""(OUTPUT / 'grpo-pilot-provenance.json').write_text(json.dumps({pilot_evidence!r}, indent=2) + '\\n')
    asyncio.run(train_verified(work, OUTPUT, ADMITTED, {mount!r}))"""
    program = f"""{imports}
from difflib import unified_diff
{install}
{values}
{functions}
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
install_harness()
{install_training}
{embedded_jail()}
for filename, module in {modules!r}.items():
    (jail_modules / filename).write_text(module)
OUTPUT.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(prefix='grpo-reward-inputs-') as directory:
    work = Path(directory)
    (work / 'tasks.jsonl').symlink_to(DATA / 'tasks.jsonl')
    (work / 'sample_submission').symlink_to(DATA / 'sample_submission', target_is_directory=True)
    for record in ADMITTED:
        for entry in record['snapshot_inputs'].values():
            relative = Path(entry['path'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Invalid staged snapshot path')
            target = work / 'snapshots' / relative
            if not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(DATA / 'snapshots' / relative, target)
    {invocation}
"""
    ast.parse(program)
    metadata = json.loads((FILES / 'kernel-metadata.json').read_bytes())
    metadata.update(id='aakashv100/gemma-verifier-grpo-reward-smoke',
                    title='Gemma Verifier GRPO Reward Smoke', code_file='grpo-reward-smoke.py')
    if is_pilot:
        metadata.update(id='aakashv100/gemma-verifier-grpo-pilot',
                        title='Gemma Verifier GRPO Pilot', enable_gpu=True,
                        model_sources=[MODEL_REFERENCE],
                        code_file='grpo-pilot-run.py')
        metadata['dataset_sources'].append(PILOT_WHEEL_SOURCE)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / metadata['code_file']).write_text(program)
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return sha256(program.encode()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--pilot-controls', type=Path)
    parser.add_argument('--model-mount', type=Path)
    parser.add_argument('--use-saved-preflight', action='store_true',
                        help='Build GRPO pilot directly from committed grpo-pilot-readiness.json')
    parser.add_argument('--shaped-grpo', action='store_true',
                        help='Enable Dr. GRPO + DAPO clip_high + bounded shaped verifier rewards')
    args = parser.parse_args()
    print(build(
        args.destination, args.pilot_controls, args.model_mount,
        shaped_grpo=args.shaped_grpo, use_saved_preflight=args.use_saved_preflight,
    ))
