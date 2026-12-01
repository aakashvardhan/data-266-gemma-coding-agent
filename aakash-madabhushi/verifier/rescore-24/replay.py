"""Score frozen benchmark candidates in clean CPU verification sandboxes."""

import asyncio
from dataclasses import replace
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch
from xml.etree import ElementTree
from zipfile import ZipFile

INPUT = Path('/kaggle/input')
DATA = INPUT / 'competitions/gemma-4-developer-agent'
WHEELHOUSE = INPUT / 'datasets/metric/gemma-4-developer-agent-wheelhouse'
OUTPUT = Path('/kaggle/working/results')
INPUT_SLUG = 'gemma-verifier-replay-inputs'
LOCK_SHA = '8823e89be6faf8d073afd32d7e3b7bca870283beafac8f8b9db615b9ba2fff8d'
BUNDLE_SHA = '3fa02d275a5dc3e44ca0b0440c26b07f2d8c2addd6de28f2f8cbb8fd74349a3d'
HARNESS_SHA = '9ad876581f3acde8ec3c369858f0834e2b9f41a3cffce3ca42f09cb090aea9d3'
SMOKE_ONLY = False
SMOKE_TASKS = {'fastapi_12942', 'fastapi_14953', 'requests_6589', 'httpx_3672'}
TEST_ENV = 'PYTHONPATH=/workspace/src:/workspace PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1'
PIP_ENV = os.environ | {'PIP_CONFIG_FILE': '/dev/null', 'PIP_DISABLE_PIP_VERSION_CHECK': '1'}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def unpack_inputs(destination):
    roots = [INPUT / 'datasets' / 'aakashv100' / INPUT_SLUG, INPUT / INPUT_SLUG]
    source = next(path for path in roots if path.is_dir())
    archive = source / 'replay-inputs.zip'
    if archive.is_file():
        assert sha256(archive.read_bytes()).hexdigest() == BUNDLE_SHA
        with ZipFile(archive) as zipped:
            zipped.extractall(destination)
        source = destination
    raw = (source / 'replay-lock.json').read_bytes()
    assert sha256(raw).hexdigest() == LOCK_SHA
    lock = json.loads(raw)
    for name, digest in lock['test_wheels'].items():
        assert sha256((source / 'wheels' / name).read_bytes()).hexdigest() == digest, name
    assert len(lock['ordered_tasks']) == 24
    assert sum('diff_sha256' in row for row in lock['ordered_tasks']) == 18
    for row in lock['ordered_tasks']:
        if 'diff_sha256' in row:
            frozen = source / 'diffs' / (row['instance_id'] + '.diff')
            assert sha256(frozen.read_bytes()).hexdigest() == row['diff_sha256']
    return source, lock


def install_harness():
    assert sys.version_info[:2] == (3, 12), sys.version
    harness = WHEELHOUSE / 'swegemma-0.2.11-py3-none-any.whl'
    assert sha256(harness.read_bytes()).hexdigest() == HARNESS_SHA
    wheels = [
        harness,
        *[next(WHEELHOUSE.glob(name + '-*.whl')) for name in (
            'adk_eval_core', 'adk_submission', 'google_adk', 'google_genai',
        )],
    ]
    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
         '--force-reinstall', *map(str, wheels)],
        env=PIP_ENV, check=True, timeout=120,
    )


def junit_totals(report):
    suites = list(ElementTree.fromstring(report).iter('testsuite'))
    return {
        key: sum(int(suite.get(key, '0')) for suite in suites)
        for key in ('tests', 'failures', 'errors', 'skipped')
    }


async def run_case(manager, config, task, record, arm, candidate, wheels, dependencies):
    from swegemma import resolve_task_snapshot_paths
    from swegemma.harness import verification

    folder = OUTPUT / task.instance_id / arm
    folder.mkdir(parents=True, exist_ok=True)
    row = {
        'instance_id': task.instance_id,
        'repo': task.repo,
        'base_commit': task.base_commit,
        'arm': arm,
        'diff_sha256': sha256(candidate).hexdigest() if candidate else None,
        'phase': 'snapshot setup',
    }
    module = task.repo_name
    original_extract = verification.extract_snapshot
    original_exec = verification.sandbox_exec
    snapshot, base_snapshot, incremental = resolve_task_snapshot_paths(
        config.snapshots_dir, task.instance_id, task.repo,
    )

    def prepare(docker, sandbox_id, *args, **kwargs):
        original_extract(docker, sandbox_id, *args, **kwargs)
        paths = docker.sandboxes[sandbox_id]
        workspace = paths['workspace']
        git = ['git', '-C', str(workspace)]
        row['snapshot_head'], row['snapshot_tree'] = subprocess.check_output(
            git + ['rev-parse', 'HEAD', 'HEAD^{tree}'], text=True, timeout=10,
        ).splitlines()
        prior_head = record.get('original_replay_head')
        if prior_head and row['snapshot_head'] != prior_head:
            raise verification.ContainerSetupError('Snapshot HEAD differs from the original replay')
        if candidate:
            row['phase'] = 'strict patch check'
            check = subprocess.run(git + ['apply', '--check', '-'], input=candidate,
                                   capture_output=True, timeout=10)
            row['strict_apply_exit_code'] = check.returncode
            if check.returncode:
                raise verification.ContainerSetupError(check.stderr.decode(errors='replace'))
        if dependencies:
            row['phase'] = 'test dependency setup'
            installed = subprocess.run(
                [sys.executable, '-m', 'pip', '--python', str(paths['venv'] / 'bin/python3'),
                 'install', '--no-index', '--only-binary=:all:', '--find-links', str(wheels),
                 '--report', str(folder / 'dependencies.json'), *dependencies],
                env=PIP_ENV, capture_output=True, text=True, timeout=90,
            )
            (folder / 'dependency-setup.log').write_text(installed.stdout + installed.stderr)
            row['dependency_exit_code'] = installed.returncode
            if installed.returncode:
                raise verification.ContainerSetupError('Pinned test dependency installation failed')
        row['phase'] = 'candidate and official test setup'

    async def run_pytest(docker, sandbox_id, command, **kwargs):
        if 'python3 -s -m pytest ' not in command:
            return await original_exec(docker, sandbox_id, command, **kwargs)
        row['phase'] = 'import probe'
        probe = f"""from importlib.util import find_spec
from pathlib import Path
spec = find_spec({module!r})
origin = Path(spec.origin).resolve() if spec and spec.origin else None
print(origin)
assert origin is not None and origin.is_relative_to(Path.cwd().resolve()), origin
"""
        checked = await original_exec(
            docker, sandbox_id,
            f'cd /workspace && {TEST_ENV} python3 -s -c {shlex.quote(probe)}',
            timeout=20,
        )
        row['import_origin'] = checked.stdout.strip()
        row['import_probe_exit_code'] = checked.exit_code
        if checked.exit_code:
            (folder / 'import-probe.log').write_text(checked.stdout + checked.stderr)
            raise verification.ContainerSetupError('Package origin is outside the snapshot or unavailable')
        row['phase'] = 'pytest'
        command = command.replace('PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1', TEST_ENV, 1)
        result = await original_exec(docker, sandbox_id, command, **kwargs)
        report = re.search(r'--junitxml=(/tmp/_swegemma_junit_[a-f0-9]+\.xml)', command)
        if report:
            captured = await original_exec(docker, sandbox_id, f'cat {shlex.quote(report[1])}')
            if captured.exit_code == 0 and captured.stdout.strip():
                (folder / 'junit.xml').write_text(captured.stdout, encoding='utf-8')
                try:
                    row['junit'] = junit_totals(captured.stdout)
                except ElementTree.ParseError:
                    row['junit_error'] = 'Malformed JUnit XML'
        return result

    started = time.perf_counter()
    try:
        with (
            patch.object(verification, 'extract_snapshot', prepare),
            patch.object(verification, 'sandbox_exec', run_pytest),
        ):
            result = await verification.verify_task(
                manager, config, task, snapshot,
                base_snapshot_path=base_snapshot, patch_path=incremental,
                agent_patch=candidate.decode('utf-8'), start_time=started,
            )
        row.update(resolved=result.resolved, test_exit_code=result.test_exit_code, error=result.error)
        (folder / 'verification.log').write_text(result.test_output, encoding='utf-8')
    except Exception as error:
        row.update(resolved=False, test_exit_code=None, error=f'{type(error).__name__}: {error}')
        logging.exception('Verification stopped during %s for %s/%s', row['phase'], task.instance_id, arm)

    row['total_seconds'] = time.perf_counter() - started
    write_json(folder / 'metrics.json', row)
    print(json.dumps(row), flush=True)
    return row


async def replay(source, lock):
    from adk_submission import ModelRegistry
    from swegemma import EvalConfig, SubprocessManager, load_tasks

    tasks_path = DATA / 'tasks.jsonl'
    assert sha256(tasks_path.read_bytes()).hexdigest() == lock['task_source_sha256']
    tasks = {task.instance_id: task for task in load_tasks(tasks_path)}
    config = EvalConfig(
        tasks_path=tasks_path, snapshots_dir=DATA / 'snapshots',
        results_dir=OUTPUT, submission_dir=DATA / 'sample_submission', models=ModelRegistry(),
        sandbox='subprocess', wheels_dir=DATA / 'wheels',
        timeout_seconds=60, verification_timeout_seconds=300,
    )
    manager = SubprocessManager(timeout_seconds=60)
    rows = []
    for record in lock['ordered_tasks']:
        issue = record['instance_id']
        if SMOKE_ONLY and issue not in SMOKE_TASKS:
            continue
        task = replace(tasks[issue], patch='', hints_text='')
        assert (task.base_commit, task.repo) == (record['base_commit'], record['repo'])
        dependencies = lock['dependencies'].get(task.repo, [])
        rows.append(await run_case(manager, config, task, record, 'empty', b'',
                                   source / 'wheels', dependencies))
        if 'diff_sha256' in record:
            diff = (source / 'diffs' / (issue + '.diff')).read_bytes()
            rows.append(await run_case(manager, config, task, record, 'candidate', diff,
                                       source / 'wheels', dependencies))
        write_json(OUTPUT / 'replay-metrics.json', rows)
    assert len(rows) == (8 if SMOKE_ONLY else 42)


if __name__ == '__main__':
    os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    install_harness()
    with TemporaryDirectory(prefix='gemma-replay-inputs-') as temp:
        source, lock = unpack_inputs(Path(temp))
        shutil.copyfile(source / 'replay-lock.json', OUTPUT / 'replay-lock.json')
        asyncio.run(replay(source, lock))
