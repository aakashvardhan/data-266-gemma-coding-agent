"""Run pinned generation setup and controlled tool calls on two frozen CPU checkouts."""

import asyncio
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shlex
import tarfile
import time
from unittest.mock import patch

from adk_submission import ModelRegistry
from swegemma import EvalConfig, resolve_task_snapshot_paths
from swegemma.harness import agent_runner
from swegemma.harness.container_setup import ContainerSetupError, extract_snapshot
from swegemma.models import Task

from jail_exec import COMMAND_FILE_LIMIT, SNAPSHOT_FILE_LIMIT
from jail_manager import JailContext
from jail_runtime import runtime_fingerprint


TEST_FILES = (
    'tests/test_jsonable_encoder.py', 'tests/test_types.py', 'tests/test_simple_inheritance.py',
    'tests/test_get_request_body.py', 'tests/test_extra_routes.py',
)
EXPECTED_HEAD = {
    'fastapi_15745': 'c33a827f16ea5fae00654083dc217fa029bff387',
    'fastapi_14266': 'f5620330aee0cd95db29764068a13f945a07ea3a',
}
CATALOG = '/kaggle/input/competitions/gemma-4-developer-agent/tasks.jsonl'
FAILED_PACK = '.git/objects/pack/pack-1b00c70ef16f757f02cdb1120eccd561c93707f5.pack'


class ToolProbeFinished(BaseException):
    """Stop the pinned runner after exercising its setup and bound tools."""


def checked(result):
    if result.exit_code != 0:
        raise AssertionError(result.stdout[-3000:] + result.stderr[-3000:])
    return result.stdout


def reproduce_original_cap(manager, config, task, evidence):
    snapshot, base, delta = resolve_task_snapshot_paths(config.snapshots_dir, task.instance_id, task.repo)
    archive = base or snapshot
    assert archive.name == 'fastapi_15745.tgz', archive.name
    with archive.open('rb') as stream:
        evidence['archive_sha256'] = file_digest(stream, 'sha256').hexdigest()
    with tarfile.open(archive, 'r|gz') as tar:
        member = next(item for item in tar if item.name.removeprefix('./') == FAILED_PACK)
    evidence['pack_bytes'] = member.size
    sandbox_id = manager.start()
    try:
        root, _ = manager._sessions[sandbox_id]
        filesystem = os.statvfs(root)
        evidence.update(free_bytes=filesystem.f_bavail * filesystem.f_frsize, free_inodes=filesystem.f_favail)
        with patch.object(manager, 'extract_archive_to_container', None):
            try:
                extract_snapshot(manager, sandbox_id, snapshot, base_snapshot_path=base, patch_path=delta)
            except ContainerSetupError as error:
                evidence['original_error'] = str(error)
        written = root / 'workspace' / FAILED_PACK
        evidence['original_pack_written_bytes'] = written.stat().st_size if written.exists() else None
    finally:
        manager.stop(sandbox_id)
    assert FAILED_PACK in evidence.get('original_error', ''), evidence
    assert evidence['original_pack_written_bytes'] == COMMAND_FILE_LIMIT < member.size <= SNAPSHOT_FILE_LIMIT, evidence


async def run_case(manager, config, task):
    module = 'fastapi'
    source_file = f'{module}/__init__.py'
    snapshot, base, delta = resolve_task_snapshot_paths(config.snapshots_dir, task.instance_id, task.repo)
    context = JailContext(docker_manager=manager, task=task, budget=config.budget, harness=config.harness)
    observations = {}

    def fixed_tool_probe(*, tool_registry, **unused):
        root, uid = manager._sessions[context.container_id]
        context.start_agent_session()
        observations['uid'] = uid
        observations['root'] = root
        observations['checkout_head'] = checked(manager.exec(context.container_id, 'git rev-parse HEAD')).strip()
        residue = tuple(path.name for path in (root / 'tmp').iterdir()
                        if path.suffix in ('.tgz', '.patch') or path.name == 'setup.py')
        assert not residue, residue
        run = tool_registry['run_command']
        policy = run(command=f'test ! -e {CATALOG} && test ! -e /proc && '
                             'python3 -c "import resource; print(*resource.getrlimit(resource.RLIMIT_FSIZE))"')
        assert policy['status'] == 'ok' and policy['stdout'].strip() == f'{COMMAND_FILE_LIMIT} {COMMAND_FILE_LIMIT}', policy
        observations['catalog_blocked'] = True
        observations['agent_file_limit_bytes'] = COMMAND_FILE_LIMIT
        if task.instance_id == 'fastapi_15745':
            observations['updated_pack_bytes'] = (root / 'workspace' / FAILED_PACK).stat().st_size
        imported = run(command=f'python3 -c "import {module}; print({module}.__file__)"')
        assert imported['status'] == 'ok' and imported['stdout'].startswith('/workspace/'), imported
        files = checked(manager.exec(context.container_id, "git ls-files -- 'tests/test_*.py'")).splitlines()
        test_file = next((path for path in TEST_FILES if path in files), None)
        if test_file is None:
            raise AssertionError(f'Preferred smoke files are absent. Tracked examples: {files[:15]}')
        observations['repository_test_file'] = test_file
        origin = config.results_dir / 'test_jail_checkout_origin.py'
        origin.write_text(
            f'import {module}\n\ndef test_checkout_origin():\n'
            f'    assert {module}.__file__.startswith("/workspace/"), {module}.__file__\n',
        )
        target = f'/workspace/{Path(test_file).parent}/{origin.name}'
        manager.copy_to(context.container_id, origin, target)
        try:
            test = run(command=f'pytest -q {test_file} {target}')
        finally:
            checked(manager.exec(context.container_id, f'rm {shlex.quote(target)}'))
            origin.unlink()
        assert test['status'] == 'ok' and ' passed' in test['stdout'], test
        observations['pytest_checkout_origin_checked'] = True
        observations['repository_test_summary'] = test['stdout'].strip().splitlines()[-1]
        initial = tool_registry['read_file'](filepath=source_file)
        assert initial['status'] == 'ok', initial
        written = run(command=f"printf '\\n# smoke draft\\n' >> {source_file}")
        assert written['status'] == 'ok', written
        edited = tool_registry['edit_file'](
            filepath=source_file, old_string='# smoke draft', new_string='# sandbox smoke',
        )
        assert edited['status'] == 'ok', edited
        assert (root / 'workspace' / source_file).stat().st_uid == uid
        submitted = tool_registry['submit_patch']()
        payload = context.submitted_patch
        assert submitted['status'] == 'ok' and payload, submitted
        assert payload.count('diff --git ') == 1 and f'b/{source_file}' in payload and '+# sandbox smoke' in payload
        fallback = checked(manager.exec(context.container_id, 'git diff --binary _swegemma_baseline'))
        assert payload == fallback
        observations['patch'] = payload
        raise ToolProbeFinished()

    started = time.monotonic()
    with patch.object(agent_runner, 'compile_submission', fixed_tool_probe):
        try:
            _, error, _ = await agent_runner.run_agent_sandbox(
                manager, config, task, snapshot, base_snapshot_path=base, patch_path=delta, context=context,
            )
        except ToolProbeFinished:
            pass
        else:
            raise AssertionError(error or 'The pinned runner did not reach the controlled tool probe')
    assert not observations.pop('root').exists() and not manager._sessions
    payload = observations.pop('patch')
    diff = config.results_dir / f'{task.instance_id}.smoke.diff'
    diff.write_text(payload)
    replay = manager.start()
    try:
        extract_snapshot(manager, replay, snapshot, base_snapshot_path=base, patch_path=delta)
        observations['clean_checkout_head'] = checked(manager.exec(replay, 'git rev-parse HEAD')).strip()
        assert observations['clean_checkout_head'] == EXPECTED_HEAD[task.instance_id], observations
        manager.copy_to(replay, diff, '/tmp/')
        checked(manager.exec(replay, f'git apply --check {shlex.quote("/tmp/" + diff.name)}'))
    finally:
        manager.stop(replay)
    return observations | {
        'instance_id': task.instance_id, 'result': 'pass', 'patch_sha256': sha256(payload.encode()).hexdigest(),
        'task_base_commit': task.base_commit,
        'clean_apply_check': True, 'elapsed_seconds': time.monotonic() - started,
    }


def smoke(data, manager, output, frozen):
    if not __debug__:
        raise RuntimeError('Smoke checks require enabled Python assertions')
    start_digest = runtime_fingerprint(manager.runtime)
    tasks_path = data / 'generation-tasks.jsonl'
    catalog = {}
    for line in tasks_path.read_text().splitlines():
        record = json.loads(line)
        if set(record) != {'instance_id', 'repo', 'base_commit', 'problem_statement', 'hints_text'}:
            raise ValueError('Unexpected generation input fields')
        catalog[record['instance_id']] = Task(**record)
    output.mkdir(parents=True, exist_ok=True)
    config = EvalConfig(
        tasks_path=tasks_path, snapshots_dir=data / 'snapshots', results_dir=output,
        submission_dir=data / 'sample_submission', models=ModelRegistry(), sandbox='subprocess',
        wheels_dir=data / 'wheels', timeout_seconds=60, max_time_minutes=3, max_tool_calls=20, max_turns=50,
    )
    rows = []
    original = {}
    for expected in frozen:
        task = catalog[expected['instance_id']]
        assert (task.repo, task.base_commit) == (expected['repo'], expected['base_commit'])
        try:
            if task.instance_id == 'fastapi_15745':
                reproduce_original_cap(manager, config, task, original)
            row = asyncio.run(run_case(manager, config, task))
            if task.instance_id == 'fastapi_15745':
                assert row['updated_pack_bytes'] == original['pack_bytes'], row
        except Exception as error:
            manager.cleanup_all()
            row = {'instance_id': task.instance_id, 'result': 'failure', 'details': str(error)[-4000:]}
        rows.append(row)
        print(json.dumps(row), flush=True)
    unchanged = runtime_fingerprint(manager.runtime) == start_digest
    passed = all(row['result'] == 'pass' for row in rows)
    distinct = passed and len({row['uid'] for row in rows}) == len(frozen)
    evidence = {'rows': rows, 'original_cap_reproduction': original,
                'runtime_unchanged': unchanged, 'distinct_task_uids': distinct,
                'expected_task_count': len(frozen), 'verdict': 'pass' if unchanged and distinct else 'failure'}
    (output / 'real-snapshot-smoke.json').write_text(json.dumps(evidence, indent=2) + '\n')
    if evidence['verdict'] != 'pass':
        raise RuntimeError('One or more real-snapshot smoke gates failed')
