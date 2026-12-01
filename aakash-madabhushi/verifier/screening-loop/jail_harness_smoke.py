"""Exercise the pinned harness tools on a synthetic repository inside the jail."""

from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import time

from swegemma import SwegemmaContext
from swegemma.harness.container_setup import (
    ContainerSetupError,
    extract_snapshot,
    setup_baseline_commit,
    setup_git_exclude,
    setup_workspace_test_config,
)
from swegemma.sandbox.base import ExecResult

from jail_exec import run_in_root
from jail_smoke import CATALOG, LAUNCHER, TEST_UID, stage_binary


def stage_test_runtime(root):
    for name in ('bash', 'git', 'tar', 'gzip', 'rm', 'mkdir', 'cat', 'sleep'):
        binary = shutil.which(name)
        if not binary:
            raise RuntimeError(f'Missing runtime command {name}')
        stage_binary(root, binary)
    if not (root / 'bin/bash').exists():
        (root / 'bin').mkdir(exist_ok=True)
        (root / 'bin/bash').symlink_to(shutil.which('bash'))
    stage_binary(root, sys.executable)
    standard = Path(sysconfig.get_path('stdlib'))
    purelib = Path(sysconfig.get_path('purelib'))
    shutil.copytree(
        standard, root / standard.relative_to('/'),
        ignore=shutil.ignore_patterns('site-packages', 'dist-packages', '__pycache__', 'sitecustomize.py'),
        dirs_exist_ok=True,
    )
    for extension in standard.glob('lib-dynload/*.so'):
        stage_binary(root, str(extension))
    for name in ('pytest', '_pytest', 'pluggy', 'packaging', 'iniconfig', 'pygments', 'py'):
        module = importlib.util.find_spec(name)
        if module is None or module.origin is None:
            raise RuntimeError(f'Missing test dependency {name}')
        site = root / purelib.relative_to('/')
        site.mkdir(parents=True, exist_ok=True)
        origin = Path(module.origin)
        if module.submodule_search_locations is None:
            shutil.copyfile(origin, site / origin.name)
        else:
            shutil.copytree(
                origin.parent, site / origin.parent.name,
                ignore=shutil.ignore_patterns('__pycache__'),
            )
    if not (root / 'usr/local/bin/python3').exists():
        python_bin = root / 'usr/local/bin'
        python_bin.mkdir(parents=True, exist_ok=True)
        (python_bin / 'python3').symlink_to(sys.executable)
    dev = root / 'dev'
    dev.mkdir(exist_ok=True)
    os.mknod(dev / 'null', stat.S_IFCHR | 0o666, os.makedev(1, 3))
    (dev / 'null').chmod(0o666)


class FixtureSandbox:
    """File and command bridge for one synchronous smoke test."""

    def __init__(self, root):
        self.root = root

    def exec(self, sandbox_id, command, *, timeout=None):
        assert sandbox_id == 'fixture'
        try:
            result = run_in_root(LAUNCHER, self.root, TEST_UID, command, timeout=timeout or 30)
        except subprocess.TimeoutExpired:
            return ExecResult(exit_code=124, timed_out=True)
        return ExecResult(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)

    def fixture_path(self, guest):
        path = PurePosixPath(guest)
        if not path.is_absolute() or len(path.parts) < 2 or path.parts[1] not in {'workspace', 'tmp'}:
            raise ValueError('Copy path is outside the fixture workspace or temp directory')
        current = self.root
        for part in path.parts[1:]:
            current = current / part
            if part == '..' or current.is_symlink():
                raise ValueError('Copy path includes a symlink or a parent component')
        return current

    def copy_to(self, sandbox_id, source, guest):
        assert sandbox_id == 'fixture'
        source = Path(source)
        target = self.fixture_path(guest)
        if target.is_dir() or str(guest).endswith('/'):
            target = self.fixture_path(PurePosixPath(guest) / source.name)
        if target.exists() and not target.is_file():
            raise ValueError('Expected a regular fixture destination')
        mode = target.stat().st_mode & 0o777 if target.exists() else 0o600
        shutil.copyfile(source, target)
        os.chown(target, TEST_UID, TEST_UID)
        target.chmod(mode)

    def copy_from(self, sandbox_id, guest, target):
        assert sandbox_id == 'fixture'
        source = self.fixture_path(guest)
        if not source.is_file():
            raise ValueError('Expected a regular fixture file')
        shutil.copyfile(source, target)


def checked_command(manager, command):
    result = manager.exec('fixture', command)
    assert result.exit_code == 0, result.stdout + result.stderr
    return result.stdout


def verified_baseline(manager):
    setup_baseline_commit(manager, 'fixture')
    state = manager.exec(
        'fixture', 'test "$(git rev-parse --verify _swegemma_baseline)" = "$(git rev-parse HEAD)"'
                   ' && test -z "$(git status --porcelain)"',
    )
    if state.exit_code != 0:
        raise ContainerSetupError('The fixture needs a clean tagged baseline')


def smoke_harness():
    assert CATALOG.is_file()
    with tempfile.TemporaryDirectory(prefix='jail-harness-smoke-') as directory:
        parent = Path(directory)
        root = parent / 'root'
        root.mkdir()
        for name in ('workspace', 'tmp'):
            writable = root / name
            writable.mkdir(mode=0o700)
            os.chown(writable, TEST_UID, TEST_UID)
        stage_test_runtime(root)
        manager = FixtureSandbox(root)
        snapshot = parent / 'fixture.tgz'
        source = parent / 'source'
        source.mkdir()
        (source / 'arithmetic.py').write_text('def value():\n    return 1\n')
        (source / 'test_arithmetic.py').write_text('from arithmetic import value\n\ndef test_value():\n    assert value() == 2\n')
        with tarfile.open(snapshot, 'w:gz') as bundle:
            bundle.add(source / 'arithmetic.py', arcname='arithmetic.py')
            bundle.add(source / 'test_arithmetic.py', arcname='test_arithmetic.py')
        invalid = parent / 'broken.tgz'
        invalid.write_text('not a snapshot')
        try:
            extract_snapshot(manager, 'fixture', invalid)
        except ContainerSetupError:
            pass
        else:
            raise AssertionError('The pinned harness accepted a corrupt snapshot')
        extract_snapshot(manager, 'fixture', snapshot)
        checked_command(manager, 'git init -q')
        setup_git_exclude(manager, 'fixture')
        setup_workspace_test_config(manager, 'fixture', repo='example/fixture')
        try:
            verified_baseline(manager)
        except ContainerSetupError:
            pass
        else:
            raise AssertionError('Baseline creation succeeded with no configured Git identity')
        checked_command(manager, 'git config user.name Fixture && git config user.email fixture@example.invalid')
        verified_baseline(manager)

        ctx = SwegemmaContext(docker_manager=manager, container_id='fixture', repo='example/fixture')
        ctx.start_agent_session()
        tools = ctx.create_tools()
        initial = tools['read_file'](filepath='arithmetic.py')
        assert initial['status'] == 'ok' and 'return 1' in initial['content'], initial
        initial_test = tools['run_command'](command='python3 -m pytest -q')
        assert initial_test['status'] == 'error' and '1 failed' in str(initial_test), initial_test
        edit = tools['edit_file'](filepath='arithmetic.py', old_string='return 1', new_string='return 2')
        assert edit['status'] == 'ok', edit
        result = tools['run_command'](command='python3 -m pytest -q')
        assert result['status'] == 'ok' and '1 passed' in result['stdout'], result
        reserved = tools['run_command'](command=f'cat {CATALOG}')
        assert reserved['status'] == 'error' and 'No such file or directory' in str(reserved), reserved
        outside = parent / 'outside.txt'
        outside.write_text('fixture decoy')
        (root / 'workspace/outside-link').symlink_to(outside)
        refused = tools['read_file'](filepath='outside-link')
        assert refused['status'] == 'error' and 'fixture decoy' not in str(refused), refused
        refused_edit = tools['edit_file'](
            filepath='outside-link', old_string='fixture decoy', new_string='changed the outside file',
        )
        assert refused_edit['status'] == 'error' and outside.read_text() == 'fixture decoy'
        refused_write = tools['write_file'](filepath='outside-link', content='changed the outside file')
        assert refused_write['status'] == 'error' and outside.read_text() == 'fixture decoy'
        (root / 'workspace/outside-link').unlink()

        checked_command(manager, "printf '%s' 'jail decoy' > /tmp/decoy")
        workspace = root / 'workspace'
        (workspace / 'linked-file').symlink_to('/tmp/decoy')
        (workspace / 'linked-directory').symlink_to('/tmp', target_is_directory=True)
        assert checked_command(manager, 'cat linked-file linked-directory/decoy') == 'jail decoyjail decoy'
        for path in ('linked-file', 'linked-directory/decoy'):
            assert tools['read_file'](filepath=path)['status'] == 'error'
            assert tools['edit_file'](filepath=path, old_string='jail decoy', new_string='changed')['status'] == 'error'
            assert tools['write_file'](filepath=path, content='changed')['status'] == 'error'
        assert (root / 'tmp/decoy').read_text() == 'jail decoy'
        (workspace / 'linked-file').unlink()
        (workspace / 'linked-directory').unlink()
        assert tools['read_file'](filepath='arithmetic.py')['status'] == 'ok'
        short_session = SwegemmaContext(docker_manager=manager, container_id='fixture', max_exec_seconds=1)
        short_session.start_agent_session()
        started = time.monotonic()
        timed_out = short_session.create_tools()['run_command'](
            command=': > /tmp/command-started; sleep 3; : > /tmp/command-finished',
        )
        elapsed = time.monotonic() - started
        assert timed_out.get('error_type') == 'TimeoutExceeded', timed_out
        assert (root / 'tmp/command-started').is_file() and elapsed < 3, elapsed
        time.sleep(3.2)
        assert not (root / 'tmp/command-finished').exists()
        submitted = tools['submit_patch']()
        patch = ctx.submitted_patch or ''
        assert submitted['status'] == 'ok' and patch.count('diff --git ') == 1, submitted
        assert '-    return 1' in patch and '+    return 2' in patch, patch
        assert (root / 'workspace/arithmetic.py').stat().st_uid == TEST_UID
        subprocess.run(
            ['git', 'apply', '--check', '-'], cwd=source, input=patch, text=True, check=True, timeout=10,
        )
        patch_hash = sha256(patch.encode()).hexdigest()
    assert not root.exists()
    return {'pinned_tools_passed': True, 'catalog_mounted': True, 'before': '1 failed', 'after': '1 passed',
            'corrupt_snapshot_rejected': True, 'missing_baseline_rejected': True,
            'file_tools_rejected_symlink': True, 'live_command_timeout_and_cleanup': True,
            'file_tool_refusal_with_reachable_target': True, 'timeout_seconds_observed': elapsed,
            'clean_patch_apply_check': True, 'fixture_diff_sha256': patch_hash}


if __name__ == '__main__':
    evidence = smoke_harness()
    Path('/kaggle/working/jail-harness-smoke.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print(json.dumps(evidence), flush=True)
