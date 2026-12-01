"""Competition-attached generation sandbox for the pinned Kaggle harness."""

from contextlib import contextmanager
from itertools import count
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from uuid import uuid4

from swegemma import SwegemmaContext
from swegemma.harness.container_setup import ContainerSetupError
from swegemma.sandbox.base import ExecResult

import jail_exec


@contextmanager
def workspace_entry(root, target):
    path = PurePosixPath(target)
    parts = path.parts
    if not path.is_absolute() or len(parts) < 2 or parts[1] not in {'workspace', 'tmp'} or '..' in parts:
        raise ValueError('File transfer requires a workspace or scratch file')
    directory = path.parent if len(parts) > 2 else path
    descriptors = [os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)]
    try:
        for part in directory.parts[1:]:
            descriptors.append(os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptors[-1],
            ))
        yield descriptors[-1], path.name if len(parts) > 2 else ''
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def regular_file(info):
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError('File transfer requires an ordinary unlinked file')


class SubprocessManager:
    # Keep the pinned harness's subprocess setup branch, which uses pre-staged dependencies.
    def __init__(self, runtime, *, timeout_seconds=60):
        self.runtime = Path(runtime).resolve(strict=True)
        self.timeout_seconds = timeout_seconds
        self._sessions = {}
        self._uids = count(60000)
        self._lock = threading.RLock()

    def start(self):
        with self._lock:
            uid = next(self._uids)
            if uid > 64999:
                raise ContainerSetupError('Task identity range exhausted')
            root = Path(tempfile.mkdtemp(prefix='swegemma-jail-', dir=self.runtime.parent))
            sandbox_id = uuid4().hex
            try:
                shutil.copytree(self.runtime, root, symlinks=True, copy_function=os.link, dirs_exist_ok=True)
                root.chmod(0o755)
                for name in ('workspace', 'tmp'):
                    directory = root / name
                    directory.mkdir(mode=0o700)
                    os.chown(directory, uid, uid)
                settings = root / 'tmp/gitconfig'
                settings.write_text('[user]\n\tname = Gemma Sandbox\n\temail = sandbox@example.invalid\n')
                os.chown(settings, uid, uid)
                self._sessions[sandbox_id] = (root, uid)
                probe = self.exec(sandbox_id, 'test -w /workspace && test ! -e /kaggle && test ! -e /proc')
                if probe.exit_code != 0:
                    raise ContainerSetupError(f'Task jail failed startup: {probe.stderr}')
                return sandbox_id
            except Exception:
                self._sessions.pop(sandbox_id, None)
                shutil.rmtree(root, ignore_errors=True)
                raise

    def stop(self, sandbox_id):
        with self._lock:
            root, _ = self._sessions.pop(sandbox_id)
            shutil.rmtree(root)

    def cleanup_all(self):
        errors = []
        with self._lock:
            for sandbox_id in list(self._sessions):
                try:
                    self.stop(sandbox_id)
                except Exception as error:
                    errors.append(f'{sandbox_id}: {type(error).__name__}: {error}')
        if errors:
            raise RuntimeError('Failed to clean up sandbox(es): ' + '; '.join(errors))

    def exec(self, sandbox_id, command, *, timeout=None):
        return self._exec(sandbox_id, command, timeout, file_limit=jail_exec.COMMAND_FILE_LIMIT)

    def _exec(self, sandbox_id, command, timeout, *, file_limit):
        with self._lock:
            root, uid = self._sessions[sandbox_id]
            started = time.monotonic()
            try:
                result = jail_exec.run_in_root(
                    Path(jail_exec.__file__), root, uid, command,
                    timeout=self.timeout_seconds if timeout is None else timeout,
                    file_limit=file_limit,
                )
            except subprocess.TimeoutExpired:
                return ExecResult(exit_code=124, timed_out=True, duration_seconds=time.monotonic() - started)
            return ExecResult(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr,
                              duration_seconds=time.monotonic() - started)

    def extract_archive_to_container(self, sandbox_id, source, target):
        # The pinned harness calls this host-side hook only for a staged checkout.
        source = Path(source).resolve(strict=True)
        if (target != '/workspace' or not source.is_relative_to(self.runtime.parent / 'snapshots')
                or not source.name.endswith(('.tgz', '.tar.gz')) or not source.is_file()):
            raise ContainerSetupError('Snapshot extraction requires a staged checkout archive')
        with self._lock:
            self.copy_to(sandbox_id, source, '/tmp')
            archive = shlex.quote(f'/tmp/{source.name}')
            result = self._exec(
                sandbox_id, f'tar --no-same-owner -xzf {archive} -C /workspace && rm -f {archive}',
                None, file_limit=jail_exec.SNAPSHOT_FILE_LIMIT,
            )
            if result.exit_code != 0:
                raise ContainerSetupError(f'Failed to extract snapshot {source.name}: {result.stderr or result.stdout}')
            return True

    def copy_to(self, sandbox_id, source, target):
        source = Path(source)
        with self._lock:
            root, uid = self._sessions[sandbox_id]
            target = str(target)
            if target.endswith('/') or target in ('/workspace', '/tmp'):
                target = str(PurePosixPath(target) / source.name)
            with workspace_entry(root, target) as (directory, name):
                mode = 0o600
                try:
                    current = os.stat(name, dir_fd=directory, follow_symlinks=False)
                except FileNotFoundError:
                    pass
                else:
                    regular_file(current)
                    mode = stat.S_IMODE(current.st_mode) & 0o777
                staged = f'.swegemma-{uuid4().hex}'
                descriptor = os.open(staged, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                                     0o600, dir_fd=directory)
                try:
                    with os.fdopen(descriptor, 'wb') as destination, source.open('rb') as incoming:
                        shutil.copyfileobj(incoming, destination)
                        os.fchown(destination.fileno(), uid, uid)
                        os.fchmod(destination.fileno(), mode)
                    os.replace(staged, name, src_dir_fd=directory, dst_dir_fd=directory)
                finally:
                    try:
                        os.unlink(staged, dir_fd=directory)
                    except FileNotFoundError:
                        pass

    def copy_from(self, sandbox_id, source, target):
        with self._lock:
            root, _ = self._sessions[sandbox_id]
            with workspace_entry(root, source) as (directory, name):
                descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                with os.fdopen(descriptor, 'rb') as incoming:
                    regular_file(os.fstat(incoming.fileno()))
                    with Path(target).open('wb') as destination:
                        shutil.copyfileobj(incoming, destination)


class JailContext(SwegemmaContext):
    def create_tools(self):
        state = self.docker.exec(
            self.container_id,
            'set -e; tag=$(git rev-parse --verify _swegemma_baseline); '
            'head=$(git rev-parse HEAD); status=$(git status --porcelain); '
            'test "$tag" = "$head" && test -z "$status"',
        )
        if state.exit_code != 0:
            raise ContainerSetupError('Jailed generation requires a clean, tagged baseline')
        return super().create_tools()
