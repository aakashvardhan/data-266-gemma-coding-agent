"""Run one agent shell command in a prepared, private task root."""

import ctypes
import errno
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile

CAPTURE_LIMIT = 16 * 1024 * 1024
COMMAND_FILE_LIMIT = 256 * 1024 * 1024
SNAPSHOT_FILE_LIMIT = 512 * 1024 * 1024


def run_in_root(launcher, root, uid, command, timeout, *, file_limit=COMMAND_FILE_LIMIT):
    argv = [sys.executable, '-I', str(launcher), str(root), str(uid), str(file_limit), command]
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                              env={}, start_new_session=True) as process:
            try:
                exit_code = process.wait(timeout=timeout)
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        stdout.seek(0)
        stderr.seek(0)
        output, errors = stdout.read(CAPTURE_LIMIT + 1), stderr.read(CAPTURE_LIMIT + 1)
        if max(len(output), len(errors)) > CAPTURE_LIMIT:
            return subprocess.CompletedProcess(argv, 125, '', 'Sandbox command exceeded the capture limit')
        return subprocess.CompletedProcess(
            argv, exit_code, output.decode(errors='replace'), errors.decode(errors='replace'),
        )


def restrict_process():
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))

    seccomp = ctypes.CDLL('libseccomp.so.2')
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    filters = seccomp.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not filters:
        raise RuntimeError('Could not initialize command restrictions')
    try:
        # The harness owns the command process group. Tool code needs no host network.
        deny = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO
        for name in (b'socket', b'connect', b'io_uring_setup', b'setpgid', b'setsid'):
            syscall = seccomp.seccomp_syscall_resolve_name(name)
            if syscall < 0 or seccomp.seccomp_rule_add(filters, deny, syscall, 0) != 0:
                raise RuntimeError(f'Could not install command restriction for {name.decode()}')
        if seccomp.seccomp_load(filters) != 0:
            raise RuntimeError('Could not enforce command restrictions')
    finally:
        seccomp.seccomp_release(filters)


def exec_in_root(root, uid, file_limit, command):
    root = root.resolve(strict=True)
    if (uid < 60000 or uid > 64999 or root == Path('/') or not (root / 'workspace').is_dir()
            or (root / 'proc').exists()):
        raise ValueError('Expected a task root with a workspace and no proc filesystem')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))
    for entry in os.listdir('/proc/self/fd'):
        descriptor = int(entry)
        if descriptor > 2:
            try:
                os.close(descriptor)
            except OSError as error:
                if error.errno != errno.EBADF:
                    raise
    restrict_process()
    os.chroot(root)
    os.chdir('/workspace')
    os.setgroups([])
    os.setresgid(uid, uid, uid)
    os.setresuid(uid, uid, uid)
    environment = {
        'HOME': '/workspace',
        'PATH': '/venv/bin:/usr/local/bin:/usr/bin:/bin',
        'TMPDIR': '/tmp',
        'VIRTUAL_ENV': '/venv',
        'LANG': 'C.UTF-8',
        'PYTHONPATH': '/workspace/src:/workspace',
        'PYTHONNOUSERSITE': '1',
        'GIT_CONFIG_NOSYSTEM': '1',
        'GIT_CONFIG_GLOBAL': '/tmp/gitconfig',
    }
    os.execve('/bin/bash', ['bash', '--noprofile', '--norc', '-c', command], environment)


if __name__ == '__main__':
    jail_root, sandbox_uid, file_limit, shell_command = sys.argv[1:]
    exec_in_root(Path(jail_root), int(sandbox_uid), int(file_limit), shell_command)
