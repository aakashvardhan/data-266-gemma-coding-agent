"""CPU checks for the unprivileged command boundary on the pinned Kaggle image."""

import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time

from jail_exec import COMMAND_FILE_LIMIT, run_in_root


LAUNCHER = Path(__file__).with_name('jail_exec.py').resolve()
CATALOG = Path('/kaggle/input/competitions/gemma-4-developer-agent/tasks.jsonl')
TEST_UID = 60000


def stage_binary(root, executable):
    paths = {Path(executable)}
    linked = subprocess.check_output(['ldd', executable], text=True, timeout=10)
    if 'not found' in linked:
        raise RuntimeError(f'Missing shared library for {executable}')
    for line in linked.splitlines():
        paths.update(Path(value) for value in line.split() if value.startswith('/'))
    for path in paths:
        destination = root / path.relative_to('/')
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        destination.chmod(0o755)


def smoke():
    assert CATALOG.is_file()
    with tempfile.TemporaryDirectory() as directory:
        parent = Path(directory)
        decoy = parent / 'outside.txt'
        decoy.write_text('A synthetic file outside the task root\n')
        root = parent / 'root'
        root.mkdir(mode=0o755)
        for name in ('workspace', 'tmp'):
            path = root / name
            path.mkdir(mode=0o700)
            os.chown(path, TEST_UID, TEST_UID)
        for executable in ('/bin/bash', '/usr/bin/sleep'):
            stage_binary(root, executable)
        (root / 'workspace/catalog-link').symlink_to(CATALOG)
        expected = 'workspace is writable'
        run = run_in_root(LAUNCHER, root, TEST_UID, f'''
set -e
[[ $UID == {TEST_UID} && $EUID == {TEST_UID} && $GROUPS == {TEST_UID} ]]
[[ ! -w / && ! -w /bin && ! -e /proc ]]
for path in {shlex.quote(str(CATALOG))} /workspace/catalog-link {shlex.quote(str(decoy))}; do
    if ( : < "$path" ) 2>/tmp/restricted; then exit 15; fi
done
printf '%s' {shlex.quote(expected)} > /workspace/sentinel
printf '%s' ok > /tmp/sentinel
''', timeout=10)
        assert run.returncode == 0, run.stderr
        assert (root / 'workspace/sentinel').read_text() == expected
        assert (root / 'tmp/sentinel').read_text() == 'ok'
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            listener.listen()
            port = listener.getsockname()[1]
            run = run_in_root(LAUNCHER, root, TEST_UID, f': >/dev/tcp/127.0.0.1/{port}', timeout=10)
            assert run.returncode != 0 and 'Operation not permitted' in run.stderr, run.stderr
        with decoy.open('rb') as inherited:
            fd = inherited.fileno()
            run = subprocess.run(
                [sys.executable, '-I', LAUNCHER, root, str(TEST_UID), str(COMMAND_FILE_LIMIT),
                 f'if : <&{fd}; then exit 15; fi'],
                stdin=subprocess.DEVNULL, capture_output=True, pass_fds=(fd,),
                start_new_session=True, timeout=10, check=True,
            )
            assert b'Bad file descriptor' in run.stderr, run.stderr
        run = run_in_root(LAUNCHER, root, TEST_UID, '(sleep 1; : > /workspace/background) &', timeout=5)
        assert run.returncode == 0, run.stderr
        try:
            run_in_root(LAUNCHER, root, TEST_UID, 'sleep 1; : > /workspace/timeout', timeout=0.2)
        except subprocess.TimeoutExpired:
            pass
        else:
            raise AssertionError('The launcher ignored the command timeout')
        time.sleep(1.1)
        assert not (root / 'workspace/background').exists()
        assert not (root / 'workspace/timeout').exists()
    return {
        'catalog_mounted': True, 'unprivileged_workspace_write': True,
        'reserved_files_unreachable': True, 'inherited_descriptor_closed': True,
        'host_loopback_blocked': True, 'background_and_timeout_cleanup': True,
    }


if __name__ == '__main__':
    evidence = smoke()
    Path('/kaggle/working/jail-shell-smoke.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print(json.dumps(evidence), flush=True)
