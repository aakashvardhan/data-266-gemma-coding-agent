"""Stage the read-only shell, Python runtime and public dependencies for task roots."""

from collections import deque
from hashlib import file_digest, sha256
from importlib.metadata import distribution
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def extract_inputs(inputs_ref, inputs_sha, destination):
    source = Path('/kaggle/input')
    catalog = source / 'competitions/gemma-4-developer-agent/tasks.jsonl'
    if not catalog.is_file():
        raise RuntimeError('The generation notebook must be attached to the competition')
    owner, slug, _ = inputs_ref.split('/')
    mounts = (source / 'notebooks' / owner / slug, source / slug)
    bundle = next(path / 'generation-inputs.zip' for path in mounts if (path / 'generation-inputs.zip').is_file())
    with bundle.open('rb') as descriptor:
        if file_digest(descriptor, 'sha256').hexdigest() != inputs_sha:
            raise RuntimeError('Generation-only bundle checksum differs from its frozen version')
    with ZipFile(bundle) as archive:
        archive.extractall(destination)


def stage_binary(root, executable):
    paths = {Path(executable)}
    with Path(executable).open('rb') as binary:
        first_line = binary.readline(128)
    shell_script = first_line.startswith(b'#!') and first_line[2:].strip() == b'/bin/sh'
    linked = '' if shell_script else subprocess.check_output(['ldd', executable], text=True, timeout=10)
    if 'not found' in linked:
        raise RuntimeError(f'Missing shared library for {executable}')
    for line in linked.splitlines():
        paths.update(Path(value) for value in line.split() if value.startswith('/'))
    for path in paths:
        destination = root / path.relative_to('/')
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        destination.chmod(0o755)


def stage_packages(root, names):
    pending = deque(names)
    staged = {}
    while pending:
        name = canonicalize_name(pending.popleft())
        if name in staged:
            continue
        package = distribution(name)
        files = package.files
        if files is None:
            raise RuntimeError(f'No installation inventory for {name}')
        for member in files:
            if '..' in member.parts or member.suffix in {'.pth', '.pyc'} or member.name == 'sitecustomize.py':
                continue
            source = Path(package.locate_file(member))
            if not source.is_relative_to('/usr') or not source.resolve().is_relative_to('/usr'):
                raise RuntimeError(f'Package file outside the trusted system runtime: {name}')
            if not source.is_file():
                continue
            if '.so' in source.name:
                # Preserve package-private dynamic-library paths and populate system dependencies.
                stage_binary(root, str(source))
            else:
                destination = root / source.relative_to('/')
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
        staged[name] = package.version
        for dependency in map(Requirement, package.requires or ()):
            if dependency.marker is None or dependency.marker.evaluate({'extra': ''}):
                pending.append(dependency.name)
    return staged


def stage_test_wheels(root, wheel_hashes):
    if not wheel_hashes:
        return
    source = Path('/kaggle/input')
    slug = 'gemma-verifier-replay-inputs'
    mounts = (source / 'datasets/aakashv100' / slug, source / slug)
    mounted = next(path for path in mounts if path.is_dir())
    with TemporaryDirectory(prefix='verified-public-wheels-') as directory:
        destination = Path(directory)
        bundle = mounted / 'replay-inputs.zip'
        picks = []
        for name, expected in wheel_hashes.items():
            if bundle.is_file():
                with ZipFile(bundle) as archive:
                    payload = archive.read('wheels/' + name)
            else:
                payload = (mounted / 'wheels' / name).read_bytes()
            if sha256(payload).hexdigest() != expected:
                raise RuntimeError(f'Public test dependency checksum mismatch: {name}')
            saved = destination / name
            saved.write_bytes(payload)
            picks.append(str(saved))
        site = root / Path(sysconfig.get_path('purelib')).relative_to('/')
        subprocess.run(
            [sys.executable, '-m', 'pip', '--isolated', 'install', '--no-index', '--no-deps',
             '--no-compile', '--target', str(site), *picks],
            check=True, timeout=90,
        )


def runtime_fingerprint(runtime):
    digest = sha256()
    for path in sorted(runtime.rglob('*')):
        relative = path.relative_to(runtime)
        if relative.parts[0] == 'wheels':
            continue
        info = path.lstat()
        digest.update(f'{relative}\0{info.st_mode}\0{info.st_uid}\0'.encode())
        if path.is_symlink():
            digest.update(str(path.readlink()).encode() + b'\0')
        elif path.is_file():
            with path.open('rb') as source:
                digest.update(file_digest(source, 'sha256').digest())
    return digest.hexdigest()


def seal_runtime(root):
    for path in (root, *root.rglob('*')):
        info = path.lstat()
        if info.st_uid != 0:
            raise RuntimeError(f'Runtime path is not owned by root: {path}')
        if stat.S_ISLNK(info.st_mode) or path == root / 'dev/null':
            continue
        if (root / 'wheels') in path.parents:
            if info.st_mode & 0o022:
                raise RuntimeError(f'Writable input wheel: {path.name}')
            continue
        if stat.S_ISDIR(info.st_mode):
            path.chmod(0o755)
        elif stat.S_ISREG(info.st_mode):
            path.chmod(0o755 if info.st_mode & 0o111 else 0o644)
        else:
            raise RuntimeError(f'Unexpected runtime path type: {path}')


def stage_runtime(root, wheels_dir, test_wheels, extra_packages=()):
    root.mkdir()
    commands = (
        'bash', 'git', 'tar', 'gzip', 'patch', 'rm', 'mkdir', 'sed', 'cat', 'sleep',
        'ls', 'wc', 'head', 'tail', 'find', 'sort', 'cut', 'tr', 'awk', 'xargs',
        'grep', 'cp', 'mv', 'ln', 'touch', 'diff', 'du', 'env', 'id', 'readlink', 'which',
    )
    for name in commands:
        binary = shutil.which(name)
        if not binary:
            raise RuntimeError(f'Missing staged command {name}')
        stage_binary(root, binary)
    if not (root / 'bin/bash').is_file():
        (root / 'bin').mkdir(exist_ok=True)
        (root / 'bin/bash').symlink_to(shutil.which('bash'))
    if not (root / 'bin/sh').is_file():
        (root / 'bin/sh').symlink_to('/bin/bash')
    stage_binary(root, sys.executable)
    standard = Path(sysconfig.get_path('stdlib'))
    shutil.copytree(
        standard, root / standard.relative_to('/'),
        ignore=shutil.ignore_patterns('site-packages', 'dist-packages', '__pycache__', 'sitecustomize.py'),
        dirs_exist_ok=True,
    )
    for extension in standard.glob('lib-dynload/*.so'):
        stage_binary(root, str(extension))
    python3 = root / 'usr/local/bin/python3'
    if not python3.is_file():
        python3.parent.mkdir(parents=True, exist_ok=True)
        python3.symlink_to(sys.executable)
    python = python3.with_name('python')
    if not python.is_file():
        python.symlink_to('python3')
    pytest = python3.with_name('pytest')
    pytest.write_text('#!/usr/local/bin/python3\nfrom pytest import console_main\nraise SystemExit(console_main())\n')
    pytest.chmod(0o755)
    staged = stage_packages(root, ('pytest', 'rich', 'fastapi', 'httpx', 'requests', *extra_packages))
    py = find_spec('py')
    if py is not None:
        source = Path(py.origin)
        destination = root / source.relative_to('/')
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    if wheels_dir is not None:
        wheel_target = root / 'wheels'
        wheel_target.mkdir()
        for source in sorted(Path(wheels_dir).glob('*.whl')):
            if source.is_symlink() or source.stat().st_uid != 0 or source.stat().st_mode & 0o022:
                raise RuntimeError(f'Untrusted runtime wheel {source.name}')
            destination = wheel_target / source.name
            os.link(source, destination)
    stage_test_wheels(root, test_wheels)
    dev = root / 'dev'
    dev.mkdir()
    os.mknod(dev / 'null', stat.S_IFCHR | 0o666, os.makedev(1, 3))
    (dev / 'null').chmod(0o666)
    seal_runtime(root)
    return staged
