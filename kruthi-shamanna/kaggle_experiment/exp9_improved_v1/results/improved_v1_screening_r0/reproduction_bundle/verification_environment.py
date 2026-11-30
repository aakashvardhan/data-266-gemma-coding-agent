"""Local Phase-2 subprocess repair; never packaged or enabled in agent sandboxes."""
from __future__ import annotations

from collections import defaultdict, deque
from contextlib import AbstractContextManager
from email.parser import BytesParser
import hashlib
import importlib.metadata as metadata
import inspect
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import zipfile

ROOTS = ('dirty-equals==0.11', 'inline-snapshot==0.37.0', 'pytest-httpbin==2.1.0')
SUPPORTED_RUNTIME = '0.2.11'


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + '\n', encoding='utf-8')


def dependency_plan(wheels_dir, installed=None):
    """Resolve the pinned offline bundle, reusing compatible host dependencies.

    pytest itself must remain the installed version, so this environment repair
    cannot silently upgrade the test runner. No host packages are changed.
    """
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    wheels_dir = Path(wheels_dir)
    lock = json.loads((wheels_dir / 'lock.json').read_text(encoding='utf-8'))
    wheels = {}
    for item in lock['wheels']:
        path = wheels_dir / item['filename']
        if path.parent.resolve() != wheels_dir.resolve():
            raise ValueError('Unsafe wheel filename')
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'Wheel hash mismatch: {path.name}')
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith('.dist-info/METADATA')]
            if len(names) != 1:
                raise ValueError(f'Unexpected wheel metadata: {path.name}')
            info = BytesParser().parsebytes(archive.read(names[0]))
        name = canonicalize_name(info['Name'])
        wheels[name] = dict(version=info['Version'], requires=info.get_all('Requires-Dist', []),
                            filename=path.name)
    def host(name):
        if installed is not None:
            return installed.get(name)
        try:
            dist = metadata.distribution(name)
            return dict(version=dist.version, requires=dist.requires or [])
        except metadata.PackageNotFoundError:
            return None
    queue = deque(Requirement(req) for req in ROOTS)
    force = {canonicalize_name(Requirement(req).name) for req in ROOTS}
    requirements, selected = defaultdict(list), {}
    while queue:
        req = queue.popleft()
        if req.marker and not req.marker.evaluate({'extra': ''}):
            continue
        name = canonicalize_name(req.name)
        requirements[name].append(req)
        prior = selected.get(name)
        if prior and all(r.specifier.contains(prior['version']) for r in requirements[name]):
            continue
        candidate = host(name) if name not in force else None
        if candidate and all(r.specifier.contains(candidate['version']) for r in requirements[name]):
            choice = {**candidate, 'source': 'host'}
        else:
            if name == 'pytest':
                raise RuntimeError('Host pytest is incompatible; refusing to change the reference test runner')
            candidate = wheels.get(name)
            if not candidate or not all(r.specifier.contains(candidate['version']) for r in requirements[name]):
                raise RuntimeError(f'Offline dependency unavailable/incompatible: {name}')
            choice = {**candidate, 'source': 'offline_overlay'}
        selected[name] = choice
        queue.extend(Requirement(r) for r in choice['requires'])
    return {'roots': list(ROOTS), 'selected': dict(sorted(selected.items())),
            'lock_sha256': hashlib.sha256((wheels_dir / 'lock.json').read_bytes()).hexdigest()}


class VerificationRepair(AbstractContextManager):
    """Patch only the verification module's dependency hook and registered IDs.

    The original verifier, protected-file filtering, tests, pytest command,
    timeouts, JUnit validation and agent execution are left intact.
    """
    def __init__(self, wheels_dir, reports_dir, temporary_parent, expected_plan=None):
        self.wheels_dir = Path(wheels_dir)
        self.reports_dir = Path(reports_dir)
        self.temporary_parent = Path(temporary_parent)
        self.plan = dependency_plan(wheels_dir)
        if expected_plan is not None and self.plan != expected_plan:
            raise RuntimeError('Verification dependency identity changed; restart with matching inputs')
        self.active_task = None
        self.phase = None
        self.registered = {}

    def set_task(self, task_id, phase):
        # The experiment retains serial evaluation; no concurrent mutation.
        if not task_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-' for c in task_id):
            raise ValueError('Unsafe task ID')
        self.active_task, self.phase = task_id, phase

    def __enter__(self):
        if metadata.version('swegemma') != SUPPORTED_RUNTIME:
            raise RuntimeError(f'Repair reviewed for swegemma {SUPPORTED_RUNTIME}; inspect changed runtime before using')
        import swegemma.harness.verification as verification
        from swegemma.sandbox.subprocess import SubprocessManager
        self.verification, self.manager_class = verification, SubprocessManager
        self.original_exec = SubprocessManager.exec
        self.original_install = verification.install_test_dependencies
        if tuple(inspect.signature(SubprocessManager.exec).parameters) != ('self', 'sandbox_id', 'command', 'timeout'):
            raise RuntimeError('Unexpected subprocess exec signature')
        self.temporary_parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='exp7_verify_dependencies_', dir=self.temporary_parent)
        try:
            self.site = Path(self.temp.name) / 'site'
            chosen = [str(self.wheels_dir / p['filename']) for p in self.plan['selected'].values()
                      if p['source'] == 'offline_overlay']
            proc = subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                '--no-cache-dir', '--disable-pip-version-check', '--target', str(self.site), *chosen],
                capture_output=True, text=True, timeout=180)
            dump(self.reports_dir / 'dependency_install.json',
                 {'plan': self.plan, 'exit_code': proc.returncode, 'stdout': proc.stdout, 'stderr': proc.stderr,
                  'scope': 'Temporary overlay, Phase-2 subprocess sandboxes only; no host installation'})
            if proc.returncode:
                raise RuntimeError('Offline verification dependency installation failed; inspect dependency_install.json')
            repair = self
            def exec_with_paths(manager, sandbox_id, command, *, timeout=None):
                key = (id(manager), sandbox_id)
                if key in repair.registered:
                    command = repair.path_prefix() + command
                return repair.original_exec(manager, sandbox_id, command, timeout=timeout)
            def install_verification_dependencies(manager, sandbox_id, repo='', *, fast_path=True, config=None):
                repair.original_install(manager, sandbox_id, repo, fast_path=fast_path, config=config)
                if isinstance(manager, SubprocessManager):
                    repair.prepare_sandbox(manager, sandbox_id, repo)
            self.exec_wrapper = exec_with_paths
            SubprocessManager.exec = exec_with_paths
            verification.install_test_dependencies = install_verification_dependencies
            dump(self.reports_dir / 'repair_identity.json', {
                'runtime': metadata.version('swegemma'), 'plan': self.plan,
                'original_exec_sha256': hashlib.sha256(inspect.getsource(self.original_exec).encode()).hexdigest(),
                'original_verifier_sha256': hashlib.sha256(inspect.getsource(verification.verify_task).encode()).hexdigest(),
                'agent_sandboxes_modified': False})
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def path_prefix(self):
        # /workspace references are translated by the official manager. The
        # shared overlay lives under /kaggle/working, never a translated /tmp.
        value = '/workspace/src:/workspace:' + str(self.site)
        return 'export PYTHONPATH=' + shlex.quote(value) + '; '

    def prepare_sandbox(self, manager, sandbox_id, repo):
        from swegemma.harness.container_setup import ContainerSetupError
        if self.active_task is None:
            raise ContainerSetupError('Verification repair requires an active task identity')
        key = (id(manager), sandbox_id)
        if key in self.registered:
            return
        package = repo.rsplit('/', 1)[-1]
        if package not in ('fastapi', 'requests', 'httpx', 'rich'):
            raise ContainerSetupError(f'No import preflight defined for {repo}')
        # Check package origin without importing candidate implementation code.
        program = (
            "import importlib.util,json,pathlib,sys; "
            f"p=pathlib.Path(importlib.util.find_spec({package!r}).origin).resolve(); "
            "w=pathlib.Path('/workspace').resolve(); "
            "assert p.is_relative_to(w),f'Verifier imported outside checkout: {p}'; "
            "import dirty_equals,inline_snapshot,pytest_httpbin.plugin,httpbin; "
            "import importlib.metadata as m; "
            "ep=[e.value for e in m.entry_points(group='pytest11') if e.name=='httpbin']; "
            "assert ep,'pytest-httpbin entry point missing'; "
            "print(json.dumps({'python':sys.executable,'package_origin':str(p),'httpbin_entry_points':ep}))"
        )
        result = self.original_exec(manager, sandbox_id,
            self.path_prefix() + 'python3 -s -c ' + shlex.quote(program), timeout=30)
        record = {'task_id': self.active_task, 'phase': self.phase, 'repo': repo,
                  'sandbox_id': sandbox_id, 'exit_code': result.exit_code,
                  'stdout': result.stdout, 'stderr': result.stderr}
        target = self.reports_dir / self.phase / f'{self.active_task}.json'
        dump(target, record)
        if result.exit_code:
            raise ContainerSetupError(f'Verification preflight failed; see {target}')
        if package == 'requests' and not getattr(self, 'fixture_checked', False):
            # A real plugin fixture smoke test, outside the checkout. No
            # repository tests, conftest files or scoring assertions change.
            paths = manager.sandboxes[sandbox_id]
            probe = Path(paths['tmp']) / 'test_exp7_environment.py'
            probe.write_text('def test_real_httpbin_fixture(httpbin):\n    assert httpbin is not None\n', encoding='utf-8')
            fixture_result = self.original_exec(manager, sandbox_id, self.path_prefix() +
                'python3 -s -m pytest /tmp/test_exp7_environment.py --confcutdir=/tmp '
                '-p no:anyio -o addopts= -q', timeout=30)
            dump(self.reports_dir / 'httpbin_fixture_preflight.json', {
                'exit_code': fixture_result.exit_code, 'stdout': fixture_result.stdout,
                'stderr': fixture_result.stderr, 'scope': 'Genuine pytest-httpbin plugin, temporary external test'})
            if fixture_result.exit_code:
                raise ContainerSetupError('Real httpbin fixture preflight failed; inspect environment reports')
            self.fixture_checked = True
        self.registered[key] = record

    def __exit__(self, exc_type, exc, tb):
        if hasattr(self, 'verification'):
            self.verification.install_test_dependencies = self.original_install
            self.manager_class.exec = self.original_exec
        if hasattr(self, 'temp'):
            self.temp.cleanup()
        return False
