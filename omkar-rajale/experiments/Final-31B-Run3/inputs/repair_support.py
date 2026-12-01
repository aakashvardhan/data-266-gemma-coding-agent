"""Explicit sandbox-only dependency and import repairs; no repository edits."""
import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

from control_probes import DEEP_PROBE, expose_repository_source


def snapshot_protected(workspace):
    """Hash all test and pytest/build config files around environment preparation."""
    paths = set()
    for folder in ['tests', 'test']:
        root = workspace/folder
        if root.exists():
            paths.update(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    paths.update(p for p in workspace.iterdir() if p.is_file() and p.name in
                 ['pyproject.toml', 'pytest.ini', 'setup.cfg', 'setup.py', 'conftest.py', 'tox.ini'])
    return {p.relative_to(workspace).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def prepare_environment(manager, sid, case, bundle, case_dir, raw_exec, save):
    """Runs after official patch/test preparation, before first pytest command."""
    workspace = manager.sandboxes[sid]['workspace'].resolve()
    venv = manager.sandboxes[sid]['venv'].resolve()
    sites = list(venv.glob('lib/python*/site-packages'))
    assert len(sites) == 1
    site = sites[0].resolve()
    assert site.is_relative_to(venv)
    protected = snapshot_protected(workspace)
    report = {'profile': case['condition'], 'changes': [], 'grading_variant': case['grading_variant']}
    save(case_dir/'repair.json', report)
    wheel_set = case.get('wheel_set')
    if wheel_set:
        wheels = sorted((bundle/'repair_wheels'/wheel_set).glob('*.whl'))
        assert wheels, f'No repair wheels for {wheel_set}'
        command = [sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                   '--disable-pip-version-check', '--no-compile', '--upgrade', '--target', str(site),
                   *map(str, wheels)]
        result = subprocess.run(command, text=True, capture_output=True, timeout=180)
        report['install'] = {'command': command, 'returncode': result.returncode,
                             'stdout': result.stdout, 'stderr': result.stderr}
        save(case_dir/'repair.json', report)
        if result.returncode:
            raise RuntimeError('Repair wheel installation failed; see repair.json')
    if case.get('isolate_host'):
        cfg = venv/'pyvenv.cfg'
        old = cfg.read_text()
        assert re.search(r'(?im)^include-system-site-packages\s*=\s*true\s*$', old)
        new = re.sub(r'(?im)^include-system-site-packages\s*=\s*true\s*$', 'include-system-site-packages = false', old)
        cfg.write_text(new)
        report['changes'].append({'file': str(cfg), 'before': old, 'after': new})
    if case.get('source_package'):
        report['changes'].append(expose_repository_source(manager, sid, case['source_package']))
    probe = raw_exec(sid, 'cd /workspace && python3 -s -c '+shlex.quote(DEEP_PROBE), timeout=60)
    save(case_dir/'environment_after_repair.json', {'exit_code': probe.exit_code, 'stdout': probe.stdout, 'stderr': probe.stderr})
    if probe.exit_code:
        raise RuntimeError('Post-repair environment probe failed')
    after = json.loads(probe.stdout.strip().splitlines()[-1])
    save(case_dir/'environment_after_repair_parsed.json', after)
    package = case.get('source_package')
    if package:
        imported = after['modules'][package]
        assert imported.get('ok') and Path(imported['file']).resolve().is_relative_to(workspace), 'Repository import was not established'
    for name in case.get('required_imports', []):
        imported = after['modules'].get(name, {})
        assert imported.get('ok'), f'Post-repair import failed: {name}: {imported}'
        assert Path(imported['file']).resolve().is_relative_to(site), f'{name} did not import from sandbox overlay'
    if case.get('isolate_host'):
        assert not after['modules']['IPython'].get('ok'), 'Host IPython remains visible in clean Rich trial'
        for name in ['pytest', 'pygments']:
            assert Path(after['modules'][name]['file']).resolve().is_relative_to(site)
    after_protected = snapshot_protected(workspace)
    report['protected_files_unchanged'] = protected == after_protected
    report['protected_file_hashes_before'] = protected
    report['protected_file_hashes_after'] = after_protected
    save(case_dir/'repair.json', report)
    assert report['protected_files_unchanged'], 'Environment repair changed repository tests/configuration'
    return report


def grading_command(command, case):
    """Only the explicitly labeled async-auto trial augments configuration."""
    if case['grading_variant'] == 'async_auto_configuration_trial':
        return command+' --asyncio-mode=auto'
    return command
