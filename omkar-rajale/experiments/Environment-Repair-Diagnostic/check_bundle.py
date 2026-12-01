"""Local artifact, dependency-closure, and pure-Python offline smoke checks."""
import ast
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.tags import cpython_tags, compatible_tags

ROOT=Path(__file__).resolve().parent
INPUTS=ROOT/'inputs'
locks=json.loads((INPUTS/'repair_dependency_lock.json').read_text())
environment={'python_version':'3.12','python_full_version':'3.12.13','os_name':'posix','sys_platform':'linux',
    'platform_machine':'x86_64','platform_python_implementation':'CPython','implementation_name':'cpython',
    'implementation_version':'3.12.13','platform_release':'','platform_system':'Linux','platform_version':'','extra':''}
platforms=['manylinux2014_x86_64',*[f'manylinux_2_{i}_x86_64' for i in range(17,40)],'linux_x86_64']
tags=set(cpython_tags((3,12),abis=['cp312','abi3','none'],platforms=platforms))|set(compatible_tags((3,12),interpreter='cp312',platforms=platforms))
for name, packages in locks.items():
    versions={canonicalize_name(p['name']):p['version'] for p in packages}
    assert len(versions)==len(packages),f'Duplicate distributions: {name}'
    for p in packages:
        wheel=INPUTS/'repair_wheels'/name/p['filename']
        assert hashlib.sha256(wheel.read_bytes()).hexdigest()==p['sha256']
        assert parse_wheel_filename(wheel.name)[3]&tags,wheel.name
        assert not p['requires_python'] or '3.12.13' in SpecifierSet(p['requires_python'])
        for text in p['requires_dist']:
            r=Requirement(text)
            if r.marker and not r.marker.evaluate(environment):continue
            assert canonicalize_name(r.name) in versions,(name,p['name'],str(r))
            assert versions[canonicalize_name(r.name)] in r.specifier,(name,p['name'],str(r))
manifest=json.loads((INPUTS/'environment_repair_manifest.json').read_text())
for name,digest in manifest['file_hashes'].items():
    assert hashlib.sha256((INPUTS/name).read_bytes()).hexdigest()==digest,name
for p in ROOT.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
nb=json.loads((ROOT/'environment_repair_diagnostic.ipynb').read_text())
for cell in nb['cells']:
    if cell['cell_type']=='code':
        compile(''.join(cell['source']),'<notebook>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        assert cell['outputs']==[] and cell['execution_count'] is None
assert len(manifest['cases'])==16
assert sum(c['grading_variant']!='unchanged' for c in manifest['cases'])==1

# Pure-Python bundles can be installed and exercised on Windows too.
checks={}
for name in ['rich_current','rich_older','async']:
    with tempfile.TemporaryDirectory(prefix='repair_bundle_check_') as tmp:
        root=Path(tmp);target=root/'site'
        install=subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--no-compile',
            '--disable-pip-version-check','--target',str(target),*map(str,(INPUTS/'repair_wheels'/name).glob('*.whl'))],capture_output=True,text=True)
        assert install.returncode==0,install.stderr
        code="import sys;sys.path=[sys.argv[1]]+[p for p in sys.path if 'site-packages' not in p and 'dist-packages' not in p];"
        if name=='async':
            (root/'test_async.py').write_text('import asyncio\nasync def test_coroutine():\n    await asyncio.sleep(0)\n')
            code+="import pytest;raise SystemExit(pytest.main([sys.argv[2],'-q','--asyncio-mode=auto','-p','no:anyio']))"
            args=[str(root/'test_async.py')]
        else:
            code+="import pygments,markdown_it,pytest,importlib.util;assert importlib.util.find_spec('IPython') is None;print(pygments.__version__)"
            args=[]
        run=subprocess.run([sys.executable,'-I','-c',code,str(target),*args],cwd=root,capture_output=True,text=True)
        assert run.returncode==0,run.stdout+'\n'+run.stderr
        checks[name]=run.stdout.strip()
report={'manifest_hashes':'passed','notebook_syntax':'passed','case_count':16,
    'linux_cp312_wheel_tags_and_requirement_closures':'passed','pure_python_offline_smoke_checks':checks,
    'limitation':'Linux native HTTP fixture imports and actual competition reference verification must run on Kaggle; notebook preflight checks all five sets there.'}
fixture_report=ROOT/'fixture_preflight_local.json'
if fixture_report.is_file():
    smoke=json.loads(fixture_report.read_text())
    assert len(smoke)==5 and all(r.get('passed') for r in smoke)
    report['all_five_preflights_with_windows_native_equivalents']='passed; see fixture_preflight_local.json'
(ROOT/'bundle_validation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2))
