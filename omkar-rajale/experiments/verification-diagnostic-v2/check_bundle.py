"""Validate wheel hashes/requirements and isolated offline imports, without running repository tests."""
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name

p=Path(__file__).resolve().parent
lock=json.loads((p/'inputs/dependency_lock.json').read_text())
versions={canonicalize_name(x['name']):x['version'] for x in lock}
env={'python_version':'3.12','python_full_version':'3.12.13','os_name':'posix','sys_platform':'linux',
     'platform_machine':'x86_64','platform_python_implementation':'CPython','implementation_name':'cpython',
     'implementation_version':'3.12.13','platform_release':'','platform_system':'Linux','platform_version':'','extra':''}
for x in lock:
    w=p/'inputs/dependency_wheels'/x['filename']
    assert hashlib.sha256(w.read_bytes()).hexdigest()==x['sha256']
    assert not x['requires_python'] or '3.12.13' in SpecifierSet(x['requires_python'])
    for text in x['requires_dist']:
        r=Requirement(text)
        if r.marker and not r.marker.evaluate(env):continue
        assert canonicalize_name(r.name) in versions,(x['name'],str(r))
        assert versions[canonicalize_name(r.name)] in r.specifier,(x['name'],str(r))
with tempfile.TemporaryDirectory(prefix='genai-diagnostic-wheel-check-') as tmp:
    target=Path(tmp)/'packages'
    command=[sys.executable,'-m','pip','install','--no-index','--no-deps','--no-compile','--target',str(target),
             *[str(p/'inputs/dependency_wheels'/x['filename']) for x in lock]]
    result=subprocess.run(command,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    check="import sys,importlib,importlib.metadata,json; sys.path.insert(0,sys.argv[1]); names=['dirty_equals','inline_snapshot','pytest','rich','asttokens','executing']; result={n:importlib.import_module(n).__file__ for n in names}; [e.load() for e in importlib.metadata.distribution('inline-snapshot').entry_points if e.group=='pytest11']; print(json.dumps(result))"
    r=subprocess.run([sys.executable,'-I','-c',check,str(target)],text=True,capture_output=True)
    assert r.returncode==0,r.stderr
    report={'wheel_count':len(lock),'python_312_linux_dependency_closure':'passed',
            'offline_install':'passed','local_imports_and_inline_pytest_plugin':'passed',
            'local_python':sys.version,'limitation':'Local import check uses Windows bundled Python; actual Kaggle Phase-2 rerun remains required.'}
    (p/'bundle_validation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
