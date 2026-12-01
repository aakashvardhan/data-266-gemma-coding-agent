"""Build diagnostic v2 after downloading wheels; run from the project root."""
import ast
import hashlib
import json
import shutil
import zipfile
from email.parser import BytesParser
from pathlib import Path

parent=Path('Reference/experiments/Omkar')
old=parent/'Verification-Diagnostic'
dest=parent/'Verification-Diagnostic-v2'
inputs=dest/'inputs'
shutil.copytree(old/'inputs/saved_patches', inputs/'saved_patches', dirs_exist_ok=True)
manifest=json.loads((old/'inputs/diagnostic_manifest.json').read_text())
manifest['diagnostic_version']=2
manifest['remediation']='Pinned offline wheel bundle installed only in isolated sandbox venv; post-install imports required.'
wheels=sorted((inputs/'dependency_wheels').glob('*.whl'))
assert wheels, 'Download dependency wheels first.'
packages=[]
for wheel in wheels:
    with zipfile.ZipFile(wheel) as z:
        metadata=BytesParser().parsebytes(z.read(next(n for n in z.namelist() if n.endswith('.dist-info/METADATA'))))
    packages.append({'name':metadata['Name'],'version':metadata['Version'],'filename':wheel.name,
                     'requires_python':metadata['Requires-Python'],'requires_dist':metadata.get_all('Requires-Dist',[]),
                     'sha256':hashlib.sha256(wheel.read_bytes()).hexdigest(), 'source':'https://pypi.org/project/'+metadata['Name']+'/'+metadata['Version']+'/'})
manifest['dependency_wheels']={p['filename']:p['sha256'] for p in packages}
(inputs/'diagnostic_v2_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
(inputs/'dependency_lock.json').write_text(json.dumps(packages,indent=2)+'\n',encoding='utf-8')
(dest/'requirements.lock.txt').write_text('\n'.join(p['name']+'=='+p['version'] for p in packages)+'\n',encoding='utf-8')

s=(old/'diagnostic_runner.py').read_text(encoding='utf-8')
s=s.replace("'diagnostic_manifest.json'", "'diagnostic_v2_manifest.json'")
s=s.replace("'remediation':'Only dirty-equals/inline-snapshot wheels installed in isolated sandbox site-packages; no source or grading-test changes.'", "'remediation':'Pinned bundled packages installed in isolated sandbox site-packages; post-install imports checked; no source/test edits.'")
s=s.replace("'dirty_equals','inline_snapshot'", "'dirty_equals','inline_snapshot','asttokens','executing','rich','pluggy','packaging','typing_extensions'")
needle="    assert importlib.metadata.version('swegemma')"
i=s.index(needle)
s=s[:i]+'''    wheel_dir=bundle_dir/'dependency_wheels'
    for filename, expected_hash in manifest['dependency_wheels'].items():
        wheel=wheel_dir/filename
        assert wheel.is_file() and hashlib.sha256(wheel.read_bytes()).hexdigest()==expected_hash, f'Missing or changed wheel: {filename}'
    save(output_dir.parent/'diagnostic_v2_last_wheel_check.json', {'wheel_count':len(manifest['dependency_wheels']),'verified':True})
'''+s[i:]
start=s.index("                    mapping = {'dirty_equals'")
end=s.index('\n\n                verification.install_test_dependencies',start)
s=s[:start]+'''                    # The complete resolved wheel set is installed locally, never into the host.
                    wheel_paths=[str(wheel_dir/name) for name in sorted(manifest['dependency_wheels'])]
                    command=[sys.executable,'-m','pip','install','--no-index','--no-deps',
                             '--disable-pip-version-check','--no-compile','--upgrade','--target',str(target),*wheel_paths]
                    p=subprocess.run(command,text=True,capture_output=True,timeout=180)
                    install_records.append({'command':command,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr})
                    save(case_dir/'dependency_install.json',install_records)
                    if p.returncode:
                        raise RuntimeError('Bundled sandbox dependency installation failed; inspect dependency_install.json')
                    check=raw_exec(sid,'cd /workspace && python3 -s -c '+shlex.quote(PROBE),timeout=60)
                    after=json.loads(check.stdout.strip().splitlines()[-1])
                    save(case_dir/'imports_after_install.json',after)
                    required=['dirty_equals','inline_snapshot','pytest']
                    failed=[m for m in required if not after['modules'][m]['ok']]
                    if failed:
                        install_records.append({'returncode':1,'post_install_failed_modules':failed})
                        save(case_dir/'dependency_install.json',install_records)
                        raise RuntimeError('Post-install imports failed: '+', '.join(failed))
'''+s[end:]
# Keep checkpoint metadata even when installation stops a case before pytest.
s=s.replace("row.update(resolved=False, exit_code=None, error=f'{type(exc).__name__}: {exc}')", "row.update(resolved=False, exit_code=None, error=f'{type(exc).__name__}: {exc}', diagnostic_install_failed=any(x['returncode'] != 0 for x in install_records))")
ast.parse(s)
(dest/'diagnostic_runner_v2.py').write_text(s,encoding='utf-8')
(inputs/'diagnostic_runner_v2.py').write_text(s,encoding='utf-8')

nb=json.loads((old/'verification_diagnostic.ipynb').read_text(encoding='utf-8'))
for c in nb['cells']:
    text=''.join(c['source'])
    text=text.replace('diagnostic_manifest.json','diagnostic_v2_manifest.json')
    text=text.replace('from diagnostic_runner import run_diagnostic','from diagnostic_runner_v2 import run_diagnostic')
    text=text.replace("'verification_diagnostic_'", "'verification_diagnostic_v2_'")
    text=text.replace('verification_diagnostic_results.zip','verification_diagnostic_v2_results.zip')
    text=text.replace('# Verification diagnostic — no model inference','# Verification diagnostic v2 — bundled offline dependencies')
    text=text.replace('private diagnostic input ZIP','private v2 diagnostic input ZIP')
    text=text.replace('The remedy only attempts offline installation of missing dirty-equals/inline-snapshot into that sandbox, without altering the notebook environment. Additional dependency failures are reported.', 'The remedy installs the pinned bundled wheel set into that sandbox, without altering the notebook environment. Wheel hashes and post-install imports are checked. Installation or import failures are recorded explicitly.')
    if c['cell_type']=='code':
        compile(text,'<notebook cell>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        c['outputs']=[];c['execution_count']=None
    c['metadata']={};c['source']=text.splitlines(keepends=True)
nb['cells'][0]['source']=['# Verification diagnostic v2 — bundled offline dependencies\n\n',
    'CPU only: Accelerator None, pinned Python 3.12, internet off. Attach competition data, official runtime wheelhouse, and diagnostic_v2_inputs.zip as one private dataset. Remove the original diagnostic dataset from this notebook copy. Model weights are unused.\n\n',
    'Run the same 12 saved/reference verification cases as before. The stock arm is unchanged. The remedy arm uses a pinned, hashed wheel bundle for dirty-equals, inline-snapshot, and their dependencies, including pytest 8.4.2 to match the prior diagnostic. Installs are sandbox-local; imports are checked before tests. No model or agent executes. Reference controls and diagnostics are not Kaggle scores.\n']
(dest/'verification_diagnostic_v2.ipynb').write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
with zipfile.ZipFile(dest/'diagnostic_v2_inputs.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(inputs.rglob('*')):
        if p.is_file():z.write(p,p.relative_to(inputs).as_posix())
print('Built v2 notebook and input ZIP with',len(wheels),'wheels.')
print('\n'.join(p['name']+'=='+p['version'] for p in packages))
