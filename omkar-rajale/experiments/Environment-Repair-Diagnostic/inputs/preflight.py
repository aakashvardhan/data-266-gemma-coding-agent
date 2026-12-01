"""Offline smoke checks of the bundled environments, outside competition snapshots."""
import json
import os
import subprocess
import sys
import tempfile
import venv
from pathlib import Path


def preflight(bundle, report_path):
    results=[]
    for name in ['requests_new','requests_old','rich_current','rich_older','async']:
        with tempfile.TemporaryDirectory(prefix='environment_repair_preflight_') as temporary:
            root=Path(temporary)
            venv.EnvBuilder(with_pip=False,system_site_packages=False).create(root/'venv')
            python=root/'venv'/('Scripts/python.exe' if os.name=='nt' else 'bin/python3')
            assert python.is_file(), 'The temporary Python 3.12 virtualenv was not created'
            site=root/'venv'/'Lib/site-packages' if os.name=='nt' else root/'venv/lib'/f'python{sys.version_info.major}.{sys.version_info.minor}'/'site-packages'
            wheels=sorted((Path(bundle)/'repair_wheels'/name).glob('*.whl'))
            install=subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--no-compile',
                '--disable-pip-version-check','--target',str(site),*map(str,wheels)],text=True,capture_output=True,timeout=180)
            record={'set':name,'install_returncode':install.returncode,'install_stdout':install.stdout,'install_stderr':install.stderr}
            results.append(record)
            Path(report_path).write_text(json.dumps(results,indent=2),encoding='utf-8')
            if install.returncode:
                print(install.stdout[-6000:]);print(install.stderr[-6000:])
                raise RuntimeError(f'Offline preflight installation failed for {name}; inspect {report_path}')
            if name.startswith('requests'):
                test='''import json
import urllib.request
def test_local_httpbin_fixture(httpbin):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(httpbin.url+'/get', timeout=10) as response:
        assert response.status == 200
        assert isinstance(json.load(response)['headers'], dict)
'''
            elif name.startswith('rich'):
                test='''import importlib.util
import pygments
import markdown_it
def test_clean_dependencies():
    assert importlib.util.find_spec('IPython') is None
    assert pygments.__version__ in ['2.20.0','2.17.2']
'''
            else:
                test='''import asyncio
async def test_unmarked_coroutine():
    await asyncio.sleep(0)
    assert True
'''
            (root/'test_preflight.py').write_text(test,encoding='utf-8')
            command=[str(python),'-s','-m','pytest',str(root/'test_preflight.py'),'-q','-p','no:anyio']
            run=subprocess.run(command,cwd=root,text=True,capture_output=True,timeout=60)
            record['default']={'command':command,'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr}
            ok=run.returncode==(1 if name=='async' else 0)
            if name=='async':
                command=command+['--asyncio-mode=auto']
                run=subprocess.run(command,cwd=root,text=True,capture_output=True,timeout=60)
                record['auto']={'command':command,'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr}
                ok=ok and run.returncode==0
            record['passed']=ok
            Path(report_path).write_text(json.dumps(results,indent=2),encoding='utf-8')
            print(name, 'preflight passed' if ok else 'PREFLIGHT FAILED',flush=True)
            if not ok:
                print(run.stdout[-8000:]);print(run.stderr[-8000:])
                raise RuntimeError(f'Preflight failed for {name}; inspect {report_path}. Do not start the reference replay yet.')
    return results
