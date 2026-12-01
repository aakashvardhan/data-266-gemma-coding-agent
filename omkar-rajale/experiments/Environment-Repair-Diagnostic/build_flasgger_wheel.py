"""Build an unmodified universal wheel from the pinned official PyPI sdist."""
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
VERSION='0.9.7.2.dev2'
if __name__=='__main__':
    dest=ROOT/'vendor_build';dest.mkdir(exist_ok=True)
    with urllib.request.urlopen(f'https://pypi.org/pypi/flasgger/{VERSION}/json',timeout=60) as response:
        metadata=json.load(response)
    source=next(f for f in metadata['urls'] if f['packagetype']=='sdist')
    with urllib.request.urlopen(source['url'],timeout=60) as response:payload=response.read()
    assert hashlib.sha256(payload).hexdigest()==source['digests']['sha256']
    with tarfile.open(fileobj=io.BytesIO(payload),mode='r:gz') as archive:
        utils=archive.extractfile(next(m for m in archive.getmembers() if m.name.endswith('/flasgger/utils.py'))).read().decode()
    assert 'import imp\n' not in utils and 'import importlib' in utils
    path=dest/source['filename'];path.write_bytes(payload)
    subprocess.run([sys.executable,'-m','pip','wheel','--no-deps','--wheel-dir',str(dest),str(path)],check=True)
    wheel=next(dest.glob(f'flasgger-{VERSION}-*-none-any.whl'))
    with zipfile.ZipFile(wheel) as archive:
        assert archive.read('flasgger/utils.py').decode()==utils
    report={'name':'flasgger','version':VERSION,'source_url':source['url'],'source_sha256':source['digests']['sha256'],
        'wheel':wheel.name,'wheel_sha256':hashlib.sha256(wheel.read_bytes()).hexdigest(),
        'source_modified':False,'utils_imports_importlib_instead_of_imp':True,
        'reason':'The wheel-only resolver selected Flasgger 0.9.5, whose imp import fails on Python 3.12. The pinned dev2 release is supplied by PyPI only as source, so build its unmodified universal wheel locally.'}
    (ROOT/'flasgger_build_provenance.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
