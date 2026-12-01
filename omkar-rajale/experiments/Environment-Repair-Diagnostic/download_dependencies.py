"""Download Linux CPython 3.12 repair wheels; run only while preparing locally."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SETS = {
    'requests_new': ['pytest==8.4.2', 'pytest-httpbin==2.1.0', 'httpbin==0.10.2', 'flasgger==0.9.7.2.dev2', 'Flask==2.2.5', 'Werkzeug==2.2.3', 'trustme==1.2.1', 'PySocks==1.7.1', 'pytest-mock==3.14.1'],
    'requests_old': ['pytest==8.4.2', 'pytest-httpbin==2.0.0', 'httpbin==0.10.2', 'flasgger==0.9.7.2.dev2', 'Flask==2.2.5', 'Werkzeug==2.2.3', 'trustme==1.2.1', 'PySocks==1.7.1', 'pytest-mock==3.14.1'],
    'rich_current': ['pytest==8.4.2', 'Pygments==2.20.0', 'markdown-it-py==3.0.0', 'attrs==25.3.0', 'typing_extensions==4.16.0'],
    'rich_older': ['pytest==8.4.2', 'Pygments==2.17.2', 'markdown-it-py==3.0.0', 'attrs==25.3.0', 'typing_extensions==4.16.0'],
    'async': ['pytest==8.4.2', 'pytest-asyncio==1.2.0'],
}

if __name__ == '__main__':
    for name, requirements in SETS.items():
        dest = ROOT/'inputs'/'repair_wheels'/name
        dest.mkdir(parents=True, exist_ok=True)
        # These folders contain only generated dependency downloads.
        for wheel in dest.glob('*.whl'):
            wheel.unlink()
        print(name, flush=True)
        subprocess.run([sys.executable, '-m', 'pip', 'download', '--only-binary=:all:',
            '--find-links',str(ROOT/'vendor_build'),
            '--platform', 'manylinux2014_x86_64', '--platform', 'manylinux_2_28_x86_64',
            '--python-version', '312', '--implementation', 'cp', '--abi', 'cp312', '--abi', 'abi3',
            '--dest', str(dest), *requirements], check=True)
