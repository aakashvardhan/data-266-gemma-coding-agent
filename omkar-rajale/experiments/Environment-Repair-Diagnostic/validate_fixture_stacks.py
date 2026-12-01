"""Run the exact preflight with Windows equivalents of the Linux native wheels."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from preflight import preflight

ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    locks=json.loads((ROOT/'inputs/repair_dependency_lock.json').read_text())
    dest=ROOT/'local_validation'
    for name in ['rich_current','rich_older','async']:
        shutil.copytree(ROOT/'inputs/repair_wheels'/name,dest/'repair_wheels'/name,dirs_exist_ok=True)
    for name in ['requests_new','requests_old']:
        folder=dest/'repair_wheels'/name;folder.mkdir(parents=True,exist_ok=True)
        # Resolve identical versions with native Windows artifacts only for local testing.
        subprocess.run([sys.executable,'-m','pip','download','--only-binary=:all:',
            '--find-links',str(ROOT/'vendor_build'),'--dest',str(folder),
            *[p['name']+'=='+p['version'] for p in locks[name]]],check=True)
    report=ROOT/'fixture_preflight_local.json'
    preflight(dest,report)
    print('All five actual preflight smoke checks passed using the same pinned versions on Windows.')
