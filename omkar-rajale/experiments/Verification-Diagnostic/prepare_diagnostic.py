"""Build upload assets; execute from project root."""
import ast
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

root=Path('Reference/experiments/Omkar')
dest=root/'Verification-Diagnostic'
inputs=dest/'inputs'
inputs.mkdir(exist_ok=True)
ids=['fastapi_14786','fastapi_14303','fastapi_14962']
source=root/'Run-3-symbol-retrieval/results/omkar_run3_complete.zip'
patches=inputs/'saved_patches'
patches.mkdir(exist_ok=True)
with zipfile.ZipFile(source) as z:
    for tid in ids:
        entry=next(n for n in z.namelist() if n.endswith(f'tasks/{tid}/agent.patch'))
        content=z.read(entry)
        assert content.strip()
        (patches/f'{tid}.patch').write_bytes(content)
shutil.copy2(dest/'diagnostic_runner.py', inputs/'diagnostic_runner.py')
manifest={'task_ids':ids, 'roles':dict(zip(ids,['known saved-patch pass','dirty_equals collection failure','inline_snapshot collection failure'])),
          'source':'Omkar Run3 saved public-task patches; no new model generation',
          'source_archive_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
          'tasks_sha256':hashlib.sha256(Path('Reference/competition/tasks.jsonl').read_bytes()).hexdigest(),
          'patch_sha256':{tid:hashlib.sha256((patches/f'{tid}.patch').read_bytes()).hexdigest() for tid in ids},
          'expected_cases':12, 'comparison':'3 tasks x saved/reference patch x stock/isolated extra test dependencies'}
(inputs/'diagnostic_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
# Preserve source provenance used to inspect the exact API locally (not installed here).
wheel=Path(os.environ['TEMP'])/'swegemma-diagnostic.whl'
with zipfile.ZipFile(wheel) as z:
    provenance={'url':'https://www.kaggle.com/api/v1/datasets/download/metric/gemma-4-developer-agent-wheelhouse/swegemma-0.2.11-py3-none-any.whl',
                'wheel_sha256':hashlib.sha256(wheel.read_bytes()).hexdigest(),
                'files':{n:hashlib.sha256(z.read(n)).hexdigest() for n in ['swegemma/harness/verification.py','swegemma/harness/container_setup.py','swegemma/sandbox/subprocess.py']}}
(dest/'inspected_api_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
cells=[]
def md(s): cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True)))
def code(s):
    ast.parse(s)
    cells.append(dict(cell_type='code',metadata={},source=s.splitlines(keepends=True),execution_count=None,outputs=[]))
md('''# Verification diagnostic — no model inference

Use the pinned working Python 3.12 notebook with **Accelerator: None** and internet off. Attach competition data, official wheelhouse, and the private diagnostic input ZIP. No Gemma weights or agent configuration inputs are needed.

This runs 12 Phase-2 cases: three tasks, saved-agent and public-reference patches, stock and sandbox-only missing-dependency installation. Reference fixes are evaluator controls and are never passed to an agent. Results are diagnostics, not a Kaggle score. Collection and verification commands retain the official test selection; no tests, repository source, or grader hooks are altered by the dependency remedy.
''')
md('## 1. Check Python and install CPU-compatible runtime dependencies\n')
code('''import sys
from pathlib import Path
import subprocess
import hashlib
import json
import os

assert sys.version_info[:2] == (3,12), 'Fork the working Python 3.12 notebook and retain its pinned environment.'
print(sys.version)
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
os.environ['LITELLM_TELEMETRY']='False'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
INPUT_ROOT=Path('/kaggle/input')
matches=list(INPUT_ROOT.rglob('diagnostic_manifest.json'))
assert len(matches)==1, f'Attach exactly one diagnostic input dataset; found {matches}'
BUNDLE=matches[0].parent
DATA_DIR=Path('/kaggle/input/competitions/gemma-4-developer-agent')
assert (DATA_DIR/'tasks.jsonl').is_file(), 'Attach the competition dataset.'
WHEELHOUSE=Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
assert WHEELHOUSE.is_dir(), 'Attach the official metric wheelhouse.'

# Reuse the official wheelhouse but exclude GPU-serving/training packages.
# Existing CPU torch/torchvision are left unchanged. No online package downloads.
excluded={'vllm','bitsandbytes','flashinfer_python','flashinfer_cubin','apache_tvm_ffi',
          'nvidia_cudnn_frontend','quack_kernels','compressed_tensors','gguf','xgrammar',
          'outlines_core','llguidance','lm_format_enforcer','interegular'}
from packaging.utils import parse_wheel_filename
from packaging.tags import sys_tags
supported=set(sys_tags())
wheels=[]
for p in sorted(WHEELHOUSE.glob('*.whl')):
    if p.name.split('-')[0].replace('-','_').lower() in excluded:
        continue
    name,version,build,tags=parse_wheel_filename(p.name)
    normalized=str(name).replace('-','_')
    if normalized not in excluded and tags & supported:
        wheels.append(str(p))
assert any(Path(p).name.startswith('swegemma-0.2.11-') for p in wheels), 'Expected harness wheel is missing.'
print('Installing CPU-compatible runtime wheels:', len(wheels))
p=subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--disable-pip-version-check','--force-reinstall',*wheels],text=True,capture_output=True)
print(p.stdout[-3000:]); print(p.stderr[-3000:])
p.check_returncode()
print('Installation finished. No model weights loaded.')
''')
md('## 2. Verify the installed API and dependency-setup behavior\n')
code('''import importlib
import inspect
from datetime import datetime, timezone
importlib.invalidate_caches()
sys.path.insert(0,str(BUNDLE))
from diagnostic_runner import run_diagnostic
from swegemma.harness import verification, container_setup
print('verify_task signature:',inspect.signature(verification.verify_task))
print('Installed test-dependency setup implementation:')
print(inspect.getsource(container_setup.install_test_dependencies))
print('Saved input patches:',json.loads((BUNDLE/'diagnostic_manifest.json').read_text())['task_ids'])
OUT=Path('/kaggle/working')/('verification_diagnostic_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
print('Results will be saved to:',OUT)
''')
md('## 3. Replay saved patches and reference controls\n\nEach case uses a fresh subprocess sandbox. Both ordinary verification and a separate collection-only check are recorded. The remedy only attempts offline installation of missing dirty-equals/inline-snapshot into that sandbox, without altering the notebook environment. Additional dependency failures are reported. The original helper is restored after each case.\n')
code('''# Top-level await is supported by Kaggle/IPython.
rows=await run_diagnostic(DATA_DIR,BUNDLE,OUT)
import pandas as pd
display(pd.DataFrame(rows))
print((OUT/'summary.json').read_text())
''')
md('''## 4. Interpret the results

- A known passing saved patch should still pass in stock mode. If it does not, inspect runtime/setup differences first.
- Reference control fails stock with missing test modules, then passes after isolated installation: strong evidence of a local dependency issue for that task.
- Saved patch still fails assertions after reference control passes: evidence of an incorrect/incomplete candidate patch.
- Reference control still fails: inspect missing transitive dependencies, patch-application errors, API imports, or collection behavior; do not claim the evaluator is healthy yet.
- Installation failure means this limited offline remedy was unavailable, not that the environment is sound.

Reference controls may still fail when the official patch filter removes required protected-file changes or the snapshot/runtime differs. These cases require inspection. Local subprocess results do not certify parity with the hidden Docker scorer. Prior experiment files are preserved.
''')
md('## 5. Download all outputs (also run this after an interrupted diagnostic)\n')
code('''import base64
import io
import zipfile
from IPython.display import HTML,display
assert OUT.exists(), 'No diagnostic outputs have been produced yet.'
buffer=io.BytesIO()
with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(OUT.rglob('*')):
        if path.is_file(): archive.write(path,path.relative_to(OUT).as_posix())
payload=base64.b64encode(buffer.getvalue()).decode('ascii')
display(HTML(f'<a download="verification_diagnostic_results.zip" href="data:application/zip;base64,{payload}">Download verification diagnostic results</a>'))
print('Download the executed notebook too. Stop the session when files are saved. No competition submission is needed.')
''')
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.12.13')),nbformat=4,nbformat_minor=5)
(dest/'verification_diagnostic.ipynb').write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
ast.parse((dest/'diagnostic_runner.py').read_text())
with zipfile.ZipFile(dest/'diagnostic_inputs.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(inputs.rglob('*')):
        if p.is_file(): z.write(p,p.relative_to(inputs).as_posix())
print('Prepared diagnostic notebook, shared inputs, and provenance. 12 Phase-2 cases; no inference.')
