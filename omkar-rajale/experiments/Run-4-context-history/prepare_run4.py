"""Rebuild Run-4 files from the preserved reference; run from the project root."""
import ast
import json
import shutil
import zipfile
from pathlib import Path

root = Path('Reference/experiments')
dest = root / 'Omkar/Run-4-context-history'
ref = root / 'Sushma/exp2 - 31b all tasks longer budget'
run3 = root / 'Omkar/Run-3-symbol-retrieval'
inputs = dest / 'inputs'
shutil.copytree(ref / 'sample_submission', inputs / 'sample_submission', dirs_exist_ok=True)
shutil.copytree(ref / 'screening', inputs / 'screening', dirs_exist_ok=True)
shutil.copy2(ref / 'experiment_tools.py', inputs / 'experiment_tools.py')
sampling = inputs / 'sample_submission/configs/sampling.yaml'
text = sampling.read_text(encoding='utf-8')
assert text.count('include_thoughts: true') == 1
sampling.write_text(text.replace('include_thoughts: true', 'include_thoughts: false'), encoding='utf-8')

nb = json.loads((run3 / 'omkar_run3_symbol_retrieval.ipynb').read_text(encoding='utf-8'))
s = ''.join(nb['cells'][4]['source'])
start = s.index('EXPERIMENT.update(')
end = s.index('MODEL_NAME =', start)
s = s[:start] + '''EXPERIMENT.update({
    'experiment_number': 9,
    'name': 'Omkar Run-4: exclude past reasoning from history',
    'description': 'Compare with Sushma Exp2 by changing only include_thoughts from true to false.',
    'reference_experiment': 2,
    'kaggle_score': None,
    'kaggle_score_source': None,
    'changes': ['Set include_thoughts=false for both agents; retain thinking_budget=4096.'],
    'notes': [
        'Same 24 screening tasks/order and other settings as Exp2.',
        'Harness guide: reasoning remains enabled with a positive thinking budget, but thought parts are excluded from response history.',
        'Hypothesis: reduce context growth and context-window failures; accuracy may improve or regress.'
    ],
    'archive_generation': 'Final packaging cell in omkar_run4_context_history.ipynb'
})

''' + s[end:]
s = s.replace("OUTPUT_DIR = WORKING_DIR / 'omkar_run3_symbol_retrieval'", "OUTPUT_DIR = WORKING_DIR / 'omkar_run4_context_history'")
nb['cells'][4]['source'] = s.splitlines(keepends=True)
nb['cells'][0]['source'] = ['# Omkar Run-4: context history\n\n',
    'Reference: Sushma Experiment 2 (31B, no adapters, 4 minutes/task, 24 fixed public screening tasks). Only include_thoughts changes from true to false in shared sampling. Thinking budget remains 4096; maximum output remains 16384. The reference prompt is restored.\n\n',
    'Fork the working pinned Python 3.12 notebook; import this notebook. Attach run4_inputs.zip as a private Kaggle dataset plus competition data, official wheelhouse, and Google 31B Other/v2 weights. Remove prior experiment configuration datasets to avoid discovery ambiguity. Use L4 x4 and internet off. No automatic competition submission occurs.\n']
nb['cells'][11]['source'] = ['## 6. Package the evaluated agent\n\nThe generated ZIP contains the exact configuration evaluated above. Preserve results before stopping the session.\n']
for c in nb['cells']:
    if c['cell_type'] == 'code':
        s = ''.join(c['source'])
        if 'Installing {len(wheels)}' in s:
            s = "import sys\nassert sys.version_info[:2] == (3, 12), 'Use the pinned working Python 3.12 environment.'\n" + s
        if 'budgets = yaml.safe_load' in s:
            s += '''
sampling = yaml.safe_load((AGENT_DIR / 'configs/sampling.yaml').read_text())
assert sampling['thinking_config']['include_thoughts'] is False
assert sampling['thinking_config']['thinking_budget'] == 4096
assert sampling['max_output_tokens'] == 16384
print('Run-4 verified: include_thoughts=False; thinking_budget=4096; max_output_tokens=16384')
'''
        ast.parse(s)
        c['source'] = s.splitlines(keepends=True)
        c['outputs'] = []
        c['execution_count'] = None
    c['metadata'] = {}
download = '''import base64
import io
import zipfile
from IPython.display import HTML, display

print((RUN_DIR / 'summary.json').read_text())
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(OUTPUT_DIR.rglob('*')):
        if path.is_file():
            archive.write(path, path.relative_to(OUTPUT_DIR).as_posix())
    archive.write(zip_path, 'submission.zip')
encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
display(HTML(f'<a download="omkar_run4_results.zip" href="data:application/zip;base64,{encoded}">Download all Run-4 results</a>'))
print('Download the executed notebook too, then stop the GPU session. Compare results before submitting.')
'''
ast.parse(download)
nb['cells'].extend([dict(cell_type='markdown', metadata={}, source=['## 7. Download results\n']),
                   dict(cell_type='code', metadata={}, source=download.splitlines(keepends=True), execution_count=None, outputs=[])])
nb['metadata'].pop('papermill', None)
(dest / 'omkar_run4_context_history.ipynb').write_text(json.dumps(nb, indent=1) + '\n', encoding='utf-8')
with zipfile.ZipFile(dest / 'run4_inputs.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(inputs.rglob('*')):
        if p.is_file():
            z.write(p, p.relative_to(inputs).as_posix())
differences = [p.relative_to(ref / 'sample_submission').as_posix() for p in (ref / 'sample_submission').rglob('*')
               if p.is_file() and p.read_bytes() != (inputs / 'sample_submission' / p.relative_to(ref / 'sample_submission')).read_bytes()]
assert differences == ['configs/sampling.yaml'], differences
assert (inputs / 'screening/screening_v1.json').read_bytes() == (ref / 'screening/screening_v1.json').read_bytes()
print('Prepared Run-4; syntax and manifest checks passed. Only changed configuration:', differences)
