import ast
import hashlib
import json
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path

root = Path('Reference')
dest = root / 'experiments/Omkar/Validation-Exp2-vs-Run3'
dest.mkdir(parents=True, exist_ok=True)
inputs = dest / 'inputs'
inputs.mkdir(exist_ok=True)
ref = root / 'experiments/Sushma/exp2 - 31b all tasks longer budget'
run3 = root / 'experiments/Omkar/Run-3-symbol-retrieval'
old = json.loads((run3 / 'screening/screening_v1.json').read_text())
data_path = root / 'competition/tasks.jsonl'
data = [json.loads(line) for line in data_path.read_text(encoding='utf-8').splitlines() if line.strip()]
selected = []
for repo, count in [('fastapi/fastapi', 7), ('Textualize/rich', 4), ('psf/requests', 1)]:
    candidates = sorted([t for t in data if t['repo'] == repo and t['instance_id'] not in old['task_ids']], key=lambda t: t['instance_id'])
    selected.extend(random.Random(266).sample(candidates, count))
manifest = dict(subset_id='validation_unused_v1', task_count=12, source_task_count=len(data),
                dataset_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
                selection_method='Seed 266 per repository; sorted IDs; excludes all screening_v1 IDs; no outcomes or patches used.',
                repository_counts=dict(Counter(t['repo'] for t in selected)),
                task_ids=[t['instance_id'] for t in selected])
assert len(set(manifest['task_ids'])) == 12
assert not set(manifest['task_ids']) & set(old['task_ids'])
manifest_path = inputs / 'validation_unused_v1.json'
manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
shutil.copy2(run3 / 'experiment_tools.py', inputs / 'experiment_tools.py')
template = json.loads((run3 / 'omkar_run3_symbol_retrieval.ipynb').read_text(encoding='utf-8'))

for arm, source in [('A_exp2', ref), ('B_run3', run3)]:
    shutil.copytree(source / 'sample_submission', inputs / 'variants' / arm / 'sample_submission', dirs_exist_ok=True)
    nb = json.loads(json.dumps(template))
    cell = ''.join(nb['cells'][4]['source'])
    start = cell.index('SAMPLE_SUBMISSION_SRC = locate_input_file(')
    end = cell.index("print('Configuration input:", start)
    cell = cell[:start] + f'''SCREENING_PATH = locate_input_file('validation_unused_v1.json', SCREENING_PATH)
INPUT_BUNDLE = SCREENING_PATH.parent
SAMPLE_SUBMISSION_SRC = INPUT_BUNDLE / 'variants' / '{arm}' / 'sample_submission'
TOOLS_DIR = INPUT_BUNDLE
assert (TOOLS_DIR / 'experiment_tools.py').is_file()
assert (SAMPLE_SUBMISSION_SRC / 'agent.yaml').is_file()
''' + cell[end:]
    start = cell.index('EXPERIMENT =')
    end = cell.index("MODEL_NAME =", start)
    experiment = dict(experiment_number=7 if arm == 'A_exp2' else 8, name=f'Unused-task validation {arm}',
                      description=f'Paired validation of {arm} on frozen unused public tasks.', status='configured_not_run',
                      base_model='gemma-4-31b-it-qat-w4a16-ct', lora_adapters=[], root_agent='swe_baseline_agent',
                      sub_agents=['code_analyzer_agent'], sub_agent_count=1, task_count=12,
                      task_selection=manifest['selection_method'], verification_timeout_seconds=300,
                      sandbox='subprocess', task_concurrency=1, kaggle_score=None, results_dir=None,
                      submission_source=f'variants/{arm}/sample_submission', source_task_count=129,
                      task_manifest='validation_unused_v1.json', task_manifest_sha256=manifest_hash,
                      evaluation_stage='validation', task_subset_id=manifest['subset_id'],
                      reference_experiment=2 if arm == 'A_exp2' else 6,
                      notes=['Same frozen 12 tasks and order for both arms. Configuration unchanged from reference.'])
    cell = cell[:start] + 'EXPERIMENT = ' + repr(experiment) + '\n\n' + cell[end:]
    cell = cell.replace("OUTPUT_DIR = WORKING_DIR / 'omkar_run3_symbol_retrieval'", f"OUTPUT_DIR = WORKING_DIR / 'validation_{arm}'")
    cell = cell.replace("== EXPERIMENT['task_count'] == 24", "== EXPERIMENT['task_count'] == 12")
    cell = cell.replace("'Screening manifest changed: reuse the frozen screening_v1 IDs and order'", "'Validation manifest changed; use the shared frozen input bundle'")
    cell = cell.replace('Screening cohort:', 'Validation cohort:')
    nb['cells'][4]['source'] = cell.splitlines(keepends=True)
    nb['cells'][0]['source'] = [f'# Validation {arm}: 12 unused public tasks\n\n',
        'Compare Sushma Experiment 2 and Omkar Run-3 on the identical frozen validation set. No competition submission is performed.\n\n',
        'Fork the working Python 3.12 Kaggle notebook, retain its pinned environment, import this notebook, and attach validation_inputs.zip as a private dataset plus competition data, wheelhouse, and 31B Other/v2 model. Use L4 x4 and internet off. The notebook selects its own arm from the shared dataset.\n']
    nb['cells'][9]['source'] = ['## 5. Evaluate the 12 validation tasks and stop the model server\n']
    nb['cells'][11]['source'] = ['## 6. Package the evaluated agent for preservation\n\nThis creates a ZIP but does not submit it to Kaggle. Download the results using the final cell.\n']
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            s = ''.join(c['source']).replace("summary.update(evaluation_stage='screening'", "summary.update(evaluation_stage='validation'")
            s = s.replace("print('Screening results only: finalists must also be evaluated on all 129 public tasks.')", "print('Validation results: compare both arms on identical task IDs.')")
            s = s.replace('The 24-task screening evaluation is incomplete', 'The 12-task validation evaluation is incomplete')
            s = s.replace('screening tasks evaluated', 'validation tasks evaluated')
            if 'Installing {len(wheels)}' in s:
                s = "import sys\nassert sys.version_info[:2] == (3, 12), 'Use the pinned working Python 3.12 environment before installing wheels.'\n" + s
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
    if zip_path.is_file():
        archive.write(zip_path, 'submission.zip')
encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
filename = OUTPUT_DIR.name + '_results.zip'
display(HTML(f'<a download="{filename}" href="data:application/zip;base64,{encoded}">Download {filename}</a>'))
print('Also download the executed notebook, then stop the session. Do not use Save & Run All merely to download results.')
'''
    nb['cells'].extend([dict(cell_type='markdown', metadata={}, source=['## 7. Download all validation results\n']),
                        dict(cell_type='code', metadata={}, source=download.splitlines(keepends=True), execution_count=None, outputs=[])])
    nb['metadata'].pop('papermill', None)
    (dest / f'validation_{arm}.ipynb').write_text(json.dumps(nb, indent=1) + '\n', encoding='utf-8')

with zipfile.ZipFile(dest / 'validation_inputs.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(inputs.rglob('*')):
        if p.is_file():
            z.write(p, p.relative_to(inputs).as_posix())

# Confirm the configuration comparison and identical task cohort before delivery.
a, b = inputs / 'variants/A_exp2/sample_submission', inputs / 'variants/B_run3/sample_submission'
differences = [p.relative_to(a).as_posix() for p in a.rglob('*') if p.is_file() and p.read_bytes() != (b / p.relative_to(a)).read_bytes()]
assert differences == ['prompts/system.md'], differences
print('Created validation notebooks and shared inputs. Only agent configuration difference:', differences)
print('Unused task IDs:', ', '.join(manifest['task_ids']))
