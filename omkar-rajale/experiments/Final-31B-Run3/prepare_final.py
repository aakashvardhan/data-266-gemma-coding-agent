"""Prepare the final full-public evaluation notebook and private input dataset."""
import ast
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OMKAR=ROOT.parent
RUN3=OMKAR/'Run-3-symbol-retrieval'
REPAIR=OMKAR/'Environment-Repair-Diagnostic'
INPUTS=ROOT/'inputs'
INPUTS.mkdir(exist_ok=True)
shutil.copytree(RUN3/'sample_submission',INPUTS/'sample_submission',dirs_exist_ok=True)
for name,source in [('experiment_tools.py',RUN3/'experiment_tools.py'),
                    ('repair_support.py',REPAIR/'repair_support.py'),
                    ('control_probes.py',REPAIR/'inputs/control_probes.py'),
                    ('preflight.py',REPAIR/'preflight.py'),
                    ('final_support.py',ROOT/'final_support.py')]:
    shutil.copy2(source,INPUTS/name)
shutil.copytree(REPAIR/'inputs/repair_wheels',INPUTS/'repair_wheels',dirs_exist_ok=True)
# A complete FastAPI verification overlay, preserving the previously tested versions.
shutil.copytree(REPAIR/'inputs/dependency_wheels',INPUTS/'repair_wheels/fastapi',dirs_exist_ok=True)
for p in (REPAIR/'inputs/repair_wheels/async').glob('*.whl'):
    target=INPUTS/'repair_wheels/fastapi'/p.name
    if target.exists():assert target.read_bytes()==p.read_bytes()
    else:shutil.copy2(p,target)
shutil.copy2(REPAIR/'inputs/repair_dependency_lock.json',INPUTS/'repair_dependency_lock.json')
shutil.copy2(REPAIR/'inputs/dependency_lock.json',INPUTS/'fastapi_base_dependency_lock.json')
shutil.copy2(REPAIR/'flasgger_build_provenance.json',INPUTS/'flasgger_build_provenance.json')

tasks_path=ROOT.parents[2]/'competition/tasks.jsonl'
raw_tasks=[json.loads(line) for line in tasks_path.read_text(encoding='utf-8').splitlines() if line.strip()]
screening=json.loads((RUN3/'screening/screening_v1.json').read_text())['task_ids']
validation=json.loads((OMKAR/'Validation-Exp2-vs-Run3/inputs/validation_unused_v1.json').read_text())['task_ids']
known=set(screening+validation)
assert len(known)==36 and len(raw_tasks)==129
unseen=[t['instance_id'] for t in raw_tasks if t['instance_id'] not in known]
assert len(unseen)==93
manifest={'version':1,'candidate':'Unchanged Omkar Run-3 symbol-retrieval agent',
    'selection_reason':'Small preliminary local advantage over Exp2; not proven to beat its Kaggle 0.13. No untested Run4 reasoning change.',
    'model':'gemma-4-31b-it-qat-w4a16-ct','task_count':129,
    'task_ids':unseen+validation+screening,'previously_unseen_task_ids':unseen,'development_task_ids':validation+screening,
    'tasks_sha256':hashlib.sha256(tasks_path.read_bytes()).hexdigest(),
    'verification_source_sha256':json.loads(zipfile.ZipFile(REPAIR/'results/environment_repair_diagnostic_results.zip').read('runtime.json'))['verification_source_sha256'],
    'submission_files':{p.relative_to(INPUTS/'sample_submission').as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((INPUTS/'sample_submission').rglob('*')) if p.is_file()},
    'known_uncertain_standard_reference_ids':['fastapi_15763','rich_3064'],
    'evaluation_policy':'Notebook-only Phase-2 dependency/import repairs; original grading command retained. No repair wheels, gold patches, logs or helpers are packaged as agent files.',
    'file_hashes':{p.relative_to(INPUTS).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(INPUTS.rglob('*')) if p.is_file() and p.name!='final_manifest.json' and '__pycache__' not in p.parts}}
(INPUTS/'final_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')

old=json.loads((RUN3/'omkar_run3_symbol_retrieval.ipynb').read_text(encoding='utf-8'))
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True)))
def code(s):
    compile(s,'<final notebook>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    cells.append(dict(cell_type='code',metadata={},source=s.splitlines(keepends=True),outputs=[],execution_count=None))
md('''# Final 31B Run-3: evaluate 129 public tasks and package the agent

Candidate: unchanged Run-3 agent, no LoRA, one analyzer, four minutes/task, 100 tool calls, 150 turns, thinking 4096, include_thoughts true, output 16384. No new agent change is introduced. Sushma Exp2 retains the best confirmed Kaggle score (0.13); Run3's advantage remains provisional.

Use a copy of the working pinned Python 3.12 Kaggle notebook. Attach final_run3_inputs.zip as one PRIVATE dataset, competition data, the official runtime wheelhouse, and Google Gemma 4 31B Other/v2 weights. Remove older custom experiment/diagnostic datasets and other model variants. Accelerator L4 x4; internet off.

All 129 public tasks are evaluated serially, starting with the 93 not used in prior screening/validation. The per-task generation cap totals 8h36m for 129 tasks; setup, model startup, and verification add time. Allow roughly 9–12+ hours, with no completion guarantee. This notebook stops starting new tasks near a 10.5-hour session deadline and saves checkpoints; resume if needed. Local wall time differs from competition generation budgets.

Local verification repairs are applied only in Phase 2, not to agent generation or the submitted ZIP. Standard grading commands remain intact; fastapi_15763 and rich_3064 retain known reference-control uncertainty. The final ZIP contains agent YAML and prompts, not generated task patches, reference solutions, dependency wheels, or evaluator helpers. No automatic Kaggle submission occurs.
''')
md('## 1. Install the official offline GPU runtime\n')
code('''import time
SESSION_STARTED=time.monotonic()
SESSION_DEADLINE=SESSION_STARTED+10.5*60*60
import sys
assert sys.version_info[:2]==(3,12), 'Copy the pinned working Python 3.12 notebook; do not use a fresh 3.13 environment.'
'''+''.join(old['cells'][2]['source']))
md('## 2. Find inputs, select all tasks, and create the checkpoint directory\n\nLeave RESUME_FROM=None for a new run. To resume, attach the downloaded/extracted previous results as an input and set RESUME_FROM to its run/ directory. Completed task records are retained; fingerprints must match.\n')
code('''import json,hashlib,platform,importlib.metadata
from datetime import datetime,timezone
import yaml
import torch
from swegemma.models import load_tasks

RESUME_FROM=None
DATA_DIR=Path('/kaggle/input/competitions/gemma-4-developer-agent')
matches=list(Path('/kaggle/input').rglob('final_manifest.json'))
assert len(matches)==1, f'Attach exactly one final input dataset, found {matches}'
BUNDLE=matches[0].parent
sys.path.insert(0,str(BUNDLE))
from final_support import check_inputs,health_check,evaluate_all,export_final_reports,package_submission
from experiment_tools import fingerprint,prepare_run,write_json
MANIFEST=check_inputs(BUNDLE,DATA_DIR)
MODEL_NAME=MANIFEST['model']
MODEL_PATH=Path('/kaggle/input/models/google/gemma-4/other')/MODEL_NAME/'2'
assert MODEL_PATH.is_dir(), 'Attach Google Gemma 4 / Other / gemma-4-31b-it-qat-w4a16-ct / version 2'
assert torch.cuda.is_available() and torch.cuda.device_count()==4, 'Select GPU L4 x4'
assert all('L4' in torch.cuda.get_device_name(i) for i in range(4)), 'Expected four NVIDIA L4 GPUs'
gpu_count=4
all_tasks=load_tasks(DATA_DIR/'tasks.jsonl')
by_id={t.instance_id:t for t in all_tasks}
assert len(all_tasks)==len(by_id)==129
tasks=[by_id[tid] for tid in MANIFEST['task_ids']]
from swegemma.deduplication import resolve_task_snapshot_paths
for task in tasks:
    snap,base,delta=resolve_task_snapshot_paths(DATA_DIR/'snapshots',task.instance_id,task.repo)
    assert snap.exists(), f'Missing snapshot for {task.instance_id}'
    stem=f"{task.repo.split('/')[-1]}_{task.base_commit}"
    assert (DATA_DIR/'graphs'/f'{stem}.json').is_file(),f'Missing graph: {stem}'
    assert (DATA_DIR/'embeddings'/f'{stem}.npz').is_file(),f'Missing embeddings: {stem}'
OUTPUT_DIR=Path('/kaggle/working')/('final_run3_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
OUTPUT_DIR.mkdir()
AGENT_DIR=OUTPUT_DIR/'sample_submission'
shutil.copytree(BUNDLE/'sample_submission',AGENT_DIR)
budgets=yaml.safe_load((AGENT_DIR/'eval_config.yaml').read_text())['evaluation']
sampling=yaml.safe_load((AGENT_DIR/'configs/sampling.yaml').read_text())
assert budgets=={'timeout_seconds':120,'max_tool_calls':100,'max_time_minutes':4,'max_turns':150}
assert sampling['thinking_config']=={'thinking_budget':4096,'include_thoughts':True}
assert sampling['max_output_tokens']==16384
runtime={'python':platform.python_version(),'gpu_names':[torch.cuda.get_device_name(i) for i in range(4)],
 'packages':{n:importlib.metadata.version(n) for n in ['swegemma','adk-submission','adk-eval-core','vllm','google-adk','litellm']}}
IDENTITY=fingerprint(AGENT_DIR,DATA_DIR/'tasks.jsonl',{'manifest':MANIFEST,'runtime':runtime})
RUN_DIR=OUTPUT_DIR/'run'
if RESUME_FROM is not None:
    previous=Path(RESUME_FROM)
    assert (previous/'run_manifest.json').is_file(), 'Select the prior run/ directory'
    shutil.copytree(previous,RUN_DIR)
prepare_run(tasks,RUN_DIR,IDENTITY)
write_json(RUN_DIR/'runtime.json',runtime)
write_json(RUN_DIR/'input_manifest.json',MANIFEST)
write_json(RUN_DIR/'run_config.json',{'candidate':MANIFEST['candidate'],'budgets':budgets,'sampling':sampling})
from adk_submission import validate_directory
from swegemma.config import build_submission_limits
limits,gen_constraints=build_submission_limits()
validate_directory(AGENT_DIR,limits=limits)
CANDIDATE_SHA256=package_submission(AGENT_DIR,OUTPUT_DIR/'submission_candidate.zip',limits)
print('Candidate ZIP validated; final submission.zip is released after evaluation completes.')
print('Tasks:',len(tasks),'including previously unused:',len(MANIFEST['previously_unseen_task_ids']))
print('Results:',OUTPUT_DIR)
''')
md('''## 3. Check dependency fixtures and reference controls before model startup

The five package preflights and twelve reference checks use CPU. Ten reference controls are expected to pass. The known unresolved standard controls, fastapi_15763 and rich_3064, are reported explicitly. The async-auto trial passed earlier but is not silently added to the standard grading command. An unexpected failed control stops this notebook before vLLM starts. These public reference patches are used only inside verification.
''')
code('''from preflight import preflight
PREFLIGHT_REPORT=RUN_DIR/'preflight.json'
if not PREFLIGHT_REPORT.exists():
    preflight_results=preflight(BUNDLE,PREFLIGHT_REPORT)
else:
    preflight_results=json.loads(PREFLIGHT_REPORT.read_text())
assert len(preflight_results)==5 and all(r.get('passed') for r in preflight_results)
health=await health_check(DATA_DIR,BUNDLE,RUN_DIR/'health',all_tasks)
print('Known verification uncertainty:',[r['instance_id'] for r in health if not r['resolved']])
print('Health checks complete; continue to model startup.')
''')
md('## 4. Start the official 31B vLLM server on four L4 GPUs\n')
server=''.join(old['cells'][8]['source'])
# The retained server code expects the same model and GPU globals as Run-3.
server='import re\n'+server
code(server)
md('''## 5. Evaluate all 129 tasks with checkpoints

This is the long GPU stage. Failed task tests and agent timeouts are recorded and processing continues. Three consecutive Python/infrastructure exceptions stop the run for investigation. If the session deadline is approaching, the loop stops at a task boundary: download the partial evidence and resume in another session. The model server stops when the loop exits. Do not interpret a local repaired rate as the hidden leaderboard score.
''')
code('''from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.config import EvalConfig
from swegemma.evaluate import Evaluator
eval_config=EvalConfig(tasks_path=DATA_DIR/'tasks.jsonl',snapshots_dir=DATA_DIR/'snapshots',
 results_dir=RUN_DIR/'harness',submission_dir=AGENT_DIR,models=models,sandbox='subprocess',
 timeout_seconds=120,verification_timeout_seconds=300,max_time_minutes=4,max_tool_calls=100,max_turns=150,
 limits=limits,generation_constraints=gen_constraints,adapter_manifest=adapters,
 context_cache_config=ContextCacheConfig(min_tokens=2048,ttl_seconds=1800,cache_intervals=10),
 events_compaction_config=EventsCompactionConfig(compaction_interval=15,overlap_size=2,token_threshold=14336,event_retention_size=5),
 graph_dir=str(DATA_DIR/'graphs'),embeddings_dir=str(DATA_DIR/'embeddings'),wheels_dir=DATA_DIR/'wheels',verbose=False)
evaluator=Evaluator(eval_config)
try:
    rows=await evaluate_all(evaluator,tasks,RUN_DIR,BUNDLE,IDENTITY,health,session_deadline=SESSION_DEADLINE)
finally:
    server_instance.stop()
    server_instance=None
summary=json.loads((RUN_DIR/'summary.json').read_text())
print(json.dumps(summary,indent=2))
import pandas as pd
metrics=pd.DataFrame(rows)
display(metrics)
unseen=set(MANIFEST['previously_unseen_task_ids'])
fresh=[r for r in rows if r['instance_id'] in unseen]
print('Previously unused public tasks:',len(fresh),'/ 93; locally resolved:',sum(r['resolved'] for r in fresh))
print('Report uncertain verification cases separately; these counts are not Kaggle scores.')
''')
md('''## 6. Release submission.zip after all tasks complete

Only declarative agent configuration and prompts are packaged. Local verification repairs do not accompany the agent. A completion check prevents a partial evaluation from being labeled final. Completed tasks can legitimately have failures/timeouts; infrastructure exceptions require review. If incomplete, use Section 7 to download checkpoints, then resume.
''')
code('''summary=json.loads((RUN_DIR/'summary.json').read_text())
assert summary['complete'], 'Public evaluation is incomplete. Download partial results in Section 7 and resume.'
assert not summary['infrastructure_error_ids'], 'Inspect infrastructure errors before releasing the final archive.'
assert fingerprint(AGENT_DIR,DATA_DIR/'tasks.jsonl',{'manifest':MANIFEST,'runtime':runtime})==IDENTITY, 'Agent configuration or runtime identity changed'
zip_path=Path('/kaggle/working/submission.zip')
submission_sha256=package_submission(AGENT_DIR,zip_path,limits)
assert submission_sha256==CANDIDATE_SHA256, 'Archive content changed after candidate validation'
write_json(OUTPUT_DIR/'submission_record.json',{'candidate':MANIFEST['candidate'],'sha256':submission_sha256,
 'public_tasks_completed':129,'local_summary':summary,'kaggle_score':None,'competition_submission_performed':False})
print('Created',zip_path,'bytes:',zip_path.stat().st_size,'sha256:',submission_sha256)
print('Submit this agent ZIP manually on the competition File Upload tab. Local repair files are excluded.')
''')
md('''## 7. Download submission and evidence; also use this after interruption

Download the executed notebook too. Stop the session after saving the files. Do not use Save & Run All just to download, because it starts the long evaluation again. The evidence ZIP includes configuration, checkpoint metrics, patches, logs, and health reports. If the final ZIP has not been released, submission_candidate.zip is clearly identified as a candidate and should not be confused with a completed full-public evaluation.
''')
code('''import base64,io,zipfile
from IPython.display import HTML,display
def download_link(path,label):
    if path.stat().st_size>50*1024*1024:
        print('Large archive: download from the Output panel:',path)
        return
    payload=base64.b64encode(path.read_bytes()).decode('ascii')
    display(HTML(f'<a download="{path.name}" href="data:application/zip;base64,{payload}">{label}</a>'))
assert OUTPUT_DIR.exists()
final_zip=Path('/kaggle/working/submission.zip')
if final_zip.exists() and (OUTPUT_DIR/'submission_record.json').exists():
    download_link(final_zip,'Download submission.zip for Kaggle')
else:
    print('Final submission ZIP not released yet; preserve evidence and resume/check errors.')
evidence=Path('/kaggle/working/final_run3_results.zip')
with zipfile.ZipFile(evidence,'w',zipfile.ZIP_DEFLATED) as archive:
    for p in sorted(OUTPUT_DIR.rglob('*')):
        if p.is_file():archive.write(p,p.relative_to(OUTPUT_DIR).as_posix())
    if final_zip.exists() and (OUTPUT_DIR/'submission_record.json').exists():archive.write(final_zip,'submission.zip')
download_link(evidence,'Download all final-run results/checkpoints')
print('Download the executed .ipynb too, then stop the GPU session.')
''')
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python','version':'3.12.13'}},'nbformat':4,'nbformat_minor':5}
(ROOT/'final_31b_run3.ipynb').write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
with zipfile.ZipFile(ROOT/'final_run3_inputs.zip','w',zipfile.ZIP_DEFLATED) as archive:
    for p in sorted(INPUTS.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts:archive.write(p,p.relative_to(INPUTS).as_posix())
(ROOT/'results').mkdir(exist_ok=True)
print('Prepared final notebook:',len(cells),'cells;',len(manifest['task_ids']),'tasks;',len(unseen),'previously unused')
# The quota-conscious 24-task variant is the default deliverable.
import runpy
runpy.run_path(str(ROOT/'prepare_budget_notebook.py'),run_name='__main__')
