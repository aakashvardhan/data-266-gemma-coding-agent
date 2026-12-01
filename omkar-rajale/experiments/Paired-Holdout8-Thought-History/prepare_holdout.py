"""Freeze an ID/repository-only unused cohort and prepare one paired GPU notebook."""
import ast
import hashlib
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OMKAR=ROOT.parent
BASE=OMKAR/'Final-31B-Run3'
data=ROOT.parents[2]/'competition/tasks.jsonl'
screen=OMKAR/'Run-3-symbol-retrieval/screening/screening_v1.json'
validation=OMKAR/'Validation-Exp2-vs-Run3/inputs/validation_unused_v1.json'
used=set(json.loads(screen.read_text())['task_ids'])|set(json.loads(validation.read_text())['task_ids'])
records=[json.loads(line) for line in data.read_text(encoding='utf-8').splitlines() if line.strip()]
assert len(used)==36 and len(records)==129
seed='paired_thought_history_holdout8_v1|266|'
by_repo={}
for repo,count in [('fastapi/fastapi',4),('Textualize/rich',3),('psf/requests',1)]:
    candidates=[t['instance_id'] for t in records if t['repo']==repo and t['instance_id'] not in used]
    by_repo[repo]=sorted(candidates,key=lambda tid:hashlib.sha256((seed+tid).encode()).hexdigest())[:count]
f=by_repo['fastapi/fastapi'];r=by_repo['Textualize/rich'];q=by_repo['psf/requests']
ids=[f[0],r[0],f[1],q[0],r[1],f[2],r[2],f[3]]
selection={'subset_id':'paired_thought_history_holdout8_v1','task_ids':ids,'task_count':8,
    'repository_counts':{k:len(v) for k,v in by_repo.items()},'excluded_previously_evaluated_ids':sorted(used),
    'selection_method':'Within repository, SHA256 rank of fixed seed plus task ID; 4 FastAPI, 3 Rich, 1 Requests; interleave repositories. IDs/repository only, no problem text, solution/test patches or outcomes used to choose IDs.',
    'selection_seed':seed,'tasks_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),
    'source_manifest_sha256':{'screening':hashlib.sha256(screen.read_bytes()).hexdigest(),'prior_validation':hashlib.sha256(validation.read_bytes()).hexdigest()},
    'freshness_scope':'Disjoint from the recorded 24-task screening and 12-task validation sets. Not a claim about unrecorded teammate experiments.',
    'httpx_note':'The only public HTTPX task is in the earlier screening set. No fresh HTTPX task is available; do not reuse it and call it unused.'}
assert len(set(ids))==8 and not set(ids)&used
selection_path=ROOT/'holdout8_manifest.json'
if selection_path.exists():assert json.loads(selection_path.read_text())==selection,'Frozen selection changed; do not silently resample'
else:selection_path.write_text(json.dumps(selection,indent=2)+'\n')

def archive_files(path):
    with zipfile.ZipFile(path) as archive:return {n:archive.read(n) for n in archive.namelist()}
a=archive_files(BASE/'results/submission.zip')
b=archive_files(OMKAR/'Run3-Exclude-Thought-History/results/submission.zip')
assert set(a)==set(b) and [n for n in a if a[n]!=b[n]]==['configs/sampling.yaml']
assert b['configs/sampling.yaml']==a['configs/sampling.yaml'].replace(b'include_thoughts: true',b'include_thoughts: false')
hashes={arm:{n:hashlib.sha256(content).hexdigest() for n,content in files.items()}
    for arm,files in [('A_run3',a),('B_no_thoughts',b)]}
with zipfile.ZipFile(BASE/'results/final_run3_results.zip') as archive:runtime=json.loads(archive.read('run/runtime.json'))
runner=(ROOT/'paired_support.py').read_text(encoding='utf-8')
protocol={'only_agent_difference':'include_thoughts true versus false; thinking_budget=4096',
    'arms':{'A_run3':'Latest 0.13 Run-3 configuration','B_no_thoughts':'Verified 11/24 candidate'},
    'agent_file_hashes':hashes,'baseline_runtime':runtime,'runner_sha256':hashlib.sha256(runner.encode()).hexdigest(),
    'agent_evaluations':16,'agent_time_cap_minutes':64,'new_input_upload_required':False}
(ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
base_nb=json.loads((BASE/'final_31b_run3_24tasks.ipynb').read_text())
cells=[]
def md(text):cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True)))
def code(text):
    compile(text,'<paired holdout notebook>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    cells.append(dict(cell_type='code',metadata={},source=text.splitlines(keepends=True),outputs=[],execution_count=None))
md('''# Paired holdout: eight unused tasks, two configurations, one server startup

A = latest Run-3, include_thoughts=true. B = the candidate, include_thoughts=false. Both retain thinking budget 4096, max output 16384, all other agent files/settings, four-minute task budgets and the same repaired evaluator. The exact previously verified agent file hashes are checked before inference.

Frozen holdout: 4 FastAPI, 3 Rich, 1 Requests; disjoint from the earlier 24+12 recorded tasks. The single HTTPX task is already used and is not presented as new validation. No outcome/solution-based selection or task replacement. Both arms run every selected task once. Arm order alternates AB/BA by task.

Reuse the existing private Omkar Final 31B Run3 Inputs dataset, competition data, official wheelhouse and Google 31B Other/v2 model. No new dataset upload. Use pinned Python 3.12, L4 x4, internet off.

Only 16 agent evaluations total: 8 x 2 x 4 minutes = 64 minutes capped agent time, plus setup, fresh reference checks, verification and one shared vLLM startup. Estimate roughly 1.5–2.5 hours, not a guarantee; a three-hour soft session deadline preserves checkpoints. No 24- or 129-task regeneration. No competition submission or new training occurs.
''')
md('## 1. Install the same official offline GPU runtime\n')
code(''.join(base_nb['cells'][2]['source']))
md('''## 2. Validate both arms and the frozen eight tasks

Leave RESUME_FROM=None for the first run. The original final-input dataset stays read-only; two writable agent copies are created. Existing 24-task runs cannot resume this paired holdout.
''')
code('''import json,hashlib,platform,importlib.metadata
from datetime import datetime,timezone
import yaml
import torch
from swegemma.models import load_tasks
from swegemma.deduplication import resolve_task_snapshot_paths
RESUME_FROM=None
DATA_DIR=Path('/kaggle/input/competitions/gemma-4-developer-agent')
matches=list(Path('/kaggle/input').rglob('final_manifest.json'))
assert len(matches)==1,f'Attach exactly one original final input dataset; found {matches}'
BUNDLE=matches[0].parent
sys.path.insert(0,str(BUNDLE))
from final_support import check_inputs,patched_verifier
from experiment_tools import fingerprint,prepare_run,write_json
INPUT_MANIFEST=check_inputs(BUNDLE,DATA_DIR)
HOLDOUT='''+repr(selection)+'''
PROTOCOL='''+repr(protocol)+'''
MODEL_NAME=INPUT_MANIFEST['model']
assert MODEL_NAME=='gemma-4-31b-it-qat-w4a16-ct'
MODEL_PATH=Path('/kaggle/input/models/google/gemma-4/other')/MODEL_NAME/'2'
assert MODEL_PATH.is_dir(),'Attach Google 31B Other/version 2 weights'
assert torch.cuda.is_available() and torch.cuda.device_count()==4,'Use L4 x4'
assert all('L4' in torch.cuda.get_device_name(i) for i in range(4))
gpu_count=4
all_tasks=load_tasks(DATA_DIR/'tasks.jsonl');by_id={t.instance_id:t for t in all_tasks}
assert len(all_tasks)==len(by_id)==129
assert len(HOLDOUT['task_ids'])==len(set(HOLDOUT['task_ids']))==8
assert not set(HOLDOUT['task_ids'])&set(HOLDOUT['excluded_previously_evaluated_ids'])
assert hashlib.sha256((DATA_DIR/'tasks.jsonl').read_bytes()).hexdigest()==HOLDOUT['tasks_sha256']
tasks=[by_id[tid] for tid in HOLDOUT['task_ids']]
for task in tasks:
    snap,base,delta=resolve_task_snapshot_paths(DATA_DIR/'snapshots',task.instance_id,task.repo)
    assert snap.exists(),f'Missing snapshot {task.instance_id}'
    stem=f"{task.repo.split('/')[-1]}_{task.base_commit}"
    assert (DATA_DIR/'graphs'/f'{stem}.json').is_file()
    assert (DATA_DIR/'embeddings'/f'{stem}.npz').is_file()
OUTPUT_DIR=Path('/kaggle/working')/('paired_thought_history8_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
OUTPUT_DIR.mkdir()
ARM_DIRS={arm:OUTPUT_DIR/'agents'/arm for arm in ['A_run3','B_no_thoughts']}
for arm,path in ARM_DIRS.items():shutil.copytree(BUNDLE/'sample_submission',path)
p=ARM_DIRS['B_no_thoughts']/'configs/sampling.yaml'
text=p.read_bytes()
assert text.count(b'include_thoughts: true')==1
p.write_bytes(text.replace(b'include_thoughts: true',b'include_thoughts: false'))
from adk_submission import validate_directory
from adk_submission.discovery import discover_declared_models
from swegemma.config import build_submission_limits
limits,gen_constraints=build_submission_limits()
for arm,path in ARM_DIRS.items():
    actual={p.relative_to(path).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in path.rglob('*') if p.is_file()}
    assert actual==PROTOCOL['agent_file_hashes'][arm],f'{arm} is not the exact previously evaluated configuration'
    validate_directory(path,limits=limits)
    assert discover_declared_models(path)=={MODEL_NAME}
    budget=yaml.safe_load((path/'eval_config.yaml').read_text())['evaluation']
    sampling=yaml.safe_load((path/'configs/sampling.yaml').read_text())
    assert budget=={'timeout_seconds':120,'max_tool_calls':100,'max_time_minutes':4,'max_turns':150}
    assert sampling['thinking_config']=={'thinking_budget':4096,'include_thoughts':arm=='A_run3'}
    assert sampling['max_output_tokens']==16384
runtime={'python':platform.python_version(),'gpu_names':[torch.cuda.get_device_name(i) for i in range(4)],
    'packages':{n:importlib.metadata.version(n) for n in ['swegemma','adk-submission','adk-eval-core','vllm','google-adk','litellm']}}
assert runtime==PROTOCOL['baseline_runtime'],'Pinned runtime changed; inspect before spending inference quota'
identity_data={'input_manifest':INPUT_MANIFEST,'holdout':HOLDOUT,'protocol':PROTOCOL,'runtime':runtime}
identity_data['arm_fingerprints']={arm:fingerprint(path,DATA_DIR/'tasks.jsonl',identity_data) for arm,path in ARM_DIRS.items()}
IDENTITY=hashlib.sha256(json.dumps(identity_data,sort_keys=True).encode()).hexdigest()
RUN_DIR=OUTPUT_DIR/'run'
if RESUME_FROM is not None:
    previous=Path(RESUME_FROM)
    assert (previous/'run_manifest.json').is_file(),'RESUME_FROM must point to the previous paired run/ folder'
    shutil.copytree(previous,RUN_DIR)
prepare_run(tasks,RUN_DIR,IDENTITY)
write_json(RUN_DIR/'holdout_manifest.json',HOLDOUT)
write_json(RUN_DIR/'protocol.json',PROTOCOL)
write_json(RUN_DIR/'runtime.json',runtime)
print('PAIRED HOLDOUT: 8 unused tasks, 16 agent evaluations total, one shared server startup')
print('A include_thoughts=True; B include_thoughts=False; thinking_budget=4096 in BOTH')
print('Frozen task IDs:',HOLDOUT['task_ids'])
print('Results:',OUTPUT_DIR)
'''+runner+'''
write_json(RUN_DIR/'planned_schedule.json',make_schedule(HOLDOUT['task_ids']))
''')
md('''## 3. Preflight dependencies and verify all eight frozen reference controls

No model is loaded for these checks. They assess whether the local verifier can grade the selected tasks. Do not swap out failed reference controls or proceed past a failure. If a check fails, use Section 6 to download the diagnostic evidence and stop the session before model startup. Frozen IDs remain unchanged for any repair/retry.
''')
code('''from preflight import preflight
PREFLIGHT_REPORT=RUN_DIR/'preflight.json'
if not PREFLIGHT_REPORT.exists():preflight(BUNDLE,PREFLIGHT_REPORT)
checks=json.loads(PREFLIGHT_REPORT.read_text())
assert len(checks)==5 and all(r.get('passed') for r in checks)
health=await check_holdout_references(DATA_DIR,BUNDLE,RUN_DIR/'health',tasks)
failed=[r['instance_id'] for r in health if not r['resolved']]
assert not failed,f'Reference controls failed for {failed}. Download evidence in Section 6; do not start the model or change task IDs.'
print('All 8 frozen reference controls passed; continue to the single model-server startup.')
''')
md('## 4. Start the 31B server once for both configurations\n\nThe weights, model alias and server settings are shared. Conversation contexts, workspaces, metrics and agent directories are separate for each evaluation.\n')
code("AGENT_DIR=ARM_DIRS['A_run3']\n"+''.join(base_nb['cells'][8]['source']))
md('''## 5. Run the 16 interleaved evaluations and show the paired comparison

Both arms evaluate each task once. Order alternates AB/BA across the eight tasks. Completed evaluations, including legitimate failures, are retained on resume. The server stops in finally when this stage exits. No prompt, sampling, time-budget, or verifier changes are made after seeing outcomes.
''')
code('''from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.config import EvalConfig
from swegemma.evaluate import Evaluator
evaluators={}
for arm,path in ARM_DIRS.items():
    config=EvalConfig(tasks_path=DATA_DIR/'tasks.jsonl',snapshots_dir=DATA_DIR/'snapshots',
        results_dir=RUN_DIR/'arms'/arm/'harness',submission_dir=path,models=models,sandbox='subprocess',
        timeout_seconds=120,verification_timeout_seconds=300,max_time_minutes=4,max_tool_calls=100,max_turns=150,
        limits=limits,generation_constraints=gen_constraints,adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(min_tokens=2048,ttl_seconds=1800,cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15,overlap_size=2,token_threshold=14336,event_retention_size=5),
        graph_dir=str(DATA_DIR/'graphs'),embeddings_dir=str(DATA_DIR/'embeddings'),wheels_dir=DATA_DIR/'wheels',verbose=False)
    evaluators[arm]=Evaluator(config)
try:
    paired_summary=await run_paired(evaluators,tasks,BUNDLE,RUN_DIR,IDENTITY,health,session_deadline=SESSION_DEADLINE)
finally:
    server_instance.stop()
    server_instance=None
import pandas as pd
display(pd.DataFrame([{'arm':arm,**paired_summary[arm]} for arm in ['A_run3','B_no_thoughts']]))
display(pd.DataFrame(paired_summary['pairs']))
print('Candidate gained:',paired_summary['candidate_gained_ids'])
print('Candidate lost:',paired_summary['candidate_lost_ids'])
print('Completed:',paired_summary['completed_agent_evaluations'],'/ 16 evaluations')
print(paired_summary['decision'])
''')
md('''## 6. Download paired evidence and stop the GPU session

Use this cell even after a preflight failure or interrupted run. Download the executed notebook as well. Save both under this experiment's results/ folder. No submission ZIP is created or uploaded here: the candidate archive from the previous 24-task run is already verified, and the decision whether to use it follows this holdout review.
''')
code('''import base64,zipfile
from IPython.display import HTML,display
assert OUTPUT_DIR.exists()
evidence=Path('/kaggle/working/paired_holdout8_thought_history_results.zip')
with zipfile.ZipFile(evidence,'w',zipfile.ZIP_DEFLATED) as archive:
    for p in sorted(OUTPUT_DIR.rglob('*')):
        if p.is_file():archive.write(p,p.relative_to(OUTPUT_DIR).as_posix())
if evidence.stat().st_size<=50*1024*1024:
    encoded=base64.b64encode(evidence.read_bytes()).decode('ascii')
    display(HTML(f'<a download="{evidence.name}" href="data:application/zip;base64,{encoded}">Download paired holdout results/checkpoints</a>'))
else:print('Download the archive using the Output panel:',evidence)
print('Download the executed notebook too, then stop the GPU session. Do not Save & Run All just to download.')
''')
nb={'cells':cells,'metadata':base_nb['metadata'],'nbformat':4,'nbformat_minor':5}
(ROOT/'paired_holdout8_thought_history.ipynb').write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
(ROOT/'results').mkdir(exist_ok=True)
print('Prepared paired 8-task notebook, 16 evaluations; selection:',ids)
