"""Make the 24-task screening run the default without reuploading input data."""
import ast
import json
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parent
screening=json.loads((ROOT.parent/'Run-3-symbol-retrieval/screening/screening_v1.json').read_text())
source=ROOT/'final_31b_run3.ipynb'
nb=json.loads(source.read_text(encoding='utf-8'))
assert 'All 129 public tasks are evaluated serially' in ''.join(nb['cells'][0]['source']), 'Run prepare_final.py first'
shutil.copy2(source,ROOT/'final_31b_run3_full129.ipynb')
def set_text(index,text):nb['cells'][index]['source']=text.splitlines(keepends=True)
def get(index):return ''.join(nb['cells'][index]['source'])
set_text(0,'''# Final 31B Run-3: 24 varied screening tasks and submission packaging

This quota-conscious notebook evaluates the SAME frozen screening_v1 set used in the earlier GPU experiments: 12 FastAPI, 8 Rich, 3 Requests, 1 HTTPX. It does not run all 129 public tasks. Task choice and order are unchanged, preserving comparison with Run-3 and Sushma Exp2. This is a development screening check, not an independent validation result or a Kaggle score.

Candidate configuration is unchanged Run-3: 31B, no adapters, one analyzer, four minutes/task, 100 tools, 150 turns, thinking 4096, include_thoughts true, output 16384. Local verification repairs remain notebook-only. The submitted agent will be evaluated on Kaggle's own tasks; the 24-task local subset does not limit that evaluation.

Reuse the existing Omkar Final 31B Run3 Inputs dataset, competition data, official wheelhouse, and Google 31B Other/v2 model. No dataset reupload is needed. Copy the working pinned Python 3.12 notebook and import this file. L4 x4; internet off.

24 x four minutes = 96 minutes of capped agent time, plus setup, model startup and verification. Estimate roughly 1.5–2.5 hours, with a three-hour soft session deadline and checkpoints if needed. This is an estimate, not a quota guarantee. Five short reference health checks cover all four repositories before model startup.
''')
set_text(2,get(2).replace('SESSION_STARTED+10.5*60*60','SESSION_STARTED+3*60*60'))
set_text(3,'## 2. Select the fixed 24-task screening set and create checkpoints\n\nReuse the existing final-input dataset. Leave RESUME_FROM=None for a fresh 24-task run. A previous 129-task run cannot be resumed as this different subset.\n')
text=get(4)
needle="MANIFEST=check_inputs(BUNDLE,DATA_DIR)\n"
insert=needle+'''# The input manifest inventories the full public universe. Evaluate only this frozen subset.
EVALUATION_TASK_IDS='''+repr(screening['task_ids'])+'''
assert len(EVALUATION_TASK_IDS)==len(set(EVALUATION_TASK_IDS))==24
assert set(EVALUATION_TASK_IDS)<=set(MANIFEST['task_ids'])
MANIFEST=dict(MANIFEST,task_ids=EVALUATION_TASK_IDS,task_count=24,
    evaluation_subset_id='screening_v1',previously_unseen_task_ids=[],
    local_health_ids=['fastapi_14303','rich_4070','rich_3296','requests_7502','httpx_3672'])
import final_support as final_helpers
final_helpers.HEALTH_IDS=MANIFEST['local_health_ids']
'''
assert needle in text
text=text.replace(needle,insert)
text=text.replace("print('Tasks:',len(tasks),'including previously unused:',len(MANIFEST['previously_unseen_task_ids']))",
    "assert len(tasks)==24\nprint('LOCAL EVALUATION: 24 screening tasks only; 12 FastAPI / 8 Rich / 3 Requests / 1 HTTPX')")
set_text(4,text)
set_text(5,'''## 3. Preflight dependencies and five reference controls

These short checks cover FastAPI, Requests, HTTPX, and both Rich dependency profiles. All five are expected to pass. The earlier known failing controls fastapi_15763 and rich_3064 are outside this unchanged 24-task screening set; they are not rerun here. An unexpected failed health control stops the notebook before model startup.
''')
set_text(8,get(8))
set_text(9,'''## 5. Evaluate the 24 screening tasks with checkpoints

Only the fixed 24 tasks run. Normal unresolved tests/timeouts are recorded and processing continues. Repeated infrastructure exceptions stop the run. If the three-hour soft session deadline approaches, preserve checkpoints and resume. The model server stops when this loop exits.
''')
text=get(10)
start=text.index("unseen=set(MANIFEST['previously_unseen_task_ids'])")
text=text[:start]+'''print('Screening completion:',len(rows),'/ 24')
print('Same task cohort as earlier screening; verification environment differs, so compare carefully.')
print('The remaining 105 public tasks are not evaluated by this notebook. Kaggle scoring is separate.')
'''
set_text(10,text)
text=get(12).replace("'public_tasks_completed':129", "'public_tasks_completed':len(tasks),'evaluation_subset_id':'screening_v1'")
set_text(12,text)
for c in nb['cells']:
    if c['cell_type']=='code':
        compile(''.join(c['source']),'<24 task notebook>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        c['outputs']=[];c['execution_count']=None
payload=json.dumps(nb,indent=1)+'\n'
source.write_text(payload,encoding='utf-8')
(ROOT/'final_31b_run3_24tasks.ipynb').write_text(payload,encoding='utf-8')
(ROOT/'budget_selection.json').write_text(json.dumps({'subset_id':screening['subset_id'],
    'task_ids':screening['task_ids'],'task_count':24,'repository_counts':screening['repository_counts'],
    'agent_time_cap_minutes':96,'soft_session_deadline_hours':3,
    'input_dataset_reupload_required':False},indent=2)+'\n')
print('Default final notebook now runs 24 fixed tasks; existing dataset ZIP remains unchanged.')
