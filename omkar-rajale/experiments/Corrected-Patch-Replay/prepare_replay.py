"""Build the paired replay upload bundle. Run from project root."""
import ast
import csv
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

base=Path('Reference/experiments')
dest=base/'Omkar/Corrected-Patch-Replay';inputs=dest/'inputs';inputs.mkdir(exist_ok=True)
v2=base/'Omkar/Verification-Diagnostic-v2'
shutil.copytree(v2/'inputs/dependency_wheels',inputs/'dependency_wheels',dirs_exist_ok=True)
shutil.copy2(v2/'inputs/dependency_lock.json',inputs/'dependency_lock.json')
shutil.copy2(v2/'diagnostic_runner_v2.py',inputs/'diagnostic_core.py')
shutil.copy2(dest/'replay_runner.py',inputs/'replay_runner.py')
cases=[];provenance=[]

def collect(arm,cohort,files,source):
    metrics=next(n for n in files if n.endswith('task_metrics.csv'))
    rows=list(csv.DictReader(io.StringIO(files[metrics].decode('utf-8-sig'))))
    ids=[]
    for row in rows:
        tid=row['instance_id'];ids.append(tid)
        key=next(n for n in files if n.endswith(f'tasks/{tid}/agent.patch'))
        patch=files[key]
        assert len(patch.decode('utf-8'))==int(row['patch_chars']),f'Patch length mismatch: {arm} {tid}'
        rel=f'patches/{cohort}/{arm}/{tid}.patch'
        path=inputs/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(patch)
        cases.append(dict(case_id=f'{cohort}__{tid}__{arm}',cohort=cohort,instance_id=tid,arm=arm,
                          patch_file=rel,previous_resolved=row['resolved'].lower()=='true',original_patch_chars=int(row['patch_chars'])))
    provenance.append(dict(arm=arm,cohort=cohort,source=source,task_ids=ids))

ref=base/'Sushma/exp2 - 31b all tasks longer budget/exp2_results'
collect('A_exp2','screening_v1',{p.relative_to(ref).as_posix():p.read_bytes() for p in ref.rglob('*') if p.is_file()},str(ref))
for arm,cohort,path in [
    ('B_run3','screening_v1',base/'Omkar/Run-3-symbol-retrieval/results/omkar_run3_complete.zip'),
    ('A_exp2','validation_unused_v1',base/'Omkar/Validation-Exp2-vs-Run3/Results/validation_A_exp2_results.zip'),
    ('B_run3','validation_unused_v1',base/'Omkar/Validation-Exp2-vs-Run3/Results/validation_B_run3_results.zip')]:
    with zipfile.ZipFile(path) as z:files={n:z.read(n) for n in z.namelist() if not n.endswith('/')}
    collect(arm,cohort,files,str(path)+' sha256='+hashlib.sha256(path.read_bytes()).hexdigest())
for cohort,count in [('screening_v1',24),('validation_unused_v1',12)]:
    a=[c['instance_id'] for c in cases if c['cohort']==cohort and c['arm']=='A_exp2']
    b=[c['instance_id'] for c in cases if c['cohort']==cohort and c['arm']=='B_run3']
    assert a==b and len(a)==len(set(a))==count
screen={c['instance_id'] for c in cases if c['cohort']=='screening_v1'}
valid={c['instance_id'] for c in cases if c['cohort']=='validation_unused_v1'}
assert not screen&valid
ordered=[]
for c in [c for c in cases if c['arm']=='A_exp2']:
    cohort,tid=c['cohort'],c['instance_id']
    ordered.append(dict(case_id=f'{cohort}__{tid}__reference_control',cohort=cohort,instance_id=tid,arm='reference_control',previous_resolved=None))
    ordered.append(c)
    ordered.append(next(x for x in cases if x['cohort']==cohort and x['instance_id']==tid and x['arm']=='B_run3'))
manifest=dict(replay_version=1,tasks_sha256=hashlib.sha256(Path('Reference/competition/tasks.jsonl').read_bytes()).hexdigest(),
              cases=ordered,provenance=provenance,
              dependency_policy='Same sandbox-local V2 bundle for all FastAPI cases, both arms/reference controls. Other repositories unchanged; collect controls to detect remaining blockers.',
              file_hashes={p.relative_to(inputs).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs.rglob('*') if p.is_file() and p.name!='paired_replay_manifest.json'})
(inputs/'paired_replay_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
nb=json.loads((v2/'verification_diagnostic_v2.ipynb').read_text(encoding='utf-8'))
nb['cells'][0]['source']=['# Corrected-environment paired patch replay\n\n',
    'Replay saved patches from Sushma Exp2 and Omkar Run3 on the original 24 screening plus 12 validation tasks. No model generation. Includes 36 public reference-fix controls: 108 case records total, with original empty patches recorded as NO_PATCH without testing.\n\n',
    'Use Accelerator None, pinned Python 3.12, internet off. Attach competition data, official runtime wheelhouse, and paired_replay_inputs.zip as one private dataset. Remove previous diagnostic/experiment input datasets from this copy. Model inputs are unused.\n\n',
    'Dependency correction is the tested V2 bundle, sandbox-local, for FastAPI only. Other repository dependency stacks are preserved. Reference failures flag remaining environment/verification concerns. Results are patch replay measurements, not new agent runs or Kaggle scores. Original results remain unchanged.\n']
for c in nb['cells']:
    s=''.join(c['source'])
    s=s.replace('diagnostic_v2_manifest.json','paired_replay_manifest.json')
    s=s.replace('from diagnostic_runner_v2 import run_diagnostic','from replay_runner import run_replay')
    s=s.replace("print('Saved input patches:',json.loads((BUNDLE/'paired_replay_manifest.json').read_text())['task_ids'])", "print('Case records:',len(json.loads((BUNDLE/'paired_replay_manifest.json').read_text())['cases']))")
    s=s.replace("'verification_diagnostic_v2_'", "'corrected_paired_replay_'")
    s=s.replace('verification_diagnostic_v2_results.zip','corrected_paired_replay_results.zip')
    if c['cell_type']=='code' and 'rows=await ' in s:
        s='''# Leave None for a new run. For recovery, set this to the previous output
# directory attached as a notebook-output dataset; identities must match.
RESUME_FROM=None
rows=await run_replay(DATA_DIR,BUNDLE,OUT,resume_from=RESUME_FROM)
import pandas as pd
display(pd.DataFrame(rows))
print((OUT/'summary.json').read_text())
'''
    if c['cell_type']=='markdown' and s.startswith('## 3.'):
        s='## 3. Replay saved patches and reference controls\n\nRuns 24-task screening first, then 12-task validation. Each case has a fresh sandbox. Checkpoints are written after every case. Original empty patches are not regenerated.\n'
    if c['cell_type']=='markdown' and s.startswith('## 4.'):
        s='''## 4. Interpret paired results

Read summary.json separately for screening_v1 and validation_unused_v1. paired_comparison.csv lists A/B outcomes and reference controls. A passing reference shows that the public control can be verified in this setup; a failing control needs investigation before interpreting that task as an agent failure. NO_PATCH remains a saved generation failure. DIAGNOSTIC_ERROR is a replay/setup failure, not evidence of incorrect source code. Raw totals preserve all rows; do not treat them as unbiased accuracy if controls fail or operational errors occur. Combined totals include the development set.

No source/test patches are regenerated, no grading tests are edited, and no competition submission is made. Repaired verification cannot retroactively give the earlier coding agent access to dependencies it lacked while generating its patch.
'''
    if c['cell_type']=='code':
        compile(s,'<cell>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        c['execution_count']=None;c['outputs']=[]
    c['source']=s.splitlines(keepends=True);c['metadata']={}
(dest/'corrected_patch_replay.ipynb').write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
compile((dest/'replay_runner.py').read_text(),'<runner>','exec')
with zipfile.ZipFile(dest/'paired_replay_inputs.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(inputs.rglob('*')):
        if p.is_file():z.write(p,p.relative_to(inputs).as_posix())
print('Prepared',len(ordered),'records; saved patches:',len(cases),'empty:',sum(c['original_patch_chars']==0 for c in cases))
