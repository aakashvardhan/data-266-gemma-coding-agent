"""Local checks: frozen freshness, parity, paired reporting, checkpoint isolation."""
import ast
import asyncio
import contextlib
import hashlib
import json
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'Final-31B-Run3'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(BASE/'inputs'))
import paired_support as support
holdout=json.loads((ROOT/'holdout8_manifest.json').read_text())
protocol=json.loads((ROOT/'protocol.json').read_text())
ids=holdout['task_ids']
assert len(ids)==len(set(ids))==8 and not set(ids)&set(holdout['excluded_previously_evaluated_ids'])
assert holdout['repository_counts']=={'fastapi/fastapi':4,'Textualize/rich':3,'psf/requests':1}
jobs=support.make_schedule(ids)
assert len(jobs)==16 and len({(j['arm'],j['instance_id']) for j in jobs})==16
assert sum(jobs[2*i]['arm']=='A_run3' for i in range(8))==4
assert all({jobs[2*i]['arm'],jobs[2*i+1]['arm']}=={'A_run3','B_no_thoughts'} for i in range(8))
assert [jobs[2*i]['instance_id'] for i in range(8)]==ids
assert protocol['runner_sha256']==hashlib.sha256((ROOT/'paired_support.py').read_text().encode()).hexdigest()
nb=json.loads((ROOT/'paired_holdout8_thought_history.ipynb').read_text())
for c in nb['cells']:
    if c['cell_type']=='code':
        compile(''.join(c['source']),'<paired notebook>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        assert c['outputs']==[] and c['execution_count'] is None
setup_tree=ast.parse(''.join(nb['cells'][4]['source']))
def constant(name):
    return next(ast.literal_eval(n.value) for n in setup_tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
assert constant('HOLDOUT')==holdout and constant('PROTOCOL')==protocol
codes='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
assert codes.count('server_instance.start()')==1
assert 'max_time_minutes=4,max_tool_calls=100,max_turns=150' in codes
assert "{'thinking_budget':4096,'include_thoughts':arm=='A_run3'}" in codes

# Execute the actual two-arm copy/mutation logic in a task-owned temporary directory.
source=''.join(nb['cells'][4]['source'])
start=source.index('ARM_DIRS=');end=source.index('from adk_submission import validate_directory',start)
import shutil
with tempfile.TemporaryDirectory(prefix='paired_arm_parity_') as tmp:
    scope={'OUTPUT_DIR':Path(tmp),'BUNDLE':BASE/'inputs','shutil':shutil}
    exec(source[start:end],scope)
    for arm,path in scope['ARM_DIRS'].items():
        actual={p.relative_to(path).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in path.rglob('*') if p.is_file()}
        assert actual==protocol['agent_file_hashes'][arm]

fake=types.ModuleType('final_support')
@contextlib.contextmanager
def no_op_verifier(*args,**kwargs):yield None
fake.patched_verifier=no_op_verifier
sys.modules['final_support']=fake

class FakeResult:
    def __init__(self,resolved):
        self.resolved=resolved;self.agent_patch='diff content';self.test_output='test evidence'
        self.test_exit_code=0 if resolved else 1;self.error=None;self.tool_calls=2
    def model_dump(self,mode):return {'resolved':self.resolved,'agent_patch':self.agent_patch}

class FakeEvaluator:
    def __init__(self,arm,calls):self.arm=arm;self.calls=calls;self.docker=types.SimpleNamespace(sandboxes={})
    async def evaluate_task(self,task,task_index,total_tasks):
        self.calls.append((self.arm,task.instance_id))
        i=ids.index(task.instance_id)
        return FakeResult(i%3==0 or self.arm=='B_no_thoughts' and i==2)

async def run_checks():
    tasks=[types.SimpleNamespace(instance_id=tid,repo='test/repo') for tid in ids]
    health=[{'instance_id':tid,'resolved':True} for tid in ids]
    with tempfile.TemporaryDirectory(prefix='paired_checkpoints_') as tmp:
        root=Path(tmp);out=root/'run';calls=[]
        evaluators={arm:FakeEvaluator(arm,calls) for arm in ['A_run3','B_no_thoughts']}
        summary=await support.run_paired(evaluators,tasks,root,out,'fixed',health,session_deadline=time.monotonic()+7200)
        assert len(calls)==16 and calls==[(j['arm'],j['instance_id']) for j in jobs]
        assert summary['complete'] and summary['complete_pairs']==8 and summary['reference_supported_pairs']==8
        assert summary['A_run3']['resolved']==3 and summary['B_no_thoughts']['resolved']==4
        assert summary['candidate_gained_ids']==[ids[2]] and not summary['candidate_lost_ids']
        calls.clear()
        resumed=await support.run_paired(evaluators,tasks,root,out,'fixed',health,session_deadline=time.monotonic()+7200)
        assert not calls and resumed['complete']
        # Interrupted pair: preserve the other 15 results and regenerate only the missing job.
        missing=out/'arms/B_no_thoughts/tasks'/ids[0]/'metrics.json'
        missing.unlink();calls.clear()
        partial=support.export_pair_reports(out,ids,health)
        assert partial['complete_pairs']==7 and not partial['complete']
        assert ids[0] not in partial['candidate_lost_ids']
        await support.run_paired(evaluators,tasks,root,out,'fixed',health,session_deadline=time.monotonic()+7200)
        assert calls==[('B_no_thoughts',ids[0])]
        # Failed reference controls are reported separately, never treated as a gain.
        rows=json.loads((out/'task_metrics.json').read_text())
        failed=[dict(r,resolved=False) if r['instance_id']==ids[2] else r for r in health]
        checked=support.compare_pairs(ids,rows,failed)
        assert checked['reference_supported_pairs']==7 and not checked['candidate_gained_ids']
    with tempfile.TemporaryDirectory(prefix='paired_deadline_') as tmp:
        root=Path(tmp);calls=[]
        evaluators={arm:FakeEvaluator(arm,calls) for arm in ['A_run3','B_no_thoughts']}
        summary=await support.run_paired(evaluators,tasks,root,root/'run','fixed',health,session_deadline=0)
        assert not calls and summary['completed_agent_evaluations']==0 and not summary['complete']

asyncio.run(run_checks())
report={'notebook_syntax_and_clean_outputs':'passed','frozen_8_ids_disjoint_from_recorded_36':'passed',
    'repo_counts':'4 FastAPI / 3 Rich / 1 Requests; no unused public HTTPX remains',
    'actual_arm_mutation_matches_both_previously_verified_archives':'passed',
    'balanced_AB_BA_order_16_jobs_only_one_server_start':'passed',
    'separate_arm_checkpoints_and_exact_resume_retention':'passed',
    'partial_pairs_not_misreported_as_losses':'passed','failed_reference_not_misreported_as_gain':'passed',
    'deadline_preserves_incomplete_summary':'passed','actual_Kaggle_GPU_run':'pending',
    'new_dataset_upload_required':False}
(ROOT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
