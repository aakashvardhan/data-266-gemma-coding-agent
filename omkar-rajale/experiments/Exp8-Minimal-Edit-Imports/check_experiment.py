"""Guard the winning baseline, one instruction change and verification-only replay."""
import ast
import asyncio
import contextlib
import hashlib
import json
import sys
import tempfile
import types
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT.parent/'Final-31B-Run3/inputs'))
from exp8_comparison import compare_exp8,replay_exp8
extension=json.loads((ROOT/'inputs/exp8_extension_manifest.json').read_text())
nb=json.loads((ROOT/'exp8_minimal_edit_imports_24tasks.ipynb').read_text())
for c in nb['cells']:
    if c['cell_type']=='code':
        compile(''.join(c['source']),'<Exp8 prompt candidate>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        assert c['outputs']==[] and c['execution_count'] is None
for name,digest in extension['file_hashes'].items():assert hashlib.sha256((ROOT/'inputs'/name).read_bytes()).hexdigest()==digest
with zipfile.ZipFile(ROOT/'exp8_minimal_edit_inputs.zip') as z:
    assert z.testzip() is None
    for name,digest in extension['file_hashes'].items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
source=''.join(nb['cells'][4]['source'])
start=source.index("shutil.copytree(EXT/'baseline_agent'")
end=source.index('budgets=yaml.safe_load',start)
with tempfile.TemporaryDirectory(prefix='exp8_instruction_check_') as tmp:
    import shutil
    scope={'EXT':ROOT/'inputs','AGENT_DIR':Path(tmp)/'agent','EXTENSION':extension,'shutil':shutil,'hashlib':hashlib}
    exec(source[start:end],scope)
    assert scope['after_hashes']==extension['agent_hashes']['candidate']
    before=(ROOT/'inputs/baseline_agent/prompts/system.md').read_bytes()
    after=(scope['AGENT_DIR']/'prompts/system.md').read_bytes()
    addition=extension['instruction'].encode()+scope['newline']
    assert after.count(addition)==1 and after.replace(addition,b'',1)==before
assert "'max_time_minutes':5" in source and "'timeout_seconds':30" in source
assert "sampling['max_output_tokens']==12288" in source
assert "{'thinking_budget':4096,'include_thoughts':True}" in source
assert 'timeout_seconds=30,verification_timeout_seconds=300,max_time_minutes=5' in ''.join(nb['cells'][10]['source'])
assert 'control_evaluator' not in ''.join(c['source'][0] if c['source'] else '' for c in nb['cells'])

original=json.loads((ROOT/'inputs/original_exp8_metrics.json').read_text())
summary=json.loads((ROOT/'inputs/original_exp8_summary.json').read_text())
baseline=[{'instance_id':r['instance_id'],'resolved':r['resolved'],'duration_seconds':1} for r in original]
candidate=[{'instance_id':r['instance_id'],'resolved':r['resolved'],'patch_chars':r['patch_chars'],
    'agent_error':None,'infrastructure_error':None,'duration_seconds':2} for r in original]
assert compare_exp8(baseline,candidate,summary)['candidate_nonempty_resolved']==14
gain=next(r for r in candidate if not r['resolved']);gain.update(resolved=True,patch_chars=0)
comp=compare_exp8(baseline,candidate,summary)
assert comp['candidate_resolved']==15 and comp['candidate_nonempty_resolved']==14
assert gain['instance_id'] in comp['candidate_empty_patch_pass_ids'] and not comp['nonempty_gained_ids']

fake_final=types.ModuleType('final_support')
calls=[]
@contextlib.contextmanager
def patched(*args,**kwargs):
    async def verify(manager,config,task,snapshot,**kw):
        calls.append(task.instance_id)
        assert config.models is None and config.timeout_seconds==30
        assert kw['agent_patch']
        return types.SimpleNamespace(resolved=True,test_exit_code=0,test_output='1 passed')
    yield verify
fake_final.patched_verifier=patched
fake_config=types.ModuleType('swegemma.config');fake_config.EvalConfig=lambda **kw:types.SimpleNamespace(**kw)
fake_sandbox=types.ModuleType('swegemma.sandbox')
class Manager:
    def __init__(self,**kwargs):self.sandboxes={}
fake_sandbox.SubprocessManager=Manager
fake_dedup=types.ModuleType('swegemma.deduplication');fake_dedup.resolve_task_snapshot_paths=lambda *args:(Path('snapshot'),None,None)
fake_swe=types.ModuleType('swegemma');fake_swe.__path__=[]
sys.modules.update({'final_support':fake_final,'swegemma':fake_swe,'swegemma.config':fake_config,
    'swegemma.sandbox':fake_sandbox,'swegemma.deduplication':fake_dedup})
async def check_replay():
    tasks=[types.SimpleNamespace(instance_id=r['instance_id'],repo=r['repo']) for r in original]
    with tempfile.TemporaryDirectory(prefix='exp8_no_model_replay_') as tmp:
        root=Path(tmp)
        rows=await replay_exp8(root,root,ROOT/'inputs',root/'out',tasks)
        assert len(rows)==24 and len(calls)==23
        assert sum(r['status']=='NO_PATCH' for r in rows)==1
        calls.clear()
        await replay_exp8(root,root,ROOT/'inputs',root/'out',tasks)
        assert not calls,'Completed CPU baseline records should be retained on resume'
asyncio.run(check_replay())
report={'notebook_syntax':'passed','extension_hashes_and_zip':'passed','actual_0_15_agent_archive_baseline':'passed',
    'only_agent_change':'One minimal-edit/import-preservation bullet in prompts/system.md',
    'unchanged_settings':'5 minutes, command 30s, thinking 4096, output 12288, include_thoughts=true, root plus analyzer',
    'synthetic_test_of_replay_no_model_and_resume':'passed; exercises 23 nonempty saved patches and one explicit NO_PATCH; not actual repository grading',
    'empty_pass_not_counted_as_nonempty_gain':'passed','gpu_evaluations_planned':24,
    'real_Kaggle_run':'pending'}
(ROOT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
