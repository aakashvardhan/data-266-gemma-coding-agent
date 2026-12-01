"""Structural checks and isolated tests of Phase-2 wrapping and checkpoints."""
import ast
import asyncio
import hashlib
import json
import sys
import tempfile
import types
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
INPUTS=ROOT/'inputs'
manifest=json.loads((INPUTS/'final_manifest.json').read_text())
for name,digest in manifest['file_hashes'].items():
    assert hashlib.sha256((INPUTS/name).read_bytes()).hexdigest()==digest,name
source=ROOT.parent/'Run-3-symbol-retrieval/sample_submission'
files={p.relative_to(source).as_posix():p.read_bytes() for p in source.rglob('*') if p.is_file()}
assert files=={p.relative_to(INPUTS/'sample_submission').as_posix():p.read_bytes()
    for p in (INPUTS/'sample_submission').rglob('*') if p.is_file()},'Final agent differs from tested Run3'
ids=manifest['task_ids']
assert len(ids)==len(set(ids))==129
assert len(manifest['previously_unseen_task_ids'])==93
assert not set(manifest['previously_unseen_task_ids'])&set(manifest['development_task_ids'])
with zipfile.ZipFile(ROOT/'final_run3_inputs.zip') as z:
    assert z.testzip() is None
    assert all(not name.startswith('/') and '..' not in Path(name).parts for name in z.namelist())
    for name,digest in manifest['file_hashes'].items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
for path in [*ROOT.glob('*.py'),*INPUTS.glob('*.py')]:ast.parse(path.read_text(encoding='utf-8'))
nb=json.loads((ROOT/'final_31b_run3.ipynb').read_text())
for c in nb['cells']:
    if c['cell_type']=='code':
        compile(''.join(c['source']),'<final notebook>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        assert c['outputs']==[] and c['execution_count'] is None
selection=json.loads((ROOT/'budget_selection.json').read_text())
tree=ast.parse(''.join(nb['cells'][4]['source']))
selected=next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
    and any(isinstance(t,ast.Name) and t.id=='EVALUATION_TASK_IDS' for t in node.targets))
assert selected==selection['task_ids'] and len(selected)==24
assert selection['repository_counts']=={'fastapi/fastapi':12,'Textualize/rich':8,'psf/requests':3,'encode/httpx':1}
assert 'SESSION_STARTED+3*60*60' in ''.join(nb['cells'][2]['source'])
assert "'public_tasks_completed':len(tasks)" in ''.join(nb['cells'][12]['source'])

sys.path.insert(0,str(INPUTS))
import final_support as support
from experiment_tools import write_json
verification=types.ModuleType('swegemma.harness.verification')
evaluate=types.ModuleType('swegemma.evaluate')
swegemma=types.ModuleType('swegemma');swegemma.__path__=[]
harness=types.ModuleType('swegemma.harness');harness.__path__=[]
swegemma.evaluate=evaluate;harness.verification=verification
sys.modules.update({'swegemma':swegemma,'swegemma.evaluate':evaluate,'swegemma.harness':harness,
    'swegemma.harness.verification':verification})

async def check_wrapping():
    with tempfile.TemporaryDirectory(prefix='final_phase2_test_') as tmp:
        root=Path(tmp);workspace=root/'workspace';workspace.mkdir()
        (workspace/'setup.py').write_text("test_requirements=['pytest-httpbin==2.0.0']")
        rich=types.SimpleNamespace(repo='Textualize/rich')
        (workspace/'pyproject.toml').write_text('[tool.poetry]\nversion="13.7.1"\n')
        assert support.environment_profile(rich,workspace)['wheel_set']=='rich_older'
        (workspace/'pyproject.toml').write_text('[tool.poetry]\nversion="14.3.3"\n')
        assert support.environment_profile(rich,workspace)['wheel_set']=='rich_current'
        assert support.environment_profile(types.SimpleNamespace(repo='psf/requests'),workspace)['wheel_set']=='requests_old'
        calls=[];preparations=[]
        def raw(sid,command,*,timeout=None):calls.append(command);return 'ok'
        manager=types.SimpleNamespace(exec=raw,sandboxes={'sandbox':{'workspace':workspace}})
        async def original(docker,config,task,snapshot_path,**kwargs):
            assert docker.exec('sandbox','cd /workspace && python3 -s -m pytest tests/test_unit.py -p no:anyio',timeout=300)=='ok'
            return 'verified'
        verification.verify_task=original;evaluate.verify_task=original
        prior=support.prepare_environment
        support.prepare_environment=lambda *args:preparations.append(args[2])
        try:
            task=types.SimpleNamespace(repo='fastapi/fastapi',instance_id='case1')
            with support.patched_verifier(root,root/'evidence') as wrapped:
                assert await wrapped(manager,None,task,None)=='verified'
                assert evaluate.verify_task is wrapped
            assert manager.exec is raw and verification.verify_task is original and evaluate.verify_task is original
            assert calls[-1].endswith('-p no:anyio')
            assert preparations[-1]['grading_variant']=='unchanged'
            with support.patched_verifier(root,root/'auto',async_auto=True) as wrapped:
                await wrapped(manager,None,task,None)
            assert calls[-1].endswith('-p no:anyio --asyncio-mode=auto')
            async def broken(docker,config,task,snapshot_path,**kwargs):
                docker.exec('sandbox','python3 -m pytest tests/test_unit.py',timeout=300)
                raise RuntimeError('expected test failure')
            verification.verify_task=broken;evaluate.verify_task=broken
            try:
                with support.patched_verifier(root,root/'failure') as wrapped:await wrapped(manager,None,task,None)
            except RuntimeError:pass
            else:raise AssertionError('Synthetic verifier exception was swallowed')
            assert manager.exec is raw and verification.verify_task is broken and evaluate.verify_task is broken
        finally:support.prepare_environment=prior

async def check_deadline():
    with tempfile.TemporaryDirectory(prefix='final_checkpoint_test_') as tmp:
        path=Path(tmp)/'run'
        tasks=[types.SimpleNamespace(instance_id='one',repo='test/repo')]
        rows=await support.evaluate_all(None,tasks,path,Path(tmp),'fixed-identity',[],session_deadline=0)
        assert rows==[]
        summary=json.loads((path/'summary.json').read_text())
        assert not summary['complete'] and summary['not_run_ids']==['one']
        # Completed failures are preserved on resume without spending another inference call.
        write_json(path/'tasks/one/metrics.json',{'instance_id':'one','repo':'test/repo','resolved':False,
            'patch_chars':0,'duration_seconds':1,'agent_error':'timeout','infrastructure_error':None,
            'test_exit_code':-1,'tool_calls':0,'local_verification_uncertain':False})
        rows=await support.evaluate_all(None,tasks,path,Path(tmp),'fixed-identity',[],session_deadline=0)
        assert len(rows)==1 and json.loads((path/'summary.json').read_text())['complete']

asyncio.run(check_wrapping());asyncio.run(check_deadline())
report={'artifact_hashes':'passed','notebook_syntax':'passed','agent_files_byte_identical_to_Run3':'passed',
    'source_129_task_inventory':'passed','local_selection_exact_frozen_24_tasks_all_four_repositories':'passed',
    'three_hour_soft_deadline_and_dynamic_24_task_packaging':'passed','phase2_only_wrapper_and_exception_restoration':'passed',
    'standard_command_preserved_async_trial_explicit':'passed','deadline_checkpoint_and_resume_retention':'passed',
    'full_GPU_run':'not run locally; requires Kaggle L4 x4','submission_runtime_validation':'performed by notebook before model startup and before final packaging'}
(ROOT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
