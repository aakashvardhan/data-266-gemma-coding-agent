"""Offline artifact checks; never starts a model or repository evaluation."""
import ast
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

root=Path(__file__).resolve().parent
nb=json.loads((root/'exp8_existing_tests_first_24tasks.ipynb').read_text())
with zipfile.ZipFile(root/'exp8_existing_tests_first_inputs.zip') as z:
    assert z.testzip() is None
    m=json.loads(z.read('exp8_tests_first_manifest.json'))
    assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in m['file_hashes'].items())
    baseline=json.loads(z.read('cached_baseline/metrics.json'))
assert len(baseline)==24 and sum(r['resolved'] for r in baseline)==15
for c in nb['cells']:
    if c['cell_type']=='code':
        compile(''.join(c['source']),'<notebook>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        assert not c['outputs'] and c['execution_count'] is None
s=''.join(nb['cells'][4]['source'])
with tempfile.TemporaryDirectory() as tmp:
    target=Path(tmp)/'agent'
    shutil.copytree(root/'inputs/baseline_agent',target)
    a=s.index('before_hashes=');b=s.index('budgets=',a)
    exec(s[a:b],{'AGENT_DIR':target,'EXT':root/'inputs','EXTENSION':m,'hashlib':hashlib,'shutil':shutil})
assert 'await replay_exp8' not in '\n'.join(''.join(c['source']) for c in nb['cells'])
module=ast.parse(''.join(nb['cells'][6]['source']))
function=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='compare_exp8')
env={}
exec(compile(ast.Module(body=[function],type_ignores=[]),'<comparison>','exec'),env)
original={'resolved_tasks':14,'agent_timeout_tasks':10,'empty_patch_tasks':1}
same=env['compare_exp8'](baseline,baseline,original)
assert same['candidate_resolved']==15 and not same['gained_ids'] and not same['lost_ids']
candidate=[dict(r) for r in baseline]
failed=next(r for r in candidate if not r['resolved'])
failed.update(resolved=True,patch_chars=0)
out=env['compare_exp8'](baseline,candidate,original)
assert failed['instance_id'] in out['candidate_empty_patch_pass_ids']
assert failed['instance_id'] not in out['nonempty_gained_ids']
print('PASS: dataset hashes, 24 cached baseline rows, notebook syntax, actual agent-copy/hash assertions, comparison and empty-pass accounting. No model run.')
