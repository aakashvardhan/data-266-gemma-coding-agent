"""Verify the actual one-flag mutation, task/runtime parity, and comparison logic."""
import ast
import copy
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'Final-31B-Run3'
sys.path.insert(0,str(ROOT))
from comparison import compare_runs
nb=json.loads((ROOT/'run3_no_thought_history_24tasks.ipynb').read_text())
old=json.loads((BASE/'final_31b_run3_24tasks.ipynb').read_text())
manifest=json.loads((ROOT/'experiment_manifest.json').read_text())
for c in nb['cells']:
    if c['cell_type']=='code':
        compile(''.join(c['source']),'<experiment>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        assert c['outputs']==[] and c['execution_count'] is None
# Bootstrap, health preflight, server config and three-hour session budget are identical.
assert all(nb['cells'][i]['source']==old['cells'][i]['source'] for i in [2,6,8])
source=''.join(nb['cells'][4]['source'])
tree=ast.parse(source)
def literal(name):
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
assert literal('EVALUATION_TASK_IDS')==manifest['task_ids'] and len(manifest['task_ids'])==24
assert literal('BASELINE_RUNTIME')==manifest['baseline_runtime']
assert literal('BASELINE_AGENT_HASHES')==manifest['baseline_agent_file_hashes']
assert "{'thinking_budget':4096,'include_thoughts':False}" in source
# Execute the actual notebook mutation block against a temporary baseline copy.
start=source.index('# Verify the input is exactly')
end=source.index('budgets=yaml.safe_load',start)
with tempfile.TemporaryDirectory(prefix='run3_one_flag_check_') as temporary:
    root=Path(temporary)
    with zipfile.ZipFile(BASE/'results/submission.zip') as z:
        for name in z.namelist():
            p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(name))
    scope={'AGENT_DIR':root,'MANIFEST':{},'hashlib':hashlib}
    exec(source[start:end],scope)
    assert scope['changed_files']==['configs/sampling.yaml']
    assert {p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob('*') if p.is_file()}=={
        p.relative_to(ROOT/'sample_submission').as_posix():p.read_bytes() for p in (ROOT/'sample_submission').rglob('*') if p.is_file()}

baseline=json.loads((ROOT/'baseline_metrics.json').read_text())
same=compare_runs(baseline,baseline)
assert same['baseline']['resolved']==10 and same['baseline']['context_window_errors']==3
assert same['baseline']['agent_timeouts']==11 and same['baseline']['empty_patches']==6
assert same['gained_task_ids']==same['lost_task_ids']==[]
candidate=copy.deepcopy(baseline)
gain=next(r for r in candidate if not r['resolved']);loss=next(r for r in candidate if r['resolved'])
gain['resolved']=True;loss['resolved']=False
comparison=compare_runs(baseline,candidate)
assert comparison['gained_task_ids']==[gain['instance_id']]
assert comparison['lost_task_ids']==[loss['instance_id']]
assert comparison['net_resolved_gain_on_completed_pairs']==0
assert not compare_runs(baseline,candidate[:3])['complete_paired_comparison']
assert "max_time_minutes=4,max_tool_calls=100,max_turns=150" in ''.join(nb['cells'][10]['source'])
for parameter in ['compaction_interval=15','overlap_size=2','token_threshold=14336','event_retention_size=5']:
    assert parameter in ''.join(nb['cells'][10]['source'])
report={'notebook_syntax_and_clean_outputs':'passed',
    'actual_notebook_mutation_matches_review_files':'passed',
    'only_agent_diff':'configs/sampling.yaml: include_thoughts true -> false',
    'thinking_budget':4096,'max_output_tokens':16384,'same_24_task_ids_and_order':'passed',
    'baseline_bootstrap_health_server_and_session_deadline_unchanged':'passed',
    'tool_time_turn_and_compaction_settings_unchanged':'passed',
    'baseline_comparison_counts_gains_losses_and_partial_runs':'passed',
    'new_GPU_inference':'not run locally; user will run on Kaggle',
    'input_dataset_reupload_required':False}
(ROOT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
