"""Verify the single instruction change and parity with the confirmed baseline."""
import ast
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
nb=json.loads((ROOT/'run3_minimal_edit_imports_24tasks.ipynb').read_text())
base_nb=json.loads((BASE/'final_31b_run3_24tasks.ipynb').read_text())
manifest=json.loads((ROOT/'experiment_manifest.json').read_text())
for c in nb['cells']:
    if c['cell_type']=='code':
        compile(''.join(c['source']),'<minimal edit notebook>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        assert c['outputs']==[] and c['execution_count'] is None
assert all(nb['cells'][i]['source']==base_nb['cells'][i]['source'] for i in [2,6,8]),'Bootstrap/health/server changed'
source=''.join(nb['cells'][4]['source'])
tree=ast.parse(source)
def literal(name):
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
assert literal('EVALUATION_TASK_IDS')==manifest['task_ids'] and len(manifest['task_ids'])==24
assert literal('BASELINE_RUNTIME')==manifest['baseline_runtime']
assert literal('BASELINE_AGENT_HASHES')==manifest['baseline_agent_file_hashes']
assert "{'thinking_budget':4096,'include_thoughts':True}" in source
assert 'include_thoughts: false' not in source
# Run the actual pre-inference mutation, not a separately reimplemented edit.
start=source.index('# Verify every source file');end=source.index('budgets=yaml.safe_load',start)
with zipfile.ZipFile(BASE/'results/submission.zip') as archive:
    base_files={n:archive.read(n) for n in archive.namelist()}
with tempfile.TemporaryDirectory(prefix='minimal_edit_instruction_check_') as tmp:
    root=Path(tmp)
    for name,content in base_files.items():
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(content)
    scope={'AGENT_DIR':root,'MANIFEST':{},'hashlib':hashlib}
    exec(source[start:end],scope)
    assert scope['changed_files']==['prompts/system.md']
    assert (root/'prompts/system.md').read_bytes()==(ROOT/'sample_submission/prompts/system.md').read_bytes()
    addition=scope['MINIMAL_EDIT_INSTRUCTION']+scope['newline']
    assert scope['after_prompt_bytes'].count(addition)==1
    assert scope['after_prompt_bytes'].replace(addition,b'',1)==base_files['prompts/system.md']
    candidate_files={p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob('*') if p.is_file()}
    assert set(candidate_files)==set(base_files)
    assert all(candidate_files[n]==data for n,data in base_files.items() if n!='prompts/system.md')
    # Verify the actual final-ZIP one-change checks execute against the candidate.
    candidate_zip=root/'candidate.zip'
    with zipfile.ZipFile(candidate_zip,'w') as archive:
        for name,content in candidate_files.items():archive.writestr(name,content)
    packaging=''.join(nb['cells'][12]['source'])
    check=packaging[packaging.index('with zipfile.ZipFile(zip_path)'):]
    exec(check,{**scope,'zipfile':zipfile,'zip_path':candidate_zip})

original_eval=''.join(base_nb['cells'][10]['source'])
candidate_eval=''.join(nb['cells'][10]['source'])
assert original_eval[:original_eval.index("summary=json.loads")]==candidate_eval[:candidate_eval.index("summary=json.loads")]
baseline=json.loads((ROOT/'baseline_metrics.json').read_text())
paired=compare_runs(baseline,baseline)
assert paired['baseline']['resolved']==10 and paired['baseline']['context_window_errors']==3
assert paired['baseline']['agent_timeouts']==11 and paired['baseline']['empty_patches']==6
assert paired['gained_task_ids']==paired['lost_task_ids']==[]
report={'clean_notebook_syntax':'passed','only_agent_change':'One added minimal-edit/preserve-imports bullet in prompts/system.md',
    'actual_notebook_mutation_and_final_archive_checks':'passed',
    'all_other_five_files_including_sampling_byte_identical_to_0_13_Run3':'passed',
    'include_thoughts':True,'thinking_budget':4096,'max_output_tokens':16384,
    'same_24_task_ids_order_runtime_health_server_and_evaluator':'passed',
    'saved_10_of_24_baseline_comparison':'passed','new_dataset_upload_required':False,
    'new_GPU_run':'not run locally; requires Kaggle L4 x4'}
(ROOT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
