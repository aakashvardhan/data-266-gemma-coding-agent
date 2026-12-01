"""Build a one-change experiment using the existing final Run-3 input dataset."""
import ast
import difflib
import hashlib
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'Final-31B-Run3'
source=BASE/'final_31b_run3_24tasks.ipynb'
baseline_archive=BASE/'results/final_run3_results.zip'
baseline_submission=BASE/'results/submission.zip'
with zipfile.ZipFile(baseline_archive) as z:
    baseline_rows=json.loads(z.read('run/task_metrics.json'))
    baseline_runtime=json.loads(z.read('run/runtime.json'))
    assert json.loads(z.read('run/summary.json'))['completed_tasks']==24
with zipfile.ZipFile(baseline_submission) as z:
    baseline_files={name:z.read(name) for name in z.namelist()}
assert set(baseline_files)=={'agent.yaml','eval_config.yaml','configs/sampling.yaml',
    'prompts/system.md','prompts/analyzer.md','sub_agents/code_analyzer.yaml'}
baseline_hashes={n:hashlib.sha256(data).hexdigest() for n,data in baseline_files.items()}
sampling=baseline_files['configs/sampling.yaml'].decode()
assert sampling.count('include_thoughts: true')==1
changed_sampling=sampling.replace('include_thoughts: true','include_thoughts: false')
for name,data in baseline_files.items():
    p=ROOT/'sample_submission'/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes(changed_sampling.encode() if name=='configs/sampling.yaml' else data)
(ROOT/'agent_change.diff').write_text(''.join(difflib.unified_diff(sampling.splitlines(True),changed_sampling.splitlines(True),
    fromfile='Run3/configs/sampling.yaml',tofile='Candidate/configs/sampling.yaml')),encoding='utf-8')
(ROOT/'baseline_metrics.json').write_text(json.dumps(baseline_rows,indent=2)+'\n')
provenance={'baseline_submission_sha256':hashlib.sha256(baseline_submission.read_bytes()).hexdigest(),
    'baseline_results_sha256':hashlib.sha256(baseline_archive.read_bytes()).hexdigest(),
    'baseline_kaggle_score':0.13,'baseline_runtime':baseline_runtime,'baseline_agent_file_hashes':baseline_hashes,
    'only_agent_change':{'configs/sampling.yaml.thinking_config.include_thoughts':{'before':True,'after':False}},
    'thinking_budget':4096,'task_ids':[r['instance_id'] for r in baseline_rows]}
(ROOT/'experiment_manifest.json').write_text(json.dumps(provenance,indent=2)+'\n')
nb=json.loads(source.read_text())
def get(i):return ''.join(nb['cells'][i]['source'])
def put(i,text):nb['cells'][i]['source']=text.splitlines(keepends=True)
put(0,'''# Experiment: Run-3 with include_thoughts=false, 24 fixed tasks

The ONLY agent change from the latest Run-3 submission is shared sampling include_thoughts: true -> false, affecting both root and analyzer. Thinking budget stays 4096, output stays 16384, and all prompts, tools, model, adapters, budgets, compaction settings, and evaluator helpers are unchanged. This is NOT the older Run-4 template based on Sushma's prompt.

Reuse the existing PRIVATE Omkar Final 31B Run3 Inputs dataset, competition data, official runtime wheelhouse, and Google Gemma 4 31B Other/version 2 model. No dataset upload is needed. The notebook validates baseline files, copies them to /kaggle/working, and changes only the one flag in the writable copy. Read-only Kaggle inputs and prior experiment outputs remain untouched.

Run the SAME screening_v1 IDs/order: 12 FastAPI, 8 Rich, 3 Requests, 1 HTTPX. Only 24 tasks are generated, not all 129. Estimate 1.5–2.5 hours including startup/verification; three-hour soft deadline and task checkpoints remain. Use pinned Python 3.12, L4 x4, internet off.

The latest Run-3 baseline resolved 10/24 locally, with 3 context-window errors, 11 timeouts, and 6 empty patches; its Kaggle score is 0.13. This notebook embeds its saved metrics for comparison without rerunning that baseline. The hypothesis is reduced history growth; improved correctness or runtime is not guaranteed.

Keep this new experiment separate. Do not automatically spend the daily competition submission: first review paired gains/losses and technical failure counts, then validate a promising candidate on a small fresh set.
''')
put(3,'## 2. Validate the baseline, change one flag, and select the same 24 tasks\n\nReuse the final Run-3 input dataset. RESUME_FROM=None for the first run. A prior include_thoughts=true run cannot resume this new experiment.\n')
text=get(4)
needle="MANIFEST=check_inputs(BUNDLE,DATA_DIR)\n"
text=text.replace(needle,needle+"MANIFEST=dict(MANIFEST,candidate='Run3 exclude thought history; thinking 4096',\n"
    "    experiment_id='run3_include_thoughts_false',\n"
    "    only_agent_change={'thinking_config.include_thoughts':{'before':True,'after':False}},\n"
    "    baseline_submission_sha256="+repr(provenance['baseline_submission_sha256'])+")\n")
text=text.replace("('final_run3_'+", "('run3_no_thought_history_'+")
needle="shutil.copytree(BUNDLE/'sample_submission',AGENT_DIR)\n"
change_code='''# Verify the input is exactly the latest evaluated Run-3 agent before editing.
BASELINE_AGENT_HASHES='''+repr(baseline_hashes)+'''
before_files={p.relative_to(AGENT_DIR).as_posix():p.read_bytes() for p in AGENT_DIR.rglob('*') if p.is_file()}
assert {n:hashlib.sha256(data).hexdigest() for n,data in before_files.items()}==BASELINE_AGENT_HASHES, 'Input agent is not the latest Run-3 baseline'
sampling_path=AGENT_DIR/'configs/sampling.yaml'
before_sampling_bytes=sampling_path.read_bytes()
assert before_sampling_bytes.count(b'include_thoughts: true')==1, 'Expected the unchanged true baseline in read-only input'
after_sampling_bytes=before_sampling_bytes.replace(b'include_thoughts: true',b'include_thoughts: false')
after_sampling=after_sampling_bytes.decode('utf-8')
sampling_path.write_bytes(after_sampling_bytes)
changed_files=[name for name,data in before_files.items() if (AGENT_DIR/name).read_bytes()!=data]
assert changed_files==['configs/sampling.yaml'], changed_files
assert sampling_path.read_bytes()==after_sampling_bytes
MANIFEST['evaluated_submission_files']={p.relative_to(AGENT_DIR).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in AGENT_DIR.rglob('*') if p.is_file()}
'''
assert needle in text;text=text.replace(needle,needle+change_code)
text=text.replace("{'thinking_budget':4096,'include_thoughts':True}","{'thinking_budget':4096,'include_thoughts':False}")
needle="IDENTITY=fingerprint(AGENT_DIR,DATA_DIR/'tasks.jsonl',{'manifest':MANIFEST,'runtime':runtime})"
text=text.replace(needle,"BASELINE_RUNTIME="+repr(baseline_runtime)+"\nassert runtime==BASELINE_RUNTIME, 'Pinned runtime differs from the baseline; inspect before GPU inference to preserve comparison'\n"+needle)
needle="write_json(RUN_DIR/'run_config.json',{'candidate':MANIFEST['candidate'],'budgets':budgets,'sampling':sampling})"
text=text.replace(needle,needle+"\nwrite_json(RUN_DIR/'agent_change.json',{'changed_files':changed_files,'before':True,'after':False,'thinking_budget':4096,'baseline_submission_sha256':MANIFEST['baseline_submission_sha256']})")
text += "\nprint('ONLY AGENT CHANGE: include_thoughts=False; thinking_budget=4096; max_output_tokens=16384')\n"
put(4,text)
text=get(10).replace("print('Same task cohort as earlier screening; verification environment differs, so compare carefully.')",
    "print('Same task cohort AND evaluator as the latest 10/24 Run-3 baseline.')")
text+='\n'+(ROOT/'comparison.py').read_text(encoding='utf-8')+'\nBASELINE_ROWS='+repr(baseline_rows)+'''
comparison=compare_runs(BASELINE_ROWS,rows)
write_json(RUN_DIR/'baseline_comparison.json',comparison)
display(pd.DataFrame([{'run':'Run3 baseline',**comparison['baseline']},{'run':'Exclude thought history',**comparison['candidate']}]))
print('Gained tasks:',comparison['gained_task_ids'])
print('Lost tasks:',comparison['lost_task_ids'])
print(comparison['next_step'])
'''
put(10,text)
put(11,'''## 6. Package the NEW agent for review after 24 tasks

This archive must differ from the submitted Run-3 agent only in include_thoughts=false. Packaging does not imply that it improved or should be submitted. Review baseline_comparison.json first; a tie, regression, or unresolved infrastructure failure does not justify consuming the daily slot. Keep thinking budget 4096 and all other settings unchanged.
''')
text=get(12)
needle="print('Submit this agent ZIP manually on the competition File Upload tab. Local repair files are excluded.')"
text=text.replace(needle,"print('New candidate packaged for review. Do not submit automatically; inspect baseline_comparison.json first.')")
text += '''
with zipfile.ZipFile(zip_path) as candidate_archive:
    new_files={name:candidate_archive.read(name) for name in candidate_archive.namelist()}
assert set(new_files)==set(BASELINE_AGENT_HASHES)
assert [n for n,data in new_files.items() if hashlib.sha256(data).hexdigest()!=BASELINE_AGENT_HASHES[n]]==['configs/sampling.yaml']
assert new_files['configs/sampling.yaml'].decode()==after_sampling
print('Verified new ZIP: one changed sampling flag; all five other files match Run-3.')
'''
# zipfile is already used in package_submission, but import explicitly in this cell's namespace.
put(12,'import zipfile\n'+text)
put(13,'''## 7. Download candidate and evidence, then stop the GPU

Download the executed notebook too. Preserve submission.zip, run3_no_thought_history_results.zip, and the baseline comparison under this new experiment's results/. Stop the GPU session after saving. Do not Save & Run All merely to download. Packaging and downloading do not submit to Kaggle.
''')
text=get(14).replace('final_run3_results.zip','run3_no_thought_history_results.zip')
text=text.replace('Download submission.zip for Kaggle','Download new candidate submission.zip for review')
text=text.replace('Download all final-run results/checkpoints','Download experiment results and baseline comparison')
put(14,text)
for c in nb['cells']:
    c['metadata']={}
    if c['cell_type']=='code':
        compile(''.join(c['source']),'<no thought history notebook>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        c['outputs']=[];c['execution_count']=None
(ROOT/'run3_no_thought_history_24tasks.ipynb').write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
(ROOT/'results').mkdir(exist_ok=True)
print('Prepared one-change Run-3 experiment; 24 tasks; existing input dataset reused.')
