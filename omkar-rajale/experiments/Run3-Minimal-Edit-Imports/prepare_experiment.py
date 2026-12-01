"""Build a single-instruction change from the confirmed 0.13 Run-3 agent."""
import ast
import difflib
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'Final-31B-Run3'
BASE_ARCHIVE=BASE/'results/final_run3_results.zip'
BASE_SUBMISSION=BASE/'results/submission.zip'
with zipfile.ZipFile(BASE_ARCHIVE) as archive:
    baseline_rows=json.loads(archive.read('run/task_metrics.json'))
    baseline_runtime=json.loads(archive.read('run/runtime.json'))
with zipfile.ZipFile(BASE_SUBMISSION) as archive:
    baseline_files={name:archive.read(name) for name in archive.namelist()}
assert len(baseline_rows)==24 and sum(r['resolved'] for r in baseline_rows)==10
assert len(baseline_files)==6
assert b'include_thoughts: true' in baseline_files['configs/sampling.yaml']
ANCHOR=b'- Apply the minimal necessary fix or feature directly to the source files using `edit_file` or `write_file`.'
INSTRUCTION=(b'- Make surgical edits to the relevant source region and preserve unrelated code and imports. '
    b'Do not remove an import just because the edited function does not use it; check its uses throughout the file before changing or deleting it. '
    b'Change imports only when required for the fix. Prefer `edit_file` over rewriting an entire existing file when a small edit suffices.')
prompt=baseline_files['prompts/system.md']
newline=b'\r\n' if b'\r\n' in prompt else b'\n'
assert prompt.count(ANCHOR+newline)==1 and INSTRUCTION not in prompt
changed_prompt=prompt.replace(ANCHOR+newline,ANCHOR+newline+INSTRUCTION+newline,1)
for name,data in baseline_files.items():
    path=ROOT/'sample_submission'/name;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(changed_prompt if name=='prompts/system.md' else data)
(ROOT/'instruction.txt').write_bytes(INSTRUCTION+newline)
(ROOT/'agent_change.diff').write_bytes(''.join(difflib.unified_diff(prompt.decode().splitlines(True),
    changed_prompt.decode().splitlines(True),fromfile='Run3/prompts/system.md',tofile='MinimalEdit/prompts/system.md')).encode())
hashes={n:hashlib.sha256(data).hexdigest() for n,data in baseline_files.items()}
manifest={'experiment_id':'run3_minimal_edit_imports','baseline_kaggle_score':0.13,
    'baseline_submission_sha256':hashlib.sha256(BASE_SUBMISSION.read_bytes()).hexdigest(),
    'baseline_results_sha256':hashlib.sha256(BASE_ARCHIVE.read_bytes()).hexdigest(),
    'baseline_agent_file_hashes':hashes,'baseline_runtime':baseline_runtime,
    'only_agent_change':'One minimal-edit/preserve-imports bullet inserted in prompts/system.md, section 2.',
    'instruction':INSTRUCTION.decode(),'include_thoughts':True,'thinking_budget':4096,
    'task_ids':[r['instance_id'] for r in baseline_rows]}
(ROOT/'experiment_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
(ROOT/'baseline_metrics.json').write_text(json.dumps(baseline_rows,indent=2)+'\n')
shutil.copy2(ROOT.parent/'Run3-Exclude-Thought-History/comparison.py',ROOT/'comparison.py')
nb=json.loads((BASE/'final_31b_run3_24tasks.ipynb').read_text())
def get(i):return ''.join(nb['cells'][i]['source'])
def put(i,text):nb['cells'][i]['source']=text.splitlines(keepends=True)
put(0,'''# Run-3 minimal-edit/import-preservation experiment: 24 tasks

Start from the confirmed 0.13 Run-3 agent, NOT the 0.06 exclude-thought-history candidate. The only agent change is one focused bullet in the main system prompt: edit surgically and preserve imports needed elsewhere in the file. The rest of the prompt and the analyzer prompt are unchanged.

include_thoughts stays TRUE; thinking_budget=4096; max_output_tokens=16384. The 31B model, no-adapter choice, tools, sampling, four-minute budget, 100 tools, 150 turns, command/verification limits, cache/compaction, runtime and local evaluator stay unchanged. This tests a code-editing hypothesis, not a guaranteed improvement.

Use the SAME frozen screening_v1 IDs/order: 12 FastAPI, 8 Rich, 3 Requests, 1 HTTPX. Only this new candidate runs on 24 tasks; the saved 10/24 Run-3 baseline is embedded for comparison without regenerating it.

Reuse the private Omkar Final 31B Run3 Inputs dataset, competition data, official wheelhouse and Google 31B Other/v2 model. No new dataset upload. The notebook validates the source agent, copies it to /kaggle/working, and inserts the instruction only into that writable copy. Pinned Python 3.12, L4 x4, internet off.

Estimate 1.5–2.5 hours including setup and verification; capped agent time is 96 minutes. The unchanged three-hour soft deadline/checkpoints support recovery. Do not automatically spend the daily submission based on screening results; the previous thought-history experiment's local gains did not transfer to Kaggle.
''')
put(3,'## 2. Verify the 0.13 baseline and insert only the minimal-edit instruction\n\nReuse the original final Run-3 input dataset. Leave RESUME_FROM=None for a new run. Thought-history or other earlier experiments cannot resume this different candidate.\n')
text=get(4)
needle="MANIFEST=check_inputs(BUNDLE,DATA_DIR)\n"
text=text.replace(needle,needle+"MANIFEST=dict(MANIFEST,candidate='Run3 minimal-edit preserve-imports instruction; thoughts true',\n"
    "    experiment_id='run3_minimal_edit_imports',\n"
    "    only_agent_change='Add one minimal-edit/preserve-required-imports bullet in prompts/system.md',\n"
    "    baseline_submission_sha256="+repr(manifest['baseline_submission_sha256'])+")\n")
text=text.replace("('final_run3_'+","('run3_minimal_edit_imports_'+")
needle="shutil.copytree(BUNDLE/'sample_submission',AGENT_DIR)\n"
mutation='''# Verify every source file against the confirmed 0.13 Run-3 archive before editing.
BASELINE_AGENT_HASHES='''+repr(hashes)+'''
before_files={p.relative_to(AGENT_DIR).as_posix():p.read_bytes() for p in AGENT_DIR.rglob('*') if p.is_file()}
assert {n:hashlib.sha256(data).hexdigest() for n,data in before_files.items()}==BASELINE_AGENT_HASHES, 'Attach the original true/0.13 final Run-3 inputs, not a modified candidate dataset'
PROMPT_ANCHOR='''+repr(ANCHOR)+'''
MINIMAL_EDIT_INSTRUCTION='''+repr(INSTRUCTION)+'''
prompt_path=AGENT_DIR/'prompts/system.md'
before_prompt_bytes=prompt_path.read_bytes()
newline=b'\\r\\n' if b'\\r\\n' in before_prompt_bytes else b'\\n'
assert before_prompt_bytes.count(PROMPT_ANCHOR+newline)==1
assert MINIMAL_EDIT_INSTRUCTION not in before_prompt_bytes
after_prompt_bytes=before_prompt_bytes.replace(PROMPT_ANCHOR+newline,PROMPT_ANCHOR+newline+MINIMAL_EDIT_INSTRUCTION+newline,1)
prompt_path.write_bytes(after_prompt_bytes)
changed_files=[n for n,data in before_files.items() if (AGENT_DIR/n).read_bytes()!=data]
assert changed_files==['prompts/system.md'],changed_files
assert (AGENT_DIR/'configs/sampling.yaml').read_bytes()==before_files['configs/sampling.yaml']
MANIFEST['evaluated_submission_files']={p.relative_to(AGENT_DIR).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in AGENT_DIR.rglob('*') if p.is_file()}
'''
assert needle in text;text=text.replace(needle,needle+mutation)
needle="IDENTITY=fingerprint(AGENT_DIR,DATA_DIR/'tasks.jsonl',{'manifest':MANIFEST,'runtime':runtime})"
text=text.replace(needle,'BASELINE_RUNTIME='+repr(baseline_runtime)+"\nassert runtime==BASELINE_RUNTIME,'Pinned runtime differs from baseline; inspect before GPU inference'\n"+needle)
needle="write_json(RUN_DIR/'run_config.json',{'candidate':MANIFEST['candidate'],'budgets':budgets,'sampling':sampling})"
text=text.replace(needle,needle+"\nwrite_json(RUN_DIR/'agent_change.json',{'changed_files':changed_files,'instruction':MINIMAL_EDIT_INSTRUCTION.decode(),'include_thoughts':True,'thinking_budget':4096,'baseline_submission_sha256':MANIFEST['baseline_submission_sha256']})")
text+="\nprint('ONLY AGENT CHANGE: one minimal-edit/preserve-imports instruction in prompts/system.md')\nprint('UNCHANGED SAMPLING: include_thoughts=True; thinking_budget=4096; max_output_tokens=16384')\nprint(MINIMAL_EDIT_INSTRUCTION.decode())\n"
put(4,text)
text=get(10).replace("print('Same task cohort as earlier screening; verification environment differs, so compare carefully.')",
    "print('Same tasks AND local evaluator as the saved 0.13 Run-3 baseline.')")
text+='\n'+(ROOT/'comparison.py').read_text()+'\nBASELINE_ROWS='+repr(baseline_rows)+'''
comparison=compare_runs(BASELINE_ROWS,rows)
comparison['candidate_experiment']='run3_minimal_edit_imports'
comparison['hypothesis']='Preserve required imports and unrelated code while making focused edits.'
write_json(RUN_DIR/'baseline_comparison.json',comparison)
display(pd.DataFrame([{'run':'Run3 0.13 baseline',**comparison['baseline']},{'run':'Minimal-edit instruction',**comparison['candidate']}]))
print('Gained tasks:',comparison['gained_task_ids'])
print('Lost tasks:',comparison['lost_task_ids'])
print('Do not submit automatically. Local gains did not transfer in the previous experiment; review this evidence first.')
'''
put(10,text)
put(11,'''## 6. Package the new instruction candidate for review

Package only after 24 evaluations complete without infrastructure exceptions. Verify that prompts/system.md is the only changed file and the new bullet is the only inserted text. Sampling must still match the confirmed 0.13 baseline byte for byte. Packaging is not a recommendation to submit; review baseline_comparison.json first.
''')
text=get(12).replace("print('Submit this agent ZIP manually on the competition File Upload tab. Local repair files are excluded.')",
    "print('Candidate ZIP is for review. Do not automatically use the daily submission.')")
text+='''
with zipfile.ZipFile(zip_path) as archive:
    candidate_files={n:archive.read(n) for n in archive.namelist()}
assert set(candidate_files)==set(BASELINE_AGENT_HASHES)
assert [n for n,data in candidate_files.items() if hashlib.sha256(data).hexdigest()!=BASELINE_AGENT_HASHES[n]]==['prompts/system.md']
assert candidate_files['prompts/system.md']==after_prompt_bytes
assert hashlib.sha256(candidate_files['configs/sampling.yaml']).hexdigest()==BASELINE_AGENT_HASHES['configs/sampling.yaml']
print('Verified new ZIP: only one prompt bullet added; sampling and all five other files match 0.13 Run-3.')
'''
put(12,'import zipfile\n'+text)
put(13,'''## 7. Download evidence/candidate and stop the GPU

Download the executed notebook too. Save submission.zip, run3_minimal_edit_imports_results.zip and the .ipynb under this new experiment's results/ folder. Packaging/downloading does not submit to Kaggle. Preserve partial evidence after interruption, and do not Save & Run All merely to download.
''')
text=get(14).replace('final_run3_results.zip','run3_minimal_edit_imports_results.zip')
text=text.replace('Download submission.zip for Kaggle','Download minimal-edit candidate ZIP for review')
text=text.replace('Download all final-run results/checkpoints','Download minimal-edit results and baseline comparison')
put(14,text)
for c in nb['cells']:
    c['metadata']={}
    if c['cell_type']=='code':
        compile(''.join(c['source']),'<minimal edit notebook>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        c['outputs']=[];c['execution_count']=None
(ROOT/'run3_minimal_edit_imports_24tasks.ipynb').write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
(ROOT/'results').mkdir(exist_ok=True)
print('Prepared minimal-edit instruction experiment from 0.13 Run-3; 24 tasks; include_thoughts=true, thinking 4096; no dataset upload.')
