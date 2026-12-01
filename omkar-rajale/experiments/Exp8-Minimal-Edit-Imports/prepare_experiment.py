"""Prepare one prompt change from Sushma's reported 0.15 Exp8 submission."""
import ast
import difflib
import hashlib
import json
import shutil
import tarfile
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OMKAR=ROOT.parent
EXP8=OMKAR.parent/'Sushma/exp8 - five minute execution policy'
BASE=OMKAR/'Final-31B-Run3'
INPUTS=ROOT/'inputs';INPUTS.mkdir(exist_ok=True)
with zipfile.ZipFile(EXP8/'submission.zip') as archive:
    files={n:archive.read(n) for n in archive.namelist() if not n.endswith('/')}
assert len(files)==6
for name,data in files.items():
    path=INPUTS/'baseline_agent'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
anchor=b'- Apply the minimal necessary fix or feature directly to the source files using `edit_file` or `write_file`.'
instruction=(OMKAR/'Run3-Minimal-Edit-Imports/instruction.txt').read_bytes().rstrip(b'\r\n')
prompt=files['prompts/system.md'];newline=b'\r\n' if b'\r\n' in prompt else b'\n'
assert prompt.count(anchor+newline)==1
changed=prompt.replace(anchor+newline,anchor+newline+instruction+newline,1)
candidate=dict(files);candidate['prompts/system.md']=changed
for name,data in candidate.items():
    path=ROOT/'candidate_agent'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
(ROOT/'agent_change.diff').write_bytes(''.join(difflib.unified_diff(prompt.decode().splitlines(True),changed.decode().splitlines(True),
    fromfile='Exp8-0.15/prompts/system.md',tofile='Candidate/prompts/system.md')).encode())
selection=json.loads((BASE/'budget_selection.json').read_text())
ids=selection['task_ids']
with tarfile.open(EXP8/'experiment_08_results.tar.gz','r:gz') as archive:
    original_summary=json.loads(archive.extractfile('./summary.json').read())
    runtime=json.loads(archive.extractfile('./runtime.json').read())
    baseline=[]
    for tid in ids:
        record=json.loads(archive.extractfile(f'./tasks/{tid}/metrics.json').read())
        data=archive.extractfile(f'./tasks/{tid}/agent.patch').read()
        assert len(data.decode())==record['patch_chars']
        path=INPUTS/'saved_exp8_patches'/f'{tid}.patch';path.parent.mkdir(exist_ok=True);path.write_bytes(data)
        baseline.append(record)
assert len(baseline)==24 and sum(r['resolved'] for r in baseline)==14
(INPUTS/'original_exp8_summary.json').write_text(json.dumps(original_summary,indent=2)+'\n')
(INPUTS/'original_exp8_metrics.json').write_text(json.dumps(baseline,indent=2)+'\n')
extension={'experiment_id':'exp8_minimal_edit_imports','baseline_reported_kaggle_score':0.15,
    'score_source':'User report 2026-11-26','baseline_submission_sha256':hashlib.sha256((EXP8/'submission.zip').read_bytes()).hexdigest(),
    'baseline_results_sha256':hashlib.sha256((EXP8/'experiment_08_results.tar.gz').read_bytes()).hexdigest(),
    'baseline_runtime':runtime,'task_ids':ids,'instruction':instruction.decode(),
    'agent_hashes':{'baseline':{n:hashlib.sha256(data).hexdigest() for n,data in files.items()},
                    'candidate':{n:hashlib.sha256(data).hexdigest() for n,data in candidate.items()}},
    'file_hashes':{p.relative_to(INPUTS).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS.rglob('*')
        if p.is_file() and p.name!='exp8_extension_manifest.json'}}
(INPUTS/'exp8_extension_manifest.json').write_text(json.dumps(extension,indent=2)+'\n')
shutil.copy2(INPUTS/'exp8_extension_manifest.json',ROOT/'experiment_manifest.json')
with zipfile.ZipFile(ROOT/'exp8_minimal_edit_inputs.zip','w',zipfile.ZIP_DEFLATED) as archive:
    for p in sorted(INPUTS.rglob('*')):
        if p.is_file():archive.write(p,p.relative_to(INPUTS).as_posix())
nb=json.loads((BASE/'final_31b_run3_24tasks.ipynb').read_text())
def get(i):return ''.join(nb['cells'][i]['source'])
def put(i,text):nb['cells'][i]['source']=text.splitlines(keepends=True)
put(0,'''# Build on Sushma Exp8 (reported Kaggle 0.15): preserve required imports

Only one agent change: a minimal-edit/import-preservation bullet added to Exp8's main prompt. Keep its five-minute task policy, 30-second commands, 31B root + analyzer, output 12288, thinking 4096 and include_thoughts TRUE unchanged. This is not the pending experiment based on Omkar's older 0.13 agent.

Reuse Omkar Final 31B Run3 Inputs ONLY for the already-tested runtime/verifier helpers and offline repair wheels. Attach exp8_minimal_edit_inputs.zip as a second PRIVATE dataset: it supplies the actual 0.15 agent and its saved generated patches. No new model training or baseline generation.

Same 24 screening tasks/order, never 129. Before loading vLLM, replay the saved Exp8 patches using the same repaired local verifier that grades the new candidate. This avoids mixing Sushma's original evaluator counts with ours and avoids another GPU baseline run. Replay-only time is not comparable to full generation/evaluation time.

Only the new candidate runs on the GPU: 24 x five minutes = 120 minutes capped agent time, plus setup, CPU replay, model startup and verification. Allow roughly 2–3 hours, with a three-hour soft deadline/checkpoints. Use pinned Python 3.12, L4 x4, internet off. Do not automatically submit; local improvements previously failed to transfer to Kaggle.
''')
text=get(4)
needle="MANIFEST=check_inputs(BUNDLE,DATA_DIR)\n"
insertion=needle+'''extension_matches=list(Path('/kaggle/input').rglob('exp8_extension_manifest.json'))
assert len(extension_matches)==1, 'Attach exactly one Exp8 minimal-edit input dataset'
EXT=extension_matches[0].parent
EXTENSION=json.loads(extension_matches[0].read_text())
for name,expected in EXTENSION['file_hashes'].items():
    assert hashlib.sha256((EXT/name).read_bytes()).hexdigest()==expected,f'Changed extension input: {name}'
MANIFEST=dict(MANIFEST,candidate='Sushma Exp8 0.15 plus minimal-edit/import-preservation instruction',
    experiment_id='exp8_minimal_edit_imports',baseline_reported_kaggle_score=0.15,
    selection_reason='Build on the user-reported best 0.15 Exp8 agent; change only the minimal-edit/import-preservation instruction.',
    extension_manifest=EXTENSION)
'''
assert needle in text;text=text.replace(needle,insertion)
needle="assert len(EVALUATION_TASK_IDS)==len(set(EVALUATION_TASK_IDS))==24"
text=text.replace(needle,needle+"\nassert EVALUATION_TASK_IDS==EXTENSION['task_ids']")
text=text.replace("('final_run3_'+","('exp8_minimal_edit_'+")
needle="shutil.copytree(BUNDLE/'sample_submission',AGENT_DIR)"
replacement='''shutil.copytree(EXT/'baseline_agent',AGENT_DIR)
before_hashes={p.relative_to(AGENT_DIR).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in AGENT_DIR.rglob('*') if p.is_file()}
assert before_hashes==EXTENSION['agent_hashes']['baseline'], 'Not the actual reported 0.15 submission'
PROMPT_ANCHOR='''+repr(anchor)+'''
NEW_INSTRUCTION=EXTENSION['instruction'].encode()
prompt_path=AGENT_DIR/'prompts/system.md'
before=prompt_path.read_bytes()
newline=b'\\r\\n' if b'\\r\\n' in before else b'\\n'
assert before.count(PROMPT_ANCHOR+newline)==1 and NEW_INSTRUCTION not in before
prompt_path.write_bytes(before.replace(PROMPT_ANCHOR+newline,PROMPT_ANCHOR+newline+NEW_INSTRUCTION+newline,1))
after_hashes={p.relative_to(AGENT_DIR).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in AGENT_DIR.rglob('*') if p.is_file()}
assert after_hashes==EXTENSION['agent_hashes']['candidate']
assert [n for n in before_hashes if before_hashes[n]!=after_hashes[n]]==['prompts/system.md']
'''
assert needle in text;text=text.replace(needle,replacement)
text=text.replace("{'timeout_seconds':120,'max_tool_calls':100,'max_time_minutes':4,'max_turns':150}",
    "{'timeout_seconds':30,'max_tool_calls':100,'max_time_minutes':5,'max_turns':150}")
text=text.replace("sampling['max_output_tokens']==16384","sampling['max_output_tokens']==12288")
needle="IDENTITY=fingerprint(AGENT_DIR,DATA_DIR/'tasks.jsonl',{'manifest':MANIFEST,'runtime':runtime})"
text=text.replace(needle,"assert runtime==EXTENSION['baseline_runtime'], 'Pinned runtime differs from Exp8; inspect before inference'\n"+needle)
text += "\nprint('ONLY AGENT CHANGE: minimal-edit/import-preservation prompt bullet on the 0.15 Exp8 agent')\nprint('UNCHANGED EXP8 SETTINGS: 5 minutes; command 30s; thinking 4096; include_thoughts=True; output 12288')\n"
put(4,text)
put(3,'## 2. Load the actual 0.15 Exp8 baseline and add only the import-preservation instruction\n\nAttach the small new private input ZIP alongside the existing final Run-3 helper dataset. RESUME_FROM=None for the first run.\n')
put(5,'''## 3. Check verifier health, then replay saved Exp8 patches without a model

The five reference health controls must pass. The baseline replay uses the saved 24 task patches, not agent generation. It may change the original 14/24 count because the evaluator profile differs; only the replayed count is the matched correctness reference for this candidate. Missing/empty original patches remain explicitly unsuccessful. Do not compare replay-only time against a GPU run.
''')
text=get(6)+'\n'+(ROOT/'exp8_comparison.py').read_text()+'''
baseline_replayed=await replay_exp8(DATA_DIR,BUNDLE,EXT,RUN_DIR/'exp8_saved_patch_replay',tasks)
print('Matched baseline after verification-only replay:',sum(r['resolved'] for r in baseline_replayed),'/ 24')
print('No baseline model generation occurred; continue to candidate model startup.')
'''
put(6,text)
put(9,'## 5. Evaluate only the new candidate on the same 24 tasks\n\nFive-minute Exp8 budgets are unchanged. The baseline was replayed on CPU, not regenerated. The shared soft session deadline saves checkpoints if needed.\n')
text=get(10).replace('timeout_seconds=120,verification_timeout_seconds=300,max_time_minutes=4',
    'timeout_seconds=30,verification_timeout_seconds=300,max_time_minutes=5')
text=text.replace("print('Same task cohort as earlier screening; verification environment differs, so compare carefully.')",
    "print('Compare candidate correctness with the saved Exp8 patches replayed under this same verifier.')")
text+='''
original_summary=json.loads((EXT/'original_exp8_summary.json').read_text())
comparison=compare_exp8(baseline_replayed,rows,original_summary)
write_json(RUN_DIR/'comparison_with_exp8.json',comparison)
print(json.dumps(comparison,indent=2))
print('Do not compare replay minutes to full evaluation minutes or submit automatically.')
'''
put(10,text)
put(11,'## 6. Package the candidate for review\n\nOnly the prompt instruction is new. The 0.15 agent budgets, sampling and other five files must match exactly. Completion checks do not imply improved hidden performance.\n')
text=get(12).replace("print('Submit this agent ZIP manually on the competition File Upload tab. Local repair files are excluded.')",
    "print('Candidate ZIP is for review, not automatic submission. Keep Exp8 0.15 as the confirmed baseline.')")
text+='''
with zipfile.ZipFile(zip_path) as archive:
    packaged={n:hashlib.sha256(archive.read(n)).hexdigest() for n in archive.namelist()}
assert packaged==EXTENSION['agent_hashes']['candidate'], 'Packaged files differ from the intended one-instruction candidate'
'''
put(12,'import zipfile\n'+text)
text=get(14).replace('final_run3_results.zip','exp8_minimal_edit_imports_results.zip')
text=text.replace('Download submission.zip for Kaggle','Download Exp8 instruction candidate ZIP for review')
put(14,text)
put(13,'## 7. Download candidate and evidence, then stop the GPU\n\nSave the results ZIP, candidate submission.zip and executed notebook under this new experiment results/ folder. Stop the session after downloads; do not Save & Run All merely to download. Review the matched comparison before using a daily submission.\n')
for c in nb['cells']:
    c['metadata']={}
    if c['cell_type']=='code':
        compile(''.join(c['source']),'<Exp8 instruction notebook>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        c['outputs']=[];c['execution_count']=None
(ROOT/'exp8_minimal_edit_imports_24tasks.ipynb').write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
(ROOT/'results').mkdir(exist_ok=True)
print('Prepared Exp8 one-instruction candidate, CPU-only baseline replay, 24 GPU candidate tasks; input ZIP bytes:',(ROOT/'exp8_minimal_edit_inputs.zip').stat().st_size)
