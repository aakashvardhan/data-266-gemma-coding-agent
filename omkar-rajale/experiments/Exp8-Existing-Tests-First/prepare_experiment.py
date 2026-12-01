"""Build the existing-tests-first experiment from the reviewed Exp8 artifacts."""
import ast
import difflib
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'Exp8-Minimal-Edit-Imports'
SOURCE = ROOT.parent.parent / 'Sushma/exp8 - five minute execution policy/submission.zip'
sha = lambda b: hashlib.sha256(b).hexdigest()
with zipfile.ZipFile(SOURCE) as z:
    baseline = {n: z.read(n) for n in z.namelist() if not n.endswith('/')}
candidate = {p.relative_to(ROOT/'sample_submission').as_posix(): p.read_bytes()
             for p in (ROOT/'sample_submission').rglob('*') if p.is_file()}
assert set(candidate) == set(baseline)
assert [n for n in baseline if baseline[n] != candidate[n]] == ['prompts/system.md']
normalize = lambda b: b.decode('utf-8').replace('\r\n', '\n')
before, after = map(normalize, [baseline['prompts/system.md'], candidate['prompts/system.md']])
start = '### 3. Run Targeted Tests Only (Existing Tests May Be Broken)'
end = '### 4. Immediate Patch Submission'
policy = '''### 3. Existing Tests First
- Before writing a custom reproduction, locate and read existing repository tests relevant to the requested behavior. Use their assertions to understand the expected contract.
- After editing, prioritize running those targeted tests, including relevant cases for the changed function, over rerunning a self-written demonstration.
- Fix implementation failures caused by your changes. Treat a failure as pre-existing only when you have evidence; do not dismiss failures merely because they occur in existing tests.
- If no relevant tests exist, use a small assertion-based reproduction derived from the issue.
- Specify the relevant test file or test case explicitly. Never run the full repository suite.
- Do not modify tests, grading configuration, or expected results.

'''
assert before.count(start) == before.count(end) == 1
expected = before[:before.index(start)] + policy + before[before.index(end):]
assert after == expected, 'Prompt must differ only in the agreed Section 3 replacement'
(ROOT/'agent_change.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
    fromfile='Exp8-0.15/prompts/system.md', tofile='Existing-Tests-First/prompts/system.md')), encoding='utf-8')
inputs = ROOT/'inputs'
inputs.mkdir(exist_ok=True)
for dirname, files in [('baseline_agent', baseline), ('candidate_agent', candidate)]:
    for name, data in files.items():
        p = inputs/dirname/name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
source_results = OLD/'results/exp8_minimal_edit_imports_results.zip'
with zipfile.ZipFile(source_results) as z:
    assert z.testzip() is None
    saved_manifest = json.loads(z.read('run/input_manifest.json'))
    saved_runtime = json.loads(z.read('run/runtime.json'))
    rows = json.loads(z.read('run/exp8_saved_patch_replay/metrics.json'))
    assert [r['instance_id'] for r in rows] == saved_manifest['task_ids']
    assert len(rows) == 24 and sum(r['resolved'] for r in rows) == 15
    assert not any(r['infrastructure_error'] for r in rows)
    for name in z.namelist():
        if name.startswith('run/exp8_saved_patch_replay/'):
            rel = name.removeprefix('run/exp8_saved_patch_replay/')
            if not rel or name.endswith('/'): continue
            p = inputs/'cached_baseline'/rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(z.read(name))
assert saved_manifest['extension_manifest']['agent_hashes']['baseline'] == {n:sha(b) for n,b in baseline.items()}
original = json.loads((OLD/'inputs/original_exp8_summary.json').read_text())
(inputs/'original_exp8_summary.json').write_text(json.dumps(original, indent=2)+'\n')
provenance = {'source_results_sha256': sha(source_results.read_bytes()),
    'baseline_submission_sha256': sha(SOURCE.read_bytes()), 'runtime': saved_runtime,
    'task_ids': saved_manifest['task_ids'], 'tasks_sha256': saved_manifest['tasks_sha256'],
    'verification_source_sha256': saved_manifest['verification_source_sha256'],
    'helper_file_hashes': saved_manifest['file_hashes'],
    'note': 'Previously verified saved Exp8 patches; no baseline inference or replay in this experiment.'}
(inputs/'cached_baseline_provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
extension = {'experiment_id':'exp8_existing_tests_first', 'baseline_reported_kaggle_score':0.15,
    'task_ids': saved_manifest['task_ids'], 'baseline_runtime':saved_runtime,
    'agent_hashes':{'baseline':{n:sha(b) for n,b in baseline.items()},
                    'candidate':{n:sha(b) for n,b in candidate.items()}},
    'file_hashes':{p.relative_to(inputs).as_posix():sha(p.read_bytes()) for p in inputs.rglob('*')
                   if p.is_file() and p.name != 'exp8_tests_first_manifest.json'}}
(inputs/'exp8_tests_first_manifest.json').write_text(json.dumps(extension, indent=2)+'\n')
with zipfile.ZipFile(ROOT/'exp8_existing_tests_first_inputs.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(inputs.rglob('*')):
        if p.is_file(): z.write(p,p.relative_to(inputs).as_posix())

nb = json.loads((OLD/'exp8_minimal_edit_imports_24tasks.ipynb').read_text())
get = lambda i: ''.join(nb['cells'][i]['source'])
def put(i,s): nb['cells'][i]['source'] = s.splitlines(keepends=True)
put(0,'''# Exp8 Existing Tests First: same 24 tasks

Only change from Sushma's reported Kaggle 0.15 Exp8: replace main-prompt Section 3 with the agreed existing-tests-first verification policy. No minimal-edit/import-preservation addition. Keep 31B root + analyzer, thinking 4096, include_thoughts=true, output 12288, five-minute tasks and 30-second commands.

Attach the private exp8_existing_tests_first_inputs.zip dataset, existing Omkar Final 31B Run3 Inputs (helpers/wheels only), official runtime wheelhouse, competition and 31B Other/version 2 model. Use pinned Python 3.12, L4 x4, internet off.

Reuse the prior matched Exp8 baseline results: 15/24 under the same repaired verifier (original local result 14/24). No baseline generation or baseline replay. Run fresh dependency/reference health checks, then generate only the 24-task candidate. No 129-task run and no automatic submission. These are development tasks, not independent validation or a Kaggle score.

Budget about 2–3 hours, with a three-hour soft deadline and checkpoints. Agent-time ceiling: 24 x 5 minutes = 120 minutes; startup and verification are additional. Download all evidence and stop the session afterwards.
''')
s=get(4)
s=s.replace('exp8_extension_manifest.json','exp8_tests_first_manifest.json')
s=s.replace('Exp8 minimal-edit input dataset','Exp8 Existing Tests First input dataset')
s=s.replace('Sushma Exp8 0.15 plus minimal-edit/import-preservation instruction','Sushma Exp8 0.15 with existing-tests-first policy')
s=s.replace('exp8_minimal_edit_imports','exp8_existing_tests_first')
s=s.replace('change only the minimal-edit/import-preservation instruction.','replace only main-prompt Section 3 with existing-tests-first policy.')
s=s.replace("('exp8_minimal_edit_'+", "('exp8_tests_first_'+")
a=s.index('PROMPT_ANCHOR=');b=s.index('after_hashes=',a)
s=s[:a]+"shutil.copy2(EXT/'candidate_agent/prompts/system.md', AGENT_DIR/'prompts/system.md')\n"+s[b:]
s=s.replace('minimal-edit/import-preservation prompt bullet','existing-tests-first Section 3 replacement')
put(4,s)
put(3,'## 2. Validate inputs and load the one-policy candidate\n\nSet RESUME_FROM=None for a fresh run. Hash checks require exactly the agreed candidate and unchanged Exp8 settings.\n')
comparison = (OLD/'exp8_comparison.py').read_text()
comparison = 'def compare_exp8'+comparison.split('def compare_exp8',1)[1]
comparison = comparison.replace('saved Exp8 patches replayed under the candidate verifier', 'previously replayed Exp8 patches under the same candidate verifier')
comparison = comparison.replace("'baseline_replay_minutes':", "'baseline_cached_replay_minutes':")
put(6,get(6).split('"""Replay the existing Exp8 patches')[0]+comparison+'''
# Reuse saved matched baseline results only if data, runtime and helper hashes match.
provenance=json.loads((EXT/'cached_baseline_provenance.json').read_text())
assert runtime==provenance['runtime']
assert EVALUATION_TASK_IDS==provenance['task_ids']
assert MANIFEST['tasks_sha256']==provenance['tasks_sha256']
assert MANIFEST['verification_source_sha256']==provenance['verification_source_sha256']
assert MANIFEST['file_hashes']==provenance['helper_file_hashes'], 'Verifier/helper profile changed; cached baseline cannot be used'
baseline_replayed=json.loads((EXT/'cached_baseline/metrics.json').read_text())
assert [r['instance_id'] for r in baseline_replayed]==EVALUATION_TASK_IDS
assert len(baseline_replayed)==24 and sum(r['resolved'] for r in baseline_replayed)==15
assert not any(r['infrastructure_error'] for r in baseline_replayed)
cached_out=RUN_DIR/'exp8_saved_patch_replay'
shutil.copytree(EXT/'cached_baseline',cached_out,dirs_exist_ok=True)
write_json(RUN_DIR/'baseline_reuse_provenance.json',provenance)
print('REUSED BASELINE: 15/24; no baseline inference and no baseline replay performed.')
''')
put(5,'## 3. Fresh verifier health checks and cached baseline validation\n\nFive dependency preflights and five reference controls must pass. Reuse the previously obtained 15/24 baseline only after matching helper, task-data and runtime fingerprints. Cached replay durations belong to the earlier run.\n')
put(9,'## 5. Generate only the new candidate on the same 24 tasks\n\nBaseline results are reused without inference or replay. Five-minute task budgets and checkpoint behavior remain unchanged.\n')
s=get(10).replace('saved Exp8 patches replayed under this same verifier','previously replayed Exp8 patches under the same verifier')
s += "\ncomparison['baseline_results_reused']=True\ncomparison['baseline_replay_minutes_in_this_run']=0\nwrite_json(RUN_DIR/'comparison_with_exp8.json',comparison)\n"
put(10,s)
put(11,'## 6. Package the evaluated candidate for review\n\nCompletion does not establish improvement. Only the testing policy differs from Exp8. Do not submit automatically.\n')
put(14,get(14).replace('exp8_minimal_edit_imports_results.zip','exp8_existing_tests_first_results.zip'))
nb['metadata'].pop('kaggle',None)
for c in nb['cells']:
    c['metadata']={}
    if c['cell_type']=='code':
        compile(''.join(c['source']),'<tests-first notebook>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        c['outputs']=[];c['execution_count']=None
(ROOT/'exp8_existing_tests_first_24tasks.ipynb').write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
(ROOT/'results').mkdir(exist_ok=True)
report={'prompt_review':'exact agreed Section 3 replacement; other five agent files byte-identical',
    'task_count':24, 'cached_baseline_resolved':15, 'baseline_generation':False,'baseline_replay':False,
    'notebook_code_cells_compiled':True,'dataset_sha256':sha((ROOT/'exp8_existing_tests_first_inputs.zip').read_bytes()),
    'candidate_agent_hashes':extension['agent_hashes']['candidate'],
    'limitations':'Local packaging/syntax checks only. No model or Kaggle repository grading run locally.'}
(ROOT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
