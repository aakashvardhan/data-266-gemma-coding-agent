"""Build CPU-only controls diagnostic. Execute from project root."""
import ast
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

base=Path('Reference/experiments/Omkar')
dest=base/'Reference-Control-Diagnostic';inputs=dest/'inputs';inputs.mkdir(exist_ok=True)
previous=base/'Corrected-Patch-Replay'
v2=base/'Verification-Diagnostic-v2'
archive=previous/'results/corrected_paired_replay_results.zip'
with zipfile.ZipFile(archive) as z:failed=json.loads(z.read('summary.json'))['groups']['combined']['reference_failed_ids']
assert len(failed)==9
shutil.copytree(v2/'inputs/dependency_wheels',inputs/'dependency_wheels',dirs_exist_ok=True)
shutil.copy2(v2/'inputs/dependency_lock.json',inputs/'dependency_lock.json')
shutil.copy2(v2/'diagnostic_runner_v2.py',inputs/'diagnostic_core.py')
shutil.copy2(dest/'control_probes.py',inputs/'control_probes.py')

s=(previous/'replay_runner.py').read_text()
s=s.replace('from diagnostic_core import PROBE, save','from diagnostic_core import PROBE, save\nfrom control_probes import DEEP_PROBE, expose_repository_source')
start=s.index('def export_reports(');end=s.index('\n\nasync def run_replay',start)
s=s[:start]+'''def export_reports(out,cases,rows):
    save(out/'case_metrics.json',rows)
    fields=sorted(set().union(*(r.keys() for r in rows))) if rows else ['case_id']
    with (out/'case_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    comparisons=[]
    for tid in dict.fromkeys(c['instance_id'] for c in cases):
        selected=[r for r in rows if r['instance_id']==tid]
        comparisons.append({'instance_id':tid,'conditions':{r['condition']:{k:r.get(k) for k in ['status','resolved','exit_code','collection_exit_code','error']} for r in selected}})
    save(out/'control_comparison.json',comparisons)
    save(out/'summary.json',{'cases_expected':len(cases),'cases_completed':len(rows),'model_loaded':False,
        'baseline_reference_passed':sum(r.get('resolved') is True and r['condition']=='baseline' for r in rows),
        'source_path_reference_passed':sum(r.get('resolved') is True and r['condition']=='source_path' for r in rows),
        'diagnostic_error_ids':[r['case_id'] for r in rows if r.get('status')=='DIAGNOSTIC_ERROR'],
        'note':'Reference-only environment diagnosis; source-path trials are labeled separately and are not competition scores.'})
'''+s[end:]
s=s.replace('async def run_replay(', 'async def run_controls(')
s=s.replace('paired_replay_manifest.json','reference_controls_manifest.json')
s=s.replace("'previous_resolved']", "'previous_resolved','condition']")
s=s.replace('logs=[];installs=[];fixed=set();collections=[]','logs=[];installs=[];fixed=set();collections=[];inspected=set()')
needle="                if '-m pytest ' in command and '--collect-only' not in command:\n"
assert s.count(needle)==1
s=s.replace(needle,needle+'''                    if sid not in inspected:
                        inspected.add(sid)
                        def probe(label):
                            p=raw_exec(sid,'cd /workspace && python3 -s -c '+shlex.quote(DEEP_PROBE),timeout=60)
                            save(case_dir/(label+'.json'),{'exit_code':p.exit_code,'stdout':p.stdout,'stderr':p.stderr})
                            if p.exit_code==0:
                                details=json.loads(p.stdout.strip().splitlines()[-1])
                                save(case_dir/(label+'_parsed.json'),details)
                                return details
                            return None
                        probe('environment_before_source_change')
                        if case['condition']=='source_path':
                            package={'psf/requests':'requests','encode/httpx':'httpx'}[task.repo]
                            correction=expose_repository_source(manager,sid,package)
                            save(case_dir/'source_path_change.json',correction)
                            after=probe('environment_after_source_change')
                            imported=after['modules'][package] if after else {}
                            if not imported.get('ok') or not Path(imported.get('file','')).resolve().is_relative_to(manager.sandboxes[sid]['workspace'].resolve()):
                                raise RuntimeError('Repository import was not established; inspect source-path probes.')
                        if task.repo=='psf/requests' or tid=='fastapi_15763':
                            fixture_cmd=re.sub(r'--junitxml=\\S+\\s*','',command)+' --fixtures -q'
                            f=raw_exec(sid,fixture_cmd,timeout=60)
                            save(case_dir/'fixtures.json',{'command':fixture_cmd,'exit_code':f.exit_code,'stdout':f.stdout,'stderr':f.stderr})
''')
s=s.replace("+' --collect-only'", "+' --collect-only --trace-config'")
compile(s,'<runner>','exec')
(dest/'control_runner.py').write_text(s,encoding='utf-8')
(inputs/'control_runner.py').write_text(s,encoding='utf-8')

tasks=[json.loads(line) for line in Path('Reference/competition/tasks.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
by_id={t['instance_id']:t for t in tasks}
cases=[]
for tid in ['fastapi_14786',*failed]:
    cases.append(dict(case_id=tid+'__baseline',cohort='reference_diagnostic',instance_id=tid,arm='reference_control',condition='baseline',previous_resolved=None))
for tid in failed:
    if by_id[tid]['repo'] in ['psf/requests','encode/httpx']:
        cases.append(dict(case_id=tid+'__source_path',cohort='reference_diagnostic',instance_id=tid,arm='reference_control',condition='source_path',previous_resolved=None))
assert len(cases)==15
manifest={'tasks_sha256':hashlib.sha256(Path('Reference/competition/tasks.jsonl').read_bytes()).hexdigest(),
          'cases':cases,'failed_reference_ids':failed,'passing_control':'fastapi_14786',
          'source_results_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
          'policy':'Same FastAPI-only dependency remedy as paired replay. Baseline all 10 controls; separate source-path-only trials for 5 Requests/HTTPX cases. Grading flags and tests unchanged.',
          'file_hashes':{p.relative_to(inputs).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs.rglob('*') if p.is_file() and p.name!='reference_controls_manifest.json'}}
(inputs/'reference_controls_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
nb=json.loads((previous/'corrected_patch_replay.ipynb').read_text(encoding='utf-8'))
for c in nb['cells']:
    text=''.join(c['source']).replace('paired_replay_manifest.json','reference_controls_manifest.json')
    text=text.replace('from replay_runner import run_replay','from control_runner import run_controls')
    text=text.replace('run_replay(DATA_DIR','run_controls(DATA_DIR')
    text=text.replace("'corrected_paired_replay_'", "'reference_control_diagnostic_'")
    text=text.replace('corrected_paired_replay_results.zip','reference_control_diagnostic_results.zip')
    if c['cell_type']=='markdown' and text.startswith('## 3.'):
        text='## 3. Run the 15 reference-control cases\n\nBaseline: 9 failing controls plus 1 known passing control. Separate source-path trials: the 5 Requests/HTTPX controls. No models, agents, or candidate patches run.\n'
    if c['cell_type']=='markdown' and text.startswith('## 4.'):
        text='''## 4. Interpret the diagnostic

Read summary.json, control_comparison.json, and the per-case parsed environment probes. Baseline matches the corrected replay setup; source_path changes only sandbox repository source visibility for Requests/HTTPX. Compare imported package origins before/after. Rich probes record lexer/plugin versions and guesses; fixtures and pytest trace-config record available versus loaded plugins. These are diagnostic observations, not automatic proof of a repair.

No grading tests/flags are modified. In particular, the original anyio exclusion remains present; async-plugin information is recorded for diagnosis. No fixture is fabricated, no plugin is disabled to manufacture a pass, and no reference fix is supplied to an agent. Passing reference controls do not prove hidden-scorer parity.
'''
    if c['cell_type']=='code':
        compile(text,'<cell>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        c['outputs']=[];c['execution_count']=None
    c['source']=text.splitlines(keepends=True);c['metadata']={}
nb['cells'][0]['source']=['# Nine failed reference controls: CPU-only environment diagnosis\n\n',
    'Investigate repository import origins, pytest fixture/plugin loading, Rich/Pygments lexer behavior, and async test support. Runs 15 cases: 9 baseline failing controls, 1 known pass, and 5 separate repository-source-path trials for Requests/HTTPX. Reference fixes come from public tasks, used only inside verification.\n\n',
    'Use pinned Python 3.12, Accelerator None, internet off. Attach competition data, official runtime wheelhouse, and reference_control_inputs.zip as one private dataset. Remove prior diagnostic input datasets. Model inputs are unused.\n\n',
    'No model/agent runs, no grading test or grading flag changes, and no competition submission. New source-path trials write only an isolated venv .pth file so the snapshot package can be imported; baseline remains unchanged. All changes and import origins are recorded.\n']
(dest/'reference_control_diagnostic.ipynb').write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
compile((dest/'control_probes.py').read_text(),'<probes>','exec')
with zipfile.ZipFile(dest/'reference_control_inputs.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(inputs.rglob('*')):
        if p.is_file():z.write(p,p.relative_to(inputs).as_posix())
print('Prepared reference-controls notebook and inputs:',len(cases),'cases; failing references:',failed)
