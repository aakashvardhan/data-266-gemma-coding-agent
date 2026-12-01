"""Build the offline reference-only environment-repair diagnostic."""
import ast
import hashlib
import json
import shutil
import zipfile
from email.parser import BytesParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent/'Reference-Control-Diagnostic'
INPUTS = ROOT/'inputs'
INPUTS.mkdir(exist_ok=True)
for name in ['control_probes.py']:
    shutil.copy2(PREVIOUS/name, INPUTS/name)
shutil.copy2(PREVIOUS/'inputs/diagnostic_core.py', INPUTS/'diagnostic_core.py')
shutil.copy2(ROOT/'repair_support.py', INPUTS/'repair_support.py')
shutil.copy2(ROOT/'preflight.py', INPUTS/'preflight.py')
shutil.copy2(ROOT/'flasgger_build_provenance.json', INPUTS/'flasgger_build_provenance.json')
shutil.copytree(PREVIOUS/'inputs/dependency_wheels', INPUTS/'dependency_wheels', dirs_exist_ok=True)
shutil.copy2(PREVIOUS/'inputs/dependency_lock.json', INPUTS/'dependency_lock.json')

s = (PREVIOUS/'control_runner.py').read_text(encoding='utf-8')
s = s.replace('from control_probes import DEEP_PROBE, expose_repository_source',
              'from control_probes import DEEP_PROBE\nfrom repair_support import prepare_environment, grading_command')
s = s.replace('reference_controls_manifest.json', 'environment_repair_manifest.json')
s = s.replace('run_controls(', 'run_repairs(')
s = s.replace("'previous_resolved','condition']", "'previous_resolved','condition','grading_variant']")
start = s.index("                        if case['condition']=='source_path':")
end = s.index("                        if task.repo=='psf/requests'", start)
s = s[:start]+'''                        prepare_environment(manager,sid,case,bundle,case_dir,raw_exec,save)
                        original_command=command
                        command=grading_command(command,case)
                        save(case_dir/'grading_command.json',{'official_command':original_command,'executed_command':command,
                            'variant':case['grading_variant'],'original_flags_retained':True})
'''+s[end:]
start=s.index("    save(out/'summary.json'")
end=s.index('\n\n\nasync def',start)
s=s[:start]+'''    baseline=[r for r in rows if r['condition']=='baseline']
    repairs=[r for r in rows if r['condition']!='baseline' and r['grading_variant']=='unchanged']
    configuration=[r for r in rows if r['grading_variant']!='unchanged']
    save(out/'summary.json',{'cases_expected':len(cases),'cases_completed':len(rows),'model_loaded':False,
        'baseline_passed':sum(r.get('resolved') is True for r in baseline),'baseline_total':len(baseline),
        'unchanged_command_repair_passed':sum(r.get('resolved') is True for r in repairs),'unchanged_command_repair_total':len(repairs),
        'configuration_trial_passed':sum(r.get('resolved') is True for r in configuration),'configuration_trial_total':len(configuration),
        'diagnostic_error_ids':[r['case_id'] for r in rows if r.get('status')=='DIAGNOSTIC_ERROR'],
        'note':'Reference-only controls. Async auto mode is a separate configuration trial, never an official score or candidate win. Rich trials isolate host packages; all test assertions and official exclusions remain intact.'})
'''+s[end:]
ast.parse(s)
(ROOT/'repair_runner.py').write_text(s,encoding='utf-8')
(INPUTS/'repair_runner.py').write_text(s,encoding='utf-8')

cases=[]
def add(tid,condition,**kwargs):
    cases.append(dict(case_id=tid+'__'+condition,cohort='environment_repair',instance_id=tid,
        arm='reference_control',condition=condition,previous_resolved=None,
        grading_variant=kwargs.pop('grading_variant','unchanged'),**kwargs))

remaining=['requests_7502','requests_6592','fastapi_15763','rich_4070','rich_3296','rich_3064']
for tid in ['fastapi_14786',*remaining]:
    add(tid,'baseline')
add('requests_7502','source_and_httpbin',wheel_set='requests_new',source_package='requests',required_imports=['pytest_httpbin','httpbin'])
add('requests_6592','source_and_httpbin',wheel_set='requests_old',source_package='requests',required_imports=['pytest_httpbin','httpbin'])
for tid in ['rich_4070','rich_3296','rich_3064']:
    add(tid,'clean_pygments_220',wheel_set='rich_current',isolate_host=True,source_package='rich',required_imports=['pytest','pygments'])
for tid in ['rich_3296','rich_3064']:
    add(tid,'clean_pygments_217',wheel_set='rich_older',isolate_host=True,source_package='rich',required_imports=['pytest','pygments'])
add('fastapi_15763','async_plugin_default',wheel_set='async',source_package='fastapi',required_imports=['pytest_asyncio'])
add('fastapi_15763','async_auto_configuration',wheel_set='async',source_package='fastapi',required_imports=['pytest_asyncio'],grading_variant='async_auto_configuration_trial')
assert len(cases)==16

locks={}
for folder in sorted((INPUTS/'repair_wheels').iterdir()):
    if not folder.is_dir():continue
    packages=[]
    for wheel in sorted(folder.glob('*.whl')):
        with zipfile.ZipFile(wheel) as z:
            metadata=BytesParser().parsebytes(z.read(next(n for n in z.namelist() if n.endswith('.dist-info/METADATA'))))
        packages.append(dict(name=metadata['Name'],version=metadata['Version'],filename=wheel.name,
            requires_python=metadata['Requires-Python'],requires_dist=metadata.get_all('Requires-Dist',[]),
            sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),source='https://pypi.org/project/'+metadata['Name']+'/'+metadata['Version']+'/'))
    assert packages
    locks[folder.name]=packages
(INPUTS/'repair_dependency_lock.json').write_text(json.dumps(locks,indent=2)+'\n',encoding='utf-8')
tasks=ROOT.parents[2]/'competition/tasks.jsonl'
assert tasks.is_file(),tasks
manifest={'bundle_revision':2,'revision_reason':'Replace imp-dependent Flasgger 0.9.5 with unmodified 0.9.7.2.dev2 source-built universal wheel.',
    'cases':cases,'tasks_sha256':hashlib.sha256(tasks.read_bytes()).hexdigest(),
    'policy':'Reference-only environment experiments. No test/source/assertion edits. One explicitly separated async auto configuration trial augments the official command; no exclusions removed.',
    'file_hashes':{p.relative_to(INPUTS).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(INPUTS.rglob('*')) if p.is_file() and p.name!='environment_repair_manifest.json' and '__pycache__' not in p.parts}}
(INPUTS/'environment_repair_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')

nb=json.loads((PREVIOUS/'reference_control_diagnostic.ipynb').read_text(encoding='utf-8'))
for c in nb['cells']:
    text=''.join(c['source']).replace('reference_controls_manifest.json','environment_repair_manifest.json')
    text=text.replace('from control_runner import run_controls','from repair_runner import run_repairs').replace('run_controls(DATA_DIR','run_repairs(DATA_DIR')
    text=text.replace('reference_control_diagnostic_', 'environment_repair_diagnostic_')
    text=text.replace('Download verification diagnostic results', 'Download environment repair results')
    c['source']=text.splitlines(keepends=True)
    if c['cell_type']=='code':
        c['outputs']=[];c['execution_count']=None
        compile(text,'<notebook cell>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
def markdown(index,text):nb['cells'][index]['source']=text.splitlines(keepends=True)
markdown(0,'''# CPU-only environment repair: six remaining reference controls

16 reference-only cases: seven baselines (including a known pass), two Requests fixture repairs, five clean Rich dependency trials, and two FastAPI async-plugin trials. No model or agent runs; no competition submission.

Use the pinned Python 3.12 notebook, Accelerator None, internet off. Attach competition data, the official runtime wheelhouse, and environment_repair_inputs.zip as one private dataset. Remove prior custom experiment inputs. Model inputs are unnecessary.

All changes are sandbox-local. Repository source, tests, assertions, and existing grading exclusions remain intact. Rich trials use isolated dependencies rather than inherited notebook packages. One FastAPI trial explicitly adds --asyncio-mode=auto; its outcome is labeled separately and must not be treated as an unchanged-command verification result.
''')
markdown(5,'''## 3. Run 16 CPU-only cases

Leave RESUME_FROM=None for a fresh run. Checkpoints are saved after every case. Expected failures in baseline or default async mode are diagnostic results; DIAGNOSTIC_ERROR means setup or execution needs inspection. The Requests fixture starts a local test server; external internet remains off.
''')
markdown(7,'''## 4. Read the comparisons

Compare baseline and repair conditions for each task in control_comparison.json. summary.json separates unchanged-command dependency repairs from the async auto-configuration trial. A reference pass is an evaluator health check, not evidence that either agent solved that task.

repair.json records installation output, isolation changes, import-path changes, and hashes confirming tests/config files were untouched. environment_after_repair_parsed.json records actual imports and plugin versions. grading_command.json records the original and executed command; only the explicitly labeled async-auto condition adds a configuration option. The original anyio exclusion remains in every command. No tests are skipped to obtain success.

If a repair works, replay candidate patches and reference controls together under that exact setup before changing model/prompt settings. Any remaining failures and hidden-scorer parity still require review. These trials do not automatically modify the submission agent.
''')
# Check native imports and genuine fixture startup before the reference replay.
nb['cells'][4]['source'].extend(('\nfrom preflight import preflight\n'
    "PREFLIGHT_REPORT=Path('/kaggle/working/environment_repair_preflight.json')\n"
    'preflight_results=preflight(BUNDLE,PREFLIGHT_REPORT)\n'
    "print('All five dependency sets passed preflight; continue to Section 3.')\n").splitlines(keepends=True))
nb['cells'][2]['source'].extend(("\nbundle_revision=json.loads((BUNDLE/'environment_repair_manifest.json').read_text()).get('bundle_revision',1)\n"
    "assert bundle_revision==2, 'Attach the corrected v2 input dataset and remove the old input dataset.'\n"
    "print('Environment repair input bundle revision:',bundle_revision)\n").splitlines(keepends=True))
nb['cells'][9]['source']=''.join(nb['cells'][9]['source']).replace(
    "payload=base64.b64encode(buffer.getvalue()).decode('ascii')",
    "    if PREFLIGHT_REPORT.exists(): archive.write(PREFLIGHT_REPORT,'preflight.json')\npayload=base64.b64encode(buffer.getvalue()).decode('ascii')").replace(
    "assert OUT.exists(), 'No diagnostic outputs have been produced yet.'",
    "assert OUT.exists() or PREFLIGHT_REPORT.exists(), 'No diagnostic outputs have been produced yet.'").splitlines(keepends=True)
(ROOT/'environment_repair_diagnostic.ipynb').write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
with zipfile.ZipFile(ROOT/'environment_repair_inputs.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(INPUTS.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(INPUTS).as_posix())
shutil.copy2(ROOT/'environment_repair_inputs.zip',ROOT/'environment_repair_inputs_v2.zip')
(ROOT/'results').mkdir(exist_ok=True)
print('Prepared',len(cases),'cases;',sum(map(len,locks.values())),'repair wheels across',len(locks),'sets')
