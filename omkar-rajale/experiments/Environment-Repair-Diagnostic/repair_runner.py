"""Phase-2-only paired patch replay. Does not instantiate any model or agent."""
import asyncio
import csv
import hashlib
import importlib.metadata
import inspect
import json
import logging
import re
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from diagnostic_core import PROBE, save
from control_probes import DEEP_PROBE
from repair_support import prepare_environment, grading_command


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_reports(out,cases,rows):
    save(out/'case_metrics.json',rows)
    fields=sorted(set().union(*(r.keys() for r in rows))) if rows else ['case_id']
    with (out/'case_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    comparisons=[]
    for tid in dict.fromkeys(c['instance_id'] for c in cases):
        selected=[r for r in rows if r['instance_id']==tid]
        comparisons.append({'instance_id':tid,'conditions':{r['condition']:{k:r.get(k) for k in ['status','resolved','exit_code','collection_exit_code','error']} for r in selected}})
    save(out/'control_comparison.json',comparisons)
    baseline=[r for r in rows if r['condition']=='baseline']
    repairs=[r for r in rows if r['condition']!='baseline' and r['grading_variant']=='unchanged']
    configuration=[r for r in rows if r['grading_variant']!='unchanged']
    save(out/'summary.json',{'cases_expected':len(cases),'cases_completed':len(rows),'model_loaded':False,
        'baseline_passed':sum(r.get('resolved') is True for r in baseline),'baseline_total':len(baseline),
        'unchanged_command_repair_passed':sum(r.get('resolved') is True for r in repairs),'unchanged_command_repair_total':len(repairs),
        'configuration_trial_passed':sum(r.get('resolved') is True for r in configuration),'configuration_trial_total':len(configuration),
        'diagnostic_error_ids':[r['case_id'] for r in rows if r.get('status')=='DIAGNOSTIC_ERROR'],
        'note':'Reference-only controls. Async auto mode is a separate configuration trial, never an official score or candidate win. Rich trials isolate host packages; all test assertions and official exclusions remain intact.'})



async def run_repairs(data_dir,bundle,out,resume_from=None):
    from swegemma.config import EvalConfig
    from swegemma.models import load_tasks
    from swegemma.sandbox import SubprocessManager
    from swegemma.deduplication import resolve_task_snapshot_paths
    from swegemma.harness import verification,container_setup
    data_dir,bundle,out=map(Path,(data_dir,bundle,out))
    manifest=json.loads((bundle/'environment_repair_manifest.json').read_text())
    assert digest(data_dir/'tasks.jsonl')==manifest['tasks_sha256'],'Competition task data changed.'
    assert importlib.metadata.version('swegemma')=='0.2.11','Inspect any updated harness API before replay.'
    assert all(n in inspect.signature(verification.verify_task).parameters for n in ['docker','config','task','snapshot_path','agent_patch'])
    for name,expected in manifest['file_hashes'].items():
        assert digest(bundle/name)==expected,f'Input changed or missing: {name}'
    runtime={'python':sys.version,'packages':{n:importlib.metadata.version(n) for n in
              ['swegemma','adk-submission','adk-eval-core','pytest','starlette','pydantic','rich']},
             'verification_source_sha256':hashlib.sha256(inspect.getsource(verification).encode()).hexdigest(),
             'setup_source_sha256':hashlib.sha256(inspect.getsource(container_setup).encode()).hexdigest()}
    identity=hashlib.sha256(json.dumps({'manifest':manifest,'runtime':runtime},sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True,exist_ok=False)
    if resume_from:
        previous=Path(resume_from)
        assert json.loads((previous/'identity.json').read_text())['fingerprint']==identity,'Resume identity mismatch; preserve previous run and start separately.'
        shutil.copytree(previous,out,dirs_exist_ok=True)
    save(out/'identity.json',{'fingerprint':identity})
    save(out/'runtime.json',runtime);save(out/'input_manifest.json',manifest)
    for name,module in [('verification',verification),('container_setup',container_setup)]:
        (out/f'installed_{name}.py').write_text(inspect.getsource(module),encoding='utf-8')
    tasks={t.instance_id:t for t in load_tasks(data_dir/'tasks.jsonl')}
    original_install=verification.install_test_dependencies
    cases=manifest['cases'];rows=[]
    try:
        for index,case in enumerate(cases,1):
            tid=case['instance_id'];task=tasks[tid]
            case_dir=out/'cases'/case['case_id']
            record=case_dir/'metrics.json'
            if record.is_file():
                rows.append(json.loads(record.read_text()));print(f'[{index}/{len(cases)}] retained {case["case_id"]}',flush=True);continue
            case_dir.mkdir(parents=True,exist_ok=True)
            row={k:case[k] for k in ['case_id','cohort','instance_id','arm','previous_resolved','condition','grading_variant']}
            row['dependency_mode']='bundled_fastapi' if task.repo=='fastapi/fastapi' else 'original_non_fastapi'
            patch=task.patch if case['arm']=='reference_control' else (bundle/case['patch_file']).read_text(encoding='utf-8')
            print(f'[{index}/{len(cases)}] {case["case_id"]}',flush=True)
            if not patch.strip():
                row.update(resolved=False,exit_code=-1,status='NO_PATCH',error='Saved agent produced no patch; no model generation or grading run attempted.',duration_seconds=0)
                save(record,row);rows.append(row);export_reports(out,cases,rows);continue
            manager=SubprocessManager(timeout_seconds=120,system_site_packages=True)
            raw_exec=manager.exec
            logs=[];installs=[];fixed=set();collections=[];inspected=set()
            def exec_logged(sid,command,*,timeout=None):
                if '-m pytest ' in command and '--collect-only' not in command:
                    if sid not in inspected:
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
                        prepare_environment(manager,sid,case,bundle,case_dir,raw_exec,save)
                        original_command=command
                        command=grading_command(command,case)
                        save(case_dir/'grading_command.json',{'official_command':original_command,'executed_command':command,
                            'variant':case['grading_variant'],'original_flags_retained':True})
                        if task.repo=='psf/requests' or tid=='fastapi_15763':
                            fixture_cmd=re.sub(r'--junitxml=\S+\s*','',command)+' --fixtures -q'
                            f=raw_exec(sid,fixture_cmd,timeout=60)
                            save(case_dir/'fixtures.json',{'command':fixture_cmd,'exit_code':f.exit_code,'stdout':f.stdout,'stderr':f.stderr})
                    p=raw_exec(sid,'cd /workspace && python3 -s -c '+shlex.quote(PROBE),timeout=60)
                    save(case_dir/'sandbox_imports.json',{'exit_code':p.exit_code,'stdout':p.stdout,'stderr':p.stderr})
                    cmd=re.sub(r'--junitxml=\S+\s*','',command)+' --collect-only --trace-config'
                    c=raw_exec(sid,cmd,timeout=60)
                    collections.append({'exit_code':c.exit_code,'stdout':c.stdout,'stderr':c.stderr})
                    save(case_dir/'collection.json',collections)
                start=time.perf_counter();result=raw_exec(sid,command,timeout=timeout)
                logs.append({'command':command,'exit_code':result.exit_code,'duration_seconds':time.perf_counter()-start,'stdout':result.stdout,'stderr':result.stderr})
                save(case_dir/'commands.json',logs)
                return result
            manager.exec=exec_logged
            def install_checked(docker,sid,repo='',*,fast_path=True,config=None):
                original_install(docker,sid,repo,fast_path=fast_path,config=config)
                # Remedy only the proven FastAPI blockers. Other repository stacks remain unchanged.
                if repo!='fastapi/fastapi' or sid in fixed:return
                fixed.add(sid)
                p=raw_exec(sid,'cd /workspace && python3 -s -c '+shlex.quote(PROBE),timeout=60)
                before=json.loads(p.stdout.strip().splitlines()[-1]);save(case_dir/'imports_before_install.json',before)
                target=Path(before['purelib']).resolve()
                assert target.is_relative_to(docker.sandboxes[sid]['venv'].resolve()),'Install target outside sandbox venv'
                wheels=sorted((bundle/'dependency_wheels').glob('*.whl'))
                cmd=[sys.executable,'-m','pip','install','--no-index','--no-deps','--disable-pip-version-check','--no-compile','--upgrade','--target',str(target),*[str(p) for p in wheels]]
                p=subprocess.run(cmd,text=True,capture_output=True,timeout=180)
                installs.append({'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr,'command':cmd});save(case_dir/'dependency_install.json',installs)
                if p.returncode:raise RuntimeError('Offline sandbox install failed')
                p=raw_exec(sid,'cd /workspace && python3 -s -c '+shlex.quote(PROBE),timeout=60)
                after=json.loads(p.stdout.strip().splitlines()[-1]);save(case_dir/'imports_after_install.json',after)
                failed=[n for n in ['pytest','dirty_equals','inline_snapshot'] if not after['modules'][n]['ok']]
                if failed:raise RuntimeError('Post-install imports failed: '+', '.join(failed))
            verification.install_test_dependencies=install_checked
            handler=logging.FileHandler(case_dir/'harness.log',encoding='utf-8');logging.getLogger().addHandler(handler)
            started=time.perf_counter()
            try:
                config=EvalConfig(tasks_path=data_dir/'tasks.jsonl',snapshots_dir=data_dir/'snapshots',results_dir=case_dir/'harness',
                    submission_dir=case_dir,models=None,sandbox='subprocess',wheels_dir=data_dir/'wheels',timeout_seconds=120,verification_timeout_seconds=300,verbose=False)
                snap,base,delta=resolve_task_snapshot_paths(data_dir/'snapshots',tid,task.repo)
                result=await verification.verify_task(manager,config,task,snap,base_snapshot_path=base,patch_path=delta,agent_patch=patch,start_time=time.perf_counter())
                save(case_dir/'result.json',result.model_dump(mode='python'))
                text=result.test_output or '';(case_dir/'verification.txt').write_text(text,encoding='utf-8')
                row.update(resolved=bool(result.resolved),exit_code=result.test_exit_code,status='VERIFIED' if result.resolved else 'UNRESOLVED',
                    error=str(getattr(result,'error',None) or getattr(result,'error_message',None) or ''),
                    collection_exit_code=collections[-1]['exit_code'] if collections else None,
                    missing_modules=';'.join(sorted(set(re.findall(r"No module named ['\"]([^'\"]+)",text)))))
            except Exception as exc:
                row.update(resolved=False,exit_code=None,status='DIAGNOSTIC_ERROR',error=f'{type(exc).__name__}: {exc}')
                (case_dir/'exception.txt').write_text(traceback.format_exc(),encoding='utf-8')
            finally:
                verification.install_test_dependencies=original_install
                logging.getLogger().removeHandler(handler);handler.close()
                for sid in list(manager.sandboxes):await asyncio.to_thread(manager.stop,sid)
            row['duration_seconds']=round(time.perf_counter()-started,2)
            save(record,row);rows.append(row);export_reports(out,cases,rows);print(row,flush=True)
    finally:
        verification.install_test_dependencies=original_install
        export_reports(out,cases,rows)
    return rows
