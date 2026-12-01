"""Local verification repairs, durable evaluation, and submission packaging.

These helpers are notebook-only. They are never included in submission.zip.
"""
import asyncio
import contextlib
import csv
import functools
import hashlib
import importlib.metadata
import inspect
import json
import logging
import re
import shlex
import shutil
import sys
import time
import tomllib
from pathlib import Path

from experiment_tools import fingerprint, prepare_run, write_json
from repair_support import prepare_environment, grading_command

KNOWN_UNCERTAIN = {'rich_3064', 'fastapi_15763'}
HEALTH_IDS = ['fastapi_14786','fastapi_14303','fastapi_14962','fastapi_15763',
              'requests_7502','requests_6592','requests_7315','requests_7309',
              'httpx_3672','rich_4070','rich_3296','rich_3064']


def check_inputs(bundle, data_dir):
    manifest=json.loads((bundle/'final_manifest.json').read_text())
    assert hashlib.sha256((data_dir/'tasks.jsonl').read_bytes()).hexdigest()==manifest['tasks_sha256'], 'Competition data changed'
    for name, digest in manifest['file_hashes'].items():
        assert hashlib.sha256((bundle/name).read_bytes()).hexdigest()==digest, f'Changed input: {name}'
    assert importlib.metadata.version('swegemma')=='0.2.11', 'Review updated harness before running'
    from swegemma.harness import verification
    assert hashlib.sha256(inspect.getsource(verification).encode()).hexdigest()==manifest['verification_source_sha256'], 'Verification implementation changed'
    return manifest


def environment_profile(task, workspace, *, async_auto=False):
    case={'condition':'repaired_local', 'grading_variant':'unchanged'}
    if task.repo=='fastapi/fastapi':
        case.update(wheel_set='fastapi',source_package='fastapi',required_imports=['pytest','dirty_equals','inline_snapshot','pytest_asyncio'])
        if async_auto:case['grading_variant']='async_auto_configuration_trial'
    elif task.repo=='psf/requests':
        declarations='\n'.join(p.read_text(errors='replace') for p in
            [workspace/'setup.py',workspace/'pyproject.toml'] if p.is_file())
        case.update(wheel_set='requests_old' if 'pytest-httpbin==2.0.0' in declarations else 'requests_new',
            source_package='requests',required_imports=['pytest_httpbin','httpbin'])
    elif task.repo=='encode/httpx':
        case.update(source_package='httpx')
    elif task.repo=='Textualize/rich' or task.repo.lower().endswith('/rich'):
        metadata=tomllib.loads((workspace/'pyproject.toml').read_text())
        version=metadata.get('tool',{}).get('poetry',{}).get('version')
        if not version:raise RuntimeError('Cannot identify Rich snapshot version; inspect before selecting dependencies')
        case.update(wheel_set='rich_older' if int(version.split('.')[0])<14 else 'rich_current',
            isolate_host=True,source_package='rich',required_imports=['pytest','pygments'])
    else:
        raise RuntimeError(f'Unreviewed public repository: {task.repo}')
    return case


@contextlib.contextmanager
def patched_verifier(bundle, evidence_root, *, async_auto=False):
    """Wrap Phase 2 only; generation code/configuration is untouched."""
    import swegemma.evaluate as evaluate_module
    from swegemma.harness import verification
    original=verification.verify_task
    original_evaluate=evaluate_module.verify_task

    @functools.wraps(original)
    async def repaired(docker, config, task, snapshot_path, **kwargs):
        out=Path(evidence_root)/task.instance_id
        out.mkdir(parents=True,exist_ok=True)
        raw=docker.exec
        inspected=set()
        def execute(sid,command,*,timeout=None):
            if '-m pytest ' in command and sid not in inspected:
                inspected.add(sid)
                case=environment_profile(task,docker.sandboxes[sid]['workspace'],async_auto=async_auto)
                write_json(out/'profile.json',case)
                prepare_environment(docker,sid,case,bundle,out,raw,write_json)
                actual=grading_command(command,case)
                write_json(out/'grading_command.json',{'official_command':command,'executed_command':actual,
                    'grading_variant':case['grading_variant']})
                command=actual
            return raw(sid,command,timeout=timeout)
        docker.exec=execute
        try:return await original(docker,config,task,snapshot_path,**kwargs)
        finally:docker.exec=raw
    verification.verify_task=repaired
    evaluate_module.verify_task=repaired
    try:yield repaired
    finally:
        verification.verify_task=original
        evaluate_module.verify_task=original_evaluate


async def health_check(data_dir,bundle,out,tasks):
    """Reference-only checks before starting vLLM. Reference patches stay here."""
    from swegemma.config import EvalConfig
    from swegemma.sandbox import SubprocessManager
    from swegemma.deduplication import resolve_task_snapshot_paths
    by_id={t.instance_id:t for t in tasks}
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for tid in HEALTH_IDS:
        record=out/tid/'result.json'
        if record.exists():
            rows.append(json.loads(record.read_text()));continue
        task=by_id[tid]
        manager=SubprocessManager(timeout_seconds=120,system_site_packages=True)
        config=EvalConfig(tasks_path=data_dir/'tasks.jsonl',snapshots_dir=data_dir/'snapshots',results_dir=out/tid/'harness',
            submission_dir=out,models=None,sandbox='subprocess',wheels_dir=data_dir/'wheels',
            timeout_seconds=120,verification_timeout_seconds=300)
        try:
            with patched_verifier(bundle,out/'environment') as verify:
                snap,base,delta=resolve_task_snapshot_paths(data_dir/'snapshots',tid,task.repo)
                result=await verify(manager,config,task,snap,base_snapshot_path=base,patch_path=delta,agent_patch=task.patch,start_time=time.perf_counter())
            row={'instance_id':tid,'resolved':bool(result.resolved),'exit_code':result.test_exit_code,
                 'expected_unreliable':tid in KNOWN_UNCERTAIN,'error':getattr(result,'error',None)}
            write_json(record,row)
            (record.parent/'verification.txt').write_text(result.test_output or '',encoding='utf-8')
        finally:
            for sid in list(manager.sandboxes):await asyncio.to_thread(manager.stop,sid)
        rows.append(row);write_json(out/'summary.json',rows)
        print('Reference control:',row,flush=True)
    unexpected=[r['instance_id'] for r in rows if not r['resolved'] and not r['expected_unreliable']]
    assert not unexpected, f'Unexpected failed reference controls {unexpected}. Download evidence and inspect before GPU inference.'
    return rows


def export_final_reports(run_dir, rows, expected_ids, health):
    fields=['instance_id','repo','resolved','duration_seconds','patch_chars','agent_error','infrastructure_error',
            'test_exit_code','tool_calls','local_verification_uncertain']
    with (run_dir/'task_metrics.csv').open('w',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    write_json(run_dir/'task_metrics.json',rows)
    failed_controls={r['instance_id'] for r in health if not r['resolved']}
    uncertain=[r['instance_id'] for r in rows if r.get('local_verification_uncertain')]
    summary={'expected_tasks':len(expected_ids),'completed_tasks':len(rows),'complete':len(rows)==len(expected_ids),
        'local_repaired_resolved':sum(r.get('resolved') is True for r in rows),
        'empty_patches':sum(r.get('patch_chars')==0 for r in rows),
        'infrastructure_error_ids':[r['instance_id'] for r in rows if r.get('infrastructure_error')],
        'known_failed_reference_controls':sorted(failed_controls),'uncertain_task_ids':uncertain,
        'not_run_ids':[tid for tid in expected_ids if tid not in {r['instance_id'] for r in rows}],
        'note':'Public local evaluation with notebook-only Phase-2 repairs; not a Kaggle score. Standard grading flags retained. Async auto results, when present, are separate.'}
    write_json(run_dir/'summary.json',summary)
    return summary


async def evaluate_all(evaluator,tasks,run_dir,bundle,identity,health,*,session_deadline):
    """Serial full-public evaluation; persist after every task and stop before deadline."""
    prepare_run(tasks,run_dir,identity)
    ids=[t.instance_id for t in tasks];rows=[]
    failed_controls={r['instance_id'] for r in health if not r['resolved']}
    try:
        for index,task in enumerate(tasks,1):
            task_dir=run_dir/'tasks'/task.instance_id
            record=task_dir/'metrics.json'
            if record.exists():
                rows.append(json.loads(record.read_text()));continue
            # Reserve more than the session budget + verification cap for one task.
            if time.monotonic()+12*60>session_deadline:
                print('Stopping at a task boundary to preserve outputs; resume the remaining tasks.',flush=True);break
            task_dir.mkdir(parents=True,exist_ok=True)
            print(f'[{index}/{len(tasks)}] {task.instance_id}',flush=True)
            row={'instance_id':task.instance_id,'repo':task.repo,'resolved':False,'patch_chars':None,
                'agent_error':None,'infrastructure_error':None,'test_exit_code':None,'tool_calls':None,
                'local_verification_uncertain':task.instance_id in failed_controls}
            started=time.perf_counter()
            handler=logging.FileHandler(task_dir/'evaluation.log',encoding='utf-8')
            logging.getLogger().addHandler(handler)
            try:
                with patched_verifier(bundle,run_dir/'environment'):
                    result=await evaluator.evaluate_task(task,task_index=index,total_tasks=len(tasks))
                patch=result.agent_patch or ''
                (task_dir/'agent.patch').write_text(patch,encoding='utf-8')
                (task_dir/'verification.txt').write_text(result.test_output or '',encoding='utf-8')
                write_json(task_dir/'harness_result.json',result.model_dump(mode='python'))
                row.update(resolved=bool(result.resolved),patch_chars=len(patch),agent_error=result.error,
                    test_exit_code=result.test_exit_code,tool_calls=getattr(result,'tool_calls',None))
                if not result.resolved and (result.test_exit_code in (2,3,4,5) or
                    re.search(r'ModuleNotFoundError|INTERNALERROR',result.test_output or '')):
                    row['local_verification_uncertain']=True
            except Exception as exc:
                import traceback
                row['infrastructure_error']=f'{type(exc).__name__}: {exc}'
                row['local_verification_uncertain']=True
                (task_dir/'exception.txt').write_text(traceback.format_exc(),encoding='utf-8')
            finally:
                logging.getLogger().removeHandler(handler);handler.close()
                for sid in list(evaluator.docker.sandboxes):await asyncio.to_thread(evaluator.docker.stop,sid)
            row['duration_seconds']=round(time.perf_counter()-started,3)
            write_json(record,row);rows.append(row)
            export_final_reports(run_dir,rows,ids,health)
            print(row,flush=True)
            if len(rows)>=3 and all(r.get('infrastructure_error') for r in rows[-3:]):
                raise RuntimeError('Three consecutive infrastructure errors; preserve checkpoints and inspect before resuming.')
    finally:export_final_reports(run_dir,rows,ids,health)
    return rows


def package_submission(agent_dir,destination,limits):
    import os
    import zipfile
    from adk_submission import validate_directory
    from swegemma.config import ALLOWED_SUBMISSION_EXTENSIONS,MAX_SUBMISSION_SIZE_BYTES
    for root,dirs,files in os.walk(agent_dir,followlinks=False):
        assert not any((Path(root)/n).is_symlink() for n in dirs+files)
    validate_directory(agent_dir,limits=limits)
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(agent_dir.rglob('*')):
            if p.is_file():archive.write(p,p.relative_to(agent_dir).as_posix())
    with zipfile.ZipFile(destination) as archive:
        assert 'agent.yaml' in archive.namelist()
        assert sum(i.file_size for i in archive.infolist())<=MAX_SUBMISSION_SIZE_BYTES
        assert all(i.is_dir() or Path(i.filename).suffix.lower() in ALLOWED_SUBMISSION_EXTENSIONS for i in archive.infolist())
        assert all(not i.filename.startswith(('repair_','dependency_','final_')) for i in archive.infolist())
    return hashlib.sha256(destination.read_bytes()).hexdigest()
