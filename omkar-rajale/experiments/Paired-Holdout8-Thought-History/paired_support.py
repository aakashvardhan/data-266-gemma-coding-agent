"""Quota-conscious paired holdout, using the existing unchanged evaluator helpers."""
import asyncio
import csv
import hashlib
import json
import logging
import time
import traceback
from pathlib import Path


def make_schedule(task_ids):
    jobs=[]
    for index,tid in enumerate(task_ids):
        arms=['A_run3','B_no_thoughts'] if index%2==0 else ['B_no_thoughts','A_run3']
        jobs.extend({'instance_id':tid,'arm':arm,'task_index':index+1} for arm in arms)
    return jobs


def compare_pairs(task_ids, rows, health):
    keyed={(r['arm'],r['instance_id']):r for r in rows}
    assert len(keyed)==len(rows)
    assert all(r['arm'] in ['A_run3','B_no_thoughts'] and r['instance_id'] in task_ids for r in rows)
    controls={r['instance_id']:r for r in health}
    pairs=[]
    def counts(selected):
        return {'completed_evaluations':len(selected),'resolved':sum(r.get('resolved') is True for r in selected),
            'context_errors':sum('ContextWindowExceeded' in (r.get('agent_error') or '') for r in selected),
            'timeouts':sum('session timeout' in (r.get('agent_error') or '') for r in selected),
            'empty_patches':sum(r.get('patch_chars')==0 for r in selected),
            'infrastructure_errors':sum(bool(r.get('infrastructure_error')) for r in selected),
            'evaluator_minutes':round(sum(r['duration_seconds'] for r in selected)/60,2)}
    for tid in task_ids:
        a=keyed.get(('A_run3',tid));b=keyed.get(('B_no_thoughts',tid))
        pairs.append({'instance_id':tid,'complete':a is not None and b is not None,
            'reference_resolved':controls.get(tid,{}).get('resolved'),
            'A_resolved':a['resolved'] if a else None,'B_resolved':b['resolved'] if b else None,
            'A_infrastructure_error':a.get('infrastructure_error') if a else None,
            'B_infrastructure_error':b.get('infrastructure_error') if b else None})
    comparable=[p for p in pairs if p['complete'] and p['reference_resolved'] is True
                and not p['A_infrastructure_error'] and not p['B_infrastructure_error']]
    gained=[p['instance_id'] for p in comparable if p['B_resolved'] and not p['A_resolved']]
    lost=[p['instance_id'] for p in comparable if p['A_resolved'] and not p['B_resolved']]
    return {'expected_tasks_per_arm':len(task_ids),'expected_agent_evaluations':2*len(task_ids),
        'completed_agent_evaluations':len(rows),'complete':len(rows)==2*len(task_ids),
        'complete_pairs':sum(p['complete'] for p in pairs),'reference_supported_pairs':len(comparable),
        'A_run3':counts([r for r in rows if r['arm']=='A_run3']),
        'B_no_thoughts':counts([r for r in rows if r['arm']=='B_no_thoughts']),
        'candidate_gained_ids':gained,'candidate_lost_ids':lost,'candidate_net_gain':len(gained)-len(lost),
        'pairs':pairs,'decision':'Review paired gains/losses, reference health and remaining errors before spending the daily submission. No automatic submission or guaranteed score improvement.'}


def export_pair_reports(out,task_ids,health):
    from experiment_tools import write_json
    rows=[]
    for arm in ['A_run3','B_no_thoughts']:
        for tid in task_ids:
            record=out/'arms'/arm/'tasks'/tid/'metrics.json'
            if record.exists():rows.append(json.loads(record.read_text()))
    summary=compare_pairs(task_ids,rows,health)
    write_json(out/'task_metrics.json',rows);write_json(out/'paired_summary.json',summary)
    with (out/'paired_tasks.csv').open('w',newline='',encoding='utf-8') as stream:
        fields=list(summary['pairs'][0]) if summary['pairs'] else ['instance_id']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(summary['pairs'])
    return summary


async def check_holdout_references(data_dir,bundle,out,tasks):
    """Check the frozen eight controls, without changing IDs after seeing results."""
    from experiment_tools import write_json
    from final_support import patched_verifier
    from swegemma.config import EvalConfig
    from swegemma.sandbox import SubprocessManager
    from swegemma.deduplication import resolve_task_snapshot_paths
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for task in tasks:
        tid=task.instance_id;case=out/tid;case.mkdir(exist_ok=True)
        record=case/'metrics.json'
        if record.exists():rows.append(json.loads(record.read_text()));continue
        manager=SubprocessManager(timeout_seconds=120,system_site_packages=True)
        config=EvalConfig(tasks_path=data_dir/'tasks.jsonl',snapshots_dir=data_dir/'snapshots',
            results_dir=case/'harness',submission_dir=case,models=None,sandbox='subprocess',
            wheels_dir=data_dir/'wheels',timeout_seconds=120,verification_timeout_seconds=300)
        row={'instance_id':tid,'resolved':False,'exit_code':None,'error':None}
        try:
            snap,base,delta=resolve_task_snapshot_paths(data_dir/'snapshots',tid,task.repo)
            with patched_verifier(bundle,out/'environment') as verify:
                result=await verify(manager,config,task,snap,base_snapshot_path=base,patch_path=delta,
                    agent_patch=task.patch,start_time=time.perf_counter())
            row.update(resolved=bool(result.resolved),exit_code=result.test_exit_code,error=result.error)
            (case/'verification.txt').write_text(result.test_output or '',encoding='utf-8')
        except Exception as exc:
            row['error']=f'{type(exc).__name__}: {exc}'
            (case/'exception.txt').write_text(traceback.format_exc(),encoding='utf-8')
        finally:
            for sid in list(manager.sandboxes):await asyncio.to_thread(manager.stop,sid)
        rows.append(row);write_json(record,row);write_json(out/'summary.json',rows)
        print('Frozen holdout reference:',row,flush=True)
    write_json(out/'summary.json',rows)
    return rows


async def run_paired(evaluators,tasks,bundle,out,identity,health,*,session_deadline):
    from experiment_tools import write_json,prepare_run
    from final_support import patched_verifier
    prepare_run(tasks,out,identity)
    by_id={t.instance_id:t for t in tasks};ids=list(by_id)
    jobs=make_schedule(ids)
    job_manifest={'fingerprint':identity,'jobs':jobs}
    manifest_path=out/'paired_manifest.json'
    if manifest_path.exists():assert json.loads(manifest_path.read_text())==job_manifest,'Resume schedule mismatch'
    else:write_json(manifest_path,job_manifest)
    assert len(health)==len(tasks) and all(r['resolved'] for r in health),'Resolve failed reference checks before loading/using the model'
    consecutive_errors=0
    try:
        for index,job in enumerate(jobs,1):
            arm=job['arm'];tid=job['instance_id'];task=by_id[tid]
            task_dir=out/'arms'/arm/'tasks'/tid;record=task_dir/'metrics.json'
            if record.exists():
                print(f'[{index}/{len(jobs)}] retained {arm}/{tid}',flush=True);continue
            if time.monotonic()+12*60>session_deadline:
                print('Soft deadline approaching; preserving partial pairs for resume.',flush=True);break
            evaluator=evaluators[arm]
            task_dir.mkdir(parents=True,exist_ok=True)
            print(f'[{index}/{len(jobs)}] {arm}/{tid}',flush=True)
            row={'arm':arm,'instance_id':tid,'repo':task.repo,'resolved':False,'patch_chars':None,
                'test_exit_code':None,'agent_error':None,'infrastructure_error':None,'tool_calls':None}
            started=time.perf_counter()
            handler=logging.FileHandler(task_dir/'evaluation.log',encoding='utf-8')
            logging.getLogger().addHandler(handler)
            try:
                with patched_verifier(bundle,out/'arms'/arm/'environment'):
                    result=await evaluator.evaluate_task(task,task_index=job['task_index'],total_tasks=len(tasks))
                patch=result.agent_patch or ''
                (task_dir/'agent.patch').write_text(patch,encoding='utf-8')
                (task_dir/'verification.txt').write_text(result.test_output or '',encoding='utf-8')
                write_json(task_dir/'harness_result.json',result.model_dump(mode='python'))
                row.update(resolved=bool(result.resolved),patch_chars=len(patch),test_exit_code=result.test_exit_code,
                    agent_error=result.error,tool_calls=getattr(result,'tool_calls',None))
            except Exception as exc:
                row['infrastructure_error']=f'{type(exc).__name__}: {exc}'
                (task_dir/'exception.txt').write_text(traceback.format_exc(),encoding='utf-8')
            finally:
                logging.getLogger().removeHandler(handler);handler.close()
                for sid in list(evaluator.docker.sandboxes):await asyncio.to_thread(evaluator.docker.stop,sid)
            row['duration_seconds']=round(time.perf_counter()-started,3)
            write_json(record,row);export_pair_reports(out,ids,health);print(row,flush=True)
            consecutive_errors=consecutive_errors+1 if row['infrastructure_error'] else 0
            if consecutive_errors>=3:raise RuntimeError('Three consecutive infrastructure exceptions; inspect saved evidence before resuming')
    finally:summary=export_pair_reports(out,ids,health)
    return summary
