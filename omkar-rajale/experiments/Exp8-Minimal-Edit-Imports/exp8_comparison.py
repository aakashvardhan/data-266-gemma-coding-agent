"""Replay the existing Exp8 patches without loading a model, then compare outcomes."""
import asyncio
import json
import time
import traceback
from pathlib import Path


async def replay_exp8(data_dir,bundle,extension,out,tasks):
    from experiment_tools import write_json
    from final_support import patched_verifier
    from swegemma.config import EvalConfig
    from swegemma.sandbox import SubprocessManager
    from swegemma.deduplication import resolve_task_snapshot_paths
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for index,task in enumerate(tasks,1):
        case=out/task.instance_id;record=case/'metrics.json'
        if record.exists():rows.append(json.loads(record.read_text()));continue
        case.mkdir(parents=True,exist_ok=True)
        patch=(extension/'saved_exp8_patches'/f'{task.instance_id}.patch').read_text(encoding='utf-8')
        row={'instance_id':task.instance_id,'repo':task.repo,'resolved':False,'patch_chars':len(patch),
            'test_exit_code':None,'infrastructure_error':None}
        if not patch.strip():
            row.update(status='NO_PATCH',test_exit_code=-1,duration_seconds=0)
            write_json(record,row);rows.append(row);continue
        manager=SubprocessManager(timeout_seconds=30,system_site_packages=True)
        config=EvalConfig(tasks_path=data_dir/'tasks.jsonl',snapshots_dir=data_dir/'snapshots',
            results_dir=case/'harness',submission_dir=case,models=None,sandbox='subprocess',
            wheels_dir=data_dir/'wheels',timeout_seconds=30,verification_timeout_seconds=300)
        started=time.perf_counter()
        try:
            snap,base,delta=resolve_task_snapshot_paths(data_dir/'snapshots',task.instance_id,task.repo)
            with patched_verifier(bundle,out/'environment') as verify:
                result=await verify(manager,config,task,snap,base_snapshot_path=base,patch_path=delta,
                    agent_patch=patch,start_time=time.perf_counter())
            row.update(resolved=bool(result.resolved),test_exit_code=result.test_exit_code,status='VERIFIED' if result.resolved else 'UNRESOLVED')
            (case/'verification.txt').write_text(result.test_output or '',encoding='utf-8')
        except Exception as exc:
            row.update(infrastructure_error=f'{type(exc).__name__}: {exc}',status='DIAGNOSTIC_ERROR')
            (case/'exception.txt').write_text(traceback.format_exc(),encoding='utf-8')
        finally:
            for sid in list(manager.sandboxes):await asyncio.to_thread(manager.stop,sid)
        row['duration_seconds']=round(time.perf_counter()-started,3)
        write_json(record,row);rows.append(row)
        print(f'[{index}/{len(tasks)}] CPU replay of saved Exp8 patch:',row,flush=True)
    write_json(out/'metrics.json',rows)
    summary={'tasks':len(rows),'resolved':sum(r['resolved'] for r in rows),'model_loaded':False,
        'duration_seconds':sum(r['duration_seconds'] for r in rows),
        'infrastructure_error_ids':[r['instance_id'] for r in rows if r['infrastructure_error']]}
    write_json(out/'summary.json',summary)
    assert not summary['infrastructure_error_ids'],'Fix baseline replay infrastructure issues before GPU inference'
    return rows


def compare_exp8(baseline,candidate,original_summary):
    a={r['instance_id']:r for r in baseline};b={r['instance_id']:r for r in candidate}
    assert len(a)==len(baseline)==24 and len(b)==len(candidate) and set(b)<=set(a)
    shared=[tid for tid in a if tid in b]
    return {'complete':len(b)==24,'baseline_replayed_resolved':sum(r['resolved'] for r in baseline),
        'baseline_original_local_resolved':original_summary['resolved_tasks'],
        'baseline_reported_kaggle_score':0.15,'candidate_resolved':sum(r['resolved'] for r in candidate),
        'candidate_nonempty_resolved':sum(r['resolved'] and (r.get('patch_chars') or 0)>0 for r in candidate),
        'candidate_empty_patch_pass_ids':[r['instance_id'] for r in candidate if r['resolved'] and not r.get('patch_chars')],
        'gained_ids':[tid for tid in shared if b[tid]['resolved'] and not a[tid]['resolved']],
        'lost_ids':[tid for tid in shared if a[tid]['resolved'] and not b[tid]['resolved']],
        'nonempty_gained_ids':[tid for tid in shared if b[tid]['resolved'] and (b[tid].get('patch_chars') or 0)>0 and not a[tid]['resolved']],
        'candidate_context_errors':sum('ContextWindowExceeded' in (r.get('agent_error') or '') for r in candidate),
        'candidate_timeouts':sum('session timeout' in (r.get('agent_error') or '') for r in candidate),
        'candidate_empty_patches':sum(r.get('patch_chars')==0 for r in candidate),
        'candidate_infrastructure_errors':[r['instance_id'] for r in candidate if r.get('infrastructure_error')],
        'candidate_evaluator_minutes':round(sum(r['duration_seconds'] for r in candidate)/60,2),
        'baseline_replay_minutes':round(sum(r['duration_seconds'] for r in baseline)/60,2),
        'baseline_original_generation_timeouts':original_summary['agent_timeout_tasks'],
        'baseline_original_empty_patches':original_summary['empty_patch_tasks'],
        'note':'Correctness comparison uses saved Exp8 patches replayed under the candidate verifier. Replay-only minutes are NOT comparable to full candidate evaluation time. Same 24 development tasks; no new Kaggle score. Review before submission.'}
