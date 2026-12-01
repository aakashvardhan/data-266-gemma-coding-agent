"""Compare the new candidate with the preserved latest Run-3 screening run."""


def compare_runs(baseline_rows, candidate_rows):
    baseline={r['instance_id']:r for r in baseline_rows}
    candidate={r['instance_id']:r for r in candidate_rows}
    assert len(baseline)==len(baseline_rows)==24
    assert len(candidate)==len(candidate_rows) and set(candidate)<=set(baseline)
    ids=list(baseline)
    def counts(rows):
        return {'completed_tasks':len(rows),'resolved':sum(r.get('resolved') is True for r in rows),
            'context_window_errors':sum('ContextWindowExceeded' in (r.get('agent_error') or '') for r in rows),
            'agent_timeouts':sum('session timeout' in (r.get('agent_error') or '') for r in rows),
            'empty_patches':sum(r.get('patch_chars')==0 for r in rows),
            'infrastructure_errors':sum(bool(r.get('infrastructure_error')) for r in rows),
            'evaluator_minutes':round(sum(r['duration_seconds'] for r in rows)/60,2)}
    shared=[tid for tid in ids if tid in candidate]
    gains=[tid for tid in shared if candidate[tid]['resolved'] and not baseline[tid]['resolved']]
    losses=[tid for tid in shared if baseline[tid]['resolved'] and not candidate[tid]['resolved']]
    complete=len(candidate)==24
    return {'complete_paired_comparison':complete,'baseline':counts(baseline_rows),
        'candidate':counts(candidate_rows),'gained_task_ids':gains,'lost_task_ids':losses,
        'net_resolved_gain_on_completed_pairs':len(gains)-len(losses),
        'not_run_ids':[tid for tid in ids if tid not in candidate],
        'per_task':[{'instance_id':tid,'baseline_resolved':baseline[tid]['resolved'],
                     'candidate_resolved':candidate[tid]['resolved'],
                     'baseline_patch_chars':baseline[tid]['patch_chars'],
                     'candidate_patch_chars':candidate[tid]['patch_chars']} for tid in shared],
        'next_step':'Do not submit automatically. Review gains and losses, technical failures, and a small fresh holdout before using the daily submission.'}
