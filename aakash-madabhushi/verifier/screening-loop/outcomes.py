"""Normalize screening outcomes and compare runs in frozen task order."""

from collections import Counter
from math import ceil
from statistics import mean


LABELS = ('solved', 'assertion_fail', 'runner_error', 'apply_fail', 'empty')
PATCH_SOURCES = {'submitted', 'recovered_at_deadline'}


def task_outcome(generation, replay):
    issue = generation['instance_id']
    source = generation['source']
    if generation['patch_sha256'] is None:
        if source is not None or replay is not None:
            raise ValueError(f'{issue}: empty generation has patch evidence')
        return generation | {'label': 'empty'}

    if source not in PATCH_SOURCES:
        raise ValueError(f'{issue}: missing or invalid patch source')
    if replay is None or replay['instance_id'] != issue:
        raise ValueError(f'{issue}: missing candidate replay')
    if replay['diff_sha256'] != generation['patch_sha256']:
        raise ValueError(f'{issue}: replay did not use the frozen diff')
    apply_status = replay.get('strict_apply_exit_code')
    if apply_status is None:
        raise ValueError(f'{issue}: replay stopped before checking applicability')

    if apply_status != 0:
        label = 'apply_fail'
    elif (replay['phase'] != 'pytest' or replay.get('import_probe_exit_code') != 0
          or replay.get('dependency_exit_code', 0) != 0):
        raise ValueError(f'{issue}: repair replay setup before comparing ({replay["phase"]})')
    elif replay['resolved']:
        label = 'solved'
    else:
        junit = replay.get('junit') or {}
        completed_assertions = (
            replay['test_exit_code'] == 1 and junit.get('failures', 0) > 0
            and junit.get('errors', 0) == 0
        )
        label = 'assertion_fail' if completed_assertions else 'runner_error'
    return generation | {
        'label': label,
        'total_seconds': generation['total_seconds'] + replay['total_seconds'],
        'test_exit_code': replay['test_exit_code'],
    }


def summarize(frozen_ids, rows):
    if [row['instance_id'] for row in rows] != frozen_ids or not frozen_ids:
        raise ValueError('Run does not match the frozen task order')
    if len(frozen_ids) != len(set(frozen_ids)):
        raise ValueError('Frozen task order contains duplicate IDs')
    counts = Counter(row['label'] for row in rows)
    if counts.keys() - set(LABELS):
        raise ValueError('Run contains an unknown outcome')
    times = sorted(row['total_seconds'] for row in rows)
    return {label: counts[label] for label in LABELS} | {
        'solved_submitted_only': sum(
            row['label'] == 'solved' and row['source'] == 'submitted' for row in rows
        ),
        'applicable': sum(counts[label] for label in ('solved', 'assertion_fail', 'runner_error')),
        'recovered': sum(row['source'] == 'recovered_at_deadline' for row in rows),
        'mean_seconds': mean(times),
        'p90_seconds': times[ceil(0.9 * len(times)) - 1],
    }


def compare(frozen_ids, best, candidate):
    before = summarize(frozen_ids, best)
    after = summarize(frozen_ids, candidate)
    wins = []
    losses = []
    for original, new in zip(best, candidate, strict=True):
        if (original['label'] == 'solved') == (new['label'] == 'solved'):
            continue
        (wins if new['label'] == 'solved' else losses).append(new['instance_id'])
    net = len(wins) - len(losses)
    return {
        'wins': wins, 'losses': losses, 'net': net,
        'kept': net >= 2 and after['runner_error'] <= before['runner_error'],
    }
