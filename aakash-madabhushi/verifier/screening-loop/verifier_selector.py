"""Offline verifier selector and timed conditional retry policy.

Implements Run 3 (offline candidate scoring, selection, and ablation
evaluation) and Run 4 (timed conditional retry policy) with strict
anti-leakage enforcement, explicit failure taxonomy, and deterministic
tie-breaking in favor of the earliest usable candidate.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math


FORBIDDEN_SELECTOR_KEYS = frozenset({
    'held_out_resolved',
    'official_resolved',
    'official_test_exit_code',
    'reference_patch',
    'test_patch',
    'fail_to_pass',
    'pass_to_pass',
})

TARGETED_STATUSES = (
    'passed',
    'assertion_fail',
    'missing_test',
    'apply_fail',
    'runner_error',
    'timeout',
    'empty',
)

UNUSABLE_STATUSES = frozenset({'empty', 'apply_fail'})

DEFAULT_RETRY_TRIGGERS = (
    'empty',
    'apply_fail',
    'assertion_fail',
    'missing_test',
    'runner_error',
    'timeout',
)


class LeakageError(ValueError):
    """Raised when held-out evaluation or reference data enters selector inputs."""


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _walk_for_leakage(obj, path):
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_text = str(key)
            key_path = f'{path}.{key_text}' if path else key_text
            if key_text.strip().lower() in FORBIDDEN_SELECTOR_KEYS:
                raise LeakageError(
                    f'Forbidden held-out key in selector input: {key_path}'
                )
            _walk_for_leakage(value, key_path)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for index, item in enumerate(obj):
            item_path = f'{path}[{index}]'
            _walk_for_leakage(item, item_path)


def verify_no_leakage(candidate_dict):
    """Verify that no forbidden held-out or reference key appears in candidate_dict."""
    if not isinstance(candidate_dict, Mapping):
        raise TypeError('Candidate must be a mapping')
    _walk_for_leakage(candidate_dict, '')


def is_usable_candidate(candidate):
    """Return True iff the candidate has a non-empty, cleanly applicable patch."""
    verify_no_leakage(candidate)
    patch_sha = candidate.get('patch_sha256')
    apply_exit_code = candidate.get('apply_exit_code')
    status = candidate.get('targeted_status')
    return (
        isinstance(patch_sha, str)
        and bool(patch_sha.strip())
        and _is_int(apply_exit_code)
        and apply_exit_code == 0
        and status in TARGETED_STATUSES
        and status not in UNUSABLE_STATUSES
    )


def score_candidate(candidate):
    """Score a single candidate strictly from non-held-out targeted signals."""
    verify_no_leakage(candidate)

    candidate_id = candidate.get('candidate_id')
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError('Candidate requires a non-empty string candidate_id')

    attempt_index = candidate.get('attempt_index')
    if not _is_int(attempt_index) or attempt_index < 1:
        raise ValueError(
            f'{candidate_id}: attempt_index must be an integer >= 1'
        )

    status = candidate.get('targeted_status')
    if status not in TARGETED_STATUSES:
        raise ValueError(
            f'{candidate_id}: unknown targeted_status {status!r}'
        )

    tests_passed = candidate.get('tests_passed', 0)
    tests_total = candidate.get('tests_total', 0)
    if tests_passed is None:
        tests_passed = 0
    if tests_total is None:
        tests_total = 0
    if not _is_int(tests_passed) or tests_passed < 0:
        raise ValueError(
            f'{candidate_id}: tests_passed must be a non-negative integer'
        )
    if not _is_int(tests_total) or tests_total < 0:
        raise ValueError(
            f'{candidate_id}: tests_total must be a non-negative integer'
        )
    if tests_total > 0 and tests_passed > tests_total:
        raise ValueError(
            f'{candidate_id}: tests_passed ({tests_passed}) exceeds '
            f'tests_total ({tests_total})'
        )

    usable = is_usable_candidate(candidate)

    if not usable:
        tier = 0
        subscore = 0.0
    elif status == 'passed':
        tier = 3
        pass_rate = (tests_passed / tests_total) if tests_total > 0 else 1.0
        bonus = (
            0.5 * (tests_passed / (tests_passed + 1))
            if tests_passed > 0
            else 0.0
        )
        subscore = min(1.5, round((1.0 + bonus) * pass_rate, 12))
    elif status == 'assertion_fail':
        tier = 2
        subscore = round(tests_passed / tests_total, 12) if tests_total > 0 else 0.0
    else:
        # missing_test, runner_error, timeout on a usable patch
        tier = 1
        subscore = 0.0

    score_tuple = (tier, subscore)
    rank_key = (tier, subscore, -attempt_index)

    return {
        'candidate_id': candidate_id,
        'attempt_index': attempt_index,
        'targeted_status': status,
        'usable': usable,
        'tier': tier,
        'subscore': subscore,
        'score': score_tuple,
        'rank_key': rank_key,
    }


def select_candidate(candidates):
    """Deterministically select one candidate from an ordered attempt sequence."""
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        raise TypeError('candidates must be a non-empty sequence')
    if not candidates:
        raise ValueError('candidates must not be empty')

    scored = []
    seen_ids = set()
    prev_attempt = 0

    for index, candidate in enumerate(candidates):
        entry = score_candidate(candidate)
        candidate_id = entry['candidate_id']
        attempt_index = entry['attempt_index']

        if candidate_id in seen_ids:
            raise ValueError(f'Duplicate candidate_id: {candidate_id}')
        seen_ids.add(candidate_id)

        if index == 0 and attempt_index != 1:
            raise ValueError(
                f'First candidate must have attempt_index == 1 (got {attempt_index})'
            )
        if attempt_index <= prev_attempt:
            raise ValueError(
                f'attempt_index must be strictly increasing '
                f'(got {attempt_index} after {prev_attempt})'
            )
        prev_attempt = attempt_index
        scored.append(entry)

    usable = [entry for entry in scored if entry['usable']]
    passed = [entry for entry in usable if entry['targeted_status'] == 'passed']

    if passed:
        selected = max(passed, key=lambda entry: entry['rank_key'])
        selection_reason = 'targeted_pass'
    elif usable:
        selected = max(usable, key=lambda entry: entry['rank_key'])
        selection_reason = 'fallback_best_usable'
    else:
        selected = scored[0]
        selection_reason = 'no_usable_candidate_fallback_attempt_1'

    return {
        'selected_candidate_id': selected['candidate_id'],
        'selected_attempt_index': selected['attempt_index'],
        'selection_reason': selection_reason,
        'usable_count': len(usable),
        'passed_count': len(passed),
        'scores': {entry['candidate_id']: entry for entry in scored},
    }


def _validate_held_out_outcome(issue_id, candidate_id, outcome):
    if not isinstance(outcome, Mapping):
        raise ValueError(
            f'{issue_id}/{candidate_id}: held-out outcome must be a mapping'
        )
    resolved = outcome.get('resolved')
    if not isinstance(resolved, bool):
        raise ValueError(
            f'{issue_id}/{candidate_id}: held-out resolved must be a bool'
        )
    replay_seconds = outcome.get('replay_seconds')
    if not _is_finite_number(replay_seconds) or replay_seconds < 0:
        raise ValueError(
            f'{issue_id}/{candidate_id}: replay_seconds must be finite and >= 0'
        )
    failure_reason = outcome.get('failure_reason')
    if failure_reason is not None and not isinstance(failure_reason, str):
        raise ValueError(
            f'{issue_id}/{candidate_id}: failure_reason must be str or None'
        )
    return {
        'resolved': resolved,
        'replay_seconds': float(replay_seconds),
        'failure_reason': failure_reason,
    }


def evaluate_offline_pool(issues):
    """Evaluate attempt-1, selector, and any-candidate ceiling on a frozen pool."""
    if not isinstance(issues, Sequence) or isinstance(issues, (str, bytes)):
        raise TypeError('issues must be a non-empty sequence')
    if not issues:
        raise ValueError('issues must not be empty')

    seen_issue_ids = set()
    rows = []
    failure_counts = Counter()

    for issue in issues:
        if not isinstance(issue, Mapping):
            raise TypeError('Each issue record must be a mapping')

        issue_id = issue.get('issue_id')
        if not isinstance(issue_id, str) or not issue_id.strip():
            raise ValueError('Each issue requires a non-empty string issue_id')
        if issue_id in seen_issue_ids:
            raise ValueError(f'Duplicate issue_id: {issue_id}')
        seen_issue_ids.add(issue_id)

        snapshot_sha = issue.get('snapshot_sha')
        if not isinstance(snapshot_sha, str) or not snapshot_sha.strip():
            raise ValueError(f'{issue_id}: snapshot_sha must be a non-empty string')

        candidates = issue.get('candidates')
        selection = select_candidate(candidates)

        held_out_outcomes = issue.get('held_out_outcomes')
        if not isinstance(held_out_outcomes, Mapping):
            raise ValueError(f'{issue_id}: held_out_outcomes must be a mapping')

        generation_seconds = issue.get('generation_seconds', 0.0)
        if generation_seconds is None:
            generation_seconds = 0.0
        if not _is_finite_number(generation_seconds) or generation_seconds < 0:
            raise ValueError(
                f'{issue_id}: generation_seconds must be finite and >= 0'
            )

        validated_outcomes = {}
        candidate_ids = []
        for candidate in candidates:
            cid = candidate['candidate_id']
            candidate_ids.append(cid)
            if cid not in held_out_outcomes:
                raise ValueError(
                    f'{issue_id}: missing held_out_outcomes for candidate {cid}'
                )
            validated_outcomes[cid] = _validate_held_out_outcome(
                issue_id, cid, held_out_outcomes[cid]
            )

        first_cid = candidate_ids[0]
        selected_cid = selection['selected_candidate_id']
        first_passes = validated_outcomes[first_cid]['resolved']
        selected_passes = validated_outcomes[selected_cid]['resolved']
        any_passes = any(
            validated_outcomes[cid]['resolved'] for cid in candidate_ids
        )
        replay_seconds = sum(
            validated_outcomes[cid]['replay_seconds'] for cid in candidate_ids
        )

        if selected_passes:
            failure_reason = None
        else:
            failure_reason = (
                validated_outcomes[selected_cid]['failure_reason']
                or selection['scores'][selected_cid]['targeted_status']
            )
            failure_counts[failure_reason] += 1

        rows.append({
            'issue_id': issue_id,
            'snapshot_sha': snapshot_sha,
            'candidate_ids': candidate_ids,
            'first_passes': first_passes,
            'selected_passes': selected_passes,
            'any_passes': any_passes,
            'selected_candidate_id': selected_cid,
            'selection_reason': selection['selection_reason'],
            'replay_seconds': replay_seconds,
            'generation_seconds': float(generation_seconds),
            'failure_reason': failure_reason,
        })

    scheduled_issues = len(rows)
    first_solves = sum(row['first_passes'] for row in rows)
    selected_solves = sum(row['selected_passes'] for row in rows)
    any_solves = sum(row['any_passes'] for row in rows)
    paired_wins = sum(
        row['selected_passes'] and not row['first_passes'] for row in rows
    )
    paired_losses = sum(
        row['first_passes'] and not row['selected_passes'] for row in rows
    )

    return {
        'issues': rows,
        'summary': {
            'scheduled_issues': scheduled_issues,
            'first_solves': first_solves,
            'selected_solves': selected_solves,
            'any_solves': any_solves,
            'first_solve_rate': first_solves / scheduled_issues,
            'selected_solve_rate': selected_solves / scheduled_issues,
            'any_solve_rate': any_solves / scheduled_issues,
            'paired_wins': paired_wins,
            'paired_losses': paired_losses,
            'net_gain': paired_wins - paired_losses,
            'total_replay_seconds': sum(row['replay_seconds'] for row in rows),
            'total_generation_seconds': sum(
                row['generation_seconds'] for row in rows
            ),
            'failure_breakdown': dict(sorted(failure_counts.items())),
        },
    }


@dataclass(frozen=True)
class ConditionalRetryPolicy:
    """Timed conditional retry policy within a fixed per-issue budget."""

    total_budget_seconds: float
    max_attempts: int = 2
    min_retry_seconds: float = 45.0
    total_tool_calls: int = 20
    attempt1_tool_cap: int = 12
    retry_triggers: tuple[str, ...] = DEFAULT_RETRY_TRIGGERS

    def __post_init__(self):
        if not _is_finite_number(self.total_budget_seconds) or self.total_budget_seconds <= 0:
            raise ValueError('total_budget_seconds must be finite and > 0')
        if not _is_int(self.max_attempts) or self.max_attempts < 1:
            raise ValueError('max_attempts must be an integer >= 1')
        if not _is_finite_number(self.min_retry_seconds) or self.min_retry_seconds < 0:
            raise ValueError('min_retry_seconds must be finite and >= 0')
        if not _is_int(self.total_tool_calls) or self.total_tool_calls < 1:
            raise ValueError('total_tool_calls must be an integer >= 1')
        if (
            not _is_int(self.attempt1_tool_cap)
            or self.attempt1_tool_cap < 1
            or self.attempt1_tool_cap > self.total_tool_calls
        ):
            raise ValueError(
                'attempt1_tool_cap must be between 1 and total_tool_calls'
            )
        triggers = tuple(self.retry_triggers)
        for trigger in triggers:
            if trigger not in TARGETED_STATUSES or trigger == 'passed':
                raise ValueError(f'Invalid retry trigger: {trigger!r}')
        object.__setattr__(self, 'retry_triggers', triggers)

    def decide_next_action(self, attempts, elapsed_seconds):
        """Decide whether to stop (returning best patch) or launch another attempt."""
        if not _is_finite_number(elapsed_seconds) or elapsed_seconds < 0:
            raise ValueError('elapsed_seconds must be finite and >= 0')

        selection = select_candidate(attempts)
        raw_remaining = float(self.total_budget_seconds) - float(elapsed_seconds)
        clamped_remaining = max(0.0, raw_remaining)

        used_calls = 0
        for attempt in attempts:
            calls = attempt.get('tool_calls', 0)
            if calls is None:
                calls = 0
            if not _is_int(calls) or calls < 0:
                raise ValueError(
                    f"{attempt['candidate_id']}: tool_calls must be a non-negative integer"
                )
            used_calls += calls

        latest = attempts[-1]
        latest_score = selection['scores'][latest['candidate_id']]
        attempt1_score = selection['scores'][attempts[0]['candidate_id']]

        # Rule 1: Any usable targeted pass (attempt 1 or latest) ends the run.
        if (
            (attempt1_score['usable'] and attempt1_score['targeted_status'] == 'passed')
            or (latest_score['usable'] and latest_score['targeted_status'] == 'passed')
        ):
            return {
                'action': 'stop',
                'stop_reason': 'targeted_pass',
                'selected': selection,
                'attempts_completed': len(attempts),
                'elapsed_seconds': float(elapsed_seconds),
                'remaining_seconds': clamped_remaining,
            }

        # Rule 2: Respect max_attempts cap and return best usable patch.
        if len(attempts) >= self.max_attempts:
            return {
                'action': 'stop',
                'stop_reason': 'max_attempts_reached',
                'selected': selection,
                'attempts_completed': len(attempts),
                'elapsed_seconds': float(elapsed_seconds),
                'remaining_seconds': clamped_remaining,
            }

        # Rule 3: Stop if remaining time is insufficient for another attempt.
        if raw_remaining < self.min_retry_seconds:
            return {
                'action': 'stop',
                'stop_reason': 'insufficient_time_for_retry',
                'selected': selection,
                'attempts_completed': len(attempts),
                'elapsed_seconds': float(elapsed_seconds),
                'remaining_seconds': clamped_remaining,
            }

        # Rule 4: Trigger retry if latest attempt status is in retry_triggers.
        if latest['targeted_status'] in self.retry_triggers:
            return {
                'action': 'retry',
                'next_attempt_index': len(attempts) + 1,
                'remaining_seconds': raw_remaining,
                'remaining_tool_calls': max(1, self.total_tool_calls - used_calls),
                'trigger': latest['targeted_status'],
                'best_so_far': selection,
            }

        return {
            'action': 'stop',
            'stop_reason': 'no_retry_trigger',
            'selected': selection,
            'attempts_completed': len(attempts),
            'elapsed_seconds': float(elapsed_seconds),
            'remaining_seconds': clamped_remaining,
        }
