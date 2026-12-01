"""Unit tests for verifier_selector (Run 3 selector & Run 4 timed retry)."""

import math
from pathlib import Path
import sys
import unittest

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from verifier_selector import (
    ConditionalRetryPolicy,
    FORBIDDEN_SELECTOR_KEYS,
    LeakageError,
    TARGETED_STATUSES,
    evaluate_offline_pool,
    is_usable_candidate,
    score_candidate,
    select_candidate,
    verify_no_leakage,
)


def make_candidate(
    candidate_id='cand-1',
    attempt_index=1,
    targeted_status='passed',
    patch_sha256='a' * 64,
    apply_exit_code=0,
    tests_passed=0,
    tests_total=0,
    tool_calls=5,
    **extra,
):
    candidate = {
        'candidate_id': candidate_id,
        'attempt_index': attempt_index,
        'targeted_status': targeted_status,
        'patch_sha256': patch_sha256,
        'apply_exit_code': apply_exit_code,
        'tests_passed': tests_passed,
        'tests_total': tests_total,
        'tool_calls': tool_calls,
    }
    candidate.update(extra)
    return candidate


class LeakageGuardTest(unittest.TestCase):
    def test_top_level_forbidden_keys_raise_leakage_error(self):
        for key in FORBIDDEN_SELECTOR_KEYS:
            for variant in (key, key.upper(), key.title()):
                candidate = make_candidate(**{variant: True})
                with self.assertRaises(LeakageError):
                    verify_no_leakage(candidate)
                with self.assertRaises(LeakageError):
                    score_candidate(candidate)
                with self.assertRaises(LeakageError):
                    select_candidate([candidate])

    def test_nested_forbidden_keys_raise_leakage_error(self):
        nested_dict = make_candidate(
            metadata={'eval': {'Held_Out_Resolved': False}}
        )
        with self.assertRaises(LeakageError):
            verify_no_leakage(nested_dict)
        with self.assertRaises(LeakageError):
            select_candidate([nested_dict])

        nested_list = make_candidate(
            artifacts=[{'safe': 1}, {'nested': [{'reference_patch': 'diff'}]}]
        )
        with self.assertRaises(LeakageError):
            verify_no_leakage(nested_list)
        with self.assertRaises(LeakageError):
            score_candidate(nested_list)

    def test_clean_candidate_passes_leakage_check(self):
        candidate = make_candidate(
            metadata={'targeted_cmd': 'pytest tests/test_x.py', 'notes': ['ok']}
        )
        verify_no_leakage(candidate)
        self.assertTrue(is_usable_candidate(candidate))

    def test_non_mapping_rejected(self):
        with self.assertRaises(TypeError):
            verify_no_leakage(['not', 'a', 'dict'])


class ScoringAndSelectionTest(unittest.TestCase):
    def test_usability_and_tier_scoring(self):
        passed = score_candidate(make_candidate(
            candidate_id='p1', targeted_status='passed',
            tests_passed=3, tests_total=3,
        ))
        self.assertTrue(passed['usable'])
        self.assertEqual(passed['tier'], 3)
        self.assertGreater(passed['subscore'], 1.0)
        self.assertLessEqual(passed['subscore'], 1.5)

        passed_no_counts = score_candidate(make_candidate(
            candidate_id='p0', targeted_status='passed',
            tests_passed=0, tests_total=0,
        ))
        self.assertEqual(passed_no_counts['score'], (3, 1.0))

        af_high = score_candidate(make_candidate(
            candidate_id='af1', targeted_status='assertion_fail',
            tests_passed=3, tests_total=4,
        ))
        af_low = score_candidate(make_candidate(
            candidate_id='af2', targeted_status='assertion_fail',
            tests_passed=1, tests_total=4,
        ))
        self.assertEqual(af_high['score'], (2, 0.75))
        self.assertEqual(af_low['score'], (2, 0.25))

        for status in ('missing_test', 'runner_error', 'timeout'):
            s = score_candidate(make_candidate(
                candidate_id=f's-{status}', targeted_status=status,
            ))
            self.assertTrue(s['usable'])
            self.assertEqual(s['score'], (1, 0.0))

        empty = score_candidate(make_candidate(
            candidate_id='e1', targeted_status='empty',
            patch_sha256=None, apply_exit_code=None,
        ))
        apply_fail = score_candidate(make_candidate(
            candidate_id='a1', targeted_status='apply_fail',
            patch_sha256='b' * 64, apply_exit_code=1,
        ))
        self.assertFalse(empty['usable'])
        self.assertEqual(empty['score'], (0, 0.0))
        self.assertFalse(apply_fail['usable'])
        self.assertEqual(apply_fail['score'], (0, 0.0))

        # Status claims passed, but apply_exit_code != 0 -> unusable, tier 0
        bogus = score_candidate(make_candidate(
            candidate_id='bogus', targeted_status='passed',
            patch_sha256='c' * 64, apply_exit_code=1,
        ))
        self.assertFalse(bogus['usable'])
        self.assertEqual(bogus['score'], (0, 0.0))

        # Bool False must not be mistaken for apply_exit_code == 0
        bool_exit = make_candidate(
            candidate_id='bool-exit', targeted_status='passed',
            apply_exit_code=False,
        )
        self.assertFalse(is_usable_candidate(bool_exit))

    def test_tie_breaking_favors_earliest_usable_candidate_on_pass(self):
        candidates = [
            make_candidate('c1', attempt_index=1, targeted_status='passed',
                           tests_passed=2, tests_total=2),
            make_candidate('c2', attempt_index=2, targeted_status='passed',
                           tests_passed=2, tests_total=2),
            make_candidate('c3', attempt_index=3, targeted_status='passed',
                           tests_passed=2, tests_total=2),
        ]
        result = select_candidate(candidates)
        self.assertEqual(result['selected_candidate_id'], 'c1')
        self.assertEqual(result['selected_attempt_index'], 1)
        self.assertEqual(result['selection_reason'], 'targeted_pass')
        self.assertEqual(result['usable_count'], 3)
        self.assertEqual(result['passed_count'], 3)

    def test_tie_breaking_favors_earliest_usable_candidate_on_fallback(self):
        candidates = [
            make_candidate('c1', attempt_index=1, targeted_status='empty',
                           patch_sha256=None, apply_exit_code=None),
            make_candidate('c2', attempt_index=2, targeted_status='assertion_fail',
                           tests_passed=2, tests_total=4),
            make_candidate('c3', attempt_index=3, targeted_status='assertion_fail',
                           tests_passed=2, tests_total=4),
        ]
        result = select_candidate(candidates)
        self.assertEqual(result['selected_candidate_id'], 'c2')
        self.assertEqual(result['selected_attempt_index'], 2)
        self.assertEqual(result['selection_reason'], 'fallback_best_usable')
        self.assertEqual(result['usable_count'], 2)
        self.assertEqual(result['passed_count'], 0)

    def test_fallback_prefers_assertion_fail_over_tier1_statuses(self):
        candidates = [
            make_candidate('c1', attempt_index=1, targeted_status='missing_test'),
            make_candidate('c2', attempt_index=2, targeted_status='assertion_fail',
                           tests_passed=1, tests_total=5),
            make_candidate('c3', attempt_index=3, targeted_status='timeout'),
        ]
        result = select_candidate(candidates)
        self.assertEqual(result['selected_candidate_id'], 'c2')
        self.assertEqual(result['selection_reason'], 'fallback_best_usable')

    def test_attempt1_unusable_attempt2_passes_selects_attempt2(self):
        for bad_status, sha, exit_code in (
            ('empty', None, None),
            ('apply_fail', 'd' * 64, 1),
        ):
            candidates = [
                make_candidate('c1', attempt_index=1, targeted_status=bad_status,
                               patch_sha256=sha, apply_exit_code=exit_code),
                make_candidate('c2', attempt_index=2, targeted_status='passed',
                               tests_passed=1, tests_total=1),
            ]
            result = select_candidate(candidates)
            self.assertEqual(result['selected_candidate_id'], 'c2')
            self.assertEqual(result['selected_attempt_index'], 2)
            self.assertEqual(result['selection_reason'], 'targeted_pass')

    def test_all_unusable_falls_back_to_attempt1_control(self):
        candidates = [
            make_candidate('c1', attempt_index=1, targeted_status='empty',
                           patch_sha256=None, apply_exit_code=None),
            make_candidate('c2', attempt_index=2, targeted_status='apply_fail',
                           patch_sha256='e' * 64, apply_exit_code=1),
        ]
        result = select_candidate(candidates)
        self.assertEqual(result['selected_candidate_id'], 'c1')
        self.assertEqual(result['selected_attempt_index'], 1)
        self.assertEqual(
            result['selection_reason'], 'no_usable_candidate_fallback_attempt_1'
        )
        self.assertEqual(result['usable_count'], 0)
        self.assertEqual(result['passed_count'], 0)

    def test_validation_rejects_bad_candidate_lists(self):
        with self.assertRaises(ValueError):
            select_candidate([])
        with self.assertRaises(ValueError):
            select_candidate([make_candidate('c1', attempt_index=2)])
        with self.assertRaises(ValueError):
            select_candidate([
                make_candidate('c1', attempt_index=1),
                make_candidate('c1', attempt_index=2),
            ])
        with self.assertRaises(ValueError):
            select_candidate([
                make_candidate('c1', attempt_index=1),
                make_candidate('c2', attempt_index=1),
            ])
        with self.assertRaises(ValueError):
            select_candidate([
                make_candidate('c1', attempt_index=1, targeted_status='bogus'),
            ])
        with self.assertRaises(ValueError):
            score_candidate(make_candidate('c1', tests_passed=5, tests_total=2))


class OfflinePoolEvaluationTest(unittest.TestCase):
    def test_ablation_metrics_paired_accounting_and_invariants(self):
        issues = [
            # Issue 1: paired WIN (attempt 1 empty, attempt 2 passes targeted & held-out)
            {
                'issue_id': 'fastapi_15661',
                'snapshot_sha': '1' * 40,
                'generation_seconds': 140.0,
                'candidates': [
                    make_candidate('f1-a1', 1, 'empty', None, None),
                    make_candidate('f1-a2', 2, 'passed', 'a' * 64, 0, 2, 2),
                ],
                'held_out_outcomes': {
                    'f1-a1': {'resolved': False, 'failure_reason': 'empty', 'replay_seconds': 0.5},
                    'f1-a2': {'resolved': True, 'failure_reason': None, 'replay_seconds': 12.5},
                },
            },
            # Issue 2: paired LOSS (attempt 1 assertion_fail but actually resolves held-out;
            # attempt 2 passes weak targeted test but fails held-out)
            {
                'issue_id': 'fastapi_15588',
                'snapshot_sha': '2' * 40,
                'generation_seconds': 160.0,
                'candidates': [
                    make_candidate('f2-a1', 1, 'assertion_fail', 'b' * 64, 0, 1, 2),
                    make_candidate('f2-a2', 2, 'passed', 'c' * 64, 0, 1, 1),
                ],
                'held_out_outcomes': {
                    'f2-a1': {'resolved': True, 'failure_reason': None, 'replay_seconds': 10.0},
                    'f2-a2': {'resolved': False, 'failure_reason': 'assertion_fail', 'replay_seconds': 11.0},
                },
            },
            # Issue 3: paired WIN (attempt 1 apply_fail, attempt 2 passes)
            {
                'issue_id': 'django_10001',
                'snapshot_sha': '3' * 40,
                'generation_seconds': 120.0,
                'candidates': [
                    make_candidate('d1-a1', 1, 'apply_fail', 'd' * 64, 1),
                    make_candidate('d1-a2', 2, 'passed', 'e' * 64, 0, 3, 3),
                ],
                'held_out_outcomes': {
                    'd1-a1': {'resolved': False, 'failure_reason': 'apply_fail', 'replay_seconds': 1.0},
                    'd1-a2': {'resolved': True, 'failure_reason': None, 'replay_seconds': 15.0},
                },
            },
            # Issue 4: all fail (stays in denominator, recorded in failure_breakdown)
            {
                'issue_id': 'sympy_20002',
                'snapshot_sha': '4' * 40,
                'generation_seconds': 180.0,
                'candidates': [
                    make_candidate('s1-a1', 1, 'timeout', 'f' * 64, 0),
                    make_candidate('s1-a2', 2, 'empty', None, None),
                ],
                'held_out_outcomes': {
                    's1-a1': {'resolved': False, 'failure_reason': 'timeout', 'replay_seconds': 60.0},
                    's1-a2': {'resolved': False, 'failure_reason': 'empty', 'replay_seconds': 0.2},
                },
            },
        ]

        report = evaluate_offline_pool(issues)
        summary = report['summary']

        self.assertEqual(summary['scheduled_issues'], 4)
        self.assertEqual(len(report['issues']), 4)
        self.assertEqual(summary['first_solves'], 1)
        self.assertEqual(summary['selected_solves'], 2)
        self.assertEqual(summary['any_solves'], 3)
        self.assertGreaterEqual(
            summary['any_solves'],
            max(summary['first_solves'], summary['selected_solves']),
        )
        self.assertAlmostEqual(summary['first_solve_rate'], 0.25)
        self.assertAlmostEqual(summary['selected_solve_rate'], 0.50)
        self.assertAlmostEqual(summary['any_solve_rate'], 0.75)
        self.assertEqual(summary['paired_wins'], 2)
        self.assertEqual(summary['paired_losses'], 1)
        self.assertEqual(summary['net_gain'], 1)
        self.assertEqual(
            summary['selected_solves'] - summary['first_solves'],
            summary['net_gain'],
        )
        self.assertAlmostEqual(summary['total_replay_seconds'], 110.2)
        self.assertAlmostEqual(summary['total_generation_seconds'], 600.0)
        self.assertEqual(
            summary['failure_breakdown'],
            {'assertion_fail': 1, 'timeout': 1},
        )

        # Verify per-issue schema keys
        expected_keys = {
            'issue_id', 'snapshot_sha', 'candidate_ids', 'first_passes',
            'selected_passes', 'any_passes', 'selected_candidate_id',
            'selection_reason', 'replay_seconds', 'generation_seconds',
            'failure_reason',
        }
        for row in report['issues']:
            self.assertEqual(set(row.keys()), expected_keys)

    def test_offline_pool_rejects_invalid_inputs_and_leakage(self):
        with self.assertRaises(ValueError):
            evaluate_offline_pool([])

        base_issue = {
            'issue_id': 'issue_1',
            'snapshot_sha': 'a' * 40,
            'candidates': [make_candidate('c1', 1, 'passed')],
            'held_out_outcomes': {
                'c1': {'resolved': True, 'failure_reason': None, 'replay_seconds': 5.0},
            },
        }
        # Duplicate issue_id
        with self.assertRaises(ValueError):
            evaluate_offline_pool([base_issue, base_issue])

        # Missing held_out_outcomes for candidate
        missing_outcome = dict(base_issue, held_out_outcomes={})
        with self.assertRaises(ValueError):
            evaluate_offline_pool([missing_outcome])

        # Leakage inside candidates
        leaked = dict(
            base_issue,
            candidates=[make_candidate('c1', 1, 'passed', official_resolved=True)],
        )
        with self.assertRaises(LeakageError):
            evaluate_offline_pool([leaked])

        # Invalid replay_seconds
        bad_replay = dict(
            base_issue,
            held_out_outcomes={
                'c1': {'resolved': True, 'failure_reason': None, 'replay_seconds': -1.0},
            },
        )
        with self.assertRaises(ValueError):
            evaluate_offline_pool([bad_replay])


class ConditionalRetryPolicyTest(unittest.TestCase):
    def setUp(self):
        self.policy = ConditionalRetryPolicy(
            total_budget_seconds=180.0,
            max_attempts=2,
            min_retry_seconds=45.0,
            total_tool_calls=20,
            attempt1_tool_cap=12,
        )

    def test_stops_immediately_on_attempt1_targeted_pass(self):
        attempts = [
            make_candidate('a1', 1, 'passed', tests_passed=2, tests_total=2, tool_calls=6)
        ]
        decision = self.policy.decide_next_action(attempts, elapsed_seconds=40.0)
        self.assertEqual(decision['action'], 'stop')
        self.assertEqual(decision['stop_reason'], 'targeted_pass')
        self.assertEqual(decision['selected']['selected_candidate_id'], 'a1')

    def test_retries_on_all_default_triggers_when_time_allows(self):
        triggers = (
            'empty', 'apply_fail', 'assertion_fail',
            'missing_test', 'runner_error', 'timeout',
        )
        for status in triggers:
            sha = None if status == 'empty' else 'a' * 64
            exit_code = None if status == 'empty' else (1 if status == 'apply_fail' else 0)
            attempts = [
                make_candidate('a1', 1, status, sha, exit_code, tool_calls=9)
            ]
            decision = self.policy.decide_next_action(attempts, elapsed_seconds=70.0)
            self.assertEqual(decision['action'], 'retry', msg=f'Failed for {status}')
            self.assertEqual(decision['next_attempt_index'], 2)
            self.assertAlmostEqual(decision['remaining_seconds'], 110.0)
            self.assertEqual(decision['remaining_tool_calls'], 11)
            self.assertEqual(decision['trigger'], status)

    def test_refuses_retry_when_remaining_time_below_threshold(self):
        attempts = [
            make_candidate('a1', 1, 'assertion_fail', 'a' * 64, 0, 1, 2, tool_calls=10)
        ]
        decision = self.policy.decide_next_action(attempts, elapsed_seconds=140.0)
        self.assertEqual(decision['action'], 'stop')
        self.assertEqual(decision['stop_reason'], 'insufficient_time_for_retry')
        self.assertEqual(decision['selected']['selected_candidate_id'], 'a1')
        self.assertAlmostEqual(decision['remaining_seconds'], 40.0)

        # Past deadline clamps remaining_seconds to 0.0 and still preserves best patch
        over_deadline = self.policy.decide_next_action(attempts, elapsed_seconds=195.0)
        self.assertEqual(over_deadline['action'], 'stop')
        self.assertEqual(over_deadline['stop_reason'], 'insufficient_time_for_retry')
        self.assertEqual(over_deadline['remaining_seconds'], 0.0)
        self.assertEqual(over_deadline['selected']['selected_candidate_id'], 'a1')

    def test_respects_max_attempts_and_preserves_best_usable_patch(self):
        # Attempt 1 was usable assertion_fail; attempt 2 timed out empty -> preserve attempt 1
        attempts = [
            make_candidate('a1', 1, 'assertion_fail', 'a' * 64, 0, 2, 3, tool_calls=11),
            make_candidate('a2', 2, 'empty', None, None, tool_calls=9),
        ]
        decision = self.policy.decide_next_action(attempts, elapsed_seconds=110.0)
        self.assertEqual(decision['action'], 'stop')
        self.assertEqual(decision['stop_reason'], 'max_attempts_reached')
        self.assertEqual(decision['selected']['selected_candidate_id'], 'a1')

    def test_attempt2_targeted_pass_stops_with_targeted_pass(self):
        attempts = [
            make_candidate('a1', 1, 'empty', None, None, tool_calls=12),
            make_candidate('a2', 2, 'passed', 'b' * 64, 0, 2, 2, tool_calls=6),
        ]
        decision = self.policy.decide_next_action(attempts, elapsed_seconds=130.0)
        self.assertEqual(decision['action'], 'stop')
        self.assertEqual(decision['stop_reason'], 'targeted_pass')
        self.assertEqual(decision['selected']['selected_candidate_id'], 'a2')

    def test_remaining_tool_calls_floor_is_one(self):
        attempts = [
            make_candidate('a1', 1, 'assertion_fail', 'a' * 64, 0, tool_calls=25)
        ]
        decision = self.policy.decide_next_action(attempts, elapsed_seconds=60.0)
        self.assertEqual(decision['action'], 'retry')
        self.assertEqual(decision['remaining_tool_calls'], 1)

    def test_custom_retry_triggers_and_invalid_inputs(self):
        narrow = ConditionalRetryPolicy(
            total_budget_seconds=180.0,
            retry_triggers=('empty', 'apply_fail'),
        )
        attempts = [make_candidate('a1', 1, 'missing_test', 'a' * 64, 0)]
        decision = narrow.decide_next_action(attempts, elapsed_seconds=30.0)
        self.assertEqual(decision['action'], 'stop')
        self.assertEqual(decision['stop_reason'], 'no_retry_trigger')
        self.assertEqual(decision['selected']['selected_candidate_id'], 'a1')

        # Invalid elapsed_seconds
        for bad_elapsed in (-1.0, math.nan, math.inf, True):
            with self.assertRaises(ValueError):
                self.policy.decide_next_action(attempts, elapsed_seconds=bad_elapsed)

        # Invalid policy config
        with self.assertRaises(ValueError):
            ConditionalRetryPolicy(total_budget_seconds=0.0)
        with self.assertRaises(ValueError):
            ConditionalRetryPolicy(total_budget_seconds=180.0, retry_triggers=('passed',))
        with self.assertRaises(ValueError):
            ConditionalRetryPolicy(
                total_budget_seconds=180.0, total_tool_calls=10, attempt1_tool_cap=15
            )

        # Leakage inside retry attempts raises LeakageError
        leaked_attempts = [make_candidate('a1', 1, 'assertion_fail', test_patch='diff')]
        with self.assertRaises(LeakageError):
            self.policy.decide_next_action(leaked_attempts, elapsed_seconds=30.0)


if __name__ == '__main__':
    unittest.main()
