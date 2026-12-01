"""Unit tests for the Three-Lever Screening Policy module."""

from __future__ import annotations

import copy
from dataclasses import fields
import unittest

from rest_em_dataset import diff_touches_package_source as rest_em_diff_touches_package_source
from three_lever_policy import (
    AttemptResult,
    LEVER1_PROMPT_ADDENDUM,
    LEVER1_PROMPT_MARKER,
    RETRY_HINT,
    append_retry_hint,
    apply_lever1_prompt,
    apply_lever1_sampling,
    diff_touches_package_source,
    select_best_attempt,
    should_trigger_retry,
    strip_scratch_diff_hunks,
)


PKG_DIFF_FASTAPI = (
    'diff --git a/fastapi/routing.py b/fastapi/routing.py\n'
    'index 1111111..2222222 100644\n'
    '--- a/fastapi/routing.py\n'
    '+++ b/fastapi/routing.py\n'
    '@@ -10,3 +10,3 @@ def solve():\n'
    '     x = 1\n'
    '-    return x\n'
    '+    return x + 1\n'
)

PKG_DIFF_RICH = (
    'diff --git a/rich/table.py b/rich/table.py\n'
    'index 3333333..4444444 100644\n'
    '--- a/rich/table.py\n'
    '+++ b/rich/table.py\n'
    '@@ -1,2 +1,2 @@\n'
    '-width = 0\n'
    '+width = 1\n'
)

SCRATCH_DIFF_REPRO = (
    'diff --git a/repro.py b/repro.py\n'
    'new file mode 100644\n'
    'index 0000000..aaaaaaa\n'
    '--- /dev/null\n'
    '+++ b/repro.py\n'
    '@@ -0,0 +1,2 @@\n'
    '+import fastapi\n'
    '+print("repro")\n'
)

SCRATCH_DIFF_REPRODUCE = (
    'diff --git a/reproduce_issue.py b/reproduce_issue.py\n'
    'new file mode 100644\n'
    'index 0000000..bbbbbbb\n'
    '--- /dev/null\n'
    '+++ b/reproduce_issue.py\n'
    '@@ -0,0 +1 @@\n'
    '+assert False\n'
)

SCRATCH_DIFF_DEBUG = (
    'diff --git a/debug_trace.py b/debug_trace.py\n'
    'new file mode 100644\n'
    '--- /dev/null\n'
    '+++ b/debug_trace.py\n'
    '@@ -0,0 +1 @@\n'
    '+print(123)\n'
)

SCRATCH_DIFF_TMP = (
    'diff --git a/tmp_verify.py b/tmp_verify.py\n'
    'new file mode 100644\n'
    '--- /dev/null\n'
    '+++ b/tmp_verify.py\n'
    '@@ -0,0 +1 @@\n'
    '+print("ok")\n'
)

PKG_DIFF_DEBUG_IN_PACKAGE = (
    'diff --git a/fastapi/debug.py b/fastapi/debug.py\n'
    '--- a/fastapi/debug.py\n'
    '+++ b/fastapi/debug.py\n'
    '@@ -1 +1 @@\n'
    '-FLAG = False\n'
    '+FLAG = True\n'
)

PKG_DIFF_SRC_HTTPX = (
    'diff --git a/src/httpx/repro_helper.py b/src/httpx/repro_helper.py\n'
    '--- a/src/httpx/repro_helper.py\n'
    '+++ b/src/httpx/repro_helper.py\n'
    '@@ -1 +1 @@\n'
    '-VAL = 1\n'
    '+VAL = 2\n'
)


def _make_attempt(
    *,
    attempt: int = 1,
    diff_text: str = PKG_DIFF_FASTAPI,
    cleaned_diff: str | None = None,
    source: str | None = 'submitted',
    tool_calls: int = 8,
    elapsed_seconds: float = 70.0,
    timed_out: bool = False,
    stop_reason: str = 'patch submitted',
    has_package_edit: bool | None = None,
) -> AttemptResult:
    cleaned = diff_text if cleaned_diff is None else cleaned_diff
    has_pkg = diff_touches_package_source(cleaned) if has_package_edit is None else has_package_edit
    return AttemptResult(
        attempt=attempt,
        diff_text=diff_text,
        cleaned_diff=cleaned,
        source=source,
        tool_calls=tool_calls,
        elapsed_seconds=elapsed_seconds,
        timed_out=timed_out,
        stop_reason=stop_reason,
        has_package_edit=has_pkg,
    )


class TestLever1ConfigAndPrompt(unittest.TestCase):
    def test_apply_lever1_sampling_defaults_and_non_mutation(self):
        original = {
            'temperature': 0.2,
            'top_p': 0.95,
            'max_output_tokens': 16384,
            'thinking_config': {
                'thinking_budget': 4096,
                'include_thoughts': True,
            },
        }
        snapshot = copy.deepcopy(original)

        updated = apply_lever1_sampling(original)
        self.assertEqual(original, snapshot)
        self.assertEqual(updated['max_output_tokens'], 4096)
        self.assertEqual(updated['thinking_config']['thinking_budget'], 1024)
        self.assertTrue(updated['thinking_config']['include_thoughts'])
        self.assertEqual(updated['seed'], 20261125)
        self.assertEqual(updated['temperature'], 0.2)
        self.assertEqual(updated['top_p'], 0.95)

    def test_apply_lever1_sampling_overrides_temperature_and_seed(self):
        base = {'temperature': 0.2, 'max_output_tokens': 16384}
        updated = apply_lever1_sampling(
            base,
            thinking_budget=1024,
            max_output_tokens=4096,
            seed=20261126,
            temperature=0.35,
        )
        self.assertEqual(updated['temperature'], 0.35)
        self.assertEqual(updated['seed'], 20261126)
        self.assertEqual(updated['thinking_config']['thinking_budget'], 1024)
        self.assertTrue(updated['thinking_config']['include_thoughts'])

    def test_apply_lever1_sampling_validation(self):
        with self.assertRaises(ValueError):
            apply_lever1_sampling({}, thinking_budget=4096, max_output_tokens=4096)
        with self.assertRaises(ValueError):
            apply_lever1_sampling({}, thinking_budget=-1, max_output_tokens=4096)
        with self.assertRaises(ValueError):
            apply_lever1_sampling({}, temperature=-0.1)
        with self.assertRaises(TypeError):
            apply_lever1_sampling('not-a-dict')  # type: ignore[arg-type]

    def test_apply_lever1_prompt_contents_and_idempotency(self):
        base = 'You are a software engineering agent.\n'
        once = apply_lever1_prompt(base)
        twice = apply_lever1_prompt(once)

        self.assertEqual(once, twice)
        self.assertIn(LEVER1_PROMPT_MARKER, once)
        self.assertIn('6-8', once)
        self.assertIn('fastapi/', once)
        self.assertIn('repro*.py', once)
        self.assertIn('reproduce*.py', once)
        self.assertIn('python3 -c', once)
        self.assertIn('/tmp/', once)
        self.assertIn('submit_patch', once)
        self.assertTrue(once.endswith('\n'))
        self.assertEqual(once.count(LEVER1_PROMPT_MARKER), 1)
        self.assertIn(LEVER1_PROMPT_ADDENDUM.strip(), once)

    def test_apply_lever1_prompt_handles_empty_base(self):
        prompt = apply_lever1_prompt('')
        self.assertEqual(prompt, apply_lever1_prompt(prompt))
        self.assertIn(LEVER1_PROMPT_MARKER, prompt)


class TestScratchHunkCleaner(unittest.TestCase):
    def test_strips_scratch_and_preserves_package_hunks(self):
        combined = SCRATCH_DIFF_REPRO + PKG_DIFF_FASTAPI + SCRATCH_DIFF_REPRODUCE
        cleaned = strip_scratch_diff_hunks(combined)
        self.assertEqual(cleaned, PKG_DIFF_FASTAPI)
        self.assertTrue(cleaned.endswith('\n'))

    def test_strips_debug_and_tmp_scratch_scripts(self):
        combined = PKG_DIFF_FASTAPI + SCRATCH_DIFF_DEBUG + PKG_DIFF_RICH + SCRATCH_DIFF_TMP
        cleaned = strip_scratch_diff_hunks(combined)
        self.assertEqual(cleaned, PKG_DIFF_FASTAPI + PKG_DIFF_RICH)
        self.assertTrue(cleaned.endswith('\n'))

    def test_returns_empty_on_scratch_only_or_blank(self):
        self.assertEqual(strip_scratch_diff_hunks(SCRATCH_DIFF_REPRO), '')
        self.assertEqual(strip_scratch_diff_hunks(SCRATCH_DIFF_REPRO + SCRATCH_DIFF_REPRODUCE), '')
        self.assertEqual(strip_scratch_diff_hunks(''), '')
        self.assertEqual(strip_scratch_diff_hunks('   \n\n  '), '')

    def test_preserves_similarly_named_files_inside_package_source_dirs(self):
        combined = PKG_DIFF_DEBUG_IN_PACKAGE + SCRATCH_DIFF_DEBUG + PKG_DIFF_SRC_HTTPX
        cleaned = strip_scratch_diff_hunks(combined)
        self.assertEqual(cleaned, PKG_DIFF_DEBUG_IN_PACKAGE + PKG_DIFF_SRC_HTTPX)

    def test_clean_package_diff_is_unchanged(self):
        self.assertEqual(strip_scratch_diff_hunks(PKG_DIFF_FASTAPI), PKG_DIFF_FASTAPI)

    def test_diff_touches_package_source_matches_rest_em_dataset(self):
        for diff in (
            '',
            SCRATCH_DIFF_REPRO,
            PKG_DIFF_FASTAPI,
            PKG_DIFF_RICH,
            PKG_DIFF_SRC_HTTPX,
            PKG_DIFF_FASTAPI + 'diff --git a/tests/test_app.py b/tests/test_app.py\n+++ b/tests/test_app.py\n+x\n',
        ):
            self.assertEqual(
                diff_touches_package_source(diff),
                rest_em_diff_touches_package_source(diff),
            )


class TestLever3RetryTrigger(unittest.TestCase):
    def test_no_retry_on_submitted_package_edit(self):
        a1 = _make_attempt(source='submitted', elapsed_seconds=60.0)
        trigger, reason, remaining = should_trigger_retry(a1)
        self.assertFalse(trigger)
        self.assertEqual(reason, 'attempt1_submitted_package_edit')
        self.assertEqual(remaining, 0.0)

    def test_retry_on_empty_when_budget_allows(self):
        a1 = _make_attempt(
            diff_text='',
            cleaned_diff='',
            source=None,
            elapsed_seconds=115.0,
            timed_out=True,
            stop_reason='session timeout',
            has_package_edit=False,
        )
        trigger, reason, remaining = should_trigger_retry(a1, total_budget_seconds=180.0, min_retry_seconds=35.0)
        self.assertTrue(trigger)
        self.assertEqual(reason, 'attempt1_empty')
        self.assertAlmostEqual(remaining, 65.0)

    def test_retry_on_scratch_only_non_package_diff(self):
        a1 = _make_attempt(
            diff_text='diff --git a/notes.txt b/notes.txt\n+++ b/notes.txt\n+note\n',
            cleaned_diff='diff --git a/notes.txt b/notes.txt\n+++ b/notes.txt\n+note\n',
            source='submitted',
            elapsed_seconds=80.0,
            has_package_edit=False,
        )
        trigger, reason, remaining = should_trigger_retry(a1)
        self.assertTrue(trigger)
        self.assertEqual(reason, 'attempt1_scratch_only')
        self.assertAlmostEqual(remaining, 100.0)

    def test_retry_on_unsubmitted_timeout_with_package_edit(self):
        a1 = _make_attempt(
            diff_text=PKG_DIFF_FASTAPI,
            cleaned_diff=PKG_DIFF_FASTAPI,
            source='recovered_at_deadline',
            elapsed_seconds=115.0,
            timed_out=True,
            stop_reason='session timeout',
            has_package_edit=True,
        )
        trigger, reason, remaining = should_trigger_retry(a1)
        self.assertTrue(trigger)
        self.assertEqual(reason, 'attempt1_unsubmitted_timeout')
        self.assertAlmostEqual(remaining, 65.0)

    def test_skip_retry_when_remaining_below_min_retry_seconds(self):
        a1 = _make_attempt(
            diff_text='',
            cleaned_diff='',
            source=None,
            elapsed_seconds=150.0,
            timed_out=True,
            has_package_edit=False,
        )
        trigger, reason, remaining = should_trigger_retry(a1, total_budget_seconds=180.0, min_retry_seconds=35.0)
        self.assertFalse(trigger)
        self.assertEqual(reason, 'insufficient_remaining_budget')
        self.assertAlmostEqual(remaining, 30.0)

    def test_retry_boundary_at_exact_min_retry_seconds_and_overrun(self):
        exact = _make_attempt(diff_text='', cleaned_diff='', source=None, elapsed_seconds=145.0, has_package_edit=False)
        trigger, reason, remaining = should_trigger_retry(exact, total_budget_seconds=180.0, min_retry_seconds=35.0)
        self.assertTrue(trigger)
        self.assertEqual(reason, 'attempt1_empty')
        self.assertAlmostEqual(remaining, 35.0)

        overrun = _make_attempt(diff_text='', cleaned_diff='', source=None, elapsed_seconds=192.0, has_package_edit=False)
        trigger2, reason2, remaining2 = should_trigger_retry(overrun, total_budget_seconds=180.0, min_retry_seconds=35.0)
        self.assertFalse(trigger2)
        self.assertEqual(reason2, 'insufficient_remaining_budget')
        self.assertEqual(remaining2, 0.0)

    def test_attempt_result_schema_is_leak_free(self):
        field_names = {f.name.lower() for f in fields(AttemptResult)}
        forbidden = {
            'held_out_resolved',
            'official_resolved',
            'reference_patch',
            'test_patch',
            'fail_to_pass',
            'pass_to_pass',
        }
        self.assertTrue(field_names.isdisjoint(forbidden))


class TestLever3Selection(unittest.TestCase):
    def test_single_attempt_returns_attempt1(self):
        a1 = _make_attempt(attempt=1)
        winner, reason = select_best_attempt(a1, None)
        self.assertIs(winner, a1)
        self.assertEqual(reason, 'single_attempt')

    def test_submitted_package_beats_recovered_package(self):
        a1_rec = _make_attempt(attempt=1, source='recovered_at_deadline', timed_out=True)
        a2_sub = _make_attempt(attempt=2, diff_text=PKG_DIFF_RICH, source='submitted')
        winner, reason = select_best_attempt(a1_rec, a2_sub)
        self.assertIs(winner, a2_sub)
        self.assertEqual(reason, 'attempt2_strictly_better')

        a1_sub = _make_attempt(attempt=1, source='submitted')
        a2_rec = _make_attempt(attempt=2, diff_text=PKG_DIFF_RICH, source='recovered_at_deadline')
        winner2, reason2 = select_best_attempt(a1_sub, a2_rec)
        self.assertIs(winner2, a1_sub)
        self.assertEqual(reason2, 'attempt1_strictly_better')

    def test_recovered_package_beats_non_package_and_empty(self):
        a1_empty = _make_attempt(attempt=1, diff_text='', cleaned_diff='', source=None, has_package_edit=False)
        a2_rec = _make_attempt(attempt=2, source='recovered_at_deadline', has_package_edit=True)
        winner, reason = select_best_attempt(a1_empty, a2_rec)
        self.assertIs(winner, a2_rec)
        self.assertEqual(reason, 'attempt2_strictly_better')

        a1_rec = _make_attempt(attempt=1, source='recovered_at_deadline', has_package_edit=True)
        a2_nonpkg = _make_attempt(
            attempt=2,
            diff_text='diff --git a/README.md b/README.md\n+++ b/README.md\n+hi\n',
            source='submitted',
            has_package_edit=False,
        )
        winner2, reason2 = select_best_attempt(a1_rec, a2_nonpkg)
        self.assertIs(winner2, a1_rec)
        self.assertEqual(reason2, 'attempt1_strictly_better')

    def test_ties_strictly_favor_attempt1(self):
        for source, has_pkg, diff in (
            ('submitted', True, PKG_DIFF_FASTAPI),
            ('recovered_at_deadline', True, PKG_DIFF_FASTAPI),
            (None, False, ''),
        ):
            a1 = _make_attempt(attempt=1, diff_text=diff, cleaned_diff=diff, source=source, has_package_edit=has_pkg)
            a2 = _make_attempt(attempt=2, diff_text=diff, cleaned_diff=diff, source=source, has_package_edit=has_pkg)
            winner, reason = select_best_attempt(a1, a2)
            self.assertIs(winner, a1)
            self.assertEqual(reason, 'tie_favor_attempt1')

    def test_append_retry_hint_is_idempotent(self):
        self.assertEqual(append_retry_hint(''), RETRY_HINT)
        self.assertEqual(append_retry_hint(None), RETRY_HINT)
        once = append_retry_hint('Check routing.py')
        self.assertIn('Check routing.py', once)
        self.assertIn(RETRY_HINT, once)
        self.assertEqual(append_retry_hint(once), once)


if __name__ == '__main__':
    unittest.main()
