"""Error-handling and invariant tests for outcomes, jail cleanup, and GPU ledger checks."""

import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _load_jail_manager():
    if 'jail_manager' in sys.modules:
        return sys.modules['jail_manager']
    stubs = {}
    if 'swegemma' not in sys.modules:
        sg = ModuleType('swegemma')
        sg.SwegemmaContext = object
        sg_h = ModuleType('swegemma.harness')
        sg_cs = ModuleType('swegemma.harness.container_setup')
        sg_cs.ContainerSetupError = type('ContainerSetupError', (RuntimeError,), {})
        sg_sb = ModuleType('swegemma.sandbox')
        sg_sb_base = ModuleType('swegemma.sandbox.base')
        sg_sb_base.ExecResult = dict
        stubs = {
            'swegemma': sg,
            'swegemma.harness': sg_h,
            'swegemma.harness.container_setup': sg_cs,
            'swegemma.sandbox': sg_sb,
            'swegemma.sandbox.base': sg_sb_base,
        }
    with patch.dict(sys.modules, stubs):
        import jail_manager as jm
        return jm


import jail_smoke
from outcomes import compare, summarize, task_outcome
from record_run import log_gpu_spend, stop_reason


class OutcomesInvariantTest(unittest.TestCase):
    def _gen(self, issue='task_1', *, patch_sha='a' * 64, source='submitted', seconds=10.0):
        return {
            'instance_id': issue,
            'patch_sha256': patch_sha,
            'source': source,
            'total_seconds': seconds,
        }

    def _replay(self, issue='task_1', *, diff_sha='a' * 64, apply_code=0, phase='pytest',
                import_code=0, dep_code=0, resolved=True, exit_code=0, junit=None, seconds=2.0):
        return {
            'instance_id': issue,
            'diff_sha256': diff_sha,
            'strict_apply_exit_code': apply_code,
            'phase': phase,
            'import_probe_exit_code': import_code,
            'dependency_exit_code': dep_code,
            'resolved': resolved,
            'test_exit_code': exit_code,
            'junit': junit if junit is not None else {'tests': 3, 'failures': 0, 'errors': 0, 'skipped': 0},
            'total_seconds': seconds,
        }

    def test_task_outcome_taxonomy_and_guards(self):
        # Empty patch
        empty = task_outcome(self._gen(patch_sha=None, source=None), None)
        self.assertEqual(empty['label'], 'empty')
        # Empty patch with stray replay must raise
        with self.assertRaisesRegex(ValueError, 'empty generation has patch evidence'):
            task_outcome(self._gen(patch_sha=None, source=None), self._replay())
        # Hash mismatch must raise
        with self.assertRaisesRegex(ValueError, 'frozen diff'):
            task_outcome(self._gen(patch_sha='a' * 64), self._replay(diff_sha='b' * 64))
        # Missing strict apply exit code must raise
        with self.assertRaisesRegex(ValueError, 'checking applicability'):
            task_outcome(self._gen(), self._replay(apply_code=None))
        # Apply fail
        af = task_outcome(self._gen(), self._replay(apply_code=1, resolved=False, exit_code=1))
        self.assertEqual(af['label'], 'apply_fail')
        # Setup error before pytest must raise so evaluator is repaired
        with self.assertRaisesRegex(ValueError, 'repair replay setup'):
            task_outcome(self._gen(), self._replay(phase='import probe', import_code=1, resolved=False))
        # Assertion fail vs runner error (errors > 0)
        asfail = task_outcome(
            self._gen(),
            self._replay(resolved=False, exit_code=1, junit={'tests': 4, 'failures': 2, 'errors': 0, 'skipped': 0}),
        )
        self.assertEqual(asfail['label'], 'assertion_fail')
        rerr = task_outcome(
            self._gen(),
            self._replay(resolved=False, exit_code=2, junit={'tests': 4, 'failures': 0, 'errors': 1, 'skipped': 0}),
        )
        self.assertEqual(rerr['label'], 'runner_error')
        # Solved combines generation + replay seconds
        solved = task_outcome(self._gen(seconds=12.5), self._replay(seconds=3.5))
        self.assertEqual(solved['label'], 'solved')
        self.assertAlmostEqual(solved['total_seconds'], 16.0)

    def test_summarize_and_compare_keep_rule(self):
        ids = ['t1', 't2', 't3']
        best = [
            {'instance_id': 't1', 'label': 'solved', 'source': 'submitted', 'total_seconds': 10.0},
            {'instance_id': 't2', 'label': 'assertion_fail', 'source': 'recovered_at_deadline', 'total_seconds': 20.0},
            {'instance_id': 't3', 'label': 'empty', 'source': None, 'total_seconds': 30.0},
        ]
        cand_good = [
            {'instance_id': 't1', 'label': 'solved', 'source': 'submitted', 'total_seconds': 10.0},
            {'instance_id': 't2', 'label': 'solved', 'source': 'submitted', 'total_seconds': 15.0},
            {'instance_id': 't3', 'label': 'solved', 'source': 'recovered_at_deadline', 'total_seconds': 25.0},
        ]
        stats = summarize(ids, best)
        self.assertEqual(stats['solved'], 1)
        self.assertEqual(stats['solved_submitted_only'], 1)
        self.assertEqual(stats['applicable'], 2)
        self.assertEqual(stats['recovered'], 1)
        self.assertAlmostEqual(stats['mean_seconds'], 20.0)
        self.assertAlmostEqual(stats['p90_seconds'], 30.0)

        verdict = compare(ids, best, cand_good)
        self.assertEqual(verdict['wins'], ['t2', 't3'])
        self.assertEqual(verdict['losses'], [])
        self.assertEqual(verdict['net'], 2)
        self.assertTrue(verdict['kept'])

        # Higher runner_error blocks keep even with +2 net solves
        cand_more_err = [
            {'instance_id': 't1', 'label': 'runner_error', 'source': 'submitted', 'total_seconds': 10.0},
            {'instance_id': 't2', 'label': 'solved', 'source': 'submitted', 'total_seconds': 10.0},
            {'instance_id': 't3', 'label': 'solved', 'source': 'submitted', 'total_seconds': 10.0},
        ]
        self.assertFalse(compare(ids, best, cand_more_err)['kept'])

        # Reject duplicate or reordered IDs
        with self.assertRaises(ValueError):
            summarize(['t1', 't1'], best[:2])
        with self.assertRaises(ValueError):
            summarize(['t2', 't1', 't3'], best)


class JailErrorHandlingTest(unittest.TestCase):
    def test_cleanup_all_continues_across_individual_failures(self):
        jail_manager = _load_jail_manager()
        with TemporaryDirectory() as tmp:
            runtime = Path(tmp) / 'runtime'
            runtime.mkdir()
            manager = jail_manager.SubprocessManager(runtime)
            dir_a = Path(tmp) / 'sb-a'
            dir_b = Path(tmp) / 'sb-b'
            dir_a.mkdir()
            dir_b.mkdir()
            manager._sessions = {'a': (dir_a, 60000), 'b': (dir_b, 60001)}

            real_rmtree = jail_manager.shutil.rmtree

            def flaky_rmtree(path, *args, **kwargs):
                if Path(path) == dir_a:
                    raise PermissionError('simulated busy dir')
                return real_rmtree(path, *args, **kwargs)

            with patch.object(jail_manager.shutil, 'rmtree', side_effect=flaky_rmtree):
                with self.assertRaisesRegex(RuntimeError, 'Failed to clean up sandbox'):
                    manager.cleanup_all()
            # Even though 'a' failed, 'b' must still be cleaned up and sessions drained.
            self.assertFalse(dir_b.exists())
            self.assertEqual(manager._sessions, {})

    def test_jail_smoke_passes_file_limit_argument_to_launcher(self):
        source = Path(jail_smoke.__file__).read_text(encoding='utf-8')
        self.assertIn('COMMAND_FILE_LIMIT', source)
        self.assertIn('str(COMMAND_FILE_LIMIT)', source)


class LedgerAndBudgetTest(unittest.TestCase):
    def test_log_gpu_spend_supports_float_tolerance_and_colab_ids(self):
        with TemporaryDirectory() as tmp:
            spend = Path(tmp) / 'gpu-spend.json'
            log_gpu_spend(spend, '374535975', 6459.89458682)
            # Idempotent within floating-point tolerance
            log_gpu_spend(spend, '374535975', 6459.8945868201)
            # Colab session IDs accepted
            log_gpu_spend(spend, 'colab:data266-screening-a100-probe', 15.0)
            data = json.loads(spend.read_text(encoding='utf-8'))
            self.assertEqual(len(data), 2)
            # Conflicting duration still rejected
            with self.assertRaisesRegex(ValueError, 'different GPU duration'):
                log_gpu_spend(spend, '374535975', 7000.0)
            # Invalid IDs or non-finite values rejected
            for bad_id in ('', 'abc', '0123', 'colab:bad space'):
                with self.assertRaises(ValueError):
                    log_gpu_spend(spend, bad_id, 10.0)
            for bad_secs in (0.0, -5.0, math.nan, math.inf):
                with self.assertRaises(ValueError):
                    log_gpu_spend(spend, '12345', bad_secs)

    def test_stop_reason_enforces_cap_iterations_and_consecutive_rejections(self):
        control = {'gpu_seconds': 3600.0, 'decision': None}
        rej = {'gpu_seconds': 3600.0, 'decision': {'kept': False}}
        kept = {'gpu_seconds': 3600.0, 'decision': {'kept': True}}

        self.assertIsNone(stop_reason([control], cap_hours=20.0, holdout_reserve_hours=6.0, next_screening_hours=5.0))
        self.assertEqual(
            stop_reason([control], cap_hours=10.0, holdout_reserve_hours=6.0, next_screening_hours=5.0),
            'GPU-hour cap',
        )
        self.assertEqual(
            stop_reason([control, rej, rej, rej], cap_hours=50.0),
            'three consecutive iterations without a kept change',
        )
        self.assertEqual(
            stop_reason([control, kept, kept, kept, kept, kept, kept], cap_hours=50.0),
            'six screening iterations',
        )
        with self.assertRaises(ValueError):
            stop_reason([control], cap_hours=0.0)


if __name__ == '__main__':
    unittest.main()
