"""Unit tests for the GRPO telemetry analyzer and hyperparameter tuner."""

from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from grpo_tuner import analyze_training_evidence


class GRPOTunerTest(unittest.TestCase):
    def _group(self, issue, labels, rewards, *, steps=2, kl=0.015, clip=0.12, grad=0.18,
               unique=4, cache_hits=0, skip_reason=None, status='ok'):
        return {
            'instance_id': issue,
            'status': status,
            'optimizer_steps': steps,
            'skip_reason': skip_reason,
            'unique_completions': unique,
            'cache_hits': cache_hits,
            'rollouts': [
                {'label': lbl, 'reward': rew, 'completion_sha256': f'{issue}-{i}'}
                for i, (lbl, rew) in enumerate(zip(labels, rewards, strict=True))
            ],
            'optimization': [
                {'loss': -0.02, 'gradient_norm': grad, 'clip_fraction': clip, 'approx_kl': kl, 'max_abs_log_ratio': 0.25}
                for _ in range(steps)
            ],
        }

    def test_healthy_run_reports_healthy_and_no_changes(self):
        evidence = {
            'status': 'trained',
            'groups': [
                self._group('g1', ['solved', 'assertion_fail', 'assertion_fail', 'apply_fail'], [1.0, 0.3, 0.2, 0.0]),
                self._group('g2', ['solved', 'assertion_fail', 'assertion_fail', 'assertion_fail'], [1.0, 0.25, 0.2, 0.15]),
                self._group('g3', ['assertion_fail', 'assertion_fail', 'apply_fail', 'solved'], [0.4, 0.2, 0.0, 1.0]),
                self._group('g4', ['assertion_fail', 'assertion_fail', 'assertion_fail', 'apply_fail'], [0.3, 0.2, 0.2, 0.0]),
            ],
        }
        report = analyze_training_evidence(evidence)
        self.assertEqual(report['health'], 'healthy')
        self.assertEqual(report['metrics']['mixed_ratio'], 1.0)
        self.assertEqual(report['recommendations'][0]['parameter'], 'none')

    def test_v3_all_apply_fail_recommends_lowering_temp_and_shaping(self):
        evidence = {
            'status': 'insufficient_verified_signal',
            'groups': [
                self._group(f'g{i}', ['apply_fail'] * 4, [0, 0, 0, 0], steps=0, skip_reason='zero_variance')
                for i in range(4)
            ],
        }
        report = analyze_training_evidence(evidence)
        self.assertEqual(report['health'], 'signal_or_reliability_blocked')
        params = [r['parameter'] for r in report['recommendations']]
        self.assertIn('temperature', params)
        self.assertIn('group_size_or_reward_shaping', params)

    def test_high_kl_and_grad_saturation_recommends_halving_lr(self):
        evidence = {
            'status': 'trained',
            'groups': [
                self._group(f'g{i}', ['solved', 'assertion_fail', 'assertion_fail', 'apply_fail'],
                            [1.0, 0.2, 0.15, 0.0], kl=0.09, clip=0.48, grad=0.55)
                for i in range(4)
            ],
        }
        report = analyze_training_evidence(evidence, current_config={'learning_rate': 2e-5})
        self.assertEqual(report['health'], 'tune_step_size')
        lr_recs = [r for r in report['recommendations'] if r['parameter'] == 'learning_rate']
        self.assertEqual(len(lr_recs), 1)
        self.assertAlmostEqual(lr_recs[0]['suggested'], 1e-5)

    def test_under_stepping_recommends_raising_lr(self):
        evidence = {
            'status': 'trained',
            'groups': [
                self._group(f'g{i}', ['solved', 'assertion_fail', 'assertion_fail', 'apply_fail'],
                            [1.0, 0.2, 0.15, 0.0], kl=0.0005, clip=0.0, grad=0.05)
                for i in range(4)
            ],
        }
        report = analyze_training_evidence(evidence, current_config={'learning_rate': 1e-5})
        self.assertEqual(report['health'], 'tune_step_size')
        lr_rec = next(r for r in report['recommendations'] if r['parameter'] == 'learning_rate')
        self.assertAlmostEqual(lr_rec['suggested'], 1.5e-5)

    def test_invalid_schema_raises_value_error(self):
        with self.assertRaises(ValueError):
            analyze_training_evidence({'not_groups': []})


if __name__ == '__main__':
    unittest.main()
