"""Analyze GRPO training telemetry and recommend one-variable hyperparameter adjustments."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean


DEFAULT_THRESHOLDS = {
    'min_mixed_ratio': 0.75,
    'low_unique_ratio': 0.60,
    'high_apply_fail_ratio': 0.50,
    'target_kl_low': 0.005,
    'target_kl_high': 0.04,
    'target_clip_low': 0.05,
    'target_clip_high': 0.25,
    'high_clip_fraction': 0.40,
    'grad_clip_ceiling': 0.5,
    'grad_saturation_ratio': 0.50,
    'multi_epoch_step_threshold': 20,
}


def analyze_training_evidence(
    evidence: dict,
    *,
    current_config: dict | None = None,
    thresholds: dict | None = None,
) -> dict:
    """Summarize GRPO rollout/optimization telemetry and produce gated tuning actions."""
    if not isinstance(evidence, dict) or not isinstance(evidence.get('groups'), list):
        raise ValueError('Training evidence must be a dict containing a groups list')

    cfg = {
        'learning_rate': 1e-5,
        'temperature': 1.0,
        'group_size': 4,
        'optimizer_steps': 2,
        'clip_range': 0.2,
        'clip_high': 0.28,
        'kl_coef': 0.0,
        'max_grad_norm': 0.5,
        'advantage_mode': 'dr_grpo',
    } | dict(current_config or {})
    limits = DEFAULT_THRESHOLDS | dict(thresholds or {})

    groups = evidence['groups']
    total_groups = len(groups)
    mixed_groups = 0
    zero_variance_groups = 0
    invalid_reward_groups = 0
    error_groups = 0

    total_rollouts = 0
    unique_total = 0
    cache_hits_total = 0
    apply_fail_count = 0
    solved_count = 0
    assertion_fail_count = 0
    runner_error_count = 0

    kl_values: list[float] = []
    clip_fractions: list[float] = []
    grad_norms: list[float] = []
    max_log_ratios: list[float] = []
    total_opt_steps = 0

    for group in groups:
        if group.get('status') == 'error':
            error_groups += 1
            continue
        rollouts = group.get('rollouts') or []
        steps = int(group.get('optimizer_steps') or 0)
        total_opt_steps += steps
        if steps > 0:
            mixed_groups += 1
        else:
            reason = group.get('skip_reason')
            if reason == 'zero_variance':
                zero_variance_groups += 1
            elif reason == 'invalid_reward':
                invalid_reward_groups += 1
            else:
                rewards = [r.get('reward') for r in rollouts]
                if None in rewards:
                    invalid_reward_groups += 1
                elif rollouts:
                    zero_variance_groups += 1

        total_rollouts += len(rollouts)
        if 'unique_completions' in group:
            unique_total += int(group['unique_completions'])
        else:
            unique_total += len({r.get('completion_sha256') for r in rollouts if r.get('completion_sha256')})
        cache_hits_total += int(group.get('cache_hits') or 0)

        for rollout in rollouts:
            label = rollout.get('label')
            if label == 'apply_fail':
                apply_fail_count += 1
            elif label == 'solved':
                solved_count += 1
            elif label == 'assertion_fail':
                assertion_fail_count += 1
            elif label == 'runner_error' or rollout.get('reward') is None:
                runner_error_count += 1

        for step in group.get('optimization') or []:
            if 'approx_kl' in step and isfinite(step['approx_kl']):
                kl_values.append(float(step['approx_kl']))
            if 'clip_fraction' in step and isfinite(step['clip_fraction']):
                clip_fractions.append(float(step['clip_fraction']))
            if 'gradient_norm' in step and isfinite(step['gradient_norm']):
                grad_norms.append(float(step['gradient_norm']))
            if 'max_abs_log_ratio' in step and isfinite(step['max_abs_log_ratio']):
                max_log_ratios.append(float(step['max_abs_log_ratio']))

    mixed_ratio = (mixed_groups / total_groups) if total_groups else 0.0
    unique_ratio = (unique_total / total_rollouts) if total_rollouts else 0.0
    apply_fail_ratio = (apply_fail_count / total_rollouts) if total_rollouts else 0.0
    grad_ceiling = float(cfg['max_grad_norm'])
    grad_sat_ratio = (
        sum(g >= grad_ceiling * 0.99 for g in grad_norms) / len(grad_norms)
        if grad_norms else 0.0
    )

    metrics = {
        'status': evidence.get('status'),
        'total_groups': total_groups,
        'mixed_groups': mixed_groups,
        'mixed_ratio': round(mixed_ratio, 4),
        'zero_variance_groups': zero_variance_groups,
        'invalid_reward_groups': invalid_reward_groups,
        'error_groups': error_groups,
        'total_rollouts': total_rollouts,
        'unique_ratio': round(unique_ratio, 4),
        'cache_hits': cache_hits_total,
        'solved_rollouts': solved_count,
        'assertion_fail_rollouts': assertion_fail_count,
        'apply_fail_rollouts': apply_fail_count,
        'apply_fail_ratio': round(apply_fail_ratio, 4),
        'runner_error_rollouts': runner_error_count,
        'total_optimizer_steps': total_opt_steps,
        'mean_approx_kl': round(mean(kl_values), 6) if kl_values else None,
        'max_approx_kl': round(max(kl_values), 6) if kl_values else None,
        'mean_clip_fraction': round(mean(clip_fractions), 4) if clip_fractions else None,
        'mean_grad_norm': round(mean(grad_norms), 4) if grad_norms else None,
        'grad_clip_saturation_ratio': round(grad_sat_ratio, 4) if grad_norms else None,
        'max_abs_log_ratio': round(max(max_log_ratios), 4) if max_log_ratios else None,
    }

    recommendations: list[dict] = []

    # Priority 1: Signal & reliability gates (fix before tuning LR/KL).
    if error_groups > 0 or invalid_reward_groups > 0:
        recommendations.append({
            'priority': 1,
            'parameter': 'verifier_reliability',
            'current': {'error_groups': error_groups, 'invalid_reward_groups': invalid_reward_groups},
            'suggested': 'Fix runner/sandbox errors before tuning optimizer hyperparameters',
            'reason': 'Invalid rollouts discard entire GRPO groups and waste GPU budget.',
        })

    if total_rollouts > 0 and apply_fail_ratio >= limits['high_apply_fail_ratio']:
        recommendations.append({
            'priority': 1,
            'parameter': 'temperature',
            'current': cfg['temperature'],
            'suggested': round(max(0.6, float(cfg['temperature']) - 0.2), 2),
            'reason': f'High apply_fail rate ({apply_fail_ratio:.0%}); lower sampling temperature or widen diff normalization.',
        })
    elif total_rollouts > 0 and unique_ratio < limits['low_unique_ratio'] and mixed_ratio < limits['min_mixed_ratio']:
        recommendations.append({
            'priority': 1,
            'parameter': 'temperature',
            'current': cfg['temperature'],
            'suggested': round(min(1.2, float(cfg['temperature']) + 0.15), 2),
            'reason': f'Low rollout diversity (unique_ratio={unique_ratio:.0%}, cache_hits={cache_hits_total}) with low mixed-group rate.',
        })

    if total_groups > 0 and mixed_ratio < limits['min_mixed_ratio']:
        recommendations.append({
            'priority': 1,
            'parameter': 'group_size_or_reward_shaping',
            'current': {'group_size': cfg['group_size'], 'advantage_mode': cfg['advantage_mode']},
            'suggested': {'group_size': max(6, int(cfg['group_size']) + 2), 'use_shaped_reward': True},
            'reason': f'Only {mixed_groups}/{total_groups} ({mixed_ratio:.0%}) groups produced gradient signal; increase G or enable shaped rewards.',
        })

    # Priority 2: Optimization step-size & trust-region health.
    if kl_values:
        mean_kl = mean(kl_values)
        if mean_kl > limits['target_kl_high'] or (clip_fractions and mean(clip_fractions) > limits['high_clip_fraction']):
            recommendations.append({
                'priority': 2,
                'parameter': 'learning_rate',
                'current': cfg['learning_rate'],
                'suggested': round(float(cfg['learning_rate']) * 0.5, 8),
                'reason': f'Policy drifting too fast (mean_approx_kl={mean_kl:.4f}, mean_clip_fraction={metrics["mean_clip_fraction"]}).',
            })
        elif mean_kl < limits['target_kl_low'] and (not clip_fractions or mean(clip_fractions) < limits['target_clip_low']):
            recommendations.append({
                'priority': 2,
                'parameter': 'learning_rate',
                'current': cfg['learning_rate'],
                'suggested': round(min(3e-5, float(cfg['learning_rate']) * 1.5), 8),
                'reason': f'Under-stepping (mean_approx_kl={mean_kl:.5f}, mean_clip_fraction={metrics["mean_clip_fraction"]}).',
            })

    if grad_norms and grad_sat_ratio >= limits['grad_saturation_ratio']:
        recommendations.append({
            'priority': 2,
            'parameter': 'max_grad_norm_or_lr',
            'current': {'max_grad_norm': cfg['max_grad_norm'], 'learning_rate': cfg['learning_rate']},
            'suggested': {'learning_rate': round(float(cfg['learning_rate']) * 0.5, 8)},
            'reason': f'Gradient clipping saturated on {grad_sat_ratio:.0%} of steps (mean_grad_norm={metrics["mean_grad_norm"]}).',
        })

    # Priority 3: Multi-epoch KL anchoring.
    if total_opt_steps >= limits['multi_epoch_step_threshold'] and float(cfg['kl_coef']) == 0.0:
        recommendations.append({
            'priority': 3,
            'parameter': 'kl_coef',
            'current': cfg['kl_coef'],
            'suggested': 0.02,
            'reason': f'Longer run ({total_opt_steps} optimizer steps) with kl_coef=0.0 risks forgetting base tool-use formatting.',
        })

    health = 'healthy'
    if not recommendations:
        recommendations.append({
            'priority': 3,
            'parameter': 'none',
            'current': cfg,
            'suggested': 'Keep current GRPO hyperparameters and evaluate adapter on the disjoint 24-task screening set.',
            'reason': 'Signal rate, KL divergence, clipping fraction, and gradient norms are all within target bands.',
        })
    elif any(item['priority'] == 1 for item in recommendations):
        health = 'signal_or_reliability_blocked'
    elif any(item['priority'] == 2 for item in recommendations):
        health = 'tune_step_size'

    return {
        'health': health,
        'metrics': metrics,
        'recommendations': sorted(recommendations, key=lambda r: r['priority']),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('training_json', type=Path, help='Path to grpo-training.json')
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--kl-coef', type=float, default=0.0)
    args = parser.parse_args(argv)
    evidence = json.loads(args.training_json.read_text(encoding='utf-8'))
    report = analyze_training_evidence(
        evidence,
        current_config={'learning_rate': args.lr, 'temperature': args.temperature, 'kl_coef': args.kl_coef},
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
