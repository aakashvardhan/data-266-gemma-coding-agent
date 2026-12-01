"""Reproducible mechanistic forensics for Pilot v5 GRPO adapter and Control v2 vs GRPO Screening v1.

Reads only raw artifacts (safetensors weights, grpo-training.json, raw proposals,
and paired diffs, ATIF traces, pytest verification.log, and junit.xml).
"""

from __future__ import annotations

import argparse
from collections import Counter
import difflib
import json
import math
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np
from safetensors.torch import load_file
from scipy.stats import binomtest
import torch


DEFAULT_PILOT_DIR = Path('/tmp/data266-grpo-pilot-v5/results/training')
DEFAULT_CTRL_GEN = Path('/tmp/data266-screening-control-v2-output/results')
DEFAULT_CTRL_SCORE = Path('/tmp/data266-screening-score-v1/results')
DEFAULT_GRPO_GEN = Path('/tmp/data266-grpo-screening-v1/results')
DEFAULT_GRPO_SCORE = Path('/tmp/data266-grpo-screening-v1-score/results')


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson score interval (lo, hi) for k successes out of n trials."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from discordant counts b (0->1) and c (1->0)."""
    n_disc = b + c
    if n_disc == 0:
        return 1.0
    return float(binomtest(min(b, c), n=n_disc, p=0.5, alternative='two-sided').pvalue)


def analyze_adapter_weights(pilot_dir: Path) -> dict:
    """Quantify layer-wise ||B @ A||_F and singular-value spectra across all 60 layers."""
    adapter_dir = pilot_dir / 'adapter'
    cfg = json.loads((adapter_dir / 'adapter_config.json').read_text(encoding='utf-8'))
    alpha = float(cfg['lora_alpha'])
    rank = int(cfg['r'])
    scale = alpha / rank

    weights = load_file(str(adapter_dir / 'adapter_model.safetensors'))
    ckpt_path = pilot_dir / 'checkpoint-adapter' / 'adapter_model.safetensors'
    ckpt_identical = False
    if ckpt_path.is_file():
        ckpt_weights = load_file(str(ckpt_path))
        ckpt_identical = (
            set(ckpt_weights) == set(weights)
            and all(torch.equal(weights[k], ckpt_weights[k]) for k in weights)
        )

    rows = []
    for layer in range(60):
        for proj in ('q_proj', 'o_proj'):
            prefix = f'base_model.model.model.language_model.layers.{layer}.self_attn.{proj}'
            a = weights[f'{prefix}.lora_A.weight'].float()  # (r, in_dim)
            b = weights[f'{prefix}.lora_B.weight'].float()  # (out_dim, r)

            # Fast exact SVD of B @ A via QR decompositions of B (out x r) and A^T (in x r):
            # B = Q_b R_b, A^T = Q_a R_a => B @ A = Q_b (R_b R_a^T) Q_a^T.
            # Singular values of B @ A equal singular values of the r x r matrix R_b @ R_a^T.
            _, rb = torch.linalg.qr(b, mode='reduced')
            _, ra = torch.linalg.qr(a.T, mode='reduced')
            core = rb @ ra.T
            svals = torch.linalg.svdvals(core).numpy()
            frob_raw = float(np.linalg.norm(svals))
            frob_scaled = frob_raw * scale
            svals_scaled = svals * scale

            a_frob = float(torch.linalg.norm(a).item())
            b_frob = float(torch.linalg.norm(b).item())
            s2 = svals ** 2
            total_energy = float(s2.sum())
            if total_energy > 0.0:
                p = s2 / total_energy
                p_nz = p[p > 0]
                eff_rank = float(math.exp(-float(np.sum(p_nz * np.log(p_nz)))))
                top1_energy = float(s2[0] / total_energy)
                stable_rank = float(total_energy / (svals[0] ** 2))
            else:
                eff_rank = 0.0
                top1_energy = 0.0
                stable_rank = 0.0

            rows.append({
                'layer': layer,
                'proj': proj,
                'shape_A': list(a.shape),
                'shape_B': list(b.shape),
                'frob_A': a_frob,
                'frob_B': b_frob,
                'frob_BA': frob_raw,
                'frob_scaled_BA': frob_scaled,
                'svals_BA': [float(x) for x in svals],
                'svals_scaled_BA': [float(x) for x in svals_scaled],
                'top1_energy': top1_energy,
                'stable_rank': stable_rank,
                'effective_rank': eff_rank,
            })

    def summarize(subset: list[dict]) -> dict:
        frobs = np.array([r['frob_BA'] for r in subset])
        sfrobs = np.array([r['frob_scaled_BA'] for r in subset])
        bfrobs = np.array([r['frob_B'] for r in subset])
        afrobs = np.array([r['frob_A'] for r in subset])
        s1 = np.array([r['svals_BA'][0] for r in subset])
        s2 = np.array([r['svals_BA'][1] for r in subset])
        s3 = np.array([r['svals_BA'][2] for r in subset])
        s4 = np.array([r['svals_BA'][3] for r in subset])
        t1 = np.array([r['top1_energy'] for r in subset])
        er = np.array([r['effective_rank'] for r in subset])
        sr = np.array([r['stable_rank'] for r in subset])
        return {
            'count': len(subset),
            'frob_BA_mean': float(frobs.mean()),
            'frob_BA_median': float(np.median(frobs)),
            'frob_BA_min': float(frobs.min()),
            'frob_BA_max': float(frobs.max()),
            'frob_BA_l2_total': float(np.linalg.norm(frobs)),
            'frob_scaled_BA_mean': float(sfrobs.mean()),
            'frob_scaled_BA_l2_total': float(np.linalg.norm(sfrobs)),
            'frob_A_mean': float(afrobs.mean()),
            'frob_B_mean': float(bfrobs.mean()),
            'svals_BA_mean': [float(s1.mean()), float(s2.mean()), float(s3.mean()), float(s4.mean())],
            'top1_energy_mean': float(t1.mean()),
            'top1_energy_min': float(t1.min()),
            'top1_energy_max': float(t1.max()),
            'effective_rank_mean': float(er.mean()),
            'stable_rank_mean': float(sr.mean()),
        }

    q_rows = [r for r in rows if r['proj'] == 'q_proj']
    o_rows = [r for r in rows if r['proj'] == 'o_proj']
    top_modules = sorted(rows, key=lambda r: -r['frob_BA'])[:10]
    bottom_modules = sorted(rows, key=lambda r: r['frob_BA'])[:5]

    depth_bands = {}
    for band_name, lo, hi in (('layers_00_19', 0, 20), ('layers_20_39', 20, 40), ('layers_40_59', 40, 60)):
        depth_bands[band_name] = {
            'q_proj': summarize([r for r in q_rows if lo <= r['layer'] < hi]),
            'o_proj': summarize([r for r in o_rows if lo <= r['layer'] < hi]),
        }

    # Check if attention head geometry differs between full-attention and sliding-attention layers in Gemma 4 31B
    shape_groups = {}
    for proj in ('q_proj', 'o_proj'):
        by_shape: dict[str, list[dict]] = {}
        for r in rows:
            if r['proj'] == proj:
                key = f"A={tuple(r['shape_A'])},B={tuple(r['shape_B'])}"
                by_shape.setdefault(key, []).append(r)
        shape_groups[proj] = {k: summarize(v) for k, v in by_shape.items()}

    return {
        'r': rank,
        'lora_alpha': alpha,
        'lora_scale': scale,
        'checkpoint_adapter_identical': ckpt_identical,
        'overall': summarize(rows),
        'q_proj': summarize(q_rows),
        'o_proj': summarize(o_rows),
        'o_to_q_frob_ratio': float(summarize(o_rows)['frob_BA_mean'] / summarize(q_rows)['frob_BA_mean']),
        'depth_bands': depth_bands,
        'shape_groups': shape_groups,
        'top10_modules': top_modules,
        'bottom5_modules': bottom_modules,
        'per_layer': rows,
    }


def analyze_pilot_v5_gradients(pilot_dir: Path) -> dict:
    """Compute exact per-group and per-rollout gradient-share attribution across Pilot v5's 6 steps."""
    train = json.loads((pilot_dir / 'grpo-training.json').read_text(encoding='utf-8'))
    max_comp = int(train['max_completion_tokens'])

    groups_out = []
    total_opt_steps = 0
    total_grad_l2 = 0.0
    total_grad_sq = 0.0

    # Accumulators by rollout label and group type
    label_token_mass_dr = Counter()
    label_token_mass_mean = Counter()
    group_type_steps = Counter()
    group_type_grad_l2 = Counter()
    group_type_grad_sq = Counter()

    # Track per-step empirical grad norms and AdamW effective step diagnostics
    step_timeline = []

    for group in train['groups']:
        issue = group['instance_id']
        rollouts = group['rollouts']
        G = len(rollouts)
        rewards = [float(r['reward']) for r in rollouts]
        mean_r = sum(rewards) / G
        advs = [r - mean_r for r in rewards]
        lengths = [int(r['completion_tokens']) for r in rollouts]
        labels = [r['label'] for r in rollouts]
        has_solved = any(lbl == 'solved' for lbl in labels)
        group_type = 'has_solved' if has_solved else ('skipped' if not group['optimizer_steps'] else 'zero_solve_shaping')

        # Step-0 exact analytical loss under dr_grpo length normalization:
        # L_0 = sum_i (-adv_i * L_i) / (max_comp * G)
        analytical_loss_step0 = sum(-a * l for a, l in zip(advs, lengths, strict=True)) / (max_comp * G)
        net_signed_token_mass = sum(a * l for a, l in zip(advs, lengths, strict=True))

        # Per-rollout unsigned token-advantage mass (proportional to expected gradient magnitude per rollout):
        # Under dr_grpo: |adv_i| * L_i / (max_comp * G)
        # Under mean:    |adv_i| / G
        dr_masses = [abs(a) * l / (max_comp * G) for a, l in zip(advs, lengths, strict=True)]
        mean_masses = [abs(a) / G for a in advs]
        dr_mass_sum = sum(dr_masses)
        mean_mass_sum = sum(mean_masses)

        # Counterfactual: binary-only reward (solved=1, else=0)
        bin_rewards = [float(r.get('binary_reward', 1 if r['label'] == 'solved' else 0)) for r in rollouts]
        bin_var = max(bin_rewards) - min(bin_rewards)

        opt = group.get('optimization', [])
        logged_loss_step0 = opt[0]['loss'] if opt else None
        loss_recon_err = (
            abs(analytical_loss_step0 - logged_loss_step0) if logged_loss_step0 is not None else None
        )

        group_grad_l2 = sum(float(s['gradient_norm']) for s in opt)
        group_grad_sq = sum(float(s['gradient_norm']) ** 2 for s in opt)
        n_steps = int(group['optimizer_steps'])

        total_opt_steps += n_steps
        total_grad_l2 += group_grad_l2
        total_grad_sq += group_grad_sq
        group_type_steps[group_type] += n_steps
        group_type_grad_l2[group_type] += group_grad_l2
        group_type_grad_sq[group_type] += group_grad_sq

        rollout_details = []
        for idx, (r, adv, length, dm, mm) in enumerate(
            zip(rollouts, advs, lengths, dr_masses, mean_masses, strict=True), 1
        ):
            dr_share = (dm / dr_mass_sum) if dr_mass_sum > 0 else 0.0
            mean_share = (mm / mean_mass_sum) if mean_mass_sum > 0 else 0.0
            if n_steps > 0:
                label_token_mass_dr[r['label']] += dm * n_steps
                label_token_mass_mean[r['label']] += mm * n_steps
            rollout_details.append({
                'proposal': idx,
                'label': r['label'],
                'reward': float(r['reward']),
                'binary_reward': r.get('binary_reward'),
                'advantage_dr_grpo': adv,
                'completion_tokens': length,
                'signed_token_adv_mass': adv * length,
                'dr_grpo_grad_mass': dm,
                'dr_grpo_within_group_share': dr_share,
                'mean_norm_within_group_share': mean_share,
                'length_amplification_vs_mean': (dr_share / mean_share) if mean_share > 0 else 0.0,
                'junit_counts': r.get('junit_counts'),
            })

        # Rollout-level attribution weighted by empirical group L2 grad norm & grad norm^2
        for rd in rollout_details:
            rd['empirical_l2_attributed'] = group_grad_l2 * rd['dr_grpo_within_group_share']
            rd['empirical_sq_attributed'] = group_grad_sq * rd['dr_grpo_within_group_share']

        for s_idx, s in enumerate(opt):
            step_timeline.append({
                'global_step': len(step_timeline) + 1,
                'instance_id': issue,
                'group_type': group_type,
                'local_step': s_idx,
                'loss': s['loss'],
                'gradient_norm': s['gradient_norm'],
                'clip_fraction': s['clip_fraction'],
                'approx_kl': s['approx_kl'],
                'kl_penalty': s['kl_penalty'],
                'max_abs_log_ratio': s['max_abs_log_ratio'],
            })

        groups_out.append({
            'instance_id': issue,
            'group_type': group_type,
            'prompt_tokens': group['prompt_tokens'],
            'unique_completions': group['unique_completions'],
            'optimizer_steps': n_steps,
            'skip_reason': group.get('skip_reason'),
            'binary_only_would_update': bin_var > 1e-8,
            'mean_reward': mean_r,
            'net_signed_token_mass': net_signed_token_mass,
            'analytical_loss_step0': analytical_loss_step0,
            'logged_loss_step0': logged_loss_step0,
            'loss_recon_abs_error': loss_recon_err,
            'group_grad_l2_sum': group_grad_l2,
            'group_grad_sq_sum': group_grad_sq,
            'rollouts': rollout_details,
        })

    # Compute exact global shares across all 6 optimizer steps
    label_emp_l2 = Counter()
    label_emp_sq = Counter()
    label_step_weighted_share = Counter()
    for g in groups_out:
        g['share_of_total_steps'] = g['optimizer_steps'] / max(1, total_opt_steps)
        g['share_of_total_grad_l2'] = g['group_grad_l2_sum'] / max(1e-12, total_grad_l2)
        g['share_of_total_grad_sq'] = g['group_grad_sq_sum'] / max(1e-12, total_grad_sq)
        for rd in g['rollouts']:
            label_emp_l2[rd['label']] += rd['empirical_l2_attributed']
            label_emp_sq[rd['label']] += rd['empirical_sq_attributed']
            label_step_weighted_share[rd['label']] += (
                g['share_of_total_steps'] * rd['dr_grpo_within_group_share']
            )

    total_dr_mass_all = sum(label_token_mass_dr.values())
    total_mean_mass_all = sum(label_token_mass_mean.values())

    # Scalar AdamW simulation of step magnitudes using the 6 empirical gradient norms (illustrative)
    # Shows how step 1's huge g=0.0573 inflates v_t (beta2=0.999) and carries m_t (beta1=0.9) into rich_3470
    b1, b2, eps = 0.9, 0.999, 1e-8
    v = 0.0
    adamw_v_trace = []
    for st in step_timeline:
        g = st['gradient_norm']
        t = st['global_step']
        v = b2 * v + (1.0 - b2) * (g * g)
        v_hat = v / (1.0 - b2 ** t)
        adamw_v_trace.append({
            'global_step': t,
            'instance_id': st['instance_id'],
            'grad_norm': g,
            'sqrt_v_hat': math.sqrt(v_hat),
            'effective_gain_g_over_sqrt_v_hat': g / (math.sqrt(v_hat) + eps),
        })

    return {
        'total_optimizer_steps': total_opt_steps,
        'total_grad_l2': total_grad_l2,
        'total_grad_sq': total_grad_sq,
        'by_group_type': {
            k: {
                'steps': group_type_steps[k],
                'step_share': group_type_steps[k] / max(1, total_opt_steps),
                'grad_l2': group_type_grad_l2[k],
                'grad_l2_share': group_type_grad_l2[k] / max(1e-12, total_grad_l2),
                'grad_sq': group_type_grad_sq[k],
                'grad_sq_share': group_type_grad_sq[k] / max(1e-12, total_grad_sq),
            }
            for k in ('zero_solve_shaping', 'has_solved', 'skipped')
        },
        'by_rollout_label': {
            lbl: {
                'dr_grpo_analytical_mass_share': label_token_mass_dr[lbl] / max(1e-12, total_dr_mass_all),
                'mean_norm_analytical_mass_share': label_token_mass_mean[lbl] / max(1e-12, total_mean_mass_all),
                'step_weighted_share': label_step_weighted_share[lbl],
                'empirical_grad_l2_share': label_emp_l2[lbl] / max(1e-12, total_grad_l2),
                'empirical_grad_sq_share': label_emp_sq[lbl] / max(1e-12, total_grad_sq),
            }
            for lbl in ('apply_fail', 'assertion_fail', 'solved')
        },
        'adamw_v_trace': adamw_v_trace,
        'step_timeline': step_timeline,
        'groups': groups_out,
    }


def classify_screening_task(gen_row: dict, score_row: dict | None) -> str:
    if not gen_row.get('patch_sha256'):
        return 'empty'
    if score_row is None:
        return 'unscored'
    if score_row.get('strict_apply_exit_code') not in (0, None):
        return 'apply_fail'
    if score_row.get('resolved') and score_row.get('test_exit_code') == 0:
        return 'solved'
    junit = score_row.get('junit') or {}
    if score_row.get('test_exit_code') == 2 or junit.get('errors', 0) > 0:
        return 'test_error'
    if score_row.get('test_exit_code') == 1 and junit.get('failures', 0) > 0:
        return 'assertion_fail'
    return 'other_fail'


def parse_junit_failures(junit_path: Path) -> list[dict]:
    if not junit_path.is_file():
        return []
    root = ElementTree.fromstring(junit_path.read_text(encoding='utf-8'))
    failures = []
    for tc in root.iter('testcase'):
        for tag in ('failure', 'error'):
            node = tc.find(tag)
            if node is not None:
                body = (node.text or '').strip()
                last_lines = [ln for ln in body.splitlines() if ln.strip()][-6:]
                failures.append({
                    'kind': tag,
                    'test': f"{tc.attrib.get('classname', '')}::{tc.attrib.get('name', '')}",
                    'message': node.attrib.get('message', ''),
                    'tail': last_lines,
                })
    return failures


def summarize_trace(trace_path: Path) -> dict:
    data = json.loads(trace_path.read_text(encoding='utf-8'))
    turns = []
    first_edit_turn = None
    first_edit_tool_idx = None
    first_edit_elapsed_s = None
    tool_idx = 0
    for step in data.get('steps', []):
        if step.get('source') != 'agent':
            continue
        calls = step.get('tool_calls') or []
        t_summary = []
        for tc in calls:
            tool_idx += 1
            fn = tc.get('function_name', '')
            args = tc.get('arguments') or {}
            elapsed = (tc.get('extra') or {}).get('elapsed_s')
            is_edit = fn in {'write_file', 'edit_file', 'replace_in_file', 'str_replace', 'patch_file'}
            if fn == 'run_command':
                cmd = str(args.get('command', ''))
                if any(tok in cmd for tok in ('python3 -c', 'sed -i', 'git checkout', 'tee ', ' > ')):
                    # Check if modifying source file (not just reading/testing)
                    if 'sed -i' in cmd or ' > ' in cmd or 'tee ' in cmd:
                        is_edit = True
            if is_edit and first_edit_turn is None:
                first_edit_turn = step.get('step_id')
                first_edit_tool_idx = tool_idx
                first_edit_elapsed_s = elapsed
            # Compact argument preview
            if fn == 'run_command':
                arg_str = str(args.get('command', ''))[:110]
            elif 'filepath' in args or 'path' in args:
                fp = args.get('filepath', args.get('path', ''))
                extra_keys = [k for k in args if k not in ('filepath', 'path', 'content', 'old_str', 'new_str')]
                arg_str = f"{fp}" + (f" ({', '.join(f'{k}={args[k]}' for k in extra_keys)})" if extra_keys else '')
            else:
                arg_str = json.dumps(args)[:110]
            t_summary.append({
                'tool_idx': tool_idx,
                'fn': fn,
                'args': arg_str,
                'elapsed_s': round(elapsed, 2) if isinstance(elapsed, (int, float)) else None,
            })
        obs = step.get('observation') or {}
        obs_text = str(obs.get('content', ''))
        obs_status = None
        m = re.search(r'"status":\s*"([^"]+)"', obs_text)
        if m:
            obs_status = m.group(1)
        exit_m = re.search(r'"exit_code":\s*(-?\d+)', obs_text)
        obs_exit = int(exit_m.group(1)) if exit_m else None
        metrics = step.get('metrics') or {}
        turns.append({
            'step_id': step.get('step_id'),
            'elapsed_s': round((step.get('extra') or {}).get('elapsed_s', 0.0), 2),
            'prompt_tokens': metrics.get('prompt_tokens'),
            'completion_tokens': metrics.get('completion_tokens'),
            'tools': t_summary,
            'obs_status': obs_status,
            'obs_exit': obs_exit,
            'obs_chars': len(obs_text),
            'thought_head': (step.get('message') or '').strip().splitlines()[0][:120]
            if (step.get('message') or '').strip() else '',
        })
    return {
        'final_metrics': data.get('final_metrics', {}),
        'agent_turns': len(turns),
        'total_tool_calls_in_trace': tool_idx,
        'first_edit_turn': first_edit_turn,
        'first_edit_tool_idx': first_edit_tool_idx,
        'first_edit_elapsed_s': round(first_edit_elapsed_s, 2) if first_edit_elapsed_s is not None else None,
        'turns': turns,
    }


def analyze_paired_screening(
    ctrl_gen_dir: Path, ctrl_score_dir: Path, grpo_gen_dir: Path, grpo_score_dir: Path,
) -> dict:
    ctrl_gen = {r['instance_id']: r for r in json.loads((ctrl_gen_dir / 'generation-metrics.json').read_text())}
    grpo_gen = {r['instance_id']: r for r in json.loads((grpo_gen_dir / 'generation-metrics.json').read_text())}
    ctrl_score = {r['instance_id']: r for r in json.loads((ctrl_score_dir / 'replay-metrics.json').read_text())}
    grpo_score = {r['instance_id']: r for r in json.loads((grpo_score_dir / 'replay-metrics.json').read_text())}

    eff = json.loads((ctrl_gen_dir / 'effective_config.json').read_text())
    task_ids = eff['run_order']
    assert set(task_ids) == set(ctrl_gen) == set(grpo_gen)

    paired = []
    for tid in task_ids:
        cg, gg = ctrl_gen[tid], grpo_gen[tid]
        cs, gs = ctrl_score.get(tid), grpo_score.get(tid)
        c_cls = classify_screening_task(cg, cs)
        g_cls = classify_screening_task(gg, gs)

        c_diff_path = ctrl_gen_dir / tid / 'a1.diff'
        g_diff_path = grpo_gen_dir / tid / 'a1.diff'
        c_diff = c_diff_path.read_text(encoding='utf-8') if c_diff_path.is_file() else ''
        g_diff = g_diff_path.read_text(encoding='utf-8') if g_diff_path.is_file() else ''

        def _touched_files(diff_body: str) -> list[str]:
            out = []
            for ln in diff_body.splitlines():
                if ln.startswith('diff --git '):
                    parts = ln.split()
                    if len(parts) >= 4:
                        out.append(parts[3][2:] if parts[3].startswith('b/') else parts[3])
            return out

        c_files = _touched_files(c_diff)
        g_files = _touched_files(g_diff)
        c_has_pkg_src = any('/' in f for f in c_files)
        g_has_pkg_src = any('/' in f for f in g_files)

        paired.append({
            'instance_id': tid,
            'ctrl_class': c_cls,
            'grpo_class': g_cls,
            'ctrl_source': cg.get('source'),
            'grpo_source': gg.get('source'),
            'ctrl_stop': cg.get('stop_reason'),
            'grpo_stop': gg.get('stop_reason'),
            'ctrl_tools': cg.get('tool_calls'),
            'grpo_tools': gg.get('tool_calls'),
            'ctrl_secs': round(float(cg.get('agent_seconds', 0.0)), 1),
            'grpo_secs': round(float(gg.get('agent_seconds', 0.0)), 1),
            'ctrl_junit': cs.get('junit') if cs else None,
            'grpo_junit': gs.get('junit') if gs else None,
            'ctrl_diff_bytes': len(c_diff.encode('utf-8')),
            'grpo_diff_bytes': len(g_diff.encode('utf-8')),
            'ctrl_touched_files': c_files,
            'grpo_touched_files': g_files,
            'ctrl_has_pkg_src': c_has_pkg_src,
            'grpo_has_pkg_src': g_has_pkg_src,
            'identical_diff': bool(c_diff and c_diff == g_diff),
        })

    n = len(paired)
    # 1. Solve contingency table
    s_both = sum(1 for r in paired if r['ctrl_class'] == 'solved' and r['grpo_class'] == 'solved')
    s_ctrl_only = sum(1 for r in paired if r['ctrl_class'] == 'solved' and r['grpo_class'] != 'solved')
    s_grpo_only = sum(1 for r in paired if r['ctrl_class'] != 'solved' and r['grpo_class'] == 'solved')
    s_neither = n - s_both - s_ctrl_only - s_grpo_only

    # 2. Non-empty patch contingency table
    ne_both = sum(1 for r in paired if r['ctrl_class'] != 'empty' and r['grpo_class'] != 'empty')
    ne_ctrl_only = sum(1 for r in paired if r['ctrl_class'] != 'empty' and r['grpo_class'] == 'empty')
    ne_grpo_only = sum(1 for r in paired if r['ctrl_class'] == 'empty' and r['grpo_class'] != 'empty')
    ne_neither = n - ne_both - ne_ctrl_only - ne_grpo_only

    # 3. Real package-source-modified patch contingency table (excluding scratch repro*.py-only diffs)
    src_both = sum(1 for r in paired if r['ctrl_has_pkg_src'] and r['grpo_has_pkg_src'])
    src_ctrl_only = sum(1 for r in paired if r['ctrl_has_pkg_src'] and not r['grpo_has_pkg_src'])
    src_grpo_only = sum(1 for r in paired if not r['ctrl_has_pkg_src'] and r['grpo_has_pkg_src'])
    src_neither = n - src_both - src_ctrl_only - src_grpo_only

    # 4. Explicit submit_patch contingency table
    sub_both = sum(1 for r in paired if r['ctrl_source'] == 'submitted' and r['grpo_source'] == 'submitted')
    sub_ctrl_only = sum(1 for r in paired if r['ctrl_source'] == 'submitted' and r['grpo_source'] != 'submitted')
    sub_grpo_only = sum(1 for r in paired if r['ctrl_source'] != 'submitted' and r['grpo_source'] == 'submitted')
    sub_neither = n - sub_both - sub_ctrl_only - sub_grpo_only

    ctrl_solved = s_both + s_ctrl_only
    grpo_solved = s_both + s_grpo_only
    ctrl_nonempty = ne_both + ne_ctrl_only
    grpo_nonempty = ne_both + ne_grpo_only
    ctrl_pkg_src = src_both + src_ctrl_only
    grpo_pkg_src = src_both + src_grpo_only
    ctrl_submitted = sub_both + sub_ctrl_only
    grpo_submitted = sub_both + sub_grpo_only

    transitions = Counter((r['ctrl_class'], r['grpo_class']) for r in paired)

    # Identify exact tasks of interest:
    paired_losses = [r['instance_id'] for r in paired if r['ctrl_class'] == 'solved' and r['grpo_class'] != 'solved']
    paired_wins = [r['instance_id'] for r in paired if r['ctrl_class'] != 'solved' and r['grpo_class'] == 'solved']
    empty_to_assert = [
        r['instance_id'] for r in paired if r['ctrl_class'] == 'empty' and r['grpo_class'] == 'assertion_fail'
    ]
    empty_to_any = [
        r['instance_id'] for r in paired if r['ctrl_class'] == 'empty' and r['grpo_class'] != 'empty'
    ]
    any_to_empty = [
        r['instance_id'] for r in paired if r['ctrl_class'] != 'empty' and r['grpo_class'] == 'empty'
    ]

    # Deep dive on fastapi_13207 (paired loss) and all empty -> non-empty flips
    deep_ids = list(dict.fromkeys(paired_losses + empty_to_any + any_to_empty))
    deep_dives = {}
    for tid in deep_ids:
        c_trace = summarize_trace(ctrl_gen_dir / 'traces' / f'trace_{tid}.json')
        g_trace = summarize_trace(grpo_gen_dir / 'traces' / f'trace_{tid}.json')
        c_diff_p = ctrl_gen_dir / tid / 'a1.diff'
        g_diff_p = grpo_gen_dir / tid / 'a1.diff'
        c_diff = c_diff_p.read_text(encoding='utf-8') if c_diff_p.is_file() else ''
        g_diff = g_diff_p.read_text(encoding='utf-8') if g_diff_p.is_file() else ''
        c_junit_f = parse_junit_failures(ctrl_score_dir / tid / 'candidate' / 'junit.xml')
        g_junit_f = parse_junit_failures(grpo_score_dir / tid / 'candidate' / 'junit.xml')
        c_vlog_p = ctrl_score_dir / tid / 'candidate' / 'verification.log'
        g_vlog_p = grpo_score_dir / tid / 'candidate' / 'verification.log'
        c_vlog_tail = c_vlog_p.read_text(encoding='utf-8').splitlines()[-12:] if c_vlog_p.is_file() else []
        g_vlog_tail = g_vlog_p.read_text(encoding='utf-8').splitlines()[-12:] if g_vlog_p.is_file() else []

        # Find first divergence turn between Control and GRPO tool calls
        first_div_turn = None
        for ct, gt in zip(c_trace['turns'], g_trace['turns']):
            c_sig = [(x['fn'], x['args']) for x in ct['tools']]
            g_sig = [(x['fn'], x['args']) for x in gt['tools']]
            if c_sig != g_sig:
                first_div_turn = {
                    'step_id': ct['step_id'],
                    'ctrl_tools': c_sig,
                    'grpo_tools': g_sig,
                    'ctrl_thought': ct['thought_head'],
                    'grpo_thought': gt['thought_head'],
                }
                break

        deep_dives[tid] = {
            'summary_row': next(r for r in paired if r['instance_id'] == tid),
            'first_divergence': first_div_turn,
            'ctrl_trace': c_trace,
            'grpo_trace': g_trace,
            'ctrl_diff': c_diff,
            'grpo_diff': g_diff,
            'ctrl_junit_failures': c_junit_f,
            'grpo_junit_failures': g_junit_f,
            'ctrl_vlog_tail': c_vlog_tail,
            'grpo_vlog_tail': g_vlog_tail,
        }

    # Aggregate trace metrics across all 24 tasks (time to first edit, completion tokens, etc.)
    all_ctrl_first_edit_tools, all_grpo_first_edit_tools = [], []
    all_ctrl_comp_toks, all_grpo_comp_toks = [], []
    for tid in task_ids:
        ct = summarize_trace(ctrl_gen_dir / 'traces' / f'trace_{tid}.json')
        gt = summarize_trace(grpo_gen_dir / 'traces' / f'trace_{tid}.json')
        if ct['first_edit_tool_idx'] is not None:
            all_ctrl_first_edit_tools.append(ct['first_edit_tool_idx'])
        if gt['first_edit_tool_idx'] is not None:
            all_grpo_first_edit_tools.append(gt['first_edit_tool_idx'])
        all_ctrl_comp_toks.append(ct['final_metrics'].get('total_completion_tokens', 0))
        all_grpo_comp_toks.append(gt['final_metrics'].get('total_completion_tokens', 0))

    stats = {
        'n': n,
        'solved': {
            'ctrl_k': ctrl_solved,
            'ctrl_rate': ctrl_solved / n,
            'ctrl_wilson95': wilson_ci(ctrl_solved, n),
            'grpo_k': grpo_solved,
            'grpo_rate': grpo_solved / n,
            'grpo_wilson95': wilson_ci(grpo_solved, n),
            'table_both_ctrlOnly_grpoOnly_neither': [s_both, s_ctrl_only, s_grpo_only, s_neither],
            'mcnemar_exact_p': exact_mcnemar(s_grpo_only, s_ctrl_only),
        },
        'non_empty': {
            'ctrl_k': ctrl_nonempty,
            'ctrl_rate': ctrl_nonempty / n,
            'ctrl_wilson95': wilson_ci(ctrl_nonempty, n),
            'grpo_k': grpo_nonempty,
            'grpo_rate': grpo_nonempty / n,
            'grpo_wilson95': wilson_ci(grpo_nonempty, n),
            'table_both_ctrlOnly_grpoOnly_neither': [ne_both, ne_ctrl_only, ne_grpo_only, ne_neither],
            'mcnemar_exact_p': exact_mcnemar(ne_grpo_only, ne_ctrl_only),
        },
        'pkg_src_edited': {
            'ctrl_k': ctrl_pkg_src,
            'ctrl_rate': ctrl_pkg_src / n,
            'ctrl_wilson95': wilson_ci(ctrl_pkg_src, n),
            'grpo_k': grpo_pkg_src,
            'grpo_rate': grpo_pkg_src / n,
            'grpo_wilson95': wilson_ci(grpo_pkg_src, n),
            'table_both_ctrlOnly_grpoOnly_neither': [src_both, src_ctrl_only, src_grpo_only, src_neither],
            'mcnemar_exact_p': exact_mcnemar(src_grpo_only, src_ctrl_only),
            'grpo_scratch_only_tasks': [
                {'instance_id': r['instance_id'], 'files': r['grpo_touched_files']}
                for r in paired if r['grpo_class'] != 'empty' and not r['grpo_has_pkg_src']
            ],
        },
        'explicit_submitted': {
            'ctrl_k': ctrl_submitted,
            'ctrl_rate': ctrl_submitted / n,
            'ctrl_wilson95': wilson_ci(ctrl_submitted, n),
            'grpo_k': grpo_submitted,
            'grpo_rate': grpo_submitted / n,
            'grpo_wilson95': wilson_ci(grpo_submitted, n),
            'table_both_ctrlOnly_grpoOnly_neither': [sub_both, sub_ctrl_only, sub_grpo_only, sub_neither],
            'mcnemar_exact_p': exact_mcnemar(sub_grpo_only, sub_ctrl_only),
        },
        'mcnemar_min_discordant_for_p_lt_0_05': 6,  # 2 * 0.5^6 = 0.03125 (6-0); 5-0 gives p=0.0625
        'trace_aggregates': {
            'ctrl_tasks_with_edit': len(all_ctrl_first_edit_tools),
            'grpo_tasks_with_edit': len(all_grpo_first_edit_tools),
            'ctrl_mean_first_edit_tool_idx': float(np.mean(all_ctrl_first_edit_tools)) if all_ctrl_first_edit_tools else None,
            'grpo_mean_first_edit_tool_idx': float(np.mean(all_grpo_first_edit_tools)) if all_grpo_first_edit_tools else None,
            'ctrl_mean_completion_tokens': float(np.mean(all_ctrl_comp_toks)),
            'grpo_mean_completion_tokens': float(np.mean(all_grpo_comp_toks)),
            'ctrl_median_completion_tokens': float(np.median(all_ctrl_comp_toks)),
            'grpo_median_completion_tokens': float(np.median(all_grpo_comp_toks)),
        },
    }

    return {
        'paired_matrix': paired,
        'transitions': {f'{a} -> {b}': c for (a, b), c in sorted(transitions.items())},
        'paired_losses': paired_losses,
        'paired_wins': paired_wins,
        'empty_to_assertion_fail': empty_to_assert,
        'empty_to_any': empty_to_any,
        'any_to_empty': any_to_empty,
        'stats': stats,
        'deep_dives': deep_dives,
    }


def print_report(weights: dict, grads: dict, screen: dict) -> None:
    print('=' * 80)
    print('1. ADAPTER WEIGHT FORENSICS (60 LAYERS x {q_proj, o_proj}, r=4, alpha=8, scale=2.0)')
    print('=' * 80)
    print(f"checkpoint-adapter identical to final adapter: {weights['checkpoint_adapter_identical']}")
    for key in ('overall', 'q_proj', 'o_proj'):
        s = weights[key]
        sv = ', '.join(f'{x:.6f}' for x in s['svals_BA_mean'])
        print(
            f"  {key:7s} (n={s['count']:3d}): ||B@A||_F mean={s['frob_BA_mean']:.6f} "
            f"(scaled={s['frob_scaled_BA_mean']:.6f}, min={s['frob_BA_min']:.6f}, max={s['frob_BA_max']:.6f}, "
            f"total_L2={s['frob_BA_l2_total']:.6f}) | ||A||_F={s['frob_A_mean']:.4f}, ||B||_F={s['frob_B_mean']:.6f} | "
            f"mean_svals=[{sv}] | top1_E={s['top1_energy_mean']:.4f} (min={s['top1_energy_min']:.4f}, max={s['top1_energy_max']:.4f}) | "
            f"eff_rank={s['effective_rank_mean']:.3f}, stable_rank={s['stable_rank_mean']:.3f}"
        )
    print(f"  o_proj / q_proj mean ||B@A||_F ratio: {weights['o_to_q_frob_ratio']:.4f}")
    print('\n  By depth band (mean ||B@A||_F, top1_energy, eff_rank):')
    for band, vals in weights['depth_bands'].items():
        q, o = vals['q_proj'], vals['o_proj']
        print(
            f"    {band}: q_proj={q['frob_BA_mean']:.6f} (top1={q['top1_energy_mean']:.3f}, er={q['effective_rank_mean']:.2f}) | "
            f"o_proj={o['frob_BA_mean']:.6f} (top1={o['top1_energy_mean']:.3f}, er={o['effective_rank_mean']:.2f})"
        )
    print('\n  By weight matrix shape (sliding vs full attention geometry):')
    for proj, shapes in weights['shape_groups'].items():
        for shape_k, s in shapes.items():
            print(
                f"    {proj} {shape_k} (n={s['count']:2d}): ||B@A||_F mean={s['frob_BA_mean']:.6f}, "
                f"top1_E={s['top1_energy_mean']:.3f}, eff_rank={s['effective_rank_mean']:.2f}"
            )
    print('\n  Top 10 modules by ||B@A||_F:')
    for r in weights['top10_modules']:
        sv = ', '.join(f'{x:.5f}' for x in r['svals_BA'])
        print(
            f"    L{r['layer']:02d}.{r['proj']:6s}: ||BA||_F={r['frob_BA']:.6f} (scaled={r['frob_scaled_BA']:.6f}) "
            f"top1_E={r['top1_energy']:.4f} er={r['effective_rank']:.2f} svals=[{sv}]"
        )
    print('\n  Bottom 5 modules by ||B@A||_F:')
    for r in weights['bottom5_modules']:
        print(
            f"    L{r['layer']:02d}.{r['proj']:6s}: ||BA||_F={r['frob_BA']:.6f} "
            f"top1_E={r['top1_energy']:.4f} er={r['effective_rank']:.2f}"
        )

    print('\n' + '=' * 80)
    print('2. EXACT PER-GROUP & PER-ROLLOUT GRADIENT-SHARE ATTRIBUTION (PILOT V5, 6 STEPS)')
    print('=' * 80)
    print('  By group type:')
    for gt, info in grads['by_group_type'].items():
        print(
            f"    {gt:20s}: steps={info['steps']}/6 ({info['step_share']*100:5.1f}%), "
            f"sum||g||={info['grad_l2']:.6f} ({info['grad_l2_share']*100:5.1f}%), "
            f"sum||g||^2={info['grad_sq']:.8f} ({info['grad_sq_share']*100:5.1f}%)"
        )
    print('\n  By rollout outcome label (across the 6 optimizer steps):')
    for lbl, info in grads['by_rollout_label'].items():
        print(
            f"    {lbl:15s}: dr_grpo_mass={info['dr_grpo_analytical_mass_share']*100:5.1f}% "
            f"(vs mean_norm={info['mean_norm_analytical_mass_share']*100:5.1f}%) | "
            f"step_wt={info['step_weighted_share']*100:5.1f}% | "
            f"emp_L2={info['empirical_grad_l2_share']*100:5.1f}% | "
            f"emp_L2^2={info['empirical_grad_sq_share']*100:5.1f}%"
        )
    print('\n  Per-group breakdown:')
    for g in grads['groups']:
        err_s = f"{g['loss_recon_abs_error']:.2e}" if g['loss_recon_abs_error'] is not None else 'N/A'
        print(
            f"\n  [{g['instance_id']}] type={g['group_type']} steps={g['optimizer_steps']} "
            f"binary_would_update={g['binary_only_would_update']} "
            f"sum||g||={g['group_grad_l2_sum']:.6f} ({g['share_of_total_grad_l2']*100:5.1f}%) "
            f"net_signed_mass={g['net_signed_token_mass']:+.3f} "
            f"step0_loss_recon_err={err_s}"
        )
        for r in g['rollouts']:
            print(
                f"    P{r['proposal']}: {r['label']:14s} r={r['reward']:.6f} adv={r['advantage_dr_grpo']:+.6f} "
                f"L={r['completion_tokens']:3d} A*L={r['signed_token_adv_mass']:+7.2f} "
                f"dr_share={r['dr_grpo_within_group_share']*100:5.1f}% "
                f"(mean_share={r['mean_norm_within_group_share']*100:5.1f}%, amp={r['length_amplification_vs_mean']:.2f}x)"
            )
    print('\n  Scalar AdamW second-moment (v_t) carryover trace:')
    for row in grads['adamw_v_trace']:
        print(
            f"    step {row['global_step']} ({row['instance_id']:13s}): ||g||={row['grad_norm']:.6f}, "
            f"sqrt(v_hat)={row['sqrt_v_hat']:.6f}, ||g||/sqrt(v_hat)={row['effective_gain_g_over_sqrt_v_hat']:.3f}"
        )

    print('\n' + '=' * 80)
    print('3. PAIRED 24-TASK SCREENING (CONTROL V2 vs GRPO SCREENING V1) & EXACT STATS')
    print('=' * 80)
    print('  Transitions:', screen['transitions'])
    print('  Paired losses (solved -> !solved):', screen['paired_losses'])
    print('  Paired wins   (!solved -> solved):', screen['paired_wins'])
    print('  Empty -> assertion_fail:', screen['empty_to_assertion_fail'])
    print('  Empty -> any non-empty :', screen['empty_to_any'])
    print('  Any non-empty -> empty :', screen['any_to_empty'])
    st = screen['stats']
    for metric in ('solved', 'non_empty', 'pkg_src_edited', 'explicit_submitted'):
        m = st[metric]
        c_lo, c_hi = m['ctrl_wilson95']
        g_lo, g_hi = m['grpo_wilson95']
        t = m['table_both_ctrlOnly_grpoOnly_neither']
        print(
            f"  {metric:18s}: Ctrl={m['ctrl_k']:2d}/24 ({m['ctrl_rate']*100:5.1f}%, 95% Wilson [{c_lo*100:4.1f}%, {c_hi*100:4.1f}%]) "
            f"vs GRPO={m['grpo_k']:2d}/24 ({m['grpo_rate']*100:5.1f}%, 95% Wilson [{g_lo*100:4.1f}%, {g_hi*100:4.1f}%]) | "
            f"2x2(both,ctrl_only,grpo_only,neither)={t} | exact McNemar p={m['mcnemar_exact_p']:.4f}"
        )
    print('  GRPO scratch-only diffs (0 package source files touched):', st['pkg_src_edited']['grpo_scratch_only_tasks'])
    print('  Trace aggregates:', json.dumps(st['trace_aggregates'], indent=4))

    print('\n  Full 24-task paired table:')
    for r in screen['paired_matrix']:
        flag = ''
        if r['ctrl_class'] != r['grpo_class']:
            flag = f" <-- FLIP ({r['ctrl_class']} -> {r['grpo_class']})"
        print(
            f"    {r['instance_id']:14s}: Ctrl={r['ctrl_class']:14s}({str(r['ctrl_source']):21s}, t={r['ctrl_tools']:2d}, {r['ctrl_secs']:5.1f}s) | "
            f"GRPO={r['grpo_class']:14s}({str(r['grpo_source']):21s}, t={r['grpo_tools']:2d}, {r['grpo_secs']:5.1f}s){flag}"
        )

    print('\n' + '=' * 80)
    print('4. TURN-BY-TURN TRACE, DIFF, AND JUNIT FORENSICS ON KEY FLIPPED TASKS')
    print('=' * 80)
    for tid, dd in screen['deep_dives'].items():
        sr = dd['summary_row']
        print(f"\n{'-' * 72}")
        print(
            f"TASK: {tid} | Ctrl={sr['ctrl_class']} ({sr['ctrl_source']}, {sr['ctrl_tools']} tools, {sr['ctrl_secs']}s) "
            f"-> GRPO={sr['grpo_class']} ({sr['grpo_source']}, {sr['grpo_tools']} tools, {sr['grpo_secs']}s)"
        )
        print(f"  Ctrl stop: {sr['ctrl_stop']}")
        print(f"  GRPO stop: {sr['grpo_stop']}")
        print(
            f"  First edit tool idx: Ctrl={dd['ctrl_trace']['first_edit_tool_idx']} "
            f"(t={dd['ctrl_trace']['first_edit_elapsed_s']}s) vs "
            f"GRPO={dd['grpo_trace']['first_edit_tool_idx']} (t={dd['grpo_trace']['first_edit_elapsed_s']}s)"
        )
        print(f"  First tool divergence: {json.dumps(dd['first_divergence'])}")
        print('  Control turns:')
        for t in dd['ctrl_trace']['turns']:
            tcalls = '; '.join(f"#{c['tool_idx']} {c['fn']}({c['args']})" for c in t['tools'])
            print(
                f"    S{t['step_id']:02d} [{t['elapsed_s']:5.1f}s, p={t['prompt_tokens']}, c={t['completion_tokens']}] "
                f"{tcalls} -> status={t['obs_status']} exit={t['obs_exit']}"
            )
        print('  GRPO turns:')
        for t in dd['grpo_trace']['turns']:
            tcalls = '; '.join(f"#{c['tool_idx']} {c['fn']}({c['args']})" for c in t['tools'])
            print(
                f"    S{t['step_id']:02d} [{t['elapsed_s']:5.1f}s, p={t['prompt_tokens']}, c={t['completion_tokens']}] "
                f"{tcalls} -> status={t['obs_status']} exit={t['obs_exit']}"
            )
        if dd['ctrl_diff']:
            print(f"  Control diff ({len(dd['ctrl_diff'])} chars):\n{dd['ctrl_diff'].rstrip()}")
        if dd['grpo_diff']:
            print(f"  GRPO diff ({len(dd['grpo_diff'])} chars):\n{dd['grpo_diff'].rstrip()}")
        if dd['ctrl_junit_failures']:
            print('  Control JUnit failures:')
            for f in dd['ctrl_junit_failures'][:5]:
                print(f"    [{f['kind']}] {f['test']}: {f['message'][:200]}")
        if dd['grpo_junit_failures']:
            print('  GRPO JUnit failures:')
            for f in dd['grpo_junit_failures'][:5]:
                print(f"    [{f['kind']}] {f['test']}: {f['message'][:200]}")


def evaluate_pilot_gate(
    train: dict,
    *,
    max_step0_abs_loss: float = 1e-5,
    max_allowed_log_ratio: float = 0.5,
) -> dict:
    """Enforce pre-registered Pilot v7 training-stage mechanistic gate before spending screening GPU."""
    groups = train.get('groups') or []
    updated = [g for g in groups if int(g.get('optimizer_steps') or 0) > 0]
    zero_solve_updated = [
        g['instance_id'] for g in updated
        if not any(r.get('label') == 'solved' for r in (g.get('rollouts') or []))
    ]
    bad_step0_loss = []
    bad_log_ratio = []
    for g in updated:
        opt = g.get('optimization') or []
        if opt and abs(float(opt[0].get('loss', 0.0))) >= max_step0_abs_loss:
            bad_step0_loss.append({'instance_id': g['instance_id'], 'step0_loss': float(opt[0]['loss'])})
        for idx, step in enumerate(opt):
            lr_val = float(step.get('max_abs_log_ratio', 0.0))
            if lr_val > max_allowed_log_ratio:
                bad_log_ratio.append({
                    'instance_id': g['instance_id'], 'step': idx, 'max_abs_log_ratio': lr_val,
                })

    reasons = []
    if train.get('status') != 'trained' or not updated:
        reasons.append(f"no_solved_updates (status={train.get('status')!r}, updated_groups={len(updated)})")
    if zero_solve_updated:
        reasons.append(f'zero_solve_groups_updated={zero_solve_updated}')
    if bad_step0_loss:
        reasons.append(f'nonzero_step0_length_drift={bad_step0_loss}')
    if bad_log_ratio:
        reasons.append(f'excessive_log_ratio={bad_log_ratio}')

    return {
        'passed': not reasons,
        'updated_groups': [g['instance_id'] for g in updated],
        'zero_solve_updated_groups': zero_solve_updated,
        'bad_step0_loss': bad_step0_loss,
        'bad_log_ratio': bad_log_ratio,
        'reasons': reasons,
    }


def evaluate_screening_gate(
    screen: dict,
    *,
    min_net_paired_solves: int = 2,
    min_pkg_src_edited: int = 13,
) -> dict:
    """Enforce pre-registered 24-task screening keep/reject gate against Control v2."""
    stats = screen['stats']
    solved = stats['solved']
    pkg_src = stats['pkg_src_edited']
    both, ctrl_only, grpo_only, _ = solved['table_both_ctrlOnly_grpoOnly_neither']
    net_paired_solves = grpo_only - ctrl_only
    reasons = []
    if net_paired_solves < min_net_paired_solves:
        reasons.append(
            f"net_paired_solves={net_paired_solves:+d} < +{min_net_paired_solves} "
            f"(ctrl={solved['ctrl_k']}/{stats['n']}, grpo={solved['grpo_k']}/{stats['n']}, "
            f"wins={grpo_only}, losses={ctrl_only})"
        )
    if pkg_src['grpo_k'] < min_pkg_src_edited:
        reasons.append(f"pkg_src_edited={pkg_src['grpo_k']}/{stats['n']} < {min_pkg_src_edited}")
    return {
        'decision': 'KEEP_ADAPTER' if not reasons else 'REJECT_ADAPTER',
        'passed': not reasons,
        'ctrl_solved': solved['ctrl_k'],
        'grpo_solved': solved['grpo_k'],
        'paired_wins': grpo_only,
        'paired_losses': ctrl_only,
        'net_paired_solves': net_paired_solves,
        'solved_mcnemar_p': solved['mcnemar_exact_p'],
        'grpo_pkg_src_edited': pkg_src['grpo_k'],
        'reasons': reasons,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-dir', type=Path, default=DEFAULT_PILOT_DIR)
    parser.add_argument('--ctrl-gen', type=Path, default=DEFAULT_CTRL_GEN)
    parser.add_argument('--ctrl-score', type=Path, default=DEFAULT_CTRL_SCORE)
    parser.add_argument('--grpo-gen', type=Path, default=DEFAULT_GRPO_GEN)
    parser.add_argument('--grpo-score', type=Path, default=DEFAULT_GRPO_SCORE)
    parser.add_argument('--gate-pilot', type=Path,
                        help='Run pre-registered training gate on a grpo-training.json file (exit 0=pass, 2=abort)')
    parser.add_argument('--gate-screening', action='store_true',
                        help='Run pre-registered 24-task screening keep/reject gate (exit 0=keep, 2=reject)')
    parser.add_argument('--json-out', type=Path)
    args = parser.parse_args(argv)

    if args.gate_pilot is not None:
        train = json.loads(args.gate_pilot.read_text(encoding='utf-8'))
        verdict = evaluate_pilot_gate(train)
        print(json.dumps(verdict, indent=2))
        return 0 if verdict['passed'] else 2

    if args.gate_screening:
        screen = analyze_paired_screening(args.ctrl_gen, args.ctrl_score, args.grpo_gen, args.grpo_score)
        verdict = evaluate_screening_gate(screen)
        print(json.dumps(verdict, indent=2))
        return 0 if verdict['passed'] else 2

    weights = analyze_adapter_weights(args.pilot_dir)
    grads = analyze_pilot_v5_gradients(args.pilot_dir)
    screen = analyze_paired_screening(args.ctrl_gen, args.ctrl_score, args.grpo_gen, args.grpo_score)
    print_report(weights, grads, screen)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({'weights': weights, 'gradients': grads, 'screening': screen}, indent=2) + '\n',
            encoding='utf-8',
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
