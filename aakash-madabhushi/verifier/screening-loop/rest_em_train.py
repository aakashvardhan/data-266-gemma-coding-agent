"""KL-anchored ReST-EM (Expectation-Maximization RL) + optional Contrastive DPO LoRA trainer."""

from __future__ import annotations

from contextlib import nullcontext
import copy
import gc
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import torch
from torch.nn import functional

from grpo_group import _accepts_mm_token_type_ids
from grpo_pilot import SEED, atomic_write_json, preflight_model, training_device_map


REST_EM_LORA_R = 8
REST_EM_LORA_ALPHA = 16
REST_EM_LR = 5e-6
REST_EM_WEIGHT_DECAY = 0.01
REST_EM_KL_COEF = 0.05
REST_EM_DPO_BETA = 0.1
REST_EM_DPO_LAMBDA = 0.25
REST_EM_MAX_GRAD_NORM = 0.5
REST_EM_MAX_LOG_RATIO = 20.0
REST_EM_EPOCHS = 2
REST_EM_GRAD_ACCUM = 4
REST_EM_MAX_KL_GATE = 0.15
LM_HEAD_CHUNK_TOKENS = 256


class RestEMError(RuntimeError):
    """Base error raised for unrecoverable ReST-EM training failures."""


class RestEMNumericalError(RestEMError):
    """Raised when log-probabilities, losses, or gradients become non-finite."""


def _resolve_causal_backbone(
    model: torch.nn.Module,
) -> tuple[torch.nn.Module, torch.nn.Module, float | None] | None:
    """Return (backbone, lm_head, final_logit_softcapping) when model exposes a CausalLM backbone."""
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    backbone = getattr(base, 'model', None)
    lm_head = getattr(base, 'lm_head', None)
    if not isinstance(backbone, torch.nn.Module) or not isinstance(lm_head, torch.nn.Module):
        return None
    cfg = getattr(base, 'config', None)
    text_cfg = cfg.get_text_config() if hasattr(cfg, 'get_text_config') else cfg
    softcap = getattr(text_cfg, 'final_logit_softcapping', None)
    return backbone, lm_head, (float(softcap) if softcap is not None else None)


def sequence_assistant_logps(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    lm_head_chunk_tokens: int = LM_HEAD_CHUNK_TOKENS,
) -> torch.Tensor:
    """Return 1D per-token log-probs strictly over unmasked assistant positions (labels != -100)."""
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError('input_ids must be a 2D tensor with batch size 1')
    if not isinstance(labels, torch.Tensor) or labels.shape != input_ids.shape:
        raise ValueError('labels must match input_ids shape')
    if input_ids.shape[1] < 2:
        raise ValueError('input_ids must have sequence length >= 2')

    shift_labels = labels[0, 1:]
    mask = shift_labels != -100
    if not bool(mask.any().item()):
        raise ValueError('labels contain zero unmasked assistant target tokens')

    resolved = _resolve_causal_backbone(model)
    if resolved is not None:
        # Compute lm_head + softcapping only over active assistant tokens in bounded chunks so
        # 6144 x 262144 fp32 logits (~18 GiB across softcap intermediates) are never materialized.
        backbone, lm_head, softcap = resolved
        backbone_kwargs: dict[str, Any] = {
            'input_ids': input_ids,
            'use_cache': False,
            'return_dict': True,
        }
        if _accepts_mm_token_type_ids(backbone) or _accepts_mm_token_type_ids(model):
            backbone_kwargs['mm_token_type_ids'] = torch.zeros_like(input_ids)
        hidden = backbone(**backbone_kwargs).last_hidden_state[0, :-1]
        active_hidden = hidden[mask.to(hidden.device)]
        active_targets = shift_labels[mask]

        def _chunk_logps(h_chunk: torch.Tensor, t_chunk: torch.Tensor) -> torch.Tensor:
            if hasattr(lm_head, 'weight') and not hasattr(lm_head, '_hf_hook'):
                h_chunk = h_chunk.to(lm_head.weight.device)
            chunk_logits = lm_head(h_chunk)
            if softcap is not None:
                chunk_logits = torch.tanh(chunk_logits / softcap) * softcap
            return -functional.cross_entropy(
                chunk_logits.float(), t_chunk.to(chunk_logits.device), reduction='none',
            )

        chunks = []
        n_active = active_hidden.shape[0]
        step = max(1, int(lm_head_chunk_tokens))
        use_ckpt = torch.is_grad_enabled() and active_hidden.requires_grad
        for start in range(0, n_active, step):
            h_chunk = active_hidden[start:start + step]
            t_chunk = active_targets[start:start + step]
            if use_ckpt:
                chunks.append(torch.utils.checkpoint.checkpoint(
                    _chunk_logps, h_chunk, t_chunk, use_reentrant=False,
                ))
            else:
                chunks.append(_chunk_logps(h_chunk, t_chunk))
        logps = torch.cat(chunks, dim=0)
    else:
        forward_kwargs: dict[str, Any] = {'input_ids': input_ids, 'use_cache': False}
        if _accepts_mm_token_type_ids(model):
            forward_kwargs['mm_token_type_ids'] = torch.zeros_like(input_ids)
        output = model(**forward_kwargs)
        raw_shift = output.logits[0, :-1]
        target_ids = shift_labels.to(raw_shift.device)
        active_mask = mask.to(raw_shift.device)
        active_logits = raw_shift[active_mask].float()
        active_targets = target_ids[active_mask]
        logps = -functional.cross_entropy(active_logits, active_targets, reduction='none')

    if not torch.isfinite(logps).all():
        raise RestEMNumericalError('Non-finite assistant log-probabilities')
    return logps


def compute_reference_logps(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    reference_logps_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute reference-policy assistant logps via caller hook or PEFT model.disable_adapter()."""
    if reference_logps_fn is not None:
        with torch.no_grad():
            ref = reference_logps_fn(input_ids, labels).detach()
    elif hasattr(model, 'disable_adapter'):
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad(), model.disable_adapter():
                ref = sequence_assistant_logps(model, input_ids, labels).detach()
        finally:
            model.train(was_training)
    else:
        raise ValueError('Reference logps require either reference_logps_fn or a PEFT model with disable_adapter()')
    if not torch.isfinite(ref).all():
        raise RestEMNumericalError('Non-finite reference log-probabilities')
    return ref


def compute_rest_em_example_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    kl_coef: float = REST_EM_KL_COEF,
    ref_logps: torch.Tensor | None = None,
    reference_logps_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    max_log_ratio: float = REST_EM_MAX_LOG_RATIO,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute KL-anchored ReST-EM loss: mean_asst_NLL + kl_coef * mean_asst(Schulman k3 KL)."""
    if isinstance(kl_coef, bool) or not isinstance(kl_coef, (int, float)) or not math.isfinite(kl_coef) or kl_coef < 0:
        raise ValueError('kl_coef must be a finite non-negative number')
    if isinstance(max_log_ratio, bool) or not isinstance(max_log_ratio, (int, float)) or not math.isfinite(max_log_ratio) or max_log_ratio <= 0:
        raise ValueError('max_log_ratio must be a finite positive number')

    cur_logps = sequence_assistant_logps(model, input_ids, labels)
    nll_loss = -cur_logps.mean()

    if kl_coef > 0.0:
        if ref_logps is None:
            ref_logps = compute_reference_logps(
                model, input_ids, labels, reference_logps_fn=reference_logps_fn,
            )
        log_r = (ref_logps.to(cur_logps.device) - cur_logps).clamp(-max_log_ratio, max_log_ratio)
        approx_kl = (log_r.exp() - log_r - 1.0).mean()
        kl_penalty = kl_coef * approx_kl
        total_loss = nll_loss + kl_penalty
        max_abs_lr = float(log_r.detach().abs().max().item())
        approx_kl_val = float(approx_kl.detach().item())
        kl_pen_val = float(kl_penalty.detach().item())
    else:
        total_loss = nll_loss
        max_abs_lr = 0.0
        approx_kl_val = 0.0
        kl_pen_val = 0.0

    if not torch.isfinite(total_loss):
        raise RestEMNumericalError('Non-finite ReST-EM loss')

    metrics = {
        'loss': float(total_loss.detach().item()),
        'nll_loss': float(nll_loss.detach().item()),
        'approx_kl': approx_kl_val,
        'kl_penalty': kl_pen_val,
        'max_abs_log_ratio': max_abs_lr,
        'assistant_tokens': int(cur_logps.numel()),
    }
    return total_loss, metrics


def compute_dpo_pair_loss(
    model: torch.nn.Module,
    chosen_ids: torch.Tensor,
    chosen_labels: torch.Tensor,
    rejected_ids: torch.Tensor,
    rejected_labels: torch.Tensor,
    *,
    beta: float = REST_EM_DPO_BETA,
    nll_coef: float = 0.0,
    ref_chosen_logps: torch.Tensor | None = None,
    ref_rejected_logps: torch.Tensor | None = None,
    reference_logps_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    max_log_ratio: float = REST_EM_MAX_LOG_RATIO,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Length-normalized contrastive DPO loss (+ optional RPO NLL anchor) on verified (y+, y-) pairs."""
    if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or beta <= 0:
        raise ValueError('beta must be a finite positive number')
    if isinstance(nll_coef, bool) or not isinstance(nll_coef, (int, float)) or not math.isfinite(nll_coef) or nll_coef < 0:
        raise ValueError('nll_coef must be a finite non-negative number')

    cur_pos = sequence_assistant_logps(model, chosen_ids, chosen_labels)
    cur_neg = sequence_assistant_logps(model, rejected_ids, rejected_labels)

    if ref_chosen_logps is None:
        ref_chosen_logps = compute_reference_logps(
            model, chosen_ids, chosen_labels, reference_logps_fn=reference_logps_fn,
        )
    if ref_rejected_logps is None:
        ref_rejected_logps = compute_reference_logps(
            model, rejected_ids, rejected_labels, reference_logps_fn=reference_logps_fn,
        )

    pos_delta = (cur_pos - ref_chosen_logps.to(cur_pos.device)).clamp(-max_log_ratio, max_log_ratio).mean()
    neg_delta = (cur_neg - ref_rejected_logps.to(cur_neg.device)).clamp(-max_log_ratio, max_log_ratio).mean()
    logits_margin = beta * (pos_delta - neg_delta)
    dpo_loss = -functional.logsigmoid(logits_margin)
    pos_nll = -cur_pos.mean()
    total_loss = dpo_loss + nll_coef * pos_nll

    if not torch.isfinite(total_loss):
        raise RestEMNumericalError('Non-finite DPO loss')

    metrics = {
        'loss': float(total_loss.detach().item()),
        'dpo_loss': float(dpo_loss.detach().item()),
        'chosen_nll': float(pos_nll.detach().item()),
        'chosen_margin': float((beta * pos_delta).detach().item()),
        'rejected_margin': float((beta * neg_delta).detach().item()),
        'reward_accuracy': 1.0 if float(logits_margin.detach().item()) > 0.0 else 0.0,
    }
    return total_loss, metrics


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def evaluate_m_step_gate(summary: dict[str, Any], *, max_kl: float = REST_EM_MAX_KL_GATE) -> dict[str, Any]:
    """Pre-registered Gate 1 check after M-step training before spending screening GPU."""
    steps = summary.get('steps') or []
    reasons = []
    if not steps:
        reasons.append('zero_optimizer_steps')
        return {'passed': False, 'reasons': reasons}
    epochs_present = sorted({int(s['epoch']) for s in steps if 'epoch' in s})
    if len(epochs_present) >= 2:
        first_ep = [s for s in steps if int(s.get('epoch', -1)) == epochs_present[0]]
        last_ep = [s for s in steps if int(s.get('epoch', -1)) == epochs_present[-1]]

        def _weighted_nll(group: list[dict[str, Any]]) -> float:
            weights = [max(1, int(s.get('assistant_tokens') or 1)) for s in group]
            return sum(float(s['nll_loss']) * w for s, w in zip(group, weights)) / float(sum(weights))

        initial_nll = _weighted_nll(first_ep)
        final_nll = _weighted_nll(last_ep)
    else:
        initial_nll = float(steps[0]['nll_loss'])
        final_nll = float(steps[-1]['nll_loss'])
    final_kl = float(steps[-1]['approx_kl'])
    if not (final_nll < initial_nll):
        reasons.append(f'nll_did_not_decrease (initial={initial_nll:.6f}, final={final_nll:.6f})')
    if final_kl > max_kl:
        reasons.append(f'final_approx_kl={final_kl:.6f} > {max_kl}')
    if summary.get('adapter_initial_sha256') and summary['adapter_initial_sha256'] == summary.get('adapter_final_sha256'):
        reasons.append('adapter_weights_unchanged')
    return {
        'passed': not reasons,
        'initial_nll': initial_nll,
        'final_nll': final_nll,
        'nll_delta': final_nll - initial_nll,
        'final_approx_kl': final_kl,
        'reasons': reasons,
    }


def train_rest_em_model(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    encoded_examples: list[dict[str, Any]],
    *,
    encoded_dpo_pairs: list[dict[str, Any]] | None = None,
    epochs: int = REST_EM_EPOCHS,
    grad_accum_steps: int = REST_EM_GRAD_ACCUM,
    kl_coef: float = REST_EM_KL_COEF,
    dpo_beta: float = REST_EM_DPO_BETA,
    dpo_lambda: float = 0.0,
    max_grad_norm: float = REST_EM_MAX_GRAD_NORM,
    max_log_ratio: float = REST_EM_MAX_LOG_RATIO,
    reference_logps_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    use_cosine_schedule: bool = True,
    rollback_on_error: bool = True,
    seed: int = SEED,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run deterministic KL-anchored ReST-EM (+ optional contrastive DPO) updates on tokenized trajectories."""
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError('ReST-EM requires trainable parameters')
    if not encoded_examples:
        raise ValueError('encoded_examples must be non-empty')
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError('epochs must be an integer >= 1')
    if isinstance(grad_accum_steps, bool) or not isinstance(grad_accum_steps, int) or grad_accum_steps < 1:
        raise ValueError('grad_accum_steps must be an integer >= 1')
    if isinstance(dpo_lambda, bool) or not isinstance(dpo_lambda, (int, float)) or not math.isfinite(dpo_lambda) or dpo_lambda < 0:
        raise ValueError('dpo_lambda must be a finite non-negative number')
    if isinstance(max_grad_norm, bool) or not isinstance(max_grad_norm, (int, float)) or not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError('max_grad_norm must be a finite positive number')

    target_device = device if device is not None else params[0].device
    pairs = list(encoded_dpo_pairs or ())

    # Precompute reference logps once before any weight update (saves compute & guarantees fixed pi_ref).
    cached_ref_pos: list[torch.Tensor | None] = []
    if kl_coef > 0.0:
        for ex in encoded_examples:
            inp = torch.tensor([ex['input_ids']], dtype=torch.long, device=target_device)
            lbl = torch.tensor([ex['labels']], dtype=torch.long, device=target_device)
            cached_ref_pos.append(
                compute_reference_logps(model, inp, lbl, reference_logps_fn=reference_logps_fn).cpu()
            )
            del inp, lbl
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
        print(json.dumps({'rest_em_ref_logps_cached': len(cached_ref_pos)}), flush=True)
    else:
        cached_ref_pos = [None] * len(encoded_examples)

    cached_ref_dpo: list[tuple[torch.Tensor, torch.Tensor]] = []
    if dpo_lambda > 0.0 and pairs:
        for pair in pairs:
            c_inp = torch.tensor([pair['chosen_input_ids']], dtype=torch.long, device=target_device)
            c_lbl = torch.tensor([pair['chosen_labels']], dtype=torch.long, device=target_device)
            r_inp = torch.tensor([pair['rejected_input_ids']], dtype=torch.long, device=target_device)
            r_lbl = torch.tensor([pair['rejected_labels']], dtype=torch.long, device=target_device)
            cached_ref_dpo.append((
                compute_reference_logps(model, c_inp, c_lbl, reference_logps_fn=reference_logps_fn).cpu(),
                compute_reference_logps(model, r_inp, r_lbl, reference_logps_fn=reference_logps_fn).cpu(),
            ))

    param_snapshot = [p.detach().clone() for p in params] if rollback_on_error else None
    optim_snapshot = copy.deepcopy(optimizer.state_dict()) if rollback_on_error else None
    base_lrs = [float(group['lr']) for group in optimizer.param_groups]

    n_ex = len(encoded_examples)
    steps_per_epoch = math.ceil(n_ex / grad_accum_steps)
    total_opt_steps = epochs * steps_per_epoch
    warmup_steps = max(1, total_opt_steps // 10) if total_opt_steps >= 4 else 0

    gen = torch.Generator().manual_seed(seed)
    model.train()
    step_logs: list[dict[str, Any]] = []
    global_step = 0

    try:
        for epoch in range(epochs):
            order = torch.randperm(n_ex, generator=gen).tolist()
            for chunk_start in range(0, n_ex, grad_accum_steps):
                chunk = order[chunk_start:chunk_start + grad_accum_steps]
                optimizer.zero_grad(set_to_none=True)
                if use_cosine_schedule:
                    for group, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
                        group['lr'] = _cosine_lr(global_step, total_opt_steps, base_lr, warmup_steps)

                chunk_loss = 0.0
                chunk_nll = 0.0
                chunk_kl = 0.0
                chunk_kl_pen = 0.0
                chunk_max_lr = 0.0
                chunk_asst_tokens = 0
                scale = 1.0 / len(chunk)

                for idx in chunk:
                    ex = encoded_examples[idx]
                    inp = torch.tensor([ex['input_ids']], dtype=torch.long, device=target_device)
                    lbl = torch.tensor([ex['labels']], dtype=torch.long, device=target_device)
                    ref_lp = cached_ref_pos[idx]
                    loss, m = compute_rest_em_example_loss(
                        model, inp, lbl,
                        kl_coef=kl_coef, ref_logps=ref_lp, max_log_ratio=max_log_ratio,
                    )
                    (loss * scale).backward()
                    chunk_loss += m['loss'] * scale
                    chunk_nll += m['nll_loss'] * scale
                    chunk_kl += m['approx_kl'] * scale
                    chunk_kl_pen += m['kl_penalty'] * scale
                    chunk_max_lr = max(chunk_max_lr, m['max_abs_log_ratio'])
                    chunk_asst_tokens += m['assistant_tokens']
                    del loss, inp, lbl
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                chunk_dpo_loss = 0.0
                chunk_dpo_acc = None
                if dpo_lambda > 0.0 and pairs:
                    pair_idx = global_step % len(pairs)
                    pair = pairs[pair_idx]
                    ref_c, ref_r = cached_ref_dpo[pair_idx]
                    c_inp = torch.tensor([pair['chosen_input_ids']], dtype=torch.long, device=target_device)
                    c_lbl = torch.tensor([pair['chosen_labels']], dtype=torch.long, device=target_device)
                    r_inp = torch.tensor([pair['rejected_input_ids']], dtype=torch.long, device=target_device)
                    r_lbl = torch.tensor([pair['rejected_labels']], dtype=torch.long, device=target_device)
                    dpo_loss, dm = compute_dpo_pair_loss(
                        model, c_inp, c_lbl, r_inp, r_lbl,
                        beta=dpo_beta, nll_coef=0.0,
                        ref_chosen_logps=ref_c, ref_rejected_logps=ref_r,
                        max_log_ratio=max_log_ratio,
                    )
                    (dpo_lambda * dpo_loss).backward()
                    chunk_dpo_loss = dm['dpo_loss']
                    chunk_dpo_acc = dm['reward_accuracy']
                    chunk_loss += dpo_lambda * dm['dpo_loss']

                try:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        params, max_norm=max_grad_norm, error_if_nonfinite=True,
                    )
                except RuntimeError as exc:
                    raise RestEMNumericalError(f'Non-finite ReST-EM gradient norm: {exc}') from exc
                grad_norm_val = float(grad_norm.item()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
                if not math.isfinite(chunk_loss) or not math.isfinite(grad_norm_val):
                    raise RestEMNumericalError('Non-finite ReST-EM step loss or gradient norm')

                optimizer.step()
                global_step += 1
                step_logs.append({
                    'step': global_step,
                    'epoch': epoch + 1,
                    'lr': float(optimizer.param_groups[0]['lr']),
                    'loss': chunk_loss,
                    'nll_loss': chunk_nll,
                    'approx_kl': chunk_kl,
                    'kl_penalty': chunk_kl_pen,
                    'dpo_loss': chunk_dpo_loss,
                    'dpo_reward_accuracy': chunk_dpo_acc,
                    'gradient_norm': grad_norm_val,
                    'max_abs_log_ratio': chunk_max_lr,
                    'assistant_tokens': chunk_asst_tokens,
                })
    except Exception:
        if rollback_on_error:
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                for param, saved in zip(params, param_snapshot, strict=True):
                    param.copy_(saved)
            optimizer.load_state_dict(optim_snapshot)
        raise

    summary = {
        'optimizer_steps': len(step_logs),
        'epochs': epochs,
        'grad_accum_steps': grad_accum_steps,
        'kl_coef': kl_coef,
        'dpo_lambda': dpo_lambda if pairs else 0.0,
        'dpo_beta': dpo_beta,
        'num_examples': n_ex,
        'num_dpo_pairs': len(pairs),
        'steps': step_logs,
    }
    summary['gate1'] = evaluate_m_step_gate(summary)
    return summary


def rest_em_device_map(devices: list[dict[str, Any]]) -> dict[str, int]:
    """Balance Gemma 4 31B layers across 4xL4 so GPU 0 (with 5.25 GiB fp32 embed_tokens) never OOMs."""
    base_map = training_device_map(devices)
    if set(base_map) == {''}:
        return base_map
    layer_devices = sorted({base_map[f'model.language_model.layers.{i}'] for i in range(60)})
    if len(layer_devices) != 4:
        return base_map
    # Balance 60 layers across 4xL4 accounting for GPU 0's 5.25 GiB fp32 embed_tokens/lm_head
    # and GPU 3's vision_tower/embed_vision/norm: 6 / 20 / 19 / 15.
    d0, d1, d2, d3 = layer_devices
    balanced = {
        'model.language_model.embed_tokens': d0,
        'lm_head': d0,
        'model.language_model.rotary_emb': d0,
        'model.language_model.norm': d3,
        'model.vision_tower': d3,
        'model.embed_vision': d3,
    }
    for layer in range(60):
        if layer < 6:
            balanced[f'model.language_model.layers.{layer}'] = d0
        elif layer < 26:
            balanced[f'model.language_model.layers.{layer}'] = d1
        elif layer < 45:
            balanced[f'model.language_model.layers.{layer}'] = d2
        else:
            balanced[f'model.language_model.layers.{layer}'] = d3
    return balanced


def run_rest_em_m_step(
    checkpoint: Path,
    model_reference: str,
    dataset_manifest_path: Path,
    output_dir: Path,
    *,
    round_num: int = 1,
    lora_r: int = REST_EM_LORA_R,
    lora_alpha: int = REST_EM_LORA_ALPHA,
    learning_rate: float = REST_EM_LR,
    epochs: int = REST_EM_EPOCHS,
    grad_accum_steps: int = REST_EM_GRAD_ACCUM,
    kl_coef: float = REST_EM_KL_COEF,
    dpo_lambda: float = 0.0,
    dpo_beta: float = REST_EM_DPO_BETA,
    max_seq_len: int = 4096,
    truncation: str = 'head',
    seed: int = SEED,
) -> dict[str, Any]:
    """Run one canonical ReST-EM M-step from base pi_0 on Kaggle 4xL4 and export LoRA adapter."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig, Gemma4ForConditionalGeneration

    from rest_em_dataset import load_frozen_dataset, tokenize_assistant_masked

    manifest, trajectories, dpo_pairs = load_frozen_dataset(dataset_manifest_path)
    if not manifest['gate0']['passed']:
        raise RestEMError(f"Gate 0 failed — refusing M-step GPU spend: {manifest['gate0']['reasons']}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    devices = []
    for index in range(torch.cuda.device_count()):
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        devices.append(dict(
            index=index, name=torch.cuda.get_device_name(index),
            free_bytes=free_bytes, total_bytes=total_bytes,
            bf16=torch.cuda.get_device_capability(index)[0] >= 8,
        ))
    device_map = rest_em_device_map(devices)
    atomic_write_json(output_dir / 'rest-em-hardware.json', {'devices': devices, 'device_map': device_map})

    # CPU tokenization + config validation before loading 31B weights.
    checkpoint = Path(checkpoint).resolve(strict=True)
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    text = config.text_config
    if text.num_hidden_layers != 60 or text.hidden_size != 5376 or text.attention_dropout != 0:
        raise ValueError('The loaded checkpoint did not match the Gemma 4 31B policy')
    targets = [
        f'model.language_model.layers.{layer}.self_attn.{projection}'
        for layer in range(text.num_hidden_layers) for projection in ('q_proj', 'o_proj')
    ]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)

    encoded_examples = []
    skipped_tokenization = []
    for row in trajectories:
        try:
            tok = tokenize_assistant_masked(
                row['messages'], tokenizer, max_seq_len=max_seq_len, truncation=truncation,
            )
            encoded_examples.append(tok | {'instance_id': row['instance_id'], 'diff_sha256': row['diff_sha256']})
        except ValueError as exc:
            skipped_tokenization.append({'instance_id': row['instance_id'], 'error': str(exc)})
    if not encoded_examples:
        raise RestEMError(
            f'No verified trajectories survived tokenization under max_seq_len={max_seq_len}: '
            f'{skipped_tokenization[:3]}'
        )
    print(json.dumps({
        'rest_em_tokenized': len(encoded_examples),
        'skipped': len(skipped_tokenization),
        'truncation': truncation,
        'max_seq_len': max_seq_len,
        'mean_tokens': round(sum(e['total_tokens'] for e in encoded_examples) / len(encoded_examples), 1),
        'mean_assistant_tokens': round(sum(e['assistant_tokens'] for e in encoded_examples) / len(encoded_examples), 1),
    }), flush=True)

    encoded_dpo = []
    if dpo_lambda > 0.0 and dpo_pairs:
        for pair in dpo_pairs:
            try:
                c_tok = tokenize_assistant_masked(
                    pair['chosen_messages'], tokenizer, max_seq_len=max_seq_len, truncation=truncation,
                )
                r_tok = tokenize_assistant_masked(
                    pair['rejected_messages'], tokenizer, max_seq_len=max_seq_len, truncation=truncation,
                )
                encoded_dpo.append({
                    'instance_id': pair['instance_id'],
                    'chosen_input_ids': c_tok['input_ids'],
                    'chosen_labels': c_tok['labels'],
                    'rejected_input_ids': r_tok['input_ids'],
                    'rejected_labels': r_tok['labels'],
                })
            except ValueError:
                continue
        print(json.dumps({'rest_em_dpo_tokenized': len(encoded_dpo), 'dpo_lambda': dpo_lambda}), flush=True)

    torch.manual_seed(seed + round_num)
    started = time.monotonic()
    used_indices = set(device_map.values())
    use_bf16 = all(row['bf16'] for row in devices if row['index'] in used_indices)
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = Gemma4ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=compute_dtype, device_map=device_map,
        quantization_config=quantization, local_files_only=True,
    )
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
    )
    # Canonical ReST-EM: always re-initialize fresh LoRA from base pi_0 at each EM round.
    model = get_peft_model(model, LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, bias='none',
        task_type='CAUSAL_LM', target_modules=targets,
    ))
    params = [(key, param) for key, param in model.named_parameters() if param.requires_grad]
    if len(params) != len(targets) * 2:
        raise ValueError('LoRA weights did not match the expected 120 language attention targets')

    def weight_digest() -> str:
        digest = sha256()
        for key, param in params:
            digest.update(key.encode('utf-8'))
            digest.update(param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    initial_digest = weight_digest()
    input_device = model.get_input_embeddings().weight.device
    optimizer = torch.optim.AdamW(
        (param for _, param in params), lr=learning_rate, weight_decay=REST_EM_WEIGHT_DECAY,
    )

    train_summary = train_rest_em_model(
        model, optimizer, encoded_examples,
        encoded_dpo_pairs=encoded_dpo,
        epochs=epochs, grad_accum_steps=grad_accum_steps,
        kl_coef=kl_coef, dpo_beta=dpo_beta, dpo_lambda=dpo_lambda,
        seed=seed + round_num, device=input_device,
    )
    final_digest = weight_digest()
    evidence = {
        'status': 'trained',
        'round': round_num,
        'model_reference': model_reference,
        'dataset_sha256': manifest['dataset_sha256'],
        'dpo_pairs_sha256': manifest['dpo_pairs_sha256'],
        'distinct_solved_issues': manifest['distinct_solved_issues'],
        'lora': {'r': lora_r, 'lora_alpha': lora_alpha, 'target_count': len(targets)},
        'learning_rate': learning_rate,
        'max_seq_len': max_seq_len,
        'skipped_tokenization': skipped_tokenization,
        'adapter_initial_sha256': initial_digest,
        'adapter_final_sha256': final_digest,
        'wall_seconds': time.monotonic() - started,
        **train_summary,
    }
    evidence['gate1'] = evaluate_m_step_gate(evidence)

    adapter_dir = output_dir / 'adapter'
    model.save_pretrained(adapter_dir, safe_serialization=True)
    with (adapter_dir / 'adapter_model.safetensors').open('rb') as handle:
        evidence['exported_adapter_sha256'] = file_digest(handle, 'sha256').hexdigest()
    if not evidence['gate1']['passed']:
        evidence['status'] = 'gate1_failed'

    atomic_write_json(output_dir / f'rest-em-mstep-r{round_num}.json', evidence)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return evidence
