"""One on-policy GRPO group with verifier rewards, numerical safeguards, and optional KL/Dr. GRPO."""

import asyncio
import copy
from hashlib import sha256
import inspect
import math

import torch
from torch.nn import functional
from transformers import GenerationConfig

GROUP_SIZE = 4
CLIP_RANGE = 0.2
CLIP_HIGH = 0.28
OPTIMIZER_STEPS = 2
MAX_LOG_RATIO = 20.0
MAX_GRAD_NORM = 0.5


class GRPOError(RuntimeError):
    """Base error raised for unrecoverable GRPO rollout or optimization failures."""


class GRPONumericalError(GRPOError):
    """Raised when log-probabilities, losses, or gradients become non-finite."""


def validate_verdict(verdict, *, allow_continuous=False):
    """Validate a verifier verdict dict and return its checked scalar reward or None."""
    binary_msg = 'Expected binary rewards or an invalid-verification result'
    continuous_msg = 'Expected continuous reward in [0.0, 1.0] or an invalid-verification result'
    if not isinstance(verdict, dict) or 'reward' not in verdict:
        raise ValueError(continuous_msg if allow_continuous else binary_msg)
    value = verdict['reward']
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(continuous_msg if allow_continuous else binary_msg)
    if allow_continuous:
        numeric = float(value)
        if not (0.0 <= numeric <= 1.0):
            raise ValueError(continuous_msg)
        return numeric
    if value not in (0, 1):
        raise ValueError(binary_msg)
    return value


def compute_advantages(rewards, *, mode='grpo', eps=1e-4):
    """Compute per-rollout advantages using standard GRPO or Dr. GRPO (no std scaling)."""
    if not isinstance(rewards, torch.Tensor) or rewards.ndim != 1 or rewards.numel() == 0:
        raise ValueError('rewards must be a non-empty 1D torch.Tensor')
    if not torch.isfinite(rewards).all():
        raise ValueError('rewards must contain only finite values')
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps < 0:
        raise ValueError('eps must be a finite non-negative number')
    values = rewards.to(dtype=torch.float32)
    centered = values - values.mean()
    if mode == 'grpo':
        return centered / (values.std(unbiased=False) + eps)
    if mode == 'dr_grpo':
        return centered
    raise ValueError(f'Unknown advantage mode: {mode!r}')


def _accepts_mm_token_type_ids(model):
    """Return True if model (or its unwrapped PEFT/Accelerate base) expects mm_token_type_ids."""
    config = getattr(model, 'config', None)
    if getattr(config, 'model_type', None) == 'gemma4':
        return True
    candidates = [model]
    base = getattr(model, 'base_model', None)
    if base is not None:
        candidates.append(base)
        inner = getattr(base, 'model', None)
        if inner is not None:
            candidates.append(inner)
    for target in candidates:
        for fn in (getattr(target, '_old_forward', None), getattr(target, 'forward', None)):
            if fn is None:
                continue
            try:
                if 'mm_token_type_ids' in inspect.signature(fn).parameters:
                    return True
            except (TypeError, ValueError):
                continue
    return False


def completion_logps(model, sequence, completion_tokens):
    if isinstance(completion_tokens, bool) or not isinstance(completion_tokens, int) or completion_tokens < 1:
        raise ValueError('completion_tokens must be a positive integer')
    if not isinstance(sequence, torch.Tensor) or sequence.ndim != 2 or sequence.shape[1] <= completion_tokens:
        raise ValueError('sequence must be a 2D tensor longer than completion_tokens')
    forward_kwargs = {'input_ids': sequence, 'use_cache': False, 'logits_to_keep': completion_tokens + 1}
    if _accepts_mm_token_type_ids(model):
        forward_kwargs['mm_token_type_ids'] = torch.zeros_like(sequence)
    output = model(**forward_kwargs)
    logits = output.logits[0, :-1].float()
    labels = sequence[0, -completion_tokens:].to(logits.device)
    logps = -functional.cross_entropy(logits, labels, reduction='none')
    if not torch.isfinite(logps).all():
        raise GRPONumericalError('Non-finite completion log-probabilities')
    return logps


async def train_group(
    model,
    optimizer,
    tokenizer,
    prompt_ids,
    score,
    max_completion_length,
    *,
    group_size=GROUP_SIZE,
    clip_range=CLIP_RANGE,
    clip_high=None,
    optimizer_steps=OPTIMIZER_STEPS,
    advantage_mode='grpo',
    kl_coef=0.0,
    reference_logps_fn=None,
    max_grad_norm=MAX_GRAD_NORM,
    max_log_ratio=MAX_LOG_RATIO,
    score_timeout_seconds=None,
    deduplicate_scores=True,
    allow_continuous_rewards=False,
    min_group_max_reward=None,
    rollback_on_error=True,
    temperature=1.0,
    top_p=1.0,
    token_length_norm='mean',
):
    """Sample fresh diffs, verify each, and update only from a valid non-constant group."""
    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise ValueError('GRPO requires trainable parameters')
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2:
        raise ValueError('group_size must be an integer >= 2')
    if isinstance(max_completion_length, bool) or not isinstance(max_completion_length, int) or max_completion_length < 1:
        raise ValueError('max_completion_length must be an integer >= 1')
    if isinstance(clip_range, bool) or not isinstance(clip_range, (int, float)) or not math.isfinite(clip_range) or clip_range <= 0:
        raise ValueError('clip_range must be a finite positive number')
    if clip_high is not None and (
        isinstance(clip_high, bool) or not isinstance(clip_high, (int, float))
        or not math.isfinite(clip_high) or clip_high <= 0
    ):
        raise ValueError('clip_high must be None or a finite positive number')
    if isinstance(optimizer_steps, bool) or not isinstance(optimizer_steps, int) or optimizer_steps < 1:
        raise ValueError('optimizer_steps must be an integer >= 1')
    if isinstance(kl_coef, bool) or not isinstance(kl_coef, (int, float)) or not math.isfinite(kl_coef) or kl_coef < 0:
        raise ValueError('kl_coef must be a finite non-negative number')
    if isinstance(max_grad_norm, bool) or not isinstance(max_grad_norm, (int, float)) or not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError('max_grad_norm must be a finite positive number')
    if isinstance(max_log_ratio, bool) or not isinstance(max_log_ratio, (int, float)) or not math.isfinite(max_log_ratio) or max_log_ratio <= 0:
        raise ValueError('max_log_ratio must be a finite positive number')
    if token_length_norm not in {'mean', 'dr_grpo'}:
        raise ValueError(f'Unknown token_length_norm: {token_length_norm!r}')
    if advantage_mode not in {'grpo', 'dr_grpo'}:
        raise ValueError(f'Unknown advantage_mode: {advantage_mode!r}')
    if score_timeout_seconds is not None and (
        isinstance(score_timeout_seconds, bool) or not isinstance(score_timeout_seconds, (int, float))
        or not math.isfinite(score_timeout_seconds) or score_timeout_seconds <= 0
    ):
        raise ValueError('score_timeout_seconds must be None or a finite positive number')
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be a finite positive number')
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
        raise ValueError('top_p must be a finite number in (0, 1]')
    if min_group_max_reward is not None and (
        isinstance(min_group_max_reward, bool) or not isinstance(min_group_max_reward, (int, float))
        or not math.isfinite(min_group_max_reward) or not (0.0 <= float(min_group_max_reward) <= 1.0)
    ):
        raise ValueError('min_group_max_reward must be None or a finite number in [0.0, 1.0]')

    generation = GenerationConfig(
        do_sample=True, temperature=temperature, top_p=top_p, top_k=0, use_cache=True,
        max_new_tokens=max_completion_length,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model.eval()
    sequences, candidates, verdicts = [], [], []
    verdict_cache = {}
    cache_hits = 0
    for _ in range(group_size):
        with torch.no_grad():
            sequence = model.generate(
                input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids),
                generation_config=generation,
            )
        completion = sequence[0, prompt_ids.shape[-1]:]
        if not completion.numel():
            raise GRPOError('The model generated no completion tokens')
        token_count = int(completion.numel())
        sequences.append((sequence, token_count))
        candidate = tokenizer.decode(completion, skip_special_tokens=True)
        candidates.append(candidate)
        digest = sha256(candidate.encode()).hexdigest()
        if deduplicate_scores and digest in verdict_cache:
            verdict = dict(verdict_cache[digest])
            verdict['cached_verdict'] = True
            cache_hits += 1
        else:
            try:
                coro = score(candidate)
                if score_timeout_seconds is not None:
                    verdict = await asyncio.wait_for(coro, timeout=score_timeout_seconds)
                else:
                    verdict = await coro
            except ValueError:
                raise
            except asyncio.TimeoutError as exc:
                verdict = {
                    'label': 'runner_error',
                    'reward': None,
                    'scorer_error': f'{type(exc).__name__}: {exc}',
                    'timed_out': True,
                }
            except Exception as exc:
                verdict = {
                    'label': 'runner_error',
                    'reward': None,
                    'scorer_error': f'{type(exc).__name__}: {exc}',
                    'timed_out': False,
                }
            validate_verdict(verdict, allow_continuous=allow_continuous_rewards)
            if deduplicate_scores:
                verdict_cache[digest] = dict(verdict)
        verdicts.append({
            **verdict,
            'completion_tokens': token_count,
            'completion_sha256': digest,
        })

    values = [validate_verdict(verdict, allow_continuous=allow_continuous_rewards) for verdict in verdicts]
    unique_completions = len({verdict['completion_sha256'] for verdict in verdicts})
    summary = {
        'rollouts': verdicts,
        'optimizer_steps': 0,
        'unique_completions': unique_completions,
        'cache_hits': cache_hits,
        'advantage_mode': advantage_mode,
        'skip_reason': None,
    }
    if None in values:
        summary['skip_reason'] = 'invalid_reward'
        return summary, candidates
    if max(values) - min(values) <= 1e-8:
        summary['skip_reason'] = 'zero_variance'
        return summary, candidates
    if min_group_max_reward is not None and max(values) + 1e-8 < float(min_group_max_reward):
        summary['skip_reason'] = 'below_min_reward'
        return summary, candidates

    rewards = torch.tensor(values, device=prompt_ids.device, dtype=torch.float32)
    advantages = compute_advantages(rewards, mode=advantage_mode)
    with torch.no_grad():
        previous = [completion_logps(model, sequence, count).detach() for sequence, count in sequences]
        if kl_coef > 0.0:
            if reference_logps_fn is not None:
                references = []
                for sequence, count in sequences:
                    ref_lp = reference_logps_fn(sequence, count).detach()
                    if not torch.isfinite(ref_lp).all():
                        raise GRPONumericalError('Non-finite reference log-probabilities')
                    references.append(ref_lp)
            else:
                references = previous
        else:
            references = [None] * group_size

    param_snapshot = [param.detach().clone() for param in params] if rollback_on_error else None
    optim_snapshot = copy.deepcopy(optimizer.state_dict()) if rollback_on_error else None

    # Gemma has no nonzero model dropout in this pilot. Train mode enables its checkpointing.
    model.train()
    low = 1.0 - clip_range
    high = 1.0 + (clip_range if clip_high is None else clip_high)
    losses = []
    try:
        for _ in range(optimizer_steps):
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            total_kl_penalty = 0.0
            total_approx_kl = 0.0
            total_clipped_tokens = 0
            total_tokens = 0
            max_abs_log_ratio = 0.0
            for (sequence, count), old_logps, ref_logps, advantage in zip(
                sequences, previous, references, advantages, strict=True,
            ):
                current_logps = completion_logps(model, sequence, count)
                raw_log_ratio = current_logps - old_logps.to(current_logps.device)
                step_max_lr = float(raw_log_ratio.detach().abs().max().item())
                if not math.isfinite(step_max_lr):
                    raise GRPONumericalError('Non-finite log-ratio')
                if step_max_lr > max_abs_log_ratio:
                    max_abs_log_ratio = step_max_lr
                log_ratio = raw_log_ratio.clamp(-max_log_ratio, max_log_ratio)
                ratio = log_ratio.exp()
                clipped = ratio.clamp(low, high)
                adv = advantage.to(ratio.device)
                surrogate = -torch.minimum(ratio * adv, clipped * adv)
                if token_length_norm == 'mean':
                    policy_loss = surrogate.mean() / group_size
                else:
                    policy_loss = surrogate.sum() / (max_completion_length * group_size)

                with torch.no_grad():
                    is_clipped = ((adv > 0) & (ratio > high)) | ((adv < 0) & (ratio < low))
                    total_clipped_tokens += int(is_clipped.sum().item())
                    total_tokens += int(ratio.numel())
                    total_approx_kl += float(((ratio - 1.0) - log_ratio).mean().item()) / group_size

                if kl_coef > 0.0:
                    log_r = (ref_logps.to(current_logps.device) - current_logps).clamp(-max_log_ratio, max_log_ratio)
                    kl = (log_r.exp() - log_r - 1.0).mean()
                    kl_term = kl_coef * kl / group_size
                    loss = policy_loss + kl_term
                    total_kl_penalty += float(kl_term.detach().item())
                else:
                    loss = policy_loss

                if not torch.isfinite(loss):
                    raise GRPONumericalError('Non-finite GRPO loss')
                loss.backward()
                total_loss += float(loss.item())

            try:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    params, max_norm=max_grad_norm, error_if_nonfinite=True,
                )
            except RuntimeError as exc:
                raise GRPONumericalError(f'Non-finite gradient norm: {exc}') from exc
            grad_norm_val = float(grad_norm.item()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
            if not math.isfinite(total_loss) or not math.isfinite(grad_norm_val):
                raise GRPONumericalError('Non-finite GRPO group loss')
            optimizer.step()
            losses.append({
                'loss': total_loss,
                'gradient_norm': grad_norm_val,
                'clip_fraction': total_clipped_tokens / max(1, total_tokens),
                'approx_kl': total_approx_kl,
                'kl_penalty': total_kl_penalty,
                'max_abs_log_ratio': max_abs_log_ratio,
            })
    except Exception:
        if rollback_on_error:
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                for param, saved in zip(params, param_snapshot, strict=True):
                    param.copy_(saved)
            optimizer.load_state_dict(optim_snapshot)
        raise

    summary.update(optimizer_steps=len(losses), optimization=losses)
    return summary, candidates
