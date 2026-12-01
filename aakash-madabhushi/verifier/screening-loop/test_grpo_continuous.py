"""Comprehensive continuous test suite for GRPO optimization, hardening, and rewards."""

import asyncio
import copy
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional

_MODULE_DIR = str(Path(__file__).resolve().parent)
if _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

from build_grpo_reward import (
    MAX_PATCH_BYTES,
    diff_text,
    normalize_plain_diff,
    normalize_prefixed_diff,
    shaped_reward,
    touches_protected_test_harness,
)
from grpo_group import (
    GRPOError,
    GRPONumericalError,
    completion_logps,
    compute_advantages,
    train_group,
    validate_verdict,
)
from grpo_pilot import atomic_write_json


class SimpleTokenizer:
    """Minimal tokenizer decoding 1-token or comma-separated multi-token completions."""

    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=True):
        flat = ids.tolist()
        if len(flat) == 1:
            return str(int(flat[0]))
        return ','.join(str(int(tok)) for tok in flat)


class CategoricalPolicy(torch.nn.Module):
    """Single-step or repeated-token categorical policy over a small action space."""

    def __init__(self, num_actions=2, init_logits=None):
        super().__init__()
        if init_logits is None:
            weights = torch.zeros(num_actions, dtype=torch.float32)
        else:
            weights = torch.tensor(init_logits, dtype=torch.float32)
        self.preferences = torch.nn.Parameter(weights)
        self.generation_config = SimpleNamespace(eos_token_id=None)

    def forward(self, input_ids, use_cache=False, logits_to_keep=1):
        logits = self.preferences.view(1, 1, -1).expand(1, logits_to_keep, -1)
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids, attention_mask, generation_config):
        probs = (self.preferences / generation_config.temperature).softmax(dim=0)
        sample = torch.multinomial(probs, generation_config.max_new_tokens, replacement=True).view(1, -1)
        return torch.cat((input_ids, sample), dim=1)


class ScriptedPolicy(CategoricalPolicy):
    """Policy that emits scripted token completions with optional logit shifts or faults."""

    def __init__(
        self,
        num_actions,
        scripted_completions,
        *,
        init_logits=None,
        eval_shift=None,
        train_shift_fn=None,
        nan_on_train_call=None,
        on_train_call=None,
    ):
        super().__init__(num_actions=num_actions, init_logits=init_logits)
        self.extra_bias = torch.nn.Parameter(torch.zeros(num_actions, dtype=torch.float32))
        self.scripted_completions = [list(seq) for seq in scripted_completions]
        self.eval_shift = None if eval_shift is None else torch.tensor(eval_shift, dtype=torch.float32)
        self.train_shift_fn = train_shift_fn
        self.nan_on_train_call = nan_on_train_call
        self.on_train_call = on_train_call
        self.generate_calls = 0
        self.train_forward_calls = 0

    def forward(self, input_ids, use_cache=False, logits_to_keep=1):
        base = self.preferences + self.extra_bias
        if self.training:
            self.train_forward_calls += 1
            if self.on_train_call is not None:
                self.on_train_call(self.train_forward_calls, self)
            if self.nan_on_train_call is not None and self.train_forward_calls >= self.nan_on_train_call:
                nan_logits = torch.full(
                    (1, logits_to_keep, base.numel()), float('nan'), dtype=base.dtype, device=base.device,
                )
                return SimpleNamespace(logits=nan_logits + base.view(1, 1, -1))
            if self.train_shift_fn is not None:
                shift = self.train_shift_fn(self.train_forward_calls)
                if shift is not None:
                    base = base + torch.tensor(shift, dtype=base.dtype, device=base.device)
        elif self.eval_shift is not None:
            base = base + self.eval_shift.to(base.device)
        logits = base.view(1, 1, -1).expand(1, logits_to_keep, -1)
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids, attention_mask, generation_config):
        seq = self.scripted_completions[self.generate_calls % len(self.scripted_completions)]
        self.generate_calls += 1
        if not seq:
            return input_ids.clone()
        completion = torch.tensor([seq], dtype=input_ids.dtype, device=input_ids.device)
        return torch.cat((input_ids, completion), dim=1)


class AutoregressiveSequencePolicy(torch.nn.Module):
    """Small causal GRU policy for multi-token sequence log-probs and GRPO training."""

    def __init__(self, vocab_size=4, hidden_size=16):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.gru = torch.nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.head = torch.nn.Linear(hidden_size, vocab_size)
        self.generation_config = SimpleNamespace(eos_token_id=None)

    def full_logits(self, input_ids):
        embedded = self.embed(input_ids)
        hidden, _ = self.gru(embedded)
        return self.head(hidden)

    def forward(self, input_ids, use_cache=False, logits_to_keep=None):
        logits = self.full_logits(input_ids)
        if logits_to_keep is not None:
            logits = logits[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids, attention_mask, generation_config):
        seq = input_ids.clone()
        for _ in range(generation_config.max_new_tokens):
            logits = self.forward(seq, use_cache=False, logits_to_keep=1).logits[0, -1]
            probs = (logits / generation_config.temperature).softmax(dim=-1)
            next_token = torch.multinomial(probs, 1).view(1, 1)
            seq = torch.cat((seq, next_token), dim=1)
        return seq


def _assert_optimizer_state_equal(test_case, state_a, state_b):
    test_case.assertEqual(state_a['param_groups'], state_b['param_groups'])
    test_case.assertEqual(set(state_a['state'].keys()), set(state_b['state'].keys()))
    for key in state_a['state']:
        entry_a = state_a['state'][key]
        entry_b = state_b['state'][key]
        test_case.assertEqual(set(entry_a.keys()), set(entry_b.keys()))
        for field in entry_a:
            val_a, val_b = entry_a[field], entry_b[field]
            if isinstance(val_a, torch.Tensor):
                test_case.assertIsInstance(val_b, torch.Tensor)
                test_case.assertTrue(
                    torch.equal(val_a, val_b),
                    f'Optimizer state tensor mismatch at param {key} field {field}',
                )
            else:
                test_case.assertEqual(val_a, val_b)


class GRPOValidationAndErrorHandlingTest(unittest.TestCase):
    def test_validate_verdict_binary_and_continuous_modes(self):
        # Binary mode accepts None, 0, 1 (with optional metadata keys).
        self.assertIsNone(validate_verdict({'reward': None}))
        self.assertEqual(validate_verdict({'reward': 0, 'label': 'apply_fail'}), 0)
        self.assertEqual(validate_verdict({'reward': 1, 'label': 'solved'}), 1)

        invalid_binary = [
            {'reward': True},
            {'reward': False},
            {'reward': 0.5},
            {'reward': -1},
            {'reward': 2},
            {'reward': float('nan')},
            {'reward': float('inf')},
            {'reward': float('-inf')},
            {'reward': '1'},
            {'reward': '0'},
            {'label': 'solved'},
            {},
            None,
            [1],
            1,
            'reward',
        ]
        for bad in invalid_binary:
            with self.subTest(mode='binary', bad=bad):
                with self.assertRaises(ValueError):
                    validate_verdict(bad)

        # Continuous mode accepts None and [0.0, 1.0] real numbers.
        self.assertIsNone(validate_verdict({'reward': None}, allow_continuous=True))
        for good in (0, 1, 0.0, 0.15, 0.35, 1.0):
            with self.subTest(mode='continuous_valid', good=good):
                val = validate_verdict({'reward': good}, allow_continuous=True)
                self.assertIsInstance(val, float)
                self.assertAlmostEqual(val, float(good))

        invalid_continuous = [
            {'reward': -0.01},
            {'reward': -1},
            {'reward': 1.01},
            {'reward': 2},
            {'reward': float('nan')},
            {'reward': float('inf')},
            {'reward': float('-inf')},
            {'reward': True},
            {'reward': False},
            {'reward': '0.5'},
            {'label': 'assertion_fail'},
            None,
        ]
        for bad in invalid_continuous:
            with self.subTest(mode='continuous_invalid', bad=bad):
                with self.assertRaises(ValueError):
                    validate_verdict(bad, allow_continuous=True)

    def test_compute_advantages_modes_and_validation(self):
        rewards = torch.tensor([0.0, 0.2, 0.6, 1.0], dtype=torch.float32)

        grpo_adv = compute_advantages(rewards, mode='grpo', eps=1e-4)
        expected_grpo = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-4)
        self.assertTrue(torch.allclose(grpo_adv.mean(), torch.tensor(0.0), atol=1e-6))
        self.assertTrue(torch.allclose(grpo_adv, expected_grpo, atol=1e-6))

        dr_adv = compute_advantages(rewards, mode='dr_grpo')
        expected_dr = rewards - rewards.mean()
        self.assertTrue(torch.allclose(dr_adv.mean(), torch.tensor(0.0), atol=1e-6))
        self.assertTrue(torch.allclose(dr_adv, expected_dr, atol=1e-6))

        with self.assertRaises(ValueError):
            compute_advantages(rewards, mode='unknown_mode')
        with self.assertRaises(ValueError):
            compute_advantages(torch.tensor([[0.0, 1.0]]))
        with self.assertRaises(ValueError):
            compute_advantages(torch.tensor(1.0))
        with self.assertRaises(ValueError):
            compute_advantages([0.0, 1.0])
        with self.assertRaises(ValueError):
            compute_advantages(torch.tensor([]))
        with self.assertRaises(ValueError):
            compute_advantages(torch.tensor([0.0, float('nan')]))
        with self.assertRaises(ValueError):
            compute_advantages(torch.tensor([0.0, float('inf')]))
        with self.assertRaises(ValueError):
            compute_advantages(rewards, eps=-1e-4)
        with self.assertRaises(ValueError):
            compute_advantages(rewards, eps=float('nan'))
        with self.assertRaises(ValueError):
            compute_advantages(rewards, eps=True)

    def test_completion_logps_matches_cross_entropy_and_guards_errors(self):
        torch.manual_seed(42)
        model = AutoregressiveSequencePolicy(vocab_size=5, hidden_size=12)
        model.eval()

        for completion_len in (1, 3, 7):
            with self.subTest(completion_len=completion_len):
                prompt_len = 3
                seq = torch.randint(0, 5, (1, prompt_len + completion_len))
                got = completion_logps(model, seq, completion_len)
                full = model.full_logits(seq)[0, :-1].float()
                targets = seq[0, 1:]
                expected = -functional.cross_entropy(full, targets, reduction='none')[-completion_len:]
                self.assertEqual(got.shape, (completion_len,))
                self.assertTrue(
                    torch.allclose(got, expected, atol=1e-5, rtol=1e-5),
                    f'Mismatch for length {completion_len}: {got} vs {expected}',
                )

        # Non-finite logits (NaN and Inf) must raise GRPONumericalError.
        for bad_val in (float('nan'), float('inf'), float('-inf')):
            with self.subTest(bad_val=bad_val):
                class BadLogitsModel:
                    def __call__(self, input_ids, use_cache, logits_to_keep):
                        return SimpleNamespace(
                            logits=torch.full((1, logits_to_keep, 4), bad_val),
                        )

                with self.assertRaises(GRPONumericalError):
                    completion_logps(BadLogitsModel(), torch.tensor([[0, 1, 2]]), 2)

        # Invalid completion_tokens or sequence shapes raise ValueError.
        seq = torch.tensor([[0, 1, 2]])
        for bad_tokens in (0, -1, True):
            with self.assertRaises(ValueError):
                completion_logps(model, seq, bad_tokens)
        with self.assertRaises(ValueError):
            completion_logps(model, seq, 3)  # len(seq) == completion_tokens (no prompt token)
        with self.assertRaises(ValueError):
            completion_logps(model, seq, 4)
        with self.assertRaises(ValueError):
            completion_logps(model, torch.tensor([0, 1, 2]), 1)

    def test_train_group_hyperparameter_guards(self):
        tokenizer = SimpleTokenizer()
        prompt_ids = torch.tensor([[0]])

        async def dummy_score(_candidate):
            return {'reward': 1}

        # Zero trainable params
        frozen = CategoricalPolicy(2)
        for p in frozen.parameters():
            p.requires_grad_(False)
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
        with self.assertRaises(ValueError):
            asyncio.run(train_group(frozen, opt, tokenizer, prompt_ids, dummy_score, 1))

        policy = CategoricalPolicy(2)
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)

        bad_kwargs_list = [
            {'group_size': 1},
            {'group_size': 0},
            {'group_size': True},
            {'clip_range': 0.0},
            {'clip_range': -0.2},
            {'clip_range': float('nan')},
            {'clip_high': 0.0},
            {'clip_high': -0.1},
            {'optimizer_steps': 0},
            {'kl_coef': -0.01},
            {'kl_coef': float('inf')},
            {'max_grad_norm': 0.0},
            {'max_log_ratio': 0.0},
            {'advantage_mode': 'invalid'},
            {'token_length_norm': 'sum'},
            {'score_timeout_seconds': 0.0},
            {'score_timeout_seconds': -1.0},
            {'temperature': 0.0},
            {'temperature': -0.5},
            {'top_p': 1.5},
            {'top_p': 0.0},
            {'min_group_max_reward': -0.01},
            {'min_group_max_reward': 1.01},
            {'min_group_max_reward': float('nan')},
            {'min_group_max_reward': True},
        ]
        for kwargs in bad_kwargs_list:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    asyncio.run(train_group(
                        policy, optimizer, tokenizer, prompt_ids, dummy_score, 1, **kwargs,
                    ))

        with self.assertRaises(ValueError):
            asyncio.run(train_group(policy, optimizer, tokenizer, prompt_ids, dummy_score, 0))

    def test_scorer_runtime_error_timeout_and_schema_validation(self):
        tokenizer = SimpleTokenizer()
        prompt_ids = torch.tensor([[0]])

        # 1. RuntimeError caught -> runner_error, reward=None, timed_out=False, weights untouched
        policy = ScriptedPolicy(2, [[0], [1], [0], [1]])
        before = [p.detach().clone() for p in policy.parameters()]
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)

        async def crashing_score(candidate):
            if candidate == '1':
                raise RuntimeError('sandbox crashed')
            return {'label': 'assertion_fail', 'reward': 0}

        summary, _ = asyncio.run(train_group(
            policy, optimizer, tokenizer, prompt_ids, crashing_score, 1, deduplicate_scores=False,
        ))
        self.assertEqual(summary['optimizer_steps'], 0)
        self.assertEqual(summary['skip_reason'], 'invalid_reward')
        errored = [r for r in summary['rollouts'] if r['reward'] is None]
        self.assertEqual(len(errored), 2)
        for row in errored:
            self.assertEqual(row['label'], 'runner_error')
            self.assertIsNone(row['reward'])
            self.assertFalse(row['timed_out'])
            self.assertIn('RuntimeError: sandbox crashed', row['scorer_error'])
        for p, saved in zip(policy.parameters(), before, strict=True):
            self.assertTrue(torch.equal(p, saved))

        # 2. Scorer timeout caught -> timed_out=True, reward=None, weights untouched
        policy_to = ScriptedPolicy(2, [[0], [1]])
        before_to = [p.detach().clone() for p in policy_to.parameters()]
        opt_to = torch.optim.SGD(policy_to.parameters(), lr=0.1)

        async def slow_score(candidate):
            if candidate == '1':
                await asyncio.sleep(0.25)
            return {'label': 'solved', 'reward': 1}

        summary_to, _ = asyncio.run(train_group(
            policy_to, opt_to, tokenizer, prompt_ids, slow_score, 1,
            group_size=2, score_timeout_seconds=0.05, deduplicate_scores=False,
        ))
        self.assertEqual(summary_to['optimizer_steps'], 0)
        self.assertEqual(summary_to['skip_reason'], 'invalid_reward')
        timed_out_rows = [r for r in summary_to['rollouts'] if r.get('timed_out')]
        self.assertEqual(len(timed_out_rows), 1)
        self.assertEqual(timed_out_rows[0]['label'], 'runner_error')
        self.assertIsNone(timed_out_rows[0]['reward'])
        for p, saved in zip(policy_to.parameters(), before_to, strict=True):
            self.assertTrue(torch.equal(p, saved))

        # 3. Invalid verdict schema raises ValueError immediately (fail-fast).
        for bad_verdict in ({'reward': 99}, {'wrong': 1}):
            with self.subTest(bad_verdict=bad_verdict):
                policy_bad = ScriptedPolicy(2, [[0], [1]])
                opt_bad = torch.optim.SGD(policy_bad.parameters(), lr=0.1)
                calls = 0

                async def bad_schema_score(_candidate):
                    nonlocal calls
                    calls += 1
                    return bad_verdict

                with self.assertRaises(ValueError):
                    asyncio.run(train_group(
                        policy_bad, opt_bad, tokenizer, prompt_ids, bad_schema_score, 1, group_size=2,
                    ))
                self.assertEqual(calls, 1)

    def test_empty_completion_raises_grpo_error(self):
        policy = ScriptedPolicy(2, [[]])
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)

        async def score(_candidate):
            return {'reward': 1}

        with self.assertRaises(GRPOError):
            asyncio.run(train_group(
                policy, optimizer, SimpleTokenizer(), torch.tensor([[0]]), score, 1, group_size=2,
            ))


class GRPONumericalStabilityAndRollbackTest(unittest.TestCase):
    def test_extreme_log_ratio_overflow_protection(self):
        # In eval & step 1, action 1 has logit -200 (log_p ~= -200).
        # On step 2 (train_forward_calls > group_size), action 1 jumps by +200 -> raw_log_ratio ~= +199.3,
        # where unclamped exp(+199.3) overflows float32 to inf and would produce NaN gradients.
        group_size = 4

        def step_shift(call_idx):
            if call_idx <= group_size:
                return [0.0, -200.0]
            return [0.0, 0.0]

        policy = ScriptedPolicy(
            2,
            [[0], [1], [0], [1]],
            eval_shift=[0.0, -200.0],
            train_shift_fn=step_shift,
        )
        optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-2)

        async def score(candidate):
            return {'reward': int(candidate)}

        summary, _ = asyncio.run(train_group(
            policy, optimizer, SimpleTokenizer(), torch.tensor([[0]]), score, 1,
            group_size=group_size, optimizer_steps=2, max_log_ratio=20.0,
        ))
        self.assertEqual(summary['optimizer_steps'], 2)
        for step_metrics in summary['optimization']:
            self.assertTrue(math.isfinite(step_metrics['loss']))
            self.assertTrue(math.isfinite(step_metrics['gradient_norm']))
            self.assertTrue(math.isfinite(step_metrics['approx_kl']))
        self.assertGreaterEqual(summary['optimization'][1]['max_abs_log_ratio'], 100.0)
        for param in policy.parameters():
            self.assertTrue(torch.isfinite(param).all())

    def test_atomic_rollback_on_step2_failure_restores_weights_and_optimizer_state(self):
        group_size = 4
        step1_mutated = False
        before_params = None

        def check_step1_mutated(call_idx, module):
            nonlocal step1_mutated
            if call_idx == group_size + 1:
                step1_mutated = any(
                    not torch.equal(p.detach(), saved)
                    for p, saved in zip(module.parameters(), before_params, strict=True)
                )

        policy = ScriptedPolicy(
            2,
            [[0], [1], [0], [1]],
            init_logits=[0.1, -0.2],
            nan_on_train_call=group_size + 1,
            on_train_call=check_step1_mutated,
        )
        optimizer = torch.optim.AdamW(policy.parameters(), lr=0.1)

        # Warm up AdamW so optimizer state tensors (step, exp_avg, exp_avg_sq) are populated.
        warm_loss = (policy.preferences.pow(2).sum() + policy.extra_bias.pow(2).sum()) * 0.5
        warm_loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        before_params = [p.detach().clone() for p in policy.parameters()]
        before_optim = copy.deepcopy(optimizer.state_dict())

        async def score(candidate):
            return {'reward': int(candidate)}

        with self.assertRaises(GRPONumericalError):
            asyncio.run(train_group(
                policy, optimizer, SimpleTokenizer(), torch.tensor([[0]]), score, 1,
                group_size=group_size, optimizer_steps=2, rollback_on_error=True,
            ))

        self.assertTrue(step1_mutated, 'Step 1 must mutate parameters before step 2 fails')
        for p, saved in zip(policy.parameters(), before_params, strict=True):
            self.assertTrue(torch.equal(p.detach(), saved))
        _assert_optimizer_state_equal(self, optimizer.state_dict(), before_optim)

    def test_rollback_disabled_preserves_step1_mutations_on_step2_failure(self):
        group_size = 4
        policy = ScriptedPolicy(
            2,
            [[0], [1], [0], [1]],
            init_logits=[0.1, -0.2],
            nan_on_train_call=group_size + 1,
        )
        optimizer = torch.optim.AdamW(policy.parameters(), lr=0.1)
        before_params = [p.detach().clone() for p in policy.parameters()]

        async def score(candidate):
            return {'reward': int(candidate)}

        with self.assertRaises(GRPONumericalError):
            asyncio.run(train_group(
                policy, optimizer, SimpleTokenizer(), torch.tensor([[0]]), score, 1,
                group_size=group_size, optimizer_steps=2, rollback_on_error=False,
            ))

        mutated = any(
            not torch.equal(p.detach(), saved)
            for p, saved in zip(policy.parameters(), before_params, strict=True)
        )
        self.assertTrue(mutated, 'rollback_on_error=False must leave step-1 updates in place')


class GRPOOptimizationMechanismsTest(unittest.TestCase):
    def test_duplicate_completion_verdict_caching(self):
        tokenizer = SimpleTokenizer()
        prompt_ids = torch.tensor([[0]])

        # Case A: 4 identical completions
        calls_dedup = 0

        async def score_dedup(candidate):
            nonlocal calls_dedup
            calls_dedup += 1
            return {'reward': int(candidate)}

        p_ident = ScriptedPolicy(2, [[1], [1], [1], [1]])
        opt_ident = torch.optim.SGD(p_ident.parameters(), lr=0.1)
        res_ident, _ = asyncio.run(train_group(
            p_ident, opt_ident, tokenizer, prompt_ids, score_dedup, 1,
            group_size=4, deduplicate_scores=True,
        ))
        self.assertEqual(calls_dedup, 1)
        self.assertEqual(res_ident['unique_completions'], 1)
        self.assertEqual(res_ident['cache_hits'], 3)
        self.assertEqual(sum(1 for r in res_ident['rollouts'] if r.get('cached_verdict')), 3)

        # Case B: 2 unique completions repeated ([0, 1, 0, 1]) with dedup ON vs OFF
        calls_on = 0

        async def score_on(candidate):
            nonlocal calls_on
            calls_on += 1
            return {'reward': int(candidate)}

        p_on = ScriptedPolicy(2, [[0], [1], [0], [1]])
        opt_on = torch.optim.SGD(p_on.parameters(), lr=0.1)
        res_on, _ = asyncio.run(train_group(
            p_on, opt_on, tokenizer, prompt_ids, score_on, 1,
            group_size=4, deduplicate_scores=True,
        ))
        self.assertEqual(calls_on, 2)
        self.assertEqual(res_on['unique_completions'], 2)
        self.assertEqual(res_on['cache_hits'], 2)
        self.assertEqual(res_on['optimizer_steps'], 2)

        calls_off = 0

        async def score_off(candidate):
            nonlocal calls_off
            calls_off += 1
            return {'reward': int(candidate)}

        p_off = ScriptedPolicy(2, [[0], [1], [0], [1]])
        opt_off = torch.optim.SGD(p_off.parameters(), lr=0.1)
        res_off, _ = asyncio.run(train_group(
            p_off, opt_off, tokenizer, prompt_ids, score_off, 1,
            group_size=4, deduplicate_scores=False,
        ))
        self.assertEqual(calls_off, 4)
        self.assertEqual(res_off['unique_completions'], 2)
        self.assertEqual(res_off['cache_hits'], 0)

    def test_asymmetric_dapo_clipping_clip_high(self):
        # 3 actions: eval probs = [0.25, 0.25, 0.50]; train probs = [0.25, 0.31, 0.44].
        # For action 0 (reward=0, adv<0): ratio = 0.25 / 0.25 = 1.00 (never clipped).
        # For action 1 (reward=1, adv>0): ratio = 0.31 / 0.25 = 1.24 (in (1.20, 1.28)).
        eval_logits = [math.log(0.25), math.log(0.25), math.log(0.50)]
        train_logits_124 = [math.log(0.25), math.log(0.31), math.log(0.44)]
        shift_124 = [t - e for t, e in zip(train_logits_124, eval_logits, strict=True)]

        async def score(candidate):
            return {'reward': 1 if candidate == '1' else 0}

        # Symmetric clipping (clip_high=None -> high=1.20): ratio 1.24 IS clipped (2/4 tokens = 0.5).
        p_sym = ScriptedPolicy(3, [[0], [1], [0], [1]], init_logits=eval_logits, train_shift_fn=lambda _: shift_124)
        opt_sym = torch.optim.SGD(p_sym.parameters(), lr=0.05)
        res_sym, _ = asyncio.run(train_group(
            p_sym, opt_sym, SimpleTokenizer(), torch.tensor([[0]]), score, 1,
            group_size=4, optimizer_steps=1, clip_range=0.2, clip_high=None,
        ))
        self.assertAlmostEqual(res_sym['optimization'][0]['clip_fraction'], 0.5, places=6)

        # Asymmetric DAPO clipping (clip_high=0.28 -> high=1.28): ratio 1.24 is NOT clipped (0.0).
        p_dapo = ScriptedPolicy(3, [[0], [1], [0], [1]], init_logits=eval_logits, train_shift_fn=lambda _: shift_124)
        opt_dapo = torch.optim.SGD(p_dapo.parameters(), lr=0.05)
        res_dapo, _ = asyncio.run(train_group(
            p_dapo, opt_dapo, SimpleTokenizer(), torch.tensor([[0]]), score, 1,
            group_size=4, optimizer_steps=1, clip_range=0.2, clip_high=0.28,
        ))
        self.assertAlmostEqual(res_dapo['optimization'][0]['clip_fraction'], 0.0, places=6)

        # Above clip_high=0.28 (ratio = 0.33 / 0.25 = 1.32 > 1.28): clipping engages (0.5).
        train_logits_132 = [math.log(0.25), math.log(0.33), math.log(0.42)]
        shift_132 = [t - e for t, e in zip(train_logits_132, eval_logits, strict=True)]
        p_above = ScriptedPolicy(3, [[0], [1], [0], [1]], init_logits=eval_logits, train_shift_fn=lambda _: shift_132)
        opt_above = torch.optim.SGD(p_above.parameters(), lr=0.05)
        res_above, _ = asyncio.run(train_group(
            p_above, opt_above, SimpleTokenizer(), torch.tensor([[0]]), score, 1,
            group_size=4, optimizer_steps=1, clip_range=0.2, clip_high=0.28,
        ))
        self.assertAlmostEqual(res_above['optimization'][0]['clip_fraction'], 0.5, places=6)

    def test_kl_regularization_penalizes_divergence_from_reference(self):
        ref_model = CategoricalPolicy(2, init_logits=[0.0, 0.0])
        ref_model.eval()
        ref_probs = ref_model.preferences.detach().softmax(dim=0)

        def ref_logps_fn(sequence, count):
            with torch.no_grad():
                return completion_logps(ref_model, sequence, count)

        async def score(candidate):
            return {'reward': int(candidate)}

        def run_with_kl(kl_coef):
            policy = ScriptedPolicy(2, [[0], [1], [0], [1]], init_logits=[0.0, 0.0])
            optimizer = torch.optim.SGD(policy.parameters(), lr=0.4)
            last_summary = None
            for _ in range(4):
                last_summary, _ = asyncio.run(train_group(
                    policy, optimizer, SimpleTokenizer(), torch.tensor([[0]]), score, 1,
                    group_size=4, optimizer_steps=2, kl_coef=kl_coef, reference_logps_fn=ref_logps_fn,
                ))
            probs = (policy.preferences + policy.extra_bias).detach().softmax(dim=0)
            kl_from_ref = float((probs * (probs.log() - ref_probs.log())).sum().item())
            return last_summary, kl_from_ref

        summary_no_kl, kl_no_reg = run_with_kl(0.0)
        summary_low_kl, kl_low_reg = run_with_kl(0.2)
        summary_high_kl, kl_high_reg = run_with_kl(4.0)

        self.assertEqual(summary_no_kl['optimization'][-1]['kl_penalty'], 0.0)
        self.assertGreater(summary_low_kl['optimization'][-1]['kl_penalty'], 0.0)
        self.assertGreater(summary_high_kl['optimization'][-1]['kl_penalty'], 0.0)
        self.assertLess(kl_low_reg, kl_no_reg)
        self.assertLess(kl_high_reg, kl_low_reg)

        # Non-finite reference_logps_fn must raise GRPONumericalError.
        policy_bad_ref = ScriptedPolicy(2, [[0], [1]])
        opt_bad_ref = torch.optim.SGD(policy_bad_ref.parameters(), lr=0.1)
        with self.assertRaises(GRPONumericalError):
            asyncio.run(train_group(
                policy_bad_ref, opt_bad_ref, SimpleTokenizer(), torch.tensor([[0]]), score, 1,
                group_size=2, kl_coef=0.1,
                reference_logps_fn=lambda seq, count: torch.full((count,), float('nan')),
            ))

    def test_dr_grpo_unscaled_advantages_and_constant_denominator_length_norm(self):
        def grad_norm_for(seq_len, token_length_norm, max_completion_length=8, reward_scale=1.0):
            policy = ScriptedPolicy(2, [[0] * seq_len, [1] * seq_len])
            optimizer = torch.optim.SGD(policy.parameters(), lr=0.05)

            async def scaled_score(candidate):
                first = int(candidate.split(',')[0])
                return {'reward': reward_scale * float(first)}

            res, _ = asyncio.run(train_group(
                policy, optimizer, SimpleTokenizer(), torch.tensor([[0]]), scaled_score,
                max_completion_length,
                group_size=2, optimizer_steps=1,
                advantage_mode='dr_grpo', token_length_norm=token_length_norm,
                allow_continuous_rewards=True,
                max_grad_norm=100.0,
            ))
            return res

        res_short_dr = grad_norm_for(2, 'dr_grpo')
        res_long_dr = grad_norm_for(6, 'dr_grpo')
        self.assertEqual(res_short_dr['advantage_mode'], 'dr_grpo')
        self.assertEqual(res_short_dr['optimizer_steps'], 1)
        g_short = res_short_dr['optimization'][0]['gradient_norm']
        g_long = res_long_dr['optimization'][0]['gradient_norm']
        # 6-token sequence has 3x the sum of identical per-token surrogates over constant denominator.
        self.assertAlmostEqual(g_long / g_short, 3.0, places=5)

        # Under 'mean' length norm, length 2 and length 6 have identical gradient norms.
        g_short_mean = grad_norm_for(2, 'mean')['optimization'][0]['gradient_norm']
        g_long_mean = grad_norm_for(6, 'mean')['optimization'][0]['gradient_norm']
        self.assertAlmostEqual(g_long_mean / g_short_mean, 1.0, places=5)

        # Under Dr. GRPO (no std scaling), doubling reward scale doubles gradient norm.
        g_half = grad_norm_for(2, 'dr_grpo', reward_scale=0.4)['optimization'][0]['gradient_norm']
        g_full = grad_norm_for(2, 'dr_grpo', reward_scale=0.8)['optimization'][0]['gradient_norm']
        self.assertAlmostEqual(g_full / g_half, 2.0, places=5)

    def test_zero_variance_skips_update_for_all_zero_and_all_one_groups(self):
        for constant_reward in (0, 1):
            with self.subTest(constant_reward=constant_reward):
                policy = ScriptedPolicy(2, [[0], [1], [0], [1]], init_logits=[0.3, -0.4])
                before = [p.detach().clone() for p in policy.parameters()]
                optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)

                async def const_score(_candidate):
                    return {'reward': constant_reward}

                summary, _ = asyncio.run(train_group(
                    policy, optimizer, SimpleTokenizer(), torch.tensor([[0]]), const_score, 1, group_size=4,
                ))
                self.assertEqual(summary['optimizer_steps'], 0)
                self.assertEqual(summary['skip_reason'], 'zero_variance')
                for p, saved in zip(policy.parameters(), before, strict=True):
                    self.assertTrue(torch.equal(p.detach(), saved))

    def test_multimodal_gemma4_peft_wrapper_receives_mm_token_type_ids(self):
        class Gemma4LikeInner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.preferences = torch.nn.Parameter(torch.zeros(2))
                self.generation_config = SimpleNamespace(eos_token_id=None)
                self.seen_mm = []

            def forward(self, input_ids, use_cache=False, logits_to_keep=0, mm_token_type_ids=None):
                if self.training and mm_token_type_ids is None:
                    raise ValueError('`mm_token_type_ids` is required as a model input when training')
                self.seen_mm.append(mm_token_type_ids)
                return SimpleNamespace(logits=self.preferences.expand(1, logits_to_keep, 2))

            def generate(self, input_ids, attention_mask, generation_config):
                sample = torch.multinomial(self.preferences.softmax(dim=0), 1).view(1, 1)
                return torch.cat((input_ids, sample), dim=1)

        class PeftLikeWrapper(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.base_model = SimpleNamespace(model=inner)
                self.generation_config = inner.generation_config

            def forward(self, *args, **kwargs):
                return self.base_model.model(*args, **kwargs)

            def generate(self, *args, **kwargs):
                return self.base_model.model.generate(*args, **kwargs)

            def parameters(self, recurse=True):
                return self.base_model.model.parameters(recurse=recurse)

            def train(self, mode=True):
                self.base_model.model.train(mode)
                return super().train(mode)

        torch.manual_seed(20261125)
        inner = Gemma4LikeInner()
        wrapped = PeftLikeWrapper(inner)
        optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.1)

        async def score(candidate):
            return {'reward': int(candidate)}

        summary, _ = asyncio.run(train_group(
            wrapped, optimizer, SimpleTokenizer(), torch.tensor([[0]]), score, 1,
        ))
        self.assertEqual(summary['optimizer_steps'], 2)
        self.assertGreater(len(inner.seen_mm), 0)
        self.assertTrue(all(t is not None and torch.equal(t, torch.zeros_like(t)) for t in inner.seen_mm))


class GRPOContinuousConvergenceTest(unittest.TestCase):
    def test_continuous_binary_grpo_convergence_20_steps(self):
        torch.manual_seed(20261125)
        policy = CategoricalPolicy(num_actions=4)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=0.18)
        tokenizer = SimpleTokenizer()
        prompt_ids = torch.tensor([[0]])
        max_grad_norm = 0.5

        async def score(candidate):
            return {'reward': 1 if candidate == '3' else 0}

        step_mean_rewards = []
        total_opt_steps = 0
        for _ in range(20):
            summary, _ = asyncio.run(train_group(
                policy, optimizer, tokenizer, prompt_ids, score, 1,
                group_size=6, optimizer_steps=2, max_grad_norm=max_grad_norm,
            ))
            rewards = [r['reward'] for r in summary['rollouts']]
            step_mean_rewards.append(sum(rewards) / len(rewards))
            if summary['optimizer_steps'] > 0:
                total_opt_steps += summary['optimizer_steps']
                for step_info in summary['optimization']:
                    self.assertTrue(math.isfinite(step_info['loss']))
                    self.assertTrue(math.isfinite(step_info['gradient_norm']))
                # Verify gradients applied to optimizer were clipped to <= max_grad_norm.
                clipped_norm = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in policy.parameters()))
                self.assertLessEqual(clipped_norm, max_grad_norm + 1e-5)

        final_probs = policy.preferences.detach().softmax(dim=0)
        self.assertGreater(total_opt_steps, 0)
        self.assertGreater(final_probs[3].item(), 0.80)
        self.assertGreater(sum(step_mean_rewards[-5:]) / 5.0, sum(step_mean_rewards[:5]) / 5.0)

    def test_continuous_shaped_reward_rescues_binary_starved_regime(self):
        tokenizer = SimpleTokenizer()
        prompt_ids = torch.tensor([[0]])

        # Action 0: apply_fail (0.0), Action 1: assertion_fail partial fix (0.35), Action 2: apply_fail (0.0)
        async def binary_score(candidate):
            label = 'assertion_fail' if candidate == '1' else 'apply_fail'
            return {'label': label, 'reward': 0}

        async def shaped_score(candidate):
            if candidate == '1':
                return {'label': 'assertion_fail', 'reward': 0.35}
            return {'label': 'apply_fail', 'reward': 0.0}

        # Binary GRPO gets 0 optimizer steps across 10 iterations (always zero_variance).
        torch.manual_seed(20261125)
        bin_policy = CategoricalPolicy(num_actions=3)
        bin_opt = torch.optim.AdamW(bin_policy.parameters(), lr=0.2)
        bin_steps = 0
        for _ in range(10):
            res, _ = asyncio.run(train_group(
                bin_policy, bin_opt, tokenizer, prompt_ids, binary_score, 1,
                group_size=6, allow_continuous_rewards=False,
            ))
            self.assertEqual(res['skip_reason'], 'zero_variance')
            bin_steps += res['optimizer_steps']
        self.assertEqual(bin_steps, 0)
        self.assertTrue(torch.equal(bin_policy.preferences.detach(), torch.zeros(3)))

        # Shaped GRPO with Dr. GRPO drives probability of partial-fix action from ~0.33 to > 0.75.
        torch.manual_seed(20261125)
        shaped_policy = CategoricalPolicy(num_actions=3)
        initial_prob = shaped_policy.preferences.detach().softmax(dim=0)[1].item()
        self.assertAlmostEqual(initial_prob, 1.0 / 3.0, places=5)
        shaped_opt = torch.optim.AdamW(shaped_policy.parameters(), lr=0.25)
        shaped_steps = 0
        for _ in range(15):
            res, _ = asyncio.run(train_group(
                shaped_policy, shaped_opt, tokenizer, prompt_ids, shaped_score, 1,
                group_size=6, optimizer_steps=2,
                advantage_mode='dr_grpo', allow_continuous_rewards=True,
            ))
            shaped_steps += res['optimizer_steps']
        final_prob = shaped_policy.preferences.detach().softmax(dim=0)[1].item()
        self.assertGreater(shaped_steps, 0)
        self.assertGreater(final_prob, 0.75)

    def test_continuous_multitoken_autoregressive_sequence_policy_15_steps(self):
        torch.manual_seed(20261125)
        policy = AutoregressiveSequencePolicy(vocab_size=4, hidden_size=16)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=0.04)
        tokenizer = SimpleTokenizer()
        prompt_ids = torch.tensor([[0]])
        target = [1, 2, 1, 2]

        def token_match_reward(candidate):
            tokens = [int(t) for t in candidate.split(',')]
            matches = sum(a == b for a, b in zip(tokens, target, strict=True))
            return matches / len(target)

        async def score(candidate):
            return {'reward': token_match_reward(candidate)}

        def estimate_expected_reward():
            policy.eval()
            gen_cfg = SimpleNamespace(max_new_tokens=4, temperature=1.0)
            total = 0.0
            n_eval = 48
            with torch.no_grad():
                for _ in range(n_eval):
                    seq = policy.generate(prompt_ids, torch.ones_like(prompt_ids), gen_cfg)
                    cand = tokenizer.decode(seq[0, 1:])
                    total += token_match_reward(cand)
            return total / n_eval

        before_reward = estimate_expected_reward()

        for _ in range(15):
            summary, _ = asyncio.run(train_group(
                policy, optimizer, tokenizer, prompt_ids, score, 4,
                group_size=6, optimizer_steps=2, allow_continuous_rewards=True,
            ))
            for step_info in summary.get('optimization', ()):
                self.assertTrue(math.isfinite(step_info['loss']))
                self.assertTrue(math.isfinite(step_info['gradient_norm']))

        after_reward = estimate_expected_reward()
        for param in policy.parameters():
            self.assertTrue(torch.isfinite(param).all())
        self.assertGreater(after_reward, before_reward + 0.30)
        self.assertGreater(after_reward, 0.70)

    def test_continuous_noise_and_fault_injection_resilience_15_steps(self):
        torch.manual_seed(20261125)
        policy = CategoricalPolicy(num_actions=4)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=0.22)
        tokenizer = SimpleTokenizer()
        prompt_ids = torch.tensor([[0]])

        # Inject faults on 4 of 15 steps (~26.7%): 2 runner_error verdicts + 2 scorer exceptions.
        runner_error_steps = {2, 10}
        exception_steps = {6, 13}
        skipped_fault_steps = 0

        for step in range(15):
            before = policy.preferences.detach().clone()
            call_num = 0

            async def flaky_score(candidate, step_idx=step):
                nonlocal call_num
                call_num += 1
                if step_idx in runner_error_steps and call_num == 1:
                    return {'label': 'runner_error', 'reward': None}
                if step_idx in exception_steps and call_num == 1:
                    raise RuntimeError(f'transient container failure on step {step_idx}')
                return {'reward': 1 if candidate == '2' else 0}

            summary, _ = asyncio.run(train_group(
                policy, optimizer, tokenizer, prompt_ids, flaky_score, 1,
                group_size=6, optimizer_steps=2, deduplicate_scores=False,
            ))
            if step in runner_error_steps or step in exception_steps:
                skipped_fault_steps += 1
                self.assertEqual(summary['optimizer_steps'], 0)
                self.assertEqual(summary['skip_reason'], 'invalid_reward')
                self.assertTrue(torch.equal(policy.preferences.detach(), before))

        self.assertEqual(skipped_fault_steps, 4)
        final_prob = policy.preferences.detach().softmax(dim=0)[2].item()
        self.assertGreater(final_prob, 0.75)

    def test_deterministic_seed_reproducibility(self):
        tokenizer = SimpleTokenizer()
        prompt_ids = torch.tensor([[0]])

        async def score(candidate):
            return {'reward': 1 if candidate == '1' else 0}

        def run_eight_steps():
            torch.manual_seed(20261125)
            policy = CategoricalPolicy(num_actions=4)
            optimizer = torch.optim.AdamW(policy.parameters(), lr=0.15)
            traces = []
            for _ in range(8):
                summary, _ = asyncio.run(train_group(
                    policy, optimizer, tokenizer, prompt_ids, score, 1,
                    group_size=6, optimizer_steps=2,
                ))
                traces.append(summary.get('optimization', []))
            return [p.detach().clone() for p in policy.parameters()], traces

        params_a, traces_a = run_eight_steps()
        params_b, traces_b = run_eight_steps()

        for pa, pb in zip(params_a, params_b, strict=True):
            self.assertTrue(torch.equal(pa, pb))
        self.assertEqual(traces_a, traces_b)


class GRPORewardAndDiffHardeningTest(unittest.TestCase):
    def test_shaped_reward_monotonicity_fallbacks_and_errors(self):
        base = {'tests': 6, 'failures': 4, 'errors': 0, 'skipped': 0}

        r_empty = shaped_reward('empty')
        r_apply = shaped_reward('apply_fail')
        r_no_prog = shaped_reward('assertion_fail', junit_counts={'failures': 4}, base_junit_counts=base)
        r_half = shaped_reward('assertion_fail', junit_counts={'failures': 2}, base_junit_counts=base)
        r_full = shaped_reward('assertion_fail', junit_counts={'failures': 0}, base_junit_counts=base)
        r_solved = shaped_reward('solved')
        r_err = shaped_reward('runner_error')

        self.assertEqual(r_empty, {'label': 'empty', 'reward': 0.0, 'binary_reward': 0})
        self.assertEqual(r_apply, {'label': 'apply_fail', 'reward': 0.0, 'binary_reward': 0})
        self.assertEqual(r_no_prog, {'label': 'assertion_fail', 'reward': 0.15, 'binary_reward': 0})
        self.assertEqual(r_half, {'label': 'assertion_fail', 'reward': 0.325, 'binary_reward': 0})
        self.assertEqual(r_full, {'label': 'assertion_fail', 'reward': 0.5, 'binary_reward': 0})
        self.assertEqual(r_solved, {'label': 'solved', 'reward': 1.0, 'binary_reward': 1})
        self.assertEqual(r_err, {'label': 'runner_error', 'reward': None, 'binary_reward': None})

        self.assertEqual(r_empty['reward'], r_apply['reward'])
        self.assertLess(r_apply['reward'], r_no_prog['reward'])
        self.assertLess(r_no_prog['reward'], r_half['reward'])
        self.assertLess(r_half['reward'], r_full['reward'])
        self.assertLess(r_full['reward'], r_solved['reward'])

        # Fallback pass-fraction when base_junit_counts is None: (10 - 2 - 0 - 2) / (10 - 2) = 0.75
        fallback = shaped_reward(
            'assertion_fail',
            junit_counts={'tests': 10, 'failures': 2, 'errors': 0, 'skipped': 2},
            base_junit_counts=None,
        )
        self.assertEqual(fallback, {'label': 'assertion_fail', 'reward': round(0.15 + 0.35 * 0.75, 6), 'binary_reward': 0})

        # Fallback when neither counts dict is available -> 0.15 base assertion_fail reward
        bare = shaped_reward('assertion_fail')
        self.assertEqual(bare, {'label': 'assertion_fail', 'reward': 0.15, 'binary_reward': 0})

        with self.assertRaises(ValueError):
            shaped_reward('unknown_label')

    def test_diff_normalization_multihunk_prefixed_crlf_no_newline_and_rejections(self):
        # 1. Multi-hunk plain unprefixed diff with wrong hunk counts -> recounted & a/b prefixed
        plain_multi = (
            '--- src/mod.py\n'
            '+++ src/mod.py\n'
            '@@ -1,9 +1,9 @@ def first():\n'
            ' keep_a\n'
            '-old_a\n'
            '+new_a\n'
            '@@ -20,1 +20,1 @@ def second():\n'
            ' keep_b\n'
            '-old_b\n'
            '+new_b1\n'
            '+new_b2'
        )
        expected_multi = (
            '--- a/src/mod.py\n'
            '+++ b/src/mod.py\n'
            '@@ -1,2 +1,2 @@ def first():\n'
            ' keep_a\n'
            '-old_a\n'
            '+new_a\n'
            '@@ -20,2 +20,3 @@ def second():\n'
            ' keep_b\n'
            '-old_b\n'
            '+new_b1\n'
            '+new_b2'
        )
        self.assertEqual(normalize_plain_diff(plain_multi), expected_multi)
        self.assertEqual(diff_text(plain_multi), expected_multi + '\n')

        # 2. Prefixed single-file diff with wrong hunk counts -> repaired
        prefixed_bad = (
            '--- a/src/mod.py\n'
            '+++ b/src/mod.py\n'
            '@@ -10,5 +10,5 @@\n'
            ' ctx\n'
            '-old\n'
            '+new1\n'
            '+new2'
        )
        expected_prefixed = (
            '--- a/src/mod.py\n'
            '+++ b/src/mod.py\n'
            '@@ -10,2 +10,3 @@\n'
            ' ctx\n'
            '-old\n'
            '+new1\n'
            '+new2'
        )
        self.assertEqual(normalize_prefixed_diff(prefixed_bad), expected_prefixed)
        self.assertEqual(diff_text(prefixed_bad), expected_prefixed + '\n')

        # 3. CRLF normalized cleanly to LF
        crlf_diff = plain_multi.replace('\n', '\r\n')
        normalized_crlf = diff_text(crlf_diff)
        self.assertNotIn('\r', normalized_crlf)
        self.assertEqual(normalized_crlf, expected_multi + '\n')

        # 4. '\ No newline at end of file' preserved without corrupting hunk counts
        no_newline_diff = (
            '--- a/src/mod.py\n'
            '+++ b/src/mod.py\n'
            '@@ -5,9 +5,9 @@\n'
            ' line1\n'
            '-old_end\n'
            '\\ No newline at end of file\n'
            '+new_end\n'
            '\\ No newline at end of file'
        )
        expected_no_nl = (
            '--- a/src/mod.py\n'
            '+++ b/src/mod.py\n'
            '@@ -5,2 +5,2 @@\n'
            ' line1\n'
            '-old_end\n'
            '\\ No newline at end of file\n'
            '+new_end\n'
            '\\ No newline at end of file'
        )
        self.assertEqual(normalize_prefixed_diff(no_newline_diff), expected_no_nl)
        self.assertEqual(diff_text(no_newline_diff), expected_no_nl + '\n')

        # 5. Rejections: path traversal, mismatched paths, nested fences, NUL bytes, oversized diffs
        traversal_plain = '--- ../x.py\n+++ ../x.py\n@@ -1,1 +1,1 @@\n-a\n+b'
        self.assertIsNone(normalize_plain_diff(traversal_plain))
        self.assertIsNone(diff_text(traversal_plain))
        self.assertIsNone(normalize_prefixed_diff('--- a/../x.py\n+++ b/../x.py\n@@ -1,1 +1,1 @@\n-a\n+b'))
        self.assertIsNone(normalize_plain_diff('--- src/../x.py\n+++ src/../x.py\n@@ -1,1 +1,1 @@\n-a\n+b'))

        mismatch_plain = '--- src/a.py\n+++ src/b.py\n@@ -1,1 +1,1 @@\n-a\n+b'
        self.assertIsNone(normalize_plain_diff(mismatch_plain))
        self.assertIsNone(diff_text(mismatch_plain))
        self.assertIsNone(normalize_prefixed_diff('--- a/src/a.py\n+++ b/src/b.py\n@@ -1,1 +1,1 @@\n-a\n+b'))

        nested_fence = f'```diff\n{expected_prefixed}\n```diff\n{expected_prefixed}\n```'
        self.assertIsNone(diff_text(nested_fence))
        self.assertIsNone(diff_text(expected_prefixed + '\0'))
        oversized = 'diff --git a/src/mod.py b/src/mod.py\n+' + ('x' * MAX_PATCH_BYTES)
        self.assertIsNone(diff_text(oversized))

    def test_touches_protected_test_harness(self):
        protected_diffs = [
            'diff --git a/conftest.py b/conftest.py\n--- a/conftest.py\n+++ b/conftest.py\n@@ -1 +1 @@\n-a\n+b\n',
            '--- a/pkg/conftest.py\n+++ b/pkg/conftest.py\n@@ -1 +1 @@\n-a\n+b\n',
            '--- a/pytest.ini\n+++ b/pytest.ini\n@@ -1 +1 @@\n-a\n+b\n',
            'diff --git a/tox.ini b/tox.ini\n--- a/tox.ini\n+++ b/tox.ini\n@@ -1 +1 @@\n-a\n+b\n',
            'diff --git a/tests/test_api.py b/tests/test_api.py\n@@ -1 +1 @@\n-a\n+b\n',
            '--- a/pkg/test_foo.py\n+++ b/pkg/test_foo.py\n@@ -1 +1 @@\n-a\n+b\n',
            '--- a/pkg/foo_test.py\n+++ b/pkg/foo_test.py\n@@ -1 +1 @@\n-a\n+b\n',
            'diff --git a/src/util.py b/src/util.py\nrename from src/util.py\nrename to tests/test_util.py\n',
            'diff --git a/src/a.py b/src/a.py\nrename from src/a.py\nrename to pkg/conftest.py\n',
        ]
        for diff in protected_diffs:
            with self.subTest(protected=diff.splitlines()[0]):
                self.assertTrue(touches_protected_test_harness(diff))

        allowed_diffs = [
            'diff --git a/fastapi/routing.py b/fastapi/routing.py\n--- a/fastapi/routing.py\n+++ b/fastapi/routing.py\n',
            '--- a/rich/cells.py\n+++ b/rich/cells.py\n@@ -1 +1 @@\n-a\n+b\n',
            'diff --git a/src/requests/sessions.py b/src/requests/sessions.py\n--- a/src/requests/sessions.py\n+++ b/src/requests/sessions.py\n',
            '--- a/src/contest.py\n+++ b/src/contest.py\n@@ -1 +1 @@\n-a\n+b\n',
        ]
        for diff in allowed_diffs:
            with self.subTest(allowed=diff.splitlines()[0]):
                self.assertFalse(touches_protected_test_harness(diff))

    def test_atomic_write_json_writes_cleanly_without_leftover_tmp(self):
        with TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / 'evidence.json'
            payload_v1 = {'status': 'running', 'steps': [1, 2], 'nested': {'ok': True}}
            atomic_write_json(target, payload_v1)

            self.assertEqual(list(Path(tmp_dir).iterdir()), [target])
            raw = target.read_text(encoding='utf-8')
            self.assertTrue(raw.endswith('\n'))
            self.assertEqual(json.loads(raw), payload_v1)

            # Overwrite atomically and verify no leftover .tmp file.
            payload_v2 = {'status': 'trained', 'steps': [1, 2, 3]}
            atomic_write_json(target, payload_v2)
            self.assertEqual(list(Path(tmp_dir).iterdir()), [target])
            self.assertEqual(json.loads(target.read_text(encoding='utf-8')), payload_v2)


class ScriptedAutoregressivePolicy(torch.nn.Module):
    """Differentiable autoregressive policy emitting scripted variable-length completions."""

    def __init__(self, scripted_completions, *, vocab_size=4, hidden_size=6, seed=7):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.vocab_size = vocab_size
        self.embed = torch.nn.Parameter(torch.randn(vocab_size, hidden_size, generator=gen) * 0.4)
        self.w_rec = torch.nn.Parameter(torch.randn(hidden_size, hidden_size, generator=gen) * 0.25)
        self.w_out = torch.nn.Parameter(torch.randn(hidden_size, vocab_size, generator=gen) * 0.4)
        self.b_out = torch.nn.Parameter(torch.randn(vocab_size, generator=gen) * 0.2)
        self.scripted_completions = [list(seq) for seq in scripted_completions]
        self.generate_calls = 0
        self.generation_config = SimpleNamespace(eos_token_id=None)

    def forward(self, input_ids, use_cache=False, logits_to_keep=None):
        batch, seq_len = input_ids.shape
        hidden = torch.zeros(batch, self.embed.shape[1], dtype=self.embed.dtype, device=self.embed.device)
        states = []
        for t in range(seq_len):
            x = self.embed[input_ids[:, t]]
            hidden = torch.tanh(x + hidden @ self.w_rec)
            states.append(hidden)
        stacked = torch.stack(states, dim=1)
        logits = stacked @ self.w_out + self.b_out
        if logits_to_keep is not None:
            logits = logits[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids, attention_mask, generation_config):
        seq = self.scripted_completions[self.generate_calls % len(self.scripted_completions)]
        self.generate_calls += 1
        completion = torch.tensor([seq], dtype=input_ids.dtype, device=input_ids.device)
        return torch.cat((input_ids, completion), dim=1)


class GRPOObjectiveVerificationAndForensicsRegressionTest(unittest.TestCase):
    def test_finite_difference_gradient_verification_grpo_plus_kl(self):
        """Verify analytical autograd from train_group matches central finite differences for GRPO + KL."""
        tokenizer = SimpleTokenizer()
        prompt_ids = torch.tensor([[0, 1]])
        completions = [[1, 2], [2, 3, 1], [3, 1, 2, 0], [0, 3, 2]]
        reward_map = {
            '1,2': 0.0,
            '2,3,1': 0.15,
            '3,1,2,0': 0.35,
            '0,3,2': 1.0,
        }

        async def score(candidate):
            return {'reward': reward_map[candidate]}

        ref_policy = ScriptedAutoregressivePolicy(completions, vocab_size=4, hidden_size=4, seed=101)
        ref_policy.eval()

        def ref_logps_fn(sequence, count):
            with torch.no_grad():
                return completion_logps(ref_policy, sequence, count)

        for token_length_norm in ('mean', 'dr_grpo'):
            with self.subTest(token_length_norm=token_length_norm):
                policy = ScriptedAutoregressivePolicy(completions, vocab_size=4, hidden_size=4, seed=202)
                # Use lr=0.0 so optimizer.step() leaves parameters & .grad intact for exact inspection.
                optimizer = torch.optim.SGD(policy.parameters(), lr=0.0)
                kl_coef = 0.35
                clip_range = 0.2
                clip_high = 0.28
                max_completion_length = 6

                # Capture reference old_logps at the exact starting weights (before train_group).
                seqs = [
                    (torch.cat((prompt_ids, torch.tensor([c])), dim=1), len(c))
                    for c in completions
                ]
                policy.eval()
                with torch.no_grad():
                    old_lps = [completion_logps(policy, seq, cnt).detach() for seq, cnt in seqs]
                    ref_lps = [ref_logps_fn(seq, cnt).detach() for seq, cnt in seqs]
                rewards = torch.tensor([reward_map[','.join(map(str, c))] for c in completions], dtype=torch.float32)
                advantages = compute_advantages(rewards, mode='dr_grpo')

                # Run train_group for 1 step (ratio starts at 1.0, KL term is active because ref_policy != policy).
                summary, _ = asyncio.run(train_group(
                    policy, optimizer, tokenizer, prompt_ids, score, max_completion_length,
                    group_size=4, optimizer_steps=1, clip_range=clip_range, clip_high=clip_high,
                    advantage_mode='dr_grpo', token_length_norm=token_length_norm,
                    kl_coef=kl_coef, reference_logps_fn=ref_logps_fn,
                    allow_continuous_rewards=True, max_grad_norm=1e6, deduplicate_scores=False,
                ))
                self.assertEqual(summary['optimizer_steps'], 1)
                self.assertGreater(summary['optimization'][0]['kl_penalty'], 0.0)
                autograd_flat = torch.cat([p.grad.detach().reshape(-1).clone() for p in policy.parameters()])

                def eval_surrogate_plus_kl():
                    low = 1.0 - clip_range
                    high = 1.0 + clip_high
                    total = 0.0
                    with torch.no_grad():
                        for (seq, cnt), old_lp, ref_lp, adv in zip(seqs, old_lps, ref_lps, advantages, strict=True):
                            cur_lp = completion_logps(policy, seq, cnt)
                            ratio = (cur_lp - old_lp).clamp(-20.0, 20.0).exp()
                            clipped = ratio.clamp(low, high)
                            surr = -torch.minimum(ratio * adv, clipped * adv)
                            if token_length_norm == 'mean':
                                pol = surr.mean() / 4
                            else:
                                pol = surr.sum() / (max_completion_length * 4)
                            log_r = (ref_lp - cur_lp).clamp(-20.0, 20.0)
                            kl_term = kl_coef * (log_r.exp() - log_r - 1.0).mean() / 4
                            total += float((pol + kl_term).item())
                    return total

                self.assertAlmostEqual(eval_surrogate_plus_kl(), summary['optimization'][0]['loss'], places=6)

                eps = 2e-3
                fd_grads = []
                for param in policy.parameters():
                    flat = param.data.view(-1)
                    for idx in range(flat.numel()):
                        orig = float(flat[idx].item())
                        flat[idx] = orig + eps
                        loss_plus = eval_surrogate_plus_kl()
                        flat[idx] = orig - eps
                        loss_minus = eval_surrogate_plus_kl()
                        flat[idx] = orig
                        fd_grads.append((loss_plus - loss_minus) / (2.0 * eps))
                fd_flat = torch.tensor(fd_grads, dtype=torch.float32)

                max_abs_err = float((autograd_flat - fd_flat).abs().max().item())
                cos_sim = float(functional.cosine_similarity(autograd_flat.unsqueeze(0), fd_flat.unsqueeze(0)).item())
                self.assertGreater(float(autograd_flat.norm().item()), 1e-3)
                self.assertLess(max_abs_err, 5e-4, f'FD mismatch ({token_length_norm}): max_abs_err={max_abs_err}')
                self.assertGreater(cos_sim, 0.9999, f'FD cosine mismatch ({token_length_norm}): cos={cos_sim}')

        # Verify clipped branch zeros out the policy surrogate gradient while preserving KL gradient.
        # Action 1 (adv > 0) shifted so ratio = 1.40 > high=1.28; kl_coef=0 -> exact zero grad on action 1!
        eval_logits = [math.log(0.25), math.log(0.25), math.log(0.50)]
        train_logits_clipped = [math.log(0.25), math.log(0.35), math.log(0.40)]  # action 1 ratio = 1.40 > 1.28
        shift = [t - e for t, e in zip(train_logits_clipped, eval_logits, strict=True)]
        clipped_pol = ScriptedPolicy(
            3, [[1], [1], [0], [0]], init_logits=eval_logits, train_shift_fn=lambda _: shift,
        )
        clipped_opt = torch.optim.SGD(clipped_pol.parameters(), lr=0.0)

        async def bin_score(cand):
            return {'reward': 1 if cand == '1' else 0}

        res_clip, _ = asyncio.run(train_group(
            clipped_pol, clipped_opt, tokenizer, torch.tensor([[0]]), bin_score, 1,
            group_size=4, optimizer_steps=1, clip_range=0.2, clip_high=0.28, kl_coef=0.0,
            max_grad_norm=1e6,
        ))
        self.assertAlmostEqual(res_clip['optimization'][0]['clip_fraction'], 0.5, places=6)
        # Only unclipped action 0 (adv < 0, ratio=1.0) contributes gradient; verify via analytical formula:
        # L_0 = -(-1.0) * (p0 / p0_old) / 4 * 2 = +0.5 * exp(log p0 - log p0_old),
        # dL/dz = +0.5 * (e_0 - p_train) = +0.5 * ([1-0.25, -0.35, -0.40]) = [0.375, -0.175, -0.20]
        # Wait: standard GRPO adv = [-1.0, +1.0] (with eps=1e-4 -> +/- 0.9998).
        adv_neg = float(compute_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]), mode='grpo')[2].item())
        p_train = torch.tensor([0.25, 0.35, 0.40])
        expected_grad = (-adv_neg * 2.0 / 4.0) * (torch.tensor([1.0, 0.0, 0.0]) - p_train)
        self.assertTrue(
            torch.allclose(clipped_pol.preferences.grad, expected_grad, atol=1e-5, rtol=1e-4),
            f'Clipped gradient mismatch: got {clipped_pol.preferences.grad}, expected {expected_grad}',
        )

    def test_rollout_permutation_invariance(self):
        """Permuting rollout order inside a group must leave gradients, metrics, and updated weights invariant."""
        tokenizer = SimpleTokenizer()
        prompt_ids = torch.tensor([[0, 2]])
        base_completions = [[1, 3], [2, 0, 1, 3, 2], [3, 1, 0], [0, 2, 1, 0]]
        reward_map = {
            '1,3': 0.0,
            '2,0,1,3,2': 0.15,
            '3,1,0': 0.35,
            '0,2,1,0': 1.0,
        }

        async def score(candidate):
            return {'reward': reward_map[candidate]}

        ref_policy = ScriptedAutoregressivePolicy(base_completions, vocab_size=4, hidden_size=6, seed=303)
        ref_policy.eval()

        def ref_logps_fn(sequence, count):
            with torch.no_grad():
                return completion_logps(ref_policy, sequence, count)

        permutations = [
            (0, 1, 2, 3),
            (3, 2, 1, 0),
            (2, 0, 3, 1),
            (1, 3, 0, 2),
        ]
        for token_length_norm in ('mean', 'dr_grpo'):
            with self.subTest(token_length_norm=token_length_norm):
                baseline_params = None
                baseline_opt_metrics = None
                for perm in permutations:
                    ordered = [base_completions[i] for i in perm]
                    policy = ScriptedAutoregressivePolicy(ordered, vocab_size=4, hidden_size=6, seed=404)
                    optimizer = torch.optim.AdamW(policy.parameters(), lr=2e-2, weight_decay=0.0)
                    summary, _ = asyncio.run(train_group(
                        policy, optimizer, tokenizer, prompt_ids, score, 6,
                        group_size=4, optimizer_steps=2, clip_range=0.2, clip_high=0.28,
                        advantage_mode='dr_grpo', token_length_norm=token_length_norm,
                        kl_coef=0.15, reference_logps_fn=ref_logps_fn,
                        allow_continuous_rewards=True, min_group_max_reward=1.0,
                        deduplicate_scores=False,
                    ))
                    self.assertEqual(summary['optimizer_steps'], 2)
                    cur_params = [p.detach().clone() for p in policy.parameters()]
                    cur_metrics = summary['optimization']
                    if baseline_params is None:
                        baseline_params = cur_params
                        baseline_opt_metrics = cur_metrics
                    else:
                        for p_ref, p_cur in zip(baseline_params, cur_params, strict=True):
                            self.assertTrue(
                                torch.allclose(p_ref, p_cur, atol=1e-5, rtol=1e-5),
                                f'Weights diverged under permutation {perm} ({token_length_norm})',
                            )
                        for m_ref, m_cur in zip(baseline_opt_metrics, cur_metrics, strict=True):
                            for key in ('loss', 'gradient_norm', 'clip_fraction', 'approx_kl', 'kl_penalty', 'max_abs_log_ratio'):
                                self.assertAlmostEqual(
                                    m_ref[key], m_cur[key], places=5,
                                    msg=f'Metric {key} diverged under permutation {perm} ({token_length_norm})',
                                )

    def test_pilot_v5_zero_solve_shaping_and_length_dominance_regression(self):
        """Regression test encoding Pilot v5's exact zero-solve shaping and apply_fail length-dominance bug."""
        tokenizer = SimpleTokenizer()
        prompt_ids = torch.tensor([[0]])

        # Exact Pilot v5 group structure (lengths scaled 1/10 preserving exact aspect ratios):
        #   fastapi_14371: 3 assertion_fail (0.166908, L~15) vs 1 long apply_fail (0.0, L=33) -> 0 solved
        #   rich_3470:     3 assertion_fail (0.15, L~11)     vs 1 solved (1.0, L=11)          -> 1 solved
        #   rich_4079:     2 assertion_fail (0.15, L~11)     vs 2 long apply_fail (0.0, L=15) -> 0 solved
        # Actions: 0=apply_fail, 1=assertion_fail, 2=solved
        pilot_v5_groups = [
            (
                'fastapi_14371',
                [[1] * 15, [1] * 17, [1] * 15, [0] * 33],
                {'0': 0.0, '1': 0.166908, '2': 1.0},
            ),
            (
                'rich_3470',
                [[1] * 13, [1] * 10, [1] * 10, [2] * 11],
                {'0': 0.0, '1': 0.15, '2': 1.0},
            ),
            (
                'rich_4079',
                [[1] * 10, [0] * 15, [0] * 15, [1] * 12],
                {'0': 0.0, '1': 0.15, '2': 1.0},
            ),
        ]

        def run_sequence(*, token_length_norm, min_group_max_reward):
            policy = ScriptedPolicy(3, [[0]], init_logits=[0.0, 0.0, 0.0])
            optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-2, weight_decay=0.0)
            results = {}
            for name, completions, rmap in pilot_v5_groups:
                policy.scripted_completions = completions
                policy.generate_calls = 0

                async def score(cand, mapping=rmap):
                    first_tok = cand.split(',')[0]
                    return {'reward': mapping[first_tok]}

                summary, _ = asyncio.run(train_group(
                    policy, optimizer, tokenizer, prompt_ids, score, 77,
                    group_size=4, optimizer_steps=2, clip_range=0.2, clip_high=0.28,
                    advantage_mode='dr_grpo', token_length_norm=token_length_norm,
                    allow_continuous_rewards=True, min_group_max_reward=min_group_max_reward,
                    deduplicate_scores=False,
                ))
                results[name] = summary
            probs = (policy.preferences + policy.extra_bias).detach().softmax(dim=0)
            return results, probs

        # 1. Reproduce the Pilot v5 pathology (unanchored shaped rewards + dr_grpo length norm):
        v5_res, _ = run_sequence(token_length_norm='dr_grpo', min_group_max_reward=None)
        zero_solve_steps = v5_res['fastapi_14371']['optimizer_steps'] + v5_res['rich_4079']['optimizer_steps']
        solved_steps = v5_res['rich_3470']['optimizer_steps']
        self.assertEqual(zero_solve_steps, 4)
        self.assertEqual(solved_steps, 2)
        # Positive step-0 loss on fastapi_14371 confirms uncancelled length-imbalanced apply_fail mass.
        self.assertGreater(v5_res['fastapi_14371']['optimization'][0]['loss'], 0.0)
        self.assertGreater(v5_res['rich_4079']['optimization'][0]['loss'], 0.0)

        # 2. Surgical fix (min_group_max_reward=1.0 + token_length_norm='mean'):
        fixed_res, fixed_probs = run_sequence(token_length_norm='mean', min_group_max_reward=1.0)
        self.assertEqual(fixed_res['fastapi_14371']['optimizer_steps'], 0)
        self.assertEqual(fixed_res['fastapi_14371']['skip_reason'], 'below_min_reward')
        self.assertEqual(fixed_res['rich_4079']['optimizer_steps'], 0)
        self.assertEqual(fixed_res['rich_4079']['skip_reason'], 'below_min_reward')
        self.assertEqual(fixed_res['rich_3470']['optimizer_steps'], 2)
        self.assertAlmostEqual(fixed_res['rich_3470']['optimization'][0]['loss'], 0.0, places=6)
        # Solved action (2) strictly outranks broken assertion_fail (1) after solve-anchored update.
        self.assertGreater(fixed_probs[2].item(), fixed_probs[1].item())

        # 3. Within a solve-anchored mixed group, padding apply_fail from L=10 to L=33 must not inflate grad norm.
        def mixed_group_grad(apply_len, token_length_norm):
            pol = ScriptedPolicy(
                3, [[0] * apply_len, [1] * 10, [1] * 10, [2] * 10], init_logits=[0.0, 0.0, 0.0],
            )
            opt = torch.optim.SGD(pol.parameters(), lr=0.05)

            async def score(cand):
                return {'reward': {'0': 0.0, '1': 0.15, '2': 1.0}[cand.split(',')[0]]}

            res, _ = asyncio.run(train_group(
                pol, opt, tokenizer, prompt_ids, score, 64,
                group_size=4, optimizer_steps=1, advantage_mode='dr_grpo',
                token_length_norm=token_length_norm, allow_continuous_rewards=True,
                min_group_max_reward=1.0, max_grad_norm=100.0, deduplicate_scores=False,
            ))
            return res['optimization'][0]['loss'], res['optimization'][0]['gradient_norm']

        dr_loss_short, dr_grad_short = mixed_group_grad(10, 'dr_grpo')
        dr_loss_long, dr_grad_long = mixed_group_grad(33, 'dr_grpo')
        self.assertAlmostEqual(dr_loss_short, 0.0, places=6)
        self.assertGreater(dr_loss_long, 0.0)
        self.assertGreater(dr_grad_long, dr_grad_short * 1.4)

        mean_loss_short, mean_grad_short = mixed_group_grad(10, 'mean')
        mean_loss_long, mean_grad_long = mixed_group_grad(33, 'mean')
        self.assertAlmostEqual(mean_loss_short, 0.0, places=6)
        self.assertAlmostEqual(mean_loss_long, 0.0, places=6)
        self.assertAlmostEqual(mean_grad_long / mean_grad_short, 1.0, places=5)

        # 4. Verify build_grpo_reward.build(..., shaped_grpo=True) emits the hardened group kwargs.
        from build_grpo_reward import build as build_reward_kernel

        with TemporaryDirectory() as tmp_dir:
            build_reward_kernel(Path(tmp_dir), shaped_grpo=True, use_saved_preflight=True)
            generated = (Path(tmp_dir) / 'grpo-pilot-run.py').read_text(encoding='utf-8')
            self.assertIn("'min_group_max_reward': 1.0", generated)
            self.assertIn("'token_length_norm': 'mean'", generated)

    def test_preregistered_pilot_and_screening_gates(self):
        """Verify executable pre-registered Pilot v7 and Screening v2 keep/reject gates."""
        from forensics_grpo_v5 import evaluate_pilot_gate, evaluate_screening_gate

        clean_pilot = {
            'status': 'trained',
            'groups': [
                {
                    'instance_id': 'fastapi_14371',
                    'optimizer_steps': 0,
                    'skip_reason': 'below_min_reward',
                    'rollouts': [{'label': 'assertion_fail', 'reward': 0.16}, {'label': 'apply_fail', 'reward': 0.0}],
                },
                {
                    'instance_id': 'rich_3470',
                    'optimizer_steps': 2,
                    'skip_reason': None,
                    'rollouts': [{'label': 'assertion_fail', 'reward': 0.15}, {'label': 'solved', 'reward': 1.0}],
                    'optimization': [
                        {'loss': 0.0, 'max_abs_log_ratio': 0.0},
                        {'loss': -0.01, 'max_abs_log_ratio': 0.14},
                    ],
                },
            ],
        }
        self.assertTrue(evaluate_pilot_gate(clean_pilot)['passed'])

        dirty_pilot = copy.deepcopy(clean_pilot)
        dirty_pilot['groups'][0]['optimizer_steps'] = 2
        dirty_pilot['groups'][0]['optimization'] = [{'loss': 0.0069, 'max_abs_log_ratio': 0.0}, {'loss': 0.0069, 'max_abs_log_ratio': 0.71}]
        dirty_verdict = evaluate_pilot_gate(dirty_pilot)
        self.assertFalse(dirty_verdict['passed'])
        self.assertEqual(dirty_verdict['zero_solve_updated_groups'], ['fastapi_14371'])

        screen_keep = {
            'stats': {
                'n': 24,
                'solved': {'ctrl_k': 7, 'grpo_k': 9, 'table_both_ctrlOnly_grpoOnly_neither': [7, 0, 2, 15], 'mcnemar_exact_p': 0.5},
                'pkg_src_edited': {'ctrl_k': 13, 'grpo_k': 14},
            },
        }
        self.assertEqual(evaluate_screening_gate(screen_keep)['decision'], 'KEEP_ADAPTER')

        screen_reject = {
            'stats': {
                'n': 24,
                'solved': {'ctrl_k': 7, 'grpo_k': 6, 'table_both_ctrlOnly_grpoOnly_neither': [6, 1, 0, 17], 'mcnemar_exact_p': 1.0},
                'pkg_src_edited': {'ctrl_k': 13, 'grpo_k': 13},
            },
        }
        self.assertEqual(evaluate_screening_gate(screen_reject)['decision'], 'REJECT_ADAPTER')


if __name__ == '__main__':
    unittest.main()
