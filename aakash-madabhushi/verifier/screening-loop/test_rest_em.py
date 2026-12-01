"""Objective verification test suite for the 24-task, 2-iteration ReST-EM RL pipeline."""

from __future__ import annotations

import ast
from contextlib import contextmanager
import copy
import json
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

from build_rest_em import (
    build_e_step,
    build_m_step,
    build_preflight,
    build_screening,
    build_verify,
)
from rest_em_dataset import (
    REST_EM_QUOTAS,
    REST_EM_TRAIN_TARGET,
    atif_to_messages,
    build_verified_rest_em_dataset,
    diff_touches_package_source,
    load_frozen_dataset,
    rank_disjoint_candidates,
    select_quota_tasks,
    tokenize_assistant_masked,
    write_frozen_dataset,
)
from rest_em_train import (
    RestEMNumericalError,
    compute_dpo_pair_loss,
    compute_rest_em_example_loss,
    evaluate_m_step_gate,
    sequence_assistant_logps,
    train_rest_em_model,
)


class PrefixMonotonicChatTokenizer:
    """Deterministic toy chat tokenizer implementing exact prefix-monotonic apply_chat_template."""

    BOS = 1
    SYS_START = 2
    USR_START = 3
    ASST_START = 4
    END_TURN = 5

    def _encode_text(self, text: str) -> list[int]:
        return [6 + (ord(ch) % 24) for ch in text]

    def apply_chat_template(self, messages, *, tokenize=True, add_generation_prompt=False):
        assert tokenize is True
        ids = [self.BOS]
        for msg in messages:
            role = msg['role']
            marker = self.SYS_START if role == 'system' else (
                self.USR_START if role == 'user' else self.ASST_START
            )
            ids.append(marker)
            ids.extend(self._encode_text(msg['content']))
            ids.append(self.END_TURN)
        if add_generation_prompt:
            ids.append(self.ASST_START)
        return ids


class ToyPeftCausalLM(torch.nn.Module):
    """Small differentiable causal LM with LoRA-like adapter and disable_adapter() context manager."""

    def __init__(self, vocab_size=32, hidden_size=8, rank=2, seed=42):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.vocab_size = vocab_size
        self.register_buffer('base_embed', torch.randn(vocab_size, hidden_size, generator=gen) * 0.4)
        self.register_buffer('base_w_rec', torch.randn(hidden_size, hidden_size, generator=gen) * 0.2)
        self.register_buffer('base_w_out', torch.randn(hidden_size, vocab_size, generator=gen) * 0.4)
        self.lora_A = torch.nn.Parameter(torch.randn(rank, hidden_size, generator=gen) * 0.3)
        self.lora_B = torch.nn.Parameter(torch.randn(vocab_size, rank, generator=gen) * 0.15)
        self._adapter_enabled = True

    @contextmanager
    def disable_adapter(self):
        prev = self._adapter_enabled
        self._adapter_enabled = False
        try:
            yield
        finally:
            self._adapter_enabled = prev

    def forward(self, input_ids, use_cache=False):
        batch, seq_len = input_ids.shape
        h = torch.zeros(batch, self.base_embed.shape[1], dtype=self.base_embed.dtype, device=input_ids.device)
        states = []
        for t in range(seq_len):
            x = self.base_embed[input_ids[:, t]]
            h = torch.tanh(x + h @ self.base_w_rec)
            states.append(h)
        stacked = torch.stack(states, dim=1)
        logits = stacked @ self.base_w_out
        if self._adapter_enabled:
            logits = logits + (stacked @ self.lora_A.T) @ self.lora_B.T
        return SimpleNamespace(logits=logits)


def _sample_atif_trace(thought='Check bug', fn='edit_file', obs='{"status": "ok"}', final='Done'):
    return {
        'schema_version': 'ATIF-v1.7',
        'steps': [
            {'step_id': 1, 'source': 'system', 'message': 'You are a coding agent.'},
            {'step_id': 2, 'source': 'user', 'message': 'Fix the bug in pkg/mod.py.'},
            {
                'step_id': 3,
                'source': 'agent',
                'message': thought,
                'tool_calls': [{'tool_call_id': 'c1', 'function_name': fn, 'arguments': {'filepath': 'pkg/mod.py'}}],
                'observation': {'content': obs},
            },
            {
                'step_id': 4,
                'source': 'agent',
                'message': final,
                'tool_calls': [{'tool_call_id': 'c2', 'function_name': 'submit_patch', 'arguments': {}}],
                'observation': {'content': '{"status": "ok"}'},
            },
        ],
    }


class RestEMDatasetAndLeakageTest(unittest.TestCase):
    def test_24_task_disjoint_ranking_excludes_screening_holdout_pilot_and_dedups_commits(self):
        screening = {
            'ordered_tasks': [{'instance_id': 'fastapi_s1', 'repo': 'fastapi/fastapi', 'base_commit': 'c_s1'}],
            'pilot_ids': ['fastapi_p1'],
            'excluded_task_ids': ['rich_ex1'],
        }
        holdout = {
            'ordered_tasks': [{'instance_id': 'rich_h1', 'repo': 'Textualize/rich', 'base_commit': 'c_h1'}],
            'previously_excluded_task_ids': ['requests_ex2'],
        }
        catalog = [
            {'instance_id': 'fastapi_s1', 'repo': 'fastapi/fastapi', 'base_commit': 'c_s1', 'patch': 'diff'},
            {'instance_id': 'fastapi_p1', 'repo': 'fastapi/fastapi', 'base_commit': 'c_p1', 'patch': 'diff'},
            {'instance_id': 'fastapi_dup_checkout', 'repo': 'fastapi/fastapi', 'base_commit': 'c_s1', 'patch': 'diff'},
            {'instance_id': 'rich_h1', 'repo': 'Textualize/rich', 'base_commit': 'c_h1', 'patch': 'diff'},
            {'instance_id': 'rich_ex1', 'repo': 'Textualize/rich', 'base_commit': 'c_ex1', 'patch': 'diff'},
            {'instance_id': 'requests_ex2', 'repo': 'psf/requests', 'base_commit': 'c_ex2', 'patch': 'diff'},
            {'instance_id': 'fastapi_no_patch', 'repo': 'fastapi/fastapi', 'base_commit': 'c_np', 'patch': '  '},
        ]
        for i in range(20):
            catalog.append({
                'instance_id': f'fastapi_{i:03d}', 'repo': 'fastapi/fastapi',
                'base_commit': f'fc_{i:03d}', 'patch': f'--- a/fastapi/f{i}.py\n+++ b/fastapi/f{i}.py\n',
            })
            catalog.append({
                'instance_id': f'rich_{i:03d}', 'repo': 'Textualize/rich',
                'base_commit': f'rc_{i:03d}', 'patch': f'--- a/rich/r{i}.py\n+++ b/rich/r{i}.py\n',
            })
        # Duplicate checkout inside eligible pool must be deduplicated cleanly.
        catalog.append({
            'instance_id': 'rich_dup_inner', 'repo': 'Textualize/rich',
            'base_commit': 'rc_000', 'patch': '--- a/rich/r0.py\n+++ b/rich/r0.py\n',
        })

        ranked_a = rank_disjoint_candidates(catalog, screening, holdout)
        ranked_b = rank_disjoint_candidates(list(reversed(catalog)), screening, holdout)
        self.assertEqual(ranked_a, ranked_b)

        selected = select_quota_tasks(ranked_a, REST_EM_QUOTAS)
        self.assertEqual(len(selected), REST_EM_TRAIN_TARGET)
        self.assertEqual(sum(r['repo'] == 'fastapi/fastapi' for r in selected), 12)
        self.assertEqual(sum(r['repo'] == 'Textualize/rich' for r in selected), 12)
        selected_ids = {r['instance_id'] for r in selected}
        self.assertTrue(selected_ids.isdisjoint({'fastapi_s1', 'fastapi_p1', 'fastapi_dup_checkout', 'rich_h1', 'rich_ex1', 'fastapi_no_patch'}))
        self.assertEqual(len({(r['repo'], r['base_commit']) for r in selected}), 24)

    def test_assistant_token_masking_strictly_masks_system_user_and_tool_observations(self):
        tok = PrefixMonotonicChatTokenizer()
        trace = _sample_atif_trace(
            thought='Inspecting mod', fn='edit_file',
            obs='HUGE_TOOL_OUTPUT_MUST_BE_MASKED', final='Submitting fix',
        )
        msgs = atif_to_messages(trace)
        self.assertEqual([m['role'] for m in msgs], ['system', 'user', 'assistant', 'user', 'assistant', 'user'])

        encoded = tokenize_assistant_masked(msgs, tok, max_seq_len=512, min_assistant_tokens=4)
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        self.assertEqual(len(input_ids), len(labels))
        self.assertGreater(encoded['assistant_tokens'], 0)

        # Reconstruct exact unmasked spans: every non-(-100) position must match input_ids and exclude BOS/markers.
        for inp, lbl in zip(input_ids, labels, strict=True):
            if lbl != -100:
                self.assertEqual(lbl, inp)
                self.assertNotIn(lbl, (tok.BOS, tok.SYS_START, tok.USR_START, tok.ASST_START))

        # Verify exact count of unmasked tokens equals sum of (assistant content tokens + END_TURN).
        expected_asst = sum(
            len(tok._encode_text(m['content'])) + 1 for m in msgs if m['role'] == 'assistant'
        )
        self.assertEqual(encoded['assistant_tokens'], expected_asst)

        # Gemma-4-style template that rejects standalone [system] and merges system into first user turn.
        class GemmaLikeTemplateTokenizer(PrefixMonotonicChatTokenizer):
            def apply_chat_template(self, messages, *, tokenize=True, add_generation_prompt=False, enable_thinking=False):
                if len(messages) == 1 and messages[0]['role'] == 'system':
                    raise ValueError('Standalone system message is not allowed')
                merged = list(messages)
                if len(merged) >= 2 and merged[0]['role'] == 'system' and merged[1]['role'] == 'user':
                    merged = [{'role': 'user', 'content': merged[0]['content'] + '\n' + merged[1]['content']}, *merged[2:]]
                return super().apply_chat_template(merged, tokenize=tokenize, add_generation_prompt=add_generation_prompt)

        gemma_tok = GemmaLikeTemplateTokenizer()
        gemma_enc = tokenize_assistant_masked(msgs, gemma_tok, max_seq_len=512, min_assistant_tokens=4)
        self.assertEqual(gemma_enc['assistant_tokens'], expected_asst)

    def test_dataset_filter_rejects_scratch_repro_diffs_dedups_and_builds_dpo_pairs(self):
        clean_diff = 'diff --git a/rich/cells.py b/rich/cells.py\n--- a/rich/cells.py\n+++ b/rich/cells.py\n@@ -1 +1 @@\n-a\n+b\n'
        clean_diff_2 = 'diff --git a/rich/cells.py b/rich/cells.py\n--- a/rich/cells.py\n+++ b/rich/cells.py\n@@ -1 +1 @@\n-a\n+c\n'
        scratch_diff = 'diff --git a/repro.py b/repro.py\nnew file mode 100644\n--- /dev/null\n+++ b/repro.py\n@@ -0,0 +1 @@\n+print(1)\n'
        test_diff = 'diff --git a/tests/test_cells.py b/tests/test_cells.py\n--- a/tests/test_cells.py\n+++ b/tests/test_cells.py\n@@ -1 +1 @@\n-a\n+b\n'

        self.assertTrue(diff_touches_package_source(clean_diff))
        self.assertFalse(diff_touches_package_source(scratch_diff))
        self.assertFalse(diff_touches_package_source(test_diff))
        self.assertFalse(diff_touches_package_source(''))

        records = [
            # Duplicate solved diff: attempt 2 is 'submitted' with fewer tools -> must beat attempt 1 'recovered_at_deadline'.
            {
                'instance_id': 'rich_1', 'repo': 'Textualize/rich', 'base_commit': 'c1', 'round': 1, 'attempt': 1,
                'label': 'solved', 'binary_reward': 1, 'diff': clean_diff, 'source': 'recovered_at_deadline',
                'tool_calls': 15, 'trace': _sample_atif_trace(thought='slow'),
            },
            {
                'instance_id': 'rich_1', 'repo': 'Textualize/rich', 'base_commit': 'c1', 'round': 1, 'attempt': 2,
                'label': 'solved', 'binary_reward': 1, 'diff': clean_diff, 'source': 'submitted',
                'tool_calls': 8, 'trace': _sample_atif_trace(thought='fast'),
            },
            # Real-edit assertion_fail on same issue -> must become hard-negative DPO pair!
            {
                'instance_id': 'rich_1', 'repo': 'Textualize/rich', 'base_commit': 'c1', 'round': 1, 'attempt': 3,
                'label': 'assertion_fail', 'binary_reward': 0, 'diff': clean_diff_2, 'source': 'submitted',
                'tool_calls': 9, 'trace': _sample_atif_trace(thought='wrong_fix'),
            },
            # Scratch repro.py-only diff even if marked solved -> rejected!
            {
                'instance_id': 'rich_2', 'repo': 'Textualize/rich', 'base_commit': 'c2', 'round': 1, 'attempt': 1,
                'label': 'solved', 'binary_reward': 1, 'diff': scratch_diff, 'source': 'recovered_at_deadline',
                'tool_calls': 12, 'trace': _sample_atif_trace(),
            },
            # Runner error -> rejected!
            {
                'instance_id': 'rich_3', 'repo': 'Textualize/rich', 'base_commit': 'c3', 'round': 1, 'attempt': 1,
                'label': 'runner_error', 'binary_reward': None, 'diff': clean_diff, 'source': 'submitted',
                'tool_calls': 5, 'trace': _sample_atif_trace(),
            },
        ]

        ds = build_verified_rest_em_dataset(records, min_distinct_issues=1, min_trajectories=1)
        self.assertTrue(ds['gate0']['passed'])
        self.assertEqual(ds['num_trajectories'], 1)
        self.assertEqual(ds['trajectories'][0]['source'], 'submitted')
        self.assertEqual(ds['trajectories'][0]['tool_calls'], 8)
        self.assertEqual(ds['rejected_counts']['duplicate_diff'], 1)
        self.assertEqual(ds['rejected_counts']['scratch_or_protected_diff'], 1)
        self.assertEqual(ds['rejected_counts']['invalid_or_runner_error'], 1)
        self.assertEqual(ds['num_dpo_pairs'], 1)
        self.assertEqual(ds['dpo_pairs'][0]['instance_id'], 'rich_1')

        # Frozen SHA256 round-trip & tamper detection.
        with TemporaryDirectory() as tmp:
            manifest = write_frozen_dataset(ds, Path(tmp), round_num=1)
            loaded_m, loaded_t, loaded_p = load_frozen_dataset(Path(tmp) / 'rest-em-r1-manifest.json')
            self.assertEqual(loaded_m['dataset_sha256'], manifest['dataset_sha256'])
            self.assertEqual(len(loaded_t), 1)
            self.assertEqual(len(loaded_p), 1)

            # Tamper with JSONL -> must fail SHA check.
            (Path(tmp) / manifest['dataset_file']).write_text('{}\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                load_frozen_dataset(Path(tmp) / 'rest-em-r1-manifest.json')


class RestEMObjectiveAndTrainingTest(unittest.TestCase):
    def test_finite_difference_gradient_verification_rest_em_kl_and_dpo(self):
        """Verify analytical autograd matches central finite differences for ReST-EM+KL and DPO+NLL."""
        model = ToyPeftCausalLM(vocab_size=12, hidden_size=4, rank=2, seed=11)
        inp = torch.tensor([[1, 2, 7, 4, 8, 9, 5]], dtype=torch.long)
        lbl = torch.tensor([[-100, -100, -100, -100, 8, 9, 5]], dtype=torch.long)

        # 1. ReST-EM NLL + Schulman k3 KL (using model.disable_adapter() reference).
        model.zero_grad()
        loss, metrics = compute_rest_em_example_loss(model, inp, lbl, kl_coef=0.35)
        self.assertGreater(metrics['approx_kl'], 0.0)
        loss.backward()
        autograd_flat = torch.cat([p.grad.detach().reshape(-1).clone() for p in model.parameters()])

        eps = 2e-3
        fd_grads = []
        for param in model.parameters():
            flat = param.data.view(-1)
            for idx in range(flat.numel()):
                orig = float(flat[idx].item())
                flat[idx] = orig + eps
                with torch.no_grad():
                    lp, _ = compute_rest_em_example_loss(model, inp, lbl, kl_coef=0.35)
                flat[idx] = orig - eps
                with torch.no_grad():
                    lm, _ = compute_rest_em_example_loss(model, inp, lbl, kl_coef=0.35)
                flat[idx] = orig
                fd_grads.append((float(lp.item()) - float(lm.item())) / (2.0 * eps))
        fd_flat = torch.tensor(fd_grads, dtype=torch.float32)
        max_err = float((autograd_flat - fd_flat).abs().max().item())
        cos = float(functional.cosine_similarity(autograd_flat.unsqueeze(0), fd_flat.unsqueeze(0)).item())
        self.assertLess(max_err, 5e-4, f'ReST-EM FD max_err={max_err}')
        self.assertGreater(cos, 0.9999, f'ReST-EM FD cos={cos}')

        # 2. Length-normalized DPO + NLL gradient check on different-length chosen/rejected traces.
        rej_inp = torch.tensor([[1, 2, 7, 4, 10, 6, 11, 7, 5]], dtype=torch.long)
        rej_lbl = torch.tensor([[-100, -100, -100, -100, 10, 6, 11, 7, 5]], dtype=torch.long)
        model.zero_grad()
        dpo_loss, _ = compute_dpo_pair_loss(model, inp, lbl, rej_inp, rej_lbl, beta=0.25, nll_coef=0.15)
        dpo_loss.backward()
        dpo_autograd = torch.cat([p.grad.detach().reshape(-1).clone() for p in model.parameters()])

        dpo_fd = []
        for param in model.parameters():
            flat = param.data.view(-1)
            for idx in range(flat.numel()):
                orig = float(flat[idx].item())
                flat[idx] = orig + eps
                with torch.no_grad():
                    lp, _ = compute_dpo_pair_loss(model, inp, lbl, rej_inp, rej_lbl, beta=0.25, nll_coef=0.15)
                flat[idx] = orig - eps
                with torch.no_grad():
                    lm, _ = compute_dpo_pair_loss(model, inp, lbl, rej_inp, rej_lbl, beta=0.25, nll_coef=0.15)
                flat[idx] = orig
                dpo_fd.append((float(lp.item()) - float(lm.item())) / (2.0 * eps))
        dpo_fd_flat = torch.tensor(dpo_fd, dtype=torch.float32)
        dpo_max_err = float((dpo_autograd - dpo_fd_flat).abs().max().item())
        dpo_cos = float(functional.cosine_similarity(dpo_autograd.unsqueeze(0), dpo_fd_flat.unsqueeze(0)).item())
        self.assertLess(dpo_max_err, 5e-4, f'DPO FD max_err={dpo_max_err}')
        self.assertGreater(dpo_cos, 0.9999, f'DPO FD cos={dpo_cos}')

    def test_rest_em_training_converges_with_kl_anchoring_and_seed_reproducibility(self):
        tok = PrefixMonotonicChatTokenizer()
        examples = [
            tokenize_assistant_masked(
                atif_to_messages(_sample_atif_trace(thought=f'fix {i}', final=f'ok {i}')),
                tok, max_seq_len=256, min_assistant_tokens=4,
            )
            for i in range(4)
        ]
        bad_ex = tokenize_assistant_masked(
            atif_to_messages(_sample_atif_trace(thought='broken loop', final='fail')),
            tok, max_seq_len=256, min_assistant_tokens=4,
        )
        dpo_pairs = [{
            'chosen_input_ids': examples[0]['input_ids'],
            'chosen_labels': examples[0]['labels'],
            'rejected_input_ids': bad_ex['input_ids'],
            'rejected_labels': bad_ex['labels'],
        }]

        def run_once(kl_coef, dpo_lambda=0.0):
            model = ToyPeftCausalLM(vocab_size=32, hidden_size=8, rank=2, seed=77)
            opt = torch.optim.AdamW(model.parameters(), lr=5e-2, weight_decay=0.0)
            summary = train_rest_em_model(
                model, opt, examples, encoded_dpo_pairs=dpo_pairs,
                epochs=4, grad_accum_steps=2, kl_coef=kl_coef, dpo_lambda=dpo_lambda,
                seed=20261125,
            )
            return [p.detach().clone() for p in model.parameters()], summary

        params_a, sum_a = run_once(kl_coef=0.05, dpo_lambda=0.25)
        params_b, sum_b = run_once(kl_coef=0.05, dpo_lambda=0.25)
        for pa, pb in zip(params_a, params_b, strict=True):
            self.assertTrue(torch.equal(pa, pb))
        self.assertEqual(sum_a['steps'], sum_b['steps'])
        self.assertLess(sum_a['steps'][-1]['nll_loss'], sum_a['steps'][0]['nll_loss'])

        # Higher KL coefficient must keep approx_kl strictly smaller than low KL.
        _, sum_low_kl = run_once(kl_coef=0.01)
        _, sum_high_kl = run_once(kl_coef=2.0)
        self.assertLess(sum_high_kl['steps'][-1]['approx_kl'], sum_low_kl['steps'][-1]['approx_kl'])

    def test_chunked_causal_backbone_logps_match_full_forward_and_gradients(self):
        class _ToyBackbone(torch.nn.Module):
            def __init__(self, vocab=29, hidden=12):
                super().__init__()
                self.emb = torch.nn.Embedding(vocab, hidden)
                self.proj = torch.nn.Linear(hidden, hidden)

            def forward(self, input_ids, use_cache=False, return_dict=True):
                return SimpleNamespace(last_hidden_state=torch.tanh(self.proj(self.emb(input_ids))))

        class _ToySoftcapCausalLM(torch.nn.Module):
            def __init__(self, vocab=29, hidden=12, softcap=15.0):
                super().__init__()
                self.config = SimpleNamespace(final_logit_softcapping=softcap)
                self.model = _ToyBackbone(vocab, hidden)
                self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)

            def forward(self, input_ids, use_cache=False):
                h = self.model(input_ids=input_ids, use_cache=use_cache, return_dict=True).last_hidden_state
                logits = torch.tanh(self.lm_head(h) / self.config.final_logit_softcapping) * self.config.final_logit_softcapping
                return SimpleNamespace(logits=logits)

        torch.manual_seed(123)
        m = _ToySoftcapCausalLM()
        inp = torch.tensor([[1, 4, 7, 2, 9, 11, 3, 8, 5, 13, 6]], dtype=torch.long)
        lbl = torch.tensor([[-100, -100, 7, 2, -100, 11, 3, 8, 5, -100, 6]], dtype=torch.long)

        # Reference full-sequence forward + backward.
        m.zero_grad()
        full_logits = m(inp).logits[0, :-1]
        shift_lbl = lbl[0, 1:]
        mask = shift_lbl != -100
        ref_logps = -functional.cross_entropy(full_logits[mask].float(), shift_lbl[mask], reduction='none')
        (-ref_logps.mean()).backward()
        ref_grads = [p.grad.detach().clone() for p in m.parameters()]

        # Chunked backbone + lm_head path (chunk_size=2 with gradient checkpointing).
        m.zero_grad()
        chunked_logps = sequence_assistant_logps(m, inp, lbl, lm_head_chunk_tokens=2)
        (-chunked_logps.mean()).backward()
        chunked_grads = [p.grad.detach().clone() for p in m.parameters()]

        self.assertLess(float((chunked_logps.detach() - ref_logps.detach()).abs().max().item()), 1e-6)
        for rg, cg in zip(ref_grads, chunked_grads, strict=True):
            self.assertLess(float((cg - rg).abs().max().item()), 1e-6)

    def test_rest_em_device_map_balances_4xl4_away_from_embed_gpu(self):
        from rest_em_train import rest_em_device_map

        l4s = [
            {'index': i, 'name': 'NVIDIA L4', 'free_bytes': 23 * (1024 ** 3), 'total_bytes': 24 * (1024 ** 3), 'bf16': True}
            for i in range(4)
        ]
        dmap = rest_em_device_map(l4s)
        self.assertEqual(dmap['model.language_model.embed_tokens'], 0)
        self.assertEqual(dmap['lm_head'], 0)
        self.assertEqual(dmap['model.language_model.norm'], 3)
        counts = {i: sum(1 for l in range(60) if dmap[f'model.language_model.layers.{l}'] == i) for i in range(4)}
        self.assertEqual(counts, {0: 6, 1: 20, 2: 19, 3: 15})

    def test_colab_m_step_builder_embeds_verified_dataset_and_dataset_screening_mount(self):
        from hashlib import sha256
        from build_rest_em import build_colab_m_step

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / 'verify_out'
            ds_dir.mkdir()
            ds_bytes = b'{"instance_id":"fastapi_1","messages":[{"role":"user","content":"u"},{"role":"assistant","content":"a"}]}\n'
            dpo_bytes = b''
            manifest = {
                'round': 1,
                'dataset_file': 'rest-em-r1-dataset.jsonl',
                'dataset_sha256': sha256(ds_bytes).hexdigest(),
                'dpo_pairs_file': 'rest-em-r1-dpo-pairs.jsonl',
                'dpo_pairs_sha256': sha256(dpo_bytes).hexdigest(),
                'num_distinct_solved_issues': 10,
                'num_trajectories': 18,
                'num_dpo_pairs': 0,
                'gate0': {'passed': True, 'min_distinct_issues': 6, 'min_trajectories': 10, 'reasons': []},
            }
            (ds_dir / 'rest-em-r1-dataset.jsonl').write_bytes(ds_bytes)
            (ds_dir / 'rest-em-r1-dpo-pairs.jsonl').write_bytes(dpo_bytes)
            (ds_dir / 'rest-em-r1-manifest.json').write_text(json.dumps(manifest), encoding='utf-8')

            out_dir = root / 'colab'
            nb_sha = build_colab_m_step(out_dir, ds_dir, round_num=1)
            self.assertEqual(len(nb_sha), 64)
            nb_path = out_dir / 'gemma-verifier-rest-em-mstep-r1-colab.ipynb'
            nb = json.loads(nb_path.read_bytes())
            self.assertEqual(nb['nbformat'], 4)
            code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
            self.assertEqual(len(code_cells), 6)
            for cell in code_cells:
                ast.parse(''.join(cell['source']))
            # Verify screening builder supports mounting a Colab-trained adapter from a Kaggle dataset.
            fake_sha = 'b' * 64
            build_screening(
                root / 'screen-ds', 'aakashv100/gemma-verifier-screening-inputs/1', fake_sha,
                'aakashv100/gemma-verifier-rest-em-mstep-r1-adapter', fake_sha,
                round_num=1, adapter_source_type='dataset',
            )
            s_meta = json.loads((root / 'screen-ds' / 'kernel-metadata.json').read_bytes())
            self.assertIn('aakashv100/gemma-verifier-rest-em-mstep-r1-adapter', s_meta['dataset_sources'])
            self.assertNotIn('aakashv100/gemma-verifier-rest-em-mstep-r1-adapter', s_meta['kernel_sources'])

    def test_tail_preserve_truncation_keeps_prompt_and_final_edit_submit_turns(self):
        tok = PrefixMonotonicChatTokenizer()
        msgs = [
            {'role': 'system', 'content': 'sys prompt'},
            {'role': 'user', 'content': 'fix bug in foo'},
            {'role': 'assistant', 'content': 'long exploration ' * 12},
            {'role': 'user', 'content': 'grep output ' * 12},
            {'role': 'assistant', 'content': 'edit_file foo.py submit_patch'},
        ]
        head_out = tokenize_assistant_masked(msgs, tok, max_seq_len=80, min_assistant_tokens=2, truncation='head')
        tail_out = tokenize_assistant_masked(msgs, tok, max_seq_len=80, min_assistant_tokens=2, truncation='tail_preserve')
        self.assertTrue(head_out['truncated'] and tail_out['truncated'])
        self.assertLessEqual(len(tail_out['input_ids']), 80)
        self.assertGreater(len(tail_out['input_ids']), 0)
        # Prompt tokens stay masked -100 at the start, while the final edit/submit tokens are preserved unmasked at the tail.
        self.assertEqual(tail_out['labels'][0], -100)
        tail_unmasked = [tid for tid in tail_out['labels'][-6:] if tid != -100]
        full_out = tokenize_assistant_masked(msgs, tok, max_seq_len=512, min_assistant_tokens=2, truncation='head')
        self.assertNotEqual(head_out['input_ids'][-6:], full_out['input_ids'][-6:])
        self.assertEqual(tail_out['input_ids'][-6:], full_out['input_ids'][-6:])
        self.assertTrue(len(tail_unmasked) >= 3)

    def test_contrastive_dpo_pairs_include_verbose_empty_negatives_when_enabled(self):
        good_diff = 'diff --git a/fastapi/app.py b/fastapi/app.py\n--- a/fastapi/app.py\n+++ b/fastapi/app.py\n@@ -1 +1 @@\n-a\n+b\n'
        records = [
            {
                'instance_id': 'fastapi_1', 'repo': 'fastapi/fastapi', 'base_commit': 'a' * 40,
                'round': 1, 'attempt': 1, 'label': 'solved', 'binary_reward': 1,
                'diff': good_diff, 'source': 'submitted', 'tool_calls': 5,
                'trace': _sample_atif_trace(thought='concise fix', final='submitted'),
            },
            {
                'instance_id': 'fastapi_1', 'repo': 'fastapi/fastapi', 'base_commit': 'a' * 40,
                'round': 1, 'attempt': 2, 'label': 'empty', 'binary_reward': 0,
                'diff': '', 'source': None, 'tool_calls': 12,
                'trace': _sample_atif_trace(thought='verbose loop', final='timeout'),
            },
        ]
        res = build_verified_rest_em_dataset(
            records, min_distinct_issues=1, min_trajectories=1,
            include_empty_negatives=True, max_dpo_pairs_per_issue=3,
        )
        self.assertEqual(len(res['trajectories']), 1)
        self.assertEqual(len(res['dpo_pairs']), 1)
        self.assertEqual(res['dpo_pairs'][0]['rejected_label'], 'empty')

    def test_kaggle_stage_builders_emit_valid_scripts_and_notebooks(self):
        fake_sha = 'a' * 64
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Stage 0: 24-task CPU preflight
            h_pre = build_preflight(root / 'preflight')
            self.assertEqual(len(h_pre), 64)
            pre_src = (root / 'preflight' / 'rest-em-preflight.py').read_text(encoding='utf-8')
            ast.parse(pre_src)
            self.assertIn("TRAIN_TARGET = 24", pre_src)
            self.assertIn("'fastapi/fastapi': 12", pre_src)
            self.assertIn("'Textualize/rich': 12", pre_src)
            self.assertIn("'build_control.py':", pre_src)

            # 2. Stage 1A & 2A: E-step notebooks
            build_e_step(root / 'estep-r1', 'aakashv100/gemma-verifier-rest-em-preflight/1', fake_sha, round_num=1)
            nb1 = json.loads((root / 'estep-r1' / 'gemma-verifier-rest-em-estep-r1.ipynb').read_bytes())
            self.assertIn('_collect_e_step', ''.join(nb1['cells'][12]['source']))

            build_e_step(
                root / 'estep-r2', 'aakashv100/gemma-verifier-rest-em-preflight/1', fake_sha,
                round_num=2, adapter_ref='aakashv100/gemma-verifier-rest-em-mstep-r1/1',
                adapter_weights_sha256='b' * 64,
            )
            nb2 = json.loads((root / 'estep-r2' / 'gemma-verifier-rest-em-estep-r2.ipynb').read_bytes())
            self.assertIn('rest_em_lora', ''.join(nb2['cells'][5]['source']))

            # 3. Stage 1B & 2B: CPU verify scripts
            build_verify(
                root / 'verify-r1',
                'aakashv100/gemma-verifier-rest-em-preflight/1',
                'aakashv100/gemma-verifier-rest-em-estep-r1/1',
                round_num=1,
            )
            ast.parse((root / 'verify-r1' / 'rest-em-verify-r1.py').read_text(encoding='utf-8'))

            build_verify(
                root / 'verify-r2',
                'aakashv100/gemma-verifier-rest-em-preflight/1',
                'aakashv100/gemma-verifier-rest-em-estep-r2/1',
                round_num=2,
                prior_verify_ref='aakashv100/gemma-verifier-rest-em-verify-r1/1',
            )
            v2_src = (root / 'verify-r2' / 'rest-em-verify-r2.py').read_text(encoding='utf-8')
            ast.parse(v2_src)
            self.assertIn('gemma-verifier-rest-em-verify-r1/1', v2_src)

            # 4. Stage 1C & 2C: GPU M-step scripts (R1 pure KL ReST-EM, R2 ReST-EM + DPO)
            build_m_step(root / 'mstep-r1', 'aakashv100/gemma-verifier-rest-em-verify-r1/1', round_num=1)
            m1_src = (root / 'mstep-r1' / 'rest-em-mstep-r1.py').read_text(encoding='utf-8')
            ast.parse(m1_src)
            self.assertIn('dpo_lambda=0.0', m1_src)
            self.assertIn('lora_r=8, lora_alpha=16', m1_src)

            build_m_step(root / 'mstep-r2', 'aakashv100/gemma-verifier-rest-em-verify-r2/1', round_num=2)
            m2_src = (root / 'mstep-r2' / 'rest-em-mstep-r2.py').read_text(encoding='utf-8')
            ast.parse(m2_src)
            self.assertIn('dpo_lambda=0.25', m2_src)

            # 5. Stage 1D: Matched 24-task screening notebook
            build_screening(
                root / 'screen-r1', 'aakashv100/gemma-verifier-screening-inputs/1', fake_sha,
                'aakashv100/gemma-verifier-rest-em-mstep-r1/1', 'b' * 64, round_num=1,
            )
            scr = json.loads((root / 'screen-r1' / 'gemma-verifier-rest-em-screening-r1.ipynb').read_bytes())
            self.assertIn('rest_em_lora', ''.join(scr['cells'][5]['source']))


if __name__ == '__main__':
    unittest.main()
