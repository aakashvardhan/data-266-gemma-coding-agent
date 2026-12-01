"""Comprehensive unit & wheel-compliance tests for v4/v5 builders, screening wrapper, and review fixes."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from zipfile import ZipFile

from build_screening_nb import build_screening_notebook, detect_and_validate_submission
from build_submission_v3 import ADAPTER_NAME, build_submission_v3
from build_submission_v4 import (
    DEFAULT_V4_EVAL_CONFIG,
    REQUIRED_V4_FILES,
    build_submission_v4,
    main as v4_main,
    validate_submission_v4,
)
from build_submission_v5 import (
    DEFAULT_ADAPTER_SLUG as V5_ADAPTER_SLUG,
    DEFAULT_V5_EVAL_CONFIG,
    REQUIRED_V5_FILES,
    build_submission_v5,
    main as v5_main,
    validate_submission_v5,
)
from rest_em_dataset import tokenize_assistant_masked
from rest_em_train import evaluate_m_step_gate
from test_build_submission_v3 import ADK_SUBMISSION_WHEEL, _rewrite_zip_with_override, _synthetic_safetensors
from three_lever_policy import strip_scratch_diff_hunks


def _fake_adapter_dir(root: Path, *, num_tensors: int = 2, pad_bytes: int = 0) -> Path:
    ad = root / 'adapter'
    ad.mkdir(parents=True, exist_ok=True)
    cfg = {
        'peft_type': 'LORA',
        'r': 16,
        'lora_alpha': 32,
        'target_modules': ['q_proj', 'o_proj'],
        'lora_dropout': 0.0,
        'bias': 'none',
    }
    (ad / 'adapter_config.json').write_text(json.dumps(cfg), encoding='utf-8')
    if pad_bytes > 0:
        header_obj = {
            'base_model.model.layers.0.self_attn.q_proj.lora_A.weight': {
                'dtype': 'U8',
                'shape': [pad_bytes],
                'data_offsets': [0, pad_bytes],
            }
        }
        hdr = json.dumps(header_obj).encode('utf-8')
        raw = len(hdr).to_bytes(8, 'little') + hdr + bytes(range(256)) * (pad_bytes // 256 + 1)
        raw = raw[:8 + len(hdr) + pad_bytes]
        (ad / 'adapter_model.safetensors').write_bytes(raw)
    else:
        (ad / 'adapter_model.safetensors').write_bytes(_synthetic_safetensors(num_tensors=num_tensors))
    return ad


class BuildSubmissionV4V5Test(unittest.TestCase):
    def test_v4_base_and_lora_build_and_invariants(self):
        with TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            m_base = build_submission_v4(tpath / 'v4-base')
            self.assertEqual(m_base['version'], 'v4')
            self.assertEqual(m_base['evaluation'], DEFAULT_V4_EVAL_CONFIG)
            self.assertEqual(set(m_base['files']), set(REQUIRED_V4_FILES))
            with ZipFile(tpath / 'v4-base/submission.zip') as zf:
                solver_md = zf.read('prompts/solver.md').decode('utf-8')
                repair_md = zf.read('prompts/verifier_repair.md').decode('utf-8')
                self.assertNotIn('/tmp/', solver_md)
                self.assertNotIn('/tmp/', repair_md)
                self.assertIn('{hints?}', repair_md)
                self.assertIn('-p no:anyio', solver_md)

            ad = _fake_adapter_dir(tpath)
            m_lora = build_submission_v4(
                tpath / 'v4-lora',
                adapter_dir=ad,
                dataset_source='aakashv100/test-v4-dataset',
            )
            self.assertEqual(m_lora['adapters'], [ADAPTER_NAME])
            meta = json.loads((tpath / 'v4-lora/kernel-metadata.json').read_text())
            self.assertEqual(meta['dataset_sources'], ['aakashv100/test-v4-dataset'])

    def test_v5_base_and_lora_cli_and_large_zip_branch(self):
        with TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            m_base = build_submission_v5(tpath / 'v5-base')
            self.assertEqual(m_base['version'], 'v5')
            self.assertEqual(m_base['evaluation'], DEFAULT_V5_EVAL_CONFIG)
            self.assertEqual(set(m_base['files']), set(REQUIRED_V5_FILES))
            with ZipFile(tpath / 'v5-base/submission.zip') as zf:
                solver_yaml = zf.read('sub_agents/solver.yaml').decode('utf-8')
                auditor_yaml = zf.read('sub_agents/auditor_repair.yaml').decode('utf-8')
                auditor_md = zf.read('prompts/auditor_repair.md').decode('utf-8')
                self.assertNotIn('submit_patch', solver_yaml)
                self.assertIn('submit_patch', auditor_yaml)
                self.assertIn('include_contents: none', auditor_yaml)
                self.assertIn('{hints?}', auditor_md)
                self.assertIn('{problem_description}', auditor_md)
                self.assertIn('{solver_summary?}', auditor_md)

            # Critical fix #1: CLI --adapter + --dataset-source + >2MiB non-inline notebook branch
            # Use incompressible random-ish bytes? Even pseudo-random or large payload works; verify >2MiB zip.
            import os
            ad_big = tpath / 'big_adapter'
            ad_big.mkdir()
            (ad_big / 'adapter_config.json').write_text(json.dumps({
                'peft_type': 'LORA', 'r': 16, 'lora_alpha': 32, 'target_modules': ['q_proj'],
            }))
            rnd = os.urandom(2_200_000)
            hdr = json.dumps({'t0': {'dtype': 'U8', 'shape': [len(rnd)], 'data_offsets': [0, len(rnd)]}}).encode('utf-8')
            (ad_big / 'adapter_model.safetensors').write_bytes(len(hdr).to_bytes(8, 'little') + hdr + rnd)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = v5_main([
                    'build', str(tpath / 'v5-lora-big'),
                    '--adapter', str(ad_big),
                    '--dataset-source', 'aakashv100/v5-lora-bundle',
                ])
            self.assertEqual(rc, 0)
            manifest = json.loads(buf.getvalue())
            self.assertEqual(manifest['slug'], V5_ADAPTER_SLUG)
            self.assertEqual(manifest['adapters'], [ADAPTER_NAME])
            nb_path = tpath / 'v5-lora-big' / f'{V5_ADAPTER_SLUG}.ipynb'
            # Must NOT inline base64 >2MiB payload!
            self.assertLess(nb_path.stat().st_size, 20_000)
            self.assertNotIn('b64decode', nb_path.read_text())
            meta = json.loads((tpath / 'v5-lora-big/kernel-metadata.json').read_text())
            self.assertEqual(meta['dataset_sources'], ['aakashv100/v5-lora-bundle'])

    def test_thinking_budget_zero_rejected_across_v3_v4_v5(self):
        with TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            for name, fn in (('v3', build_submission_v3), ('v4', build_submission_v4), ('v5', build_submission_v5)):
                with self.assertRaises(ValueError, msg=f'{name} should reject thinking_budget=0'):
                    fn(tpath / f'{name}-zero', thinking_budget=0)
                with self.assertRaises(ValueError, msg=f'{name} should reject thinking_budget=True'):
                    fn(tpath / f'{name}-bool', thinking_budget=True)  # type: ignore[arg-type]
                self.assertFalse((tpath / f'{name}-zero/submission.zip').exists())

    def test_v4_v5_reject_corrupt_adapter_config_and_backslash_traversal(self):
        with TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            ad = _fake_adapter_dir(tpath)
            for name, bfn, vfn in (
                ('v4', build_submission_v4, validate_submission_v4),
                ('v5', build_submission_v5, validate_submission_v5),
            ):
                bfn(tpath / name, adapter_dir=ad)
                src = tpath / name / 'submission.zip'
                bad_cfg = tpath / f'{name}-bad-cfg.zip'
                _rewrite_zip_with_override(src, bad_cfg, {
                    f'adapters/{ADAPTER_NAME}/adapter_config.json': json.dumps({
                        'peft_type': 'LORA', 'inference_mode': True, 'r': 0, 'lora_alpha': 32, 'target_modules': ['q_proj'],
                    }).encode('utf-8'),
                })
                with self.assertRaises(ValueError):
                    vfn(bad_cfg)

                bad_zip = tpath / f'{name}-bad-path.zip'
                _rewrite_zip_with_override(src, bad_zip, {'prompts\\..\\evil.md': b'nope'})
                with self.assertRaises(ValueError):
                    vfn(bad_zip)

    def test_screening_nb_wrapper_records_exact_v3_v4_v5_provenance(self):
        with TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            build_submission_v4(tpath / 'v4-pkg')
            build_submission_v5(tpath / 'v5-pkg')

            tag4, _ = detect_and_validate_submission(tpath / 'v4-pkg/submission.zip')
            tag5, _ = detect_and_validate_submission(tpath / 'v5-pkg/submission.zip')
            self.assertEqual(tag4, 'v4-sequential-verify-repair')
            self.assertEqual(tag5, 'v5-mandatory-auditor-repair')

            build_screening_notebook(tpath / 'v4-pkg/submission.zip', tpath / 'v4-nb', slug='test-v4-nb')
            build_screening_notebook(tpath / 'v5-pkg/submission.zip', tpath / 'v5-nb', slug='test-v5-nb')
            nb4 = json.loads((tpath / 'v4-nb/test-v4-nb.ipynb').read_text())
            nb5 = json.loads((tpath / 'v5-nb/test-v5-nb.ipynb').read_text())
            c5_4 = ''.join(nb4['cells'][5]['source'])
            c5_5 = ''.join(nb5['cells'][5]['source'])
            self.assertIn("'version': 'v4-sequential-verify-repair'", c5_4)
            self.assertIn("'version': 'v5-mandatory-auditor-repair'", c5_5)
            self.assertIn("'sampling_repair': raw_sampling_repair", c5_5)
            self.assertIn("'submission_zip_sha256':", c5_5)

    def test_real_adk_submission_wheel_compiles_v4_and_v5(self):
        if not ADK_SUBMISSION_WHEEL.is_file():
            self.skipTest('adk_submission wheel not cached at /tmp/whl_inspect')
        with TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            build_submission_v4(tpath / 'v4')
            build_submission_v5(tpath / 'v5')

            # Reuse lightweight stubbing of google.adk / google.genai for real wheel validation
            saved = {k: sys.modules.get(k) for k in list(sys.modules) if k.startswith(('adk_submission', 'google'))}
            sys.path.insert(0, str(ADK_SUBMISSION_WHEEL))
            try:
                g = types.ModuleType('google')
                g_adk = types.ModuleType('google.adk')
                g_agents = types.ModuleType('google.adk.agents')
                g_base = types.ModuleType('google.adk.agents.base_agent')
                g_ce = types.ModuleType('google.adk.code_executors')
                g_ce_base = types.ModuleType('google.adk.code_executors.base_code_executor')
                g_tools = types.ModuleType('google.adk.tools')
                g_at = types.ModuleType('google.adk.tools.agent_tool')
                g_st = types.ModuleType('google.adk.tools.skill_toolset')
                g_genai = types.ModuleType('google.genai')
                g_types = types.ModuleType('google.genai.types')

                class _Base:
                    def __init__(self, **kw):
                        self.__dict__.update(kw)

                g_base.BaseAgent = _Base
                g_ce_base.BaseCodeExecutor = _Base
                g_agents.Agent = _Base
                g_agents.LlmAgent = _Base
                g_agents.SequentialAgent = _Base
                g_agents.ParallelAgent = _Base
                g_agents.LoopAgent = _Base
                g_at.AgentTool = _Base
                g_st.SkillToolset = _Base
                g_types.GenerateContentConfig = _Base
                g_genai.types = g_types
                for mod_name, mod in [
                    ('google', g), ('google.adk', g_adk), ('google.adk.agents', g_agents),
                    ('google.adk.agents.base_agent', g_base), ('google.adk.code_executors', g_ce),
                    ('google.adk.code_executors.base_code_executor', g_ce_base),
                    ('google.adk.tools', g_tools), ('google.adk.tools.agent_tool', g_at),
                    ('google.adk.tools.skill_toolset', g_st),
                    ('google.genai', g_genai), ('google.genai.types', g_types),
                ]:
                    sys.modules[mod_name] = mod

                from adk_submission import (
                    ModelRegistry,
                    SubmissionLimits,
                    ToolRegistry,
                    compile_submission,
                    validate_directory,
                )
                from adk_submission.discovery import discover_declared_models

                limits = SubmissionLimits(
                    allowed_file_extensions=frozenset({'.yaml', '.yml', '.md', '.txt', '.py', '.json', '.safetensors'}),
                    adapter_extensions=frozenset({'.safetensors'}),
                )
                tool_reg = ToolRegistry()
                for tname in (
                    'run_command', 'read_file', 'edit_file', 'write_file',
                    'get_status', 'submit_patch', 'get_code_neighbors',
                    'search_similar_code', 'get_code_subgraph',
                ):
                    tool_reg.register(tname, lambda *a, **kw: None)
                model_reg = ModelRegistry()
                model_reg.register('gemma-4-31b-it-qat-w4a16-ct', 'hosted_vllm/gemma-4-31b-it-qat-w4a16-ct')

                for arm in ('v4', 'v5'):
                    ext_dir = tpath / f'ext-{arm}'
                    with ZipFile(tpath / arm / 'submission.zip') as zf:
                        zf.extractall(ext_dir)
                    validate_directory(ext_dir, limits=limits)
                    self.assertEqual(discover_declared_models(ext_dir), {'gemma-4-31b-it-qat-w4a16-ct'})
                    compiled = compile_submission(
                        submission_dir=ext_dir,
                        tool_registry=tool_reg,
                        model_registry=model_reg,
                        limits=limits,
                    )
                    self.assertEqual(len(compiled.sub_agents), 2)
            finally:
                sys.path.remove(str(ADK_SUBMISSION_WHEEL))
                for k in list(sys.modules):
                    if k.startswith(('adk_submission', 'google')):
                        sys.modules.pop(k, None)
                for k, v in saved.items():
                    if v is not None:
                        sys.modules[k] = v

    def test_tail_preserve_turn_aligned_and_multi_epoch_gate_and_root_scratch_only(self):
        # 1. Turn-aligned tail_preserve avoids mid-turn assistant splice at keep_prefix
        from test_rest_em import PrefixMonotonicChatTokenizer
        tok = PrefixMonotonicChatTokenizer()
        msgs = [
            {'role': 'system', 'content': 'sys prompt'},
            {'role': 'user', 'content': 'Fix bug X'},
            {'role': 'assistant', 'content': 'exploration ' * 15},
            {'role': 'user', 'content': 'obs1 ' * 10},
            {'role': 'assistant', 'content': 'more thinking ' * 15},
            {'role': 'user', 'content': 'obs2'},
            {'role': 'assistant', 'content': 'edit_file submit_patch'},
        ]
        res = tokenize_assistant_masked(msgs, tok, max_seq_len=70, truncation='tail_preserve', min_assistant_tokens=3)
        self.assertTrue(res['truncated'])
        self.assertLessEqual(res['total_tokens'], 70)
        first_unmasked = next(i for i, l in enumerate(res['labels']) if l != -100)
        self.assertGreater(first_unmasked, 0)

        # 2. Multi-epoch Gate 1 compares epoch-weighted NLL (not noisy 2-example remainder step)
        gate = evaluate_m_step_gate({
            'steps': [
                {'epoch': 1, 'nll_loss': 0.42, 'approx_kl': 0.001, 'assistant_tokens': 1000},
                {'epoch': 1, 'nll_loss': 0.62, 'approx_kl': 0.001, 'assistant_tokens': 1000},
                {'epoch': 2, 'nll_loss': 0.40, 'approx_kl': 0.001, 'assistant_tokens': 1000},
                {'epoch': 2, 'nll_loss': 0.59, 'approx_kl': 0.001, 'assistant_tokens': 500},
            ],
        })
        self.assertTrue(gate['passed'])
        self.assertLess(gate['final_nll'], gate['initial_nll'])

        # 3. Root-level scratch stripped, nested package module `pkg/debug_helper.py` preserved
        diff = (
            'diff --git a/repro.py b/repro.py\n--- /dev/null\n+++ b/repro.py\n@@ -0,0 +1 @@\n+x\n'
            'diff --git a/pkg/debug_helper.py b/pkg/debug_helper.py\n--- a/pkg/debug_helper.py\n+++ b/pkg/debug_helper.py\n@@ -1 +1 @@\n-a\n+b\n'
        )
        cleaned = strip_scratch_diff_hunks(diff)
        self.assertNotIn('repro.py', cleaned)
        self.assertIn('pkg/debug_helper.py', cleaned)


if __name__ == '__main__':
    unittest.main()
