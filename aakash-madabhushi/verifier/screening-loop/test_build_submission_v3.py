"""Tests for Kaggle-native v3 SequentialAgent Verify-and-Repair submission builder."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import yaml

from build_submission_v3 import (
    ADAPTER_NAME,
    DEFAULT_EVAL_CONFIG,
    DEFAULT_MODEL,
    DEFAULT_SAMPLING,
    REQUIRED_V3_FILES,
    SERVING_MODEL_ID,
    build_submission_v3,
    main,
    validate_submission_v3,
)


ADK_SUBMISSION_WHEEL = Path('/tmp/whl_inspect/adk_submission-0.2.13-py3-none-any.whl')


def _synthetic_safetensors(num_tensors: int = 2) -> bytes:
    header_obj = {}
    offset = 0
    for idx in range(num_tensors):
        name = f'base_model.model.model.language_model.layers.{idx}.self_attn.q_proj.lora_A.weight'
        header_obj[name] = {
            'dtype': 'F32',
            'shape': [4, 1],
            'data_offsets': [offset, offset + 16],
        }
        offset += 16
    header = json.dumps(header_obj).encode('utf-8')
    return len(header).to_bytes(8, 'little') + header + (b'\x00' * offset)


def _rewrite_zip_with_override(src_zip: Path, dst_zip: Path, overrides: dict[str, bytes | None]) -> None:
    with ZipFile(src_zip) as zin, ZipFile(dst_zip, 'w') as zout:
        seen: set[str] = set()
        for info in zin.infolist():
            name = info.filename
            if name in overrides:
                seen.add(name)
                if overrides[name] is None:
                    continue
                zout.writestr(name, overrides[name], compress_type=ZIP_DEFLATED)
            else:
                zout.writestr(info, zin.read(name))
        for name, data in overrides.items():
            if name not in seen and data is not None:
                zout.writestr(name, data, compress_type=ZIP_DEFLATED)


class BuildSubmissionV3Test(unittest.TestCase):
    def test_default_build_structure_configs_and_validation(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / 'v3-base'
            manifest = build_submission_v3(out)
            zip_path = out / 'submission.zip'
            self.assertTrue(zip_path.is_file())
            self.assertTrue((out / 'submission-manifest.json').is_file())
            self.assertTrue((out / 'kernel-metadata.json').is_file())
            self.assertTrue((out / f"{manifest['slug']}.ipynb").is_file())

            info = validate_submission_v3(zip_path)
            self.assertEqual(info['sha256'], manifest['sha256'])
            self.assertEqual(info['root_agent_class'], 'SequentialAgent')
            self.assertEqual(info['root_agent'], 'swe_verifier_pipeline')
            self.assertEqual(info['models'], [DEFAULT_MODEL])
            self.assertEqual(info['adapters'], [])
            self.assertEqual(info['adapter_tensors'], 0)
            self.assertEqual(info['evaluation'], DEFAULT_EVAL_CONFIG)
            self.assertEqual(set(info['files']), set(REQUIRED_V3_FILES))

            # Verify sampling configs
            s_main = info['sampling']['configs/sampling.yaml']
            s_repair = info['sampling']['configs/sampling_repair.yaml']
            self.assertEqual(s_main['temperature'], 0.2)
            self.assertEqual(s_repair['temperature'], 0.35)
            for sc in (s_main, s_repair):
                self.assertEqual(sc['top_p'], 0.95)
                self.assertEqual(sc['max_output_tokens'], 6144)
                self.assertEqual(sc['thinking_config']['thinking_budget'], 1536)
                self.assertIs(sc['thinking_config']['include_thoughts'], True)

            # Verify YAML & prompt contents directly
            with ZipFile(zip_path) as zf:
                solver_txt = zf.read('sub_agents/solver.yaml').decode('utf-8')
                repair_txt = zf.read('sub_agents/verifier_repair.yaml').decode('utf-8')
                analyzer_txt = zf.read('sub_agents/code_analyzer.yaml').decode('utf-8')
                solver_prompt = zf.read('prompts/solver.md').decode('utf-8')
                repair_prompt = zf.read('prompts/verifier_repair.md').decode('utf-8')

                self.assertNotIn('adapter:', solver_txt)
                self.assertNotIn('adapter:', repair_txt)
                self.assertNotIn('adapter:', analyzer_txt)
                self.assertIn('output_key: solver_summary', solver_txt)
                self.assertIn('config_path: code_analyzer.yaml', solver_txt)
                self.assertIn('skip_summarization: true', solver_txt)
                self.assertIn('include_contents: none', repair_txt)
                self.assertIn('{problem_description}', repair_prompt)
                self.assertIn('{solver_summary?}', repair_prompt)
                self.assertIn('submit_patch', solver_prompt)
                self.assertIn('py_compile', repair_prompt)

    def test_custom_cli_knobs_and_public_flag(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / 'v3-custom'
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main([
                    'build', str(out),
                    '--max-time-minutes', '8',
                    '--max-tool-calls', '42',
                    '--max-turns', '96',
                    '--timeout-seconds', '150',
                    '--max-output-tokens', '8192',
                    '--thinking-budget', '2048',
                    '--seed', '42',
                    '--public',
                ])
            self.assertEqual(rc, 0)
            info = validate_submission_v3(out / 'submission.zip')
            self.assertEqual(info['evaluation'], {
                'timeout_seconds': 150,
                'max_tool_calls': 42,
                'max_time_minutes': 8,
                'max_turns': 96,
            })
            self.assertEqual(info['sampling']['configs/sampling.yaml']['max_output_tokens'], 8192)
            self.assertEqual(info['sampling']['configs/sampling.yaml']['thinking_config']['thinking_budget'], 2048)
            self.assertEqual(info['sampling']['configs/sampling.yaml']['seed'], 42)
            meta = json.loads((out / 'kernel-metadata.json').read_text(encoding='utf-8'))
            self.assertFalse(meta['is_private'])

            with contextlib.redirect_stdout(io.StringIO()):
                val_rc = main(['validate', str(out / 'submission.zip')])
            self.assertEqual(val_rc, 0)

    def test_lora_adapter_bundling_and_normalization(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_dir = root / 'rest_em_ckpt'
            adapter_dir.mkdir()
            (adapter_dir / 'adapter_config.json').write_text(json.dumps({
                'r': 8,
                'lora_alpha': 16,
                'lora_dropout': 0.0,
                'bias': 'none',
                'peft_type': 'LORA',
                'task_type': 'CAUSAL_LM',
                'target_modules': [
                    'model.language_model.layers.0.self_attn.q_proj',
                    'model.language_model.layers.0.self_attn.o_proj',
                ],
            }), encoding='utf-8')
            (adapter_dir / 'adapter_model.safetensors').write_bytes(_synthetic_safetensors(num_tensors=2))

            out = root / 'v3-lora'
            build_submission_v3(out, adapter_dir=adapter_dir)
            info = validate_submission_v3(out / 'submission.zip')
            self.assertEqual(info['adapters'], [ADAPTER_NAME])
            self.assertEqual(info['adapter_tensors'], 2)

            with ZipFile(out / 'submission.zip') as zf:
                solver_txt = zf.read('sub_agents/solver.yaml').decode('utf-8')
                repair_txt = zf.read('sub_agents/verifier_repair.yaml').decode('utf-8')
                analyzer_txt = zf.read('sub_agents/code_analyzer.yaml').decode('utf-8')
                self.assertIn(f'adapter: {ADAPTER_NAME}', solver_txt)
                self.assertIn(f'adapter: {ADAPTER_NAME}', repair_txt)
                self.assertNotIn('adapter:', analyzer_txt)

                serving_cfg = json.loads(
                    zf.read(f'adapters/{ADAPTER_NAME}/adapter_config.json').decode('utf-8')
                )
                self.assertEqual(serving_cfg['r'], 8)
                self.assertEqual(serving_cfg['lora_alpha'], 16)
                self.assertEqual(serving_cfg['target_modules'], ['q_proj', 'o_proj'])
                self.assertIs(serving_cfg['inference_mode'], True)
                self.assertEqual(serving_cfg['base_model_name_or_path'], SERVING_MODEL_ID)

    def test_validator_rejects_schema_and_security_violations(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'base'
            build_submission_v3(out)
            good_zip = out / 'submission.zip'

            # 1. Extra forbidden field in agent.yaml (extra="forbid")
            bad_extra = root / 'bad_extra.zip'
            with ZipFile(good_zip) as zf:
                orig_agent = zf.read('agent.yaml').decode('utf-8')
            _rewrite_zip_with_override(
                good_zip, bad_extra,
                {'agent.yaml': (orig_agent + 'unknown_field: 123\n').encode('utf-8')},
            )
            with self.assertRaises(Exception):
                validate_submission_v3(bad_extra)

            # 2. include_thoughts: false must be rejected
            bad_thoughts = root / 'bad_thoughts.zip'
            with ZipFile(good_zip) as zf:
                orig_sampling = zf.read('configs/sampling.yaml').decode('utf-8')
            _rewrite_zip_with_override(
                good_zip, bad_thoughts,
                {'configs/sampling.yaml': orig_sampling.replace('include_thoughts: true', 'include_thoughts: false').encode('utf-8')},
            )
            with self.assertRaises(ValueError):
                validate_submission_v3(bad_thoughts)

            # 3. thinking_budget >= max_output_tokens must be rejected
            bad_budget = root / 'bad_budget.zip'
            _rewrite_zip_with_override(
                good_zip, bad_budget,
                {'configs/sampling_repair.yaml': orig_sampling.replace('thinking_budget: 1536', 'thinking_budget: 6144').encode('utf-8')},
            )
            with self.assertRaises(ValueError):
                validate_submission_v3(bad_budget)

            # 4. Undeclared adapter files must be rejected
            bad_undeclared = root / 'bad_undeclared.zip'
            _rewrite_zip_with_override(
                good_zip, bad_undeclared,
                {'adapters/stray/adapter_model.safetensors': _synthetic_safetensors(1)},
            )
            with self.assertRaises(ValueError):
                validate_submission_v3(bad_undeclared)

            # 5. Missing !include target must be rejected
            bad_include = root / 'bad_include.zip'
            _rewrite_zip_with_override(good_zip, bad_include, {'prompts/solver.md': None})
            with self.assertRaises(ValueError):
                validate_submission_v3(bad_include)

            # 6. Disallowed extension must be rejected
            bad_ext = root / 'bad_ext.zip'
            _rewrite_zip_with_override(good_zip, bad_ext, {'evil.sh': b'#!/bin/sh\necho hi\n'})
            with self.assertRaises(ValueError):
                validate_submission_v3(bad_ext)

            # 7. Symlink entry must be rejected
            bad_symlink = root / 'bad_symlink.zip'
            with ZipFile(good_zip) as zin, ZipFile(bad_symlink, 'w') as zout:
                for info in zin.infolist():
                    zout.writestr(info, zin.read(info.filename))
                sym = ZipInfo('prompts/link.md')
                sym.create_system = 3
                sym.external_attr = (0o120777 << 16)
                zout.writestr(sym, b'/etc/passwd')
            with self.assertRaises(ValueError):
                validate_submission_v3(bad_symlink)

            # 8. Verifier missing include_contents: none must be rejected
            bad_ctx = root / 'bad_ctx.zip'
            with ZipFile(good_zip) as zf:
                orig_repair = zf.read('sub_agents/verifier_repair.yaml').decode('utf-8')
            _rewrite_zip_with_override(
                good_zip, bad_ctx,
                {'sub_agents/verifier_repair.yaml': orig_repair.replace('include_contents: none', 'include_contents: default').encode('utf-8')},
            )
            with self.assertRaises(ValueError):
                validate_submission_v3(bad_ctx)

    def test_exact_compliance_with_kaggle_adk_submission_wheel(self):
        if not ADK_SUBMISSION_WHEEL.is_file():
            self.skipTest(f'Kaggle wheel not present at {ADK_SUBMISSION_WHEEL}')

        whl_str = str(ADK_SUBMISSION_WHEEL)
        saved_modules = dict(sys.modules)
        added = False
        if whl_str not in sys.path:
            sys.path.insert(0, whl_str)
            added = True
        try:
            # Install lightweight stubs for google.adk / google.genai so the real
            # adk_submission compiler & Pydantic schemas run end-to-end offline.
            class _StubObj:
                def __init__(self, **kwargs):
                    self.__dict__.update(kwargs)

            stub_names = (
                'google',
                'google.adk',
                'google.adk.agents',
                'google.adk.agents.base_agent',
                'google.adk.code_executors',
                'google.adk.code_executors.base_code_executor',
                'google.adk.tools',
                'google.adk.tools.agent_tool',
                'google.adk.tools.skill_toolset',
                'google.genai',
                'google.genai.types',
            )
            for mod_name in stub_names:
                if mod_name not in sys.modules:
                    sys.modules[mod_name] = types.ModuleType(mod_name)

            sys.modules['google.adk.agents'].Agent = _StubObj  # type: ignore[attr-defined]
            sys.modules['google.adk.agents'].LoopAgent = _StubObj  # type: ignore[attr-defined]
            sys.modules['google.adk.agents'].ParallelAgent = _StubObj  # type: ignore[attr-defined]
            sys.modules['google.adk.agents'].SequentialAgent = _StubObj  # type: ignore[attr-defined]
            sys.modules['google.adk.agents.base_agent'].BaseAgent = _StubObj  # type: ignore[attr-defined]
            sys.modules['google.adk.code_executors.base_code_executor'].BaseCodeExecutor = _StubObj  # type: ignore[attr-defined]
            sys.modules['google.adk.tools.agent_tool'].AgentTool = _StubObj  # type: ignore[attr-defined]
            sys.modules['google.adk.tools.skill_toolset'].SkillToolset = _StubObj  # type: ignore[attr-defined]
            sys.modules['google.genai'].types = sys.modules['google.genai.types']  # type: ignore[attr-defined]
            sys.modules['google.genai.types'].GenerateContentConfig = _StubObj  # type: ignore[attr-defined]

            from adk_submission import (
                GenerationConstraints,
                ModelRegistry,
                NumericRange,
                SubmissionLimits,
                ToolRegistry,
                compile_submission,
                discover_adapters,
                discover_declared_models,
                validate_directory,
            )

            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                adapter_dir = root / 'adapter'
                adapter_dir.mkdir()
                (adapter_dir / 'adapter_config.json').write_text(json.dumps({
                    'r': 4, 'lora_alpha': 8, 'lora_dropout': 0.0, 'bias': 'none',
                    'peft_type': 'LORA', 'task_type': 'CAUSAL_LM',
                    'target_modules': ['q_proj', 'o_proj'],
                }), encoding='utf-8')
                (adapter_dir / 'adapter_model.safetensors').write_bytes(_synthetic_safetensors(1))

                limits = SubmissionLimits(
                    allowed_file_extensions=frozenset({'.yaml', '.yml', '.md', '.txt', '.py', '.json', '.safetensors'}),
                    adapter_extensions=frozenset({'.safetensors'}),
                )
                gen_constraints = GenerationConstraints(
                    allowed_fields=None,
                    max_output_tokens=NumericRange(1, 32768),
                    thinking_budget=NumericRange(0, 32768),
                )

                for label, adir in (('base', None), ('lora', adapter_dir)):
                    out = root / f'build_{label}'
                    build_submission_v3(out, adapter_dir=adir)
                    extract_dir = root / f'extract_{label}'
                    with ZipFile(out / 'submission.zip') as zf:
                        zf.extractall(extract_dir)

                    sub_dir = validate_directory(extract_dir, limits=limits)
                    self.assertEqual(sub_dir.config_path, (extract_dir / 'agent.yaml').resolve())

                    models = discover_declared_models(extract_dir)
                    self.assertEqual(models, {DEFAULT_MODEL})
                    adapters = discover_adapters(extract_dir, adapter_extensions=frozenset({'.safetensors'}))
                    if adir is None:
                        self.assertEqual(adapters.adapters, {})
                    else:
                        self.assertEqual(list(adapters.adapters.keys()), [ADAPTER_NAME])
                        self.assertEqual(adapters.adapters[ADAPTER_NAME].rank, 4)

                    tool_reg = ToolRegistry()
                    for tname in (
                        'run_command', 'read_file', 'edit_file', 'write_file',
                        'get_status', 'submit_patch', 'get_code_neighbors',
                        'search_similar_code', 'get_code_subgraph',
                    ):
                        tool_reg.register(tname, lambda *a, **kw: None)

                    model_reg = ModelRegistry()
                    model_reg.register(DEFAULT_MODEL, f'hosted_vllm/{DEFAULT_MODEL}')

                    compiled = compile_submission(
                        submission_dir=extract_dir,
                        tool_registry=tool_reg,
                        model_registry=model_reg,
                        limits=limits,
                        generation_constraints=gen_constraints,
                        adapter_manifest=adapters,
                    )
                    self.assertEqual(compiled.name, 'swe_verifier_pipeline')
                    self.assertEqual(len(compiled.sub_agents), 2)
                    solver, repair = compiled.sub_agents
                    self.assertEqual(solver.name, 'swe_solver_agent')
                    self.assertEqual(solver.output_key, 'solver_summary')
                    self.assertEqual(solver.include_contents, 'default')
                    self.assertIs(solver.disallow_transfer_to_parent, True)
                    self.assertIs(solver.disallow_transfer_to_peers, True)
                    self.assertEqual(len(solver.tools), 10)
                    analyzer_tool = solver.tools[-1]
                    self.assertIs(analyzer_tool.skip_summarization, True)
                    self.assertEqual(analyzer_tool.agent.name, 'code_analyzer_agent')
                    self.assertEqual(analyzer_tool.agent.model, f'hosted_vllm/{DEFAULT_MODEL}')

                    self.assertEqual(repair.name, 'swe_verifier_repair_agent')
                    self.assertEqual(repair.include_contents, 'none')
                    self.assertIs(repair.disallow_transfer_to_parent, True)
                    self.assertIs(repair.disallow_transfer_to_peers, True)
                    self.assertEqual(len(repair.tools), 7)

                    if adir is None:
                        self.assertEqual(solver.model, f'hosted_vllm/{DEFAULT_MODEL}')
                        self.assertEqual(repair.model, f'hosted_vllm/{DEFAULT_MODEL}')
                    else:
                        self.assertEqual(solver.model, f'hosted_vllm/{DEFAULT_MODEL}:{ADAPTER_NAME}')
                        self.assertEqual(repair.model, f'hosted_vllm/{DEFAULT_MODEL}:{ADAPTER_NAME}')

                    eval_data = yaml.safe_load((extract_dir / 'eval_config.yaml').read_text(encoding='utf-8'))
                    self.assertEqual(eval_data['evaluation'], DEFAULT_EVAL_CONFIG)
                    self.assertEqual(DEFAULT_SAMPLING['max_output_tokens'], 6144)
        finally:
            if added and whl_str in sys.path:
                sys.path.remove(whl_str)
            for key in list(sys.modules):
                if key not in saved_modules:
                    sys.modules.pop(key, None)


if __name__ == '__main__':
    unittest.main()
