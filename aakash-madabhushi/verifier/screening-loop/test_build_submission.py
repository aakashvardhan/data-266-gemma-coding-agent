"""Tests for public submission packaging, validation, and unblocked GRPO defaults."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from build_grpo_reward import build as build_grpo, diff_text
from build_submission import ADAPTER_NAME, package, validate_submission
from grpo_pilot import MIN_MIXED_ISSUES


ARCHIVE = (
    Path(__file__).resolve().parents[2]
    / 'exp-1- baseline with starter code (using Gemma 4-31b model)-20261125T201924Z-1-001.zip'
)


def _synthetic_safetensors():
    header = json.dumps({
        'base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight': {
            'dtype': 'F32', 'shape': [4, 1], 'data_offsets': [0, 16],
        },
    }).encode('utf-8')
    return len(header).to_bytes(8, 'little') + header + (b'\x00' * 16)


class SubmissionBuilderTest(unittest.TestCase):
    def test_baseline_and_optimized_public_packages_validate(self):
        self.assertTrue(ARCHIVE.is_file(), f'Missing baseline archive: {ARCHIVE}')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            b_dir = root / 'baseline'
            o_dir = root / 'optimized'
            b_sha = package(ARCHIVE, b_dir, variant='baseline', public=True)
            o_sha = package(ARCHIVE, o_dir, variant='optimized', public=True)
            self.assertNotEqual(b_sha, o_sha)

            b_info = validate_submission(b_dir / 'submission.zip')
            o_info = validate_submission(o_dir / 'submission.zip')
            self.assertEqual(b_info['max_output_tokens'], 16384)
            self.assertEqual(b_info['thinking_budget'], 4096)
            self.assertEqual(b_info['adapters'], [])
            self.assertEqual(o_info['max_output_tokens'], 8192)
            self.assertEqual(o_info['thinking_budget'], 2048)
            self.assertEqual(o_info['adapters'], [])

            b_meta = json.loads((b_dir / 'kernel-metadata.json').read_text())
            o_meta = json.loads((o_dir / 'kernel-metadata.json').read_text())
            self.assertFalse(b_meta['is_private'])
            self.assertFalse(o_meta['is_private'])

            with ZipFile(o_dir / 'submission.zip') as zf:
                prompt = zf.read('prompts/system.md').decode('utf-8')
                self.assertIn('Make your first source edit by tool call 6', prompt)

    def test_grpo_adapter_bundling_and_validation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_dir = root / 'adapter'
            adapter_dir.mkdir()
            (adapter_dir / 'adapter_config.json').write_text(json.dumps({
                'r': 4, 'lora_alpha': 8, 'lora_dropout': 0.0, 'bias': 'none',
                'peft_type': 'LORA', 'task_type': 'CAUSAL_LM',
                'target_modules': ['model.language_model.layers.0.self_attn.q_proj'],
            }))
            (adapter_dir / 'adapter_model.safetensors').write_bytes(_synthetic_safetensors())
            out = root / 'grpo'
            package(ARCHIVE, out, variant='optimized', adapter_dir=adapter_dir, public=True)
            info = validate_submission(out / 'submission.zip')
            self.assertEqual(info['adapters'], [ADAPTER_NAME])
            self.assertEqual(info['adapter_tensors'], 1)

    def test_unblocked_grpo_defaults_and_diff_extraction(self):
        self.assertEqual(MIN_MIXED_ISSUES, 1)
        prose_wrapped = (
            'Here is the minimal fix:\n'
            '```diff\n'
            '--- rich/console.py\n'
            '+++ rich/console.py\n'
            '@@ -10,1 +10,1 @@\n'
            '-old()\n'
            '+new()\n'
            '```\n'
        )
        normalized = diff_text(prose_wrapped)
        self.assertIsNotNone(normalized)
        self.assertTrue(normalized.startswith('--- a/rich/console.py\n+++ b/rich/console.py\n'))

        multi_file = (
            '--- a.py\n+++ a.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n'
            '--- pkg/b.py\n+++ pkg/b.py\n@@ -3,1 +3,1 @@\n-y = 1\n+y = 2'
        )
        normalized_multi = diff_text(multi_file)
        self.assertIsNotNone(normalized_multi)
        self.assertIn('--- a/a.py\n+++ b/a.py\n', normalized_multi)
        self.assertIn('--- a/pkg/b.py\n+++ b/pkg/b.py\n', normalized_multi)

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / 'pilot'
            digest = build_grpo(out, shaped_grpo=True, use_saved_preflight=True)
            self.assertEqual(len(digest), 64)
            self.assertTrue((out / 'grpo-pilot-run.py').is_file())
            self.assertTrue((out / 'kernel-metadata.json').is_file())


if __name__ == '__main__':
    unittest.main()
