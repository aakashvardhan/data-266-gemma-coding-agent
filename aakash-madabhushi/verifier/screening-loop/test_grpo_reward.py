from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from build_grpo_reward import MAX_PATCH_BYTES, classify_replay, diff_text, testcase_fingerprint
from grpo_pilot import GIB, source_prompt, training_device_map
from jail_runtime import stage_binary


class RewardTest(unittest.TestCase):
    def test_exact_admitted_cases_are_required_for_binary_rewards(self):
        tests = {('suite', 'test_reproduces'): 'failure', ('suite', 'test_optional'): 'skipped'}
        record = {'testcases_sha256': testcase_fingerprint(tests)}
        failed = SimpleNamespace(error=None, resolved=False, test_exit_code=1)
        passed = SimpleNamespace(error=None, resolved=True, test_exit_code=0)
        self.assertEqual(classify_replay(record, failed, tests)['reward'], 0)
        tests['suite', 'test_reproduces'] = 'pass'
        self.assertEqual(classify_replay(record, passed, tests)['reward'], 1)
        self.assertIsNone(classify_replay(record, failed, tests)['reward'])
        self.assertIsNone(classify_replay(record, passed, None)['reward'])
        tests['suite', 'test_optional'] = 'pass'
        self.assertIsNone(classify_replay(record, passed, tests)['reward'])

    def test_diff_normalization_preserves_context_space_and_rejects_prose(self):
        diff = 'diff --git a/source.py b/source.py\n '
        self.assertEqual(diff_text(diff), diff + '\n')
        self.assertEqual(diff_text('```diff\n' + diff + '\n```'), diff + '\n')
        self.assertEqual(diff_text('\n '), '')
        self.assertIsNone(diff_text('Malformed patch'))
        self.assertIsNone(diff_text(diff + '\0'))
        self.assertIsNone(diff_text(diff + '\n```diff\n' + diff + '\n```'))

    def test_diff_size_limit_includes_final_newline(self):
        prefix = 'diff --git a/source.py b/source.py\n+'
        patch = prefix.ljust(MAX_PATCH_BYTES - 1, 'a')
        self.assertEqual(len(diff_text(patch).encode()), MAX_PATCH_BYTES)
        self.assertIsNone(diff_text(patch + 'a'))

    def test_normalizes_plain_single_hunk_paths_and_counts(self):
        body = '-    old()\n+    new()\n '
        plain = '--- src/module.py\n+++ src/module.py\n@@ -4,2 +4,1 @@ def example():\n' + body
        expected = '--- a/src/module.py\n+++ b/src/module.py\n@@ -4,2 +4,2 @@ def example():\n' + body + '\n'
        self.assertEqual(diff_text(f'```diff\n{plain}\n```'), expected)
        self.assertEqual(diff_text(plain.replace('+4,1', '+4,2')), expected)
        self.assertEqual(diff_text(expected), expected)
        self.assertEqual(diff_text(plain.replace('src/', 'a/')), expected.replace('src/', 'a/'))
        self.assertIsNone(diff_text(plain.replace('src/module.py', '../module.py')))
        self.assertIsNone(diff_text(plain.replace('+++ src/', '+++ other/')))
        self.assertIsNone(diff_text(f'```diff\n{plain}\n```\n```diff\n{plain}\n```'))

    def test_prompt_reads_only_the_frozen_source_path(self):
        requested = []

        def read_source(path):
            requested.append(path)
            return 'class TableDataElement:\n    def on_text(self):\n        pass'

        prompt = source_prompt('rich_4079', 'Highlighting is lost in table cells.', read_source)
        self.assertEqual(requested, ['rich/markdown.py'])
        self.assertIn('Highlighting is lost in table cells.', prompt)
        self.assertIn('0002:     def on_text(self):', prompt)

    def test_staging_which_accepts_the_debian_shell_shebang(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / 'which'
            source.write_bytes(b'#! /bin/sh\ncommand -v "$1"\n')
            root = Path(temp) / 'jail'
            stage_binary(root, str(source))
            staged = root / source.relative_to('/')
            self.assertEqual(staged.read_bytes(), source.read_bytes())
            self.assertEqual(staged.stat().st_mode & 0o777, 0o755)

    def test_places_whole_layers_on_eligible_cards_and_keeps_tied_embeddings_together(self):
        devices = [dict(index=index, free_bytes=gib * GIB, bf16=True)
                   for index, gib in enumerate((23, 23, 22, 12))]
        mapping = training_device_map(devices)
        self.assertNotIn('', mapping)
        self.assertEqual(mapping['lm_head'], mapping['model.language_model.embed_tokens'])
        self.assertEqual(mapping['model.language_model.layers.19'], 0)
        self.assertEqual(mapping['model.language_model.layers.30'], 1)
        self.assertEqual(mapping['model.language_model.layers.59'], 2)
        self.assertEqual({*mapping.values()}, {0, 1, 2})
        self.assertEqual(training_device_map([dict(index=2, free_bytes=30 * GIB, bf16=True)]), {'': 2})
        # Supports 2xT4 (15 GiB FP16 fallback) instead of failing before weight load.
        t4_devices = [dict(index=0, free_bytes=15 * GIB, bf16=False),
                      dict(index=1, free_bytes=15 * GIB, bf16=False)]
        self.assertEqual({*training_device_map(t4_devices).values()}, {0, 1})
        with self.assertRaises(RuntimeError):
            training_device_map(devices[:1])


if __name__ == '__main__':
    unittest.main()
