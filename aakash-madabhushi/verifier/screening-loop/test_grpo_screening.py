from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from build_control import build as build_control
from build_grpo_reward import ADMISSION, reward
from build_grpo_screening import admitted_prompts, build


class ScreeningBuildTest(unittest.TestCase):
    def test_revised_prompts_require_the_exact_cpu_receipt(self):
        admitted = json.loads(ADMISSION.read_bytes())['admitted_tasks']
        run = {'status': 'COMPLETE', 'gpu_hours': 0, 'version': 7}
        outcomes = [{'instance_id': row['instance_id'], 'prompt_sha256': '1' * 64,
                     'base': reward('assertion_fail'), 'reference': reward('solved')}
                    for row in admitted]
        outcomes[0]['bad_python_control'] = reward('assertion_fail') | {'reason': 'candidate_test_error'}
        raw = json.dumps(outcomes).encode()
        receipt = {'run': run, 'results_sha256': sha256(raw).hexdigest()}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'results').mkdir()
            (root / 'terminal.json').write_text(json.dumps(run))
            path = root / 'results/grpo-reward-smoke.json'
            path.write_bytes(raw)
            (root / 'grpo-pilot-provenance.json').write_text(json.dumps(receipt))
            prompts, checked = admitted_prompts(root, root)
            self.assertEqual(list(prompts.items()), [(row['instance_id'], '1' * 64) for row in admitted])
            self.assertEqual(checked, receipt)
            with self.assertRaisesRegex(ValueError, 'pinned CPU reward controls'):
                admitted_prompts(root, None)
            path.write_bytes(raw.replace(b'1' * 64, b'2' * 64, 1))
            with self.assertRaisesRegex(ValueError, 'pinned CPU reward controls'):
                admitted_prompts(root, root)

    def test_candidate_preserves_the_control_and_requires_adapter_activation(self):
        inputs = 'aakashv100/gemma-verifier-screening-inputs/1'
        digest = '9' * 64
        receipt = {'ref': 'aakashv100/gemma-verifier-grpo-pilot/2',
                   'weights_sha256': '1' * 64, 'training_config_sha256': '2' * 64,
                   'serving_config': {'r': 4}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            build_control(root / 'baseline', inputs, digest)
            with patch('build_grpo_screening.adapter_evidence', return_value=receipt) as verified:
                build(root / 'candidate', inputs, digest, root / 'verified', pilot_controls=root / 'controls')
                verified.assert_called_once_with(root / 'verified', root / 'controls')
            original = json.loads((root / 'baseline/gemma-verifier-screening-control.ipynb').read_bytes())
            candidate = json.loads((root / 'candidate/gemma-verifier-grpo-screening.ipynb').read_bytes())
            changed = [i for i, (old, new) in enumerate(zip(original['cells'], candidate['cells'], strict=True))
                       if old != new]
            self.assertEqual(changed, [5, 10])
            setup = ''.join(candidate['cells'][5]['source'])
            self.assertIn('main_config.write(', setup)
            self.assertIn('assert hashlib.sha256(weights.read_bytes())', setup)
            self.assertIn("effective['submission_sha256']", setup)
            self.assertIn('adapters/grpo_lora/adapter_model.safetensors', setup)
            self.assertNotIn("task.instance_id == 'rich_4077'", setup)
            inference = ''.join(candidate['cells'][10]['source'])
            self.assertIn("assert set(adapter_map) == {'grpo_lora'}", inference)
            self.assertIn('assert changed', inference)
            metadata = json.loads((root / 'candidate/kernel-metadata.json').read_bytes())
            self.assertEqual(metadata['kernel_sources'], [inputs, receipt['ref']])
            self.assertTrue(metadata['is_private'])
            self.assertFalse(metadata['enable_internet'])


if __name__ == '__main__':
    unittest.main()
