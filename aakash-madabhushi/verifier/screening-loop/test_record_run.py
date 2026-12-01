from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from build_grpo_screening import ADAPTER, AGENT_ADAPTER_SETTING, SUBMISSION_FILES
from record_run import append_run, checked_outcomes, is_model_context_stop, replay_provenance


CONTEXT_STOP = (
    'Sandbox execution error: litellm.ContextWindowExceededError: litellm.BadRequestError: '
    "ContextWindowExceededError: OpenAIException - This model's maximum context length is 32768 tokens. "
    'However, you requested 16384 output tokens and your prompt contains at least '
    '16385 input tokens, for a total of at least 32769 tokens. '
    'Please reduce the length of the input prompt or the number of requested output tokens. '
    '(parameter=input_tokens, value=16385)'
)


class ModelContextStopTest(TestCase):
    def test_accepts_verified_context_overflow(self):
        run = {'stop_reason': CONTEXT_STOP, 'timed_out': False, 'source': 'recovered_at_deadline'}
        self.assertTrue(is_model_context_stop(run, 16384))
        self.assertTrue(is_model_context_stop(run | {'source': None}, 16384))

    def test_rejects_other_execution_errors_or_inconsistent_evidence(self):
        run = {'stop_reason': CONTEXT_STOP, 'timed_out': False, 'source': 'recovered_at_deadline'}
        changes = (
            {'timed_out': True},
            {'source': 'submitted'},
            {'stop_reason': 'Sandbox execution error: docker exec failed'},
            {'stop_reason': CONTEXT_STOP.replace('32768', '65536')},
            {'stop_reason': CONTEXT_STOP.replace('32769', '32770')},
            {'stop_reason': CONTEXT_STOP.replace('at least 16385 input', 'at least 16384 input')},
            {'stop_reason': CONTEXT_STOP.replace('16385', '16384').replace('32769', '32768')},
        )
        for change in changes:
            with self.subTest(change=change):
                self.assertFalse(is_model_context_stop(run | change, 16384))
        self.assertFalse(is_model_context_stop(run, 8192))


class CheckedOutcomesTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.generation = Path(directory.name) / 'generation'
        self.replay = Path(directory.name) / 'replay'
        self.task = {'instance_id': 'issue', 'repo': 'test/example', 'base_commit': '0' * 40}
        self.diff = self.generation / 'issue/a1.diff'
        self.diff.parent.mkdir(parents=True)
        self.replay.mkdir()
        self.config = self.generation / 'effective_config.json'
        self.config.write_text('{"sampling": {"max_output_tokens": 16384}}')

    def outcomes(self, *, diff=b'', scores=(), stop='patch submitted', provenance=None):
        self.diff.write_bytes(diff)
        row = self.task | {
            'patch_sha256': sha256(diff).hexdigest() if diff else None,
            'source': 'submitted' if diff else None, 'stop_reason': stop,
            'timed_out': False, 'total_seconds': 1.0,
        }
        (self.generation / 'generation-metrics.json').write_text(json.dumps([row]))
        (self.replay / 'replay-metrics.json').write_text(json.dumps(scores))
        return checked_outcomes([self.task], self.generation, self.replay, {}, provenance=provenance)

    def test_context_stop_validates_against_configured_max_output_tokens(self):
        # Context overflow is recognized for any config whose max_output_tokens matches the error.
        self.assertEqual(self.outcomes(stop=CONTEXT_STOP)[0]['label'], 'empty')
        self.config.write_text('{"sampling": {"max_output_tokens": 8192}}')
        with self.assertRaisesRegex(ValueError, 'audit generation failure'):
            self.outcomes(stop=CONTEXT_STOP)
        # Strict mode still enforces exact config SHA match when requested.
        self.config.write_text('{"sampling": {"max_output_tokens": 16384}}')
        with self.assertRaisesRegex(ValueError, 'audit generation failure'):
            checked_outcomes(
                [self.task], self.generation, self.replay, {}, strict_context_config=True,
            )

    def test_replay_rows_must_match_frozen_patches(self):
        self.assertEqual(self.outcomes()[0]['label'], 'empty')
        with self.assertRaisesRegex(ValueError, 'missing candidate replay'):
            self.outcomes(diff=b'saved patch')
        with self.assertRaisesRegex(ValueError, 'empty generation has patch evidence'):
            self.outcomes(scores=[self.task | {'arm': 'candidate'}])

    def test_matched_grpo_context_stop_requires_the_exact_screened_config(self):
        root = self.generation.parent
        weights = b'synthetic adapter'
        adapter = {'ref': 'owner/training/4', 'weights_sha256': sha256(weights).hexdigest(),
                   'serving_config': {'r': 4}}
        original_agent = b'model: base\n'
        candidate_agent = original_agent + AGENT_ADAPTER_SETTING.encode()
        submission = root / 'submission.zip'

        def package(adapter_weights):
            contents = {'agent.yaml': candidate_agent,
                        f'adapters/{ADAPTER}/adapter_config.json': json.dumps(adapter['serving_config']),
                        f'adapters/{ADAPTER}/adapter_model.safetensors': adapter_weights}
            with ZipFile(submission, 'w') as archive:
                for name in SUBMISSION_FILES:
                    archive.writestr(name, contents.get(name, ''))
            return sha256(submission.read_bytes()).hexdigest()

        control = {
            'lora_enabled': False, 'generation_inputs_sha256': 'b' * 64,
            'agent_config_sha256': {'agent.yaml': sha256(original_agent).hexdigest()},
            'sampling': {'max_output_tokens': 16384},
        }
        digest = sha256((json.dumps(control, indent=2) + '\n').encode()).hexdigest()
        candidate = control | {
            'lora_enabled': True, 'grpo_adapter': adapter,
            'agent_config_sha256': {'agent.yaml': sha256(candidate_agent).hexdigest()},
            'submission_sha256': package(weights),
        }
        self.config.write_text(json.dumps(candidate, indent=2) + '\n')
        (self.generation / 'grpo-adapter-probe.json').write_text(json.dumps({
            'changed': True, 'weights_sha256': adapter['weights_sha256'],
        }))
        # Without strict_context_config, verified 16384 context overflow is accepted directly.
        self.assertEqual(self.outcomes(stop=CONTEXT_STOP)[0]['label'], 'empty')
        receipt = {'generation_ref': 'owner/screening/1', 'protocol_sha256': 'c' * 64,
                   'generation_sha256': sha256((self.generation / 'generation-metrics.json').read_bytes()).hexdigest()}
        (self.replay / 'replay-provenance.json').write_text(json.dumps(receipt))
        notebook, scorer = root / 'build.ipynb', root / 'scorer.py'
        notebook.write_text('{}')
        scorer.write_text('\n'.join((f'GENERATION_REF = {receipt["generation_ref"]!r}',
                                     f'GENERATION_SHA = {receipt["generation_sha256"]!r}',
                                     f'PROTOCOL_SHA = {receipt["protocol_sha256"]!r}')))
        with patch('record_run.MODEL_CONTEXT_CONFIG_SHA256', digest):
            proof = replay_provenance(self.generation, self.replay, notebook, scorer)
            self.assertEqual(self.outcomes(stop=CONTEXT_STOP, provenance=proof)[0]['label'], 'empty')
            candidate['submission_sha256'] = package(b'different adapter')
            self.config.write_text(json.dumps(candidate, indent=2) + '\n')
            with self.assertRaisesRegex(ValueError, 'does not contain the verified adapter'):
                replay_provenance(self.generation, self.replay, notebook, scorer)
            candidate['submission_sha256'] = package(weights)
            candidate['sampling'] = {'max_output_tokens': 8192}
            self.config.write_text(json.dumps(candidate, indent=2) + '\n')
            with self.assertRaisesRegex(ValueError, 'audit generation failure'):
                self.outcomes(stop=CONTEXT_STOP, provenance=proof)
            with self.assertRaisesRegex(ValueError, 'differs from the pinned control beyond the adapter'):
                replay_provenance(self.generation, self.replay, notebook, scorer)


class GrpoKeepTest(TestCase):
    def test_two_net_solves_keeps_grpo_adapter_and_tracks_fewer_empty(self):
        tasks = [{'instance_id': name} for name in ('a', 'b', 'c')]

        def rows(labels):
            sources = {'solved': 'submitted', 'assertion_fail': 'submitted', 'empty': None}
            return [task | {'label': label, 'source': sources[label], 'total_seconds': 1.0}
                    for task, label in zip(tasks, labels, strict=True)]

        with TemporaryDirectory() as directory:
            ledger = Path(directory) / 'ledger.json'
            markdown = Path(directory) / 'runs.md'
            markdown.write_text(Path(__file__).with_name('runs.md').read_text())
            common = {'protocol_sha256': 'a' * 64}
            append_run(ledger, markdown, tasks, rows(['assertion_fail', 'assertion_fail', 'empty']),
                       '1' * 40, '1', 'control', 1.0, common)
            trained = common | {'grpo_adapter_sha256': 'b' * 64}
            flat_empty = append_run(ledger, markdown, tasks, rows(['solved', 'solved', 'empty']),
                                    '2' * 40, '2', 'GRPO adapter', 1.0, trained)
            self.assertEqual(flat_empty['decision']['net'], 2)
            self.assertFalse(flat_empty['decision']['fewer_empty'])
            self.assertTrue(flat_empty['decision']['kept'])
            fewer = append_run(ledger, markdown, tasks, rows(['solved', 'assertion_fail', 'solved']),
                               '3' * 40, '3', 'GRPO adapter', 1.0, trained)
            self.assertTrue(fewer['decision']['fewer_empty'])
            self.assertFalse(fewer['decision']['kept'])
