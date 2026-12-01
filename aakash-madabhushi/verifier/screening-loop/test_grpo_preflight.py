import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from build_grpo_preflight import MANIFEST, audit, sha256, snapshot_inputs, testcase_fingerprint


class RewardPreflightTest(unittest.TestCase):
    def test_audit_locks_archive_and_overlay_and_rejects_a_different_test(self):
        manifest = MANIFEST.read_bytes()
        records = json.loads(manifest)['ordered_tasks']
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'base.tgz'
            archive.write_bytes(b'base archive')
            cached = {}
            summary = []
            for record in records:
                issue = record['instance_id']
                overlay = root / f'{issue}.patch'
                overlay.write_text(issue)
                inputs = snapshot_inputs(root, record, lambda *_: (archive, archive, overlay), cached)
                summary.append(dict(record, reward_ready=True, snapshot_inputs=inputs,
                                    snapshot_head='head', snapshot_tree='tree'))
                for arm, resolved in (('base', False), ('reference', True)):
                    folder = root / issue / arm
                    folder.mkdir(parents=True)
                    metrics = dict(record, arm=arm, phase='pytest', snapshot_head='head',
                                   snapshot_tree='tree', resolved=resolved, error=None,
                                   test_exit_code=0 if resolved else 1, strict_apply_exit_code=0,
                                   junit=dict(tests=1, skipped=0, errors=0, failures=0 if resolved else 1))
                    (folder / 'metrics.json').write_text(json.dumps(metrics))
                    failure = '' if resolved else '<failure />'
                    (folder / 'junit.xml').write_text(
                        '<testsuite><testcase classname="test_module" name="test_original">'
                        f'{failure}</testcase></testsuite>'
                    )
            (root / 'reward-preflight.json').write_text(json.dumps(
                {'manifest_sha256': sha256(manifest).hexdigest(), 'tasks': summary}
            ))

            accepted = audit(root)['admitted_tasks']
            self.assertEqual(len(accepted), len(records))
            first = accepted[0]
            issue = first['instance_id']
            self.assertEqual(first['snapshot_inputs']['archive']['sha256'], sha256(b'base archive').hexdigest())
            self.assertEqual(first['snapshot_inputs']['overlay']['sha256'], sha256(issue.encode()).hexdigest())
            self.assertEqual(first['testcases_sha256'], testcase_fingerprint({
                ('test_module', 'test_original'): 'failure',
            }))

            different_test = root / issue / 'reference' / 'junit.xml'
            different_test.write_text(different_test.read_text().replace('test_original', 'test_other'))
            self.assertEqual(audit(root)['admitted_tasks'], accepted[1:])

            different_test.write_text(different_test.read_text().replace('test_other', 'test_original'))
            base = root / issue / 'base' / 'junit.xml'
            base.write_text(base.read_text().replace('<failure />', ''))
            self.assertEqual(audit(root)['admitted_tasks'], accepted[1:])


if __name__ == '__main__':
    unittest.main()
