"""TDD behavioral tests for verify_patch_skill (real git repos, real py_compile, zero mocks)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import verify_patch_skill


def _init_git_repo(root: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
    subprocess.run(['git', 'init', '-q'], cwd=root, check=True)
    subprocess.run(['git', 'config', 'user.email', 'test@example.com'], cwd=root, check=True)
    subprocess.run(['git', 'config', 'user.name', 'Test'], cwd=root, check=True)
    subprocess.run(['git', 'add', '-A'], cwd=root, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'baseline'], cwd=root, check=True)
    subprocess.run(['git', 'tag', '_swegemma_baseline'], cwd=root, check=True)
    return root


class VerifyPatchSkillTest(unittest.TestCase):
    def test_cleans_root_scratch_scripts_while_preserving_nested_package_modules(self):
        """Catches leaving root repro/debug scripts in diff OR stripping nested pkg/debug_helper.py."""
        with TemporaryDirectory() as tmp:
            repo = _init_git_repo(Path(tmp), {
                'pkg/__init__.py': '',
                'pkg/debug_helper.py': 'def helper():\n    return 1\n',
                'tests/test_debug_helper.py': (
                    'import unittest\nfrom pkg.debug_helper import helper\n'
                    'class T(unittest.TestCase):\n'
                    '    def test_h(self): self.assertEqual(helper(), 2)\n'
                ),
            })
            (repo / 'repro.py').write_text('print("repro")\n', encoding='utf-8')
            (repo / 'debug_check.py').write_text('print("dbg")\n', encoding='utf-8')
            (repo / 'pkg/debug_helper.py').write_text('def helper():\n    return 2\n', encoding='utf-8')

            report = verify_patch_skill.verify_workspace(repo, run_tests=False)

            self.assertFalse((repo / 'repro.py').exists())
            self.assertFalse((repo / 'debug_check.py').exists())
            self.assertTrue((repo / 'pkg/debug_helper.py').exists())
            self.assertEqual(sorted(report['cleaned_scratch']), ['debug_check.py', 'repro.py'])
            self.assertEqual(report['files_changed'], ['pkg/debug_helper.py'])
            self.assertTrue(report['compile_ok'])
            self.assertTrue(report['ready_to_submit'])

    def test_reverts_tracked_and_untracked_test_file_modifications(self):
        """Catches leaving edits or new files under tests/ or root test_*.py."""
        with TemporaryDirectory() as tmp:
            repo = _init_git_repo(Path(tmp), {
                'pkg/__init__.py': '',
                'pkg/core.py': 'def add(a, b):\n    return a - b\n',
                'tests/test_core.py': 'def test_ok():\n    assert True\n',
            })
            (repo / 'pkg/core.py').write_text('def add(a, b):\n    return a + b\n', encoding='utf-8')
            (repo / 'tests/test_core.py').write_text('def test_ok():\n    assert False\n', encoding='utf-8')
            (repo / 'tests/test_new_hack.py').write_text('def test_hack():\n    assert True\n', encoding='utf-8')
            (repo / 'test_root_tmp.py').write_text('assert True\n', encoding='utf-8')

            report = verify_patch_skill.verify_workspace(repo, run_tests=False)

            self.assertEqual((repo / 'tests/test_core.py').read_text(encoding='utf-8'), 'def test_ok():\n    assert True\n')
            self.assertFalse((repo / 'tests/test_new_hack.py').exists())
            self.assertFalse((repo / 'test_root_tmp.py').exists())
            self.assertEqual(
                sorted(report['reverted_tests']),
                ['test_root_tmp.py', 'tests/test_core.py', 'tests/test_new_hack.py'],
            )
            self.assertEqual(report['files_changed'], ['pkg/core.py'])
            self.assertTrue(report['ready_to_submit'])

    def test_rejects_empty_diff_as_not_ready(self):
        """Catches claiming ready_to_submit=True when workspace has no package-source diff."""
        with TemporaryDirectory() as tmp:
            repo = _init_git_repo(Path(tmp), {
                'pkg/app.py': 'VALUE = 1\n',
            })
            (repo / 'repro_only.py').write_text('print(1)\n', encoding='utf-8')

            report = verify_patch_skill.verify_workspace(repo, run_tests=False)

            self.assertFalse(report['ready_to_submit'])
            self.assertEqual(report['files_changed'], [])
            self.assertEqual(report['cleaned_scratch'], ['repro_only.py'])
            self.assertIn('empty', report['failure_summary'].lower())

    def test_detects_syntax_error_and_literal_escaped_newline_in_modified_python(self):
        """Catches fastapi_14609-style literal \\n syntax corruption via real py_compile."""
        with TemporaryDirectory() as tmp:
            repo = _init_git_repo(Path(tmp), {
                'pkg/compat.py': 'from pkg import a\n',
            })
            (repo / 'pkg/compat.py').write_text('from pkg import (\\n    a,\\n)\n', encoding='utf-8')

            report = verify_patch_skill.verify_workspace(repo, run_tests=False)

            self.assertFalse(report['compile_ok'])
            self.assertFalse(report['ready_to_submit'])
            self.assertEqual(report['files_changed'], ['pkg/compat.py'])
            self.assertIn('pkg/compat.py', report['failure_summary'])

    def test_discovers_matching_module_tests_and_reports_pass_and_failure(self):
        """Catches broken module->test discovery or missed test assertion failures."""
        with TemporaryDirectory() as tmp:
            repo = _init_git_repo(Path(tmp), {
                'pkg/__init__.py': '',
                'pkg/console.py': 'def greet(name):\n    return f"hi {name}"\n',
                'tests/__init__.py': '',
                'tests/test_console.py': (
                    'import unittest\n'
                    'from pkg.console import greet\n\n'
                    'class TestConsole(unittest.TestCase):\n'
                    '    def test_greet(self):\n'
                    '        self.assertEqual(greet("world"), "hello world")\n'
                ),
                'tests/test_unrelated.py': (
                    'import unittest\n'
                    'class TestUnrelated(unittest.TestCase):\n'
                    '    def test_broken(self):\n'
                    '        self.fail("unrelated test must not be selected")\n'
                ),
            })

            # Wrong edit -> discovered test_console.py must fail
            (repo / 'pkg/console.py').write_text('def greet(name):\n    return f"yo {name}"\n', encoding='utf-8')
            fail_report = verify_patch_skill.verify_workspace(repo, run_tests=True)
            self.assertEqual(fail_report['matched_tests'], ['tests/test_console.py'])
            self.assertNotEqual(fail_report['test_exit_code'], 0)
            self.assertFalse(fail_report['ready_to_submit'])

            # Correct edit -> discovered test_console.py must pass while skipping test_unrelated.py
            (repo / 'pkg/console.py').write_text('def greet(name):\n    return f"hello {name}"\n', encoding='utf-8')
            pass_report = verify_patch_skill.verify_workspace(repo, run_tests=True)
            self.assertEqual(pass_report['matched_tests'], ['tests/test_console.py'])
            self.assertEqual(pass_report['test_exit_code'], 0)
            self.assertTrue(pass_report['ready_to_submit'])

    def test_cli_outputs_valid_json_with_expected_exit_code(self):
        """Exercises real CLI execution contract (exit 0 on ready, exit 1 on failure, JSON stdout)."""
        script = Path(__file__).resolve().parent / 'verify_patch_skill.py'
        with TemporaryDirectory() as tmp:
            repo = _init_git_repo(Path(tmp), {
                'pkg/__init__.py': '',
                'pkg/math_ops.py': 'def double(x):\n    return x\n',
                'tests/test_math_ops.py': (
                    'import unittest\nfrom pkg.math_ops import double\n'
                    'class T(unittest.TestCase):\n'
                    '    def test_d(self): self.assertEqual(double(3), 6)\n'
                ),
            })

            # Unmodified -> exit 1
            r_empty = subprocess.run(
                [sys.executable, str(script), '--workspace', str(repo)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_empty.returncode, 1)
            payload_empty = json.loads(r_empty.stdout)
            self.assertFalse(payload_empty['ready_to_submit'])

            # Fixed -> exit 0
            (repo / 'pkg/math_ops.py').write_text('def double(x):\n    return x * 2\n', encoding='utf-8')
            r_ok = subprocess.run(
                [sys.executable, str(script), '--workspace', str(repo)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_ok.returncode, 0, msg=r_ok.stdout + r_ok.stderr)
            payload_ok = json.loads(r_ok.stdout)
            self.assertTrue(payload_ok['ready_to_submit'])
            self.assertEqual(payload_ok['files_changed'], ['pkg/math_ops.py'])

    def test_reverts_staged_test_modifications_and_deleted_tracked_tests(self):
        """Catches staged (`git add`) edits or deletions under tests/ surviving cleanup."""
        with TemporaryDirectory() as tmp:
            repo = _init_git_repo(Path(tmp), {
                'pkg/app.py': 'X = 1\n',
                'tests/test_app.py': 'def test_orig():\n    assert True\n',
                'tests/test_keep.py': 'def test_keep():\n    assert True\n',
            })
            (repo / 'pkg/app.py').write_text('X = 2\n', encoding='utf-8')
            (repo / 'tests/test_app.py').write_text('def test_orig():\n    assert False\n', encoding='utf-8')
            subprocess.run(['git', 'add', 'tests/test_app.py'], cwd=repo, check=True)
            (repo / 'tests/test_keep.py').unlink()
            subprocess.run(['git', 'add', 'tests/test_keep.py'], cwd=repo, check=True)

            report = verify_patch_skill.verify_workspace(repo, run_tests=False)

            self.assertEqual((repo / 'tests/test_app.py').read_text(encoding='utf-8'), 'def test_orig():\n    assert True\n')
            self.assertTrue((repo / 'tests/test_keep.py').is_file())
            self.assertEqual(report['files_changed'], ['pkg/app.py'])
            self.assertTrue(report['ready_to_submit'])

    def test_handles_hanging_targeted_test_with_timeout_124(self):
        """Catches hanging targeted tests blocking verification without returning exit_code=124."""
        with TemporaryDirectory() as tmp:
            repo = _init_git_repo(Path(tmp), {
                'pkg/__init__.py': '',
                'pkg/slow.py': 'def run():\n    return 1\n',
                'tests/__init__.py': '',
                'tests/test_slow.py': (
                    'import time, unittest\n'
                    'class T(unittest.TestCase):\n'
                    '    def test_hang(self):\n'
                    '        time.sleep(5)\n'
                ),
            })
            (repo / 'pkg/slow.py').write_text('def run():\n    return 2\n', encoding='utf-8')

            report = verify_patch_skill.verify_workspace(repo, run_tests=True, test_timeout_seconds=1)

            self.assertEqual(report['test_exit_code'], 124)
            self.assertFalse(report['ready_to_submit'])
            self.assertIn('timed out', report['failure_summary'].lower())


if __name__ == '__main__':
    unittest.main()
