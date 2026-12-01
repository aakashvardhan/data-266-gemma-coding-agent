"""Deterministic workspace patch verifier & hygiene cleaner for SWE-gemma sandboxes.

Stdlib-only so it can execute directly inside any competition sandbox or via ADK SkillToolset:
  1. Removes root-level untracked scratch scripts (preserving nested package modules).
  2. Reverts tracked/untracked modifications under `tests/` and root `test_*.py`/`*_test.py`.
  3. Verifies non-empty package-source diff and compiles every modified `.py` file via `py_compile`.
  4. Auto-discovers matching existing module test files under `tests/` and runs them with exact
     Kaggle pytest flags (falling back to `unittest` if pytest is unavailable).
  5. Emits a compact machine-readable JSON verdict and exits 0 iff ready to submit.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import py_compile
import re
import subprocess
import sys
from typing import Any


_ROOT_SCRATCH_RE = re.compile(
    r'^(?:repro|reproduce|debug|verify|scratch|tmp|my_model)[a-zA-Z0-9_.-]*\.py$',
    re.IGNORECASE,
)


def _is_test_path(rel_path: str) -> bool:
    norm = rel_path.replace('\\', '/').lstrip('./')
    name = Path(norm).name
    if norm.startswith('tests/') or '/tests/' in norm:
        return True
    return name.startswith('test_') or name.endswith('_test.py')


def _is_root_scratch(rel_path: str) -> bool:
    norm = rel_path.replace('\\', '/').lstrip('./')
    if '/' in norm:
        return False
    return bool(_ROOT_SCRATCH_RE.match(norm))


def _git(workspace: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['git', *args],
        cwd=workspace,
        capture_output=True,
        text=True,
        check=False,
    )


def _status_entries(workspace: Path) -> list[tuple[str, str]]:
    res = _git(workspace, 'status', '--porcelain=v1', '-uall')
    entries: list[tuple[str, str]] = []
    for line in res.stdout.splitlines():
        if len(line) < 4:
            continue
        code = line[:2]
        path = line[3:].strip()
        if ' -> ' in path:
            path = path.split(' -> ', 1)[1].strip()
        entries.append((code, path.strip('"')))
    return entries


def discover_matching_tests(workspace: Path, modified_files: list[str], *, max_tests: int = 4) -> list[str]:
    """Map modified package-source files to matching existing test files under tests/."""
    tests_dir = workspace / 'tests'
    if not tests_dir.is_dir():
        return []

    stems: list[str] = []
    for rel in modified_files:
        p = Path(rel)
        if p.suffix != '.py':
            continue
        stem = p.stem.lstrip('_')
        if stem and stem != 'init' and stem not in stems:
            stems.append(stem)
        parent = p.parent.name.lstrip('_')
        if parent and parent not in ('src', 'pkg', '.') and parent not in stems:
            stems.append(parent)

    all_test_files = sorted(
        p.relative_to(workspace).as_posix()
        for p in tests_dir.rglob('*.py')
        if p.is_file() and (p.name.startswith('test_') or p.name.endswith('_test.py'))
    )

    exact_matches: list[str] = []
    partial_matches: list[str] = []
    for tf in all_test_files:
        tname = Path(tf).stem.lower()
        for stem in stems:
            sl = stem.lower()
            if tname in (f'test_{sl}', f'{sl}_test'):
                if tf not in exact_matches:
                    exact_matches.append(tf)
                break
            if sl in tname and len(sl) >= 4:
                if tf not in partial_matches:
                    partial_matches.append(tf)
                break

    ordered = exact_matches + [m for m in partial_matches if m not in exact_matches]
    return ordered[:max_tests]


def _run_targeted_tests(workspace: Path, test_files: list[str], *, timeout_seconds: int = 30) -> tuple[int, str, str]:
    env = dict(os.environ)
    env['PYTHONSAFEPATH'] = '1'
    env['PYTHONNOUSERSITE'] = '1'
    env['PYTHONPATH'] = str(workspace) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')

    has_pytest = importlib.util.find_spec('pytest') is not None
    if has_pytest:
        cmd = [
            sys.executable, '-s', '-m', 'pytest',
            *test_files,
            '-p', 'no:anyio',
            '-o', 'timeout=0',
            '-o', 'python_classes=Test* *Test',
            '-x', '--tb=short', '-q',
        ]
    else:
        cmd = [sys.executable, '-s', '-m', 'unittest', '-v', *test_files]

    try:
        proc = subprocess.run(
            cmd,
            cwd=workspace,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        combined = (proc.stdout + '\n' + proc.stderr).strip()
        return proc.returncode, ' '.join(cmd), combined[-1500:]
    except subprocess.TimeoutExpired:
        return 124, ' '.join(cmd), f'Targeted tests timed out after {timeout_seconds}s'


def verify_workspace(
    workspace: str | Path = '.',
    *,
    run_tests: bool = True,
    test_timeout_seconds: int = 30,
) -> dict[str, Any]:
    """Clean scratch/test hygiene, verify syntax & non-empty diff, and run matching module tests."""
    ws = Path(workspace).resolve()
    cleaned_scratch: list[str] = []
    reverted_tests: list[str] = []

    # 1. Clean root-level untracked scratch scripts and revert any test modifications/additions.
    for code, rel in _status_entries(ws):
        is_untracked = code == '??'
        target = ws / rel
        if _is_test_path(rel):
            if is_untracked:
                if target.is_file():
                    target.unlink()
                    reverted_tests.append(rel)
            elif code.startswith('A'):
                _git(ws, 'rm', '-f', '--', rel)
                reverted_tests.append(rel)
            else:
                _git(ws, 'checkout', 'HEAD', '--', rel)
                reverted_tests.append(rel)
        elif is_untracked and _is_root_scratch(rel):
            if target.is_file():
                target.unlink()
                cleaned_scratch.append(rel)

    # 2. Gather remaining clean modified/added package-source files.
    files_changed = sorted({rel for _, rel in _status_entries(ws)})
    if not files_changed:
        return {
            'ready_to_submit': False,
            'files_changed': [],
            'cleaned_scratch': sorted(cleaned_scratch),
            'reverted_tests': sorted(reverted_tests),
            'compile_ok': True,
            'matched_tests': [],
            'test_cmd': '',
            'test_exit_code': None,
            'failure_summary': 'Empty diff: no package-source files modified.',
        }

    # 3. Compile every modified Python file via py_compile.
    compile_errors: list[str] = []
    for rel in files_changed:
        target = ws / rel
        if target.is_file() and target.suffix == '.py':
            try:
                py_compile.compile(str(target), doraise=True)
            except py_compile.PyCompileError as exc:
                compile_errors.append(f'{rel}: {exc.msg}')

    if compile_errors:
        return {
            'ready_to_submit': False,
            'files_changed': files_changed,
            'cleaned_scratch': sorted(cleaned_scratch),
            'reverted_tests': sorted(reverted_tests),
            'compile_ok': False,
            'matched_tests': [],
            'test_cmd': '',
            'test_exit_code': None,
            'failure_summary': '; '.join(compile_errors),
        }

    # 4. Discover and run matching existing module tests.
    matched_tests = discover_matching_tests(ws, files_changed)
    test_cmd = ''
    test_exit_code: int | None = None
    failure_summary = ''
    if run_tests and matched_tests:
        test_exit_code, test_cmd, tail = _run_targeted_tests(ws, matched_tests, timeout_seconds=test_timeout_seconds)
        if test_exit_code != 0:
            failure_summary = tail

    ready = (not compile_errors) and (test_exit_code in (None, 0))
    return {
        'ready_to_submit': ready,
        'files_changed': files_changed,
        'cleaned_scratch': sorted(cleaned_scratch),
        'reverted_tests': sorted(reverted_tests),
        'compile_ok': True,
        'matched_tests': matched_tests,
        'test_cmd': test_cmd,
        'test_exit_code': test_exit_code,
        'failure_summary': failure_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=Path('.'))
    parser.add_argument('--no-tests', action='store_true')
    parser.add_argument('--test-timeout', type=int, default=30)
    args = parser.parse_args(argv)
    report = verify_workspace(
        args.workspace,
        run_tests=not args.no_tests,
        test_timeout_seconds=args.test_timeout,
    )
    print(json.dumps(report, indent=2))
    return 0 if report['ready_to_submit'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
