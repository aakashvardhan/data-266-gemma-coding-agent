"""Continuous test runner for the Gemma 4 verifier, selector, and GRPO RL stack.

Runs the deterministic unit suite, failure-injection checks, and multi-step GRPO
convergence tests with per-case latency telemetry, repeat-soak mode, and
machine-readable JSON reporting for CI or pre-Kaggle launch gates.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import unittest


HERE = Path(__file__).resolve().parent

SUITE_PATTERNS = {
    'all': ('test_*.py',),
    'grpo': (
        'test_grpo_group.py',
        'test_grpo_preflight.py',
        'test_grpo_reward.py',
        'test_grpo_screening.py',
        'test_grpo_continuous.py',
        'test_grpo_tuner.py',
        'test_rest_em.py',
    ),
    'verifier': (
        'test_submission_common.py',
        'test_verifier_selector.py',
        'test_jail_and_ledger.py',
        'test_record_run.py',
        'test_grpo_preflight.py',
        'test_grpo_reward.py',
        'test_three_lever_policy.py',
        'test_build_submission_v3.py',
        'test_build_submission_v4_v5.py',
        'test_verify_patch_skill.py',
    ),
    'legacy': (
        'test_grpo_group.py',
        'test_grpo_preflight.py',
        'test_grpo_reward.py',
        'test_grpo_screening.py',
        'test_record_run.py',
    ),
}


@dataclass
class CaseRecord:
    test_id: str
    status: str
    seconds: float
    detail: str | None = None


class TelemetryTestResult(unittest.TextTestResult):
    def __init__(self, stream, descriptions, verbosity):
        super().__init__(stream, descriptions, verbosity)
        self.case_records: list[CaseRecord] = []
        self._started: dict[str, float] = {}

    def startTest(self, test):
        self._started[test.id()] = time.perf_counter()
        super().startTest(test)

    def _elapsed(self, test) -> float:
        started = self._started.pop(test.id(), None)
        return 0.0 if started is None else round(time.perf_counter() - started, 6)

    def addSuccess(self, test):
        super().addSuccess(test)
        self.case_records.append(CaseRecord(test.id(), 'pass', self._elapsed(test)))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.case_records.append(
            CaseRecord(test.id(), 'fail', self._elapsed(test), self._exc_info_to_string(err, test))
        )

    def addError(self, test, err):
        super().addError(test, err)
        self.case_records.append(
            CaseRecord(test.id(), 'error', self._elapsed(test), self._exc_info_to_string(err, test))
        )

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.case_records.append(CaseRecord(test.id(), 'skip', self._elapsed(test), reason))


def load_suite(suite_name: str, directory: Path = HERE) -> unittest.TestSuite:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    seen: set[str] = set()
    for pattern in SUITE_PATTERNS[suite_name]:
        discovered = loader.discover(str(directory), pattern=pattern, top_level_dir=str(directory))
        for group in discovered:
            for item in group:
                if isinstance(item, unittest.TestSuite):
                    for case in item:
                        cid = case.id()
                        if cid not in seen:
                            seen.add(cid)
                            suite.addTest(case)
                else:
                    cid = item.id()
                    if cid not in seen:
                        seen.add(cid)
                        suite.addTest(item)
    return suite


def git_head_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ['git', '-C', str(HERE), 'rev-parse', 'HEAD'],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def torch_version() -> str | None:
    try:
        import torch
        return getattr(torch, '__version__', None)
    except ImportError:
        return None


def run_continuous(
    *,
    suite_name: str = 'all',
    repeat: int = 1,
    verbosity: int = 2,
    fail_fast: bool = False,
    json_out: Path | None = None,
) -> dict:
    if repeat < 1:
        raise ValueError('repeat must be >= 1')
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))

    started_all = time.perf_counter()
    iterations = []
    overall_ok = True

    for iteration in range(1, repeat + 1):
        suite = load_suite(suite_name)
        runner = unittest.TextTestRunner(
            verbosity=verbosity,
            failfast=fail_fast,
            resultclass=TelemetryTestResult,
        )
        t0 = time.perf_counter()
        result: TelemetryTestResult = runner.run(suite)  # type: ignore[assignment]
        elapsed = round(time.perf_counter() - t0, 6)
        ok = result.wasSuccessful() and result.testsRun > 0
        overall_ok = overall_ok and ok
        iterations.append({
            'iteration': iteration,
            'ok': ok,
            'tests_run': result.testsRun,
            'passed': sum(r.status == 'pass' for r in result.case_records),
            'failed': len(result.failures),
            'errors': len(result.errors),
            'skipped': len(result.skipped),
            'seconds': elapsed,
            'slowest_cases': [
                asdict(r) for r in sorted(result.case_records, key=lambda c: -c.seconds)[:5]
            ],
            'failures': [asdict(r) for r in result.case_records if r.status in {'fail', 'error'}],
        })
        if fail_fast and not ok:
            break

    report = {
        'suite': suite_name,
        'repeat': repeat,
        'ok': overall_ok,
        'total_seconds': round(time.perf_counter() - started_all, 6),
        'git_head': git_head_sha(),
        'python': platform.python_version(),
        'torch': torch_version(),
        'cwd': os.getcwd(),
        'iterations': iterations,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = json_out.with_suffix(json_out.suffix + '.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        tmp.replace(json_out)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=sorted(SUITE_PATTERNS), default='all')
    parser.add_argument('--repeat', type=int, default=1, help='Number of consecutive soak passes')
    parser.add_argument('--quiet', action='store_true')
    parser.add_argument('--fail-fast', action='store_true')
    parser.add_argument('--json-out', type=Path)
    args = parser.parse_args(argv)
    report = run_continuous(
        suite_name=args.suite,
        repeat=args.repeat,
        verbosity=1 if args.quiet else 2,
        fail_fast=args.fail_fast,
        json_out=args.json_out,
    )
    summary = (
        f"[continuous-tests] suite={report['suite']} repeat={report['repeat']} "
        f"ok={report['ok']} total_seconds={report['total_seconds']:.3f}s"
    )
    print(summary, flush=True)
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
