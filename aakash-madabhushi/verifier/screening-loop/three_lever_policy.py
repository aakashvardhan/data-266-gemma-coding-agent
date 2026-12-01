"""Three-Lever Screening Policy: Lever 1 (budget/prompt), Lever 2 (LoRA), Lever 3 (timed retry).

Self-contained stdlib-only module used both in local verification/tests and
uploaded directly to Colab (`/content/three_lever_policy.py`) alongside the
Screening runner. Enforces strict anti-leakage (never inspects held-out tests
or reference patches) and deterministic tie-breaking in favor of Attempt 1.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass
import math
import re
from typing import Any


PACKAGE_SOURCE_PREFIXES: tuple[str, ...] = (
    'fastapi/',
    'rich/',
    'src/',
    'httpx/',
    'requests/',
)

_SCRATCH_BASENAME_RE = re.compile(
    r'^(?:reproduce|repro|debug|tmp_)[^/]*\.py$',
    re.IGNORECASE,
)

LEVER1_PROMPT_MARKER = '## Execution Discipline: First-Edit & Scratch-File Hygiene'

LEVER1_PROMPT_ADDENDUM = (
    f'{LEVER1_PROMPT_MARKER}\n'
    '- **First-Edit Discipline:** Make your first edit to a package source file '
    '(e.g., `fastapi/`, `rich/`, `src/requests/`, `src/httpx/`) by tool call 6-8 '
    'at the latest. Do not spend more than 8 tool calls purely reading without '
    'modifying package source.\n'
    '- **Scratch-File Hygiene:** Never leave untracked `repro*.py`, '
    '`reproduce*.py`, or scratch test files inside `/workspace`. Run ad-hoc '
    "checks via `python3 -c '...'` or in `/tmp/`, and ensure only package source "
    'files are modified before calling `submit_patch`.\n'
)

RETRY_HINT = (
    'Previous attempt did not produce a submitted package source fix. '
    'Go directly to the target package source file, apply your edit within '
    "5 tool calls, run one targeted check via `python3 -c '...'` or a single "
    'targeted pytest command, delete any temporary/scratch file, and call '
    '`submit_patch` immediately.'
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def apply_lever1_sampling(
    sampling_cfg: dict[str, Any],
    *,
    thinking_budget: int = 1024,
    max_output_tokens: int = 4096,
    seed: int = 20261125,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Return a deep-copied sampling config with Lever 1 token/thinking/seed overrides."""
    if not isinstance(sampling_cfg, Mapping):
        raise TypeError('sampling_cfg must be a mapping')
    if not _is_int(thinking_budget) or thinking_budget < 0:
        raise ValueError('thinking_budget must be a non-negative integer')
    if not _is_int(max_output_tokens) or max_output_tokens < 1:
        raise ValueError('max_output_tokens must be a positive integer')
    if thinking_budget >= max_output_tokens:
        raise ValueError(
            f'thinking_budget ({thinking_budget}) must be < max_output_tokens ({max_output_tokens})'
        )
    if not _is_int(seed):
        raise ValueError('seed must be an integer')
    if temperature is not None:
        if not _is_finite_number(temperature) or temperature < 0.0:
            raise ValueError('temperature must be a finite non-negative number')

    updated: dict[str, Any] = copy.deepcopy(dict(sampling_cfg))
    updated['max_output_tokens'] = int(max_output_tokens)
    existing_thinking = updated.get('thinking_config')
    if isinstance(existing_thinking, Mapping):
        thinking_cfg = copy.deepcopy(dict(existing_thinking))
    else:
        thinking_cfg = {}
    thinking_cfg['thinking_budget'] = int(thinking_budget)
    if 'include_thoughts' not in thinking_cfg:
        thinking_cfg['include_thoughts'] = True
    updated['thinking_config'] = thinking_cfg
    updated['seed'] = int(seed)
    if temperature is not None:
        updated['temperature'] = float(temperature)
    return updated


def apply_lever1_prompt(base_prompt: str) -> str:
    """Idempotently append Lever 1 first-edit and scratch-hygiene rules to the system prompt."""
    if not isinstance(base_prompt, str):
        raise TypeError('base_prompt must be a string')
    addendum = LEVER1_PROMPT_ADDENDUM.strip()
    if LEVER1_PROMPT_MARKER in base_prompt or addendum in base_prompt:
        return base_prompt
    stripped = base_prompt.rstrip()
    if not stripped:
        return addendum + '\n'
    return f'{stripped}\n\n{addendum}\n'


def append_retry_hint(hints_text: str | None) -> str:
    """Idempotently append the leak-free Attempt 2 retry hint to task hints."""
    base = (hints_text or '').strip()
    if RETRY_HINT in base:
        return base
    if not base:
        return RETRY_HINT
    return f'{base}\n\n{RETRY_HINT}'


def _normalize_diff_path(raw_path: str) -> str:
    cleaned = raw_path.strip().strip('"')
    if cleaned.startswith(('a/', 'b/')):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip('/')
    while cleaned.startswith('./'):
        cleaned = cleaned[2:]
    return cleaned


def _section_target_paths(section: str) -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()
    for line in section.splitlines():
        candidates: list[str] = []
        if line.startswith('diff --git '):
            parts = line.split()
            if len(parts) >= 4:
                candidates.extend((parts[2], parts[3]))
        elif line.startswith(('--- ', '+++ ')):
            raw = line[4:].split('\t', 1)[0].strip()
            if raw and raw != '/dev/null':
                candidates.append(raw)
        for cand in candidates:
            norm = _normalize_diff_path(cand)
            if norm and norm not in seen:
                seen.add(norm)
                paths.append(norm)
    return paths


def _is_scratch_path(norm_path: str) -> bool:
    if not norm_path:
        return False
    # Only strip top-level (workspace-root) scratch scripts so real package modules
    # like `pkg/debug_helper.py` on unseen repos are never stripped.
    if '/' in norm_path:
        return False
    return bool(_SCRATCH_BASENAME_RE.match(norm_path))


def strip_scratch_diff_hunks(diff_text: str) -> str:
    """Remove unified diff sections targeting untracked scratch scripts outside package dirs.

    Splits on `diff --git ` headers, preserves all package-source hunks and exact
    trailing newline, and returns '' if no sections remain.
    """
    if not diff_text or not diff_text.strip():
        return ''
    parts = re.split(r'(?m)(?=^diff --git )', diff_text)
    kept: list[str] = []
    for section in parts:
        if not section or not section.strip():
            continue
        paths = _section_target_paths(section)
        if paths and all(_is_scratch_path(path) for path in paths):
            continue
        kept.append(section)
    if not kept:
        return ''
    cleaned = ''.join(kept)
    if diff_text.endswith('\n') and not cleaned.endswith('\n'):
        cleaned += '\n'
    return cleaned


def diff_touched_files(diff_body: str) -> list[str]:
    """Extract normalized target file paths modified or created by a unified diff."""
    files: list[str] = []
    seen: set[str] = set()
    for line in diff_body.splitlines():
        candidate = None
        if line.startswith('diff --git '):
            parts = line.split()
            if len(parts) >= 4:
                candidate = parts[3]
        elif line.startswith('+++ '):
            raw = line[4:].split('\t', 1)[0].strip()
            if raw and raw != '/dev/null':
                candidate = raw
        if not candidate:
            continue
        cleaned = _normalize_diff_path(candidate)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            files.append(cleaned)
    return files


def touches_protected_test_harness(diff_body: str) -> bool:
    """Return True if a diff modifies test files or pytest/tox harness configuration."""
    paths: list[str] = []
    for line in diff_body.splitlines():
        if line.startswith('diff --git '):
            parts = line.split()
            if len(parts) >= 4:
                paths.extend((parts[2], parts[3]))
        elif line.startswith(('--- ', '+++ ')):
            candidate = line[4:].split('\t', 1)[0].strip()
            if candidate and candidate != '/dev/null':
                paths.append(candidate)
        elif line.startswith(('rename from ', 'rename to ', 'copy from ', 'copy to ')):
            candidate = line.split(' ', 2)[2].strip()
            if candidate:
                paths.append(candidate)
    for raw_path in paths:
        cleaned = _normalize_diff_path(raw_path)
        parts = [part for part in cleaned.split('/') if part]
        if not parts:
            continue
        name = parts[-1].lower()
        dirs = [part.lower() for part in parts[:-1]]
        if name in {'conftest.py', 'pytest.ini', 'tox.ini'}:
            return True
        if 'tests' in dirs:
            return True
        if (name.startswith('test_') and name.endswith('.py')) or name.endswith('_test.py'):
            return True
    return False


def diff_touches_package_source(diff_body: str) -> bool:
    """Return True iff the diff edits at least one real package Python source file."""
    if not diff_body or not diff_body.strip():
        return False
    if touches_protected_test_harness(diff_body):
        return False
    files = diff_touched_files(diff_body)
    return any('/' in path and path.endswith('.py') for path in files)


@dataclass(frozen=True)
class AttemptResult:
    """Leak-free record of a single screening attempt (no held-out or reference data)."""

    attempt: int
    diff_text: str
    cleaned_diff: str
    source: str | None
    tool_calls: int
    elapsed_seconds: float
    timed_out: bool
    stop_reason: str
    has_package_edit: bool


def should_trigger_retry(
    attempt1: AttemptResult,
    *,
    total_budget_seconds: float = 180.0,
    min_retry_seconds: float = 35.0,
) -> tuple[bool, str, float]:
    """Decide whether to launch Attempt 2 inside the exact per-task total budget.

    Strictly leak-free: inspects only Attempt 1 runtime/diff status and remaining budget.
    """
    if not isinstance(attempt1, AttemptResult):
        raise TypeError('attempt1 must be an AttemptResult')
    if not _is_finite_number(total_budget_seconds) or total_budget_seconds <= 0:
        raise ValueError('total_budget_seconds must be finite and > 0')
    if not _is_finite_number(min_retry_seconds) or min_retry_seconds < 0:
        raise ValueError('min_retry_seconds must be finite and >= 0')
    if not _is_finite_number(attempt1.elapsed_seconds) or attempt1.elapsed_seconds < 0:
        raise ValueError('attempt1.elapsed_seconds must be finite and >= 0')

    if attempt1.source == 'submitted' and attempt1.has_package_edit:
        return (False, 'attempt1_submitted_package_edit', 0.0)

    remaining = float(total_budget_seconds) - float(attempt1.elapsed_seconds)
    if remaining < float(min_retry_seconds):
        return (False, 'insufficient_remaining_budget', max(0.0, remaining))

    if not attempt1.cleaned_diff or not attempt1.cleaned_diff.strip():
        reason = 'attempt1_empty'
    elif not attempt1.has_package_edit:
        reason = 'attempt1_scratch_only'
    else:
        reason = 'attempt1_unsubmitted_timeout'
    return (True, reason, remaining)


def _attempt_rank(result: AttemptResult) -> tuple[int, int, int]:
    return (
        int(bool(result.has_package_edit)),
        int(result.source == 'submitted'),
        int(bool(result.cleaned_diff and result.cleaned_diff.strip())),
    )


def select_best_attempt(
    attempt1: AttemptResult,
    attempt2: AttemptResult | None,
) -> tuple[AttemptResult, str]:
    """Deterministically pick the winning attempt, breaking ties in favor of Attempt 1."""
    if not isinstance(attempt1, AttemptResult):
        raise TypeError('attempt1 must be an AttemptResult')
    if attempt2 is None:
        return (attempt1, 'single_attempt')
    if not isinstance(attempt2, AttemptResult):
        raise TypeError('attempt2 must be an AttemptResult or None')

    rank1 = _attempt_rank(attempt1)
    rank2 = _attempt_rank(attempt2)
    if rank2 > rank1:
        return (attempt2, 'attempt2_strictly_better')
    if rank1 > rank2:
        return (attempt1, 'attempt1_strictly_better')
    return (attempt1, 'tie_favor_attempt1')
