"""Build and validate Kaggle-native v4 submission archives.

Grounded directly in raw ATIF trace forensics from v3-screening-base (8/24, 0 losses):
  1. Removes the `/tmp/` `write_file` path-traversal trap (eliminated 5/24 repro-only stalls).
  2. Fixes Gemma 4 `edit_file` missing-`old_string` / literal-`\\n` corruption loops with explicit
     3-arg discipline, 2-failure fallback, and mandatory `py_compile` checks.
  3. Mandates existing-module pytest verification using exact Kaggle harness flags
     (`PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 python3 -s -m pytest -p no:anyio -o timeout=0 -x --tb=short -q`)
     before calling `submit_patch` (15/16 v3 failures had 0 pytest runs).
  4. Activates Stage 2 (`swe_verifier_repair_agent`, `include_contents: none`) with guaranteed
     remaining budget via explicit `get_status()` handoff at tool call 24 or <150s remaining,
     drops the unused `code_analyzer` agent_tool (0/24 usage), and tightens `thinking_budget: 1024`
     / `max_output_tokens: 4096` for ~35-50% faster turns inside the 6-min / 44-call budget.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
from zipfile import ZipFile

try:
    from submission_common import (
        ADAPTER_NAME,
        ALLOWED_EXTENSIONS,
        ALLOWED_MODELS,
        ALLOWED_TOOLS,
        BENCHMARK,
        DEFAULT_MODEL,
        MAX_OUTPUT_TOKENS_LIMIT,
        MAX_SUBMISSION_BYTES,
        SEED,
        _SandboxedLlmAgentConfig,
        _render_llm_agent_yaml,
        _render_root_agent_yaml,
        build_common_config_files,
        build_submission_cli_parser,
        package_submission_artifacts,
        run_submission_cli,
        validate_builder_args,
        validate_sequential_submission,
    )
except ImportError:  # pragma: no cover
    from .submission_common import (  # type: ignore[no-redef]
        ADAPTER_NAME,
        ALLOWED_EXTENSIONS,
        ALLOWED_MODELS,
        ALLOWED_TOOLS,
        BENCHMARK,
        DEFAULT_MODEL,
        MAX_OUTPUT_TOKENS_LIMIT,
        MAX_SUBMISSION_BYTES,
        SEED,
        _SandboxedLlmAgentConfig,
        _render_llm_agent_yaml,
        _render_root_agent_yaml,
        build_common_config_files,
        build_submission_cli_parser,
        package_submission_artifacts,
        run_submission_cli,
        validate_builder_args,
        validate_sequential_submission,
    )


DEFAULT_SLUG = 'gemma-verifier-v4-submission'
DEFAULT_ADAPTER_SLUG = 'gemma-verifier-v4-lora-submission'

DEFAULT_V4_EVAL_CONFIG = {
    'timeout_seconds': 120,
    'max_tool_calls': 44,
    'max_time_minutes': 6,
    'max_turns': 80,
}

DEFAULT_V4_SAMPLING = {
    'temperature': 0.2,
    'repair_temperature': 0.35,
    'top_p': 0.95,
    'max_output_tokens': 4096,
    'thinking_budget': 1024,
    'include_thoughts': True,
    'seed': SEED,
}

REQUIRED_V4_FILES = (
    'agent.yaml',
    'configs/sampling.yaml',
    'configs/sampling_repair.yaml',
    'eval_config.yaml',
    'prompts/solver.md',
    'prompts/verifier_repair.md',
    'sub_agents/solver.yaml',
    'sub_agents/verifier_repair.yaml',
)


# ---------------------------------------------------------------------------
# v4 Prompts (100% grounded in v3 ATIF trace forensics)
# ---------------------------------------------------------------------------

SOLVER_PROMPT_V4 = """You are an expert autonomous software engineer resolving an issue in `/workspace` quickly, cleanly, and accurately.

## Workflow

### 1. Fast Targeted Search (Calls 1–4)
- Extract exact symbols, error strings, classes, functions, or filenames from the problem statement.
- Use `run_command` with `grep -rn "<symbol>" <pkg_dir>/ tests/` (or `search_similar_code` / `get_code_neighbors`) to jump straight to the exact file and line numbers. Never repeat identical `grep` commands or read an entire file sequentially chunk by chunk.
- Read ONLY the relevant 40–120 line window in the source file AND the matching existing test file in `tests/` so you understand existing behavior and edge cases before editing.

### 2. Decisive Source Edit (By Call 6–8)
- Apply your first edit to package source code by tool call 6–8 at the latest.
- **NEVER use `write_file` to create reproduction or debug scripts** (`repro*.py`, `debug*.py`, etc.). `write_file` only writes inside `/workspace` and pollutes `git diff`. Run any inline reproduction via `run_command("python3 -c '...'")`.
- **When calling `edit_file`, ALWAYS supply all 3 required arguments (`filepath`, `old_string`, `new_string`)** using real multi-line strings (NEVER literal `\\n` escape sequences).
- If `edit_file` fails twice on the same file, stop retrying it—re-read the exact lines with `read_file` or apply the small edit cleanly via `run_command("python3 -c ...")` and inspect `git diff <file>`.
- For documentation-code tasks (e.g., FastAPI `docs_src/`), edit executable files under `docs_src/`.
- **NEVER modify, create, or delete files under `tests/`** (`tests/`, `test_*.py`, `*_test.py`). Modifying tests causes automatic evaluation failure.

### 3. Mandatory Compile + Targeted Existing-Module Pytest (Exact Harness Flags)
- After editing, ALWAYS run ONE combined verification command:
  `python3 -m py_compile <modified_files> && PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 python3 -s -m pytest -p no:anyio -o timeout=0 -x --tb=short -q <matching_test_file>`
  (for example `tests/test_console.py`, `tests/test_syntax.py`, `tests/test_markdown.py`, `tests/test_compat.py`, `tests/test_utils.py`, or `-k <test_name>` for large test files).
- Also run a quick inline `python3 -c '...'` assertion covering the exact edge cases described in the problem statement (including empty strings, `None`, boundary values, and exact warning/exception classes).
- **NEVER run bare `pytest` or full-repo sweeps.** Never run `pip install` or search outside `/workspace`.

### 4. Verifier-Gated Submit OR Timely Handoff (Check `get_status()`)
- **ONLY call `submit_patch` when ALL FOUR hold:**
  1. `git diff --stat` shows clean package-source edits (`files_changed > 0`).
  2. Zero files under `tests/` are modified or created.
  3. Zero stray untracked scripts remain in `/workspace`.
  4. Both `py_compile` AND your targeted module `pytest` / inline checks exit 0.
- After `submit_patch` succeeds, immediately return a brief text summary so the session terminates.
- **Budget Checkpoint for Handoff:** Call `get_status()` after your first test run or around tool call 20. If `tool_calls_used >= 24` OR `time_seconds_remaining < 150` AND your check is STILL failing (or you have not yet edited package source), **DO NOT call `submit_patch`**. Stop immediately and return a concise 6-line handoff summary:
  - Exact files and line numbers inspected.
  - Current `git diff --stat` (or why no edit was made).
  - Exact failing command and error message.
  A fresh-context Verifier/Repair agent will take over with the remaining budget.
- **Re-invocation Guard:** If you are re-invoked with a continuation nudge when edits already exist in `git diff`, immediately return a 1-line handoff summary with zero tool calls so Stage 2 runs.
"""

VERIFIER_REPAIR_PROMPT_V4 = """You are a fresh-context Verifier and Repair software engineer operating on `/workspace`. You have a clean context window and full access to the repository state left by Stage 1.

## Problem Statement
{problem_description}

## Hints
{hints?}

## Prior Solver Handoff
{solver_summary?}

## Workflow

### Step 1: Inspect Workspace and Budget (1 Call)
- Run `git status --short && git diff --stat` via `run_command` and call `get_status()`.

### Step 2: Clean Hygiene Immediately
- Delete any stray untracked scratch scripts at workspace root (`rm -f repro*.py reproduce*.py debug*.py verify*.py my_model.py`).
- Revert any accidental changes under `tests/` (`git checkout -- tests/` and remove any untracked `test_*.py` / `*_test.py` files). Never modify test files.

### Step 3: Compile & Run Targeted Existing-Module Pytest
- If package-source files are already modified, run:
  `python3 -m py_compile <modified_files> && PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 python3 -s -m pytest -p no:anyio -o timeout=0 -x --tb=short -q <matching_test_file>`
- Check `git diff` for any syntax corruption (such as literal `\\n` escapes or missing imports).
- If compile + targeted module pytest + inline problem-statement check all exit 0 and `git status --short` is clean, call `submit_patch` immediately and return a brief summary.

### Step 4: Focused Repair and Submit
- If `git diff` is empty OR `py_compile` / `pytest` fails:
  1. Read ONLY the failing source lines and matching existing test lines with `read_file` or `grep -rn`.
  2. Apply the minimal correct fix to package source files. Always pass all 3 args (`filepath`, `old_string`, `new_string`) with real newlines to `edit_file`; if `edit_file` fails twice, apply the edit cleanly with `run_command("python3 -c ...")` and check `git diff`.
  3. Re-run `python3 -m py_compile <modified_files>` and the targeted `python3 -s -m pytest -p no:anyio -o timeout=0 -x --tb=short -q <matching_test_file>`.
  4. Verify `git status --short` has zero stray scripts and zero `tests/` edits.
  5. Call `submit_patch` before time or tool calls run out and return a concise completion summary.

## Strict Rules
- NEVER use `write_file` for scratch/repro scripts; use inline `python3 -c '...'`.
- NEVER run bare `pytest` or full-repo sweeps.
- NEVER modify `tests/`, `test_*.py`, or `*_test.py`.
- NEVER run `pip install` or search outside `/workspace`.
"""


# ---------------------------------------------------------------------------
# YAML Rendering
# ---------------------------------------------------------------------------

def _render_solver_v4_yaml(*, model: str, adapter_name: str | None) -> str:
    return _render_llm_agent_yaml(
        name='swe_solver_agent',
        description='Primary fast-search, edit, and targeted-verify software engineering agent.',
        model=model,
        adapter_name=adapter_name,
        output_key='solver_summary',
        instruction_path='../prompts/solver.md',
        tools=[
            'run_command',
            'read_file',
            'edit_file',
            'write_file',
            'get_status',
            'submit_patch',
            'get_code_neighbors',
            'search_similar_code',
            'get_code_subgraph',
        ],
        generate_content_config_path='../configs/sampling.yaml',
    )


def _render_verifier_repair_v4_yaml(*, model: str, adapter_name: str | None) -> str:
    return _render_llm_agent_yaml(
        name='swe_verifier_repair_agent',
        description='Fresh-context verifier and repair agent that validates, cleans, repairs, and submits the patch.',
        model=model,
        adapter_name=adapter_name,
        include_contents='none',
        instruction_path='../prompts/verifier_repair.md',
        tools=[
            'run_command',
            'read_file',
            'edit_file',
            'write_file',
            'get_status',
            'submit_patch',
            'search_similar_code',
        ],
        generate_content_config_path='../configs/sampling_repair.yaml',
    )


# ---------------------------------------------------------------------------
# Strict Submission Validator & Builder (v4)
# ---------------------------------------------------------------------------

def _check_v4_invariants(
    _archive: ZipFile,
    _file_names: set[str],
    visited_agents: dict[str, Any],
) -> None:
    solver_cfg = visited_agents.get('sub_agents/solver.yaml')
    repair_cfg = visited_agents.get('sub_agents/verifier_repair.yaml')
    if not isinstance(solver_cfg, _SandboxedLlmAgentConfig) or solver_cfg.output_key != 'solver_summary':
        raise ValueError('sub_agents/solver.yaml must be LlmAgent with output_key: solver_summary')
    if '/tmp/' in solver_cfg.instruction:
        raise ValueError('prompts/solver.md must NOT mention /tmp/ (causes write_file path-traversal loop)')
    if '-p no:anyio' not in solver_cfg.instruction or 'py_compile' not in solver_cfg.instruction:
        raise ValueError('prompts/solver.md must require py_compile and exact -p no:anyio pytest flags')

    if not isinstance(repair_cfg, _SandboxedLlmAgentConfig) or repair_cfg.include_contents != 'none':
        raise ValueError('sub_agents/verifier_repair.yaml must be LlmAgent with include_contents: none')
    if '{problem_description}' not in repair_cfg.instruction or '{solver_summary?}' not in repair_cfg.instruction or '{hints?}' not in repair_cfg.instruction:
        raise ValueError('prompts/verifier_repair.md must reference {problem_description}, {hints?}, and {solver_summary?}')
    if '/tmp/' in repair_cfg.instruction:
        raise ValueError('prompts/verifier_repair.md must NOT mention /tmp/')


def validate_submission_v4(zip_path: str | Path) -> dict[str, Any]:
    """Strictly validate a v4 Kaggle SequentialAgent submission archive."""
    return validate_sequential_submission(
        zip_path,
        version_label='v4',
        required_files=REQUIRED_V4_FILES,
        required_eval_keys=DEFAULT_V4_EVAL_CONFIG,
        expected_sub_agents=['sub_agents/solver.yaml', 'sub_agents/verifier_repair.yaml'],
        allowed_extensions=ALLOWED_EXTENSIONS,
        check_invariants=_check_v4_invariants,
    )


def build_submission_v4(
    destination: str | Path,
    *,
    adapter_dir: str | Path | None = None,
    model: str = DEFAULT_MODEL,
    max_time_minutes: int = DEFAULT_V4_EVAL_CONFIG['max_time_minutes'],
    max_tool_calls: int = DEFAULT_V4_EVAL_CONFIG['max_tool_calls'],
    max_turns: int = DEFAULT_V4_EVAL_CONFIG['max_turns'],
    timeout_seconds: int = DEFAULT_V4_EVAL_CONFIG['timeout_seconds'],
    max_output_tokens: int = DEFAULT_V4_SAMPLING['max_output_tokens'],
    thinking_budget: int = DEFAULT_V4_SAMPLING['thinking_budget'],
    temperature: float = DEFAULT_V4_SAMPLING['temperature'],
    repair_temperature: float = DEFAULT_V4_SAMPLING['repair_temperature'],
    top_p: float = DEFAULT_V4_SAMPLING['top_p'],
    seed: int | None = SEED,
    slug: str | None = None,
    title: str | None = None,
    public: bool = False,
    dataset_source: str | None = None,
) -> dict[str, Any]:
    """Build ``submission.zip`` (v4), validate it, and emit Kaggle notebook + manifest."""
    validate_builder_args(
        model=model,
        max_time_minutes=max_time_minutes,
        max_tool_calls=max_tool_calls,
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        max_output_tokens=max_output_tokens,
        thinking_budget=thinking_budget,
    )

    adapter_name = ADAPTER_NAME if adapter_dir is not None else None
    files = build_common_config_files(
        timeout_seconds=timeout_seconds,
        max_tool_calls=max_tool_calls,
        max_time_minutes=max_time_minutes,
        max_turns=max_turns,
        temperature=temperature,
        repair_temperature=repair_temperature,
        top_p=top_p,
        max_output_tokens=max_output_tokens,
        thinking_budget=thinking_budget,
        seed=seed,
    ) | {
        'agent.yaml': _render_root_agent_yaml().encode('utf-8'),
        'prompts/solver.md': SOLVER_PROMPT_V4.encode('utf-8'),
        'prompts/verifier_repair.md': VERIFIER_REPAIR_PROMPT_V4.encode('utf-8'),
        'sub_agents/solver.yaml': _render_solver_v4_yaml(model=model, adapter_name=adapter_name).encode('utf-8'),
        'sub_agents/verifier_repair.yaml': _render_verifier_repair_v4_yaml(
            model=model, adapter_name=adapter_name,
        ).encode('utf-8'),
    }

    return package_submission_artifacts(
        destination,
        files=files,
        validator=validate_submission_v4,
        version='v4',
        architecture='SequentialAgent(solver -> verifier_repair[include_contents=none])',
        cell_id='create-submission-v4',
        default_slug=DEFAULT_SLUG,
        default_adapter_slug=DEFAULT_ADAPTER_SLUG,
        adapter_dir=adapter_dir,
        slug=slug,
        title=title,
        public=public,
        dataset_source=dataset_source,
        benchmark_dir=BENCHMARK,
    )


def _build_parser() -> argparse.ArgumentParser:
    return build_submission_cli_parser(
        description=__doc__,
        version_label='v4',
        default_eval_config=DEFAULT_V4_EVAL_CONFIG,
        default_sampling=DEFAULT_V4_SAMPLING,
    )


def main(argv: list[str] | None = None) -> int:
    return run_submission_cli(
        _build_parser(),
        build_fn=build_submission_v4,
        validate_fn=validate_submission_v4,
        argv=argv,
    )


if __name__ == '__main__':
    raise SystemExit(main())
