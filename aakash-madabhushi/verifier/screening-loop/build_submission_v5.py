"""Build and validate Kaggle-native v5 submission archives (Mandatory Independent-Auditor Architecture).

Key architectural breakthrough over v3/v4:
  - Stage 1 (``sub_agents/solver.yaml``) has NO ``submit_patch`` tool. It cannot prematurely
    terminate without passing through an independent verification pass. It focuses cleanly on
    fast search, reading target source + matching tests, applying the minimal fix, running a
    quick sanity check, and handing off by tool call 16-20.
  - Stage 2 (``sub_agents/auditor_repair.yaml``, ``include_contents: none``) ALWAYS runs with a
    brand-new ~1.5K context window. It inspects ``git status`` / ``git diff``, cleans stray
    scripts, runs ``py_compile`` + existing-module ``pytest`` with exact Kaggle flags
    (``-p no:anyio -o timeout=0``), probes adversarial edge cases from ``{problem_description}``,
    repairs any syntax/import/regression/edge-case failures, and calls ``submit_patch``.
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
        _render_sequential_root_yaml,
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
        _render_sequential_root_yaml,
        build_common_config_files,
        build_submission_cli_parser,
        package_submission_artifacts,
        run_submission_cli,
        validate_builder_args,
        validate_sequential_submission,
    )


DEFAULT_SLUG = 'gemma-verifier-v5-submission'
DEFAULT_ADAPTER_SLUG = 'gemma-verifier-v5-lora-submission'

DEFAULT_V5_EVAL_CONFIG = {
    'timeout_seconds': 120,
    'max_tool_calls': 44,
    'max_time_minutes': 7,
    'max_turns': 80,
}

DEFAULT_V5_SAMPLING = {
    'temperature': 0.2,
    'repair_temperature': 0.25,
    'top_p': 0.95,
    'max_output_tokens': 4096,
    'thinking_budget': 1280,
    'include_thoughts': True,
    'seed': SEED,
}

REQUIRED_V5_FILES = (
    'agent.yaml',
    'configs/sampling.yaml',
    'configs/sampling_repair.yaml',
    'eval_config.yaml',
    'prompts/solver.md',
    'prompts/auditor_repair.md',
    'sub_agents/solver.yaml',
    'sub_agents/auditor_repair.yaml',
)


# ---------------------------------------------------------------------------
# v5 Prompts (Stage 1 Solver without submit_patch -> Stage 2 Independent Auditor/Repair)
# ---------------------------------------------------------------------------

SOLVER_PROMPT_V5 = """You are Stage 1 (Solver) of a two-stage autonomous software engineering pipeline operating on `/workspace`.
Your job is to locate the root cause quickly, apply a clean minimal fix to package source files, run a quick sanity check, and hand off promptly to Stage 2 (an independent fresh-context Auditor & Repair engineer who owns `submit_patch`).

## Important Role Boundary
- You do **NOT** have `submit_patch`. Once you have edited the source code and run one sanity check—OR by **tool call 18** at the latest—STOP calling tools and return a concise structured handoff so Stage 2 has plenty of time and tool calls left to run full module tests, fix edge cases, and submit.

## Workflow

### 1. Fast Targeted Search (Calls 1–4)
- Extract exact symbols, classes, functions, error strings, or file paths from the problem statement.
- Use `run_command` with `grep -rn "<symbol>" <pkg_dir>/ tests/` (or `search_similar_code` / `get_code_neighbors`) to jump straight to exact line numbers. Never repeat identical `grep` commands.
- Read ONLY the relevant 40–120 line window around the target code AND inspect the matching existing test file in `tests/` (`find tests -name '*<mod>*'`) so you respect existing conventions and edge cases.

### 2. Clean Minimal Source Edit (By Call 6–8)
- Apply your edit to package source code by tool call 6–8 at the latest.
- **NEVER use `write_file` to create reproduction or debug scripts** (`repro*.py`, `debug*.py`, etc.). Always use inline `run_command("python3 -c '...'")` for reproduction checks.
- **When calling `edit_file`, ALWAYS provide all 3 required arguments (`filepath`, `old_string`, `new_string`)** using real multi-line text (NEVER literal `\\n` escapes).
- If `edit_file` fails twice on the same file, stop retrying it—re-read the exact lines with `read_file` or apply the small edit cleanly via `run_command("python3 -c ...")` and inspect `git diff <file>`.
- For documentation-code tasks (e.g., FastAPI `docs_src/`), edit executable code under `docs_src/`.
- **NEVER modify, create, or delete files under `tests/`** (`tests/`, `test_*.py`, `*_test.py`).

### 3. Quick Compile + Sanity Check, Then Immediate Handoff (Calls 9–18)
- Run ONE quick check: `python3 -m py_compile <modified_files> && python3 -c '<repro assertion>'` (or the single most relevant existing test with `PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 python3 -s -m pytest -p no:anyio -o timeout=0 -x --tb=short -q <test_file>`).
- Check `get_status()` if you have made > 14 tool calls. **Do NOT exceed 20 tool calls in Stage 1.**
- Return a concise 6-line handoff report listing:
  1. Modified file(s) and brief summary of the fix (or where you got stuck if no edit yet).
  2. Exact matching existing test file path(s) in `tests/`.
  3. Exact edge cases from the problem statement that Stage 2 must verify.
  4. Output of your sanity check (pass or exact error).
- **Re-invocation Guard:** If you are re-invoked with a continuation nudge when edits already exist in `git diff`, immediately return a 1-line handoff with zero tool calls so Stage 2 runs.
"""

AUDITOR_REPAIR_PROMPT_V5 = """You are Stage 2 (Independent Auditor & Repair Engineer) operating on `/workspace` with a brand-new, clean context window.
Stage 1 has drafted changes (or handed off findings). You own `submit_patch`, and your mission is to catch EVERY syntax error, regression, or missed edge case before submitting.

## Problem Statement
{problem_description}

## Hints
{hints?}

## Stage 1 Handoff
{solver_summary?}

## Mandatory Audit & Repair Protocol

### Step 1: Inspect Workspace Diff & Remaining Budget (1 Call)
- Run `git status --short && git diff` via `run_command` and call `get_status()`.
- Delete any stray untracked scratch files (`rm -f repro*.py reproduce*.py debug*.py verify*.py my_model.py`).
- Revert any accidental changes under `tests/` (`git checkout -- tests/` and delete any untracked `test_*.py` / `*_test.py` files). Never edit tests.

### Step 2: Syntax Check + Existing-Module Pytest (Exact Harness Flags)
- If package-source files are modified, immediately run:
  `python3 -m py_compile <modified_files> && PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 python3 -s -m pytest -p no:anyio -o timeout=0 -x --tb=short -q <matching_test_file>`
  (If Stage 1 did not identify the matching test file, locate it quickly via `find tests -name '*<module>*'` or `grep -rln "<symbol>" tests/ | head -n 5`.)
- Inspect `git diff` carefully for subtle bugs: literal `\\n` escapes, missing imports, incomplete renames across sibling files, wrong exception/warning subclasses, or broken backwards compatibility.

### Step 3: Independent Adversarial Edge-Case Check
- Re-read the Problem Statement carefully and run ONE inline `python3 -c '...'` verification script testing BOTH the main requirement AND boundary edge cases (such as empty strings `""`, `None`, whitespace, non-ASCII/Unicode characters, exact exception/warning types, and existing callers).

### Step 4: Targeted Repair (If Empty Diff OR Any Check Fails)
- If `git diff` is empty OR `py_compile` fails OR existing-module `pytest` fails OR the adversarial check fails:
  1. Read ONLY the failing source lines and failing test lines using `read_file` or `grep -rn`.
  2. Fix the root cause cleanly in package source files. Always pass all 3 args (`filepath`, `old_string`, `new_string`) with real newlines to `edit_file`; if `edit_file` fails twice, apply the edit cleanly with `run_command("python3 -c ...")` and verify `git diff`.
  3. Re-run `python3 -m py_compile <modified_files>`, the matching module `pytest` command (`-p no:anyio -o timeout=0 -x --tb=short -q`), and your inline edge-case check.
  4. Repeat repair if needed while monitoring `get_status()` so you always submit before time or tool calls run out.

### Step 5: Hygiene Check & Submit
- Verify `git status --short` shows ONLY clean package-source modifications (zero stray scripts, zero `tests/` edits).
- Call `submit_patch` and immediately return a concise 2-line completion summary.

## Strict Rules
- NEVER use `write_file` to create scratch/repro scripts; always use inline `python3 -c '...'`.
- NEVER run bare `pytest` or full-repo sweeps.
- NEVER modify `tests/`, `test_*.py`, or `*_test.py`.
- NEVER run `pip install` or search outside `/workspace`.
"""


# ---------------------------------------------------------------------------
# YAML Rendering
# ---------------------------------------------------------------------------

def _render_root_v5_yaml() -> str:
    return _render_sequential_root_yaml(
        name='swe_mandatory_auditor_pipeline',
        description='Two-stage solver (no submit) followed by mandatory fresh-context independent auditor and repair agent.',
        sub_agents=['sub_agents/solver.yaml', 'sub_agents/auditor_repair.yaml'],
    )


def _render_solver_v5_yaml(*, model: str, adapter_name: str | None) -> str:
    return _render_llm_agent_yaml(
        name='swe_solver_agent',
        description='Stage 1 fast-search and source-edit agent that hands off to Stage 2 auditor.',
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
            'get_code_neighbors',
            'search_similar_code',
            'get_code_subgraph',
        ],
        generate_content_config_path='../configs/sampling.yaml',
    )


def _render_auditor_repair_v5_yaml(*, model: str, adapter_name: str | None) -> str:
    return _render_llm_agent_yaml(
        name='swe_auditor_repair_agent',
        description='Stage 2 fresh-context independent auditor, test verifier, repairer, and patch submitter.',
        model=model,
        adapter_name=adapter_name,
        include_contents='none',
        instruction_path='../prompts/auditor_repair.md',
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
# Strict Submission Validator & Builder (v5)
# ---------------------------------------------------------------------------

def _check_v5_invariants(
    _archive: ZipFile,
    _file_names: set[str],
    visited_agents: dict[str, Any],
) -> None:
    # v5 invariants: Stage 1 MUST NOT have submit_patch; Stage 2 MUST have submit_patch + include_contents: none
    solver_cfg = visited_agents.get('sub_agents/solver.yaml')
    auditor_cfg = visited_agents.get('sub_agents/auditor_repair.yaml')
    if not isinstance(solver_cfg, _SandboxedLlmAgentConfig) or solver_cfg.output_key != 'solver_summary':
        raise ValueError('sub_agents/solver.yaml must be LlmAgent with output_key: solver_summary')
    if 'submit_patch' in (solver_cfg.tools or []):
        raise ValueError('v5 Stage 1 solver.yaml must NOT include submit_patch (mandatory Stage 2 audit)')
    if '/tmp/' in solver_cfg.instruction:
        raise ValueError('prompts/solver.md must NOT mention /tmp/')

    if not isinstance(auditor_cfg, _SandboxedLlmAgentConfig) or auditor_cfg.include_contents != 'none':
        raise ValueError('sub_agents/auditor_repair.yaml must be LlmAgent with include_contents: none')
    if 'submit_patch' not in (auditor_cfg.tools or []):
        raise ValueError('v5 Stage 2 auditor_repair.yaml must include submit_patch')
    if '{problem_description}' not in auditor_cfg.instruction or '{solver_summary?}' not in auditor_cfg.instruction or '{hints?}' not in auditor_cfg.instruction:
        raise ValueError('prompts/auditor_repair.md must reference {problem_description}, {hints?}, and {solver_summary?}')
    if '/tmp/' in auditor_cfg.instruction:
        raise ValueError('prompts/auditor_repair.md must NOT mention /tmp/')


def validate_submission_v5(zip_path: str | Path) -> dict[str, Any]:
    """Strictly validate a v5 Mandatory Independent-Auditor submission archive."""
    return validate_sequential_submission(
        zip_path,
        version_label='v5',
        required_files=REQUIRED_V5_FILES,
        required_eval_keys=DEFAULT_V5_EVAL_CONFIG,
        expected_sub_agents=['sub_agents/solver.yaml', 'sub_agents/auditor_repair.yaml'],
        allowed_extensions=ALLOWED_EXTENSIONS,
        check_invariants=_check_v5_invariants,
    )


def build_submission_v5(
    destination: str | Path,
    *,
    adapter_dir: str | Path | None = None,
    model: str = DEFAULT_MODEL,
    max_time_minutes: int = DEFAULT_V5_EVAL_CONFIG['max_time_minutes'],
    max_tool_calls: int = DEFAULT_V5_EVAL_CONFIG['max_tool_calls'],
    max_turns: int = DEFAULT_V5_EVAL_CONFIG['max_turns'],
    timeout_seconds: int = DEFAULT_V5_EVAL_CONFIG['timeout_seconds'],
    max_output_tokens: int = DEFAULT_V5_SAMPLING['max_output_tokens'],
    thinking_budget: int = DEFAULT_V5_SAMPLING['thinking_budget'],
    temperature: float = DEFAULT_V5_SAMPLING['temperature'],
    repair_temperature: float = DEFAULT_V5_SAMPLING['repair_temperature'],
    top_p: float = DEFAULT_V5_SAMPLING['top_p'],
    seed: int | None = SEED,
    slug: str | None = None,
    title: str | None = None,
    public: bool = False,
    dataset_source: str | None = None,
) -> dict[str, Any]:
    """Build ``submission.zip`` (v5), validate it, and emit Kaggle notebook + manifest."""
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
        'agent.yaml': _render_root_v5_yaml().encode('utf-8'),
        'prompts/solver.md': SOLVER_PROMPT_V5.encode('utf-8'),
        'prompts/auditor_repair.md': AUDITOR_REPAIR_PROMPT_V5.encode('utf-8'),
        'sub_agents/solver.yaml': _render_solver_v5_yaml(model=model, adapter_name=adapter_name).encode('utf-8'),
        'sub_agents/auditor_repair.yaml': _render_auditor_repair_v5_yaml(
            model=model, adapter_name=adapter_name,
        ).encode('utf-8'),
    }

    return package_submission_artifacts(
        destination,
        files=files,
        validator=validate_submission_v5,
        version='v5',
        architecture='SequentialAgent(solver[no-submit] -> auditor_repair[include_contents=none, submit])',
        cell_id='create-submission-v5',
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
        version_label='v5',
        default_eval_config=DEFAULT_V5_EVAL_CONFIG,
        default_sampling=DEFAULT_V5_SAMPLING,
    )


def main(argv: list[str] | None = None) -> int:
    return run_submission_cli(
        _build_parser(),
        build_fn=build_submission_v5,
        validate_fn=validate_submission_v5,
        argv=argv,
    )


if __name__ == '__main__':
    raise SystemExit(main())
