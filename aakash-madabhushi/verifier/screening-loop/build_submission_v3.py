"""Build and validate Kaggle-native v3 submission archives (SequentialAgent Verify-and-Repair).

Implements the 2-stage declarative ADK architecture:
  1. ``sub_agents/solver.yaml`` (LlmAgent, ``output_key: solver_summary``)
     - Locates symbols, applies first source edit quickly, verifies with targeted checks,
       and calls ``submit_patch`` ONLY when the targeted check passes (terminating immediately
       in ``swegemma`` with zero overhead). Otherwise outputs a concise handoff summary.
  2. ``sub_agents/verifier_repair.yaml`` (LlmAgent, ``include_contents: none``)
     - Starts with a fresh, clean context window (zero 32K overflow), reads
       ``{problem_description}`` and ``{solver_summary?}``, cleans scratch files / reverts
       accidental ``tests/`` edits, compiles and verifies the diff, repairs if needed, and
       calls ``submit_patch``.

Optionally bundles a trained LoRA adapter under ``adapters/rest_em_lora/`` and attaches
``adapter: rest_em_lora`` to ``solver.yaml`` and ``verifier_repair.yaml`` (never to the
read-only ``code_analyzer.yaml``).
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
        INCLUDABLE_EXTENSIONS,
        INCLUDABLE_TEXT_EXTENSIONS,
        INCLUDABLE_YAML_EXTENSIONS,
        MAX_INCLUDE_DEPTH,
        MAX_OUTPUT_TOKENS_LIMIT,
        MAX_SUBMISSION_BYTES,
        SEED,
        SERVING_MODEL_ID,
        _SandboxedAgentConfig,
        _SandboxedLlmAgentConfig,
        _SandboxedSequentialAgentConfig,
        _ensure_no_traversal,
        _load_yaml_from_archive,
        _render_eval_config_yaml,
        _render_llm_agent_yaml,
        _render_root_agent_yaml,
        _render_sampling_yaml,
        _resolve_zip_relative_path,
        _serving_adapter_config,
        _validate_positive_int,
        _validate_safetensors_bytes,
        _validate_sampling_dict,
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
        INCLUDABLE_EXTENSIONS,
        INCLUDABLE_TEXT_EXTENSIONS,
        INCLUDABLE_YAML_EXTENSIONS,
        MAX_INCLUDE_DEPTH,
        MAX_OUTPUT_TOKENS_LIMIT,
        MAX_SUBMISSION_BYTES,
        SEED,
        SERVING_MODEL_ID,
        _SandboxedAgentConfig,
        _SandboxedLlmAgentConfig,
        _SandboxedSequentialAgentConfig,
        _ensure_no_traversal,
        _load_yaml_from_archive,
        _render_eval_config_yaml,
        _render_llm_agent_yaml,
        _render_root_agent_yaml,
        _render_sampling_yaml,
        _resolve_zip_relative_path,
        _serving_adapter_config,
        _validate_positive_int,
        _validate_safetensors_bytes,
        _validate_sampling_dict,
        build_common_config_files,
        build_submission_cli_parser,
        package_submission_artifacts,
        run_submission_cli,
        validate_builder_args,
        validate_sequential_submission,
    )


DEFAULT_SLUG = 'gemma-verifier-v3-submission'
DEFAULT_ADAPTER_SLUG = 'gemma-verifier-v3-lora-submission'

DEFAULT_EVAL_CONFIG = {
    'timeout_seconds': 120,
    'max_tool_calls': 36,
    'max_time_minutes': 6,
    'max_turns': 80,
}

DEFAULT_SAMPLING = {
    'temperature': 0.2,
    'repair_temperature': 0.35,
    'top_p': 0.95,
    'max_output_tokens': 6144,
    'thinking_budget': 1536,
    'include_thoughts': True,
    'seed': SEED,
}

REQUIRED_V3_FILES = (
    'agent.yaml',
    'configs/sampling.yaml',
    'configs/sampling_repair.yaml',
    'eval_config.yaml',
    'prompts/analyzer.md',
    'prompts/solver.md',
    'prompts/verifier_repair.md',
    'sub_agents/code_analyzer.yaml',
    'sub_agents/solver.yaml',
    'sub_agents/verifier_repair.yaml',
)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SOLVER_PROMPT = """You are an expert autonomous software engineer resolving an issue in `/workspace` accurately and decisively.

## Workflow

### 1. Locate Target Symbol / File Immediately
- Extract filenames, classes, functions, CLI subcommands, or error messages from the problem statement.
- Use `search_similar_code`, `get_code_neighbors`, or `read_file(filepath, start_line, end_line)` with focused line ranges.
- **Never dump huge multi-thousand-line files** into context—read only the relevant line window around the target symbol.

### 2. First-Edit Discipline
- **Apply your first edit to a package source file by tool call 6–8 at the latest** using `edit_file` or `write_file`.
- Do not wander across unrelated files once you have a concrete root-cause hypothesis.
- Keep edits minimal and adhere strictly to requested error strings, exception types, HTTP status codes, and signatures.
- For documentation-code tasks (e.g., FastAPI), edit executable code under `docs_src/`.
- **NEVER modify, create, or delete test files** (`tests/`, `test_*.py`, `*_test.py`). Modifying tests causes automatic evaluation failure.

### 3. Scratch-File Hygiene
- Run one-off reproduction checks via `python3 -c '...'` or place temporary scripts under `/tmp/`.
- **NEVER leave untracked `repro*.py`, `reproduce*.py`, or `debug*.py` files inside `/workspace`.** If you create any temporary file in `/workspace`, delete it (`rm -f`) before finishing.

### 4. Targeted Test Verification ONLY
- Run ONLY the specific test file/method exercising your change (e.g., `pytest tests/test_<mod>.py -k <name> -x --tb=short` or a targeted `python3 -c '...'` assertion).
- **NEVER run bare `pytest`, `pytest .`, or full-repo test sweeps**—they waste time and cause session timeouts.
- Ignore pre-existing unrelated test failures or missing fixtures; never modify `tests/`.
- Never search outside `/workspace` or run `pip install` (the environment is offline and dependencies are pre-installed).

### 5. Verifier-Gated Submit vs. Clean Handoff
- **ONLY call `submit_patch` when ALL FOUR conditions hold:**
  1. Package source code is edited (`files_changed > 0`, `patch_size > 0`).
  2. Zero test files (`tests/`, `test_*.py`, `*_test.py`) are modified or created.
  3. Zero untracked scratch files (`repro*.py`, `reproduce*.py`, `debug*.py`) remain in `/workspace`.
  4. Your targeted verification check passes with exit code 0.
- After `submit_patch` succeeds, return a brief text summary immediately so the session terminates with zero extra overhead.
- **If your targeted check STILL fails or you could not isolate a passing fix:** DO NOT call `submit_patch`. Instead, return a concise handoff summary listing:
  - Target files and line ranges inspected.
  - Edits currently on disk (or why none were applied).
  - Exact failing test/repro command and error message.
  A fresh-context Verifier/Repair agent will immediately take over from your handoff.
"""

VERIFIER_REPAIR_PROMPT = """You are a fresh-context Verifier and Repair software engineer operating on `/workspace`. You have a clean context window and full access to the repository state left by the previous solver stage.

## Problem Statement
{problem_description}

## Hints
{hints?}

## Prior Solver Handoff
{solver_summary?}

## Workflow

### Step 1: Inspect Current Workspace State
- Run `git status --short && git diff --stat` via `run_command` and call `get_status()`.

### Step 2: Enforce Clean Workspace Hygiene
- Delete any untracked scratch files inside `/workspace` (`rm -f repro*.py reproduce*.py debug*.py` or other stray temporary scripts).
- Revert any accidental modifications or additions under `tests/` (`git checkout -- tests/` and remove any untracked `test_*.py` / `*_test.py` files). Never modify test files.

### Step 3: Verify Existing Package-Source Diff
- If `git diff` already contains a clean package-source edit:
  1. Run `python3 -m py_compile` on every modified `.py` file.
  2. Run ONE targeted test (`pytest tests/test_<mod>.py -k <name> -x --tb=short`) or one inline `python3 -c '...'` reproduction check (NEVER bare `pytest`).
  3. If both succeed (exit code 0) and `git status --short` shows only clean package-source changes, call `submit_patch` immediately and return a short completion summary.

### Step 4: Targeted Repair and Submit
- If `git diff` is empty OR the compile/targeted check fails:
  1. Inspect only the failing lines around the target symbol using `read_file` with focused line ranges or `search_similar_code`.
  2. Apply the minimal correct fix to package source files using `edit_file` (or `write_file`). Never edit `tests/`.
  3. Run `python3 -m py_compile` on modified `.py` files and run ONE targeted test or inline `python3 -c '...'` check.
  4. Confirm `git status --short` has zero scratch files and zero `tests/` edits.
  5. Call `submit_patch` and return a concise completion summary before exiting.

## Strict Rules
- Never run bare `pytest` or full-repo sweeps.
- Never modify `tests/`, `test_*.py`, or `*_test.py`.
- Never search outside `/workspace` or attempt `pip install`.
- Always leave `/workspace` free of untracked scratch files and call `submit_patch` once a clean, verified source fix is on disk.
"""

ANALYZER_PROMPT = """You are a specialized read-only code analysis sub-agent. Your role is to inspect repository source files, trace symbol relationships, and identify the exact root cause of the reported issue.

## Instructions
1. Use `search_similar_code`, `get_code_neighbors`, `get_code_subgraph`, and `read_file` (with focused line ranges) to locate the exact functions, classes, and line ranges involved in the bug.
2. Provide a concise, structured report containing:
   - Exact file paths and line numbers to modify.
   - Root cause explanation.
   - Recommended minimal source code change.
"""


# ---------------------------------------------------------------------------
# YAML Rendering
# ---------------------------------------------------------------------------

def _render_solver_yaml(*, model: str, adapter_name: str | None) -> str:
    return _render_llm_agent_yaml(
        name='swe_solver_agent',
        description='Primary locate, edit, and targeted-verify software engineering agent.',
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
            ('code_analyzer.yaml', True),
        ],
        generate_content_config_path='../configs/sampling.yaml',
    )


def _render_verifier_repair_yaml(*, model: str, adapter_name: str | None) -> str:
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


def _render_code_analyzer_yaml(*, model: str) -> str:
    return _render_llm_agent_yaml(
        name='code_analyzer_agent',
        description='Read-only code analyzer that inspects source files and symbol graphs to locate root causes.',
        model=model,
        adapter_name=None,
        disallow_transfer=False,
        instruction_path='../prompts/analyzer.md',
        tools=[
            'read_file',
            'search_similar_code',
            'get_code_neighbors',
            'get_code_subgraph',
        ],
        generate_content_config_path='../configs/sampling.yaml',
    )


# ---------------------------------------------------------------------------
# Strict Submission Validator & Builder (v3)
# ---------------------------------------------------------------------------

def _check_v3_invariants(
    _archive: ZipFile,
    _file_names: set[str],
    visited_agents: dict[str, Any],
) -> None:
    solver_cfg = visited_agents.get('sub_agents/solver.yaml')
    repair_cfg = visited_agents.get('sub_agents/verifier_repair.yaml')
    analyzer_cfg = visited_agents.get('sub_agents/code_analyzer.yaml')

    if not isinstance(solver_cfg, _SandboxedLlmAgentConfig):
        raise ValueError('sub_agents/solver.yaml must be an LlmAgent')
    if solver_cfg.output_key != 'solver_summary':
        raise ValueError(
            f'sub_agents/solver.yaml must set output_key: solver_summary, got {solver_cfg.output_key!r}'
        )

    if not isinstance(repair_cfg, _SandboxedLlmAgentConfig):
        raise ValueError('sub_agents/verifier_repair.yaml must be an LlmAgent')
    if repair_cfg.include_contents != 'none':
        raise ValueError(
            f'sub_agents/verifier_repair.yaml must set include_contents: none, got {repair_cfg.include_contents!r}'
        )
    if '{problem_description}' not in repair_cfg.instruction:
        raise ValueError('prompts/verifier_repair.md must reference {problem_description}')
    if '{solver_summary?}' not in repair_cfg.instruction:
        raise ValueError('prompts/verifier_repair.md must reference optional {solver_summary?}')

    if not isinstance(analyzer_cfg, _SandboxedLlmAgentConfig):
        raise ValueError('sub_agents/code_analyzer.yaml must be reachable from solver as an agent_tool')
    if analyzer_cfg.adapter is not None:
        raise ValueError(
            f'sub_agents/code_analyzer.yaml must not declare an adapter, got {analyzer_cfg.adapter!r}'
        )


def validate_submission_v3(zip_path: str | Path) -> dict[str, Any]:
    """Strictly validate a v3 Kaggle SequentialAgent submission archive."""
    return validate_sequential_submission(
        zip_path,
        version_label='v3',
        required_files=REQUIRED_V3_FILES,
        required_eval_keys=DEFAULT_EVAL_CONFIG,
        expected_sub_agents=['sub_agents/solver.yaml', 'sub_agents/verifier_repair.yaml'],
        allowed_extensions=ALLOWED_EXTENSIONS,
        check_invariants=_check_v3_invariants,
    )


def build_submission_v3(
    destination: str | Path,
    *,
    adapter_dir: str | Path | None = None,
    model: str = DEFAULT_MODEL,
    max_time_minutes: int = DEFAULT_EVAL_CONFIG['max_time_minutes'],
    max_tool_calls: int = DEFAULT_EVAL_CONFIG['max_tool_calls'],
    max_turns: int = DEFAULT_EVAL_CONFIG['max_turns'],
    timeout_seconds: int = DEFAULT_EVAL_CONFIG['timeout_seconds'],
    max_output_tokens: int = DEFAULT_SAMPLING['max_output_tokens'],
    thinking_budget: int = DEFAULT_SAMPLING['thinking_budget'],
    temperature: float = DEFAULT_SAMPLING['temperature'],
    repair_temperature: float = DEFAULT_SAMPLING['repair_temperature'],
    top_p: float = DEFAULT_SAMPLING['top_p'],
    seed: int | None = SEED,
    slug: str | None = None,
    title: str | None = None,
    public: bool = False,
    dataset_source: str | None = None,
) -> dict[str, Any]:
    """Build ``submission.zip`` (v3), validate it, and emit Kaggle notebook + manifest."""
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
        'prompts/analyzer.md': ANALYZER_PROMPT.encode('utf-8'),
        'prompts/solver.md': SOLVER_PROMPT.encode('utf-8'),
        'prompts/verifier_repair.md': VERIFIER_REPAIR_PROMPT.encode('utf-8'),
        'sub_agents/code_analyzer.yaml': _render_code_analyzer_yaml(model=model).encode('utf-8'),
        'sub_agents/solver.yaml': _render_solver_yaml(model=model, adapter_name=adapter_name).encode('utf-8'),
        'sub_agents/verifier_repair.yaml': _render_verifier_repair_yaml(
            model=model, adapter_name=adapter_name,
        ).encode('utf-8'),
    }

    return package_submission_artifacts(
        destination,
        files=files,
        validator=validate_submission_v3,
        version='v3',
        architecture='SequentialAgent(solver -> verifier_repair[include_contents=none])',
        cell_id='create-submission-v3',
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
        version_label='v3',
        default_eval_config=DEFAULT_EVAL_CONFIG,
        default_sampling=DEFAULT_SAMPLING,
    )


def main(argv: list[str] | None = None) -> int:
    return run_submission_cli(
        _build_parser(),
        build_fn=build_submission_v3,
        validate_fn=validate_submission_v3,
        argv=argv,
    )


if __name__ == '__main__':
    raise SystemExit(main())
