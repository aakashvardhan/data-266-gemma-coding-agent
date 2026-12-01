"""Shared archive validation, LoRA adapter packaging, and Kaggle notebook helpers.

Consolidates the common submission-building and strict validation primitives
shared across ``build_submission_v3.py``, ``build_submission_v4.py``,
``build_submission_v5.py``, and future submission builders.
"""

from __future__ import annotations

import argparse
import ast
from base64 import b64encode
from collections.abc import Callable
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import posixpath
from typing import Annotated, Any, Literal
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    RootModel,
    Tag,
    ValidationInfo,
    field_validator,
)
import yaml

try:
    from build_control import BENCHMARK, SEED
except ImportError:  # pragma: no cover - fallback when executed standalone
    BENCHMARK = Path(__file__).resolve().parents[1] / 'benchmark-24'
    SEED = 20261125


ADAPTER_NAME = 'rest_em_lora'
DEFAULT_MODEL = 'gemma-4-31b-it-qat-w4a16-ct'
SERVING_MODEL_ID = 'google/gemma-4-31b-it-qat-w4a16-ct'

ALLOWED_MODELS = frozenset({
    'gemma-4-31b-it-qat-w4a16-ct',
    'gemma-4-12b-it-qat-w4a16-ct',
    'gemma-4-e4b-it-qat-w4a16-ct',
    'gemma-4-e2b-it-qat-w4a16-ct',
})

ALLOWED_EXTENSIONS = frozenset({'.yaml', '.yml', '.md', '.json', '.safetensors', '.txt'})
INCLUDABLE_TEXT_EXTENSIONS = frozenset({'.md', '.txt'})
INCLUDABLE_YAML_EXTENSIONS = frozenset({'.yaml', '.yml'})
INCLUDABLE_EXTENSIONS = INCLUDABLE_TEXT_EXTENSIONS | INCLUDABLE_YAML_EXTENSIONS

ALLOWED_TOOLS = frozenset({
    'run_command',
    'read_file',
    'edit_file',
    'write_file',
    'get_status',
    'submit_patch',
    'get_code_neighbors',
    'search_similar_code',
    'get_code_subgraph',
})

MAX_SUBMISSION_BYTES = 500 * 1024 * 1024
INLINE_NOTEBOOK_MAX_BYTES = 2 * 1024 * 1024
MAX_OUTPUT_TOKENS_LIMIT = 16384
MAX_INCLUDE_DEPTH = 10


# ---------------------------------------------------------------------------
# Path & numeric guards + Pydantic schema mirror of adk_submission/schema.py
# ---------------------------------------------------------------------------

def _ensure_no_traversal(path: str) -> str:
    raw = str(path).strip()
    if not raw:
        raise ValueError('Path cannot be empty')
    if raw.startswith(('/', '\\')) or (len(raw) >= 2 and raw[0].isalpha() and raw[1] == ':'):
        raise ValueError(f'Path traversal attempted: {raw}')
    parts = raw.replace('\\', '/').split('/')
    if '..' in parts:
        raise ValueError(f'Path traversal attempted: {raw}')
    return path


def _validate_adapter_name(adapter_name: str) -> str:
    cleaned = _ensure_no_traversal(adapter_name)
    if cleaned != adapter_name or '/' in cleaned or '\\' in cleaned or cleaned in ('.', '..'):
        raise ValueError(f'Unsafe adapter name: {adapter_name!r}')
    return cleaned


def _reject_bool_nan_inf(v: Any, field_name: str) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        raise ValueError(f'{field_name} cannot be a boolean')
    if isinstance(v, (int, float)) and (math.isnan(v) or math.isinf(v)):
        raise ValueError(f'{field_name} must be a finite number, got {v!r}')
    return v


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f'{name} must be a positive integer, got {value!r}')
    return value


class _SubAgentRef(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    config_path: str

    @field_validator('config_path')
    @classmethod
    def _validate_path(cls, v: str) -> str:
        return _ensure_no_traversal(v)


class _AgentToolRef(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    config_path: str
    skip_summarization: bool = False

    @field_validator('config_path')
    @classmethod
    def _validate_path(cls, v: str) -> str:
        return _ensure_no_traversal(v)


class _AgentToolEntry(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    agent_tool: _AgentToolRef


class _ThinkingConfig(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    thinking_budget: int | None = Field(default=None, ge=0)
    include_thoughts: bool | None = None
    thinking_level: str | None = None

    @field_validator('thinking_budget', mode='before')
    @classmethod
    def _validate_thinking_budget(cls, v: Any) -> Any:
        return _reject_bool_nan_inf(v, 'thinking_budget')


class _GenerateContentConfig(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    temperature: float | None = Field(default=None, ge=0.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1)
    max_output_tokens: int | None = Field(default=None, ge=1)
    stop_sequences: list[str] | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    response_mime_type: str | None = None
    seed: int | None = None
    thinking_config: _ThinkingConfig | None = None

    @field_validator(
        'temperature', 'top_p', 'top_k', 'max_output_tokens',
        'presence_penalty', 'frequency_penalty', 'seed',
        mode='before',
    )
    @classmethod
    def _validate_numeric(cls, v: Any, info: ValidationInfo) -> Any:
        return _reject_bool_nan_inf(v, info.field_name or 'numeric_field')


class _BaseAgentFields(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    name: str
    description: str = ''
    before_agent_callbacks: list[str] | None = None
    after_agent_callbacks: list[str] | None = None


class _SandboxedLlmAgentConfig(_BaseAgentFields):
    agent_class: Literal['LlmAgent'] = 'LlmAgent'
    model: str | None = None
    adapter: str | None = None
    instruction: str
    output_key: str | None = None
    include_contents: Literal['default', 'none'] = 'default'
    disallow_transfer_to_parent: bool | None = None
    disallow_transfer_to_peers: bool | None = None
    tools: list[str | _AgentToolEntry] | None = None
    skills: list[str] | None = None
    sub_agents: list[_SubAgentRef] | None = None
    generate_content_config: _GenerateContentConfig | None = None
    before_model_callbacks: list[str] | None = None
    after_model_callbacks: list[str] | None = None
    before_tool_callbacks: list[str] | None = None
    after_tool_callbacks: list[str] | None = None

    @field_validator('agent_class', mode='before')
    @classmethod
    def _default_null_agent_class(cls, v: Any) -> Any:
        return 'LlmAgent' if v is None else v


class _SandboxedSequentialAgentConfig(_BaseAgentFields):
    agent_class: Literal['SequentialAgent']
    sub_agents: list[_SubAgentRef]


class _SandboxedParallelAgentConfig(_BaseAgentFields):
    agent_class: Literal['ParallelAgent']
    sub_agents: list[_SubAgentRef]


class _SandboxedLoopAgentConfig(_BaseAgentFields):
    agent_class: Literal['LoopAgent']
    sub_agents: list[_SubAgentRef]
    max_iterations: int | None = Field(default=None, ge=1)


def _agent_class_discriminator(v: Any) -> str:
    if isinstance(v, dict):
        return v.get('agent_class') or 'LlmAgent'
    raise ValueError(f'Invalid agent config (expected dict): {type(v).__name__}')


_ConfigsUnion = Annotated[
    Annotated[_SandboxedLlmAgentConfig, Tag('LlmAgent')]
    | Annotated[_SandboxedSequentialAgentConfig, Tag('SequentialAgent')]
    | Annotated[_SandboxedParallelAgentConfig, Tag('ParallelAgent')]
    | Annotated[_SandboxedLoopAgentConfig, Tag('LoopAgent')],
    Discriminator(_agent_class_discriminator),
]


class _SandboxedAgentConfig(RootModel[_ConfigsUnion]):
    pass


# ---------------------------------------------------------------------------
# Adapter, Safetensors & Archive Helpers
# ---------------------------------------------------------------------------

def _serving_adapter_config(raw_config: bytes | str) -> dict[str, Any]:
    """Normalize a PEFT training adapter_config.json into Kaggle vLLM serving format."""
    try:
        text = raw_config.decode('utf-8') if isinstance(raw_config, bytes) else raw_config
        config = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'Invalid adapter_config.json: {exc}') from exc
    if not isinstance(config, dict):
        raise ValueError('adapter_config.json must decode to a JSON object')

    peft_type = config.get('peft_type', 'LORA')
    if peft_type != 'LORA':
        raise ValueError(f'Unsupported peft_type in adapter_config.json: {peft_type!r}')

    r_raw = config.get('r')
    alpha_raw = config.get('lora_alpha')
    r_val = _validate_positive_int('r', r_raw)
    alpha_val = _validate_positive_int('lora_alpha', alpha_raw)

    raw_targets = config.get('target_modules') or ['q_proj', 'o_proj']
    if isinstance(raw_targets, str):
        leaf = raw_targets.rsplit('.', 1)[-1].strip()
        target_modules = [leaf] if leaf else ['q_proj', 'o_proj']
    elif isinstance(raw_targets, list):
        seen: list[str] = []
        for item in raw_targets:
            leaf = str(item).rsplit('.', 1)[-1].strip()
            if leaf and leaf not in seen:
                seen.append(leaf)
        target_modules = seen or ['q_proj', 'o_proj']
    else:
        raise ValueError(f'Invalid target_modules in adapter_config.json: {raw_targets!r}')

    dropout_raw = config.get('lora_dropout', 0.0)
    _reject_bool_nan_inf(dropout_raw, 'lora_dropout')
    if not isinstance(dropout_raw, (int, float)):
        raise ValueError(f'lora_dropout must be a number, got {dropout_raw!r}')

    return {
        'r': r_val,
        'lora_alpha': alpha_val,
        'lora_dropout': float(dropout_raw),
        'bias': config.get('bias', 'none'),
        'peft_type': 'LORA',
        'task_type': config.get('task_type', 'CAUSAL_LM'),
        'target_modules': target_modules,
        'inference_mode': True,
        'base_model_name_or_path': SERVING_MODEL_ID,
    }


def _validate_safetensors_bytes(raw_bytes: bytes) -> int:
    """Validate safetensors binary header and return the number of tensors."""
    if len(raw_bytes) < 16:
        raise ValueError('adapter_model.safetensors is too small to be valid')
    header_len = int.from_bytes(raw_bytes[:8], 'little')
    if not (0 < header_len <= 4 * 1024 * 1024) or 8 + header_len > len(raw_bytes):
        raise ValueError('Invalid safetensors header length')
    try:
        header = json.loads(raw_bytes[8:8 + header_len].decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'Invalid safetensors JSON header: {exc}') from exc
    if not isinstance(header, dict):
        raise ValueError('Invalid safetensors JSON header')
    tensors = {k: v for k, v in header.items() if k != '__metadata__'}
    if not tensors:
        raise ValueError('adapter_model.safetensors contains zero tensors')
    payload_len = len(raw_bytes) - (8 + header_len)
    for name, meta in tensors.items():
        if not isinstance(meta, dict) or 'data_offsets' not in meta:
            raise ValueError(f'Invalid tensor metadata in safetensors: {name}')
        offsets = meta['data_offsets']
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or offsets[1] > payload_len
        ):
            raise ValueError(f'Invalid tensor byte offsets in safetensors for {name}: {offsets}')
    return len(tensors)


def load_adapter_files(adapter_dir: Path, adapter_name: str = ADAPTER_NAME) -> dict[str, bytes]:
    """Load, validate, and normalize LoRA adapter files for archive bundling."""
    safe_name = _validate_adapter_name(adapter_name)
    adapter_path = Path(adapter_dir)
    cfg_file = adapter_path / 'adapter_config.json'
    wt_file = adapter_path / 'adapter_model.safetensors'
    if not cfg_file.is_file() or not wt_file.is_file():
        raise ValueError(
            f'Adapter directory {adapter_path} must contain adapter_config.json and adapter_model.safetensors'
        )
    wt_bytes = wt_file.read_bytes()
    _validate_safetensors_bytes(wt_bytes)
    serving_cfg = json.dumps(_serving_adapter_config(cfg_file.read_bytes()), indent=2) + '\n'
    return {
        f'adapters/{safe_name}/adapter_config.json': serving_cfg.encode('utf-8'),
        f'adapters/{safe_name}/adapter_model.safetensors': wt_bytes,
    }


def write_deterministic_zip(
    output_zip: Path,
    files: dict[str, bytes],
) -> tuple[list[str], bytes, str, dict[str, str]]:
    """Write a deterministic zip archive and return ordered names, payload, digest, and file hashes."""
    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    ordered_names = sorted(files)

    with ZipFile(output_zip, 'w') as archive_file:
        for name in ordered_names:
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive_file.writestr(entry, files[name], compress_type=ZIP_DEFLATED)

    payload = output_zip.read_bytes()
    digest = sha256(payload).hexdigest()
    file_hashes = {name: sha256(files[name]).hexdigest() for name in ordered_names}
    return ordered_names, payload, digest, file_hashes


def validate_archive_members(
    archive: ZipFile,
    *,
    allowed_extensions: frozenset[str],
    max_bytes: int = MAX_SUBMISSION_BYTES,
) -> tuple[set[str], int]:
    """Validate zip integrity, member paths, symlinks, extensions, and uncompressed size."""
    bad = archive.testzip()
    if bad is not None:
        raise ValueError(f'Corrupt zip member: {bad}')

    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError('Duplicate entries in submission.zip')

    uncompressed = 0
    file_names: set[str] = set()
    for info in archive.infolist():
        name = info.filename
        if (
            not name
            or name.startswith(('/', '\\'))
            or (len(name) >= 2 and name[0].isalpha() and name[1] == ':')
            or '..' in name.replace('\\', '/').split('/')
        ):
            raise ValueError(f'Unsafe archive path: {name}')
        if (info.external_attr >> 16) & 0o170000 == 0o120000:
            raise ValueError(f'Symlinks are not permitted: {name}')
        if not name.endswith('/'):
            ext = Path(name).suffix.lower()
            if ext not in allowed_extensions:
                raise ValueError(f'Disallowed file extension in submission.zip: {name}')
            uncompressed += info.file_size
            file_names.add(name)

    if uncompressed > max_bytes:
        raise ValueError(f'Uncompressed submission exceeds {max_bytes} byte size limit')
    return file_names, uncompressed


def validate_declared_adapters(
    archive: ZipFile,
    file_names: set[str],
    declared_adapters: list[str],
) -> tuple[list[str], int]:
    """Validate declared LoRA adapter files and reject any undeclared adapter entries."""
    adapter_entries = sorted(n for n in file_names if n.startswith('adapters/'))
    unique_declared_adapters = sorted(set(declared_adapters))
    tensor_counts: dict[str, int] = {}

    if unique_declared_adapters:
        expected_adapter_files: set[str] = set()
        for adapter_name in unique_declared_adapters:
            safe_name = _validate_adapter_name(adapter_name)
            cfg_path = f'adapters/{safe_name}/adapter_config.json'
            wt_path = f'adapters/{safe_name}/adapter_model.safetensors'
            if cfg_path not in file_names or wt_path not in file_names:
                raise ValueError(
                    f'Declared adapter {adapter_name!r} is missing adapter_config.json or adapter_model.safetensors'
                )
            expected_adapter_files.update({cfg_path, wt_path})
            try:
                cfg = json.loads(archive.read(cfg_path).decode('utf-8'))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f'Invalid serving adapter_config.json for {adapter_name!r}: {exc}') from exc
            if not isinstance(cfg, dict):
                raise ValueError(f'Invalid serving adapter_config.json for {adapter_name!r}')
            targets = cfg.get('target_modules')
            valid_targets = (
                (isinstance(targets, str) and bool(targets.strip()))
                or (
                    isinstance(targets, list)
                    and len(targets) > 0
                    and all(isinstance(t, str) and bool(t.strip()) for t in targets)
                )
            )
            if (
                cfg.get('peft_type') != 'LORA'
                or cfg.get('inference_mode') is not True
                or not isinstance(cfg.get('r'), int)
                or isinstance(cfg.get('r'), bool)
                or cfg['r'] <= 0
                or not isinstance(cfg.get('lora_alpha'), int)
                or isinstance(cfg.get('lora_alpha'), bool)
                or cfg['lora_alpha'] <= 0
                or not valid_targets
            ):
                raise ValueError(f'Invalid serving adapter_config.json for {adapter_name!r}')
            tensor_counts[adapter_name] = _validate_safetensors_bytes(archive.read(wt_path))

        extra_adapter_files = sorted(set(adapter_entries) - expected_adapter_files)
        if extra_adapter_files:
            raise ValueError(f'Undeclared adapter files present in submission.zip: {extra_adapter_files}')
    elif adapter_entries:
        raise ValueError(f'Undeclared adapter files present in submission.zip: {adapter_entries}')

    return unique_declared_adapters, sum(tensor_counts.values())


# ---------------------------------------------------------------------------
# Sandboxed archive YAML loader (mirrors adk_submission/yaml_loader.py)
# ---------------------------------------------------------------------------

def _resolve_zip_relative_path(current_dir: str, rel_path: str, *, allow_parent_in_root: bool) -> str:
    """Resolve a posix path inside a zip archive, rejecting any escape outside root."""
    if not rel_path or rel_path.startswith(('/', '\\')):
        raise ValueError(f'Path escapes submission root: {rel_path}')
    if len(rel_path) >= 2 and rel_path[0].isalpha() and rel_path[1] == ':':
        raise ValueError(f'Path escapes submission root: {rel_path}')
    clean_rel = rel_path.replace('\\', '/')
    if not allow_parent_in_root and '..' in clean_rel.split('/'):
        raise ValueError(f'Path traversal component not permitted: {rel_path}')
    joined = posixpath.join(current_dir, clean_rel) if current_dir else clean_rel
    normalized = posixpath.normpath(joined)
    if normalized in ('', '.') or normalized == '..' or normalized.startswith('../') or normalized.startswith('/'):
        raise ValueError(f'Path escapes submission root: {rel_path} (from {current_dir or "/"})')
    return normalized


def _load_yaml_from_archive(
    archive: ZipFile,
    member_names: set[str],
    member_path: str,
    *,
    depth: int = 0,
    include_stack: tuple[str, ...] = (),
) -> tuple[dict[str, Any], list[str]]:
    """Load a YAML file from a ZipFile resolving sandboxed ``!include`` directives."""
    if member_path not in member_names:
        raise ValueError(f'Missing YAML file in archive: {member_path}')
    ext = Path(member_path).suffix.lower()
    if ext not in INCLUDABLE_YAML_EXTENSIONS:
        raise ValueError(f'Expected YAML file, got: {member_path}')

    included_paths: list[str] = []
    current_dir = posixpath.dirname(member_path)

    class _ArchiveYamlLoader(yaml.SafeLoader):
        pass

    def _include_constructor(loader: yaml.SafeLoader, node: yaml.Node) -> Any:
        rel_path = loader.construct_scalar(node)
        if not isinstance(rel_path, str):
            raise ValueError(f'!include expects a string path in {member_path}')
        target = _resolve_zip_relative_path(current_dir, rel_path, allow_parent_in_root=True)
        if target not in member_names:
            raise ValueError(f'!include target not found in archive: {rel_path} -> {target}')
        target_ext = Path(target).suffix.lower()
        if target_ext not in INCLUDABLE_EXTENSIONS:
            raise ValueError(f'!include target has disallowed extension: {target}')
        if target in include_stack:
            raise ValueError(f'Circular !include detected: {target}')
        included_paths.append(target)
        if target_ext in INCLUDABLE_YAML_EXTENSIONS:
            if depth >= MAX_INCLUDE_DEPTH:
                raise ValueError(f'!include nesting too deep (max {MAX_INCLUDE_DEPTH}): {target}')
            nested_data, nested_includes = _load_yaml_from_archive(
                archive, member_names, target, depth=depth + 1, include_stack=include_stack + (target,),
            )
            included_paths.extend(nested_includes)
            return nested_data
        return archive.read(target).decode('utf-8')

    _ArchiveYamlLoader.add_constructor('!include', _include_constructor)
    raw_text = archive.read(member_path).decode('utf-8')
    data = yaml.load(raw_text, Loader=_ArchiveYamlLoader)
    if not isinstance(data, dict):
        raise ValueError(f'Expected YAML mapping at top level in {member_path}, got {type(data).__name__}')
    return data, included_paths


# ---------------------------------------------------------------------------
# YAML & Notebook Rendering
# ---------------------------------------------------------------------------

def _render_sampling_yaml(
    *,
    temperature: float,
    top_p: float,
    max_output_tokens: int,
    thinking_budget: int,
    include_thoughts: bool,
    seed: int | None,
) -> str:
    lines = [
        f'temperature: {temperature}',
        f'top_p: {top_p}',
        f'max_output_tokens: {max_output_tokens}',
    ]
    if seed is not None:
        lines.append(f'seed: {seed}')
    lines.extend([
        'thinking_config:',
        f'  thinking_budget: {thinking_budget}',
        f'  include_thoughts: {"true" if include_thoughts else "false"}',
    ])
    return '\n'.join(lines) + '\n'


def _render_eval_config_yaml(
    *,
    timeout_seconds: int,
    max_tool_calls: int,
    max_time_minutes: int,
    max_turns: int,
) -> str:
    return (
        'evaluation:\n'
        f'  timeout_seconds: {timeout_seconds}\n'
        f'  max_tool_calls: {max_tool_calls}\n'
        f'  max_time_minutes: {max_time_minutes}\n'
        f'  max_turns: {max_turns}\n'
    )


def _render_sequential_root_yaml(
    *,
    name: str,
    description: str,
    sub_agents: list[str],
) -> str:
    lines = [
        'agent_class: SequentialAgent',
        f'name: {name}',
        f'description: {description}',
        'sub_agents:',
    ]
    for path in sub_agents:
        lines.append(f'  - config_path: {path}')
    return '\n'.join(lines) + '\n'


def _render_root_agent_yaml() -> str:
    return _render_sequential_root_yaml(
        name='swe_verifier_pipeline',
        description='Two-stage locate-solve and fresh-context verify-repair coding agent.',
        sub_agents=['sub_agents/solver.yaml', 'sub_agents/verifier_repair.yaml'],
    )


def _render_llm_agent_yaml(
    *,
    name: str,
    description: str,
    model: str,
    adapter_name: str | None,
    instruction_path: str,
    tools: list[str | tuple[str, bool]],
    generate_content_config_path: str,
    output_key: str | None = None,
    include_contents: str | None = None,
    skills: list[str] | None = None,
    disallow_transfer: bool = True,
) -> str:
    lines = [
        'agent_class: LlmAgent',
        f'name: {name}',
        f'description: {description}',
        f'model: {model}',
    ]
    if adapter_name:
        lines.append(f'adapter: {adapter_name}')
    if output_key is not None:
        lines.append(f'output_key: {output_key}')
    if include_contents is not None:
        lines.append(f'include_contents: {include_contents}')
    if disallow_transfer:
        lines.append('disallow_transfer_to_parent: true')
        lines.append('disallow_transfer_to_peers: true')
    lines.append(f'instruction: !include {instruction_path}')
    if skills:
        lines.append('skills:')
        for skill in skills:
            lines.append(f'  - {skill}')
    lines.append('tools:')
    for tool in tools:
        if isinstance(tool, str):
            lines.append(f'  - {tool}')
        else:
            config_path, skip_summarization = tool
            lines.extend([
                '  - agent_tool:',
                f'      config_path: {config_path}',
                f'      skip_summarization: {"true" if skip_summarization else "false"}',
            ])
    lines.append(f'generate_content_config: !include {generate_content_config_path}')
    return '\n'.join(lines) + '\n'


def _validate_sampling_dict(name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    parsed = _GenerateContentConfig.model_validate(cfg)
    if parsed.max_output_tokens is None:
        raise ValueError(f'{name} missing max_output_tokens')
    if parsed.max_output_tokens > MAX_OUTPUT_TOKENS_LIMIT:
        raise ValueError(
            f'{name} max_output_tokens={parsed.max_output_tokens} exceeds {MAX_OUTPUT_TOKENS_LIMIT}'
        )
    if parsed.thinking_config is None:
        raise ValueError(f'{name} missing thinking_config')
    if parsed.thinking_config.include_thoughts is not True:
        raise ValueError(f'{name} must set thinking_config.include_thoughts: true')
    if parsed.thinking_config.thinking_budget is None:
        raise ValueError(f'{name} missing thinking_config.thinking_budget')
    if parsed.thinking_config.thinking_budget < 1:
        raise ValueError(
            f'{name} thinking_budget ({parsed.thinking_config.thinking_budget}) '
            'must be >= 1 when include_thoughts is true (0 silently disables thinking in adk_submission)'
        )
    if parsed.thinking_config.thinking_budget >= parsed.max_output_tokens:
        raise ValueError(
            f'{name} thinking_budget ({parsed.thinking_config.thinking_budget}) '
            f'must be < max_output_tokens ({parsed.max_output_tokens})'
        )
    return parsed.model_dump(exclude_none=True)


def write_kaggle_submission_notebook(
    destination: Path,
    *,
    slug: str,
    title: str | None,
    payload: bytes,
    digest: str,
    ordered_names: list[str],
    file_hashes: dict[str, str],
    cell_id: str,
    public: bool = False,
    dataset_source: str | None = None,
    benchmark_dir: Path | None = None,
) -> None:
    """Emit Kaggle submission notebook (.ipynb) and kernel-metadata.json."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    resolved_title = title if title is not None else slug.replace('-', ' ').title()

    if len(payload) <= INLINE_NOTEBOOK_MAX_BYTES:
        program = f"""from base64 import b64decode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

payload = b64decode({b64encode(payload).decode()!r}, validate=True)
assert sha256(payload).hexdigest() == {digest!r}
with ZipFile(BytesIO(payload)) as submission:
    assert submission.namelist() == {ordered_names!r}
    assert submission.testzip() is None
    assert {{name: sha256(submission.read(name)).hexdigest() for name in submission.namelist()}} == {file_hashes!r}
destination = Path('/kaggle/working/submission.zip')
destination.write_bytes(payload)
print('submission.zip SHA-256', sha256(destination.read_bytes()).hexdigest())
"""
    else:
        program = f"""from hashlib import sha256
from pathlib import Path
import shutil
from zipfile import ZipFile

candidates = [Path('/kaggle/working/submission.zip'), *Path('/kaggle/input').rglob('submission.zip')]
source = next(p for p in candidates if p.is_file() and sha256(p.read_bytes()).hexdigest() == {digest!r})
destination = Path('/kaggle/working/submission.zip')
if source.resolve() != destination.resolve():
    shutil.copyfile(source, destination)
with ZipFile(destination) as submission:
    assert submission.namelist() == {ordered_names!r}
    assert submission.testzip() is None
print('submission.zip SHA-256', sha256(destination.read_bytes()).hexdigest())
"""

    ast.parse(program)
    notebook = {
        'nbformat': 4,
        'nbformat_minor': 5,
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        },
        'cells': [
            {
                'id': cell_id,
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': program.splitlines(keepends=True),
            }
        ],
    }
    nb_name = f'{slug}.ipynb'
    (destination / nb_name).write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8')

    base_meta_path = (Path(benchmark_dir) / 'kernel-metadata.json') if benchmark_dir is not None else None
    if base_meta_path is not None and base_meta_path.is_file():
        metadata = json.loads(base_meta_path.read_bytes())
    else:
        metadata = {
            'language': 'python',
            'kernel_type': 'notebook',
            'enable_internet': False,
            'competition_sources': [],
            'kernel_sources': [],
        }
    metadata.pop('machine_shape', None)
    metadata.update(
        id=f'aakashv100/{slug}',
        title=resolved_title,
        code_file=nb_name,
        enable_gpu=False,
        is_private=not public,
        dataset_sources=[dataset_source] if dataset_source else [],
        model_sources=[],
    )
    (destination / 'kernel-metadata.json').write_text(
        json.dumps(metadata, indent=2) + '\n', encoding='utf-8',
    )


# ---------------------------------------------------------------------------
# Shared SequentialAgent Validation, Builder & CLI Helpers
# ---------------------------------------------------------------------------

def validate_sequential_submission(
    zip_path: str | Path,
    *,
    version_label: str,
    required_files: tuple[str, ...],
    required_eval_keys: dict[str, Any] | tuple[str, ...],
    expected_sub_agents: list[str],
    allowed_extensions: frozenset[str] = ALLOWED_EXTENSIONS,
    check_invariants: Callable[[ZipFile, set[str], dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Strictly validate a SequentialAgent submission archive with shared invariants."""
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        raise ValueError(f'Submission archive not found: {zip_path}')

    payload = zip_path.read_bytes()
    if len(payload) > MAX_SUBMISSION_BYTES:
        raise ValueError('Submission archive exceeds 500 MiB size limit')

    with ZipFile(BytesIO(payload)) as archive:
        file_names, uncompressed = validate_archive_members(
            archive,
            allowed_extensions=allowed_extensions,
            max_bytes=MAX_SUBMISSION_BYTES,
        )

        for required in required_files:
            if required not in file_names:
                raise ValueError(f'Missing required {version_label} submission file: {required}')

        eval_raw = yaml.safe_load(archive.read('eval_config.yaml').decode('utf-8'))
        if not isinstance(eval_raw, dict) or not isinstance(eval_raw.get('evaluation'), dict):
            raise ValueError('eval_config.yaml must contain a top-level evaluation mapping')
        eval_section = eval_raw['evaluation']
        missing_eval = sorted(set(required_eval_keys) - set(eval_section))
        if missing_eval:
            raise ValueError(f'eval_config.yaml missing required keys: {missing_eval}')
        eval_values = {
            key: _validate_positive_int(f'evaluation.{key}', eval_section[key])
            for key in required_eval_keys
        }

        sampling_summary: dict[str, dict[str, Any]] = {}
        for cfg_path in ('configs/sampling.yaml', 'configs/sampling_repair.yaml'):
            raw_sampling, _ = _load_yaml_from_archive(archive, file_names, cfg_path)
            sampling_summary[cfg_path] = _validate_sampling_dict(cfg_path, raw_sampling)

        root_raw, root_includes = _load_yaml_from_archive(archive, file_names, 'agent.yaml')
        root_cfg = _SandboxedAgentConfig.model_validate(root_raw).root
        if not isinstance(root_cfg, _SandboxedSequentialAgentConfig):
            raise ValueError(
                f'Root agent.yaml must be a SequentialAgent, got {type(root_cfg).__name__}'
            )

        sub_paths = [ref.config_path for ref in root_cfg.sub_agents]
        if sub_paths != expected_sub_agents:
            raise ValueError(
                f'Root SequentialAgent sub_agents mismatch: expected {expected_sub_agents}, got {sub_paths}'
            )

        visited_agents: dict[str, Any] = {}
        declared_models: set[str] = set()
        declared_adapters: list[str] = []
        all_includes: set[str] = set(root_includes)

        def _resolve_sub_agent(parent_yaml: str, ref_path: str) -> str:
            _ensure_no_traversal(ref_path)
            parent_dir = posixpath.dirname(parent_yaml)
            rel_candidate = _resolve_zip_relative_path(parent_dir, ref_path, allow_parent_in_root=False)
            if rel_candidate in file_names:
                return rel_candidate
            root_candidate = _resolve_zip_relative_path('', ref_path, allow_parent_in_root=False)
            if root_candidate in file_names:
                return root_candidate
            raise ValueError(
                f'Referenced agent config_path not found: {ref_path!r} (from {parent_yaml})'
            )

        def _walk_agent(yaml_path: str) -> None:
            if yaml_path in visited_agents:
                return
            raw_dict, includes = _load_yaml_from_archive(archive, file_names, yaml_path)
            all_includes.update(includes)
            parsed = _SandboxedAgentConfig.model_validate(raw_dict).root
            visited_agents[yaml_path] = parsed

            if isinstance(parsed, _SandboxedLlmAgentConfig):
                if not parsed.model or parsed.model not in ALLOWED_MODELS:
                    raise ValueError(
                        f'{yaml_path} must declare an allowed Gemma 4 model, got {parsed.model!r}'
                    )
                declared_models.add(parsed.model)
                if parsed.adapter is not None:
                    declared_adapters.append(parsed.adapter)
                if parsed.generate_content_config is None:
                    raise ValueError(f'{yaml_path} must include generate_content_config')
                _validate_sampling_dict(
                    f'{yaml_path}.generate_content_config',
                    parsed.generate_content_config.model_dump(exclude_none=True),
                )
                for tool in parsed.tools or []:
                    if isinstance(tool, str):
                        if tool not in ALLOWED_TOOLS:
                            raise ValueError(f'{yaml_path} references unknown tool: {tool!r}')
                    else:
                        _walk_agent(_resolve_sub_agent(yaml_path, tool.agent_tool.config_path))
                for sub_ref in parsed.sub_agents or []:
                    _walk_agent(_resolve_sub_agent(yaml_path, sub_ref.config_path))
            else:
                for sub_ref in parsed.sub_agents:
                    _walk_agent(_resolve_sub_agent(yaml_path, sub_ref.config_path))

        for ref in root_cfg.sub_agents:
            _walk_agent(_resolve_sub_agent('agent.yaml', ref.config_path))

        if check_invariants is not None:
            check_invariants(archive, file_names, visited_agents)

        unique_declared_adapters, total_tensors = validate_declared_adapters(
            archive, file_names, declared_adapters,
        )

    return {
        'path': str(zip_path),
        'sha256': sha256(payload).hexdigest(),
        'size_bytes': len(payload),
        'uncompressed_bytes': uncompressed,
        'files': sorted(file_names),
        'root_agent': root_cfg.name,
        'root_agent_class': root_cfg.agent_class,
        'agents': sorted(visited_agents.keys()),
        'includes': sorted(all_includes),
        'models': sorted(declared_models),
        'adapters': unique_declared_adapters,
        'adapter_tensors': total_tensors,
        'evaluation': eval_values,
        'sampling': sampling_summary,
    }


def validate_builder_args(
    *,
    model: str,
    max_time_minutes: int,
    max_tool_calls: int,
    max_turns: int,
    timeout_seconds: int,
    max_output_tokens: int,
    thinking_budget: int,
) -> None:
    """Validate common submission builder model, eval, and token budget arguments."""
    if model not in ALLOWED_MODELS:
        raise ValueError(f'Unsupported model {model!r}; allowed: {sorted(ALLOWED_MODELS)}')
    _validate_positive_int('max_time_minutes', max_time_minutes)
    _validate_positive_int('max_tool_calls', max_tool_calls)
    _validate_positive_int('max_turns', max_turns)
    _validate_positive_int('timeout_seconds', timeout_seconds)
    _validate_positive_int('max_output_tokens', max_output_tokens)
    _validate_positive_int('thinking_budget', thinking_budget)
    if max_output_tokens > MAX_OUTPUT_TOKENS_LIMIT or thinking_budget >= max_output_tokens:
        raise ValueError(
            f'Invalid token budgets: max_output_tokens={max_output_tokens}, thinking_budget={thinking_budget}'
        )


def build_common_config_files(
    *,
    timeout_seconds: int,
    max_tool_calls: int,
    max_time_minutes: int,
    max_turns: int,
    temperature: float,
    repair_temperature: float,
    top_p: float,
    max_output_tokens: int,
    thinking_budget: int,
    seed: int | None,
) -> dict[str, bytes]:
    """Render shared sampling.yaml, sampling_repair.yaml, and eval_config.yaml archive entries."""
    return {
        'configs/sampling.yaml': _render_sampling_yaml(
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            thinking_budget=thinking_budget,
            include_thoughts=True,
            seed=seed,
        ).encode('utf-8'),
        'configs/sampling_repair.yaml': _render_sampling_yaml(
            temperature=repair_temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            thinking_budget=thinking_budget,
            include_thoughts=True,
            seed=seed,
        ).encode('utf-8'),
        'eval_config.yaml': _render_eval_config_yaml(
            timeout_seconds=timeout_seconds,
            max_tool_calls=max_tool_calls,
            max_time_minutes=max_time_minutes,
            max_turns=max_turns,
        ).encode('utf-8'),
    }


def package_submission_artifacts(
    destination: str | Path,
    *,
    files: dict[str, bytes],
    validator: Callable[[Path], dict[str, Any]],
    version: str,
    architecture: str,
    cell_id: str,
    default_slug: str,
    default_adapter_slug: str,
    adapter_dir: str | Path | None = None,
    slug: str | None = None,
    title: str | None = None,
    public: bool = False,
    dataset_source: str | None = None,
    benchmark_dir: Path | None = BENCHMARK,
) -> dict[str, Any]:
    """Bundle optional adapter, write zip, validate archive, and emit notebook/manifest."""
    bundle_files = dict(files)
    if adapter_dir is not None:
        bundle_files.update(load_adapter_files(Path(adapter_dir), adapter_name=ADAPTER_NAME))

    dest_path = Path(destination)
    output_zip = dest_path / 'submission.zip'
    ordered_names, payload, digest, file_hashes = write_deterministic_zip(output_zip, bundle_files)
    summary = validator(output_zip)

    resolved_slug = slug if slug is not None else (
        default_adapter_slug if adapter_dir is not None else default_slug
    )
    write_kaggle_submission_notebook(
        dest_path,
        slug=resolved_slug,
        title=title,
        payload=payload,
        digest=digest,
        ordered_names=ordered_names,
        file_hashes=file_hashes,
        cell_id=cell_id,
        public=public,
        dataset_source=dataset_source,
        benchmark_dir=benchmark_dir,
    )

    manifest = summary | {
        'version': version,
        'architecture': architecture,
        'public': public,
        'slug': resolved_slug,
        'file_hashes': file_hashes,
    }
    (dest_path / 'submission-manifest.json').write_text(
        json.dumps(manifest, indent=2) + '\n', encoding='utf-8',
    )
    return manifest


def build_submission_cli_parser(
    *,
    description: str | None,
    version_label: str,
    default_eval_config: dict[str, int],
    default_sampling: dict[str, Any],
) -> argparse.ArgumentParser:
    """Construct the standard build/package/validate CLI parser for v3+ submission builders."""
    parser = argparse.ArgumentParser(description=description)
    commands = parser.add_subparsers(dest='command', required=True)

    build_cmd = commands.add_parser('build', aliases=['package'], help=f'Build {version_label} submission.zip')
    build_cmd.add_argument('destination', type=Path)
    build_cmd.add_argument('--adapter', type=Path, default=None, help='Optional LoRA adapter directory to bundle')
    build_cmd.add_argument('--model', default=DEFAULT_MODEL, choices=sorted(ALLOWED_MODELS))
    build_cmd.add_argument('--max-time-minutes', type=int, default=default_eval_config['max_time_minutes'])
    build_cmd.add_argument('--max-tool-calls', type=int, default=default_eval_config['max_tool_calls'])
    build_cmd.add_argument('--max-turns', type=int, default=default_eval_config['max_turns'])
    build_cmd.add_argument('--timeout-seconds', type=int, default=default_eval_config['timeout_seconds'])
    build_cmd.add_argument('--max-output-tokens', type=int, default=default_sampling['max_output_tokens'])
    build_cmd.add_argument('--thinking-budget', type=int, default=default_sampling['thinking_budget'])
    build_cmd.add_argument('--temperature', type=float, default=default_sampling['temperature'])
    build_cmd.add_argument('--repair-temperature', type=float, default=default_sampling['repair_temperature'])
    build_cmd.add_argument('--top-p', type=float, default=default_sampling['top_p'])
    build_cmd.add_argument('--seed', type=int, default=SEED)
    build_cmd.add_argument('--slug', default=None, help='Override Kaggle notebook slug')
    build_cmd.add_argument('--title', default=None, help='Override Kaggle notebook title')
    build_cmd.add_argument('--public', action='store_true', help='Mark generated Kaggle notebook public')
    build_cmd.add_argument('--dataset-source', default=None, help='Optional Kaggle dataset ref mounting >2MiB submission.zip')

    val_cmd = commands.add_parser('validate', help=f'Validate an existing {version_label} submission.zip')
    val_cmd.add_argument('zip_path', type=Path)
    return parser


def run_submission_cli(
    parser: argparse.ArgumentParser,
    *,
    build_fn: Callable[..., dict[str, Any]],
    validate_fn: Callable[[Path], dict[str, Any]],
    argv: list[str] | None = None,
) -> int:
    """Dispatch parsed build/package/validate CLI commands."""
    args = parser.parse_args(argv)
    if args.command in ('build', 'package'):
        manifest = build_fn(
            args.destination,
            adapter_dir=args.adapter,
            model=args.model,
            max_time_minutes=args.max_time_minutes,
            max_tool_calls=args.max_tool_calls,
            max_turns=args.max_turns,
            timeout_seconds=args.timeout_seconds,
            max_output_tokens=args.max_output_tokens,
            thinking_budget=args.thinking_budget,
            temperature=args.temperature,
            repair_temperature=args.repair_temperature,
            top_p=args.top_p,
            seed=args.seed,
            slug=args.slug,
            title=args.title,
            public=args.public,
            dataset_source=args.dataset_source,
        )
        print(json.dumps(manifest, indent=2))
        return 0
    print(json.dumps(validate_fn(args.zip_path), indent=2))
    return 0
