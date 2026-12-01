"""Run a bounded, one-pass 31B GRPO pilot on admitted training prompts."""

import gc
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import time

MODEL_ID = 'google/gemma-4-31B-it-qat-q4_0-unquantized'
SEED = 20261125
MIN_MIXED_ISSUES = 1
MAX_PROMPT_TOKENS = 4096
MAX_COMPLETION_TOKENS = 768
LEARNING_RATE = 1e-5
GIB = 1024**3
SINGLE_GPU_MIN_FREE_GIB = 28
MULTI_GPU_MIN_FREE_GIB = 14

SOURCE_CONTEXT = {
    'fastapi_14371': (
        ('fastapi/dependencies/utils.py', ('def analyze_param', 'def _get_multidict_value', 'validation_alias')),
        ('fastapi/_compat/v2.py', ('class ModelField', 'validation_alias')),
        ('fastapi/_compat/shared.py', ('def get_field_info', 'def create_model_field')),
    ),
    'rich_3535': (('rich/cells.py', ('re.compile', 'SINGLE_CELL', 'def cell_len')), ),
    'rich_3470': (('rich/console.py', ('def begin_capture', 'def end_capture', 'def _write_buffer')), ),
    'rich_4079': (('rich/markdown.py', ('class TableDataElement', 'def on_text', 'highlight')), ),
    'requests_7328': (('src/requests/sessions.py', ('def resolve_redirects', 'resp.history =', 'def send')), ),
}
ISSUE_CONTEXT = {
    'rich_3470': 'Several prints within a capture cause already processed output to be recorded repeatedly.',
    'rich_4079': 'Inline code syntax highlighting disappears inside Markdown table cells.',
}
# Public source line spans (1-based inclusive) vetted under MAX_PROMPT_TOKENS=4096 in grpo-pilot-runs.json.
EXTRA_LINE_RANGES = {
    'fastapi_14371': (('fastapi/dependencies/utils.py', 511, 550),),
    'rich_3535': (('rich/cells.py', 57, 167),),
    'rich_4079': (('rich/markdown.py', 321, 336),),
}


def source_prompt(issue, statement, read_source):
    """Provide only the public issue and excerpts from source files named before training."""
    excerpts = []
    remaining = 14500
    extra_ranges = {}
    for filename, start_line, end_line in EXTRA_LINE_RANGES.get(issue, ()):
        extra_ranges.setdefault(filename, []).append((start_line, end_line))
    for filename, anchors in SOURCE_CONTEXT[issue]:
        source = read_source(filename)
        if not source or remaining <= 0:
            continue
        lines = source.splitlines()
        matches = [i for i, line in enumerate(lines) if any(anchor in line for anchor in anchors)]
        nearby_set = {i for match in matches[:10]
                      for i in range(max(0, match - 15), min(len(lines), match + 26))}
        for start_line, end_line in extra_ranges.get(filename, ()):
            lo = max(0, start_line - 1)
            hi = min(len(lines), end_line)
            nearby_set.update(range(lo, hi))
        nearby = sorted(nearby_set)
        rendered = '\n'.join(f'{i + 1:04}: {lines[i]}' for i in nearby)
        limit = min(8500, remaining)
        excerpt = rendered if len(rendered) <= limit else rendered[:limit].rsplit('\n', 1)[0]
        if excerpt:
            excerpts.append(f'{filename}\n{excerpt}')
            remaining -= len(excerpt)
    if not excerpts:
        raise ValueError(f'{issue}: no pinned source context found')
    issue_text = statement.strip() + '\n' + ISSUE_CONTEXT.get(issue, '')
    return ('Fix the issue in the supplied checkout. Return only one valid unified diff for '
            'source files. Use the excerpts to preserve indentation and surrounding context.\n\n'
            f'{issue_text}\n\n' + '\n\n'.join(excerpts))


def preflight_model(checkpoint, prompts, device_map=None, *, min_mixed_issues=MIN_MIXED_ISSUES):
    """Validate architecture, language LoRA targets and token budgets without model weights."""
    import torch
    from transformers import AutoConfig, AutoTokenizer, Gemma4ForConditionalGeneration

    checkpoint = Path(checkpoint).resolve(strict=True)
    if len(prompts) < min_mixed_issues:
        raise ValueError(f'The pilot requires at least {min_mixed_issues} distinct admitted training issue(s)')
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    text = config.text_config
    if text.num_hidden_layers != 60 or text.hidden_size != 5376 or text.attention_dropout != 0:
        raise ValueError('The loaded checkpoint did not match the Gemma 4 31B policy')
    targets = [
        f'model.language_model.layers.{layer}.self_attn.{projection}'
        for layer in range(text.num_hidden_layers) for projection in ('q_proj', 'o_proj')
    ]
    with torch.device('meta'):
        model = Gemma4ForConditionalGeneration(config)
    names = {name for name, _ in model.named_modules()}
    if not set(targets) <= names:
        raise ValueError('The checkpoint configuration did not expose the expected language LoRA targets')
    if device_map is not None:
        from accelerate.utils import check_device_map

        check_device_map(model, device_map)
        if set(device_map) != {''} and not set(device_map) <= names:
            raise ValueError('The device map contains modules outside the pinned model')
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    encoded = {}
    for issue, prompt in prompts.items():
        if not re.fullmatch(r'[a-z0-9_]+', issue):
            raise ValueError(f'Invalid training issue ID {issue}')
        ids = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], tokenize=True, return_dict=True,
            return_tensors='pt', add_generation_prompt=True, enable_thinking=False,
        )['input_ids']
        if ids.shape[-1] > MAX_PROMPT_TOKENS:
            raise ValueError(f'{issue}: training prompt exceeds the frozen token budget')
        encoded[issue] = ids
    return tokenizer, encoded, targets


def training_device_map(devices):
    """Use one large card or place whole decoder layers across eligible CUDA cards."""
    eligible_bf16 = sorted(
        (row for row in devices if row['bf16'] and row['free_bytes'] >= MULTI_GPU_MIN_FREE_GIB * GIB),
        key=lambda row: (-row['free_bytes'], row['index']),
    )
    eligible = eligible_bf16 or sorted(
        (row for row in devices if row['free_bytes'] >= MULTI_GPU_MIN_FREE_GIB * GIB),
        key=lambda row: (-row['free_bytes'], row['index']),
    )
    if eligible and eligible[0]['free_bytes'] >= SINGLE_GPU_MIN_FREE_GIB * GIB:
        return {'': eligible[0]['index']}
    if len(eligible) < 2:
        raise RuntimeError(
            f'The pilot requires one GPU with {SINGLE_GPU_MIN_FREE_GIB} GiB free '
            f'or two with {MULTI_GPU_MIN_FREE_GIB} GiB free each'
        )
    placement = [row['index'] for row in eligible[:4]]
    first, last = placement[0], placement[-1]
    # The checkpoint ties the input embeddings to the language head on the first GPU.
    sharded = {
        'model.language_model.embed_tokens': first, 'lm_head': first,
        'model.language_model.rotary_emb': first, 'model.language_model.norm': last,
        'model.vision_tower': last, 'model.embed_vision': last,
    }
    sharded.update({f'model.language_model.layers.{layer}': placement[layer * len(placement) // 60]
                    for layer in range(60)})
    return sharded


def atomic_write_json(path, payload):
    """Write JSON atomically via a same-directory temp file and rename."""
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.tmp')
    tmp.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


async def run_pilot(
    checkpoint,
    model_reference,
    prompts,
    score,
    output,
    *,
    resume=False,
    group_kwargs=None,
    max_consecutive_group_errors=2,
    min_mixed_issues=MIN_MIXED_ISSUES,
):
    """Train on source-only prompts and export an adapter after enough verified mixed groups."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig, Gemma4ForConditionalGeneration

    from grpo_group import train_group

    if (isinstance(max_consecutive_group_errors, bool)
            or not isinstance(max_consecutive_group_errors, int)
            or max_consecutive_group_errors < 1):
        raise ValueError('max_consecutive_group_errors must be an integer >= 1')

    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    devices = []
    for index in range(torch.cuda.device_count()):
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        devices.append(dict(index=index, name=torch.cuda.get_device_name(index), free_bytes=free_bytes,
                            total_bytes=total_bytes, bf16=torch.cuda.get_device_capability(index)[0] >= 8))
    hardware_path = output / 'grpo-hardware.json'
    atomic_write_json(hardware_path, {'devices': devices})
    print(json.dumps({'grpo_devices': devices}), flush=True)
    device_map = training_device_map(devices)
    atomic_write_json(hardware_path, {'devices': devices, 'device_map': device_map})
    tokenizer, encoded, targets = preflight_model(
        checkpoint, prompts, device_map, min_mixed_issues=min_mixed_issues,
    )
    torch.manual_seed(SEED)
    started = time.monotonic()
    used_indices = set(device_map.values())
    use_bf16 = all(row['bf16'] for row in devices if row['index'] in used_indices)
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = Gemma4ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=compute_dtype, device_map=device_map,
        quantization_config=quantization, local_files_only=True,
    )
    text = model.config.text_config
    if text.num_hidden_layers != 60 or text.hidden_size != 5376 or text.attention_dropout != 0:
        raise ValueError('The loaded checkpoint did not match the Gemma 4 31B policy')
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
    )
    model = get_peft_model(model, LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0, bias='none', task_type='CAUSAL_LM',
        target_modules=targets,
    ))
    params = [(key, param) for key, param in model.named_parameters() if param.requires_grad]
    if (len(params) != len(targets) * 2
            or any('.language_model.layers.' not in key or '.lora_' not in key for key, _ in params)):
        raise ValueError('LoRA weights did not match the expected language attention targets')
    optimizer = torch.optim.AdamW((param for _, param in params), lr=LEARNING_RATE, weight_decay=0)
    input_device = model.get_input_embeddings().weight.device
    expected_input = device_map.get('model.language_model.embed_tokens', device_map.get(''))
    if input_device.type != 'cuda' or input_device.index != expected_input:
        raise ValueError('The embedding device differs from the configured GPU')

    def weight_digest():
        digest = sha256()
        for key, param in params:
            digest.update(key.encode())
            digest.update(param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    evidence_path = output / 'grpo-training.json'
    checkpoint_adapter_dir = output / 'checkpoint-adapter'
    prior_groups = []
    completed_issues = set()
    initial_digest = weight_digest()
    if resume and evidence_path.is_file():
        prior = json.loads(evidence_path.read_text(encoding='utf-8'))
        for row in prior.get('groups', []):
            if row.get('status') != 'error' and 'instance_id' in row:
                prior_groups.append(row)
                completed_issues.add(row['instance_id'])
        if 'adapter_initial_sha256' in prior:
            initial_digest = prior['adapter_initial_sha256']
        if any(row.get('optimizer_steps') for row in prior_groups):
            checkpoint_weights = checkpoint_adapter_dir / 'adapter_model.safetensors'
            if not checkpoint_weights.is_file():
                raise ValueError('Cannot resume from updated GRPO groups without checkpoint-adapter weights')
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            set_peft_model_state_dict(model, load_file(str(checkpoint_weights)))

    evidence = {
        'status': 'running', 'model': MODEL_ID, 'model_reference': model_reference, 'seed': SEED,
        'hardware': devices, 'device_map': device_map,
        'input_order': list(encoded), 'groups': prior_groups,
        'adapter_initial_sha256': initial_digest, 'max_completion_tokens': MAX_COMPLETION_TOKENS,
        'lora_target_count': len(targets),
    }
    if completed_issues:
        evidence['resumed_completed_issues'] = sorted(completed_issues)

    extra_kwargs = dict(group_kwargs or {})
    consecutive_errors = 0
    for issue, ids in encoded.items():
        if issue in completed_issues:
            continue

        async def score_issue(patch_text):
            return await score(issue, patch_text)

        try:
            group, candidates = await train_group(
                model, optimizer, tokenizer, ids.to(input_device), score_issue,
                MAX_COMPLETION_TOKENS, **extra_kwargs,
            )
        except Exception as exc:
            consecutive_errors += 1
            error_entry = {
                'instance_id': issue,
                'status': 'error',
                'error': f'{type(exc).__name__}: {exc}',
                'optimizer_steps': 0,
                'rollouts': [],
                'prompt_tokens': ids.shape[-1],
                'prompt_sha256': sha256(prompts[issue].encode()).hexdigest(),
            }
            evidence['groups'].append(error_entry)
            print(json.dumps({'grpo_issue': issue, 'status': 'error', 'error': error_entry['error']}), flush=True)
            if consecutive_errors >= max_consecutive_group_errors:
                final_digest = weight_digest()
                mixed = [row['instance_id'] for row in evidence['groups'] if row.get('optimizer_steps')]
                evidence.update(
                    status='aborted_errors', mixed_issues=mixed,
                    adapter_final_sha256=final_digest, wall_seconds=time.monotonic() - started,
                )
                atomic_write_json(evidence_path, evidence)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise
            atomic_write_json(evidence_path, evidence)
        else:
            consecutive_errors = 0
            group.update(instance_id=issue, status='ok', prompt_tokens=ids.shape[-1],
                         prompt_sha256=sha256(prompts[issue].encode()).hexdigest())
            evidence['groups'].append(group)
            result = output / issue
            result.mkdir(exist_ok=resume)
            for index, candidate in enumerate(candidates, 1):
                (result / f'proposal-{index}.txt').write_text(candidate, encoding='utf-8')
            if group.get('optimizer_steps'):
                model.save_pretrained(checkpoint_adapter_dir, safe_serialization=True)
            atomic_write_json(evidence_path, evidence)
            print(json.dumps({'grpo_issue': issue, 'rewards': [row['reward'] for row in group['rollouts']],
                              'optimizer_steps': group['optimizer_steps']}), flush=True)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    final_digest = weight_digest()
    mixed = [row['instance_id'] for row in evidence['groups'] if row['optimizer_steps']]
    evidence.update(
        status='insufficient_verified_signal', mixed_issues=mixed,
        adapter_final_sha256=final_digest, wall_seconds=time.monotonic() - started,
    )
    if len(mixed) >= min_mixed_issues and final_digest != evidence['adapter_initial_sha256']:
        destination = output / 'adapter'
        model.save_pretrained(destination, safe_serialization=True)
        with (destination / 'adapter_model.safetensors').open('rb') as weights:
            evidence['exported_adapter_sha256'] = file_digest(weights, 'sha256').hexdigest()
        evidence['status'] = 'trained'
    atomic_write_json(evidence_path, evidence)
    return evidence
