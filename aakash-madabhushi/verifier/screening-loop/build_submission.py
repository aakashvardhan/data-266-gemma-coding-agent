"""Build and validate Kaggle submission archives (baseline, optimized, or GRPO LoRA)."""

import argparse
import ast
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from build_control import BENCHMARK, SEED, build as build_control, replace_once


ARCHIVE_SHA256 = 'a769516d0979fece58c82764ad30250c043f7fae4749007752d4be2aea9c6747'
INPUTS_REF = 'aakashv100/gemma-verifier-screening-inputs/1'
INPUTS_SHA256 = '79701f54049e66fa787c72cbcf394ec947083684424d7207ff2e99c8de296bb0'
PACKAGE_SLUG = 'gemma-verifier-final-submission'
SMOKE_SLUG = 'gemma-verifier-submission-smoke'
SMOKE_TASK = 'rich_4077'
ADAPTER_NAME = 'grpo_lora'
SERVING_MODEL_ID = 'google/gemma-4-31b-it-qat-w4a16-ct'
ALLOWED_MODELS = frozenset({
    'gemma-4-31b-it-qat-w4a16-ct',
    'gemma-4-12b-it-qat-w4a16-ct',
    'gemma-4-e4b-it-qat-w4a16-ct',
    'gemma-4-e2b-it-qat-w4a16-ct',
})
ALLOWED_EXTENSIONS = frozenset({'.yaml', '.yml', '.md', '.json', '.safetensors', '.txt'})
MAX_SUBMISSION_BYTES = 500 * 1024 * 1024
FILES = (
    'agent.yaml', 'configs/sampling.yaml', 'eval_config.yaml', 'prompts/analyzer.md',
    'prompts/system.md', 'sub_agents/code_analyzer.yaml',
)
EVALUATION = {
    'timeout_seconds': 60, 'max_tool_calls': 20, 'max_time_minutes': 3, 'max_turns': 50,
}

# Evidence-grounded prompt addendum targeting the two dominant screening failures:
# 11/24 empty diffs (9 timeouts) and 5/24 patches left unsubmitted at the 3-minute deadline.
OPTIMIZED_PROMPT_ADDENDUM = """
## Time & Context Discipline (Critical)
- **Make your first source edit by tool call 6** once you locate the failing symbol or file. Do not keep reading additional files after you have a concrete hypothesis.
- **Avoid giant file dumps**: read focused line ranges around the target symbol rather than whole multi-thousand-line files so the conversation stays well inside the 32K context window.
- **Verify once and submit immediately**: run one targeted pytest/unittest command on the modified behavior. If it passes—or if you are past tool call 14 with a clean source edit—call `submit_patch` immediately instead of letting the 3-minute session timeout discard your final check.
"""


def _serving_adapter_config(raw_config):
    """Normalize a PEFT training adapter_config.json into Kaggle vLLM serving format."""
    config = json.loads(raw_config)
    return {
        'r': int(config['r']),
        'lora_alpha': int(config['lora_alpha']),
        'lora_dropout': float(config.get('lora_dropout', 0.0)),
        'bias': config.get('bias', 'none'),
        'peft_type': config.get('peft_type', 'LORA'),
        'task_type': config.get('task_type', 'CAUSAL_LM'),
        'target_modules': ['q_proj', 'o_proj'],
        'inference_mode': True,
        'base_model_name_or_path': SERVING_MODEL_ID,
    }


def _validate_safetensors_bytes(raw_bytes):
    if len(raw_bytes) < 16:
        raise ValueError('adapter_model.safetensors is too small to be valid')
    header_len = int.from_bytes(raw_bytes[:8], 'little')
    if not (0 < header_len <= 4 * 1024 * 1024) or 8 + header_len > len(raw_bytes):
        raise ValueError('Invalid safetensors header length')
    header = json.loads(raw_bytes[8:8 + header_len].decode('utf-8'))
    tensors = {k: v for k, v in header.items() if k != '__metadata__'}
    if not tensors:
        raise ValueError('adapter_model.safetensors contains zero tensors')
    return len(tensors)


def validate_submission(zip_path):
    """Verify a submission.zip matches Kaggle Gemma 4 Developer Agent format and limits."""
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        raise ValueError(f'Submission archive not found: {zip_path}')
    payload = zip_path.read_bytes()
    if len(payload) > MAX_SUBMISSION_BYTES:
        raise ValueError('Submission archive exceeds 500 MiB size limit')

    with ZipFile(BytesIO(payload)) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f'Corrupt zip member: {bad}')
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate entries in submission.zip')
        uncompressed = 0
        for info in archive.infolist():
            name = info.filename
            if name.startswith('/') or '..' in Path(name).parts:
                raise ValueError(f'Unsafe archive path: {name}')
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f'Symlinks are not permitted: {name}')
            if not name.endswith('/'):
                ext = Path(name).suffix.lower()
                if ext not in ALLOWED_EXTENSIONS:
                    raise ValueError(f'Disallowed file extension in submission.zip: {name}')
                uncompressed += info.file_size
        if uncompressed > MAX_SUBMISSION_BYTES:
            raise ValueError('Uncompressed submission exceeds 500 MiB size limit')

        for required in FILES:
            if required not in names:
                raise ValueError(f'Missing required submission file: {required}')

        agent_text = archive.read('agent.yaml').decode('utf-8')
        analyzer_text = archive.read('sub_agents/code_analyzer.yaml').decode('utf-8')
        sampling_text = archive.read('configs/sampling.yaml').decode('utf-8')
        eval_text = archive.read('eval_config.yaml').decode('utf-8')

        model_match = re.search(r'^model:\s*(\S+)\s*$', agent_text, re.MULTILINE)
        if not model_match or model_match.group(1) not in ALLOWED_MODELS:
            raise ValueError('agent.yaml must declare an allowed Gemma 4 competition model')
        model_name = model_match.group(1)

        # Check adapter consistency
        declared_adapters = re.findall(r'^adapter:\s*(\S+)\s*$', agent_text, re.MULTILINE)
        declared_adapters += re.findall(r'^adapter:\s*(\S+)\s*$', analyzer_text, re.MULTILINE)
        adapter_entries = [n for n in names if n.startswith('adapters/') and not n.endswith('/')]
        tensor_count = 0
        if declared_adapters:
            for name in declared_adapters:
                cfg_path = f'adapters/{name}/adapter_config.json'
                wt_path = f'adapters/{name}/adapter_model.safetensors'
                if cfg_path not in names or wt_path not in names:
                    raise ValueError(f'Declared adapter {name!r} is missing config or safetensors weights')
                cfg = json.loads(archive.read(cfg_path).decode('utf-8'))
                if cfg.get('peft_type') != 'LORA' or cfg.get('inference_mode') is not True:
                    raise ValueError(f'Invalid serving adapter_config.json for {name!r}')
                tensor_count += _validate_safetensors_bytes(archive.read(wt_path))
        elif adapter_entries:
            raise ValueError(f'Undeclared adapter files present in submission.zip: {adapter_entries}')

        # Parse eval_config.yaml and sampling.yaml key fields
        eval_values = {
            k: int(v) for k, v in re.findall(r'^\s+(timeout_seconds|max_tool_calls|max_time_minutes|max_turns):\s*(\d+)\s*$', eval_text, re.MULTILINE)
        }
        if set(eval_values) != set(EVALUATION):
            raise ValueError(f'eval_config.yaml missing required keys: {sorted(set(EVALUATION) - set(eval_values))}')
        if eval_values['max_time_minutes'] <= 0 or eval_values['max_tool_calls'] <= 0:
            raise ValueError('eval_config.yaml limits must be positive')

        max_out_match = re.search(r'^max_output_tokens:\s*(\d+)\s*$', sampling_text, re.MULTILINE)
        think_match = re.search(r'^\s+thinking_budget:\s*(\d+)\s*$', sampling_text, re.MULTILINE)
        if not max_out_match:
            raise ValueError('configs/sampling.yaml missing max_output_tokens')
        max_out = int(max_out_match.group(1))
        think = int(think_match.group(1)) if think_match else 0
        if max_out > 16384 or think >= max_out:
            raise ValueError(f'Invalid sampling token budgets: max_output_tokens={max_out}, thinking_budget={think}')

    return {
        'path': str(zip_path),
        'sha256': sha256(payload).hexdigest(),
        'size_bytes': len(payload),
        'uncompressed_bytes': uncompressed,
        'files': sorted(names),
        'model': model_name,
        'adapters': declared_adapters,
        'adapter_tensors': tensor_count,
        'evaluation': eval_values,
        'max_output_tokens': max_out,
        'thinking_budget': think,
    }


def package(
    archive,
    destination,
    *,
    variant='baseline',
    adapter_dir=None,
    slug=None,
    title=None,
    public=False,
):
    """Build submission.zip and a self-contained Kaggle submission notebook."""
    if variant not in {'baseline', 'optimized'}:
        raise ValueError(f'Unknown submission variant: {variant!r}')
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE_SHA256:
        raise ValueError('Team baseline archive checksum changed')
    with ZipFile(BytesIO(raw)) as outer:
        member, = (n for n in outer.namelist() if n.endswith('/submission.zip'))
        with ZipFile(BytesIO(outer.read(member))) as original:
            files = {name: original.read(name) for name in FILES}

    for name in ('agent.yaml', 'sub_agents/code_analyzer.yaml'):
        files[name], count = re.subn(rb'^adapter:[^\n]*\n', b'', files[name], flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f'Unexpected adapter declaration in {name}')

    sampling = files['configs/sampling.yaml'].decode('utf-8')
    if variant == 'optimized':
        # Reduce reserved output tokens from 16384 -> 8192 (+8192 input context headroom on 32K vLLM)
        # and thinking budget 4096 -> 2048 to cut per-turn latency on 3-minute sessions.
        sampling = re.sub(r'^max_output_tokens:\s*\d+', 'max_output_tokens: 8192', sampling, count=1, flags=re.MULTILINE)
        sampling = re.sub(r'^(\s+thinking_budget:\s*)\d+', r'\g<1>2048', sampling, count=1, flags=re.MULTILINE)
        files['prompts/system.md'] = (
            files['prompts/system.md'].decode('utf-8').rstrip() + '\n' + OPTIMIZED_PROMPT_ADDENDUM
        ).encode('utf-8')
    files['configs/sampling.yaml'] = (sampling.rstrip('\n') + f'\nseed: {SEED}\n').encode('utf-8')
    files['eval_config.yaml'] = (
        'evaluation:\n' + ''.join(f'  {key}: {value}\n' for key, value in EVALUATION.items())
    ).encode('utf-8')

    if adapter_dir is not None:
        adapter_dir = Path(adapter_dir)
        cfg_bytes = (adapter_dir / 'adapter_config.json').read_bytes()
        wt_bytes = (adapter_dir / 'adapter_model.safetensors').read_bytes()
        _validate_safetensors_bytes(wt_bytes)
        serving_cfg = json.dumps(_serving_adapter_config(cfg_bytes), indent=2) + '\n'
        files[f'adapters/{ADAPTER_NAME}/adapter_config.json'] = serving_cfg.encode('utf-8')
        files[f'adapters/{ADAPTER_NAME}/adapter_model.safetensors'] = wt_bytes
        files['agent.yaml'] = (
            files['agent.yaml'].decode('utf-8').rstrip('\n') + f'\nadapter: {ADAPTER_NAME}\n'
        ).encode('utf-8')

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / 'submission.zip'
    ordered_names = list(files)
    with ZipFile(output, 'w') as archive_file:
        for name in ordered_names:
            data = files[name]
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive_file.writestr(entry, data, compress_type=ZIP_DEFLATED)

    summary = validate_submission(output)
    payload = output.read_bytes()
    digest = summary['sha256']
    file_hashes = {name: sha256(data).hexdigest() for name, data in files.items()}

    if slug is None:
        if adapter_dir is not None:
            slug = 'gemma-verifier-grpo-submission'
        elif variant == 'optimized':
            slug = 'gemma-verifier-optimized-submission'
        else:
            slug = PACKAGE_SLUG
    if title is None:
        title = slug.replace('-', ' ').title()

    # For large LoRA adapters, copy from mounted dataset/notebook; for lightweight configs, embed directly.
    if len(payload) <= 2 * 1024 * 1024:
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

# Copy the pre-built submission.zip (with LoRA weights) from Kaggle input or working directory.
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
        'nbformat': 4, 'nbformat_minor': 5,
        'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
        'cells': [{'id': 'create-submission', 'cell_type': 'code', 'execution_count': None,
                   'metadata': {}, 'outputs': [], 'source': program.splitlines(keepends=True)}],
    }
    name = f'{slug}.ipynb'
    (destination / name).write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8')
    metadata = json.loads((BENCHMARK / 'kernel-metadata.json').read_bytes())
    metadata.pop('machine_shape', None)
    metadata.update(
        id=f'aakashv100/{slug}',
        title=title,
        code_file=name,
        enable_gpu=False,
        is_private=not public,
        dataset_sources=[],
        model_sources=[],
    )
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    (destination / 'submission-manifest.json').write_text(
        json.dumps(summary | {'variant': variant, 'public': public, 'slug': slug}, indent=2) + '\n',
        encoding='utf-8',
    )
    return digest


def smoke(destination, package_ref, package_sha256):
    if not re.fullmatch(r'aakashv100/[a-z0-9-]+/[1-9][0-9]*', package_ref):
        raise ValueError('Provide a versioned Kaggle package notebook reference')
    if not re.fullmatch(r'[a-f0-9]{64}', package_sha256):
        raise ValueError('Provide the saved submission archive SHA-256')
    package_slug = package_ref.split('/')[1]
    tasks = json.loads((BENCHMARK / 'task-manifest.json').read_bytes())['ordered_tasks']
    task, = (row for row in tasks if row['instance_id'] == SMOKE_TASK)
    build_control(destination, INPUTS_REF, INPUTS_SHA256)
    source = destination / 'gemma-verifier-screening-control.ipynb'
    notebook = json.loads(source.read_bytes())
    cell = ''.join(notebook['cells'][4]['source'])
    cell = replace_once(cell, 'shutil.copytree(SAMPLE_SUBMISSION_SRC, AGENT_DIR)', f"""from io import BytesIO
from zipfile import ZipFile
from hashlib import sha256

package_slug = {package_slug!r}
mounts = (Path('/kaggle/input/notebooks/aakashv100') / package_slug, Path('/kaggle/input') / package_slug)
archive_path = next(path / 'submission.zip' for path in mounts if (path / 'submission.zip').is_file())
payload = archive_path.read_bytes()
assert sha256(payload).hexdigest() == {package_sha256!r}, 'Saved submission archive changed'
with ZipFile(BytesIO(payload)) as archive:
    archive.extractall(AGENT_DIR)
""".rstrip())
    filter_task = f"task_rows = [row for row in task_rows if row['instance_id'] == {SMOKE_TASK!r}]\n"
    cell = replace_once(cell, 'tasks = [Task(**row) for row in task_rows]', filter_task +
                        'tasks = [Task(**row) for row in task_rows]')
    settings = f"""import yaml
from adk_submission import validate_directory
from swegemma.config import build_submission_limits

limits, _ = build_submission_limits()
validate_directory(AGENT_DIR, limits=limits)
evaluation = yaml.safe_load((AGENT_DIR / 'eval_config.yaml').read_bytes())['evaluation']
assert evaluation == {EVALUATION!r}
assert MODEL_NAME == 'gemma-4-31b-it-qat-w4a16-ct'
assert len(tasks) == 1 and (tasks[0].instance_id, tasks[0].repo, tasks[0].base_commit) == {tuple(task[k] for k in ('instance_id', 'repo', 'base_commit'))!r}
SAMPLE_TASKS = tasks
RESULTS = WORKING_DIR / 'results'
RESULTS.mkdir(parents=True, exist_ok=True)
effective = {{
    'model': MODEL_NAME,
    'evaluation': evaluation | {{'verification_timeout_seconds': 300}},
    'sampling': yaml.safe_load((AGENT_DIR / 'configs/sampling.yaml').read_bytes()),
    'lora_enabled': (AGENT_DIR / 'adapters').exists(),
    'submission_ref': {package_ref!r},
    'submission_sha256': {package_sha256!r},
    'generation_inputs_ref': {INPUTS_REF!r},
    'generation_inputs_sha256': {INPUTS_SHA256!r},
    'verbose': True,
}}
(RESULTS / 'effective_config.json').write_text(json.dumps(effective, indent=2) + '\\n')
print(json.dumps(effective, indent=2), flush=True)
"""
    for index, code in ((4, cell), (5, settings)):
        ast.parse(code)
        notebook['cells'][index]['source'] = code.splitlines(keepends=True)
    source.unlink()
    filename = f'{SMOKE_SLUG}.ipynb'
    output = destination / filename
    output.write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8')
    metadata_path = destination / 'kernel-metadata.json'
    metadata = json.loads(metadata_path.read_bytes())
    metadata.update(id=f'aakashv100/{SMOKE_SLUG}', title='Gemma Verifier Submission Smoke', code_file=filename)
    metadata['kernel_sources'].append(package_ref)
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    return sha256(output.read_bytes()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    pack = commands.add_parser('package')
    pack.add_argument('archive', type=Path)
    pack.add_argument('destination', type=Path)
    pack.add_argument('--variant', choices=('baseline', 'optimized'), default='baseline')
    pack.add_argument('--adapter', type=Path, help='Optional trained LoRA adapter directory to bundle')
    pack.add_argument('--slug', help='Override Kaggle notebook slug')
    pack.add_argument('--title', help='Override Kaggle notebook title')
    pack.add_argument('--public', action='store_true', help='Mark generated Kaggle notebook public')
    check = commands.add_parser('smoke')
    check.add_argument('destination', type=Path)
    check.add_argument('package_ref')
    check.add_argument('package_sha256')
    val = commands.add_parser('validate')
    val.add_argument('zip_path', type=Path)
    args = parser.parse_args()
    if args.command == 'package':
        print(package(
            args.archive, args.destination, variant=args.variant,
            adapter_dir=args.adapter, slug=args.slug, title=args.title, public=args.public,
        ))
    elif args.command == 'validate':
        print(json.dumps(validate_submission(args.zip_path), indent=2))
    else:
        print(smoke(args.destination, args.package_ref, args.package_sha256))
