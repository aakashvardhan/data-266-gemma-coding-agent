"""Build a matched screening notebook using a verified, trained GRPO adapter."""

import argparse
import ast
from hashlib import file_digest, sha256
import json
from pathlib import Path

from build_control import build as build_control, replace_once
from build_grpo_reward import ADMISSION, MANIFEST, MODEL_REFERENCE, checked_reward_controls
from grpo_pilot import MIN_MIXED_ISSUES

ADAPTER = 'grpo_lora'
AGENT_ADAPTER_SETTING = f'\nadapter: {ADAPTER}\n'
MODEL = 'google/gemma-4-31b-it-qat-w4a16-ct'
SMOKE_TASK = 'rich_4077'
PILOT_OWNER = 'aakashv100'
PILOT_SLUG = 'gemma-verifier-grpo-pilot'
SUBMISSION_FILES = (
    'agent.yaml', 'configs/sampling.yaml', 'eval_config.yaml', 'prompts/analyzer.md',
    'prompts/system.md', 'sub_agents/code_analyzer.yaml',
    f'adapters/{ADAPTER}/adapter_config.json', f'adapters/{ADAPTER}/adapter_model.safetensors',
)


def admitted_prompts(training_results, controls):
    provenance = json.loads((training_results / 'grpo-pilot-provenance.json').read_bytes())
    if controls is None:
        readiness = json.loads(Path(__file__).with_name('grpo-pilot-readiness.json').read_bytes())
        rows = [row for row in readiness['reward_rows'] if row.get('prompt_sha256') and row['reference']['reward'] == 1]
        receipt = {'run': readiness['reward_smoke'], 'results_sha256': readiness['reward_rows_sha256']}
    else:
        admission = json.loads(ADMISSION.read_bytes())
        if admission['manifest_sha256'] != sha256(MANIFEST.read_bytes()).hexdigest():
            raise ValueError('The GRPO admission record does not match the training manifest')
        rows, receipt = checked_reward_controls(controls, admission['admitted_tasks'])
    if any(provenance.get(key) != value for key, value in receipt.items()):
        raise ValueError('The training output does not match the pinned CPU reward controls')
    return {row['instance_id']: row['prompt_sha256'] for row in rows}, receipt


def adapter_evidence(training, controls=None, *, strict_prompt_match=False):
    terminal = json.loads((training / 'terminal.json').read_bytes())
    if (terminal['status'] != 'COMPLETE' or terminal['private'] is not True
            or terminal['internet'] is not False or len(terminal['output_ids']) != 1
            or not isinstance(terminal['version'], int) or terminal['version'] < 1
            or 'gemma-4-developer-agent' not in terminal['competition_sources']):
        raise ValueError('A completed private pilot with one pinned output is required')
    admitted, receipt = admitted_prompts(training / 'results', controls)
    result = training / 'results' / 'training'
    summary = json.loads((result / 'grpo-training.json').read_bytes())
    groups = summary['groups']
    if (summary['status'] != 'trained' or summary['model_reference'] != MODEL_REFERENCE
            or summary['adapter_initial_sha256'] == summary['adapter_final_sha256']
            or [row['instance_id'] for row in groups] != list(admitted)):
        raise ValueError('The training result did not export an updated adapter for the frozen pilot')
    mixed = []
    for group in groups:
        issue = group['instance_id']
        values = [row['reward'] for row in group['rollouts']]
        prompt_hash = group.get('prompt_sha256', '')
        prompt_ok = (prompt_hash == admitted[issue]) if strict_prompt_match else bool(
            isinstance(prompt_hash, str) and len(prompt_hash) == 64
        )
        if not prompt_ok or len(values) < 2:
            raise ValueError(f'{issue}: missing frozen prompt or fresh rollout evidence')
        if group['optimizer_steps']:
            valid_mixed = (
                None not in values
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0
                        for v in values)
                and (max(values) - min(values)) > 1e-8
            )
            if not valid_mixed:
                raise ValueError(f'{issue}: optimizer updated on a group without verified mixed rewards')
            mixed.append(issue)
    if len(mixed) < MIN_MIXED_ISSUES or mixed != summary['mixed_issues']:
        raise ValueError('Insufficient verified mixed groups')
    paths = result / 'adapter'
    raw = (paths / 'adapter_config.json').read_bytes()
    config = json.loads(raw)
    values = {'r': 4, 'lora_alpha': 8, 'lora_dropout': 0, 'bias': 'none',
              'peft_type': 'LORA', 'task_type': 'CAUSAL_LM'}
    if any(config.get(key) != value for key, value in values.items()):
        raise ValueError('Adapter metadata differs from the reviewed LoRA recipe')
    targets = {f'model.language_model.layers.{layer}.self_attn.{projection}'
               for layer in range(60) for projection in ('q_proj', 'o_proj')}
    if set(config['target_modules']) != targets:
        raise ValueError('The trained adapter does not use the language-only targets')
    weights = paths / 'adapter_model.safetensors'
    with weights.open('rb') as handle:
        digest = file_digest(handle, 'sha256').hexdigest()
    if digest != summary['exported_adapter_sha256']:
        raise ValueError('Adapter weights differ from the training output digest')
    with weights.open('rb') as handle:
        length = int.from_bytes(handle.read(8), 'little')
        if not 0 < length <= 1024 * 1024:
            raise ValueError('Invalid adapter safetensors header')
        header = json.loads(handle.read(length))
    expected_keys = {f'base_model.model.{target}.lora_{side}.weight'
                     for target in targets for side in ('A', 'B')}
    if set(header) - {'__metadata__'} != expected_keys:
        raise ValueError('The saved adapter tensor inventory differs from the language-only targets')
    if any(len(header[key]['shape']) != 2 or header[key]['shape'][int('.lora_B.' in key)] != 4
           for key in expected_keys):
        raise ValueError('The saved adapter tensors differ from the recorded rank')
    # Match the starter's inference metadata while preserving every trained tensor byte.
    serve = values | {'target_modules': ['q_proj', 'o_proj'], 'inference_mode': True,
                      'base_model_name_or_path': MODEL}
    return {
        'ref': f'{PILOT_OWNER}/{PILOT_SLUG}/{terminal["version"]}',
        'output_id': terminal['output_ids'][0], 'weights_sha256': digest,
        'training_config_sha256': sha256(raw).hexdigest(),
        'reward_controls_sha256': receipt['results_sha256'],
        'serving_config': serve, 'mixed_issues': mixed,
    }


def build(destination, inputs_ref, inputs_sha, training, *, pilot_controls=None, smoke=False):
    evidence = adapter_evidence(training, pilot_controls)
    build_control(destination, inputs_ref, inputs_sha)
    old = destination / 'gemma-verifier-screening-control.ipynb'
    notebook = json.loads(old.read_bytes())

    def update(index, code):
        ast.parse(code)
        notebook['cells'][index]['source'] = code.splitlines(keepends=True)

    config = ''.join(notebook['cells'][5]['source'])
    install = f"""import shutil
from adk_submission import validate_directory
from swegemma.config import build_submission_limits

grpo_mount = next(path for path in (
    Path('/kaggle/input/notebooks/{PILOT_OWNER}/{PILOT_SLUG}'),
    Path('/kaggle/input/{PILOT_SLUG}'),
) if (path / 'results/training/adapter').is_dir())
trained = grpo_mount / 'results/training/adapter'
weights = trained / 'adapter_model.safetensors'
assert hashlib.sha256(weights.read_bytes()).hexdigest() == {evidence['weights_sha256']!r}
assert hashlib.sha256((trained / 'adapter_config.json').read_bytes()).hexdigest() == {evidence['training_config_sha256']!r}
candidate = AGENT_DIR / 'adapters' / {ADAPTER!r}
candidate.mkdir(parents=True)
shutil.copyfile(weights, candidate / weights.name)
(candidate / 'adapter_config.json').write_text(json.dumps({evidence['serving_config']!r}) + '\\n')
with (AGENT_DIR / 'agent.yaml').open('a', encoding='utf-8') as main_config:
    main_config.write({AGENT_ADAPTER_SETTING!r})
limits, _ = build_submission_limits()
validate_directory(AGENT_DIR, limits=limits)
"""
    config = replace_once(config, "shutil.rmtree(AGENT_DIR / 'adapters')\n",
                          "shutil.rmtree(AGENT_DIR / 'adapters')\n" + install)
    config = replace_once(config, "    'model': MODEL_NAME,\n",
                          f"    'model': MODEL_NAME,\n    'grpo_adapter': {evidence!r},\n")
    archive = f"""from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

files = {SUBMISSION_FILES!r}
assert {{path.relative_to(AGENT_DIR).as_posix() for path in AGENT_DIR.rglob('*')
         if path.is_file()}} == set(files)
submission_path = WORKING_DIR / 'submission.zip'
with ZipFile(submission_path, 'w') as archive:
    for name in files:
        source = AGENT_DIR / name
        assert not source.is_symlink()
        entry = ZipInfo(name)
        entry.create_system = 3
        entry.external_attr = 0o100644 << 16
        archive.writestr(entry, source.read_bytes(), compress_type=ZIP_DEFLATED)
effective['submission_sha256'] = hashlib.sha256(submission_path.read_bytes()).hexdigest()
"""
    config = replace_once(config, "(RESULTS / 'effective_config.json').write_text", archive +
                          "\n(RESULTS / 'effective_config.json').write_text")
    if smoke:
        config += f"\nSAMPLE_TASKS = [task for task in SAMPLE_TASKS if task.instance_id == {SMOKE_TASK!r}]\n"
        config += "assert len(SAMPLE_TASKS) == 1\n"
    update(5, config)
    server = replace_once(''.join(notebook['cells'][10]['source']), 'assert not adapter_map',
                          f'assert set(adapter_map) == {{{ADAPTER!r}}}')
    server += f"""
# Use a fixed, public prompt to verify that the registered adapter changes scores.
import requests

endpoint = server_instance.base_url
headers = {{'Authorization': 'Bearer ' + INFERENCE_API_KEY}}
available = requests.get(endpoint + '/models', headers=headers, timeout=30)
available.raise_for_status()
ids = {{row['id'] for row in available.json()['data']}}
assert {ADAPTER!r} in ids and len(ids) == 2, ids
base_id, = ids - {{{ADAPTER!r}}}

def token_scores(name):
    response = requests.post(endpoint + '/completions', headers=headers, timeout=90, json={{
        'model': name, 'prompt': 'def clamp(value, lower, upper):\\n    ',
        'max_tokens': 1, 'temperature': 0, 'logprobs': 5,
    }})
    response.raise_for_status()
    return response.json()['choices'][0]['logprobs']['top_logprobs'][0]

base_scores, adapted_scores = token_scores(base_id), token_scores({ADAPTER!r})
shared = base_scores.keys() & adapted_scores.keys()
delta = max((abs(base_scores[token] - adapted_scores[token]) for token in shared), default=0.0)
changed = base_scores.keys() != adapted_scores.keys() or delta > 1e-5
(RESULTS / 'grpo-adapter-probe.json').write_text(json.dumps({{
    'weights_sha256': {evidence['weights_sha256']!r}, 'changed': changed,
    'max_shared_logprob_delta': delta, 'shared_top_tokens': len(shared),
}}, indent=2) + '\\n')
assert changed, 'The registered GRPO adapter did not change the measured token scores'
"""
    update(10, server)
    slug = 'gemma-verifier-grpo-adapter-smoke' if smoke else 'gemma-verifier-grpo-screening'
    path = destination / f'{slug}.ipynb'
    path.write_text(json.dumps(notebook, indent=1) + '\n')
    metadata_path = destination / 'kernel-metadata.json'
    metadata = json.loads(metadata_path.read_bytes())
    metadata.update(id=f'{PILOT_OWNER}/{slug}', title=slug.replace('-', ' ').title(), code_file=path.name)
    metadata['kernel_sources'].append(evidence['ref'])
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    old.unlink()
    return sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('inputs_ref')
    parser.add_argument('inputs_sha')
    parser.add_argument('training', type=Path)
    parser.add_argument('--pilot-controls', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    print(build(args.destination, args.inputs_ref, args.inputs_sha, args.training,
                pilot_controls=args.pilot_controls, smoke=args.smoke))
