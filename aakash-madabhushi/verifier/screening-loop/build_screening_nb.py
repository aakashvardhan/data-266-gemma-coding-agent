"""Wrap any validated v3/v4/v5 submission.zip into a Kaggle 4xL4 24-task Screening notebook."""

from __future__ import annotations

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

try:
    from build_control import build as build_control, replace_once
    from build_submission_v3 import validate_submission_v3
    from build_submission_v4 import validate_submission_v4
    from build_submission_v5 import validate_submission_v5
except ImportError:  # pragma: no cover
    from .build_control import build as build_control, replace_once  # type: ignore[no-redef]
    from .build_submission_v3 import validate_submission_v3  # type: ignore[no-redef]
    from .build_submission_v4 import validate_submission_v4  # type: ignore[no-redef]
    from .build_submission_v5 import validate_submission_v5  # type: ignore[no-redef]


OWNER = 'aakashv100'
SCREENING_INPUTS_REF = 'aakashv100/gemma-verifier-screening-inputs/1'
SCREENING_INPUTS_SHA = '79701f54049e66fa787c72cbcf394ec947083684424d7207ff2e99c8de296bb0'
SCREENING_BENCHMARK = {
    'rich_3675': 'edc6b0a39b6df1c0e26d409bb5c5eda7149b2de6',
    'rich_3043': '8a616de8e25db3c93abaaa220c493d80878de69d',
    'fastapi_14266': '2cf04ee30db9df2db04a5b1e0d2c625dfbf1a211',
    'fastapi_12942': '27c0f7e75fc0ce26ca75295d455eb36f0ca033d3',
    'fastapi_14953': 'd2c17b603d2f986d5f3800d3bf24acba8e1f485b',
    'fastapi_14609': '1b3bea8b6be2220cc1544653ea785d2134fcb35b',
    'rich_3468': 'ae15db600976a7999d21653002f338d0761b180c',
    'rich_3130': '720800e6930d85ad027b1e9bd0cbb96b5e994ce3',
    'fastapi_15745': '016ab760faba1813ba235d5582a014a58bd2f417',
    'fastapi_15280': '6ee87478d821171139264cd9cd17cbd2232934ce',
    'rich_4077': '58ac15120fe254886c10d6253667733c83604cb4',
    'rich_4076': '9cb198944f8184df92217efc8b20d3fffa4b4fa0',
    'rich_2725': '577def22dd83b999c5937cb2bf2ed49600943325',
    'rich_3953': '1d402e0c59f8765e420a5a4440eb2fca7465d1ae',
    'rich_3782': '3b70db5a2997de191f7db3e422dbe4da35ca1c95',
    'fastapi_13537': '3b4b5ab8c819dce27fbaf0aa0a9c74b7f3255ec0',
    'fastapi_11355': '811fa898752e7f5697733a2958ff79ad8dfb5276',
    'fastapi_13207': '5126e099bdda51f261fd5a101b5f914991d31897',
    'fastapi_14605': '6b53786f626db95a42fd0f66afd360bab161f4b1',
    'fastapi_14186': '6e49dc029541aaa896fa63c47647ccd3f066df67',
    'fastapi_14794': '464c359bb03f7ba72330198cc9f44df36194837d',
    'requests_7309': '7407309c8a8a73aa2f4337184025d440bbedab7a',
    'requests_6589': '7a13c041dbef42f9f3feb14110f02626f6892e9a',
    'httpx_3672': '4acf5c2c37714cc63b5cf71b3e284fca83c90311',
}


def detect_and_validate_submission(submission_zip: Path) -> tuple[str, dict]:
    """Detect submission architecture version (v3/v4/v5) and validate strictly."""
    with ZipFile(submission_zip) as zf:
        names = set(zf.namelist())
    if 'sub_agents/code_analyzer.yaml' in names:
        return 'v3-sequential-verify-repair', validate_submission_v3(submission_zip)
    if 'sub_agents/auditor_repair.yaml' in names:
        return 'v5-mandatory-auditor-repair', validate_submission_v5(submission_zip)
    return 'v4-sequential-verify-repair', validate_submission_v4(submission_zip)


def build_screening_notebook(
    submission_zip: Path,
    destination: Path,
    *,
    slug: str,
    adapter_dataset_ref: str | None = None,
    adapter_weights_sha256: str | None = None,
) -> str:
    """Wrap a validated v3/v4/v5 submission.zip into a Kaggle 4xL4 Screening-24 notebook."""
    submission_zip = Path(submission_zip)
    version_tag, summary = detect_and_validate_submission(submission_zip)
    destination = Path(destination)
    build_control(destination, SCREENING_INPUTS_REF, SCREENING_INPUTS_SHA)
    old = destination / 'gemma-verifier-screening-control.ipynb'
    notebook = json.loads(old.read_bytes())

    def update(idx: int, code: str) -> None:
        ast.parse(code)
        notebook['cells'][idx]['source'] = code.splitlines(keepends=True)

    embedded_files: dict[str, str] = {}
    has_adapter = False
    with ZipFile(submission_zip) as zf:
        for name in sorted(zf.namelist()):
            if name.endswith('/'):
                continue
            if name.endswith('.safetensors'):
                has_adapter = True
                continue
            embedded_files[name] = base64.b64encode(zf.read(name)).decode('ascii')

    adapters = list(summary.get('adapters') or [])
    if has_adapter:
        if not adapter_dataset_ref or not adapter_weights_sha256:
            raise ValueError('LoRA submission requires --adapter-dataset-ref and --adapter-weights-sha256')
        if len(adapters) != 1:
            raise ValueError(f'Expected exactly 1 declared adapter for LoRA screening, got {adapters!r}')

    adapter_mount_code = ''
    if has_adapter:
        adapter_name = adapters[0]
        owner_d, slug_d = adapter_dataset_ref.split('/')[:2]
        adapter_mount_code = f"""
weights_src = next(
    cand
    for root in (
        Path('/kaggle/input/datasets/{owner_d}/{slug_d}'),
        Path('/kaggle/input/notebooks/{owner_d}/{slug_d}'),
        Path('/kaggle/input/{slug_d}'),
    )
    if root.exists()
    for cand in sorted(root.rglob('adapter_model.safetensors'))
    if cand.is_file()
)
assert hashlib.sha256(weights_src.read_bytes()).hexdigest() == {adapter_weights_sha256!r}
weights_dst = AGENT_DIR / 'adapters/{adapter_name}/adapter_model.safetensors'
weights_dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(weights_src, weights_dst)
"""

    eval_cfg = summary['evaluation']
    benchmark_dict = dict(SCREENING_BENCHMARK)
    cell5_replacement = f"""import base64, hashlib, json, shutil, yaml
from adk_submission import validate_directory
from swegemma.config import build_submission_limits

BENCHMARK = {json.dumps(benchmark_dict, indent=4)}
RUN_IDS = tuple(BENCHMARK)
tasks_by_id = {{task.instance_id: task for task in tasks}}
assert tuple(tasks_by_id) == RUN_IDS
assert all(tasks_by_id[i].base_commit == s for i, s in BENCHMARK.items())
SAMPLE_TASKS = [tasks_by_id[i] for i in RUN_IDS]

# Replace AGENT_DIR with exact validated submission contents.
shutil.rmtree(AGENT_DIR)
AGENT_DIR.mkdir(parents=True, exist_ok=True)
for rel_path, b64_payload in {embedded_files!r}.items():
    out_p = AGENT_DIR / rel_path
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(base64.b64decode(b64_payload))
{adapter_mount_code}
limits, _ = build_submission_limits()
validate_directory(AGENT_DIR, limits=limits)

RESULTS = WORKING_DIR / 'results'
RESULTS.mkdir(parents=True, exist_ok=True)
override = yaml.safe_load((AGENT_DIR / 'eval_config.yaml').read_text(encoding='utf-8'))
raw_sampling = yaml.safe_load((AGENT_DIR / 'configs/sampling.yaml').read_text(encoding='utf-8'))
raw_sampling_repair = yaml.safe_load((AGENT_DIR / 'configs/sampling_repair.yaml').read_text(encoding='utf-8'))
effective = {{
    'model': MODEL_NAME,
    'version': {version_tag!r},
    'submission_zip_sha256': {summary['sha256']!r},
    'lora_enabled': {bool(has_adapter)!r},
    'adapters': {adapters!r},
    'adapter_weights_sha256': {adapter_weights_sha256!r},
    'generation_inputs_sha256': {SCREENING_INPUTS_SHA!r},
    'generation_inputs_ref': {SCREENING_INPUTS_REF!r},
    'evaluation': {{**override['evaluation'], 'verification_timeout_seconds': 300}},
    'sampling': raw_sampling,
    'sampling_repair': raw_sampling_repair,
    'verbose': True,
    'benchmark': BENCHMARK,
    'run_order': RUN_IDS,
}}
(RESULTS / 'effective_config.json').write_text(json.dumps(effective, indent=2) + '\\n')
print(json.dumps(effective, indent=2), flush=True)
"""
    update(5, cell5_replacement)

    cell4 = ''.join(notebook['cells'][4]['source'])
    cell4 = replace_once(
        cell4,
        'manager = JailedSubprocessManager(runtime_dir)',
        f"manager = JailedSubprocessManager(runtime_dir, timeout_seconds={eval_cfg['timeout_seconds']})",
    )
    update(4, cell4)

    if has_adapter:
        expected_set = repr(set(adapters))
        cell10 = replace_once(
            ''.join(notebook['cells'][10]['source']),
            'assert not adapter_map',
            f'assert set(adapter_map) == {expected_set}',
        )
        update(10, cell10)

    out_nb = destination / f'{slug}.ipynb'
    out_nb.write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8')
    old.unlink()
    meta_path = destination / 'kernel-metadata.json'
    meta = json.loads(meta_path.read_bytes())
    meta.update(id=f'{OWNER}/{slug}', title=slug.replace('-', ' ').title(), code_file=out_nb.name)
    if has_adapter and adapter_dataset_ref and adapter_dataset_ref not in meta['dataset_sources']:
        meta['dataset_sources'].append(adapter_dataset_ref)
    meta_path.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    return sha256(out_nb.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('submission_zip', type=Path)
    ap.add_argument('destination', type=Path)
    ap.add_argument('--slug', required=True)
    ap.add_argument('--adapter-dataset-ref')
    ap.add_argument('--adapter-weights-sha256')
    args = ap.parse_args(argv)
    print(build_screening_notebook(
        args.submission_zip, args.destination, slug=args.slug,
        adapter_dataset_ref=args.adapter_dataset_ref,
        adapter_weights_sha256=args.adapter_weights_sha256,
    ))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
