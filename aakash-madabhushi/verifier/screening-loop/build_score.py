"""Build the private CPU scorer from the validated verification replay."""

import argparse
import ast
from hashlib import sha256
import inspect
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
FILES = ROOT / 'rescore-24'
REPLAY_LOCK_SHA = '8823e89be6faf8d073afd32d7e3b7bca870283beafac8f8b9db615b9ba2fff8d'
REPLAY_METRICS_SHA = '387fecb301133dbb4b264754ad3b9034b6ac26d6a8704c3d4cd76cfdf7c1569d'
TASK_KEYS = ('instance_id', 'repo', 'base_commit')


async def score(source, wheel_input):
    from dataclasses import replace
    from adk_submission import ModelRegistry
    from swegemma import EvalConfig, SubprocessManager, load_tasks

    tasks_path = DATA / 'tasks.jsonl'
    if sha256(tasks_path.read_bytes()).hexdigest() != TASK_SOURCE_SHA:
        raise ValueError('Task catalog differs from the frozen benchmark')
    tasks = {t.instance_id: t for t in load_tasks(tasks_path)}
    config = EvalConfig(
        tasks_path=tasks_path, snapshots_dir=DATA / 'snapshots',
        results_dir=OUTPUT, submission_dir=DATA / 'sample_submission',
        models=ModelRegistry(), sandbox='subprocess', wheels_dir=DATA / 'wheels',
        timeout_seconds=60, verification_timeout_seconds=300,
    )
    manager = SubprocessManager(timeout_seconds=60)
    rows = []
    for record in FROZEN:
        issue = record['instance_id']
        task = replace(tasks[issue], patch='', hints_text='')
        assert (task.base_commit, task.repo) == (record['base_commit'], record['repo'])
        candidate = (source / issue / 'a1.diff').read_bytes()
        fingerprint = sha256(candidate).hexdigest() if candidate else None
        if fingerprint != record['patch_sha256']:
            raise ValueError(f'{issue}: mounted candidate differs from the frozen diff')
        if not candidate:
            continue
        rows.append(await run_case(
            manager, config, task, record, 'candidate', candidate, wheel_input,
            DEPENDENCIES.get(task.repo, []),
        ))
        write_json(OUTPUT / 'replay-metrics.json', rows)
    write_json(OUTPUT / 'replay-metrics.json', rows)


def main():
    os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    install_harness()
    owner, slug, _ = GENERATION_REF.split('/')
    source_paths = [
        INPUT / 'notebooks' / owner / slug,
        INPUT / 'datasets' / owner / slug,
        INPUT / slug,
    ]
    source = next(cand for base in source_paths for cand in (base / 'results', base)
                  if (cand / 'generation-metrics.json').is_file())
    if sha256((source / 'generation-metrics.json').read_bytes()).hexdigest() != GENERATION_SHA:
        raise ValueError('Mounted generation metrics differ from the frozen run')
    write_json(OUTPUT / 'replay-provenance.json', {
        'generation_ref': GENERATION_REF,
        'generation_sha256': GENERATION_SHA,
        'protocol_sha256': PROTOCOL_SHA,
    })
    dataset_paths = [INPUT / 'datasets' / 'aakashv100' / INPUT_SLUG, INPUT / INPUT_SLUG]
    staged = next(path for path in dataset_paths if path.is_dir())
    archive = staged / 'replay-inputs.zip'
    with TemporaryDirectory(prefix='screening-wheelhouse-') as directory:
        if archive.is_file():
            if sha256(archive.read_bytes()).hexdigest() != BUNDLE_SHA:
                raise ValueError('Private wheel bundle differs from the audited CPU replay')
            with ZipFile(archive) as bundle:
                for name in TEST_WHEELS:
                    bundle.extract('wheels/' + name, directory)
            staged = Path(directory)
        wheels = staged / 'wheels'
        for name, digest in TEST_WHEELS.items():
            if sha256((wheels / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Unexpected test wheel {name}')
        asyncio.run(score(source, wheels))


def build(generation, kernel_ref, destination, *, source_type='kernel', score_slug='gemma-verifier-screening-score'):
    if source_type not in ('kernel', 'dataset'):
        raise ValueError("source_type must be 'kernel' or 'dataset'")
    if source_type == 'kernel':
        if not re.fullmatch(r'[a-z0-9_-]+/[a-z0-9_-]+/[1-9][0-9]*', kernel_ref):
            raise ValueError('Provide the exact owner, notebook slug and version')
    else:
        if not re.fullmatch(r'[a-z0-9_-]+/[a-z0-9_-]+(/[1-9][0-9]*)?', kernel_ref):
            raise ValueError('Provide owner/dataset-slug (optional /version) for dataset source')
    lock_bytes = (FILES / 'replay-lock.json').read_bytes()
    base_bytes = (FILES / 'evidence/v2-full/results/replay-metrics.json').read_bytes()
    if sha256(lock_bytes).hexdigest() != REPLAY_LOCK_SHA or sha256(base_bytes).hexdigest() != REPLAY_METRICS_SHA:
        raise ValueError('Verification lock or clean checkout evidence differs from the audited CPU replay')
    lock = json.loads(lock_bytes)
    manifest = json.loads((ROOT / 'benchmark-24/task-manifest.json').read_bytes())
    if [{key: task[key] for key in TASK_KEYS} for task in lock['ordered_tasks']] != manifest['ordered_tasks']:
        raise ValueError('Verification lock and screening manifest describe different tasks or order')
    base = json.loads(base_bytes)
    base_heads = {r['instance_id']: r['snapshot_head'] for r in base if r['arm'] == 'empty'}
    metrics = (generation / 'generation-metrics.json').read_bytes()
    rows = json.loads(metrics)
    if len(rows) != len(lock['ordered_tasks']):
        raise ValueError('Generation did not complete the frozen screening set')
    frozen = []
    for task, row in zip(lock['ordered_tasks'], rows, strict=True):
        if any(row[key] != task[key] for key in TASK_KEYS):
            raise ValueError('Generation task ID, repository or checkout is out of order')
        diff = (generation / row['instance_id'] / 'a1.diff').read_bytes()
        digest = sha256(diff).hexdigest() if diff else None
        if row['patch_sha256'] != digest:
            raise ValueError(f"Unexpected diff hash for {row['instance_id']}")
        frozen.append({
            'instance_id': row['instance_id'], 'repo': row['repo'],
            'base_commit': row['base_commit'], 'patch_sha256': digest,
            'original_replay_head': base_heads[row['instance_id']],
        })
    inherited = (FILES / 'replay.py').read_text()
    preamble = inherited.split('def unpack_inputs(', 1)[0]
    preamble = '\n'.join(line for line in preamble.splitlines()
                         if not line.startswith(('LOCK_SHA =', 'SMOKE_')))
    runner = inherited[inherited.index('def install_harness('):inherited.index('async def replay(')]
    metadata = json.loads((FILES / 'kernel-metadata.json').read_text())
    protocol = {
        'TASK_SOURCE_SHA': lock['task_source_sha256'],
        'TEST_WHEELS': lock['test_wheels'],
        'DEPENDENCIES': lock['dependencies'],
    }
    runtime = {key: metadata[key] for key in ('docker_image', 'dataset_sources', 'competition_sources')}
    code = preamble + '\n\n' + runner + inspect.getsource(score) + '\n\n' + inspect.getsource(main)
    verifier_inputs = [protocol, runtime, base_heads]
    protocol_sha = sha256((json.dumps(verifier_inputs, sort_keys=True) + '\n' + code).encode()).hexdigest()
    configuration = {
        **protocol,
        'PROTOCOL_SHA': protocol_sha,
        'GENERATION_REF': kernel_ref,
        'GENERATION_SHA': sha256(metrics).hexdigest(),
        'FROZEN': frozen,
    }
    payload = '\n'.join(f'{key} = {value!r}' for key, value in configuration.items())
    script = (preamble + '\n\n' + payload + '\n\n\n' + runner +
              inspect.getsource(score) + '\n\n' + inspect.getsource(main) +
              "\n\nif __name__ == '__main__':\n    main()\n")
    ast.parse(script)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'screening-score.py').write_text(script)
    title = score_slug.replace('-', ' ').title()
    if source_type == 'dataset':
        dataset_ref = '/'.join(kernel_ref.split('/')[:2])
        metadata.update(id=f'aakashv100/{score_slug}',
                        title=title, code_file='screening-score.py',
                        kernel_sources=[])
        metadata['dataset_sources'] = [*metadata.get('dataset_sources', []), dataset_ref]
    else:
        metadata.update(id=f'aakashv100/{score_slug}',
                        title=title, code_file='screening-score.py',
                        kernel_sources=[kernel_ref])
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return sha256(script.encode()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('generation', type=Path)
    parser.add_argument('kernel_ref')
    parser.add_argument('destination', type=Path)
    parser.add_argument('--source-type', choices=('kernel', 'dataset'), default='kernel')
    parser.add_argument('--score-slug', default='gemma-verifier-screening-score')
    args = parser.parse_args()
    print(build(args.generation, args.kernel_ref, args.destination,
                source_type=args.source_type, score_slug=args.score_slug))
