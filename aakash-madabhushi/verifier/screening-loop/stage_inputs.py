"""Build the CPU notebook that stages the generation inputs."""

import argparse
import ast
from hashlib import file_digest, sha256
import inspect
import json
from pathlib import Path
from zipfile import ZipFile

from build_score import FILES, REPLAY_LOCK_SHA, ROOT, TASK_KEYS


def stage(data, output, ordered, source_hash, resolve_snapshot, resolve_graph):
    raw = (data / 'tasks.jsonl').read_bytes()
    if sha256(raw).hexdigest() != source_hash:
        raise ValueError('Task source differs from the frozen benchmark')
    catalog = {row['instance_id']: row for line in raw.splitlines() if line.strip()
               for row in (json.loads(line),)}
    stub = []
    inputs = set()
    missing_graph_inputs = {}
    for record in ordered:
        row = catalog[record['instance_id']]
        if any(row[key] != record[key] for key in TASK_KEYS):
            raise ValueError(f"Unexpected task metadata for {record['instance_id']}")
        stub.append({key: row[key] for key in (*TASK_KEYS, 'problem_statement', 'hints_text')})
        inputs.update(path for path in resolve_snapshot(data / 'snapshots', row['instance_id'], row['repo'])
                      if path is not None)
        for folder, extension in [('graphs', '.json'), ('embeddings', '.npz')]:
            path = Path(resolve_graph(str(data / folder), row['repo'], extension, row['base_commit']))
            if path.is_file():
                inputs.add(path)
            else:
                missing_graph_inputs.setdefault(row['instance_id'], []).append(folder)

    print(json.dumps({'missing_graph_inputs': missing_graph_inputs}), flush=True)

    for folder, pattern in [('sample_submission', '*'), ('wheels', '*.whl')]:
        inputs.update(path for path in (data / folder).rglob(pattern) if path.is_file())
    inputs.update(path for path in (data / 'setup.py', data / 'sandbox/setup.py') if path.is_file())

    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'w') as bundle:
        bundle.writestr('generation-tasks.jsonl', ''.join(json.dumps(row) + '\n' for row in stub))
        for path in sorted(inputs):
            if not path.resolve().is_relative_to(data.resolve()) or not path.is_file():
                raise ValueError(f'Unexpected generation input {path}')
            bundle.write(path, arcname=path.relative_to(data).as_posix())
    with output.open('rb') as source:
        digest = file_digest(source, 'sha256').hexdigest()
    evidence = {'tasks': len(stub), 'input_files': len(inputs), 'bytes': output.stat().st_size,
                'generation_inputs_sha256': digest, 'missing_graph_inputs': missing_graph_inputs}
    output.with_suffix('.json').write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(evidence), flush=True)


def build(destination):
    lock = (FILES / 'replay-lock.json').read_bytes()
    if sha256(lock).hexdigest() != REPLAY_LOCK_SHA:
        raise ValueError('Unexpected verification replay lock')
    task_source = json.loads(lock)['task_source_sha256']
    ordered = json.loads((ROOT / 'benchmark-24/task-manifest.json').read_bytes())['ordered_tasks']
    inherited = (FILES / 'replay.py').read_text()
    preamble = inherited.split('def unpack_inputs(', 1)[0]
    install = inherited[inherited.index('def install_harness('):inherited.index('def junit_totals(')]
    script = (preamble + '\nfrom hashlib import file_digest\n\n' + install + inspect.getsource(stage) +
              f"\n\n{TASK_KEYS = !r}\n{task_source = !r}\n{ordered = !r}\n" +
              """
install_harness()
from swegemma import resolve_task_snapshot_paths
from swegemma.graph.embedding_utils import resolve_local_file_path

stage(DATA, Path('/kaggle/working/generation-inputs.zip'), ordered, task_source,
      resolve_task_snapshot_paths, resolve_local_file_path)
""")
    ast.parse(script)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'stage-inputs.py').write_text(script, encoding='utf-8')
    metadata = json.loads((FILES / 'kernel-metadata.json').read_text())
    metadata.update(id='aakashv100/gemma-verifier-screening-inputs',
                    title='Gemma Verifier Screening Inputs', code_file='stage-inputs.py',
                    dataset_sources=['metric/gemma-4-developer-agent-wheelhouse'])
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return sha256(script.encode()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    print(build(args.destination))
