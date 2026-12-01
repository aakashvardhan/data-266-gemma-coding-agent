"""Build a private CPU notebook to verify reward setup on the GRPO training split."""

import argparse
import ast
from hashlib import file_digest, sha256
import inspect
import json
from pathlib import Path
import re
from xml.etree import ElementTree

from build_score import FILES, REPLAY_LOCK_SHA, ROOT, TASK_KEYS

MANIFEST = Path(__file__).with_name('grpo-training-manifest.json')


def validate_split(training, screening, holdout, catalog=None):
    reserved_rows = screening['ordered_tasks'] + holdout['ordered_tasks']
    reserved = {row['instance_id'] for row in reserved_rows}
    for split in (screening, holdout):
        for field in ('pilot_ids', 'excluded_task_ids', 'previously_excluded_task_ids'):
            reserved.update(split.get(field, ()))
    reserved_checkouts = {(row['repo'], row['base_commit']) for row in reserved_rows}
    by_id = None if catalog is None else {row['instance_id']: row for row in catalog}
    if by_id is not None:
        reserved_checkouts.update((by_id[issue]['repo'], by_id[issue]['base_commit']) for issue in reserved)
    ids, checkouts = set(), set()
    for row in training:
        issue = row['instance_id']
        checkout = (row['repo'], row['base_commit'])
        if by_id is not None and any(by_id[issue][key] != row[key] for key in TASK_KEYS):
            raise ValueError(f'{issue}: training task metadata differs from the catalog')
        if issue in reserved or checkout in reserved_checkouts or issue in ids or checkout in checkouts:
            raise ValueError(f'{issue}: duplicate or reserved training issue or checkout')
        ids.add(issue)
        checkouts.add(checkout)


def ready(base, reference):
    """Require the same tests to yield an assertion failure and a clean pass."""
    if any(row['phase'] != 'pytest' or not row.get('junit') or row.get('error')
           for row in (base, reference)):
        return False
    base_tests, ref_tests = base['junit'], reference['junit']
    same_checkout = all(base.get(key) and base[key] == reference.get(key)
                        for key in ('snapshot_head', 'snapshot_tree'))
    return (
        same_checkout
        and base['test_exit_code'] == 1
        and not base['resolved']
        and base_tests['failures'] > 0
        and reference.get('strict_apply_exit_code') == 0
        and reference['test_exit_code'] == 0
        and reference['resolved']
        and ref_tests['failures'] == 0
        and base_tests['errors'] == ref_tests['errors'] == 0
        and base_tests['tests'] == ref_tests['tests']
        and base_tests['skipped'] == ref_tests['skipped'] < ref_tests['tests']
    )


def testcase_statuses(report):
    tests = {}
    for case in ElementTree.parse(report).iter('testcase'):
        key = (case.attrib.get('classname', ''), case.attrib['name'])
        if key in tests:
            raise ValueError(f'Duplicate JUnit test identity {key}')
        outcomes = [tag for tag in ('skipped', 'failure', 'error') if case.find(tag) is not None]
        if len(outcomes) > 1:
            raise ValueError(f'Conflicting outcomes for JUnit test {key}')
        tests[key] = outcomes[0] if outcomes else 'pass'
    return tests


def testcase_fingerprint(tests):
    records = [(*identity, outcome == 'skipped') for identity, outcome in sorted(tests.items())]
    return sha256(json.dumps(records, separators=(',', ':')).encode()).hexdigest()


def report_counts(tests):
    outcomes = list(tests.values())
    return dict(tests=len(tests), skipped=outcomes.count('skipped'),
                failures=outcomes.count('failure'), errors=outcomes.count('error'))


def matching_testcases(task_results, base, reference):
    if not ready(base, reference):
        return None
    tests = testcase_statuses(task_results / 'base' / 'junit.xml')
    reference_tests = testcase_statuses(task_results / 'reference' / 'junit.xml')
    if report_counts(tests) == base['junit'] and report_counts(reference_tests) == reference['junit']:
        fingerprint = testcase_fingerprint(tests)
        if fingerprint == testcase_fingerprint(reference_tests):
            return fingerprint
    return None


def snapshot_inputs(snapshots, record, resolve, cached):
    archive, base, overlay = resolve(snapshots, record['instance_id'], record['repo'])
    if (base is not None and archive != base) or (base is None and overlay is not None):
        raise ValueError(f"Unexpected snapshot archive layout for {record['instance_id']}")
    inputs = {}
    for name, path in (('archive', archive), ('overlay', overlay)):
        if path is None:
            continue
        path = path.resolve(strict=True)
        relative = path.relative_to(snapshots.resolve(strict=True)).as_posix()
        if path not in cached:
            with path.open('rb') as source:
                cached[path] = file_digest(source, 'sha256').hexdigest()
        inputs[name] = {'path': relative, 'sha256': cached[path]}
    if 'archive' not in inputs:
        raise ValueError(f"No snapshot archive for {record['instance_id']}")
    return inputs


def audit(results):
    """Admit only the exact JUnit cases and recorded snapshot that passed preflight."""
    manifest = MANIFEST.read_bytes()
    training = json.loads(manifest)
    validate_split(training['ordered_tasks'], *load_splits(training))
    preflight_doc = json.loads((results / 'reward-preflight.json').read_bytes())
    if preflight_doc['manifest_sha256'] != sha256(manifest).hexdigest():
        raise ValueError('Preflight output used a different training manifest')
    admitted = []
    for expected, row in zip(training['ordered_tasks'], preflight_doc['tasks'], strict=True):
        if any(row[key] != expected[key] for key in TASK_KEYS):
            raise ValueError('Preflight task metadata or order differs from the frozen manifest')
        task = results / expected['instance_id']
        base, reference = (json.loads((task / arm / 'metrics.json').read_bytes())
                           for arm in ('base', 'reference'))
        for arm, metrics in (('base', base), ('reference', reference)):
            if metrics['arm'] != arm or any(metrics[key] != expected[key] for key in TASK_KEYS):
                raise ValueError(f'Unexpected replay metadata in {task.name}/{arm}')
        fingerprint = matching_testcases(task, base, reference)
        if not row['reward_ready'] or fingerprint is None:
            continue
        if row.get('testcases_sha256', fingerprint) != fingerprint:
            raise ValueError(f'{task.name}: preflight test fingerprint differs from the replay reports')
        inputs = row.get('snapshot_inputs', {})
        if 'archive' not in inputs or inputs.keys() - {'archive', 'overlay'}:
            raise ValueError(f'{task.name}: invalid snapshot input roles')
        for source in inputs.values():
            path = Path(source['path'])
            if (path.is_absolute() or '..' in path.parts or not path.parts
                    or not re.fullmatch(r'[0-9a-f]{64}', source['sha256'])):
                raise ValueError(f'{task.name}: invalid snapshot path or digest')
        if any(row[key] != base[key] for key in ('snapshot_head', 'snapshot_tree')):
            raise ValueError(f'{task.name}: snapshot identity differs from the replay')
        admitted.append({
            **expected,
            **{key: base[key] for key in ('snapshot_head', 'snapshot_tree')},
            'snapshot_inputs': inputs,
            'testcases_sha256': fingerprint,
        })
    return {'manifest_sha256': preflight_doc['manifest_sha256'], 'admitted_tasks': admitted}


async def preflight(wheels):
    from adk_submission import ModelRegistry
    from swegemma import EvalConfig, SubprocessManager, load_tasks, resolve_task_snapshot_paths

    tasks_path = DATA / 'tasks.jsonl'
    raw = tasks_path.read_bytes()
    if sha256(raw).hexdigest() != MANIFEST_DATA['source_manifest_sha256']:
        raise ValueError('Unexpected task catalog')
    validate_split(ORDERED, SCREENING, HOLDOUT, (json.loads(line) for line in raw.splitlines() if line))
    tasks = {task.instance_id: task for task in load_tasks(tasks_path)}
    config = EvalConfig(
        tasks_path=tasks_path, snapshots_dir=DATA / 'snapshots', results_dir=OUTPUT,
        submission_dir=DATA / 'sample_submission', models=ModelRegistry(),
        sandbox='subprocess', wheels_dir=DATA / 'wheels', timeout_seconds=60,
        verification_timeout_seconds=300,
    )
    manager = SubprocessManager(timeout_seconds=60)
    evidence = {'manifest_sha256': MANIFEST_SHA, 'tasks': []}
    digests = {}
    for record in ORDERED:
        original = tasks[record['instance_id']]
        if not original.patch.strip():
            raise ValueError(f'{original.instance_id}: missing reference patch')
        inputs = snapshot_inputs(config.snapshots_dir, record, resolve_task_snapshot_paths, digests)
        task = replace(original, patch='', hints_text='')
        dependencies = DEPENDENCIES.get(task.repo, [])
        base = await run_case(manager, config, task, record, 'base', b'', wheels, dependencies)
        # The official verifier appends a newline, and the strict pre-check needs it too.
        patch = original.patch.encode()
        if not patch.endswith(b'\n'):
            patch += b'\n'
        reference = await run_case(
            manager, config, task, record, 'reference', patch, wheels, dependencies,
        )
        fingerprint = matching_testcases(OUTPUT / task.instance_id, base, reference)
        evidence['tasks'].append({
            **record,
            'reward_ready': fingerprint is not None,
            'testcases_sha256': fingerprint,
            'snapshot_head': base.get('snapshot_head'),
            'snapshot_tree': base.get('snapshot_tree'),
            'snapshot_inputs': inputs,
        })
        write_json(OUTPUT / 'reward-preflight.json', evidence)


def main():
    os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    install_harness()
    roots = [INPUT / 'datasets' / 'aakashv100' / INPUT_SLUG, INPUT / INPUT_SLUG]
    source = next(path for path in roots if path.is_dir())
    with TemporaryDirectory(prefix='grpo-preflight-') as directory:
        archive = source / 'replay-inputs.zip'
        if archive.is_file():
            if sha256(archive.read_bytes()).hexdigest() != BUNDLE_SHA:
                raise ValueError('Unexpected wheel bundle')
            with ZipFile(archive) as bundle:
                for name in TEST_WHEELS:
                    bundle.extract('wheels/' + name, directory)
            source = Path(directory)
        wheels = source / 'wheels'
        for name, digest in TEST_WHEELS.items():
            if sha256((wheels / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Unexpected test wheel {name}')
        asyncio.run(preflight(wheels))


def load_splits(training):
    splits = []
    for name, path in (
        ('screening', ROOT / 'benchmark-24/task-manifest.json'),
        ('holdout', ROOT / 'screening-loop/holdout-manifest.json'),
    ):
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != training[f'{name}_manifest_sha256']:
            raise ValueError(f'Unexpected {name} manifest')
        split = json.loads(raw)
        keys = ('ordered_tasks', 'pilot_ids', 'excluded_task_ids', 'previously_excluded_task_ids')
        splits.append({key: split[key] for key in keys if key in split})
    return splits


def build(destination):
    manifest = MANIFEST.read_bytes()
    training = json.loads(manifest)
    screening, holdout = load_splits(training)
    validate_split(training['ordered_tasks'], screening, holdout)
    lock = (FILES / 'replay-lock.json').read_bytes()
    if sha256(lock).hexdigest() != REPLAY_LOCK_SHA:
        raise ValueError('Unexpected replay lock')
    replay_lock = json.loads(lock)
    if training['source_manifest_sha256'] != replay_lock['task_source_sha256']:
        raise ValueError('Training catalog differs from the pinned replay catalog')

    inherited = (FILES / 'replay.py').read_text()
    imports = inherited.split('def unpack_inputs(', 1)[0].replace(
        'from hashlib import sha256', 'from hashlib import file_digest, sha256',
    )
    runner = inherited[inherited.index('def install_harness('):inherited.index('async def replay(')]
    values = {
        'TASK_KEYS': TASK_KEYS,
        'MANIFEST_SHA': sha256(manifest).hexdigest(),
        'MANIFEST_DATA': training,
        'ORDERED': training['ordered_tasks'],
        'SCREENING': screening,
        'HOLDOUT': holdout,
        'TEST_WHEELS': replay_lock['test_wheels'],
        'DEPENDENCIES': replay_lock['dependencies'],
    }
    constants = '\n'.join(f'{name} = {value!r}' for name, value in values.items())
    functions = '\n\n'.join(inspect.getsource(func) for func in (
        validate_split, ready, testcase_statuses, testcase_fingerprint, report_counts, matching_testcases,
        snapshot_inputs, preflight, main,
    ))
    script = f"{imports}{constants}\n\n{runner}\n\n{functions}\n\nif __name__ == '__main__':\n    main()\n"
    ast.parse(script)
    metadata = json.loads((FILES / 'kernel-metadata.json').read_bytes())
    metadata.update(id='aakashv100/gemma-verifier-grpo-preflight',
                    title='Gemma Verifier GRPO Preflight', code_file='grpo-preflight.py')
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'grpo-preflight.py').write_text(script)
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return sha256(script.encode()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--audit', action='store_true', help='Audit a downloaded results directory')
    args = parser.parse_args()
    print(json.dumps(audit(args.path), indent=2) if args.audit else build(args.path))
