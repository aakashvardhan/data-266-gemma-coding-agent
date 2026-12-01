"""Build the private frozen holdout stage, paired generation, and CPU replay."""

import argparse
import ast
from hashlib import sha256
import inspect
import json
from pathlib import Path

from build_control import BENCHMARK, build as build_control, replace_once
from build_score import FILES, REPLAY_LOCK_SHA, main as screening_score_main, TASK_KEYS
from stage_inputs import build as build_inputs


HERE = Path(__file__).resolve().parent
HOLDOUT_SHA256 = '792b2854c65ad26f5244f2b7be8265b2b6375b6b985d5cb3d80b8162d890293e'
STAGE_SLUG = 'gemma-verifier-holdout-inputs'
PAIR_SLUG = 'gemma-verifier-final-holdout-pair'
PAIR_VERSION = 2
ARMS = ('control', 'best')


def frozen_tasks():
    raw = (HERE / 'holdout-manifest.json').read_bytes()
    if sha256(raw).hexdigest() != HOLDOUT_SHA256:
        raise ValueError('The frozen holdout manifest changed')
    ledger = json.loads((HERE / 'ledger.json').read_bytes())
    best = next(row for row in reversed(ledger) if row['decision'] is None or row['decision']['kept'])
    if best['change'] != 'control' or best['kaggle_run_id'] != '374251713':
        raise ValueError('This paired holdout is pinned to the original control in both arms')
    return json.loads(raw)['ordered_tasks']


def set_identity(destination, slug, title, code_file):
    path = destination / 'kernel-metadata.json'
    metadata = json.loads(path.read_bytes())
    metadata.update(id=f'aakashv100/{slug}', title=title, code_file=code_file)
    path.write_text(json.dumps(metadata, indent=2) + '\n')


def stage(destination):
    tasks = frozen_tasks()
    screening = json.loads((BENCHMARK / 'task-manifest.json').read_bytes())['ordered_tasks']
    build_inputs(destination)
    file = destination / 'stage-inputs.py'
    program = replace_once(file.read_text(), f'ordered = {screening!r}\n', f'ordered = {tasks!r}\n')
    ast.parse(program)
    file.write_text(program)
    set_identity(destination, STAGE_SLUG, 'Gemma Verifier Holdout Inputs', file.name)
    return sha256(file.read_bytes()).hexdigest()


def generation(destination, inputs_ref, inputs_sha):
    tasks = frozen_tasks()
    if inputs_ref != f'aakashv100/{STAGE_SLUG}/1':
        raise ValueError('Attach the exact version of the frozen holdout input notebook')
    build_control(destination, inputs_ref, inputs_sha)
    source = destination / 'gemma-verifier-screening-control.ipynb'
    notebook = json.loads(source.read_bytes())
    settings = ''.join(notebook['cells'][5]['source'])
    assignment = next(
        node for node in ast.parse(settings).body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == 'BENCHMARK' for target in node.targets)
    )
    old_benchmark = ast.get_source_segment(settings, assignment)
    holdout = {row['instance_id']: row['base_commit'] for row in tasks}
    settings = replace_once(settings, old_benchmark, f'BENCHMARK = {holdout!r}')
    settings = replace_once(settings, 'assert len(BENCHMARK) == 24 and PILOT.keys().isdisjoint(BENCHMARK)',
                            f'assert len(BENCHMARK) == {len(tasks)} and PILOT.keys().isdisjoint(BENCHMARK)')
    notebook['cells'][5]['source'] = settings.splitlines(keepends=True)
    runner = replace_once(
        ''.join(notebook['cells'][12]['source']),
        'run_sync(collect, evaluator, SAMPLE_TASKS, RESULTS)\n',
        f"for arm in {ARMS!r}:\n"
        "    print(f'HOLDOUT ARM {arm}', flush=True)\n"
        "    run_sync(collect, evaluator, SAMPLE_TASKS, RESULTS / arm)\n",
    )
    notebook['cells'][12]['source'] = runner.splitlines(keepends=True)
    ast.parse(settings)
    ast.parse(runner)
    file = destination / f'{PAIR_SLUG}.ipynb'
    source.unlink()
    file.write_text(json.dumps(notebook, indent=1) + '\n')
    set_identity(destination, PAIR_SLUG, 'Gemma Verifier Final Holdout Pair', file.name)
    return sha256(file.read_bytes()).hexdigest()


async def score_pair(source, wheel_input):
    from adk_submission import ModelRegistry
    from swegemma import EvalConfig, SubprocessManager, load_tasks, resolve_task_snapshot_paths
    from swegemma.harness.container_setup import extract_snapshot

    tasks_path = DATA / 'tasks.jsonl'
    if sha256(tasks_path.read_bytes()).hexdigest() != TASK_SOURCE_SHA:
        raise ValueError('Task catalog differs from the frozen holdout source')
    tasks = {task.instance_id: task for task in load_tasks(tasks_path)}
    config = EvalConfig(
        tasks_path=tasks_path, snapshots_dir=DATA / 'snapshots',
        results_dir=OUTPUT, submission_dir=DATA / 'sample_submission',
        models=ModelRegistry(), sandbox='subprocess', wheels_dir=DATA / 'wheels',
        timeout_seconds=60, verification_timeout_seconds=300,
    )
    manager = SubprocessManager(timeout_seconds=60)
    original_heads = {}
    for record in FROZEN['control']:
        issue = record['instance_id']
        task = tasks[issue]
        assert (task.base_commit, task.repo) == (record['base_commit'], record['repo'])
        snapshot, base, incremental = resolve_task_snapshot_paths(config.snapshots_dir, issue, task.repo)
        sandbox_id = manager.start()
        try:
            extract_snapshot(manager, sandbox_id, snapshot, base_snapshot_path=base, patch_path=incremental)
            head = manager.exec(sandbox_id, 'git rev-parse HEAD')
            if head.exit_code:
                raise RuntimeError(f'Failed to identify clean checkout for {issue}')
            original_heads[issue] = head.stdout.strip()
        finally:
            manager.stop(sandbox_id)
    write_json(OUTPUT / 'clean-heads.json', original_heads)

    rows = {}
    for arm, frozen in FROZEN.items():
        rows[arm] = []
        for record in frozen:
            issue = record['instance_id']
            task = replace(tasks[issue], patch='', hints_text='')
            candidate = (source / arm / issue / 'a1.diff').read_bytes()
            digest = sha256(candidate).hexdigest() if candidate else None
            if digest != record['patch_sha256']:
                raise ValueError(f'{arm}/{issue}: mounted candidate differs from the frozen diff')
            if candidate:
                rows[arm].append(await run_case(
                    manager, config, task, record | {'original_replay_head': original_heads[issue]},
                    arm, candidate, wheel_input, DEPENDENCIES.get(task.repo, []),
                ))
                write_json(OUTPUT / 'replay-metrics.json', rows)
    write_json(OUTPUT / 'replay-metrics.json', rows)


def score(destination, pair_results, pair_ref):
    tasks = frozen_tasks()
    if pair_ref != f'aakashv100/{PAIR_SLUG}/{PAIR_VERSION}':
        raise ValueError('Score only the paired holdout notebook version that reached generation')
    lock_bytes = (FILES / 'replay-lock.json').read_bytes()
    if sha256(lock_bytes).hexdigest() != REPLAY_LOCK_SHA:
        raise ValueError('The independent verifier lock changed')
    lock = json.loads(lock_bytes)
    generation_sha = {}
    frozen = {}
    for arm in ARMS:
        metrics = (pair_results / arm / 'generation-metrics.json').read_bytes()
        generation_sha[arm] = sha256(metrics).hexdigest()
        frozen[arm] = []
        for task, row in zip(tasks, json.loads(metrics), strict=True):
            if any(row[key] != task[key] for key in TASK_KEYS):
                raise ValueError(f'{arm}: generation order or task metadata differs from the holdout')
            candidate = (pair_results / arm / task['instance_id'] / 'a1.diff').read_bytes()
            digest = sha256(candidate).hexdigest() if candidate else None
            if digest != row['patch_sha256']:
                raise ValueError(f'{arm}/{task["instance_id"]}: diff digest mismatch')
            frozen[arm].append(task | {'patch_sha256': digest})

    inherited = (FILES / 'replay.py').read_text()
    preamble = inherited.split('def unpack_inputs(', 1)[0]
    preamble = '\n'.join(line for line in preamble.splitlines()
                         if not line.startswith(('LOCK_SHA =', 'SMOKE_')))
    runner = inherited[inherited.index('def install_harness('):inherited.index('async def replay(')]
    original_main = inspect.getsource(screening_score_main)
    start = original_main.index('    if sha256((source')
    end = original_main.index('    write_json(', start)
    main = original_main[:start] + """    for arm, digest in GENERATION_SHA.items():
        if sha256((source / arm / 'generation-metrics.json').read_bytes()).hexdigest() != digest:
            raise ValueError(f'{arm}: mounted generation metrics differ from the frozen run')
""" + original_main[end:]
    main = replace_once(main, "(path / 'results' / 'generation-metrics.json').is_file()",
                        "all((path / 'results' / arm / 'generation-metrics.json').is_file()\n"
                        "                         for arm in GENERATION_SHA)")
    main = replace_once(main, 'asyncio.run(score(source, wheels))', 'asyncio.run(score_pair(source, wheels))')
    protocol = {'TASK_SOURCE_SHA': lock['task_source_sha256'], 'TEST_WHEELS': lock['test_wheels'],
                'DEPENDENCIES': lock['dependencies']}
    code = preamble + '\n\n' + runner + inspect.getsource(score_pair) + '\n\n' + main
    metadata = json.loads((FILES / 'kernel-metadata.json').read_bytes())
    bindings = protocol | {
        'PROTOCOL_SHA': sha256((json.dumps([protocol, tasks, metadata], sort_keys=True) + '\n' + code).encode()).hexdigest(),
        'GENERATION_REF': pair_ref, 'GENERATION_SHA': generation_sha, 'FROZEN': frozen,
    }
    constants = '\n'.join(f'{key} = {value!r}' for key, value in bindings.items())
    script = code + '\n\n' + constants + "\n\nif __name__ == '__main__':\n    main()\n"
    ast.parse(script)
    destination.mkdir(parents=True, exist_ok=True)
    file = destination / 'holdout-score.py'
    file.write_text(script)
    metadata['kernel_sources'] = [pair_ref]
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    set_identity(destination, 'gemma-verifier-final-holdout-score', 'Gemma Verifier Final Holdout Score', file.name)
    return sha256(file.read_bytes()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('stage').add_argument('destination', type=Path)
    generation_command = commands.add_parser('generation')
    generation_command.add_argument('destination', type=Path)
    generation_command.add_argument('inputs_ref')
    generation_command.add_argument('inputs_sha')
    score_command = commands.add_parser('score')
    score_command.add_argument('destination', type=Path)
    score_command.add_argument('pair_results', type=Path)
    score_command.add_argument('pair_ref')
    args = parser.parse_args()
    if args.command == 'stage':
        print(stage(args.destination))
    elif args.command == 'generation':
        print(generation(args.destination, args.inputs_ref, args.inputs_sha))
    else:
        print(score(args.destination, args.pair_results, args.pair_ref))
