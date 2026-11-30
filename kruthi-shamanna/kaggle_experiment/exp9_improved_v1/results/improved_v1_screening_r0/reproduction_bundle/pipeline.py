"""Experiment orchestration. Model inference uses the supplied official harness."""
from __future__ import annotations

import asyncio
import concurrent.futures
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import tarfile
import time
import zipfile

import experiment_tools as reports


class SessionBudgetStop(RuntimeError):
    """Stop before another task starts, retaining completed checkpoints."""


def load_module(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def file_hashes(directory):
    return {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(directory).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}


def select_tasks(all_tasks, manifest, stage):
    screening = reports.select_screening_tasks(all_tasks, manifest)
    if stage == 'screening':
        return screening
    if stage == 'full_public':
        return list(all_tasks)
    if stage != 'holdout':
        raise ValueError('STAGE must be screening, holdout or full_public')
    excluded = set(manifest['task_ids'])
    remaining = [t for t in all_tasks if t.instance_id not in excluded]
    # Frozen selection uses IDs/repository only, never patches, tests or results.
    rank = lambda t: hashlib.sha256(('holdout_v1:' + t.instance_id).encode()).hexdigest()
    quotas = {'fastapi/fastapi': 12, 'Textualize/rich': 8,
              'psf/requests': 3, 'encode/httpx': 1}
    selected = []
    for repo, count in quotas.items():
        selected.extend(sorted((t for t in remaining if t.repo == repo), key=rank)[:count])
    chosen = {t.instance_id for t in selected}
    selected.extend(sorted((t for t in remaining if t.instance_id not in chosen), key=rank)
                    [:max(0, 24 - len(selected))])
    assert len(selected) == 24 and not excluded.intersection(t.instance_id for t in selected)
    return selected


def run_sync(function, **kwargs):
    async def execute():
        return await function(**kwargs)
    # Works both inside Jupyter's event loop and in a normal Python process.
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(execute())
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(execute())).result()


def diagnostics(run_dir, rows):
    """Annotate evidence without changing any harness resolved value."""
    annotated = []
    for row in rows:
        task_dir = Path(run_dir) / 'tasks' / row['instance_id']
        output_path = task_dir / 'verification_output.log'
        text = output_path.read_text(errors='replace') if output_path.exists() else ''
        missing = sorted(set(re.findall(r"No module named ['\"]([^'\"]+)", text)))
        known = {'dirty_equals', 'inline_snapshot', 'pytest_httpbin', 'httpbin'}
        dependency_block = bool(set(missing) & known)
        implementation_evidence = bool(re.search(
            r'(?m)^FAILED |(?:TypeError|NameError|SyntaxError|AssertionError):', text))
        compatibility = 'IPython' in text and 'Python' in text and 'test_syntax' in text
        if row['resolved']:
            category = 'resolved'
        elif row.get('patch_chars') == 0:
            category = 'no_patch'
        elif dependency_block and implementation_evidence:
            category = 'mixed_dependency_and_implementation'
        elif dependency_block:
            category = 'verification_dependency_blocked'
        elif row.get('exit_code') in (None, -1):
            category = 'verification_unavailable_or_runner_error'
        elif compatibility:
            category = 'failure_with_possible_lexer_environment_mismatch'
        else:
            category = 'implementation_or_other_test_failure'
        annotated.append({**row, 'diagnostic_category': category,
                          'missing_modules': ','.join(missing),
                          'possible_lexer_mismatch': compatibility})
    return annotated


def paired_comparison(reference, candidate, reference_name, candidate_name):
    ids = [r['instance_id'] for r in reference]
    if ids != [r['instance_id'] for r in candidate] or len(set(ids)) != len(ids):
        raise ValueError('Paired comparison requires identical unique IDs in identical order')
    old = {r['instance_id'] for r in reference if r['resolved']}
    new = {r['instance_id'] for r in candidate if r['resolved']}
    return {'reference': reference_name, 'candidate': candidate_name, 'tasks': len(ids),
            'reference_resolved': len(old), 'candidate_resolved': len(new),
            'delta_percentage_points': 100 * (len(new) - len(old)) / len(ids),
            'gained_tasks': sorted(new - old), 'lost_tasks': sorted(old - new),
            'retained_successes': sorted(new & old),
            'interpretation': 'One fresh generation per arm under the same local verifier. '
            'Combined configuration comparison; no causal or statistical-significance claim.'}


def make_eval_config(data_dir, results_dir, agent_dir, models, adapters, limits, constraints):
    import yaml
    from swegemma.config import EvalConfig
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    data_dir, agent_dir = Path(data_dir), Path(agent_dir)
    budget = yaml.safe_load((agent_dir / 'eval_config.yaml').read_text())['evaluation']
    return EvalConfig(
        tasks_path=data_dir / 'tasks.jsonl', snapshots_dir=data_dir / 'snapshots',
        results_dir=Path(results_dir), submission_dir=agent_dir, models=models,
        sandbox='subprocess', timeout_seconds=int(budget['timeout_seconds']),
        verification_timeout_seconds=300, max_time_minutes=float(budget['max_time_minutes']),
        max_tool_calls=int(budget['max_tool_calls']), max_turns=int(budget['max_turns']),
        limits=limits, generation_constraints=constraints, adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2,
                                                       token_threshold=14336, event_retention_size=5),
        graph_dir=str(data_dir / 'graphs'), embeddings_dir=str(data_dir / 'embeddings'),
        wheels_dir=data_dir / 'wheels', verbose=False)


def run_experiments(bundle, data_dir, output_dir, tasks, stage, arms, runtime,
                    models, adapters, limits, constraints, repeat_index=0,
                    session_limit_minutes=600):
    from swegemma.evaluate import Evaluator
    from swegemma.harness.container_setup import ContainerSetupError
    bundle, data_dir, output_dir = Path(bundle), Path(data_dir), Path(output_dir)
    environment = load_module('improved_verification_environment', bundle / 'verification_environment.py')
    plan = environment.dependency_plan(bundle / 'verification_wheels')
    # All code and dependencies affecting comparisons are part of resume identity.
    helper_identity = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (bundle / 'pipeline.py', bundle / 'experiment_tools.py',
                                 bundle / 'verification_environment.py')}
    identity = {'stage': stage, 'task_ids': [t.instance_id for t in tasks],
                'runtime': runtime, 'verification_plan': plan,
                'helpers': helper_identity, 'repeat_index': repeat_index}
    results, summaries, fingerprints = {}, {}, {}
    output_dir.mkdir(parents=True, exist_ok=True)
    session_started = time.monotonic()
    with environment.VerificationRepair(bundle / 'verification_wheels',
            output_dir / 'verification_environment', output_dir, expected_plan=plan) as repair:
        for arm in arms:
            source = bundle / 'agents' / arm
            run_dir = output_dir / arm
            config = make_eval_config(data_dir, run_dir / 'harness', source,
                                      models, adapters, limits, constraints)
            fp = reports.fingerprint(source, data_dir / 'tasks.jsonl', identity)
            reports.prepare_run(tasks, run_dir, fp)
            reports.write_json(run_dir / 'run_config.json', {**identity, 'arm': arm,
                               'agent_file_hashes': file_hashes(source), 'kaggle_score': None})
            reports.write_json(run_dir / 'runtime.json', runtime)
            # Establish the manifest BEFORE the official Evaluator writes files.
            evaluator = Evaluator(config)
            def evaluate(task, index, total):
                if time.monotonic() - session_started >= session_limit_minutes * 60:
                    raise SessionBudgetStop('Session budget reached; download results and resume next session')
                repair.set_task(task.instance_id, arm)
                return run_sync(evaluator.evaluate_task, task=task,
                                task_index=index, total_tasks=total)
            print(f'\n{arm}: {len(tasks)} tasks, local corrected verifier')
            rows = reports.evaluate_tasks(tasks, evaluate, run_dir, fp,
                                           fatal_exceptions=(ContainerSetupError, SessionBudgetStop))
            results[arm] = rows
            summaries[arm] = reports.export_reports(run_dir, rows, len(tasks))
            fingerprints[arm] = fp
            reports.write_json(output_dir / 'completed_arms.json', list(results))
    for arm in arms:
        assert reports.fingerprint(bundle / 'agents' / arm, data_dir / 'tasks.jsonl', identity) == fingerprints[arm], \
            'Agent files changed during evaluation; rerun with unchanged inputs'
    reports.write_json(output_dir / 'summaries.json', summaries)
    comparisons = [paired_comparison(results[arms[0]], results[arm], arms[0], arm)
                   for arm in arms[1:]]
    reports.write_json(output_dir / 'comparisons.json', comparisons)
    return results, summaries, comparisons


def create_submission(agent_dir, destination):
    """Only the evaluated agent tree enters the archive, never verifier repairs."""
    from adk_submission import validate_directory
    from swegemma.config import (build_submission_limits, ALLOWED_SUBMISSION_EXTENSIONS,
                                MAX_SUBMISSION_SIZE_BYTES)
    limits, _ = build_submission_limits()
    agent_dir, destination = Path(agent_dir), Path(destination)
    assert (agent_dir / 'agent.yaml').is_file()
    for p in agent_dir.rglob('*'):
        if p.is_symlink():
            raise ValueError(f'Symlink is not permitted: {p}')
    validate_directory(agent_dir, limits=limits)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(agent_dir.rglob('*')):
            if p.is_file():
                if p.suffix.lower() not in ALLOWED_SUBMISSION_EXTENSIONS:
                    raise ValueError(f'Disallowed submission file: {p}')
                z.write(p, p.relative_to(agent_dir).as_posix())
    with zipfile.ZipFile(destination) as z:
        assert 'agent.yaml' in z.namelist() and z.testzip() is None
        assert sum(i.file_size for i in z.infolist()) <= MAX_SUBMISSION_SIZE_BYTES
        assert {i.filename: hashlib.sha256(z.read(i)).hexdigest() for i in z.infolist()} == file_hashes(agent_dir)
    return destination


def write_overview(output_dir, results, summaries, comparisons, stage, arms):
    output_dir = Path(output_dir)
    rows = []
    for arm in arms:
        rows.extend({'arm': arm, **r} for r in diagnostics(output_dir / arm, results[arm]))
    with (output_dir / 'all_task_metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Local experiment metrics', '', f'Stage: {stage}. No Kaggle score has been measured.', '',
             '| Arm | Resolved | Rate | Timeouts | Empty patches | Total evaluation minutes |',
             '|---|---:|---:|---:|---:|---:|']
    for arm, s in summaries.items():
        lines.append(f"| {arm} | {s['resolved_tasks']}/{s['expected_tasks']} | "
                     f"{100*s['resolution_rate_all_tasks']:.1f}% | {s['agent_timeout_tasks']} | "
                     f"{s['empty_patch_tasks']} | {s['total_duration_seconds']/60:.1f} |")
    lines += ['', 'Durations include setup, generation and local grading; exclude shared model startup.',
              'Resolved values come directly from the harness. Diagnostic annotations never change them.',
              'Missing dependencies and possible Rich lexer mismatches require environment review.',
              'Screening informed prompt development. Validate selected configurations on untouched tasks.', '']
    for c in comparisons:
        lines += [f"## {c['candidate']} versus {c['reference']}", '',
                  f"Delta: {c['delta_percentage_points']:+.2f} percentage points.",
                  f"Gained: {', '.join(c['gained_tasks']) or 'none'}.",
                  f"Lost: {', '.join(c['lost_tasks']) or 'none'}.", '']
    (output_dir / 'METRICS.md').write_text('\n'.join(lines))
    return rows


def archive_results(output_dir, destination):
    output_dir, destination = Path(output_dir), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination, 'w:gz') as archive:
        archive.add(output_dir, arcname=output_dir.name)
    return destination
