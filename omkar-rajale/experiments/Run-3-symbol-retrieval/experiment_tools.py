"""Durable, dependency-free reporting for the experiment notebook."""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import logging
from pathlib import Path
import re
import sys
import time
import traceback


def select_screening_tasks(all_tasks, manifest):
    """Return the frozen screening cohort in its recorded evaluation order."""
    ids = manifest['task_ids']
    if len(ids) != manifest['task_count'] or len(set(ids)) != len(ids):
        raise ValueError('Screening manifest has duplicate IDs or an incorrect task count')
    by_id = {task.instance_id: task for task in all_tasks}
    if len(by_id) != len(all_tasks):
        raise ValueError('Dataset contains duplicate task IDs')
    missing = [task_id for task_id in ids if task_id not in by_id]
    if missing:
        raise ValueError(f'Screening tasks missing from dataset: {missing}')
    return [by_id[task_id] for task_id in ids]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str) + '\n', encoding='utf-8')
    temporary.replace(path)


def fingerprint(agent_dir, tasks_path, experiment):
    digest = hashlib.sha256()
    digest.update(json.dumps(experiment, sort_keys=True).encode())
    digest.update(Path(tasks_path).read_bytes())
    for path in sorted(Path(agent_dir).rglob('*')):
        if path.is_file():
            digest.update(path.relative_to(agent_dir).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


class Tee(io.TextIOBase):
    def __init__(self, terminal, logfile):
        self.terminal, self.logfile = terminal, logfile

    def write(self, text):
        self.terminal.write(text)
        self.logfile.write(text)
        self.logfile.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()


def summarize(rows, expected_tasks):
    durations = [r['duration'] for r in rows]
    resolved = sum(r['resolved'] is True for r in rows)
    return {
        'expected_tasks': expected_tasks, 'completed_tasks': len(rows),
        'status': 'complete' if len(rows) == expected_tasks else 'partial',
        'resolved_tasks': resolved, 'unresolved_tasks': len(rows) - resolved,
        'resolution_rate_completed': resolved / len(rows) if rows else None,
        'resolution_rate_all_tasks': resolved / expected_tasks if len(rows) == expected_tasks else None,
        'total_duration_seconds': sum(durations),
        'mean_duration_seconds': sum(durations) / len(rows) if rows else None,
        'empty_patch_tasks': sum(r['patch_chars'] == 0 for r in rows),
        'unknown_patch_tasks': sum(r['patch_chars'] is None for r in rows),
        'total_patch_chars': sum(r['patch_chars'] or 0 for r in rows),
        'agent_timeout_tasks': sum(r['agent_timed_out'] for r in rows),
        'error_tasks': sum(bool(r['errors']) for r in rows),
        'verification_exit_codes': {str(code): sum(r['exit_code'] == code for r in rows)
                                    for code in sorted({r['exit_code'] for r in rows}, key=str)},
        'duration_definition': 'Wall time around evaluate_task, including setup and verification; excludes model startup.',
    }


def export_reports(run_dir, rows, expected_tasks):
    run_dir = Path(run_dir)
    fields = ['instance_id', 'repo', 'resolved', 'duration', 'harness_duration',
              'patch_chars', 'patch_status', 'agent_timed_out', 'exit_code',
              'tool_calls', 'errors', 'log_path']
    target = run_dir / 'task_metrics.csv'
    temporary = target.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows({**r, 'errors': json.dumps(r['errors'])} for r in rows)
    temporary.replace(target)
    summary = summarize(rows, expected_tasks)
    write_json(run_dir / 'summary.json', summary)
    return summary


def prepare_run(tasks, run_dir, run_fingerprint):
    """Establish resume identity before the official Evaluator creates files."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ids = [t.instance_id for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate task IDs')
    if any(not re.fullmatch(r'[A-Za-z0-9_.-]+', i) or i in ('.', '..') for i in ids):
        raise ValueError('Unsafe task ID')
    manifest = {'fingerprint': run_fingerprint, 'task_ids': ids}
    manifest_path = run_dir / 'run_manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Resume rejected: experiment, runtime, agent files, or task data changed')
    else:
        if any(run_dir.iterdir()):
            raise ValueError('New run directory must be empty')
        write_json(manifest_path, manifest)
    return run_dir


def evaluate_tasks(tasks, evaluate, run_dir, run_fingerprint):
    """evaluate(task, index, total) returns the official harness task result.

    An interrupted task is retried on resume. Finished tasks (including failures)
    are retained. Resume is rejected if task data/configuration changed.
    """
    run_dir = prepare_run(tasks, run_dir, run_fingerprint)
    rows = []
    try:
        for index, task in enumerate(tasks, 1):
            task_dir = run_dir / 'tasks' / task.instance_id
            record_path = task_dir / 'metrics.json'
            if record_path.exists():
                rows.append(json.loads(record_path.read_text(encoding='utf-8')))
                print(f'[{index}/{len(tasks)}] {task.instance_id}: retained completed result')
                continue
            task_dir.mkdir(parents=True, exist_ok=True)
            log_path = task_dir / 'evaluation.log'
            print(f'[{index}/{len(tasks)}] Evaluating {task.instance_id}...')
            row = {'instance_id': task.instance_id, 'repo': task.repo,
                   'resolved': False, 'duration': 0.0, 'harness_duration': None,
                   'patch_chars': None, 'patch_status': 'UNKNOWN',
                   'agent_timed_out': False, 'exit_code': None, 'tool_calls': None,
                   'errors': [], 'log_path': str(log_path.relative_to(run_dir))}
            start = time.perf_counter()
            with log_path.open('w', encoding='utf-8') as stream:
                handler = logging.StreamHandler(stream)
                handler.setFormatter(logging.Formatter('%(levelname)s:%(name)s:%(message)s'))
                logging.getLogger().addHandler(handler)
                try:
                    with contextlib.redirect_stdout(Tee(sys.stdout, stream)), contextlib.redirect_stderr(Tee(sys.stderr, stream)):
                        try:
                            result = evaluate(task, index, len(tasks))
                            patch = getattr(result, 'agent_patch', None) or ''
                            row.update(resolved=bool(result.resolved),
                                       harness_duration=getattr(result, 'duration_seconds', None),
                                       patch_chars=len(patch),
                                       patch_status='PATCH' if patch.strip() else 'NO_PATCH',
                                       exit_code=getattr(result, 'test_exit_code', None),
                                       tool_calls=getattr(result, 'tool_calls', None))
                            if not patch.strip():
                                row['patch_chars'] = 0
                            error = getattr(result, 'error', None)
                            if error:
                                row['errors'].append(str(error))
                            (task_dir / 'agent.patch').write_text(patch, encoding='utf-8')
                            if hasattr(result, 'model_dump'):
                                # SessionTrace is not a Pydantic JSON type. Keep the
                                # task result; write_json handles opaque trace objects.
                                write_json(task_dir / 'harness_result.json', result.model_dump(mode='python'))
                        except Exception as exc:
                            row['errors'].append(f'{type(exc).__name__}: {exc}')
                            traceback.print_exc()
                finally:
                    row['duration'] = round(time.perf_counter() - start, 6)
                    logging.getLogger().removeHandler(handler)
                    handler.close()
            log = log_path.read_text(encoding='utf-8')
            row['agent_timed_out'] = bool(re.search(r'agent\s+timed\s+out', log, re.I))
            # Preserve errors emitted only through logging, including tool failures.
            for line in log.splitlines():
                if re.search(r'\bERROR\b|BudgetExceeded|error_message|Traceback \(most recent', line):
                    if line not in row['errors']:
                        row['errors'].append(line)
            write_json(record_path, row)
            rows.append(row)
            export_reports(run_dir, rows, len(tasks))
            warning = ' WARNING: agent timed out' if row['agent_timed_out'] else ''
            print(f"  resolved={row['resolved']} duration={row['duration']:.1f}s "
                  f"patch_chars={row['patch_chars']} {row['patch_status']} "
                  f"exit_code={row['exit_code']}{warning}")
    finally:
        export_reports(run_dir, rows, len(tasks))
    return rows
