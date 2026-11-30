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


def execution_metrics(run_dir, task_id):
    """Read official ATIF artifacts, without treating missing evidence as failure.

    First edit means the first successful source edit visible in a tool response.
    run_command edits require EXP5_SOURCE_EDIT; unmarked shell edits are not inferred.
    Verification attempt means a marked/checkable command was issued, not that it passed.
    elapsed_s is the harness session clock, not full evaluate_task wall time.
    """
    run_dir = Path(run_dir)
    trace_path = run_dir / 'harness' / 'traces' / f'trace_{task_id}.json'
    verification_path = run_dir / 'harness' / 'test_outputs' / f'{task_id}.log'
    values = dict(first_source_edit_seconds=None, agent_verification_attempted=None,
                  first_agent_verification_seconds=None, trace_path=None,
                  verification_output_path=None,
                  execution_metrics_note='No saved trace available; timing and agent verification are unknown.')
    if verification_path.is_file():
        values['verification_output_path'] = str(verification_path.relative_to(run_dir))
    if not trace_path.is_file():
        return values
    values['trace_path'] = str(trace_path.relative_to(run_dir))
    trace = json.loads(trace_path.read_text(encoding='utf-8'))
    if not isinstance(trace, dict) or not isinstance(trace.get('steps'), list):
        values['execution_metrics_note'] = 'Unrecognized trace schema; execution metrics unknown.'
        return values
    values['agent_verification_attempted'] = False
    values['execution_metrics_note'] = ('Observed successful edit_file/write_file or marked shell edit; '
        'unmarked shell edits may be missed. Test detection uses EXP5_VERIFY or pytest/unittest commands. '
        'No observed edit does not prove that source was unchanged. Attempts do not imply success.')
    edit_times, check_times = [], []
    def source_path(value):
        name = str(value or '').replace('\\', '/')
        if name.startswith('/workspace/'):
            name = name[len('/workspace/'):]
        parts = name.split('/')
        base = parts[-1]
        return bool(name and not name.startswith('/') and '..' not in parts and
                    not any(part in ('tests', 'test', '__pycache__', '.git') for part in parts) and
                    not base.startswith(('test_', 'repro')) and not base.endswith(('_test.py', '.patch')))
    for step in trace['steps']:
        observation = step.get('observation') or {}
        content = observation.get('content', {})
        if isinstance(content, str):
            try:
                content = json.loads(content)
            except (ValueError, TypeError):
                content = {}
        if not isinstance(content, dict):
            content = {}
        calls = step.get('tool_calls') or []
        for call in calls:
            name = call.get('function_name')
            args = call.get('arguments') or {}
            if not isinstance(args, dict):
                continue
            elapsed = (call.get('extra') or {}).get('elapsed_s', (step.get('extra') or {}).get('elapsed_s'))
            elapsed = float(elapsed) if isinstance(elapsed, (int, float)) and elapsed >= 0 else None
            command = str(args.get('command', ''))
            checking = name == 'run_command' and (bool(re.search(r'(?m)^\s*# EXP5_VERIFY\s*$', command)) or
                        bool(re.search(r'\bpytest\b|\bpython[0-9.]*\s+-m\s+unittest\b', command)))
            if checking:
                values['agent_verification_attempted'] = True
                if elapsed is not None:
                    check_times.append(elapsed)
            # A single matching observation can prove success. Multiple calls in
            # one step are not attributed without a matching response identity.
            observed_name = (observation.get('extra') or {}).get('tool_name')
            matched = len(calls) == 1 and observed_name in (None, name)
            success = matched and content.get('status') == 'ok'
            direct_edit = name in ('edit_file', 'write_file') and source_path(args.get('filepath'))
            shell_edit = name == 'run_command' and bool(re.search(r'(?m)^\s*# EXP5_SOURCE_EDIT\s*$', command))
            if success and (direct_edit or shell_edit) and elapsed is not None:
                completed = (observation.get('extra') or {}).get('elapsed_s', elapsed)
                edit_times.append(float(completed) if isinstance(completed, (int, float)) and completed >= 0 else elapsed)
    values['first_source_edit_seconds'] = round(min(edit_times), 6) if edit_times else None
    values['first_agent_verification_seconds'] = round(min(check_times), 6) if check_times else None
    return values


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
        'observed_source_edit_tasks': sum(r.get('first_source_edit_seconds') is not None for r in rows),
        'mean_first_source_edit_seconds_observed': (sum(r['first_source_edit_seconds'] for r in rows if r.get('first_source_edit_seconds') is not None) / sum(r.get('first_source_edit_seconds') is not None for r in rows)) if any(r.get('first_source_edit_seconds') is not None for r in rows) else None,
        'agent_verification_attempted_tasks': sum(r.get('agent_verification_attempted') is True for r in rows),
        'agent_verification_unknown_tasks': sum(r.get('agent_verification_attempted') is None for r in rows),
        'saved_verification_output_tasks': sum(bool(r.get('verification_output_path')) for r in rows),
        'duration_definition': 'Wall time around evaluate_task, including setup and verification; excludes model startup.',
    }


def export_reports(run_dir, rows, expected_tasks):
    run_dir = Path(run_dir)
    fields = ['instance_id', 'repo', 'resolved', 'duration', 'harness_duration',
              'patch_chars', 'patch_status', 'agent_timed_out', 'exit_code',
              'tool_calls', 'first_source_edit_seconds', 'agent_verification_attempted',
              'first_agent_verification_seconds', 'trace_path', 'verification_output_path',
              'execution_metrics_note', 'errors', 'log_path']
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
            try:
                row.update(execution_metrics(run_dir, task.instance_id))
            except Exception as exc:
                row.update(first_source_edit_seconds=None, agent_verification_attempted=None,
                           first_agent_verification_seconds=None, trace_path=None,
                           verification_output_path=None,
                           execution_metrics_note=f'Trace reporting unavailable: {type(exc).__name__}: {exc}')
                row['errors'].append(row['execution_metrics_note'])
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
