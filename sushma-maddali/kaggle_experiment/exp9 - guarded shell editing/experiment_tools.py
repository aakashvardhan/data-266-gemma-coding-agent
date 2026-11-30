"""Durable, dependency-free reporting for the experiment notebook."""
from __future__ import annotations

import ast
import contextlib
import csv
import hashlib
import io
import json
import logging
from pathlib import Path
import re
import shlex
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



def preserve_verification_output(result, task_dir, run_dir):
    """Save the actual harness result field, never the truncated Rich display.

    test_output is the harness's combined verifier stdout/stderr. An empty
    string is preserved as empty, distinct from an unavailable field. An exit
    code alone does not establish resolution (the harness also checks JUnit).
    """
    task_dir, run_dir = Path(task_dir), Path(run_dir)
    code = getattr(result, 'test_exit_code', None)
    output = getattr(result, 'test_output', None)
    source = 'result.test_output'
    if output is None:
        for suffix in ('.log', '.txt'):
            candidate = run_dir / 'harness/test_outputs' / (task_dir.name + suffix)
            if candidate.is_file():
                output = candidate.read_text(encoding='utf-8', errors='replace')
                source = str(candidate.relative_to(run_dir))
                break
    path = None
    if output is not None:
        if not isinstance(output, str):
            output = json.dumps(output, ensure_ascii=False, indent=2, default=str)
        path = task_dir / 'verification_output.log'
        with path.open('w', encoding='utf-8', newline='') as stream:
            stream.write(output)
    status = 'unavailable' if output is None else ('available' if output else 'empty')
    fields = dict(verification_output_path=str(path.relative_to(run_dir)) if path else None,
                  verification_output_status=status,
                  verification_output_chars=len(output) if output is not None else None,
                  verification_output_source=source if output is not None else None,
                  official_verification_attempted=True if code not in (None, -1) else None)
    write_json(task_dir / 'verification.json', {**fields, 'exit_code': code,
               'note': 'Official post-agent output; -1/absent exit code does not establish whether verification ran.'})
    return fields


def classify_command(command, scripts):
    """Best-effort shell/Python classification, with explicit uncertainty.

    This is not a shell interpreter. All commands/observations are saved even
    when opaque wrappers, dynamic scripts, or shell syntax prevent detection.
    Names such as repro.py imply likely verification, not a successful test.
    """
    python = r'(?:python(?:\d+(?:\.\d+)*)?|pypy\d*)'
    segments = re.split(r'&&|\|\||[;\n]', command)
    uncertain = False
    for segment in segments:
        try:
            tokens = shlex.split(segment, comments=True)
        except ValueError:
            # Multiline Python/heredoc is handled below; preserve uncertainty.
            uncertain = True
            continue
        for i, token in enumerate(tokens):
            # Only executable positions (not grep/echo arguments) count.
            before = tokens[:i]
            wrappers = {'env', 'timeout', 'uv', 'run', 'poetry', 'pdm', 'exec', 'command'}
            allowed_prefix = all(x in wrappers or '=' in x or
                                 re.fullmatch(r'\d+(?:\.\d+)?[smh]?', x) or
                                 x.startswith('-') for x in before)
            if not allowed_prefix:
                continue
            executable = token.rsplit('/', 1)[-1]
            if executable in ('pytest', 'py.test', 'tox', 'nox'):
                return 'test_runner', 'Test runner invoked in executable position.'
            if not re.fullmatch(python, executable):
                continue
            rest = tokens[i + 1:]
            if '-m' in rest:
                index = rest.index('-m')
                module = rest[index + 1] if index + 1 < len(rest) else ''
                if module in ('pytest', 'unittest'):
                    return 'test_runner', f'Python -m {module}.'
            if '-c' in rest:
                index = rest.index('-c')
                program = rest[index + 1] if index + 1 < len(rest) else ''
                category, reason = classify_python(program)
                if category != 'unknown':
                    return category, reason
            script = next((x for x in rest if x.endswith('.py')), None)
            if script:
                program = scripts.get(script, scripts.get(script.removeprefix('/workspace/')))
                if program is not None:
                    category, reason = classify_python(program)
                    if category != 'unknown':
                        return category, reason
                if re.search(r'(?:^|/)(?:repro|reproduce|test|check|regression)[^/]*\.py$', script, re.I):
                    return 'likely_check', 'Executed script name suggests a reproduction/test; inspect its contents.'
            uncertain = True
    # Parse whole-command inline Python and heredocs, including newlines that
    # cannot be tokenized one line at a time.
    programs = []
    try:
        tokens = shlex.split(command, comments=True)
        for i, token in enumerate(tokens[:-1]):
            if token == '-c' and i and re.fullmatch(python, tokens[i - 1].rsplit('/', 1)[-1]):
                programs.append(tokens[i + 1])
    except ValueError:
        pass
    for match in re.finditer(r"(?m)^\s*(?:.*?\s)?(?:python[\d.]*|pypy\d*)\s+-\s*<<\s*['\"]?(\w+)['\"]?[^\n]*\n", command):
        remaining = command[match.end():]
        programs.append(re.split(r'(?m)^' + re.escape(match[1]) + r'\s*$', remaining, maxsplit=1)[0])
    for program in programs:
        category, reason = classify_python(program)
        if category != 'unknown':
            return category, reason
    if uncertain:
        return 'unknown', 'Could not establish whether this execution is a check; inspect command/output.'
    if re.search(r'\b(?:bash|sh|make|just|node|npm|yarn|npx|go|cargo)\b', command):
        return 'unknown', 'Wrapper or other-language command requires manual review.'
    return 'not_check', 'No recognizable test/reproduction execution.'


def classify_python(program):
    try:
        tree = ast.parse(program)
    except (SyntaxError, ValueError):
        return 'unknown', 'Python source could not be parsed.'
    nodes = list(ast.walk(tree))
    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and
           node.func.attr in ('write_text', 'write_bytes', 'write', 'writelines')
           for node in nodes):
        return 'unknown', ('Python writes files; assertions may be edit guards rather than regression checks. '
                           'Review the command instead of counting it as verified behavior.')
    if any(isinstance(node, ast.Assert) for node in nodes):
        return 'assertion_check', 'Python contains assertions (attempt only; outcome may fail).'
    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and
           isinstance(node.func.value, ast.Name) and
           (node.func.value.id, node.func.attr) in (('pytest', 'main'), ('unittest', 'main'))
           for node in nodes):
        return 'test_runner', 'Python calls a test runner.'
    # A location/version probe alone is diagnostic, not a behavior check.
    if nodes and all(isinstance(node, (ast.Module, ast.Import, ast.ImportFrom, ast.alias,
                       ast.Expr, ast.Call, ast.Name, ast.Load, ast.Attribute, ast.Constant)) for node in nodes):
        calls = [node for node in nodes if isinstance(node, ast.Call)]
        if calls and all(isinstance(node.func, ast.Name) and node.func.id == 'print' for node in calls):
            return 'not_check', 'Import/print-only diagnostic; no behavior assertion.'
    return 'unknown', 'Python execution has no recognized test/assertion contract.'


def execution_metrics(run_dir, task_id):
    """Retain all commands and derive check evidence from actual trace contents."""
    run_dir = Path(run_dir)
    task_dir = run_dir / 'tasks' / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    trace_path = run_dir / 'harness/traces' / f'trace_{task_id}.json'
    values = dict(first_source_edit_seconds=None, agent_verification_attempted=None,
                  first_agent_verification_seconds=None, trace_path=None,
                  post_edit_verification_attempted=None, first_post_edit_verification_seconds=None,
                  first_shell_source_edit_seconds=None, confirmed_shell_source_edit_count=0,
                  file_tool_failures=0, shell_write_command_failures=0, shell_write_command_attempts=0,
                  agent_check_count=0, ambiguous_command_count=0, command_count=0,
                  command_log_path=None,
                  execution_metrics_note='No readable trace; agent-check status is unknown.')
    commands, scripts, edits, checks, shell_edits = [], {}, [], [], []
    if not trace_path.is_file():
        return values
    values['trace_path'] = str(trace_path.relative_to(run_dir))
    trace = json.loads(trace_path.read_text(encoding='utf-8'))
    if not isinstance(trace, dict) or not isinstance(trace.get('steps'), list):
        return values
    for step in trace['steps']:
        calls = step.get('tool_calls') or []
        observation = step.get('observation') or {}
        content = observation.get('content', {})
        if isinstance(content, str):
            try:
                content = json.loads(content)
            except ValueError:
                content = {}
        if not isinstance(content, dict):
            content = {}
        for call in calls:
            args = call.get('arguments') or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            if not isinstance(args, dict):
                continue
            name = call.get('function_name')
            elapsed = (call.get('extra') or {}).get('elapsed_s', (step.get('extra') or {}).get('elapsed_s'))
            elapsed = float(elapsed) if isinstance(elapsed, (int, float)) and elapsed >= 0 else None
            matched = len(calls) == 1 and (observation.get('extra') or {}).get('tool_name') in (None, name)
            success = matched and content.get('status') == 'ok'
            details = content.get('details') if isinstance(content.get('details'), dict) else {}
            stderr = content.get('stderr') or details.get('stderr') or ''
            observed_error = matched and (content.get('status') in ('error', 'failed') or
                bool(content.get('error') or content.get('error_type')) or
                'Traceback (most recent call last)' in stderr or
                content.get('exit_code', details.get('exit_code')) not in (None, 0))
            if name in ('edit_file', 'write_file') and observed_error:
                values['file_tool_failures'] += 1
            filepath = str(args.get('filepath', '')).replace('\\', '/')
            if name == 'write_file' and success:
                scripts[filepath] = str(args.get('content', ''))
            if name == 'read_file' and success and isinstance(content.get('content'), str):
                scripts[filepath] = content['content']
            if name in ('edit_file', 'write_file') and success:
                relative = filepath.removeprefix('/workspace/')
                base = relative.rsplit('/', 1)[-1]
                if relative and not relative.startswith('/') and '..' not in relative.split('/') and not (
                        set(relative.split('/')) & {'tests', 'test', '.git'}) and not (
                        base.startswith(('repro', 'test_', 'fix_', 'check_')) or base.endswith('_test.py')):
                    completed = (observation.get('extra') or {}).get('elapsed_s', elapsed)
                    if isinstance(completed, (int, float)):
                        edits.append(completed)
            if name != 'run_command':
                continue
            command = str(args.get('command', ''))
            category, reason = classify_command(command, scripts)
            write_command = bool(re.search(r'\bpython[\d.]*\b', command) and
                                 re.search(r'\.write_(?:text|bytes)\s*\(', command))
            confirmed_paths = []
            if write_command:
                values['shell_write_command_attempts'] += 1
                if observed_error:
                    values['shell_write_command_failures'] += 1
                stdout = content.get('stdout') or details.get('stdout') or ''
                evidence = patch_evidence(stdout)
                if success and not observed_error and evidence['production_file_count']:
                    confirmed_paths = evidence['production_files']
                    completed = (observation.get('extra') or {}).get('elapsed_s', elapsed)
                    values['confirmed_shell_source_edit_count'] += 1
                    if isinstance(completed, (int, float)):
                        edits.append(completed)
                        shell_edits.append(completed)
                    # Replacement guards are not behavioral test assertions.
                    if category in ('unknown', 'not_check', 'assertion_check'):
                        category, reason = 'source_edit', 'Successful Python write with a visible production-source diff; edit guards are not tests.'
            if category not in ('unknown', 'not_check', 'source_edit'):
                if elapsed is not None:
                    checks.append(elapsed)
                values['agent_check_count'] += 1
            if category == 'unknown':
                values['ambiguous_command_count'] += 1
            commands.append(dict(tool_call_id=call.get('tool_call_id'), elapsed_seconds=elapsed,
                                 command=command, classification=category, classification_reason=reason,
                                 shell_write_command=write_command, confirmed_shell_source_edit_paths=confirmed_paths,
                                 observation=observation if matched else None,
                                 unattributed_step_observation=observation if not matched else None))
    values['agent_verification_attempted'] = (True if values['agent_check_count'] else
        None if values['ambiguous_command_count'] else False)
    values['first_source_edit_seconds'] = round(min(edits), 6) if edits else None
    values['first_shell_source_edit_seconds'] = round(min(shell_edits), 6) if shell_edits else None
    values['first_agent_verification_seconds'] = round(min(checks), 6) if checks else None
    if edits:
        after_edit = [elapsed for elapsed in checks if elapsed >= min(edits)]
        values['post_edit_verification_attempted'] = (True if after_edit else
            None if values['ambiguous_command_count'] else False)
        values['first_post_edit_verification_seconds'] = round(min(after_edit), 6) if after_edit else None
    values['command_count'] = len(commands)
    target = task_dir / 'agent_commands.json'
    write_json(target, commands)
    values['command_log_path'] = str(target.relative_to(run_dir))
    values['execution_metrics_note'] = ('All run_command calls retained; runner/assertion checks detected without markers; '
        'reproduction filenames are likely checks, ambiguous executions stay unknown. Detection is not proof of '
        'success or complete coverage. Source timing covers direct file tools and successful visible Python writes '
        'with production diffs; opaque scripts, missing/truncated output and other shell edits may be missed. '
        'Shell write failure counts include scratch writes and must be inspected before attributing source-edit failures.')
    return values


def patch_evidence(patch):
    """Report obvious scratch-only patches; names alone cannot prove relevance."""
    paths = []
    for line in patch.splitlines():
        if line.startswith('diff --git '):
            try:
                name = shlex.split(line)[-1].removeprefix('b/')
            except ValueError:
                continue
            paths.append(name)
    paths = sorted(set(paths))
    def scratch(name):
        return '/' not in name and name.startswith(('repro', 'test_', 'fix_', 'check_', 'debug_'))
    source = [name for name in paths if not scratch(name) and not
              (set(name.split('/')[:-1]) & {'tests', 'test', 'testing'}) and
              not name.rsplit('/', 1)[-1].startswith('test_')]
    return dict(patch_files=paths, production_file_count=len(source), production_files=source,
                scratch_only_patch=bool(paths) and all(scratch(name) for name in paths))


def compare_arms(control_rows, candidate_rows):
    """Paired fresh exp8/exp9 screening, using identical order and verifier."""
    ids = [row['instance_id'] for row in control_rows]
    if ids != [row['instance_id'] for row in candidate_rows] or len(ids) != len(set(ids)):
        raise ValueError('Comparison requires identical unique task IDs and order')
    old = {r['instance_id'] for r in control_rows if r['resolved']}
    new = {r['instance_id'] for r in candidate_rows if r['resolved']}
    def arm(rows):
        first_edits = [r['first_source_edit_seconds'] for r in rows
                       if r.get('first_source_edit_seconds') is not None]
        return dict(resolved_tasks=sum(bool(r['resolved']) for r in rows),
                    total_duration_seconds=sum(r['duration'] for r in rows),
                    agent_timeouts=sum(bool(r['agent_timed_out']) for r in rows),
                    empty_patches=sum(r['patch_chars'] == 0 for r in rows),
                    scratch_only_patches=sum(r.get('scratch_only_patch') is True for r in rows),
                    observed_first_source_edits=len(first_edits),
                    mean_first_source_edit_seconds=sum(first_edits) / len(first_edits) if first_edits else None,
                    observed_edits_within_60_seconds=sum(t <= 60 for t in first_edits),
                    post_edit_verification_attempted=sum(r.get('post_edit_verification_attempted') is True for r in rows),
                    file_tool_failures=sum(r.get('file_tool_failures', 0) for r in rows),
                    shell_write_command_failures=sum(r.get('shell_write_command_failures', 0) for r in rows),
                    confirmed_shell_source_edits=sum(r.get('confirmed_shell_source_edit_count', 0) for r in rows),
                    post_edit_verification_unknown=sum(r.get('post_edit_verification_attempted') is None for r in rows))
    return dict(reference_experiment=8, control_type='fresh_agent_and_verification',
                comparison_environment='same_exp7_phase2_profile_for_both_arms',
                task_ids=ids, gained_tasks=sorted(new - old), lost_tasks=sorted(old - new),
                retained_successes=sorted(new & old), control=arm(control_rows), candidate=arm(candidate_rows),
                note='Editing-interface experiment, one generation per arm; all budgets/sampling/verifier unchanged. '
                     'Edit/check timing is observational, may miss shell edits, and attempts do not imply passing checks.')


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
        'saved_verification_output_tasks': sum(r.get('verification_output_status') == 'available' for r in rows),
        'empty_verification_output_tasks': sum(r.get('verification_output_status') == 'empty' for r in rows),
        'unavailable_verification_output_tasks': sum(r.get('verification_output_status', 'unavailable') == 'unavailable' for r in rows),
        'official_verification_attempted_tasks': sum(r.get('official_verification_attempted') is True for r in rows),
        'ambiguous_agent_command_tasks': sum(bool(r.get('ambiguous_command_count')) for r in rows),
        'post_edit_verification_attempted_tasks': sum(r.get('post_edit_verification_attempted') is True for r in rows),
        'post_edit_verification_unknown_tasks': sum(r.get('post_edit_verification_attempted') is None for r in rows),
        'scratch_only_patch_tasks': sum(r.get('scratch_only_patch') is True for r in rows),
        'file_tool_failures': sum(r.get('file_tool_failures', 0) for r in rows),
        'shell_write_command_failures': sum(r.get('shell_write_command_failures', 0) for r in rows),
        'confirmed_shell_source_edits': sum(r.get('confirmed_shell_source_edit_count', 0) for r in rows),
        'duration_definition': 'Wall time around evaluate_task, including setup and verification; excludes model startup.',
    }


def export_reports(run_dir, rows, expected_tasks):
    run_dir = Path(run_dir)
    fields = ['instance_id', 'repo', 'resolved', 'duration', 'harness_duration',
              'patch_chars', 'patch_status', 'agent_timed_out', 'exit_code',
              'tool_calls', 'first_source_edit_seconds', 'agent_verification_attempted',
              'first_agent_verification_seconds', 'trace_path', 'verification_output_path',
              'verification_output_status', 'verification_output_source', 'verification_output_chars',
              'official_verification_attempted', 'agent_check_count', 'ambiguous_command_count',
              'command_count', 'command_log_path', 'post_edit_verification_attempted',
              'first_post_edit_verification_seconds', 'production_file_count', 'scratch_only_patch',
              'patch_files', 'execution_metrics_note', 'errors', 'log_path']
    fields += ['first_shell_source_edit_seconds', 'confirmed_shell_source_edit_count',
               'file_tool_failures', 'shell_write_command_attempts', 'shell_write_command_failures']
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


def evaluate_tasks(tasks, evaluate, run_dir, run_fingerprint, fatal_exceptions=()):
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
                   'verification_output_path': None, 'verification_output_status': 'unavailable',
                   'verification_output_chars': None, 'verification_output_source': None,
                   'official_verification_attempted': None,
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
                            error = getattr(result, 'error', None) or getattr(result, 'error_message', None)
                            if error:
                                row['errors'].append(str(error))
                            (task_dir / 'agent.patch').write_text(patch, encoding='utf-8')
                            row.update(patch_evidence(patch))
                            # Preserve verifier text independently of trace serialization.
                            try:
                                row.update(preserve_verification_output(result, task_dir, run_dir))
                            except Exception as reporting_error:
                                row['errors'].append(f'Verification reporting error: {reporting_error}')
                            if hasattr(result, 'model_dump'):
                                # SessionTrace is not a Pydantic JSON type. Keep the
                                # task result; write_json handles opaque trace objects.
                                write_json(task_dir / 'harness_result.json', result.model_dump(mode='python'))
                        except Exception as exc:
                            if isinstance(exc, fatal_exceptions):
                                raise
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
                           agent_check_count=0, ambiguous_command_count=0,
                           command_count=0, command_log_path=None,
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
