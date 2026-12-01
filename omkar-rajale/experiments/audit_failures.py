"""Read-only audit of saved public evaluation artifacts; no model execution."""
import csv
import io
import json
import re
import zipfile
import sys
from collections import Counter
from pathlib import Path

base = Path('Reference/experiments')
sys.stdout.reconfigure(encoding='utf-8')
out = {}
sources = [
 ('Sushma_exp2', base / 'Sushma/exp2 - 31b all tasks longer budget/exp2_results'),
 ('Omkar_run2', base / 'Omkar/Run-2-thinking-1024/results/omkar_run2_complete.zip'),
 ('Omkar_run3', base / 'Omkar/Run-3-symbol-retrieval/results/omkar_run3_complete.zip'),
 ('Validation_A', base / 'Omkar/Validation-Exp2-vs-Run3/Results/validation_A_exp2_results.zip'),
 ('Validation_B', base / 'Omkar/Validation-Exp2-vs-Run3/Results/validation_B_run3_results.zip'),
]
for label, path in sources:
    if path.is_dir():
        files = {p.relative_to(path).as_posix(): p.read_bytes() for p in path.rglob('*') if p.is_file()}
    else:
        with zipfile.ZipFile(path) as z:
            files = {n: z.read(n) for n in z.namelist() if not n.endswith('/')}
    metric_name = next(n for n in files if n.endswith('task_metrics.csv'))
    rows = list(csv.DictReader(io.StringIO(files[metric_name].decode('utf-8-sig'))))
    tasks = []
    for row in rows:
        tid = row['instance_id']
        entry = dict(id=tid, resolved=row['resolved'].lower() == 'true', timeout=row['agent_timed_out'].lower() == 'true',
                     empty=int(row['patch_chars']) == 0, exit_code=int(row['exit_code']), tools=Counter(),
                     missing_arguments=0, edit_mismatches=0, tool_error_observations=0, reasoning_chars=0,
                     tool_response_chars=0, max_prompt_tokens=0, module_errors=[], verification_evidence_available=False,
                     verification_excerpt='')
        traces = [n for n in files if n.endswith(f'trace_{tid}.json')]
        if traces:
            trace = json.loads(files[traces[0]])
            for step in trace.get('steps', []):
                if step.get('source') == 'agent':
                    entry['reasoning_chars'] += len(str(step.get('message', '')))
                entry['max_prompt_tokens'] = max(entry['max_prompt_tokens'], step.get('metrics', {}).get('prompt_tokens', 0) or 0)
                for call in step.get('tool_calls', []):
                    entry['tools'][call.get('function_name', '?')] += 1
                obs = str(step.get('observation', {}).get('content', ''))
                entry['tool_response_chars'] += len(obs)
                if 'mandatory input parameters' in obs:
                    entry['missing_arguments'] += 1
                if re.search('not found|no match|not match|multiple matches', obs, re.I) and 'edit_file' in str(step.get('tool_calls', [])):
                    entry['edit_mismatches'] += 1
                if '"error"' in obs or "'error'" in obs:
                    entry['tool_error_observations'] += 1
        results = [n for n in files if n.endswith(f'tasks/{tid}/harness_result.json')]
        if results:
            result = json.loads(files[results[0]])
            test = result.get('test_output') or ''
            entry['verification_evidence_available'] = bool(test)
            entry['module_errors'] = sorted(set(re.findall(r"No module named ['\"]([^'\"]+)", test)))
            lines = [l for l in test.splitlines() if re.search(r'^E\s|FAILED |ERROR |Error:|failed,|passed', l)]
            entry['verification_excerpt'] = '\n'.join(lines)[-2200:]
        errors = row.get('errors', '')
        entry['context_failure'] = 'ContextWindowExceeded' in errors
        tasks.append(entry)
    counts = dict(tasks=len(tasks), resolved=sum(t['resolved'] for t in tasks),
                  timeout=sum(t['timeout'] for t in tasks), timeout_but_resolved=sum(t['timeout'] and t['resolved'] for t in tasks),
                  empty=sum(t['empty'] for t in tasks), context_failures=sum(t['context_failure'] for t in tasks),
                  tasks_with_missing_arguments=sum(t['missing_arguments'] > 0 for t in tasks),
                  tasks_with_edit_mismatch_signal=sum(t['edit_mismatches'] > 0 for t in tasks),
                  tasks_with_verification_output=sum(t['verification_evidence_available'] for t in tasks),
                  tasks_with_missing_test_modules=sum(bool(t['module_errors']) for t in tasks))
    out[label] = dict(counts=counts, tasks=tasks)
    print(label, json.dumps(counts))
    for t in []:  # Full task diagnostics are preserved in failure_audit.json.
        if not t['resolved']:
            print(t['id'], 'exit',t['exit_code'], 'timeout',t['timeout'], 'empty',t['empty'], 'badargs',t['missing_arguments'],
                  'edit_mismatch', t['edit_mismatches'], 'context',t['context_failure'], 'prompt',t['max_prompt_tokens'],
                  'tools',dict(t['tools']), 'modules',t['module_errors'])
            if t['verification_excerpt']:
                print(t['verification_excerpt'][:1000])
(base / 'Omkar/failure_audit.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
