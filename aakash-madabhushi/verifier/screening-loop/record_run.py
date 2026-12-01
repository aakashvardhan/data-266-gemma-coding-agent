"""Record one finished screening run and compute its paired keep decision."""

import argparse
from hashlib import file_digest, sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re
from zipfile import ZipFile

from build_grpo_screening import ADAPTER, AGENT_ADAPTER_SETTING, SUBMISSION_FILES
from outcomes import compare, summarize, task_outcome


HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / 'benchmark-24/task-manifest.json'
MANIFEST_HASH = 'f86b9cfbc50fec0d7159f9e5843640f0c84f8ecaca80eecab74821d8a9a4907c'
OUTCOME_KEYS = ('solved', 'assertion_fail', 'runner_error', 'apply_fail', 'empty')
CHANGES = (
    'control', 'first-edit instruction', 'budget split between tools', 'include_thoughts',
    'thinking budget', 'targeted-test instruction', 'retry after a failing targeted test',
    'selection between candidates', 'patch capture', 'diff format',
    'GRPO adapter',
)
NORMAL_STOPS = re.compile(
    r'patch submitted|completed|Agent completed execution without calling submit_patch\.'
    r'|Agent exceeded session timeout \([\d.]+ min\)'
    r'|Agent exceeded tool call budget \(\d+ calls\)'
    r'|Agent exceeded turns budget \(\d+ turns\)'
    r'|Agent exceeded maximum allowed LLM turns'
)
MODEL_CONTEXT_LIMIT = 32768
MODEL_CONTEXT_CONFIG_SHA256 = 'bc868be99ae061c1f8d42dc35edca3837e6cce6202bdd6ffeb9e23c073f28fe7'
MODEL_CONTEXT_STOP = re.compile(
    r'Sandbox execution error: litellm\.ContextWindowExceededError: litellm\.BadRequestError: '
    rf"ContextWindowExceededError: OpenAIException - This model's maximum context length is {MODEL_CONTEXT_LIMIT} tokens\. "
    r'However, you requested (?P<output>\d+) output tokens and your prompt contains at least '
    r'(?P<input>\d+) input tokens, for a total of at least (?P<total>\d+) tokens\. '
    r'Please reduce the length of the input prompt or the number of requested output tokens\. '
    r'\(parameter=input_tokens, value=(?P=input)\)'
)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def is_model_context_stop(run, max_output_tokens):
    match = MODEL_CONTEXT_STOP.fullmatch(run['stop_reason'])
    if match is None or run['timed_out'] or run['source'] not in {None, 'recovered_at_deadline'}:
        return False
    output_tokens, input_tokens, total_tokens = map(int, match.group('output', 'input', 'total'))
    return output_tokens == max_output_tokens and total_tokens == output_tokens + input_tokens > MODEL_CONTEXT_LIMIT


def matched_grpo_control(config, submission):
    agent_hashes = config['agent_config_sha256']
    adapter = config['grpo_adapter']
    with ZipFile(submission) as archive:
        names = archive.namelist()
        if len(names) != len(SUBMISSION_FILES) or set(names) != set(SUBMISSION_FILES):
            raise ValueError('The screened submission archive does not match the allowed files')
        agent = archive.read('agent.yaml')
        archived_hashes = {name: sha256(archive.read(name)).hexdigest() for name in agent_hashes}
        serving_config = json.loads(archive.read(f'adapters/{ADAPTER}/adapter_config.json'))
        with archive.open(f'adapters/{ADAPTER}/adapter_model.safetensors') as weights:
            weights_sha256 = file_digest(weights, 'sha256').hexdigest()
    if serving_config != adapter['serving_config'] or weights_sha256 != adapter['weights_sha256']:
        raise ValueError('The screened submission archive does not contain the verified adapter')
    suffix = AGENT_ADAPTER_SETTING.encode()
    if not agent.endswith(suffix) or archived_hashes != agent_hashes:
        raise ValueError('The screened agent config does not match the registered GRPO adapter')
    original_agent = sha256(agent.removesuffix(suffix)).hexdigest()
    control = {key: value for key, value in config.items() if key not in {'grpo_adapter', 'submission_sha256'}}
    control.update(lora_enabled=False, agent_config_sha256=agent_hashes | {'agent.yaml': original_agent})
    digest = sha256((json.dumps(control, indent=2) + '\n').encode()).hexdigest()
    if digest != MODEL_CONTEXT_CONFIG_SHA256:
        raise ValueError('The GRPO screening configuration differs from the pinned control beyond the adapter')
    return digest


def replay_provenance(generation, replay, notebook, scorer):
    evidence = read_json(replay / 'replay-provenance.json')
    if evidence['generation_sha256'] != sha256((generation / 'generation-metrics.json').read_bytes()).hexdigest():
        raise ValueError('The verifier scored a different generation run')
    config_bytes = (generation / 'effective_config.json').read_bytes()
    config = json.loads(config_bytes)
    script = scorer.read_bytes()
    bindings = {'GENERATION_REF': 'generation_ref', 'GENERATION_SHA': 'generation_sha256',
                'PROTOCOL_SHA': 'protocol_sha256'}
    if any(f'{constant} = {evidence[key]!r}'.encode() not in script.splitlines()
           for constant, key in bindings.items()):
        raise ValueError('The scorer script does not match the replay provenance')
    provenance = evidence | {
        'bundle_sha256': config['generation_inputs_sha256'],
        'notebook_sha256': sha256(notebook.read_bytes()).hexdigest(),
        'scorer_sha256': sha256(script).hexdigest(),
    }
    if config.get('grpo_adapter'):
        adapter = config['grpo_adapter']
        probe_bytes = (generation / 'grpo-adapter-probe.json').read_bytes()
        probe = json.loads(probe_bytes)
        if (config.get('lora_enabled') is not True or probe.get('changed') is not True
                or probe.get('weights_sha256') != adapter['weights_sha256']):
            raise ValueError('The GRPO screening run did not prove adapter activation')
        submission = generation.parent / 'submission.zip'
        submission_sha256 = sha256(submission.read_bytes()).hexdigest()
        if submission_sha256 != config.get('submission_sha256'):
            raise ValueError('The saved submission archive differs from the screened package')
        provenance.update(grpo_adapter_sha256=adapter['weights_sha256'],
                          grpo_probe_sha256=sha256(probe_bytes).hexdigest(),
                          grpo_training_ref=adapter['ref'], submission_sha256=submission_sha256,
                          grpo_control_config_sha256=matched_grpo_control(config, submission),
                          grpo_effective_config_sha256=sha256(config_bytes).hexdigest())
    for key, value in provenance.items():
        if key.endswith('_sha256') and not re.fullmatch(r'[0-9a-f]{64}', value):
            raise ValueError(f'Invalid {key}')
    return provenance


def checked_outcomes(manifest, generation, replay, audit, *, provenance=None, strict_context_config=False):
    generated = read_json(generation / 'generation-metrics.json')
    config = (generation / 'effective_config.json').read_bytes()
    digest = sha256(config).hexdigest()
    matched_adapter = (provenance and provenance.get('grpo_control_config_sha256') == MODEL_CONTEXT_CONFIG_SHA256
                       and provenance.get('grpo_effective_config_sha256') == digest)
    # Recognize verified vLLM 32K context-overflow stops using the run's own configured max_output_tokens.
    parsed_config = json.loads(config)
    max_output_tokens = None
    if not strict_context_config or digest == MODEL_CONTEXT_CONFIG_SHA256 or matched_adapter:
        max_output_tokens = parsed_config.get('sampling', {}).get('max_output_tokens')
    scored = read_json(replay / 'replay-metrics.json')
    if len(generated) != len(manifest):
        raise ValueError('Generation records do not cover the whole screening set')
    scores = {row['instance_id']: row for row in scored}
    if len(scores) != len(scored) or any(row['arm'] != 'candidate' for row in scored):
        raise ValueError('Expected one candidate replay per non-empty diff')
    rows = []
    for task, run in zip(manifest, generated, strict=True):
        issue = task['instance_id']
        for key in ('instance_id', 'repo', 'base_commit'):
            if run[key] != task[key]:
                raise ValueError(f'{issue}: generation does not match its frozen task')
        has_patch = run['patch_sha256'] is not None
        diff = (generation / issue / 'a1.diff').read_bytes()
        patch_hash = sha256(diff).hexdigest() if diff else None
        if (patch_hash != run['patch_sha256'] or not isinstance(run['timed_out'], bool)
                or run['timed_out'] != run['stop_reason'].startswith('Agent exceeded session timeout')):
            raise ValueError(f'{issue}: invalid generation record')
        if not NORMAL_STOPS.fullmatch(run['stop_reason']) and not is_model_context_stop(run, max_output_tokens):
            raise ValueError(f"{issue}: audit generation failure before scoring ({run['stop_reason']})")
        score = scores.pop(issue, None)
        if has_patch and score is not None:
            for key in ('repo', 'base_commit'):
                if score[key] != task[key]:
                    raise ValueError(f'{issue}: replay does not match its frozen checkout')
        outcome = task_outcome(run, score)
        if outcome['label'] == 'runner_error':
            note = audit.get(issue, {})
            if note.get('cause') not in {'candidate', 'unresolved'} or not note.get('reason'):
                raise ValueError(f'{issue}: audit runner logs and repair setup errors before scoring')
            outcome['runner_audit'] = note
        if not isfinite(outcome['total_seconds']) or outcome['total_seconds'] < 0:
            raise ValueError(f'{issue}: invalid runtime')
        rows.append(outcome)
    if scores:
        raise ValueError('Replay contains tasks outside the frozen screening set')
    return rows


def stop_reason(records, cap_hours, holdout_reserve_hours=0, next_screening_hours=0,
                unscored_gpu_hours=0):
    hours = (cap_hours, holdout_reserve_hours, next_screening_hours, unscored_gpu_hours)
    if any(not isfinite(value) or value < 0 for value in hours) or cap_hours == 0:
        raise ValueError('Supply a positive GPU-hour cap and nonnegative measurements and estimates')
    iterations = records[1:]
    if len(iterations) >= 3 and not any(r['decision']['kept'] for r in iterations[-3:]):
        return 'three consecutive iterations without a kept change'
    if len(iterations) >= 6:
        return 'six screening iterations'
    spent_hours = sum(record['gpu_seconds'] for record in records) / 3600 + unscored_gpu_hours
    if spent_hours >= cap_hours or spent_hours + holdout_reserve_hours + next_screening_hours > cap_hours:
        return 'GPU-hour cap'
    return None


def markdown_row(record):
    stats = record['stats']
    decision = record['decision']
    comparison = '—' if decision is None else (
        f"{len(decision['wins'])}/{len(decision['losses'])} (net {decision['net']:+d})"
    )
    solved = f"{stats['solved']} ({stats['solved_submitted_only']} submitted)"
    fields = [
        record['iteration'], record['commit'], record['kaggle_run_id'], record['change'], solved,
        *[stats[key] for key in OUTCOME_KEYS[1:]], stats['recovered'], comparison,
        f"{stats['mean_seconds']:.2f}", f"{stats['p90_seconds']:.2f}",
        'control' if decision is None else ('yes' if decision['kept'] else 'no'),
    ]
    return '| ' + ' | '.join(map(str, fields)) + ' |\n'


def append_run(ledger, markdown, manifest, rows, commit, run_id, change, gpu_seconds,
               provenance, rescore_reason=None):
    if not re.fullmatch(r'[a-f0-9]{40}', commit) or not re.fullmatch(r'[1-9][0-9]*', run_id):
        raise ValueError('Record the full source commit and numeric Kaggle output ID')
    if change not in CHANGES or not isfinite(gpu_seconds) or gpu_seconds <= 0:
        raise ValueError('Record one allowed change and a positive measured GPU duration')
    if (change == 'GRPO adapter') != ('grpo_adapter_sha256' in provenance):
        raise ValueError('GRPO screening requires its activated training artifact provenance')
    ids = [task['instance_id'] for task in manifest]
    old = read_json(ledger) if ledger.exists() else []
    recorded = next((record for record in old if record['kaggle_run_id'] == run_id), None)
    if recorded is not None:
        if (recorded['commit'], recorded['change'], recorded['gpu_seconds']) != (commit, change, gpu_seconds):
            raise ValueError('Experiment metadata differs from the recorded Kaggle output')
        if recorded['outcomes'] == rows and recorded['provenance'] == provenance:
            update_table(markdown, old)
            return recorded
        if not rescore_reason:
            raise ValueError('Record the evaluator repair before replacing a replay score')
        for key in ('generation_ref', 'generation_sha256', 'bundle_sha256', 'notebook_sha256'):
            if recorded['provenance'][key] != provenance[key]:
                raise ValueError(f'Re-score must preserve {key}')
        replay_keys = {'label', 'total_seconds', 'test_exit_code', 'runner_audit'}
        for previous, new in zip(recorded['outcomes'], rows, strict=True):
            if {key: value for key, value in previous.items() if key not in replay_keys} != {
                key: value for key, value in new.items() if key not in replay_keys
            }:
                raise ValueError('Re-score must use the same frozen generation evidence')
        recorded.setdefault('rescores', []).append(
            {'reason': rescore_reason, 'previous_stats': recorded['stats'], 'previous_outcomes': recorded['outcomes'],
             'previous_provenance': recorded['provenance']}
        )
        recorded.update(stats=summarize(ids, rows), outcomes=rows, provenance=provenance)
        write_ledger(ledger, markdown, old)
        return recorded
    if rescore_reason:
        raise ValueError('Only an existing Kaggle output can be re-scored')
    if (not old) != (change == 'control'):
        raise ValueError('A fresh control must be the first entry')
    stats = summarize(ids, rows)
    decision = None
    if old:
        best = next(record for record in reversed(old)
                    if record['decision'] is None or record['decision']['kept'])
        if best['provenance']['protocol_sha256'] != provenance['protocol_sha256']:
            raise ValueError('Re-score the current best with this verifier before comparing')
        decision = compare(ids, best['outcomes'], rows) | {'best_iteration': best['iteration']}
        if change == 'GRPO adapter':
            decision['fewer_empty'] = stats['empty'] < best['stats']['empty']
    record = {
        'iteration': len(old), 'commit': commit, 'kaggle_run_id': run_id, 'change': change,
        'gpu_seconds': gpu_seconds, 'stats': stats, 'decision': decision, 'outcomes': rows, 'provenance': provenance,
    }
    write_ledger(ledger, markdown, [*old, record])
    return record


def write_ledger(ledger, markdown, records):
    table = render_table(markdown.read_text(encoding='utf-8'), records)
    temp = ledger.with_suffix('.tmp')
    temp.write_text(json.dumps(records, indent=2) + '\n', encoding='utf-8')
    temp.replace(ledger)
    update_table(markdown, records, table)


def render_table(text, records):
    start = '<!-- screening-run-table -->\n'
    end = '<!-- end-screening-run-table -->'
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError('Run table markers are missing or ambiguous')
    prefix, _, rest = text.partition(start)
    body, separator, suffix = rest.partition(end)
    header = body.lstrip('\n').splitlines(keepends=True)[:2]
    if not separator or len(header) != 2 or not header[0].startswith('| iter | commit | Kaggle run ID |'):
        raise ValueError('Run table headers or markers are incomplete')
    return prefix + start + '\n' + ''.join(header) + ''.join(map(markdown_row, records)) + '\n' + end + suffix


def update_table(markdown, records, rendered=None):
    table = rendered if rendered is not None else render_table(markdown.read_text(encoding='utf-8'), records)
    temp = markdown.with_suffix('.tmp')
    temp.write_text(table, encoding='utf-8')
    temp.replace(markdown)


def log_gpu_spend(path, run_id, gpu_seconds):
    valid_id = re.fullmatch(r'[1-9][0-9]*|colab:[A-Za-z0-9._-]+', run_id or '')
    if not valid_id or not isfinite(gpu_seconds) or gpu_seconds <= 0:
        raise ValueError('Record the numeric Kaggle output ID (or colab:<session>) and its positive GPU seconds')
    spent = read_json(path) if path.exists() else {}
    if run_id in spent and not isclose(spent[run_id], gpu_seconds, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError('This output ID has a different GPU duration on record')
    spent[run_id] = gpu_seconds
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(spent, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('generation', type=Path, nargs='?')
    parser.add_argument('replay', type=Path, nargs='?')
    parser.add_argument('--commit')
    parser.add_argument('--run-id')
    parser.add_argument('--change', choices=CHANGES)
    parser.add_argument('--gpu-seconds', type=float,
                        help='Wall seconds from the Kaggle run log multiplied by allocated GPUs')
    parser.add_argument('--runner-audit', type=Path)
    parser.add_argument('--rescore-reason', help='Evaluator correction and corrected replay run reference')
    parser.add_argument('--generation-notebook', type=Path)
    parser.add_argument('--scorer-script', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-next-gpu-hours', type=float, help='Check stop rules before a planned run')
    mode.add_argument('--record-unscored-gpu', action='store_true', help='Record GPU usage of a failed or partial run')
    parser.add_argument('--gpu-cap-hours', type=float)
    parser.add_argument('--holdout-reserve-hours', type=float)
    args = parser.parse_args()
    ledger_path = HERE / 'ledger.json'
    gpu_path = HERE / 'gpu-spend.json'
    if args.record_unscored_gpu:
        if args.gpu_seconds is None:
            parser.error('--record-unscored-gpu requires --run-id and --gpu-seconds')
        log_gpu_spend(gpu_path, args.run_id, args.gpu_seconds)
        raise SystemExit(0)
    if args.check_next_gpu_hours is not None:
        if args.gpu_cap_hours is None or args.holdout_reserve_hours is None or args.holdout_reserve_hours < 0:
            parser.error('The launch check needs --gpu-cap-hours and a nonnegative --holdout-reserve-hours')
        records = read_json(ledger_path) if ledger_path.exists() else []
        known_ids = {record['kaggle_run_id'] for record in records}
        extra = read_json(gpu_path) if gpu_path.exists() else {}
        unscored = sum(seconds for run_id, seconds in extra.items() if run_id not in known_ids) / 3600
        stop = stop_reason(records, args.gpu_cap_hours, args.holdout_reserve_hours,
                           args.check_next_gpu_hours, unscored)
        print(stop or 'Within screening stop rules')
        raise SystemExit(1 if stop else 0)
    if None in (args.generation, args.replay, args.commit, args.run_id, args.change, args.gpu_seconds,
                args.generation_notebook, args.scorer_script):
        parser.error('Recording a run requires generation, replay, commit, run ID, change, GPU seconds, '
                     '--generation-notebook and --scorer-script')
    prior_spend = read_json(gpu_path).get(args.run_id) if gpu_path.exists() else None
    if prior_spend is not None and not isclose(prior_spend, args.gpu_seconds, rel_tol=1e-9, abs_tol=1e-6):
        parser.error('GPU seconds differ from the usage already logged for this output')
    if sha256(MANIFEST.read_bytes()).hexdigest() != MANIFEST_HASH:
        raise ValueError('Screening manifest hash changed')
    tasks = read_json(MANIFEST)['ordered_tasks']
    audit = read_json(args.runner_audit) if args.runner_audit else {}
    provenance = replay_provenance(args.generation, args.replay, args.generation_notebook, args.scorer_script)
    normalized = checked_outcomes(tasks, args.generation, args.replay, audit, provenance=provenance)
    recorded = append_run(ledger_path, HERE / 'runs.md', tasks, normalized,
                          args.commit, args.run_id, args.change, args.gpu_seconds, provenance, args.rescore_reason)
    print(json.dumps({key: value for key, value in recorded.items() if key != 'outcomes'}, indent=2))
