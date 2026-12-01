"""Disjoint 24-task split selection, ATIF trace masking, and verified dataset builder for ReST-EM."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from build_grpo_preflight import validate_split
from build_grpo_reward import touches_protected_test_harness


REST_EM_RANKING_SEED = 'data266-rest-em-train-24-v1'
REST_EM_TRAIN_TARGET = 24
REST_EM_QUOTAS = {
    'fastapi/fastapi': 12,
    'Textualize/rich': 12,
}
REST_EM_MIN_DISTINCT_ISSUES = 6
REST_EM_MIN_TRAJECTORIES = 10
DEFAULT_MAX_OBS_CHARS = 4000
DEFAULT_MAX_SEQ_LEN = 12288
DEFAULT_MIN_ASSISTANT_TOKENS = 16


def rank_disjoint_candidates(
    catalog: list[dict[str, Any]],
    screening: dict[str, Any],
    holdout: dict[str, Any],
    *,
    ranking_seed: str = REST_EM_RANKING_SEED,
    allowed_repos: tuple[str, ...] = tuple(REST_EM_QUOTAS),
) -> list[dict[str, Any]]:
    """Deterministically rank all eligible training tasks strictly disjoint from screening/holdout/pilot."""
    reserved_rows = list(screening['ordered_tasks']) + list(holdout['ordered_tasks'])
    reserved_ids = {row['instance_id'] for row in reserved_rows}
    for split in (screening, holdout):
        for field in ('pilot_ids', 'excluded_task_ids', 'previously_excluded_task_ids'):
            reserved_ids.update(split.get(field, ()))
    by_id = {row['instance_id']: row for row in catalog}
    reserved_checkouts = {(row['repo'], row['base_commit']) for row in reserved_rows}
    for issue in reserved_ids:
        if issue in by_id:
            reserved_checkouts.add((by_id[issue]['repo'], by_id[issue]['base_commit']))

    allowed = set(allowed_repos)
    scored = []
    for row in catalog:
        issue = row['instance_id']
        checkout = (row['repo'], row['base_commit'])
        if row['repo'] not in allowed:
            continue
        if issue in reserved_ids or checkout in reserved_checkouts:
            continue
        if not str(row.get('patch', '')).strip():
            continue
        key = sha256(f'{ranking_seed}|{issue}'.encode('utf-8')).hexdigest()
        scored.append((key, row))

    scored.sort(key=lambda item: (item[0], item[1]['instance_id']))
    ordered = []
    seen_checkouts = set()
    for _, row in scored:
        checkout = (row['repo'], row['base_commit'])
        if checkout in seen_checkouts:
            continue
        seen_checkouts.add(checkout)
        ordered.append({
            'instance_id': row['instance_id'],
            'repo': row['repo'],
            'base_commit': row['base_commit'],
        })
    validate_split(ordered, screening, holdout, catalog)
    return ordered


def select_quota_tasks(
    ranked_candidates: list[dict[str, Any]],
    quotas: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Take the first quota[repo] tasks per repository while preserving global ranking order."""
    target_quotas = dict(REST_EM_QUOTAS if quotas is None else quotas)
    counts = {repo: 0 for repo in target_quotas}
    selected = []
    for row in ranked_candidates:
        repo = row['repo']
        if repo in target_quotas and counts[repo] < target_quotas[repo]:
            selected.append(row)
            counts[repo] += 1
    return selected


def diff_touched_files(diff_body: str) -> list[str]:
    """Extract normalized target file paths modified or created by a unified diff."""
    files = []
    seen = set()
    for line in diff_body.splitlines():
        candidate = None
        if line.startswith('diff --git '):
            parts = line.split()
            if len(parts) >= 4:
                candidate = parts[3]
        elif line.startswith('+++ '):
            raw = line[4:].split('\t', 1)[0].strip()
            if raw and raw != '/dev/null':
                candidate = raw
        if not candidate:
            continue
        cleaned = candidate.strip('"')
        if cleaned.startswith(('a/', 'b/')):
            cleaned = cleaned[2:]
        cleaned = cleaned.lstrip('/')
        while cleaned.startswith('./'):
            cleaned = cleaned[2:]
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            files.append(cleaned)
    return files


def diff_touches_package_source(diff_body: str) -> bool:
    """Return True iff the diff edits at least one real package Python source file (not scratch repro*.py)."""
    if not diff_body or not diff_body.strip():
        return False
    if touches_protected_test_harness(diff_body):
        return False
    files = diff_touched_files(diff_body)
    return any('/' in path and path.endswith('.py') for path in files)


def _format_tool_calls(tool_calls: list[dict[str, Any]]) -> str:
    rendered = []
    for call in tool_calls:
        fn = call.get('function_name') or call.get('name') or ''
        args = call.get('arguments')
        if not isinstance(args, dict):
            args = {}
        payload = json.dumps({'name': fn, 'arguments': args}, sort_keys=True, ensure_ascii=False)
        rendered.append(f'<tool_call>\n{payload}\n</tool_call>')
    return '\n'.join(rendered)


def _truncate_observation(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head - 32
    if tail <= 0:
        return text[:max_chars]
    return f'{text[:head]}\n...[truncated {len(text) - max_chars} chars]...\n{text[-tail:]}'


def atif_to_messages(
    trace: dict[str, Any],
    *,
    max_obs_chars: int = DEFAULT_MAX_OBS_CHARS,
) -> list[dict[str, str]]:
    """Convert an ATIF-v1.7 agent trace into an ordered list of chat messages (system/user/assistant/tool)."""
    if not isinstance(trace, dict) or not isinstance(trace.get('steps'), list):
        raise ValueError('ATIF trace must be a dict containing a steps list')
    messages: list[dict[str, str]] = []
    for step in trace['steps']:
        source = step.get('source')
        msg = (step.get('message') or '').strip()
        if source == 'system':
            if msg:
                messages.append({'role': 'system', 'content': msg})
        elif source == 'user':
            if msg:
                messages.append({'role': 'user', 'content': msg})
        elif source == 'agent':
            parts = []
            if msg:
                parts.append(msg)
            tool_calls = step.get('tool_calls') or []
            if tool_calls:
                parts.append(_format_tool_calls(tool_calls))
            asst_content = '\n'.join(parts).strip()
            if asst_content:
                messages.append({'role': 'assistant', 'content': asst_content})
            obs = step.get('observation')
            if isinstance(obs, dict):
                obs_content = str(obs.get('content', '')).strip()
                if obs_content:
                    messages.append({
                        'role': 'user',
                        'content': f'<tool_response>\n{_truncate_observation(obs_content, max_obs_chars)}\n</tool_response>',
                    })
    if not any(m['role'] == 'assistant' for m in messages):
        raise ValueError('ATIF trace contains no assistant turns')
    return messages


def _render_chat_ids(tokenizer: Any, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> list[int]:
    if not messages:
        return []
    import inspect
    kwargs: dict[str, Any] = {'tokenize': True, 'add_generation_prompt': add_generation_prompt}
    try:
        sig = inspect.signature(tokenizer.apply_chat_template)
        if 'enable_thinking' in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            kwargs['enable_thinking'] = False
    except (TypeError, ValueError):
        pass
    encoded = tokenizer.apply_chat_template(messages, **kwargs)
    if isinstance(encoded, dict):
        encoded = encoded['input_ids']
    if hasattr(encoded, 'tolist'):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(tok) for tok in encoded]


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def _render_chat_text(tokenizer: Any, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> str:
    import inspect
    kwargs: dict[str, Any] = {'tokenize': False, 'add_generation_prompt': add_generation_prompt}
    try:
        sig = inspect.signature(tokenizer.apply_chat_template)
        if 'enable_thinking' in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            kwargs['enable_thinking'] = False
    except (TypeError, ValueError):
        pass
    return str(tokenizer.apply_chat_template(messages, **kwargs))


def _tokenize_by_char_spans(messages: list[dict[str, str]], tokenizer: Any) -> tuple[list[int], list[int]]:
    """Fallback exact assistant masking via full-conversation text rendering + offset mapping."""
    full_text = _render_chat_text(tokenizer, messages, add_generation_prompt=False)
    spans: list[tuple[int, int]] = []
    cursor = 0
    for msg in messages:
        content = msg['content']
        pos = full_text.find(content, cursor)
        if pos < 0:
            raise ValueError(f'Rendered chat template did not contain {msg["role"]} message content')
        end = pos + len(content)
        if msg['role'] == 'assistant':
            spans.append((pos, end))
        cursor = end

    encoded = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = [int(t) for t in encoded['input_ids']]
    offsets = encoded['offset_mapping']
    labels = [-100] * len(input_ids)
    span_idx = 0
    for tok_i, (t_start, t_end) in enumerate(offsets):
        if t_end <= t_start:
            continue
        while span_idx < len(spans) and spans[span_idx][1] <= t_start:
            span_idx += 1
        if span_idx < len(spans) and t_start >= spans[span_idx][0] and t_end <= spans[span_idx][1]:
            labels[tok_i] = input_ids[tok_i]
    return input_ids, labels


def tokenize_assistant_masked(
    messages: list[dict[str, str]],
    tokenizer: Any,
    *,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    min_assistant_tokens: int = DEFAULT_MIN_ASSISTANT_TOKENS,
    truncation: str = 'head',
) -> dict[str, Any]:
    """Tokenize multi-turn chat messages with exact assistant-only masking (-100 on all non-assistant tokens).

    truncation='head' keeps prev_ids[:max_seq_len] (legacy).
    truncation='tail_preserve' preserves the initial non-assistant prompt prefix (system+user) plus the
    final turns up to max_seq_len so edit_file, targeted pytest, and submit_patch turns are never dropped.
    """
    if max_seq_len < 8:
        raise ValueError('max_seq_len must be >= 8')
    if min_assistant_tokens < 1:
        raise ValueError('min_assistant_tokens must be >= 1')
    if truncation not in ('head', 'tail_preserve'):
        raise ValueError("truncation must be 'head' or 'tail_preserve'")
    if not messages:
        raise ValueError('messages must be non-empty')

    first_asst = next((i for i, m in enumerate(messages) if m['role'] == 'assistant'), None)
    if first_asst is None:
        raise ValueError('messages contain no assistant turns')

    prompt_prefix_len: int | None = None
    turn_boundaries: list[int] = []
    try:
        # Render the entire initial non-assistant prefix (e.g. [system, user]) together so templates
        # that merge system into the first user turn or reject standalone [system] stay monotonic.
        prev_ids = _render_chat_ids(tokenizer, messages[:first_asst], add_generation_prompt=False)
        prompt_prefix_len = len(prev_ids)
        turn_boundaries.append(len(prev_ids))
        labels = [-100] * len(prev_ids)
        for idx in range(first_asst, len(messages)):
            role = messages[idx]['role']
            if role == 'assistant':
                prompt_ids = _render_chat_ids(tokenizer, messages[:idx], add_generation_prompt=True)
                full_ids = _render_chat_ids(tokenizer, messages[:idx + 1], add_generation_prompt=False)
                if full_ids[:len(prev_ids)] != prev_ids:
                    raise ValueError(f'Chat template broke prefix monotonicity across assistant turn {idx}')
                prefix_end = max(len(prev_ids), _common_prefix_len(prompt_ids, full_ids))
                labels.extend([-100] * (prefix_end - len(prev_ids)))
                labels.extend(full_ids[prefix_end:])
                prev_ids = full_ids
            else:
                full_ids = _render_chat_ids(tokenizer, messages[:idx + 1], add_generation_prompt=False)
                if full_ids[:len(prev_ids)] != prev_ids:
                    raise ValueError(f'Chat template broke prefix monotonicity at non-assistant turn {idx}')
                labels.extend([-100] * (len(full_ids) - len(prev_ids)))
                prev_ids = full_ids
            turn_boundaries.append(len(prev_ids))
    except Exception:
        if callable(tokenizer):
            prev_ids, labels = _tokenize_by_char_spans(messages, tokenizer)
            # First unmasked assistant token boundary approximates the initial prompt prefix.
            prompt_prefix_len = next((i for i, tok in enumerate(labels) if tok != -100), 0)
            turn_boundaries = [
                i for i in range(1, len(labels))
                if (labels[i - 1] == -100) != (labels[i] == -100)
            ]
        else:
            raise

    assert len(prev_ids) == len(labels)
    truncated = len(prev_ids) > max_seq_len
    if truncated and truncation == 'tail_preserve':
        # Keep the initial problem-statement prefix (capped to half max_seq_len so tail always has room)
        # plus a turn-aligned tail slice containing edit_file, verification tests, and submit_patch.
        keep_prefix = min(int(prompt_prefix_len or 0), max_seq_len // 2)
        keep_tail = max_seq_len - keep_prefix
        raw_tail_start = len(prev_ids) - keep_tail
        # Snap forward to the earliest clean turn boundary >= raw_tail_start when it still leaves
        # enough supervised assistant tokens, preventing mid-turn splicing right after the prefix.
        snapped_start = next((b for b in turn_boundaries if b >= raw_tail_start), raw_tail_start)
        if sum(1 for tok in labels[snapped_start:] if tok != -100) >= min_assistant_tokens:
            tail_start = snapped_start
            tail_labels = list(labels[tail_start:])
        else:
            tail_start = raw_tail_start
            tail_labels = list(labels[tail_start:])
            # Mask any partial leading assistant fragment at the cut seam if later assistant tokens suffice.
            if tail_labels and tail_labels[0] != -100:
                first_non_asst = next((i for i, tok in enumerate(tail_labels) if tok == -100), None)
                if first_non_asst is not None and sum(1 for tok in tail_labels[first_non_asst:] if tok != -100) >= min_assistant_tokens:
                    for i in range(first_non_asst):
                        tail_labels[i] = -100
        input_ids = prev_ids[:keep_prefix] + prev_ids[tail_start:]
        masked_labels = labels[:keep_prefix] + tail_labels
    else:
        input_ids = prev_ids[:max_seq_len]
        masked_labels = labels[:max_seq_len]
    assistant_tokens = sum(1 for tok in masked_labels if tok != -100)
    if assistant_tokens < min_assistant_tokens:
        raise ValueError(
            f'Insufficient unmasked assistant tokens after masking/truncation: '
            f'{assistant_tokens} < {min_assistant_tokens}'
        )
    return {
        'input_ids': input_ids,
        'labels': masked_labels,
        'total_tokens': len(input_ids),
        'assistant_tokens': assistant_tokens,
        'truncated': truncated,
    }


def _trajectory_sort_key(row: dict[str, Any]) -> tuple[int, int, int, int, str]:
    """Deterministic tie-breaker: submitted > recovered_at_deadline, fewer tool calls, earlier round/attempt."""
    source_rank = 0 if row.get('source') == 'submitted' else 1
    tool_calls = int(row.get('tool_calls') or 999)
    round_idx = int(row.get('round') or 1)
    attempt = int(row.get('attempt') or 1)
    return (source_rank, tool_calls, round_idx, attempt, str(row.get('diff_sha256') or ''))


def build_verified_rest_em_dataset(
    rollout_records: list[dict[str, Any]],
    *,
    prior_trajectories: list[dict[str, Any]] | None = None,
    min_distinct_issues: int = REST_EM_MIN_DISTINCT_ISSUES,
    min_trajectories: int = REST_EM_MIN_TRAJECTORIES,
    max_per_issue: int = 3,
    max_obs_chars: int = DEFAULT_MAX_OBS_CHARS,
    include_empty_negatives: bool = False,
    max_dpo_pairs_per_issue: int = 1,
) -> dict[str, Any]:
    """Filter verified rollouts to clean deduplicated solved trajectories + hard-negative DPO pairs.

    Each rollout record requires:
      instance_id, repo, base_commit, round, attempt, label, binary_reward,
      diff, source, tool_calls, trace (or pre-converted messages).
    """
    if max_per_issue < 1:
        raise ValueError('max_per_issue must be >= 1')

    rejected_counts = {
        'invalid_or_runner_error': 0,
        'non_solved': 0,
        'scratch_or_protected_diff': 0,
        'duplicate_diff': 0,
        'invalid_trace': 0,
        'capped_per_issue': 0,
    }

    # Preserve verified prior-round trajectories (for canonical cumulative ReST-EM pooling).
    dedup_solved: dict[tuple[str, str], dict[str, Any]] = {}
    for item in prior_trajectories or ():
        key = (item['instance_id'], item['diff_sha256'])
        existing = dedup_solved.get(key)
        if existing is None or _trajectory_sort_key(item) < _trajectory_sort_key(existing):
            dedup_solved[key] = dict(item)

    # Track real-edit assertion_fail trajectories for optional Round-2 contrastive DPO pairs.
    hard_negatives_by_issue: dict[str, list[dict[str, Any]]] = {}

    for rec in rollout_records:
        issue = rec['instance_id']
        binary = rec.get('binary_reward')
        label = rec.get('label')
        diff = rec.get('diff') or ''

        if binary is None or label == 'runner_error':
            rejected_counts['invalid_or_runner_error'] += 1
            continue
        if isinstance(binary, bool) or binary not in (0, 1):
            raise ValueError(f'{issue}: binary_reward must be 0, 1, or None')

        if not diff_touches_package_source(diff):
            if binary == 1:
                rejected_counts['scratch_or_protected_diff'] += 1
                continue
            rejected_counts['non_solved'] += 1
            if include_empty_negatives and label in ('empty', 'assertion_fail', 'apply_fail', 'timeout'):
                try:
                    neg_messages = rec['messages'] if 'messages' in rec else atif_to_messages(
                        rec['trace'], max_obs_chars=max_obs_chars,
                    )
                except ValueError:
                    continue
                hard_negatives_by_issue.setdefault(issue, []).append({
                    'instance_id': issue,
                    'repo': rec['repo'],
                    'base_commit': rec['base_commit'],
                    'round': int(rec.get('round') or 1),
                    'attempt': int(rec.get('attempt') or 1),
                    'label': label,
                    'binary_reward': 0,
                    'source': rec.get('source'),
                    'tool_calls': int(rec.get('tool_calls') or 0),
                    'diff_sha256': sha256(
                        (diff or f'{label}:r{rec.get("round", 1)}:a{rec.get("attempt", 0)}').encode('utf-8')
                    ).hexdigest(),
                    'messages': neg_messages,
                })
            continue

        diff_sha = sha256(diff.encode('utf-8')).hexdigest()
        try:
            messages = rec['messages'] if 'messages' in rec else atif_to_messages(
                rec['trace'], max_obs_chars=max_obs_chars,
            )
        except ValueError:
            rejected_counts['invalid_trace'] += 1
            continue

        entry = {
            'instance_id': issue,
            'repo': rec['repo'],
            'base_commit': rec['base_commit'],
            'round': int(rec.get('round') or 1),
            'attempt': int(rec.get('attempt') or 1),
            'label': label,
            'binary_reward': int(binary),
            'source': rec.get('source'),
            'tool_calls': int(rec.get('tool_calls') or 0),
            'diff_sha256': diff_sha,
            'messages': messages,
        }

        if binary == 1 and label == 'solved':
            key = (issue, diff_sha)
            existing = dedup_solved.get(key)
            if existing is None:
                dedup_solved[key] = entry
            else:
                rejected_counts['duplicate_diff'] += 1
                if _trajectory_sort_key(entry) < _trajectory_sort_key(existing):
                    dedup_solved[key] = entry
        else:
            rejected_counts['non_solved'] += 1
            if label == 'assertion_fail' or (
                include_empty_negatives and label in ('empty', 'apply_fail', 'timeout')
            ):
                hard_negatives_by_issue.setdefault(issue, []).append(entry)

    # Enforce per-issue cap so no single easy issue dominates M-step updates.
    by_issue: dict[str, list[dict[str, Any]]] = {}
    for entry in dedup_solved.values():
        by_issue.setdefault(entry['instance_id'], []).append(entry)

    trajectories: list[dict[str, Any]] = []
    for issue in sorted(by_issue):
        ranked = sorted(by_issue[issue], key=_trajectory_sort_key)
        kept = ranked[:max_per_issue]
        rejected_counts['capped_per_issue'] += max(0, len(ranked) - len(kept))
        trajectories.extend(kept)

    # Build deterministic contrastive DPO pairs on issues having both solved & negative trajectories.
    dpo_pairs: list[dict[str, Any]] = []
    for issue in sorted(by_issue):
        negs = hard_negatives_by_issue.get(issue)
        if not negs:
            continue
        best_pos = sorted(by_issue[issue], key=_trajectory_sort_key)[0]
        seen_neg = {}
        for neg in negs:
            if neg['diff_sha256'] not in seen_neg:
                seen_neg[neg['diff_sha256']] = neg
        ranked_negs = sorted(seen_neg.values(), key=_trajectory_sort_key)[:max(1, int(max_dpo_pairs_per_issue))]
        for neg in ranked_negs:
            dpo_pairs.append({
                'instance_id': issue,
                'repo': best_pos['repo'],
                'base_commit': best_pos['base_commit'],
                'chosen_diff_sha256': best_pos['diff_sha256'],
                'rejected_diff_sha256': neg['diff_sha256'],
                'rejected_label': neg['label'],
                'chosen_messages': best_pos['messages'],
                'rejected_messages': neg['messages'],
            })

    distinct_issues = sorted({item['instance_id'] for item in trajectories})
    gate0_reasons = []
    if len(distinct_issues) < min_distinct_issues:
        gate0_reasons.append(f'distinct_solved_issues={len(distinct_issues)} < {min_distinct_issues}')
    if len(trajectories) < min_trajectories:
        gate0_reasons.append(f'verified_trajectories={len(trajectories)} < {min_trajectories}')

    return {
        'trajectories': trajectories,
        'dpo_pairs': dpo_pairs,
        'distinct_solved_issues': distinct_issues,
        'num_distinct_solved_issues': len(distinct_issues),
        'num_trajectories': len(trajectories),
        'num_dpo_pairs': len(dpo_pairs),
        'rejected_counts': rejected_counts,
        'gate0': {
            'passed': not gate0_reasons,
            'min_distinct_issues': min_distinct_issues,
            'min_trajectories': min_trajectories,
            'reasons': gate0_reasons,
        },
    }


def write_frozen_dataset(dataset: dict[str, Any], output_dir: Path, round_num: int) -> dict[str, Any]:
    """Write frozen JSONL trajectories, optional DPO pairs, and SHA256 provenance manifest."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    traj_path = output_dir / f'rest-em-r{round_num}-dataset.jsonl'
    dpo_path = output_dir / f'rest-em-r{round_num}-dpo-pairs.jsonl'
    manifest_path = output_dir / f'rest-em-r{round_num}-manifest.json'

    traj_bytes = ''.join(
        json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n'
        for row in dataset['trajectories']
    ).encode('utf-8')
    dpo_bytes = ''.join(
        json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n'
        for row in dataset['dpo_pairs']
    ).encode('utf-8')
    traj_path.write_bytes(traj_bytes)
    dpo_path.write_bytes(dpo_bytes)

    manifest = {
        'round': round_num,
        'dataset_file': traj_path.name,
        'dataset_sha256': sha256(traj_bytes).hexdigest(),
        'dpo_pairs_file': dpo_path.name,
        'dpo_pairs_sha256': sha256(dpo_bytes).hexdigest(),
        'distinct_solved_issues': dataset['distinct_solved_issues'],
        'num_distinct_solved_issues': dataset['num_distinct_solved_issues'],
        'num_trajectories': dataset['num_trajectories'],
        'num_dpo_pairs': dataset['num_dpo_pairs'],
        'rejected_counts': dataset['rejected_counts'],
        'gate0': dataset['gate0'],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def load_frozen_dataset(manifest_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load and SHA256-verify a frozen ReST-EM dataset and its optional DPO pairs."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    root = manifest_path.parent
    traj_bytes = (root / manifest['dataset_file']).read_bytes()
    if sha256(traj_bytes).hexdigest() != manifest['dataset_sha256']:
        raise ValueError('Frozen ReST-EM trajectory JSONL digest mismatch')
    dpo_bytes = (root / manifest['dpo_pairs_file']).read_bytes()
    if sha256(dpo_bytes).hexdigest() != manifest['dpo_pairs_sha256']:
        raise ValueError('Frozen ReST-EM DPO pairs JSONL digest mismatch')
    trajectories = [json.loads(line) for line in traj_bytes.decode('utf-8').splitlines() if line.strip()]
    dpo_pairs = [json.loads(line) for line in dpo_bytes.decode('utf-8').splitlines() if line.strip()]
    return manifest, trajectories, dpo_pairs
