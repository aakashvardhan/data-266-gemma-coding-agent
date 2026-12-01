"""Per-arm turn statistics from Kaggle result traces.
Usage: python3 batching_stats.py <run_dir>   (candidate = <run>/harness/traces, control slot = <run>/control_exp3/harness/traces)
"""
import json, glob, sys, statistics as S, collections
run = sys.argv[1]
for label, pat in (("candidate (arm A)", f"{run}/harness/traces/*.json"),
                   ("control slot (arm B)", f"{run}/control_exp3/harness/traces/*.json")):
    files = sorted(glob.glob(pat))
    if not files:
        print(label, "no traces found"); continue
    turns = multi = calls = 0; per_task_turns = []; ptok = []; edits_missing = 0
    for f in files:
        d = json.load(open(f))
        st = [s for s in d["steps"] if s.get("source") == "agent"]
        per_task_turns.append(len(st)); turns += len(st)
        names = []
        for s in st:
            n = len(s.get("tool_calls") or []); calls += n; multi += n > 1
            names += [t["function_name"] for t in (s.get("tool_calls") or [])]
            m = s.get("metrics") or {}
            if m.get("prompt_tokens"): ptok.append(m["prompt_tokens"])
        if not any(n in ("edit_file", "write_file") for n in names): edits_missing += 1
    print(f"{label}: tasks={len(files)} turns/task={S.mean(per_task_turns):.1f} tool calls/turn={calls/max(turns,1):.2f} "
          f"turns with >1 call={multi}/{turns} mean prompt tokens/turn={S.mean(ptok):.0f} tasks with no edit call={edits_missing}")
