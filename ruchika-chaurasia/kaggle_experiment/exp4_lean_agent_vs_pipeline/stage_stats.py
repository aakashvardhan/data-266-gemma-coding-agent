"""Health + behaviour check. Usage: python3 stage_stats.py <run_dir>
candidate (arm S, single agent) = <run>/harness/traces ; control slot (arm P, pipeline) = <run>/control_exp3/harness/traces
Prints per arm: resolved, timeouts, empty patches, turns/task, steps per agent name (author), and for the pipeline how many tasks reached each stage.
"""
import json, glob, sys, csv, collections, statistics as S
run = sys.argv[1]
for label, base in (("candidate (arm S, single)", run), ("control slot (arm P, pipeline)", f"{run}/control_exp3")):
    try: res = {r["instance_id"]: r for r in csv.DictReader(open(f"{base}/task_metrics.csv"))}
    except FileNotFoundError: print(label, "no task_metrics.csv"); continue
    stages = collections.Counter(); reach = collections.Counter(); turns = []
    for f in glob.glob(f"{base}/harness/traces/*.json"):
        d = json.load(open(f)); seen = set(); n = 0
        for s in d["steps"]:
            if s.get("source") != "agent": continue
            a = (s.get("extra") or {}).get("author", "?"); stages[a] += 1; seen.add(a); n += 1
        turns.append(n); reach.update(seen)
    solved = sum(r["resolved"] == "True" for r in res.values()); to = sum(r["agent_timed_out"] == "True" for r in res.values())
    print(f"{label}: resolved={solved}/{len(res)} timeouts={to} turns/task={S.mean(turns):.1f} steps by agent={dict(stages)} tasks reaching each agent={dict(reach)}")
