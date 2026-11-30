#!/usr/bin/env python3
"""Count how many tasks call a graph tool, per arm, from a notebook run directory.

Usage: python graph_usage.py /kaggle/working/exp11/runs/<timestamp>
Looks at <run>/harness/traces (candidate = exp11) and <run>/control_exp3/harness/traces
(control slot = exp8 in the exp11 notebook). Trace format: ATIF JSON with steps[].tool_calls[].function_name.
"""
import collections, glob, json, os, sys

GRAPH = {"search_similar_code", "get_code_neighbors", "get_code_subgraph", "code_analyzer_agent"}

def calls(trace):
    for step in trace.get("steps", []):
        for c in step.get("tool_calls") or []:
            if isinstance(c, dict) and "function_name" in c:
                yield c["function_name"]

def summarize(trace_dir):
    files = sorted(glob.glob(os.path.join(trace_dir, "trace_*.json")))
    total, tasks_using = collections.Counter(), 0
    for f in files:
        c = collections.Counter(calls(json.load(open(f))))
        total.update(c)
        tasks_using += bool(GRAPH & set(c))
    return len(files), tasks_using, total

run = sys.argv[1]
for label, sub in (("candidate (exp11)", "harness/traces"), ("control   (exp8)", "control_exp3/harness/traces")):
    d = os.path.join(run, sub)
    if not os.path.isdir(d):
        print(label, "-> no traces at", d); continue
    n, used, total = summarize(d)
    g = {k: v for k, v in total.items() if k in GRAPH}
    print(f"{label}: {used}/{n} tasks used a graph tool | graph calls {g or 0} | all calls {dict(total.most_common())}")
