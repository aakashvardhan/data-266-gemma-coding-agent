# Exp 11 run guide (Ruchika, Group_2_a)

(Numbered 11 on purpose: Sushma already has an Exp 9 on the leaderboard and others may be on 10.)

**What Exp 11 is:** Sushma's Exp 8 (Kaggle 0.15) with ONE prompt bullet replaced. Everything else (31B, budgets, sampling,
tools, analyzer sub-agent) is byte-identical. See `exp11_vs_exp8.diff`.

**Why this change (evidence from Sushma's Exp 8 traces, 24 local tasks):**
- Exp 8 already had all three graph tools, but the agent called a graph tool in only 1 of 24 tasks (1 call total).
- Exp 8's prompt says "use `search_similar_code` with keywords from the error message". In the traces, keyword queries
  such as `TypeAlias` and `get_type_hints` returned zero results; the tool only matches existing symbol names.
- Omkar's Run 3 reworded this more softly and got 0 graph calls in 24 tasks, so the nudge has to be a direct step.
  (His Run 3 also changed budgets, so it was never a clean test.)

## Steps
1. Kaggle -> Datasets -> New: upload the folder `experiment_11_ds/` as a dataset named exactly **experiment-11-ds**.
2. New notebook -> upload `experiment_11.ipynb`. Attach the SAME inputs as Sushma's Exp 8 notebook: this competition,
   the `experiment-11-ds` dataset, the Gemma 4 31B model (`gemma-4-31b-it-qat-w4a16-ct`) and the
   `gemma-4-developer-agent-wheelhouse` dataset. Accelerator: GPU L4 x4 (what Sushma used). Ask her if anything differs.
3. Run all. It evaluates the 24 screening tasks twice (fresh Exp 8 control, then Exp 11): Exp 8 took about 1.5 h and the
   Exp 3 control about 1.35 h, so expect roughly 3-4 h of GPU quota in total.
4. In a new cell run: `python graph_usage.py /kaggle/working/exp11/runs/<timestamp>` (upload `graph_usage.py` too).
5. The notebook's last cell writes `submission.zip` (Exp 11 files only). A backup copy is `submission_exp11.zip`.

## Reading the result (24 tasks, one run per arm: a 1-2 task difference is noise)
Compare: resolved tasks, tasks gained/lost, agent timeouts, empty patches, and **graph-tool use** (from graph_usage.py).
- Graph-tool use did not rise (still ~1-3 of 24): the prompt does not change behaviour. Log it as a failed approach
  (the rubric requires one) and do not spend a Kaggle slot on it.
- Use rose, resolved >= control, timeouts and empty patches not worse: submit it.
- Use rose but resolved is 2+ lower than control, or timeouts clearly up: the graph calls cost time in a 5-minute budget.
  Log it, do not submit.
Output files keep the helper's `exp3` labels (`comparison_with_exp3.json`, `reference_experiment: 3`); read them as
Exp 11 vs Exp 8.

## Not verified
Nothing here has run on Kaggle or against the real harness. Tested offline: file diff is one bullet, the notebook's hash and
budget assertions pass against these files, dataset discovery works on a mock /kaggle/input, and graph_usage.py reproduces
my counts on Sushma's traces. Whether the new prompt changes the agent's behaviour is exactly what the run tells you.
