# Exp 6 run guide: arm G, single arm, about 1.5 hours on GPU L4 x4

Only the candidate runs (no control), so it fits in ~3 GPU hours of quota with buffer.
Change vs Exp 5 arm S-fast (13/24, 7 timeouts): adds `search_similar_code` + one prompt sentence (call it once with the dotted symbol name after grep).

## Steps
1. Kaggle -> Datasets -> New Dataset -> upload `experiment-6-ds.zip`, name `experiment-6-ds`.
2. Import `experiment_6.ipynb`. Inputs: remove `experiment-5-ds`, add `experiment-6-ds` (keep competition, wheelhouse, Gemma 4 V2).
3. Environment 2026-06-30, GPU L4 x4, Internet off. Run cells 1-3 first with Accelerator None (no GPU use) to catch errors; then switch to GPU, run cells 1-3 again, stop the interactive session, Save Version -> Save & Run All.
4. Check the quota page first: need >= 2 hours left.

## Health check (first 30 min)
Logs: after [1/24]..[4/24], some tasks should show patch_chars > 0. If every line is NO_PATCH or a tool error mentions search_similar_code, stop the run.

## After
Send log, download.txt, notebook, experiment_6_results.tar.gz. I will count graph calls and whether they returned results.

## Decision rule
Submit only if >= 15/24 and <= 9 timeouts. 13-14/24 is noise. Your two submissions stay S-fast and Exp 1 graph-first otherwise.

## Not verified
Not run on Kaggle. `search_similar_code` needs the harness graph data (the notebook passes graph_dir/embeddings_dir, same as Exp 1/3 where the tool worked).
