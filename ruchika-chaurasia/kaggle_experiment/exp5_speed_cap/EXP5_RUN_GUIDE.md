# Exp 5 run guide (about 3 hours, GPU L4 x4)

One variable. Same single-agent prompt as Exp 4 arm S.
- Control slot (runs FIRST): arm S unchanged (thinking 2048, output 8192). Exp 4 gave 13/24, so this also measures run-to-run noise.
- Candidate: arm S-fast (thinking 1024, output 4096). Why: turns over 1,000 tokens are ~5% of turns but ~30% of wall time, and unsolved tasks had more of them.

## Steps (same as Exp 4)
1. Kaggle -> Datasets -> New Dataset -> upload `experiment-5-ds.zip`, name it `experiment-5-ds`.
2. Import `experiment_5.ipynb` into the competition-pinned notebook.
3. Inputs: remove `experiment-4-ds`, add `experiment-5-ds`. Keep competition, wheelhouse, Gemma 4 V2 model.
4. Environment 2026-06-30, GPU L4 x4, Internet off. Run cells 1-3 ("Both arms validated"), STOP the interactive session, then Save Version -> Save & Run All.

## After the run
Send me the log, download.txt, notebook and `experiment_5_results.tar.gz`. Or run `python3 stage_stats.py <unzipped folder>`.

## Decision rule (set before running)
- Submit the candidate only if resolved >= 15/24 AND timeouts <= 9. Otherwise 13-14/24 is noise: no change.
- If the candidate does not qualify, your two submissions stay Exp 4 arm S (`submission_exp4_armS.zip`) and Exp 1 graph-first.
- Do not wait for this run before submitting Exp 4 arm S: it is ready now.

## Not verified
Not run on Kaggle. Risk: a 4,096-token cap may truncate long edits or thinking; watch for more NO_PATCH lines in the first 4 tasks.
