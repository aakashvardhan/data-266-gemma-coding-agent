# Exp 2 run guide (about 3 hours on GPU L4 x4)

Runs two speed-focused variants of Exp 8 on the same 24 screening tasks.
- Arm A (candidate): batching/range-read/edit-early prompt, graph tools + analyzer removed, thoughts not fed back.
- Arm B (control slot): Exp 8 setup, same new prompt only.
Compare against the earlier runs on this same set: Exp 8 = 14/24, my Exp 1 = 13/24.

## Steps (reuse the notebook that already worked, Environment 2026-06-30)
1. Kaggle -> Datasets -> New Dataset -> upload `experiment-2-ds.zip`, name it `experiment-2-ds`.
2. Open your working notebook ("Getting Started - Gemma 4 Developer Agent"). File -> Import notebook -> `experiment_2.ipynb`.
3. Input panel: remove your old experiment dataset (`experiment-11-ds`), add `experiment-2-ds`. Keep competition, wheelhouse and the Gemma 4 V2 model.
4. Accelerator GPU L4 x4, Internet off, Environment 2026-06-30. Run cells 1-3 (check "Both arms validated"), then Save Version -> Save & Run All.
5. When done, download `exp2/` from Output and run: `python3 batching_stats.py <run_dir>`.

## Decision rule (set before running)
- Submit an arm only if it resolves >= 15/24 AND timeouts are not higher than 12. 13-14/24 is noise: do not spend a team submission slot.
- If A > B: tool pruning / dropping thoughts helped. If B > A: keep Exp 8's tools.
- `batching_stats.py` shows whether the prompt changed behaviour (tool calls per turn should rise above ~1.0). If it stays ~1.0 the batching instruction was ignored and the result says little about batching.

## Not verified
Not run on Kaggle or the real harness. `include_thoughts: false` and removing the sub-agent are untested with this harness; if arm A fails validation, send me the first error line.
