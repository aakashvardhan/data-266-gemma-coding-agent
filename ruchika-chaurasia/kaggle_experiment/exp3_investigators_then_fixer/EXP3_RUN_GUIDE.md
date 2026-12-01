# Exp 3 run guide (about 3 hours, GPU L4 x4) - new architecture, not an Exp 8 variant

- Arm A (candidate): SequentialAgent( ParallelAgent(locator, tester, scout), fixer ). Three read-only investigators run concurrently on one vLLM server; the fixer reads their reports from session state, edits, checks, submits.
- Arm B (control slot, runs FIRST): SequentialAgent( one investigator, fixer ). Same fixer, same prompts for it.
- Both: 31B, fixer thinking 2048, investigators thinking 1024, 5 min / 30 s commands. References on this set: Exp 8 = 14/24, your Exp 1 = 13/24, Exp 2 arms = 11-12/24.
- This REPLACES any earlier `experiment_3.ipynb` / `experiment-3-ds.zip` you downloaded (a one-knob thinking-budget version). Do not use those.

## Steps
1. Kaggle -> Datasets -> New Dataset -> upload `experiment-3-ds.zip`, name it `experiment-3-ds`.
2. Working notebook: File -> Import notebook -> `experiment_3.ipynb`.
3. Input: remove the old experiment dataset (`experiment-2-ds`), add `experiment-3-ds`. Keep competition, wheelhouse, Gemma 4 V2 model.
4. GPU L4 x4, Internet off, Environment 2026-06-30. Run cells 1-3 ("Both arms validated"), STOP the interactive session, then Save Version -> Save & Run All.

## 2-minute check before spending GPU time (optional, no GPU needed)
Run cells 1-3 with Accelerator = None, then add a cell after cell 3:
```python
from adk_submission.discovery import discover_declared_models
print(discover_declared_models(AGENT_DIR)); print(discover_declared_models(CONTROL_AGENT_DIR))
```
Both should print {'gemma-4-31b-it-qat-w4a16-ct'}. If either raises an error, send me the first lines. Then switch to GPU L4 x4 (session restarts) and re-run cells 1-3.

## First-30-minutes health check (this architecture is untested on the real harness)
Open the run's Logs. Arm B runs first. After [1/24]..[4/24]: healthy = some tasks with patch_chars > 0 and durations ~100-300 s. Broken = every task `patch_chars=0 NO_PATCH` with short durations, or a red error naming the agent config, a sub-agent or `finding_`. Then stop the run and send me the first error line (a broken design costs 30 minutes, not 3 hours).

## After the run
Download `exp3/` + results archive, then `python3 stage_stats.py <unzipped run folder>` (shows whether tasks reached each agent).

## Decision rule (set before running)
Submit an arm only if resolved >= 15/24 AND timeouts <= 9. 13-14/24 is noise: no submission. If A > B by 2+ tasks, parallel exploration is helping.

## Not verified
Not run on the real harness. Assumes: root SequentialAgent with a nested ParallelAgent loads; `config_path` inside `sub_agents/` resolves root-relative (duplicate files under `sub_agents/sub_agents/` are included in case it is file-relative); optional state keys like `{finding_locate?}` interpolate; concurrent `run_command` calls are safe.
