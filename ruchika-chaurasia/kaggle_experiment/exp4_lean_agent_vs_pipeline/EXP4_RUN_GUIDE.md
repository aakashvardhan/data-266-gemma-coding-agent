# Exp 4 run guide (about 3 hours, GPU L4 x4) - own design, not an Exp 8 variant

- Arm P (control slot, runs FIRST): SequentialAgent Localizer -> Fixer -> Reviewer.
- Arm S (candidate, runs second): one lean agent, same guidance in four phases.
- Both: 31B, thinking 2048, 5 min / 30 s commands, graph tools and analyzer removed. References on this set: Exp 8 14/24, your Exp 1 13/24, Exp 2 arms 11-12/24.

## Steps (same as Exp 2)
1. Kaggle -> Datasets -> New Dataset -> upload `experiment-4-ds.zip`, name it `experiment-4-ds`.
2. Working notebook: File -> Import notebook -> `experiment_4.ipynb`.
3. Input: remove `experiment-2-ds`, add `experiment-4-ds`. Keep competition, wheelhouse, Gemma 4 V2 model.
4. GPU L4 x4, Internet off, Environment 2026-06-30. Run cells 1-3 ("Both arms validated"), STOP the interactive session, then Save Version -> Save & Run All.

## Optional 2-minute check before spending GPU time
Cells 1-3 do not need a GPU. Run them with Accelerator = None first (no GPU quota used). Then add a new code cell after cell 3 and run:

```python
from adk_submission.discovery import discover_declared_models
print(discover_declared_models(AGENT_DIR))          # arm S
print(discover_declared_models(CONTROL_AGENT_DIR))  # arm P (SequentialAgent with 3 sub-agents)
```
Both should print `{'gemma-4-31b-it-qat-w4a16-ct'}`. If the pipeline arm raises an error, send me the first lines. Then switch Accelerator to GPU L4 x4 (the session restarts), re-run cells 1-3, and continue.

## First-30-minutes health check (important: the pipeline is untested with this harness)
Open the run's Logs. The pipeline arm goes first. After tasks [1/24]..[4/24] have finished, each line shows `resolved=... duration=... patch_chars=...`.
- Healthy: some tasks have patch_chars > 0 and durations around 100-300 s.
- Broken: every task shows `patch_chars=0 NO_PATCH` with short durations, or a red error mentioning the agent config, `plan`, or a sub-agent. Then stop the run and send me the first error line. A broken pipeline costs you 30 minutes, not 3 hours.

## After the run
Download `exp4/` + results archive, then `python3 stage_stats.py <unzipped run folder>` (shows whether tasks actually reached the Fixer and Reviewer stages).

## Decision rule (set before running)
- Submit an arm only if resolved >= 15/24 AND timeouts <= 9 AND (for arm P) most tasks reached the Reviewer. 13-14/24 is noise: no submission.
- Package arm S with the notebook's last cell; arm P zip is provided: `submission_exp4_armP.zip`.

## Not verified
Not run on Kaggle or the real harness. Assumptions: `{plan?}` / `{hints?}` optional state templating works in this ADK version (google-adk 1.36.1); SequentialAgent is accepted as the root and the harness loop treats the Reviewer's `submit_patch` as the end; the continuation nudge may rerun the whole pipeline if a stage ends without a tool call.
