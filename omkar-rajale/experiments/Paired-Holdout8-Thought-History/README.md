# Paired holdout: Run-3 versus excluded thought history

Use **paired_holdout8_thought_history.ipynb**. No new dataset upload is needed: reuse **Omkar Final 31B Run3 Inputs**. The notebook creates two exact, separately verified agent copies, uses one 31B vLLM startup, and evaluates both configurations on the same frozen eight tasks.

## Arms and quota

- **A_run3:** the latest confirmed 0.13 Run-3 agent, include_thoughts=true.
- **B_no_thoughts:** the 11/24 screening candidate, include_thoughts=false.

Both retain thinking budget **4096**, maximum output **16384**, temperature 0.2, top-p 0.95, the same retrieval/analyzer prompts, no adapters, one analyzer, four minutes/task, 100 tools, 150 turns, 120-second commands, 300-second verification cap, and the same context/cache/compaction and local verification settings. Candidate hashes are checked against the actual previously downloaded submission ZIPs.

There are **16 agent evaluations total**, not 24 or 129. Agent-session caps total **8 x 2 x 4 = 64 minutes**. Startup, eight CPU reference checks, five dependency preflights and verification add time. Estimate **1.5–2.5 hours total**, with a three-hour soft session deadline and recovery checkpoints. This is an estimate, not a guaranteed total. Stop other sessions; do not start an additional Save & Run All commit.

The shared model weights/server reduce startup cost. Separate agent directories, new task contexts/workspaces, per-arm harness directories, patches and logs avoid conversation/workspace carryover. Task order is fixed and each task runs as AB or BA, alternating so each configuration runs first four times.

## Frozen unused tasks

| Order | Task | Repository | First arm |
| --- | --- | --- | --- |
| 1 | fastapi_14851 | FastAPI | A |
| 2 | rich_4076 | Rich | B |
| 3 | fastapi_14487 | FastAPI | A |
| 4 | requests_7433 | Requests | B |
| 5 | rich_3953 | Rich | A |
| 6 | fastapi_13537 | FastAPI | B |
| 7 | rich_3043 | Rich | A |
| 8 | fastapi_5624 | FastAPI | B |

The set is disjoint from the recorded 24-task screening and 12-task validation cohorts. Selection uses a fixed SHA-256 ranking of seed plus task ID within repository, then repository interleaving. No problem text, solution/test patches or model outcomes were used to choose IDs. Metadata and exclusion hashes are in holdout8_manifest.json. This freshness claim covers our recorded cohorts, not unknown teammate runs.

The public dataset has only one HTTPX task and it was already used. Reusing it would not be fresh validation, so this holdout contains **four FastAPI, three Rich and one Requests task**. HTTPX remains covered by earlier screening evidence.

## Kaggle instructions

1. Preserve prior results and stop any old session. Copy the working **Python 3.12** notebook and keep **Settings > Environment Preferences > Pin to original environment**.
2. Import **paired_holdout8_thought_history.ipynb** into the copy. Rename it **Omkar Paired Holdout8 Thought History Py312**. Import the cells; renaming an older notebook alone does not change its behavior.
3. Reuse the existing private **Omkar Final 31B Run3 Inputs** dataset. Keep competition data, the official **Gemma 4 Developer Agent Wheelhouse**, and **Google Gemma 4 / Other / gemma-4-31b-it-qat-w4a16-ct / version 2** model. Remove old custom experiment/diagnostic inputs and other model variants. Do not upload this folder as another dataset.
4. Select **GPU L4 x4**, internet off. Leave **RESUME_FROM=None** in Section 2 for the first run.
5. Run **Section 1** for the original official runtime installation. Run **Section 2** to validate data/runtime, exact arm files, eight selected assets, and independent writable directories. Confirm these messages:
   - **PAIRED HOLDOUT: 8 unused tasks, 16 agent evaluations total, one shared server startup**
   - **A include_thoughts=True; B include_thoughts=False; thinking_budget=4096 in BOTH**
6. Run **Section 3**. The five dependency preflights and the eight frozen-task reference controls run without loading the model. All eight references must pass to support comparison. If a reference fails, **do not run Section 4 or replace task IDs**. Run Section 6 to download the diagnostic evidence and stop the session; investigate the verifier while keeping the cohort frozen. Reference solutions are used only inside verification, never to train or prompt an agent.
7. If Section 3 passes, run **Section 4 once** to start the 31B server. Wait for the started message. Do not start a separate notebook/server for arm B.
8. Run **Section 5**. Progress shows **[1/16] ... [16/16]** with A_run3/B_no_thoughts and task IDs. Completed successes and genuine failures are checkpointed and never silently retried to improve scores. The server stops when the loop exits. Three consecutive infrastructure exceptions stop the run for investigation.
9. Review **8 complete pairs / 16 completed evaluations**. The table reports each arm's resolved tasks, context errors, timeouts, empty patches and runtime, plus gained/lost task IDs for the candidate. Missing or technically invalid pairs are reported rather than counted as losses or wins.
10. Run **Section 6** and download **paired_holdout8_thought_history_results.zip**. Download the executed notebook too. Put both under this experiment's **results/** folder, then stop the Kaggle GPU session. Do not Save & Run All merely to download outputs.
11. **Do not submit automatically.** Return the comparison evidence for review. This notebook creates no competition ZIP and submits nothing. If the holdout supports the candidate, the previously verified include_thoughts=false submission.zip already exists; another identical 24-task GPU run is unnecessary.

## Output layout and interpretation

- run/paired_summary.json: paired totals, gains/losses, per-arm context errors/timeouts/empty patches, and decision caveat.
- run/paired_tasks.csv: per-task A/B outcomes and reference-control status.
- run/task_metrics.json: all completed arm-task evaluations.
- run/arms/A_run3/ and run/arms/B_no_thoughts/: separate patches, metrics, logs, traces, and Phase-2 repair evidence.
- run/health/: all frozen-task reference checks and diagnostic evidence.
- run/holdout_manifest.json, run/protocol.json, run/runtime.json and run/planned_schedule.json: reproducibility records.

This is a small paired holdout, one sampled attempt per arm/task. A gain is encouraging but is not a guarantee of a higher Kaggle score. Use this evidence together with the earlier 24-task comparison; do not treat earlier screening as additional independent holdout tasks. Standard grading flags remain intact and the evaluator repairs are notebook-only. If the new reference controls fail, fix the environment rather than adaptively choosing easier tasks.

## Recovery

After interruption or soft-deadline stopping, run Section 6 to preserve partial output. If manual interruption leaves the model running, stop it with server_instance.stop() before ending the session. Extract the results ZIP locally and attach its extracted contents as a separate private resume-results dataset. Keep the original final-input dataset. In a new pinned session set RESUME_FROM to the previous **run/** directory containing run_manifest.json.

Repeat Sections 1–5. Identity and schedule must match. Successful preflights/reference records are retained; each completed A or B evaluation is retained independently, so a half-completed pair resumes only its missing arm. Never resume an earlier 24-task run as this different experiment. The three-hour soft deadline restarts with Section 1 in the new session and does not change either arm's submitted four-minute budget.

## Local checks

prepare_holdout.py reproduces the notebook but refuses to silently change an existing frozen selection. check_holdout.py checks selection disjointness, exact arm hashes, clean syntax, one server startup, balanced 16-job scheduling, independent checkpoints, partial-pair reporting, reference-aware comparisons and deadline/resume behavior. validation.json records passing local checks. No actual holdout agent inference has occurred locally.
