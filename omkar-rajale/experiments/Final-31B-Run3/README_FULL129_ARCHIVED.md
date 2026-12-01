# Final 31B Run-3 evaluation and submission

## What is prepared

- `final_31b_run3.ipynb`: L4 x4 notebook that evaluates all 129 public tasks and generates `/kaggle/working/submission.zip` after completion.
- `final_run3_inputs.zip`: private Kaggle dataset upload, containing the unchanged Run-3 agent, notebook helpers, and offline local-verification dependencies.
- `inputs/sample_submission/`: byte-identical to the reviewed Run-3 agent. No LoRA adapters; root and analyzer both use `gemma-4-31b-it-qat-w4a16-ct`. Sampling remains temperature 0.2, top-p 0.95, output 16384, thinking 4096, include_thoughts true. Budgets remain four minutes, 100 tools, 150 turns, 120-second command timeout.
- `results/`: save the executed notebook and results ZIP here; preserve the submitted ZIP and later Kaggle score too.
- `validation.json`: local artifact, syntax, wrapper-restoration, deadline, and resume checks. GPU execution has not occurred locally.

Run3 is selected as a final candidate, not a proven leaderboard winner. It had a small preliminary local advantage after saved-patch replay. Sushma Exp2 still has the best confirmed Kaggle score (0.13). This final run introduces no additional prompt, model, reasoning-history, adapter, or budget experiment.

## Kaggle steps

1. Download/preserve the previous diagnostic results, then stop that session.
2. Create a **new private dataset** named **Omkar Final 31B Run3 Inputs** by uploading `final_run3_inputs.zip`. Wait for extraction. The dataset should contain `final_manifest.json`, `sample_submission/`, `repair_wheels/`, and Python helpers. Do not upload the notebook as a dataset file.
3. Copy the known working Python 3.12 notebook. Keep **Settings > Environment Preferences > Pin to original environment**. Import `final_31b_run3.ipynb` into the copy. Rename to **Omkar Final 31B Run3 Full Public Py312**.
4. Remove older custom experiment, validation, replay, and diagnostic input datasets from this copy. Attach exactly these inputs:
   - Competition: **Google - The Gemma 4 Developer Agent Competition**.
   - Dataset: **Gemma 4 Developer Agent Wheelhouse**, the official metric runtime wheelhouse.
   - Dataset: **Omkar Final 31B Run3 Inputs**.
   - Model: **Google / Gemma 4 / Other / gemma-4-31b-it-qat-w4a16-ct / version 2**. Remove the other three model variants. The model path must end with `/gemma-4-31b-it-qat-w4a16-ct/2`.
5. Set **Accelerator > GPU L4 x4**, internet off. Check that enough GPU quota is available for a long run. Do not start an additional notebook commit alongside the interactive run.
6. Run **Section 1** to install official wheels. Python 3.12 is required. Section 2 validates inputs, all task assets, model selection, copied agent configuration, and the candidate archive. Leave `RESUME_FROM=None` for the first run.
7. Run **Section 3**. It reruns the five dependency preflights and checks 12 public reference controls before loading the model. Ten controls are expected to pass. `rich_3064` and `fastapi_15763` may still fail with the original grading command and are explicitly flagged. The previous async-auto result is not silently used. Any other failed reference control stops the notebook before inference; save/download evidence instead of proceeding past an assertion.
8. Run **Section 4** to start the 31B vLLM server on four L4 GPUs. Wait for the server-started message. All root/sub-agents must use the same 31B model.
9. Run **Section 5** and allow the long evaluation to proceed. The 93 previously unused public tasks run first, followed by the earlier 12 validation and 24 screening tasks. Metrics, generated patches, verification logs, and traces are checkpointed after every task. Normal unresolved tests and agent timeouts do not stop evaluation; repeated infrastructure exceptions do.
10. If it reports **129/129 complete** with no Python/infrastructure exceptions, run **Section 6** to create `/kaggle/working/submission.zip`. If it stops early, follow Recovery below. A local pass rate is not a leaderboard score, and known reference-control failures remain flagged.
11. Run **Section 7**, download **submission.zip for Kaggle** and **all final-run results/checkpoints**, and download the executed notebook. Save them under `results/`. Stop the GPU session after the downloads finish. Do not click Save & Run All merely to download; that starts a fresh execution.
12. Open the competition **Submit Predictions / Submit to Competition > File Upload** workflow. Upload the final **submission.zip**, not the input-dataset ZIP or results ZIP. Suggested description: `31B Run3 symbol-retrieval agent; 4-minute task budget, no adapters. Full public evaluation and local verification diagnostics archived.` Submit once, then wait for Kaggle scoring. Record the actual public score separately; no automatic upload is performed by the notebook.

The authoritative archive contains `agent.yaml` at its root. It contains only the exact YAML and prompt files evaluated by this notebook. It excludes all local dependency wheels, diagnostic code, test results, reference fixes, and generated task patches. A few-KiB agent ZIP is normal; the base-model weights are not included.

## Runtime and recovery

129 x four minutes = **8 hours 36 minutes of capped agent-session time**, not a bound on total notebook time. Startup, sandbox setup, and Phase-2 verification add time; allow roughly **9–12+ hours** if most tasks consume the cap. This is an estimate and not a guarantee. Hidden competition scoring time is separate.

The notebook uses a **10.5-hour soft session deadline** measured from Section 1. It reserves 12 minutes before starting each new task, then saves a partial summary rather than claiming a complete run. It is not a hard process timeout, and environment calls can overrun estimates. The submitted four-minute budget is unchanged by this local recovery mechanism.

If interrupted or stopped at the deadline:

1. Run Section 7 to download `final_run3_results.zip`, even if Section 6 has not released the final archive. If the server remains running after manual interruption, run `server_instance.stop()` before stopping the session.
2. Extract that ZIP locally and upload the extracted contents as a second private **resume-results** dataset. Do not attach another copy of the original final-input dataset. Keep the existing final input dataset too.
3. Start a fresh session in the same pinned Python/GPU environment. In Section 2 set `RESUME_FROM` to the previous dataset's **run/** folder (the folder with `run_manifest.json`, not its parent).
4. Run Sections 1–5. Fingerprints must match agent files, task IDs/order, all input helper/dependency hashes, and runtime package versions. Completed successes and failures are retained, so they do not consume generation time again. An interrupted task without a checkpoint is retried.
5. Release the final ZIP only after the completion check passes. Resume preserves the agent; it does not enlarge the hidden scorer's generation budget.

Section 7 uses direct download links for archives up to 50 MiB; larger archives are written to the Output panel for download. If the panel is stale, the smaller submission ZIP still has a direct link. Preserve the running session until evidence has downloaded.

## Local verification interpretation

Phase-1 generation uses the same official Evaluator and agent configuration as Run3. A temporary wrapper acts **only inside Phase-2 verification**, restoring original methods even if verification raises an exception. It supplies the demonstrated offline FastAPI/Requests test dependencies, exposes the actual Requests/HTTPX repository source, and isolates Rich's test dependencies from unrelated notebook lexer plugins. Rich snapshots below version 14 use the demonstrated Pygments 2.17.2 stack; newer snapshots use 2.20.0. Dependency choices are environment compatibility trials, not claims to reproduce every historical snapshot exactly.

The primary evaluation retains the original grading command, including the anyio exclusion. It does not use the separately successful FastAPI async-auto trial. `fastapi_15763` and `rich_3064` are flagged when their reference controls remain unsuccessful. Collection/internal import errors on other tasks are also flagged. Reference controls cover 12 selected public tasks, not every one of the 129; passing them does not prove hidden-scorer parity. No tests or expected outputs are edited, and no repair files are part of the submitted agent.

The final summary reports completed and missing IDs, raw repaired-local successes, infrastructure exceptions, and verification uncertainty. It reports the newly evaluated 93-task cohort separately on screen. Treat the local result as diagnostic evidence and wait for the actual Kaggle score before concluding that Run3 improves on 0.13.

## Rebuild and local checks

Run `prepare_final.py` from the project, then `check_final.py`. No new online dependency download is required: the final input dataset reuses the revision-2 repair wheels that passed Kaggle preflight. The local tests use synthetic sandbox calls to verify Phase-2-only wrapping, command preservation, method restoration on exceptions, task-boundary stopping, and resume retention; actual GPU inference still requires Kaggle.
