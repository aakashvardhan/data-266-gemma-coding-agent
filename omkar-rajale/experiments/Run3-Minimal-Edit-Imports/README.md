# Run-3 minimal-edit/import-preservation experiment

**Superseded before execution, 2026-11-26:** Sushma's newly supplied Exp8 is reported to score 0.15. The next focused candidate is now in ../Exp8-Minimal-Edit-Imports/, using that winning baseline with the same one-instruction hypothesis. Do not spend quota running both bases. This older 0.13 candidate is preserved for history.

Use **run3_minimal_edit_imports_24tasks.ipynb**. It starts from the confirmed **0.13 Run-3** configuration. It does not build on the include_thoughts=false candidate that scored 0.06.

## Only agent change

One bullet is inserted under section 2 of prompts/system.md, immediately after the existing minimal-fix instruction:

> Make surgical edits to the relevant source region and preserve unrelated code and imports. Do not remove an import just because the edited function does not use it; check its uses throughout the file before changing or deleting it. Change imports only when required for the fix. Prefer `edit_file` over rewriting an entire existing file when a small edit suffices.

The rest of the system prompt and all other five files remain identical. `agent_change.diff` shows the insertion. The analyzer prompt is unchanged. This targets the harmful import deletions observed in Run-3, such as the Rich patch that removed getpass, escape, and zlib while their callers remained.

**Unchanged:** include_thoughts=true, thinking_budget=4096, max_output_tokens=16384, temperature 0.2, top-p 0.95, 31B for both agents, no LoRA, one analyzer, same tools/retrieval workflow, four-minute session budget, 100 tools, 150 turns, 120-second commands, 300-second verification timeout, model-server settings, cache/compaction, and the same repaired local evaluator.

The same frozen screening_v1 IDs and order are retained: **24 tasks, 12 FastAPI / 8 Rich / 3 Requests / 1 HTTPX**. Only the new prompt candidate is generated. The saved 10/24 Run-3 baseline is embedded as metrics and is not rerun.

## Kaggle steps

1. Preserve old outputs and stop any old running session. Copy the **working pinned Python 3.12** notebook. Retain **Settings > Environment Preferences > Pin to original environment**.
2. Import **run3_minimal_edit_imports_24tasks.ipynb** into the copy. Rename it **Omkar Run3 Minimal Edit Imports 24 Tasks Py312**. Renaming the old notebook alone does not add the instruction.
3. **Reuse Omkar Final 31B Run3 Inputs. No new dataset upload is needed.** The original dataset must contain the unchanged 0.13 agent. The notebook checks its six file hashes, copies it into /kaggle/working and changes only that writable prompt copy. Do not upload the review sample_submission folder as a second input dataset.
4. Keep these four inputs: competition data; the official **Gemma 4 Developer Agent Wheelhouse**; **Omkar Final 31B Run3 Inputs**; and **Google Gemma 4 / Other / gemma-4-31b-it-qat-w4a16-ct / version 2** weights. Remove old custom experiment/diagnostic inputs and other model variants from this copy.
5. Select **GPU L4 x4**, internet off. Leave **RESUME_FROM=None** for the first run. Run Section **1** to install the official runtime.
6. Run Section **2**. Confirm the following before continuing:
   - **LOCAL EVALUATION: 24 screening tasks only; 12 FastAPI / 8 Rich / 3 Requests / 1 HTTPX**
   - **ONLY AGENT CHANGE: one minimal-edit/preserve-imports instruction in prompts/system.md**
   - **UNCHANGED SAMPLING: include_thoughts=True; thinking_budget=4096; max_output_tokens=16384**

   It prints the inserted instruction and verifies input identity, one-file change, budgets, sampling and runtime parity. If a guard fails, stop rather than bypass it. A 129-task source inventory assertion is normal; the generation list contains only 24 tasks.
7. Run Section **3** for the same five dependency preflights and five reference controls. All five must pass. If any fails, download partial evidence using Section 7 and stop before loading the model.
8. Run Section **4** for one 31B vLLM server startup. Wait for the started message, then run Section **5**. Progress should show **[1/24] ... [24/24]**. All previous agent/evaluator settings are retained.
9. At completion, review the automatic table and **gained/lost task IDs** against the saved baseline: 10/24 resolved, 3 context errors, 11 timeouts, 6 empty patches. The new run is not compared against the failed 0.06 candidate. `run/baseline_comparison.json` records the comparison.
10. After completion without infrastructure exceptions, run Section **6** to package the candidate for review. It checks that the new ZIP has exactly the one inserted prompt bullet, with sampling and the other files unchanged. Packaging does not mean the candidate should be submitted.
11. Run Section **7** and download **submission.zip** plus **run3_minimal_edit_imports_results.zip**. Download the executed notebook too. Save all three under this experiment's **results/** directory and stop the GPU session. Do not Save & Run All merely to download files.
12. **Do not automatically use the daily Kaggle submission.** Return the artifacts for review, especially the actual patches, gains/losses and remaining verification errors. The previous experiment showed that small local gains can reverse on Kaggle; this instruction is a hypothesis, not a guaranteed improvement.

## GPU time and recovery

Capped agent time is **24 x four minutes = 96 minutes**, plus setup, model startup, reference checks and verification. Estimate **1.5–2.5 hours total**, not a guarantee. The existing three-hour soft session deadline is retained; it stops starting new tasks near the limit and saves partial results. No 129-task run, baseline regeneration, or paired second arm is performed here.

If interrupted/deadline-stopped, use Section 7 to preserve partial output. Extract the evidence ZIP and attach the extracted prior output as a separate private resume-results dataset. Start a new pinned session, keep the original final-input dataset, and set RESUME_FROM in Section 2 to its **run/** directory containing run_manifest.json. This new experiment's identity must match. The old baseline, thought-history experiment, and eight-task holdout cannot be resumed as this different prompt candidate. Completed successes/failures are retained; only tasks without a checkpoint are retried.

The result ZIP contains the evaluated prompt/configuration, run/agent_change.json, baseline_comparison.json, metrics, patches, traces and health checks. The agent ZIP excludes all notebook helpers, verifier repairs, logs and task patches. No files from the previous runs are overwritten.

## Local checks

sample_submission/ is a review copy; no upload is required. experiment_manifest.json records the confirmed baseline archive/result hashes, runtime and exact 24 task IDs. baseline_metrics.json preserves the latest true/0.13 reference measurements. validation.json records clean notebook syntax, execution of the actual mutation block and final-archive checks, exact one-bullet change, unchanged sampling/evaluator/server/task parity and baseline comparison checks. No new GPU inference has run locally.

Rebuild with prepare_experiment.py, then check_experiment.py. This experiment's only agent change is the new minimal-edit/import-preservation instruction; local reporting and output labels simply identify that experiment.
