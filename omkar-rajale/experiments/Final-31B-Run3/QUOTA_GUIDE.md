# Final Run-3: 24 varied tasks, then submission

Use **final_31b_run3_24tasks.ipynb**. The default **final_31b_run3.ipynb** now has identical 24-task content. The 129-task version is archived as final_31b_run3_full129.ipynb and is not recommended for the current GPU quota. Testing every public task is not required to create a valid submission ZIP.

The selected tasks are the exact frozen screening_v1 set and order used in earlier GPU experiments: **12 FastAPI, 8 Rich, 3 Requests, 1 HTTPX**. No tasks are swapped based on wins or failures. The agent remains byte-identical to Run-3. This is a development screening check, not independent validation or a Kaggle score.

Four minutes/task gives **96 minutes of capped agent time**, plus startup, setup and verification. Estimate **1.5–2.5 hours total**, with a **three-hour soft deadline** and task checkpoints. The deadline is not a hard process timeout. The prior 9–12+ hour estimate applies only to the archived 129-task run.

## Kaggle steps

1. If the old run is active, interrupt it, preserve any outputs, and stop the session. The latest screenshot reports no time reserved by running sessions.
2. **Reuse Omkar Final 31B Run3 Inputs. No dataset reupload is needed.** Its manifest inventories the full dataset; the notebook explicitly selects only the 24 screening IDs.
3. Import **final_31b_run3_24tasks.ipynb** into the working pinned Python 3.12 notebook. Rename it **Omkar Final 31B Run3 24 Tasks Py312**. Renaming alone does not change the cells/task count.
4. Keep the final input dataset, competition data, official wheelhouse, and Google Gemma 4 **31B Other/version 2** weights. Remove earlier custom experiment/diagnostic inputs and other model variants. Select **L4 x4**, internet off, and retain **Pin to original environment**.
5. Run Sections **1–2**. Confirm **LOCAL EVALUATION: 24 screening tasks only; 12 FastAPI / 8 Rich / 3 Requests / 1 HTTPX** before proceeding. Source dataset size 129 is normal, but `tasks` must contain 24 entries. Leave RESUME_FROM=None for a new run.
6. Run Section **3**: five dependency preflights and five short reference controls across the four repositories. All five selected controls are expected to pass. An unexpected failure stops before model startup. The earlier unresolved controls fastapi_15763 and rich_3064 are outside the unchanged screening set; their issues are not claimed fixed.
7. Run Section **4** for vLLM startup, then **5** for the 24 tasks. Progress must show **[1/24] ... [24/24]**. Normal unresolved tests/timeouts are completed results; repeated infrastructure exceptions stop execution for investigation.
8. After completion, run **6** to generate `/kaggle/working/submission.zip`. It now requires **24 completed tasks**, not 129. Local verification repairs are excluded from the ZIP.
9. Run **7** to download submission.zip and final_run3_results.zip. Download the executed notebook too. Save them in this folder's results/ directory and stop the GPU session. Do not use Save & Run All merely to download files.
10. Submit **submission.zip** through the competition's **File Upload** workflow. Do not submit the input or results ZIP. Suggested description: `31B Run3 symbol-retrieval agent; four-minute budget, no adapters; checked on the fixed 24-task screening set.` Record the actual Kaggle score separately.

## Submission and recovery

The archive contains six exact YAML/prompt files with agent.yaml at the root. It excludes task patches, reference solutions, model weights, repair wheels and evaluator helpers. A few-KiB ZIP is normal. **The 24-task local subset does not restrict the tasks Kaggle evaluates.**

Every completed task is checkpointed. After interruption/deadline, use Section 7 to download partial results. Extract them and attach as a separate private resume-results dataset. Start a new session, retain the final input dataset, and set RESUME_FROM in Section 2 to the previous **run/** folder containing run_manifest.json. Fingerprints must match; completed successes and failures are retained. A 129-task run cannot be resumed as this different subset.

The primary report retains standard grading commands. Notebook-only dependency/import repairs apply in Phase 2, not to agent generation or submitted files. Five health controls do not establish hidden-scorer parity. Earlier raw counts used a different verification environment, so compare saved patches under matching conditions before attributing gains. Sushma Exp2's **0.13** remains the best confirmed Kaggle score; Run-3 is a candidate, not a proven improvement.

## Rebuild and verification

Run prepare_final.py, which now makes the 24-task notebook the default, then check_final.py. budget_selection.json records all selected IDs/counts. validation.json records syntax, hashes, frozen subset, wrapper restoration, checkpoints and resume checks. Actual L4 inference remains pending. README_FULL129_ARCHIVED.md is historical documentation, not the current recommended workflow.
