# Paired validation: Sushma Exp2 versus Omkar Run3

## Upload and run

1. Upload `validation_inputs.zip` as ONE private Kaggle dataset, e.g. `Omkar Paired Validation Inputs`. Kaggle extracts its contents. Both notebooks use this same dataset and select their own configuration arm.
2. Copy the working Python 3.12 Kaggle notebook. Keep its original environment pinned. Import `validation_A_exp2.ipynb` into that copy.
3. Remove earlier experiment input datasets. Attach the new validation dataset, competition data, official wheelhouse, and Google Gemma 4 `gemma-4-31b-it-qat-w4a16-ct`, Other/v2. Other attached model variants can remain.
4. Select L4 x4, keep internet off, and run. The first installation cell checks Python 3.12. Section 2 should show 12 tasks and `validation_unused_v1`.
5. At completion, use the last cell's download link to save `validation_A_exp2_results.zip`. Download the executed notebook too, then stop the session. A submission ZIP is preserved in the download; no competition submission happens automatically.
6. Repeat with `validation_B_run3.ipynb` in another copy of the working pinned notebook, using the SAME dataset and inputs. Download `validation_B_run3_results.zip` and its executed notebook, then stop the session.
7. Store downloads in separate `results/A_exp2/` and `results/B_run3/` folders here. Compare per-task resolved flags, gains/losses, timeouts, empty patches, and duration. Preserve the original configuration while evaluating; changing settings during a run invalidates the comparison.

Budget roughly 1–1.5 hours per run, plus queue waiting; actual setup and verification time can vary. The four-minute limit caps agent time per task, not the entire task evaluation.

## Frozen task selection

`inputs/validation_unused_v1.json` records 7 FastAPI, 4 Rich, and 1 Requests task selected using seed 266 from sorted unused IDs. All 12 are excluded from the original 24-task screening manifest. HTTPX has no remaining unused public task. Selection did not use solutions, verification patches, or model results. Unused status is relative to the supplied reviewed experiments; check whether other teammates have tuned on these IDs.

Both configurations use 31B, no adapters, 4 minutes/task, 100 tool calls, 150 turns, 120-second command timeout, 16,384 maximum output tokens, and 4,096 thinking tokens. Only `prompts/system.md` differs, by the previously tested retrieval instruction.

Outputs from prior runs were cleared. Notebook Python cells were syntax checked locally, manifests checked for uniqueness/non-overlap, and both agent configurations compared byte-for-byte. GPU inference and official harness validation must run on Kaggle.

The notebook's saved input metadata may still list inputs inherited from the source notebook; attach the resources above explicitly. A local imported notebook alone cannot guarantee Kaggle retains a Python 3.12 environment.
