# Exp8 0.15 baseline: one minimal-edit/import-preservation instruction

This replaces the next unrun experiment based on the older 0.13 Run-3 agent. It uses the actual six files from Sushma's **experiment 8 submission.zip**, reported by the user to score **0.15**.

Only one bullet is inserted in prompts/system.md, asking for targeted edits and preserving imports needed elsewhere in the file. All other agent files and settings remain identical: **31B root + analyzer, no adapters, five minutes/task, command timeout 30s, thinking 4096, output 12288, include_thoughts=true, temperature 0.2, top-p 0.95, 100 tools and 150 turns**. See agent_change.diff and candidate_agent/ for review. These review files do not need a separate upload.

## Quota-conscious comparison

The new private input ZIP is only about **27 KB**. It supplies the exact Exp8 source agent, the one-line change identity and its 24 saved generated patches. It contains no base-model weights or golden reference patches. Continue to reuse the existing **Omkar Final 31B Run3 Inputs** dataset for trusted notebook helpers and offline verification dependencies; the old 0.13 agent in that dataset is not the agent evaluated here.

Before loading the model, the notebook replays the saved Exp8 patches under the same repaired local verifier used for the new candidate. This uses no model generation. The original 14/24 count may change because Sushma's original verifier still had Rich compatibility issues. The replayed baseline is the matched correctness comparator; do not attribute a replay-only gain to a better agent. Its CPU-only duration is not comparable to a full generation/evaluation duration.

Only the new candidate runs on the GPU, on the same 24 screening tasks: 12 FastAPI, 8 Rich, 3 Requests, 1 HTTPX. Capped agent time is **120 minutes**; allow roughly **2–3 hours total**, including startup, CPU checks/replay and verification, without a completion guarantee. A three-hour soft deadline/checkpoints are retained. There is no fresh Exp3 control generation, second baseline GPU run or 129-task generation run.

## Kaggle instructions

1. Do not run the older **Run3-Minimal-Edit-Imports** notebook as well. Preserve old results and stop any old session.
2. Create a **new private Kaggle dataset** named **Omkar Exp8 Minimal Edit Inputs** by uploading **exp8_minimal_edit_inputs.zip**. Wait for extraction. Confirm exp8_extension_manifest.json, baseline_agent/, saved_exp8_patches/ and original summary/metrics are present.
3. Copy the working **pinned Python 3.12** notebook. Retain **Pin to original environment** and import **exp8_minimal_edit_imports_24tasks.ipynb**. Rename it **Omkar Exp8 Minimal Edit Imports 24 Tasks Py312**.
4. Attach competition data, the official developer-agent wheelhouse, the existing **Omkar Final 31B Run3 Inputs** dataset, the new **Omkar Exp8 Minimal Edit Inputs** dataset, and **Google Gemma 4 / Other / gemma-4-31b-it-qat-w4a16-ct / version 2** model. Remove unrelated custom diagnostic/experiment input datasets and other model variants.
5. Select **L4 x4**, internet off. Leave **RESUME_FROM=None** for a fresh run.
6. Run Sections **1–2**. Verify these messages before proceeding:
   - **LOCAL EVALUATION: 24 screening tasks only**
   - **ONLY AGENT CHANGE: minimal-edit/import-preservation prompt bullet on the 0.15 Exp8 agent**
   - **UNCHANGED EXP8 SETTINGS: 5 minutes; command 30s; thinking 4096; include_thoughts=True; output 12288**

   Both input datasets and the copied agent are hash-checked against their source archives; the candidate must differ only in prompts/system.md. The existing final-input dataset supplies helpers, not its older agent configuration.
7. Run **Section 3**: five dependency preflights and five reference health checks, followed by verification-only replay of the saved Exp8 patches. If an assertion/infrastructure error occurs, download evidence with Section 7 and stop before model startup. Normal failed baseline patch tests are expected and recorded.
8. Run **Section 4** for one 31B model-server startup, then **Section 5** to generate/evaluate only the new candidate. Progress is **[1/24] ... [24/24]**. The server stops when the loop exits. The comparison reports original Exp8 count (14), current replayed baseline count, candidate count, gains/losses and any empty-patch passes separately.
9. Run **Section 6** only after completion and review. It packages the exact evaluated candidate; its payload hashes must match the expected one-instruction change. Packaging is not a decision to submit.
10. Run **Section 7**, download **exp8_minimal_edit_imports_results.zip**, candidate **submission.zip**, and the executed notebook. Save all three in this experiment's **results/** folder. Stop the GPU session once downloads finish. Do not Save & Run All merely to download.
11. Return the matched comparison and actual patches for review before using a daily submission. Keep Sushma's 0.15 agent as the confirmed/reported fallback; local screening improvement is not a guaranteed hidden-score improvement.

## Recovery and limitations

For interruption, preserve partial outputs with Section 7. Extract the result ZIP and attach as a private resume-results dataset. In a fresh pinned session set RESUME_FROM to the previous **run/** directory. Identity must match this candidate, both input datasets, data and runtime. Completed candidate results and baseline replay records are retained. Earlier experiments cannot resume as this new agent.

The main verifier keeps its original tests and grading flags and applies previously checked environment fixes only in Phase 2. The same profile grades saved baseline and new candidate patches. Baseline saved patches are not passed to the agent; generation still gets only the competition task's issue and snapshot through the official harness. Scratch-only patches and empty-patch passes require review; the report does not count an empty pass as a nonempty implementation gain.

This is still one new sampled generation on a development set. The baseline generation occurred earlier and the corrected verifier differs from Sushma's original one; matching Phase-2 replay improves comparability but does not prove full generation/distribution parity. The 0.15 score is user-reported, not generated by these local checks.

## Local verification

validation.json records notebook syntax, input ZIP hashes, exact original Exp8 payload identity, the actual prompt mutation, unchanged settings, and synthetic tests of no-model replay/checkpoint retention and empty-pass accounting. These local tests do **not** grade the real repository snapshots or run a GPU model. Actual Kaggle execution remains pending. Rebuild with prepare_experiment.py, then check_experiment.py.
