# Exp8 Existing Tests First

Your edited system prompt was checked against Sushma's actual Exp8 submission.zip: only main-prompt Section 3 changes to the agreed existing-tests-first policy. The other five agent files are byte-identical. No unsuccessful minimal-edit addition is included. See agent_change.diff.

Settings stay 31B root plus analyzer, no LoRA, thinking 4096, include_thoughts=true, output 12288, temperature 0.2, top_p 0.95, five-minute tasks, 30-second commands, 100 tool calls, 150 turns. Same 24 task IDs and order: 12 FastAPI, 8 Rich, 3 Requests, 1 HTTPX. No 129-task generation run.

## Upload and run

1. Stop any previous GPU session after saving its outputs. Create a new PRIVATE Kaggle dataset named **Omkar Exp8 Existing Tests First Inputs**. Upload only **exp8_existing_tests_first_inputs.zip** from this folder. Wait for extraction; confirm exp8_tests_first_manifest.json, candidate_agent/, baseline_agent/, cached_baseline/, and cached_baseline_provenance.json are visible. Do not upload the whole experiment folder.
2. Copy the working pinned Python 3.12 notebook. Keep **Pin to original environment**. Import **exp8_existing_tests_first_24tasks.ipynb** and rename the Kaggle notebook **Omkar Exp8 Existing Tests First 24 Tasks Py312**. The notebook title may need changing manually after import.
3. Keep competition data, **Gemma 4 Developer Agent Wheelhouse**, **Omkar Final 31B Run3 Inputs**, and the Google **gemma-4-31b-it-qat-w4a16-ct / Other / version 2** model. Attach the new **Omkar Exp8 Existing Tests First Inputs** dataset. Remove the previous **Omkar Exp8 Minimal Edit Inputs** and unrelated diagnostic/experiment datasets. Only the 31B model variant is needed. The Final Run3 dataset provides tested helpers and repair wheels, not its old agent.
4. Choose **L4 x4**, internet off. Keep **RESUME_FROM=None**. No GPU baseline rerun is required. Allow roughly 2–3 hours total; 24 x 5 minutes is a two-hour agent-time ceiling, with setup/startup/verification additional and a three-hour soft deadline.
5. Run Sections **1 and 2**. Check that Python is 3.12, the task message says **24 screening tasks only**, the only change says **existing-tests-first Section 3 replacement**, and settings say **5 minutes; command 30s; thinking 4096; include_thoughts=True; output 12288**. Hash checks must pass before inference.
6. Run Section **3**. Five dependency preflights and five reference health controls must pass. It checks cached baseline provenance against task data, runtime and verifier/helper hashes, then prints **REUSED BASELINE: 15/24; no baseline inference and no baseline replay performed.** If a check fails, stop before model startup and preserve the error output; do not bypass assertions. The baseline's recorded replay durations belong to the previous run, not this session.
7. Run Section **4** to start one 31B model server. Run Section **5** to evaluate only the new candidate: progress should be **[1/24]** through **[24/24]**. Completed task checkpoints are saved; the server is stopped when the evaluation loop exits. If the deadline interrupts the run, preserve partial evidence instead of restarting all tasks.
8. After 24 tasks complete, run Section **6** to validate and package the exact evaluated candidate. This creates **submission.zip** for review; it does not submit it.
9. Run Section **7**. Download **exp8_existing_tests_first_results.zip**, **submission.zip**, and the executed notebook. Save them under this folder's **results/** directory. Stop the GPU/session after verifying downloads. Do not select Save & Run All just to download files.
10. Review matched baseline 15/24 versus candidate resolved/nonempty passes, gained/lost task IDs, errors, timeouts and actual verification commands before using a daily submission. Keep Sushma's reported 0.15 as the best baseline; a local gain is not a guaranteed leaderboard gain.

## Baseline reuse and provenance

The cached baseline is the exact 24 saved Exp8 patches previously replayed in Exp8-Minimal-Edit-Imports/results/exp8_minimal_edit_imports_results.zip, under the same repaired verifier profile. It resolved 15/24, compared with Sushma's original 14/24. The extra pass is an evaluator difference, not agent improvement. These are baseline records only; the failed 12/24 minimal-edit candidate is not reused as the baseline. Reference patches and cached grading records are not passed into agent generation.

Input files are hashed. Baseline rows, runtime, task data, verification source and helper/wheel hashes must match. Fresh reference checks still run. No baseline inference or saved-patch replay runs in this notebook. The candidate prompt and archive payload are validated against the intended single-policy change.

## Local checks and recovery

prepare_experiment.py rebuilds inputs/notebook from the edited sample_submission and prior archived results. check_experiment.py checks notebook syntax, dataset hashes, actual copied agent payload hashes, comparison behavior and empty-pass accounting without a model. These checks do not execute Kaggle's repository evaluator.

For interruptions, use Section 7 to preserve outputs; attach extracted previous results as a private resume dataset and set RESUME_FROM to its run/ directory. Only results with this exact candidate fingerprint can resume. Old Exp8 or minimal-edit candidate results cannot resume as this new candidate. Never change the prompt midway through a run.
