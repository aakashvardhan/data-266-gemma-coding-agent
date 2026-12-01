# Corrected-environment paired patch replay

## Upload files

- `paired_replay_inputs.zip`: upload as ONE new private Kaggle dataset named `Omkar Corrected Patch Replay Inputs`.
- `corrected_patch_replay.ipynb`: import into a copy of the working pinned Python 3.12 Kaggle notebook.

## Run steps

1. Create the private dataset from the input ZIP. It should contain `paired_replay_manifest.json`, `replay_runner.py`, `diagnostic_core.py`, `patches/`, `dependency_wheels/`, and `dependency_lock.json`.
2. Copy the working Python 3.12 notebook. Keep Pin to original environment selected, then import `corrected_patch_replay.ipynb`. Name it `Omkar Corrected Patch Replay Py312`.
3. Remove prior experiment/diagnostic input datasets from this copy. Attach the new replay dataset, the competition dataset, and the official developer-agent wheelhouse. No model input is used; inherited model entries can remain unused.
4. Select Accelerator None; internet off. Run Section 1 to check Python 3.12 and install CPU-compatible runtime wheels. Section 2 inspects the API and sets a new output directory.
5. Run Section 3. Leave RESUME_FROM=None for a fresh run. It performs screening first (24 tasks), then the previously used validation set (12 tasks). This does not generate patches, load Gemma, or submit anything to the competition.
6. The notebook checkpoints each completed case. At completion run Section 5, download `corrected_paired_replay_results.zip`, and download the executed notebook. Save both in a new `results/` folder here. Stop the session afterward. Avoid Save & Run All just for downloading outputs, since that repeats work.
7. Review summary.json plus paired_comparison.csv, separately for screening and validation. A is Exp2; B is Run3. Controls and diagnostic-error flags must be inspected before interpreting raw counts.

## Scope

There are 108 case records: 36 tasks x (reference control + A patch + B patch). Eight saved patches are empty and are recorded as NO_PATCH without grading or regeneration. Up to 100 nonempty-patch verification cases run serially, each with its own sandbox. Each pytest verification has a 300-second cap; separate collection has a 60-second cap. Allow substantial CPU time; there is no 31B inference or GPU quota requirement.

The successful diagnostic V2 dependency bundle is installed sandbox-locally for FastAPI only, identically for both candidates and reference controls. Other repositories retain their original dependency stack so the FastAPI test bundle does not gratuitously alter Rich/Requests/HTTPX verification. Failed reference controls identify remaining concerns; this is not a claim that all repository environments are repaired. Reference fixes are evaluator controls and never enter an agent prompt. Grading tests/criteria are not changed.

Results remain a verification replay of previously generated patches. Earlier agents did not have the repaired testing setup while generating their patches. These replays are neither new model experiments nor new Kaggle scores. The combined 36-task result includes the development screening set; it is not independent validation.

## Recovery if needed

If interrupted, run Section 5 to download the partial output archive. Preserve it and the executed notebook. To resume in a later identical runtime, attach extracted previous output files as a separate private dataset, set RESUME_FROM in Section 3 to the directory containing identity.json/cases/, and rerun. The identity includes exact input hashes and runtime package/source versions; mismatches are rejected. Completed metrics.json cases are retained, unfinished cases are replayed. Do not manually edit old metrics to force a resume.

## Preparation checks

Both candidates have saved patches for identical task IDs/order in each cohort, and all saved character lengths match original metrics. The screening and validation cohorts are disjoint. Notebook code compiled locally, input/archive hashes verified, and summary aggregation was checked on representative synthetic records. Runtime and dependency logic derive from diagnostic V2, which ran successfully on Kaggle for the three FastAPI controls. The full 36-task replay has not been executed during preparation. Source patch provenance and prior outcomes are retained in the input manifest; original folders/results are unchanged.
