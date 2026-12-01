# Verification diagnostic: no model inference

## Files

- `verification_diagnostic.ipynb`: import this into a copy of the working pinned Python 3.12 Kaggle notebook.
- `diagnostic_inputs.zip`: upload as ONE private Kaggle dataset. Contains saved public-task patches, their hashes, a manifest, and the Phase-2-only runner.
- `diagnostic_runner.py`: readable local copy of the diagnostic implementation.
- `inspected_api_provenance.json`: source and wheel hashes for the public swegemma 0.2.11 API inspected during preparation.
- `prepare_diagnostic.py`: rebuild assets from the project root.

## Kaggle steps

1. Upload `diagnostic_inputs.zip` through Kaggle Datasets > New Dataset. Name it `Omkar Verification Diagnostic Inputs`, visibility Private. Wait for extraction.
2. Copy the working Python 3.12 notebook; retain Pin to original environment. Import `verification_diagnostic.ipynb` into the copy.
3. Rename the Kaggle notebook `Omkar Verification Diagnostic Py312`.
4. Select Settings > Accelerator > None. Keep internet off. This does not require a GPU, model weights, graph data tools, or competition submission.
5. Attach competition data, the official Gemma 4 Developer Agent Wheelhouse, and the new diagnostic input dataset. Remove older experiment/validation configuration datasets from this copy. Inherited model inputs may be removed; none are read.
6. Run Section 1. It requires Python 3.12 and installs CPU-compatible runtime wheels while excluding GPU serving/training packages. It does not install dirty-equals or inline-snapshot into the host environment as a remedy. If import/install fails, save the error before changing dependencies; this CPU path has not been executed on Kaggle during preparation.
7. Run Section 2 and retain its displayed source/signature. The installed runtime may differ from the inspected public wheel, even at the same version.
8. Run Section 3. It performs 12 verification cases serially: 3 tasks x 2 patch sources x 2 dependency modes. It checkpoints each case and preserves full command outputs, import origins, collection output, dependency install attempts, verification text, and runtime/source metadata.
9. Run Section 5 to download `verification_diagnostic_results.zip`. Also download the executed notebook. Save both in a new `results/` folder here, then stop the session. Do not select Save & Run All merely to preserve downloads, since that repeats the diagnostic.
10. Review reference-control and saved-agent results together before changing local evaluation setup or starting Run4. The notebook includes interpretation guidance.

## Cases and limitations

- `fastapi_14786`: known saved-agent passing patch, serving as a control.
- `fastapi_14303`: prior missing dirty_equals error.
- `fastapi_14962`: prior missing inline_snapshot error.

Saved patches come from Omkar Run3. Public reference fixes/test patches are loaded from competition tasks only inside verification; no agent runs. Each case has a fresh sandbox. The stock arm keeps the official helper behavior. The diagnostic arm attempts offline --no-deps installation of only missing dirty-equals and inline-snapshot into that sandbox's virtualenv site-packages. It does not change source fixes, tests, or verification criteria. Missing wheels or transitive dependencies are recorded, not silently ignored or counted as repaired.

The public 0.2.11 source returns immediately from editable-package/test-dependency setup for SubprocessManager. The diagnostic preserves the original manager class name and records import locations to investigate the actual consequences. It does not alter that behavior globally or claim parity with hidden Docker evaluation.

Allow roughly 15–45 minutes in ordinary cases, but this is an estimate. There are 12 bounded pytest runs (300 seconds each), separate collection checks (60 seconds each), and setup overhead; repeated timeouts can make it longer. GPU quota is not needed when Accelerator is None.

## Local validation

The exact public verification API, subprocess implementation, and configuration source were inspected from the small organizer wheel. Notebook cells and helper passed syntax checks, upload patch hashes were checked, and patch sources were verified nonempty. This environment lacks the competition snapshots and Kaggle runtime, so the actual sandbox replays have not been executed locally. The notebook clearly records exceptions and incomplete cases.
