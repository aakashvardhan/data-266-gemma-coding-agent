# Diagnostic v2: offline dependency bundle

## Ready-to-upload files

- `diagnostic_v2_inputs.zip`: one private dataset upload; includes the original three saved patches, diagnostic runner, manifests, and 14 dependency wheels.
- `verification_diagnostic_v2.ipynb`: import into a COPY of the working pinned Python 3.12 notebook.
- `requirements.lock.txt`: exact versions. `inputs/dependency_lock.json` adds SHA-256 hashes, metadata, and PyPI source links.
- `bundle_validation.json`: results of local offline install/import and dependency-closure checks.

## Run on Kaggle

1. Create a NEW private dataset named `Omkar Verification Diagnostic V2 Inputs` from `diagnostic_v2_inputs.zip`. Confirm the file browser shows `diagnostic_v2_manifest.json`, `diagnostic_runner_v2.py`, `saved_patches`, and `dependency_wheels` (14 wheel files).
2. Copy the working pinned Python 3.12 Kaggle notebook. Import `verification_diagnostic_v2.ipynb`; rename to `Omkar Verification Diagnostic V2 Py312`. Preserve the original diagnostic notebook/results.
3. Remove the ORIGINAL diagnostic input dataset from this copy and attach the V2 dataset. Keep competition data and the official Gemma 4 Developer Agent Wheelhouse attached. No model inputs are needed; inherited model entries may remain unused.
4. Keep Pin to original environment; select Accelerator None and internet off. Start with Section 1 (Python check and offline runtime installation), then Section 2 (API inspection).
5. Run Section 3. It replays the same 12 verification cases without model inference. Stock runs are unchanged. The dependency arm installs the bundled pinned packages into each fresh sandbox's site-packages, checks imports, then runs collection and official verification. It neither installs this remedy into the notebook host nor edits repository implementation/tests. A failed install/import is explicitly recorded and blocks that case.
6. Download `verification_diagnostic_v2_results.zip` from Section 5 and download the executed notebook. Save both in a new `results/` folder here, then stop the session. No competition submission or GPU is required. Do not Save & Run All just to download files, as it repeats the diagnostic.
7. Compare stock versus bundled-dependency results for both reference and agent patches. Inspect `imports_after_install.json`, `dependency_install.json`, collection output, and verification output. Reference pass plus candidate assertion failure indicates an agent implementation problem after that environment blocker is removed. Reference failure still needs investigation; it does not establish candidate correctness.

## What changed and why

The first diagnostic could not find dirty-equals or inline-snapshot in the competition wheels directory, so its remedy arm never installed them. This version carries its own complete pinned wheel set, verified by hashes before use. Versions of the direct packages are dirty-equals 0.11 and inline-snapshot 0.37.0; pytest is pinned to 8.4.2, matching the earlier import probe. The resolver also downloaded their transitive runtime dependencies. An extra universal colorama wheel reflects the Windows download host and is harmless on Linux; all active Linux/Python3.12 requirements were separately checked.

Other bundled test-library versions (including Rich) can differ from host versions. This is an explicit environment diagnostic, not proof of exact hidden scorer parity or attribution of every result change to one direct package. Original raw results remain preserved. Public reference fixes are evaluator controls only; no agent runs and no reference solution is fed to a model. Do not include reference fixes or this diagnostic bundle in competition submissions.

## Validation and limits

All 14 wheels are universal Python wheels. Verified SHA-256 hashes, Python 3.12 Requires-Python metadata, active Linux dependency closure, isolated offline installation, imports of the direct/transitive packages, and loading the inline-snapshot pytest entry point. Local checks ran on Windows Python 3.12.14; Kaggle uses Linux Python 3.12.13, so actual repository verification is not yet tested with this bundle. The Kaggle helper records installed module locations and all remaining errors. Full repository test suites are not run locally during preparation.

Rebuild with `prepare_v2.py` from the project root after placing downloaded wheels under `inputs/dependency_wheels`. `check_bundle.py` repeats the local bundle checks. The notebook includes guards against Python/runtime mismatch and reused output directories.
