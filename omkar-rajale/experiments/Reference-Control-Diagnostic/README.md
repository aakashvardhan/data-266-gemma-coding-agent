# CPU-only diagnosis of nine failed reference controls

## Files to upload

- `reference_control_inputs.zip`: upload as ONE new private Kaggle dataset, e.g. `Omkar Reference Control Diagnostic Inputs`.
- `reference_control_diagnostic.ipynb`: import into a copy of the working pinned Python 3.12 notebook.

## Kaggle steps

1. Create the private dataset from the ZIP; wait for extraction. Confirm `reference_controls_manifest.json`, `control_runner.py`, `control_probes.py`, `diagnostic_core.py`, and `dependency_wheels/` are present.
2. Copy the working Python 3.12 Kaggle notebook, keep Pin to original environment, and import the notebook file above. Rename to `Omkar Reference Control Diagnostic Py312`.
3. Remove earlier experiment/diagnostic/replay input datasets from this copy. Attach the new diagnostic dataset, competition data, and official developer-agent wheelhouse. Model inputs are unused and can be removed or left attached.
4. Set Accelerator None and internet off. Run Section 1 to verify Python 3.12 and install CPU-compatible harness dependencies, then Section 2 to inspect the actual verification API.
5. Run Section 3: 15 cases total. Baseline cases cover the nine failed controls and one known passing FastAPI control. Five further cases separately test repository source visibility on four Requests tasks and one HTTPX task. No agent/model or candidate patch generation occurs.
6. Download `reference_control_diagnostic_results.zip` from Section 5 and download the executed notebook. Save both under a new `results/` folder here and stop the session. Do not Save & Run All simply to download outputs.

## What it records

- Actual module paths, package/distribution versions, sys.path, and pytest environment variables.
- Snapshot repository root/src layout and relevant build/test configuration text.
- Installed pytest and Pygments entry points, plus loaded pytest trace-config and collection output.
- Requests httpbin fixtures and FastAPI async-fixture information, with the original anyio exclusion unchanged.
- Rich/Pygments Python-versus-IPython lexer guesses, classes, aliases, and plugin versions.
- Reference verification output and baseline/source-path comparison for Requests/HTTPX.

In a source_path trial, only an isolated virtualenv .pth file is added, pointing at the real snapshot package root/src directory. The diagnostic verifies that the imported Requests/HTTPX module is inside the workspace afterward. This is an explicitly labeled environment trial, not a source patch or grading change. Failure to establish that import is recorded; no installed package is silently substituted as success.

The tested V2 bundle is still installed only for FastAPI, identically to the prior replay. Other repository dependency stacks are not changed. No fixtures are fabricated and no pytest/Pygments plugins are disabled to force a pass. Tests, reference fixes, and grading flags remain unchanged. All reference fixes are evaluator controls, never inputs to a coding model.

Allow tens of minutes; Requests fixture-heavy verification can take longer. There are at most 15 pytest runs (300s cap each), collection checks (60s), and selected fixture listings (60s), plus setup. CPU only; GPU quota is unnecessary.

## Recovery and limitations

Metrics are saved after each case; Section 5 can download partial outputs after interruption. RESUME_FROM works as in the paired replay if prior output is reattached and the input/runtime fingerprint matches. Source probes do not automatically establish the correct dependency versions or exact hidden Docker scorer parity. Any further compatibility fix must be tested separately and should preserve official grading criteria.

Notebook/code syntax, manifest/hash consistency, selected IDs, reference-only scope, report aggregation, and src-path helper behavior were checked locally. The actual 15 Kaggle verification cases have not been run during preparation. See input manifest for prior-result provenance.
