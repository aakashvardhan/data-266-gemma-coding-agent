# CPU-only environment repair diagnostic

This is a reference-only follow-up to Reference-Control-Diagnostic. It tests repairs for the six remaining controls before spending GPU time generating new patches. It does not modify any previous experiment or submission.

## Revision 2: use the corrected input bundle

The first Kaggle preflight exposed Flasgger 0.9.5 importing `imp`, which Python 3.12 removed. The wheel-only resolver selected this old release because newer Flasgger releases are distributed as source archives. Revision 2 pins Flasgger 0.9.7.2.dev2 and includes a universal wheel built locally from the unmodified official PyPI source. Its utils module uses importlib. Source and wheel hashes are recorded in `flasgger_build_provenance.json`. This is an explicitly pinned development release; the local checks do not establish Kaggle environment parity.

Upload `environment_repair_inputs_v2.zip` as a new private dataset named **Omkar Environment Repair Diagnostic Inputs V2**. Stop the current session, remove the original environment-repair dataset, attach V2, and rerun Sections 1 and 2 before Section 3. The existing notebook works with the corrected bundle; alternatively import the updated notebook, which asserts revision 2. Stopping/restarting avoids reusing Python modules loaded from the old dataset. Do not attach both datasets. The generic `environment_repair_inputs.zip` is also rebuilt with the same revision-2 contents.

## Files to use

- `environment_repair_inputs.zip`: upload this entire ZIP as one new private Kaggle dataset. It includes the runner, probes, original FastAPI dependency bundle, five repair wheel sets, manifests, and package hashes.
- `environment_repair_diagnostic.ipynb`: import this notebook into a copy of the working pinned Python 3.12 Kaggle notebook.
- `results/`: save the resulting ZIP and executed notebook here.
- `bundle_validation.json`: local checks and their limits. Linux native HTTP fixture startup and the actual task controls still need Kaggle execution.

## Kaggle instructions

1. On Kaggle, create a new dataset by uploading `environment_repair_inputs.zip`. Title: **Omkar Environment Repair Diagnostic Inputs**. Visibility: **Private**. Click Create and wait for processing/extraction. Do not upload the notebook as part of the dataset.
2. Copy the working Python 3.12 notebook and keep **Settings > Environment Preferences > Pin to original environment**. Import `environment_repair_diagnostic.ipynb` into that copy. Rename it **Omkar Environment Repair Diagnostic Py312**. Importing into a newly created Python 3.13 notebook will not work.
3. Set **Settings > Accelerator > None** and keep internet off.
4. Remove earlier custom experiment/diagnostic/replay datasets from this notebook copy. Attach exactly these three inputs: the competition data; the official **Gemma 4 Developer Agent Wheelhouse**; and **Omkar Environment Repair Diagnostic Inputs**. Gemma model inputs are unused and can be removed.
5. Run Section 1. It asserts Python 3.12, finds the input manifest, and installs CPU-compatible official harness wheels. No model is initialized.
6. Run Section 2. It checks the harness API and performs five offline preflight checks in temporary clean environments. Both Requests sets start the genuine local httpbin fixture and make a loopback HTTP request. Rich sets check dependency imports without host IPython. The async check verifies auto mode runs an unmarked coroutine. Continue only after **All five dependency sets passed preflight**. If preflight raises an exception, download the diagnostic outputs using Section 5 and stop; do not rerun inference.
7. Run Section 3 with `RESUME_FROM=None`. Wait for **16/16 cases** and the summary table. Some baseline/default-plugin failures are expected; a `DIAGNOSTIC_ERROR` is a setup/execution problem to investigate, not evidence of an incorrect reference patch.
8. Run Section 5 and click **Download environment repair results**. Save `environment_repair_diagnostic_results.zip` under this folder's `results/` directory. Download the executed `.ipynb` there as well. The direct ZIP link includes the preflight report and any completed case checkpoints, including after a partial run.
9. Stop the Kaggle session using the power button after both files are downloaded. Do not use Save & Run All merely to obtain files, and do not submit this diagnostic to the competition.

Estimated duration: about **20–45 minutes**, depending on CPU load and Requests test-server behavior; allow longer if verification timeouts occur. This is an estimate, not a time limit. No GPU quota is needed.

## What the 16 cases compare

| Cases | Count | Change |
| --- | --- | --- |
| Baseline | 7 | Six remaining failures plus known passing fastapi_14786; original setup retained |
| Requests fixture repair | 2 | Expose workspace/src/requests, install genuine pytest-httpbin/httpbin and its offline dependencies |
| Clean Rich, Pygments 2.20.0 | 3 | Disable inherited host site-packages only inside the sandbox venv; install complete test/runtime bundle; expose workspace Rich |
| Clean Rich, Pygments 2.17.2 | 2 | Same isolated setup with older compatible Pygments for rich_3296 and rich_3064 |
| FastAPI async plugin, default mode | 1 | Add pytest-asyncio without changing the grading command |
| FastAPI async auto configuration | 1 | Same dependency repair plus explicitly recorded `--asyncio-mode=auto` |

Requests uses pytest-httpbin 2.1.0 for requests_7502 and 2.0.0 for requests_6592, matching their captured project dependency declarations. Both use httpbin 0.10.2 with Flask 2.2.5/Werkzeug 2.2.3 and the source-built Flasgger 0.9.7.2.dev2 wheel. Other resolved dependencies are frozen by filename, metadata, and SHA-256 in `repair_dependency_lock.json`; this is a candidate compatible environment, not a claim to reconstruct exact historical pins.

Rich clean environments have no installed Rich wheel: the snapshot's patched source is imported. They contain pytest 8.4.2, Markdown-it-py 3.0.0, attrs, typing-extensions, and either Pygments version. Both Pygments versions satisfy the snapshots' declared ^2.13.0 range. Installing only those dependencies in a clean test venv avoids unrelated notebook lexer plugins; it does not edit lexer code or expected snapshots.

## Interpretation and safeguards

- These runs use public reference patches only within verification. No reference patch is exposed to an agent or used for model training.
- There is no model server, agent execution, patch generation, GPU requirement, or competition submission.
- Original assertions, task/test selections, reference patches, and grading exclusions remain intact. The **async auto condition is a separately labeled configuration experiment**, not an unchanged-command verification result. It does not remove `-p no:anyio` or skip any async tests. The pytest-asyncio documentation explains that default strict mode and auto mode handle unmarked async tests differently: https://pytest-asyncio.readthedocs.io/en/stable/concepts.html .
- Genuine pytest-httpbin supplies a local server fixture; no fixture is fabricated. See https://pypi.org/project/pytest-httpbin/2.1.0/ . External internet remains off.
- All repairs are confined to disposable sandbox virtualenv files. Preparation hashes tests and root build/pytest configuration before and after and asserts they are identical. The host notebook receives only the same CPU harness bootstrap as the prior diagnostic.
- `summary.json` separates baseline, unchanged-command repairs, and the async configuration trial. `repair.json`, `grading_command.json`, environment probes, collection output, and verification output preserve evidence. Every case is checkpointed.
- A reference passing does not establish hidden-scorer parity or turn an agent's earlier failure into a win. After selecting a defensible environment, replay both agents' saved patches alongside reference controls under identical conditions.

## Recovery

After interruption, run Section 5 to preserve partial outputs. To resume, extract the prior output ZIP, attach its directory as a dataset, and set `RESUME_FROM` in Section 3 to that extracted directory. The runner checks matching input/runtime fingerprints. Start from Section 2 again to obtain a fresh output path; do not reuse an existing OUT directory directly.

Local regeneration: run `build_flasgger_wheel.py`, then `download_dependencies.py` with network access, then `prepare_diagnostic.py` and `check_bundle.py`. `validate_fixture_stacks.py` downloads equivalent Windows native wheels and exercises all five preflight checks locally. Windows validation artifacts are outside the uploaded input directory. Kaggle does not need to run preparation/download scripts.
