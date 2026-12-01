# Diagnostic result

All 12 verification cases completed, with no model loaded. Evidence: `results/verification_diagnostic_results.zip` (`case_metrics.csv`, `summary.json`, per-case import probes and dependency installation outputs).

| Task | Saved patch, stock | Reference fix, stock | Saved patch, attempted remedy | Reference fix, attempted remedy |
| --- | --- | --- | --- | --- |
| fastapi_14786 | Passed | Passed | Passed | Passed |
| fastapi_14303 | Collection error: dirty_equals | Same collection error | Same error; installation failed | Same error; installation failed |
| fastapi_14962 | Collection error: inline_snapshot | Same collection error | Same error; installation failed | Same error; installation failed |

The reference control fails to collect the same tests as the candidate on the two suspect tasks. This confirms an environment blocker in these local verification cases; candidate correctness remains undetermined. The passing control confirms basic replay and verification work in this runtime, not that every task environment is correct.

The attempted remedy did not execute successfully: offline pip reported no matching distribution for dirty-equals and inline-snapshot using the supplied competition wheels directory. Therefore this run does not test the effect of successfully installing them. diagnostic_install_failed=true on the passing control simply reflects attempts to install missing optional probe packages; it does not invalidate its recorded passing tests.

Import probes confirm the snapshot FastAPI is imported from the sandbox workspace, while pytest, Starlette, and Pydantic are inherited from the host environment. Broader dependency-version parity with the hidden Docker scorer remains unverified.

Next: inventory attached wheel resources, obtain compatible wheels for the missing test packages (and their actual dependencies) if absent, and repeat verification-only saved/reference comparisons. Keep original diagnostics and scores unchanged. Do not mark these saved patches correct, alter grading tests, infer hidden scorer failure, or treat context changes as the remedy for this environment blocker.
