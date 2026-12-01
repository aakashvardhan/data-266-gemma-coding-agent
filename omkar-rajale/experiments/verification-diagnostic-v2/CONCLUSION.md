# Diagnostic v2 outcome

All 12 cases completed. Bundle installation and post-install imports succeeded in every dependency-arm case. Model inference was not run. Source: `results/verification_diagnostic_v2_results.zip`, case_metrics.csv, summary.json, imports_after_install.json, and verification.txt.

| Task | Stock saved | Stock reference | Dependency-bundle saved | Dependency-bundle reference |
| --- | --- | --- | --- | --- |
| fastapi_14786 | Pass | Pass | Pass | Pass |
| fastapi_14303 | Collection blocked by dirty_equals | Same blocker | Pass | Pass |
| fastapi_14962 | Collection blocked by inline_snapshot | Same blocker | Fail after collection succeeds | Pass |

Reference controls improve from 1/3 to 3/3. Saved-agent patches improve from 1/3 to 2/3 on these diagnostic tasks. This is a dependency-environment effect on fixed patches, not an improved agent or Kaggle score.

The fastapi_14303 saved Run3 patch had been undercounted by the stock local environment: it passes official verification once the bundle is installed. fastapi_14962 still has implementation/behavior failures (including bytes not JSON serializable, custom response HTML mismatch, and OpenAPI mismatch) after dependencies are available. Its reference fix passes, establishing that this case can be verified in the repaired local setup. Detailed output includes four failed tests, two passed, and two errors; inspect individual traces before attributing every error to the same code defect.

Scope: this bundle fixes the demonstrated blockers for these three FastAPI tasks. It does not certify all 129 environments or hidden Docker scorer parity. Dependency versions beyond the direct packages also change inside the sandbox, as explicitly recorded; do not attribute every difference solely to one package. Original screening and validation scores remain unchanged in the historical record.

Next: replay the stored patches from Exp2 and Run3 on both prior task cohorts using the same repaired verification setup, without regenerating patches. Include test-library controls for any newly failing environment; do not blindly insert the bundled Rich package into a Rich repository's implementation path. Label new results as corrected-environment patch replays, retain original scores, and only then choose the next agent experiment. Agent generation in earlier runs also lacked test dependencies, so replay alone cannot recover improvements that a better testing environment might have enabled during generation.
