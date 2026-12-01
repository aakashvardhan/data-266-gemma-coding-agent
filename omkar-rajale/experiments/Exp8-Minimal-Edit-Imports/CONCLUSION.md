# Exp8 minimal-edit/import-preservation result

Reviewed 2026-11-26. Recommendation: do not submit this candidate. Retain Sushma Exp8 (reported Kaggle 0.15).

Both arms cover the identical 24 screening tasks. Saved Exp8 patches were replayed under the same repaired local verifier used for the new candidate; the baseline was not regenerated.

| Measure | Saved Exp8 | Minimal-edit candidate |
| --- | ---: | ---: |
| Resolved under common verifier | 15/24 (62.5%) | 12/24 (50.0%) |
| Empty patches | 1 | 2 |
| Generation timeouts | 10 in original generation | 9 |

No gained tasks. Lost tasks: fastapi_12942, rich_3777, httpx_3672. All three candidate agents reached the five-minute timeout and left patches that failed functional assertions: discriminator request handling, TTY_INTERACTIVE handling, and HTTP connection-close/reset behavior respectively. The Rich stderr also contains a wrapt startup warning, but its recorded failing assertion concerns the candidate's console behavior; all five reference health checks passed.

All 12 candidate passes have nonempty patches. All 24 candidate tasks completed, with no recorded infrastructure exceptions. The candidate took 96.16 evaluator minutes. Baseline replay took 5.37 CPU verification minutes; these times are not comparable generation runtimes.

Sushma's original local result was 14/24. Replaying its exact saved patches with the repaired verifier gives 15/24; that extra pass is an evaluator difference, not a newly improved agent. The fair comparison is 15 versus 12. This is one stochastic run and does not prove the instruction always harms performance, but provides no reason to spend a submission on it.

The intended import-preservation failure remains: rich_4070 fails collection with NameError because inspect is undefined. The prompt bullet did not reliably prevent missing required imports.

The standalone submission.zip passes ZIP integrity checking, matches the copy inside the results archive and every local candidate_agent file. It contains six expected files with agent.yaml at root. Settings remain thinking 4096, include_thoughts true, output 12288, five-minute tasks and 30-second commands. SHA-256: eedeb42e175a028cafe9bf2e6054b08bafb78bb9f724c0a94065e0e03de9cdc0.

Evidence: results/exp8_minimal_edit_imports_results.zip, particularly run/comparison_with_exp8.json, run/task_metrics.json, run/exp8_saved_patch_replay/metrics.json, run/health/summary.json and per-task verification.txt files. Counts were independently checked against both 24-row metric files. Original artifacts were preserved.
