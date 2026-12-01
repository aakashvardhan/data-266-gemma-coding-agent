# Environment repair results

Reviewed 2026-11-22 from `results/environment_repair_diagnostic_results.zip` and its executed notebook. All 16 cases completed without diagnostic errors; no model loaded. All five dependency preflights passed on Kaggle with the revision-2 bundle.

| Control | Baseline | Repair | Conclusion |
| --- | --- | --- | --- |
| requests_7502 | Failed | Source + genuine httpbin fixtures: passed | Repository imports plus missing test dependencies caused the prior failure |
| requests_6592 | Failed | Source + genuine httpbin fixtures: passed | Same blocker; repository declares the older fixture provider version |
| rich_4070 | Failed | Clean sandbox, Pygments 2.20.0: passed | Isolating unrelated host dependencies resolves this control |
| rich_3296 | Failed | Clean 2.20.0: failed; clean 2.17.2: passed | Dependency compatibility matters; use the demonstrated older stack for the older snapshot |
| rich_3064 | Failed | Clean 2.20.0: failed; clean 2.17.2: failed | Remains unreliable locally. Older Pygments reduced failures to one Markdown rendering assertion but did not fully fix the reference control |
| fastapi_15763 | Failed | pytest-asyncio default: failed; explicit auto mode: passed | Installing the plugin alone is insufficient. Auto mode is a separate configuration trial, not an unchanged-command pass |
| fastapi_14786 | Passed | Baseline control retained | No regression in the known passing control |

Summary: baseline 1/7, unchanged-command repair trials 4/8, separate async auto trial 1/1. Trial counts include multiple conditions for the same task and must not be read as a new agent score. Five of the six previously unresolved controls can now pass under demonstrated conditions, but one of those conditions changes async test configuration. The three source-path repairs established in the preceding diagnostic remain separate evidence.

For the final notebook, retain the tested Run-3 agent unchanged and apply dependency/import repairs only in local Phase-2 verification. Preserve standard grading commands in the primary report: fastapi_15763 and rich_3064 remain explicitly flagged until their standard reference controls pass. Do not ship evaluator repairs or reference patches in submission.zip, do not infer candidate success from a passing reference patch, and do not claim a new Kaggle score from these diagnostics.

The final all-public GPU evaluation is prepared in `../Final-31B-Run3/`. Sushma Exp2's user-confirmed Kaggle 0.13 remains the best confirmed competition result; Run3 remains a candidate with only a small preliminary local advantage.
