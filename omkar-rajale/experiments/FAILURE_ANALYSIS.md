# Public-run failure audit

Reviewed the original per-task metrics and available traces for Sushma Exp2, Omkar Run2/Run3, and validation A/B. Examined verification outputs in the downloaded task harness results. Earlier Sushma Exp3/4 have recovered notebook evidence but incomplete original task artifacts; prior aggregate comparisons do not establish root causes for every failure. The script `audit_failures.py` reproduces the structured observations in `failure_audit.json` without model execution.

| Run | Resolved | Timeouts | Timeouts that still resolved | Empty patches | Explicit context failures | Tasks with missing-argument observations | Tasks with missing test-module errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Sushma Exp2 | 7/24 | 13 | 1 | 5 | 0 | 3 | Not measurable: original verification output absent in supplied harness results |
| Omkar Run2 | 7/24 | 12 | 2 | 4 | 0 | 3 | 3 |
| Omkar Run3 | 8/24 | 12 | 3 | 3 | 2 | 4 | 4 |
| Validation A | 3/12 | 5 | 1 | 0 | 0 | 2 | 3 |
| Validation B | 3/12 | 5 | 0 | 0 | 1 | 2 | 4 |

Categories overlap. Missing modules are verification observations, not proof of the cause of every failure. Tool-observation counts depend on available trace content; absence of an observed error does not establish absence of all related problems.

## Concrete findings

- Empty patches have multiple causes. Run3 fastapi_15661 repeatedly reads release scripts and searches symbols, including an analyzer delegation, without an edit before timeout. Run2 fastapi_15661 includes missing filepath tool errors. Run3 rich_3296 aborts after large source/test reads with a context-window error before an edit.
- Timeout is an operational outcome rather than a diagnosis. Run3 rich_4006 spends about 117 seconds between reading code and its next command, then its reproduction command times out after 114 seconds. Run3 fastapi_15661 uses the time exploring without editing. Other tasks repeat editing/testing. Some timeout patches pass verification, so counting every timeout as a failed patch is incorrect.
- Incorrect implementations remain even when a nonempty patch is submitted. requests_7315 produces '//v:h' instead of '/v:h'. requests_7309 fails parsing edge cases. fastapi_15588 uses validation error wording that does not match expected behavior. rich_4070 verification reports missing names such as escape/zlib/getpass. The audit does not claim these all share one underlying cause.
- Verification health is a material confound. Run3 fastapi_12942 and fastapi_14303 cannot import dirty_equals; fastapi_14962 and fastapi_14978 encounter inline_snapshot import failures. Validation A has missing test modules on three tasks and B on four. Some also have API/import failures that could be caused by incomplete patches. A collection failure must not automatically be treated as either an agent bug or an environment bug.
- Explicit context failures occur on two Run3 tasks and one validation-B task, but not in the supplied Exp2/Run2 metrics. Requested 16,384 output tokens plus at least 16,385 prompt tokens exceeds the 32,768 combined limit. Reducing retained reasoning can help context growth but cannot eliminate large file/tool-output effects or correct invalid patches.
- The best confirmed Kaggle score remains Exp2's user-confirmed 0.13. Run3 gained one screening task but tied on identical unused-task successes. No global reliability improvement is established by these small single runs.

## Revised immediate recommendation

Keep Run4 prepared but defer its full GPU evaluation until a verification-health check. Replay saved public-task patches through Phase 2 without model inference for a small diagnostic set: a known pass (e.g. fastapi_14786), a dirty_equals failure (fastapi_14303), and an inline_snapshot failure (fastapi_14962). Check sandbox dependency installation, imports, pytest collection, and executable paths. As an evaluator-only control, the public reference fix may help distinguish environment failure from a bad candidate patch; never provide reference fixes or grading patches to the coding agent.

If an environment correction is necessary, apply it to local evaluation setup, preserve raw previous results, and rerun both reference and candidate consistently. Do not modify grading tests or add competition-submission hacks. Hidden scorer parity cannot be assumed from local subprocess behavior. Then decide whether the isolated include_thoughts=false test is worth a full screen. It remains a defensible context-management experiment, not a demonstrated solution to the dominant failure modes.
