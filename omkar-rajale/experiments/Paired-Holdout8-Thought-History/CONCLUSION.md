# Paired holdout result and submission decision

**Observed leaderboard follow-up, 2026-11-25:** the submitted include_thoughts=false candidate scored **0.06**, compared with **0.13** for Run-3 true. The earlier submit recommendation below is superseded: this small one-run local holdout did not predict the leaderboard outcome. Keep the true configuration as the best confirmed baseline. Do not infer a particular hidden-task failure mechanism from aggregate scores or spend another submission on an unchanged repeat merely to investigate. Historical evidence and the empty-patch caveat are retained below.

Reviewed the uploaded executed notebook and results/paired_holdout8_thought_history_results.zip against the previously verified A and B submission archives. Original evidence is preserved.

## Completed comparison

All 16 evaluations completed, yielding eight complete pairs. All eight frozen reference controls pass, the notebook contains no error outputs, and neither arm reports an infrastructure exception. Task order, balanced AB/BA schedule, runtime and model are as prepared. Both arm configurations in the downloaded evidence match their respective previously verified submission files byte for byte.

| Metric | A: Run-3, thoughts=true | B: thoughts=false |
| --- | --- | --- |
| Reported resolved | 2/8 | 5/8 |
| Nonempty passing patches, conservative review | 2/8 | 4/8 |
| Context-window errors | 1 | 0 |
| Agent timeouts | 4 | 1 |
| Empty patches | 2 | 1 |
| Evaluator minutes, excluding startup/preflight | 28.96 | 26.17 |

Both arms pass requests_7433 and fastapi_13537. B additionally reports passes on fastapi_14851, rich_3043 and fastapi_5624, with no A success lost. The latter two are nonempty implementation patches with passing test output (96 tests and one test respectively). The candidate addresses the Rich export HTML layout and copies the FastAPI security-scope list instead of mutating the shared list.

## Important scoring caveat

fastapi_14851 passes nine local tests with **an empty candidate patch**. A timed out without a patch before verification; B reached verification without changes and passed. The official local verification function can grade an empty patch without applying a source change. Therefore this raw reported gain is not evidence that the candidate implemented a fix. Do not claim three newly fixed tasks or treat the full 5/8 as a conservative code-correction rate. Discounting this anomalous no-change pass still leaves B with four nonempty passing patches versus A's two, two additional implementation wins and no lost baseline wins.

The nonfatal inherited Rich sitecustomize/wrapt warning appears even when the relevant tests pass; the successful rich_3043 verification exits zero and passes 96 tests. No evaluator or grading flags were changed to obtain that outcome.

## Decision

**Recommend submitting the already verified include_thoughts=false candidate now.** The fresh holdout provides supporting evidence beyond the repeatedly used screening set: two additional nonempty passing fixes, no lost baseline successes, fewer timeouts/context errors, and slightly lower evaluator time. The earlier 24-task screening also favored B by one resolved task with no lost wins. This is a pragmatic use of the daily submission under the GPU constraint, not statistical proof or a promise to exceed the existing 0.13 Kaggle score. Eight holdout tasks and one sampled run per arm remain limited evidence.

No further identical GPU run is needed. Upload the existing archive at:

`../Run3-Exclude-Thought-History/results/submission.zip`

It matches the B agent files in this paired evidence exactly. Its SHA-256 remains:

`6908f7171420f0c91a3bc46f9443ba0e50730bf151fc486da0dfd764aa14796e`

Only include_thoughts changes from true to false relative to the confirmed 0.13 Run-3 agent; thinking budget remains 4096 and all other five files/settings are unchanged. Submit that agent ZIP, not paired_holdout8_thought_history_results.zip. Retain the existing 0.13 submission as the confirmed fallback and record the new Kaggle result when available. No competition submission was performed by this review.
