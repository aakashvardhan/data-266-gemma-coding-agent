# Experiment 8: paired screening review

## Observed result

Exp8 resolved 14/24 (58.33%) versus the fresh exp3 control's 12/24 (50.00%) in the same run and exp7 Phase-2 verification environment: two gains, no losses. Retained all 12 control successes. New successes: requests_7502 and rich_3777. This is a local paired screening improvement of 8.33 percentage points; it is not a demonstrated Kaggle improvement over exp3's confirmed 0.13.

| Measure | Fresh exp3 control | Exp8 |
|---|---:|---:|
| Resolved | 12/24 | 14/24 |
| Agent timeouts | 11 | 10 |
| Empty patches | 4 | 1 |
| Obvious scratch-only patches | 2 | 1 |
| Detected post-edit verification attempts | 12 | 14 |
| Full evaluation duration | 4848.443516s (80m48s) | 5442.649162s (90m43s) |
| Observed edits within 60s | 7 | 7 |

Full duration increased 594.205646 seconds (9m54s), approximately 12.26%. Both durations include setup, generation and verification, excluding shared model startup. They are not the competition's generation-only budget.

## Did editing start earlier?

No convincing evidence in this run. Among the same 18 tasks with an observed direct-file edit in both arms, mean first edit was 96.547714 seconds for control versus 99.479762 seconds for exp8. Seven tasks in each arm had an observed edit within 60 seconds. Candidate-wide mean is 129.176049 over 22 observed edits versus control's 96.547714 over 18, but that unpaired average has different coverage. Shell edits can be missed; null observations are not proof of no production edit.

The gains do not isolate the effect of more time. requests_7502's last recorded submit_patch occurred around 225.7 seconds, within the old four-minute allowance; it passed 338 tests. rich_3777 had source edits around 286.5, 292.6 and 297.2 seconds and passed 99 tests after agent timeout/patch recovery, consistent with extra time helping that case. Prompt changes and run-to-run generation variation also differ. Three of exp8's ten timed-out tasks resolved; seven did not. Checkpoints were not reliably followed.

## Environment and artifact checks

All 43 per-sandbox preflights passed (20 control, 23 candidate), and the genuine httpbin fixture preflight passed. Main and control runtime/config/source fingerprints match. The control's six config files are byte-identical to original exp3, retaining 4-minute tasks, 120-second commands and 4096/12288 token settings. Candidate differs only in eval_config.yaml and the agreed main-prompt addendum. Both arms use the same verifier/dependency identity and fixed 24-task order. Paired comparison was recomputed from all 48 task records and matches the saved report.

The submission ZIP passes CRC and contains exactly the six candidate files, matching local input bytes. No control configurations, reporting files or verifier repair are included. No ZIP was regenerated or inference rerun during review. Original full logs/traces remain in ../../experiment_08_results.tar.gz; authoritative summary/config/metrics/control reports were imported beside this review.

## Limits and recommendation

Exp8 is a promising candidate for the next leaderboard test, with an observed gain under a matched local verifier. One run per arm and combined budget/workflow changes do not establish statistical significance or which change helped. Rich lexer/rendering compatibility caveats remain. Remaining failures include incorrect SSE error text, missing release script, incomplete PEP695/router/root-path/import changes, grapheme/style problems and one no-patch task. Do not compare historical exp3's faulty-verifier 7/24 directly with exp8's 14/24 or claim doubled agent capability.

Before submission, account for the 12-hour aggregate generation/setup limit. This 24-task screening result does not establish full hidden-set runtime safety with a five-minute task cap. Full public-task finalist evaluation is still pending, and exp8's Kaggle score is unknown.
