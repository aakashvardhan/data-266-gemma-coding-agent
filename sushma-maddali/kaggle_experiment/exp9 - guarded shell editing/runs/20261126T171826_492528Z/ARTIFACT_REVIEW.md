# Experiment 9: guarded shell editing review

## Result

Exp9 resolved 13/24 (54.17%) versus the fresh exp8 control's 12/24 (50.00%). It retained all 12 control successes and gained fastapi_12942. This is a one-task local paired gain in one run. Historical exp8 resolved 14/24 and scored 0.15 on Kaggle, so exp9 has not established an overall improvement over the best baseline. Relative to historical exp8's success set, exp9 loses rich_3777 and gains none.

| Measure | Fresh exp8 control | Exp9 |
|---|---:|---:|
| Resolved | 12/24 | 13/24 |
| Agent timeouts | 10 | 11 |
| Empty patches | 2 | 1 |
| Obvious scratch-only patches | 1 | 0 |
| Detected post-edit verification | 15 tasks | 13 tasks |
| Observed edits within 60s | 9 | 5 |
| Full evaluation duration | 5600.812606s (93m21s) | 5522.886807s (92m03s) |
| File-tool failures | 26 | 0 |
| Shell write-command failures | 0 | 3 |

Duration fell 77.925799 seconds (about 1.39%). Both arms include setup, generation and verification, excluding shared model startup. One of exp9's 11 agent timeouts resolved; ten did not.

## Editing hypothesis

The main agent cannot call edit_file/write_file in the candidate, so zero failures for those tools is partly structural and is not proof that editing became reliable. Reporter observed 25 successful Python write commands with production diffs. Three failed Python write commands occurred on rich_3518 (which eventually resolved): invalid && placement after heredoc, malformed heredoc quoting, and a replacement AssertionError. These are not directly interchangeable with file-tool failure counts, and the counter can include scratch writes.

Observed editing did not become earlier. Across the same 16 tasks with timestamps in both arms, control mean first edit was 96.883968 seconds versus 129.717821 seconds for exp9. Across all observed tasks, means were 100.846344 (21 control observations) and 142.182196 (18 candidate observations). Different capture methods and missing/opaque/truncated shell evidence limit timing conclusions; timestamps are observations rather than exact ground truth. Detected post-edit checking also fell from 15 tasks to 13, and unknown cases rose from five to seven.

## Remaining failures

Failures still include PEP695 HTTP 422 instead of 200, incomplete byte-response serialization, missing strict_content_type router support, a broken root-path/escaping patch (collection failure), wrong SSE error text, missing scripts.prepare_release implementation, Rich style/lexer issues, a broken Console property causing pytest startup failure, a verifier timeout on rich_4006 and no patch for rich_4070. Removing editing tools did not address incomplete diagnosis/scope or late implementation consistently.

## Integrity and recommendation

All 45 import/dependency preflights passed; main and control runtime/config/source fingerprints match. The control config tree is byte-identical to exp8, both have five-minute task and 30-second command budgets, and the verifier/dependency bundle is unchanged. Recomputed paired comparison matches all 48 task records. Candidate ZIP passes CRC and matches all six candidate input files exactly. No control/report/repair files are included in the submission ZIP. No inference or archive regeneration was performed in this review.

Keep exp8 as the primary baseline and best confirmed Kaggle candidate (0.15). Exp9 shows a small paired resolution gain and fewer empty/scratch-only patches, but does not meet the earlier-editing/more-verification objective and has no Kaggle result. The fresh exp8 control itself dropped from the historical 14 to 12 successes, illustrating run variability. A single one-task gain is insufficient to confidently replace exp8. Known Rich verifier compatibility caveats remain. Full traces, commands, patches and official output remain in ../../experiment_09_results.tar.gz; authoritative key reports were imported beside this review.
