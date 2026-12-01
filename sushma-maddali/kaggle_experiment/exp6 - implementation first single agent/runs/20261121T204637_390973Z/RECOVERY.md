# Experiment 6 executed-notebook review

The uploaded notebook is preserved unchanged as executed.ipynb. All 24 frozen screening tasks completed on 31B with one root agent and no analyzer/LoRA. The notebook confirms 12,288 output / 2,048 thinking tokens, four-minute agent sessions, 30-second commands and 300-second official verification.

8/24 resolved (33.33%), retaining all previous seven successes and adding rich_3777. Compared with exp5: one additional success, runtime 4902.946231 seconds (81m42s) versus 4980.137068 (83m00s); timeouts 14 versus 13; empty patches two versus four. Compared with exp3: one additional success, about 2m21s more evaluation time, timeouts 14 versus 11, same two empty patches. This is one run, not a statistically established improvement or proof of which configuration change helped.

rich_3777 passed official verification despite an agent-timeout warning: late shell edits were recovered by the harness. The transcript shows repeated missing-argument edit failures before a final run_command fallback near 239.6 seconds. A timeout is not equivalent to unresolved; 13 of the 14 timed-out sessions remained unresolved. No observed task reached the 100-tool cap (maximum 43).

Reporting now shows 22 nonempty official verifier logs and two empty logs (the no-patch tasks fastapi_15661 and fastapi_14962). Agent checks were detected for 18 tasks, one task remained unknown, and five had no recognized check. Detection remains heuristic: a likely reproduction filename is evidence of an attempt, not a pass, and unrecognized custom behavior may be missed. First successful direct source edits were observed for 17 tasks, mean 91.229004 seconds; shell edits may be missed. No context-window error was visible in the saved output.

Both /kaggle/working/submission.zip and /kaggle/working/experiment_06_results.tar.gz were generated according to the final cell. Neither archive was attached, so their actual contents and the full verification error text cannot be independently inspected here. Download both; the results tarball contains the evidence needed to explain the remaining failures.

CSV/summary were recovered from displayed tables (six-decimal durations; error strings may be truncated). Original task JSON, raw traces, exact patches, runtime metadata and verifier log contents are not available in this notebook attachment. No model inference was rerun and no deliverable ZIP was generated during recovery. Experiment 6 is the strongest observed screening candidate so far, but its Kaggle score is unknown.


## Full artifacts subsequently received

The original results tarball and submission ZIP have now been uploaded and inspected. The historical notebook-only limitations above describe the initial review. ARTIFACT_REVIEW.md and artifact_audit.json supersede those limitations; authoritative reports were imported from the archive. Critical findings include missing dependencies/fixtures and incorrect verification imports in addition to implementation failures.
