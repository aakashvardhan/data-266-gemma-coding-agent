# Local experiment metrics

Stage: screening. No Kaggle score has been measured.

| Arm | Resolved | Rate | Timeouts | Empty patches | Total evaluation minutes |
|---|---:|---:|---:|---:|---:|
| teammate_exp8 | 12/24 | 50.0% | 9 | 1 | 91.6 |
| candidate | 13/24 | 54.2% | 10 | 2 | 95.8 |

Durations include setup, generation and local grading; exclude shared model startup.
Resolved values come directly from the harness. Diagnostic annotations never change them.
Missing dependencies and possible Rich lexer mismatches require environment review.
Screening informed prompt development. Validate selected configurations on untouched tasks.

## candidate versus teammate_exp8

Delta: +4.17 percentage points.
Gained: fastapi_12942.
Lost: none.
