# Corrected replay result

All 108 records completed, including original NO_PATCH skips. No diagnostic execution errors were recorded and no model ran. Source: `results/corrected_paired_replay_results.zip`, summary.json, paired_comparison.csv, and per-case verification text.

| Cohort | Exp2 A | Run3 B | Passing reference controls |
| --- | --- | --- | --- |
| Screening (24 tasks) | 9 | 9 | 18/24 |
| Validation (12 tasks) | 3 | 4 | 9/12 |
| Combined descriptive total | 12 | 13 | 27/36 |

Run3 gains rich_3777 and fastapi_14482, but loses fastapi_12942 relative to Exp2. All these disagreements have passing reference controls. This is a small net one-task advantage for these saved patches, not statistically established superiority or a prediction of Kaggle improvement. The combined total includes development screening tasks. Historical scores remain as originally recorded; Exp2 remains the best confirmed Kaggle configuration at user-confirmed 0.13.

The dependency repair reveals Exp2 screening passes on fastapi_12942 and fastapi_14303, Run3 screening pass on fastapi_14303, and Run3 validation pass on fastapi_14482 that were previously blocked by the local environment. No patches were generated or changed to obtain these replay results.

## Remaining failed reference controls

- Rich rich_4070, rich_3296: Python files are identified as IPython in syntax tests; rich_3296 also has rendering mismatches. rich_3064 has syntax-color rendering differences. Inspect Pygments/plugin/version compatibility rather than assuming these are candidate-fix defects.
- Requests requests_7502 and requests_6592: recursive httpbin fixture dependency appears in hundreds of setup errors. Inspect pytest-httpbin fixture/plugin availability and setup.
- Requests requests_7315 and requests_7309: reference patches fail. At least requests_7309 traceback imports code from `/usr/local/lib/python3.12/dist-packages/requests/utils.py`, rather than the patched workspace. This is direct evidence of package-import contamination and motivates checking editable installation/src-layout handling across repositories. Do not treat reference failure as proof the source fix is incorrect.
- HTTPX httpx_3672: collection fails because httpx.Stream is absent. Verify the imported package origin/version before choosing a remedy.
- FastAPI fastapi_15763: async tests report that a suitable plugin is missing; verification disables anyio explicitly. Inspect intended harness/plugin support before changing any test flags.

These nine tasks are unresolved evaluator/reference-control concerns, not certified agent failures. Passing controls establish that the controls run here, not full hidden-scorer parity. Next investigate imported repository package origins, test-plugin loading, and compatibility on these nine tasks with CPU-only controls. Preserve tests and official grading criteria. Avoid another agent-tuning run until the comparison's remaining blockers are understood or explicitly scoped out.
