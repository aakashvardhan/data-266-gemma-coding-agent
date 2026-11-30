# Ruchika exp-6: Single agent plus one graph-search call

Report label: Exp15. Screening set: frozen screening_v1 (24 tasks), 31B model, 5-minute task budget, one generation per arm, improved verifier.

**What changed:** S-fast plus search_similar_code and one prompt sentence to call it once with the dotted symbol name.

**Arms:** sample_submission/ = arm G (Exp15). Single-arm run, no control slot.

| Arm | Resolved | Timeouts | Empty patches |
|---|---|---|---|
| candidate (run/task_metrics.csv) | 12/24 | 10 | 4 |

**Kaggle:** Not submitted.

**Notes:** The graph call was used on 6 of 24 tasks; all 6 returned results and 5 of those 6 tasks were solved (7 of 18 without), but this is confounded by task ease.

**Folder contents:** experiment_N.ipynb (prepared notebook), expN_run_output.ipynb (executed Kaggle copy), agent_configs/candidate/ (agent files evaluated) and agent_configs/control_slot/ (control arm, where one ran), results/ (summary.json, task_metrics.csv, comparison and run config files, run.log), *_RUN_GUIDE.md. Full traces, task folders and the dataset zips are in the team Drive folder (Ruchika/exp-N).