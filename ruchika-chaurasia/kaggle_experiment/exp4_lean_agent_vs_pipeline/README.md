# Ruchika exp-4: Single lean agent vs three-stage pipeline

Report label: Exp13a / Exp13b. Screening set: frozen screening_v1 (24 tasks), 31B model, 5-minute task budget, one generation per arm, improved verifier.

**What changed:** Single agent with four phases (A, arm S) vs localizer, fixer, reviewer pipeline (B, arm P).

**Arms:** sample_submission/ = arm S (Exp13a). control_slot_submission/ = arm P (Exp13b, pipeline).

| Arm | Resolved | Timeouts | Empty patches |
|---|---|---|---|
| candidate (run/task_metrics.csv) | 13/24 | 11 | 2 |
| control slot (run/control_exp3/task_metrics.csv) | 10/24 | 16 | 5 |

**Kaggle:** Not submitted (arm S identical in design to Exp14b).

**Notes:** Pipeline: 19 of 24 tasks reached the fixer and 10 reached the reviewer.

**Folder contents:** experiment_N.ipynb (prepared notebook), expN_run_output.ipynb (executed Kaggle copy), agent_configs/candidate/ (agent files evaluated) and agent_configs/control_slot/ (control arm, where one ran), results/ (summary.json, task_metrics.csv, comparison and run config files, run.log), *_RUN_GUIDE.md. Full traces, task folders and the dataset zips are in the team Drive folder (Ruchika/exp-N).