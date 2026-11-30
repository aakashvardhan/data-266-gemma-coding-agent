# Ruchika exp-3: Investigators then fixer

Report label: Exp12a / Exp12b. Screening set: frozen screening_v1 (24 tasks), 31B model, 5-minute task budget, one generation per arm, improved verifier.

**What changed:** Split localisation from fixing: three parallel investigators then a fixer (A) vs one sequential investigator then a fixer (B).

**Arms:** sample_submission/ = arm A (Exp12a, parallel). control_slot_submission/ = arm B (Exp12b, sequential).

| Arm | Resolved | Timeouts | Empty patches |
|---|---|---|---|
| candidate (run/task_metrics.csv) | 10/24 | 10 | 12 |
| control slot (run/control_exp3/task_metrics.csv) | 13/24 | 11 | 7 |

**Kaggle:** Not submitted.

**Notes:** 11 of 24 tasks never reached the fixer in arm A (5 of 24 in arm B); parallel branches slowed each other about 1.8x.

**Folder contents:** experiment_N.ipynb (prepared notebook), expN_run_output.ipynb (executed Kaggle copy), agent_configs/candidate/ (agent files evaluated) and agent_configs/control_slot/ (control arm, where one ran), results/ (summary.json, task_metrics.csv, comparison and run config files, run.log), *_RUN_GUIDE.md. Full traces, task folders and the dataset zips are in the team Drive folder (Ruchika/exp-N).