# Ruchika exp-5: Single agent speed cap

Report label: Exp14a / Exp14b. Screening set: frozen screening_v1 (24 tasks), 31B model, 5-minute task budget, one generation per arm, improved verifier.

**What changed:** Arm S with thinking 1024 and max output 4096 (candidate) vs arm S unchanged (control).

**Arms:** sample_submission/ = S-fast (Exp14a). control_slot_submission/ = arm S unchanged (Exp14b).

| Arm | Resolved | Timeouts | Empty patches |
|---|---|---|---|
| candidate (run/task_metrics.csv) | 13/24 | 7 | 3 |
| control slot (run/control_exp3/task_metrics.csv) | 13/24 | 9 | 0 |

**Kaggle:** Planned Kaggle submission (submission.zip = S-fast). Score: [PENDING].

**Notes:** Repeating arm S gave 13/24 twice, so a 1-2 task difference is noise.

**Folder contents:** experiment_N.ipynb (prepared notebook), expN_run_output.ipynb (executed Kaggle copy), agent_configs/candidate/ (agent files evaluated) and agent_configs/control_slot/ (control arm, where one ran), results/ (summary.json, task_metrics.csv, comparison and run config files, run.log), *_RUN_GUIDE.md. Full traces, task folders and the dataset zips are in the team Drive folder (Ruchika/exp-N).