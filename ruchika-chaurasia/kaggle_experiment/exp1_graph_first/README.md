# Ruchika exp-1: Graph-first prompt

Report label: Exp10. Screening set: frozen screening_v1 (24 tasks), 31B model, 5-minute task budget, one generation per arm, improved verifier.

**What changed:** Single agent told to query the code graph first; code-analyzer sub-agent kept.

**Arms:** sample_submission/ = graph-first agent (Exp10). control_slot_submission/ = fresh run of the Exp8 agent.

| Arm | Resolved | Timeouts | Empty patches |
|---|---|---|---|
| candidate (run/task_metrics.csv) | 13/24 | 10 | 1 |
| control slot (run/control_exp3/task_metrics.csv) | 14/24 | 12 | 2 |

**Kaggle:** Planned Kaggle submission (submission.zip). Score: [PENDING]. Graph tools were used on 1 of 24 tasks (control: 5 of 24).

**Notes:** Internal labels in the files say "experiment 11" and the archive is named experiment_08_results: this is the same experiment.

**Folder contents:** experiment_N.ipynb (prepared notebook), expN_run_output.ipynb (executed Kaggle copy), agent_configs/candidate/ (agent files evaluated) and agent_configs/control_slot/ (control arm, where one ran), results/ (summary.json, task_metrics.csv, comparison and run config files, run.log), *_RUN_GUIDE.md. Full traces, task folders and the dataset zips are in the team Drive folder (Ruchika/exp-N).