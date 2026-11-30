# Ruchika exp-2: Fast-loop prompt (two arms)

Report label: Exp11a / Exp11b. Screening set: frozen screening_v1 (24 tasks), 31B model, 5-minute task budget, one generation per arm, improved verifier.

**What changed:** Prompt with speed rules (batch calls, range reads, edit early).

**Arms:** sample_submission/ = arm A (Exp11a, graph tools and analyzer removed). control_slot_submission/ = arm B (Exp11b, speed prompt only, graph tools kept).

| Arm | Resolved | Timeouts | Empty patches |
|---|---|---|---|
| candidate (run/task_metrics.csv) | 11/24 | 12 | 7 |
| control slot (run/control_exp3/task_metrics.csv) | 12/24 | 9 | 3 |

**Kaggle:** Not submitted.

**Notes:** The batching instruction was ignored: 0 of 1,068 turns made more than one tool call.

**Folder contents:** experiment_N.ipynb (prepared notebook), expN_run_output.ipynb (executed Kaggle copy), agent_configs/candidate/ (agent files evaluated) and agent_configs/control_slot/ (control arm, where one ran), results/ (summary.json, task_metrics.csv, comparison and run config files, run.log), *_RUN_GUIDE.md. Full traces, task folders and the dataset zips are in the team Drive folder (Ruchika/exp-N).