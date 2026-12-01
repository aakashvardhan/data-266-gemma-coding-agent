# Omkar's Gemma 4 Agent Experiments: Results, Metrics and Findings

**Report evidence cutoff:** November 30, 2026, America/Los_Angeles.  
**Project:** DATA 266, Project Group 2, San José State University.  
**Author / experiment owner:** Omkar Haribhau Rajale.  
**Purpose:** Evidence for Omkar's contribution to the final project report. This document covers only Omkar's experiments, validation studies and verification diagnostics. Teammate configurations appear only when required to identify a comparison baseline; their experiment histories and contributions are outside this document's scope.

## 1. Abstract

This document reports Omkar's experiments with Gemma 4 software-engineering agents, including thinking-budget changes, symbol-based retrieval, thought-history retention, a minimal-edit/import-preservation prompt, paired validation, and CPU-only verification diagnostics. A fixed 24-task public screen supported the main comparisons, with separate 12-task and eight-task follow-up cohorts.

Omkar's documented Kaggle scores were 0.05 for the starter, 0.13 for Run-3 and 0.06 after disabling thought history. Local improvements did not consistently transfer to Kaggle. The import-preservation candidate resolved 12/24 tasks versus 15/24 for the saved comparison baseline under the same repaired verifier and was not submitted. CPU-only diagnostics identified dependency and repository-import defects that affected local grading. The existing-tests-first candidate remains prepared without completed results. No completed fine-tuning or reinforcement-learning experiment is claimed for Omkar.

## 2. Evidence scope and reporting conventions

The evidence hierarchy is: saved per-task metrics, patches and verifier output; executed notebook outputs; prior artifact reviews; user-provided Kaggle screenshots/reports; and presenter-reported slide summaries. The latter two support reported leaderboard values, not hidden-task diagnostics. Historical review files contain recommendations written before later scores arrived. This document uses later observed outcomes where they supersede those recommendations.

- **Local resolution rate** is the fraction of attempted tasks the local harness reports resolved, with the denominator stated explicitly.
- **Kaggle public score** is recorded separately. We do not infer the number of hidden tasks, their IDs or the exact number solved from a rounded score.
- **Reference controls** use public reference fixes only inside verification. They are evaluator checks, not agent-generated successes.
- **Replay** regrades saved patches without generating new patches. It is not another model architecture or a new trained agent.
- **NR** means the metric is not reliably available in the reviewed source, not zero.
- **Prepared / pending** means code exists but no executed result is available here. It must not be described as a completed experiment.
- **No recorded infrastructure exception** does not mean an agent had no tool/model errors or that its implementation was correct.

### 2.1 Experiment naming crosswalk

The following numbering covers Omkar's experiments only. A teammate's baseline keeps its source label where a comparison requires it.

| Report label | Drive experiment | Workspace folder | Interpretation |
| --- | --- | --- | --- |
| Omkar O1 | Exp-1 | `Reference/experiments/Omkar/Run-1` | Submitted starter, Kaggle 0.05 |
| Omkar O2 | Exp-2 | `Reference/experiments/Omkar/Run-2-thinking-1024` | Thinking-budget study, local only |
| Omkar O3-initial | Part of Exp-3 | `Reference/experiments/Omkar/Run-3-symbol-retrieval` | Initial local Run-3 result |
| Omkar O3-final | Exp-3 main submitted evidence | `Reference/experiments/Omkar/Final-31B-Run3` | Same agent, later run with repaired local evaluation, Kaggle 0.13 |
| Omkar O4 | Exp-4 | `Reference/experiments/Omkar/Run3-Exclude-Thought-History` | Only thought-history flag changed, Kaggle 0.06 |
| Omkar O5 | Exp-5 | `Reference/experiments/Omkar/Exp8-Minimal-Edit-Imports` | Sushma Exp8-based import-preservation policy, local only |
| Omkar O6-prepared | Proposed next experiment | `Reference/experiments/Omkar/Exp8-Existing-Tests-First` | Existing-tests-first policy, no result files as of cutoff |

Do not count O3-initial and O3-final as different submitted agent configurations.

## 3. Problem, data and implemented pipeline

The agent receives a repository issue and its corresponding source snapshot, investigates the code with the permitted tools, edits implementation files and produces a unified patch. The local verifier applies the patch in a fresh sandbox and runs the task's verification procedure. We optimize issue resolution while respecting time, tool and context budgets. The supplied proposal motivates graph-aware coding agents and later training stages [E1].

### 3.1 Public data inventory

| Repository | Public tasks | Screening tasks |
| --- | ---: | ---: |
| fastapi/fastapi | 67 | 12 |
| Textualize/rich | 48 | 8 |
| psf/requests | 13 | 3 |
| encode/httpx | 1 | 1 |
| **Total** | **129** | **24** |

The counts above were recomputed from `Reference/competition/tasks.jsonl` and the archived screening metrics [E3]. Available assets include issue records, snapshots, code graphs, embeddings, offline wheels, starter configurations and the harness guide. Our processing emphasized valid task IDs, asset availability, consistent task order, source/configuration hashes and reliable sandbox imports. We did not train a separate learned feature matrix from these assets.

### 3.2 System components

1. **Configuration and serving:** YAML configuration selects the model, tools, prompt and optional analyzer. vLLM serves the permitted quantized 31B model for the later experiments.
2. **Investigation and retrieval:** the root agent reads source and searches code. Supplied tools expose similar-code search, graph neighbors and subgraphs. An optional analyzer performs read-only investigation.
3. **Implementation:** the root agent invokes shell and file-editing tools and attempts focused checks before calling `submit_patch`.
4. **Verification:** a fresh subprocess sandbox applies the generated patch and grades it with the task's tests. Later local-only remedies address dependencies and import origins.
5. **Reporting and packaging:** per-task metrics, patches and verification outputs support comparisons. A separate `submission.zip` contains the agent configuration and prompts, with `agent.yaml` at the archive root.

Baseline tools already included graph/search capabilities. O3 changed how the agent was instructed to prioritize text search and symbol-aware retrieval; it did not introduce a newly trained graph model or establish a graph-free versus graph-enabled causal comparison.

### 3.3 Runtime and compute

Reviewed later runs use Python 3.12.13 and four NVIDIA L4 GPUs. Recorded package versions include `swegemma 0.2.11`, `adk-submission 0.2.13`, `adk-eval-core 0.1.0`, `vllm 0.19.1`, `google-adk 1.36.1` and `litellm 1.82.4` [E5, E7]. The root model is `gemma-4-31b-it-qat-w4a16-ct`.

The project operated with a limited personal GPU quota and, as reported during development, one competition submission per day. We therefore used short public screens, CPU-only patch replay and cached comparisons rather than repeatedly generating a full public-task run. These are historical operating constraints, not a fresh verification of current Kaggle rules.

Reported experiment durations generally sum wall time around `evaluate_task`, including its setup and verification, but excluding initial model-server startup and notebook preflight. They are not total billed GPU quota or complete notebook wall time. CPU replay durations are not comparable with generation-and-verification durations.

The proposal discusses a 12-hour competition runtime constraint. It is not a per-task local notebook setting, and elapsed submission queue/status time is not proof of actual agent execution time. This evidence set does not independently establish the current hidden evaluator's task count, scheduling, or accounting details.

## 4. Experimental design and metrics

### 4.1 Cohorts

| Cohort | Unique tasks | Intended use | Notes |
| --- | ---: | --- | --- |
| Two-task smoke test | 2 | Initial setup and baseline | Too small to estimate broad ability |
| `screening_v1` | 24 | Repeated development comparisons | 12 FastAPI, 8 Rich, 3 Requests, 1 HTTPX |
| `validation_unused_v1` | 12 | Initial Exp2 versus Run3 comparison | Disjoint from the 24 screening tasks |
| Paired thought-history follow-up | 8 | True/false comparison on then-unused tasks | Four FastAPI, three Rich, one Requests; disjoint from the previous 36 |

The two smoke tasks are included in the screening cohort. The reviewed screening, validation and later holdout therefore span **44 unique public tasks**, not 46. Replays reuse these same tasks. There is no completed 129-task finalist generation/evaluation result in this workspace. After a cohort has informed development, it is no longer a pristine independent holdout for subsequent tuning.

The proposal's approximately 80/25/24 train/validation/evaluation split was a plan. The executed workflow instead used a 24-task development screen and the two disjoint follow-up cohorts above. Do not claim the planned split or a held-out training experiment was implemented.

### 4.2 Definitions and interpretation

`local_resolution_rate = resolved_tasks / completed_tasks`.

Additional diagnostics include agent session timeouts, empty patches, context-window errors, tool calls, time to first observed source edit, attempted agent verification and verifier exit status. An attempted check need not have passed. Shell-based edits can be missed by direct-tool first-edit detectors. Categories overlap: a timed-out agent can leave a patch that passes verification. Do not add timeout, context-error and empty-patch counts to obtain the number of failed tasks.

An empty patch that passes local tests is not evidence of an implemented correction. We retain raw harness results but separately report nonempty-patch passes where this affects the conclusion.

## 5. Omkar experiments

### 5.1 Configuration changes

| Run | Main change | Thinking | Output cap | Thoughts retained | Task / command limit | Topology |
| --- | --- | ---: | ---: | --- | --- | --- |
| O1 | Starter with provided sample adapters configured | 4096 | 16384 | true | 1 min / 60 s | Root + analyzer |
| O2 | Sushma S2 baseline with reduced thinking budget | 1024 | 16384 | true | 4 min / 120 s | Root + analyzer |
| O3-initial / final | S2-based text search before symbol/graph retrieval | 4096 | 16384 | true | 4 min / 120 s | Root + analyzer |
| O4 | O3 with only `include_thoughts=false` | 4096 | 16384 | false | 4 min / 120 s | Root + analyzer |
| O5 | Original S8 plus minimal-edit/import-preservation bullet | 4096 | 12288 | true | 5 min / 30 s | Root + analyzer |
| O6-prepared | Original S8 with only existing-tests-first Section 3 replacement | 4096 | 12288 | true | 5 min / 30 s | Root + analyzer |

Later candidates use temperature 0.2, top-p 0.95, 100 tool calls and 150 turns. O1 instead uses 10 tool calls and 50 turns. O2 onward in this table use no LoRA adapters. O1's supplied adapters are configuration evidence, not evidence that this team trained an adapter.

### 5.2 Local generation metrics

| Run | Resolved | Timeouts | Empty patches | Evaluator min | Mean tool calls/task |
| --- | --- | ---: | ---: | ---: | ---: |
| O1 smoke test | 0/2 (0.00%) | 2 | 2 | 2.16 | NR |
| O2 thinking 1024 | 7/24 (29.17%) | 12 | 4 | 78.94 | 21.75 |
| O3 initial | 8/24 (33.33%) | 12 | 3 | 77.74 | 22.25 |
| O3 final, repaired local verifier | 10/24 (41.67%) | 11 | 6 | 82.21 | 17.46 |
| O4 thoughts=false | 11/24 (45.83%) | 11 | 7 | 83.51 | 17.08 |
| O5 import-preservation | 12/24 (50.00%) | 9 | 2 | 96.16 | 24.75 |

Mean tool calls above are calculated from the available per-task tool-count fields and are descriptive. They do not include unrecorded work or imply a lower number is better.

### 5.3 Findings by experiment

**O1: valid starter baseline.** Both smoke tasks timed out without patches. The Kaggle submission nevertheless completed with public score 0.05 on its separate evaluation. Local 0/2 and Kaggle 0.05 describe different evaluations and are not contradictory [E4].

**O2: reducing thinking to 1024 did not improve the screen.** It solved the same seven tasks as Sushma S2. S2 recorded 13 timeouts and five empty patches; O2 recorded 12 and four. O2's evaluator time was 18.55 seconds longer. These small operational differences do not establish a benefit, and no separate O2 Kaggle score was reported [E5].

**O3: a preliminary retrieval-policy gain.** The original local run solved 8/24 versus S2's 7/24, retaining its seven passes and gaining `rich_3777`. Its original traces recorded two explicit context-window failures. On 12 then-unused validation tasks, both arms solved the same three tasks. A later O3 run using the unchanged agent and repaired verification solved 10/24 and scored 0.13 on Kaggle. The change from the original 8/24 to 10/24 mixes a fresh model sample with an evaluator change; it is not a second retrieval innovation [E5–E7].

**O4: local improvement did not transfer.** Only the shared `include_thoughts` flag changed from true to false; the thinking budget stayed 4096. On the 24-task screen, local passes increased from 10 to 11, context errors decreased from three to one, timeouts remained 11 and empty patches increased from six to seven. The gain was `rich_3718`, with no lost baseline successes in that screen. A later eight-task paired follow-up also favored false locally. However, the submitted candidate scored 0.06 versus the prior 0.13. The observed score drop supersedes the earlier local recommendation to submit. The aggregate scores do not establish exactly why hidden performance regressed [E8, E9].

**O5: import-preservation instruction failed to improve Exp8.** We added one bullet to the exact reported 0.15 S8 agent and kept its other five agent files unchanged. The previous S8 patches resolved 15/24 when replayed under the candidate's repaired verifier, versus their historical 14/24 under Sushma's earlier profile. The new candidate solved 12/24, with zero gained tasks and losses on `fastapi_12942`, `rich_3777` and `httpx_3672`. All 12 passes had nonempty patches. The five reference health controls passed, and no infrastructure exception was recorded. The candidate still failed `rich_4070` with undefined `inspect`. We did not recommend submitting this candidate [E10].

**O6-prepared: existing-tests-first policy.** The candidate replaces only Section 3 of the original S8 main prompt. It asks the agent to read existing relevant tests before writing custom reproductions and to prioritize targeted repository tests after editing. It keeps 4096 thinking, true thought history, output 12288, five-minute tasks, 30-second commands and the analyzer. The prepared notebook reuses the cached 15/24 S8 baseline with provenance checks, plus fresh reference health checks. As of the cutoff, `results/` is empty: there is no measured resolution rate, Kaggle score or demonstrated gain [E11].

### 5.4 Archived and superseded templates

`Run-4-context-history` is an earlier S2-based unrun template. It is not the executed O4 experiment, which starts from the submitted O3 agent. `Run3-Minimal-Edit-Imports` is an unrun older 0.13-based template, superseded by O5's S8 baseline. Neither counts as a completed evaluation or additional Kaggle submission.

## 6. Disjoint follow-up evaluations

### 6.1 Twelve-task S2 versus O3 validation

| Metric | A: S2 | B: O3 |
| --- | ---: | ---: |
| Tasks evaluated | 12 | 12 |
| Resolved under the original local profile | 3 (25.00%) | 3 (25.00%) |
| Agent timeouts | 5 | 5 |
| Empty patches | 0 | 0 |
| Explicit context-window errors | 0 | 1 |
| Evaluator minutes | 41.22 | 40.92 |

Both passed `fastapi_9425`, `fastapi_14077` and `rich_3905`. The approximately 18-second aggregate time difference and equal successes did not establish a robust O3 improvement. Later repaired-environment replay of the same saved patches produced A=3/12 and B=4/12, with only nine of 12 public reference controls passing at that diagnostic stage. Keep the historical generation outcome and replay outcome separate [E6, E15].

### 6.2 Eight-task paired thought-history follow-up

One model server evaluated both configurations on eight then-unused public tasks with alternating AB/BA order. All eight reference controls passed, all 16 agent evaluations completed and neither arm recorded an infrastructure exception.

| Metric | A: O3, thoughts=true | B: O4, thoughts=false |
| --- | ---: | ---: |
| Raw harness passes | 2/8 (25.00%) | 5/8 (62.50%) |
| Conservative nonempty-patch passes | 2/8 (25.00%) | 4/8 (50.00%) |
| Context-window errors | 1 | 0 |
| Timeouts | 4 | 1 |
| Empty patches | 2 | 1 |
| Evaluator minutes | 28.96 | 26.17 |

Both arms passed `requests_7433` and `fastapi_13537`. B added nonempty passing fixes on `rich_3043` and `fastapi_5624`. Its additional raw pass on `fastapi_14851` used an empty patch and therefore is not evidence of a generated correction. The subsequent Kaggle 0.06, compared with O3's 0.13, demonstrates that even this apparent small-cohort advantage did not transfer. It does not reveal a specific hidden-task failure mechanism [E9].

## 7. CPU-only verification diagnostics

These investigations evaluated saved patches and public reference controls without model inference. Diagnostic case counts include repeated conditions for the same task; they are not distinct solved issues or additional Kaggle submissions.

| Diagnostic | Completed records | Key result | Interpretation |
| --- | ---: | --- | --- |
| Verification-Diagnostic | 12/12 | Reference fixes pass 1/3 stock and 1/3 after attempted remedy | Required wheels were absent; attempted installation did not solve dependency failures |
| verification-diagnostic-v2 | 12/12 | Reference fixes 1/3 stock, 3/3 repaired; saved patches 1/3 stock, 2/3 repaired | Real missing dependencies explained some apparent candidate failures |
| Corrected-Patch-Replay | 108/108 | S2/O3 screen 9/24 vs 9/24; validation 3/12 vs 4/12; reference controls 27/36 | Limited saved-patch advantage, with nine unresolved evaluator controls |
| Reference-Control-Diagnostic | 15/15 | Baseline controls 1/10; separate source-path trials 3/5 | Repository import origin was a measurable blocker |
| Environment-Repair-Diagnostic | 16/16 | Baseline 1/7; unchanged-command repair trials 4/8; separate async-auto trial 1/1 | Several dependency/version fixes worked; async configuration must be labeled separately |

### 7.1 Environment defects and tested remedies

- **Missing modules:** `dirty_equals` and `inline_snapshot` prevented collection for some FastAPI cases. Revision 2 supplied 14 pinned offline wheels and verified imports inside the sandbox.
- **Wrong repository import origin:** some Requests verification imported host-installed code rather than the patched checkout. Source-path isolation addressed Requests and HTTPX controls, including missing `httpx.Stream` from the wrong imported version.
- **Fixture/plugin compatibility:** Requests tests needed genuine `pytest-httpbin` and compatible dependency versions. The first environment-repair preflight hit a Python 3.12 `imp` import failure through `flasgger`; the subsequent completed results use the revised bundle. This was an environment/preflight issue, not an agent fix.
- **Rich lexer/rendering stack:** isolating host packages and selecting a demonstrated Pygments version made `rich_4070` and `rich_3296` reference controls pass. `rich_3064` retained a Markdown rendering discrepancy.
- **Async support:** `fastapi_15763` passed an explicit asyncio-auto trial, but that changes test configuration. It remains separately labeled rather than counted as an unchanged-standard-verifier success.
- **Runtime mismatch:** an early notebook used Python 3.13 while official compiled wheels targeted CPython 3.12. Forking the working pinned 3.12 environment addressed this setup error. Renaming or skipping incompatible wheels is not a general replacement for a compatible interpreter.

Later primary local evaluation retained standard grading flags and used dependency/import remedies only in Phase 2. The five fresh health controls were `fastapi_14303`, `rich_4070`, `rich_3296`, `requests_7502` and `httpx_3672`. Their success supports these local comparisons but does not prove hidden Kaggle scorer parity [E7, E10, E15–E18].

### 7.2 Benchmark integrity

Public reference fixes and grading patches were controls inside verification, not agent training or generation input. Primary remedies did not rewrite repository source, assertions or required grading outcomes. Diagnostic trials that changed async configuration were reported separately. Saved baseline patches were used as outputs to regrade, not fed to the candidate agent. Evaluator helpers and repair wheels were not included in the submitted agent ZIPs.

## 8. Omkar's Kaggle submission history

| Owner / configuration | Public score | Evidence and status |
| --- | ---: | --- |
| Omkar O1 starter | 0.05 | User-provided submission screenshot; valid completed submission |
| Omkar O3 final | 0.13 | User-provided screenshot reported in the November 24 review |
| Omkar O4 thoughts=false | 0.06 | User-provided screenshot reported in the November 25 review |
| O2, O5 | No reported separate submission | Local experimental results only |
| O6-prepared | None | Not yet evaluated in available artifacts |

No verified course-cutoff leaderboard rank is available for Omkar.

Omkar's 0.05 to 0.13 is an increase of **0.08 score units** (2.6 times the baseline score). These comparisons combine model, adapter, prompting and budget differences across configurations; they do not isolate a single intervention or establish statistical significance. We do not convert them into exact numbers of hidden tasks solved.

## 9. Failure analysis

| Failure class | Evidence from Omkar's work | Finding |
| --- | --- | --- |
| Exploration without a completed implementation | Run-3 traces include repeated search/read operations before timeout | Better retrieval alone does not guarantee a patch |
| Incorrect tool arguments | Failure audit records missing required `filepath` arguments | Failed tool calls consume the task budget |
| Context exhaustion | O3-final recorded three context errors; O4 recorded one | Lower context pressure did not ensure a better Kaggle score |
| Missing required imports | O5 still left `inspect` undefined on `rich_4070` | The import-preservation prompt did not reliably solve the targeted issue |
| Functional regressions | O5 lost `fastapi_12942`, `rich_3777` and `httpx_3672` against the common-verifier baseline | O5 produced no new wins and three losses; do not submit it |
| Timeouts | O2, O3, O4 and O5 all contain timeout records | A timeout and a passing patch can overlap; inspect both fields |
| Evaluation environment defects | CPU-only saved-patch replays and reference controls changed outcomes after dependency/source-origin repair | Separate grading repairs from agent improvements |
| Empty-patch pass | O4 follow-up `fastapi_14851` passed without a patch | Count this separately from newly solved tasks |

Disabling thought history improved the selected local screen from 10/24 to 11/24, but the Kaggle score fell from 0.13 to 0.06. The eight-task follow-up also favored the candidate locally, including one empty-patch pass. These results demonstrate that a small public cohort is insufficient evidence of general improvement.

The existing-tests-first prompt is a prepared hypothesis motivated by failure analysis. No result is available to establish that it improves behavior.

## 10. Proposal alignment, training status and limitations

### 10.1 Planned versus evidenced work

| Proposal component | Evidence available by this cutoff |
| --- | --- |
| Prompt baseline and tuned execution budgets | Completed experiments with local and reported Kaggle outcomes |
| Graph-assisted retrieval | Supplied graph/search tools and O3's retrieval-priority prompt study; no trained graph model |
| LoRA fine-tuning on approved training data | No completed training/evaluation artifacts in this workspace; starter adapters are not evidence of team training |
| GRPO / test-based RL | Proposed, with no completed rollout/training/evaluation evidence here |
| E4B/small-model study | Proposed, not evidenced as a completed run here |
| Approximately 80/25/24 split | Replaced in recorded execution by 24 screening + 12 validation + 8 follow-up unique tasks |
| Full 129-task finalist evaluation | Not completed in available results |

The final report should describe the implemented contribution as agent configuration, retrieval/workflow experiments, reproducible evaluation and failure analysis. Fine-tuning and RL can remain future work or be incorporated only after teammates supply their actual results. They should not be reported as accomplished merely because they appear in the proposal [E1].

### 10.2 Limitations

- The screen is small, repeatedly used and repository-imbalanced. The full public set itself has only one HTTPX task, already used in development.
- No repeated-seed estimates or confidence intervals for the configuration effects were recorded. Most comparisons have one sampled generation per configuration.
- Earlier experiments bundle changes and use different verifier profiles. Raw local rates across the full table are not all controlled comparisons.
- The local subprocess verifier and hidden competition evaluator can differ. A few passing reference controls do not prove complete equivalence.
- Empty-patch passes and scratch-only patches require additional review beyond aggregate resolution counts.
- Historical timing excludes some notebook overhead. We do not have a complete accounting of quota, energy, peak GPU memory or total dollar cost.
- S3/S6 supplementary leaderboard scores and S9 are slide-reported. Several earlier notebook result directories are reconstructed rather than original downloads.
- Other team members' final experiments, final course-cutoff rank and complete contribution evidence have not been supplied here.

## 11. Reproducibility and artifact provenance

### 11.1 Recorded submitted/candidate archive identities

The following hashes are calculated from the workspace archives. A hash identifies the reviewed payload, not proof that Kaggle evaluated that exact file unless matched to submission evidence.

| Configuration | SHA-256 of `results/submission.zip` | Role |
| --- | --- | --- |
| O3 | `21782705e85642439d7516eae117c66c28c3b84cf4a8db70a1ed543f45644920` | Reviewed submitted-agent archive; reported score 0.13 |
| O4 | `6908f7171420f0c91a3bc46f9443ba0e50730bf151fc486da0dfd764aa14796e` | Reviewed submitted-agent archive; reported score 0.06 |
| O5 | `eedeb42e175a028cafe9bf2e6054b08bafb78bb9f724c0a94065e0e03de9cdc0` | Reviewed evaluated candidate; not recommended for submission |

### 11.2 Reproduction procedure

1. Select an exact agent archive and the corresponding notebook/input bundle. Do not mix O3's helper dataset with its agent when reproducing S8-based candidates; the helper dataset supplies verification dependencies only.
2. Use the recorded pinned Python 3.12 environment and 31B Other/version-2 model for the later GPU notebooks. Keep inference settings and runtime metadata with the run.
3. Validate task IDs/order, configuration hashes, model selection and archive structure before inference.
4. Run dependency preflight and reference health controls before attributing local failures to an agent.
5. Reuse saved baseline patches or cached results only when task data, runtime and verifier/helper provenance match. Regrade rather than silently reuse if the evaluator profile changes.
6. Generate candidate patches on the stated cohort and save checkpoints, per-task metrics, patches and verification outputs. A completed screen has exactly 24 tasks, not 129.
7. Preserve original results and label replays separately. Retain configuration identities when resuming; do not change the prompt midway through a run.
8. Package only the permitted agent files. Later six-file archives contain `agent.yaml`, `eval_config.yaml`, `configs/sampling.yaml`, `prompts/system.md`, `prompts/analyzer.md` and `sub_agents/code_analyzer.yaml`. Single-agent S6/S7 use four files.
9. Save actual submission evidence separately from local metrics. Never infer leaderboard results from notebook completion or the existence of `submission.zip`.

### 11.3 Evidence registry

Paths are relative to the project root so this document can accompany the repository. Archived member names are supplied for locating primary evidence; they are not separate extracted files.

| ID | Source | Supports |
| --- | --- | --- |
| E1 | `Group-2_Project_Proposal.pdf` | Proposed objectives, planned split, training stages and assigned team roles |
| E2 | `DATA_266_Group_Project_Fall_2026.pdf` | Course report requirements, contribution table and course-cutoff evidence requirements |
| E3 | `Reference/competition/tasks.jsonl`; `Reference/competition/HARNESS_README.md` | Public task inventory and supplied harness description |
| E4 | `Reference/experiments/Omkar/Run-1/baseline_evidence/summary.json`; `task_metrics.json`; original notebook and submitted ZIP | O1 smoke metrics and recorded screenshot-based score |
| E5 | `Reference/experiments/Omkar/Run-2-thinking-1024/results/omkar_run2_complete.zip`; `Run-3-symbol-retrieval/results/omkar_run3_complete.zip` | Original O2/O3 metrics, configurations and traces |
| E6 | `Reference/experiments/Omkar/Validation-Exp2-vs-Run3/results/validation_A_exp2_results.zip`; `validation_B_run3_results.zip` | Twelve-task generated-patch comparison |
| E7 | `Reference/experiments/Omkar/Final-31B-Run3/results/final_run3_results.zip`; standalone `submission.zip`; `CONCLUSION.md` | O3-final 24-task evaluation and subsequent recorded Kaggle result |
| E8 | `Reference/experiments/Omkar/Run3-Exclude-Thought-History/results/run3_no_thought_history_results.zip`; `CONCLUSION.md` | O4 local metrics and subsequent Kaggle regression |
| E9 | `Reference/experiments/Omkar/Paired-Holdout8-Thought-History/results/paired_holdout8_thought_history_results.zip`; `CONCLUSION.md` | Eight-task pairs and empty-patch caveat |
| E10 | `Reference/experiments/Omkar/Exp8-Minimal-Edit-Imports/results/exp8_minimal_edit_imports_results.zip`; `CONCLUSION.md` | Common-verifier baseline replay, O5 metrics and no-submit decision |
| E11 | `Reference/experiments/Omkar/Exp8-Existing-Tests-First/README.md`; `validation.json`; empty `results/` directory | Prepared policy experiment and lack of completed result |
| E15 | `Reference/experiments/Omkar/Corrected-Patch-Replay/results/corrected_paired_replay_results.zip`; `CONCLUSION.md` | 108 saved-patch/reference verification records |
| E16 | `Reference/experiments/Omkar/Verification-Diagnostic/results/verification_diagnostic_results.zip`; `verification-diagnostic-v2/results/verification_diagnostic_v2_results.zip` | Missing-dependency controls and revision-2 wheel remedy |
| E17 | `Reference/experiments/Omkar/Reference-Control-Diagnostic/results/reference_control_diagnostic_results.zip`; `CONCLUSION.md` | Source-origin and plugin diagnosis |
| E18 | `Reference/experiments/Omkar/Environment-Repair-Diagnostic/results/environment_repair_diagnostic_results.zip`; `CONCLUSION.md` | Version isolation, fixture support and separate asyncio-auto trial |
| E19 | `Reference/experiments/Omkar/FAILURE_ANALYSIS.md`; `failure_audit.json` | Early failure taxonomy, context/tool errors and timeout overlap |
| E20 | User-provided Kaggle screenshots and explicit score confirmations in the project conversation | External score reports; retain original images/submission URLs with the final submission package |

Some historical tracker rows still say a subsequently completed run is pending, and older conclusion paragraphs predate later leaderboard observations. The result archives and later dated updates take precedence over those stale planning statements.

## 12. Omkar's contribution and completion items

Omkar's evidenced work includes the starter submission, thinking-budget study, symbol-retrieval Run-3, thought-history ablation, import-preservation prompt candidate, paired validation studies, CPU-only evaluator diagnostics, and experiment reporting. The existing-tests-first candidate is prepared but not evaluated in the available records.

Before incorporating this document into the final report:

- Add Omkar's final course-cutoff score/rank and original submission evidence.
- Keep pending experiments marked pending unless completed results are supplied.
- Combine teammates' separate contribution documents at the team-report stage.
- Add training claims only if supported by actual training artifacts; none are claimed here.

## 13. Report-ready conclusion

Our strongest documented results came from improving the agent's configuration and execution workflow while validating the measurement pipeline. The reviewed 31B Run-3 submission achieved Kaggle 0.13 compared with Omkar's starter 0.05. CPU-only controls showed that missing dependencies, wrong repository imports and incompatible test stacks could substantially depress local pass rates for unchanged patches. This made reproducible verification a necessary part of the project, rather than a minor setup detail.

The experiments also produced useful negative results. Lowering the thinking budget did not improve the initial screen. Excluding thought history improved selected local metrics but reduced the Kaggle score to 0.06. An import-preservation prompt regressed against a common-verifier baseline and was not submitted. These findings support reporting exact configuration changes, matched task comparisons and failed approaches, while avoiding claims that a small public-screen gain predicts hidden performance. The next prepared tests-first policy remains an untested hypothesis. The reviewed work demonstrates an auditable agent-evaluation pipeline and concrete failure analysis, with fine-tuning, RL and broader independent evaluation remaining unproven in the available evidence.

## Appendix A. Per-task screening outcomes

The following matrices reproduce raw local resolved flags from the cited metric artifacts. A pass is not necessarily a newly generated production correction; see the empty-patch caveat for the separate eight-task cohort. A fail does not by itself distinguish implementation defects from evaluation problems. Different verifier versions are deliberately kept in separate columns.

### A.1 Omkar outcomes and common S8 replay baseline

| Task ID | O2 | O3 initial | O3 repaired/fresh | O4 false | O5 imports | S8 replay baseline |
| --- | --- | --- | --- | --- | --- | --- |
| `fastapi_15661` | Fail | Fail | Fail | Fail | Fail | Fail |
| `fastapi_15588` | Fail | Fail | Fail | Fail | Fail | Fail |
| `fastapi_13920` | Fail | Fail | Fail | Fail | Fail | Fail |
| `fastapi_14786` | Pass | Pass | Pass | Pass | Pass | Pass |
| `fastapi_14463` | Pass | Pass | Pass | Pass | Pass | Pass |
| `fastapi_12942` | Fail | Fail | Fail | Fail | Fail | Pass |
| `fastapi_14458` | Pass | Pass | Pass | Pass | Pass | Pass |
| `fastapi_14303` | Fail | Fail | Pass | Pass | Pass | Pass |
| `fastapi_14986` | Fail | Fail | Fail | Fail | Fail | Fail |
| `fastapi_14962` | Fail | Fail | Fail | Fail | Fail | Fail |
| `fastapi_14978` | Fail | Fail | Fail | Fail | Fail | Fail |
| `fastapi_14492` | Pass | Pass | Pass | Pass | Pass | Pass |
| `rich_4070` | Fail | Fail | Fail | Fail | Fail | Fail |
| `rich_4006` | Fail | Fail | Fail | Fail | Fail | Fail |
| `rich_3718` | Pass | Pass | Fail | Pass | Pass | Pass |
| `rich_3882` | Pass | Pass | Pass | Pass | Pass | Pass |
| `rich_3777` | Fail | Pass | Fail | Fail | Fail | Pass |
| `rich_3296` | Fail | Fail | Fail | Fail | Pass | Pass |
| `rich_3518` | Pass | Pass | Pass | Pass | Pass | Pass |
| `rich_3061` | Fail | Fail | Fail | Fail | Fail | Fail |
| `requests_7502` | Fail | Fail | Pass | Pass | Pass | Pass |
| `requests_7315` | Fail | Fail | Pass | Pass | Pass | Pass |
| `requests_7309` | Fail | Fail | Pass | Pass | Pass | Pass |
| `httpx_3672` | Fail | Fail | Fail | Fail | Fail | Pass |

## Appendix B. Disjoint follow-up task IDs and outcomes

### B.1 Twelve-task original validation

| Task ID | S2 A | O3 B |
| --- | --- | --- |
| `fastapi_13713` | Fail | Fail |
| `fastapi_14609` | Fail | Fail |
| `fastapi_15030` | Fail | Fail |
| `fastapi_9425` | Pass | Pass |
| `fastapi_14077` | Pass | Pass |
| `fastapi_14482` | Fail | Fail |
| `fastapi_15763` | Fail | Fail |
| `rich_3052` | Fail | Fail |
| `rich_3944` | Fail | Fail |
| `rich_3064` | Fail | Fail |
| `rich_3905` | Pass | Pass |
| `requests_6592` | Fail | Fail |

### B.2 Eight-task paired follow-up

| Task ID | True A | False B, raw | Interpretation |
| --- | --- | --- | --- |
| `fastapi_14851` | Fail | Pass | Empty B patch; exclude as implemented-fix gain |
| `rich_4076` | Fail | Fail | No outcome disagreement |
| `fastapi_14487` | Fail | Fail | No outcome disagreement |
| `requests_7433` | Pass | Pass | No outcome disagreement |
| `rich_3953` | Fail | Fail | No outcome disagreement |
| `fastapi_13537` | Pass | Pass | No outcome disagreement |
| `rich_3043` | Fail | Pass | Nonempty B gain |
| `fastapi_5624` | Fail | Pass | Nonempty B gain |

## Appendix C. Suggested placement in the final course report

| Course-report component | Material in this document |
| --- | --- |
| Abstract / introduction | Sections 1 and 3 |
| Data and environment processing | Sections 3, 4 and 8 |
| Methods and agent design | Sections 3, 5.1 and 6.1 |
| Experiments and metrics | Sections 5–9 and Appendices A–B |
| Failed approaches and error analysis | Sections 5.3, 7, 8 and 10 |
| Results, limitations and future work | Sections 9–11 and 14 |
| Reproducibility | Section 12 |
| Team contributions and missing final evidence | Section 13 |

This document is an evidence-based input to the final team report. Missing team results and course-cutoff evidence should be completed from actual artifacts before the report is submitted.
