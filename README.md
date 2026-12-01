# Building and Improving a Gemma 4 Software-Engineering Agent

**DATA 266 · Fall 2026 · Group 2**

We built a coding agent that reads a software issue, works in a sandboxed repository, and submits a patch for independent validation. We compared execution budgets, prompts, graph retrieval, agent structure, and LoRA training. Our best public Kaggle score was **0.15**, up from **0.01** for the original starter and **0.05** for the 31B starter. [Competition overview][competition] · [Team report and Kaggle screenshots][report]

## Kaggle results by group (G.4, G.6)

Kaggle limits teams to five members, so the eight-person course group entered as two Kaggle teams. Both used the same competition metric, the fraction of hidden issues resolved on the public scoring split. [Competition rules][rules] · [Public leaderboard][leaderboard]

| Kaggle team | Starter score | Best public score | Improvement | Public rank on Dec 1 |
| --- | ---: | ---: | ---: | ---: |
| `GROUP_PROGRAMMING_02_a` | 0.01 | **0.15** (S8 and S9) | **+14 percentage points** | 4,503 |
| `GROUP_PROGRAMMING_02_b` | 0.05 | **0.13** (multiple submissions) | **+8 percentage points** | 5,072 |

The ranks and group scores are from Kaggle’s public leaderboard export dated **December 1, 2026, 23:26 UTC**. The competition deadline is December 2, 2026. The instructor’s course-cutoff standing and private leaderboard results are unconfirmed. [Public leaderboard][leaderboard] · [Competition timeline][competition] · [Team report, Appendix D][report]

### Submission history

| Kaggle team | Submission or experiment | Public score | Evidence |
| --- | --- | ---: | --- |
| 2a | Nov 19 · S1, 12B starter | 0.01 | [Team report, Section 5 and Appendix D][report] |
| 2a | Nov 20–21 · S2 and S3, 31B and longer execution budget, then smaller output cap | 0.13 each | [Sushma’s log][sushma] · [Team report][report] |
| 2a | Nov 22 · S6, compact single agent | 0.10 | [Sushma’s log][sushma] · [Team report][report] |
| 2a | Nov 23 · K6, six tools and edit fallback | 0.13 | [Kruthi’s log][kruthi] |
| 2a | Nov 23 · S8, five-minute execution policy | **0.15** | [Team report, Section 5 and Appendix D][report] · [S8 package][s8-zip] |
| 2a | Nov 27 · K9, six-tool workflow candidate | 0.10 | [Kruthi’s log][kruthi] |
| 2a | Nov 27 · S9, guarded shell editing | **0.15** | [Team report, Section 5 and Appendix D][report] · [Sushma’s log][sushma] |
| 2a | Nov 29–Dec 1 · D1 and D2, graph finder and callable graph locator | 0.10 each | [Team report, Sections 4 and 5][report] |
| 2a | Nov 30 · R14a, lean agent with smaller token caps | 0.10 | [Team report, Section 8][report] · [Ruchika’s log][ruchika] |
| 2b | Nov 20 · 31B starter, ref `58623233` | 0.05 | [Kaggle submissions][submissions] · [Verifier report][aakash] |
| 2b | Nov 21 · N2 prompt and budget, ref `58690208` | 0.08 | [Kaggle submissions][submissions] · [Kanika’s report][kanika-report] |
| 2b | Nov 23 · O3 symbol retrieval, ref `58768846` | 0.13 | [Kaggle submissions][submissions] · [Omkar’s log][omkar] |
| 2b | Nov 24 · O4 without thought history, ref `58848300` | 0.06 | [Kaggle submissions][submissions] · [Omkar’s log][omkar] |
| 2b | N4 · patch cleanup and checkout-local testing | 0.13 | [Kanika’s report][kanika-report] · [Team report, Appendix D][report] |
| 2b | Nov 27 · GRPO v6, ref `58987249` | 0.13 | [Kaggle submissions][submissions] · [Verifier report][aakash] |
| 2b | Nov 28 · Pratiksha Exp 1 LoRA, ref `59044891` | 0.10 | [Kaggle submissions][submissions] · [Pratiksha’s report][pratiksha-report] |
| 2b | Nov 29 · GRPO v8, ref `59113637` | 0.13 | [Kaggle submissions][submissions] · [Verifier report][aakash] |
| 2b | Nov 30 · rank-16 QLoRA on 59 trajectories, ref `59171096` | 0.12 | [Kaggle submissions][submissions] |
| 2b | Dec 1 · attention-only fine-tuning, ref `59223598` | Pending at receipt check | [Kaggle submissions][submissions] · [Pratiksha’s report][pratiksha-report] |

Dates alongside submission references are UTC. Group 2a dates are from team records and are approximate. The 0.12 receipt describes a rank-16 adapter. Pratiksha’s report describes the attention-only V3 as rank 8. Group 2a’s R10 public score remains unconfirmed. [Kaggle submissions][submissions] · [Pratiksha’s report][pratiksha-report] · [Team report][report]

## Competition and baseline (G.1–G.2)

Each task provides an issue and a repository snapshot. The agent searches and edits the checkout, optionally runs a focused check, and returns a unified diff. Kaggle applies the patch and runs hidden repository tests. The ADK harness loads `submission.zip` with `agent.yaml` at the archive root, plus prompts, sampling and evaluation settings, and any optional LoRA files. The published setup specifies Gemma 4 31B for agents and sub-agents, an aggregate 12-hour allowance for sandbox setup and patch generation, and a separate validation stage. The competition rules describe accessibility requirements for external data and tools. [Official starter][starter] · [Competition overview][competition] · [Competition rules][rules]

The public development catalog contains **129 tasks** across FastAPI (67), Rich (48), Requests (13), and HTTPX (1). The team’s primary frozen screen uses 24 tasks (12, 8, 3, and 1 respectively). Several branches used separately identified practice, screening, or holdout sets. We retained task IDs and order, recorded configuration fingerprints, and kept verification inputs outside generation. Both starter configurations used one minute and 10 tool calls and timed out without patches in their two-task smoke runs. That diagnosis led to longer execution budgets and trace analysis of when the agent first edited source. [Team report][report] · [S8 task manifest][s8-tasks] · [Verifier evidence][aakash-evidence]

## Experiments and findings (G.3, G.5)

| Strategy | Controlled or diagnostic result | What we learned |
| --- | --- | --- |
| Execution policy | S8 solved **14/24** versus **12/24** for a fresh S3 control under the same repaired grader. The public score rose from **0.13 to 0.15** across the two packages. | The comparison measures the combined effect of a five-minute session, short shell commands, and explicit edit and test targets. [Sushma’s log][sushma] |
| Graph retrieval | D1 solved **9/24** versus **11/24** for its S8 control, and D2 solved **11/24** versus **13/24** for its control. The required finder took a median 153 seconds in a 300-second session. | More accurate localization still left too little time to edit and test. [Disha’s report][disha] |
| Agent structure and reasoning | Ruchika’s lean agent solved **13/24** versus **10/24** for a three-stage pipeline. Omkar’s no-thought-history variant improved from **10/24 to 11/24** locally while its Kaggle score fell from **0.13 to 0.06**. | Extra stages can delay the first edit. Small local gains need confirmation on independent tasks. [Ruchika’s log][ruchika] · [Omkar’s log][omkar] |
| Verifier repair | Replaying identical saved diffs with pinned dependencies and checkout-local imports recovered **3/24 → 5/24** in Aakash’s separate cohort and **8/24 → 12/24** for Sushma’s saved S6 patches. | Test setup changed the measured solve rate without changing any patch. [Verifier evidence][aakash-evidence] · [Team report][report] |
| Fine-tuning and RL | On Aakash’s separate screen, ReST-EM resolved **6/24** and matched GRPO v7 resolved **5/24** against a **7/24** no-LoRA control. GRPO v6 and v8 each scored **0.13** as complete Kaggle packages. | Reward scoring and tool-call formatting affected training. The public GRPO comparison changed serving settings and prompts relative to the starter, so the adapter effect remains unknown. [Verifier report][aakash] · [Pratiksha’s report][pratiksha-report] |

**Selected agent.** S8 uses a Gemma 4 31B root coding agent with an optional read-only analyzer and runs without LoRA. It allows five minutes per issue, 100 tool calls, 150 turns, 30 seconds per shell command, 4,096 thinking tokens, and 12,288 output tokens. Its prompt targets a source edit by about 60 seconds, a focused test by 180 seconds, and patch submission by 280 seconds. S9 ties S8 on Kaggle and uses guarded shell-based edits. [S8 configuration][s8-config] · [Sushma’s log][sushma]

The team reused a small development screen, and a full 129-task finalist run remains open. GPU quotas limited repetitions, and slow retrieval and context exhaustion sometimes left too little time to edit. Follow-up experiments would isolate S8’s time, command, and prompt changes, test faster deterministic retrieval, and compare the selector and conditional retry against a single attempt under the same total budget. [Team report][report] · [Verifier report][aakash]

## Reproduce S8

1. Open the [S8 notebook][s8-notebook] in Kaggle and configure four NVIDIA L4 GPUs. Attach the competition data, the official runtime wheelhouse, and the Gemma model mount expected by the notebook.
2. From the [S8 experiment folder][s8-dir], mount `sample_submission/`, `control_exp3/`, `screening/`, `experiment_tools.py`, `verification_environment.py`, and `verification_wheels/` as the notebook’s `experiment_8_ds` input. Keep the supplied `screening_v1` task order for the paired run.
3. Run the notebook. Compare the saved candidate and S3 control under the same verifier, and inspect per-task scores, timeouts, and empty patches. The last cell writes `submission.zip` and `experiment_08_results.tar.gz`. Submit the agent archive through Kaggle to obtain an official score.

Start with the [pinned repository snapshot][snapshot], [archived S8 submission][s8-zip], and [recorded run configuration][s8-config]. The archived S8 ZIP’s SHA-256 is `1257c9221a9c99853ec6a698db6031e30600204f7fc6baf5159fc0509be30c18`.

## Team contributions and experiment folders

| Member | Kaggle team | Ownership and work completed | Best recorded public score for their variants |
| --- | --- | --- | ---: |
| Sai Sushma Maddali | 2a | Starter and S1–S9 execution-policy experiments, frozen screen, grader repair, and main submission packages. [Experiment log][sushma] | **0.15** |
| Kruthi Shamanna | 2a | Decoding, command and tool caps, six-tool alternatives, edit fallback, and verification diagnostics. [Experiment log][kruthi] | **0.13** |
| Disha Rawat | 2a | Graph finder and callable locator, localization accuracy, first-edit timing, and trace comparisons. [Experiment report][disha] · [Team scores][report] | **0.10** |
| Ruchika Chaurasia | 2a | Graph-first, lean-agent and staged designs, token caps, and trace analysis. [Experiment log][ruchika] · [Team scores][report] | **0.10** |
| Omkar Haribhau Rajale | 2b | Reasoning-budget and symbol-retrieval studies, thought-history ablation, paired validation, and verifier diagnostics. [Experiment log][omkar] | **0.13** |
| Kanika Mamgain | 2b | Prompt and budget experiments, scratch-file cleanup, checkout-local verification, and 10-task practice runs. [Notebooks and logs][kanika] · [Experiment report][kanika-report] | **0.13** |
| Pratiksha Kaushik | 2b | Trajectory curation, supervised QLoRA, tool-call format diagnosis, and attention-only training. [Notebooks and packages][pratiksha] · [Experiment report][pratiksha-report] | **0.10** confirmed for named Exp 1 · attention-only pending |
| Aakash Madabhushi | 2b | Patch replay and verification, held-out evaluation, selector and retry design, ReST-EM, GRPO training and submissions. [Experiment report][aakash] · [Run evidence][aakash-evidence] | **0.13** |

[competition]: https://www.kaggle.com/competitions/gemma-4-developer-agent
[rules]: https://www.kaggle.com/competitions/gemma-4-developer-agent/rules
[leaderboard]: https://www.kaggle.com/competitions/gemma-4-developer-agent/leaderboard
[submissions]: https://www.kaggle.com/competitions/gemma-4-developer-agent/submissions
[starter]: https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent
[report]: https://docs.google.com/document/d/1Acjp-e_QsBLwoSO9s8-cOiWgJkr2Hrpm/edit
[kanika-report]: https://docs.google.com/document/d/13fNn6Fbbage-8R831caYTlPv-5YR3lO3/edit
[pratiksha-report]: https://docs.google.com/document/d/1Bm4izfurHapUsz-uEnXV_T-RSGaUR8KJ/edit
[snapshot]: https://github.com/aakashvardhan/data-266-gemma-coding-agent/tree/c0705e30e5a2d39c47d1d4498dfa9bd52d6bac53
[sushma]: https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/c0705e3/sushma-maddali/README.md
[kruthi]: https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/c0705e3/kruthi-shamanna/README.md
[disha]: https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/c0705e3/disha-rawat/Disha_Graph_Retrieval_README.md
[ruchika]: https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/c0705e3/ruchika-chaurasia/README.md
[omkar]: https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/c0705e3/omkar-rajale/README.md
[kanika]: https://github.com/aakashvardhan/data-266-gemma-coding-agent/tree/c0705e3/kanika-mamgain
[pratiksha]: https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/c0705e3/Pratiksha-Kaushik/README.md
[aakash]: https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/c0705e3/aakash-madabhushi/EXPERIMENT_REPORT_AAKASH.md
[aakash-evidence]: https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/c0705e3/aakash-madabhushi/verifier/REPORT_EVIDENCE.md
[s8-dir]: https://github.com/aakashvardhan/data-266-gemma-coding-agent/tree/c0705e3/sushma-maddali/kaggle_experiment/exp8%20-%20five%20minute%20execution%20policy
[s8-notebook]: https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/c0705e3/sushma-maddali/kaggle_experiment/exp8%20-%20five%20minute%20execution%20policy/experiment_08.ipynb
[s8-zip]: https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/c0705e3/sushma-maddali/kaggle_experiment/exp8%20-%20five%20minute%20execution%20policy/submission.zip
[s8-config]: https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/c0705e3/sushma-maddali/kaggle_experiment/exp8%20-%20five%20minute%20execution%20policy/runs/20261123T202843_924658Z/run_config.json
[s8-tasks]: https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/c0705e3/sushma-maddali/kaggle_experiment/exp8%20-%20five%20minute%20execution%20policy/screening/screening_v1.json
