# Gemma 4 Developer Agent Experiment Report

**Coverage** — DATA 266, Fall 2026. Patch verification, conditional repair, and verifier-guided training for Gemma 4 31B.\
**Evidence cutoff** — November 30, 2026.\
**Contribution** — Aakash Madabhushi’s verifier and training experiments, with the archived team starter as the reference baseline.

## Contents

1. [Main findings](#1-main-findings)
2. [Data sources and preparation](#2-data-sources-and-preparation)
3. [Proposed solution, representations and model choice](#3-proposed-solution-representations-and-model-choice)
4. [Experimental design and measurement](#4-experimental-design-and-measurement)
5. [Results overview](#5-results-overview)
6. [Detailed experiment progression](#6-detailed-experiment-progression)
7. [Cross-experiment observations and remaining gaps](#7-cross-experiment-observations-and-remaining-gaps)
8. [Result visualizations and interpretation](#8-result-visualizations-and-interpretation)
9. [Limitations and next steps](#9-limitations-and-next-steps)
10. [Evidence and reproducibility index](#10-evidence-and-reproducibility-index)

## 1. Main findings

- **The verification environment changed the measured score.** Replaying the same 18 saved diffs with pinned dependencies and checkout-local imports raised the 24-task result from **3/24 to 5/24**. The repaired verifier recovered two solves without generating any new patches. [CPU replay](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#benchmark-and-cpu-replay)
- **The sequential no-LoRA control remained the strongest measured configuration on the frozen screen.** It solved **7/24** including recovered diffs and **4/24** from explicit submissions. The tool-call reserve, ReST-EM Round 1 and matched GRPO v7 all finished below 7/24. The retained control repeated at **4/8** in both arms of the disjoint holdout. [Screening record](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout), [ReST-EM screen](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#rest-em-training-and-screening), [GRPO v7 replay](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-v7-screened/submission-manifest.json)
- **GRPO became trainable once patches reached the scorer and rewards varied within issues.** The v3 pilot produced zero updates. Later runs exported adapters. GRPO v7 still lost two solves against the frozen control, and GRPO v8 increased the number of eligible training groups without a matched local evaluation. [Pilot records](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#grpo-reward-and-serving), [GRPO v7 replay](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-v7-screened/submission-manifest.json), [GRPO v8 manifest](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-v8-progress/submission-manifest.json)
- **The GRPO v6 and v8 packages each scored 0.13 on Kaggle**, versus **0.05** for the archived team starter. This is an 8-percentage-point package-level gain. The packages also changed the prompt and serving budget relative to the starter, so the leaderboard comparison cannot isolate the adapter’s effect. [Kaggle submissions](https://www.kaggle.com/competitions/gemma-4-developer-agent/submissions)

## 2. Data sources and preparation

### 2.1 Sources used

| Source | What it supplied | Use in the experiments |
| --- | --- | --- |
| Archived 31B starter | Submission archive, executed notebook and two FastAPI smoke records | Pin the starting configuration and diagnose patch availability |
| Kaggle public development task catalog | Issue text, repository, base revision, snapshot and optional navigation artifacts | Freeze generation inputs and create disjoint cohorts |
| Saved rollouts | Unified diffs, tool traces, patch-capture method and runtime | Replay exact candidates, trace timeouts and curate training data |
| Official verification assets | Independent tests, harness verdicts and JUnit results | Score frozen evaluation patches and derive rewards on training issues only |
| Kaggle submission history | Submission references, timestamps, completion state and public scores | Confirm competition outcomes for the exact packages |

The competition measures the share of issues resolved. Its 12-hour aggregate generation allowance includes sandbox setup and excludes patch validation. The one-, three- and four-minute settings in this report are per-issue budgets used by the experimental configurations. [Kaggle overview](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview), [Work plan](https://app.notion.com/p/423a8b0b408d8114b68fef52f0b7fedc)

### 2.2 Public task distribution and screening selection

| Repository | Pilot issues | Frozen screening | Frozen holdout |
| --- | ---: | ---: | ---: |
| FastAPI | 3 | 12 | 4 |
| Rich | 0 | 9 | 3 |
| Requests | 0 | 2 | 1 |
| HTTPX | 0 | 1 | 0 |
| **Total** | **3** | **24** | **8** |

I fixed the screening and holdout manifests by issue ID and checkout SHA before collecting results. The two archived FastAPI smoke issues, `fastapi_15661` and `fastapi_15588`, were used for diagnosis. The third pilot issue, `fastapi_15589`, stayed reserved. The catalog’s single HTTPX issue was already on the screening list when the holdout was frozen. [Run 1 task table](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#starter-and-pilot), [Screening split](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#benchmark-and-cpu-replay), [Holdout split](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout)

The GRPO pilot used `fastapi_14371`, `rich_3535`, `rich_3470` and `rich_4079`, all outside screening and holdout. The ReST-EM branch generated trajectories on a separate training cohort and admitted 18 deduplicated successes across 10 issues for its first supervised update. [GRPO training split](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#grpo-reward-and-serving), [ReST-EM admission](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#rest-em-training-and-screening)

### 2.3 Cleansing and validation actually performed

I pinned the snapshot and candidate hashes, checked patch application with Git, and ran verification from a fresh checkout for each replay. Pinned offline wheels and import-origin checks made sure pytest loaded the package under test from that checkout. Paired empty-patch runs exposed setup errors shared by the base and candidate. A snapshot-extraction correction also fixed a 256 MiB file-size ceiling for trusted extraction while keeping the agent’s original command limit. [CPU replay](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#benchmark-and-cpu-replay), [Snapshot smoke](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout)

Training preflight checked that an admitted issue had a valid clean-base failure and reference pass, with consistent test identities and JUnit accounting. The reward scorer checked those fingerprints during fresh rollouts. Evaluation snapshots, held-out tests and reference patches were outside generation and candidate selection. [Reward preflight](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#grpo-reward-and-serving)

### 2.4 Transformations and reporting

A generation record binds an issue and checkout to its diff hash, trace, effective config, stop reason and elapsed time. Replay adds the application result, test verdict and diagnostics. A submitted patch, a recovered worktree diff and an empty result are distinct outcomes. Each scheduled issue stays in the solve-rate denominator. Unresolved runner errors remain visible and are excluded from valid training reward groups. [Pilot evidence](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#starter-and-pilot), [Screening records](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout), [Reward validation](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#grpo-reward-and-serving)

### 2.5 Data visualization

```
Frozen screening (24)   FastAPI ████████████  Rich █████████  Requests ██  HTTPX █
Frozen holdout    (8)   FastAPI ████          Rich ███        Requests █
```

One block represents one issue. The case mix is concentrated in FastAPI and Rich, which limits repository-level conclusions. [Screening split](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#benchmark-and-cpu-replay), [Holdout split](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout)

## 3. Proposed solution, representations and model choice

### 3.1 Agent-based solution

The archived Gemma agent reads the issue, searches the repository, edits files, runs a targeted check when it can, and submits a diff. My verifier branch adds an explicit decision about which patch to return. Offline, the verifier scores an ordered pool from targeted evidence, and the selector chooses a usable patch. The timed design shares 20 tool calls across at most two attempts, with a first-attempt cap of 12 and a minimum of 45 seconds remaining for retry. Empty patches, failed application, assertion failures, missing tests, runner errors and timeouts can trigger the second attempt. A targeted pass ends the run. [Archived control](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#starter-and-pilot), [Selector and retry rules](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#selector-and-retry-design)

The standalone selector gives a targeted pass the highest tier, then ranks assertion failures by the share of tests passed. An applicable diff with a missing, timed-out or invalid check can still be returned as a fallback. Ties go to the earliest attempt. An empty or unapplicable first attempt still counts as attempt 1 in an offline comparison. Kaggle-native prototypes also explored a solver followed by a verification and repair stage, including a variant in which only the independent auditor can submit. [Selector implementation](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#selector-and-retry-design)

### 3.2 Feature engineering and reward signals

The agent consumes the issue, source and tool responses. The verifier operates on patch applicability and execution signals instead of a learned feature vector. I tracked edit timing, edits to package source, explicit submission, recovery and empty outputs to distinguish search, implementation and delivery failures. The deterministic verification skill can inspect the proposed diff and discover nearby repository tests. Those tests are a local signal, with the independent harness retaining the final verdict. [Trace instrumentation](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#starter-and-pilot), [Verification skill design](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#selector-and-retry-design)

SWE-Gym motivated holding candidate generation fixed when measuring selection. SWT-Bench motivated checking that an issue-specific test fails on the original checkout before using it to rank patches. SWE-RM motivated treating ranking quality and reward quality as separate measurements. DeepSeekMath supplied the group-relative update rule. An all-tied group gives no preference within that issue. [SWE-Gym](https://arxiv.org/abs/2412.21139), [SWT-Bench](https://arxiv.org/abs/2406.12952), [SWE-RM](https://arxiv.org/abs/2512.21919), [DeepSeekMath](https://arxiv.org/abs/2402.03300)

The shaped training reward gives a verified solve `1.0` and empty or unapplicable patches `0.0`. A valid assertion failure receives `0.15` plus a bonus for reducing failures relative to the base. A runner error has no reward. The report counts full solves using the binary verifier verdict even when the optimizer uses the shaped reward. [Reward rules](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#grpo-reward-and-serving)

### 3.3 Model justification and adapters

I kept `gemma-4-31b-it-qat-w4a16-ct` for serving to preserve comparison with the team starter. The no-LoRA control removed the starter’s two sample adapter declarations and weights. For GRPO, the training notebook loaded the pinned 31B QAT checkpoint in NF4 and updated rank-4 LoRA matrices on 120 language attention projections (`q_proj` and `o_proj`). The pilot sampled four fresh patch completions per issue. ReST-EM was the offline alternative, updating a rank-8 adapter with assistant-token supervision on replay-verified trajectories. [Control configuration](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout), [GRPO pilot builder](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#grpo-reward-and-serving), [ReST-EM training evidence](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#rest-em-training-and-screening), [ReST](https://arxiv.org/abs/2308.08998)

## 4. Experimental design and measurement

### 4.1 Controls and branches

| Control | Comparison it supports |
| --- | --- |
| Archived one-minute starter | Diagnose time to first edit and use the starter’s confirmed competition score as the package reference |
| Run 1 at three minutes and 10 calls | Compare the 20-call pilot on the same two issues and unchanged prompt and model |
| Frozen 18 diffs and 24 empty arms | Isolate a scoring-environment change on identical candidate bytes |
| 24-task no-LoRA Control v2 | Compare paired screening results for the tool-call reserve, ReST-EM and GRPO v7 |
| Eight-task paired holdout | Check the retained configuration after screening decisions were locked |

### 4.2 Configuration summary

| Configuration | Issue session | Tool calls | Command timeout | Output / thinking tokens | Adapter |
| --- | ---: | ---: | ---: | --- | --- |
| Archived starter | 60 s | 10 | 60 s | 16,384 / 4,096 | Sample adapters |
| Run 1 / 20-call pilot | 180 s | 10 / 20 | 60 s | 16,384 / 4,096 | Sample adapters |
| Control v2 / matched GRPO v7 screen | 180 s | 20 | 60 s | 16,384 / 4,096 | None / trained rank 4 |
| Submitted GRPO v6 and v8 | 240 s | 20 | 60 s | 8,192 / 2,048 | Trained rank 4 |

Control v2 and the submitted GRPO configurations pin seed `20261125`, temperature `0.2`, top-p `0.95` and 50 turns. The v6 and v8 serving archives use the same early-edit prompt and archive contents apart from the trained weights. [Run 1 settings](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#starter-and-pilot), [Control settings](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout), [Submission package notes](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#grpo-reward-and-serving), [GRPO v8 manifest](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-v8-progress/submission-manifest.json)

### 4.3 Per-task evaluation measures

- **Correctness.** Independent harness solve, assertion failure, patch application failure, runner error, or empty result. The primary rate divides verified solves by all scheduled issues.
- **Agent behavior.** Time and calls to first edit, actual package-source edits, submitted and recovered diffs, task timeouts and stop reasons.
- **Paired effects.** A win is a candidate-only solve on the same issue. A loss is a control-only solve. Screening required at least two net wins with no increase in runner errors. The registered GRPO v7 gate also required at least 13 package-source edits.
- **Costs and training.** Report task and worker time separately, estimate physical GPU-hours as worker time times GPU count, and count eligible issue groups, verified training solves and actual optimizer steps. [Screening protocol](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout), [GRPO screen and gate](https://app.notion.com/p/423a8b0b408d8114b68fef52f0b7fedc)

### 4.4 Comparability and reproducibility

The amended CPU score uses the original benchmark’s diffs. The matched GRPO v7 screen reuses Control v2’s ordered issues, settings and scoring protocol with a pinned adapter. The ReST-EM run shares the cohort and independent replay, with generation on Colab A100. The 4×L4 concurrency run is a platform diagnostic because overlapping calls changed the load seen by each issue. Its GPU savings and solve count describe that run. [Replay input lock](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#benchmark-and-cpu-replay), [ReST-EM screen](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#rest-em-training-and-screening), [GRPO v7 manifest](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-v7-screened/submission-manifest.json), [Concurrency output](https://www.kaggle.com/code/aakashv100/gemma-verifier-screening-l4-parallel/output?scriptVersionId=374565843)

## 5. Results overview

### 5.1 Recorded main runs

| Run | Verified solves | Submitted-only solves | Empty patches | Result |
| --- | ---: | ---: | ---: | --- |
| Archived starter smoke | 0/2 | 0/2 | 2/2 | Both cases timed out |
| Three-minute pilot, 10 / 20 calls | 0/2 each | 0/2 each | 1/2 each | One applicable patch per arm |
| 24-task benchmark, original verifier | 3/24 | 1/24 | 6/24 | One generation per issue |
| Same diffs, corrected CPU replay | 5/24 | — | 6/24 | Two additional solves from corrected scoring |
| No-LoRA Control v2 | **7/24** | **4/24** | 11/24 | Retained sequential control |
| Reserve calls 18–20 for edits | 6/24 | 4/24 | 9/24 | Rejected, net −1 |
| Concurrent L4 platform diagnostic | 6/24 | 1/24 | 6/24 | Net −1 overall, net −3 submitted-only |
| ReST-EM Round 1 | 6/24 | — | 8/24 | Rejected, net −1 |
| GRPO v7, matched screen | 5/24 | 4/24 | 9/24 | Rejected, net −2 |
| Retained control, paired holdout | **4/8 each** | **4/8 each** | 2/8 each | Same configuration in both arms |

Sources for the table are the [pilot and benchmark records](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#benchmark-and-cpu-replay), [screening and holdout records](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout), [concurrent CPU replay](https://www.kaggle.com/code/aakashv100/gemma-verifier-screening-l4-parallel-score/output?scriptVersionId=374576215), [ReST-EM summary](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#rest-em-training-and-screening), and [GRPO v7 manifest](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-v7-screened/submission-manifest.json).

### 5.2 Appropriate controlled comparisons

| Question | Comparison | Observed effect |
| --- | --- | --- |
| Did the verifier repair recover real solves? | Same 18 patches scored in the original and repaired environments | +2 solves, with all three original solves reproduced |
| Did an edit reserve improve the 20-call control? | Control v2 versus 17+3 split | 1 win, 2 losses. Submitted-only solves stayed at 4/24 |
| Did the trained v7 adapter improve the matched agent? | Control v2 versus GRPO v7 | 0 wins, 2 losses. Submitted-only solves stayed at 4/24 |
| Did the retained configuration repeat? | Same no-LoRA config in both frozen holdout arms | 0 wins, 0 losses. Six matched non-empty patch hashes |
| Did changing the v6 package’s weights for v8 raise the public score? | Submitted v6 versus submitted v8 | Both scored 0.13 at Kaggle’s displayed precision |

The archived benchmark with sample adapters used a different run setup from the later no-LoRA control. Its 5/24 corrected score and the control’s 7/24 describe two configurations. The paired v7 screen is the stronger local comparison for an adapter effect. [Original benchmark](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#benchmark-and-cpu-replay), [Control preflight](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout), [GRPO v7 manifest](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-v7-screened/submission-manifest.json)

## 6. Detailed experiment progression

### Experiment 1 — Make patch generation observable

**Implemented** — Increased the one-minute agent session to three minutes, preserved the 60-second command limit and logged tool callbacks, edits and captured diffs. Then changed the call cap from 10 to 20 in a matched two-issue pilot.

**Observed** — Both archived tasks timed out near 65 seconds with empty diffs. With three minutes, `fastapi_15588` edited at 76.52 seconds with 10 calls and 125.84 seconds with 20. Each rollout produced an applicable patch and failed six independent assertions. The 20-call run printed a passing inline check before timeout. `fastapi_15661` still produced an empty patch.

**Drawback** — The two settings have one observation per issue. On the observed 10-call `fastapi_15588` trace, model requests consumed 161.53 seconds, which limits what a larger call cap can do.

**Response** — Carry traces and both patch-capture paths into the frozen 24-task benchmark. [Run 1](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#starter-and-pilot)

### Experiment 2 — Repair the independent CPU verifier

**Implemented** — Froze the 18 diffs collected at 20 calls and three minutes. Replayed them with 24 empty-patch controls under pinned offline dependencies and explicit imports from the patched checkout.

**Observed** — The original score was 3/24. The corrected score was 5/24 after `requests_7309` and `httpx_3672` passed. All 42 arms reached pytest and the notebook log spanned 579.45 seconds on CPU.

**Drawback** — Two remaining cases had shared setup or collection symptoms with unresolved attribution. A third candidate introduced its own import error.

**Response** — Retain the original score as run evidence, carry the repaired protocol forward, and keep shared runner failures visible. [Benchmark](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#benchmark-and-cpu-replay)

### Experiment 3 — Establish the no-LoRA control

**Implemented** — Removed the sample adapter declarations and weights. Kept the 31B model, archived prompt, 20 calls and 180-second session, and pinned the seed. Fixed the trusted snapshot extraction ceiling after Control v1 failed partway through.

**Observed** — Control v2 completed 24/24 generations. Independent replay verified 7/24, including four explicit submissions and three recovered solves. All 13 non-empty diffs applied. The remaining outcomes were four assertion failures, two runner errors and 11 empty patches.

**Drawback** — Thirteen sessions timed out. An agent can stop with working changes that were never submitted, so the submitted-only rate is the more direct measure of delivery.

**Response** — Use the paired v2 records as the screening reference and report both solve counts. [Control evidence](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout)

### Experiment 4 — Reserve edit capacity and test concurrent execution

**Implemented** — Reserved calls 18–20 for structured edits in one paired screening arm. In a separate diagnostic, overlapped three tasks against the same four-L4 server.

**Observed** — The edit reserve lowered empty patches from 11 to 9, but assertion failures rose from four to seven and the score fell to 6/24. The concurrency run took 2.26 estimated physical GPU-hours versus 4.66 for sequential Control v2. It also solved 6/24, with only one submitted solve and three runner errors.

**Drawback** — A policy can save more diffs and still solve fewer issues. Concurrency introduces shared inference load and makes deadline behavior harder to compare with sequential runs.

**Response** — Keep the sequential control. Its paired holdout solved 4/8 in each identical-config arm with matching patch identities for all eight issues. Screening plus holdout used an estimated 14.65 of the original 20 physical GPU-hours through that checkpoint. [Edit reserve](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout), [Concurrent replay](https://www.kaggle.com/code/aakashv100/gemma-verifier-screening-l4-parallel-score/output?scriptVersionId=374576215), [Holdout record](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout)

### Experiment 5 — Implement selection and verify-and-repair policies

**Implemented** — Added a deterministic selector, offline-pool evaluator and conditional retry policy. Built Kaggle-native sequential verify-and-repair variants and an independent auditor variant. Implemented a repository-test discovery and patch inspection skill.

**Observed** — The two-task pilot demonstrates the distinction the selector needs. `fastapi_15588` passed the agent’s local check at the higher call cap while failing independent validation. The first saved benchmark has one attempt per issue, so replay validates application and scoring with limited choice among candidates.

**Evidence gap** — The planned three-by-three same-configuration pool and matched timed-retry run lack completed performance results. The builder and policy code establish implementation status. They do not supply first/selected/any-candidate rates or end-to-end retry gains.

**Response** — Interpret the measured results as verification and screening evidence. Evaluating selection itself requires multiple candidates per issue and independent scoring of the first attempt, the selected patch and the best available candidate. [Selector and retry design](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#selector-and-retry-design), [Pilot trace](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#starter-and-pilot), [Verify-and-repair design](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#selector-and-retry-design), [Work plan](https://app.notion.com/p/423a8b0b408d8114b68fef52f0b7fedc)

### Experiment 6 — Establish a valid GRPO reward pipeline

**Implemented** — Admitted training issues with reproducible base and reference verdicts. Evaluated fresh rollouts in a clean scoring sandbox and separated verified solves, candidate failures and invalid evaluations. Grouped four completions per issue for rank-4 LoRA updates.

**Observed** — Pilot v3 completed all 16 rollouts on four L4s, but the parser rejected all 16 before application. It made zero optimizer steps. Header normalization let 10 patches apply, all with assertion failures. A second CPU replay corrected four single-hunk counts without editing the patch bodies. The final tally was two solves, 12 assertion failures and two application failures.

**Drawback** — Both valid passes came from `rich_3470`. One mixed issue fell below the original three-group gate, even after the scorer correction.

**Response** — Integrate the replay-verified normalization and retain the valid versus invalid distinction when testing denser reward signals. [Reward preflight](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#grpo-reward-and-serving)

### Experiment 7 — Train on verified trajectories with ReST-EM

**Implemented** — Selected 18 deduplicated successful trajectories from 10 training issues. The first M-step trained a rank-8 adapter for two epochs and 10 optimizer steps with assistant-token loss. A second M-step used an 8,192-token tail-preserving input and nine preference pairs.

**Observed** — Round 1 passed its training gate and solved 6/24 on screening. It made 14 package-source edits, versus 13 for Control v2, with two paired wins and three losses. The longer-context preference run failed its training gate when the reported negative log-likelihood rose from 0.424 to 0.590.

**Drawback** — Training-set loss and edit frequency failed to predict a solve gain. The two M-step recipes changed context handling and preference training together.

**Response** — Reject the screened Round 1 adapter and keep the second M-step as training evidence. [Dataset admission summary](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#rest-em-training-and-screening)

### Experiment 8 — Train and screen GRPO adapters

**Implemented** — The v6 pilot used JUnit-shaped rewards, Dr. GRPO and asymmetric clipping (`clip_high=0.28`). The v7 pilot trained a separately exported rank-4 adapter and evaluated it under Control v2’s serving configuration with the adapter as the intended change.

**Observed** — V6 produced three eligible groups and six optimizer steps. One of the 16 rollouts was a full verifier pass. V7 produced one eligible group, two steps and one verifier-confirmed training solve. On the frozen screen, v7 solved 5/24 versus 7/24 for Control v2. Both had 4/24 explicit-submission solves. V7 lost `fastapi_13207` and `httpx_3672` and won no issues.

**Drawback** — The adapter’s screening package made 12 package-source edits, below the 13-edit gate. The exact paired McNemar test gave p = 0.50 with two discordant issues.

**Response** — Reject v7 for local promotion. Record the separately packaged v6 submission under ref `58987249` and its completed Kaggle score of 0.13. [V6 training record](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-pilot/grpo-training-v6.json), [V7 training](https://www.kaggle.com/code/aakashv100/gemma-verifier-grpo-pilot/output?scriptVersionId=375555547), [V7 replay](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-v7-screened/submission-manifest.json), [Kaggle submissions](https://www.kaggle.com/competitions/gemma-4-developer-agent/submissions)

### Experiment 9 — Admit partial-progress GRPO groups

**Implemented** — Lowered v7’s group maximum reward threshold from `1.0` to `0.150001` for v8. Kept the requirements for valid, non-tied rewards. This lets a group qualify on progress while excluding groups whose best reward is the `0.15` floor.

**Observed** — V8 completed 16 rollouts and four optimizer steps. `fastapi_14371` qualified on partial progress and `rich_3470` supplied the only full solve. Training used 2.32 estimated physical GPU-hours on four L4s. Kaggle accepted ref `59113637` and published a score of 0.13.

**Drawback** — More update-eligible groups show that the gate admitted more signal. The equal displayed score leaves the leaderboard effect relative to v6 unresolved, and v8 has no matched screening or holdout result.

**Response** — Record v8 as a completed training run and scored package. Use the v7 comparison for claims about matched local performance. [V8 training output](https://www.kaggle.com/code/aakashv100/gemma-verifier-grpo-pilot/output?scriptVersionId=375679108), [V8 manifest](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-v8-progress/submission-manifest.json), [Kaggle submissions](https://www.kaggle.com/competitions/gemma-4-developer-agent/submissions)

## 7. Cross-experiment observations and remaining gaps

The biggest measured change attributable to verification was the two-solve gain from fixing replay. The agent produced the same code in both scores. Import origin, dependency installation and empty-base controls changed which defects the scoring environment could observe. The reward pipeline had a similar failure mode when malformed diff headers prevented any v3 candidate from reaching the tests. [CPU replay](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#benchmark-and-cpu-replay), [GRPO pilot records](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#grpo-reward-and-serving)

Patch availability is necessary for a solve. It was a weak promotion signal here. The 17+3 policy, the concurrent diagnostic and the v7 adapter all reduced empty diffs relative to Control v2 while losing verified solves. The drop from four to one explicit-submission solve under concurrency also shows how an attractive throughput result can conceal worse delivery at the per-task deadline. [Tool split](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout), [Concurrent replay](https://www.kaggle.com/code/aakashv100/gemma-verifier-screening-l4-parallel-score/output?scriptVersionId=374576215), [V7 result](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-v7-screened/submission-manifest.json)

A reward that distinguishes useful progress can produce more policy updates. The v8 pilot established that this gate change worked on the training cohort. Generalization still depends on a paired evaluation of the exported adapter. The initial verifier question also remains open because the completed replay benchmark scored one candidate per issue. [V8 manifest](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-v8-progress/submission-manifest.json), [Benchmark design](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#benchmark-and-cpu-replay)

## 8. Result visualizations and interpretation

### 8.1 Confirmed Kaggle scores

| Package | Submission reference | Accepted (UTC) | Public score |
| --- | ---: | --- | ---: |
| Archived team starter | `58623233` | 2026-11-20 16:58:44 | 0.05 |
| GRPO v6 | `58987249` | 2026-11-27 06:59:58 | **0.13** |
| GRPO v8 | `59113637` | 2026-11-29 16:52:14 | **0.13** |

```
Team starter  █████          0.05
GRPO v6       █████████████  0.13
GRPO v8       █████████████  0.13
```

One block represents one public-score percentage point. All three submissions were `COMPLETE` in the November 30 Kaggle CLI history. The package scores can be compared directly. The effect of adding LoRA relative to the original starter cannot be identified from these scores because prompt and budget also changed. [Kaggle submission history](https://www.kaggle.com/competitions/gemma-4-developer-agent/submissions)

### 8.2 Matched local comparisons

```
                              Verified issues / 24
No-LoRA Control v2            ███████  7
17+3 tool-call split          ██████   6   (1 win, 2 losses)
GRPO v7, matched serving      █████    5   (0 wins, 2 losses)
```

The bars include recovered diffs. All three arms solved four issues from explicit submissions. The split and v7 both missed the promotion threshold. [Screening record](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout), [V7 matched screen](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-v7-screened/submission-manifest.json)

### 8.3 Operational trade-offs

| Run | Mean end-to-end seconds per issue | p90 seconds | Empty patches | Submitted solves |
| --- | ---: | ---: | ---: | ---: |
| Sequential Control v2 | 162.45 | 188.97 | 11/24 | 4/24 |
| 17+3 tool-call split | 169.52 | 198.90 | 9/24 | 4/24 |
| GRPO v7 | 169.03 | 197.74 | 9/24 | 4/24 |
| Concurrent L4 diagnostic | 190.72 | 204.95 | 6/24 | 1/24 |

Concurrent execution shortened the worker log from 69.9 to 33.9 minutes while raising mean task time. Wall-clock throughput describes the notebook as a whole. Task time describes the deadline pressure each issue faced. [Screening ledger](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout), [V7 CPU replay](https://www.kaggle.com/code/aakashv100/gemma-verifier-grpo-v7-screening-score/output?scriptVersionId=375586888), [Concurrent generation](https://www.kaggle.com/code/aakashv100/gemma-verifier-screening-l4-parallel/output?scriptVersionId=374565843), [Concurrent replay](https://www.kaggle.com/code/aakashv100/gemma-verifier-screening-l4-parallel-score/output?scriptVersionId=374576215)

## 9. Limitations and next steps

### 9.1 Limits of the present evidence

- The two-issue pilot and 24-/8-issue cohorts have few paired wins and losses. Each issue moves the screening score by 4.17 percentage points and the holdout score by 12.5 percentage points.
- The final eight-task result repeats the retained control in both arms. It establishes repeatability on those inputs and leaves adapter generalization to new issues unresolved.
- The archived 31B starter was pinned by archive hash and local commit because its exported notebook omits the original Kaggle version. The upstream notebook version anchors the harness behavior.
- Local recovery increases the available patch count. The submitted-only column captures the agent’s success before its deadline, and the Kaggle score evaluates whatever the submitted package delivers under competition conditions.
- V6 and v8 match at the public precision Kaggle displayed. Per-task leaderboard outcomes and a matched local v8 ablation were unavailable. [Run 1 provenance](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#starter-and-pilot), [Holdout evidence](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout), [Kaggle submissions](https://www.kaggle.com/competitions/gemma-4-developer-agent/submissions)

### 9.2 Proposed work

1. Freeze an ordered pool of multiple attempts per issue at one configuration. Validate issue-specific checks on the original checkout, then use independent tests for attempt 1, verifier-selected and any-candidate solve rates. Record paired wins, losses and replay time.
2. Compare a single attempt with conditional retry under the same end-to-end time and tool budget. Measure how often a second attempt launches, what it costs and how many verified solves it adds.
3. Test the exact v8 adapter against a no-LoRA package with v8’s prompt and serving settings on a fresh disjoint cohort. This would isolate whether the trained adapter improves first-attempt solve rate under those settings.
4. Run the first-edit prompt ablation as a separate comparison. Record time to a package-source edit, patch availability and verified solves at equal budgets. [Work plan](https://app.notion.com/p/423a8b0b408d8114b68fef52f0b7fedc)

## 10. Evidence and reproducibility index

| Artifact | Pin or run identifier | Evidence |
| --- | --- | --- |
| Archived starter | Local `aaca20350e724a37a6b5e65fc317914eb3b75605`. Archive SHA-256 `a769516d0979fece58c82764ad30250c043f7fae4749007752d4be2aea9c6747` | [Starter and pilot provenance](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#starter-and-pilot) |
| Patch-availability pilot | `9880285`, notebook `147461332` v2, output `374129717`. 20-call pilot `2e64fd0`, notebook `147464764` v1, output `374135528` | [Run 1](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#starter-and-pilot) |
| Frozen generation and corrected replay | `3f78979`, output `374142632`. Replay `fd983c0`, output `374194775` | [Task split and manifest hash](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#benchmark-and-cpu-replay) |
| Control v2 / 17+3 split | `9f0d508`, GPU `374251713`, CPU `374275901`. Split `57cacab`, GPU `374294680`, CPU `374320109` | [Control](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout) |
| Frozen holdout | Notebook `147571192` v2, GPU `374331196`, CPU `374360320` | [Manifest](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#no-lora-screening-and-holdout) |
| GRPO v3 and CPU diagnosis | `9187326`, GPU `374535975`. CPU `374544239` and `374546442` | [Pilot records](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#grpo-reward-and-serving) |
| ReST-EM Round 1 | `cd13e44` training, `f54254f` screening, `5d1be60` second M-step | [Dataset](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/REPORT_EVIDENCE.md#rest-em-training-and-screening) |
| GRPO v6 submission | Ref `58987249`. ZIP SHA-256 `0fd108dd3ca9862a46d74716bdacfdded62866c792cfa800676cfdf270eab028` | [Training summary](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-pilot/grpo-training-v6.json), [Archive receipt](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-pilot/grpo-submission-v6.json) |
| GRPO v7 training and screening | Training `5ef3bf6`, output `375555547`. Screen `375565909`, CPU replay `375586888` | [Package and screen manifest](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-v7-screened/submission-manifest.json) |
| GRPO v8 submission | `afa65f9`, output `375679108`, ref `59113637`. ZIP SHA-256 `cd98ff7da61cd09b595877bd31faa07480e6712294a9af495415683119dde481` | [Training and submission manifest](https://github.com/aakashvardhan/data-266-gemma-coding-agent/blob/afabbbabe656062c0c9b5f64d2697fab20668139/aakash-madabhushi/verifier/submission/grpo-v8-progress/submission-manifest.json), [Kaggle submissions](https://www.kaggle.com/competitions/gemma-4-developer-agent/submissions) |
