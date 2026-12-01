# Gemma 4 verifier and RL evidence

The figures below are from the saved DATA 266 experiment records. Output IDs identify the source run and its saved results. Source commit IDs identify the versions recorded at run time.

## Starter and pilot

The November 20 archive pins the team starter to local commit `aaca20350e724a37a6b5e65fc317914eb3b75605` and archive SHA-256 `a769516d0979fece58c82764ad30250c043f7fae4749007752d4be2aea9c6747`. The exported notebook has no numeric Kaggle version. It used Gemma 4 31B with the starter’s sample adapters, a 60-second agent session, a 60-second command timeout and a 10-call cap. The two archived tasks, `fastapi_15661` and `fastapi_15588`, timed out in 65.1 and 64.7 seconds. Both diffs were empty.

| Run | Source commit | Kaggle output | Applicable patches | Independent solves |
| --- | --- | ---: | ---: | ---: |
| Three minutes, 10 calls | `9880285` | `374129717` | 1/2 | 0/2 |
| Three minutes, 20 calls | `2e64fd0` | `374135528` | 1/2 | 0/2 |

In the 10-call run, `fastapi_15588` first edited at 76.52 seconds and spent 161.53 seconds in model requests. In the 20-call run it first edited at 125.84 seconds, printed six passes on an inline check and timed out. Both patches failed six independent assertions. `fastapi_15661` stayed empty under both caps. The reserved third issue, `fastapi_15589`, was outside both runs. [10-call output](https://www.kaggle.com/code/aakashv100/gemma-4-verifier-run-1-attempt-1/output?scriptVersionId=374129717), [20-call output](https://www.kaggle.com/code/aakashv100/gemma-4-verifier-pilot-20-calls/output?scriptVersionId=374135528)

## Benchmark and CPU replay

The frozen screen had 12 FastAPI, nine Rich, two Requests and one HTTPX issue. The ordered task manifest had SHA-256 `f86b9cfbc50fec0d7159f9e5843640f0c84f8ecaca80eecab74821d8a9a4907c`. Commit `3f78979` generated one attempt per task at three minutes and 20 calls. The original scorer recorded 3/24 solves, one from an explicit submission. There were 18 applicable diffs and six empty results. [Generation output](https://www.kaggle.com/code/aakashv100/gemma-4-verifier-benchmark-24-tasks/output?scriptVersionId=374142632)

The CPU replay at `fd983c0` reused the 18 diff hashes, pinned the offline wheels, checked checkout-local imports and scored each candidate on the same snapshot as its empty control. It ran 42 arms in 579.45 worker-log seconds. All original solves reproduced. `requests_7309` and `httpx_3672` added two solves for **5/24**. Two candidate outcomes still contained unresolved shared runner errors, one introduced an import failure and none of the 24 empty controls solved. [CPU replay](https://www.kaggle.com/code/aakashv100/gemma-verifier-cpu-rescore/output?scriptVersionId=374194775)

## No-LoRA screening and holdout

Control v2 at `9f0d508` used Gemma 4 31B, the archived prompt, seed `20261125`, 20 calls, a three-minute session, a 60-second command timeout, 50 turns, temperature `0.2`, top-p `0.95`, 16,384 output tokens and a 4,096-token thinking budget. Its trusted snapshot extraction limit rose from 256 to 512 MiB after the partial v1 run. The agent command limit stayed at 256 MiB. [Snapshot smoke](https://www.kaggle.com/code/aakashv100/gemma-verifier-jail-snapshot-smoke/output?scriptVersionId=374248695), [Control generation](https://www.kaggle.com/code/aakashv100/gemma-verifier-screening-control/output?scriptVersionId=374251713), [Control CPU replay](https://www.kaggle.com/code/aakashv100/gemma-verifier-screening-score/output?scriptVersionId=374275901)

| Arm | Verified solves | Submitted-only solves | Empty | Runner errors | Mean task s | p90 task s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control v2 | 7/24 | 4/24 | 11 | 2 | 162.45 | 188.97 |
| Reserve calls 18–20 for edits | 6/24 | 4/24 | 9 | 2 | 169.52 | 198.90 |
| Concurrent L4 diagnostic | 6/24 | 1/24 | 6 | 3 | 190.72 | 204.95 |
| GRPO v7 adapter | 5/24 | 4/24 | 9 | 2 | 169.03 | 197.74 |

The tool reserve at `57cacab` recorded one win and two losses, below the screening rule of at least two net wins with no additional runner errors. The concurrent diagnostic overlapped three issues at a time, using 2.26 estimated physical GPU-hours versus 4.66 for Control v2. V7 recorded zero wins and two losses, and 12 source edits against a gate of 13. [Tool reserve generation](https://www.kaggle.com/code/aakashv100/gemma-verifier-screening-budget-split/output?scriptVersionId=374294680), [Tool reserve CPU replay](https://www.kaggle.com/code/aakashv100/gemma-verifier-screening-score/output?scriptVersionId=374320109), [Concurrent CPU replay](https://www.kaggle.com/code/aakashv100/gemma-verifier-screening-l4-parallel-score/output?scriptVersionId=374576215), [GRPO v7 CPU replay](https://www.kaggle.com/code/aakashv100/gemma-verifier-grpo-v7-screening-score/output?scriptVersionId=375586888)

The frozen holdout had four FastAPI, three Rich and one Requests task. Its manifest SHA-256 is `792b2854c65ad26f5244f2b7be8265b2b6375b6b985d5cb3d80b8162d890293e`. Both arms used Control v2 and solved 4/8, all explicitly submitted. Six non-empty patch pairs matched by hash. The other two pairs were empty. Cumulative estimated compute through this checkpoint was 14.65 of the initial 20 physical GPU-hours. [Holdout generation](https://www.kaggle.com/code/aakashv100/gemma-verifier-final-holdout-pair/output?scriptVersionId=374331196), [Holdout CPU replay](https://www.kaggle.com/code/aakashv100/gemma-verifier-final-holdout-score/output?scriptVersionId=374360320)

## Selector and retry design

The standalone selector uses application status and targeted test evidence. It ranks usable candidates by targeted pass, then by assertion-failure pass rate, then by applicability with unavailable or inconclusive tests. The earliest attempt wins ties. Attempt 1 remains the offline baseline even if it produced no patch. The retry design budgets 20 calls across at most two attempts, with 12 for the first and at least 45 seconds remaining for retry. A usable targeted pass stops the run. The sequential verify-and-repair and independent-auditor builders explore ways to express post-edit checking in the Kaggle harness. The completed replay benchmark has one candidate per issue. The planned multi-candidate and matched timed-retry comparisons lack completed results. [Experiment work plan](https://app.notion.com/p/423a8b0b408d8114b68fef52f0b7fedc), [Pilot output](https://www.kaggle.com/code/aakashv100/gemma-4-verifier-pilot-20-calls/output?scriptVersionId=374135528)

## GRPO reward and serving

The training-only reward preflight required the clean base to reproduce its expected failure and the reference to pass. The scorer checked test identities and JUnit accounting. Runner errors carried no valid reward. The shaped reward gives a full solve `1.0`, an empty or unapplicable patch `0.0` and a valid assertion failure `0.15` plus up to `0.35` for measured progress. The rank-4 LoRA pilots used 120 language attention projections and four completions per issue on four training issues outside screening and holdout. [Reward preflight](https://www.kaggle.com/code/aakashv100/gemma-verifier-grpo-preflight/output?scriptVersionId=374513838), [Reward acceptance](https://www.kaggle.com/code/aakashv100/gemma-verifier-grpo-reward-smoke/output?scriptVersionId=374526080)

V3 at `9187326` rejected all 16 proposals before patch application and made zero optimizer steps. Prefix-only CPU replay produced 10 assertion failures and six application failures. Repairing hunk counts without editing the patch bodies produced two solves, 12 assertion failures and two application failures. Both solves came from `rich_3470`. [V3 generation](https://www.kaggle.com/code/aakashv100/gemma-verifier-grpo-pilot/output?scriptVersionId=374535975), [Prefix replay](https://www.kaggle.com/code/aakashv100/gemma-verifier-grpo-prefix-replay/output?scriptVersionId=374544239), [Hunk replay](https://www.kaggle.com/code/aakashv100/gemma-verifier-grpo-hunk-replay/output?scriptVersionId=374546442)

V7 required a group maximum reward of `1.0`. V8 lowered that threshold to `0.150001` and retained the valid and non-tied reward requirements. The v6 and v8 serving packages match apart from the adapter weights. Both use four minutes, 20 calls, 8,192 output tokens, 2,048 thinking tokens and the same early-edit prompt. The November 30 submission check recorded `0.05` for the team starter (`58623233`) and `0.13` each for v6 (`58987249`) and v8 (`59113637`). [V7 training](https://www.kaggle.com/code/aakashv100/gemma-verifier-grpo-pilot/output?scriptVersionId=375555547), [V8 training](https://www.kaggle.com/code/aakashv100/gemma-verifier-grpo-pilot/output?scriptVersionId=375679108), [Kaggle submission history](https://www.kaggle.com/competitions/gemma-4-developer-agent/submissions)

## ReST-EM training and screening

Training admission at `dd5d217` yielded 18 deduplicated passing trajectories from 10 issues outside the evaluation splits. The first M-step at `cd13e44` trained a rank-8 adapter with assistant-token loss for 10 steps. Its screened package at `f54254f` recorded 6/24 solves, 14 source edits, two wins and three losses against Control v2. The second M-step at `5d1be60` added tail-preserving context up to 8,192 tokens and nine preference pairs. Its negative log-likelihood rose from 0.424 to 0.590 and it failed the training gate. [Round 1 scoring notebook](https://www.kaggle.com/code/aakashv100/gemma-verifier-rest-em-score-r1)
