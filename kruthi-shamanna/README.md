# Kruthi Shamanna — Gemma 4 Developer Agent experiments (Exp5–Exp9)

Kaggle competition: [Google – The Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent). Build a Gemma 4 agent that reads a real repository and an issue, then writes a patch that passes the repo's hidden tests. Score = share of hidden issues resolved.

- Final Kaggle deadline: **December 2, 2026**
- Time limit: 12 hours total for all hidden tasks, including sandbox setup
- Model: `gemma-4-31b-it-qat-w4a16-ct` (no LoRA used so far)

## Results so far

Kaggle public scores (submission history as of Nov 29): baseline **0.01** → Exp2 and Exp3 **0.13** → our Exp6 **0.13** → Sushma's Exp8 and Exp9 **0.15** (team best) → our Exp9 candidate **0.10**. One unlabeled submission by Sushma on Nov 22 scored 0.10.

My experiments are **Exp5–Exp9**. Exp1–Exp4 are the team's earlier runs (Sushma submitted Exp1–Exp3) and are listed only for comparison. The numbering follows the team report and the Kaggle submission history.

Local results on the frozen 24-task `screening_v1` set (12 FastAPI, 8 Rich, 3 Requests, 1 HTTPX):

| Exp | Folder | Change | Local resolved | Status |
| --- | --- | --- | --- | --- |
| 9 | `kaggle_experiment/exp9_improved_v1/` | Six-tool candidate, workflow prompt, local verifier with real dependencies | candidate **13/24** vs Sushma's Exp8 (`teammate_exp8`) 12/24 | Kaggle **0.10** (Nov 27), below Sushma's Exp8 at 0.15 |
| 8 | `kaggle_experiment/exp8_cap35_anytime/` | 35-call cap, edit by call 15, py_compile, /tmp + PYTHONPATH fixes | 8/20 (Requests/HTTPX skipped) | Not submitted |
| 7 | `kaggle_experiment/exp7_prompt_v1/` | Prompt v1: read tests first, exact names, time plan | 8/24, more timeouts | Failed (over-investigation) |
| 6 | `kaggle_experiment/exp6_edit_fallback/` | lean_tools → +budget6 → +edit_fallback | 8 / 7 / 8 of 24 | edit_fallback: Kaggle 0.13 (Nov 23) |
| 5 | `kaggle_experiment/exp5_decode_cmd40/` | Decoding settings + 40 s command timeout; lean prompt | 8/24 (lean prompt 7/24, failed) | Not submitted |
| 2–4 | not in this folder (team runs) | 31B model, 4-min cap; 12,288 output tokens; prompt reliability | 7/24 each | Exp2, Exp3: Kaggle 0.13 |
| 1 | not in this folder (competition starter code) | Starter code, 12B, 1-min / 10-call budget | 0/2 smoke run | Kaggle 0.01 (baseline) |

Exp9's local verifier adds `dirty-equals`, `inline-snapshot` and checkout-first imports, so its 12–13/24 is not directly comparable with the 7–8/24 of earlier runs.

## Folder layout

```
kruthi-shamanna/
├── README.md
└── kaggle_experiment/
    ├── exp5_decode_cmd40/  …  exp8_cap35_anytime/
    │   ├── experiment_0N.ipynb   notebook run on Kaggle
    │   ├── *_run_output.ipynb    executed copy with outputs
    │   └── agent_config(s)/      agent.yaml, eval_config.yaml, configs/, prompts/
    └── exp9_improved_v1/
        ├── Gemma_Agent_Improved.ipynb, exp9_run_output.ipynb
        └── results/improved_v1_screening_r0/   METRICS.md, per-arm results, reproduction_bundle/
```

## Running an experiment on Kaggle

1. Use the original **Python 3.12** environment. The official wheelhouse is cp312 + torch 2.10, and the newer 3.13 image fails at wheel install.
2. Attach the competition dataset, the official runtime wheelhouse, and the `gemma-4-31b-it-qat-w4a16-ct` model. Use 4 × NVIDIA L4 GPUs (the tested setup). Internet can stay off.
3. For Exp5–8: upload the stage's agent folder as a dataset and point `AGENT_DIR` at it. Set `RUN_NAME` and `CHANGE_NOTE` before each run.
4. For Exp9: upload `results/improved_v1_screening_r0/reproduction_bundle/` as a private dataset, folders intact. Then run `Gemma_Agent_Improved.ipynb` with Save Version / Run All. If two matching datasets are mounted, set `EXPERIMENT_DATASET_DIR`. The default compares `teammate_exp8` and `candidate`: 48 task evaluations, about 3–4 hours.
5. Submit only the four agent files: `agent.yaml`, `eval_config.yaml`, `configs/sampling.yaml` and `prompts/system.md`. Zip the folder's contents, not the folder. Never submit the whole experiment package.

### Exp9 agent setups

Set `ARMS` in the notebook to pick which setups to compare.

| Setup | Tools | Session / command cap | Tool calls | Thinking / output tokens | Purpose |
| --- | --- | --- | ---: | --- | --- |
| `your_original` | Original six | 6 min / 40 s | 35 | 1536 / 8192 | Exp8 submission, unchanged |
| `teammate_exp8` | Original + graph/analyzer | 5 min / 30 s | 100 | 4096 / 12288 | Sushma's Exp8 (Kaggle 0.15) |
| `workflow_only` | Six | 6 min / 40 s | 35 | 1536 / 8192 | Prompt-only change |
| `candidate_low_thinking` | Six | 5 min / 30 s | 100 | 1536 / 12288 | Thinking-budget test |
| `candidate` | Six | 5 min / 30 s | 100 | 4096 / 12288 | Combined candidate (selected) |

To isolate the prompt, set `ARMS = ['your_original', 'workflow_only']`. To isolate the thinking budget, set `['candidate_low_thinking', 'candidate']`. The default `['teammate_exp8', 'candidate']` compares whole setups, not one change, and each extra arm costs more inference time.

What the candidate changes:
- Six tools and one clean workflow prompt. No forced edit deadline and no hardcoded benchmark answers.
- Checks the actual behaviour with assertions and the relevant existing tests. Syntax checks only add evidence.
- Separates file-read arguments correctly, recovers after failed edits, and limits shell fallbacks.
- Carries changes through the whole public API and its callers. Checks boundaries and compatibility, and keeps imports the code needs at runtime.
- Keeps hang reproductions short and command limits in line with the evaluator. Test failures keep their exit status.
- Writes temporary scripts under `/tmp` and puts the checkout first on `PYTHONPATH` for Python checks.

### Exp9 selection, resume and outputs

- **Selection.** The notebook auto-exports the arm with the most resolved tasks among complete arms in the current run, and the first arm wins ties. A candidate-only run can't show improvement. The screening pick is provisional: freeze the finalist and rerun a fresh paired comparison with `STAGE='holdout'`. For repeat runs, use a new `REPEAT_INDEX`. Outputs are not deterministic.
- **Runtime checks.** GPU inference is required, and no LoRA training is involved. `RUN_GPU=False` only checks the structure and produces no scored submission. The notebook stops if the installed wheelhouse differs from the versions recorded in the supplied runs. It also stops starting new tasks after 600 evaluation minutes, so one last task may run past that point.
- **Resume.** Each task saves its patch, harness result, verifier output and metrics. To resume, attach the downloaded results archive, set `RESUME_FROM` to its run root, and keep the label, stage, repeat index and inputs the same. Changing the agent, helper code, tasks, model or dependencies invalidates the resume. Use a new experiment label after editing code or prompts.
- **Outputs.** The results archive holds `reproduction_bundle/`, per-arm results, `all_task_metrics.csv`, `METRICS.md`, `RUN_LOG.txt`, `comparisons.json`, `selection.json` and the submission zips. Check `METRICS.md`, `RUN_LOG.txt`, the gained/lost tasks and the environment notes before using a Kaggle submission slot. An interrupted run leaves a partial archive with per-arm reports. Only the evaluated agent files go into `submission.zip`, and nothing is uploaded to Kaggle automatically.
- **Limitations.** The local verifier fix (`dirty-equals`, `inline-snapshot`, real HTTPBin fixtures, checkout-first imports) is used only for local grading and is not part of the submitted agent. It may not match Kaggle's hidden environment. Known Rich lexer/rendering mismatches remain. The 24-task screening set guided development, so gains there may not generalize.
- **Source.** `your_original` comes from our Exp8 `submission.zip`. `teammate_exp8`, `screening_v1.json`, `verification_environment.py` and the pinned verification wheels come from Sushma's Exp8 archive. `experiment_tools.py` was adapted from that archive with broader timeout detection. `pipeline.py`, the candidate prompt and the notebook are new. `VALIDATION.txt` lists the CPU and simulated checks run before the GPU run; these don't measure agent accuracy.

## Known issues and lessons

- **Local tests fail when they shouldn't.** Requests and HTTPX can't pass locally, because the sandbox imports Kaggle's preinstalled copies of those libraries. Some FastAPI tasks also failed for missing `dirty_equals` / `inline_snapshot`, even with gold-identical patches. Exp9's verifier fixes the FastAPI cases.
- **More time didn't help.** Extra time per task cut timeouts but added no resolved tasks (Exp6 budget6).
- **Longer prompts hurt.** Asking the agent to investigate more caused timeouts and empty patches (Exp7).
- **The screening set influenced the design.** Exp9 was tuned on the same 24 screening tasks it was scored on. Confirm the finalist on `STAGE='holdout'` before trusting a gain.
- **The local gain didn't hold on Kaggle.** The Exp9 candidate beat Sushma's Exp8 (`teammate_exp8`) locally (13 vs 12 of 24) but scored 0.10 on Kaggle against its 0.15. A one-task local difference is within run-to-run noise.
- **Local time ≠ Kaggle time.** Local durations include grading time, so they don't predict the 12-hour competition limit.
