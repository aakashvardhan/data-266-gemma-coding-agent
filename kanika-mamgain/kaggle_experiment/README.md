# Gemma 4 Coding Agent: My Experiments (Exp 2 and Exp 4)

The goal was to help a coding agent produce correct repository patches within a limited time per task. Both experiments used `gemma-4-31b-it-qat-w4a16-ct`. No fine-tuning or active LoRA adapters were used.

## Evaluation

Both experiments were tested on the same 10 practice tasks, picked from the 129 public tasks: 4 FastAPI, 4 Rich and 2 Requests. The recorded measures were task resolution, verification exit code, patch size, tool calls, time per task, and whether the agent called `submit_patch` before time ran out.

Kaggle scores measure performance on hidden tasks and are reported separately. The agent never saw the correct fixes or the grading tests. I looked at them only after a run, to understand failures.

## Experiments and results

| Exp | Main change | Practice resolved | Kaggle score |
|---|---|---|---|
| Baseline | Starter agent: 1-minute limit, 10 tool calls, 4,096 thinking tokens | – | 0.05 |
| 2 | 4-minute limit, 35 tool calls, 2,048 thinking tokens and a step-by-step prompt | 1/10 | 0.08 |
| 4 | Three new prompt rules added to an existing 0.13 agent setup | 1/10 | 0.13 |

"–" means the setup was not run on the practice set.

## What worked

- **Experiment 2 raised the score from 0.05 to 0.08 (+60%).** The starter agent timed out before editing any code. More time, more tool calls and a clearer prompt fixed that. Several settings changed together, so their individual effects were not separated.
- **Experiment 2's traces found a hidden bug.** My prompt told the agent to save test scripts in `/tmp`, but the file tool only allows writing inside the project. The scripts stayed in the project and became part of the submitted patch in 2 of the 10 practice tasks.
- **Experiment 4 kept the score at 0.13.** Only the prompt changed: delete scratch files before submitting, run checks without creating files, and use `PYTHONPATH=src` to test the real code. When the agent submitted on its own, it followed these rules.

## What did not improve performance

- **Experiment 4 did not raise the score.** The rules are safe to keep but not proven helpful.
- **Time is still the main bottleneck.** In Experiment 4, the agent called `submit_patch` in only 2 of 10 practice tasks. In the other 8 it was still working when the 4-minute limit ended the session.

## Main conclusion

Experiment 2 showed that the starter agent needed more time to work. Experiment 4 showed that clean-patch rules do not hurt the score. Reading the traces explained more than the score alone. Each experiment ran once on 10 tasks, so the results are small and noisy. A good next step, **not yet tested**, is giving each task 5 minutes instead of 4, which would still fit Kaggle's 12-hour limit.
