# Gemma 4 Coding Agent Experiments

The objective was to improve correct repository patches within a limited runtime. Experiment 1 used the supplied 12B model. Experiments 2–9 used `gemma-4-31b-it-qat-w4a16-ct`. No fine-tuning or active LoRA adapters were used.

## Evaluation

Experiment 1 was a two-task smoke test. Experiments 2–9 used the same 24 screening tasks: 12 FastAPI, 8 Rich, 3 Requests and 1 HTTPX. Recorded measures include task resolution, full evaluation time, patch size, timeouts, errors and verification exit codes.

The local verifier was repaired in experiment 7. Results before and after this repair are not directly comparable. Kaggle scores measure hidden-task performance separately; a dash below means no score was reported.

## Experiments and results

| Exp | Main change | Local resolved | Kaggle score |
| --- | --- | --- | --- |
| 1 | Starter 12B agent; one-minute limit and 10 tool calls | 0/2 | 0.01 |
| 2 | 31B model; four-minute limit and 100 tool calls | 7/24 | 0.13 |
| 3 | Reduced output cap from 16,384 to 12,288 tokens | 7/24 | 0.13 |
| 4 | Added editing and verification instructions to the main prompt | 7/24 | — |
| 5 | Reduced thinking cap to 2,048 tokens; 30-second commands and execution checkpoints | 7/24 | — |
| 6 | Removed the analyzer and used a compact single-agent workflow; improved verification reporting | 8/24 | 0.10 |
| 7 | Repaired local test dependencies and checkout imports; retained experiment 6's agent | 13/24 | — |
| 8 | Returned to experiment 3's root/analyzer setup; five-minute limit, 30-second commands and edit/test targets | 14/24 | 0.15 |
| 9 | Replaced main-agent file-editing tools with guarded Python edits through shell commands | 13/24 | 0.15 |

## What worked

- **Experiment 2 established a stronger baseline.** Kaggle increased from 0.01 to 0.13. Model and budget changed together, so their individual effects were not isolated.
- **Experiment 3 reduced operational failures.** Timeouts fell from 13 to 11 and empty patches from five to two, although task resolution and Kaggle score stayed unchanged.
- **Experiment 7 improved measurement.** Re-testing identical experiment 6 patches increased resolution from 8/24 to 12/24. These four gains came from verifier repair, not better generated patches. A fresh run resolved 13/24.
- **Experiment 8 provided the strongest development baseline.** It resolved 14/24 against 12/24 for a fresh experiment 3 control under the same verifier. Kaggle scored 0.15. The combined changes prevent attributing the gain to extra time alone.

## What did not improve performance

- Experiments 4 and 5 still solved the same seven tasks. More prompt instructions and lower thinking limits did not reliably produce earlier edits.
- Experiment 6 improved local resolution slightly but scored 0.10 on Kaggle. Local gains did not guarantee better hidden-task performance.
- Experiment 9 solved 13/24 against 12/24 for its fresh experiment 8 control, but editing was observed later and timeouts increased from 10 to 11. Its Kaggle score matched experiment 8 rather than improving it.

## Main conclusion

Experiments 8 and 9 share the best reported Kaggle score of **0.15**. Experiment 8 remains the development baseline. Incomplete changes, repeated editing failures and limited verification remain key gaps. Repeated controlled runs and evaluation on all 129 public tasks are needed before drawing broader conclusions.

## Experiment files

Each experiment is stored in [kaggle_experiment](kaggle_experiment/), with its notebook, agent configurations and recorded artifacts. The notebook evaluates the selected tasks and generates `submission.zip` in its final packaging cell. Metrics and logs remain outside the submission archive.
