# Run-3 exclude-thought-history results

**Kaggle follow-up, 2026-11-25:** user screenshot confirms this candidate scored **0.06**, below the include_thoughts=true Run-3 score **0.13**. This supersedes the earlier promotion recommendation. The local screening/holdout gains did not transfer to the leaderboard. Retain the true configuration as the confirmed baseline; do not rerun or resubmit this unchanged false candidate. Aggregate scores alone do not establish whether lost reasoning history, stochastic variation, task distribution, or evaluator differences explain the regression. Historical local results below remain unchanged.

Follow-up: the fresh paired eight-task holdout has now completed. Its review supports submitting this candidate: two additional nonempty passing fixes, no lost baseline successes, fewer timeouts/context errors. A third raw reported gain is an empty-patch pass and is not counted as a new implementation fix. The earlier hold-off recommendation below is superseded by ../Paired-Holdout8-Thought-History/CONCLUSION.md. No new Kaggle score is available yet.

Reviewed the uploaded executed notebook, results/run3_no_thought_history_results.zip, and results/submission.zip against Final-31B-Run3/results. Original downloaded artifacts are unchanged.

## Comparison

| Metric | Latest Run-3 baseline | include_thoughts=false |
| --- | --- | --- |
| Completed tasks | 24/24 | 24/24 |
| Locally resolved | 10/24 (41.67%) | 11/24 (45.83%) |
| Context-window errors | 3 | 1 |
| Agent-session timeouts | 11 | 11 |
| Empty patches | 6 | 7 |
| Infrastructure exceptions | 0 | 0 |
| Evaluator time, excluding startup/preflight | 82.21 min | 83.51 min |

The candidate retains all ten baseline successes and gains rich_3718. Its verification output reports 13 passed tests. No baseline success is lost. The paired net gain is one task, or 4.17 percentage points on this screening set. Per-repository outcomes are FastAPI 5/12, Rich 3/8, Requests 3/3, HTTPX 0/1. The remaining context-window error is rich_3296.

The task IDs/order and recorded runtime match the latest Run-3 baseline exactly. All five reference health controls pass in both runs. The new notebook has no error outputs and all seven code cells executed. The repaired evaluator is unchanged; unlike earlier cross-environment comparisons, these runs use the same intended agent/evaluator settings apart from the one flag. Model sampling remains stochastic, so the outcome difference cannot be attributed conclusively to the flag from one run per condition.

The nonfatal inherited sitecustomize warning about missing wrapt still appears in Rich verification output, including the gained task whose tests pass. It should not be interpreted as evidence that this passing task failed. Three other tasks retain broad verification uncertainty flags; no uncertain failure is promoted to a success.

## Archive verification

Both ZIP archives pass integrity checks. The standalone submission.zip is byte-identical to the one embedded in the results ZIP and its files match the evaluated sample_submission directory. Relative to the baseline, exactly configs/sampling.yaml changes, and its bytes equal the original with only include_thoughts: true replaced by include_thoughts: false. Thinking budget remains 4096; all five other files are identical. Root agent.yaml and the permitted six-file structure are retained. This is a genuinely changed candidate, unlike the earlier repeat evaluation of Run-3.

Candidate submission SHA-256:

`6908f7171420f0c91a3bc46f9443ba0e50730bf151fc486da0dfd764aa14796e`

## Recommendation

**Do not use the daily submission yet.** The one-task gain with no lost successes and fewer context errors is encouraging, but the set has been used repeatedly for development. Timeouts are unchanged, empty patches increased, and there is no speed improvement. There is not yet robust evidence of an advantage over the confirmed 0.13 leaderboard agent.

Next, use a small paired holdout of eight previously unused public tasks, selected and frozen without looking at their patches/results. Evaluate both configurations on those same tasks under the same repaired environment. This is 16 agent-task evaluations, capped at 64 minutes of agent-session time in total, plus setup, verification, and model startup. Do not regenerate the full 24-task baseline. The existing 24-task set already covers the single public HTTPX task; a strictly fresh holdout need not claim HTTPX coverage.

Review holdout gains and losses, context errors, empty patches, and verification health before deciding whether to submit. Do not treat a repeat tie or small sampled gain as a guaranteed hidden-score improvement. If independent evidence supports the candidate, submit the already verified candidate archive; another identical 24-task rerun is not required. The candidate has not been submitted or assigned a new Kaggle score in the available evidence.
