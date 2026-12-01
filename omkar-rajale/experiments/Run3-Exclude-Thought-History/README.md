# Next experiment: Run-3 with thought history excluded

Use **run3_no_thought_history_24tasks.ipynb**. This notebook starts from the latest evaluated/submitted Run-3 agent, **not** the earlier Run-4 template based on Sushma Exp2's prompt.

## Exactly what changes

Only `configs/sampling.yaml` changes, shared by the root and analyzer:

```diff
 thinking_config:
   thinking_budget: 4096
-  include_thoughts: true
+  include_thoughts: false
```

31B model, no LoRA, retrieval prompt, analyzer, tools, temperature 0.2, top-p 0.95, max output 16384, four-minute budget, 100 tools, 150 turns, 120-second command timeout, compaction/cache settings, server configuration, and local verifier are unchanged. Thinking remains enabled with a 4096-token budget. The hypothesis is less context growth; this is not a proven fix for all context errors or timeouts.

The exact frozen screening_v1 IDs/order are retained: **24 tasks: 12 FastAPI, 8 Rich, 3 Requests, 1 HTTPX**. There is no 129-task generation run. Five reference health controls remain unchanged. The prior baseline is reused from saved results, not regenerated.

## Kaggle steps

1. Preserve previous results and stop any old running session. Copy the **working Python 3.12 Run-3 notebook**, keeping **Settings > Environment Preferences > Pin to original environment**.
2. Import **run3_no_thought_history_24tasks.ipynb** into the copy. Rename it **Omkar Run3 NoThoughtHistory 24 Tasks Py312**. Do not merely rename the old notebook; the imported cells contain the actual change.
3. Reuse **Omkar Final 31B Run3 Inputs**, the same private dataset used in the latest Run-3 run. **No new dataset upload is needed.** Do not upload the review sample_submission folder as a second dataset. The notebook verifies the original input agent, copies it into /kaggle/working, and changes the flag only in that writable copy.
4. Keep these four inputs: competition data; the official Gemma 4 Developer Agent Wheelhouse; Omkar Final 31B Run3 Inputs; and **Google Gemma 4 / Other / gemma-4-31b-it-qat-w4a16-ct / version 2**. Remove other custom experiment/diagnostic input datasets and other model variants from this copy.
5. Set **GPU L4 x4**, internet off. Leave **RESUME_FROM=None** for the first run. Run Section **1** for the official runtime installation.
6. Run Section **2**. Before continuing, confirm BOTH messages:
   - **LOCAL EVALUATION: 24 screening tasks only; 12 FastAPI / 8 Rich / 3 Requests / 1 HTTPX**
   - **ONLY AGENT CHANGE: include_thoughts=False; thinking_budget=4096; max_output_tokens=16384**

   The notebook also verifies all six baseline agent file hashes, changes only sampling.yaml, checks the other values, and requires runtime parity with the saved baseline. If a guard fails, stop and inspect; do not bypass it. Source dataset size 129 in an asset-inventory assertion is normal; the evaluated list contains only 24.
7. Run Section **3**. The same five dependency preflights and five reference controls must pass before model startup. These are local evaluator health checks, not agent/model runs.
8. Run Section **4** for the 31B vLLM server, then Section **5** for the experiment. Progress must read **[1/24] ... [24/24]**. Estimate **1.5–2.5 hours total**, with no guarantee; the three-hour soft session deadline and task checkpoints are unchanged. Only this new candidate is generated.
9. At the end of Section **5**, review the automatically generated baseline comparison. It compares against the latest saved Run-3 result: **10/24 resolved, three context errors, eleven timeouts, six empty patches**. It shows gained AND lost task IDs, failure counts, and evaluator runtime. The baseline is embedded as metrics, not rerun.
10. After a complete run without infrastructure exceptions, run Section **6** to package the candidate. It checks that the new submission ZIP differs from the Run-3 baseline in only the one sampling flag. Packaging does not mean that submission is recommended.
11. Run Section **7** and download **submission.zip** plus **run3_no_thought_history_results.zip**. Download the executed notebook too. Put all three in this experiment's **results/** directory, then stop the GPU session. Do not Save & Run All just to download outputs.
12. **Do not automatically submit to Kaggle.** Review the comparison first. A tie/regression does not justify the daily submission; a promising screening gain should receive a small fresh holdout check before deciding. Keep the existing 0.13 submission as the confirmed reference.

## Results and recovery

`run/baseline_comparison.json` contains the comparison table, per-task outcomes, gains, losses, context-window errors, timeouts, empty patches, and timing. The evidence archive also includes `run/agent_change.json`, the evaluated sampling config, ordinary metrics, generated patches, health reports and logs. These are not shipped to Kaggle in the agent ZIP.

If interrupted or stopped at the soft deadline, run Section 7 to preserve partial outputs. Extract the evidence ZIP, upload the extracted previous results as a separate private resume dataset, and set RESUME_FROM in Section 2 to its **run/** directory. Use the same candidate notebook, input dataset, and pinned runtime. Baseline include_thoughts=true outputs cannot be resumed as this new experiment; fingerprint validation rejects them.

This remains a development-screening comparison with one stochastic run per condition. Fewer context errors do not automatically imply more correct patches. The same local-verification limitations apply as in the baseline; local results are not hidden leaderboard scores.

## Local review files

- `sample_submission/`: changed agent files for inspection only; no upload required.
- `agent_change.diff`: exact one-line agent change.
- `experiment_manifest.json`: original submission/results hashes, baseline runtime and task IDs.
- `baseline_metrics.json`: preserved latest Run-3 baseline metrics.
- `validation.json`: local syntax, one-change mutation, task/order/runtime/settings parity, and comparison-logic checks. New GPU inference has not been run locally.

Rebuild with prepare_experiment.py, then check_experiment.py. The original Final-31B-Run3 files and results remain unchanged.
