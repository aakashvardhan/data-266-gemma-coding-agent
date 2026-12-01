# Run-4: exclude past reasoning from conversation history

Audit update: defer the full GPU run until verification health has been checked. See `../FAILURE_ANALYSIS.md`; saved public results include missing test-dependency errors that confound repair-rate comparisons. This experiment remains prepared, but context retention has not been shown to be the main failure cause.

Hypothesis: retained thought blocks contribute to context growth and failures. Following the supplied harness guide, include_thoughts=false removes thought parts from response/history while a positive thinking budget keeps current-turn reasoning enabled. This may affect accuracy in either direction. It does not guarantee that all context errors disappear: tool and source-file outputs still consume context.

Reference: Sushma Exp2. Only agent-setting change: include_thoughts true to false for both agents. Retain 31B, no adapters, original Exp2 prompt, 4096 thinking budget, 16384 output limit, four minutes/task, and the original 24 tasks/order.

1. Upload `run4_inputs.zip` as a private Kaggle dataset named `Omkar Run4 Context History`.
2. Copy the working pinned Python 3.12 notebook. Import `omkar_run4_context_history.ipynb`. Rename its Kaggle title to `Omkar Run4 Context History Py312`.
3. Remove earlier experiment/paired-validation configuration datasets. Attach the new dataset plus competition data, official wheelhouse, and 31B Other/v2 weights.
4. Keep original environment pinned; select L4 x4 and internet off. Run the notebook. Installation checks Python 3.12; configuration validation prints include_thoughts=False, thinking_budget=4096, max_output_tokens=16384.
5. At completion, use the final download link and download the executed notebook. Store both under a new `results/` folder here, then stop the GPU session. No competition submission happens automatically.

Compare with Exp2's 7/24 successes and task IDs. Inspect context-window exceptions, timeouts, empty patches, verification errors, and runtime. Fewer context exceptions alone do not establish better repair accuracy. If promising, validate on the same additional 12 tasks as previous A/B; those tasks are now a known validation set, not newly unused data. Choose a competition submission only after reviewing evidence.

Prepared locally with cleared notebook outputs, Python syntax checks, exact screening-manifest match, and reference configuration comparison. GPU evaluation and official harness validation remain to run on Kaggle. Absence of reasoning text in traces is expected with this setting.
