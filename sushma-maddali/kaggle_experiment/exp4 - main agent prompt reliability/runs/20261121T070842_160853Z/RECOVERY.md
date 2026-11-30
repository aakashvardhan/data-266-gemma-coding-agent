# Recovered experiment 4 evidence

`executed.ipynb` preserves the user-provided notebook unchanged. The per-task CSV and summary were recovered from its displayed tables; displayed errors may be truncated. Original task JSON, full log files, patch files, runtime metadata, and the generated ZIP remain outside this local evidence.

All 24 tasks completed, and the final cell reports that `/kaggle/working/submission.zip` was generated. The same seven tasks passed as in experiment 3. Total duration rose by 396.134627 seconds; agent timeouts increased from 11 to 15 and empty patches from 2 to 3. Four task transcripts contain missing mandatory edit arguments, compared with one in experiment 3. No context-window error was observed in the saved experiment-4 output, whereas one appeared in experiment 3. One task still returned verifier exit code 124. No model evaluation was rerun and no submission ZIP was generated during this recovery.

This is one run of each configuration. It does not establish statistical significance, but provides no observed accuracy gain for the larger main-agent prompt.
