# Final 24-task Run-3 review

Update 2026-11-24: the user's Kaggle screenshot confirms this Run-3 submission succeeded with public score **0.13**. This improves on Omkar's 0.05 starter and ties Sushma Exp2's previously reported 0.13. It does not establish superiority over Exp2. The earlier text below describes evidence available before that score arrived.

Reviewed 2026-11-23 from results/final-31b-run-3.ipynb, results/final_run3_results.zip, and results/submission.zip. Original downloaded files are preserved.

## Completion and results

- 24/24 frozen screening tasks completed; no infrastructure exceptions and no notebook error outputs. All seven notebook code cells executed.
- Python 3.12.13, four NVIDIA L4 GPUs, swegemma 0.2.11, adk-submission 0.2.13, vLLM 0.19.1.
- All five selected reference controls passed: fastapi_14303, rich_4070, rich_3296, requests_7502, httpx_3672.
- 10/24 locally resolved (41.67%): FastAPI 5/12, Rich 2/8, Requests 3/3, HTTPX 0/1.
- Timed evaluator calls total 82.21 minutes; this excludes notebook setup, reference preflight, model startup, and download time.
- Eleven tasks report the four-minute agent-session timeout, three report ContextWindowExceededError, and six generated no patch. These are different classifications, not mutually exclusive failure totals.

Resolved IDs: fastapi_14786, fastapi_14463, fastapi_14458, fastapi_14303, fastapi_14492, rich_3882, rich_3518, requests_7502, requests_7315, requests_7309.

The three context-window errors occurred on fastapi_14978, rich_4006, and rich_3296. The report records no Python/infrastructure exceptions, but that does not mean the agent avoided model/tool errors or all verification was reliable.

## Verification interpretation

Five tasks have the broad automated uncertainty flag: fastapi_14978, rich_4070, rich_4006, rich_3718, rich_3061. They must not be counted as successes. This flag does not establish an environment defect:

- fastapi_14978 has a partial patch followed by collection errors because strict_content_type is not accepted by APIRouter; it also encountered context exhaustion.
- rich_4070's candidate patch removes getpass, escape, zlib, and other imports, and its tests fail with corresponding NameErrors. Its reference control passes in this environment. This is direct evidence of a harmful candidate patch, not just a dependency failure.
- rich_3718 and rich_3061 include behavioral assertion failures. A nonfatal inherited sitecustomize warning about wrapt causes the broad heuristic to flag these outputs; the warning alone does not explain those failures.
- rich_4006's verification exits 124 after partial failing output; it also has a context-window generation error. Its final correctness remains unverified.

The original Run-3 agent is unchanged. A raw increase over the earlier 8/24 run is not a controlled algorithmic improvement: this is a fresh model run under a changed verification setup. The 0.13 Kaggle score belongs to Sushma Exp2; no new hidden-evaluation score is available for this candidate yet.

## Submission archive checks

The standalone submission.zip is 3,622 bytes, passes ZIP integrity checks, and is byte-identical to the submission.zip embedded in the results archive. SHA-256:

`21782705e85642439d7516eae117c66c28c3b84cf4a8db70a1ed543f45644920`

Its six files are agent.yaml, eval_config.yaml, configs/sampling.yaml, prompts/system.md, prompts/analyzer.md, and sub_agents/code_analyzer.yaml. All match both the evaluated sample_submission directory in the results archive and the reviewed Run-3 source byte for byte. agent.yaml is at the root. No logs, reference fixes, generated task patches, evaluator code, model weights, or repair wheels are included. The notebook's configuration/archive validation cells finished without errors.

Root and analyzer use the same permitted 31B model with no LoRA. Sampling and budgets remain unchanged: temperature 0.2, top-p 0.95, output 16384, thinking 4096, include_thoughts true; four minutes, 100 tool calls, 150 turns, 120-second command timeout.

## Next action

This archive is ready to upload as the evaluated Run-3 candidate using the competition File Upload workflow. Submit results/submission.zip, not final_run3_results.zip or the input dataset ZIP. Do not rerun the GPU notebook merely to obtain the same archive. Record the actual Kaggle score when available and retain Exp2's confirmed 0.13 result as the comparison point. Local verification repairs are not shipped and do not imply a hidden-score improvement.
