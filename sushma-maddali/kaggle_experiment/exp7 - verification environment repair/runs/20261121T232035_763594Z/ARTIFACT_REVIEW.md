# Experiment 7: full artifact and environment review

## Results

| Evaluation | Resolved | Meaning |
|---|---:|---|
| Original exp6 | 8/24 | Original faulty local verifier |
| Exact exp6 patch replay | 12/24 | Same saved patches, repaired verifier; no new agent generation |
| Fresh exp7 generation | 13/24 | Same agent settings, repaired verifier |

The exact exp6 patch replay retained all original eight successes and additionally passed fastapi_14303, httpx_3672, requests_7309 and requests_7315. This demonstrates that four original failures were caused by the verification environment. Fresh exp7 gained fastapi_12942 and requests_7502 relative to that control, but lost rich_3777. Net difference is one task between stochastic generations of the same agent, not evidence of an agent architecture/configuration improvement.

Main-run duration: 5465.002864 seconds (91m05s); 15 agent timeouts, one empty patch. The separate replay took 227.34158 seconds (3m47s) of verification-only time; these durations have different definitions. Do not compare replay duration with full generation/evaluation duration.

## Confirmed repairs

- All 45 per-sandbox import/dependency preflights passed (22 control, 23 fresh-run sandboxes).
- Requests and HTTPX origins point into each sandbox's workspace/src, rather than installed packages.
- Genuine dirty_equals/inline_snapshot dependencies are available; prior external-dependency collection errors disappeared.
- Genuine pytest-httpbin fixture smoke test passed. The previous recursive httpbin fixture errors disappeared. The exp6 requests_7502 patch now reaches an actual test_post_named_tempfile TypeError (337 tests pass), and the fresh exp7 patch resolves the task.
- Offline dependency installation succeeded; original host pytest 8.4.2 was reused. No pytest upgrade was made.

## Remaining limitations

The environment is not proven universally clean. Rich syntax tests still show IPython-versus-Python lexer selection and ANSI/style differences, including in the fixed-patch control. These may involve baseline dependency compatibility; do not attribute every remaining Rich failure to agent quality without baseline checks.

The new rich_3777 pytest INTERNALERROR (exit 3) occurs because inline_snapshot creates a Rich Console during startup, exposing an actual candidate-patch defect: a new read-only is_interactive property conflicts with existing __init__ assignment. Exp6's Console patch passes 99 tests under the same repaired environment. Loading the extra plugin globally makes the failure surface earlier; it is not a missing dependency.

Other observed failures include: missing scripts.prepare_release implementation (fastapi_15661), incorrect SSE error text (fastapi_15588), incomplete PEP695 support (fastapi_13920), omitted router strict_content_type support (fastapi_14978), root-path/HTML escaping defects (fastapi_14986), missing imported names (rich_4070), span/style defects (rich_3061), a 300-second verifier timeout (rich_4006), and one no-patch task (fastapi_14962). The scripts.prepare_release ModuleNotFoundError is a missing task artifact, not a missing third-party package.

## Artifact integrity

Both the main run and control completed all 24 task records. Control patch bytes match the original exp6 archive exactly. The configuration/runtime/source fingerprint matches. The submission ZIP passes CRC checks and its four file payloads match local inputs and experiment 6. ZIP archive bytes/timestamps may differ, but the submitted agent files do not. Verification repair files, dependency wheels and reference results are not included in submission.zip. No evaluation or ZIP regeneration was performed during this review.

This is a local evaluator correction only. A new Kaggle submission of this configuration is not a new agent relative to experiment 6, and the local 13/24 result does not predict a specific leaderboard score. Remaining Rich compatibility questions should be isolated before declaring the complete environment fixed.
