# Experiment 6: full artifact review

The submitted archives were read directly without executing their contents or regenerating a deliverable. Original task-level artifacts remain in `../../experiment_06_results.tar.gz`. Authoritative summary, task_metrics.csv, run_config, runtime and run_manifest were imported into this run directory. The earlier notebook-derived CSV remains available for comparison.

## Archive and run integrity

- Submission ZIP CRC passed; exactly four files, all byte-identical to local sample_submission: agent.yaml, eval_config.yaml, configs/sampling.yaml and prompts/system.md. No reports, analyzer, dummy adapters or outer submission folder are included.
- Full results archive contains 24 task records, 24 traces and 24 verifier-output files (22 nonempty, two empty).
- Runtime/config/source fingerprint and reporting-helper hash match. Frozen screening manifest matches canonical IDs/order. Exact patches match recorded patch lengths.
- Eight tasks resolved; rich_3777 is the additional success and passed despite an agent timeout. Total 14 agent timeouts, two empty patches; duration 4902.946231 seconds.

## Failed task findings

| Task | Finding |
|---|---|
| fastapi_15661 | **No production patch:** Timed out without working-tree changes; official verification output is empty. |
| fastapi_15588 | **Implementation contract mismatch:** Six failures: event/id validation raises, but error text says must not contain newlines while tests require must be a single line. Eighteen tests passed. |
| fastapi_13920 | **Incomplete implementation:** PEP695 dependency test receives HTTP 422 instead of 200. |
| fastapi_12942 | **Verification environment blocker:** Test collection fails: dirty_equals is missing. Patch correctness is not established by this failure. |
| fastapi_14303 | **Verification environment blocker:** Test collection fails: dirty_equals is missing. Patch correctness is not established by this failure. |
| fastapi_14986 | **Incomplete implementation:** Root-path isolation and legitimate-root-path tests fail; OAuth/Swagger HTML escaping also remains incomplete (four failed, three passed). |
| fastapi_14962 | **No production patch:** Timed out with no patch; official verification output is empty. |
| fastapi_14978 | **Mixed implementation/environment:** APIRouter lacks strict_content_type support required by tests; an additional test cannot import inline_snapshot. |
| rich_4070 | **Incomplete implementation:** Removed imports without restoring them at use sites: getpass, escape and zlib NameErrors. Additional lexer assertions also fail. |
| rich_4006 | **Incorrect implementation:** Fourteen grapheme/split-text tests fail, including zero-width characters and emoji sequences; 53 pass. |
| rich_3296 | **Scratch-only patch:** Exact patch contains only repro.py, with no production changes. Syntax tests fail; some lexer/environment-sensitive failures also appear. |
| rich_3061 | **Scratch-only patch:** Exact patch contains only repro.py, with no production changes. Twelve span/tab/Unicode-related tests fail. |
| requests_7502 | **Verification fixture blocker:** 196 errors report recursive dependency involving fixture httpbin; 142 tests pass, one skips and one xfails. Cannot establish intended-fix correctness from this run. |
| requests_7315 | **Probable wrong package under verification:** Submitted patch removes checkout slash normalization; checkout PYTHONPATH reproduction passes. Verifier still returns /v:h rather than //v:h. Strong evidence of import/environment mismatch; verifier import path was not explicitly recorded. |
| requests_7309 | **Wrong package under verification:** Patched checkout ignores malformed parameters and its PYTHONPATH reproduction passes. Verifier traceback executes /usr/local/lib/python3.12/dist-packages/requests/utils.py and still returns the old no_equals/charset=True behavior. |
| httpx_3672 | **Verification import/API blocker:** Collection fails because imported httpx has no Stream attribute. Agent ran the checkout with PYTHONPATH=src, whose historical API differs from installed httpx; likely verifier imports wrong package. Exact verifier __file__ not logged; implementation completeness remains unproven. |

## Interpretation and next step

The repeated seven/eight-task plateau cannot be attributed entirely to agent quality or the four-minute budget. This local run has confirmed missing test dependencies, a broken httpbin fixture setup, and evidence of wrong-package imports during official post-agent verification. These findings do not prove that blocked patches would pass in a correct environment, and no adjusted success count is claimed. Other tasks have clear implementation defects, while two nonempty patches contain only scratch scripts.

Before drawing stronger conclusions from another model/prompt experiment, diagnose the official runtime/sandbox setup: dependency installation failures, verifier import paths and fixture availability. Keep official verification criteria and protected tests unchanged. Record any evaluation-environment repair as a distinct change and rerun saved candidate patches under the same corrected setup; do not silently compare repaired results with earlier screening rates. Do not place task-specific answers or audit material in agent inputs.

The checked submission.zip is structurally consistent with the notebook-generated experiment 6 agent. Actual Kaggle score remains unknown. The original official validator was run in the notebook; it was not rerun locally.
