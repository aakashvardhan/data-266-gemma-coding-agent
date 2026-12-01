# Reference-control diagnostic results

Reviewed 2026-11-22. Evidence: `results/reference_control_diagnostic_results.zip` (summary, case metrics, per-case import probes and verification output) and the executed notebook in `results/`.

All 15 cases completed without diagnostic errors; no model was loaded. The ten baseline cases reproduced all nine failures and retained the known passing FastAPI control. Three of five separately labeled repository-source-path trials passed.

## Confirmed repository import problem

| Reference control | Baseline | Repository source visible | Import evidence |
| --- | --- | --- | --- |
| requests_7315 | Failed | Passed | Host Requests 2.32.4 replaced by workspace/src/requests 2.33.1 |
| requests_7309 | Failed | Passed | Host Requests 2.32.4 replaced by workspace/src/requests 2.33.0 |
| httpx_3672 | Failed collection | Passed | Host HTTPX 0.28.1 replaced by workspace/src/httpx 1.0.dev3; Stream becomes available |
| requests_7502 | Failed | Failed | Source visibility alone does not restore httpbin fixture support |
| requests_6592 | Failed | Failed | Source visibility alone does not restore httpbin fixture support |

The source trial changes only a sandbox-local virtualenv .pth file and verifies the resulting package origin. The tests, patches, and grading flags are unchanged. This directly demonstrates three false failures of reference controls in the earlier local environment. It does not establish whether either agent's saved patches solve those tasks.

## Six controls still unresolved

| Controls | Observed evidence | Interpretation and remaining uncertainty |
| --- | --- | --- |
| requests_7502, requests_6592 | pytest-httpbin and httpbin imports are unavailable; pytest reports recursive dependency involving fixture httpbin, even after repository source exposure | Missing fixture provider is a confirmed blocker. Install the genuine repository-compatible test dependencies and rerun; further failures may remain. |
| fastapi_15763 | 31 tests pass, three async tests fail with 'async def functions are not natively supported'; pytest-asyncio unavailable and official command excludes anyio | Async test execution support is blocked in this setup. Determine compatible repository test configuration and harness behavior before proposing a remedy; do not remove grading exclusions just to get a pass. |
| rich_4070 | 122 tests pass; two syntax tests select IPython instead of Python; host IPython lexer entry points present | Lexer selection mismatch is observed. The separate direct lexer probe returns Python, so plugin presence alone is not a demonstrated root cause or tested fix. |
| rich_3296 | 22 tests pass, two syntax-rendering assertions fail, including extra ANSI color on whitespace | Pygments/rendering compatibility is a hypothesis; a compatible version has not yet been tested. |
| rich_3064 | Two tests pass, two Markdown rendering assertions fail; expected black whitespace differs from actual grey | Rendering dependency/style compatibility needs a controlled dependency trial. This run does not prove a particular version fixes it. |

## Decision

Do not rerun model inference or spend a competition submission based on this diagnostic. First finish the CPU-only evaluator repair: retain verified repository imports, supply genuine Requests test fixtures, investigate async support without changing official grading criteria, and test Rich dependency compatibility against reference controls. Then replay both candidates' saved patches under identical conditions, with reference controls alongside them.

The prior paired replay remains historical evidence: Exp2 12/36 versus Run3 13/36, with nine failed reference controls under that environment. Those counts are provisional for model comparison and cannot be increased using reference-control successes. Sushma Experiment 2's user-confirmed Kaggle score 0.13 remains the best confirmed competition result; no new leaderboard result was produced here.
