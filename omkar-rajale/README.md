# Omkar's Gemma 4 Software Engineering Agent Experiments

DATA 266, Group 2 · **Omkar Haribhau Rajale** · Evidence cutoff: **November 30, 2026**.

This repository handoff contains Omkar's experiment source, configurations, metrics, findings and saved results. It does not include a catalog of teammates' experiments. A teammate's saved baseline appears only where Omkar's comparison needs it; baseline and reference-control passes must not be credited as Omkar-generated fixes.

## Main experiments

| ID | Change | Local resolved | Kaggle public score | Status |
| --- | --- | --- | --- | --- |
| [O1](experiments/Run-1/GIT_SUMMARY.md) | Starter 31B | 0/2 | 0.05 | completed_submitted |
| [O2](experiments/Run-2-thinking-1024/GIT_SUMMARY.md) | Thinking budget 1024 | 7/24 | — | completed_local_only |
| [O3-initial](experiments/Run-3-symbol-retrieval/GIT_SUMMARY.md) | Symbol retrieval policy | 8/24 | — | completed_local_only |
| [O3-final](experiments/Final-31B-Run3/GIT_SUMMARY.md) | Run-3 with repaired local evaluation | 10/24 | 0.13 | completed_submitted |
| [O4](experiments/Run3-Exclude-Thought-History/GIT_SUMMARY.md) | include_thoughts=false only | 11/24 | 0.06 | completed_submitted |
| [O5](experiments/Exp8-Minimal-Edit-Imports/GIT_SUMMARY.md) | Minimal edits / preserve imports | 12/24 | — | completed_local_only |
| [O6-prepared](experiments/Exp8-Existing-Tests-First/GIT_SUMMARY.md) | Existing tests first | Pending | — | prepared_no_results |

Exp-3's initial and final folders represent the same agent configuration, not two separately submitted agents. The later run also changed the local evaluation environment. Exp-5 compares against saved baseline patches replayed under a common verifier (**15/24**); the candidate regressed to **12/24**, with no gains and three losses. Exp-6 is prepared only.

The best recorded **Omkar** submission is **Run-3: 0.13**, compared with starter **0.05**. Excluding thought history later scored **0.06**, despite local improvements. Do not report the teammate baseline's 0.15 as Omkar's submitted result.

## Validation, diagnostics and archived templates

| Folder | Type | Status | Finding |
| --- | --- | --- | --- |
| [Validation-Exp2-vs-Run3](experiments/Validation-Exp2-vs-Run3/GIT_SUMMARY.md) | Validation study | completed | 12 disjoint tasks: original comparison 3/12 versus Run-3 3/12. Later repaired replay 3/12 versus 4/12. |
| [Paired-Holdout8-Thought-History](experiments/Paired-Holdout8-Thought-History/GIT_SUMMARY.md) | Paired follow-up | completed | Thoughts=true 2/8; false 5/8 raw, 4/8 nonempty-patch passes. Subsequent Kaggle 0.06 rejected the candidate. |
| [Verification-Diagnostic](experiments/Verification-Diagnostic/GIT_SUMMARY.md) | CPU diagnostic | completed | Initial missing-dependency investigation; reference controls 1/3 in each profile. |
| [verification-diagnostic-v2](experiments/verification-diagnostic-v2/GIT_SUMMARY.md) | CPU diagnostic | completed | Offline wheels repaired reference controls from 1/3 to 3/3; saved-agent outcomes 1/3 to 2/3. |
| [Corrected-Patch-Replay](experiments/Corrected-Patch-Replay/GIT_SUMMARY.md) | CPU replay | completed | 108 records over 36 tasks: original comparison 12 resolved versus Run-3 13, reference controls 27/36; grading limitations remained. |
| [Reference-Control-Diagnostic](experiments/Reference-Control-Diagnostic/GIT_SUMMARY.md) | CPU diagnostic | completed | 15 cases investigated import paths, plugins and remaining controls; source-path trials passed 3/5. |
| [Environment-Repair-Diagnostic](experiments/Environment-Repair-Diagnostic/GIT_SUMMARY.md) | CPU diagnostic | completed | 16 cases: baseline 1/7; ordinary repair 4/8; separate asyncio-auto trial 1/1. Do not mix changed grading flags with primary results. |
| [Run-4-context-history](experiments/Run-4-context-history/GIT_SUMMARY.md) | Superseded template | not_completed | Older context-history template; not the executed O4. |
| [Run3-Minimal-Edit-Imports](experiments/Run3-Minimal-Edit-Imports/GIT_SUMMARY.md) | Superseded template | not_completed | Older Run-3-based prompt template; not the completed Exp8-based O5. |

The main development screen has 24 fixed tasks: 12 FastAPI, eight Rich, three Requests and one HTTPX. The separate 12-task validation and eight-task follow-up cohorts are disjoint from that screen. The original two-task smoke run is part of the screen. Together these cover **44 unique public tasks**, not a completed 129-task evaluation.

## What to read

- [Full Omkar report evidence](REPORT_EVIDENCE.md): methods, detailed findings, failure analysis, per-task tables and provenance.
- [Experiment catalog CSV](metrics/experiment_catalog.csv) and [JSON](metrics/experiment_catalog.json): machine-readable metrics, status and score history. Blank/null fields mean unavailable or not run, not zero.
- [Per-task metrics](metrics/per_task/): unchanged records extracted from the original saved result archives.
- [Supporting studies](metrics/supporting_studies.json): validation and CPU diagnostic summaries.
- Each experiment's `GIT_SUMMARY.md`, historical README/CONCLUSION, agent YAML/prompt files, notebooks and `results/` archives.
- [O5 matched comparison](metrics/O5_comparison.json) and [saved comparison baseline](metrics/comparison_baselines/exp8_saved_patch_replay.json).

## Layout

```text
README.md
REPORT_EVIDENCE.md
experiments/           # All 16 Omkar experiment/study/template folders
metrics/               # Catalog, per-task results, comparison baseline and task manifest
manifests/             # Original artifact provenance, omitted binaries and package checksums
tools/verify_package.py
.gitignore
```

## Interpretation and findings

1. Symbol-oriented retrieval accompanied the best recorded Omkar submission, 0.13. Configurations and evaluation profiles differ across earlier runs, so not every score difference isolates retrieval alone.
2. Lowering thinking budget to 1024 produced 7/24 locally and did not improve its comparison baseline.
3. Excluding thought history improved the original selected screen from 10/24 to 11/24, but Kaggle fell to 0.06. The eight-task follow-up contains an empty-patch pass; audit it separately.
4. A minimal-edit/import-preservation instruction did not help: 12/24 versus matched baseline 15/24. It was not submitted.
5. CPU controls exposed missing dependencies, wrong repository import origins and incompatible test stacks. Regrading the same patch can change its local result without changing the submitted agent.
6. A timeout can still leave a passing patch. Timeout counts overlap pass/fail counts; do not add them as mutually exclusive categories.
7. Existing-tests-first is an untested next candidate. No fine-tuning or RL result is claimed for Omkar.

## Included artifacts and reproducibility limits

Notebooks are source copies with outputs and execution counts cleared for readable Git diffs. Original saved result ZIPs and small `submission.zip` archives are retained unchanged. Metrics were extracted without inference. Historical files are preserved as evidence, including recommendations superseded by later Kaggle results; use this README/report for final conclusions.

Wheel packages, model/adapter binaries, Python caches, duplicate dataset ZIPs and dependency build distributions are omitted. Their original sizes and SHA-256 identities appear in [omitted_files.json](manifests/omitted_files.json). Small original submission ZIPs may contain the starter's sample adapter files; they are archived payloads, not evidence of team training.

This is an evidence/source handoff, not a self-contained Kaggle dataset. To rerun, follow the relevant experiment README and notebook, attach the original private input dataset, competition data and official wheelhouse, and retain pinned Python 3.12. GPU experiments used the 31B model on L4 x4; CPU diagnostics need no model. Some historical preparation scripts refer to the original `Reference/` workspace and require those source artifacts. Do not run them assuming this folder alone reconstructs omitted datasets. Reference patches are grading controls only and must stay outside generation inputs.

The report's `Reference/...` paths identify original workspace provenance, not package-relative hyperlinks. Corresponding Omkar folders are under `experiments/` here. The source manifest provides exact mappings.

## Verify and push

Run from this folder:

```powershell
python tools/verify_package.py
```

This checks file hashes and archive integrity, not model quality. No inference, evaluation or competition submission is triggered.

To add the folder to an existing repository, copy it into that checkout, review `git status`, then stage and commit it. For a new repository, run the following **inside this folder**, replacing the remote placeholder:

```powershell
git init
git add .
git commit -m "Add Omkar Gemma 4 experiments, metrics and findings"
git branch -M main
git remote add origin <your-repository-url>
git push -u origin main
```

The package has not been committed or pushed automatically. Historical scores are user-provided Kaggle evidence, not independently queried live leaderboard results.
