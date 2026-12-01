# Improved Gemma agent experiment

Start with `Gemma_Agent_Improved.ipynb`. All new accuracy values are unmeasured until you run it.

## Kaggle setup

1. Upload the contents of the package ZIP as a private Kaggle dataset, keeping the folders intact. The dataset must contain `experiment_bundle.json`, `pipeline.py`, `agents/`, `screening/`, `verification_wheels/` and the other helper files.
2. Import `Gemma_Agent_Improved.ipynb` into Kaggle. Attach your uploaded dataset, the competition dataset, the official Gemma developer-agent runtime wheelhouse, and `gemma-4-31b-it-qat-w4a16-ct`, revision/version 2 used in the supplied runs.
3. Select the original Python 3.12 environment and 4 x NVIDIA L4. This is the tested hardware configuration of the supplied experiments, not a claim that the model could never run on other hardware. Internet can remain disabled.
4. Leave the default settings for a fresh teammate-versus-candidate comparison. Use Save Version / Run All. The default performs 48 task evaluations, approximately 3-4 hours plus variable setup based on previous runs. Actual time can differ.
5. Download `submission.zip` and the results archive. Inspect `METRICS.md`, `RUN_LOG.txt`, gained/lost tasks and environmental diagnostics before using a competition submission slot. End the Kaggle session when done.

If Kaggle mounts two matching datasets, set `EXPERIMENT_DATASET_DIR` to this bundle's mounted directory. The notebook gives a specific error if it cannot resolve an input. Keep old and updated datasets detached unless explicitly selecting paths.

## What changed

- Six-tool candidate with one clean workflow prompt, no forced speculative edit deadline, no hardcoded benchmark answers.
- Behavioral assertions and relevant existing tests; syntax checks are additional evidence only.
- Correct argument separation for file reads, recovery after failed edits, and bounded shell fallbacks.
- Complete public API and caller propagation; boundary/compatibility checks; preservation of runtime import uses.
- Short hang reproductions and command limits consistent with the evaluator. Pipeline test failures retain their exit status.
- Temporary scripts under `/tmp` through `run_command`; checkout-first `PYTHONPATH` for Python checks.
- All 24 screening tasks restored. Local grading imports the checkout and has the genuine dependencies supplied in the teammate's verifier.
- Fresh paired controls, task-level checkpoints, full verifier text, corrected timeout detection, dynamic denominators, and separate environmental annotations.
- Fixed held-out task selection using IDs/repositories only; all 129 public tasks available for broader validation.
- Exact evaluated agent snapshots, fingerprinted resume, automatic server shutdown and partial artifact archiving on Python failures.

## Included configurations

| Arm | Tools | Session / command cap | Tool calls | Thinking / output caps | Purpose |
|---|---|---|---:|---|---|
| `your_original` | Original six | 6 minutes / 40 seconds | 35 | 1536 / 8192 | Your submitted configuration, preserved byte for byte |
| `teammate_exp8` | Original tools plus graph/analyzer | 5 minutes / 30 seconds | 100 | 4096 / 12288 | Teammate's best supplied local configuration, unchanged |
| `workflow_only` | Six | 6 minutes / 40 seconds | 35 | 1536 / 8192 | Prompt-only comparison with your original |
| `candidate_low_thinking` | Six | 5 minutes / 30 seconds | 100 | 1536 / 12288 | Thinking-budget ablation |
| `candidate` | Six | 5 minutes / 30 seconds | 100 | 4096 / 12288 | Proposed combined candidate |

Default `ARMS = ['teammate_exp8', 'candidate']` compares whole configurations. It does not isolate one causal effect. To isolate the prompt, use `['your_original', 'workflow_only']`. To isolate thinking budget, use `['candidate_low_thinking', 'candidate']`. These optional comparisons cost additional inference time.

The candidate is not known to outperform either supplied agent. Auto-export selects the highest resolved count among eligible complete arms in the CURRENT run; first arm wins ties. Candidate-only mode cannot establish improvement. Screening selection is provisional. Freeze the finalist and run a fresh paired comparison on `STAGE='holdout'`; repeated runs use a new `REPEAT_INDEX`. No fixed generation seed or deterministic model output is promised.

## GPU and runtime

GPU inference is required for generation/evaluation in the supplied notebook. No LoRA training or fine-tuning is needed. The optional `RUN_GPU=False` mode checks structure only and produces no scored submission. CPU packaging/checking is possible independently of GPU generation.

Do not interpret local mean evaluation duration as competition generation/setup time: local duration includes patch grading. A five-minute task ceiling does not guarantee the aggregate competition limit after setup. The notebook records task caps without inventing a hidden-task count. Full-public evaluation can exceed a notebook session; use checkpoints and resume. The session guard stops before a new task after 600 evaluation minutes, so one final task can extend past that threshold. It is an operational guard, not a Kaggle budget guarantee.

The notebook checks the exact runtime package versions recorded in the supplied runs before loading the reviewed local verifier. If a different official wheelhouse is installed, it stops for compatibility review. It does not silently patch a changed harness.

## Resume and outputs

Each task saves its patch, harness result, verifier output, trace-derived check evidence and metrics. To resume, attach the downloaded results archive as an input; set `RESUME_FROM` to the extracted run root, retaining label, stage, repeat index and all inputs. A changed agent, helper, task cohort, model identity or dependency plan invalidates resume. Completed failed tasks are retained too. Use a new experiment label after editing code or prompts.

The results archive contains the reproduction bundle, per-arm results, `all_task_metrics.csv`, `METRICS.md`, `RUN_LOG.txt`, `comparisons.json`, `selection.json` and evaluated submission archives. On interruption, the archive is partial; end-of-run comparisons/metrics may not exist yet, but per-arm checkpoint reports do. Forced process termination cannot execute Python cleanup.

Only evaluated agent files enter the generated `submission.zip`. Do NOT submit this whole experiment package or a data ZIP. The notebook never uploads a competition submission automatically.

## Evaluation limitations

The supplied teammate repair is reused for post-agent local verification only. It does not change agent execution, grading assertions or resolved labels, and is not packaged into the submitted agent. It supplies `dirty-equals`, `inline-snapshot`, real HTTPBin fixtures and checkout-first imports. Known Rich lexer/rendering mismatches remain diagnostic limitations; check reference-patch behavior before attributing them to an agent. The repair is not demonstrated to be identical to the hidden Kaggle environment.

Task-specific hidden expected strings and reference patches were not incorporated into the candidate prompt. The original 24-task cohort informed development; improvement there does not establish generalization. No fresh model inference, official SDK validation or measured score has been performed while producing this package.

## Source provenance

`your_original` comes from your supplied `submission.zip`. `teammate_exp8`, `screening_v1.json`, `verification_environment.py`, and the pinned verification wheel bundle come from your teammate's supplied Experiment 8 archive. `experiment_tools.py` is adapted from that archive with broader session-timeout detection. `pipeline.py`, the candidate prompt and notebook orchestration are new. The original archives and notebook have not been overwritten.

`VALIDATION.txt` records checks performed before delivery. Those are CPU and simulated orchestration checks, not measured agent accuracy or official harness certification.
