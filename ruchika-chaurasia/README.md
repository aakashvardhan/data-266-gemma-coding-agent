# Ruchika Chaurasia: Gemma 4 Developer Agent experiments (graph retrieval and agent structure)

Kaggle competition: [Google - The Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent). Build a Gemma 4 agent that reads a real repository and an issue, then writes a patch that passes the repository's hidden tests. Score = share of hidden issues resolved.

- Final Kaggle deadline: **December 2, 2026**
- Model: `gemma-4-31b-it-qat-w4a16-ct` (no LoRA)
- My area: graph-assisted retrieval and agent structure. These are my experiments **exp1 to exp6** (labelled **Exp10 to Exp15** in the team report; the Drive folder uses exp-1 to exp-6).

## Results

All runs use the frozen 24-task `screening_v1` set (12 FastAPI, 8 Rich, 3 Requests, 1 HTTPX), the improved local verifier, a 5-minute task budget and one generation per arm. A difference of one or two tasks is noise (the same agent scored 13/24 twice).

| Folder | Report label | Change | Candidate resolved / timeouts | Control slot |
| --- | --- | --- | --- | --- |
| `exp1_graph_first/` | Exp10 | Graph-first prompt, analyzer sub-agent kept | 13/24, 10 | Exp8 agent: 14/24, 12 |
| `exp2_fast_loop/` | Exp11a, 11b | Fast-loop prompt (two arms) | 11/24, 12 | arm B: 12/24, 9 |
| `exp3_investigators_then_fixer/` | Exp12a, 12b | Parallel investigators vs sequential investigator, then fixer | 10/24, 10 | arm B: 13/24, 11 |
| `exp4_lean_agent_vs_pipeline/` | Exp13a, 13b | Single lean agent vs three-stage pipeline | 13/24, 11 | arm P: 10/24, 16 |
| `exp5_speed_cap/` | Exp14a, 14b | Thinking 1024, output 4096 vs unchanged | 13/24, 7 | arm S: 13/24, 9 |
| `exp6_graph_search_call/` | Exp15 | S-fast plus one graph-search call | 12/24, 10 | none (single arm) |

## Kaggle submissions

- `exp5_speed_cap/agent_configs/candidate/` (Exp14a): submitted Nov 30. Score: [PENDING].
- `exp1_graph_first/agent_configs/candidate/` (Exp10): planned for Dec 1. Score: [PENDING].

## What the experiments showed

- Time to the first source edit decided the outcome: median 74 s on solved tasks against 173 s on unsolved ones.
- Prompt instructions about tool use were mostly ignored (graph-first prompt: graph tools used on 1 of 24 tasks against 5 of 24 for the control).
- Adding stages or parallel agents delayed the first edit and lowered the score.
- The graph search tool needs an exact dotted symbol name; 6 of 16 calls in exp3 returned nothing.

## Folder layout

```
ruchika-chaurasia/
├── README.md
└── kaggle_experiment/
    └── expN_<name>/
        ├── experiment_N.ipynb      prepared Kaggle notebook
        ├── expN_run_output.ipynb   executed copy with outputs
        ├── agent_configs/          candidate/ and control_slot/ (agent.yaml, eval_config.yaml, configs/, prompts/)
        ├── results/                summary.json, task_metrics.csv, comparison and run config files, run.log
        └── README.md               what changed, result, notes
```

Internal labels: the run files still use the helper labels `exp3` (the control slot, e.g. `control_exp3/`, `comparison_with_exp3.json`), `exp8` and `exp11` (the exp1 notebook). They refer to the experiments in the table above.
