# Gemma 4 Developer Agent: Graph Retrieval Experiments (Architecture 1 and Architecture 2)

**Author:** Disha Rawat **Project:** 266 Project · Gemma 4 Developer Agent (Kaggle competition) **Scope:** two ways of adding code-graph retrieval to the team agent, each tested against a fresh run of that agent **Data as of:** November 30, 2026

**What I did:** graph-assisted retrieval was my assigned part of the project. I ran both architectures on Kaggle, collected their results and wrote up what they show. The designs, notebooks and trace analysis were prepared with help from an AI assistant (Claude). Both architectures are built on the team's Exp 8 agent (Kaggle score 0.15). I did not create that agent, so only the retrieval changes described here are my contribution.

**Names used:** "Architecture 1" and "Architecture 2" are the labels in this README. On Kaggle, Architecture 1 appears as "experiment 12" (`experiment_12.ipynb`), which is unrelated to Ruchika's Exp 12. Architecture 2 appears as "graph_arch_A" (`graph_architecture_A.ipynb`).

**Evidence used:** the two Kaggle notebooks, the results archive each one produced (one trace per task plus summary tables), the team's Exp 8 traces from November 23, and the public GitHub pull requests behind each task. Every number below comes from these files.

---

## Contents

1. Key results
2. Inputs and setup
3. Agent design and model
4. Test design and measures
5. Results at a glance
6. The two architectures in detail
7. Issues and their status
8. Charts
9. Caveats and what to try next
10. File list

---

## 1 Key results

- **Starting point: the agent wastes its time looking in the wrong places.** In the team's Exp 8 traces, tasks that were solved made their first code change at about **74 s** (median), while failed tasks took about **203 s**. Half of the failures (**5 of 10**) changed the wrong files or missed some. The graph tools, which exist to find code quickly, were called **once across all 24 tasks**.
- **Architecture 1 (finder → fixer) pointed to the right code, but the waiting cost too much.** A separate graph finder ran on every task before the fixer could begin. It solved **9 / 24** against **11 / 24** for Exp 8 in the same notebook, and **10 tasks ended without any patch** (Exp 8: 1). The finder took a median of **153 s** of the 300 s budget.
- **Architecture 2 (locator as a tool) used the graph far more and hurt far less, but still did not win.** The fixer started immediately and called a graph locator as a tool. It solved **11 / 24** against **13 / 24** for Exp 8 in the same notebook, with **3** no-patch tasks instead of 10. The fixer chose to call the locator on **20 of 24** tasks.
- **Both graph steps found the right files.** In Architecture 1, the finder named the correct file on 5 of the 6 hard tasks (3 fully, 2 partly). In Architecture 2, whenever the fixer edited code after an answer that named files, it edited a file the locator had named on **14 of 15** tasks.
- **Neither model-based search stayed within its limit.** I asked the Architecture 1 finder for at most 4 searches and the Architecture 2 locator for at most 3. They used medians of **10.5** and **8**. Telling the model a limit in the prompt does not enforce it.
- **Main lesson:** graph retrieval gives good directions, but when the 31B model performs the search itself, each lookup takes 1.5–2.5 minutes of a 5-minute task. Retrieval only helps if it is both quick and always available.

---

## 2 Inputs and setup

### 2.1 Inputs

| Input | Contents | Role in my work |
| :---- | :---- | :---- |
| Competition data on Kaggle | 129 public tasks (`tasks.jsonl`), code snapshots, code graphs, embeddings, test-dependency wheels | Tasks to solve and the data behind the graph tools |
| Organizers' runtime wheelhouse | `swegemma`, `adk-submission`, model server | Running and scoring tasks the same way Kaggle does |
| Team Exp 8 package | Exp 8 agent, test notebook, frozen task list `screening_v1`, repaired test checker | Base agent and test harness for both architectures |
| Team Exp 8 traces (Nov 23) | Per-task traces and summary | Diagnosing the problem before designing anything |
| Gemma 4 31B (`qat-w4a16`, 4-bit) | Model weights hosted on Kaggle | The only model used |
| My two results archives | Traces, summary tables, graph measurements | All results in sections 5–8 |
| GitHub pull requests for each task | Files touched by the real fix | Checking whether the right files were edited |

### 2.2 The frozen task set

Both architectures ran on the team's fixed list `screening_v1`: the same 24 tasks, in the same order, for every run.

| Project | Public tasks | In `screening_v1` |
| :---- | :---- | :---- |
| FastAPI | 67 | 12 |
| Rich | 48 | 8 |
| Requests | 13 | 3 |
| HTTPX | 1 | 1 |
| **Total** | **129** | **24** |

**How to read these numbers:** 24 tasks is enough to see a large effect, such as 10 no-patch tasks against 1. It is too few to trust a 1–2 task gap, since the unchanged Exp 8 agent itself scored 11, 13 and 14 out of 24 on different runs.

### 2.3 Safeguards

No competition file was edited, filtered or removed.

1. **Only the retrieval design changed.** Architecture 1 added a finder plus one prompt section for the fixer. Architecture 2 swapped the fixer's direct graph tools and its unused helper for one `graph_locator_agent` tool, plus one prompt section. All other files matched Exp 8.
2. **Fresh baseline in the same session:** each notebook ran Exp 8 first and the new architecture second, on the same model server, so both saw the same conditions.
3. **Official validator:** both versions passed `validate_directory` before the GPUs were used.
4. **Config loading checked offline** against Google ADK 1.36.1, the version the harness uses.
5. **One-task trial first:** each notebook ran one quick task and stopped unless the graph step had actually run and answered. Architecture 2's first trial caught a real fault (section 6), which was fixed before the full run.
6. **File hashes:** each notebook refused to continue if an agent file did not match its stored SHA-256 hash.
7. **No peeking:** the agent never had access to the real fixes or hidden tests. I opened them only afterwards, to explain failures.

**SHA-256 hashes of the key files:**

| File | SHA-256 |
| :---- | :---- |
| `screening_v1.json` (task list, both) | `707956c45c77e85f46e66fe8568f99886342bffb6e5f5db3b298670f05227bf4` |
| Arch 1 `agent.yaml` | `42027345199909cc1d32ce927b8cdd2b0d5984d70864c9e5dae3b6586f51fec9` |
| Arch 1 `localizer.md` (finder prompt) | `a513ae7d4e01621104675f4657788bbfc418706519da7869722831840399355e` |
| Arch 1 `coder.md` (fixer prompt) | `b0386a871bd4f6fe9a67c9f95644af0a8c89bbd10507ef4f7a533b47d1c13294` |
| Arch 1 `task_metrics.csv` | `9ee1fa3d8c24dc7ffd6c5d5908fd53731700ec4e75ee06056a84255ffb8e3149` |
| Arch 2 `agent.yaml` | `771b30e4c3f383c3e2be6144bf1fa9647f11eef0a8b2e14e9a36bf111ea9cd41` |
| Arch 2 `prompts/graph_locator.md` | `547c4b1eeced7c87e530943ed43dc1c0ad53eb8d873f6997af552b7b04dde8c2` |
| Arch 2 `sub_agents/graph_locator.yaml` | `5223ffab60b11ed324c27e9578240a9d447845c46c88a073ea2747f86dd9937d` |
| Arch 2 `configs/locator_sampling.yaml` | `571a934e89911734927533f1d36cbcc7b8d493592febe63b217e911cf7ed4926` |
| Arch 2 `task_metrics.csv` | `5073ababdfc3f756239122883667ea13fee003802136d4dfe1f53009d2546e1c` |

### 2.4 Path of one task through a run

1. **Setup:** the task's code snapshot is copied into an isolated working folder (`/workspace`).
2. **Agent work:** Architecture 1 runs the finder, hands its note to the fixer, and the fixer edits and submits. Architecture 2 starts the fixer, which calls the locator, then edits and submits.
3. **Scoring:** the submitted patch is applied to a clean copy and the hidden tests decide whether the task is **resolved**.
4. **Recording:** the notebook writes one summary row and one trace per task, plus a graph table: number of graph calls, time spent in the graph step, files it named, and files the fixer changed.

### 2.5 Chart: tasks in the frozen set by project

Each `#` is one task.

```
FastAPI   ############  12
Rich      ########       8
Requests  ###            3
HTTPX     #              1
```

---

## 3 Agent design and model

### 3.1 The two designs

**Architecture 1: a graph finder runs first, then the fixer**

```
 Bug report + repository
            |
            v
   FINDER (graph tools + read_file only)
   semantic search -> follow callers -> short note
            |
            v
   FIXER (Exp 8 agent, reads the note)
   read -> edit -> test -> submit_patch
            |
            v
   hidden tests decide: resolved or not
```

**Architecture 2: the fixer leads and calls a graph locator as a tool**

```
 Bug report + repository
            |
            v
   FIXER (Exp 8 agent, no direct graph tools)
   step 1: call graph_locator_agent  ------>  LOCATOR (graph tools only)
                                      <------  MAIN file + up to 3 RELATED places
   read -> edit -> check RELATED -> submit_patch
            |
            v
   hidden tests decide: resolved or not
```

In Architecture 1, retrieval is a **separate stage** and the fixer must wait for it. In Architecture 2, retrieval is a **call the fixer makes**, so the fixer is already running and can carry on without an answer.

Each design is a small set of configuration files rather than code:

| File | Purpose |
| :---- | :---- |
| `agent.yaml` | model, tools, and how the agents connect (sequence in Arch 1, tool in Arch 2) |
| prompt files | instructions for the fixer and for the finder / locator |
| sampling files | output length and thinking budget per agent |
| `eval_config.yaml` | per-task limits: 5 minutes, 100 tool calls, 30 s per command |

**Graph tools:** `search_similar_code` (find code by meaning), `get_code_neighbors` (callers and callees of a function), `get_code_subgraph` (how several pieces connect). The fixer also has shell, read, edit, write, status and `submit_patch` tools.

### 3.2 Training and features

Nothing was trained. The graph and embedding files are supplied by the organizers and were used unchanged. All changes are to agent structure and prompts.

### 3.3 Model

- **Gemma 4 31B (4-bit)** in every agent of both architectures, the same model Exp 8 uses, so any difference comes from the design.
- **No LoRA adapters** were used.

---

## 4 Test design and measures

### 4.1 Comparisons

```
Exp 8 (run in notebook 1) ──> Architecture 1     same notebook, same 24 tasks
Exp 8 (run in notebook 2) ──> Architecture 2     same notebook, same 24 tasks
```

Each architecture is judged first against the Exp 8 run in **its own notebook**. The two notebooks used the same tasks, model and checker, so the architectures can also be compared with each other, keeping in mind that the two Exp 8 runs themselves differed (11 vs 13 solved).

### 4.2 Settings

| Setting | Exp 8 | Arch 1 finder | Arch 1 fixer | Arch 2 fixer | Arch 2 locator |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Model | 31B | 31B | 31B | 31B | 31B |
| Task time limit | 5 min | shared 5 min | shared 5 min | shared 5 min | shared 5 min |
| Tool calls per task | 100 | shared | shared | shared | shared |
| Command time limit | 30 s | 30 s | 30 s | 30 s | 30 s |
| Thinking budget | 4,096 | **1,024** | 4,096 | 4,096 | 4,096 |
| Max output tokens | 12,288 | **4,096** | 12,288 | 12,288 | **8,192** |
| Tools | all | **graph + read_file** | all | **no direct graph tools; locator tool added** | **graph only** |
| Prompt | Exp 8 | **new (max 4 calls)** | Exp 8 **+ finder's note** | Exp 8 **+ "call locator first"** | **new (max 3 calls)** |

Every agent sampled with temperature 0.2, top-p 0.95. **Bold** = differs from Exp 8. The Architecture 2 locator's output limit was lowered to 8,192 after the one-task trial (section 6).

### 4.3 Measures recorded per task

| Measure | Definition |
| :---- | :---- |
| **resolved** | hidden tests passed; the outcome that counts |
| **exit code** | result code from the hidden test run (legend below) |
| **no patch** | the agent left the code unchanged |
| **timed out** | the 5-minute limit stopped the agent |
| **duration** | agent time plus scoring time |
| **first edit** | seconds until the first successful change to a source file |
| **graph step used** | whether the finder or locator ran and how many graph calls it made |
| **graph step time** | seconds spent in the finder (Arch 1) or in each locator call (Arch 2) |
| **edited a named file** | whether the fixer changed a file the graph step pointed to |

**Exit code legend:** `0` all hidden tests passed · `1` at least one failed · `2` tests errored before running · `124` scoring hit its own time limit · `-1` no patch, so no tests ran.

### 4.4 How far the numbers can be compared

- Both notebooks used the team's repaired exp7 Phase-2 checker, so results line up with the team's other 24-task screening runs.
- Each arm ran once. Repeated Exp 8 runs have ranged from 11 to 14 out of 24, so a one- or two-task gap is within normal variation.
- Kaggle's leaderboard uses roughly 120 hidden tasks. A practice result on 24 tasks is only an early signal.

---

## 5 Results at a glance

### 5.1 Summary

|  | Exp 8 (notebook 1) | **Architecture 1** | Exp 8 (notebook 2) | **Architecture 2** |
| :---- | :---- | :---- | :---- | :---- |
| **Kaggle score** | 0.15 | [fill in, or "not submitted"] | 0.15 | [fill in, or "not submitted"] |
| Resolved | 11 / 24 | **9 / 24** | 13 / 24 | **11 / 24** |
| Gained / lost vs its Exp 8 | – | +2 / −4 | – | **+0 / −2** |
| No patch | 1 | **10** | 1 | **3** |
| Timed out | 10 | **18** | 7 | **12** |
| Average duration | 4.1 min | 5.0 min | 3.9 min | 4.4 min |
| Average tool calls | 24.1 | 21.2 | 22.9 | 25.4 |
| First edit, average | 124 s (22 tasks) | 194 s (10 tasks) | 125 s (21 tasks) | 160 s (20 tasks) |
| Graph step ran | – | 24 / 24 (always) | – | **20 / 24** (fixer's choice) |
| Graph step time, median | – | 153 s | – | **88 s** per call |
| Graph calls inside the step, median | – | 10.5 | – | 8 |

"–" = not applicable. Exp 8's Kaggle score (0.15) comes from the team's earlier submission.

### 5.2 Per-task outcomes

| Task         | Exp 8 (nb 1) | Arch 1  | Arch 1 exit | Exp 8 (nb 2) | Arch 2  | Arch 2 exit |
| :----------- | :----------- | :------ | :---------- | :----------- | :------ | :---------- |
| fastapi15661 | no           | no      | -1          | no           | no      | 2           |
| fastapi15588 | no           | no      | -1          | no           | no      | 1           |
| fastapi13920 | no           | no      | 1           | no           | no      | 1           |
| fastapi14786 | **yes**      | **yes** | 0           | **yes**      | **yes** | 0           |
| fastapi14463 | **yes**      | **yes** | 0           | **yes**      | **yes** | 0           |
| fastapi12942 | no           | no      | -1          | **yes**      | no      | 1           |
| fastapi14458 | **yes**      | no      | 1           | **yes**      | **yes** | 0           |
| fastapi14303 | **yes**      | no      | 1           | **yes**      | **yes** | 0           |
| fastapi14986 | no           | no      | -1          | no           | no      | 1           |
| fastapi14962 | no           | no      | -1          | no           | no      | -1          |
| fastapi14978 | no           | no      | -1          | no           | no      | 2           |
| fastapi14492 | **yes**      | no      | -1          | **yes**      | **yes** | 0           |
| rich4070     | no           | no      | -1          | no           | no      | 1           |
| rich4006     | no           | no      | 124         | no           | no      | 124         |
| rich3718     | **yes**      | **yes** | 0           | **yes**      | **yes** | 0           |
| rich3882     | **yes**      | **yes** | 0           | **yes**      | **yes** | 0           |
| rich3777     | no           | **yes** | 0           | no           | no      | -1          |
| rich3296     | no           | no      | 1           | no           | no      | 1           |
| rich3518     | **yes**      | **yes** | 0           | **yes**      | **yes** | 0           |
| rich3061     | no           | no      | -1          | no           | no      | -1          |
| requests7502 | **yes**      | **yes** | 0           | **yes**      | no      | 1           |
| requests7315 | **yes**      | no      | -1          | **yes**      | **yes** | 0           |
| requests7309 | **yes**      | **yes** | 0           | **yes**      | **yes** | 0           |
| httpx3672    | no           | **yes** | 0           | **yes**      | **yes** | 0           |

**Exit code totals:**

|  | 0 (passed) | 1 (failed) | 2 (errored) | 124 (scoring timeout) | -1 (no patch) |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Architecture 1 | 9 | 4 | 0 | 1 | 10 |
| Architecture 2 | 11 | 7 | 2 | 1 | 3 |

---

## 6 The two architectures in detail

### What the Exp 8 traces showed first

1. **Graph tools were ignored:** 1 graph call over 24 tasks, and the optional helper agent was never called.
2. **Early edits went with success:** median first edit about 74 s on solved tasks against about 203 s on failed ones.
3. **Wrong files:** comparing with the real GitHub fixes, 5 of the 10 failures touched the wrong files (fastapi13920, fastapi14978, fastapi15661) or only some of the needed ones (fastapi14962, rich4070).
4. **A** `/tmp` **conflict:** the prompt sends scratch scripts to `/tmp`, yet `write_file` rejects any path outside `/workspace`. Writes were refused in 5 tasks, and 15 tasks left scratch scripts in the project.

Points 1–3 motivated both architectures: use the graph so the agent reaches the right file sooner.

### Architecture 1: a graph finder before the fixer

**Problem:** the agent spent a long time exploring, often settled on the wrong file, and never chose the graph tools itself. Earlier team attempts had only *encouraged* graph use in the prompt, with little effect.

**Change:** graph search became a **compulsory first stage**:

1. **Finder (new agent):** sees only the three graph tools and `read_file`, asked for at most 4 calls, thinking budget 1,024. It writes a short note with the main file and function, up to 3 related places, the evidence, and a confidence level.
2. **Fixer:** the Exp 8 agent with one extra prompt section that displays the finder's note and says to start there, or to ignore it if it looks wrong.

The two agents run in order inside a `SequentialAgent`, and the note is handed over through ADK's `output_key`.

**Outcome:**

- **9 / 24** solved against 11 / 24. Gained httpx3672 and rich3777; lost fastapi14303, fastapi14458, fastapi14492 and requests7315.
- The finder used a median of **153 s**, and at least 260 s on 5 tasks, leaving the fixer very little time. Timeouts rose from 10 to 18 and no-patch tasks from 1 to **10**.
- The 4-call limit was respected on only 1 task; the median was **10.5** calls, the highest 37.
- **The finder's directions were good.** On the six tasks where Exp 8 had chosen wrong or incomplete files:

| Task         | Exp 8 changed                        | Real fix changed                         | Finder named                                 | Assessment                                   |
| :----------- | :----------------------------------- | :--------------------------------------- | :------------------------------------------- | :------------------------------------------- |
| fastapi13920 | `_compat/shared.py`                  | `dependencies/utils.py`                  | `_compat/shared.py`, `dependencies/utils.py` | correct file included; fixer chose the other |
| fastapi14962 | `_compat/v2.py`                      | `_compat/v2.py`, `routing.py`            | **both**                                     | correct                                      |
| rich3061     | nothing (scratch file only)          | `rich/text.py`                           | `rich/text.py`                               | correct                                      |
| fastapi14978 | `params.py`, `dependencies/utils.py` | `applications.py`, `routing.py`          | `routing.py`                                 | partly correct                               |
| rich4070     | 2 of 9 files                         | 9 files                                  | 2 different files of the 9                   | partly correct                               |
| fastapi15661 | `scripts/release.py`                 | `scripts/prepare_release.py` + workflows | `release.py` and others                      | wrong                                        |

- In all **11** tasks where the fixer changed code, it changed a file the finder had named.

**Takeaway:** the graph knows where the bug lives, but making the fixer wait for a model-driven finder costs too much time. That led to Architecture 2.

### Architecture 2: the graph locator as a tool

**Problem:** in Architecture 1 the fixer sat idle for a median of 153 s, which produced 10 no-patch tasks.

**Change:** the Exp 8 agent stays in control, and graph retrieval becomes **a tool it calls**:

1. **Locator (new agent, attached with ADK's** `agent_tool`**):** graph tools only, with no file reading, editing or commands. It may make at most 3 calls with 5 results per search, and answers in up to 12 lines: MAIN location, up to 3 RELATED places, confidence.
2. **Fixer:** the Exp 8 agent, with its direct graph tools and unused helper replaced by the locator. One added prompt section tells it to call the locator once as its first step, start from MAIN, check RELATED before submitting, and continue alone if the answer looks wrong.

Thinking budget, model and task limits are unchanged from Exp 8.

**Fault found in the one-task trial:** on the first attempt the locator made about 8 searches. The returned code filled roughly 20,500 tokens, and with 12,288 reserved for output the request exceeded the model's 32,768-token window, so the locator crashed without answering. The fix kept thinking at 4,096 but lowered the locator's output limit to 8,192, cut each search to 5 results and set a 3-call limit. The second trial passed and the full run followed.

**Outcome:**

- **11 / 24** solved against 13 / 24 in the same notebook. No tasks gained; fastapi12942 and requests7502 lost.
- **The fixer used the graph on 20 of 24 tasks.** That is far more than any earlier graph attempt in the team.
- **The locator answered on 18 of 20 calls.** The other 2 (fastapi14962, requests7315) overflowed the context window again.
- **Its directions were followed:** on 14 of 15 tasks where the fixer edited code after an answer that named files, the edit landed in a file the locator named. The one exception, fastapi12942, ended with only a scratch script.
- **Each call was expensive:** median **88 s** (range 36–177 s), with a median of **8** graph calls despite the 3-call limit. The first edit moved from 125 s to 160 s on average, and timeouts went from 7 to 12.
- **Better than Architecture 1:** no-patch tasks fell from 10 to 3, timeouts from 18 to 12, and solved tasks rose from 9 to 11.

**Takeaway:** keeping the fixer in charge fixed most of Architecture 1's time loss, and the agent readily used the graph. But each locator call still costs almost a third of the budget, and the locator mostly confirmed files the fixer would have found anyway, so the score did not rise.

---

## 7 Issues and their status

| Issue                                            | Evidence                                                   | Response                                        | Status                                                                                                                                  |
| :----------------------------------------------- | :--------------------------------------------------------- | :---------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------- |
| Graph tools not used                             | Exp 8: 1 graph call in 24 tasks                            | Arch 1: compulsory finder; Arch 2: locator tool | **Solved** (Arch 1: 24/24; Arch 2: 20/24)                                                                                               |
| Wrong or incomplete files                        | Exp 8: 5 of 10 failures                                    | Both graph steps                                | **Directions improved** (Arch 1: 5 of 6 hard tasks right or partly right; Arch 2: 14 of 15 edits on named files); score did not improve |
| Graph step too slow                              | Arch 1: 153 s median; Arch 2: 88 s per call                | Arch 2 removed the waiting stage                | **Reduced, not solved**                                                                                                                 |
| Prompt call limits ignored                       | Arch 1: 10.5 calls vs limit 4; Arch 2: 8 vs limit 3        | –                                               | **Open:** needs a limit the model cannot override                                                                                       |
| Locator context overflow                         | Arch 2 trial crash; 2 of 20 calls in the full run          | Smaller output limit, 5 results per search      | **Mostly fixed**                                                                                                                        |
| Fixer picks the wrong one of several named files | fastapi13920 (Arch 1)                                      | –                                               | Open                                                                                                                                    |
| `/tmp` conflict and scratch files in patches     | Exp 8: 15 tasks; Arch 1: 3 scratch-only patches; Arch 2: 1 | –                                               | Open; Kanika's cleanup rules cover it                                                                                                   |

---

## 8 Charts

### 8.1 Tasks resolved

Each `#` is one task.

```
Notebook 1   Exp 8            ###########     11
             Architecture 1   #########        9

Notebook 2   Exp 8            #############   13
             Architecture 2   ###########     11
```

Each architecture should be read against the Exp 8 run directly above it.

### 8.2 Tasks with no patch

```
Notebook 1   Exp 8            #               1
             Architecture 1   ##########     10

Notebook 2   Exp 8            #               1
             Architecture 2   ###             3
```

### 8.3 Tasks where the graph was used

```
Exp 8            #                         1 of 24   (team traces, Nov 23)
Architecture 1   ########################  24 of 24  (always runs)
Architecture 2   ####################      20 of 24  (fixer's choice)
```

### 8.4 Time spent in the graph step (median)

Each `#` is about 10 seconds; the full budget is 300 s.

```
Architecture 1 finder         ###############   153 s  (fixer waits)
Architecture 2 locator call   #########          88 s  (fixer already running)
```

### 8.5 Graph calls requested vs made (median)

```
Arch 1   limit   ####         4
         made    ##########   10.5
Arch 2   limit   ###          3
         made    ########     8
```

---

## 9 Caveats and what to try next

### 9.1 Caveats

| Caveat | Effect on conclusions |
| :---- | :---- |
| 24 tasks per run | Gaps of 1–2 tasks are within run-to-run variation |
| One run per arm | Exp 8 alone scored 11 and 13 in these two notebooks |
| Each architecture changes structure, not one setting | Accuracy and time cost of the graph step cannot be separated |
| Arch 1 finder had a smaller thinking budget than Arch 2's locator | The two graph steps are not identical apart from their position |
| The Arch 2 locator's own steps are measured from its tool call | Its time includes waiting for the model server |
| Arch 1 "right file" check covers 6 tasks | It shows a pattern, not a precise accuracy figure |
| Kaggle scores [fill in, or delete this row if submitted] | Practice results are the only evidence without them |

### 9.2 Next experiments (not done)

1. **Graph lookup without the model:** a skill script that ranks likely files from the graph in a few seconds and hands the list to the fixer, combining Architecture 1's guaranteed use with Architecture 2's low waiting time.
2. **A hard call limit:** if the model-based locator is kept, enforce its call count in configuration instead of the prompt.
3. **Ranked answers:** have the graph step order its files with a reason for each, so the fixer does not pick the wrong one (fastapi13920).
4. **Fix the** `/tmp` **conflict** in the shared prompt, building on Kanika's cleanup rules.
5. **Repeat the best version** on all 129 public tasks and check the 12-hour time limit before any final submission.

---

## 10 File list

| Item                          | File                                                                                                              |
| :---------------------------- | :---------------------------------------------------------------------------------------------------------------- |
| Architecture 1 notebook       | `experiment_12.ipynb`                                                                                             |
| Architecture 1 results        | `experiment_12_results.tar.gz`, `task_metrics.csv`, `comparison_with_exp8.json`, `graph_localization_metrics.csv` |
| Architecture 1 agent files    | `experiment_12_ds` (Kaggle dataset)                                                                               |
| Architecture 2 notebook       | `graph_architecture_A.ipynb`                                                                                      |
| Architecture 2 results        | `graph_arch_A_results.tar.gz`, `task_metrics.csv`, `comparison_with_exp8.json`, `graph_localization_metrics.csv`  |
| Architecture 2 agent files    | `submission.zip`                                                                                                  |
| Exp 8 trace analysis          | `exp8_trace_stats.csv`, `exp8_localization_check.csv`                                                             |
| Real fixes for the file check | GitHub pull requests: FastAPI 13920, 14962, 14978, 15661; Rich 3061, 4070                                         |
| Base agent                    | Team Exp 8 package                                                                                                |
| Kaggle scores                 | Kaggle Submissions page                                                                                           |
