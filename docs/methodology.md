# Methodology and limitations

The reports in `reports/` were written during the competition and stay as they were. This page collects what a reader needs across them: which sample belongs to which number, how uncertainty is computed, what the study cannot show, and a few clarifications to the original wording.

## Research questions

| | Question | Design | Report |
|---|---|---|---|
| C1 | Do the harness's code-graph tools reach the code to fix? | Offline, static retrieval policies on the public tasks, against a BM25 baseline | [`c1_results.md`](../reports/c1_results.md), [`harness_0_2_11_recheck.md`](../reports/harness_0_2_11_recheck.md) |
| C2 | Does a small localisation skill help, and does the agent use it? | Offline ranking on the same tasks; pilot runs with an agent | [`c2_results.md`](../reports/c2_results.md) |
| C3 | How often do runs fail because the context window overflows, and what does a smaller output limit change? | Two agent configurations on the same tasks, 320 GPU runs | [`c3_results.md`](../reports/c3_results.md) |
| Post hoc | What else is in the C3 run table? | Exploratory reanalysis after the competition | [`post_competition_analysis.md`](../reports/post_competition_analysis.md) |

## Which n belongs to which number

```
129 public tasks
├─ C1, C2 ─ 120 with a function or class to find in the base code
│           └─ 115 of them with at least one such symbol in the code graph    → every retrieval rate
└─ C3 ───── 125 that change an existing code file, in a random order
            ├─ 5 pilot tasks (informed the design, not analysed)
            └─ 120 main tasks × 2 arms = 240 runs                             → overflow, patches, time
               ├─ 80 judgeable                                                → resolved rates
               ├─ 40 not judgeable (test dependencies missing)
               └─ 40 repeated once × 2 arms = 80 runs (24 judgeable)          → run-to-run variation
```

- The two samples of 120 tasks are defined differently. Do not read them as one set.
- The 40 repeated tasks are the first 40 of the main run (positions 6 to 45 of `colab/c3_tasks.txt`). The 40 tasks that are not judgeable are a different set; 16 tasks belong to both.
- 240 + 80 = 320 runs. The unit of analysis is the task, so n is 120, 80, 40 or 24, never 320.

## Definitions

- **Gold symbol:** the innermost function or class that encloses a changed line of the reference patch in the base code (`analysis/gold_core.py`). Gold is where the reference fix was made. A different correct fix could be elsewhere.
- **Hit@k:** at least one gold symbol that is part of the code graph is among the first k candidates. Gold symbols missing from the graph do not count, for BM25 either.
- **Resolved:** the harness's own verification passed in our sandbox.
- **Judgeable:** no missing test dependency is known to block the task's verification. It does not mean that a passing patch is known to be within reach.

`results/README.md` describes every column of the public tables.

## Statistics

- **Intervals:** 95% percentile intervals from a bootstrap that resamples tasks, 10,000 draws, seed 0. In paired comparisons both arms of a task are drawn together.
- **Paired binary outcomes:** exact two-sided McNemar test on the tasks where the arms differ.
- **Run-to-run variation:** the share of tasks whose outcome differs between two single runs. Repeated runs are never added to the main sample. For 0 of 40 changes the bootstrap interval has no width; an exact binomial interval reaches 8.8%.
- **No correction for multiple comparisons.** The C3 design (tasks, arms, pairing) was fixed before the main run. The judgeable subset, the project breakdown, the split by overflow and the repetition analysis came later.

## Limitations

**What was measured**

- Four public Python projects. fastapi and rich supply 88% of the C3 tasks. The competition scored private repositories.
- One model family, one quantized checkpoint and one GPU (A100), with 100 tool calls and 30 minutes per task. This is not the scoring setup. The overflow rate belongs to this budget, because the context fills up as a run goes on.
- C3 used `swegemma` 0.2.7. In a test with a mocked model, release 0.2.11 submitted the work in progress after an overflow. The experiment was not repeated on it, so the effect on resolved tasks is unknown.

**What the numbers support**

- The lower output limit removed the overflows in the main run and again in the repetition. Its effect on resolved tasks is not distinguishable from zero: +6.2 points, interval from −1.3 to +13.8, n = 80.
- With 80 tasks the study was too small for a difference of that size. If the observed rates were the true ones, a new study would need about 240 judgeable tasks for 80% power. That figure rests on nine discordant tasks and is itself uncertain ([planning calculation](../reports/post_competition_analysis.md#what-this-means-for-the-resolved-comparison)).
- The retrieval comparison concerns static policies. The tools search the whole graph, while BM25 ranks only code outside tests and docs, so it compares the tools as shipped, not ranking methods on one corpus.
- The excluded tasks are not a random part of the sample. They come from fastapi and requests only. We did not check whether the competition's scoring environment lacks the same dependencies.

**What cannot be checked from this repository**

- The agent runs, traces and patches. They contain competition material and are not published.
- The retrieval counts. They need the competition's snapshots, and the Kaggle notebook recomputes them.

## Clarifications to the original reports

A post-competition audit recomputed every number in the reports that the public tables support, without a discrepancy. It also found places where the wording says more than the evidence, or leaves something out:

| Report | Wording | Clarification |
|---|---|---|
| `c3_results.md`, title of `paper/fig1_max_prompt.png` | no `out8k` prompt came near the new ceiling | The largest recorded one was 20,859 tokens, 3,717 below the ceiling (main run only; prompts of the repetition are not in the public table). The same report mentions a single step that added 5,492 tokens, so an overflow remains possible |
| `c3_results.md` | a static check flags exactly the 40 excluded tasks | One rule of that check was fitted to these tasks. It documents the cause; it is not an independent validation |
| `c2_results.md` | the agent called the skill in 0 of 8 runs | The published script also adds a prompt sentence that asks for the skill first (`SKILL_LINE` in `colab/c3_run.py`). Whether all 8 runs had that sentence is not recorded. 7 of the 8 are confirmed from traces, 1 from the run log |
| `c2_results.md` | the 0.2.11 tools reach 30–48% at k = 50 | Whole-issue `search_similar_code` reaches 55.7%. At the same k = 50 the skill reaches 77.4% |
| `harness_0_2_11_recheck.md` | the pilot used compaction interval 15 | The published `colab/c3_run.py` uses 5 in every arm, so it does not reproduce the pilot. The pilot's overflow count (4 of 10) is not comparable with the main run |
| `c1_results.md`, notebook | BM25 at k = 50: 83, 85 or 86 of 115 | Three corpora: all code outside tests and docs (83), library packages only (85), and the graph's own node texts (86). The skill's separate implementation reaches 89 |
| `c3_results.md` | 30 minutes is half the official 60 | 60 minutes is the default in the harness guide. The organisers' sample submission sets 1 minute, and the final main-track submission used 5 |
| all reports | paths under `work/` and `data/raw/` | Local files of the author. They are not published |
