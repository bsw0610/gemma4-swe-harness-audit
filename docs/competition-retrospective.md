# Competition retrospective

This document covers the author's entry in the main track of the [Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent) competition. The harness audit in the rest of this repository was written for the separate paper track. [Section 8](#8-relationship-to-the-harness-audit) says how the two relate.

**How to read the evidence.** Every fact below comes from one of three places, marked in brackets:

- **[K]** Kaggle's own pages: overview, final leaderboard, submission list and submission details. Read between 2026-12-05 and 2026-12-25.
- **[A]** The two final submission archives, downloaded from Kaggle on 2026-12-08 and compared byte by byte. They are not in this repository.
- **[R]** A file in this repository.

Statements marked *Interpretation* are retrospective readings, not design notes written during the competition. Reasons that were not recorded are not reconstructed.

## 1. Competition overview

- **Host and period:** Google DeepMind, on Kaggle, 2026-09-23 to 2026-12-02. [K]
- **Task:** post-train and configure a Gemma 4 model as an autonomous agent that fixes software issues in code repositories. A submission is an archive with prompts, configuration and, optionally, custom tools, skills and LoRA adapters. [K]
- **Score:** each patch is applied to its repository and the issue's validation tests are run. The score is the share of patched repositories that pass. [K]
- **Limits:** 12 hours for all tasks. The scored tasks are hidden. [K]

## 2. Final leaderboard result

| | |
|---|---|
| Rank | 16th of 7,139 teams (top 0.22%) [K] |
| Medal | Competition Gold, awarded 2026-12-03 [K] |
| Team | one person, 8 submissions [K] |
| Final score | 0.20 on the private leaderboard, which uses about 50% of the test data [K] |

The page first showed 17th of 7,142 teams (read 2026-12-05). The final standings, read 2026-12-25, show 16th of 7,139. The score did not change. [K]

Displayed scores are rounded to two decimals. On the final leaderboard ranks 1 to 3 show 0.22 and ranks 4 to 25 all show 0.20. [K] Small score differences therefore separate many teams.

## 3. Final submission architecture

The final submission is a configuration of the organisers' harness. It contains no program code: three YAML files and two Markdown prompts, 5,092 bytes unpacked. [A]

| Part | Content [A] |
|---|---|
| Model | `gemma-4-31b-it-qat-w4a16-ct`, a quantized Gemma 4 31B model |
| Agent | one agent, no sub-agents |
| Tools | the harness's own nine: `run_command`, `read_file`, `edit_file`, `write_file`, `get_status`, `submit_patch`, `get_code_neighbors`, `search_similar_code`, `get_code_subgraph` |
| Adapters, skills, custom tools | none |
| Prompts | one system prompt. A second prompt file, for a code-analysis sub-agent, is in the archive but `agent.yaml` does not refer to it |

The archive follows the structure of the organisers' sample submission. Whether the wording of its system prompt differs from the sample was not checked, so this document makes no claim about prompt changes. The prompt text is not published here because it may be competition material.

## 4. Configuration and execution budgets

| Setting | Harness default | Organisers' sample submission | Final submission [A] |
|---|---|---|---|
| LoRA adapter | | included [R] | none |
| Sub-agent | | `code_analyzer` [R] | none |
| `max_output_tokens` | 16,384 [R] | 16,384 [R] | 8,192 |
| Time per task | 60 minutes [K] | 1 minute [K] | 5 minutes |
| Tool calls per task | 100 [K] | 10 [K] | 100 |
| Turns per task | 500 [K] | 50 [K] | 500 |
| Timeout per command | 300 seconds [K] | not recorded | 300 seconds |

Values marked [R] are in `colab/c3_run.py` and `reports/harness_0_2_11_recheck.md`. Those marked [K] are from the budget table of the harness guide.

*Interpretation.* The documented differences from the sample fall into two groups. The agent became simpler: one model without adapters or delegation. The budgets became larger than the sample's. Tool calls, turns and the command timeout equal the harness defaults, while the time per task is far below the default of 60 minutes. The smaller output limit leaves more of the 32,768-token window for the conversation: a prompt may grow to 24,576 tokens instead of 16,384 before the server rejects the request. These are properties of the configuration. No submission isolates any of them, so the leaderboard does not show which of them mattered.

## 5. Submission history

All eight submissions, oldest first. The descriptions are the ones entered on Kaggle. [K]

| # | Description on Kaggle | Private | Public | Final pick |
|---|---|---|---|---|
| 1 | Sample agent without LoRA or sub-agent, max_output_tokens 8192, 5 min per task | 0.13 | 0.15 | yes |
| 2 | Same agent as first submission, 8 min per task | not scored (Notebook Timeout) | not scored | |
| 3 | Same 5-min agent as first submission (replicate for noise estimate) | **0.20** | 0.17 | yes |
| 4 | LoRA r16 step30 (self-trajectory SFT), 4.5 min per task, sha e924d557, draw 1/5 | 0.17 | 0.13 | |
| 5 | the same, draw 2/5 | 0.13 | 0.15 | |
| 6 | the same, draw 3/5 | 0.13 | 0.13 | |
| 7 | the same, draw 4/5 | 0.12 | 0.10 | |
| 8 | the same, draw 5/5 | 0.13 | 0.12 | |

The final score of a team is the higher private score of its two picks. Here that is submission 3.

## 6. LoRA experiments

- One adapter was submitted: rank 16, taken at training step 30, fine-tuned on trajectories of the agent itself ("self-trajectory SFT"). [K]
- It was submitted five times with a budget of 4.5 minutes per task. The descriptions give the same file hash prefix and mark the five as draws of one agent. [K] The five archives themselves were not compared.
- Private scores ranged from 0.12 to 0.17 and public scores from 0.10 to 0.15. None of the five was selected as a final pick. [K]
- Training data, training code and the adapter are not in this repository.

What this does and does not say:

- The mean private score of the five draws is 0.136. The two submissions without the adapter average 0.165, with 0.13 and 0.20.
- The ranges overlap, there are only two submissions on one side, and the time budget differs (4.5 against 5 minutes). This is not a controlled comparison.
- It describes one adapter. It is not evidence about LoRA fine-tuning for this task in general.

## 7. Submission score variability

Submissions 1 and 3 are the same file. The two archives downloaded from Kaggle have the same size (3,180 bytes) and the same digest [A]:

```
0f1c036ea66bfd777e363e25c2b9071cd1b8fde67b94846a7367126b3bf51510
```

Their scores differ [K]:

| | Private | Public |
|---|---|---|
| Submission 1 | 0.13 | 0.15 |
| Submission 3, byte-identical | 0.20 | 0.17 |
| Difference | 0.07 | 0.02 |

- **The final score is one draw.** Taking the higher of two scores tends to overestimate what a configuration achieves on average. 0.20 is the result that counted, not an estimate of the expected score. The mean of the two private scores is 0.165.
- **The cause was not isolated.** The model samples its output, and a run under a time limit can also depend on the load of the machine. The submission pages show no per-task results, so the change cannot be traced to particular tasks.
- **One unexplained detail.** Kaggle's page displays 82 KiB and 78 KiB as the sizes of the two uploads, although both downloads are 3,180 bytes. The reason is not known.
- **The LoRA draws show a spread as well:** 0.12 to 0.17 over five submissions described as the same agent.

## 8. Relationship to the harness audit

| | Main track | Harness audit (paper track) |
|---|---|---|
| Question | How many hidden issues does the agent fix? | Which parts of the harness limit a small-model agent? |
| Data | hidden tasks, private repositories | 129 public tasks from fastapi, rich, requests and httpx |
| Hardware | Kaggle's scoring machines | one A100 in Colab |
| Time per task | 5 minutes (final picks) | 30 minutes |
| Tool calls per task | 100 (final picks) | 100 |
| Evidence | eight submissions, seven of them scored | 320 agent runs with paired tasks, and an offline retrieval study |

Both started from the organisers' sample agent without its adapter and sub-agent. For the main track this rests on the submission description, because the prompts were not compared. Both used `max_output_tokens` 8,192: the final submission, and the `out8k` arm of the audit. That is an overlap in configuration, not a causal link:

- No submission is documented with the original limit of 16,384, so the leaderboard contains no comparison of the two limits.
- In the audit, the lower limit removed the context overflows, but its effect on resolved tasks could not be told apart from zero.
- The audit does not explain the final rank, and the final rank does not validate the audit.

## 9. Evidence-backed lessons

| Lesson | Evidence |
|---|---|
| Submit one configuration twice before comparing two | A byte-identical archive scored 0.13 and 0.20 |
| A time budget is a hard constraint of the design | The 8-minute variant ended in a Notebook Timeout and got no score |
| Keep a simple configuration as a reference | The final score came from the configuration without an adapter. With the one adapter tried, five submissions scored 0.12 to 0.17; without it, two scored 0.13 and 0.20. That comparison was not controlled, and no submission is documented with a sub-agent or custom code |
| Look at failures as well as scores | In the audit, 26 of the 120 main runs with the default output limit ended in a context error, which a score alone does not show ([results](../reports/c3_results.md)) |
| Check that success is possible before measuring it | In the audit, the verification of 40 of 120 tasks was blocked in the sandbox |

## 10. Limitations and reproducibility

- **The result cannot be reproduced from this repository.** The submission archive is not included, the tasks are hidden, and the scores vary between identical submissions.
- **The evidence is what Kaggle displays.** Scores are rounded to two decimals. The number of hidden tasks behind a score is not stated in the sources used here, so no confidence interval is given.
- **Small numbers.** Seven scored submissions of two agents support descriptions, not tests.
- **Selection.** The rank rests on the better of two draws. Other teams' scores may vary in the same way, so ranks within a group of equal displayed scores should not be over-read.
- **Not recorded.** The comparison of the system prompt with the sample's, the reasons for individual settings, and per-task outcomes.
