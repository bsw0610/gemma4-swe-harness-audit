# What Actually Limits a Small-Model SWE Agent?

*An empirical audit of code retrieval, context management, and evaluation reliability in the Gemma 4 Developer Agent harness.*

## 日本語の要約

本リポジトリは、ソフトウェアの問題を直すAIについて、モデル本体ではなくモデルを取り巻くプログラムを調べ、確認できたことと確認できていないことを分けて記した調査の記録です。

課題あたり30分・公開プログラム4種の課題を用いる調査環境で、1回に出力できる長さの上限を半分にしたところ、一度に処理できる量を超えて終わった実行は120回中26回から120回中0回になりました。一方、120課題のうち40課題は調査環境にテスト用の部品がなく、修正が正しいか確認できませんでした。確認できた80課題のうち、解決したのは上限を半分にする前が29課題、後が34課題でしたが、偶然の差と区別できないため、解決が増えたとは言えません。

コード検索ツールの比較も扱っています。なお、本調査はKaggle大会「Gemma 4 Developer Agent」論文部門に提出したもので、金メダルを得たメイン部門（7,139チーム中16位・1人参加）とは課題も環境も異なる別個のものです。

## Overview

A software-engineering (SWE) agent is a language model that reads a bug report, searches a code repository and writes a fix. When such an agent fails, the model is an obvious suspect. This project looks at the software around the model instead: the tools that find code, the limits on its working memory, and the tests that decide whether a fix counts.

The subject is `swegemma`, the harness of Kaggle's [Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent) competition. The evidence is an offline retrieval study on 115 tasks and 320 agent runs with a 31B model.

<a id="main-track-result"></a>

## Competition result

**Competition Gold: 16th of 7,139 teams (top 0.22%), as a one-person team** in the competition's main track ([leaderboard](https://www.kaggle.com/competitions/gemma-4-developer-agent/leaderboard)).

The medal and the research are separate. The medal is for a submission to the main track. The audit below was written for the competition's paper track, on other tasks and other hardware, and it does not explain the leaderboard score. The [competition retrospective](docs/competition-retrospective.md) covers the submission.

## Key findings

1. **Queried with the issue text, the harness's code-search tools found less than a plain keyword search.** Among the first 50 candidates, a BM25 baseline had code that the reference fix changes in 72% of tasks, the best shipped tool in 56%, and the tools of release 0.2.7 in 2%.
2. **One setting ended about one run in five.** By default, half of the 32,768-token window is reserved for the model's next answer, which left too little room for the conversation. Halving this output limit removed all 26 context overflows in 120 runs and cut empty patches from 29 to 2.
3. **Fewer crashes did not demonstrably mean more fixes.** Resolved tasks went from 29 to 34 of 80. The interval for this difference includes zero, and two runs of the *same* configuration disagree about as often as the two configurations do.
4. **A third of the tasks could not be verified in our sandbox.** Missing test dependencies blocked 40 of 120 tasks, so resolved rates use the other 80. We did not check whether the competition's scoring environment has the same gap.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/paired_effects_dark.svg">
  <img src="assets/paired_effects_light.svg" width="100%" alt="Forest plot of paired differences between the lower and the default output limit. Context overflow falls by 21.7 points and empty patches by 22.5 points, with intervals well below zero. Timeouts, used-up tool budgets and resolved tasks rise slightly, with intervals that include zero.">
</picture>

*`base` allows 16,384 output tokens per step (the default), `out8k` allows 8,192. A task is judgeable if no missing test dependency blocks its verification.*

| Measurement | Result | Sample |
|---|---|---|
| BM25 baseline, hit@50 | 83 (72.2%) [63.5, 80.0] | 115 tasks |
| Harness 0.2.7 tools, hit@50 | 2 (1.7%) [0.0, 4.3] | the same 115 tasks |
| Harness 0.2.11 tools, hit@50 | 35 to 64 (30.4% to 55.7%), depending on the tool | the same 115 tasks |
| Context overflows, default → halved output limit | 26 → 0, −21.7 points [−29.2, −14.2] | 120 tasks, one run per arm |
| Empty patches | 29 → 2, −22.5 points [−30.0, −15.0] | 120 tasks, one run per arm |
| Resolved tasks | 29 → 34, +6.2 points [−1.3, +13.8], McNemar p = 0.18 | 80 judgeable tasks, one run per arm |
| Tasks that change between resolved and not resolved when the run is repeated | 4 (default), 3 (halved) | 24 judgeable tasks among the 40 repeated |
| Tasks blocked by missing test dependencies | 40 | 120 tasks |
| One byte-identical submission, scored twice (main track) | 0.13 and 0.20 | 2 submissions |

*Brackets are 95% task-bootstrap intervals. Hit@50: the first 50 candidates contain at least one function or class that the reference fix changes and that is part of the harness's code graph. McNemar: exact test on the tasks where the two configurations differ.*

## Quick reproduction

The statistics of the agent experiment can be recomputed on a laptop. This needs [uv](https://docs.astral.sh/uv/), but no GPU, Kaggle account or competition data.

```bash
git clone https://github.com/bsw0610/gemma4-swe-harness-audit
cd gemma4-swe-harness-audit
uv sync --frozen
uv run python scripts/reproduce_public.py
```

The script validates the published run table and writes `outputs/summary.md`, the result tables and the figures. It reanalyses published data. It does not rerun the agent, and it copies the retrieval counts from the reports.

The [Kaggle notebook](https://www.kaggle.com/code/bsw0610/what-limits-a-small-model-swe-agent-reproduction) recomputes the retrieval results from the competition files. [Reproducibility](docs/reproducibility.md) describes all levels, including what cannot be reproduced.

## Research questions and method

### C1. Do the harness's tools reach the code to fix?

The harness offers tools that walk a graph of the repository's functions. For 115 tasks, we seeded these tools from the issue text and checked whether their results contain a function or class that the reference fix changes. BM25, a standard keyword ranking, served as the baseline.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/retrieval_hits_dark.svg">
  <img src="assets/retrieval_hits_light.svg" width="100%" alt="Bar chart of the share of 115 tasks with a correct function or class among the first 10, 50 and 100 candidates. BM25 leads at every length with 44, 72 and 85 percent. The best result of a harness tool is 37, 56 and 73 percent, from the resolver with similarity search at 10 and from the whole-issue search at 50 and 100. The 0.2.7 tools stay at 2 percent.">
</picture>

- In release 0.2.7 the documented short-name lookup did not exist, so names from an issue text almost never matched. Release 0.2.11 added it.
- The tools search the whole graph, while BM25 ranks only code outside tests and docs. This compares the tools as shipped, not ranking methods on one corpus.
- This is a test of fixed queries, not of an agent. In the C3 runs below, the agent read a file that the reference fix changes in 113 and 111 of 120 runs, with a median of three tool calls to get there. These rates therefore do not show that retrieval caused failed fixes.

Reports: [C1](reports/c1_results.md), [re-check on 0.2.11](reports/harness_0_2_11_recheck.md).

### C2. Does a localisation skill help?

`skill/localize-code/` ranks a repository's functions and classes against the issue text. Offline, the default list of 15 contained a function or class that the reference fix changes and that is part of the code graph for 51.3% of the 115 tasks [42.6, 60.0], measured with the competition version of the script. In 8 pilot and pre-flight runs the agent never called it, so its effect on an agent is unknown. Report: [C2](reports/c2_results.md).

### C3. What does the output limit do?

The server rejects a request when the prompt plus `max_output_tokens` exceeds the 32,768-token window. The default of 16,384 leaves half of the window for the prompt. We ran the organisers' sample agent, without its adapter and sub-agent, on 120 tasks with 16,384 (`base`) and with 8,192 (`out8k`), and repeated 40 of the tasks a month later. Each run had a budget of 100 tool calls and 30 minutes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/outcome_counts_dark.svg">
  <img src="assets/outcome_counts_light.svg" width="100%" alt="Bar chart of outcomes in 120 runs per arm. With the default limit there are 26 context overflows, 29 empty patches, 1 timeout and 9 runs that used all tool calls. With the halved limit there are 0, 2, 4 and 12.">
</picture>

- **The operational effect is clear.** No run overflowed with the lower limit, in 120 main runs or in 40 repeated ones.
- **The effect on fixes is not.** Only 2 of the 7 tasks that `out8k` alone resolved had an overflow in the base run.
- **Single runs are noisy.** On the repeated tasks, two runs of the same configuration gave a different result about as often as one run of each configuration did.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/repeatability_dark.svg">
  <img src="assets/repeatability_light.svg" width="100%" alt="Dot plot of the share of repeated tasks whose outcome differs between two runs. On whether a task is resolved, repeated runs of one arm differ on 4 and 3 of 24 judgeable tasks, and the two arms differ on 3 and 6. On context overflow, base differs from itself on 12 of 40 tasks and out8k on none.">
</picture>

Reports: [C3](reports/c3_results.md) and an [exploratory post-competition analysis](reports/post_competition_analysis.md) by project, overflow, resource use and reliability. [Methodology](docs/methodology.md) defines the samples and terms.

## Competition solution

The final main-track submission is a small configuration of the harness: one Gemma 4 31B agent with nine built-in tools, no adapter, no sub-agent and no custom code. Compared with the organisers' sample it is simpler and has larger time and tool budgets.

- Five submissions with a LoRA adapter scored 0.12 to 0.17 on the private leaderboard and were not selected.
- The final archive was submitted twice. The two byte-identical files scored 0.13 and 0.20, and the higher one counts. Do not read the final score as the expected score of this configuration.

The [retrospective](docs/competition-retrospective.md) has the configuration, all eight submissions and the limits of this evidence.

## Reusable tools

The scripts need only the Python standard library.

| Tool | What it does | Tested with |
|---|---|---|
| [`localize.py`](skill/localize-code/scripts/localize.py) | Ranks the functions and classes of a Python repository against an issue text | unit tests, a replica of the harness sandbox |
| [`gold_core.py`](analysis/gold_core.py) | Maps the changed lines of a unified diff to the enclosing function or class, to score localisation by symbol | unit tests. Its competition version recovered 1,821 of 1,821 synthetic edits (`kaggle/gold_mutation/`) |
| [`trace_metrics.py`](analysis/trace_metrics.py) | Reports when an agent first mentioned, opened, displayed and edited the right file | hand-made traces; during the competition, traces from `swegemma` 0.2.7 |
| [`validate_data.py`](analysis/validate_data.py) | Checks a table of paired agent runs for duplicates, missing pairs and impossible values | unit tests |

```bash
# Rank a repository's functions and classes against an issue
python3 skill/localize-code/scripts/localize.py --root /path/to/repo "issue text"

# Measure one harness trace (tasks.jsonl is part of the competition data)
python3 analysis/trace_metrics.py trace_<id>.json <id> data/raw/tasks.jsonl
```

```python
import sys; sys.path.insert(0, "analysis")
from gold_core import parse_patch, attribute

hunks = parse_patch(patch)["pkg/mod.py"]
list(attribute(hunks, base_source))  # [(0, 'A.f', 'def', 3, 'replace')]: hunk, symbol, kind, line, block type
```

To use the skill in a submission, copy `skill/localize-code/` into its `skills/` folder and add `skills: [skills/localize-code]` to `agent.yaml`. The agent in our runs ignored it, so check your own traces.

The run table [`results/c3_run_rows.csv`](results/c3_run_rows.csv) can serve as a baseline for other agents on these tasks. Leave out the 40 tasks in [`results/c3_unjudgeable_tasks.csv`](results/c3_unjudgeable_tasks.csv) when you compare resolved rates, and note that `fastapi_14851` passes without any change.

## Limitations

- **320 runs are not 320 independent tasks.** They are 120 tasks in two arms, plus a repetition of 40 of them. Comparisons use n = 120, 80, 40 or 24.
- **The study was too small to settle the effect on fixes.** If the observed rates were the true ones, a new study would need about 240 judgeable tasks for an 80% chance of detecting the difference at the 5% level.
- **Four public Python projects.** fastapi and rich supply 88% of the C3 tasks. The competition scored private repositories.
- **One model and one setup.** The runs used a quantized 31B model on one A100, harness 0.2.7, 100 tool calls and 30 minutes per task. The overflow rate belongs to this budget, because the context fills up as a run goes on. Release 0.2.11 submits unfinished work when a run overflows. The experiment was not repeated on it.
- **Post hoc parts are exploratory.** The 80-task subset was defined after the runs, because the missing dependencies were found in their output.

More in [Methodology and limitations](docs/methodology.md#limitations).

## Author's role

In the main track, I decided to lower the output length limit and prepared the submitted configuration and prompt files following the host's sample structure. I chose to submit the same files again to observe score variation. Before private scores were released, I compared the public scores of that non-LoRA configuration with those of LoRA submissions and kept those two identical submissions as final picks.

In this separate audit, I made the initial design of the Colab agent experiment (C3) after discussing it with an AI coding agent. The agent wrote the code and ran the experiments. I reviewed the code and directed step-by-step revisions and redesigns.

## Repository structure

| Path | Contents |
|---|---|
| `reports/` | Original reports C1 to C3, the 0.2.11 re-check, and the post-competition analysis |
| `docs/` | [Retrospective](docs/competition-retrospective.md), [methodology](docs/methodology.md), [reproducibility](docs/reproducibility.md) |
| `results/` | Public tables and their [data dictionary](results/README.md) |
| `scripts/` | One-command reproduction and figures |
| `analysis/` | Statistics, attribution of the reference fix to functions ("gold" symbols), trace metrics, validation |
| `skill/localize-code/` | The localisation skill |
| `notebook.ipynb`, `src/` | The Kaggle notebook and its generator |
| `kaggle/`, `colab/` | Scripts that ran on Kaggle (snapshots) and in Colab (GPU) |
| `tests/` | Test suite: `uv run python -m unittest discover -s tests` |

The [changelog](CHANGELOG.md) separates post-competition work from the earlier state.

## Data availability

The competition rules restrict redistribution of competition data (section 4.b). This repository contains per-run metrics and aggregate results of our own runs. It contains no raw competition files, source snapshots, patches or traces, and no issue text except one short quotation in `reports/c3_results.md`. The main-track submission archive is not included either.

## Citation and license

Use [`CITATION.cff`](CITATION.cff) or GitHub's "Cite this repository". The accompanying paper-track text is on [Kaggle](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/what-actually-limits-a-small-model-swe-agent-a-ge).

Apache 2.0, see [`LICENSE`](LICENSE). Independent work; not affiliated with or endorsed by Google or Kaggle.
