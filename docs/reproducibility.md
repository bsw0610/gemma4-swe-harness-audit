# Reproducibility

There are four levels. The first two run from a clone of this repository on any laptop. The last two need competition material, which the rules do not allow this repository to include.

| Level | What it reproduces | Needs | Compute |
|---|---|---|---|
| [1. Public tables](#1-reanalysis-of-the-public-tables) | The paired C3 results, the run-to-run variation, the post hoc tables and the figures | this repository | CPU, seconds |
| [2. Tools](#2-the-tools-on-their-own) | The behaviour of the reusable scripts | this repository | CPU, seconds |
| [3. Kaggle notebook](#3-the-kaggle-notebook) | The retrieval results (C1, C2) and the paper's tables | a Kaggle account that joined the competition | Kaggle CPU, under 40 minutes |
| [4. Agent runs](#4-the-original-agent-runs) | New runs, not the same runs | competition files, model weights, a GPU | one A100, many hours |

## 1. Reanalysis of the public tables

```bash
uv sync --frozen
uv run python scripts/reproduce_public.py --output-dir outputs
```

- **Inputs:** the three CSV files in `results/` ([column descriptions](../results/README.md)).
- **Dependencies:** [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer. `uv.lock` fixes the package versions. The packages are downloaded once by `uv sync`; the script itself uses no network, no Kaggle account and no GPU.
- **Outputs** in `outputs/` (ignored by Git):

| File | Content |
|---|---|
| `summary.md` | All tables with sample sizes, exclusion rule, input digests, scope and limits |
| `paired_results.csv`, `judgeable_results.csv` | Outcomes by arm, difference with interval, exact McNemar test |
| `paired_medians.csv`, `time_by_repetition.csv` | Time and tool calls |
| `repeatability.csv` | Disagreement between single runs |
| `project_breakdown.csv`, `overflow_and_resolution.csv`, `resource_use.csv` | Post hoc tables |
| `figures/` | The README figures in a light and a dark version |

- **Deterministic:** the bootstrap uses a fixed seed. A second run writes identical files. On another platform the outlines in the SVG files may differ in the last digits.
- **Limits:** this recomputes statistics from one row per run. It does not check the rows against logs, because the logs are not published. The retrieval counts are copied from the reports, not recomputed.

Most of the remaining C3 numbers, such as prompt lengths, come from the original report commands, which work on the same table:

```bash
uv run python analysis/c3_report.py results/c3_run_rows.csv base out8k           # main run
uv run python analysis/c3_report.py results/c3_run_rows.csv base out8k --rep 2   # repetition
uv run python analysis/c3_overflow_edits.py results/c3_run_rows.csv              # edits lost to overflow
uv run python analysis/c3_fig_prompt.py results/c3_run_rows.csv outputs/fig1.png # Figure 1 of the paper
```

`--exclude` takes a comma-separated list of tasks, for example the ids in `results/c3_unjudgeable_tasks.csv`. The time difference by overflow in `c3_results.md` was computed this way, by leaving out the tasks whose base run overflowed or all others.

Three kinds of numbers in `c3_results.md` are not printed by these commands:

- the Fisher test on the fastapi tasks, whose four counts follow from the run table
- the longest output of a single step, which is in the columns `max_step_output` and `second_step_output` and is printed by the notebook
- counts that need the unpublished traces, such as error messages and the tokens added per step

## 2. The tools on their own

```bash
uv run python -m unittest discover -s tests       # all tests
uv run python analysis/validate_data.py           # format and logic of the run table
python3 skill/localize-code/scripts/localize.py --root /path/to/repo "issue text"
```

- **Dependencies:** the localisation skill, the gold rule, the trace metrics and the validator use only the standard library.
- **Not covered:** two competition-era test scripts need the harness wheels. `analysis/test_trace_metrics.py` checks the trace reader against the harness's own trace writer, and `analysis/test_overflow_salvage.py` executes the overflow path. `tests/` has hand-made traces instead.

## 3. The Kaggle notebook

The [published notebook](https://www.kaggle.com/code/bsw0610/what-limits-a-small-model-swe-agent-reproduction) recomputes C1 and C2 from the competition's snapshots, and the C3 tables from the published run table.

1. Join the [competition](https://www.kaggle.com/competitions/gemma-4-developer-agent) and accept its rules.
2. Attach the competition data and the [wheelhouse dataset](https://www.kaggle.com/datasets/metric/gemma-4-developer-agent-wheelhouse).
3. Run all cells. Each key number is checked against its expected value, and the notebook stops at the first difference.

Run it in a Kaggle session of its own: one embedded kernel deletes and recreates `/tmp/repo`, and the last cell removes what was added to `/kaggle/working` since the first cell, except the figure.

`notebook.ipynb` in this repository is generated by `src/make_notebook.py`, which embeds the scripts:

```bash
uv run python src/make_notebook.py
```

- **Version difference:** the notebook on Kaggle embeds the scripts as they were during the competition. The repository version embeds the current ones. The C1 numbers come from separate kernel scripts in `kaggle/`, which are unchanged.
- **Tested here:** the tests run the C3 table and overflow cells of the repository version. The other cells need the competition files, so this version has not been run as a whole on Kaggle.

To work on a local copy of the competition data, download it into `data/raw/`. The stages that read the snapshots run only on Kaggle.

## 4. The original agent runs

- **Inputs:** the competition's tasks, snapshots, sample submission and wheels, and the `gemma-4-31b-it-qat-w4a16-ct` weights.
- **Runner:** `colab/c3_run.py`, task order in `colab/c3_tasks.txt`. The script does not install its environment. `reports/harness_0_2_11_recheck.md` lists the package versions that are known.
- **Compute:** one A100 with 40 GB. The 80 runs of repetition 2 took 6.85 hours. The time of the main run was not recorded in the reports.
- **Outputs:** run log, traces, patches and test output. They contain competition material and are not published. `analysis/c3_export_rows.py` reduces them to the public table.
- **Limits:** the runs are not bit-reproducible. Of the 24 judgeable tasks that were repeated, 3 to 4 changed between resolved and not resolved with the same configuration. The harness has changed since, and no complete record of the original environment exists. A new experiment would be a replication, not a reproduction.
