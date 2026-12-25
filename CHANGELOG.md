# Changelog

There are no tagged releases. Commit `be3da22` (2026-12-25) is the last state before the work below.

## Unreleased: post-competition work

No experimental data, original report, Kaggle kernel or published result changed. No agent run was added.

### Added
- `scripts/reproduce_public.py`: recomputes the public C3 statistics, the post hoc tables and the figures with one command.
- `scripts/generate_figures.py` and `assets/`: four figures in light and dark versions.
- `analysis/validate_data.py`: format and logic checks for the run table.
- `analysis/post_competition.py` and `reports/post_competition_analysis.md`: exploratory analysis by project, overflow, resource use and reliability.
- `results/published_retrieval_hits.csv`: retrieval counts copied from the reports. `results/README.md`: description of every column.
- `docs/`: competition retrospective, methodology and limitations, reproducibility.
- `CITATION.cff`.
- `tests/` and a GitHub Actions workflow.

### Changed
- `README.md`: rewritten around the findings. Details moved to `docs/`. A Japanese summary and the author's role were added, and links to the former heading `#main-track-result` work again.
- `notebook.ipynb`: regenerated with the current scripts. Three explanatory sentences are more precise (two published tables, harness and ADK rules, version of the skill script), every run works in a new temporary folder, and the last cell leaves files alone that were in the output folder before the notebook started. The version published on Kaggle is unchanged.
- `skill/localize-code/SKILL.md`: names the skipped folders.

### Fixed
For the published table, the printed results of `c3_report.py`, `c3_fig_prompt.py` and `c3_overflow_edits.py` are the same as before.
- `analysis/c3_report.py`: a run that failed twice counts once, and duplicate runs, unknown arms and damaged cells are errors instead of silent changes. Unpaired tasks and unknown exclusions are named.
- `analysis/gold_core.py`: patch lines that look like file headers, form feeds, decorators added below another one, blank lines in f-strings, and unusual path headers. The numbers in `c1_results.md` come from the copy in `kaggle/gold_ast/`. Whether a competition patch contains one of these cases has not been checked.
- `analysis/trace_metrics.py`: missing or unreadable fields count as not recorded, responses stored as JSON objects are read, and renamed files count under their old path. The published trace columns were computed with the earlier version. Whether a C3 task is affected has not been checked.
- `skill/localize-code/scripts/localize.py`: files with a byte-order mark or form feed, equal scores, cut-off lines, hidden files (in the sandbox, the harness's own temporary wrapper could be ranked first), a relative `--root` or one that does not exist, `--option=value`, and invalid numbers. The offline hit rates in `c2_results.md` were measured with the earlier version (`kaggle/skill_eval/`).
- `src/make_notebook.py`: stops when a cell is unused or an embedded file would not survive embedding.

## Earlier changes, from the commit history
- 2026-12-25: README shows the final rank, 16th of 7,139 teams.
- 2026-12-08: README describes the main-track result.
- 2026-11-11: C3 report splits the time difference by base overflow.
- 2026-11-06: C3 report gives resolved rates on the 80 tasks whose verification was not blocked by missing test dependencies.
- 2026-11-05: first public version: code, reports and the reproduction notebook.
