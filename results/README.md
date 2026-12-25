# Result tables

| File | Rows | Written by |
|---|---|---|
| `c3_run_rows.csv` | 320, one per agent run | `analysis/c3_export_rows.py`, from the run logs and traces (not published) |
| `c3_unjudgeable_tasks.csv` | 40, one per excluded task | the runs' test output (not published); `kaggle/unjudgeable/unjudgeable.py` checks the list against the snapshots |
| `published_retrieval_hits.csv` | 15, one per method and k | copied by hand from the reports named in its `source` column |

The first two files are the original experimental data and do not change. `analysis/validate_data.py` checks their format and logic, and `tests/test_public_snapshot.py` checks their digests and the published numbers.
None of the files contains issue text, source code, patches or trace text.

## `c3_run_rows.csv`

The key is (`task`, `arm`, `rep`). The 320 rows are not 320 independent tasks: 120 tasks ran once in each arm (`rep` 1, 240 rows), and the first 40 of them in run order ran once more in each arm (`rep` 2, 80 rows).

| Column | Type | Meaning |
|---|---|---|
| `task` | text | Competition task id, `<project>_<pull request number>` |
| `arm` | `base`, `out8k` | `max_output_tokens` of 16,384 or 8,192; nothing else differs |
| `rep` | 1, 2 | Repetition; `rep` 2 ran a month later in a rebuilt environment |
| `resolved` | boolean | The harness's own verification passed in our sandbox. False in all 112 runs on the 40 excluded tasks, whose verification was blocked |
| `overflow` | boolean | The run ended in a context-window error |
| `timeout` | boolean | The run hit the 30-minute limit |
| `tool_budget` | boolean | The run used all 100 tool calls (`tool_calls` >= 100) |
| `other_error` | boolean | Any other error; False in every row |
| `empty_patch` | boolean | The submitted patch had no characters |
| `seconds` | number | Agent time of the run. Two runs shared one server, so this is not isolated latency |
| `tool_calls` | integer | Tool calls as counted by the harness. Malformed calls may be missing from this count |
| `has_trace` | boolean | Whether the trace metrics below exist; True for `rep` 1 only |

The remaining columns come from the trace and are blank when `has_trace` is False. Definitions: `analysis/trace_metrics.py`.

The values were computed during the competition with the version of that file in commit `be3da22`. The current version differs in two cases: it counts a renamed gold file under its old path, and it accepts tool responses stored as JSON objects. Whether a C3 task renames a gold file has not been checked, because the patches are not published here.

| Column | Type | Meaning |
|---|---|---|
| `lost_edit` | boolean | The run overflowed after a successful edit of a gold file. It does not say that the edit was correct |
| `first_open_step` | integer or blank | Number of the tool call that first read a gold file; blank if none did |
| `first_see_lines_step` | integer or blank | Number of the tool call that first displayed a gold line; blank if none did |
| `edit_arg_errors` | integer | Tool responses that report missing mandatory parameters, for any tool |
| `edit_succeeded` | boolean | At least one successful edit-tool call on any file |
| `max_prompt` | integer | Largest prompt of the run in tokens. A rejected prompt is not recorded |
| `max_step_output` | integer | Largest number of completion tokens in one model step |
| `second_step_output` | integer | Second-largest number of completion tokens in one model step (not the output of the second step) |

A gold file is a code file that the reference patch changes.

## `c3_unjudgeable_tasks.csv`

Tasks whose verification was blocked in our sandbox, because it skips test dependencies. The list was found after the runs. Leave these tasks out of resolved rates and keep them for every other outcome.

| Column | Meaning |
|---|---|
| `task` | Task id, as above |
| `reason` | `test_module`: a test module imports `inline_snapshot` or `dirty_equals`, which are not installed. `test_module_masked`: the same, hidden by an earlier error in the only run that reached verification. `httpbin_fixture`: the `httpbin` fixture is broken |

## `published_retrieval_hits.csv`

| Column | Meaning |
|---|---|
| `method` | Retrieval policy |
| `harness` | `swegemma` version that supplied the tools, or `none` |
| `k` | Length of the candidate list |
| `hits` | Tasks with at least one gold function or class of the code graph among the first k candidates |
| `n` | Tasks evaluated: 115, those with a gold symbol in the competition's code graph |
| `ci_low_pct`, `ci_high_pct` | 95% task-bootstrap interval in percent, where the report prints one |
| `source` | The report that holds the number |
