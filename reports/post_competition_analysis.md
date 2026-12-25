# Post-competition analysis of the C3 runs (exploratory)

This report reads the published run table again, after the competition. Nothing in it was planned before the runs, no agent run was added, and no result of `c3_results.md` changes. Treat every pattern below as a question for a new experiment, not as a finding.

- **Data:** `results/c3_run_rows.csv` and `results/c3_unjudgeable_tasks.csv` ([column descriptions](../results/README.md)).
- **Code:** `analysis/post_competition.py`. The tables are the output of `uv run python scripts/reproduce_public.py`, and `tests/test_public_snapshot.py` fails if they differ.
- **Main run:** 120 tasks, one run per task and arm. `base` asks for up to 16,384 output tokens per step, `out8k` for up to 8,192.
- **Repeated tasks:** the first 40 tasks of the main run ran a second time in both arms. They appear only in section D and in the time comparison of section C, and are never pooled with the main run.
- **Judgeable tasks:** 80 of 120. The verification of the other 40 was blocked by missing test dependencies, so resolved rates leave them out. That rule was also found after the runs.
- **Intervals:** 95% percentile intervals from 10,000 task resamples, seed 0. None is adjusted for the number of comparisons.

## Summary

| Question | What the data show | What they do not show |
|---|---|---|
| A. Do the results rest on a few projects? | fastapi and rich supply 106 of 120 tasks and 25 of 26 overflows | How the change behaves on other kinds of repositories |
| B. Did removing overflows produce the extra resolved tasks? | Only 2 of the 7 tasks that `out8k` alone resolved had an overflow in the base run | That the change caused either those 2 or the other 5 |
| C. What did the change cost? | `out8k` used more agent time and more tool calls in the main run; the repetition does not settle the time difference | A cost per resolved task that differs between the arms |
| D. How reliable is one run? | Two runs of the same arm disagree on resolved about as often as the two arms do | Which part of that is sampling and which part is the rebuilt environment |

## A. Results by project

Resolved counts use judgeable tasks, all other columns use every task of the project.

| project | tasks | judgeable | excluded | resolved base | resolved out8k | overflow base | overflow out8k |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fastapi | 62 | 30 | 32 (52%) | 13/30 | 17/30 | 14/62 | 0/62 |
| rich | 44 | 44 | 0 (0%) | 13/44 | 14/44 | 11/44 | 0/44 |
| requests | 13 | 5 | 8 (62%) | 3/5 | 3/5 | 0/13 | 0/13 |
| httpx | 1 | 1 | 0 (0%) | 0/1 | 0/1 | 1/1 | 0/1 |
| all | 120 | 80 | 40 (33%) | 29/80 | 34/80 | 26/120 | 0/120 |

| project | tasks | seconds, base: median / p90 | seconds, out8k: median / p90 | tool calls, base: median / p90 | tool calls, out8k: median / p90 |
| --- | --- | --- | --- | --- | --- |
| fastapi | 62 | 338.1 / 771.8 | 326.1 / 976.9 | 31 / 86.4 | 33 / 99.8 |
| rich | 44 | 255.5 / 861.5 | 337.4 / 1332 | 20.5 / 71 | 28 / 98.7 |
| requests | 13 | 220.4 / 749.2 | 174.3 / 480.5 | 30 / 85.6 | 20 / 61.4 |
| httpx | 1 | 103.3 / 103.3 | 528.4 / 528.4 | 7 / 7 | 68 / 68 |
| all | 120 | 269.9 / 790.6 | 302.1 / 997.4 | 23.5 / 81.6 | 29.5 / 99.1 |

- **Concentration.** fastapi and rich make up 88% of the tasks and 92.5% of the judgeable ones. A statement about "SWE tasks" from this table is a statement about these two projects.
- **Uneven exclusion.** The missing dependencies removed 52% of the fastapi tasks and 62% of the requests tasks, but none of the rich tasks. The judgeable subset is therefore not a random part of the sample.
- **Exclusion and difficulty may be related.** Among fastapi tasks, the base run overflowed on 11 of 32 excluded tasks and on 3 of 30 judgeable ones.
- **Resolved tasks.** Four of the five net additional resolved tasks are in fastapi (13 to 17) and one is in rich (13 to 14). With 30 and 44 judgeable tasks, this does not support a project-specific effect. requests (5 judgeable tasks) and httpx (1) are too small for any rate.
- **External validity.** All four projects are public Python libraries. The competition scored private repositories.

## B. Overflow and resolution

Judgeable tasks by which arm resolved them, split by whether the base run overflowed:

| resolved by | judgeable tasks | base run overflowed | base run did not |
| --- | --- | --- | --- |
| only out8k | 7 | 2 | 5 |
| only base | 2 | 0 | 2 |
| both | 27 | 0 | 27 |
| neither | 44 | 13 | 31 |
| all | 80 | 15 | 65 |

The simple story would be that runs which used to crash now finish and solve their tasks. The table supports little of it:

- `out8k` resolved 2 of the 15 judgeable tasks on which the base run overflowed. The base run resolved none of them, because an overflow ended the run with an empty patch.
- The other 5 tasks that only `out8k` resolved had no overflow in the base run. On all 65 judgeable tasks without a base overflow, the counts are 29 and 32.
- The difference of five tasks can therefore not be attributed to removing overflows. The comparison has one run per arm, and section D shows how often a single run changes its result.

Splitting by "the base run overflowed" also selects on an outcome of that run. It is not a property of the task that was known in advance: only 2 of the 40 repeated tasks overflowed in both base runs. The split describes what happened. It does not estimate an effect among tasks that are prone to overflow.

## C. Time and tool calls

**Definitions**

- *Seconds* is the agent time of one run. The limit was 30 minutes; runs that reached it were recorded with up to 14 seconds more.
- *Agent-seconds* is the sum of these times. Two runs shared one GPU server, so agent-seconds are neither GPU time nor wall-clock time, and no price can be derived from them.
- *Per resolved task* divides the total of all runs in the row, successful or not, by the number of resolved tasks in the same row.

| tasks | arm | seconds: median / p90 / p95 / max | tool calls: median / p90 / p95 / max | timeouts | tool budget used up |
| --- | --- | --- | --- | --- | --- |
| all (120) | base | 269.9 / 790.6 / 1006 / 1808.9 | 23.5 / 81.6 / 100 / 100 | 1 | 9 |
| all (120) | out8k | 302.1 / 997.4 / 1345.5 / 1810.9 | 29.5 / 99.1 / 100 / 100 | 4 | 12 |
| judgeable (80) | base | 240.8 / 777.5 / 1006 / 1808.9 | 21 / 81.6 / 100 / 100 | 1 | 6 |
| judgeable (80) | out8k | 268.4 / 1027.4 / 1376.5 / 1809.1 | 26.5 / 98.1 / 100 / 100 | 3 | 7 |

| tasks | arm | resolved | agent-seconds, total | agent-seconds per resolved | tool calls, total | tool calls per resolved |
| --- | --- | --- | --- | --- | --- | --- |
| all (120) | base | 29 | 46,293 | 1,596 | 4,345 | 150 |
| all (120) | out8k | 34 | 57,704 | 1,697 | 5,250 | 154 |
| judgeable (80) | base | 29 | 29,200 | 1,007 | 2,709 | 93 |
| judgeable (80) | out8k | 34 | 36,895 | 1,085 | 3,350 | 99 |

Use the judgeable rows for the ratio. The rows with all 120 tasks include the 40 tasks whose verification was blocked.

Difference per resolved judgeable task, out8k − base, with 95% task-bootstrap intervals: +78.3 agent-seconds [−264.9, +407.2] and +5.1 tool calls [−23.8, +31.4].

- **More work in total, uncertain cost per resolved task.** In the main run `out8k` used 25% more agent-seconds and 21% more tool calls over all 120 tasks. Per resolved task the intervals include zero, but also sizeable differences in either direction.
- **Early endings may explain part of it.** An overflow ends a run early and submits nothing, which can make `base` look cheap. The median paired difference is +131.9 seconds on the 26 tasks where the base run overflowed and +5.9 seconds on the other 94 (`c3_results.md`). That split was also made after the runs.
- **The repetition does not settle the time difference.** On the 40 repeated tasks the median difference was positive in repetition 1 and negative in repetition 2. Both intervals include zero, and the second also includes the +20.8 seconds of the whole main run:

| tasks | measure | median base | median out8k | median paired difference [95% CI] |
| --- | --- | --- | --- | --- |
| repeated, rep 1 (40) | agent seconds | 332.9 | 403.6 | +18.2 [−9.4, +106.6] |
| repeated, rep 1 (40) | tool calls | 25.5 | 41.5 | +4.5 [−0.5, +13.0] |
| repeated, rep 2 (40) | agent seconds | 393.9 | 398.2 | −5.6 [−112.5, +30.9] |
| repeated, rep 2 (40) | tool calls | 35.0 | 35.0 | +1.0 [−4.5, +3.0] |

- **Tool errors are concentrated.** One `out8k` run (rich_3063) produced 131 of that arm's 251 malformed tool calls. In 4 runs there were more malformed calls than counted tool calls, so a run can spend its time on calls that never reach the 100-call budget. Compare medians, not totals, for this column.

## D. Reliability of a single run

Share of tasks whose outcome differs between two single runs. The first two comparisons of each outcome repeat the same configuration, the last two compare the arms.

| tasks | outcome | comparison | disagree | rate [95% CI] | count in first, second | net change |
| --- | --- | --- | --- | --- | --- | --- |
| all (40) | resolved | base rep 1 vs rep 2 | 4/40 | 0.100 [0.025, 0.200] | 11, 11 | 0 |
| all (40) | resolved | out8k rep 1 vs rep 2 | 3/40 | 0.075 [0.000, 0.175] | 12, 11 | −1 |
| all (40) | resolved | base vs out8k (rep 1) | 3/40 | 0.075 [0.000, 0.175] | 11, 12 | +1 |
| all (40) | resolved | base vs out8k (rep 2) | 6/40 | 0.150 [0.050, 0.275] | 11, 11 | 0 |
| all (40) | context overflow | base rep 1 vs rep 2 | 12/40 | 0.300 [0.175, 0.450] | 9, 7 | −2 |
| all (40) | context overflow | out8k rep 1 vs rep 2 | 0/40 | 0.000 [0.000, 0.000] | 0, 0 | 0 |
| all (40) | context overflow | base vs out8k (rep 1) | 9/40 | 0.225 [0.100, 0.350] | 9, 0 | −9 |
| all (40) | context overflow | base vs out8k (rep 2) | 7/40 | 0.175 [0.075, 0.300] | 7, 0 | −7 |
| judgeable (24) | resolved | base rep 1 vs rep 2 | 4/24 | 0.167 [0.042, 0.333] | 11, 11 | 0 |
| judgeable (24) | resolved | out8k rep 1 vs rep 2 | 3/24 | 0.125 [0.000, 0.292] | 12, 11 | −1 |
| judgeable (24) | resolved | base vs out8k (rep 1) | 3/24 | 0.125 [0.000, 0.250] | 11, 12 | +1 |
| judgeable (24) | resolved | base vs out8k (rep 2) | 6/24 | 0.250 [0.083, 0.417] | 11, 11 | 0 |

The interval [0.000, 0.000] for 0 of 40 tasks is a property of the bootstrap, not certainty. An exact binomial interval for 0 of 40 reaches 8.8%.

How often the 24 judgeable repeated tasks were resolved in their four runs (two arms, two repetitions):

| runs that resolved the task, of 4 | judgeable repeated tasks |
| --- | --- |
| 0 | 9 |
| 1 | 3 |
| 2 | 2 |
| 3 | 2 |
| 4 | 8 |

- **Same configuration, different result.** On the 24 judgeable repeated tasks, base changed its result on 4 and `out8k` on 3, while the two arms disagreed on 3 and on 6. The other 16 stayed unresolved in all four runs, because their verification was blocked. The arms disagree with each other about as often as one arm disagrees with itself.
- **Totals hide it.** Base resolved 11 tasks in both repetitions, but not the same 11. Equal totals are not evidence of a stable agent.
- **An overflow says little about the next run of the same task.** The base arm overflowed on 9 and then on 7 of the 40 tasks, with only 2 tasks in common. Two runs of 40 tasks cannot rule out that some tasks are more prone to it. No requests task overflowed in the main run, but 2 of the 3 repeated ones did in the repetition. The effect of the change was stable: `out8k` had no overflow in any of its 160 runs.
- **Two sources are mixed.** Repetition 2 ran a month later in a rebuilt environment. The model also samples its output. This design cannot separate the two.

### What this means for the resolved comparison

If the true rates were the observed ones (7 and 2 discordant tasks of 80), an exact McNemar test at the 5% level would detect the difference with 80 tasks in 26% of studies, and in 80% of studies from 242 judgeable tasks. The figure is sensitive: with one discordant task on the other side it would be 118 (8 and 1) or 664 (6 and 3).

This is a planning figure for a new study, not a statement about this one: the observed rates are themselves uncertain, and a smaller true difference would need more tasks. Exact power does not rise steadily with the sample size, so the number given is the start of the first run of 50 sizes that all reach 80%. Repeating each task in both arms would be the other way to gain precision, since run-to-run variation is a large part of the noise.

### What this means for leaderboards

In the main track, two submissions of one byte-identical archive scored 0.13 and 0.20 on the private split ([retrospective](../docs/competition-retrospective.md#7-submission-score-variability)). The repeated runs here show the same kind of behaviour task by task: results change although the configuration does not. The two observations fit together, but they come from different tasks, hardware and budgets, and this table does not explain the size of the score difference. In practice:

- compare two configurations on the same tasks and report the disagreement, not only the two totals;
- run at least one configuration twice before reading a difference;
- check that the verification can pass at all before computing a rate. Here it was blocked for a third of the tasks.

## Notes on the data

- fastapi_14851 counts as resolved with an empty patch in all four of its runs, because its target tests already pass on the unmodified code. Without it the judgeable comparison is 28 against 33 of 79.
- 42 of the 80 judgeable tasks were never resolved in any run. "Judgeable" means that no blocker was found, not that a passing patch is known to be within reach.
- Of the 26 overflowing base runs, 16 had made at least one successful edit and 10 had edited a gold file. Whether those edits were correct is unknown.
- In the 120 `out8k` runs with recorded prompts, the longest had 20,859 tokens, 3,717 below the new ceiling of 24,576. Overflow is much less likely with the lower limit, but not impossible.
