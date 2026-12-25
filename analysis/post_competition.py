"""Exploratory, post hoc tables over the published C3 run table (reports/post_competition_analysis.md).

Nothing here was planned before the runs. The functions take rows from c3_report.load_csv and the set of tasks whose
verification is blocked, and return lists of dicts. Statistics (bootstrap, McNemar, repeatability) come from c3_report.
Definitions:
- project: the task id without its number (fastapi_14266 -> fastapi);
- main run: repetition 1. The repeated tasks appear only in the reliability tables and are never pooled with the main run;
- judgeable: not in the exclusion list. Resolved rates use judgeable tasks, other outcomes use every task;
- agent-seconds: the sum of per-run agent time. Two runs shared one GPU server, so this is neither GPU time nor money.
"""

import collections
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c3_report import BOOT, SEED, DataError, index_rows, paired_keys, paired_medians, repeatability  # noqa: E402


def project_of(task):
    return task.rsplit("_", 1)[0]


def main_pairs(rows, a, b):
    """{task: (row of arm a, row of arm b)} of repetition 1; incomplete pairs are an error."""
    by = index_rows(rows)
    keys, unpaired = paired_keys(by, a, b, 1)
    if unpaired:
        raise DataError(f"tasks without both arms in rep 1: {unpaired}")
    return {t: (by[(t, k, a)], by[(t, k, b)]) for t, k in keys}


def project_breakdown(rows, blocked, a, b):
    """One row per project, largest first, and a total row."""
    pairs = main_pairs(rows, a, b)
    size = collections.Counter(project_of(t) for t in pairs)
    groups = [(p, [t for t in pairs if project_of(t) == p]) for p, _ in sorted(size.items(), key=lambda x: (-x[1], x[0]))]
    out = []
    for name, tasks in [*groups, ("all", list(pairs))]:
        judgeable = [t for t in tasks if t not in blocked]
        row = dict(project=name, tasks=len(tasks), judgeable=len(judgeable), excluded=len(tasks) - len(judgeable))
        row["excluded_rate"] = row["excluded"] / len(tasks)
        for i, arm in enumerate((a, b)):
            seconds, calls = ([pairs[t][i][c] for t in tasks] for c in ("seconds", "tool_calls"))
            row |= {
                f"resolved_{arm}": sum(pairs[t][i]["resolved"] for t in judgeable),
                f"overflow_{arm}": sum(pairs[t][i]["overflow"] for t in tasks),
                f"median_seconds_{arm}": np.median(seconds),
                f"p90_seconds_{arm}": np.percentile(seconds, 90),
                f"median_tool_calls_{arm}": np.median(calls),
                f"p90_tool_calls_{arm}": np.percentile(calls, 90),
            }
        out.append(row)
    return out


def overflow_and_resolution(rows, blocked, a, b):
    """Judgeable tasks by who resolved them, split by whether the run of arm a overflowed on the task."""
    pairs = {t: p for t, p in main_pairs(rows, a, b).items() if t not in blocked}
    names = {(False, True): f"only {b}", (True, False): f"only {a}", (True, True): "both", (False, False): "neither"}
    counts = collections.Counter((names[x["resolved"], y["resolved"]], x["overflow"]) for x, y in pairs.values())
    out = [
        {
            "resolved_by": n,
            "tasks": counts[n, True] + counts[n, False],
            f"{a}_overflowed": counts[n, True],
            f"{a}_did_not": counts[n, False],
        }
        for n in names.values()
    ]
    return [*out, {"resolved_by": "all", **{c: sum(r[c] for r in out) for c in list(out[0])[1:]}}]


def resource_use(rows, blocked, a, b):
    """Time and tool calls by arm, for all main tasks and for the judgeable ones; per-resolved ratios are totals over counts."""
    pairs = main_pairs(rows, a, b)
    out = []
    for scope, tasks in (("all", list(pairs)), ("judgeable", [t for t in pairs if t not in blocked])):
        for i, arm in enumerate((a, b)):
            runs = [pairs[t][i] for t in tasks]
            seconds, calls = (np.array([r[c] for r in runs], float) for c in ("seconds", "tool_calls"))
            resolved = sum(r["resolved"] for r in runs)
            row = dict(scope=scope, arm=arm, runs=len(runs), resolved=resolved)
            for name, values in (("seconds", seconds), ("tool_calls", calls)):
                row |= {f"{q}_{name}": np.percentile(values, p) for q, p in (("median", 50), ("p90", 90), ("p95", 95), ("max", 100))}
                row |= {f"total_{name}": values.sum(), f"{name}_per_resolved": values.sum() / resolved if resolved else None}
            out.append(row | dict(timeouts=sum(r["timeout"] for r in runs), tool_budget_runs=sum(r["tool_budget"] for r in runs)))
    return out


def per_resolved_difference(rows, blocked, a, b, column):
    """(difference b - a in total `column` per resolved judgeable task, 95% task-bootstrap interval); tasks are resampled as pairs."""
    pairs = [p for t, p in main_pairs(rows, a, b).items() if t not in blocked]
    use, solved = (np.array([[p[i][c] for i in (0, 1)] for p in pairs], float) for c in (column, "resolved"))
    idx = np.random.default_rng(SEED).integers(0, len(pairs), size=(BOOT, len(pairs)))
    total, count = use[idx].sum(1), solved[idx].sum(1)
    if not count.all() or not solved.sum(0).all():
        raise DataError("a resample without a resolved task has no per-resolved ratio")
    ratio = total / count
    d = ratio[:, 1] - ratio[:, 0]
    point = use.sum(0) / solved.sum(0)
    return point[1] - point[0], np.percentile(d, 2.5), np.percentile(d, 97.5)


def time_by_repetition(rows, a, b):
    """Paired seconds and tool calls of the repeated tasks, one block per repetition."""
    by = index_rows(rows)
    tasks = sorted({t for t, rep, _ in by if rep == 2})
    return [dict(rep=rep, **m) for rep in (1, 2) for m in paired_medians(by, [(t, rep) for t in tasks], a, b) if "median_diff" in m]


def mcnemar_power(n, only_a, only_b, alpha=0.05):
    """Exact power of the two-sided exact McNemar test with n pairs, given the true rates of the two kinds of discordant pair."""
    if not (only_a >= 0 and only_b >= 0 and only_a + only_b <= 1):  # also catches nan
        raise DataError(f"not the rates of two exclusive outcomes: {only_a}, {only_b}")
    if only_a + only_b == 0:
        return 0.0
    m = np.arange(n + 1)
    x = binom.ppf(alpha / 2, m, 0.5)  # largest count of the rarer kind that still rejects, or one more than it
    x -= binom.cdf(x, m, 0.5) > alpha / 2
    share = only_a / (only_a + only_b)
    reject = binom.cdf(x, m, share) + binom.sf(m - x - 1, m, share)
    return float(binom.pmf(m, n, only_a + only_b) @ np.where(x >= 0, reject, 0))


def pairs_for_power(only_a, only_b, power=0.8, limit=5000):
    """Smallest n that starts a run of 50 sizes with at least `power`. Exact power is not monotone in n, so one size is not enough."""
    run = 0
    for n in range(1, limit + 1):
        run = run + 1 if mcnemar_power(n, only_a, only_b) >= power else 0
        if run == 50:
            return n - 49
    raise DataError(f"no run of 50 sizes with this power up to {limit} pairs")


RELIABILITY_OUTCOMES = ("resolved", "overflow", "empty_patch", "timeout", "tool_budget")


def reliability(rows, blocked, a, b):
    """Disagreement between single runs on the repeated tasks: all of them, and `resolved` on the judgeable ones."""
    out = []
    for scope, subset, outcomes in (
        ("all", rows, RELIABILITY_OUTCOMES),
        ("judgeable", [r for r in rows if r["task"] not in blocked], ("resolved",)),
    ):
        _, incomplete, cells = repeatability(index_rows(subset), a, b, outcomes)
        if incomplete:
            raise DataError(f"incomplete second repetition: {incomplete}")
        out += [dict(scope=scope, **c) for c in cells]
    return out


def resolution_stability(rows, blocked, a, b):
    """Judgeable repeated tasks by the number of their four runs (two arms, two repetitions) that resolved them."""
    by = index_rows(rows)
    tasks = {t for t, rep, _ in by if rep == 2 and t not in blocked}
    counts = collections.Counter(sum(by[t, rep, arm]["resolved"] for rep in (1, 2) for arm in (a, b)) for t in tasks)
    return [dict(runs_resolved=k, tasks=counts[k]) for k in range(5)]
