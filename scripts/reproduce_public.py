"""Recompute the public C3 statistics, the post hoc tables and the figures from the files in results/. CPU only, no network.

This is a reanalysis of published tables. It does not rerun the agent, and it only copies the C1 retrieval counts.
Statistics come from analysis/c3_report.py, post hoc tables from analysis/post_competition.py, checks from
analysis/validate_data.py. Random seed: c3_report.SEED, with c3_report.BOOT draws.
Run: uv run python scripts/reproduce_public.py [--output-dir outputs]
"""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "scripts")]
import post_competition as post  # noqa: E402
from c3_report import BOOT, SEED, DataError, index_rows, load_csv, paired_keys, paired_medians, paired_outcomes, repeatability  # noqa: E402
from validate_data import EXCLUSIONS, RUNS, validate  # noqa: E402

RETRIEVAL = ROOT / "results/published_retrieval_hits.csv"
A, B = "base", "out8k"
LABEL = {
    "overflow": "context overflow",
    "empty_patch": "empty patch",
    "lost_edit": "gold file edited before overflow",
    "resolved": "resolved",
    "timeout": "30-minute timeout",
    "tool_budget": "tool budget used up (100 calls)",
    "other_error": "other error",
}


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def compute():
    """Validate the inputs, then return every table as a list of dicts. Raises DataError if the inputs are not sound."""
    _, issues = validate(RUNS, EXCLUSIONS, [A, B])
    errors = [f"{i.rule}: {i.detail}" for i in issues if i.level == "error"]
    if errors:
        raise DataError("the published tables fail validation: " + "; ".join(errors))
    rows = load_csv(RUNS)
    blocked = {r["task"] for r in read_csv(EXCLUSIONS)}
    by = index_rows(rows)
    keys, _ = paired_keys(by, A, B, 1)
    judgeable = [k for k in keys if k[0] not in blocked]
    tasks, _, cells = repeatability(by, A, B)
    return dict(
        rows=rows, blocked=blocked, by=by, keys=keys, judgeable_keys=judgeable, repeated=tasks,
        warnings=[f"{i.rule}: {i.detail}" for i in issues if i.level == "warning"],
        paired=paired_outcomes(by, keys, A, B), judgeable=paired_outcomes(by, judgeable, A, B),
        medians=[dict(scope=s, **m) for s, k in (("all", keys), ("judgeable", judgeable)) for m in paired_medians(by, k, A, B)],
        repeatability=cells, retrieval=read_csv(RETRIEVAL),
        projects=post.project_breakdown(rows, blocked, A, B), overflow=post.overflow_and_resolution(rows, blocked, A, B),
        resources=post.resource_use(rows, blocked, A, B), reliability=post.reliability(rows, blocked, A, B),
        stability=post.resolution_stability(rows, blocked, A, B), times=post.time_by_repetition(rows, A, B),
        per_resolved={c: post.per_resolved_difference(rows, blocked, A, B, c) for c in ("seconds", "tool_calls")},
    )  # fmt: skip


def signed(x, digits=1):
    text = f"{x:+.{digits}f}".replace("-", "\u2212")
    return text if any(c in "123456789" for c in text) else text[1:]


def short(x):
    """One decimal, dropped when it is zero: 23.5, 30."""
    return f"{x:.1f}".removesuffix(".0")


def interval(lo, hi, digits=1, show=signed):
    return f"[{show(lo, digits)}, {show(hi, digits)}]"


def p_value(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def markdown(header, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in (header, ["---"] * len(header), *rows))


def outcome_table(rows):
    header = ["outcome", "n", A, B, f"{B} \u2212 {A}, pp [95% CI]", f"only {B}, only {A}", "McNemar p"]
    return markdown(header, [
        [LABEL[r["outcome"]], r["n"], f"{r['a']} ({r['a'] / r['n']:.1%})", f"{r['b']} ({r['b'] / r['n']:.1%})",
         f"{signed(100 * r['diff'])} {interval(100 * r['ci_low'], 100 * r['ci_high'])}", f"{r['only_b']}, {r['only_a']}", p_value(r["mcnemar_p"])]
        for r in rows if r["a"] or r["b"]
    ])  # fmt: skip


def median_table(rows):
    names = {"seconds": "agent seconds", "tool_calls": "tool calls"}
    return markdown(["tasks", "measure", f"median {A}", f"median {B}", "median paired difference [95% CI]"], [
        [f"{r['scope'] if 'scope' in r else 'repeated, rep ' + str(r['rep'])} ({r['n_pairs']})", names[r["measure"]], f"{r['median_a']:.1f}", f"{r['median_b']:.1f}",
         f"{signed(r['median_diff'])} {interval(r['ci_low'], r['ci_high'])}"]
        for r in rows if r["measure"] in names
    ])  # fmt: skip


def zero_note(rows):
    """The bootstrap can only repeat what was observed, so its interval has no width when no task changed."""
    return "\n".join(
        f"The interval [0.000, 0.000] for 0 of {n} tasks is a property of the bootstrap, not certainty. "
        f"An exact binomial interval for 0 of {n} reaches {1 - 0.025 ** (1 / n):.1%}."
        for n in sorted({r["n"] for r in rows if not r["changed"]})
    )


def comparison(row):
    return row["comparison"].replace("rep1", "rep 1").replace("rep2", "rep 2")


def repeated_rows(t):
    """All repeated tasks for both outcomes, then `resolved` on the judgeable ones, whose verification was not blocked."""
    return [*t["repeatability"], *(r for r in t["reliability"] if r["scope"] == "judgeable")]


def change_table(rows):
    header = ["tasks", "outcome", "comparison", "disagree", "rate [95% CI]", "count in first, second", "net change"]
    return markdown(header, [
        [f"{r.get('scope', 'all')} ({r['n']})", LABEL[r["outcome"]], comparison(r),
         f"{r['changed']}/{r['n']}", f"{r['rate']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]", f"{r['first']}, {r['second']}",
         signed(r["second"] - r["first"], 0)]
        for r in rows
    ])  # fmt: skip


def project_tables(rows):
    """(sample and outcomes, time and tool calls) by project."""
    outcomes = markdown(["project", "tasks", "judgeable", "excluded", f"resolved {A}", f"resolved {B}", f"overflow {A}", f"overflow {B}"], [
        [r["project"], r["tasks"], r["judgeable"], f"{r['excluded']} ({r['excluded_rate']:.0%})",
         *(f"{r[f'resolved_{x}']}/{r['judgeable']}" for x in (A, B)), *(f"{r[f'overflow_{x}']}/{r['tasks']}" for x in (A, B))]
        for r in rows
    ])  # fmt: skip
    columns = [(m, x) for m in ("seconds", "tool_calls") for x in (A, B)]
    header = ["project", "tasks", *(f"{m.replace('_', ' ')}, {x}: median / p90" for m, x in columns)]
    return outcomes, markdown(header, [
        [r["project"], r["tasks"], *(f"{short(r[f'median_{m}_{x}'])} / {short(r[f'p90_{m}_{x}'])}" for m, x in columns)] for r in rows
    ])  # fmt: skip


def overflow_table(rows):
    return markdown(["resolved by", "judgeable tasks", f"{A} run overflowed", f"{A} run did not"], [list(r.values()) for r in rows])


def resource_tables(rows):
    """(distribution of time and tool calls, totals per resolved task)."""
    distribution = markdown(["tasks", "arm", "seconds: median / p90 / p95 / max", "tool calls: median / p90 / p95 / max", "timeouts", "tool budget used up"], [
        [f"{r['scope']} ({r['runs']})", r["arm"], *(" / ".join(short(r[f"{q}_{m}"]) for q in ("median", "p90", "p95", "max")) for m in ("seconds", "tool_calls")),
         r["timeouts"], r["tool_budget_runs"]]
        for r in rows
    ])  # fmt: skip
    return distribution, markdown(["tasks", "arm", "resolved", "agent-seconds, total", "agent-seconds per resolved", "tool calls, total", "tool calls per resolved"], [
        [f"{r['scope']} ({r['runs']})", r["arm"], r["resolved"], f"{r['total_seconds']:,.0f}", f"{r['seconds_per_resolved']:,.0f}",
         f"{r['total_tool_calls']:,.0f}", f"{r['tool_calls_per_resolved']:.0f}"]
        for r in rows
    ])  # fmt: skip


def per_resolved_line(values):
    parts = [f"{signed(d)} {name} {interval(lo, hi)}" for name, (d, lo, hi) in zip(("agent-seconds", "tool calls"), values.values())]
    return f"Difference per resolved judgeable task, {B} \u2212 {A}, with 95% task-bootstrap intervals: " + " and ".join(parts) + "."


def planning_line(resolved):
    """How many tasks a rerun would need if the observed rates of discordant pairs were the true ones."""
    n, a, b = resolved["n"], resolved["only_a"], resolved["only_b"]
    rates = a / n, b / n
    moved = [(b + d, a - d, post.pairs_for_power((a - d) / n, (b + d) / n)) for d in (1, -1) if min(a - d, b + d) >= 0]
    return (f"If the true rates were the observed ones ({b} and {a} discordant tasks of {n}), an exact McNemar test at the 5% level "
            f"would detect the difference with {n} tasks in {post.mcnemar_power(n, *rates):.0%} of studies, and in 80% of studies from {post.pairs_for_power(*rates)} judgeable tasks. "
            f"The figure is sensitive: with one discordant task on the other side it would be " + " or ".join(f"{k} ({x} and {y})" for x, y, k in moved) + ".")  # fmt: skip


def stability_table(rows):
    return markdown(["runs that resolved the task, of 4", "judgeable repeated tasks"], [list(r.values()) for r in rows])


def retrieval_table(rows):
    ks = sorted({int(r["k"]) for r in rows})
    hits = {(r["method"], int(r["k"])): r for r in rows}
    methods = dict.fromkeys(r["method"] for r in rows)
    return markdown(["method", *(f"hit@{k}" for k in ks), "copied from"], [
        [m, *(f"{hits[m, k]['hits']}/{hits[m, k]['n']}" for k in ks), f"`{hits[m, ks[0]]['source']}`"] for m in methods
    ])  # fmt: skip


def reading(t):
    """What the tables support, phrased from the computed values."""
    resolved = next(r for r in t["judgeable"] if r["outcome"] == "resolved")
    zero = resolved["ci_low"] <= 0 <= resolved["ci_high"]
    changed = [f"{comparison(c)} {c['changed']}/{c['n']}" for c in t["reliability"] if c["scope"] == "judgeable"]
    top = [r for r in t["projects"] if r["project"] != "all"][:2]
    return [
        f"The 95% interval for the resolved difference {'includes' if zero else 'excludes'} zero"
        + (", so these data do not show that the change resolves more tasks." if zero else "."),
        "Read that difference next to the run-to-run variation on the judgeable repeated tasks: " + ", ".join(changed) + ".",
        f"{top[0]['project']} and {top[1]['project']} supply {top[0]['tasks'] + top[1]['tasks']} of {len(t['keys'])} tasks, so the results describe these projects first.",
        "The runs used one GPU, a 30-minute budget and swegemma 0.2.7, not the competition's scoring setup.",
    ]


def summary(t):
    projects, project_use = project_tables(t["projects"])
    use, ratios = resource_tables(t["resources"])
    files = "\n".join(
        f"- `{p.relative_to(ROOT)}`, SHA-256 `{hashlib.sha256(p.read_bytes()).hexdigest()}`" for p in (RUNS, EXCLUSIONS, RETRIEVAL)
    )
    n, j, r = len(t["keys"]), len(t["judgeable_keys"]), len(t["repeated"])
    second = sum(x["rep"] == 2 for x in t["rows"])
    j_repeated = sum(x not in t["blocked"] for x in t["repeated"])
    return f"""# Public reproduction summary

Written by `scripts/reproduce_public.py`. Bootstrap: {BOOT:,} task resamples, seed {SEED}, percentile interval. Test: exact two-sided McNemar.

## Scope

Recomputed here: every C3 statistic below, from one published row per agent run. Copied, not recomputed: the retrieval counts at the end.
Not reproduced: the agent runs themselves (GPU, competition data), the verification of patches, and the retrieval experiment.

## Inputs

{files}

Validation: no errors. Warnings: {"; ".join(t["warnings"]) or "none"}.

## Sample

- {len(t["rows"])} runs. They are not {len(t["rows"])} independent tasks: {n} tasks x 2 arms = {2 * n} runs in repetition 1, and {r} of the same tasks x 2 arms = {second} runs in repetition 2.
- Main comparison: repetition 1, {n} tasks, paired by task.
- Exclusion rule for resolved rates: {len(t["blocked"])} tasks whose verification is blocked by missing test dependencies in the sandbox (`results/c3_unjudgeable_tasks.csv`) leave {j} judgeable tasks. The rule was found after the runs.

## Paired outcomes, all {n} tasks

Use this table for what the agent did. Its resolved row includes {len(t["blocked"])} tasks whose verification was blocked, so read the next table for resolved tasks.

{outcome_table(t["paired"])}

## Paired outcomes, {j} judgeable tasks

{outcome_table(t["judgeable"])}

## Time and tool calls, paired

{median_table(t["medians"])}

## Run-to-run variation, {r} repeated tasks

{change_table(repeated_rows(t))}

{zero_note(t["repeatability"])}

## Exploratory, post hoc

Not planned before the runs; see `reports/post_competition_analysis.md` for the reading and its limits.

{projects}

{project_use}

{overflow_table(t["overflow"])}

{use}

{ratios}

{per_resolved_line(t["per_resolved"])}

Time and tool calls on the repeated tasks, by repetition:

{median_table(t["times"])}

Resolved on the {j_repeated} judgeable repeated tasks, over their four runs:

{stability_table(t["stability"])}

{planning_line(next(r for r in t["judgeable"] if r["outcome"] == "resolved"))}

## Copied from the reports: retrieval counts

These need the competition's snapshots and are not recomputed here. The Kaggle notebook recomputes them.

{retrieval_table(t["retrieval"])}

## How to read this

{chr(10).join(f"- {line}" for line in reading(t))}
"""


def rounded(value):
    """Six significant digits: stable across platforms, and a small p-value does not become zero."""
    return float(f"{value:.6g}") if isinstance(value, float) else value


def write_csv(path, rows, columns=None):
    columns = columns or list(dict.fromkeys(c for r in rows for c in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows({k: rounded(v) for k, v in r.items()} for r in rows)


def named(rows):
    """Rows of paired_outcomes or paired_medians with the arm names in the column names."""
    rename = {"a": A, "b": B} | {f"{k}_{x}": f"{k}_{arm}" for k in ("only", "median", "n") for x, arm in (("a", A), ("b", B))}
    return [{rename.get(k, k): v for k, v in r.items()} for r in rows]


def write_all(t, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(summary(t), encoding="utf-8")
    write_csv(out / "paired_results.csv", named(t["paired"]))
    write_csv(out / "judgeable_results.csv", named(t["judgeable"]))
    write_csv(out / "paired_medians.csv", named(t["medians"]))
    write_csv(out / "time_by_repetition.csv", named(t["times"]))
    write_csv(out / "repeatability.csv", t["reliability"])
    write_csv(out / "project_breakdown.csv", t["projects"])
    write_csv(out / "overflow_and_resolution.csv", t["overflow"])
    write_csv(out / "resource_use.csv", t["resources"])


def main(argv):
    ap = argparse.ArgumentParser(description="Recompute the public statistics and figures from results/.")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "outputs", help="where to write (default: outputs/ in the repository)")
    ap.add_argument("--no-figures", action="store_true", help="write the tables only")
    a = ap.parse_args(argv)
    if a.output_dir.exists() and not a.output_dir.is_dir():
        ap.error(f"--output-dir {a.output_dir} is a file")
    try:
        t = compute()
    except (DataError, OSError) as e:
        print(f"reproduce_public: {e}", file=sys.stderr)
        return 1
    write_all(t, a.output_dir)
    if not a.no_figures:
        from generate_figures import generate  # imported here because it loads matplotlib

        generate(a.output_dir / "figures")
    resolved = next(r for r in t["judgeable"] if r["outcome"] == "resolved")
    print(f"{len(t['rows'])} runs, {len(t['keys'])} tasks, {len(t['judgeable_keys'])} judgeable; resolved {resolved['a']} vs {resolved['b']}, "
          f"difference {signed(100 * resolved['diff'])} pp {interval(100 * resolved['ci_low'], 100 * resolved['ci_high'])}, p = {p_value(resolved['mcnemar_p'])}")  # fmt: skip
    print(f"wrote {a.output_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
