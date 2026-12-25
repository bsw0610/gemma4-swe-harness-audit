"""Check a per-run result table (results/c3_run_rows.csv) and its exclusion list before anyone analyses them.

Standard library only. The rules describe the format and its internal logic; they hold no expected result of this study
(those are in tests/test_public_snapshot.py). Every rule reports the rows it concerns and none of them changes a row.

- error: the table cannot be analysed safely (missing column, wrong type, duplicate key, impossible combination, ...);
- warning: legitimate, but a reader should know (for example a task resolved by an empty patch).

Column meanings: results/README.md.
Run: uv run python analysis/validate_data.py [runs.csv] [--exclusions tasks.csv] [--arms base,out8k] [--tool-budget 100]
Exit status: 0 without errors, 1 with errors, 2 when a file cannot be read.
"""

import argparse
import collections
import csv
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS, EXCLUSIONS = ROOT / "results/c3_run_rows.csv", ROOT / "results/c3_unjudgeable_tasks.csv"

BOOLEANS = ("resolved", "overflow", "timeout", "tool_budget", "other_error", "empty_patch", "has_trace")
# Measured from the trace, so blank when has_trace is False.
TRACE_BOOLEANS = ("lost_edit", "edit_succeeded")
TRACE_COUNTS = ("edit_arg_errors", "max_prompt", "max_step_output", "second_step_output")
# Blank with a trace too: the event never happened in that run.
TRACE_STEPS = ("first_open_step", "first_see_lines_step")
COLUMNS = ("task", "arm", "rep", *BOOLEANS, "seconds", "tool_calls", *TRACE_BOOLEANS, *TRACE_COUNTS, *TRACE_STEPS)
TASK_ID = re.compile(r"[A-Za-z][\w.-]*_\d+")

Issue = collections.namedtuple("Issue", "level rule detail")


def read_table(path):
    """(header, rows as raw strings). Cells are not converted here, so the checks see what the file holds."""
    with open(path, newline="", encoding="utf-8-sig") as f:  # Excel saves a byte-order mark
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def parse_bool(text):
    """True or False for exactly "True" or "False", else None."""
    return {"True": True, "False": False}.get(text)


def parse_number(text, whole=False):
    """A finite number, or None. whole=True accepts integers only."""
    try:
        value = int(text) if whole else float(text)
        return value if math.isfinite(float(value)) else None
    except (TypeError, ValueError, OverflowError):  # OverflowError: a whole number too large for a float
        return None


def label(row):
    return f"{row.get('task')}/{row.get('arm')}/rep{row.get('rep')}"


def grouped(level, rule, labels, detail):
    """One issue for all rows that break one rule, or nothing."""
    labels = list(labels)
    shown = ", ".join(labels[:5]) + (f" and {len(labels) - 5} more" if len(labels) > 5 else "")
    return [Issue(level, rule, f"{detail}: {shown}")] if labels else []


def check_columns(header, rows):
    missing = [c for c in COLUMNS if c not in header]
    issues = [Issue("error", "columns", f"missing columns: {missing}")] if missing else []
    twice = sorted(c for c, n in collections.Counter(header).items() if n > 1)
    if twice:
        issues.append(Issue("error", "columns", f"column names that occur twice, so one of them is not read: {twice}"))
    extra = [c for c in header if c not in COLUMNS]
    if extra:
        issues.append(Issue("warning", "columns", f"columns without a rule: {extra}"))
    if not rows:
        issues.append(Issue("error", "empty", "the table has no rows"))
    ragged = [f"row {i}" for i, r in enumerate(rows, 2) if None in r or None in r.values()]
    return issues + grouped("error", "columns", ragged, "cells do not match the header")


def check_cells(rows):
    """Types, missing values and ranges, cell by cell."""
    bad = collections.defaultdict(list)
    for r in rows:
        name = label(r)
        if not TASK_ID.fullmatch(r["task"]):
            bad["task", "task id is not <project>_<number>"].append(name)
        rep = parse_number(r["rep"], whole=True)
        if rep is None or rep < 1:
            bad["rep", "repetition is not a whole number from 1"].append(name)
        for c in BOOLEANS:
            if parse_bool(r[c]) is None:
                bad[c, "not True or False"].append(name)
        for c, whole in (("seconds", False), ("tool_calls", True)):
            value = parse_number(r[c], whole)
            if value is None or value < 0:
                bad[c, "not a non-negative number"].append(name)
        traced = parse_bool(r["has_trace"])
        for c in (*TRACE_BOOLEANS, *TRACE_COUNTS, *TRACE_STEPS):
            if traced is False and r[c] != "":
                bad[c, "filled in although the run has no trace"].append(name)
            if not traced or (r[c] == "" and c in TRACE_STEPS):
                continue
            if c in TRACE_BOOLEANS:
                ok = parse_bool(r[c]) is not None
            else:
                value = parse_number(r[c], whole=True)
                ok = value is not None and value >= (1 if c in TRACE_STEPS else 0)
            if not ok:
                bad[c, "missing or invalid although the run has a trace"].append(name)
    return [i for (column, what), names in bad.items() for i in grouped("error", f"cell:{column}", names, what)]


def check_design(rows, arms=None):
    """Unique keys, known arms, consecutive repetitions, both arms for every task and repetition."""
    keys = collections.Counter((r["task"], r["arm"], int(r["rep"])) for r in rows)
    issues = grouped("error", "unique", ["/".join(map(str, k)) for k, n in keys.items() if n > 1], "repeated (task, arm, rep)")
    present = sorted({r["arm"] for r in rows})
    arms = sorted(arms or present)
    issues += grouped("error", "arm", [a for a in present if a not in arms], f"arm names outside {arms}")
    issues += grouped("error", "arm", [a for a in arms if a not in present], "expected arms without a run")
    if len(arms) < 2:
        issues.append(Issue("error", "arm", f"a paired design needs at least two arms, found {arms}"))
    reps = collections.defaultdict(set)
    for task, arm, rep in keys:
        reps[rep].add((task, arm))
    if sorted(reps) != list(range(1, len(reps) + 1)):
        issues.append(Issue("error", "rep", f"repetitions are not consecutive from 1: {sorted(reps)}"))
    for rep, have in sorted(reps.items()):
        gaps = sorted(f"{t}/{a}" for t in {t for t, _ in have} for a in arms if (t, a) not in have)
        issues += grouped("error", "pairing", gaps, f"rep {rep} lacks runs, so the task cannot be paired")
        if rep > 1:
            new = sorted({t for t, _ in have} - {t for t, _ in reps.get(1, ())})
            issues += grouped("error", "pairing", new, f"rep {rep} repeats tasks that rep 1 does not have")
    return issues


def check_logic(rows, tool_budget=100):
    """Combinations that the outcome definitions in c3_report.py and trace_metrics.py rule out."""
    rules = {
        "tool_budget must equal tool_calls >= %d" % tool_budget: lambda r: r["tool_budget"] != (r["tool_calls"] >= tool_budget),
        "a run ends with one error at most": lambda r: r["overflow"] + r["timeout"] + r["other_error"] > 1,
        "lost_edit needs an overflow and a successful edit": lambda r: r["lost_edit"] and not (r["overflow"] and r["edit_succeeded"]),
        "gold lines are shown by an opened gold file": lambda r: (
            r["first_see_lines_step"] is not None and (r["first_open_step"] is None or r["first_open_step"] > r["first_see_lines_step"])
        ),
        "a step number cannot exceed the number of tool calls": lambda r: (
            max(r["first_open_step"] or 0, r["first_see_lines_step"] or 0) > r["tool_calls"]
        ),
        "second_step_output cannot exceed max_step_output": lambda r: (r["second_step_output"] or 0) > (r["max_step_output"] or 0),
    }
    issues = []
    for text, broken in rules.items():
        issues += grouped("error", "logic", [label(r) for r in rows if broken(r)], text)
    empty = [label(r) for r in rows if r["resolved"] and r["empty_patch"]]
    return issues + grouped("warning", "logic", empty, "resolved with an empty patch, so the task passes unmodified")


def typed(row):
    """Raw strings to Python values; only called on rows that passed check_cells."""
    out = {"task": row["task"], "arm": row["arm"], "rep": int(row["rep"]), "seconds": float(row["seconds"])}
    out |= {c: parse_bool(row[c]) for c in (*BOOLEANS, *TRACE_BOOLEANS)}
    out |= {c: parse_number(row[c], whole=True) for c in ("tool_calls", *TRACE_COUNTS, *TRACE_STEPS)}
    return out


def check_exclusions(header, excluded, rows):
    """The exclusion list names existing tasks once each, and never one that a run resolved."""
    if not {"task", "reason"} <= set(header) or len(set(header)) < len(header):
        return [Issue("error", "exclusions", f"needs the columns task and reason, once each, has {header}")]
    ids = collections.Counter(r["task"] for r in excluded)
    tasks = {r["task"] for r in rows}
    issues = grouped("error", "exclusions", [t for t, n in ids.items() if n > 1], "listed twice")
    issues += grouped("error", "exclusions", [t for t in ids if t not in tasks], "not in the run table")
    issues += grouped("error", "exclusions", [r["task"] for r in excluded if not r["reason"]], "no reason given")
    solved = [label(r) for r in rows if r["task"] in ids and r["resolved"] == "True"]
    return issues + grouped("error", "exclusions", solved, "excluded as not verifiable, yet resolved")


def validate(runs_path, exclusions_path=None, arms=None, tool_budget=100):
    """(rows as raw strings, issues). Later checks are skipped when an earlier one makes them meaningless."""
    header, rows = read_table(runs_path)
    issues = check_columns(header, rows)
    if not any(i.level == "error" for i in issues):
        issues += check_cells(rows)
        if not any(i.level == "error" for i in issues):
            issues += check_design(rows, arms) + check_logic([typed(r) for r in rows], tool_budget)
        if exclusions_path:
            issues += check_exclusions(*read_table(exclusions_path), rows)
    return rows, issues


def main(argv):
    ap = argparse.ArgumentParser(description="Validate a per-run result table and its exclusion list.")
    ap.add_argument("runs", nargs="?", type=Path, default=RUNS)
    ap.add_argument("--exclusions", type=Path, help="CSV with task and reason (default: the bundled list for the bundled table)")
    ap.add_argument("--arms", default="", help="comma-separated arm names that must be present, and no others")
    ap.add_argument("--tool-budget", type=int, default=100, help="tool calls at which tool_budget is True (default 100)")
    a = ap.parse_args(argv)
    exclusions = a.exclusions or (EXCLUSIONS if a.runs == RUNS else None)
    try:
        rows, issues = validate(a.runs, exclusions, [x for x in a.arms.split(",") if x], a.tool_budget)
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        print(f"validate_data: {e}", file=sys.stderr)
        return 2
    for i in issues:
        print(f"{i.level.upper():7} {i.rule}: {i.detail}")
    errors = sum(i.level == "error" for i in issues)
    print(f"{len(rows)} rows, {len({r.get('task') for r in rows})} tasks: {errors} error(s), {len(issues) - errors} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
