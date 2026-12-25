"""C3 report: paired comparison of two agent arms from colab/c3_run.py output.

Input: a run directory laid out like the Colab OUT folder: c3_runs.jsonl and <arm>/rep<k>/traces/trace_<id>.json
(a flat folder of trace_<id>_<arm>.json files, as in work/c3/pilot/, is also accepted). Gold comes from data/raw/tasks.jsonl.
Outcome definitions (per run):
- overflow: error contains "ContextWindowExceeded" (vLLM rejected prompt + max_output_tokens > max_model_len);
- timeout: error contains "session timeout"; tool_budget: tool_calls >= 100 (official budget); other_error: any other error;
- resolved: official verification (Colab environment); empty_patch: patch_chars == 0;
- lost_edit (printed as gold_edit_then_overflow): overflow and the trace shows an edit of a gold file before the failure.
  This is "work in progress was discarded", not "a correct fix was discarded";
- edit_arg_errors: tool responses with "mandatory input parameters are not present" (harness tool-call parsing failures).
Paired analysis over tasks with both arms present: difference in proportions (B - A) with a task bootstrap 95% CI
(10,000 draws, seed 0, as in C1/C2) and an exact McNemar test on discordant pairs; for seconds and tool calls, the median
of per-task differences (B - A) with a task bootstrap 95% CI.
Run: uv run python analysis/c3_report.py <run_dir> [armA armB] [--exclude id,id] [--rep 1]
With a second repetition present, also prints within-arm rep1-vs-rep2 discordance (run-to-run variation).

Input problems stop the report instead of changing a number quietly: duplicate (task, arm, rep) rows, unknown arms or
repetitions and malformed CSV cells are errors (exit status 2). Tasks that lack one arm are left out of the pairing and
named on stderr, as are --exclude ids that match no row and outcomes that a repetition does not have.
The functions above report() are shared with scripts/reproduce_public.py, so there is one implementation of each statistic.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace_metrics import flatten, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BOOT, SEED = 10_000, 0


class DataError(ValueError):
    """The input cannot be analysed as it is; the message names the row, arm or repetition."""


def note(message):
    print(f"c3_report: {message}", file=sys.stderr)


TEXT = ("task", "arm")
FLAGS = ("resolved", "overflow", "timeout", "tool_budget", "other_error", "empty_patch", "has_trace", "lost_edit", "edit_succeeded")
REQUIRED = ("task", "arm", "rep", "resolved", "overflow", "timeout", "tool_budget", "empty_patch", "seconds", "tool_calls", "has_trace")


def load_csv(path):
    """results/c3_run_rows.csv (written by c3_export_rows.py): same rows as load(), no traces needed."""
    def val(k, v, line):
        if v is None:
            raise DataError(f"{path}, line {line}: fewer cells than the header, {k!r} is missing")
        if v == "":
            return None
        if k in TEXT:
            return v
        if k in FLAGS and v in ("True", "False"):
            return v == "True"
        least = 1 if k == "rep" else 0
        try:
            number = None if k in FLAGS else float(v) if k == "seconds" else int(v)
            sound = number is not None and math.isfinite(float(number)) and number >= least
        except (ValueError, OverflowError):  # OverflowError: a whole number too large for a float
            sound = False
        if not sound:
            kind = "True or False" if k in FLAGS else f"a number of at least {least}" if k == "seconds" else f"a whole number of at least {least}"
            raise DataError(f"{path}, line {line}: column {k!r} holds {v!r}, expected {kind} or nothing")
        return number
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise DataError(f"{path}: missing columns {missing}")
        if len(set(reader.fieldnames)) < len(reader.fieldnames):
            raise DataError(f"{path}: a column name occurs twice")
        rows = []
        for r in reader:
            if None in r:
                raise DataError(f"{path}, line {reader.line_num}: more cells than the header")
            rows.append({k: val(k, v, reader.line_num) for k, v in r.items()})
            blank = [c for c in REQUIRED if rows[-1][c] is None and c not in ("seconds", "tool_calls")]
            if blank:
                raise DataError(f"{path}, line {reader.line_num}: empty {blank}")
    return [{k: v for k, v in r.items() if v is not None or k in ("seconds", "tool_calls", "first_open_step", "first_see_lines_step")} for r in rows]


def drop_superseded(runs):
    """colab/c3_run.py appends a new row when it retries a run that ended in a harness error; keep the retry, not the failure."""
    def key(r):
        return r["task"], r["rep"], r["arm"]

    finished = {key(r) for r in runs if r.get("resolved") is not None}
    last_failure = {key(r): i for i, r in enumerate(runs) if r.get("resolved") is None}
    kept = [r for i, r in enumerate(runs) if r.get("resolved") is not None or (key(r) not in finished and last_failure[key(r)] == i)]
    if len(kept) < len(runs):
        note(f"{len(runs) - len(kept)} harness-error row(s) superseded by a later attempt")
    failed = sorted(f"{r['task']}/{r['arm']}/rep{r['rep']}" for r in kept if r.get("resolved") is None)
    if failed:
        note(f"{len(failed)} run(s) ended in a harness error and count as unresolved with an empty patch: {failed}")
    return kept


def load(run_dir):
    if run_dir.suffix == ".csv":
        return load_csv(run_dir)
    runs = drop_superseded([json.loads(l) for l in open(run_dir / "c3_runs.jsonl") if l.strip()])
    patches = {json.loads(l)["instance_id"]: json.loads(l)["patch"] for l in open(ROOT / "data/raw/tasks.jsonl")}
    out = []
    for r in runs:
        cands = [run_dir / r["arm"] / f"rep{r['rep']}" / "traces" / f"trace_{r['task']}.json",
                 *([run_dir / f"trace_{r['task']}_{r['arm']}.json"] if r["rep"] == 1 else [])]  # no repetition in the flat name
        tp = next((p for p in cands if p.exists()), None)
        err = r.get("error") or r.get("harness_error") or ""
        row = dict(task=r["task"], arm=r["arm"], rep=r["rep"], resolved=bool(r.get("resolved")),
                   overflow="ContextWindowExceeded" in err, timeout="session timeout" in err,
                   tool_budget=(r.get("tool_calls") or 0) >= 100, empty_patch=(r.get("patch_chars") or 0) == 0,
                   seconds=r.get("agent_seconds"), tool_calls=r.get("tool_calls"), has_trace=tp is not None)
        row["other_error"] = bool(err) and not (row["overflow"] or row["timeout"])
        if tp:
            try:
                atif = json.loads(tp.read_text())
                m = metrics(atif, patches[r["task"]])
            except ValueError as e:  # json.JSONDecodeError is a ValueError
                raise DataError(f"{tp}: {e}") from None
            row["lost_edit"] = row["overflow"] and m["first_edit_step"] is not None
            row["first_open_step"] = m["first_open_step"]
            row["first_see_lines_step"] = m["first_see_lines_step"]
            row["edit_arg_errors"] = sum("mandatory input parameters are not present" in (c["result"] or "")
                                         for c in flatten(atif))
        out.append(row)
    return out


def index_rows(rows):
    """{(task, rep, arm): row}; a repeated key is an error, because keeping either row would change the result silently."""
    by = {}
    for r in rows:
        key = (r["task"], r["rep"], r["arm"])
        if key in by:
            raise DataError(f"duplicate row for task {key[0]!r}, arm {key[2]!r}, rep {key[1]}")
        by[key] = r
    return by


def paired_keys(by, A, B, rep):
    """(sorted (task, rep) keys with both arms, sorted tasks of this repetition that lack one arm)."""
    have = {arm: {t for t, k, a in by if k == rep and a == arm} for arm in (A, B)}
    return [(t, rep) for t in sorted(have[A] & have[B])], sorted(have[A] ^ have[B])


def boot_ci(x, stat=np.mean):
    """95% percentile interval of `stat` over a task bootstrap (BOOT draws, SEED); `x` holds one value or one row per task."""
    x = np.asarray(x, float)
    if not len(x):
        raise DataError("no tasks to resample")
    idx = np.random.default_rng(SEED).integers(0, len(x), size=(BOOT, len(x)))
    s = stat(x[idx], axis=1)
    return np.percentile(s, 2.5), np.percentile(s, 97.5)


def boot_diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) != len(b) or not len(a):
        raise DataError(f"a paired difference needs two equally long, non-empty lists (got {len(a)} and {len(b)})")
    idx = np.random.default_rng(SEED).integers(0, len(a), size=(BOOT, len(a)))
    d = b[idx].mean(1) - a[idx].mean(1)
    return b.mean() - a.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def mcnemar_exact(a, b):
    if len(a) != len(b):
        raise DataError(f"McNemar's test needs paired lists (got {len(a)} and {len(b)})")
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return n01, n10, min(1.0, 2 * p)


def discord(x, y):
    """(n, number of discordant pairs, rate, task-bootstrap 95% CI of the rate)."""
    if len(x) != len(y):
        raise DataError(f"discordance needs paired lists (got {len(x)} and {len(y)})")
    d = np.array([bool(a) != bool(b) for a, b in zip(x, y)], float)
    return (len(d), int(d.sum()), d.mean(), *boot_ci(d))


OUTCOMES = ("resolved", "overflow", "timeout", "tool_budget", "other_error", "empty_patch", "lost_edit")
CONTINUOUS = ("seconds", "tool_calls", "first_open_step", "first_see_lines_step", "edit_arg_errors")


def paired_outcomes(by, keys, A, B):
    """One dict per binary outcome present for every paired run: counts, difference B - A with its CI, McNemar."""
    out = []
    for o in OUTCOMES:
        if any(o not in by[(t, k, arm)] for t, k in keys for arm in (A, B)):
            continue
        a = [bool(by[(t, k, A)][o]) for t, k in keys]
        b = [bool(by[(t, k, B)][o]) for t, k in keys]
        d, lo, hi = boot_diff(a, b)
        n01, n10, p = mcnemar_exact(a, b)
        out.append(dict(outcome=o, n=len(a), a=sum(a), b=sum(b), diff=d, ci_low=lo, ci_high=hi, only_b=n01, only_a=n10, mcnemar_p=p))
    return out


def paired_medians(by, keys, A, B):
    """One dict per continuous measure: medians by arm, and for seconds and tool calls the median paired difference with its CI."""
    out = []
    for o in CONTINUOUS:
        va = [by[(t, k, A)].get(o) for t, k in keys]
        vb = [by[(t, k, B)].get(o) for t, k in keys]
        pa = [x for x in va if x is not None]
        pb = [x for x in vb if x is not None]
        if not (pa and pb):
            continue
        row = dict(measure=o, median_a=np.median(pa), median_b=np.median(pb), n_a=len(pa), n_b=len(pb))
        d = np.array([y - x for x, y in zip(va, vb) if x is not None and y is not None], float)
        if o in ("seconds", "tool_calls") and len(d):
            lo, hi = boot_ci(d, np.median)
            row.update(n_pairs=len(d), median_diff=np.median(d), ci_low=lo, ci_high=hi)
        out.append(row)
    return out


def repeatability(by, A, B, outcomes=("resolved", "overflow")):
    """(tasks with both reps of both arms, tasks with an incomplete second repetition, one dict per outcome and comparison)."""
    second = {t for t, k, _ in by if k == 2}
    tasks = sorted(t for t in second if all((t, r, arm) in by for r in (1, 2) for arm in (A, B)))
    out = []
    for o in outcomes if tasks else ():
        for name, (r1, a1), (r2, a2) in ((f"{A} rep1 vs rep2", (1, A), (2, A)), (f"{B} rep1 vs rep2", (1, B), (2, B)),
                                         (f"{A} vs {B} (rep1)", (1, A), (1, B)), (f"{A} vs {B} (rep2)", (2, A), (2, B))):
            x = [by[(t, r1, a1)][o] for t in tasks]
            y = [by[(t, r2, a2)][o] for t in tasks]
            n, k, rate, lo, hi = discord(x, y)
            out.append(dict(outcome=o, comparison=name, n=n, changed=k, rate=rate, ci_low=lo, ci_high=hi, first=sum(map(bool, x)),
                            second=sum(map(bool, y)), only_first=sum(bool(p) and not q for p, q in zip(x, y)),
                            only_second=sum(bool(q) and not p for p, q in zip(x, y))))
    return tasks, sorted(second - set(tasks)), out


def report(argv):
    ap = argparse.ArgumentParser(description="Paired comparison of two agent arms.")
    ap.add_argument("run_dir", type=Path, help="run directory with c3_runs.jsonl, or results/c3_run_rows.csv")
    ap.add_argument("arms", nargs="*", help="two arm names, A then B; default: the two arms in the data")
    ap.add_argument("--exclude", default="", help="comma-separated task ids to leave out")
    ap.add_argument("--rep", type=int, default=1, help="repetition used for the between-arm comparison")
    a_ = ap.parse_args(argv)
    if len(a_.arms) not in (0, 2):
        ap.error(f"give two arms or none, got {a_.arms}")
    exclude = {x.strip() for x in a_.exclude.split(",")} - {""}
    if not a_.run_dir.exists():
        raise DataError(f"no such file or directory: {a_.run_dir}")
    loaded = load(a_.run_dir)
    if not loaded:
        raise DataError(f"{a_.run_dir} holds no runs")
    unknown = sorted(exclude - {r["task"] for r in loaded})
    if unknown:
        note(f"--exclude ids that match no row: {unknown}")
    present = sorted({r["arm"] for r in loaded})
    if not a_.arms and len(present) != 2:
        raise DataError(f"the data holds arms {present}; name the two to compare")
    A, B = a_.arms or present
    if A == B or not {A, B} <= set(present):
        raise DataError(f"cannot compare {A!r} with {B!r}; arms in the data: {present}")
    all_rows = [r for r in loaded if r["task"] not in exclude]
    by = index_rows(all_rows)
    keys, unpaired = paired_keys(by, A, B, a_.rep)
    if unpaired:
        note(f"{len(unpaired)} task(s) of rep {a_.rep} lack one arm and are left out of the pairing: {unpaired}")
    if not keys:
        raise DataError(f"no task has both arms in rep {a_.rep}; repetitions in the data: {sorted({r['rep'] for r in loaded})}")
    print(f"run dir {a_.run_dir}; arms A={A} B={B}; rep {a_.rep}; paired tasks = {len(keys)}; "
          f"traces present {sum(r['has_trace'] for r in all_rows)}/{len(all_rows)}; excluded {sorted(exclude)}")
    print(f"\n{'outcome':16} {A:>12} {B:>12}   diff B-A [95% CI]        discordant(A0B1,A1B0)  McNemar p")
    table = paired_outcomes(by, keys, A, B)
    absent = [o for o in OUTCOMES if o not in {r["outcome"] for r in table}]
    if absent:
        note(f"not available for every run of rep {a_.rep}, so not shown: {absent}")
    for r in table:
        label = "gold_edit_then_overflow" if r["outcome"] == "lost_edit" else r["outcome"]
        print(f"{label:16} {r['a']:>5}/{r['n']:<6} {r['b']:>5}/{r['n']:<6}   {r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"
              f"      ({r['only_b']}, {r['only_a']})              {r['mcnemar_p']:.3f}")
    for r in paired_medians(by, keys, A, B):
        line = f"{r['measure']:16} median {r['median_a']:>8.1f} {r['median_b']:>8.1f}   (n {r['n_a']}, {r['n_b']})"
        if "median_diff" in r:
            line += f"   paired median diff B-A {r['median_diff']:+.1f} [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}]"
        print(line)

    # Repeatability: same arm, rep 1 vs rep 2, compared with between-arm discordance (rep 1) on the same tasks.
    rep_tasks, incomplete, cells = repeatability(by, A, B)
    if incomplete:
        note(f"{len(incomplete)} task(s) with an incomplete second repetition are left out of the repeatability block: {incomplete}")
    if rep_tasks:
        print(f"\nrepeatability on {len(rep_tasks)} tasks with both reps of both arms "
              f"(discordant runs / tasks, rate [95% CI])")
        for c in cells:
            print(f"  {c['outcome']:9} {c['comparison']:24} {c['changed']:>3}/{c['n']:<4} {c['rate']:.3f} [{c['ci_low']:.3f}, {c['ci_high']:.3f}]")
    return 0


def main(argv):
    try:
        return report(argv)
    except (DataError, OSError) as e:
        note(f"error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
