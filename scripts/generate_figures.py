"""Draw the README figures as SVG from the published tables, once for light and once for dark pages.

- retrieval_hits: published aggregate counts (results/published_retrieval_hits.csv), copied from the reports;
- outcome_counts, paired_effects, repeatability: recomputed from results/c3_run_rows.csv with the functions in analysis/.
No result is written in this file, but the axis ranges and the names of the arms are fixed. The output is deterministic: fixed seed, no timestamp, text drawn as outlines.
Run: uv run python scripts/generate_figures.py [--output-dir assets]
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from c3_report import BOOT, DataError, index_rows, load_csv, paired_keys, paired_outcomes, repeatability  # noqa: E402

RUNS = ROOT / "results/c3_run_rows.csv"
BLOCKED = ROOT / "results/c3_unjudgeable_tasks.csv"
RETRIEVAL = ROOT / "results/published_retrieval_hits.csv"
BASE, TREATED = "base", "out8k"
ARM_LABEL = {BASE: "base (max output 16,384 tokens)", TREATED: "out8k (max output 8,192 tokens)"}

# One blue and one orange per theme, checked for colour-vision deficiency and contrast on that theme's surface.
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", muted="#5f5f5f", grid="#e3e3e3", rest="#a9b4c0", base="#257de0", out8k="#f47230"),
    "dark": dict(surface="#0d1117", ink="#efefef", muted="#a3a9b1", grid="#2a3038", rest="#5d6874", base="#338ced", out8k="#e76624"),
}
OUTCOME_LABEL = {
    "overflow": "Context overflow",
    "empty_patch": "Empty patch",
    "timeout": "30-minute timeout",
    "tool_budget": "Tool budget used up",
    "resolved": "Resolved",
}
OPERATIONAL = ("overflow", "empty_patch", "timeout", "tool_budget")
WIDTH = 8.4


def load_study():
    """(rows indexed by (task, rep, arm), tasks whose verification is blocked)."""
    with open(BLOCKED, newline="", encoding="utf-8-sig") as f:
        return index_rows(load_csv(RUNS)), {r["task"] for r in csv.DictReader(f)}


def main_table(by, leave_out=()):
    keys, unpaired = paired_keys(by, BASE, TREATED, 1)
    if unpaired:
        raise DataError(f"tasks without both arms: {unpaired}")
    return {r["outcome"]: r for r in paired_outcomes(by, [k for k in keys if k[0] not in leave_out], BASE, TREATED)}


def signed(x):
    return f"{x:+.1f}".replace("-", "\u2212")


def new_figure(theme, height, title, subtitle, **subplots):
    fig, axes = plt.subplots(figsize=(WIDTH, height), facecolor=theme["surface"], **subplots)
    fig.text(0.012, 1 - 0.13 / height, title, color=theme["ink"], fontsize=12, fontweight="bold", va="top")
    fig.text(0.012, 1 - 0.40 / height, subtitle, color=theme["muted"], fontsize=9, va="top")
    for ax in fig.axes:
        ax.set_facecolor(theme["surface"])
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=theme["grid"], linewidth=0.8)
        ax.tick_params(colors=theme["muted"], labelsize=9, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    return fig, axes


def name_rows(ax, theme, positions, labels):
    ax.set_yticks(positions, labels)
    for text in ax.get_yticklabels():
        text.set(color=theme["ink"], fontsize=9.5)


def wrap(label, limit=34):
    """Break a method name once, after a comma or before a bracket, so that it fits the label column."""
    if len(label) <= limit:
        return label
    for mark, cut in ((", ", 2), (" (", 1)):
        if mark in label:
            i = label.index(mark) + cut
            return f"{label[:i].rstrip()}\n{wrap(label[i:], limit)}"
    return label


def retrieval_hits(theme):
    with open(RETRIEVAL, newline="") as f:
        rows = list(csv.DictReader(f))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    ks = sorted({int(r["k"]) for r in rows})
    sizes = {int(r["n"]) for r in rows}
    if len(sizes) != 1:
        raise DataError(f"methods were measured on different numbers of tasks: {sorted(sizes)}")
    n = sizes.pop()
    share = {(r["method"], int(r["k"])): 100 * int(r["hits"]) / n for r in rows}
    fig, axes = new_figure(
        theme, 3.75, "A plain BM25 baseline reaches the code to fix more often than the harness tools",
        f"Share of {n} tasks with at least one correct function or class among the first k candidates (published aggregate counts)",
        ncols=len(ks), sharey=True,
    )  # fmt: skip
    last = len(methods) - 1
    for ax, k in zip(axes, ks):
        for i, m in enumerate(methods):
            ax.barh(last - i, share[m, k], height=0.5, color=theme["base"] if m.startswith("BM25") else theme["rest"])
            ax.text(share[m, k] + 2.5, last - i, f"{share[m, k]:.0f}%", va="center", color=theme["ink"], fontsize=9.5)
        ax.set_xlim(0, 105)
        ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
        ax.set_title(f"Hit@{k}", loc="left", color=theme["ink"], fontsize=10.5)
        ax.axvline(0, color=theme["muted"], linewidth=0.8)
    name_rows(axes[0], theme, range(last, -1, -1), [wrap(m) for m in methods])
    fig.subplots_adjust(left=0.335, right=0.985, top=0.765, bottom=0.08, wspace=0.16)
    return fig


def outcome_counts(theme):
    table = main_table(load_study()[0])
    n = table[OPERATIONAL[0]]["n"]
    fig, ax = new_figure(
        theme, 3.5, "Halving the output limit removed the context overflows and most empty patches",
        f"Runs per outcome in the main experiment, one run per task and arm (n = {n} tasks in each arm; outcomes can overlap)",
    )  # fmt: skip
    last = len(OPERATIONAL) - 1
    for i, o in enumerate(OPERATIONAL):
        for arm, value, dy in ((BASE, table[o]["a"], 0.19), (TREATED, table[o]["b"], -0.19)):
            ax.barh(last - i + dy, value, height=0.34, color=theme[arm])
            ax.text(value + 0.35, last - i + dy, str(value), va="center", color=theme["ink"], fontsize=9.5)
    ax.set_xlim(0, 32)
    ax.axvline(0, color=theme["muted"], linewidth=0.8)
    ax.set_xlabel(f"Runs (of {n})", color=theme["muted"], fontsize=9)
    name_rows(ax, theme, range(last, -1, -1), [OUTCOME_LABEL[o] for o in OPERATIONAL])
    ax.legend(
        handles=[Patch(color=theme[a], label=ARM_LABEL[a]) for a in (BASE, TREATED)],
        loc="lower right", frameon=False, labelcolor=theme["ink"], fontsize=9, handlelength=1, handleheight=1,
    )  # fmt: skip
    fig.subplots_adjust(left=0.185, right=0.985, top=0.83, bottom=0.135)
    return fig


def paired_effects(theme):
    by, blocked = load_study()
    everyone, judgeable = main_table(by), main_table(by, blocked)
    groups = [
        (f"What the agent did: all {everyone['overflow']['n']} tasks", [everyone[o] for o in OPERATIONAL], "o", theme["base"]),
        (f"Did the fix pass: {judgeable['resolved']['n']} judgeable tasks", [judgeable["resolved"]], "D", theme["out8k"]),
    ]
    fig, ax = new_figure(
        theme, 3.95, "The overflow effect is clear; the effect on resolved tasks is not",
        "Paired difference, out8k \u2212 base, in percentage points, with 95% task-bootstrap intervals " f"({BOOT:,} draws)",
    )  # fmt: skip
    y, ticks, names = 0.0, [], []
    for heading, rows, marker, color in groups:
        ax.text(-0.478, y, heading, transform=ax.get_yaxis_transform(), color=theme["ink"], fontsize=9.5, fontweight="bold", va="center")
        for r in rows:
            y -= 1
            d, lo, hi = (100 * r[k] for k in ("diff", "ci_low", "ci_high"))
            ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(d, y, marker=marker, markersize=8, color=color, markeredgecolor=theme["surface"], markeredgewidth=1.2)
            ax.text(1.02, y, f"{signed(d)} [{signed(lo)}, {signed(hi)}]", transform=ax.get_yaxis_transform(),
                    color=theme["ink"], fontsize=9, va="center")  # fmt: skip
            ticks.append(y)
            names.append(f"{OUTCOME_LABEL[r['outcome']]} ({r['a']} \u2192 {r['b']})")
        y -= 1.25
    ax.axvline(0, color=theme["ink"], linewidth=1.3)
    ax.text(0, 0, " no difference", color=theme["muted"], fontsize=8.5, va="center")
    ax.set_xlim(-35, 20)
    ax.set_ylim(y + 0.7, 0.6)
    ax.set_xticks(range(-30, 21, 10), [str(v).replace("-", "\u2212") if v <= 0 else f"+{v}" for v in range(-30, 21, 10)])
    for x, side, text in ((-1, "right", "\u2190 fewer runs with out8k"), (1, "left", "more runs with out8k \u2192")):
        ax.text(x, -0.1, text, transform=ax.get_xaxis_transform(), ha=side, va="top", color=theme["muted"], fontsize=9)
    name_rows(ax, theme, ticks, names)
    fig.subplots_adjust(left=0.262, right=0.785, top=0.86, bottom=0.12)
    return fig


def repeatability_rates(theme):
    by, blocked = load_study()
    judgeable = {k: r for k, r in by.items() if k[0] not in blocked}
    cells = []
    for rows, outcome in ((judgeable, "resolved"), (by, "overflow")):
        _, incomplete, found = repeatability(rows, BASE, TREATED, (outcome,))
        if incomplete:
            raise DataError(f"incomplete second repetition: {incomplete}")
        cells += found
    size = {c["outcome"]: c["n"] for c in cells}
    outcomes = list(dict.fromkeys(c["outcome"] for c in cells))
    names = list(dict.fromkeys(c["comparison"] for c in cells))
    within = [n for n in names if "rep1 vs rep2" in n]
    labels = {n: n.replace(" rep1 vs rep2", ", rep 1 vs rep 2").replace("(rep", "(rep ") for n in names}
    fig, axes = new_figure(
        theme, 3.35, "On resolved tasks, two runs of one arm disagree about as often as the two arms do",
        "Share of repeated tasks whose outcome differs between two single runs, with 95% task-bootstrap intervals (none for a count of 0)",
        ncols=len(outcomes), sharey=True,
    )  # fmt: skip
    last = len(names) - 1
    for ax, o in zip(axes, outcomes):
        for c in (c for c in cells if c["outcome"] == o):
            y = last - names.index(c["comparison"])
            same = c["comparison"] in within
            color = theme["base"] if same else theme["out8k"]
            ax.plot([100 * c["ci_low"], 100 * c["ci_high"]], [y, y], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(100 * c["rate"], y, marker="o" if same else "D", markersize=8, color=color, markeredgecolor=theme["surface"],
                    markeredgewidth=1.2)  # fmt: skip
            ax.text(100 * c["rate"], y + 0.24, f"{c['changed']}/{c['n']}", ha="center", color=theme["ink"], fontsize=9)
        ax.set_xlim(-2, 51)
        ax.set_ylim(-0.5, last + 0.6)
        ax.set_xticks([0, 10, 20, 30, 40, 50], ["0", "10", "20", "30", "40", "50%"])
        ax.axvline(0, color=theme["muted"], linewidth=0.8)
        ax.set_title(
            f"{OUTCOME_LABEL[o]}: {size[o]} {'judgeable ' if o == 'resolved' else ''}tasks", loc="left", color=theme["ink"], fontsize=10.5
        )
    name_rows(axes[0], theme, range(last, -1, -1), [labels[n] for n in names])
    keys = ((theme["base"], "o", "same arm, repeated"), (theme["out8k"], "D", "different arms, same repetition"))
    fig.legend(
        handles=[Line2D([], [], color=c, marker=m, markersize=7, linewidth=2, label=t) for c, m, t in keys],
        loc="lower center", bbox_to_anchor=(0.6, 0), ncols=2, frameon=False, labelcolor=theme["ink"], fontsize=9,
    )  # fmt: skip
    fig.subplots_adjust(left=0.215, right=0.975, top=0.745, bottom=0.185, wspace=0.14)
    return fig


FIGURES = {
    "retrieval_hits": retrieval_hits,
    "outcome_counts": outcome_counts,
    "paired_effects": paired_effects,
    "repeatability": repeatability_rates,
}


def generate(output_dir):
    """Write every figure in both themes and return the paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context({"font.family": "DejaVu Sans", "svg.fonttype": "path", "svg.hashsalt": "gemma4-swe-harness-audit"}):
        for name, draw in FIGURES.items():
            for theme, colors in THEMES.items():
                fig = draw(colors)
                path = output_dir / f"{name}_{theme}.svg"
                fig.savefig(path, facecolor=colors["surface"], metadata={"Date": None, "Creator": None})
                plt.close(fig)
                paths.append(path)
    return paths


def main(argv):
    ap = argparse.ArgumentParser(description="Draw the README figures from the published tables.")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "assets")
    for path in generate(ap.parse_args(argv).output_dir):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
