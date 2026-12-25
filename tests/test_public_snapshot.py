"""The published numbers of this study, recomputed from results/. A change here means that data or a definition changed.

Expected values live only in this file. The validator and the analysis code hold rules and formulas, not results.
"""

import collections
import csv
import hashlib
import re
import statistics
import unittest

import support
import c3_report as c3  # found through the path that support adds
import post_competition as post
import reproduce_public as repro

# The published tables, byte for byte. They are data: correct an error in a new file, not here.
SHA256 = {
    "results/c3_run_rows.csv": "9997cd3ad03615c04e7098099217c48d31746ac197ee82b2a0ce3db79a392a99",
    "results/c3_unjudgeable_tasks.csv": "81468a6f2dfbe6eff0f6a280f92a3d954982677791149d1d35ce0e1513c216cc",
}


def cells(path, first_cell):
    """Cells of the Markdown table row in `path` that starts with `first_cell`."""
    for line in (support.ROOT / path).read_text(encoding="utf-8").splitlines():
        parts = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and parts[0] == first_cell:
            return parts[1:]
    raise AssertionError(f"{path} has no table row {first_cell!r}")


class Snapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = repro.compute()

    def outcome(self, table, name):
        return next(r for r in self.t[table] if r["outcome"] == name)

    def test_source_tables_are_unchanged(self):
        for path, digest in SHA256.items():
            self.assertEqual(hashlib.sha256((support.ROOT / path).read_bytes()).hexdigest(), digest, path)

    def test_sample(self):
        rows, blocked = self.t["rows"], self.t["blocked"]
        self.assertEqual(len(rows), 320)
        self.assertEqual(collections.Counter(r["rep"] for r in rows), {1: 240, 2: 80})
        self.assertEqual((len({r["task"] for r in rows}), len(self.t["repeated"])), (120, 40))
        self.assertEqual((len(blocked), len(self.t["judgeable_keys"])), (40, 80))
        self.assertEqual(sum(r["task"] in blocked for r in rows), 112)
        self.assertFalse(any(r["resolved"] for r in rows if r["task"] in blocked))

    def test_tasks_are_the_first_ones_of_the_random_order(self):
        order = (support.ROOT / "colab/c3_tasks.txt").read_text().split()
        self.assertEqual({r["task"] for r in self.t["rows"]}, set(order[5:125]))
        self.assertEqual(set(self.t["repeated"]), set(order[5:45]))

    def test_outcomes_all_tasks(self):
        want = {
            "overflow": (26, 0, 0, 26), "empty_patch": (29, 2, 0, 27), "lost_edit": (10, 0, 0, 10), "resolved": (29, 34, 7, 2),
            "timeout": (1, 4, 4, 1), "tool_budget": (9, 12, 6, 3), "other_error": (0, 0, 0, 0),
        }  # fmt: skip
        self.assertEqual({r["outcome"]: (r["a"], r["b"], r["only_b"], r["only_a"]) for r in self.t["paired"]}, want)

    def test_outcomes_judgeable_tasks(self):
        got = {r["outcome"]: (r["a"], r["b"], r["only_b"], r["only_a"]) for r in self.t["judgeable"]}
        self.assertEqual(
            [got[o] for o in ("resolved", "overflow", "empty_patch", "lost_edit")],
            [(29, 34, 7, 2), (15, 0, 0, 15), (17, 2, 0, 15), (2, 0, 0, 2)],
        )
        r = self.outcome("judgeable", "resolved")
        self.assertEqual([round(100 * r[k], 2) for k in ("diff", "ci_low", "ci_high")], [6.25, -1.25, 13.75])
        self.assertAlmostEqual(r["mcnemar_p"], 0.1797, places=4)

    def test_without_the_task_that_passes_unmodified(self):
        by, keys = self.t["by"], [k for k in self.t["judgeable_keys"] if k[0] != "fastapi_14851"]
        self.assertEqual([len(keys), *(sum(by[t, k, arm]["resolved"] for t, k in keys) for arm in ("base", "out8k"))], [79, 28, 33])

    def test_run_to_run_variation(self):
        got = {(c["outcome"], c["comparison"]): c["changed"] for c in self.t["repeatability"]}
        names = ("base rep1 vs rep2", "out8k rep1 vs rep2", "base vs out8k (rep1)", "base vs out8k (rep2)")
        self.assertEqual([got["resolved", n] for n in names], [4, 3, 3, 6])
        self.assertEqual([got["overflow", n] for n in names], [12, 0, 9, 7])

        judgeable = [(r["changed"], r["n"]) for r in self.t["reliability"] if r["scope"] == "judgeable"]
        self.assertEqual(judgeable, [(4, 24), (3, 24), (3, 24), (6, 24)])

    def test_first_read_of_a_gold_file(self):
        for arm, runs in (("base", 113), ("out8k", 111)):
            steps = [r["first_open_step"] for r in self.t["rows"] if (r["rep"], r["arm"]) == (1, arm) and r["first_open_step"] is not None]
            self.assertEqual((len(steps), statistics.median(steps)), (runs, 3))

    def test_post_hoc_tables(self):
        projects = {r["project"]: r for r in self.t["projects"]}
        keys = ("tasks", "judgeable", "resolved_base", "resolved_out8k", "overflow_base", "overflow_out8k")
        self.assertEqual({p: tuple(r[k] for k in keys) for p, r in projects.items()}, {
            "fastapi": (62, 30, 13, 17, 14, 0), "rich": (44, 44, 13, 14, 11, 0), "requests": (13, 5, 3, 3, 0, 0),
            "httpx": (1, 1, 0, 0, 1, 0), "all": (120, 80, 29, 34, 26, 0),
        })  # fmt: skip
        self.assertEqual(
            [tuple(r.values())[1:] for r in self.t["overflow"]], [(7, 2, 5), (2, 0, 2), (27, 0, 27), (44, 13, 31), (80, 15, 65)]
        )
        self.assertEqual([r["tasks"] for r in self.t["stability"]], [9, 3, 2, 2, 8])
        signs = [(r["rep"], r["median_diff"] > 0) for r in self.t["times"] if r["measure"] == "seconds"]
        self.assertEqual(signs, [(1, True), (2, False)])

    def test_facts_quoted_in_the_post_hoc_report(self):
        rows, blocked = self.t["rows"], self.t["blocked"]
        main = [r for r in rows if r["rep"] == 1]
        errors = {(r["task"], r["arm"]): r["edit_arg_errors"] for r in main}
        self.assertEqual((sum(v for (_, a), v in errors.items() if a == "out8k"), errors["rich_3063", "out8k"]), (251, 131))
        self.assertEqual(sum(r["edit_arg_errors"] > r["tool_calls"] for r in main), 4)
        self.assertEqual({r["task"] for r in rows if r["resolved"] and r["empty_patch"]}, {"fastapi_14851"})
        solved = {r["task"] for r in rows if r["resolved"]}
        self.assertEqual(80 - len(solved), 42)
        fastapi = [r for r in main if r["arm"] == "base" and r["task"].startswith("fastapi")]
        self.assertEqual([sum(r["overflow"] for r in fastapi if (r["task"] in blocked) == b) for b in (True, False)], [11, 3])
        over = {r["task"] for r in main if r["overflow"]}
        self.assertEqual(sum(r["edit_succeeded"] for r in main if r["overflow"]), 16)
        self.assertEqual(
            {r["task"] for r in rows if r["rep"] == 2 and r["overflow"] and r["task"].startswith("requests")},
            {"requests_7328", "requests_7427"},
        )
        self.assertFalse([t for t in over if t.startswith("requests")])
        self.assertEqual(max(r["max_prompt"] for r in main if r["arm"] == "out8k"), 20859)

    def test_overflow_was_not_a_stable_property_of_a_task(self):
        over = [{t for t, rep, arm in self.t["by"] if (rep, arm) == (k, "base") and self.t["by"][t, rep, arm]["overflow"]} for k in (1, 2)]
        self.assertEqual(len(over[0] & over[1]), 2)


class HistoricalReports(unittest.TestCase):
    """The tables printed in the competition-era reports, against the recomputed values."""

    @classmethod
    def setUpClass(cls):
        cls.t = repro.compute()

    def test_c3_outcome_tables(self):
        for table, rows in (
            ("paired", {
                "context overflow (run ends with ContextWindowExceededError)": "overflow", "empty patch": "empty_patch", "resolved": "resolved",
                "30-min timeout": "timeout", "tool budget used up (100 calls)": "tool_budget",
            }),
            ("judgeable", {"context overflow": "overflow", "gold file edited before overflow": "lost_edit"}),
        ):  # fmt: skip
            for first, name in rows.items():
                with self.subTest(table=table, row=first):
                    r = next(x for x in self.t[table] if x["outcome"] == name)
                    base, out8k, diff, discordant, p = cells("reports/c3_results.md", first)
                    self.assertEqual((base, out8k), (str(r["a"]), str(r["b"])))
                    numbers = [float(x) for x in re.findall(r"[+-]?\d+\.\d", diff.replace("\u2212", "-").replace("95%", ""))]
                    for got, key in zip(numbers, ("diff", "ci_low", "ci_high"), strict=True):
                        self.assertAlmostEqual(got, 100 * r[key], delta=0.051)
                    self.assertEqual(discordant, f"({r['only_b']}, {r['only_a']})")
                    self.assertTrue(r["mcnemar_p"] < 0.001 if p == "< 0.001" else abs(float(p) - r["mcnemar_p"]) < 0.0051)

    def test_retrieval_counts_are_copied_correctly(self):
        rows = {
            "0.2.7 tools, issue identifiers as seeds": "0.2.7 neighbours (control)",
            "0.2.11 resolver, 1-hop neighbours": "0.2.11 neighbours",
            "0.2.11 resolver, similarity search with lexical fallback": "0.2.11 similarity, lexical fallback included",
            "0.2.11 search_similar_code, whole issue text (lexical fallback only)": "0.2.11 `search_similar_code(whole issue text)`, lexical fallback only",
            "BM25 over AST function and class spans": "BM25 over AST spans",
        }  # fmt: skip
        copied = collections.defaultdict(dict)
        for r in repro.read_csv(repro.RETRIEVAL):
            copied[r["method"]][r["k"]] = r
            self.assertEqual(r["n"], "115")
            self.assertTrue((support.ROOT / r["source"]).is_file())
        self.assertEqual(set(copied), set(rows))
        for method, first in rows.items():
            with self.subTest(method):
                at10, _, at50, at100, interval, *_ = cells("reports/harness_0_2_11_recheck.md", first)
                self.assertEqual([copied[method][k]["hits"] for k in ("10", "50", "100")], [at10, at50, at100])
                self.assertIn(f"[{copied[method]['50']['ci_low_pct']}, {copied[method]['50']['ci_high_pct']}]", interval)
        for k, cell in zip(("10", "50", "100"), cells("reports/c1_results.md", "BM25 over AST function/class spans of the snapshot")):
            r = copied["BM25 over AST function and class spans"][k]
            self.assertEqual(cell, f"{r['hits']} = {int(r['hits']) / 115:.1%} [{r['ci_low_pct']}, {r['ci_high_pct']}]")

    def test_post_hoc_report_shows_the_generated_tables(self):
        text = (support.ROOT / "reports/post_competition_analysis.md").read_text(encoding="utf-8")
        t = self.t
        tables = {
            "projects": repro.project_tables(t["projects"]), "overflow": [repro.overflow_table(t["overflow"])], "resources": repro.resource_tables(t["resources"]),
            "per resolved": [repro.per_resolved_line(t["per_resolved"])], "times": [repro.median_table(t["times"])],
            "planning": [repro.planning_line(next(r for r in t["judgeable"] if r["outcome"] == "resolved"))],
            "reliability": [repro.change_table(repro.repeated_rows(t))], "stability": [repro.stability_table(t["stability"])],
            "zero": [repro.zero_note(t["repeatability"])],
        }  # fmt: skip
        for name, parts in tables.items():
            for i, part in enumerate(parts):
                self.assertIn(part, text, f"{name}[{i}] differs from the output of scripts/reproduce_public.py")


class FigureTitles(unittest.TestCase):
    """The figures state their finding in the title; each statement must follow from the data."""

    @classmethod
    def setUpClass(cls):
        cls.t = repro.compute()

    def test_retrieval(self):
        share = {(r["method"], int(r["k"])): int(r["hits"]) for r in self.t["retrieval"]}
        for k in (10, 50, 100):
            best = max(v for (m, kk), v in share.items() if kk == k and not m.startswith("BM25"))
            self.assertGreater(share["BM25 over AST function and class spans", k], best)

    def test_outcomes(self):
        r = {x["outcome"]: x for x in self.t["paired"]}
        self.assertEqual(r["overflow"]["b"], 0)
        self.assertLess(r["empty_patch"]["b"], r["empty_patch"]["a"] / 2)
        self.assertLess(r["overflow"]["ci_high"], 0)
        j = next(x for x in self.t["judgeable"] if x["outcome"] == "resolved")
        self.assertTrue(j["ci_low"] < 0 < j["ci_high"])

    def test_repeatability(self):
        changed = [c["changed"] for c in self.t["repeatability"] if c["outcome"] == "resolved"]
        within, between = changed[:2], changed[2:]
        self.assertLessEqual(abs(sum(within) - sum(between)), 2)

    def test_constants(self):
        self.assertEqual((c3.BOOT, c3.SEED), (10_000, 0))
        self.assertEqual(post.project_of("fastapi_14266"), "fastapi")


class DataDictionary(unittest.TestCase):
    def test_every_column_is_described(self):
        text = (support.ROOT / "results/README.md").read_text(encoding="utf-8")
        for path in sorted((support.ROOT / "results").glob("*.csv")):
            self.assertIn(f"`{path.name}`", text)
            with open(path, newline="") as f:
                for column in next(csv.reader(f)):
                    self.assertIn(f"`{column}`", text, f"{path.name}: {column}")


if __name__ == "__main__":
    unittest.main()
