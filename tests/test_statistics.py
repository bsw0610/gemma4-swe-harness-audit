"""c3_report and post_competition: the statistics on small hand-made tables where the answer is known."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import support
import c3_report as c3  # found through the path that support adds
import post_competition as post


def row(task, arm, rep=1, **values):
    base = dict(resolved=False, overflow=False, timeout=False, tool_budget=False, other_error=False, empty_patch=False, lost_edit=False)
    return dict(task=task, arm=arm, rep=rep, seconds=10.0, tool_calls=5, has_trace=True) | base | values


def study(solved_a, solved_b, rep=1):
    """One pair per position; the strings hold 1 for resolved and 0 for not."""
    return [row(f"p_{i}", arm, rep, resolved=s[i] == "1") for i in range(len(solved_a)) for arm, s in (("a", solved_a), ("b", solved_b))]


def report(*args):
    """(exit status, stdout, stderr) of the report command."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = c3.main([str(a) for a in args])
    return status, out.getvalue(), err.getvalue()


class McNemar(unittest.TestCase):
    def test_matches_the_binomial_formula(self):
        for only_b, only_a in ((7, 2), (5, 0), (1, 1), (10, 3)):
            a = [0] * only_b + [1] * only_a + [1, 0]
            b = [1] * only_b + [0] * only_a + [1, 0]
            n, k = only_a + only_b, min(only_a, only_b)
            want = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
            self.assertEqual(c3.mcnemar_exact(a, b), (only_b, only_a, want))

    def test_symmetric(self):
        self.assertEqual(c3.mcnemar_exact([0, 0, 0, 1], [1, 1, 1, 0])[2], c3.mcnemar_exact([1, 1, 1, 0], [0, 0, 0, 1])[2])

    def test_no_discordant_pair(self):
        self.assertEqual(c3.mcnemar_exact([0, 1], [0, 1]), (0, 0, 1.0))

    def test_unequal_lists(self):
        with self.assertRaises(c3.DataError):
            c3.mcnemar_exact([1], [1, 0])


class Bootstrap(unittest.TestCase):
    def test_same_input_same_interval(self):
        a, b = [0, 1, 0, 1, 1, 0], [1, 1, 0, 1, 0, 1]
        self.assertEqual(c3.boot_diff(a, b), c3.boot_diff(a, b))

    def test_equals_an_independent_resampling(self):
        a, b = np.array([0, 1, 0, 1, 1, 0, 0]), np.array([1, 1, 0, 1, 0, 1, 1])
        idx = np.random.default_rng(0).integers(0, 7, size=(10_000, 7))
        means = np.array([np.mean([b[j] - a[j] for j in draw]) for draw in idx])
        d, lo, hi = c3.boot_diff(a, b)
        self.assertAlmostEqual(d, 2 / 7)
        self.assertAlmostEqual(lo, np.percentile(means, 2.5))
        self.assertAlmostEqual(hi, np.percentile(means, 97.5))

    def test_degenerate_inputs(self):
        self.assertEqual(c3.boot_diff([1], [1]), (0, 0, 0))
        self.assertEqual(c3.boot_diff([0] * 5, [1] * 5), (1, 1, 1))
        for bad in (([], []), ([1, 0], [1])):
            with self.assertRaises(c3.DataError):
                c3.boot_diff(*bad)

    def test_resamples_tasks_as_pairs(self):
        """Identical arms always differ by zero, however the tasks are drawn."""
        x = [0, 1, 1, 0, 1]
        self.assertEqual(c3.boot_diff(x, x), (0, 0, 0))


class Pairing(unittest.TestCase):
    def test_duplicate_run_is_an_error(self):
        with self.assertRaisesRegex(c3.DataError, "duplicate row for task 'p_0', arm 'a', rep 1"):
            c3.index_rows([row("p_0", "a"), row("p_0", "a", resolved=True)])

    def test_unpaired_tasks_are_named(self):
        by = c3.index_rows([*study("10", "11"), row("p_9", "a")])
        self.assertEqual(c3.paired_keys(by, "a", "b", 1), ([("p_0", 1), ("p_1", 1)], ["p_9"]))

    def test_outcomes(self):
        by = c3.index_rows(study("1100", "1011"))
        got = next(r for r in c3.paired_outcomes(by, c3.paired_keys(by, "a", "b", 1)[0], "a", "b") if r["outcome"] == "resolved")
        self.assertEqual([got[k] for k in ("n", "a", "b", "diff", "only_b", "only_a", "mcnemar_p")], [4, 2, 3, 0.25, 2, 1, 1.0])

    def test_outcome_missing_in_one_run_is_not_reported(self):
        rows = study("1100", "1011")
        del rows[0]["lost_edit"]
        by = c3.index_rows(rows)
        names = [r["outcome"] for r in c3.paired_outcomes(by, c3.paired_keys(by, "a", "b", 1)[0], "a", "b")]
        self.assertNotIn("lost_edit", names)
        self.assertIn("resolved", names)

    def test_medians_use_paired_differences(self):
        rows = [row(f"p_{i}", arm, seconds=s) for i, pair in enumerate(((1, 2), (10, 13), (5, 100))) for arm, s in zip("ab", pair)]
        by = c3.index_rows(rows)
        got = c3.paired_medians(by, c3.paired_keys(by, "a", "b", 1)[0], "a", "b")[0]
        self.assertEqual((got["measure"], got["median_a"], got["median_b"], got["median_diff"]), ("seconds", 5, 13, 3))


class Repetition(unittest.TestCase):
    ROWS = [*study("1100", "1010"), *study("0110", "1010", rep=2)]

    def test_disagreement_within_and_between_arms(self):
        tasks, incomplete, cells = c3.repeatability(c3.index_rows(self.ROWS), "a", "b", ("resolved",))
        self.assertEqual((len(tasks), incomplete), (4, []))
        self.assertEqual(
            {c["comparison"]: c["changed"] for c in cells},
            {"a rep1 vs rep2": 2, "b rep1 vs rep2": 0, "a vs b (rep1)": 2, "a vs b (rep2)": 2},
        )
        self.assertEqual([(c["only_first"], c["only_second"]) for c in cells], [(1, 1), (0, 0), (1, 1), (1, 1)])

    def test_task_without_all_four_runs_is_left_out_and_named(self):
        rows = [r for r in self.ROWS if not (r["task"] == "p_3" and r["rep"] == 2 and r["arm"] == "b")]
        tasks, incomplete, _ = c3.repeatability(c3.index_rows(rows), "a", "b")
        self.assertEqual((tasks, incomplete), (["p_0", "p_1", "p_2"], ["p_3"]))

    def test_no_second_repetition(self):
        self.assertEqual(c3.repeatability(c3.index_rows(study("10", "11")), "a", "b"), ([], [], []))


class PostHoc(unittest.TestCase):
    ROWS = [
        *(row(f"x_{i}", arm, seconds=10.0 * (i + 1), tool_calls=i + 1, resolved=i < 2, overflow=arm == "a" and i == 2) for i in range(3) for arm in "ab"),
        *(row("y-z_1", arm, resolved=arm == "b") for arm in "ab"),
    ]  # fmt: skip

    def test_project_breakdown_counts_resolved_on_judgeable_tasks_only(self):
        x, y, total = post.project_breakdown(self.ROWS, {"x_0"}, "a", "b")
        self.assertEqual(
            [x[k] for k in ("project", "tasks", "judgeable", "excluded", "resolved_a", "overflow_a", "overflow_b")], ["x", 3, 2, 1, 1, 1, 0]
        )
        self.assertEqual((y["project"], y["resolved_a"], y["resolved_b"]), ("y-z", 0, 1))
        self.assertEqual((total["tasks"], total["judgeable"]), (4, 3))

    def test_overflow_table_adds_up(self):
        *cells, total = post.overflow_and_resolution(self.ROWS, set(), "a", "b")
        self.assertEqual({c["resolved_by"]: c["tasks"] for c in cells}, {"only b": 1, "only a": 0, "both": 2, "neither": 1})
        self.assertEqual((total["tasks"], total["a_overflowed"]), (4, 1))

    def test_per_resolved_ratio(self):
        use = post.resource_use(self.ROWS, set(), "a", "b")
        self.assertEqual((use[0]["total_seconds"], use[0]["seconds_per_resolved"]), (70.0, 35.0))
        with self.assertRaises(c3.DataError):
            post.per_resolved_difference(study("0", "0"), set(), "a", "b", "seconds")

    def test_incomplete_pair_is_an_error(self):
        with self.assertRaisesRegex(c3.DataError, "y-z_1"):
            post.main_pairs(self.ROWS[:-1], "a", "b")


class Planning(unittest.TestCase):
    def test_power_counts_every_outcome_of_a_small_study(self):
        """Three kinds of pairs, seven pairs: add up the probability of each outcome that the test rejects."""
        n, a, b = 7, 0.05, 0.6
        total = 0.0
        for i in range(n + 1):
            for j in range(n + 1 - i):
                if c3.mcnemar_exact([1] * i + [0] * j, [0] * i + [1] * j)[2] <= 0.05:
                    total += math.comb(n, i) * math.comb(n - i, j) * a**i * b**j * (1 - a - b) ** (n - i - j)
        self.assertAlmostEqual(post.mcnemar_power(n, a, b), total, places=12)

    def test_power_without_an_effect_stays_below_the_level(self):
        self.assertLessEqual(post.mcnemar_power(200, 0.05, 0.05), 0.05)

    def test_rates_at_and_beyond_the_edge(self):
        self.assertEqual(post.mcnemar_power(80, 0, 0), 0)
        for rates in ((0.6, 0.6), (-0.1, 0.2), (float("nan"), 0.3), (0.3, float("nan"))):
            with self.assertRaises(c3.DataError):
                post.mcnemar_power(80, *rates)
        n = post.pairs_for_power(0.02, 0.2)
        self.assertEqual(post.pairs_for_power(0.02, 0.2, limit=n + 49), n)
        with self.assertRaises(c3.DataError):
            post.pairs_for_power(0.02, 0.2, limit=n + 48)

    def test_sample_size_reaches_the_target(self):
        n = post.pairs_for_power(0.02, 0.2)
        self.assertGreaterEqual(post.mcnemar_power(n, 0.02, 0.2), 0.8)
        self.assertLess(post.mcnemar_power(n - 1, 0.02, 0.2), 0.8)


class ReportCommand(unittest.TestCase):
    """The command line on damaged copies of the published table."""

    @classmethod
    def setUpClass(cls):
        cls.lines = support.RUNS.read_text().splitlines()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def table(self, lines, encoding="utf-8"):
        path = self.dir / "rows.csv"
        path.write_text("\n".join(lines) + "\n", encoding=encoding)
        return path

    def test_errors_name_the_problem(self):
        first = self.lines[1].split(",")
        cases = {
            "duplicate row for task": [*self.lines, self.lines[1]],
            "column 'resolved' holds '2', expected True or False": [self.lines[0], ",".join([*first[:3], "2", *first[4:]])],
            "column 'seconds' holds 'nan', expected a number": [self.lines[0], ",".join([*first[:9], "nan", *first[10:]])],
            "column 'tool_calls' holds 'True', expected a whole number": [self.lines[0], ",".join([*first[:10], "True", *first[11:]])],
            "a column name occurs twice": [self.lines[0] + ",resolved", self.lines[1] + ",True"],
            "column 'seconds' holds '-1'": [self.lines[0], ",".join([*first[:9], "-1", *first[10:]])],
            "column 'tool_calls' holds '-1'": [self.lines[0], ",".join([*first[:10], "-1", *first[11:]])],
            "column 'tool_calls' holds '1000": [self.lines[0], ",".join([*first[:10], "1" + "0" * 310, *first[11:]])],
            "column 'rep' holds '0', expected a whole number of at least 1": [self.lines[0], ",".join([*first[:2], "0", *first[3:]])],
            "column 'tool_calls' holds '31.0'": [self.lines[0], ",".join([*first[:10], "31.0", *first[11:]])],
            "fewer cells than the header": [self.lines[0], "x_1,base,1"],
            "more cells than the header": [self.lines[0], self.lines[1] + ",1"],
            "missing columns": ["task,arm", "x_1,base"],
            "empty ['resolved']": [self.lines[0], ",".join([*first[:3], "", *first[4:]])],
            "holds no runs": self.lines[:1],
        }
        for message, lines in cases.items():
            with self.subTest(message):
                status, out, err = report(self.table(lines), "base", "out8k")
                self.assertEqual((status, out), (2, ""))
                self.assertIn(message, err)

    def test_unknown_arms_and_repetitions(self):
        for args, message in (
            (("base", "nope"), "cannot compare"),
            (("base", "base"), "cannot compare"),
            (("base", "out8k", "--rep", "3"), "no task has both arms in rep 3"),
        ):
            with self.subTest(args):
                status, _, err = report(support.RUNS, *args)
                self.assertEqual(status, 2)
                self.assertIn(message, err)

    def test_missing_pair_is_left_out_and_named(self):
        status, out, err = report(self.table([self.lines[0], *self.lines[2:]]), "base", "out8k")
        self.assertEqual(status, 0)
        self.assertIn("paired tasks = 119", out)
        self.assertIn(self.lines[1].split(",")[0], err)

    def test_exclusions_ignore_spaces_and_report_unknown_ids(self):
        status, out, err = report(support.RUNS, "base", "out8k", "--exclude", "fastapi_14266, fastapi_15588,nope")
        self.assertIn("paired tasks = 118", out)
        self.assertIn("nope", err)

    def test_byte_order_mark(self):
        self.assertEqual(report(self.table(self.lines, "utf-8-sig"), "base", "out8k")[0], 0)


class RunDirectory(unittest.TestCase):
    """load() on a run directory as colab/c3_run.py writes it."""

    OK = dict(rep=1, error=None, tool_calls=9, patch_chars=5, agent_seconds=1.0, resolved=False)

    def load(self, runs, traces=()):
        """(rows by (task, arm, rep), what was printed on stderr); traces: {path below the run directory: text}."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        run_dir = Path(tmp.name) / "run"
        run_dir.mkdir()
        (run_dir / "c3_runs.jsonl").write_text("\n".join(map(json.dumps, runs)) + "\n\n")
        for name, text in dict(traces).items():
            (run_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (run_dir / name).write_text(text)
        (Path(tmp.name) / "data/raw").mkdir(parents=True)
        patch = "--- a/m.py\n+++ b/m.py\n@@ -2 +2 @@\n-x\n+y\n"
        (Path(tmp.name) / "data/raw/tasks.jsonl").write_text(json.dumps({"instance_id": "p_1", "patch": patch}) + "\n")
        self.addCleanup(setattr, c3, "ROOT", c3.ROOT)
        c3.ROOT = Path(tmp.name)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            return {(r["task"], r["arm"], r["rep"]): r for r in c3.index_rows(c3.load(run_dir)).values()}, err.getvalue()

    def test_columns_taken_from_traces(self):
        def step(tool, **result):
            return {"tool_calls": [{"function_name": tool, "arguments": {"filepath": "m.py"}}],
                    "observation": {"content": json.dumps({"status": "ok", **result}), "extra": {"tool_name": tool}}}  # fmt: skip

        look, read, edit = step("read_file", content="a", start_line=9), step("read_file", content="a\nb", start_line=1), step("edit_file")
        refused = step("edit_file", status="error", message="mandatory input parameters are not present")
        too_long = dict(error="ContextWindowExceededError")
        runs = [
            self.OK | dict(task="p_1", arm="a") | too_long, self.OK | dict(task="p_1", arm="b") | too_long,
            self.OK | dict(task="p_1", arm="c"), self.OK | dict(task="p_1", arm="c", rep=2),
        ]  # fmt: skip
        rows, _ = self.load(runs, {
            "a/rep1/traces/trace_p_1.json": json.dumps({"steps": [look, read, refused, edit]}),
            "b/rep1/traces/trace_p_1.json": json.dumps({"steps": [look, refused, refused]}),
            "trace_p_1_c.json": json.dumps({"steps": [edit]}),
        })  # fmt: skip
        columns = ("has_trace", "lost_edit", "first_open_step", "first_see_lines_step", "edit_arg_errors")
        got = {k[1:]: tuple(r.get(c) for c in columns) for k, r in rows.items()}
        self.assertEqual(got, {
            ("a", 1): (True, True, 1, 2, 1), ("b", 1): (True, False, 1, None, 2), ("c", 1): (True, False, None, None, 0),
            ("c", 2): (False, None, None, None, None),  # the flat file name does not say which repetition it belongs to
        })  # fmt: skip

    def test_unreadable_trace_is_named(self):
        for text in ('{"steps": [', "{}"):
            with self.assertRaisesRegex(c3.DataError, "trace_p_1.json"):
                self.load([self.OK | dict(task="p_1", arm="a")], {"a/rep1/traces/trace_p_1.json": text})

    def test_retried_and_failed_runs(self):
        ok = self.OK | dict(arm="a", tool_calls=100)
        runs = [
            dict(task="p_1", arm="a", rep=1, harness_error="boom"), ok | dict(task="p_1", resolved=True),
            ok | dict(task="p_2", resolved=False, error="litellm.ContextWindowExceededError: too long", patch_chars=0),
            ok | dict(task="p_3", resolved=False, error="session timeout after 1800 s"), dict(task="p_4", arm="a", rep=1, harness_error="boom"),
            dict(task="p_4", arm="a", rep=1, harness_error="boom", tool_calls=3),
        ]  # fmt: skip
        rows, err = self.load(runs)
        rows = {task: r for (task, *_), r in rows.items()}
        self.assertEqual(sorted(rows), ["p_1", "p_2", "p_3", "p_4"])
        self.assertTrue(rows["p_1"]["resolved"] and rows["p_1"]["tool_budget"])
        self.assertTrue(rows["p_2"]["overflow"] and rows["p_2"]["empty_patch"] and not rows["p_2"]["other_error"])
        self.assertTrue(rows["p_3"]["timeout"])
        self.assertTrue(rows["p_4"]["other_error"])
        self.assertEqual(rows["p_4"]["tool_calls"], 3, "the last attempt counts")
        self.assertIn("2 harness-error row(s) superseded by a later attempt", err)
        self.assertIn("1 run(s) ended in a harness error and count as unresolved with an empty patch: ['p_4/a/rep1']", err)


if __name__ == "__main__":
    unittest.main()
