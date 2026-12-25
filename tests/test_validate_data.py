"""validate_data: every rule reports the damage it is meant to catch, and passes a sound table."""

import csv
import tempfile
import unittest
from pathlib import Path

import support
from validate_data import COLUMNS, validate

SOUND = dict(
    task="p_1", arm="a", rep="1", resolved="True", overflow="False", timeout="False", tool_budget="False", other_error="False", empty_patch="False",
    has_trace="True", seconds="12.5", tool_calls="9", lost_edit="False", edit_succeeded="True", edit_arg_errors="0", max_prompt="100",
    max_step_output="50", second_step_output="40", first_open_step="2", first_see_lines_step="3",
)  # fmt: skip
TRACE = (
    "lost_edit",
    "edit_succeeded",
    "edit_arg_errors",
    "max_prompt",
    "max_step_output",
    "second_step_output",
    "first_open_step",
    "first_see_lines_step",
)


def sound():
    return [SOUND | dict(task=t, arm=a) for t in ("p_1", "p_2") for a in "ab"]


class Rules(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name, rows, columns):
        with open(self.dir / name, "w", newline="") as f:
            w = csv.DictWriter(f, columns, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        return self.dir / name

    def issues(self, rows, columns=COLUMNS, excluded=None, **options):
        exclusions = excluded and self.write("excluded.csv", excluded, ["task", "reason"])
        return validate(self.write("rows.csv", rows, columns), exclusions, **options)[1]

    def changed(self, **values):
        first, *rest = sound()
        return [first | values, *rest]

    def test_sound_table(self):
        self.assertEqual(self.issues(sound()), [])
        self.assertEqual(self.issues(sound(), excluded=[]), [])

    def test_cells(self):
        for column, value in (
            ("task", "nonumber"), ("rep", "0"), ("rep", "one"), ("resolved", "true"), ("overflow", ""), ("seconds", ""), ("seconds", "nan"),
            ("seconds", "-1"), ("tool_calls", "9.0"), ("max_prompt", ""), ("lost_edit", "0"), ("first_open_step", "0"),
        ):  # fmt: skip
            with self.subTest(column=column, value=value):
                found = self.issues(self.changed(**{column: value}))
                self.assertEqual([(i.level, i.rule) for i in found], [("error", f"cell:{column}")])
                self.assertIn("rep", found[0].detail)

    def test_trace_columns_follow_has_trace(self):
        self.assertEqual(self.issues(self.changed(has_trace="False", **dict.fromkeys(TRACE, ""))), [])
        self.assertTrue(self.issues(self.changed(has_trace="False")))
        self.assertEqual(self.issues(self.changed(first_open_step="", first_see_lines_step="")), [])

    def test_columns(self):
        self.assertIn("missing columns: ['seconds']", self.issues(sound(), [c for c in COLUMNS if c != "seconds"])[0].detail)
        self.assertEqual(self.issues([r | {"extra": "1"} for r in sound()], [*COLUMNS, "extra"])[0].level, "warning")
        self.assertEqual(self.issues([])[0].rule, "empty")
        self.assertIn("occur twice", self.issues(sound(), [*COLUMNS, "resolved"])[0].detail)

    def test_byte_order_mark(self):
        path = self.write("rows.csv", sound(), COLUMNS)
        path.write_text("\ufeff" + path.read_text(encoding="utf-8"), encoding="utf-8")
        self.assertEqual(validate(path)[1], [])

    def test_one_repetition_written_in_two_ways_is_a_duplicate(self):
        self.assertIn("unique", [i.rule for i in self.issues([*sound(), sound()[0] | {"rep": "01"}])])

    def test_design(self):
        rows = sound()
        second = [r | {"rep": "2"} for r in rows[:2]]
        self.assertEqual(self.issues(rows + second), [])
        for damaged, rule in (
            ([*rows, rows[0]], "unique"), (rows[1:], "pairing"), (rows + second[:1], "pairing"), (rows + [r | {"rep": "3"} for r in rows], "rep"),
            (rows + [r | {"rep": "2", "task": "p_9"} for r in rows[:2]], "pairing"), ([r for r in rows if r["arm"] == "a"], "arm"),
        ):  # fmt: skip
            with self.subTest(rule):
                self.assertIn(rule, [i.rule for i in self.issues(damaged)])
        self.assertIn("arm", [i.rule for i in self.issues(rows, arms=["a", "c"])])

    def test_logic(self):
        for values in (
            dict(tool_calls="100"), dict(tool_budget="True"), dict(overflow="True", timeout="True"), dict(lost_edit="True"),
            dict(first_open_step="4"), dict(first_open_step=""), dict(first_see_lines_step="10"), dict(second_step_output="60"),
        ):  # fmt: skip
            with self.subTest(values):
                self.assertEqual([(i.level, i.rule) for i in self.issues(self.changed(**values))], [("error", "logic")])
        self.assertEqual([i.level for i in self.issues(self.changed(empty_patch="True"))], ["warning"])
        self.assertEqual(self.issues([r | dict(tool_calls="20", tool_budget="True") for r in sound()], tool_budget=20), [])

    def test_exclusions(self):
        rows = [r | {"resolved": "False"} for r in sound()]
        good = {"task": "p_1", "reason": "x"}
        self.assertEqual(self.issues(rows, excluded=[good]), [])
        for bad in ([good, good], [{"task": "p_9", "reason": "x"}], [{"task": "p_1", "reason": ""}]):
            self.assertEqual({i.rule for i in self.issues(rows, excluded=bad)}, {"exclusions"})
        self.assertIn("yet resolved", self.issues(sound(), excluded=[good])[0].detail)

    def test_exclusions_with_a_repeated_column(self):
        runs, listed = self.write("rows.csv", sound(), COLUMNS), self.dir / "twice.csv"
        listed.write_text("task,task,reason\np_1,p_2,x\n", encoding="utf-8")
        self.assertIn("once each", validate(runs, listed)[1][0].detail)


class CommandLine(unittest.TestCase):
    def test_exit_status(self):
        self.assertEqual(support.run("analysis/validate_data.py", "--arms", "base,out8k").returncode, 0)
        self.assertEqual(support.run("analysis/validate_data.py", "--arms", "base,other").returncode, 1)
        self.assertEqual(support.run("analysis/validate_data.py", "missing.csv").returncode, 2)

    def test_the_source_table_is_not_modified(self):
        before = support.RUNS.read_bytes()
        self.assertEqual(support.run("analysis/validate_data.py").returncode, 0)
        self.assertEqual(support.RUNS.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
