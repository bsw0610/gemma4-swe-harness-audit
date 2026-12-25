"""scripts/reproduce_public.py end to end: files, values, determinism, and no private content."""

import csv
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import support

import reproduce_public as repro

TABLES = {
    "paired_results.csv", "judgeable_results.csv", "paired_medians.csv", "time_by_repetition.csv", "repeatability.csv",
    "project_breakdown.csv", "overflow_and_resolution.csv", "resource_use.csv",
}  # fmt: skip
FIGURES = {f"{n}_{t}.svg" for n in ("retrieval_hits", "outcome_counts", "paired_effects", "repeatability") for t in ("light", "dark")}
PRIVATE = re.compile(r"/Users/|/home/|[\w.+-]+@[\w-]+\.\w+|KAGGLE_KEY|api[_-]?key|token\s*=", re.I)


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name) / "new" / "folder"
        # Kaggle credentials and network access are not needed: point both somewhere useless.
        cls.done = support.run(
            "scripts/reproduce_public.py", "--output-dir", cls.out, KAGGLE_CONFIG_DIR="/nonexistent", HTTPS_PROXY="http://127.0.0.1:9"
        )

    def read(self, name):
        with open(self.out / name, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_succeeds_and_writes_the_documented_files(self):
        self.assertEqual(self.done.returncode, 0, self.done.stderr)
        self.assertEqual({p.name for p in self.out.iterdir()}, TABLES | {"summary.md", "figures"})
        self.assertEqual({p.name for p in (self.out / "figures").iterdir()}, FIGURES)

    def test_values(self):
        paired = {r["outcome"]: r for r in self.read("paired_results.csv")}
        self.assertEqual([paired["overflow"][k] for k in ("n", "base", "out8k", "only_base")], ["120", "26", "0", "26"])
        resolved = next(r for r in self.read("judgeable_results.csv") if r["outcome"] == "resolved")
        self.assertEqual([resolved[k] for k in ("n", "base", "out8k")], ["80", "29", "34"])
        self.assertEqual([float(resolved[k]) for k in ("diff", "ci_low", "ci_high", "mcnemar_p")], [0.0625, -0.0125, 0.1375, 0.179688])
        self.assertEqual(sum(int(r["tasks"]) for r in self.read("project_breakdown.csv") if r["project"] != "all"), 120)

    def test_summary_states_scope_and_limits(self):
        text = (self.out / "summary.md").read_text(encoding="utf-8")
        for part in ("## Scope", "Not reproduced", "SHA-256", "They are not 320 independent tasks", "The rule was found after the runs",
                     "Not planned before the runs", "includes zero", "Copied from the reports"):  # fmt: skip
            self.assertIn(part, text)

    def test_figures_are_valid_and_show_the_same_text_as_the_committed_ones(self):
        """Outlines can differ in the last digit between platforms, so this compares the labels, which matplotlib keeps as comments."""
        assets = support.ROOT / "assets"
        self.assertEqual({p.name for p in assets.glob("*.svg")}, FIGURES)
        for name in sorted(FIGURES):
            path = self.out / "figures" / name
            root = ET.parse(path).getroot()
            self.assertTrue(root.tag.endswith("svg") and root.get("viewBox"), name)
            new, old = (re.findall(r"<!-- (.+?) -->", p.read_text(encoding="utf-8")) for p in (path, assets / name))
            self.assertGreater(len(new), 10)
            self.assertEqual(new, old, f"{name}: run uv run python scripts/generate_figures.py")

    def test_nothing_private_is_written(self):
        for path in self.out.rglob("*"):
            if path.is_file():
                self.assertIsNone(PRIVATE.search(path.read_text(encoding="utf-8")), path.name)

    def test_second_run_is_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            again = Path(tmp)
            self.assertEqual(support.run("scripts/reproduce_public.py", "--output-dir", again, PYTHONHASHSEED="7").returncode, 0)
            for path in sorted(p for p in self.out.rglob("*") if p.is_file()):
                self.assertEqual(path.read_bytes(), (again / path.relative_to(self.out)).read_bytes(), path.name)


class Inputs(unittest.TestCase):
    def test_byte_order_mark_in_the_exclusion_list(self):
        with tempfile.TemporaryDirectory() as d:
            copy = Path(d) / "excluded.csv"
            copy.write_bytes(b"\xef\xbb\xbf" + support.EXCLUSIONS.read_bytes())
            self.assertEqual({r["task"] for r in repro.read_csv(copy)}, {r["task"] for r in repro.read_csv(support.EXCLUSIONS)})

    def test_planning_line_without_a_discordant_task_on_one_side(self):
        line = repro.planning_line({"n": 80, "only_a": 0, "only_b": 7})
        self.assertIn("(6 and 1)", line)
        self.assertNotIn("-1", line)


class Errors(unittest.TestCase):
    def test_output_path_that_is_a_file(self):
        with tempfile.NamedTemporaryFile() as f:
            done = support.run("scripts/reproduce_public.py", "--output-dir", f.name)
        self.assertEqual(done.returncode, 2)
        self.assertIn("is a file", done.stderr)


if __name__ == "__main__":
    unittest.main()
