"""trace_metrics on hand-made ATIF v1.7 traces. The round trip through the harness's own trace writer is analysis/test_trace_metrics.py."""

import json
import unittest

import support  # noqa: F401  (adds analysis/ to the path)
from trace_metrics import flatten, gold_of, metrics, shown_range

PATCH = "--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -10,3 +10,3 @@ def f():\n     a = 1\n-    b = 2\n+    b = 3\n     c = 4\n"


def ok(**fields):
    return json.dumps({"status": "ok", **fields})


def call(tool, arguments, content, elapsed=1.0):
    return {
        "source": "agent", "tool_calls": [{"function_name": tool, "arguments": arguments, "extra": {"elapsed_s": elapsed}}],
        "observation": {"content": content, "extra": {"tool_name": tool}},
    }  # fmt: skip


def trace(*steps):
    return {"steps": list(steps)}


READ = ("read_file", {"filepath": "/workspace/pkg/core.py"}, ok(content="x\n" * 20, start_line=1))


class Events(unittest.TestCase):
    def test_order_of_events(self):
        m = metrics(trace(
            call("run_command", {"command": "grep -rn b ."}, ok(stdout="pkg/core.py:11: b = 2")),
            call(*READ),
            call("edit_file", {"filepath": "pkg/core.py"}, json.dumps({"status": "error"})),
            call("edit_file", {"filepath": "pkg/core.py"}, ok()),
        ), PATCH)  # fmt: skip
        self.assertEqual([m[f"first_{e}_step"] for e in ("mention", "open", "see_lines", "edit", "skill")], [1, 2, 2, 4, None])
        self.assertEqual((m["n_gold_files"], m["n_tool_calls"]), (1, 4))

    def test_reading_other_lines_opens_but_does_not_show_them(self):
        m = metrics(trace(call("read_file", {"filepath": "pkg/core.py"}, ok(content="x\n" * 5, start_line=100))), PATCH)
        self.assertEqual((m["first_open_step"], m["first_see_lines_step"]), (1, None))

    def test_reads_after_an_edit_do_not_count_as_seeing_the_lines(self):
        m = metrics(trace(call("edit_file", {"filepath": "pkg/core.py"}, ok()), call(*READ)), PATCH)
        self.assertEqual((m["first_open_step"], m["first_see_lines_step"]), (2, None))

    def test_responses_are_paired_in_order_per_tool(self):
        steps = [
            {"tool_calls": [{"function_name": "read_file", "arguments": {"filepath": n}} for n in ("a", "b")],
             "observation": {"content": "A", "extra": {"tool_name": "read_file"}}},
            {"source": "system", "observation": {"content": "B", "extra": {"tool_name": "read_file"}}},
        ]  # fmt: skip
        self.assertEqual([(c["args"]["filepath"], c["result"]) for c in flatten({"steps": steps})], [("a", "A"), ("b", "B")])

    def test_a_command_counts_as_reading_only_if_it_printed_something(self):
        command = {"command": "cat pkg/core.py"}
        for content, step in ((ok(stdout="b = 2"), 1), (ok(stdout=""), None), (json.dumps({"status": "error", "stdout": "b"}), None)):
            self.assertEqual(metrics(trace(call("run_command", command, content)), PATCH)["first_open_step"], step)
        self.assertIsNone(metrics(trace(call("run_command", {"command": "ls pkg/core.py"}, ok(stdout="x"))), PATCH)["first_open_step"])

    def test_skill_calls_are_not_counted_as_work(self):
        skill = {"skill_name": "localize-code"}
        for answer, hit in (("pkg/core.py:10  f", True), ("pkg/other.py:1  g", False)):
            m = metrics(trace(call("load_skill", skill, ok()), call("run_skill_script", skill, ok(stdout=answer)), call(*READ)), PATCH)
            self.assertEqual((m["first_skill_any_step"], m["first_skill_step"], m["skill_hit"]), (1, 2, hit))
            self.assertEqual((m["first_open_step"], m["first_open_work_step"]), (3, 1))


class GoldFiles(unittest.TestCase):
    def test_removed_lines_and_neighbours_of_insertions(self):
        self.assertEqual(gold_of(PATCH), {"pkg/core.py": {11}})
        self.assertEqual(gold_of("--- a/m.py\n+++ b/m.py\n@@ -4,2 +4,3 @@\n x\n+y\n z\n"), {"m.py": {4, 5}})

    def test_new_files_tests_and_docs_are_left_out(self):
        self.assertEqual(
            gold_of("--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+x\n--- a/tests/t.py\n+++ b/tests/t.py\n@@ -1 +1 @@\n-x\n+y\n"), {}
        )

    def test_renamed_file_counts_under_the_path_the_agent_can_open(self):
        self.assertEqual(gold_of("--- a/old.py\n+++ b/new.py\n@@ -2 +2 @@\n-x\n+y\n"), {"old.py": {2}})


class Malformed(unittest.TestCase):
    def test_unreadable_fields_count_as_not_recorded(self):
        broken = [
            {"tool_calls": None}, {"tool_calls": 1}, {"observation": None}, {"observation": []}, None, "text",
            {"tool_calls": [{"function_name": None, "arguments": None}, {"function_name": ["x"], "arguments": ["x"]}, "call"]},
            {"tool_calls": [{"function_name": "read_file", "arguments": "not json", "extra": {"elapsed_s": "n/a"}}]},
            {"observation": {"content": None, "extra": None}}, {"observation": {"content": "x", "extra": {"tool_name": ["x"]}}},
        ]  # fmt: skip
        m = metrics({"steps": broken, "final_metrics": "n/a"}, PATCH)
        self.assertEqual((m["n_tool_calls"], m["first_open_step"], m["total_tokens"]), (3, None, None))

    def test_arguments_and_content_in_other_shapes(self):
        for arguments in (READ[1], json.dumps(READ[1])):
            for content in (READ[2], json.loads(READ[2]), [{"type": "text", "text": READ[2]}]):
                m = metrics(trace(call("read_file", arguments, content)), PATCH)
                self.assertEqual((m["first_open_step"], m["first_see_lines_step"]), (1, 1))

    def test_line_range_without_a_usable_start(self):
        for start in (None, "x"):
            self.assertIsNone(shown_range(ok(content="a", start_line=start)))
        self.assertEqual(shown_range(ok(content="a\nb", start_line=3)), (3, 4))

    def test_something_that_is_not_a_trace_is_an_error(self):
        for value in ({}, {"steps": None}, [], "x"):
            with self.assertRaises(ValueError):
                metrics(value, PATCH)

    def test_command_line_errors_are_one_line(self):
        for args in ((), ("missing.json", "p_1", "missing.jsonl")):
            done = support.run("analysis/trace_metrics.py", *args)
            self.assertNotEqual(done.returncode, 0)
            self.assertNotIn("Traceback", done.stderr)


if __name__ == "__main__":
    unittest.main()
