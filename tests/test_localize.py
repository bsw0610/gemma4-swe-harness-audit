"""The localize-code skill script, run the way an agent runs it and on small throwaway repositories."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import support
import localize  # found through the path that support adds

LONG = "configuration_widget_holder_with_a_long_name"


class Repository(unittest.TestCase):
    """Each test fills a temporary repository from self.write(path=text)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, files, encoding="utf-8"):
        for path, text in files.items():
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding=encoding)

    def ask(self, *args, root=None, **kw):
        return support.run(support.LOCALIZE, "--root", root or self.root, *args, **kw)

    def symbols(self, *args, **kw):
        """Names listed under "Likely functions/classes", in order."""
        done = self.ask(*args, **kw)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        listed = done.stdout.split("Likely functions/classes")[1].splitlines()[1:]
        return [line.split("  ")[-1] for line in listed]


class Ranking(Repository):
    def test_finds_the_matching_definition_and_its_line(self):
        self.write(
            {"pkg/a.py": "class Table:\n    def render_row(self):\n        return 'row'\n", "pkg/b.py": "def parse():\n    return 1\n"}
        )
        out = self.ask("rendering is wrong in render_row").stdout
        self.assertIn("  pkg/a.py:2  Table.render_row\n", out)
        self.assertNotIn("parse", out)

    def test_order_does_not_depend_on_the_hash_seed(self):
        words = ("foo", "bar", "baz", "qux")
        bodies = [" ".join(w for w, n in zip(words[i:] + words[:i], (1, 2, 3, 4)) for _ in range(n)) for i in range(4)]
        self.write({"m.py": "".join(f"def f{i}():\n    '''{b}'''\n\n\n" for i, b in enumerate(bodies))})
        seen = {tuple(self.symbols("foo bar baz qux", PYTHONHASHSEED=str(seed))) for seed in range(6)}
        self.assertEqual(len(seen), 1, seen)

    def test_equal_scores_are_ordered_by_path_and_line(self):
        self.write({p: "def same():\n    return 1\n" for p in ("b.py", "a.py", "c/d.py")})
        out = self.ask("same").stdout
        self.assertLess(out.index("a.py:1"), out.index("b.py:1"))
        self.assertLess(out.index("b.py:1"), out.index("c/d.py:1"))

    def test_one_name_in_two_files_is_listed_twice_but_once_per_file(self):
        self.write({"a.py": "def twin():\n    return 1\n\n\ndef twin():\n    return 2\n", "b.py": "def twin():\n    return 3\n"})
        self.assertEqual(self.symbols("twin"), ["twin", "twin"])

    def test_options_limit_the_lists(self):
        self.write({f"m{i}.py": f"def widget_{i}():\n    return 1\n" for i in range(6)})
        out = self.ask("--top=2", "--files", "1", "widget").stdout
        self.assertEqual((out.count(".py:"), out.count("  m")), (2, 3))
        self.assertEqual(self.ask("--files", "0", "widget").stdout.splitlines()[1][:6], "Likely")

    def test_skips_tests_docs_and_hidden_folders(self):
        self.write({p: "def widget():\n    return 1\n" for p in ("tests/a.py", "docs/b.py", ".hidden/c.py", "pkg/test_d.py", "pkg/e.py")})
        self.assertIn("of 1)", self.ask("widget").stdout)


class UnusualFiles(Repository):
    def test_files_that_do_not_parse_are_skipped(self):
        self.write(
            {
                "bad.py": "def broken(:\n",
                "deep.py": "x = " + "+".join(["1"] * 60000),
                "null.py": "a = 1\0",
                "ok.py": "def widget():\n    pass\n",
            }
        )
        self.assertEqual(self.symbols("widget broken"), ["widget"])

    def test_byte_order_mark_and_form_feed(self):
        self.write({"bom.py": "\ufeffdef widget():\n    return 1\n"})
        self.write({"feed.py": "X = 1\n\f\ndef first():\n    return 'zebra'\n\n\ndef second():\n    return 'giraffe'\n"})
        self.assertEqual(self.symbols("widget"), ["widget"])
        self.assertEqual(self.symbols("giraffe"), ["second"])

    def test_file_without_definitions_still_ranks_as_a_file(self):
        self.write({"settings.py": "WIDGET = 1\n"})
        self.assertIn("  settings.py\n", self.ask("widget").stdout)

    def test_size_limit(self):
        filler = "# filler\n"
        self.write(
            {"large.py": "def widget():\n    pass\n" + filler * 100_000, "huge.py": "def huge_widget():\n    pass\n" + filler * 120_000}
        )
        self.assertEqual(self.symbols("widget"), ["widget"])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "needs named pipes")
    def test_named_pipe_does_not_block(self):
        self.write({"ok.py": "def widget():\n    pass\n"})
        os.mkfifo(self.root / "pipe.py")
        done = subprocess.run([sys.executable, support.LOCALIZE, "--root", self.root, "widget"], capture_output=True, timeout=30)
        self.assertEqual(done.returncode, 0)


class Output(Repository):
    def test_length_limit_cuts_at_a_line_end(self):
        self.write({f"{LONG}_{i:03}.py": f"def {LONG}_{i:03}():\n    return 1\n" for i in range(60)})
        full = self.ask("--top", "60", "--max-chars", "100000", "widget holder").stdout
        for limit in (4000, 400, 83):
            out = self.ask("--top", "60", "--max-chars", limit, "widget holder").stdout
            self.assertLessEqual(len(out), limit)
            self.assertTrue(full.startswith(out), "a line was cut")
        self.assertGreater(len(full), 4000)

    def test_limit_too_small_for_anything(self):
        self.write({"a.py": "def widget():\n    pass\n"})
        self.assertEqual(self.ask("--max-chars", "10", "widget").returncode, 2)


class CommandLine(Repository):
    def setUp(self):
        super().setUp()
        self.write({"a.py": "def widget():\n    return 1\n"})

    def test_forms_of_the_query(self):
        for args, text in (
            (["widget"], ""),
            (["--query", "widget"], ""),
            (["--query=widget"], ""),
            (["--", "--top", "widget"], ""),
            ([], "widget"),
        ):
            with self.subTest(args):
                self.assertEqual(self.symbols(*args, text_in=text), ["widget"])

    def test_empty_query(self):
        for query in ("", "   ", "the of a", "\u554f\u984c"):
            with self.subTest(query):
                done = self.ask("--query", query)
                self.assertEqual((done.returncode, done.stdout), (1, "localize: empty query\n"))

    def test_invalid_root(self):
        done = self.ask("widget", root=self.root / "missing")
        self.assertEqual(done.returncode, 2)
        self.assertIn("is not a directory", done.stdout)
        self.assertEqual(self.ask("widget", root=self.root / "a.py").returncode, 2)

    def test_root_without_python(self):
        (self.root / "empty").mkdir()
        done = self.ask("widget", root=self.root / "empty")
        self.assertEqual(done.returncode, 1)
        self.assertIn("no parsable Python files", done.stdout)

    def test_roots_of_the_sandbox_are_found_in_its_checkout(self):
        if Path(localize.SANDBOX_ROOT).exists():
            self.skipTest("this machine has a /workspace")
        self.write({".git/HEAD": "", "pkg/b.py": "def widget():\n    return 1\n"})
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()

        def ask(root):
            return support.run(support.LOCALIZE, "--root", root, "widget", cwd=elsewhere, PWD="/", PYTHONPATH=str(self.root))

        for root in ("/workspace", "/workspace/", "/workspace/."):
            self.assertIn("a.py:1  widget", ask(root).stdout, root)
        for root in ("/workspace/pkg", "pkg", "./pkg/"):
            self.assertIn("  b.py:1  widget", ask(root).stdout, root)
        (self.root.parent / (self.root.name + "_outside")).mkdir()
        self.addCleanup((self.root.parent / (self.root.name + "_outside")).rmdir)
        outside = f"pkg/../../{self.root.name}_outside"
        for root in ("/workspace/missing", "/workspaces", "missing", "../missing", outside, ""):
            self.assertEqual(ask(root).returncode, 2, root)

    def test_relative_roots_from_the_skill_folder_mean_the_checkout(self):
        if Path(localize.SANDBOX_ROOT).exists():
            self.skipTest("this machine has a /workspace")
        self.write({".git/HEAD": "", "scripts/build.py": "def widget():\n    return 1\n"})
        skill = support.LOCALIZE.parents[1]

        def ask(root):
            return support.run(support.LOCALIZE, "--root", root, "widget", cwd=skill, PWD="/", PYTHONPATH=str(self.root))

        self.assertIn("a.py:1  widget", ask(".").stdout)
        self.assertIn("  build.py:1  widget", ask("scripts").stdout)
        self.assertEqual(ask("..").returncode, 2)

    def test_hidden_files_are_skipped(self):
        self.write({".adk_exec_0123abcd.py": "def widget():\n    return 'widget widget widget'\n"})
        self.assertNotIn(".adk_exec", self.ask("widget").stdout)

    def test_invalid_numbers(self):
        for args in (["--top", "0"], ["--top", "x"], ["--files", "-1"], ["--max-chars", "1.5"], ["--top"]):
            with self.subTest(args):
                done = self.ask("widget", *args)
                self.assertEqual(done.returncode, 2)
                self.assertIn(args[0], done.stdout)

    def test_repository_is_not_modified(self):
        before = sorted(p.name for p in self.root.rglob("*"))
        self.ask("widget")
        self.assertEqual(sorted(p.name for p in self.root.rglob("*")), before)


class Tokens(unittest.TestCase):
    def test_identifiers_are_split_and_kept_whole(self):
        self.assertEqual(localize.tokens("HTTPServer"), ["httpserver"])
        self.assertEqual(localize.tokens("renderTable"), ["rendertable", "render", "table"])
        self.assertEqual(localize.tokens("max_output_tokens"), ["max_output_tokens", "max", "output", "tokens"])

    def test_stop_words_and_single_letters_are_dropped(self):
        self.assertEqual(localize.tokens("the x is self.value"), ["value"])

    def test_scores_without_documents_or_matches(self):
        self.assertEqual(localize.bm25(["a"], []), [])
        self.assertEqual(localize.bm25(["zz"], ["alpha", "beta"]), [0.0, 0.0])


class SandboxContract(unittest.TestCase):
    def test_skill_runs_like_in_the_harness_sandbox(self):
        done = support.run("analysis/test_skill_sandbox.py")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
