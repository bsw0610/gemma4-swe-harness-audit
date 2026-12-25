"""gold_core: unified diff parsing and attribution of changed lines to definitions."""

import textwrap
import unittest

import support
from gold_core import attribute, code_file, parse_patch, scopes, split_lines

SOURCE = textwrap.dedent('''\
    import os

    LIMIT = 3


    @first
    @second
    def decorated(x):
        return x


    class Outer:
        size = 1

        @property
        def value(self):
            def inner():
                return 1
            return inner()

        class Nested:
            def deep(self):
                return 2

        async def later(self):
            return 3


    def text():
        return """one

    two"""
    ''')


def line_of(text, source=SOURCE):
    """1-based number of the first line with this text, indentation ignored."""
    return [t.strip() for t in source.split("\n")].index(text) + 1


def patch(old_start, old, new, body, path="pkg/m.py"):
    return f"--- a/{path}\n+++ b/{path}\n@@ -{old_start},{old} +{old_start},{new} @@\n{body}"


def replaced(text, source=SOURCE):
    """Symbols credited when exactly this line is replaced."""
    return owners(patch(line_of(text, source), 1, 1, f"-{text}\n+changed = 0\n"), source)


def inserted(after, added, source=SOURCE):
    """Symbols credited when `added` lines are inserted below the line `after` (zero context, as in diff -U0)."""
    n = line_of(after, source)
    body = "".join(f"+{t}\n" for t in added)
    return owners(f"--- a/pkg/m.py\n+++ b/pkg/m.py\n@@ -{n},0 +{n + 1},{len(added)} @@\n{body}", source)


def owners(diff, source=SOURCE):
    return [symbol for _, symbol, *_ in attribute(parse_patch(diff)["pkg/m.py"], source)]


class ExistingCases(unittest.TestCase):
    def test_competition_era_cases_still_pass(self):
        done = support.run("analysis/test_gold_core.py")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(done.stdout.count("OK "), 14)
        self.assertNotIn("FAIL", done.stdout)


class Replacement(unittest.TestCase):
    def test_innermost_definition_is_credited(self):
        self.assertEqual(replaced("return 1"), ["Outer.value.inner"])
        self.assertEqual(replaced("return inner()"), ["Outer.value"])
        self.assertEqual(replaced("return 2"), ["Outer.Nested.deep"])
        self.assertEqual(replaced("return 3"), ["Outer.later"])

    def test_class_body_and_module_level(self):
        self.assertEqual(replaced("size = 1"), ["Outer"])
        self.assertEqual(replaced("LIMIT = 3"), ["<module>"])

    def test_decorator_line_belongs_to_its_definition(self):
        self.assertEqual(replaced("@first"), ["decorated"])
        self.assertEqual(replaced("@property"), ["Outer.value"])

    def test_deletion_spanning_two_definitions_credits_both(self):
        start = line_of("return 2")
        lines = SOURCE.split("\n")[start - 1 : start + 3]
        self.assertEqual(owners(patch(start, 4, 0, "".join(f"-{t}\n" for t in lines))), ["Outer.Nested.deep", "Outer", "Outer.later"])


class Insertion(unittest.TestCase):
    def test_statement_goes_to_the_enclosing_body(self):
        self.assertEqual(inserted("return inner()", ["        x = 1"]), ["Outer.value"])
        self.assertEqual(inserted("def inner():", ["            y = 1"]), ["Outer.value.inner"])

    def test_new_definition_goes_to_its_container(self):
        self.assertEqual(inserted("return 3", ["", "    def extra(self):", "        pass"]), ["Outer"])
        self.assertEqual(inserted("LIMIT = 3", ["", "def fresh():", "    pass"]), ["<module>"])

    def test_decorator_above_between_and_below_existing_ones(self):
        self.assertEqual(inserted("", ["@zeroth"], source="\n" + SOURCE.split("\n", 5)[5]), ["decorated"])
        self.assertEqual(inserted("@first", ["@between"]), ["decorated"])
        self.assertEqual(inserted("@second", ["@last"]), ["decorated"])
        self.assertEqual(inserted("@property", ["    @cached"]), ["Outer.value"])

    def test_new_decorated_definition_is_not_credited_to_the_next_one(self):
        self.assertEqual(inserted("LIMIT = 3", ["", "", "@first", "def fresh():", "    pass"]), ["<module>"])

    def test_known_limit_leading_comment_in_column_zero(self):
        self.assertEqual(inserted("return inner()", ["# note", "        x = 1"]), ["<module>"])


class Whitespace(unittest.TestCase):
    def test_blank_lines_are_formatting(self):
        n = line_of("LIMIT = 3") + 1
        self.assertEqual(owners(patch(n, 1, 0, "-\n")), [])
        self.assertEqual(owners(f"--- a/pkg/m.py\n+++ b/pkg/m.py\n@@ -{n},0 +{n + 1},1 @@\n+\n"), [])

    def test_blank_line_inside_a_string_is_content(self):
        n = line_of('return """one') + 1
        self.assertEqual(owners(patch(n, 1, 0, "-\n")), ["text"])

    def test_blank_line_inside_an_f_string_is_content(self):
        source = 'def f(b):\n    return f"""a\n\n{b}"""\n'
        self.assertEqual(owners(patch(3, 1, 0, "-\n"), source), ["f"])


class Parsing(unittest.TestCase):
    def test_removed_line_that_looks_like_a_file_header(self):
        source = 'def f():\n    return """\n-- note\nend"""\n\n\ndef g():\n    return 2\n'
        diff = patch(3, 6, 5, '--- note\n end"""\n \n \n def g():\n-    return 2\n+    return 3\n')
        blocks = parse_patch(diff)["pkg/m.py"][0]["blocks"]
        self.assertEqual([b["removed"] for b in blocks], [[3], [8]])
        self.assertEqual(owners(diff, source), ["f", "g"])

    def test_added_line_that_looks_like_a_file_header(self):
        diff = patch(1, 1, 2, " x = 1\n+++ y\n")
        self.assertEqual(list(parse_patch(diff)), ["pkg/m.py"])
        self.assertEqual(parse_patch(diff)["pkg/m.py"][0]["blocks"][0]["added"], ["++ y"])

    def test_only_newlines_end_a_line(self):
        self.assertEqual(split_lines("a\fb\r\nc\u2028d\n"), ["a\fb", "c\u2028d"])
        self.assertEqual(split_lines(""), [])
        source = "x = 1\n\f\ndef f():\n    a = 1\n    return a\n"
        self.assertEqual(owners(patch(2, 4, 4, " \f\n def f():\n     a = 1\n-    return a\n+    return 2\n"), source), ["f"])

    def test_paths_with_timestamp_or_quotes(self):
        for header, path in (
            ("+++ b/pkg/a.py\t2024-01-01 00:00:00", "pkg/a.py"),
            ('+++ "b/pkg/\\303\\251.py"', "pkg/\u00e9.py"),
            ("+++ b/with space.py\t", "with space.py"),
        ):
            with self.subTest(header):
                self.assertEqual(list(parse_patch(f"--- a/x.py\n{header}\n@@ -1 +1 @@\n-a\n+b\n")), [path])

    def test_deleted_files_are_skipped_and_the_next_file_is_read(self):
        diff = "--- a/old.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n" + patch(1, 1, 1, "-a\n+b\n")
        self.assertEqual(list(parse_patch(diff)), ["pkg/m.py"])

    def test_no_newline_marker_does_not_count_as_a_line(self):
        diff = patch(1, 1, 1, "-a\n\\ No newline at end of file\n+b\n\\ No newline at end of file\n")
        self.assertEqual(parse_patch(diff)["pkg/m.py"][0]["blocks"], [{"removed": [1], "added": ["b"], "after": 0}])

    def test_code_files_exclude_tests_and_docs(self):
        self.assertTrue(code_file("pkg/testing_tools.py"))
        for path in ("tests/a.py", "pkg/test_a.py", "pkg/a_test.py", "docs/conf.py", "docs_src/x.py", "a.md"):
            self.assertFalse(code_file(path), path)

    def test_byte_order_mark(self):
        self.assertEqual(owners(patch(2, 1, 1, "-    return 1\n+    return 2\n"), "\ufeffdef f():\n    return 1\n"), ["f"])

    def test_scopes_start_at_the_first_decorator(self):
        start, _, name, kind, _, keyword = scopes(SOURCE)[0]
        self.assertEqual((name, kind, start, keyword), ("decorated", "def", line_of("@first"), line_of("def decorated(x):")))


if __name__ == "__main__":
    unittest.main()
