"""Consistency of the repository itself: links, generated files, and the copies that produced the published numbers."""

import ast
import difflib
import hashlib
import json
import random
import re
import shutil
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from urllib.parse import unquote

import support
import gold_core  # found through the path that support adds

ROOT = support.ROOT
DOCUMENTS = [p for p in ROOT.rglob("*.md") if not {".venv", "outputs", "work", "data"} & set(p.relative_to(ROOT).parts)]
LINK = re.compile(r"(?:\]\(|src(?:set)?=\"|href=\")([^)\"\s]+)")


def anchors(text):
    """Heading anchors as GitHub builds them: lower case, spaces to hyphens, punctuation dropped."""
    heads = re.findall(r"^#+ (.+)$", re.sub(r"^```.*?^```", "", text, flags=re.M | re.S), re.M)
    return {re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-") for h in heads}


class Links(unittest.TestCase):
    def test_relative_links_and_anchors_exist(self):
        self.assertIn(ROOT / "README.md", DOCUMENTS)
        for document in DOCUMENTS:
            for link in LINK.findall(document.read_text(encoding="utf-8")):
                if re.match(r"[a-z]+:", link):
                    continue
                path, _, anchor = unquote(link).partition("#")
                target = (document.parent / path).resolve() if path else document
                with self.subTest(document=document.name, link=link):
                    self.assertFalse(path.startswith("/"), "absolute path")
                    self.assertTrue(target.exists())
                    if anchor:
                        self.assertIn(anchor, anchors(target.read_text(encoding="utf-8")))

    def test_images_have_alternative_text(self):
        for document in DOCUMENTS:
            text = document.read_text(encoding="utf-8")
            for tag in re.findall(r"<img[^>]*>", text):
                self.assertRegex(tag, r'alt="[^"]{40,}"', document.name)
            self.assertEqual(re.findall(r"!\[\]\(", text), [], document.name)


class HistoricalCopies(unittest.TestCase):
    """The Kaggle kernels keep the code that produced the published C1 numbers."""

    def test_kernels_match_the_manifest(self):
        manifest = (ROOT / "reports/c1_manifest.json").read_text()
        for path in ("kaggle/gold_ast/gold_ast.py", "kaggle/bm25/bm25.py"):
            self.assertIn(f'"{path}": "{hashlib.sha256((ROOT / path).read_bytes()).hexdigest()}"', manifest)

    def test_current_gold_rule_agrees_with_the_published_one_on_ordinary_patches(self):
        """Random edits of standard-library modules, diffed as git does. The documented fixes concern other inputs."""
        source = (ROOT / "kaggle/gold_ast/gold_ast.py").read_text().split("# ===== Kaggle main")[0]
        old = types.ModuleType("published_gold_core")
        exec(compile(source, "gold_ast.py", "exec"), old.__dict__)
        rng, compared = random.Random(0), 0
        for module in (textwrap, json.decoder, difflib):
            lines = Path(module.__file__).read_text(encoding="utf-8").split("\n")[:-1]
            for _ in range(60):
                new = list(lines)
                for _ in range(rng.randint(1, 4)):
                    i, action = rng.randrange(len(new) - 3), rng.choice(("replace", "delete", "insert", "blank"))
                    indent = new[i][: len(new[i]) - len(new[i].lstrip())]
                    if action == "delete":
                        del new[i : i + rng.randint(1, 3)]
                    elif action == "replace":
                        new[i] = indent + "changed = 1"
                    else:
                        new.insert(i, "" if action == "blank" else indent + "added = 1")
                diff = "\n".join(difflib.unified_diff(lines, new, "a/m.py", "b/m.py", lineterm="", n=rng.choice((0, 3)))) + "\n"
                text = "\n".join(lines) + "\n"
                got, want = (list(m.attribute(m.parse_patch(diff).get("m.py", []), text)) for m in (gold_core, old))
                self.assertEqual(got, want, diff)
                compared += len(want)
        self.assertGreater(compared, 300)


class Notebook(unittest.TestCase):
    """notebook.ipynb is generated; its C3 cells run here because they need only the embedded public tables."""

    @classmethod
    def setUpClass(cls):
        cls.cells = json.loads((ROOT / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name)

    def code(self, start):
        return next("".join(c["source"]) for c in self.cells if c["cell_type"] == "code" and "".join(c["source"]).startswith(start))

    def test_matches_its_generator(self):
        copy = self.dir / "repository"
        for folder in ("src", "analysis", "kaggle", "results"):
            shutil.copytree(ROOT / folder, copy / folder, ignore=shutil.ignore_patterns("__pycache__"))
        done = support.run(copy / "src/make_notebook.py")
        self.assertEqual(done.returncode, 0, done.stderr)
        same = (copy / "notebook.ipynb").read_bytes() == (ROOT / "notebook.ipynb").read_bytes()
        self.assertTrue(same, "run: uv run python src/make_notebook.py")

    def test_embedded_files_and_c3_cells(self):
        project = self.dir / "project"
        (project / "data/raw").mkdir(parents=True)
        for cell in self.cells:
            source = "".join(cell["source"])
            if source.startswith("%%writefile {W}/"):
                head, body = source.split("\n", 1)
                target = self.dir / "files" / head.removeprefix("%%writefile {W}/")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(body if body.endswith("\n") else body + "\n", encoding="utf-8")
        sources = ast.literal_eval(self.code("SOURCES = ").split("=", 1)[1].split("}")[0] + "}")
        for name, digest in sources.items():
            self.assertEqual(hashlib.sha256((self.dir / "files" / name).read_bytes()).hexdigest(), digest, name)
        script = "\n".join([
            self.code("# Locate the inputs"), "import pandas as pd", f"shutil.copytree({str(self.dir / 'files')!r}, WORK, dirs_exist_ok=True)",
            self.code('run(["analysis/c3_report.py"'), self.code('run(["analysis/c3_overflow_edits.py"'),
            self.code("from IPython.display import Image").replace("display(Image", "print(len(Image").replace("width=800))", "width=800).data))"),
        ])  # fmt: skip
        (project / "cells.py").write_text(script, encoding="utf-8")
        done = support.run(project / "cells.py", cwd=project, TMPDIR=str(self.dir))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(len(list(self.dir.glob("g4swe-*"))), 1)
        self.assertIn("ok  overflow runs base, out8k = (26, 0)", done.stdout)
        self.assertIn("overflow runs 26; empty patch 26; successful edit-tool call 16; successfully edited a gold file 10", done.stdout)


class PublicFiles(unittest.TestCase):
    def test_python_sources_compile(self):
        for path in (p for f in ("analysis", "scripts", "src", "skill", "tests", "kaggle", "colab") for p in (ROOT / f).rglob("*.py")):
            ast.parse(path.read_text(encoding="utf-8"), str(path))
        ast.parse(support.LOCALIZE.read_text(encoding="utf-8"), feature_version=(3, 8))  # the skill promises Python 3.8

    def test_skill_folder_holds_only_submittable_files(self):
        extra = [p.name for p in (ROOT / "skill").rglob("*") if p.is_file() and p.suffix not in (".py", ".md")]
        self.assertEqual(extra, [], "a submission with other files is rejected")


if __name__ == "__main__":
    unittest.main()
