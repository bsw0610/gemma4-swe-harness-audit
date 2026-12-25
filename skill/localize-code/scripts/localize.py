"""Rank the functions/classes of a Python repository by relevance to an issue text (BM25 over AST spans).

Pure standard library (Python >= 3.8). Read-only: never writes inside the repository.
Usage:
    python3 localize.py "issue text ..."                 # query from arguments
    python3 localize.py < issue.txt                      # query from stdin
    python3 localize.py --root /workspace --top 15 --files 5 --max-chars 4000 "..."
    run_skill_script(skill_name="localize-code", file_path="scripts/localize.py", args={"query": "issue text"})
Repository root: --root if given; a --root that is not a directory is an error, except in the sandbox (see below). Without --root,
the first git checkout among /workspace (docker sandbox), $PWD and $PYTHONPATH (subprocess sandbox: the wrapper runs from a
temporary directory, and "/workspace" is rewritten only in shell commands, not inside scripts), else the first of those that
exists, else the current directory. The harness calls the task repository /workspace in every sandbox, so a --root that does not
exist is looked up in that repository if it is relative or starts with /workspace ("/workspace/pkg", "pkg"). So is every relative
--root (".") when the script runs from the skill's own folder, as it does in the subprocess sandbox.
Skipped at any depth: SKIP_DIRS below (tests, docs, examples, benchmarks, build output, virtual environments), hidden files
and folders, test files, and files that do not parse. Of several definitions with one qualified name, only the best match is listed.
Output (plain text, < 4,000 characters, cut at a line end): top files, then top symbols as `path:line  qualified.name`.
Exit status: 0 with a ranking, 1 for an empty query or a root without Python code, 2 for invalid arguments.
"""
import ast
import collections
import itertools
import math
import os
import re
import sys

SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", "env", "build", "dist",
             ".tox", ".nox", ".mypy_cache", ".pytest_cache", "site-packages", "docs", "doc", "docs_src",
             "examples", "tests", "test", "testing", "benchmarks"}
TEST_FILE = re.compile(r"(^test_.*|.*_test)\.py$")
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CAMEL = re.compile(r"_|(?<=[a-z0-9])(?=[A-Z])")
STOP = set("""the a an and or of to in for is are be this that with on as it by not if from at we can should when use
using was were has have had but so do does did into than then there their them they you your our its also only
self none true false return def class import""".split())
MAX_FILE_BYTES = 1_000_000
SANDBOX_ROOT = "/workspace"
SKILL_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


def tokens(text):
    out = []
    for word in TOKEN.findall(text):
        parts = [p for p in CAMEL.split(word) if p]
        for t in [word] + (parts if len(parts) > 1 else []):
            t = t.lower()
            if len(t) > 1 and t not in STOP:
                out.append(t)
    return out


def python_files(root):
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith("."))
        for f in sorted(files):
            # Hidden files: the harness keeps its own wrapper, with the query text in it, in the repository during the call.
            if f.endswith(".py") and not f.startswith(".") and not TEST_FILE.match(f):
                p = os.path.join(d, f)
                try:
                    if os.path.isfile(p) and os.path.getsize(p) <= MAX_FILE_BYTES:
                        yield p
                except OSError:
                    pass


def units(root):
    """Yield (relative path, line, qualified name, text) for every def/class (decorators included) and each file."""
    for path in python_files(root):
        rel = os.path.relpath(path, root)
        try:
            with open(path, encoding="utf-8-sig", errors="replace") as fh:  # -sig: a byte-order mark is not a syntax error
                src = fh.read()
            tree = ast.parse(src)
        except (SyntaxError, ValueError, OSError, RecursionError, MemoryError):
            continue
        lines = src.split("\n")  # as ast counts them; splitlines would also break on form feeds
        yield rel, 1, None, src
        stack = [(tree, "")]
        while stack:
            node, prefix = stack.pop()
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    q = f"{prefix}.{ch.name}" if prefix else ch.name
                    start = min([ch.lineno] + [d.lineno for d in ch.decorator_list])
                    end = getattr(ch, "end_lineno", None) or start
                    yield rel, ch.lineno, q, "\n".join(lines[start - 1:end])
                    stack.append((ch, q))
                else:
                    stack.append((ch, prefix))


def bm25(query_terms, docs, k1=1.2, b=0.75):
    tfs = [collections.Counter(tokens(d)) for d in docs]
    n = len(tfs) or 1
    avg = sum(sum(t.values()) for t in tfs) / n or 1.0
    df = collections.Counter(w for t in tfs for w in t)
    scores = []
    for t in tfs:
        dl = sum(t.values())
        s = 0.0
        for w in query_terms:
            if w in t:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * t[w] * (k1 + 1) / (t[w] + k1 * (1 - b + b * dl / avg))
        scores.append(s)
    return scores


def find_root(given):
    """The directory to search, or None when an explicit root does not exist."""
    in_skill_dir = given is not None and not os.path.isabs(given) and os.path.realpath(os.getcwd()) == SKILL_DIR
    if given is not None and os.path.isdir(given) and not in_skill_dir:
        return given
    cands = [SANDBOX_ROOT, os.environ.get("PWD", "")] + os.environ.get("PYTHONPATH", "").split(os.pathsep)
    cands = [c for c in cands if c and os.path.isdir(c)] or [os.getcwd()]
    repo = next((c for c in cands if os.path.isdir(os.path.join(c, ".git"))), cands[0])
    if given is None:
        return repo
    inside = os.path.relpath(given, SANDBOX_ROOT) if os.path.isabs(given) else os.path.normpath(given)
    path = os.path.normpath(os.path.join(repo, inside))
    return path if given and inside.split(os.sep)[0] != os.pardir and os.path.isdir(path) else None


def parse_args(argv):
    """(options, query words). Raises ValueError with a readable message for a missing or invalid option value."""
    opts, words = {"--root": None, "--top": 15, "--files": 5, "--max-chars": 4000}, []
    it = iter(argv)
    for a in it:
        name, eq, value = a.partition("=")
        if eq and (name in opts or name == "--query"):
            it = itertools.chain([value], it)
            a = name
        if a == "--":  # run_skill_script puts '--' before positional_args: the rest is query text
            words.extend(it)
        elif a in opts or a == "--query":
            value = next(it, None)
            if value is None:
                raise ValueError(f"{a} needs a value")
            if a == "--query":
                words.append(value)
            elif a == "--root":
                opts[a] = value
            else:
                least = 0 if a == "--files" else 1
                if not re.fullmatch(r"[0-9]+", value.strip()) or int(value) < least:
                    raise ValueError(f"{a} needs a whole number of at least {least}, got {value!r}")
                opts[a] = int(value)
        else:
            words.append(a)
    return opts, words


def main(argv):
    try:
        opts, words = parse_args(argv)
    except ValueError as e:
        print(f"localize: {e}")
        return 2
    top, top_files, max_chars = opts["--top"], opts["--files"], opts["--max-chars"]
    query = " ".join(words) if words or sys.stdin.isatty() else sys.stdin.read()
    q = sorted(set(tokens(query)))  # sorted: float sums, and so ties, must not depend on the hash seed
    if not q:
        print("localize: empty query")
        return 1
    root = find_root(opts["--root"])
    if root is None:
        print(f"localize: --root {opts['--root']!r} is not a directory")
        return 2
    files, syms = [], []
    for rel, line, qual, text in units(root):
        (files if qual is None else syms).append((rel, line, qual, text))
    if not files:
        print(f"localize: no parsable Python files under {root}")
        return 1
    fs = bm25(q, [t for *_, t in files])
    ss = bm25(q, [t for *_, t in syms])
    file_rank = sorted(range(len(files)), key=lambda i: (-fs[i], files[i][0]))[:top_files]
    seen, sym_rank = set(), []
    for i in sorted(range(len(syms)), key=lambda i: (-ss[i], syms[i][0], syms[i][1])):
        key = (syms[i][0], syms[i][2])
        if key not in seen and ss[i] > 0:
            seen.add(key)
            sym_rank.append(i)
        if len(sym_rank) >= top:
            break
    out = [f"Likely files (BM25 over {len(files)} non-test files):"]
    out += [f"  {files[i][0]}" for i in file_rank if fs[i] > 0]
    out.append(f"Likely functions/classes (of {len(syms)}):")
    out += [f"  {syms[i][0]}:{syms[i][1]}  {syms[i][2]}" for i in sym_rank]
    kept, size = [], 0
    for line in out:
        size += len(line) + 1  # the newline
        if size > max_chars:
            break
        kept.append(line)
    if not kept:
        print(f"localize: --max-chars {max_chars} is too small for any result")
        return 2
    print("\n".join(kept))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
