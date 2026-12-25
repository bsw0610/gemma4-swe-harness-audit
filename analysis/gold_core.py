"""Gold-location core. kaggle/gold_ast and kaggle/gold_mutation embed the competition-era copy that produced the reported numbers;
this file is the reusable version. It differs from that copy only in the fixes listed under "Post-competition fixes".

attribute(patch_hunks, src) maps every changed old-file line of a code file to the innermost
enclosing def/class of the base snapshot (ast).

Rules (v2, after Codex audit A01/A11):
- A hunk is split into change blocks: maximal runs of '-'/'+' lines between context lines.
- Replacement block (has '-' lines): attributed to the scopes of its removed old lines only.
  Its '+' lines are NOT treated as insertions (A01 fix).
- Pure insertion block (only '+'), inserted between old lines a and a+1 (v3, audit 2 N01/N02):
  * decorator-only block (only '@' lines and continuation, no def/class) placed right before an existing scope T
    whose header column equals the decorator indent -> owner = T (the existing definition gains a decorator);
  * otherwise owner = innermost scope S that lexically encloses the gap and whose body column the new code sits in:
    S.start <= a' <= S.end, where a' = last non-blank old line <= a (trailing blank lines after a scope still belong to it),
    and indent(first non-blank '+' line) > S.col. A new method -> its class; a new top-level def/class -> '<module>'.
- '\\ No newline at end of file' lines are ignored; '+++ /dev/null' (deleted files) are skipped.
- Whitespace-only blocks (every removed old line and every added line is blank) are formatting, not gold: skipped,
  unless they lie inside a multi-line string literal (tokenize), where blank lines are part of the value (N06).

Post-competition fixes (tests/test_gold_attribution.py). Each one makes the code follow the rules above in a case where the
competition-era copy did not; all other patches give the same result in both. Whether a competition patch contains such a case
has not been checked, because the patches are not in this repository.
- Inside a hunk, the line counts of its "@@" header decide what is patch body: a removed line that starts with "-- " (or an
  added one with "++ ") is not a "--- " / "+++ " file header.
- Only newlines end a line. A form feed or U+2028 inside a line no longer shifts the line numbers after it.
- A decorator added between an existing decorator and its def belongs to that definition, as one added above it does.
- A blank line inside a multi-line f-string counts as part of the string (Python 3.12+ tokenizes f-strings separately).
- File headers may carry a tab and a timestamp or a quoted path, and the base file may start with a byte-order mark.
Known limit: an insertion is placed by the indentation of its first non-blank line, so one that starts with a comment in
column 0 is attributed to the module even inside a function.
"""
import ast
import io
import re
import tokenize

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
TEST_RE = re.compile(r"(^|/)tests?/|(^|/)test_[^/]*$|_test\.py$")


def split_lines(text):
    """Lines as git and ast count them; str.splitlines also breaks on form feeds and Unicode separators."""
    lines = text.replace("\r\n", "\n").split("\n")
    return lines[:-1] if lines[-1] == "" else lines


def header_path(text):
    """Path from a "--- " / "+++ " header: no timestamp, no a/ or b/ prefix, C-style quoting undone."""
    p = text.split("\t")[0].strip()
    if len(p) > 1 and p[0] == p[-1] == '"':
        p = ast.literal_eval("b" + p).decode("utf-8", "replace")
    return p[2:] if p.startswith(("a/", "b/")) else p


def code_file(path):
    return path.endswith(".py") and not TEST_RE.search(path) and not path.startswith(("docs/", "docs_src/"))


def parse_patch(patch):
    """{path: [hunk]}; hunk = {'old_start', 'header', 'blocks': [{'removed': [old line nos], 'added': [text],
    'after': old line no. preceding the block}], 'old_path': path before the patch, or None}"""
    files, cur, hunk, old, block, old_path = {}, None, None, 0, None, None
    left_old = left_new = 0  # body lines the current hunk header still announces
    for line in split_lines(patch):
        body = hunk is not None and ((left_old > 0 and line[:1] == "-") or (left_new > 0 and line[:1] == "+"))
        if line.startswith("--- ") and not body:
            old_path = header_path(line[4:])
            continue
        if line.startswith("+++ ") and not body:
            p = header_path(line[4:])
            cur = None if p == "/dev/null" else p
            if cur is not None:
                files.setdefault(cur, [])
            hunk = None
            continue
        if cur is None:
            continue
        m = HUNK_RE.match(line)
        if m:
            old = int(m.group(1)) if (m.group(2) is None or m.group(2) != "0") else int(m.group(1)) + 1
            left_old, left_new = (int(g) if g is not None else 1 for g in (m.group(2), m.group(4)))
            hunk = {"old_start": int(m.group(1)), "header": line, "blocks": [], "old_path": old_path}
            files[cur].append(hunk)
            block = None
            continue
        if hunk is None or line.startswith("\\"):
            continue
        if line.startswith("-") or line.startswith("+"):
            if block is None:
                block = {"removed": [], "added": [], "after": old - 1}
                hunk["blocks"].append(block)
            if line.startswith("-"):
                block["removed"].append(old)
                old += 1
                left_old -= 1
            else:
                block["added"].append(line[1:])
                left_new -= 1
        else:
            block = None
            old += 1
            left_old -= 1
            left_new -= 1
    return files


def scopes(src):
    """[(start, end, qualname, kind, col, line of the def/class keyword)] for every def/class; start includes decorators."""
    tree = ast.parse(src)
    out = []

    def walk(node, prefix):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = f"{prefix}.{ch.name}" if prefix else ch.name
                start = min([ch.lineno] + [d.lineno for d in ch.decorator_list])
                kind = {ast.FunctionDef: "def", ast.AsyncFunctionDef: "async_def", ast.ClassDef: "class"}[type(ch)]
                out.append((start, ch.end_lineno, q, kind, ch.col_offset, ch.lineno))
                walk(ch, q)
            else:
                walk(ch, prefix)
    walk(tree, "")
    return out


def innermost(sc, line):
    best = None
    for s in sc:
        if s[0] <= line <= s[1] and (best is None or (s[1] - s[0]) < (best[1] - best[0])):
            best = s
    return best


def _indent(text):
    return len(text) - len(text.lstrip(" \t"))


DEF_RE = re.compile(r"\s*(async\s+def|def|class)\b")


def insertion_owner(sc, a, added, lines):
    nonblank = [t for t in added if t.strip()]
    if not nonblank:
        return None
    ind = _indent(nonblank[0])
    top = [t for t in nonblank if _indent(t) == ind]
    decorator_only = top[0].lstrip().startswith("@") and not any(DEF_RE.match(t) for t in top)
    if decorator_only:
        nxt = [x for x in sc if x[0] <= a + 1 <= x[5] and x[4] == ind]
        if nxt:
            return min(nxt, key=lambda x: x[1] - x[0])
    a2 = a
    while a2 > 0 and a2 <= len(lines) and not lines[a2 - 1].strip():
        a2 -= 1
    cands = [x for x in sc if x[0] <= a2 <= x[1] and ind > x[4]]
    return min(cands, key=lambda x: x[1] - x[0]) if cands else None


def string_continuation_lines(src):
    """Old line numbers that lie inside a multi-line string literal (after its first line)."""
    out, open_fstrings = set(), []
    starts = {getattr(tokenize, n, None) for n in ("FSTRING_START", "TSTRING_START")} - {None}  # absent before 3.12 / 3.14
    ends = {getattr(tokenize, n, None) for n in ("FSTRING_END", "TSTRING_END")} - {None}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.STRING and tok.end[0] > tok.start[0]:
                out.update(range(tok.start[0] + 1, tok.end[0] + 1))
            elif tok.type in starts:
                open_fstrings.append(tok.start[0])
            elif tok.type in ends:
                out.update(range(open_fstrings.pop() + 1, tok.end[0] + 1))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return out


def attribute(hunks, src):
    """Yield (hunk_index, qualname | '<module>', kind, line, block_type)."""
    src = src.removeprefix("\ufeff")
    sc = scopes(src)
    lines = split_lines(src)
    in_string = string_continuation_lines(src)
    for hi, h in enumerate(hunks):
        seen = set()
        for b in h["blocks"]:
            removed_text = [lines[ln - 1] if 0 < ln <= len(lines) else "x" for ln in b["removed"]]
            if all(not t.strip() for t in removed_text + b["added"]):
                inside = any(ln in in_string for ln in b["removed"]) or (not b["removed"] and (b["after"] + 1) in in_string)
                if not inside:
                    continue
                s_ = innermost(sc, b["removed"][0] if b["removed"] else b["after"] + 1)
                key = s_[2] if s_ else "<module>"
                if key not in seen:
                    seen.add(key)
                    yield hi, key, (s_[3] if s_ else "module"), (b["removed"] or [b["after"]])[0], "string_ws"
                continue
            if b["removed"]:
                for ln in b["removed"]:
                    s = innermost(sc, ln)
                    key = s[2] if s else "<module>"
                    if key not in seen:
                        seen.add(key)
                        yield hi, key, (s[3] if s else "module"), ln, "replace"
            else:
                s = insertion_owner(sc, b["after"], b["added"], lines)
                key = s[2] if s else "<module>"
                if key not in seen:
                    seen.add(key)
                    yield hi, key, (s[3] if s else "module"), b["after"], "insert"
