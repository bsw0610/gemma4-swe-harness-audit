"""Paths and helpers shared by the tests. Run them all: uv run python -m unittest discover -s tests"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/c3_run_rows.csv"
EXCLUSIONS = ROOT / "results/c3_unjudgeable_tasks.csv"
LOCALIZE = ROOT / "skill/localize-code/scripts/localize.py"
sys.dont_write_bytecode = True  # a __pycache__ inside the skill folder would make a submission invalid
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "scripts"), str(LOCALIZE.parent)]


def run(*args, cwd=ROOT, text_in="", **env):
    """Run a Python script as a user would; returns the finished process with text output."""
    return subprocess.run(
        [sys.executable, *map(str, args)], cwd=cwd, input=text_in, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1", **env},
    )  # fmt: skip
