"""Every Python test runs in a workflow that starts by itself (#1512), and a slow Rust test is
stopped alone and by its name (#1393)."""

from __future__ import annotations

import re
import subprocess
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = [
    path.read_text(encoding="utf-8") for path in (ROOT / ".github/workflows").glob("*.yml")
]


def commands(workflows: list[str], tool: str) -> list[str]:
    """The lines that call ``tool`` in the workflows that nobody has to start."""
    by_itself = re.compile(r"^  (push|pull_request|schedule):", re.M)
    text = "\n".join(workflow for workflow in workflows if by_itself.search(workflow))
    lines = [line.strip() for line in text.replace("\\\n", " ").splitlines()]
    return [line for line in lines if re.search(tool, line) and not line.startswith("#")]


def named_files(workflows: list[str]) -> list[str]:
    """The files that a run names, alone or by a pattern. Pytest reads them whatever they are called."""
    text = " ".join(commands(workflows, "-m pytest "))
    return re.findall(r"[\w./*-]+\.py\b", text.replace('"$GITHUB_WORKSPACE"/', ""))


def unreached(workflows: list[str], tests: list[str]) -> list[str]:
    """The tests outside all files and folders that run, and the markers left out of every run."""
    named: set[str] = set()
    left_out: set[str] = set()
    chosen: set[str] = set()
    for line in commands(workflows, "-m (pytest|unittest discover) "):
        options = re.split("-m (?:pytest|unittest discover) ", line)[1]
        marked = re.search(r'-m (?:"([^"]*)"|(\w+))', options)
        words = (marked[1] or marked[2]).replace("not ", "not_").split() if marked else []
        left_out |= {word.removeprefix("not_") for word in words if word.startswith("not_")}
        only = {word for word in words if not word.startswith("not_")} - {"and", "or"}
        chosen |= only
        if not only and " -p test" not in f" {options}":
            options = options.replace("$GITHUB_WORKSPACE/", "")
            named |= {word.strip("/") for word in re.findall(r"[\w./-]+", options)}
    named.discard(".")
    lost = [test for test in tests if not named & {test, *map(str, Path(test).parents)}]
    return lost + sorted(left_out - chosen)


def test_every_python_test_runs_by_itself(pytestconfig: Any) -> None:
    listed = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "*.py"], capture_output=True, text=True, check=True
    ).stdout.split()
    defines_a_test = re.compile(r"^(class Test.*:|(async )?def test_)", re.M)
    tests = [
        name
        for name in listed
        if (ROOT / name).is_file()
        and defines_a_test.search((ROOT / name).read_text(encoding="utf-8"))
    ]
    patterns = pytestconfig.getini("python_files")
    collected = [name for name in tests if any(fnmatch(Path(name).name, p) for p in patterns)]
    named = named_files(WORKFLOWS)
    hidden = [
        name
        for name in sorted(set(tests) - set(collected))
        if name.startswith("tests/") and not any(fnmatch(name, pattern) for pattern in named)
    ]
    assert not hidden, f"pytest passes over files with these names: {hidden}"
    assert len(collected) > 100
    assert not unreached(WORKFLOWS, collected)


def test_a_lost_test_and_a_lost_marker_are_found() -> None:
    by_hand = "on:\n  workflow_dispatch:\n    run: python -m pytest tools/\n"
    daily = 'on:\n  schedule:\n    run: python -m pytest \\\n      tests/ -m "not slow"\n'
    tests = ["tests/deep/test_a.py", "tools/test_b.py"]
    assert unreached([by_hand, daily], tests) == ["tools/test_b.py", "slow"]
    assert unreached([daily, daily.replace("not slow", "slow")], tests[:1]) == []


def test_a_file_that_pytest_passes_over_needs_a_run_that_names_it() -> None:
    daily = """on:
  schedule:
    run: python -m pytest \\
      "$GITHUB_WORKSPACE"/tests/deep/deep_*.py
"""
    assert named_files([daily]) == ["tests/deep/deep_*.py"]
    assert named_files([daily.replace("schedule", "workflow_dispatch")]) == []
    assert named_files([daily.replace("deep/deep_*.py", "")]) == []


def test_a_slow_rust_test_is_stopped_alone() -> None:
    settings = (ROOT / ".config/nextest.toml").read_text(encoding="utf-8")
    default = settings.split("[profile.default]")[1].split("\n[")[0]
    assert re.search(r"^slow-timeout = .*terminate-after", default, re.M)
    lines = commands(WORKFLOWS, r"\bcargo (nextest|test)\b")
    assert not [line for line in lines if re.search(r"\btimeout\b.*\bcargo", line)]
    shards = [line for line in lines if "--partition" in line]
    assert shards
    # The number of parts is the size of the matrix, so no test is left out.
    part = r"--partition \"count:\$\{\{ matrix\.\w+ \}\}/\$\{\{ (needs|matrix)\."
    assert all(re.search(part, line) and "--no-fail-fast" in line for line in shards)
