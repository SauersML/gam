"""Executable contracts for the Markdown examples shipped to users.

A ``python`` fence is executable documentation, not pseudocode.  API signatures
belong in ``text`` fences.  Examples that need other software, a GPU or many
minutes use ``python no-exec``; their number is capped so the tag stays an exception.

The ``python`` fences of one page run in order in one namespace, as they do for a
reader who works through the page: a fence may use what an earlier one defined.
A page starts as an empty script, so it imports, loads or
simulates everything it uses.  The harness injects no data and no model.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
READMES = (ROOT / "README.md", ROOT / "README_PYPI.md")
DOCS = (*READMES, *sorted((ROOT / "docs").glob("*.md")))
FENCE = re.compile(r"^```(?P<language>python|bash|sh)[ \t]*\n(?P<body>.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
# Every fence opening whose info string names Python, at any indentation.
PYTHON_INFO = re.compile(r"^(?P<indent>[ \t]*)```(?P<info>py(?:thon|con)?\b[^\n]*)$", re.MULTILINE)
NOT_EXECUTED = "python no-exec"
# Raising this number needs a reason.
NOT_EXECUTED_CAP = 1


def examples(language: str):
    """Each distinct example once: the two READMEs share most of theirs."""
    seen = set()
    for path in DOCS:
        source = path.read_text(encoding="utf-8")
        for match in FENCE.finditer(source):
            if match["language"] != language or match["body"] in seen:
                continue
            seen.add(match["body"])
            line = source.count("\n", 0, match.start()) + 2
            yield pytest.param(path, line, match["body"], id=f"{path.relative_to(ROOT)}:{line}")


def python_fence_infos():
    for path in DOCS:
        source = path.read_text(encoding="utf-8")
        for match in PYTHON_INFO.finditer(source):
            line = source.count("\n", 0, match.start()) + 1
            yield f"{path.relative_to(ROOT)}:{line}", match["indent"], match["info"].rstrip()


def test_python_fences_are_executed_or_explicitly_not():
    """A Python fence either runs or says it does not, and few say it does not.

    An unrecognised info string such as ``python skip``, or an indented
    ``python`` fence, would otherwise drop an example from the run without
    anyone deciding so.
    """
    infos = list(python_fence_infos())
    unknown = [
        (where, indent + info) for where, indent, info in infos
        if info != NOT_EXECUTED and (info != "python" or indent)
    ]
    assert not unknown, f"python fences that neither run nor say they do not: {unknown}"
    not_executed = [where for where, _, info in infos if info == NOT_EXECUTED]
    assert len(not_executed) <= NOT_EXECUTED_CAP, (
        f"{len(not_executed)} `{NOT_EXECUTED}` fences exceed the cap of {NOT_EXECUTED_CAP}; "
        f"make the new ones runnable: {not_executed}"
    )


PAGES_WITH_PYTHON = [
    path for path in DOCS
    if any(match["language"] == "python" for match in FENCE.finditer(path.read_text(encoding="utf-8")))
]


# Each page runs in its own process, so that a page which hangs fails by name.
PAGE_SECONDS = 300


@pytest.mark.parametrize("path", PAGES_WITH_PYTHON, ids=lambda path: str(path.relative_to(ROOT)))
def test_python_documentation_page(path, tmp_path):
    source = path.read_text(encoding="utf-8")
    # Everything but the python fences becomes a blank line, so a traceback names
    # the line of the page itself.
    lines = [""] * (source.count("\n") + 1)
    for match in FENCE.finditer(source):
        if match["language"] == "python":
            start = source.count("\n", 0, match.start("body"))
            body = match["body"].splitlines()
            lines[start:start + len(body)] = body
    # Not the page's own name: a script called sklearn.py hides scikit-learn.
    script = tmp_path / f"page_{path.stem}.py"
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, script.name], cwd=tmp_path, env={**os.environ, "MPLBACKEND": "Agg"},
        text=True, capture_output=True, timeout=PAGE_SECONDS,
    )
    assert completed.returncode == 0, (
        f"{path.relative_to(ROOT)}\n{completed.stdout[-2000:]}\n{completed.stderr[-4000:]}"
    )


def synthetic_data() -> pd.DataFrame:
    """The rows behind the CSV files that the command-line examples read."""
    n = 120
    rng = np.random.default_rng(20260917)
    x = np.linspace(0.1, 4.0, n)
    risk = 1.0 / (1.0 + np.exp(-(x - 2.0)))
    return pd.DataFrame({
        "x": x, "age": 30 + 10 * x, "bmi": rng.normal(25.0, 4.0, n), "z": rng.normal(size=n),
        "y": 1 + np.sin(x) + x / 3 + rng.normal(0.0, 0.3, n), "site": np.resize(["A", "B", "C"], n),
        "entry": 0.0, "exit": 1.0 + rng.exponential(8.0 / (0.5 + risk)),
        "event": (rng.uniform(size=n) < 0.7).astype(float),
        "case": (rng.uniform(size=n) < risk).astype(float),
    })


def soil_data() -> pd.DataFrame:
    """Compositions along ``x``, for the example with a response on the simplex."""
    rng = np.random.default_rng(20260917)
    x = np.linspace(0.1, 4.0, 120)
    sand = 0.2 + 0.08 * np.sin(x) + rng.normal(0.0, 0.01, x.size)
    silt = 0.3 + 0.08 * np.cos(x) + rng.normal(0.0, 0.01, x.size)
    return pd.DataFrame({"x": x, "sand": sand, "silt": silt, "clay": 1.0 - sand - silt})


@pytest.fixture(scope="session")
def cli_inputs():
    """The rows and the saved model behind the files the CLI examples name."""
    import gamfit

    frame = synthetic_data()
    return frame, gamfit.fit(frame, "y ~ x")


def _cli_binary() -> Path:
    configured = os.environ.get("GAM_CLI_BIN")
    candidates = [Path(configured)] if configured else []
    candidates += [ROOT / "target/release/gam", ROOT / "target/debug/gam"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise AssertionError("build the CLI first with `cargo build --release -p gam-cli`")


def cli_examples():
    for language in ("bash", "sh"):
        for parameter in examples(language):
            # pytest.param stores positional values in ``values``.
            path, line, code = parameter.values
            if re.search(r"^gam ", code, re.MULTILINE):
                yield pytest.param(path, line, code, id=parameter.id)


@pytest.mark.parametrize("path,line,code", list(cli_examples()))
def test_cli_documentation_example(path, line, code, tmp_path, cli_inputs):
    frame, model = cli_inputs
    for name in ("train.csv", "new.csv"):
        frame.to_csv(tmp_path / name, index=False)
    soil_data().to_csv(tmp_path / "soil.csv", index=False)
    model.save(tmp_path / "model.gam")
    env = os.environ.copy()
    env["PATH"] = f"{_cli_binary().parent}{os.pathsep}{env.get('PATH', '')}"
    completed = subprocess.run(
        code, shell=True, executable="/bin/bash", cwd=tmp_path, env=env,
        text=True, capture_output=True, timeout=120,
    )
    assert completed.returncode == 0, (
        f"{path.relative_to(ROOT)}:{line}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
