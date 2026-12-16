"""Rules of the tree that neither the compiler nor clippy checks."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
import subprocess
import tomllib

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _git(root: Path, *args: str) -> list[str]:
    done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    assert done.returncode in (0, 1) and not done.stderr, done.stderr
    return done.stdout.splitlines()


def _ignored_tests(root: Path) -> list[str]:
    return _git(root, "grep", "-lE", r"^[[:space:]]*#\[ignore", "--", "*.rs")


def _silenced_lints(root: Path) -> list[str]:
    # clippy's `allow_attributes` does not see `#[expect]`.
    attribute = r"^[[:space:]]*#!?\[(cfg_attr\(.*, *)?(allow|expect)\("
    return _git(root, "grep", "-lE", attribute, "--", "*.rs")


def _sleeps(root: Path) -> list[str]:
    # A test may wait for another thread or process; what ships may not.
    files = _git(root, "grep", "-lF", "thread::sleep(", "--", "src/*.rs", "crates/*/src/*.rs")
    shipped = (name for name in files if "test" not in name)
    return [
        name
        for name in shipped
        if "thread::sleep(" in (root / name).read_text(encoding="utf-8").split("#[cfg(test)]")[0]
    ]


def _thread_dependent_factorizations(root: Path) -> list[str]:
    # faer's shorthand reads the global thread count, and its factor's last digits
    # change with it. `gam_linalg` factorizes with an explicit count.
    return _git(root, "grep", "-lF", "sp_cholesky(", "--", "*.rs")


def _cluster_details(root: Path) -> list[str]:
    # The brackets keep this file from matching itself.
    return _git(root, "grep", "-lE", "projects[/]standard|S[B]ATCH")


def _uncollected_python_tests(root: Path) -> list[str]:
    files = _git(root, "grep", "-lE", r"^[[:space:]]*(async )?def test_", "--", "*.py")
    collected = re.compile(r"(tests|bench|scripts/tests)/(.*/)?(test_[^/]*|[^/]*_test)\.py")
    return [name for name in files if not collected.fullmatch(name)]


def _long_rust_files(root: Path) -> list[str]:
    files = _git(root, "ls-files", "*.rs")
    return [name for name in files if (root / name).read_bytes().count(b"\n") > 10_000]


def _crates_with_their_own_lints(root: Path) -> list[str]:
    manifests = _git(root, "ls-files", "Cargo.toml", "crates/*/Cargo.toml")
    return [
        name
        for name in manifests
        if tomllib.loads((root / name).read_text(encoding="utf-8")).get("lints") != {"workspace": True}
    ]


RULES: dict[str, tuple[Callable[[Path], list[str]], str, str]] = {
    "an ignored test is run by nobody: fix it or delete it": (
        _ignored_tests,
        "src/lib.rs",
        "#[test]\n    #[ignore = \"slow\"]\nfn check() {}\n",
    ),
    "fix what a lint reports instead of silencing it": (
        _silenced_lints,
        "src/lib.rs",
        "#[expect(dead_code)]\nfn unused() {}\n",
    ),
    "wait on the event itself instead of sleeping": (
        _sleeps,
        "src/lib.rs",
        "fn wait() {\n    std::thread::sleep(PAUSE);\n}\n#[cfg(test)]\nmod tests {}\n",
    ),
    "a sparse factorization names its thread count": (
        _thread_dependent_factorizations,
        "src/lib.rs",
        "let factor = matrix.sp_cholesky(Side::Lower)?;\n",
    ),
    "cluster paths and batch headers stay out of the repository": (
        _cluster_details,
        "bench/run.sh",
        "#S" + "BATCH --time=1:00\n",
    ),
    "CI collects Python tests from test_*.py in tests/, bench/ and scripts/tests/": (
        _uncollected_python_tests,
        "tests/workflow_checks.py",
        "def test_a_workflow():\n    assert True\n",
    ),
    "a Rust file has at most 10,000 lines": (_long_rust_files, "src/lib.rs", "//\n" * 10_001),
    "every crate inherits [workspace.lints]": (
        _crates_with_their_own_lints,
        "crates/a/Cargo.toml",
        "[package]\nname = \"a\"\n[lints.rust]\nwarnings = \"allow\"\n",
    ),
}


@pytest.mark.parametrize("rule", RULES)
def test_the_tree_follows_the_rule(rule: str) -> None:
    assert not RULES[rule][0](ROOT), rule


@pytest.mark.parametrize("rule", RULES)
def test_a_planted_violation_is_caught(rule: str, tmp_path: Path) -> None:
    find, name, text = RULES[rule]
    (tmp_path / name).parent.mkdir(parents=True)
    (tmp_path / name).write_text(text, encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", name)
    assert find(tmp_path) == [name]
