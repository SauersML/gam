"""Rules for the Rust code that ships. Each one has a planted violation that it must find."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Comments, texts and characters.
PROSE = r"""//[^\n]*|/\*.*?\*/|\br(#*)".*?"\1|"(?:\\.|[^"\\])*"|'(?:\\.[^']*|[^\\'])'"""


def _git(root: Path, *args: str) -> list[str]:
    done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    assert done.returncode in (0, 1) and not done.stderr, done.stderr
    return done.stdout.splitlines()


def _shipped(root: Path, *grep: str) -> dict[str, str]:
    """The files with a match, without prose and without the items that only tests see."""
    code = {}
    for name in _git(root, "grep", "-l", *grep, "--", "src/*.rs", "crates/*/src/*.rs"):
        if "test" in name:
            continue
        text = re.sub(PROSE, "''", (root / name).read_text(encoding="utf-8"), flags=re.S)
        code[name], *items = re.split(r"#\[cfg\((?:test|all\(test,[^\]]*)\)\]", text)
        for item in items:
            depth, end = 0, len(item)
            for found in re.finditer(r"[{};]", item):
                depth += {"{": 1, "}": -1, ";": 0}[found[0]]
                if depth == 0:
                    end = found.end()
                    break
            code[name] += item[end:]
    return code


def _finite_differences(root: Path) -> list[str]:
    words = "finite.?diff|central.?(diff|fd)|numeric(al)?.gradient|numdiff|richardson"
    # Not `fdr`, the false discovery rate, and not the digits of a hexadecimal number.
    words += "|(?<![a-z0-9])fd_|_fd(?![a-z0-9])"
    code = _shipped(root, "-iE", "fd|diff|gradient|richardson")
    return [name for name, text in code.items() if re.search(words, text, flags=re.I)]


def _first_calls_in_parallel(root: Path) -> list[str]:
    start = r"\n *(?=(?:pub(?:\([a-z]+\))? |async )*fn )"
    call = re.compile(r"\.(into_)?par_iter\(.*\bget_or_init\(", flags=re.S)
    code = _shipped(root, "-F", "get_or_init(")
    return [name for name, text in code.items() if any(map(call.search, re.split(start, text)))]


def _copies_of_the_chunk_size(root: Path) -> list[str]:
    size = r"8 ?\* ?1024 ?\* ?1024|8_?388_?608|8 ?<< ?20|1 ?<< ?23"
    size = rf"(^|[^0-9.])({size})([^0-9_]*;|[^0-9_* ]|$)"
    # The constant itself, and a limit on the number of tasks that has the same value.
    own = ("const LIBRARY_ROW_CHUNK_TARGET_BYTES", "} else if bytes <=")
    lines = _git(root, "grep", "-nE", size, "--", "*.rs")
    return [line.split(":")[0] for line in lines if not any(text in line for text in own)]


RULES: dict[str, tuple[Callable[[Path], list[str]], str]] = {
    "a derivative is exact, never a difference of two values (#1440)": (
        _finite_differences,
        "#[cfg(test)]\nmod tests;\nfn slope() -> f64 {\n    let fd_step = 1e-6;\n}\n",
    ),
    # The other threads wait for the first call, and it can need one of them to finish.
    "a parallel loop does not make the first call of `get_or_init` (#1253)": (
        _first_calls_in_parallel,
        "fn sum() {\n    rows.par_iter().map(|row| row * CACHE.get_or_init(build)).sum()\n}\n",
    ),
    "the size of a chunk of rows is LIBRARY_ROW_CHUNK_TARGET_BYTES (#2704)": (
        _copies_of_the_chunk_size,
        "const CHUNK_BYTES: usize = 8 * 1024 * 1024;\n",
    ),
}
ALLOWED = """//! No finite differences here.
fn control() -> f64 {
    let family_fdr = "fd_step"; // central differences
    let seed = 0xd6e8_feb8_6659_fd93;
}
fn build() {
    rows.par_iter().sum()
}
fn cached() {
    CACHE.get_or_init(build)
}
const LIMIT: usize = 8 * 1024 * 1024 * 1024;
#[cfg(all(test, target_os = "linux"))]
mod tests {
    fn fd_slope() {}
}
"""


@pytest.mark.parametrize("rule", RULES)
def test_the_code_follows_the_rule(rule: str) -> None:
    assert not RULES[rule][0](ROOT), rule


@pytest.mark.parametrize("rule", RULES)
def test_a_planted_violation_is_found(rule: str, tmp_path: Path) -> None:
    find, violation = RULES[rule]
    (tmp_path / "src").mkdir()
    (tmp_path / "src/lib.rs").write_text(ALLOWED, encoding="utf-8")
    (tmp_path / "src/other.rs").write_text(violation, encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "src")
    assert find(tmp_path) == ["src/other.rs"]
