"""Rules for the Rust code that ships. Each one has a planted violation that it must find."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
# The names of test code. `random_effect_test.rs` holds a statistical test that ships.
TESTS = re.compile(
    r"(^|/)(tests|test_support)(/|\.rs$)|test-support/|_tests(_\d+)?\.rs$|/tests_\w*\.rs$"
)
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
        if TESTS.search(name):
            continue
        text = re.sub(PROSE, "''", (root / name).read_text(encoding="utf-8"), flags=re.S)
        code[name], *items = re.split(r"#\[cfg\((?:test|all\(test,[^\]]*)\)\]", text)
        for item in items:
            depth, end = 0, len(item)
            for found in re.finditer(r"[{};]", item):
                depth += {"{": 1, "}": -1, ";": 0}[found[0]]
                if depth <= 0:
                    # The last field of a literal ends with the literal.
                    end = found.end() if depth == 0 else found.start()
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
    # `get_or_init(|| value)` stores what is there already, so no worker waits for a calculation.
    call = re.compile(r"\.(into_)?par_\w+\(.*\bget_or_(try_)?init\((?!\|\| \w+\))", flags=re.S)
    code = _shipped(root, "-E", r"get_or_(try_)?init\(")
    return [name for name, text in code.items() if any(map(call.search, re.split(start, text)))]


def _copies_of_the_chunk_size(root: Path) -> list[str]:
    size = r"8 ?\* ?1024 ?\* ?1024|8192 ?\* ?1024|8 ?\* ?1_?048_?576|8_?388_?608"
    size += r"|8 ?<< ?20|1 ?<< ?23|8192 ?<< ?10"
    # With one more factor it is another size.
    size = rf"(?<![\w.])({size})(usize|u64)?(?! ?\* ?\d)(?![\d_])"
    # The constant itself, and a limit on the number of tasks that has the same value.
    own = ("const LIBRARY_ROW_CHUNK_TARGET_BYTES", "} else if bytes <=")
    lines = _git(root, "grep", "-nE", "1024|048|388|<<", "--", "*.rs")
    return [
        line.split(":")[0]
        for line in lines
        if re.search(size, line.split(":", 2)[2]) and not any(text in line for text in own)
    ]


Rule = Callable[[Path], list[str]]
RULES: dict[str, Rule] = {
    "a derivative is exact, never a difference of two values (#1440)": _finite_differences,
    # The other threads wait for the first call, and it can need one of them to finish.
    "a parallel loop does not make the first call of `get_or_init` (#1253)": (
        _first_calls_in_parallel
    ),
    "the size of a chunk of rows is LIBRARY_ROW_CHUNK_TARGET_BYTES (#2704)": (
        _copies_of_the_chunk_size
    ),
}
STEP = "fn slope() -> f64 {\n    let fd_step = 1e-6;\n}\n"
VIOLATIONS: list[tuple[Rule, str]] = [
    (_finite_differences, "#[cfg(test)]\nmod tests;\n" + STEP),
    (_finite_differences, "fn new() -> A {\n    A { #[cfg(test)] n: 0 }\n}\n" + STEP),
    *(
        (_first_calls_in_parallel, f"fn sum() {{\n    rows.{call}.map(|_| C.{first}(new))\n}}\n")
        for call in ("par_iter()", "into_par_iter()", "par_iter_mut()", "par_chunks(8)")
        for first in ("get_or_init", "get_or_try_init")
    ),
    *(
        (_copies_of_the_chunk_size, f"fn rows(p: usize) {{\n    {use}\n}}\n")
        for use in (
            "let bytes = 8 * 1024 * 1024;",
            "8 * 1024 * 1024 / (8 * p)",
            "(8 * 1024 * 1024 / p).max(1)",
            "if p > 8 * 1024 * 1024 && p < n {}",
            "f(8_388_608usize)",
            "8192 * 1024",
            "8 * 1048576",
            "1 << 23",
            "8 << 20",
            "8192 << 10",
        )
    ),
]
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
fn stored() {
    let sums = rows.par_iter().map(sum).collect();
    CACHE.get_or_init(|| sums)
}
const LIMIT: usize = 8 * 1024 * 1024 * 1024;
const SMALL: usize = 1024 * 1024;
#[cfg(all(test, target_os = "linux"))]
mod tests {
    fn fd_slope() {}
}
"""


@pytest.mark.parametrize("rule", RULES)
def test_the_code_follows_the_rule(rule: str) -> None:
    assert not RULES[rule](ROOT), rule


@pytest.mark.parametrize(("find", "violation"), VIOLATIONS)
def test_a_planted_violation_is_found(find: Rule, violation: str, tmp_path: Path) -> None:
    files = {
        "src/lib.rs": ALLOWED,
        "src/tests.rs": violation if find is not _copies_of_the_chunk_size else "",
        "src/smooth_test.rs": violation,
    }
    (tmp_path / "src").mkdir()
    for name, code in files.items():
        (tmp_path / name).write_text(code, encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "src")
    assert find(tmp_path) == ["src/smooth_test.rs"]
