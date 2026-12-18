"""Rules of the tree that neither the compiler nor clippy checks."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
import subprocess
import tomllib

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


def _with_attribute(root: Path, names: str) -> list[str]:
    """The files with one of the attributes, also inside a `cfg_attr` over several lines."""
    files = _git(root, "grep", "-lE", rf"#!?\[.*({names})|cfg_attr\($", "--", "*.rs")
    attribute = re.compile(rf"#!?\[[^\]]*\b({names})\b")
    return [
        name
        for name in files
        if attribute.search(re.sub(PROSE, "''", (root / name).read_text(encoding="utf-8"), flags=re.S))
    ]


def _ignored_tests(root: Path) -> list[str]:
    return _with_attribute(root, "ignore")


def _silenced_lints(root: Path) -> list[str]:
    # clippy's `allow_attributes` does not see `#[expect]`.
    return _with_attribute(root, "allow|expect")


def _sleeps(root: Path) -> list[str]:
    # A test may wait for another thread or process; what ships may not.
    code = _shipped(root, "-F", "thread::sleep(")
    return [name for name, text in code.items() if "thread::sleep(" in text]


def _build_dependent_code(root: Path) -> list[str]:
    either = r"debug_assertions|cfg!\(test"
    return [name for name, text in _shipped(root, "-E", either).items() if re.search(either, text)]


def _finite_differences(root: Path) -> list[str]:
    words = "finite.?diff|central.?(diff|fd)|numeric(al)?.gradient|numdiff|richardson"
    # Not `fdr`, the false discovery rate, and not the digits of a hexadecimal number.
    words += "|(?<![a-z0-9])fd_|_fd(?![a-z0-9])"
    code = _shipped(root, "-iE", "fd|diff|gradient|richardson")
    return [name for name, text in code.items() if re.search(words, text, flags=re.I)]


def _first_calls_in_parallel(root: Path) -> list[str]:
    # The other threads wait for the first call, and it can need one of them to finish.
    start = r"\n *(?=(?:pub(?:\([a-z]+\))? |async )*fn )"
    # `get_or_init(|| value)` stores what is there already, so no worker waits for a calculation.
    call = re.compile(r"\.(into_)?par_\w+\(.*\bget_or_(try_)?init\((?!\|\| \w+\))", flags=re.S)
    code = _shipped(root, "-E", r"get_or_(try_)?init\(")
    return [name for name, text in code.items() if any(map(call.search, re.split(start, text)))]


def _thread_dependent_factorizations(root: Path) -> list[str]:
    # faer's shorthand reads the global thread count, and its factor's last digits
    # change with it. `gam_linalg` factorizes with an explicit count.
    return _git(root, "grep", "-lF", "sp_cholesky(", "--", "*.rs")


def _cluster_details(root: Path) -> list[str]:
    # The brackets keep this file from matching itself.
    return _git(root, "grep", "-lE", "projects[/]standard|S[B]ATCH")


def _uncollected_python_tests(root: Path) -> list[str]:
    files = _git(root, "grep", "-lE", r"^[[:space:]]*(async )?def test_", "--", "*.py")
    collected = re.compile(
        r"(tests|bench|scripts/tests)/(.*/)?(test_[^/]*|[^/]*_test)\.py|tests/quality/quality_[^/]*\.py"
    )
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


RULES: dict[str, tuple[Callable[[Path], list[str]], str, *tuple[str, ...]]] = {
    "an ignored test is run by nobody: fix it or delete it": (
        _ignored_tests,
        "src/lib.rs",
        "#[test]\n    #[ignore = \"slow\"]\nfn check() {}\n",
        "#[test] #[ignore]\nfn check() {}\n",
        "#[test]\n#[cfg_attr(debug_assertions, ignore)]\nfn check() {}\n",
    ),
    "fix what a lint reports instead of silencing it": (
        _silenced_lints,
        "src/lib.rs",
        "#[expect(dead_code)]\nfn unused() {}\n",
        "#[inline] #[allow(dead_code)]\nfn unused() {}\n",
        "#[cfg_attr(\n    test,\n    allow(dead_code)\n)]\nfn unused() {}\n",
    ),
    "wait on the event itself instead of sleeping": (
        _sleeps,
        "src/lib.rs",
        "fn wait() {\n    std::thread::sleep(PAUSE);\n}\n#[cfg(test)]\nmod tests {}\n",
        "#[cfg(test)]\nuse a::b;\nfn wait() {\n    std::thread::sleep(PAUSE);\n}\n",
    ),
    "a debug build and a test run the code that ships": (
        _build_dependent_code,
        "src/lib.rs",
        "fn check() {\n    if cfg!(debug_assertions) {}\n}\n",
        "#[cfg(debug_assertions)]\nfn check() {}\n",
        "fn check() -> bool {\n    cfg!(test)\n}\n",
    ),
    "a derivative is exact, never a difference of two values (#1440)": (
        _finite_differences,
        "src/smooth_test.rs",
        "#[cfg(test)]\nmod tests;\nfn slope() -> f64 {\n    let fd_step = 1e-6;\n}\n",
        "fn new() -> A {\n    A { #[cfg(test)] n: 0 }\n}\nfn central_diff() {}\n",
    ),
    "a parallel loop does not make the first call of `get_or_init` (#1253)": (
        _first_calls_in_parallel,
        "src/lib.rs",
        "fn sum() {\n    rows.par_iter().map(|_| C.get_or_init(new))\n}\n",
        "fn sum() {\n    rows.into_par_iter().map(|_| C.get_or_try_init(new))\n}\n",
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
    "CI collects Python tests from test_*.py in tests/, bench/ and scripts/tests/, and tests/quality/quality_*.py": (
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


@pytest.mark.parametrize(
    ("rule", "text"), [(rule, text) for rule, (_, _, *texts) in RULES.items() for text in texts]
)
def test_a_planted_violation_is_caught(rule: str, text: str, tmp_path: Path) -> None:
    find, name, *_ = RULES[rule]
    (tmp_path / name).parent.mkdir(parents=True)
    (tmp_path / name).write_text(text, encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", name)
    assert find(tmp_path) == [name]
