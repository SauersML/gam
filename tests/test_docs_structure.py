"""Structural contracts for the published documentation.

``test_documentation_examples.py`` executes the code in the docs; this file
checks what a reader sees around that code: tables render as tables and every page
is reachable.
"""
from __future__ import annotations

import ast
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
READMES = (ROOT / "README.md", ROOT / "README_PYPI.md")
PAGES = (*READMES, *sorted(DOCS_DIR.glob("*.md")))
FENCE_LINE = re.compile(r"^\s*```")
SEPARATOR = re.compile(r"^\|\s*:?-{3,}")


MKDOCS = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")


def _nav_pages() -> list[str]:
    nav = re.search(r"^nav:\n((?:[ \t]+.*\n)+)", MKDOCS, re.MULTILINE)
    assert nav, "mkdocs.yml has no nav"
    return re.findall(r"^\s*- (?:[^:\n]+: )?(\S+\.md)\s*$", nav[1], re.MULTILINE)


def _table_cell_count(line: str) -> int:
    # Pipes inside code spans or escaped as ``\|`` do not separate cells.
    plain = re.sub(r"`[^`]*`", "code", line.replace(r"\|", "pipe"))
    return plain.strip().strip("|").count("|") + 1


def _prose_lines(path: Path) -> list[tuple[int, str]]:
    in_fence = False
    lines = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if FENCE_LINE.match(line):
            in_fence = not in_fence
            lines.append((number, ""))
        else:
            lines.append((number, "" if in_fence else line))
    return lines


@pytest.mark.parametrize("path", PAGES, ids=lambda path: str(path.relative_to(ROOT)))
def test_markdown_tables_are_well_formed(path):
    """Every table starts after a blank line, has a separator row and a fixed width.

    A table row that continues onto an unpiped line, or that follows a line of
    prose, is rendered as a paragraph of pipes instead of a table.
    """
    lines = _prose_lines(path)
    problems = []
    for index, (number, line) in enumerate(lines):
        if not line.startswith("|"):
            continue
        previous = lines[index - 1][1] if index else ""
        if previous.startswith("|"):
            continue
        following = lines[index + 1][1] if index + 1 < len(lines) else ""
        if previous.strip() or not SEPARATOR.match(following):
            problems.append(f"{number}: table header is not preceded by a blank line and followed by a separator")
            continue
        width = _table_cell_count(line)
        for row_number, row in lines[index + 1:]:
            if not row.startswith("|"):
                if row.strip():
                    problems.append(f"{row_number}: text directly after a table row: {row[:60]!r}")
                break
            if _table_cell_count(row) != width:
                problems.append(f"{row_number}: {_table_cell_count(row)} cells in a {width}-column table")
    assert not problems, f"{path.relative_to(ROOT)}:\n" + "\n".join(problems)


def test_every_public_name_has_an_entry_in_the_reference():
    """Those of the package itself, and of each submodule that the reference lists."""
    page = (DOCS_DIR / "api-reference.md").read_text(encoding="utf-8")
    entries = set(re.findall(r"^::: (\S+)", page, re.MULTILINE))
    modules = re.findall(r"^\| `(gamfit\.\w+)` \|", page, re.MULTILINE)
    assert len(modules) > 5, "the table of submodules is gone"
    missing = []
    for module in {"gamfit", *modules} - entries:
        path = ROOT / module.replace(".", "/")
        path = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__":
                names = ast.literal_eval(node.value)
                missing += [f"{module}.{name}" for name in names if f"{module}.{name}" not in entries]
    assert sorted(missing) == ["gamfit.__version__"]


def test_the_table_of_commands_is_complete():
    source = (ROOT / "crates/gam-cli/src/main/cli_args.rs").read_text(encoding="utf-8")
    commands = re.search(r"^pub(?:\(crate\))? enum Command \{\n(.*?)^\}", source, re.MULTILINE | re.DOTALL)
    assert commands, "the command line has no enum Command"
    names = re.findall(r"^    ([A-Z]\w+)\(", commands[1], re.MULTILINE)
    page = (DOCS_DIR / "cli.md").read_text(encoding="utf-8")
    listed = re.findall(r"^\| `gam ([a-z-]+)", page, re.MULTILINE)
    assert sorted(listed) == sorted(re.sub(r"(?<!^)(?=[A-Z])", "-", name).lower() for name in names)


def test_nav_and_index_reach_every_page():
    """A page is either in the site's nav or it does not belong in docs/."""
    nav = _nav_pages()
    pages = {path.name for path in DOCS_DIR.glob("*.md")}
    assert not sorted(set(nav) - pages), "nav names pages that do not exist"
    assert not sorted(pages - set(nav)), "pages missing from the mkdocs nav"
    index = (DOCS_DIR / "README.md").read_text(encoding="utf-8")
    for page in ("tour.md", "benchmarks.md"):
        assert f"({page})" in index, f"{page} is not linked from docs/README.md"
