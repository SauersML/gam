"""Structural contracts for the published documentation.

``test_documentation_examples.py`` executes the code in the docs; this file
checks what a reader sees around that code: tables render as tables, every page
is reachable, and no runnable example grid-searches a smoothing parameter or a
basis size.
"""
from __future__ import annotations

from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
READMES = (ROOT / "README.md", ROOT / "README_PYPI.md")
PAGES = (*READMES, *sorted(DOCS_DIR.glob("*.md")))
FENCE_LINE = re.compile(r"^\s*```")
SEPARATOR = re.compile(r"^\|\s*:?-{3,}")
EXECUTABLE_PYTHON = re.compile(r"^```python[ \t]*\n(?P<body>.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)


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


def test_nav_and_index_reach_every_page():
    """A page is either in the site's nav or it does not belong in docs/."""
    nav = _nav_pages()
    pages = {path.name for path in DOCS_DIR.glob("*.md")}
    assert not sorted(set(nav) - pages), "nav names pages that do not exist"
    assert not sorted(pages - set(nav)), "pages missing from the mkdocs nav"
    index = (DOCS_DIR / "README.md").read_text(encoding="utf-8")
    for page in ("tour.md", "benchmarks.md"):
        assert f"({page})" in index, f"{page} is not linked from docs/README.md"


@pytest.mark.parametrize("path", PAGES, ids=lambda path: str(path.relative_to(ROOT)))
def test_no_executable_example_grid_searches(path):
    """Smoothing parameters come from REML/LAML, so no runnable example grid-searches.

    The migration guide quotes pyGAM's ``gridsearch()`` in a ``python no-exec``
    fence; that is a description of the other library, not an example.
    """
    for match in EXECUTABLE_PYTHON.finditer(path.read_text(encoding="utf-8")):
        body = match["body"]
        assert "GridSearchCV" not in body and "gridsearch(" not in body, body[:200]


@pytest.mark.parametrize("path", READMES, ids=lambda path: path.name)
def test_readme_shows_real_data_and_links_its_claims(path):
    """The first example uses real data, and every claim links to its evidence."""
    text = path.read_text(encoding="utf-8")
    example = re.search(r"^```python\n(.*?)^```", text, re.MULTILINE | re.DOTALL)
    assert example and "Rdatasets" in example[1], "the first example must use real data"
    section = re.search(r"^## Why use it\n(.*?)^## ", text, re.MULTILINE | re.DOTALL)
    assert section, "the README has no 'Why use it' section"
    claims = re.findall(r"^- \*\*.*?(?=^- \*\*|^\S|\Z)", section[1], re.MULTILINE | re.DOTALL)
    assert claims
    for claim in claims:
        assert re.search(r"\]\((?:https?://|docs/)[^)]+\)", claim), f"claim without evidence link: {claim[:60]}"
