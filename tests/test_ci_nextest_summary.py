"""The daily Rust run counts as measured only when every test of the archive ran (#2705, #2818)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "nextest_summary.py"
_SPEC = importlib.util.spec_from_file_location("nextest_summary", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
summary: Any = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = summary
_SPEC.loader.exec_module(summary)


def _listing(*ignored: bool, other: int = 0) -> str:
    """What ``cargo nextest list`` prints for these tests and ``other`` that the filter drops."""
    cases = {
        f"test_{i}": {"ignored": flag, "filter-match": {"status": "matches"}}
        for i, flag in enumerate(ignored)
    }
    for i in range(other):
        cases[f"other_{i}"] = {"ignored": False, "filter-match": {"status": "mismatch"}}
    return json.dumps({"rust-suites": {"gam-linalg": {"testcases": cases}}})


def test_a_listing_is_reduced_to_its_counts(tmp_path: Path) -> None:
    listing, output = tmp_path / "listing.json", tmp_path / "counts.json"
    call = ["--reduce-listing", str(listing), "--output", str(output)]
    listing.write_text("")
    assert summary.main(call) == 1 and not output.exists()
    listing.write_text(_listing(False, False, True, other=4))
    assert summary.main(call) == 0
    assert json.loads(output.read_text()) == {"selected": 3, "runnable": 2}


@pytest.mark.parametrize(
    "listing, message",
    [
        ('{"rust-suites": {"gam', "not JSON"),
        ('{"rust-suites": {}}', "names no test binary"),
        (_listing(other=3), "selects no test at all"),
    ],
)
def test_a_listing_without_tests_is_refused(listing: str, message: str) -> None:
    with pytest.raises(summary.CoverageError, match=message):
        summary.read_archive_population(listing)


def _measure(folder: Path, logs: list[str], runnable: int) -> Any:
    paths = [folder / f"shard-{index}.log" for index in range(1, len(logs) + 1)]
    for path, log in zip(paths, logs):
        path.write_text(log)
    archive = summary.ArchivePopulation(selected=runnable, runnable=runnable)
    return summary.measure_workspace_test_population(paths, expected_shards=3, archive=archive)


RAN = "Summary [1.23s] 60 tests run: 59 passed, 1 failed, 120 skipped\n"


def test_complete_runs_are_measured(tmp_path: Path) -> None:
    """Failures do not matter here, nor do colors or a summary without skipped tests."""
    logs = [RAN, f"\x1b[31m{RAN}\x1b[0m", "Summary [1.0s] 60 tests run: 60 passed\n"]
    measured = _measure(tmp_path, logs, 180)
    assert (measured.total, measured.expected) == (180, 180)
    assert measured.per_shard == ((1, 60), (2, 60), (3, 60))


@pytest.mark.parametrize(
    "logs, runnable, message",
    [
        ([RAN, RAN, RAN], 182, "ran 180 of the 182 runnable tests.*2 were never accounted for"),
        ([RAN, RAN, RAN], 170, "run more than once"),
        ([RAN, RAN, "interrupted\n"], 180, "0 terminal nextest summaries"),
        ([RAN, RAN, RAN + RAN], 180, "2 terminal nextest summaries"),
        ([RAN, RAN], 120, r"missing=\[3\]"),
    ],
)
def test_incomplete_runs_are_refused(
    tmp_path: Path, logs: list[str], runnable: int, message: str
) -> None:
    with pytest.raises(summary.CoverageError, match=message):
        _measure(tmp_path, logs, runnable)
