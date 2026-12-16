"""A ``#[pyfunction]`` that the module does not register compiles, but nobody can call it."""

import re
from pathlib import Path

from gamfit import _rust

SOURCES = Path(__file__).resolve().parents[1] / "crates" / "gam-pyffi" / "src"
FUNCTION = re.compile(r"^\s*#\[pyfunction.*?^\s*(?:pub(?:\(\w+\))? )?fn (\w+)", re.M | re.S)


def test_every_rust_function_is_registered() -> None:
    names = [name for path in SOURCES.rglob("*.rs") for name in FUNCTION.findall(path.read_text())]
    assert "fit_event_history" in names, "the sources of the module are somewhere else"
    assert [name for name in names if not hasattr(_rust, name)] == []
