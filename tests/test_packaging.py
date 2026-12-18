"""What ``pip install gamfit`` brings along."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

PROJECT = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]


def _names(requirements: list[str]) -> set[str]:
    return {re.split(r"[^\w.-]", item.strip())[0].lower() for item in requirements}


def test_an_install_brings_numpy() -> None:
    """``import gamfit`` needs numpy (#218)."""
    assert "numpy" in _names(PROJECT["dependencies"])
