"""What ``pip install gamfit`` brings along."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

PROJECT = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]


def _names(requirements: list[str]) -> set[str]:
    return {re.split(r"[^\w.-]", item.strip())[0].lower() for item in requirements}


def test_an_install_brings_numpy_and_leaves_the_cuda_libraries_to_an_extra() -> None:
    """``import gamfit`` needs numpy (#218). The CUDA wheels are over 1.4 GB (#220)."""
    base = _names(PROJECT["dependencies"])
    assert "numpy" in base
    assert not [name for name in base if name.startswith("nvidia")]
    extra = _names(PROJECT["optional-dependencies"]["cuda"])
    assert {"nvidia-cublas-cu12", "nvidia-cuda-nvrtc-cu12", "nvidia-cuda-runtime-cu12"} <= extra
