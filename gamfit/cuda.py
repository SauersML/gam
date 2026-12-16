"""NVIDIA's libraries for the GPU build: what is loaded and what is installed.

The engine opens CUDA by library name. If nothing in the process has done so yet,
gamfit first loads the driver and one complete set of user-space libraries: the
system's, or else the one of the ``nvidia-*`` wheels.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from collections.abc import Iterable, Mapping
from importlib import util
from pathlib import Path
from typing import Any

__all__ = ["cuda_diagnostics", "cuda_subprocess_env"]

# Directory of the ``nvidia-*`` wheel, library, versions from new to old. The order
# is the loading order.
_USER_LIBRARIES = (
    ("cuda_runtime", "libcudart", (13, 12)),
    ("nvjitlink", "libnvJitLink", (13, 12)),
    ("cublas", "libcublasLt", (13, 12)),
    ("cublas", "libcublas", (13, 12)),
    ("cusparse", "libcusparse", (13, 12)),
    ("cusolver", "libcusolver", (13, 12, 11)),
)
_COMPILER = ("cuda_nvrtc", "libnvrtc", (13, 12))
_NAMES = {"libcuda", *(library for _, library, _ in (*_USER_LIBRARIES, _COMPILER))}


def cuda_diagnostics() -> dict[str, Any]:
    """Which CUDA libraries this process has loaded and which ones it could load.

    Returns
    -------
    dict
        ``mapped`` (the loaded files of each library), ``conflicts`` (the libraries
        loaded from more than one file), ``driver``, ``system_stacks`` and
        ``wheel_stacks`` (the complete sets found on disk) and
        ``wheel_library_dirs``.
    """
    mapped = _mapped_libraries()
    driver = _driver()
    return {
        "platform": sys.platform,
        "mapped": mapped,
        "conflicts": {name: paths for name, paths in mapped.items() if len(paths) > 1},
        "driver": None if driver is None else str(driver),
        "system_stacks": [[str(path) for path in stack] for stack in _system_stacks()],
        "wheel_stacks": [[str(path) for path in stack] for stack in _wheel_stacks()],
        "wheel_library_dirs": _wheel_library_dirs(),
    }


def cuda_subprocess_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """An environment in which a child process finds the CUDA wheels.

    Parameters
    ----------
    env:
        The environment to start from; this process's own when omitted. The wheels'
        library directories go first in its ``LD_LIBRARY_PATH``.
    """
    out = dict(os.environ if env is None else env)
    if directories := _wheel_library_dirs():
        inherited = [part for part in out.get("LD_LIBRARY_PATH", "").split(":") if part]
        out["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys([*directories, *inherited]))
    return out


def load_cuda_libraries() -> None:
    """Load the CUDA libraries the engine needs and the process does not have."""
    for path in _missing_libraries():
        try:
            ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL | os.RTLD_NOW)
        except OSError:
            continue
    if any(len(paths) > 1 for paths in _mapped_libraries().values()):
        sys.stderr.write(
            "[gamfit] WARNING: this process has loaded two CUDA stacks. That is usually "
            "harmless. If cublasDestroy_v2 aborts with 'double free or corruption', keep "
            "only one of them reachable: the system toolkit or the nvidia-*-cu12 wheels.\n"
            f"{json.dumps(cuda_diagnostics(), indent=2)}\n"
        )


def _missing_libraries() -> list[Path]:
    driver = _driver()
    if driver is None:
        # Without the driver the engine runs on the CPU, and user-space libraries
        # alone would make the process look half set up for CUDA.
        return []
    if mapped := _mapped_libraries():
        # Another package chose a stack already: never add a second one.
        return [] if "libcuda" in mapped else [driver]
    stacks = _system_stacks() or _wheel_stacks()
    return [driver, *stacks[0]] if stacks else []


def _mapped_libraries() -> dict[str, list[str]]:
    try:
        lines = Path("/proc/self/maps").read_text().splitlines()
    except OSError:
        return {}
    files = {line.split()[-1] for line in lines if "/" in line}
    mapped: dict[str, list[str]] = {}
    for path in sorted(files):
        name = path.rpartition("/")[2].split(".so", 1)[0]
        if name in _NAMES:
            mapped.setdefault(name, []).append(path)
    return mapped


def _driver() -> Path | None:
    for directory in map(
        Path,
        (
            "/usr/local/nvidia/lib64",
            "/usr/local/nvidia/lib",
            "/usr/local/cuda/compat",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib64",
            "/usr/lib/wsl/lib",
        ),
    ):
        named = _find(directory, "libcuda", (1,))
        if found := _existing([named] if named else sorted(directory.glob("libcuda.so.*"))):
            return found[0]
    return None


def _system_stacks() -> list[list[Path]]:
    def toolkit(root: Path) -> list[Path]:
        return [root / "lib64", root / "lib", root / "targets/x86_64-linux/lib"]

    directories = [
        *toolkit(Path("/usr/local/cuda")),
        *map(Path, ("/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib/wsl/lib")),
    ]
    for root in sorted(Path("/usr/local").glob("cuda-*")):
        directories += toolkit(root)
    stacks = (_stack([path] * len(_USER_LIBRARIES)) for path in _existing(directories))
    return [stack for stack in stacks if stack]


def _wheel_stacks() -> list[list[Path]]:
    stacks = (
        _stack([root / component / "lib" for component, _, _ in _USER_LIBRARIES])
        for root in _wheel_roots()
    )
    return [stack for stack in stacks if stack]


def _wheel_library_dirs() -> list[str]:
    directories = (
        root / component / "lib"
        for root in _wheel_roots()
        for component, library, versions in (*_USER_LIBRARIES, _COMPILER)
        if _find(root / component / "lib", library, versions)
    )
    return [str(path) for path in _existing(directories)]


def _wheel_roots() -> list[Path]:
    spec = util.find_spec("nvidia") if sys.platform == "linux" else None
    if spec is None or spec.submodule_search_locations is None:
        return []
    return _existing(map(Path, spec.submodule_search_locations))


def _stack(directories: list[Path]) -> list[Path]:
    """Every user-space library, each from its own directory, or nothing."""
    found = [
        _find(directory, library, versions)
        for directory, (_, library, versions) in zip(directories, _USER_LIBRARIES)
    ]
    complete = [path for path in found if path is not None]
    return _existing(complete) if len(complete) == len(found) else []


def _find(directory: Path, library: str, versions: tuple[int, ...]) -> Path | None:
    names = [*(f"{library}.so.{version}" for version in versions), f"{library}.so"]
    return next((directory / name for name in names if (directory / name).exists()), None)


def _existing(paths: Iterable[Path]) -> list[Path]:
    return list(dict.fromkeys(path.resolve() for path in paths if path.exists()))
