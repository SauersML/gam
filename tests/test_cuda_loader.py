"""Which CUDA libraries gamfit loads before it imports the engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gamfit import cuda

SYSTEM = ("libcudart.so.12", "libnvJitLink.so.12", "libcublasLt.so.12", "libcublas.so.12",
          "libcusparse.so.12", "libcusolver.so.11")
WHEEL = {"cuda_runtime": SYSTEM[:1], "nvjitlink": SYSTEM[1:2], "cublas": SYSTEM[2:4],
         "cusparse": SYSTEM[4:5], "cusolver": SYSTEM[5:], "cuda_nvrtc": ("libnvrtc.so.12",)}


def _touch(directory: Path, names) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).touch()
    return [(directory / name).resolve() for name in names]


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A machine with a driver, a system toolkit and the wheels, and nothing loaded."""
    driver = _touch(tmp_path / "driver", ["libcuda.so.1"])[0]
    system = _touch(tmp_path / "cuda/lib64", SYSTEM)
    wheels = tmp_path / "nvidia"
    for component, names in WHEEL.items():
        _touch(wheels / component / "lib", names)
    monkeypatch.setattr(cuda, "_mapped_libraries", dict)
    monkeypatch.setattr(cuda, "_driver", lambda: driver)
    monkeypatch.setattr(cuda, "_system_stacks", lambda: [cuda._stack([system[0].parent] * 6)])
    monkeypatch.setattr(cuda, "_wheel_roots", lambda: [wheels])
    return driver, system, wheels


def test_the_driver_and_the_system_stack_come_first(host) -> None:
    driver, system, _ = host
    assert cuda._missing_libraries() == [driver, *system]


def test_an_incomplete_system_stack_leaves_the_wheels(host, monkeypatch) -> None:
    driver, system, wheels = host
    system[-1].unlink()
    assert cuda._stack([system[0].parent] * 6) == []
    monkeypatch.setattr(cuda, "_system_stacks", list)
    loaded = cuda._missing_libraries()
    assert loaded[0] == driver and [path.name for path in loaded[1:]] == list(SYSTEM)
    assert all(wheels.resolve() in path.parents for path in loaded[1:])


def test_a_stack_in_use_only_gains_the_driver(host, monkeypatch) -> None:
    mapped = {"libcublas": ["/opt/libcublas.so.12"]}
    monkeypatch.setattr(cuda, "_mapped_libraries", lambda: mapped)
    assert cuda._missing_libraries() == [host[0]]
    mapped["libcuda"] = ["/opt/libcuda.so.1"]
    assert cuda._missing_libraries() == []


def test_nothing_is_loaded_without_a_driver(host, monkeypatch) -> None:
    monkeypatch.setattr(cuda, "_driver", lambda: None)
    assert cuda._missing_libraries() == []


def test_two_loaded_stacks_warn_and_do_not_raise(host, monkeypatch, capsys) -> None:
    both = ["/opt/venv/libcublas.so.12", "/usr/local/cuda/lib64/libcublas.so.12"]
    monkeypatch.setattr(
        cuda, "_mapped_libraries", lambda: {"libcuda": ["/lib/libcuda.so.1"], "libcublas": both}
    )
    cuda.load_cuda_libraries()
    warning = capsys.readouterr().err
    assert "two CUDA stacks" in warning
    assert json.loads(warning[warning.index("{") :])["conflicts"] == {"libcublas": both}


def test_a_child_process_finds_the_wheels_first(host) -> None:
    env = cuda.cuda_subprocess_env({"LD_LIBRARY_PATH": "/usr/local/cuda/lib64", "A": "1"})
    first, *middle, last = env["LD_LIBRARY_PATH"].split(":")
    wheels = host[2].resolve()
    assert first == str(wheels / "cuda_runtime/lib") and last == "/usr/local/cuda/lib64"
    assert str(wheels / "cuda_nvrtc/lib") in middle and env["A"] == "1"
