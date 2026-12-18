"""What ``import gamfit`` loads, which names it exports, and that they are found again."""

from __future__ import annotations

import ast
import importlib
import inspect
import pickle
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pyarrow as pa

import gamfit
import gamfit._rust as _rust
from gamfit._tables import detect_table_kind

# Reading the version scans the installed distributions, and pandas alone takes 0.3 s, several
# times as long as a small fit.
PROGRAM = """
import sys
import numpy as np
before = set(sys.modules)
import gamfit
assert not {"importlib.metadata", "gamfit.topology"} & (set(sys.modules) - before)
assert gamfit.__version__ and vars(gamfit)["__version__"] == gamfit.__version__
x = np.linspace(0.0, 1.0, 200)
gamfit.fit({"x": x, "y": np.sin(6.0 * x) + 0.1 * np.cos(97.0 * x)}, "y ~ s(x)")
optional = {"matplotlib", "pandas", "polars", "pyarrow", "sklearn", "torch"}
loaded = optional & set(sys.modules)
assert not loaded, loaded
"""


def test_an_import_and_a_fit_load_only_what_they_need() -> None:
    folder = Path(gamfit.__file__).resolve().parents[1]
    command = [sys.executable, "-c", PROGRAM]
    done = subprocess.run(command, cwd=folder, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_kind_of_a_table_is_known_without_its_library() -> None:
    table = {"x": [1.0]}
    assert detect_table_kind(pd.DataFrame(table)) == "pandas"
    assert detect_table_kind(pa.table(table)) == "pyarrow"
    assert detect_table_kind(np.zeros((3, 2))) == "numpy"
    assert detect_table_kind(table) == detect_table_kind(None) == "unknown"


def test_all_public_names_are_exported() -> None:
    body = ast.parse(inspect.getsource(gamfit)).body
    # A type checker reads ``__all__`` only as a list of plain strings.
    (exported,) = (
        ast.literal_eval(node.value)
        for node in body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__"
    )
    assert exported == gamfit.__all__ == sorted(set(exported))
    submodules = {
        alias.asname or alias.name
        for node in body
        if isinstance(node, ast.ImportFrom) and node.module is None and node.level == 1
        for alias in node.names
    }
    public = {
        name
        for name, value in vars(gamfit).items()
        if not name.startswith("_") and (not isinstance(value, ModuleType) or name in submodules)
    }
    assert set(exported) == public | {"__version__"}
    assert all(hasattr(gamfit, name) for name in exported)


def test_every_class_from_rust_is_found_by_its_name() -> None:
    classes = {name: value for name, value in vars(_rust).items() if isinstance(value, type)}
    assert {"_FittedModel", "_Manifold", "_MultinomialModel"} <= set(classes)
    for name, value in classes.items():
        assert (value.__module__, value.__qualname__) == ("gamfit._rust", name)
        assert getattr(importlib.import_module(value.__module__), name) is value
        assert repr(value) == f"<class 'gamfit._rust.{name}'>"
        assert pickle.loads(pickle.dumps(value)) is value
