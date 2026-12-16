"""A model file is written whole, and a model that is read back predicts like the first."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import gamfit


@pytest.fixture(scope="module")
def model() -> gamfit.Model:
    rng = np.random.default_rng(3054)
    x = rng.uniform(size=200)
    y = np.sin(2.0 * np.pi * x) + 0.1 * rng.standard_normal(200)
    return gamfit.fit(pd.DataFrame({"x": x, "y": y}), "y ~ s(x)")


def test_a_save_that_fails_leaves_everything_as_it_was(
    model: gamfit.Model, tmp_path: Path
) -> None:
    """The old file was once emptied before the new one was written (#3054)."""
    path = tmp_path / "model.gam"
    path.write_bytes(b"previous")
    model.save(path)
    assert path.read_bytes() == model.dumps()
    assert [p.name for p in tmp_path.iterdir()] == ["model.gam"]

    # The new file is written beside this folder and cannot take its place.
    occupied = tmp_path / "occupied.gam"
    occupied.mkdir()
    (occupied / "kept").write_bytes(b"kept")
    with pytest.raises(OSError, match="occupied.gam"):
        model.save(occupied)
    assert (occupied / "kept").read_bytes() == b"kept"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.gam", "occupied.gam"]
    with pytest.raises(FileNotFoundError, match="missing"):
        model.save(str(tmp_path / "missing" / "model.gam"))


@pytest.mark.parametrize("rows", [{"x": [0.1, 0.5]}, [{"x": 0.1}, {"x": 0.5}]])
def test_a_loaded_model_answers_with_the_same_table(
    model: gamfit.Model, tmp_path: Path, rows: object
) -> None:
    """These rows are no table of a known kind, so the answer has the kind of the training
    table, which a file once did not hold (#394)."""
    path = tmp_path / "model.gam"
    model.save(path)
    expected = model.predict(rows, interval=0.95)
    for again in (gamfit.load(path), gamfit.loads(model.dumps())):
        assert again.training_table_kind == "pandas"
        pd.testing.assert_frame_equal(again.predict(rows, interval=0.95), expected)
