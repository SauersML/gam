"""``Model.debiased_functional``: its value at a point, its averages and their options. The numbers
of the averages are checked in ``tests/inference/misc/debiased_functional.rs``.
"""

import numpy as np
import pandas as pd
import pytest

import gamfit
from gamfit.errors import GamfitError, SchemaMismatchError


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    rng = np.random.default_rng(1621)
    # The covariate is far from the 0 that once stood in for a column nobody named.
    x, z = 5.0 + rng.uniform(0.0, 1.0, 700), rng.uniform(0.0, 1.0, 700)
    group = rng.choice(["a", "b"], 700)
    mean = np.sin(2.0 * np.pi * x) + 0.8 * np.cos(np.pi * z) + 0.7 * (group == "b")
    y = mean + rng.normal(0.0, 0.1, 700)
    return pd.DataFrame({"y": y, "x": x, "z": z, "group": group, "note": 100.0 * z})


# The place of a column in the table was once taken for its place in the model, so a response in
# front of the covariates or a column of labels that no term names ended in an error (#1621).
@pytest.mark.parametrize("order", ["y x z group note", "group note y z x"])
@pytest.mark.parametrize("terms", ["s(x)", "s(x) + s(z)", "s(x) + z + group"])
def test_at_a_point_it_is_the_prediction(table: pd.DataFrame, terms: str, order: str) -> None:
    rows = table[order.split()]
    model = gamfit.fit(rows, f"y ~ {terms}")
    named = [name for name in ("x", "z", "group") if name in terms]
    high, low = (
        {name: point[name] for name in named}
        for point in ({"x": 5.2, "z": 0.1, "group": "b"}, {"x": 5.8, "z": 0.6, "group": "a"})
    )
    at_high, at_low = np.asarray(model.predict(pd.DataFrame([high, low])), dtype=float).ravel()
    assert at_high - at_low > 0.5

    point = model.debiased_functional(rows, target="point", x0=high)
    assert point["theta_plugin"] == pytest.approx(at_high, abs=1e-5)
    assert np.isfinite(point["theta_debiased"])
    contrast = model.debiased_functional(rows, target="contrast", x0=high, x1=low)
    assert contrast["theta_plugin"] == pytest.approx(at_high - at_low, abs=1e-5)

    if "z" in named:
        del high["z"]
        with pytest.raises(SchemaMismatchError, match="'z'"):
            model.debiased_functional(rows, target="point", x0=high)


def test_the_averages_take_weights_and_the_name_of_a_covariate() -> None:
    rng = np.random.default_rng(3)
    x, z = rng.uniform(0.0, 2.0, (2, 400))
    data = {"y": x**2 - np.sin(3.0 * z) + rng.normal(0.0, 0.1, 400), "x": x, "z": z}
    model = gamfit.fit(data, "y ~ s(x) + s(z)")
    weights = (x > 1.0).astype(float).tolist()

    def average(target: str, truth: np.ndarray, **options: object) -> None:
        found = model.debiased_functional(data, target=target, weights=weights, **options)
        assert found["se"] > 0.0
        assert found["theta_debiased"] == pytest.approx(truth[x > 1.0].mean(), abs=0.1)

    average("average_value", x**2 - np.sin(3.0 * z))
    average("average_derivative", 2.0 * x, deriv_var="x")
    average("average_derivative", -3.0 * np.cos(3.0 * z), deriv_var="z")
    with pytest.raises(GamfitError, match="more than one"):
        model.debiased_functional(data, target="average_derivative")
    with pytest.raises(GamfitError, match="weights"):
        model.debiased_functional(data, target="average_value", weights=[None, *weights[1:]])
