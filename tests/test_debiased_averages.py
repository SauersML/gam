"""The averages of ``Model.debiased_functional`` and their options. The numbers are checked in
``tests/inference/misc/debiased_functional.rs``.
"""

import numpy as np
import pytest

import gamfit
from gamfit.errors import GamfitError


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
