"""A Student-t fit reports the scale and the degrees of freedom that it estimated."""

import numpy as np
import pytest

import gamfit


def test_the_scale_and_the_degrees_of_freedom_are_reported():
    rng = np.random.default_rng(303)
    x = rng.uniform(0, 1, 300)
    y = np.sin(4 * np.pi * x) + rng.normal(0, 0.3, 300)
    y[::20] += 5 * rng.standard_t(1.5, 15)
    data = {"x": x, "y": y}
    model = gamfit.fit(data, "y ~ s(x)", family="student-t")
    for model in (model, gamfit.loads(model.dumps())):
        # The scale of most rows, 0.3, and not that of the outliers.
        assert 0.1 < model.student_t_sigma < 0.6
        assert 1 < model.student_t_nu < 30
    model = gamfit.fit(data, "y ~ s(x)")
    assert model.student_t_sigma is None
    assert model.student_t_nu is None


@pytest.mark.parametrize("seed", range(1, 7))
def test_a_small_sample_with_outliers_has_p_values(seed):
    """A row far from the curve has a negative curvature, and with a few of them the smooth had no p-value (#4667)."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 1, 32))
    data = {"x": x, "y": 0.3 * np.sin(2 * np.pi * x) + 0.3 * rng.standard_t(2.0, 32)}
    model = gamfit.fit(data, "y ~ s(x, k=20, knot_placement=uniform, double_penalty=false)", family="student-t")
    (term,) = model.summary().smooth_terms
    assert "p_value_unavailable" not in term
    assert 0 < term["p_value"] < 1
    (loaded,) = gamfit.loads(model.dumps()).summary().smooth_terms
    assert loaded["p_value"] == pytest.approx(term["p_value"], rel=1e-6)
