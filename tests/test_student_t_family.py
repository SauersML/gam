"""A Student-t fit reports the scale and the degrees of freedom that it estimated."""

import numpy as np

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
