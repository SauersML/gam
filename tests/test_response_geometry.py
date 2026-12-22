from __future__ import annotations

import numpy as np
import pytest

import gamfit
from gamfit.response_geometry import clr, simplex_frechet_mean, sphere_frechet_mean

PARTS = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [3.0, 1.0, 2.0]])


def test_clr_is_the_log_of_each_part_minus_their_mean() -> None:
    logs = np.log(PARTS)
    expected = logs - logs.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(clr(PARTS), expected, atol=1e-14)
    # One composition gives one vector.
    np.testing.assert_allclose(clr(PARTS[0]), expected[0], atol=1e-14)


@pytest.mark.parametrize("part", [-0.1, 0.0, np.nan])
def test_a_part_without_a_logarithm_is_refused(part: float) -> None:
    for function in (clr, simplex_frechet_mean):
        with pytest.raises(ValueError):
            function([[0.5, 0.5, part]])


def test_the_mean_composition_is_the_closed_geometric_mean() -> None:
    weights = np.array([1.0, 2.0, 0.5])
    geometric = np.exp(weights @ np.log(PARTS) / weights.sum())
    np.testing.assert_allclose(
        simplex_frechet_mean(PARTS, weights), geometric / geometric.sum(), rtol=1e-12
    )


def test_the_mean_direction_minimizes_the_squared_angles() -> None:
    # On a circle that is the mean angle, which the scaled arithmetic mean is not.
    angles = np.array([-0.4, 0.1, 0.7])
    weights = np.array([1.0, 1.0, 4.0])
    mean = sphere_frechet_mean(np.column_stack([np.cos(angles), np.sin(angles)]), weights)
    angle = weights @ angles / weights.sum()
    np.testing.assert_allclose(mean, [np.cos(angle), np.sin(angle)], atol=1e-10)

    # Any point halfway is a mean of two opposite ones.
    mean = sphere_frechet_mean([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    assert np.isclose(np.linalg.norm(mean), 1.0)
    assert abs(mean[0]) < 1e-8


@pytest.mark.parametrize(
    ("geometry", "message"),
    [
        ("alr", "expected 'sphere', 'simplex'"),
        ("sphere(k=1)", "sphere takes no parameter"),
        ("stiefel", "k is the number of columns"),
        ("spd", "3 response columns are not the entries of a square matrix"),
        ("poincare(curvature=1)", "negative"),
    ],
)
def test_a_geometry_that_the_columns_cannot_have_is_refused(geometry: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        gamfit.fit(
            _simplex_frame(8),
            "y0 ~ s(x)",
            response_geometry=geometry,
            response_columns=["y0", "y1", "y2"],
        )


def test_a_precision_of_the_residuals_is_a_matrix() -> None:
    def fit(precision: np.ndarray) -> gamfit.ResponseGeometryModel:
        return gamfit.fit(
            _simplex_frame(20, noise=0.05),
            "y0 ~ s(x)",
            response_geometry="simplex",
            response_columns=["y0", "y1", "y2"],
            fisher_rao_w=precision,
        )

    with pytest.raises(ValueError, match="a number per row is what weights are"):
        fit(np.ones(20))
    plain, scaled = fit(np.eye(3)), fit(np.broadcast_to(4.0 * np.eye(3), (20, 3, 3)))
    np.testing.assert_allclose(scaled.summary()["sigma2"], 4.0 * plain.summary()["sigma2"], rtol=1e-6)
    query = {"x": [0.2, 0.8]}
    np.testing.assert_allclose(
        scaled.predict(query, return_type="dict")["y0"],
        plain.predict(query, return_type="dict")["y0"],
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    ("formula", "fitted"),
    [
        ("soil ~ .", "soil ~ s(x) + factor(g)"),
        ("~ .", "y0 ~ s(x) + factor(g)"),
    ],
)
def test_a_dot_takes_every_column_but_the_response(formula: str, fitted: str) -> None:
    frame = _simplex_frame(20, noise=0.05) | {"batch": [1.0] * 20}
    with pytest.warns(gamfit.errors.GamInferenceWarning) as caught:
        model = gamfit.fit(
            frame,
            formula,
            response_geometry="simplex",
            response_columns=["y0", "y1", "y2"],
        )
    assert model.summary()["formula"] == fitted
    assert any("dropped column 'batch'" in str(warning.message) for warning in caught)
    assert any("dropped column 'batch'" in note for note in model.summary()["notes"])


def test_the_summary_names_the_knots_of_a_smooth_4666() -> None:
    model = gamfit.fit(
        _simplex_frame(80, noise=0.05),
        "y0 ~ s(x, k=12, knot_placement=quantile)",
        response_geometry="simplex",
        response_columns=["y0", "y1", "y2"],
    )
    for fitted in (model, gamfit.loads(model.dumps())):
        note = "s(x, k=12, knot_placement=quantile): knot_placement=quantile"
        assert note in fitted.summary()["notes"]


def _simplex_frame(n: int, noise: float = 0.0) -> dict[str, list[float]]:
    x = np.linspace(0.0, 1.0, n)
    y = np.column_stack([0.3 + 0.2 * x, np.full(n, 0.3), 0.4 - 0.2 * x])
    y *= np.exp(noise * np.random.default_rng(0).standard_normal(y.shape))
    y /= y.sum(axis=1, keepdims=True)
    return {
        "x": x.tolist(),
        "g": ["a", "b"] * (n // 2),
        "y0": y[:, 0].tolist(),
        "y1": y[:, 1].tolist(),
        "y2": y[:, 2].tolist(),
    }


_DROPPED_BY_THE_JOINT_TANGENT_FIT = {
    "smooths": lambda n: {"x": gamfit.smooth.BSpline()},
    "precision_hyperpriors": lambda n: {"g": (3.0, 0.5)},
    "negative_binomial_theta": lambda n: 2.0,
}


@pytest.mark.parametrize("argument", sorted(_DROPPED_BY_THE_JOINT_TANGENT_FIT))
def test_response_geometry_refuses_an_argument_its_joint_tangent_fit_would_drop(
    argument: str,
) -> None:
    """The joint tangent REML materializes only the formula and the weights.

    An argument it cannot see would shape the template model the predictions use
    but not the fit the coefficients come from, so `fit` must refuse it by name
    rather than return a model of something the user did not ask for.
    """
    n = 8
    with pytest.raises(ValueError, match=f"^{argument} is not supported with response_geometry$"):
        gamfit.fit(
            _simplex_frame(n),
            "y0 ~ s(x)",
            response_geometry="simplex",
            response_columns=["y0", "y1", "y2"],
            **{argument: _DROPPED_BY_THE_JOINT_TANGENT_FIT[argument](n)},
        )
