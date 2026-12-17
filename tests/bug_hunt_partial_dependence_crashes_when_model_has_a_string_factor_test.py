"""Bug hunt: ``Model.partial_dependence`` crashes on ANY model that contains a
string-valued categorical term -- it feeds the FFI's own encoding sentinel back
in as if it were a user-facing level.

    y ~ s(x) + factor(b)          # b in {"b0", "b1", "b2"}
    model.partial_dependence("s(x)", data)
    -> gamfit._rust.GamfitError: unseen level '\\x00b0' in categorical column 'b' at row 1

``y ~ s(x) + b`` (bare string column) fails identically. Drop the factor and the
same call succeeds, so nothing about the smooth is at fault -- the mgcv
``plot.gam()`` analogue is simply unavailable for the most ordinary GAM there is,
a smooth plus a categorical main effect.

Expected: ``partial_dependence`` returns the term's partial effect. Because the
``s(x)`` design block does not depend on ``b`` at all, the answer is pinned
exactly, independent of which level the reference template chooses:
``predicted == X[:, block] @ beta[block]`` and
``standard_error == sqrt(diag(X_block V_block X_block^T))``, both of which this
file verifies against the factor-free model to 1e-12 before applying them to the
factor model.
"""

from __future__ import annotations

import importlib
from typing import Any

pytest: Any = importlib.import_module("pytest")
np = pytest.importorskip("numpy")
pytest.importorskip("gamfit._rust")

import gamfit

_N = 400


def _data() -> dict[str, Any]:
    rng = np.random.default_rng(13)
    x = rng.uniform(0.0, 1.0, _N)
    return {
        "x": x,
        "b": np.array([f"b{i % 3}" for i in range(_N)]),
        "y": np.sin(2.0 * np.pi * x) + 0.3 * rng.standard_normal(_N),
    }


def _oracle(model: Any, grid: np.ndarray, frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """``X_t beta_t`` and ``sqrt(diag(X_t V_t X_t^T))`` for the ``s(x)`` block."""
    summary = model.summary()
    beta = np.asarray([c["estimate"] for c in summary.coefficients], dtype=float)
    cov = summary.covariance
    block = next(b for b in model.term_blocks if b.name == "s(x)")
    design = np.asarray(model.design_matrix(frame).matrix, dtype=float)
    columns = design[:, block.start : block.end]
    sub = cov[block.start : block.end, block.start : block.end]
    return columns @ beta[block.start : block.end], np.sqrt(
        np.einsum("ij,jk,ik->i", columns, sub, columns)
    )


def test_oracle_agrees_with_partial_dependence_without_a_factor() -> None:
    """Calibrates the oracle used below; must be green today."""
    data = _data()
    model = gamfit.fit({"x": data["x"], "y": data["y"]}, "y ~ s(x)", family="gaussian")

    result = model.partial_dependence("s(x)", n_points=9)
    grid = result.x
    expected_fit, expected_se = _oracle(model, grid, {"x": grid})

    np.testing.assert_allclose(result.fit, expected_fit, atol=1e-12)
    np.testing.assert_allclose(
        result.se, expected_se, atol=1e-12
    )


@pytest.mark.parametrize("formula", ["y ~ s(x) + factor(b)", "y ~ s(x) + b"])
def test_partial_dependence_with_a_string_factor(formula: str) -> None:
    data = _data()
    model = gamfit.fit(data, formula, family="gaussian")

    result = model.partial_dependence("s(x)", n_points=9)

    grid = result.x
    frame = {"x": grid, "b": np.array(["b0"] * grid.size)}
    expected_fit, expected_se = _oracle(model, grid, frame)

    np.testing.assert_allclose(
        result.fit,
        expected_fit,
        atol=1e-10,
        err_msg="partial_dependence disagrees with X_t @ beta_t for the s(x) block",
    )
    np.testing.assert_allclose(
        result.se,
        expected_se,
        atol=1e-10,
        err_msg="partial_dependence SE disagrees with sqrt(diag(X_t V_t X_t^T))",
    )
