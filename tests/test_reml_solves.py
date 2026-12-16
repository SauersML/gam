"""``gamfit.reml``: Gaussian REML fits on given designs, their inputs and their gradients."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import gamfit
from gamfit import reml

ROWS = 48


def _design(phase: float = 0.0) -> Any:
    t = np.arange(ROWS) / ROWS
    columns = [np.ones(ROWS), t - 0.5, np.sin(4.0 * t + phase), np.cos(9.0 * t + 0.3 + phase)]
    return np.stack(columns, axis=1)


def _response(columns: int = 1) -> Any:
    t = np.arange(ROWS)[:, None] / ROWS
    phase = np.arange(columns)[None, :]
    noise = np.random.default_rng(4).standard_normal((ROWS, columns))
    return 0.3 + t + np.cos(3.0 * t + phase) + 0.1 * noise


#: The constant column is not penalized.
PENALTY = np.array(
    [[0.0, 0.0, 0.0, 0.0], [0.0, 0.6, 0.1, 0.0], [0.0, 0.1, 1.4, -0.2], [0.0, 0.0, -0.2, 2.5]]
)
WEIGHTS = 1.0 + 0.3 * np.sin(np.arange(ROWS))
GATE = np.where(np.arange(ROWS) % 7 == 3, 0.0, 0.8 + 0.4 * np.cos(0.5 * np.arange(ROWS)))
ONE = {"x": _design(), "y": _response(2), "penalty": PENALTY, "weights": WEIGHTS}
#: What the first design cannot express.
FAST = np.sin(np.outer(np.arange(ROWS) / ROWS, [14.0, 19.0, 25.0]))
BLOCKS = {
    "designs": [_design(), FAST],
    "penalties": [PENALTY, np.diag([0.5, 1.0, 2.0])],
    "y": _response() + FAST @ [[0.4], [-0.3], [0.2]],
    "weights": WEIGHTS,
}
OUTPUTS = ("lambda", "coefficients", "fitted", "reml_score", "edf")
#: Those of one segment.
SEGMENT = ("lambda", "coefficients", "sigma2", "reml_score", "edf")


def _gated(x: Any, y: Any, penalty: Any, weights: Any, by: Any) -> Any:
    return reml.gaussian_reml_fit(x, y, penalty, weights=weights, by=by, by_start_col=2)


def _batched(x: Any, y: Any, penalty: Any, weights: Any, by: Any) -> Any:
    offsets = [0, 20, 20, ROWS]
    return reml.gaussian_reml_fit_batched(
        x, y, offsets, penalty, weights=weights, by=by, by_start_col=1
    )


def _constrained(bound: float) -> Callable[..., Any]:
    """The second coefficient is at least ``bound``."""
    row = [[0.0, 1.0, 0.0, 0.0]]
    return lambda x, y, penalty, weights: reml.gaussian_reml_fit_constrained(
        x, y, penalty, row, [bound], weights=weights
    )


@pytest.mark.parametrize(
    ("fit", "inputs", "outputs"),
    [
        pytest.param(reml.gaussian_reml_fit, ONE, OUTPUTS, id="one"),
        pytest.param(_gated, ONE | {"by": GATE}, OUTPUTS, id="gated"),
        pytest.param(_batched, ONE | {"by": GATE}, OUTPUTS, id="batched"),
        pytest.param(_constrained(3.0), ONE | {"y": _response()}, OUTPUTS, id="active"),
        pytest.param(_constrained(-50.0), ONE | {"y": _response()}, OUTPUTS, id="inactive"),
        pytest.param(
            reml.gaussian_reml_fit_blocks, BLOCKS, ("lambdas", *OUTPUTS[1:]), id="blocks"
        ),
    ],
)
def test_a_state_differentiates_every_output_by_every_input(
    fit: Callable[..., Any], inputs: dict[str, Any], outputs: tuple[str, ...]
) -> None:
    rng = np.random.default_rng(11)
    base = fit(**inputs)
    # A segment without rows has no fit, and nothing to differentiate.
    seeds = {
        name: np.where(np.isnan(base[name]), 0.0, rng.standard_normal(np.shape(base[name])))
        for name in outputs
    }
    gradients = {
        name: base["state"].backward(**{f"grad_{name}": seed if seed.ndim else float(seed)})
        for name, seed in seeds.items()
    }
    step = 1e-4
    for name, value in inputs.items():
        blocks = value if isinstance(value, list) else [value]
        for index, block in enumerate(blocks):
            direction = rng.standard_normal(block.shape)
            if name in ("penalty", "penalties"):
                # A penalty stays symmetric and keeps its null space.
                direction = block @ (direction + direction.T) @ block
            elif name == "by":
                # A row of gate zero is not there; any other gate would bring it in.
                direction *= block != 0.0
            shifted = []
            for sign in (1.0, -1.0):
                moved = list(blocks)
                moved[index] = block + sign * step * direction
                shifted.append(fit(**inputs | {name: moved if len(moved) > 1 else moved[0]}))
            for output, seed in seeds.items():
                numeric = np.nansum(seed * (shifted[0][output] - shifted[1][output])) / (2.0 * step)
                gradient = gradients[output][f"grad_{name}"]
                gradient = gradient[index] if isinstance(gradient, list) else gradient
                scale = np.linalg.norm(gradient) * np.linalg.norm(direction)
                assert np.sum(gradient * direction) == pytest.approx(
                    numeric, abs=1e-5 * (1.0 + scale)
                ), (output, name, index)


def _same(left: Any, right: Any, tolerance: float = 1e-9) -> None:
    for name in SEGMENT:
        np.testing.assert_allclose(left[name], right[name], rtol=tolerance, err_msg=name)


@pytest.mark.parametrize("first_gated", [0, 2])
@pytest.mark.parametrize("zero", ["weights", "by"])
def test_a_row_of_weight_or_gate_zero_is_not_there(zero: str, first_gated: int) -> None:
    """Its response moves neither the dispersion nor the smoothing parameter (#2031, #2032)."""
    rng = np.random.default_rng(7)
    observed = rng.permutation(np.repeat([True, False], [ROWS, 60]))
    rows: dict[str, Any] = {
        "x": rng.normal(0.0, 5.0, (observed.size, 4)),
        "y": rng.normal(0.0, 1e3, (observed.size, 2)),
        "weights": np.full(observed.size, 9.0),
        "by": np.full(observed.size, 0.7),
    }
    kept = {"x": _design(), "y": _response(2), "weights": WEIGHTS, "by": 1.0 + 0.2 * WEIGHTS}
    for name, value in kept.items():
        rows[name][observed] = value
    rows[zero][~observed] = 0.0
    padded = reml.gaussian_reml_fit(**rows, penalty=PENALTY, by_start_col=first_gated)
    _same(padded, reml.gaussian_reml_fit(**kept, penalty=PENALTY, by_start_col=first_gated))


def test_a_gate_multiplies_the_columns() -> None:
    gate = 1.0 + 0.2 * WEIGHTS
    gated = _design()
    gated[:, 2:] *= gate[:, None]
    fit = reml.gaussian_reml_fit(gated, _response(), PENALTY)
    _same(
        reml.gaussian_reml_fit(_design(), _response(), PENALTY, by=gate, by_start_col=2), fit, 0.0
    )


def test_each_segment_is_the_fit_of_its_rows_and_an_undetermined_one_is_degenerate() -> None:
    offsets = [0, 20, 20, ROWS]
    batch = reml.gaussian_reml_fit_batched(**ONE, row_offsets=offsets)
    assert batch["status"] == ["ok", "degenerate", "ok"]
    for segment in (0, 2):
        rows = slice(offsets[segment], offsets[segment + 1])
        one = reml.gaussian_reml_fit(
            _design()[rows], _response(2)[rows], PENALTY, weights=WEIGHTS[rows]
        )
        _same({name: batch[name][segment] for name in SEGMENT}, one, 1e-12)
        np.testing.assert_allclose(batch["fitted"][rows], one["fitted"], rtol=1e-12)
    for name in SEGMENT:
        assert np.isnan(batch[name][1]).all(), name


def test_a_constraint_that_does_not_bind_changes_nothing() -> None:
    x, y = _design(), _response()
    free = reml.gaussian_reml_fit(x, y, PENALTY)
    fit = reml.gaussian_reml_fit_constrained(x, y, PENALTY, np.eye(4), np.full(4, -50.0))
    assert fit["active_indices"].size == 0
    for name in OUTPUTS:
        np.testing.assert_allclose(fit[name], free[name], rtol=1e-6, err_msg=name)


def test_a_constraint_that_binds_holds_with_equality() -> None:
    fit = _constrained(3.0)(_design(), _response(), PENALTY, None)
    np.testing.assert_array_equal(fit["active_indices"], [0])
    np.testing.assert_allclose(fit["coefficients"][1], 3.0, atol=1e-8)


def test_orthogonal_blocks_have_the_fit_of_any_blocks() -> None:
    basis = np.linalg.qr(np.random.default_rng(2).standard_normal((ROWS, 7)))[0]
    designs, penalties = [basis[:, :4], basis[:, 4:]], [np.diag([1.0, 2.0, 3.0, 4.0]), np.eye(3)]
    y = basis @ np.array([2.0, -1.0, 0.5, 0.3, 1.0, -2.0, 0.8]) + 0.05 * _response()[:, 0]
    joint = reml.gaussian_reml_fit_blocks(designs, penalties, y)
    apart = reml.gaussian_reml_fit_blocks_orthogonal(designs, penalties, y)
    np.testing.assert_allclose(
        np.concatenate(apart["coefficients"]), joint["coefficients"], rtol=1e-5
    )
    for name in ("lambdas", "fitted", "reml_score", "edf"):
        np.testing.assert_allclose(apart[name], joint[name], rtol=1e-5, err_msg=name)


def test_a_ridge_fit_solves_its_normal_equations() -> None:
    x, y = np.stack([_design(), _design(0.4)]), np.stack([_response(2)] * 2)
    weights, counts = np.stack([WEIGHTS, WEIGHTS[::-1]]), [ROWS, 30]
    coefficients, fitted = reml.gaussian_weighted_ridge_batch(
        x, y, PENALTY, weights, ridge_lambda=0.7, row_counts=counts
    )
    for problem, count in enumerate(counts):
        design, w = x[problem, :count], weights[problem, :count]
        expected = np.linalg.solve(
            design.T @ (w[:, None] * design) + 0.7 * PENALTY,
            design.T @ (w[:, None] * y[problem, :count]),
        )
        one = reml.gaussian_weighted_ridge(design, y[problem, :count], PENALTY, w, ridge_lambda=0.7)
        np.testing.assert_allclose(one[0], expected, rtol=1e-9)
        np.testing.assert_allclose(one[1], design @ expected, rtol=1e-9)
        np.testing.assert_allclose(coefficients[problem], one[0], rtol=1e-12)
        np.testing.assert_allclose(fitted[problem, :count], one[1], rtol=1e-12)


def test_the_inputs_are_whatever_numpy_reads_as_numbers() -> None:
    x = np.rint(8.0 * _design())
    y, weights = np.rint(8.0 * _response()[:, 0]), np.arange(ROWS) % 3
    expected = reml.gaussian_reml_fit(x, y, PENALTY, weights=weights.astype(float))
    changes: list[Callable[[Any], Any]] = [
        np.ndarray.tolist,
        pd.DataFrame,
        np.asfortranarray,
        lambda values: values.astype(np.int64),
        lambda values: values.astype(np.float32),
    ]
    for change in changes:
        fit = reml.gaussian_reml_fit(change(x), change(y), PENALTY.tolist(), weights=weights)
        _same(fit, expected, 0.0)


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ({"x": np.array([["a"]])}, TypeError, "expected real numbers, got an array of dtype <U1"),
        ({"x": _design() * 1j}, TypeError, "expected real numbers, got an array of dtype complex"),
        ({"x": np.ones((2, 2, 2))}, ValueError, "x must be a matrix or a vector"),
        ({"x": np.ones((0, 4))}, ValueError, "x cannot be empty"),
        ({"y": np.where(np.arange(ROWS) == 5, np.nan, 1.0)}, ValueError, r"y\[5, 0\] must be fin"),
        ({"y": np.ones(3)}, ValueError, "y has shape"),
        ({"penalty": np.eye(3)}, ValueError, "penalty has shape"),
        ({"weights": np.ones((ROWS, 2))}, ValueError, "weights must be a vector"),
        ({"weights": np.ones(3)}, ValueError, "weights has shape"),
        ({"by": np.ones(3)}, ValueError, "by has shape"),
        ({"by": np.ones(ROWS), "by_start_col": 5}, ValueError, "by_start_col must be at most"),
    ],
)
def test_a_wrong_input_is_named(change: dict[str, Any], error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        reml.gaussian_reml_fit(**ONE | change)


def test_a_wrong_input_of_the_other_fits_is_named() -> None:
    with pytest.raises(ValueError, match=r"row_offsets\[1\] must be a whole number"):
        reml.gaussian_reml_fit_batched(_design(), _response(), [0, 20.5, ROWS], PENALTY)
    with pytest.raises(ValueError, match="y must have one column"):
        reml.gaussian_reml_fit_blocks(**BLOCKS | {"y": _response(2)})
    with pytest.raises(ValueError, match=r"designs\[1\]\[0, 0\] must be finite; got inf"):
        designs = [_design(), np.full((ROWS, 3), np.inf)]
        reml.gaussian_reml_fit_blocks(**BLOCKS | {"designs": designs})
    with pytest.raises(ValueError, match="init_lambdas must be positive"):
        reml.gaussian_reml_fit_blocks(**BLOCKS, init_lambdas=[1.0, 0.0])
    with pytest.raises(ValueError, match="grad_fitted has shape"):
        reml.gaussian_reml_fit(**ONE)["state"].backward(grad_fitted=np.ones((3, 2)))


def test_a_design_that_nothing_determines_is_refused() -> None:
    x = np.concatenate([_design(), np.zeros((ROWS, 1))], axis=1)
    with pytest.raises(gamfit.errors.DataError) as refused:
        reml.gaussian_reml_fit(x, _response(), np.pad(PENALTY, (0, 1)))
    assert refused.value.variant == "EstimationError::ModelIsUnidentified"
