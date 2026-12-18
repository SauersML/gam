"""Gaussian REML fits on given designs and penalties.

Arguments are arrays, or anything that :func:`numpy.asarray` reads as real numbers; one column may
be given as a vector. Formula fitting lives in :func:`gamfit.fit`.

The ``state`` of a fit differentiates it. ``state.backward(grad_<output>=..., ...)`` takes the
gradient of a scalar in any of the listed outputs and returns the gradient in the inputs, with
the smoothing parameter moving along with them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._binding import rust_module

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    from numpy.typing import ArrayLike, NDArray

__all__ = [
    "gaussian_reml_fit",
    "gaussian_reml_fit_batched",
    "gaussian_reml_fit_blocks",
    "gaussian_reml_fit_blocks_orthogonal",
    "gaussian_reml_fit_constrained",
    "gaussian_weighted_ridge",
    "gaussian_weighted_ridge_batch",
]


def gaussian_reml_fit(
    x: ArrayLike,
    y: ArrayLike,
    penalty: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    by: ArrayLike | None = None,
    by_start_col: int = 0,
) -> dict[str, Any]:
    """Fits ``y ≈ x @ coefficients`` with a smoothing parameter for ``penalty`` chosen by REML.

    The columns of ``y`` share the smoothing parameter, and each has its own variance.

    Parameters
    ----------
    x, y, penalty : arrays of shape ``(n, k)``, ``(n, p)`` and ``(k, k)``
    weights : array of length n, optional
        Prior precisions; a row of weight 0 is not observed.
    by : array of length n, optional
        Multiplies the columns of ``x`` from ``by_start_col`` on. A row where it is 0 is not
        observed.

    Returns
    -------
    dict
        ``lambda``, ``coefficients`` ``(k, p)``, ``fitted`` ``(n, p)``, ``sigma2`` ``(p,)``,
        ``reml_score`` (minimized), ``edf``, the effective degrees of freedom of one column, and
        ``state``, whose ``backward`` takes ``grad_lambda``, ``grad_coefficients``,
        ``grad_fitted``, ``grad_reml_score`` and ``grad_edf``, and returns ``grad_x``, ``grad_y``,
        ``grad_penalty``, ``grad_weights`` and, with ``by``, ``grad_by``.
    """
    return rust_module().gaussian_reml_fit(x, y, penalty, weights, by, by_start_col)


def gaussian_reml_fit_batched(
    x: ArrayLike,
    y: ArrayLike,
    row_offsets: ArrayLike,
    penalty: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    by: ArrayLike | None = None,
    by_start_col: int = 0,
) -> dict[str, Any]:
    """:func:`gaussian_reml_fit` of each segment of consecutive rows, in parallel.

    Segment ``i`` holds the rows ``row_offsets[i]:row_offsets[i + 1]``; the first offset is 0 and
    the last one ``n``. The segments share only ``penalty``.

    The outputs are those of :func:`gaussian_reml_fit` with the segments along a new first axis,
    except ``fitted``, which keeps the rows of ``y``. ``status`` says for each segment whether it
    is ``"ok"`` or ``"degenerate"``: its rows do not determine a fit. The outputs of a degenerate
    segment are NaN, and its inputs get no gradient.
    """
    return rust_module().gaussian_reml_fit_batched(
        x, y, row_offsets, penalty, weights, by, by_start_col
    )


def gaussian_reml_fit_blocks(
    designs: Sequence[ArrayLike],
    penalties: Sequence[ArrayLike],
    y: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    init_lambdas: ArrayLike | None = None,
) -> dict[str, Any]:
    """Fits a sum of blocks, each with its own penalty and smoothing parameter.

    Several columns in ``y`` share the smoothing parameters; each has its own variance.

    Parameters
    ----------
    designs, penalties : arrays of shape ``(n, k_i)`` and ``(k_i, k_i)``, one of each per block
    y : array of shape ``(n,)`` or ``(n, d)``
    weights : array of length n, optional
        Prior precisions; a row of weight 0 is not observed.
    init_lambdas : array of positive numbers, one per block, optional
        Where the search for the smoothing parameters starts.

    Returns
    -------
    dict
        ``lambdas``; ``coefficients``, ``(sum k_i, d)``, block after block; ``fitted``, ``(n, d)``;
        ``reml_score``; ``edf`` of one response, by block; and ``state``, whose ``backward`` takes
        ``grad_lambdas``, ``grad_coefficients``, ``grad_fitted``, ``grad_reml_score`` and
        ``grad_edf``, and returns ``grad_designs``, ``grad_penalties``, ``grad_y`` and
        ``grad_weights``.
    """
    return rust_module().gaussian_reml_fit_blocks(designs, penalties, y, weights, init_lambdas)


def gaussian_reml_fit_blocks_orthogonal(
    designs: Sequence[ArrayLike],
    penalties: Sequence[ArrayLike],
    y: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    init_lambdas: ArrayLike | None = None,
) -> dict[str, Any]:
    """:func:`gaussian_reml_fit_blocks` for blocks that are orthogonal under ``weights``.

    It solves each block on its own, so it is much faster with many blocks, and it takes several
    columns in ``y``, which share the smoothing parameters. ``coefficients`` has one array per
    block, and there is no ``state``.
    """
    return rust_module().gaussian_reml_fit_blocks_orthogonal(
        designs, penalties, y, weights, init_lambdas
    )


def gaussian_reml_fit_constrained(
    x: ArrayLike,
    y: ArrayLike,
    penalty: ArrayLike,
    a_inequality: ArrayLike,
    b_inequality: ArrayLike,
    *,
    weights: ArrayLike | None = None,
) -> dict[str, Any]:
    """:func:`gaussian_reml_fit` of one response with inequality constraints.

    The coefficients satisfy ``a_inequality @ coefficients >= b_inequality``.
    ``active_indices`` lists the constraints that hold with equality. The gradient keeps them, and
    there is none in the constraints themselves; ``sigma2`` is not returned.
    """
    return rust_module().gaussian_reml_fit_constrained(
        x, y, penalty, a_inequality, b_inequality, weights
    )


def gaussian_weighted_ridge(
    x: ArrayLike, y: ArrayLike, penalty: ArrayLike, weights: ArrayLike, *, ridge_lambda: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The coefficients and fitted values of ``y ≈ x @ coefficients`` at a given ``ridge_lambda``.

    The coefficients minimize the squared residuals, weighted by ``weights``, plus
    ``ridge_lambda * coefficients.T @ penalty @ coefficients``.
    """
    return rust_module().gaussian_weighted_ridge(x, y, penalty, weights, ridge_lambda)


def gaussian_weighted_ridge_batch(
    x: ArrayLike,
    y: ArrayLike,
    penalty: ArrayLike,
    weights: ArrayLike,
    *,
    ridge_lambda: float,
    row_counts: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """:func:`gaussian_weighted_ridge` of every problem along the first axis of ``x`` and ``y``.

    ``weights`` has shape ``(problems, rows)``. Problem ``i`` reads its first ``row_counts[i]``
    rows, by default all of them.
    """
    return rust_module().gaussian_weighted_ridge_batch(
        x, y, penalty, weights, ridge_lambda, row_counts
    )
