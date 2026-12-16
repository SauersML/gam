"""Low-level Gaussian REML solves on given designs.

Each ``fit`` has a backward pass that maps gradients of its outputs to its inputs.
Formula fitting lives in :func:`gamfit.fit`.
"""

from __future__ import annotations

from typing import Any

from ._api import (
    _numeric_matrix,
    _numeric_vector,
    gaussian_reml_fit,
    gaussian_reml_fit_backward,
    gaussian_reml_fit_batched,
    gaussian_reml_fit_batched_backward,
    gaussian_reml_fit_blocks_backward,
    gaussian_reml_fit_blocks_forward,
    gaussian_reml_fit_with_constraints_backward,
    gaussian_reml_fit_with_constraints_forward,
    gaussian_weighted_ridge,
    gaussian_weighted_ridge_batch,
)
from ._binding import rust_module

__all__ = [
    "gaussian_reml_fit",
    "gaussian_reml_fit_backward",
    "gaussian_reml_fit_batched",
    "gaussian_reml_fit_batched_backward",
    "gaussian_reml_fit_blocks_backward",
    "gaussian_reml_fit_blocks_forward",
    "gaussian_reml_fit_with_constraints_backward",
    "gaussian_reml_fit_with_constraints_forward",
    "gaussian_reml_optimize_latent",
    "gaussian_weighted_ridge",
    "gaussian_weighted_ridge_batch",
]


def gaussian_reml_optimize_latent(
    y: Any,
    centers: Any,
    *,
    t: Any | None = None,
    m: int = 2,
    manifold: str = "euclidean",
    weights: Any | None = None,
    init_lambda: float | None = None,
    aux_u: Any | None = None,
    aux_family: str = "ridge",
    aux_strength: float | None = None,
    dim_selection_log_precision: Any | None = None,
    max_iter: int = 200,
    grad_tol: float = 1.0e-8,
    stationarity_reference: float | None = None,
) -> dict[str, Any]:
    """Fits ``y ≈ f(t)`` where the coordinates ``t`` of the rows are estimated too.

    ``f`` is a :class:`gamfit.smooth.Duchon` smooth of order ``m`` on ``centers``, ``(K, d)``. A
    trust region moves ``t`` down the REML score of the fit, with the smoothing parameter and the
    coefficients at their optimum for every ``t``. The score has many local minima, and ``t`` is
    found only up to a smooth reparametrization of ``f``.

    Parameters
    ----------
    y : array of shape ``(n, p)``
    t : array of shape ``(n, d)``, optional
        Where the solve starts. By default it starts from Laplacian eigenmaps of ``y``, which
        order the rows along a curve or surface; a ``"sphere"`` has no such start.
    manifold : ``"euclidean"``, ``"circle"``, ``"torus"`` or ``"sphere"``
        A torus has one angle per coordinate, a circle is a torus with one; the points of a
        sphere are unit vectors.
    init_lambda : float, optional
        Where the search for the smoothing parameter starts.
    aux_u, aux_family, aux_strength : optional
        Pull ``t`` towards its regression on the covariates ``aux_u``, ``(n, q)``, by a Gaussian
        prior with precision ``aux_strength``, by default the one that REML selects.
    dim_selection_log_precision : array of length d, optional
        The log precision of a zero-mean Gaussian prior on each coordinate.
    grad_tol : positive float
        How far the norm of the gradient in ``t`` must fall, relative to its value at the start or
        to 1 where that is larger.
    stationarity_reference : float, optional
        The gradient norm that ``grad_tol`` is relative to, for a solve that goes on from another.

    Returns
    -------
    dict
        The keys of :func:`gaussian_reml_fit`; ``t``, ``(n, d)``; ``aux_strength`` with ``aux_u``;
        and ``grad_t_norm``, ``grad_t_norm_init`` and ``grad_t_norm_scaled``, the test that
        ``grad_tol`` applies to.

    Raises
    ------
    gamfit.errors.RemlConvergenceError
        If ``max_iter`` iterations do not reach ``grad_tol``. The error has the three gradient
        norms, the ``reml_score`` and the last coordinates ``checkpoint_t``. To go on, pass
        ``checkpoint_t`` as ``t`` and ``grad_t_norm_init`` as ``stationarity_reference``.
    """
    return dict(
        rust_module().gaussian_reml_optimize_latent(
            _numeric_matrix(y, "y"),
            _numeric_matrix(centers, "centers"),
            t=None if t is None else _numeric_matrix(t, "t"),
            m=m,
            manifold=manifold,
            weights=None if weights is None else _numeric_vector(weights, "weights"),
            init_lambda=init_lambda,
            aux_u=None if aux_u is None else _numeric_matrix(aux_u, "aux_u"),
            aux_family=aux_family,
            aux_strength=aux_strength,
            dim_selection_log_precision=None
            if dim_selection_log_precision is None
            else _numeric_vector(dim_selection_log_precision, "dim_selection_log_precision"),
            max_iter=max_iter,
            grad_tol=grad_tol,
            stationarity_reference=stationarity_reference,
        )
    )
