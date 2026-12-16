"""Smooth terms: what kind of smooth to fit, and its settings.

A smooth goes into a fit, ``gamfit.fit(data, "y ~ s(x)", smooths={"x": BSpline(knots=10)})``. It
sets the options of the formula's terms over those columns; a setting left at ``None`` keeps the
default of the term. Options that all terms share, such as ``by=`` and ``shape=``, stay in the
formula.

By itself, a smooth is a basis. ``evaluate(*coordinates)`` is its design matrix, and ``jacobian``
and ``hessian`` are the exact derivatives with respect to the coordinates. The coordinates are one
array each, in NumPy, torch or JAX; the results are of the same kind, and torch and JAX can
differentiate them. There are no data to place knots or centers on, so the smooth must hold them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from functools import lru_cache
from typing import Any

import numpy as np

from ._binding import rust_module
from ._fit_request import jsonable
from ._frame import call, columns


@lru_cache(maxsize=32)
def _fixed_basis(smooth: str) -> Any:
    return rust_module()._FixedBasis(smooth)


def _partials(basis: Any, points: Any, order: int) -> Any:
    """The design at the rows of ``points``, or its derivative with one axis per ``order``."""
    rows, d = points.shape
    shape = (rows, basis.columns) + (d,) * order

    def vjp(cotangent: Any, points: Any) -> Any:
        slope = cotangent[..., None] * _partials(basis, points, order + 1)
        return slope.reshape(rows, math.prod(shape[1:]), d).sum(1)

    return call(
        lambda points: basis.partials(points, order).reshape(shape),
        points,
        shape=shape,
        vjp=vjp if order < 2 else None,
    )


@dataclass(slots=True)
class Smooth:
    """What the smooths of this module have in common; use one of those."""

    @property
    def basis_size(self) -> int:
        """How many columns the design matrix has."""
        size: int = self._basis().columns
        return size

    def evaluate(self, *coords: Any) -> Any:
        """The design matrix, ``(n, basis_size)``."""
        return _partials(self._basis(), columns(coords), 0)

    def jacobian(self, *coords: Any) -> Any:
        """The derivative of the design, ``(n, basis_size, d)``."""
        return _partials(self._basis(), columns(coords), 1)

    def hessian(self, *coords: Any) -> Any:
        """The second derivative of the design, ``(n, basis_size, d, d)``."""
        return _partials(self._basis(), columns(coords), 2)

    def penalty(self) -> np.ndarray:
        """``S``, with ``β' S β`` the roughness of the function whose coefficients are ``β``."""
        penalty: np.ndarray = self._basis().penalty()
        return penalty

    def _basis(self) -> Any:
        return _fixed_basis(json.dumps(jsonable(self)))

    def to_rust_descriptor(self) -> dict[str, Any]:
        """The settings that are not ``None``, under the name of the class."""
        given = {setting.name: getattr(self, setting.name) for setting in fields(self)}
        return {type(self).__name__: {k: v for k, v in given.items() if v is not None}}


@dataclass(slots=True)
class BSpline(Smooth):
    """A spline of one column: ``s(x, bs=ps)``, or with a ``period`` ``s(x, bs=cyclic)``.

    Its roughness is the integral of the squared derivative of order ``penalty_order``.

    Parameters
    ----------
    knots : int or array-like, optional
        How many knots, between the ends of the data or around the circle: an open spline has
        ``knots + degree + 1`` functions and a closed one has ``knots``. For an open spline it
        can be the whole knot vector instead, which starts and ends with ``degree + 1`` equal
        knots.
    degree : int, optional
        3 by default.
    penalty_order : int, optional
        2 by default.
    period : float, optional
        Closes the spline: the length of its circle.
    origin : float, optional
        Where the circle starts. In a fit that is the smallest value of the data by default; to
        evaluate the spline outside one, it has to be given.
    """

    knots: Any = None
    degree: int | None = None
    penalty_order: int | None = None
    period: float | None = None
    origin: float | None = None


@dataclass(slots=True)
class TensorBSpline(Smooth):
    """The products of one :class:`BSpline` for each column: ``te(x, z)``, ``ti()`` or ``t2()``.

    Each axis has its own smoothing parameter, so the columns can have different units. The knots
    of an open axis are a number in a fit, and a whole knot vector outside one. The roughness is
    that of the margins, so :meth:`penalty` is theirs.
    """

    marginals: Sequence[BSpline] = field(default_factory=list)

    def to_rust_descriptor(self) -> dict[str, Any]:
        margins = [margin.to_rust_descriptor()["BSpline"] for margin in self.marginals]
        return {"TensorBSpline": {"marginals": margins}}


@dataclass(slots=True)
class Duchon(Smooth):
    """A Duchon spline: radial functions about ``centers`` plus free polynomials, in any dimension.

    A fit penalizes the norm of the radial part, which generalizes ``∫ (f⁽ᵐ⁾)²``, and shrinks
    the trend of the polynomials by a ridge with a smoothing parameter of its own, so only the
    mean is free. In one dimension ``m=2`` is the cubic smoothing spline; in two,
    ``m=2, power=0`` is the thin-plate spline.

    Parameters
    ----------
    centers : int or array-like of shape ``(K, d)``, or ``(K,)`` in one dimension
        A fit places a number of centers on the data.
    m : int, optional
        The spline order: the norm leaves polynomials of degree below ``m`` free. 2 by default.
    length_scale : positive float, optional
        Blends the kernel towards a Matérn one, with the spectrum
        ``‖w‖^(2m) · (1/length_scale² + ‖w‖²)^power``, which needs a whole ``power``. The
        value is used as given; ``duchon(..., length_scale=auto)`` in a formula learns it.
    periods : sequence of length d, optional
        The length of each closed axis, or ``None`` for an open one: ``(2 * pi, None)`` is a
        cylinder. A basis with a closed axis takes neither ``length_scale`` nor ``power``.
    power : non-negative float, optional
        The spectral power ``s`` of the kernel ``r^(2(m + s) − d)``, which gets a factor
        ``log r`` where that exponent is even. It is ``(d − 1)/2`` by default, so that the
        kernel is ``r^(2m − 1)`` in every dimension; a ``length_scale`` rounds it down.
    """

    centers: Any = None
    m: int | None = None
    length_scale: float | None = None
    periods: Sequence[float | None] | None = None
    power: float | None = None


@dataclass(slots=True)
class Matern(Smooth):
    """One Matérn covariance function about each center: ``matern(x, z)``, in any dimension.

    The roughness is the norm of the covariance's function space.

    Parameters
    ----------
    centers : int or array-like of shape ``(K, d)``, or ``(K,)`` in one dimension
        A fit places a number of centers on the data.
    nu : float, optional
        How smooth the functions are: 0.5, 1.5, 2.5, 3.5 or 4.5.
    length_scale : positive float, optional
        How far a function reaches. A fit chooses it when it is not given.
    """

    centers: Any = None
    nu: float | None = None
    length_scale: float | None = None


@dataclass(slots=True)
class MeasureJet(Smooth):
    """A smooth that learns the shape of the data's own support: ``mjs(x0, ..., xd)``, in a fit only.

    At several scales it compares the function with its best affine approximation under the
    distribution of the data, so points near an unknown curve or surface are smoothed along it.

    Parameters
    ----------
    centers : int or array-like of shape ``(K, d)``, at least 3 of them
    s : float between 0 and 2, optional
        The order of smoothness.
    alpha : float, optional
        How much the density of the points counts: they have the weight ``q^(1 − 2α)``.
    scales : int, optional
        The number of scales.
    length_scale : positive float, optional
        How far a function reaches. A given value is kept, unless ``learn_length_scale`` is true.
    learn_length_scale : bool, optional
        Whether REML chooses the reach. It does by default when ``length_scale`` is not given.
    """

    centers: Any = None
    s: float | None = None
    alpha: float | None = None
    scales: int | None = None
    length_scale: float | None = None
    learn_length_scale: bool | None = None


@dataclass(slots=True)
class Pca(Smooth):
    """A linear function of a few projections of many columns: ``pca(x0, ..., xd)``, in a fit only.

    The penalty is the mean square of the function on the data.

    Parameters
    ----------
    basis : array-like of shape ``(d, K)``
        The projections, one row for each column of the term.
    centered : bool, optional
        Whether the mean of each column is subtracted first.
    """

    basis: Any
    centered: bool | None = None


@dataclass(slots=True)
class Sphere(Smooth):
    """A smooth of a latitude and a longitude: ``sphere(lat, lon)``.

    It has one function for each of ``centers``, or the spherical harmonics up to ``degree``.
    Give at most one of the two.

    Parameters
    ----------
    centers : int or array-like of shape ``(K, 2)``, optional
        A fit places a number of centers on the data.
    degree : int, optional
        The highest degree of the spherical harmonics; they have ``degree * (degree + 2)``
        columns.
    penalty_order : int, optional
        The order of the roughness, from 1 to 4. 2 by default.
    radians : bool, optional
        Whether the angles are in radians. They are in degrees by default.
    """

    centers: Any = None
    degree: int | None = None
    penalty_order: int | None = None
    radians: bool | None = None


@dataclass(slots=True)
class LatentCoord:
    """A covariate that the fit estimates: a point of ``d`` coordinates for each row.

    ``fit(data, "y ~ s(t)", latents={"t": LatentCoord(...)})`` estimates the points together with
    the curve or surface over them, as in a principal curve, a latent variable model or nonlinear
    ICA with an auxiliary variable.

    The data alone cannot fix the points, because the smooth can absorb any change of coordinates.
    ``aux_prior`` holds them near a linear function of observed columns.

    A coordinate is any number. A periodic smooth repeats by itself, and past 90 degrees of
    latitude a ``sphere`` smooth goes on down the opposite meridian.

    Parameters
    ----------
    n : int
        Number of rows.
    d : int
        Number of coordinates. With ``dim_selection=True`` it is the most that may be used.
    init : ``"pca"`` | ``"random"`` | array-like ``(n, d)``
        Where the points start: the first principal components of the response, uniform draws from
        ``[0, 1)``, or given values.
    aux_prior : dict, optional
        A normal prior on the points, with keys

        * ``u``: array-like ``(n, p)``, the observed columns.
        * ``family``: how the prior mean comes from ``u``, both by least squares: ``"ridge"``
          (default) drops the directions that ``u`` does not resolve, ``"linear"`` refuses such
          a ``u``.
        * ``strength``: the precision of the prior, a positive number or ``"auto"`` (default),
          which estimates it by REML.
    dim_selection : bool, default False
        Give each coordinate a precision of its own, estimated by REML, which shrinks those that
        are not needed. This does not fix the points, so it needs ``aux_prior`` too.

    Examples
    --------
    >>> import gamfit
    >>> t = gamfit.smooth.LatentCoord(n=n, d=1, aux_prior={"u": observed})
    >>> gamfit.fit(data, "y ~ s(t)", latents={"t": t})
    """

    n: int
    d: int
    init: Any = "pca"
    aux_prior: Mapping[str, Any] | None = None
    dim_selection: bool = False
    name: str | None = None


__all__ = [
    "BSpline",
    "Duchon",
    "LatentCoord",
    "Matern",
    "MeasureJet",
    "Pca",
    "Smooth",
    "Sphere",
    "TensorBSpline",
]
