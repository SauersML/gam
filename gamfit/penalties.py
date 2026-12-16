"""Analytic penalties on latent blocks.

A penalty goes into a fit, ``gamfit.fit(..., latents=..., penalties=[ARDPenalty()])``, or is
evaluated on an array of one row per observation, ``ARDPenalty().value_grad(t)``. The array
may be NumPy, torch or JAX; the results are of the same kind, and torch and JAX can
differentiate them. ``p + q`` is the sum of two penalties.

These classes only hold the fields that the engine reads. The engine checks them, when the
penalty is used, and computes every number.

Fields that several penalties share:

* ``weight`` multiplies the penalty. With ``learnable=True`` a fit selects it by REML,
  starting from the given value; otherwise it stays fixed.
* ``smoothing_eps`` rounds off the kink that an absolute value or a norm has at zero.
* ``target`` names the latent block. It may be left out when the fit has only one.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar

import numpy as np

from ._binding import rust_module
from ._fit_request import jsonable
from ._frame import Frame, detect_frame, from_numpy, to_numpy

__all__ = [
    "ARDPenalty",
    "AuxConditionalPriorPenalty",
    "BlockOrthogonalityPenalty",
    "BlockSparsityPenalty",
    "HarmonicRoughnessPenalty",
    "IsometryPenalty",
    "IvaeRidgeMeanGauge",
    "MechanismSparsityPenalty",
    "MonotonicityPenalty",
    "NestedPrefixPenalty",
    "NuclearNormPenalty",
    "OrderedBetaBernoulliPenalty",
    "OrthogonalityPenalty",
    "ParametricAuxConditionalPriorPenalty",
    "Penalty",
    "PenaltySum",
    "ScadMcpPenalty",
    "SheafConsistencyPenalty",
    "SmoothThresholdPenalty",
    "SoftmaxAssignmentSparsityPenalty",
    "SparsityPenalty",
    "TopKActivationPenalty",
    "TotalVariationPenalty",
]


class Penalty:
    """What every penalty can do. ``p(t)`` is ``p.value(t)``."""

    parts: tuple[_BlockPenalty, ...]

    def __add__(self, other: Any) -> Penalty:
        if not isinstance(other, Penalty):
            return NotImplemented
        return PenaltySum(self.parts + other.parts)

    def __radd__(self, other: Any) -> Penalty:
        # The built-in ``sum`` starts from 0.
        return self if other == 0 else NotImplemented

    def __call__(self, t: Any) -> Any:
        return self.value(t)

    def value(self, t: Any) -> Any:
        """The penalty at ``t``."""
        return self.value_grad(t)[0]

    def value_grad(self, t: Any) -> tuple[Any, Any]:
        """The penalty at ``t`` and its gradient, shaped like ``t``."""
        frame = detect_frame(t)
        if frame is Frame.TORCH:
            from ._penalty_bridge import torch_value_grad_from_rust

            return torch_value_grad_from_rust(t, self._value_grad, self._hvp)
        if frame is Frame.JAX:
            from ._penalty_bridge import jax_value_grad_from_rust

            shape = tuple(int(size) for size in t.shape)
            return jax_value_grad_from_rust(type(self).__name__, shape, self._value_grad, ref=t)
        return self._value_grad(to_numpy(t))

    def hvp(self, t: Any, v: Any) -> Any:
        """The Hessian at ``t`` times ``v``, shaped like ``t``."""
        return from_numpy(self._hvp(to_numpy(t), to_numpy(v)), detect_frame(t, v), ref=t)

    def _value_grad(self, t: np.ndarray) -> tuple[float, np.ndarray]:
        value, grad, *_ = rust_module().analytic_penalty_value_grad(
            *self._documents_on(t.shape), t.ravel()
        )
        return value, grad.reshape(t.shape)

    def _hvp(self, t: np.ndarray, v: np.ndarray) -> np.ndarray:
        if v.shape != t.shape:
            raise ValueError(f"v has shape {v.shape}, but t has shape {t.shape}")
        product = rust_module().analytic_penalty_hvp(
            *self._documents_on(t.shape), t.ravel(), v.ravel()
        )
        return product.reshape(t.shape)

    def _documents_on(self, shape: tuple[int, ...]) -> tuple[str, str]:
        """The latent blocks and the penalties as JSON, each part on a block of ``shape``."""
        blocks = {}
        documents = []
        for index, part in enumerate(self.parts):
            n, d = part._block(shape)
            blocks[str(index)] = {"n": n, "d": d}
            documents.append({**part.to_rust_descriptor(), "target": str(index)})
        return json.dumps(blocks), json.dumps(documents)


@dataclass(frozen=True)
class PenaltySum(Penalty):
    """Several penalties added up, each with its own weight; ``p + q`` makes one."""

    parts: tuple[_BlockPenalty, ...]


@dataclass(frozen=True, eq=False)
class _BlockPenalty(Penalty):
    kind: ClassVar[str]

    target: str | None = field(default=None, kw_only=True)

    @property
    def parts(self) -> tuple[_BlockPenalty, ...]:
        return (self,)

    def to_rust_descriptor(self) -> dict[str, Any]:
        """The JSON object that the engine reads."""
        values = {f.name: jsonable(getattr(self, f.name)) for f in fields(self)}
        return {"kind": self.kind, **{k: v for k, v in values.items() if v is not None}}

    def _block(self, shape: tuple[int, ...]) -> tuple[int, int]:
        """The rows and axes of an array of ``shape``."""
        if len(shape) == 1:
            return shape[0], 1
        if len(shape) == 2:
            return shape[0], shape[1]
        raise ValueError(f"a penalty is evaluated on an array of shape (n, d) or (n,), not {shape}")


@dataclass(frozen=True, eq=False)
class ARDPenalty(_BlockPenalty):
    """A ridge penalty with its own strength ``a_j`` for each latent axis.

    ``sum_j a_j |t[:, j]|^2 / 2 - n log(a_j) / 2``, where ``weight`` is the starting value of
    every ``a_j``. A fit always selects them, and drives an axis that the data do not support
    to zero. It does not fix rotations: add an :class:`OrthogonalityPenalty` or another gauge.
    """

    kind = "ard"

    weight: float = 1.0


@dataclass(frozen=True, eq=False)
class OrthogonalityPenalty(_BlockPenalty):
    """Pulls the latent axes towards orthonormal columns: ``weight |t't - I|^2 / (2 n)``."""

    kind = "orthogonality"

    weight: float = 1.0
    learnable: bool = False


@dataclass(frozen=True, eq=False)
class BlockOrthogonalityPenalty(_BlockPenalty):
    """Makes groups of axes orthogonal to each other, and leaves each group free inside.

    ``weight / 2`` times the sum of ``|t[:, g]' t[:, h]|^2`` over the pairs of ``groups``,
    which must cover every axis once.
    """

    kind = "block_orthogonality"

    groups: Sequence[Sequence[int]]
    weight: float = 1.0
    learnable: bool = False


@dataclass(frozen=True, eq=False)
class IsometryPenalty(_BlockPenalty):
    """Keeps distances: a unit step in ``t`` should move the decoder's output by one unit.

    ``weight / 2`` times the squared difference between ``J'J`` and the identity, summed over
    the rows, for the Jacobian ``J`` of the decoder. It has no value without a decoder, so it
    works in a fit but ``value_grad`` refuses it.
    """

    kind = "isometry"

    weight: float = 1.0


@dataclass(frozen=True, eq=False)
class SparsityPenalty(_BlockPenalty):
    """Pulls single entries towards zero.

    ``variant`` is ``"smooth_l1"`` (``sum sqrt(t^2 + e^2)``), ``"log"``
    (``sum log(1 + t^2 / e^2)``) or ``"hoyer"`` (the ratio of the L1 to the L2 norm, scaled so
    that 0 is one entry and 1 is all entries alike; it has no ``smoothing_eps``); ``e`` is ``smoothing_eps``, 0.001 by default.
    Only ``"smooth_l1"`` can have ``learnable`` or ``learnable_smoothing_eps``.
    """

    kind = "sparsity"

    variant: str = "smooth_l1"
    weight: float = 1.0
    smoothing_eps: float | None = None
    learnable: bool = False
    learnable_smoothing_eps: bool = False


@dataclass(frozen=True, eq=False)
class ScadMcpPenalty(_BlockPenalty):
    """Shrinks small entries like an L1 penalty and leaves large ones almost alone.

    ``variant`` is ``"mcp"`` or ``"scad"``. ``gamma`` sets how soon the pull fades: 2.5 by
    default for MCP, which needs more than 1, and 3.7 for SCAD, which needs more than 2.
    """

    kind = "scad_mcp"

    weight: float = 1.0
    gamma: float | None = None
    variant: str = "mcp"
    smoothing_eps: float = 1e-6
    learnable: bool = False


@dataclass(frozen=True, eq=False)
class BlockSparsityPenalty(_BlockPenalty):
    """A group lasso: switches whole ``groups`` of latent axes off together.

    The groups must cover every axis once.
    """

    kind = "block_sparsity"

    groups: Sequence[Sequence[int]]
    weight: float = 1.0
    smoothing_eps: float = 1e-6
    learnable: bool = False


@dataclass(frozen=True, eq=False)
class MechanismSparsityPenalty(_BlockPenalty):
    """A group lasso on a decoder: each latent axis should use few groups of features.

    It is evaluated on the decoder's weights, one row per latent axis and one column per
    feature. ``feature_groups`` must cover every feature once.
    """

    kind = "mechanism_sparsity"

    feature_groups: Sequence[Sequence[int]]
    weight: float = 1.0
    smoothing_eps: float = 1e-6
    learnable: bool = False

    def _block(self, shape: tuple[int, ...]) -> tuple[int, int]:
        if len(shape) != 2:
            raise ValueError(f"decoder weights have shape (axes, features), not {shape}")
        return 1, shape[0]


@dataclass(frozen=True, eq=False)
class NuclearNormPenalty(_BlockPenalty):
    """Prefers a block of low rank: the sum of its singular values, or of the largest
    ``max_rank`` of them."""

    kind = "nuclear_norm"

    weight: float = 1.0
    smoothing_eps: float = 1e-6
    max_rank: int | None = None
    learnable: bool = False


@dataclass(frozen=True, eq=False)
class NestedPrefixPenalty(_BlockPenalty):
    """An L1 penalty on the first ``prefix_sizes[k]`` axes for each ``k``, added up.

    ``shell_weights`` holds one weight for each prefix. Early axes are in more prefixes and
    are pulled harder, which orders the axes. With ``learnable=True`` a fit selects the weights.
    """

    kind = "nested_prefix"

    prefix_sizes: Sequence[int]
    shell_weights: Sequence[float]
    smoothing_eps: float = 1e-6
    learnable: bool = False


@dataclass(frozen=True, eq=False)
class TotalVariationPenalty(_BlockPenalty):
    """Prefers blocks that are piecewise constant along the rows.

    The sum of absolute differences between neighbouring rows, or between the pairs of rows
    in ``edges``.
    """

    kind = "total_variation"

    weight: float = 1.0
    edges: Sequence[tuple[int, int]] | None = None
    smoothing_eps: float = 1e-6
    learnable: bool = False


@dataclass(frozen=True, eq=False)
class MonotonicityPenalty(_BlockPenalty):
    """Penalizes steps from one row to the next that go against ``direction``: up (1) or
    down (-1)."""

    kind = "monotonicity"

    weight: float = 1.0
    direction: float = 1.0
    smoothing_eps: float = 1e-3
    learnable: bool = False


@dataclass(frozen=True, eq=False)
class HarmonicRoughnessPenalty(_BlockPenalty):
    """A ridge penalty with one weight per row, ``row_weights``, repeated down the block.

    For Fourier coefficients, the weights ``h**4`` for the harmonics ``h`` penalize curvature.
    """

    kind = "harmonic_roughness"

    row_weights: Sequence[float]
    weight: float = 1.0
    learnable: bool = False


@dataclass(frozen=True, eq=False)
class AuxConditionalPriorPenalty(_BlockPenalty):
    """A Gaussian prior with a known precision matrix for each row.

    ``weight / 2`` times the sum of ``t[i]' L[i] t[i]``, where ``lambda_per_row`` holds the
    positive definite matrices ``L`` in an array of shape ``(n, d, d)``.
    """

    kind = "row_precision_prior"

    lambda_per_row: Any
    weight: float = 1.0
    learnable: bool = False


@dataclass(frozen=True, eq=False)
class ParametricAuxConditionalPriorPenalty(_BlockPenalty):
    """A Gaussian prior whose precision depends on covariates ``aux`` of shape ``(n, q)``.

    Axis ``k`` of row ``i`` has the precision ``alpha[k] + beta[k] |aux[i] - mu[k]|^2``. A fit
    selects ``alpha`` and ``beta``, which are positive, and ``mu``, which has one row for each
    axis, starting from the given values.
    """

    kind = "parametric_row_precision_prior"

    aux: Any
    alpha: Sequence[float]
    beta: Sequence[float]
    mu: Any
    weight: float = 1.0
    learnable: bool = False


@dataclass(frozen=True, eq=False)
class IvaeRidgeMeanGauge(_BlockPenalty):
    """Penalizes the part of each latent axis that covariates do not explain.

    ``weight / 2`` times the loss of a ridge regression of the axis on ``aux``, of shape
    ``(n, q)``, with the ridge ``ridge_eps``. This ties the axes to the covariates, as a
    nonlinear ICA with auxiliary variables (iVAE) needs.
    """

    kind = "ivae_ridge_mean_gauge"

    aux: Any
    weight: float = 1.0
    ridge_eps: float = 1e-6
    learnable: bool = False


@dataclass(frozen=True, eq=False)
class TopKActivationPenalty(_BlockPenalty):
    """A ridge penalty on the ``k`` largest entries of each row; the others are free."""

    kind = "topk_activation"

    k: int
    weight: float = 1.0


@dataclass(frozen=True, eq=False)
class SmoothThresholdPenalty(_BlockPenalty):
    """Charges an entry above the threshold of its axis ``weight`` times that threshold.

    ``thresholds`` holds one positive number for each axis, and ``smoothing_eps`` is the width
    of the sigmoid that stands in for the step at the threshold.
    """

    kind = "smooth_threshold"

    thresholds: Sequence[float]
    weight: float = 1.0
    smoothing_eps: float = 1e-3


@dataclass(frozen=True, eq=False)
class SoftmaxAssignmentSparsityPenalty(_BlockPenalty):
    """The entropy of each row's softmax: prefers rows that choose few of the axes.

    The rows hold logits, which are divided by ``temperature``.
    """

    kind = "softmax_assignment_sparsity"

    temperature: float = 1.0


@dataclass(frozen=True, eq=False)
class OrderedBetaBernoulliPenalty(_BlockPenalty):
    """A prior on on/off logits under which later axes are used less.

    An entry ``t`` is on to the degree ``sigmoid(t / tau)``. Axis ``k`` has a Beta-distributed
    rate with the mean ``(alpha / (alpha + 1)) ** (k + 1)``, which is integrated out. With
    ``learnable=True`` a fit selects ``alpha``. ``temperature_schedule`` is a mapping with
    ``tau_start``, ``tau_min`` and ``decay``: ``"geometric"`` with ``rate`` or ``steps``,
    ``"linear"`` with ``steps``, or ``"reciprocal_iter"``.
    """

    kind = "ordered_beta_bernoulli"

    alpha: float = 1.0
    tau: float = 1.0
    learnable: bool = False
    temperature_schedule: Mapping[str, Any] | None = field(default=None, kw_only=True)


@dataclass(frozen=True, eq=False)
class SheafConsistencyPenalty(_BlockPenalty):
    """Asks linked rows to agree after each has been mapped into a common space.

    For each edge ``(u, v)`` with the maps ``(A, B)``: ``weight |A t[u] - B t[v]|^2 / 2``.
    ``restrictions`` holds the pair, or only ``A`` when ``B`` is the identity. Rows of unequal
    length go into one stacked vector ``t``, with their lengths in ``stalk_dims``.
    """

    kind = "sheaf_consistency"

    edges: Sequence[tuple[int, int]]
    restrictions: Sequence[Any]
    weight: float = 1.0
    stalk_dims: Sequence[int] | None = None

    def to_rust_descriptor(self) -> dict[str, Any]:
        pairs = [maps if isinstance(maps, tuple) else (maps, None) for maps in self.restrictions]
        return {**super().to_rust_descriptor(), "restrictions": jsonable(pairs)}

    def harmonic_modes(self, shape: tuple[int, ...]) -> int:
        """How many independent arrays of ``shape`` agree on every edge."""
        return rust_module().sheaf_harmonic_modes(*self._documents_on(shape))
