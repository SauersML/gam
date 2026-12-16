"""Analytic penalty descriptors for latent-coordinate fits."""

from __future__ import annotations

from ._penalties import (
    ARDPenalty,
    AnalyticPenaltyKind,
    AuxConditionalPriorPenalty,
    BlockOrthogonalityPenalty,
    BlockSparsityPenalty,
    OrderedBetaBernoulliPenalty,
    IsometryPenalty,
    IvaeRidgeMeanGauge,
    SmoothThresholdPenalty,
    MechanismSparsityPenalty,
    NuclearNormPenalty,
    OrthogonalityPenalty,
    ParametricAuxConditionalPriorPenalty,
    Penalty,
    PENALTY_MANIFEST,
    ScadMcpPenalty,
    SoftmaxAssignmentSparsityPenalty,
    SparsityPenalty,
    TotalVariationPenalty,
)
from ._protocol import (
    PenaltyDescriptor,
)
from ._composite_penalty import (
    CompositePenalty,
)

__all__ = [
    "AnalyticPenaltyKind",
    "ARDPenalty",
    "AuxConditionalPriorPenalty",
    "BlockOrthogonalityPenalty",
    "BlockSparsityPenalty",
    "CompositePenalty",
    "IsometryPenalty",
    "IvaeRidgeMeanGauge",
    "MechanismSparsityPenalty",
    "NuclearNormPenalty",
    "OrderedBetaBernoulliPenalty",
    "OrthogonalityPenalty",
    "ParametricAuxConditionalPriorPenalty",
    "Penalty",
    "PENALTY_MANIFEST",
    "PenaltyDescriptor",
    "ScadMcpPenalty",
    "SmoothThresholdPenalty",
    "SoftmaxAssignmentSparsityPenalty",
    "SparsityPenalty",
    "TotalVariationPenalty",
]
