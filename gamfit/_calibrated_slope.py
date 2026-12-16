"""The recipe for a latent score that a marginal-slope fit estimates by cross-fitting."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class CtnStage1:
    """Conditional score transform fitted inside the supplied training sample.

    Supply ``fold_column`` with explicit fold labels, or ``group_column`` to
    assign whole groups reproducibly. If both are supplied, no group may cross
    the folds. ``folds`` and ``seed`` say how to make folds from ``group_column``,
    so they are refused beside ``fold_column``. The engine validates the whole
    recipe and owns the defaults of what is left unset.
    Each fold learns its own response knots and covariate geometry. The saved
    predictor uses a separate CTN fitted on the complete training sample.

    Response-basis options retain the engine's affine-null shape penalties.
    Cross-fitting does not imply outcome calibration or Neyman orthogonality.
    """

    response: str
    covariates: str
    fold_column: str | None = None
    group_column: str | None = None
    folds: int | None = None
    seed: int | None = None
    response_degree: int | None = None
    response_num_internal_knots: int | None = None
    response_penalty_order: int | None = None
    response_extra_penalty_orders: tuple[int, ...] | None = None
    double_penalty: bool | None = None
    weights: str | None = None
    offset: str | None = None

    def to_rust_descriptor(self) -> dict[str, Any]:
        """The recipe as the fit request states it."""
        return {
            "response_column": self.response,
            "covariate_formula_rhs": self.covariates,
            "fold_column": self.fold_column,
            "group_column": self.group_column,
            "folds": self.folds,
            "seed": self.seed,
            "weight_column": self.weights,
            "offset_column": self.offset,
            "config": {
                "response_degree": self.response_degree,
                "response_num_internal_knots": self.response_num_internal_knots,
                "response_penalty_order": self.response_penalty_order,
                "response_extra_penalty_orders": self.response_extra_penalty_orders,
                "double_penalty": self.double_penalty,
            },
        }
