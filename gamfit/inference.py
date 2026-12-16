"""Empirical Bayes across fitted models: one precision shared by several fits."""

from __future__ import annotations

from ._api import SharedPrecisionGroup, cross_fit_shared_precision_groups

__all__ = ["cross_fit_shared_precision_groups", "SharedPrecisionGroup"]
