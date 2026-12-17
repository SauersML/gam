"""The summary of a fitted model."""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Summary:
    """What a fitted model reports about itself, from :meth:`gamfit.Model.summary`.

    ``print(summary)`` shows the report. Every field is an attribute. Where
    ``deviance_explained``, ``log_likelihood``, ``reml_score``, ``aic_corrected``,
    ``parametric_terms`` or ``smooth_terms`` cannot be given, the field with the same name plus
    ``_unavailable`` says why.

    Attributes
    ----------
    formula, family_name, link, model_class : str
        The formula, a readable name of family and link, the link, and the kind of model.
    n_obs : int
        Number of training rows.
    deviance, null_deviance : float or None
        Deviance of the fit, and of a model with only an intercept. The second is ``None``
        for a fit with an offset or without a single intercept.
    deviance_explained : float or None
        ``1 - deviance / null_deviance``. It can be negative.
    adjusted_r_squared : float or None
        Adjusted R squared, for a Gaussian response only.
    scale : float or None
        Estimated dispersion: the residual variance for Gaussian, ``1 / shape`` for gamma,
        and 1 where the family fixes it.
    log_likelihood : float or None
        Log-likelihood of the fit.
    reml_score : float or None
        REML or LAML criterion at the optimum, normalized so that fits can be compared. A fit
        with constraints has none; ``reml_score_unavailable`` gives the reason.
    raw_reml_score, null_dim : float or None
        The criterion before that normalization, and the number of coefficients that no
        penalty shrinks.
    edf_total : float or None
        Effective degrees of freedom of the whole model.
    edf_corrected : float or None
        The same with the uncertainty in the smoothing parameters added.
    aic_corrected : float or None
        AIC from ``edf_corrected``. :func:`gamfit.compare_models` ranks on it.
    aic_conditional : float or None
        AIC from ``edf_total``. It favours models that are too flexible.
    scale_dof : float or None
        1 when the dispersion was estimated and counts in the AIC, otherwise 0.
    lambdas : list of float
        Smoothing parameters, one per penalty.
    coefficients : list of dict
        ``index``, ``name``, ``estimate`` and ``std_error`` of each coefficient. The names are
        ``Intercept``, ``x`` for a linear term, ``g[a]`` for the level ``a`` of a group and
        ``s(x)[0]`` for a smooth, after ``marginal.`` or ``slope.`` in a marginal-slope model.
    parametric_terms : list of dict
        Intercept and linear terms: ``name``, ``estimate``, ``std_error``, ``statistic``,
        ``p_value`` and ``test``. The test is ``"wald"``, or ``"variance_component_score"`` for
        a slope that is shrunk toward zero. ``p_value_unavailable`` is the reason where there
        is no test.
    parametric_statistic : str or None
        ``"t"`` when the scale is estimated, ``"z"`` when it is known.
    smooth_terms : list of dict
        Smooths and group effects: ``name``, ``edf``, ``ref_df``, ``lambdas``, and ``chi_sq`` and
        ``p_value`` of a test that the term is zero. Without a test both are ``None`` and
        ``p_value_unavailable`` gives the reason. ``edf_rank_bound`` is there when ``edf`` could
        not be certified to lie between 0 and the rank of the penalty. Marginal-slope models
        add ``predictor``, ``"marginal"`` or ``"slope"``. ``docs/pvalues.md`` describes the
        test and where it is less exact.
    curvature_estimands : list of dict
        For each ``curv(...)`` smooth: ``name``, ``term_idx``, the estimate ``kappa_hat`` and its
        ``geometry``, the sign in words. :meth:`gamfit.Model.curvature` adds an interval and a
        test.
    covariance : numpy.ndarray or None
        Covariance matrix of the coefficients. The standard errors come from it.
    covariance_kind : str or None
        ``"smoothing-corrected"`` when it includes the uncertainty in the smoothing
        parameters, otherwise ``"conditional"``.
    coefficient_se_source : str or None
        The covariance that the reported standard errors come from.
    basis_checks : list of dict
        For each smooth, whether its basis is large enough: a small ``p_value`` says that the
        residuals still have a pattern in its variables. The other keys are ``name``,
        ``term_idx``, ``basis_dim``, ``nullspace_dim``, ``edf``, ``enrichment_dim``,
        ``enrichment_rank``, ``statistic`` and ``provenance``. Rows whose ``provenance`` is
        not ``"radial_enrichment"`` were not tested. ``docs/diagnostics.md`` explains the
        check.
    convergence : dict or None
        How the fit ended. ``certified`` says that the optimizer reached a stationary point
        and that numerical error leaves the smoothing criterion known to 0.5 or better there. If
        it is ``False``, the smoothing parameters may be off, and with them the fitted effects,
        their effective degrees of freedom and their standard errors; the fit raised a warning. Where
        ``criterion_error`` is ``None``, that error was not checked. ``certified`` says nothing
        about the basis, the family or confounding. ``inner_status``,
        ``outer_iterations``, ``inner_iterations``, ``outer_cost_evals`` and
        ``inner_pirls_solves`` describe the work done. ``outer`` is ``None`` when there was no
        smoothing parameter to choose. Otherwise it has ``kind``, ``gradient_norm``,
        ``projected_gradient_norm``, the ``stationarity_bound`` that this norm was compared
        with, the ``criterion_error`` that numerical error leaves in the smoothing criterion
        (``None`` if the search states none), ``hessian_psd`` and ``lambdas_railed``.
    group_metadata : dict or None
        The mapping given to the fit in ``config={"group_metadata": ...}``.
    deployment_extensions : list of dict
        Groups added after the fit with :meth:`gamfit.Model.extend_with_group`.
    notes : list of str
        What the fit changed in the request, then the defaults it chose.
    text : str
        The report that ``print(summary)`` and ``gam summary`` show.
    """

    formula: str
    family_name: str
    link: str
    model_class: str
    group_metadata: dict[str, Any] | None
    deployment_extensions: list[dict[str, Any]]
    deviance: float
    null_deviance: float | None
    deviance_explained: float | None
    adjusted_r_squared: float | None
    deviance_explained_unavailable: str | None
    scale: float | None
    log_likelihood: float | None
    log_likelihood_unavailable: str | None
    n_obs: int
    reml_score: float | None
    raw_reml_score: float | None
    reml_score_unavailable: str | None
    null_dim: float | None
    edf_total: float | None
    aic_conditional: float | None
    edf_corrected: float | None
    aic_corrected: float | None
    scale_dof: float | None
    aic_corrected_unavailable: str | None
    lambdas: list[float]
    coefficients: list[dict[str, Any]]
    parametric_statistic: str | None
    parametric_terms: list[dict[str, Any]]
    parametric_terms_unavailable: str | None
    smooth_terms: list[dict[str, Any]]
    smooth_terms_unavailable: str | None
    curvature_estimands: list[dict[str, Any]]
    basis_checks: list[dict[str, Any]]
    covariance_kind: str | None
    covariance: NDArray[np.float64] | None
    coefficient_se_source: str | None
    convergence: dict[str, Any] | None
    notes: list[str]
    text: str

    def coefficients_frame(self) -> Any:
        """Return :attr:`coefficients` as a :class:`pandas.DataFrame`."""
        import pandas as pd

        return pd.DataFrame(self.coefficients)

    def smooth_terms_frame(self) -> Any:
        """Return :attr:`smooth_terms` as a :class:`pandas.DataFrame`.

        This is the canonical mgcv ``summary.gam`` per-smooth significance
        table: columns ``name``, ``edf``, ``ref_df``, ``chi_sq`` (the
        variance-component score statistic, scaled so its null mean is
        ``ref_df``), ``p_value``, ``lambdas``. A row with no valid p-value has
        ``None`` for both and adds a ``p_value_unavailable`` column naming the
        reason, and a multi-predictor model adds a ``predictor``
        column (``"marginal"`` / ``"slope"``).
        """
        import pandas as pd

        if not self.smooth_terms:
            return pd.DataFrame(columns=["name", "edf", "ref_df", "chi_sq", "p_value", "lambdas"])
        return pd.DataFrame(self.smooth_terms)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return (
            f"Summary(formula={self.formula!r}, family_name={self.family_name!r}, "
            f"model_class={self.model_class!r}, deviance={self.deviance!r}, "
            f"reml_score={self.reml_score!r})"
        )

    def _repr_html_(self) -> str:
        return f"<pre>{html.escape(self.text)}</pre>"


__all__ = ["Summary"]
