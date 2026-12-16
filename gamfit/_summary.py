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

    Attributes
    ----------
    formula : str
        The Wilkinson formula string the model was fitted with.
    family_name : str
        Human-readable family + link label, e.g. ``"Gaussian Identity"``;
        an expectile fit reports its estimator, e.g. ``"Expectile(tau=0.9)"``.
    link : str
        The link function's name, e.g. ``"identity"`` or ``"logit"``.
    model_class : str
        Internal model class, e.g. ``"standard"`` / ``"marginal-slope"``.
    n_obs : int
        Number of rows the model was fitted on.
    deviance : float
        Model deviance at the converged fit.
    null_deviance : float or None
        Deviance of the intercept-only model on the training data, recorded at
        fit time. ``None`` for a fit with no single intercept, with an offset,
        or saved before it was recorded.
    deviance_explained : float or None
        The proportion of null deviance explained, :math:`1 - D/D_0`,
        unclamped.
    adjusted_r_squared : float or None
        :math:`1 - (D/(n - \\mathrm{edf})) / (D_0/(n - 1))` for a Gaussian
        response; ``None`` for every other family.
    deviance_explained_unavailable : str or None
        Why :attr:`deviance_explained` is ``None``. Present exactly when it is.
    scale : float or None
        Estimated dispersion :math:`\\hat\\varphi` of the fitted family:
        Gaussian :math:`\\hat\\sigma^2 = \\mathrm{RSS}_w / (n - \\mathrm{edf})`
        (mgcv's ``gam.scale``), Gamma ``1 / shape``, ``1`` for fixed-scale
        families (Poisson, binomial). ``None`` exactly when the family's scale
        contract has no scalar dispersion: a custom family that declares none,
        or Royston-Parmar survival.
    log_likelihood : float or None
        Ordinary reported log-likelihood at the converged fit. Every rankable
        model carries a finite value; ``None`` is reserved for the exact
        zero-dispersion boundary where no normalized Gaussian density exists.
    reml_score : float or None
        Comparable REML / LAML cost at convergence, including the
        rank-aware Tierney-Kadane null-space normalizer. ``None`` in two cases,
        each named by :attr:`reml_score_unavailable`, and never replaced by a
        stand-in value:

        - the fit has **no** criterion at all (:attr:`raw_reml_score` is
          ``None`` too), which is not the same as one that was not recorded: an
          exactly-interpolating Gaussian fit has :math:`\\hat\\varphi = 0`, so
          its restricted likelihood is unbounded and every score derived from
          it is undefined;
        - the fit has a raw criterion but no penalty null-space metadata, so
          the normalizer cannot be formed and no score comparable across fits
          exists (#2627).
    raw_reml_score : float or None
        Raw outer-loop REML / LAML cost before the null-space normalizer.
        ``None`` exactly when the fit has no criterion at all.
    reml_score_unavailable : str or None
        Why :attr:`reml_score` is ``None``. Present exactly when
        :attr:`reml_score` is ``None``, so an absence is never reported without
        its reason.
    null_space_logdet : float or None
        Log-determinant of the null-space penalty Gram block; used by the
        evidence calculation.
    null_dim : float or None
        Dimension of the penalty null space.
    edf_total : float or None
        Total effective degrees of freedom across all blocks.
    edf_rank_bound : list of mapping
        Each penalty block's rank-bound status (#2901): ``{"Certified": ...}`` when
        the block's trace is certified to lie in ``[0, rank]``;
        ``{"Uncertified": {"smallest_pivot": ..., "band": ...}}`` (rank bound not
        certified) when the factorization of the data curvature against the
        penalty has a negative pivot; or ``{"NotAssessed": {"reason": ...}}``
        (rank bound not assessed) when the memory governor refused the
        certificate's workspace. A block that is not certified publishes its
        trace, its EDF and ``edf_total`` unclamped. Empty when the fit recorded
        none.
    aic_conditional : float or None
        Conditional AIC ``-2*log_likelihood + 2*(edf_total + scale_dof)``. It
        treats the smoothing parameters as known and so favours over-flexible
        models; reported for reference, never ranked on.
    edf_corrected : float or None
        Effective degrees of freedom with the Wood-Pya-Saefken correction for
        the smoothing-parameter uncertainty added to ``edf_total``.
    aic_corrected : float or None
        Smoothing-corrected AIC ``-2*log_likelihood + 2*(edf_corrected +
        scale_dof)``, the criterion ``gamfit.compare_models`` and
        ``gam compare`` rank on.
    scale_dof : float or None
        Parameters counted for the dispersion: 1 when the scale was estimated,
        0 when the family fixes it.
    aic_corrected_unavailable : str or None
        Why ``aic_corrected`` is ``None``; absent when it is available.
    lambdas : list of float
        Fitted smoothing / precision parameters in penalty-block order.
    coefficients : list of dict
        One record per fitted coefficient with keys ``index``, ``name``,
        ``estimate`` and ``std_error``. The names are ``Intercept``, ``x`` for a
        linear term, ``g[a]`` for the level ``a`` of a group and ``s(x)[0]`` for a
        smooth, after ``marginal.`` or ``slope.`` in a marginal-slope model. A
        coefficient that no term owns has the name of its part of the model, such
        as ``time[0]``.
    parametric_statistic : str or None
        The reference of :attr:`parametric_terms`: ``"t"`` (Student-t on the
        residual degrees of freedom) when the scale is estimated, ``"z"`` when
        it is known.
    parametric_terms : list of dict
        The intercept and linear-term coefficients, one record per coefficient
        with ``name``, ``estimate``, ``std_error``, ``statistic``, ``p_value``
        and ``test``. ``test`` is ``"wald"`` when ``statistic`` is
        ``estimate / std_error``, or ``"variance_component_score"`` for a
        linear term under its null-recovery ridge, whose ``statistic`` is the
        signed root of the score test at coefficient 0 (same ``"t"``/``"z"``
        law) because the ridge shrinks estimate and standard error together.
        Such a row whose test could not be computed carries
        ``p_value_unavailable``, the reason's label.
    parametric_terms_unavailable : str or None
        Why :attr:`parametric_terms` could not be built; the same causes as
        :attr:`smooth_terms_unavailable`.
    smooth_terms : list of dict
        The mgcv-style per-smooth significance table: one record per
        smooth / random-effect term with keys ``name``, ``edf``, ``ref_df``,
        ``lambdas`` (the term's smoothing parameters) and — for penalized
        smooths — ``chi_sq`` and ``p_value`` from the
        variance-component score test of ``f = 0`` (Lin 1997; Zhang & Lin 2003).
        The score fits the other terms only and weights the term's directions by
        its fixed structural penalties, one variance component per penalty on
        its own null scale, so it never reads the term's own fitted
        smoothing parameter, and its reference law (a weighted
        :math:`\\chi^2_1` sum, over :math:`\\chi^2_\\nu/\\nu` when the scale is
        estimated, with the scale taken from the residual of the full model fit
        unpenalized on :math:`\\nu = n^+ - \\mathrm{rank}(X^\\top W X)`) is
        the null law at the fitted smoothing parameters of the other terms;
        ``chi_sq`` is scaled so its null mean is ``ref_df``.
        Random-effect blocks carry the score test of their variance component
        against its exact boundary null law, or a ``"random_effect_*"``
        reason when it could not be scored. A smooth with no valid
        p-value has no ``chi_sq`` or ``p_value`` and carries a
        ``p_value_unavailable`` reason instead: ``"shape_constrained"`` (the
        null is the apex of the constraint cone), ``"unpenalized_direction"``
        (a direction no penalty shrinks is a fixed effect the variance-component
        null does not remove), ``"fit_curvature_unavailable"`` (the model kept no
        exact penalized Hessian and weighted Gram), ``"dispersion_unavailable"``
        (the coefficient covariance scale cannot be resolved),
        ``"not_identified"``, ``"indefinite_curvature"`` (a custom family's
        observed information leaves the term's score no covariance), or
        ``"residual_df_unavailable"``.
        A model with more than one linear predictor (the Bernoulli
        marginal-slope family) tags each record with ``predictor`` —
        ``"marginal"`` or ``"slope"`` — naming the formula the smooth belongs
        to; each row is tested against its own predictor's block.
        Empty when the model has no smooth or random-effect terms; every
        other absence is labeled by :attr:`smooth_terms_unavailable`.
    smooth_terms_unavailable : str or None
        Why :attr:`smooth_terms` could not be built (a model saved without its
        frozen term spec or training ranges, or a frozen-basis design replay
        that failed). Present exactly when the table was omitted for such a
        reason, so an absence is never reported without its reason — the same
        contract as :attr:`reml_score_unavailable`.

        This ``p_value`` needs only the saved model. For the **second-order-accurate**, Bartlett-corrected
        likelihood-ratio p-value (the exact Lawley factor auto-applied whenever the
        family carries closed-form cumulant jets, #939/#1063) call
        :meth:`Model.smooth_significance(data) <gamfit.Model.smooth_significance>`,
        which runs the per-term constrained refits the saved-model summary cannot.
    covariance_kind : str or None
        ``"smoothing-corrected"`` or ``"conditional"`` depending on which
        posterior covariance variant was returned. The kind, the ``std_error``
        column, and ``covariance`` always come from the SAME covariance
        definition (#2296); see ``coefficient_se_source``.
    covariance : numpy.ndarray or None
        The ``(p, p)`` float64 coefficient covariance matrix, in coefficient
        order.
    group_metadata : dict or None
        Saved group-level metadata for grouped fits.
    deployment_extensions : list of dict
        Post-fit deployment extensions attached via :meth:`Model.extend_with_group`.
    basis_checks : list of dict
        Per-smooth basis-adequacy evidence (#2774) measured at fit time: one
        record per smooth term with ``name``, ``term_idx``, ``basis_dim`` (the
        realized ``k'``), ``nullspace_dim``, ``edf``, ``enrichment_dim``,
        ``enrichment_rank``, ``statistic``, ``p_value`` and ``provenance``. A
        field the check did not measure is omitted, so a row whose
        ``provenance`` is not ``"radial_enrichment"`` carries no ``p_value``. A
        small ``p_value`` says the fit's residuals still carry structure in that
        smooth's covariates which its realized basis cannot represent. See
        :meth:`gamfit.Model.basis_check` for the construction and its limits.
        Empty when the fit recorded none.
    convergence : dict or None
        How the optimization that produced this fit terminated, read from the
        certificate the fit carries rather than recomputed.

        **``certified`` is a statement about the OPTIMIZER, not about the
        model.** It says the inner P-IRLS solve and the outer smoothing-parameter
        search reached a certified stationary point at the tolerances the mint
        gate applies. It makes no claim that the basis those iterations
        converged on is rich enough to represent the function it was asked to
        model, that the family is right, or that the fitted adjustment removes
        the confounding it was given (#2774). :attr:`basis_checks` answers the
        first of those; nothing here answers any of them.

        ``certified`` is the
        verdict the mint gate used; ``inner_status`` is the terminal P-IRLS
        status; ``outer_iterations`` is the iteration count the proof covers;
        ``inner_iterations`` is the P-IRLS iteration count of the final
        coefficient solve; ``outer_cost_evals`` and ``inner_pirls_solves``
        count the outer criterion evaluations and full-data inner solves of the
        whole fit (seeding, screening and every restart included), which is
        the fit's real outer work (#3951);
        ``outer`` is ``None`` when no smoothing coordinate was optimized (there
        is no outer stationarity equation, which is *not* the same as a zero
        gradient), else a mapping carrying ``kind``, ``gradient_norm``,
        ``projected_gradient_norm``, ``stationarity_bound``, ``hessian_psd`` and
        ``lambdas_railed``. The projected norm and the bound are in the same
        gauge, so a caller can impose a tolerance of their own without reading a
        log. ``None`` for routes that certify no optimizer (the O(n) spline
        scan).
    notes : list of str
        The notes the fit recorded, as in :attr:`gamfit.Model.notes`:
        advisories (the model differs from the literal request, also raised as
        :class:`gamfit.errors.GamInferenceWarning`) first, then informational notes
        on defaults the engine chose (e.g. the knot count of a default
        B-spline smooth). Empty when the fit recorded none.
    curvature_estimands : list of dict
        One record for each ``curv(...)`` smooth with ``name``, ``term_idx``, the
        estimate ``kappa_hat`` and its ``geometry``, the sign in words. Its
        interval and the test of a flat space need refits:
        :meth:`gamfit.Model.curvature`.
    text : str
        The rendered report that ``print(summary)`` shows: the same string
        ``gam summary MODEL`` prints.

    Examples
    --------
    >>> summary = model.summary()
    >>> summary.family_name
    'Gaussian Identity'
    >>> summary.coefficients_frame().head()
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
    n_obs: int
    reml_score: float | None
    raw_reml_score: float | None
    reml_score_unavailable: str | None
    null_space_logdet: float | None
    null_dim: float | None
    edf_total: float | None
    edf_rank_bound: list[Any]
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
        no ``chi_sq`` or ``p_value`` and adds a ``p_value_unavailable`` column
        naming the reason, and a multi-predictor model adds a ``predictor``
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
