//! The multinomial-logit (softmax) GAM from a formula: fit, saved model and prediction.
//!
//! Class `K − 1` of `K` is the reference, `η_{K−1} ≡ 0`. Each other class has a coefficient
//! column of its own over one shared design, stacked as `β = [β_0; …; β_{K−2}]`.
//! [`fit_penalized_multinomial_formula`] builds the design and the penalties of the terms and
//! fits [`crate::multinomial_reml::MultinomialFamily`], which selects one `λ` per class and term
//! by REML/LAML; `init_lambda` is only where that search starts.

use crate::custom_family::{
    BlockwiseFitOptions, CustomFamily, ParameterBlockSpec, ParameterBlockState, PenaltyMatrix,
    fit_custom_family_with_rho_prior,
};
use crate::fit_orchestration::drivers::freeze_term_collection_from_design;
use crate::fit_orchestration::{
    FitConfig, build_termspec_with_geometry_and_overrides,
};
use crate::inference::model::{random_effect_group_columns, unseen_numeric_factor_levels};
use crate::model_types::EstimationError;
use crate::multinomial_reml::{MultinomialFamily, multinomial_logit_probabilities_into};
use gam_data::{
    ColumnKindTag, DataError, DataSchema, EncodedDataset, UnseenCategoryPolicy,
    project_encoded_to_schema,
};
use gam_problem::ResponseColumnKind;
use gam_solve::estimate::SmoothPValueUnavailable;
/// The covariance-definition axis, re-exported so a caller of this module's
/// predict surface names the same enum `gam-predict` and the CLI do rather than
/// reaching across crates for it.
pub use gam_solve::model_types::InferenceCovarianceMode;
use gam_terms::inference::formula_dsl::parse_formula;
use gam_terms::inference::smooth_test::SmoothTestResult;
use gam_terms::smooth::{
    PenaltyBlockInfo, TermCollectionDesign, TermCollectionSpec, build_term_collection_design,
};
use gam_terms::term_builder::resolve_role_col;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Formula-adapter penalty calibration for multinomial softmax REML.
///
/// The term builder's normalized penalties are calibrated on single-response
/// Gaussian-style score curvature. A reference-coded softmax class block sees
/// per-row active-class Fisher diagonal `p_a(1-p_a)` plus negative cross-class
/// coupling. At the neutral simplex (`p_k = 1/K`) the active diagonal is
/// `(K-1)/K²`, so the binary-logit calibration is `2·(K-1)/K² = 1/2` and the
/// three-class calibration is `4/9` rather than the historical hard-coded
/// `1/2`. Making the scale a function of `K` keeps the physical smoothness
/// prior tied to the likelihood curvature instead of over-penalizing every
/// class as the simplex gains categories.
fn multinomial_formula_penalty_scale(n_classes: usize) -> f64 {
    let k = n_classes.max(2) as f64;
    2.0 * (k - 1.0) / (k * k)
}

/// Separation gate for the REML/LAML **formula** path.
///
/// The formula path can return a finite saturated mode after the coupled outer
/// optimizer has selected smoothing parameters, so a logit-magnitude gate would
/// be wrong here: the penguins arm can legitimately have large fitted logits
/// while still producing finite probabilities and a usable REML mode.
///
/// Only a genuinely NON-FINITE `η` (a NaN/Inf blow-up in the inner linear
/// algebra) is a real formula-path failure. A finite, even saturated, `η` is
/// accepted so the truth-recovery / match-or-beat bars are evaluated against the
/// actual fitted surface instead of an adapter diagnostic.
fn multinomial_formula_separation_diagnostic(
    inner_cycles: usize,
    outer_iterations: usize,
    block_states: &[ParameterBlockState],
) -> Option<EstimationError> {
    let mut nonfinite: Option<(f64, usize, usize)> = None;
    for (active_class, state) in block_states.iter().enumerate() {
        for (row, &value) in state.eta.iter().enumerate() {
            if !value.is_finite() {
                nonfinite = Some((value, row, active_class));
                break;
            }
        }
        if nonfinite.is_some() {
            break;
        }
    }
    nonfinite.map(|(value, row_index, active_class_index)| {
        EstimationError::MultinomialSeparationDetected {
            iteration: inner_cycles.max(outer_iterations),
            max_abs_eta: value.abs(),
            active_class_index,
            row_index,
        }
    })
}

/// Separation EVIDENCE gate for the conditional Firth/Jeffreys engagement on
/// the formula REML path (#715 / #753).
///
/// The structural mathematics (#715 issue thread): for any coefficient
/// direction `v` with `S v = 0` (a penalty-null direction — intercept, a
/// smooth's polynomial null component, an unpenalized parametric term), the
/// penalized joint Hessian satisfies `(H + S_λ) v = H v` for EVERY smoothing
/// parameter ρ. When the data (quasi-)separate, the softmax Fisher weight
/// `W = diag(p) − p pᵀ → 0` on the saturated rows, so `H v = JᵀWJ v → 0` along
/// the penalty-null directions those rows support: `(H + S_λ) v ≈ 0` for every
/// ρ — NO λ can repair it, the inner Newton can never certify a KKT point
/// there, and every outer REML startup seed is rejected (the penguins
/// real-data arm). The only principled cure is a PROPER prior on that
/// quotient-null subspace — the Jeffreys/Firth term `Φ = ½ log|ZᵀHZ|`, whose
/// Gauss–Newton curvature supplies the missing `O(1)` bound.
///
/// But the Firth prior is not free on interior data: unconditionally armed, it
/// shrinks fitted class probabilities toward the uniform simplex `1/K`
/// (an `O(1/n)` pull that the synthetic match-or-beat arm of #715 measured as
/// a real truth-RMSE loss vs the unbiased criterion). So the formula path
/// engages it ONLY on separation evidence, mirroring the #753 "diagnose, then
/// arm" split:
///
/// * a NON-FINITE logit — the inner linear algebra blew up along an unbounded
///   direction.
///
/// Returns `Some(description)` naming the witnessing logit when evidence is
/// found, `None` for a finite fit (which is then accepted as-is, with zero
/// Firth bias). A FAILED unbiased solve (`Err` from the rho-prior driver, e.g.
/// "no startup seed passed") is the second evidence form and is handled
/// directly at the call site in [`fit_penalized_multinomial_formula`].
fn multinomial_formula_separation_evidence(block_states: &[ParameterBlockState]) -> Option<String> {
    for (active_class, state) in block_states.iter().enumerate() {
        for (row, &value) in state.eta.iter().enumerate() {
            if !value.is_finite() {
                return Some(format!(
                    "non-finite logit eta[row {row}, active class {active_class}] = {value}"
                ));
            }
        }
    }
    None
}

/// Certify (quasi-)separation at a converged multinomial mode from the curvature
/// the fit ACTUALLY has — the exact Fisher information PLUS the selected joint
/// penalty — on the fit's certified identifiable tangent span.
///
/// Finiteness is not an identification certificate: a tiny smoothing floor can
/// keep every logit finite while the likelihood contributes less than one
/// observation-equivalent of curvature along a separating direction. The
/// Jeffreys objective already owns the canonical absolute/relative conditioning
/// gate for precisely that geometry. Preparing its plan here makes the
/// conditional-refit decision use the same reduced spectrum, smooth gate, and
/// coefficient gauge as the term that will bound the refit. Passing the fit's
/// saved gauge is essential: an aliased raw column is not separation evidence,
/// because it is absent from the active statistical model.
///
/// # Why `H + S_λ` and not `H` (#2612)
///
/// The gate's absolute arm saturates at `λ_min < 1`, i.e. when the
/// worst-determined direction holds less than **one observation-equivalent** of
/// curvature, and its own derivation says why that is the right scale: such a
/// direction "is, by construction, not identified by the data and is the regime
/// Firth exists to stabilise". It also states the premise that makes it
/// conservative — "it never fires on a genuinely well-conditioned large-`n` fit,
/// whose `λ_min = O(n) ≫ 1`".
///
/// (The predicate this call site consults is `JointJeffreysPlan::is_active`,
/// which is `gate_weight != 0`, and the weight is a C¹ ramp reaching exactly
/// zero only at `CONDITIONING_GATE_ABSOLUTE_CLEAR = 16`. So the arming boundary
/// is sixteen observation-equivalents, not one — measured: an `n = 3000, k = 5`
/// fit at `λ_min = 1.989` still armed, at weight `≈ 0.988`. That ramp is a
/// continuity device for an always-on term — a binary gate makes `Φ(ρ)` jump,
/// which is the #787 regression — so it stays; what changes is which matrix it
/// is asked about.)
///
/// That premise is false for **every penalized smooth basis**, and this call site
/// used to hand the gate the bare Fisher information `H`. A `k`-dimensional
/// spline basis has high-frequency directions the data barely resolve — that is
/// the entire reason they are penalized — so `λ_min(H)` sits well below one
/// observation-equivalent on ordinary, well-behaved, nowhere-separating data.
/// Measured on labels DRAWN from a smooth softmax truth (`y ~ s(x1,k=6) +
/// s(x2,k=6)`, `n = 600`, every class keeping appreciable probability
/// everywhere):
///
/// ```text
///   lambda_min = 4.051e-1   lambda_max = 1.575e2   ratio = 2.572e-3
///   Jeffreys gate weight = 1   =>  "separation evidence"  =>  Firth/Jeffreys refit
/// ```
///
/// The relative arm is nowhere near firing (`2.6e-3` against a `1e-6` clear
/// knot); the verdict is the absolute arm reading a *penalized* direction as if
/// nothing were holding it. So the "#715 arm ONLY on separation evidence" design
/// was unconditional in practice on any multinomial GAM carrying a smooth.
///
/// The distinction the gate has to make is exactly the one #715 derives: a
/// direction `v` is beyond `λ`'s reach only when `S v = 0`, because
/// `(H + S_λ)v = Hv + λSv`. Where `Sv ≠ 0` the smoothing parameter supplies the
/// missing curvature and the direction is identified — by the prior the model
/// already has. Reading `H` alone cannot tell those apart; reading the penalized
/// curvature `H + S_λ` at the selected `λ` is the same question asked of the
/// objective that was actually optimized, and its units are unchanged (the
/// Frobenius-normalized `S` makes `λS` directly comparable to data Fisher
/// information — see [`MULTINOMIAL_FORMULA_FISHER_INFO_PER_OBS`]).
///
/// The unpenalized spectrum is reported alongside the deciding one whenever the
/// certificate fires, because "the data do not determine this direction" and
/// "and no `λ` repairs it" are two different statements and the verdict rests on
/// the second. That costs one extra reduced eigendecomposition, paid only on the
/// branch that arms.
///
/// # And the SUBSPACE, not only the verdict (#2612)
///
/// Reading `H + S_λ` fixed which matrix the verdict is taken on. It did not fix
/// which directions the verdict is taken *over*, and that is the second half of
/// the same sentence: `(H + S_λ)v = Hv + λSv`, so a direction is beyond every
/// `λ`'s reach **exactly when `S_λ v = 0`**. Where `S_λ v ≠ 0` the model already
/// carries a proper prior on `v`; the posterior there is proper, and
/// [`crate::multinomial_predictive`] integrates it EXACTLY — the published
/// probability is a ratio of normalising constants with a per-row measured error,
/// not a Gaussian approximation — so a diffuse penalized direction already shows
/// up in the published probability as the width it is. Arming a second, much
/// stronger prior there is not stabilisation; it is a different model.
///
/// That distinction is not cosmetic, because the term this certificate arms does
/// not act only on the direction that armed it. `jeffreys_antiderivative`
/// saturates at `Λ = CONDITIONING_GATE_ABSOLUTE_CLEAR = 16` observation-
/// equivalents: below `Λ` a direction earns the full `1/λ` prior push, above it
/// essentially none. The full-span choice was justified by "the Jeffreys score is
/// `O(1)` against the data's `O(n)` Fisher information, so on a data-identified
/// direction its only effect is the `O(1/n)` Firth bias correction". **On a
/// quasi-separated multinomial the data's information is not `O(n)` in ANY
/// direction**: the softmax Fisher weight `W = diag(p) − p pᵀ` collapses to
/// `≈ 0.005` per row on a confident fit, so measured at the penguins witness's
/// certified unbiased mode,
///
/// ```text
///   likelihood alone:  lambda_min = -8.8e-19   lambda_max =    1.4423
///   H + S_lambda:      lambda_min =  1.92e-4   lambda_max = 2298.5
/// ```
///
/// — `λ_max(H) = 1.44` over a **74-dimensional** span at `n = 228`, i.e. every
/// direction of the basis sits inside the window where the prior acts at full
/// strength, while the fit's own penalty already bounds most of them up to
/// `2298`. The armed fit then publishes mean argmax probability `0.828` against
/// held-out accuracy `0.965`: a 13.7-point calibration deficit, in the MODE
/// (plug-in `0.20755` against posterior-mean `0.20917`), which is the
/// under-confidence #2612 is named for.
///
/// So the certificate is taken on the subspace no `λ` reaches. With NO penalised
/// component that subspace is the whole identifiable span and this is byte-for-
/// byte the previous decision — which is why a quasi-separated design carrying no
/// penalty still arms, and must. `ker(S_λ)` is measured by the same relative rule
/// [`crate::multinomial_reml::measured_penalty_rank`] reports as a count, so the
/// dimension and the basis can never disagree.
///
/// REJECTED: handing the Jeffreys TERM `H + S_λ` instead of `H` (the honest
/// completion, and the right long-run answer) — the term's information would then
/// depend explicitly on `ρ`, and the outer hypergradient carries no explicit-`ρ`
/// channel for it, so the analytic gradient would silently stop matching its own
/// value; that is a larger change than this issue can verify. Widening the gate's
/// knots (they are derived, and they are not what is wrong). Reading the
/// deficient subspace of `H + S_λ` itself (it moves with `β` and `ρ`, so the
/// Jeffreys derivative tower would no longer be differentiating a fixed span).
fn multinomial_formula_penalized_separation_evidence(
    family: &MultinomialFamily,
    specs: &[ParameterBlockSpec],
    block_states: &[ParameterBlockState],
    identifiable_span: ArrayView2<'_, f64>,
    joint_specs: &[gam_problem::JointPenaltySpec],
    n_penalty_components: usize,
    joint_log_lambdas: Option<&Array1<f64>>,
) -> Result<Option<MultinomialSeparationCertificate>, String> {
    if let Some(evidence) = multinomial_formula_separation_evidence(block_states) {
        // A saturated or non-finite mode: there is no certified curvature to
        // measure a span from, so the term keeps its derived `ker(S_lambda)`
        // span and only the verdict travels.
        return Ok(Some(MultinomialSeparationCertificate {
            evidence,
            measured_span: None,
        }));
    }
    let information = family
        .joint_jeffreys_information_with_specs(block_states, specs)?
        .ok_or_else(|| {
            "multinomial separation certificate requires exact joint Fisher information".to_string()
        })?;
    let coefficient_dim = information.nrows();
    if information.ncols() != coefficient_dim {
        return Err(format!(
            "multinomial separation certificate received non-square Fisher information {}x{}",
            information.nrows(),
            information.ncols()
        ));
    }
    // The curvature the certified mode actually sits in. `multinomial_joint_
    // penalty_operator` is the fit's ONE assembly of `S_λ` — the same matrix the
    // influence reconstruction and the published payload read — so the arming
    // decision and the published penalty cannot describe different priors.
    let s_lambda = multinomial_joint_penalty_operator(
        joint_specs,
        joint_log_lambdas,
        n_penalty_components,
        coefficient_dim,
    )
    .map_err(|error| {
        format!(
            "multinomial separation certificate could not assemble the selected joint \
             penalty: {error}"
        )
    })?;
    let penalized = &information + &s_lambda;
    // The subspace no `λ` reaches. `S_λ` is PSD, so `ker(S_λ)` is exactly the
    // eigenvectors at (relative) zero, classified by the same rule
    // `measured_penalty_rank` reports as a count. With no penalised component
    // `S_λ` is the zero operator and this is the whole identifiable span, which
    // is what makes the unpenalised quasi-separated design's verdict unchanged.
    let reduced_penalty = identifiable_span.t().dot(&s_lambda.dot(&identifiable_span));
    let unreached =
        crate::multinomial_reml::measured_penalty_nullspace(&reduced_penalty).map_err(|error| {
            format!("multinomial separation certificate could not measure ker(S_lambda): {error}")
        })?;
    log::debug!(
        "multinomial separation certificate: {}/{} identifiable direction(s) are unreached by \
         any smoothing parameter (S_lambda v = 0)",
        unreached.ncols(),
        reduced_penalty.nrows(),
    );
    // Every direction is penalised: the model's own prior is proper everywhere,
    // and whatever width is left belongs to the posterior the predictive
    // integrates exactly.
    if unreached.ncols() == 0 {
        return Ok(None);
    }
    let unreached_span = identifiable_span.dot(&unreached);
    let plan = gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan::diagnose(
        penalized.view(),
        unreached_span.view(),
    )?;
    // The DECISION, not the contribution: `is_under_identified` is the gate's
    // derived predicate at one observation-equivalent, while `is_active` is
    // `weight != 0` and therefore boundaries on the ramp's far knot at sixteen.
    // Measured: the synthetic softmax-drawn fixture lands at
    // `λ_min(H + S_λ) = 5.508` — five and a half observations' worth of
    // curvature in the worst direction, comfortably identified by the
    // constant's own derivation — and `is_active` still says yes, at weight
    // `0.783`, because the ramp has not finished tapering. Choosing an
    // estimand on the support of a smoothing device is the same category error
    // as choosing one on a cost cap.
    let (unreached_min, unreached_max) = plan.information_extrema();
    log::debug!(
        "multinomial separation certificate: on the unreached subspace H+S_lambda lies in \
         [{unreached_min:e}, {unreached_max:e}], gate weight {:e}, under_identified={}, \
         singular={}",
        plan.conditioning_gate_weight(),
        plan.is_under_identified(),
        plan.reduced_information_is_singular(),
    );
    // UNDER-IDENTIFIED, not merely singular (#2612). "Improper" is the
    // mathematically minimal reason to add a prior, and it was measured here and
    // rejected: with the certificate keyed on singularity instead, penguins
    // disarms and produces a beautiful MODE — held-out plug-in log-loss 0.02481
    // against nnet::multinom's 0.09494, calibration gap +0.010, in 4.0 s — and
    // then cannot publish a probability at all, because
    // `predict_multinomial_formula` is the posterior MEAN and that posterior is
    // not describable:
    //
    // ```text
    //   penguins stride-3: row 24 predictive mass 0.944  (defect 5.6e-2)
    //   penguins stride-4: row 20 predictive mass 0.517  (defect 4.8e-1)
    //   banded n_train=360, 720: augmented mode did not converge in 100 Newton
    //                            iterations
    // ```
    //
    // A posterior that is proper only because a direction carries 2.9e-3
    // observation-equivalents is proper in name: the mode exists, and nothing
    // else about it does. The mass-defect identity refuses rather than lying,
    // which is the right behaviour and also the proof — the estimand this path
    // publishes cannot be computed there. So the criterion stays the gate's own
    // derived one, at ONE observation-equivalent, and what #2612 changes is
    // WHERE it is asked (the directions no lambda reaches) and where the term it
    // arms is allowed to act (the same subspace).
    if !plan.is_under_identified() {
        return Ok(None);
    }
    let (lambda_min, lambda_max) = plan.information_extrema();
    let relative = if lambda_max > 0.0 {
        lambda_min / lambda_max
    } else {
        f64::NEG_INFINITY
    };
    // Both wider readings, so the refusal shows what it did NOT decide on: the
    // whole penalized span (which the model's own prior bounds) and the
    // likelihood alone (which is not the curvature the fit has).
    let whole_penalized = gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan::diagnose(
        penalized.view(),
        identifiable_span,
    )?;
    let (span_min, span_max) = whole_penalized.information_extrema();
    let unpenalized = gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan::diagnose(
        information.view(),
        identifiable_span,
    )?;
    let (data_min, data_max) = unpenalized.information_extrema();
    // ── The verdict has fired. WHERE the prior belongs is a second question ──
    //
    // The two are not the same question and this lane measured what happens when
    // one object answers both.
    //
    // **The verdict** — *is there evidence this model needs a proper prior?* — is
    // a statement about the model's STRUCTURE: a direction no smoothing parameter
    // can ever reach, which the data does not determine either. That is
    // `ker(S_λ)` and the gate's predicate on it, exactly as above, and it is what
    // keeps a fit on non-separating data byte-unchanged (arm 1) and a genuinely
    // separated design armed (arm 2).
    //
    // **The span** — *where does that prior belong?* — is a statement about the
    // fit's ARITHMETIC at the smoothing it selected. Measured at the penguins
    // stride-4 unbiased mode (#2612), while the formula path still carried a λ
    // floor:
    //
    // ```text
    //   ker(S_lambda):            2 of 74 directions, lambda_min(H+S_lambda) = 1.9e-3
    //   whole identifiable span:                      lambda_min(H+S_lambda) = 5.1e-5
    // ```
    //
    // The worst-bounded direction — five orders below one observation-equivalent
    // — is NOT in the kernel. It is a `range(S)` direction whose selected λ railed
    // at the floor the formula path then carried (8e-4 pseudo-observations; the
    // floor and its constant were deleted in 14e1ce6d8), so the
    // claim that backs the kernel ("on `range(S)` the model already carries a
    // proper prior") is true in name and false in magnitude. Left unarmed the
    // coefficient runs to `|η|∞ ≈ 45` and the posterior-mean predictive refuses to
    // publish. Arming the measured set instead takes the same fixture to
    // `acc = 0.9767`, `log-loss 0.07420` and a publishable posterior.
    //
    // Trying to make ONE object answer both was measured and rejected: at every
    // scale of the metric below, either `genuine_separation_still_arms_the_prior`
    // disarmed (the verdict got stricter) or
    // `a_quasi_separated_smooth_fit_is_calibrated` broke at `-0.0525` against a
    // `0.05` bar (the span got wider). Threading that needle by choosing the
    // scale is choosing an estimand on a curve, which is the objection #2615
    // raised against choosing `EFFECTIVE_DF_FLOOR_RELATIVE_FRACTION`.
    //
    // The span is measured in the CLR METRIC, not in the raw ALR coordinates.
    // Relabelling classes acts on θ by a non-orthogonal contrast change, so a
    // threshold on the raw spectrum selects a different PHYSICAL subspace for each
    // choice of reference class; a kernel is congruence-invariant and never had
    // that problem. Measured cost of taking it raw, on
    // `multinomial_fit_is_invariant_to_reference_class_1587`: predicted-probability
    // drift `4.093e-3` across three labelings of one dataset against a `1e-3` bar,
    // with refit noise exactly `0`.
    let coefficient_metric = crate::multinomial_reml::centered_class_coefficient_metric(
        family.active_classes(),
        family.total_classes,
        family.design.ncols(),
    );
    let reduced_penalized = identifiable_span
        .t()
        .dot(&penalized.dot(&identifiable_span));
    let reduced_metric = identifiable_span
        .t()
        .dot(&coefficient_metric.dot(&identifiable_span));
    let measured =
        crate::multinomial_reml::under_identified_subspace(&reduced_penalized, &reduced_metric)
            .map_err(|error| {
                format!(
                    "multinomial separation certificate could not measure the under-identified \
                     subspace of H+S_lambda: {error}"
                )
            })?;
    log::debug!(
        "multinomial separation certificate: the armed term acts on {}/{} identifiable \
         direction(s) holding under one observation-equivalent of curvature in H+S_lambda at \
         the certified mode, of which {} are unreached by any smoothing parameter",
        measured.ncols(),
        reduced_penalized.nrows(),
        unreached.ncols(),
    );
    // A measured span that came out EMPTY leaves the derived `ker(S_λ)` route in
    // place rather than disarming a term the verdict just armed: the verdict is
    // the decision, and a span this measurement cannot produce is a reason to
    // fall back, not to overrule it.
    let measured_span = if measured.ncols() == 0 {
        None
    } else {
        Some(std::sync::Arc::new(identifiable_span.dot(&measured)))
    };
    Ok(Some(MultinomialSeparationCertificate {
        evidence: format!(
            "no smoothing parameter reaches {}/{} identifiable direction(s), and on that \
             subspace the penalized curvature H+S_lambda is under-identified at the certified \
             mode: lambda_min={lambda_min:e}, lambda_max={lambda_max:e}, \
             lambda_min/lambda_max={relative:e}, Jeffreys gate weight={:e}; the armed term acts \
             on the {} direction(s) the model fails to bound at the selected lambda \
             (whole identifiable span: H+S_lambda in [{span_min:e}, {span_max:e}], likelihood \
             alone in [{data_min:e}, {data_max:e}])",
            unreached.ncols(),
            reduced_penalty.nrows(),
            plan.conditioning_gate_weight(),
            measured.ncols(),
        ),
        measured_span,
    }))
}

/// The separation certificate's two answers (#2612): whether the Jeffreys/Firth
/// prior is armed, and — separately — where it acts.
#[derive(Debug, Clone)]
pub(crate) struct MultinomialSeparationCertificate {
    /// Human-readable evidence, carried to the payload as
    /// `MultinomialSavedModel::separation_evidence`.
    pub(crate) evidence: String,
    /// Orthonormal basis, in raw joint coefficient order, of the directions the
    /// model fails to bound at the smoothing it selected — the span the armed
    /// term acts on. `None` when there is none to measure (a saturated or
    /// non-finite solve) or when the measurement came out empty, in which case
    /// the term keeps its derived `ker(S_lambda)` span.
    pub(crate) measured_span: Option<std::sync::Arc<Array2<f64>>>,
}

impl MultinomialSeparationCertificate {
    pub(crate) fn as_str(&self) -> &str {
        &self.evidence
    }
}

impl std::fmt::Display for MultinomialSeparationCertificate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

// ---------------------------------------------------------------------------
// Formula-driven multinomial pipeline
// ---------------------------------------------------------------------------
//
// Slice A of the multinomial integration: a single public entry that takes
// a parsed `EncodedDataset`, a Wilkinson-style formula, and a uniform initial
// smoothing parameter, then runs the full
//
//     parse → termspec → design (X, S blocks) → one-hot Y → REML λ-selection
//
// pipeline. `fit_penalized_multinomial_formula` drives the outer REML/LAML
// loop (via the custom-family path) to select an independent λ per (class,
// term); `init_lambda` (default 1.0) is only the warm-start seed for every
// block. The reference class is the last level of the categorical response
// column as recorded in the dataset schema.

/// Saved-model payload for a multinomial fit driven by a Wilkinson formula.
///
/// This is what the FFI returns to Python. It carries everything the Python
/// `MultinomialModel.predict` path needs to evaluate `softmax(X_new · β)` on
/// fresh data using the *training* basis / penalty structure (no refit on
/// predict, no re-derivation of class levels).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultinomialSavedModel {
    /// The fitted formula, with an automatic `.` term written out.
    pub formula: String,
    /// Where the fitted model differs from the literal request.
    #[serde(default)]
    pub inference_notes: Vec<String>,
    /// Names of the *training* response levels in canonical order. The last
    /// entry is the reference class (η = 0); the first `K - 1` carry the
    /// active linear-predictor blocks. Class permutations are forbidden:
    /// this list is fixed at fit time and predictions emit columns in the
    /// same order.
    pub class_levels: Vec<String>,
    /// Index of the reference class within `class_levels` — currently always
    /// `class_levels.len() - 1`, exposed as a field so future "user-pinned
    /// reference" gauges (e.g. `family='multinomial', reference='setosa'`)
    /// can land without changing the on-disk shape.
    pub reference_class_index: usize,
    /// Resolved term-collection spec used to build `X` at fit time. Replayed
    /// on predict via [`gam_terms::smooth::build_term_collection_design`].
    pub resolved_termspec: TermCollectionSpec,
    /// Active-class coefficient block, shape `(P, K-1)`. Column `a` is the
    /// coefficient vector for class `class_levels[a]`. Stored flat in
    /// row-major order to keep the serde payload self-describing.
    pub coefficients_flat: Vec<f64>,
    /// `P` — coefficient count per active class. Matches the column count of
    /// the design matrix the saved `resolved_termspec` produces.
    pub p_per_class: usize,
    /// Number of active classes (`K - 1`).
    pub n_active_classes: usize,
    /// The training table's columns, in dataset-column order. The term spec refers
    /// to a column by its index here and to a factor level by its code here, and a
    /// new table numbers both in its own way.
    pub training_schema: DataSchema,
    /// Container type of the training table. `"unknown"` is the explicit value
    /// for Rust/CLI callers without a typed table container; the field is always
    /// present so persistence never invents presentation state while loading.
    pub training_table_kind: String,
    /// REML/LAML-selected smoothing parameters, one per `(active class, smooth
    /// term)`, flattened in block-major order: all of class 0's per-term λ,
    /// then class 1's, and so on. Per-term penalties (#561) mean each active
    /// class block selects an *independent* λ for every smooth term, so this
    /// vector has length `Σ_a (#terms in class a)` = `(K − 1) · #terms`. Use
    /// [`MultinomialSavedModel::lambdas_per_block`] to segment it by class. An
    /// unpenalized model (no smooth terms) yields an empty vector.
    pub lambdas: Vec<f64>,
    /// Number of smoothing parameters (smooth terms) in each active class
    /// block, parallel to `class_levels[0..K-1]`. Segments the flat `lambdas`
    /// vector: class `a`'s λ are `lambdas[Σ_{b<a} lambdas_per_block[b] ..][..
    /// lambdas_per_block[a]]`. Every entry is identical in the shared-design
    /// architecture (all classes share the same term structure), but it is
    /// stored explicitly so consumers never have to assume that.
    pub lambdas_per_block: Vec<usize>,
    /// Newton iterations executed; recorded for the summary report.
    pub iterations: usize,
    /// The separation evidence that armed the Jeffreys/Firth proper prior on
    /// this fit, or `None` when the unbiased penalized-REML criterion was
    /// accepted with the prior disarmed (#2612).
    ///
    /// The two branches publish **different estimands**. Disarmed, the
    /// coefficients are the exact penalized-REML mode with zero Firth bias;
    /// armed, they are the mode of that objective plus the proper prior
    /// `Φ = ½ log|ZᵀHZ|`, which pulls fitted class probabilities toward the
    /// uniform simplex `1/K` by an `O(1/n)` amount that #715 measured as a real
    /// truth-RMSE cost on interior data. A consumer scoring calibration, a
    /// reader comparing two fits, and the CLI summary all need to know which
    /// objective produced the numbers in front of them, and until #2612 the
    /// decision existed only in a `log::debug!` line the caller never sees.
    ///
    /// The string is the certificate itself, not a flag: a verdict that carries
    /// the spectrum it was taken on can be checked, and one that carries only a
    /// boolean cannot.
    #[serde(default)]
    pub separation_evidence: Option<String>,
    /// Penalized negative log-likelihood at the returned `β̂`.
    pub penalized_neg_log_likelihood: f64,
    /// Unpenalized deviance `−2 log L(β̂)`.
    pub deviance: f64,
    /// Per-active-class effective degrees of freedom (hat-matrix trace),
    /// length `K - 1`. Populated when the REML driver reports an
    /// inference block; falls back to `None` for the legacy fixed-λ path.
    #[serde(default)]
    pub edf_per_class: Option<Vec<f64>>,
    /// Per-PENALTY effective degrees of freedom, one entry per smoothing
    /// parameter (length `== lambdas.len()`), aligned block-major with the flat
    /// [`Self::lambdas`] / [`Self::lambdas_per_block`] layout. Each entry is the
    /// penalty-block trace EDF `rank(S_k) − λ_k·tr(H⁻¹ S_k)`, clamped to
    /// `[0, rank(S_k)]`. This is the per-(class, term, penalty) resolution that
    /// the per-class [`Self::edf_per_class`] SUM deliberately hides: only the
    /// per-penalty vector reveals whether an individual smooth collapsed onto its
    /// polynomial null space (its wiggliness λ driven to the λ-cap), which a
    /// per-class total cannot show. Populated whenever the REML driver reports an
    /// inference block; `None` on the legacy fixed-λ path or when the trace
    /// channel is mis-shaped. Unlike `edf_per_class`, the entries do NOT sum to
    /// the model EDF when several penalties share one coefficient range (a
    /// double-penalty smooth has `Σ_k rank(S_k) > p_per_class`).
    #[serde(default)]
    pub edf_per_penalty: Option<Vec<f64>>,
    /// Joint posterior coefficient covariance `H⁻¹` (#1101), block-ordered to
    /// match the stacked active-class coefficient vector `β = [β_0; …; β_{K-2}]`
    /// (class `a`'s `P` coefficients occupy rows/cols `a·P .. (a+1)·P`). This is
    /// the Laplace covariance the REML driver already computes from the factored
    /// penalized Hessian; storing it makes posterior-mean prediction and its
    /// integrated uncertainty well-defined. Flattened row-major over the
    /// `(P·M)×(P·M)` matrix. This is required by the versioned persistence
    /// schema: a payload without covariance is not a usable multinomial model.
    pub coefficient_covariance_flat: Vec<f64>,
    /// The first-order smoothing-parameter-uncertainty correction
    /// `C = J·Var(ρ̂)·Jᵀ` (#2346), in the SAME raw units and block order as
    /// [`Self::coefficient_covariance_flat`], flattened row-major over the
    /// `(P·M)×(P·M)` matrix.
    ///
    /// `Self::coefficient_covariance_flat` is `V_cond = Var(β | λ̂)`: it answers
    /// "how wide is the posterior once the smoothing parameters are known
    /// exactly", and λ̂ is an estimate, not a known. Every other family in this
    /// library publishes the pair — `InferenceCovarianceMode::{Conditional,
    /// SmoothingCorrected}` in `gam-predict`, `beta_covariance` /
    /// `beta_covariance_corrected` on `FitInference` — and the multinomial is
    /// the one that never got it, so its bands were conditional-only
    /// (gam#2612, and the #1871 defect one family over).
    ///
    /// `C` is stored rather than `V_c = V_cond + C` deliberately: the sum is
    /// recoverable exactly by addition (`Self::coefficient_covariance` plus
    /// `Self::smoothing_correction`) while the difference is not
    /// — subtracting two nearly-equal covariances would lose every digit of a
    /// correction that is small relative to `V_cond`, which is the regime this
    /// matrix is most often in.
    ///
    /// `None` is a TYPED ABSENCE, never a silent substitution: the outer solve
    /// retained no ρ curvature, or every ρ coordinate is railed and so has no
    /// finite variance to propagate (#2337 Thm 2.3).
    #[serde(default)]
    pub smoothing_correction_flat: Option<Vec<f64>>,
    /// The terminal posterior precision the fit certified at `β̂`, in the same raw
    /// units and block order as [`Self::coefficient_covariance_flat`], flattened
    /// row-major over the `(P·M)×(P·M)` matrix. It is present exactly when
    /// [`Self::separation_evidence`] armed the Jeffreys/Firth prior, and there it
    /// is `H + S_λ + H_Φ + completion`, the matrix `compute_joint_posterior`
    /// assembled and then inverted into the covariance.
    ///
    /// The posterior-mean predictive reads the fitted prior's curvature out of this
    /// matrix. It used to recover the matrix as the inverse of the saved covariance
    /// instead, which is a second numerical route to one quantity (#1082). That
    /// inversion's error grows with the covariance's condition number, which the
    /// selected λ sets (up to 4.9e10 on the penguins real-data fit, pool job
    /// 580128), and the predictive subtracts the likelihood curvature `XᵀWX` from it.
    #[serde(default)]
    pub terminal_precision_flat: Option<Vec<f64>>,
    /// Joint coefficient-space influence matrix `F = H⁻¹ X'WX` (#1101),
    /// block-ordered identically to [`Self::coefficient_covariance_flat`].
    /// Its per-term diagonal block trace is the term's effective degrees of
    /// freedom and its `tr(F_jj)²/tr(F_jj²)` the Wood reference d.f., feeding
    /// the rank-truncated Wald smooth-term test in `summary()`. Flattened
    /// row-major over the `(P·M)×(P·M)` matrix. `None` when unavailable.
    #[serde(default)]
    pub coefficient_influence_flat: Option<Vec<f64>>,
    /// Per-smooth-term coefficient column range within the `P`-wide class
    /// block and the term's structural penalties (#1101, #3569). Parallel to
    /// the smooth terms the design produced; replicated across classes by the
    /// shared-design architecture. Drives the score-test smooth-term table of
    /// [`Self::smooth_significance`]. Empty for a wholly parametric (no-smooth)
    /// model.
    #[serde(default)]
    pub smooth_term_spans: Vec<MultinomialSmoothTermSpan>,
    /// Training design in the RAW basis, flattened row-major over `(n, P)`.
    ///
    /// # Why a saved multinomial model carries its own rows (#2612)
    ///
    /// The published prediction is the posterior MEAN probability
    /// `E[softmax(x'β)]`, and a Laplace summary — `β̂` plus
    /// [`Self::coefficient_covariance_flat`] — cannot produce it. That summary
    /// IS the quadratic model of the log-posterior, and the quadratic model is
    /// exactly what fails: integrating `softmax` against `N(β̂, H⁻¹)` keeps the
    /// curvature half of the `O(n⁻¹)` correction to a posterior mean and drops
    /// the skewness half, which on a (quasi-)separated fit is neither small nor
    /// the same sign. Computing the estimand honestly means evaluating the
    /// posterior away from the mode, which means the likelihood, which means the
    /// rows. See [`crate::multinomial_predictive`].
    ///
    /// This is the same choice `mgcv` makes when it stores the model frame with
    /// the fitted object, and it is required rather than optional: a payload
    /// without it cannot answer the question `predict` is asked.
    pub training_design_flat: Vec<f64>,
    /// Number of training rows `n`; segments [`Self::training_design_flat`].
    pub training_rows: usize,
    /// Training class index per row, values in `0..K`, aligned to
    /// [`Self::class_levels`].
    pub training_class_index: Vec<u32>,
    /// Training row weights, length `n`.
    pub training_weights: Vec<f64>,
    /// The joint penalty `S_λ` at the selected smoothing parameters, flattened
    /// row-major over `(P·M, P·M)` in the same stacked class-major order as
    /// [`Self::coefficient_covariance_flat`].
    ///
    /// Stored rather than rebuilt because the coupled `Σ_t λ_t (M ⊗ S_t)`
    /// carrier (#1587) is assembled from the family's equivariant specs, which
    /// the saved payload does not otherwise carry — and because reconstructing
    /// it as `Σ⁻¹(I − F)` would put an inverse of the very matrix whose
    /// conditioning is the problem on the prediction path.
    pub joint_penalty_flat: Vec<f64>,
    /// One descriptive label per *penalty component* within a single active-class
    /// block, parallel to that block's λ slice (i.e. length
    /// `lambdas_per_block[0]`). The Marra–Wood double penalty (and tensor /
    /// operator smooths) emit **more than one** penalty component — hence more
    /// than one λ — per smooth term, so this is NOT 1:1 with
    /// [`Self::smooth_term_spans`]: a single `s(x)` term contributes a primary
    /// wiggliness λ labelled `s(x)` and a null-space shrinkage λ labelled
    /// `s(x) [null space]`. The summary renderer pairs `lambdas` with these
    /// labels component-for-component so no λ is ever dropped (#1544). Built from
    /// the per-component term name + penalty role at fit time; empty only for a
    /// wholly parametric model.
    pub lambda_labels: Vec<String>,
}

/// One smooth term's coefficient span within a class block, its structural
/// penalties and a display label (#1101). The score test of
/// [`MultinomialSavedModel::smooth_significance`] tests active class `a`'s
/// copy of the term at `a·P + col_start .. a·P + col_end`, and all classes'
/// copies together for the joint row (#3569).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultinomialSmoothTermSpan {
    /// Human-readable term label (the smooth's formula token), for the table.
    pub label: String,
    /// Start column of the term within the per-class `P`-wide coefficient block.
    pub col_start: usize,
    /// End column (exclusive) of the term within the per-class block.
    pub col_end: usize,
    /// The term's structural penalties `S_l`, one per penalty component the
    /// design placed on exactly this span, each `w × w` row-major with
    /// `w = col_end − col_start`, at the scale the basis built them. They are
    /// the variance-component directions the score test refers the term's
    /// score to; the fitted `λ` are not part of them.
    pub structural_penalties: Vec<Vec<f64>>,
}

impl MultinomialSmoothTermSpan {
    fn width(&self) -> usize {
        self.col_end - self.col_start
    }

    /// [`Self::structural_penalties`] as `w × w` matrices.
    fn structural_penalty_matrices(&self) -> Result<Vec<Array2<f64>>, EstimationError> {
        let width = self.width();
        self.structural_penalties
            .iter()
            .map(|flat| {
                Array2::from_shape_vec((width, width), flat.clone()).map_err(|error| {
                    EstimationError::InvalidInput(format!(
                        "multinomial smooth term {:?} structural penalty is not {width}x{width}: \
                         {error}",
                        self.label
                    ))
                })
            })
            .collect()
    }
}

/// Descriptive label for one penalty *component* (one λ) within a class block,
/// for the `summary()` per-class λ rollup (#1544). A smooth term can emit
/// several penalty components — the Marra–Wood double penalty splits `s(x)`
/// into a primary wiggliness penalty and a null-space shrinkage penalty, and
/// tensor / operator smooths emit a component per margin / differential
/// operator — each with its own independently-selected λ. The label is the
/// term name (from `PenaltyBlockInfo::termname`) plus a role suffix derived
/// from the penalty's [`PenaltySource`], so each λ in the summary names both
/// the term it smooths and the role it plays. `pen_idx` is the global penalty
/// index, used only as a last-resort fallback label.
fn penalty_component_label(info: Option<&PenaltyBlockInfo>, pen_idx: usize) -> String {
    use gam_terms::basis::PenaltySource;
    let term = info
        .and_then(|i| i.termname.clone())
        .unwrap_or_else(|| format!("s{pen_idx}"));
    let role = match info.map(|i| &i.penalty.source) {
        // The primary wiggliness penalty is the term's "main" λ; show the bare
        // term name so the common single-penalty case reads cleanly.
        Some(PenaltySource::Primary) | None => None,
        Some(PenaltySource::DoublePenaltyNullspace) => Some("null space".to_string()),
        Some(PenaltySource::OperatorMass) => Some("mass".to_string()),
        Some(PenaltySource::OperatorTension) => Some("tension".to_string()),
        Some(PenaltySource::OperatorStiffness) => Some("stiffness".to_string()),
        Some(PenaltySource::OperatorThirdOrder) => Some("third order".to_string()),
        Some(PenaltySource::OperatorRelevance { axis }) => Some(format!("axis {axis}")),
        Some(PenaltySource::TensorMarginal { dim, range_margins }) => {
            Some(if range_margins.is_empty() {
                format!("margin {dim}")
            } else {
                format!("margin {dim} x range {range_margins:?}")
            })
        }
        Some(PenaltySource::TensorSeparable { penalized_margins }) => {
            Some(format!("separable {penalized_margins:?}"))
        }
        Some(PenaltySource::TensorGlobalRidge) => Some("ridge".to_string()),
        Some(PenaltySource::Other(s)) => Some(s.clone()),
    };
    match role {
        Some(role) => format!("{term} [{role}]"),
        None => term,
    }
}

impl MultinomialSavedModel {
    pub fn validate(&self) -> Result<(), EstimationError> {
        if self.p_per_class == 0 || self.n_active_classes == 0 {
            crate::bail_invalid_estim!(
                "multinomial saved model dimensions must be nonzero, got P={} and K-1={}",
                self.p_per_class,
                self.n_active_classes,
            );
        }
        if self.class_levels.len() != self.n_active_classes + 1 {
            crate::bail_invalid_estim!(
                "multinomial saved model has {} class levels but K-1={}",
                self.class_levels.len(),
                self.n_active_classes,
            );
        }
        if self.reference_class_index != self.n_active_classes {
            crate::bail_invalid_estim!(
                "multinomial saved reference index {} does not equal the final class index {}",
                self.reference_class_index,
                self.n_active_classes,
            );
        }
        let d = self
            .p_per_class
            .checked_mul(self.n_active_classes)
            .ok_or_else(|| {
                EstimationError::InvalidInput(
                    "multinomial saved coefficient dimension overflowed usize".to_string(),
                )
            })?;
        if self.coefficients_flat.len() != d {
            crate::bail_invalid_estim!(
                "multinomial saved model has {} coefficient values, expected {d}",
                self.coefficients_flat.len(),
            );
        }
        if self.training_table_kind.trim().is_empty() {
            crate::bail_invalid_estim!(
                "multinomial saved model training_table_kind must be non-empty"
            );
        }
        if self.lambdas_per_block.len() != self.n_active_classes {
            crate::bail_invalid_estim!(
                "multinomial saved model has {} lambda blocks, expected {}",
                self.lambdas_per_block.len(),
                self.n_active_classes,
            );
        }
        let lambda_count = self
            .lambdas_per_block
            .iter()
            .try_fold(0usize, |total, &count| total.checked_add(count))
            .ok_or_else(|| {
                EstimationError::InvalidInput(
                    "multinomial saved lambda count overflowed usize".to_string(),
                )
            })?;
        if lambda_count != self.lambdas.len() {
            crate::bail_invalid_estim!(
                "multinomial saved model has {} lambdas but its blocks require {lambda_count}",
                self.lambdas.len(),
            );
        }
        if self
            .lambdas_per_block
            .iter()
            .any(|&count| count != self.lambda_labels.len())
        {
            crate::bail_invalid_estim!(
                "multinomial saved model has {} lambda labels but block sizes {:?}",
                self.lambda_labels.len(),
                self.lambdas_per_block,
            );
        }
        if self
            .lambda_labels
            .iter()
            .any(|label| label.trim().is_empty())
        {
            crate::bail_invalid_estim!("multinomial saved model lambda labels must be non-empty");
        }
        let covariance_len = d.checked_mul(d).ok_or_else(|| {
            EstimationError::InvalidInput(
                "multinomial saved covariance dimension overflowed usize".to_string(),
            )
        })?;
        if self.coefficient_covariance_flat.len() != covariance_len {
            crate::bail_invalid_estim!(
                "multinomial saved model has {} covariance values, expected {covariance_len}",
                self.coefficient_covariance_flat.len(),
            );
        }
        if let Some(correction) = self.smoothing_correction_flat.as_ref() {
            // A correction that is present but mis-shaped is worse than one that
            // is absent: absence is typed and the consumers fall back to the
            // conditional definition, while a wrong shape would silently pair a
            // ρ-uncertainty term with the wrong coefficients.
            if correction.len() != covariance_len {
                crate::bail_invalid_estim!(
                    "multinomial saved model has {} smoothing-correction values, expected \
                     {covariance_len}",
                    correction.len(),
                );
            }
        }
        if let Some(precision) = self.terminal_precision_flat.as_ref() {
            if self.separation_evidence.is_none() {
                crate::bail_invalid_estim!(
                    "multinomial saved model carries {} terminal-precision values but armed no \
                     proper prior, so no fitted prior curvature belongs to it",
                    precision.len(),
                );
            }
            if precision.len() != covariance_len {
                crate::bail_invalid_estim!(
                    "multinomial saved model has {} terminal-precision values, expected \
                     {covariance_len}",
                    precision.len(),
                );
            }
        } else if self.separation_evidence.is_some() {
            crate::bail_invalid_estim!(
                "multinomial saved model armed the Jeffreys/Firth prior but carries no terminal \
                 precision; the payload predates it and the model must be refitted"
            );
        }
        if let Some((index, value)) = self
            .coefficients_flat
            .iter()
            .chain(self.coefficient_covariance_flat.iter())
            .chain(self.smoothing_correction_flat.iter().flat_map(|c| c.iter()))
            .chain(self.terminal_precision_flat.iter().flat_map(|c| c.iter()))
            .copied()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            crate::bail_invalid_estim!(
                "multinomial saved numeric payload is non-finite at combined index {index}: {value}"
            );
        }
        // #2612: the training frame is what makes the published posterior mean
        // computable at all, so its shape is a contract, not a hint.
        let design_len = self
            .training_rows
            .checked_mul(self.p_per_class)
            .ok_or_else(|| {
                EstimationError::InvalidInput(
                    "multinomial saved training design size overflowed usize".to_string(),
                )
            })?;
        if self.training_design_flat.len() != design_len {
            crate::bail_invalid_estim!(
                "multinomial saved model has {} training design values, expected \
                 {design_len} = {} rows x {} columns",
                self.training_design_flat.len(),
                self.training_rows,
                self.p_per_class,
            );
        }
        if self.training_class_index.len() != self.training_rows
            || self.training_weights.len() != self.training_rows
        {
            crate::bail_invalid_estim!(
                "multinomial saved model has {} training rows, {} labels and {} weights",
                self.training_rows,
                self.training_class_index.len(),
                self.training_weights.len(),
            );
        }
        let n_classes = self.class_levels.len();
        if let Some(label) = self
            .training_class_index
            .iter()
            .find(|&&label| label as usize >= n_classes)
        {
            crate::bail_invalid_estim!(
                "multinomial saved training label {label} is outside 0..{n_classes}"
            );
        }
        if self.joint_penalty_flat.len() != covariance_len {
            crate::bail_invalid_estim!(
                "multinomial saved model has {} joint-penalty values, expected {covariance_len}",
                self.joint_penalty_flat.len(),
            );
        }
        if let Some((index, value)) = self
            .training_design_flat
            .iter()
            .chain(self.training_weights.iter())
            .chain(self.joint_penalty_flat.iter())
            .copied()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            crate::bail_invalid_estim!(
                "multinomial saved training payload is non-finite at combined index \
                 {index}: {value}"
            );
        }
        for span in &self.smooth_term_spans {
            if span.col_start >= span.col_end || span.col_end > self.p_per_class {
                crate::bail_invalid_estim!(
                    "multinomial smooth term {:?} spans columns {}..{} outside the {}-wide \
                     class block",
                    span.label,
                    span.col_start,
                    span.col_end,
                    self.p_per_class,
                );
            }
            let cells = span.width() * span.width();
            if span.structural_penalties.is_empty()
                || span.structural_penalties.iter().any(|penalty| {
                    penalty.len() != cells || penalty.iter().any(|value| !value.is_finite())
                })
            {
                crate::bail_invalid_estim!(
                    "multinomial smooth term {:?} must carry at least one finite {w}x{w} \
                     structural penalty",
                    span.label,
                    w = span.width(),
                );
            }
        }
        Ok(())
    }

    /// The training frame, penalty and terminal precision this model carries, as
    /// the borrowed view [`crate::multinomial_predictive`] consumes.
    pub(crate) fn predictive_model<'a>(
        &'a self,
        training_design: ndarray::ArrayView2<'a, f64>,
        training_weights: ndarray::ArrayView1<'a, f64>,
        joint_penalty: ndarray::ArrayView2<'a, f64>,
        terminal_precision: Option<ndarray::ArrayView2<'a, f64>>,
    ) -> crate::multinomial_predictive::MultinomialPredictiveModel<'a> {
        crate::multinomial_predictive::MultinomialPredictiveModel {
            training_design,
            training_class_index: &self.training_class_index,
            training_weights,
            joint_penalty,
            n_classes: self.class_levels.len(),
            terminal_precision,
        }
    }

    /// Training design as an `(n, P)` `ndarray`.
    pub fn training_design(&self) -> Result<Array2<f64>, EstimationError> {
        Array2::from_shape_vec(
            (self.training_rows, self.p_per_class),
            self.training_design_flat.clone(),
        )
        .map_err(|error| {
            EstimationError::InvalidInput(format!(
                "multinomial saved training design is inconsistent with n x P: {error}"
            ))
        })
    }

    /// Joint penalty `S_λ` as a `(P·M, P·M)` `ndarray`.
    pub fn joint_penalty(&self) -> Result<Array2<f64>, EstimationError> {
        let d = self
            .p_per_class
            .checked_mul(self.n_active_classes)
            .ok_or_else(|| {
                EstimationError::InvalidInput(
                    "multinomial saved joint-penalty dimension overflowed usize".to_string(),
                )
            })?;
        Array2::from_shape_vec((d, d), self.joint_penalty_flat.clone()).map_err(|error| {
            EstimationError::InvalidInput(format!(
                "multinomial saved joint penalty is inconsistent with (P·M)x(P·M): {error}"
            ))
        })
    }

    /// Active-class coefficient block as an `(P, K-1)` `ndarray` view.
    pub fn coefficients_active(&self) -> Result<Array2<f64>, EstimationError> {
        Array2::from_shape_vec(
            (self.p_per_class, self.n_active_classes),
            self.coefficients_flat.clone(),
        )
        .map_err(|error| {
            EstimationError::InvalidInput(format!(
                "multinomial saved coefficient payload is inconsistent with P x (K-1): {error}"
            ))
        })
    }

    /// Reconstruct the joint posterior covariance `H⁻¹` as a `(P·M)×(P·M)`
    /// `ndarray`, block-ordered to match the stacked coefficient vector
    /// `θ[a·P + i] = β[i, a]` (#1101).
    pub fn coefficient_covariance(&self) -> Result<Array2<f64>, EstimationError> {
        let d = self
            .p_per_class
            .checked_mul(self.n_active_classes)
            .ok_or_else(|| {
                EstimationError::InvalidInput(
                    "multinomial saved covariance dimension overflowed usize".to_string(),
                )
            })?;
        Array2::from_shape_vec((d, d), self.coefficient_covariance_flat.clone()).map_err(|error| {
            EstimationError::InvalidInput(format!(
                "multinomial saved covariance payload is inconsistent with (P*(K-1)) squared: {error}"
            ))
        })
    }

    /// Reconstruct the first-order smoothing correction `C = J·Var(ρ̂)·Jᵀ` as a
    /// `(P·M)×(P·M)` `ndarray`, block-ordered like
    /// [`Self::coefficient_covariance`] (#2346, gam#2612). `None` is the typed
    /// absence documented on [`Self::smoothing_correction_flat`].
    pub fn smoothing_correction(&self) -> Option<Array2<f64>> {
        let d = self.p_per_class.checked_mul(self.n_active_classes)?;
        let flat = self.smoothing_correction_flat.as_ref()?;
        Array2::from_shape_vec((d, d), flat.clone()).ok()
    }

    /// Reconstruct the joint influence matrix `F = H⁻¹ X'WX` as a
    /// `(P·M)×(P·M)` `ndarray`, block-ordered like
    /// [`Self::coefficient_covariance`] (#1101). `None` when unavailable.
    pub fn coefficient_influence(&self) -> Option<Array2<f64>> {
        let d = self.p_per_class.checked_mul(self.n_active_classes)?;
        let flat = self.coefficient_influence_flat.as_ref()?;
        Array2::from_shape_vec((d, d), flat.clone()).ok()
    }

    /// Default posterior-mean class probabilities `E[softmax(η)]`, as the ratio of
    /// Laplace normalising constants `multinomial_predictive` computes. It neither
    /// evaluates softmax at the coefficient mode nor integrates it over the
    /// Gaussian `N(β̂, H⁻¹)`, which that module shows is not an approximation of
    /// this estimand on a separated fit.
    pub(crate) fn predict_probabilities(
        &self,
        x_new: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, EstimationError> {
        // Second moments cost `K(K+1)/2` extra augmented solves per row and
        // nothing here reads them, so the mean-only caller does not pay for
        // them.
        self.predictive_moments(x_new, false)
            .map(|moments| moments.class_mean)
    }

    /// Posterior-mean class probabilities and integrated marginal standard
    /// deviations at fresh design rows, under the covariance definition this
    /// model can support — [`Self::predict_probabilities_with_se_in_mode`] with
    /// `SmoothingCorrected` when the correction is present and `Conditional`
    /// when it is not.
    ///
    /// The DEFAULT is the corrected definition, matching
    /// `PredictUncertaintyOptions::default()` for every other family
    /// (`gam-predict`), because `λ̂` is an estimate and a band that conditions on
    /// it being exact is answering a narrower question than the caller asked.
    pub fn predict_probabilities_with_se(
        &self,
        x_new: ArrayView2<'_, f64>,
    ) -> Result<(Array2<f64>, Vec<Result<Array1<f64>, MultinomialSpreadDecline>>), EstimationError>
    {
        let (mean, standard_error, _) = self.predict_probabilities_with_se_and_source(x_new)?;
        Ok((mean, standard_error))
    }

    /// The same pair, plus the covariance definition it was actually built
    /// from. A caller that cannot tell a conditional band from an unconditional
    /// one cannot reason about the interval it was handed, so the provenance is
    /// returned rather than inferred.
    pub fn predict_probabilities_with_se_and_source(
        &self,
        x_new: ArrayView2<'_, f64>,
    ) -> Result<
        (
            Array2<f64>,
            Vec<Result<Array1<f64>, MultinomialSpreadDecline>>,
            InferenceCovarianceMode,
        ),
        EstimationError,
    > {
        let source = if self.smoothing_correction_flat.is_some() {
            InferenceCovarianceMode::SmoothingCorrected
        } else {
            InferenceCovarianceMode::Conditional
        };
        let (mean, standard_error) = self.predict_probabilities_with_se_in_mode(x_new, source)?;
        Ok((mean, standard_error, source))
    }

    /// Posterior-mean class probabilities and their marginal standard
    /// deviations under an explicitly named covariance definition.
    ///
    /// # What the two modes are
    ///
    /// [`InferenceCovarianceMode::Conditional`] is `sd(p_c | λ̂)`, computed by
    /// [`crate::multinomial_predictive`] as `√(E[p_c²] − E[p_c]²)` from two
    /// ratios of normalising constants at the selected smoothing. It is the
    /// exact posterior spread of the probability GIVEN that `λ̂` is the truth.
    ///
    /// [`InferenceCovarianceMode::SmoothingCorrected`] additionally propagates
    /// the uncertainty in `λ̂` itself, by the law of total variance:
    ///
    /// ```text
    ///     Var(p_c) = E_ρ[ Var(p_c | ρ) ]  +  Var_ρ( E[p_c | ρ] )
    ///              ≈ Var(p_c | ρ̂)         +  (∂E[p_c|ρ]/∂ρ)ᵀ V_ρ (∂E[p_c|ρ]/∂ρ)
    /// ```
    ///
    /// and the second term needs no new object. To the order the correction is
    /// itself computed at, `E[p_c | ρ]` moves with `ρ` through the mode
    /// `θ̂(ρ)`, so `∂E[p_c|ρ]/∂ρ = gᵀ ∂θ̂/∂ρ` with `g = ∂p_c/∂θ` the softmax
    /// Jacobian at the mode, and
    ///
    /// ```text
    ///     Var_ρ( E[p_c|ρ] ) = gᵀ (J V_ρ Jᵀ) g = gᵀ C g
    /// ```
    ///
    /// with `C` exactly the matrix [`Self::smoothing_correction`] carries. That
    /// is the response-scale statement of `V_c = V_cond + C`: the same
    /// correction, contracted through the same delta-method Jacobian the rest of
    /// the library uses on the response scale, with no new constant and no new
    /// approximation order.
    ///
    /// `g` is evaluated at the PLUG-IN probabilities `softmax(x'β̂)` rather than
    /// at the published posterior mean. Those differ by `O(n⁻¹)`, and `g`
    /// multiplies a term that is itself the first-order correction, so the
    /// difference enters at an order neither term is accurate to; the plug-in
    /// Jacobian is the exact derivative of the leading term.
    ///
    /// # Errors
    ///
    /// Asking for `SmoothingCorrected` on a model that carries no correction is
    /// an ERROR, not a silent downgrade — the same contract
    /// `gam-predict`'s `SmoothingCorrected` mode holds.
    ///
    /// A fit that armed a proper prior whose fitted quadratic is not certified
    /// positive definite has no second-order spread to publish, and declines with
    /// `EstimationError::PredictiveIntervalsDeclined`, carrying the quadratic's
    /// inertia. `predict_multinomial_formula` still publishes the means (#1082).
    ///
    /// Each row's standard errors come back on their own: `Ok` over the `K`
    /// classes, or `Err` carrying why that row has none. One declined row never
    /// withholds another row's standard errors (#1082).
    pub fn predict_probabilities_with_se_in_mode(
        &self,
        x_new: ArrayView2<'_, f64>,
        mode: InferenceCovarianceMode,
    ) -> Result<(Array2<f64>, Vec<Result<Array1<f64>, MultinomialSpreadDecline>>), EstimationError>
    {
        let spread = self.predictive_spread_in_mode(x_new, mode)?;
        Ok((spread.mean, spread.standard_error))
    }

    /// The posterior spread at fresh design rows under `mode`, with the typed
    /// reason at each row that has none (#1082).
    fn predictive_spread_in_mode(
        &self,
        x_new: ArrayView2<'_, f64>,
        mode: InferenceCovarianceMode,
    ) -> Result<PredictiveSpread, EstimationError> {
        let moments = self.predictive_moments(x_new, true)?;
        let conditional = crate::multinomial_predictive::predictive_standard_deviation(&moments)?;
        let standard_error = match mode {
            InferenceCovarianceMode::Conditional => conditional,
            InferenceCovarianceMode::SmoothingCorrected => {
                let correction = self.smoothing_correction().ok_or_else(|| {
                    EstimationError::InvalidInput(
                        "multinomial predict: the smoothing-corrected covariance was requested \
                         but this fit retained no ρ-uncertainty correction (no outer ρ curvature, \
                         or every ρ coordinate is railed and has no finite variance); ask for \
                         the conditional definition by name rather than receiving it unannounced"
                            .to_string(),
                    )
                })?;
                let smoothing_variance =
                    self.smoothing_variance_of_class_probability(x_new, correction.view())?;
                conditional
                    .into_iter()
                    .enumerate()
                    .map(|(row, spread)| {
                        spread.map(|mut deviation| {
                            for (class, value) in deviation.iter_mut().enumerate() {
                                *value = (*value * *value + smoothing_variance[[row, class]]).sqrt();
                            }
                            deviation
                        })
                    })
                    .collect()
            }
        };
        Ok(PredictiveSpread {
            mean: moments.class_mean,
            standard_error,
            mass_defect: moments.mass_defect,
        })
    }

    /// `gᵀ C g` per (row, class): the response-scale variance the smoothing
    /// parameters' own uncertainty contributes to the mean class probability.
    ///
    /// The softmax Jacobian factorises as `g_c = u_c ⊗ x` with
    /// `u_c[a] = p_c(δ_{ca} − p_a)` over the `M` ACTIVE logits (the reference
    /// class `c = K−1` is included and simply has `δ_{ca} = 0` for every active
    /// `a`), so the whole `(row, class)` table costs one `M×M` Gram
    /// `Q[a,b] = xᵀ C_{ab} x` per row and then `K` quadratic forms of size `M`
    /// against it — never a `d`-dimensional contraction per class.
    fn smoothing_variance_of_class_probability(
        &self,
        x_new: ArrayView2<'_, f64>,
        correction: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, EstimationError> {
        let p = self.p_per_class;
        let m = self.n_active_classes;
        let k = self.class_levels.len();
        let d = p * m;
        if correction.dim() != (d, d) {
            crate::bail_invalid_estim!(
                "multinomial predict: smoothing correction is {}x{}, expected {d}x{d}",
                correction.nrows(),
                correction.ncols(),
            );
        }
        if x_new.ncols() != p {
            crate::bail_invalid_estim!(
                "multinomial predict: design has {} columns, expected {p}",
                x_new.ncols(),
            );
        }
        let coefficients = self.coefficients_active()?;
        let rows = x_new.nrows();
        let mut out = Array2::<f64>::zeros((rows, k));
        let mut gram = Array2::<f64>::zeros((m, m));
        // `C x_b` for each active block `b`, reused across `a` and across classes.
        let mut correction_times_x = Array2::<f64>::zeros((m, d));
        let mut probabilities = vec![0.0_f64; k];
        for row in 0..rows {
            let x = x_new.row(row);
            for b in 0..m {
                for i in 0..d {
                    let mut acc = 0.0;
                    for j in 0..p {
                        acc += correction[[i, b * p + j]] * x[j];
                    }
                    correction_times_x[[b, i]] = acc;
                }
            }
            for a in 0..m {
                for b in 0..m {
                    let mut acc = 0.0;
                    for j in 0..p {
                        acc += correction_times_x[[b, a * p + j]] * x[j];
                    }
                    gram[[a, b]] = acc;
                }
            }
            let eta: Vec<f64> = (0..m)
                .map(|a| (0..p).map(|i| x[i] * coefficients[[i, a]]).sum::<f64>())
                .collect();
            multinomial_logit_probabilities_into(&eta, &mut probabilities);
            for class in 0..k {
                let jacobian: Vec<f64> = (0..m)
                    .map(|a| {
                        let delta = if class == a { 1.0 } else { 0.0 };
                        probabilities[class] * (delta - probabilities[a])
                    })
                    .collect();
                let mut variance = 0.0;
                for a in 0..m {
                    for b in 0..m {
                        variance += jacobian[a] * gram[[a, b]] * jacobian[b];
                    }
                }
                if !variance.is_finite() {
                    crate::bail_invalid_estim!(
                        "the smoothing correction of class {class} is not finite at prediction row {row}"
                    );
                }
                // `C` is PSD by construction (`J V_ρ Jᵀ` with `V_ρ` PSD), so a
                // negative quadratic form here is round-off on a direction the
                // correction does not reach, not a measurement. Clamping at zero
                // is exact for that case and the alternative — a NaN from
                // `sqrt` — would destroy an otherwise valid band.
                out[[row, class]] = variance.max(0.0);
            }
        }
        Ok(out)
    }

    /// The posterior mode in the stacked class-major order the joint covariance,
    /// the joint penalty and [`crate::multinomial_predictive`] all use:
    /// `θ[a·P + i] = β[i, a]`.
    pub(crate) fn stacked_mode(&self) -> Result<Array1<f64>, EstimationError> {
        let coefficients = self.coefficients_active()?;
        let p = self.p_per_class;
        let m = self.n_active_classes;
        let mut theta = Array1::<f64>::zeros(p * m);
        for a in 0..m {
            for i in 0..p {
                theta[a * p + i] = coefficients[[i, a]];
            }
        }
        Ok(theta)
    }

    /// Posterior-predictive moments at fresh design rows, by the ratio of
    /// normalising constants (#2612).
    ///
    /// The Smolyak accuracy/level control this method used to take is gone
    /// rather than ignored. That control existed because the old mechanism was
    /// a quadrature whose answer could be bought with more nodes; this one is
    /// not, and its accuracy is a property of the expansion (`O(n⁻²)`) that no
    /// amount of extra work changes. What replaces it is a per-row exactness
    /// check the caller does not have to configure: `Σ_c E[p_c] = 1` is an
    /// identity of the estimand, so the deviation of the computed sum from one
    /// IS the approximation's error at that row. Each row publishes it beside its
    /// mean, and the interval surface declines a row whose missing mass exceeds
    /// the interval's `α` (#1082). See [`crate::multinomial_predictive`] for
    /// why integrating `softmax` over `N(β̂, H⁻¹)` is not an approximation of
    /// this estimand at all.
    fn predictive_moments(
        &self,
        x_new: ArrayView2<'_, f64>,
        want_second_moments: bool,
    ) -> Result<crate::multinomial_predictive::MultinomialPredictiveMoments, EstimationError> {
        let design = self.training_design()?;
        let penalty = self.joint_penalty()?;
        let weights = Array1::from(self.training_weights.clone());
        let mode = self.stacked_mode()?;
        // A fit that armed a proper prior published the mode of `ℓ − ½θ'S_λθ + Φ`,
        // and its saved covariance is the inverse of that objective's terminal
        // precision `H + S_λ + H_Φ + completion`. The predictive integrates the same
        // posterior, so it receives that precision (#1082).
        let terminal_precision = match self.terminal_precision_flat.as_ref() {
            Some(flat) => {
                let d = self
                    .p_per_class
                    .checked_mul(self.n_active_classes)
                    .ok_or_else(|| {
                        EstimationError::InvalidInput(
                            "multinomial saved terminal-precision dimension overflowed usize"
                                .to_string(),
                        )
                    })?;
                Some(Array2::from_shape_vec((d, d), flat.clone()).map_err(|error| {
                    EstimationError::InvalidInput(format!(
                        "multinomial saved terminal precision is inconsistent with (P·M)x(P·M): \
                         {error}"
                    ))
                })?)
            }
            None => None,
        };
        let model = self.predictive_model(
            design.view(),
            weights.view(),
            penalty.view(),
            terminal_precision.as_ref().map(|precision| precision.view()),
        );
        model.predictive_moments(mode.view(), x_new, want_second_moments)
    }

    /// The variance-component score test of every smooth term (#1101, #3569).
    ///
    /// A term enters the model once per active class, `f_a = X_j·β_{j,a}`
    /// against the reference class, and the table has two kinds of row:
    ///
    /// - one per `(active class a, term)`, testing `f_a ≡ 0` (the term does not
    ///   move class `a`'s log-odds against the reference), with the term's other
    ///   class copies and every other coefficient as nuisance;
    /// - one joint row per term when `K ≥ 3`, testing `f_a ≡ 0` for every `a`
    ///   together (the covariate moves no class probability). At `K = 2` the
    ///   single class row is that test.
    ///
    /// Each row is Lin's `sᵀKs` score test of
    /// [`gam_terms::inference::smooth_score_test`] on the stacked softmax score.
    /// It never reads the tested term's own `λ`, so it has no `λ → ∞` atom at
    /// `p = 1`, and the coupled `Σλ‖f_c − f̄‖²` penalty (#1587) enters only
    /// through the nuisance fit at `β_j = 0`, which is the null the row tests.
    ///
    /// The score is formed at the published mode `θ̂` from the working score
    /// `b = Gθ̂ + ∇ℓ(θ̂) = XᵀWz`, with `G = XᵀW(θ̂)X` the softmax information and
    /// `H = G + S_λ`. Reading `b` as `Hθ̂` would be wrong for a fit that armed
    /// the Jeffreys/Firth prior (#2612), whose mode is not stationary for
    /// `ℓ − ½θᵀS_λθ`.
    ///
    /// The joint row's variance component is `(I_M − 11ᵀ/K) ⊗ S_l`, the
    /// structure of the fitted penalty itself, whose inverse `(I_M + 11ᵀ) ⊗ S_l⁻`
    /// is the covariance of the reference contrasts `f_a − f_K` of `K` iid class
    /// effects. Relabelling the reference class maps that covariance to itself,
    /// so the joint statistic and its null law do not depend on which class is
    /// the reference.
    ///
    /// The softmax is a known-dispersion family, so every reference law is the
    /// exact weighted `χ²₁` sum. A row the test cannot be formed for carries the
    /// typed [`SmoothPValueUnavailable`] reason.
    pub fn smooth_significance(
        &self,
    ) -> Result<Vec<MultinomialSmoothSignificance>, EstimationError> {
        use gam_terms::inference::smooth_score_test::{
            ScoreTestScale, SmoothScoreTestInput, smooth_score_test_at_working_score,
        };

        if self.smooth_term_spans.is_empty() {
            return Ok(Vec::new());
        }
        let p = self.p_per_class;
        let m = self.n_active_classes;
        let k = self.class_levels.len();
        let d = p * m;
        let design = self.training_design()?;
        let penalty = self.joint_penalty()?;
        let weights = Array1::from(self.training_weights.clone());
        let theta = self.stacked_mode()?;
        let model = self.predictive_model(design.view(), weights.view(), penalty.view(), None);
        let theta_slice = theta.as_slice().ok_or_else(|| {
            EstimationError::InvalidInput("multinomial stacked mode is not contiguous".to_string())
        })?;
        let (gradient, information) = model.likelihood_gradient_and_information(theta_slice);
        let hessian = &information + &penalty;
        let working_score = information.dot(&theta) + &gradient;
        let influence = self.coefficient_influence();
        let edf_over = |indices: &mut dyn Iterator<Item = usize>| {
            influence
                .as_ref()
                .map(|f| indices.map(|i| f[[i, i]]).sum::<f64>())
        };
        let test = |beta: ArrayView1<'_, f64>,
                    hessian: &Array2<f64>,
                    information: &Array2<f64>,
                    working_score: ArrayView1<'_, f64>,
                    coeff_range: std::ops::Range<usize>,
                    structural_penalties: &[Array2<f64>]| {
            smooth_score_test_at_working_score(
                SmoothScoreTestInput {
                    beta,
                    penalized_hessian: hessian,
                    weighted_gram: information,
                    coeff_range,
                    structural_penalties,
                    // The saved model does not record which spans are random effects,
                    // so a term one of them spans is refused, not misjudged.
                    random_effects: &[],
                    scale: ScoreTestScale::Known { covariance_scale: 1.0 },
                },
                working_score,
            )
            .map_err(SmoothPValueUnavailable::from)
        };

        let mut out = Vec::new();
        for span in &self.smooth_term_spans {
            let structural = span.structural_penalty_matrices()?;
            let width = span.width();
            for a in 0..m {
                let range = a * p + span.col_start..a * p + span.col_end;
                out.push(MultinomialSmoothSignificance {
                    contrast: MultinomialSmoothContrast::Class(self.class_levels[a].clone()),
                    term_label: span.label.clone(),
                    edf: edf_over(&mut range.clone()),
                    test: test(
                        theta.view(),
                        &hessian,
                        &information,
                        working_score.view(),
                        range,
                        &structural,
                    ),
                });
            }
            if m < 2 {
                continue;
            }
            // Gather the term's copies in every class into one trailing block,
            // class-major, so the joint test sees one contiguous range.
            let term_columns: Vec<usize> = (0..m)
                .flat_map(|a| (a * p + span.col_start)..(a * p + span.col_end))
                .collect();
            let order: Vec<usize> = (0..d)
                .filter(|i| !(span.col_start..span.col_end).contains(&(i % p)))
                .chain(term_columns.iter().copied())
                .collect();
            let permute_vector =
                |v: &Array1<f64>| order.iter().map(|&i| v[i]).collect::<Array1<f64>>();
            let permute_matrix = |matrix: &Array2<f64>| {
                Array2::from_shape_fn((d, d), |(r, c)| matrix[[order[r], order[c]]])
            };
            let class_contrast = Array2::from_shape_fn((m, m), |(a, b)| {
                f64::from(u8::from(a == b)) - 1.0 / k as f64
            });
            let joint_structural: Vec<Array2<f64>> = structural
                .iter()
                .map(|local| kronecker(&class_contrast, local))
                .collect();
            let joint_theta = permute_vector(&theta);
            let joint_score = permute_vector(&working_score);
            out.push(MultinomialSmoothSignificance {
                contrast: MultinomialSmoothContrast::Joint,
                term_label: span.label.clone(),
                edf: edf_over(&mut term_columns.iter().copied()),
                test: test(
                    joint_theta.view(),
                    &permute_matrix(&hessian),
                    &permute_matrix(&information),
                    joint_score.view(),
                    d - m * width..d,
                    &joint_structural,
                ),
            });
        }
        Ok(out)
    }

    /// Draw `n_draws` posterior-predictive replicate class assignments at fresh
    /// rows (#1101). Each draw independently samples every row's class from
    /// `Categorical(p_row)` with `p = E[softmax(eta) | data]`, so coefficient
    /// uncertainty is integrated before adding categorical observation noise.
    /// The returned `(n_draws, N)` matrix holds class
    /// INDICES `0..K`, aligned to [`Self::class_levels`]. The draw stream is a
    /// `StdRng` seeded by `seed`, so `(x_new, n_draws, seed)` reproduce
    /// bit-identically — the engine for posterior-predictive checks and
    /// simulation-based calibration. `x_new` must have `self.p_per_class`
    /// columns (built from the same `resolved_termspec` as fit time).
    pub fn sample_replicate_classes(
        &self,
        x_new: ArrayView2<'_, f64>,
        n_draws: usize,
        seed: u64,
    ) -> Result<Array2<u32>, EstimationError> {
        use rand::{RngExt, SeedableRng};
        let probs = self.predict_probabilities(x_new)?;
        let n = probs.nrows();
        let k = probs.ncols();
        let mut out = Array2::<u32>::zeros((n_draws, n));
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        for d in 0..n_draws {
            for row in 0..n {
                let u: f64 = rng.random::<f64>();
                // Inverse-CDF categorical draw over the K simplex weights.
                let mut acc = 0.0_f64;
                let mut chosen = k - 1; // numerical fallback = reference class
                for c in 0..k {
                    acc += probs[[row, c]];
                    if u < acc {
                        chosen = c;
                        break;
                    }
                }
                out[[d, row]] = chosen as u32;
            }
        }
        Ok(out)
    }

    /// The human-readable multinomial summary: convergence, classes, which
    /// estimand the separation decision published (#2612), the per-class slope
    /// norm with its REML λ and edf, and the Wood smooth-significance table.
    pub fn summary_text(&self) -> Result<String, EstimationError> {
        self.validate()?;
        let p = self.p_per_class;
        let m = self.n_active_classes;
        let mut lines = vec![
            format!("MultinomialModel formula: {}", self.formula),
            format!(
                "  classes: {:?}  (reference = {:?})",
                self.class_levels, self.class_levels[self.reference_class_index]
            ),
            format!("  active classes (K-1): {m}"),
            format!("  coefficients per class (P): {p}"),
            format!("  total coefficients: {}", p * m),
            format!("  iterations: {}", self.iterations),
            format!("  deviance: {}", format_g(self.deviance, 6)),
            format!(
                "  penalized -log L: {}",
                format_g(self.penalized_neg_log_likelihood, 6)
            ),
            match &self.separation_evidence {
                None => "  separation: none detected; Jeffreys/Firth prior disarmed \
                         (unbiased penalized-REML mode)"
                    .to_string(),
                Some(evidence) => format!(
                    "  separation: Jeffreys/Firth proper prior ARMED (coefficients carry \
                     the Firth bias correction) — {evidence}"
                ),
            },
        ];
        // Coefficients are row-major `(P, K-1)`, so column `a` is every `m`-th
        // entry starting at `a`.
        let mut lambda_offset = 0;
        for a in 0..m {
            let norm = self
                .coefficients_flat
                .iter()
                .skip(a)
                .step_by(m)
                .map(|coefficient| coefficient * coefficient)
                .sum::<f64>()
                .sqrt();
            let mut bits = vec![format!("‖β_a‖₂ = {}", format_g(norm, 4))];
            let n_lambda = self.lambdas_per_block[a];
            if n_lambda > 0 {
                let lambdas = self
                    .lambda_labels
                    .iter()
                    .zip(&self.lambdas[lambda_offset..lambda_offset + n_lambda])
                    .map(|(label, value)| format!("{label}: {}", format_g(*value, 4)))
                    .collect::<Vec<_>>();
                lambda_offset += n_lambda;
                bits.push(format!("λ = [{}]", lambdas.join(", ")));
            }
            if let Some(edf) = self.edf_per_class.as_ref().and_then(|edf| edf.get(a)) {
                bits.push(format!("edf = {}", format_g(*edf, 4)));
            }
            lines.push(format!(
                "    class {:?} vs ref: {}",
                self.class_levels[a],
                bits.join(", ")
            ));
        }
        let significance = self.smooth_significance()?;
        if !significance.is_empty() {
            lines.push("  smooth terms (variance-component score test):".to_string());
            lines.push(
                "    class                 term            edf   ref.df     score   p-value"
                    .to_string(),
            );
            for row in significance {
                let class: String = match &row.contrast {
                    MultinomialSmoothContrast::Class(label) => label.chars().take(20).collect(),
                    MultinomialSmoothContrast::Joint => "(all classes)".to_string(),
                };
                let term: String = row.term_label.chars().take(14).collect();
                let edf = row
                    .edf
                    .map_or_else(|| "-".to_string(), |edf| format_g(edf, 3));
                match &row.test {
                    Ok(test) => lines.push(format!(
                        "    {class:<20} {term:<14} {edf:>6} {:>7} {:>9} {:>9}",
                        format_g(test.ref_df, 3),
                        format_g(test.statistic, 4),
                        format_g(test.p_value, 3),
                    )),
                    Err(reason) => lines.push(format!(
                        "    {class:<20} {term:<14} {edf:>6} {:>7} {:>9} {:>9}  ({})",
                        "-",
                        "-",
                        "-",
                        reason.label(),
                    )),
                }
            }
        }
        Ok(lines.join("\n"))
    }
}

/// `value` rendered like Python's `format(value, f".{significant}g")`. The
/// exponent is read after rounding to `significant` digits; notation is fixed
/// when `-4 <= exponent < significant` and scientific otherwise, with trailing
/// zeros stripped.
fn format_g(value: f64, significant: usize) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let scientific = format!("{value:.prec$e}", prec = significant - 1);
    let Some((mantissa, exponent)) = scientific.split_once('e') else {
        return scientific;
    };
    let Ok(exponent) = exponent.parse::<i32>() else {
        return scientific;
    };
    let strip = |text: &str| {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            text.to_string()
        }
    };
    if exponent < -4 || exponent >= significant as i32 {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", strip(mantissa), exponent.unsigned_abs())
    } else {
        let precision = (significant as i32 - 1 - exponent) as usize;
        strip(&format!("{value:.precision$}"))
    }
}

/// On-disk `model_class` discriminator for a persisted multinomial model. Kept
/// as a single constant so every producer / consumer of the envelope agrees on
/// the tag without a scattered string literal.
pub const MULTINOMIAL_MODEL_CLASS: &str = "multinomial";
/// Exact multinomial persistence schema. Version 2 requires the canonical
/// per-component lambda labels and training-table provenance; version 3 adds
/// each smooth term's structural penalties, which the score test of
/// [`MultinomialSavedModel::smooth_significance`] is referred to (#3569); version 4
/// replaces the training column names by the training schema.
/// Successful deserialization therefore yields a complete current model
/// without repair.
pub(crate) const MULTINOMIAL_MODEL_FORMAT_VERSION: u32 = 4;

/// Round-trip persistence envelope for a fitted multinomial model. The
/// `model_class` discriminator lets a loader tell a multinomial payload apart
/// from the scalar `FittedModel` JSON before deserialising the whole struct.
///
/// This is the single definition of the multinomial on-disk format, shared by
/// the Python FFI (`fit_multinomial_formula` / `predict_multinomial_formula`)
/// and the `gam` CLI (`gam fit --family multinomial` / `gam predict`), so a
/// model persisted by one surface loads in the other.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultinomialModelEnvelope {
    pub model_class: String,
    pub format_version: u32,
    pub saved: MultinomialSavedModel,
}

/// Whether `bytes` are a saved multinomial model, by the document's class tag.
pub fn is_saved_multinomial(bytes: &[u8]) -> bool {
    #[derive(Deserialize)]
    struct Tag {
        model_class: Option<String>,
    }
    serde_json::from_slice::<Tag>(bytes)
        .is_ok_and(|tag| tag.model_class.as_deref() == Some(MULTINOMIAL_MODEL_CLASS))
}

impl MultinomialModelEnvelope {
    /// Wrap a fitted model with the canonical `model_class` tag.
    pub fn new(saved: MultinomialSavedModel) -> Result<Self, EstimationError> {
        saved.validate()?;
        Ok(Self {
            model_class: MULTINOMIAL_MODEL_CLASS.to_string(),
            format_version: MULTINOMIAL_MODEL_FORMAT_VERSION,
            saved,
        })
    }

    /// Serialize to the canonical JSON byte payload.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>, EstimationError> {
        self.saved.validate()?;
        serde_json::to_vec(self).map_err(|err| {
            EstimationError::InvalidInput(format!("failed to serialize multinomial model: {err}"))
        })
    }

    /// Parse an envelope from JSON bytes, validating the `model_class`
    /// discriminator so a non-multinomial payload is rejected with a clear
    /// error rather than silently mis-predicted.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, EstimationError> {
        // Gate on the envelope header (`model_class` + `format_version`) *before*
        // deserializing the versioned `saved` body. The header parse ignores the
        // body, so a payload that predates a field which has since become
        // required (e.g. `saved.formula`) is rejected on the version gate rather
        // than on whatever inner field is now missing — the version check is the
        // contract that tells a caller their payload is stale, and it must fire
        // first regardless of how the body schema has since evolved.
        #[derive(Deserialize)]
        struct EnvelopeHeader {
            #[serde(default)]
            model_class: Option<String>,
            #[serde(default)]
            format_version: Option<u32>,
        }
        let header: EnvelopeHeader = serde_json::from_slice(bytes).map_err(|err| {
            EstimationError::InvalidInput(format!("failed to deserialize multinomial model: {err}"))
        })?;
        match header.model_class.as_deref() {
            Some(MULTINOMIAL_MODEL_CLASS) => {}
            other => {
                return Err(EstimationError::InvalidInput(format!(
                    "multinomial model: model_class = {other:?}, expected {MULTINOMIAL_MODEL_CLASS:?}",
                )));
            }
        }
        match header.format_version {
            Some(MULTINOMIAL_MODEL_FORMAT_VERSION) => {}
            Some(version) => {
                return Err(EstimationError::InvalidInput(format!(
                    "multinomial model: format_version = {version}, expected {MULTINOMIAL_MODEL_FORMAT_VERSION}",
                )));
            }
            None => {
                return Err(EstimationError::InvalidInput(format!(
                    "multinomial model: format_version is absent (unversioned payload), expected {MULTINOMIAL_MODEL_FORMAT_VERSION}",
                )));
            }
        }
        let envelope: Self = serde_json::from_slice(bytes).map_err(|err| {
            EstimationError::InvalidInput(format!("failed to deserialize multinomial model: {err}"))
        })?;
        envelope.saved.validate()?;
        Ok(envelope)
    }
}

#[cfg(test)]
mod multinomial_persistence_contract_tests {
    use super::*;

    #[test]
    fn format_g_matches_python_general_format() {
        assert_eq!(format_g(1234.5678, 4), "1235");
        assert_eq!(format_g(9.9996, 4), "10");
        assert_eq!(format_g(0.5, 4), "0.5");
        assert_eq!(format_g(100.0, 3), "100");
        assert_eq!(format_g(1000.0, 3), "1e+03");
        assert_eq!(format_g(123456789.0, 6), "1.23457e+08");
        assert_eq!(format_g(0.0001, 4), "0.0001");
        assert_eq!(format_g(0.00001, 4), "1e-05");
        assert_eq!(format_g(0.0, 6), "0");
        assert_eq!(format_g(f64::NAN, 4), "nan");
    }

    #[test]
    fn unversioned_payload_is_rejected() {
        let payload = br#"{"model_class":"multinomial","saved":{}}"#;
        let error = MultinomialModelEnvelope::from_json_bytes(payload)
            .expect_err("unversioned multinomial persistence must not be guessed");
        assert!(
            error.to_string().contains("format_version"),
            "unexpected persistence error: {error}"
        );
    }
}

/// Which class effects a [`MultinomialSmoothSignificance`] row tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MultinomialSmoothContrast {
    /// The term's effect on this active class's log-odds against the
    /// reference class.
    Class(String),
    /// The term's effect on every class at once: the reference-invariant test
    /// that the covariate moves no class probability.
    Joint,
}

/// One row of the multinomial smooth-significance table (#1101, #3569): the
/// variance-component score test of one smooth term for one contrast.
#[derive(Debug, Clone)]
pub struct MultinomialSmoothSignificance {
    pub contrast: MultinomialSmoothContrast,
    pub term_label: String,
    /// `tr(F)` over the tested coefficients, `F = H⁻¹XᵀWX` the fit's influence
    /// matrix; `None` when the saved fit carries no influence matrix. Display
    /// only: the test does not use it.
    pub edf: Option<f64>,
    /// The score test, or why this row has none.
    pub test: Result<SmoothTestResult, SmoothPValueUnavailable>,
}

/// `A ⊗ B` for dense matrices.
fn kronecker(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    let (ar, ac) = a.dim();
    let (br, bc) = b.dim();
    Array2::from_shape_fn((ar * br, ac * bc), |(r, c)| {
        a[[r / br, c / bc]] * b[[r % br, c % bc]]
    })
}

/// One-hot-encode the categorical response column and return both the
/// encoding and the captured level names. The level order matches the order
/// recorded in the dataset schema, which is the canonical (lexicographically
/// sorted) factor order produced by inferred-schema construction (#1319) — so
/// it is a deterministic function of the label *set*, independent of training
/// row order (no silent class permutation under a row shuffle), and matches the
/// R `factor()` / pandas `Categorical` convention.
fn one_hot_categorical_response(
    data: &EncodedDataset,
    y_col: usize,
    response_name: &str,
) -> Result<(Array2<f64>, Vec<String>), EstimationError> {
    let levels: Vec<String> = data
        .schema
        .columns
        .get(y_col)
        .map(|sc| sc.levels.clone())
        .unwrap_or_default();
    if levels.len() < 2 {
        crate::bail_invalid_estim!(
            "multinomial response '{response_name}' must have at least 2 categorical levels (got {})",
            levels.len()
        );
    }
    let n = data.values.nrows();
    let k = levels.len();
    let mut y_one_hot = Array2::<f64>::zeros((n, k));
    for row in 0..n {
        let encoded = data.values[[row, y_col]];
        if !encoded.is_finite() {
            crate::bail_invalid_estim!(
                "multinomial response '{response_name}' row {row} is non-finite ({encoded})"
            );
        }
        let class_idx = encoded.round() as i64;
        if class_idx < 0 || (class_idx as usize) >= k {
            crate::bail_invalid_estim!(
                "multinomial response '{response_name}' row {row} encoded as {encoded} \
                 is outside the level range 0..{k}"
            );
        }
        y_one_hot[[row, class_idx as usize]] = 1.0;
    }
    Ok((y_one_hot, levels))
}

/// Build `(TermCollectionSpec, TermCollectionDesign)` from a formula against
/// a categorical-response dataset. Mirrors the early scaffolding inside
/// `materialize_standard` (response role resolution, geometry-aware spec
/// build) without touching the scalar-family resolution path — multinomial
/// owns its own response kind check.
fn build_formula_design_for_multinomial(
    formula: &str,
    data: &EncodedDataset,
    config: &FitConfig,
) -> Result<
    (
        TermCollectionSpec,
        TermCollectionDesign,
        usize,
        String,
        ResponseColumnKind,
    ),
    EstimationError,
> {
    let parsed = parse_formula(formula).map_err(|err| {
        EstimationError::InvalidInput(format!(
            "multinomial fit: failed to parse formula {formula:?}: {err}"
        ))
    })?;
    crate::fit_orchestration::reject_survival_only_terms_for_nonsurvival(&parsed)
        .and_then(|()| {
            crate::fit_orchestration::reject_survival_only_config_for_nonsurvival(config)
        })
        .and_then(|()| {
            crate::fit_orchestration::reject_unrealized_precision_priors(
                config,
                "the multinomial family",
                false,
            )
        })
        .map_err(|err| EstimationError::InvalidInput(err.to_string()))?;
    // The softmax link is fixed and has no deviation to fit, so every link
    // spelling and a `linkwiggle(...)` are refused here, for every frontend,
    // rather than parsed and never read (gam#3298).
    crate::fit_orchestration::refuse_link_spellings(
        parsed.linkspec.as_ref(),
        config,
        "the multinomial family (its softmax link is fixed)",
    )
    .map_err(|err| EstimationError::InvalidInput(String::from(err)))?;
    if parsed.linkwiggle.is_some() {
        crate::bail_invalid_estim!(
            "linkwiggle(...) is not supported for the multinomial family: its softmax link is \
             fixed and has no deviation to fit"
        );
    }
    crate::fit_orchestration::check_smooths(&parsed, config)
        .map_err(|err| EstimationError::InvalidInput(String::from(err)))?;
    let col_map = data.column_map();
    let y_col = resolve_role_col(&col_map, &parsed.response, "response")
        .map_err(|err| EstimationError::InvalidInput(format!("multinomial fit: {err}")))?;
    let y_kind = crate::fit_orchestration::response_column_kind(data, y_col);
    let mut inference_notes = crate::fit_orchestration::FitNotes::default();
    let spec = build_termspec_with_geometry_and_overrides(
        &parsed.terms,
        data,
        &col_map,
        &mut inference_notes,
        config.scale_dimensions,
        &config.smooths,
        None,
    )
    .map_err(|err| {
        EstimationError::InvalidInput(format!("multinomial fit: build termspec: {err}"))
    })?;
    TermCollectionSpec::refuse_constrained_terms("a multinomial fit", [&spec])
        .map_err(EstimationError::InvalidInput)?;
    let design = build_term_collection_design(data.values.view(), &spec).map_err(|err| {
        EstimationError::InvalidInput(format!("multinomial fit: build design: {err}"))
    })?;
    if design.affine_offset.iter().any(|value| *value != 0.0) {
        crate::bail_invalid_estim!(
            "multinomial fit does not support non-zero smooth anchors: the reference-coded \
             softmax requires an explicit affine offset for every non-reference class"
        );
    }
    Ok((spec, design, y_col, parsed.response, y_kind))
}

fn scale_multinomial_formula_penalty(penalty: PenaltyMatrix, scale: f64) -> PenaltyMatrix {
    match penalty {
        PenaltyMatrix::Dense(matrix) => PenaltyMatrix::Dense(matrix.mapv(|v| v * scale)),
        PenaltyMatrix::Diagonal(diagonal) => {
            PenaltyMatrix::Diagonal(diagonal.mapv(|value| value * scale))
        }
        PenaltyMatrix::KroneckerFactored { left, right } => PenaltyMatrix::KroneckerFactored {
            left: left.mapv(|v| v * scale),
            right,
        },
        PenaltyMatrix::Blockwise {
            local,
            col_range,
            total_dim,
        } => PenaltyMatrix::Blockwise {
            local: local.mapv(|v| v * scale),
            col_range,
            total_dim,
        },
        PenaltyMatrix::Labeled { label, inner } => PenaltyMatrix::Labeled {
            label,
            inner: Box::new(scale_multinomial_formula_penalty(*inner, scale)),
        },
        PenaltyMatrix::Fixed { log_lambda, inner } => PenaltyMatrix::Fixed {
            log_lambda,
            inner: Box::new(scale_multinomial_formula_penalty(*inner, scale)),
        },
    }
}

/// Canonical typed inputs for the formula-driven multinomial fit
/// ([`fit_penalized_multinomial_formula`]).
///
/// Every frontend (Rust, CLI, Python FFI) builds this one request, so the
/// warm-start / outer-search defaults live here rather than being duplicated
/// per caller. `config` is the same canonical [`FitConfig`] the scalar formula
/// families consume: `weight_column` is resolved against the dataset and
/// honored as per-row case weights, and fields the softmax family cannot
/// consume (offsets, noise/slope formulas, manual Firth, frailty, ...) are
/// rejected with a typed error instead of being silently dropped.
#[derive(Clone, Copy)]
pub struct MultinomialFitRequest<'a> {
    pub data: &'a EncodedDataset,
    pub formula: &'a str,
    pub config: &'a FitConfig,
    /// Warm-start seed for every per-(class, term) smoothing parameter; λ is
    /// REML/LAML-selected, so this only seeds the outer search.
    pub init_lambda: f64,
    /// OUTER REML/LAML smoothing-parameter iteration cap. The search ends on its own progress and
    /// stationarity certificates (#2817); [`Self::new`] sets no cap
    /// ([`crate::custom_family::DEFAULT_CUSTOM_FAMILY_OUTER_MAX_ITER`]), and a finite value is a
    /// caller's resource limit that ends the search without a certificate.
    pub max_iter: usize,
    /// Requested accuracy, finite and positive: the convergence target of both
    /// the inner joint-Newton KKT solve and the outer ρ-stationarity test, each
    /// floored only by its own certificate's resolution (see the convergence
    /// note inside the fit).
    pub tol: f64,
}

impl<'a> MultinomialFitRequest<'a> {
    /// The canonical production controls shared by the CLI and the Python FFI.
    pub fn new(data: &'a EncodedDataset, formula: &'a str, config: &'a FitConfig) -> Self {
        Self {
            data,
            formula,
            config,
            init_lambda: 1.0,
            max_iter: crate::custom_family::DEFAULT_CUSTOM_FAMILY_OUTER_MAX_ITER,
            tol: 1.0e-7,
        }
    }
}

/// Reject canonical-config fields the softmax multinomial family cannot
/// consume. Silently dropping a requested offset / noise model / manual Firth
/// toggle would quietly change the estimand the caller asked for (SPEC 3), so
/// every unsupported field is a typed error shared by all frontends.
fn reject_unsupported_multinomial_config(config: &FitConfig) -> Result<(), EstimationError> {
    if config.offset_column.is_some() || config.noise_offset_column.is_some() {
        crate::bail_invalid_estim!(
            "multinomial fit does not support offset columns: a single offset column has no \
             canonical per-logit placement in the reference-coded softmax (offsets are per-class \
             linear-predictor quantities); remove the offset or fit per-class models"
        );
    }
    if config.noise_formula.is_some() {
        crate::bail_invalid_estim!(
            "noise_formula is not supported for the multinomial family: the softmax likelihood \
             has no dispersion predictor"
        );
    }
    if config.slope_formula.is_some() || config.z_column.is_some() {
        crate::bail_invalid_estim!(
            "slope_formula/z_column is not supported for the multinomial family"
        );
    }
    if config.transformation_normal {
        crate::bail_invalid_estim!("transformation_normal conflicts with the multinomial family");
    }
    if config.expectile_tau.is_some() {
        crate::bail_invalid_estim!("expectile_tau requires the expectile family");
    }
    if config.negative_binomial_theta.is_some() {
        crate::bail_invalid_estim!(
            "negative_binomial_theta requires the negative-binomial family"
        );
    }
    if config.firth {
        crate::bail_invalid_estim!(
            "manual firth is not accepted for the multinomial family: the Firth/Jeffreys \
             separation stabilizer is armed automatically on separation evidence"
        );
    }
    if !matches!(
        config.frailty,
        crate::survival::lognormal_kernel::FrailtySpec::None
    ) {
        crate::bail_invalid_estim!("frailty is not supported for the multinomial family");
    }
    Ok(())
}

/// Resolve the canonical `weight_column` into per-row case weights (`None` ⇒
/// uniform 1.0). Finiteness / non-negativity are enforced by
/// [`MultinomialFamily::new`], which owns the weight contract.
fn resolve_multinomial_row_weights(
    data: &EncodedDataset,
    config: &FitConfig,
) -> Result<Array1<f64>, EstimationError> {
    let Some(name) = config.weight_column.as_deref() else {
        return Ok(Array1::ones(data.values.nrows()));
    };
    let column = data.column_map().get(name).copied().ok_or_else(|| {
        EstimationError::InvalidInput(format!(
            "multinomial fit: weight column '{name}' not found in the dataset"
        ))
    })?;
    Ok(data.values.column(column).to_owned())
}

/// Top-level formula-driven multinomial fit.
///
/// Routes through [`fit_custom_family_with_rho_prior`] so the per-active-class
/// smoothing parameters `λ_a` (one per class block, shared-penalty
/// architecture) are selected by the outer REML/LAML loop rather than pinned
/// by the caller. `init_lambda` survives as a warm-start hint that seeds
/// every block's `initial_log_lambdas`. `max_iter` / `tol` drive the OUTER
/// REML/LAML smoothing-parameter search (`outer_max_iter` / `outer_tol`); the
/// inner joint-Newton solve runs on the framework's principled production cycle
/// budget at the default KKT tolerance so an ill-conditioned, LM-damped
/// near-simplex-boundary solve can certify a stationary point instead of being
/// declared non-converged after only `max_iter` cycles (#715).
///
/// The Jeffreys/Firth proper prior is engaged CONDITIONALLY: attempt 1 runs
/// the unbiased penalized-REML criterion; only on separation evidence (a failed
/// solve, a non-finite logit, or an exact full-span PENALIZED-curvature conditioning
/// certificate; see [`multinomial_formula_penalized_separation_evidence`]) is the
/// fit re-solved once with the full-span Firth prior armed, which bounds the
/// penalty-null directions no smoothing parameter can (`S v = 0` ⇒
/// `(H + S_λ) v = H v → 0` when the softmax likelihood has no identified finite
/// mode).
///
/// The categorical response column is recognised via the dataset schema
/// (`ColumnKindTag::Categorical`); reference class = last level. Returns a
/// [`MultinomialSavedModel`] that can be serialised to bytes for the Python
/// wrapper or used in-process for `predict_probabilities`.
/// Everything [`fit_penalized_multinomial_formula`] constructs BEFORE the REML
/// solve: the family (unbiased criterion, Jeffreys disarmed), the per-class
/// block specs with seeded `initial_log_lambdas`, the calibrated solver
/// options, and the design artifacts the post-solve repack consumes. Exposed
/// at crate level so diagnostics can drive the EXACT production objective at
/// fixed smoothing parameters (finite-difference gates on the outer ρ-gradient
/// of the coalesced joint penalty family, #2349) instead of replicating the
/// construction and diverging from it.
pub(crate) struct PenalizedMultinomialFormulaParts {
    pub(crate) family: MultinomialFamily,
    pub(crate) blocks: Vec<ParameterBlockSpec>,
    pub(crate) options: BlockwiseFitOptions,
    pub(crate) spec: TermCollectionSpec,
    pub(crate) design: TermCollectionDesign,
    pub(crate) class_levels: Vec<String>,
    pub(crate) parametric_standardization: Vec<(usize, f64, f64)>,
    pub(crate) penalties_arc: Arc<Vec<PenaltyMatrix>>,
    /// The design BEFORE the parametric standardization — the basis the saved
    /// coefficients and the predict-time rebuild share, and therefore the one
    /// the posterior-predictive ratio evaluates the likelihood in (#2612).
    pub(crate) raw_training_design: Array2<f64>,
    /// Training class index per row, values in `0..K` (#2612).
    pub(crate) training_class_index: Vec<u32>,
    /// Resolved per-row case weights (#2612).
    pub(crate) training_weights: Array1<f64>,
}

pub(crate) fn penalized_multinomial_formula_parts(
    request: &MultinomialFitRequest<'_>,
) -> Result<PenalizedMultinomialFormulaParts, EstimationError> {
    let MultinomialFitRequest {
        data,
        formula,
        config,
        init_lambda,
        max_iter,
        tol,
    } = *request;
    if !(init_lambda.is_finite() && init_lambda > 0.0) {
        crate::bail_invalid_estim!(
            "multinomial fit: init_lambda must be finite and > 0 (got {init_lambda})"
        );
    }
    if !(tol.is_finite() && tol > 0.0) {
        crate::bail_invalid_estim!("multinomial fit: tol must be finite and > 0 (got {tol})");
    }
    reject_unsupported_multinomial_config(config)?;
    let (raw_spec, design, y_col, response_name, y_kind) =
        build_formula_design_for_multinomial(formula, data, config)?;
    // Freeze the data-derived basis state (B-spline knot vectors, by-factor
    // level sets, spatial centers, joint-null rotations, residualization
    // charts) from the fit design back onto the spec. The raw geometry spec
    // records only *which* columns and *what kind* of basis each smooth uses;
    // the actual column count and basis evaluation depend on quantities the
    // builder derives from the training data (knot placement, the distinct
    // by-factor levels, etc.). Saving the raw spec made predict re-derive those
    // from the (smaller, differently-distributed) predict frame, so the rebuilt
    // design had a different column count than the fitted one — the panic
    // "predict design has 42 cols, saved model expects 191" for an `s(x,
    // by=group)` smooth-by-factor model. Every other family's persistence path
    // freezes the spec the same way (see `freeze_term_collection_from_design`
    // call sites in `main_parts`); multinomial was the lone exception.
    let spec = freeze_term_collection_from_design(&raw_spec, &design)?;
    let class_levels = match y_kind {
        ResponseColumnKind::Categorical { levels } => levels,
        ResponseColumnKind::Binary => vec!["0".to_string(), "1".to_string()],
        ResponseColumnKind::Numeric => {
            crate::bail_invalid_estim!(
                "multinomial fit: response '{response_name}' is numeric, not categorical; \
                 use family='gaussian'/'binomial'/... or convert the column to a categorical type"
            );
        }
    };
    // A Binary response is promoted to a 2-level categorical for the
    // multinomial driver: the caller explicitly asked for multinomial, so we
    // route through the K-1 = 1 active-class softmax (equivalent math to
    // logistic). Anything that is neither Binary nor Categorical has no class
    // set to softmax over.
    let y_column_kind = data.column_kinds.get(y_col);
    if y_column_kind != Some(&ColumnKindTag::Binary)
        && y_column_kind != Some(&ColumnKindTag::Categorical)
    {
        crate::bail_invalid_estim!(
            "multinomial fit: response '{response_name}' must be a categorical column \
             (got column kind {:?})",
            y_column_kind
        );
    }
    let (y_one_hot, _) = one_hot_categorical_response(data, y_col, &response_name)?;
    // Build the global X dense (the design is a DesignMatrix abstraction).
    let mut x_dense = design
        .design
        .try_to_dense_by_chunks("multinomial fit design")
        .map_err(EstimationError::InvalidInput)?;

    // ── #715 real-data conditioning: standardize unpenalized parametric
    // columns. Raw-unit linear covariates (penguins `body_mass_g` ~ 4e3 grams)
    // inflate the joint Newton information by the squared column scale (a κ(H)
    // multiplier of ~s² ≈ 1e7 against the intercept), which is what turns the
    // near-separable LM-damped inner solve into a geometric grind that
    // exhausts its cycle budgets — the adapter-level face of "all REML startup
    // seeds rejected". Because these columns are UNPENALIZED (parametric terms
    // carry no default ridge, #749), the affine reparameterization
    // `x_j ↦ (x_j − m_j)/s_j` is EXACT for the whole criterion: the optimized
    // REML/LAML objective, the fitted η, the selected λ, and the separation
    // diagnostics are all invariant — only the conditioning of `H` changes.
    // Fitted coefficients are mapped back to raw units at repack below, so the
    // saved model and the (raw-design) predict path are untouched. Penalized
    // columns are left alone (a penalty makes the rescaling non-equivalent).
    // #2612: the RAW design, before the parametric standardization below, is the
    // basis the saved coefficients and the predict-time rebuild both live in, so
    // it is the one the posterior-predictive ratio must evaluate the likelihood
    // in. Snapshot it here rather than un-standardizing later: an inverse map
    // applied to a matrix is a second source of truth for the same rows.
    let raw_training_design = x_dense.clone();
    let parametric_standardization: Vec<(usize, f64, f64)> = {
        let p_total = x_dense.ncols();
        let mut penalized = vec![false; p_total];
        for bp in &design.penalties {
            for col in bp.col_range.clone() {
                if col < p_total {
                    penalized[col] = true;
                }
            }
        }
        let has_intercept = !design.intercept_range.is_empty();
        let n_rows = x_dense.nrows().max(1) as f64;
        let mut standardized = Vec::new();
        for (_, range) in &design.linear_ranges {
            for col in range.clone() {
                if col >= p_total || penalized[col] {
                    continue;
                }
                let column = x_dense.column(col);
                let mean = column.sum() / n_rows;
                let var = column.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n_rows;
                let scale = var.sqrt();
                // Skip numerically constant columns. A spread inside the column
                // mean's own rounding band `γ_{n+1}·max|x|` is arithmetic, not
                // variation: there is no conditioning to gain, and the back-map
                // would divide by rounding.
                let magnitude = column.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                let spread_resolution =
                    gam_linalg::roundoff::accumulation_growth(x_dense.nrows() + 1) * magnitude;
                if !(scale.is_finite() && scale > spread_resolution) {
                    continue;
                }
                // Centering shifts mass onto the intercept; without one the
                // shift is not representable, so scale only.
                let center = if has_intercept { mean } else { 0.0 };
                for v in x_dense.column_mut(col).iter_mut() {
                    *v = (*v - center) / scale;
                }
                standardized.push((col, center, scale));
            }
        }
        standardized
    };
    // Preserve the per-smooth-term penalty block structure (#561): each smooth
    // term `t` contributes its own `P × P` penalty component (`Blockwise` with
    // `total_dim = P`, the term's local `S_t` embedded at its `col_range`), and
    // every active class block receives the FULL list. The outer REML/LAML loop
    // then selects an independent smoothing parameter λ_{a,t} per (class, term),
    // matching mgcv/VGAM. Pre-summing the terms into one fused `S` (the prior
    // behaviour) forced a single λ per class that scales `Σ_t S_t`, so one
    // shared λ had to over-smooth a rough term while under-smoothing a smooth
    // one — biasing any multi-term class-probability surface.
    let k = y_one_hot.ncols();
    let n_obs = y_one_hot.nrows();
    let penalty_scale = multinomial_formula_penalty_scale(k);
    let per_term_penalties: Vec<PenaltyMatrix> = design
        .penalties_as_penalty_matrix()
        .into_iter()
        .map(|penalty| scale_multinomial_formula_penalty(penalty, penalty_scale))
        .collect();

    // ── Custom-family driven REML/LAML path ───────────────────────────────
    // Each active class becomes one ParameterBlockSpec, all sharing X and the
    // per-term penalty list. `initial_log_lambdas` is seeded from the caller's
    // `init_lambda` (one entry per term).
    let design_arc = Arc::new(x_dense);
    let penalties_arc = Arc::new(per_term_penalties);
    let weights = resolve_multinomial_row_weights(data, config)?;
    if weights.len() != n_obs {
        crate::bail_invalid_estim!(
            "multinomial fit: weight column length {} != N = {n_obs}",
            weights.len()
        );
    }
    // #2612: the class index the posterior-predictive ratio appends its extra
    // row's label from. Read off the one-hot the fit itself validated, so the
    // two cannot disagree about which class a row is.
    let training_class_index: Vec<u32> = (0..n_obs)
        .map(|row| {
            let mut best = 0usize;
            for class in 1..k {
                if y_one_hot[[row, class]] > y_one_hot[[row, best]] {
                    best = class;
                }
            }
            best as u32
        })
        .collect();
    let training_weights = weights.clone();
    // First attempt runs the UNBIASED penalized-REML criterion (no Firth
    // shrinkage toward the uniform simplex); the Jeffreys/Firth proper prior is
    // armed conditionally below, only on separation evidence (#715/#753 — see
    // `multinomial_formula_separation_evidence`).
    let log_init = init_lambda.ln();
    let family = MultinomialFamily::new(
        y_one_hot.clone(),
        weights,
        k,
        design_arc.clone(),
        penalties_arc.clone(),
    )
    .map_err(EstimationError::InvalidInput)?
    .with_joint_jeffreys_term(false)
    // gam#1587: the per-block smooth penalties are emptied (the centered `M⊗S_t`
    // joint penalty is the sole smoothing carrier), so the `init_lambda` warm
    // start must seed the JOINT penalty's `initial_log_lambda` — the per-block
    // `initial_log_lambdas` loop below is now a no-op (empty per-block list).
    .with_initial_log_lambda(log_init);
    let mut blocks = family.build_block_specs();
    for spec_block in blocks.iter_mut() {
        for v in spec_block.initial_log_lambdas.iter_mut() {
            *v = log_init;
        }
    }

    // ── Convergence controls (#715, #1082, #4053) ─────────────────────────────
    // The inner joint-Newton gets the framework's production cycle budget
    // (`DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES`): near the simplex boundary the
    // softmax Fisher weight `W = diag(p) − ppᵀ` collapses, the LM-damped solve
    // converges only geometrically, and capping it at the caller's `max_iter`
    // (=50) left every outer evaluation unconverged (#715). `max_iter` is the
    // OUTER search depth.
    //
    // The caller's `tol` is the convergence target of BOTH levels, exactly as on
    // the bounded custom-family route. Neither level is clamped by a constant:
    // each certificate already stops at its own problem's resolution, which is
    // what a constant tuned on one fixture was standing in for.
    //  - Inner: the KKT target is `max(tol·(1 + max(‖∇L‖∞, ‖Sβ‖∞)), band)`,
    //    `band` the residual's own rounding band (#2812, #2976), with the
    //    returned-mode settling certificate (#2977) at the stall. A
    //    near-separable fit whose residual sits in its rounding band certifies
    //    there; one whose residual sits above it is not stationary, and no
    //    looser constant makes it so.
    //  - Outer: the per-coordinate stationarity bands `tol·(1 + s_j)` with
    //    their arithmetic floor, and the Newton-decrement certificate against
    //    the criterion's statistical resolution `τ_stat = 1/(2n)` (#2954) — the
    //    certificate that ends a search on a flat REML ridge, where a
    //    relative-cost plateau would only have declared it ended.
    let outer_max_iter = max_iter.max(1);
    let inner_tol = tol;
    let outer_tol = tol;

    let options = BlockwiseFitOptions {
        inner_max_cycles: crate::custom_family::DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES,
        inner_tol,
        outer_max_iter,
        outer_tol,
        // The design/penalty spectrum determines the smoothing domain. A
        // sample-count floor changes the statistical fit and is not a prior.
        rho_lower_bound: None,
        // #1101: compute the joint Laplace posterior covariance `H⁻¹` (and the
        // influence matrix `F = H⁻¹ X'WX`) at the converged mode so the saved
        // model can surface delta-method per-class probability standard errors
        // and Wald smooth-term p-values. The driver factorizes the penalized
        // Hessian during the inner solve regardless; this only asks it to keep
        // and invert the factor instead of discarding it.
        compute_covariance: true,
        ..BlockwiseFitOptions::default()
    };
    Ok(PenalizedMultinomialFormulaParts {
        family,
        blocks,
        options,
        spec,
        design,
        class_levels,
        parametric_standardization,
        penalties_arc,
        raw_training_design,
        training_class_index,
        training_weights,
    })
}

/// The coupled joint penalty `S_λ = Σ_s λ_s M_s` at the selected smoothing
/// parameters, in the stacked class-major coordinates the joint covariance, the
/// influence matrix and the posterior-mean predictive all share.
///
/// # Why the penalty is measured on its own (#2612)
///
/// `S_λ` used to be a by-product of the influence-matrix reconstruction
/// (`F = I − H⁻¹S_λ`), which needs two things the penalty does not:
///
/// * **at least one penalty component.** A wholly parametric multinomial —
///   `y ~ x1 + x2`, the shape both `quality_vs_statsmodels_multinomial` arms
///   fit — has none, so `S_λ` is the **zero operator**: a value, not an
///   absence. Reading it off a reconstruction that returns `None` on
///   `n_components == 0` turned "this model is unpenalized" into "this model
///   has no penalty operator", and the predictive then refused to publish any
///   parametric multinomial fit at all;
/// * **the joint posterior covariance `H⁻¹`.** That is a different measurement
///   of a different object. Conditioning the penalty's availability on it makes
///   a covariance failure surface as a missing penalty, naming the wrong one of
///   the two.
///
/// So the operator is assembled here from the family's own equivariant specs
/// and the selected `λ`, and every consumer reads THIS matrix — the influence
/// matrix and the published payload cannot describe different penalties.
///
/// # Basis
///
/// The specs live in the FITTED (standardized-parametric) basis, which is also
/// the basis of `training_design`'s penalized columns: the standardization
/// affine rescales parametric columns only and leaves every penalized column
/// identity-mapped, and `S_λ` is exactly zero outside the penalized columns. So
/// `A⁻ᵀS_λA⁻¹ = S_λ` and the published operator pairs with the raw design
/// without a change of variables. A penalty that ever reached a standardized
/// column would break that identity, which is why the zero-outside-penalized
/// structure is a property of the specs and not an assumption made here.
///
/// # Refusals
///
/// Only genuine inconsistencies: a selected-λ vector that does not match the
/// spec list, a spec of the wrong dimension, or λ reported for a model with
/// nothing to apply them to. Each of those is a disagreement between two parts
/// of the same fit, not a capability the fit lacks.
fn multinomial_joint_penalty_operator(
    joint_specs: &[gam_problem::JointPenaltySpec],
    joint_log_lambdas: Option<&Array1<f64>>,
    n_components: usize,
    expected_joint: usize,
) -> Result<Array2<f64>, EstimationError> {
    let mut s_lambda = Array2::<f64>::zeros((expected_joint, expected_joint));
    if n_components == 0 {
        let reported = joint_log_lambdas.map_or(0, |jll| jll.len());
        if reported != 0 || !joint_specs.is_empty() {
            crate::bail_invalid_estim!(
                "multinomial REML reported {reported} selected smoothing parameter(s) and {} \
                 coupled penalty spec(s) for a model carrying no penalty component; there is \
                 nothing for them to multiply",
                joint_specs.len(),
            );
        }
        // No penalized component exists, so the penalized log-posterior IS the
        // log-likelihood and the penalty is exactly zero.
        return Ok(s_lambda);
    }
    let jll = joint_log_lambdas.ok_or_else(|| {
        EstimationError::InvalidInput(format!(
            "multinomial REML converged with {n_components} penalty component(s) but surfaced no \
             selected joint smoothing parameters"
        ))
    })?;
    if jll.len() != joint_specs.len() || joint_specs.len() % n_components != 0 {
        crate::bail_invalid_estim!(
            "multinomial REML selected {} smoothing parameter(s) against {} coupled penalty \
             spec(s) over {n_components} component(s)",
            jll.len(),
            joint_specs.len(),
        );
    }
    for (spec, &log_lambda) in joint_specs.iter().zip(jll.iter()) {
        if spec.matrix.nrows() != expected_joint || spec.matrix.ncols() != expected_joint {
            crate::bail_invalid_estim!(
                "multinomial REML coupled penalty spec is {}x{}, expected \
                 {expected_joint}x{expected_joint}",
                spec.matrix.nrows(),
                spec.matrix.ncols(),
            );
        }
        s_lambda.scaled_add(log_lambda.exp(), &spec.matrix);
    }
    Ok(s_lambda)
}

pub fn fit_penalized_multinomial_formula(
    request: &MultinomialFitRequest<'_>,
) -> Result<MultinomialSavedModel, EstimationError> {
    let invalid = |error: crate::fit_orchestration::WorkflowError| {
        EstimationError::InvalidInput(error.to_string())
    };
    let rows = crate::fit_orchestration::drop_zero_weight_rows(request.data, request.config)
        .map_err(invalid)?;
    let automatic = crate::fit_orchestration::expand_automatic_fit_formula(
        request.formula,
        &rows,
        request.config,
    )
    .map_err(invalid)?;
    let request = &MultinomialFitRequest {
        data: &rows,
        formula: &automatic.formula,
        ..*request
    };
    let PenalizedMultinomialFormulaParts {
        family,
        blocks,
        options,
        spec,
        design,
        class_levels,
        parametric_standardization,
        penalties_arc,
        raw_training_design,
        training_class_index,
        training_weights,
    } = penalized_multinomial_formula_parts(request)?;
    let MultinomialFitRequest {
        data,
        formula,
        config,
        ..
    } = *request;
    let m = family.active_classes();
    // ── Conditional Firth/Jeffreys engagement (#715 arm (b) / #753) ──────────
    // Attempt 1: the unbiased criterion (Jeffreys disarmed above). If the
    // returned mode is converged, finite, and interior, it is the exact penalized-REML
    // optimum with zero Firth bias — accept it (this is the synthetic-arm /
    // interior-data path, #715 arm (a)). If the solve FAILS (e.g. the
    // (quasi-)separated penguins geometry where `(H + S_λ)v ≈ 0` along
    // penalty-null directions for EVERY ρ rejects every REML startup seed) or
    // returns a non-finite artifact, that is direct separation evidence:
    // re-solve once with the full-span Jeffreys/Firth proper prior armed, which
    // supplies the O(1) curvature on the quotient-null subspace that smoothing
    // parameters mathematically cannot (`Sv = 0` ⇒ λ never touches `v`). The
    // Firth refit is the accepted result only when the unbiased formula solve
    // failed, did not converge on its full budget, or blew up; finite
    // formula-path logits can be large on valid near-separated optima and
    // should not be shrunk toward the uniform simplex once the unbiased outer
    // solve has actually certified.
    //
    // BOTH solves run on the caller's own `outer_max_iter` (#2612). The probe
    // used to run under `outer_max_iter.min(MULTINOMIAL_UNBIASED_PROBE_OUTER_MAX_ITER)`
    // — a 20-iteration ceiling introduced as a bare one-line `perf(#1082)` change
    // (`8d9a7b53b`, no test, no measurement) — while EVERY `Err` from it was
    // routed below as separation evidence. Those two decisions are not
    // independent: SPEC forbids minting a fit from an exhausted budget, so an
    // outer search stopped by that ceiling returns `RemlDidNotConverge`, and the
    // ceiling could therefore convert "this probe was still descending when I
    // stopped it" into "the data separate" — and from there into a proper prior
    // that shrinks the published probabilities toward the uniform simplex `1/K`.
    //
    // Nor was the ceiling saving work where it was honest. If the probe certifies
    // within its budget the ceiling is a no-op: the search stops on its own
    // certificate either way. The ONLY runs it shortened are the ones where it
    // stopped a still-descending search — exactly the runs whose verdict it
    // changed. Its entire benefit was co-extensive with the misdecision. SPEC:
    // "Wall-clock time budgets and deadlines are never allowed, except in tests.
    // In general, do not paper over solver issues."
    //
    // The FINAL accepted Firth/Jeffreys refit likewise runs to the caller's full
    // outer budget: it is the result we ship, so it must reach the genuine REML
    // optimum, not a truncated iterate. The near-separable penguin refit that
    // motivated #1082's wall-clock concern is halted honestly at its true bound
    // optimum by the KKT-stationary-at-bound guard (`CostStallGuard`, #1082 /
    // 64711ed82) and the Newton-decrement residual certificate (363af9b56 /
    // 2c9580b1f): on separable data the outer ARC certifies and stops early on
    // its own, so no artificial iteration cap is needed to land in budget. On
    // non-separable data (e.g. the `vgam_smooth_by_factor` double-penalty arm)
    // the refit needs the caller's full budget to converge, which a `.min(20)`
    // cap would cut off — accepting a non-converged fit, which is dishonest.
    let unbiased_probe_options = &options;
    let firth_refit_options = &options;

    // The coupled penalty specs, built ONCE. They depend only on the family's
    // term structure, not on λ, so the same list serves the separation
    // certificate below (at the probe's selected λ) and the published `S_λ` at
    // the shipped fit's λ — the two cannot describe different penalty families.
    let n_penalty_components = penalties_arc.len();
    let joint_specs = if n_penalty_components == 0 {
        Vec::new()
    } else {
        family.equivariant_class_penalty_specs().map_err(|error| {
            EstimationError::InvalidInput(format!(
                "multinomial REML could not rebuild the coupled joint penalty: {error}"
            ))
        })?
    };

    let run_firth_refit =
        |evidence: String,
         measured_span: Option<std::sync::Arc<Array2<f64>>>,
         warm_start: Option<(&[ParameterBlockState], Option<&Array1<f64>>)>| {
            // The span the certificate MEASURED travels into the refit with the
            // verdict it justified (#2612). `None` leaves the derived
            // `ker(S_lambda)` route in place, which is what a degenerate mode gets.
            let mut firth_family = family
                .clone()
                .with_joint_jeffreys_term(true)
                .with_joint_jeffreys_span(measured_span);
            let mut firth_blocks = blocks.clone();
            if let Some((states, log_lambdas)) = warm_start {
                if states.len() != firth_blocks.len() {
                    return Err(EstimationError::InvalidInput(format!(
                        "multinomial Firth warm start has {} coefficient blocks, expected {}",
                        states.len(),
                        firth_blocks.len()
                    )));
                }
                for (block, state) in firth_blocks.iter_mut().zip(states) {
                    if state.beta.len() != block.design.ncols() {
                        return Err(EstimationError::InvalidInput(format!(
                            "multinomial Firth warm-start block '{}' has {} coefficients, expected {}",
                            block.name,
                            state.beta.len(),
                            block.design.ncols()
                        )));
                    }
                    if state.beta.iter().any(|value| !value.is_finite()) {
                        return Err(EstimationError::InvalidInput(format!(
                            "multinomial Firth warm-start block '{}' contains non-finite coefficients",
                            block.name
                        )));
                    }
                    block.initial_beta = Some(state.beta.clone());
                }
                if let Some(log_lambdas) = log_lambdas {
                    if log_lambdas.iter().any(|value| !value.is_finite()) {
                        return Err(EstimationError::InvalidInput(
                            "multinomial Firth warm start contains non-finite log-lambdas"
                                .to_string(),
                        ));
                    }
                    firth_family =
                        firth_family.with_joint_initial_log_lambdas(log_lambdas.to_vec());
                }
            }
            log::debug!(
                "multinomial REML: arming the Jeffreys/Firth proper prior — separation evidence: \
             {evidence}"
            );
            fit_custom_family_with_rho_prior(
                &firth_family,
                &firth_blocks,
                firth_refit_options,
                gam_problem::RhoPrior::Flat,
            )
            .map_err(|err| {
                EstimationError::InvalidInput(format!(
                    "multinomial REML: Firth/Jeffreys-armed refit (separation evidence: \
                 {evidence}) failed: {err}"
                ))
            })
        };

    // The separation scans walk the full P×M logit block, so they are evaluated
    // ONCE into a binding and branched on, rather than recomputed in both a match
    // guard and its arm (three to four full logit walks per fit on the hot
    // near-separable path).
    let probe_attempt = fit_custom_family_with_rho_prior(
        &family,
        &blocks,
        unbiased_probe_options,
        gam_problem::RhoPrior::Flat,
    );
    // The evidence that armed the proper prior, or `None` when the unbiased
    // penalized-REML criterion was accepted. This is a FACT ABOUT THE FIT — the
    // two branches publish different estimands (the unbiased mode versus the
    // Firth-biased one) — so it is carried to the payload rather than living only
    // in a log line the caller never sees.
    let (fit, separation_evidence) = match probe_attempt {
        Ok(probe_fit) => {
            let identifiable_span = probe_fit
                .geometry
                .as_ref()
                .ok_or_else(|| {
                    EstimationError::InvalidInput(
                        "multinomial unbiased fit omitted its certified coefficient geometry"
                            .to_string(),
                    )
                })?
                .coefficient_gauge
                .t_full
                .view();
            // #2612: a model with NO penalty component selects no smoothing
            // parameter, so `joint_log_lambdas` is legitimately absent — the same
            // "no penalty is a value, not an absence" the joint-penalty operator
            // carries. Only a PENALIZED probe that reached a certified optimum
            // without surfacing its own selected λ is a broken fit, and only that
            // is refused. The certificate below needs those λ to form the
            // curvature the mode actually sits in, so the check comes first.
            let joint_log_lambdas = probe_fit.artifacts.joint_log_lambdas.as_ref();
            if joint_log_lambdas.is_none() && n_penalty_components != 0 {
                return Err(EstimationError::InvalidInput(format!(
                    "multinomial unbiased fit carries {n_penalty_components} penalty \
                     component(s) but omitted its converged joint log-lambdas"
                )));
            }
            let separation = multinomial_formula_penalized_separation_evidence(
                &family,
                &blocks,
                &probe_fit.block_states,
                identifiable_span,
                &joint_specs,
                n_penalty_components,
                joint_log_lambdas,
            )
            .map_err(|error| {
                EstimationError::InvalidInput(format!(
                    "multinomial REML separation certification failed: {error}"
                ))
            })?;
            match separation {
                None => {
                    // Fit existence proves both optimization layers certified; no
                    // post-hoc convergence flag is needed.
                    log::debug!(
                        "multinomial REML: unbiased criterion accepted (no separation evidence; \
                         Jeffreys/Firth prior disarmed)"
                    );
                    (probe_fit, None)
                }
                Some(certificate) => {
                    let MultinomialSeparationCertificate {
                        evidence,
                        measured_span,
                    } = certificate;
                    // A certified unbiased optimum can still exhibit separation;
                    // use the already-computed mode and rho as the exact Firth
                    // continuation seed. The objectives differ only by the smooth
                    // Jeffreys term, so restarting from zero would discard the
                    // strongest available local information and repeat the whole
                    // unbiased path.
                    let refit = run_firth_refit(
                        evidence.clone(),
                        measured_span,
                        Some((&probe_fit.block_states, joint_log_lambdas)),
                    )?;
                    (refit, Some(evidence))
                }
            }
        }
        Err(err) => {
            // Ruling (b) (#979): a refusal arms the proper prior only when it carries
            // typed evidence that the unbiased objective has no finite stationary point
            // with positive-definite information on the identified span. A search that
            // ended on its budget, or on any other refusal, proves nothing about
            // separation, and arming on it would ship the Firth-biased estimand for a
            // solver outcome (#1082 #29).
            let Some(typed) = err.jeffreys_arming_evidence() else {
                return Err(EstimationError::CustomFamily(err));
            };
            let evidence = format!(
                "the unbiased criterion refused with typed arming evidence {typed:?}: {err}"
            );
            // No certified mode, so no measured span: the derived
            // `ker(S_lambda)` route stands.
            let refit = run_firth_refit(evidence.clone(), None, None)?;
            (refit, Some(evidence))
        }
    };
    if let Some(err) = multinomial_formula_separation_diagnostic(
        fit.inner_cycles,
        fit.outer_iterations,
        &fit.block_states,
    ) {
        return Err(err);
    }

    // ── Repack coefficients (P, K-1) from per-block β vectors ─────────────
    if fit.blocks.len() != m {
        crate::bail_invalid_estim!(
            "multinomial REML: expected {m} fitted blocks (K-1), got {}",
            fit.blocks.len()
        );
    }
    let p_per_class = fit.blocks[0].beta.len();
    let mut coefficients_active = Array2::<f64>::zeros((p_per_class, m));
    for (a, block) in fit.blocks.iter().enumerate() {
        if block.beta.len() != p_per_class {
            crate::bail_invalid_estim!(
                "multinomial REML: block {a} has {} coefs, expected {p_per_class}",
                block.beta.len()
            );
        }
        for i in 0..p_per_class {
            coefficients_active[[i, a]] = block.beta[i];
        }
    }
    // Map the standardized-column coefficients back to raw units (the exact
    // inverse of the conditioning reparameterization above): β_raw = b/s, with
    // the centering mass `Σ_j b_j·m_j/s_j` returned to the intercept.
    if !parametric_standardization.is_empty() {
        let intercept_col = design.intercept_range.clone().next();
        for a in 0..m {
            let mut intercept_adjust = 0.0;
            for &(col, center, scale) in &parametric_standardization {
                if col < p_per_class {
                    let raw = coefficients_active[[col, a]] / scale;
                    coefficients_active[[col, a]] = raw;
                    intercept_adjust += raw * center;
                }
            }
            if let Some(i0) = intercept_col
                && i0 < p_per_class
            {
                coefficients_active[[i0, a]] -= intercept_adjust;
            }
        }
    }
    // Flatten every (class, term) smoothing parameter in block-major order
    // (class 0's terms, then class 1's, …). With per-term penalties each block
    // now carries one λ per smooth term, so a single λ per class would discard
    // the independent per-term selection that fixes #561. `lambdas_per_block`
    // segments the flat vector by class so callers can recover per-term λ.
    let expected_joint = p_per_class.checked_mul(m).ok_or_else(|| {
        EstimationError::InvalidInput(
            "multinomial posterior covariance dimension overflowed usize".to_string(),
        )
    })?;
    // ── The penalty operator, measured once (#2612) ──────────────────────────
    // `S_λ` is a fact about the fit in its own right: the influence-matrix
    // reconstruction below and the published predictive payload both read THIS
    // matrix, so they cannot describe different penalties, and a model with no
    // penalized term publishes the zero operator it has instead of being refused
    // for not having one. See `multinomial_joint_penalty_operator`.
    //
    // `joint_specs` was built once above the probe (it is λ-independent) and is
    // the same list the separation certificate formed `H + S_λ` from, so the
    // arming decision, the influence matrix and the published payload all read
    // one penalty family. Under the equivariant carrier this is K per-class specs
    // per term, grouped term-major (`s = t·K + c`); the K = 2 degenerate arm
    // returns one shared centered spec per term.
    let joint_penalty = multinomial_joint_penalty_operator(
        &joint_specs,
        fit.artifacts.joint_log_lambdas.as_ref(),
        n_penalty_components,
        expected_joint,
    )?;
    // ── gam#1587/#561 joint-penalty reconstruction ───────────────────────────
    // Under the #1587 centered-metric architecture every active class block
    // leaves its per-block penalty list EMPTY — the entire fit's smoothing rides
    // on a single full-width JOINT penalty `S_λ = Σ_t λ_t (M ⊗ S_t)` whose one
    // shared `λ_t` per smooth component is selected by the outer REML loop and
    // surfaced on `fit.artifacts.joint_log_lambdas`. So `fit.blocks[a].lambdas`
    // is `[]`, the inference layer's per-block trace channel is empty, and the
    // older per-block reporting (`lambdas_per_block = [0, 0]`, `edf_per_class =
    // None`, …) collapsed (#561 reopen).
    //
    // Reconstruct the per-(class, component) λ and the influence-matrix EDF
    // directly from the selected joint `λ_t` and the COUPLED penalty
    // `S_λ = Σ_t λ_t (M ⊗ S_t)` (NOT a block-diagonal `Σ_t λ_{a,t} S_t`: the
    // centered metric `M` couples classes off the block diagonal, so a
    // block-diagonal `S_λ` would mis-state both the influence matrix and every
    // trace). With `H⁻¹ = fit.covariance_conditional` now assembled WITH the
    // joint penalty (the `compute_joint_covariance` fix), the influence matrix is
    // exactly `F = I − H⁻¹ S_λ`, its per-class diagonal-block trace is the honest
    // per-class EDF, and `Σ_a edf_a = tr(F) = edf_total`.
    let joint_recon = fit.artifacts.joint_log_lambdas.as_ref().and_then(|jll| {
        let n_components = n_penalty_components;
        if n_components == 0 {
            return None;
        }
        // `joint_specs` is the list `joint_penalty` was assembled from, so the
        // influence matrix and the published operator cannot describe different
        // penalties.
        if jll.len() != joint_specs.len() || joint_specs.len() % n_components != 0 {
            return None;
        }
        let specs_per_term = joint_specs.len() / n_components;
        let hinv = fit
            .covariance_conditional
            .as_ref()
            .filter(|c| c.nrows() == expected_joint && c.ncols() == expected_joint)?;
        let lam: Vec<f64> = jll.iter().map(|&l| l.exp()).collect();
        // Per-spec `H⁻¹ M_s` (full mp×mp), reused for both the joint influence
        // matrix and the per-(class, component) trace decomposition.
        let mut hinv_st: Vec<Array2<f64>> = Vec::with_capacity(joint_specs.len());
        for spec in &joint_specs {
            if spec.matrix.nrows() != expected_joint || spec.matrix.ncols() != expected_joint {
                return None;
            }
            hinv_st.push(hinv.dot(&spec.matrix));
        }
        // F = I − H⁻¹ S_λ = I − Σ_s λ_s H⁻¹ M_s.
        let mut f = Array2::<f64>::eye(expected_joint);
        for (s, hs) in hinv_st.iter().enumerate() {
            f.scaled_add(-lam[s], hs);
        }
        // Per-class diagonal-block trace of F (the honest per-class EDF), and
        // the per-(class, component) penalty trace
        // `tr_{a,t} = Σ_{c∈term t} λ_{t,c} · Σ_{i∈class a} (H⁻¹ M_{t,c})[i,i]`
        // for the per-penalty EDF rollup.
        let mut edf_per_class = Vec::with_capacity(m);
        // class-major per-penalty EDF (class 0's components, then class 1's, …),
        // aligned 1:1 with the flat per-(class, component) λ report below.
        let mut edf_per_penalty = Vec::with_capacity(m * n_components);
        for a in 0..m {
            let base = a * p_per_class;
            let mut class_trace = 0.0_f64;
            for t in 0..n_components {
                let mut tr_at = 0.0_f64;
                for c in 0..specs_per_term {
                    let s = t * specs_per_term + c;
                    let mut tr = 0.0_f64;
                    for i in 0..p_per_class {
                        tr += hinv_st[s][[base + i, base + i]];
                    }
                    tr_at += lam[s] * tr;
                }
                class_trace += tr_at;
                // A single component's per-class trace EDF `rank(S_t) − tr_{a,t}`,
                // bounded by its local rank (≤ p_per_class). Derive rank(S_t)
                // from the spec's MEASURED nullity (per-class spec: rank =
                // m·p − nullspace_dim; shared centered spec: m·rank), so the
                // reporting rank matches the pseudo-logdet rank exactly.
                let spec0 = &joint_specs[t * specs_per_term];
                let joint_rank = expected_joint - spec0.nullspace_dim;
                let rank_t = if specs_per_term > 1 {
                    joint_rank as f64
                } else {
                    (joint_rank as f64) / (m as f64)
                };
                edf_per_penalty.push((rank_t - tr_at).clamp(0.0, p_per_class as f64));
            }
            edf_per_class.push((p_per_class as f64 - class_trace).clamp(0.0, p_per_class as f64));
        }
        // Per-(class, component) λ report, class-major. Under the equivariant
        // carrier the smoothing applied to active class `a`'s centered function
        // for term `t` is its own `λ_{t,c=a}` (spec index `t·K + a`); under the
        // K = 2 shared arm every class reports the one `λ_t`.
        let mut lam_flat = Vec::with_capacity(m * n_components);
        for a in 0..m {
            for t in 0..n_components {
                let s = if specs_per_term > 1 {
                    t * specs_per_term + a
                } else {
                    t
                };
                lam_flat.push(lam[s]);
            }
        }
        Some((f, edf_per_class, edf_per_penalty, n_components, lam_flat))
    });

    // Flatten every (class, component) smoothing parameter in class-major order.
    // Under the equivariant joint-penalty architecture each active class `a`
    // reports its own `λ_{t,a}` per term (the per-class centered penalties;
    // the K = 2 degenerate arm replicates the shared `λ_t`), so the flat vector
    // is class-major with `lambdas_per_block = [n_components; K-1]`. When the
    // joint reconstruction is unavailable (legacy fixed-λ path or absent
    // covariance) fall back to the raw — now empty — per-block λ lists.
    let (lambdas_per_block, lambdas_flat): (Vec<usize>, Vec<f64>) = match joint_recon.as_ref() {
        Some((_, _, _, n_components, lam_flat)) => {
            let per_block = vec![*n_components; m];
            (per_block, lam_flat.clone())
        }
        None => {
            let per_block: Vec<usize> = fit.blocks.iter().map(|b| b.lambdas.len()).collect();
            let flat: Vec<f64> = fit
                .blocks
                .iter()
                .flat_map(|b| b.lambdas.iter().copied())
                .collect();
            (per_block, flat)
        }
    };
    // Per-active-class effective degrees of freedom, length `K-1`, summing to
    // the model `edf_total`. The REML inference block reports `edf_by_block` as
    // ONE entry per *penalty block* (per (class, term, penalty)), each computed
    // as `rank(S_kk) − tr(H⁻¹ λ_kk S_kk)`. That per-block sum OVER-COUNTS the
    // model EDF whenever several penalties share one coefficient range — a
    // double-penalty / te / ti / adaptive smooth has ≥2 penalty blocks over the
    // same columns, so `Σ_kk rank(S_kk) > p` and `Σ_kk edf_by_block > edf_total`
    // (the observed ~79 for a ~24-coefficient model). Handing that raw per-block
    // vector out as the documented length-(K-1) per-class EDF is therefore both
    // the wrong LENGTH (it is `Σ_a n_blocks_a`, not `K-1`) and an over-count.
    //
    // The honest per-class EDF is the influence-matrix trace over each class's
    // coefficient block. Classes occupy DISJOINT `p_per_class`-wide coefficient
    // ranges, and the per-block traces `tr_kk = tr(H⁻¹ λ_kk S_kk)` are additive
    // (no rank double-counting), so class `a`'s EDF is
    // `p_per_class − Σ_{kk ∈ class a} tr_kk`, and `Σ_a edf_a = m·p_per_class −
    // Σ_kk tr_kk = p − Σ tr_kk = edf_total` exactly. Segment the block-major
    // `penalty_block_trace` by `lambdas_per_block` (the same per-class λ-count
    // segmentation `lambdas_flat` uses). Fall back to `None` when the trace
    // channel is unavailable or mis-shaped (legacy fixed-λ path), exactly as the
    // raw `edf_by_block` map did before.
    let edf_per_class = joint_recon
        .as_ref()
        .map(|(_, epc, _, _, _)| epc.clone())
        .or_else(|| {
            // Legacy per-block trace path (fixed-λ / pre-#1587 fits whose
            // smoothing is still carried per block). Segment the block-major
            // `penalty_block_trace` by `lambdas_per_block`, exactly as before.
            fit.inference.as_ref().and_then(|info| {
                let traces = &info.penalty_block_trace;
                if traces.len() != lambdas_per_block.iter().sum::<usize>() {
                    return None;
                }
                let mut per_class = Vec::with_capacity(m);
                let mut cursor = 0usize;
                for &n_blocks in &lambdas_per_block {
                    let class_trace: f64 = traces[cursor..cursor + n_blocks].iter().sum();
                    per_class
                        .push((p_per_class as f64 - class_trace).clamp(0.0, p_per_class as f64));
                    cursor += n_blocks;
                }
                Some(per_class)
            })
        });
    // Per-PENALTY EDF: the inference layer's `edf_by_block` is already the
    // clamped per-penalty-block trace EDF `rank(S_k) − λ_k·tr(H⁻¹ S_k)`, one
    // entry per smoothing parameter and block-major aligned 1:1 with the flat
    // `lambdas`. Surface it verbatim (guarding only on the length contract) so
    // consumers can inspect per-(class, term, penalty) collapse onto the null
    // space — a signal the per-class EDF SUM hides. This is NOT a per-class
    // total: with double-penalty smooths `Σ_k rank(S_k) > p_per_class`, so the
    // entries deliberately need not sum to the model EDF (the per-class field
    // carries that contract instead).
    let edf_per_penalty = joint_recon
        .as_ref()
        .map(|(_, _, epp, _, _)| epp.clone())
        .or_else(|| {
            // Legacy per-block path: the inference layer's `edf_by_block` is
            // already the clamped per-penalty-block trace EDF, aligned 1:1 with
            // the flat `lambdas`.
            fit.inference.as_ref().and_then(|info| {
                if info.edf_by_block.len() != lambdas_flat.len() {
                    return None;
                }
                Some(
                    info.edf_by_block
                        .iter()
                        .map(|&e| e.max(0.0))
                        .collect::<Vec<f64>>(),
                )
            })
        });
    let coefficients_flat: Vec<f64> = coefficients_active.iter().copied().collect();

    // #1101: surface the joint Laplace posterior covariance `H⁻¹` (block-ordered
    // [β_0; …; β_{K-2}]) and the influence matrix `F = H⁻¹ X'WX` the REML driver
    // computed at the converged mode. These power the predict path's delta-method
    // per-class probability standard errors and the summary's Wald smooth-term
    // tests. The joint matrices are `(P·M)×(P·M)`. The covariance is mapped back
    // to RAW units (see below) so it pairs with the raw predict design; the
    // influence is kept in the fitted basis (the Wald table only slices penalized
    // columns, which the standardization affine leaves identity-mapped).
    // The joint Hessian (and thus `H⁻¹`) was assembled in the STANDARDIZED
    // parametric basis used during fitting, while the saved coefficients and the
    // raw predict design are in raw units. Map the covariance to raw units with
    // the same exact affine reparameterization `β_raw = A β_std`: for each
    // standardized parametric column `col`, `β_raw[col] = β_std[col]/scale` and
    // the intercept absorbs `−Σ_col (center/scale)·β_std[col]`. So `A = I` except
    // `A[col,col] = 1/scale` and `A[i0,col] = −center/scale`, replicated
    // block-diagonally per active class, and `Cov_raw = A Cov_std Aᵀ`. With no
    // standardization (`parametric_standardization` empty) `A = I` and this is a
    // no-op. The smooth-term (penalized) columns are untouched by `A`, so the
    // Wald table's per-term blocks are identical in both bases.
    let intercept_col0 = design.intercept_range.clone().next();
    let build_per_class_affine = |amat: &mut Array2<f64>| {
        for &(col, center, scale) in &parametric_standardization {
            if col >= p_per_class {
                continue;
            }
            amat[[col, col]] = 1.0 / scale;
            if let Some(i0) = intercept_col0
                && i0 < p_per_class
            {
                amat[[i0, col]] = -center / scale;
            }
        }
    };
    // One raw-unit map, used by BOTH joint covariance-frame matrices. `C` lives
    // in the same lifted frame as `V_cond` (it is assembled against it — see
    // `BlockwiseFitAssembly::smoothing_corrected`), so it must take the same
    // congruence; mapping only one of the pair would publish `V_cond + C` in two
    // different parameterizations.
    let to_raw_units = |matrix_std: &Array2<f64>| -> Vec<f64> {
        if parametric_standardization.is_empty() {
            return matrix_std.iter().copied().collect::<Vec<f64>>();
        }
        // Block-diagonal joint A (same per active class).
        let mut a_joint = Array2::<f64>::eye(expected_joint);
        let mut a_class = Array2::<f64>::eye(p_per_class);
        build_per_class_affine(&mut a_class);
        for a in 0..m {
            let base = a * p_per_class;
            for i in 0..p_per_class {
                for j in 0..p_per_class {
                    a_joint[[base + i, base + j]] = a_class[[i, j]];
                }
            }
        }
        let raw = a_joint.dot(matrix_std).dot(&a_joint.t());
        raw.iter().copied().collect::<Vec<f64>>()
    };
    let coefficient_covariance_flat = fit
        .covariance_conditional
        .as_ref()
        .filter(|c| c.nrows() == expected_joint && c.ncols() == expected_joint)
        .map(|cov_std| to_raw_units(cov_std))
        .ok_or_else(|| {
            EstimationError::InvalidInput(format!(
                "multinomial REML converged without the required {expected_joint}x{expected_joint} joint posterior covariance"
            ))
        })?;
    // gam#2612: the same fit already computed the first-order ρ-uncertainty
    // correction `C = J·Var(ρ̂)·Jᵀ` (#2346) and published it on the inference
    // block; every other family in the library carries it onto its predict
    // surface and this one dropped it at the read boundary, which is what made
    // every multinomial band conditional-on-λ̂ and the standing coverage gate
    // for the mean-probability band anti-conservative. A mis-shaped correction
    // is a typed absence rather than an error: the conditional definition is
    // still a correct answer to a narrower question, and the consumers say which
    // one they used.
    // The fit's own terminal precision `H + S_λ + H_Φ + completion`, the matrix
    // `compute_joint_posterior` certified and inverted (#1082). It is a precision,
    // so the affine map pulls it back as `A⁻ᵀ T A⁻¹` rather than pushing it forward.
    // `A⁻¹` is closed-form: `β_std[col] = scale·β_raw[col]`, and the intercept returns
    // the centering mass, `β_std[i0] = β_raw[i0] + Σ_col center·β_raw[col]`.
    let terminal_precision_flat = if separation_evidence.is_some() {
        let geometry = fit.geometry.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput(
                "multinomial REML armed the Jeffreys/Firth prior but the fit carries no \
                 certified terminal geometry"
                    .to_string(),
            )
        })?;
        if !geometry.coefficient_gauge.is_identity() {
            crate::bail_invalid_estim!(
                "multinomial REML: the certified terminal precision sits in a reduced gauge, \
                 but multinomial blocks are locked to raw width"
            );
        }
        let precision_std = geometry.penalized_hessian.as_array();
        if precision_std.dim() != (expected_joint, expected_joint) {
            crate::bail_invalid_estim!(
                "multinomial REML certified a {}x{} terminal precision, expected \
                 {expected_joint}x{expected_joint}",
                precision_std.nrows(),
                precision_std.ncols(),
            );
        }
        if parametric_standardization.is_empty() {
            Some(precision_std.iter().copied().collect::<Vec<f64>>())
        } else {
            let mut inverse_class = Array2::<f64>::eye(p_per_class);
            for &(col, center, scale) in &parametric_standardization {
                if col >= p_per_class {
                    continue;
                }
                inverse_class[[col, col]] = scale;
                if let Some(i0) = intercept_col0
                    && i0 < p_per_class
                {
                    inverse_class[[i0, col]] = center;
                }
            }
            let mut inverse_joint = Array2::<f64>::eye(expected_joint);
            for a in 0..m {
                let base = a * p_per_class;
                for i in 0..p_per_class {
                    for j in 0..p_per_class {
                        inverse_joint[[base + i, base + j]] = inverse_class[[i, j]];
                    }
                }
            }
            let raw = inverse_joint.t().dot(precision_std).dot(&inverse_joint);
            Some(raw.iter().copied().collect::<Vec<f64>>())
        }
    } else {
        None
    };
    let smoothing_correction_flat = fit.inference.as_ref().and_then(|info| {
        info.smoothing_correction
            .as_ref()
            .filter(|c| c.nrows() == expected_joint && c.ncols() == expected_joint)
            .map(|c| to_raw_units(c))
    });
    // The influence matrix `F = H⁻¹ X'WX = H⁻¹(H − S_λ) = I − H⁻¹ S_λ`. The
    // exact-Newton multinomial blocks carry no IRLS pseudo-data, so the generic
    // inference path does not export `coefficient_influence`; reconstruct it
    // exactly here. Under the #1587 joint-penalty architecture the penalty is the
    // COUPLED centered metric `S_λ = Σ_t λ_t (M ⊗ S_t)` (off the class-block
    // diagonal), already assembled in `joint_recon` above, so reuse that exact
    // `F`. Only fall back to the legacy block-diagonal `Σ_t λ_{a,t} S_t`
    // reconstruction when the joint reconstruction is unavailable (pre-#1587
    // per-block fits whose class blocks still carry their own penalties).
    let coefficient_influence_flat = match joint_recon.as_ref() {
        Some((f, _, _, _, _)) => Some(f.iter().copied().collect::<Vec<f64>>()),
        None => fit
            .covariance_conditional
            .as_ref()
            .filter(|c| c.nrows() == expected_joint && c.ncols() == expected_joint)
            .and_then(|hinv| {
                if fit.blocks.len() != m {
                    return None;
                }
                // Joint S_λ (block-diagonal across active classes).
                let mut s_lambda = Array2::<f64>::zeros((expected_joint, expected_joint));
                for (a, block) in fit.blocks.iter().enumerate() {
                    if block.lambdas.len() != penalties_arc.len() {
                        return None;
                    }
                    let base = a * p_per_class;
                    for (t, pen) in penalties_arc.iter().enumerate() {
                        let lam = block.lambdas[t];
                        if lam == 0.0 {
                            continue;
                        }
                        let dense = pen.to_dense();
                        if dense.nrows() != p_per_class || dense.ncols() != p_per_class {
                            return None;
                        }
                        for i in 0..p_per_class {
                            for j in 0..p_per_class {
                                s_lambda[[base + i, base + j]] += lam * dense[[i, j]];
                            }
                        }
                    }
                }
                // F = I − H⁻¹ S_λ.
                let hinv_s = hinv.dot(&s_lambda);
                let mut f = Array2::<f64>::eye(expected_joint);
                f -= &hinv_s;
                Some(f.iter().copied().collect::<Vec<f64>>())
            }),
    };

    // Per-(smooth term) coefficient span within a single class block, deduped by
    // col_range: the #561 double-penalty migration emits two penalty blocks per
    // term sharing one col_range, and both are the term's structural penalties,
    // one variance component each in the score test.
    let mut smooth_term_spans: Vec<MultinomialSmoothTermSpan> = Vec::new();
    for (pen_idx, bp) in design.penalties.iter().enumerate() {
        let col_start = bp.col_range.start;
        let col_end = bp.col_range.end;
        if col_start >= col_end || col_end > p_per_class {
            continue;
        }
        let width = col_end - col_start;
        let local = if bp.local.dim() == (width, width) {
            bp.local.clone()
        } else {
            match &bp.op {
                Some(op) if op.dim() == width => op.as_dense(),
                _ => crate::bail_invalid_estim!(
                    "multinomial penalty {pen_idx} on columns {col_start}..{col_end} is neither a \
                     {width}x{width} block nor an operator of that dimension"
                ),
            }
        };
        let structural: Vec<f64> = local.iter().copied().collect();
        if let Some(span) = smooth_term_spans
            .iter_mut()
            .find(|s| s.col_start == col_start && s.col_end == col_end)
        {
            span.structural_penalties.push(structural);
            continue;
        }
        let label = design
            .penaltyinfo
            .get(pen_idx)
            .and_then(|info| info.termname.clone())
            .unwrap_or_else(|| format!("s{pen_idx}"));
        smooth_term_spans.push(MultinomialSmoothTermSpan {
            label,
            col_start,
            col_end,
            structural_penalties: vec![structural],
        });
    }

    // One descriptive label per penalty *component* within a single class block,
    // parallel to that block's λ slice (#1544). `design.penalties` is index-
    // parallel to every active class's `block.lambdas` (each block carries the
    // full per-component penalty list, validated above by
    // `block.lambdas.len() == penalties_arc.len()`), so iterating it in order
    // yields exactly `lambdas_per_block[0]` labels aligned with the per-block λ.
    // This is deliberately NOT deduped by col_range (unlike `smooth_term_spans`):
    // the double penalty's primary and null-space components share one col_range
    // but select independent λ, and each must keep its own label so the summary
    // renderer never collapses or drops a λ.
    let lambda_labels: Vec<String> = design
        .penalties
        .iter()
        .enumerate()
        .map(|(pen_idx, _)| penalty_component_label(design.penaltyinfo.get(pen_idx), pen_idx))
        .collect();

    // Unpenalized deviance read directly from the converged unpenalized
    // log-likelihood the rho-prior driver already computed (issue #348):
    // MultinomialFamily::evaluate sets FamilyEvaluation.log_likelihood =
    // log_lik(η, y) with no penalty term, and that value flows unchanged into
    // UnifiedFitResult.log_likelihood. This reproduces the legacy fixed-λ
    // path's `deviance = -2 · log_lik` contract bit-for-bit, so the previous
    // row-by-row η = Xβ rebuild and softmax recompute were pure dead work.
    let deviance = -2.0 * fit.log_likelihood;

    // #2612: the training frame and the penalty operator the posterior-mean
    // predictive needs. `joint_penalty` was measured above from the family's own
    // equivariant specs and the selected λ — the same matrix the influence
    // reconstruction consumed — so the payload and `F` cannot describe different
    // penalties, and an unpenalized model publishes the zero operator it has
    // rather than being refused for not having one.
    let joint_penalty_flat: Vec<f64> = joint_penalty.iter().copied().collect();
    if raw_training_design.ncols() != p_per_class {
        crate::bail_invalid_estim!(
            "multinomial REML: raw training design has {} columns but the fit reports \
             p_per_class = {p_per_class}",
            raw_training_design.ncols(),
        );
    }
    let training_rows = raw_training_design.nrows();
    let training_design_flat: Vec<f64> = raw_training_design.iter().copied().collect();
    let training_weights_flat: Vec<f64> = training_weights.iter().copied().collect();

    Ok(MultinomialSavedModel {
        formula: formula.to_string(),
        inference_notes: automatic.notes,
        class_levels: class_levels.clone(),
        reference_class_index: class_levels.len() - 1,
        resolved_termspec: spec,
        coefficients_flat,
        p_per_class,
        n_active_classes: m,
        training_schema: data.schema.clone(),
        training_table_kind: config.training_table_kind.clone(),
        lambdas: lambdas_flat,
        lambdas_per_block,
        iterations: fit.inner_cycles,
        separation_evidence,
        penalized_neg_log_likelihood: -fit.log_likelihood + 0.5 * fit.stable_penalty_term,
        deviance,
        edf_per_class,
        edf_per_penalty,
        coefficient_covariance_flat,
        smoothing_correction_flat,
        terminal_precision_flat,
        coefficient_influence_flat,
        smooth_term_spans,
        training_design_flat,
        training_rows,
        training_class_index,
        training_weights: training_weights_flat,
        joint_penalty_flat,
        lambda_labels,
    })
}

/// Replay the saved termspec to build the predict-time dense design `X` on a
/// fresh dataset. Columns are matched **by name** and factor levels **by label**,
/// so the predict frame need not reproduce the training column order, carry the
/// response column, or hold every training level. A level the fit has not seen is
/// refused, except in a `group()` term, where it has no deviation.
/// Shared by every multinomial predict path (probabilities, SE bands, and the
/// posterior-predictive replicate draws).
fn build_multinomial_predict_design(
    model: &MultinomialSavedModel,
    data: &EncodedDataset,
) -> Result<Array2<f64>, EstimationError> {
    // Only the columns a term reads are taken and encoded: the response and any
    // other column of the new table may be absent or hold anything (issue #803).
    let schema = &model.training_schema;
    let available = data.column_map();
    let mut read = Vec::<usize>::new();
    let realigned = model.resolved_termspec.remap_feature_columns(
        |index| -> Result<usize, EstimationError> {
            let column = schema.columns.get(index).ok_or_else(|| {
                EstimationError::InvalidInput(format!(
                    "multinomial predict: saved training column index {index} is out of bounds \
                     for {} training columns",
                    schema.columns.len()
                ))
            })?;
            let source = resolve_role_col(&available, &column.name, "feature")
                .map_err(|err| EstimationError::InvalidInput(err.to_string()))?;
            Ok(read.iter().position(|&seen| seen == source).unwrap_or_else(|| {
                read.push(source);
                read.len() - 1
            }))
        },
    )?;
    let selected = EncodedDataset {
        headers: read.iter().map(|&column| data.headers[column].clone()).collect(),
        values: data.values.select(ndarray::Axis(1), &read),
        schema: DataSchema {
            columns: read.iter().map(|&column| data.schema.columns[column].clone()).collect(),
        },
        column_kinds: read.iter().map(|&column| data.column_kinds[column]).collect(),
    };
    let specs = [&model.resolved_termspec];
    let training_headers: Vec<String> =
        schema.columns.iter().map(|column| column.name.clone()).collect();
    let policy = UnseenCategoryPolicy::encode_unknown_for_columns(random_effect_group_columns(
        &specs,
        &training_headers,
    ));
    let refuse =
        |err: DataError| EstimationError::InvalidInput(format!("multinomial predict: {err}"));
    let frame = project_encoded_to_schema(selected, schema, &policy).map_err(refuse)?;
    if let Some(unseen) = unseen_numeric_factor_levels(
        &specs,
        &training_headers,
        schema,
        &frame.headers,
        frame.values.view(),
    )
    .into_iter()
    .next()
    {
        return Err(refuse(unseen));
    }
    let design = build_term_collection_design(frame.values.view(), &realigned).map_err(|err| {
        EstimationError::InvalidInput(format!(
            "multinomial predict: rebuild design from saved termspec: {err}"
        ))
    })?;
    if design.affine_offset.iter().any(|value| *value != 0.0) {
        crate::bail_invalid_estim!(
            "multinomial predict does not support non-zero smooth anchors: the saved \
             reference-coded softmax has no per-class affine offset channel"
        );
    }
    let x_dense = design
        .design
        .try_to_dense_by_chunks("multinomial predict design")
        .map_err(EstimationError::InvalidInput)?;
    if x_dense.ncols() != model.p_per_class {
        crate::bail_invalid_estim!(
            "multinomial predict: predict design has {} cols, saved model expects {}",
            x_dense.ncols(),
            model.p_per_class
        );
    }
    Ok(x_dense)
}

/// Replay the saved termspec to build the predict-time design on a fresh
/// dataset, then evaluate the POSTERIOR-MEAN class probabilities
/// `E[softmax(x'β) | data]`. The predict dataset must carry the same feature
/// columns the training data did, matched **by name** — it need not reproduce
/// the training column order, and in particular need not carry the response
/// column (prediction is for label-free new data).
///
/// The posterior mean is computed as a ratio of normalising constants rather
/// than by integrating `softmax` over the Laplace Gaussian; see
/// [`crate::multinomial_predictive`] for why the latter is not an approximation
/// of this estimand (#2612).
pub fn predict_multinomial_formula(
    model: &MultinomialSavedModel,
    data: &EncodedDataset,
) -> Result<Array2<f64>, EstimationError> {
    model.validate()?;
    let x_dense = build_multinomial_predict_design(model, data)?;
    model.predict_probabilities(x_dense.view())
}

/// Draw `n_draws` posterior-predictive replicate class-label assignments for a
/// saved multinomial model on fresh data (#1101). Rebuilds the predict design
/// exactly as [`predict_multinomial_formula`], then samples each row's class
/// from `Categorical(E[softmax(η) | data])` (see
/// [`MultinomialSavedModel::sample_replicate_classes`]). Returns an
/// `(n_draws, N)` matrix of class INDICES `0..K` aligned to `model.class_levels`,
/// deterministic in `seed`.
pub fn posterior_predict_multinomial_formula(
    model: &MultinomialSavedModel,
    data: &EncodedDataset,
    n_draws: usize,
    seed: u64,
) -> Result<Array2<u32>, EstimationError> {
    if n_draws == 0 {
        crate::bail_invalid_estim!("multinomial replicates: n_draws must be >= 1");
    }
    model.validate()?;
    let x_dense = build_multinomial_predict_design(model, data)?;
    model.sample_replicate_classes(x_dense.view(), n_draws, seed)
}

/// Predict posterior-mean class probabilities and integrated marginal
/// standard deviations for a saved multinomial model on fresh data, under the
/// best covariance definition the model can support (see
/// [`MultinomialSavedModel::predict_probabilities_with_se`]). Each row's standard
/// errors are `Ok`, or `Err` carrying why that row has none (#1082).
pub fn predict_multinomial_formula_with_se(
    model: &MultinomialSavedModel,
    data: &EncodedDataset,
) -> Result<(Array2<f64>, Vec<Result<Array1<f64>, MultinomialSpreadDecline>>), EstimationError> {
    model.validate()?;
    let x_dense = build_multinomial_predict_design(model, data)?;
    model.predict_probabilities_with_se(x_dense.view())
}

/// Why one prediction row has no publishable posterior standard deviation (#1082).
///
/// `E[p_c²] − E[p_c]²` at `class` is more negative than the row's own
/// backward-error envelope: the two expansions disagree by more than the spread
/// being reported, so a clamped `sd = 0` would be a lie. The decision is the
/// row's own, and every other row publishes its standard errors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultinomialSpreadDecline {
    pub class: usize,
    pub variance: f64,
    pub envelope: f64,
}

impl std::fmt::Display for MultinomialSpreadDecline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "class {} has negative probability variance {:e} beyond the row's backward-error \
             envelope {:e}",
            self.class, self.variance, self.envelope
        )
    }
}

/// Why one prediction row's `(1 − α)` interval was not published (#1082).
///
/// Decisions about the predictive's accuracy are per row: a row that declines
/// costs only its own interval, and its mean is published either way.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MultinomialIntervalDecline {
    /// The row's missing predictive mass `|Σ_c E[p_c(x)] − 1|` exceeds `α`. That
    /// much of the row's posterior is unaccounted for by the expansion, so no
    /// `(1 − α)` statement about where its probabilities lie can be certified.
    MassDefectExceedsAlpha { mass_defect: f64, alpha: f64 },
    /// The row has no publishable standard deviation to build an interval on.
    SpreadDeclined(MultinomialSpreadDecline),
}

impl std::fmt::Display for MultinomialIntervalDecline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MassDefectExceedsAlpha { mass_defect, alpha } => write!(
                f,
                "its missing predictive mass {mass_defect:e} exceeds α = {alpha:e}, so no \
                 (1 − α) interval can be certified"
            ),
            Self::SpreadDeclined(spread) => write!(f, "{spread}"),
        }
    }
}

/// The posterior spread at a block of rows: each row's standard errors, or the
/// typed reason that row has none.
struct PredictiveSpread {
    mean: Array2<f64>,
    standard_error: Vec<Result<Array1<f64>, MultinomialSpreadDecline>>,
    mass_defect: Array1<f64>,
}

#[derive(Debug, Clone)]
pub struct MultinomialPredictionIntervals {
    pub mean: Array2<f64>,
    pub standard_error: Array2<f64>,
    pub mean_lower: Array2<f64>,
    pub mean_upper: Array2<f64>,
    pub level: f64,
    /// Exactly which posterior covariance definition the spread — and therefore
    /// the band — was built from. The multinomial's counterpart of
    /// `PredictUncertaintyResult::covariance_source`; see
    /// [`MultinomialSavedModel::predict_probabilities_with_se_in_mode`].
    pub covariance_source: InferenceCovarianceMode,
    /// Per-row `|Σ_c E[p_c(x)] − 1|` before renormalisation, the predictive's
    /// measured error at that row (see
    /// [`crate::multinomial_predictive::MultinomialPredictiveMoments::mass_defect`]).
    pub mass_defect: Array1<f64>,
    /// `Some` exactly at the rows whose interval is not published, carrying the
    /// reason. `standard_error`, `mean_lower` and `mean_upper` are NaN on those
    /// rows; `mean` is published on every row.
    pub declined: Vec<Option<MultinomialIntervalDecline>>,
}

/// Build a central posterior interval around the posterior mean class
/// probability. Centre and spread come from the same posterior
/// ([`crate::multinomial_predictive`]); no plug-in quantity enters the centre.
///
/// # The band is built on the log-odds scale, not on the probability scale
///
/// The endpoints are `expit(logit(m) ± z·sd/(m(1−m)))`, the construction
/// every `gam_predict` mean band uses for a nonlinear link: build the
/// symmetric interval where the posterior is closest to Gaussian, then carry
/// it through a MONOTONE map.
///
/// A symmetric `m ± z·sd` band on the probability scale, clamped into `[0, 1]`,
/// is wrong in two ways that both bite exactly where a class probability lives.
/// It is symmetric about `m` when the posterior of a bounded quantity is not —
/// the skew grows without bound as `m` approaches an endpoint — and the clamp
/// silently DELETES the part of the interval that fell outside, so a nominally
/// 95% band can carry materially less than 95% of the posterior while still
/// reporting `level = 0.95`. Transforming a log-odds interval has neither
/// property: `expit` is a bijection onto `(0, 1)`, so no mass is ever clipped
/// and the asymmetry is produced by the map rather than approximated away.
///
/// At `m = ½` the two constructions agree to first order (`d logit/dp = 4` and
/// the transform is locally affine), so this is not a re-scaling of well-posed
/// bands — it is a repair of the ones near the boundary.
pub fn predict_multinomial_formula_with_intervals(
    model: &MultinomialSavedModel,
    data: &EncodedDataset,
    level: f64,
) -> Result<MultinomialPredictionIntervals, EstimationError> {
    let source = if model.smoothing_correction_flat.is_some() {
        InferenceCovarianceMode::SmoothingCorrected
    } else {
        InferenceCovarianceMode::Conditional
    };
    predict_multinomial_formula_with_intervals_in_mode(model, data, level, source)
}

/// The same band under an EXPLICITLY named covariance definition; see
/// [`MultinomialSavedModel::predict_probabilities_with_se_in_mode`].
pub fn predict_multinomial_formula_with_intervals_in_mode(
    model: &MultinomialSavedModel,
    data: &EncodedDataset,
    level: f64,
    covariance_source: InferenceCovarianceMode,
) -> Result<MultinomialPredictionIntervals, EstimationError> {
    if !(level.is_finite() && level > 0.0 && level < 1.0) {
        crate::bail_invalid_estim!(
            "multinomial prediction interval level must be finite and in (0, 1), got {level}"
        );
    }
    model.validate()?;
    let x_dense = build_multinomial_predict_design(model, data)?;
    let spread = model.predictive_spread_in_mode(x_dense.view(), covariance_source)?;
    let z = gam_math::probability::standard_normal_quantile(0.5 + 0.5 * level)
        .map_err(EstimationError::InvalidInput)?;
    // A `(1 − α)` interval cannot be certified on a row whose missing predictive
    // mass exceeds `α`; that row declines alone, and every other row publishes.
    let alpha = 1.0 - level;
    let (rows, k) = spread.mean.dim();
    let mut standard_error = Array2::<f64>::from_elem((rows, k), f64::NAN);
    let mut mean_lower = Array2::<f64>::from_elem((rows, k), f64::NAN);
    let mut mean_upper = Array2::<f64>::from_elem((rows, k), f64::NAN);
    let mut declined = Vec::with_capacity(rows);
    for (row, spread_row) in spread.standard_error.iter().enumerate() {
        let mass_defect = spread.mass_defect[row];
        let decline = match spread_row {
            Err(spread_decline) => Some(MultinomialIntervalDecline::SpreadDeclined(*spread_decline)),
            Ok(deviation) => {
                if mass_defect > alpha {
                    Some(MultinomialIntervalDecline::MassDefectExceedsAlpha { mass_defect, alpha })
                } else {
                    for class in 0..k {
                        standard_error[[row, class]] = deviation[class];
                        let (lower, upper) =
                            log_odds_interval(spread.mean[[row, class]], deviation[class], z);
                        mean_lower[[row, class]] = lower;
                        mean_upper[[row, class]] = upper;
                    }
                    None
                }
            }
        };
        declined.push(decline);
    }
    Ok(MultinomialPredictionIntervals {
        mean: spread.mean,
        standard_error,
        mean_lower,
        mean_upper,
        level,
        covariance_source,
        mass_defect: spread.mass_defect,
        declined,
    })
}

/// `expit(logit(m) ± z·sd/(m(1−m)))`, the monotone-transform central interval
/// for a probability with posterior mean `m` and posterior standard deviation
/// `sd`.
///
/// The delta-method log-odds spread is `sd / (m(1−m))`; `m(1−m)` is the
/// Jacobian `dp/dlogit p` at `m`. The degenerate ends are handled where they
/// arise rather than by a clamp afterwards: at `m ∈ {0, 1}` the log-odds scale
/// does not exist, and a mean that has reached a vertex of the simplex with
/// spread `sd` has no interval this transform can express, so the symmetric
/// probability-scale band is the honest answer THERE and only there. `sd = 0`
/// is a point interval on either scale.
fn log_odds_interval(mean: f64, standard_error: f64, z: f64) -> (f64, f64) {
    if !(mean.is_finite() && standard_error.is_finite()) || standard_error <= 0.0 {
        return (mean, mean);
    }
    let jacobian = mean * (1.0 - mean);
    if !(mean > 0.0 && mean < 1.0) || jacobian <= f64::MIN_POSITIVE {
        return (
            (mean - z * standard_error).clamp(0.0, 1.0),
            (mean + z * standard_error).clamp(0.0, 1.0),
        );
    }
    let center = (mean / (1.0 - mean)).ln();
    let half_width = z * standard_error / jacobian;
    let expit = |value: f64| -> f64 {
        if value >= 0.0 {
            1.0 / (1.0 + (-value).exp())
        } else {
            let e = value.exp();
            e / (1.0 + e)
        }
    };
    (expit(center - half_width), expit(center + half_width))
}

#[cfg(test)]
mod formula_fit_tests {
    use super::*;

    #[test]
    fn formula_penalty_scale_tracks_softmax_fisher_curvature() {
        assert!(
            (multinomial_formula_penalty_scale(2) - 0.5).abs() < 1.0e-12,
            "binary-logit neutral-simplex curvature scale should remain at 1/2"
        );
        assert!(
            (multinomial_formula_penalty_scale(3) - 4.0 / 9.0).abs() < 1.0e-12,
            "three-class softmax penalties should be calibrated to 2*(K-1)/K^2"
        );
        assert!(
            multinomial_formula_penalty_scale(5) < multinomial_formula_penalty_scale(3),
            "active-class Fisher curvature decreases as the simplex gains classes"
        );
    }

    #[test]
    fn formula_multinomial_accepts_finite_saturated_logits() {
        // A saturated-but-FINITE logit surface can be a valid formula REML mode
        // (the #715 penguins regime: bill/flipper cleanly separate the species,
        // so fitted logits can legitimately exceed ±25). `outer_converged ==
        // false` then signals only that the driver auto-escalated to never-fail
        // posterior sampling about that finite mode (gam#860), NOT a separation
        // artifact — the adapter must accept it, never raise
        // `MultinomialSeparationDetected`.
        let saturated_states = vec![
            ParameterBlockState {
                beta: Array1::from_vec(vec![1.0, 2.0]),
                eta: Array1::from_vec(vec![0.2, 4.0, -7.0]),
            },
            ParameterBlockState {
                beta: Array1::from_vec(vec![-1.0, 3.0]),
                eta: Array1::from_vec(vec![1.0, 25.5, -0.1]),
            },
        ];
        assert!(
            multinomial_formula_separation_diagnostic(17, 9, &saturated_states).is_none(),
            "a finite (even saturated, |eta|>25) formula optimum is a valid fit, \
             not a separation diagnostic"
        );

        // Only a genuinely NON-FINITE logit — a NaN/Inf blow-up in the inner
        // linear algebra with no finite mode to sample about — is a real
        // formula-path failure.
        let blown_up = vec![
            ParameterBlockState {
                beta: Array1::from_vec(vec![1.0, 2.0]),
                eta: Array1::from_vec(vec![0.2, 4.0, -7.0]),
            },
            ParameterBlockState {
                beta: Array1::from_vec(vec![-1.0, 3.0]),
                eta: Array1::from_vec(vec![1.0, f64::INFINITY, -0.1]),
            },
        ];
        let err = multinomial_formula_separation_diagnostic(17, 9, &blown_up)
            .expect("a non-finite formula logit must raise the separation diagnostic");
        assert!(
            matches!(
                err,
                EstimationError::MultinomialSeparationDetected {
                    iteration: 17,
                    max_abs_eta,
                    active_class_index: 1,
                    row_index: 1,
                } if !max_abs_eta.is_finite()
            ),
            "expected typed multinomial separation diagnostic at the non-finite channel, got {err:?}"
        );
    }

    #[test]
    fn separation_evidence_gate_arms_firth_only_on_blowup() {
        // Interior fit: finite logits well inside the saturation threshold ⇒ NO
        // separation evidence ⇒ the unbiased criterion's mode is accepted as-is
        // and the Firth/Jeffreys prior stays disarmed (#715 arm (a): no 1/K
        // shrinkage on well-identified data).
        let interior = vec![
            ParameterBlockState {
                beta: Array1::from_vec(vec![1.0, 2.0]),
                eta: Array1::from_vec(vec![0.2, 4.0, -7.0]),
            },
            ParameterBlockState {
                beta: Array1::from_vec(vec![-1.0, 3.0]),
                eta: Array1::from_vec(vec![1.0, -3.5, -0.1]),
            },
        ];
        assert!(
            multinomial_formula_separation_evidence(&interior).is_none(),
            "an interior finite mode must not arm the Firth refit"
        );

        // Saturated but finite logits are valid formula-path modes on
        // near-separated real data. They must not arm the Firth refit because
        // the Jeffreys pull can over-regularize the held-out probabilities.
        let saturated = vec![
            ParameterBlockState {
                beta: Array1::from_vec(vec![1.0, 2.0]),
                eta: Array1::from_vec(vec![0.2, 4.0, -7.0]),
            },
            ParameterBlockState {
                beta: Array1::from_vec(vec![-1.0, 3.0]),
                eta: Array1::from_vec(vec![1.0, 25.5, -0.1]),
            },
        ];
        assert!(
            multinomial_formula_separation_evidence(&saturated).is_none(),
            "a finite saturated formula-mode logit must not arm the Firth refit"
        );

        // Non-finite logit ⇒ inner blow-up along an unbounded direction ⇒
        // separation evidence.
        let blown_up = vec![ParameterBlockState {
            beta: Array1::from_vec(vec![1.0, 2.0]),
            eta: Array1::from_vec(vec![0.2, f64::NAN, -7.0]),
        }];
        let evidence = multinomial_formula_separation_evidence(&blown_up)
            .expect("a non-finite logit is separation evidence");
        assert!(
            evidence.contains("non-finite logit") && evidence.contains("row 1"),
            "evidence must name the non-finite logit, got {evidence}"
        );

        // Large finite logits below the fixed-lambda diagnostic threshold are
        // likewise accepted on the formula path.
        let near = vec![ParameterBlockState {
            beta: Array1::from_vec(vec![1.0, 2.0]),
            eta: Array1::from_vec(vec![0.2, 24.9, -24.9]),
        }];
        assert!(
            multinomial_formula_separation_evidence(&near).is_none(),
            "logits below the saturation threshold must not arm the Firth refit"
        );
    }

    #[test]
    fn fisher_certificate_distinguishes_finite_quasi_separation_2612() {
        fn fixture(rows: usize, separated: bool) -> (MultinomialFamily, Vec<ParameterBlockState>) {
            let design = Arc::new(Array2::<f64>::from_shape_fn((rows, 2), |(row, column)| {
                if column == 0 {
                    1.0
                } else {
                    let side = if row % 2 == 0 { -1.0 } else { 1.0 };
                    side * (1.0 + row as f64 / rows as f64)
                }
            }));
            let mut response = Array2::<f64>::zeros((rows, 3));
            for row in 0..rows {
                response[[row, row % 3]] = 1.0;
            }
            let family = MultinomialFamily::new(
                response,
                Array1::ones(rows),
                3,
                Arc::clone(&design),
                Arc::new(vec![PenaltyMatrix::Dense(Array2::eye(2))]),
            )
            .expect("finite three-class fixture");
            let slopes = if separated { [30.0, -30.0] } else { [0.0, 0.0] };
            let states = slopes
                .into_iter()
                .map(|slope| {
                    let beta = Array1::from_vec(vec![0.0, slope]);
                    let eta = design.dot(&beta);
                    ParameterBlockState { beta, eta }
                })
                .collect();
            (family, states)
        }

        let (separated_family, separated_states) = fixture(60, true);
        assert!(
            multinomial_formula_separation_evidence(&separated_states).is_none(),
            "finite logits alone deliberately carry no separation evidence"
        );
        let separated_specs = separated_family.build_block_specs();
        let separated_span = Array2::<f64>::eye(4);
        let evidence = multinomial_formula_penalized_separation_evidence(
            &separated_family,
            &separated_specs,
            &separated_states,
            separated_span.view(),
            &[],
            0,
            None,
        )
        .expect("exact Fisher certification")
        .expect("finite quasi-separation must arm the Firth refit");
        let evidence = evidence.evidence;
        assert!(
            evidence.contains("under-identified")
                && evidence.contains("lambda_min")
                && evidence.contains("Jeffreys gate weight"),
            "the certificate must report its authoritative spectrum, got {evidence}"
        );

        let (identified_family, identified_states) = fixture(600, false);
        let identified_specs = identified_family.build_block_specs();
        let identified_span = Array2::<f64>::eye(4);
        assert!(
            multinomial_formula_penalized_separation_evidence(
                &identified_family,
                &identified_specs,
                &identified_states,
                identified_span.view(),
                &[],
                0,
                None,
            )
            .expect("exact Fisher certification")
            .is_none(),
            "a finite, well-identified Fisher geometry must keep Firth disarmed"
        );
    }

    /// #2612: the certificate must judge the curvature the FIT HAS, not the
    /// curvature the likelihood alone supplies.
    ///
    /// The absolute conditioning gate fires when the worst-determined direction
    /// holds less than one observation-equivalent (`λ_min < 1`). A penalized
    /// direction routinely sits there — that is *why* it is penalized — so a
    /// certificate reading the bare Fisher information `H` calls every penalized
    /// smooth "separated". The discriminator: hold the data, the mode and the
    /// span fixed and supply ONLY the penalty the fit actually selected. If the
    /// verdict is unchanged the certificate is ignoring `S_λ`; if it flips to
    /// disarmed, `λ` was reaching that direction all along.
    ///
    /// This is a unit statement about the certificate, independent of any fit or
    /// optimizer, so it holds even if every end-to-end fixture changes shape.
    #[test]
    fn the_separation_certificate_counts_the_penalty_the_fit_selected_2612() {
        let rows = 400usize;
        // Column 1 is a deliberately weak direction: `s` scales its contribution
        // to `X'WX` by `s²`, so `λ_min(H)` lands well under one
        // observation-equivalent while the intercept stays strongly determined.
        let weak_scale = 2.0e-2_f64;
        let design = Arc::new(Array2::<f64>::from_shape_fn((rows, 2), |(row, column)| {
            if column == 0 {
                1.0
            } else {
                weak_scale * ((row as f64 / rows as f64) - 0.5)
            }
        }));
        let mut response = Array2::<f64>::zeros((rows, 3));
        for row in 0..rows {
            response[[row, row % 3]] = 1.0;
        }
        let family = MultinomialFamily::new(
            response,
            Array1::ones(rows),
            3,
            Arc::clone(&design),
            Arc::new(vec![PenaltyMatrix::Dense(Array2::eye(2))]),
        )
        .expect("weak-direction three-class fixture");
        let specs = family.build_block_specs();
        let states: Vec<ParameterBlockState> = (0..2)
            .map(|_| {
                let beta = Array1::from_vec(vec![0.0, 0.0]);
                let eta = design.dot(&beta);
                ParameterBlockState { beta, eta }
            })
            .collect();
        let span = Array2::<f64>::eye(4);

        // Without the penalty the weak direction reads as separation.
        let unpenalized = multinomial_formula_penalized_separation_evidence(
            &family,
            &specs,
            &states,
            span.view(),
            &[],
            0,
            None,
        )
        .expect("certification")
        .expect(
            "the fixture must be one the LIKELIHOOD alone cannot identify, or this test proves \
             nothing",
        );
        let unpenalized = unpenalized.evidence;
        assert!(
            unpenalized.contains("lambda_min"),
            "the certificate must report the spectrum it decided on, got {unpenalized}"
        );

        // The same mode, with a penalty on the weak direction worth many
        // observation-equivalents. `S_λ` is what the fit's own inner solve adds
        // to `H`, so the direction is determined and nothing is separated.
        let mut penalty = Array2::<f64>::zeros((4, 4));
        penalty[[1, 1]] = 1.0;
        penalty[[3, 3]] = 1.0;
        let spec = gam_problem::JointPenaltySpec {
            matrix: penalty,
            initial_log_lambda: 0.0,
            nullspace_dim: 2,
            label: None,
            group: None,
        };
        let selected = Array1::from_vec(vec![(1.0e3_f64).ln()]);
        let penalized = multinomial_formula_penalized_separation_evidence(
            &family,
            &specs,
            &states,
            span.view(),
            std::slice::from_ref(&spec),
            1,
            Some(&selected),
        )
        .expect("certification");
        assert!(
            penalized.is_none(),
            "a direction the selected smoothing parameter determines is not separation \
             evidence; the certificate still armed with S_lambda supplied: {penalized:?}"
        );
    }

}

#[cfg(test)]
mod reference_class_invariance_tests {
    //! Regression for #1587: a penalized multinomial-logit GAM fit must be
    //! invariant to which class is the (arbitrary) softmax reference/baseline.
    //!
    //! The production REML path (`fit_penalized_multinomial_formula`) reference-
    //! codes the `K` classes (the last sorted label is the baseline) and, with
    //! the legacy `Diagonal` penalty metric, penalizes only the `K−1`
    //! reference-anchored ALR contrasts `½ Σ_a λ_a β_aᵀ S β_a`. Relabeling the
    //! response so a *different* class sorts last penalizes a different frame of
    //! log-odds contrasts, so the predicted probabilities drift (~1e-2 absolute)
    //! even though they are mathematically independent of the reference choice.
    //!
    //! This test fits the SAME 3-class softmax sample under three cyclic
    //! relabelings — each making a different original class the baseline —
    //! realigns the predicted probability columns back to the original class
    //! identities, and asserts the cross-labeling drift is below `1e-3`
    //! (the defect is ~1e-2; refitting the same labeling twice agrees to
    //! ~1e-12). It is the Rust-level sibling of
    //! `tests/bug_hunt_multinomial_fit_depends_on_reference_class_test.py`.

    use super::*;
    use gam_data::load_dataset_projected;
    use std::fmt::Write as _;
    use std::fs;
    use tempfile::tempdir;

    /// Deterministic `splitmix64` → `[0,1)` uniform stream (no external RNG dep;
    /// the only requirement is a well-distributed, reproducible draw).
    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            gam_linalg::utils::splitmix64(&mut self.0)
        }
        fn unit(&mut self) -> f64 {
            // 53-bit mantissa uniform in [0, 1).
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Draw a clean 3-class softmax regression sample (the issue's generator).
    /// Returns `(x, class)` with integer classes `0/1/2`.
    fn sample_classes(seed: u64, n: usize) -> (Vec<f64>, Vec<usize>) {
        let mut rng = SplitMix64(seed.wrapping_add(0x1234_5678));
        let mut x = Vec::with_capacity(n);
        let mut cls = Vec::with_capacity(n);
        for _ in 0..n {
            let xi = -2.0 + 4.0 * rng.unit();
            let eta = [0.5 + 0.8 * xi, -0.3 - 0.5 * xi, 0.0];
            let mut p = [eta[0].exp(), eta[1].exp(), eta[2].exp()];
            let s: f64 = p.iter().sum();
            for v in &mut p {
                *v /= s;
            }
            // Inverse-CDF draw into one of the 3 classes.
            let u = rng.unit();
            let c = if u < p[0] {
                0
            } else if u < p[0] + p[1] {
                1
            } else {
                2
            };
            x.push(xi);
            cls.push(c);
        }
        (x, cls)
    }

    /// Build an `EncodedDataset` with columns `x` (numeric) and `y`
    /// (categorical, from the given string labels) by round-tripping a CSV.
    fn dataset_xy(
        dir: &std::path::Path,
        tag: &str,
        x: &[f64],
        y: &[String],
    ) -> gam_data::EncodedDataset {
        let path = dir.join(format!("data_{tag}.csv"));
        let mut csv = String::from("x,y\n");
        for (xi, yi) in x.iter().zip(y.iter()) {
            writeln!(csv, "{xi},{yi}").unwrap();
        }
        fs::write(&path, csv).expect("write training csv");
        load_dataset_projected(&path, &["x".to_string(), "y".to_string()])
            .expect("load training dataset")
    }

    /// Fit `y ~ s(x)` under the relabeling `name_map` (original class `c` gets
    /// label `name_map[c]`), predict on `grid`, and return the predicted
    /// probabilities **realigned to the original class order** 0/1/2, shape
    /// `(grid.len(), 3)`.
    fn fit_predict_aligned(
        dir: &std::path::Path,
        tag: &str,
        x: &[f64],
        cls: &[usize],
        name_map: [&str; 3],
        grid: &[f64],
    ) -> Array2<f64> {
        let labels: Vec<String> = cls.iter().map(|&c| name_map[c].to_string()).collect();
        let train = dataset_xy(dir, tag, x, &labels);
        let config = FitConfig::default();
        let model = fit_penalized_multinomial_formula(&MultinomialFitRequest {
            init_lambda: 1.0,
            max_iter: usize::MAX,
            tol: 1e-6,
            ..MultinomialFitRequest::new(&train, "y ~ s(x)", &config)
        })
        .expect("multinomial formula fit must succeed");

        // Predict on the grid. The categorical `y` column is not needed for
        // prediction, but the schema is simplest if we supply a dummy.
        let grid_y: Vec<String> = grid.iter().map(|_| name_map[0].to_string()).collect();
        let grid_ds = dataset_xy(dir, &format!("{tag}_grid"), grid, &grid_y);
        let probs = predict_multinomial_formula(&model, &grid_ds)
            .expect("multinomial predict must succeed");

        // `model.class_levels` is the sorted label order; the column for original
        // class `c` is at the rank of `name_map[c]` among the sorted labels.
        let mut sorted: Vec<&str> = name_map.to_vec();
        sorted.sort_unstable();
        let col_of_orig: Vec<usize> = (0..3)
            .map(|c| sorted.iter().position(|l| *l == name_map[c]).unwrap())
            .collect();
        // Sanity: the model's class_levels must match the sorted labels.
        assert_eq!(
            model.class_levels,
            sorted.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
            "class_levels must be the sorted label order"
        );
        let n = grid.len();
        let mut aligned = Array2::<f64>::zeros((n, 3));
        for r in 0..n {
            for c in 0..3 {
                aligned[[r, c]] = probs[[r, col_of_orig[c]]];
            }
        }
        aligned
    }

    fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(p, q)| (p - q).abs())
            .fold(0.0_f64, f64::max)
    }

    /// #2579 diagnostic (zz_measure): print the λ that
    /// `multinomial_fit_is_invariant_to_reference_class_1587` actually selects
    /// in each of its three labelings.
    ///
    /// The `#1587` gate asserts that predicted probabilities are invariant to
    /// the reference class. On penguins every one of the sixteen selected λ is
    /// railed at `exp(EFFECTIVE_DF_CEILING) = 162754.79141900392` to the last
    /// bit, and all-λ-equal is invariant TRIVIALLY. If this fixture's λ are
    /// likewise all pinned to that same wall, the gate is currently satisfied by
    /// railing rather than by the `M⊗S_t` symmetry it was written to protect —
    /// which means any fix that frees λ (i.e. the `#2579` fix, teaching
    /// `effective_df_floor_rho_upper_bounds` the joint bundle) will trip it for
    /// a reason that is not a regression in the symmetry. Prints only; never
    /// asserts a bound.
    #[test]
    fn zz_measure_2579_reference_class_gate_lambdas() {
        let td = tempdir().expect("tempdir");
        let dir = td.path();
        let (x, cls) = sample_classes(0, 300);

        for (tag, name_map) in [
            ("abc", ["A", "B", "C"]),
            ("bca", ["B", "C", "A"]),
            ("cab", ["C", "A", "B"]),
        ] {
            let labels: Vec<String> = cls.iter().map(|&c| name_map[c].to_string()).collect();
            let train = dataset_xy(dir, tag, &x, &labels);
            let config = FitConfig::default();
            let model = fit_penalized_multinomial_formula(&MultinomialFitRequest {
                init_lambda: 1.0,
                max_iter: usize::MAX,
                tol: 1e-6,
                ..MultinomialFitRequest::new(&train, "y ~ s(x)", &config)
            })
            .expect("multinomial formula fit must succeed");

            // "Railed" is bit-equality with the wall, exactly as the
            // `EFFECTIVE_DF_CEILING` doc defines it.
            let strongest = model
                .lambdas
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let railed = model.lambdas.iter().filter(|l| **l == strongest).count();
            eprintln!(
                "#2579 gate-lambda probe [{tag}]: n_lambda={} at_strongest={}/{} \
                 per_block={:?}",
                model.lambdas.len(),
                railed,
                model.lambdas.len(),
                model.lambdas_per_block
            );
            for (i, l) in model.lambdas.iter().enumerate() {
                eprintln!(
                    "#2579 gate-lambda probe [{tag}]:   lambda[{i}] = {l:.17e}  ln = {:.12}  \
                     railed = {}",
                    l.ln(),
                    *l == strongest
                );
            }
        }
    }

    // gam#1587: now that the reference-symmetric centered `M⊗S_t` joint penalty
    // is wired through the custom-family outer REML loop (per-eval
    // `JointPenaltyBundle` + outer penalty_coords/logdet/operator), the
    // production multinomial fit is invariant to the arbitrary reference class,
    // so this guard runs by default. It is an end-to-end fit guard (a handful of
    // full softmax `y ~ s(x)` fits): slower than a unit test but a true
    // production-path regression.
    #[test]
    fn multinomial_fit_is_invariant_to_reference_class_1587() {
        let td = tempdir().expect("tempdir");
        let dir = td.path();
        // The reference-class drift is STRUCTURAL (it does not shrink with n, see
        // the issue table), so a modest n exposes it just as cleanly as n=900
        // while keeping this an affordable CI guard.
        let (x, cls) = sample_classes(0, 300);
        let grid: Vec<f64> = (0..7).map(|i| -1.5 + 3.0 * (i as f64) / 6.0).collect();

        // Three labelings that each make a DIFFERENT original class the baseline
        // (the class whose label sorts LAST is the reference K−1):
        //   ["A","B","C"] → ref = class 2
        //   ["B","C","A"] → ref = class 1
        //   ["C","A","B"] → ref = class 0
        let a = fit_predict_aligned(dir, "abc", &x, &cls, ["A", "B", "C"], &grid);
        let b = fit_predict_aligned(dir, "bca", &x, &cls, ["B", "C", "A"], &grid);
        let c = fit_predict_aligned(dir, "cab", &x, &cls, ["C", "A", "B"], &grid);

        // Refitting the SAME labeling twice must agree to ~machine precision —
        // this isolates optimizer noise from the structural reference drift.
        let a2 = fit_predict_aligned(dir, "abc2", &x, &cls, ["A", "B", "C"], &grid);
        let refit_noise = max_abs_diff(&a, &a2);
        assert!(
            refit_noise < 1e-6,
            "refitting the same labeling must be deterministic (got {refit_noise:.3e})"
        );

        let drift = max_abs_diff(&a, &b)
            .max(max_abs_diff(&a, &c))
            .max(max_abs_diff(&b, &c));
        assert!(
            drift < 1e-3,
            "predicted probabilities must be invariant to the reference class; \
             cross-labeling drift = {drift:.3e} (refit noise = {refit_noise:.3e})"
        );
    }
}

#[cfg(test)]
mod formula_outer_derivatives_3201_tests;
