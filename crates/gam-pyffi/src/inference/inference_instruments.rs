//! Python boundary for the landed inference instruments that previously had no
//! user-facing caller: the anytime-valid structure-discovery e-process / e-BH
//! certificate (issue #984) and the Lawley likelihood-ratio Bartlett correction
//! (issue #939).
//!
//! Design discipline:
//! * **#984 is safe-by-construction.** The predictability contract that makes
//!   the e-process a supermartingale under H0 (the alternative dictionary must
//!   be fit on data strictly *before* the shard whose null sup is being
//!   evaluated) is enforced by the *shape* of [`PyAtomBirthGate::absorb_shard`]:
//!   the gate only ever consumes the two pre-computed per-shard log-likelihoods
//!   `(alternative_prefit, null_sup)` — it can never see, and so can never
//!   peek at, the current shard's refit. The class never refits anything; the
//!   caller hands in the previous dictionary's likelihood and the gate folds it
//!   in. This is the explicit research instrument the SAE structure search and
//!   any user-level atom-existence test route through.
//! * **#939 is an explicit LR instrument, not an auto-magic Wald rewrite.** The
//!   Lawley factor `c = E[W]/d` corrects the *likelihood-ratio* statistic; the
//!   summary-table smooth term test reports a *Wald* χ², a different statistic.
//!   Silently dividing a Wald statistic by an LR Bartlett factor would be
//!   unprincipled, so the correction is exposed as a clean explicit call that
//!   takes the tested block's design, family/η, optional penalty, reference
//!   d.f., and the observed LR statistic, and returns the factor plus the
//!   corrected statistic and p-value. (See #939 follow-up issue for why the
//!   summary path cannot auto-apply it without a per-term LR refit.)

use ndarray::{Array1, Array2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use gam::inference::full_conformal_glm::{ConformalGlmFamily, GlmFullConformalSubstrate};
use gam::inference::lawley::{
    RhoPenaltyComponent, RowExpectedJets, RowKappas, lawley_lr_bartlett_factor,
    lawley_lr_correction_estimated_lambda,
};
use gam::inference::riesz::{RieszInput, SmoothFunctional, debias_with_dense_hessian};
use gam::probability::chi_square_sf;

use crate::py_value_error;

// ───────────────────────────────────────────────────────────────────────────
// #939 — Lawley likelihood-ratio Bartlett correction
// ───────────────────────────────────────────────────────────────────────────

/// Build the per-row expected cumulants for a one-predictor-channel GLM family
/// at linear predictor `eta` (canonical closed-form jets; issue #939).
fn row_kappas_for_family(family: &str, eta: f64, dispersion: f64) -> PyResult<RowKappas> {
    let jets: RowExpectedJets = match family {
        "gaussian" => RowExpectedJets::gaussian_identity(dispersion),
        "poisson" => RowExpectedJets::poisson_log(eta),
        "binomial" => RowExpectedJets::binomial_logit(eta),
        "gamma" => RowExpectedJets::gamma_log(eta, dispersion),
        other => {
            return Err(py_value_error(format!(
                "lawley_bartlett: unknown family {other:?}; expected one of \
                 \"gaussian\" (identity), \"poisson\" (log), \"binomial\" (logit), \
                 \"gamma\" (log)"
            )));
        }
    };
    jets.kappas().map_err(py_value_error)
}

/// Lawley likelihood-ratio Bartlett correction for a smooth/parametric block
/// (issue #939). The Lawley factor `c = E[W]/d = 1 + (ε_k − ε_{k−q})/d` makes
/// the `χ²_d` reference of the LR statistic `W` second-order accurate
/// (`O(n⁻²)` size error instead of `O(n⁻¹)`).
///
/// Inputs:
/// * `design` — the `n × k` model design, the tested block being
///   `design[:, tested_start:tested_end]`.
/// * `family`, `eta` — the GLM family (`"gaussian"`/`"poisson"`/`"binomial"`/
///   `"gamma"`) and the per-row linear predictor `η` at the NULL fit (length
///   `n`); Lawley's ε is an expectation evaluated at the null.
/// * `tested_start`, `tested_end` — the column range under test (`H0`: those
///   coefficients are zero).
/// * `ref_df` — the LR reference degrees of freedom `d`.
/// * `penalty` — optional `k × k` quadratic penalty `S_λ` folded into the
///   information (valid for nulls with `S_λ β₀ = 0`).
/// * `dispersion` — the family dispersion φ (Gaussian σ², Gamma φ; 1 for
///   Poisson/Binomial).
/// * `prior_weights` — optional per-row weights (e.g. binomial trial counts).
/// * `lr_statistic` — optional observed LR statistic to correct; when given,
///   the result also carries `corrected_statistic = lr_statistic / c` and the
///   corrected `χ²_d` `p_value`.
///
/// Returns `{"bartlett_factor", "mean_shift", "ref_df", ["corrected_statistic",
/// "p_value_corrected", "p_value_uncorrected"]}`.
#[pyfunction]
#[pyo3(signature = (
    design, family, eta, tested_start, tested_end, ref_df,
    penalty = None, dispersion = 1.0, prior_weights = None, lr_statistic = None
))]
pub(crate) fn lawley_bartlett_factor<'py>(
    py: Python<'py>,
    design: numpy::PyReadonlyArray2<'py, f64>,
    family: &str,
    eta: numpy::PyReadonlyArray1<'py, f64>,
    tested_start: usize,
    tested_end: usize,
    ref_df: f64,
    penalty: Option<numpy::PyReadonlyArray2<'py, f64>>,
    dispersion: f64,
    prior_weights: Option<numpy::PyReadonlyArray1<'py, f64>>,
    lr_statistic: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = design.as_array();
    let eta_view = eta.as_array();
    let n = x.nrows();
    if eta_view.len() != n {
        return Err(py_value_error(format!(
            "lawley_bartlett: eta has {} entries for {n} design rows",
            eta_view.len()
        )));
    }
    let weights: Option<Array1<f64>> = match prior_weights {
        Some(w) => {
            let wv = w.as_array();
            if wv.len() != n {
                return Err(py_value_error(format!(
                    "lawley_bartlett: prior_weights has {} entries for {n} design rows",
                    wv.len()
                )));
            }
            Some(wv.to_owned())
        }
        None => None,
    };
    let mut kappas: Vec<RowKappas> = Vec::with_capacity(n);
    for i in 0..n {
        let mut k = row_kappas_for_family(family, eta_view[i], dispersion)?;
        if let Some(w) = weights.as_ref() {
            k = k.weighted(w[i]);
        }
        kappas.push(k);
    }
    let penalty_owned = penalty.map(|p| p.as_array().to_owned());
    let factor = lawley_lr_bartlett_factor(
        x,
        &kappas,
        penalty_owned.as_ref().map(|p| p.view()),
        tested_start..tested_end,
        ref_df,
    )
    .map_err(py_value_error)?;

    let out = PyDict::new(py);
    out.set_item("bartlett_factor", factor)?;
    // c = 1 + Δε/d  ⟹  Δε = (c − 1)·d.
    out.set_item("mean_shift", (factor - 1.0) * ref_df)?;
    out.set_item("ref_df", ref_df)?;
    if let Some(stat) = lr_statistic {
        if !(stat.is_finite() && stat >= 0.0) {
            return Err(py_value_error(format!(
                "lawley_bartlett: lr_statistic must be finite and non-negative; got {stat}"
            )));
        }
        let corrected = stat / factor;
        out.set_item("corrected_statistic", corrected)?;
        out.set_item("p_value_corrected", chi_square_sf(corrected, ref_df))?;
        out.set_item("p_value_uncorrected", chi_square_sf(stat, ref_df))?;
    }
    Ok(out)
}

/// Estimated-λ Lawley LR Bartlett correction (issue #939 deliverable 2, the
/// genuinely-new penalized theory piece): the ρ̂-**sampling-variation**
/// contribution to the penalized-null Bartlett factor.
///
/// The plain [`lawley_bartlett_factor`] folds the penalty `S_λ` into the
/// information at the **fitted** smoothing parameter — it is the *conditional*
/// mean shift `Δε(ρ̂) = E[W | λ]`. When λ is **estimated**, ρ̂ = log λ̂ carries
/// its own sampling variation and the null mean of the LR statistic picks up the
/// second-order delta-method term
///
/// ```text
/// E[W(ρ̂)] = Δε(ρ₀) + ½ Σ_{b,b'} (∂²Δε/∂ρ_b ∂ρ_{b'}) · Cov(ρ̂_b, ρ̂_{b'}) + O(·),
/// ```
///
/// assembled exactly by
/// [`gam::inference::lawley::lawley_lr_mean_shift_with_rho_variation`] from the
/// curvature of the deterministic conditional shift in the log-smoothing
/// parameters and the inverse REML/LAML **outer Hessian** `Cov(ρ̂)` (the #740
/// quantity). The two pieces enter the reference differently
/// ([`gam::inference::lawley::LawleyLrCorrection`]): the conditional shift is
/// taken at the same λ as `d` and vanishes with it, so it is the scale
/// `c = 1 + Δε(ρ̂)/d`; the ρ̂-variation increment `δ_ρ` does not vanish as the
/// tested block is absorbed (`d → 0` is where `Cov(ρ̂)` is largest), so it is an
/// additive location. The corrected reference is `c·χ²_d + δ_ρ` and the
/// corrected statistic `max(W − δ_ρ, 0)/c`. `bartlett_factor` is therefore `c`
/// (equal to `bartlett_factor_conditional`) and `rho_variation_shift` is `δ_ρ`.
///
/// Inputs mirror [`lawley_bartlett_factor`] plus:
/// * `penalty` — the **total** fitted `S_λ = Σ_b λ_b S_b^unit` (`k × k`), the
///   conditional anchor (required here, unlike the conditional entry point).
/// * `components` — a list of `k × k` component penalties `S_b` at their fitted
///   scale (`λ_b · S_b^unit`); `∂S_λ/∂ρ_b = S_b`. One per smoothing parameter.
/// * `rho_cov` — the `m × m` sampling covariance `Cov(ρ̂)` of the `m`
///   log-smoothing parameters (the regularized inverse REML outer Hessian).
///
/// Returns `{"bartlett_factor", "bartlett_factor_conditional",
/// "rho_variation_shift", "mean_shift", "mean_shift_conditional", "ref_df",
/// ["corrected_statistic", "p_value_corrected", "p_value_uncorrected"]}`.
#[pyfunction]
#[pyo3(signature = (
    design, family, eta, tested_start, tested_end, ref_df,
    penalty, components, rho_cov,
    dispersion = 1.0, prior_weights = None, lr_statistic = None
))]
pub(crate) fn lawley_bartlett_factor_estimated_lambda<'py>(
    py: Python<'py>,
    design: numpy::PyReadonlyArray2<'py, f64>,
    family: &str,
    eta: numpy::PyReadonlyArray1<'py, f64>,
    tested_start: usize,
    tested_end: usize,
    ref_df: f64,
    penalty: numpy::PyReadonlyArray2<'py, f64>,
    components: Vec<numpy::PyReadonlyArray2<'py, f64>>,
    rho_cov: numpy::PyReadonlyArray2<'py, f64>,
    dispersion: f64,
    prior_weights: Option<numpy::PyReadonlyArray1<'py, f64>>,
    lr_statistic: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    if !(ref_df.is_finite() && ref_df > 0.0) {
        return Err(py_value_error(format!(
            "lawley_bartlett_estimated: ref_df must be finite and positive; got {ref_df}"
        )));
    }
    let x = design.as_array();
    let eta_view = eta.as_array();
    let n = x.nrows();
    if eta_view.len() != n {
        return Err(py_value_error(format!(
            "lawley_bartlett_estimated: eta has {} entries for {n} design rows",
            eta_view.len()
        )));
    }
    let weights: Option<Array1<f64>> = match prior_weights {
        Some(w) => {
            let wv = w.as_array();
            if wv.len() != n {
                return Err(py_value_error(format!(
                    "lawley_bartlett_estimated: prior_weights has {} entries for {n} design rows",
                    wv.len()
                )));
            }
            Some(wv.to_owned())
        }
        None => None,
    };
    let mut kappas: Vec<RowKappas> = Vec::with_capacity(n);
    for i in 0..n {
        let mut k = row_kappas_for_family(family, eta_view[i], dispersion)?;
        if let Some(w) = weights.as_ref() {
            k = k.weighted(w[i]);
        }
        kappas.push(k);
    }
    let penalty_owned = penalty.as_array().to_owned();
    let comps: Vec<RhoPenaltyComponent> = components
        .iter()
        .map(|c| RhoPenaltyComponent {
            s_component: c.as_array().to_owned(),
        })
        .collect();
    let rho_cov_owned = rho_cov.as_array().to_owned();

    // The fixed-λ factor is the reference's scale; the ρ̂-variation increment
    // `½·tr(Hᵨᵨ Cov(ρ̂))` is its location (it does not scale with `d`).
    let correction = lawley_lr_correction_estimated_lambda(
        x,
        &kappas,
        penalty_owned.view(),
        tested_start..tested_end,
        &comps,
        rho_cov_owned.view(),
        ref_df,
    )
    .map_err(py_value_error)?;
    let mean_shift_conditional = (correction.scale - 1.0) * ref_df;

    let out = PyDict::new(py);
    out.set_item("bartlett_factor", correction.scale)?;
    out.set_item("bartlett_factor_conditional", correction.scale)?;
    out.set_item("mean_shift", correction.mean_shift(ref_df))?;
    out.set_item("mean_shift_conditional", mean_shift_conditional)?;
    out.set_item("rho_variation_shift", correction.location)?;
    out.set_item("ref_df", ref_df)?;
    if let Some(stat) = lr_statistic {
        if !(stat.is_finite() && stat >= 0.0) {
            return Err(py_value_error(format!(
                "lawley_bartlett_estimated: lr_statistic must be finite and non-negative; got {stat}"
            )));
        }
        let corrected = correction.corrected_statistic(stat);
        out.set_item("corrected_statistic", corrected)?;
        out.set_item("p_value_corrected", chi_square_sf(corrected, ref_df))?;
        out.set_item("p_value_uncorrected", chi_square_sf(stat, ref_df))?;
    }
    Ok(out)
}

// ───────────────────────────────────────────────────────────────────────────
// #939 deliverable 3 — Skovgaard modified directed root r* for a scalar functional
// ───────────────────────────────────────────────────────────────────────────

/// Skovgaard's modified directed likelihood root `r*` for a **scalar** interest
/// parameter `ψ = cᵀβ` with the remaining coefficients as nuisance (issue #939,
/// deliverable 3; #3535). This exposes
/// [`gam::inference::skovgaard::skovgaard_r_star_with_nuisance`] on the clean
/// `gamfit` surface; the formula and its accuracy contract are in the
/// `gam::inference::skovgaard` module documentation.
///
/// Every ingredient is a likelihood quantity of the caller's model, taken from
/// the full fit `β̂` and the constrained refit `β̃` (`cᵀβ̃ = ψ₀`, the tested
/// value); every covariance is under the full fit:
/// * `contrast` (`c`, length `p`) — the functional gradient `∂ψ/∂β`.
/// * `beta_hat` (`β̂`), `beta_null` (`β̃`) — the two fits.
/// * `observed_info_hat` (`ĵ`), `observed_info_null` (`j̃`) — observed
///   information at the two fits (`p × p`, positive definite; the penalized
///   Hessian for a penalized fit).
/// * `expected_info` (`î = var[U(β̂)]`, `p × p`, positive definite).
/// * `score_covariance` (`Ŝ = cov[U(β̂), U(β̃)ᵀ]`, `p × p`, general).
/// * `loglik_covariance` (`q̂ = cov[U(β̂), ℓ(β̂) − ℓ(β̃)]`, length `p`).
/// * `row_scores_hat`, `row_scores_null` (`n × p`) — per-row scores at the two
///   fits, and `row_loglik_diff` (length `n`) — per-row `ℓᵢ(β̂) − ℓᵢ(β̃)`; these
///   feed the empirical (Severini) companion.
/// * `lr_statistic` (`W = 2[ℓ(β̂) − ℓ(β̃)] ≥ 0`).
///
/// For a canonical-link GLM, `Ŝ = î` and `q̂ = î(β̂ − β̃)` exactly.
///
/// Returns `{"r", "u", "r_star", "p_value_first_order", "p_value_corrected",
/// "u_empirical", "r_star_empirical", "p_value_corrected_empirical", "material"}`.
#[pyfunction]
#[pyo3(signature = (
    contrast, beta_hat, beta_null, observed_info_hat, observed_info_null,
    expected_info, score_covariance, loglik_covariance, row_scores_hat,
    row_scores_null, row_loglik_diff, lr_statistic
))]
pub(crate) fn skovgaard_r_star<'py>(
    py: Python<'py>,
    contrast: numpy::PyReadonlyArray1<'py, f64>,
    beta_hat: numpy::PyReadonlyArray1<'py, f64>,
    beta_null: numpy::PyReadonlyArray1<'py, f64>,
    observed_info_hat: numpy::PyReadonlyArray2<'py, f64>,
    observed_info_null: numpy::PyReadonlyArray2<'py, f64>,
    expected_info: numpy::PyReadonlyArray2<'py, f64>,
    score_covariance: numpy::PyReadonlyArray2<'py, f64>,
    loglik_covariance: numpy::PyReadonlyArray1<'py, f64>,
    row_scores_hat: numpy::PyReadonlyArray2<'py, f64>,
    row_scores_null: numpy::PyReadonlyArray2<'py, f64>,
    row_loglik_diff: numpy::PyReadonlyArray1<'py, f64>,
    lr_statistic: f64,
) -> PyResult<Bound<'py, PyDict>> {
    use gam::inference::skovgaard::{SkovgaardNuisanceInput, skovgaard_r_star_with_nuisance};

    let input = SkovgaardNuisanceInput {
        contrast: contrast.as_array(),
        beta_hat: beta_hat.as_array(),
        beta_null: beta_null.as_array(),
        lr_statistic,
        observed_info_hat: observed_info_hat.as_array(),
        observed_info_null: observed_info_null.as_array(),
        expected_info: expected_info.as_array(),
        score_covariance: score_covariance.as_array(),
        loglik_covariance: loglik_covariance.as_array(),
        row_scores_hat: row_scores_hat.as_array(),
        row_scores_null: row_scores_null.as_array(),
        row_loglik_diff: row_loglik_diff.as_array(),
    };
    let p = input.beta_hat.len();
    let n = input.row_scores_hat.nrows();
    for (name, len) in [
        ("contrast", input.contrast.len()),
        ("beta_null", input.beta_null.len()),
        ("loglik_covariance", input.loglik_covariance.len()),
    ] {
        if len != p {
            return Err(py_value_error(format!(
                "skovgaard_r_star: {name} has {len} entries for {p} coefficients"
            )));
        }
    }
    for (name, m) in [
        ("observed_info_hat", input.observed_info_hat),
        ("observed_info_null", input.observed_info_null),
        ("expected_info", input.expected_info),
        ("score_covariance", input.score_covariance),
    ] {
        if m.nrows() != p || m.ncols() != p {
            return Err(py_value_error(format!(
                "skovgaard_r_star: {name} is {}×{}, expected {p}×{p}",
                m.nrows(),
                m.ncols()
            )));
        }
    }
    for (name, m) in [
        ("row_scores_hat", input.row_scores_hat),
        ("row_scores_null", input.row_scores_null),
    ] {
        if m.nrows() != n || m.ncols() != p {
            return Err(py_value_error(format!(
                "skovgaard_r_star: {name} is {}×{}, expected {n}×{p}",
                m.nrows(),
                m.ncols()
            )));
        }
    }
    if input.row_loglik_diff.len() != n {
        return Err(py_value_error(format!(
            "skovgaard_r_star: row_loglik_diff has {} entries for {n} rows",
            input.row_loglik_diff.len()
        )));
    }
    if !(lr_statistic.is_finite() && lr_statistic >= 0.0) {
        return Err(py_value_error(format!(
            "skovgaard_r_star: lr_statistic must be finite and non-negative; got {lr_statistic}"
        )));
    }

    let res = skovgaard_r_star_with_nuisance(&input).ok_or_else(|| {
        py_value_error(
            "skovgaard_r_star: degenerate inputs (zero LR, non-finite entries, an \
             information matrix that is not positive definite, or a singular score \
             covariance); the first-order root stands"
                .to_string(),
        )
    })?;

    let out = PyDict::new(py);
    out.set_item("r", res.r)?;
    out.set_item("u", res.u)?;
    out.set_item("r_star", res.r_star)?;
    out.set_item("p_value_first_order", res.p_value_first_order)?;
    out.set_item("p_value_corrected", res.p_value_corrected)?;
    out.set_item("u_empirical", res.u_empirical)?;
    out.set_item("r_star_empirical", res.r_star_empirical)?;
    out.set_item(
        "p_value_corrected_empirical",
        res.p_value_corrected_empirical,
    )?;
    out.set_item("material", res.material)?;
    Ok(out)
}

// ───────────────────────────────────────────────────────────────────────────
// #1055 — Riesz-representer debiased functional
// ───────────────────────────────────────────────────────────────────────────

/// Resolve a named estimand + its design payload into the linear functional
/// gradient `g = dθ/dβ` consumed by the Riesz representer.
///
/// `target` selects one of the closed-form Layer-1 functionals of
/// [`SmoothFunctional`]:
/// * `"point"` — `m(x₀)`: needs `design_row` (the prediction row at `x₀`).
/// * `"contrast"` — `m(x_a) − m(x_b)`: needs `design_row` (= `x_a`) and
///   `design_row_b` (= `x_b`).
/// * `"average_derivative"` — `mean_i w_i · ∂m(x_i)/∂x_j`: needs
///   `design_matrix` (the derivative-basis rows) and optional `weights`.
/// * `"average_value"` — `mean_i w_i · m(x_i)`: needs `design_matrix` (the
///   value-basis rows) and optional `weights`.
/// * `"linear"` — a caller-supplied functional gradient directly in
///   `design_row`.
fn riesz_functional_gradient(
    target: &str,
    design_row: Option<&Array1<f64>>,
    design_row_b: Option<&Array1<f64>>,
    design_matrix: Option<&ndarray::Array2<f64>>,
    weights: Option<&Array1<f64>>,
) -> PyResult<Array1<f64>> {
    // A local `fn` (not a closure) so the returned reference's lifetime is tied
    // explicitly to `value`; a closure capturing `target` cannot express that
    // output-borrows-input lifetime relation and trips a borrow-checker error.
    fn need_row<'a>(
        target: &str,
        name: &str,
        value: Option<&'a Array1<f64>>,
    ) -> PyResult<&'a Array1<f64>> {
        value.ok_or_else(|| {
            py_value_error(format!(
                "debiased_functional: target {target:?} requires `{name}`"
            ))
        })
    }
    let functional = match target {
        "point" => SmoothFunctional::PointEvaluation {
            design_row: need_row(target, "design_row", design_row)?.view(),
        },
        "linear" => SmoothFunctional::Linear {
            gradient: need_row(target, "design_row", design_row)?.view(),
        },
        "contrast" => SmoothFunctional::Contrast {
            design_row_a: need_row(target, "design_row", design_row)?.view(),
            design_row_b: need_row(target, "design_row_b", design_row_b)?.view(),
        },
        "average_derivative" => {
            let rows = design_matrix.ok_or_else(|| {
                py_value_error(
                    "debiased_functional: target \"average_derivative\" requires `design_matrix`"
                        .to_string(),
                )
            })?;
            SmoothFunctional::AverageDerivative {
                derivative_design: rows.view(),
                weights: weights.map(|w| w.view()),
            }
        }
        "average_value" => {
            let rows = design_matrix.ok_or_else(|| {
                py_value_error(
                    "debiased_functional: target \"average_value\" requires `design_matrix`"
                        .to_string(),
                )
            })?;
            SmoothFunctional::AverageValue {
                value_design: rows.view(),
                weights: weights.map(|w| w.view()),
            }
        }
        other => {
            return Err(py_value_error(format!(
                "debiased_functional: unknown target {other:?}; expected one of \
                 \"point\", \"contrast\", \"average_derivative\", \"average_value\", \"linear\""
            )));
        }
    };
    functional
        .gradient()
        .map_err(|err| py_value_error(format!("debiased_functional: {err}")))
}

/// Riesz-representer debiased / Neyman-orthogonal estimate of a smooth
/// functional of a fitted model (issue #1055). This surfaces the previously
/// unreachable `src/inference/riesz.rs` engine: the orthogonal correction is
/// always on (it strictly improves coverage under regularization), so there is
/// no flag.
///
/// The debiasing solves the Riesz representer `α = H⁻¹ g` against the *penalized*
/// fitted Hessian `H`, returns the penalty-debiased one-step estimate
/// `θ̂ = gᵀβ̂ + αᵀ(S β̂)`, and the influence-function plug-in standard error
/// `SE = sd(ψ)/√n` with `ψ_i = −n·s_iᵀα` (own-observation removed analytically
/// when `leverage` is supplied).
///
/// Inputs (all in the fitted coefficient basis):
/// * `beta` — fitted coefficients `β̂` (length `p`).
/// * `penalized_hessian` — the `p × p` penalized fitted Hessian `H` (SPD).
/// * `row_scores` — per-row score contributions `s_i = ∂nll_i/∂β` (`n × p`).
/// * `penalty_beta` — penalty gradient `S β̂` (length `p`).
/// * `target` — the named estimand (see [`riesz_functional_gradient`]).
/// * `design_row`, `design_row_b`, `design_matrix`, `weights` — the design
///   payload the chosen `target` consumes.
/// * `leverage` — optional ALO leverages `h_ii` for exact own-observation
///   removal in the influence values.
///
/// Returns `{"theta_plugin", "theta_debiased", "se", "penalty_bias", "ci_lower",
/// "ci_upper"}` (95% normal CI on the debiased estimate).
#[pyfunction]
#[pyo3(signature = (
    beta, penalized_hessian, row_scores, penalty_beta, target,
    design_row = None, design_row_b = None, design_matrix = None,
    weights = None, leverage = None
))]
pub(crate) fn debiased_functional<'py>(
    py: Python<'py>,
    beta: numpy::PyReadonlyArray1<'py, f64>,
    penalized_hessian: numpy::PyReadonlyArray2<'py, f64>,
    row_scores: numpy::PyReadonlyArray2<'py, f64>,
    penalty_beta: numpy::PyReadonlyArray1<'py, f64>,
    target: &str,
    design_row: Option<numpy::PyReadonlyArray1<'py, f64>>,
    design_row_b: Option<numpy::PyReadonlyArray1<'py, f64>>,
    design_matrix: Option<numpy::PyReadonlyArray2<'py, f64>>,
    weights: Option<numpy::PyReadonlyArray1<'py, f64>>,
    leverage: Option<numpy::PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let beta = beta.as_array().to_owned();
    let hessian = penalized_hessian.as_array().to_owned();
    let scores = row_scores.as_array().to_owned();
    let penalty_beta = penalty_beta.as_array().to_owned();
    let design_row = design_row.map(|a| a.as_array().to_owned());
    let design_row_b = design_row_b.map(|a| a.as_array().to_owned());
    let design_matrix = design_matrix.map(|a| a.as_array().to_owned());
    let weights = weights.map(|a| a.as_array().to_owned());
    let leverage = leverage.map(|a| a.as_array().to_owned());

    let gradient = riesz_functional_gradient(
        target,
        design_row.as_ref(),
        design_row_b.as_ref(),
        design_matrix.as_ref(),
        weights.as_ref(),
    )?;

    let input = RieszInput {
        beta: beta.view(),
        functional_gradient: gradient.view(),
        row_scores: scores.view(),
        penalty_beta: penalty_beta.view(),
        leverage: leverage.as_ref().map(|l| l.view()),
    };
    let report = debias_with_dense_hessian(&input, hessian.view())
        .map_err(|err| py_value_error(format!("debiased_functional: {err}")))?;

    let half_width = 1.959_963_984_540_054 * report.se;
    let out = PyDict::new(py);
    out.set_item("theta_plugin", report.theta_plugin)?;
    out.set_item("theta_debiased", report.theta_onestep)?;
    out.set_item("se", report.se)?;
    out.set_item("penalty_bias", report.penalty_bias)?;
    out.set_item("ci_lower", report.theta_onestep - half_width)?;
    out.set_item("ci_upper", report.theta_onestep + half_width)?;
    Ok(out)
}

// ───────────────────────────────────────────────────────────────────────────
// #942 — exact full-conformal prediction set for GLM families
// ───────────────────────────────────────────────────────────────────────────

/// Resolve the family name of the certified GLM full-conformal engine.
fn conformal_glm_family(name: &str, theta: Option<f64>) -> PyResult<ConformalGlmFamily> {
    let family = match name {
        "bernoulli" | "binomial" | "logit" | "bernoulli_logit" => {
            ConformalGlmFamily::BernoulliLogit
        }
        "poisson" | "poisson_log" => ConformalGlmFamily::PoissonLog,
        "negative_binomial" | "negbin" | "nb" => match theta {
            Some(theta) => ConformalGlmFamily::NegativeBinomialLog { theta },
            None => {
                return Err(py_value_error(
                    "glm_full_conformal: the negative binomial family needs `theta`".to_string(),
                ));
            }
        },
        "gamma" | "gamma_log" => ConformalGlmFamily::GammaLog,
        other => {
            return Err(py_value_error(format!(
                "glm_full_conformal: unknown family {other:?}; expected \"bernoulli\", \
                 \"poisson\", \"negative_binomial\" or \"gamma\""
            )));
        }
    };
    if theta.is_some() && !matches!(family, ConformalGlmFamily::NegativeBinomialLog { .. }) {
        return Err(py_value_error(format!(
            "glm_full_conformal: `theta` applies only to the negative binomial family, not {name:?}"
        )));
    }
    Ok(family)
}

/// Conservative full-conformal numerical enclosure for a GLM at a
/// frozen penalty (issue #942), computed by the same certified engine the
/// predict route uses (`gam::inference::full_conformal_glm`). For each
/// candidate response the augmented penalized fit is solved by certified
/// Newton, the `n + 1` working-score nonconformity scores are ranked, and the
/// candidate is retained if its conformal p-value exceeds `alpha` or a
/// numerical comparison cannot certify exclusion. The discrete
/// families use one independent randomized smoothed p-value per inversion.
/// The enclosure has at least nominal marginal coverage under exchangeable
/// supplied rows and a fixed symmetric fitting map; it is not a conditional
/// guarantee for a training-only learned basis. The count families enumerate the
/// whole support up to a certified tail, and Gamma walks the continuum.
///
/// Smoothing is FROZEN at the supplied penalty `s_lambda`, and there are no
/// prior weights: a reweighted training row is not exchangeable with the test
/// row, so the guarantee would not apply.
///
/// Inputs (all in the fitted coefficient basis):
/// * `design` — training design `X` (`n × p`).
/// * `response` — training response `y` (length `n`): `{0,1}` for Bernoulli,
///   non-negative integers for Poisson and negative binomial, positive for
///   Gamma.
/// * `s_lambda` — the `p × p` positive semidefinite penalty `Sλ` in
///   unit-dispersion units; pass zeros for an unpenalized GLM.
/// * `x_star` — the test design row `x_*` (length `p`).
/// * `family` — `"bernoulli"`, `"poisson"`, `"negative_binomial"` or `"gamma"`.
/// * `alpha` — target miscoverage in `(0, 1)`.
/// * `theta` — the negative-binomial size (required for that family only).
/// * `offset`, `offset_star` — training offsets (default zeros) and the test
///   row's offset (default `0`).
///
/// Returns `{"intervals", "alpha", "n_augmented", "set_kind"}`: `intervals` is the sorted,
/// disjoint list of `(lo, hi)` pieces of the set (endpoints may be infinite).
/// For the discrete families each piece is the integer run `lo..=hi`.
#[pyfunction]
#[pyo3(signature = (
    design, response, s_lambda, x_star, family, alpha,
    theta = None, offset = None, offset_star = 0.0
))]
pub(crate) fn glm_full_conformal<'py>(
    py: Python<'py>,
    design: numpy::PyReadonlyArray2<'py, f64>,
    response: numpy::PyReadonlyArray1<'py, f64>,
    s_lambda: numpy::PyReadonlyArray2<'py, f64>,
    x_star: numpy::PyReadonlyArray1<'py, f64>,
    family: &str,
    alpha: f64,
    theta: Option<f64>,
    offset: Option<numpy::PyReadonlyArray1<'py, f64>>,
    offset_star: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let family = conformal_glm_family(family, theta)?;
    let x = design.as_array().to_owned();
    let y = response.as_array().to_owned();
    let sl = s_lambda.as_array().to_owned();
    let star = x_star.as_array().to_owned();
    let (n, p) = x.dim();
    let offset = match offset {
        Some(offset) => offset.as_array().to_owned(),
        None => Array1::<f64>::zeros(n),
    };

    let set = GlmFullConformalSubstrate::new(family, x, y, offset, sl, Some(0), Array1::zeros(p))
        // One test row: request position 0.
        .and_then(|substrate| substrate.prediction_set(&star, offset_star, alpha, 0))
        .map_err(py_value_error)?;

    let intervals: Vec<(f64, f64)> = set.intervals.iter().map(|i| (i.lo, i.hi)).collect();
    let out = PyDict::new(py);
    out.set_item("intervals", intervals)?;
    out.set_item("alpha", set.alpha)?;
    out.set_item("n_augmented", set.n_augmented)?;
    out.set_item("set_kind", "conservative_enclosure")?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn debiased_functional_seam_returns_finite_estimate_and_se_on_a_fit() {
        // A genuine penalized least-squares fit (the same regime the engine's
        // own oracle test uses), driven through the #1055 pyffi seam helper
        // `riesz_functional_gradient` + `debias_with_dense_hessian`. Asserts the
        // surfaced debiased path yields a finite estimate and SE, and that the
        // weighted-average-derivative target recovers the truth better than the
        // (oversmoothed) plug-in.
        let n = 80usize;
        let p = 3usize;
        let mut x = Array2::<f64>::zeros((n, p));
        let mut derivative_design = Array2::<f64>::zeros((n, p));
        let mut weights = Array1::<f64>::zeros(n);
        let beta_truth = ndarray::array![0.2, -0.4, 2.5];
        for row in 0..n {
            let z = row as f64 / (n - 1) as f64;
            x[[row, 0]] = 1.0;
            x[[row, 1]] = z;
            x[[row, 2]] = z * z;
            derivative_design[[row, 1]] = 1.0;
            derivative_design[[row, 2]] = 2.0 * z;
            weights[row] = 1.0 + 4.0 * z;
        }
        let y = x.dot(&beta_truth);
        let mut penalty = Array2::<f64>::zeros((p, p));
        penalty[[2, 2]] = 0.1;
        let h = &x.t().dot(&x) + &penalty;
        let rhs = x.t().dot(&y);
        // Solve H β = rhs via the engine-side Cholesky path used by the seam.
        let factor = {
            use gam::linalg::faer_ndarray::FaerCholesky;
            h.cholesky(faer::Side::Lower).expect("SPD")
        };
        let sensitivity = gam::solver::sensitivity::FitSensitivity::from_faer_cholesky(&factor, p);
        let beta_hat = sensitivity.apply(&rhs);
        let mu = x.dot(&beta_hat);
        let mut row_scores = Array2::<f64>::zeros((n, p));
        for row in 0..n {
            let residual = mu[row] - y[row];
            for col in 0..p {
                row_scores[[row, col]] = x[[row, col]] * residual;
            }
        }
        let penalty_beta = penalty.dot(&beta_hat);

        let gradient = riesz_functional_gradient(
            "average_derivative",
            None,
            None,
            Some(&derivative_design),
            Some(&weights),
        )
        .expect("seam builds average-derivative gradient");

        let input = RieszInput {
            beta: beta_hat.view(),
            functional_gradient: gradient.view(),
            row_scores: row_scores.view(),
            penalty_beta: penalty_beta.view(),
            leverage: None,
        };
        let report = debias_with_dense_hessian(&input, h.view()).expect("debiased report");

        assert!(report.theta_onestep.is_finite(), "debiased estimate finite");
        assert!(
            report.se.is_finite() && report.se > 0.0,
            "SE finite & positive"
        );

        let truth = gradient.dot(&beta_truth);
        let plugin_bias = (report.theta_plugin - truth).abs();
        let debiased_bias = (report.theta_onestep - truth).abs();
        assert!(
            (report.theta_onestep - report.theta_plugin).abs() > 1e-8,
            "fixture must exercise a nonzero orthogonal correction"
        );
        assert!(
            debiased_bias < plugin_bias,
            "orthogonal correction must strictly reduce bias: plugin={plugin_bias:.3e}, debiased={debiased_bias:.3e}"
        );

        // The point-evaluation and contrast targets must also yield finite gradients.
        let row0 = x.row(0).to_owned();
        let row1 = x.row(1).to_owned();
        let g_point = riesz_functional_gradient("point", Some(&row0), None, None, None)
            .expect("point gradient");
        assert_eq!(g_point.len(), p);
        let g_contrast =
            riesz_functional_gradient("contrast", Some(&row0), Some(&row1), None, None)
                .expect("contrast gradient");
        assert_eq!(g_contrast.len(), p);

        // Unknown target is a clean error, not a panic.
        assert!(riesz_functional_gradient("bogus", None, None, None, None).is_err());
    }

    #[test]
    fn lawley_factor_recovers_exponential_one_over_six_n() {
        // Exponential (Gamma-log, φ=1), intercept-only, tested = the intercept:
        // the null model has no parameters so ε_0 = 0 and the factor is
        // c = 1 + ε_n/1 = 1 + 1/(6n) (the module's certified fixture).
        for &n in &[8usize, 32] {
            let eta = 0.4;
            let kappas = vec![
                RowExpectedJets::gamma_log(eta, 1.0)
                    .kappas()
                    .expect("kappas");
                n
            ];
            let x = Array2::<f64>::ones((n, 1));
            let factor =
                lawley_lr_bartlett_factor(x.view(), &kappas, None, 0..1, 1.0).expect("factor");
            let expected = 1.0 + 1.0 / (6.0 * n as f64);
            assert!(
                (factor - expected).abs() < 1e-10,
                "n={n}: factor={factor} vs 1+1/(6n)={expected}"
            );
        }
    }

    /// ORACLE FIXTURE (#939 deliverable 3, #3535): the ingredient layout the FFI
    /// passes reproduces the Exponential-rate closed form. `yᵢ ~ Exp(θ)` is a
    /// single-coefficient canonical model, `ℓ(θ) = n ln θ − θΣy`, `θ̂ = n/Σy`.
    /// For `p = 1` the determinant form cancels `|Ŝ|` against `cᵀŜ⁻¹` and `|j̃|^{1/2}` against `(cᵀj̃⁻¹c)^{1/2}`, so
    /// `u = √ĵ·q̂/î`. Canonical ⇒ `Ŝ = î = ĵ = n/θ̂²` and `q̂ = (θ̂−θ₀)·î`, so `u`
    /// is the Wald root `(θ̂−θ₀)√ĵ`. One row with `s = √ĵ` at both fits and
    /// `Δℓ = (θ̂−θ₀)√ĵ` makes the empirical form equal the model form. The
    /// right-skewed exponential LR puts `r*` strictly between the Wald root and
    /// `r`.
    #[test]
    fn skovgaard_ffi_assembler_recovers_exponential_closed_form() {
        use gam::inference::skovgaard::{SkovgaardNuisanceInput, skovgaard_r_star_with_nuisance};
        use gam::linalg::roundoff::accumulation_growth;
        use ndarray::array;

        let n = 25.0_f64;
        let sum_y = 20.0_f64;
        let theta_hat = n / sum_y; // 1.25
        let theta0 = 1.0_f64;
        let ll = |t: f64| n * t.ln() - t * sum_y;
        let lr = 2.0 * (ll(theta_hat) - ll(theta0));
        let info = n / (theta_hat * theta_hat);
        let dtheta = theta_hat - theta0;
        let info_matrix = array![[info]];
        // The constrained fit's curvature n/θ₀² enters only through
        // |j̃|^{1/2}/(cᵀj̃⁻¹c)^{1/2}, which is 1 for p = 1.
        let info_null = array![[n / (theta0 * theta0)]];
        let row_score = array![[info.sqrt()]];
        let res = skovgaard_r_star_with_nuisance(&SkovgaardNuisanceInput {
            contrast: array![1.0_f64].view(),
            beta_hat: array![theta_hat].view(),
            beta_null: array![theta0].view(),
            lr_statistic: lr,
            observed_info_hat: info_matrix.view(),
            observed_info_null: info_null.view(),
            expected_info: info_matrix.view(),
            score_covariance: info_matrix.view(),
            loglik_covariance: array![dtheta * info].view(),
            row_scores_hat: row_score.view(),
            row_scores_null: row_score.view(),
            row_loglik_diff: array![dtheta * info.sqrt()].view(),
        })
        .expect("ffi-shape skovgaard");

        let tol = |x: f64| accumulation_growth(16) * x.abs();
        let r_expected = dtheta.signum() * lr.sqrt();
        assert!((res.r - r_expected).abs() <= tol(r_expected), "r = {}", res.r);
        let wald = dtheta * info.sqrt();
        assert!((res.u - wald).abs() <= tol(wald), "u = {} vs Wald {wald}", res.u);
        assert!(
            (res.u_empirical - res.u).abs() <= tol(res.u),
            "u_emp = {}",
            res.u_empirical
        );
        assert!(
            wald < res.r_star && res.r_star < r_expected,
            "need Wald < r* < r: Wald={wald} r*={} r={r_expected}",
            res.r_star
        );
        assert!((0.0..=1.0).contains(&res.p_value_corrected));
    }
}

/// Register the inference-instrument `#[pyfunction]`s and classes on the
/// extension module. Kept here (rather than inline in `lib.rs`) so the wiring
/// is one line at the call site.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(lawley_bartlett_factor, module)?)?;
    module.add_function(wrap_pyfunction!(
        lawley_bartlett_factor_estimated_lambda,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(skovgaard_r_star, module)?)?;
    module.add_function(wrap_pyfunction!(debiased_functional, module)?)?;
    module.add_function(wrap_pyfunction!(glm_full_conformal, module)?)?;
    Ok(())
}
