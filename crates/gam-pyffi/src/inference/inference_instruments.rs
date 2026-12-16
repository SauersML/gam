//! Inference instruments a caller applies to their own fit: the Lawley Bartlett
//! correction of a likelihood-ratio statistic (#939) and the full-conformal set
//! of a GLM at a fixed penalty (#942).
//!
//! The Lawley factor `c = E[W]/d` corrects the *likelihood-ratio* statistic. The
//! summary table's smooth-term test is a Wald statistic, which that factor does
//! not correct, so the correction is an explicit call.

use ndarray::Array1;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use gam::inference::full_conformal_glm::{ConformalGlmFamily, GlmFullConformalSubstrate};
use gam::inference::lawley::{
    RhoPenaltyComponent, RowExpectedJets, RowKappas, lawley_lr_bartlett_factor,
    lawley_lr_correction_estimated_lambda,
};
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
    module.add_function(wrap_pyfunction!(glm_full_conformal, module)?)?;
    Ok(())
}
