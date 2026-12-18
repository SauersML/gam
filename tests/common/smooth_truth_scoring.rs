//! Truth scoring for smooth suites with a known truth (#4377, #4411).
//!
//! A suite that passes on any error whose message lacks a substring cannot
//! fail for the behaviour it is named for, and one that checks a successful
//! fit only for finiteness, or against a multiple of the noise SD, passes a
//! fit that returns the mean. This helper scores a successful fit against
//! the known truth `f` with a derived bar instead.
//!
//! **What the fit estimates.** Let `f_B = X β_B` be the unpenalized
//! least-squares projection of the noise-free truth at the training rows
//! onto the fit's own training design `X` (minimum-norm through the SVD).
//! The remainder `r = f − f_B` is orthogonal to the columns of `X`, so for a
//! Gaussian identity-link fit at any fixed smoothing parameters
//! `β̂ = (XᵀX + S_λ)⁻¹ Xᵀ(X β_B + r + ε) = (XᵀX + S_λ)⁻¹ Xᵀ(X β_B + ε)`:
//! the fit is *exactly* the fit of the in-span truth `f_B`. The part of `f`
//! the basis cannot express (a step, an endpoint pin the truth violates, a
//! too-small basis) is the basis's own approximation floor `‖f_B − f‖`,
//! which no estimator in this basis can undo. It is reported and not charged to
//! the fit: a caller whose basis should express the truth has to bound it.
//! When the basis expresses `f`, `f_B = f`.
//!
//! With more columns than independent rows many `β_B` give the same values at
//! the rows and different ones at the probes. The equation above holds for each,
//! so `f_B` is the one closest to `f` at the probes.
//!
//! **The gate.** The fit's Bayesian band must cover `f_B` across the
//! function (Nychka 1988; Marra & Wood 2012). With the smoothing-corrected
//! posterior covariance `V`, the probe design `X_p`, `C = X_p V X_pᵀ`,
//! `s_i = √C_ii`, `e_i = f̂(x_i) − f_B(x_i)` and the probe correlation
//! `R = D⁻¹ C D⁻¹`, the statistic is `Q = (1/P) Σ e_i² / s_i²`. Under the
//! model behind the band `e ~ N(0, C)`, so `E[Q] = 1` and
//! `Var[Q] = 2·tr(R²)/P²`; the bound is the `1 − α` quantile of the
//! moment-matched scaled `χ²` (Satterthwaite), `Q ≈ g·χ²_h` with
//! `g = tr(R²)/P²`, `h = 1/g`. Smoothing bias adds to `e` while
//! over-smoothing shrinks `s`, so a fit that loses signal drives `Q ≫ 1`.

use gam::data::EncodedDataset;
use gam::linalg::faer_ndarray::FaerSvd;
use gam::smooth::build_term_collection_design;
use gam::test_support::calibration::audit_across_function_coverage;
use gam::test_support::reference::rmse;
use gam::{FitConfig, FitResult, StandardFitResult, fit_from_formula};
use ndarray::{Array1, Array2, Axis};

/// Declared family-wise false-alarm rate of one truth-scoring test; a test
/// that scores several cases splits it over them (Bonferroni).
pub const FAMILY_WISE_ALPHA: f64 = 0.01;

/// Fit `formula` to `data` as a Gaussian GAM, returning the standard fit or
/// the fit's own error text.
pub fn fit_gaussian(formula: &str, data: &EncodedDataset) -> Result<StandardFitResult, String> {
    let cfg = FitConfig {
        family: Some("gaussian".to_string()),
        ..FitConfig::default()
    };
    match fit_from_formula(formula, data, &cfg).map_err(|e| e.to_string())? {
        FitResult::Standard(fit) => Ok(fit),
        _ => Err("a Gaussian formula fit must return the standard fit variant".to_string()),
    }
}

/// Probe rows laid out like the training table (the response column may
/// hold any value; the design rebuild does not read it).
pub fn probe_matrix(rows: &[Vec<f64>]) -> Array2<f64> {
    let mut m = Array2::<f64>::zeros((rows.len(), rows[0].len()));
    for (i, row) in rows.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            m[[i, j]] = v;
        }
    }
    m
}

/// The least-squares solution of smallest norm of `x β = y`, and an
/// orthonormal basis, by rows, of the directions of `β` that `x` sees: those
/// with a singular value above the rounding error of a matrix of norm `size`.
fn least_squares(
    x: &Array2<f64>,
    y: &Array1<f64>,
    size: f64,
) -> Result<(Array1<f64>, Array2<f64>), String> {
    let (u, sv, vt) = x.svd(true, true).map_err(|e| format!("SVD of a design: {e:?}"))?;
    let (u, vt) = (u.ok_or("SVD returned no U")?, vt.ok_or("SVD returned no Vᵀ")?);
    let floor = size * f64::EPSILON * x.nrows().max(x.ncols()) as f64;
    let seen: Vec<usize> = (0..sv.len()).filter(|&k| sv[k] > floor).collect();
    let mut solution = Array1::zeros(x.ncols());
    for &k in &seen {
        solution.scaled_add(u.column(k).dot(y) / sv[k], &vt.row(k));
    }
    Ok((solution, vt.select(Axis(0), &seen)))
}

/// The coefficients `β_B`: the projection of `train_truth` onto the training
/// design, and among its solutions the one closest to `truth` at the rows of
/// `probes`.
fn best_coefficients(
    train: &Array2<f64>,
    train_truth: &[f64],
    probes: &Array2<f64>,
    truth: &[f64],
) -> Result<Array1<f64>, String> {
    let norm = |x: &Array2<f64>| x.iter().map(|v| v * v).sum::<f64>().sqrt();
    let (best, seen) = least_squares(train, &Array1::from(train_truth.to_vec()), norm(train))?;
    if seen.nrows() == train.ncols() {
        return Ok(best);
    }
    let unseen = probes - &probes.dot(&seen.t()).dot(&seen);
    let left = Array1::from(truth.to_vec()) - probes.dot(&best);
    Ok(best + least_squares(&unseen, &left, norm(probes))?.0)
}

/// The coverage verdict of one fit against its truth.
#[derive(Debug, Clone, Copy)]
pub struct Coverage {
    /// Across-the-function coverage statistic of `f̂ − f_B`.
    pub q: f64,
    /// Its `1 − α` bound.
    pub bound: f64,
    /// RMS of `f̂ − f` over the probes.
    pub rmse: f64,
    /// RMS of `f_B − f` over the probes (the basis's approximation floor).
    pub floor: f64,
    /// RMS of the standard errors of `f̂` over the probes.
    pub error: f64,
}

impl Coverage {
    pub fn covers(&self) -> bool {
        self.q <= self.bound
    }
}

impl std::fmt::Display for Coverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Q={:.3} (E=1, bound={:.3}) rmse(f̂−f)={:.4} floor rmse(f_B−f)={:.4} se={:.4}",
            self.q, self.bound, self.rmse, self.floor, self.error
        )
    }
}

/// Score `fit` against the known truth: `truth` at `probes` and
/// `train_truth` at the training rows (the noise-free signal, or `y` itself
/// for a noiseless fixture), at false-alarm rate `alpha`.
pub fn truth_coverage(
    fit: &StandardFitResult,
    probes: &Array2<f64>,
    truth: &[f64],
    train_truth: &[f64],
    alpha: f64,
) -> Result<Coverage, String> {
    let beta = &fit.fit.beta;
    let covariance = fit
        .fit
        .beta_covariance_corrected()
        .ok_or("fit carries no smoothing-corrected posterior covariance")?;
    let design = build_term_collection_design(probes.view(), &fit.resolvedspec)
        .map_err(|e| format!("design rebuild at probes: {e}"))?;
    let x = design.design.to_dense();
    let eta = x.dot(beta);
    let train = fit.design.design.to_dense();
    let best = x.dot(&best_coefficients(&train, train_truth, &x, truth)?);
    let missed = &eta - &best;
    // Radial columns are nearly collinear, and `x'Vx` is then a small difference of large numbers.
    // It was negative on a circle. A prediction takes its error from the root of `V`, as here. A
    // fit under constraints has the matrix alone.
    let (x, covariance) = match fit.fit.beta_covariance_corrected_root() {
        Some(root) => (x.dot(root), Array2::eye(root.ncols())),
        None => (x, covariance.clone()),
    };
    let band = audit_across_function_coverage(missed.view(), x.view(), covariance.view(), alpha);
    Ok(Coverage {
        q: band.q,
        bound: band.bound,
        rmse: rmse(&eta.to_vec(), truth),
        floor: rmse(&best.to_vec(), truth),
        error: ((x.dot(&covariance) * &x).sum() / truth.len() as f64).sqrt(),
    })
}

/// Fit `formula` and score it at false-alarm rate `alpha`; `Err` names a
/// refusal or a band that does not cover the basis's best approximation.
pub fn fit_and_score(
    formula: &str,
    data: &EncodedDataset,
    probes: &Array2<f64>,
    truth: &[f64],
    train_truth: &[f64],
    alpha: f64,
) -> Result<Coverage, String> {
    let fit = fit_gaussian(formula, data).map_err(|e| format!("refused: {e}"))?;
    let coverage = truth_coverage(&fit, probes, truth, train_truth, alpha)?;
    eprintln!("[truth-coverage] `{formula}` {coverage}");
    if coverage.covers() {
        Ok(coverage)
    } else {
        Err(format!("band misses the basis's best approximation: {coverage}"))
    }
}
