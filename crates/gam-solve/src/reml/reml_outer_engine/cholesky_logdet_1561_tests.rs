//! #1561 — a graded Hessian's `log|H|` from its LLT, not its eigenvalues.
//!
//! A large smoothing strength beside unit data curvature grades the penalized
//! Hessian by ten orders of magnitude. A backward-stable eigensolver perturbs it
//! normwise, `‖E‖₂ ≤ p·ε·‖H‖₂`, so each small eigenvalue carries an absolute
//! error of order `ε·‖H‖₂` and `Σ ln σ_i` moves by up to `p·ε·‖H‖₂·Σ 1/σ_i`.
//! Measured on the survival Weibull AFT curved arm (`quality_vs_lifelines_
//! weibull_aft_by`): the eigen-priced `½·log|H|` differed between a warm- and a
//! cold-started inner mode by `5.2·10⁻⁸` where the modes themselves moved the
//! exact value by `4.9·10⁻¹⁰`, and by `7.7·10⁻⁹` where they moved it by
//! `5·10⁻¹³`. That noise is the outer objective's value noise.
//!
//! An LLT's error is componentwise, `|δH| ≤ γ_(p+1)·|L||Lᵀ|`, so diagonal grading
//! costs it nothing. The fixture is `H = D·A·D` with `A` the Kac–Murdock–Szegő
//! matrix `A_ij = r^|i−j|` (`det A = (1 − r²)^(p−1)`) and `D` a diagonal of powers
//! of two, so `H` is exact in floating point and `log|H|` is known in closed form.

use super::*;
use ndarray::{Array1, Array2};

const DIMENSION: usize = 12;
const KMS_RATIO: f64 = 0.5;

/// The square root of a `2^34 ≈ 1.7·10¹⁰` smoothing strength, as a power of two.
const STIFF_EXPONENT: i32 = 17;

/// `D_ii = 2^e_i`: the first half at unit scale, the second half at `2^stiff`.
fn scale_exponents(stiff: i32) -> Vec<i32> {
    (0..DIMENSION)
        .map(|i| if i < DIMENSION / 2 { 0 } else { stiff })
        .collect()
}

/// `H = D·A·D`, exact: every `A_ij = r^|i−j|` with `r = ½` is a power of two,
/// and so is every product with the powers of two in `D`.
fn graded_hessian(stiff: i32) -> Array2<f64> {
    let exponents = scale_exponents(stiff);
    let mut h = Array2::<f64>::zeros((DIMENSION, DIMENSION));
    for i in 0..DIMENSION {
        for j in 0..DIMENSION {
            let kms = KMS_RATIO.powi(i.abs_diff(j) as i32);
            h[[i, j]] = kms * 2.0_f64.powi(exponents[i] + exponents[j]);
        }
    }
    h
}

/// `log|H| = (p − 1)·ln(1 − r²) + 2·Σ e_i·ln 2`, and the rounding band of
/// evaluating that sum.
fn exact_logdet() -> (f64, f64) {
    let kms_term = (DIMENSION - 1) as f64 * (1.0 - KMS_RATIO * KMS_RATIO).ln();
    let scale_term =
        2.0 * scale_exponents(STIFF_EXPONENT).iter().map(|&e| e as f64).sum::<f64>() * std::f64::consts::LN_2;
    let value = kms_term + scale_term;
    let band = gam_linalg::roundoff::accumulation_growth(4) * (kms_term.abs() + scale_term.abs());
    (value, band)
}

#[test]
fn graded_hessian_logdet_is_priced_inside_its_certified_band() {
    let h = graded_hessian(STIFF_EXPONENT);
    let (exact, reference_band) = exact_logdet();

    let spectral =
        DenseSpectralOperator::from_symmetric_with_mode(&h, PseudoLogdetMode::PositiveDefinite)
            .expect("the graded fixture is positive definite");
    let spectral_value = spectral.logdet();
    let spectral_band = spectral
        .logdet_forward_error()
        .expect("the Weyl bound is finite");
    let spectral_error = (spectral_value - exact).abs();

    let factored =
        DenseSpectralOperator::from_symmetric_with_mode(&h, PseudoLogdetMode::PositiveDefinite)
            .expect("the graded fixture is positive definite")
            .with_cholesky_logdet(&h);
    let factored_value = factored.logdet();
    let factored_band = factored
        .logdet_forward_error()
        .expect("the componentwise bound is finite");
    let factored_error = (factored_value - exact).abs();

    println!(
        "[#1561] exact={exact:.17e} eigh={spectral_value:.17e} |err|={spectral_error:.3e} \
         weyl={spectral_band:.3e} llt={factored_value:.17e} |err|={factored_error:.3e} \
         componentwise={factored_band:.3e} reference={reference_band:.3e}"
    );

    assert!(
        spectral_error <= spectral_band + reference_band,
        "the eigen-priced log|H| error {spectral_error:.3e} must sit inside its own Weyl \
         bound {spectral_band:.3e}"
    );
    assert!(
        factored_error <= factored_band + reference_band,
        "the LLT-priced log|H| error {factored_error:.3e} must sit inside its componentwise \
         bound {factored_band:.3e}"
    );
    assert!(
        factored_band < spectral_band,
        "the componentwise bound {factored_band:.3e} must be the tighter one on a graded \
         Hessian (Weyl {spectral_band:.3e}), or the operator does not install it"
    );
    assert!(
        spectral_error > factored_band + reference_band,
        "the fixture must exercise the defect: the eigen-priced error {spectral_error:.3e} \
         must exceed the band {factored_band:.3e} the operator now certifies"
    );
    assert_eq!(factored.active_rank(), DIMENSION);
}

#[test]
fn cholesky_logdet_is_not_installed_where_the_weyl_bound_is_tighter_or_the_mode_is_not_exact() {
    // Unit grading: the componentwise bound carries a `p·γ_(p+1)·‖H̃⁻¹‖_F` factor
    // the normwise one does not, and the spectral value is kept.
    let n = DIMENSION;
    let identity = Array2::<f64>::eye(n);
    let spectral = DenseSpectralOperator::from_symmetric_with_mode(
        &identity,
        PseudoLogdetMode::PositiveDefinite,
    )
    .expect("the identity is positive definite");
    let weyl = spectral
        .logdet_forward_error()
        .expect("the Weyl bound is finite");
    let kept = spectral.with_cholesky_logdet(&identity);
    assert!(kept.factored_logdet.is_none());
    assert_eq!(kept.logdet_forward_error(), Some(weyl));

    // A smooth spectral floor prices `Σ ln r_ε(σ)`, not the LLT's `Σ ln σ`: where the
    // LLT is installed there, its value carries the floor's exact share
    // `Σ ln(r_ε(σ)/σ)`, so it is the SAME smooth criterion, and it agrees with the
    // eigen-priced value inside the two bounds.
    let h = graded_hessian(STIFF_EXPONENT);
    let spectral_smooth =
        DenseSpectralOperator::from_symmetric_with_mode(&h, PseudoLogdetMode::Smooth)
            .expect("the graded fixture decomposes");
    let spectral_value = spectral_smooth.logdet();
    let spectral_band = spectral_smooth
        .logdet_forward_error()
        .expect("the Weyl bound is finite");
    let smooth = spectral_smooth.with_cholesky_logdet(&h);
    if let Some((value, band)) = smooth.factored_logdet {
        assert!(
            band < spectral_band,
            "installed only where its bound is the tighter: {band:.3e} vs {spectral_band:.3e}"
        );
        assert!(
            (value - spectral_value).abs() <= band + spectral_band,
            "the LLT-priced smooth value {value:.12e} is not the eigen-priced \
             {spectral_value:.12e} within {band:.3e} + {spectral_band:.3e}"
        );
    }
}

/// `λ_min(H) ≥ λ_min(A) ≥ (1 − r)/(1 + r) = 1/3`, since `D ⪰ I`. At `2^46` the eigensolver's
/// band is above that, so the fold test refused the trial as a fold of the inner mode, and a
/// solve along that mode was off by 5e-2. The SVD of the LLT's factor resolves the mode, and
/// the solve is right to that SVD's error: with `‖E‖₂ ≤ band` on `L` and `x = H⁻¹b`, it is
/// `band·(‖H⁻¹‖₂·‖Lᵀx‖ + ‖L⁻¹‖₂·‖x‖)` to first order.
#[test]
fn a_softest_mode_the_llt_proves_positive_is_resolved_and_solved() {
    let h = graded_hessian(23);
    let spectral = DenseSpectralOperator::from_symmetric_with_mode(&h, PseudoLogdetMode::Smooth)
        .expect("the graded fixture decomposes");
    let fold = |op: &DenseSpectralOperator| {
        let span = InvertedSpan::from_dense_spectral(op).expect("a fully active spectrum");
        let softest = span.eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
        (softest, span.rounding_band)
    };
    let (softest, band) = fold(&spectral);
    assert!(softest <= band, "the fixture must exercise the defect: {softest:.3e} vs {band:.3e}");

    // `b = e_0` at `D_00 = 1`, so `x = D⁻¹·A⁻¹e_0`, and `A⁻¹` is tridiagonal: its first column
    // is `(1, −r, 0, …)/(1 − r²)`.
    let mut rhs = Array1::<f64>::zeros(DIMENSION);
    rhs[0] = 1.0;
    let mut exact = Array1::<f64>::zeros(DIMENSION);
    exact[0] = 1.0 / (1.0 - KMS_RATIO * KMS_RATIO);
    exact[1] = -KMS_RATIO * exact[0];
    let solve_error = |op: &DenseSpectralOperator| {
        let gap = op.solve(&rhs) - &exact;
        gap.dot(&gap).sqrt()
    };
    let assembled_error = solve_error(&spectral);

    let factored = spectral.with_cholesky_logdet(&h);
    let (softest, band) = fold(&factored);
    assert!(softest > band, "{softest:.3e} vs {band:.3e}");
    let root_band = factored.root.as_ref().expect("priced from the factor").band;
    let bound = root_band
        * (exact.dot(&h.dot(&exact)).sqrt() / softest + exact.dot(&exact).sqrt() / softest.sqrt());
    let error = solve_error(&factored);
    assert!(error <= bound, "the solve is off by {error:.3e}, above {bound:.3e}");
    assert!(assembled_error > bound, "the defect must show: {assembled_error:.3e} vs {bound:.3e}");
}
