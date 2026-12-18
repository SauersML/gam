//! `log|H|` of a graded Hessian from its Cholesky factor, not from its eigenvalues (#1561).
//!
//! A strong penalty beside unit curvature grades `H` by ten orders of magnitude. An eigensolver may
//! be off by `p·ε·‖H‖₂` in every eigenvalue, the small ones included, and the outer criterion had
//! that as noise: `5·10⁻⁸` between two starts whose modes moved it by `5·10⁻¹⁰`. A Cholesky
//! factor's error is componentwise, so grading costs it nothing.

use super::*;
use ndarray::Array2;

const DIMENSION: usize = 12;

/// `H = D·A·D` with `A_ij = 2^−|i−j|`, and `D` one on the first half and `2^stiff` on the second.
/// Every entry is a power of two, so `H` is exact.
fn graded_hessian(stiff: i32) -> Array2<f64> {
    let scale = |i: usize| if i < DIMENSION / 2 { 0 } else { stiff };
    Array2::from_shape_fn((DIMENSION, DIMENSION), |(i, j)| {
        2.0_f64.powi(scale(i) + scale(j) - i.abs_diff(j) as i32)
    })
}

fn decomposed(h: &Array2<f64>, mode: PseudoLogdetMode) -> DenseSpectralOperator {
    DenseSpectralOperator::from_symmetric_with_mode(h, mode).expect("a positive definite matrix")
}

fn bound(operator: &DenseSpectralOperator) -> f64 {
    operator.logdet_forward_error().expect("a finite bound")
}

#[test]
fn the_determinant_of_a_graded_hessian_is_that_of_its_factor_1561() {
    const STIFF: i32 = 17;
    let h = graded_hessian(STIFF);
    // `det A = (3/4)^(p−1)`.
    let of_a = (DIMENSION - 1) as f64 * 0.75_f64.ln();
    let of_the_scales = f64::from(DIMENSION as i32 * STIFF) * std::f64::consts::LN_2;
    let exact = of_a + of_the_scales;
    let rounding =
        gam_linalg::roundoff::accumulation_growth(4) * (of_a.abs() + of_the_scales.abs());

    let spectral = decomposed(&h, PseudoLogdetMode::PositiveDefinite);
    let factored = decomposed(&h, PseudoLogdetMode::PositiveDefinite).with_cholesky_logdet(&h);
    let off = |operator: &DenseSpectralOperator| (operator.logdet() - exact).abs();
    let (by_eigenvalues, by_factor) = (off(&spectral), off(&factored));
    let (weyl, componentwise) = (bound(&spectral), bound(&factored));
    assert!(by_eigenvalues <= weyl + rounding, "off by {by_eigenvalues:e}, bound {weyl:e}");
    assert!(by_factor <= componentwise + rounding, "off by {by_factor:e}, bound {componentwise:e}");
    assert!(componentwise < weyl, "{componentwise:e} is not below {weyl:e}");
    assert!(by_eigenvalues > componentwise + rounding, "this matrix doesn't show the fault");
    // Traces and solves stay on the eigenpairs.
    assert_eq!(factored.active_rank(), DIMENSION);
    assert_eq!(factored.raw_eigenvalues, spectral.raw_eigenvalues);

    // A smooth spectrum prices `Σ ln r_ε(σ)`. With a factor it still does.
    let smooth = decomposed(&h, PseudoLogdetMode::Smooth);
    let (value, weyl) = (smooth.logdet(), bound(&smooth));
    let smooth = smooth.with_cholesky_logdet(&h);
    let off = (smooth.logdet() - value).abs();
    assert!(off <= weyl + bound(&smooth), "the smooth criterion moved by {off:e}");

    // Without grading the eigenvalues have the tighter bound, and their value stays.
    let identity = Array2::<f64>::eye(DIMENSION);
    let spectral = decomposed(&identity, PseudoLogdetMode::PositiveDefinite);
    let weyl = bound(&spectral);
    let kept = spectral.with_cholesky_logdet(&identity);
    assert!(kept.factored_logdet.is_none());
    assert_eq!(bound(&kept), weyl);
}

/// `λ_min(H) ≥ λ_min(A) ≥ 1/3`, since `D ⪰ I`. At `2^46` the eigensolver's band is above that,
/// though its eigenvalue is good to a few percent and the factor loses nothing to the grading. The
/// fold test read the band alone and refused the trial as a fold of the inner mode.
#[test]
fn a_softest_mode_the_factor_proves_positive_is_resolved() {
    let h = graded_hessian(23);
    let softest_and_band = |operator: &DenseSpectralOperator| {
        let span = InvertedSpan::from_dense_spectral(operator).expect("a fully active spectrum");
        let softest = span.eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
        (softest, span.rounding_band)
    };
    let spectral = decomposed(&h, PseudoLogdetMode::Smooth);
    let (softest, band) = softest_and_band(&spectral);
    assert!(softest <= band, "{softest:e} is above {band:e}: this matrix doesn't show the fault");

    let factored = spectral.with_cholesky_logdet(&h);
    let floor = factored.softest_floor.expect("the factor resolves every pivot");
    assert!(floor > 0.0 && floor <= 1.0, "{floor:e} is not under A's unit diagonal");
    let (softest, band) = softest_and_band(&factored);
    assert!(softest > band, "{softest:e} is not above {band:e}");
}
