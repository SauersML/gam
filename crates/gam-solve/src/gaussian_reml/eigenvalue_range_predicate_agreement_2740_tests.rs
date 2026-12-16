use super::*;
use ndarray::array;

const LARGEST: f64 = 4.0;

#[test]
fn identity_penalty_keeps_every_mode_on_an_ill_conditioned_design_2833() {
    let x = Array2::from_shape_fn((12, 5), |(row, col)| {
        let t = 0.1 + 0.8 * row as f64 / 11.0;
        t.powi(col as i32) * 10.0_f64.powi(-(col as i32))
    });
    for scale in [1e-8, 1.0, 1e8] {
        let penalty = Array2::eye(5) * scale;
        let cache = build_gaussian_reml_eigen_cache_with_nullspace_dim(
            x.view(), penalty.view(), Some(0), None,
        ).expect("data conditioning cannot change the identity penalty's rank");
        assert_eq!(cache.penalty_rank, 5);
        assert_eq!(cache.nullity, 0);
        validate_gaussian_reml_eigen_cache(&cache, 5).unwrap();
        let mut invalid = cache.clone();
        invalid.penalty_rank = 4;
        invalid.nullity = 1;
        assert!(validate_gaussian_reml_eigen_cache(&invalid, 5).is_err(),
            "a supplied cache cannot silently discard a positive natural penalty mode");
        assert!(cache.penalty_eigenvalues[0] <
            penalty_range_tolerance(cache.penalty_eigenvalues.view()));
        let inverse = gaussian_reml_penalty_pseudoinverse_from_cache(&cache).unwrap();
        for row in 0..5 {
            for col in 0..5 {
                let expected = if row == col { 1.0 } else { 0.0 };
                assert!((scale * inverse[[row, col]] - expected).abs() < 1e-7,
                    "natural inverse ({row},{col}) = {} at scale {scale}",
                    scale * inverse[[row, col]]);
            }
        }
    }
}

/// Range: `4.0` and `1.0`. Disputed (positive, below `4.0·1e-10 = 4e-10`):
/// `5.0e-11` and `3.2e-18` — the second is the magnitude #2739 MEASURED on an
/// ordinary second-difference penalty. Null: an exact `0.0`.
///
/// `logdet_penalty_positive` is set to the log-determinant over the range
/// directions, as in the natural penalty rank calculation on a real cache:
/// it is the quantity the compactified limit differences
/// the eigenvalue sum against, so the fixture must denominate it the same way.
fn disputed_band_cache() -> GaussianRemlEigenCache {
    let eigenvalues = array![0.0, 3.2e-18, 5.0e-11, 1.0, LARGEST];
    let p = eigenvalues.len();
    GaussianRemlEigenCache {
        penalty_eigenvalues: eigenvalues,
        eigenvectors: Array2::eye(p),
        coefficient_basis: Array2::eye(p),
        data_null_basis: Array2::zeros((p, 0)),
        xtwx_fingerprint: 0,
        penalty_fingerprint: 0,
        logdet_xtwx: 0.0,
        logdet_penalty_positive: LARGEST.ln() + 1.0_f64.ln(),
        penalty_rank: 2,
        nullity: 3,
    }
}


/// The classification and the rank are the same question asked once.
#[test]
fn the_range_count_the_null_count_and_penalty_rank_are_one_predicate() {
    let cache = disputed_band_cache();
    let spectrum = PenaltyRangeSpectrum::of(&cache);

    assert_eq!(spectrum.nullity, cache.nullity);

    // NON-VACUITY: without a disputed band `δ > 0.0` and the relative test
    // coincide and every assertion below would pass on a fixture that could
    // never have exhibited the defect.
    let absolute_positive = cache
        .penalty_eigenvalues
        .iter()
        .filter(|delta| **delta > 0.0)
        .count();
    assert!(
        absolute_positive > cache.penalty_rank,
        "precondition unmet: the fixture carries no positive-but-null direction \
         (penalty_rank={}, eigenvalues passing `> 0.0`={absolute_positive})",
        cache.penalty_rank
    );

    assert_eq!(
        spectrum.rank(),
        cache.penalty_rank,
        "the classified range count must be the rank the cache reports"
    );
    assert_eq!(
        spectrum.iter().filter(|delta| *delta > 0.0).count(),
        cache.penalty_rank,
        "a `δ > 0.0` read of the CLASSIFIED spectrum must select exactly the \
         directions penalty_rank counted"
    );
    assert_eq!(
        spectrum.iter().filter(|delta| *delta == 0.0).count(),
        cache.nullity,
        "the null set must be the exact complement of the range set"
    );
}

/// `V′` from the log-determinant term is `½d·(Σ t/(1+t) − penalty_rank)`. The
/// sum and the offset are the same population, so as `λ→∞` the difference goes
/// to zero: `t/(1+t) = 1 − 1/(1+t)` leaves exactly `½d·Σ_range 1/(1+λδ)`.
/// Under the abandoned `δ > 0.0` the sum has more terms than the offset and
/// the residual saturates at half a mode per disputed direction instead.
#[test]
fn the_large_rho_logdet_gradient_vanishes_because_sum_and_offset_share_a_population() {
    let cache = disputed_band_cache();
    let spectrum = PenaltyRangeSpectrum::of(&cache);
    // This is an algebraic lambda -> infinity oracle, independent of the
    // optimizer's finite resolvability window. Saturate even the smallest
    // positive roundoff mode to distinguish the two range predicates.
    let smallest_positive = cache.penalty_eigenvalues.iter().copied()
        .filter(|&value| value > 0.0).fold(f64::INFINITY, f64::min);
    let limit_rho = (100.0 / smallest_positive).ln();
    let lambda = limit_rho.exp();
    let n_outputs = 1.0_f64;

    let (term, _edf) = gaussian_reml_logdet_term(&cache, limit_rho, n_outputs);

    // The bound is the analytic residual of the SAME sum, not a chosen
    // tolerance, widened by the accumulation of `rank` additions.
    let residual: f64 = spectrum
        .iter()
        .filter(|delta| *delta > 0.0)
        .map(|delta| 1.0 / (1.0 + lambda * delta))
        .sum();
    let bound = 0.5 * n_outputs * residual
        + ((spectrum.len() + 4) as f64) * f64::EPSILON * (cache.penalty_rank as f64);
    assert!(
        term.grad.abs() <= bound,
        "the large-λ log-determinant gradient is {} but the range-populated \
         residual bounds it by {bound:e}",
        term.grad
    );

    // NON-VACUITY: at the domain ceiling the disputed band is saturated, so the
    // `δ > 0.0` population would have left most of a whole mode in the
    // gradient — the two predicates are separated here by far more than the
    // bound above.
    let disputed_trace: f64 = (0..spectrum.len())
        .filter(|index| spectrum.get(*index) == 0.0)
        .map(|index| {
            let t = lambda * cache.penalty_eigenvalues[index];
            t / (1.0 + t)
        })
        .sum();
    assert!(
        disputed_trace > 0.5,
        "precondition unmet: the disputed band contributes only {disputed_trace} to \
         the trace at the domain ceiling, so an absolute `> 0.0` sum would barely differ \
         from the classified one and this test would be mute"
    );
    assert!(
        0.5 * n_outputs * disputed_trace > bound,
        "the disputed band's contribution {disputed_trace} does not clear the bound \
         {bound:e}; the assertion above cannot distinguish the two predicates"
    );
}
