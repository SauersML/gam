//! Which law a fit gives its score, and the score test that says whether that law moves with the
//! covariates.

use super::estimated_latent_law::LocalLawContext;
use super::*;
use gam_linalg::faer_ndarray::FaerEigh;
use ndarray::{Axis, array};

fn decide(
    z: &Array1<f64>,
    measure: LatentMeasureSpec,
    span: Option<&Array2<f64>>,
    local: bool,
) -> Result<LatentMeasureDecision, String> {
    let span = span.map(|span| span.view());
    let context =
        span.filter(|_| local).map(|features| LocalLawContext { features, feature_cols: vec![0] });
    let support = EmpiricalLatentMeasureSupport::Available;
    let weights = Array1::ones(z.len());
    build_latent_measure_decision(z, &weights, measure, span, context.as_ref(), support, "a test")
}

/// The mean and the variance of a law.
fn moments(law: &EmpiricalZGrid) -> [f64; 2] {
    let mean: f64 = law.pairs().map(|(u, w)| w * u).sum();
    [mean, law.pairs().map(|(u, w)| w * (u - mean).powi(2)).sum()]
}

/// A score is anchored on the law it has, on its own axis, whether it is skewed or has six values
/// of which four are the same. Declared Gaussian it is fitted all the same, for its law does not
/// move, but the fit carries the failed screen and the law that its error is measured under (#2926).
#[test]
fn a_score_that_is_not_gaussian_gets_its_own_law_2926() {
    let skewed = Array1::from_shape_fn(100, |i| -(1.0 - (i as f64 + 0.5) / 100.0).ln());
    for z in [skewed, array![0.0, 0.0, 0.0, 0.0, 10.0, -10.0]] {
        let decision = decide(&z, LatentMeasureSpec::Auto { grid_size: 5 }, None, false);
        let decision = decision.expect("a law");
        let LatentMeasureKind::GlobalEmpirical { grid } = &decision.kind else {
            panic!("{:?}", decision.kind);
        };
        assert!(matches!(decision.calibration, LatentMeasureCalibration::None));
        assert!(matches!(decision.consumed, LatentLawConsumed::EstimatedGlobal { .. }));
        let mean = z.sum() / z.len() as f64;
        let variance = z.iter().map(|z| (z - mean).powi(2)).sum::<f64>() / z.len() as f64;
        for (found, want) in moments(grid).into_iter().zip([mean, variance]) {
            assert!((found - want).abs() < 1e-10 * (1.0 + variance), "{found}, not {want}");
        }

        let declared = decide(&z, LatentMeasureSpec::StandardNormal, None, false).expect("a law");
        assert!(matches!(declared.kind, LatentMeasureKind::StandardNormal));
        assert!(declared.certificate_law.is_some());
        let LatentLawConsumed::DeclaredGaussian { adequacy: Some(adequacy), residual: None, .. } =
            &declared.consumed
        else {
            panic!("{:?}", declared.consumed);
        };
        assert!(!adequacy.passes(), "{}", adequacy.ledger());
    }
}

/// A Gaussian score reaches the closed form by declaration, and without one by the evidence, which
/// the fit then carries (#2926).
#[test]
fn a_gaussian_score_reaches_the_closed_form_2926() {
    let z = Array1::from_shape_fn(2001, |i| {
        standard_normal_quantile((i as f64 + 0.5) / 2001.0).expect("a quantile")
    });
    let declared = decide(&z, LatentMeasureSpec::StandardNormal, None, false).expect("a law");
    assert!(matches!(declared.consumed, LatentLawConsumed::DeclaredGaussian { .. }));
    let found = decide(&z, LatentMeasureSpec::Auto { grid_size: 17 }, None, false).expect("a law");
    let LatentLawConsumed::EstimatedGaussianAdequate { adequacy, .. } = &found.consumed else {
        panic!("{:?}", found.consumed);
    };
    assert!(adequacy.passes(), "{}", adequacy.ledger());
    for decision in [declared, found] {
        assert!(matches!(decision.kind, LatentMeasureKind::StandardNormal));
        assert!(matches!(decision.calibration, LatentMeasureCalibration::None));
    }
}

/// The score `0.8·c ± 0.35` moves with the covariate. Its law is then one of four, chosen after the
/// fit, which starts on the simplest that can be right: the residual has two values and fails the
/// Gaussian screen. The local law follows the mean over the span. Without covariates to tell where a
/// row is, no local law can be had, and the refusal names what can be declared instead (#905, #2926).
#[test]
fn a_score_that_moves_with_a_covariate_gets_a_moving_law_905_2926() {
    const ROWS: usize = 400;
    let covariate = Array1::linspace(-1.0, 1.0, ROWS);
    let residual = Array1::from_shape_fn(ROWS, |i| if i % 2 == 0 { 0.35 } else { -0.35 });
    let z = &covariate * 0.8 + &residual;
    let span = covariate.insert_axis(Axis(1));
    let auto = || LatentMeasureSpec::Auto { grid_size: 5 };

    let refusal = decide(&z, auto(), Some(&span), false).err().expect("a refusal");
    for part in ["conditional law moves on the marginal-index span", "conditional-location-scale"] {
        assert!(refusal.contains(part), "{refusal}");
    }

    let found = decide(&z, auto(), Some(&span), true).expect("a law");
    assert!(matches!(found.kind, LatentMeasureKind::GlobalEmpirical { .. }));
    assert!(matches!(found.calibration, LatentMeasureCalibration::ConditionalLocationScale(_)));
    let LatentLawConsumed::EstimatedMovingLaw {
        arm: MovingLawArm::LocationScaleEmpirical,
        certificate: None,
        ..
    } = &found.consumed
    else {
        panic!("{:?}", found.consumed);
    };
    let candidates = found.moving_law.expect("candidates");
    assert_eq!(candidates.fitted_arm(), MovingLawArm::LocationScaleEmpirical);
    let arms = [
        MovingLawArm::Gaussian,
        MovingLawArm::LocationScaleGaussian,
        MovingLawArm::LocationScaleEmpirical,
        MovingLawArm::Local,
    ];
    assert_eq!(candidates.arms(), &arms);
    let screen = candidates.screen_of(MovingLawArm::LocationScaleGaussian).expect("a screen");
    assert!(!screen.passes(), "{}", screen.ledger());

    let local = candidates.decision_for(MovingLawArm::Local, None).expect("the local law");
    assert!(matches!(local.calibration, LatentMeasureCalibration::None));
    let mean = |row: usize| {
        let law = local.kind.empirical_grid_for_training_row(row).expect("a row");
        moments(&law.expect("a law"))[0]
    };
    let rise = mean(ROWS - 1) - mean(0);
    assert!(rise > 0.8, "the mean rises by 1.6 over the span, that of the local law by {rise}");

    let declared = || LatentMeasureSpec::ConditionalLocationScale { grid_size: 5 };
    let decision = decide(&z, declared(), Some(&span), false).expect("a law");
    // Two values stay two values under a shift and a scale, so the closed form is never right.
    assert!(matches!(decision.kind, LatentMeasureKind::GlobalEmpirical { .. }));
    assert!(matches!(decision.calibration, LatentMeasureCalibration::ConditionalLocationScale(_)));
    let LatentLawConsumed::ConditionalLocationScale { calibrated: true, .. } = &decision.consumed
    else {
        panic!("{:?}", decision.consumed);
    };
    let refusal = decide(&z, declared(), None, false).err().expect("a refusal");
    assert!(refusal.contains("no span is available"), "{refusal}");
}

/// Contributions with no structure, different in every entry.
fn waves(rows: usize, columns: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, columns), |(i, j)| {
        (1.7 * ((i + 1) * (j + 1)) as f64 + 0.3 * (i * i) as f64).sin()
    })
}

fn p_value(contributions: &Array2<f64>, reference: ScoreReference) -> Option<f64> {
    robust_score_contributions_pvalue(contributions, 1, reference).expect("a test")
}

/// `s = 1.5` and `Ω̂ = 1 + 1 + 0.25`, so `D = s²/Ω̂ = 1` of 3 on one direction. The leverages are
/// 4/9, 4/9 and 1/9, so `Σh(1 − h) = 16/27`, `a + b = 11/16`, and the degrees of freedom are 11/24
/// and 11/12.
#[test]
fn the_score_test_reads_its_statistic_against_its_law() {
    let contributions = array![[1.0], [1.0], [-0.5]];
    for (reference, want) in [
        (ScoreReference::LargeSample, chi_square_sf(1.0, 1.0)),
        (ScoreReference::FreeSigns, fisher_snedecor_sf(1.0, 11.0 / 24.0, 11.0 / 12.0)),
    ] {
        let found = p_value(&contributions, reference).expect("one direction");
        assert!((found - want).abs() <= 1e-12 * want, "{reference:?}: {found}, not {want}");
    }
}

/// The law of `D` has its mean and its variance over all patterns of signs.
#[test]
fn the_law_of_the_score_test_has_the_moments_of_all_sign_patterns() {
    const ROWS: usize = 9;
    let contributions = waves(ROWS, 3);
    let (values, vectors) =
        contributions.t().dot(&contributions).eigh(faer::Side::Lower).expect("eigenvalues");
    let basis = contributions.dot(&vectors) / values.mapv(f64::sqrt);
    let statistics = Array1::from_shape_fn(1_usize << ROWS, |pattern: usize| {
        let signs =
            Array1::from_shape_fn(ROWS, |i| if (pattern >> i) & 1 == 1 { 1.0 } else { -1.0 });
        basis.t().dot(&signs).mapv(|v| v * v).sum()
    });
    let leverages = basis.map_axis(Axis(1), |row| row.dot(&row));
    let spread = leverages.iter().map(|h| h * (1.0 - h)).sum();
    let [explained, unexplained] = sign_symmetric_share_law(3, ROWS, spread).expect("a law");
    let (total, n) = (explained + unexplained, ROWS as f64);
    let mean = n * explained / total;
    let variance = n * n * explained * unexplained / (total * total * (0.5 * total + 1.0));
    for (found, want) in [(mean, statistics.mean().expect("many")), (variance, statistics.var(0.0))]
    {
        assert!((found - want).abs() <= 1e-10 * want, "{found}, not {want}");
    }
}

/// Twenty directions on forty rows, nearly all rows on one side: `D` is close to its largest value
/// 40, where a chi-square with twenty degrees of freedom still has a tail of 0.005.
#[test]
fn the_score_test_can_fire_with_two_rows_per_direction() {
    let mut contributions = waves(40, 20);
    contributions.column_mut(0).mapv_inplace(|wave| 1.0 + 0.3 * wave);
    let p = p_value(&contributions, ScoreReference::FreeSigns).expect("twenty directions");
    assert!(p < AUTO_Z_CONDITIONAL_RAO_ALPHA, "{p}");
    assert!(chi_square_sf(40.0, 20.0) > AUTO_Z_CONDITIONAL_RAO_ALPHA);
}

/// With as many directions as rows `D = n` on any data, which is no test and not a finding. A score
/// of zero on a singular `Ω̂` is evidence of nothing, `p = 1`. An overflow is an error.
#[test]
fn the_score_test_tells_no_evidence_from_no_test() {
    for columns in [6, 8] {
        assert_eq!(p_value(&waves(6, columns), ScoreReference::FreeSigns), None, "{columns}");
    }
    let balanced = array![[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]];
    for reference in [ScoreReference::LargeSample, ScoreReference::FreeSigns] {
        assert_eq!(p_value(&balanced, reference), Some(1.0), "{reference:?}");
    }
    let huge = array![[1e300, 1.0], [1e300, -1.0]];
    let refusal = robust_score_contributions_pvalue(&huge, 1, ScoreReference::FreeSigns);
    assert!(refusal.expect_err("an overflow").contains("not finite"));
}
