//! The moving-law certificate: its folds, its rule on losses whose differences are known, how it
//! scores an anchor, and that it keeps a true law.

use super::*;
use gam_test_support::rng::TestRng;
use ndarray::Axis;

/// A row's fold and partner follow its data: a table in reverse order has the same. The scored rows
/// are dealt evenly over the folds, and each has a scored partner in another fold. There are 1 001
/// of them, one more than a multiple of the folds, so the last row dealt meets its own fold where
/// the deal begins again and must skip it. A row without weight has the row dealt first as partner.
#[test]
fn folds_and_partners_follow_the_data_2926() {
    const ROWS: usize = 1003;
    let scored = |row: usize| row != 5 && row != 500;
    let deal = |row_at: fn(usize) -> usize| {
        let row = |i: usize| row_at(i) as f64;
        MovingLawFolds::from_data(
            Array2::from_shape_fn((ROWS, 1), |(i, _)| 2.0 * row(i).sin()).view(),
            &Array1::from_shape_fn(ROWS, |i| if scored(row_at(i)) { 1.0 } else { 0.0 }),
            Array2::from_shape_fn((ROWS, 2), |(i, j)| (row(i) * (j + 2) as f64).cos()).view(),
        )
        .expect("folds")
    };
    let backwards = |i: usize| ROWS - 1 - i;
    let (folds, reversed) = (deal(|i| i), deal(backwards));
    let mut counts = [0usize; MOVING_LAW_FOLDS];
    for row in 0..ROWS {
        let partner = folds.partner(row);
        assert!(scored(partner), "row {row}: its partner {partner} has no weight");
        assert_eq!(reversed.fold_of(backwards(row)), folds.fold_of(row), "row {row}");
        assert_eq!(backwards(reversed.partner(backwards(row))), partner, "row {row}");
        if scored(row) {
            counts[folds.fold_of(row)] += 1;
            assert_ne!(folds.fold_of(partner), folds.fold_of(row), "row {row} and its partner");
        }
    }
    let fewest = counts.iter().min().expect("folds");
    assert!(counts.iter().all(|count| count - fewest <= 1), "{counts:?}");
    assert_eq!(folds.partner(5), folds.partner(500));
}

const LADDER: [MovingLawArm; 4] = [
    MovingLawArm::Gaussian,
    MovingLawArm::LocationScaleGaussian,
    MovingLawArm::LocationScaleEmpirical,
    MovingLawArm::Local,
];

/// The losses `means[a] + ε_i + a·(−1)^i` of arm `a` on a thousand rows. The difference of two arms
/// `k` apart on the ladder has a known mean and the row-level standard error `k/√999`. Where a fold
/// holds rows of one parity they share that error, and it has the fold-level one `k/3`; otherwise
/// every fold holds both and it has none.
fn losses(
    means: [f64; 4],
    shared_in_folds: bool,
) -> (MovingLawFolds, Array1<f64>, Vec<Option<Vec<f64>>>) {
    const ROWS: usize = 1000;
    let rows_dealt_together = if shared_in_folds { 1 } else { 2 };
    let fold = |row: usize| row / rows_dealt_together % MOVING_LAW_FOLDS;
    let folds = MovingLawFolds {
        fold: (0..ROWS).map(|row| fold(row) as u8).collect(),
        partner: (0..ROWS).map(|row| (row + 1) % ROWS).collect(),
    };
    let of_row = |row: usize| {
        let common = 0.25 * (row as f64).cos();
        let sign = if row % 2 == 0 { 1.0 } else { -1.0 };
        Some((0..4).map(|arm| means[arm] + common + arm as f64 * sign).collect::<Vec<_>>())
    };
    (folds, Array1::ones(ROWS), (0..ROWS).map(of_row).collect())
}

/// The adequacy screen of normal quantiles, which pass it, or of their standardized squares, which
/// fail.
fn screen(gaussian: bool) -> Option<LatentNormalAdequacy> {
    const ROWS: usize = 2000;
    let score = Array1::from_shape_fn(ROWS, |k| {
        let x = standard_normal_quantile((k as f64 + 0.5) / ROWS as f64).expect("a probability");
        if gaussian { x } else { (x * x - 1.0) / 2.0_f64.sqrt() }
    });
    let screen = latent_z_normal_adequacy(&score, &Array1::ones(ROWS)).expect("a finite score");
    assert_eq!(screen.passes(), gaussian, "{}", screen.ledger());
    Some(screen)
}

/// The rule takes the simplest arm within one standard error of the lowest loss, the larger of the
/// row-level and the fold-level one. An arm whose Gaussian residual the data reject is scored, but
/// it is neither the lowest nor chosen, and a fit on it is refused.
#[test]
fn the_rule_takes_the_simplest_admissible_arm_within_one_standard_error_2926() {
    use MovingLawArm::{Gaussian, Local, LocationScaleEmpirical, LocationScaleGaussian};
    let rule = |means, shared, [gaussian, residual]: [bool; 2], fitted| {
        let (folds, weights, losses) = losses(means, shared);
        let screens = [screen(gaussian), screen(residual), None, None];
        MovingLawCertificate::from_row_losses(&LADDER, &screens, fitted, &folds, &weights, &losses)
    };
    let close = [0.5, 0.05, 0.02, 0.0];
    for (means, shared, passes, lowest, chosen) in [
        // The location-scale Gaussian arm is 0.79 standard errors behind the lowest.
        (close, false, [true, true], Local, LocationScaleGaussian),
        // Both location-scale arms are 1.58 behind.
        ([0.5, 0.1, 0.05, 0.0], false, [true, true], Local, Local),
        ([-0.5, 0.1, 0.05, 0.0], false, [true, true], Gaussian, Gaussian),
        // Every arm is more than three row-level errors behind, and within one of the folds.
        ([0.5, 0.2, 0.1, 0.0], true, [true, true], Local, Gaussian),
        // A rejected arm is passed over, at the lowest loss too.
        (close, false, [true, false], Local, LocationScaleEmpirical),
        ([-1.0, 0.05, 0.02, 0.0], false, [false, true], Local, LocationScaleGaussian),
    ] {
        let found = rule(means, shared, passes, LocationScaleEmpirical).expect("a certificate");
        let summary = found.summary();
        assert_eq!((found.rows, found.argmin, found.chosen), (1000, lowest, chosen), "{summary}");
        let lowest = LADDER.iter().position(|&arm| arm == lowest).expect("on the ladder");
        for (arm, score) in found.arms.iter().enumerate() {
            let apart = arm.abs_diff(lowest) as f64;
            for (got, want) in [
                (score.difference, means[arm] - means[lowest]),
                (score.row_se, apart / 999.0_f64.sqrt()),
                (score.fold_se, if shared { apart / 3.0 } else { 0.0 }),
            ] {
                assert!((got - want).abs() < 1e-12, "{want}: {score:?}");
            }
            assert_eq!(score.admissible(), passes.get(arm).is_none_or(|&passes| passes));
        }
    }
    assert_eq!(
        rule(close, false, [true, false], LocationScaleGaussian),
        Err(MovingLawError::FittedArmInadmissible(LocationScaleGaussian))
    );
}

/// A row without weight or without an anchor is not scored. A row's loss is the cross-entropy
/// summed over its anchors, where `0·ln 0 = 0`: the second one is certain at the row's own score,
/// so what an arm gives its complement costs nothing, even `−∞`.
#[test]
fn a_loss_is_the_cross_entropy_over_the_anchors_of_a_row_2926() {
    let (folds, mut weights, mut losses) = losses([0.5, 0.05, 0.02, 0.0], false);
    weights[3] = 0.0;
    losses[4] = None;
    let fitted = MovingLawArm::Local;
    let screens = [const { None }; 4];
    let certificate =
        MovingLawCertificate::from_row_losses(&LADDER, &screens, fitted, &folds, &weights, &losses);
    assert_eq!(certificate.expect("a certificate").rows, 998);

    let logs = |p: f64| (p.ln(), (-p).ln_1p());
    let anchor = |arms: [f64; 2], own: f64| MovingLawAnchor {
        arms: arms.map(logs).to_vec(),
        own: logs(own),
    };
    let loss = moving_law_row_losses(&[anchor([0.25, 0.5], 0.3), anchor([0.9, 1.0], 1.0)])
        .expect("losses")
        .expect("two anchors");
    let want = [
        -(0.3 * 0.25_f64.ln() + 0.7 * 0.75_f64.ln()) - 0.9_f64.ln(),
        -(0.3 * 0.5_f64.ln() + 0.7 * 0.5_f64.ln()),
    ];
    for (got, want) in loss.iter().zip(want) {
        assert!((got - want).abs() < 1e-15, "{got} vs {want}");
    }
    assert_eq!(moving_law_row_losses(&[]), Ok(None));
    let refused = moving_law_row_losses(&[anchor([f64::NAN, 0.5], 0.5)]);
    assert!(matches!(refused, Err(MovingLawError::NotAProbability(_))), "{refused:?}");
}

/// A tail keeps its logarithm where the probability underflows, and where it is far below the
/// resolution of another one it is compared with: `P = ½Φ(−40) + ½Φ(−39)` is no `f64`, and beside a
/// fitted anchor of `Φ(−5) ≈ 2.9e-7` a tail of `1e-25` still scores better than a thinner one on a
/// row that reaches it.
#[test]
fn an_anchor_keeps_a_tail_below_every_resolution_2926() {
    let law = EmpiricalZGrid { nodes: vec![0.0, 1.0], weights: vec![0.5, 0.5] };
    let at = |offset: f64| {
        log_grid_anchor_probabilities(&law, |u| Ok::<_, AnchorProbabilityFailure>(offset + u))
            .expect("log probabilities")
    };
    let (event, complement) = at(-40.0);
    let (low, high) = (normal_logcdf(-40.0), normal_logcdf(-39.0));
    let want = high + (0.5 + 0.5 * (low - high).exp()).ln();
    assert_eq!(normal_cdf(-39.0), 0.0);
    assert!((event - want).abs() < 1e-12 * want.abs(), "{event} vs {want}");
    assert!(complement.abs() < 1e-15, "{complement}");

    let (heavier, thinner) = (at(-11.5), at(-12.5));
    assert!(heavier.0.exp() < f64::EPSILON * normal_cdf(-5.0));
    let own = (normal_logcdf(-9.0), normal_logcdf(9.0));
    let loss = moving_law_row_losses(&[MovingLawAnchor { arms: vec![heavier, thinner], own }])
        .expect("losses")
        .expect("one anchor");
    assert!(loss[0] < loss[1] && loss[1].is_finite(), "{loss:?}");
}

/// `(P, 1 − P)` of `E[Φ(η(U))]` for `U ~ N(mean, sd²)` and `η` cubic on each piece
/// `(left, right, [c0, c1, c2, c3])`, by 16 Gauss–Legendre nodes on panels of `sd/256`, over
/// `mean ± 12 sd`: the mass outside is below `4e-33`. Every node is a plain `φ·Φ`, so it shares
/// nothing with the closed form or the certified rule.
pub(in crate::bms) fn reference_gaussian_anchor(
    pieces: &[(f64, f64, [f64; 4])],
    mean: f64,
    sd: f64,
) -> (f64, f64) {
    let (nodes, weights) = gam_math::special::gauss_legendre(16);
    let (mut event, mut complement) = (0.0, 0.0);
    for &(left, right, c) in pieces {
        let (lo, hi) = (left.max(mean - 12.0 * sd), right.min(mean + 12.0 * sd));
        let panels = ((hi - lo).max(0.0) * 256.0 / sd).ceil() as usize;
        let width = (hi - lo) / panels as f64;
        for panel in 0..panels {
            let center = lo + (panel as f64 + 0.5) * width;
            for (&x, &w) in nodes.iter().zip(weights.iter()) {
                let u = center + 0.5 * width * x;
                let mass = 0.5 * width * w * normal_pdf((u - mean) / sd) / sd;
                let eta = c[0] + u * (c[1] + u * (c[2] + u * c[3]));
                event += mass * normal_cdf(eta);
                complement += mass * normal_cdf(-eta);
            }
        }
    }
    (event, complement)
}

/// A Gaussian arm is scored by its exact expectation. At slopes of 10 and 20 a rule of 64 fixed
/// nodes missed `1 − P` by 2 % and 9 % (#4028).
#[test]
fn a_gaussian_arm_is_scored_exactly_at_steep_slopes_4028() {
    let (mean, sd) = (0.3, 0.8);
    let law = MovingLawRowLaw::Gaussian { mean, sd };
    for slope in [5.0, 10.0, 20.0] {
        for q in [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0] {
            // The intercept that makes `P = Φ(q)`.
            let intercept = q * (slope * sd).hypot(1.0) - slope * mean;
            let line = (f64::NEG_INFINITY, f64::INFINITY, [intercept, slope, 0.0, 0.0]);
            let want = reference_gaussian_anchor(&[line], mean, sd);
            let got = law
                .affine_anchor_log_probabilities::<MovingLawError>(intercept, slope)
                .expect("a probability");
            for (got, want) in [(got.0.exp(), want.0), (got.1.exp(), want.1)] {
                assert!((got / want - 1.0).abs() < 1e-12, "{slope}, {q}: {got} vs {want}");
            }
        }
    }
}

/// A survival row is anchored at its partner's time, because its own score had a part in its own
/// (#2949). The times are drawn from the model itself, `S(t | x, z) = Φ(−(α(q(t)) + b·z))`, with
/// `z | x ~ N(0.6 x, 0.64)`; a time counts through its index `q(t)` alone. At the true slope and
/// the partners' times the rule keeps that location-scale Gaussian law. At the rows' own times it
/// leaves the true law, for there the event probability at a row's score is a transform of its own
/// outcome and no draw from the law.
#[test]
fn a_survival_row_anchored_at_its_partners_time_keeps_the_true_law_2949() {
    const ROWS: usize = 12_000;
    const SHIFT: f64 = 0.6;
    const DRIVE: f64 = 1.2;
    let residual_sd = (1.0 - SHIFT * SHIFT).sqrt();
    // The slope on the standardized residual, where the closed form anchors.
    let slope = DRIVE * residual_sd;
    let mut rng = TestRng::new(0x2926_0A1C_0000_0001);
    let (mut x, mut z) = (Array1::<f64>::zeros(ROWS), Array1::<f64>::zeros(ROWS));
    let index = Array1::from_shape_fn(ROWS, |row| {
        x[row] = rng.normal();
        z[row] = SHIFT * x[row] + residual_sd * rng.normal();
        // `α + b·z = −Φ⁻¹(u)` with the anchor `α = q·√(1 + slope²) − b·m(x)`.
        let quantile = standard_normal_quantile(rng.unit()).expect("a probability");
        (DRIVE * (SHIFT * x[row] - z[row]) - quantile) / slope.hypot(1.0)
    });
    let weights = Array1::<f64>::ones(ROWS);
    let span = x.insert_axis(Axis(1));
    let evidence = estimated_latent_law::conditional_law_evidence(&z, &weights, Some(span.view()))
        .expect("the span test");
    let candidates = MovingLawCandidates::build(
        &z,
        &weights,
        span.view(),
        &estimated_latent_law::LocalLawContext { features: span.view(), feature_cols: vec![0] },
        DEFAULT_EMPIRICAL_LATENT_GRID_SIZE,
        evidence,
        "a test",
    )
    .expect("the candidates");
    assert_eq!(candidates.fitted_arm(), MovingLawArm::LocationScaleGaussian);

    let certificate = |timed_by: &dyn Fn(usize) -> usize| {
        let loss = |row: usize| {
            // `S = E[Φ(−(α + slope·u))]`.
            let alpha = index[timed_by(row)] * slope.hypot(1.0);
            let anchor = |law: &MovingLawRowLaw| {
                law.affine_anchor_log_probabilities::<MovingLawError>(-alpha, -slope)
                    .expect("a probability")
            };
            let own = EmpiricalZGrid { nodes: vec![candidates.own_score(row)], weights: vec![1.0] };
            let own = anchor(&MovingLawRowLaw::Finite(own));
            let arms = candidates.row_laws(row).expect("laws").iter().map(anchor).collect();
            moving_law_row_losses(&[MovingLawAnchor { arms, own }]).expect("losses")
        };
        candidates.certify(&weights, &(0..ROWS).map(loss).collect::<Vec<_>>()).expect("certified")
    };
    let partner = certificate(&|row| candidates.partner(row));
    assert_eq!(partner.chosen, MovingLawArm::LocationScaleGaussian, "{}", partner.summary());
    let own = certificate(&|row| row);
    assert_ne!(own.chosen, MovingLawArm::LocationScaleGaussian, "{}", own.summary());
}

/// A fit without a certificate says why. Such a record is saved and read back as it was, and what
/// asks for a certified fit is refused with the reason. A record without a reason is never saved.
#[test]
fn a_law_without_a_certificate_says_why_2926() {
    const REASON: &str = "the certificate was not taken for this fit";
    let record = |uncertified: Option<String>| LatentLawConsumed::EstimatedMovingLaw {
        evidence: ConditionalLawEvidence {
            mean_p_value: Some(1e-9),
            variance_p_value: Some(0.4),
            skewness_p_value: Some(0.5),
            alpha: AUTO_Z_CONDITIONAL_RAO_ALPHA,
        },
        arm: MovingLawArm::LocationScaleGaussian,
        contexts: 7,
        certificate: None,
        uncertified,
    };
    let stated = record(Some(REASON.to_string()));
    let text = serde_json::to_string(&stated).expect("text");
    assert_eq!(serde_json::from_str::<LatentLawConsumed>(&text).expect("a record"), stated);
    assert_eq!(stated.require_recorded("save"), Ok(()));
    let refusal = stated.require_certified("a certified fit").expect_err("no certificate");
    assert!(refusal.contains(REASON), "{refusal}");
    assert!(record(None).require_recorded("save").is_err());
}
