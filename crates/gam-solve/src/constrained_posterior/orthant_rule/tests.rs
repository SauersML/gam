//! The rule on the two captured faces, #2601 and #979, against independent
//! references, and its pieces against closed forms.

use super::*;
use gam_math::probability::{normal_cdf, normal_pdf};
use ndarray::array;

/// Upper limits on coordinates that are non-negative anyway, as walls; `∞` is none.
fn ceilings(upper: &[f64]) -> LinearInequalityConstraints {
    let finite: Vec<usize> = (0..upper.len()).filter(|&k| upper[k].is_finite()).collect();
    LinearInequalityConstraints {
        a: Array2::from_shape_fn((finite.len(), upper.len()), |(wall, k)| {
            if finite[wall] == k { -1.0 } else { 0.0 }
        }),
        b: finite.iter().map(|&k| -upper[k]).collect(),
    }
}

impl OrthantRule {
    /// The rule in the caller's coordinate order and without a tilt, which the tests measure
    /// both against. Each wall bounds one coordinate.
    fn in_given_order_untilted(
        mean: &Array1<f64>,
        walls: &LinearInequalityConstraints,
        covariance: &Array2<f64>,
    ) -> Result<Self, String> {
        let q = mean.len();
        let factor = gam_linalg::triangular::cholesky_factor_in_place(
            covariance.view(),
            gam_linalg::triangular::CholeskyGuard::FiniteStrict,
        )
        .ok_or_else(|| {
            "the constraint-normal covariance is not numerically positive definite".to_string()
        })?;
        let (mut rows, mut offset) = (Vec::new(), Vec::new());
        let (mut coordinate, mut ends) = (Vec::new(), Vec::new());
        for k in 0..q {
            coordinate.push(offset.len());
            rows.push(factor.row(k).to_owned());
            offset.push(mean[k]);
            for (wall, bound) in walls.a.rows().into_iter().zip(&walls.b) {
                if wall[k] != 0.0 {
                    rows.push(&factor.row(k) * wall[k]);
                    offset.push(wall[k] * mean[k] - bound);
                }
            }
            ends.push(offset.len());
        }
        let rows: Vec<_> = rows.iter().map(|row| row.view()).collect();
        let face = OrderedFace {
            rows: ndarray::stack(Axis(0), &rows).expect("rows of one length"),
            offset: Array1::from_vec(offset),
            ends,
            coordinate,
            start: Array1::zeros(q),
        };
        Ok(Self {
            nodes: TiltedFace {
                face,
                tilt: Array1::zeros(q),
                tilt_status: TiltStatus::Untilted { reason: "test rule".to_string() },
            },
            ..Self::new(mean, walls, covariance)?
        })
    }
}

/// Fold the first `nodes` nodes of one replicate lattice into `accumulator`.
fn fold_nodes(
    rule: &OrthantRule,
    accumulator: &mut OrthantAccumulator,
    replicate: usize,
    nodes: usize,
) {
    rule.for_each_block(replicate, 0, nodes, |block| {
        accumulator.fold(&block);
        Ok(())
    })
    .expect("orthant nodes");
}

/// Largest gap between two moment sets, measured in the pre-truncation scale
/// `sd_i = sqrt(W_ii)` so the comparison does not depend on how the constraint
/// rows happen to be scaled. The tests score one rule against another with it.
fn moment_relative_change(
    previous: &(Array1<f64>, Array2<f64>),
    current: &(Array1<f64>, Array2<f64>),
    w: &Array2<f64>,
) -> f64 {
    let q = current.0.len();
    let mut worst = 0.0f64;
    for i in 0..q {
        let sd_i = w[[i, i]].sqrt();
        worst = worst.max((current.0[i] - previous.0[i]).abs() / sd_i);
        for j in 0..q {
            let sd_j = w[[j, j]].sqrt();
            worst =
                worst.max((current.1[[i, j]] - previous.1[[i, j]]).abs() / (sd_i * sd_j));
        }
    }
    worst
}

/// The face that #2601's `monotone_decreasing` fit actually produces,
/// captured from the failing fit rather than guessed at.
///
/// `y ~ s(x, shape=monotone_decreasing)` on 300 rows of clean increasing
/// linear data — the `[monotone_decreasing]` parametrisation of
/// `test_gaussian_reml_fit_all_shape_constraints_do_not_panic`. All eleven
/// monotonicity coordinates are active.
///
///   wall depth   -0.66 .. +2.65 sd   (mild; two walls are on the FEASIBLE side)
///   max |corr|    0.691
///   corr eigenvalues 0.144 .. 1.920
fn refusing_face() -> (Array1<f64>, Array2<f64>) {
    let mean = Array1::from_vec(vec![
        -1.73263658148929162e-01, -1.61028415044015161e-01, -1.53745491056003519e-01,
        -1.14020228922959738e-01, -1.13372022294778579e-01, -5.68386260921473555e-02,
        -2.01787006225858517e-02, 7.79317061445884696e-04, 1.73520774327455551e-03,
        2.00473386863282976e-02, 4.22790949294645502e-02,
    ]);
    let w = Array2::from_shape_vec(
        (11, 11),
        vec![
            4.28613165678045412e-03, -6.40620724624387243e-04, -6.68752057617351208e-04,
            -5.83957865274831135e-04, -5.55233848052857893e-04, -7.90532734874588739e-04,
            -8.09846363272953844e-04, -2.35978352506513071e-04, -4.59953354398140966e-04,
            -2.40276816847910670e-04, -4.66860409610777736e-04, -6.40620724624387243e-04,
            4.30519348418363125e-03, -5.77958088890881253e-04, -7.08255560103122385e-04,
            -6.52329255706248488e-04, -4.23821703180157501e-04, -7.53554384768477959e-04,
            -1.29045376459765944e-04, -2.55856263721782311e-04, -3.25781213177120355e-04,
            -6.88688636712164021e-04, -6.68752057617351208e-04, -5.77958088890881253e-04,
            4.33564940679504254e-03, -6.74857893211149419e-04, -6.22390211789637811e-04,
            -7.39567533429216599e-04, -4.59996677084055332e-04, -3.33480282492368946e-04,
            -7.09611827680745955e-04, -1.43809374573677527e-04, -2.85910172307334801e-04,
            -5.83957865274831135e-04, -7.08255560103122385e-04, -6.74857893211149419e-04,
            4.23561983569142528e-03, -3.68170739599590739e-04, -2.42878795544258373e-04,
            -6.65817316820568449e-04, -7.99047220448408411e-05, -1.55911037671571136e-04,
            -1.76197943321878327e-04, -2.51754204620259080e-04, -5.55233848052857893e-04,
            -6.52329255706248488e-04, -6.22390211789637811e-04, -3.68170739599590739e-04,
            4.29588162752489629e-03, -7.57152955247313302e-04, -2.80188801979815898e-04,
            -2.28980327675770300e-04, -3.66373527157145380e-04, -9.83175770979363879e-05,
            -1.94759571987295659e-04, -7.90532734874588739e-04, -4.23821703180157501e-04,
            -7.39567533429216599e-04, -2.42878795544258373e-04, -7.57152955247313302e-04,
            4.82590971142383366e-03, -2.30789443520484135e-04, 5.11092628516201207e-04,
            4.74012818803116673e-04, -1.01494286876908989e-04, -2.04446376075374456e-04,
            -8.09846363272953844e-04, -7.53554384768477959e-04, -4.59996677084055332e-04,
            -6.65817316820568449e-04, -2.80188801979815898e-04, -2.30789443520484135e-04,
            4.97201788205004890e-03, -9.74102815703460092e-05, -1.93235956110176968e-04,
            5.67517929096417986e-04, 5.90297796785945318e-04, -2.35978352506513071e-04,
            -1.29045376459765944e-04, -3.33480282492368946e-04, -7.99047220448408411e-05,
            -2.28980327675770300e-04, 5.11092628516201207e-04, -9.74102815703460092e-05,
            1.15689169020833748e-03, 1.48276767553545967e-03, -4.51194193048010442e-05,
            -9.11302898497036765e-05, -4.59953354398140966e-04, -2.55856263721782311e-04,
            -7.09611827680745955e-04, -1.55911037671571136e-04, -3.66373527157145380e-04,
            4.74012818803116673e-04, -1.93235956110176968e-04, 1.48276767553545967e-03,
            4.05500634945223787e-03, -8.98171912603273025e-05, -1.81408583551147815e-04,
            -2.40276816847910670e-04, -3.25781213177120355e-04, -1.43809374573677527e-04,
            -1.76197943321878327e-04, -9.83175770979363879e-05, -1.01494286876908989e-04,
            5.67517929096417986e-04, -4.51194193048010442e-05, -8.98171912603273025e-05,
            1.17935427809862667e-03, 1.52706063180176217e-03, -4.66860409610777736e-04,
            -6.88688636712164021e-04, -2.85910172307334801e-04, -2.51754204620259080e-04,
            -1.94759571987295659e-04, -2.04446376075374456e-04, 5.90297796785945318e-04,
            -9.11302898497036765e-05, -1.81408583551147815e-04, 1.52706063180176217e-03,
            4.14230573743777988e-03,
        ],
    )
    .expect("11x11 captured constraint-normal covariance");
    (mean, w)
}

/// Effective sample size of the self-normalized node weights, as a fraction
/// of the nodes evaluated, and the decades the weights span. This is the
/// quantity that decides whether the estimator is a cubature or a Monte
/// Carlo draw wearing one's clothes.
fn weight_efficiency(rule: &OrthantRule, nodes: usize) -> (f64, f64) {
    let mut finite: Vec<f64> = Vec::new();
    rule.for_each_block(0, 0, nodes, |block| {
        finite.extend(block.log_weight().iter().filter(|value| value.is_finite()));
        Ok(())
    })
    .expect("orthant nodes");
    let hi = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lo = finite.iter().copied().fold(f64::INFINITY, f64::min);
    let sum: f64 = finite.iter().map(|v| (v - hi).exp()).sum();
    let sum_sq: f64 = finite.iter().map(|v| (2.0 * (v - hi)).exp()).sum();
    (
        (sum * sum / sum_sq) / nodes as f64,
        (hi - lo) / std::f64::consts::LN_10,
    )
}

/// The mechanism, measured on the real face: in the caller's order and
/// without the tilt the node weights span 26 decades and 99% of the
/// evaluated nodes contribute nothing; ordered and tilted they span a few
/// decades and most nodes count.
///
/// This is the assertion that would catch a regression of #2601 mechanism 3
/// from the direction the convergence test cannot see. A future change that
/// broke the tilt but left the tolerance reachable by brute force would pass
/// a convergence check and fail this one.
#[test]
fn the_tilt_turns_a_monte_carlo_draw_back_into_a_cubature_2601() {
    let (mean, w) = refusing_face();
    let q = mean.len();
    let walls = ceilings(&vec![f64::INFINITY; q]);

    let previous = OrthantRule::in_given_order_untilted(&mean, &walls, &w).expect("factor");
    let (untilted_ess, untilted_decades) = weight_efficiency(&previous, 1 << 16);
    let rule = OrthantRule::new(&mean, &walls, &w).expect("rule");
    assert!(
        matches!(rule.nodes.tilt_status, TiltStatus::Converged { .. }),
        "this face is tilted: {}",
        rule.nodes.tilt_status
    );
    let (tilted_ess, tilted_decades) = weight_efficiency(&rule, 1 << 16);

    println!(
        "MEASURE2601 caller-order untilted ess={:.4}% over {:.1} decades; \
         ordered tilted ess={:.4}% over {:.1} decades ({})",
        100.0 * untilted_ess,
        untilted_decades,
        100.0 * tilted_ess,
        tilted_decades,
        rule.nodes.tilt_status
    );
    assert!(
        untilted_ess < 0.05,
        "precondition: the untilted proposal wastes the node budget on this \
         face (ess {:.4}% of nodes)",
        100.0 * untilted_ess
    );
    assert!(
        tilted_ess > 0.5,
        "the tilt must make most nodes count; got ess {:.4}% of nodes over \
         {tilted_decades:.1} decades of weight",
        100.0 * tilted_ess
    );
    assert!(
        tilted_decades < 5.0,
        "the tilted weights must be nearly flat; got {tilted_decades:.1} decades"
    );
}

/// The behaviour #2601 mechanism 3 reports: this face must produce moments,
/// and they must be the RIGHT moments.
///
/// Correctness is scored against the caller-order UNTILTED rule carried far
/// past the production cap. That is an independent proposal — a different
/// estimator of the same integral — so agreement is evidence about the
/// answer rather than about one estimator's self-consistency. The band is
/// set by the reference's own error (~1.3e-2 at 2^20, measured), not by what
/// the production rule happens to produce.
#[test]
fn the_face_that_refuses_2601_produces_the_right_moments() {
    let (mean, w) = refusing_face();
    let q = mean.len();
    let walls = ceilings(&vec![f64::INFINITY; q]);

    // Pin the geometry, so a future capture that drifts cannot silently
    // inherit the conclusion drawn from this one.
    let sd: Vec<f64> = (0..q).map(|i| f64::sqrt(w[[i, i]])).collect();
    let depth: Vec<f64> = (0..q).map(|i| -mean[i] / sd[i]).collect();
    let depth_min = depth.iter().copied().fold(f64::INFINITY, f64::min);
    let depth_max = depth.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut corr_max = 0.0f64;
    for i in 0..q {
        for j in 0..i {
            corr_max = corr_max.max(f64::abs(w[[i, j]] / (sd[i] * sd[j])));
        }
    }
    assert!(
        depth_max < 3.0 && depth_min < 0.0,
        "the refusing face is MILD in depth ({depth_min:.2}..{depth_max:.2} sd), \
         which is what rules depth out as the cause"
    );
    assert!(
        corr_max > 0.6,
        "the refusing face is strongly correlated (max |corr| = {corr_max:.3}), \
         which is the regime that fails"
    );

    let (produced_mean, produced_cov) =
        truncated_moments(&mean, &walls, &w).expect("the face #2601 reports must produce moments");

    let previous = OrthantRule::in_given_order_untilted(&mean, &walls, &w).expect("factor");
    let mut reference = OrthantAccumulator::new(q);
    fold_nodes(&previous, &mut reference, 0, 1 << 20);
    let truth = reference.moments().expect("reference moments");
    let gap = moment_relative_change(&(produced_mean, produced_cov), &truth, &w);
    println!("MEASURE2601 gap vs caller-order untilted 2^20 reference: {gap:.3e}");
    assert!(
        gap < 3.0e-2,
        "the certified rule must agree with an INDEPENDENT untilted reference; \
         gap {gap:.3e} (the reference's own error at 2^20 is ~1.3e-2)"
    );
}

/// Before/after across the synthetic sweep that first identified
/// correlation as the driver: every face the caller-order untilted rule
/// could not resolve, the ordered tilted one resolves — and the ones it
/// already resolved it resolves no slower.
///
/// The sweep is what rules out tail depth: an 11-dimensional face FOUR
/// standard deviations deep converges in 16k nodes when the constraint
/// normals are uncorrelated, while correlation at ANY depth, including
/// 0.5 sd, does not converge at 2^20 without the tilt.
#[test]
fn the_tilt_resolves_every_correlated_face_the_sweep_could_not() {
    for &q in &[4usize, 8, 11] {
        for &c in &[0.5_f64, 1.0, 2.0, 4.0] {
            for &corr in &[0.0_f64, 0.6, 0.9] {
                let mut w = Array2::<f64>::zeros((q, q));
                for i in 0..q {
                    for j in 0..q {
                        w[[i, j]] = corr.powi((i as i32 - j as i32).abs());
                    }
                }
                let mean = Array1::<f64>::from_elem(q, -c);
                let walls = ceilings(&vec![f64::INFINITY; q]);
                let previous =
                    OrthantRule::in_given_order_untilted(&mean, &walls, &w).expect("factor");
                let (ess, decades) = weight_efficiency(&previous, 1 << 14);
                let rule = OrthantRule::new(&mean, &walls, &w).expect("rule");
                let (tilted_ess, tilted_decades) = weight_efficiency(&rule, 1 << 14);
                let outcome = truncated_moments(&mean, &walls, &w);
                println!(
                    "MEASURE2601 q={q} depth={c} corr={corr} \
                     ess {:.2}%->{:.2}% decades {decades:.1}->{tilted_decades:.1} {} ({})",
                    100.0 * ess,
                    100.0 * tilted_ess,
                    if outcome.is_ok() { "converged" } else { "REFUSED" },
                    rule.nodes.tilt_status
                );
                assert!(
                    outcome.is_ok(),
                    "q={q} depth={c} corr={corr} must converge: {:?}",
                    outcome.err()
                );
                assert!(
                    tilted_ess >= ess * 0.9,
                    "the tilt must never make a face WORSE: q={q} depth={c} \
                     corr={corr} ess {:.4}% -> {:.4}%",
                    100.0 * ess,
                    100.0 * tilted_ess
                );
            }
        }
    }
}

#[derive(serde::Deserialize)]
struct FaceReference {
    mean: Vec<f64>,
    variance: Vec<f64>,
    mean_standard_error: Vec<f64>,
}

#[derive(serde::Deserialize)]
struct FaceFixture {
    mean: Vec<f64>,
    /// The lower triangle, row by row.
    covariance: Vec<Vec<f64>>,
    reference: FaceReference,
}

/// The face the large-scale smoke CTN fit produces (#979): 120 retained
/// rows of the Khatri-Rao monotonicity cone `ψ(x_i)ᵀA[k,:] ≥ 0`, captured
/// from the `[orthant-face]` refusal of the shipped rule on 2026-09-02.
///
///   wall depth        -0.87 .. +3.60 sd   (79 rows have the ambient centre infeasible)
///   max |corr|         0.961
///   corr eigenvalues   1.9e-7 .. 18.6      (65 of 120 below 0.1)
///
/// The reference moments are an exact Hamiltonian Monte Carlo run on the
/// same truncated Gaussian — a different algorithm with no separation of
/// variables in it — with its own batch-means standard error carried.
fn face_979() -> (Array1<f64>, Array2<f64>, FaceReference) {
    let fixture: FaceFixture =
        serde_json::from_str(include_str!("../../constrained_posterior_face_979.json"))
            .expect("the #979 face fixture parses");
    let q = fixture.mean.len();
    let mean = Array1::from_vec(fixture.mean);
    let mut covariance = Array2::<f64>::zeros((q, q));
    for (i, row) in fixture.covariance.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            covariance[[i, j]] = *value;
            covariance[[j, i]] = *value;
        }
    }
    (mean, covariance, fixture.reference)
}

fn face_geometry(mean: &Array1<f64>, w: &Array2<f64>) -> (Vec<f64>, f64, f64, f64) {
    let q = mean.len();
    let sd: Vec<f64> = (0..q).map(|i| w[[i, i]].sqrt()).collect();
    let depth: Vec<f64> = (0..q).map(|i| -mean[i] / sd[i]).collect();
    let depth_min = depth.iter().copied().fold(f64::INFINITY, f64::min);
    let depth_max = depth.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut corr_max = 0.0f64;
    for i in 0..q {
        for j in 0..i {
            corr_max = corr_max.max((w[[i, j]] / (sd[i] * sd[j])).abs());
        }
    }
    (sd, depth_min, depth_max, corr_max)
}

/// The refusal that failed the large-scale bench, and its repair, on the
/// face itself: the rule that shipped collapses to a Monte Carlo draw at
/// 0.02% efficiency and could not certify at 2^20 nodes; the ordered,
/// saddle-point-tilted rule runs at ~25% efficiency, certifies, and agrees
/// with an exact HMC reference to within both estimators' errors.
#[test]
fn the_979_face_is_certified_and_matches_an_independent_reference() {
    let (mean, w, reference) = face_979();
    let q = mean.len();
    assert_eq!(q, 120, "the captured face has 120 retained rows");
    let walls = ceilings(&vec![f64::INFINITY; q]);
    let (sd, depth_min, depth_max, corr_max) = face_geometry(&mean, &w);
    assert!(
        depth_min < -0.5 && depth_max > 3.0 && corr_max > 0.9,
        "the fixture must be the deep, correlated face it was captured as \
         (depth {depth_min:.2}..{depth_max:.2}, max |corr| {corr_max:.3})"
    );

    let previous = OrthantRule::in_given_order_untilted(&mean, &walls, &w).expect("factor");
    let (previous_ess, previous_decades) = weight_efficiency(&previous, 1 << 14);
    let rule = OrthantRule::new(&mean, &walls, &w).expect("rule");
    let (ess, decades) = weight_efficiency(&rule, 1 << 14);
    println!(
        "MEASURE979 caller-order untilted ess={:.4}% over {previous_decades:.0} decades; \
         ordered tilted ess={:.2}% over {decades:.0} decades; tilt {}",
        100.0 * previous_ess,
        100.0 * ess,
        rule.nodes.tilt_status
    );
    assert!(
        previous_ess < 1e-3,
        "precondition: the shipped rule collapses on this face (ess {:.4}%)",
        100.0 * previous_ess
    );
    assert!(
        matches!(rule.nodes.tilt_status, TiltStatus::Converged { .. }),
        "the saddle point must be reached on this face: {}",
        rule.nodes.tilt_status
    );
    assert!(
        ess > 0.10,
        "the ordered tilted rule must keep at least a tenth of its nodes; got {:.3}%",
        100.0 * ess
    );

    let (moments_mean, moments_cov) =
        truncated_moments(&mean, &walls, &w).expect("the #979 face certifies");
    let mut worst_mean_gap = 0.0f64;
    let mut worst_variance_gap = 0.0f64;
    for i in 0..q {
        // Both estimators carry an error: the reference its batch-means
        // standard error, this rule its certified replicate error. Three of
        // each, added, is the band a genuine disagreement has to exceed.
        let band = 3.0 * (reference.mean_standard_error[i] + ORTHANT_MOMENT_RELATIVE_TOLERANCE * sd[i]);
        let gap = (moments_mean[i] - reference.mean[i]).abs();
        worst_mean_gap = worst_mean_gap.max(gap / sd[i]);
        assert!(
            gap <= band.max(0.01 * sd[i]),
            "coordinate {i}: certified mean {} against the HMC reference {} (gap {:.3e} sd, \
             band {:.3e} sd)",
            moments_mean[i],
            reference.mean[i],
            gap / sd[i],
            band / sd[i]
        );
        assert!(
            moments_mean[i] > 0.0,
            "coordinate {i}: the truncated mean is interior, got {}",
            moments_mean[i]
        );
        let variance_gap = (moments_cov[[i, i]] - reference.variance[i]).abs() / reference.variance[i];
        worst_variance_gap = worst_variance_gap.max(variance_gap);
        assert!(
            variance_gap < 0.05,
            "coordinate {i}: certified variance {} against the HMC reference {} \
             (relative gap {variance_gap:.3e})",
            moments_cov[[i, i]],
            reference.variance[i]
        );
    }
    println!(
        "MEASURE979 worst mean gap vs HMC {worst_mean_gap:.3e} sd, worst variance gap \
         {worst_variance_gap:.3e} relative"
    );
}

/// The saddle point is a root of the stationarity system, on both captured
/// faces, at the accuracy Newton certifies.
#[test]
fn the_saddle_point_is_stationary_on_the_captured_faces() {
    let (mean, w, _) = face_979();
    let walls = ceilings(&vec![f64::INFINITY; mean.len()]);
    let rule = OrthantRule::new(&mean, &walls, &w).expect("rule");
    match &rule.nodes.tilt_status {
        TiltStatus::Converged {
            iterations,
            residual,
        } => {
            println!("MEASURE979 saddle: {iterations} Newton steps, residual {residual:.3e}");
            assert!(*residual < 1e-8, "residual {residual:.3e}");
            assert!(*iterations < 200, "{iterations} Newton steps");
        }
        TiltStatus::Untilted { reason } => panic!("the #979 face must be tilted: {reason}"),
    }
    let (mean, w) = refusing_face();
    let walls = ceilings(&vec![f64::INFINITY; mean.len()]);
    let rule = OrthantRule::new(&mean, &walls, &w).expect("rule");
    assert!(
        matches!(rule.nodes.tilt_status, TiltStatus::Converged { residual, .. } if residual < 1e-8),
        "the #2601 face must be tilted: {}",
        rule.nodes.tilt_status
    );
}

/// Twelve normals so close to parallel that given the others each keeps down to 1e-4 of its
/// deviation. Newton's method on the walls themselves ends far from the saddle point there and
/// leaves the rule untilted, with half as many nodes that count.
#[test]
fn a_face_of_nearly_parallel_normals_reaches_its_saddle_point() {
    let w = Array2::from_shape_fn((12, 12), |(i, j)| {
        let distance = i.abs_diff(j) as f64 / 5.0;
        (-0.5 * distance * distance).exp() + if i == j { 1e-9 } else { 0.0 }
    });
    let mean = Array1::from_shape_fn(12, |i| 5.0 * (0.9 * i as f64).cos());
    let walls = ceilings(&[f64::INFINITY; 12]);
    let rule = OrthantRule::new(&mean, &walls, &w).expect("rule");
    assert!(
        matches!(rule.nodes.tilt_status, TiltStatus::Converged { .. }),
        "the face must be tilted: {}",
        rule.nodes.tilt_status
    );
    let mut untilted = OrthantRule::new(&mean, &walls, &w).expect("rule");
    untilted.nodes.tilt.fill(0.0);
    let (plain, _) = weight_efficiency(&untilted, 1 << 14);
    let (tilted, _) = weight_efficiency(&rule, 1 << 14);
    assert!(tilted > 1.5 * plain, "efficiency {plain:.3} untilted, {tilted:.3} tilted");
}

/// A two-sided coordinate is tilted like any other.
#[test]
fn a_box_face_is_tilted() {
    let mean = array![-1.5, -0.8, 0.3];
    let w = array![[1.0, 0.7, 0.4], [0.7, 1.0, 0.6], [0.4, 0.6, 1.0]];
    let walls = ceilings(&[1.0, f64::INFINITY, 2.5]);
    let rule = OrthantRule::new(&mean, &walls, &w).expect("rule");
    assert!(
        matches!(rule.nodes.tilt_status, TiltStatus::Converged { residual, .. } if residual < 1e-8),
        "a box face reaches its saddle point: {}",
        rule.nodes.tilt_status
    );
    assert!(
        rule.nodes.tilt.iter().any(|value| value.abs() > 1e-3),
        "a face with infeasible ambient centre carries a nonzero tilt, got {:?}",
        rule.nodes.tilt
    );
    let untilted = OrthantRule::in_given_order_untilted(&mean, &walls, &w).expect("factor");
    let (plain, _) = weight_efficiency(&untilted, 1 << 14);
    let (tilted, _) = weight_efficiency(&rule, 1 << 14);
    assert!(
        tilted >= plain * 0.9,
        "the tilt must not make the box face worse: {plain:.4} -> {tilted:.4}"
    );
}

/// The interval law the ordering and the saddle point read, against the
/// textbook forms evaluated directly through `Φ` and `φ`, and its end
/// derivatives against central differences of its own mean.
#[test]
fn the_truncated_standard_normal_matches_its_closed_forms() {
    let direct = |low: f64, high: f64| -> (f64, f64) {
        let mass = normal_cdf(high) - normal_cdf(low);
        ((normal_pdf(low) - normal_pdf(high)) / mass, mass.ln())
    };
    for &(low, high) in &[
        (1.5, f64::INFINITY),
        (-0.5, 1.2),
        (-3.0, -1.0),
        (0.2, 0.9),
        (-2.0, f64::INFINITY),
    ] {
        let law = truncated_standard_normal(low, high).expect("representable");
        let (mean, log_mass) = if high.is_finite() {
            direct(low, high)
        } else {
            (normal_pdf(low) / (1.0 - normal_cdf(low)), (1.0 - normal_cdf(low)).ln())
        };
        assert!(
            (law.mean - mean).abs() < 1e-12 * (1.0 + mean.abs()),
            "[{low}, {high}] mean {} vs direct {mean}",
            law.mean
        );
        assert!(
            (law.log_mass - log_mass).abs() < 1e-12 * (1.0 + log_mass.abs()),
            "[{low}, {high}] log mass {} vs direct {log_mass}",
            law.log_mass
        );
        let h = 1e-5;
        let mean_at = |low: f64, high: f64| truncated_standard_normal(low, high).expect("shifted").mean;
        let [with_low, with_high] = law.end_derivatives(low, high);
        for (name, analytic, difference) in [
            ("low", with_low, mean_at(low + h, high) - mean_at(low - h, high)),
            ("high", with_high, mean_at(low, high + h) - mean_at(low, high - h)),
        ] {
            assert!(
                (analytic - difference / (2.0 * h)).abs() < 1e-7,
                "[{low}, {high}] {name} end: {analytic} vs central difference {}",
                difference / (2.0 * h)
            );
        }
    }
    // Reflection: the slab `[−3, −1]` is the mirror of `[1, 3]`.
    let left = truncated_standard_normal(-3.0, -1.0).expect("left slab");
    let right = truncated_standard_normal(1.0, 3.0).expect("right slab");
    assert!((left.mean + right.mean).abs() < 1e-14);
    assert!((left.log_mass - right.log_mass).abs() < 1e-14);
    let ([near, far], [far_mirrored, near_mirrored]) =
        (right.end_derivatives(1.0, 3.0), left.end_derivatives(-3.0, -1.0));
    assert!((near - near_mirrored).abs() < 1e-12 && (far - far_mirrored).abs() < 1e-12);
    // Deep tail: the half-line at 30 sd has the Mills mean `30 + 1/30 − …`
    // and a finite log mass; nothing here goes through `1 − Φ`.
    let deep = truncated_standard_normal(30.0, f64::INFINITY).expect("deep half-line");
    assert!(deep.log_mass.is_finite() && deep.log_mass < -400.0, "{}", deep.log_mass);
    assert!((deep.mean - 30.033).abs() < 1e-3, "{}", deep.mean);
    let [with_wall, _] = deep.end_derivatives(30.0, f64::INFINITY);
    assert!(with_wall > 0.99 && with_wall < 1.0, "{with_wall}");
    // A wall at −∞ truncates nothing.
    let none = truncated_standard_normal(f64::NEG_INFINITY, f64::INFINITY).expect("whole line");
    assert_eq!(none.log_mass, 0.0);
    assert_eq!(none.mean, 0.0);
    assert_eq!(none.end_derivatives(f64::NEG_INFINITY, f64::INFINITY), [0.0, 0.0]);
    // Crossed walls carry no mass.
    assert!(truncated_standard_normal(1.0, 0.5).is_none());
}

#[derive(serde::Deserialize)]
struct WalledFace {
    mean: Vec<f64>,
    covariance: Vec<Vec<f64>>,
    walls: Vec<Vec<f64>>,
    bounds: Vec<f64>,
    reference_mean: Vec<f64>,
    reference_variance: Vec<f64>,
}

/// A face with 25 walls over 11 coordinates, from an interval-censored fit with 300 simulated rows.
/// Some walls have next to nothing left once the first directions are placed. The references are the
/// mean and the variance of 4.2 million draws inside, in the coordinates' own deviations.
#[test]
fn a_face_with_more_walls_than_coordinates_keeps_its_covariance() {
    let fixture: WalledFace =
        serde_json::from_str(include_str!("../../constrained_posterior_face_walls.json"))
            .expect("the face parses");
    let matrix = |rows: &[Vec<f64>]| {
        Array2::from_shape_fn((rows.len(), fixture.mean.len()), |(i, j)| rows[i][j])
    };
    let (mean, w) = (Array1::from_vec(fixture.mean.clone()), matrix(&fixture.covariance));
    let bounds = Array1::from_vec(fixture.bounds.clone());
    let walls = LinearInequalityConstraints { a: matrix(&fixture.walls), b: bounds };
    let deviation = w.diag().mapv(f64::sqrt);

    let face = ordered_face(&mean, &walls, &w).expect("ordered");
    let own = face.rows.select(Axis(0), &face.coordinate);
    // A settled row gives up what is left of it below its resolution. That is up to 1e-6 of its
    // deviation with 11 coordinates, and the moments are right to 3e-3.
    for ((i, j), product) in own.dot(&own.t()).indexed_iter() {
        let gap = (product - w[[i, j]]) / (deviation[i] * deviation[j]);
        assert!(gap.abs() < 2e-6, "the rows of coordinates {i} and {j} are off by {gap:.2e}");
    }

    let (found, covariance) = truncated_moments(&mean, &walls, &w).expect("moments");
    let band = 3.0 * ORTHANT_MOMENT_RELATIVE_TOLERANCE;
    for i in 0..mean.len() {
        let center = found[i] / deviation[i];
        let variance = covariance[[i, i]] / w[[i, i]];
        let references = (fixture.reference_mean[i], fixture.reference_variance[i]);
        assert!(
            (center - references.0).abs() < band && (variance - references.1).abs() < band,
            "coordinate {i}: mean {center}, variance {variance}, not {references:?}"
        );
    }
}

/// The ordering places the least probable coordinate first, and its rows carry the covariance.
#[test]
fn the_ordering_integrates_the_most_constraining_coordinate_first() {
    let mean = array![2.0, -1.0, 0.5];
    let w = array![[1.0, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 1.0]];
    let face = ordered_face(&mean, &ceilings(&[f64::INFINITY; 3]), &w).expect("ordered");
    assert_eq!(
        face.coordinate[1], 0,
        "the coordinate with the least marginal mass (mean −1) goes first, got {:?}",
        face.coordinate
    );
    for i in 0..3 {
        for j in 0..3 {
            let product = face.rows.row(face.coordinate[i]).dot(&face.rows.row(face.coordinate[j]));
            assert!(
                (product - w[[i, j]]).abs() < 1e-12,
                "the rows of coordinates {i} and {j} give {product} against their covariance {}",
                w[[i, j]]
            );
        }
        assert_eq!(face.offset[face.coordinate[i]], mean[i]);
    }
    // Every node the rule produces comes back in the caller's order: with
    // independent coordinates the marginal truncated means are exact and
    // must land on the coordinate they belong to.
    let diagonal = Array2::from_diag(&array![1.0, 4.0, 0.25]);
    let mean = array![-0.5, 1.0, -2.0];
    let walls = ceilings(&[f64::INFINITY; 3]);
    let rule = OrthantRule::new(&mean, &walls, &diagonal).expect("rule");
    assert_ne!(rule.nodes.face.coordinate[0], 0, "the diagonal face is reordered");
    let (moments_mean, _) = truncated_moments(&mean, &walls, &diagonal).expect("moments");
    for i in 0..3 {
        let (exact, _) =
            scalar_truncated_moments(mean[i], diagonal[[i, i]], f64::INFINITY).expect("scalar");
        assert!(
            (moments_mean[i] - exact[0]).abs() < 2.0 * ORTHANT_MOMENT_RELATIVE_TOLERANCE * diagonal[[i, i]].sqrt(),
            "coordinate {i}: {} vs exact {}",
            moments_mean[i],
            exact[0]
        );
    }
}

/// The pooled accumulator is the accumulator of the union of the nodes.
#[test]
fn pooled_accumulators_are_the_union_of_their_nodes() {
    let (mean, w) = refusing_face();
    let q = mean.len();
    let walls = ceilings(&vec![f64::INFINITY; q]);
    let rule = OrthantRule::new(&mean, &walls, &w).expect("rule");
    let mut single = OrthantAccumulator::new(q);
    let mut parts: Vec<OrthantAccumulator> = (0..4).map(|_| OrthantAccumulator::new(q)).collect();
    for (replicate, part) in parts.iter_mut().enumerate() {
        fold_nodes(&rule, part, replicate, 1 << 10);
        fold_nodes(&rule, &mut single, replicate, 1 << 10);
    }
    let mut pooled = OrthantAccumulator::new(q);
    for part in &parts {
        pooled.absorb(part);
    }
    let (pooled_mean, pooled_cov) = pooled.moments().expect("pooled moments");
    let (single_mean, single_cov) = single.moments().expect("single moments");
    assert!(moment_relative_change(&(pooled_mean, pooled_cov), &(single_mean, single_cov), &w) < 1e-12);
    assert!(
        (pooled.effective_sample_size() - single.effective_sample_size()).abs()
            < 1e-9 * single.effective_sample_size()
    );
}
