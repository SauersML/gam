#![cfg(test)]
//! The pooled pilot, the covariance of the scores, the kernels of an ordinary row, and how the
//! score of a flexible one moves with an estimated `z`.

use super::super::family::*;
use super::super::test_support::{FlexFixture, five_point_law, rigid_standard_normal_tower};
use super::*;
use gam_test_support::rng::TestRng;
use ndarray::array;
use std::sync::Arc;

#[test]
fn a_response_weighted_on_one_outcome_has_no_pooled_probit_mode() {
    let z = array![-1.0, 0.0, 1.0, 2.0];
    let both = array![0.0, 1.0, 0.0, 1.0];
    let even = Array1::ones(4);
    // In the last case the failures carry no weight.
    for (y, weights) in [(Array1::zeros(4), &even), (Array1::ones(4), &even), (both.clone(), &both)]
    {
        for armed in [false, true] {
            let refusal = pooled_probit_baseline(&y, &z, weights, armed)
                .expect_err("one outcome has no finite probit intercept")
                .to_string();
            assert!(refusal.contains("both outcomes"), "{refusal}");
        }
    }
    let (intercept, slope) = pooled_probit_baseline(&both, &z, &even, false).expect("pilot");
    assert!(intercept.is_finite() && slope.is_finite());
}

/// Where `z` separates the outcomes the pooled likelihood has no finite mode, and the unarmed pilot
/// refuses with the separating threshold: on either side of it, with a tie at it, and also if a row
/// without weight lies on the wrong side.
#[test]
fn a_separating_z_has_no_pooled_probit_mode() {
    let apart = array![-2.0, -1.0, 1.0, 2.0, 5.0];
    let tied = array![-1.0, 0.0, 0.0, 1.0, 2.0];
    let last_dropped = array![1.0, 1.0, 1.0, 1.0, 0.0];
    for (z, y, weights, threshold, positive_above_threshold) in [
        (&apart, array![0.0, 0.0, 1.0, 1.0, 0.0], &last_dropped, 0.0, true),
        (&apart, array![1.0, 1.0, 0.0, 0.0, 1.0], &last_dropped, 0.0, false),
        (&apart, array![0.0, 0.0, 0.0, 1.0, 0.0], &last_dropped, 1.5, true),
        (&tied, array![0.0, 0.0, 1.0, 1.0, 1.0], &Array1::ones(5), 0.0, true),
    ] {
        let refusal = pooled_probit_baseline(&y, z, weights, false)
            .expect_err("a separated pooled probit has no finite mode");
        let expected = PooledScoreSeparation { threshold, positive_above_threshold };
        assert!(
            matches!(refusal, PooledPilotRefusal::Separated(found) if found == expected),
            "{refusal}"
        );
    }
}

/// `y = 1[z > 0]` over a normal `z` (#3217). The smallest margins are so small that Newton on the
/// likelihood walks the slope out to thousands before no step is representable, and that iterate
/// was once returned as a mode. The prior of the armed pilot vanishes along the separating ray, so
/// its mode is finite: a minimum of `F = NLL − ½ log|I|`, formed here from the distribution
/// function alone.
#[test]
fn a_separated_score_refuses_unarmed_and_has_a_finite_jeffreys_mode_3217() {
    let mut rng = TestRng::new(0x3217);
    let z = Array1::from_shape_fn(400, |_| rng.normal());
    let y = z.mapv(|z| f64::from(u8::from(z > 0.0)));
    let weights = Array1::ones(z.len());
    let refusal = pooled_probit_baseline(&y, &z, &weights, false)
        .expect_err("a separated pooled probit has no finite mode");
    assert!(
        matches!(&refusal, PooledPilotRefusal::Separated(found) if found.positive_above_threshold),
        "{refusal}"
    );

    let (intercept, slope) = pooled_probit_baseline(&y, &z, &weights, true).expect("armed pilot");
    assert!(slope > 0.0, "slope {slope}");
    let objective = |b0: f64, b1: f64| {
        let (mut nll, mut information) = (0.0, [0.0; 3]);
        for (&y, &z) in y.iter().zip(&z) {
            let eta = b0 + b1 * z;
            let (p, q) = (normal_cdf(eta), normal_cdf(-eta));
            nll -= if y > 0.5 { p.ln() } else { q.ln() };
            let density = normal_pdf(eta);
            let omega = if density > 0.0 { density * density / (p * q) } else { 0.0 };
            for (sum, power) in information.iter_mut().zip([1.0, z, z * z]) {
                *sum += omega * power;
            }
        }
        let [i00, i01, i11] = information;
        nll - 0.5 * (i00 * i11 - i01 * i01).ln()
    };
    let b0 = intercept * (1.0 + slope * slope).sqrt();
    let at_mode = objective(b0, slope);
    assert!(at_mode.is_finite(), "the information at slope {slope} is lost");
    for (d0, d1) in [(1e-3, 0.0), (-1e-3, 0.0), (0.0, 1e-3), (0.0, -1e-3)] {
        let moved = objective(b0 + d0, slope * (1.0 + d1));
        assert!(moved > at_mode, "F({d0}, {d1}) = {moved} <= F(mode) = {at_mode}");
    }
}

/// Only a symmetric, positive semidefinite matrix is a covariance. That of collinear scores is
/// singular, and an eigensolver returns its zeros with either sign, anywhere within its rounding
/// band, which is 5.7e-14 for the matrices here.
#[test]
fn a_covariance_is_symmetric_and_positive_semidefinite_932() {
    for (matrix, reason) in [
        (array![[1.0, 0.25], [0.25_f64.next_up(), 1.0]], "must be exactly symmetric"),
        (array![[1.0, 2.0], [2.0, 1.0]], "must be positive semidefinite"),
        (array![[1.0, 0.0], [0.0, -1.0e-12]], "must be positive semidefinite"),
    ] {
        let refusal = MarginalSlopeCovariance::full(matrix).expect_err("not a covariance");
        assert!(refusal.contains(reason), "{refusal}");
    }
    for matrix in [
        array![[1.0, 0.0], [0.0, 0.0]],
        array![[1.0, 0.0], [0.0, -1.0e-17]],
        array![[1.0, 1.0], [1.0, 1.0]],
    ] {
        let covariance = MarginalSlopeCovariance::full(matrix.clone()).expect("a covariance");
        assert_eq!(covariance.shape(), MarginalSlopeCovarianceShape::Full);
        assert_eq!(covariance.to_dense(), matrix);
        assert!((covariance.ones_quadratic_form() - matrix.sum()).abs() <= 1e-14);
    }
}

/// Scores that are all but uncorrelated keep their covariance: no threshold turns it into a
/// diagonal.
#[test]
fn a_tiny_correlation_of_the_scores_is_kept_932() {
    let tiny = 1.0e-14;
    let scores = array![[-1.0, -tiny], [1.0, tiny], [0.0, -1.0], [0.0, 1.0]];
    let covariance =
        marginal_slope_covariance_from_scores(scores.view(), &Array1::ones(4)).expect("covariance");
    let dense = covariance.to_dense();
    assert_eq!(covariance.shape(), MarginalSlopeCovarianceShape::Full);
    assert!(dense[[0, 1]] != 0.0 && dense[[0, 1]] == dense[[1, 0]], "{dense}");
    let direction = array![0.75, -1.25];
    let form = covariance.quadratic_form(&direction.to_vec()).expect("quadratic form");
    assert!((form - direction.dot(&dense.dot(&direction))).abs() <= 2.0e-15);
}

/// A diagonal covariance is read from its entries. The factors of the other two representations
/// give the same forms up to rounding.
#[test]
fn the_representations_of_a_covariance_share_its_quadratic_forms_932() {
    let single = MarginalSlopeCovariance::diagonal(array![3.75]).expect("a covariance");
    assert_eq!(single.ones_quadratic_form(), 3.75);
    assert_eq!(single.quadratic_form(&[1.0]), Ok(3.75));

    for covariance in [
        MarginalSlopeCovariance::diagonal(array![1.2, 0.7]),
        MarginalSlopeCovariance::full(array![[1.2, 0.0], [0.0, 0.7]]),
        MarginalSlopeCovariance::low_rank(array![[1.2_f64.sqrt(), 0.0], [0.0, 0.7_f64.sqrt()]]),
    ] {
        let covariance = covariance.expect("a covariance");
        let form = covariance.quadratic_form(&[0.35, -0.8]).expect("quadratic form");
        assert!((form - (1.2 * 0.35 * 0.35 + 0.7 * 0.8 * 0.8)).abs() <= 2.0e-15);
        assert!((covariance.ones_quadratic_form() - 1.9).abs() <= 2.0e-15);
    }
}

#[test]
fn signed_probit_stack_preserves_extreme_tail_derivatives_and_weight_sign() {
    let infinity = f64::INFINITY;
    let at_the_end = |weight| signed_probit_neglog_unary_stack(-infinity, weight);
    assert_eq!(at_the_end(2.0), [infinity, -infinity, 2.0, -0.0, -0.0]);
    assert_eq!(at_the_end(-2.0), [-infinity, infinity, -2.0, 0.0, 0.0]);

    let [_, first, second, third, fourth] = signed_probit_neglog_unary_stack(38.6, 1.0);
    assert_eq!(first, -0.0);
    assert!(second > 0.0 && second.is_subnormal(), "{second:e}");
    assert!(third < 0.0 && third.is_subnormal(), "{third:e}");
    assert!(fourth > 0.0 && fourth.is_subnormal(), "{fourth:e}");

    let [_, first, second, third, fourth] = signed_probit_neglog_unary_stack(-1.0e100, 1.0);
    assert_eq!([first, second, fourth], [-1.0e100, 1.0, -0.0]);
    assert!(third < 0.0 && third.is_finite(), "{third:e}");
}

/// Marginal index, slope, `z`, outcome and weight of ordinary rows.
const ROWS: [[f64; 5]; 7] = [
    [0.3, 0.2, 0.4, 1.0, 1.0],
    [-0.7, -0.5, -1.1, 0.0, 0.8],
    [0.05, 0.35, 0.0, 0.0, 1.3],
    [0.9, -0.15, 0.7, 1.0, 0.9],
    [-1.2, 0.6, -0.3, 1.0, 1.1],
    [2.1, 0.45, 1.6, 0.0, 0.7],
    [-2.4, -0.55, -1.4, 1.0, 1.4],
];

/// Value, gradient and Hessian of a row.
type Vgh = (f64, [f64; 2], [[f64; 2]; 2]);

fn flat((value, gradient, hessian): Vgh) -> Vec<f64> {
    [vec![value], gradient.to_vec(), hessian.concat()].concat()
}

/// The calibrated family has a probit marginal link and no other.
fn probit_map(eta: f64) -> BernoulliMarginalLinkMap {
    bernoulli_marginal_link_map(&InverseLink::Standard(gam_problem::StandardLink::Probit), eta)
        .expect("link map")
}

/// The marginal index is the linear predictor itself, however far out. A clamp there once had no
/// slope, and searches ended on it (#2978). Another link has no closed form.
#[test]
fn the_probit_link_is_exact_in_both_tails_2978() {
    for eta in [-32.84, -12.31, -8.0, 0.0, 7.66, 12.31, 32.84] {
        let map = probit_map(eta);
        assert_eq!([map.q, map.q1, map.q2, map.q3, map.q4], [eta, 1.0, 0.0, 0.0, 0.0]);
        assert_eq!(map.mu, normal_cdf(eta));
    }
    let probit = InverseLink::Standard(StandardLink::Probit);
    for eta in [f64::INFINITY, f64::NAN] {
        assert!(bernoulli_marginal_link_map(&probit, eta).is_err(), "{eta}");
    }
    let logit = bernoulli_marginal_link_map(&InverseLink::Standard(StandardLink::Logit), 0.5);
    assert!(logit.expect_err("a refusal").contains("requires link(type=probit)"));
}

/// Every channel that is compiled from the row's one expression, in every order of its indices,
/// against the same row in the generic Taylor algebra, whose products run in another order. The
/// scale is one near zero, where terms cancel.
#[test]
fn the_kernels_of_a_rigid_row_are_its_tower_932() {
    for scale in [1.0, 0.8] {
        for [eta, g, z, y, w] in ROWS {
            let marginal = probit_map(eta);
            let kernel = rigid_standard_normal_row_kernel(marginal, g, z, y, w, scale);
            let third = rigid_standard_normal_third_full(marginal, g, z, y, w, scale);
            let fourth = rigid_standard_normal_fourth_full(marginal, g, z, y, w, scale);
            let value = rigid_standard_normal_neglog_only(marginal.q, g, z, y, w, scale);
            let tower = rigid_standard_normal_tower(marginal, g, z, y, w, scale).expect("tower");
            for (channel, found, want) in [
                ("value", vec![value.expect("value")], vec![tower.v]),
                ("kernel", flat(kernel.expect("kernel")), flat((tower.v, tower.g, tower.h))),
                ("third", third.expect("third").concat().concat(), tower.t3.concat().concat()),
                (
                    "fourth",
                    fourth.expect("fourth").concat().concat().concat(),
                    tower.t4.concat().concat().concat(),
                ),
            ] {
                assert_eq!(found.len(), want.len());
                for (at, (found, want)) in found.iter().zip(&want).enumerate() {
                    let apart = (found - want).abs();
                    let magnitude = found.abs().max(want.abs()).max(1.0);
                    assert!(
                        apart.is_finite() && apart <= 32.0 * f64::EPSILON * magnitude,
                        "{channel}[{at}] at {eta}, scale {scale}: {found:.17e} against {want:.17e}"
                    );
                }
            }
        }
    }
}

/// Strongest direct HAND value/gradient/Hessian schedule for the rigid standard-normal Bernoulli
/// row. It retains the closed-form chain from the pre-#932 production code but uses the current
/// fused value/derivative probit stack, so the opponent pays one tail-kernel evaluation rather than
/// preserving the historical redundant two-call implementation. It carries the shipped kernel's
/// domain contract (a non-finite margin on an active row is an error), at the same point and the
/// same cost, so the race compares two kernels of one contract.
#[inline(always)]
fn hand_rigid_vgh(
    marginal: BernoulliMarginalLinkMap,
    g: f64,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> Result<Vgh, String> {
    let s = 2.0 * y - 1.0;
    let observed_slope = probit_scale * g;
    let g2 = observed_slope * observed_slope;
    let c = (1.0 + g2).sqrt();
    let c1 = probit_scale * observed_slope / c;
    let c_inv3 = 1.0 / (c * c * c);
    let c2 = probit_scale * probit_scale * c_inv3;
    let q = marginal.q;
    // η = q·c(g) + s_f·g·z, m = (2y−1)·η  (marginal_slope_standard_normal_scalar_eta).
    let eta = q * c + observed_slope * z;
    let m = s * eta;
    let stack = signed_probit_neglog_unary_stack(m, w);
    let (k1, k2) = (stack[1], stack[2]);
    let u1 = s * k1;
    let u2 = k2;
    let eta_q = c;
    let eta_g = q * c1 + probit_scale * z;
    let value = stack[0];
    // The same domain contract as the shipped kernel, at the same cost: a
    // non-finite row value is a non-finite margin on an active row.
    if !value.is_finite() {
        return Err(non_finite_signed_margin(marginal, g, z, y, w, probit_scale));
    }
    // rigid_transformed_gradient (in (η, g) primaries).
    let gradient = [u1 * eta_q * marginal.q1, u1 * eta_g];
    // primary_hessian in (q-index, g).
    let h00 = u2 * eta_q * eta_q;
    let h01 = u2 * eta_q * eta_g + u1 * c1;
    let h11 = u2 * eta_g * eta_g + u1 * q * c2;
    // rigid_transformed_hessian → (η, g).
    let grad_q = u1 * eta_q;
    let hessian = [
        [
            h00 * marginal.q1 * marginal.q1 + grad_q * marginal.q2,
            h01 * marginal.q1,
        ],
        [h01 * marginal.q1, h11],
    ];
    Ok((value, gradient, hessian))
}

#[inline(never)]
fn measured_production_rigid_vgh(
    marginal: BernoulliMarginalLinkMap,
    g: f64,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> Vgh {
    rigid_standard_normal_row_kernel(marginal, g, z, y, w, probit_scale)
        .expect("generated rigid row")
}

#[inline(never)]
fn measured_hand_rigid_vgh(
    marginal: BernoulliMarginalLinkMap,
    g: f64,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> Vgh {
    hand_rigid_vgh(marginal, g, z, y, w, probit_scale).expect("hand rigid row")
}

/// The shipped kernel against the chain by hand, which differentiates in the index `q` and then
/// applies the link. Both evaluate one closed form. Its longest entry takes about fifteen rounding
/// steps of ε/2 in either, and the probit stack multiplies an error of the margin by at most
/// `|m| ≲ 3` here, so they are within 45ε. An error of `1e-12` in `q1` must show on every row.
#[test]
fn the_kernel_of_a_rigid_row_is_the_chain_by_hand_932() {
    for scale in [1.0, 0.8] {
        for [eta, g, z, y, w] in ROWS {
            let marginal = probit_map(eta);
            let shipped = rigid_standard_normal_row_kernel(marginal, g, z, y, w, scale);
            let shipped = flat(shipped.expect("kernel"));
            let by_hand = |marginal| {
                flat(hand_rigid_vgh(marginal, g, z, y, w, scale).expect("chain by hand"))
            };
            let agrees = |by_hand: &[f64]| {
                shipped.iter().zip(by_hand).all(|(shipped, by_hand)| {
                    let magnitude = shipped.abs().max(by_hand.abs());
                    (shipped - by_hand).abs() <= 64.0 * f64::EPSILON * magnitude
                })
            };
            let right = by_hand(marginal);
            assert!(agrees(&right), "at {eta}, scale {scale}: {shipped:?} against {right:?}");
            let mut wrong = marginal;
            wrong.q1 *= 1.0 + 1e-12;
            assert!(!agrees(&by_hand(wrong)), "an error in q1 goes unseen at {eta}, scale {scale}");
        }
    }
}

/// Release speed gate for an ordinary row (#932): the shipped kernel must beat the chain by hand
/// that it replaced, for either outcome, as they are two live sign branches of the Mills ratio.
///
/// Last timed 2026-12-18 on a Xeon 6975P-C, ns per 64 rows, shipped / by hand: `y = 1` 2676 / 2825,
/// `y = 0` 2676 / 2870.
#[test]
fn release_measure_rigid_bernoulli_vgh_vs_hand_chain_932() {
    use gam_math::paired_timing::{SpeedGate, batched, paired_interleaved};

    if cfg!(debug_assertions) {
        return;
    }
    // One arm call evaluates this many rows: a single row is ~90 ns, of the same order as a closure
    // call, and the harness must not be what is measured.
    const BATCH: usize = 64;
    let probit_scale = 0.8;
    let mut gate = SpeedGate::open("RIGID-BERNOULLI-VGH-932");
    for (case, [eta, g, z, y, w]) in ROWS[..2].iter().copied().enumerate() {
        let marginal = probit_map(eta);
        // The harness perturbs by a negligible multiple of the running checksum. Each arm folds
        // value, gradient and Hessian back into it, so the row can be neither hoisted nor dropped.
        let timing = paired_interleaved(
            15,
            5_000,
            0x9320_0BAD ^ case as u64,
            batched(BATCH, |nudge| {
                let (value, gradient, hessian) =
                    measured_production_rigid_vgh(marginal, g + nudge, z, y, w, probit_scale);
                value + gradient[0] + hessian[0][0]
            }),
            batched(BATCH, |nudge| {
                let (value, gradient, hessian) =
                    measured_hand_rigid_vgh(marginal, g + nudge, z, y, w, probit_scale);
                value + gradient[0] + hessian[0][0]
            }),
        );
        gate.faster(&format!("y={y:.0}"), &timing, "production", "hand");
    }
    gate.finish();
}

/// What the correction for an estimated `z` reads of a flexible fit (#2303, #2484): how the score
/// moves with each row's own `z`, and with every node of an estimated law, with all intercepts
/// solved again. Both deviations have a part in it.
#[test]
fn a_flexible_score_moves_with_its_z_and_with_the_nodes_of_its_law() {
    let fixture = FlexFixture::new(LatentMeasureKind::StandardNormal, 3);
    let mut states = fixture.states(&fixture.beta);
    for (state, factor) in states[2..].iter_mut().zip([20.0, 15.0]) {
        state.beta *= factor;
    }
    let width = fixture.beta.len();
    let warp_end = 4 + states[2].beta.len();
    let score = |family: &BernoulliMarginalSlopeFamily| {
        let cache = family.build_exact_eval_cache(&states).expect("row intercepts");
        family.flex_joint_gradient(&states, &cache).expect("score").gradient
    };
    let check = |channel: &Array2<f64>,
                 count: usize,
                 moved: &dyn Fn(usize, f64) -> BernoulliMarginalSlopeFamily| {
        assert_eq!(channel.dim(), (count, width));
        let largest = channel.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
        for deviation in [4..warp_end, warp_end..width] {
            assert!(
                channel.slice(s![.., deviation]).iter().any(|value| value.abs() > 1e-4 * largest),
                "a deviation's score does not move"
            );
        }
        let h = 1e-5;
        for (k, analytic) in channel.rows().into_iter().enumerate() {
            let difference = (score(&moved(k, h)) - score(&moved(k, -h))) / (2.0 * h);
            for (j, (analytic, difference)) in analytic.iter().zip(&difference).enumerate() {
                assert!(
                    (analytic - difference).abs() <= 1e-6 * largest,
                    "number {k}, coefficient {j}: {analytic:e} against {difference:e}"
                );
            }
        }
    };
    let estimated = LatentMeasureKind::GlobalEmpirical { grid: five_point_law() };
    for latent_measure in [LatentMeasureKind::StandardNormal, estimated] {
        let family = BernoulliMarginalSlopeFamily { latent_measure, ..fixture.family.clone() };
        let channels = family.flex_score_zeta_channels(&states, width).expect("channels");
        check(&channels.direct, family.y.len(), &|row, by| {
            let mut moved = family.clone();
            Arc::make_mut(&mut moved.z)[row] += by;
            moved
        });
        let LatentMeasureKind::GlobalEmpirical { grid } = &family.latent_measure else {
            assert_eq!(channels.node.nrows(), 0, "a fixed law has no nodes to move");
            continue;
        };
        check(&channels.node, grid.nodes.len(), &|node, by| {
            let mut grid = grid.clone();
            grid.nodes[node] += by;
            BernoulliMarginalSlopeFamily {
                latent_measure: LatentMeasureKind::GlobalEmpirical { grid },
                ..family.clone()
            }
        });
        let refusal = family.flex_score_zeta_channels(&states, width - 1).err();
        assert!(refusal.is_some_and(|refusal| refusal.contains("covariance/frame mismatch")));
    }
}

/// At zero deviations a flexible row is the ordinary one, whose channels have a formula of their
/// own (#2484).
#[test]
fn without_deviations_a_flexible_score_moves_like_an_ordinary_one_2484() {
    let grid = five_point_law();
    let law = LatentMeasureKind::GlobalEmpirical { grid: grid.clone() };
    let fixture = FlexFixture::new(law, 3);
    let family = &fixture.family;
    let mut beta = fixture.beta.clone();
    beta.slice_mut(s![4..]).fill(0.0);
    let states = fixture.states(&beta);
    let flexible = family.flex_score_zeta_channels(&states, beta.len()).expect("channels");
    let ordinary = super::empirical_measure_sensitivity::rigid_empirical_score_zeta_channels(
        &family.base_link,
        &states[0].eta,
        &states[1].eta,
        &family.z,
        &family.y,
        &family.weights,
        family.probit_frailty_scale(),
        &grid,
        family.marginal_design.to_dense().view(),
        family.slope_design.to_dense().view(),
        4,
    )
    .expect("the ordinary fit's channels");
    for (flexible, ordinary) in
        [(&flexible.direct, &ordinary.direct), (&flexible.node, &ordinary.node)]
    {
        let largest = ordinary.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
        let apart = &flexible.slice(s![.., ..4]) - ordinary;
        assert!(apart.iter().all(|apart| apart.abs() <= 1e-9 * largest), "{apart:e}");
    }
}

/// The intercept `a` of a row under a finite law is the root of `Σ w Φ(a + s·b·z) = Φ(q)`. It is
/// held to a bisection of that equation on its smaller tail, whose sum of twelve terms is good to
/// `12 ε`: for both signs of the slope, with a frailty that shrinks it, and so far out that `Φ(q)`
/// rounds to one, where the solve once stalled (#2978). A steep slope at a middling index left its
/// bracket open, and the search stopped a fifth away from the root (#2927).
#[test]
fn the_intercept_of_a_row_is_the_root_of_its_equation_2978() {
    let nodes = [
        -1.8255629993581926,
        -1.2313276572905227,
        -0.8029379970544664,
        -0.8029379970544664,
        -0.4368079942486818,
        -0.09471751209927097,
        0.2473729700501398,
        0.6135029728559244,
        0.6135029728559244,
        1.0418926330919809,
        1.0418926330919809,
        1.6361279751596505,
    ];
    let weights = [1.0 / 12.0; 12];
    let mut rows = vec![(0.9335883753765901, 10.653187290718357, 1.0)];
    for q in [-32.84, -12.31, -7.66, -0.524, 0.0, 0.933, 7.66, 12.31, 32.84] {
        for slope in [-12.0, -3.7, -0.6, 0.0, 0.6, 3.7, 12.0] {
            rows.extend([1.0, 0.82].map(|scale| (q, slope, scale)));
        }
    }
    for (q, slope, scale) in rows {
        let tail = if q > 0.0 { -1.0 } else { 1.0 };
        let mean = |a: f64, of: fn(f64) -> f64| {
            nodes.iter().map(|z| of(tail * (a + scale * slope * z)) / 12.0).sum::<f64>()
        };
        let (mut low, mut high) = (-200.0_f64, 200.0_f64);
        for _ in 0..300 {
            let middle = 0.5 * (low + high);
            if tail * (mean(middle, normal_cdf) - normal_cdf(tail * q)) < 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        let root = 0.5 * (low + high);
        let sum_error = 48.0 * f64::EPSILON * mean(root, normal_cdf) / mean(root, normal_pdf);
        let bound = sum_error + 64.0 * f64::EPSILON * (1.0 + root.abs());
        let found = empirical_intercept(q, slope, scale, &nodes, &weights).expect("a root");
        assert!((found - root).abs() <= bound, "{q}, {slope}, {scale}: {found} vs {root}");
    }
}
