use super::marginal_slope::cell_node_moments;
use super::*;
use crate::bms::LatentMeasureKind;
use crate::coefficient_law::{CoefficientLaw, FunctionalScale, Functionals};
use crate::inference::model::SavedLatentZNormalization;
use crate::inference::predict_io::{
    BernoulliMarginalSlopePredictor, LatentConditioningSpan, PredictInput,
};
use crate::probability::{normal_cdf, normal_pdf};

/// gam#4086: a functional that is constant over the nodes has zero posterior variance at any node
/// count. The raw `E f² − (E f)²` of the same nodes cancels to a negative number.
#[test]
fn a_constant_functional_has_exactly_zero_spread_at_many_nodes_4086() {
    let nodes = 1060;
    let weight = 1.0 / nodes as f64;
    let mut moment = PosteriorMoment::EMPTY;
    let mut raw = 0.0_f64;
    for _ in 0..nodes {
        moment.merge(weight, PosteriorMoment::point(1.0));
        raw += weight;
    }
    assert!(raw - raw * raw < -128.0 * f64::EPSILON, "the raw moments no longer cancel: {raw}");
    assert_eq!((moment.mean(), moment.variance()), (1.0, 0.0));
}

/// The pairwise merge is the exact weighted mean and centred second moment
/// of the merged nodes, whatever the order or weight scale.
#[test]
fn posterior_moment_merge_matches_two_pass_moments() {
    let nodes = [(0.5, 3.0), (0.125, -1.0), (0.25, 7.5), (0.125, 2.0)];
    let total: f64 = nodes.iter().map(|&(w, _)| w).sum();
    let mean = nodes.iter().map(|&(w, v)| w * v).sum::<f64>() / total;
    let variance =
        nodes.iter().map(|&(w, v)| w * (v - mean) * (v - mean)).sum::<f64>() / total;

    let mut forward = PosteriorMoment::EMPTY;
    for &(w, v) in &nodes {
        forward.merge(w, PosteriorMoment::point(v));
    }
    let mut halves = [PosteriorMoment::EMPTY; 2];
    for (index, &(w, v)) in nodes.iter().enumerate() {
        halves[index % 2].merge(w, PosteriorMoment::point(v));
    }
    let mut pooled = PosteriorMoment::EMPTY;
    pooled.merge(3.0, halves[1]);
    pooled.merge(3.0, halves[0]);
    for moment in [forward, pooled.scaled(0.25)] {
        assert!((moment.mean() - mean).abs() <= 4.0 * f64::EPSILON * mean.abs());
        assert!((moment.variance() - variance).abs() <= 8.0 * f64::EPSILON * variance);
    }
}

#[test]
fn probit_survival_hazard_uses_density_over_survival() {
    let eta = 2.0;
    let eta_t = 0.3;

    let (cum, hazard) =
        probit_survival_hazard_components(eta, eta_t).expect("valid components");

    let survival = normal_cdf(-eta);
    let expected_cum = -survival.ln();
    let expected_hazard = normal_pdf(eta) * eta_t / survival;
    assert!((cum - expected_cum).abs() <= 1e-14);
    assert!((hazard - expected_hazard).abs() <= 1e-14);
}

#[test]
fn probit_survival_hazard_stays_finite_in_right_tail() {
    let eta = 40.0;
    let eta_t = 9.694_340_360_912_401e-5;

    let event_density =
        (-0.5_f64 * eta * eta).exp() / (2.0 * std::f64::consts::PI).sqrt() * eta_t;
    assert_eq!(event_density, 0.0);

    let (cum, hazard) =
        probit_survival_hazard_components(eta, eta_t).expect("valid tail components");
    assert!(cum > 800.0, "right-tail cumulative hazard was {cum}");
    assert!(
        (3.87e-3..3.89e-3).contains(&hazard),
        "right-tail hazard was {hazard}"
    );
}

#[test]
fn probit_survival_hazard_accepts_zero_time_derivative_as_flat_hazard() {
    let (cum, hazard) =
        probit_survival_hazard_components(1.0, 0.0).expect("zero derivative is flat hazard");
    assert!(cum > 0.0);
    assert_eq!(hazard, 0.0);
}

#[test]
fn saved_marginal_slope_hazard_replay_differentiates_moving_slope_2767() {
    let predictor = BernoulliMarginalSlopePredictor {
        beta_marginal: ndarray::array![1.0],
        beta_slope: ndarray::array![1.0],
        beta_score_warp: None,
        beta_link_dev: None,
        base_link: InverseLink::Standard(StandardLink::Probit),
        z_column: "z".to_string(),
        latent_z_normalization: SavedLatentZNormalization { mean: 0.0, sd: 1.0 },
        latent_measure: LatentMeasureKind::StandardNormal,
        baseline_marginal: 0.0,
        baseline_slope: 0.0,
        score_warp_runtime: None,
        link_deviation_runtime: None,
        gaussian_frailty_sd: None,
        latent_z_conditional_calibration: None,
        latent_conditioning_span: LatentConditioningSpan::PrimaryDesign,
        prepared_law: Default::default(),
        residual_repair: None,
        beta_residual: None,
    };
    let z = 1.1;
    let q = 0.8;
    let b = 0.65;
    let q_t = 0.31;
    let b_t = 0.22;
    let input = PredictInput {
        design: DesignMatrix::from(ndarray::array![[q]]),
        offset: ndarray::array![0.0],
        design_noise: Some(DesignMatrix::from(ndarray::array![[b]])),
        offset_noise: Some(ndarray::array![0.0]),
        auxiliary_scalar: Some(ndarray::array![z]),
        auxiliary_matrix: None,
    };
    let kernel = predictor.anchored_row_kernels(&input).expect("row kernel").remove(0);
    let (eta, by_q, by_b) = kernel.eta_and_partials(q, b).expect("index and partials");
    let eta_t = by_q * q_t + by_b * b_t;
    let step = 1e-6;
    let at = |s: f64| kernel.eta(q + s * q_t, b + s * b_t).expect("index along follow-up");
    let eta_t_fd = (at(step) - at(-step)) / (2.0 * step);
    assert!(
        (eta_t - eta_t_fd).abs() <= 2e-9 * (1.0 + eta_t_fd.abs()),
        "complete saved eta tangent {eta_t} != centered FD {eta_t_fd}"
    );

    let eta_q = (1.0_f64 + b * b).sqrt();
    let omitted_slope_chain = eta_q * q_t;
    assert!(
        (eta_t - omitted_slope_chain).abs() > 0.1,
        "fixture must detect omission of eta_b*b_t"
    );
    let (_, analytic_hazard) = probit_survival_hazard_components(eta, eta_t)
        .expect("positive analytic hazard");
    let (_, fd_hazard) = probit_survival_hazard_components(eta, eta_t_fd)
        .expect("positive finite-difference hazard");
    assert!(
        (analytic_hazard - fd_hazard).abs() <= 2e-9 * (1.0 + fd_hazard.abs()),
        "analytic saved hazard {analytic_hazard} != FD hazard {fd_hazard}"
    );
}

/// gam#3026: the hazard is the derivative of the cumulative hazard reported
/// beside it, on both tails and through the bulk. `η(t) = a + c·log t` with
/// `c > 0`, `H(t) = −log Φ(−η(t))`, and `dH/dt` by a Richardson-extrapolated
/// central difference in `log t`, whose truncation error is `O(δ⁴)`.
#[test]
fn probit_survival_hazard_is_the_derivative_of_its_cumulative_hazard_3026() {
    let (a, c) = (-1.15, 0.95);
    let cumulative = |t: f64| {
        probit_survival_hazard_components(a + c * t.ln(), c / t)
            .expect("increasing index")
            .0
    };
    let delta = 1e-3;
    for t in [1e-4_f64, 1e-2, 0.3, 1.0, 5.0, 40.0, 1e3] {
        let (_, hazard) =
            probit_survival_hazard_components(a + c * t.ln(), c / t).expect("increasing index");
        let at = |m: f64| cumulative(t * (m * delta).exp());
        let d1 = (at(1.0) - at(-1.0)) / (2.0 * delta);
        let d2 = (at(2.0) - at(-2.0)) / (4.0 * delta);
        let derivative = (4.0 * d1 - d2) / 3.0 / t;
        assert!(
            (hazard - derivative).abs() <= 1e-8 * derivative.abs(),
            "at t={t}: hazard {hazard} is not dH/dt {derivative}"
        );
    }
}

/// gam#3026: where the index decreases the kernel returns the negative
/// hazard it is, still `dH/dt`, instead of a flat hazard:
/// `η(t) = a − c·log t` with `c > 0`, `dH/dt` by the same Richardson
/// difference in `log t`. The rate `−1.35e-3` is the one the deleted
/// clamp's test recorded (#1040), where the clamp reported `h = 0` beside
/// an `H` whose derivative is negative.
#[test]
fn probit_survival_hazard_is_signed_where_the_index_decreases_3026() {
    let (a, c) = (0.4, 0.3);
    let cumulative = |t: f64| {
        probit_survival_hazard_components(a - c * t.ln(), -c / t)
            .expect("finite index")
            .0
    };
    let delta = 1e-3;
    for t in [1e-2_f64, 0.3, 1.0, 5.0, 40.0] {
        let (_, hazard) =
            probit_survival_hazard_components(a - c * t.ln(), -c / t).expect("finite index");
        let at = |m: f64| cumulative(t * (m * delta).exp());
        let d1 = (at(1.0) - at(-1.0)) / (2.0 * delta);
        let d2 = (at(2.0) - at(-2.0)) / (4.0 * delta);
        let derivative = (4.0 * d1 - d2) / 3.0 / t;
        assert!(
            hazard < 0.0 && (hazard - derivative).abs() <= 1e-8 * derivative.abs(),
            "at t={t}: hazard {hazard} is not dH/dt {derivative}"
        );
    }
    let (cumulative, hazard) =
        probit_survival_hazard_components(-0.563, -1.35e-3).expect("finite index");
    let (log_survival, mills_ratio) = signed_probit_logcdf_and_mills_ratio(0.563);
    assert_eq!((cumulative, hazard), (-log_survival, mills_ratio * -1.35e-3));
}

/// gam#3026: a plug-in surface that reports a negative hazard at any cell
/// is refused by name, naming the cell, and one whose hazards are all
/// non-negative (a flat stretch's `0` included) publishes.
#[test]
fn a_surface_whose_survival_increases_is_refused_by_name_3026() {
    let surface = |hazard: Array2<f64>| SurvivalPredictResult {
        times: vec![1.0, 2.0],
        survival: Array2::from_elem((2, 2), 0.5),
        cumulative_hazard: Array2::from_elem((2, 2), 2.0_f64.ln()),
        hazard,
        linear_predictor: Array1::zeros(2),
        likelihood_mode: SurvivalLikelihoodMode::MarginalSlope,
        survival_se: None,
        eta_se: None,
        covariance_source: None,
        survival_plugin: None,
        survival_lower: None,
        survival_upper: None,
    };
    refuse_decreasing_survival(&surface(ndarray::array![[0.3, 0.0], [0.1, 0.2]]))
        .expect("non-negative hazards publish");
    match refuse_decreasing_survival(&surface(ndarray::array![[0.3, 0.2], [0.1, -4.0e-3]])) {
        Err(SurvivalPredictError::DecreasingSurvival { reason }) => assert!(
            reason.contains("row 1, time column 1"),
            "the refusal must name the cell: {reason}"
        ),
        other => panic!("a negative hazard must be refused by name, got {other:?}"),
    }
}

/// gam#3026: the exact anchored posterior's density is `−d/dt E[S]`, so the
/// published hazard `E f / E S` is `dH̄/dt`. The law makes the rate negative
/// with visible probability: `q(t) = u + v·log t` with `(u, v)` bivariate
/// normal and `P(v < 0) = Φ(−0.5/0.6) ≈ 0.20`. On the rigid frame with
/// `b = 0`, `η = q`, `η_q = 1` and `η_b = 0`. Given `q(t)`, `v` has mean
/// `m_v + β(q − m_q)`, and `E[S]` and `E[f]` are integrated by the same
/// trapezoid over `q`, which is spectrally accurate for a Gaussian weight.
/// The positive-part rule the node replaced is measured too, so the fixture
/// can tell the two apart.
#[test]
fn exact_anchor_node_density_is_the_derivative_of_the_posterior_survival_3026() {
    let (m_u, m_v) = (-0.4, 0.5);
    let (s_u, s_v, rho) = (0.7_f64, 0.6_f64, -0.3_f64);
    // Moments of (q(t), v) at log t = x.
    let law = |x: f64| {
        let mean_q = m_u + m_v * x;
        let var_q = s_u * s_u + 2.0 * rho * s_u * s_v * x + s_v * s_v * x * x;
        let cov_vq = rho * s_u * s_v + s_v * s_v * x;
        let var_v_given_q = s_v * s_v - cov_vq * cov_vq / var_q;
        (mean_q, var_q, cov_vq / var_q, var_v_given_q)
    };
    let nodes = 4001;
    let integrate = |t: f64, signed: bool| -> (f64, f64) {
        let x = t.ln();
        let (mean_q, var_q, beta, var_v_given_q) = law(x);
        let sd_q = var_q.sqrt();
        let (mut survival, mut density) = (0.0, 0.0);
        for k in 0..nodes {
            let w = -12.0 + 24.0 * k as f64 / (nodes - 1) as f64;
            let q = mean_q + sd_q * w;
            let weight = normal_pdf(w) * 24.0 / (nodes - 1) as f64;
            // d q / d t = v / t, so the tangent's conditional mean is E[v | q] / t.
            let v_mean = m_v + beta * (q - mean_q);
            let rate = if signed {
                v_mean / t
            } else {
                let sd = var_v_given_q.max(0.0).sqrt();
                (v_mean * normal_cdf(v_mean / sd) + sd * normal_pdf(v_mean / sd)) / t
            };
            let moments = cell_node_moments(q, [1.0, 0.0], [rate, 0.0]);
            survival += weight * moments.survival.mean();
            density += weight * moments.density;
        }
        (survival, density)
    };
    let delta = 1e-3;
    let mut positive_part_gap = 0.0_f64;
    for t in [0.2_f64, 1.0, 3.0, 12.0] {
        let (survival, density) = integrate(t, true);
        let at = |m: f64| -(integrate(t * (m * delta).exp(), true).0).ln();
        let d1 = (at(1.0) - at(-1.0)) / (2.0 * delta);
        let d2 = (at(2.0) - at(-2.0)) / (4.0 * delta);
        let derivative = (4.0 * d1 - d2) / 3.0 / t;
        let hazard = density / survival;
        assert!(
            (hazard - derivative).abs() <= 1e-7 * derivative.abs(),
            "at t={t}: posterior hazard E f / E S = {hazard} is not dH̄/dt = {derivative}"
        );
        let (_, positive_density) = integrate(t, false);
        positive_part_gap =
            positive_part_gap.max((positive_density / survival - derivative).abs() / derivative);
    }
    assert!(
        positive_part_gap > 1e-3,
        "the fixture must separate the signed density from the positive-part rule; the gap \
         was {positive_part_gap:.3e}"
    );
}

#[test]
fn probit_survival_hazard_rejects_infinite_time_derivative() {
    let err = probit_survival_hazard_components(1.0, f64::INFINITY)
        .expect_err("infinite derivative should be invalid");
    assert!(
        err.to_string()
            .contains("invalid survival index derivative")
    );
}

#[test]
fn probit_survival_hazard_rejects_nan_inputs() {
    // The upstream input gate is the only line that rejects NaN — the
    // output gate (`>= 0.0`) is dead-code for finite input because
    // `signed_probit_logcdf_and_mills_ratio` is provably NaN-free on the
    // finite domain (every internal branch clamps `erfcx`/`cdf` away from
    // zero). Pin both NaN slots so the input gate cannot regress.
    let err_eta =
        probit_survival_hazard_components(f64::NAN, 0.5).expect_err("NaN eta must be rejected");
    assert!(
        err_eta
            .to_string()
            .contains("invalid survival index derivative")
    );
    let err_dt = probit_survival_hazard_components(1.0, f64::NAN)
        .expect_err("NaN eta_derivative must be rejected");
    assert!(
        err_dt
            .to_string()
            .contains("invalid survival index derivative")
    );
}

#[test]
fn royston_parmar_hazard_is_cumulative_hazard_derivative() {
    let eta = 2.0_f64.ln();
    let eta_t = 0.25;

    let (cum, hazard) =
        royston_parmar_survival_hazard_components(eta, eta_t).expect("valid components");

    assert!((cum - 2.0).abs() <= 1e-14);
    assert!((hazard - 0.5).abs() <= 1e-14);
    assert_ne!(hazard, cum);
}

#[test]
fn royston_parmar_hazard_keeps_the_sign_of_a_negative_log_hazard_derivative() {
    // A negative time-derivative of log Λ(t) is a falling cumulative hazard: the
    // component returns the negative `dΛ/dt` it is, so a posterior rule's
    // `Σ S·h` stays `−d/dt Σ S` (gam#3575). Publication refuses it
    // (`refuse_decreasing_survival`); the component does not.
    let (cum, hazard) = royston_parmar_survival_hazard_components(0.0, -0.5)
        .expect("a finite negative derivative is a signed hazard");
    assert_eq!(cum, 1.0);
    assert_eq!(hazard, -0.5);
    let err = royston_parmar_survival_hazard_components(0.0, f64::NAN)
        .expect_err("a NaN derivative is not a hazard");
    assert!(
        err.to_string()
            .contains("invalid log-cumulative-hazard derivative")
    );
}

#[test]
fn royston_parmar_hazard_accepts_zero_derivative_as_flat_boundary() {
    // #1564: a monotone I-spline cumulative hazard is flat beyond its last
    // interior knot, so `d(log Λ)/dt == 0` exactly on any grid node past the
    // training support. That is a *valid* prediction (zero instantaneous
    // hazard, locally constant survival), not a numerical failure. The old
    // strict `> 0.0` gate rejected it and crashed saved-model RP predict.
    let eta = 1.9909019457445971_f64; // the exact η from the #1564 report
    let (cum, hazard) = royston_parmar_survival_hazard_components(eta, 0.0)
        .expect("zero derivative is a valid flat boundary, not an error");
    assert!((cum - eta.exp()).abs() <= 1e-12, "cum = Λ(t) = exp(η)");
    assert_eq!(
        hazard, 0.0,
        "flat cumulative hazard ⇒ zero instantaneous hazard"
    );
    // Survival is finite and well-defined at the boundary.
    let survival = (-cum).exp().clamp(0.0, 1.0);
    assert!(survival.is_finite() && (0.0..=1.0).contains(&survival));
}

#[test]
fn royston_parmar_hazard_zero_derivative_in_saturated_tail_is_zero_not_nan() {
    // The dangerous corner: a saturated tail (η large ⇒ Λ = exp(η) = +∞) that
    // also lands past the I-spline support (derivative == 0). The naive
    // product `+∞ * 0.0` is `NaN`, which would (a) trip the components guard
    // and (b) serialize to JSON `null` and break the Python parse (#1564,
    // bug 1). The hazard must resolve to the mathematically correct `0`.
    let eta = 1000.0_f64;
    assert!(
        eta.exp().is_infinite(),
        "test premise: exp(1000) overflows to +∞"
    );
    assert!(
        (f64::INFINITY * 0.0).is_nan(),
        "test premise: the naive product is NaN"
    );
    let (cum, hazard) = royston_parmar_survival_hazard_components(eta, 0.0)
        .expect("saturated + flat boundary must be valid");
    assert!(cum.is_infinite() && cum > 0.0, "cum saturates to +∞");
    assert_eq!(hazard, 0.0, "hazard at a flat boundary is 0, never NaN");
}

#[test]
fn royston_parmar_hazard_propagates_saturation_as_infinity() {
    // η = log Λ(t); a saturated RP fit can drive η well past the
    // exp(709.78)≈f64::MAX boundary in the right tail. The math is
    // S(t)→0, h(t)→∞; the helper must not reject this regime, because the
    // inner solver has already accepted the underlying fit.
    let eta = 1000.0_f64;
    let eta_t = 0.5_f64;
    assert!(eta.exp().is_infinite(), "test premise: exp(1000) overflows");

    let (cum, hazard) = royston_parmar_survival_hazard_components(eta, eta_t)
        .expect("saturated RP fit must yield a result, not an error");
    assert!(cum.is_infinite() && cum > 0.0, "expected +∞ cum, got {cum}");
    assert!(
        hazard.is_infinite() && hazard > 0.0,
        "expected +∞ hazard, got {hazard}"
    );

    // Consumer materializes survival via exp(-cum).clamp(0,1).
    let survival = (-cum).exp().clamp(0.0, 1.0);
    assert_eq!(survival, 0.0, "saturated cum_hazard must give survival 0");
}

#[test]
fn royston_parmar_hazard_rejects_nan_eta() {
    let err = royston_parmar_survival_hazard_components(f64::NAN, 0.5)
        .expect_err("NaN eta should be invalid");
    assert!(
        err.to_string()
            .contains("invalid log-cumulative-hazard derivative")
    );
}

#[test]
fn royston_parmar_hazard_left_tail_collapses_to_zero() {
    // η = log Λ(t); η → -∞ means Λ(t) → 0, so cum_hazard underflows to 0
    // and hazard rate underflows to 0. Survival → 1. No error.
    let eta = -1000.0_f64;
    let eta_t = 2.0_f64;
    assert_eq!(eta.exp(), 0.0, "test premise: exp(-1000) underflows to 0");

    let (cum, hazard) = royston_parmar_survival_hazard_components(eta, eta_t)
        .expect("RP left tail must remain valid");
    assert_eq!(
        cum, 0.0,
        "left-tail cum_hazard should underflow to 0, got {cum}"
    );
    assert_eq!(
        hazard, 0.0,
        "left-tail hazard should underflow to 0, got {hazard}"
    );

    // Consumer: survival = exp(-0) = 1.
    let survival = (-cum).exp().clamp(0.0, 1.0);
    assert_eq!(survival, 1.0);
}

#[test]
fn probit_survival_hazard_left_tail_collapses_to_zero() {
    // η→-∞ mirror of the right-tail test: survival → 1, hazard → 0.
    // Asymptote: Mills(η) = φ(η)/Φ(-η) → 0 as η → -∞ (φ underflows,
    // Φ(-η) → 1).  No error, no NaN, no spurious negativity.
    let eta = -40.0_f64;
    let eta_t = 1.5_f64;

    let (cum, hazard) =
        probit_survival_hazard_components(eta, eta_t).expect("left tail must remain valid");
    assert!(
        (0.0..1e-300).contains(&cum),
        "left-tail cum should be ~0, got {cum}"
    );
    assert_eq!(
        hazard, 0.0,
        "left-tail hazard should underflow to 0, got {hazard}"
    );
}

#[test]
fn location_scale_logit_hazard_is_failure_slope_over_survival() {
    let eta = 0.7;
    let eta_t = 0.4;

    let hazard = location_scale_hazard_component(
        eta,
        eta_t,
        &InverseLink::Standard(StandardLink::Logit),
    )
    .expect("valid logit hazard");

    let failure = 1.0 / (1.0 + (-eta).exp());
    assert!((hazard - failure * eta_t).abs() <= 1e-14);
}

#[test]
fn location_scale_cloglog_hazard_matches_log_cumulative_hazard_derivative() {
    let eta = 1.5;
    let eta_t = 0.2;

    let hazard = location_scale_hazard_component(
        eta,
        eta_t,
        &InverseLink::Standard(StandardLink::CLogLog),
    )
    .expect("valid cloglog hazard");

    assert!((hazard - eta.exp() * eta_t).abs() <= 1e-14);
}

// ---- Held-out survival scoring, one owner for every front door (#2899) --

#[test]
fn survival_score_grid_spans_zero_to_the_largest_time_strictly_increasing() {
    let times = [0.3, 0.1, 0.1, 0.1, 0.45, f64::NAN, -2.0, 0.0, 0.2];
    let grid = survival_score_grid(&times);
    assert_eq!(grid[0], 0.0);
    assert_eq!(grid[grid.len() - 1], 0.45);
    assert!(grid.windows(2).all(|pair| pair[1] > pair[0]), "grid={grid:?}");
    // Half the finite positive times tie at 0.1, so the low quantiles land
    // there exactly and collapse onto one knot.
    assert_eq!(grid.iter().filter(|knot| **knot == 0.1).count(), 1);
    assert_eq!(survival_score_grid(&[f64::NAN, -1.0]), vec![0.0, 1.0]);
}

#[test]
fn survival_prediction_scores_integrate_the_ipcw_brier_and_lift_it_over_the_null() {
    let time = [2.0, 8.0, 10.0, 3.0, 6.0, 1.5];
    let event = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let grid = [0.0, 1.0, 2.0, 3.0, 5.0, 7.0];
    // Rows that are already survival paths, so the repair leaves them as they are.
    let model = Array2::from_shape_fn((6, 6), |(row, col)| {
        1.0 - col as f64 * (0.05 + 0.02 * row as f64)
    });
    let null = Array2::from_shape_fn((6, 6), |(_, col)| 1.0 - 0.1 * col as f64);
    let scores =
        survival_prediction_scores(&time, &event, &grid, model.view(), Some(null.view()));
    let censoring = KaplanMeier::fit_censoring(&time, &event);
    let model_ibs =
        integrated_ipcw_brier_score(model.view(), &time, &event, &grid, 10.0, &censoring)
            .expect("model integrated Brier");
    let null_ibs =
        integrated_ipcw_brier_score(null.view(), &time, &event, &grid, 10.0, &censoring)
            .expect("null integrated Brier");
    assert_eq!(scores.brier, Some(model_ibs));
    let lifted = scores.lifted_brier.expect("lifted Brier");
    assert!((lifted - (null_ibs - model_ibs) / null_ibs.abs()).abs() <= 1e-15);
    assert!(scores.hazard_quadratic_score.is_some() && scores.logloss.is_some());
    assert!(scores.lifted_hazard_quadratic_score.is_some());
    assert!(scores.lifted_logloss.is_some());
    let alone = survival_prediction_scores(&time, &event, &grid, model.view(), None);
    assert_eq!(alone.brier, scores.brier);
    assert_eq!(alone.logloss, scores.logloss);
    assert_eq!(alone.lifted_brier, None);
    assert_eq!(alone.nagelkerke_r2, None);
    let repeated_knot = [0.0, 1.0, 1.0, 3.0, 5.0, 7.0];
    assert_eq!(
        survival_prediction_scores(&time, &event, &repeated_knot, model.view(), None),
        SurvivalPredictionScores::default()
    );
}

#[test]
fn a_scoring_grid_that_does_not_start_at_the_origin_is_refused_3609() {
    // S = 1 holds only at t = 0. On a grid starting at 1.0 the repair would
    // pin the model's S(1.0) < 1 to 1, dropping −ln S(1.0) from every H(T_i),
    // and the event at T = 0.5 would sit before the first interval and read a
    // negative cumulative hazard.
    let time = [0.5, 2.0, 8.0, 3.0];
    let event = [1.0, 1.0, 0.0, 1.0];
    let origin = [0.0, 1.0, 2.0, 3.0, 5.0];
    let model = Array2::from_shape_fn((4, 5), |(row, col)| {
        1.0 - col as f64 * (0.05 + 0.02 * row as f64)
    });
    let scored = survival_prediction_scores(&time, &event, &origin, model.view(), None);
    assert!(scored.brier.is_some() && scored.logloss.is_some());
    for late in [[1.0, 2.0, 3.0, 5.0, 7.0], [-1.0, 1.0, 2.0, 3.0, 5.0]] {
        assert_eq!(
            survival_prediction_scores(&time, &event, &late, model.view(), None),
            SurvivalPredictionScores::default(),
            "grid {late:?}"
        );
    }
}

// ---- IPCW Brier score (Graf et al. 1999) -------------------------------

#[test]
fn kaplan_meier_censoring_is_right_continuous_step() {
    // Two censorings (events flipped) at t=4 and t=8; deaths at t=2,6.
    let time = [2.0, 4.0, 6.0, 8.0];
    let event = [1.0, 0.0, 1.0, 0.0];
    let g = KaplanMeier::fit_censoring(&time, &event);
    // Before the first censoring the censoring-survival is 1.
    assert!((g.at(0.0) - 1.0).abs() <= 1e-15);
    assert!((g.at(2.0) - 1.0).abs() <= 1e-15);
    assert!((g.at(3.999) - 1.0).abs() <= 1e-15);
    // At t=4 the at-risk set {4,6,8} loses one to censoring: G = 2/3.
    assert!((g.at(4.0) - 2.0 / 3.0).abs() <= 1e-12);
    assert!((g.at(5.0) - 2.0 / 3.0).abs() <= 1e-12);
    // A death at t=6 does not move the censoring KM.
    assert!((g.at(6.0) - 2.0 / 3.0).abs() <= 1e-12);
    // At t=8 the last (sole) at-risk subject is censored: G collapses to 0.
    assert!(g.at(8.0).abs() <= 1e-15);
    // `on_grid` is `at` mapped over the grid, NaN included (it precedes no step).
    let probe = [f64::NAN, -1.0, 0.0, 3.999, 4.0, 7.5, 8.0, 9.0, f64::INFINITY];
    let mapped: Vec<f64> = probe.iter().map(|&t| g.at(t)).collect();
    assert_eq!(g.on_grid(&probe), mapped);
    assert_eq!(g.at(f64::NAN), 1.0);
    assert_eq!(g.at(f64::INFINITY), 0.0);
}

/// The pair-loop definition of Harrell's C, written independently of the
/// Fenwick sweep: a pair is comparable when one subject had an event and the
/// other was observed strictly later, or at the same time but censored.
fn harrell_concordance_by_pairs(time: &[f64], event: &[f64], risk: &[f64]) -> Option<f64> {
    let mut comparable = 0.0_f64;
    let mut concordant = 0.0_f64;
    for i in 0..time.len() {
        for j in 0..time.len() {
            let i_fails_first = event[i] > 0.5
                && (time[j] > time[i] || (time[j] == time[i] && event[j] <= 0.5));
            if !i_fails_first {
                continue;
            }
            comparable += 1.0;
            if risk[i] > risk[j] {
                concordant += 1.0;
            } else if risk[i] == risk[j] {
                concordant += 0.5;
            }
        }
    }
    if comparable > 0.0 {
        Some(concordant / comparable)
    } else {
        None
    }
}

#[test]
fn harrell_concordance_tie_rules_match_hand_count() {
    // Tied block at t=2: two events (rows 1, 2) and one censoring (row 3).
    // Comparable pairs (early, late): row 0 with all four later rows
    // (risk 5 beats 4, 1, 3, 2: 4 concordant); rows 1 and 2 with the tied
    // censoring row 3 (4>3 concordant, 1<3 discordant) and with row 4
    // (4>2 concordant, 1<2 discordant). The tied event pair (1, 2) is not
    // comparable, and row 3 (censored) orders nothing after it.
    // C = (4 + 1 + 1) / (4 + 2 + 2) = 0.75.
    let time = [1.0, 2.0, 2.0, 2.0, 3.0];
    let event = [1.0, 1.0, 1.0, 0.0, 0.0];
    let risk = [5.0, 4.0, 1.0, 3.0, 2.0];
    assert_eq!(harrell_concordance(&time, &event, &risk), Some(0.75));

    // Two events at the same time are not comparable: nothing is orderable.
    assert_eq!(harrell_concordance(&[2.0, 2.0], &[1.0, 1.0], &[1.0, 0.0]), None);
    // An event tied with a censoring is comparable; the censored subject
    // outlived the death, so the larger risk on the event is concordant.
    assert_eq!(harrell_concordance(&[2.0, 2.0], &[0.0, 1.0], &[1.0, 3.0]), Some(1.0));
    // Equal risks score half credit.
    assert_eq!(harrell_concordance(&[1.0, 2.0], &[1.0, 1.0], &[7.0, 7.0]), Some(0.5));
    // All censored: no comparable pair.
    assert_eq!(harrell_concordance(&[1.0, 2.0], &[0.0, 0.0], &[1.0, 2.0]), None);
    // Non-finite inputs have no defined ordering.
    assert_eq!(harrell_concordance(&[1.0, f64::NAN], &[1.0, 1.0], &[1.0, 2.0]), None);
    assert_eq!(harrell_concordance(&[1.0, 2.0], &[1.0, 1.0], &[f64::NAN, 2.0]), None);
    // Length mismatch.
    assert_eq!(harrell_concordance(&[1.0, 2.0], &[1.0], &[1.0, 2.0]), None);
}

#[test]
fn harrell_concordance_sweep_equals_pair_definition_under_heavy_ties() {
    // Coarse integer times and risks force many tied time blocks and tied
    // risks; the O(n log n) sweep must reproduce the pair loop exactly.
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = |modulus: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % modulus
    };
    for trial in 0..200 {
        let n = (next(40) + 1) as usize;
        let time: Vec<f64> = (0..n).map(|_| (next(6) + 1) as f64).collect();
        let event: Vec<f64> = (0..n)
            .map(|_| if next(5) < 3 { 1.0 } else { 0.0 })
            .collect();
        let risk: Vec<f64> = (0..n).map(|_| next(5) as f64 - 2.0).collect();
        let sweep = harrell_concordance(&time, &event, &risk);
        let pairs = harrell_concordance_by_pairs(&time, &event, &risk);
        // Both are one correctly rounded division of the same exact rational
        // (the numerators are integer and half-integer counts), so they are
        // bitwise equal, not merely close.
        assert_eq!(sweep, pairs, "trial {trial}");
    }
}

#[test]
fn ipcw_brier_no_censoring_reduces_to_plain_brier() {
    // With no censoring G(t) ≡ 1, so the IPCW Brier is the ordinary Brier of
    // the predicted survival against the alive-indicator I(T_i > tau).
    let s_pred = [0.3, 0.7, 0.6, 0.2];
    let time = [2.0, 8.0, 10.0, 3.0];
    let event = [1.0, 1.0, 0.0, 1.0];
    let tau = 5.0;
    let g = KaplanMeier::fit_censoring(&time, &event);
    let bs = ipcw_brier_score(&s_pred, &time, &event, tau, &g).unwrap();
    // targets: dead→0 (subj1,4), alive→1 (subj2,3).
    let expected =
        (0.3f64.powi(2) + (1.0 - 0.7f64).powi(2) + (1.0 - 0.6f64).powi(2) + 0.2f64.powi(2))
            / 4.0;
    assert!(
        (bs - expected).abs() <= 1e-12,
        "bs={bs} expected={expected}"
    );
}

#[test]
fn ipcw_brier_reweights_by_inverse_censoring_probability() {
    // Hand-computed Graf estimator with real censoring weights.
    // times/events: death@2, cens@4, death@6, cens@8; tau=5.
    // Censoring KM: G(5)=2/3 (one censoring at t=4 among {4,6,8}); G(2)=1.
    let s_pred = [0.4, 0.5, 0.7, 0.8];
    let time = [2.0, 4.0, 6.0, 8.0];
    let event = [1.0, 0.0, 1.0, 0.0];
    let tau = 5.0;
    let g = KaplanMeier::fit_censoring(&time, &event);
    let bs = ipcw_brier_score(&s_pred, &time, &event, tau, &g).unwrap();
    // subj1 dead by 5: weight 1/G(2)=1, contrib 0.4²=0.16.
    // subj2 censored before 5: contributes 0.
    // subj3 alive: weight 1/G(5)=1.5, contrib 1.5·0.3²=0.135.
    // subj4 alive: weight 1/G(5)=1.5, contrib 1.5·0.2²=0.06.
    let expected = (0.16 + 0.0 + 0.135 + 0.06) / 4.0;
    assert!(
        (bs - expected).abs() <= 1e-12,
        "bs={bs} expected={expected}"
    );
}

#[test]
fn ipcw_brier_weights_an_event_tied_with_a_censoring_by_the_left_limit() {
    // Discretised follow-up: a death and a censoring tie at t = 2, and again
    // at t = 5. The tied death leaves the censoring risk set first, so the
    // censoring KM steps by 1/4 at 2 and by 1/2 at 5 (G(2) = 3/4, G(5) = 3/8).
    // A death at T was observed because C ≥ T, whose probability is the left
    // limit G(T−) (G(2−) = 1, G(5−) = 3/4).
    let s_pred = [0.4, 0.6, 0.7, 0.8, 0.9];
    let time = [2.0, 2.0, 5.0, 5.0, 7.0];
    let event = [1.0, 0.0, 1.0, 0.0, 1.0];
    let g = KaplanMeier::fit_censoring(&time, &event);
    assert_eq!(g.before(2.0), 1.0);
    assert!((g.at(2.0) - 0.75).abs() <= 1e-15);
    assert!((g.before(5.0) - 0.75).abs() <= 1e-15);
    assert!((g.at(5.0) - 0.375).abs() <= 1e-15);
    // tau = 3: subj1 dead, weight 1/G(2−) = 1, contrib 0.4²; subj2 censored
    // at 2 contributes 0; subj3..5 alive, weight 1/G(3) = 4/3.
    let bs = ipcw_brier_score(&s_pred, &time, &event, 3.0, &g).unwrap();
    let expected = (0.16 + (0.09 + 0.04 + 0.01) / 0.75) / 5.0;
    assert!((bs - expected).abs() <= 1e-12, "bs={bs} expected={expected}");
    // tau = 5: subj3 dead at the tie, weight 1/G(5−) = 4/3; subj5 alive,
    // weight 1/G(5) = 8/3; the two censored subjects contribute 0.
    let bs = ipcw_brier_score(&s_pred, &time, &event, 5.0, &g).unwrap();
    let expected = (0.16 + 0.49 / 0.75 + 0.01 / 0.375) / 5.0;
    assert!((bs - expected).abs() <= 1e-12, "bs={bs} expected={expected}");
    // Every residual is one when the prediction is wrong with certainty, so the
    // score is the mean weight: one, at every horizon with a subject left. The
    // two product-limit estimates multiply to the fraction still followed.
    let deaths = KaplanMeier::fit(&time, &event);
    for (tau, followed) in [(1.0, 1.0), (3.0, 0.6), (5.0, 0.2)] {
        let wrong = time.map(|t| if t > tau { 0.0 } else { 1.0 });
        let bs = ipcw_brier_score(&wrong, &time, &event, tau, &g).unwrap();
        assert!((bs - 1.0).abs() <= 1e-12, "mean weight {bs} at tau = {tau}");
        assert!((deaths.at(tau) * g.at(tau) - followed).abs() <= 1e-12, "tau = {tau}");
    }
}

#[test]
fn ipcw_brier_drops_invalid_rows_from_both_numerator_and_denominator() {
    // A NaN-time row and a non-positive-time row must not be counted at all.
    let s_pred = [0.3, 0.7, 0.5, 0.5];
    let time = [2.0, 8.0, f64::NAN, -1.0];
    let event = [1.0, 1.0, 1.0, 0.0];
    let g = KaplanMeier::fit_censoring(&time, &event);
    let bs = ipcw_brier_score(&s_pred, &time, &event, 5.0, &g).unwrap();
    // Only subj1 (dead, contrib 0.3²) and subj2 (alive, contrib 0.3²) count;
    // censoring KM has no censorings so G≡1.
    let expected = (0.3f64.powi(2) + (1.0 - 0.7f64).powi(2)) / 2.0;
    assert!(
        (bs - expected).abs() <= 1e-12,
        "bs={bs} expected={expected}"
    );
}

#[test]
fn integrated_ipcw_brier_of_constant_brier_is_that_constant() {
    // A survival matrix whose every column equals a perfect classifier yields
    // BS(t)=0 at every grid point, so the integral is 0.
    let time = [2.0, 8.0, 10.0, 3.0];
    let event = [1.0, 1.0, 0.0, 1.0];
    let grid = [0.0, 1.0, 2.5, 4.0, 6.0];
    // Perfect prediction at every grid time given the (no-censoring) data is
    // not generally achievable, so instead test the integral of a literally
    // constant-in-time Brier: replicate one column across the grid.
    let col = [0.3, 0.7, 0.6, 0.2];
    let mut surv = Array2::<f64>::zeros((4, grid.len()));
    for k in 0..grid.len() {
        for i in 0..4 {
            surv[[i, k]] = col[i];
        }
    }
    let g = KaplanMeier::fit_censoring(&time, &event);
    let per_time = ipcw_brier_score(&col, &time, &event, grid[2], &g).unwrap();
    // Because the predicted survival is identical at every grid time, BS(t)
    // is *not* constant (tau changes which subjects are "alive"), so use a
    // direct trapezoid as the oracle.
    let mut oracle_pts = Vec::new();
    for k in 0..grid.len() {
        oracle_pts.push((
            grid[k],
            ipcw_brier_score(&col, &time, &event, grid[k], &g).unwrap(),
        ));
    }
    let mut integral = 0.0;
    for w in oracle_pts.windows(2) {
        integral += 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0);
    }
    let oracle = integral / (grid[grid.len() - 1] - grid[0]);
    let ibs =
        integrated_ipcw_brier_score(surv.view(), &time, &event, &grid, f64::INFINITY, &g)
            .unwrap();
    assert!((ibs - oracle).abs() <= 1e-12, "ibs={ibs} oracle={oracle}");
    // Sanity: per-time value is in a sensible [0,1]-ish range.
    assert!(per_time >= 0.0);
}

#[test]
fn integrated_ipcw_brier_respects_the_horizon_cutoff() {
    let time = [2.0, 8.0, 10.0, 3.0];
    let event = [1.0, 1.0, 0.0, 1.0];
    let grid = [0.0, 2.0, 4.0, 100.0];
    let col = [0.3, 0.7, 0.6, 0.2];
    let mut surv = Array2::<f64>::zeros((4, grid.len()));
    for k in 0..grid.len() {
        for i in 0..4 {
            surv[[i, k]] = col[i];
        }
    }
    let g = KaplanMeier::fit_censoring(&time, &event);
    // Horizon 5 drops the extrapolation point at t=100: integral runs [0,4].
    let restricted =
        integrated_ipcw_brier_score(surv.view(), &time, &event, &grid, 5.0, &g).unwrap();
    let full =
        integrated_ipcw_brier_score(surv.view(), &time, &event, &grid, f64::INFINITY, &g)
            .unwrap();
    // The huge [4,100] tail interval dominates the full integral, so the two
    // must differ substantially — the horizon guard is doing real work.
    assert!(
        (restricted - full).abs() > 1e-3,
        "horizon cutoff had no effect: restricted={restricted} full={full}"
    );
}

#[test]
fn integrated_ipcw_brier_rejects_malformed_grids() {
    let time = [2.0, 8.0];
    let event = [1.0, 0.0];
    let surv = Array2::<f64>::from_elem((2, 3), 0.5);
    let g = KaplanMeier::fit_censoring(&time, &event);
    // Non-increasing grid.
    let bad = [0.0, 2.0, 1.0];
    assert!(
        integrated_ipcw_brier_score(surv.view(), &time, &event, &bad, f64::INFINITY, &g)
            .is_none()
    );
    // Grid width mismatched to the survival matrix.
    let short = [0.0, 1.0];
    assert!(
        integrated_ipcw_brier_score(surv.view(), &time, &event, &short, f64::INFINITY, &g)
            .is_none()
    );
}

/// `S(t) = exp(-rate*t)` sampled on `times`, one identical row per subject.
fn exponential_survival_result(times: Vec<f64>, rate: f64, rows: usize) -> SurvivalPredictResult {
    let t = times.len();
    let mut survival = Array2::<f64>::zeros((rows, t));
    let mut hazard = Array2::<f64>::zeros((rows, t));
    let mut cumulative_hazard = Array2::<f64>::zeros((rows, t));
    for i in 0..rows {
        for (j, &time) in times.iter().enumerate() {
            survival[[i, j]] = (-rate * time).exp();
            hazard[[i, j]] = rate;
            cumulative_hazard[[i, j]] = rate * time;
        }
    }
    SurvivalPredictResult {
        times,
        hazard,
        survival,
        cumulative_hazard,
        linear_predictor: Array1::zeros(rows),
        likelihood_mode: SurvivalLikelihoodMode::MarginalSlope,
        survival_se: None,
        eta_se: None,
        covariance_source: None,
        survival_plugin: None,
        survival_lower: None,
        survival_upper: None,
    }
}

#[test]
fn rmst_over_prediction_horizon_matches_the_exponential_closed_form() {
    // For S(t) = exp(-rate*t) the restricted mean has a closed form,
    // RMST(tau) = (1 - exp(-rate*tau)) / rate, so the trapezoid sum is
    // checked against an exact value rather than against itself.
    let rate = 0.35_f64;
    let tau = 4.0_f64;
    let steps = 4000_usize;
    let times: Vec<f64> = (1..=steps)
        .map(|k| tau * (k as f64) / (steps as f64))
        .collect();
    let result = exponential_survival_result(times, rate, 3);

    let rmst = result
        .rmst_over_prediction_horizon()
        .expect("a positive finite grid yields an RMST column");
    let expected = (1.0 - (-rate * tau).exp()) / rate;

    assert!((rmst.tau - tau).abs() < 1e-12, "tau = {}", rmst.tau);
    assert_eq!(rmst.values.len(), 3);
    for value in rmst.values.iter() {
        // Trapezoid error on a convex curve is O(h^2); h = tau/steps here,
        // so 1e-6 is several orders above the discretization floor and
        // still far below any difference that would matter clinically.
        assert!(
            (value - expected).abs() < 1e-6,
            "rmst {value} vs closed form {expected}"
        );
    }
}

#[test]
fn rmst_over_prediction_horizon_integrates_to_the_last_grid_time() {
    let times = vec![0.5, 1.0, 2.5, 6.0];
    let result = exponential_survival_result(times.clone(), 0.2, 2);

    let horizon = result
        .rmst_over_prediction_horizon()
        .expect("non-empty grid");
    let explicit = result
        .restricted_mean_survival_time(6.0)
        .expect("explicit tau at the same horizon");

    assert_eq!(horizon.tau, 6.0, "tau is the last grid point");
    assert_eq!(horizon.values, explicit, "no second integration policy");
}

#[test]
fn rmst_over_prediction_horizon_declines_an_empty_or_degenerate_grid() {
    let empty = exponential_survival_result(Vec::new(), 0.2, 2);
    assert!(empty.rmst_over_prediction_horizon().is_none(), "empty grid");

    // A grid whose only point is the time origin encloses no area.
    let origin_only = exponential_survival_result(vec![0.0], 0.2, 2);
    assert!(
        origin_only.rmst_over_prediction_horizon().is_none(),
        "tau = 0 encloses no area"
    );
}

#[test]
fn rmst_over_prediction_horizon_declines_a_non_finite_curve() {
    let mut result = exponential_survival_result(vec![1.0, 2.0], 0.2, 2);
    result.survival[[1, 0]] = f64::NAN;
    assert!(
        result.rmst_over_prediction_horizon().is_none(),
        "a NaN anywhere on the integrated span refuses the whole column"
    );
}

#[test]
fn overall_rmst_over_prediction_horizon_reads_the_all_cause_surface() {
    // Two endpoints, each with constant hazard `rate`, so the all-cause
    // survival is exp(-2*rate*t) and the closed form applies to it.
    let rate = 0.25_f64;
    let tau = 3.0_f64;
    let steps = 3000_usize;
    let times: Vec<f64> = (1..=steps)
        .map(|k| tau * (k as f64) / (steps as f64))
        .collect();
    let rows = 2_usize;
    let t = times.len();
    let mut overall_survival = Array2::<f64>::zeros((rows, t));
    for i in 0..rows {
        for (j, &time) in times.iter().enumerate() {
            overall_survival[[i, j]] = (-2.0 * rate * time).exp();
        }
    }
    let per_cause = Array2::<f64>::zeros((rows, t));
    let result = CompetingRisksPredictResult {
        times,
        endpoint_names: vec!["a".to_string(), "b".to_string()],
        hazard: vec![per_cause.clone(), per_cause.clone()],
        survival: vec![per_cause.clone(), per_cause.clone()],
        cumulative_hazard: vec![per_cause.clone(), per_cause.clone()],
        cif: vec![per_cause.clone(), per_cause],
        overall_survival,
        linear_predictor: vec![Array1::zeros(rows), Array1::zeros(rows)],
        likelihood_mode: SurvivalLikelihoodMode::MarginalSlope,
        covariance_source: None,
        hazard_se: None,
        survival_se: None,
        cumulative_hazard_se: None,
        cif_se: None,
        overall_survival_se: None,
        eta_se: None,
        bands: None,
    };

    let rmst = result
        .overall_rmst_over_prediction_horizon()
        .expect("all-cause RMST over a positive grid");
    let expected = (1.0 - (-2.0 * rate * tau).exp()) / (2.0 * rate);

    assert!((rmst.tau - tau).abs() < 1e-12);
    for value in rmst.values.iter() {
        assert!(
            (value - expected).abs() < 1e-6,
            "all-cause rmst {value} vs closed form {expected}"
        );
    }
}

/// Deterministic uniforms and normals for the gam#3038 fixture.
struct Lcg3038(u64);

impl Lcg3038 {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * self.unit().ln()).sqrt();
        radius * (2.0 * std::f64::consts::PI * self.unit()).cos()
    }
}

/// A marginal-slope fit that declines its covariance, because its score's first
/// stage was estimated and cannot be corrected for, still predicts: the point is
/// the mean given that first stage. A band is refused with the fit's reason,
/// which the fit's own notes already gave.
#[test]
fn a_declined_covariance_keeps_the_point_and_refuses_the_band() {
    use crate::fit_orchestration::{FitConfig, FitNotes};
    use crate::inference::model::FittedModel;
    use crate::inference::model_payload_builders::{apply_request_metadata, fit_formula_to_payload};
    use gam_solve::model_types::CovarianceDeclined;

    let mut rng = Lcg3038(0x2768);
    let records = (0..240)
        .map(|_| {
            let (x, z) = (rng.normal(), rng.normal());
            let event_time = ((rng.normal() + 1.1 - 0.4 * x - 0.8 * z) / 0.95).exp();
            let censor = 0.35 + 5.0 * rng.unit();
            csv::StringRecord::from(vec![
                format!("{:.17e}", event_time.min(censor).max(1e-3)),
                u8::from(event_time <= censor).to_string(),
                format!("{z:.17e}"),
                format!("{x:.17e}"),
            ])
        })
        .collect();
    let headers = ["time", "event", "z", "x"].map(str::to_string).to_vec();
    let data = gam_data::encode_recordswith_inferred_schema(headers, records)
        .expect("encode the fixture");
    let config = FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        slope_formula: Some("1".to_string()),
        z_column: Some("z".to_string()),
        frozen_score: true,
        ..FitConfig::default()
    };
    let mut payload = fit_formula_to_payload("Surv(time, event) ~ x".to_string(), &data, &config)
        .expect("survival marginal-slope fit");
    let published = FittedModel::from_payload(payload.clone());
    let fit = payload.fit_result.as_mut().expect("a fitted state");
    let declined = CovarianceDeclined::SurvivalMarginalSlopeGeneratedRegressorSensitivityUnavailable {
        unavailable_channel: "the test took it away".to_string(),
        given_first_stage: fit.covariance_conditional.take().expect("a fitted covariance"),
    };
    fit.covariance_corrected = None;
    fit.artifacts.covariance_declined = Some(declined);
    apply_request_metadata(&mut payload, &config, FitNotes::default());
    let notes = &payload.inference_notes;
    assert!(notes.iter().any(|note| note.contains("the test took it away")), "{notes:?}");
    let withheld = FittedModel::from_payload(payload);

    let col_map = data.column_map();
    let zeros = Array1::<f64>::zeros(data.values.nrows());
    let predict = |model: &FittedModel, with_uncertainty| {
        predict_survival(
            SurvivalPredictRequest {
                model,
                data: data.values.view(),
                col_map: &col_map,
                training_headers: Some(&data.headers),
                primary_offset: &zeros,
                noise_offset: &zeros,
                time_grid: None,
                with_uncertainty,
                estimand: SurvivalPredictEstimand::PosteriorMean,
            },
            InferenceCovarianceMode::Conditional,
        )
    };
    let expected = predict(&published, false).expect("the published fit predicts");
    let point = predict(&withheld, false).expect("a declined covariance does not take the point");
    assert_eq!(point.survival, expected.survival);
    let refusal = match predict(&withheld, true) {
        Ok(_) => panic!("a declined covariance published an uncertainty"),
        Err(error) => error.to_string(),
    };
    assert!(refusal.contains("the test took it away"), "{refusal}");
}

/// A model fitted to records of `time, event, x`, with the entry time before them when it is there.
fn fitted_model(
    records: Vec<csv::StringRecord>,
    formula: &str,
    config: &crate::fit_orchestration::FitConfig,
) -> (SavedModel, HashMap<String, usize>, Vec<String>) {
    let columns = ["entry", "time", "event", "x"];
    fitted_table(&columns[columns.len() - records[0].len()..], records, formula, config)
}

/// A model fitted to `records` of `columns`.
fn fitted_table(
    columns: &[&str],
    records: Vec<csv::StringRecord>,
    formula: &str,
    config: &crate::fit_orchestration::FitConfig,
) -> (SavedModel, HashMap<String, usize>, Vec<String>) {
    let headers = columns.iter().map(|name| name.to_string()).collect();
    let data = gam_data::encode_recordswith_inferred_schema(headers, records)
        .expect("encode the survival fixture");
    let payload = crate::inference::model_payload_builders::fit_formula_to_payload(
        formula.to_string(),
        &data,
        config,
    )
    .expect("survival fit");
    (SavedModel::from_payload(payload), data.column_map(), data.headers.clone())
}

fn record(time: f64, event: u8, x: f64) -> csv::StringRecord {
    csv::StringRecord::from(vec![
        format!("{time:.17e}"),
        event.to_string(),
        format!("{x:.17e}"),
    ])
}

/// `model` with the joint coefficient vector `coefficients`.
fn with_coefficients(model: &SavedModel, coefficients: &Array1<f64>) -> SavedModel {
    let mut model = model.clone();
    let payload = &mut *model;
    let fit = payload.fit_result.as_mut().expect("saved fit");
    fit.beta.assign(coefficients);
    let mut start = 0;
    for block in &mut fit.blocks {
        let end = start + block.beta.len();
        block.beta.assign(&coefficients.slice(s![start..end]));
        start = end;
    }
    assert_eq!(start, coefficients.len());
    if let (Some(wiggle), Some(time)) =
        (&mut payload.beta_baseline_timewiggle, fit.block_by_role(BlockRole::Time))
    {
        *wiggle = time.beta.slice(s![time.beta.len() - wiggle.len()..]).to_vec();
    }
    model
}

/// 4000 draws of a saved fit's cone-truncated coefficient posterior by exact Hamiltonian dynamics
/// (Pakman and Paninski, 2014): in the coordinates `z` where the ambient `N(β_unc, Σ)` is standard
/// normal, a particle moves as `z cos t + v sin t` and is reflected by each wall of the cone.
/// `surfaces` is evaluated at each, so the reference shares nothing with the rule that publishes
/// the posterior mean.
fn cone_draws(
    model: &SavedModel,
    seed: u64,
    surfaces: impl Fn(&SavedModel) -> Vec<f64> + Sync,
) -> Vec<Vec<f64>> {
    use rayon::iter::{IntoParallelIterator, ParallelIterator};
    let factorize = |matrix: &Array2<f64>| {
        crate::survival::location_scale::factorize_psd_covariance(matrix, "reference covariance")
            .expect("a positive semidefinite reference matrix")
    };
    let fit = fit_result_from_saved_model_for_prediction(model).expect("saved fit");
    let geometry = fit.geometry.as_ref().expect("fit geometry");
    let constrained = geometry
        .constrained_posterior
        .as_ref()
        .expect("the fit publishes its constrained posterior");
    let correction = constrained
        .correction()
        .expect("available moments")
        .expect("the fixture's posterior must carry an active cone");
    let gauge = &geometry.coefficient_gauge;
    let unconstrained = constrained.unconstrained_center().expect("ambient centre");
    let center = gauge.t_full.dot(unconstrained) + &gauge.affine_shift;
    let lift = gauge.t_full.dot(&correction.lift);
    let factor = factorize(
        &(fit.beta_covariance().expect("conditional covariance")
            + &lift.dot(&correction.removed_normal_variance).dot(&lift.t())),
    );
    // Every raw displacement lies in the range of the full-column-rank gauge `T`, so its active
    // coordinates are `(TᵀT)⁻¹Tᵀd`.
    let mut inverse_root = factorize(&gauge.t_full.t().dot(&gauge.t_full));
    for mut column in inverse_root.columns_mut() {
        let eigenvalue = column.dot(&column);
        column /= eigenvalue;
    }
    let active = inverse_root.dot(&inverse_root.t()).dot(&gauge.t_full.t()).dot(&factor);
    let cone = constrained.constraints.a.dot(&active);
    let slack = constrained.constraints.a.dot(unconstrained) - &constrained.constraints.b;
    // The columns of `factor` are orthogonal, and the posterior mean is inside the cone.
    let displacement = &fit.beta - &center;
    let start = Array1::from_shape_fn(factor.ncols(), |j| {
        factor.column(j).dot(&displacement) / factor.column(j).dot(&factor.column(j))
    });
    const LEGS_PER_DRAW: usize = 8;
    (0..16_u64)
        .into_par_iter()
        .flat_map_iter(|chain| {
            let mut rng = Lcg3038(seed ^ ((chain + 1) << 32));
            let mut z = start.clone();
            let mut kept = Vec::new();
            for leg in 1..=255 * LEGS_PER_DRAW {
                let mut velocity = Array1::from_shape_fn(z.len(), |_| rng.normal());
                let mut left = std::f64::consts::FRAC_PI_2;
                while left > 0.0 {
                    let (position, speed) = (cone.dot(&z), cone.dot(&velocity));
                    // `s + r cos(t − φ)` first falls to zero at `φ + arccos(−s/r)`.
                    let reached = |wall: usize| {
                        let radius = position[wall].hypot(speed[wall]);
                        if slack[wall] + position[wall] <= 0.0 && speed[wall] < 0.0 {
                            0.0
                        } else if radius <= slack[wall] {
                            f64::INFINITY
                        } else {
                            let turn = (-slack[wall] / radius).min(1.0).acos();
                            (speed[wall].atan2(position[wall]) + turn)
                                .rem_euclid(2.0 * std::f64::consts::PI)
                        }
                    };
                    let (time, wall) = (0..cone.nrows())
                        .map(|wall| (reached(wall), wall))
                        .min_by(|a, b| a.0.total_cmp(&b.0))
                        .expect("a cone has walls");
                    let (sin, cos) = time.min(left).sin_cos();
                    let moved = &z * cos + &velocity * sin;
                    velocity = &velocity * cos - &z * sin;
                    z = moved;
                    if time < left {
                        let row = cone.row(wall);
                        let reflection = -2.0 * row.dot(&velocity) / row.dot(&row);
                        velocity.scaled_add(reflection, &row);
                    }
                    left -= time;
                }
                if leg > 5 * LEGS_PER_DRAW && leg % LEGS_PER_DRAW == 0 {
                    let draw = with_coefficients(model, &(&center + &factor.dot(&z)));
                    kept.push(surfaces(&draw));
                }
            }
            kept
        })
        .collect()
}

/// Each published mean and standard deviation is the draws' within four Monte Carlo standard errors
/// plus four of the replicate standard errors the rule certifies it to, a hundredth of the posterior
/// standard deviation each. A functional without spread is reproduced exactly.
fn moments_match_draws(draws: &[Vec<f64>], mean: &[f64], spread: &[f64]) -> Result<(), String> {
    let count = draws.len() as f64;
    let mut unresolved = 0;
    for cell in 0..mean.len() {
        let mc_mean = draws.iter().map(|draw| draw[cell]).sum::<f64>() / count;
        let central = |power: i32| {
            draws.iter().map(|draw| (draw[cell] - mc_mean).powi(power)).sum::<f64>() / count
        };
        let mc_variance = central(2);
        let mc_sd = mc_variance.sqrt();
        if draws.iter().all(|draw| draw[cell] == draws[0][cell]) {
            if (mean[cell], spread[cell]) != (draws[0][cell], 0.0) {
                return Err(format!("cell {cell} is {} in every draw, not {}", draws[0][cell], mean[cell]));
            }
            continue;
        }
        // Each bound is asked to hold, so that a NaN is refused.
        let mean_holds = (mean[cell] - mc_mean).abs() <= (4.0 / count.sqrt() + 4.0e-2) * mc_sd;
        if !mean_holds {
            return Err(format!(
                "cell {cell}: mean {} against Monte Carlo {mc_mean} (sd {mc_sd})",
                mean[cell]
            ));
        }
        // A probability deep in its tail owes its spread to a few draws: with the index six
        // deviations out, 4000 draws refuse the exact value in half of the runs. They are no
        // reference for a cell in which one of them carries a tenth of the variance.
        let largest =
            draws.iter().map(|draw| (draw[cell] - mc_mean).powi(2)).fold(0.0_f64, f64::max);
        if largest > 0.1 * count * mc_variance {
            unresolved += 1;
            continue;
        }
        let variance_error = 4.0 * ((central(4) - mc_variance.powi(2)).max(0.0) / count).sqrt();
        let spread_holds =
            (spread[cell].powi(2) - mc_variance).abs() <= variance_error + 8.0e-2 * mc_variance;
        if !spread_holds {
            return Err(format!(
                "cell {cell}: standard deviation {} against Monte Carlo {mc_sd}",
                spread[cell]
            ));
        }
    }
    if 2 * unresolved > mean.len() {
        return Err(format!("the draws resolve no spread in {unresolved} of {} cells", mean.len()));
    }
    Ok(())
}

/// gam#3038: a location-scale survival fit whose time channel sits against its cone publishes the
/// posterior mean and spread of the cone-truncated posterior it reports, not of the moment-matched
/// normal `N(E_π[β], Σ_π)`, whose nodes leave the cone where the model has no hazard.
#[test]
fn location_scale_posterior_mean_integrates_the_cone_truncated_law_3038() {
    // `h(T) = 0.4x + e^{−0.3 + 0.4x}·ε`, a linear log-scale as in the report. The warp `h` is a
    // logarithm of slope one on either side of the times between 0.2 and 4.5 and constant between
    // them. No event falls there, and the coefficients of the fitted warp lie on their bound.
    let mut rng = Lcg3038(0x3038);
    let records = (0..400)
        .map(|_| {
            let x = rng.normal();
            let index: f64 = 0.4 * x + (-0.3 + 0.4 * x).exp() * rng.normal();
            let event_time = (index + 1.5_f64.copysign(index)).exp();
            let censor = (-1.5 + 6.0 * rng.unit()).exp();
            record(event_time.min(censor), u8::from(event_time <= censor), x)
        })
        .collect();
    let (model, col_map, headers) = fitted_model(
        records,
        "Surv(time, event) ~ x",
        &crate::fit_orchestration::FitConfig {
            survival_likelihood: Some("location-scale".to_string()),
            survival_distribution: "gaussian".to_string(),
            noise_formula: Some("x".to_string()),
            ..Default::default()
        },
    );
    let frame = ndarray::array![[1.0, 0.0, -1.5], [1.0, 0.0, 0.0], [1.0, 0.0, 1.5]];
    let zeros = Array1::<f64>::zeros(frame.nrows());
    let times = [0.1, 0.25, 1.0, 4.0, 10.0];
    let request = SurvivalPredictRequest {
        model: &model,
        data: frame.view(),
        col_map: &col_map,
        training_headers: Some(&headers),
        primary_offset: &zeros,
        noise_offset: &zeros,
        time_grid: Some(&times),
        with_uncertainty: true,
        estimand: SurvivalPredictEstimand::PosteriorMean,
    };
    let published = predict_survival(request, InferenceCovarianceMode::Conditional)
        .expect("the posterior-mean surfaces integrate the truncated law");
    let draws = cone_draws(&model, 0x5eed_3038, |draw| {
        let law = predict_survival_coefficient_law(SurvivalPredictRequest {
            model: draw,
            with_uncertainty: false,
            estimand: SurvivalPredictEstimand::Plugin,
            ..request
        })
        .expect("the survival law at a feasible coefficient vector");
        let density = &law.survival * &law.hazard;
        law.survival.iter().chain(&density).copied().collect()
    });
    let survival_draws: Vec<Vec<f64>> =
        draws.iter().map(|draw| draw[..published.survival.len()].to_vec()).collect();
    let spread = published.survival_se.as_ref().expect("survival SE");
    moments_match_draws(
        &survival_draws,
        &published.survival.iter().copied().collect::<Vec<_>>(),
        &spread.iter().copied().collect::<Vec<_>>(),
    )
    .expect("the published moments are those of the truncated law");
    // The published hazard is `E[f]/E[S]`, the hazard of the published survival.
    let count = draws.len() as f64;
    for (cell, density) in (&published.survival * &published.hazard).iter().enumerate() {
        let values = || draws.iter().map(|draw| draw[published.survival.len() + cell]);
        let mean = values().sum::<f64>() / count;
        let sd = (values().map(|f| (f - mean).powi(2)).sum::<f64>() / count).sqrt();
        assert!(
            (density - mean).abs() <= (4.0 / count.sqrt() + 4.0e-2) * sd,
            "cell {cell}: density {density} against Monte Carlo {mean} (sd {sd})"
        );
    }
}

/// A location-scale survival far in its tail is the average over the coefficients' whole law. At an
/// index of eight most of it comes from coefficients many deviations from the estimate, which a
/// sample of nodes never holds.
#[test]
fn location_scale_survival_far_in_its_tail_is_the_posterior_mean_3560() {
    // `log T = 0.4x + 0.5·ε`: a constant scale has no time warp, so the posterior has no cone.
    let mut rng = Lcg3038(0x3560);
    let records = (0..80)
        .map(|_| {
            let x = rng.normal();
            let event_time = (0.4 * x + 0.5 * rng.normal()).exp();
            let censor = (3.0 * rng.unit()).exp();
            record(event_time.min(censor), u8::from(event_time <= censor), x)
        })
        .collect();
    let (model, col_map, headers) = fitted_model(
        records,
        "Surv(time, event) ~ x",
        &crate::fit_orchestration::FitConfig {
            survival_likelihood: Some("location-scale".to_string()),
            survival_distribution: "gaussian".to_string(),
            ..Default::default()
        },
    );
    let frame = ndarray::array![[1.0, 0.0, -2.0], [1.0, 0.0, 0.5]];
    let zeros = Array1::<f64>::zeros(frame.nrows());
    let times = [1.0, 6.0, 30.0, 100.0];
    let published = predict_survival(
        SurvivalPredictRequest {
            model: &model,
            data: frame.view(),
            col_map: &col_map,
            training_headers: Some(&headers),
            primary_offset: &zeros,
            noise_offset: &zeros,
            time_grid: Some(&times),
            with_uncertainty: true,
            estimand: SurvivalPredictEstimand::PosteriorMean,
        },
        InferenceCovarianceMode::Conditional,
    )
    .expect("the posterior-mean surfaces of a normal law");
    let plugin = published.survival_plugin.as_ref().expect("plug-in survival");
    let spread = published.survival_se.as_ref().expect("survival SE");

    let fit = fit_result_from_saved_model_for_prediction(&model).expect("saved fit");
    let covariance = fit.beta_covariance().expect("conditional covariance");
    let first = |role: BlockRole| {
        let before = fit.blocks.iter().take_while(|block| block.role != role);
        before.map(|block| block.beta.len()).sum::<usize>()
    };
    let (location, scale) = (first(BlockRole::Threshold), first(BlockRole::Scale));
    let close = |found: f64, expected: f64, what: String| {
        assert!((found - expected).abs() <= 1e-6 * expected, "{what}: {found:e}, not {expected:e}");
    };
    let mut furthest = 0.0_f64;
    for (row, x) in [-2.0, 0.5].into_iter().enumerate() {
        // `u = log t − m(x)` and the log scale `s`, with `S = Φ(−e^{−s}u)` and `f = φ(e^{−s}u)e^{−s}/t`.
        let mut gradients = Array2::<f64>::zeros((2, fit.beta.len()));
        gradients[[0, location]] = -1.0;
        gradients[[0, location + 1]] = -x;
        gradients[[1, scale]] = 1.0;
        let mean = gradients.dot(&fit.beta);
        let joint = gradients.dot(covariance).dot(&gradients.t());
        let along = joint[[0, 1]] / joint[[1, 1]].sqrt();
        let across = (joint[[0, 0]] - along * along).sqrt();
        for (column, time) in times.into_iter().enumerate() {
            let index = |d: f64, z: f64| {
                let inverse_scale = (-mean[1] - joint[[1, 1]].sqrt() * d).exp();
                (inverse_scale * (mean[0] + f64::ln(time) + along * d + across * z), inverse_scale)
            };
            furthest = furthest.max(index(0.0, 0.0).0);
            let step = 0.125;
            let average = |of: &dyn Fn(f64, f64) -> f64| -> f64 {
                let axis = || (-96..=96).map(|node| step * f64::from(node));
                axis()
                    .flat_map(|d| axis().map(move |z| (d, z)))
                    .map(|(d, z)| {
                        let (index, inverse_scale) = index(d, z);
                        step * step * normal_pdf(d) * normal_pdf(z) * of(index, inverse_scale)
                    })
                    .sum()
            };
            let at = |what: &str| format!("{what} at x = {x}, t = {time}");
            let survival = average(&|index, _| probit_survival(index));
            let density = average(&|index, inverse_scale| normal_pdf(index) * inverse_scale / time);
            let variance = average(&|index, _| (probit_survival(index) - survival).powi(2));
            close(plugin[[row, column]], probit_survival(index(0.0, 0.0).0), at("the plug-in"));
            close(published.survival[[row, column]], survival, at("the survival"));
            close(published.hazard[[row, column]], density / survival, at("the hazard"));
            close(spread[[row, column]].powi(2), variance, at("the variance"));
        }
    }
    assert!(furthest > 7.0, "the fixture must reach a deep tail, not only an index of {furthest}");
}

/// gam#3575: a Royston-Parmar fit whose monotone baseline has a flat segment pins coefficients on
/// their bound. Its posterior-mean surfaces integrate the truncated law: a strictly positive survival
/// SE, and moments matching draws of the same law by an unrelated sampler. The rule this replaced
/// collapsed every node onto the mode and published the plug-in with a standard error near zero.
#[test]
fn royston_parmar_posterior_mean_integrates_the_cone_truncated_law_3575() {
    // Events early, `t ∈ (0.1, 0.3)`, and late, `t ∈ (8, 12)`, with subjects censored across the gap
    // between them: exposure without events, where the maximum-likelihood hazard is zero.
    let mut rng = Lcg3038(0x3575);
    let records = (0..300)
        .map(|_| {
            let x = rng.normal();
            let event_time = if rng.unit() < 0.5 {
                0.1 + 0.2 * rng.unit()
            } else {
                8.0 + 4.0 * rng.unit()
            };
            let censor = if rng.unit() < 0.3 {
                0.3 + 7.7 * rng.unit()
            } else {
                15.0
            };
            record(event_time.min(censor), u8::from(event_time <= censor), x)
        })
        .collect();
    let (model, col_map, headers) = fitted_model(
        records,
        "Surv(time, event) ~ x",
        &crate::fit_orchestration::FitConfig {
            survival_likelihood: Some("transformation".to_string()),
            ..Default::default()
        },
    );
    let frame = ndarray::array![[1.0, 0.0, -1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]];
    let zeros = Array1::<f64>::zeros(frame.nrows());
    let times = [0.15, 0.25, 1.0, 4.0, 9.0, 11.0];
    let request = SurvivalPredictRequest {
        model: &model,
        data: frame.view(),
        col_map: &col_map,
        training_headers: Some(&headers),
        primary_offset: &zeros,
        noise_offset: &zeros,
        time_grid: Some(&times),
        with_uncertainty: true,
        estimand: SurvivalPredictEstimand::PosteriorMean,
    };
    let published = predict_survival(request, InferenceCovarianceMode::Conditional)
        .expect("the posterior-mean surfaces integrate the truncated law");
    let spread = published.survival_se.as_ref().expect("survival SE");
    assert!(
        spread.iter().all(|&se| se > 0.0),
        "the truncated posterior carries mass off the bound: {spread}"
    );
    assert_ne!(
        Some(&published.survival),
        published.survival_plugin.as_ref(),
        "the posterior mean must integrate the law, not re-publish the plug-in"
    );
    let draws = cone_draws(&model, 0x5eed_3575, |draw| {
        predict_survival_coefficient_law(SurvivalPredictRequest {
            model: draw,
            with_uncertainty: false,
            estimand: SurvivalPredictEstimand::Plugin,
            ..request
        })
        .expect("the survival law at a feasible coefficient vector")
        .survival
        .into_iter()
        .collect()
    });
    let flat = |surface: &Array2<f64>| surface.iter().copied().collect::<Vec<_>>();
    moments_match_draws(&draws, &flat(&published.survival), &flat(spread))
        .expect("the published moments are those of the truncated law");
    // What the replaced rule published is refused: the plug-in with a standard error near zero.
    // It is the standard error that gives it away, for the draws do not resolve how far the
    // plug-in of this fit is from the mean.
    let plugin = published.survival_plugin.as_ref().expect("plug-in survival");
    assert!(moments_match_draws(&draws, &flat(plugin), &flat(&(spread * 1e-3))).is_err());

    // The smoothing-corrected law is the mixture whose moments the fit publishes under that name.
    let fit = fit_result_from_saved_model_for_prediction(&model).expect("saved fit");
    let corrected = CoefficientLaw::of_fit(&fit, InferenceCovarianceMode::SmoothingCorrected)
        .expect("the smoothing-corrected law");
    let coefficients = corrected
        .integrate(
            1,
            &Functionals {
                scales: vec![FunctionalScale::Bounded; fit.beta.len()],
                banded: Vec::new(),
                level: 0.95,
                sums: Vec::new(),
            },
            &|nodes| Ok(nodes.to_owned()),
            &|nodes: &Array2<f64>, node, _, values| {
                for (value, coefficient) in values.iter_mut().zip(nodes.row(node)) {
                    *value = *coefficient;
                }
            },
        )
        .expect("certified coefficient moments")
        .remove(0);
    let covariance = fit.beta_covariance_corrected().expect("corrected covariance");
    assert_ne!(Some(covariance), fit.beta_covariance());
    for (j, moment) in coefficients.moments.iter().enumerate() {
        let sd = covariance[[j, j]].sqrt();
        assert!((moment.mean() - corrected.mean()[j]).abs() <= 4.0e-2 * sd, "mean {j}");
        assert!((moment.variance().sqrt() - sd).abs() <= 4.0e-2 * sd, "spread {j}");
    }
}

/// `count` scores `1 + 2g` whose standard scores `g` are the normal quantiles of a regular grid, in
/// an order unrelated to the rows.
fn regular_scores(count: usize) -> Vec<f64> {
    (0..count)
        .map(|row| {
            let rank = (row * 89) % count;
            let quantile = gam_math::probability::standard_normal_quantile(
                (rank as f64 + 0.5) / count as f64,
            );
            1.0 + 2.0 * quantile.expect("a normal quantile")
        })
        .collect()
}

fn text_record(values: &[f64]) -> csv::StringRecord {
    values.iter().map(|value| format!("{value:.17e}")).collect()
}

/// The slope offset and the score of a marginal-slope model are given on the axis of the score as
/// recorded, and the fit reads the score standardized. The likelihood rows and the prediction both
/// read `b = w·β + b₀ + sd·offset` and `η = a + b·(z − m)/sd`, where `a` makes the survival averaged
/// over the score's estimated law `Φ(−q)`. The rows took the offset without its factor, so
/// leave-one-out scored a different model from the fitted one.
#[test]
fn marginal_slope_rows_and_predictions_read_the_fitted_index() {
    let mut rng = Lcg3038(0x3477);
    let scores = regular_scores(300);
    let records = scores
        .iter()
        .map(|&z| {
            let (x, offset) = (rng.normal(), 0.2 * rng.normal());
            let (slope, score) = (0.4 + 2.0 * offset, (z - 1.0) / 2.0);
            // `Φ(−η(T))` is uniform at the event, with `q = log t − 0.3x`.
            let index = (rng.normal() - slope * score) / (1.0 + slope * slope).sqrt();
            let (event, censor) = ((index + 0.3 * x).exp(), (2.0 * rng.unit()).exp());
            text_record(&[event.min(censor), f64::from(event <= censor), x, z, offset])
        })
        .collect::<Vec<_>>();
    let (model, col_map, headers) = fitted_table(
        &["time", "event", "x", "z", "o"],
        records.clone(),
        "Surv(time, event) ~ x",
        &crate::fit_orchestration::FitConfig {
            survival_likelihood: Some("marginal-slope".to_string()),
            slope_formula: Some("1".to_string()),
            z_column: Some("z".to_string()),
            noise_offset_column: Some("o".to_string()),
            baseline_target: "weibull".to_string(),
            time_num_internal_knots: 3,
            ..Default::default()
        },
    );
    let Some(LatentMeasureKind::GlobalEmpirical { grid: law }) = &model.latent_measure else {
        panic!("the law of a score that is not standard is estimated: {:?}", model.latent_measure);
    };
    assert!(model.latent_z_conditional_calibration.is_none(), "the score is unrelated to x");
    let data = Array2::from_shape_fn((records.len(), 5), |(row, column)| {
        records[row][column].parse::<f64>().expect("a number")
    });
    let (offset, zeros) = (data.column(4).to_owned(), Array1::zeros(data.nrows()));
    let request = SurvivalPredictRequest {
        model: &model,
        data: data.view(),
        col_map: &col_map,
        training_headers: Some(&headers),
        primary_offset: &zeros,
        noise_offset: &offset,
        time_grid: None,
        with_uncertainty: false,
        estimand: SurvivalPredictEstimand::Plugin,
    };
    let FittedSurvivalBlocks::MarginalSlope(rows) =
        fitted_survival_rows(&request).expect("likelihood rows").blocks
    else {
        panic!("a marginal-slope model has marginal-slope rows");
    };
    let scale = model.latent_z_normalization.expect("score normalization");
    assert!((scale.sd - 2.0).abs() < 0.1 && (scale.mean - 1.0).abs() < 0.1, "{scale:?}");
    let baseline = model.baseline_slope.expect("slope baseline");
    let fit = saved_fit_result(&model).expect("saved fit");
    let predicted = predict_survival(request, InferenceCovarianceMode::Conditional)
        .expect("plug-in prediction")
        .linear_predictor;
    let level = &rows.time.at(fit.blocks[0].beta.view())[1]
        + &rows.marginal.dot(&fit.blocks[1].beta)
        + &rows.marginal_offset;
    let [(slope_design, slope_offset)] = rows.slopes.as_slice() else {
        panic!("one score has one slope");
    };
    let slope = slope_design.dot(&fit.blocks[2].beta) + slope_offset;
    for row in 0..data.nrows() {
        let want = scale.sd * offset[row] + baseline;
        assert!((slope_offset[row] - want).abs() <= 1e-12 * (1.0 + want.abs()), "row {row}");
        let (q, b) = (level[row], slope[row]);
        // Newton's method from the intercept under a normal law.
        let mut intercept = (1.0 + b * b).sqrt() * q;
        for _ in 0..20 {
            let (mut mass, mut density) = (0.0, 0.0);
            for (node, weight) in law.nodes.iter().zip(&law.weights) {
                mass += weight * normal_cdf(intercept + b * node);
                density += weight * normal_pdf(intercept + b * node);
            }
            intercept += (normal_cdf(q) - mass) / density;
        }
        let index = intercept + b * (data[[row, 3]] - scale.mean) / scale.sd;
        assert!(
            (predicted[row] - index).abs() <= 1e-8 * (1.0 + index.abs()),
            "row {row}: predicted index {} against {index}",
            predicted[row]
        );
    }
}

/// A marginal-slope fit whose monotone baseline has a flat segment pins time coefficients on their
/// bound. Its surfaces integrate the truncated law, as every other survival family's do, and not the
/// normal law of the same mean and covariance.
#[test]
fn marginal_slope_posterior_mean_integrates_the_cone_truncated_law() {
    // Events early and late, with subjects censored across the gap between them.
    let mut rng = Lcg3038(0x2765);
    let records = regular_scores(300)
        .into_iter()
        .map(|z| {
            let early = rng.normal() < -0.3 * (z - 1.0);
            let event = if early { 0.1 + 0.2 * rng.unit() } else { 8.0 + 4.0 * rng.unit() };
            let censor = if rng.unit() < 0.3 { 0.3 + 7.7 * rng.unit() } else { 15.0 };
            text_record(&[event.min(censor), f64::from(event <= censor), z])
        })
        .collect();
    let (model, col_map, headers) = fitted_table(
        &["time", "event", "z"],
        records,
        "Surv(time, event) ~ 1",
        &crate::fit_orchestration::FitConfig {
            survival_likelihood: Some("marginal-slope".to_string()),
            slope_formula: Some("1".to_string()),
            z_column: Some("z".to_string()),
            ..Default::default()
        },
    );
    let frame = ndarray::array![[1.0, 0.0, -2.0], [1.0, 0.0, 1.0], [1.0, 0.0, 4.0]];
    let zeros = Array1::<f64>::zeros(frame.nrows());
    let times = [0.15, 0.25, 1.0, 4.0, 9.0, 11.0];
    let request = SurvivalPredictRequest {
        model: &model,
        data: frame.view(),
        col_map: &col_map,
        training_headers: Some(&headers),
        primary_offset: &zeros,
        noise_offset: &zeros,
        time_grid: Some(&times),
        with_uncertainty: true,
        estimand: SurvivalPredictEstimand::PosteriorMean,
    };
    let published = predict_survival(request, InferenceCovarianceMode::Conditional)
        .expect("the posterior-mean surfaces integrate the truncated law");
    let cells = published.survival.len();
    let draws = cone_draws(&model, 0x5eed_2765, |draw| {
        let law = predict_survival_coefficient_law(SurvivalPredictRequest {
            model: draw,
            with_uncertainty: false,
            estimand: SurvivalPredictEstimand::Plugin,
            ..request
        })
        .expect("the survival law at a feasible coefficient vector");
        let density = &law.survival * &law.hazard;
        law.survival.iter().chain(&density).copied().collect()
    });
    let flat = |surface: &Array2<f64>| surface.iter().copied().collect::<Vec<_>>();
    let survival: Vec<_> = draws.iter().map(|draw| draw[..cells].to_vec()).collect();
    let spread = published.survival_se.as_ref().expect("survival SE");
    moments_match_draws(&survival, &flat(&published.survival), &flat(spread))
        .expect("the published moments are those of the truncated law");
    let count = draws.len() as f64;
    for (cell, density) in (&published.survival * &published.hazard).iter().enumerate() {
        let values = || draws.iter().map(|draw| draw[cells + cell]);
        let mean = values().sum::<f64>() / count;
        let sd = (values().map(|f| (f - mean).powi(2)).sum::<f64>() / count).sqrt();
        assert!(
            (density - mean).abs() <= (4.0 / count.sqrt() + 4.0e-2) * sd,
            "cell {cell}: density {density} against Monte Carlo {mean} (sd {sd})"
        );
    }
}

/// One of the patients held out of this fit has an ejection fraction of 80, 3.7 deviations from the mean
/// of the others. Their survival is close to one, and its spread is that of slopes so rare that no
/// number of nodes finds enough of them. The table is predicted all the same.
#[test]
fn a_marginal_slope_survival_is_predicted_at_a_score_far_from_the_fit() {
    const HELD_OUT: [usize; 60] = [
        0, 6, 12, 13, 19, 23, 24, 28, 29, 33, 36, 38, 47, 48, 51, 64, 67, 76, 82, 93, 94, 101, 105, 114,
        125, 128, 130, 133, 135, 136, 140, 142, 144, 151, 157, 158, 160, 168, 172, 173, 174, 177, 186,
        187, 197, 199, 209, 213, 215, 217, 227, 229, 239, 242, 272, 274, 275, 278, 286, 298,
    ];
    let columns = ["age", "sex", "ejection_fraction", "time", "DEATH_EVENT"];
    let mut table = csv::Reader::from_path(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../bench/datasets/heart_failure_clinical_records_dataset.csv"
    ))
    .expect("the heart failure table");
    let header = table.headers().expect("a header").clone();
    let places = columns
        .map(|name| header.iter().position(|field| field == name).expect("a column of the table"));
    let (held_out, fitted): (Vec<_>, Vec<_>) = table
        .records()
        .map(|record| {
            let record = record.expect("a patient");
            places.map(|place| record[place].parse::<f64>().expect("a number"))
        })
        .enumerate()
        .partition(|patient| HELD_OUT.contains(&patient.0));
    let (model, col_map, headers) = fitted_table(
        &columns,
        fitted.iter().map(|patient| text_record(&patient.1)).collect(),
        "Surv(time, DEATH_EVENT) ~ sex + age",
        &crate::fit_orchestration::FitConfig {
            survival_likelihood: Some("marginal-slope".to_string()),
            slope_formula: Some("s(age, k=4)".to_string()),
            z_column: Some("ejection_fraction".to_string()),
            baseline_target: "linear".to_string(),
            ..Default::default()
        },
    );
    let frame =
        Array2::from_shape_fn((held_out.len(), columns.len()), |(row, at)| held_out[row].1[at]);
    let zeros = Array1::<f64>::zeros(frame.nrows());
    let published = predict_survival(
        SurvivalPredictRequest {
            model: &model,
            data: frame.view(),
            col_map: &col_map,
            training_headers: Some(&headers),
            primary_offset: &zeros,
            noise_offset: &zeros,
            time_grid: Some(&[10.0, 60.0, 100.0, 150.0, 250.0]),
            with_uncertainty: true,
            estimand: SurvivalPredictEstimand::PosteriorMean,
        },
        InferenceCovarianceMode::Conditional,
    )
    .expect("a survival in its tail is integrated along its index");
    let spread = published.survival_se.as_ref().expect("survival SE");
    for (mean, spread) in published.survival.iter().zip(spread) {
        assert!((0.0..=1.0).contains(mean) && *spread > 0.0, "survival {mean} with spread {spread}");
    }
    let far = held_out.iter().position(|patient| patient.1[2] == 80.0).expect("the far score");
    for (mean, spread) in published.survival.row(far).iter().zip(spread.row(far)) {
        assert!(1.0 - mean < *spread, "survival {mean} with spread {spread} is not in its tail");
    }
}

/// gam#3575 and gam#3560 for competing risks: a cause with a gap in its event
/// times pins baseline coefficients on their bound, and every published
/// competing-risks surface describes the cone-truncated law of the joint
/// coefficient vector.
///
/// The reference is independent of the rule: draws of the truncated law by exact
/// Hamiltonian dynamics, each replayed through the plug-in competing-risks
/// prediction. The published means and standard deviations match
/// the draws' within four Monte Carlo standard errors plus the certified
/// accuracy, and each published 90% band, the cumulative incidence's included,
/// leaves 5% of the draws on either side of it to the same precision.
#[test]
fn competing_risks_surfaces_describe_the_cone_truncated_law_3575_3560() {
    // Cause 1 strikes in two clusters with an event-free gap between them;
    // cause 2 has a constant hazard over the whole follow-up.
    let mut rng = Lcg3038(0x3560_3575);
    let records = (0..400)
        .map(|_| {
            let x = rng.normal();
            let first = if rng.unit() < 0.5 {
                0.1 + 0.2 * rng.unit()
            } else {
                8.0 + 4.0 * rng.unit()
            };
            let second = -12.0 * (-0.3 * x).exp() * rng.unit().ln();
            let (time, event) = if first.min(second) > 14.0 {
                (14.0, 0)
            } else if first < second {
                (first, 1)
            } else {
                (second, 2)
            };
            record(time, event, x)
        })
        .collect();
    let (model, col_map, headers) = fitted_model(
        records,
        "Surv(time, event) ~ x",
        &crate::fit_orchestration::FitConfig {
            survival_likelihood: Some("transformation".to_string()),
            ..Default::default()
        },
    );
    let mode = InferenceCovarianceMode::Conditional;
    let frame = ndarray::array![[1.0, 1.0, -1.0], [1.0, 1.0, 1.0]];
    let zeros = Array1::<f64>::zeros(frame.nrows());
    let times = [0.0, 0.2, 4.0, 11.0];
    let level = 0.9;
    let request = |estimand, with_uncertainty| SurvivalPredictRequest {
        model: &model,
        data: frame.view(),
        col_map: &col_map,
        training_headers: Some(&headers),
        primary_offset: &zeros,
        noise_offset: &zeros,
        time_grid: Some(&times),
        with_uncertainty,
        estimand,
    };
    let published = predict_competing_risks_with_band(
        request(SurvivalPredictEstimand::PosteriorMean, true),
        mode,
        level,
    )
    .expect("competing-risks posterior surfaces and bands");
    let point =
        predict_competing_risks_survival(request(SurvivalPredictEstimand::PosteriorMean, false), mode)
            .expect("competing-risks posterior means");
    assert_eq!(point.cif, published.cif, "asking for a band must not move the point");
    assert_eq!(point.overall_survival, published.overall_survival);
    let total = published.cif.iter().fold(published.overall_survival.clone(), |sum, cif| sum + cif);
    assert!(
        total.iter().all(|total| (total - 1.0).abs() <= 1e-12),
        "a subject is event-free or has had one of the events: {total}"
    );

    // Overall survival, then each cause's incidence, hazard, survival and linear predictor.
    let flatten = |overall: &Array2<f64>,
                   by_cause: [&[Array2<f64>]; 3],
                   index: &[Array1<f64>]|
     -> Vec<f64> {
        overall
            .iter()
            .chain(by_cause.into_iter().flatten().flat_map(|surface| surface.iter()))
            .chain(index.iter().flatten())
            .copied()
            .collect()
    };
    let draws = cone_draws(&model, 0x5eed_3560, |draw_model| {
        let draw = predict_competing_risks_survival(
            SurvivalPredictRequest {
                model: draw_model,
                ..request(SurvivalPredictEstimand::Plugin, false)
            },
            mode,
        )
        .expect("the plug-in surfaces at a feasible coefficient vector");
        flatten(
            &draw.overall_survival,
            [&draw.cif, &draw.hazard, &draw.survival],
            &draw.linear_predictor,
        )
    });

    let mean = flatten(
        &published.overall_survival,
        [&published.cif, &published.hazard, &published.survival],
        &published.linear_predictor,
    );
    let spread = flatten(
        published.overall_survival_se.as_ref().expect("overall SE"),
        [
            published.cif_se.as_ref().expect("incidence SE"),
            published.hazard_se.as_ref().expect("hazard SE"),
            published.survival_se.as_ref().expect("survival SE"),
        ],
        published.eta_se.as_ref().expect("linear predictor SE"),
    );
    let bands = published.bands.as_ref().expect("bands");
    let lower = flatten(
        &bands.overall_survival_lower,
        [&bands.cif_lower, &bands.hazard_lower, &bands.survival_lower],
        &bands.eta_lower,
    );
    let upper = flatten(
        &bands.overall_survival_upper,
        [&bands.cif_upper, &bands.hazard_upper, &bands.survival_upper],
        &bands.eta_upper,
    );
    moments_match_draws(&draws, &mean, &spread)
        .expect("the published moments are those of the truncated law");
    let count = draws.len() as f64;
    let tail = 0.5 * (1.0 - level);
    let tail_error = 4.0 * (tail * (1.0 - tail) / count).sqrt() + 4.0e-2 * tail.sqrt();
    for cell in 0..mean.len() {
        // The time origin is the same state under every coefficient vector.
        if spread[cell] == 0.0 {
            assert_eq!((lower[cell], upper[cell]), (mean[cell], mean[cell]), "cell {cell}");
            continue;
        }
        let share = |outside: &dyn Fn(f64) -> bool| {
            draws.iter().filter(|draw| outside(draw[cell])).count() as f64 / count
        };
        for (side, share) in [
            ("below", share(&|value| value < lower[cell])),
            ("above", share(&|value| value > upper[cell])),
        ] {
            assert!(
                (share - tail).abs() <= tail_error,
                "cell {cell}: {share} of the draws lie {side} the band [{}, {}], wanted {tail}",
                lower[cell],
                upper[cell]
            );
        }
    }
}

/// 400 subjects with exponential event times from two causes, one rising and one falling in `x`,
/// delayed entry on request, and censoring at 6. `two_causes` codes the causes 1 and 2, otherwise
/// any event is 1.
fn two_cause_records(seed: u64, two_causes: bool, delayed_entry: bool) -> Vec<csv::StringRecord> {
    let mut rng = Lcg3038(seed);
    let mut records = Vec::new();
    while records.len() < 400 {
        let x = rng.normal();
        let first = -rng.unit().ln() / (0.2 * (0.6 * x).exp());
        let second = -rng.unit().ln() / (0.15 * (-0.4 * x).exp());
        let entry = if delayed_entry { 0.2 + 1.5 * rng.unit() } else { 0.0 };
        let time = first.min(second).min(6.0);
        if time <= entry {
            continue;
        }
        let event = if time == 6.0 {
            0
        } else if two_causes && second < first {
            2
        } else {
            1
        };
        let fields = [entry, time, f64::from(event), x].map(|value| value.to_string());
        records.push(csv::StringRecord::from(fields.to_vec()));
    }
    records
}

/// `(log H, H, h)` of one cell from its own one-row time basis, the terms summed one by one: the
/// reference the batched time rows are held to. The covariate design of `~ x` is `[1, x]`.
fn single_cell_reference(
    model: &SavedModel,
    beta: &Array1<f64>,
    time: f64,
    x: f64,
) -> (f64, f64, f64) {
    let one = Array1::from_elem(1, time);
    let config = load_survival_time_basis_config_from_model(model).expect("time basis");
    let basis = build_survival_time_basis(&one, &one, config, None).expect("one-row basis");
    let p_time = basis.x_exit_time.ncols();
    let anchor = if p_time == 0 {
        Array1::zeros(0)
    } else {
        let resolved = resolved_survival_time_basis_config_from_build(
            &basis.basisname,
            basis.degree,
            basis.knots.as_ref(),
            basis.keep_cols.as_ref(),
        )
        .expect("resolved basis");
        evaluate_survival_time_basis_row(model.survival_time_anchor.expect("anchor"), &resolved)
            .expect("anchor row")
    };
    let mode = require_saved_survival_likelihood_mode(model).expect("likelihood mode");
    let (mut eta, mut slope) = if mode == SurvivalLikelihoodMode::Weibull {
        (0.0, 0.0)
    } else {
        let baseline = saved_survival_runtime_baseline_config(model).expect("baseline");
        let (_, value, derivative) =
            build_survival_time_offsets_for_likelihood(&one, &one, &baseline, mode, None)
                .expect("one-row offsets");
        (value[0], derivative[0])
    };
    let (value_row, slope_row) = (basis.x_exit_time.to_dense(), basis.x_derivative_time.to_dense());
    for j in 0..p_time {
        eta += (value_row[[0, j]] - anchor[j]) * beta[j];
        slope += slope_row[[0, j]] * beta[j];
    }
    assert_eq!(beta.len(), p_time + 2, "the covariate block of `~ x` is an intercept and a slope");
    eta += beta[p_time] + beta[p_time + 1] * x;
    (eta, eta.exp(), eta.exp() * slope)
}

fn assert_close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-10 * want.abs().max(1.0),
        "{what}: {got:e} vs {want:e}"
    );
}

/// Every cell of a Royston-Parmar prediction is the one its own one-row time basis gives: on an
/// unordered grid with the time origin and a repeat in it, at the rows' own exit times, one of
/// which is the origin, under delayed entry, and with a parametric baseline offset.
#[test]
fn royston_parmar_cells_match_their_own_one_row_basis() {
    for (likelihood, baseline, delayed_entry) in [
        ("transformation", None, false),
        ("transformation", None, true),
        ("transformation", Some("gompertz"), false),
        ("weibull", None, true),
    ] {
        let mut config = crate::fit_orchestration::FitConfig {
            survival_likelihood: Some(likelihood.to_string()),
            ..Default::default()
        };
        if let Some(target) = baseline {
            config.baseline_target = target.to_string();
        }
        let records = two_cause_records(0x4613, false, delayed_entry);
        let (model, col_map, headers) =
            fitted_model(records, "Surv(entry, time, event) ~ x", &config);
        let beta = &saved_fit_result(&model).expect("saved fit").beta;
        let frame = ndarray::array![
            [0.3, 2.5, 1.0, -1.0],
            [0.3, 0.9, 0.0, 0.4],
            [0.3, 5.0, 1.0, 1.3],
            [0.0, 0.0, 0.0, 0.4]
        ];
        let zeros = Array1::<f64>::zeros(frame.nrows());
        let predict = |time_grid: Option<&[f64]>| {
            let request = SurvivalPredictRequest {
                model: &model,
                data: frame.view(),
                col_map: &col_map,
                training_headers: Some(&headers),
                primary_offset: &zeros,
                noise_offset: &zeros,
                time_grid,
                with_uncertainty: false,
                estimand: SurvivalPredictEstimand::Plugin,
            };
            predict_survival(request, InferenceCovarianceMode::Conditional).expect("a prediction")
        };
        let grid = [3.0, 0.0, 0.5, 1.7, 3.0];
        let (on_grid, at_exit) = (predict(Some(&grid)), predict(None));
        let origin = frame.nrows() - 1;
        let at_origin = [&at_exit.survival, &at_exit.cumulative_hazard, &at_exit.hazard];
        assert_eq!(at_origin.map(|surface| surface[[origin, 0]]), [1.0, 0.0, 0.0]);
        for row in 0..origin {
            let (exit, x) = (frame[[row, 1]], frame[[row, 3]]);
            let (eta, cumulative, hazard) = single_cell_reference(&model, beta, exit, x);
            let what = format!("{likelihood} {baseline:?} delayed={delayed_entry} row {row}");
            assert_close(on_grid.linear_predictor[row], eta, &format!("{what} grid predictor"));
            assert_close(at_exit.linear_predictor[row], eta, &format!("{what} exit predictor"));
            assert_close(at_exit.cumulative_hazard[[row, 0]], cumulative, &format!("{what} exit H"));
            assert_close(at_exit.hazard[[row, 0]], hazard, &format!("{what} exit h"));
            for (column, &time) in grid.iter().enumerate() {
                let (cumulative, hazard) = if time > 0.0 {
                    let (_, cumulative, hazard) = single_cell_reference(&model, beta, time, x);
                    (cumulative, hazard)
                } else {
                    (0.0, 0.0)
                };
                let what = format!("{what} at t = {time}");
                assert_close(on_grid.cumulative_hazard[[row, column]], cumulative, &format!("{what} H"));
                assert_close(on_grid.hazard[[row, column]], hazard, &format!("{what} h"));
                assert_close(on_grid.survival[[row, column]], (-cumulative).exp(), &format!("{what} S"));
            }
        }
    }
}

/// A joint cause-specific prediction: each cause's cell is the one its own one-row basis gives, the
/// incidences and the overall survival sum to one, and a time's incidence does not depend on the
/// grid it is asked for on.
#[test]
fn competing_risks_surfaces_match_one_row_bases() {
    let config = crate::fit_orchestration::FitConfig {
        survival_likelihood: Some("transformation".to_string()),
        ..Default::default()
    };
    let records = two_cause_records(0x1385, true, false);
    let (model, col_map, headers) =
        fitted_model(records, "Surv(entry, time, event) ~ x", &config);
    let fit = saved_fit_result(&model).expect("saved fit");
    assert_eq!(fit.blocks.len(), 2, "one coefficient block per cause");
    let rows = 70;
    let frame = Array2::from_shape_fn((rows, 4), |(row, column)| match column {
        1 => 0.5 + 0.07 * row as f64,
        3 => -1.5 + 3.0 * row as f64 / rows as f64,
        _ => 0.0,
    });
    let zeros = Array1::<f64>::zeros(rows);
    let predict = |time_grid: Option<&[f64]>| {
        let request = SurvivalPredictRequest {
            model: &model,
            data: frame.view(),
            col_map: &col_map,
            training_headers: Some(&headers),
            primary_offset: &zeros,
            noise_offset: &zeros,
            time_grid,
            with_uncertainty: false,
            estimand: SurvivalPredictEstimand::Plugin,
        };
        predict_competing_risks_survival(request, InferenceCovarianceMode::Conditional)
            .expect("a competing-risks prediction")
    };
    let grid = [2.0, 0.0, 0.5, 4.0];
    let (on_grid, at_exit) = (predict(Some(&grid)), predict(None));
    for row in 0..rows {
        let x = frame[[row, 3]];
        for (column, &time) in grid.iter().enumerate() {
            for cause in 0..2 {
                let (cumulative, hazard) = if time > 0.0 {
                    let beta = &fit.blocks[cause].beta;
                    let (_, cumulative, hazard) = single_cell_reference(&model, beta, time, x);
                    (cumulative, hazard)
                } else {
                    (0.0, 0.0)
                };
                let what = format!("cause {cause} row {row} at t = {time}");
                assert_close(on_grid.cumulative_hazard[cause][[row, column]], cumulative, &what);
                assert_close(on_grid.hazard[cause][[row, column]], hazard, &what);
            }
            let total = on_grid.cif[0][[row, column]]
                + on_grid.cif[1][[row, column]]
                + on_grid.overall_survival[[row, column]];
            assert_close(total, 1.0, &format!("total probability, row {row} at t = {time}"));
        }
        if row % 23 == 0 {
            let alone = predict(Some(&[frame[[row, 1]]]));
            for cause in 0..2 {
                let what = format!("cause {cause} at row {row}'s exit time");
                assert_close(at_exit.cif[cause][[row, 0]], alone.cif[cause][[row, 0]], &what);
                assert_close(
                    at_exit.linear_predictor[cause][row],
                    alone.linear_predictor[cause][row],
                    &what,
                );
            }
        }
    }
}
