use super::family::*;

use super::empirical_measure_sensitivity::build_empirical_z_grid_with_alpha;
use super::gradient_paths::*;

use super::install_flex::validate_spec;

use super::test_support::rigid_standard_normal_tower;

use super::*;

use crate::custom_family::CustomFamily;

use ndarray::array;

#[inline]
fn bernoulli_marginal_slope_probit_link() -> InverseLink {
    InverseLink::Standard(StandardLink::Probit)
}

fn dense_design(matrix: Array2<f64>) -> DesignMatrix {
    DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(matrix))
}

fn test_family_with_dense_designs(
    y: Array1<f64>,
    weights: Array1<f64>,
    z: Array1<f64>,
    marginal_design: Array2<f64>,
    slope_design: Array2<f64>,
) -> BernoulliMarginalSlopeFamily {
    BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        y: Arc::new(y),
        weights: Arc::new(weights),
        z: Arc::new(z),
        marginal_design: dense_design(marginal_design),
        slope_design: dense_design(slope_design),
        ..default_test_family()
    }
}

fn default_test_family() -> BernoulliMarginalSlopeFamily {
    let empty_design = dense_design(Array2::zeros((0, 0)));
    BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        search: None,
        y: Arc::new(Array1::zeros(0)),
        weights: Arc::new(Array1::zeros(0)),
        z: Arc::new(Array1::zeros(0)),
        marginal_design: empty_design.clone(),
        slope_design: empty_design,
        latent_measure: LatentMeasureKind::StandardNormal,
        gaussian_frailty_sd: None,
        base_link: InverseLink::Standard(gam_problem::StandardLink::Probit),
        score_warp: None,
        link_dev: None,
        intercept_warm_starts: None,
        outer_start_levels: None,
    }
}

fn empty_termspec() -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![],
        level: Default::default(),
    }
}

fn dummy_blockspec(p: usize, n_rows: usize) -> ParameterBlockSpec {
    // Block names must be unique across a single `validate_blockspecs`
    // call (the family layer keys coefficient labels by name). Tests
    // commonly build `vec![dummy_blockspec(...), dummy_blockspec(...)]`,
    // so the helper draws a fresh suffix from a per-process counter
    // rather than hard-coding "dummy".
    use std::sync::atomic::{AtomicUsize, Ordering};
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let idx = SEQ.fetch_add(1, Ordering::Relaxed);
    ParameterBlockSpec {
        name: format!("dummy_{idx}"),
        design: dense_design(Array2::<f64>::zeros((n_rows, p))),
        offset: Array1::zeros(n_rows),
        initial_beta: Some(Array1::zeros(p)),
        ..ParameterBlockSpec::defaults()
    }
}

/// A link-deviation block and the linear predictor it is trained on.
struct LinkBlock {
    q0: Array1<f64>,
    cfg: DeviationBlockConfig,
    prepared: DeviationPrepared,
}

impl LinkBlock {
    fn new(n: usize, num_internal_knots: usize) -> Self {
        let q0 = Array1::linspace(-0.55, 0.65, n);
        let cfg = DeviationBlockConfig {
            num_internal_knots,
            ..DeviationBlockConfig::default()
        };
        let prepared = build_link_deviation_block_from_knots_design_seed_and_weights(
            &padded_deviation_seed(&q0, 1.0, 0.5),
            &q0,
            &cfg,
        )
        .expect("link block");
        Self { q0, cfg, prepared }
    }

    fn design(&self) -> Array2<f64> {
        self.prepared.runtime.design(&self.q0).expect("training design")
    }

    fn width(&self) -> usize {
        self.prepared.runtime.basis_dim()
    }

    /// Removes the directions that `anchor` spans already.
    fn compile(&mut self, anchor: &Array2<f64>) -> FlexCompileOutcome {
        let design = self.design();
        install_bms_flex_block_on_total_jacobian(
            &mut self.prepared,
            &self.cfg,
            &design,
            std::slice::from_ref(anchor),
            &Array1::ones(self.q0.len()),
            &self.q0,
        )
        .expect("compiled link block")
    }
}

/// An anchor that shares half of the candidate's directions removes exactly
/// those. Its columns are orthonormal, so the count does not depend on how well
/// the raw basis columns are conditioned.
#[test]
fn cross_block_identifiability_partial_alias_keeps_residual_rank() {
    use gam_linalg::faer_ndarray::FaerQr;
    let n = 96;
    let mut link = LinkBlock::new(n, 4);
    let (q, _r) = link.design().qr().expect("thin QR of the candidate");
    let shared = (q.ncols() / 2).max(1);
    let wave =
        Array1::from_shape_fn(n, |i| ((i as f64 * 0.17).sin() + (i as f64 * 0.41).cos()) * 0.5);
    let outside = (&wave - &q.dot(&q.t().dot(&wave))).insert_axis(ndarray::Axis(1));
    let anchor = ndarray::concatenate![ndarray::Axis(1), q.slice(s![.., ..shared]), outside];

    // The column outside the candidate's span aliases nothing, so it leaves the
    // candidate's effective rank. The outermost ramps of a link basis are nearly
    // flat over the training rows, so that can be below the column count (#3011).
    let mut reference = LinkBlock::new(n, 4);
    reference.compile(&outside);
    let effective = reference.width();
    assert!(
        shared < effective && effective <= link.width(),
        "the case needs {shared} < {effective} <= {}",
        link.width()
    );
    link.compile(&anchor);
    assert_eq!(link.width(), effective - shared);
}

fn base_spec(
    y: Array1<f64>,
    weights: Array1<f64>,
    z: Array1<f64>,
) -> BernoulliMarginalSlopeTermSpec {
    let n = y.len();
    BernoulliMarginalSlopeTermSpec {
        y,
        weights,
        z,
        base_link: bernoulli_marginal_slope_probit_link(),
        marginalspec: empty_termspec(),
        slopespec: empty_termspec(),
        marginal_offset: Array1::zeros(n),
        slope_offset: Array1::zeros(n),
        frailty: FrailtySpec::None,
        score_warp: None,
        link_dev: None,
        latent_measure: LatentMeasureSpec::default(),
        residual: None,
        outer_start_levels: None,
        declared_latent_law: None,
    }
}

/// gam#2978: the probit marginal link map is never clamped. Its index is the
/// marginal η itself with unit slope, also at the tail indices the refusing
/// seeds stalled at (η = −7.66, −12.31, 32.84), where the retired clamp zeroed
/// every channel and left the outer search on a false stationary point.
#[test]
fn bernoulli_marginal_link_map_is_exact_on_every_tail_2978() {
    let link = bernoulli_marginal_slope_probit_link();
    for &eta in &[-32.84, -12.31, -8.0, -7.66, 0.0, 7.66, 8.0, 12.31, 32.84] {
        let map = bernoulli_marginal_link_map(&link, eta)
            .unwrap_or_else(|e| panic!("link map at eta={eta}: {e}"));
        assert_eq!(map.q, eta, "q = η exactly at eta={eta}");
        assert_eq!([map.q1, map.q2, map.q3, map.q4], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(map.mu, normal_cdf(eta), "μ = Φ(η) at eta={eta}");
    }
    assert!(bernoulli_marginal_link_map(&link, f64::INFINITY).is_err());
    assert!(bernoulli_marginal_link_map(&link, f64::NAN).is_err());
}

/// The third and fourth derivatives of a rigid row, generated from its program, are what the jet
/// tower computes by evaluating that program (gam#932).
#[test]
fn rigid_standard_normal_generated_full_tensors_match_tower_oracle_932() {
    let link = bernoulli_marginal_slope_probit_link();
    let assert_row = |eta: f64, g: f64, z: f64, y: f64, weight: f64, scale: f64| {
        let marginal = bernoulli_marginal_link_map(&link, eta).expect("marginal map");
        let tower = rigid_standard_normal_tower(marginal, g, z, y, weight, scale).expect("tower");
        let third =
            rigid_standard_normal_third_full(marginal, g, z, y, weight, scale).expect("third");
        let fourth =
            rigid_standard_normal_fourth_full(marginal, g, z, y, weight, scale).expect("fourth");
        let thirds = third.iter().flatten().flatten().zip(tower.t3.iter().flatten().flatten());
        let fourths = fourth
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .zip(tower.t4.iter().flatten().flatten().flatten());
        for (entry, (got, want)) in thirds.chain(fourths).enumerate() {
            assert!(
                (got - want).abs() <= 3e-12 * got.abs().max(want.abs()).max(1.0),
                "entry {entry} of the third, then the fourth: generated {got}, tower {want} \
                 (eta={eta} g={g} z={z} y={y} weight={weight} scale={scale})"
            );
        }
    };
    for eta in [-6.0, -2.0, -0.4, 0.0, 0.75, 2.25, 6.0] {
        for g in [-1.4, -0.55, 0.0, 0.8, 1.7] {
            for z in [-2.25, -0.35, 0.4, 2.1] {
                for (weight, scale) in [(1.0, 1.0), (1.0, 0.7), (1.3, 1.0), (1.3, 0.7)] {
                    assert_row(eta, g, z, 0.0, weight, scale);
                    assert_row(eta, g, z, 1.0, weight, scale);
                }
            }
        }
    }
}

/// The deviation bases leave out the null space of their highest-order
/// smoothness penalty, so that penalty has full rank and the penalised joint
/// Hessian stays well conditioned wherever the linear predictor lies.
#[test]
fn deviation_basis_smoothness_penalty_is_full_rank() {
    use gam_linalg::faer_ndarray::FaerEigh;
    let cfg = DeviationBlockConfig {
        num_internal_knots: 5,
        ..DeviationBlockConfig::default()
    };
    let order = cfg
        .penalty_orders
        .iter()
        .copied()
        .max()
        .unwrap_or(cfg.penalty_order);
    assert!(order > 0);
    let warp =
        build_score_warp_deviation_block_from_seed(&array![-2.0, -1.0, 0.0, 1.0, 2.0], &cfg);
    let seed = array![-2.0, -0.8, -0.1, 0.4, 1.3, 2.1];
    let link = build_link_deviation_block_from_knots_design_seed_and_weights(&seed, &seed, &cfg);
    for (label, prepared) in [("score warp", warp), ("link", link)] {
        let (penalty, nullity) = prepared
            .expect("deviation block")
            .runtime
            .integrated_derivative_penalty_with_nullity(order)
            .expect("integrated penalty");
        assert_eq!(nullity, 0, "{label}");
        let (values, _) = penalty.eigh(faer::Side::Lower).expect("penalty eigenvalues");
        let values = values.to_vec();
        let threshold =
            gam_solve::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold(&values);
        assert!(
            values.iter().all(|value| *value > threshold),
            "{label}: eigenvalues {values:?} should exceed {threshold}"
        );
    }
}

#[test]
fn bernoulli_marginal_slope_rejects_nonprobit_base_link() {
    let y = array![0.0, 1.0];
    let weights = array![1.0, 1.0];
    let z = array![-0.4, 0.9];
    let design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
        [1.0],
        [1.0]
    ]));
    let spec = BernoulliMarginalSlopeTermSpec {
        y,
        weights,
        z,
        base_link: InverseLink::Standard(StandardLink::Logit),
        marginalspec: empty_termspec(),
        slopespec: empty_termspec(),
        marginal_offset: Array1::zeros(2),
        slope_offset: Array1::zeros(2),
        frailty: FrailtySpec::None,
        score_warp: None,
        link_dev: None,
        latent_measure: LatentMeasureSpec::default(),
        residual: None,
        outer_start_levels: None,
        declared_latent_law: None,
    };
    let err = validate_spec(design.to_dense().view(), &spec)
        .expect_err("non-probit marginal-slope link should be rejected");
    assert!(err.contains("requires link(type=probit)"));
    let err = bernoulli_marginal_link_map(&InverseLink::Standard(StandardLink::Logit), 0.5)
        .expect_err("non-probit marginal-slope link map should be rejected");
    assert!(err.contains("requires link(type=probit)"));
}

#[test]
fn validate_spec_rejects_nonfinite_or_negative_weights() {
    let data = Array2::<f64>::zeros((3, 0));
    let y = array![0.0, 1.0, 0.0];
    let z = array![-1.0, 0.0, 1.0];

    let err = validate_spec(
        data.view(),
        &base_spec(y.clone(), array![1.0, f64::NAN, 1.0], z.clone()),
    )
    .expect_err("non-finite weights should be rejected");
    assert!(err.contains("finite non-negative weights"));

    let err = validate_spec(data.view(), &base_spec(y, array![1.0, -0.5, 1.0], z))
        .expect_err("negative weights should be rejected");
    assert!(err.contains("finite non-negative weights"));
}

#[test]
fn validate_spec_admits_only_exact_binary_outcomes() {
    let data = Array2::<f64>::zeros((3, 0));
    let weights = array![1.0, 1.0, 1.0];
    let z = array![-1.0, 0.0, 1.0];
    // A value one part in 1e12 from an outcome is not an outcome: the likelihood
    // would read the value it carries, not the outcome it is near.
    for near_outcome in [1.0e-12, 1.0 - 1.0e-12] {
        let err = validate_spec(
            data.view(),
            &base_spec(array![0.0, near_outcome, 1.0], weights.clone(), z.clone()),
        )
        .expect_err("a response near but not at an outcome should be rejected");
        assert!(err.contains("binary y in {0,1}"), "{err}");
    }
    // Non-vacuity: exact outcomes, including a negative zero, are admitted.
    validate_spec(data.view(), &base_spec(array![0.0, 1.0, -0.0], weights, z))
        .unwrap_or_else(|e| panic!("exact binary outcomes should be admitted: {e}"));
}

#[test]
fn validate_spec_rejects_nonfinite_z_values() {
    let data = Array2::<f64>::zeros((3, 0));
    let err = validate_spec(
        data.view(),
        &base_spec(
            array![0.0, 1.0, 0.0],
            array![1.0, 1.0, 1.0],
            array![-1.0, f64::INFINITY, 1.0],
        ),
    )
    .expect_err("non-finite z should be rejected");
    assert!(err.contains("finite z values"));
}

fn decide_latent_law(
    z: &Array1<f64>,
    weights: &Array1<f64>,
    latent_measure: LatentMeasureSpec,
    conditioning: Option<ArrayView2<'_, f64>>,
) -> Result<LatentMeasureDecision, String> {
    build_latent_measure_decision(
        z,
        weights,
        latent_measure,
        conditioning,
        None,
        EmpiricalLatentMeasureSupport::Available,
        "rigid latent-law test",
    )
}

/// gam#2926: a skewed latent score is anchored on its own estimated law by
/// default — nothing makes it look Gaussian. A Gaussian declaration on it is
/// fitted, because its conditional law does not move, and it carries the failing
/// adequacy ledger and the estimated law its excess anchoring loss is measured
/// under: the shape screen warns a declaration, it does not refuse one.
#[test]
fn auto_latent_measure_anchors_a_skewed_score_on_its_estimated_law() {
    // Exponential quantiles: strongly skewed, every value distinct.
    let n = 100usize;
    let z = Array1::from_iter((1..=n).map(|i| -f64::ln(1.0 - (i as f64 - 0.5) / n as f64)));
    let weights = Array1::from_elem(n, 1.0);
    let decision = decide_latent_law(&z, &weights, LatentMeasureSpec::Auto { grid_size: 5 }, None)
        .unwrap_or_else(|e| panic!("auto latent law failed: {e}"));
    let LatentMeasureKind::GlobalEmpirical { grid } = &decision.kind else {
        panic!("a skewed score must be anchored on its estimated law, got {:?}", decision.kind)
    };
    assert!(
        matches!(decision.calibration, LatentMeasureCalibration::None),
        "the score must reach the kernel as given"
    );
    assert!(matches!(
        decision.consumed,
        LatentLawConsumed::EstimatedGlobal { .. }
    ));
    // The law sits on the score's own axis: its first two moments are the
    // sample's, not the standardised grid's.
    let sample_mean = z.sum() / n as f64;
    let sample_var = z.iter().map(|v| (v - sample_mean).powi(2)).sum::<f64>() / n as f64;
    let law_mean: f64 = grid.pairs().map(|(u, w)| w * u).sum();
    let law_var: f64 = grid.pairs().map(|(u, w)| w * (u - law_mean).powi(2)).sum();
    assert!(
        (law_mean - sample_mean).abs() < 1e-10 && (law_var - sample_var).abs() < 1e-10,
        "the estimated law must keep the score's location and scale: law mean {law_mean} var \
         {law_var} vs sample mean {sample_mean} var {sample_var}"
    );

    let declared = decide_latent_law(&z, &weights, LatentMeasureSpec::StandardNormal, None)
        .unwrap_or_else(|e| {
            panic!("a Gaussian declaration whose conditional law does not move must be fitted: {e}")
        });
    assert!(matches!(declared.kind, LatentMeasureKind::StandardNormal));
    match &declared.consumed {
        LatentLawConsumed::DeclaredGaussian {
            adequacy: Some(adequacy),
            residual: None,
            ..
        } => assert!(
            !adequacy.passes(),
            "an exponential score must fail the adequacy screen; ledger {}",
            adequacy.ledger()
        ),
        other => panic!("the declaration must carry its failing adequacy ledger, got {other:?}"),
    }
    assert!(
        declared.certificate_law.is_some(),
        "the declaration's excess anchoring loss is measured under the estimated law"
    );
}

/// A heavily tied score has a discrete law, and the default anchors on that law
/// as it is; there is no Gaussianising step for the ties to defeat.
#[test]
fn auto_latent_measure_anchors_a_tied_score_on_its_discrete_law() {
    let z = array![0.0, 0.0, 0.0, 0.0, 10.0, -10.0];
    let weights = Array1::from_elem(6, 1.0);
    let decision = decide_latent_law(&z, &weights, LatentMeasureSpec::Auto { grid_size: 5 }, None)
        .unwrap_or_else(|e| panic!("auto latent law failed: {e}"));
    assert!(
        matches!(decision.kind, LatentMeasureKind::GlobalEmpirical { .. }),
        "a tied score must be anchored on its estimated law, got {:?}",
        decision.kind
    );
    assert!(
        matches!(decision.calibration, LatentMeasureCalibration::None),
        "the estimated law models the raw score directly; no map applies"
    );
}

/// A skewed finite law.
fn skewed_empirical_measure() -> LatentMeasureKind {
    let nodes = array![-1.15, -1.05, -0.95, -0.8, -0.65, -0.45, 0.1, 0.9, 2.4, 4.7];
    let weights = array![1.0, 1.0, 1.0, 0.9, 0.9, 0.8, 0.5, 0.35, 0.2, 0.1];
    let grid = build_empirical_z_grid_with_alpha(nodes.view(), weights.view(), 7, "skewed law")
        .expect("grid")
        .grid;
    LatentMeasureKind::GlobalEmpirical { grid }
}

/// Weighted covariance of two equal-length vectors. Test helper for the
/// conditional latent-z calibration tests below.
fn weighted_cov_for_test(a: &Array1<f64>, b: &Array1<f64>, w: &Array1<f64>) -> f64 {
    let sw = w.sum();
    let ma = a.iter().zip(w.iter()).map(|(&x, &wi)| wi * x).sum::<f64>() / sw;
    let mb = b.iter().zip(w.iter()).map(|(&x, &wi)| wi * x).sum::<f64>() / sw;
    a.iter()
        .zip(b.iter())
        .zip(w.iter())
        .map(|((&x, &y), &wi)| wi * (x - ma) * (y - mb))
        .sum::<f64>()
        / sw
}

/// #905: the conditional `E[z|C]`/`Var(z|C)` Rao gate must fire when the
/// latent score has a conditional mean shift on the marginal-index span — the
/// `b(C)·m(C)` leakage the pooled-marginal gate cannot see — and the resulting
/// `ζ = (z − m(C))/√v(C)` must be conditionally centered (the leakage removed).
#[test]
fn conditional_latent_gate_detects_and_removes_conditional_mean_shift() {
    let n = 400usize;
    // Conditioning covariate c (the "PC"): a centered linspace.
    let c = Array1::from_iter((0..n).map(|i| (i as f64) / (n as f64 - 1.0) * 2.0 - 1.0));
    // z = 0.8·c + mean-zero noise decorrelated from c. Marginally this carries
    // a conditional mean shift E[z|c] = 0.8·c ≠ 0.
    let z = Array1::from_iter((0..n).map(|i| 0.8 * c[i] + if i % 2 == 0 { 0.35 } else { -0.35 }));
    let weights = Array1::ones(n);
    let a_block = c.clone().insert_axis(ndarray::Axis(1));

    // Pre-correction: z is strongly correlated with c.
    let cov_before = weighted_cov_for_test(&c, &z, &weights);
    assert!(
        cov_before.abs() > 0.1,
        "synthetic z must carry a conditional mean shift on c (cov={cov_before})"
    );

    let cal = fit_conditional_latent_calibration_if_needed(&z, &weights, a_block.view())
        .expect("conditional gate must not error")
        .expect("conditional Rao gate must fire on a clear conditional mean shift");
    assert_eq!(cal.basis_ncols, 1);

    let zeta = cal
        .apply(z.view(), a_block.view())
        .expect("conditional calibration applies");
    let cov_after = weighted_cov_for_test(&c, &zeta, &weights);
    assert!(
        cov_after.abs() < 1.0e-6,
        "ζ must be conditionally centered on c (cov_before={cov_before}, cov_after={cov_after})"
    );
    // The post-correction sanity-check moments are recorded.
    assert!(cal.post_mean.abs() < 1.0e-6, "post_mean={}", cal.post_mean);
}

/// The Murphy–Topel first-stage sandwich is finite on a wide rank-deficient
/// conditioning basis: a direction the first stage does not identify, such as a
/// near-null one of a rich marginal design, contributes zero variance through the
/// pseudo-inverse `M⁺`, where `M⁻¹` leaves the range of the numbers.
#[test]
fn conditional_latent_gate_handles_rank_deficient_conditioning_basis() {
    let n = 2_000usize;
    let p_widen = 8usize;
    let informative: Vec<f64> = (0..n)
        .map(|i| (i as f64) / (n as f64 - 1.0) * 2.0 - 1.0)
        .collect();
    // Build a deliberately rank-deficient wide conditioning basis: one
    // informative column carrying the conditional mean shift, four duplicates
    // (perfect collinearity), and three constant-1 columns (collinear with the
    // prepended intercept). The weighted Gram of `[1 | a(C)]` therefore has
    // effective rank 2 inside a 9-dimensional system, mirroring the structural
    // collinearity the freeze + identifiability pipeline can leave in a wide
    // marginal design.
    let mut a_block = Array2::<f64>::zeros((n, p_widen));
    for j in 0..p_widen {
        for i in 0..n {
            a_block[[i, j]] = if j < p_widen / 2 { informative[i] } else { 1.0 };
        }
    }
    // z carries a conditional mean shift on the informative column so the gate
    // fires and the sandwich path is exercised end-to-end.
    let z = Array1::from_iter(
        (0..n).map(|i| 0.8 * informative[i] + if i % 2 == 0 { 0.35 } else { -0.35 }),
    );
    let weights = Array1::ones(n);

    let cal = fit_conditional_latent_calibration_if_needed(&z, &weights, a_block.view())
        .expect("conditional gate must not error on a rank-deficient conditioning basis")
        .expect("conditional Rao gate must fire on a clear conditional mean shift");

    assert!(
        cal.theta1_cov.iter().all(|v| v.is_finite()),
        "joint first-stage sandwich covariance must be finite on rank-deficient conditioning"
    );

    // The covariance is a valid PSD matrix in the identifiable subspace — its
    // diagonal entries must be non-negative.
    for j in 0..cal.theta1_cov.nrows() {
        assert!(
            cal.theta1_cov[[j, j]] >= -1.0e-12,
            "joint first-stage sandwich diagonal must be PSD: cov[{j},{j}]={}",
            cal.theta1_cov[[j, j]]
        );
    }

    // The calibration must still remove the conditional mean shift even when
    // some directions of the basis are non-identified: the Rao gate uses a
    // pseudo-inverse internally, and the fitted m̂(C) lives in the identifiable
    // span of the basis, so ζ = (z − m̂(C))/√v̂(C) must be conditionally
    // centered on the informative direction.
    let zeta = cal.apply(z.view(), a_block.view()).expect("conditional calibration applies on rank-deficient basis");
    let informative_arr = Array1::from(informative);
    let cov_after = weighted_cov_for_test(&informative_arr, &zeta, &weights);
    assert!(
        cov_after.abs() < 1.0e-4,
        "ζ must be conditionally centered on the informative direction (cov={cov_after})"
    );
}

/// #905: with NO conditional structure (z independent of the conditioning
/// span), the Rao gate must NOT fire — the conditional correction is reserved
/// for genuine conditional shifts, leaving the pooled-marginal gate in charge.
#[test]
fn conditional_latent_gate_silent_without_conditional_structure() {
    let n = 400usize;
    let c = Array1::from_iter((0..n).map(|i| (i as f64) / (n as f64 - 1.0) * 2.0 - 1.0));
    // z alternates sign independently of the smooth c: cov(c, z) ≈ 0 and the
    // squared residual is constant, so neither the mean nor the variance Rao
    // block has anything to detect.
    let z = Array1::from_iter((0..n).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }));
    let weights = Array1::ones(n);
    let a_block = c.insert_axis(ndarray::Axis(1));

    let result = fit_conditional_latent_calibration_if_needed(&z, &weights, a_block.view())
        .expect("conditional gate must not error");
    assert!(
        result.is_none(),
        "conditional gate must stay silent when z carries no conditional structure"
    );
}

/// #905/gam#2926: a conditional shift on the span makes the default a moving law —
/// refused by name when no context covariates are supplied — fitted first on the
/// simplest admissible location-scale arm and certified against the Gaussian,
/// location-scale Gaussian and local arms. The residual `ζ = ±0.35/σ` is two-point, so
/// it fails the adequacy screen and the location-scale Gaussian arm is not a
/// candidate: the fit starts on the location-scale empirical arm, whose local law tracks the shift by context; and the
/// declared conditional location-scale law routes the same score to the
/// conditional correction with an empirical residual law.
#[test]
fn a_conditional_shift_is_a_moving_law_by_default_and_location_scale_by_declaration() {
    let n = 400usize;
    let c = Array1::from_iter((0..n).map(|i| (i as f64) / (n as f64 - 1.0) * 2.0 - 1.0));
    let z = Array1::from_iter((0..n).map(|i| 0.8 * c[i] + if i % 2 == 0 { 0.35 } else { -0.35 }));
    let weights = Array1::ones(n);
    let a_block = c.insert_axis(ndarray::Axis(1));

    match decide_latent_law(
        &z,
        &weights,
        LatentMeasureSpec::Auto { grid_size: 5 },
        Some(a_block.view()),
    ) {
        Ok(_) => panic!("a moving conditional law with no context covariates must be refused"),
        Err(refusal) => assert!(
            refusal.contains("conditional law moves on the marginal-index span")
                && refusal.contains("conditional-location-scale"),
            "the refusal must say why and name the explicit alternatives; got {refusal}"
        ),
    }

    // With the covariate as context the default fits the simplest admissible
    // location-scale arm first, carrying the certificate's candidates, and its local
    // arm tracks the conditional mean `0.8·c` across the span.
    let context = estimated_latent_law::LocalLawContext {
        features: a_block.view(),
        feature_cols: vec![0],
    };
    let provisional = build_latent_measure_decision(
        &z,
        &weights,
        LatentMeasureSpec::Auto { grid_size: 5 },
        Some(a_block.view()),
        Some(&context),
        EmpiricalLatentMeasureSupport::Available,
        "rigid latent-law test",
    )
    .unwrap_or_else(|e| panic!("moving latent law failed: {e}"));
    assert!(matches!(provisional.kind, LatentMeasureKind::GlobalEmpirical { .. }));
    assert!(
        matches!(
            provisional.calibration,
            LatentMeasureCalibration::ConditionalLocationScale(_)
        ),
        "a moving conditional mean must be fitted first on a location-scale arm"
    );
    assert!(matches!(
        provisional.consumed,
        LatentLawConsumed::EstimatedMovingLaw {
            arm: MovingLawArm::LocationScaleEmpirical,
            certificate: None,
            ..
        }
    ));
    let candidates = provisional
        .moving_law
        .as_ref()
        .unwrap_or_else(|| panic!("a provisional moving law must carry its certificate's candidates"));
    let location_scale_screen = candidates
        .screen_of(MovingLawArm::LocationScaleGaussian)
        .expect("the location-scale Gaussian arm is screened on ζ");
    assert!(
        !location_scale_screen.passes(),
        "a two-point residual must fail the adequacy screen: {}",
        location_scale_screen.ledger()
    );
    assert_eq!(candidates.fitted_arm(), MovingLawArm::LocationScaleEmpirical);
    assert_eq!(
        candidates.arms(),
        &[
            MovingLawArm::Gaussian,
            MovingLawArm::LocationScaleGaussian,
            MovingLawArm::LocationScaleEmpirical,
            MovingLawArm::Local,
        ]
    );
    let local = candidates
        .decision_for(MovingLawArm::Local, None)
        .unwrap_or_else(|e| panic!("local arm failed: {e}"));
    let LatentMeasureKind::LocalEmpirical {
        centers,
        train_row_mixtures,
        ..
    } = &local.kind
    else {
        panic!("the local arm must be local by context, got {:?}", local.kind)
    };
    assert!(centers.len() >= 2, "a local law needs at least two contexts");
    assert_eq!(train_row_mixtures.len(), n, "every training row carries its mixture");
    assert!(matches!(local.calibration, LatentMeasureCalibration::None));
    let row_law_mean = |row: usize| -> f64 {
        local
            .kind
            .empirical_grid_for_training_row(row)
            .unwrap_or_else(|e| panic!("row {row} law: {e}"))
            .unwrap_or_else(|| panic!("row {row} has no law"))
            .pairs()
            .map(|(u, w)| w * u)
            .sum()
    };
    let spread = row_law_mean(n - 1) - row_law_mean(0);
    assert!(
        spread > 0.8,
        "the local law must follow E[z|c] = 0.8·c (span 1.6 across c ∈ [−1, 1]); law means \
         differ by {spread:.4} between the two ends"
    );

    let declared = decide_latent_law(
        &z,
        &weights,
        LatentMeasureSpec::ConditionalLocationScale { grid_size: 5 },
        Some(a_block.view()),
    )
    .unwrap_or_else(|e| panic!("declared location-scale law failed: {e}"));
    // The residual is a TWO-POINT law (`± 0.35` once `m(C)` is removed), and a
    // two-point residual survives location-scale correction unchanged in shape,
    // so the residual law is empirical, never the closed form.
    assert!(matches!(
        declared.kind,
        LatentMeasureKind::GlobalEmpirical { .. }
    ));
    assert!(
        matches!(
            declared.calibration,
            LatentMeasureCalibration::ConditionalLocationScale(_)
        ),
        "a conditional shift under the declared location-scale law must route to the conditional \
         correction"
    );
    assert!(matches!(
        declared.consumed,
        LatentLawConsumed::ConditionalLocationScale {
            calibrated: true,
            ..
        }
    ));
    match decide_latent_law(
        &z,
        &weights,
        LatentMeasureSpec::ConditionalLocationScale { grid_size: 5 },
        None,
    ) {
        Ok(_) => panic!("the declared location-scale law needs the span"),
        Err(refusal) => assert!(refusal.contains("no span is available"), "got {refusal}"),
    }
}

/// A standard-normal score passes the Gaussian declaration and reaches the
/// closed form; by default the same score reaches the closed form by evidence,
/// with the adequacy statistics recorded (gam#2926).
#[test]
fn a_standard_normal_score_passes_the_gaussian_declaration() {
    let n = 2001usize;
    let z = Array1::from_iter((0..n).map(|idx| {
        let p = (idx as f64 + 0.5) / n as f64;
        standard_normal_quantile(p)
            .expect("normal quantile")
    }));
    let weights = Array1::ones(n);
    let declared = decide_latent_law(&z, &weights, LatentMeasureSpec::StandardNormal, None)
        .unwrap_or_else(|e| panic!("a standard-normal score must pass the declaration: {e}"));
    assert!(matches!(declared.kind, LatentMeasureKind::StandardNormal));
    assert!(matches!(declared.calibration, LatentMeasureCalibration::None));
    assert!(matches!(
        declared.consumed,
        LatentLawConsumed::DeclaredGaussian { .. }
    ));
    let estimated = decide_latent_law(&z, &weights, LatentMeasureSpec::Auto { grid_size: 17 }, None)
        .unwrap_or_else(|e| panic!("auto latent law failed: {e}"));
    assert!(
        matches!(estimated.kind, LatentMeasureKind::StandardNormal),
        "the default reaches the closed form on a score the evidence cannot tell from N(0, 1)"
    );
    let LatentLawConsumed::EstimatedGaussianAdequate { adequacy, .. } = &estimated.consumed else {
        panic!(
            "the default must record why it chose the closed form, got {:?}",
            estimated.consumed
        )
    };
    assert!(adequacy.passes(), "the recorded evidence must be the passing ledger");
}
