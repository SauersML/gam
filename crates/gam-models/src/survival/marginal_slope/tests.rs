#![cfg(test)]
//! Tests for the survival marginal-slope family (relocated verbatim).

// The parent declares this module as `#[cfg(test)] mod tests;`; declaring the
// test scope in-file makes that a claim the compiler enforces.
#![cfg(test)]

use super::*;
use crate::custom_family::{CustomFamily, ExactOuterDerivativeOrder};
use approx::assert_relative_eq;
use gam_linalg::matrix::DenseDesignMatrix;
use ndarray::array;

/// Local scalar closeness assertion used throughout this module's exactness
/// gates. Asserts `|lhs - rhs| <= tol`, reporting both operands on failure.
fn assert_close(lhs: f64, rhs: f64, tol: f64, label: &str) {
    assert!(
        (lhs - rhs).abs() <= tol,
        "{label} mismatch: lhs={lhs:.12e}, rhs={rhs:.12e}, tol={tol:.3e}"
    );
}

fn empty_termspec() -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![],
        level: Default::default(),
    }
}

fn unit_score_covariance() -> ScoreCovarianceField {
    ScoreCovarianceField::pooled(MarginalSlopeCovariance::diagonal(array![1.0]).unwrap())
}

fn base_time_block() -> TimeBlockInput {
    TimeBlockInput {
        design_entry: DesignMatrix::from(Array2::zeros((1, 1))),
        design_exit: DesignMatrix::from(Array2::zeros((1, 1))),
        design_derivative_exit: DesignMatrix::from(Array2::ones((1, 1))),
        offset_entry: Array1::zeros(1),
        offset_exit: Array1::zeros(1),
        derivative_offset_exit: Array1::from_elem(
            1,
            DEFAULT_SURVIVAL_MARGINAL_SLOPE_DERIVATIVE_GUARD,
        ),
        penalties: Vec::new(),
        nullspace_dims: Vec::new(),
        initial_log_lambdas: None,
        initial_beta: Some(Array1::zeros(1)),
    }
}

/// gnomon#2336: the pilot baseline slope solves the fitted row objective, so a
/// row entering at the time origin contributes no entry factor there either.
/// Moving the entry offsets of landmarked rows must leave the pilot slope
/// unchanged, while the same move on delayed-entry rows must reach it.
#[test]
fn pooled_survival_baseline_ignores_origin_entry_offsets_2336() {
    let n = 12;
    let z = Array1::from_shape_fn(n, |i| (i as f64 - 5.5) / 4.0);
    let event = Array1::from_shape_fn(n, |i| if (i * 7) % 12 < 7 { 1.0 } else { 0.0 });
    let weights = Array1::from_elem(n, 1.0);
    let q1 = Array1::from_shape_fn(n, |i| -0.8 + 0.1 * i as f64);
    let qd1 = Array1::from_elem(n, 1.0);
    let entry_low = Array1::from_elem(n, -2.5);
    let entry_high = Array1::from_elem(n, -1.2);
    let unit_variance = Array1::from_elem(n, 1.0);
    let pilot = |entry_at_origin: &Array1<bool>, q0: &Array1<f64>| {
        pooled_survival_baseline(
            &event,
            &weights,
            entry_at_origin,
            &z,
            &unit_variance,
            q0,
            &q1,
            &qd1,
            1.0,
        )
        .expect("the pilot certifies a minimizer of the pooled objective")
    };
    let origin = Array1::from_elem(n, true);
    let delayed = Array1::from_elem(n, false);

    // A zero slope would mean the score already vanished at the origin, which
    // leaves the entry-offset comparison below without a solve to compare.
    let origin_slope = pilot(&origin, &entry_low);
    assert!(
        origin_slope.is_finite() && origin_slope != 0.0,
        "the landmarked pilot must solve for a slope; got {origin_slope:e}"
    );
    assert_eq!(
        origin_slope,
        pilot(&origin, &entry_high),
        "the pilot read the entry offsets of rows that enter at the origin"
    );
    assert_ne!(
        pilot(&delayed, &entry_low),
        pilot(&delayed, &entry_high),
        "the entry offsets must reach a delayed-entry pilot, or this gate is vacuous"
    );
}

/// gam#2952: the pilot baseline slope solves the fitted row objective, and that
/// objective's score variance is the conditional `Var(z | a)` the family's row
/// inputs read (gam#2766). At a non-unit variance the pilot must reach a lower
/// value of THAT objective, summed through the frame's own row value, than the
/// slope it reaches at unit variance, which is what a pilot that set
/// `1ᵀΣ1 = 1` returned.
#[test]
fn pooled_survival_baseline_solves_at_the_conditional_score_variance_2952() {
    let n = 12;
    let z = Array1::from_shape_fn(n, |i| (i as f64 - 5.5) / 4.0);
    let event = Array1::from_shape_fn(n, |i| if (i * 7) % 12 < 7 { 1.0 } else { 0.0 });
    let weights = Array1::from_elem(n, 1.0);
    let delayed = Array1::from_elem(n, false);
    let q0 = Array1::from_elem(n, -2.5);
    let q1 = Array1::from_shape_fn(n, |i| -0.8 + 0.1 * i as f64);
    let qd1 = Array1::from_elem(n, 1.0);
    let variance = 0.25;
    let pilot = |z_variance: f64| {
        pooled_survival_baseline(
            &event,
            &weights,
            &delayed,
            &z,
            &Array1::from_elem(n, z_variance),
            &q0,
            &q1,
            &qd1,
            1.0,
        )
        .expect("the pilot certifies a minimizer of the pooled objective")
    };
    let conditional_slope = pilot(variance);
    let unit_slope = pilot(1.0);
    // A zero slope would mean the score already vanished at the origin.
    assert!(
        conditional_slope.is_finite() && conditional_slope != 0.0,
        "the pilot must solve for a slope at Var(z | a) = {variance}; got {conditional_slope:e}"
    );
    let objective = |slope: f64| -> (f64, f64) {
        (0..n).fold((0.0, 0.0), |(total, magnitude), i| {
            let inputs = RigidRowInputs {
                row: i,
                wi: weights[i],
                wi_entry: weights[i],
                di: event[i],
                z_sum: z[i],
                covariance_ones: variance,
                probit_scale: 1.0,
                qd1_lower: 0.0,
                anchor: None,
            };
            let value = rigid_row_value::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>(
                &[q0[i], q1[i], qd1[i], slope],
                &inputs,
            )
            .expect("an admissible row");
            (total + value, magnitude + value.abs())
        })
    };
    let (at_conditional, conditional_magnitude) = objective(conditional_slope);
    let (at_unit, unit_magnitude) = objective(unit_slope);
    // Each total is an n-term sum, so two of them can differ by rounding alone
    // up to γ_{n−1}·(Σ|termᵢ| + Σ|termⱼ|), with γ_k = k·u/(1 − k·u) and u = ε/2.
    let unit_roundoff = 0.5 * f64::EPSILON;
    let terms = (n - 1) as f64;
    let rounding = terms * unit_roundoff / (1.0 - terms * unit_roundoff)
        * (conditional_magnitude + unit_magnitude);
    assert!(
        at_conditional < at_unit - rounding,
        "the pilot ignored the conditional score variance: at Var(z | a) = {variance} its slope \
         {conditional_slope:.12e} scores {at_conditional:.15e}, not below the unit-variance slope \
         {unit_slope:.12e}'s {at_unit:.15e} by more than the rounding {rounding:.3e}"
    );
}

/// The twelve delayed-entry rows of the gnomon#2336 and gam#2952 gates, whose
/// pooled pilot objective has an interior minimizer.
struct PooledPilotFixture {
    event: Array1<f64>,
    weights: Array1<f64>,
    entry_at_origin: Array1<bool>,
    z: Array1<f64>,
    z_variance: Array1<f64>,
    q0: Array1<f64>,
    q1: Array1<f64>,
    qd1: Array1<f64>,
}

impl PooledPilotFixture {
    fn new() -> Self {
        let n = 12;
        Self {
            event: Array1::from_shape_fn(n, |i| if (i * 7) % 12 < 7 { 1.0 } else { 0.0 }),
            weights: Array1::from_elem(n, 1.0),
            entry_at_origin: Array1::from_elem(n, false),
            z: Array1::from_shape_fn(n, |i| (i as f64 - 5.5) / 4.0),
            z_variance: Array1::from_elem(n, 1.0),
            q0: Array1::from_elem(n, -2.5),
            q1: Array1::from_shape_fn(n, |i| -0.8 + 0.1 * i as f64),
            qd1: Array1::from_elem(n, 1.0),
        }
    }

    fn pilot(&self) -> Result<f64, SurvivalMarginalSlopeError> {
        pooled_survival_baseline(
            &self.event,
            &self.weights,
            &self.entry_at_origin,
            &self.z,
            &self.z_variance,
            &self.q0,
            &self.q1,
            &self.qd1,
            1.0,
        )
    }

    /// The pooled score and curvature in the slope, summed in row order
    /// through the row program the pilot solves, each with the rounding band
    /// `γ_n·Σ|termᵢ|` of its sum: `(score, score_band, curvature, curvature_band)`.
    fn pooled_score(&self, slope: f64) -> (f64, f64, f64, f64) {
        let n = self.event.len();
        let mut sums = [0.0_f64; 4];
        for i in 0..n {
            let (_, grad, hess) = row_primary_closed_form(
                self.q0[i],
                self.q1[i],
                self.qd1[i],
                slope,
                self.z[i],
                self.z_variance[i],
                self.weights[i],
                if self.entry_at_origin[i] {
                    0.0
                } else {
                    self.weights[i]
                },
                self.event[i],
                0.0,
                1.0,
            )
            .expect("an admissible row");
            sums[0] += grad[3];
            sums[1] += grad[3].abs();
            sums[2] += hess[3][3];
            sums[3] += hess[3][3].abs();
        }
        (
            sums[0],
            gam_linalg::roundoff::accumulation_band(n, sums[1]),
            sums[2],
            gam_linalg::roundoff::accumulation_band(n, sums[3]),
        )
    }
}

/// gam#4250: the pilot slope becomes part of the model (the slope block's
/// offset, the frailty gate and the saved baseline), so
/// it must be a certified root of the pooled score, not the lowest probe of a
/// capped search. At the returned slope the pooled score is zero to the
/// rounding of its own sum, or it changes sign across the adjacent floats, so
/// no representable slope sits closer to the root.
#[test]
fn pooled_survival_baseline_returns_a_certified_score_root_4250() {
    let fixture = PooledPilotFixture::new();
    let slope = fixture
        .pilot()
        .expect("the pilot certifies a minimizer of the pooled objective");
    assert!(
        slope.is_finite() && slope != 0.0,
        "the fixture's pooled score does not vanish at the origin, so its root is not 0; got \
         {slope:e}"
    );
    let (score, band, curvature, curvature_band) = fixture.pooled_score(slope);
    let (below, ..) = fixture.pooled_score(slope.next_down());
    let (above, ..) = fixture.pooled_score(slope.next_up());
    assert!(
        score.abs() <= band || (below <= 0.0 && above >= 0.0),
        "the pilot slope {slope:.17e} is not a certified root: pooled score {score:e} outside \
         its rounding band {band:e}, and no sign change across the adjacent floats (score \
         {below:e} below, {above:e} above)"
    );
    // The root is a minimizer, not a stationary point of another kind.
    assert!(
        curvature > curvature_band,
        "the pilot slope {slope:e} is not a minimizer of the pooled objective: curvature \
         {curvature:e} is not resolved positive (band {curvature_band:e})"
    );
}

/// gam#4250: a row that does not evaluate is an error naming that row, not a
/// silent `0.0` that the fit would read as "the pooled slope is zero".
#[test]
fn pooled_survival_baseline_refuses_a_row_that_does_not_evaluate_4250() {
    let mut fixture = PooledPilotFixture::new();
    // A decreasing baseline breaks the monotonicity every row is admitted under.
    fixture.qd1[3] = -1.0;
    match fixture.pilot() {
        Err(SurvivalMarginalSlopeError::NumericalFailure { reason }) => assert!(
            reason.contains("row 3"),
            "the refusal must name the row that failed to evaluate: {reason}"
        ),
        other => panic!("a row that does not evaluate must refuse the pilot; got {other:?}"),
    }
}

fn dummy_blockspec(cols: usize) -> ParameterBlockSpec {
    // `validate_blockspecs` enforces unique block names so coefficient
    // labels stay unambiguous. A monotonic per-process counter keeps
    // each call's name distinct even when multiple specs are stacked
    // into one `Vec`.
    use std::sync::atomic::{AtomicUsize, Ordering};
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let idx = SEQ.fetch_add(1, Ordering::Relaxed);
    ParameterBlockSpec {
        name: format!("dummy_{idx}"),
        design: DesignMatrix::Dense(DenseDesignMatrix::from(Array2::zeros((1, cols)))),
        offset: Array1::zeros(1),
        initial_beta: Some(Array1::zeros(cols)),
        ..ParameterBlockSpec::defaults()
    }
}

fn dummy_penalized_blockspec(cols: usize, penalties: usize) -> ParameterBlockSpec {
    let mut spec = dummy_blockspec(cols);
    spec.penalties = (0..penalties)
        .map(|_| PenaltyMatrix::Dense(Array2::eye(cols)))
        .collect();
    spec.nullspace_dims = vec![0; penalties];
    spec.initial_log_lambdas = Array1::zeros(penalties);
    spec
}

fn test_deviation_runtime() -> DeviationRuntime {
    build_score_warp_deviation_block_from_seed(
        &array![-1.0, 0.0, 1.0],
        &DeviationBlockConfig {
            degree: 3,
            num_internal_knots: 1,
            penalty_order: 2,
            penalty_orders: vec![1, 2, 3],
            double_penalty: false,
            monotonicity_eps: 1e-4,
        },
    )
    .expect("build test deviation runtime")
    .runtime
}

/// A link deviation with four continuous derivatives, as a survival fit builds it.
fn test_link_deviation_runtime() -> DeviationRuntime {
    let seed = array![-1.0, 0.0, 1.0];
    build_link_deviation_block_from_knots_design_seed_and_weights(
        &seed,
        &seed,
        &DeviationBlockConfig {
            degree: 5,
            num_internal_knots: 1,
            penalty_order: 2,
            penalty_orders: vec![1, 2, 3],
            double_penalty: false,
            monotonicity_eps: 1e-4,
        },
    )
    .expect("build test link deviation runtime")
    .runtime
}

fn max_abs_diff_vec(lhs: &Array1<f64>, rhs: &Array1<f64>) -> f64 {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max)
}

fn max_abs_diff_mat(lhs: &Array2<f64>, rhs: &Array2<f64>) -> f64 {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max)
}

fn assert_blockwise_matches_joint_principal_blocks(
    family: &SurvivalMarginalSlopeFamily,
    block_states: &[ParameterBlockState],
) {
    let eval = family
        .evaluate_blockwise_exact_newton(block_states)
        .expect("blockwise exact-newton evaluation");
    let (joint_ll, joint_gradient, joint_hessian) = family
        .evaluate_exact_newton_joint_dense(block_states)
        .expect("joint dense exact-newton evaluation");
    let slices = block_slices(family, block_states);
    let mut block_ranges = vec![
        slices.time.clone(),
        slices.marginal.clone(),
        slices.slope.clone(),
    ];
    if let Some(range) = slices.score_warp.clone() {
        block_ranges.push(range);
    }
    if let Some(range) = slices.link_dev.clone() {
        block_ranges.push(range);
    }

    assert!((eval.log_likelihood - joint_ll).abs() <= 1e-10);
    assert_eq!(eval.blockworking_sets.len(), block_ranges.len());
    for (work, range) in eval.blockworking_sets.iter().zip(block_ranges.iter()) {
        let BlockWorkingSet::ExactNewton { gradient, hessian } = work else {
            panic!("expected exact-newton block working set");
        };
        let expected_gradient = joint_gradient.slice(s![range.clone()]).to_owned();
        let expected_hessian = joint_hessian
            .slice(s![range.clone(), range.clone()])
            .to_owned();
        assert!(
            max_abs_diff_vec(gradient, &expected_gradient) <= 1e-10,
            "gradient block mismatch"
        );
        assert!(
            max_abs_diff_mat(&hessian.to_dense(), &expected_hessian) <= 1e-10,
            "hessian block mismatch"
        );
    }
}

/// A two-row spec over `score_dim` latent scores, optionally carrying a
/// score-warp flex block, with every other anchored-frame boundary absent: a
/// static slope, no time wiggle and no declared law.
/// So `anchored_kernel_unavailable_reason` answers only about the score count
/// and the flex block.
fn flex_gate_spec(score_dim: usize, score_warp: bool) -> SurvivalMarginalSlopeTermSpec {
    SurvivalMarginalSlopeTermSpec {
        age_entry: array![0.0, 0.0],
        age_exit: array![1.0, 1.0],
        event_target: array![0.0, 1.0],
        weights: array![1.0, 1.0],
        z: Array2::from_shape_fn((2, score_dim), |(row, col)| {
            if (row + col) % 2 == 0 { -1.0 } else { 1.0 }
        }),
        base_link: InverseLink::Standard(StandardLink::Probit),
        marginalspec: empty_termspec(),
        marginal_offset: Array1::zeros(2),
        frailty: FrailtySpec::None,
        slope_template: SurvivalCovariateTermBlockTemplate::Static,
        derivative_guard: DEFAULT_SURVIVAL_MARGINAL_SLOPE_DERIVATIVE_GUARD,
        baseline_hyper: SurvivalMarginalSlopeBaselineHyperSpec::Linear {
            config: crate::survival::construction::SurvivalBaselineConfig {
                target: crate::survival::construction::SurvivalBaselineTarget::Linear,
                scale: None,
                shape: None,
                rate: None,
                makeham: None,
            },
        },
        time_block: TimeBlockInput {
            design_entry: DesignMatrix::from(Array2::zeros((2, 1))),
            design_exit: DesignMatrix::from(Array2::zeros((2, 1))),
            design_derivative_exit: DesignMatrix::from(Array2::ones((2, 1))),
            offset_entry: Array1::zeros(2),
            offset_exit: Array1::zeros(2),
            derivative_offset_exit: Array1::from_elem(
                2,
                DEFAULT_SURVIVAL_MARGINAL_SLOPE_DERIVATIVE_GUARD,
            ),
            ..base_time_block()
        },
        timewiggle_block: None,
        slopespec: empty_termspec(),
        // The per-score slope topology, so the K >= 2 arms above the flex one
        // pass and the flex arm is what answers.
        slopespecs: (score_dim > 1).then(|| vec![empty_termspec(); score_dim]),
        slope_offset: Array1::zeros(2),
        score_warp: score_warp.then(|| DeviationBlockConfig {
            degree: 3,
            num_internal_knots: 1,
            penalty_order: 2,
            penalty_orders: vec![1, 2, 3],
            double_penalty: false,
            monotonicity_eps: 1e-4,
        }),
        link_dev: None,
        latent_z_policy: LatentZPolicy::default(),
        declared_latent_law: None,
    }
}

/// On a score with two values a warp only moves the distance between them, which the
/// slope does already, so the fit drops the warp and names it. A third value is
/// something the slope cannot follow. Judged on raw basis values, where the slope
/// block is a column of ones, the first warp counted as new.
#[test]
fn a_score_warp_on_a_two_valued_score_is_the_slope_and_is_named() {
    let dropped = |nodes: &[f64]| {
        let n = 12 * nodes.len();
        let spec = SurvivalMarginalSlopeTermSpec {
            event_target: Array1::from_shape_fn(n, |row| (row % 5 % 2) as f64),
            weights: Array1::ones(n),
            z: Array2::from_shape_fn((n, 1), |(row, _)| nodes[row % nodes.len()]),
            ..flex_gate_spec(1, true)
        };
        let grid = crate::bms::EmpiricalZGrid::new(
            nodes.to_vec(),
            vec![1.0 / nodes.len() as f64; nodes.len()],
            "the score's own law",
        )
        .expect("grid");
        let measure = crate::bms::LatentMeasureKind::GlobalEmpirical { grid };
        let z = spec.z.column(0).to_owned();
        let time = Array2::from_shape_fn((n, 2), |(row, col)| {
            if col == 0 { 1.0 } else { row as f64 / n as f64 - 0.5 }
        });
        let rigid = NonRigidPilot {
            marginal_index: time.column(1).mapv(|time| 1.3 * time - 0.2),
            slope: Array1::from_elem(n, 0.8),
            location_beta: Array1::zeros(2),
            slope_beta: Array1::zeros(1),
        };
        let designs = [&DesignMatrix::from(time), &DesignMatrix::from(Array2::ones((n, 1)))];
        let pilot = fit_problem::FlexPilot::new(&spec, &measure, &z, &rigid, designs, 1.0)
            .expect("the calibrated pilot");
        let extra = fit_problem::ExtraBlocks::prepare(&spec, pilot).expect("the score warp");
        assert!(extra.score_warp.is_some());
        extra.dropped.iter().map(|block| block.candidate_label).collect::<Vec<_>>()
    };
    assert_eq!(dropped(&[-1.0, 1.0]), ["score_warp"]);
    assert!(dropped(&[-1.0, 0.25, 1.0]).is_empty());
}

/// gam#2948: the anchored-frame gate admits a score-warp flex block on ONE
/// score, and refuses it on a joint law.
///
/// The flex row program solves each timepoint's intercept on the family's own
/// law, so a warp cannot move the anchor and the frame serves the fit. What it
/// cannot read is a joint law: it anchors on one score's scalar grid, and a
/// `K >= 2` fit has none (`SurvivalLatentLaw::scalar_grid`). The two arms are
/// each other's controls: the same spec differing only in the score count must
/// give opposite verdicts, so neither a gate that always admits nor one that
/// always refuses passes.
#[test]
fn a_score_warp_anchors_on_a_scalar_law_and_refuses_a_joint_one_2948() {
    assert_eq!(
        anchored_kernel_unavailable_reason(&flex_gate_spec(1, false)),
        None,
        "the rigid one-score spec is the frame's own configuration"
    );
    assert_eq!(
        anchored_kernel_unavailable_reason(&flex_gate_spec(1, true)),
        None,
        "a score warp on one score anchors on that score's scalar law (gam#2948)"
    );
    assert_eq!(
        anchored_kernel_unavailable_reason(&flex_gate_spec(2, false)),
        None,
        "two scores on the per-score slope topology anchor on their joint law"
    );
    let joint = anchored_kernel_unavailable_reason(&flex_gate_spec(2, true))
        .expect("a score warp beside a joint law has no scalar grid to anchor on");
    assert!(
        joint.contains("scalar law of ONE score") && joint.contains("no scalar grid"),
        "the refusal must name the joint law's missing scalar grid; got {joint}"
    );
}

#[test]
fn exact_flex_row_matches_rigid_closed_form_without_deviations() {
    let family = SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n: 1,
        entry_at_origin: Arc::new(Array1::from_elem(1, false)),
        event: Arc::new(array![1.0]),
        weights: Arc::new(array![1.7]),
        z: Arc::new(array![0.25].insert_axis(Axis(1))),
        score_covariance: unit_score_covariance(),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-6,
        design_entry: DesignMatrix::from(Array2::zeros((1, 1))),
        design_exit: DesignMatrix::from(Array2::zeros((1, 1))),
        design_derivative_exit: DesignMatrix::from(Array2::zeros((1, 1))),
        offset_entry: Arc::new(array![0.2]),
        offset_exit: Arc::new(array![0.4]),
        derivative_offset_exit: Arc::new(array![0.8]),
        marginal_design: DesignMatrix::from(Array2::zeros((1, 0))),
        slope_layout: (DesignMatrix::from(Array2::zeros((1, 0)))).into(),
        score_warp: None,
        link_dev: None,
        time_linear_constraints: None,
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        intercept_warm_starts: None,
    };
    let block_states = vec![
        ParameterBlockState {
            beta: Array1::zeros(1),
            eta: Array1::zeros(1),
        },
        ParameterBlockState {
            beta: Array1::zeros(0),
            eta: Array1::zeros(1),
        },
        ParameterBlockState {
            beta: Array1::zeros(0),
            eta: array![0.6],
        },
    ];
    let q_geom = family
        .row_dynamic_q_values(0, &block_states)
        .expect("row geometry");
    let primary = flex_primary_slices(&family);
    let (nll_exact, grad_exact, hess_exact) = family
        .compute_row_flex_primary_gradient_hessian_exact(0, &block_states, &q_geom, &primary)
        .expect("exact flex row");
    let (nll_rigid, grad_rigid, hess_rigid) = row_primary_closed_form(
        q_geom.q0,
        q_geom.q1,
        q_geom.qd1,
        block_states[2].eta[0],
        family.z[[0, 0]],
        family.shared_slope_covariance_scale(0),
        family.weights[0],
        family.entry_weight(0),
        family.event[0],
        family.derivative_guard,
        family.probit_frailty_scale(),
    )
    .expect("rigid row");

    assert!((nll_exact - nll_rigid).abs() < 1e-10);
    for idx in 0..N_PRIMARY {
        assert!((grad_exact[idx] - grad_rigid[idx]).abs() < 1e-8);
    }
    for i in 0..N_PRIMARY {
        for j in 0..N_PRIMARY {
            assert!((hess_exact[[i, j]] - hess_rigid[i][j]).abs() < 1e-7);
        }
    }
}

/// Build a rigid K=1 survival marginal-slope family whose entry/exit/
/// derivative/marginal/slope designs are all nontrivial dense blocks,
/// so every one of the four primaries `(q0, q1, qd1, g)` is exercised
/// when the kernel reads its designs. `n` rows, `event` per row.
fn oracle_rigid_family(
    n: usize,
    z: &[f64],
    weights: &[f64],
    event: &[f64],
    gaussian_frailty_sd: Option<f64>,
) -> SurvivalMarginalSlopeFamily {
    let z_col = Array2::from_shape_fn((n, 1), |(r, _)| z[r]);
    // Distinct entry/exit/derivative rows so q0 != q1 != qd1.
    let design_entry = Array2::from_shape_fn((n, 1), |(r, _)| {
        0.4 + 0.13 * (r as f64) - 0.05 * (r as f64).cos()
    });
    let design_exit = Array2::from_shape_fn((n, 1), |(r, _)| {
        0.9 + 0.07 * (r as f64) + 0.04 * (r as f64).sin()
    });
    // Strictly positive derivative-exit design so qd1 > 0 (monotone).
    let design_deriv = Array2::from_shape_fn((n, 1), |(r, _)| 1.2 + 0.21 * (r as f64).abs().sqrt());
    SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n,
        entry_at_origin: Arc::new(Array1::from_elem(n, false)),
        event: Arc::new(Array1::from(event.to_vec())),
        weights: Arc::new(Array1::from(weights.to_vec())),
        z: Arc::new(z_col),
        score_covariance: unit_score_covariance(),
        gaussian_frailty_sd,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-8,
        design_entry: DesignMatrix::from(design_entry),
        design_exit: DesignMatrix::from(design_exit),
        design_derivative_exit: DesignMatrix::from(design_deriv),
        offset_entry: Arc::new(Array1::from_shape_fn(n, |r| 0.05 * (r as f64) - 0.2)),
        offset_exit: Arc::new(Array1::from_shape_fn(n, |r| 0.15 - 0.03 * (r as f64))),
        derivative_offset_exit: Arc::new(Array1::from_elem(n, 0.0)),
        marginal_design: DesignMatrix::from(Array2::zeros((n, 0))),
        slope_layout: (DesignMatrix::from(Array2::zeros((n, 0)))).into(),
        score_warp: None,
        link_dev: None,
        time_linear_constraints: None,
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        intercept_warm_starts: None,
    }
}

/// gam#932/#979: INDEPENDENT finite-difference witness for the survival
/// marginal-slope FLEX higher-order tower with NON-ZERO deviation coefficients —
/// the part Arm A (`flex_contracted_tower_matches_independent_rigid_tower_*`)
/// cannot reach, and the part most likely to harbor a shared-input bug.
///
/// The witness re-derives the scalar survival flex row NLL FROM SCRATCH over the
/// primary vector `p = [q0, q1, qd1, g, β_h..., β_w...]`:
///   * the deviation index `index(a, g, z) = a + g·warp(z) + linkdev(a + g·z)`
///     is reconstructed from the RAW basis matrices (`DeviationRuntime::design`),
///     dotted with the coefficients — no production jet / cell-moment code;
///   * the per-timepoint intercept `a(q)` is the calibration root
///     `∫ Φ(−index(a,g,z))·φ(z) dz = Φ(−q)`, solved by an independent secant on
///     a fine composite-Simpson quadrature of the latent normal, with the density
///     normalization `D = |∂F/∂a|` from the same quadrature;
///   * the NLL is assembled from the closed-form survival pieces
///     `w·[logΦ(−η0) − (1−d)logΦ(−η1) − d·logφ(η1) − d·log χ1 − d·logφ(q1)
///        + d·log D1 − d·log qd1]`.
///
/// To DE-RISK the witness (a witness-side re-derivation error would masquerade as
/// a production disagreement), the witness scalar NLL is first self-validated
/// against the production `flex_row_value` at the SAME non-zero β; only
/// then is it finite-differenced (Richardson O(h⁴)) and compared to the
/// production `row_flex_primary_{third,fourth}_contracted_exact`. A planted sign
/// flip on a deviation-touching cross block must leave the band.
#[test]
fn flex_contracted_tower_matches_independent_fd_witness_nonzero_deviation() {
    let score_runtime = test_deviation_runtime();
    let link_runtime = test_link_deviation_runtime();
    let h_dim = score_runtime.basis_dim();
    let w_dim = link_runtime.basis_dim();

    // No frailty ⇒ probit scale = 1 ⇒ the calibration measure is the standard
    // normal latent and the index is unscaled — the regime the witness derives.
    let z_row = 0.3_f64;
    let q0v = -0.25_f64;
    let q1v = 0.7_f64;
    let qd1v = 0.9_f64;
    let gv = 0.4_f64;
    let weight = 0.85_f64;
    let event = 1.0_f64;

    let family = SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n: 1,
        entry_at_origin: Arc::new(Array1::from_elem(1, false)),
        event: Arc::new(array![event]),
        weights: Arc::new(array![weight]),
        z: Arc::new(array![z_row].insert_axis(Axis(1))),
        score_covariance: unit_score_covariance(),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-6,
        design_entry: DesignMatrix::from(Array2::zeros((1, 1))),
        design_exit: DesignMatrix::from(Array2::zeros((1, 1))),
        design_derivative_exit: DesignMatrix::from(Array2::zeros((1, 1))),
        offset_entry: Arc::new(array![q0v]),
        offset_exit: Arc::new(array![q1v]),
        derivative_offset_exit: Arc::new(array![qd1v]),
        marginal_design: DesignMatrix::from(Array2::zeros((1, 0))),
        slope_layout: (DesignMatrix::from(Array2::zeros((1, 0)))).into(),
        score_warp: Some(score_runtime.clone()),
        link_dev: Some(link_runtime.clone()),
        time_linear_constraints: None,
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        intercept_warm_starts: None,
    };
    let primary = flex_primary_slices(&family);
    let p = primary.total;
    let h_range = primary.h.clone().expect("score-warp primary range");
    let w_range = primary.w.clone().expect("link-dev primary range");

    // Small, distinct non-zero deviation coefficients so every basis column
    // carries signal into the derivative chain.
    let beta_h0: Vec<f64> = (0..h_dim)
        .map(|k| 0.04 * ((k as f64 + 1.3).sin()))
        .collect();
    let beta_w0: Vec<f64> = (0..w_dim)
        .map(|k| 0.035 * ((k as f64 + 0.7).cos()))
        .collect();

    // ── Independent basis evaluations (raw design rows · β) ──────────────────
    let warp_eval = |beta_h: &[f64], z: f64| -> f64 {
        let row = score_runtime
            .design(&array![z])
            .expect("score-warp basis row");
        row.row(0).iter().zip(beta_h).map(|(b, c)| b * c).sum()
    };
    let linkdev_eval = |beta_w: &[f64], u: f64| -> f64 {
        let row = link_runtime.design(&array![u]).expect("link-dev basis row");
        row.row(0).iter().zip(beta_w).map(|(b, c)| b * c).sum()
    };
    // Survival deviation index inside Φ: a + g·z + g·warp(z) + linkdev(a + g·z).
    // The rigid slope term `g·z` is explicit: the score-warp value basis is a
    // pure DEVIATION (identity excluded — deviation_runtime.rs documents "zero
    // coefficients mean the identity map"), and production adds the rigid `b·z`
    // separately in the denested cell coefficient. Omitting it here left an
    // odd-in-z residual that the φ(z)-weighted calibration mostly absorbed into
    // the intercept, surfacing as a ~8.4e-4 self-validation gap.
    let index = |a: f64, g: f64, beta_h: &[f64], beta_w: &[f64], z: f64| -> f64 {
        a + g * z + g * warp_eval(beta_h, z) + linkdev_eval(beta_w, a + g * z)
    };
    // Witness-exact standard-normal primitives (`libm::erfc`, no piecewise
    // rational approximation). The intercept density `d1 = |∂F/∂a|` is taken by
    // a central FD with ε = 1e-6, which divides any error in `F` by 2ε = 2e-6;
    // production's `normal_cdf` carries an ~5e-12 oscillating approximation
    // error, so `F(a±ε)` inherit independent ~5e-12 perturbations whose FD is
    // ~4e-6 — exactly the residual `d1` gap (and hence the `ln d1` term left a
    // ~1.3e-5 self-validation gap, #979). Routing the calibration and the
    // survival log-CDF through ulp-accurate `erfc` removes that amplified noise.
    fn wnorm_cdf(x: f64) -> f64 {
        0.5 * libm::erfc(-x / std::f64::consts::SQRT_2)
    }
    fn wnorm_pdf(x: f64) -> f64 {
        (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
    }
    // ── The witness' own cells ──
    // Between the warp's knots and the crossings `z = (τ − a)/g` of the link's, the index is one
    // polynomial in `z`, which Simpson's rule integrates to round-off. A cell reads both deviations'
    // polynomials at its midpoint. The infinite tails end at ±8, where `φ` has decayed.
    type Polynomial = crate::bms::deviation_runtime::LocalPolynomial<6>;
    let cells = |a: f64, g: f64, beta_h: &[f64], beta_w: &[f64]| -> Vec<(f64, f64, Polynomial, Polynomial)> {
        let mut edges = vec![-8.0, 8.0];
        edges.extend(score_runtime.breakpoints());
        edges.extend(link_runtime.breakpoints().iter().map(|knot| (knot - a) / g));
        edges.retain(|z| (-8.0..=8.0).contains(z));
        edges.sort_by(f64::total_cmp);
        edges.dedup();
        edges
            .windows(2)
            .map(|ends| {
                let middle = 0.5 * (ends[0] + ends[1]);
                let warp = score_runtime
                    .local_polynomial_at(ArrayView1::from(beta_h), middle)
                    .expect("the warp's polynomial");
                let link = link_runtime
                    .local_polynomial_at(ArrayView1::from(beta_w), a + g * middle)
                    .expect("the deviation's polynomial");
                (ends[0], ends[1], warp, link)
            })
            .collect()
    };
    let value = |p: &Polynomial, x: f64| {
        p.coefficients.iter().rev().fold(0.0_f64, |sum, c| sum * (x - p.left) + c)
    };
    let slope = |p: &Polynomial, x: f64| {
        (1..6).rev().fold(0.0_f64, |sum, k: usize| sum * (x - p.left) + k as f64 * p.coefficients[k])
    };
    let cell_index = |a: f64, g: f64, warp: &Polynomial, link: &Polynomial, z: f64| {
        a + g * z + g * value(warp, z) + value(link, a + g * z)
    };
    // Composite Simpson of `f` over a single (possibly infinite) cell, clamped to
    // [-8, 8]; `sub` even subintervals so every cell is integrated to round-off for
    // the smooth single-cubic·φ integrand.
    let cell_simpson = |left: f64, right: f64, sub: usize, f: &dyn Fn(f64) -> f64| -> f64 {
        let lo = left.max(-8.0_f64);
        let hi = right.min(8.0_f64);
        if !(hi > lo) {
            return 0.0;
        }
        let m = sub; // even
        let h = (hi - lo) / m as f64;
        let mut acc = 0.0_f64;
        for k in 0..=m {
            let z = lo + h * k as f64;
            let coef = if k == 0 || k == m {
                1.0
            } else if k % 2 == 1 {
                4.0
            } else {
                2.0
            };
            acc += coef * f(z);
        }
        acc * h / 3.0
    };
    // Calibration F(a) = ∑cells ∫_cell Φ(−η(z)) φ(z) dz − Φ(−q).
    let calibration = |a: f64, q: f64, g: f64, beta_h: &[f64], beta_w: &[f64]| -> f64 {
        let mut acc = 0.0_f64;
        for (left, right, warp, link) in &cells(a, g, beta_h, beta_w) {
            acc += cell_simpson(*left, *right, 1024, &|z| {
                wnorm_cdf(-cell_index(a, g, warp, link, z)) * wnorm_pdf(z)
            });
        }
        acc - wnorm_cdf(-q)
    };
    // Intercept root + density normalization D = |∂F/∂a|.
    let solve_intercept = |q: f64, g: f64, beta_h: &[f64], beta_w: &[f64]| -> (f64, f64) {
        let f = |a: f64| calibration(a, q, g, beta_h, beta_w);
        // Monotone in a; secant from two seeds around the rigid closed form.
        let c = (1.0 + g * g).sqrt();
        let mut a0 = q * c - 0.5;
        let mut a1 = q * c + 0.5;
        let mut f0 = f(a0);
        for _ in 0..200 {
            let f1 = f(a1);
            if (f1 - f0).abs() <= f64::MIN_POSITIVE {
                break;
            }
            let a2 = a1 - f1 * (a1 - a0) / (f1 - f0);
            a0 = a1;
            f0 = f1;
            a1 = a2;
            if (a1 - a0).abs() <= 1e-13 {
                break;
            }
        }
        let a = a1;
        // Density D = |∂F/∂a| = ∑cells ∫_cell φ(η(z))·(1 + w′(a + g·z))·φ(z) dz.
        let mut acc = 0.0_f64;
        for (left, right, warp, link) in &cells(a, g, beta_h, beta_w) {
            acc += cell_simpson(*left, *right, 1024, &|z| {
                wnorm_pdf(cell_index(a, g, warp, link, z))
                    * (1.0 + slope(link, a + g * z))
                    * wnorm_pdf(z)
            });
        }
        let d = acc.abs();
        (a, d)
    };
    // linkdev'(u) from the link runtime's analytic first-derivative design —
    // the EXACT slope of the link deviation, no finite difference.
    let linkdev_prime_eval = |beta_w: &[f64], u: f64| -> f64 {
        let row = link_runtime
            .first_derivative_design(&array![u])
            .expect("link-dev first-derivative basis row");
        row.row(0).iter().zip(beta_w).map(|(b, c)| b * c).sum()
    };
    // χ1 = ∂η1/∂a at the observed node. The index is
    // a + g·z + g·warp(z) + linkdev(a + g·z), so ∂/∂a = 1 + linkdev'(a + g·z)
    // exactly. An earlier eps=1e-6 central FD here inherited the same amplified
    // ~5e-11 cancellation noise #979 removed from the intercept density: each
    // index value carries ~1e-16 absolute round-off, the FD divides the
    // difference by 2eps=2e-6, and the third-order witness stencils then
    // multiply that floor by ~1/h³≈5e7. Taking the slope analytically removes
    // that amplified noise so the witness third derivatives are limited only by
    // the (Richardson-extrapolated) truncation of the scalar NLL itself.
    let observed_eta_chi = |a: f64, g: f64, beta_h: &[f64], beta_w: &[f64]| -> (f64, f64) {
        let eta = index(a, g, beta_h, beta_w, z_row);
        let chi = 1.0 + linkdev_prime_eval(beta_w, a + g * z_row);
        (eta, chi)
    };
    // Independent scalar survival flex row NLL over the primary vector.
    let witness_nll = |pv: &[f64]| -> f64 {
        let q0 = pv[primary.q0];
        let q1 = pv[primary.q1];
        let qd1 = pv[primary.qd1];
        let g = pv[primary.g];
        let beta_h: Vec<f64> = h_range.clone().map(|i| pv[i]).collect();
        let beta_w: Vec<f64> = w_range.clone().map(|i| pv[i]).collect();
        let (a0, _) = solve_intercept(q0, g, &beta_h, &beta_w);
        let (a1, d1) = solve_intercept(q1, g, &beta_h, &beta_w);
        let (eta0, _) = observed_eta_chi(a0, g, &beta_h, &beta_w);
        let (eta1, chi1) = observed_eta_chi(a1, g, &beta_h, &beta_w);
        let log_surv0 = wnorm_cdf(-eta0).ln();
        let log_surv1 = wnorm_cdf(-eta1).ln();
        let tau_ln = std::f64::consts::TAU.ln();
        let log_phi_eta1 = -0.5 * (eta1 * eta1 + tau_ln);
        let log_phi_q1 = -0.5 * (q1 * q1 + tau_ln);
        weight
            * (log_surv0
                - (1.0 - event) * log_surv1
                - event * log_phi_eta1
                - event * chi1.ln()
                - event * log_phi_q1
                + event * d1.ln()
                - event * qd1.ln())
    };

    // Base primary point with NON-ZERO deviation coefficients.
    let mut p0 = vec![0.0_f64; p];
    p0[primary.q0] = q0v;
    p0[primary.q1] = q1v;
    p0[primary.qd1] = qd1v;
    p0[primary.g] = gv;
    for (k, i) in h_range.clone().enumerate() {
        p0[i] = beta_h0[k];
    }
    for (k, i) in w_range.clone().enumerate() {
        p0[i] = beta_w0[k];
    }

    // ── De-risk: witness scalar NLL must match the production scalar value ───
    let block_states = vec![
        ParameterBlockState {
            beta: Array1::zeros(1),
            eta: array![0.0],
        },
        ParameterBlockState {
            beta: Array1::zeros(0),
            eta: array![0.0],
        },
        ParameterBlockState {
            beta: Array1::zeros(0),
            eta: array![gv],
        },
        ParameterBlockState {
            beta: Array1::from(beta_h0.clone()),
            eta: array![0.0],
        },
        ParameterBlockState {
            beta: Array1::from(beta_w0.clone()),
            eta: array![0.0],
        },
    ];
    let prod_value = family
        .flex_row_value(0, &block_states)
        .expect("production flex row value");
    let wit_value = witness_nll(&p0);
    assert!(
        (prod_value - wit_value).abs() <= 1e-7 * prod_value.abs().max(1.0),
        "witness re-derivation disagrees with production scalar NLL: witness {wit_value:+.10e} vs production {prod_value:+.10e} \
         (this is a witness-side error to fix BEFORE trusting the FD jets, NOT a production bug)"
    );

    // ── Richardson central differences of the witness scalar NLL ────────────
    let central = |axes: &[(usize, usize)], h: f64| -> f64 {
        fn stencil(order: usize) -> &'static [(i64, f64)] {
            match order {
                1 => &[(-1, -0.5), (1, 0.5)],
                2 => &[(-1, 1.0), (0, -2.0), (1, 1.0)],
                3 => &[(-2, -0.5), (-1, 1.0), (1, -1.0), (2, 0.5)],
                4 => &[(-2, 1.0), (-1, -4.0), (0, 6.0), (1, -4.0), (2, 1.0)],
                _ => &[(0, 1.0)],
            }
        }
        fn walk(
            stencils: &[(usize, &'static [(i64, f64)])],
            h: f64,
            coeff_acc: f64,
            point: &mut Vec<f64>,
            f: &dyn Fn(&[f64]) -> f64,
        ) -> f64 {
            match stencils.split_first() {
                None => coeff_acc * f(point),
                Some((&(idx, st), rest)) => {
                    let mut acc = 0.0;
                    let saved = point[idx];
                    for &(off, c) in st {
                        point[idx] = saved + (off as f64) * h;
                        acc += walk(rest, h, coeff_acc * c, point, f);
                    }
                    point[idx] = saved;
                    acc
                }
            }
        }
        // Coalesce repeated axes before building stencils. A coordinate that
        // appears as two separate order-1 entries would be differenced by
        // COMPOSING two independent ±h shifts, i.e. 0.25·[f(x+2h) − 2f(x) +
        // f(x−2h)] — a second difference at the DOUBLED step 2h, whose leading
        // O(h²) truncation is ~16× that of the compact 3-point order-2 stencil
        // [(-1,1),(0,-2),(1,1)] at step h. Richardson extrapolation cancels the
        // leading term in both cases, but the residual O(h⁴) constant inherits
        // the same blow-up, so a cross-derivative that hits one axis twice
        // (e.g. the ∂³/∂g²∂β_w block, axes [(g,1),(β_w,1),(g,1)]) drifts far
        // enough to break the tight third-order gate while every all-distinct
        // block stays well inside it. Summing the orders of repeated indices
        // keeps each coordinate on its tightest single stencil at step h, so
        // the witness is a faithful ground truth for repeated-axis blocks too.
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(axes.len());
        for &(idx, ord) in axes {
            if let Some(slot) = merged.iter_mut().find(|(i, _)| *i == idx) {
                slot.1 += ord;
            } else {
                merged.push((idx, ord));
            }
        }
        let mut total_order = 0usize;
        let stencils: Vec<(usize, &'static [(i64, f64)])> = merged
            .iter()
            .map(|&(idx, ord)| {
                total_order += ord;
                (idx, stencil(ord))
            })
            .collect();
        let mut point = p0.clone();
        let raw = walk(&stencils, h, 1.0, &mut point, &witness_nll);
        raw / h.powi(total_order as i32)
    };
    let central_rich = |axes: &[(usize, usize)], h: f64| -> f64 {
        let coarse = central(axes, h);
        let fine = central(axes, h * 0.5);
        (4.0 * fine - coarse) / 3.0
    };

    // The deviation axes the witness must witness (q, g, and a β_h / β_w coord).
    let q0i = primary.q0;
    let gi = primary.g;
    let hi0 = h_range.start;
    let wi0 = w_range.start;

    // Embed a unit direction along a single primary axis.
    let unit = |idx: usize| -> Array1<f64> {
        let mut d = Array1::zeros(p);
        d[idx] = 1.0;
        d
    };

    let q_geom = family
        .row_dynamic_q_values(0, &block_states)
        .expect("diagnostic q geometry");
    let (_, _, prod_hess) = family
        .compute_row_flex_primary_gradient_hessian_exact(0, &block_states, &q_geom, &primary)
        .expect("diagnostic production flex hessian");
    let witness_h_gw = central_rich(&[(gi, 1), (wi0, 1)], 6e-3);
    eprintln!(
        "#932 diagnostic base hess[g,w0]: production {:+.6e} witness {:+.6e}",
        prod_hess[[gi, wi0]],
        witness_h_gw
    );
    // gam#1454 regression: the BASE intercept Hessian must match an independent
    // gradient-FD witness at [g, w0] BEFORE the directional third is even asked
    // — the owner's decisive localizer (a base mismatch means the directional
    // third merely inherits it). If the moving edges' share of it regresses, this
    // fires pointing at the base Hessian rather than the directional chain.
    {
        let want = witness_h_gw;
        let got = prod_hess[[gi, wi0]];
        let scale = want.abs().max(1.0);
        assert!(
            (got - want).abs() <= 5e-3 * scale + 1e-6,
            "gam#1454 base hess[g,w0] production {got:+.6e} != gradient-FD witness {want:+.6e} \
             (base intercept moving-boundary flux missing/incorrect; the directional third \
             cannot be correct while the base Hessian it differentiates is off)"
        );
    }
    // ── Third order: production D_dir H[u,v] vs witness ∂³ along (u,v,dir) ───
    // Contract along the slope axis g; check cross blocks touching the
    // deviation coordinates (the channels Arm A cannot reach).
    let third = family
        .flex_row_third(0, &block_states, &unit(gi))
        .expect("production third contracted (nonzero deviation)");
    let third_checks = [(q0i, hi0), (gi, wi0), (hi0, wi0), (q0i, wi0)];
    for &(u, v) in &third_checks {
        let want = central_rich(&[(u, 1), (v, 1), (gi, 1)], 6e-3);
        let got = third[[u, v]];
        let scale = want.abs().max(1.0);
        assert!(
            (got - want).abs() <= 5e-3 * scale + 1e-6,
            "third[{u},{v}] (contract g) production {got:+.6e} != independent FD witness {want:+.6e}"
        );
    }
    // Planted sign-flip tripwire on a deviation-touching cross block.
    {
        let want = central_rich(&[(q0i, 1), (wi0, 1), (gi, 1)], 6e-3);
        if want.abs() > 1e-5 {
            let flipped = -third[[q0i, wi0]];
            assert!(
                (flipped - want).abs() > 5e-3 * want.abs().max(1.0) + 1e-6,
                "independent FD witness failed to reject a planted (q0, β_w) sign flip: flipped {flipped:+.6e} vs witness {want:+.6e}"
            );
        }
    }

    // ── Fourth order: production D_u D_v H[p,q] vs witness ∂⁴ ────────────────
    let fourth = family
        .flex_row_fourth(0, &block_states, &unit(gi), &unit(wi0))
        .expect("production fourth contracted (nonzero deviation)");
    let fourth_checks = [(q0i, gi), (q0i, hi0), (gi, hi0)];
    for &(u, v) in &fourth_checks {
        let want = central_rich(&[(u, 1), (v, 1), (gi, 1), (wi0, 1)], 9e-3);
        let got = fourth[[u, v]];
        let scale = want.abs().max(1.0);
        assert!(
            (got - want).abs() <= 2e-2 * scale + 1e-5,
            "fourth[{u},{v}] (contract g,β_w) production {got:+.6e} != independent FD witness {want:+.6e}"
        );
    }
}

mod time_wiggle_and_psi_derivatives;
mod anchor_history_2983;
mod resolve_start_2926;

/// gam#2938: the survival likelihood reads a Gaussian-shift frailty only through the
/// observed slope `s(σ)·g`, `s(σ) = 1/√(1+σ²)`. Rescaling the slope by
/// `c = s(σ₀)/s(σ₁)` undoes a move `σ₀ ↦ σ₁` to rounding, while the same slope at the
/// new σ does not, so wherever the slope can rescale the likelihood does not identify σ.
#[test]
fn the_survival_likelihood_reads_a_frailty_only_through_the_observed_slope_2938() {
    let n = 6;
    let marginal_design =
        Array2::from_shape_fn((n, 2), |(i, j)| if j == 0 { 1.0 } else { -0.5 + 0.2 * i as f64 });
    let marginal_beta = array![0.35, -0.1];
    let slope = Array1::from_shape_fn(n, |i| 0.4 - 0.15 * i as f64);
    let family = |sigma: f64| SurvivalMarginalSlopeFamily {
        jeffreys_armed: false,
        latent_law: None,
        n,
        entry_at_origin: Arc::new(Array1::from_elem(n, false)),
        event: Arc::new(Array1::from_shape_fn(n, |i| (i % 2) as f64)),
        weights: Arc::new(Array1::ones(n)),
        z: Arc::new(Array1::from_shape_fn(n, |i| -1.0 + 0.4 * i as f64).insert_axis(Axis(1))),
        score_covariance: unit_score_covariance(),
        gaussian_frailty_sd: Some(sigma),
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-6,
        design_entry: DesignMatrix::from(Array2::zeros((n, 1))),
        design_exit: DesignMatrix::from(Array2::zeros((n, 1))),
        design_derivative_exit: DesignMatrix::from(Array2::ones((n, 1))),
        offset_entry: Arc::new(Array1::from_shape_fn(n, |i| -0.6 + 0.1 * i as f64)),
        offset_exit: Arc::new(Array1::from_shape_fn(n, |i| 0.1 + 0.1 * i as f64)),
        derivative_offset_exit: Arc::new(Array1::from_elem(n, 0.9)),
        marginal_design: DesignMatrix::from(marginal_design.clone()),
        slope_layout: (DesignMatrix::from(Array2::ones((n, 1)))).into(),
        score_warp: None,
        link_dev: None,
        time_linear_constraints: None,
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        intercept_warm_starts: None,
    };
    let states = |slope: &Array1<f64>| {
        vec![
            ParameterBlockState {
                beta: array![0.0],
                eta: Array1::zeros(n),
            },
            ParameterBlockState {
                beta: marginal_beta.clone(),
                eta: marginal_design.dot(&marginal_beta),
            },
            ParameterBlockState {
                beta: array![0.0],
                eta: slope.clone(),
            },
        ]
    };
    let scale = |sigma: f64| 1.0 / (1.0 + sigma * sigma).sqrt();
    let log_likelihood = |sigma: f64, slope: &Array1<f64>| {
        family(sigma)
            .evaluate(&states(slope))
            .expect("the survival row program evaluates")
            .log_likelihood
    };
    let base = log_likelihood(0.5, &slope);
    for sigma in [0.0, 1.5, 4.0] {
        let c = scale(0.5) / scale(sigma);
        let rescaled = log_likelihood(sigma, &slope.mapv(|g| c * g));
        assert!(
            (rescaled - base).abs() <= 1e-12 * base.abs(),
            "σ = {sigma}: the rescaled slope must reproduce the likelihood at σ = 0.5, \
             {rescaled:.17e} against {base:.17e}"
        );
        let unscaled = log_likelihood(sigma, &slope);
        assert!(
            (unscaled - base).abs() > 1e-6,
            "fixture invariant: σ = {sigma} must move the likelihood of an unscaled slope, \
             {unscaled:.17e} against {base:.17e}"
        );
    }
}

#[test]
fn censored_rows_still_reject_invalid_time_derivative() {
    let family = SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n: 1,
        entry_at_origin: Arc::new(Array1::from_elem(1, false)),
        event: Arc::new(array![0.0]),
        weights: Arc::new(array![1.0]),
        z: Arc::new(array![0.0].insert_axis(Axis(1))),
        score_covariance: unit_score_covariance(),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-4,
        design_entry: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::zeros((1, 1)),
        )),
        design_exit: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::zeros((1, 1)),
        )),
        design_derivative_exit: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::ones((1, 1)),
        )),
        offset_entry: Arc::new(Array1::zeros(1)),
        offset_exit: Arc::new(Array1::zeros(1)),
        derivative_offset_exit: Arc::new(Array1::from_elem(1, 1e-6)),
        marginal_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::zeros((1, 0)),
        )),
        slope_layout: (DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::zeros((1, 0)),
        )))
        .into(),
        score_warp: None,
        link_dev: None,
        time_linear_constraints: None,
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        intercept_warm_starts: None,
    };
    let block_states = vec![
        ParameterBlockState {
            beta: array![0.0],
            eta: array![0.0],
        },
        ParameterBlockState {
            beta: Array1::zeros(0),
            eta: array![0.0],
        },
        ParameterBlockState {
            beta: Array1::zeros(0),
            eta: array![0.0],
        },
    ];

    let err = family
        .compute_row_primary_gradient_hessian_uncached(0, &block_states)
        .expect_err("censored rows must still enforce the time-derivative domain");
    assert!(
        err.contains("monotonicity violated at row 0"),
        "unexpected error: {err}"
    );
}

fn standard_test_time_wiggle() -> (Array1<f64>, usize, usize) {
    let knots = array![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let degree = 3usize;
    let ncols = time_wiggle_basis_ncols(&knots, degree).expect("timewiggle basis width");
    (knots, degree, ncols)
}

#[test]
fn time_block_feasible_step_stays_inside_derivative_guard() {
    let family = SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n: 1,
        entry_at_origin: Arc::new(Array1::from_elem(1, false)),
        event: Arc::new(array![0.0]),
        weights: Arc::new(array![1.0]),
        z: Arc::new(array![0.0].insert_axis(Axis(1))),
        score_covariance: unit_score_covariance(),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-4,
        design_entry: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[
            0.0, 0.0
        ]])),
        design_exit: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[
            0.0, 0.0
        ]])),
        design_derivative_exit: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            array![[1.0, 0.0]],
        )),
        offset_entry: Arc::new(array![0.0]),
        offset_exit: Arc::new(array![0.0]),
        derivative_offset_exit: Arc::new(array![0.2]),
        marginal_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::zeros((1, 0)),
        )),
        slope_layout: (DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::zeros((1, 0)),
        )))
        .into(),
        score_warp: None,
        link_dev: None,
        time_linear_constraints: time_derivative_guard_constraints(
            &DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[
                1.0, 0.0
            ]])),
            &array![0.2],
            1e-4,
        )
        .expect("time derivative guard constraints"),
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        intercept_warm_starts: None,
    };
    let states = vec![
        ParameterBlockState {
            beta: array![0.0, 0.0],
            eta: array![0.0],
        },
        ParameterBlockState {
            beta: Array1::zeros(0),
            eta: array![0.0],
        },
        ParameterBlockState {
            beta: Array1::zeros(0),
            eta: array![0.0],
        },
    ];
    let alpha = family
        .max_feasible_step_size(&states, 0, &array![-1.0, 0.0])
        .expect("time step ceiling")
        .expect("time step should be bounded");
    // Starting at beta=[0,0] with derivative q' = design·beta + offset = 0.2,
    // far above the 1e-4 guard. Stepping along [-1, 0] drives q' toward the
    // guard; the largest feasible α satisfies -α + 0.2 = 1e-4, i.e. α ≈ 0.1999,
    // and the shared `feasible_step_fraction` lands the clipped step ON that
    // face (no retreat), so the row can enter the active-set solver's working
    // face on the next cycle (gam#2695, gam#2714).
    assert!(
        alpha > 0.0 && alpha < 1.0,
        "expected a clipped step, got {alpha}"
    );
    assert!(
        (alpha - 0.1999).abs() <= 1e-12,
        "the clipped fraction is the exact ratio to the face, got {alpha}"
    );
    let feasible = &states[0].beta + &(array![-1.0, 0.0] * alpha);
    let slack = family
        .time_linear_constraints
        .as_ref()
        .expect("constraints")
        .a
        .row(0)
        .dot(&feasible)
        - family
            .time_linear_constraints
            .as_ref()
            .expect("constraints")
            .b[0];
    assert!(
        slack.abs() <= 1e-12 && slack >= -gam_problem::PRIMAL_FEASIBILITY_TOL,
        "the clipped step lands on the face within round-off and inside the contract band; \
         slack={slack:e}"
    );
}

fn rel_diff_array2_survival(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    let mut max = 0.0f64;
    for ((i, j), &av) in a.indexed_iter() {
        let bv = b[[i, j]];
        let d = (av - bv).abs() / bv.abs().max(1.0);
        if d > max {
            max = d;
        }
    }
    max
}

/// Multi-row test family with non-empty marginal/slope designs but no
/// score_warp / link_dev / time_wiggle.
fn make_block_psi_test_family(n: usize) -> SurvivalMarginalSlopeFamily {
    let event: Array1<f64> =
        Array1::from_iter((0..n).map(|i| if (i * 31 + 7) % 5 >= 3 { 1.0 } else { 0.0 }));
    let weights: Array1<f64> =
        Array1::from_iter((0..n).map(|i| 0.5 + ((i * 13 + 4) % 5) as f64 * 0.1));
    let z: Array1<f64> = Array1::from_iter(
        (0..n).map(|i| -1.0 + 2.0 * (((i * 17 + 5) % n) as f64 + 0.5) / (n as f64)),
    );
    let offset_entry: Array1<f64> = Array1::from_iter(
        (0..n).map(|i| -0.4 + 0.7 * (((i * 11 + 3) % n) as f64 + 0.5) / (n as f64)),
    );
    let offset_exit: Array1<f64> = Array1::from_iter(
        (0..n).map(|i| 0.1 + 0.6 * (((i * 19 + 7) % n) as f64 + 0.5) / (n as f64)),
    );
    let derivative_offset_exit: Array1<f64> =
        Array1::from_iter((0..n).map(|i| 0.5 + 0.05 * ((i * 23 + 1) % 3) as f64));
    // Single-column marginal/slope designs with row-varying entries.
    let marginal_design = Array2::from_shape_fn((n, 1), |(i, _)| {
        0.3 + 0.4 * (((i * 29 + 11) % n) as f64) / (n as f64)
    });
    let slope_design = Array2::from_shape_fn((n, 1), |(i, _)| {
        0.2 + 0.5 * (((i * 37 + 9) % n) as f64) / (n as f64)
    });
    SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n,
        entry_at_origin: Arc::new(Array1::from_elem(n, false)),
        event: Arc::new(event),
        weights: Arc::new(weights),
        z: Arc::new(z.insert_axis(Axis(1))),
        score_covariance: unit_score_covariance(),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-6,
        design_entry: DesignMatrix::from(Array2::zeros((n, 0))),
        design_exit: DesignMatrix::from(Array2::zeros((n, 0))),
        design_derivative_exit: DesignMatrix::from(Array2::zeros((n, 0))),
        offset_entry: Arc::new(offset_entry),
        offset_exit: Arc::new(offset_exit),
        derivative_offset_exit: Arc::new(derivative_offset_exit),
        marginal_design: DesignMatrix::from(marginal_design),
        slope_layout: (DesignMatrix::from(slope_design)).into(),
        score_warp: None,
        link_dev: None,
        time_linear_constraints: None,
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        intercept_warm_starts: None,
    }
}

fn block_psi_test_block_states(
    family: &SurvivalMarginalSlopeFamily,
    m_beta: f64,
    g_beta: f64,
) -> Vec<ParameterBlockState> {
    let n = family.n;
    let m_design = family.marginal_design.to_dense().to_owned();
    let g_design = family
        .slope_layout
        .coefficient_design()
        .to_dense()
        .to_owned();
    let m_eta = m_design.dot(&array![m_beta]);
    let g_eta = g_design.dot(&array![g_beta]);
    vec![
        ParameterBlockState {
            beta: Array1::zeros(0),
            eta: Array1::zeros(n),
        },
        ParameterBlockState {
            beta: array![m_beta],
            eta: m_eta,
        },
        ParameterBlockState {
            beta: array![g_beta],
            eta: g_eta,
        },
    ]
}

fn make_flex_no_wiggle_test_family(n: usize) -> SurvivalMarginalSlopeFamily {
    let score_runtime = test_deviation_runtime();
    let event: Array1<f64> =
        Array1::from_iter((0..n).map(|i| if (i * 31 + 7) % 5 >= 3 { 1.0 } else { 0.0 }));
    let weights: Array1<f64> =
        Array1::from_iter((0..n).map(|i| 0.5 + ((i * 13 + 4) % 5) as f64 * 0.1));
    let z: Array1<f64> = Array1::from_iter(
        (0..n).map(|i| -1.0 + 2.0 * (((i * 17 + 5) % n) as f64 + 0.5) / (n as f64)),
    );
    let offset_entry: Array1<f64> = Array1::from_iter(
        (0..n).map(|i| -0.4 + 0.7 * (((i * 11 + 3) % n) as f64 + 0.5) / (n as f64)),
    );
    let offset_exit: Array1<f64> = Array1::from_iter(
        (0..n).map(|i| 0.1 + 0.6 * (((i * 19 + 7) % n) as f64 + 0.5) / (n as f64)),
    );
    let derivative_offset_exit: Array1<f64> =
        Array1::from_iter((0..n).map(|i| 0.5 + 0.05 * ((i * 23 + 1) % 3) as f64));
    let marginal_design = Array2::from_shape_fn((n, 1), |(i, _)| {
        0.3 + 0.4 * (((i * 29 + 11) % n) as f64) / (n as f64)
    });
    let slope_design = Array2::from_shape_fn((n, 1), |(i, _)| {
        0.2 + 0.5 * (((i * 37 + 9) % n) as f64) / (n as f64)
    });
    SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n,
        entry_at_origin: Arc::new(Array1::from_elem(n, false)),
        event: Arc::new(event),
        weights: Arc::new(weights),
        z: Arc::new(z.insert_axis(Axis(1))),
        score_covariance: unit_score_covariance(),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-6,
        design_entry: DesignMatrix::from(Array2::zeros((n, 0))),
        design_exit: DesignMatrix::from(Array2::zeros((n, 0))),
        design_derivative_exit: DesignMatrix::from(Array2::zeros((n, 0))),
        offset_entry: Arc::new(offset_entry),
        offset_exit: Arc::new(offset_exit),
        derivative_offset_exit: Arc::new(derivative_offset_exit),
        marginal_design: DesignMatrix::from(marginal_design),
        slope_layout: (DesignMatrix::from(slope_design)).into(),
        score_warp: Some(score_runtime),
        link_dev: None,
        time_linear_constraints: None,
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        intercept_warm_starts: None,
    }
}

fn flex_no_wiggle_test_block_states(
    family: &SurvivalMarginalSlopeFamily,
) -> Vec<ParameterBlockState> {
    let n = family.n;
    let m_design = family.marginal_design.to_dense().to_owned();
    let g_design = family
        .slope_layout
        .coefficient_design()
        .to_dense()
        .to_owned();
    let m_beta = 0.15_f64;
    let g_beta = 0.25_f64;
    let m_eta = m_design.dot(&array![m_beta]);
    let g_eta = g_design.dot(&array![g_beta]);
    let score_dim = family
        .score_warp
        .as_ref()
        .map(|w| w.basis_dim())
        .unwrap_or(0);
    vec![
        ParameterBlockState {
            beta: Array1::zeros(0),
            eta: Array1::zeros(n),
        },
        ParameterBlockState {
            beta: array![m_beta],
            eta: m_eta,
        },
        ParameterBlockState {
            beta: array![g_beta],
            eta: g_eta,
        },
        ParameterBlockState {
            beta: Array1::zeros(score_dim),
            eta: Array1::zeros(n),
        },
    ]
}

/// #932. On forty rows, whose scores cross the warp's cells: `D_β H[v]` against a resolving central
/// difference of the dense joint Hessian, and `D²_β H[u, v]` against a resolving central
/// difference of `D_β H[v]` along `u`. Small nonzero score-warp coefficients make the warp
/// columns carry curvature.
#[test]
fn flex_no_wiggle_beta_hessian_directional_derivatives_match_finite_difference_932() {
    let family = make_flex_no_wiggle_test_family(40);
    let base_states = flex_no_wiggle_test_block_states(&family);
    let score_dim = base_states[3].beta.len();
    let beta = Array1::from_shape_fn(2 + score_dim, |i| match i {
        0 => base_states[1].beta[0],
        1 => base_states[2].beta[0],
        _ if i % 2 == 0 => 0.02,
        _ => -0.02,
    });
    let marginal_design = family.marginal_design.to_dense().to_owned();
    let slope_design = family
        .slope_layout
        .coefficient_design()
        .to_dense()
        .to_owned();
    let states_at = |beta: &Array1<f64>| -> Vec<ParameterBlockState> {
        let marginal_beta = beta.slice(s![0..1]).to_owned();
        let slope_beta = beta.slice(s![1..2]).to_owned();
        vec![
            base_states[0].clone(),
            ParameterBlockState {
                eta: marginal_design.dot(&marginal_beta),
                beta: marginal_beta,
            },
            ParameterBlockState {
                eta: slope_design.dot(&slope_beta),
                beta: slope_beta,
            },
            ParameterBlockState {
                beta: beta.slice(s![2..]).to_owned(),
                eta: base_states[3].eta.clone(),
            },
        ]
    };
    let states = states_at(&beta);
    assert!(family.effective_flex_active(&states).unwrap());
    assert!(!family.flex_timewiggle_active());
    let label = "flex no-wiggle";
    let u = Array1::from_shape_fn(beta.len(), |i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.45);
    let v = Array1::from_shape_fn(beta.len(), |i| ((i * 5 + 1) % 13) as f64 / 13.0 - 0.5);
    let h = 1e-3;
    let gate = |what: &str, analytic: &Array2<f64>, at: &dyn Fn(f64) -> Array2<f64>| {
        let coarse = (at(h) - at(-h)) / (2.0 * h);
        let fine = (at(0.5 * h) - at(-0.5 * h)) / h;
        let scale = analytic
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()))
            .max(1e-12);
        assert!(
            scale > 1e-6,
            "{label}: {what} carries no curvature on this fixture ({scale:.3e}), so the \
             comparison would pass on zeros"
        );
        for ((index, &want), (&c, &f)) in analytic
            .indexed_iter()
            .zip(coarse.iter().zip(fine.iter()))
        {
            let value = (4.0 * f - c) / 3.0;
            let uncertainty = (f - c).abs() / 3.0;
            let denominator = scale.max(want.abs()).max(value.abs());
            assert!(
                uncertainty <= 0.05 * denominator,
                "{label}: {what}{index:?}: the difference oracle did not resolve \
                 (value={value:.6e}, uncertainty={uncertainty:.3e})"
            );
            assert!(
                (want - value).abs() <= 1e-5 * denominator + 4.0 * uncertainty,
                "{label}: {what}{index:?}: analytic={want:.9e} fd={value:.9e} \
                 uncertainty={uncertainty:.3e} scale={scale:.3e}"
            );
        }
    };
    let first = family
        .exact_newton_joint_hessian_directional_derivative(&states, &v)
        .expect("D_beta H[v]")
        .expect("the flex arm publishes D_beta H");
    gate("D_beta H[v]", &first, &|t| {
        family
            .exact_newton_joint_hessian(&states_at(&(&beta + &(&v * t))))
            .expect("joint Hessian")
            .expect("survival marginal-slope publishes an explicit joint Hessian")
    });
    let second = family
        .exact_newton_joint_hessiansecond_directional_derivative(&states, &u, &v)
        .expect("D2_beta H[u, v]")
        .expect("the flex arm publishes D2_beta H");
    gate("D2_beta H[u, v]", &second, &|t| {
        family
            .exact_newton_joint_hessian_directional_derivative(&states_at(&(&beta + &(&u * t))), &v)
            .expect("displaced D_beta H[v]")
            .expect("the flex arm publishes D_beta H")
    });
}

/// Block states of the flex no-wiggle fixture at a flat β (marginal, slope, score warp),
/// with every `η` rebuilt from β.
fn flex_no_wiggle_states_at_beta(
    family: &SurvivalMarginalSlopeFamily,
    beta: &Array1<f64>,
) -> Vec<ParameterBlockState> {
    let n = family.n;
    let score_dim = family
        .score_warp
        .as_ref()
        .map_or(0, |runtime| runtime.basis_dim());
    assert_eq!(beta.len(), 2 + score_dim);
    let m_design = family.marginal_design.to_dense().to_owned();
    let g_design = family
        .slope_layout
        .coefficient_design()
        .to_dense()
        .to_owned();
    let m_beta = beta.slice(s![0..1]).to_owned();
    let g_beta = beta.slice(s![1..2]).to_owned();
    vec![
        ParameterBlockState {
            beta: Array1::zeros(0),
            eta: Array1::zeros(n),
        },
        ParameterBlockState {
            eta: m_design.dot(&m_beta),
            beta: m_beta,
        },
        ParameterBlockState {
            eta: g_design.dot(&g_beta),
            beta: g_beta,
        },
        ParameterBlockState {
            beta: beta.slice(s![2..]).to_owned(),
            eta: Array1::zeros(n),
        },
    ]
}

/// A flat β for the flex no-wiggle fixture with small alternating score-warp coefficients.
fn flex_no_wiggle_beta(family: &SurvivalMarginalSlopeFamily) -> Array1<f64> {
    let score_dim = family
        .score_warp
        .as_ref()
        .map_or(0, |runtime| runtime.basis_dim());
    Array1::from_shape_fn(2 + score_dim, |i| match i {
        0 => 0.15,
        1 => 0.25,
        _ if i % 2 == 0 => 0.03,
        _ => -0.02,
    })
}

/// Grade `analytic` against a Ridders-certified central difference of `at(t)` at `t = 0`.
fn assert_matches_ridders_2893(label: &str, analytic: &Array2<f64>, at: &dyn Fn(f64) -> Array2<f64>) {
    assert_all_match_ridders_2893(label, std::slice::from_ref(analytic), &|t| vec![at(t)]);
}

/// Grade every `analytic[k]` against a Ridders-certified central difference of `at(t)[k]` at
/// `t = 0`. `at` is evaluated once per ladder point, so a sweep of `p` matrices costs four
/// evaluations rather than four per matrix.
fn assert_all_match_ridders_2893(
    label: &str,
    analytic: &[Array2<f64>],
    at: &dyn Fn(f64) -> Vec<Array2<f64>>,
) {
    let h = 1e-3;
    let (plus, minus) = (at(h), at(-h));
    let (half_plus, half_minus) = (at(0.5 * h), at(-0.5 * h));
    for ladder in [&plus, &minus, &half_plus, &half_minus] {
        assert_eq!(
            ladder.len(),
            analytic.len(),
            "{label}: the difference oracle returned {} matrices for {}",
            ladder.len(),
            analytic.len()
        );
    }
    for (k, want_matrix) in analytic.iter().enumerate() {
        let coarse = (&plus[k] - &minus[k]) / (2.0 * h);
        let fine = (&half_plus[k] - &half_minus[k]) / h;
        let scale = want_matrix
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()))
            .max(1e-12);
        for ((index, &want), (&c, &f)) in want_matrix
            .indexed_iter()
            .zip(coarse.iter().zip(fine.iter()))
        {
            let value = (4.0 * f - c) / 3.0;
            let uncertainty = (f - c).abs() / 3.0;
            let denominator = scale.max(want.abs()).max(value.abs());
            assert!(
                uncertainty <= 0.05 * denominator,
                "{label} [{k}] {index:?}: the difference oracle did not resolve (value={value:.6e}, uncertainty={uncertainty:.3e})"
            );
            assert!(
                (want - value).abs() <= 1e-5 * denominator + 4.0 * uncertainty,
                "{label} [{k}] {index:?}: analytic={want:.9e} fd={value:.9e} uncertainty={uncertainty:.3e} scale={scale:.3e}"
            );
        }
    }
}

/// gam#2893: the order-five flex contraction of one row, combined along the primary image of
/// a coefficient direction, matches a Ridders-certified central difference of the exact
/// fourth contraction along that direction. Without a time wiggle the primary map is linear,
/// so moving β along `d` moves the primaries along `J d`.
#[test]
fn survival_flex_fifth_contraction_matches_differenced_fourth_2893() {
    let family = make_flex_no_wiggle_test_family(40);
    let beta = flex_no_wiggle_beta(&family);
    let states = flex_no_wiggle_states_at_beta(&family, &beta);
    assert!(family.effective_flex_active(&states).unwrap());
    let primary = flex_primary_slices(&family);
    let direction = Array1::from_shape_fn(beta.len(), |i| ((i * 5 + 2) % 7) as f64 / 7.0 - 0.4);
    let u = Array1::from_shape_fn(primary.total, |i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.45);
    let v = Array1::from_shape_fn(primary.total, |i| ((i * 3 + 1) % 13) as f64 / 13.0 - 0.5);
    for row in [0usize, 7, 19] {
        let w = family
            .row_composition(&states)
            .and_then(|composition| Ok(composition.row(row, 1)?.primary_jacobian().dot(&direction)))
            .expect("primary image of the direction");
        let axes = family
            .flex_row_at_states(row, &states)
            .expect("fifth-order row")
            .fifth_axes(&u, &v);
        let mut analytic = Array2::<f64>::zeros((primary.total, primary.total));
        for (axis, &weight) in w.iter().enumerate() {
            analytic.scaled_add(weight, &axes[axis]);
        }
        assert!(
            analytic.iter().any(|value| value.abs() > 1e-8),
            "row {row}: the fifth contraction must be nonzero on this fixture"
        );
        assert_matches_ridders_2893(&format!("row {row}"), &analytic, &|t| {
            family
                .flex_row_fourth(row, &flex_no_wiggle_states_at_beta(&family, &(&beta + &(&direction * t))), &u, &v)
                .expect("fourth contraction")
        });
    }
}

/// #932 row 64: `flex_production_fourth_contraction_matches_scalar_fd_witness` checks the
/// production fourth contraction against a difference of the third only along g/h/w, because
/// q0, q1 and qd1 cannot be moved through block states one axis at a time. Without a time
/// wiggle the primary map is linear, so moving β along `d` moves the primaries along `J d`,
/// and `J d` carries q-axis components. This checks
/// `flex_row_fourth(u, J d)` against a Ridders-certified central
/// difference of `flex_row_third(u)` along `d`, at nonzero
/// score-warp coefficients, on three rows. It fails if the image of `d` leaves the q axes
/// still, so it cannot pass on the g/h/w components alone.
#[test]
fn survival_flex_fourth_contraction_matches_differenced_third_along_q_axes_932() {
    let family = make_flex_no_wiggle_test_family(40);
    let beta = flex_no_wiggle_beta(&family);
    let states = flex_no_wiggle_states_at_beta(&family, &beta);
    assert!(family.effective_flex_active(&states).unwrap());
    let primary = flex_primary_slices(&family);
    let direction = Array1::from_shape_fn(beta.len(), |i| ((i * 5 + 2) % 7) as f64 / 7.0 - 0.4);
    let u = Array1::from_shape_fn(primary.total, |i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.45);
    for row in [0usize, 7, 19] {
        let image = family
            .row_composition(&states)
            .and_then(|composition| Ok(composition.row(row, 1)?.primary_jacobian().dot(&direction)))
            .expect("primary image of the direction");
        let q_mass = image[primary.q0].abs() + image[primary.q1].abs() + image[primary.qd1].abs();
        assert!(
            q_mass > 1e-6,
            "row {row}: the direction's primary image must move q0, q1 or qd1 (|image_q| = {q_mass:.3e})"
        );
        let analytic = family
            .flex_row_fourth(row, &states, &u, &image)
            .expect("fourth contraction");
        assert!(
            analytic.iter().any(|value| value.abs() > 1e-8),
            "row {row}: the fourth contraction must be nonzero on this fixture"
        );
        assert_matches_ridders_2893(&format!("row {row}"), &analytic, &|t| {
            family
                .flex_row_third(row, &flex_no_wiggle_states_at_beta(&family, &(&beta + &(&direction * t))), &u)
                .expect("third contraction")
        });
    }
}

// ────────────────────────────────────────────────────────────────────
// Independent fourth-contraction finite-difference fixtures.
// ────────────────────────────────────────────────────────────────────

/// Build a one-row time-block family whose single derivative-design row has
/// the given coefficient and offset, so we can drive
/// `validate_time_qd1_feasible` with a controlled raw `qd1` and constraint
/// row scaling. Mirrors the field layout of the other in-module fixtures.
fn make_time_guard_family(deriv_coeff: f64, deriv_offset: f64) -> SurvivalMarginalSlopeFamily {
    SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n: 1,
        entry_at_origin: Arc::new(Array1::from_elem(1, false)),
        event: Arc::new(array![1.0]),
        weights: Arc::new(array![1.0]),
        z: Arc::new(array![0.0].insert_axis(Axis(1))),
        score_covariance: unit_score_covariance(),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-6,
        design_entry: DesignMatrix::from(Array2::zeros((1, 1))),
        design_exit: DesignMatrix::from(Array2::zeros((1, 1))),
        design_derivative_exit: DesignMatrix::from(array![[deriv_coeff]]),
        offset_entry: Arc::new(array![0.0]),
        offset_exit: Arc::new(array![0.0]),
        derivative_offset_exit: Arc::new(array![deriv_offset]),
        marginal_design: DesignMatrix::from(Array2::zeros((1, 1))),
        slope_layout: (DesignMatrix::from(array![[1.0]])).into(),
        score_warp: None,
        link_dev: None,
        time_linear_constraints: None,
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        intercept_warm_starts: None,
    }
}

/// Regression for #379: a full-rank PH marginal-slope fit aborted because
/// `validate_time_qd1_feasible` rejected a constrained time-block iterate
/// that the inequality-constrained active-set Newton solver considered
/// feasible. The solver only guarantees primal feasibility to
/// `ACTIVE_SET_PRIMAL_FEASIBILITY_TOL` in the *scaled* constraint-row units
/// produced by `time_derivative_guard_constraints` (row scale
/// `max(||design_row||, |guard - offset|, 1)`). On a design row with a
/// large norm, a scaled slack of ~1e-8 maps to a raw `qd1` shortfall of
/// ~1e-5 below the 1e-6 guard — exactly the overshoot in the issue. The
/// validator must accept that boundary iterate while still rejecting a
/// genuine monotonicity divergence.
#[test]
fn validate_time_qd1_accepts_scaled_boundary_overshoot_rejects_real_violation() {
    let guard = 1e-6_f64;

    // Boundary case: design row norm ~6000, so the solver's 1e-8 scaled
    // primal tolerance permits a raw qd1 shortfall of ~6e-5 below the guard.
    let deriv_coeff = 6000.0_f64;
    let family = make_time_guard_family(deriv_coeff, 0.0);
    // Choose beta so qd1 = guard - 6e-5 (raw overshoot ~6e-5, as observed).
    let target_qd1 = guard - 6e-5;
    let beta = array![target_qd1 / deriv_coeff];
    // Confirm the fixture actually reproduces the issue's regime: the raw
    // qd1 trips the historic 256·eps guard band (so the *old* validator
    // would have rejected this iterate and aborted the whole fit).
    assert!(
        super::survival_derivative_guard_violated(target_qd1, guard),
        "fixture must reproduce the sub-guard raw overshoot the old validator rejected",
    );
    // Scaled violation = 6e-5 / max(6000, |guard|, 1) = 1e-8, below the
    // solver-consistent feasibility band, so the iterate must be accepted.
    family
        .validate_time_qd1_feasible(&beta, "proposed")
        .expect("solver-feasible boundary iterate must be accepted");

    // Genuine violation: unit-scale row, qd1 driven far below the guard.
    let bad_family = make_time_guard_family(1.0, 0.0);
    let bad_beta = array![-0.5]; // qd1 = -0.5, scaled violation ~0.5 >> band
    let err = bad_family
        .validate_time_qd1_feasible(&bad_beta, "proposed")
        .expect_err("a true monotonicity divergence must still hard-error");
    assert!(
        err.contains("violates monotonicity"),
        "expected a monotonicity error, got: {err}",
    );
}

/// gnomon#2337: the survival dense Hessian folds its rows over a length-only
/// tree, so the assembled Hessian is the same bits whatever the worker count.
#[test]
fn survival_dense_hessian_is_bitwise_invariant_to_the_worker_count_2337() {
    use crate::row_kernel::{RowKernel, RowSet};

    let n = 20_000usize;
    let z: Vec<f64> = (0..n).map(|r| ((r as f64) * 0.37).sin() * 1.1).collect();
    let weights: Vec<f64> = (0..n).map(|r| 0.7 + 0.5 * ((r % 5) as f64) / 5.0).collect();
    let event: Vec<f64> = (0..n).map(|r| ((r % 3 == 0) as u8) as f64).collect();
    let marginal_design = Array2::from_shape_fn((n, 2), |(r, j)| {
        0.2 + 0.05 * (r as f64).cos() + 0.11 * (j as f64) - 0.013 * (r as f64) / (n as f64)
    });
    let slope_design = Array2::from_shape_fn((n, 2), |(r, j)| {
        0.1 + 0.07 * (r as f64).sin() - 0.09 * (j as f64) + 0.004 * (r as f64) / (n as f64)
    });
    let beta_marginal = Array1::from_vec(vec![0.18, -0.12]);
    let beta_slope = Array1::from_vec(vec![-0.2, 0.13]);
    let mut family = oracle_rigid_family(n, &z, &weights, &event, None);
    family.marginal_design = DesignMatrix::from(marginal_design.clone());
    family
        .slope_layout
        .replace_coefficient_design(DesignMatrix::from(slope_design.clone()));
    let block_states = vec![
        ParameterBlockState {
            beta: array![0.65],
            eta: Array1::zeros(n),
        },
        ParameterBlockState {
            beta: beta_marginal.clone(),
            eta: marginal_design.dot(&beta_marginal),
        },
        ParameterBlockState {
            beta: beta_slope.clone(),
            eta: slope_design.dot(&beta_slope),
        },
    ];
    let kernel = SurvivalMarginalSlopeRowKernel::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>::new(
        family,
        block_states,
    );
    let cache = crate::row_kernel::build_row_kernel_cache(&kernel, &RowSet::All)
        .expect("rigid row-kernel cache");
    let assemble = |workers: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .expect("test worker pool")
            .install(|| crate::row_kernel::row_kernel_hessian_dense(&kernel, &cache, &RowSet::All))
            .expect("dense survival Hessian")
    };
    let one_worker = assemble(1);
    let four_workers = assemble(4);
    let p = RowKernel::n_coefficients(&kernel);
    assert_eq!(one_worker.dim(), (p, p));
    for (index, (a, b)) in one_worker.iter().zip(four_workers.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "dense Hessian entry {index}: 1 worker {a:e} vs 4 workers {b:e}"
        );
    }
}

/// gam#979: the all-axes directional derivatives equal the per-axis sweeps for
/// every coefficient axis, with and without Gaussian frailty, on enough rows for
/// the chunked reduction to span more than one tile.
#[test]
fn rigid_survival_all_axes_build_once_equals_per_axis_sweep_979() {
    use crate::row_kernel::{
        RowKernel, RowSet, row_kernel_directional_derivative,
        row_kernel_directional_derivative_all_axes, row_kernel_second_directional_derivative,
        row_kernel_second_directional_derivative_all_axes,
    };

    let n = 300usize;
    // Mixed event / censored rows, deterministic and finite-margin.
    let z: Vec<f64> = (0..n).map(|r| ((r as f64) * 0.37).sin() * 1.1).collect();
    let weights: Vec<f64> = (0..n).map(|r| 0.7 + 0.5 * ((r % 5) as f64) / 5.0).collect();
    let event: Vec<f64> = (0..n).map(|r| ((r % 3 == 0) as u8) as f64).collect();

    // Non-trivial marginal (2-col) and slope (2-col) designs so the
    // all-axes sweep exercises the coupled marginal block (which feeds BOTH
    // the entry and exit primaries through `jacobian_action`) and the slope
    // block, not just the single time axis.
    let p_m = 2usize;
    let p_g = 2usize;
    let marginal_design = Array2::from_shape_fn((n, p_m), |(r, j)| {
        0.2 + 0.05 * (r as f64).cos() + 0.11 * (j as f64) - 0.013 * (r as f64) / (n as f64)
    });
    let slope_design = Array2::from_shape_fn((n, p_g), |(r, j)| {
        0.1 + 0.07 * (r as f64).sin() - 0.09 * (j as f64) + 0.004 * (r as f64) / (n as f64)
    });
    let beta_marginal = Array1::from_vec(vec![0.18, -0.12]);
    let beta_slope = Array1::from_vec(vec![-0.2, 0.13]);
    // Realized linear predictors carried on the block states (the marginal /
    // slope eta channels the rigid primaries read), exactly as a real fit
    // installs them: eta = design · beta.
    let marginal_eta = marginal_design.dot(&beta_marginal);
    let slope_eta = slope_design.dot(&beta_slope);

    for frailty in [None, Some(0.55_f64)] {
        let mut family = oracle_rigid_family(n, &z, &weights, &event, frailty);
        family.marginal_design = DesignMatrix::from(marginal_design.clone());
        family
            .slope_layout
            .replace_coefficient_design(DesignMatrix::from(slope_design.clone()));

        let beta_time = array![0.65];
        let block_states = vec![
            ParameterBlockState {
                beta: beta_time.clone(),
                eta: Array1::zeros(n),
            },
            ParameterBlockState {
                beta: beta_marginal.clone(),
                eta: marginal_eta.clone(),
            },
            ParameterBlockState {
                beta: beta_slope.clone(),
                eta: slope_eta.clone(),
            },
        ];

        let kernel =
            SurvivalMarginalSlopeRowKernel::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>::new(
                family,
                block_states,
            );
        let p = RowKernel::n_coefficients(&kernel);
        assert_eq!(
            p,
            1 + p_m + p_g,
            "fixture coefficient width should be time(1)+marginal({p_m})+slope({p_g})"
        );

        // ---- Dense Hessian: BLAS-3 override vs canonical row scatter ---------
        // Exercise the production dispatcher (which selects the dense-design
        // override) against the generic per-row implementation at the same
        // cached primary Hessians.  The GEMM reduction may reassociate the row
        // sum, so equality is numerical rather than bitwise; the allowed error
        // is scaled to the largest entry instead of hiding a structural block
        // or sign error behind a fixed absolute tolerance.
        let cache = crate::row_kernel::build_row_kernel_cache(&kernel, &RowSet::All)
            .expect("rigid row-kernel cache");
        let blas3 = crate::row_kernel::row_kernel_hessian_dense(&kernel, &cache, &RowSet::All)
            .expect("dense-design BLAS-3 Hessian");
        let scalar = crate::row_kernel::row_kernel_hessian_dense_generic(
            &kernel,
            &RowSet::All,
            &cache.hessians,
        );
        let scale = scalar
            .iter()
            .fold(1.0_f64, |acc, value| acc.max(value.abs()));
        let max_hessian_gap = blas3
            .iter()
            .zip(scalar.iter())
            .map(|(fast, reference)| (fast - reference).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_hessian_gap <= 2.0e-12 * scale,
            "frailty {frailty:?}: dense-Hessian BLAS-3 override differs from row-scatter \
             oracle: max_gap={max_hessian_gap:e}, scale={scale:e}"
        );

        // ---- FIRST directional derivative: override vs per-axis sweep --------
        let batched = row_kernel_directional_derivative_all_axes(&kernel, &RowSet::All)
            .expect("build-once all-axes first directional derivative");
        assert_eq!(
            batched.len(),
            p,
            "the batched first-directional sweep returns one p×p matrix per axis"
        );
        for a in 0..p {
            let mut e_a = vec![0.0_f64; p];
            e_a[a] = 1.0;
            let per_axis = row_kernel_directional_derivative(&kernel, &RowSet::All, &e_a)
                .expect("per-axis first directional derivative");
            assert_eq!(batched[a].dim(), (p, p));
            assert_eq!(per_axis.dim(), (p, p));
            let mut max_gap = 0.0_f64;
            for r in 0..p {
                for c in 0..p {
                    max_gap = max_gap.max((batched[a][[r, c]] - per_axis[[r, c]]).abs());
                }
            }
            assert!(
                max_gap < 1e-9,
                "frailty {frailty:?} axis {a}: #979 build-once FIRST directional override \
                 diverged from the per-axis sweep by {max_gap:e}; the optimisation changed \
                 the math, not just the schedule"
            );
        }

        // ---- SECOND directional derivative: override vs per-axis sweep -------
        // Fix a non-trivial direction `u` touching every block.
        let d_u = vec![0.5, 0.3, -0.7, 0.9, -0.4];
        let batched2 =
            row_kernel_second_directional_derivative_all_axes(&kernel, &RowSet::All, &d_u)
                .expect("build-once all-axes second directional derivative");
        assert_eq!(
            batched2.len(),
            p,
            "the batched second-directional sweep returns one p×p matrix per axis"
        );
        for a in 0..p {
            let mut e_a = vec![0.0_f64; p];
            e_a[a] = 1.0;
            let per_axis =
                row_kernel_second_directional_derivative(&kernel, &RowSet::All, &d_u, &e_a)
                    .expect("per-axis second directional derivative");
            let mut max_gap = 0.0_f64;
            for r in 0..p {
                for c in 0..p {
                    max_gap = max_gap.max((batched2[a][[r, c]] - per_axis[[r, c]]).abs());
                }
            }
            assert!(
                max_gap < 1e-9,
                "frailty {frailty:?} axis {a}: #979 build-once SECOND directional override \
                 diverged from the per-axis sweep by {max_gap:e}"
            );
        }

        // The fifth-order information path contracts its two fixed directions
        // into a symmetric primary third tensor. Check the shared assembly
        // against independent row pullbacks with nonconstant, signed tensors.
        let tensors: Vec<[[[f64; 4]; 4]; 4]> = (0..n).map(|row| {
            std::array::from_fn(|a| std::array::from_fn(|b| std::array::from_fn(|c| {
                ((row + 3 * (a + b + c)) as f64 * 0.17).sin()
            })))
        }).collect();
        let assembled = kernel.all_axes_primary_tensor_pullback(&RowSet::All, &tensors).unwrap();
        for axis in 0..p {
            let mut direction = vec![0.0; p];
            direction[axis] = 1.0;
            let mut expected = Array2::<f64>::zeros((p, p));
            for row in 0..n {
                let projected = kernel.jacobian_action(row, &direction);
                let hessian = std::array::from_fn(|a| std::array::from_fn(|b| {
                    (0..4).map(|c| tensors[row][a][b][c] * projected[c]).sum()
                }));
                kernel.add_pullback_hessian(row, &hessian, &mut expected);
            }
            let scale = expected.iter().fold(1.0_f64, |s, x| s.max(x.abs()));
            assert!(assembled[axis].iter().zip(&expected)
                .all(|(actual, expected)| (actual - expected).abs() < 2e-12 * scale));
        }
    }
}

/// gam#2894: the contracted trace Hessian's first and second directional derivatives,
/// which the outer gradient and Hessian of a criterion priced on the complete Jeffreys
/// curvature read, checked against central differences of the exact contracted trace
/// Hessian and of the first derivative, on the rigid fixture of the contracted-trace gate
/// below.
#[test]
fn survival_contracted_trace_hessian_directional_derivatives_match_fd_2894() {
    let n = 120usize;
    let z: Vec<f64> = (0..n).map(|r| ((r as f64) * 0.29).sin() * 0.9).collect();
    let weights: Vec<f64> = (0..n).map(|r| 0.6 + 0.4 * ((r % 5) as f64) / 5.0).collect();
    let event: Vec<f64> = (0..n).map(|r| ((r % 3 == 0) as u8) as f64).collect();

    let p_m = 2usize;
    let p_g = 2usize;
    let marginal_design = Array2::from_shape_fn((n, p_m), |(r, j)| {
        0.2 + 0.05 * (r as f64).cos() + 0.11 * (j as f64) - 0.013 * (r as f64) / (n as f64)
    });
    let slope_design = Array2::from_shape_fn((n, p_g), |(r, j)| {
        0.1 + 0.07 * (r as f64).sin() - 0.09 * (j as f64) + 0.004 * (r as f64) / (n as f64)
    });

    let mut family = oracle_rigid_family(n, &z, &weights, &event, None);
    family.marginal_design = DesignMatrix::from(marginal_design.clone());
    family
        .slope_layout
        .replace_coefficient_design(DesignMatrix::from(slope_design.clone()));
    assert!(family.jeffreys_completion_outer_derivatives().is_some());

    let total = 1 + p_m + p_g;
    let specs = vec![
        dummy_blockspec(1),
        dummy_blockspec(p_m),
        dummy_blockspec(p_g),
    ];
    // beta_flat = [time(1), marginal(2), slope(2)].
    let states_at = |beta_flat: &Array1<f64>| -> Vec<ParameterBlockState> {
        let beta_time = beta_flat.slice(ndarray::s![0..1]).to_owned();
        let beta_marginal = beta_flat.slice(ndarray::s![1..1 + p_m]).to_owned();
        let beta_slope = beta_flat.slice(ndarray::s![1 + p_m..total]).to_owned();
        let marginal_eta = marginal_design.dot(&beta_marginal);
        let slope_eta = slope_design.dot(&beta_slope);
        vec![
            ParameterBlockState {
                beta: beta_time,
                eta: Array1::zeros(n),
            },
            ParameterBlockState {
                beta: beta_marginal,
                eta: marginal_eta,
            },
            ParameterBlockState {
                beta: beta_slope,
                eta: slope_eta,
            },
        ]
    };

    let beta0 = array![0.6, 0.18, -0.12, -0.2, 0.13];
    let mut raw_weight = Array2::<f64>::zeros((total, total));
    for i in 0..total {
        for j in 0..total {
            raw_weight[[i, j]] = ((i * 7 + j * 11 + 2) % 13) as f64 * 0.1 - 0.6;
        }
    }
    let trace_weight = (&raw_weight + &raw_weight.t()).mapv(|value| value * 0.5);
    let direction_u = array![0.3, -0.2, 0.1, 0.25, -0.15];
    let direction_w = array![0.2, 0.1, -0.35, 0.15, 0.3];

    let contracted_at = |beta_flat: &Array1<f64>| {
        family
            .joint_jeffreys_information_contracted_trace_hessian_with_specs(
                &states_at(beta_flat),
                &specs,
                &trace_weight,
            )
            .expect("contracted trace Hessian call")
            .expect("the rigid path must supply the contracted trace Hessian")
    };
    let directional_at = |beta_flat: &Array1<f64>| {
        family
            .jeffreys_completion_outer_derivatives()
            .expect("the rigid static path exposes the completion outer derivatives")
            .contracted_trace_hessian_directional(
                &states_at(beta_flat),
                &specs,
                &trace_weight,
                &direction_u,
            )
            .expect("contracted trace Hessian directional call")
            .expect("the rigid static path must supply the directional contraction")
    };
    let second = family
        .jeffreys_completion_outer_derivatives()
        .expect("the rigid static path exposes the completion outer derivatives")
        .contracted_trace_hessian_second_directional(
            &states_at(&beta0),
            &specs,
            &trace_weight,
            &direction_u,
            &direction_w,
        )
        .expect("contracted trace Hessian second directional call")
        .expect("the rigid static path must supply the second directional contraction");
    let first = directional_at(&beta0);
    assert_eq!(first.dim(), (total, total));
    assert_eq!(second.dim(), (total, total));

    let step = 1.0e-5;
    let fd_first = (contracted_at(&(&beta0 + &(&direction_u * step)))
        - contracted_at(&(&beta0 - &(&direction_u * step))))
        / (2.0 * step);
    let fd_second = (directional_at(&(&beta0 + &(&direction_w * step)))
        - directional_at(&(&beta0 - &(&direction_w * step))))
        / (2.0 * step);
    for (label, analytic, fd) in [("first", &first, &fd_first), ("second", &second, &fd_second)] {
        let largest = analytic.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
        assert!(
            largest > 1.0e-3,
            "{label}: the fixture must exercise a nonzero derivative, max={largest:e}"
        );
        for (actual, expected) in analytic.iter().zip(fd.iter()) {
            assert!(
                (actual - expected).abs() <= 1.0e-5 * (1.0 + expected.abs()),
                "{label}: analytic={actual:e} fd={expected:e}"
            );
        }
    }
}

/// gam#979 Jeffreys wide-p contracted-trace-Hessian FD verification (survival
/// twin of the BMS gate `bernoulli_jeffreys_contracted_trace_hessian_matches_fd_of_trace`).
///
/// Builds the same kind of non-trivial rigid fixture as the build-once gate
/// above (`oracle_rigid_family` + 2-column marginal/slope designs, so the
/// hook's `time` block genuinely shares 3 different design rows with the
/// `q0/q1/qd1` primaries and `marginal_design` genuinely couples `q0` and
/// `q1`), picks a fixed deterministic symmetric 5×5 trace weight `W`, and
/// checks `family.joint_jeffreys_information_contracted_trace_hessian_with_specs`
/// against central second differences of `tr(W · H(β))` (using the existing
/// `exact_newton_joint_hessian` to get `H` at perturbed β) over several
/// directions spanning all three blocks.
#[test]
fn survival_jeffreys_contracted_trace_hessian_matches_fd_of_trace() {
    let n = 120usize;
    let z: Vec<f64> = (0..n).map(|r| ((r as f64) * 0.29).sin() * 0.9).collect();
    let weights: Vec<f64> = (0..n).map(|r| 0.6 + 0.4 * ((r % 5) as f64) / 5.0).collect();
    let event: Vec<f64> = (0..n).map(|r| ((r % 3 == 0) as u8) as f64).collect();

    let p_m = 2usize;
    let p_g = 2usize;
    let marginal_design = Array2::from_shape_fn((n, p_m), |(r, j)| {
        0.2 + 0.05 * (r as f64).cos() + 0.11 * (j as f64) - 0.013 * (r as f64) / (n as f64)
    });
    let slope_design = Array2::from_shape_fn((n, p_g), |(r, j)| {
        0.1 + 0.07 * (r as f64).sin() - 0.09 * (j as f64) + 0.004 * (r as f64) / (n as f64)
    });

    let mut family = oracle_rigid_family(n, &z, &weights, &event, None);
    family.marginal_design = DesignMatrix::from(marginal_design.clone());
    family
        .slope_layout
        .replace_coefficient_design(DesignMatrix::from(slope_design.clone()));

    let total = 1 + p_m + p_g;
    let specs = vec![
        dummy_blockspec(1),
        dummy_blockspec(p_m),
        dummy_blockspec(p_g),
    ];

    // beta_flat = [time(1), marginal(2), slope(2)].
    let states_at = |beta_flat: &Array1<f64>| -> Vec<ParameterBlockState> {
        let beta_time = beta_flat.slice(ndarray::s![0..1]).to_owned();
        let beta_marginal = beta_flat.slice(ndarray::s![1..1 + p_m]).to_owned();
        let beta_slope = beta_flat.slice(ndarray::s![1 + p_m..total]).to_owned();
        let marginal_eta = marginal_design.dot(&beta_marginal);
        let slope_eta = slope_design.dot(&beta_slope);
        vec![
            ParameterBlockState {
                beta: beta_time,
                // Unused by the closed-form likelihood (recomputed from
                // beta_time directly via the 3 time designs); zeros satisfy
                // the CustomFamily interface shape contract only.
                eta: Array1::zeros(n),
            },
            ParameterBlockState {
                beta: beta_marginal,
                eta: marginal_eta,
            },
            ParameterBlockState {
                beta: beta_slope,
                eta: slope_eta,
            },
        ]
    };

    let beta0 = array![0.6, 0.18, -0.12, -0.2, 0.13];

    // Fixed asymmetric-then-symmetrized 5x5 trace weight `W` (deterministic
    // pseudo-noise pattern, no RNG dependency).
    let mut w_raw = Array2::<f64>::zeros((total, total));
    for i in 0..total {
        for j in 0..total {
            w_raw[[i, j]] = ((i * 7 + j * 11 + 2) % 13) as f64 * 0.1 - 0.6;
        }
    }
    let w_raw_t = w_raw.t().to_owned();
    let w = (&w_raw + &w_raw_t).mapv(|v| v * 0.5);

    let states0 = states_at(&beta0);
    let analytic = family
        .joint_jeffreys_information_contracted_trace_hessian_with_specs(&states0, &specs, &w)
        .expect("contracted trace hessian call")
        .expect("rigid path must supply the contracted completion");
    assert_eq!(analytic.dim(), (total, total));

    let trace_of_hessian_at = |beta_flat: &Array1<f64>| -> f64 {
        let states = states_at(beta_flat);
        let h = family
            .exact_newton_joint_hessian(&states)
            .expect("exact_newton_joint_hessian")
            .expect("exact_newton_joint_hessian some");
        // tr(W H) = Σ_ij W_ij H_ij for symmetric W, H (H_ji = H_ij).
        (&w * &h).sum()
    };

    let directions = [
        array![1.0, 0.0, 0.0, 0.0, 0.0],
        array![0.0, 1.0, 0.0, 0.0, 0.0],
        array![0.0, 0.0, 1.0, 0.0, 0.0],
        array![0.0, 0.0, 0.0, 1.0, 0.0],
        array![0.0, 0.0, 0.0, 0.0, 1.0],
        array![0.5, -0.4, 0.3, 0.6, -0.2],
        array![-0.3, 0.5, -0.6, 0.2, 0.4],
    ];

    // ── Truncation-free analytic cross-check: the AUTHORITATIVE assembly gate ──
    // The finite-difference loop further below is discretization-limited (see
    // its comment): `tr(W·H)` is already second-order in β, so its second
    // difference probes the FOURTH derivative and the Richardson residual floors
    // at `O(h⁴·f⁽⁸⁾)`, which the neglog-Φ Mills-ratio tails push to ~3e-4
    // relative on the high-magnitude time direction — a pure truncation artifact
    // that no achievable `h` removes. So the FD can only catch an O(1) formula
    // blunder; it cannot pin the assembly.
    //
    // This block pins the hook's FULL assembly (projection of `W`, trace of the
    // fourth derivatives, pullback) to machine
    // precision with NO finite-difference truncation, using the identity
    //     uᵀ · (∇²_β tr(W·H)) · u  ==  tr(W · ∂²H/∂β_u²).
    // The right-hand side is built by
    // `exact_newton_joint_hessiansecond_directional_derivative` — the rank-1
    // `fourth_contracted` second-directional path that the outer-REML Jeffreys
    // drift already relies on. It assembles the whole `∂²H` matrix first and
    // contracts `W` in COEFFICIENT space, whereas the hook projects `W` into
    // PRIMARY space per row before contracting. Their agreement
    // therefore validates that the primary-space trace projection and the
    // Jacobian pullback commute with the coefficient-space trace. Both sides are
    // exact (no `h`), so the tolerance is tight (1e-9), and this — not the FD —
    // is what guarantees the #979 completion is correct.
    for (idx, dir) in directions.iter().enumerate() {
        let huu = family
            .exact_newton_joint_hessiansecond_directional_derivative(&states0, dir, dir)
            .expect("second directional derivative call")
            .expect("rigid path must supply the second directional derivative");
        let trace_w_huu = (&w * &huu).sum();
        let analytic_quad = dir.dot(&analytic.dot(dir));
        let rel = (trace_w_huu - analytic_quad).abs() / trace_w_huu.abs().max(1.0);
        assert!(
            rel < 1e-9,
            "direction {idx}: contracted trace-Hessian assembly vs independent \
             tr(W·∂²H/∂β_u²) mismatch: analytic={analytic_quad:.12e} \
             independent={trace_w_huu:.12e} rel={rel:.3e}"
        );
    }

    // `tr(W·H(β))` is a second derivative of the row NLL, so its central
    // second difference probes the FOURTH β-derivative and carries an
    // `(h²/12)·(sixth-derivative-of-NLL)` truncation term. For the probit /
    // log-φ composite that sixth derivative summed over rows is large enough
    // that a single-`h` difference at `h=1e-3` sits right at the 1e-5 relative
    // tolerance on the `g`-spanning directions. Richardson-extrapolate two
    // central differences (`h`, `h/2`) to cancel the O(h²) term and validate
    // the analytic to O(h⁴). This is a strictly stronger check than the raw
    // difference: it cannot mask a genuine O(1) analytic error (both `D(h)`
    // and `D(h/2)` would then be wrong by ≈the same O(1) amount and the
    // combination stays wrong) — it only removes the discretization artifact.
    let eps = 1e-3;
    let center = trace_of_hessian_at(&beta0);
    for (idx, dir) in directions.iter().enumerate() {
        let central_second = |h: f64| -> f64 {
            let step: Array1<f64> = dir.mapv(|v| v * h);
            let plus = trace_of_hessian_at(&(&beta0 + &step));
            let minus = trace_of_hessian_at(&(&beta0 - &step));
            (plus - 2.0 * center + minus) / (h * h)
        };
        let d_h = central_second(eps);
        let d_h2 = central_second(eps * 0.5);
        let fd_second = (4.0 * d_h2 - d_h) / 3.0;
        let analytic_quad = dir.dot(&analytic.dot(dir));
        let rel = (fd_second - analytic_quad).abs() / fd_second.abs().max(1.0);
        // Discretization-limited cross-check, NOT the authoritative correctness
        // gate. The trace `tr(W·H)` is already second-order in β, so this second
        // difference probes the FOURTH derivative; the residual after Richardson
        // is `O(h⁴·f⁽⁸⁾)`, and survival's neglog-Φ Mills-ratio tails carry an
        // `f⁽⁸⁾` large enough (≳1e11 on the fixture's high-magnitude directions,
        // e.g. direction 0 at analytic≈1.06e3) that even the extrapolated FD
        // floors near ~3e-4 relative — a pure truncation artifact, not an
        // analytic error. The fourth derivatives themselves are compared with the
        // dense tower beside `rigid_row_derivative`; this FD gate only guards
        // against an O(1) formula blunder, for which 1e-3 is ample.
        assert!(
            rel < 1e-3,
            "direction {idx}: survival contracted trace-Hessian FD mismatch: \
             analytic={analytic_quad:.10e} fd={fd_second:.10e} rel={rel:.3e}"
        );
    }
}

/// gam#979 perf datapoint + large-`p` correctness cross-check: the O(n·p²)
/// contracted-trace hook vs the `p(p+1)/2` pairwise second-directional
/// completion it replaces, at the issue's repro scale (`matern(...,
/// centers≈20)` ⇒ `p_marginal = p_slope = 20`, total `p = 41`).
///
/// This is the mechanism behind the #979 rescope: before the hook the exact
/// Firth/Jeffreys second-order completion never ran at this size (the inner
/// Newton under-modelled curvature near a Firth-active mode ⇒ the near-separation
/// crawl / 2400 s large_scale timeouts), because the generic pairwise fallback costs
/// `p(p+1)/2` full-data row-streamed second-directional Hessian passes
/// (`O(n·p⁴)`) — "hundreds of passes" at production p, far too slow to run every
/// endgame cycle. The hook produces the identical completion in ONE `O(n·p²)`
/// family pass, cheap enough to run every cycle.
///
/// The wall-clock speedup is REPORTED (the `[979 perf]` line) but not asserted:
/// shared-node CI timing is non-deterministic, so the gate is the deterministic
/// CORRECTNESS cross-check — the cheap `O(n·p²)` hook must reproduce the
/// expensive `p(p+1)/2` pairwise assembly over the FULL `p×p` matrix
/// (truncation-free, via `uᵀ∇²tr(W·H)v = tr(W·∂²H/∂β_u∂β_v)`), a strictly
/// larger correctness surface than the 7-direction gate above. `n` is kept
/// modest so the `p(p+1)/2`-pass reference stays CI-fast (the `#[ignore]`
/// wall-clock-benchmark form is banned by the workspace hygiene scanner).
#[test]
fn survival_jeffreys_contracted_trace_hook_beats_pairwise_979() {
    use gam_math::paired_timing::{SpeedGate, paired_interleaved};

    let n = 800usize;
    let z: Vec<f64> = (0..n).map(|r| ((r as f64) * 0.29).sin() * 0.9).collect();
    let weights: Vec<f64> = (0..n).map(|r| 0.6 + 0.4 * ((r % 5) as f64) / 5.0).collect();
    let event: Vec<f64> = (0..n).map(|r| ((r % 3 == 0) as u8) as f64).collect();

    let p_m = 20usize;
    let p_g = 20usize;
    let marginal_design = Array2::from_shape_fn((n, p_m), |(r, j)| {
        0.2 + 0.05 * ((r + j) as f64).cos() + 0.011 * (j as f64) - 0.003 * (r as f64) / (n as f64)
    });
    let slope_design = Array2::from_shape_fn((n, p_g), |(r, j)| {
        0.1 + 0.07 * ((r + 2 * j) as f64).sin() - 0.009 * (j as f64)
            + 0.004 * (r as f64) / (n as f64)
    });

    let mut family = oracle_rigid_family(n, &z, &weights, &event, None);
    family.marginal_design = DesignMatrix::from(marginal_design.clone());
    family
        .slope_layout
        .replace_coefficient_design(DesignMatrix::from(slope_design.clone()));

    let total = 1 + p_m + p_g;
    let specs = vec![
        dummy_blockspec(1),
        dummy_blockspec(p_m),
        dummy_blockspec(p_g),
    ];

    let beta0 = Array1::from_shape_fn(total, |i| 0.1 + 0.03 * ((i as f64) * 1.7).sin());
    let beta_time = beta0.slice(ndarray::s![0..1]).to_owned();
    let beta_marginal = beta0.slice(ndarray::s![1..1 + p_m]).to_owned();
    let beta_slope = beta0.slice(ndarray::s![1 + p_m..total]).to_owned();
    let states0 = vec![
        ParameterBlockState {
            beta: beta_time,
            eta: Array1::zeros(n),
        },
        ParameterBlockState {
            beta: beta_marginal.clone(),
            eta: marginal_design.dot(&beta_marginal),
        },
        ParameterBlockState {
            beta: beta_slope.clone(),
            eta: slope_design.dot(&beta_slope),
        },
    ];

    let mut w_raw = Array2::<f64>::zeros((total, total));
    for i in 0..total {
        for j in 0..total {
            w_raw[[i, j]] = ((i * 7 + j * 11 + 2) % 13) as f64 * 0.1 - 0.6;
        }
    }
    let w = (&w_raw + &w_raw.t()).mapv(|v| v * 0.5);

    // ── Hook: ONE O(n·p²) family pass ────────────────────────────────────
    let hook = family
        .joint_jeffreys_information_contracted_trace_hessian_with_specs(&states0, &specs, &w)
        .expect("contracted trace hessian call")
        .expect("rigid path must supply the contracted completion");
    assert_eq!(hook.dim(), (total, total));

    // ── Pairwise: p(p+1)/2 full second-directional passes (what the hook
    // replaces), reconstructing the SAME ∇²_β tr(W·H) via the truncation-free
    // identity uᵀ∇²tr(W·H)v = tr(W·∂²H/∂β_u∂β_v). ─────────────────────────
    let unit = |a: usize| -> Array1<f64> {
        let mut e = Array1::<f64>::zeros(total);
        e[a] = 1.0;
        e
    };
    let pairwise_assembly = |w: &Array2<f64>| -> Array2<f64> {
        let mut pairwise = Array2::<f64>::zeros((total, total));
        for a in 0..total {
            let ea = unit(a);
            for b in a..total {
                let eb = unit(b);
                let huv = family
                    .exact_newton_joint_hessiansecond_directional_derivative(&states0, &ea, &eb)
                    .expect("second directional derivative call")
                    .expect("rigid path must supply the second directional derivative");
                let val = (w * &huv).sum();
                pairwise[[a, b]] = val;
                pairwise[[b, a]] = val;
            }
        }
        pairwise
    };
    let pairwise = pairwise_assembly(&w);

    // Correctness: the cheap hook equals the expensive pairwise assembly over
    // the full p×p matrix, truncation-free.
    let mut max_rel = 0.0_f64;
    for a in 0..total {
        for b in 0..total {
            let rel = (hook[[a, b]] - pairwise[[a, b]]).abs() / pairwise[[a, b]].abs().max(1.0);
            max_rel = max_rel.max(rel);
        }
    }
    let n_pairwise_passes = total * (total + 1) / 2;
    eprintln!(
        "[979] n={n} p={total} (p_m={p_m} p_g={p_g}) hook (1 pass) vs pairwise \
         ({n_pairwise_passes} passes): max_rel={max_rel:.3e}"
    );
    assert!(
        max_rel < 1e-9,
        "hook completion disagrees with pairwise assembly at large p: max_rel={max_rel:.3e}"
    );

    // The hook must be faster than the pairwise fallback it replaces (the
    // theoretical ratio is ~p(p+1)/2). Release profile only, paired and
    // interleaved: the previous form timed each side once, sequentially, and
    // an unpaired sequential wall-clock ratio cannot tell slow code from a
    // busy node. The nudge perturbs the trace weight so neither assembly is
    // loop-invariant across repetitions.
    if cfg!(debug_assertions) {
        return;
    }
    let mut gate = SpeedGate::open("JEFFREYS-TRACE-HOOK-979");
    let timing = paired_interleaved(
        7,
        1,
        0x979_0_5EED,
        |nudge| {
            let mut w = w.clone();
            w[[0, 0]] += nudge;
            family
                .joint_jeffreys_information_contracted_trace_hessian_with_specs(
                    &states0, &specs, &w,
                )
                .expect("contracted trace hessian call")
                .expect("rigid path must supply the contracted completion")
                .sum()
        },
        |nudge| {
            let mut w = w.clone();
            w[[0, 0]] += nudge;
            pairwise_assembly(&w).sum()
        },
    );
    gate.faster(
        &format!("n={n} p={total} passes={n_pairwise_passes}"),
        &timing,
        "hook",
        "pairwise",
    );
    gate.finish();
}

// ── #2352 ports: slope block-jacobian production contract ────────────────
//
// Moved from `tests/survival/misc/frailty_scale_audit_plumbing.rs` and
// `tests/survival/survival/survival_marginal_slope_jacobian_hyperbolic_correction.rs`
// when `SlopeBlockJacobian` construction went crate-internal (layout +
// covariance record; probit scale read from the linearization state). The
// old root-tree contract "Err when family_scalars is None at nonzero β" was
// deliberately replaced by origin-linearization (q ≡ 0) for the pre-fit
// structural audit, so the ports assert the CURRENT contract.

/// Clamped degree-3 knot vector with no internal knots: `len = 8` gives
/// `len - bs_degree - 1 - 1 = 3` monotone I-spline columns, the minimal valid
/// degree-3 wiggle.
fn timewiggle_test_knots() -> Array1<f64> {
    Array1::from_vec(vec![-3.0, -3.0, -3.0, -3.0, 3.0, 3.0, 3.0, 3.0])
}

const TIMEWIGGLE_TEST_DEGREE: usize = 3;
const TIMEWIGGLE_TEST_NCOLS: usize = 3;

/// An n-row timewiggle-active family: `p_base` linear time columns followed by
/// `TIMEWIGGLE_TEST_NCOLS` wiggle amplitudes, `p_m` marginal columns, and a
/// `k`-dimensional slope carrying `covariance`.
///
/// The wiggle tail columns of the three time designs are zero. A wiggle
/// amplitude enters `q` through the B-spline composition `q = h + B(h)·β_w`,
/// not through a linear design column, which is why `time_wiggle_range` is a
/// trailing slice of the time block rather than a separate block.
fn make_timewiggle_test_family(
    n: usize,
    p_base: usize,
    p_m: usize,
    slope_layout: SlopeLayout,
    z: Array2<f64>,
    covariance: MarginalSlopeCovariance,
) -> SurvivalMarginalSlopeFamily {
    let p_time = p_base + TIMEWIGGLE_TEST_NCOLS;
    let padded = |base: f64, scale: f64| {
        let mut design = Array2::<f64>::zeros((n, p_time));
        for row in 0..n {
            for col in 0..p_base {
                design[[row, col]] = base + scale * (((row * 7 + col * 3) as f64) * 0.6).sin();
            }
        }
        DesignMatrix::from(design)
    };

    let event: Array1<f64> =
        Array1::from_iter((0..n).map(|i| if (i * 31 + 7) % 5 >= 3 { 1.0 } else { 0.0 }));
    let weights: Array1<f64> =
        Array1::from_iter((0..n).map(|i| 0.5 + ((i * 13 + 4) % 5) as f64 * 0.1));
    let offset_entry: Array1<f64> = Array1::from_iter((0..n).map(|i| -0.30 + 0.11 * i as f64));
    let offset_exit: Array1<f64> = Array1::from_iter((0..n).map(|i| 0.15 + 0.09 * i as f64));
    // qd1 must stay well above the derivative guard at every perturbed beta.
    let derivative_offset_exit: Array1<f64> =
        Array1::from_iter((0..n).map(|i| 0.8 + 0.05 * ((i * 23 + 1) % 3) as f64));
    let marginal_design =
        Array2::from_shape_fn((n, p_m), |(row, col)| 0.2 + 0.1 * (row + col) as f64 * 0.25);

    SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n,
        entry_at_origin: Arc::new(Array1::from_elem(n, false)),
        event: Arc::new(event),
        weights: Arc::new(weights),
        z: Arc::new(z),
        score_covariance: covariance.into(),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-6,
        design_entry: padded(0.30, 0.10),
        design_exit: padded(0.55, 0.15),
        design_derivative_exit: padded(0.45, 0.05),
        offset_entry: Arc::new(offset_entry),
        offset_exit: Arc::new(offset_exit),
        derivative_offset_exit: Arc::new(derivative_offset_exit),
        marginal_design: DesignMatrix::from(marginal_design),
        slope_layout,
        score_warp: None,
        link_dev: None,
        time_linear_constraints: None,
        time_wiggle_knots: Some(timewiggle_test_knots()),
        time_wiggle_degree: Some(TIMEWIGGLE_TEST_DEGREE),
        time_wiggle_ncols: TIMEWIGGLE_TEST_NCOLS,
        intercept_warm_starts: None,
    }
}

/// The three blocks `current_identifiability_family_scalars` expects, in the
/// order it indexes them: time, marginal, slope.
///
/// The marginal block's `eta` is NOT a placeholder and must equal
/// `marginal_design · beta_marginal`. `row_dynamic_q_values` reads the marginal
/// contribution to `h0`/`h1` from `block_states[1].eta[row]`, whereas
/// the row composition differentiates through the marginal DESIGN. The two
/// agree only for states whose `eta` is in sync with `beta` — which production
/// states always are, and which a hand-built fixture must reproduce or the two
/// routines silently disagree. A zeros `eta` here makes `q` independent of
/// `beta_marginal`, so a finite difference in that direction is exactly `0`
/// while the published gradient row is not: a fixture artifact that looks like
/// a derivative bug.
fn timewiggle_states(
    family: &SurvivalMarginalSlopeFamily,
    beta_time: &Array1<f64>,
    beta_marginal: &Array1<f64>,
    beta_slope: &Array1<f64>,
) -> Vec<ParameterBlockState> {
    let n = family.n;
    let eta_marginal =
        Array1::from_shape_fn(n, |row| family.marginal_design.dot_row(row, beta_marginal));
    vec![
        ParameterBlockState {
            beta: beta_time.clone(),
            eta: Array1::zeros(n),
        },
        ParameterBlockState {
            beta: beta_marginal.clone(),
            eta: eta_marginal,
        },
        ParameterBlockState {
            beta: beta_slope.clone(),
            eta: Array1::zeros(n),
        },
    ]
}

fn timewiggle_scalars(
    family: &SurvivalMarginalSlopeFamily,
    states: &[ParameterBlockState],
) -> Arc<dyn std::any::Any + Send + Sync> {
    <SurvivalMarginalSlopeFamily as CustomFamily>::current_identifiability_family_scalars(
        family, states,
    )
    .expect("current scalars")
    .expect("survival must expose current scalars")
}

/// gam#2473. At nonzero β the timewiggle block Jacobians no longer derive
/// `∂q/∂β` themselves: `981c3174d` moved that derivation into the family's
/// canonical row composition and left the blocks scaling the rows the
/// family publishes on `family_scalars`. This gate pins the derivation at its
/// new home — the rows `current_identifiability_family_scalars` hands out must
/// equal central differences of the family's own forward `q` at the same
/// nonzero β, in both the time and marginal directions and on all three
/// channels (`q0`, `q1`, `qd1`).
#[test]
fn timewiggle_primary_rows_match_finite_differences_of_q_2473() {
    let n = 4usize;
    let p_base = 2usize;
    let p_time = p_base + TIMEWIGGLE_TEST_NCOLS;
    let p_m = 2usize;

    let slope_design = Array2::from_shape_fn((n, 1), |(row, _)| 0.4 + 0.2 * row as f64);
    let slope_offset: Array1<f64> = Array1::from_iter((0..n).map(|i| 0.10 + 0.03 * i as f64));
    let layout = SlopeTopology::shared()
        .materialize_identity(DesignMatrix::from(slope_design), &slope_offset)
        .unwrap();
    let z = Array2::from_shape_fn((n, 1), |(row, _)| -0.5 + 0.3 * row as f64);
    let family = make_timewiggle_test_family(
        n,
        p_base,
        p_m,
        layout,
        z,
        MarginalSlopeCovariance::diagonal(array![1.0]).unwrap(),
    );
    assert!(
        family.flex_timewiggle_active(),
        "the fixture must reach the timewiggle branch or this gate is vacuous",
    );

    let beta_time = Array1::from_iter((0..p_time).map(|j| 0.18 - 0.05 * j as f64));
    let beta_marginal = Array1::from_iter((0..p_m).map(|j| 0.09 + 0.04 * j as f64));
    let beta_slope = array![0.3];
    assert!(
        beta_time.iter().any(|value| *value != 0.0),
        "β must be nonzero: the refusal this gate covers fires only off β = 0",
    );

    let states = timewiggle_states(&family, &beta_time, &beta_marginal, &beta_slope);
    let erased = timewiggle_scalars(&family, &states);
    let scalars = erased
        .downcast_ref::<SurvivalMarginalSlopeFamilyScalars>()
        .expect("survival scalar type");
    let (time_rows, marginal_rows) = scalars.timewiggle_primary_rows.as_ref().expect(
        "a timewiggle-active family must publish canonical q-gradient rows; without them \
         every nonzero-β block Jacobian refuses and the fit loses its analytic Jacobian",
    );
    assert_eq!(time_rows.dim(), (3 * n, p_time));
    assert_eq!(marginal_rows.dim(), (3 * n, p_m));

    let eps = 1e-6;
    let tol = 1e-6;
    for j in 0..p_time {
        let mut plus = beta_time.clone();
        let mut minus = beta_time.clone();
        plus[j] += eps;
        minus[j] -= eps;
        let states_plus = timewiggle_states(&family, &plus, &beta_marginal, &beta_slope);
        let states_minus = timewiggle_states(&family, &minus, &beta_marginal, &beta_slope);
        for row in 0..n {
            let hi = family
                .row_dynamic_q_values(row, &states_plus)
                .expect("forward q at +eps");
            let lo = family
                .row_dynamic_q_values(row, &states_minus)
                .expect("forward q at -eps");
            assert_close(
                (hi.q0 - lo.q0) / (2.0 * eps),
                time_rows[[row, j]],
                tol,
                &format!("dq0/dbeta_time[{j}] row {row}"),
            );
            assert_close(
                (hi.q1 - lo.q1) / (2.0 * eps),
                time_rows[[n + row, j]],
                tol,
                &format!("dq1/dbeta_time[{j}] row {row}"),
            );
            assert_close(
                (hi.qd1 - lo.qd1) / (2.0 * eps),
                time_rows[[2 * n + row, j]],
                tol,
                &format!("dqd1/dbeta_time[{j}] row {row}"),
            );
        }
    }

    for j in 0..p_m {
        let mut plus = beta_marginal.clone();
        let mut minus = beta_marginal.clone();
        plus[j] += eps;
        minus[j] -= eps;
        let states_plus = timewiggle_states(&family, &beta_time, &plus, &beta_slope);
        let states_minus = timewiggle_states(&family, &beta_time, &minus, &beta_slope);
        for row in 0..n {
            let hi = family
                .row_dynamic_q_values(row, &states_plus)
                .expect("forward q at +eps");
            let lo = family
                .row_dynamic_q_values(row, &states_minus)
                .expect("forward q at -eps");
            assert_close(
                (hi.q0 - lo.q0) / (2.0 * eps),
                marginal_rows[[row, j]],
                tol,
                &format!("dq0/dbeta_marginal[{j}] row {row}"),
            );
            assert_close(
                (hi.q1 - lo.q1) / (2.0 * eps),
                marginal_rows[[n + row, j]],
                tol,
                &format!("dq1/dbeta_marginal[{j}] row {row}"),
            );
            assert_close(
                (hi.qd1 - lo.qd1) / (2.0 * eps),
                marginal_rows[[2 * n + row, j]],
                tol,
                &format!("dqd1/dbeta_marginal[{j}] row {row}"),
            );
        }
    }
}

/// gam#2473, the `K > 1` arm.
///
/// At `K = 1` the pre-`981c3174d` `c_i = sqrt(1 + (s·g)²)` and the current
/// `c_i = sqrt(1 + s²·gᵀΣg)` coincide for `Σ = [1]`, so a `P_G = 1` gate stays
/// green over a restored scalar derivation that mis-scales every `K > 1` fit.
/// This pins the vector form against a `Σ ≠ I` the scalar form cannot produce.
#[test]
fn current_scalars_use_the_vector_covariance_scale_at_k_two_2473() {
    let n = 3usize;
    let p_base = 2usize;
    let p_time = p_base + TIMEWIGGLE_TEST_NCOLS;
    let p_m = 2usize;

    let slope_design =
        Array2::from_shape_fn((n, 2), |(row, col)| 1.0 + 0.5 * row as f64 + col as f64);
    let z = Array2::from_shape_fn((n, 2), |(row, col)| {
        -0.4 + 0.2 * row as f64 + 0.1 * col as f64
    });
    let covariance = MarginalSlopeCovariance::diagonal(array![2.0, 0.5]).unwrap();
    let slope_offset: Array1<f64> = Array1::from_iter((0..n).map(|i| 0.10 + 0.03 * i as f64));
    let layout = SlopeTopology::per_score(vec![0..1, 1..2], 2)
        .unwrap()
        .materialize_identity(DesignMatrix::from(slope_design.clone()), &slope_offset)
        .unwrap();
    let mut family = make_timewiggle_test_family(n, p_base, p_m, layout, z, covariance);
    // A per-score slope is not fitted beside a time wiggle.
    (family.time_wiggle_knots, family.time_wiggle_degree) = (None, None);
    family.time_wiggle_ncols = 0;

    let beta_time = Array1::from_iter((0..p_time).map(|j| 0.12 - 0.04 * j as f64));
    let beta_marginal = Array1::from_iter((0..p_m).map(|j| 0.07 + 0.03 * j as f64));
    let beta_slope = array![0.25, -0.15];
    let states = timewiggle_states(&family, &beta_time, &beta_marginal, &beta_slope);
    let erased = timewiggle_scalars(&family, &states);
    let scalars = erased
        .downcast_ref::<SurvivalMarginalSlopeFamilyScalars>()
        .expect("survival scalar type");

    let s = family.probit_frailty_scale();
    for row in 0..n {
        let g0 = slope_design[[row, 0]] * beta_slope[0] + slope_offset[row];
        let g1 = slope_design[[row, 1]] * beta_slope[1] + slope_offset[row];
        let quadratic = 2.0 * g0 * g0 + 0.5 * g1 * g1;
        let expected = (1.0 + s * s * quadratic).sqrt();
        assert_close(
            scalars.c_i[row],
            expected,
            1e-12,
            &format!("c_i at K=2 row {row}"),
        );
        let scalar_form = (1.0 + (s * g0).powi(2)).sqrt();
        assert!(
            (scalars.c_i[row] - scalar_form).abs() > 1e-6,
            "the fixture must separate the vector and scalar c_i forms, otherwise this \
             gate cannot see the drift it exists to catch (row {row})",
        );
    }
}

/// On a law compressed from the scores, moving one score also moves the nodes every row is
/// anchored on, and `rigid_score_zeta_sensitivity` is the whole derivative of the β-score
/// (gam#2484). Without the law's compression record it refuses.
#[test]
fn score_sensitivity_follows_the_law_compressed_from_the_scores_2484() {
    let n = 40;
    let at = |scores: &Array1<f64>| {
        let mut family = make_block_psi_test_family(n);
        family.z = Arc::new(scores.clone().insert_axis(Axis(1)));
        family.gaussian_frailty_sd = Some(0.6);
        family.entry_at_origin = Arc::new(Array1::from_shape_fn(n, |row| row % 4 == 0));
        let build = crate::bms::empirical_measure_sensitivity::build_empirical_z_grid_with_alpha(
            scores.view(),
            family.weights.view(),
            9,
            "law compressed from the test scores",
        )
        .expect("compress the scores");
        let kind = crate::bms::LatentMeasureKind::GlobalEmpirical { grid: build.grid.clone() };
        family.latent_law = SurvivalLatentLaw::from_kind(&kind, n).expect("law").map(Arc::new);
        let states = block_psi_test_block_states(&family, 0.3, 1.4);
        (family, states, build)
    };
    let score = |scores: &Array1<f64>| {
        let (family, states, _) = at(scores);
        let composition = family.row_composition(&states).expect("composition");
        composition.joint_gradient().expect("gradient").1
    };
    let scores = make_block_psi_test_family(n).z.column(0).mapv(|z| (1.3 * z).exp() - 1.2);
    let (family, states, build) = at(&scores);
    let (sensitivity, influence) = family
        .rigid_score_zeta_sensitivity(&states, 2, Some(&build))
        .expect("the law's record makes it differentiable");
    assert!(influence.is_some_and(|influence| influence.dim() == (n, 2)));
    let h = 1e-4;
    for row in 0..n {
        let moved = |step: f64| {
            let mut scores = scores.clone();
            scores[row] += step;
            score(&scores)
        };
        let difference = (moved(h) - moved(-h)) / (2.0 * h);
        for a in 0..2 {
            let label = format!("d(score_{a})/dζ_{row}");
            let tolerance = 1e-5 * (1.0 + difference[a].abs());
            assert_close(sensitivity[[row, a]], difference[a], tolerance, &label);
        }
    }
    assert!(family.rigid_score_zeta_sensitivity(&states, 2, None).is_err());
}

/// `rigid_row_primary_mixed_in_z` must equal a central finite difference of the
/// canonical row program's PRIMARY gradient in the latent score (gam#2768).
///
/// This is the only new row-level mathematics the generated-regressor covariance
/// correction needs: the block scatter that turns it into `∂(score_β)/∂ζ` reuses
/// the production gradient accumulator unchanged, so it is correct by
/// construction, and this gate is what stands behind the chain rule that
/// produces the vector it scatters.
///
/// The grid deliberately spans both censored and event rows, both signs of the
/// slope (`c(g)` is even in `g` while the `s(g)·z` channel is odd, so a sign
/// error in the `L`-channel term survives a positive-only grid), a non-unit
/// probit frailty scale, and a non-unit `covariance_ones` — the last of which is
/// what a hand derivation assuming `Var(z) = 1` would get wrong, because the
/// fitted score covariance is only approximately one.
#[test]
fn rigid_row_primary_mixed_in_z_matches_finite_difference() {
    let derivative_guard = 1e-8;
    let mut checked = 0usize;
    for &(q0, q1, qd1) in &[
        (-1.30, -0.40, 0.90),
        (-2.10, 0.65, 1.70),
        (0.25, 1.10, 0.35),
    ] {
        for &g in &[-0.85_f64, -0.20, 0.0, 0.30, 1.40] {
            for &z in &[-1.75_f64, -0.30, 0.55, 2.20] {
                for &d in &[0.0_f64, 1.0] {
                    for &(w, probit_scale, covariance_ones) in &[
                        (1.0_f64, 1.0_f64, 1.0_f64),
                        (0.7, 0.82, 1.13),
                        (2.4, 1.35, 0.76),
                    ] {
                        let inputs_at = |z_value: f64| RigidRowInputs {
                            row: 0,
                            wi: w,
                            wi_entry: w,
                            di: d,
                            z_sum: z_value,
                            covariance_ones,
                            probit_scale,
                            qd1_lower: derivative_guard,
                            anchor: None,
                        };
                        let primaries = [q0, q1, qd1, g];
                        let analytic = rigid_row_primary_mixed_in_z::<
                            STATIC_SLOPE_PRIMARIES,
                            StaticSlopeGeometry,
                        >(&primaries, &inputs_at(z))
                        .expect("analytic mixed derivative");
                        // Central difference of the primary gradient in z. The
                        // step is scaled to |z| so the relative truncation error
                        // stays ~h² across the grid.
                        let h = 1e-5 * (1.0 + z.abs());
                        let (_, grad_plus, _) =
                            rigid_row_order2::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>(
                                &primaries,
                                &inputs_at(z + h),
                            )
                            .expect("gradient +h");
                        let (_, grad_minus, _) =
                            rigid_row_order2::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>(
                                &primaries,
                                &inputs_at(z - h),
                            )
                            .expect("gradient -h");
                        for axis in 0..4 {
                            let fd = (grad_plus[axis] - grad_minus[axis]) / (2.0 * h);
                            let scale = analytic[axis].abs().max(fd.abs()).max(1.0);
                            assert_close(
                                analytic[axis],
                                fd,
                                2e-5 * scale,
                                &format!(
                                    "mixed d2(NLL)/d(primary {axis})dz at q=({q0},{q1},{qd1}) \
                                     g={g} z={z} d={d} w={w} s={probit_scale} V={covariance_ones}"
                                ),
                            );
                        }
                        checked += 1;
                    }
                }
            }
        }
    }
    assert_eq!(
        checked, 360,
        "the grid must be exercised in full; a silently skipped cell is not a passing gate"
    );
}

/// A time block's exit design with `p_base` base columns and a zero placeholder
/// wiggle tail, the baseline predictor it carries, and the wiggle it declares.
fn placeholder_time_exit_with_wiggle(
    p_base: usize,
) -> (DesignMatrix, Array1<f64>, TimeWiggleBlockInput, Array2<f64>) {
    let n = 40;
    let offset_exit = Array1::from_shape_fn(n, |i| -1.5 + 3.0 * i as f64 / (n - 1) as f64);
    let degree = 3;
    let knots = gam_terms::basis::initializewiggle_knots_from_seed(offset_exit.view(), degree, 2)
        .expect("wiggle knots from the baseline predictor");
    let jacobian = crate::wiggle::monotone_wiggle_basis_from_knots(offset_exit.view(), &knots, degree)
        .expect("warp Jacobian at the baseline predictor");
    let ncols = jacobian.ncols();
    let mut placeholder = Array2::<f64>::zeros((n, p_base + ncols));
    for i in 0..n {
        for j in 0..p_base {
            placeholder[[i, j]] = offset_exit[i].powi(j as i32);
        }
    }
    (
        DesignMatrix::from(placeholder),
        offset_exit,
        TimeWiggleBlockInput { knots, degree, ncols },
        jacobian,
    )
}

fn embedded_penalty(p: usize, range: std::ops::Range<usize>, local: &Array2<f64>) -> Array2<f64> {
    let mut embedded = Array2::<f64>::zeros((p, p));
    embedded.slice_mut(s![range.clone(), range]).assign(local);
    embedded
}

/// gam#3061: a timewiggle-only time block (no base columns) is exactly the
/// production refusal when seeded against its placeholder design; seeded against
/// the acting design, its wiggle penalty reads the warp Jacobian's scale.
#[test]
fn timewiggle_penalties_are_seeded_against_the_warp_jacobian_3061() {
    let (placeholder, offset_exit, wiggle, jacobian) = placeholder_time_exit_with_wiggle(0);
    let wiggle_local = Array2::<f64>::eye(wiggle.ncols);
    let penalties = vec![embedded_penalty(wiggle.ncols, 0..wiggle.ncols, &wiggle_local)];

    let refused = block_log_lambda_seeds(&placeholder, penalties.iter())
        .expect_err("the control must refuse: the placeholder tail has an all-zero Gram");
    assert!(refused.contains("mean Gram diagonal is 0e0"), "{refused}");

    let acting = time_block_acting_exit_design(&placeholder, offset_exit.view(), Some(&wiggle))
        .expect("acting exit design");
    assert_eq!(acting.to_dense(), jacobian, "the wiggle tail must be the warp Jacobian");
    let seeds = time_block_log_lambda_seeds(&acting, &penalties, wiggle.ncols)
        .expect("a wiggle penalty seeds against the Jacobian");
    let expected = block_log_lambda_seeds(&DesignMatrix::from(jacobian.clone()), [&wiggle_local])
        .expect("seed against the Jacobian itself");
    assert_eq!(seeds, expected);

    // The ρ domain is read against the same design, and the placeholder's all-zero
    // Gram carried no resolvability information for it.
    let (lo, hi) =
        crate::fit_orchestration::drivers::penalized_block_rho_domain(&acting, penalties.iter());
    let (placeholder_lo, placeholder_hi) =
        crate::fit_orchestration::drivers::penalized_block_rho_domain(&placeholder, penalties.iter());
    assert!(lo[0].is_finite() && hi[0].is_finite() && lo[0] < hi[0], "[{}, {}]", lo[0], hi[0]);
    assert_ne!(
        (lo[0], hi[0]),
        (placeholder_lo[0], placeholder_hi[0]),
        "the acting design must resolve the wiggle penalty's own domain"
    );
}

/// gam#3061: with base columns beside the wiggle, each time penalty is seeded
/// against the part it acts on, and a penalty coupling the two parts is refused.
#[test]
fn time_penalties_are_seeded_against_the_part_they_act_on_3061() {
    let p_base = 2;
    let (placeholder, offset_exit, wiggle, jacobian) = placeholder_time_exit_with_wiggle(p_base);
    let p = p_base + wiggle.ncols;
    let base_local = array![[0.0, 0.0], [0.0, 1.0]];
    let wiggle_local = Array2::<f64>::eye(wiggle.ncols);
    let penalties = vec![
        embedded_penalty(p, 0..p_base, &base_local),
        embedded_penalty(p, p_base..p, &wiggle_local),
    ];
    let acting = time_block_acting_exit_design(&placeholder, offset_exit.view(), Some(&wiggle))
        .expect("acting exit design");
    let seeds = time_block_log_lambda_seeds(&acting, &penalties, wiggle.ncols)
        .expect("time seeds on the acting design");

    let base_design = DesignMatrix::from(placeholder.to_dense().slice(s![.., ..p_base]).to_owned());
    let base_seed = block_log_lambda_seeds(&base_design, [&base_local]).expect("base seed");
    let wiggle_seed = block_log_lambda_seeds(&DesignMatrix::from(jacobian), [&wiggle_local])
        .expect("wiggle seed");
    assert_relative_eq!(seeds[0], base_seed[0], max_relative = 1e-12);
    assert_relative_eq!(seeds[1], wiggle_seed[0], max_relative = 1e-12);

    let coupled = &penalties[0] + &penalties[1];
    let refused = time_block_log_lambda_seeds(&acting, &[coupled], wiggle.ncols)
        .expect_err("a penalty on both parts has no single scale");
    assert!(refused.contains("couples the base columns"), "{refused}");
}

/// #932: a contracted third or fourth derivative of a rigid row costs less from
/// its derivative list than from the dense `Tower4` it equals.
#[cfg(not(debug_assertions))]
#[test]
fn release_measure_rigid_contractions_vs_generic_tower_932() {
    use gam_math::jet_tower::Tower4;
    use gam_math::paired_timing::{SpeedGate, paired_interleaved};

    let dir_u = [0.7_f64, -1.3, 0.4, 0.6];
    let dir_v = [-0.4_f64, 0.6, 1.1, -0.2];
    let mut gate = SpeedGate::open("RIGID-CONTRACTED-932");
    // One interior row per event branch, whose derivative stacks differ.
    for (point, z_sum, di, probit_scale) in [
        ([-0.7, 0.4, 0.8, -0.3], 0.6, 0.0, 0.75),
        ([0.2, -0.5, 1.4, 0.9], -1.1, 1.0, 1.0),
    ] {
        let inputs = RigidRowInputs {
            row: 0,
            wi: 1.0,
            wi_entry: 1.0,
            di,
            z_sum,
            covariance_ones: 1.0,
            probit_scale,
            qd1_lower: 1.0e-8,
            anchor: None,
        };
        // The nudge moves the slope primary, so no evaluation is loop-invariant.
        let nudged = |nudge: f64| [point[0], point[1], point[2], point[3] + nudge];
        let tower = |nudge: f64| {
            let point = nudged(nudge);
            let vars: [Tower4<4>; 4] = std::array::from_fn(|a| {
                gam_math::jet_scalar::JetScalar::variable(point[a], a)
            });
            rigid_row_nll::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry, _>(&vars, &inputs)
                .expect("dense tower")
        };
        let list = |nudge: f64, order: usize| {
            rigid_row_derivative::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>(
                order,
                &nudged(nudge),
                &inputs,
            )
            .expect("derivative list")
        };
        let third = paired_interleaved(
            15,
            20_000,
            0x9320_C003 ^ (di.to_bits() >> 60),
            |nudge| {
                let t = list(nudge, 3).contract(&dir_u).matrix();
                t[0][0] + t[3][3]
            },
            |nudge| {
                let t3 = tower(nudge).t3;
                (0..4).map(|c| (t3[0][0][c] + t3[3][3][c]) * dir_u[c]).sum()
            },
        );
        gate.faster(&format!("order=3 event={di:.0}"), &third, "production", "generic_tower");
        let fourth = paired_interleaved(
            15,
            20_000,
            0x9320_C004 ^ (di.to_bits() >> 60),
            |nudge| {
                let t = list(nudge, 4).contract(&dir_u).contract(&dir_v).matrix();
                t[0][0] + t[3][3]
            },
            |nudge| {
                let t4 = tower(nudge).t4;
                (0..16)
                    .map(|i| (i / 4, i % 4))
                    .map(|(c, d)| (t4[0][0][c][d] + t4[3][3][c][d]) * dir_u[c] * dir_v[d])
                    .sum()
            },
        );
        gate.faster(&format!("order=4 event={di:.0}"), &fourth, "production", "generic_tower");
    }
    gate.finish();
}

/// gam#2971: a survival intercept is the root of its calibration identity, not
/// of its seed. A deep-tail exit index (`q₁ = −7.7`, the planted index at the
/// fixture's `t = 1e-3` floor, where the marginal failure probability is about
/// 7e-15) is solved cold, then from a warm slot seeded half a unit away. Each
/// root is certified independently: its log-tail residual lies within the
/// resolution the solve publishes, so each sits within that resolution over the
/// log slope of the true root, and two such roots differ by at most twice it.
/// The absolute probability residual this replaces met its `1e-12` at the seed
/// and returned the seed as the root.
#[test]
fn survival_intercept_root_does_not_follow_its_warm_seed_2971() {
    use super::family::{
        SurvivalInterceptSlotKind, SurvivalInterceptWarmStartCache, hash_intercept_warm_start_key,
        new_intercept_warm_start_cache,
    };
    let score_runtime = test_deviation_runtime();
    let link_runtime = test_link_deviation_runtime();
    let h_dim = score_runtime.basis_dim();
    let w_dim = link_runtime.basis_dim();
    let q0v = -8.5_f64;
    let q1v = -7.7_f64;
    let qd1v = 0.9_f64;
    let gv = 0.4_f64;
    let make_family = |cache: Option<Arc<SurvivalInterceptWarmStartCache>>| {
        SurvivalMarginalSlopeFamily {
            jeffreys_armed: true,
            latent_law: None,
            n: 1,
            entry_at_origin: Arc::new(Array1::from_elem(1, false)),
            event: Arc::new(array![1.0]),
            weights: Arc::new(array![1.0]),
            z: Arc::new(array![0.3].insert_axis(Axis(1))),
            score_covariance: unit_score_covariance(),
            gaussian_frailty_sd: None,
            family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
            derivative_guard: 1e-6,
            design_entry: DesignMatrix::from(Array2::zeros((1, 1))),
            design_exit: DesignMatrix::from(Array2::zeros((1, 1))),
            design_derivative_exit: DesignMatrix::from(Array2::zeros((1, 1))),
            offset_entry: Arc::new(array![q0v]),
            offset_exit: Arc::new(array![q1v]),
            derivative_offset_exit: Arc::new(array![qd1v]),
            marginal_design: DesignMatrix::from(Array2::zeros((1, 0))),
            slope_layout: (DesignMatrix::from(Array2::zeros((1, 0)))).into(),
            score_warp: Some(score_runtime.clone()),
            link_dev: Some(link_runtime.clone()),
            time_linear_constraints: None,
            time_wiggle_knots: None,
            time_wiggle_degree: None,
            time_wiggle_ncols: 0,
            intercept_warm_starts: cache,
        }
    };
    let beta_h = Array1::from_iter((0..h_dim).map(|k| 0.04 * (k as f64 + 1.3).sin()));
    let beta_w = Array1::from_iter((0..w_dim).map(|k| 0.035 * (k as f64 + 0.7).cos()));

    let cold = make_family(None);
    let (a_cold, rate_cold) = cold
        .solve_row_survival_intercept_with_slot(q1v, gv, Some(&beta_h), Some(&beta_w), None)
        .expect("cold survival intercept solve");

    // The slot is keyed on every input of the exit equation, exactly as the
    // production solve keys it; the entry equation at `q₀` shares the
    // coefficients and the row but must not share the key.
    let law = cold.flex_law_grid(Some(0)).expect("row law");
    let probit_scale = cold.probit_frailty_scale();
    let exit_key =
        hash_intercept_warm_start_key(q1v, gv, probit_scale, law, Some(&beta_h), Some(&beta_w));
    let entry_key =
        hash_intercept_warm_start_key(q0v, gv, probit_scale, law, Some(&beta_h), Some(&beta_w));
    assert_ne!(
        exit_key, entry_key,
        "equations with different targets must not share a warm-start key"
    );
    let cache = new_intercept_warm_start_cache(1);
    cache.store(0, SurvivalInterceptSlotKind::Exit, a_cold + 0.5, exit_key);
    let warm = make_family(Some(Arc::clone(&cache)));
    let (a_warm, rate_warm) = warm
        .solve_row_survival_intercept_with_slot(
            q1v,
            gv,
            Some(&beta_h),
            Some(&beta_w),
            Some((0, SurvivalInterceptSlotKind::Exit)),
        )
        .expect("warm-seeded survival intercept solve");

    // The resolution is the solve's own.
    let log_target = crate::probability::normal_logcdf(q1v);
    let log_slope = rate_cold.abs();
    let terms = cold
        .flex_index(gv, Some(&beta_h), Some(&beta_w))
        .expect("row index")
        .summed_terms(CalibrationLaw::declared(law));
    let rounding = crate::latent_anchor::anchor_residual_rounding(log_target, terms);
    let resolution = crate::latent_anchor::anchor_residual_resolution(a_cold, log_slope, rounding);
    let bound = 2.0 * resolution / log_slope;
    let gap = (a_warm - a_cold).abs();
    eprintln!(
        "survival intercept 2971: a_cold={a_cold:.15e} a_warm={a_warm:.15e} gap={gap:.3e} \
         bound={bound:.3e} rate_cold={rate_cold:.6e} rate_warm={rate_warm:.6e}"
    );
    assert!(
        log_slope.is_finite() && log_slope > 0.0,
        "the cold root must carry a finite positive log slope: {log_slope:.3e}"
    );
    assert!(
        gap <= bound,
        "a warm seed half a unit from the root moved the certified intercept: a_cold={a_cold:.15e} \
         a_warm={a_warm:.15e} gap={gap:.3e} > bound={bound:.3e}"
    );
}

/// An equal-mass law at `m` standard-normal quantiles: the midpoint rule on the
/// probability scale, whose error on a smooth integrand is O(1/m²).
fn normal_quantile_law(m: usize) -> crate::bms::EmpiricalZGrid {
    let nodes: Vec<f64> = (0..m)
        .map(|k| {
            gam_math::probability::standard_normal_quantile((k as f64 + 0.5) / m as f64)
                .expect("standard-normal quantile")
        })
        .collect();
    crate::bms::EmpiricalZGrid::new(nodes, vec![1.0 / m as f64; m], "normal quantiles")
        .expect("equal-mass normal law")
}

/// gam#2926: the flex program's anchoring residual under a law that is its own
/// `N(0, 1)` vanishes, because the row's intercept anchors exactly that integral,
/// and without flex coefficients the program's residual is the rigid closed form's.
#[test]
fn flex_survival_anchoring_residual_matches_its_calibration_and_the_rigid_form_2926() {
    let family = make_flex_no_wiggle_test_family(8);
    let block_states = flex_no_wiggle_test_block_states(&family);
    let beta_h = family
        .flex_score_beta(&block_states)
        .expect("score-warp coefficients");
    assert!(
        beta_h.is_some(),
        "the fixture must carry score-warp coefficients, or this test measures the rigid form twice"
    );
    let law = normal_quantile_law(4001);
    for &(q, slope) in &[(-1.5, 0.4), (0.3, 0.8), (2.0, -0.6)] {
        let (flex_residual, _, _, _) = family
            .flex_survival_anchoring_residual(q, slope, beta_h, None, &law)
            .expect("flex anchoring residual");
        assert!(
            flex_residual.abs() < 1e-5,
            "under the program's own N(0, 1) the flex residual must vanish: q={q} slope={slope} \
             residual={flex_residual:e}"
        );
        let (through_flex, sd_through_flex, scale_through_flex, _) = family
            .flex_survival_anchoring_residual(q, slope, None, None, &law)
            .expect("rigid anchoring residual through the flex program");
        let (rigid, sd_rigid, scale_rigid, _) =
            crate::bms::estimated_latent_law::closed_form_survival_anchoring_residual(
                q,
                family.probit_frailty_scale() * slope,
                &law,
            );
        assert!(
            (through_flex - rigid).abs() <= 1e-10
                && (sd_through_flex - sd_rigid).abs() <= 1e-10
                && scale_through_flex == scale_rigid,
            "without flex coefficients the program's residual must be the rigid form's: q={q} \
             slope={slope} flex=({through_flex:e}, {sd_through_flex:e}) rigid=({rigid:e}, \
             {sd_rigid:e})"
        );
    }
}

/// gam#2971: a survival event row's likelihood keeps its value and its slope as
/// the row's link-deviation argument `u = a₁ + g·z` crosses the support's right
/// end. The event density carries `ln χ₁`, `χ₁ = 1 + w′(u)`, and outside the
/// support the deviation is flat, so a link basis whose `w′` survives at the end
/// made the row likelihood jump by `ln(1 + w′(end))` there. The inner Newton
/// crept toward that cliff and never certified. The likelihood's gradient reads
/// `w″` through `∂χ₁/∂a`, so its slope jumps as well unless `w″` also vanishes.
///
/// The exit index `q₁*` putting `u` on the end is bisected, and the row
/// likelihood is read at `q₁* ± h, ± 2h, ± 3h`. Each side's three points give a
/// quadratic extrapolation of the value and the slope at `q₁*`. Its gap to the
/// linear extrapolation from the two nearer points is that side's truncation
/// estimate. The two sides must agree within the sum of their estimates.
#[test]
fn link_deviation_row_likelihood_is_c1_across_its_support_end_2971() {
    let score_runtime = test_deviation_runtime();
    let link_seed = array![-2.0, -1.0, 0.0, 1.0, 2.0];
    let link_runtime = build_link_deviation_block_from_knots_design_seed_and_weights(
        &link_seed,
        &link_seed,
        &DeviationBlockConfig {
            degree: 5,
            num_internal_knots: 3,
            penalty_order: 2,
            penalty_orders: vec![1, 2, 3],
            double_penalty: false,
            monotonicity_eps: 1e-4,
        },
    )
    .expect("build the production survival link deviation")
    .runtime;
    let h_dim = score_runtime.basis_dim();
    let w_dim = link_runtime.basis_dim();
    let q0v = -0.25_f64;
    let qd1v = 0.9_f64;
    let gv = 0.4_f64;
    let family = SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n: 1,
        entry_at_origin: Arc::new(Array1::from_elem(1, false)),
        event: Arc::new(array![1.0]),
        weights: Arc::new(array![1.0]),
        z: Arc::new(array![0.3].insert_axis(Axis(1))),
        score_covariance: unit_score_covariance(),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-6,
        design_entry: DesignMatrix::from(Array2::zeros((1, 1))),
        design_exit: DesignMatrix::from(Array2::zeros((1, 1))),
        design_derivative_exit: DesignMatrix::from(Array2::zeros((1, 1))),
        offset_entry: Arc::new(array![q0v]),
        offset_exit: Arc::new(array![0.0]),
        derivative_offset_exit: Arc::new(array![qd1v]),
        marginal_design: DesignMatrix::from(Array2::zeros((1, 0))),
        slope_layout: (DesignMatrix::from(Array2::zeros((1, 0)))).into(),
        score_warp: Some(score_runtime.clone()),
        link_dev: Some(link_runtime.clone()),
        time_linear_constraints: None,
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        intercept_warm_starts: None,
    };
    let beta_h = Array1::from_iter((0..h_dim).map(|k| 0.04 * (k as f64 + 1.3).sin()));
    let beta_w = Array1::from_iter((0..w_dim).map(|k| 0.035 * (k as f64 + 0.7).cos()));
    let z_obs = family.observed_score_projection(0);
    let breakpoints = link_runtime.breakpoints();
    let right_end = breakpoints[breakpoints.len() - 1];
    let last_interior = breakpoints[breakpoints.len() - 2];
    let argument = |q1: f64| -> f64 {
        let (a1, _) = family
            .solve_row_survival_intercept_with_slot(q1, gv, Some(&beta_h), Some(&beta_w), None)
            .expect("exit intercept solve");
        a1 + gv * z_obs
    };
    let neglog = |q1: f64| -> f64 {
        let point = timepoint_exact::flex_row::FlexRowPoint {
            q: [q0v, q1, qd1v],
            slope: gv,
            beta_h: Some(&beta_h),
            beta_w: Some(&beta_w),
        };
        family.flex_row_value_at(0, &point).expect("row neglog")
    };

    // The argument rises with q₁; bisect until the bracket stops shrinking.
    let (mut lo, mut hi) = (-4.0_f64, 4.0_f64);
    assert!(
        argument(lo) < right_end && argument(hi) > right_end,
        "the bracket must straddle the support end {right_end}: u(lo)={:.6} u(hi)={:.6}",
        argument(lo),
        argument(hi)
    );
    loop {
        let mid = 0.5 * (lo + hi);
        if !(mid > lo && mid < hi) {
            break;
        }
        if argument(mid) <= right_end {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let q_star = 0.5 * (lo + hi);
    let h = 1e-3;
    let values: Vec<(f64, f64, f64)> = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]
        .iter()
        .map(|&k: &f64| {
            let q = q_star + k * h;
            (q, argument(q), neglog(q))
        })
        .collect();
    for (q, u, value) in &values {
        eprintln!(
            "support end 2971: q1={q:.12e} u={u:.12e} (end {right_end:.6}) neglog={value:.15e}"
        );
    }
    // Every left point lies in the last span and every right point in the flat
    // tail, so each side's stencil reads one polynomial piece.
    assert!(
        values[..3]
            .iter()
            .all(|&(_, u, _)| u > last_interior && u <= right_end)
            && values[3..].iter().all(|&(_, u, _)| u > right_end),
        "the stencil must sit in the last span on the left and in the tail on the right"
    );
    let side = |near: f64, mid: f64, far: f64, sign: f64| -> (f64, f64, f64, f64) {
        let value = 3.0 * near - 3.0 * mid + far;
        let value_linear = 2.0 * near - mid;
        let slope = sign * (2.5 * near - 4.0 * mid + 1.5 * far) / h;
        let slope_linear = sign * (near - mid) / h;
        (
            value,
            (value - value_linear).abs(),
            slope,
            (slope - slope_linear).abs(),
        )
    };
    let (left_value, left_value_est, left_slope, left_slope_est) =
        side(values[2].2, values[1].2, values[0].2, 1.0);
    let (right_value, right_value_est, right_slope, right_slope_est) =
        side(values[3].2, values[4].2, values[5].2, -1.0);
    let value_gap = (left_value - right_value).abs();
    let slope_gap = (left_slope - right_slope).abs();
    eprintln!(
        "support end 2971: q1*={q_star:.12e} value left={left_value:.15e} right={right_value:.15e} \
         gap={value_gap:.3e} bound={:.3e} | slope left={left_slope:.12e} right={right_slope:.12e} \
         gap={slope_gap:.3e} bound={:.3e}",
        left_value_est + right_value_est,
        left_slope_est + right_slope_est
    );
    assert!(
        value_gap <= left_value_est + right_value_est,
        "the row likelihood jumps at the link support end: gap={value_gap:.3e} > bound={:.3e}",
        left_value_est + right_value_est
    );
    assert!(
        slope_gap <= left_slope_est + right_slope_est,
        "the row likelihood's slope jumps at the link support end: gap={slope_gap:.3e} > \
         bound={:.3e}",
        left_slope_est + right_slope_est
    );
}
