//! Tests for the survival marginal-slope family.

use super::*;
use super::test_support::{rigid_family, varied_family};
use crate::custom_family::CustomFamily;
use approx::assert_relative_eq;
use gam_linalg::matrix::DenseDesignMatrix;
use ndarray::array;

fn assert_close(found: f64, want: f64, tolerance: f64, what: &str) {
    assert!(
        (found - want).abs() <= tolerance,
        "{what}: {found:.12e}, not {want:.12e} within {tolerance:.1e}"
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

/// Twelve rows that enter late. The pooled objective that the pilot slope minimizes has its minimum
/// away from zero.
struct PooledPilot {
    event: Array1<f64>,
    weights: Array1<f64>,
    entry_at_origin: Array1<bool>,
    z: Array1<f64>,
    z_variance: Array1<f64>,
    q0: Array1<f64>,
    q1: Array1<f64>,
    qd1: Array1<f64>,
}

impl PooledPilot {
    fn new() -> Self {
        let n = 12;
        Self {
            event: Array1::from_shape_fn(n, |i| if (i * 7) % 12 < 7 { 1.0 } else { 0.0 }),
            weights: Array1::ones(n),
            entry_at_origin: Array1::from_elem(n, false),
            z: Array1::from_shape_fn(n, |i| (i as f64 - 5.5) / 4.0),
            z_variance: Array1::ones(n),
            q0: Array1::from_elem(n, -2.5),
            q1: Array1::from_shape_fn(n, |i| -0.8 + 0.1 * i as f64),
            qd1: Array1::ones(n),
        }
    }

    fn solve(&self) -> Result<f64, SurvivalMarginalSlopeError> {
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

    fn slope(&self) -> f64 {
        let slope = self.solve().expect("the pilot certifies a minimum of the pooled objective");
        assert!(slope.is_finite() && slope != 0.0, "these rows have a slope, not {slope:e}");
        slope
    }

    /// The negative log-likelihood of all rows and its two derivatives in the slope, each with the
    /// rounding of its sum.
    fn objective(&self, slope: f64) -> [(f64, f64); 3] {
        let n = self.event.len();
        let mut sums = [(0.0, 0.0); 3];
        for i in 0..n {
            let (value, gradient, hessian) = row_primary_closed_form(
                self.q0[i],
                self.q1[i],
                self.qd1[i],
                slope,
                self.z[i],
                self.z_variance[i],
                self.weights[i],
                if self.entry_at_origin[i] { 0.0 } else { self.weights[i] },
                self.event[i],
                0.0,
                1.0,
            )
            .expect("an admissible row");
            for ((sum, size), term) in sums.iter_mut().zip([value, gradient[3], hessian[3][3]]) {
                *sum += term;
                *size += term.abs();
            }
        }
        sums.map(|(sum, size)| (sum, gam_linalg::roundoff::accumulation_band(n, size)))
    }
}

/// gnomon#2336: a row that enters at the time origin has no entry factor in the likelihood, so its
/// entry offset does not move the pilot slope. It does move the slope of rows that enter late.
#[test]
fn pooled_survival_baseline_ignores_origin_entry_offsets_2336() {
    let slope = |entry_at_origin: bool, entry: f64| {
        let mut pilot = PooledPilot::new();
        pilot.entry_at_origin.fill(entry_at_origin);
        pilot.q0.fill(entry);
        pilot.slope()
    };
    assert_eq!(slope(true, -2.5), slope(true, -1.2));
    assert_ne!(slope(false, -2.5), slope(false, -1.2));
}

/// gam#2952: the likelihood reads each score with its variance given the covariates, and so does
/// the pilot: its slope is better there than the one for a variance of one.
#[test]
fn pooled_survival_baseline_solves_at_the_conditional_score_variance_2952() {
    let mut pilot = PooledPilot::new();
    let of_unit_variance = pilot.slope();
    pilot.z_variance.fill(0.25);
    let [(least, rounding), ..] = pilot.objective(pilot.slope());
    let [(other, other_rounding), ..] = pilot.objective(of_unit_variance);
    assert!(
        least < other - (rounding + other_rounding),
        "{least:.15e} is not below {other:.15e}, the objective at the slope of a unit variance"
    );
}

/// gam#4250: the pilot slope becomes part of the model, so it is a root of the pooled score to the
/// rounding of that sum, or the score changes sign between its two neighbors. Before, it was the
/// lowest probe of a search that ended at a cap.
#[test]
fn pooled_survival_baseline_returns_a_certified_score_root_4250() {
    let pilot = PooledPilot::new();
    let slope = pilot.slope();
    let [_, (score, rounding), (curvature, curvature_rounding)] = pilot.objective(slope);
    let [below, above] = [slope.next_down(), slope.next_up()].map(|at| pilot.objective(at)[1].0);
    assert!(
        score.abs() <= rounding || (below <= 0.0 && above >= 0.0),
        "the score at {slope:.17e} is {score:e} with a rounding of {rounding:e}, and {below:e} and \
         {above:e} beside it"
    );
    assert!(curvature > curvature_rounding, "no minimum: the curvature is {curvature:e}");
}

/// gam#4250: a row that does not evaluate is an error with its number, not a slope of zero.
#[test]
fn pooled_survival_baseline_refuses_a_row_that_does_not_evaluate_4250() {
    let mut pilot = PooledPilot::new();
    // A baseline that falls.
    pilot.qd1[3] = -1.0;
    match pilot.solve() {
        Err(SurvivalMarginalSlopeError::NumericalFailure { reason }) => {
            assert!(reason.contains("row 3"), "{reason}");
        }
        other => panic!("not refused: {other:?}"),
    }
}

fn dummy_blockspec(cols: usize) -> ParameterBlockSpec {
    // Block names must differ within a fit.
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

fn deviation_config(degree: usize, num_internal_knots: usize) -> DeviationBlockConfig {
    DeviationBlockConfig {
        degree,
        num_internal_knots,
        penalty_order: 2,
        penalty_orders: vec![1, 2, 3],
        double_penalty: false,
        monotonicity_eps: 1e-4,
    }
}

fn test_deviation_runtime() -> DeviationRuntime {
    let seed = array![-1.0, 0.0, 1.0];
    build_score_warp_deviation_block_from_seed(&seed, &deviation_config(3, 1))
        .expect("a score warp")
        .runtime
}

/// A link deviation with four continuous derivatives, as a survival fit builds it.
fn link_deviation(seed: Array1<f64>, num_internal_knots: usize) -> DeviationRuntime {
    let config = deviation_config(5, num_internal_knots);
    build_link_deviation_block_from_knots_design_seed_and_weights(&seed, &seed, &config)
        .expect("a link deviation")
        .runtime
}

fn test_link_deviation_runtime() -> DeviationRuntime {
    link_deviation(array![-1.0, 0.0, 1.0], 1)
}

/// Two rows with `score_dim` scores, one slope for all of follow-up, no time wiggle and no declared
/// law, so that only the number of scores and the score warp can keep a fit off the anchored frame.
fn flex_gate_spec(score_dim: usize, score_warp: bool) -> SurvivalMarginalSlopeTermSpec {
    let guard = DEFAULT_SURVIVAL_MARGINAL_SLOPE_DERIVATIVE_GUARD;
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
        derivative_guard: guard,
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
            derivative_offset_exit: Array1::from_elem(2, guard),
            penalties: Vec::new(),
            nullspace_dims: Vec::new(),
            initial_log_lambdas: None,
            initial_beta: Some(Array1::zeros(1)),
        },
        timewiggle_block: None,
        slopespec: empty_termspec(),
        // Several scores are fitted with a slope each.
        slopespecs: (score_dim > 1).then(|| vec![empty_termspec(); score_dim]),
        slope_offset: Array1::zeros(2),
        score_warp: score_warp.then(|| deviation_config(3, 1)),
        link_dev: None,
        latent_measure: LatentMeasureSpec::default(),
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

/// gam#2948: a score warp solves each intercept on the law of its score, so one score with a warp
/// can be anchored. Several scores have a joint law and no grid for one, and are refused.
#[test]
fn a_score_warp_anchors_on_a_scalar_law_and_refuses_a_joint_one_2948() {
    let refusal = |scores, warp| anchored_kernel_unavailable_reason(&flex_gate_spec(scores, warp));
    for (scores, warp) in [(1, false), (1, true), (2, false)] {
        assert_eq!(refusal(scores, warp), None, "{scores} scores, a warp: {warp}");
    }
    let joint = refusal(2, true).expect("a joint law has no grid of one score");
    assert!(
        joint.contains("scalar law of ONE score") && joint.contains("no scalar grid"),
        "{joint}"
    );
}

/// The states of the time, marginal and slope blocks at `beta`.
fn states_at(
    family: &SurvivalMarginalSlopeFamily,
    beta: [&Array1<f64>; 3],
) -> Vec<ParameterBlockState> {
    let [time, marginal, slope] = beta.map(Array1::clone);
    let slope_design = family.slope_layout.coefficient_design();
    vec![
        ParameterBlockState { beta: time, eta: Array1::zeros(family.n) },
        ParameterBlockState { eta: family.marginal_design.dot(&marginal), beta: marginal },
        ParameterBlockState { eta: slope_design.dot(&slope), beta: slope },
    ]
}

mod derivatives;
mod anchor_history_2983;
mod per_score_outer_derivatives;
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
        event: Arc::new(Array1::from_shape_fn(n, |i| (i % 2) as f64)),
        z: Arc::new(Array1::from_shape_fn(n, |i| -1.0 + 0.4 * i as f64).insert_axis(Axis(1))),
        gaussian_frailty_sd: Some(sigma),
        design_entry: DesignMatrix::from(Array2::zeros((n, 1))),
        design_exit: DesignMatrix::from(Array2::zeros((n, 1))),
        design_derivative_exit: DesignMatrix::from(Array2::ones((n, 1))),
        offset_entry: Arc::new(Array1::from_shape_fn(n, |i| -0.6 + 0.1 * i as f64)),
        offset_exit: Arc::new(Array1::from_shape_fn(n, |i| 0.1 + 0.1 * i as f64)),
        derivative_offset_exit: Arc::new(Array1::from_elem(n, 0.9)),
        marginal_design: DesignMatrix::from(marginal_design.clone()),
        slope_layout: DesignMatrix::from(Array2::ones((n, 1))).into(),
        ..rigid_family(n)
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
        event: Arc::new(array![0.0]),
        derivative_guard: 1e-4,
        derivative_offset_exit: Arc::new(array![1e-6]),
        ..rigid_family(1)
    };
    let none = Array1::zeros(0);
    let refusal = family
        .compute_row_primary_gradient_hessian_uncached(0, &states_at(&family, [&none; 3]))
        .expect_err("a censored row has a baseline that rises too");
    assert!(refusal.contains("monotonicity violated at row 0"), "{refusal}");
}

/// gam#379: the solver holds `qd1` above its guard to 1e-8 of the size of a design row. On a row of
/// size 6,000 that is 6e-5 below a guard of 1e-6, and the check must call it feasible too, or a
/// proper fit stops. A baseline that really falls is refused.
#[test]
fn validate_time_qd1_accepts_scaled_boundary_overshoot_rejects_real_violation() {
    let guard = 1e-6;
    let validate = |row_size: f64, qd1: f64| {
        let family = SurvivalMarginalSlopeFamily {
            derivative_guard: guard,
            design_derivative_exit: DesignMatrix::from(array![[row_size]]),
            derivative_offset_exit: Arc::new(array![0.0]),
            ..rigid_family(1)
        };
        family.validate_time_qd1_feasible(&array![qd1 / row_size], "proposed")
    };
    let below = guard - 6e-5;
    assert!(super::survival_derivative_guard_violated(below, guard));
    validate(6000.0, below).expect("feasible for the solver");
    let refusal = validate(1.0, -0.5).expect_err("a baseline that falls");
    assert!(refusal.contains("violates monotonicity"), "{refusal}");
}

/// gnomon#2337: the Hessian has the same bits with every number of threads.
#[test]
fn survival_dense_hessian_is_bitwise_invariant_to_the_worker_count_2337() {
    let n = 20_000;
    let wave = |phase: f64, columns: usize| {
        Array2::from_shape_fn((n, columns), |(row, column)| {
            0.2 + 0.11 * column as f64 + 0.07 * (row as f64 + phase).sin()
        })
    };
    let family = SurvivalMarginalSlopeFamily {
        design_entry: DesignMatrix::from(wave(0.0, 1)),
        design_exit: DesignMatrix::from(wave(1.0, 1) + 0.5),
        design_derivative_exit: DesignMatrix::from(wave(2.0, 1) + 1.0),
        marginal_design: DesignMatrix::from(wave(3.0, 2)),
        slope_layout: DesignMatrix::from(wave(4.0, 2)).into(),
        ..varied_family(n)
    };
    let states = states_at(&family, [&array![0.65], &array![0.18, -0.12], &array![-0.2, 0.13]]);
    let (_, loss) = family.rigid_second_order(&states).expect("the rigid rows");
    let bits = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("a pool");
        let hessian = pool.install(|| loss.hessian()).expect("a Hessian");
        assert_eq!(hessian.dim(), (5, 5));
        hessian.mapv(f64::to_bits)
    };
    assert_eq!(bits(1), bits(4));
}

/// gam#2473: with a time wiggle the blocks scale the derivatives of `q0`, `q1` and `qd1` that the
/// family publishes at its coefficients. They are those of the `q` it computes there.
#[test]
fn timewiggle_primary_rows_match_finite_differences_of_q_2473() {
    let n = 4;
    // Cubic splines without an inner knot: three columns of the wiggle after two of the time.
    let (base, wiggle) = (2, 3);
    let time_design = |level: f64, size: f64| {
        DesignMatrix::from(Array2::from_shape_fn((n, base + wiggle), |(row, column)| {
            let wave = ((row * 7 + column * 3) as f64 * 0.6).sin();
            if column < base { level + size * wave } else { 0.0 }
        }))
    };
    let family = SurvivalMarginalSlopeFamily {
        design_entry: time_design(0.30, 0.10),
        design_exit: time_design(0.55, 0.15),
        design_derivative_exit: time_design(0.45, 0.05),
        marginal_design: DesignMatrix::from(Array2::from_shape_fn((n, 2), |(row, column)| {
            0.2 + 0.025 * (row + column) as f64
        })),
        time_wiggle_knots: Some(array![-3.0, -3.0, -3.0, -3.0, 3.0, 3.0, 3.0, 3.0]),
        time_wiggle_degree: Some(3),
        time_wiggle_ncols: wiggle,
        ..varied_family(n)
    };
    let states = |beta: &Array1<f64>| {
        let [time, marginal] =
            [s![..base + wiggle], s![base + wiggle..]].map(|part| beta.slice(part).to_owned());
        states_at(&family, [&time, &marginal, &array![0.3]])
    };
    let beta = array![0.18, 0.13, 0.08, 0.03, -0.02, 0.09, 0.13];
    let scalars = family
        .current_identifiability_family_scalars(&states(&beta))
        .expect("the scalars")
        .expect("a survival family has them");
    let (time, marginal) = scalars
        .downcast_ref::<SurvivalMarginalSlopeFamilyScalars>()
        .and_then(|scalars| scalars.timewiggle_primary_rows.as_ref())
        .expect("a time wiggle publishes its rows");
    let published = ndarray::concatenate(Axis(1), &[time.view(), marginal.view()])
        .expect("both have three rows per person");
    crate::test_support::assert_derivatives(
        "a time wiggle",
        &[("published rows", 1e-6)],
        beta.len(),
        |axis| vec![published.column(axis).to_owned()],
        |axis, step| {
            let states = states(&crate::test_support::moved(&beta, axis, step));
            let q = (0..n)
                .map(|row| family.row_dynamic_q_values(row, &states).expect("the index of a row"))
                .collect::<Vec<_>>();
            let ends = q.iter().map(|q| q.q0).chain(q.iter().map(|q| q.q1));
            vec![ends.chain(q.iter().map(|q| q.qd1)).collect()]
        },
    );
}

/// gam#2473: the scale of a row with two scores is `√(1 + s²·gᵀΣg)` with both slopes and the
/// scores' variances, not the scale of its first slope.
#[test]
fn current_scalars_use_the_vector_covariance_scale_at_k_two_2473() {
    let n = 3;
    let design = Array2::from_shape_fn((n, 2), |(row, col)| 1.0 + 0.5 * row as f64 + col as f64);
    let offset = Array1::from_shape_fn(n, |row| 0.10 + 0.03 * row as f64);
    let family = SurvivalMarginalSlopeFamily {
        z: Arc::new(Array2::zeros((n, 2))),
        score_covariance: MarginalSlopeCovariance::diagonal(array![2.0, 0.5])
            .expect("two variances")
            .into(),
        slope_layout: SlopeTopology::per_score(vec![0..1, 1..2], 2)
            .and_then(|slopes| slopes.materialize_identity(design.clone().into(), &offset))
            .expect("a slope for each score"),
        ..varied_family(n)
    };
    let slope = array![0.25, -0.15];
    let states = states_at(&family, [&Array1::zeros(0), &array![0.07], &slope]);
    let scalars = family
        .current_identifiability_family_scalars(&states)
        .expect("the scalars")
        .expect("a survival family has them");
    let scales = &scalars
        .downcast_ref::<SurvivalMarginalSlopeFamilyScalars>()
        .expect("the scalars of a survival family")
        .c_i;
    for row in 0..n {
        let [first, second] = [0, 1].map(|k| design[[row, k]] * slope[k] + offset[row]);
        let want = (1.0 + 2.0 * first * first + 0.5 * second * second).sqrt();
        assert_close(scales[row], want, 1e-12, &format!("the scale of row {row}"));
    }
}

/// On a law compressed from the scores, moving one score also moves the nodes every row is
/// anchored on, and `score_zeta_sensitivity` is the whole derivative of the β-score (gam#2484), also
/// of a row with a score warp and a link deviation. Without the law's compression record it refuses.
#[test]
fn score_sensitivity_follows_the_law_compressed_from_the_scores_2484() {
    for flexible in [false, true] {
        check_score_sensitivity(flexible);
    }
}

fn check_score_sensitivity(flexible: bool) {
    let n = 40;
    let deviations = if flexible {
        vec![test_deviation_runtime(), test_link_deviation_runtime()]
    } else {
        Vec::new()
    };
    let width = 2 + deviations.iter().map(|runtime| runtime.basis_dim()).sum::<usize>();
    let at = |scores: &Array1<f64>| {
        let mut family = varied_family(n);
        family.score_warp = deviations.first().cloned();
        family.link_dev = deviations.last().cloned();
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
        let mut states = states_at(&family, [&Array1::zeros(0), &array![0.3], &array![1.4]]);
        states.extend(deviations.iter().map(|runtime| ParameterBlockState {
            beta: Array1::from_shape_fn(runtime.basis_dim(), |j| 0.04 - 0.03 * (j % 3) as f64),
            eta: Array1::zeros(n),
        }));
        (family, states, build)
    };
    let score = |scores: &Array1<f64>| {
        let (family, states, _) = at(scores);
        let composition = family.row_composition(&states).expect("composition");
        composition.joint_gradient().expect("gradient").1
    };
    let scores = varied_family(n).z.column(0).mapv(|z| (1.3 * z).exp() - 1.2);
    let (family, states, build) = at(&scores);
    let (sensitivity, influence) = family
        .score_zeta_sensitivity(&states, width, Some(&build))
        .expect("the law's record makes it differentiable");
    assert!(influence.is_some_and(|influence| influence.dim() == (n, width)));
    let h = 1e-4;
    for row in 0..n {
        let moved = |step: f64| {
            let mut scores = scores.clone();
            scores[row] += step;
            score(&scores)
        };
        let difference = (moved(h) - moved(-h)) / (2.0 * h);
        for a in 0..width {
            let label = format!("flexible {flexible}: d(score_{a})/dζ_{row}");
            let tolerance = 1e-5 * (1.0 + difference[a].abs());
            assert_close(sensitivity[[row, a]], difference[a], tolerance, &label);
        }
    }
    assert!(family.score_zeta_sensitivity(&states, width, None).is_err());
}

/// gam#2768: what an estimated first stage of the score adds to the covariance reads the derivative
/// of a row's gradient in its score. Slopes of both signs, for one part of it is even in the slope
/// and one odd, and scores whose variance is not one, which a fitted score's only nearly is.
#[test]
fn rigid_row_primary_mixed_in_z_matches_finite_difference() {
    let check = |primaries: [f64; 4], z: f64, di: f64, [wi, probit_scale, variance]: [f64; 3]| {
        let inputs = |z_sum: f64| RigidRowInputs {
            row: 0,
            wi,
            wi_entry: wi,
            di,
            z_sum,
            covariance_ones: variance,
            probit_scale,
            qd1_lower: 1e-8,
            anchor: None,
        };
        let gradient = |z: f64| {
            rigid_row_order2::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>(&primaries, &inputs(z))
                .expect("a gradient")
                .1
        };
        let mixed = rigid_row_primary_mixed_in_z::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>(
            &primaries,
            &inputs(z),
        )
        .expect("its derivative in the score");
        let h = 1e-5 * (1.0 + z.abs());
        let (up, down) = (gradient(z + h), gradient(z - h));
        for axis in 0..4 {
            let difference = (up[axis] - down[axis]) / (2.0 * h);
            let tolerance = 2e-5 * mixed[axis].abs().max(difference.abs()).max(1.0);
            let what = format!(
                "entry {axis} at {primaries:?}, z = {z}, event {di}, weight {wi}, frailty scale \
                 {probit_scale}, variance {variance}"
            );
            assert_close(mixed[axis], difference, tolerance, &what);
        }
    };
    for [q0, q1, qd1] in [[-1.30, -0.40, 0.90], [-2.10, 0.65, 1.70], [0.25, 1.10, 0.35]] {
        for slope in [-0.85, -0.20, 0.0, 0.30, 1.40] {
            for z in [-1.75, -0.30, 0.55, 2.20] {
                for event in [0.0, 1.0] {
                    for scales in [[1.0, 1.0, 1.0], [0.7, 0.82, 1.13], [2.4, 1.35, 0.76]] {
                        check([q0, q1, qd1, slope], z, event, scales);
                    }
                }
            }
        }
    }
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
        crate::fit_orchestration::drivers::penalized_block_rho_domain(&acting, &penalties);
    let (placeholder_lo, placeholder_hi) =
        crate::fit_orchestration::drivers::penalized_block_rho_domain(&placeholder, &penalties);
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
        SurvivalInterceptSlotKind, SurvivalInterceptWarmStartCache, new_intercept_warm_start_cache,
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
            z: Arc::new(array![0.3].insert_axis(Axis(1))),
            design_entry: DesignMatrix::from(Array2::zeros((1, 1))),
            design_exit: DesignMatrix::from(Array2::zeros((1, 1))),
            design_derivative_exit: DesignMatrix::from(Array2::zeros((1, 1))),
            offset_entry: Arc::new(array![q0v]),
            offset_exit: Arc::new(array![q1v]),
            derivative_offset_exit: Arc::new(array![qd1v]),
            score_warp: Some(score_runtime.clone()),
            link_dev: Some(link_runtime.clone()),
            intercept_warm_starts: cache,
            ..rigid_family(1)
        }
    };
    let beta_h = Array1::from_iter((0..h_dim).map(|k| 0.04 * (k as f64 + 1.3).sin()));
    let beta_w = Array1::from_iter((0..w_dim).map(|k| 0.035 * (k as f64 + 0.7).cos()));

    let cold = make_family(None);
    let cold = cold.flex_rows(Some(&beta_h), Some(&beta_w)).expect("cold rows");
    let (a_cold, rate_cold) =
        cold.intercept(q1v, gv, None).expect("cold survival intercept solve");

    // The slot is keyed on every input of the exit equation, exactly as the
    // production solve keys it; the entry equation at `q₀` shares the
    // coefficients and the row but must not share the key.
    let (exit_key, entry_key) = (cold.key(q1v, gv), cold.key(q0v, gv));
    assert_ne!(
        exit_key, entry_key,
        "equations with different targets must not share a warm-start key"
    );
    let cache = new_intercept_warm_start_cache(1);
    cache.store(0, SurvivalInterceptSlotKind::Exit, a_cold + 0.5, exit_key);
    let warm = make_family(Some(Arc::clone(&cache)));
    let (a_warm, _) = warm
        .flex_rows(Some(&beta_h), Some(&beta_w))
        .and_then(|rows| rows.intercept(q1v, gv, Some((0, SurvivalInterceptSlotKind::Exit))))
        .expect("warm-seeded survival intercept solve");

    // The resolution is the solve's own.
    let log_target = crate::probability::normal_logcdf(q1v);
    let log_slope = rate_cold.abs();
    let [.., summed] = cold
        .deviations
        .at_slope(gv)
        .log_tail(CalibrationLaw::declared(None), a_cold, 1.0)
        .expect("row calibration at its root");
    let rounding = crate::latent_anchor::anchor_residual_rounding(log_target, 0) + summed;
    let resolution = crate::latent_anchor::anchor_residual_resolution(a_cold, log_slope, rounding);
    let bound = 2.0 * resolution / log_slope;
    let gap = (a_warm - a_cold).abs();
    assert!(log_slope.is_finite() && log_slope > 0.0, "the root has a slope: {log_slope:.3e}");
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
    let score_warp = test_deviation_runtime();
    let no_warp = ParameterBlockState {
        beta: Array1::zeros(score_warp.basis_dim()),
        eta: Array1::zeros(8),
    };
    let family =
        SurvivalMarginalSlopeFamily { score_warp: Some(score_warp), ..varied_family(8) };
    let mut block_states = states_at(&family, [&Array1::zeros(0), &array![0.15], &array![0.25]]);
    block_states.push(no_warp);
    let beta_h = family
        .flex_score_beta(&block_states)
        .expect("score-warp coefficients");
    assert!(
        beta_h.is_some(),
        "the fixture must carry score-warp coefficients, or this test measures the rigid form twice"
    );
    let law = normal_quantile_law(4001);
    for &(q, slope) in &[(-1.5, 0.4), (0.3, 0.8), (2.0, -0.6)] {
        let residual = |beta_h| {
            family.flex_rows(beta_h, None).and_then(|rows| rows.anchoring_residual(q, slope, &law))
        };
        let (flex_residual, _, _, _) = residual(beta_h).expect("flex anchoring residual");
        assert!(
            flex_residual.abs() < 1e-5,
            "under the program's own N(0, 1) the flex residual must vanish: q={q} slope={slope} \
             residual={flex_residual:e}"
        );
        let (through_flex, sd_through_flex, scale_through_flex, _) =
            residual(None).expect("rigid anchoring residual through the flex program");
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
    let link_runtime = link_deviation(array![-2.0, -1.0, 0.0, 1.0, 2.0], 3);
    let h_dim = score_runtime.basis_dim();
    let w_dim = link_runtime.basis_dim();
    let q0v = -0.25_f64;
    let qd1v = 0.9_f64;
    let gv = 0.4_f64;
    let family = SurvivalMarginalSlopeFamily {
        z: Arc::new(array![0.3].insert_axis(Axis(1))),
        design_entry: DesignMatrix::from(Array2::zeros((1, 1))),
        design_exit: DesignMatrix::from(Array2::zeros((1, 1))),
        design_derivative_exit: DesignMatrix::from(Array2::zeros((1, 1))),
        offset_entry: Arc::new(array![q0v]),
        derivative_offset_exit: Arc::new(array![qd1v]),
        score_warp: Some(score_runtime.clone()),
        link_dev: Some(link_runtime.clone()),
        ..rigid_family(1)
    };
    let beta_h = Array1::from_iter((0..h_dim).map(|k| 0.04 * (k as f64 + 1.3).sin()));
    let beta_w = Array1::from_iter((0..w_dim).map(|k| 0.035 * (k as f64 + 0.7).cos()));
    let z_obs = family.observed_score_projection(0);
    let breakpoints = link_runtime.breakpoints();
    let right_end = breakpoints[breakpoints.len() - 1];
    let last_interior = breakpoints[breakpoints.len() - 2];
    let rows = family.flex_rows(Some(&beta_h), Some(&beta_w)).expect("rows");
    let argument = |q1: f64| -> f64 {
        let (a1, _) = rows.intercept(q1, gv, None).expect("exit intercept solve");
        a1 + gv * z_obs
    };
    let neglog = |q1: f64| rows.value(0, [q0v, q1, qd1v], gv).expect("row neglog");

    // The argument rises with q₁; bisect until the bracket stops shrinking.
    let (mut lo, mut hi) = (-4.0_f64, right_end + 2.0);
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
