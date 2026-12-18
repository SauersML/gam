//! The coefficient mode of a nonconvex inner objective is a function of the strengths (#2366).
//!
//! The criterion `V(ρ) = ℓ_p(β̂(ρ), ρ)` has one value at ρ only where a rule names one of the modes.
//! A search starts at the end of a continuation from the most smoothed point, and each evaluation
//! publishes the lowest mode its starts reach (#3173). The modes of the wells below are known in
//! closed form.
use super::*;
use crate::anchored_continuation::{
    AnchoredContinuationRefusal, ContinuationSeed, MAX_REFINEMENTS, SweptEndpoint,
    anchored_continuation_seed, coefficient_objective_homotopy_seed, settle_on_one_mode,
};
use crate::test_support::outerobjectivegradienthessian_labeled;

const TILT: f64 = 0.3;

/// One coefficient under `−ℓ(β) = quartic·(β² − 1)² + TILT·β + convex·β²`, by default the tilted
/// double well with the weights 1 and 0. Its deep well is near `β = −1` and its shallow one near
/// `β = 1`. Under the ridge `½λβ²` the shallow one is gone from `λ ≈ 2.66` on, and at large λ the
/// one mode `−TILT/λ` lies on the side of the deep well.
#[derive(Clone)]
struct TiltedDoubleWellFamily {
    quartic: f64,
    convex: f64,
    /// Counts the members built of a homotopy from the convex member `TILT·β + 2β²`, and those
    /// among them at zero. `None` offers no homotopy.
    homotopy_members: Option<[Arc<AtomicUsize>; 2]>,
    /// Whether the family publishes the second derivative of its curvature, which the outer Hessian
    /// needs, and whether it declares that Hessian.
    publishes_second_curvature_derivative: bool,
    declares_outer_hessian: bool,
    /// Whether the family claims to be convex, which is false here. The claim decides whether an
    /// evaluation solves more than one start.
    declares_convex: bool,
}

fn double_well() -> TiltedDoubleWellFamily {
    TiltedDoubleWellFamily {
        quartic: 1.0,
        convex: 0.0,
        homotopy_members: None,
        publishes_second_curvature_derivative: true,
        declares_outer_hessian: true,
        declares_convex: false,
    }
}

impl TiltedDoubleWellFamily {
    fn curvature(&self, block_states: &[ParameterBlockState]) -> Array2<f64> {
        let beta = block_states[0].beta[0];
        array![[self.quartic * (12.0 * beta * beta - 4.0) + 2.0 * self.convex]]
    }
}

impl CustomFamily for TiltedDoubleWellFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = block_states[0].beta[0];
        let well = beta * beta - 1.0;
        let value = self.quartic * well * well + TILT * beta + self.convex * beta * beta;
        let slope = self.quartic * (4.0 * beta * beta * beta - 4.0 * beta)
            + TILT
            + 2.0 * self.convex * beta;
        Ok(FamilyEvaluation {
            log_likelihood: -value,
            blockworking_sets: vec![exact_newton_block(array![-slope], self.curvature(block_states))],
        })
    }

    fn coefficient_mode_homotopy_member(&self, progress: f64) -> Result<Option<Self>, String> {
        let Some([members, zero_members]) = &self.homotopy_members else {
            return Ok(None);
        };
        members.fetch_add(1, Ordering::Relaxed);
        if progress == 0.0 {
            zero_members.fetch_add(1, Ordering::Relaxed);
        }
        let convex = 2.0 * (1.0 - progress);
        Ok(Some(Self { quartic: progress, convex, ..self.clone() }))
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn inner_coefficient_objective_is_globally_convex(&self) -> bool {
        self.declares_convex
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(self.curvature(block_states)))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let beta = block_states[0].beta[0];
        Ok(Some(array![[self.quartic * 24.0 * beta * direction[0]]]))
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_states_finite(block_states, "double well second drift");
        Ok(self
            .publishes_second_curvature_derivative
            .then(|| array![[self.quartic * 24.0 * u[0] * v[0]]]))
    }

    fn outer_hyper_hessian_dense_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        self.declares_outer_hessian && !specs.is_empty()
    }
}

/// Refine a path whose sweep at `2^k` steps ends at the criterion value `script[k]`, or fails
/// for the cause given there. Also returns the step counts it was swept with.
fn follow_script(
    script: &[Result<f64, CustomFamilyError>],
    max_refinements: usize,
) -> (Result<ContinuationSeed, AnchoredContinuationRefusal>, Vec<usize>) {
    // The criterion is resolved to `1/(2n) = 1e-6`.
    let observations = 500_000;
    let mut sweeps = Vec::new();
    let seed = settle_on_one_mode(observations, max_refinements, |steps| {
        sweeps.push(steps);
        let criterion = script[steps.trailing_zeros() as usize].clone().map_err(|cause| {
            AnchoredContinuationRefusal::WaypointFailed { steps, waypoint: steps, cause }
        })?;
        Ok(SweptEndpoint {
            warm_start: crate::assembly::ConstrainedWarmStart {
                rho: array![0.0],
                block_beta: vec![array![criterion]],
                agreement: None,
            },
            predictors: vec![criterion],
            criterion,
        })
    });
    (seed, sweeps)
}

/// Each refinement doubles the solves, so a path that creeps toward its limit must end within
/// its budget (#2661).
#[test]
fn a_creeping_path_ends_within_its_budget_2661() {
    let script: Vec<_> = (0..40).map(|k| Ok(1.0 + 0.999_f64.powi(k))).collect();
    let (seed, sweeps) = follow_script(&script, MAX_REFINEMENTS);
    match seed.map(|seed| seed.steps) {
        Err(AnchoredContinuationRefusal::NotSettled { trail, .. }) => {
            assert_eq!(trail.len(), MAX_REFINEMENTS);
        }
        other => panic!("a creeping criterion gave {other:?}"),
    }
    assert_eq!(sweeps, (0..=MAX_REFINEMENTS).map(|k| 1 << k).collect::<Vec<usize>>());
}

/// The measured path of #2612: 2 and 4 steps agree on a mode that 8 steps leave, and from
/// there on the endpoint stays. The early agreement must neither certify nor refuse.
#[test]
fn an_agreement_that_a_refinement_leaves_does_not_settle_the_path_2612() {
    let script = [10.607, 11.387, 11.387, 10.594, 10.594, 10.594].map(Ok);
    let (seed, sweeps) = follow_script(&script, script.len() - 1);
    let seed = seed.expect("the path settles after its last change of branch");
    assert_eq!(seed.steps, 32);
    assert_eq!(seed.warm_start.block_beta[0][0], 10.594);
    assert_eq!(sweeps, [1, 2, 4, 8, 16, 32]);
}

/// The first sweep jumps from the start to the target, and finer ones may follow the mode that
/// it lost. An agreement across a lost mode counts for nothing, and an error that no shorter
/// step repairs ends the walk.
#[test]
fn a_sweep_that_loses_the_mode_is_refined_2366() {
    let lost = || Err(CustomFamilyError::trial_point("the mode was lost"));
    let (seed, sweeps) =
        follow_script(&[lost(), Ok(1.0), Ok(1.0), lost(), Ok(1.0), Ok(1.0), Ok(1.0)], 6);
    assert_eq!(seed.expect("two agreements in a row follow").steps, 64);
    assert_eq!(sweeps, [1, 2, 4, 8, 16, 32, 64]);

    let script: Vec<_> = (0..=MAX_REFINEMENTS).map(|_| lost()).collect();
    let (seed, sweeps) = follow_script(&script, MAX_REFINEMENTS);
    let refusal = seed.err().expect("no sweep reached the target").to_string();
    assert!(refusal.contains("waypoint 16 of 16 failed"), "{refusal}");
    assert_eq!(sweeps.len(), MAX_REFINEMENTS + 1);

    let structural = Err(CustomFamilyError::UnsupportedConfiguration {
        reason: "the family has no such member".to_string(),
    });
    let (seed, sweeps) = follow_script(&[lost(), structural, Ok(1.0), Ok(1.0), Ok(1.0)], 4);
    assert!(seed.is_err());
    assert_eq!(sweeps, [1, 2]);
}

fn double_well_spec(initial_beta: f64) -> ParameterBlockSpec {
    ParameterBlockSpec {
        initial_beta: Some(array![initial_beta]),
        ..penalized_coefficient("well")
    }
}

fn double_well_options() -> BlockwiseFitOptions {
    BlockwiseFitOptions {
        inner_max_cycles: 200,
        inner_tol: 1e-10,
        outer_max_iter: 50,
        outer_tol: 1e-8,
        rho_lower_bound: Some(-10.0),
        use_outer_hessian: false,
        auto_outer_subsample: false,
        ..BlockwiseFitOptions::default()
    }
}

/// A penalty over all coefficients takes part in the solve of a family with one block and no
/// Hessian workspace: the mode is the stationary point with that penalty, and the reported penalty
/// counts it. With both penalties the tilted wells have a single minimum.
#[test]
fn a_joint_penalty_takes_part_in_the_solve_of_a_single_block() {
    let strength = 6.0_f64;
    let penalty = gam_problem::JointPenaltySpec {
        label: None,
        matrix: array![[1.0]],
        initial_log_lambda: strength.ln(),
        nullspace_dim: 0,
        group: None,
    };
    let bundle = gam_problem::JointPenaltyBundle::new(Arc::new(vec![penalty]), vec![strength.ln()], 1)
        .expect("a penalty on one coefficient");
    let options = BlockwiseFitOptions {
        joint_penalties: Some(Arc::new(bundle)),
        ..double_well_options()
    };
    let inner = inner_blockwise_fit(
        &double_well(),
        &[double_well_spec(-2.0)],
        &[array![0.0]],
        &options,
        None,
    )
    .expect("one minimum");
    assert!(inner.converged);
    let beta = inner.block_states[0].beta[0];
    let slope = 4.0 * beta * (beta * beta - 1.0) + TILT + (1.0 + strength) * beta;
    assert!(slope.abs() < 1e-7, "at {beta} the objective with both penalties still has slope {slope}");
    let expected = 0.5 * (1.0 + strength) * beta * beta;
    assert!((inner.penalty_value - expected).abs() < 1e-9, "{} against {expected}", inner.penalty_value);
}

/// The continuation from the most smoothed point ends in the deep well, bit for bit the same from
/// every seed of the caller. A solve from the seed itself ends in the well the seed lies in (#2366).
#[test]
fn the_continuation_selects_the_deep_well_from_every_seed_2366() {
    let family = double_well();
    let options = double_well_options();
    let rho = array![-6.0];
    let flat = gam_problem::RhoPrior::Flat;
    let continued = [2.0, -2.0, 0.0].map(|seed| {
        let specs = [double_well_spec(seed)];
        let layout = label_layout(&specs);
        let (_, anchor) = resolvability_rho_domain(&specs, &layout, 1, options.rho_lower_bound)
            .expect("the domain of a single penalized term");
        let end =
            anchored_continuation_seed(&family, &specs, &options, &layout, &flat, &anchor, &rho)
                .expect("the continuation reaches the target");
        assert!(end.endpoint_discrepancy <= options.inner_tol, "{}", end.endpoint_discrepancy);
        end.warm_start.block_beta[0][0]
    });
    assert!(continued[0] < -0.5, "{continued:?}");
    assert!(
        continued.iter().all(|mode| mode.to_bits() == continued[0].to_bits()),
        "{continued:?}"
    );
    let direct = [2.0, -2.0].map(|seed| {
        let specs = [double_well_spec(seed)];
        let layout = label_layout(&specs);
        let evaluation = outerobjectivegradienthessian_labeled(
            &family,
            &specs,
            &options,
            &layout,
            &rho,
            None,
            &flat,
            EvalMode::ValueOnly,
        )
        .expect("a solve from the seed");
        assert!(evaluation.inner_converged);
        evaluation.warm_start.block_beta[0][0]
    });
    assert!(direct[0] > 0.5 && direct[1] < -0.5, "{direct:?}");
}

/// A fit of a double well publishes what its curvature is and not what a convex one would be: at the
/// mode the data's part `12β² − 4` of `H = 12β² − 4 + λ` is negative, and the penalty makes `H`
/// positive. The curvature `H − λS`, which the score test of a smooth reads, is published with its
/// sign, and the trace `λ/H` above the rank of 1 without a clamp and as uncertified (#2901).
#[test]
fn a_double_well_fit_publishes_its_negative_curvature_and_its_uncertified_trace_2901() {
    let result = fit_custom_family(&double_well(), &[double_well_spec(2.0)], &double_well_options())
        .expect("a certified double-well mode");
    let bound = result.edf_rank_bound();
    assert!(
        matches!(
            bound[..],
            [gam_solve::estimate::EdfRankBound::Uncertified { smallest_pivot, band }]
                if smallest_pivot < -band
        ),
        "{bound:?}"
    );
    let inference = result.inference.as_ref().expect("the fit computed inference");
    let hessian = inference.penalized_hessian.as_array()[[0, 0]];
    let lambda = result.lambdas[0];
    let exact = lambda / hessian;
    let trace = result.penalty_block_trace()[0];
    assert!(trace > 1.0, "the trace {trace} lies above the rank");
    // One Cholesky solve, one product and one quotient round by `6u = 3ε` together.
    assert!((trace - exact).abs() <= 3.0 * f64::EPSILON * exact, "{trace} against {exact}");
    assert_eq!(result.edf_by_block()[0], 1.0 - trace);

    let curvature = inference.weighted_gram.as_ref().expect("the likelihood's curvature");
    assert_eq!(curvature.dim(), (1, 1));
    let expected = hessian - lambda;
    let band = 4.0 * f64::EPSILON * hessian.abs().max(lambda);
    assert!((curvature[[0, 0]] - expected).abs() <= band, "{curvature} against {expected}");
    assert!(curvature[[0, 0]] < 0.0, "{curvature}");
}

/// Without the second derivative of its curvature a family has no outer Hessian. One that declares
/// the Hessian all the same is refused with the name of what is missing, and one that does not is
/// searched on its gradient. At this optimum the Hessian without that term is 3.50 and the complete
/// one 6.77, so Newton steps on it would shrink the error by 0.93 each.
#[test]
fn a_missing_second_curvature_derivative_is_named() {
    let fit = |publishes_second_curvature_derivative, declares_outer_hessian| {
        let family = TiltedDoubleWellFamily {
            publishes_second_curvature_derivative,
            declares_outer_hessian,
            ..double_well()
        };
        let options = BlockwiseFitOptions { use_outer_hessian: true, ..double_well_options() };
        // One row resolves the criterion to 1/2, and the search then stops where its curvature is
        // negative. A thousand rows resolve its minimum.
        let rows = gam_problem::test_support::spec_from_dense("rows", Array2::ones((1000, 1)));
        let spec = ParameterBlockSpec {
            design: rows.design,
            offset: rows.offset,
            ..double_well_spec(2.0)
        };
        fit_custom_family(&family, &[spec], &options)
    };
    let complete = fit(true, true).expect("the complete Hessian certifies the minimum");
    let certificate = complete.artifacts.criterion_certificate.as_ref();
    assert_eq!(certificate.expect("a searched fit is certified").hessian_psd(), Some(true));
    let refused = fit(false, true).expect_err("a declared Hessian needs all its terms");
    assert!(
        refused.to_string().contains("exact_newton_joint_hessiansecond_directional_derivative"),
        "{refused}"
    );
    let on_gradient = fit(false, false).expect("the gradient alone finds the minimum");
    assert!((on_gradient.log_lambdas[0] - 1.62403028).abs() < 1.0e-5, "{}", on_gradient.log_lambdas);
}

/// A whole fit depends on the model and the data and not on the coefficients the caller passes in:
/// strength and coefficient agree bit for bit from a seed in either well (#2366, #2363).
#[test]
fn production_fit_is_independent_of_the_caller_seed_2366() {
    let [from_positive, from_negative] = [2.0, -2.0].map(|seed| {
        let fit = fit_custom_family(&double_well(), &[double_well_spec(seed)], &double_well_options())
            .expect("a double-well fit");
        [fit.block_states[0].beta[0], fit.log_lambdas[0]]
    });
    assert!(from_positive[0] < 0.0, "the continuation's well; got {from_positive:?}");
    assert_eq!(
        from_positive.map(f64::to_bits),
        from_negative.map(f64::to_bits),
        "{from_positive:?} against {from_negative:?}"
    );
}

/// Every sweep along a family's own homotopy starts at the mode of its zero member, which is built
/// once per path and not once per refinement (#2661). Sweeps in 1, 2 and 4 steps build 0, 1 and 3
/// other members, so more than two members mean that at least three sweeps ran.
#[test]
fn the_homotopy_ladder_solves_its_zero_member_once_2661() {
    let counts = [Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0))];
    let family =
        TiltedDoubleWellFamily { homotopy_members: Some(counts.clone()), ..double_well() };
    let specs = [double_well_spec(-2.0)];
    let seed = coefficient_objective_homotopy_seed(
        &family,
        &specs,
        &double_well_options(),
        &label_layout(&specs),
        &gam_problem::RhoPrior::Flat,
        &array![-2.0],
    );
    let steps = seed.map(|seed| seed.map(|seed| seed.steps));
    let [members, zero_members] = counts.map(|count| count.load(Ordering::Relaxed));
    assert!(members > 2, "too few sweeps to tell: {members} members, {steps:?}");
    assert_eq!(zero_members, 1, "among {members} members, {steps:?}");
}

/// A fit records which rule selected its mode, so that a caller can refuse one that hangs on the
/// seed (#2661). A certified continuation names itself. Without a strength there is no most smoothed
/// point, and the seed selects.
#[test]
fn the_fit_records_which_rule_selected_its_mode_2661() {
    use gam_solve::model_types::CoefficientModeSelection;
    let selection = |spec: ParameterBlockSpec| {
        fit_custom_family(&double_well(), &[spec], &double_well_options())
            .expect("a double-well fit")
            .artifacts
            .coefficient_mode_selection
    };
    let continued = selection(double_well_spec(2.0));
    assert!(
        matches!(
            continued,
            CoefficientModeSelection::AnchoredContinuation { steps, endpoint_discrepancy }
                if steps >= 1 && endpoint_discrepancy.is_finite()
        ),
        "{continued:?}"
    );
    continued.require_rule_selected("double well").expect("the continuation is a rule");

    let seeded = selection(ParameterBlockSpec {
        initial_beta: Some(array![2.0]),
        ..spec_from_dense("unpenalized", array![[1.0]])
    });
    assert!(
        matches!(
            &seeded,
            CoefficientModeSelection::SeedSelected { reason }
                if reason.contains("no smoothing parameter")
        ),
        "{seeded:?}"
    );
    for unruled in [seeded, CoefficientModeSelection::NotRecorded] {
        assert!(unruled.require_rule_selected("double well").is_err(), "{unruled:?}");
    }
}

/// The stationary points of the double well at `rho`, ascending: the real roots of
/// `4β³ + (λ − 4)β + TILT = 0` with `λ = e^ρ`. Below the fold of the shallow well there are three, the
/// deep minimum, the barrier and the shallow minimum, and above it only the first.
fn stationary_points(rho: f64) -> Vec<f64> {
    let p = (rho.exp() - 4.0) / 4.0;
    let q = TILT / 4.0;
    if 4.0 * p * p * p + 27.0 * q * q < 0.0 {
        let radius = 2.0 * (-p / 3.0).sqrt();
        let angle = ((3.0 * q / (2.0 * p)) * (-3.0 / p).sqrt()).acos() / 3.0;
        let mut roots: Vec<f64> = (0..3)
            .map(|k| radius * (angle - 2.0 * std::f64::consts::PI * f64::from(k) / 3.0).cos())
            .collect();
        roots.sort_by(f64::total_cmp);
        roots
    } else {
        let shift = (q * q / 4.0 + p * p * p / 27.0).sqrt();
        vec![(-q / 2.0 + shift).cbrt() + (-q / 2.0 - shift).cbrt()]
    }
}

/// The place of the stationary point nearest to `beta`, and how many there are.
fn nearest_stationary_point(rho: f64, beta: f64) -> (usize, usize) {
    let points = stationary_points(rho);
    let nearest = (0..points.len())
        .min_by(|&i, &j| (beta - points[i]).abs().total_cmp(&(beta - points[j]).abs()))
        .expect("a stationary point");
    (nearest, points.len())
}

fn is_deep_mode(rho: f64, beta: f64) -> bool {
    nearest_stationary_point(rho, beta).0 == 0
}

fn is_shallow_mode(rho: f64, beta: f64) -> bool {
    nearest_stationary_point(rho, beta) == (2, 3)
}

/// `ℓ(β) = −½‖β − c‖²` in two coefficients with `c = (1.3, −0.4)`. Under the penalty `λ·vvᵀ` with
/// `v = (1, −3)` and `λ = 1e9` the product `S_λβ̂` sums terms of order `λ‖β̂‖` to one of order one.
#[derive(Clone)]
struct RoundedQuadraticFamily;

impl RoundedQuadraticFamily {
    fn center() -> Array1<f64> {
        array![1.3, -0.4]
    }
}

impl CustomFamily for RoundedQuadraticFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let residual = Self::center() - &block_states[0].beta;
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * residual.dot(&residual),
            blockworking_sets: vec![exact_newton_block(residual, Array2::eye(2))],
        })
    }
}

/// The rounded quadratic's one block: an identity design and the penalty `vvᵀ`, whose null
/// direction is declared.
fn rounded_quadratic_spec() -> ParameterBlockSpec {
    ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(array![[1.0, -3.0], [-3.0, 9.0]])],
        nullspace_dims: vec![1],
        initial_log_lambdas: array![0.0],
        ..spec_from_dense("rounded", Array2::eye(2))
    }
}

/// A mode at its root to rounding certifies (#2973). At `λ = 1e9` its residual is the rounding of
/// the penalty product, far above the target that `inner_tol` sets, and the certificate asks for no
/// less than that rounding. So does the solve from there at `λ = 2e9`.
#[test]
fn a_mode_at_its_root_to_rounding_certifies_2973() {
    let family = RoundedQuadraticFamily;
    let specs = [rounded_quadratic_spec()];
    let layout = label_layout(&specs);
    let mut mode: Option<crate::assembly::ConstrainedWarmStart> = None;
    for lambda in [1.0e9_f64, 2.0e9] {
        let evaluation = outerobjectivegradienthessian_labeled(
            &family,
            &specs,
            &double_well_options(),
            &layout,
            &array![lambda.ln()],
            mode.as_ref(),
            &gam_problem::RhoPrior::Flat,
            EvalMode::ValueAndGradient,
        )
        .expect("the evaluation at a large strength");
        assert!(evaluation.inner_converged, "no certificate at λ = {lambda:.0e}");
        mode = Some(evaluation.warm_start);
    }
}

/// A direction held at a place moves the mode as its quadratic `½τ(dᵀβ − c)²` says. The criterion
/// gets no strength for it, with a penalty across the blocks beside it and without.
#[test]
fn a_held_direction_moves_the_mode_and_adds_no_strength() {
    let family = RoundedQuadraticFamily;
    let specs = [rounded_quadratic_spec()];
    let direction = array![0.6, 0.8];
    let (strength, place) = (50.0, 2.0);
    let held = gam_problem::HeldDirection { direction: direction.clone(), strength, place };
    let bundle = gam_problem::JointPenaltyBundle::new(Arc::new(Vec::new()), Vec::new(), 2)
        .and_then(|bundle| bundle.holding(held))
        .expect("a held direction");
    let options =
        BlockwiseFitOptions { joint_penalties: Some(Arc::new(bundle)), ..double_well_options() };
    let across = gam_problem::JointPenaltySpec {
        label: None,
        matrix: array![[1.0, 0.0], [0.0, 0.0]],
        initial_log_lambda: 0.0,
        nullspace_dim: 1,
        group: None,
    };
    for joint in [Vec::new(), vec![across]] {
        let layout = crate::penalty_labels::penalty_label_layout_with_joint(
            &specs,
            vec![1],
            joint.clone(),
        )
        .expect("a valid layout");
        let evaluate = |rho: &Array1<f64>| {
            outerobjectivegradienthessian_labeled(
                &family,
                &specs,
                &options,
                &layout,
                rho,
                None,
                &gam_problem::RhoPrior::Flat,
                EvalMode::ValueAndGradient,
            )
            .expect("an evaluation with a held direction")
        };
        let rho = Array1::from_iter([0.3, -0.5].into_iter().take(1 + joint.len()));
        let evaluation = evaluate(&rho);

        let mut curvature =
            Array2::<f64>::eye(2) + array![[1.0, -3.0], [-3.0, 9.0]] * rho[0].exp();
        for (spec, rho) in joint.iter().zip(rho.iter().skip(1)) {
            curvature.scaled_add(rho.exp(), &spec.matrix);
        }
        for ((row, column), value) in curvature.indexed_iter_mut() {
            *value += strength * direction[row] * direction[column];
        }
        let pull = RoundedQuadraticFamily::center() + &(&direction * (strength * place));
        let determinant =
            curvature[[0, 0]] * curvature[[1, 1]] - curvature[[0, 1]] * curvature[[1, 0]];
        let mode = [
            (curvature[[1, 1]] * pull[0] - curvature[[0, 1]] * pull[1]) / determinant,
            (curvature[[0, 0]] * pull[1] - curvature[[1, 0]] * pull[0]) / determinant,
        ];
        for (found, exact) in evaluation.warm_start.block_beta[0].iter().zip(mode) {
            assert!((found - exact).abs() < 1e-8, "coefficient {found}, exactly {exact}");
        }

        assert_eq!(evaluation.gradient.len(), rho.len());
        for (index, &slope) in evaluation.gradient.iter().enumerate() {
            let value = |step: f64| {
                let mut moved = rho.clone();
                moved[index] += step;
                evaluate(&moved).objective
            };
            let difference = (value(1e-4) - value(-1e-4)) / 2e-4;
            assert!(
                (slope - difference).abs() < 1e-6,
                "slope {slope} against the difference {difference} along strength {index}"
            );
        }
    }
}

/// A start in the deep well, as a fit's fixed seed: coefficients at another θ.
fn deep_well_start() -> crate::assembly::ConstrainedWarmStart {
    crate::assembly::ConstrainedWarmStart {
        rho: array![0.0],
        block_beta: vec![array![-2.0]],
        agreement: None,
    }
}

/// A mode replaces the held one only when it is below it by more than comparing the two rounds by,
/// so that a tie within rounding keeps the earlier start (#3173). One ulp below 1 is inside
/// `γ₂·(|a| + |b|) ≈ 4.4e-16`.
#[test]
fn a_tie_within_rounding_keeps_the_earlier_start_3173() {
    let penalized = |value| PenalizedObjective {
        value,
        likelihood_rows: 1,
        penalty_entries: 1,
        ..PenalizedObjective::default()
    };
    let below = |value| penalized(value).resolvably_below(&penalized(1.0));
    assert!(below(0.5));
    assert!(!below(1.0));
    assert!(!below(1.0 - f64::EPSILON / 2.0));
}

/// The published mode is the lower one. The search hears of the incumbent's where that holds more
/// mass, and of nothing where the published one does. The likelier incumbent is made by adding to
/// the deep mode's price, since the tilt alone gives the deep well both. At ρ = 0.5 the shallow
/// mode is near its fold (its correction's share is 1.46, against 0.40 at ρ = −1), and there its
/// Laplace value is no measure of its mass.
#[test]
fn a_likelier_incumbent_is_named_beside_the_published_mode() {
    use gam_solve::estimate::outer_eval_capture::{
        begin_certificate_parts_capture, take_certificate_evidence,
    };
    let family = double_well();
    let specs = [double_well_spec(2.0)];
    let options = double_well_options();
    let layout = label_layout(&specs);
    let deep = deep_well_start();
    type Starts<'a> = [Option<&'a crate::assembly::ConstrainedWarmStart>; 2];
    let evaluate = |rho: f64, starts: Starts<'_>, added: f64| {
        let rho = array![rho];
        begin_certificate_parts_capture();
        let published = evaluate_lowest_mode(
            &family,
            &specs,
            &rho,
            &starts,
            EvalMode::ValueAndGradient,
            |start| {
                correct_labeled_mode(&family, &specs, &options, &layout, &rho, start)
                    .map(|(inner, _)| inner)
            },
            |inner, eval_mode| {
                let mut priced = outerobjective_from_coefficient_mode_labeled(
                    &family,
                    &specs,
                    &options,
                    &layout,
                    &rho,
                    &gam_problem::RhoPrior::Flat,
                    inner,
                    eval_mode,
                )?;
                if priced.warm_start.block_beta[0][0] < 0.0 {
                    priced.objective += added;
                }
                Ok(priced)
            },
        )
        .expect("a mode");
        (published.evaluation, take_certificate_evidence())
    };
    let (published, evidence) = evaluate(-1.0, [None, Some(&deep)], 5.0);
    let beta = published.warm_start.block_beta[0][0];
    assert!(is_deep_mode(-1.0, beta), "the lower mode is published; got {beta}");
    let named = evidence.likelier_optimum.expect("the shallow incumbent holds more mass");
    assert_eq!(named.priced.criterion.to_bits(), published.objective.to_bits());
    assert_eq!(named.priced.penalized_objective, published.inner.objective.value);
    assert!(named.priced.penalized_objective < named.likelier.penalized_objective);
    assert!(named.likelier.criterion < named.priced.criterion);
    assert!(named.likelier.predictors[0][0] > 0.0 && named.priced.predictors[0][1] < 0.0);
    let text = named.to_string();
    assert!(text.contains("two solutions at the same smoothing strengths"), "{text}");

    let (alone, alone_evidence) = evaluate(-1.0, [Some(&deep), None], 5.0);
    assert_eq!(alone.objective.to_bits(), published.objective.to_bits());
    assert_eq!(alone_evidence.likelier_optimum, None, "the published mode is the incumbent's own");
    assert!(!evidence.parts.is_empty());
    assert_eq!(
        format!("{:?}", evidence.parts),
        format!("{:?}", alone_evidence.parts),
        "the published mode's evidence stays"
    );
    let named_at = |rho, added| evaluate(rho, [None, Some(&deep)], added).1.likelier_optimum;
    assert_eq!(named_at(-1.0, 0.0), None, "the deep well has both");
    assert_eq!(named_at(0.5, 5.0), None, "the shallow mode is near its fold");
}

/// Where every start certifies one mode, the search follows it from the accepted iterate alone and
/// solves the other start again after 1, 2, 4, … steps, and at a followed mode's own θ. The
/// double well has one minimum while `e^ρ > 4`, and two at ρ = 0.5.
#[test]
fn a_search_follows_the_mode_its_starts_agree_on_3173() {
    let family = double_well();
    let specs = [double_well_spec(2.0)];
    let options = double_well_options();
    let layout = label_layout(&specs);
    let solves = std::cell::Cell::new(0);
    let incumbent_refuses = std::cell::Cell::new(false);
    let step = |mode: &mut crate::assembly::ConstrainedWarmStart, rho: f64| {
        solves.set(0);
        let rho = array![rho];
        *mode = evaluate_lowest_mode(
            &family,
            &specs,
            &rho,
            &[Some(&*mode), None],
            EvalMode::ValueAndGradient,
            |start| {
                solves.set(solves.get() + 1);
                if start.is_some() && incumbent_refuses.get() {
                    return Err(CustomFamilyError::trial_point("the incumbent's solve"));
                }
                correct_labeled_mode(&family, &specs, &options, &layout, &rho, start)
                    .map(|(inner, _)| inner)
            },
            |inner, eval_mode| {
                outerobjective_from_coefficient_mode_labeled(
                    &family,
                    &specs,
                    &options,
                    &layout,
                    &rho,
                    &gam_problem::RhoPrior::Flat,
                    inner,
                    eval_mode,
                )
            },
        )
        .expect("a mode")
        .evaluation
        .warm_start;
        solves.get()
    };
    let mut mode = deep_well_start();
    let counts = [3.0, 2.9, 2.8, 2.7, 2.6, 2.5, 2.4].map(|rho| step(&mut mode, rho));
    assert_eq!(counts, [2, 1, 2, 1, 1, 2, 1], "the checks come after 1 and 2 followed steps");
    assert!(mode.was_followed());
    assert_eq!(step(&mut mode, 2.4), 2, "a followed mode is checked at its own θ");
    assert!(!mode.was_followed());
    // A search that evaluates each point twice checks at every step. The stretch then grows with
    // the steps made and not with the number of checks.
    for k in 1..=70 {
        let rho = 2.4 - 1e-3 * f64::from(k);
        assert_eq!([step(&mut mode, rho), step(&mut mode, rho)], [1, 2]);
    }
    assert_eq!(mode.agreement, Some(StartAgreement { followed: 0, span: 4 + 1 + 70 }));

    incumbent_refuses.set(true);
    assert_eq!(step(&mut mode, 2.3), 2, "a refused solve brings the other start back");
    assert_eq!(mode.agreement, None);
    incumbent_refuses.set(false);
    assert_eq!(step(&mut mode, 2.2), 2);

    mode.agreement = Some(StartAgreement { followed: 1, span: 1 });
    for rho in [0.5, 0.45] {
        assert_eq!(step(&mut mode, rho), 2, "the starts part, so none is left out again");
        assert!(is_deep_mode(rho, mode.block_beta[0][0]));
        assert_eq!(mode.agreement, None);
    }
}

/// #3173: after a reset no evaluation follows one mode before the walk has accepted a step. The
/// last points of a fit are the certificate's own, and they come after the last reset.
#[test]
fn nothing_is_followed_before_the_walk_has_accepted_a_step_3173() {
    let family = double_well();
    let specs = [double_well_spec(2.0)];
    let options = double_well_options();
    let layout = label_layout(&specs);
    let criterion = crate::outer_search::OuterCriterion {
        specs: &specs,
        options: &options,
        layout: &layout,
        rho_prior: &gam_problem::RhoPrior::Flat,
        hessian_declared: true,
    };
    let accepted_steps = Arc::new(AtomicUsize::new(0));
    let accept_step = || accepted_steps.fetch_add(1, Ordering::Relaxed);
    let mut state =
        CustomOuterState::with_accepted_steps(None, Arc::clone(&accepted_steps))
            .with_fixed_starts(vec![Some(deep_well_start())]);
    // Whether a trial followed the incumbent. A walk's starting iterate is no trial.
    let trial_follows = |state: &mut CustomOuterState, rho: f64| {
        let order = gam_solve::rho_optimizer::OuterEvalOrder::ValueAndGradient;
        criterion
            .evaluate(&family, state, &array![rho], order)
            .expect("the double well has one minimum here");
        state.pending_first_order_mode.as_ref().map(|mode| mode.was_followed())
    };
    assert_eq!(trial_follows(&mut state, 3.0), None);
    assert_eq!(trial_follows(&mut state, 2.9), Some(false), "no step is accepted yet");
    accept_step();
    assert_eq!(trial_follows(&mut state, 2.8), Some(true), "the starts agreed at the last step");
    accept_step();
    state.reset();
    assert_eq!(trial_follows(&mut state, 2.8), None);
    assert_eq!(trial_follows(&mut state, 2.79), Some(false), "a step of the certificate");
}

/// #2349: the criterion at one θ is one value, whichever walk led there. A stalled search therefore
/// has no history of modes to leave, and every evaluation of a search starts by one rule.
///
/// At ρ = 0.5 both wells are minima, and walks from either publish the deeper one. At ρ = 3 the
/// wells are one, and each walk comes to it from another side.
#[test]
fn the_criterion_keeps_no_trace_of_the_walk_2349() {
    let family = double_well();
    let specs = [double_well_spec(2.0)];
    let options = double_well_options();
    let layout = label_layout(&specs);
    let shallow = crate::assembly::ConstrainedWarmStart {
        block_beta: vec![array![2.0]],
        ..deep_well_start()
    };
    let criterion = crate::outer_search::OuterCriterion {
        specs: &specs,
        options: &options,
        layout: &layout,
        rho_prior: &gam_problem::RhoPrior::Flat,
        hessian_declared: true,
    };
    let evaluate = |state: &mut CustomOuterState, rho: f64| {
        let order = gam_solve::rho_optimizer::OuterEvalOrder::ValueAndGradient;
        let eval = criterion.evaluate(&family, state, &array![rho], order).expect("a mode");
        [eval.cost, eval.gradient[0], eval.inner_beta_hint.expect("a mode")[0]]
    };
    // The criterion at `rho` after a walk from `seed` through `steps`. The certificate reads the
    // same bits after a reset, with another point priced in between.
    let after = |seed: &crate::assembly::ConstrainedWarmStart, steps: &[f64], rho: f64| {
        let accepted = Arc::new(AtomicUsize::new(0));
        let mut state =
            CustomOuterState::with_accepted_steps(Some(seed.clone()), Arc::clone(&accepted))
                .with_fixed_starts(vec![Some(deep_well_start()), None]);
        for &step in steps {
            evaluate(&mut state, step);
            accepted.fetch_add(1, Ordering::Relaxed);
        }
        let found = evaluate(&mut state, rho);
        accepted.fetch_add(1, Ordering::Relaxed);
        evaluate(&mut state, rho - 0.02);
        state.reset();
        let again = evaluate(&mut state, rho);
        assert_eq!(again.map(f64::to_bits), found.map(f64::to_bits), "rho={rho} after {steps:?}");
        found
    };
    let deep = deep_well_start();
    for (rho, near) in [(0.5, [0.4, 0.45]), (3.0, [3.1, 3.05])] {
        let [value, gradient, beta] = after(&deep, &[], rho);
        assert!(rho > 1.0 || is_deep_mode(rho, beta), "rho={rho} published beta={beta}");
        for seed in [&deep, &shallow] {
            for steps in [&[] as &[f64], &[2.0], &near] {
                let [other_value, other_gradient, other_beta] = after(seed, steps, rho);
                let bound = gam_solve::rho_optimizer::outer_value_agreement_bound(value, other_value);
                assert!(
                    (value - other_value).abs() <= bound,
                    "V({rho}) is {other_value:.17e} after {steps:?}, against {value:.17e}"
                );
                assert!((gradient - other_gradient).abs() <= 1e-8 * (1.0 + gradient.abs()));
                assert!((beta - other_beta).abs() <= 1e-8);
            }
        }
    }
}

/// The fit's fixed starts are solved beside the incumbent's at every θ but one where the rule already
/// published the incumbent's mode against them (#3173). A mode that a search only followed there was
/// not selected against them.
#[test]
fn the_fixed_starts_are_left_out_only_where_the_rule_already_published_3173() {
    let mut state = CustomOuterState::new(None).with_fixed_starts(vec![Some(deep_well_start())]);
    let (theta, other) = (array![0.5], array![0.6]);
    assert_eq!(state.mode_starts_for(&theta).len(), 2);
    let incumbent =
        crate::assembly::ConstrainedWarmStart { rho: theta.clone(), ..deep_well_start() };
    state.record_first_order_mode(incumbent);
    assert_eq!(state.mode_starts_for(&theta).len(), 1);
    assert_eq!(state.mode_starts_for(&other).len(), 2);
    let incumbent = state.warm_cache.as_mut().expect("the recorded mode");
    incumbent.agreement = Some(StartAgreement { followed: 1, span: 2 });
    assert_eq!(state.mode_starts_for(&theta).len(), 2);
}

/// The drivers with their own hyperparameters hand an evaluation one start, their incumbent's. It is
/// completed once with the fit's fixed start, so that the walk does not choose what is published
/// (#3173). At ρ = 0.5 the incumbent is in the shallow well and the blocks start in the deep, lower
/// one. A family that declares one mode is solved from the start it was given.
#[test]
fn an_exact_joint_evaluation_completes_its_starts_with_the_fits_fixed_start_3173() {
    let evaluate = |declares_convex: bool, with_fixed_start: bool| {
        let family = TiltedDoubleWellFamily { declares_convex, ..double_well() };
        let incumbent = CustomFamilyWarmStart {
            inner: crate::assembly::ConstrainedWarmStart {
                rho: array![0.4],
                block_beta: vec![array![2.0]],
                agreement: None,
            },
        };
        let mut starts = vec![Some(incumbent)];
        if with_fixed_start {
            starts.push(None);
        }
        let selection = evaluate_custom_family_joint_hyper_best_mode_shared(
            &family,
            &[double_well_spec(-2.0)],
            &double_well_options(),
            &array![0.5],
            Arc::new(test_design_hyper_layout(vec![Vec::new()])),
            &starts,
            EvalMode::ValueOnly,
        )
        .expect("an evaluation at rho=0.5 certifies a mode");
        let mode = selection.result.warm_start.block_beta_view(0).expect("one coefficient")[0];
        (selection.rejected_candidates.len(), mode)
    };
    let (solved, published) = evaluate(false, false);
    assert_eq!(solved, 2);
    assert!(is_deep_mode(0.5, published), "{published}");
    assert_eq!(evaluate(false, true).0, 2, "the fixed start is taken once");
    let (solved, carried) = evaluate(true, false);
    assert_eq!(solved, 1);
    assert!(is_shallow_mode(0.5, carried), "{carried}");
}

/// The double well beside a second block that does not couple to it, `½(γ − 1)²`. A start past the
/// saddle of the double well has to be split across the blocks.
#[derive(Clone)]
struct DecoupledTwoBlockDoubleWellFamily;

impl CustomFamily for DecoupledTwoBlockDoubleWellFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let (beta, gamma) = (block_states[0].beta[0], block_states[1].beta[0]);
        let well = beta * beta - 1.0;
        Ok(FamilyEvaluation {
            log_likelihood: -(well * well + TILT * beta + 0.5 * (gamma - 1.0) * (gamma - 1.0)),
            blockworking_sets: vec![
                exact_newton_block(
                    array![-(4.0 * beta * beta * beta - 4.0 * beta + TILT)],
                    array![[12.0 * beta * beta - 4.0]],
                ),
                exact_newton_block(array![-(gamma - 1.0)], array![[1.0]]),
            ],
        })
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn likelihood_blocks_uncoupled(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        let beta = block_states[0].beta[0];
        Ok(Some(array![[12.0 * beta * beta - 4.0, 0.0], [0.0, 1.0]]))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let beta = block_states[0].beta[0];
        Ok(Some(array![[24.0 * beta * direction[0], 0.0], [0.0, 0.0]]))
    }
}

/// A published mode near its fold spends one start past its saddle, and the mode found there is
/// published where it is lower (#3173). Both evaluations solve from a seed in the shallow well alone,
/// where the deep one is lower. At ρ = 0.5 the correction `5t₃²/(24σ³)` of the shallow mode is 1.46,
/// above the barrier, and at ρ = 0 it is below one and nothing is spent. The quadratic block at ρ = 2
/// is stiffer than the shallow mode at both.
#[test]
fn a_published_mode_near_its_fold_is_probed_past_its_saddle_3173() {
    let quadratic =
        ParameterBlockSpec { name: "quadratic".to_string(), ..double_well_spec(0.0) };
    let specs = [double_well_spec(2.0), quadratic];
    let options = double_well_options();
    let layout = label_layout(&specs);
    let evaluate = |well_rho: f64| {
        let evaluation = evaluate_labeled_lowest_mode(
            &DecoupledTwoBlockDoubleWellFamily,
            &specs,
            &options,
            &layout,
            &array![well_rho, 2.0],
            &[None],
            &gam_problem::RhoPrior::Flat,
            EvalMode::ValueAndGradient,
        )
        .expect("an evaluation from the shallow seed certifies a mode");
        (evaluation.warm_start.block_beta[0][0], evaluation.incumbent_mode_excess)
    };
    let (crossed, excess) = evaluate(0.5);
    assert!(is_deep_mode(0.5, crossed), "{crossed}");
    assert!(excess.is_some_and(|excess| excess > 0.0), "the shallow mode sat above: {excess:?}");
    let (kept, excess) = evaluate(0.0);
    assert!(is_shallow_mode(0.0, kept), "{kept}");
    assert_eq!(excess, None, "nothing was selected");
}

/// `f(β; ρ) = −Σᵢ aᵢ·exp(−½((β − cᵢ)/w)²) + ½e^ρβ²`: three wells, each deeper than the one to
/// its right.
#[derive(Clone)]
struct ThreeWellFamily;

impl ThreeWellFamily {
    /// The derivative of `−ℓ` of an order up to three.
    fn derivative(block_states: &[ParameterBlockState], order: usize) -> f64 {
        const WIDTH: f64 = 0.7;
        let beta = block_states[0].beta[0];
        [(1.0, 2.0), (1.4, 0.0), (4.0, -2.0)]
            .into_iter()
            .map(|(depth, center): (f64, f64)| {
                let u = (beta - center) / WIDTH;
                let hermite = [1.0, -u, u * u - 1.0, 3.0 * u - u * u * u][order];
                -depth * (-0.5 * u * u).exp() * hermite / WIDTH.powi(order as i32)
            })
            .sum()
    }
}

impl CustomFamily for ThreeWellFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        Ok(FamilyEvaluation {
            log_likelihood: -Self::derivative(block_states, 0),
            blockworking_sets: vec![exact_newton_block(
                array![-Self::derivative(block_states, 1)],
                array![[Self::derivative(block_states, 2)]],
            )],
        })
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(array![[Self::derivative(block_states, 2)]]))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(array![[Self::derivative(block_states, 3) * direction[0]]]))
    }
}

/// #3173: at `λ = 0.2` the right and the middle well both sit near their folds, with shares of
/// 10.6 and 2.4, and the left one does not. From the right well one crossing reaches the middle
/// mode, whose own fold asks for the next. Stopping after the first would publish the middle mode
/// here and the left one when the search returns to this θ from the middle mode.
#[test]
fn crossings_repeat_until_the_published_mode_is_its_own_answer_3173() {
    let options = double_well_options();
    let evaluate = |start: f64| {
        evaluate_custom_family_joint_hyper_best_mode_shared(
            &ThreeWellFamily,
            &[double_well_spec(start)],
            &options,
            &array![0.2_f64.ln()],
            Arc::new(test_design_hyper_layout(vec![Vec::new()])),
            &[],
            EvalMode::ValueOnly,
        )
        .expect("an evaluation certifies a mode")
    };
    let mode_of = |selection: &CustomFamilyJointHyperModeSelection| {
        selection.result.warm_start.block_beta_view(0).expect("one coefficient")[0]
    };
    let crossed = evaluate(2.0);
    assert_eq!(
        crossed.rejected_candidates.len(),
        3,
        "the right well's mode, the middle one past its saddle, and the left one past that"
    );
    assert_eq!(crossed.selected_candidate, 2);
    let published = mode_of(&crossed);
    assert!((published + 1.93757).abs() < 1e-4, "the left well's mode; got {published}");
    let again = evaluate(published);
    assert_eq!(again.selected_candidate, 0, "the published mode is its own answer");
    assert!((mode_of(&again) - published).abs() < 1e-8);
    assert!((again.result.objective - crossed.result.objective).abs() < 1e-10);
}
