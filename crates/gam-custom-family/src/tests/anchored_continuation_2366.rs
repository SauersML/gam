//! #2366: the inner mode must be a FUNCTION of ρ, not a functional of the seed.
//!
//! The profiled outer criterion is `V(ρ) = ℓ_p(θ̂(ρ), ρ)`. When `ℓ_p(·, ρ)` is
//! nonconvex its `argmin` is a set, so `V` is a function of ρ only once a
//! selection rule fixes which element is meant. `anchored_continuation_seed`
//! supplies that rule: `θ̂(ρ)` is the endpoint of the continuation from the
//! most smoothed point, where the term sits on its penalty nullspace and the
//! mode is unique.
//!
//! These tests are built on a fixture whose two modes are known in closed form,
//! and — critically — they include a CONTROL that proves the fixture actually
//! discriminates. A seed-invariance assertion on a unimodal problem would pass
//! no matter what the code did.
use super::*;
use crate::anchored_continuation::{
    AnchoredContinuationRefusal, ContinuationSeed, MAX_REFINEMENTS, SweptEndpoint,
    anchored_continuation_seed, coefficient_objective_homotopy_seed, settle_on_one_mode,
};
use crate::test_support::outerobjectivegradienthessian_labeled;

/// A one-coefficient family with two known, unequal modes.
///
/// The log-likelihood is `−w(β)` for the tilted double well
///
/// ```text
///     w(β) = (β² − 1)² + c·β,      c = TILT > 0
/// ```
///
/// which has a deep well near `β = −1` (value `≈ −c`) and a shallow well near
/// `β = +1` (value `≈ +c`), separated by a barrier at `β = 0`. The observed
/// information `−d²ℓ/dβ² = 12β² − 4` is genuinely indefinite between the wells,
/// so this is a real nonconvex inner problem rather than a convex one dressed up
/// as one, and `exact_newton_joint_hessian_beta_dependent` is honestly `true`.
///
/// Under the ridge penalty `½λβ²` the barrier is convexified for `λ > 4`, and
/// the unique mode there is `β ≈ −c/(λ−4) < 0`: the maximally-smoothed anchor
/// sits on the DEEP well's side. That is the whole point of anchoring — the
/// continuation from maximal smoothing tracks the deep well, while a caller's
/// coefficients on the other side of the barrier fall into the shallow one.
#[derive(Clone)]
struct TiltedDoubleWellFamily {
    tilt: f64,
    outer_curvature_calls: Option<Arc<AtomicUsize>>,
    /// `Some(t)` on a homotopy member at progress `t`, `None` on the production
    /// family — which evaluates its expressions term for term as it always has, so
    /// every other fixture in this file reads bit-identical arithmetic (gam#2661).
    homotopy_progress: Option<f64>,
    /// Counts every homotopy member this family is asked to construct, and every
    /// ZERO member separately, so a test can count the zero-member solves one ladder
    /// pays. `None` offers no homotopy at all, which is what every other fixture here
    /// wants: the seed tries the objective homotopy BEFORE the anchored continuation.
    homotopy_builds: Option<Arc<AtomicUsize>>,
    homotopy_zero_builds: Option<Arc<AtomicUsize>>,
    /// Whether the family publishes `d⁴w/dβ⁴`, which the outer Hessian needs.
    publishes_second_curvature_derivative: bool,
    /// Whether the family declares an outer Hessian.
    declares_outer_hessian: bool,
}

/// The convexifier a homotopy member blends the double well into, so the zero
/// member's coefficient mode is unique as the homotopy contract requires: at
/// `progress = 0` the objective is `c·β + κ·β²` with `κ > 0`, whose observed
/// information `2κ` is positive definite on its own.
const HOMOTOPY_CONVEXIFIER: f64 = 2.0;

impl TiltedDoubleWellFamily {
    fn new(tilt: f64) -> Self {
        Self {
            tilt,
            outer_curvature_calls: None,
            homotopy_progress: None,
            homotopy_builds: None,
            homotopy_zero_builds: None,
            publishes_second_curvature_derivative: true,
            declares_outer_hessian: true,
        }
    }

    /// The same family, offering the Jeffreys-style objective homotopy and counting
    /// what it is asked to build.
    fn with_homotopy(tilt: f64, builds: &Arc<AtomicUsize>, zero_builds: &Arc<AtomicUsize>) -> Self {
        Self {
            homotopy_builds: Some(Arc::clone(builds)),
            homotopy_zero_builds: Some(Arc::clone(zero_builds)),
            ..Self::new(tilt)
        }
    }

    /// `(quartic weight, convexifier weight)` at a homotopy member, `None` on the
    /// production family.
    fn homotopy_weights(&self) -> Option<(f64, f64)> {
        self.homotopy_progress
            .map(|progress| (progress, (1.0 - progress) * HOMOTOPY_CONVEXIFIER))
    }

    fn beta(block_states: &[ParameterBlockState]) -> Result<f64, String> {
        block_states
            .first()
            .ok_or_else(|| "missing block 0".to_string())?
            .beta
            .first()
            .copied()
            .ok_or_else(|| "missing coefficient".to_string())
    }
}

impl CustomFamily for TiltedDoubleWellFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = Self::beta(block_states)?;
        let well = beta * beta - 1.0;
        if let Some((quartic, convex)) = self.homotopy_weights() {
            return Ok(FamilyEvaluation {
                log_likelihood: -(quartic * well * well + self.tilt * beta + convex * beta * beta),
                blockworking_sets: vec![exact_newton_block(
                    array![
                        -(quartic * (4.0 * beta * beta * beta - 4.0 * beta)
                            + self.tilt
                            + 2.0 * convex * beta)
                    ],
                    array![[quartic * (12.0 * beta * beta - 4.0) + 2.0 * convex]],
                )],
            });
        }
        Ok(FamilyEvaluation {
            log_likelihood: -(well * well + self.tilt * beta),
            blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                // dℓ/dβ, and the observed information −d²ℓ/dβ².
                gradient: array![-(4.0 * beta * beta * beta - 4.0 * beta + self.tilt)],
                hessian: SymmetricMatrix::Dense(array![[12.0 * beta * beta - 4.0]]),
            }],
        })
    }

    fn coefficient_mode_homotopy_member(&self, progress: f64) -> Result<Option<Self>, String> {
        if !progress.is_finite() || !(0.0..=1.0).contains(&progress) {
            return Err(format!(
                "tilted double-well homotopy progress must lie in [0, 1], got {progress}"
            ));
        }
        let Some(builds) = self.homotopy_builds.as_ref() else {
            return Ok(None);
        };
        builds.fetch_add(1, Ordering::Relaxed);
        if progress == 0.0
            && let Some(zero_builds) = self.homotopy_zero_builds.as_ref()
        {
            zero_builds.fetch_add(1, Ordering::Relaxed);
        }
        Ok(Some(Self {
            homotopy_progress: Some(progress),
            ..self.clone()
        }))
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        let beta = Self::beta(block_states)?;
        if let Some((quartic, convex)) = self.homotopy_weights() {
            return Ok(Some(array![[
                quartic * (12.0 * beta * beta - 4.0) + 2.0 * convex
            ]]));
        }
        Ok(Some(array![[12.0 * beta * beta - 4.0]]))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let beta = Self::beta(block_states)?;
        let step = direction.first().copied().unwrap_or(0.0);
        if let Some((quartic, _)) = self.homotopy_weights() {
            return Ok(Some(array![[quartic * 24.0 * beta * step]]));
        }
        Ok(Some(array![[24.0 * beta * step]]))
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Self::beta(block_states)?;
        let quartic = self.homotopy_weights().map_or(1.0, |(quartic, _)| quartic);
        Ok(self
            .publishes_second_curvature_derivative
            .then(|| array![[quartic * 24.0 * u[0] * v[0]]]))
    }

    fn outer_hyper_hessian_dense_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        self.declares_outer_hessian && !specs.is_empty()
    }

    fn exact_newton_outer_curvature(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<ExactNewtonOuterCurvature>, String> {
        let Some(calls) = self.outer_curvature_calls.as_ref() else {
            return Ok(None);
        };
        calls.fetch_add(1, Ordering::Relaxed);
        let beta = Self::beta(block_states)?;
        let hessian = match self.homotopy_weights() {
            Some((quartic, convex)) => {
                array![[quartic * (12.0 * beta * beta - 4.0) + 2.0 * convex]]
            }
            None => array![[12.0 * beta * beta - 4.0]],
        };
        Ok(Some(ExactNewtonOuterCurvature {
            hessian,
            rho_curvature_scale: 1.0,
            hessian_logdet_correction: 0.0,
        }))
    }
}

const TILT: f64 = 0.3;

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
        &TiltedDoubleWellFamily::new(TILT),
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

/// A coefficient solve assembles no determinant curvature, and the criterion at the mode it
/// returns assembles it once: a continuation waypoint, which only needs the mode, pays for
/// nothing else.
#[test]
fn continuation_corrector_builds_only_the_coefficient_product_2714() {
    let outer_curvature_calls = Arc::new(AtomicUsize::new(0));
    let family = TiltedDoubleWellFamily {
        outer_curvature_calls: Some(Arc::clone(&outer_curvature_calls)),
        ..TiltedDoubleWellFamily::new(TILT)
    };
    let specs = vec![double_well_spec(-2.0)];
    let options = double_well_options();
    let rho = array![-2.0];
    let penalty_counts = vec![1];
    let per_block = split_log_lambdas(&rho, &penalty_counts).expect("one penalty block");

    let mode = inner_blockwise_fit(&family, &specs, &per_block, &options, None)
        .expect("coefficient solve");
    assert!(mode.converged);
    assert_eq!(outer_curvature_calls.load(Ordering::Relaxed), 0);
    let beta = mode.block_states[0].beta[0];
    let evaluation = evaluate_custom_family_hyper_from_coefficient_mode(
        &family,
        &specs,
        &options,
        &penalty_counts,
        &rho,
        Array1::zeros(0),
        gam_problem::RhoPrior::Flat,
        mode,
        EvalMode::ValueOnly,
    )
    .expect("criterion at the owned mode");
    assert_eq!(outer_curvature_calls.load(Ordering::Relaxed), 1);
    assert_eq!(evaluation.warm_start.block_beta[0][0].to_bits(), beta.to_bits());
}

/// Solve the inner problem at `rho` exactly the way the outer search does, from
/// the seed carried in `specs` — i.e. the pre-#2366 "whatever the caller handed
/// us" mode.
fn cold_direct_mode(
    family: &TiltedDoubleWellFamily,
    specs: &[ParameterBlockSpec],
    rho: f64,
) -> f64 {
    let options = double_well_options();
    let layout = label_layout(specs);
    let eval = outerobjectivegradienthessian_labeled(
        family,
        specs,
        &options,
        &layout,
        &array![rho],
        None,
        &gam_problem::RhoPrior::Flat,
        EvalMode::ValueOnly,
    )
    .expect("cold-direct inner solve");
    assert!(
        eval.inner_converged,
        "cold-direct inner solve must converge"
    );
    eval.warm_start.block_beta[0][0]
}

fn continuation_mode(
    family: &TiltedDoubleWellFamily,
    specs: &[ParameterBlockSpec],
    rho: f64,
) -> f64 {
    let options = double_well_options();
    let layout = label_layout(specs);
    let (_, anchor) = resolvability_rho_domain(specs, &layout, 1, options.rho_lower_bound)
        .expect("the resolvability domain of a single penalized term");
    let certified = anchored_continuation_seed(
        family,
        specs,
        &options,
        &layout,
        &gam_problem::RhoPrior::Flat,
        &anchor,
        &array![rho],
    )
    .expect("the continuation from the maximally-smoothed anchor must reach the target rho");
    assert!(
        certified.endpoint_discrepancy <= options.inner_tol,
        "the last two sweeps end {} apart",
        certified.endpoint_discrepancy
    );
    certified.warm_start.block_beta[0][0]
}

/// CONTROL. Without a selection rule the mode is a functional of the seed: two
/// callers who ask the same question get different answers.
///
/// If this test ever starts failing because the two seeds agree, the fixture has
/// stopped discriminating and the two tests below prove nothing — so this one is
/// load-bearing, not decorative.
#[test]
fn cold_direct_mode_depends_on_the_seed_2366() {
    let family = TiltedDoubleWellFamily::new(TILT);
    let target_rho = -6.0;
    let from_positive = cold_direct_mode(&family, &[double_well_spec(2.0)], target_rho);
    let from_negative = cold_direct_mode(&family, &[double_well_spec(-2.0)], target_rho);
    assert!(
        from_positive > 0.5,
        "a seed inside the shallow well should stay in it; got {from_positive}"
    );
    assert!(
        from_negative < -0.5,
        "a seed inside the deep well should stay in it; got {from_negative}"
    );
}

/// The continuation endpoint is the SAME mode no matter what the caller seeds,
/// which is exactly the statement that `θ̂` is a function of ρ.
#[test]
fn anchored_continuation_mode_is_independent_of_the_seed_2366() {
    let family = TiltedDoubleWellFamily::new(TILT);
    let target_rho = -6.0;
    let from_positive = continuation_mode(&family, &[double_well_spec(2.0)], target_rho);
    let from_negative = continuation_mode(&family, &[double_well_spec(-2.0)], target_rho);
    let from_origin = continuation_mode(&family, &[double_well_spec(0.0)], target_rho);
    // Bitwise, not "close": a nonconvex profiled objective has no tolerance in
    // which two different branches are interchangeable provenance.
    assert_eq!(
        from_positive.to_bits(),
        from_negative.to_bits(),
        "continuation endpoints differ across seeds: {from_positive} vs {from_negative}"
    );
    assert_eq!(
        from_positive.to_bits(),
        from_origin.to_bits(),
        "continuation endpoints differ across seeds: {from_positive} vs {from_origin}"
    );
}

/// #2901, the ruling's pin (3): at the certified mode the double well's data
/// curvature `12β² − 4` is negative and only the penalty makes `H = 12β² − 4 + λ`
/// positive definite. `H ⪰ λS` fails, so the block has no certified rank bound, and the
/// exact trace `λ/H` publishes unclamped above its rank of 1 instead of refusing the
/// fit or being clamped to the rank.
#[test]
fn a_double_well_fit_publishes_its_uncertified_trace_2901() {
    let family = TiltedDoubleWellFamily::new(TILT);
    let result = fit_custom_family(&family, &[double_well_spec(2.0)], &double_well_options())
        .expect("a certified double-well mode publishes EDF without refusing");
    let bound = result.edf_rank_bound();
    assert_eq!(bound.len(), 1, "one penalty block: {bound:?}");
    assert!(
        matches!(
            bound[0],
            gam_solve::estimate::EdfRankBound::Uncertified { smallest_pivot, band }
                if smallest_pivot < -band
        ),
        "the double well's data curvature is resolved negative at its mode: {bound:?}"
    );
    let inference = result.inference.as_ref().expect("the fit computed inference");
    let hessian = inference.penalized_hessian.as_array()[[0, 0]];
    let lambda = result.lambdas[0];
    let exact = lambda / hessian;
    let trace = result.penalty_block_trace()[0];
    assert!(trace > 1.0, "the trace {trace} lies above the block's rank of 1");
    // The trace is `λ·(r·x̂)` with `x̂` a dense Cholesky solve of the 1×1 `H` and
    // `r = 1` the exact root of `S = [1]`. To first order in the unit roundoff
    // `u = ε/2`: `l = fl(√H)` enters squared (2u), the forward and back divisions
    // (2u), the product with λ (u), and the reference quotient `λ/H` itself (u),
    // so the two agree to `6u = 3ε` relative.
    assert!(
        (trace - exact).abs() <= 3.0 * f64::EPSILON * exact,
        "the published trace {trace} is λ/H = {exact} to one Cholesky solve and one product"
    );
    assert_eq!(
        result.edf_by_block()[0],
        1.0 - trace,
        "an uncertified block's EDF is published unclamped"
    );
}

/// A custom-family fit publishes its likelihood curvature `H − S(λ)` beside the
/// penalized Hessian, so the smooth-term score test has the `G` it needs. It is
/// the observed information, not a Gram: at the double well's certified mode
/// it is negative, and that sign is published rather than projected away.
#[test]
fn a_custom_family_fit_publishes_its_likelihood_curvature() {
    let family = TiltedDoubleWellFamily::new(TILT);
    let result = fit_custom_family(&family, &[double_well_spec(2.0)], &double_well_options())
        .expect("a certified double-well mode fits");
    let inference = result.inference.as_ref().expect("the fit computed inference");
    let hessian = inference.penalized_hessian.as_array()[[0, 0]];
    let curvature = inference
        .weighted_gram
        .as_ref()
        .expect("an identity-gauge custom-family fit publishes its likelihood curvature");
    assert_eq!(curvature.dim(), (1, 1));
    let expected = hessian - result.lambdas[0];
    assert!(
        (curvature[[0, 0]] - expected).abs() <= 4.0 * f64::EPSILON * hessian.abs().max(result.lambdas[0]),
        "published curvature {} is H − λS = {expected}",
        curvature[[0, 0]]
    );
    assert!(curvature[[0, 0]] < 0.0, "the double well's data curvature is negative at its mode");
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
            ..TiltedDoubleWellFamily::new(TILT)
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

/// The end-to-end property: a whole production fit is a function of the model
/// and the data, not of the coefficients the caller happened to pass in.
///
/// This is the statement #2363 wants, obtained here from the definition rather
/// than from a per-family patch: once β is selected by the continuation instead
/// of by the seed, a start can change how fast the fit is reached but not where
/// it lands.
/// The measured residual across seeds, `3.4e-14` relative, is far below what the
/// inner corrector resolves and far above zero. The cross-seed bound is stated
/// as the inner tolerance for that reason; a repeat-run control pins down which
/// of the two possible explanations applies, so the bound cannot quietly hide a
/// returning branch dependence. See the discussion on #2366.
#[test]
fn production_fit_is_independent_of_the_caller_seed_2366() {
    let family = TiltedDoubleWellFamily::new(TILT);
    let options = double_well_options();
    let fit = |seed: f64| {
        let result = fit_custom_family(&family, &[double_well_spec(seed)], &options)
            .expect("double-well fit");
        (result.block_states[0].beta[0], result.log_lambdas[0])
    };

    // CONTROL: two runs from the SAME seed must be bitwise identical. Without
    // this, a cross-seed bound stated at a tolerance could be satisfied by a
    // run-to-run wobble that has nothing to do with the seed, and the test would
    // stop measuring what it claims to measure.
    let (repeat_a, _) = fit(2.0);
    let (repeat_b, _) = fit(2.0);
    assert_eq!(
        repeat_a.to_bits(),
        repeat_b.to_bits(),
        "two fits of the same problem from the same seed disagree ({repeat_a} vs \
         {repeat_b}), so this fixture cannot attribute any difference to the seed"
    );

    let (from_positive, rho_positive) = fit(2.0);
    let (from_negative, rho_negative) = fit(-2.0);
    let cross_seed_gap = (from_positive - from_negative).abs();
    // The certified smoothing parameter is asserted alongside the coefficient
    // because they fail separately: an earlier revision of this fix left β
    // agreeing to 3.4e-14 while ρ still moved by 1.3e-13, which is how the
    // remaining leak (the stall guard's cold pulse falling back to the caller's
    // coefficients) was found. Both are bitwise now, and both are checked so
    // that channel cannot silently reopen.
    assert_eq!(
        rho_positive.to_bits(),
        rho_negative.to_bits(),
        "the certified smoothing parameter depends on the caller's seed: \
         {rho_positive} vs {rho_negative}"
    );

    // The qualitative property: both seeds select the SAME branch. Before the
    // anchored continuation these two seeds converged into opposite wells, so
    // this gap was ≈ 2. Sign agreement is the branch statement; the magnitude
    // bound is what makes it a fit-level statement rather than a sign check.
    assert!(
        from_positive < 0.0 && from_negative < 0.0,
        "both fits should land on the anchor's branch (beta < 0); got \
         {from_positive} and {from_negative}"
    );
    assert_eq!(
        from_positive.to_bits(),
        from_negative.to_bits(),
        "the fitted coefficient depends on the caller's seed: {from_positive} \
         vs {from_negative} (gap {cross_seed_gap:.3e})"
    );
}

/// The mode the rule selects is the DEEP well — the anchor's own branch — not
/// merely a consistent one.
///
/// A rule that consistently picked the worse mode would satisfy the invariance
/// test above while making every fit worse, so the selection has to be checked
/// against the closed-form geometry as well.
#[test]
fn anchored_continuation_selects_the_anchor_branch_2366() {
    let family = TiltedDoubleWellFamily::new(TILT);
    let target_rho = -6.0;
    let selected = continuation_mode(&family, &[double_well_spec(2.0)], target_rho);
    assert!(
        selected < -0.5,
        "the anchor is convexified around beta<0, so its branch is the deep well; got {selected}"
    );
    // The deep well is genuinely the better mode: w(-1) = -c < +c = w(+1).
    let shallow = cold_direct_mode(&family, &[double_well_spec(2.0)], target_rho);
    let objective = |beta: f64| {
        let well = beta * beta - 1.0;
        well * well + TILT * beta + 0.5 * (target_rho.exp()) * beta * beta
    };
    assert!(
        objective(selected) < objective(shallow),
        "selected mode {selected} (obj {}) should beat the seed-dependent mode {shallow} (obj {})",
        objective(selected),
        objective(shallow)
    );
}

/// Every sweep starts at the mode of the homotopy's zero member, so that member is built and
/// solved once per path and not once per refinement (gam#2661, gam#2928).
#[test]
fn the_homotopy_ladder_solves_its_zero_member_once_2661() {
    let builds = Arc::new(AtomicUsize::new(0));
    let zero_builds = Arc::new(AtomicUsize::new(0));
    let family = TiltedDoubleWellFamily::with_homotopy(TILT, &builds, &zero_builds);
    let specs = vec![double_well_spec(-2.0)];
    let options = double_well_options();
    let layout = label_layout(&specs);

    let seed = coefficient_objective_homotopy_seed(
        &family,
        &specs,
        &options,
        &layout,
        &gam_problem::RhoPrior::Flat,
        &array![-2.0],
    );
    let verdict = match &seed {
        Ok(Some(certified)) => format!("certified at {} steps", certified.steps),
        Ok(None) => "no homotopy offered".to_string(),
        Err(refusal) => format!("declined: {refusal}"),
    };
    let total = builds.load(Ordering::Relaxed);
    let zero = zero_builds.load(Ordering::Relaxed);

    // Sweeps in 1, 2 and 4 steps build 0, 1 and 3 members besides the zero member, so more
    // than two constructions prove that at least three sweeps ran.
    assert!(
        total > 2,
        "too few sweeps to tell (member constructions: {total}, {verdict})"
    );
    assert_eq!(
        zero, 1,
        "the zero member was built {zero} times across {total} member constructions ({verdict})"
    );
}

/// gam#2661: the rule that selected a fit's coefficient mode is recorded on the
/// fit, so a caller reads it rather than a log line. A certified anchored
/// continuation records itself. A nonconvex fit with no smoothing parameter has
/// no anchor, so it records that the caller's seed selected its mode.
#[test]
fn the_fit_records_which_rule_selected_its_mode_2661() {
    use gam_solve::model_types::CoefficientModeSelection;
    let family = TiltedDoubleWellFamily::new(TILT);
    let options = double_well_options();

    let certified =
        fit_custom_family(&family, &[double_well_spec(2.0)], &options).expect("double-well fit");
    let selection = &certified.artifacts.coefficient_mode_selection;
    assert!(
        matches!(
            selection,
            CoefficientModeSelection::AnchoredContinuation { steps, endpoint_discrepancy }
                if *steps >= 1 && endpoint_discrepancy.is_finite()
        ),
        "a certified continuation recorded {selection:?}"
    );
    selection
        .require_rule_selected("double well")
        .expect("the anchored continuation selected the mode");

    let mut unpenalized = double_well_spec(2.0);
    unpenalized.penalties.clear();
    unpenalized.nullspace_dims.clear();
    unpenalized.initial_log_lambdas = Array1::zeros(0);
    let seed_fit =
        fit_custom_family(&family, &[unpenalized], &options).expect("unpenalized double-well fit");
    let seed_selection = &seed_fit.artifacts.coefficient_mode_selection;
    let CoefficientModeSelection::SeedSelected { reason } = seed_selection else {
        panic!("an unpenalized nonconvex fit recorded {seed_selection:?}");
    };
    assert!(reason.contains("no smoothing parameter"), "{reason}");
    assert!(
        seed_selection
            .require_rule_selected("unpenalized double well")
            .is_err()
    );

    assert!(
        CoefficientModeSelection::NotRecorded
            .require_rule_selected("old payload")
            .is_err(),
        "an unrecorded rule is refused"
    );
}

/// The tilted double well's stationary points at `rho`, in closed form: the real roots of
/// `4β³ + (λ − 4)β + c = 0` with `λ = e^ρ`, ascending. Below the shallow well's fold there are
/// three (the deep minimum, the barrier, the shallow minimum); above it only the deep minimum.
fn double_well_stationary_points_2973(rho: f64) -> Vec<f64> {
    let lambda = rho.exp();
    let p = (lambda - 4.0) / 4.0;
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

/// Whether `beta` is the shallow minimum at `rho`: the closed form has three stationary points
/// there and `beta` is nearest the largest.
fn is_shallow_mode_2973(rho: f64, beta: f64) -> bool {
    let points = double_well_stationary_points_2973(rho);
    points.len() == 3
        && points
            .iter()
            .enumerate()
            .min_by(|left, right| (beta - left.1).abs().total_cmp(&(beta - right.1).abs()))
            .is_some_and(|(index, _)| index == 2)
}

/// Whether `beta` is the deep minimum at `rho`: nearest the smallest stationary point.
fn is_deep_mode_2973(rho: f64, beta: f64) -> bool {
    double_well_stationary_points_2973(rho)
        .iter()
        .enumerate()
        .min_by(|left, right| (beta - left.1).abs().total_cmp(&(beta - right.1).abs()))
        .is_some_and(|(index, _)| index == 0)
}

/// A two-coefficient quadratic `ℓ(β) = −½w‖β − c‖²` under the rank-one penalty `λ·vvᵀ`,
/// `v = (1, −3)`, whose mode is closed-form: `β̂ = c − λ(vᵀc) / (w + λ‖v‖²)·v`.
///
/// At `λ = 1e9` the penalty product `S_λβ̂` sums terms of order `λ‖β̂‖` to an order-one result, so
/// the Newton correction at `β̂` is the rounding of that sum, carried along the penalty's null
/// direction `(3, 1)`, where the curvature is `w`.
#[derive(Clone)]
struct RoundedQuadraticFamily {
    center: Array1<f64>,
    curvature: f64,
}

impl CustomFamily for RoundedQuadraticFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = &block_states
            .first()
            .ok_or_else(|| "missing block 0".to_string())?
            .beta;
        let residual = &self.center - beta;
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * self.curvature * residual.dot(&residual),
            blockworking_sets: vec![exact_newton_block(
                &residual * self.curvature,
                Array2::eye(2) * self.curvature,
            )],
        })
    }

    // The joint Hessian is declared, so the inner certificate measures the stationarity residual.
    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        let width = block_states
            .first()
            .ok_or_else(|| "missing block 0".to_string())?
            .beta
            .len();
        Ok(Some(Array2::eye(width) * self.curvature))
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

/// #2973: a mode at its root to rounding certifies.
///
/// At `λ = 1e9` the rounded quadratic's stationarity residual at its mode is the rounding of the
/// penalty product, far above the `inner_tol`-scaled target. The certificate's target is never
/// below that rounding, so the solve certifies, there and from there at `λ = 2e9`.
#[test]
fn a_mode_at_its_root_to_rounding_certifies_2973() {
    let family = RoundedQuadraticFamily {
        center: array![1.3, -0.4],
        curvature: 1.0,
    };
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
    let family = RoundedQuadraticFamily { center: array![1.3, -0.4], curvature: 1.0 };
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
        let pull = &family.center + &(&direction * (strength * place));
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

/// #2973, #3173: every θ of a walk has one published mode, whatever the walk did before.
///
/// From a shallow incumbent the walk goes past the shallow well's fold at
/// `ρ_fold = ln(4 − 3c^{2/3}) ≈ 0.97666` and back, and every trial is accepted. When only the
/// incumbent was solved, 0.9 and 0.5 had the shallow mode on the way out and the deep one on the
/// way back. The fit's fixed start in the deep well gives all of them the deep, lower one.
#[test]
fn a_walk_across_a_fold_publishes_one_mode_per_theta_2973() {
    let family = TiltedDoubleWellFamily::new(TILT);
    let specs = [double_well_spec(2.0)];
    let options = double_well_options();
    let layout = label_layout(&specs);
    let accepted = Arc::new(AtomicUsize::new(0));
    let mut state = CustomOuterState::with_accepted_steps(None, Arc::clone(&accepted))
        .with_fixed_starts(vec![Some(deep_well_seed_3173())]);
    for theta in [0.5, 0.9, 1.2, 0.9, 0.5] {
        state.adopt_accepted_steps();
        let point = array![theta];
        let eval = evaluate_labeled_lowest_mode(
            &family,
            &specs,
            &options,
            &layout,
            &point,
            &state.mode_starts_for(&point),
            &gam_problem::RhoPrior::Flat,
            EvalMode::ValueAndGradient,
        )
        .expect("the deep well has a mode at every rho");
        let beta = eval.warm_start.block_beta[0][0];
        assert!(is_deep_mode_2973(theta, beta), "rho={theta} published beta={beta}");
        state.record_first_order_mode(eval.warm_start);
        accepted.fetch_add(1, Ordering::Relaxed);
    }
}

/// The tilted double well's penalized objective `f(β; ρ) = (β² − 1)² + cβ + ½e^ρβ²`.
fn double_well_penalized_objective_3173(rho: f64, beta: f64) -> f64 {
    let well = beta * beta - 1.0;
    well * well + TILT * beta + 0.5 * rho.exp() * beta * beta
}

/// A start in the deep well, as a fit's fixed seed: coefficients only, at another θ.
fn deep_well_seed_3173() -> crate::assembly::ConstrainedWarmStart {
    crate::assembly::ConstrainedWarmStart {
        rho: array![0.0],
        block_beta: vec![array![-2.0]],
        agreement: None,
    }
}

/// A penalized objective of `value` summed from one likelihood row and one penalty entry, with
/// nothing else accumulated: its comparison rounds by `γ₂·(|a| + |b|)`.
fn penalized_3173(value: f64) -> PenalizedObjective {
    PenalizedObjective {
        value,
        likelihood_rows: 1,
        penalty_entries: 1,
        penalty_accumulation: 0.0,
        jeffreys_roundoff: 0.0,
    }
}

/// #3173: a mode replaces the held one only when it is below it by more than comparing the two
/// rounds by, so an exact tie and a tie within rounding both keep the earlier start.
#[test]
fn a_tie_within_rounding_keeps_the_earlier_start_3173() {
    let held = penalized_3173(1.0);
    assert!(penalized_3173(0.5).resolvably_below(&held));
    assert!(!penalized_3173(1.0).resolvably_below(&held));
    // One ulp below 1 lies inside `γ₂·(|a| + |b|) ≈ 4.4e-16`, the comparison's rounding.
    assert!(!penalized_3173(1.0 - f64::EPSILON / 2.0).resolvably_below(&held));
}

/// #3173: an evaluation publishes the certified mode with the lowest penalized objective among
/// its starts.
///
/// At ρ = 0.5 both wells are minima, and the closed form orders them: the deep minimum's `f` is
/// below the shallow one's. With the deep well among the fit's fixed starts the deep mode is
/// published, from the shallow incumbent and from the deep one, at one criterion
/// value to its own roundoff, so `V(0.5)` does not depend on which mode the walk carried there.
#[test]
fn the_published_mode_is_the_lowest_penalized_mode_among_the_starts_3173() {
    let family = TiltedDoubleWellFamily::new(TILT);
    let specs = [double_well_spec(2.0)];
    let options = double_well_options();
    let layout = label_layout(&specs);
    let rho = array![0.5];
    let deep = deep_well_seed_3173();
    let evaluate = |incumbent: &crate::assembly::ConstrainedWarmStart| {
        evaluate_labeled_lowest_mode(
            &family,
            &specs,
            &options,
            &layout,
            &rho,
            &[Some(incumbent), Some(&deep)],
            &gam_problem::RhoPrior::Flat,
            EvalMode::ValueAndGradient,
        )
        .expect("an evaluation at rho=0.5 certifies a mode")
    };
    let shallow = outerobjectivegradienthessian_labeled(
        &family,
        &specs,
        &options,
        &layout,
        &rho,
        None,
        &gam_problem::RhoPrior::Flat,
        EvalMode::ValueAndGradient,
    )
    .expect("the evaluation from the caller's seed");
    let shallow_beta = shallow.warm_start.block_beta[0][0];
    assert!(
        is_shallow_mode_2973(0.5, shallow_beta),
        "the caller's seed at +2 reaches the shallow well; got {shallow_beta}"
    );
    let from_shallow = evaluate(&shallow.warm_start);
    let published = from_shallow.warm_start.block_beta[0][0];
    assert!(
        is_deep_mode_2973(0.5, published),
        "the deep well's mode is the lower of the two, so it is published; got {published}"
    );
    assert!(
        double_well_penalized_objective_3173(0.5, published)
            < double_well_penalized_objective_3173(0.5, shallow_beta),
        "the closed form orders the deep minimum below the shallow one"
    );
    let from_deep = evaluate(&from_shallow.warm_start);
    assert!(
        is_deep_mode_2973(0.5, from_deep.warm_start.block_beta[0][0]),
        "from the deep incumbent the deep mode is published too"
    );
    let bound = gam_solve::rho_optimizer::outer_value_agreement_bound(
        from_shallow.objective,
        from_deep.objective,
    );
    assert!(
        (from_shallow.objective - from_deep.objective).abs() <= bound,
        "V(0.5) is one value whichever mode the walk carried: {:.17e} against {:.17e} (roundoff \
         bound {bound:.3e})",
        from_shallow.objective,
        from_deep.objective,
    );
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
    let family = TiltedDoubleWellFamily::new(TILT);
    let specs = [double_well_spec(2.0)];
    let options = double_well_options();
    let layout = label_layout(&specs);
    let deep = deep_well_seed_3173();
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
    assert!(is_deep_mode_2973(-1.0, beta), "the lower mode is published; got {beta}");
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
    let family = TiltedDoubleWellFamily::new(TILT);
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
    let mut mode = deep_well_seed_3173();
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
        assert!(is_deep_mode_2973(rho, mode.block_beta[0][0]));
        assert_eq!(mode.agreement, None);
    }
}

/// #3173: after a reset no evaluation follows one mode before the walk has accepted a step. The
/// last points of a fit are the certificate's own, and they come after the last reset.
#[test]
fn nothing_is_followed_before_the_walk_has_accepted_a_step_3173() {
    let family = TiltedDoubleWellFamily::new(TILT);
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
            .with_fixed_starts(vec![Some(deep_well_seed_3173())]);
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
    let family = TiltedDoubleWellFamily::new(TILT);
    let specs = [double_well_spec(2.0)];
    let options = double_well_options();
    let layout = label_layout(&specs);
    let shallow = crate::assembly::ConstrainedWarmStart {
        block_beta: vec![array![2.0]],
        ..deep_well_seed_3173()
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
                .with_fixed_starts(vec![Some(deep_well_seed_3173()), None]);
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
    let deep = deep_well_seed_3173();
    for (rho, near) in [(0.5, [0.4, 0.45]), (3.0, [3.1, 3.05])] {
        let [value, gradient, beta] = after(&deep, &[], rho);
        assert!(rho > 1.0 || is_deep_mode_2973(rho, beta), "rho={rho} published beta={beta}");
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

/// #3173: an outer evaluation's starts are the incumbent's and the fit's fixed starts, except at
/// a θ where the rule already published a mode (here the incumbent's): the fixed starts would
/// reproduce that selection there, so they are left out, and only there.
#[test]
fn the_fixed_starts_are_left_out_only_where_the_rule_already_published_3173() {
    let mut state =
        CustomOuterState::new(None).with_fixed_starts(vec![Some(deep_well_seed_3173())]);
    let theta = array![0.5];
    assert_eq!(state.mode_starts_for(&theta).len(), 2);
    state.record_first_order_mode(crate::assembly::ConstrainedWarmStart {
        rho: theta.clone(),
        ..deep_well_seed_3173()
    });
    assert_eq!(
        state.mode_starts_for(&theta).len(),
        1,
        "the incumbent's mode at this θ was selected against the same fixed starts"
    );
    if let Some(incumbent) = state.warm_cache.as_mut() {
        incumbent.agreement = Some(StartAgreement { followed: 1, span: 2 });
    }
    assert_eq!(state.mode_starts_for(&theta).len(), 2, "a followed mode was not");
    assert_eq!(
        state.mode_starts_for(&array![0.6]).len(),
        2,
        "at any other θ the fixed starts are solved again"
    );
}

/// The same tilted double well, over a family that declares its inner objective globally convex.
///
/// The declaration is false of this objective, and that is what the fixture is for: it is the one
/// input the published-mode rule reads to decide whether an evaluation solves more than one start
/// ([`inner_objective_may_have_several_modes`]), so a control that shows the completion moved the
/// published mode has to drive that input and leave the objective, the specs and the starts alone.
#[derive(Clone)]
struct ConvexDeclaringDoubleWellFamily(TiltedDoubleWellFamily);

impl CustomFamily for ConvexDeclaringDoubleWellFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        self.0.evaluate(block_states)
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        self.0.exact_newton_joint_hessian_beta_dependent()
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        self.0.exact_newton_joint_hessian(block_states)
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.0
            .exact_newton_joint_hessian_directional_derivative(block_states, direction)
    }

    fn exact_newton_outer_curvature(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<ExactNewtonOuterCurvature>, String> {
        self.0.exact_newton_outer_curvature(block_states)
    }

    fn inner_coefficient_objective_is_globally_convex(&self) -> bool {
        true
    }
}

/// The walk's accepted incumbent, in the shallow well: coefficients certified at another θ, which
/// is what an exact-joint driver's coefficient-mode branch hands its evaluation.
fn shallow_well_incumbent_3173() -> CustomFamilyWarmStart {
    CustomFamilyWarmStart {
        inner: crate::assembly::ConstrainedWarmStart {
            rho: array![0.4],
            block_beta: vec![array![2.0]],
            agreement: None,
        },
    }
}

/// #3173: an exact-joint evaluation's starts are the driver's, completed with the fit's fixed
/// start, so the published mode is the lowest-`f` certified mode over a set the walk did not
/// choose.
///
/// The exact-joint drivers hand the evaluator ONE start, their coefficient-mode branch's
/// incumbent. Here that incumbent sits in the shallow well while the fit's blocks are seeded in
/// the deep one. At ρ = 0.5 both wells are minima and the closed form orders them, so the
/// completed evaluation publishes the deep mode.
///
/// The control is the same evaluation, the same specs and the same start, on a family that
/// certifies one mode: it solves the one start it was handed and publishes the shallow
/// incumbent's mode although the blocks are seeded in the deep well. So it is the completion, not
/// the seeding, that moves the published mode. A caller that already carries the fixed start keeps
/// the list it passed: the fixed start is taken once.
#[test]
fn an_exact_joint_evaluation_completes_its_starts_with_the_fits_fixed_start_3173() {
    let family = TiltedDoubleWellFamily::new(TILT);
    let options = double_well_options();
    let rho = array![0.5];
    let deep_seeded = [double_well_spec(-2.0)];
    let layout = || Arc::new(test_design_hyper_layout(vec![Vec::new()]));
    let completed = evaluate_custom_family_joint_hyper_best_mode_shared(
        &family,
        &deep_seeded,
        &options,
        &rho,
        layout(),
        &[Some(shallow_well_incumbent_3173())],
        EvalMode::ValueOnly,
    )
    .expect("an evaluation at rho=0.5 certifies a mode");
    assert_eq!(
        completed.rejected_candidates.len(),
        2,
        "the driver's one start is completed with the fit's fixed start"
    );
    let published = completed
        .result
        .warm_start
        .block_beta_view(0)
        .expect("one coefficient")[0];
    assert!(
        is_deep_mode_2973(0.5, published),
        "the deep well's mode is the lower of the two, so it is published; got {published}"
    );

    let convex = ConvexDeclaringDoubleWellFamily(TiltedDoubleWellFamily::new(TILT));
    let one_start = evaluate_custom_family_joint_hyper_best_mode_shared(
        &convex,
        &deep_seeded,
        &options,
        &rho,
        layout(),
        &[Some(shallow_well_incumbent_3173())],
        EvalMode::ValueOnly,
    )
    .expect("a family that certifies one mode still certifies the start it was handed");
    assert_eq!(
        one_start.rejected_candidates.len(),
        1,
        "a family whose inner objective has one mode is solved from one start"
    );
    let carried = one_start
        .result
        .warm_start
        .block_beta_view(0)
        .expect("one coefficient")[0];
    assert!(
        is_shallow_mode_2973(0.5, carried),
        "the incumbent alone reaches the shallow well; got {carried}"
    );
    assert!(
        double_well_penalized_objective_3173(0.5, published)
            < double_well_penalized_objective_3173(0.5, carried),
        "the closed form orders the deep minimum below the shallow one"
    );

    let already_carried = evaluate_custom_family_joint_hyper_best_mode_shared(
        &family,
        &deep_seeded,
        &options,
        &rho,
        layout(),
        &[Some(shallow_well_incumbent_3173()), None],
        EvalMode::ValueOnly,
    )
    .expect("an evaluation that already carries the fixed start certifies a mode");
    assert_eq!(
        already_carried.rejected_candidates.len(),
        2,
        "the fit's fixed start is taken once"
    );
}

/// The tilted double well's cubic share `5t₃²/(24σ³)` at the mode `beta`, in closed form:
/// `σ = f''(β) = 12β² − 4 + e^ρ` and `t₃ = f'''(β) = 24β`. At or above one the barrier to the
/// neighbouring basin is below the correction the Laplace series makes for it.
fn double_well_cubic_share_3173(rho: f64, beta: f64) -> f64 {
    let sigma = 12.0 * beta * beta - 4.0 + rho.exp();
    let third = 24.0 * beta;
    5.0 * third * third / (24.0 * sigma * sigma * sigma)
}

/// #3173 positive control for the start past the saddle: where the mode the rule publishes among
/// the starts is the one whose barrier is below its own correction, the probe is spent from it and
/// crosses into the lower basin.
///
/// The incumbent and the fit's blocks both sit in the shallow well, so both starts certify the
/// shallow mode and it is the one the rule would publish. At ρ = 0.5 its closed-form share is
/// above one, and its saddle crossing `β̂ + 2s*·v`, `s* = −2σ/t₃`, lands past the barrier, so the
/// probe certifies the deep mode as a third candidate and the rule publishes it. The census test
/// above is the negative arm on the same θ and the same incumbent: there the fixed start publishes
/// the deep mode, whose share is below one, so no probe is spent off the losing shallow incumbent.
#[test]
fn the_start_past_the_saddle_is_spent_from_the_published_mode_3173() {
    let family = TiltedDoubleWellFamily::new(TILT);
    let options = double_well_options();
    let rho = 0.5;
    let points = double_well_stationary_points_2973(rho);
    assert_eq!(points.len(), 3, "both wells are minima at rho=0.5");
    let (deep, shallow) = (points[0], points[2]);
    assert!(
        double_well_cubic_share_3173(rho, shallow) >= 1.0,
        "the shallow mode's barrier is below its own correction at rho=0.5"
    );
    assert!(
        double_well_cubic_share_3173(rho, deep) < 1.0,
        "the deep mode's barrier is not, so the census arm spends no probe off it"
    );
    let shallow_seeded = [double_well_spec(2.0)];
    let selection = evaluate_custom_family_joint_hyper_best_mode_shared(
        &family,
        &shallow_seeded,
        &options,
        &array![rho],
        Arc::new(test_design_hyper_layout(vec![Vec::new()])),
        &[Some(shallow_well_incumbent_3173())],
        EvalMode::ValueOnly,
    )
    .expect("an evaluation at rho=0.5 certifies a mode");
    assert_eq!(
        selection.rejected_candidates.len(),
        3,
        "the two starts, and the probe past the published shallow mode's saddle"
    );
    assert_eq!(
        selection.selected_candidate, 2,
        "the probe's mode is the lowest certified one, so it is published"
    );
    let published = selection
        .result
        .warm_start
        .block_beta_view(0)
        .expect("one coefficient")[0];
    assert!(
        is_deep_mode_2973(rho, published),
        "the probe crossed into the deep well; got {published}"
    );
    assert!(
        double_well_penalized_objective_3173(rho, deep)
            < double_well_penalized_objective_3173(rho, shallow),
        "the closed form orders the deep minimum below the shallow one"
    );
}

/// The tilted double well beside a second, quadratic block that does not couple to it:
/// `f(β, γ; ρ) = (β² − 1)² + cβ + ½(γ − 1)² + ½e^{ρ₀}β² + ½e^{ρ₁}γ²`.
///
/// Its modes in `β` are the double well's at `ρ₀`, and `γ̂ = 1/(1 + e^{ρ₁})` whichever well `β`
/// sits in, so a start past the double well's saddle has to be split across the blocks.
#[derive(Clone)]
struct DecoupledTwoBlockDoubleWellFamily;

impl DecoupledTwoBlockDoubleWellFamily {
    fn coefficients(block_states: &[ParameterBlockState]) -> Result<(f64, f64), String> {
        let first = |index: usize| {
            block_states
                .get(index)
                .and_then(|state| state.beta.first().copied())
                .ok_or_else(|| format!("missing coefficient of block {index}"))
        };
        Ok((first(0)?, first(1)?))
    }
}

impl CustomFamily for DecoupledTwoBlockDoubleWellFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let (beta, gamma) = Self::coefficients(block_states)?;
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

    /// The two blocks share no term, so the joint Hessian is the block diagonal: the outer
    /// evaluator's joint path may assemble it, where a coupled two-block family would be refused.
    fn likelihood_blocks_uncoupled(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        let (beta, _) = Self::coefficients(block_states)?;
        Ok(Some(array![[12.0 * beta * beta - 4.0, 0.0], [0.0, 1.0]]))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let (beta, _) = Self::coefficients(block_states)?;
        let step = direction.first().copied().unwrap_or(0.0);
        Ok(Some(array![[24.0 * beta * step, 0.0], [0.0, 0.0]]))
    }
}

/// The quadratic block's spec: seeded at zero, one ridge penalty.
fn decoupled_quadratic_spec() -> ParameterBlockSpec {
    ParameterBlockSpec {
        name: "quadratic".to_string(),
        ..double_well_spec(0.0)
    }
}

/// #3173: the published mode's own fold record spends one start past its saddle, and the mode
/// found there is published where its `f` is lower.
///
/// Both arms solve from the caller's seed in the shallow well and nothing else, so without the
/// probe the shallow mode is published at every ρ where it exists. At ρ₀ = 0.5 its closed-form
/// cubic share is above one: the probe is spent, crosses into the deep well, and the deep mode is
/// published, with the shallow mode's excess over it handed to the stratum rule. At ρ₀ = 0 the
/// share is below one: no probe is spent and the shallow mode is published although the deep one
/// is lower, so it is the share, not the existence of a lower basin, that spends the solve. The
/// quadratic block's ρ₁ = 2 keeps its curvature `1 + e²` above the shallow mode's at both points,
/// so the softest direction the fold record grades is the double well's.
#[test]
fn a_published_mode_near_its_fold_is_probed_past_its_saddle_3173() {
    let family = DecoupledTwoBlockDoubleWellFamily;
    let specs = [double_well_spec(2.0), decoupled_quadratic_spec()];
    let options = double_well_options();
    let layout = label_layout(&specs);
    let quadratic_rho: f64 = 2.0;
    let evaluate = |well_rho: f64| {
        evaluate_labeled_lowest_mode(
            &family,
            &specs,
            &options,
            &layout,
            &array![well_rho, quadratic_rho],
            &[None],
            &gam_problem::RhoPrior::Flat,
            EvalMode::ValueAndGradient,
        )
        .expect("an evaluation from the shallow seed certifies a mode")
    };
    for well_rho in [0.0, 0.5] {
        let points = double_well_stationary_points_2973(well_rho);
        assert_eq!(points.len(), 3, "both wells are minima at rho0={well_rho}");
        let shallow = points[2];
        let sigma = 12.0 * shallow * shallow - 4.0 + well_rho.exp();
        assert!(
            sigma < 1.0 + quadratic_rho.exp(),
            "the shallow mode's curvature is the softest at rho0={well_rho}"
        );
        assert!(
            double_well_penalized_objective_3173(well_rho, points[0])
                < double_well_penalized_objective_3173(well_rho, shallow),
            "the closed form orders the deep minimum below the shallow one at rho0={well_rho}"
        );
    }

    assert!(
        double_well_cubic_share_3173(0.5, double_well_stationary_points_2973(0.5)[2]) >= 1.0,
        "the shallow mode's barrier is below its own correction at rho0=0.5"
    );
    let crossed = evaluate(0.5);
    let crossed_beta = crossed.warm_start.block_beta[0][0];
    assert!(
        is_deep_mode_2973(0.5, crossed_beta),
        "the start past the shallow mode's saddle reaches the deep well, which is published; got \
         {crossed_beta}"
    );
    assert!(
        crossed.incumbent_mode_excess.is_some_and(|excess| excess > 0.0),
        "the shallow mode the seed reached sat above the published one: {:?}",
        crossed.incumbent_mode_excess
    );

    assert!(
        double_well_cubic_share_3173(0.0, double_well_stationary_points_2973(0.0)[2]) < 1.0,
        "the shallow mode's barrier is not below its own correction at rho0=0"
    );
    let kept = evaluate(0.0);
    let kept_beta = kept.warm_start.block_beta[0][0];
    assert!(
        is_shallow_mode_2973(0.0, kept_beta),
        "below the share's threshold no probe is spent and the seed's shallow mode is published; \
         got {kept_beta}"
    );
    assert_eq!(
        kept.incumbent_mode_excess, None,
        "a mode published without a selection names no excess"
    );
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
