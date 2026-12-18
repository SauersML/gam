//! The mode a criterion is priced at depends on the strengths alone: not on the caller's start, the
//! walk or an earlier evaluation (#2366, #3173).
//!
//! `V(ρ) = ℓ_p(θ̂(ρ), ρ)` is a function only where one `θ̂(ρ)` is named, and an inner objective
//! with several modes needs a rule for that. The potentials below have modes known in closed form.
use super::*;
use crate::anchored_continuation::{
    AnchoredContinuationRefusal, ContinuationSeed, MAX_REFINEMENTS, SweptEndpoint,
    anchored_continuation_seed, coefficient_objective_homotopy_seed, settle_on_one_mode,
};
use crate::outer_search::OuterCriterion;
use gam_problem::RhoPrior;
use gam_solve::estimate::outer_eval_capture::{
    begin_certificate_parts_capture, take_certificate_evidence,
};
use gam_solve::rho_optimizer::{OuterEvalOrder, outer_value_agreement_bound};

/// The derivative of an order from 0 to 4 of a block's `−ℓ` in its one coefficient.
type Potential = fn(f64, usize) -> f64;

const TILT: f64 = 0.3;

/// `(β² − 1)² + cβ`: a deep well near −1, a shallow one near 1, and a barrier between them. Under
/// a ridge `½λβ²` with `λ > 4` only the deep one is left, so the most smoothed point has one mode.
fn double_well(beta: f64, order: usize) -> f64 {
    let square = beta * beta;
    [
        (square - 1.0) * (square - 1.0) + TILT * beta,
        4.0 * beta * (square - 1.0) + TILT,
        12.0 * square - 4.0,
        24.0 * beta,
        24.0,
    ][order]
}

/// `½(β − 1)²`.
fn quadratic(beta: f64, order: usize) -> f64 {
    [0.5 * (beta - 1.0) * (beta - 1.0), beta - 1.0, 1.0, 0.0, 0.0][order]
}

/// `−Σᵢ aᵢ·exp(−½((β − cᵢ)/w)²)`: three wells, each deeper than the one to its right.
fn three_wells(beta: f64, order: usize) -> f64 {
    const WIDTH: f64 = 0.7;
    [(1.0, 2.0), (1.4, 0.0), (4.0, -2.0)]
        .into_iter()
        .map(|(depth, center): (f64, f64)| {
            let u = (beta - center) / WIDTH;
            let square = u * u;
            let hermite = [
                1.0,
                -u,
                square - 1.0,
                u * (3.0 - square),
                square * (square - 6.0) + 3.0,
            ][order];
            -depth * (-0.5 * square).exp() * hermite / WIDTH.powi(order as i32)
        })
        .sum()
}

/// Blocks of one coefficient each that share no term.
#[derive(Clone)]
struct Wells {
    potentials: Vec<Potential>,
    /// Where on the homotopy to `cβ + 2β²`, which has one mode, this member lies. 1 is the family.
    progress: f64,
    /// The members built so far, where the family offers its homotopy.
    members: Option<Arc<Mutex<Vec<f64>>>>,
    declares_one_mode: bool,
    has_fourth_derivative: bool,
}

impl Wells {
    fn of(potentials: &[Potential]) -> Self {
        Self {
            potentials: potentials.to_vec(),
            progress: 1.0,
            members: None,
            declares_one_mode: false,
            has_fourth_derivative: true,
        }
    }

    fn derivative(&self, states: &[ParameterBlockState], block: usize, order: usize) -> f64 {
        let beta = states[block].beta[0];
        let start = [TILT * beta + 2.0 * beta * beta, TILT + 4.0 * beta, 4.0, 0.0, 0.0][order];
        self.progress * (self.potentials[block])(beta, order) + (1.0 - self.progress) * start
    }

    /// The derivative of an order from 2 of the joint `−ℓ`, contracted with one direction per order
    /// above 2.
    fn curvature(&self, states: &[ParameterBlockState], along: &[&Array1<f64>]) -> Array2<f64> {
        Array2::from_diag(&Array1::from_shape_fn(self.potentials.len(), |block| {
            along
                .iter()
                .map(|direction| direction[block])
                .fold(self.derivative(states, block, 2 + along.len()), |value, step| value * step)
        }))
    }
}

impl CustomFamily for Wells {
    fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let blocks = 0..self.potentials.len();
        Ok(FamilyEvaluation {
            log_likelihood: -blocks.clone().map(|k| self.derivative(states, k, 0)).sum::<f64>(),
            blockworking_sets: blocks
                .map(|k| {
                    exact_newton_block(
                        array![-self.derivative(states, k, 1)],
                        array![[self.derivative(states, k, 2)]],
                    )
                })
                .collect(),
        })
    }

    fn coefficient_mode_homotopy_member(&self, progress: f64) -> Result<Option<Self>, String> {
        let Some(members) = &self.members else {
            return Ok(None);
        };
        members.lock().map_err(|error| error.to_string())?.push(progress);
        Ok(Some(Self { progress, ..self.clone() }))
    }

    fn inner_coefficient_objective_is_globally_convex(&self) -> bool {
        self.declares_one_mode
    }

    fn likelihood_blocks_uncoupled(&self) -> bool {
        self.potentials.len() > 1
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian(
        &self,
        states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(self.curvature(states, &[])))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(self.curvature(states, &[direction])))
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        states: &[ParameterBlockState],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(self.has_fourth_derivative.then(|| self.curvature(states, &[u, v])))
    }
}

fn options() -> BlockwiseFitOptions {
    BlockwiseFitOptions {
        inner_max_cycles: 200,
        inner_tol: 1e-10,
        outer_max_iter: 50,
        outer_tol: 1e-8,
        rho_lower_bound: Some(-10.0),
        use_outer_hessian: false,
        ..BlockwiseFitOptions::default()
    }
}

/// A start with the coefficient `beta`, as a fit's fixed start carries it: from another θ.
fn start_at(beta: f64) -> ConstrainedWarmStart {
    let block_beta = vec![array![beta]];
    ConstrainedWarmStart { rho: array![0.0], block_beta, agreement: None, along: Vec::new() }
}

/// A family with a ridge on every block's coefficient and the caller's starts.
struct Setting {
    family: Wells,
    specs: Vec<ParameterBlockSpec>,
    options: BlockwiseFitOptions,
    layout: PenaltyLabelLayout,
}

impl Setting {
    fn new(family: Wells, starts: &[f64]) -> Self {
        let specs: Vec<_> = starts
            .iter()
            .enumerate()
            .map(|(block, &start)| ParameterBlockSpec {
                initial_beta: Some(array![start]),
                ..penalized_coefficient(&format!("well{block}"))
            })
            .collect();
        let layout = label_layout(&specs);
        Self { family, specs, options: options(), layout }
    }

    fn double_well(start: f64) -> Self {
        Self::new(Wells::of(&[double_well]), &[start])
    }

    fn fit(&self) -> Result<gam_solve::model_types::UnifiedFitResult, CustomFamilyError> {
        fit_custom_family(&self.family, &self.specs, &self.options)
    }

    fn criterion(&self) -> OuterCriterion<'_> {
        OuterCriterion {
            specs: &self.specs,
            options: &self.options,
            layout: &self.layout,
            rho_prior: &RhoPrior::Flat,
            hessian_declared: true,
        }
    }

    /// The mode the caller's own start leads to.
    fn from_the_start(&self, rho: f64) -> OuterObjectiveEvalResult {
        outerobjectivegradienthessian_labeled(
            &self.family,
            &self.specs,
            &self.options,
            &self.layout,
            &array![rho],
            None,
            &RhoPrior::Flat,
            EvalMode::ValueOnly,
        )
        .expect("a mode")
    }

    /// An evaluation as the drivers with hyperparameters of their own make it, from `starts` and
    /// the caller's.
    fn joint_evaluation(&self, rho: f64, starts: &[Option<f64>]) -> JointEvaluation {
        let starts: Vec<_> = starts
            .iter()
            .map(|start| start.map(|beta| CustomFamilyWarmStart { inner: start_at(beta) }))
            .collect();
        let layout = Arc::new(test_design_hyper_layout(vec![Vec::new()]));
        let rho = array![rho];
        let selection =
            JointPoint::new(&self.family, &self.specs, &self.options, &rho, layout)
                .and_then(|point| point.lowest_mode(&starts, EvalMode::ValueOnly))
                .expect("a mode");
        let warm_start = &selection.result.warm_start;
        JointEvaluation {
            solves: selection.rejected_candidates.len(),
            published: selection.selected_candidate,
            beta: warm_start.block_beta_view(0).expect("one coefficient")[0],
            criterion: selection.result.objective,
        }
    }
}

/// A point of a [`Setting`] that counts its solves.
struct Watched<'a> {
    point: LabeledPoint<'a, Wells>,
    solves: std::cell::Cell<usize>,
    /// Added to the criterion at a mode in the deep well.
    added: f64,
    /// Whether a solve from a given start fails.
    refuses_the_incumbent: bool,
}

impl<'a> Watched<'a> {
    fn new(criterion: &'a OuterCriterion<'a>, family: &'a Wells, rho: &'a Array1<f64>) -> Self {
        Self {
            point: criterion.at(family, rho).expect("a point"),
            solves: std::cell::Cell::new(0),
            added: 0.0,
            refuses_the_incumbent: false,
        }
    }
}

impl SearchPoint for Watched<'_> {
    fn specs(&self) -> &[ParameterBlockSpec] {
        self.point.specs()
    }

    fn rho(&self) -> &Array1<f64> {
        self.point.rho()
    }

    fn options(&self) -> &BlockwiseFitOptions {
        self.point.options()
    }

    fn may_have_several_modes(&self) -> bool {
        self.point.may_have_several_modes()
    }

    fn observations(&self) -> f64 {
        self.point.observations()
    }

    fn certified_mode(
        &self,
        options: &BlockwiseFitOptions,
        start: Option<&ConstrainedWarmStart>,
    ) -> Result<BlockwiseInnerResult, CustomFamilyError> {
        self.solves.set(self.solves.get() + 1);
        if start.is_some() && self.refuses_the_incumbent {
            return Err(CustomFamilyError::trial_point("the incumbent's solve"));
        }
        self.point.certified_mode(options, start)
    }

    fn price(
        &self,
        options: &BlockwiseFitOptions,
        inner: BlockwiseInnerResult,
        eval_mode: EvalMode,
    ) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
        let mut priced = self.point.price(options, inner, eval_mode)?;
        if priced.warm_start.block_beta[0][0] < 0.0 {
            priced.objective += self.added;
        }
        Ok(priced)
    }
}

struct JointEvaluation {
    solves: usize,
    /// Which of the solves gave the mode.
    published: usize,
    beta: f64,
    criterion: f64,
}

/// The double well's stationary points under `½e^ρβ²`, ascending: the real roots of
/// `4β³ + (e^ρ − 4)β + c`. Three below the shallow well's fold at `ln(4 − 3c^{2/3}) ≈ 0.977`, and
/// above it the deep minimum alone.
fn stationary_points(rho: f64) -> Vec<f64> {
    let p = (rho.exp() - 4.0) / 4.0;
    let q = TILT / 4.0;
    if 4.0 * p * p * p + 27.0 * q * q >= 0.0 {
        let shift = (q * q / 4.0 + p * p * p / 27.0).sqrt();
        return vec![(-q / 2.0 + shift).cbrt() + (-q / 2.0 - shift).cbrt()];
    }
    let radius = 2.0 * (-p / 3.0).sqrt();
    let angle = ((3.0 * q / (2.0 * p)) * (-3.0 / p).sqrt()).acos() / 3.0;
    let mut roots: Vec<f64> = (0..3)
        .map(|k| radius * (angle - 2.0 * std::f64::consts::PI * f64::from(k) / 3.0).cos())
        .collect();
    roots.sort_by(f64::total_cmp);
    roots
}

/// The stationary points by their place in [`stationary_points`].
const DEEP: usize = 0;
const SHALLOW: usize = 2;

/// Which of the double well's stationary points at `rho` lies nearest to `beta`.
fn well_of(rho: f64, beta: f64) -> usize {
    let distance = |point: &f64| (beta - point).abs();
    let points = stationary_points(rho);
    (0..points.len())
        .min_by(|&i, &j| distance(&points[i]).total_cmp(&distance(&points[j])))
        .expect("a quartic has a minimum")
}

/// The share `5t₃²/(24σ³)` of the Laplace value that its first correction makes up, at a point of
/// the double well. From 1 on, the barrier next to a mode is lower than that correction.
fn cubic_share(rho: f64, beta: f64) -> f64 {
    let curvature = double_well(beta, 2) + rho.exp();
    5.0 * double_well(beta, 3).powi(2) / (24.0 * curvature.powi(3))
}

/// Refine a path whose sweep at `2^k` steps ends at the criterion value `script[k]`, or fails
/// for the cause given there. Also returns the step counts it was swept with.
fn follow_script(
    script: &[Result<f64, CustomFamilyError>],
    max_refinements: usize,
) -> (Result<ContinuationSeed, AnchoredContinuationRefusal>, Vec<usize>) {
    // The criterion is resolved to `1/(2n) = 1e-6`.
    let observations = 500_000.0;
    let mut sweeps = Vec::new();
    let seed = settle_on_one_mode(observations, max_refinements, |steps| {
        sweeps.push(steps);
        let criterion = script[steps.trailing_zeros() as usize].clone().map_err(|cause| {
            AnchoredContinuationRefusal::WaypointFailed { steps, waypoint: steps, cause }
        })?;
        Ok(SweptEndpoint {
            warm_start: start_at(criterion),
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

/// Every start leads the continuation to one mode, bit for bit, and it is the deep well, which the
/// most smoothed point has. A solve from the start stays in the start's own well.
#[test]
fn the_continuation_takes_the_deep_well_from_every_start_2366() {
    let rho = -6.0;
    let continued = [2.0, -2.0, 0.0].map(|start| {
        let setting = &Setting::double_well(start);
        let Setting { family, specs, options, layout } = setting;
        let (_, anchor) = resolvability_rho_domain(specs, layout, 1, options.rho_lower_bound)
            .expect("the domain of one ridge");
        let seed =
            anchored_continuation_seed(family, &setting.criterion(), &anchor, &array![rho])
                .expect("the path reaches the target");
        assert!(seed.endpoint_discrepancy <= options.inner_tol, "{}", seed.endpoint_discrepancy);
        seed.warm_start.block_beta[0][0]
    });
    assert_eq!(well_of(rho, continued[0]), DEEP, "{continued:?}");
    assert!(continued.iter().all(|beta| beta.to_bits() == continued[0].to_bits()), "{continued:?}");
    for (start, well) in [(2.0, SHALLOW), (-2.0, DEEP)] {
        let beta = Setting::double_well(start).from_the_start(rho).warm_start.block_beta[0][0];
        assert_eq!(well_of(rho, beta), well, "from {start} to {beta}");
    }
}

/// A fit is a function of the model and the data. The caller's start can change how fast it is
/// reached and not one bit of where it ends.
#[test]
fn a_fit_does_not_depend_on_the_callers_start_2366() {
    let ends = [2.0, -2.0].map(|start| {
        let fit = Setting::double_well(start).fit().expect("a fit");
        (fit.block_states[0].beta[0], fit.log_lambdas[0])
    });
    assert!(ends[0].0 < 0.0, "the deep well: {ends:?}");
    assert_eq!(ends[0].0.to_bits(), ends[1].0.to_bits(), "{ends:?}");
    assert_eq!(ends[0].1.to_bits(), ends[1].1.to_bits(), "{ends:?}");
}

/// A fit says which rule selected its mode. Without a strength there is no most smoothed point to
/// start from, so the caller's start selected it.
#[test]
fn a_fit_records_which_rule_selected_its_mode_2661() {
    use gam_solve::model_types::CoefficientModeSelection as Selection;
    let mut setting = Setting::double_well(2.0);
    let selection = setting.fit().expect("a fit").artifacts.coefficient_mode_selection;
    assert!(matches!(selection, Selection::AnchoredContinuation { .. }), "{selection:?}");

    let spec = &mut setting.specs[0];
    spec.penalties.clear();
    spec.nullspace_dims.clear();
    spec.initial_log_lambdas = Array1::zeros(0);
    let selection = setting.fit().expect("a fit").artifacts.coefficient_mode_selection;
    let Selection::SeedSelected { reason } = &selection else {
        panic!("without a strength: {selection:?}");
    };
    assert!(reason.contains("no smoothing parameter"), "{reason}");
}

/// Every sweep starts at the mode of the homotopy's member at 0, so that one is built once for the
/// whole path (#2661, #2928). The three sweeps that a path needs to settle build four others.
#[test]
fn a_homotopy_solves_its_start_once_2661() {
    let members = Arc::new(Mutex::new(Vec::new()));
    let family = Wells { members: Some(Arc::clone(&members)), ..Wells::of(&[double_well]) };
    let setting = Setting::new(family, &[2.0]);
    let rho = array![-2.0];
    let seed = coefficient_objective_homotopy_seed(&setting.family, &setting.criterion(), &rho)
        .expect("the path settles")
        .expect("the family has a homotopy");
    assert_eq!(well_of(rho[0], seed.warm_start.block_beta[0][0]), DEEP);
    let members = members.lock().expect("the list of members");
    assert_eq!(members.iter().filter(|&&progress| progress == 0.0).count(), 1, "{members:?}");
    assert!(members.len() >= 5, "{members:?}");
}

/// A penalty over all coefficients takes part in the solve of a family with one block: the mode is
/// the stationary point with that penalty, and the reported penalty counts it.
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
    let bundle =
        gam_problem::JointPenaltyBundle::new(Arc::new(vec![penalty]), vec![strength.ln()], 1)
            .expect("a penalty on one coefficient");
    let mut setting = Setting::double_well(-2.0);
    setting.options.joint_penalties = Some(Arc::new(bundle));
    let inner = inner_blockwise_fit(
        &setting.family,
        &setting.specs,
        &[array![0.0]],
        &setting.options,
        None,
    )
    .expect("one minimum");
    assert!(inner.converged);
    let beta = inner.block_states[0].beta[0];
    let slope = double_well(beta, 1) + (1.0 + strength) * beta;
    assert!(slope.abs() < 1e-7, "the objective has slope {slope} at {beta}");
    let expected = 0.5 * (1.0 + strength) * beta * beta;
    let penalty = inner.penalty_value;
    assert!((penalty - expected).abs() < 1e-9, "{penalty}, not {expected}");
}

/// At the mode of the double well the data's curvature `12β² − 4` is negative, and only the ridge
/// makes `H = 12β² − 4 + λ` positive. The fit publishes that sign, and the trace `λ/H` above its
/// rank of 1, instead of cutting either off (#2901).
#[test]
fn a_fit_publishes_the_negative_curvature_of_its_data_2901() {
    let fit = Setting::double_well(2.0).fit().expect("a fit");
    let inference = fit.inference.as_ref().expect("the fit computed inference");
    let (hessian, lambda) = (inference.penalized_hessian.as_array()[[0, 0]], fit.lambdas[0]);
    let curvature = inference.weighted_gram.as_ref().expect("the likelihood's curvature")[[0, 0]];
    assert!(curvature < 0.0, "{curvature}");
    let rounding = 4.0 * f64::EPSILON * hessian.max(lambda);
    assert!((curvature - (hessian - lambda)).abs() <= rounding, "{curvature} at λ = {lambda}");

    let bound = fit.edf_rank_bound();
    assert!(
        matches!(
            bound[..],
            [gam_solve::estimate::EdfRankBound::Uncertified { smallest_pivot, band }]
                if smallest_pivot < -band
        ),
        "{bound:?}"
    );
    let trace = fit.penalty_block_trace()[0];
    assert!(trace > 1.0, "{trace}");
    // The root of H enters twice, then come two divisions, the product with λ, and the quotient
    // here: six roundings of half an epsilon.
    let exact = lambda / hessian;
    assert!((trace - exact).abs() <= 3.0 * f64::EPSILON * exact, "{trace}, not {exact}");
    assert_eq!(fit.edf_by_block()[0], 1.0 - trace);
}

/// Without the second derivative of its curvature a family has no outer Hessian. A fit that asks for
/// it is refused with the name of what is missing, and one that does not is searched on the
/// gradient. At this optimum the Hessian without that term is 3.50 and the complete
/// one 6.77, so Newton steps on it would shrink the error by 0.93 each.
#[test]
fn a_missing_second_curvature_derivative_is_named() {
    let fit = |has_fourth_derivative, use_outer_hessian| {
        let family = Wells { has_fourth_derivative, ..Wells::of(&[double_well]) };
        let mut setting = Setting::new(family, &[2.0]);
        setting.options.use_outer_hessian = use_outer_hessian;
        // One row resolves the criterion to 1/2, and the search then stops where its curvature is
        // negative. A thousand rows resolve its minimum.
        let rows = spec_from_dense("rows", Array2::ones((1000, 1)));
        (setting.specs[0].design, setting.specs[0].offset) = (rows.design, rows.offset);
        setting.fit()
    };
    let complete = fit(true, true).expect("the complete Hessian certifies the minimum");
    let certificate = complete.artifacts.criterion_certificate.as_ref();
    assert_eq!(certificate.expect("a searched fit is certified").hessian_psd(), Some(true));
    let refused = fit(false, true).expect_err("a Hessian needs all its terms").to_string();
    let missing = "exact_newton_joint_hessiansecond_directional_derivative";
    assert!(refused.contains(missing), "{refused}");
    let on_gradient = fit(false, false).expect("the gradient alone finds the minimum");
    let found = on_gradient.log_lambdas[0];
    assert!((found - 1.62403028).abs() < 1.0e-5, "{found}");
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
    let mut mode: Option<ConstrainedWarmStart> = None;
    for lambda in [1.0e9_f64, 2.0e9] {
        let evaluation = outerobjectivegradienthessian_labeled(
            &family,
            &specs,
            &options(),
            &layout,
            &array![lambda.ln()],
            mode.as_ref(),
            &RhoPrior::Flat,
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
        BlockwiseFitOptions { joint_penalties: Some(Arc::new(bundle)), ..options() };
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
                &RhoPrior::Flat,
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

/// A mode replaces the held one only where it is lower by more than comparing the two rounds by, so
/// a tie keeps the earlier start, exact or within rounding (#3173).
#[test]
fn a_tie_within_rounding_keeps_the_earlier_start_3173() {
    // Summed from one row of the likelihood and one entry of the penalty, a comparison rounds by
    // `γ₂·(|a| + |b|)`, here 4.4e-16.
    let objective = |value| PenalizedObjective {
        value,
        likelihood_rows: 1,
        penalty_entries: 1,
        penalty_accumulation: 0.0,
        jeffreys_roundoff: 0.0,
    };
    let below_one = |value| objective(value).resolvably_below(&objective(1.0));
    assert!(below_one(0.5));
    assert!(!below_one(1.0));
    assert!(!below_one(1.0 - f64::EPSILON / 2.0));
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
    let setting = Setting::double_well(2.0);
    let deep = start_at(-2.0);
    let evaluate = |rho: f64, starts: [Option<&ConstrainedWarmStart>; 2], added: f64| {
        let rho = array![rho];
        begin_certificate_parts_capture();
        let criterion = setting.criterion();
        let watched = Watched { added, ..Watched::new(&criterion, &setting.family, &rho) };
        let published = evaluate_lowest_mode(&watched, &starts, EvalMode::ValueAndGradient)
            .expect("a mode");
        (published.evaluation, take_certificate_evidence())
    };
    let (published, evidence) = evaluate(-1.0, [None, Some(&deep)], 5.0);
    assert_eq!(well_of(-1.0, published.warm_start.block_beta[0][0]), DEEP);
    let named = evidence.likelier_optimum.expect("the shallow incumbent holds more mass");
    assert_eq!(named.priced.criterion.to_bits(), published.objective.to_bits());
    assert_eq!(named.priced.penalized_objective, published.inner.objective.value);
    assert!(named.priced.penalized_objective < named.likelier.penalized_objective);
    assert!(named.likelier.criterion < named.priced.criterion);
    assert!(named.likelier.predictors[0][0] > 0.0 && named.priced.predictors[0][1] < 0.0);
    let text = named.to_string();
    assert!(text.contains("two solutions at the same smoothing strengths"), "{text}");

    // Naming the incumbent changes neither the published value nor its evidence.
    let (alone, alone_evidence) = evaluate(-1.0, [Some(&deep), None], 5.0);
    assert_eq!(alone.objective.to_bits(), published.objective.to_bits());
    assert_eq!(alone_evidence.likelier_optimum, None, "the published mode is the incumbent's own");
    assert!(!evidence.parts.is_empty());
    assert_eq!(format!("{:?}", evidence.parts), format!("{:?}", alone_evidence.parts));
    let named_at = |rho, added| evaluate(rho, [None, Some(&deep)], added).1.likelier_optimum;
    assert_eq!(named_at(-1.0, 0.0), None, "the deep well has both");
    assert_eq!(named_at(0.5, 5.0), None, "the shallow mode is near its fold");
}

/// Where every start certifies one mode, the search follows it from the accepted iterate alone and
/// solves the other start again after 1, 2, 4, … steps, and at a followed mode's own θ. The
/// double well has one minimum while `e^ρ > 4`, and two at ρ = 0.5.
#[test]
fn a_search_follows_the_mode_its_starts_agree_on_3173() {
    let setting = Setting::double_well(2.0);
    let criterion = setting.criterion();
    let incumbent_refuses = std::cell::Cell::new(false);
    let step = |mode: &mut ConstrainedWarmStart, rho: f64| {
        let rho = array![rho];
        let watched = Watched {
            refuses_the_incumbent: incumbent_refuses.get(),
            ..Watched::new(&criterion, &setting.family, &rho)
        };
        *mode = evaluate_lowest_mode(&watched, &[Some(&*mode), None], EvalMode::ValueAndGradient)
            .expect("a mode")
            .evaluation
            .warm_start;
        watched.solves.get()
    };
    let mut mode = start_at(-2.0);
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
        assert_eq!(well_of(rho, mode.block_beta[0][0]), DEEP);
        assert_eq!(mode.agreement, None);
    }
}

/// After a reset no evaluation follows one mode before the walk has accepted a step. The last
/// points of a fit are the certificate's own, and they come after the last reset (#3173).
#[test]
fn nothing_is_followed_before_the_walk_has_accepted_a_step_3173() {
    let setting = Setting::double_well(2.0);
    let accepted_steps = Arc::new(AtomicUsize::new(0));
    let accept_step = || accepted_steps.fetch_add(1, Ordering::Relaxed);
    let mut state = CustomOuterState::with_accepted_steps(None, Arc::clone(&accepted_steps))
        .with_fixed_starts(vec![Some(start_at(-2.0))]);
    // Whether a trial followed the incumbent. A walk's starting iterate is no trial.
    let trial_follows = |state: &mut CustomOuterState, rho: f64| {
        setting
            .criterion()
            .evaluate(&setting.family, state, &array![rho], OuterEvalOrder::ValueAndGradient)
            .expect("one minimum");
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

/// The criterion at one θ is one value, whichever walk led there (#2349, #2973). A stalled search
/// therefore has no history of modes to leave.
///
/// At ρ = 0.5 both wells are minima, and walks from either publish the deeper one, also after a
/// step past the shallow well's fold. At ρ = 3 the wells are one, and each walk comes to it from
/// another side.
#[test]
fn the_criterion_keeps_no_trace_of_the_walk_2349() {
    let setting = Setting::double_well(2.0);
    let evaluate = |state: &mut CustomOuterState, rho: f64| {
        let order = OuterEvalOrder::ValueAndGradient;
        let eval = setting
            .criterion()
            .evaluate(&setting.family, state, &array![rho], order)
            .expect("a mode");
        [eval.cost, eval.gradient[0], eval.inner_beta_hint.expect("a mode")[0]]
    };
    // The criterion at `rho` after a walk from `start` through `steps`. The certificate reads the
    // same bits after a reset, with another point priced in between.
    let after = |start: f64, steps: &[f64], rho: f64| {
        let accepted = Arc::new(AtomicUsize::new(0));
        let mut state =
            CustomOuterState::with_accepted_steps(Some(start_at(start)), Arc::clone(&accepted))
                .with_fixed_starts(vec![Some(start_at(-2.0)), None]);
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
    for (rho, near) in [(0.5, [0.4, 0.45]), (3.0, [3.1, 3.05])] {
        let [value, gradient, beta] = after(-2.0, &[], rho);
        assert_eq!(well_of(rho, beta), DEEP, "rho={rho} published {beta}");
        for start in [-2.0, 2.0] {
            for steps in [&[] as &[f64], &[2.0], &[0.9, 1.2, 0.9], &near] {
                let [other_value, other_gradient, other_beta] = after(start, steps, rho);
                assert!(
                    (value - other_value).abs() <= outer_value_agreement_bound(value, other_value),
                    "V({rho}) is {other_value:.17e} after {steps:?}, against {value:.17e}"
                );
                assert!((gradient - other_gradient).abs() <= 1e-8 * (1.0 + gradient.abs()));
                assert!((beta - other_beta).abs() <= 1e-8);
            }
        }
    }
}

/// An evaluation starts from the incumbent and the fit's fixed starts. The fixed ones are left out
/// at a θ where the incumbent was already chosen against them, and only there (#3173).
#[test]
fn the_fixed_starts_are_left_out_only_where_the_rule_already_published_3173() {
    let mut state = CustomOuterState::new(None).with_fixed_starts(vec![Some(start_at(-2.0))]);
    let theta = array![0.5];
    assert_eq!(state.mode_starts_for(&theta).len(), 2);
    let mode = ConstrainedWarmStart { rho: theta.clone(), ..start_at(-2.0) };
    state.record_first_order_mode(mode.clone());
    assert_eq!(state.mode_starts_for(&theta).len(), 1);
    assert_eq!(state.mode_starts_for(&array![0.6]).len(), 2, "another θ");
    let agreement = Some(StartAgreement { followed: 1, span: 2 });
    state.warm_cache = Some(ConstrainedWarmStart { agreement, ..mode });
    assert_eq!(state.mode_starts_for(&theta).len(), 2, "a followed mode wasn't chosen");
}

/// An evaluation with hyperparameters gets one start from its driver, the incumbent, and takes the
/// caller's as well, once. At ρ = 0.5 the lower of the two modes is published, whatever the
/// incumbent. A family that declares one mode is solved from the incumbent alone (#3173).
#[test]
fn a_joint_evaluation_adds_the_callers_start_to_the_incumbent_3173() {
    let (rho, incumbent) = (0.5, Some(2.0));
    let both = Setting::double_well(-2.0);
    for starts in [&[incumbent][..], &[incumbent, None]] {
        let found = both.joint_evaluation(rho, starts);
        assert_eq!((found.solves, well_of(rho, found.beta)), (2, DEEP));
    }
    let family = Wells { declares_one_mode: true, ..Wells::of(&[double_well]) };
    let found = Setting::new(family, &[-2.0]).joint_evaluation(rho, &[incumbent]);
    assert_eq!((found.solves, well_of(rho, found.beta)), (1, SHALLOW));
    let [deep, shallow] = [DEEP, SHALLOW].map(|well| {
        let beta = stationary_points(rho)[well];
        double_well(beta, 0) + 0.5 * rho.exp() * beta * beta
    });
    assert!(deep < shallow, "the closed form orders them: {deep}, {shallow}");
}

/// A published mode near its fold is probed past its saddle, and the mode found there is published
/// where it is lower (#3173).
///
/// The caller's start in the shallow well is the only one. At ρ = 0.5 the shallow mode's share is
/// above one, so the probe crosses into the deep well. At ρ = 0 it is below one, so the shallow
/// mode stays although the deep one is lower. A second block splits the start past the saddle; its
/// curvature `1 + e²` keeps the double well's direction the softest.
#[test]
fn a_published_mode_near_its_fold_is_probed_past_its_saddle_3173() {
    let setting = Setting::new(Wells::of(&[double_well, quadratic]), &[2.0, 0.0]);
    for (rho, near_its_fold) in [(0.5, true), (0.0, false)] {
        let share = cubic_share(rho, stationary_points(rho)[SHALLOW]);
        assert_eq!(share >= 1.0, near_its_fold, "a share of {share} at rho={rho}");
        let found = setting
            .criterion()
            .at(&setting.family, &array![rho, 2.0])
            .and_then(|point| evaluate_lowest_mode(&point, &[None], EvalMode::ValueAndGradient))
            .expect("a mode")
            .evaluation;
        let well = well_of(rho, found.warm_start.block_beta[0][0]);
        assert_eq!(well, if near_its_fold { DEEP } else { SHALLOW }, "at rho={rho}");
        let excess = found.incumbent_mode_excess;
        assert_eq!(excess.is_some_and(|excess| excess > 0.0), near_its_fold, "{excess:?}");
        assert_eq!(excess.is_some(), near_its_fold, "{excess:?}");
    }
}

/// At `λ = 0.2` the right and the middle well both sit near their folds, with shares of 10.6 and
/// 2.4, and the left one does not. From the right well one crossing reaches the middle mode, whose
/// own fold asks for the next. Stopping after the first would publish the middle mode here and the
/// left one when the search returns to this θ from the middle mode (#3173).
#[test]
fn crossings_repeat_until_the_published_mode_is_its_own_answer_3173() {
    let evaluate = |start: f64| {
        Setting::new(Wells::of(&[three_wells]), &[start]).joint_evaluation(0.2_f64.ln(), &[])
    };
    let crossed = evaluate(2.0);
    assert_eq!((crossed.solves, crossed.published), (3, 2), "right, middle, left");
    assert!((crossed.beta + 1.93757).abs() < 1e-4, "the left well's mode, not {}", crossed.beta);
    let again = evaluate(crossed.beta);
    assert_eq!(again.published, 0, "the published mode is its own answer");
    assert!((again.beta - crossed.beta).abs() < 1e-8);
    assert!((again.criterion - crossed.criterion).abs() < 1e-10);
}

/// `(β² − 1)²`: two equal wells.
fn equal_wells(beta: f64, order: usize) -> f64 {
    double_well(beta, order) - [TILT * beta, TILT, 0.0, 0.0, 0.0][order]
}

/// A thousand observations resolve the criterion to `1/2000`.
fn observed_a_thousand_times(potential: Potential, start: f64) -> Setting {
    let mut setting = Setting::new(Wells::of(&[potential]), &[start]);
    let design = Array2::<f64>::ones((1000, 1));
    let spec = &setting.specs[0];
    setting.specs = vec![ParameterBlockSpec {
        penalties: spec.penalties.clone(),
        nullspace_dims: spec.nullspace_dims.clone(),
        initial_log_lambdas: spec.initial_log_lambdas.clone(),
        initial_beta: spec.initial_beta.clone(),
        ..gam_problem::test_support::spec_from_dense("well", design)
    }];
    setting
}

/// `∫ β^k·e^{−f} dβ` for `f` with the ridge `½e^ρβ²`, by the trapezoidal rule.
fn moment(potential: Potential, rho: f64, k: i32) -> f64 {
    let step = 1e-3;
    let sum: f64 = (-5000..=5000)
        .map(|place| step * f64::from(place))
        .map(|beta| beta.powi(k) * (-potential(beta, 0) - 0.5 * rho.exp() * beta * beta).exp())
        .sum();
    sum * step
}

/// The criterion without an approximation: the prior's normalizer is in it.
fn exact_criterion(potential: Potential, rho: f64) -> f64 {
    -moment(potential, rho, 0).ln() + 0.5 * std::f64::consts::TAU.ln() - 0.5 * rho
}

/// The average along the line through two solutions is the whole integral, below the fold that ends
/// one of them and beyond it, and where the penalty bends more than the hold does. The line is the
/// one found at ρ = 0.5. Its derivatives are those of its value.
#[test]
fn the_average_over_two_wells_is_the_integral() {
    let setting = observed_a_thousand_times(double_well, 2.0);
    let [shallow, deep] = [2.0, -2.0].map(start_at);
    let at = |rho: f64| {
        setting.criterion().at(&setting.family, &array![rho]).and_then(|point| {
            ModeLine::through_two_solutions(&point, &[Some(&shallow), Some(&deep)])
        })
    };
    let (line, first) = at(0.5).expect("both wells solve").expect("both wells count");
    assert_eq!(well_of(0.5, first.block_beta[0][0]), DEEP, "the first has the most mass");
    assert!(at(3.0).expect("one well").is_none(), "the most smoothed point has one solution");

    let along = |rho: f64| {
        setting
            .criterion()
            .at(&setting.family, &array![rho])
            .and_then(|point| line.average(&point, None, EvalMode::ValueGradientHessian))
            .expect("an average")
            .evaluation()
    };
    for rho in [-6.0, -1.0, 0.0, 0.5, 0.9, 1.1, 2.0, 4.0, 8.0] {
        let found = along(rho);
        let exact = exact_criterion(double_well, rho);
        assert!((found.objective - exact).abs() < 1e-3, "{} at {rho}: {exact}", found.objective);

        let step = 1e-3;
        let [below, above] = [rho - step, rho + step].map(along);
        let slope = (above.objective - below.objective) / (2.0 * step);
        assert!((found.gradient[0] - slope).abs() < 1e-3, "{} at {rho}: {slope}", found.gradient);
        let bend = (above.gradient[0] - below.gradient[0]) / (2.0 * step);
        let hessian = found.outer_hessian.expect("a Hessian")[[0, 0]];
        assert!((hessian - bend).abs() < 1e-3, "{hessian} at {rho}: {bend}");
    }
}

/// A driver with hyperparameters of its own averages the same way. The derivatives are taken at the
/// fits that its value has solved, and the fit is assembled from the posterior's own mean.
#[test]
fn a_joint_evaluation_averages_over_both_wells() {
    let setting = observed_a_thousand_times(double_well, 2.0);
    let rho = array![0.5];
    let mut specs = setting.specs.clone();
    specs[0].initial_log_lambdas = rho.clone();
    let layout = Arc::new(test_design_hyper_layout(vec![Vec::new()]));
    let point = JointPoint::new(&setting.family, &specs, &setting.options, &rho, layout)
        .expect("a point");
    let deep = CustomFamilyWarmStart { inner: start_at(-2.0) };
    let (line, first) = point
        .line_through_two_solutions(&[Some(deep)])
        .expect("both wells solve")
        .expect("both wells count");

    let value = point.along(&line, Some(&first), EvalMode::ValueOnly).expect("an average");
    let (cost, places) = (value.result.objective, value.held.len());
    let exact = |rho: f64| exact_criterion(double_well, rho);
    assert!((cost - exact(0.5)).abs() < 1e-3, "{cost}, exactly {}", exact(0.5));

    // An evaluation that starts from this one's places finds the same fits.
    let start = value.result.warm_start.clone();
    assert_eq!(start.inner.along.len(), places);
    let again = point.along(&line, Some(&start), EvalMode::ValueOnly).expect("an average");
    assert_eq!(again.held.len(), places);
    assert!((again.result.objective - cost).abs() < 1e-9, "{}, first {cost}", again.result.objective);

    let sloped = point.with_derivatives(value, EvalMode::ValueAndGradient).expect("its slope");
    assert_eq!(sloped.result.objective.to_bits(), cost.to_bits());
    assert_eq!(sloped.held.len(), places);
    let slope = (exact(0.501) - exact(0.499)) / 0.002;
    let found = sloped.result.gradient[0];
    assert!((found - slope).abs() < 1e-3, "a slope of {found}, exactly {slope}");

    let posterior = sloped
        .into_posterior(&setting.family, &specs, &setting.options)
        .expect("a mean and a variance");
    let mean = posterior.inner.block_states[0].beta[0];
    let exact = moment(double_well, 0.5, 1) / moment(double_well, 0.5, 0);
    assert!((mean - exact).abs() < 1e-3, "a mean of {mean}, exactly {exact}");
    assert_eq!(posterior.objective.to_bits(), cost.to_bits());
}

/// On one thread and on four, an average has the same value and derivatives to the last bit and
/// tells a listening certificate the same.
#[test]
fn an_average_is_the_same_on_any_number_of_threads() {
    let on = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("a pool");
        let average = || {
            let setting = observed_a_thousand_times(double_well, 2.0);
            let [shallow, deep] = [2.0, -2.0].map(start_at);
            let (criterion, rho) = (setting.criterion(), array![0.5]);
            let point = criterion.at(&setting.family, &rho).expect("a point");
            let (line, first) =
                ModeLine::through_two_solutions(&point, &[Some(&shallow), Some(&deep)])
                    .expect("both wells solve")
                    .expect("both wells count");
            // Only an average knows its places, and the next one fits those side by side.
            let start = line
                .average(&point, Some(&first), EvalMode::ValueOnly)
                .expect("a first average")
                .evaluation()
                .warm_start;
            assert!(start.along.len() > 1, "there are places to fit side by side");
            begin_certificate_parts_capture();
            let found = line
                .average(&point, Some(&start), EvalMode::ValueGradientHessian)
                .expect("an average")
                .evaluation();
            let evidence = take_certificate_evidence();
            assert_eq!(evidence.parts.len(), 1, "the one strength has its parts");
            let hessian = found.outer_hessian.expect("a Hessian")[[0, 0]];
            let numbers = [found.objective, found.gradient[0], hessian].map(f64::to_bits);
            (numbers, format!("{evidence:?}"))
        };
        pool.install(|| gam_runtime::parallel::with_top_level(true, average))
    };
    assert_eq!(on(1), on(4));
}

/// Two solutions with the same mass give a fit with the mean and the variance of the whole
/// posterior, at the strength with the best integral. Laplace's rule at one of them falls without
/// bound where the two meet, at `e^ρ = 4`, and has no best strength.
#[test]
fn a_fit_with_two_equal_solutions_is_their_average() {
    let fit = observed_a_thousand_times(equal_wells, 2.0).fit().expect("a fit");
    let rho = fit.log_lambdas[0];
    let value = |rho: f64| exact_criterion(equal_wells, rho);
    let [below, here, above] = [rho - 0.2, rho, rho + 0.2].map(value);
    assert!(here < below && here < above, "{below}, {here}, {above} around {rho}");
    let mean = fit.beta_flat()[0];
    assert!(mean.abs() < 1e-3, "a mean of {mean}");
    let variance = fit.covariance_conditional.expect("a covariance")[[0, 0]];
    let exact = moment(equal_wells, rho, 2) / moment(equal_wells, rho, 0);
    assert!((variance / exact - 1.0).abs() < 1e-2, "a variance of {variance}, exactly {exact}");
}
