//! What the tests of this crate share: made-up cohorts, the fits several of them read, and the
//! dense integral a subject's likelihood is compared with.

mod cohorts;
mod derivatives;
mod entry;
mod evidence;
mod fits;
mod forecasts;
mod interpolation;
mod likelihood;
mod readings;
mod reference;

use crate::chain::GaussHermite;
use crate::cohort::{
    CovariateSegment, Event, EventHistoryCohort, EventHistoryError, MarkKind, SubjectHistory, SubjectNodes, expand_nodes,
};
use crate::family::{
    EventHistoryFamily, EventHistoryFit, EventHistorySpec, JointEvaluation, RankStart, RiskSetCentring, fit_event_history,
    fit_event_history_formulas,
};
use crate::forecast::{Forecast, ForecastRequest, FutureSegment, PopulationForecastRequest};
use crate::marginal::{Evaluation, SubjectInputs, subject_marginal};
use crate::posterior::CoefficientPosterior;
use crate::predictor::EventHistoryPredictor;
use crate::preserve::{ReferenceGrid, ReferenceStrata};
use crate::scalar::{Jet, OneSeed, Rows};
use gam_problem::ParameterBlockState;
use gam_problem::custom_family::BlockwiseFitOptions;
use gam_runtime::test_support::install_diagnostic_logger;
use gam_terms::smooth::{LinearCoefficientGeometry, LinearTermSpec, TermCollectionSpec};
use ndarray::{Array1, Array2, array};
use std::f64::consts::{PI, SQRT_2};
use std::sync::{Arc, LazyLock};

fn gaussian(x: f64, mean: f64, variance: f64) -> f64 {
    (-(x - mean).powi(2) / (2.0 * variance)).exp() / (2.0 * PI * variance).sqrt()
}

/// `∫ f` over `[−reach, reach]` by the trapezoid rule, which converges faster than any power of
/// its step for a smooth `f` that has died out at both ends.
fn integral(reach: f64, step: f64, f: impl Fn(f64) -> f64) -> f64 {
    let steps = (reach / step).round() as i32;
    (-steps..=steps).map(|i| step * f(step * f64::from(i))).sum()
}

#[track_caller]
fn assert_near(what: impl std::fmt::Display, value: f64, exact: f64, bar: f64) {
    assert!((value - exact).abs() <= bar, "{what}: {value} against {exact}, allowed {bar:e}");
}

/// How far `value` is from `reference`, relative to `1 + |reference|`.
fn apart(value: f64, reference: f64) -> f64 {
    (value - reference).abs() / (1.0 + reference.abs())
}

/// The nodes of a subject at `times`, every mark at risk with the same `exposures`; the event
/// `counts` go node by node.
fn subject(marks: usize, times: &[f64], exposures: &[f64], counts: &[f64]) -> SubjectNodes {
    SubjectNodes {
        first_row: 0,
        times: times.to_vec(),
        gaps: times.windows(2).map(|w| w[1] - w[0]).collect(),
        weights: exposures.to_vec(),
        exposures: Array2::from_shape_fn((times.len(), marks), |(n, _)| exposures[n]),
        counts: Array2::from_shape_vec((times.len(), marks), counts.to_vec()).expect("a count per node and mark"),
        covariate_rows: vec![0; times.len()],
        readings: vec![Vec::new(); times.len()],
        known: None,
    }
}

/// Two marks at four nodes, two of them with an event of the first mark and one of the second.
fn four_nodes(times: [f64; 4]) -> SubjectNodes {
    subject(2, &times, &[0.3, 0.0, 0.5, 0.2], &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0])
}

/// A subject's marginal in one unit of time, centred on the stationary prior, without readings.
fn inputs_of<'a, S>(
    nodes: &'a SubjectNodes, eta0: &'a [S], loadings: &'a [S], rates: &'a [S], gh: &'a GaussHermite,
) -> SubjectInputs<'a, S> {
    SubjectInputs {
        nodes, eta0, loadings, rates, gh,
        time_scale: 1.0,
        continuation_gap: 0.0,
        log_normaliser: None,
        log_noise: &[],
    }
}

fn loglik<S: Jet>(inputs: &SubjectInputs<'_, S>) -> S {
    subject_marginal(inputs, Evaluation::Value).expect("marginal").loglik
}

/// A number that moves with nothing.
fn constant(value: f64) -> OneSeed {
    Rows::seed(value, [0.0])
}

/// A subject's log-likelihood by the trapezoid rule over the latent states, with `points` values
/// over ±9 for each atom. No rate may be zero.
fn dense_loglik(inputs: &SubjectInputs<'_, f64>, points: usize) -> f64 {
    let (nodes, atoms, marks) = (inputs.nodes, inputs.rates.len(), inputs.nodes.counts.ncols());
    let h = 18.0 / (points - 1) as f64;
    let z: Vec<f64> = (0..points).map(|i| -9.0 + h * i as f64).collect();
    let along = |flat: usize, k: usize| flat / points.pow(k as u32) % points;
    let size = points.pow(atoms as u32);
    let mut density: Vec<f64> =
        (0..size).map(|i| (0..atoms).map(|k| h * gaussian(z[along(i, k)], 0.0, 1.0)).product()).collect();
    let mut total = 0.0;
    for n in 0..nodes.len() {
        for k in (0..atoms).filter(|_| n > 0) {
            let phi = (-inputs.rates[k] * nodes.gaps[n - 1]).exp();
            let step: Vec<f64> = z
                .iter()
                .flat_map(|&to| z.iter().map(move |&from| h * gaussian(to, phi * from, 1.0 - phi * phi)))
                .collect();
            let stride = points.pow(k as u32);
            density = (0..size)
                .map(|i| {
                    let to = along(i, k);
                    let line = i - to * stride;
                    (0..points).map(|from| step[to * points + from] * density[line + from * stride]).sum()
                })
                .collect();
        }
        for (i, value) in density.iter_mut().enumerate() {
            for d in 0..marks {
                let loadings = &inputs.loadings[d * atoms..(d + 1) * atoms];
                let latent: f64 = loadings.iter().enumerate().map(|(k, a)| a * z[along(i, k)]).sum();
                let mean = inputs.eta0[n * marks + d] + latent;
                let eta = mean - 0.5 * loadings.iter().map(|a| a * a).sum::<f64>();
                *value *= (nodes.counts[[n, d]] * eta - nodes.exposures[[n, d]] * eta.exp()).exp();
                for (_, reading) in nodes.readings[n].iter().filter(|(mark, _)| *mark == d) {
                    let (_, log_noise) = inputs.log_noise.iter().find(|(mark, _)| *mark == d).expect("a noise scale");
                    *value *= gaussian(*reading, mean, (2.0 * log_noise).exp());
                }
            }
        }
        let mass: f64 = density.iter().sum();
        total += mass.ln();
        density.iter_mut().for_each(|value| *value /= mass);
    }
    total
}

struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

/// Person `s`, followed from time zero to `exit` with covariate row `row`.
fn person(s: usize, row: usize, exit: f64, events: Vec<Event>) -> SubjectHistory {
    SubjectHistory {
        id: format!("s{s}"),
        entry: 0.0,
        history_start: None,
        exit,
        events,
        segments: vec![CovariateSegment { start: 0.0, row }],
        readings: Vec::new(),
    }
}

/// Marks `m0`, `m1`, … of these kinds, and at most one covariate, `x`.
fn cohort_of(kinds: &[MarkKind], covariates: Array2<f64>, subjects: Vec<SubjectHistory>) -> EventHistoryCohort {
    let mut cohort = EventHistoryCohort {
        mark_names: (0..kinds.len()).map(|d| format!("m{d}")).collect(),
        mark_kinds: kinds.to_vec(),
        covariate_names: vec!["x".to_string(); covariates.ncols()],
        covariate_levels: vec![Vec::new(); covariates.ncols()],
        covariates,
        subjects,
    };
    cohort.validate().expect("a valid cohort");
    cohort
}

/// A cohort to make up. The log-intensity of a mark is its intercept plus `slope · x` plus its
/// loadings times the latent states, independent Ornstein-Uhlenbeck processes of unit variance
/// with these `rates`.
struct Simulation<'a> {
    people: usize,
    follow_up: f64,
    /// Every mark's intercept, loadings and kind.
    marks: &'a [(f64, &'a [f64], MarkKind)],
    slope: f64,
    rates: &'a [f64],
    seed: u64,
}

impl Simulation<'_> {
    /// The cohort and each person's latent path, steps by states. The states are exact at 400
    /// steps and held between them. Given the path, a step's events are Poisson and spread
    /// evenly over it.
    fn run(&self) -> (EventHistoryCohort, Vec<Array2<f64>>) {
        let mut rng = Rng(self.seed);
        let steps = 400;
        let dt = self.follow_up / steps as f64;
        let phi: Vec<f64> = self.rates.iter().map(|rate| (-rate * dt).exp()).collect();
        let mut covariates = Array2::<f64>::zeros((self.people, 1));
        let (mut subjects, mut paths) = (Vec::new(), Vec::new());
        for s in 0..self.people {
            let x = rng.normal();
            covariates[[s, 0]] = x;
            let mut z: Vec<f64> = phi.iter().map(|_| rng.normal()).collect();
            let mut path = Array2::<f64>::zeros((steps, phi.len()));
            let (mut events, mut exit) = (Vec::new(), self.follow_up);
            let mut at_risk = vec![true; self.marks.len()];
            'steps: for step in 0..steps {
                path.row_mut(step).assign(&Array1::from(z.clone()));
                let mut fired: Vec<Event> = Vec::new();
                for (mark, (intercept, loadings, _)) in self.marks.iter().enumerate().filter(|(mark, _)| at_risk[*mark]) {
                    let latent: f64 = loadings.iter().zip(&z).map(|(a, z)| a * z).sum();
                    let mean = (intercept + self.slope * x + latent).exp() * dt;
                    // A Poisson number by inversion of its cumulative sum.
                    let threshold = rng.uniform();
                    let (mut count, mut term) = (0_u32, (-mean).exp());
                    let mut cumulative = term;
                    while threshold > cumulative && count < 1000 {
                        count += 1;
                        term *= mean / f64::from(count);
                        cumulative += term;
                    }
                    fired.extend((0..count).map(|_| Event { time: dt * (step as f64 + rng.uniform()), mark }));
                }
                fired.sort_by(|a, b| a.time.total_cmp(&b.time));
                for event in fired {
                    let (mark, time) = (event.mark, event.time);
                    if !at_risk[mark] {
                        continue;
                    }
                    events.push(event);
                    at_risk[mark] = self.marks[mark].2 == MarkKind::Recurrent;
                    if self.marks[mark].2 == MarkKind::Terminal {
                        exit = time;
                        break 'steps;
                    }
                }
                for (z, phi) in z.iter_mut().zip(&phi) {
                    *z = phi * *z + (1.0 - phi * phi).sqrt() * rng.normal();
                }
            }
            subjects.push(person(s, s, exit, events));
            paths.push(path);
        }
        let kinds: Vec<MarkKind> = self.marks.iter().map(|mark| mark.2).collect();
        (cohort_of(&kinds, covariates, subjects), paths)
    }
}

/// `people` followed for six units of time, with one recurrent mark of log-intensity
/// `−0.8 + ½x + loading · z(t)`, and their paths of `z`.
fn recurrent(people: usize, loading: f64, seed: u64) -> (EventHistoryCohort, Vec<Array2<f64>>) {
    let marks: &[(f64, &[f64], MarkKind)] = &[(-0.8, &[loading], MarkKind::Recurrent)];
    Simulation { people, follow_up: 6.0, marks, slope: 0.5, rates: &[0.4], seed }.run()
}

/// Two causes of death and a recurrent mark with constant hazards in 120 people.
fn competing_risks(seed: u64) -> EventHistoryCohort {
    let marks: &[(f64, &[f64], MarkKind)] =
        &[(-1.4, &[0.0], MarkKind::Terminal), (-2.0, &[0.0], MarkKind::Terminal), (-0.6, &[0.0], MarkKind::Recurrent)];
    Simulation { people: 120, follow_up: 4.0, marks, slope: 0.0, rates: &[1.0], seed }.run().0
}

/// A death, a diagnosis and a recurrent mark that share one latent state, in 60 people: loadings
/// large enough that the evidence pays for the state.
fn shared_state() -> EventHistoryCohort {
    let marks: &[(f64, &[f64], MarkKind)] =
        &[(-1.2, &[1.4], MarkKind::Terminal), (-1.8, &[1.1], MarkKind::Once), (-0.5, &[1.2], MarkKind::Recurrent)];
    Simulation { people: 60, follow_up: 4.0, marks, slope: 0.4, rates: &[0.5], seed: 41 }.run().0
}

/// An intercept alone. The likelihood's best rate of a mark is then its events over the exposure.
fn intercept() -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: Vec::new(),
        random_effect_terms: Vec::new(),
        smooth_terms: Vec::new(),
        level: Default::default(),
    }
}

/// An intercept and the first column of the node data, unpenalised.
fn linear() -> TermCollectionSpec {
    let term = LinearTermSpec {
        name: "x".to_string(),
        feature_cols: vec![0],
        double_penalty: false,
        coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
        coefficient_min: None,
        coefficient_max: None,
        frozen_function_mass: None,
    };
    TermCollectionSpec { linear_terms: vec![term], ..intercept() }
}

/// The same terms for every mark, first tried at this Gauss-Hermite order.
fn spec(terms: TermCollectionSpec, order: usize) -> EventHistorySpec {
    let mut spec = EventHistorySpec::new(vec![terms]);
    spec.gauss_hermite_order = order;
    spec
}

/// A family of one mark with an intercept and `x`, and the rates and loadings of `atoms` atoms,
/// read at coefficients in one vector: the mark's two, then the latent block's.
struct OneMark {
    family: EventHistoryFamily,
    design: Array2<f64>,
}

impl OneMark {
    fn new(cohort: &EventHistoryCohort, quadrature_order: usize, atoms: usize, order: usize) -> Self {
        let nodes = Arc::new(expand_nodes(cohort, quadrature_order, 0).expect("nodes"));
        let design = Array2::from_shape_fn((nodes.total_nodes, 2), |(row, j)| {
            if j == 0 { 1.0 } else { nodes.node_data[[row, 0]] }
        });
        let tolerance = EventHistorySpec::new(Vec::new()).quadrature_tolerance;
        let (designs, held) = (vec![Arc::new(design.clone())], vec![None; atoms]);
        let family = EventHistoryFamily::new(nodes, designs, atoms, order, cohort.time_scale(), held, tolerance);
        Self { family: family.expect("family"), design }
    }

    fn states(&self, theta: &[f64]) -> Vec<ParameterBlockState> {
        let (mark, latent) = theta.split_at(2);
        let mark = Array1::from(mark.to_vec());
        let mut states = vec![ParameterBlockState { eta: self.design.dot(&mark), beta: mark }];
        if !latent.is_empty() {
            let (beta, eta) = (Array1::from(latent.to_vec()), Array1::zeros(self.design.nrows()));
            states.push(ParameterBlockState { beta, eta });
        }
        states
    }

    fn joint(&self, theta: &[f64]) -> Arc<JointEvaluation> {
        self.family.joint_evaluation(&self.states(theta)).expect("joint evaluation")
    }

    fn loglik(&self, theta: &[f64]) -> f64 {
        self.family.log_likelihood(&self.states(theta)).expect("value")
    }
}

/// A cohort and its fit.
struct Fitted {
    cohort: EventHistoryCohort,
    fit: EventHistoryFit,
}

impl Fitted {
    fn new(mut cohort: EventHistoryCohort, spec: &EventHistorySpec) -> Self {
        install_diagnostic_logger();
        let fit = fit_event_history(&mut cohort, spec).unwrap_or_else(|error| panic!("the fit failed: {error}"));
        Self { cohort, fit }
    }

    fn from_formulas(mut cohort: EventHistoryCohort, formulas: &[&str], strata: Option<ReferenceStrata>) -> Self {
        install_diagnostic_logger();
        let fit = fit_event_history_formulas(&mut cohort, formulas, BlockwiseFitOptions::default(), strata)
            .unwrap_or_else(|error| panic!("the fit of {formulas:?} failed: {error}"));
        Self { cohort, fit }
    }

    /// Every mark's rate where nothing but an intercept was fitted.
    fn rates(&self) -> [f64; 3] {
        std::array::from_fn(|d| self.fit.mark_coefficients(d)[0].exp())
    }

    fn predictor(&self) -> EventHistoryPredictor {
        EventHistoryPredictor::of(&self.fit, &self.cohort).expect("a predictor of the fit")
    }

    /// The predictor with a posterior that spreads nowhere: it forecasts at the fitted
    /// coefficients, where constant hazards have closed forms, and resolves them to `√ε`.
    fn predictor_at_the_fit(&self) -> EventHistoryPredictor {
        let mut predictor = self.predictor();
        let width = predictor.coefficients().len();
        let widths: Vec<usize> = (0..self.fit.marks()).map(|d| self.fit.mark_coefficients(d).len()).collect();
        predictor.document.posterior = gaussian_posterior(&Array2::zeros((width, width)), &widths);
        predictor
    }

    fn forecast(&self, predictor: &EventHistoryPredictor, history: &SubjectHistory, horizons: &[f64]) -> Forecast {
        let covariates = self.cohort.covariates.view();
        let request = ForecastRequest { history, covariates, stratum: 0, horizons, future: &[] };
        predictor.forecast(&request).expect("a forecast from a history")
    }

    /// Somebody whose follow-up ended without a death.
    fn censored(&self) -> &SubjectHistory {
        let kinds = &self.cohort.mark_kinds;
        self.cohort.subjects.iter().find(|s| s.terminal_event(kinds).is_none()).expect("a censored person")
    }

    fn dead(&self) -> &SubjectHistory {
        let kinds = &self.cohort.mark_kinds;
        self.cohort.subjects.iter().find(|s| s.terminal_event(kinds).is_some()).expect("a death")
    }
}

/// A population forecast from time `start` at covariate value `x`.
fn population(predictor: &EventHistoryPredictor, start: f64, x: f64, horizons: &[f64]) -> Forecast {
    let future = [FutureSegment { start, covariates: vec![x] }];
    let request = PopulationForecastRequest { start, stratum: 0, horizons, future: &future };
    predictor.population_forecast(&request).expect("a population forecast")
}

/// A Gaussian posterior of coefficients whose first blocks, of these `widths`, are the marks'.
fn gaussian_posterior(covariance: &Array2<f64>, widths: &[usize]) -> CoefficientPosterior {
    CoefficientPosterior::of(covariance, widths, |_| Ok(Array2::zeros(covariance.dim()))).expect("a posterior")
}

/// The competing risks fitted with an intercept each, at a Gauss-Hermite order that integrates
/// nothing here: the model has no atom, so every forecast has a closed form in the fitted rates.
fn constant_hazards(order: usize) -> Fitted {
    let fitted = Fitted::new(competing_risks(64), &spec(intercept(), order));
    assert_eq!(fitted.fit.rank(), 0, "constant hazards must need no atom: {:?}", fitted.fit.rank_path);
    assert_eq!(fitted.fit.family.gauss_hermite_order(), order, "the fit left its Gauss-Hermite order");
    fitted
}

static CONSTANT: LazyLock<Fitted> = LazyLock::new(|| constant_hazards(9));

/// The normaliser `log M(t)` of [`KINKED`], linear between these times.
const KINKS: [(f64, f64); 6] = [(0.0, 0.0), (0.7, 0.4), (1.9, -0.3), (3.1, 0.2), (6.0, 0.0), (16.0, -0.2)];

/// The constant hazards centred on a reference population whose normaliser is [`KINKS`] for
/// every mark, so the intensity of mark `d` is `r_d e^{−log M(t)}`.
static KINKED: LazyLock<Fitted> = LazyLock::new(|| {
    let mut fitted = constant_hazards(9);
    let marks = fitted.fit.marks();
    let times = KINKS.map(|(time, _)| time).to_vec();
    fitted.fit.centring = Some(RiskSetCentring {
        grid: ReferenceGrid { gaps: times.windows(2).map(|w| w[1] - w[0]).collect(), times },
        profiles: Array2::zeros((1, fitted.cohort.covariates.ncols())),
        coefficients: Vec::new(),
        log_normaliser: KINKS.iter().flat_map(|&(_, value)| std::iter::repeat_n(value, marks)).collect(),
        log_risk_mass: vec![0.0; KINKS.len() * marks],
        masks: 0,
        mask_of_mark: vec![0; marks],
    });
    fitted
});

/// Eighty people whose recurrent mark has a shared risk of loading one, with their latent paths.
static SHARED_RISK: LazyLock<(Fitted, Vec<Array2<f64>>)> = LazyLock::new(|| {
    let (cohort, paths) = recurrent(80, 1.0, 7);
    (Fitted::new(cohort, &spec(linear(), 11)), paths)
});

/// A start that carries the given atoms, no mark coefficients and no new atom.
fn atoms_start(loadings: Vec<f64>, log_rates: Vec<f64>, log_lambdas: Vec<f64>, rate_held: Vec<bool>) -> RankStart {
    RankStart { mark_betas: Vec::new(), log_noise: None, loadings, log_rates, log_lambdas, rate_held, atom: None }
}
