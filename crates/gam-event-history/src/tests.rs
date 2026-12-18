use super::chain::{
    AtomTransition, BackwardKernel, FactorMark, ForwardKernel, GaussHermite, Grid, LogFactor,
    SplitDensity, axis_order,
};
use super::cohort::{
    CovariateSegment, Event, EventHistoryCohort, MarkKind, Reading, SubjectHistory, SubjectNodes,
    design_rows, expand_nodes, mesh_cells,
};
use super::covariance::{
    DirectionEvidence, DirectionProfile, SubjectResiduals, covariance_score, direction_information,
    empirical_bayes_ridge, quartic_direction_moments, ridge_profile,
};
use super::family::{
    Directional, EventHistoryFamily, EventHistoryFit, EventHistorySpec,
    RankStart, fit_event_history, fit_event_history_formulas,
};
use super::forecast::{ForecastRequest, FutureSegment, PopulationForecastRequest, SpellPit, pit_uniform_distance};
use super::posterior::CoefficientPosterior;
use super::predictor::{EVENT_HISTORY_MODEL_KIND, EVENT_HISTORY_MODEL_VERSION, EventHistoryPredictor};
use super::marginal::{
    Coefficients, Evaluation, SubjectInputs, SubjectOutput, forward_filter, subject_marginal,
};
use super::scalar::{Jet, OneSeed, Rows, TwoSeed};
use super::window::WindowSpec;
use super::preserve::{ReferenceGrid, ReferenceStrata, killing_masks, stratum_normalisers};
use gam_runtime::test_support::install_diagnostic_logger;
use gam_problem::custom_family::BlockwiseFitOptions;
use gam_problem::ParameterBlockState;
use gam_math::jet_scalar::JetField;
use gam_terms::FitNotes;
use gam_terms::smooth::{
    LinearCoefficientGeometry, LinearTermSpec, TermCollectionSpec, build_term_collection_design,
};
use ndarray::{Array1, Array2, Axis, array};
use std::sync::Arc;

fn gaussian(x: f64, mean: f64, variance: f64) -> f64 {
    (-(x - mean).powi(2) / (2.0 * variance)).exp() / (2.0 * std::f64::consts::PI * variance).sqrt()
}

/// A path that stopped on an unresolved decision stopped at the order the model is
/// certified at, with no certifiable rung above it.
fn assert_rank_stop_explained(fit: &EventHistoryFit) {
    emit(&format!("[rank-stop] rank {}: {:?}", fit.rank(), fit.rank_path.last()));
    if let Some(growth) = fit.unresolved_growth() {
        let order = fit.quadrature.gauss_hermite_order;
        let size = crate::family::EvaluationSize::grown(&fit.family);
        assert_eq!(growth.gauss_hermite_order, order);
        assert!(!crate::family::certifiable(2 * order - 1, size), "order {} is certifiable", 2 * order - 1);
    }
}

fn subject(times: &[f64], exposures: &[f64], counts: &[Vec<f64>]) -> SubjectNodes {
    let marks = counts[0].len();
    let mut matrix = Array2::<f64>::zeros((times.len(), marks));
    for (n, row) in counts.iter().enumerate() {
        for (d, &c) in row.iter().enumerate() {
            matrix[[n, d]] = c;
        }
    }
    let mut exposure_matrix = Array2::<f64>::zeros((times.len(), marks));
    for (n, &w) in exposures.iter().enumerate() {
        for d in 0..marks {
            exposure_matrix[[n, d]] = w;
        }
    }
    SubjectNodes {
        first_row: 0,
        times: times.to_vec(),
        gaps: times.windows(2).map(|w| w[1] - w[0]).collect(),
        weights: exposures.to_vec(),
        exposures: exposure_matrix,
        counts: matrix,
        covariate_rows: vec![0; times.len()],
        readings: vec![Vec::new(); times.len()],
    }
}

/// #2964: past an event with a large loading the filtered log density is a
/// Gaussian plus the node term `y η − Δ e^{η}`, whose compensator is a wall
/// falling by millions across the hull. Interpolated through the nodes it
/// oscillates by as much, and `exp` of the overshoot is a predicted density
/// far above anything a Markov transition can produce. Carried as the
/// explicit factor it is, it is evaluated exactly at the inner points: the
/// prediction stays under the transition's ceiling
/// `p̂(z') = ∫ N(z'; φz, q) α(z) dz ≤ sup α / φ` at every target point, and
/// what error remains is the inner rule's quadrature of the wall, which
/// shrinks as the order rises.
#[test]
fn a_forward_step_interpolates_no_node_factor_2964() {
    let (base, loading, exposure, count) = (0.2, 2.0, 0.3, 1.0);
    let kappa: f64 = 0.4;
    let phi = (-kappa).exp();
    let q = 1.0 - phi * phi;
    let factor = |z: f64| count * (base + loading * z) - exposure * (base + loading * z).exp();
    let unnormalised = |z: f64| gaussian(z, 0.0, 1.0).ln() + factor(z);
    // The filtered density and every exact prediction from it, by a dense
    // rectangle rule over a range its Gaussian tails never reach.
    let h = 5e-4;
    let dense: Vec<f64> = (0..=160_000).map(|i| -40.0 + h * i as f64).collect();
    let log_sum_exp = |terms: &mut dyn Iterator<Item = f64>| -> f64 {
        let terms: Vec<f64> = terms.collect();
        let top = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        top + terms.iter().map(|t| (t - top).exp()).sum::<f64>().ln()
    };
    let log_c = log_sum_exp(&mut dense.iter().map(|&z| unnormalised(z))) + h.ln();
    let log_alpha = |z: f64| unnormalised(z) - log_c;
    let mean: f64 = dense.iter().map(|&z| h * log_alpha(z).exp() * z).sum();
    let variance: f64 = dense.iter().map(|&z| h * log_alpha(z).exp() * (z - mean).powi(2)).sum();
    let ceiling = dense.iter().map(|&z| log_alpha(z)).fold(f64::NEG_INFINITY, f64::max) - phi.ln();
    let exact = |z_next: f64| -> f64 {
        log_sum_exp(&mut dense.iter().map(|&z| gaussian(z_next, phi * z, q).ln() + log_alpha(z)))
            + h.ln()
    };
    let mut previous_error = f64::INFINITY;
    for order in [9, 15, 21] {
        let gh = GaussHermite::new(order).expect("rule");
        let from = Arc::new(Grid::standard(&gh, vec![0], &0.0));
        // The next node's grid, at the predicted moments.
        let to = from.at(&gh, vec![phi * mean], &[phi * phi * variance + q]);
        let density = SplitDensity {
            grid: Arc::clone(&from),
            smooth: (0..from.size())
                .map(|i| gaussian(*from.coordinate(i, 0), 0.0, 1.0).ln() - log_c)
                .collect(),
            factor: LogFactor {
                marks: vec![FactorMark {
                    count,
                    log_exposure: Some(exposure.ln()),
                    base,
                    loadings: vec![loading],
                }],
                constant: 0.0,
            },
        };
        let kernel = ForwardKernel::new(&gh, &density, &to, &[AtomTransition::new(&kappa)]);
        let predicted = kernel.log_predicted();
        let mut error = 0.0_f64;
        for (j, &log_p) in predicted.iter().enumerate() {
            let z = *to.coordinate(j, 0);
            assert!(
                log_p.is_finite() && log_p <= ceiling,
                "order {order}, node {j} at {z}: log predicted {log_p} above the ceiling {ceiling}"
            );
            error = error.max((log_p - exact(z)).abs());
        }
        assert!(
            error < previous_error,
            "order {order}: worst log error {error} did not shrink from {previous_error}"
        );
        previous_error = error;
    }
}

/// Each target's own values, out of a batch in which the target runs fastest.
fn by_target(values: &[f64], targets: usize) -> Vec<Vec<f64>> {
    (0..targets).map(|at| values[at..].iter().step_by(targets).copied().collect()).collect()
}

#[test]
fn forward_kernel_is_exact_on_a_gaussian() {
    let gh = GaussHermite::new(15).expect("rule");
    let from = Arc::new(Grid::new(&gh, vec![0.1], vec![0.9], vec![0], &0.0));
    let to = Grid::new(&gh, vec![0.4], vec![0.5], vec![0], &0.0);
    let kappa = 0.35;
    let transition = AtomTransition::new(&kappa);
    let phi = (-kappa).exp();
    let q = 1.0 - phi * phi;
    // A Gaussian of a centre and width unrelated to either grid: its log
    // density is quadratic, so the log-domain interpolant of degree 14 carries
    // it exactly. What remains is the inner rule applied to `exp` of a
    // quadratic of coefficient ≈ −0.18 in the Hermite variable, whose Taylor
    // remainder past degree 29 is below 1e−20: the prediction is the Gaussian
    // convolution to roundoff.
    let (mu0, sigma0) = (0.3, 0.7);
    let log_alpha: Vec<f64> = (0..from.size())
        .map(|i| gaussian(*from.coordinate(i, 0), mu0, sigma0 * sigma0).ln())
        .collect();
    let kernel =
        ForwardKernel::new(&gh, &SplitDensity::whole(&from, &log_alpha), &to, &[transition.clone()]);
    let predicted = kernel.log_predicted();
    let tau2 = phi * phi * sigma0 * sigma0 + q;
    let rows: Vec<Vec<f64>> = kernel.rows().flat_map(|rows| by_target(&rows.transfer(), rows.targets.len())).collect();
    for (j, transfer) in rows.iter().enumerate() {
        let z = *to.coordinate(j, 0);
        let exact = gaussian(z, phi * mu0, tau2).ln();
        assert!(
            (predicted[j] - exact).abs() < 1e-8,
            "node {j}: log predicted {} exact {exact}",
            predicted[j]
        );
        // The row's conditional expectation of z is the exact posterior mean
        // of the source given the target.
        let mean: f64 = (0..from.size())
            .map(|i| transfer[i] * from.coordinate(i, 0))
            .sum();
        let exact_mean = mu0 + phi * sigma0 * sigma0 * (z - phi * mu0) / tau2;
        assert!(
            (mean - exact_mean).abs() < 1e-8,
            "node {j}: conditional mean {mean} exact {exact_mean}"
        );
    }
    // The backward interpolation reproduces a constant at every inner point
    // and a linear function wherever the inner point lies inside the hull.
    let transitions = [transition];
    let backward = BackwardKernel::new(&gh, &to, &transitions, None);
    let (inner, _) = gh.normal_rule(q.sqrt() / to.factor[0]);
    let zero = backward.around(&LogFactor::zero(&0.0));
    let read = |start: &[f64], values: &[f64]| -> Vec<f64> {
        let starts = [start.to_vec()];
        let weights = backward.terms(&starts, &zero, &vec![0.0; to.size()]);
        backward.terms(&starts, &zero, values).iter().zip(weights).map(|(term, weight)| term - weight).collect()
    };
    let ones = vec![1.0; to.size()];
    for i in 0..from.size() {
        let at_inner = read(&from.state(i), &ones);
        assert_eq!(at_inner.len(), inner.len());
        for v in at_inner {
            assert!((v - 1.0).abs() < 1e-9, "constant at inner point {i}: {v}");
        }
    }
    let linear: Vec<f64> = (0..to.size())
        .map(|j| 0.5 + 0.3 * to.coordinate(j, 0))
        .collect();
    let spread = (2.0 * q).sqrt();
    let hull = gh.nodes[gh.order - 1] * std::f64::consts::SQRT_2 * to.factor[0];
    for i in 0..from.size() {
        let at_inner = read(&from.state(i), &linear);
        for (l, &x) in inner.iter().enumerate() {
            let zeta = phi * from.coordinate(i, 0) + spread * x;
            if (zeta - to.centre[0]).abs() < hull {
                let exact = 0.5 + 0.3 * zeta;
                let got = at_inner[l];
                assert!(
                    (got - exact).abs() < 1e-9,
                    "linear at ({i}, {l}): {got} vs {exact}"
                );
            }
        }
    }
}

/// Two correlated atoms, one of which does not move: the prediction and the source's
/// conditional mean are those of the bivariate normal law.
#[test]
fn forward_kernel_is_exact_on_a_correlated_gaussian_with_a_static_atom() {
    let gh = GaussHermite::new(21).expect("rule");
    let transitions = [AtomTransition::new(&0.35), AtomTransition::new(&0.0)];
    let from = Arc::new(
        Grid::standard(&gh, axis_order(&[0.35, 0.0]), &0.0).at(&gh, vec![0.1, -0.1], &[0.55, -0.15, -0.15, 0.45]),
    );
    assert_eq!(from.atoms, [1, 0], "the static atom's axis comes first");
    let (mean, cov) = ([0.3, -0.2], [0.5, -0.2, -0.2, 0.4]);
    let phi = [transitions[0].phi, transitions[1].phi];
    let q = transitions[0].innovation;
    let next = [phi[0] * phi[0] * cov[0] + q, phi[0] * cov[1], phi[0] * cov[2], cov[3]];
    let to = from.at(&gh, vec![phi[0] * mean[0], mean[1]], &next);
    // `ln N(z; m, v)` and `v⁻¹ (z − m)` in two dimensions.
    let solve = |z: [f64; 2], m: [f64; 2], v: [f64; 4]| {
        let (det, d) = (v[0] * v[3] - v[1] * v[2], [z[0] - m[0], z[1] - m[1]]);
        [(v[3] * d[0] - v[1] * d[1]) / det, (v[0] * d[1] - v[2] * d[0]) / det]
    };
    let log_normal = |z: [f64; 2], m: [f64; 2], v: [f64; 4]| {
        let s = solve(z, m, v);
        let square = s[0] * (z[0] - m[0]) + s[1] * (z[1] - m[1]);
        -0.5 * square - 0.5 * (v[0] * v[3] - v[1] * v[2]).ln() - (2.0 * std::f64::consts::PI).ln()
    };
    let point = |grid: &Grid<f64>, i: usize| [*grid.coordinate(i, 0), *grid.coordinate(i, 1)];
    let log_alpha: Vec<f64> = (0..from.size()).map(|i| log_normal(point(&from, i), mean, cov)).collect();
    let kernel = ForwardKernel::new(&gh, &SplitDensity::whole(&from, &log_alpha), &to, &transitions);
    let predicted = kernel.log_predicted();
    let targets = kernel.rows().flat_map(|rows| {
        let batch = rows.targets.len();
        let transfer = by_target(&rows.transfer(), batch);
        rows.targets.zip(transfer)
    });
    for (j, transfer) in targets {
        let target = point(&to, j);
        let next_mean = [phi[0] * mean[0], mean[1]];
        let exact = log_normal(target, next_mean, next);
        assert!((predicted[j] - exact).abs() < 1e-8, "node {j}: {} against {exact}", predicted[j]);
        let s = solve(target, next_mean, next);
        for k in 0..2 {
            let exact = mean[k] + cov[2 * k] * phi[0] * s[0] + cov[2 * k + 1] * phi[1] * s[1];
            let carried: f64 = transfer.iter().enumerate().map(|(i, t)| t * from.coordinate(i, k)).sum();
            assert!((carried - exact).abs() < 1e-8, "node {j}, atom {k}: {carried} against {exact}");
        }
    }
}

#[test]
fn single_node_marginal_matches_numerical_integration() {
    let gh = GaussHermite::new(41).expect("rule");
    let nodes = subject(&[1.0], &[0.8], &[vec![2.0]]);
    let eta0 = [0.3];
    let loadings = [0.9];
    let rates = [1.0];
    let inputs = SubjectInputs {
        log_noise: &[],
        nodes: &nodes,
        eta0: &eta0,
        loadings: &loadings,
        rates: &rates,
        time_scale: 1.0,
        gh: &gh,
        continuation_gap: 0.0,
        log_normaliser: None,
    };
    let out = subject_marginal(&inputs, Evaluation::Value).expect("marginal");
    // ∫ exp(y η − w e^η) N(z) dz with η = η0 − ½a² + a z, on a fine grid.
    let mut integral = 0.0;
    let steps = 200_000;
    let (lo, hi) = (-9.0, 9.0);
    let dz = (hi - lo) / steps as f64;
    for i in 0..=steps {
        let z = lo + i as f64 * dz;
        let eta = eta0[0] - 0.5 * loadings[0] * loadings[0] + loadings[0] * z;
        let weight = if i == 0 || i == steps { 0.5 } else { 1.0 };
        integral += weight * dz * (2.0 * eta - 0.8 * eta.exp()).exp() * gaussian(z, 0.0, 1.0);
    }
    assert!(
        (out.loglik - integral.ln()).abs() < 1e-8,
        "filter {} vs quadrature {}",
        out.loglik,
        integral.ln()
    );
}

#[test]
fn two_node_marginal_matches_brute_force_double_integral() {
    let gh = GaussHermite::new(25).expect("rule");
    let nodes = subject(&[0.0, 0.7], &[0.5, 0.6], &[vec![1.0], vec![0.0]]);
    let eta0 = [-0.2, 0.4];
    let loadings = [1.1];
    let rates = [1.2];
    let inputs = SubjectInputs {
        log_noise: &[],
        nodes: &nodes,
        eta0: &eta0,
        loadings: &loadings,
        rates: &rates,
        time_scale: 1.0,
        gh: &gh,
        continuation_gap: 0.0,
        log_normaliser: None,
    };
    let out = subject_marginal(&inputs, Evaluation::Value).expect("marginal");
    let phi = (-(1.2_f64 * 0.7)).exp();
    let q = 1.0 - phi * phi;
    let steps = 1200;
    let (lo, hi) = (-7.0, 7.0);
    let dz = (hi - lo) / steps as f64;
    let mut integral = 0.0;
    for i in 0..=steps {
        let z1 = lo + i as f64 * dz;
        let w1 = if i == 0 || i == steps { 0.5 } else { 1.0 };
        let shift = -0.5 * loadings[0] * loadings[0];
        let eta1 = eta0[0] + shift + loadings[0] * z1;
        let l1 = (eta1 - 0.5 * eta1.exp()).exp() * gaussian(z1, 0.0, 1.0);
        let mut inner = 0.0;
        for j in 0..=steps {
            let z2 = lo + j as f64 * dz;
            let w2 = if j == 0 || j == steps { 0.5 } else { 1.0 };
            let eta2 = eta0[1] + shift + loadings[0] * z2;
            inner += w2 * dz * (-0.6 * eta2.exp()).exp() * gaussian(z2, phi * z1, q);
        }
        integral += w1 * dz * l1 * inner;
    }
    assert!(
        (out.loglik - integral.ln()).abs() < 1e-6,
        "filter {} vs brute force {}",
        out.loglik,
        integral.ln()
    );
}

#[test]
fn zero_loadings_reduce_to_the_poisson_likelihood() {
    let gh = GaussHermite::new(21).expect("rule");
    let nodes = subject(
        &[0.0, 0.5, 1.5],
        &[0.4, 0.0, 0.7],
        &[vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 2.0]],
    );
    let eta0 = [0.1, -0.3, 0.5, 0.2, -0.1, 0.4];
    let loadings = [0.0, 0.0, 0.0, 0.0];
    let rates = [1.0, 1.35];
    let inputs = SubjectInputs {
        log_noise: &[],
        nodes: &nodes,
        eta0: &eta0,
        loadings: &loadings,
        rates: &rates,
        time_scale: 1.0,
        gh: &gh,
        continuation_gap: 0.0,
        log_normaliser: None,
    };
    let out = node_derivatives(&inputs).expect("marginal");
    let mut expected = 0.0;
    for n in 0..3 {
        for d in 0..2 {
            let eta = eta0[n * 2 + d];
            expected += nodes.counts[[n, d]] * eta - nodes.exposures[[n, d]] * eta.exp();
        }
    }
    assert!((out.loglik - expected).abs() < 1e-12);
    for n in 0..3 {
        for d in 0..2 {
            let eta = eta0[n * 2 + d];
            let score = nodes.counts[[n, d]] - nodes.exposures[[n, d]] * eta.exp();
            // The smoothed marginal drops tail mass below the density noise
            // floor (1e-11 of the peak), which is the agreement limit here.
            assert!(
                (out.scores[n * 2 + d] - score).abs() < 1e-9,
                "posterior score {} vs score {score}",
                out.scores[n * 2 + d]
            );
        }
    }
    // With zero loadings the rates are unidentified, and the marginal does not move
    // with them.
    for k in 0..2 {
        let moving: Vec<OneSeed> = (0..2).map(|l| Rows::seed(rates[l], [f64::from(l == k)])).collect();
        let slope = subject_marginal(
            &SubjectInputs {
                nodes: &nodes,
                eta0: &eta0.map(|eta| Rows::seed(eta, [0.0])),
                loadings: &loadings.map(|loading| Rows::seed(loading, [0.0])),
                rates: &moving,
                time_scale: 1.0,
                gh: &gh,
                continuation_gap: 0.0,
                log_normaliser: None,
                log_noise: &[],
            },
            Evaluation::Value,
        )
        .expect("marginal")
        .loglik
        .rows[0];
        assert!(slope.abs() < 1e-8, "slope {slope} in rate {k}");
    }
}

/// Four nodes and two marks with two loadings each and two rates: the subject,
/// and its node log-intensities mark by mark, its loadings and its rates in one
/// vector.
fn finite_difference_subject() -> (SubjectNodes, Vec<f64>) {
    let nodes = subject(
        &[0.0, 0.4, 1.1, 1.6],
        &[0.3, 0.0, 0.5, 0.2],
        &[
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 0.0],
        ],
    );
    let eta0 = [0.2, 0.4, -0.3, 0.1, -0.1, 0.0, 0.5, 0.2];
    let loadings = [0.8, -0.4, 0.3, 0.6];
    let rates = [0.82, 1.65];
    (nodes, [&eta0[..], &loadings, &rates].concat())
}

/// A subject's marginal with its derivatives in the node log-intensities
/// themselves, mark by mark, then the loadings and the log noise scales, at the
/// default quadrature tolerance, the accuracy a fit certifies its grid to.
fn node_derivatives<S: Jet>(inputs: &SubjectInputs<'_, S>) -> Result<SubjectOutput<S>, super::cohort::EventHistoryError> {
    let identity = Array2::eye(inputs.nodes.len());
    let coefficients = Coefficients {
        designs: &vec![identity.view(); inputs.nodes.counts.ncols()],
        normaliser_slopes: None,
    };
    let tolerance = EventHistorySpec::new(Vec::new()).quadrature_tolerance;
    subject_marginal(inputs, Evaluation::Derivatives { tolerance, coefficients })
}

/// The entries of [`at_theta`]'s `theta` that [`node_derivatives`] are taken in: all of the
/// `width` but the rates of the `atoms`.
fn without_rates(nodes: &SubjectNodes, atoms: usize, width: usize) -> Vec<usize> {
    let rates = 2 * (nodes.len() + atoms)..2 * (nodes.len() + atoms) + atoms;
    (0..width).filter(|q| !rates.contains(q)).collect()
}

/// `read` of the inputs of a two-mark subject on `atoms` atoms at `theta`: the node
/// log-intensities mark by mark, the loadings, the rates and the log noise scales;
/// `measured` names the marks with a noise scale.
fn at_theta<S: Jet, R>(
    nodes: &SubjectNodes,
    gh: &GaussHermite,
    theta: &[S],
    atoms: usize,
    measured: &[usize],
    read: impl FnOnce(&SubjectInputs<'_, S>) -> R,
) -> R {
    let n = nodes.len();
    let eta0: Vec<S> = (0..2 * n).map(|at| theta[(at % 2) * n + at / 2].clone()).collect();
    let (loadings, rest) = theta[2 * n..].split_at(2 * atoms);
    let (rates, log_noise) = rest.split_at(atoms);
    let log_noise: Vec<(usize, S)> = measured.iter().copied().zip(log_noise.iter().cloned()).collect();
    read(&SubjectInputs {
        nodes,
        eta0: &eta0,
        loadings,
        rates,
        time_scale: 1.0,
        gh,
        continuation_gap: 0.0,
        log_normaliser: None,
        log_noise: &log_noise,
    })
}

/// [`node_derivatives`] of a two-mark, two-atom subject at `theta`.
fn evaluate_at<S: Jet>(nodes: &SubjectNodes, gh: &GaussHermite, theta: &[S]) -> SubjectOutput<S> {
    at_theta(nodes, gh, theta, 2, &[], node_derivatives).expect("marginal")
}

/// The log marginal of [`at_theta`]'s subject with its own slope in every one of the `P`
/// entries of `theta`, as a fit takes its gradient.
fn slopes_at<const P: usize>(
    nodes: &SubjectNodes, gh: &GaussHermite, theta: &[f64], atoms: usize, measured: &[usize],
) -> Rows<f64, P> {
    assert_eq!(theta.len(), P);
    let jets: Vec<Rows<f64, P>> = theta
        .iter()
        .enumerate()
        .map(|(q, x)| Rows::seed(*x, std::array::from_fn(|k| f64::from(k == q))))
        .collect();
    let value = |inputs: &SubjectInputs<'_, Rows<f64, P>>| subject_marginal(inputs, Evaluation::Value).expect("marginal");
    at_theta(nodes, gh, &jets, atoms, measured, value).loglik
}

/// Where the derivatives at `theta` disagree with central differences: the marginal's
/// own slopes and the smoother's posterior scores of the nodes with those of the value,
/// to `tolerance`; Louis' Hessian with those of the slopes, to 1e-3. Louis' Hessian
/// interpolates the smoother residual with a cubic spline, and that interpolation error
/// is what separates the two.
fn derivative_mismatches<const P: usize>(
    nodes: &SubjectNodes, gh: &GaussHermite, theta: &[f64], atoms: usize, measured: &[usize], tolerance: f64,
) -> Vec<String> {
    let slopes = |theta: &[f64]| slopes_at::<P>(nodes, gh, theta, atoms, measured);
    let base = at_theta(nodes, gh, theta, atoms, measured, node_derivatives).expect("marginal");
    let (n, own, read) = (nodes.len(), slopes(theta), without_rates(nodes, atoms, P));
    let mut mismatches = Vec::new();
    let mut compare = |what: String, value: f64, difference: f64, tolerance: f64| {
        let relative = (value - difference).abs() / (1.0 + difference.abs());
        if !(relative < tolerance) {
            mismatches.push(format!("{what} is {value}, its central difference {difference}: {relative:e} apart"));
        }
    };
    let h = 1e-4;
    for i in 0..P {
        let moved = |step: f64| {
            let mut theta = theta.to_vec();
            theta[i] += step;
            slopes(&theta)
        };
        let (plus, minus) = (moved(h), moved(-h));
        let difference = (plus.base - minus.base) / (2.0 * h);
        compare(format!("slope {i}"), own.rows[i], difference, tolerance);
        if i < 2 * n && !measured.contains(&(i / n)) {
            compare(format!("posterior score {i}"), base.scores[(i % n) * 2 + i / n], difference, tolerance);
        }
        let Some(row) = read.iter().position(|&q| q == i) else { continue };
        for (column, &j) in read.iter().enumerate() {
            let difference = (plus.rows[j] - minus.rows[j]) / (2.0 * h);
            let [entry, mirrored] = [(row, column), (column, row)].map(|(a, b)| base.hessian[a * read.len() + b]);
            compare(format!("Hessian entry {i}, {j}"), entry, difference, 1e-3);
            compare(format!("Hessian entry {j}, {i}"), mirrored, entry, 1e-9);
        }
    }
    mismatches
}

#[test]
fn gradient_and_hessian_match_central_differences() {
    // At order 17 this subject's value is within 1e-9 of order 31's, so 15 points leave
    // the limits room.
    let gh = GaussHermite::new(15).expect("rule");
    let (nodes, theta) = finite_difference_subject();
    assert_eq!(derivative_mismatches::<14>(&nodes, &gh, &theta, 2, &[], 1e-6), Vec::<String>::new());
}

#[test]
fn directional_duals_match_finite_differences_of_the_hessian() {
    let gh = GaussHermite::new(21).expect("rule");
    let (nodes, theta) = finite_difference_subject();
    let p = theta.len();
    let u: Vec<f64> = (0..p)
        .map(|i| 0.3 * ((i as f64) * 0.7).sin() + 0.1)
        .collect();
    let v: Vec<f64> = (0..p)
        .map(|i| 0.2 * ((i as f64) * 1.3).cos() - 0.05)
        .collect();
    let jets: Vec<TwoSeed> =
        (0..p).map(|q| TwoSeed::seeded(theta[q], u[q], v[q])).collect();
    let two = evaluate_at(&nodes, &gh, &jets);
    let h = 1e-4;
    let shifted = |s: f64, dir: &[f64]| -> Vec<f64> {
        theta
            .iter()
            .zip(dir.iter())
            .map(|(x, d)| x + s * d)
            .collect()
    };
    let plus_u = evaluate_at(&nodes, &gh, &shifted(h, &u));
    let minus_u = evaluate_at(&nodes, &gh, &shifted(-h, &u));
    for idx in 0..two.hessian.len() {
        let fd = (plus_u.hessian[idx] - minus_u.hessian[idx]) / (2.0 * h);
        let dual = two.hessian[idx].eps();
        assert!(
            (dual - fd).abs() < 2e-5 * (1.0 + fd.abs()),
            "D H[u] at {idx}: dual {dual} vs finite difference {fd}"
        );
    }
    // Mixed second derivative: difference of the u-directional derivative along v.
    let one_at = |theta: &[f64]| -> Vec<OneSeed> {
        let jets: Vec<OneSeed> = (0..p).map(|q| OneSeed::seeded(theta[q], u[q], 0.0)).collect();
        evaluate_at(&nodes, &gh, &jets).hessian
    };
    let plus_v = one_at(&shifted(h, &v));
    let minus_v = one_at(&shifted(-h, &v));
    for idx in 0..two.hessian.len() {
        let fd = (plus_v[idx].eps() - minus_v[idx].eps()) / (2.0 * h);
        let dual = two.hessian[idx].eps_del();
        assert!(
            (dual - fd).abs() < 5e-5 * (1.0 + fd.abs()),
            "D²H[u,v] at {idx}: dual {dual} vs finite difference {fd}"
        );
    }
}

#[test]
fn node_expansion_integrates_exposure_and_places_events() {
    let mut cohort = EventHistoryCohort {
        mark_names: vec!["a".to_string(), "b".to_string(), "c".to_string()],
        mark_kinds: vec![MarkKind::Recurrent, MarkKind::Once, MarkKind::Terminal],
        covariate_names: vec!["x".to_string()],
        covariate_levels: vec![Vec::new()],
        covariates: array![[1.0], [2.0], [3.0]],
        subjects: vec![SubjectHistory {
            readings: Vec::new(),
            id: "s".to_string(),
            entry: 1.0,
            exit: 4.0,
            events: vec![
                Event { time: 2.5, mark: 1 },
                Event { time: 2.5, mark: 0 },
                Event { time: 4.0, mark: 2 },
            ],
            segments: vec![
                CovariateSegment { start: 0.0, row: 0 },
                // A covariate change at the instant of the event: the event
                // node sees the left limit, the quadrature after it the new row.
                CovariateSegment { start: 2.5, row: 2 },
                CovariateSegment { start: 3.0, row: 1 },
            ],
        }],
    };
    cohort.validate().expect("valid");
    let nodes = expand_nodes(&cohort, 5, 0).expect("nodes");
    let s = &nodes.subjects[0];
    let total_weight: f64 = s.weights.iter().sum();
    assert!((total_weight - 3.0).abs() < 1e-12, "weight {total_weight}");
    // Recurrent and terminal marks are at risk throughout; the once-only
    // mark leaves the risk set after 2.5.
    let exposure = |d: usize| -> f64 { s.exposures.column(d).sum() };
    assert!((exposure(0) - 3.0).abs() < 1e-12);
    assert!((exposure(2) - 3.0).abs() < 1e-12);
    assert!(
        (exposure(1) - 1.5).abs() < 1e-12,
        "once-only exposure {}",
        exposure(1)
    );
    let event_node = s.times.iter().position(|&t| t == 2.5).expect("event node");
    assert_eq!(s.counts[[event_node, 0]], 1.0);
    assert_eq!(s.counts[[event_node, 1]], 1.0);
    assert_eq!(s.weights[event_node], 0.0);
    assert_eq!(
        s.covariate_rows[event_node], 0,
        "an event node takes the left limit"
    );
    let terminal_node = s.len() - 1;
    assert_eq!(s.times[terminal_node], 4.0);
    assert_eq!(s.counts[[terminal_node, 2]], 1.0);
    assert!(s.gaps.iter().all(|&g| g > 0.0));
    for (n, &t) in s.times.iter().enumerate() {
        if n == event_node {
            continue;
        }
        let expected_row = if t >= 3.0 {
            1
        } else if t > 2.5 {
            2
        } else {
            0
        };
        assert_eq!(s.covariate_rows[n], expected_row, "node at {t}");
        assert_eq!(
            nodes.node_data[[n, 0]],
            cohort.covariates[[expected_row, 0]]
        );
        assert_eq!(nodes.node_data[[n, 1]], t);
    }
    // Every mesh cell is halved at refinement one: twice the quadrature
    // nodes, the same total weight, the same events.
    let refined = expand_nodes(&cohort, 5, 1).expect("refined nodes");
    let r = &refined.subjects[0];
    let quadrature_nodes = |s: &SubjectNodes| s.weights.iter().filter(|w| **w > 0.0).count();
    assert_eq!(quadrature_nodes(r), 2 * quadrature_nodes(s));
    assert!((r.weights.iter().sum::<f64>() - 3.0).abs() < 1e-12);
    assert_eq!(r.counts.sum(), s.counts.sum());
    // The design rows carry entry, exit, covariate changes and an
    // event-free quadrature. They are a function of the design alone: the
    // same subject with no events at all produces the identical rows, so no
    // data-adaptive basis can be shaped by where the events fell.
    let rows = design_rows(&cohort, 5).expect("design rows");
    let times: Vec<f64> = rows.column(1).to_vec();
    assert!(times.contains(&1.0) && times.contains(&4.0) && times.contains(&3.0));
    let interior = times
        .iter()
        .filter(|t| **t > 1.0 && **t < 4.0 && **t != 3.0 && **t != 2.5)
        .count();
    assert_eq!(interior, 15, "three event-free cells of five nodes");
    let mut event_free = cohort.clone();
    event_free.subjects[0].events.clear();
    event_free.subjects[0].exit = 4.0;
    event_free.validate().expect("valid without events");
    let without = design_rows(&event_free, 5).expect("design rows");
    assert_eq!(rows, without, "an event time must not enter a basis");
}

#[test]
fn validation_rejects_ill_formed_cohorts() {
    let base = || EventHistoryCohort {
        mark_names: vec!["relapse".to_string(), "death".to_string()],
        mark_kinds: vec![MarkKind::Recurrent, MarkKind::Terminal],
        covariate_names: vec!["x".to_string(), "arm".to_string()],
        covariate_levels: vec![
            Vec::new(),
            vec!["control".to_string(), "treated".to_string()],
        ],
        covariates: array![[0.3, 0.0], [-0.1, 1.0]],
        subjects: vec![SubjectHistory {
            readings: Vec::new(),
            id: "a".to_string(),
            entry: 0.0,
            exit: 5.0,
            events: vec![Event { time: 2.0, mark: 0 }],
            segments: vec![CovariateSegment { start: 0.0, row: 0 }],
        }],
    };
    let mut ok = base();
    ok.validate().expect("the base cohort is valid");
    let expect_error = |mutate: &dyn Fn(&mut EventHistoryCohort), needle: &str| {
        // Each mutation starts from the same valid cohort.
        let mut cohort = base();
        mutate(&mut cohort);
        let error = cohort
            .validate()
            .err()
            .unwrap_or_else(|| panic!("expected an error containing {needle:?}"));
        assert!(
            error.to_string().contains(needle),
            "{error} lacks {needle:?}"
        );
    };
    expect_error(
        &|c: &mut EventHistoryCohort| {
            let first = c.subjects[0].clone();
            c.subjects.push(first);
        },
        "duplicate subject identifier",
    );
    expect_error(
        &|c: &mut EventHistoryCohort| {
            c.subjects[0]
                .segments
                .push(CovariateSegment { start: 0.0, row: 1 })
        },
        "two covariate segments starting at",
    );
    expect_error(
        &|c: &mut EventHistoryCohort| {
            c.subjects[0]
                .segments
                .push(CovariateSegment { start: 7.0, row: 1 })
        },
        "outside (entry, exit)",
    );
    expect_error(
        &|c: &mut EventHistoryCohort| c.subjects[0].events.push(Event { time: 3.0, mark: 1 }),
        "must end follow-up",
    );
    // One mark firing twice is caught as that mark's own rule; two DIFFERENT
    // terminal marks each firing once is the case the follow-up rule catches.
    expect_error(
        &|c: &mut EventHistoryCohort| {
            c.subjects[0].events.push(Event { time: 3.0, mark: 1 });
            c.subjects[0].events.push(Event { time: 5.0, mark: 1 });
        },
        "can fire at most once",
    );
    expect_error(
        &|c: &mut EventHistoryCohort| {
            c.mark_kinds[0] = MarkKind::Terminal;
            c.subjects[0].events.push(Event { time: 3.0, mark: 1 });
        },
        "terminal events",
    );
    expect_error(
        &|c: &mut EventHistoryCohort| {
            c.mark_kinds[0] = MarkKind::Once;
            c.subjects[0].events.push(Event { time: 3.0, mark: 0 });
        },
        "can fire at most once",
    );
    expect_error(
        &|c: &mut EventHistoryCohort| c.covariates[[0, 1]] = 2.0,
        "categorical covariate",
    );
    expect_error(
        &|c: &mut EventHistoryCohort| c.covariates[[0, 1]] = 0.5,
        "categorical covariate",
    );
    expect_error(
        &|c: &mut EventHistoryCohort| c.mark_names[1] = "relapse".to_string(),
        "duplicate mark name",
    );
    expect_error(
        &|c: &mut EventHistoryCohort| c.mark_kinds.truncate(1),
        "mark kinds",
    );
    // A terminal event at exit is valid.
    let mut terminal = base();
    terminal.subjects[0]
        .events
        .push(Event { time: 5.0, mark: 1 });
    terminal
        .validate()
        .expect("a terminal event at exit ends follow-up");
    assert!(
        terminal.subjects[0]
            .terminal_event(&terminal.mark_kinds)
            .is_some()
    );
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
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Simulate a marked cohort whose log-intensity of mark `d` is
/// `intercept_d + slope · x + Σ_k loading_{dk} · z_k(t)` with `z_k`
/// independent unit-variance Ornstein–Uhlenbeck atoms of the given rates,
/// sampled exactly at the steps of a fine grid and held constant between
/// them. Conditional on the path, each step's events are Poisson with the
/// step's exact integrated intensity, placed uniformly in the step: no
/// thinning bound is needed, so nothing is approximate beyond the
/// piecewise-constant path itself, whose error vanishes with the step. A
/// terminal mark ends follow-up at its event; a once-only mark leaves the
/// risk set after its event. The simulated paths are returned beside the
/// cohort, one `steps × atoms` matrix per subject, so a fit's latent state
/// can be judged against what generated the events.
fn simulate_latent_cohort(
    subjects: usize,
    follow_up: f64,
    intercepts: &[f64],
    slope: f64,
    loadings: &Array2<f64>,
    rates: &[f64],
    kinds: &[MarkKind],
    seed: u64,
) -> (EventHistoryCohort, Vec<Array2<f64>>) {
    let marks = intercepts.len();
    let atoms = rates.len();
    assert_eq!(loadings.dim(), (marks, atoms));
    let mut rng = Rng(seed);
    let steps = 400;
    let dt = follow_up / steps as f64;
    let phis: Vec<f64> = rates.iter().map(|rate| (-rate * dt).exp()).collect();
    let innovations: Vec<f64> = phis.iter().map(|phi| (1.0 - phi * phi).sqrt()).collect();
    let mut covariates = Array2::<f64>::zeros((subjects, 1));
    let mut histories = Vec::with_capacity(subjects);
    let mut paths = Vec::with_capacity(subjects);
    for s in 0..subjects {
        let x = rng.normal();
        covariates[[s, 0]] = x;
        let mut z: Vec<f64> = (0..atoms).map(|_| rng.normal()).collect();
        let mut path = Array2::<f64>::zeros((steps, atoms));
        let mut events: Vec<Event> = Vec::new();
        let mut exit = follow_up;
        let mut at_risk = vec![true; marks];
        'steps: for step in 0..steps {
            let left = step as f64 * dt;
            for k in 0..atoms {
                path[[step, k]] = z[k];
            }
            let mut step_events: Vec<Event> = Vec::new();
            for d in 0..marks {
                if !at_risk[d] {
                    continue;
                }
                let latent: f64 = (0..atoms).map(|k| loadings[[d, k]] * z[k]).sum();
                let mean = (intercepts[d] + slope * x + latent).exp() * dt;
                // Poisson(mean) by inversion of its cumulative sum.
                let threshold = rng.uniform();
                let mut count = 0usize;
                let mut term = (-mean).exp();
                let mut cumulative = term;
                while threshold > cumulative && count < 1000 {
                    count += 1;
                    term *= mean / count as f64;
                    cumulative += term;
                }
                for _ in 0..count {
                    step_events.push(Event {
                        time: left + dt * rng.uniform(),
                        mark: d,
                    });
                }
            }
            step_events.sort_by(|a, b| a.time.total_cmp(&b.time));
            for event in step_events {
                if !at_risk[event.mark] {
                    continue;
                }
                let (kind, time) = (kinds[event.mark], event.time);
                at_risk[event.mark] = kind == MarkKind::Recurrent;
                events.push(event);
                if kind == MarkKind::Terminal {
                    exit = time;
                    break 'steps;
                }
            }
            for k in 0..atoms {
                z[k] = phis[k] * z[k] + innovations[k] * rng.normal();
            }
        }
        // Distinct event times: a tie at the step resolution is resolved by
        // the sort, and an event at exactly zero is impossible.
        events.retain(|e| e.time > 0.0 && e.time <= exit);
        histories.push(SubjectHistory {
            readings: Vec::new(),
            id: format!("s{s}"),
            entry: 0.0,
            exit,
            events,
            segments: vec![CovariateSegment { start: 0.0, row: s }],
        });
        paths.push(path);
    }
    let cohort = EventHistoryCohort {
        mark_names: (0..marks).map(|d| format!("mark{d}")).collect(),
        mark_kinds: kinds.to_vec(),
        covariate_names: vec!["x".to_string()],
        covariate_levels: vec![Vec::new()],
        covariates,
        subjects: histories,
    };
    (cohort, paths)
}

/// The single-atom case of [`simulate_latent_cohort`].
fn simulate_marked_cohort(
    subjects: usize,
    follow_up: f64,
    intercepts: &[f64],
    slope: f64,
    loadings: &[f64],
    rate: f64,
    kinds: &[MarkKind],
    seed: u64,
) -> EventHistoryCohort {
    let column = Array2::from_shape_vec((loadings.len(), 1), loadings.to_vec()).expect("column");
    simulate_latent_cohort(
        subjects,
        follow_up,
        intercepts,
        slope,
        &column,
        &[rate],
        kinds,
        seed,
    )
    .0
}

/// The single recurrent mark case of [`simulate_marked_cohort`].
fn simulate_cohort(
    subjects: usize,
    follow_up: f64,
    intercept: f64,
    slope: f64,
    loading: f64,
    rate: f64,
    seed: u64,
) -> EventHistoryCohort {
    let mut cohort = simulate_marked_cohort(
        subjects,
        follow_up,
        &[intercept],
        slope,
        &[loading],
        rate,
        &[MarkKind::Recurrent],
        seed,
    );
    cohort.mark_names = vec!["event".to_string()];
    cohort
}

fn linear_spec() -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![LinearTermSpec {
            name: "x".to_string(),
            feature_cols: vec![0],
            double_penalty: false,
            coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
            coefficient_min: None,
            coefficient_max: None,
            frozen_function_mass: None,
        }],
        random_effect_terms: Vec::new(),
        smooth_terms: Vec::new(),
        level: Default::default(),
    }
}

/// The information behind Jeffreys' prior and every derivative of it the engine
/// reads, each against central differences of the one before.
#[test]
fn the_information_behind_jeffreys_prior_matches_its_derivatives() {
    use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix};
    use gam_problem::ParameterBlockSpec;
    use gam_problem::custom_family::CustomFamily;
    let mut cohort = simulate_cohort(6, 3.0, -0.5, 0.4, 0.8, 0.5, 11);
    cohort.validate().expect("valid");
    let nodes = Arc::new(expand_nodes(&cohort, 3, 0).expect("nodes"));
    let design = Array2::from_shape_fn((nodes.total_nodes, 2), |(row, j)| {
        if j == 0 { 1.0 } else { nodes.node_data[[row, 0]] }
    });
    let tolerance = EventHistorySpec::new(Vec::new()).quadrature_tolerance;
    let family = EventHistoryFamily::new(
        nodes, vec![Arc::new(design.clone())], 0, 3, cohort.time_scale(), Vec::new(), tolerance,
    )
    .expect("family");
    let specs = [ParameterBlockSpec {
        name: "mark".to_string(),
        design: DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(design.clone()))),
        offset: Array1::zeros(design.nrows()),
        gauge_priority: 150,
        ..ParameterBlockSpec::defaults()
    }];
    let states = |beta: &Array1<f64>| vec![ParameterBlockState { beta: beta.clone(), eta: design.dot(beta) }];
    let read = |matrix: Result<Option<Array2<f64>>, String>| matrix.expect("evaluated").expect("supplied");
    let beta = array![-0.4, 0.3];
    let (u, v) = (array![0.7, -0.2], array![-0.1, 0.9]);
    let weight = array![[1.0, 0.3], [0.3, -2.0]];
    let axes = [array![1.0, 0.0], array![0.0, 1.0]];
    let check = |what: &str, exact: &Array2<f64>, of: &dyn Fn(&Array1<f64>) -> Array2<f64>, along: &Array1<f64>| {
        let h = 1e-4;
        let difference = (of(&(&beta + &(along * h))) - of(&(&beta - &(along * h)))) / (2.0 * h);
        let largest = |matrix: &Array2<f64>| matrix.iter().fold(0.0_f64, |most, x| most.max(x.abs()));
        let gap = largest(&(exact - &difference));
        assert!(gap < 1e-6 * largest(exact), "{what}: {exact} against {difference}");
    };

    let information = |at: &Array1<f64>| read(family.joint_jeffreys_information_with_specs(&states(at), &specs));
    let first = |at: &Array1<f64>| {
        read(family.joint_jeffreys_information_directional_derivative_with_specs(&states(at), &specs, &u))
    };
    let second = |at: &Array1<f64>, a: &Array1<f64>, b: &Array1<f64>| {
        read(family.joint_jeffreys_information_second_directional_derivative_with_specs(&states(at), &specs, a, b))
    };
    check("first", &first(&beta), &information, &u);
    check("second", &second(&beta, &u, &v), &first, &v);
    let third = family.jeffreys_third_information_derivative().expect("supplied");
    let third = third.third_directional_all_axes(&states(&beta), &specs, &u, &v).expect("evaluated").expect("supplied");
    for (matrix, axis) in third.iter().zip(&axes) {
        check("third", matrix, &|at| second(at, &u, &v), axis);
    }

    let trace = |at: &Array1<f64>| {
        read(family.joint_jeffreys_information_contracted_trace_hessian_with_specs(&states(at), &specs, &weight))
    };
    let contracted = Array2::from_shape_fn((2, 2), |(a, b)| (&weight * &second(&beta, &axes[a], &axes[b])).sum());
    let largest_gap = (&trace(&beta) - &contracted).iter().fold(0.0_f64, |most, x| most.max(x.abs()));
    assert!(largest_gap < 1e-12 * trace(&beta).sum().abs(), "{} against {contracted}", trace(&beta));
    let third = family.jeffreys_third_information_derivative().expect("supplied");
    let completion = family.jeffreys_completion_outer_derivatives().expect("supplied");
    let along = |at: &Array1<f64>| {
        read(third.contracted_trace_hessian_directional(&states(at), &specs, &weight, &u))
    };
    check("trace, first", &along(&beta), &trace, &u);
    let twice = read(completion.contracted_trace_hessian_second_directional(&states(&beta), &specs, &weight, &u, &v));
    check("trace, second", &twice, &along, &v);
}

#[test]
fn family_joint_hessian_matches_finite_differences_of_its_gradient() {
    let mut cohort = simulate_cohort(6, 3.0, -0.5, 0.4, 0.8, 0.5, 11);
    cohort.validate().expect("valid");
    let nodes = Arc::new(expand_nodes(&cohort, 3, 0).expect("nodes"));
    let total = nodes.total_nodes;
    let mut design = Array2::<f64>::zeros((total, 2));
    for row in 0..total {
        design[[row, 0]] = 1.0;
        design[[row, 1]] = nodes.node_data[[row, 0]];
    }
    let family = EventHistoryFamily::new(
        Arc::clone(&nodes),
        vec![Arc::new(design.clone())],
        1,
        31,
        cohort.time_scale(),
        vec![None],
        EventHistorySpec::new(Vec::new()).quadrature_tolerance,
    )
    .expect("family");
    let beta = array![-0.4, 0.3];
    let latent = array![0.5, 0.8];
    let states = |beta: &Array1<f64>, latent: &Array1<f64>| {
        vec![
            ParameterBlockState {
                beta: beta.clone(),
                eta: design.dot(beta),
            },
            ParameterBlockState {
                beta: latent.clone(),
                eta: Array1::zeros(total),
            },
        ]
    };
    let base = family
        .joint_evaluation(&states(&beta, &latent))
        .expect("joint");
    let p = beta.len() + latent.len();
    let h = 1e-4;
    for i in 0..p {
        let mut plus_beta = beta.clone();
        let mut plus_latent = latent.clone();
        let mut minus_beta = beta.clone();
        let mut minus_latent = latent.clone();
        if i < beta.len() {
            plus_beta[i] += h;
            minus_beta[i] -= h;
        } else {
            plus_latent[i - beta.len()] += h;
            minus_latent[i - beta.len()] -= h;
        }
        let plus = family
            .joint_evaluation(&states(&plus_beta, &plus_latent))
            .expect("joint");
        let minus = family
            .joint_evaluation(&states(&minus_beta, &minus_latent))
            .expect("joint");
        let fd = (plus.log_likelihood - minus.log_likelihood) / (2.0 * h);
        assert!(
            (base.gradient[i] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
            "gradient[{i}] {} vs {fd}",
            base.gradient[i]
        );
        for j in 0..p {
            let fd_h = -(plus.gradient[j] - minus.gradient[j]) / (2.0 * h);
            // Spline-interpolated smoother residual: agreement to its
            // interpolation error, not to roundoff.
            assert!(
                (base.hessian[[i, j]] - fd_h).abs() < 1e-3 * (1.0 + fd_h.abs()),
                "hessian[{i},{j}] {} vs {fd_h}",
                base.hessian[[i, j]]
            );
        }
    }
    // Directional derivative of the negative Hessian against finite differences.
    let u = array![0.2, -0.1, 0.3, 0.15];
    let du = family
        .directional_hessian(&states(&beta, &latent), &u)
        .expect("directional");
    let plus = family
        .joint_evaluation(&states(
            &(beta.clone() + &u.slice(ndarray::s![0..2]).to_owned().mapv(|x| x * h)),
            &(latent.clone() + &u.slice(ndarray::s![2..4]).to_owned().mapv(|x| x * h)),
        ))
        .expect("joint");
    let minus = family
        .joint_evaluation(&states(
            &(beta.clone() - &u.slice(ndarray::s![0..2]).to_owned().mapv(|x| x * h)),
            &(latent.clone() - &u.slice(ndarray::s![2..4]).to_owned().mapv(|x| x * h)),
        ))
        .expect("joint");
    for i in 0..p {
        for j in 0..p {
            let fd = (plus.hessian[[i, j]] - minus.hessian[[i, j]]) / (2.0 * h);
            assert!(
                (du[[i, j]] - fd).abs() < 2e-5 * (1.0 + fd.abs()),
                "D H[u][{i},{j}] {} vs {fd}",
                du[[i, j]]
            );
        }
    }
}

#[test]
fn fit_recovers_the_covariate_effect_and_a_positive_shared_risk_loading() {
    install_diagnostic_logger();
    let started = std::time::Instant::now();
    let mut cohort = simulate_cohort(80, 6.0, -0.8, 0.5, 1.0, 0.4, 7);
    let mut spec = EventHistorySpec::new(vec![linear_spec()]);
    spec.gauss_hermite_order = 11;
    let fit = fit_event_history(&mut cohort, &spec).expect("fit");
    let predictor = predictor_of(&fit, &cohort);
    assert_rank_stop_explained(&fit);
    let beta = fit.mark_coefficients(0);
    println!(
        "[fit] {:.1}s outer_iterations={} gh_order={} beta={:?} loading={} rate={} log_lambda={:?}",
        started.elapsed().as_secs_f64(),
        fit.fit.outer_iterations,
        fit.quadrature.gauss_hermite_order,
        beta.to_vec(),
        fit.loadings[[0, 0]],
        fit.rates[0],
        fit.atom_log_lambdas
    );
    assert_eq!(beta.len(), 2, "intercept and slope");
    assert!(
        (beta[1] - 0.5).abs() < 0.25,
        "slope {} should recover 0.5 within its sampling error",
        beta[1]
    );
    // The simulated intensity `exp(β₀ + β₁x + a z)` averages over the
    // stationary `z` to `exp(β₀ + ½a² + β₁x)`, and the fitted `η⁰` is
    // parameterised as that average, so the intercept estimates the
    // population log-rate `−0.8 + ½·1² = −0.3`, not the conditional `−0.8`.
    let population_log_rate = -0.8 + 0.5;
    assert!(
        (beta[0] - population_log_rate).abs() < 0.25,
        "intercept {} should be the population log-rate {population_log_rate}",
        beta[0]
    );
    emit(&format!(
        "[fit] rank={} evidence={:?} path={:?}",
        fit.rank(),
        fit.atom_evidence(),
        fit.rank_path
    ));
    assert!(
        fit.rank() >= 1,
        "a shared dynamic risk was simulated but the evidence grew no atom"
    );
    assert!(
        fit.atom_evidence()[0] > 0.0,
        "an accepted atom carries positive evidence"
    );
    // The reported evidence is read from the exact profile along the
    // direction, so it cannot exceed the realised log-likelihood gain of the
    // fitted candidate (which re-optimises everything the profile held), and
    // it is closer to that gain than the score's second-order statistic.
    let step = &fit.rank_path[0];
    assert!(
        step.evidence_gain <= step.log_likelihood_gain + 1e-9,
        "evidence {} exceeds the realised gain {}",
        step.evidence_gain,
        step.log_likelihood_gain
    );
    assert!(
        (step.evidence_gain - step.log_likelihood_gain).abs()
            < (step.standardised_gain - step.log_likelihood_gain).abs(),
        "evidence {} is further from the realised gain {} than the standardised gain {}",
        step.evidence_gain,
        step.log_likelihood_gain,
        step.standardised_gain
    );
    // The canonical gauge signs the loading positive; the reported covariance
    // is the posterior mean, the mode squared plus the loading's posterior
    // spread, and its eigenvalue carries a finite uncertainty.
    let loading = fit.loadings[[0, 0]];
    assert!(
        loading > 0.4,
        "a shared dynamic risk was simulated but the fitted loading is {loading}"
    );
    assert!(fit.covariance[[0, 0]] >= loading * loading);
    assert!((fit.eigenvalues[0] - fit.covariance[[0, 0]]).abs() < 1e-12);
    assert!(fit.eigenvalue_sd[0].is_finite() && fit.eigenvalue_sd[0] > 0.0);
    assert!((fit.effective_rank - 1.0).abs() < 1e-12);
    assert!(fit.atom_log_lambdas[0].is_finite());
    emit(&format!(
        "[fit] covariance={} eigenvalue_sd={} prior log-precision={}",
        fit.covariance[[0, 0]],
        fit.eigenvalue_sd[0],
        fit.atom_log_lambdas[0]
    ));
    // A fit object only exists from a converged optimisation; its certificate
    // gradient, when reported, is finite.
    assert!(fit.fit.outer_gradient_norm.is_none_or(|g| g.is_finite()));
    assert!(fit.rates[0] > 0.0 && fit.rates[0].is_finite());
    // The certificate: the fitted coefficients are stationary under a
    // doubling of the Gauss-Hermite order and a halving of the mesh, to the
    // stated fraction of their posterior standard deviation.
    // The certificate: at the fitted smoothing parameters, doubling the
    // Gauss-Hermite order and halving the mesh each move the coefficients by
    // less than the tolerance, in posterior standard deviations.
    assert!(fit.quadrature.gauss_hermite.coefficient_shift <= spec.quadrature_tolerance);
    assert!(fit.quadrature.mesh.coefficient_shift <= spec.quadrature_tolerance);
    assert_eq!(
        fit.quadrature.gauss_hermite.candidate,
        2 * fit.quadrature.gauss_hermite_order - 1
    );
    assert_eq!(
        fit.quadrature.mesh.candidate,
        fit.quadrature.mesh_refinement + 1
    );
    // Forecast: probabilities and expected counts are coherent.
    let request = ForecastRequest {
        covariates: cohort.covariates.view(),
        history: &cohort.subjects[0],
        horizons: &[6.5, 7.0, 8.0],
        future: &[],
        stratum: 0,
    };
    let f = predictor.forecast(&request).expect("forecast");
    assert!(
        f.survival.iter().all(|&s| (0.0..=1.0).contains(&s)),
        "survival left [0, 1]: {:?}",
        f.survival
    );
    assert!(
        (f.survival[0] - 1.0).abs() < 1e-12,
        "no terminal marks: survival stays one"
    );
    assert!(f.expected_counts[[0, 0]] <= f.expected_counts[[1, 0]]);
    assert!(f.expected_counts[[1, 0]] <= f.expected_counts[[2, 0]]);
    assert!(f.expected_counts[[2, 0]] > 0.0);
    // Predictive PIT: uniform up to sampling error on the training cohort.
    let mut spells = Vec::new();
    for subject in &cohort.subjects {
        let pits = predictor.predictive_pit(cohort.covariates.view(), subject, 0).expect("pit");
        // A recurrent mark never ends follow-up, so every subject's last
        // spell is the censored tail after its last event.
        let tail = pits.last().expect("a subject has at least its tail spell");
        assert!(!tail.observed, "the tail spell is censored at the exit");
        assert_eq!(tail.time, subject.exit);
        assert!(tail.marks.is_empty());
        assert_eq!(
            pits.iter().filter(|p| p.observed).count(),
            subject.events.len()
        );
        for spell in pits.iter().filter(|p| p.observed) {
            assert_eq!(spell.marks, vec![0]);
            assert!((spell.mark_probabilities[0] - 1.0).abs() < 1e-12);
        }
        spells.extend(pits);
    }
    assert!(spells.iter().all(|s| (0.0..=1.0).contains(&s.pit)));
    // Under the model the PITs are independent uniforms (the Rosenblatt
    // transform of the event times) with the tails censored; the fitted
    // parameters make this a sanity band around the Kolmogorov 95%
    // quantile, not a formal test.
    let distance = pit_uniform_distance(&spells).expect("spells");
    let n = spells.iter().filter(|s| s.observed).count() as f64;
    assert!(
        distance < 1.63 / n.sqrt() + 0.05,
        "PIT distance {distance} over {n} events exceeds the uniform band"
    );
}

/// Write one line to stdout from test support code that is not itself a
/// `#[test]` function.
fn emit(line: &str) {
    use std::io::Write;
    let mut stdout = std::io::stdout().lock();
    if stdout.write_all(line.as_bytes()).is_ok() && stdout.write_all(b"\n").is_ok() {
        return;
    }
}

#[test]
fn formula_right_hand_side_resolves_against_the_node_columns() {
    let mut cohort = simulate_cohort(4, 3.0, -0.5, 0.4, 0.0, 0.5, 5);
    cohort.validate().expect("valid");
    let rows = design_rows(&cohort, 3).expect("rows");
    let mut notes = FitNotes::default();
    let spec = super::formula::covariate_spec_from_formula(
        "x + s(time)",
        rows.view(),
        &cohort,
        &mut notes,
    )
    .expect("spec");
    assert_eq!(spec.linear_terms.len(), 1);
    assert_eq!(spec.linear_terms[0].feature_cols, [0]);
    assert_eq!(spec.smooth_terms.len(), 1);
    assert!(
        notes.advisories.is_empty(),
        "a formula the data supports as written is built as written: {notes:?}"
    );
    let error = super::formula::covariate_spec_from_formula(
        "nope",
        rows.view(),
        &cohort,
        &mut FitNotes::default(),
    )
    .err()
    .expect("unknown column must fail");
    assert!(error.to_string().contains("nope"), "{error}");
}

/// The log-intensity's solver reads no inequality, so such a term was fitted free.
#[test]
fn a_constrained_term_is_refused() {
    let mut cohort = simulate_cohort(4, 3.0, -0.5, 0.4, 0.0, 0.5, 5);
    cohort.validate().expect("valid");
    let rows = design_rows(&cohort, 3).expect("rows");
    for term in ["nonnegative(x)", "bounded(x, min=0, max=1)", "s(time, shape=convex)"] {
        let mut notes = FitNotes::default();
        let error =
            super::formula::covariate_spec_from_formula(term, rows.view(), &cohort, &mut notes)
                .err()
                .unwrap_or_else(|| panic!("{term} was accepted without its constraint"));
        assert!(error.to_string().contains("does not support constrained terms"), "{error}");
    }
}

/// A formula the term builder cannot build as written — here a cubic
/// regression smooth asking for k=10 on a covariate with five distinct values,
/// which caps it to k=5 — reaches the fit's notes (#4002), and with one
/// formula per mark the note names the mark it belongs to.
#[test]
fn a_basis_built_differently_from_its_formula_is_recorded_per_mark_4002() {
    let mut cohort = competing_risks_cohort(7);
    cohort.validate().expect("valid");
    let mut rows = design_rows(&cohort, 3).expect("rows");
    for (i, mut row) in rows.rows_mut().into_iter().enumerate() {
        row[0] = (i % 5) as f64;
    }
    let formula = r#"s(x, bs="cr", k=10)"#;

    let mut notes = FitNotes::default();
    super::formula::covariate_spec_from_formula(formula, rows.view(), &cohort, &mut notes)
        .expect("a capped basis still builds");
    assert_eq!(notes.advisories.len(), 1, "{notes:?}");
    assert!(
        notes.advisories[0].contains("cubic regression spline reduced from k=10 to k=5"),
        "{notes:?}"
    );

    let (_, shared) = super::family::covariate_specs_from_formulas(&cohort, &[formula], rows.view())
        .expect("one shared formula");
    assert_eq!(shared.advisories, notes.advisories, "one shared formula carries no mark label");

    let (specs, per_mark) =
        super::family::covariate_specs_from_formulas(&cohort, &[formula, "1", "x"], rows.view())
            .expect("one formula per mark");
    assert_eq!(specs.len(), 3);
    assert_eq!(per_mark.advisories.len(), 1, "only the first mark's formula degrades: {per_mark:?}");
    assert_eq!(
        per_mark.advisories[0],
        format!("mark {:?}: {}", cohort.mark_names[0], notes.advisories[0])
    );
}

#[test]
fn a_cohort_without_shared_risk_grows_no_atom() {
    install_diagnostic_logger();
    let mut cohort = simulate_cohort(80, 6.0, -0.8, 0.5, 0.0, 0.4, 3);
    let mut spec = EventHistorySpec::new(vec![linear_spec()]);
    spec.gauss_hermite_order = 11;
    let fit = fit_event_history(&mut cohort, &spec).expect("fit");
    assert!(fit.fit.outer_gradient_norm.is_none_or(|g| g.is_finite()));
    // Nothing was shared, so the evidence keeps the loading at zero: the
    // refusal is the prior's decision, made from the score without a fit.
    emit(&format!(
        "[null] rank={} path={:?}",
        fit.rank(),
        fit.rank_path
    ));
    assert_eq!(
        fit.rank(),
        0,
        "no shared risk was simulated but the evidence grew {} atoms",
        fit.rank()
    );
    assert!(fit.atom_evidence().is_empty());
    assert_eq!(
        fit.rank_path.len(),
        1,
        "one proposal was judged: {:?}",
        fit.rank_path
    );
    let step = &fit.rank_path[0];
    assert!(matches!(step.outcome, super::family::RankOutcome::Refused), "{step:?}");
    assert!(fit.covariance.iter().all(|c| *c == 0.0));
    assert_eq!(fit.effective_rank, 0.0);
    assert!(fit.loadings.is_empty() && fit.rates.is_empty());
}

/// The exact engine on the cohort that ran away under the Laplace engine
/// (#2808): four marks, three once-only diseases and death, a rank-two
/// latent covariance with loadings at most 0.9. The measured failure there
/// was a fitted `C(0)` diagonal of `[0.0013, 398, 0.0033, 0.15]` against a
/// simulated `[0.81, 0.61, 0.64, 0.09]`: one loading of about 20 carrying an
/// eigenvalue of 398. The exactly marginalised engine has no such corner —
/// with the population centring an event node's `−y a²/2` cancels the
/// `exp(y² a²/2)` the stationary state returns — so its `C(0)` sits within
/// its own posterior uncertainty of the truth.
#[test]
fn a_multi_mark_rank_two_cohort_does_not_run_away() {
    install_diagnostic_logger();
    let truth = array![[0.9, 0.0], [0.6, 0.5], [0.0, 0.8], [0.3, 0.0]];
    let (mut cohort, _) = simulate_latent_cohort(
        150,
        4.0,
        &[-1.2, -1.5, -1.3, -2.2],
        0.3,
        &truth,
        &[0.3, 1.5],
        &[
            MarkKind::Once,
            MarkKind::Once,
            MarkKind::Once,
            MarkKind::Terminal,
        ],
        61,
    );
    let mut spec = EventHistorySpec::new(vec![linear_spec()]);
    spec.gauss_hermite_order = 9;
    let started = std::time::Instant::now();
    let fit = fit_event_history(&mut cohort, &spec).expect("fit");
    let truth_covariance = truth.dot(&truth.t());
    // A GEMM Gram over the `rank` loading columns.
    let (truth_eigenvalues, _) = super::covariance::eigenmodes(
        &truth_covariance,
        gam_linalg::roundoff::SymmetricAssembly::PsdAccumulation {
            depth: truth.ncols(),
        },
    )
    .expect("eigen");
    emit(&format!(
        "[four] {:.1}s rank={} path={:?}",
        started.elapsed().as_secs_f64(),
        fit.rank(),
        fit.rank_path
    ));
    emit(&format!(
        "[four] covariance diagonal fitted={:?} truth={:?}; eigenvalues fitted={:?} sd={:?} truth={:?}; effective rank {:.3}",
        fit.covariance.diag().to_vec(),
        truth_covariance.diag().to_vec(),
        fit.eigenvalues.to_vec(),
        fit.eigenvalue_sd.to_vec(),
        truth_eigenvalues.to_vec(),
        fit.effective_rank
    ));
    assert!(
        fit.rank() >= 1,
        "a rank-two latent covariance was simulated but no atom was grown"
    );
    // No runaway: every fitted eigenvalue lies within three posterior
    // standard deviations of a truth eigenvalue's magnitude, and the top one
    // resolves the simulated leading direction within that band.
    for j in 0..4 {
        let band = 3.0 * fit.eigenvalue_sd[j];
        assert!(
            fit.eigenvalues[j] <= truth_eigenvalues[0] + band,
            "eigenvalue {j} = {} exceeds the largest simulated one {} by more than {band}",
            fit.eigenvalues[j],
            truth_eigenvalues[0]
        );
    }
    assert!(
        (fit.eigenvalues[0] - truth_eigenvalues[0]).abs() <= 3.0 * fit.eigenvalue_sd[0],
        "top eigenvalue {} vs simulated {} with sd {}",
        fit.eigenvalues[0],
        truth_eigenvalues[0],
        fit.eigenvalue_sd[0]
    );
    for (d, (fitted, simulated)) in fit
        .covariance
        .diag()
        .iter()
        .zip(truth_covariance.diag().iter())
        .enumerate()
    {
        assert!(
            *fitted < 4.0 * simulated.max(0.25),
            "mark {d}: fitted latent variance {fitted} ran away from the simulated {simulated}"
        );
    }
    // #2627: the rank is decided, and every free rate fitted, on a mesh that
    // resolves them. On the coarsest mesh this cohort's likelihood has no
    // interior rate maximum, and a rate fitted there runs to the band's fast
    // wall, where the likelihood is flat, and follows the mesh.
    let marks = 4;
    let (order, refinement) = (fit.quadrature.gauss_hermite_order, fit.quadrature.mesh_refinement);
    assert!(refinement >= 1, "the rank was decided on the coarsest mesh");
    let mark_width: usize = fit.fit.block_states[..marks].iter().map(|s| s.beta.len()).sum();
    let band = fit.family.rate_band();
    // Every gauge-free quantity of a fit with its posterior sd: the mark
    // coefficients, the eigenvalues of `C(0)` the rank carries and the free
    // rates in order.
    let quantities = |model: &EventHistoryFit| -> Vec<(String, f64, f64)> {
        let covariance = model.fit.beta_covariance().expect("posterior covariance");
        let coefficients = model.fit.block_states[..marks].iter().flat_map(|s| s.beta.iter());
        let mut out: Vec<(String, f64, f64)> = coefficients
            .enumerate()
            .map(|(q, &beta)| (format!("mark coefficient {q}"), beta, covariance[[q, q]].sqrt()))
            .collect();
        for j in 0..model.rank() {
            out.push((format!("eigenvalue {j} of C(0)"), model.eigenvalues[j], model.eigenvalue_sd[j]));
        }
        let first = marks * model.rank();
        let free = model.family.rate_held().into_iter().filter(|held| !held).count();
        let mut rates: Vec<(f64, f64)> = (first..first + free)
            .map(|slot| {
                let u = model.fit.block_states[marks].beta[slot];
                let rate = super::family::rate_from_chart(band, &OneSeed::seed(u, [1.0]));
                let q = mark_width + slot;
                (rate.base, rate.rows[0].abs() * covariance[[q, q]].sqrt())
            })
            .collect();
        rates.sort_by(|a, b| a.0.total_cmp(&b.0));
        out.extend(rates.into_iter().enumerate().map(|(i, (rate, sd))| (format!("free rate {i}"), rate, sd)));
        out
    };
    // Moving a free rate to the fast wall costs likelihood. At the defect the
    // two likelihoods agreed to 1e-10.
    let latent_width = fit.fit.block_states[marks].beta.len();
    for slot in marks * fit.rank()..latent_width {
        let mut wall = fit.fit.block_states.clone();
        wall[marks].beta[slot] = super::family::rate_chart(band, band.1);
        let at_wall = fit.family.log_likelihood(&wall).expect("likelihood at the wall");
        let at_mode = fit.family.log_likelihood(&fit.fit.block_states).expect("likelihood at the mode");
        assert!(
            at_mode - at_wall > 1e-6,
            "latent slot {slot}: the likelihood {at_mode} at the fitted rate is not above {at_wall} at the fast wall"
        );
    }
    // The certificate puts the fit within 0.05 posterior sd of the next mesh.
    // A mesh two halvings finer moves nothing by more than twice that.
    let mesh = refinement + 2;
    assert!(mesh <= cohort.mesh_refinement_ceiling(), "no mesh two rungs above {refinement}");
    let start = RankStart::of(&fit, None);
    let finer =
        super::family::fit_at_rank(&cohort, &spec, fit.rank(), Some(&start), Some((order, mesh)), None, mesh, 2)
            .expect("the certified model refitted on the finer mesh");
    let (certified, finer) = (quantities(&fit), quantities(&finer));
    assert_eq!(certified.len(), finer.len(), "the refit carries a different set of free rates");
    for ((name, value, sd), (_, refitted, _)) in certified.iter().zip(&finer) {
        assert!(
            (value - refitted).abs() <= 0.1 * sd,
            "{name} is {value} (sd {sd}) at mesh refinement {refinement} and {refitted} at {mesh}"
        );
    }
}

/// The smoothed latent state is the posterior of the simulated path: its
/// mean tracks the path the events were generated from, and its variance
/// is the prior's narrowed by the history.
#[test]
fn the_smoothed_latent_state_tracks_the_simulated_path() {
    install_diagnostic_logger();
    let (mut cohort, paths) = simulate_latent_cohort(
        80,
        6.0,
        &[-0.8],
        0.5,
        &array![[1.0]],
        &[0.4],
        &[MarkKind::Recurrent],
        7,
    );
    let mut spec = EventHistorySpec::new(vec![linear_spec()]);
    spec.gauss_hermite_order = 11;
    let fit = fit_event_history(&mut cohort, &spec).expect("fit");
    let predictor = predictor_of(&fit, &cohort);
    assert_rank_stop_explained(&fit);
    assert!(
        fit.rank() >= 1,
        "the shared risk was not grown: {:?}",
        fit.rank_path
    );
    let dt = 6.0 / 400.0;
    let (mut sum_xy, mut sum_xx, mut sum_yy, mut sum_x, mut sum_y, mut count) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (subject, path) in cohort.subjects.iter().zip(paths.iter()) {
        let state = predictor.latent_state(cohort.covariates.view(), subject, 0).expect("latent state");
        assert_eq!(state.mean.nrows(), state.times.len());
        assert_eq!(state.covariance.len(), state.times.len());
        for (n, &t) in state.times.iter().enumerate() {
            let step = ((t / dt).floor() as usize).min(path.nrows() - 1);
            let truth = path[[step, 0]];
            let mean = state.mean[[n, 0]];
            let variance = state.covariance[n][[0, 0]];
            assert!(
                variance > 0.0 && variance <= 1.0 + 1e-9,
                "the smoothed variance {variance} must lie in (0, 1]: the prior narrowed by the history"
            );
            sum_xy += mean * truth;
            sum_xx += mean * mean;
            sum_yy += truth * truth;
            sum_x += mean;
            sum_y += truth;
            count += 1.0;
        }
    }
    let covariance = sum_xy / count - (sum_x / count) * (sum_y / count);
    let correlation = covariance
        / ((sum_xx / count - (sum_x / count).powi(2)) * (sum_yy / count - (sum_y / count).powi(2)))
            .sqrt();
    emit(&format!(
        "[state] correlation of the smoothed mean with the simulated path over {count} nodes: {correlation:.3}"
    ));
    assert!(
        correlation > 0.5,
        "the smoothed latent mean should track the simulated path; correlation {correlation}"
    );
}

/// Solve `A x = b` for a small dense system by Gaussian elimination.
fn solve_small(a: &Array2<f64>, b: &Array1<f64>) -> Array1<f64> {
    let n = b.len();
    let mut m = a.clone();
    let mut r = b.clone();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| m[[i, col]].abs().total_cmp(&m[[j, col]].abs()))
            .expect("row");
        if pivot != col {
            for k in 0..n {
                let t = m[[col, k]];
                m[[col, k]] = m[[pivot, k]];
                m[[pivot, k]] = t;
            }
            let t = r[col];
            r[col] = r[pivot];
            r[pivot] = t;
        }
        for i in (col + 1)..n {
            let f = m[[i, col]] / m[[col, col]];
            for k in col..n {
                m[[i, k]] -= f * m[[col, k]];
            }
            r[i] -= f * r[col];
        }
    }
    let mut x = Array1::<f64>::zeros(n);
    for i in (0..n).rev() {
        let mut acc = r[i];
        for k in (i + 1)..n {
            acc -= m[[i, k]] * x[k];
        }
        x[i] = acc / m[[i, i]];
    }
    x
}

#[test]
fn newton_direction_decreases_the_penalised_objective_at_the_start() {
    let mut cohort = simulate_cohort(80, 6.0, -0.8, 0.5, 0.0, 0.4, 3);
    cohort.validate().expect("valid");
    let nodes = Arc::new(expand_nodes(&cohort, 9, 0).expect("nodes"));
    let total = nodes.total_nodes;
    let mut design = Array2::<f64>::zeros((total, 2));
    for row in 0..total {
        design[[row, 0]] = 1.0;
        design[[row, 1]] = nodes.node_data[[row, 0]];
    }
    let family = EventHistoryFamily::new(
        Arc::clone(&nodes),
        vec![Arc::new(design.clone())],
        1,
        11,
        cohort.time_scale(),
        vec![None],
        EventHistorySpec::new(Vec::new()).quadrature_tolerance,
    )
    .expect("family");
    let states = |beta: &Array1<f64>, latent: &Array1<f64>| {
        vec![
            ParameterBlockState {
                beta: beta.clone(),
                eta: design.dot(beta),
            },
            ParameterBlockState {
                beta: latent.clone(),
                eta: Array1::zeros(total),
            },
        ]
    };
    // Ridge on the atom's loading at λ = 1; the rate is a structural
    // coordinate with no penalty, and its domain is `ν > 0`.
    let penalty = |latent: &Array1<f64>| 0.5 * latent[0] * latent[0];
    let objective = |beta: &Array1<f64>, latent: &Array1<f64>| -> f64 {
        -family.log_likelihood(&states(beta, latent)).expect("value") + penalty(latent)
    };
    let beta0 = array![0.0, 0.0];
    let latent0 = array![0.0, 1.0];
    let joint = family
        .joint_evaluation(&states(&beta0, &latent0))
        .expect("joint");
    let value_only = family
        .log_likelihood(&states(&beta0, &latent0))
        .expect("value");
    assert_eq!(
        joint.log_likelihood, value_only,
        "value-only and derivative paths must agree bitwise"
    );
    let p = 4;
    for i in 0..p {
        let h_fd = 1e-6;
        let mut plus = Array1::<f64>::zeros(p);
        plus[i] = h_fd;
        let (bp, lp) = (
            &beta0 + &plus.slice(ndarray::s![0..2]),
            &latent0 + &plus.slice(ndarray::s![2..4]),
        );
        let (bm, lm) = (
            &beta0 - &plus.slice(ndarray::s![0..2]),
            &latent0 - &plus.slice(ndarray::s![2..4]),
        );
        let fd = (objective(&bp, &lp) - objective(&bm, &lm)) / (2.0 * h_fd);
        let analytic = -joint.gradient[i] + if i == 2 { latent0[0] } else { 0.0 };
        emit(&format!(
            "coefficient {i}: analytic {analytic} vs finite difference {fd}"
        ));
    }
    let mut h = joint.hessian.clone();
    let mut g = -joint.gradient.clone();
    h[[2, 2]] += 1.0;
    g[2] += latent0[0];
    let direction = solve_small(&h, &g.mapv(|v| -v));
    let base = objective(&beta0, &latent0);
    let mut decreased = false;
    for &t in &[1.0, 0.5, 0.25, 0.125, 0.0625] {
        let beta = &beta0
            + &direction
                .slice(ndarray::s![0..2])
                .to_owned()
                .mapv(|v| v * t);
        let latent = &latent0
            + &direction
                .slice(ndarray::s![2..4])
                .to_owned()
                .mapv(|v| v * t);
        let trial = objective(&beta, &latent);
        let predicted = t * g.dot(&direction) + 0.5 * t * t * direction.dot(&h.dot(&direction));
        println!(
            "t={t}: objective {base} -> {trial} (actual {:+e}, model {predicted:+e})",
            trial - base
        );
        if trial < base {
            decreased = true;
        }
    }
    assert!(
        decreased,
        "no step along the Newton direction decreases the objective"
    );
    // The gradient must be the derivative of the value along the direction.
    let h_fd = 1e-5;
    let beta = &beta0
        + &direction
            .slice(ndarray::s![0..2])
            .to_owned()
            .mapv(|v| v * h_fd);
    let latent = &latent0
        + &direction
            .slice(ndarray::s![2..4])
            .to_owned()
            .mapv(|v| v * h_fd);
    let beta_m = &beta0
        - &direction
            .slice(ndarray::s![0..2])
            .to_owned()
            .mapv(|v| v * h_fd);
    let latent_m = &latent0
        - &direction
            .slice(ndarray::s![2..4])
            .to_owned()
            .mapv(|v| v * h_fd);
    let fd = (objective(&beta, &latent) - objective(&beta_m, &latent_m)) / (2.0 * h_fd);
    let analytic = g.dot(&direction);
    println!("directional derivative: analytic {analytic} vs finite difference {fd}");
    assert!(
        (fd - analytic).abs() < 1e-4 * (1.0 + analytic.abs()),
        "directional derivative {analytic} vs finite difference {fd}"
    );
}

#[test]
fn lagrange_basis_keeps_its_derivative_within_roundoff_of_a_node() {
    // A point on, or within roundoff of, a node must carry the same dL_i/dx
    // as a point a hair away, where nothing is singular.
    let gh = GaussHermite::new(9).expect("rule");
    for hit in 0..gh.order {
        let x = gh.nodes[hit];
        let step = 1e-6;
        let plus = gh.lagrange_basis(&[x + step], 0);
        let minus = gh.lagrange_basis(&[x - step], 0);
        for offset in [0.0, 1e-17, -1e-17, 1e-13] {
            let on = gh.lagrange_basis(&[x + offset], 1);
            for i in 0..gh.order {
                let fd_first = (plus[i] - minus[i]) / (2.0 * step);
                let expected_value = if i == hit { 1.0 } else { 0.0 } + fd_first * offset;
                assert!(
                    (on[i] - expected_value).abs() < 1e-12 + 1e-6 * offset.abs(),
                    "node {hit} basis {i} at offset {offset}: value {} vs {expected_value}",
                    on[i]
                );
                assert!(
                    (on[gh.order + i] - fd_first).abs() < 1e-6 * (1.0 + fd_first.abs()),
                    "node {hit} basis {i} at offset {offset}: derivative {} vs finite difference {fd_first}",
                    on[gh.order + i]
                );
            }
        }
    }
    // Partition of unity and exact reproduction of x^m for m below the order.
    let x = 0.371;
    let basis = gh.lagrange_basis(&[x], 0);
    for m in 0..gh.order {
        let reproduced: f64 = basis
            .iter()
            .zip(gh.nodes.iter())
            .map(|(l, node)| l * node.powi(m as i32))
            .sum();
        let exact = x.powi(m as i32);
        assert!(
            (reproduced - exact).abs() < 1e-11 * (1.0 + exact.abs()),
            "x^{m}: {reproduced} vs {exact}"
        );
    }
}

#[test]
fn transition_preserves_a_small_correlation() {
    for k in [40.0_f64, 100.0, 700.0] {
        let transition = AtomTransition::new(&OneSeed::seeded(k, 1.0, 0.0));
        let expected_phi = (-k).exp();
        assert_eq!(transition.phi.value(), expected_phi);
        assert_eq!(transition.phi.eps(), -expected_phi);
    }
}

#[test]
fn effective_rank_is_invariant_to_extreme_covariance_units() {
    let covariance = array![[2.0, 1.0], [1.0, 2.0]];
    // Eigenvalues 3 and 1 give (3+1)^2/(3^2+1^2) = 1.6.
    for scale in [1.0e-200, 1.0, 1.0e200] {
        let rank = super::covariance::effective_rank(&(&covariance * scale));
        assert!((rank - 1.6).abs() < 1.0e-14);
    }
    assert_eq!(super::covariance::effective_rank(&Array2::zeros((2, 2))), 0.0);
}

#[test]
fn transition_at_an_overflowed_rate_is_finite_with_zero_sensitivity() {
    // log-rate 800: exp overflows to infinity, φ is exactly zero, and every
    // derivative channel must be finite (zero), not ∞ · 0.
    let kappa = super::scalar::exp(&OneSeed::seeded(800.0, 1.0, 0.0)).scale(0.7);
    let transition = AtomTransition::new(&kappa);
    assert_eq!(transition.phi.value(), 0.0);
    assert_eq!(transition.innovation.value(), 1.0);
    for value in [&transition.phi, &transition.innovation] {
        assert_eq!(value.eps(), 0.0);
    }
}

/// The 80-subject loaded cohort the cost and diagnostic tests share.
fn loaded_cohort() -> EventHistoryCohort {
    let mut cohort = simulate_cohort(80, 6.0, -0.8, 0.5, 1.0, 0.4, 7);
    cohort.validate().expect("valid");
    cohort
}

/// Family on the loaded cohort at a Gauss-Hermite order, with the dense
/// linear design and zeroed block states.
fn loaded_family(
    cohort: &EventHistoryCohort,
    order: usize,
) -> (
    EventHistoryFamily,
    Arc<Array2<f64>>,
    Vec<ParameterBlockState>,
) {
    use gam_terms::smooth::build_term_collection_design;
    let nodes = Arc::new(expand_nodes(cohort, 9, 0).expect("nodes"));
    let design =
        build_term_collection_design(nodes.node_data.view(), &linear_spec()).expect("design");
    let dense = design
        .design
        .try_to_dense_arc("test design")
        .expect("dense");
    let family = EventHistoryFamily::new(
        Arc::clone(&nodes),
        vec![Arc::clone(&dense)],
        1,
        order,
        cohort.time_scale(),
        vec![None],
        EventHistorySpec::new(Vec::new()).quadrature_tolerance,
    )
    .expect("family");
    let states = vec![
        ParameterBlockState {
            beta: Array1::zeros(2),
            eta: Array1::zeros(nodes.total_nodes),
        },
        ParameterBlockState {
            beta: Array1::zeros(2),
            eta: Array1::zeros(nodes.total_nodes),
        },
    ];
    (family, dense, states)
}

/// The value, scores and Hessian of every subject of a loaded cohort are finite at a
/// high Gauss-Hermite order.
#[test]
fn the_louis_output_is_finite_for_every_subject_at_order_21() {
    let cohort = loaded_cohort();
    let (family, design, _) = loaded_family(&cohort, 21);
    let eta = design.dot(&array![-0.9485, 0.5452]);
    for (s, nodes) in family.nodes().subjects.iter().enumerate() {
        let eta0: Vec<f64> = (0..nodes.len()).map(|i| eta[nodes.first_row + i]).collect();
        let inputs = SubjectInputs {
            log_noise: &[],
            nodes,
            eta0: &eta0,
            loadings: &[1.2054],
            rates: &[1.0587_f64.exp()],
            time_scale: cohort.time_scale(),
            gh: family.gauss_hermite(),
            continuation_gap: 0.0,
            log_normaliser: None,
        };
        let out = node_derivatives(&inputs)
            .unwrap_or_else(|error| panic!("subject {s}: {error}"));
        assert!(
            out.loglik.is_finite() && out.scores.iter().chain(&out.hessian).all(|x| x.is_finite()),
            "subject {s} has a non-finite likelihood, score or Hessian"
        );
    }
}

#[test]
fn louis_hessian_converges_to_the_computed_curvature_as_the_quadrature_resolves() {
    // Louis' identity is the Hessian of the EXACT marginal; a finite
    // difference of the exact gradient is the Hessian of the COMPUTED one.
    // They are two approximations of the same curvature and differ by the
    // quadrature error, so the property that holds is convergence: raising
    // the Gauss-Hermite order must shrink the gap. Asserting a fixed
    // tolerance at one order instead would be asserting a number nobody
    // derived. The gradient itself is the exact derivative of the computed
    // value, so it agrees with its own finite difference to roundoff, and
    // step-size independence there is what rules out a ripple in the
    // objective.
    //
    // The state is where the fixed-λ inner solve lands on the loaded cohort:
    // the conditional intercept −0.9485 with loading 1.2054, which under the
    // population parameterisation is `−0.9485 + ½·1.2054²`.
    let cohort = loaded_cohort();
    let loading = 1.2054_f64;
    let beta = array![-0.9485 + 0.5 * loading * loading, 0.5452];
    let latent = array![loading, 1.0587_f64.exp()];
    let p = 4;
    let mut discrepancy_by_order = Vec::new();
    for order in [11usize, 21] {
        let (family, design_dense, base_states) = loaded_family(&cohort, order);
        let at = |beta: &Array1<f64>, latent: &Array1<f64>| -> Vec<ParameterBlockState> {
            let mut states = base_states.clone();
            states[0].beta = beta.clone();
            states[0].eta = design_dense.dot(beta);
            states[1].beta = latent.clone();
            states
        };
        let base = family.joint_evaluation(&at(&beta, &latent)).expect("joint");
        let mut full = Array1::<f64>::zeros(p);
        full.slice_mut(ndarray::s![0..2]).assign(&beta);
        full.slice_mut(ndarray::s![2..4]).assign(&latent);
        let split = |v: &Array1<f64>| -> (Array1<f64>, Array1<f64>) {
            (
                v.slice(ndarray::s![0..2]).to_owned(),
                v.slice(ndarray::s![2..4]).to_owned(),
            )
        };
        let mut worst = 0.0_f64;
        let mut worst_at = (0usize, 0usize);
        for h in [1e-3, 1e-5] {
            for i in 0..p {
                let mut plus = full.clone();
                plus[i] += h;
                let mut minus = full.clone();
                minus[i] -= h;
                let (bp, lp) = split(&plus);
                let (bm, lm) = split(&minus);
                let gp = family
                    .joint_evaluation(&at(&bp, &lp))
                    .expect("joint")
                    .gradient
                    .clone();
                let gm = family
                    .joint_evaluation(&at(&bm, &lm))
                    .expect("joint")
                    .gradient
                    .clone();
                let vp = family.log_likelihood(&at(&bp, &lp)).expect("value");
                let vm = family.log_likelihood(&at(&bm, &lm)).expect("value");
                let fd_gradient = (vp - vm) / (2.0 * h);
                let fd_row: Vec<String> = (0..p)
                    .map(|j| format!("{:.5e}", -(gp[j] - gm[j]) / (2.0 * h)))
                    .collect();
                let louis_row: Vec<String> = (0..p)
                    .map(|j| format!("{:.5e}", base.hessian[[i, j]]))
                    .collect();
                emit(&format!(
                    "[final G={order} h={h:.0e}] coefficient {i}: gradient exact {:.6e} fd {:.6e}; -hessian louis [{}] fd [{}]",
                    base.gradient[i],
                    fd_gradient,
                    louis_row.join(", "),
                    fd_row.join(", ")
                ));
                if h == 1e-5 {
                    // The exact gradient IS the derivative of the computed
                    // value, so it meets its own central difference at the
                    // step where truncation is negligible.
                    assert!(
                        (base.gradient[i] - fd_gradient).abs() < 1e-6 * (1.0 + fd_gradient.abs()),
                        "G={order}: gradient {i} exact {} vs finite difference {fd_gradient}",
                        base.gradient[i]
                    );
                    for j in 0..p {
                        let fd_h = -(gp[j] - gm[j]) / (2.0 * h);
                        let relative = (base.hessian[[i, j]] - fd_h).abs() / (1.0 + fd_h.abs());
                        if relative > worst {
                            worst = relative;
                            worst_at = (i, j);
                        }
                    }
                }
            }
        }
        emit(&format!(
            "[louis] G={order}: worst relative gap {worst:.4e} at entry {worst_at:?}"
        ));
        discrepancy_by_order.push(worst);
    }
    let (coarse, fine) = (discrepancy_by_order[0], discrepancy_by_order[1]);
    assert!(
        fine < 0.5 * coarse,
        "the gap between Louis' Hessian and the computed curvature must shrink with the quadrature: {coarse:.4e} at order 11, {fine:.4e} at order 21"
    );
    assert!(
        fine < 5e-2,
        "at order 21 the two curvatures should agree to a few percent; the worst entry differs by {fine:.4e}"
    );
}

/// The forward basis keeps value, slope and curvature where it leaves the hull and
/// where the end quadratic has taken over, one node gap further out, and it carries
/// every quadratic exactly on the whole way. Coefficient `k` of a twice
/// differentiable basis moves across a join by no more than `k + 1` times the next
/// coefficient on either side times the distance to it, plus its rounding.
#[test]
fn the_forward_basis_joins_its_end_quadratic_smoothly_4594() {
    for order in [3, 5, 9, 21] {
        let gh = GaussHermite::new(order).expect("rule");
        let (edge, inner) = (gh.nodes[order - 1], gh.nodes[order - 2]);
        for side in [-1.0, 1.0] {
            for join in [edge, 2.0 * edge - inner] {
                let near = 1e-7;
                let (below, above) = (
                    gh.forward_basis(&[side * (join - near)], 3),
                    gh.forward_basis(&[side * (join + near)], 3),
                );
                for at in 0..3 * order {
                    let (k, i, next) = (at / order, at % order, at + order);
                    let size = (0..4).map(|k| below[k * order + i].abs()).fold(1.0, f64::max);
                    let allowed = 1.01 * near * (k + 1) as f64 * (below[next].abs() + above[next].abs())
                        + 8.0 * f64::EPSILON * size;
                    assert!(
                        (below[at] - above[at]).abs() <= allowed,
                        "order {order}, side {side}, join {join}, coefficient {k} of node {i}: {} before and {} after",
                        below[at],
                        above[at]
                    );
                }
            }
            for share in [0.0, 0.3, 0.7, 1.0, 1.4] {
                let x = side * (edge + share * (edge - inner));
                let basis = gh.forward_basis(&[x], 0);
                let read: f64 = basis.iter().zip(&gh.nodes).map(|(b, node)| b * (1.0 - 2.0 * node + 0.5 * node * node)).sum();
                let exact = 1.0 - 2.0 * x + 0.5 * x * x;
                assert!((read - exact).abs() < 1e-8 * (1.0 + exact.abs()), "order {order} at {x}: {read} vs {exact}");
            }
        }
    }
}

/// A subject's log marginal has a continuous slope in the loading where an inner
/// point crosses the hull's edge (the first history) and where the interpolant meets
/// a bound (the second). Switched at once, those left steps of 1.2e-4 and 1.7e-4 in
/// these slopes, more than a fit's inner solve must reach. The values are
/// an independent implementation's of the same filter.
#[test]
fn a_subjects_marginal_has_no_step_in_its_slope_4594() {
    let times: Vec<f64> = (0..9).map(f64::from).collect();
    for (order, start, counts, exposures, expected) in [
        (5, 1.3, [1, 1, 1, 0, 0, 0, 0, 0, 1], [0.3, 4.0, 4.0, 0.3, 1.5, 4.0, 1.5, 1.5, 1.5], -12.005397658889366),
        (7, 2.0, [0, 1, 1, 0, 0, 0, 0, 0, 0], [0.3, 0.3, 0.3, 1.5, 4.0, 0.3, 0.3, 1.5, 1.5], -6.359451906365159),
    ] {
        let nodes = subject(&times, &exposures, &counts.map(|count| vec![f64::from(count)]));
        let gh = GaussHermite::new(order).expect("rule");
        let step = 2.5e-4;
        let values: Vec<f64> = (0..61)
            .map(|k| {
                let loading = start + step * f64::from(k);
                subject_marginal(
                    &SubjectInputs {
                        nodes: &nodes,
                        // The prior-mean centring taken back out.
                        eta0: &[0.2 + 0.5 * loading * loading; 9],
                        loadings: &[loading],
                        rates: &[-0.98_f64.ln()],
                        time_scale: 1.0,
                        gh: &gh,
                        continuation_gap: 0.0,
                        log_normaliser: None,
                        log_noise: &[],
                    },
                    Evaluation::Value,
                )
                .expect("marginal")
                .loglik
            })
            .collect();
        assert!((values[0] - expected).abs() < 1e-8, "order {order}: {} vs {expected}", values[0]);
        for (k, w) in values.windows(5).enumerate() {
            // A step `s` of the slope moves this by up to `2 s step`.
            let fourth = w[0] - 4.0 * w[1] + 6.0 * w[2] - 4.0 * w[3] + w[4];
            assert!(
                fourth.abs() / (2.0 * step) < 1e-6,
                "order {order}: a step of {:.1e} in the slope near loading {}",
                fourth.abs() / (2.0 * step),
                start + step * (k + 2) as f64
            );
        }
    }
}

#[test]
fn spline_basis_reproduces_cubics_with_a_bounded_operator_norm() {
    let gh = GaussHermite::new(21).expect("rule");
    let g = gh.order;
    // Exact on linear data, inside and beyond the hull.
    let linear: Vec<f64> = gh.nodes.iter().map(|x| 0.4 - 0.7 * x).collect();
    for &x in &[-9.0, -5.0, -1.3, 0.0, 0.27, 2.9, 5.6, 8.0] {
        let basis = gh.spline_basis(&[x], 0);
        let value: f64 = basis.iter().zip(linear.iter()).map(|(b, f)| b * f).sum();
        assert!(
            (value - (0.4 - 0.7 * x)).abs() < 1e-12,
            "linear at {x}: {value}"
        );
        let unity: f64 = basis.iter().sum();
        assert!(
            (unity - 1.0).abs() < 1e-12,
            "partition of unity at {x}: {unity}"
        );
    }
    // Exact on cubic data everywhere on the hull (not-a-knot).
    let cubic: Vec<f64> = gh
        .nodes
        .iter()
        .map(|x| 0.2 * x * x * x - x * x + 0.5 * x - 1.0)
        .collect();
    for step in 0..200 {
        let x = gh.nodes[0] + (gh.nodes[g - 1] - gh.nodes[0]) * step as f64 / 199.0;
        let value: f64 = gh
            .spline_basis(&[x], 0)
            .iter()
            .zip(cubic.iter())
            .map(|(b, f)| b * f)
            .sum();
        let exact = 0.2 * x * x * x - x * x + 0.5 * x - 1.0;
        assert!(
            (value - exact).abs() < 1e-9 * (1.0 + exact.abs()),
            "cubic at {x}: {value} vs {exact}"
        );
    }
    // The Taylor table is that of the same piecewise cubic: its terms give the
    // basis at a point of the same piece, inside and beyond the hull.
    let inside = [0, 7, 12, g - 2].map(|m| (0.5 * (gh.nodes[m] + gh.nodes[m + 1]), 0.2 * (gh.nodes[m + 1] - gh.nodes[m])));
    for (x, step) in inside.into_iter().chain([(-9.0, 0.5), (8.0, 0.5)]) {
        let (table, moved) = (gh.spline_basis(&[x], 4), gh.spline_basis(&[x + step], 0));
        for (j, exact) in moved.iter().enumerate() {
            let value: f64 = (0..5).map(|k| table[k * g + j] * step.powi(k as i32)).sum();
            assert!((value - exact).abs() < 1e-12, "basis {j} from {x} by {step}: {value} vs {exact}");
        }
    }
    // Interpolates the nodal values exactly.
    let data: Vec<f64> = gh
        .nodes
        .iter()
        .map(|x| (-(x * x) / 3.0).exp() * (1.0 + x))
        .collect();
    for j in 0..g {
        let basis = gh.spline_basis(&[gh.nodes[j]], 0);
        let value: f64 = basis.iter().zip(data.iter()).map(|(b, f)| b * f).sum();
        assert!(
            (value - data[j]).abs() < 1e-12,
            "node {j}: {value} vs {}",
            data[j]
        );
    }
    // Neither interpolant preserves the nodal range, but their operator
    // norms differ in kind: the cubic spline's `max_x Σ_j |S_j(x)|` is a
    // small constant on these nodes, the Lagrange interpolant's is the
    // Lebesgue constant, exponential in the order. The norm is a theorem
    // about the overshoot: `|S f(x) − c| ≤ ‖S‖ max_j |f_j − c|` for any
    // centre `c`, so centred data cannot overshoot by more than
    // `(‖S‖ − 1)` times its half-range.
    let mut spline_norm = 1.0_f64;
    let mut lagrange_norm = 1.0_f64;
    for step in 0..2000 {
        let x = gh.nodes[0] + (gh.nodes[g - 1] - gh.nodes[0]) * step as f64 / 1999.0;
        spline_norm = spline_norm.max(gh.spline_basis(&[x], 0).iter().map(|b| b.abs()).sum());
        lagrange_norm = lagrange_norm.max(gh.lagrange_basis(&[x], 0).iter().map(|b| b.abs()).sum());
    }
    assert!(
        spline_norm < 3.0,
        "cubic spline operator norm {spline_norm}"
    );
    assert!(
        lagrange_norm > 100.0,
        "Lagrange operator norm {lagrange_norm}"
    );
    let steep: Vec<f64> = gh
        .nodes
        .iter()
        .map(|x| -12.0 * (x + 1.0).abs().powf(1.5) + 3.0)
        .collect();
    let (lo, hi) = steep
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
            (l.min(*v), h.max(*v))
        });
    let centre = 0.5 * (lo + hi);
    let half_range = 0.5 * (hi - lo);
    let mut spline_overshoot = 0.0_f64;
    let mut lagrange_overshoot = 0.0_f64;
    for step in 0..400 {
        let x = gh.nodes[0] + (gh.nodes[g - 1] - gh.nodes[0]) * step as f64 / 399.0;
        let spline: f64 = gh
            .spline_basis(&[x], 0)
            .iter()
            .zip(steep.iter())
            .map(|(b, f)| b * f)
            .sum();
        spline_overshoot = spline_overshoot.max((spline - hi).max(lo - spline));
        let lagrange: f64 = gh
            .lagrange_basis(&[x], 0)
            .iter()
            .zip(steep.iter())
            .map(|(b, f)| b * f)
            .sum();
        lagrange_overshoot = lagrange_overshoot.max((lagrange - hi).max(lo - lagrange));
    }
    assert!(
        spline_overshoot <= (spline_norm - 1.0) * half_range + 1e-9,
        "spline overshoot {spline_overshoot} exceeds its operator bound {} (centre {centre})",
        (spline_norm - 1.0) * half_range
    );
    assert!(
        spline_overshoot < 0.1 * (hi - lo),
        "spline overshoot {spline_overshoot} on a range of {}",
        hi - lo
    );
    assert!(
        lagrange_overshoot > hi - lo,
        "the control did not overshoot: {lagrange_overshoot}"
    );
}

/// The log-likelihood of one mark's chain with constant gaps, by dense
/// trapezoid quadrature: every atom has loading `loading`, an event node has no
/// exposure and every other node has `exposure`.
fn dense_chain_loglik(atoms: usize, loading: f64, kappa: f64, events: &[bool], exposure: f64) -> f64 {
    let points: usize = if atoms == 1 { 801 } else { 161 };
    let h = 18.0 / (points - 1) as f64;
    let z: Vec<f64> = (0..points).map(|i| -9.0 + h * i as f64).collect();
    let phi = (-kappa).exp();
    let q = 1.0 - phi * phi;
    let step: Vec<f64> = z
        .iter()
        .flat_map(|&to| z.iter().map(move |&from| gaussian(to, phi * from, q) * h))
        .collect();
    let size = points.pow(atoms as u32);
    let state = |flat: usize| (0..atoms).map(move |k| (flat / points.pow(k as u32)) % points);
    let mut p: Vec<f64> =
        (0..size).map(|i| state(i).map(|j| gaussian(z[j], 0.0, 1.0) * h).product()).collect();
    let mut total = 0.0;
    for (n, &event) in events.iter().enumerate() {
        for k in (0..atoms).filter(|_| n > 0) {
            let stride = points.pow(k as u32);
            p = (0..size)
                .map(|i| {
                    let j = (i / stride) % points;
                    let line = i - j * stride;
                    (0..points).map(|from| step[j * points + from] * p[line + from * stride]).sum()
                })
                .collect();
        }
        for (i, value) in p.iter_mut().enumerate() {
            let eta = state(i).map(|j| loading * z[j]).sum::<f64>()
                - 0.5 * atoms as f64 * loading * loading;
            *value *= if event { eta.exp() } else { (-exposure * eta.exp()).exp() };
        }
        let mass: f64 = p.iter().sum();
        total += mass.ln();
        p.iter_mut().for_each(|value| *value /= mass);
    }
    total
}

/// The filter converges to the dense integral as the order grows, on chains
/// whose predicted density falls off a compensator wall and is carried from
/// grid to grid across short gaps (gam#4594). Interpolating the log density
/// without its concavity bounds diverged on the one-atom chains at order 33.
#[test]
fn a_long_chain_converges_to_the_dense_integral_as_the_order_grows_4594() {
    for (atoms, loading, kappa, exposure, orders) in [
        (1, 2.0, 0.005, 0.05, &[9, 17, 33, 65][..]),
        (1, 2.0, 0.02, 1.0, &[9, 17, 33, 65]),
        (1, 3.0, 0.1, 0.3, &[9, 17, 33, 65]),
        (2, 1.5, 0.1, 0.3, &[9, 17]),
    ] {
        let events: Vec<bool> = (0..30).map(|n| n % 7 == 3).collect();
        let times: Vec<f64> = (0..events.len()).map(|n| n as f64).collect();
        let exposures: Vec<f64> = events.iter().map(|&e| if e { 0.0 } else { exposure }).collect();
        let counts: Vec<Vec<f64>> = events.iter().map(|&e| vec![f64::from(u8::from(e))]).collect();
        let nodes = subject(&times, &exposures, &counts);
        let exact = dense_chain_loglik(atoms, loading, kappa, &events, exposure);
        let errors: Vec<f64> = orders
            .iter()
            .map(|&order| {
                let inputs = SubjectInputs {
                    log_noise: &[],
                    nodes: &nodes,
                    eta0: &vec![0.0; events.len()],
                    loadings: &vec![loading; atoms],
                    rates: &vec![kappa; atoms],
                    time_scale: 1.0,
                    gh: &GaussHermite::new(order).expect("rule"),
                    continuation_gap: 0.0,
                    log_normaliser: None,
                };
                let loglik = subject_marginal(&inputs, Evaluation::Value).expect("marginal").loglik;
                (loglik - exact).abs()
            })
            .collect();
        emit(&format!("[4594] atoms {atoms} loading {loading} kappa {kappa}: errors {errors:?}"));
        assert!(errors[1] < errors[0], "order 17 is no better than order 9: {errors:?}");
        assert!(errors[1..].iter().all(|error| *error < 0.05), "{errors:?}");
    }
}

/// The shorter inner rule of a small spread, on the kind of function a gap
/// integrates: an exponential of the state inside a Poisson term. It is off by no more
/// than the full rule is at unit spread, and by a rounding where the spread is small.
/// At a spread of 0.7 the full rule itself is off by 6e-5 here, the shorter by 9e-5.
#[test]
fn a_small_spread_takes_fewer_points_and_loses_nothing() {
    let (gh, fine) = (GaussHermite::new(21).expect("rule"), GaussHermite::new(65).expect("rule"));
    let error = |(nodes, weights): (&[f64], &[f64]), spread: f64| -> f64 {
        let expectation = |nodes: &[f64], weights: &[f64]| -> f64 {
            let integrand = |x: f64| {
                let eta = 0.4 + 2.0 * spread * std::f64::consts::SQRT_2 * x;
                (eta - 0.1 * eta.exp()).exp()
            };
            nodes.iter().zip(weights).map(|(&x, w)| w * integrand(x)).sum()
        };
        let exact = &fine.normal_rules[fine.order - 1];
        (expectation(nodes, weights) / expectation(&exact.0, &exact.1) - 1.0).abs()
    };
    let full = &gh.normal_rules[gh.order - 1];
    let at_unit_spread = error((&full.0, &full.1), 1.0);
    let mut fewest = gh.order;
    for spread in [0.02, 0.1, 0.3, 0.7, 1.0] {
        let short = gh.normal_rule(spread);
        fewest = fewest.min(short.0.len());
        let (off, allowed) = (error(short, spread), if spread <= 0.3 { 1e-10 } else { at_unit_spread });
        assert!(off <= allowed, "spread {spread}: off by {off:e}, allowed {allowed:e}");
    }
    assert!(fewest < gh.order / 2, "the smallest spread took {fewest} points");
}

/// Atoms of one rate that load on one mark are, together, one atom of loading
/// `|a|`. The events pin their weighted sum and leave the rest free, so their
/// joint law is a ridge. Axes of the atoms' own spreads step over it, and a higher order
/// made the likelihood worse (gam#4594).
#[test]
fn two_atoms_on_one_mark_are_one_atom_of_their_joint_loading_4594() {
    let (count, dt, rate): (usize, f64, f64) = (120, 0.05, 0.4);
    let loadings: [f64; 2] = [1.07, 1.6];
    let events: Vec<bool> = (0..count).map(|n| n % 4 == 3).collect();
    let times: Vec<f64> = (0..count).map(|n| n as f64 * dt).collect();
    let exposures: Vec<f64> = events.iter().map(|&e| if e { 0.0 } else { dt }).collect();
    let counts: Vec<Vec<f64>> = events.iter().map(|&e| vec![f64::from(u8::from(e))]).collect();
    let nodes = subject(&times, &exposures, &counts);
    let loglik = |loadings: &[f64], order: usize| {
        let inputs = SubjectInputs {
            log_noise: &[],
            nodes: &nodes,
            eta0: &vec![1.0; count],
            loadings,
            rates: &vec![rate; loadings.len()],
            time_scale: 1.0,
            gh: &GaussHermite::new(order).expect("rule"),
            continuation_gap: 0.0,
            log_normaliser: None,
        };
        subject_marginal(&inputs, Evaluation::Value).expect("marginal").loglik
    };
    let exact = loglik(&[loadings[0].hypot(loadings[1])], 41);
    for order in [11, 15] {
        let two = loglik(&loadings, order);
        emit(&format!("[4594] two atoms at order {order}: {two}, one atom {exact}"));
        assert!((two - exact).abs() < 0.01, "order {order}: {two} against {exact}");
    }
}

/// Measured against the square root of the envelope, one interpolation on
/// Hermite nodes amplifies nodal errors by a small factor at every order, where
/// its plain norm grows exponentially.
#[test]
fn the_weighted_interpolation_norm_stays_small_as_the_order_grows() {
    for order in [5usize, 9, 17, 33, 65] {
        let norm = GaussHermite::new(order).expect("rule").interpolation_norm;
        emit(&format!("[4594] order {order}: weighted interpolation norm {norm}"));
        assert!(norm < 10.0, "order {order}: {norm}");
    }
}

/// A start that carries the given atoms, no mark coefficients and no new atom.
fn atoms_start(loadings: Vec<f64>, log_rates: Vec<f64>, log_lambdas: Vec<f64>, rate_held: Vec<bool>) -> RankStart {
    RankStart {
        mark_betas: Vec::new(), log_noise: None, loadings, log_rates, log_lambdas, rate_held, atom: None,
    }
}

/// At zero loading the curvature in the loading is a quadratic form in the
/// residuals `s = y − μ`, `Σ_{nm} s_n s_m e^{−κ|n−m|} − Σ_n y_n`, and every order
/// integrates it exactly. The density is then linear in every bound the filter
/// holds it to, so a bound that acted on rounding would change the curvature
/// (gam#4594).
#[test]
fn the_curvature_at_zero_loading_is_exact_at_every_order_4594() {
    type Second = Rows<Rows<f64, 1>, 1>;
    let constant = |value: f64| -> Second { Rows::seed(Rows::seed(value, [0.0]), [0.0]) };
    let count = 40;
    let events: Vec<f64> = (0..count).map(|n| f64::from(u8::from(n % 7 == 3))).collect();
    let exposures: Vec<f64> = events.iter().map(|y| 0.3 * (1.0 - y)).collect();
    let times: Vec<f64> = (0..count).map(|n| n as f64).collect();
    let nodes = subject(&times, &exposures, &events.iter().map(|&y| vec![y]).collect::<Vec<_>>());
    let residuals: Vec<f64> = events.iter().zip(&exposures).map(|(y, mean)| y - mean).collect();
    for kappa in [0.005, 0.1, 0.7] {
        let mut exact = -events.iter().sum::<f64>();
        for (n, a) in residuals.iter().enumerate() {
            for (m, b) in residuals.iter().enumerate() {
                exact += a * b * (-kappa * n.abs_diff(m) as f64).exp();
            }
        }
        for order in [5, 9, 17, 33] {
            let inputs = SubjectInputs {
                log_noise: &[],
                nodes: &nodes,
                eta0: &vec![constant(0.0); count],
                loadings: &[Rows::seed(Rows::seed(0.0, [1.0]), [1.0])],
                rates: &[constant(kappa)],
                time_scale: 1.0,
                gh: &GaussHermite::new(order).expect("rule"),
                continuation_gap: 0.0,
                log_normaliser: None,
            };
            let loglik = subject_marginal(&inputs, Evaluation::Value).expect("marginal").loglik;
            let curvature = loglik.rows[0].rows[0];
            assert!(
                (curvature - exact).abs() < 1e-8 * (1.0 + exact.abs()),
                "kappa {kappa}, order {order}: curvature {curvature}, exact {exact}"
            );
        }
    }
}

#[test]
fn dual_loading_derivative_matches_finite_difference_at_zero_loading() {
    // At loading zero the computed marginal is exactly symmetric in the
    // loading, so its derivative is zero; the dual must reproduce that as
    // the node count grows and the grid starts moving with the loading.
    let gh = GaussHermite::new(9).expect("rule");
    for nodes in 1..=4 {
        let times: Vec<f64> = (0..nodes).map(|n| n as f64 * 0.7).collect();
        let exposures: Vec<f64> = (0..nodes).map(|n| if n == 0 { 0.0 } else { 0.7 }).collect();
        let counts: Vec<Vec<f64>> = (0..nodes)
            .map(|n| vec![if n % 2 == 1 { 1.0 } else { 0.0 }])
            .collect();
        let subj = subject(&times, &exposures, &counts);
        let value = |a: f64| -> f64 {
            let eta0 = vec![0.3; nodes];
            let inputs = SubjectInputs {
                log_noise: &[],
                nodes: &subj,
                eta0: &eta0,
                loadings: &[a],
                rates: &[1.2],
                time_scale: 1.0,
                gh: &gh,
                continuation_gap: 0.0,
                log_normaliser: None,
            };
            subject_marginal(&inputs, Evaluation::Value).expect("value").loglik
        };
        let eta0: Vec<OneSeed> = (0..nodes).map(|_| Rows::seed(0.3, [0.0])).collect();
        let inputs = SubjectInputs {
            log_noise: &[],
            nodes: &subj,
            eta0: &eta0,
            loadings: &[Rows::seed(0.0, [1.0])],
            rates: &[Rows::seed(1.2, [0.0])],
            time_scale: 1.0,
            gh: &gh,
            continuation_gap: 0.0,
            log_normaliser: None,
        };
        let dual = subject_marginal(&inputs, Evaluation::Value).expect("dual").loglik;
        let h = 1e-5;
        let fd = (value(h) - value(-h)) / (2.0 * h);
        emit(&format!(
            "nodes={nodes}: value {} dual {} d/da {} vs finite difference {fd}",
            value(0.0),
            dual.base,
            dual.rows[0]
        ));
        assert_eq!(
            dual.base,
            value(0.0),
            "dual value channel must match the plain value"
        );
        assert!(
            (dual.rows[0] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
            "nodes={nodes}: d/da {} vs finite difference {fd}",
            dual.rows[0]
        );
    }
}

#[test]
fn the_fixed_lambda_inner_solve_converges_with_and_without_shared_risk() {
    use super::family::{latent_block_spec, mark_block_spec};
    for (loading, seed) in [(0.0, 3), (1.0, 7)] {
        let mut cohort = simulate_cohort(80, 6.0, -0.8, 0.5, loading, 0.4, seed);
        cohort.validate().expect("valid");
        let (family, _, _) = loaded_family(&cohort, 11);
        let nodes = family.nodes();
        let design = gam_terms::smooth::build_term_collection_design(nodes.node_data.view(), &linear_spec())
            .expect("design");
        let start = atoms_start(vec![1.0], vec![0.0], vec![0.0], vec![false]);
        let specs = vec![
            mark_block_spec("event", &design),
            latent_block_spec(nodes.total_nodes, 1, 1, &start, family.rate_band()).expect("latent spec"),
        ];
        gam_custom_family::fit_custom_family_fixed_log_lambdas(
            &family, &specs, &BlockwiseFitOptions::default(),
        )
        .unwrap_or_else(|error| panic!("loading {loading}: the inner solve did not converge: {error}"));
    }
}

/// Two factors over gaps so short that the inner points at the hull's edge fall just
/// past it, at an order whose polynomial grows fast there. Extrapolated without a lower
/// bound it pulled one line of readings far down, the next axis read an end pair that
/// pointed upwards, and the predicted density lost its mass. The values are an
/// independent implementation's of the same filter.
#[test]
fn the_polynomial_past_the_hull_is_bounded_from_below_4594() {
    let nodes = subject(
        &[0.0, 0.004, 0.011, 0.016],
        &[0.3, 0.0, 0.5, 0.2],
        &[vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0]],
    );
    for (order, expected) in [(9, -2.504029205), (17, -2.504032120), (31, -2.504032121)] {
        let loglik = subject_marginal(
            &SubjectInputs {
                nodes: &nodes,
                eta0: &[0.2, -0.3].repeat(4),
                loadings: &[0.8, -0.4, 0.3, 0.6],
                rates: &[0.82, 1.65],
                time_scale: 1.0,
                gh: &GaussHermite::new(order).expect("rule"),
                continuation_gap: 0.0,
                log_normaliser: None,
                log_noise: &[],
            },
            Evaluation::Value,
        )
        .expect("marginal")
        .loglik;
        assert!((loglik - expected).abs() < 2e-9, "order {order}: {loglik} vs {expected}");
    }
}

#[test]
fn gradient_and_hessian_match_central_differences_at_tiny_gaps() {
    // Gaps of a few thousandths of the time scale drive `1 − φ²` to 1e-3;
    // the innovation-coordinate gap algebra must stay bounded there. At such
    // gaps the backward step is pure interpolation with no kernel smoothing,
    // so the agreement is limited by the Lagrange interpolation error of the
    // exponential likelihood factors on a 31-node grid, about 1e-4 relative.
    let gh = GaussHermite::new(31).expect("rule");
    let nodes = subject(
        &[0.0, 0.004, 0.011, 0.016],
        &[0.3, 0.0, 0.5, 0.2],
        &[
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 0.0],
        ],
    );
    let mut theta = vec![0.2, -0.1, 0.4, 0.0, -0.3, 0.5, 0.1, 0.2];
    theta.extend([0.8, -0.4, 0.3, 0.6]);
    theta.extend([0.82, 1.65]);
    assert_eq!(derivative_mismatches::<14>(&nodes, &gh, &theta, 2, &[], 1e-4), Vec::<String>::new());
}

/// Simulate a single-mark cohort whose log-intensity is `β₀ + b(t) g` for a
/// subject-level standard-normal score `g` and no latent state, by thinning
/// under the bound `exp(β₀ + slope_bound · |g|)` with `slope_bound ≥ max |b|`.
fn simulate_score_cohort(
    subjects: usize,
    follow_up: f64,
    intercept: f64,
    slope: &dyn Fn(f64) -> f64,
    slope_bound: f64,
    seed: u64,
) -> EventHistoryCohort {
    let mut rng = Rng(seed);
    let mut covariates = Array2::<f64>::zeros((subjects, 1));
    let mut histories = Vec::with_capacity(subjects);
    for s in 0..subjects {
        let g = rng.normal();
        covariates[[s, 0]] = g;
        let bound = (intercept + slope_bound * g.abs()).exp();
        let mut events = Vec::new();
        let mut t = 0.0;
        loop {
            t -= bound.recip() * rng.uniform().max(1e-300).ln();
            if t >= follow_up {
                break;
            }
            let intensity = (intercept + slope(t) * g).exp();
            assert!(intensity <= bound, "thinning bound violated");
            if rng.uniform() * bound < intensity {
                events.push(Event { time: t, mark: 0 });
            }
        }
        histories.push(SubjectHistory {
            readings: Vec::new(),
            id: format!("s{s}"),
            entry: 0.0,
            exit: follow_up,
            events,
            segments: vec![CovariateSegment { start: 0.0, row: s }],
        });
    }
    EventHistoryCohort {
        mark_names: vec!["event".to_string()],
        mark_kinds: vec![MarkKind::Recurrent],
        covariate_names: vec!["g".to_string()],
        covariate_levels: vec![Vec::new()],
        covariates,
        subjects: histories,
    }
}

/// The fitted score slope `b(t) = η(g = 1, t) − η(g = 0, t)` of mark 0, for
/// a fit whose node columns are `[g, time]`.
fn fitted_score_slope(fit: &EventHistoryFit, times: &[f64]) -> Vec<f64> {
    let mut rows = Array2::<f64>::zeros((2 * times.len(), 2));
    for (i, &t) in times.iter().enumerate() {
        rows[[2 * i, 0]] = 1.0;
        rows[[2 * i, 1]] = t;
        rows[[2 * i + 1, 1]] = t;
    }
    let design =
        build_term_collection_design(rows.view(), &fit.frozen_specs[0]).expect("prediction design");
    let dense = design
        .design
        .try_to_dense_arc("score slope design")
        .expect("dense design");
    let beta = fit.mark_coefficients(0);
    let eta = |r: usize| -> f64 {
        design.affine_offset[r]
            + dense
                .row(r)
                .iter()
                .zip(beta.iter())
                .map(|(x, b)| x * b)
                .sum::<f64>()
    };
    (0..times.len())
        .map(|i| eta(2 * i) - eta(2 * i + 1))
        .collect()
}

/// An observed subject-level score enters the intensity as one penalised
/// slope surface `b(t) · g`: a continuous by-smooth keeps its constant, so
/// its wiggliness ridge decides how much the score's effect bends with time
/// and its null-space ridge decides whether the effect exists at all, both
/// selected by REML. A declining effect is
/// recovered as a decline; a score carrying nothing collapses to zero.
#[test]
fn an_observed_score_enters_as_a_penalised_slope_surface() {
    install_diagnostic_logger();
    let times = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5];
    let formula = "s(time, by=g)";
    let truth = |t: f64| 1.0 - 0.15 * t;
    let mut cohort = simulate_score_cohort(300, 6.0, -0.5, &truth, 1.0, 19);
    let events: usize = cohort.subjects.iter().map(|s| s.events.len()).sum();
    let started = std::time::Instant::now();
    let fit =
        fit_event_history_formulas(&mut cohort, &[formula], BlockwiseFitOptions::default(), None)
            .expect("fit with a declining score effect");
    let slope = fitted_score_slope(&fit, &times);
    emit(&format!(
        "[score-slope] declining arm: {events} events, {:.1}s, outer_iterations={} log_lambdas={:?}",
        started.elapsed().as_secs_f64(),
        fit.fit.outer_iterations,
        fit.fit.log_lambdas
    ));
    for (t, b) in times.iter().zip(slope.iter()) {
        emit(&format!(
            "[score-slope]   t={t} fitted={b:.3} truth={:.3}",
            truth(*t)
        ));
    }
    // The whole fitted surface, densely, for plotting.
    let dense: Vec<f64> = (0..=60).map(|i| 0.1 * i as f64).collect();
    for (t, b) in dense.iter().zip(fitted_score_slope(&fit, &dense).iter()) {
        emit(&format!(
            "[score-slope-curve] arm=declining t={t:.2} fitted={b:.5} truth={:.5}",
            truth(*t)
        ));
    }
    assert!(
        slope[0] - slope[5] > 0.35,
        "the score's effect declines by 0.75 over the follow-up; the fit shows {} → {}",
        slope[0],
        slope[5]
    );
    for (t, b) in times.iter().zip(slope.iter()) {
        assert!(
            (b - truth(*t)).abs() < 0.3,
            "slope at t={t}: fitted {b}, truth {}",
            truth(*t)
        );
    }

    // Control: the score carries nothing. The same surface must collapse.
    let mut null = simulate_score_cohort(300, 6.0, -0.5, &|_| 0.0, 0.0, 23);
    let null_events: usize = null.subjects.iter().map(|s| s.events.len()).sum();
    let started = std::time::Instant::now();
    let null_fit =
        fit_event_history_formulas(&mut null, &[formula], BlockwiseFitOptions::default(), None)
            .expect("fit with an uninformative score");
    let null_slope = fitted_score_slope(&null_fit, &times);
    emit(&format!(
        "[score-slope] null arm: {null_events} events, {:.1}s, outer_iterations={} log_lambdas={:?}",
        started.elapsed().as_secs_f64(),
        null_fit.fit.outer_iterations,
        null_fit.fit.log_lambdas
    ));
    for (t, b) in times.iter().zip(null_slope.iter()) {
        emit(&format!("[score-slope]   t={t} fitted={b:.3} truth=0.000"));
    }
    for (t, b) in dense
        .iter()
        .zip(fitted_score_slope(&null_fit, &dense).iter())
    {
        emit(&format!(
            "[score-slope-curve] arm=null t={t:.2} fitted={b:.5} truth=0.00000"
        ));
    }
    let amplitude = null_slope.iter().fold(0.0f64, |m, b| m.max(b.abs()));
    assert!(
        amplitude < 0.15,
        "an uninformative score should collapse to zero; the fitted surface reaches {amplitude}"
    );
}

/// The information hierarchy is three conditionings of one model. With a
/// standard-normal subject-level score `x` and a latent atom, the population
/// tier is the zero-count filter from the stationary prior at the population
/// score; the score-only tier is the same filter at the subject's own score;
/// the history tier continues from the subject's filtered state. A positive
/// score effect orders the first two by the score's sign, and a history
/// richer (poorer) in events than its score alone predicts raises (lowers)
/// the third against the second. No weight between the tiers is chosen.
#[test]
fn forecast_tiers_population_score_and_history_are_one_model_conditioned_on_more() {
    install_diagnostic_logger();
    // Forty subjects: the tiers' ordering is a statement about one fitted
    // model, and the fit is now two solves per rank plus the certificate.
    let mut cohort = simulate_cohort(40, 6.0, -0.8, 0.5, 1.0, 0.4, 5);
    let mut spec = EventHistorySpec::new(vec![linear_spec()]);
    spec.gauss_hermite_order = 11;
    let started = std::time::Instant::now();
    let fit = fit_event_history(&mut cohort, &spec).expect("fit");
    let predictor = predictor_of(&fit, &cohort);
    assert_rank_stop_explained(&fit);
    let beta = fit.mark_coefficients(0);
    emit(&format!(
        "[tiers] {:.1}s beta={:?} loading={} rate={}",
        started.elapsed().as_secs_f64(),
        beta.to_vec(),
        fit.loadings[[0, 0]],
        fit.rates[0]
    ));
    assert!(
        beta[1] > 0.0,
        "the score effect was simulated positive; fitted {}",
        beta[1]
    );
    let horizons = [7.0, 8.0];
    let at = |start: f64, score: f64| -> Vec<FutureSegment> {
        vec![FutureSegment {
            start,
            covariates: vec![score],
        }]
    };
    let population = predictor.population_forecast(&PopulationForecastRequest {
            start: 6.0,
            horizons: &horizons,
            future: &at(6.0, 0.0),
            stratum: 0,
        })
    .expect("population forecast");
    assert!(
        (population.survival[1] - 1.0).abs() < 1e-12,
        "no terminal marks"
    );
    // The claim is per subject, so it is checked on a subset: the widest
    // scores, which order the score-only tier against the population, and a
    // band of near-population scores, where the histories do the ordering.
    // Every tier costs two filtered windows, and the fit above already ran
    // the certificate ladder twice.
    let mut chosen: Vec<usize> = (0..cohort.subjects.len()).collect();
    chosen.sort_by(|a, b| {
        cohort.covariates[[*a, 0]]
            .abs()
            .total_cmp(&cohort.covariates[[*b, 0]].abs())
    });
    let band: Vec<usize> = chosen.iter().take(8).copied().collect();
    let extremes: Vec<usize> = chosen.iter().rev().take(4).copied().collect();
    let examined: Vec<usize> = band.iter().chain(extremes.iter()).copied().collect();
    let tiers: Vec<(f64, f64, f64, usize)> = examined
        .iter()
        .map(|&i| {
            let subject = &cohort.subjects[i];
            let score = cohort.covariates[[i, 0]];
            let alone = predictor.population_forecast(&PopulationForecastRequest {
                    start: subject.exit,
                    horizons: &horizons,
                    future: &at(subject.exit, score),
                    stratum: 0,
                })
            .expect("score-only forecast");
            let with_history = predictor.forecast(&ForecastRequest {
                    covariates: cohort.covariates.view(),
                    history: subject,
                    horizons: &horizons,
                    future: &[],
                    stratum: 0,
                })
            .expect("history forecast");
            (
                score,
                alone.expected_counts[[1, 0]],
                with_history.expected_counts[[1, 0]],
                subject.events.len(),
            )
        })
        .collect();
    let population_count = population.expected_counts[[1, 0]];
    emit(&format!(
        "[tiers] population expected count by t=8: {population_count:.4}"
    ));
    for tier in tiers.iter() {
        let (score, alone) = (tier.0, tier.1);
        assert!(
            (score > 0.0) == (alone > population_count) || score == 0.0,
            "score {score}: score-only tier {alone} against population {population_count}"
        );
    }
    // Within a band of near-population scores, the subject richest in events
    // sits above its score-only tier and the poorest below it.
    let band: Vec<&(f64, f64, f64, usize)> = tiers.iter().filter(|t| t.0.abs() < 0.5).collect();
    assert!(
        band.len() >= 4,
        "too few near-population scores to compare histories"
    );
    let richest = band.iter().max_by_key(|t| t.3).expect("richest");
    let poorest = band.iter().min_by_key(|t| t.3).expect("poorest");
    for (label, t) in [("richest", richest), ("poorest", poorest)] {
        emit(&format!(
            "[tiers] {label}: score={:.3} events={} score-only={:.4} with-history={:.4}",
            t.0, t.3, t.1, t.2
        ));
    }
    assert!(
        richest.3 > poorest.3,
        "the band must contain unequal histories"
    );
    // The history tier is compared against another history tier, not against
    // the score-only one. Observing a history does two things at once: it
    // moves the latent mean, and it narrows the latent variance. The
    // narrowing alone lowers `E[exp(a z)]` for any subject — the intensity
    // is convex in the state — so a rich history can carry more risk than
    // its score alone implied and still forecast below the score-only tier.
    // Between two subjects of the same score, both narrowed, what remains is
    // the information their histories carry.
    assert!(
        richest.2 > poorest.2,
        "within one score band, the history rich in events ({} events, {:.4}) must forecast above the poor one ({} events, {:.4})",
        richest.3,
        richest.2,
        poorest.3,
        poorest.2
    );
}

/// Intercept-only fit of a cohort: the maximum-likelihood rate of each mark
/// is its event count over its exposure, so every forecast has a closed
/// form to compare against.
fn intercept_only_spec() -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: Vec::new(),
        random_effect_terms: Vec::new(),
        smooth_terms: Vec::new(),
        level: Default::default(),
    }
}

/// A competing-risks cohort: two terminal marks and one recurrent mark,
/// constant hazards, no latent state in the simulation.
fn competing_risks_cohort(seed: u64) -> EventHistoryCohort {
    simulate_marked_cohort(
        120,
        4.0,
        &[-1.4, -2.0, -0.6],
        0.0,
        &[0.0, 0.0, 0.0],
        1.0,
        &[MarkKind::Terminal, MarkKind::Terminal, MarkKind::Recurrent],
        seed,
    )
}

#[test]
fn terminal_forecasts_match_the_constant_hazard_solution() {
    install_diagnostic_logger();
    // The identity this asserts is the closed-form maximiser of the
    // rank-zero model, so the cohort has to be one the evidence does not buy
    // a latent direction on: the rank is the evidence's verdict, not a
    // setting a test can pin, and this fixture carries enough subjects for
    // the verdict to be the null.
    let mut cohort = competing_risks_cohort(64);
    let spec = EventHistorySpec::new(vec![intercept_only_spec()]);
    let fit = fit_event_history(&mut cohort, &spec).expect("intercept-only fit");
    let predictor = at_the_fit(&fit, &cohort);
    assert!(fit.rank_path.iter().all(|step| step.proposed_rate.is_finite()
        && step.proposed_rate >= 0.0));
    // The maximum-likelihood rates: events over exposure, per mark.
    let exposure: f64 = cohort.subjects.iter().map(|s| s.exit - s.entry).sum();
    let counts: Vec<f64> = (0..3)
        .map(|d| {
            cohort
                .subjects
                .iter()
                .flat_map(|s| s.events.iter())
                .filter(|e| e.mark == d)
                .count() as f64
        })
        .collect();
    let rates: Vec<f64> = counts.iter().map(|c| c / exposure).collect();
    for d in 0..3 {
        let fitted = fit.mark_coefficients(d)[0].exp();
        // The agreement is limited by the inner solve's own convergence
        // tolerance, not by the model: the closed form IS the maximiser.
        assert!(
            (fitted - rates[d]).abs() < 1e-4 * rates[d],
            "mark {d}: fitted rate {fitted} vs closed form {}",
            rates[d]
        );
    }
    let total_terminal = rates[0] + rates[1];
    // A censored subject: the forecast is the exponential competing-risks
    // solution, chronologically integrated.
    let censored = cohort
        .subjects
        .iter()
        .find(|s| s.terminal_event(&cohort.mark_kinds).is_none())
        .expect("a censored subject");
    let offsets = [0.5, 1.0, 2.0, 4.0];
    let horizons: Vec<f64> = offsets.iter().map(|h| censored.exit + h).collect();
    let f = predictor.forecast(&ForecastRequest {
            covariates: cohort.covariates.view(),
            history: censored,
            horizons: &horizons,
            future: &[],
            stratum: 0,
        })
    .expect("forecast");
    for (i, &h) in offsets.iter().enumerate() {
        let survival = (-total_terminal * h).exp();
        assert!(
            (f.survival[i] - survival).abs() < 1e-4,
            "survival at +{h}: {} vs {survival}",
            f.survival[i]
        );
        for d in 0..2 {
            let incidence = rates[d] / total_terminal * (1.0 - survival);
            assert!(
                (f.expected_counts[[i, d]] - incidence).abs() < 1e-4,
                "cumulative incidence of mark {d} at +{h}: {} vs {incidence}",
                f.expected_counts[[i, d]]
            );
        }
        // Recurrent events before termination: λ₂ ∫₀ʰ S = λ₂ (1 − S)/Λ.
        let recurrent = rates[2] / total_terminal * (1.0 - survival);
        assert!(
            (f.expected_counts[[i, 2]] - recurrent).abs() < 1e-4,
            "expected recurrent count at +{h}: {} vs {recurrent}",
            f.expected_counts[[i, 2]]
        );
    }
    // A subject who died has no future.
    let dead = cohort
        .subjects
        .iter()
        .find(|s| s.terminal_event(&cohort.mark_kinds).is_some())
        .expect("a subject with a terminal event");
    let gone = predictor.forecast(&ForecastRequest {
            covariates: cohort.covariates.view(),
            history: dead,
            horizons: &[dead.exit + 1.0],
            future: &[],
            stratum: 0,
        })
    .expect("forecast of an absorbed subject");
    assert_eq!(gone.survival, vec![0.0]);
    assert!(gone.expected_counts.iter().all(|c| *c == 0.0));
    // The population tier at the same rates is the same solution.
    let population = predictor.population_forecast(&PopulationForecastRequest {
            start: 1.0,
            horizons: &[2.0, 3.0],
            future: &[FutureSegment {
                start: 1.0,
                covariates: vec![0.0],
            }],
            stratum: 0,
        })
    .expect("population forecast");
    assert!((population.survival[1] - (-2.0 * total_terminal).exp()).abs() < 1e-4);
    // Rosenblatt: with constant hazards the PIT of an event at `t` after the
    // previous event at `s` is `1 − exp(−Λ_all (t − s))` with the total rate.
    let total_rate: f64 = rates.iter().sum();
    let subject = cohort
        .subjects
        .iter()
        .max_by_key(|s| s.events.len())
        .expect("subject");
    let pits = predictor.predictive_pit(cohort.covariates.view(), subject, 0).expect("pit");
    let ended_by_event = subject.exit == subject.events.last().map_or(f64::NAN, |e| e.time);
    assert_eq!(
        pits.len(),
        subject.events.len() + usize::from(!ended_by_event),
        "one spell per event, plus the censored tail unless an event ended the follow-up"
    );
    let mut previous = subject.entry;
    for (event, pit) in subject.events.iter().zip(pits.iter()) {
        let expected = 1.0 - (-total_rate * (event.time - previous)).exp();
        assert!(
            (pit.pit - expected).abs() < 1e-4,
            "PIT at {}: {} vs {expected}",
            event.time,
            pit.pit
        );
        assert!(pit.observed);
        assert_eq!(pit.marks, vec![event.mark]);
        let probability_sum: f64 = pit.mark_probabilities.iter().sum();
        assert!((probability_sum - 1.0).abs() < 1e-12);
        for d in 0..3 {
            // The probabilities are the fitted intensity ratios exactly, so
            // against the CLOSED-FORM ratios they inherit the same gap the
            // fitted rates have: the assertion above bounds that at 1e-4
            // relative, and this one cannot be tighter than the quantity it
            // is built from.
            assert!(
                (pit.mark_probabilities[d] - rates[d] / total_rate).abs() < 1e-4,
                "mark {d}: probability {} vs closed-form ratio {}",
                pit.mark_probabilities[d],
                rates[d] / total_rate
            );
        }
        previous = event.time;
    }
}

/// The intercept-only competing-risks fit and its fitted rates. The model is
/// rank zero with constant hazards, so every forecast from it has a closed form
/// in the fitted rates, to roundoff, at any horizon.
fn constant_hazard_fit() -> (EventHistoryCohort, EventHistoryFit, Vec<f64>) {
    let mut cohort = competing_risks_cohort(64);
    let spec = EventHistorySpec::new(vec![intercept_only_spec()]);
    let fit = fit_event_history(&mut cohort, &spec).expect("intercept-only fit");
    assert_eq!(fit.rank(), 0, "the constant-hazard fixture must be rank zero: {:?}", fit.rank_path);
    let rates = (0..3).map(|d| fit.mark_coefficients(d)[0].exp()).collect();
    (cohort, fit, rates)
}

/// The predictor of a fit.
fn predictor_of(fit: &EventHistoryFit, cohort: &EventHistoryCohort) -> EventHistoryPredictor {
    EventHistoryPredictor::of(fit, cohort).expect("a predictor of the fit")
}

/// A Gaussian posterior of coefficients whose first blocks, of these `widths`, are the
/// marks'.
fn gaussian_posterior(covariance: &Array2<f64>, widths: &[usize]) -> CoefficientPosterior {
    CoefficientPosterior::of(covariance, widths, |_| Ok(Array2::zeros(covariance.dim()))).expect("a posterior")
}

/// The predictor of a fit with a posterior that spreads nowhere: it forecasts
/// at the fitted coefficients, where the fixtures have closed forms, and
/// resolves them to `√ε`.
fn at_the_fit(fit: &EventHistoryFit, cohort: &EventHistoryCohort) -> EventHistoryPredictor {
    let mut predictor = predictor_of(fit, cohort);
    let width = predictor.coefficients().len();
    let widths: Vec<usize> = (0..fit.marks()).map(|d| fit.mark_coefficients(d).len()).collect();
    predictor.document.posterior = gaussian_posterior(&Array2::zeros((width, width)), &widths);
    predictor
}

/// A population forecast of the constant-hazard fixture from time zero.
fn constant_hazard_population(predictor: &EventHistoryPredictor, horizons: &[f64]) -> super::forecast::Forecast {
    predictor
        .population_forecast(&PopulationForecastRequest {
            start: 0.0,
            horizons,
            future: &[FutureSegment { start: 0.0, covariates: vec![0.0] }],
            stratum: 0,
        })
        .expect("population forecast")
}

/// The rounding a closed-form oracle carries: `ε · |value| · depth`, with
/// `depth` the longest chain of floating-point operations that forms it
/// (Higham, *Accuracy and Stability*, ch. 3). The forecast route's rounding
/// is already in its reported error, as every accepted cell's roundoff floor.
fn oracle_rounding(value: f64, depth: usize) -> f64 {
    f64::EPSILON * value.abs() * depth as f64
}

#[test]
fn a_long_forecast_window_keeps_survival_and_terminal_incidence_summing_to_one() {
    install_diagnostic_logger();
    let (cohort, fit, rates) = constant_hazard_fit();
    let predictor = at_the_fit(&fit, &cohort);
    let total_terminal = rates[0] + rates[1];
    // The window's integrated terminal hazard is one hundred. The survival
    // is e^-100 and the terminal incidences carry the rest of the mass.
    let horizon = 100.0 / total_terminal;
    let f = constant_hazard_population(&predictor, &[horizon]);
    let decrement = -(-100.0_f64).exp_m1();
    let mass = f.survival[0] + f.expected_counts[[0, 0]] + f.expected_counts[[0, 1]];
    emit(&format!(
        "[2963 mass] horizon {horizon:.6} survival {:e} (closed {:e}) terminal {:.12} {:.12} recurrent {:.12} (closed {:.12} {:.12} {:.12}) S+F-1 {:e}",
        f.survival[0],
        (-100.0_f64).exp(),
        f.expected_counts[[0, 0]],
        f.expected_counts[[0, 1]],
        f.expected_counts[[0, 2]],
        rates[0] / total_terminal * decrement,
        rates[1] / total_terminal * decrement,
        rates[2] / total_terminal * decrement,
        mass - 1.0
    ));
    // The identity is exact per cell to roundoff. The forecast's checked errors
    // carry every accepted cell's roundoff floor as well as its gaps, and the
    // test's own sum adds two operations.
    let bar = f.survival_error[0]
        + f.expected_count_errors[[0, 0]]
        + f.expected_count_errors[[0, 1]]
        + oracle_rounding(mass, 2);
    assert!(bar < 1.0, "the checked error {bar} does not resolve a probability");
    assert!(
        (mass - 1.0).abs() <= bar,
        "survival plus terminal incidence at integrated hazard 100 is {mass}, not one within {bar}"
    );
    for d in 0..3 {
        // The terminal incidences share the survival decrement, exact at any
        // mesh; the recurrent count is a quadrature, within its checked error.
        // The closed form is five operations deep (exp, add, expm1, div, mul).
        let closed = rates[d] / total_terminal * decrement;
        let bar = f.expected_count_errors[[0, d]] + oracle_rounding(closed, 5);
        assert!(closed > bar, "mark {d}: closed form {closed} is not above its bar {bar}");
        assert!(
            (f.expected_counts[[0, d]] - closed).abs() <= bar,
            "mark {d}: expected count {} vs closed form {closed}, bar {bar}",
            f.expected_counts[[0, d]]
        );
    }
}

#[test]
fn reporting_horizons_do_not_change_an_existing_forecast() {
    install_diagnostic_logger();
    let (cohort, fit, rates) = constant_hazard_fit();
    let predictor = at_the_fit(&fit, &cohort);
    let total_terminal = rates[0] + rates[1];
    let two = [50.0 / total_terminal, 100.0 / total_terminal];
    let dense: Vec<f64> = (1..=100).map(|k| k as f64 / total_terminal).collect();
    let alone = constant_hazard_population(&predictor, &two[..1]);
    let sparse = constant_hazard_population(&predictor, &two);
    let full = constant_hazard_population(&predictor, &dense);
    for (i, k) in [(0usize, 49usize), (1, 99)] {
        emit(&format!(
            "[2963 horizons] integrated hazard {}: survival {:e} vs {:e}; counts {:?} vs {:?}",
            k + 1,
            sparse.survival[i],
            full.survival[k],
            sparse.expected_counts.row(i).to_vec(),
            full.expected_counts.row(k).to_vec()
        ));
        // Both requests end at the same horizon, so the window's mesh and the
        // integration to every shared horizon are one computation, bit for bit.
        assert_eq!(sparse.survival[i].to_bits(), full.survival[k].to_bits());
        for d in 0..3 {
            assert_eq!(
                sparse.expected_counts[[i, d]].to_bits(),
                full.expected_counts[[k, d]].to_bits(),
                "mark {d} at integrated hazard {}: {} with two horizons, {} with one hundred",
                k + 1,
                sparse.expected_counts[[i, d]],
                full.expected_counts[[k, d]]
            );
        }
    }
    // A window that ends at the shared horizon is a different integration,
    // and agrees within the two forecasts' checked errors.
    for d in 0..3 {
        let bar = alone.expected_count_errors[[0, d]] + full.expected_count_errors[[49, d]];
        assert!(full.expected_counts[[49, d]] > bar, "mark {d}: count below its bar {bar}");
        assert!(
            (alone.expected_counts[[0, d]] - full.expected_counts[[49, d]]).abs() <= bar,
            "mark {d} at integrated hazard 50: {} alone, {} among one hundred horizons",
            alone.expected_counts[[0, d]],
            full.expected_counts[[49, d]]
        );
    }
}

#[test]
fn constant_hazard_forecasts_are_exact_at_every_horizon() {
    install_diagnostic_logger();
    let (cohort, fit, rates) = constant_hazard_fit();
    let predictor = at_the_fit(&fit, &cohort);
    let total_terminal = rates[0] + rates[1];
    let censored = cohort
        .subjects
        .iter()
        .find(|s| s.terminal_event(&cohort.mark_kinds).is_none())
        .expect("a censored subject");
    // Long windows are the mass test's. Here every compared value stays above
    // its bar: the magnitude floor a two-route comparison needs.
    let hazards = [0.5, 2.0, 10.0];
    let horizons: Vec<f64> = hazards.iter().map(|h| censored.exit + h / total_terminal).collect();
    let f = predictor.forecast(&ForecastRequest {
            covariates: cohort.covariates.view(),
            history: censored,
            horizons: &horizons,
            future: &[],
            stratum: 0,
        })
    .expect("forecast");
    for (i, &h) in horizons.iter().enumerate() {
        let hazard = total_terminal * (h - censored.exit);
        let decrement = -(-hazard).exp_m1();
        emit(&format!(
            "[2963 exact] integrated hazard {hazard:.6}: survival {:e} (closed {:e}) counts {:?} (closed {:?})",
            f.survival[i],
            (-hazard).exp(),
            f.expected_counts.row(i).to_vec(),
            (0..3).map(|d| rates[d] / total_terminal * decrement).collect::<Vec<_>>()
        ));
        // The closed survival is five operations deep (exp, add, sub, mul, exp),
        // the closed counts seven (then expm1, div, mul).
        let survival = (-hazard).exp();
        let bar = f.survival_error[i] + oracle_rounding(survival, 5);
        assert!(survival > bar, "survival {survival} is not above its bar {bar}");
        assert!(
            (f.survival[i] - survival).abs() <= bar,
            "survival at integrated hazard {hazard}: {} vs {survival}, bar {bar}",
            f.survival[i]
        );
        for d in 0..3 {
            let closed = rates[d] / total_terminal * decrement;
            let bar = f.expected_count_errors[[i, d]] + oracle_rounding(closed, 7);
            assert!(closed > bar, "mark {d}: closed form {closed} is not above its bar {bar}");
            assert!(
                (f.expected_counts[[i, d]] - closed).abs() <= bar,
                "mark {d} at integrated hazard {hazard}: {} vs closed form {closed}, bar {bar}",
                f.expected_counts[[i, d]]
            );
        }
    }
}

/// Two terminal log rates known to within a factor of `e^{±5}` only: at some
/// draws nobody survives the first node of the window's mesh, at others nobody
/// dies. The forecast is still a number, and survival and the two causes of
/// death still account for everyone.
#[test]
fn a_forecast_under_a_very_wide_posterior_accounts_for_everyone() {
    let (cohort, fit, rates) = constant_hazard_fit();
    let mut predictor = predictor_of(&fit, &cohort);
    let width = predictor.coefficients().len();
    let mut covariance = Array2::<f64>::zeros((width, width));
    for d in 0..2 {
        covariance[[d, d]] = 25.0;
    }
    predictor.document.posterior = gaussian_posterior(&covariance, &[1, 1, 1]);
    let f = constant_hazard_population(&predictor, &[1.0 / (rates[0] + rates[1])]);
    let mass = f.survival[0] + f.expected_counts[[0, 0]] + f.expected_counts[[0, 1]];
    assert!((mass - 1.0).abs() < 1e-12, "survival and terminal incidences average to {mass}");
    assert!(f.survival_sd[0] > 0.3, "survival is nearly unknown, and its sd is {}", f.survival_sd[0]);
}

/// Which directions of the posterior are drawn does not depend on the units of
/// a covariate: a coefficient whose standard deviation is `1e-9` keeps its
/// direction beside one of standard deviation one.
#[test]
fn a_coefficient_in_small_units_keeps_its_posterior_direction() {
    let draws = |unit: f64| {
        let covariance = array![[1.0, 0.5 * unit], [0.5 * unit, unit * unit]];
        gaussian_posterior(&covariance, &[1, 1]).steps
    };
    let (small, one) = (draws(1e-9), draws(1.0));
    assert_eq!(small.ncols(), 2);
    for column in 0..2 {
        assert!((small[[0, column]] - one[[0, column]]).abs() < 1e-14);
        assert!((small[[1, column]] * 1e9 - one[[1, column]]).abs() < 1e-14);
    }
}

/// A forecast is the posterior mean of the final probability, not the
/// probability at a mean coefficient (gam#2964).
///
/// The fixture is rank zero and intercept-only, so the survival at one
/// parameter state is `exp(−(λ₀ + λ₁) t)`. With independent normal posteriors
/// of the two terminal log-rates its mean is the product of two
/// one-dimensional Gaussian integrals, and so is its second moment. Both are
/// taken here at Gauss-Hermite order 65. The average moves away from the
/// survival at the fitted rates in opposite directions on the two sides of
/// `t λ = 1`, and both sides are read.
#[test]
fn a_forecast_is_the_posterior_mean_of_its_probability_2964() {
    install_diagnostic_logger();
    let (cohort, fit, rates) = constant_hazard_fit();
    let mut predictor = predictor_of(&fit, &cohort);
    let width = predictor.coefficients().len();
    let sds = [1.0, 0.5];
    let mut covariance = Array2::<f64>::zeros((width, width));
    for (d, sd) in sds.iter().enumerate() {
        covariance[[d, d]] = sd * sd;
    }
    predictor.document.posterior = gaussian_posterior(&covariance, &[1, 1, 1]);
    // A log-rate with posterior sd s has mean rate `r exp(s²/2)`.
    let baseline = predictor.baseline_rates(array![[0.0, 1.0]].view(), 0).expect("baseline rates");
    for d in 0..2 {
        let mean = rates[d] * (0.5 * sds[d] * sds[d]).exp();
        assert!((baseline[[0, d]] / mean - 1.0).abs() < 1e-12, "mark {d}: rate {} for {mean}", baseline[[0, d]]);
    }
    let total = rates[0] + rates[1];
    let elapsed = [1.0 / total, 4.0 / total];
    let f = constant_hazard_population(&predictor, &elapsed);
    let survival_mean = |order: usize, t: f64| -> f64 {
        let gh = GaussHermite::new(order).expect("reference rule");
        (0..2)
            .map(|d| {
                let (nodes, weights) = &gh.normal_rules[order - 1];
                nodes
                    .iter()
                    .zip(weights)
                    .map(|(x, w)| w * (-rates[d] * (sds[d] * std::f64::consts::SQRT_2 * x).exp() * t).exp())
                    .sum::<f64>()
            })
            .product()
    };
    for (i, &t) in elapsed.iter().enumerate() {
        let mean = survival_mean(65, t);
        let sd = (survival_mean(65, 2.0 * t) - mean * mean).sqrt();
        let unresolved = (mean - survival_mean(33, t)).abs();
        let at_the_fitted_rates = (-total * t).exp();
        let error = f.survival_error[i];
        emit(&format!(
            "[2964] hazard {}: survival {:.6} ± {:.6}, error {error:.2e}; exact {mean:.6} ± {sd:.6} (reference {unresolved:.1e}); at the fitted rates {at_the_fitted_rates:.6}",
            total * t, f.survival[i], f.survival_sd[i]
        ));
        // The mesh, the rule and the average are each within the tolerance.
        assert!(error <= 3.0 * predictor.quadrature_tolerance() * f.survival_sd[i]);
        assert!(unresolved < 0.1 * error, "the reference does not resolve the average");
        // The draws are fixed; four standard errors is the bar of one look.
        assert!((f.survival[i] - mean).abs() <= 4.0 * error, "survival {} for {mean} ± {error}", f.survival[i]);
        assert!((f.survival_sd[i] / sd - 1.0).abs() <= 4.0 * predictor.quadrature_tolerance(), "posterior sd {} for {sd}", f.survival_sd[i]);
        assert!(
            2.0 * (f.survival[i] - mean).abs() < (at_the_fitted_rates - mean).abs(),
            "survival {} is as near the fitted rates' {at_the_fitted_rates} as the posterior mean {mean}",
            f.survival[i]
        );
        let mass = f.survival[i] + f.expected_counts[[i, 0]] + f.expected_counts[[i, 1]];
        assert!((mass - 1.0).abs() < 1e-12, "survival and terminal incidences average to {mass}");
    }
    assert!(survival_mean(65, elapsed[0]) < (-1.0_f64).exp() && survival_mean(65, elapsed[1]) > (-4.0_f64).exp());
}

/// Constant rates against their exact posterior, with one mark nobody had.
///
/// The exact model gives every rate the prior `Exponential(c)` at the strength
/// `c` that maximises the evidence. All marks share the exposure `E` here, so
/// `c = DE/Y` for `D` marks with `Y` events between them, and a rate with `y`
/// events is Gamma(`y + 1`, `E + c`) afterwards. The mark without events has no
/// finite likelihood estimate: Jeffreys' prior fits it at about half an event. It adds next
/// to nothing to a mark with many events ([`events_with_prior`]). So the two models differ
/// by what their priors count, half an event for the empty mark and one for the others.
#[test]
fn constant_rates_match_their_exact_posterior_with_a_mark_nobody_had() {
    install_diagnostic_logger();
    let mut cohort = competing_risks_cohort(66);
    for subject in &mut cohort.subjects {
        subject.events.retain(|event| event.mark != 2);
    }
    let exposure: f64 = cohort.subjects.iter().map(|subject| subject.exit - subject.entry).sum();
    let events = |mark: usize| {
        cohort.subjects.iter().flat_map(|subject| &subject.events).filter(|event| event.mark == mark).count() as f64
    };
    let counts = [events(0), events(1), events(2)];
    let strength = 3.0 * exposure / counts.iter().sum::<f64>();
    let fit = fit_event_history(&mut cohort, &EventHistorySpec::new(vec![intercept_only_spec()])).expect("fit");
    assert_eq!(fit.rank(), 0, "the constant-hazard fixture must be rank zero: {:?}", fit.rank_path);
    let expected = counts.map(events_with_prior);
    for d in 0..3 {
        let fitted = fit.mark_coefficients(d)[0].exp() * exposure;
        assert!((fitted / expected[d] - 1.0).abs() < 1e-3, "mark {d}: fitted at {fitted} events for {}", expected[d]);
    }
    let predictor = predictor_of(&fit, &cohort);
    let rates = predictor.baseline_rates(array![[0.0, 1.0]].view(), 0).expect("baseline rates");
    for d in 0..3 {
        // In events. This model's draws are held to a twentieth of a standard deviation.
        let (shape, shrunk) = (counts[d] + 1.0, exposure / (exposure + strength));
        let (exact, sd) = (shape * shrunk, shape.sqrt() * shrunk);
        let mean = rates[[0, d]] * exposure;
        emit(&format!("[exact rates] mark {d}, {} events: {mean:.4}/E, exact {exact:.4} ± {sd:.4}", counts[d]));
        assert!((mean - expected[d]).abs() < 0.1 * expected[d].sqrt(), "mark {d}: mean rate {mean}/E for {}/E", expected[d]);
        assert!((mean - exact).abs() < 0.6 * sd, "mark {d}: mean rate {mean}/E, exact {exact} ± {sd}");
    }
    let f = constant_hazard_population(&predictor, &[1.0]);
    // The other two marks are absorbing, so it is expected less often than its rate says.
    let (count, sd) = (f.expected_counts[[0, 2]], f.expected_count_sds[[0, 2]]);
    assert!(count > 0.0 && count < rates[[0, 2]], "the unseen mark is expected {count} times");
    assert!(sd > 0.5 * count && sd < 3.0 * count, "the unseen mark's count is {count} ± {sd}");
}

/// Forty people followed for one unit of time, with `counts[d]` of them having mark `d`
/// once. The people of each mark are spread over those of the mark before, and as many
/// people have two marks as would by chance.
fn small_cohort(counts: &[usize]) -> EventHistoryCohort {
    let subjects = 40;
    let steps = [1, 7, 11];
    EventHistoryCohort {
        mark_names: (0..counts.len()).map(|d| format!("m{d}")).collect(),
        mark_kinds: vec![MarkKind::Recurrent; counts.len()],
        covariate_names: vec!["x".to_string()],
        covariate_levels: vec![Vec::new()],
        covariates: Array2::from_shape_fn((subjects, 1), |(s, _)| (s % 2) as f64),
        subjects: (0..subjects)
            .map(|s| SubjectHistory {
                readings: Vec::new(),
                id: format!("s{s}"),
                entry: 0.0,
                exit: 1.0,
                events: (0..counts.len())
                    .filter(|&mark| (steps[mark] * s + 2 * mark) % subjects < counts[mark])
                    .map(|mark| Event { time: (2 * s + 1 + mark) as f64 / (2 * subjects + 3) as f64, mark })
                    .collect(),
                segments: vec![CovariateSegment { start: 0.0, row: s }],
            })
            .collect(),
    }
}

/// The number of events at which Jeffreys' prior has a group fitted that had `events`: the root
/// of `m = events + ½x/(eˣ − 1)`, `x = m/4`. Without an event it is `4 ln(9/8)`.
fn events_with_prior(events: f64) -> f64 {
    (0..100).fold(events + 0.5, |m, _| events + 0.5 * (m / 4.0) / (m / 4.0).exp_m1())
}

/// Small cohorts are fitted, whatever number of events each mark had, each mark as if it were
/// alone, and with no step between one that nobody had and one that somebody did.
#[test]
fn small_cohorts_are_fitted_at_their_event_counts() {
    install_diagnostic_logger();
    let cohorts: [&[usize]; 20] = [
        &[0], &[1], &[2], &[3], &[5], &[8], &[12], &[16], &[20],
        &[0, 0], &[0, 1], &[0, 5], &[0, 30], &[1, 1], &[2, 2], &[5, 5], &[8, 8], &[12, 12], &[30, 30], &[0, 2, 9],
    ];
    let mut wrong = Vec::new();
    for counts in cohorts {
        let mut cohort = small_cohort(counts);
        let outcome = fit_event_history(&mut cohort, &EventHistorySpec::new(vec![intercept_only_spec()]));
        let report = match &outcome {
            Ok(fit) => {
                let fitted: Vec<f64> = (0..counts.len()).map(|d| fit.mark_coefficients(d)[0].exp() * 40.0).collect();
                let near = |(fitted, &count): (&f64, &usize)| (fitted / events_with_prior(count as f64) - 1.0).abs() < 1e-3;
                if fit.rank() != 0 || !fitted.iter().zip(counts).all(near) {
                    wrong.push(counts);
                }
                format!("rank {}, fitted at {fitted:.4?}", fit.rank())
            }
            Err(error) => {
                wrong.push(counts);
                format!("refused: {error}")
            }
        };
        emit(&format!("[small cohort] {counts:?} events: {report}"));
    }
    assert!(wrong.is_empty(), "wrong or refused: {wrong:?}");
}

/// A model of one mark, at a covariate level nobody had it at: the prior counts the level's
/// own rows, whether half of the people are there or one in ten, and in whatever unit the
/// covariate is.
#[test]
fn one_mark_with_a_level_nobody_had_it_at_is_fitted() {
    install_diagnostic_logger();
    let mut wrong = Vec::new();
    for (every, unit) in [(2, 1.0), (2, 10.0), (10, 1.0), (10, 10.0)] {
        let mut cohort = small_cohort(&[20]);
        let at_level = |s: usize| s % every == every - 1;
        for (s, subject) in cohort.subjects.iter_mut().enumerate() {
            cohort.covariates[[s, 0]] = if at_level(s) { unit } else { 0.0 };
            subject.events.retain(|_| !at_level(s));
        }
        let events = cohort.subjects.iter().map(|subject| subject.events.len()).sum::<usize>() as f64;
        let people = 40.0 / every as f64;
        let formula = "linear(x, double_penalty=false)";
        let fit = fit_event_history_formulas(&mut cohort, &[formula], BlockwiseFitOptions::default(), None).expect("fit");
        let beta = fit.mark_coefficients(0);
        let fitted = [beta[0].exp() * (40.0 - people), (beta[0] + unit * beta[1]).exp() * people];
        let expected = [events_with_prior(events), events_with_prior(0.0)];
        emit(&format!("[one mark] 1 in {every} at x = {unit}: rank {}, {events} and 0 events are fitted at {fitted:?}, expected {expected:?}", fit.rank()));
        if fitted.iter().zip(expected).any(|(fitted, expected)| (fitted / expected - 1.0).abs() >= 1e-3) {
            wrong.push((every, unit));
        }
    }
    assert!(wrong.is_empty(), "wrong at {wrong:?}");
}

/// A static factor's loading far beyond the data moves all of a mark's rate to people
/// nobody saw, so a history without events has likelihood one. Between 37 and 39 the
/// rate at the mode is a number too small for full precision.
#[test]
fn a_history_without_events_is_certain_under_a_loading_without_bound() {
    let nodes = subject(&[0.0, 0.5, 1.0], &[0.3, 0.3, 0.4], &[vec![0.0], vec![0.0], vec![0.0]]);
    let gh = GaussHermite::new(9).expect("rule");
    let refused: Vec<String> = (120..=180)
        .map(|k| f64::from(k) / 4.0)
        .filter_map(|loading| {
            let inputs = SubjectInputs {
                log_noise: &[],
                nodes: &nodes,
                eta0: &[-4.0; 3],
                loadings: &[loading],
                rates: &[0.0],
                time_scale: 1.0,
                gh: &gh,
                continuation_gap: 0.0,
                log_normaliser: None,
            };
            match subject_marginal(&inputs, Evaluation::Value) {
                Ok(output) if output.loglik.abs() < 1e-9 => None,
                Ok(output) => Some(format!("{loading}: log-likelihood {}", output.loglik)),
                Err(error) => Some(format!("{loading}: {error}")),
            }
        })
        .collect();
    assert!(refused.is_empty(), "{refused:#?}");
}

/// A covariate level at which nobody had an event, under a term no penalty reaches.
///
/// The two levels share no coefficient but the intercept, so the likelihood sends the
/// effect to minus infinity. Jeffreys' prior counts about half an event at the empty level,
/// and next to nothing at the other ([`events_with_prior`]).
#[test]
fn a_level_without_events_is_fitted_at_half_an_event() {
    install_diagnostic_logger();
    let mut cohort = competing_risks_cohort(66);
    let (mut events, mut exposure) = ([0.0; 2], [0.0; 2]);
    for (at, subject) in cohort.subjects.iter_mut().enumerate() {
        let level = at % 2;
        for segment in &subject.segments {
            cohort.covariates[[segment.row, 0]] = level as f64;
        }
        subject.events.retain(|event| level == 0 || event.mark != 2);
        events[level] += subject.events.iter().filter(|event| event.mark == 2).count() as f64;
        exposure[level] += subject.exit - subject.entry;
    }
    let formula = "linear(x, double_penalty=false)";
    let fit = fit_event_history_formulas(&mut cohort, &[formula], BlockwiseFitOptions::default(), None).expect("fit");
    let predictor = predictor_of(&fit, &cohort);
    let beta = fit.mark_coefficients(2).to_vec();
    let fitted = predictor.baseline_rates(array![[0.0, 1.0], [1.0, 1.0]].view(), 0).expect("baseline rates");
    let counted = [fitted[[0, 2]] * exposure[0], fitted[[1, 2]] * exposure[1]];
    emit(&format!("[empty level] rank {}, {events:?} events: coefficients {beta:?}, mean rates {counted:?} over the exposures", fit.rank()));
    assert!(beta.iter().all(|b| b.abs() < 20.0), "a coefficient ran away: {beta:?}");
    let modes = [beta[0].exp() * exposure[0], (beta[0] + beta[1]).exp() * exposure[1]];
    for (level, had) in [events[0], 0.0].into_iter().enumerate() {
        let own = events_with_prior(had);
        assert!((modes[level] / own - 1.0).abs() < 1e-3, "level {level}: fitted at {} events for {own}", modes[level]);
        assert!((counted[level] - own).abs() < 0.1 * own.sqrt(), "level {level}: {} for {own} events", counted[level]);
    }
    let f = predictor
        .population_forecast(&PopulationForecastRequest {
            start: 0.0,
            horizons: &[1.0],
            future: &[FutureSegment { start: 0.0, covariates: vec![1.0] }],
            stratum: 0,
        })
        .expect("forecast");
    let (count, sd) = (f.expected_counts[[0, 2]], f.expected_count_sds[[0, 2]]);
    assert!(count > 0.0 && sd > 0.5 * count && sd < 3.0 * count, "the empty level's count is {count} ± {sd}");
}

/// The rate of a rare mark has the mean and the standard deviation of its own
/// posterior, whatever the other marks are.
///
/// With `y` events in each of several groups of people, a flat prior on the log-rates
/// and one coefficient per group, the rate of a group is Gamma(`y`) over its exposure:
/// mean `y`, standard deviation `√y`. The coefficients are an intercept and the
/// differences to the first group, so the block's third derivative is not diagonal. The
/// map is integrated on a product rule, no draws. The Gaussian has these means 65, 18
/// and 10 % too high at 1, 3 and 5 events.
#[test]
fn a_rare_rate_has_the_moments_of_its_gamma_posterior() {
    let blocks: [&[f64]; 3] = [&[1.0, 5.0], &[3.0], &[0.5]];
    let widths = blocks.map(|events| events.len());
    let designs = blocks.map(|events| {
        Array2::from_shape_fn((events.len(), events.len()), |(group, j)| f64::from(j == 0 || j == group))
    });
    let starts = [0, 2, 3];
    let mut information = Array2::<f64>::zeros((4, 4));
    let mut inverse = Array2::<f64>::zeros((4, 4));
    for ((events, design), start) in blocks.iter().zip(&designs).zip(starts) {
        // The rates are `exp(X θ)` and `X⁻¹` takes the first group from every other.
        let back = Array2::from_shape_fn(design.dim(), |(j, group)| f64::from(j == group) - f64::from(group == 0 && j > 0));
        for (group, y) in events.iter().enumerate() {
            for (i, j) in (0..events.len()).flat_map(|i| (0..events.len()).map(move |j| (i, j))) {
                information[[start + i, start + j]] += y * design[[group, i]] * design[[group, j]];
                inverse[[start + i, start + j]] += back[[i, group]] * back[[j, group]] / y;
            }
        }
    }
    assert!((information.dot(&inverse) - Array2::<f64>::eye(4)).iter().all(|x| x.abs() < 1e-12));
    let posterior = CoefficientPosterior::of(&inverse, &widths, |along| {
        let mut third = Array2::zeros((4, 4));
        for ((events, design), start) in blocks.iter().zip(&designs).zip(starts).filter(|((events, _), _)| along < events.len()) {
            for (group, y) in events.iter().enumerate() {
                for (i, j) in (0..events.len()).flat_map(|i| (0..events.len()).map(move |j| (i, j))) {
                    third[[start + i, start + j]] -= y * design[[group, along]] * design[[group, i]] * design[[group, j]];
                }
            }
        }
        Ok(third)
    })
    .expect("a posterior");
    let gh = GaussHermite::new(11).expect("rule");
    let (nodes, weights) = &gh.normal_rules[10];
    let mut moments = [[0.0; 2]; 4];
    for flat in 0..11_usize.pow(4) {
        let at = [0, 1, 2, 3].map(|axis| flat / 11_usize.pow(axis) % 11);
        let weight: f64 = at.iter().map(|&i| weights[i]).product();
        let step = posterior.step(&at.map(|i| std::f64::consts::SQRT_2 * nodes[i]).to_vec().into()).expect("a step");
        for ((design, start), first) in designs.iter().zip(starts).zip(starts) {
            let moved = design.dot(&step.slice(ndarray::s![start..start + design.ncols()]));
            for (group, over) in moved.iter().enumerate() {
                moments[first + group][0] += weight * over.exp();
                moments[first + group][1] += weight * (2.0 * over).exp();
            }
        }
    }
    for (events, [first, second]) in blocks.concat().iter().zip(moments) {
        let (mean, sd) = (first * events, (second - first * first).sqrt() * events);
        emit(&format!("[rare rate] {events} events: mean {mean:.4}, sd {sd:.4} for {:.4}", events.sqrt()));
        let bar = if *events < 1.0 { 0.02 } else { 0.005 };
        assert!((mean / events - 1.0).abs() < bar, "{events} events: mean {mean}");
        assert!((sd / events.sqrt() - 1.0).abs() < bar, "{events} events: sd {sd}");
    }
}

/// A mark seen three times over an exposure `E` has the baseline rate its exact posterior
/// expects. In units of `1/E` the rate `m` has the density `m² e^{−m}` times Jeffreys'
/// prior `√(1 − e^{−m/4})`, whose slope is the prior's share in [`events_with_prior`].
/// The Gaussian at the mode expects about 15 % more. The model's draws are held to a
/// twentieth of the standard deviation.
#[test]
fn a_rare_marks_forecast_has_the_mean_of_its_rates_posterior() {
    install_diagnostic_logger();
    let mut cohort = competing_risks_cohort(66);
    let mut seen = 0;
    for subject in &mut cohort.subjects {
        subject.events.retain(|event| {
            seen += usize::from(event.mark == 2);
            event.mark != 2 || seen <= 3
        });
    }
    assert!(seen > 3, "the fixture must have had more than three events");
    let exposure: f64 = cohort.subjects.iter().map(|subject| subject.exit - subject.entry).sum();
    let fit = fit_event_history(&mut cohort, &EventHistorySpec::new(vec![intercept_only_spec()])).expect("fit");
    assert_eq!(fit.rank(), 0, "the constant-hazard fixture must be rank zero: {:?}", fit.rank_path);
    let mode = fit.mark_coefficients(2)[0].exp() * exposure;
    assert!((mode / events_with_prior(3.0) - 1.0).abs() < 1e-3, "fitted at {mode} events");
    let moment = |power: i32| -> f64 {
        (1..60_000).map(|i| f64::from(i) * 1e-3).map(|m| m.powi(power + 2) * (-m).exp() * (-(-m / 4.0).exp_m1()).sqrt()).sum()
    };
    let exact = moment(1) / moment(0);
    let sd = (moment(2) / moment(0) - exact * exact).sqrt();
    let predictor = predictor_of(&fit, &cohort);
    let mean = predictor.baseline_rates(array![[0.0, 1.0]].view(), 0).expect("baseline rates")[[0, 2]] * exposure;
    emit(&format!("[rare mark] {seen} events cut to 3: mean rate {mean:.4}/E, exact {exact:.4} ± {sd:.4}"));
    assert!((mean - exact).abs() < 2.0 * 0.05 * sd, "mean rate {mean}/E, exact {exact}/E");
}

/// A saved predictor forecasts what the fit it came from forecasts, bit for
/// bit, out of an artifact that holds no training record (gam#2966).
///
/// What it can catch is the one thing the artifact does not carry verbatim: the
/// reference population's designs, which are rebuilt from the saved profiles,
/// grid times and frozen specifications. The second fixture is centred, so that
/// every posterior draw evolves the rebuilt population.
#[test]
fn a_saved_predictor_forecasts_what_its_fit_forecasts_2966() {
    install_diagnostic_logger();
    // The reference grid has to span every horizon below: the fixture's
    // integrated terminal hazard of two lands near nine, so the grid runs to
    // sixteen.
    let kinked = kinked_constant_hazard_fit(&[0.0, 4.0, 8.0, 16.0], &[0.0, -0.1, -0.25, -0.4]);
    for (label, (cohort, fit, rates)) in [("prior-centred", constant_hazard_fit()), ("risk-set centred", kinked)] {
        let total_terminal = rates[0] + rates[1];
        let censored = cohort
            .subjects
            .iter()
            .find(|s| s.terminal_event(&cohort.mark_kinds).is_none())
            .expect("a censored subject")
            .clone();
        let horizons: Vec<f64> = [0.5, 1.0, 2.0]
            .iter()
            .map(|h| censored.exit + h / total_terminal)
            .collect();
        let table = Array2::<f64>::zeros((1, cohort.covariates.ncols()));
        let history = SubjectHistory {
            readings: Vec::new(),
            id: censored.id.clone(),
            entry: censored.entry,
            exit: censored.exit,
            events: censored.events.clone(),
            segments: vec![CovariateSegment { start: censored.entry, row: 0 }],
        };
        let request = ForecastRequest {
            history: &history,
            covariates: table.view(),
            horizons: &horizons,
            future: &[],
            stratum: 0,
        };
        let predictor = predictor_of(&fit, &cohort);
        let text = predictor.saved_text().expect("a saved document");
        emit(&format!("[2966 {label}] saved document is {} bytes", text.len()));
        // A serving artifact holds no training participant. The censored
        // subject's own identifier is the one string that would name one.
        assert!(
            !text.contains(&censored.id),
            "the saved document names the training subject {:?}",
            censored.id
        );
        let reloaded = EventHistoryPredictor::from_saved_bytes(text.as_bytes()).expect("a reloaded predictor");
        // The population tier too, which opens at the reference law rather
        // than at a history.
        let population = PopulationForecastRequest {
            start: 0.0,
            horizons: &horizons,
            future: &[FutureSegment { start: 0.0, covariates: vec![0.0] }],
            stratum: 0,
        };
        let bits = |f: super::forecast::Forecast| -> Vec<u64> {
            f.survival
                .iter()
                .chain(&f.survival_sd)
                .chain(&f.survival_error)
                .chain(&f.expected_counts)
                .chain(&f.expected_count_sds)
                .chain(&f.expected_count_errors)
                .map(|value| value.to_bits())
                .collect()
        };
        assert_eq!(
            bits(reloaded.forecast(&request).expect("served forecast")),
            bits(predictor.forecast(&request).expect("history forecast")),
            "{label}: the served forecast differs"
        );
        assert_eq!(
            bits(reloaded.population_forecast(&population).expect("served population")),
            bits(predictor.population_forecast(&population).expect("population forecast")),
            "{label}: the served population forecast differs"
        );
    }
}

/// A payload of another kind, another version, or one whose schema and law
/// disagree is refused, typed, and never migrated (gam#2966).
#[test]
fn a_saved_predictor_refuses_a_payload_it_cannot_rebuild_2966() {
    install_diagnostic_logger();
    let (cohort, fit, _) = constant_hazard_fit();
    let text = EventHistoryPredictor::of(&fit, &cohort)
        .expect("a predictor of the fit")
        .saved_text()
        .expect("a saved document");
    assert!(
        EventHistoryPredictor::from_saved_bytes(text.as_bytes()).is_ok(),
        "the document this fit wrote must load"
    );
    // The envelope names the kind and the version first, so both are one
    // substring each.
    let version = |number: u64| format!("\"version\":{number}");
    let kind = |name: &str| format!("\"kind\":\"{name}\"");
    let (current, next) = (EVENT_HISTORY_MODEL_VERSION, EVENT_HISTORY_MODEL_VERSION + 1);
    for (what, damaged) in [
        ("another version", text.replace(&version(current), &version(next))),
        ("another kind", text.replace(&kind(EVENT_HISTORY_MODEL_KIND), &kind("another"))),
    ] {
        assert_ne!(damaged, text, "the fixture must actually rewrite {what}");
        let refusal = EventHistoryPredictor::from_saved_bytes(damaged.as_bytes())
            .err()
            .unwrap_or_else(|| panic!("a document of {what} must be refused"));
        emit(&format!("[2966 refusal] {what}: {refusal}"));
    }
    // A law that no longer matches its schema: one coefficient too few in the
    // first block, which the rebuilt reference design's width would catch on a
    // centred model and the block arithmetic catches on any.
    let widened = text.replace("\"block_widths\":[1,1,1]", "\"block_widths\":[2,1,1]");
    assert_ne!(widened, text, "the fixture must actually widen a block");
    let refusal = EventHistoryPredictor::from_saved_bytes(widened.as_bytes())
        .err()
        .expect("a document whose blocks and coefficients disagree must be refused");
    emit(&format!("[2966 refusal] widened block: {refusal}"));
}

#[test]
fn forecast_probabilities_are_coherent_under_a_latent_state() {

    install_diagnostic_logger();
    // The loadings are large enough that the evidence buys the direction:
    // the rank is no longer a setting, so a fixture that means to exercise a
    // latent state has to carry one the criterion will pay for.
    let mut cohort = simulate_marked_cohort(
        60,
        4.0,
        &[-1.2, -1.8, -0.5],
        0.4,
        &[1.4, 1.1, 1.2],
        0.5,
        &[MarkKind::Terminal, MarkKind::Once, MarkKind::Recurrent],
        41,
    );
    let mut spec = EventHistorySpec::new(vec![linear_spec()]);
    spec.gauss_hermite_order = 9;
    let started = std::time::Instant::now();
    let fit = fit_event_history(&mut cohort, &spec).expect("fit");
    let predictor = predictor_of(&fit, &cohort);
    emit(&format!(
        "[coherent] {:.1}s order={} refinement={} loadings={:?} rate={}",
        started.elapsed().as_secs_f64(),
        fit.quadrature.gauss_hermite_order,
        fit.quadrature.mesh_refinement,
        fit.loadings.iter().copied().collect::<Vec<_>>(),
        fit.rates.first().copied().unwrap_or(f64::NAN)
    ));
    assert!(
        fit.rank() >= 1,
        "a shared latent state was simulated but the evidence grew no atom: {:?}",
        fit.rank_path
    );
    let horizons_after = [0.5, 1.5, 3.0];
    for subject in cohort.subjects.iter().take(12) {
        if subject.terminal_event(&cohort.mark_kinds).is_some() {
            continue;
        }
        let horizons: Vec<f64> = horizons_after.iter().map(|h| subject.exit + h).collect();
        let f = predictor.forecast(&ForecastRequest {
                covariates: cohort.covariates.view(),
                history: subject,
                horizons: &horizons,
                future: &[],
                stratum: 0,
            })
        .expect("forecast");
        let had_once = subject.events.iter().any(|e| e.mark == 1);
        let mut previous_survival = 1.0;
        let mut previous_counts = vec![0.0; 3];
        for i in 0..horizons.len() {
            let s = f.survival[i];
            assert!(
                (0.0..=1.0).contains(&s) && s <= previous_survival + 1e-12,
                "survival {s}"
            );
            // One terminal mark: its cumulative incidence is 1 − S.
            assert!(
                (f.expected_counts[[i, 0]] - (1.0 - s)).abs() < 1e-4,
                "subject {}: F_terminal {} vs 1 − S {}",
                subject.id,
                f.expected_counts[[i, 0]],
                1.0 - s
            );
            // A once-only mark: a probability, zero if it already fired.
            let once = f.expected_counts[[i, 1]];
            if had_once {
                assert_eq!(once, 0.0);
            } else {
                assert!(
                    (0.0..=1.0 + 1e-9).contains(&once),
                    "first-occurrence probability {once}"
                );
                assert!(
                    once + f.expected_counts[[i, 0]] <= 1.0 + 1e-6,
                    "once + terminal exceeds one"
                );
            }
            for d in 0..3 {
                assert!(f.expected_counts[[i, d]] >= previous_counts[d] - 1e-12);
                previous_counts[d] = f.expected_counts[[i, d]];
            }
            previous_survival = s;
        }
    }
    // A spell that ended in an event carries mark probabilities summing to
    // one over the marks the subject was at risk for. The spell that ends at
    // the exit carries none: no mark fired, so there is no mark to give a
    // probability to, and its own PIT is a censored draw rather than a value
    // the uniform law is asserted of.
    for subject in cohort.subjects.iter().take(12) {
        let spells = predictor.predictive_pit(cohort.covariates.view(), subject, 0).expect("pit");
        for spell in spells.iter() {
            assert!((0.0..=1.0).contains(&spell.pit));
            let sum: f64 = spell.mark_probabilities.iter().sum();
            if spell.observed {
                assert!(!spell.marks.is_empty());
                assert!((sum - 1.0).abs() < 1e-9, "mark probabilities sum to {sum}");
            } else {
                assert_eq!(spell.time, subject.exit);
                assert!(spell.marks.is_empty());
                assert_eq!(sum, 0.0, "a spell with no event has no mark probabilities");
            }
        }
        let observed = spells.iter().filter(|s| s.observed).count();
        assert_eq!(
            observed,
            subject
                .events
                .iter()
                .filter(|e| e.time > subject.entry)
                .count(),
            "one observed spell per event of the window"
        );
    }
}

#[test]
fn the_latent_block_carries_fixed_loading_priors_and_free_rates() {
    // Each atom's loadings carry the prior the evidence chose, held fixed,
    // and its log-rate is an unpenalised structural coordinate.
    let start = atoms_start(vec![0.8, -0.3, 0.1, 0.5], vec![-0.2, 0.9], vec![1.5, -0.4], vec![false, false]);
    let band = (1e-6, 100.0);
    let latent = super::family::latent_block_spec(400, 2, 2, &start, band).expect("latent spec");
    let initial = latent.initial_beta.expect("initial");
    assert_eq!(
        initial.slice(ndarray::s![..4]).to_vec(),
        vec![0.8, -0.3, 0.1, 0.5]
    );
    // The rate coefficients are the chart coordinates of the dimensionless
    // rates: the chart round-trips them.
    for (k, log_rate) in [-0.2_f64, 0.9].iter().enumerate() {
        let rate = super::family::rate_from_chart(band, &initial[4 + k]);
        assert!(
            (rate - log_rate.exp()).abs() < 1e-12 * log_rate.exp(),
            "atom {k}: {rate} vs {}",
            log_rate.exp()
        );
    }
    assert_eq!(latent.penalties.len(), 2, "one loading prior per atom");
    for (k, penalty) in latent.penalties.iter().enumerate() {
        assert_eq!(penalty.fixed_log_lambda(), Some(start.log_lambdas[k]));
        assert_eq!(
            latent.nullspace_dims[k],
            6 - 2,
            "the rates lie in every prior's null space"
        );
    }
    // A rate held at a limit of the mesh's resolution has no coefficient:
    // the block narrows by one and the free rate keeps its slot.
    let held = atoms_start(vec![0.8, -0.3, 0.1, 0.5], vec![-0.2, 0.9], vec![1.5, -0.4], vec![true, false]);
    let latent = super::family::latent_block_spec(400, 2, 2, &held, band).expect("latent spec");
    let initial = latent.initial_beta.expect("initial");
    assert_eq!(initial.len(), 5);
    let rate = super::family::rate_from_chart(band, &initial[4]);
    assert!((rate - 0.9_f64.exp()).abs() < 1e-12 * 0.9_f64.exp());
    assert_eq!(latent.nullspace_dims, vec![3, 3]);
}

/// [`quartic_direction_moments`] as `(ln ∫, E[t²], E[t⁴])`.
fn quartic_moments(mu: f64, information: f64, lambda: f64) -> (f64, f64, f64) {
    let moments = quartic_direction_moments(mu, information, lambda);
    (moments.log_integral, moments.second, moments.fourth)
}

#[test]
fn the_quartic_marginal_is_exact_and_the_empirical_bayes_prior_decides_by_the_mode() {
    // A negligible quartic reduces the marginal to the Gaussian one.
    let (log_integral, second, fourth) = quartic_moments(-3.0, 1e-9, 1.0);
    let sigma2 = 1.0 / 4.0;
    assert!((log_integral - 0.5 * (2.0 * std::f64::consts::PI * sigma2).ln()).abs() < 1e-8);
    assert!((second - sigma2).abs() < 1e-8, "E[t²] {second}");
    assert!(
        (fourth - 3.0 * sigma2 * sigma2).abs() < 1e-8,
        "E[t⁴] {fourth}"
    );
    // At the boundary `λ = μ` the integral is the pure quartic one,
    // `∫ exp(−t⁴/4) dt = Γ(1/4) / √2`, with `E[t²] = 2 Γ(3/4) / Γ(1/4)`.
    let gamma_quarter = 3.625_609_908_221_908_3_f64;
    let gamma_three_quarters = 1.225_416_702_465_177_6_f64;
    let (log_integral, second, _) = quartic_moments(2.0, 1.0, 2.0);
    assert!((log_integral - (gamma_quarter / 2.0_f64.sqrt()).ln()).abs() < 1e-8);
    assert!((second - 2.0 * gamma_three_quarters / gamma_quarter).abs() < 1e-8);

    // One direction: the prior's precision leaves the mode off zero exactly
    // when the standardised score `μ / √J` exceeds `Γ(1/4) / (2 Γ(3/4))`,
    // the value at which the marginal likelihood's slope in `λ` changes sign
    // at `λ = μ`. That threshold is a property of the quartic integral, not a
    // chosen level.
    let information: f64 = 100.0;
    let threshold = gamma_quarter / (2.0 * gamma_three_quarters);
    let quartic = |eigenvalue: f64| DirectionEvidence::Quartic {
        eigenvalue,
        information,
    };
    let below = empirical_bayes_ridge(&[quartic(0.9 * threshold * information.sqrt())])
        .expect("certified empirical-Bayes prior");
    let above = empirical_bayes_ridge(&[quartic(1.1 * threshold * information.sqrt())])
        .expect("certified empirical-Bayes prior");
    emit(&format!("[ridge] below {below:?} above {above:?}"));
    assert!(
        !below.accepted,
        "a score below the quartic threshold keeps the mode at zero"
    );
    assert!(
        above.accepted,
        "a score above the quartic threshold moves the mode off zero"
    );
    assert!(above.log_lambda.exp() < 1.1 * threshold * information.sqrt());
    assert!(above.gain > 0.0 && above.mode_scale > 0.0);
    // A strong direction lands near the Laplace-scale prior `λ = J / μ`.
    let strong = empirical_bayes_ridge(&[quartic(400.0)]).expect("certified empirical-Bayes prior");
    assert!(strong.accepted);
    assert!(
        (strong.log_lambda - (information / 400.0).ln()).abs() < 0.2,
        "{strong:?}"
    );
    assert!(
        strong.gain > 300.0,
        "the evidence of a 400-nat direction: {}",
        strong.gain
    );
    // No positive direction: no finite prior raises the evidence.
    let none = empirical_bayes_ridge(&[quartic(-5.0), quartic(-40.0)])
        .expect("certified empirical-Bayes prior");
    assert!(!none.accepted && none.log_lambda.is_infinite() && none.gain == 0.0);
    // Other directions charge their Occam factor: the same strong direction
    // beside three strongly negative ones is still accepted, and a marginal
    // one beside them is not.
    let beside = empirical_bayes_ridge(&[
        quartic(400.0),
        quartic(-300.0),
        quartic(-300.0),
        quartic(-300.0),
    ])
    .expect("certified empirical-Bayes prior");
    assert!(beside.accepted);
    let marginal = empirical_bayes_ridge(&[
        quartic(1.1 * threshold * information.sqrt()),
        quartic(-300.0),
        quartic(-300.0),
    ])
    .expect("certified empirical-Bayes prior");
    emit(&format!("[ridge] marginal beside negatives {marginal:?}"));
    assert!(!marginal.accepted);

    // An exact profile sampled from the quartic itself, with its slopes, is
    // integrated by the interpolant to the same marginal, moments and
    // prior as the closed-form quartic route.
    let (mu, j) = (400.0, information);
    let mode = (mu / j).sqrt();
    let step = mode / 8.0;
    let (mut points, mut values, mut slopes) = (vec![0.0], vec![0.0], vec![0.0]);
    let mut t = 0.0;
    loop {
        t += step;
        let value = 0.5 * mu * t * t - 0.25 * j * t * t * t * t;
        points.push(t);
        values.push(value);
        slopes.push(mu * t - j * t * t * t);
        if t > mode && value < mu * mu / (4.0 * j) - 40.0 {
            break;
        }
    }
    let exact = DirectionEvidence::Sampled(DirectionProfile {
        points,
        values,
        slopes,
    });
    let from_profile = empirical_bayes_ridge(&[exact]).expect("certified empirical-Bayes prior");
    emit(&format!(
        "[ridge] quartic {strong:?} profile {from_profile:?}"
    ));
    assert!(from_profile.accepted);
    assert!(
        (from_profile.log_lambda - strong.log_lambda).abs() < 1e-3,
        "{from_profile:?} vs {strong:?}"
    );
    assert!((from_profile.gain - strong.gain).abs() < 1e-2 * strong.gain);
    assert!((from_profile.mode_scale - strong.mode_scale).abs() < 1e-3);
}

/// Every empirical-Bayes prior is either a stationary point `opt` certifies
/// on the exact profile, with a positive gain, or the refusal `λ = ∞` with
/// no gain. A positive first direction beside negative ones whose Occam
/// factors outweigh it has its infimum at `λ → ∞`: the hand-rolled secant
/// this replaced stopped at a finite `ρ` there once the slope fell under a
/// seed-relative tolerance and reported that finite prior with a negative
/// gain. A profile whose value carries more rounding than that tolerance
/// (a small minimum among large channel magnitudes) must still certify.
#[test]
fn the_empirical_bayes_prior_is_a_certified_minimum_or_a_refusal() {
    let quartic = |eigenvalue: f64, information: f64| DirectionEvidence::Quartic {
        eigenvalue,
        information,
    };
    let assert_certified_or_refused = |directions: &[DirectionEvidence]| {
        let ridge = empirical_bayes_ridge(directions).unwrap_or_else(|error| {
            panic!("{directions:?} has no certified empirical-Bayes prior: {error}")
        });
        if ridge.log_lambda.is_infinite() {
            assert!(
                ridge.log_lambda > 0.0 && ridge.gain == 0.0 && !ridge.accepted,
                "{directions:?}: a refusal is λ = ∞ with no gain, got {ridge:?}"
            );
            return ridge;
        }
        let (sample, _) = ridge_profile(directions, ridge.log_lambda);
        let verdict = opt::newton_decrement_verdict(
            sample
                .hessian
                .as_ref()
                .expect("the profile has an exact curvature"),
            &sample.gradient,
            None,
            sample
                .decrement_bands
                .as_ref()
                .expect("the profile carries its rounding bands"),
        );
        assert!(
            verdict.is_certified(),
            "{directions:?}: the prior {ridge:?} is not certified stationary: {verdict:?}"
        );
        assert!(
            ridge.gain > 0.0 && ridge.gain == -sample.value,
            "{directions:?}: a finite prior buys evidence, got {ridge:?}"
        );
        ridge
    };

    let outweighed = assert_certified_or_refused(&[
        quartic(0.087_776_022_525_470_23, 0.071_663_948_857_696_47),
        quartic(-42.451_280_621_543_155, 24.034_589_866_078_31),
        quartic(-27.985_945_809_076_46, 0.280_927_402_614_955),
        quartic(-309.233_908_949_846_35, 1_158.957_268_798_450_5),
    ]);
    assert!(outweighed.log_lambda.is_infinite(), "{outweighed:?}");

    // The minimum `c ≈ −0.904` sits among channels of magnitude about 7.5,
    // so the value's rounding exceeds `√ε` of the seed's slope scale.
    let resolved = assert_certified_or_refused(&[
        quartic(43.258, 73.916),
        quartic(-404.07, 8.53),
        quartic(-37.0, 1.56),
        quartic(-0.1265, 1.18e-4),
        quartic(-2.64, 0.163),
    ]);
    assert!(
        resolved.accepted && resolved.log_lambda.is_finite(),
        "{resolved:?}"
    );

    // A deterministic sweep over strengths, informations and ranks.
    let mut state: u64 = 7;
    let mut uniform = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut certified, mut refused) = (0usize, 0usize);
    for _ in 0..3000 {
        let rank = 1 + (uniform() * 5.0) as usize;
        let directions: Vec<DirectionEvidence> = (0..rank)
            .map(|i| {
                let information = 10f64.powf(uniform() * 8.0 - 4.0);
                let strength = if i == 0 {
                    uniform() * 6.0
                } else {
                    uniform() * 12.0 - 10.0
                };
                quartic(
                    strength * information.sqrt() * 10f64.powf(uniform() * 2.0),
                    information,
                )
            })
            .collect();
        if assert_certified_or_refused(&directions)
            .log_lambda
            .is_infinite()
        {
            refused += 1;
        } else {
            certified += 1;
        }
    }
    emit(&format!(
        "[ridge] sweep certified {certified} refused {refused}"
    ));
    assert!(certified > 0 && refused > 0);
}

/// A sampled profile's evidence tends to the current rank's `c = 0` as the
/// prior pins the loading to zero, however coarse its sampling. Its
/// likelihood integral is a trapezoidal rule of fixed spacing `h`; once the
/// prior's width `λ^{−1/2}` falls below `h` that rule collapses onto the
/// node at zero, and the prior's normaliser must be formed by the same rule
/// or the ratio reads `c ≈ −½ ln(λh²/2π)`, falling without bound: the
/// search then ran to `ρ → ∞` and ended at the trust region's floor, so a
/// fit with such a proposal failed instead of refusing the atom. The
/// derivatives are the exact ones of that value, tail included.
#[test]
fn a_sampled_profile_normalises_its_prior_by_its_own_rule() {
    let profile = |mu: f64, j: f64, per_mode: f64, reach: f64| {
        let mode = (mu / j).sqrt();
        let step = mode / per_mode;
        let (mut points, mut values, mut slopes) = (vec![0.0], vec![0.0], vec![0.0]);
        let mut t = 0.0;
        while t < reach * mode {
            t += step;
            points.push(t);
            values.push(0.5 * mu * t * t - 0.25 * j * t * t * t * t);
            slopes.push(mu * t - j * t * t * t);
        }
        DirectionEvidence::Sampled(DirectionProfile {
            points,
            values,
            slopes,
        })
    };
    let information: f64 = 100.0;
    let gamma_quarter = 3.625_609_908_221_908_3_f64;
    let gamma_three_quarters = 1.225_416_702_465_177_6_f64;
    let threshold = gamma_quarter / (2.0 * gamma_three_quarters) * information.sqrt();
    for (mu, per_mode, reach) in [
        (400.0, 1.0, 2.0),
        (400.0, 0.25, 2.0),
        (1.1 * threshold, 1.0, 3.0),
        (0.9 * threshold, 0.5, 3.0),
        (2.0, 1.0, 6.0),
    ] {
        let directions = [
            profile(mu, information, per_mode, reach),
            DirectionEvidence::Quartic {
                eigenvalue: -30.0,
                information: 5.0,
            },
        ];
        // The limit: at a prior far narrower than the spacing the value is
        // within its own rounding of zero, not tens of nats below it.
        let (pinned, _) = ridge_profile(&directions[..1], 80.0);
        let band = pinned.decrement_bands.as_ref().expect("bands").objective;
        assert!(
            pinned.value.abs() <= band,
            "mu {mu}: c(ρ = 80) = {} outside its band {band}",
            pinned.value
        );
        // The slope and curvature are the value's.
        for rho in [-4.0, 0.0, 3.0, 8.0, 14.0] {
            let at = |r: f64| ridge_profile(&directions, r).0;
            let step = 1e-5;
            let (lo, mid, hi) = (at(rho - step), at(rho), at(rho + step));
            let slope = (hi.value - lo.value) / (2.0 * step);
            let curvature = (hi.gradient[0] - lo.gradient[0]) / (2.0 * step);
            let scale = 1.0 + mid.gradient[0].abs();
            assert!(
                (slope - mid.gradient[0]).abs() < 1e-5 * scale,
                "mu {mu} ρ {rho}: slope {} vs difference {slope}",
                mid.gradient[0]
            );
            let hessian = mid.hessian.as_ref().expect("curvature")[[0, 0]];
            assert!(
                (curvature - hessian).abs() < 1e-5 * (1.0 + hessian.abs()),
                "mu {mu} ρ {rho}: curvature {hessian} vs difference {curvature}"
            );
        }
        // And the search ends at a certified prior or refuses the atom.
        for directions in [&directions[..1], &directions[..]] {
            let ridge = empirical_bayes_ridge(directions).unwrap_or_else(|error| {
                panic!("mu {mu} per_mode {per_mode}: no certified prior: {error}")
            });
            emit(&format!(
                "[ridge] sampled mu {mu} per_mode {per_mode} ranks {} {ridge:?}",
                directions.len()
            ));
            assert!(
                ridge.log_lambda.is_infinite() == (ridge.gain == 0.0),
                "{ridge:?}"
            );
        }
    }
}

#[test]
fn a_censored_tail_is_a_spell_and_the_distance_is_read_off_the_kaplan_meier_curve() {
    install_diagnostic_logger();
    // One terminal mark with a constant hazard, observed over a follow-up
    // short against it: most subjects are censored. Under the fitted model
    // the event PITs alone are uniform on `[0, 1 − e^{−λc}]`, not on
    // `[0, 1]`, so their Kolmogorov–Smirnov distance from the uniform law
    // sits near `e^{−λc}` however right the model is. The Kaplan–Meier
    // distance over event and censored spells has no such floor.
    let mut cohort = simulate_marked_cohort(
        400,
        1.0,
        &[-2.3],
        0.0,
        &[0.0],
        1.0,
        &[MarkKind::Terminal],
        77,
    );
    let spec = EventHistorySpec::new(vec![intercept_only_spec()]);
    let fit = fit_event_history(&mut cohort, &spec).expect("intercept-only fit");
    let predictor = predictor_of(&fit, &cohort);
    let mut spells: Vec<SpellPit> = Vec::new();
    for subject in &cohort.subjects {
        let pits = predictor.predictive_pit(cohort.covariates.view(), subject, 0).expect("pit");
        assert_eq!(
            pits.len(),
            1,
            "one spell per subject: its death, or its censored tail"
        );
        let spell = &pits[0];
        assert_eq!(
            spell.observed,
            subject.terminal_event(&cohort.mark_kinds).is_some()
        );
        assert_eq!(spell.time, subject.exit);
        spells.extend(pits);
    }
    let events: Vec<f64> = spells
        .iter()
        .filter(|s| s.observed)
        .map(|s| s.pit)
        .collect();
    let censored = spells.iter().filter(|s| !s.observed).count();
    assert!(
        censored > 300 && events.len() > 20,
        "{censored} censored subjects and {} events",
        events.len()
    );
    let event_only = kolmogorov_smirnov_uniform(&events).expect("events");
    let overall = pit_uniform_distance(&spells).expect("spells");
    let rate = fit.mark_coefficients(0)[0].exp();
    let floor = (-rate).exp();
    emit(&format!(
        "[pit] rate {rate:.4}: event-only KS {event_only:.3} (floor e^{{−λc}} = {floor:.3}), Kaplan–Meier distance {overall:.3}"
    ));
    assert!(
        event_only > floor - 0.1,
        "the event-only distance {event_only} must sit at its censoring floor {floor}"
    );
    assert!(
        overall < 0.1,
        "the Kaplan–Meier distance {overall} of a correctly specified model must be at sampling size"
    );
}

/// Kolmogorov–Smirnov distance of an uncensored PIT sample from the uniform
/// law, or `None` for an empty sample: the classical comparator that
/// `pit_uniform_distance` must reduce to when nothing is censored.
fn kolmogorov_smirnov_uniform(pits: &[f64]) -> Option<f64> {
    if pits.is_empty() {
        return None;
    }
    let mut sorted = pits.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len() as f64;
    let mut distance = 0.0_f64;
    for (i, &u) in sorted.iter().enumerate() {
        let lower = i as f64 / n;
        let upper = (i + 1) as f64 / n;
        distance = distance.max((u - lower).abs()).max((upper - u).abs());
    }
    Some(distance)
}

#[test]
fn the_pit_distance_is_the_kaplan_meier_gap_and_reduces_to_kolmogorov_smirnov_without_censoring() {
    let spell = |pit: f64, observed: bool| SpellPit {
        time: 0.0,
        observed,
        pit,
        marks: Vec::new(),
        mark_probabilities: Vec::new(),
    };
    let uncensored = [0.1, 0.35, 0.6, 0.8];
    let spells: Vec<SpellPit> = uncensored.iter().map(|&u| spell(u, true)).collect();
    let general = pit_uniform_distance(&spells).expect("spells");
    let classical = kolmogorov_smirnov_uniform(&uncensored).expect("values");
    assert!(
        (general - classical).abs() < 1e-12,
        "{general} vs {classical}"
    );
    assert!((classical - 0.2).abs() < 1e-12);
    // By hand: events at 0.2 and 0.6 with a censoring at 0.4. The estimate
    // steps to 1/3 at 0.2 (three at risk), stays there past the censoring,
    // and steps to 1 at 0.6 (one at risk): the largest gap is 1 − 0.6.
    let spells = vec![spell(0.2, true), spell(0.4, false), spell(0.6, true)];
    let distance = pit_uniform_distance(&spells).expect("spells");
    assert!((distance - 0.4).abs() < 1e-12, "{distance}");
    // Censored spells alone: the estimate never rises, so the gap at the
    // end of the covered range is the largest value itself.
    let spells = vec![spell(0.3, false), spell(0.5, false)];
    assert!((pit_uniform_distance(&spells).expect("spells") - 0.5).abs() < 1e-12);
    assert!(pit_uniform_distance(&[]).is_none());
}

#[test]
fn a_prefix_forecast_sees_only_what_was_known_at_the_cutoff() {
    install_diagnostic_logger();
    let mut cohort = competing_risks_cohort(64);
    let spec = EventHistorySpec::new(vec![intercept_only_spec()]);
    let fit = fit_event_history(&mut cohort, &spec).expect("fit");
    let predictor = predictor_of(&fit, &cohort);
    let kinds = cohort.mark_kinds.clone();
    let cutoff = 2.0;
    let subject = cohort
        .subjects
        .iter()
        .find(|s| {
            s.exit > 3.0
                && s.events.iter().any(|e| e.time > cutoff && e.time < s.exit)
                && s.terminal_event(&kinds).is_none()
        })
        .expect("a subject still under follow-up with records after the cutoff");
    let prefix = subject.prefix(cutoff, &kinds).expect("prefix");
    assert_eq!(prefix.exit, cutoff);
    assert!(prefix.events.iter().all(|e| e.time <= cutoff));
    assert!(prefix.events.len() < subject.events.len());
    let horizons = [2.5, 3.0];
    let from_prefix = predictor.forecast(&ForecastRequest {
            covariates: cohort.covariates.view(),
            history: &prefix,
            horizons: &horizons,
            future: &[],
            stratum: 0,
        })
    .expect("forecast from the prefix");
    // Records appended after the cutoff change nothing about the prefix.
    let mut extended = subject.clone();
    extended.events.push(Event { time: 2.7, mark: 2 });
    extended.events.sort_by(|a, b| a.time.total_cmp(&b.time));
    let again = predictor.forecast(&ForecastRequest {
            covariates: cohort.covariates.view(),
            history: &extended.prefix(cutoff, &kinds).expect("prefix"),
            horizons: &horizons,
            future: &[],
            stratum: 0,
        })
    .expect("forecast from the extended prefix");
    assert_eq!(from_prefix.survival, again.survival);
    assert_eq!(from_prefix.expected_counts, again.expected_counts);
    // The prefix as a history of its own, carrying its own covariate row,
    // forecasts the same: the training cohort's rows are not consulted.
    let row = cohort
        .covariates
        .row(subject.segments[0].row)
        .to_owned()
        .insert_axis(Axis(0));
    let mut own = prefix.clone();
    for segment in &mut own.segments {
        segment.row = 0;
    }
    let standalone = predictor.forecast(&ForecastRequest {
            history: &own,
            covariates: row.view(),
            horizons: &horizons,
            future: &[],
            stratum: 0,
        })
    .expect("forecast_history");
    for h in 0..horizons.len() {
        assert!((standalone.survival[h] - from_prefix.survival[h]).abs() < 1e-12);
        for d in 0..3 {
            assert!(
                (standalone.expected_counts[[h, d]] - from_prefix.expected_counts[[h, d]]).abs()
                    < 1e-12
            );
        }
    }
    // A row table of the wrong width is refused.
    let wide = Array2::<f64>::zeros((1, 2));
    assert!(
        predictor.forecast(&ForecastRequest {
                history: &own,
                covariates: wide.view(),
                horizons: &horizons,
                future: &[],
                stratum: 0,
            })
        .is_err()
    );
    // A cutoff past the exit would fabricate exposure for someone still under
    // follow-up, and is refused; a cutoff at or before the entry leaves
    // nothing to condition on.
    assert!(
        subject.prefix(subject.exit + 1.0, &kinds).is_err(),
        "a cutoff after the exit of a censored subject must be refused"
    );
    assert!(subject.prefix(subject.entry, &kinds).is_err());
    // A subject whose follow-up a terminal event ended by the cutoff is
    // returned whole, and its forecast is the certainty it deserves.
    let dead = cohort
        .subjects
        .iter()
        .find(|s| s.terminal_event(&kinds).is_some() && s.exit < 3.0)
        .expect("a subject with a terminal event before 3.0");
    // Someone whose follow-up a terminal event ended is different: nothing
    // more could have been observed after it, so a later cutoff is not a
    // claim about unobserved time and the history is returned whole.
    let whole = dead
        .prefix(3.0, &kinds)
        .expect("a completed history is returned whole");
    assert_eq!(whole, *dead);
    assert_eq!(
        dead.prefix(dead.exit + 5.0, &kinds)
            .expect("a death is the end of the record"),
        *dead
    );
    assert_eq!(
        dead.prefix(dead.exit, &kinds)
            .expect("prefix at its own exit"),
        *dead
    );
    let zero = predictor.forecast(&ForecastRequest {
            covariates: cohort.covariates.view(),
            history: &whole,
            horizons: &[dead.exit + 1.0],
            future: &[],
            stratum: 0,
        })
    .expect("forecast of a subject whose follow-up ended");
    assert_eq!(zero.survival, vec![0.0]);
}

#[test]
fn per_mark_formulas_give_each_mark_its_own_terms() {
    install_diagnostic_logger();
    let mut cohort = competing_risks_cohort(65);
    let fit = fit_event_history_formulas(
        &mut cohort,
        &["x", "1", "x"],
        BlockwiseFitOptions::default(),
        None,
    )
    .expect("fit with one formula per mark");
    assert_eq!(fit.mark_coefficients(0).len(), 2, "intercept and x");
    assert_eq!(fit.mark_coefficients(1).len(), 1, "intercept alone");
    assert_eq!(fit.mark_coefficients(2).len(), 2);
    assert!(
        fit.inference_notes.advisories.is_empty(),
        "formulas the data supports record no advisory: {:?}",
        fit.inference_notes
    );
    let refused =
        fit_event_history_formulas(&mut cohort, &["x", "1"], BlockwiseFitOptions::default(), None)
            .err()
            .expect("two formulas for three marks must be refused");
    assert!(refused.to_string().contains("one per mark"), "{refused}");
}

/// Independent continuous-time solution: invert the lognormal Laplace
/// transform at S(t)=exp(-b t). No temporal recurrence is shared with production.
fn static_frailty_reference(eta0: f64, loading: f64, times: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let points = 2001;
    let step = 18.0 / (points - 1) as f64;
    let activity: Vec<f64> = (0..points).map(|i| (loading * (-9.0 + step * i as f64)).exp()).collect();
    let phi: Vec<f64> = (0..points).map(|i| (-0.5 * (-9.0 + step * i as f64).powi(2)).exp()).collect();
    let total: f64 = phi.iter().sum();
    let mass = |h: f64| -> f64 { activity.iter().zip(&phi).map(|(r, p)| p * (-h * r).exp()).sum::<f64>() / total };
    let mut normalisers = Vec::new();
    let mut masses = Vec::new();
    for &t in times {
        let target = (-eta0.exp() * t).exp();
        let mut upper = 1.0;
        while mass(upper) > target { upper *= 2.0; }
        let mut lower = 0.0;
        for _ in 0..55 {
            let middle = 0.5 * (lower + upper);
            if mass(middle) > target { lower = middle; } else { upper = middle; }
        }
        let h = 0.5 * (lower + upper);
        let tilted: f64 = activity.iter().zip(&phi).map(|(r, p)| p * r * (-h * r).exp()).sum::<f64>() / total;
        normalisers.push((tilted / target).ln());
        masses.push(target.ln());
    }
    (normalisers, masses)
}

#[test]
fn the_risk_set_normaliser_matches_an_independent_quadrature_of_the_population() {
    install_diagnostic_logger();
    // A single first-occurrence mark, a static frailty, a constant baseline:
    // the case an independent one-dimensional quadrature settles exactly.
    let eta0_value = -1.2_f64;
    let loading = 0.9_f64;
    let horizon = 6.0_f64;
    let nodes = 481;
    let times: Vec<f64> = (0..nodes)
        .map(|n| horizon * n as f64 / (nodes - 1) as f64)
        .collect();
    let gaps: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
    let grid = ReferenceGrid { times: times.clone(), gaps };
    let gh = GaussHermite::new(15).expect("quadrature");
    let eta0 = vec![eta0_value; nodes];
    let out = stratum_normalisers(
        &grid,
        &eta0,
        &[loading],
        &[1e-6],
        1.0,
        &gh,
        &[MarkKind::Once],
        1,
    )
    .expect("reference population");
    let (expected, expected_mass) =
        static_frailty_reference(eta0_value, loading, &times);
    let gap = out
        .log_normaliser
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    emit(&format!(
        "[preserve] log M at t=0 {:.6} (independent {:.6}), at t={horizon} {:.6} (independent {:.6}); largest gap {gap:.2e}",
        out.log_normaliser[0],
        expected[0],
        out.log_normaliser[nodes - 1],
        expected[nodes - 1]
    ));
    // At time zero the risk set is the whole population, where the normaliser
    // is the stationary prior's own `½a²`.
    assert!(
        (out.log_normaliser[0] - 0.5 * loading * loading).abs() < 1e-9,
        "at the first node the risk set is everybody: {} vs {}",
        out.log_normaliser[0],
        0.5 * loading * loading
    );
    // And it falls from there: the survivors are the low-activity half.
    assert!(
        out.log_normaliser[nodes - 1] < out.log_normaliser[0] - 0.15,
        "the normaliser must fall as the risk set selects: {:?}",
        &out.log_normaliser[..3]
    );
    assert!(
        gap < 5e-5,
        "largest gap from the independent quadrature is {gap}"
    );

    // The theorem the centring exists for: the marginal survival of the
    // reference population is exactly the integral of its own baseline. Under
    // the stationary prior's constant centring it is not — the survivors are
    // selected, and the population outlives its baseline.
    let claimed = (-horizon * eta0_value.exp()).exp();
    let realised = out.log_risk_mass[nodes - 1].exp();
    let independent = expected_mass[nodes - 1].exp();
    emit(&format!(
        "[preserve] marginal survival: risk-set centred {realised:.6}, independent quadrature {independent:.6}, exp(−∫e^{{η⁰}}) {claimed:.6}"
    ));
    assert!(
        (realised - claimed).abs() < 5e-3,
        "risk-set centred survival {realised} against exp(−∫e^{{η⁰}}) {claimed}"
    );
    assert!(
        (independent - claimed).abs() < 5e-3,
        "{independent} vs {claimed}"
    );
    // The prior-centred model, same baseline and loading, survives above it.
    let prior_centred: f64 = {
        let points = 2001;
        let step = 18.0 / (points - 1) as f64;
        let (mut mass, mut total) = (0.0, 0.0);
        for i in 0..points {
            let z = -9.0 + step * i as f64;
            let phi = (-0.5 * z * z).exp();
            let rate = (eta0_value - 0.5 * loading * loading + loading * z).exp();
            mass += phi * (-horizon * rate).exp();
            total += phi;
        }
        mass / total
    };
    emit(&format!(
        "[preserve] the same model centred on the prior survives {prior_centred:.6}"
    ));
    assert!(
        prior_centred > claimed + 0.02,
        "prior centring must leave the population outliving its baseline: {prior_centred} vs {claimed}"
    );
}

#[test]
fn without_loadings_the_two_centrings_are_the_same_model() {
    let nodes = 9;
    let times: Vec<f64> = (0..nodes).map(|n| n as f64 * 0.5).collect();
    let gaps: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
    let grid = ReferenceGrid {
        times,
        gaps,
    };
    let gh = GaussHermite::new(9).expect("quadrature");
    let eta0: Vec<f64> = (0..nodes * 2).map(|i| -1.0 - 0.01 * i as f64).collect();
    let out = stratum_normalisers(
        &grid,
        &eta0,
        &[0.0, 0.0],
        &[0.5],
        1.0,
        &gh,
        &[MarkKind::Once, MarkKind::Terminal],
        1,
    )
    .expect("reference population");
    let largest = out
        .log_normaliser
        .iter()
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    assert!(
        largest < 1e-12,
        "a latent term with no loadings needs no normaliser: {largest}"
    );
    assert_eq!(
        out.masks, 2,
        "a once-only mark and a terminal one have different risk sets"
    );
}

#[test]
fn every_mark_kind_gets_the_risk_set_its_kind_defines() {
    let (masks, of_mark) = killing_masks(&[
        MarkKind::Once,
        MarkKind::Recurrent,
        MarkKind::Terminal,
        MarkKind::Once,
    ]);
    // A recurrent mark and a terminal one are both at risk while alive, so
    // they share the living's killing; each once-only mark adds itself.
    assert_eq!(
        of_mark[1], of_mark[2],
        "recurrent and terminal share the living's risk set"
    );
    assert_ne!(of_mark[0], of_mark[1]);
    assert_ne!(
        of_mark[0], of_mark[3],
        "two once-only marks leave at different times"
    );
    assert_eq!(masks.len(), 3);
    assert_eq!(masks[of_mark[1]], vec![false, false, true, false]);
    assert_eq!(masks[of_mark[0]], vec![true, false, true, false]);
}

#[test]
fn a_risk_set_centred_fit_reads_its_baseline_as_the_marginal_incidence() {
    install_diagnostic_logger();
    // Two first-occurrence marks sharing one frailty. Two of them, because a
    // frailty is identified across marks: in a single-mark cohort its only
    // signature is a marginal rate that falls with time, which a baseline
    // free to follow time already explains, and the evidence rightly buys no
    // atom. With two marks the shared over-dispersion is visible and the
    // baselines stay free.
    //
    // The population's incidence among those still at risk falls — the
    // survivors are the low activities — so the claim to check is that the
    // fitted `exp(η⁰(t))` tracks that falling curve, which is what the
    // risk-set centring says the baseline is. The stationary prior's centring
    // reads the same surface as a rate over the cohort as it started, above
    // the later risk sets' rate.
    let follow_up = 5.0_f64;
    let mut cohort = simulate_marked_cohort(
        600,
        follow_up,
        &[-1.3, -1.5],
        0.0,
        &[0.9, 0.8],
        0.05,
        &[MarkKind::Once, MarkKind::Once],
        4242,
    );
    // The empirical hazard among those at risk, in bins of one time unit.
    let bins = 5usize;
    let width = follow_up / bins as f64;
    let mut bin_events = vec![0.0; bins];
    let mut bin_exposure = vec![0.0; bins];
    for subject in &cohort.subjects {
        // The first mark's own risk set: it stops accruing when that mark
        // fires, whatever the other mark did.
        let stop = subject
            .events
            .iter()
            .filter(|e| e.mark == 0 && e.time > subject.entry)
            .map(|e| e.time)
            .fold(subject.exit, f64::min);
        for (b, (events, exposure)) in bin_events
            .iter_mut()
            .zip(bin_exposure.iter_mut())
            .enumerate()
        {
            let (left, right) = (b as f64 * width, (b + 1) as f64 * width);
            *exposure += (stop.min(right) - subject.entry.max(left)).max(0.0);
            *events += subject
                .events
                .iter()
                .filter(|e| {
                    e.mark == 0 && e.time > subject.entry && e.time >= left && e.time < right
                })
                .count() as f64;
        }
    }
    let empirical: Vec<f64> = bin_events
        .iter()
        .zip(bin_exposure.iter())
        .map(|(e, x)| e / x)
        .collect();

    // A baseline free to follow time, so the model can express a falling
    // marginal rate; an intercept alone would assert a constant one, which a
    // selected risk set does not have.
    let mut spec = EventHistorySpec::new(Vec::new());
    let rows = design_rows(&cohort, spec.quadrature_order).expect("design rows");
    spec.covariates = vec![
        super::formula::covariate_spec_from_formula(
            "s(time)",
            rows.view(),
            &cohort,
            &mut FitNotes::default(),
        )
        .expect("baseline formula"),
    ];
    let prior_centred = fit_event_history(&mut cohort, &spec).expect("prior-centred fit");
    spec.reference = Some(ReferenceStrata::single(0, cohort.subjects.len()));
    let centred = fit_event_history(&mut cohort, &spec).expect("risk-set centred fit");

    // The fitted baseline in each bin: the mean of `exp(η⁰)` over the
    // training nodes that fall in it.
    let fitted_in_bins = |fit: &EventHistoryFit| -> Vec<f64> {
        let eta = &fit.fit.block_states[0].eta;
        let mut total = vec![0.0; bins];
        let mut count = vec![0.0; bins];
        for subject in &fit.nodes.subjects {
            for (n, &t) in subject.times.iter().enumerate() {
                let b = ((t / width) as usize).min(bins - 1);
                total[b] += eta[subject.first_row + n].exp();
                count[b] += 1.0;
            }
        }
        total.iter().zip(count.iter()).map(|(t, c)| t / c).collect()
    };
    let centred_rate = fitted_in_bins(&centred);
    let prior_rate = fitted_in_bins(&prior_centred);
    emit(&format!(
        "[preserve] rank {} rounds {:?}\n  empirical hazard among those at risk {empirical:.4?}\n  risk-set centred baseline          {centred_rate:.4?}\n  prior centred baseline             {prior_rate:.4?}",
        centred.rank(),
        centred.reference_refinements
    ));
    assert!(
        centred.rank() > 0,
        "the fixture must buy a latent direction for the centrings to differ"
    );
    assert!(
        !centred.reference_refinements.is_empty(),
        "a risk-set centred fit must have refreshed its normaliser at least once"
    );
    assert!(centred.reference_certificate.is_some_and(|certificate| certificate <= spec.quadrature_tolerance));
    let reevaluated = centred.family.refresh_normaliser(&centred.fit.block_states).unwrap();
    assert_eq!(centred.centring.as_ref().unwrap().log_normaliser, reevaluated.log_normaliser);
    assert_eq!(centred.centring.as_ref().unwrap().log_risk_mass, reevaluated.log_risk_mass);
    assert!(
        !centred.centring.as_ref().unwrap().log_risk_mass.is_empty() && centred.centring.as_ref().unwrap().masks > 0,
        "the fit must publish the reference population's own risk mass"
    );
    // The empirical hazard falls over follow-up, which is the selection the
    // centring exists to account for.
    assert!(
        empirical[bins - 1] < 0.8 * empirical[0],
        "the fixture's risk set must be visibly selected: {empirical:?}"
    );
    // The centred baseline tracks it, bin by bin, within the sampling error
    // of a rate from that bin's own events.
    for b in 0..bins {
        let tolerance = 4.0 / bin_events[b].sqrt();
        let relative = (centred_rate[b] - empirical[b]).abs() / empirical[b];
        assert!(
            relative < tolerance,
            "bin {b}: risk-set centred baseline {} against the empirical hazard {} (relative {relative} over {tolerance}, {} events)",
            centred_rate[b],
            empirical[b],
            bin_events[b]
        );
    }
    // The prior's centring reads the same surface as a rate over the cohort
    // as it started, so in the late bins it sits above the risk set's own.
    assert!(
        prior_rate[bins - 1] > centred_rate[bins - 1],
        "the prior's centring must sit above the late risk set's rate: {} vs {}",
        prior_rate[bins - 1],
        centred_rate[bins - 1]
    );
}

#[test]
fn finite_combined_log_rate_preserves_value_and_derivatives() {
    use super::marginal::node_likelihood;
    let like = OneSeed::seed(0.0, [0.0]);
    let grid = Grid::new(&GaussHermite::new(3).unwrap(),
        vec![like.constant_like(800.0)], vec![like.constant_like(1.0)], vec![0], &like);
    let value = node_likelihood(&grid, &[like.constant_like(-800.0)],
        &[Rows::seed(1.0, [1.0])], &[0.0], &[1.0], None,
        Some(&[like]), 1, 1, false);
    assert!((value.ell[1].base + 1.0).abs() < 1e-12);
    assert!((value.ell[1].rows[0] + 800.0).abs() < 1e-9);
    assert!(value.ell.iter().all(|value| value.base.is_finite() && value.rows[0].is_finite()));
}

#[test]
fn reference_endpoints_are_supported_and_extrapolation_is_rejected() {
    let grid = ReferenceGrid { times: vec![0.0, 1.0], gaps: vec![1.0] };
    assert_eq!(grid.locate(0.0).unwrap(), (0, 0.0));
    assert_eq!(grid.locate(1.0).unwrap(), (0, 1.0));
    for t in [-0.01, 1.01, f64::NAN, f64::INFINITY] { assert!(grid.locate(t).is_err()); }
    assert!(ReferenceGrid { times: vec![], gaps: vec![] }.locate(0.0).is_err());
}

#[test]
fn reference_grid_and_strata_round_trip_without_changing_positions() {
    let grid = ReferenceGrid { times: vec![0.1, 1.7, 2.9], gaps: vec![1.7 - 0.1, 2.9 - 1.7] };
    let strata = ReferenceStrata { rows: (0..12).rev().collect(), subject: vec![10, 2, 11, 0] };
    let restored: (ReferenceGrid, ReferenceStrata) = serde_json::from_str(
        &serde_json::to_string(&(grid.clone(), strata.clone())).unwrap()).unwrap();
    assert_eq!(grid.times, restored.0.times);
    assert_eq!(grid.gaps, restored.0.gaps);
    assert_eq!(strata, restored.1);
    restored.1.validate(4, 12).unwrap();
}

#[test]
fn production_reference_grid_converges_to_the_survival_identity() {
    let gh = GaussHermite::new(15).unwrap();
    let baseline = -1.2_f64;
    let target = (-6.0 * baseline.exp()).exp();
    let mut errors = Vec::new();
    // These are the production grid's initial resolution and two refinements.
    for intervals in [36, 72, 144] {
        let times: Vec<f64> = (0..=intervals).map(|n| 6.0 * n as f64 / intervals as f64).collect();
        let grid = ReferenceGrid { gaps: times.windows(2).map(|w| w[1] - w[0]).collect(), times };
        let out = stratum_normalisers(&grid, &vec![baseline; intervals + 1], &[0.9], &[1e-8],
            1.0, &gh, &[MarkKind::Once], 1).unwrap();
        errors.push((out.log_risk_mass.last().unwrap().exp() - target).abs());
    }
    emit(&format!("continuous-time survival errors: {errors:?}"));
    assert!(errors[1] < 0.4 * errors[0], "{errors:?}");
    assert!(errors[2] < 0.4 * errors[1], "{errors:?}");
    assert!(errors[2] < 2e-5, "{errors:?}");
}

/// The documented cohort (docs/event-history.md) fits under risk-set centring (#2627). The midpoint iteration's former
/// fixed cap of twelve iterations with a literal 1e-10 refused it where the map contracts; the stop is now
/// derived from the map's rounding band.
#[test]
fn reference_midpoint_resolves_the_documented_cohort_2627() {
    let n = 200usize;
    let mut state = 0x2627_0000_0000_0001_u64;
    let mut uniform = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let mut covariates = Array2::<f64>::zeros((n, 1));
    let mut subjects = Vec::with_capacity(n);
    for i in 0..n {
        let (u1, u2) = (uniform(), uniform());
        let prs = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        let death = -uniform().ln() / 0.15;
        let disease = -uniform().ln() / (0.25 * (0.5 * prs).exp());
        let exit = death.min(4.0);
        covariates[[i, 0]] = prs;
        let mut events = Vec::new();
        if disease < exit {
            events.push(Event { time: disease, mark: 0 });
        }
        if death < 4.0 {
            events.push(Event { time: death, mark: 1 });
        }
        subjects.push(SubjectHistory {
            readings: Vec::new(),
            id: format!("s{i}"),
            entry: 0.0,
            exit,
            events,
            segments: vec![CovariateSegment { start: 0.0, row: i }],
        });
    }
    let mut cohort = EventHistoryCohort {
        mark_names: vec!["disease".to_string(), "death".to_string()],
        mark_kinds: vec![MarkKind::Once, MarkKind::Terminal],
        covariate_names: vec!["prs".to_string()],
        covariate_levels: vec![Vec::new()],
        covariates,
        subjects,
    };
    cohort.validate().expect("the documented cohort is valid");
    let fit = fit_event_history_formulas(
        &mut cohort,
        &["s(time, by=prs)", "s(time)"],
        BlockwiseFitOptions::default(),
        Some(ReferenceStrata::single(0, n)),
    )
    .unwrap_or_else(|error| panic!("the documented cohort must fit under risk-set centring: {error}"));
    assert!(fit.reference_certificate.is_some(), "a risk-set centred fit publishes its reference certificate");
}

/// The reference midpoint step refuses exactly where its map does not contract (#2627). One once-only mark and one
/// latent atom at log baseline 0 over six time units: at step 3 a loading of 2 makes successive changes of the midpoint
/// shift grow (ratio 1.302), while a loading of 1 contracts at the same step and a loading of 2
/// contracts at steps 1 and 0.5.
#[test]
fn reference_midpoint_refuses_only_a_step_that_does_not_contract_2627() {
    let gh = GaussHermite::new(9).expect("rule");
    let evolve = |intervals: usize, loading: f64| {
        let times: Vec<f64> = (0..=intervals).map(|n| 6.0 * n as f64 / intervals as f64).collect();
        let grid = ReferenceGrid { gaps: times.windows(2).map(|w| w[1] - w[0]).collect(), times };
        stratum_normalisers(&grid, &vec![0.0; intervals + 1], &[loading], &[1e-6], 1.0, &gh, &[MarkKind::Once], 1)
    };
    match evolve(2, 2.0) {
        Err(super::cohort::EventHistoryError::ReferenceStep { interval, change, contraction, band }) => {
            assert_eq!(interval, 0, "the first step is the one that does not contract");
            assert!(
                contraction >= 1.0 && change > 2.0 * band,
                "refused at ratio {contraction} and change {change} against rounding band {band}"
            );
        }
        other => panic!(
            "a midpoint step that does not contract must refuse typed: {:?}",
            other.map(|out| out.log_risk_mass)
        ),
    }
    for (intervals, loading) in [(2, 1.0), (6, 2.0), (12, 2.0)] {
        let out = evolve(intervals, loading).unwrap_or_else(|error| {
            panic!("step {} at loading {loading} contracts: {error}", 6.0 / intervals as f64)
        });
        assert!(out.log_normaliser.iter().chain(&out.log_risk_mass).all(|x| x.is_finite()));
    }
}

/// At a contraction the midpoint iteration stops on the value, and the derivative channels it carries have converged
/// with it (#2627): the seeded tangent of every log normaliser matches its central difference along the baseline and
/// along the loading, at step 1, where a loading of 2 contracts (it refuses at step 3). The bar is the Richardson
/// estimate `|D(h) − D(h/2)|`, three times the truncation error of `D(h/2)` for a smooth normaliser, plus the rounding
/// of `D(h/2)`: two values, each resolved to the midpoint map's rounding band on every interval, divided by `h`.
#[test]
fn reference_midpoint_derivative_channels_converge_with_the_value_2627() {
    use gam_linalg::roundoff::{UNIT_ROUNDOFF, accumulation_growth};
    let gh = GaussHermite::new(9).expect("rule");
    let intervals = 6usize;
    let times: Vec<f64> = (0..=intervals).map(|n| 6.0 * n as f64 / intervals as f64).collect();
    let grid = ReferenceGrid { gaps: times.windows(2).map(|w| w[1] - w[0]).collect(), times };
    let evolve = |baseline: OneSeed, loading: OneSeed| -> Vec<OneSeed> {
        stratum_normalisers(
            &grid,
            &vec![baseline; intervals + 1],
            &[loading],
            &[Rows::seed(1e-6, [0.0])],
            1.0,
            &gh,
            &[MarkKind::Once],
            1,
        )
        .expect("a loading of 2 contracts at step 1")
        .log_normaliser
    };
    let at = |baseline: f64, loading: f64| -> Vec<f64> {
        evolve(Rows::seed(baseline, [0.0]), Rows::seed(loading, [0.0]))
            .iter()
            .map(|x| x.base)
            .collect()
    };
    let h = 1e-3;
    for (name, direction) in [("baseline", [1.0, 0.0]), ("loading", [0.0, 1.0])] {
        let jets = evolve(Rows::seed(0.0, [direction[0]]), Rows::seed(2.0, [direction[1]]));
        let central = |step: f64| -> Vec<f64> {
            let plus = at(step * direction[0], 2.0 + step * direction[1]);
            let minus = at(-step * direction[0], 2.0 - step * direction[1]);
            plus.iter().zip(&minus).map(|(p, m)| (p - m) / (2.0 * step)).collect()
        };
        let (coarse, fine) = (central(h), central(0.5 * h));
        let mut moves = false;
        for (n, jet) in jets.iter().enumerate() {
            let band = 4.0 * accumulation_growth(gh.order + 1) + UNIT_ROUNDOFF * (1.0 + jet.base.abs());
            let bar = (coarse[n] - fine[n]).abs() + 2.0 * (2.0 * intervals as f64 * band) / h;
            assert!(
                (jet.rows[0] - fine[n]).abs() <= bar,
                "log normaliser {n} along the {name}: tangent {} vs central difference {} (bar {bar:.3e})",
                jet.rows[0],
                fine[n]
            );
            moves |= jet.rows[0].abs() > bar;
        }
        assert!(moves, "no log normaliser moves along the {name} by more than its bar, so the agreement is vacuous");
    }
}

/// Certifying an accepted candidate admits the candidate's converged fit as the
/// ladder's first rung instead of solving the same objective again (#2627,
/// #2986). The rank path's certification refit duplicated the candidate:
/// the two took 36.785 s and 36.359 s, both ending at 6.513812e2.
///
/// The candidate is a rank-one model with a static frailty, the atom the rank
/// path accepts on this cohort, pinned at the setting the ladder
/// starts from, as the rank path fits it. Nothing about the population
/// surfaces is carried. Its fits take seconds. The same pin on a fitted rate
/// took 401 s, 272 s of it the order-17 ladder, and pins nothing
/// more: every clause it reads is the static fixture's. The marks carry free `s(time)` smoothing
/// strengths, so a ladder that re-solved would walk its own outer path from
/// the reset strengths, to its own coefficients and solve counts; with none, a
/// re-solve from the candidate's mode could return it bit for bit, and the pin
/// could not tell the two apart.
/// - Where the ladder's checks hold at the candidate's setting, the certified
///   model is the admitted fit: coefficients, strengths and solve counts.
/// - A ladder whose atom carries another loading prior, or whose first rung is
///   another Gauss-Hermite order, defines another objective, so it solves its
///   own fit there rather than reading the one it is offered: the certified
///   fit, then that other prior's.
///
/// Everything is printed before anything is asserted.
#[test]
fn a_certified_rank_is_the_admitted_candidate_2627() {
    install_diagnostic_logger();
    let loadings = [1.4, 1.1, 1.2];
    let rate = 0.5;
    let cohort = simulate_marked_cohort(
        60,
        4.0,
        &[-1.2, -1.8, -0.5],
        0.4,
        &loadings,
        rate,
        &[MarkKind::Terminal, MarkKind::Once, MarkKind::Recurrent],
        41,
    );
    let mut spec = EventHistorySpec::new(Vec::new());
    let rows = design_rows(&cohort, spec.quadrature_order).expect("design rows");
    spec.covariates = vec![
        super::formula::covariate_spec_from_formula(
            "s(time)",
            rows.view(),
            &cohort,
            &mut FitNotes::default(),
        )
        .expect("baseline formula"),
    ];
    let setting = (spec.gauss_hermite_order, 0);
    // The loading prior's variance is the simulated loadings' mean square.
    let mean_square = loadings.iter().map(|a| a * a).sum::<f64>() / loadings.len() as f64;
    let start = atoms_start(loadings.to_vec(), vec![f64::NEG_INFINITY], vec![-mean_square.ln()], vec![true]);
    let carried = |model: &EventHistoryFit| RankStart::of(model, None);
    let solved = |model: &EventHistoryFit| {
        (
            model.fit.block_states.iter().map(|s| s.beta.to_vec()).collect::<Vec<_>>(),
            model.fit.log_lambdas.to_vec(),
            (
                model.fit.outer_iterations,
                model.fit.outer_cost_evals,
                model.fit.inner_cycles,
                model.fit.inner_pirls_solves,
            ),
        )
    };
    let setting_of = |model: &EventHistoryFit| {
        (model.quadrature.gauss_hermite_order, model.quadrature.mesh_refinement)
    };
    let clock = std::time::Instant::now();
    let candidate =
        super::family::fit_at_rank(&cohort, &spec, 1, Some(&start), Some(setting), None, setting.1, 2)
            .expect("the candidate at the ladder's first setting");
    let candidate_seconds = clock.elapsed().as_secs_f64();
    let admitted = solved(&candidate);
    let certify_from = carried(&candidate);
    let clock = std::time::Instant::now();
    let certified = super::family::fit_at_rank(
        &cohort,
        &spec,
        1,
        Some(&certify_from),
        None,
        Some(super::family::Admitted::of(candidate)),
        setting.1,
        2,
    )
    .expect("the ladder from the admitted candidate");
    let certified_seconds = clock.elapsed().as_secs_f64();
    let published = solved(&certified);
    emit(&format!(
        "[admit] candidate at {setting:?} in {candidate_seconds:.3} s, strengths {:?}, solves (outer iterations, cost evals, inner cycles, pirls) {:?}; certified at {:?} in {certified_seconds:.3} s, strengths {:?}, solves {:?}; shifts GH {:.3e} at {}, mesh {:.3e} at {}",
        admitted.1,
        admitted.2,
        setting_of(&certified),
        published.1,
        published.2,
        certified.quadrature.gauss_hermite.coefficient_shift,
        certified.quadrature.gauss_hermite.candidate,
        certified.quadrature.mesh.coefficient_shift,
        certified.quadrature.mesh.candidate
    ));
    let certified_setting = setting_of(&certified);
    // A ladder whose atom carries another loading prior defines another
    // objective at the same setting: the prior's precision is doubled.
    let offered_prior = published.clone();
    let mut reprior_from = carried(&certified);
    reprior_from.log_lambdas[0] += 2.0_f64.ln();
    let clock = std::time::Instant::now();
    let reprior = super::family::fit_at_rank(
        &cohort,
        &spec,
        1,
        Some(&reprior_from),
        None,
        Some(super::family::Admitted::of(certified)),
        setting.1,
        2,
    )
    .expect("the ladder under another loading prior");
    let reprior_seconds = clock.elapsed().as_secs_f64();
    let solved_reprior = solved(&reprior);
    emit(&format!(
        "[admit] ladder under the doubled prior: certified at {:?} in {reprior_seconds:.3} s, strengths {:?}, solves {:?}; offered solves {:?}",
        setting_of(&reprior),
        solved_reprior.1,
        solved_reprior.2,
        offered_prior.2
    ));
    let reprior_setting = setting_of(&reprior);
    let finer_order = 2 * setting.0 - 1;
    let mut finer = spec.clone();
    finer.gauss_hermite_order = finer_order;
    let offered_order = solved_reprior.clone();
    let order_from = carried(&reprior);
    let clock = std::time::Instant::now();
    let elsewhere = super::family::fit_at_rank(
        &cohort,
        &finer,
        1,
        Some(&order_from),
        None,
        Some(super::family::Admitted::of(reprior)),
        setting.1,
        2,
    )
    .expect("the ladder from another order");
    let elsewhere_seconds = clock.elapsed().as_secs_f64();
    let solved_elsewhere = solved(&elsewhere);
    emit(&format!(
        "[admit] ladder from order {finer_order}: certified at {:?} in {elsewhere_seconds:.3} s, strengths {:?}, solves {:?}; offered at {reprior_setting:?}, solves {:?}",
        setting_of(&elsewhere),
        solved_elsewhere.1,
        solved_elsewhere.2,
        offered_order.2
    ));
    assert!(
        published == admitted,
        "the certified model must be the admitted candidate: certified at {certified_setting:?}, coefficients {:?} vs {:?}, log strengths {:?} vs {:?}, solves {:?} vs {:?}",
        published.0,
        admitted.0,
        published.1,
        admitted.1,
        published.2,
        admitted.2
    );
    assert!(
        solved_reprior != offered_prior,
        "a ladder under another loading prior must not read the candidate fitted under its own"
    );
    assert!(
        solved_elsewhere != offered_order,
        "a ladder starting at order {finer_order} must not read the order-{} candidate as its fit",
        reprior_setting.0
    );
}

/// A reference grid is certified by the geometric tail of its fixed-coefficient
/// refinement steps (#2986): `d₁ + d₂/(1 − q)`, `q = d₂/d₁`, with each step at
/// the edge of its rounding band. The steps are dyadic, so every certificate
/// is exact. Steps that do not contract have no tail, two exact zeros are a
/// grid the objective does not read, and a first step inside its band leaves
/// the ratio unresolved, which is refused.
#[test]
fn a_reference_grid_is_certified_by_the_geometric_tail_of_its_steps_2986() {
    use super::family::{Shift, reference_tail};
    let exact = |value: f64| Shift { value, band: 0.0 };
    let tail = |first: Shift, second: Shift| {
        let certificate = reference_tail(first, second);
        emit(&format!("[2986 tail] {first:?}, {second:?}: {certificate:?}"));
        certificate
    };
    let halving = tail(exact(1.0), exact(0.5)).expect("a contracting pair");
    let banded = tail(Shift { value: 1.25, band: 0.25 }, Shift { value: 0.25, band: 0.25 }).expect("a banded pair");
    let flat = tail(exact(0.5), exact(0.5)).expect("a pair that does not contract");
    let unread = tail(exact(0.0), exact(0.0)).expect("an unread grid");
    let inside = tail(Shift { value: 1e-3, band: 1e-3 }, exact(1e-4));
    let vanished = tail(exact(0.0), exact(1e-4));
    // 1 + (1/2)/(1/2).
    assert_eq!(halving, Some(2.0), "the tail of steps 1 and 1/2 is 2");
    // (5/4 + 1/4) + (1/4 + 1/4)/(1 − (1/2)/(5/4 − 1/4)): the bands are charged.
    assert_eq!(banded, Some(2.5), "the tail of banded steps reads each at its band's edge");
    assert_eq!(flat, None, "steps that do not contract have no tail");
    assert_eq!(unread, Some(0.0), "a grid the objective does not read is certified at zero");
    for (label, refusal) in [("inside its band", inside), ("vanished", vanished)] {
        assert!(
            matches!(refusal, Err(super::cohort::EventHistoryError::NumericalFailure { .. })),
            "a first step {label} leaves the ratio unresolved and must be refused: {refusal:?}"
        );
    }
}

/// The reference grid is chosen from fixed-coefficient steps, not by refitting
/// rung by rung (#2986): the first grid whose tail certifies, with every step
/// asked once, in order, and none past the one after the chosen grid. Grid 3's
/// first step alone is within the tolerance, but its steps contract too slowly
/// for their tail to be (`0.04 + 0.03/0.25 = 0.16`); grid 4's tail is
/// `0.03 + 0.001/(1 − 1/30)`.
#[test]
fn the_reference_grid_is_the_first_whose_tail_certifies_2986() {
    use super::family::{Shift, reference_tail, select_reference_grid};
    let tolerance = 0.05;
    let steps = [0.5, 0.04, 0.03, 0.001];
    let mut asked = Vec::new();
    let (chosen, certificate, read) = select_reference_grid(2, tolerance, |level| {
        asked.push(level);
        steps
            .get(level - 2)
            .map(|&value| Shift { value, band: 0.0 })
            .ok_or_else(|| super::cohort::EventHistoryError::NumericalFailure {
                reason: format!("grid {level} was asked past the fixture's steps"),
            })
    })
    .expect("a grid certifies within the fixture's steps");
    let expected = reference_tail(Shift { value: steps[2], band: 0.0 }, Shift { value: steps[3], band: 0.0 })
        .expect("grid 4's tail")
        .expect("grid 4's steps contract");
    emit(&format!("[2986 select] chose grid {chosen} at {certificate:e} (expected {expected:e}); asked {asked:?}; read {read:?}"));
    assert_eq!(chosen, 4, "the chosen grid must be the first whose tail certifies, grid 4");
    assert_eq!(certificate, expected, "the chosen grid's certificate must be its tail");
    assert_eq!(asked, vec![2, 3, 4, 5], "each step is asked once, in order, and none past the chosen grid's second");
    assert_eq!(read.iter().map(|step| step.value).collect::<Vec<_>>(), steps.to_vec());
}

/// A grid whose own steps do not contract is charged its step and certified by
/// the finer grid's tail, not refitted (#2986, seed 4: grid-2 steps 2.40e-4
/// and 2.45e-4 posterior sd have no tail, and grid 3's certifies grid 2 two
/// hundred times inside the tolerance). With steps `1/64, 1/64, 1/128` grid
/// 3's tail is `1/64 + (1/128)/(1/2)`, and grid 2 is certified at `3/64`.
/// With steps `1/32, 1/32, 1/128` the charge `1/32` takes grid 2 past the
/// tolerance, and the coarsest grid certified is grid 3, at its own tail.
#[test]
fn a_grid_whose_steps_do_not_contract_is_charged_its_step_2986() {
    use super::family::{Shift, reference_tail, select_reference_grid};
    let tolerance = 0.05;
    let select = |steps: [f64; 3]| {
        let mut asked = Vec::new();
        let selected = select_reference_grid(2, tolerance, |level| {
            asked.push(level);
            steps
                .get(level - 2)
                .map(|&value| Shift { value, band: 0.0 })
                .ok_or_else(|| super::cohort::EventHistoryError::NumericalFailure {
                    reason: format!("grid {level} was asked past the fixture's steps"),
                })
        })
        .expect("a grid certifies within the fixture's steps");
        emit(&format!("[2986 charged] steps {steps:?}: chose grid {} at {:e}; asked {asked:?}", selected.0, selected.1));
        (selected.0, selected.1, asked)
    };
    let tail_of = |first: f64, second: f64| {
        reference_tail(Shift { value: first, band: 0.0 }, Shift { value: second, band: 0.0 })
            .expect("a resolved first step")
            .expect("contracting steps")
    };
    let flat = [1.0 / 64.0, 1.0 / 64.0, 1.0 / 128.0];
    assert_eq!(
        reference_tail(Shift { value: flat[0], band: 0.0 }, Shift { value: flat[1], band: 0.0 }).expect("resolved"),
        None,
        "grid 2's own steps do not contract"
    );
    let (chosen, certificate, asked) = select(flat);
    assert_eq!(chosen, 2, "the fitted grid is certified through grid 3's tail, not refitted at grid 3");
    assert_eq!(certificate, 3.0 / 64.0, "grid 2 is charged its step plus grid 3's tail");
    assert_eq!(asked, vec![2, 3, 4], "no step past the one after the grid whose tail certifies");
    let steep = [1.0 / 32.0, 1.0 / 32.0, 1.0 / 128.0];
    let (chosen, certificate, _) = select(steep);
    assert_eq!(chosen, 3, "a charge past the tolerance leaves the coarsest certified grid, grid 3");
    assert_eq!(certificate, tail_of(steep[1], steep[2]), "grid 3 is certified at its own tail");
}

/// A refinement's coefficient move is `max_q |(V (g′ − g))_q| / sd_q` with its
/// rounding band `γ_{p+3} max_q Σ_r |V_qr| |g′_r − g_r| / sd_q`, on a 2×2
/// posterior whose arithmetic is exact (#2986). A gradient that is not finite
/// is a typed failure, never a move a maximum skips, and a gradient of the
/// wrong length is refused.
#[test]
fn a_refinement_shift_is_the_posterior_move_with_its_rounding_band_2986() {
    use super::family::refinement_shift;
    let covariance = array![[4.0, 2.0], [2.0, 9.0]];
    let sd = [2.0, 3.0];
    let shift = refinement_shift(&covariance, &sd, &[0.0, 0.0], &[0.5, -0.25]).expect("a finite move");
    let poisoned = refinement_shift(&covariance, &sd, &[0.0, 0.0], &[f64::NAN, -0.25]);
    let short = refinement_shift(&covariance, &sd, &[0.0, 0.0], &[0.5]);
    emit(&format!("[2986 shift] {shift:?}; poisoned {poisoned:?}; short {short:?}"));
    // V δ = (3/2, −5/4): 3/4 and 5/12 posterior sd.
    assert_eq!(shift.value, 0.75, "the move is the largest |V δ| / sd");
    // Σ |V δ| / sd = (5/2)/2 and (13/4)/3.
    assert_eq!(shift.band, 1.25 * gam_math::roundoff::accumulation_growth(5), "the band is γ_(p+3) max Σ|V δ| / sd");
    assert!(
        matches!(poisoned, Err(super::cohort::EventHistoryError::NumericalFailure { .. })),
        "a refined gradient that is not finite must be a typed failure: {poisoned:?}"
    );
    assert!(
        matches!(short, Err(super::cohort::EventHistoryError::Fit { .. })),
        "a refined gradient of the wrong length must be refused: {short:?}"
    );
}

/// One latent atom injected into a rank-zero predictor's fitted state: loadings
/// `a_d` per mark and dimensionless rate `nu` (zero for a static factor). The
/// rank is the number of rates, so the forecast runs the latent filter. Every
/// parameter it reads is then known exactly, which is what lets an independent
/// quadrature of the same model serve as its oracle.
fn inject_one_atom(predictor: &mut EventHistoryPredictor, loadings: [f64; 3], nu: f64) {
    predictor.fitted.loadings = loadings.to_vec();
    predictor.fitted.rates = vec![nu];
    assert_eq!(predictor.rank(), 1);
}

/// The constant-hazard fixture fitted under Gauss-Hermite order `order`. At
/// rank zero the rule integrates nothing, so the fitted rates are the same at
/// every order, and an atom injected afterwards is forecast under that rule.
fn constant_hazard_fit_at(order: usize) -> (EventHistoryCohort, EventHistoryFit, Vec<f64>) {
    let mut cohort = competing_risks_cohort(64);
    let mut spec = EventHistorySpec::new(vec![intercept_only_spec()]);
    spec.gauss_hermite_order = order;
    let fit = fit_event_history(&mut cohort, &spec).expect("intercept-only fit");
    assert_eq!(fit.rank(), 0, "the constant-hazard fixture must be rank zero: {:?}", fit.rank_path);
    assert_eq!(fit.family.gauss_hermite_order(), order, "the fit left Gauss-Hermite order {order}");
    let rates = (0..3).map(|d| fit.mark_coefficients(d)[0].exp()).collect();
    (cohort, fit, rates)
}

/// `λ_d(z) = exp(η⁰_d − a_d²/2 + a_d z)`: the prior-centred intensity.
fn one_atom_intensity(rates: &[f64], loadings: &[f64; 3], d: usize, z: f64) -> f64 {
    rates[d] * (loadings[d] * z - 0.5 * loadings[d] * loadings[d]).exp()
}

/// The static one-atom model's survival, terminal incidences and recurrent
/// count `h` after a history, by the trapezoid rule over the factor with
/// spacing `step`. The history is `events` (the marks of its events) over a
/// follow-up of `follow_up` with every mark at risk, as for a censored subject
/// under constant hazards; no events and no follow-up is the stationary prior.
/// It weighs the prior into the posterior
/// `φ(z) Π_e λ_{m_e}(z) exp(−Σ_d λ_d(z) T)`, and the forecast integrands are
/// averaged under that posterior.
///
/// Returns the values, their rounding and the mass the rule leaves outside
/// its range. The rule's own error is MEASURED by the caller's step-halving
/// gap: the trapezoid rule converges spectrally for an analytic integrand under
/// a Gaussian.
/// - Rounding: each value is a quotient of two serial sums. Its first-order
///   running bound is `ε |v| (μ_N/|N| + μ_D/|D| + 1)`, with `μ` the magnitude of
///   every partial sum (Higham, *Accuracy and Stability*, ch. 3) and one more
///   rounding for the division. A term's own rounding is a few operations
///   relative to itself, dominated by the partial sums' over thousands of
///   terms.
/// - Range: `ln` of the posterior weight is at most `−z²/2 + A z + C`, with
///   `A = Σ_e a_{m_e}` and `C = Σ_e (ln r_{m_e} − a_{m_e}²/2)`, dropping the
///   compensator. The survival and terminal integrands are at most one, and the
///   recurrent one at most `λ_2 h`, so each is at most `B e^{b z}`. Beyond
///   `|z| > R` the weighted integrand's mass is then at most
///   `2 B e^{C − peak + s²/2 − (R − |s|)²/2} / (R − |s|)` with `s = A + b`
///   (Mills' ratio), and the range is `R = 12 + |A| + |a_2|`.
fn static_factor_oracle(
    rates: &[f64],
    loadings: &[f64; 3],
    events: &[usize],
    follow_up: f64,
    h: f64,
    step: f64,
) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let tilt: f64 = events.iter().map(|&m| loadings[m]).sum();
    let offset: f64 = events
        .iter()
        .map(|&m| rates[m].ln() - 0.5 * loadings[m] * loadings[m])
        .sum();
    let reach = 12.0 + tilt.abs() + loadings[2].abs();
    let n = (2.0 * reach / step).round() as usize;
    let log_weight = |z: f64| -> f64 {
        let mut value = -0.5 * z * z;
        for &m in events {
            value += one_atom_intensity(rates, loadings, m, z).ln();
        }
        for d in 0..3 {
            value -= one_atom_intensity(rates, loadings, d, z) * follow_up;
        }
        value
    };
    let peak = (0..=n)
        .map(|j| log_weight(-reach + step * j as f64))
        .fold(f64::NEG_INFINITY, f64::max);
    let (mut denominator, mut denominator_bound) = (0.0_f64, 0.0_f64);
    let mut numerators = [0.0_f64; 4];
    let mut numerator_bounds = [0.0_f64; 4];
    for j in 0..=n {
        let z = -reach + step * j as f64;
        let ends = if j == 0 || j == n { 0.5 } else { 1.0 };
        let weight = ends * step * (log_weight(z) - peak).exp();
        let lambda: Vec<f64> = (0..3).map(|d| one_atom_intensity(rates, loadings, d, z)).collect();
        let killing = lambda[0] + lambda[1];
        let decrement = -(-killing * h).exp_m1();
        let ratios = [
            (-killing * h).exp(),
            lambda[0] / killing * decrement,
            lambda[1] / killing * decrement,
            lambda[2] / killing * decrement,
        ];
        denominator += weight;
        denominator_bound += denominator.abs();
        for q in 0..4 {
            numerators[q] += weight * ratios[q];
            numerator_bounds[q] += numerators[q].abs();
        }
    }
    let outside = |scale: f64, slope: f64| -> f64 {
        let s = tilt + slope;
        let margin = reach - s.abs();
        2.0 * scale * (offset - peak + 0.5 * s * s - 0.5 * margin * margin).exp() / margin
    };
    let recurrent_scale = h * rates[2] * (-0.5 * loadings[2] * loadings[2]).exp();
    let denominator_tail = outside(1.0, 0.0);
    let mut values = [0.0; 4];
    let mut rounding = [0.0; 4];
    let mut tails = [0.0; 4];
    for q in 0..4 {
        values[q] = numerators[q] / denominator;
        rounding[q] = f64::EPSILON
            * values[q].abs()
            * (numerator_bounds[q] / numerators[q].abs() + denominator_bound / denominator.abs() + 1.0);
        let numerator_tail = if q == 3 { outside(recurrent_scale, loadings[2]) } else { outside(1.0, 0.0) };
        tails[q] = numerator_tail / denominator + values[q].abs() * denominator_tail / denominator;
    }
    (values, rounding, tails)
}

/// The static one-atom oracle's value and error: its value at spacing `step`,
/// with the step-halving gap from `2 · step` (MEASURED), both values' rounding
/// and both ranges' outside mass.
fn static_factor_reference(
    rates: &[f64],
    loadings: &[f64; 3],
    events: &[usize],
    follow_up: f64,
    h: f64,
    step: f64,
) -> ([f64; 4], [f64; 4]) {
    let (coarse, coarse_rounding, coarse_tail) = static_factor_oracle(rates, loadings, events, follow_up, h, 2.0 * step);
    let (value, rounding, tail) = static_factor_oracle(rates, loadings, events, follow_up, h, step);
    let mut error = [0.0; 4];
    for q in 0..4 {
        error[q] = (coarse[q] - value[q]).abs() + coarse_rounding[q] + rounding[q] + coarse_tail[q] + tail[q];
    }
    (value, error)
}

/// The dynamic one-atom model from its stationary prior over `[0, h]`, by a
/// route independent of the filter. The density relative to the standard
/// normal is represented on the orthonormal Hermite basis of degree below
/// `order`, where the Ornstein–Uhlenbeck transition is exactly diagonal
/// (`e^{−nκ}`). The killing acts at the Gauss–Hermite nodes by Strang
/// splitting over equal steps, and the sub-densities are summed by the
/// trapezoid rule on those steps. Both are second order, so one Richardson step
/// between `steps` and `2·steps` leaves a fourth-order value.
fn spectral_oracle(
    rates: &[f64],
    loadings: &[f64; 3],
    kappa_per_time: f64,
    h: f64,
    order: usize,
    steps: usize,
) -> [f64; 4] {
    let (z, v): (Vec<f64>, Vec<f64>) =
        gam_math::quadrature::standard_normal_gauss_hermite_rule(order)
            .expect("Gauss-Hermite rule")
            .into_iter()
            .unzip();
    // basis[n][i] = ψ_n(z_i), with ψ_{n+1} = (z ψ_n − √n ψ_{n−1}) / √(n+1).
    let mut basis = vec![vec![0.0; order]; order];
    for i in 0..order {
        basis[0][i] = 1.0;
        basis[1][i] = z[i];
        for n in 1..order - 1 {
            basis[n + 1][i] = (z[i] * basis[n][i] - (n as f64).sqrt() * basis[n - 1][i]) / ((n + 1) as f64).sqrt();
        }
    }
    let lambda: Vec<Vec<f64>> = (0..3)
        .map(|d| z.iter().map(|&zi| one_atom_intensity(rates, loadings, d, zi)).collect())
        .collect();
    let densities = |p: &[f64]| -> [f64; 3] {
        let mut m = [0.0; 3];
        for d in 0..3 {
            m[d] = (0..order).map(|i| v[i] * p[i] * lambda[d][i]).sum();
        }
        m
    };
    let run = |steps: usize| -> [f64; 4] {
        let dt = h / steps as f64;
        let half_kill: Vec<f64> = (0..order).map(|i| (-(lambda[0][i] + lambda[1][i]) * 0.5 * dt).exp()).collect();
        let decay: Vec<f64> = (0..order).map(|n| (-(n as f64) * kappa_per_time * dt).exp()).collect();
        let mut p = vec![1.0; order];
        let mut counts = [0.0; 3];
        let mut previous = densities(&p);
        for _ in 0..steps {
            for i in 0..order {
                p[i] *= half_kill[i];
            }
            let coefficients: Vec<f64> = (0..order)
                .map(|n| (0..order).map(|i| v[i] * p[i] * basis[n][i]).sum::<f64>() * decay[n])
                .collect();
            for i in 0..order {
                p[i] = (0..order).map(|n| coefficients[n] * basis[n][i]).sum::<f64>() * half_kill[i];
            }
            let current = densities(&p);
            for d in 0..3 {
                counts[d] += 0.5 * dt * (previous[d] + current[d]);
            }
            previous = current;
        }
        [(0..order).map(|i| v[i] * p[i]).sum(), counts[0], counts[1], counts[2]]
    };
    let coarse = run(steps);
    let fine = run(2 * steps);
    let mut value = [0.0; 4];
    for q in 0..4 {
        value[q] = (4.0 * fine[q] - coarse[q]) / 3.0;
    }
    value
}

/// The dynamic one-atom oracle's value and error: its value at (56 basis
/// functions, 800 steps), with the error MEASURED as its change across three
/// resolutions, both consecutive changes summed. At these resolutions both sit
/// at the oracle's rounding floor (3.8e-14, then 6.3e-14), so
/// the finer one being the closer is not assumed.
fn spectral_reference(rates: &[f64], loadings: &[f64; 3], kappa_per_time: f64, h: f64) -> ([f64; 4], [f64; 4]) {
    let coarse = spectral_oracle(rates, loadings, kappa_per_time, h, 40, 400);
    let value = spectral_oracle(rates, loadings, kappa_per_time, h, 56, 800);
    let fine = spectral_oracle(rates, loadings, kappa_per_time, h, 72, 1600);
    let mut error = [0.0; 4];
    for q in 0..4 {
        error[q] = (coarse[q] - value[q]).abs() + (value[q] - fine[q]).abs();
    }
    (value, error)
}

/// A forecast's survival and three expected counts at horizon `i`, and their
/// checked errors.
fn forecast_quantities(f: &super::forecast::Forecast, i: usize) -> ([f64; 4], [f64; 4]) {
    (
        [f.survival[i], f.expected_counts[[i, 0]], f.expected_counts[[i, 1]], f.expected_counts[[i, 2]]],
        [
            f.survival_error[i],
            f.expected_count_errors[[i, 0]],
            f.expected_count_errors[[i, 1]],
            f.expected_count_errors[[i, 2]],
        ],
    )
}

/// The rank-zero model's survival and three expected counts `h` into a window
/// at the fitted constant rates: `e^{−Λh}` and `(r_d/Λ)(1 − e^{−Λh})`, with `Λ`
/// the terminal marks' total rate.
fn rank_zero_quantities(rates: &[f64], h: f64) -> [f64; 4] {
    let total = rates[0] + rates[1];
    let decrement = -(-total * h).exp_m1();
    [
        (-total * h).exp(),
        rates[0] / total * decrement,
        rates[1] / total * decrement,
        rates[2] / total * decrement,
    ]
}

/// The magnitude floor of a one-atom agreement: for every quantity, the latent
/// factor moves the oracle from the rank-zero model by more than the checked
/// error and the oracle's error together. Agreement with the oracle within that
/// error is then not agreement with the rank-zero model, and an error inflated
/// past the factor's own effect fails here.
fn assert_the_factor_is_resolved(label: &str, h: f64, rates: &[f64], errors: [f64; 4], oracle: [f64; 4], oracle_error: [f64; 4]) {
    let rank_zero = rank_zero_quantities(rates, h);
    emit(&format!("[2963 {label}] h {h:.4}: rank-zero model {rank_zero:?}"));
    for q in 0..4 {
        assert!(
            (oracle[q] - rank_zero[q]).abs() > errors[q] + oracle_error[q],
            "{label}: quantity {q} at h {h}: the factor moves it from {} to {} only, within the checked error {} + oracle error {}",
            rank_zero[q],
            oracle[q],
            errors[q],
            oracle_error[q]
        );
    }
}

/// Assert that a one-atom forecast is covered by its checked error against an
/// oracle, above the magnitude floor of [`assert_the_factor_is_resolved`].
fn assert_covered(label: &str, f: &super::forecast::Forecast, i: usize, h: f64, rates: &[f64], oracle: [f64; 4], oracle_error: [f64; 4]) {
    let (forecast, errors) = forecast_quantities(f, i);
    emit(&format!("[2963 {label}] h {h:.4}: forecast {forecast:?} errors {errors:?} oracle {oracle:?} oracle error {oracle_error:?}"));
    assert_the_factor_is_resolved(label, h, rates, errors, oracle, oracle_error);
    for q in 0..4 {
        // The mesh's and the rule's gaps, each at most `√ε` of the value.
        assert!(
            errors[q] <= 2.0 * f64::EPSILON.sqrt() * forecast[q].abs(),
            "{label}: quantity {q} at h {h} is returned with error {}, unresolved",
            errors[q]
        );
        assert!(
            (forecast[q] - oracle[q]).abs() <= errors[q] + oracle_error[q],
            "{label}: quantity {q} at h {h}: forecast {} vs oracle {}, checked error {} + oracle error {}",
            forecast[q],
            oracle[q],
            errors[q],
            oracle_error[q]
        );
    }
}

#[test]
fn a_static_factor_forecast_is_covered_by_its_reported_error() {
    install_diagnostic_logger();
    let loadings = [0.8, -0.5, 0.6];
    let (cohort, fit, rates) = constant_hazard_fit();
    let mut predictor = at_the_fit(&fit, &cohort);
    inject_one_atom(&mut predictor, loadings, 0.0);
    let total = rates[0] + rates[1];
    let horizons = [2.0 / total, 10.0 / total];
    let f = constant_hazard_population(&predictor, &horizons);
    for (i, &h) in horizons.iter().enumerate() {
        let (oracle, oracle_error) = static_factor_reference(&rates, &loadings, &[], 0.0, h, 0.005);
        assert_covered("static", &f, i, h, &rates, oracle, oracle_error);
    }
}

/// Whichever Gauss-Hermite rule the fit was certified at, a window under a
/// moving factor is refined until its reported error is `√ε` and covers it.
#[test]
fn a_dynamic_factor_forecast_is_covered_by_its_reported_error() {
    install_diagnostic_logger();
    let loadings = [0.8, -0.5, 0.6];
    for order in [9, 17] {
        let (cohort, fit, rates) = constant_hazard_fit_at(order);
        let mut predictor = at_the_fit(&fit, &cohort);
        let total = rates[0] + rates[1];
        let horizons = [2.0 / total, 10.0 / total];
        // The factor decorrelates about three times over the window.
        let kappa_per_time = 3.0 / horizons[1];
        inject_one_atom(&mut predictor, loadings, kappa_per_time * fit.time_scale);
        let f = constant_hazard_population(&predictor, &horizons);
        for (i, &h) in horizons.iter().enumerate() {
            let (oracle, oracle_error) = spectral_reference(&rates, &loadings, kappa_per_time, h);
            assert_covered(&format!("dynamic from order {order}"), &f, i, h, &rates, oracle, oracle_error);
        }
    }
}

/// The forecast opens at the state a history implies, not at the prior, so
/// the error it reports must cover what filtering that history contributed.
/// A censored subject with events, under a static factor: its posterior is
/// the oracle's, and the window after its exit is covered as the prior's is.
#[test]
fn a_history_conditioned_static_factor_forecast_is_covered_by_its_reported_error() {
    install_diagnostic_logger();
    let loadings = [0.8, -0.5, 0.6];
    let (cohort, fit, rates) = constant_hazard_fit();
    let mut predictor = at_the_fit(&fit, &cohort);
    inject_one_atom(&mut predictor, loadings, 0.0);
    let total = rates[0] + rates[1];
    let subject = cohort
        .subjects
        .iter()
        .find(|s| s.terminal_event(&cohort.mark_kinds).is_none() && !s.events.is_empty())
        .expect("a censored subject with events");
    let marks: Vec<usize> = subject.events.iter().map(|event| event.mark).collect();
    let offsets = [2.0 / total, 10.0 / total];
    let horizons: Vec<f64> = offsets.iter().map(|offset| subject.exit + offset).collect();
    let f = predictor.forecast(&ForecastRequest {
            covariates: cohort.covariates.view(),
            history: subject,
            horizons: &horizons,
            future: &[],
            stratum: 0,
        })
    .expect("forecast from a history");
    emit(&format!(
        "[2963 history static] subject {} follow-up {} events {marks:?}",
        subject.id,
        subject.exit - subject.entry
    ));
    for (i, &offset) in offsets.iter().enumerate() {
        let (oracle, oracle_error) =
            static_factor_reference(&rates, &loadings, &marks, subject.exit - subject.entry, offset, 0.005);
        assert_covered("history static", &f, i, offset, &rates, oracle, oracle_error);
    }
}

/// The constant-hazard fixture made risk-set centred by a reference snapshot
/// whose normaliser `log M(t)` is `log_normaliser` at `times`, the same for
/// every mark, and linear between them. At rank zero the model's intensities
/// are then `r_d e^{−log M(t)}`, with a kink at every interior grid time.
fn kinked_constant_hazard_fit(times: &[f64], log_normaliser: &[f64]) -> (EventHistoryCohort, EventHistoryFit, Vec<f64>) {
    let (cohort, mut fit, rates) = constant_hazard_fit();
    let marks = fit.marks();
    let gaps = times.windows(2).map(|w| w[1] - w[0]).collect();
    fit.centring = Some(super::family::RiskSetCentring {
        grid: ReferenceGrid { times: times.to_vec(), gaps },
        profiles: Array2::zeros((1, cohort.covariates.ncols())),
        coefficients: Vec::new(),
        log_normaliser: log_normaliser.iter().flat_map(|&m| std::iter::repeat_n(m, marks)).collect(),
        log_risk_mass: vec![0.0; times.len() * marks],
        masks: 0,
        mask_of_mark: vec![0; marks],
    });
    (cohort, fit, rates)
}

/// Every reference-grid time strictly inside a window is one of its mesh's
/// breakpoints, beside its start, its covariate changes and its last horizon.
/// A grid time outside the window is not, and no other horizon is.
#[test]
fn every_reference_grid_time_inside_a_window_is_a_breakpoint_of_its_mesh() {
    let (cohort, fit, _) = kinked_constant_hazard_fit(&[0.0, 0.7, 1.9, 3.1, 6.0], &[0.0, 0.4, -0.3, 0.2, 0.0]);
    let window = WindowSpec {
        stratum: 0,
        opening: None,
        path: SubjectHistory {
            readings: Vec::new(),
            id: "window".to_string(),
            entry: 1.0,
            exit: 3.5,
            events: Vec::new(),
            segments: vec![CovariateSegment { start: 1.0, row: 0 }, CovariateSegment { start: 2.5, row: 0 }],
        },
        table: Array2::zeros((1, cohort.covariates.ncols())),
        horizons: &[2.2, 3.5],
        at_risk: vec![true; 3],
    };
    let cells = mesh_cells(&window.path_with_kinks(&predictor_of(&fit, &cohort)), false, 0);
    assert_eq!(cells, vec![(1.0, 1.9), (1.9, 2.5), (2.5, 3.1), (3.1, 3.5)]);
}

/// `∫₀ʰ e^{−m(t)} dt` for `m` linear between `times` with values `values`,
/// piece by piece in closed form, with its first-order running bound `μ`
/// (Higham, *Accuracy and Stability*, ch. 3): the value is within `ε μ`. The
/// grid's times and values and `h` are exact inputs; every operation charges
/// its operands' propagated bounds and its result's magnitude, a quotient
/// through its operands' relative bounds, an exponential the propagated bound
/// times its value plus one rounding of it.
fn kinked_exposure(times: &[f64], values: &[f64], h: f64) -> (f64, f64) {
    let (mut total, mut total_mu) = (0.0_f64, 0.0_f64);
    for i in 0..times.len() - 1 {
        let (a, b) = (times[i], times[i + 1].min(h));
        if !(b > a) {
            break;
        }
        let rise = values[i + 1] - values[i];
        let span = times[i + 1] - times[i];
        let slope = rise / span;
        let slope_mu = slope.abs() * 3.0;
        let width = b - a;
        let step = slope * width;
        let step_mu = width.abs() * slope_mu + step.abs() * 2.0;
        let end = values[i] + step;
        let end_mu = step_mu + end.abs();
        let (e0, e1) = ((-values[i]).exp(), (-end).exp());
        let num = e0 - e1;
        let num_mu = e0 + e1 * end_mu + e1 + num.abs();
        let piece = num / slope;
        let piece_mu = num_mu / slope.abs() + piece.abs() * (slope_mu / slope.abs() + 1.0);
        total += piece;
        total_mu += piece_mu + total.abs();
    }
    (total, total_mu)
}

/// A rank-zero window from the risk-set centred fit's origin across its
/// reference grid's kinks is its closed form to the checked error. The
/// survival is `e^{−Λ ∫ e^{−m}}`, and every mark takes its share `r_d/Λ` of
/// `1 − S`, since all the marks share the one normaliser. The kinks move the
/// survival away from the constant-rate model's by more than the checked
/// error: the magnitude floor. The closed forms carry their running bounds
/// ([`kinked_exposure`]); the fitted rates are exact inputs to both routes.
#[test]
fn a_centred_forecast_across_its_reference_grid_matches_its_closed_form() {
    install_diagnostic_logger();
    let times = [0.0, 0.7, 1.9, 3.1, 6.0];
    let values = [0.0, 0.4, -0.3, 0.2, 0.0];
    let (cohort, fit, rates) = kinked_constant_hazard_fit(&times, &values);
    let predictor = at_the_fit(&fit, &cohort);
    let total = rates[0] + rates[1];
    let horizons = [1.3, 2.6, 4.4];
    let f = constant_hazard_population(&predictor, &horizons);
    for (i, &h) in horizons.iter().enumerate() {
        let (exposure, exposure_mu) = kinked_exposure(&times, &values, h);
        let total_mu = total.abs();
        let hazard = total * exposure;
        let hazard_mu = total.abs() * exposure_mu + exposure.abs() * total_mu + hazard.abs();
        let survival = (-hazard).exp();
        let survival_mu = survival * hazard_mu + survival;
        let decrement = -(-hazard).exp_m1();
        let decrement_mu = survival * hazard_mu + decrement;
        let mut closed = [survival, 0.0, 0.0, 0.0];
        let mut closed_bound = [f64::EPSILON * survival_mu, 0.0, 0.0, 0.0];
        for d in 0..3 {
            let share = rates[d] / total;
            let share_mu = share * (total_mu / total + 1.0);
            closed[d + 1] = share * decrement;
            closed_bound[d + 1] = f64::EPSILON * (share * decrement_mu + decrement * share_mu + closed[d + 1]);
        }
        let (forecast, errors) = forecast_quantities(&f, i);
        emit(&format!(
            "[2963 kinked] h {h}: forecast {forecast:?} errors {errors:?} closed {closed:?} closed bound {closed_bound:?}"
        ));
        let constant_rate = (-total * h).exp();
        assert!(
            (survival - constant_rate).abs() > errors[0] + closed_bound[0],
            "h {h}: the kinks move survival from {constant_rate} to {survival} only, within the checked error {}",
            errors[0]
        );
        for q in 0..4 {
            assert!(
                (forecast[q] - closed[q]).abs() <= errors[q] + closed_bound[q],
                "quantity {q} at h {h}: forecast {} vs closed form {}, checked error {} + closed-form bound {}",
                forecast[q],
                closed[q],
                errors[q],
                closed_bound[q]
            );
        }
    }
}

/// Two measured marks read at irregular times through two atoms, with no events: node
/// times, `[η⁰ of mark 0 | η⁰ of mark 1 | a | ν | ln σ]`, and the readings of every node.
fn reading_chain(log_noise: f64) -> (SubjectNodes, Vec<f64>) {
    let times = [0.0, 0.3, 0.35, 1.2, 2.0];
    let mut nodes = subject(&times, &[0.0; 5], &vec![vec![0.0, 0.0]; 5]);
    nodes.readings = vec![vec![(0, 0.6), (1, -0.3)], vec![(0, 0.9)], vec![(1, -0.2)], vec![], vec![(1, 0.5), (1, 0.55)]];
    let mut theta = vec![0.1, 0.2, 0.1, 0.0, -0.1, -0.1, 0.0, 0.1, 0.0, 0.2];
    theta.extend([0.8, 0.3, -0.4, 0.7]);
    theta.extend([0.7, 2.5]);
    theta.extend([log_noise, log_noise + 0.3]);
    (nodes, theta)
}

/// The log density of `reading_chain`'s readings: they are jointly Gaussian, with
/// covariance `Σ_k a_dk a_ek e^{−ν_k |s − t|}` and the noise on the diagonal.
fn reading_chain_density(nodes: &SubjectNodes, theta: &[f64]) -> f64 {
    let (eta0, rest) = theta.split_at(10);
    let (a, rates, log_noise) = (&rest[..4], &rest[4..6], &rest[6..]);
    let read: Vec<(usize, usize, f64)> = (0..nodes.len())
        .flat_map(|n| nodes.readings[n].iter().map(move |&(d, value)| (n, d, value)))
        .collect();
    let m = read.len();
    let mut factor = Array2::<f64>::zeros((m, m));
    let mut density = -0.5 * m as f64 * (2.0 * std::f64::consts::PI).ln();
    let mut whitened = vec![0.0; m];
    for i in 0..m {
        let (n, d, value) = read[i];
        for j in 0..=i {
            let (l, e, _) = read[j];
            let lag = nodes.times[n] - nodes.times[l];
            let mut c: f64 = (0..2).map(|k| a[2 * d + k] * a[2 * e + k] * (-rates[k] * lag).exp()).sum();
            if i == j {
                c += (2.0 * log_noise[d]).exp();
            }
            c -= (0..j).map(|k| factor[[i, k]] * factor[[j, k]]).sum::<f64>();
            factor[[i, j]] = if i == j { c.sqrt() } else { c / factor[[j, j]] };
        }
        let carried: f64 = (0..i).map(|k| factor[[i, k]] * whitened[k]).sum();
        whitened[i] = (value - eta0[5 * d + n] - carried) / factor[[i, i]];
        density -= factor[[i, i]].ln() + 0.5 * whitened[i] * whitened[i];
    }
    density
}

/// Readings alone leave every density Gaussian, and the grids follow it exactly: the
/// smallest rule gives the exact likelihood, for a noise far wider than the latent
/// state's spread and for one ten thousand times narrower.
#[test]
fn readings_alone_give_the_exact_gaussian_likelihood_at_any_order_2961() {
    for log_noise in [1.0, -0.7, -9.0] {
        let (nodes, theta) = reading_chain(log_noise);
        let exact = reading_chain_density(&nodes, &theta);
        for order in [3, 9] {
            let gh = GaussHermite::new(order).expect("rule");
            let marginal = at_theta(&nodes, &gh, &theta, 2, &[0, 1], |inputs| subject_marginal(inputs, Evaluation::Value));
            let value = marginal.expect("marginal").loglik;
            // A residual divided by σ carries its rounding `ε/σ`, squared with it.
            let bar = 1e-9 * (1.0 + exact.abs());
            assert!((value - exact).abs() < bar, "ln σ {log_noise}, order {order}: {value} vs exact {exact}");
        }
    }
}

/// The slopes against differences of the exact Gaussian likelihood in every predictor,
/// loading, rate and noise scale, and the derivative pass's Hessian in all but the rates.
#[test]
fn reading_derivatives_match_the_exact_gaussian_likelihood_2961() {
    let (nodes, theta) = reading_chain(-0.7);
    let p = theta.len();
    let gh = GaussHermite::new(21).expect("rule");
    let out = at_theta(&nodes, &gh, &theta, 2, &[0, 1], node_derivatives).expect("marginal");
    let gradient = slopes_at::<18>(&nodes, &gh, &theta, 2, &[0, 1]).rows;
    let read = without_rates(&nodes, 2, p);
    let at = |steps: &[(usize, f64)]| {
        let mut moved = theta.clone();
        for &(i, step) in steps {
            moved[i] += step;
        }
        reading_chain_density(&nodes, &moved)
    };
    let (h, g) = (1e-5, 1e-3);
    let mut wrong = Vec::new();
    for i in 0..p {
        let exact = (at(&[(i, h)]) - at(&[(i, -h)])) / (2.0 * h);
        if !((gradient[i] - exact).abs() < 1e-6 * (1.0 + exact.abs())) {
            wrong.push(format!("gradient {i}: {} vs {exact}", gradient[i]));
        }
        let Some(row) = read.iter().position(|&q| q == i) else { continue };
        for (column, &j) in read[..=row].iter().enumerate() {
            let exact = (at(&[(i, g), (j, g)]) - at(&[(i, g), (j, -g)]) - at(&[(i, -g), (j, g)])
                + at(&[(i, -g), (j, -g)]))
                / (4.0 * g * g);
            let value = out.hessian[row * read.len() + column];
            if !((value - exact).abs() < 1e-4 * (1.0 + exact.abs())) {
                wrong.push(format!("hessian {i},{j}: {value} vs {exact}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} entries differ:\n{}", wrong.len(), wrong.join("\n"));
}

/// One counting and one measured mark on one atom, with a precise reading in the
/// middle: the value against the triple integral over the states, and the derivative
/// pass against differences of the value.
#[test]
fn readings_beside_events_match_the_dense_integral_2961() {
    let mut nodes = subject(
        &[0.0, 0.5, 0.9],
        &[0.6, 0.0, 0.8],
        &[vec![1.0, 0.0], vec![1.0, 0.0], vec![0.0, 0.0]],
    );
    nodes.exposures.column_mut(1).fill(0.0);
    nodes.readings[1] = vec![(1, 1.3)];
    // [η⁰ of mark 0 | η⁰ of mark 1 | a | ν | ln σ]
    let theta = [-0.2, 0.0, 0.3, 0.1, 0.2, 0.0, 0.9, 0.8, 1.1, 0.06_f64.ln()];
    let gh = GaussHermite::new(31).expect("rule");
    let (a, b, noise) = (theta[6], theta[7], theta[9].exp());
    let points: Vec<f64> = (0..=1400).map(|i| -7.0 + 0.01 * i as f64).collect();
    let mut density: Vec<f64> = points.iter().map(|&z| gaussian(z, 0.0, 1.0)).collect();
    for n in 0..3 {
        if n > 0 {
            let phi = (-theta[8] * nodes.gaps[n - 1]).exp();
            density = points
                .iter()
                .map(|&to| {
                    let moved = points.iter().zip(&density).map(|(&from, p)| p * gaussian(to, phi * from, 1.0 - phi * phi));
                    0.01 * moved.sum::<f64>()
                })
                .collect();
        }
        for (z, p) in points.iter().zip(density.iter_mut()) {
            let eta = theta[n] - 0.5 * a * a + a * z;
            *p *= (nodes.counts[[n, 0]] * eta - nodes.exposures[[n, 0]] * eta.exp()).exp();
            for &(_, value) in &nodes.readings[n] {
                *p *= gaussian(value, theta[3 + n] + b * z, noise * noise);
            }
        }
    }
    let exact = (0.01 * density.iter().sum::<f64>()).ln();
    let value = slopes_at::<10>(&nodes, &gh, &theta, 1, &[1]).base;
    assert!((value - exact).abs() < 1e-6, "filter {value} vs dense integral {exact}");
    assert_eq!(derivative_mismatches::<10>(&nodes, &gh, &theta, 1, &[1], 1e-5), Vec::<String>::new());
}

/// A reading conditions the survival after it and adds nothing to it. Under a static
/// factor every spell is a ratio of one-dimensional integrals.
#[test]
fn a_reading_moves_the_survival_after_it_and_adds_no_factor_2961() {
    let mut nodes = subject(
        &[0.5, 1.0, 1.5, 2.0],
        &[0.7, 0.0, 0.9, 0.0],
        &[vec![0.0, 0.0], vec![0.0, 0.0], vec![0.0, 0.0], vec![1.0, 0.0]],
    );
    nodes.exposures.column_mut(1).fill(0.0);
    nodes.readings[1] = vec![(1, 1.4)];
    let (base, a, b, noise) = (-0.4, 0.8, 0.9, 0.3_f64);
    let gh = GaussHermite::new(33).expect("rule");
    let eta0 = [base, 0.0, base, 0.0, base, 0.0, base, 0.0];
    let inputs = SubjectInputs {
        nodes: &nodes,
        eta0: &eta0,
        loadings: &[a, b],
        rates: &[0.0],
        time_scale: 1.0,
        gh: &gh,
        continuation_gap: 0.0,
        log_normaliser: None,
        log_noise: &[(1, noise.ln())],
    };
    let spells = super::marginal::spells(&inputs, &[true, true]).expect("spells");
    assert_eq!(spells.len(), 1);
    let rate = |z: f64| (base - 0.5 * a * a + a * z).exp();
    let integral = |f: &dyn Fn(f64) -> f64| -> f64 {
        (0..=20_000).map(|i| -10.0 + 0.001 * i as f64).map(|z| 0.001 * gaussian(z, 0.0, 1.0) * f(z)).sum()
    };
    let read = |z: f64| gaussian(1.4, b * z, noise * noise);
    let before = integral(&|z| (-0.7 * rate(z)).exp());
    let at_reading = integral(&|z| (-0.7 * rate(z)).exp() * read(z));
    let after = integral(&|z| (-1.6 * rate(z)).exp() * read(z));
    let exact = before * after / at_reading;
    assert!((spells[0].log_survival - exact.ln()).abs() < 1e-7, "{} vs {}", spells[0].log_survival, exact.ln());
    let hazard = integral(&|z| (-1.6 * rate(z)).exp() * read(z) * rate(z)) / after;
    let intensity = spells[0].intensities.as_ref().expect("an event closes the spell")[0];
    assert!((intensity - hazard).abs() < 1e-6 * hazard, "{intensity} vs {hazard}");
}

/// Two marks read at one time covary through the fitted factor, which is no evidence
/// for another. The readings `√2 L e_i`, with `L Lᵀ` the predictive covariance `S`, have
/// covariance `S` over the two subjects, so the covariance score is zero in every entry.
#[test]
fn marks_read_together_leave_no_covariance_score_2961() {
    let (loadings, noise) = ([0.8, -0.5], [0.6_f64, 0.9]);
    let s: [[f64; 2]; 2] = [[0.64 + 0.36, -0.4], [-0.4, 0.25 + 0.81]];
    let first = s[0][0].sqrt();
    let factor = [[first, s[1][0] / first], [0.0, (s[1][1] - s[1][0] * s[1][0] / s[0][0]).sqrt()]];
    let gh = GaussHermite::new(9).expect("rule");
    let subjects: Vec<SubjectResiduals> = factor
        .iter()
        .map(|column| {
            let mut nodes = subject(&[0.0], &[0.0], &[vec![0.0, 0.0]]);
            nodes.readings[0] = (0..2).map(|d| (d, std::f64::consts::SQRT_2 * column[d])).collect();
            let inputs = SubjectInputs {
                nodes: &nodes,
                eta0: &[0.0, 0.0],
                loadings: &loadings,
                rates: &[0.7],
                time_scale: 1.0,
                gh: &gh,
                continuation_gap: 0.0,
                log_normaliser: None,
                log_noise: &[(0, noise[0].ln()), (1, noise[1].ln())],
            };
            let mut read = None;
            forward_filter(&inputs, None, &[true, true], true, &mut |node| read = Some(node.reading_scores()))
                .expect("filter");
            let (own, pairs) = read.expect("one node");
            SubjectResiduals {
                times: vec![0.0],
                scores: own.iter().map(|&(_, score, _)| score).collect(),
                curvatures: own.iter().map(|&(_, _, variance)| variance).collect(),
                fourth_cumulants: vec![0.0; 2],
                pairs: pairs.iter().map(|&(d, e, covariance)| (0, d, e, covariance)).collect(),
            }
        })
        .collect();
    let determinant = s[0][0] * s[1][1] - s[0][1] * s[1][0];
    let information = [[s[1][1] / determinant, -s[0][1] / determinant], [-s[1][0] / determinant, s[0][0] / determinant]];
    let [score, ..] = covariance_score(&subjects, 2, 0.0, 1.0);
    assert!(score.iter().all(|m| m.abs() < 1e-12), "{score:?}, where a pair adds {}", information[0][1]);
    let form = |v: &[f64], w: &[f64]| -> f64 {
        (0..2).map(|d| (0..2).map(|e| v[d] * information[d][e] * w[e]).sum::<f64>()).sum()
    };
    let (v, v_slope) = ([0.6, 0.8], [-0.8, 0.6]);
    let (value, slope) = direction_information(&subjects, 2, 1.0, &v, Some(&v_slope));
    let kappa = form(&v, &v);
    assert!((value - 2.0 * kappa * kappa).abs() < 1e-12, "{value} vs {}", 2.0 * kappa * kappa);
    let exact = 2.0 * 4.0 * kappa * form(&v, &v_slope);
    assert!((slope - exact).abs() < 1e-12, "{slope} vs {exact}");
}

/// A cohort whose first diagnosis and laboratory value share an Ornstein-Uhlenbeck
/// state: `value = 120 + 15 (0.8 z + 0.5 ε)` twice a year.
fn simulate_measured_cohort(subjects: usize, seed: u64) -> EventHistoryCohort {
    let mut rng = Rng(seed);
    let (follow_up, step) = (3.0, 0.02);
    let phi = (-0.4_f64 * step).exp();
    let subjects = (0..subjects)
        .map(|s| {
            let mut z = rng.normal();
            let mut history = SubjectHistory {
                id: format!("s{s}"),
                entry: 0.0,
                exit: follow_up,
                events: Vec::new(),
                segments: vec![CovariateSegment { start: 0.0, row: 0 }],
                readings: Vec::new(),
            };
            for i in 0..150 {
                let time = step * f64::from(i);
                if i % 25 == 0 {
                    let value = 120.0 + 15.0 * (0.8 * z + 0.5 * rng.normal());
                    history.readings.push(Reading { time, mark: 1, value });
                }
                let hazard = (-1.6 + 1.1 * z).exp();
                if history.events.is_empty() && rng.uniform() < 1.0 - (-hazard * step).exp() {
                    history.events.push(Event { time: time + 0.5 * step, mark: 0 });
                }
                z = phi * z + (1.0 - phi * phi).sqrt() * rng.normal();
            }
            history
        })
        .collect();
    EventHistoryCohort {
        mark_names: vec!["diagnosis".to_string(), "lab".to_string()],
        mark_kinds: vec![MarkKind::Once, MarkKind::Measured],
        covariate_names: Vec::new(),
        covariate_levels: Vec::new(),
        covariates: Array2::zeros((1, 0)),
        subjects,
    }
}

/// A laboratory value and a diagnosis that share a latent state: the fit finds the
/// noise of the assay and the shared state, a high value raises the forecast risk, a
/// reading after the cutoff changes nothing, and the reloaded model forecasts the same.
#[test]
fn a_measured_mark_moves_the_risk_it_shares_a_state_with_2961() {
    install_diagnostic_logger();
    let mut cohort = simulate_measured_cohort(60, 5);
    let started = std::time::Instant::now();
    let fit = fit_event_history_formulas(&mut cohort, &["1"], BlockwiseFitOptions::default(), None).expect("fit");
    let noise = fit.measurement_noise();
    emit(&format!(
        "[2961] rank {} in {:.1} s, noise {noise:?}, covariance {:?}",
        fit.rank(),
        started.elapsed().as_secs_f64(),
        fit.covariance
    ));
    assert_eq!(noise.len(), 1);
    assert!((noise[0].1 - 7.5).abs() < 2.0, "the assay's noise is 7.5, the fit gives {}", noise[0].1);
    assert!(fit.rank() >= 1 && fit.covariance[[0, 1]] > 0.0);
    let predictor = predictor_of(&fit, &cohort);
    let baseline = predictor.baseline_rates(array![[1.0]].view(), 0).expect("baseline");
    assert!((baseline[[0, 1]] - 120.0).abs() < 6.0, "the mean value is 120, the fit gives {}", baseline[[0, 1]]);
    let kinds = cohort.mark_kinds.clone();
    let history = |values: &[(f64, f64)]| {
        let mut history = SubjectHistory {
            id: "new".to_string(),
            entry: 0.0,
            exit: 1.0,
            events: Vec::new(),
            segments: vec![CovariateSegment { start: 0.0, row: 0 }],
            readings: Vec::new(),
        };
        for &(time, value) in values {
            history.record(&kinds, time, 1, Some(value)).expect("a reading");
        }
        history
    };
    let risk = |predictor: &EventHistoryPredictor, history: &SubjectHistory| {
        let forecast = predictor
            .forecast(&ForecastRequest {
                history,
                covariates: cohort.covariates.view(),
                stratum: 0,
                horizons: &[2.0],
                future: &[],
            })
            .expect("forecast");
        assert_eq!(forecast.expected_counts[[0, 1]], 0.0, "a measured mark never fires");
        forecast.expected_counts[[0, 0]]
    };
    let unread = risk(&predictor, &history(&[]));
    let low = risk(&predictor, &history(&[(0.4, 100.0), (0.9, 102.0)]));
    let high = risk(&predictor, &history(&[(0.4, 140.0), (0.9, 143.0)]));
    emit(&format!("[2961] one-year risk: low {low:.4}, unread {unread:.4}, high {high:.4}"));
    assert!(low < 0.8 * unread && high > 1.2 * unread, "low {low}, unread {unread}, high {high}");
    let longer = SubjectHistory { exit: 1.5, ..history(&[(0.4, 140.0), (0.9, 143.0), (1.4, 90.0)]) };
    assert_eq!(risk(&predictor, &longer.prefix(1.0, &kinds).expect("prefix")), high);
    let text = predictor.saved_text().expect("saved");
    let reloaded = EventHistoryPredictor::from_saved_bytes(text.as_bytes()).expect("reloaded");
    assert_eq!(risk(&reloaded, &history(&[(0.4, 140.0), (0.9, 143.0)])), high);
}

/// What a measured mark's rows may be, and where they land.
#[test]
fn readings_are_checked_and_become_nodes_of_their_own_2961() {
    let mut cohort = simulate_measured_cohort(2, 1);
    let kinds = cohort.mark_kinds.clone();
    let history = &mut cohort.subjects[0];
    assert!(history.record(&kinds, 1.0, 1, None).is_err(), "a reading needs its value");
    assert!(history.record(&kinds, 1.0, 0, Some(2.0)).is_err(), "an event has none");
    cohort.validate().expect("valid");
    let nodes = expand_nodes(&cohort, 3, 0).expect("nodes");
    let (unit, first) = (&nodes.units[0], &nodes.subjects[0]);
    let read: Vec<(f64, f64)> = (0..first.len())
        .filter(|&n| first.only_reads(n))
        .map(|n| (first.times[n], unit.centre + unit.scale * first.readings[n][0].1))
        .collect();
    let given: Vec<(f64, f64)> = cohort.subjects[0].readings.iter().map(|r| (r.time, r.value)).collect();
    assert_eq!(read.len(), given.len());
    for ((t, value), (at, reading)) in read.iter().zip(&given) {
        assert!(t == at && (value - reading).abs() < 1e-9 * reading.abs(), "({t}, {value}) vs ({at}, {reading})");
    }
    assert!(first.exposures.column(1).iter().all(|&w| w == 0.0), "a measured mark has no compensator");
    for (time, mark) in [(3.5, 1), (-0.1, 1), (1.0, 0)] {
        let mut wrong = cohort.clone();
        wrong.subjects[0].readings.push(Reading { time, mark, value: 1.0 });
        assert!(wrong.validate().is_err(), "a reading of mark {mark} at {time} is accepted");
    }
    cohort.subjects[0].events = vec![Event { time: 1.0, mark: 1 }];
    assert!(cohort.validate().is_err(), "an event of a measured mark is accepted");
}

/// Where every cell has one width the mesh ceiling is level 1. The step from there to
/// level 2 is checked like any other: a fit that level 1 resolves is returned, and one
/// it does not resolve is refused with the move it still makes. A hundred people move the
/// slope by 0.29 posterior sd from level 0 to 1 and by 0.019 from 1 to 2; forty times as
/// many by `√40` times that.
#[test]
fn a_fit_at_the_mesh_ceiling_is_checked_before_it_is_refused() {
    let fitted = |scale: usize| {
        let mut cohort = EventHistoryCohort {
            mark_names: vec!["event".to_string()],
            mark_kinds: vec![MarkKind::Recurrent],
            covariate_names: Vec::new(),
            covariate_levels: Vec::new(),
            covariates: Array2::zeros((1, 0)),
            subjects: (0..100 * scale)
                .map(|i| SubjectHistory {
                    readings: Vec::new(),
                    id: format!("s{i}"),
                    entry: 0.0,
                    exit: 2.0,
                    events: vec![Event { time: if i < 40 * scale { 1.0 } else { 2.0 }, mark: 0 }],
                    segments: vec![CovariateSegment { start: 0.0, row: 0 }, CovariateSegment { start: 1.0, row: 0 }],
                })
                .collect(),
        };
        cohort.validate().expect("valid");
        assert_eq!(cohort.mesh_refinement_ceiling(), 1);
        // Without covariates, the linear term's column is time.
        let mut spec = EventHistorySpec::new(vec![linear_spec()]);
        spec.quadrature_order = 2;
        super::family::fit_at_rank(&cohort, &spec, 0, None, None, None, 0, 2)
    };
    let resolved = fitted(1).expect("level 1 resolves the slope").quadrature;
    assert_eq!((resolved.mesh_refinement, resolved.mesh.candidate), (1, 2));
    assert!(resolved.mesh.coefficient_shift <= 0.05, "{:?}", resolved.mesh);
    let refusal = fitted(40).err().expect("level 1 does not resolve the slope").to_string();
    assert!(refusal.contains("mesh refinement 1 still moves"), "{refusal}");
}
