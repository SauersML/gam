#![cfg(test)]
//! Fits of a prepared model: the ones with a closed form, the steps of the direct fit, the start of
//! a link warp, and what a fit that chose a strength publishes.

use super::*;
use crate::fit_orchestration::{FitConfig, FitRequest, materialize};
use crate::survival::location_scale::family_solver::{
    aft_absolute_newton_direction, aft_resolvable_trial_count,
};
use gam_data::EncodedDataset as Dataset;
use gam_terms::penalty_spec::PenaltySpec;
use gam_test_support::coefficient_difference_penalty;
use gam_test_support::rng::TestRng;

/// One coefficient that every row shares.
pub(super) fn constant(n: usize) -> ParameterBlockInput {
    ParameterBlockInput {
        design: DesignMatrix::from(Array2::ones((n, 1))),
        offset: Array1::zeros(n),
        penalties: Vec::new(),
        nullspace_dims: Vec::new(),
        initial_log_lambdas: None,
        initial_beta: None,
    }
}

/// The powers of a covariate that runs from −1 to 1. Only the highest one has a penalty.
pub(super) fn powers(n: usize, degree: usize) -> ParameterBlockInput {
    let x = Array1::linspace(-1.0, 1.0, n);
    let design = Array2::from_shape_fn((n, degree + 1), |(i, k)| f64::powi(x[i], k as i32));
    let mut penalty = Array2::zeros((degree + 1, degree + 1));
    penalty[[degree, degree]] = 1.0;
    ParameterBlockInput {
        design: DesignMatrix::from(design),
        penalties: vec![PenaltySpec::Dense(penalty)],
        nullspace_dims: vec![degree],
        ..constant(n)
    }
}

/// A time block of its designs at entry, at exit and in rate, whose offset has the rate `offset`.
pub(super) fn time_block(designs: [Array2<f64>; 3], offset: f64) -> TimeBlockInput {
    let (n, width) = designs[1].dim();
    let [entry, exit, rate] = designs.map(DesignMatrix::from);
    TimeBlockInput {
        design_entry: entry,
        design_exit: exit,
        design_derivative_exit: rate,
        offset_entry: Array1::zeros(n),
        offset_exit: Array1::zeros(n),
        derivative_offset_exit: Array1::from_elem(n, offset),
        penalties: vec![Array2::eye(width)],
        nullspace_dims: Vec::new(),
        initial_log_lambdas: None,
        initial_beta: None,
    }
}

/// Event times whose logarithm is normal around `mean`, a function of a covariate that runs from
/// −1 to 1.
pub(super) fn lognormal_times(
    n: usize,
    mean: impl Fn(f64) -> f64,
    sd: f64,
    seed: u64,
) -> Array1<f64> {
    let mut rng = TestRng::new(seed);
    Array1::linspace(-1.0, 1.0, n).mapv(|x| (mean(x) + sd * rng.normal()).exp())
}

/// Rows that end in events at `age_exit`, with a time basis of six functions that rise in `log t`.
pub(super) fn lognormal_spec(
    age_exit: &Array1<f64>,
    location: ParameterBlockInput,
    log_sigma: ParameterBlockInput,
) -> SurvivalLocationScaleSpec {
    const WIDTH: usize = 6;
    let n = age_exit.len();
    let log_t = age_exit.mapv(f64::ln);
    let low = log_t.fold(f64::INFINITY, |low, &t| low.min(t));
    let span = log_t.fold(f64::NEG_INFINITY, |high, &t| high.max(t)) - low;
    let steepness = 6.0 / span;
    let exit = Array2::from_shape_fn((n, WIDTH), |(i, j)| {
        let center = low + span * (j as f64 + 0.5) / WIDTH as f64;
        1.0 / (1.0 + (-steepness * (log_t[i] - center)).exp())
    });
    let mut rate = exit.mapv(|value| steepness * value * (1.0 - value));
    rate /= &age_exit.view().insert_axis(Axis(1));
    let guard = DEFAULT_SURVIVAL_LOCATION_SCALE_DERIVATIVE_GUARD;
    SurvivalLocationScaleSpec {
        age_entry: Array1::from_elem(n, 1e-9),
        age_exit: age_exit.clone(),
        event_target: Array1::ones(n),
        weights: Array1::ones(n),
        inverse_link: probit(),
        derivative_guard: guard,
        time_block: TimeBlockInput {
            penalties: vec![coefficient_difference_penalty(WIDTH, 1)],
            ..time_block([Array2::zeros((n, WIDTH)), exit, rate], guard)
        },
        threshold_block: CovariateBlockKind::Static(location),
        log_sigma_block: CovariateBlockKind::Static(log_sigma),
        timewiggle_block: None,
        linkwiggle_block: None,
        baseline_theta_tangents: None,
    }
}

/// With one location and one scale the model is the lognormal distribution, whose likeliest
/// location and scale are the mean and the standard deviation of `log t`. The fit stops where the
/// log-likelihood has no digits left, so it does for many rows and for large weights, whose
/// gradients never come below a fixed bound (#2112), and it accepts no stalled search (#3185).
/// The last fit starts where the Hessian is indefinite (#3090).
#[test]
fn a_fit_with_one_scale_reaches_its_closed_form_2112() {
    for (n, mean, sd, seed, weight, start) in [
        (50, -0.3, 0.8, 31, 1.0, None),
        (800, -0.3, 0.8, 3185, 1.0, None),
        (20_000, -0.3, 0.8, 70, 1.0, None),
        (2_000, 1.5, 0.7, 2112, 1.0, None),
        (1_500, 1.2, 0.6, 7, 500.0, None),
        (400, 1.4, 0.5, 3090, 1.0, Some(3.0)),
    ] {
        let age_exit = lognormal_times(n, |_| mean, sd, seed);
        let log_t = age_exit.mapv(f64::ln);
        let (center, spread) = (log_t.mean().expect("there are rows"), log_t.std(0.0));
        let from = |value: f64| ParameterBlockInput {
            initial_beta: start.map(|_: f64| array![value]),
            ..constant(n)
        };
        let far = center + start.unwrap_or(0.0) * spread;
        let spec = SurvivalLocationScaleSpec {
            weights: Array1::from_elem(n, weight),
            ..lognormal_spec(&age_exit, from(far), from(spread.ln()))
        };
        let prepared = prepare_survival_location_scale_model(&spec).expect("a model");
        assert!(prepared.is_reduced_parametric_aft());
        let fit = fit_survival_location_scale_spec(spec)
            .unwrap_or_else(|refusal| panic!("{n} rows of weight {weight}: {refusal}"));
        let (location, sigma) = (fit.beta_threshold()[0], fit.beta_log_sigma()[0].exp());
        // What the log-likelihood lacks, for one row and one unit of weight.
        let (miss, ratio) = ((location - center) / sigma, spread / sigma);
        let gap = 0.5 * ((ratio - 1.0) * (ratio + 1.0) + miss * miss) - ratio.ln();
        assert!(
            gap.abs() <= 1e-11,
            "{n} rows of weight {weight}: {location} and {sigma} for {center} and {spread}"
        );
    }
}

/// The step of the direct fit is `Q|Λ|⁻¹Qᵀg`: Newton's own where the Hessian is positive definite,
/// and uphill where it is not (#3090). A slope along a direction without curvature has no step.
#[test]
fn the_direct_step_takes_every_curvature_by_its_size_3090() {
    let (sin, cos) = 0.3_f64.sin_cos();
    let q = array![[cos, -sin], [sin, cos]];
    // The eigensolver wants one rounded value in both triangles, which the mean of the two is.
    let hessian = |spectrum: [f64; 2]| {
        let product = q.dot(&Array2::from_diag(&Array1::from_iter(spectrum))).dot(&q.t());
        (&product + &product.t()) * 0.5
    };
    let assert_close = |found: &Array1<f64>, exact: &Array1<f64>| {
        let close = found.iter().zip(exact).all(|(found, exact)| (found - exact).abs() <= 1e-13);
        assert!(close, "{found} for {exact}");
    };
    let slope = array![0.7, -1.1];
    for (spectrum, negative) in [([3.0, -0.5], 1), ([3.0, 0.5], 0)] {
        let step = aft_absolute_newton_direction(&hessian(spectrum), &slope, 0).expect("a step");
        let along = q.t().dot(&slope);
        let scaled = &along / &array![3.0, 0.5];
        assert_close(&step.delta, &q.dot(&scaled));
        assert_close(&array![step.decrement], &array![along.dot(&scaled)]);
        assert_close(&array![step.min_eigenvalue], &array![spectrum[1]]);
        assert_eq!(step.negative_curvature, negative);
    }

    let flat = hessian([2.0, 0.0]);
    let (curved, level) = (q.column(0).to_owned(), q.column(1).to_owned());
    let step = aft_absolute_newton_direction(&flat, &(&curved * 1.5), 0).expect("a step");
    assert_close(&step.delta, &(&curved * 0.75));
    let refusal = |hessian: &Array2<f64>, slope: &Array1<f64>| {
        aft_absolute_newton_direction(hessian, slope, 0).err().expect("a refusal").to_string()
    };
    let refused = refusal(&flat, &(&curved * 1.5 + &level * 0.25));
    assert!(refused.contains("no resolved curvature"), "{refused}");

    // Two triangles that differ in their last bit were summed apart (#1561).
    let off = -0.02_f64;
    let refused = refusal(&array![[1.0, off], [off.next_up(), 2.0]], &slope);
    assert!(refused.contains("not symmetric"), "{refused}");
}

/// A line search tries a step only while the gain that it promises can be told from the rounding of
/// the log-likelihood (#3185).
#[test]
fn a_line_search_ends_at_the_rounding_of_the_likelihood_3185() {
    let band = f64::powi(2.0, -10);
    // The first step, the slope, the gain by curvature, the factor from step to step, the band.
    for (search, trials) in [
        ([1.0, 1.0, 0.0, 0.5, band], 10),
        ([0.25, 4.0, 0.0, 0.5, band], 10),
        ([1.0, 1.0, 0.0, 0.9, 0.5], 7),
        // Away from a saddle the gains are the squares of the steps.
        ([1.0, 0.0, 2.0, 0.5, band], 5),
        ([1.0, 1e-9, 0.0, 0.5, 1e-9], 0),
        ([1e-3, 1e-7, 0.0, 0.5, 1e-9], 0),
        ([1.0, -1.0, 0.0, 0.5, 0.0], 0),
        ([1.0, f64::NAN, 0.0, 0.5, 0.0], 0),
        ([f64::INFINITY, 1.0, 0.0, 0.5, 0.0], 0),
    ] {
        let [first, slope, curvature, factor, band] = search;
        let found = aft_resolvable_trial_count(first, slope, curvature, factor, band);
        assert_eq!(found, trials, "{search:?}");
    }
}

/// A fit that chose a strength publishes the covariance that allows for it, in the caller's
/// coefficients. The last step of the fit once dropped it, and `gam predict` then refused every
/// saved model with a smooth (#2677, #2903).
#[test]
fn a_fit_with_a_strength_publishes_its_corrected_covariance_2677() {
    let n = 300;
    let age_exit = lognormal_times(n, |x| 1.0 + x * x, 0.35, 20260731);
    for link in [probit(), InverseLink::Standard(StandardLink::Cauchit)] {
        let spec = SurvivalLocationScaleSpec {
            inverse_link: link.clone(),
            ..lognormal_spec(&age_exit, powers(n, 2), constant(n))
        };
        let fit = fit_survival_location_scale_spec(spec)
            .unwrap_or_else(|refusal| panic!("{link:?}: {refusal}"));
        assert!(fit.outer_iterations > 0 && !fit.lambdas.is_empty(), "{link:?}: a chosen strength");
        let conditional = fit.covariance_conditional.as_ref().expect("a covariance").diag();
        let corrected = fit.covariance_corrected.as_ref().expect("a corrected covariance").diag();
        assert_eq!(corrected.len(), conditional.len());
        let pairs = || corrected.iter().zip(&conditional).map(|(&new, &old)| (new, old));
        let wider = pairs().all(|(new, old)| new >= old * (1.0 - 1e-9))
            && pairs().any(|(new, old)| new > old * (1.0 + 1e-9));
        assert!(wider, "{link:?}: {corrected} after {conditional}");
        let inference = fit.inference.as_ref().expect("an inference block");
        assert!(inference.smoothing_correction.is_some(), "{link:?}");
        assert!(inference.smoothing_correction_method.is_some(), "{link:?}");
        assert!(fit.beta_standard_errors_corrected().is_some(), "{link:?}");
    }
}

/// The criterion of a fit with a link warp has more than one optimum, and the start decides which
/// one is published. The start of a warp that brings none must not lead to a less likely fit than
/// others do. Zero is the one it had before (#2695).
#[test]
fn a_link_warp_without_strengths_starts_towards_the_likeliest_fit_2695() {
    let n = 240_u32;
    // Log-logistic times on a grid of quantiles, of which every fifth is censored.
    let data = Dataset::from_rows(
        ["entry", "exit", "event", "x"],
        (0..n).map(|i| {
            let u = (f64::from(i) + 0.5) / f64::from(n);
            let x = 2.0 * u - 1.0;
            let exit = (u / (1.0 - u)).powf(1.0 / 1.6) * (0.4 * x).exp() * 10.0 + 1.0;
            [0.0, exit, f64::from(u8::from(i % 5 != 0)), x]
        }),
    );
    let config = FitConfig {
        survival_likelihood: Some("location-scale".to_string()),
        time_degree: 3,
        time_num_internal_knots: 6,
        ..FitConfig::default()
    };
    for (degree, knots) in [(2, 3), (4, 4)] {
        let formula = format!(
            "Surv(entry, exit, event) ~ 1 + x + linkwiggle(degree={degree}, internal_knots={knots})"
        );
        let model = materialize(&formula, &data, &config).expect("the formula is accepted");
        let FitRequest::SurvivalLocationScale(request) = model.request else {
            panic!("{formula} is a location-scale survival model");
        };
        let warp = request.wiggle.expect("the formula asks for a warp");
        let mut pilot = request.spec.clone();
        pilot.linkwiggle_block = None;
        let pilot = fit_survival_location_scale_terms(request.data, pilot, &request.kappa_options)
            .expect("the fit without a warp");
        let criterion = |start: Option<f64>| {
            let basis = select_survival_link_wiggle_basis_from_pilot(
                &pilot,
                request.spec.age_exit.view(),
                &WiggleBlockConfig {
                    degree: warp.degree,
                    num_internal_knots: warp.num_internal_knots,
                    penalty_order: 2,
                    double_penalty: warp.double_penalty,
                },
                &warp.penalty_orders,
            )
            .expect("the warp has a basis");
            let mut block = linkwiggle_block_input_from_selected_basis(basis);
            assert!(block.initial_log_lambdas.is_none(), "a selected basis brings no strengths");
            block.initial_log_lambdas =
                start.map(|start| Array1::from_elem(block.penalties.len(), start));
            let mut spec = request.spec.clone();
            spec.linkwiggle_block = Some(block);
            fit_survival_location_scale_terms(request.data, spec, &request.kappa_options)
                .map(|fit| fit.fit.reml_score().expect("a penalized fit has a criterion"))
        };
        let chosen = criterion(None).expect("the fit from the chosen start");
        let others = [0.0, 2.0, 4.0].map(|start| criterion(Some(start)).ok());
        let likeliest = others.into_iter().flatten().fold(f64::INFINITY, f64::min);
        // Two certified searches of one optimum agree within `1/(2n)`.
        assert!(
            likeliest.is_finite() && chosen <= likeliest + 0.5 / f64::from(n),
            "degree {degree}: {chosen} from the chosen start, {others:?} from 0, 2 and 4"
        );
    }
}
