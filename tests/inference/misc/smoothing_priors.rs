//! Priors on the smoothing parameters, and the posterior of them that a fit can be asked for.

use crate::common::{config, dataset, fit_standard, noisy_curve, numbers, table};
use gam::data::EncodedDataset;
use gam::estimate::{FitOptions, UnifiedFitResult};
use gam::inference::rho_posterior::{
    RhoPosteriorNotComputed, RhoPosteriorOutcome, WeightTailShape,
};
use gam::test_support::rng::TestRng;
use gam::types::RhoPrior;
use gam::{
    FitConfig, FitRequest, FitResult, StandardFitResult, fit_from_formula, fit_model, materialize,
};
use gam_math::probability::normal_cdf;
use std::f64::consts::TAU;

/// The Gaussian fit of `formula`, with a `change` to the options that it would have.
#[track_caller]
fn fit_with(
    formula: &str,
    data: &EncodedDataset,
    change: impl FnOnce(&mut FitOptions),
) -> StandardFitResult {
    let model = materialize(formula, data, &config("gaussian")).expect("materialize");
    let FitRequest::Standard(mut request) = model.request else {
        panic!("`{formula}` does not make a standard request");
    };
    change(&mut request.options);
    match fit_model(FitRequest::Standard(request)) {
        Ok(FitResult::Standard(fit)) => fit,
        Ok(_) => panic!("`{formula}` did not return the standard fit"),
        Err(error) => panic!("`{formula}` failed: {error:?}"),
    }
}

#[track_caller]
fn fit_under(prior: RhoPrior, formula: &str, data: &EncodedDataset) -> StandardFitResult {
    fit_with(formula, data, |options| options.rho_prior = prior)
}

/// Ten groups of 24 rows. The mean of group `j` is `slope` (j - 4.5).
fn groups(seed: u64, slope: f64, sd: f64) -> (EncodedDataset, Vec<f64>) {
    let mut rng = TestRng::new(seed);
    let means: Vec<f64> = (0..240).map(|i| slope * ((i % 10) as f64 - 4.5)).collect();
    let y: Vec<f64> = means.iter().map(|mean| mean + sd * rng.normal()).collect();
    let names = (0..240).map(|i| format!("g{}", i % 10)).collect();
    (table(&[("y", numbers(&y)), ("g", names)]), means)
}

/// With the rate r = -ln(tail) / upper this prior adds ρ/2 + r exp(-ρ/2) to the criterion. The
/// second term falls with ρ, so a larger r moves the minimum up for any data (#463).
#[test]
fn a_tighter_prior_smooths_more() {
    let (data, _) = groups(463, 0.0, 1.0);
    let lambdas = [(0.1, 0.05), (5.0, 0.05), (10.0, 0.01), (100.0, 0.5)].map(|(upper, tail)| {
        let prior = RhoPrior::PenalizedComplexity { upper, tail_prob: tail };
        fit_under(prior, "y ~ group(g)", &data).fit.lambdas[0]
    });
    assert!(lambdas.is_sorted_by(|tight, loose| tight > loose), "{lambdas:?}");
}

/// The mean of 24 rows has a standard error of 0.031.
#[test]
fn a_prior_does_not_hide_clear_groups() {
    let (data, means) = groups(464, 1.0, 0.15);
    for prior in [RhoPrior::Flat, RhoPrior::PenalizedComplexity { upper: 0.5, tail_prob: 0.05 }] {
        let fit = fit_under(prior.clone(), "y ~ group(g)", &data);
        let fitted = fit.design.design.dot(&fit.fit.beta);
        let missed = fitted.iter().zip(&means).map(|(fit, mean)| (fit - mean).powi(2)).sum::<f64>();
        let error = (missed / 240.0).sqrt();
        assert!(error < 0.06, "{prior:?}: the groups are off by {error}");
    }
}

/// A smooth once put its own default in the place of the prior, and only a Matérn smooth did
/// not. A gamma prior of shape 1 and rate 0 is flat, so it is no prior either (#2463).
#[test]
fn a_prior_reaches_every_kind_of_smooth_2463() {
    let [x, y] = noisy_curve(200, 2463, 0.2, |x| (TAU * x).sin());
    let mut rng = TestRng::new(2464);
    let z: Vec<f64> = x.iter().map(|_| rng.unit()).collect();
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    for term in [
        "s(x, k=24, double_penalty=false)",
        "s(x)",
        "s(x, bs=\"cr\")",
        "tps(x, z)",
        "duchon(x, centers=20)",
        "matern(x, centers=20)",
        "te(x, z)",
    ] {
        let search = |prior: RhoPrior| {
            fit_under(prior, &format!("y ~ {term}"), &data).fit.log_lambdas.to_vec()
        };
        let free = search(RhoPrior::Flat);
        let flat = search(RhoPrior::GammaPrecision { shape: 1.0, rate: 0.0 });
        assert_eq!(free, flat, "`{term}` has a default for one kind of flat prior only");
        // The data pull with half the rank at most, the prior with 16 for each unit. The search
        // ends near -23, so a prior for weights close to that is above all of them.
        let low = free.iter().copied().fold(f64::INFINITY, f64::min);
        let high = free.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mean = if low > -12.0 { low - 6.0 } else { high + 6.0 };
        let held = search(RhoPrior::Normal { mean, sd: 0.25 });
        for (k, rho) in held.iter().enumerate() {
            assert!((rho - mean).abs() < 2.0, "`{term}` ρ[{k}] is {rho}, the prior is at {mean}");
        }
    }
}

/// The prior weighs as much as 200,000 coefficients and has its mode at 1000. The penalty acts
/// on x over its standard deviation, and the 41 squares of that add up to 41.
#[test]
fn every_name_of_a_penalty_sets_its_gamma_prior() {
    let x: Vec<f64> = (-20..=20).map(f64::from).collect();
    let y: Vec<f64> = x.iter().map(|x| 5.0 * x).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let fit = |name: &str| {
        let priors = vec![(name.to_string(), 100_001.0, 100.0)];
        let config = FitConfig { penalty_block_gamma_priors: priors, ..config("gaussian") };
        fit_from_formula("y ~ linear(x)", &data, &config)
    };
    let fits = ["x", "x:0", "penalty:0", "0", "LinearTermRidge"].map(|name| match fit(name) {
        Ok(FitResult::Standard(fit)) => (fit.fit.lambdas[0], fit.fit.beta[1]),
        Ok(_) => panic!("{name}: not the standard fit"),
        Err(error) => panic!("{name}: {error}"),
    });
    let (lambda, slope) = fits[0];
    assert_eq!(fits, [(lambda, slope); 5]);
    assert!((lambda / 1000.0 - 1.0).abs() < 0.05, "λ is {lambda}");
    let expected = 5.0 * 41.0 / (41.0 + lambda);
    assert!((slope / expected - 1.0).abs() < 1e-4, "the slope is {slope}, not {expected}");

    let error = fit("linear").err().expect("no penalty has this name").to_string();
    for part in ["penalty block label(s): linear", "LinearTermRidge"] {
        assert!(error.contains(part), "{error}");
    }
}

/// The name of one penalty wins over the name of its term, in any order. Two names of the same
/// penalty are refused.
#[test]
fn the_name_of_a_penalty_wins_over_the_name_of_its_term() {
    let (data, _) = groups(466, 1.0, 0.1);
    let fit = |priors: &[(&str, f64)]| {
        let priors = priors.iter().map(|&(name, shape)| (name.to_string(), shape, 1.0)).collect();
        let config = FitConfig { penalty_block_gamma_priors: priors, ..config("gaussian") };
        fit_from_formula("y ~ group(g)", &data, &config)
    };
    let held = ("g:0", 1000.0);
    for priors in [&[("g", 1000.0)][..], &[("g", 1.0), held], &[held, ("g", 1.0)]] {
        let lambda = match fit(priors) {
            Ok(FitResult::Standard(fit)) => fit.fit.lambdas[0],
            Ok(_) => panic!("{priors:?}: not the standard fit"),
            Err(error) => panic!("{priors:?}: {error}"),
        };
        assert!((lambda / 1000.0 - 1.0).abs() < 0.1, "{priors:?}: λ is {lambda}");
    }
    let error = fit(&[held, ("penalty:0", 1.0)]).err().expect("two names").to_string();
    assert!(error.contains("ambiguous"), "{error}");
}

#[test]
fn a_flat_gamma_prior_changes_nothing() {
    let [x, y] = noisy_curve(60, 465, 0.3, |x| 2.0 * x);
    let data = dataset(&[("x", &x), ("y", &y)]);
    let fits = [vec![], vec![("x".to_string(), 1.0, 0.0)]].map(|priors| {
        let config = FitConfig { penalty_block_gamma_priors: priors, ..config("gaussian") };
        match fit_from_formula("y ~ linear(x)", &data, &config).expect("the fit") {
            FitResult::Standard(fit) => {
                (fit.fit.lambdas.to_vec(), fit.fit.beta.to_vec(), fit.fit.reml_score())
            }
            _ => panic!("not the standard fit"),
        }
    });
    assert_eq!(fits[0], fits[1]);
}

/// Four groups with a level of their own, a wave in `x`, an idle `z` and a noisy answer `b`.
fn grouped_wave() -> EncodedDataset {
    let column = |value: fn(usize, f64, f64) -> f64| -> Vec<f64> {
        (0..200)
            .map(|i| value(i, (i * 37 % 200) as f64 / 199.0, (i as f64 * 12.9898).sin()))
            .collect()
    };
    dataset(&[
        ("g", &column(|i, _, _| (i % 4) as f64)),
        ("x", &column(|_, x, _| x)),
        ("z", &column(|i, _, _| (i as f64 * 0.618).fract())),
        ("y", &column(|i, x, noise| (i % 4) as f64 + (12.0 * x).sin() + 0.2 * noise)),
        ("b", &column(|_, x, noise| f64::from((12.0 * x).sin() + 2.0 * noise > 0.0))),
    ])
}

/// A prior on the precision of `g` once left out the search for the length scale of the smooth.
#[test]
fn a_prior_on_one_term_leaves_the_search_for_a_length_scale_on() {
    let data = grouped_wave();
    let fit = |priors: &[(f64, f64)]| {
        let priors = priors.iter().map(|&(shape, rate)| ("g".to_string(), shape, rate)).collect();
        let config = FitConfig { penalty_block_gamma_priors: priors, ..config("gaussian") };
        fit_standard("y ~ matern(x, k=12) + group(g)", &data, &config)
    };
    // The prior with shape 1 and rate 0 is flat.
    let [without, flat, strong] =
        [fit(&[]), fit(&[(1.0, 0.0)]), fit(&[(100_000.0, 100.0)])];
    let [a, b] = [&without, &flat].map(|fit| fit.fit.reml_score().expect("a criterion"));
    assert!((a - b).abs() < 1e-6 * a.abs(), "the criterion is {a}, and {b} with a flat prior");
    let [a, b] = [&without, &flat].map(|fit| fit.design.design.dot(&fit.fit.beta));
    for (a, b) in a.iter().zip(&b) {
        assert!((a - b).abs() < 1e-3, "{a} without a prior, {b} with a flat one");
    }
    let penalties = &strong.design.penaltyinfo;
    let of_g = penalties.iter().position(|info| info.termname.as_deref() == Some("g"));
    let lambda = strong.fit.lambdas[of_g.expect("the penalty of g")];
    assert!((lambda / 1000.0 - 1.0).abs() < 0.05, "λ is {lambda}");
    assert!(strong.kappa_timing.is_some(), "the length scale was not searched");
}

/// The first of these was fitted without its limits, the second without the prior, and the third
/// at the curvature where the search starts.
#[test]
fn priors_are_refused_where_the_fit_does_not_read_them() {
    let data = grouped_wave();
    for (family, formula, name, part) in [
        ("gaussian", "y ~ bounded(x, min=0, max=3) + group(g)", "g", "bounded()"),
        ("binomial", "b ~ x + group(g) + link(type=flexible(logit))", "g", "a flexible link"),
        ("gaussian", "y ~ curv(x, z)", "penalty:0", "curv()"),
    ] {
        let priors = vec![(name.to_string(), 2.0, 1.0)];
        let config = FitConfig { penalty_block_gamma_priors: priors, ..config(family) };
        let error = fit_from_formula(formula, &data, &config).err().expect(formula).to_string();
        for part in ["precision_hyperpriors is not supported", part] {
            assert!(error.contains(part), "{formula}: {error}");
        }
    }
}

/// The posterior is a diagnosis after the fit. Nobody pays for it without a request, and the
/// request does not change the model (#938, #3010), also when the answers 0 and 1 say so little
/// that the posterior needs a sampler (#979). Without a proper prior that one did not end
/// (#2450).
#[test]
fn the_posterior_of_the_smoothing_parameters_comes_on_request_only() {
    let [x, y] = noisy_curve(300, 938, 0.3, |x| (TAU * x).sin());
    let curve = dataset(&[("x", &x), ("y", &y)]);
    let mut rng = TestRng::new(979);
    let [mut x, mut z, mut y] = [(); 3].map(|()| Vec::new());
    for _ in 0..600 {
        let at = [(); 2].map(|()| 4.0 * rng.unit() - 2.0);
        let probability = normal_cdf((0.8 * at[0]).sin() + 0.5 * (0.6 * at[1]).cos());
        x.push(at[0]);
        z.push(at[1]);
        y.push(f64::from(rng.unit() < probability));
    }
    let answers = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    for (formula, data, vague) in [
        ("y ~ s(x)", &curve, false),
        ("y ~ duchon(x, z, centers=10, scale_dims=true)", &answers, true),
    ] {
        let usual = fit_standard(formula, data, &config("gaussian")).fit;
        let unasked = |options: &mut FitOptions| assert!(options.skip_rho_posterior_inference);
        let plain = fit_with(formula, data, unasked).fit;
        let [asked, again] = [(); 2].map(|()| {
            fit_with(formula, data, |options| options.skip_rho_posterior_inference = false).fit
        });
        let none = RhoPosteriorOutcome::NotComputed(RhoPosteriorNotComputed::InferenceNotRequested);
        for fit in [&usual, &plain] {
            assert_eq!(fit.artifacts.rho_posterior, none);
            assert!(fit.artifacts.rho_posterior_escalation.is_none());
        }

        let RhoPosteriorOutcome::Assessed(found) = &asked.artifacts.rho_posterior else {
            panic!("no posterior: {:?}", asked.artifacts.rho_posterior);
        };
        let WeightTailShape::Pareto(shape) = found.tail_shape else {
            panic!("the weights of a real fit have a tail, not {:?}", found.tail_shape);
        };
        let (draws, effective) = (found.n_samples as f64, found.effective_sample_size);
        assert!(shape.is_finite() && draws >= 2.0, "{found:?}");
        assert!((1.0 - 1e-9..=draws * (1.0 + 1e-9)).contains(&effective), "{found:?}");
        assert!(!vague || asked.artifacts.rho_posterior_escalation.is_some(), "{found:?}");

        let text = |fit: &UnifiedFitResult| serde_json::to_string(fit).expect("the fit as JSON");
        assert!(text(&asked) == text(&again), "{formula}: the same request, another answer");
        let mut model = asked.clone();
        model.artifacts.rho_posterior = none;
        model.artifacts.rho_posterior_escalation = None;
        assert!(text(&model) == text(&plain), "{formula}: the request changed the model");
    }
}
