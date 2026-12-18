//! Binomial fits with each link, as it is, with a flexible part and as a blend.

use crate::common::{config, dataset, fit_standard, prediction_input, saved};
use gam::FitConfig;
use gam::estimate::BlockRole;
use gam::inference::model::FittedModel;
use gam::predict::FittedModelPredictExt;
use gam::sample::{SamplingConfig, sample_saved_model};
use gam::terms::basis::BasisOptions;
use gam::test_support::rng::TestRng;
use gam::types::InverseLink;
use gam_math::probability::normal_cdf;
use gam_math::special::logistic;
use gam_inference::predict::predict_gam;
use ndarray::Array1;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Uniform};
use std::f64::consts::PI;

/// The log-log and the Cauchy link could be named but not fitted (#2158).
#[test]
fn a_binomial_fit_uses_the_link_it_was_asked_for() {
    let n = 4000;
    let mut rng = TestRng::new(2158);
    let [x, uniform] = [(3.0, -1.5), (1.0, 0.0)]
        .map(|(width, from)| -> Vec<f64> { (0..n).map(|_| from + width * rng.unit()).collect() });
    let links: [(&str, fn(f64) -> f64); 5] = [
        ("logit", logistic),
        ("probit", normal_cdf),
        ("cloglog", |eta| -(-eta.exp()).exp_m1()),
        ("loglog", |eta| (-(-eta).exp()).exp()),
        ("cauchit", |eta| 0.5 + eta.atan() / PI),
    ];
    let truth = [0.3, 1.2];
    for (link, inverse) in links {
        let hit = |(x, uniform): (&f64, &f64)| {
            f64::from(*uniform < inverse(truth[0] + truth[1] * x))
        };
        let y: Vec<f64> = x.iter().zip(&uniform).map(hit).collect();
        let data = dataset(&[("x", &x), ("y", &y)]);
        let formula = format!("y ~ x + link(type={link})");
        let fit = fit_standard(&formula, &data, &config("binomial"));
        let design = fit.design.design.to_dense();
        let fit = fit.fit;
        let family = fit.likelihood_family.clone().expect("a family");
        assert_eq!(family.link.link_function().name(), link);
        let errors = fit.beta_standard_errors().expect("standard errors");
        for ((beta, truth), error) in fit.beta.iter().zip(truth).zip(errors) {
            assert!((beta - truth).abs() <= 4.5 * error, "{link}: {beta} ± {error}, not {truth}");
        }

        // A logit fits data of the Cauchy link with nearly the same coefficients, but not with
        // the same probabilities.
        let offset = Array1::zeros(n);
        let eta = design.dot(&fit.beta);
        let mean = predict_gam(design, fit.beta.view(), offset.view(), family);
        let mean = mean.expect("probabilities").mean;
        let expected = eta.mapv(inverse);
        for ((mean, p), eta) in mean.iter().zip(&expected).zip(&eta) {
            assert!((mean - p).abs() <= 1e-12, "{link}: {mean} at {eta}, not {p}");
        }
        let deviance = deviance(&y, &expected);
        let gap = (fit.deviance - deviance).abs();
        assert!(gap <= 1e-9 * deviance, "{link}: {}, not {deviance}", fit.deviance);
    }
}

/// The likelihood of separated classes has no maximum. The Firth correction gives them one, and
/// was refused for the last two links (#2158). The maxima are from a grid over both coefficients.
#[test]
fn separated_classes_have_a_firth_fit_with_every_link_2158() {
    let x: Vec<f64> = (0..10).map(|i| (2.0 * f64::from(i) - 9.0) / 9.0).collect();
    let y: Vec<f64> = x.iter().map(|x| f64::from(*x > 0.0)).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let firth = FitConfig { firth: true, ..config("binomial") };
    for (link, maximum) in [
        ("logit", [0.0, 4.367923]),
        ("probit", [0.0, 2.532649]),
        ("cloglog", [-0.385961, 2.807578]),
        ("loglog", [0.385961, 2.807578]),
        ("cauchit", [0.0, 3.086746]),
    ] {
        let formula = format!("y ~ linear(x, double_penalty=false) + link(type={link})");
        let fit = fit_standard(&formula, &data, &firth).fit;
        for (found, exact) in fit.beta.iter().zip(maximum) {
            assert!((found - exact).abs() < 1e-4, "{link}: {}, not {maximum:?}", fit.beta);
        }
        let errors = fit.beta_standard_errors().expect("standard errors");
        assert!(errors.iter().all(|&e| 0.0 < e && e.is_finite()), "{link}: errors of {errors}");
    }
}

/// The same two links were accepted as the base of a flexible one and failed inside the solver
/// (#2155).
#[test]
fn a_flexible_link_keeps_its_base() {
    let mut rng = TestRng::new(2155);
    let [mut x, mut y] = [(); 2].map(|()| Vec::new());
    for _ in 0..600 {
        let at = 4.0 * rng.unit() - 2.0;
        x.push(at);
        y.push(f64::from(rng.unit() < logistic(0.8 * at)));
    }
    let data = dataset(&[("x", &x), ("y", &y)]);
    let [first, others @ ..] = ["cloglog", "loglog", "cauchit"].map(|link| {
        let formula = format!("y ~ x + link(type=flexible({link}))");
        let fit = fit_standard(&formula, &data, &config("binomial"));
        assert!(fit.wiggle_degree.is_some() && fit.wiggle_knots.is_some(), "{link}: not flexible");
        assert!(fit.fit.deviance.is_finite(), "{link}: {}", fit.fit.deviance);
        fit.fit.beta
    });
    for other in others {
        assert_eq!(other.len(), first.len());
        let gap = (&other - &first).mapv(f64::abs).fold(0.0_f64, |a, b| a.max(*b));
        assert!(gap > 1e-4, "{other} is the fit with another base");
    }
}

/// The deviance of the responses `y` at the probabilities `mean`.
fn deviance<'a>(y: &[f64], mean: impl IntoIterator<Item = &'a f64>) -> f64 {
    let of_row = |(&y, &p): (&f64, &f64)| if y == 1.0 { p.ln() } else { (1.0 - p).ln() };
    -2.0 * y.iter().zip(mean).map(of_row).sum::<f64>()
}

/// A fit with a flexible link came back with its base link and said nothing (#1596), and a
/// prediction bent the link at another place than the fit (#2141).
#[test]
fn a_flexible_link_corrects_a_wrong_base() {
    let cases: [(&str, fn(f64) -> f64, [f64; 2]); 2] = [
        ("cloglog", |eta| -(-eta.exp()).exp_m1(), [-0.5, 1.8]),
        ("cauchit", |eta| 0.5 + eta.atan() / PI, [-0.3, 2.5]),
    ];
    for (link, inverse, [level, slope]) in cases {
        let mut rng = TestRng::new(1596);
        let mut x: Vec<f64> = (0..2000).map(|_| 5.0 * rng.unit() - 2.5).collect();
        x.sort_by(f64::total_cmp);
        let hit = |x: &f64| f64::from(rng.unit() < inverse(level + slope * x));
        let y: Vec<f64> = x.iter().map(hit).collect();
        let data = dataset(&[("x", &x), ("y", &y)]);
        let model = |link: &str| {
            saved(&format!("y ~ x + link(type={link})"), &data, &config("binomial"))
        };
        let of = |model: &FittedModel| model.unified().expect("a fit").deviance;
        let base = of(&model("logit"));
        let possible = base - of(&model(link));
        let flexible = model("flexible(logit)");
        let gain = base - of(&flexible);
        assert!(possible > 5.0, "{link}: the data hardly tell it from the base: {possible}");
        assert!(gain > 0.25 * possible, "{link}: a gain of {gain}, where {possible} is possible");
        let part = flexible.unified().and_then(|fit| fit.block_by_role(BlockRole::LinkWiggle));
        assert!(part.is_some(), "{link}: the fit has no flexible part");

        let predictor = flexible.predictor().expect("a predictor");
        let rows = prediction_input(&flexible, &data);
        let mean = predictor.predict_plugin_response(&rows).expect("probabilities").mean;
        let (fitted, predicted) = (of(&flexible), deviance(&y, &mean));
        let gap = (fitted - predicted).abs();
        assert!(gap <= 1e-6 * fitted, "{link}: the deviance is {fitted}, predicted {predicted}");
        let falls = mean.windows(2).into_iter().map(|w| w[0] - w[1]).fold(0.0, f64::max);
        assert!(falls <= 1e-9, "{link}: the link falls by {falls}");
    }
}

/// A smooth density integrates its own slope to zero, so in the draws the score of a coefficient
/// with a flat prior averages to zero. The intercept has one. The walls of the link don't hold it.
#[test]
fn draws_of_a_flexible_link_follow_its_likelihood() {
    let mut rng = TestRng::new(4630);
    let [mut x, mut y] = [(); 2].map(|()| Vec::new());
    for _ in 0..200 {
        let at = 5.0 * rng.unit() - 2.5;
        x.push(at);
        y.push(f64::from(rng.unit() < -(-(1.8 * at - 0.5).exp()).exp_m1()));
    }
    let data = dataset(&[("x", &x), ("y", &y)]);
    let model = saved("y ~ x + link(type=flexible(logit))", &data, &config("binomial"));
    let headers = model.training_headers.as_ref();
    let config = SamplingConfig { n_samples: 1000, seed: 4630 };
    let draws =
        sample_saved_model(&model, data.values.view(), &data.column_map(), headers, &config)
            .expect("draws");
    assert_eq!(draws.sampler.label(), "hmc");
    assert!(draws.converged, "rhat {} ess {}", draws.rhat, draws.ess);

    let link = model.saved_link_wiggle().expect("a saved link").expect("a flexible link");
    let walls = link.never_falling().expect("the walls of the link");
    let x = Array1::from_vec(x);
    let score = |draw: ndarray::ArrayView1<'_, f64>| -> f64 {
        let warp = draw.slice(ndarray::s![2..]);
        let slack = walls.a.dot(&warp) - &walls.b;
        assert!(slack.iter().all(|slack| *slack > -1e-6), "a draw has a falling link: {slack}");
        let index = x.mapv(|x| draw[0] + draw[1] * x);
        let basis = |options| link.constrained_basis(&index, options).expect("the link's basis");
        let slope = basis(BasisOptions::first_derivative()).dot(&warp) + 1.0;
        let eta = &index + &basis(BasisOptions::value()).dot(&warp);
        let rows = eta.iter().zip(&slope).zip(&y);
        rows.map(|((eta, slope), y)| (y - logistic(*eta)) * slope).sum()
    };
    let scores: Array1<f64> = draws.samples.rows().into_iter().map(score).collect();
    let error = scores.std(1.0) / draws.ess.sqrt();
    let mean = scores.mean().expect("draws");
    assert!(mean.abs() < 5.0 * error, "the score averages to {mean}, {} errors", mean / error);
}

/// The joint fit of a link with knots of its own once stopped (#872). The plain link is the limit
/// of a flexible one at large smoothing, so it fits no better (#2668). It is the second truth.
#[test]
fn a_flexible_link_can_have_knots_of_its_own_872() {
    let cases: [(&str, u64, usize, f64, fn(f64) -> f64); 2] = [
        ("x", 7, 600, 3.0, |x| normal_cdf(1.8 * (0.7 * x).tanh())),
        ("s(x)", 0, 300, 2.5, |x| normal_cdf(0.8 * x)),
    ];
    for (mean, seed, n, width, truth) in cases {
        let mut rng = StdRng::seed_from_u64(seed);
        let place = Uniform::new(-width, width).expect("a law");
        let unit = Uniform::new(0.0, 1.0).expect("a law");
        let x: Vec<f64> = (0..n).map(|_| place.sample(&mut rng)).collect();
        let y: Vec<f64> =
            x.iter().map(|&x| f64::from(unit.sample(&mut rng) < truth(x))).collect();
        let data = dataset(&[("y", &y), ("x", &x)]);
        let fit = |formula: &str| fit_standard(formula, &data, &config("binomial"));
        let plain = fit(&format!("y ~ {mean} + link(type=probit)")).fit.deviance;
        for knots in ["", " + linkwiggle(internal_knots=4)"] {
            let formula = format!("y ~ {mean} + link(type=flexible(probit)){knots}");
            let flexible = fit(&formula);
            assert!(flexible.wiggle_knots.is_some(), "`{formula}` has no flexible part");
            let deviance = flexible.fit.deviance;
            assert!(deviance <= plain + 1e-3 * (1.0 + plain), "`{formula}`: {deviance}, {plain}");
        }
    }
}

/// The parts of a blend once did not reach the solver (#1598). The truth is one of them.
#[test]
fn a_blended_link_fits_as_well_as_its_best_part_1598() {
    let truth = |x: &f64| logistic(0.3 + 1.5 * x);
    let mut rng = StdRng::seed_from_u64(7);
    let place = Uniform::new(-2.0, 2.0).expect("a law");
    let unit = Uniform::new(0.0, 1.0).expect("a law");
    let x: Vec<f64> = (0..1500).map(|_| place.sample(&mut rng)).collect();
    let y: Vec<f64> = x.iter().map(|x| f64::from(unit.sample(&mut rng) < truth(x))).collect();
    let data = dataset(&[("y", &y), ("x", &x)]);
    let fit = |link: &str| {
        fit_standard(&format!("y ~ x + link(type={link})"), &data, &config("binomial"))
    };
    let blend = fit("blended(logit, probit)");
    let best = ["logit", "probit"].map(|link| fit(link).fit.deviance).into_iter().fold(
        f64::INFINITY,
        f64::min,
    );
    let family = blend.fit.likelihood_family.clone().expect("a family");
    assert!(matches!(family.link, InverseLink::Mixture(_)), "{family:?}");
    let found = blend.fit.deviance;
    assert!(found <= best + 1.0, "the blend has the deviance {found}, its best part {best}");
    let (design, offset) = (blend.design.design.to_dense(), Array1::zeros(y.len()));
    let mean = predict_gam(design, blend.fit.beta.view(), offset.view(), family);
    let mean = mean.expect("probabilities").mean;
    let predicted = deviance(&y, &mean);
    assert!((found - predicted).abs() <= 1e-6 * found, "{found} fitted, {predicted} predicted");
    let square: f64 = mean.iter().zip(&x).map(|(p, x)| (p - truth(x)).powi(2)).sum();
    let error = (square / x.len() as f64).sqrt();
    assert!(error < 0.04, "the probabilities are {error} from the truth");
}
