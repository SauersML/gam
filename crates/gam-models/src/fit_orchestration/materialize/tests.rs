//! A formula, a table and a configuration become the request that is fitted, or a refusal that names
//! what the model cannot use.
#![cfg(test)]

use super::*;
use crate::fit_orchestration::fit_from_formula;
use crate::survival::lognormal_kernel::{FrailtyScale, FrailtySpec, HazardLoading};
use gam_problem::{BlockRole, FailureCategory};
use gam_terms::inference::formula_dsl::{LinkMode, parse_formula};
use ndarray::{Array1, Array2, Axis, array};

/// Four people with an event code and one more column, `z`.
fn people_with(codes: [f64; 4], z: [f64; 4]) -> Dataset {
    let ages = [[40.0, 43.0], [41.0, 46.0], [42.0, 47.0], [44.0, 49.0]];
    let bmi = [22.0, 24.0, 27.0, 29.0];
    let rows = (0..4).map(|i| [ages[i][0], ages[i][1], codes[i], bmi[i], z[i]]);
    Dataset::from_rows(["age_entry", "age_exit", "event", "bmi", "z"], rows)
}

fn people() -> Dataset {
    people_with([1.0, 0.0, 1.0, 0.0], [-1.0, -0.2, 0.3, 1.2])
}

/// Forty people followed from the time zero.
fn follow_up() -> Dataset {
    let rows = (0..40_u32).map(|row| {
        let (event, t) = (row % 3 != 0, f64::from(row));
        [0.0, 0.5 + 0.25 * t, f64::from(event), (0.7 * t).sin(), (1.9 * t).cos()]
    });
    Dataset::from_rows(["entry", "exit", "event", "x", "z"], rows)
}

/// Uniform numbers in [0, 1), the same on every machine.
fn uniform(mut state: u64) -> impl FnMut() -> f64 {
    move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn text(value: &str) -> Option<String> {
    Some(value.to_string())
}

fn likelihood(name: &str) -> FitConfig {
    FitConfig { survival_likelihood: text(name), ..FitConfig::default() }
}

fn family(name: &str) -> FitConfig {
    FitConfig { family: text(name), ..FitConfig::default() }
}

fn link(name: &str) -> FitConfig {
    FitConfig { link: text(name), ..FitConfig::default() }
}

/// A marginal slope of the score `z`.
fn slope(formula: &str) -> FitConfig {
    FitConfig {
        slope_formula: text(formula),
        z_column: text("z"),
        ..FitConfig::default()
    }
}

/// The request of a Gaussian model `y ~ x` with a formula for its noise.
fn location_scale<'a>(data: &'a Dataset, noise: &str) -> GaussianLocationScaleFitRequest<'a> {
    let config = FitConfig { noise_formula: text(noise), ..family("gaussian") };
    let model = materialize("y ~ x", data, &config).expect("a mean and a noise");
    let FitRequest::GaussianLocationScale(request) = model.request else {
        panic!("a noise formula asks for a location-scale fit");
    };
    request
}

fn assert_refused(data: &Dataset, cases: &[(&str, FitConfig, &[&str])]) {
    for (formula, config, expected) in cases {
        let Err(error) = materialize(formula, data, config) else {
            panic!("`{formula}` was accepted; expected {expected:?}");
        };
        assert_eq!(error.failure_category(), FailureCategory::Input, "`{formula}`: {error}");
        let message = error.to_string();
        for part in expected.iter() {
            assert!(message.contains(part), "`{formula}`: no `{part}` in: {message}");
        }
    }
}

/// Ignored, each of these would leave the user with another model than the one written down.
#[test]
fn a_term_or_argument_the_model_cannot_use_is_refused_by_name() {
    let survival = "Surv(age_entry, age_exit, event) ~ bmi";
    let survival_slope = |formula: &str| FitConfig {
        survival_likelihood: text("marginal-slope"),
        ..slope(formula)
    };
    let noise = |formula: &str, config: FitConfig| FitConfig {
        noise_formula: text(formula),
        ..config
    };
    let scale = || FrailtyScale::Fixed { sigma: 0.5 };
    let shifted = |config: FitConfig| FitConfig {
        frailty: FrailtySpec::GaussianShift { scale: scale() },
        ..noise("1", config)
    };
    let multiplied = |config: FitConfig| FitConfig {
        frailty: FrailtySpec::HazardMultiplier { scale: scale(), loading: HazardLoading::Full },
        ..noise("1", config)
    };
    let prior = |config: FitConfig| FitConfig {
        penalty_block_gamma_priors: vec![("bmi".to_string(), 2.0, 1.0)],
        ..config
    };
    let wiggled_slope = "1 + linkwiggle(degree=2, internal_knots=3)";
    assert_refused(&people(), &[
        ("bmi ~ z + timewiggle(internal_knots=4)", FitConfig::default(), &["timewiggle(...)", "survival"]),
        ("bmi ~ z + survmodel(spec=net)", FitConfig::default(), &["survmodel(...)", "survival"]),
        ("bmi ~ z + linkwiggle(internal_knots=4)", FitConfig::default(), &["linkwiggle(...)", "binomial"]),
        (
            "bmi ~ z",
            FitConfig { family: text("poisson"), ..link("flexible(log)") },
            &["flexible(...)", "non-binomial"],
        ),
        ("bmi ~ z + link(type=flexible(log))", family("poisson"), &["flexible(...)", "non-binomial"]),
        ("bmi ~ z", noise("1", link("flexible(identity)")), &["flexible(...)", "non-binomial"]),
        (
            "Surv(age_entry, age_exit, event) ~ bmi + z",
            survival_slope("1"),
            &["survival marginal-slope reserves z column 'z'", "main formula"],
        ),
        (
            survival,
            survival_slope("1 + z"),
            &["survival marginal-slope reserves z column 'z'", "slope_formula"],
        ),
        // A likelihood the user named is not swapped for the one that has the term.
        (
            "Surv(age_entry, age_exit, event) ~ bmi + linkwiggle(degree=2, internal_knots=1)",
            likelihood("transformation"),
            &["linkwiggle(...) is not defined for", "survival_likelihood='transformation'"],
        ),
        (
            survival,
            noise("bmi", likelihood("transformation")),
            &["noise_formula requires", "the survival location-scale likelihood"],
        ),
        // #1767: the default likelihood is refused too when it is named.
        ("bmi ~ z", likelihood("transformation"), &["survival_likelihood", "Surv(...)"]),
        ("bmi ~ z", likelihood("weibull"), &["survival_likelihood", "Surv(...)"]),
        ("bmi ~ z", likelihood("location-scale"), &["survival_likelihood", "Surv(...)"]),
        ("bmi ~ z", likelihood("latent"), &["survival_likelihood", "Surv(...)"]),
        // #789
        (
            "event ~ bmi",
            FitConfig { family: text("transformation-normal"), ..slope("1") },
            &["transformation-normal", "marginal-slope family controls"],
        ),
        // #384: the bend of a marginal slope's score or link is a cubic.
        ("event ~ bmi", slope(wiggled_slope), &["score-warp", "degree must be 3"]),
        ("event ~ bmi + linkwiggle(degree=4, internal_knots=3)", slope("1"), &["degree must be 3"]),
        // The removed link names the one that learns the same properties.
        ("event ~ bmi + link(type=sas)", FitConfig::default(), &["`sas`; use `beta-logistic`"]),
        ("event ~ bmi + link(type=flexible(sas))", FitConfig::default(), &["`sas`; use `beta-logistic`"]),
        ("event ~ bmi", link("sas"), &["`sas`; use `beta-logistic`"]),
        (
            survival,
            FitConfig { link: text("sas"), ..likelihood("location-scale") },
            &["`sas`; use `beta-logistic`"],
        ),
        // #3014: two links that disagree.
        ("event ~ bmi + link(type=probit)", link("logit"), &["link(type=probit)", "link=\"logit\""]),
        (
            "event ~ bmi + link(type=flexible(probit))",
            link("cloglog"),
            &["link(type=flexible(probit))", "link=\"cloglog\""],
        ),
        (
            "event ~ bmi + link(type=logit)",
            link("blended(logit,probit)"),
            &["link(type=logit)", "link=\"blended(logit,probit)\""],
        ),
        ("event ~ bmi + link(type=flexible(beta-logistic))", FitConfig::default(), &["flexible"]),
        // #2999: a marginal slope is a probit model.
        ("event ~ bmi + link(type=logit)", slope("1"), &["requires link(type=probit)"]),
        ("event ~ bmi + link(type=flexible(logit))", slope("1"), &["requires link(type=probit)"]),
        (
            "event ~ bmi + link(type=blended(logit,probit,cloglog), rho=\"0.4,-0.1\")",
            slope("1"),
            &["requires link(type=probit)"],
        ),
        (
            "event ~ bmi + link(type=probit)",
            FitConfig { link: text("logit"), ..slope("1") },
            &["the link argument names 'logit'"],
        ),
        (
            "event ~ bmi",
            FitConfig { link: text("flexible(logit)"), ..slope("1") },
            &["the link argument names 'flexible(logit)'"],
        ),
        (
            survival,
            FitConfig { link: text("logit"), ..survival_slope("1") },
            &["survival marginal-slope", "the link argument names 'logit'"],
        ),
        ("bmi ~ age_entry", shifted(FitConfig::default()), &["frailty is not supported for location-scale"]),
        ("bmi ~ age_entry", multiplied(FitConfig::default()), &["frailty is not supported for location-scale"]),
        ("event ~ bmi", shifted(family("binomial")), &["frailty is not supported for location-scale"]),
        ("event ~ bmi", multiplied(family("binomial")), &["frailty is not supported for location-scale"]),
        (
            "bmi ~ age_entry",
            prior(noise("age_entry", FitConfig::default())),
            &["precision_hyperpriors is not supported for", "location-scale"],
        ),
        (
            "bmi ~ s(age_entry, k=4)",
            prior(family("transformation-normal")),
            &["precision_hyperpriors is not supported for", "transformation-normal"],
        ),
        (
            "event ~ bmi",
            prior(slope("1")),
            &["precision_hyperpriors is not supported for", "Bernoulli marginal-slope"],
        ),
        (
            survival,
            prior(likelihood("location-scale")),
            &["precision_hyperpriors is not supported for", "survival_likelihood='location-scale'"],
        ),
        (
            survival,
            prior(likelihood("latent")),
            &["precision_hyperpriors is not supported for", "survival_likelihood='latent'"],
        ),
        (
            survival,
            prior(likelihood("latent-binary")),
            &["precision_hyperpriors is not supported for", "survival_likelihood='latent-binary'"],
        ),
    ]);
}

/// Nothing in these rows determines the model, so the search would walk along a flat criterion.
#[test]
fn rows_that_cannot_be_fitted_are_refused_before_the_fit() {
    let survival = "Surv(age_entry, age_exit, event) ~ bmi";
    let weighted = |config: FitConfig| FitConfig { weight_column: text("z"), ..config };
    assert_refused(&people_with([0.0; 4], [-1.0, -0.2, 0.3, 1.2]), &[(
        survival,
        FitConfig { survival_likelihood: text("marginal-slope"), ..slope("1") },
        &["at least one target event"],
    )]);
    // #2276: there are events, but every one of them has weight zero.
    assert_refused(&people_with([1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]), &[(
        survival,
        weighted(FitConfig::default()),
        &["at least one target event with positive weight"],
    )]);
    // #2276: the first cause has events with weight, the second has none.
    assert_refused(&people_with([1.0, 2.0, 1.0, 0.0], [1.0, 0.0, 1.0, 1.0]), &[(
        survival,
        weighted(likelihood("transformation")),
        &["cause 2 of 2", "positive weight"],
    )]);
    assert_refused(&people_with([0.0, 1.0, 0.0, 1.0], [-0.58; 4]), &[(
        "event ~ bmi",
        slope("1"),
        &["z_column 'z' has zero weighted variance", "all 4 values ~= -0.580000", "a constant score"],
    )]);
    // #2277: the event of the first row lies in an interval of no width.
    let intervals = Dataset::from_rows(
        ["left", "right", "event", "bmi"],
        [[5.0, 5.0, 1.0, 22.0], [6.0, 9.0, 1.0, 24.0], [7.0, 10.0, 0.0, 27.0]],
    );
    assert_refused(&intervals, &[(
        "SurvInterval(left, right, event) ~ bmi",
        likelihood("latent"),
        &["requires a finite R > L", "row 1"],
    )]);
}

/// Each of these fitted the same model with and without the setting.
#[test]
fn a_survival_setting_the_fit_does_not_read_is_refused() {
    let data = follow_up();
    let law = |config: FitConfig| FitConfig {
        survival_distribution: "gumbel".to_string(),
        ..config
    };
    let baseline = |target: &str, config: FitConfig| FitConfig {
        baseline_target: target.to_string(),
        ..config
    };
    let plain = "Surv(entry, exit, event) ~ x";
    let warped = "Surv(entry, exit, event) ~ x + timewiggle(internal_knots=2)";
    let instead_of_a_warp = "let the scale vary with noise_formula";
    assert_refused(&data, &[
        (plain, law(likelihood("transformation")), &["a residual distribution"]),
        (plain, law(likelihood("weibull")), &["a residual distribution"]),
        (
            "Surv(entry, exit, event) ~ x + survmodel(distribution=gaussian)",
            likelihood("transformation"),
            &["a residual distribution"],
        ),
        (
            plain,
            FitConfig { link: text("logit"), ..law(likelihood("location-scale")) },
            &["a link already fixes the residual law"],
        ),
        (plain, baseline("gompertz", likelihood("weibull")), &["supports only baseline_target"]),
        (
            plain,
            FitConfig { baseline_rate: Some(0.1), ..likelihood("weibull") },
            &["does not use baseline_rate"],
        ),
        (
            plain,
            FitConfig { baseline_scale: Some(2.0), ..likelihood("transformation") },
            &["'linear' does not use baseline parameters"],
        ),
        (
            plain,
            FitConfig {
                baseline_makeham: Some(0.1),
                ..baseline("gompertz", likelihood("transformation"))
            },
            &["'gompertz' does not use baseline_scale or baseline_makeham"],
        ),
        (
            plain,
            FitConfig { time_num_internal_knots: 4, ..likelihood("weibull") },
            &["time_num_internal_knots would be ignored"],
        ),
        (
            "Surv(entry, exit, event) ~ 1 + timewiggle(internal_knots=2)",
            FitConfig {
                time_degree: 2,
                z_column: text("x"),
                ..baseline("gompertz", likelihood("marginal-slope"))
            },
            &["time_degree would be ignored"],
        ),
        (
            warped,
            baseline("weibull", likelihood("transformation")),
            &["not defined for survival_likelihood='transformation'", "a penalized monotone spline"],
        ),
        (
            warped,
            baseline("weibull", likelihood("weibull")),
            &["not defined for survival_likelihood='weibull'", "use survival_likelihood='transformation'"],
        ),
        (
            warped,
            baseline("weibull", likelihood("location-scale")),
            &["not defined for survival_likelihood='location-scale'", instead_of_a_warp],
        ),
        (
            warped,
            FitConfig {
                noise_formula: text("x"),
                ..baseline("weibull", likelihood("location-scale"))
            },
            &["not defined for survival_likelihood='location-scale'", instead_of_a_warp],
        ),
    ]);
    for (formula, config) in [
        (plain, law(likelihood("location-scale"))),
        (
            plain,
            FitConfig {
                baseline_scale: Some(2.0),
                baseline_shape: Some(1.2),
                ..baseline("weibull", likelihood("weibull"))
            },
        ),
        (
            plain,
            FitConfig {
                baseline_rate: Some(0.1),
                time_num_internal_knots: 4,
                ..baseline("gompertz", likelihood("transformation"))
            },
        ),
        (
            warped,
            FitConfig {
                z_column: text("z"),
                ..baseline("weibull", likelihood("marginal-slope"))
            },
        ),
    ] {
        materialize(formula, &data, &config)
            .unwrap_or_else(|error| panic!("a setting this fit reads was refused: {error}"));
    }
}

/// A refusal inside the fit reaches Python as the exception of its category (#2937).
#[test]
fn a_refusal_inside_a_survival_fit_keeps_its_category() {
    let data = follow_up();
    let latent = |name: &str| FitConfig {
        baseline_target: "weibull".to_string(),
        frailty: FrailtySpec::HazardMultiplier {
            scale: FrailtyScale::Fixed { sigma: 0.5 },
            loading: HazardLoading::Full,
        },
        ..likelihood(name)
    };
    let plain = "Surv(entry, exit, event) ~ x";
    let wiggled = "Surv(entry, exit, event) ~ x + linkwiggle(degree=3, internal_knots=3)";
    for (formula, config) in [
        (plain, FitConfig { z_column: text("z"), ..likelihood("marginal-slope") }),
        (plain, latent("latent")),
        (plain, latent("latent-binary")),
        (wiggled, likelihood("location-scale")),
    ] {
        let name = config.survival_likelihood.clone();
        let mut request = materialize(formula, &data, &config)
            .unwrap_or_else(|error| panic!("{name:?}: {error}"))
            .request;
        match &mut request {
            FitRequest::SurvivalMarginalSlope(request) => request.spec.weights[0] = -1.0,
            FitRequest::LatentSurvival(request) => request.spec.weights[0] = -1.0,
            // A link that its wiggle cannot bend.
            FitRequest::SurvivalLocationScale(request) => {
                request.spec.inverse_link =
                    InverseLink::BetaLogistic(BetaLogisticState::at(0.1, 0.0));
            }
            _ => panic!("{name:?} has a request of its own"),
        }
        let Err(error) = fit_model(request) else {
            panic!("{name:?}: the fit accepted what it cannot use");
        };
        assert_eq!(error.failure_category(), FailureCategory::Input, "{name:?}: {error}");
    }
}

/// A link stands in the formula or in the argument, and `flexible(...)` counts in either
/// (#2999, #3014).
#[test]
fn a_link_is_read_in_the_formula_and_in_the_argument() {
    use gam_problem::LinkFunction::{Logit, Probit};
    for (term, argument, expected) in [
        ("", None, None),
        (" + link(type=probit)", None, Some((Probit, false))),
        ("", Some("probit"), Some((Probit, false))),
        (" + link(type=probit)", Some("probit"), Some((Probit, false))),
        (" + link(type=flexible(probit))", None, Some((Probit, true))),
        ("", Some("flexible(probit)"), Some((Probit, true))),
        (" + link(type=probit)", Some("flexible(probit)"), Some((Probit, true))),
        (" + link(type=flexible(probit))", Some("probit"), Some((Probit, true))),
        ("", Some("logit"), Some((Logit, false))),
        (" + link(type=flexible(logit))", None, Some((Logit, true))),
    ] {
        let parsed = parse_formula(&format!("y ~ x{term}")).expect("a formula");
        let read = |choice: LinkChoice| (choice.link, matches!(choice.mode, LinkMode::Flexible));
        let choice = super::validation::resolve_link_spellings(parsed.linkspec.as_ref(), argument)
            .unwrap_or_else(|error| panic!("{term} {argument:?}: {error}"));
        assert_eq!(choice.map(read), expected, "{term} {argument:?}");
        if expected.is_none_or(|(link, _)| link == Probit) {
            let (base, choice) = super::marginal_slope::resolve_marginal_slope_link(
                parsed.linkspec.as_ref(),
                argument,
                "bernoulli marginal-slope",
            )
            .unwrap_or_else(|error| panic!("{term} {argument:?}: {error}"));
            assert_eq!(base, InverseLink::Standard(StandardLink::Probit));
            assert_eq!(choice.map(read), expected, "marginal slope: {term} {argument:?}");
        }
    }
}

/// A flexible link is the default link deviation of a marginal slope. A `linkwiggle(...)` with its
/// own settings goes before it (#2999).
#[test]
fn a_flexible_link_is_the_link_deviation_of_a_marginal_slope() {
    let data = people();
    for (response, likelihood) in [
        ("event", None),
        ("Surv(age_entry, age_exit, event)", text("marginal-slope")),
    ] {
        let deviation = |terms: &str, link: Option<&str>| {
            let config = FitConfig {
                link: link.map(str::to_string),
                survival_likelihood: likelihood.clone(),
                ..slope("1")
            };
            let model = materialize(&format!("{response} ~ bmi{terms}"), &data, &config)
                .unwrap_or_else(|error| panic!("{response}{terms} {link:?}: {error}"));
            let deviation = match model.request {
                FitRequest::BernoulliMarginalSlope(request) => request.spec.link_dev,
                FitRequest::SurvivalMarginalSlope(request) => request.spec.link_dev,
                _ => panic!("{response} asks for a marginal slope"),
            };
            deviation.map(|config| format!("{config:?}"))
        };
        assert_eq!(deviation("", None), None);
        assert_eq!(deviation("", Some("probit")), None);
        let default = deviation(" + linkwiggle()", None);
        assert!(default.is_some());
        assert_eq!(deviation("", Some("flexible(probit)")), default);
        let own = " + linkwiggle(degree=3, internal_knots=9, penalty_order=1)";
        assert_ne!(deviation(own, None), default);
        assert_eq!(deviation(own, Some("flexible(probit)")), deviation(own, None));
    }
}

/// Both options are needed: without them the link silently stayed the logit (#2094).
#[test]
fn a_formula_asks_for_the_shape_of_a_beta_logistic_link() {
    let data = people();
    let formula = "event ~ bmi + link(type=beta-logistic)";
    let model = materialize(formula, &data, &FitConfig::default()).expect("a learned link");
    let FitRequest::Standard(request) = model.request else {
        panic!("expected a standard fit request");
    };
    assert!(request.options.beta_logistic.is_some() && request.options.optimize_beta_logistic);
}

/// A column that repeats the level is left out and reported (#2627). With a bound it says something
/// the level does not, so it is refused.
#[test]
fn a_marginal_slope_leaves_out_a_column_that_repeats_the_level() {
    let rows = (0..6_u32).map(|row| {
        let t = f64::from(row);
        [f64::from(row % 2), t - 2.0, 1.0, 0.6 * t - 1.2]
    });
    let data = Dataset::from_rows(["event", "x", "same", "z"], rows);
    let model = materialize("event ~ x + same", &data, &slope("1")).expect("a marginal slope");
    let FitRequest::BernoulliMarginalSlope(request) = model.request else {
        panic!("expected a Bernoulli marginal-slope request");
    };
    let kept = &request.spec.marginalspec.linear_terms;
    assert_eq!(kept.iter().map(|term| term.name.as_str()).collect::<Vec<_>>(), ["x"]);
    assert!(model.inference_notes.iter().any(|note| note.contains("same")));
    let [removed] = model.unidentified_scalar_terms.as_slice() else {
        panic!("one record: {:?}", model.unidentified_scalar_terms);
    };
    assert_eq!(removed.formula, "bernoulli marginal-slope marginal formula");
    assert_eq!(removed.term, "same");
    assert!(removed.residual_norm <= removed.tolerance);
    assert_refused(&data, &[(
        "event ~ x + linear(same, min=0.0)",
        slope("1"),
        &["constrained linear term 'same' is redundant"],
    )]);
}

/// Centred at the earliest entry, the linear column of the time basis has one sign in all rows, and
/// the survival curve collapsed (#1790). The saved model has the centre of the fit, not one derived
/// a second time (#2470).
#[test]
fn a_left_truncated_fit_is_centred_at_the_median_exit() {
    let rows = (1..=9_u32).map(|row| {
        let exit = f64::from(row);
        [0.5, exit, f64::from(row % 3 != 2), (0.9 * exit).sin()]
    });
    let data = Dataset::from_rows(["entry", "exit", "event", "x"], rows);
    for terms in ["x", "x + linkwiggle(degree=2, internal_knots=1)"] {
        let formula = format!("Surv(entry, exit, event) ~ {terms}");
        let model = materialize(&formula, &data, &FitConfig::default())
            .unwrap_or_else(|error| panic!("{formula}: {error}"));
        let saved = model.survival_time_basis.expect("the time basis of the fit").anchor;
        let fitted = match &model.request {
            FitRequest::SurvivalTransformation(request) => request.spec.time_anchor,
            FitRequest::SurvivalLocationScale(_) => saved,
            _ => panic!("{formula}: expected a transformation or a location-scale fit"),
        };
        assert!((fitted - 5.0).abs() < 1e-9 && saved == fitted, "{formula}: {fitted}, {saved}");
    }
}

/// The longest list in a saved model has the same length for 400 rows and for 1,600, so no list
/// holds a number per row. The training design, the response and the working weights once did.
#[test]
fn a_saved_model_does_not_grow_with_the_training_rows() {
    fn longest_list(value: &serde_json::Value) -> usize {
        match value {
            serde_json::Value::Array(items) => {
                items.iter().map(longest_list).max().unwrap_or(0).max(items.len())
            }
            serde_json::Value::Object(fields) => fields.values().map(longest_list).max().unwrap_or(0),
            _ => 0,
        }
    }
    let [small, large] = [400_u32, 1600].map(|rows| {
        let rows = (0..rows).map(|row| {
            let x1 = 10.0 * f64::from(row) / f64::from(rows);
            let x2 = f64::from((row * 7) % 40) / 4.0;
            let noise = 0.3 * (1.7 * f64::from(row)).sin();
            [2.0 * (0.7 * x1).sin() + (0.4 * x2).cos() + noise, x1, x2]
        });
        let data = Dataset::from_rows(["y", "x1", "x2"], rows);
        let formula = "y ~ s(x1, k=6) + s(x2, k=6)".to_string();
        let saved = crate::inference::model_payload_builders::fit_formula_to_payload(
            formula,
            &data,
            &FitConfig::default(),
        )
        .expect("a Gaussian fit");
        let saved = serde_json::to_value(&saved).expect("a saved model");
        assert!(saved["full_conformal"].is_object(), "conformal intervals need their penalty");
        longest_list(&saved)
    });
    assert!(small == large && large < 400, "{small} against {large}");
}

/// The time basis of a Weibull fit has columns without data. The fit of two causes stopped at them
/// (#1590); their coefficients belong to the penalty.
#[test]
fn a_weibull_fit_of_two_causes_finds_the_effect_on_each() {
    let mut uniform = uniform(7);
    let mut wait = |rate: f64| -uniform().max(1e-300).ln() / rate;
    let rows = (0..320_u32).map(|row| {
        let age = 40.0 + 35.0 * f64::from(row) / 319.0;
        let x = (age - 55.0) / 10.0;
        let first = wait((-3.0 + 0.5 * x).exp());
        let second = wait((-3.2 - 0.5 * x).exp());
        let censored = wait(1.0 / 22.0);
        let exit = first.min(second).min(censored);
        let event = if exit == first { 1.0 } else if exit == second { 2.0 } else { 0.0 };
        [0.0, exit + 0.1, event, age]
    });
    let data = Dataset::from_rows(["entry", "exit", "event", "age"], rows);
    let formula = "Surv(entry, exit, event) ~ age";
    let fit = fit_from_formula(formula, &data, &likelihood("weibull"))
        .unwrap_or_else(|error| panic!("{error}"));
    let FitResult::SurvivalTransformation(fit) = fit else {
        panic!("expected a transformation fit");
    };
    assert_eq!(fit.fit.blocks.len(), 2, "one block for each cause");
    for (block, effect) in fit.fit.blocks.iter().zip([0.05, -0.05]) {
        // The shape, the level and the effect of a year.
        assert_eq!(block.beta.len(), 3);
        assert!((0.5..1.6).contains(&block.beta[0]), "shape {}", block.beta[0]);
        assert!((block.beta[2] - effect).abs() < 0.035, "{} against {effect}", block.beta[2]);
    }
}

/// A smooth of the noise with twenty or more functions stopped the joint fit (#1561).
#[test]
fn a_noise_smooth_may_have_many_functions() {
    let mut uniform = uniform(42);
    let mut x: Vec<f64> = (0..200).map(|_| uniform()).collect();
    x.sort_by(f64::total_cmp);
    let turn = std::f64::consts::TAU;
    let rows = x.chunks(2).flat_map(|pair| {
        let radius = (-2.0 * uniform().max(1e-300).ln()).sqrt();
        let angle = turn * uniform();
        let row = |x: f64, z: f64| [x, (turn * x).sin() + (0.1 + 0.2 * (turn * x).sin()) * z];
        [row(pair[0], radius * angle.cos()), row(pair[1], radius * angle.sin())]
    });
    let data = Dataset::from_rows(["x", "y"], rows);
    for functions in [20, 25, 30] {
        let config = FitConfig {
            noise_formula: Some(format!("1 + s(x, bs='tps', k={functions})")),
            ..family("gaussian")
        };
        if let Err(error) = fit_from_formula("y ~ s(x, bs='tps')", &data, &config) {
            panic!("k={functions}: {error}");
        }
    }
}

/// `y / s` with `log σ` lowered by `ln s` is the model of `y`. Without a level in the noise formula
/// no coefficient can take the shift, and the published σ was that of `y / s`.
#[test]
fn a_noise_formula_without_a_level_is_fitted_in_the_units_of_the_response() {
    let rows = (0..48_u32).map(|row| {
        let x = -2.0 + 4.0 * f64::from(row) / 47.0;
        [x, 0.7 * x + 0.3 * (1.3 * x).sin()]
    });
    let data = Dataset::from_rows(["x", "y"], rows);
    let units = 25.0_f64;
    let mut raw = location_scale(&data, "0 + x");
    raw.spec.y *= units;
    let mut lowered = location_scale(&data, "0 + x");
    lowered.spec.noise_offset -= units.ln();
    let [raw, lowered] = [raw, lowered]
        .map(|request| fit_gaussian_location_scale_model(request).expect("a fit without a level"));
    assert_eq!(raw.fit.fit.blocks.len(), 2);
    for (raw, lowered) in raw.fit.fit.blocks.iter().zip(&lowered.fit.fit.blocks) {
        let factor = if matches!(raw.role, BlockRole::Scale) { 1.0 } else { units };
        for (raw, lowered) in raw.beta.iter().zip(&lowered.beta) {
            let expected = factor * lowered;
            let error = (raw - expected).abs();
            assert!(error <= 1e-5 * (1.0 + expected.abs()), "{raw} against {expected}");
        }
    }
}

/// The change of units goes into the precision or into the gauge in front of it. Both are the same
/// fit: the same coefficients and covariances, and precisions that the gauge carries into each other
/// (#1561, #2623). The mode of a constrained fit follows its coefficients.
#[test]
fn both_ways_to_carry_the_units_give_one_fit() {
    let units = 140.0_f64;
    let rows = (0..48_u32).map(|row| {
        let x = -2.0 + 4.0 * f64::from(row) / 47.0;
        [x, 0.7 * x + 0.3 * (1.3 * x).sin()]
    });
    let data = Dataset::from_rows(["x", "y"], rows);
    let mut request = location_scale(&data, "1");
    request.options.compute_covariance = true;
    let offsets = GaussianLocationScaleRawOffsets::of(&request.spec);
    let fit = fit_gaussian_location_scale_terms(
        request.data,
        request.spec,
        &request.options,
        &request.kappa_options,
    )
    .expect("a mean and a noise");
    let result = || GaussianLocationScaleFitResult {
        fit: fit.clone(),
        wiggle: None,
        response_scale: 1.0,
        sigma_floor: 0.0,
    };
    let [rescaled, composed] = [ActiveFrameUnits::RescalePrecision, ActiveFrameUnits::ComposeIntoGauge]
        .map(|way| {
            let mut result = result();
            rescale_gaussian_location_scale_to_raw_with_units(&mut result, units, way, &offsets)
                .unwrap_or_else(|error| panic!("{way:?}: {error}"));
            result.fit.fit
        });
    assert_eq!(rescaled.beta, composed.beta);
    assert!(rescaled.covariance_conditional.is_some() && rescaled.beta_standard_errors().is_some());
    assert_eq!(rescaled.covariance_conditional, composed.covariance_conditional);
    assert_eq!(rescaled.covariance_corrected, composed.covariance_corrected);
    assert_eq!(rescaled.beta_standard_errors(), composed.beta_standard_errors());

    let [direct, through] = [&rescaled, &composed]
        .map(|fit| fit.geometry.as_ref().expect("the geometry of the fit"));
    assert!(direct.coefficient_gauge.is_identity() && !through.coefficient_gauge.is_identity());
    let lift = &through.coefficient_gauge.t_full;
    let carried = lift.t().dot(&direct.penalized_hessian.0).dot(lift);
    let largest = carried.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
    for (carried, solved) in carried.iter().zip(&through.penalized_hessian.0) {
        assert!((carried - solved).abs() <= 1e-12 * largest, "{carried} against {solved}");
    }

    let mut constrained = result();
    let geometry = constrained.fit.fit.geometry.as_mut().expect("the geometry of the fit");
    let mode = constrained.fit.fit.beta.clone();
    let floor =
        gam_problem::LinearInequalityConstraints::new(Array2::eye(mode.len()), &mode - 1.0)
            .expect("one floor per coefficient");
    geometry.constrained_posterior = Some(
        gam_solve::constrained_posterior::ConstrainedPosteriorGeometry::with_moments(
            floor,
            mode.clone(),
            mode,
            None,
        ),
    );
    rescale_gaussian_location_scale_to_raw(&mut constrained, units, &offsets)
        .expect("the units of a constrained fit");
    let fit = &constrained.fit.fit;
    let geometry = fit.geometry.as_ref().expect("the geometry of the fit");
    let mode = &geometry.constrained_posterior.as_ref().expect("a constrained posterior").mode;
    let gauge = &geometry.coefficient_gauge;
    assert_eq!(gauge.t_full.dot(mode) + &gauge.affine_shift, fit.beta);
}

/// Where a monotone link wiggle holds some of its coefficients at zero, the criterion prices the
/// determinant of that face. There its gradient is the derivative of its value (#2894), and its
/// Hessian that of its gradient (#3228). Two points on different faces have different criteria, so
/// a difference between them does not count.
#[test]
fn a_criterion_on_a_face_has_the_derivatives_it_reports() {
    use gam_solve::estimate::outer_eval_capture::{OuterSeedProbe, observe_next_outer_seed};
    use gam_solve::rho_optimizer::OuterEvalOrder;
    use std::sync::{Arc, Mutex};

    // A line for x < 0 and a parabola beyond: one part of the wiggle grows, the other is held.
    let rows = (0..72_u32).map(|row| {
        let x = -2.0 + 4.0 * f64::from(row) / 71.0;
        [x, 0.7 * x + 0.5 * x.max(0.0).powi(2) + 0.05 * (7.3 * x).sin()]
    });
    let data = Dataset::from_rows(["x", "y"], rows);
    let mut request = location_scale(&data, "1");
    let spread = gaussian_response_sample_std(request.spec.y.view());
    request.spec.y /= spread;
    let wiggle = LinkWiggleFormulaSpec {
        degree: 3,
        num_internal_knots: 3,
        penalty_orders: vec![1],
        double_penalty: false,
    };
    let pilot = fit_gaussian_location_scale_terms(
        request.data,
        request.spec.clone(),
        &request.options,
        &request.kappa_options,
    )
    .expect("the fit without the wiggle");
    let fit = || {
        let basis = select_gaussian_location_scale_link_wiggle_basis_from_pilot(
            &pilot,
            &WiggleBlockConfig::from(&wiggle),
            &wiggle.penalty_orders,
        )
        .expect("the functions of the wiggle");
        fit_gaussian_location_scale_terms_with_selected_wiggle(
            request.data,
            request.spec.clone(),
            &pilot,
            basis,
            &request.options,
            &request.kappa_options,
        )
    };

    let solved = fit().expect("the fit on a face").fit;
    let published = &solved.block_states[2].beta;
    assert!(published.iter().all(|value| *value >= -1e-10), "outside the cone: {published}");
    let functions = published.len();
    let free = move |beta: &Array1<f64>| -> Vec<bool> {
        beta.iter().skip(beta.len() - functions).map(|value| value.abs() > 1e-10).collect()
    };
    let geometry = solved.geometry.as_ref().expect("the geometry of the fit");
    let posterior = geometry.constrained_posterior.as_ref().expect("a constrained posterior");
    let face = free(&posterior.mode);
    assert!(face.contains(&true) && face.contains(&false), "not a proper face: {face:?}");

    let points = [
        ("the optimum", Some(solved.log_lambdas.clone())),
        ("the seed", None),
        ("where a Newton step was declined", Some(array![1.1339, -1.5634])),
    ];
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    observe_next_outer_seed(
        0,
        Box::new(move |probe: &mut dyn OuterSeedProbe| {
            let layout = probe.layout().clone();
            for (place, point) in points {
                let mut theta = point.unwrap_or_else(|| layout.seed.clone());
                for (j, value) in theta.iter_mut().enumerate() {
                    *value = value.clamp(layout.lower[j], layout.upper[j]);
                }
                let at = probe.evaluate(&theta, OuterEvalOrder::ValueGradientHessian)?;
                let face = free(&at.selected_mode.expect("a mode").0);
                let gradient = at.gradient.expect("a gradient");
                let hessian = at.hessian.expect("a Hessian");
                for j in 0..theta.len() {
                    let room = (theta[j] - layout.lower[j]).min(layout.upper[j] - theta[j]);
                    let mut step = (0.01 * (1.0 + theta[j].abs())).min(0.5 * room);
                    if step <= 0.0 {
                        continue;
                    }
                    // The differences of the value and of each entry of the gradient.
                    let mut rungs = Vec::new();
                    for _ in 0..6 {
                        let mut difference = Array1::<f64>::zeros(theta.len() + 1);
                        let mut same_face = true;
                        for sign in [1.0_f64, -1.0] {
                            let mut moved = theta.clone();
                            moved[j] += sign * step;
                            let there = probe.evaluate(&moved, OuterEvalOrder::ValueAndGradient)?;
                            same_face &= free(&there.selected_mode.expect("a mode").0) == face;
                            let gradient = there.gradient.expect("a gradient");
                            for (k, value) in
                                std::iter::once(&there.cost).chain(&gradient).enumerate()
                            {
                                difference[k] += sign * value / (2.0 * step);
                            }
                        }
                        rungs.push((same_face, difference));
                        step *= 0.5;
                    }
                    let column = hessian.column(j);
                    for (k, reported) in std::iter::once(&gradient[j]).chain(&column).enumerate() {
                        let settled = rungs
                            .windows(2)
                            .filter(|pair| pair[0].0 && pair[1].0)
                            .map(|pair| (pair[1].1[k], (pair[1].1[k] - pair[0].1[k]).abs()))
                            .min_by(|a, b| a.1.total_cmp(&b.1));
                        if let Some((difference, settled)) = settled {
                            sink.lock().expect("the list").push((
                                place, k, j, *reported, difference, settled,
                            ));
                        }
                    }
                }
            }
            Ok(())
        }),
    );
    let refit = fit().err();
    let seen = seen.lock().expect("the list");
    assert!(
        seen.iter().any(|entry| entry.1 == 0) && seen.iter().any(|entry| entry.1 > 0),
        "nothing was compared: {seen:?}, {refit:?}"
    );
    for (place, k, j, reported, difference, settled) in seen.iter() {
        let allowed = 1e-4 * reported.abs().max(1.0) + 10.0 * settled;
        assert!(
            *settled < 1e-2 * reported.abs().max(1.0) && (reported - difference).abs() <= allowed,
            "{place}, entry {k} (0 is the gradient) of direction {j}: {reported} against \
             {difference}, settled to {settled}"
        );
    }
}

/// A spline of a count is centred on the observations. Beside a `te()` of its covariate, which is
/// centred on the rows, it is not: `te(x, z)` less its part in `s(x)` would hold the constant.
#[test]
fn a_spline_is_centred_on_the_observations_unless_a_tensor_has_its_covariate_4639() {
    let mut next = uniform(4639);
    let rows = (0..200).map(|_| {
        let (x, z) = (next(), next());
        let weight = if x > 0.5 { 3.0 } else { 1.0 };
        [f64::from(next() < 0.3 + 0.4 * x), x, z, next(), weight]
    });
    let data = Dataset::from_rows(["y", "x", "z", "v", "w"], rows.collect::<Vec<_>>());
    let design = |formula: &str, family: &str| {
        let config = FitConfig {
            family: Some(family.to_string()),
            weight_column: Some("w".to_string()),
            ..FitConfig::default()
        };
        let model = materialize(formula, &data, &config).expect("a request");
        let FitRequest::Standard(request) = model.request else {
            panic!("`{formula}` is a standard fit");
        };
        build_term_collection_design(data.values.view(), &request.spec).expect("a design")
    };
    // How far the columns of the first smooth are from a weighted sum of zero.
    let weights = data.values.column(4);
    let left = |formula: &str, family: &str| {
        let columns = design(formula, family).smooth.term_designs[0].to_dense();
        columns.t().dot(&weights).fold(0.0_f64, |left, sum| left.max(sum.abs()))
    };
    for formula in ["y ~ s(x)", "y ~ s(x) + te(z, v, k=4)"] {
        let left = left(formula, "binomial");
        assert!(left < 1e-9, "{formula}: {left}");
    }
    let shared = "y ~ s(x) + te(x, z, k=4)";
    // The weight of a normal response is a precision, and its row is one observation.
    for (formula, family) in [(shared, "binomial"), ("y ~ s(x)", "gaussian")] {
        let left = left(formula, family);
        assert!(left > 1e-2, "{formula}: {left}");
    }
    let tensor = design(shared, "binomial").smooth.term_designs[1].to_dense();
    let constant = tensor.sum_axis(Axis(0)).fold(0.0_f64, |most, sum| most.max(sum.abs()));
    assert!(constant < 1e-9, "the tensor holds {constant} of the constant");
}
