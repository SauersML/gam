//! What `gam fit` accepts and refuses, what it says, and what it saves.

use crate::support::{SUBJECTS, Scratch, fixture, normal_draws};
use gam::types::{InverseLink, StandardLink};
use serde_json::json;
use std::path::Path;

/// A binomial fit with a link that has parameters. One of these data sets once stopped at "Lambda count
/// mismatch: expected 2 lambdas for 2 penalties, got 4", because the two link parameters were counted
/// as smoothing parameters (#1571). The other stopped at "did not converge within 3 iterations",
/// because an iteration cap of the search reached the final solve (#3536). Without a smooth the link
/// parameters are all that the search has.
#[test]
fn a_binomial_fit_with_a_beta_logistic_link_ends() {
    for (data, term) in
        [("learned_link_a.csv", "s(x)"), ("learned_link_b.csv", "s(x)"), ("learned_link_a.csv", "x")]
    {
        let formula = format!("y ~ {term} + link(type=beta-logistic)");
        Scratch::new().gam(&["fit", &fixture(data), &formula, "--out", "model.gam"]);
    }
}

/// The link of a location-scale fit is the one that was asked for, not the default of its family.
#[test]
fn a_location_scale_fit_keeps_the_link_it_was_asked_for() {
    let scratch = Scratch::new();
    let mut normal = normal_draws(16);
    let rows: String = (0..200)
        .map(|_| {
            let (x, z) = (normal(), normal());
            let y = u8::from(0.3 + x + (0.3 * z).exp() * normal() > 0.0);
            format!("{x},{z},{y}\n")
        })
        .collect();
    scratch.write("train.csv", &format!("x,z,y\n{rows}"));
    let formula = "y ~ x + link(type=probit)";
    scratch.gam(&["fit", "train.csv", formula, "--predict-noise", "z", "--out", "model.gam"]);
    let link = scratch.model().link.clone();
    assert!(matches!(link, Some(InverseLink::Standard(StandardLink::Probit))), "{link:?}");
}

/// Six subjects are few for a baseline that may have any shape, but the fit has an answer.
#[test]
fn six_subjects_are_enough_for_a_flexible_baseline() {
    let scratch = Scratch::new();
    scratch.write("train.csv", SUBJECTS);
    scratch.fit_request(
        "Surv(entry, exit, event) ~ 1",
        json!({
            "survival_likelihood": "transformation",
            "time_degree": 2,
            "time_num_internal_knots": 4,
        }),
    );
}

/// `gam fit --family expectile` fits and keeps its estimator. It once stopped on every data set at
/// "config.frailty is not supported for standard family", because the inner Gaussian fit inherited the
/// program's explicit "no frailty" (#1780).
#[test]
fn an_expectile_fit_keeps_its_estimator_1780() {
    let scratch = Scratch::new();
    let data = fixture("bug_hunt_expectile_frailty_guard.csv");
    let family = ["--family", "expectile", "--expectile-tau", "0.5", "--out", "model.gam"];
    let ran = scratch.gam(&[&["fit", &data, "y ~ s(x)"][..], &family].concat());
    // The line names the estimator, as Python's `family_name` does, not the working likelihood.
    assert!(ran.stdout.contains("Expectile(tau=0.5) fit | "), "{}", ran.stdout);

    let saved: serde_json::Value =
        serde_json::from_str(&scratch.read("model.gam")).expect("the saved model is JSON");
    assert_eq!(
        saved["model"]["estimator"],
        serde_json::json!({"estimator_kind": "expectile", "tau": 0.5}),
    );

    // An expectile is no law of the observations, so there is nothing to draw replicates from.
    let draws = ["--n-draws", "2", "--out", "draws.csv"];
    let error = scratch.refused(&[&["generate", "model.gam", &data][..], &draws].concat());
    assert!(error.contains("expectile"), "{error}");
    assert!(error.contains("no observation-replicate sampler"), "{error}");
}

/// With an explicit `--family` nothing is inferred from the data, so no note may say so. `--family
/// gamma-log` once printed "Inferred gaussian-identity family for response 'y'" (#1781).
///
/// The fixture is a draw from the Gamma law it names, `y ~ Gamma(shape 4, mean exp(0.3 x + 0.5))`, with
/// numpy's `default_rng(20260801)`. Data without dispersion has no finite Gamma shape, and the fit is
/// rightly refused before it prints anything (#2665).
#[test]
fn an_explicit_family_is_not_called_inferred_1781() {
    let data = fixture("bug_hunt_explicit_family_gamma.csv");
    let family = ["--family", "gamma(log)", "--out", "model.gam"];
    let ran = Scratch::new().gam(&[&["fit", &data, "y ~ s(x)"][..], &family].concat());
    assert!(!ran.stderr.contains("Inferred gaussian-identity family"), "{}", ran.stderr);
}

/// All-zero counts are refused by their family, in its own words, before any optimization (#2255).
#[test]
fn all_zero_counts_are_refused_before_any_optimization_2255() {
    let data = fixture("bug_hunt_all_zero_count_2255.csv");
    for family in ["poisson", "negative-binomial"] {
        let error = Scratch::new()
            .refused(&["fit", &data, "y ~ 1", "--family", family, "--out", "model.gam"]);
        for part in [
            "all counts are 0",
            "no finite fitted mode or finite posterior mean/variance",
            "at least one positive count",
        ] {
            assert!(error.contains(part), "{family} does not say {part:?}: {error}");
        }
        for inner in ["StalledAtValidMinimum", "IntegrationError"] {
            assert!(!error.contains(inner), "{family} reached the optimizer: {error}");
        }
    }
}

/// `gam fit` keeps the defaults it chose to itself, and `gam fit -v` names them. The coding of a yes/no
/// response is such a default.
#[test]
fn a_verbose_fit_names_the_defaults_it_chose() {
    let rows: String = (0..60)
        .map(|i| {
            let answer = if (i * 7) % 60 < i { "yes" } else { "no" };
            format!("{},{answer}\n", f64::from(i) / 59.0)
        })
        .collect();
    let fit = ["fit", "train.csv", "y ~ x", "--family", "binomial", "--out", "model.gam"];
    let said = |flags: &[&str]| {
        let scratch = Scratch::new();
        scratch.write("train.csv", &format!("x,y\n{rows}"));
        scratch.gam(&[&fit[..], flags].concat()).stderr
    };
    let note = "the binomial fit models P(y = 'yes')";
    let (verbose, quiet) = (said(&["-v"]), said(&[]));
    assert!(verbose.contains(note), "{verbose}");
    assert!(!quiet.contains(note), "{quiet}");
}

/// `x, ζ ~ N(0,1)` from a fixed linear congruential stream, `z = 0.5·x + ζ`,
/// a slope offset `off = 0.25·x` and `y = 1{-0.2 + 0.5·x + 0.6·z + ε > 0}`.
fn write_fixture(path: &Path, rows: usize, seed: u64) {
    let mut normal = normal_draws(seed);
    let mut writer = csv::Writer::from_path(path).expect("create fixture");
    writer.write_record(["x", "z", "off", "y"]).expect("write header");
    for _ in 0..rows {
        let x = normal();
        let z = 0.5 * x + normal();
        let off = 0.25 * x;
        let y = -0.2 + 0.5 * x + 0.6 * z + normal() > 0.0;
        writer
            .write_record([
                format!("{x:.17e}"),
                format!("{z:.17e}"),
                format!("{off:.17e}"),
                u8::from(y).to_string(),
            ])
            .expect("write fixture row");
    }
    writer.flush().expect("flush fixture");
}

/// True when some object in the document maps `key` to the string `value`.
fn records_string(document: &serde_json::Value, key: &str, value: &str) -> bool {
    match document {
        serde_json::Value::Object(map) => map.iter().any(|(name, child)| {
            (name == key && child.as_str() == Some(value)) || records_string(child, key, value)
        }),
        serde_json::Value::Array(items) => items.iter().any(|child| records_string(child, key, value)),
        _ => false,
    }
}

/// `gam fit --noise-offset-column` on a Bernoulli marginal-slope fit. Under the
/// marginal-slope families the noise offset is the slope predictor's offset: the
/// library materializer reads it there, the saved payload records it and
/// `gam predict` replays it. The CLI must not refuse it for want of
/// `--predict-noise`, while a fit on the standard route still meets the
/// library's refusal of a column it would drop (the CLI keeps no mirror of the
/// route predicate).
#[test]
fn the_noise_offset_of_a_marginal_slope_fit_is_its_slope_offset() {
    let scratch = Scratch::new();
    write_fixture(&scratch.path("train.csv"), 600, 4343);

    // A marginal-slope fit takes the column as its slope's offset.
    scratch.gam(&[
        "fit",
        "train.csv",
        "y ~ x",
        "--family",
        "bernoulli-marginal-slope",
        "--slope-formula",
        "1",
        "--z-column",
        "z",
        "--noise-offset-column",
        "off",
        "--out",
        "bms.gam",
    ]);
    let document = serde_json::from_str(&scratch.read("bms.gam")).expect("the saved model is JSON");
    assert!(
        records_string(&document, "noise_offset_column", "off"),
        "the saved marginal-slope model records its slope offset column"
    );

    // A fit with neither a noise formula nor a marginal slope would drop it.
    let options = ["--noise-offset-column", "off", "--out", "plain.gam"];
    let error = scratch.refused(&[&["fit", "train.csv", "y ~ x"][..], &options].concat());
    assert!(error.contains("noise_offset_column requires a location-scale model"), "{error}");
    assert!(!scratch.path("plain.gam").exists(), "a refused fit writes no model");
}
