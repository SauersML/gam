//! The family and the link that a name stands for.

use crate::common::{dataset, fit_standard, grid};
use gam::inference::formula_dsl::parse_link_choice;
use gam::test_support::rng::{Distributions, TestRng};
use gam::types::ResponseFamily::{self, Binomial, Gamma, Gaussian, Poisson, Tweedie};
use gam::types::StandardLink::{self, CLogLog, Identity, Log, Logit, Probit};
use gam::types::{InverseLink, LikelihoodSpec, ResponseColumnKind};
use gam::{FitConfig, FitRequest, materialize, resolve_family};
use ndarray::ArrayView1;

/// `"beta + log"` is the family `beta` with the option `link = "log"`.
fn resolve(name: &str, y: &[f64]) -> Result<LikelihoodSpec, String> {
    let (family, link) = name.split_once(" + ").unwrap_or((name, ""));
    let link = parse_link_choice(Some(link).filter(|link| !link.is_empty()), false)?;
    let family = Some(family).filter(|family| !family.is_empty());
    let kind = ResponseColumnKind::Numeric;
    resolve_family(family, None, link.as_ref(), ArrayView1::from(y), kind, "y")
}

/// A response that all families but the Bernoulli one can have, and Poisson without a name.
const COUNTS: [f64; 4] = [0.0, 1.0, 2.0, 3.0];

/// Several of these were unknown (#158, #1129), or the link decided about the family (#155,
/// #961).
#[test]
fn all_names_of_a_family_mean_the_same() {
    let table: [(ResponseFamily, StandardLink, &[&str]); 8] = [
        (Poisson, Log, &["poisson", "poisson(log)"]),
        (Gamma, Log, &["gamma", "gamma(log)", "Gamma(log)", "gamma + log"]),
        (Gaussian, Identity, &["gaussian", "gaussian(identity)"]),
        (
            Tweedie { p: 1.5 },
            Log,
            &["tweedie(p=1.5)", "tweedie(1.5)", "tweedie-log(p=1.5)", "tweedie-log(p=1.5) + log"],
        ),
        (Binomial, Logit, &["binomial", "binomial(logit)", "binomial-logit", "binomial + logit"]),
        (Binomial, Logit, &["bernoulli", "bernoulli-logit"]),
        (
            Binomial,
            Probit,
            &["binomial(probit)", "Binomial(Probit)", "binomial + probit", "bernoulli-probit"],
        ),
        (Binomial, CLogLog, &["binomial(cloglog)", "binomial + cloglog", "bernoulli(cloglog)"]),
    ];
    for (family, link, names) in table {
        for name in names {
            let found = resolve(name, &COUNTS).unwrap_or_else(|why| panic!("{name}: {why}"));
            assert_eq!(found.response, family, "{name}");
            assert_eq!(found.link, InverseLink::Standard(link), "{name}");
        }
    }
    // These two have a second parameter, which the bare name sets.
    for names in [
        &["beta", "beta(logit)", "beta + logit", "beta-logit + logit"][..],
        &["negative-binomial", "negative-binomial(log)"],
    ] {
        let [first, rest @ ..] = names else {
            panic!("no names");
        };
        let first = resolve(first, &COUNTS).expect("a family");
        for name in rest {
            let found = resolve(name, &COUNTS).unwrap_or_else(|why| panic!("{name}: {why}"));
            assert_eq!(found.response, first.response, "{name}");
            assert_eq!(found.link, first.link, "{name}");
        }
    }
}

#[test]
fn a_wrong_name_is_refused_with_the_reason() {
    for (name, reasons) in [
        ("binomial_logit", &["use `binomial-logit`"][..]),
        ("definitely-not-a-family", &["unknown family", "bernoulli", "gaussian", "poisson"]),
        ("poisson()", &["unknown family"]),
        ("poisson(banana)", &["unknown link", "banana"]),
        ("gaussian + banana", &["unsupported link type", "banana"]),
        // A power that nobody chose makes the intervals wrong (#2026).
        ("tweedie", &["explicit variance power"]),
        ("tweedie(log)", &["explicit variance power"]),
        ("beta + log", &["not supported for family `beta`"]),
        ("gaussian + logit", &["not supported for family `gaussian`"]),
        ("gaussian(logit)", &["not supported for family"]),
        ("poisson(probit)", &["not supported for family"]),
        ("gamma(logit)", &["not supported for family"]),
        ("binomial-probit + logit", &["pins link"]),
    ] {
        match resolve(name, &COUNTS) {
            Ok(found) => panic!("{name} is {found:?}"),
            Err(error) => {
                assert!(reasons.iter().all(|reason| error.contains(reason)), "{name}: {error}");
            }
        }
    }
}

#[test]
fn a_link_with_parameters_reaches_the_fit() {
    let data = dataset(&[("y", &[0.0, 1.0, 0.0, 1.0]), ("x", &[1.0, 0.0, -1.0, 2.0])]);
    let sas = FitConfig {
        family: Some("binomial".to_string()),
        link: Some("sas".to_string()),
        ..FitConfig::default()
    };
    let FitRequest::Standard(request) = materialize("y ~ x", &data, &sas).expect("a model").request
    else {
        panic!("another kind of fit");
    };
    assert!(matches!(request.family.link, InverseLink::Sas(_)), "{:?}", request.family);
}

/// Counts were once taken as Gaussian (#1065).
#[test]
fn without_a_name_the_response_decides_1065() {
    for (y, family, link) in [
        (&[0.0, 1.0, 2.0, 3.0, 0.0, 5.0, 1.0, 12.0][..], Poisson, Log),
        // Each integer has an exact value, so its neighbors are no counts.
        (&[0.0, 1.0 + 1e-12, 2.0 - 5e-10, 7.0, 3.0 + 1e-10], Gaussian, Identity),
        (&[0.3, 1.7, 2.25, 3.9, 0.01, 5.5, 1.42, 12.8], Gaussian, Identity),
        (&[0.0, 1.0, 2.0, -1.0, 3.0], Gaussian, Identity),
        (&[0.0, 1.0, 1.0, 0.0, 1.0, 0.0], Binomial, Logit),
    ] {
        let found = resolve("", y).expect("a family");
        assert_eq!(found.response, family, "{y:?}");
        assert_eq!(found.link, InverseLink::Standard(link), "{y:?}");
    }

    let mut rng = TestRng::new(1065);
    let x = grid(300);
    let y: Vec<f64> =
        x.iter().map(|x| rng.poisson((1.0 + 0.7 * (6.0 * x).sin()).exp()) as f64).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let [found, given] = [None, Some("poisson".to_string())].map(|family| {
        let config = FitConfig { family, ..FitConfig::default() };
        fit_standard("y ~ s(x, k=8)", &data, &config).fit.beta
    });
    assert_eq!(found, given);
}
