//! A coefficient group puts one ridge, with a precision of its own, on the coefficients of
//! several terms.

use crate::common::{dataset, term_spec};
use gam::data::EncodedDataset;
use gam::estimate::{FitOptions, PenaltySpec, fit_gam_with_penalty_specs};
use gam::smooth::{
    CoefficientGroupSpec, CoefficientSelector, build_term_collection_design,
    fit_term_collection_with_coefficient_groups,
};
use gam::types::{
    CoefficientGroupPrior, InverseLink, LikelihoodSpec, ResponseFamily, RhoPrior, StandardLink,
};
use gam_models::fit_orchestration::drivers::FittedTermCollection;
use ndarray::{Array1, Array2};

const TWO_LINES: &str = "y ~ linear(a, double_penalty=false) + linear(b, double_penalty=false)";

/// `a` runs from -2 to 2, `b` alternates and `g` has four levels.
fn data() -> EncodedDataset {
    let a: Vec<f64> = (0..40).map(|i| (f64::from(i) - 19.5) / 10.0).collect();
    let b: Vec<f64> = (0..40).map(|i| if i % 2 == 0 { -0.75 } else { 0.75 }).collect();
    let g: Vec<f64> = (0..40).map(|i| f64::from(i / 2 % 4)).collect();
    let noise = (0..40).map(|i| 0.02 * f64::from(i % 5 - 2));
    let y: Vec<f64> =
        a.iter().zip(&b).zip(noise).map(|((a, b), e)| 1.0 + 0.45 * a - 0.3 * b + e).collect();
    dataset(&[("a", &a), ("b", &b), ("g", &g), ("y", &y)])
}

/// A group of the terms named by single letters, of which `g` is a random effect.
fn group(name: &str, terms: &str, parent: Option<&str>) -> CoefficientGroupSpec {
    let selector = |term: char| match term {
        'g' => CoefficientSelector::RandomEffectTerm(term.to_string()),
        _ => CoefficientSelector::LinearTerm(term.to_string()),
    };
    CoefficientGroupSpec {
        name: name.to_string(),
        selectors: terms.chars().map(selector).collect(),
        parent: parent.map(str::to_string),
        prior: None,
    }
}

/// A parent holds the ridges of all below it, so each of its coefficients has one. Groups
/// without a common line may overlap; each has its own precision.
#[test]
fn a_group_has_a_ridge_on_its_coefficients() {
    let data = data();
    let spec = term_spec(&format!("{TWO_LINES} + group(g)"), &data).expect("three terms");
    let design = build_term_collection_design(data.values.view(), &spec).expect("a design");
    let p = design.design.ncols();
    assert_eq!(p, 1 + 2 + 4);
    let groups = [
        (group("all", "abg", None), vec![1, 2, 3, 4, 5, 6]),
        (group("lines", "ab", Some("all")), vec![1, 2]),
        (group("levels", "g", Some("all")), vec![3, 4, 5, 6]),
        (group("line a", "a", Some("lines")), vec![1]),
        (group("line b", "b", Some("lines")), vec![2]),
        (group("line b again", "b", None), vec![2]),
        (group("b before a", "ba", None), vec![1, 2]),
        (group("a and levels", "ag", None), vec![1, 3, 4, 5, 6]),
    ];
    let specs = groups.clone().map(|(group, _)| group);
    let realized = design.realize_coefficient_groups(&specs, &RhoPrior::Flat).expect("the groups");
    let first = realized.penalty_specs.len() - groups.len();
    assert_eq!(first, design.penalties.len());
    for (i, (group, columns)) in groups.iter().enumerate() {
        let PenaltySpec::Dense(penalty) = &realized.penalty_specs[first + i] else {
            panic!("{}: {:?}", group.name, realized.penalty_specs[first + i]);
        };
        let ridge = Array1::from_shape_fn(p, |j| f64::from(columns.contains(&j)));
        assert_eq!(penalty, Array2::from_diag(&ridge), "{}", group.name);
        assert_eq!(realized.nullspace_dims[first + i], p - columns.len(), "{}", group.name);
        assert_eq!(realized.group_column_indices[i], (group.name.clone(), columns.clone()));
    }
}

#[test]
fn groups_that_make_no_sense_are_refused() {
    let data = data();
    let spec = term_spec(TWO_LINES, &data).expect("two lines");
    let design = build_term_collection_design(data.values.view(), &spec).expect("a design");
    for (groups, reason) in [
        (vec![group("typo", "z", None)], "z"),
        (vec![group("empty", "", None)], "no selectors"),
        (vec![group("one", "a", Some("two")), group("two", "a", Some("one"))], "cycle"),
        // `b` would have a precision from the parent alone.
        (vec![group("up", "ab", None), group("down", "a", Some("up"))], "union of its child"),
    ] {
        let error = design.realize_coefficient_groups(&groups, &RhoPrior::Flat).err();
        let error = error.expect(reason).to_string();
        assert!(error.contains(reason), "{error}");
    }
}

const NORMAL: LikelihoodSpec = LikelihoodSpec {
    response: ResponseFamily::Gaussian,
    link: InverseLink::Standard(StandardLink::Identity),
};

fn options(rho_prior: RhoPrior) -> FitOptions {
    FitOptions {
        compute_inference: false,
        max_iter: 80,
        tol: 1e-7,
        rho_prior,
        ..FitOptions::default()
    }
}

/// Fit the two lines with a prior of rate 1 on the precision of each group.
fn fit(data: &EncodedDataset, groups: &[(CoefficientGroupSpec, f64)]) -> FittedTermCollection {
    let spec = term_spec(TWO_LINES, data).expect("two lines");
    let y = data.values.column(data.column_map()["y"]);
    let groups: Vec<CoefficientGroupSpec> = groups
        .iter()
        .cloned()
        .map(|(group, shape)| {
            let prior = Some(CoefficientGroupPrior::GammaPrecision { shape, rate: 1.0 });
            CoefficientGroupSpec { prior, ..group }
        })
        .collect();
    fit_term_collection_with_coefficient_groups(
        data.values.view(),
        y,
        Array1::ones(y.len()).view(),
        Array1::zeros(y.len()).view(),
        &spec,
        &groups,
        NORMAL,
        &options(RhoPrior::Flat),
    )
    .expect("a fit with groups")
}

#[test]
fn a_fit_with_a_group_is_the_fit_with_its_ridge() {
    let data = data();
    let grouped = fit(&data, &[(group("lines", "ab", None), 2.0)]).fit;
    let spec = term_spec(TWO_LINES, &data).expect("two lines");
    let design = build_term_collection_design(data.values.view(), &spec).expect("a design");
    let y = data.values.column(data.column_map()["y"]);
    let ridge = Array2::from_diag(&Array1::from(vec![0.0, 1.0, 1.0]));
    let direct = fit_gam_with_penalty_specs(
        design.design,
        y,
        Array1::ones(y.len()).view(),
        Array1::zeros(y.len()).view(),
        vec![PenaltySpec::Dense(ridge)],
        vec![1],
        NORMAL,
        &options(RhoPrior::GammaPrecision { shape: 2.0, rate: 1.0 }),
    )
    .expect("a fit with a ridge");
    assert_eq!((grouped.lambdas.len(), direct.lambdas.len()), (1, 1));
    assert!((grouped.lambdas[0] - direct.lambdas[0]).abs() < 1e-8);
    let same = grouped.beta.iter().zip(&direct.beta).all(|(a, b)| (a - b).abs() < 1e-8);
    assert!(same, "{} is not {}", grouped.beta, direct.beta);
}

/// The priors expect a precision of 15 for each line and of 3 for both together.
#[test]
fn each_level_of_a_hierarchy_has_its_own_precision() {
    let sign = |on: bool| if on { 1.0 } else { -1.0 };
    let a: Vec<f64> = (0..64).map(|i| sign(i % 2 == 1)).collect();
    let b: Vec<f64> = (0..64).map(|i| sign(i / 2 % 2 == 1)).collect();
    let y: Vec<f64> = a.iter().zip(&b).map(|(a, b)| 0.15 * a + 1.25 * b).collect();
    let groups = [
        (group("lines", "ab", None), 3.0),
        (group("line a", "a", Some("lines")), 15.0),
        (group("line b", "b", Some("lines")), 15.0),
    ];
    let fit = fit(&dataset(&[("a", &a), ("b", &b), ("y", &y)]), &groups).fit;
    assert_eq!(fit.lambdas.len(), 3);
    assert!(fit.lambdas[1].min(fit.lambdas[2]) > fit.lambdas[0], "{}", fit.lambdas);
    assert!(fit.beta[1].abs() < 0.15, "{} is not shrunk", fit.beta);
    assert!(fit.beta[2].abs() > 3.0 * fit.beta[1].abs(), "{}", fit.beta);
}
