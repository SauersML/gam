//! What a formula builds: the knots of a B-spline, `by=` and the factor smooths.

use crate::common::{numbers, table, term_spec};
use gam::basis::{BSplineKnotPlacement, BSplineKnotSpec};
use gam::data::EncodedDataset;
use gam::smooth::{
    ByVariableSpec, FactorSmoothFlavour, SmoothBasisSpec, TermCollectionSpec,
    build_term_collection_design,
};
use std::f64::consts::TAU;

const FACTOR: usize = 5;

/// `x` is even on [0, 1], `x2` is its square, `z` has two values and `fac` three levels.
fn data() -> EncodedDataset {
    let of = |value: fn(usize) -> f64| numbers(&(0..40).map(value).collect::<Vec<_>>());
    table(&[
        ("y", of(|i| (TAU * i as f64 / 39.0).sin())),
        ("x", of(|i| i as f64 / 39.0)),
        ("x2", of(|i| (i as f64 / 39.0).powi(2))),
        ("z", of(|i| 0.5 + (i % 2) as f64)),
        ("treated", of(|i| (i % 2) as f64)),
        ("fac", (0..40).map(|i| ["a", "b", "c"][i % 3].to_string()).collect()),
    ])
}

fn build(formula: &str) -> TermCollectionSpec {
    term_spec(formula, &data()).unwrap_or_else(|error| panic!("`{formula}`: {error}"))
}

fn basis(formula: &str) -> SmoothBasisSpec {
    build(formula).smooth_terms.remove(0).basis
}

fn knots(formula: &str) -> BSplineKnotSpec {
    match basis(formula) {
        SmoothBasisSpec::BSpline1D { spec, .. } => spec.knotspec,
        other => panic!("`{formula}` is not a B-spline: {other:?}"),
    }
}

/// Given knots are the inner ones, between four copies of each end of the data.
#[test]
fn given_knots_are_used_as_they_are() {
    for (formula, inner) in [
        ("y ~ s(x, bs=ps, knots=[0.2, 0.5, 0.8])", vec![0.2, 0.5, 0.8]),
        ("y ~ s(x, bs=ps, knots=c(0.25, 0.75))", vec![0.25, 0.75]),
    ] {
        let BSplineKnotSpec::Provided(knots) = knots(formula) else {
            panic!("`{formula}` does not use the given knots");
        };
        let expected = [vec![0.0; 4], inner, vec![1.0; 4]].concat();
        assert_eq!(knots.len(), expected.len(), "`{formula}`: {knots}");
        assert!(knots.iter().zip(&expected).all(|(a, b)| (a - b).abs() < 1e-12), "{knots}");
    }
    for (formula, message) in [
        ("y ~ s(x, bs=ps, knots=[0.5], k=7)", "knots"),
        ("y ~ s(x, bs=ps, knots=[2.0])", "strictly inside"),
    ] {
        let error = term_spec(formula, &data()).expect_err(formula);
        assert!(error.contains(message), "`{formula}`: {error}");
    }
}

#[test]
fn the_rows_place_a_given_number_of_knots_unless_the_formula_does() {
    // `k` counts the functions, four more than the inner knots that `knots=8` counts.
    for (size, count) in [("k=8", 4), ("knots=8", 8)] {
        let open = knots(&format!("y ~ s(x, bs=ps, {size})"));
        let BSplineKnotSpec::Automatic {
            num_internal_knots,
            placement: BSplineKnotPlacement::QuantileOrUniform,
            adaptive: false,
        } = open
        else {
            panic!("{size}: {open:?}");
        };
        assert_eq!(num_internal_knots, count, "{size}");
        let even = knots(&format!("y ~ s(x, bs=ps, {size}, knot_placement=uniform)"));
        let BSplineKnotSpec::Generate { num_internal_knots, .. } = even else {
            panic!("{size}: {even:?}");
        };
        assert_eq!(num_internal_knots, count, "{size}");
    }
    // Without a size the fit starts small and adds knots where there are rows.
    let grows = knots("y ~ s(x)");
    assert!(
        matches!(
            grows,
            BSplineKnotSpec::Automatic {
                num_internal_knots: 8,
                placement: BSplineKnotPlacement::Refined { root: None },
                adaptive: true,
            }
        ),
        "{grows:?}"
    );
    let SmoothBasisSpec::TensorBSpline { spec, .. } =
        basis("y ~ te(x, x2, k=6, knot_placement=quantile)")
    else {
        panic!("te() is not a tensor product");
    };
    assert_eq!(spec.marginalspecs.len(), 2);
    let margins = spec.marginalspecs.into_iter().map(|margin| margin.knotspec);
    for knots in margins.chain([knots("y ~ s(x2, bs=ps, k=8, knot_placement=\"quantile\")")]) {
        let quantile = matches!(
            knots,
            BSplineKnotSpec::Automatic { placement: BSplineKnotPlacement::Quantile, .. }
        );
        assert!(quantile, "{knots:?}");
    }
}

/// The list was once dropped, and every margin had the same basis.
#[test]
fn each_margin_has_the_basis_that_was_asked_for() {
    let kinds = |bases: &str| -> Vec<&str> {
        let SmoothBasisSpec::TensorBSpline { spec, .. } =
            basis(&format!("y ~ te(x, x2, k=6, bs=c({bases}))"))
        else {
            panic!("{bases}: not a tensor product");
        };
        let kind = |knots: &BSplineKnotSpec| match knots {
            BSplineKnotSpec::PeriodicUniform { .. } => "cyclic",
            BSplineKnotSpec::NaturalCubicRegression { .. } => "cr",
            _ => "ps",
        };
        spec.marginalspecs.iter().map(|margin| kind(&margin.knotspec)).collect()
    };
    for pair in [["cyclic", "cyclic"], ["cyclic", "ps"], ["ps", "cr"], ["cr", "cyclic"]] {
        assert_eq!(kinds(&format!("'{}','{}'", pair[0], pair[1])), pair);
    }
    let [one, both] = ["k=[5]", "k=5"].map(|k| basis(&format!("y ~ te(x, x2, {k})")));
    assert_eq!(format!("{one:?}"), format!("{both:?}"));
}

#[test]
fn a_missing_column_is_named() {
    for terms in ["nope", "s(nope)", "s(x, by=nope)", "te(x, nope)", "group(nope)"] {
        let error = term_spec(&format!("y ~ {terms}"), &data()).err();
        assert!(error.as_ref().is_some_and(|error| error.contains("nope")), "{terms}: {error:?}");
    }
}

/// `by=` a factor makes one smooth per level and one random effect for the levels;
/// `by=` a number makes one smooth.
#[test]
fn by_makes_one_smooth_per_level_or_one_for_a_number() {
    for formula in ["y ~ s(x, by=fac)", "y ~ s(x, by=fac) + fac", "y ~ s(x, by=fac) + group(fac)"] {
        let spec = build(formula);
        assert_eq!(spec.smooth_terms.len(), 3, "`{formula}`");
        for term in &spec.smooth_terms {
            let kind = matches!(
                term.basis,
                SmoothBasisSpec::ByVariable { by: ByVariableSpec::Level { .. }, .. }
            );
            assert!(kind, "`{formula}`: {:?}", term.basis);
        }
        let names: Vec<_> = spec.random_effect_terms.iter().map(|term| &term.name).collect();
        assert_eq!(names, ["fac"], "`{formula}`");
    }
    for formula in ["y ~ s(x, by=z)", "y ~ s(x, by=treated, k=5)"] {
        let basis = basis(formula);
        let numeric =
            matches!(basis, SmoothBasisSpec::ByVariable { by: ByVariableSpec::Numeric, .. });
        assert!(numeric, "`{formula}`: {basis:?}");
    }
}

#[test]
fn factor_smooths_have_one_type_under_every_spelling() {
    for (term, flavour) in [
        ("s(x, fac, bs=\"fs\")", "fs"),
        ("s(x, fac, bs=fs, k=10)", "fs"),
        ("fs(x, fac)", "fs"),
        ("fs(x, fac, k=5)", "fs"),
        ("s(x, fac, bs=\"sz\")", "sz"),
        ("s(fac, x, bs=sz, k=5)", "sz"),
        ("sz(x, fac)", "sz"),
        ("sz(fac, x, k=5)", "sz"),
    ] {
        let SmoothBasisSpec::FactorSmooth { spec } = basis(&format!("y ~ {term}")) else {
            panic!("`{term}` is not a factor smooth");
        };
        let built = match spec.flavour {
            FactorSmoothFlavour::Fs => "fs",
            FactorSmoothFlavour::Sz => "sz",
        };
        assert_eq!((built, spec.group_col), (flavour, FACTOR), "`{term}`");
    }
}

/// A level with eight distinct values cannot identify more than eight functions (#3264).
#[test]
fn fs_default_basis_is_capped_by_least_resolved_group() {
    let rows = 0..18 * 8;
    let data = table(&[
        ("y", rows.clone().map(|i| (250 + 10 * (i % 8) + 2 * (i / 8)).to_string()).collect()),
        ("x", rows.clone().map(|i| (i % 8).to_string()).collect()),
        ("fac", rows.map(|i| format!("s{}", i / 8)).collect()),
    ]);
    let mut spec = term_spec("y ~ s(x, fac, bs=\"fs\")", &data).expect("term");
    let SmoothBasisSpec::FactorSmooth { spec } = spec.smooth_terms.remove(0).basis else {
        panic!("not a factor smooth");
    };
    assert!(spec.marginal.double_penalty);
    assert_eq!(spec.marginal.degree, 3);
    let knots = spec.marginal.knotspec;
    assert!(matches!(knots, BSplineKnotSpec::Generate { num_internal_knots: 4, .. }), "{knots:?}");
}

#[test]
fn factor_terms_build_designs() {
    let data = data();
    for terms in [
        "s(x, by=z)",
        "s(x, by=fac) + fac",
        "s(x) + s(x, by=fac)",
        "te(x, x2, by=fac)",
        "fs(x, fac)",
        "s(x, fac, bs=\"fs\", penalty_order=1, k=10)",
        "s(x) + s(x2, fac, bs=\"fs\", k=5) + s(z, k=20)",
        "sz(fac, x)",
        "s(fac, x, bs=\"sz\") + s(x)",
        "s(fac, x, bs=\"re\") + group(fac)",
    ] {
        let spec = build(&format!("y ~ {terms}"));
        let design = build_term_collection_design(data.values.view(), &spec)
            .unwrap_or_else(|error| panic!("`{terms}`: {error}"));
        assert_eq!(design.design.nrows(), data.values.nrows(), "`{terms}`");
        assert!(design.design.ncols() > 0, "`{terms}`");
        // The effect of the levels has one penalty of its own, before those of the smooths.
        // A summary finds the penalties of a term by counting them (#1883).
        let before = design.leading_penalty_blocks_before_smooth();
        assert_eq!(before, design.random_effect_ranges.len(), "`{terms}`");
        let own: usize = design.smooth.terms.iter().map(|term| term.active_penalties.len()).sum();
        assert_eq!(before + own, design.penaltyinfo.len(), "`{terms}`");
    }
}
