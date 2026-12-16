//! What a formula builds: the knots of a B-spline, `by=` and the factor smooths.

use crate::common::term_spec;
use csv::StringRecord;
use gam::basis::{BSplineKnotPlacement, BSplineKnotSpec};
use gam::data::EncodedDataset;
use gam::encode_recordswith_inferred_schema;
use gam::smooth::{
    BySmoothKind, FactorSmoothFlavour, SmoothBasisSpec, TermCollectionSpec,
    build_term_collection_design,
};
use std::f64::consts::TAU;

const FACTOR: usize = 5;

/// `x` is even on [0, 1], `x2` is its square, `z` has two values and `fac` three levels.
fn data() -> EncodedDataset {
    let headers = ["y", "x", "x2", "z", "treated", "fac"].map(String::from).to_vec();
    let rows = (0..40)
        .map(|i| {
            let x = i as f64 / 39.0;
            let z = 0.5 + (i % 2) as f64;
            let numbers = [(TAU * x).sin(), x, x * x, z, (i % 2) as f64].map(|v| v.to_string());
            StringRecord::from_iter(numbers.iter().map(String::as_str).chain([["a", "b", "c"][i % 3]]))
        })
        .collect();
    encode_recordswith_inferred_schema(headers, rows).expect("encode")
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
fn knots_are_even_unless_quantiles_are_asked_for() {
    for formula in ["y ~ s(x, bs=ps, k=8)", "y ~ s(x, bs=ps, k=8, knot_placement=uniform)"] {
        assert!(matches!(knots(formula), BSplineKnotSpec::Generate { .. }), "`{formula}`");
    }
    // A single number is a count.
    let count = knots("y ~ s(x, bs=ps, knots=8)");
    assert!(matches!(count, BSplineKnotSpec::Generate { num_internal_knots: 8, .. }), "{count:?}");
    // Without a size the fit starts small and adds knots where it needs them.
    let grows = knots("y ~ s(x)");
    assert!(
        matches!(
            grows,
            BSplineKnotSpec::Automatic {
                num_internal_knots: 8,
                placement: BSplineKnotPlacement::Uniform,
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
                SmoothBasisSpec::ByVariable { kind: BySmoothKind::Level { .. }, .. }
            );
            assert!(kind, "`{formula}`: {:?}", term.basis);
        }
        let names: Vec<_> = spec.random_effect_terms.iter().map(|term| &term.name).collect();
        assert_eq!(names, ["fac"], "`{formula}`");
    }
    for formula in ["y ~ s(x, by=z)", "y ~ s(x, by=treated, k=5)"] {
        let basis = basis(formula);
        let numeric =
            matches!(basis, SmoothBasisSpec::ByVariable { kind: BySmoothKind::Numeric, .. });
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
        ("s(fac, x, bs=re)", "re"),
    ] {
        let SmoothBasisSpec::FactorSmooth { spec } = basis(&format!("y ~ {term}")) else {
            panic!("`{term}` is not a factor smooth");
        };
        let built = match spec.flavour {
            FactorSmoothFlavour::Fs { .. } => "fs",
            FactorSmoothFlavour::Sz => "sz",
            FactorSmoothFlavour::Re => "re",
            other => panic!("`{term}` is {other:?}"),
        };
        assert_eq!((built, spec.group_col), (flavour, FACTOR), "`{term}`");
    }
}

/// A level with eight distinct values cannot identify more than eight functions (#3264).
#[test]
fn fs_default_basis_is_capped_by_least_resolved_group() {
    let headers = ["y", "x", "fac"].map(String::from).to_vec();
    let rows = (0..18 * 8)
        .map(|i| {
            let (subject, day) = (i / 8, i % 8);
            let y = 250 + 10 * day + 2 * subject;
            StringRecord::from(vec![y.to_string(), day.to_string(), format!("s{subject}")])
        })
        .collect();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("encode");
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
        "s(x, by=fac, id=1)",
        "te(x, x2, by=fac)",
        "fs(x, fac)",
        "s(x, fac, bs=\"fs\", penalty_order=1, k=10)",
        "s(x) + s(x2, fac, bs=\"fs\", k=5) + s(z, k=20)",
        "sz(fac, x)",
        "s(fac, x, bs=\"sz\") + s(x)",
        "s(fac, x, bs=\"re\") + group(fac)",
    ] {
        let design = build_term_collection_design(data.values.view(), &build(&format!("y ~ {terms}")))
            .unwrap_or_else(|error| panic!("`{terms}`: {error}"));
        assert_eq!(design.design.nrows(), data.values.nrows(), "`{terms}`");
        assert!(design.design.ncols() > 0, "`{terms}`");
    }
}
