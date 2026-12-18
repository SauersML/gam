//! Unit tests for [`super`], the formula-term builder.

use super::bases::*;
use super::*;
use crate::basis::{OperatorPenaltySpec, PenaltySource};
use crate::smooth::{ShapeConstraint, TensorBSplineSpec};
use crate::inference::formula_dsl::parse_formula;
use gam_data::{DataSchema, SchemaColumn};
use ndarray::{Array1, Array2, array, s};
use std::collections::BTreeMap;

/// #2293 regression: distinct-value counting for factor levels must route
/// through `gam_data::canonical_level_bits`, so `+0.0` / `-0.0` collapse to
/// one level and every NaN payload collapses to one level. The previous
/// ad-hoc `if x == 0.0 { 0.0 } else { x }.to_bits()` idiom collapsed signed
/// zero but left distinct NaN bit patterns as separate levels, over-counting
/// the cardinality that caps a factor/cr marginal's basis.
#[test]
fn unique_count_column_uses_canonical_level_bits() {
    // +0.0 and -0.0 are one level; two NaN payloads are one level.
    let signed_zero = Array1::from(vec![0.0, -0.0, 0.0]);
    assert_eq!(
        unique_count_column(signed_zero.view()),
        1,
        "+0.0 and -0.0 must collapse to a single level"
    );

    let nan_a = f64::from_bits(0x7ff8_0000_0000_0001);
    let nan_b = f64::from_bits(0xfff8_0000_0000_dead);
    assert!(nan_a.is_nan() && nan_b.is_nan() && nan_a.to_bits() != nan_b.to_bits());
    let nans = Array1::from(vec![nan_a, nan_b]);
    assert_eq!(
        unique_count_column(nans.view()),
        1,
        "distinct NaN payloads must collapse to a single level"
    );

    // Ordinary finite values stay distinct.
    let finite = Array1::from(vec![1.0, 2.0, 2.0, 3.0]);
    assert_eq!(unique_count_column(finite.view()), 3);
}

/// #1867: a 1-D radial smooth must not be dimensioned coarser than the
/// univariate `s(x)` on the same data and route. On a route whose loop grows it
/// the floor is the rate-derived pilot `s(x)` starts from: the order-2 null
/// space plus the minimal-embedding-order penalized resolution rank
/// `⌈n^{1/3}⌉`, held to the distinct values; everywhere else it is the
/// provisioned `s(x)`.
#[test]
fn radial_1d_default_not_starved_below_univariate_spline_resolution_1867() {
    for n in [30usize, 1_000, 100_000] {
        let col: Array1<f64> = Array1::from_iter((0..n).map(|i| i as f64 / (n as f64 - 1.0)));
        let univariate_floor = pilot_univariate_spline_basis_dim(col.view(), col.len());
        assert_eq!(
            univariate_floor,
            DEFAULT_PENALTY_ORDER + penalized_resolution_rank(n, 1, minimal_embedding_order(1)),
            "univariate spline pilot at n={n}"
        );
        // A radial plan starved below the floor is lifted to it.
        let starved = 1usize;
        assert!(default_matern_center_count(n, 1, starved, univariate_floor) >= univariate_floor);
        assert!(pilot_duchon_center_count(n, 1, 2, univariate_floor) >= univariate_floor);
        let provisioned_floor = univariate_spline_basis_dim(col.view());
        assert!(default_duchon_center_count(n, 1, 2, provisioned_floor) >= provisioned_floor);
        // Without the floor the Duchon pilot is the rate count itself
        // (bounded below only by the null-space identifiability floor).
        assert_eq!(
            pilot_duchon_center_count(n, 1, 2, 0),
            starting_num_centers(n, 1, 2).max(3)
        );
    }
    // The provisioned floor is the provisioned `s(x)`: 7 + 4 = 11 cubic
    // functions on 30 distinct values.
    let col: Array1<f64> = Array1::from_iter((0..30).map(|i| i as f64 / 29.0));
    assert_eq!(univariate_spline_basis_dim(col.view()), 11);
    // The floor is scoped to 1-D: a multivariate smooth passes 0 and keeps
    // the generic n-scaling plan unchanged.
    assert_eq!(default_matern_center_count(200, 2, 40, 0), 40);
}

/// #1757 regression: an omitted `k=`/`centers=` on a 2-D Duchon smooth must
/// stay a low-rank representer basis rather than the generic spatial width.
/// Its provisioned default is held to `10 * 3^(d - 1)` = 30; the pilot the
/// standard workflow starts it at is the data-derived rate — the affine null
/// space plus the penalized resolution rank at `n` rows — which grows with `n`
/// instead of saturating at 30.
#[test]
fn duchon_2d_default_is_low_rank_not_generic_spatial_width_1757() {
    let d = 2usize;
    let polynomial_cols = d + 1;
    let mut previous = 0usize;
    for n in [500usize, 5_000, 50_000, 500_000] {
        let generic_plan = default_num_centers(n, d);
        assert!(
            default_duchon_center_count(n, d, polynomial_cols, 0) <= 30,
            "the provisioned 2-D Duchon default is held to the low-rank 30 at n={n}"
        );
        let duchon_default = pilot_duchon_center_count(n, d, polynomial_cols, 0);
        assert_eq!(
            duchon_default,
            starting_num_centers(n, d, polynomial_cols),
            "2-D Duchon pilot at n={n} must be the rate-derived count"
        );
        assert!(duchon_default < generic_plan, "low rank vs the generic width at n={n}");
        assert!(duchon_default > polynomial_cols, "affine null space plus a penalized span");
        assert!(duchon_default >= previous, "the pilot never shrinks as n grows");
        previous = duchon_default;
    }
    assert!(
        previous > 30,
        "at n=5e5 the pilot exceeds the old fixed mgcv rank of 30 (got {previous})"
    );
}

/// #2761: REML chooses the range of a measure-jet smooth. The default was switched off once
/// without a test noticing: λ shrinks inside a span and cannot move one, so a range frozen at its
/// start cost a factor of 13 in held-out error. A typed `length_scale=` pins the range, and
/// `learn_length_scale=` beats both.
#[test]
fn measure_jet_reml_selects_the_representer_range_by_default_2761() {
    let ds = square(40);
    for (options, learned) in [
        ("", true),
        (", length_scale=0.3", false),
        (", learn_length_scale=false", false),
        (", length_scale=0.3, learn_length_scale=true", true),
    ] {
        let terms = build_formula(&format!("y ~ mjs(x, z, centers=8{options})"), &ds);
        let SmoothBasisSpec::MeasureJet { spec, .. } = &terms.smooth_terms[0].basis else {
            panic!("expected a measure-jet smooth");
        };
        assert_eq!(spec.learn_length_scale, learned, "{options}");
        assert_eq!(crate::smooth::measure_jet_psi_dim(spec), usize::from(learned), "{options}");
    }
}

/// #3764: these specs store "auto" as 0, so a typed zero was silently replaced by the
/// data-derived start; for `curv` it even pinned the range there.
#[test]
fn explicit_zero_kernel_range_or_order_is_rejected_not_read_as_auto_3764() {
    let ds = square(40);
    for body in [
        "tps(x, z, length_scale=0)",
        "tps(x, z, length_scale=-1)",
        "curv(x, z, centers=8, length_scale=0)",
        "curv(x, z, centers=8, length_scale=-0.5)",
        "mjs(x, z, centers=8, length_scale=0)",
        "mjs(x, z, centers=8, s=0)",
        "mjs(x, z, centers=8, s=2)",
    ] {
        let error = formula_error(&format!("y ~ {body}"), &ds);
        assert!(error.contains("omitted for auto"), "'{body}': {error}");
    }
    let basis = |body: &str| build_formula(&format!("y ~ {body}"), &ds).smooth_terms.remove(0).basis;
    for (body, length_scale, pinned) in [
        ("curv(x, z, centers=8)", 0.0, false),
        ("curv(x, z, centers=8, length_scale=0.4)", 0.4, true),
    ] {
        let SmoothBasisSpec::ConstantCurvature { spec, .. } = basis(body) else {
            panic!("expected a constant-curvature smooth");
        };
        assert_eq!((spec.length_scale, spec.length_scale_fixed), (length_scale, pinned), "{body}");
    }
    let SmoothBasisSpec::MeasureJet { spec, .. } = basis("mjs(x, z, centers=8)") else {
        panic!("expected a measure-jet smooth");
    };
    assert_eq!((spec.order_s, spec.length_scale, spec.learn_length_scale), (0.0, 0.0, true));
    let SmoothBasisSpec::ThinPlate { spec, .. } = basis("tps(x, z)") else {
        panic!("expected a thin-plate smooth");
    };
    assert_eq!(spec.length_scale, 0.0);
}

/// Test data: a column that is given levels is a factor, coded by their positions.
fn mixed_dataset(columns: &[(&str, &[&str])], rows: Vec<Vec<f64>>) -> Dataset {
    let schema: Vec<SchemaColumn> = columns
        .iter()
        .map(|(name, levels)| SchemaColumn {
            name: name.to_string(),
            kind: if levels.is_empty() { ColumnKindTag::Continuous } else { ColumnKindTag::Categorical },
            levels: levels.iter().map(|level| level.to_string()).collect(),
        })
        .collect();
    Dataset {
        headers: schema.iter().map(|column| column.name.clone()).collect(),
        values: Array2::from_shape_vec((rows.len(), columns.len()), rows.concat())
            .expect("rectangular test data"),
        column_kinds: schema.iter().map(|column| column.kind).collect(),
        schema: DataSchema { columns: schema },
    }
}

fn continuous_dataset(headers: &[&str], rows: Vec<Vec<f64>>) -> Dataset {
    let columns: Vec<(&str, &[&str])> = headers.iter().map(|&name| (name, &[] as &[&str])).collect();
    mixed_dataset(&columns, rows)
}

/// `n` rows with `x` evenly spaced on [0, 1]. No term reads the response.
fn line(n: usize) -> Dataset {
    continuous_dataset(&["y", "x"], (0..n).map(|i| vec![0.0, i as f64 / (n - 1) as f64]).collect())
}

/// [`line`] with a second coordinate `z`, the same values in a scattered order.
fn square(n: usize) -> Dataset {
    let at = |i: usize| (i % n) as f64 / (n - 1) as f64;
    continuous_dataset(&["y", "x", "z"], (0..n).map(|i| vec![0.0, at(i), at(i * 7919)]).collect())
}

fn tensor_spec(terms: &TermCollectionSpec, idx: usize) -> &TensorBSplineSpec {
    match &terms.smooth_terms[idx].basis {
        SmoothBasisSpec::TensorBSpline { spec, .. } => spec,
        other => panic!("expected a tensor product, got {other:?}"),
    }
}

fn duchon_spec(terms: &TermCollectionSpec, idx: usize) -> &DuchonBasisSpec {
    match &terms.smooth_terms[idx].basis {
        SmoothBasisSpec::Duchon { spec, .. } => spec,
        other => panic!("expected a Duchon smooth, got {other:?}"),
    }
}

/// `y = x + g` for the given values of `x` and codes of the factor `g`.
fn curve_and_factor(levels: &[&str], rows: impl Iterator<Item = (f64, usize)>) -> Dataset {
    mixed_dataset(
        &[("y", &[]), ("x", &[]), ("g", levels)],
        rows.map(|(x, g)| vec![x + g as f64, x, g as f64]).collect(),
    )
}

#[test]
fn term_completeness_is_scoped_to_formula_columns() {
    let mut data = continuous_dataset(
        &["y", "x", "unused"],
        (0..12)
            .map(|row| vec![row as f64, row as f64 / 11.0, 1.0])
            .collect(),
    );
    data.values[[4, 2]] = f64::NAN;
    let parsed = parse_formula("y ~ x").expect("parse linear formula");
    build_termspec(
        &parsed.terms,
        &data,
        &data.column_map(),
        &mut Vec::new(),
    )
    .expect("a missing cell in an unreferenced column must be irrelevant");

    data.values[[4, 1]] = f64::NAN;
    let error = build_termspec(
        &parsed.terms,
        &data,
        &data.column_map(),
        &mut Vec::new(),
    )
    .expect_err("a missing cell in a model term must fail before design construction");
    assert!(
        error
            .to_string()
            .contains("model term column 'x' contains a non-finite value at row 5")
    );
}

fn factor_dataset() -> Dataset {
    curve_and_factor(&["a", "b"], (0..24).map(|i| (i as f64 / 23.0, i % 2)))
}

/// Points spread over the sphere.
fn sphere_dataset() -> Dataset {
    let rows = (0..60).map(|i| {
        let (lat, lon) = (i as f64 / 59.0, ((7 * i) % 60) as f64 / 59.0);
        vec![0.0, -70.0 + 140.0 * lat, -170.0 + 340.0 * lon]
    });
    continuous_dataset(&["y", "lat", "lon"], rows.collect())
}

/// An option of the other method, or two answers to the same question, used to be dropped.
#[test]
fn a_sphere_refuses_what_its_method_does_not_read() {
    let ds = sphere_dataset();
    for (options, expected) in [
        ("method=harmonic, centers=20", "centers= does not apply"),
        ("max_degree=4, lmax=20", "lmax= does not apply"),
        ("method=sobolev, max_degree=4", "max_degree= does not apply"),
        ("max_degree=4, k=20", "not both"),
        ("method=harmonic, k=5000", "from 1 to 32"),
        ("lmax=3", "outside 5..=200"),
    ] {
        let error = formula_error(&format!("y ~ sphere(lat, lon, {options})"), &ds);
        assert!(error.contains(expected), "{options}: {error}");
    }
}

/// The sphere `method=` values that once named a pseudo-spline kernel, and were
/// fitted with the spherical harmonics instead, are refused.
#[test]
fn sphere_removed_pseudo_kernel_spellings_are_refused() {
    let ds = sphere_dataset();
    for removed in ["pseudo", "mgcv", "sos", "wahba_pseudo", "wahba-pseudo"] {
        let error = formula_error(&format!("y ~ sphere(lat, lon, k=10, method='{removed}')"), &ds);
        assert!(error.contains("must be one of: sobolev, harmonic"), "{removed}: {error}");
    }
    for kept in ["sobolev", "harmonic"] {
        build_formula(&format!("y ~ sphere(lat, lon, k=10, method={kept})"), &ds);
    }
}

/// Points on one meridian are a one-dimensional slice of the sphere: the error names the
/// coordinate that does not vary.
#[test]
fn a_sphere_over_one_meridian_is_refused() {
    let mut ds = sphere_dataset();
    build_formula("y ~ sphere(lat, lon, k=10)", &ds);
    ds.values.column_mut(2).fill(0.0);
    let error = formula_error("y ~ sphere(lat, lon, k=10)", &ds).to_lowercase();
    assert!(error.contains("lon"), "{error}");
    let named = ["constant", "degenerate", "unique"].iter().any(|word| error.contains(word));
    assert!(named, "{error}");
}

#[test]
fn only_a_requested_center_count_is_kept() {
    let ds = square(64);
    for kind in ["curv", "mjs"] {
        let centers = |options: &str| {
            match &build_formula(&format!("y ~ {kind}(x, z{options})"), &ds).smooth_terms[0].basis {
                SmoothBasisSpec::ConstantCurvature { spec, .. } => spec.center_strategy.clone(),
                SmoothBasisSpec::MeasureJet { spec, .. } => spec.center_strategy.clone(),
                other => panic!("expected {kind}, got {other:?}"),
            }
        };
        let default = centers("");
        assert!(matches!(default, CenterStrategy::Auto(_)), "{kind}: {default:?}");
        assert_eq!(default.planned_num_centers(2), default_num_centers(64, 2), "{kind}");
        for option in [", centers=7", ", k=7"] {
            let asked = centers(option);
            assert!(!matches!(asked, CenterStrategy::Auto(_)), "{kind}{option}: {asked:?}");
            assert_eq!(asked.planned_num_centers(2), 7, "{kind}{option}");
        }
    }
}

/// gam#1629: the search of a Matérn smooth's range starts at the spacing of its centers, not at
/// the diameter of the data, from where the high frequencies are out of reach. Since #1731 the
/// start follows the number of centers, and since #2252 it does not change with a rotation.
#[test]
fn default_matern_2d_seeds_resolving_length_scale_not_overscaled_diameter() {
    let ds = square(576);
    let mut terms = build_formula("y ~ matern(x, z)", &ds);
    let basis = &mut terms.smooth_terms[0].basis;
    crate::smooth::auto_init_length_scale_in_basis(ds.values.view(), basis);
    let SmoothBasisSpec::Matern { spec, .. } = basis else {
        panic!("expected a Matérn smooth");
    };
    let start = spec.length_scale.resolved().expect("the start is known once the data are");
    let centers = spec.center_strategy.planned_num_centers(2);
    let expected =
        crate::smooth::auto_initial_length_scale_for_centers(ds.values.view(), &[1, 2], centers);
    assert!((start - expected).abs() <= 1e-12, "expected {expected}, got {start}");
    assert!(start < 0.25, "{start} is not small beside the unit square");
}

/// gam#979, gam#3020: every family asks one function whether a range is searched. It has to tell
/// an omitted range from a given one before and after the start of the search is known.
#[test]
fn a_matern_range_is_searched_unless_it_is_given() {
    use crate::smooth::spatial_term_supports_hyper_optimization as searched;
    let ds = square(40);
    let length_scale = |terms: &TermCollectionSpec| match &terms.smooth_terms[0].basis {
        SmoothBasisSpec::Matern { spec, .. } => spec.length_scale,
        other => panic!("expected a Matérn smooth, got {other:?}"),
    };
    let mut auto = build_formula("y ~ matern(x, z)", &ds);
    assert_eq!(length_scale(&auto), MaternLengthScale::auto());
    assert!(searched(&auto, 0));
    crate::smooth::auto_init_length_scale_in_place(ds.values.view(), &mut auto.smooth_terms[0]);
    let start = length_scale(&auto);
    assert!(
        matches!(start, MaternLengthScale::Auto { resolved: Some(value) } if value > 0.0),
        "{start:?}"
    );
    assert!(searched(&auto, 0));

    let fixed = build_formula("y ~ matern(x, z, length_scale=0.75)", &ds);
    assert_eq!(length_scale(&fixed), MaternLengthScale::fixed(0.75));
    assert!(!searched(&fixed, 0));
    // Zero is not a range, and would read as the marker of an omitted one (#3764).
    let refused = formula_error("y ~ matern(x, z, length_scale=0.0)", &ds);
    assert!(refused.contains("positive finite"), "{refused}");
}

fn basis_size(margin: &BSplineBasisSpec) -> usize {
    match &margin.knotspec {
        BSplineKnotSpec::Generate { num_internal_knots, .. }
        | BSplineKnotSpec::Automatic { num_internal_knots, .. } => {
            num_internal_knots + margin.degree + 1
        }
        BSplineKnotSpec::PeriodicUniform { num_basis, .. } => *num_basis,
        BSplineKnotSpec::Provided(knots) => knots.len().saturating_sub(margin.degree + 1),
        BSplineKnotSpec::NaturalCubicRegression { knots } => knots.len(),
    }
}

fn tensor_margin_basis_sizes(ds: &Dataset, formula: &str) -> Vec<usize> {
    tensor_spec(&build_formula(formula, ds), 0).marginalspecs.iter().map(basis_size).collect()
}

#[test]
fn validate_known_options_lists_valid_option_names_for_unknown_parameter() {
    let mut options = BTreeMap::new();
    options.insert("lengt_scale".to_string(), "0.25".to_string());
    let err = validate_known_options(
        "matern",
        &options,
        &["bs", "length_scale", "centers", "k", "nu"],
    )
    .expect_err("unknown smooth option should be rejected");
    assert!(
        err.contains("matern() does not accept option `lengt_scale`"),
        "error should name the invalid option, got: {err}"
    );
    assert!(
        err.contains("Did you mean `length_scale`?"),
        "error should suggest the closest valid option, got: {err}"
    );
    assert!(
        err.contains("Valid options: ["),
        "error should list valid option names, got: {err}"
    );
    // No name is let through because of how it is spelled.
    let underscored = BTreeMap::from([("__default_sizing_rows".to_string(), "2".to_string())]);
    validate_known_options("matern", &underscored, &["centers"])
        .expect_err("an unknown option is refused, whatever it starts with");
}

#[test]
fn tensor_margin_sizes_split_the_budget_and_respect_each_margin_support() {
    // Two continuous margins split the budget as evenly as integers allow.
    assert_eq!(tensor_margin_sizes(&[200, 200], 49), vec![7, 7]);
    let split = tensor_margin_sizes(&[200, 200], 98);
    assert_eq!(split.iter().product::<usize>(), 90);
    assert!(split.iter().all(|&k| k == 9 || k == 10), "{split:?}");
    // `te(season, hour)`: the 4-level margin cannot take its geometric share,
    // so the headroom goes to `hour` until it too reaches its 24 values.
    assert_eq!(tensor_margin_sizes(&[4, 24], 49), vec![4, 12]);
    assert_eq!(tensor_margin_sizes(&[4, 24], 96), vec![4, 24]);
    assert_eq!(tensor_margin_sizes(&[4, 24], 10_000), vec![4, 24]);
}

fn default_te_margin_dims(ds: &Dataset, formula: &str) -> Vec<usize> {
    let terms = build_formula(formula, ds);
    let margins = &tensor_spec(&terms, 0).marginalspecs;
    for margin in margins {
        let knots = &margin.knotspec;
        assert!(matches!(knots, BSplineKnotSpec::NaturalCubicRegression { .. }), "{knots:?}");
    }
    margins.iter().map(basis_size).collect()
}

/// The default `te` is a 2-D smooth and takes the same total basis dimension
/// as any other 2-covariate default smooth on these rows, not a fixed per-margin
/// table (the bump2d audit case). That dimension is the engine's pilot width; the
/// fit grows it where the adequacy test asks (#3078), so no count beyond the
/// shared default is this builder's to pin.
#[test]
fn default_te_takes_the_engine_default_basis_dimension_for_its_rows() {
    let n = 3200;
    let ds = square(n);
    let dims = default_te_margin_dims(&ds, "y ~ te(x, z)");
    assert_eq!(
        dims,
        tensor_margin_sizes(&[n, n], default_num_centers(n, 2)),
        "default te margins must split the engine's 2-D default budget"
    );
}

/// A low-cardinality margin is capped at its distinct values and hands the
/// remaining budget to the other margin (the bike audit case): `te(season,
/// hour)` gives season its 4 values and hour the rest of the tensor budget,
/// `⌊budget / 4⌋` functions up to its 24 values, instead of the geometric share
/// `⌊√budget⌋` a margin of equal support would get.
#[test]
fn default_te_gives_a_low_cardinality_margins_share_to_the_other_margin() {
    let ds = continuous_dataset(
        &["y", "season", "hour"],
        (0..960)
            .map(|i| {
                let season = (i % 4) as f64 + 1.0;
                let hour = ((i / 4) % 24) as f64;
                vec![season + hour, season, hour]
            })
            .collect(),
    );
    // The budget is the default 2-D basis dimension on these rows, held to the
    // 96 distinct (season, hour) cells.
    let budget = default_num_centers(ds.values.nrows(), 2).min(96);
    let hour = (budget / 4).min(24);
    assert!(
        hour > (budget as f64).sqrt().floor() as usize,
        "the fixture must leave season a share to hand over: budget {budget}"
    );
    assert_eq!(
        default_te_margin_dims(&ds, "y ~ te(season, hour)"),
        vec![4, hour]
    );
}

/// #1776, #1752: a cyclic margin without `period=` wraps on the range of its data.
#[test]
fn bare_doubly_cyclic_tensor_derives_period_from_data_range_1776() {
    let terms = build_formula("y ~ te(x, z, bs=c('cyclic','cyclic'))", &square(40));
    let margins = &tensor_spec(&terms, 0).marginalspecs;
    assert_eq!(margins.len(), 2);
    for margin in margins {
        let knots = &margin.knotspec;
        assert!(matches!(knots, BSplineKnotSpec::PeriodicUniform { .. }), "{knots:?}");
    }
}

#[test]
fn a_period_makes_a_one_dimensional_bspline_wrap() {
    let ds = continuous_dataset(
        &["y", "theta"],
        (0..16)
            .map(|i| {
                let theta = std::f64::consts::TAU * i as f64 / 16.0;
                vec![theta.sin(), theta]
            })
            .collect(),
    );
    let pi = std::f64::consts::PI;
    for (origin, start) in [("0", 0.0), ("-pi", -pi), ("-0.5*pi", -0.5 * pi)] {
        let terms = build_formula(&format!("y ~ s(theta, period=2*pi, origin={origin}, k=8)"), &ds);
        let spec = bspline_spec(&terms, 0);
        assert!(
            matches!(
                &spec.knotspec,
                BSplineKnotSpec::PeriodicUniform { data_range, num_basis: 8, .. }
                    if *data_range == (start, start + 2.0 * pi)
            ),
            "origin={origin}: {:?}",
            spec.knotspec
        );
    }
}

/// SPEC rules 12 and 14: every effect but the intercept can shrink to zero unless the user opts
/// out. `bounded()` does it through the prior of its interval transform, not through a ridge.
#[test]
fn a_linear_effect_can_shrink_to_zero_unless_it_opts_out() {
    let ds = square(24);
    for (formula, ridge) in [
        ("y ~ x + z + x:z", vec![true; 3]),
        ("y ~ linear(x)", vec![true]),
        ("y ~ linear(x, min=0, max=2)", vec![true]),
        ("y ~ nonnegative(x)", vec![true]),
        ("y ~ nonpositive(x)", vec![true]),
        ("y ~ bounded(z, min=-2, max=2)", vec![false]),
        ("y ~ linear(x, double_penalty=false)", vec![false]),
        ("y ~ linear(x:z, double_penalty=false)", vec![false]),
        ("y ~ nonnegative(x, double_penalty=false)", vec![false]),
    ] {
        let terms = build_formula(formula, &ds).linear_terms;
        let got: Vec<bool> = terms.iter().map(|term| term.double_penalty).collect();
        assert_eq!(got, ridge, "{formula}");
    }
    parse_formula("y ~ linear(x, double_penalty=flase)").expect_err("a misspelled opt-out");
}

#[test]
fn a_smooth_can_shrink_to_zero_unless_it_opts_out() {
    let ds = square(36);
    for term in ["s(x, bs=cr", "te(x, z", "ti(x, z", "t2(x, z"] {
        for (option, expected) in [("", true), (", double_penalty=false", false)] {
            let formula = format!("y ~ {term}{option})");
            let double_penalty = match &build_formula(&formula, &ds).smooth_terms[0].basis {
                SmoothBasisSpec::BSpline1D { spec, .. } => spec.double_penalty,
                SmoothBasisSpec::TensorBSpline { spec, .. } => spec.double_penalty,
                other => panic!("{formula}: {other:?}"),
            };
            assert_eq!(double_penalty, expected, "{formula}");
        }
    }
}

/// gam#1130: `k=3` is too small for a cubic basis, so the basis is a quadratic without interior
/// knots, as in mgcv.
#[test]
fn univariate_ps_small_k_degree_reduces_through_build() {
    for formula in ["y ~ s(x, bs='ps', k=3)", "y ~ s(x, k=3)"] {
        let terms = build_formula(formula, &line(32));
        let spec = bspline_spec(&terms, 0);
        assert_eq!((spec.degree, basis_size(spec)), (2, 3), "{formula}");
        assert!((1..=2).contains(&spec.penalty_order), "{formula}: {}", spec.penalty_order);
    }
}

#[test]
fn formula_shape_constraint_round_trips_and_rejects_bogus() {
    let ds = line(32);
    let terms = build_formula("y ~ s(x, shape=monotone_increasing)", &ds);
    assert_eq!(terms.smooth_terms[0].shape, ShapeConstraint::MonotoneIncreasing);
    let error = formula_error("y ~ s(x, shape=bogus)", &ds);
    assert!(error.contains("unknown shape constraint"), "{error}");
}

/// Nobody chose the count, so the centers are a pilot that the fit may refine.
#[test]
fn default_sphere_smooth_uses_spherical_farthest_point_centers() {
    let terms = build_formula("y ~ sphere(lat, lon)", &sphere_dataset());
    let SmoothBasisSpec::Sphere { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected sphere term");
    };
    let CenterStrategy::Auto(inner) = &spec.center_strategy else {
        panic!("default sphere centers must be an adaptive pilot: {:?}", spec.center_strategy);
    };
    assert!(matches!(**inner, CenterStrategy::FarthestPoint { .. }));
}

#[test]
fn one_dimensional_duchon_defaults_to_scale_free_length_scale() {
    let ds = line(32);
    let terms = build_formula("y ~ duchon(x)", &ds);
    let spec = duchon_spec(&terms, 0);
    assert_eq!(spec.length_scale, None);
    assert!(matches!(
        spec.center_strategy,
        CenterStrategy::Auto(ref inner)
            if matches!(
                inner.as_ref(),
                CenterStrategy::UniformGrid { .. }
            )
    ));
}

#[test]
fn formula_duchon_default_does_not_enable_collocation_operators() {
    let ds = continuous_dataset(
        &["y", "x", "z"],
        (0..40)
            .map(|i| {
                let x = (i as f64 / 39.0).fract();
                let z = ((7 * i) as f64 / 39.0).fract();
                vec![x + z, x, z]
            })
            .collect(),
    );
    let terms = build_formula("y ~ duchon(x, z)", &ds);
    let spec = duchon_spec(&terms, 0);
    assert!(matches!(
        spec.operator_penalties.mass,
        OperatorPenaltySpec::Disabled
    ));
    assert!(matches!(
        spec.operator_penalties.tension,
        OperatorPenaltySpec::Disabled
    ));
    assert!(matches!(
        spec.operator_penalties.stiffness,
        OperatorPenaltySpec::Disabled
    ));
}

#[test]
fn one_dimensional_duchon_length_scale_opts_into_hybrid_mode() {
    let ds = line(32);
    let terms = build_formula("y ~ duchon(x, length_scale=0.25)", &ds);
    let spec = duchon_spec(&terms, 0);
    assert_eq!(spec.length_scale, Some(crate::basis::MaternLengthScale::fixed(0.25)));
}

/// A default 2-D Duchon is built at the provisioned low-rank default, the
/// generic spatial count held to `10 · 3^(d - 1)` = 30 centers, and the
/// standard workflow, whose loop grows it, starts it at the rate-derived pilot
/// (#3149).
#[test]
fn multidimensional_duchon_default_is_provisioned_and_the_loop_starts_it_at_its_pilot() {
    let ds = continuous_dataset(
        &["y", "x1", "x2"],
        (0..500)
            .map(|i| {
                let x1 = 2.0 * (i as f64 / 499.0) - 1.0;
                let x2 = (((37 * i) % 500) as f64 / 499.0) * 2.0 - 1.0;
                vec![(2.0 * x1).sin() + (1.5 * x2).cos(), x1, x2]
            })
            .collect(),
    );
    let terms = build_formula("y ~ duchon(x1, x2)", &ds);
    let basis = &terms.smooth_terms[0].basis;
    let SmoothBasisSpec::Duchon { spec, .. } = basis else {
        panic!("expected Duchon term");
    };
    let CenterStrategy::Auto(inner) = &spec.center_strategy else {
        panic!("expected auto center strategy");
    };
    let CenterStrategy::FarthestPoint { num_centers } = inner.as_ref() else {
        panic!("expected farthest-point default centers, got {inner:?}");
    };
    // The rate-derived default (#3149) held to the provisioned low-rank cap of
    // `10 · 3^(d − 1)` = 30 centers in 2-D (#1757).
    assert_eq!(
        *num_centers,
        default_num_centers(500, 2).min(30),
        "the provisioned 2-D Duchon default is the rate default held to the low-rank 30"
    );
    // The pilot is the polynomial null space plus the penalized resolution
    // rank at n=500 in 2-D — not a fixed per-dimension constant.
    let polynomial_cols = match spec.nullspace_order {
        DuchonNullspaceOrder::Zero => 1,
        DuchonNullspaceOrder::Linear => 3,
        DuchonNullspaceOrder::Degree(degree) => crate::basis::duchon_nullspace_dimension(2, degree),
    };
    assert_eq!(
        crate::smooth::starting_resolution(basis, ds.values.view(), None),
        Some(crate::smooth::AdaptiveResolution::Centers(starting_num_centers(
            500,
            2,
            polynomial_cols
        )))
    );
}

/// #3149: the default `s(x)` is built at the provisioned default, adequate without growth. Only the
/// standard workflow, whose loop grows it, starts it elsewhere. Where the loop scores every size, 7
/// knots are enough to start with, or the pilot of few rows. A penalty on the slope has no such
/// score, so its smooth starts at the pilot, one free function and `⌈n^{1/3}⌉` more (#3331).
#[test]
fn default_bspline_is_provisioned_and_the_loop_starts_it_small_3149() {
    use crate::smooth::{AdaptiveResolution, starting_resolution};
    for (formula, n, start) in [
        ("y ~ s(x)", 100, 3),
        ("y ~ s(x)", 10_000, 7),
        ("y ~ s(x, penalty_order=1)", 10_000, 19),
    ] {
        let ds = line(n);
        let terms = build_formula(formula, &ds);
        let basis = &terms.smooth_terms[0].basis;
        let SmoothBasisSpec::BSpline1D { spec, .. } = basis else {
            panic!("expected a 1-D B-spline");
        };
        assert_eq!(basis_size(spec), 12, "the provisioned size of {formula} at n = {n}");
        assert_eq!(
            starting_resolution(basis, ds.values.view(), None),
            Some(AdaptiveResolution::InternalKnots(start)),
            "{formula}, {n} rows"
        );
    }
}

/// A row carrying `w` observations starts the loop where `w` replicated rows
/// do, for a univariate spline and a tensor alike, so frequency weights and
/// duplication reach the same basis; a zero-observation row counts for nothing.
#[test]
fn weighted_rows_start_the_loop_where_their_replication_does() {
    use crate::smooth::starting_resolution;
    let n = 300;
    let weighted = square(n);
    let copies = |i: usize| i % 3 + 1;
    let rows: Vec<usize> = (0..n).flat_map(|i| std::iter::repeat_n(i, copies(i))).collect();
    let mut repeated = weighted.clone();
    repeated.values = weighted.values.select(ndarray::Axis(0), &rows);
    let observations = Array1::from_iter((0..n).map(|i| copies(i) as f64));
    for formula in ["y ~ s(x)", "y ~ te(x, z)"] {
        let start = |ds: &Dataset, observations| {
            let basis = &build_formula(formula, ds).smooth_terms[0].basis;
            starting_resolution(basis, ds.values.view(), observations)
        };
        let from_weights = start(&weighted, Some(observations.view()));
        assert!(from_weights.is_some(), "{formula}: an adaptive default");
        assert_eq!(from_weights, start(&repeated, None), "{formula}");
    }
    let terms = build_formula("y ~ s(x)", &weighted);
    let excluded = Array1::from_iter((0..n).map(|i| (i % 2) as f64));
    let start = |observations: Option<ArrayView1<'_, f64>>, rows: usize| {
        let data = weighted.values.slice(s![..rows, ..]);
        starting_resolution(&terms.smooth_terms[0].basis, data, observations)
    };
    assert_eq!(start(Some(excluded.view()), n), start(None, n / 2));
    assert_ne!(start(None, n), start(None, n / 2), "the two row counts start apart");
}

/// The growth loop compares a fit with one on the next level of its basis only if that contains
/// the basis it has. Where it doesn't, the smooth keeps the small size it started with. Grids are
/// the hard case, because many points are equally far from the centers chosen so far. A
/// measure-jet smooth is not here: the loop leaves it at its default size.
#[test]
fn every_default_basis_is_contained_in_its_next_level() {
    use crate::smooth::{
        adaptive_refinement_can_nest, adaptive_resolution_support, adaptive_resolution_width,
        apply_adaptive_resolution, build_term_collection_design,
        freeze_term_collection_from_design, realized_basis_nests, refined_adaptive_resolution,
        starting_resolution,
    };
    type Points = Vec<(f64, f64)>;
    let grid = |rows: usize, columns: usize| -> Points {
        let at = |i: usize, of: usize| i as f64 / (of - 1) as f64;
        (0..rows * columns).map(|i| (at(i / columns, rows), at(i % columns, columns))).collect()
    };
    // Multiples of two irrational numbers fill the square evenly.
    let scattered: Points = (1..=500)
        .map(|i| ((i as f64 * 0.754_877_666).fract(), (i as f64 * 0.569_840_291).fract()))
        .collect();
    let round = |v: f64| (20.0 * v).round() / 20.0;
    let rounded: Points = scattered.iter().map(|&(x, z)| (round(x), round(z))).collect();
    let mut faults = Vec::new();
    let mut compared = 0;
    for (places, points) in [
        ("square grid", grid(22, 22)),
        ("oblong grid", grid(40, 13)),
        ("rounded", rounded),
        ("scattered", scattered),
    ] {
        let row = |(i, &(x, z)): (usize, &(f64, f64))| {
            vec![0.0, x, z, (i % 3) as f64, 160.0 * x - 80.0, 360.0 * z - 180.0]
        };
        let ds = mixed_dataset(
            &[("y", &[]), ("x", &[]), ("z", &[]), ("g", &["a", "b", "c"]), ("lat", &[]), ("lon", &[])],
            points.iter().enumerate().map(row).collect(),
        );
        let data = ds.values.view();
        for term in [
            "s(x)",
            "s(x, bs=tps)",
            "cyclic(x)",
            "s(x, by=g)",
            "s(x, g, bs=fs)",
            "s(x, g, bs=sz)",
            "te(x, z)",
            "ti(x, z)",
            "t2(x, z)",
            "s(x, z)",
            "s(x, z, by=g)",
            "duchon(x, z)",
            "matern(x, z)",
            "curv(x, z)",
            "sphere(lat, lon)",
            "sphere(lat, lon, method=harmonic)",
        ] {
            let mut spec = build_formula(&format!("y ~ {term}"), &ds);
            let basis = spec.smooth_terms[0].basis.clone();
            assert!(adaptive_refinement_can_nest(&basis), "{term} is never grown");
            let start = starting_resolution(&basis, data, None).expect("a start");
            let support = adaptive_resolution_support(&basis, data).expect("a support");
            let mut level = start.clone();
            let mut smaller: Option<(SmoothBasisSpec, usize, usize)> = None;
            loop {
                apply_adaptive_resolution(&mut spec.smooth_terms[0].basis, data, &level)
                    .unwrap_or_else(|error| panic!("{term} at {level}: {error}"));
                let built = build_term_collection_design(data, &spec)
                    .map_err(|error| error.to_string())
                    .and_then(|design| {
                        freeze_term_collection_from_design(&spec, &design)
                            .map(|frozen| (design, frozen))
                            .map_err(|error| error.to_string())
                    });
                let (design, mut frozen) = match built {
                    Ok(built) => built,
                    Err(error) => {
                        faults.push(format!("{term}, {places}, {level}: {error}"));
                        break;
                    }
                };
                let free = design.smooth.terms[0].wald_unpenalized_dim();
                let now = (frozen.smooth_terms.swap_remove(0).basis, free, design.penalties.len());
                if let Some((before, free, penalties)) = &smaller {
                    compared += 1;
                    if !(realized_basis_nests(before, &now.0) && (*free, *penalties) == (now.1, now.2)) {
                        faults.push(format!(
                            "{term}, {places}, {level}: free {free} and {}, penalties {penalties} and {}, \
                             contained: {}",
                            now.1,
                            now.2,
                            realized_basis_nests(before, &now.0)
                        ));
                    }
                }
                smaller = Some(now);
                let next = refined_adaptive_resolution(&level, &support);
                if !next.exceeds(&level) || adaptive_resolution_width(&basis, data, &next) > 200 {
                    break;
                }
                level = next;
            }
        }
    }
    assert!(compared > 60, "only {compared} levels compared");
    assert!(faults.is_empty(), "{} of {compared}:\n{}", faults.len(), faults.join("\n"));
}

/// The rows of level `a` leave out the middle third, where some splines have their whole
/// support. The curve without roughness is still a straight line there, on rows of the fit and
/// on new ones.
#[test]
fn a_level_with_a_gap_in_its_rows_keeps_its_straight_line() {
    use crate::smooth::{build_term_collection_design, freeze_term_collection_from_design};
    use gam_linalg::faer_ndarray::FaerEigh;
    let rows: Vec<Vec<f64>> = (0..400)
        .map(|i| vec![0.0, i as f64 / 399.0, (i % 2) as f64])
        .filter(|row| row[2] == 1.0 || !(0.33..0.67).contains(&row[1]))
        .collect();
    let ds = mixed_dataset(&[("y", &[]), ("x", &[]), ("g", &["a", "b"])], rows);
    let grid = Array2::from_shape_fn((101, 3), |(i, column)| {
        if column == 1 { i as f64 / 100.0 } else { 0.0 }
    });
    let spec = build_formula("y ~ s(x, by=g, k=24)", &ds);
    let design = build_term_collection_design(ds.values.view(), &spec).expect("a design");
    let frozen = freeze_term_collection_from_design(&spec, &design).expect("frozen");
    let term = &design.smooth.terms[0];
    assert!(term.name.ends_with("[a]"), "{} is not the level with the gap", term.name);
    let curvature = &term.active_penalties[0];
    assert_eq!((curvature.nullity, term.active_penalties.len()), (1, 2));
    let (values, vectors) = curvature.matrix.eigh(faer::Side::Lower).expect("a spectrum");
    let flattest = (0..values.len()).min_by(|&a, &b| values[a].total_cmp(&values[b])).unwrap();
    let replay = build_term_collection_design(grid.view(), &frozen).expect("a replay");
    let line = replay.smooth.term_designs[0].to_dense().dot(&vectors.column(flattest));
    let rise = (line[100] - line[0]).abs();
    let bend = (1..100)
        .map(|i| (line[i + 1] - 2.0 * line[i] + line[i - 1]).abs())
        .fold(0.0_f64, f64::max);
    assert!(bend < 1e-7 * rise, "the curve bends by {bend:e} and rises by {rise:e}");
}

/// The provisioned open B-spline default: `unique / 4` internal knots, held
/// between 4 and 8.
#[test]
fn provisioned_internal_knots_follow_the_unique_value_rule() {
    let few = Array1::from_iter((0..6).map(|v| v as f64));
    assert_eq!(provisioned_internal_knots_for_column(few.view()), 4);
    let many = Array1::from_iter((0..100).map(|v| v as f64));
    assert_eq!(provisioned_internal_knots_for_column(many.view()), 8);
    let boundary = Array1::from_iter((0..32).map(|v| v as f64));
    assert_eq!(provisioned_internal_knots_for_column(boundary.view()), 8);
}

fn spectral_duchon_dataset(rows: usize) -> Dataset {
    continuous_dataset(
        &["y", "x1", "x2", "x3", "x4"],
        (0..rows)
            .map(|i| {
                let x = i as f64 / (rows - 1) as f64;
                vec![
                    x.sin(),
                    x,
                    (3.0 * x).sin(),
                    (5.0 * x).cos(),
                    (7.0 * x).sin(),
                ]
            })
            .collect(),
    )
}

fn spectral_duchon_strategy(ds: &Dataset, formula: &str) -> CenterStrategy {
    let terms = build_formula(formula, ds);
    let spec = duchon_spec(&terms, 0);
    spec.center_strategy.clone()
}

/// The spectral Duchon landmarks are the engine's own space-filling design
/// (the one every other 4-D Duchon smooth uses), sized by the engine's n^0.4
/// spatial landmark budget. They used to be a clone of R's Mersenne-Twister
/// `set.seed(1); sample(...)` over `min(n_unique, 2000)` rows, frozen as
/// user-provided coordinates.
#[test]
fn spectral_duchon_landmarks_are_the_engine_space_filling_design() {
    let ds = spectral_duchon_dataset(64);
    let strategy = spectral_duchon_strategy(&ds, "y ~ duchon(x1, x2, x3, x4, rank=6, order=0)");
    let CenterStrategy::DuchonSpectral { knots, basis } = &strategy else {
        panic!("expected spectral center strategy");
    };
    assert_eq!(basis.rank(), 6);
    let budget = default_num_centers(64, 4);
    assert!(
        matches!(
            knots.as_ref(),
            CenterStrategy::EqualMassCovarRepresentative { num_centers } if *num_centers == budget
        ),
        "spectral landmarks must be the {budget}-center 4-D equal-mass design, got {knots:?}"
    );
}

/// A retained rank above the landmark budget sizes the landmark set to that
/// rank instead of refusing: the truncation can only keep eigenvectors a
/// landmark set of at least that size spans.
#[test]
fn spectral_duchon_landmarks_span_the_requested_rank() {
    let ds = spectral_duchon_dataset(64);
    let budget = default_num_centers(64, 4);
    let rank = budget + 4;
    let strategy = spectral_duchon_strategy(
        &ds,
        &format!("y ~ duchon(x1, x2, x3, x4, rank={rank}, order=0)"),
    );
    let CenterStrategy::DuchonSpectral { knots, .. } = &strategy else {
        panic!("expected spectral center strategy");
    };
    assert_eq!(crate::basis::center_strategy_num_centers(knots), Some(rank));
}

/// Repeated coordinate rows never make the spectral landmark budget
/// unsatisfiable (#2623): the space-filling design picks distinct rows, and the
/// realized basis builds with the requested rank.
#[test]
fn spectral_duchon_builds_on_data_with_repeated_rows_2623() {
    let rows = 120usize;
    let mut data: Vec<Vec<f64>> = (0..rows)
        .map(|i| {
            let x = (i % 60) as f64 / 59.0;
            vec![(4.0 * x).sin(), x, (2.0 * x).cos()]
        })
        .collect();
    data[rows - 1] = data[0].clone();
    let ds = continuous_dataset(&["y", "x1", "x2"], data);
    let terms = build_formula("y ~ duchon(x1, x2, rank=8)", &ds);
    let design = crate::smooth::build_term_collection_design(ds.values.view(), &terms)
        .expect("spectral Duchon basis on repeated rows");
    let dense = design.design.to_dense();
    assert_eq!(dense.nrows(), rows);
    assert!(dense.iter().all(|v| v.is_finite()));
}

#[test]
fn parse_matern_nu_accepts_equivalent_half_integer_forms() {
    let cases = [
        ("1/2", MaternNu::Half),
        (" 1 / 2 ", MaternNu::Half),
        (".5", MaternNu::Half),
        ("0.50", MaternNu::Half),
        ("3 / 2", MaternNu::ThreeHalves),
        ("1.50", MaternNu::ThreeHalves),
        ("5 / 2", MaternNu::FiveHalves),
        ("2.500000000000", MaternNu::FiveHalves),
        ("7 / 2", MaternNu::SevenHalves),
        ("3.50", MaternNu::SevenHalves),
        ("9 / 2", MaternNu::NineHalves),
        ("4.50", MaternNu::NineHalves),
    ];
    for (raw, expected) in cases {
        let parsed = parse_matern_nu(raw).expect(raw);
        assert!(
            matches!(
                (parsed, expected),
                (MaternNu::Half, MaternNu::Half)
                    | (MaternNu::ThreeHalves, MaternNu::ThreeHalves)
                    | (MaternNu::FiveHalves, MaternNu::FiveHalves)
                    | (MaternNu::SevenHalves, MaternNu::SevenHalves)
                    | (MaternNu::NineHalves, MaternNu::NineHalves)
            ),
            "parsed {raw:?} as {parsed:?}, expected {expected:?}"
        );
    }
}

/// A value that is not exactly one of the supported half-integers is refused,
/// however close it is: the former `1e-12` window admitted spellings such as
/// `1.4999999999999` as ν = 3/2 (#2469).
#[test]
fn parse_matern_nu_refuses_values_near_but_not_equal_to_a_half_integer() {
    for raw in [
        "1.4999999999999",
        "2.5000000000001",
        "0.5000000000001",
        "9/2.0000000000001",
    ] {
        assert!(
            parse_matern_nu(raw).is_err(),
            "{raw:?} is not a supported half-integer smoothness"
        );
    }
}

#[test]
fn parse_matern_nu_rejects_unsupported_or_invalid_values() {
    for raw in ["1", "2", "11/2", "1/0", "nan", "fast"] {
        let err = parse_matern_nu(raw).expect_err(raw);
        assert!(
            err.contains("supported half-integer values"),
            "unexpected error for {raw:?}: {err}"
        );
    }
}

/// `k` counts the functions, `interior knots + degree + 1`. A `k` too small for the degree lowers
/// it, as in mgcv; a floor of two knots once turned `k=4` and `k=5` into six functions silently.
#[test]
fn k_is_the_number_of_functions_of_a_bspline() {
    let read = |k: &str| {
        let options = BTreeMap::from([("k".to_string(), k.to_string())]);
        parse_ps_internal_knots(&options, 3, 20)
    };
    for (k, knots, degree) in
        [("2", 0, 1), ("3", 0, 2), ("4", 0, 3), ("5", 1, 3), ("6", 2, 3), ("10", 6, 3)]
    {
        assert_eq!(read(k), Ok((knots, false, degree)), "k={k}");
    }
    let error = read("1").expect_err("no B-spline basis has one function");
    assert!(error.contains("requires k >= 2"), "{error}");
}

#[test]
fn factor_smooth_marginal_degree_reduces_for_small_k() {
    for (k, degree) in [(3, 2), (2, 1)] {
        let spec = factor_smooth_spec_for(&format!("y ~ s(x, g, bs=fs, k={k})"), &factor_dataset());
        assert_eq!((spec.marginal.degree, basis_size(&spec.marginal)), (degree, k));
        assert!(spec.marginal.penalty_order <= degree, "k={k}: {}", spec.marginal.penalty_order);
    }
}

/// Build a dataset with a ternary continuous covariate `x ∈ {0,1,2}` and a
/// 2-level categorical group `g`, for the low-cardinality cr-cap tests.
fn ternary_factor_dataset() -> Dataset {
    curve_and_factor(&["a", "b"], (0..120).map(|i| ((i % 3) as f64, i % 2)))
}

/// #1541: a `cr` smooth has a knot at each of a few distinct values, which represents any means
/// there. It says so where the formula asks for more.
#[test]
fn a_cr_smooth_asks_for_no_more_than_its_data_hold() {
    for (values, size, knots, noted) in [
        (3, ", k=10", vec![0.0, 1.0, 2.0], true),
        (2, ", k=10", vec![0.0, 1.0], true),
        (2, "", vec![0.0, 1.0], false),
        (9, ", k=2", vec![0.0, 8.0], false),
    ] {
        let rows = (0..90).map(|i| vec![0.0, (i % values) as f64]);
        let ds = continuous_dataset(&["y", "x"], rows.collect());
        let formula = format!("y ~ s(x, bs=cr{size})");
        let parsed = parse_formula(&formula).expect("parse cr smooth");
        let mut notes = Vec::new();
        let terms = build_termspec(&parsed.terms, &ds, &ds.column_map(), &mut notes)
            .unwrap_or_else(|error| panic!("{formula}, {values} values: {error}"));
        let spec = bspline_spec(&terms, 0);
        let BSplineKnotSpec::NaturalCubicRegression { knots: got } = &spec.knotspec else {
            panic!("{formula}, {values} values: {:?}", spec.knotspec);
        };
        assert_eq!(got.to_vec(), knots, "{formula}, {values} values");
        assert_eq!((spec.degree, spec.penalty_order), (3, 2), "{formula}, {values} values");
        let told = notes.iter().any(|text| text.contains("reduced from k=10"));
        assert_eq!(told, noted, "{formula}, {values} values: {notes:?}");
        crate::smooth::build_term_collection_design(ds.values.view(), &terms)
            .unwrap_or_else(|error| panic!("{formula}, {values} values: {error}"));
    }
}

/// #2783: `identifiability=` is read on the 1-D B-spline path, and refused where it has no
/// meaning.
#[test]
fn one_dimensional_identifiability_option_is_parsed_and_validated() {
    use BSplineIdentifiability::{None as Free, RemoveLinearTrend, WeightedSumToZero};
    let centered = BSplineIdentifiability::default;
    let resolve = |token: Option<&str>, default, context| {
        let token = token.map(|token| ("identifiability".to_string(), token.to_string()));
        resolve_bspline_identifiability(&token.into_iter().collect(), default, context)
    };
    let open = BSplineIdentifiabilityContext::default;
    // Absent: the structural default stands. A token wins over it, either way.
    assert!(matches!(resolve(None, Free, open()), Ok(Free)));
    for token in ["none", "None", "'none'", " NONE "] {
        assert!(matches!(resolve(Some(token), centered(), open()), Ok(Free)), "{token}");
    }
    assert!(matches!(
        resolve(Some("sum_tozero"), Free, open()),
        Ok(WeightedSumToZero { weights: None })
    ));
    assert!(matches!(resolve(Some("linear"), centered(), open()), Ok(RemoveLinearTrend)));
    for token in ["totally_bogus", "frozen", "centered"] {
        let error = resolve(Some(token), centered(), open()).expect_err(token);
        assert!(error.contains(token) && error.contains("none, sum_tozero, linear"), "{error}");
    }
    // An anchored end already fixes the level; saying so once more is fine.
    let anchored = || BSplineIdentifiabilityContext { has_anchor: true, ..open() };
    assert!(matches!(resolve(Some("none"), Free, anchored()), Ok(Free)));
    // A cyclic basis has no linear trend, and `cr` no Greville points to read one from.
    let periodic = BSplineIdentifiabilityContext { periodic: true, ..open() };
    let natural = BSplineIdentifiabilityContext { natural_cubic_regression: true, ..open() };
    for (token, context, reason) in [
        ("sum_tozero", anchored(), "anchored endpoint"),
        ("linear", periodic, "periodic"),
        ("linear", natural, "cr"),
    ] {
        let error = resolve(Some(token), centered(), context).expect_err(reason);
        assert!(error.contains(reason), "{error}");
    }
}

/// #2783: the option survives the whole way from formula to spec, open and cyclic.
#[test]
fn one_dimensional_identifiability_option_reaches_the_built_spec() {
    let ds = line(120);
    for (formula, expected) in [
        ("y ~ s(x, k=8)", "WeightedSumToZero"),
        ("y ~ s(x, k=8, identifiability='none')", "None"),
        ("y ~ s(x, k=8, identifiability='linear')", "RemoveLinearTrend"),
        ("y ~ cyclic(x, k=8, period=1)", "WeightedSumToZero"),
        ("y ~ cyclic(x, k=8, period=1, identifiability='none')", "None"),
    ] {
        let terms = build_formula(formula, &ds);
        let built = format!("{:?}", bspline_spec(&terms, 0).identifiability);
        assert!(built.starts_with(expected), "{formula}: {built}");
    }
    for formula in [
        "y ~ s(x, k=8, identifiability='totally_bogus')",
        "y ~ cyclic(x, k=8, period=1, identifiability='totally_bogus')",
        "y ~ cyclic(x, k=8, period=1, identifiability='linear')",
        "y ~ s(x, k=8, bc_left=anchored, anchor_left=0, identifiability='sum_tozero')",
    ] {
        formula_error(formula, &ds);
    }
}

/// #2782: a per-margin option takes one value for every margin or one per margin,
/// and an explicit `knot_placement` is distinguishable from an unset one.
#[test]
fn per_margin_options_take_one_value_or_one_per_margin() {
    let read = |raw: &str, dim: usize| {
        let options = BTreeMap::from([("degree".to_string(), raw.to_string())]);
        parse_per_margin(&options, "degree", dim, |entry| {
            entry.parse::<usize>().map_err(|_| format!("'{entry}' is not a number"))
        })
    };
    assert_eq!(read("2", 3), Ok(vec![Some(2); 3]));
    for list in ["[1, 3]", "c(1, 3)", "(1,3)"] {
        assert_eq!(read(list, 2), Ok(vec![Some(1), Some(3)]), "{list}");
    }
    assert_eq!(read("[1, none]", 2), Ok(vec![Some(1), None]));
    for (raw, expected) in [
        ("[1, 2, 3]", "3 entries for 2 margins"),
        ("[1, banana]", "'banana'"),
        ("[, 3]", "'' is not a number"),
        ("[1, 3,]", "'' is not a number"),
    ] {
        let error = read(raw, 2).expect_err(raw);
        assert!(error.contains(expected) && error.contains(raw), "{error}");
    }

    let placed = BTreeMap::from([("knot_placement".to_string(), "uniform".to_string())]);
    assert_eq!(explicit_knot_placement(&BTreeMap::new()), Ok(None));
    assert_eq!(
        explicit_knot_placement(&placed),
        Ok(Some(crate::basis::BSplineKnotPlacement::Uniform))
    );
}

/// #2782: a margin is `cr` as long as the request describes what `cr` is; naming an option never
/// changes a fit by itself. A list moves only the margin it names, and a period makes one cyclic.
#[test]
fn tensor_margin_leaves_cr_only_when_the_request_needs_a_bspline() {
    let ds = square(200);
    for (options, expected) in [
        ("", ["cr", "cr"]),
        (", degree=3", ["cr", "cr"]),
        (", penalty_order=2", ["cr", "cr"]),
        (", degree=3, penalty_order=2", ["cr", "cr"]),
        (", degree=1", ["ps", "ps"]),
        (", degree=4", ["ps", "ps"]),
        (", penalty_order=1", ["ps", "ps"]),
        (", penalty_order=3", ["ps", "ps"]),
        (", knot_placement='uniform'", ["ps", "ps"]),
        (", knot_placement='quantile'", ["ps", "ps"]),
        (", degree=[1, 3]", ["ps", "cr"]),
        (", period=[1, None]", ["cyclic", "cr"]),
    ] {
        let terms = build_formula(&format!("y ~ te(x, z, k=5{options})"), &ds);
        let kinds: Vec<&str> = tensor_spec(&terms, 0)
            .marginalspecs
            .iter()
            .map(|margin| match margin.knotspec {
                BSplineKnotSpec::NaturalCubicRegression { .. } => "cr",
                BSplineKnotSpec::PeriodicUniform { .. } => "cyclic",
                _ => "ps",
            })
            .collect();
        assert_eq!(kinds, expected, "te(x, z, k=5{options})");
    }
}

/// The margins of a shaped `te()` have to be non-negative: the shaped one for its cone of control
/// points, the others because they weight the shaped curves. A `cr` margin is not, so none is
/// chosen by default and a requested one is refused.
#[test]
fn shaped_tensor_defaults_every_margin_to_a_bspline_and_refuses_cr() {
    let ds = square(200);
    let design = |options: &str| {
        let formula = format!("y ~ te(x, z, k=5, {options}shape=[monotone_increasing, none])");
        let terms = build_formula(&formula, &ds);
        crate::smooth::build_term_collection_design(ds.values.view(), &terms)
    };
    design("").expect("a shaped tensor on B-splines");
    let error = design("bs=[ps, cr], ").expect_err("cr weights change sign").to_string();
    assert!(error.contains("negative values"), "{error}");
}

/// #2781, #2782, #2783: an option that a smooth's list of options lets through has to change the
/// design or be refused. In all three an option was listed and then never read, so the fit came
/// back bit-identical without a word.
///
/// An option that can't change the design belongs in `read_elsewhere`, with its reason.
#[test]
fn no_whitelisted_smooth_option_is_accepted_and_inert() {
    let read_elsewhere = |kind: &str, key: &str| match (kind, key) {
        // Selects the kind of smooth: the other rows of the table.
        (_, "bs") => true,
        // The fit learns the anisotropy; the design starts at none.
        ("duchon", "scale_dims") => true,
        // Says whether the fit searches the range, not where it starts.
        ("measurejet", "learn_length_scale") => true,
        _ => false,
    };

    // Values away from the default. A size has two, since one may be the default on these data;
    // so do flags whose default differs between smooths. An option passes when one value changes
    // the design or when all are refused.
    let probe = |kind: &str, key: &str| -> &'static [&'static str] {
        match (kind, key) {
            // Periodicity: the tensor arm takes per-margin lists; the 1-D
            // arms take a scalar.
            ("tensor", "period") => &["[1.0, None]"],
            ("tensor", "origin") => &["[0.0, None]"],
            ("tensor", "periodic") => &["[0]"],
            // Open-spline interval: wider than the fixture's [0, 1] columns.
            ("tensor", "domain") => &["[[-0.5, 1.5], none]"],
            (_, "domain") => &["[-0.5, 1.5]"],
            (_, "periodic") => &["true"],
            (_, "period") => &["0.7"],
            (_, "origin") => &["0.1"],
            (_, "bc" | "bc_left" | "bc_right") => &["clamped"],
            (_, "anchor" | "anchor_left" | "anchor_right") => &["0.0"],
            // Sizes and orders.
            (_, "k") => &["6", "9"],
            (_, "centers") => &["6", "9"],
            (_, "knots") => &["13", "5"],
            (_, "knot_placement") => &["quantile"],
            (_, "degree") => &["2", "1"],
            (_, "penalty_order") => &["1", "3"],
            (_, "lmax" | "max_degree") => &["2", "1"],
            (_, "rank") => &["5"],
            (_, "order") => &["3", "0"],
            (_, "power") => &["1.5"],
            (_, "nu") => &["1.5"],
            (_, "kappa") => &["0.5"],
            (_, "alpha") => &["0.5"],
            // The order of the jet, in (0, 2); 1.5 is the default.
            (_, "s") => &["1.2"],
            (_, "scales") => &["3"],
            (_, "length_scale") => &["0.4"],
            (_, "double_penalty") => &["false", "true"],
            (_, "identifiability") => &["none"],
            (_, "include_intercept") => &["true"],
            (_, "scale_dims") => &["true"],
            (_, "multiscale") => &["true"],
            (_, "learn_length_scale") => &["false"],
            (_, "radians") => &["true"],
            (_, "method") => &["harmonic"],
            other => panic!("no probe value for {other:?}: add one"),
        }
    };

    // `zbig` has a wide range so that `scale_dims=` has something to change. `x` is uneven so
    // that quantile and uniform knots differ.
    let rows = (0..240).map(|i| {
        let x = ((i % 24) as f64 / 23.0).powi(2);
        let z = (i / 24) as f64 / 9.0;
        let (lat, lon) = (-80.0 + 160.0 * x, -170.0 + 340.0 * z);
        vec![0.0, x, z, 500.0 * z + 3.0, lat, lon, (i % 3) as f64]
    });
    let ds = mixed_dataset(
        &[
            ("y", &[]),
            ("x", &[]),
            ("z", &[]),
            ("zbig", &[]),
            ("lat", &[]),
            ("lon", &[]),
            ("g", &["a", "b", "c"]),
        ],
        rows.collect(),
    );
    let build = |formula: &str| -> Result<Vec<f64>, String> {
        let spec = try_build_formula(formula, &ds).map_err(|err| err.to_string())?;
        // The design, not the spec: `degree=` was once stored in the spec and then ignored by
        // the `cr` builder.
        let design = crate::smooth::build_term_collection_design(ds.values.view(), &spec)
            .map_err(|err| err.to_string())?;
        let dense = design.design.to_dense();
        let mut numbers = vec![dense.ncols() as f64];
        numbers.extend(&dense);
        for penalty in &design.penalties {
            numbers.extend([penalty.col_range.start as f64, penalty.col_range.end as f64]);
            numbers.extend(&penalty.local);
        }
        Ok(numbers)
    };

    // A label, a term that the probe is added to, and its options.
    let kinds: &[(&str, &str, &[&str])] = &[
        ("bspline", "s(x", BSPLINE_SMOOTH_OPTION_KEYS),
        ("cyclic", "cyclic(x", CYCLIC_SMOOTH_OPTION_KEYS),
        ("thinplate", "tps(x, zbig", THINPLATE_SMOOTH_OPTION_KEYS),
        ("matern", "matern(x, zbig", MATERN_SMOOTH_OPTION_KEYS),
        ("duchon", "duchon(x, zbig", DUCHON_SMOOTH_OPTION_KEYS),
        ("sphere", "sphere(lat, lon", SPHERE_SMOOTH_OPTION_KEYS),
        ("curvature", "curv(x, zbig", CURVATURE_SMOOTH_OPTION_KEYS),
        ("measurejet", "mjs(x, zbig", MEASURE_JET_SMOOTH_OPTION_KEYS),
        ("tensor", "te(x, z", TENSOR_SMOOTH_OPTION_KEYS),
        ("fs", "s(x, g, bs='fs'", FACTOR_SMOOTH_OPTION_KEYS),
        ("sz", "s(x, g, bs='sz'", FACTOR_SMOOTH_OPTION_KEYS),
        // `re` takes no option but `bs=`. It must refuse those of its siblings
        // rather than drop them (#2791).
        ("re", "s(x, g, bs='re'", FACTOR_SMOOTH_OPTION_KEYS),
    ];
    // `pca(...)` can't do without its option, and has a test of its own.

    let (mut honoured, mut refused, mut inert) = (0usize, 0usize, Vec::new());
    for (kind, term, keys) in kinds {
        let baseline =
            build(&format!("y ~ {term})")).unwrap_or_else(|error| panic!("{term}): {error}"));
        for key in keys.iter().filter(|key| !read_elsewhere(kind, key)) {
            let same = |design: &[f64]| {
                let close = |(a, b): (&f64, &f64)| (a - b).abs() <= 1e-10 * (1.0 + b.abs());
                design.len() == baseline.len() && design.iter().zip(&baseline).all(close)
            };
            let designs: Vec<Vec<f64>> = probe(kind, key)
                .iter()
                .filter_map(|value| build(&format!("y ~ {term}, {key}={value})")).ok())
                .collect();
            if designs.is_empty() {
                refused += 1;
            } else if designs.iter().any(|design| !same(design)) {
                honoured += 1;
            } else {
                inert.push(format!("{term}, {key}=)"));
            }
        }
    }
    assert!(inert.is_empty(), "accepted without any effect on the design: {inert:?}");
    // Probes that all bounce off an error would prove nothing.
    assert!(honoured + refused >= 90 && honoured > refused, "{honoured} changed, {refused} refused");
}

/// #3632: a Matérn `include_intercept=true` term realizes `[K·Z | 1]`, and
/// its metadata chart `Z` acts on the kernel columns `K` alone. A collection
/// transform acts on all realized columns, so it cannot compose with `Z`. When
/// the transform drops exactly one column, its shape matches `Z`'s, and it used
/// to be taken for `Z` silently. That gave a penalty one column wider than the
/// design, which panicked in the penalty placement. The combination is now
/// refused at every center count when the term is centered. An uncentered term
/// gets no transform. It is realized as `[K·Z | 1]`, with every penalty exactly
/// on the term's own columns. The same term without the appended constant builds
/// with every penalty inside the design.
#[test]
fn matern_include_intercept_is_refused_when_the_collection_transforms_it() {
    let ds = continuous_dataset(
        &["y", "x", "zbig"],
        (0..240)
            .map(|i| {
                let x = ((i % 24) as f64 / 23.0).powi(2);
                let z = (i / 24) as f64 / 9.0;
                vec![(i as f64 * 0.13).sin() + x + z, x, 500.0 * z + 3.0]
            })
            .collect(),
    );
    let build = |formula: &str| {
        let spec = build_formula(formula, &ds);
        crate::smooth::build_term_collection_design(ds.values.view(), &spec)
    };
    let refused = |formula: &str| {
        let err = match build(formula) {
            Ok(_) => panic!("`{formula}` must be refused, not built"),
            Err(err) => err.to_string(),
        };
        assert!(err.contains("include_intercept"), "`{formula}`: {err}");
    };
    for centers in ["", ", centers=6", ", centers=9", ", centers=16", ", centers=30"] {
        refused(&format!("y ~ matern(x, zbig, include_intercept=true{centers})"));
    }
    for centers in [None, Some(6usize), Some(9), Some(16), Some(30)] {
        let count = centers.map_or(String::new(), |centers| format!(", centers={centers}"));
        let formula =
            format!("y ~ matern(x, zbig, include_intercept=true{count}, identifiability=none)");
        let design = build(&formula).unwrap_or_else(|err| panic!("`{formula}` builds: {err}"));
        assert_eq!(design.smooth.terms.len(), 1, "`{formula}`");
        // The smooth block follows the intercept; there are no linear terms.
        let local = design.smooth.terms[0].coeff_range.clone();
        let start = design.intercept_range.end;
        let columns = start + local.start..start + local.end;
        if let Some(centers) = centers {
            assert_eq!(columns.len(), centers + 1, "`{formula}` realizes [K·Z | 1]");
        }
        assert_eq!(columns.end, design.design.to_dense().ncols(), "`{formula}`");
        assert!(!design.penalties.is_empty(), "`{formula}`");
        let mut joint = Array2::<f64>::zeros((columns.len(), columns.len()));
        for penalty in &design.penalties {
            assert_eq!(penalty.col_range, columns, "`{formula}`: penalty off the term's columns");
            assert_eq!(penalty.local.nrows(), columns.len(), "`{formula}`");
            joint += &penalty.local;
        }
        let constant = columns.len() - 1;
        assert!(joint[[constant, constant]] > 0.0, "`{formula}`: the appended constant is shrunk");
    }
    let design = build("y ~ matern(x, zbig)")
        .expect("a Matérn without the appended constant builds");
    let width = design.design.to_dense().ncols();
    assert!(!design.penalties.is_empty());
    for penalty in &design.penalties {
        let range = &penalty.col_range;
        assert!(range.end <= width, "penalty {range:?} outside the {width}-column design");
        assert_eq!(penalty.local.nrows(), range.len(), "penalty block vs its column range");
    }
}

/// #1605, #1542: the curves of `sz` are the B-splines of `fs`. The natural boundary conditions of
/// `cr` bias a curve that bends at its ends.
#[test]
fn sz_factor_smooth_low_cardinality_uses_bspline_marginal() {
    let knots =
        factor_smooth_spec_for("y ~ s(x, g, bs=sz, k=10)", &ternary_factor_dataset()).marginal.knotspec;
    assert!(!matches!(knots, BSplineKnotSpec::NaturalCubicRegression { .. }), "{knots:?}");
}

/// A dataset with a genuinely continuous covariate `x` (many distinct
/// values) and a `L`-level grouping factor `g`, suitable for building a
/// real factor-smooth marginal with a non-trivial {const, linear} null
/// space. `y` is unused by the structural penalty checks below.
fn continuous_x_factor_dataset(n: usize, n_groups: usize) -> Dataset {
    let levels: Vec<String> = (0..n_groups).map(|k| format!("g{k}")).collect();
    let levels: Vec<&str> = levels.iter().map(String::as_str).collect();
    curve_and_factor(&levels, (0..n).map(|i| (i as f64 / (n as f64 - 1.0), i % n_groups)))
}

fn factor_smooth_spec_for(formula: &str, ds: &Dataset) -> FactorSmoothSpec {
    let terms = build_formula(formula, ds);
    let SmoothBasisSpec::FactorSmooth { spec } = &terms.smooth_terms[0].basis else {
        panic!("expected FactorSmooth basis for `{formula}`");
    };
    spec.clone()
}

/// The curves of `fs` are draws from a prior, so the score tests of the other
/// terms keep that prior; the deviations of `sz` are fixed.
#[test]
fn factor_smooths_drawn_from_a_prior_are_exchangeable() {
    let ds = continuous_x_factor_dataset(180, 4);
    for (formula, drawn) in [
        ("y ~ s(x, g, bs=fs, k=8)", true),
        ("y ~ s(x, g, bs=sz, k=8)", false),
    ] {
        let terms = build_formula(formula, &ds);
        let design = crate::smooth::build_term_collection_design(ds.values.view(), &terms)
            .expect("build factor smooth design");
        let (_, range) = design.column_layout().smooth_ranges[0].clone();
        assert!(!range.is_empty(), "{formula}");
        assert_eq!(design.exchangeable_ranges.contains(&range), drawn, "{formula}");
    }
}

/// The penalties of `s(x, g, bs=sz)` and `bs=fs` with `L` levels. `fs` draws all its curves from
/// one prior: one curvature penalty for all of them and a ridge for each null direction of a
/// curve. `sz` has a curvature penalty for each level, as in mgcv, so that a flat group can be
/// shrunk and a busy one left alone, and pools the same ridges (#1605: without them REML had only
/// the curvature penalties to shrink intercepts and slopes with, and oversmoothed). The ridges
/// have one switch, `double_penalty=` (#3969), and act on the `L - 1` free curves.
#[test]
fn sz_has_a_curvature_penalty_per_level_and_the_pooled_ridges_of_fs() {
    let levels = 4;
    let ds = continuous_x_factor_dataset(180, levels);
    let mut workspace = crate::basis::BasisWorkspace::new();
    let mut build = |options: &str| {
        let spec = factor_smooth_spec_for(&format!("y ~ s(x, g, k=8, {options})"), &ds);
        crate::smooth::build_factor_smooth(ds.values.view(), &spec, "term", &mut workspace, true)
            .unwrap_or_else(|error| panic!("{options}: {error}"))
    };
    let curvature = |built: &crate::smooth::LocalSmoothTermBuild| {
        let sources = built.active_penalties.iter().map(|penalty| &penalty.info.source);
        let count = sources.clone().filter(|&source| *source == PenaltySource::Primary).count();
        let mut ridges = sources.skip(count);
        assert!(ridges.all(|source| *source == PenaltySource::DoublePenaltyNullspace), "ridges last");
        count
    };
    let (fs, sz) = (build("bs=fs"), build("bs=sz"));
    let ridges = fs.active_penalties.len() - 1;
    assert!(ridges > 0);
    assert_eq!((curvature(&sz), sz.active_penalties.len()), (levels, levels + ridges));
    assert_eq!(sz.dim * levels, fs.dim * (levels - 1), "the deviations sum to zero");
    for (index, penalty) in sz.active_penalties.iter().enumerate() {
        let analysis = crate::basis::analyze_penalty_block(&penalty.matrix).expect("PSD penalty");
        assert_eq!(penalty.info.original_index, index);
        assert_eq!(penalty.info.effective_rank, analysis.rank, "penalty {index}");
        assert_eq!(penalty.nullity, analysis.nullity, "penalty {index}");
        assert!(index < levels || analysis.rank == levels - 1, "ridge {index}: {}", analysis.rank);
    }
    assert_eq!(build("bs=sz, double_penalty=true").active_penalties.len(), levels + ridges);
    let off = build("bs=sz, double_penalty=false");
    assert_eq!((curvature(&off), off.active_penalties.len()), (levels, levels));
}

fn factor_dataset_l3() -> Dataset {
    curve_and_factor(&["a", "b", "c"], (0..30).map(|i| (i as f64 / 29.0, i % 3)))
}

/// The scores of `pca()` once came from a file with the rows of the fit, so other rows got
/// those as well. One row was refused, because the penalty needs as many as projections.
#[test]
fn pca_projects_the_rows_it_is_given() {
    let ds = square(30);
    let (design, frozen) = fitted_and_frozen("y ~ pca(x, z, basis=[[1, 0.5], [-2, 1e-1]])", &ds);
    let projections = array![[1.0, 0.5], [-2.0, 0.1]];
    let mean = ds.values.mean_axis(ndarray::Axis(0)).expect("rows");
    let scores = |rows: &Array2<f64>| (rows - &mean).slice(s![.., 1..3]).dot(&projections);
    let fitted = design.design.to_dense().slice(s![.., 1..]).to_owned();
    assert!(largest_gap(&fitted, &scores(&ds.values)) < 1e-14);
    assert_eq!(design.penalties.len(), 1);
    for new in [array![[0.0, 0.3, 4.0]], ds.values.slice(s![..;-1, ..]).to_owned()] {
        let built = crate::smooth::build_term_collection_prediction_design(new.view(), &frozen)
            .unwrap_or_else(|error| panic!("{} new rows: {error}", new.nrows()));
        let built = built.design.to_dense().slice(s![.., 1..]).to_owned();
        assert!(largest_gap(&built, &scores(&new)) < 1e-14, "{} new rows", new.nrows());
    }
    let (raw, _) = fitted_and_frozen("y ~ pca(x, z, basis=[[1], [0]], centered=false)", &ds);
    assert_eq!(raw.design.to_dense().column(1), ds.values.column(1));
    for (options, reason) in [
        ("", "needs its projections"),
        (", basis=[[1, 2]]", "1 rows and the term 2 variables"),
        (", basis=[[1, 2], [3]]", "one list of numbers per row"),
        (", basis=[1, 2]", "one list of numbers per row"),
        (", basis=[[a], [b]]", "one list of numbers per row"),
        (", basis=[[], []]", "one list of numbers per row"),
    ] {
        let error = formula_error(&format!("y ~ pca(x, z{options})"), &ds);
        assert!(error.contains(reason), "{options}: {error}");
    }
}

/// `s(x, g, bs="re")` is a random intercept and a random slope, each with a ridge of its own. The
/// intercept is `group(g)`, which the formula may also have. A group that the fit never saw has
/// neither (#2365).
#[test]
fn a_random_line_is_a_random_intercept_and_a_random_slope() {
    let ds = factor_dataset_l3();
    let (design, frozen) = fitted_and_frozen("y ~ s(x, g, bs=re)", &ds);
    let names: Vec<&str> =
        design.random_effect_ranges.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["g", "g:x"]);
    assert_eq!(design.exchangeable_ranges, [1..4, 4..7]);
    assert_eq!(design.penalties.len(), 2);
    for formula in ["y ~ s(g, x, bs=re)", "y ~ group(g) + s(x, g, bs=re)"] {
        let (same, _) = fitted_and_frozen(formula, &ds);
        assert_eq!(same.design.to_dense(), design.design.to_dense(), "{formula}");
    }
    // Of two columns of numbers either could be the group. Only `group()` says which.
    let rows = (0..30).map(|i| vec![0.0, f64::from(2000 + i % 3), f64::from(i) / 29.0]);
    let numbered = continuous_dataset(&["y", "year", "x"], rows.collect());
    let unclear = formula_error("y ~ s(x, year, bs=re)", &numbered);
    assert!(unclear.contains("group(year)"), "{unclear}");
    let (named, _) = fitted_and_frozen("y ~ group(year) + s(x, year, bs=re)", &numbered);
    assert_eq!(named.exchangeable_ranges, [1..4, 4..7]);
    let (reversed, _) = fitted_and_frozen("y ~ group(year) + s(year, x, bs=re)", &numbered);
    assert_eq!(reversed.design.to_dense(), named.design.to_dense());
    // A group with one row has a slope of its own too: it is a draw like the others.
    let single = curve_and_factor(&["a", "b", "c"], (0..21).map(|i| (i as f64, i.min(2))));
    let (sparse, _) = fitted_and_frozen("y ~ s(x, g, bs=re)", &single);
    assert_eq!(sparse.exchangeable_ranges, [1..4, 4..7]);
    let held_out = ndarray::array![[0.0, 0.7, 7.0]];
    let row = crate::smooth::build_term_collection_design(held_out.view(), &frozen)
        .expect("a held-out group is predicted from the other terms")
        .design
        .to_dense();
    assert_eq!(row.row(0).to_vec(), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
}

/// #2791: `bs='re'` is a random intercept and slope. It has no spline, so an option that shapes
/// one is refused with a pointer to `fs`, which reads it.
#[test]
fn random_effect_flavour_refuses_the_basis_options_it_cannot_honour_2791() {
    let ds = factor_dataset_l3();
    build_formula("y ~ s(x, g, bs='re')", &ds);
    for option in [
        "k=9",
        "knots=5",
        "knot_placement=quantile",
        "degree=2",
        "penalty_order=1",
        "double_penalty=false",
    ] {
        let error = formula_error(&format!("y ~ s(x, g, bs='re', {option})"), &ds);
        let (key, _) = option.split_once('=').expect("key=value");
        assert!(error.contains(key) && error.contains("bs='fs'"), "{option}: {error}");
        build_formula(&format!("y ~ s(x, g, bs='fs', {option})"), &ds);
    }
    let typo = formula_error("y ~ s(x, g, bs='re', kk=9)", &ds);
    assert!(typo.contains("does not accept option `kk`"), "{typo}");
}

/// #1457: `s(x, by=g)` brings the level offsets of `g` along, unless `+ g` already has them.
#[test]
fn factor_by_smooth_plus_bare_categorical_does_not_duplicate_factor_block() {
    for formula in ["y ~ s(x, by=g, k=10)", "y ~ s(x, by=g, k=10) + g"] {
        let effects = build_formula(formula, &factor_dataset_l3()).random_effect_terms;
        assert_eq!(effects.iter().filter(|term| term.name == "g").count(), 1, "{formula}");
    }
}

/// #2293: each level of `by=g` is a term of its own, whose penalties know their null space in
/// the term's columns.
#[test]
fn factor_by_penalties_carry_full_expanded_null_geometry_2293() {
    let ds = factor_dataset_l3();
    // Leave the marginal null space unshrunk, so that every penalty has one.
    let terms = build_formula("y ~ s(x, by=g, k=8, double_penalty=false)", &ds);
    assert_eq!(terms.smooth_terms.len(), 3, "one smooth per factor level");
    for term in &terms.smooth_terms {
        let level = matches!(
            &term.basis,
            SmoothBasisSpec::ByVariable { by: ByVariableSpec::Level { .. }, .. }
        );
        assert!(level, "{:?}", term.basis);
        let mut workspace = crate::basis::BasisWorkspace::new();
        let built =
            crate::smooth::build_single_local_smooth_term(ds.values.view(), term, &mut workspace)
                .expect("build level-gated factor-by smooth");
        for (idx, penalty) in built.active_penalties.iter().enumerate() {
            let analysis = crate::basis::analyze_penalty_block(&penalty.matrix).expect("PSD block");
            assert_eq!(analysis.rank + penalty.nullity, built.dim, "penalty {idx}");
            assert_eq!(analysis.nullity, penalty.nullity, "penalty {idx}");
            assert_eq!(penalty.info.effective_rank, analysis.rank);
        }
    }
}

/// One `k` for each margin, or one for all of them, but never more than a margin has values: two
/// values carry a linear basis of two functions, whatever the other margin asks for. Thin-plate
/// margins make a tensor product too, not an isotropic surface (#1082).
#[test]
fn a_tensor_margin_has_the_size_it_asks_for_and_its_data_hold() {
    let rows = (0..40).map(|i| {
        let (x, z) = (i as f64 / 39.0, ((i * 7) % 40) as f64 / 39.0);
        vec![0.0, x, z, (i % 2) as f64]
    });
    let ds = continuous_dataset(&["y", "x", "z", "b"], rows.collect());
    for (term, sizes) in [
        ("te(x, z, k=[5, 6])", [5, 6]),
        ("te(x, z, periodic=[0], period=[2*pi, None], origin=[0, None], k=[9, 5])", [9, 5]),
        ("te(x, z, bs=c('tps','tps'), k=c(5,5))", [5, 5]),
        ("te(x, b, k=[5, 2])", [5, 2]),
        ("te(x, b, k=5)", [5, 2]),
    ] {
        assert_eq!(tensor_margin_basis_sizes(&ds, &format!("y ~ {term}")), sizes, "{term}");
    }
    let terms = build_formula("y ~ te(x, b, k=[5, 2])", &ds);
    let margins = &tensor_spec(&terms, 0).marginalspecs;
    assert_eq!((margins[0].degree, margins[1].degree, margins[1].penalty_order), (3, 1, 1));
    let terms = build_formula("y ~ te(x, z, bs=c('tps','tps'))", &ds);
    assert_eq!(tensor_spec(&terms, 0).marginalspecs.len(), 2);
}

/// Twelve rows and five smooths: a size somebody asked for is neither cut nor raised. Three
/// centers are the fewest that a one-dimensional Duchon smooth can have.
#[test]
fn explicit_basis_sizes_are_kept_on_few_rows() {
    let rows = (0..12).map(|i| {
        let x = i as f64 / 11.0;
        vec![0.0, x, x * x, x + 0.1, 1.0 - x, (2.0 * x).sin()]
    });
    let ds = continuous_dataset(&["y", "x1", "x2", "x3", "x4", "x5"], rows.collect());
    let others = "s(x2) + s(x3) + s(x4) + s(x5)";
    let terms = build_formula(&format!("y ~ s(x1, k=10) + {others}"), &ds);
    assert_eq!(basis_size(bspline_spec(&terms, 0)), 10);
    let terms = build_formula(&format!("y ~ duchon(x1, centers=3) + {others}"), &ds);
    let centers = &duchon_spec(&terms, 0).center_strategy;
    assert!(matches!(centers, CenterStrategy::UniformGrid { points_per_dim: 3 }), "{centers:?}");
}

/// Replicated rows sharpen a surface at its occupied locations, so the default may grow with
/// them, but never past the number of those locations.
#[test]
fn inferred_tensor_basis_cap_uses_coordinate_support_not_duplicate_rows() {
    let size = |(columns, rows): (usize, usize), copies: usize| {
        let cells = (0..copies * columns * rows)
            .map(|i| vec![0.0, (i % columns) as f64, ((i / columns) % rows) as f64]);
        let ds = continuous_dataset(&["y", "theta", "h"], cells.collect());
        tensor_margin_basis_sizes(&ds, "y ~ te(theta, h)").iter().product::<usize>()
    };
    let (once, often) = (size((50, 16), 1), size((50, 16), 12));
    assert!(once <= often && often <= 800, "{once} functions, then {often}");
    let covering = (1..)
        .find(|&copies| default_num_centers(30 * copies, 2) >= 30)
        .expect("the default budget grows without bound in n");
    assert!(size((6, 5), covering / 2) <= 30);
    assert_eq!((size((6, 5), covering), size((6, 5), 10 * covering)), (30, 30));
}

/// gam#813: the default margins of a three-dimensional tensor get smaller, so that their product
/// does not explode. It was 7³ at small n and 20³ at large n, and each step of REML costs its cube.
#[test]
fn inferred_three_dim_tensor_basis_stays_bounded_for_reml_selection() {
    for n in [60, 2000] {
        let rows = (0..n).map(|i| {
            let f = i as f64 / n as f64;
            vec![0.0, f, (2.0 * f).cos(), (3.0 * f) % 1.0]
        });
        let ds = continuous_dataset(&["y", "x1", "x2", "x3"], rows.collect());
        let sizes = tensor_margin_basis_sizes(&ds, "y ~ te(x1, x2, x3)");
        assert!(sizes.iter().product::<usize>() <= 216, "n={n}: {sizes:?}");
    }
}

/// #1867, #2297: a smooth with an anchored end has a fixed level, so it is not centred as well.
#[test]
fn an_anchored_smooth_is_not_centred() {
    for (options, centred) in [
        ("", true),
        (", bc_left=anchored, anchor_left=0", false),
        (", bc_left=anchored, bc_right=anchored", false),
    ] {
        let terms = build_formula(&format!("y ~ s(x, k=10{options})"), &line(32));
        let policy = &bspline_spec(&terms, 0).identifiability;
        let sums_to_zero = matches!(policy, BSplineIdentifiability::WeightedSumToZero { .. });
        assert_eq!(sums_to_zero, centred, "{options}: {policy:?}");
    }
}

/// An anchored end sets the level of every curve of a factor `by=`, so neither an intercept
/// nor the factor's main effect may float them. The coefficient of a numeric `by=` is pinned
/// itself: `f(x)·z` says nothing about the response at `z = 0`, and the intercept stays.
#[test]
fn a_by_variable_decides_whether_an_anchored_end_sets_the_level() {
    let data = prediction_design_dataset(160);
    for (formula, intercept, main_effects) in [
        ("y ~ s(x, bc_left=anchored)", false, 0),
        ("y ~ s(x, by=z, bc_left=anchored)", true, 0),
        ("y ~ s(x, by=g, bc_left=anchored)", false, 0),
        ("y ~ s(x, by=g, bc_left=anchored) + g", false, 1),
        ("y ~ 0 + s(x, by=g, bc_left=anchored)", false, 0),
        ("y ~ s(x, by=g)", true, 1),
        ("y ~ 0 + s(x, by=g)", true, 1),
        ("y ~ 0 + s(x, by=g) + group(g)", false, 1),
    ] {
        let spec = build_formula(formula, &data);
        let level = crate::smooth::term_collection_has_global_intercept(&spec);
        assert_eq!(level, intercept, "`{formula}`: the intercept");
        assert_eq!(spec.random_effect_terms.len(), main_effects, "`{formula}`: main effects");
    }
}

/// The number of coefficients of the last factor or interaction, on a design that builds.
fn coefficients_of_last_factor(terms: &TermCollectionSpec, ds: &Dataset) -> usize {
    let design = crate::smooth::build_term_collection_design(ds.values.view(), terms)
        .expect("the design builds");
    design.random_effect_ranges.last().expect("a factor").1.len()
}

/// The slopes of `x:g:h` are deviations from what the other terms describe of them: `x` their
/// average, `x:g` the average of every level of `g`. The effects of `g` and `h` are no slopes.
#[test]
fn a_three_way_interaction_leaves_its_parents_their_part() {
    let rows = (0..48)
        .map(|i| vec![i as f64 / 47.0, (i % 3) as f64, (i % 2) as f64, (i as f64).sin()]);
    let ds = mixed_dataset(
        &[("x", &[]), ("g", &["g0", "g1", "g2"]), ("h", &["h0", "h1"]), ("y", &[])],
        rows.collect(),
    );
    for (formula, coefficients) in [
        ("y ~ g + h + x:g:h", 6),
        ("y ~ x + g + h + x:g:h", 5),
        ("y ~ x + g + h + x:h + x:g:h", 4),
        ("y ~ x + g + h + x:g + x:g:h", 3),
        ("y ~ x + g + h + x:g + x:h + x:g:h", 2),
    ] {
        assert_eq!(coefficients_of_last_factor(&build_formula(formula, &ds), &ds), coefficients, "{formula}");
    }
}

/// One ridge finds out how much the levels differ, so it cannot be turned off. A product of
/// numeric columns has a single coefficient, and may do without.
#[test]
fn an_interaction_with_a_factor_keeps_its_ridge() {
    let ds = continuous_x_factor_dataset(60, 3);
    let refusal = try_build_formula("y ~ linear(x:g, double_penalty=false)", &ds).expect_err("a factor");
    assert!(refusal.to_string().contains("only for a product of numeric columns"), "{refusal}");
}

/// Data rarely hold every combination of two factors, and a control group has dose 0. Such a
/// cell used to get a column of zeros, and the whole fit was refused for it.
#[test]
fn a_cell_the_data_say_nothing_about_has_no_effect() {
    // `without` is the combination of `g` and `h` that never occurs.
    let data = |without: (usize, usize)| {
        let rows = (0..60)
            .map(|i| (i, i % 3, (i / 3) % 2))
            .filter(|&(_, g, h)| (g, h) != without)
            .map(|(i, g, h)| vec![(g * (1 + i % 5)) as f64, g as f64, h as f64, (i as f64).sin()]);
        mixed_dataset(
            &[("dose", &[]), ("g", &["control", "low", "high"]), ("h", &["f", "m"]), ("y", &[])],
            rows.collect(),
        )
    };
    for (formula, without, wanted, silent) in [
        ("y ~ g*h", (2, 1), 1, "`high:m`"),
        ("y ~ g:h", (2, 1), 5, "`high:m`"),
        ("y ~ g:h", (0, 0), 5, "`control:f`"),
        ("y ~ g + dose:g", (2, 1), 2, "`control`"),
        ("y ~ g + dose + dose:g", (2, 1), 1, "`control`"),
    ] {
        let ds = data(without);
        let parsed = parse_formula(formula).expect("parse");
        let mut notes = crate::fit_notes::FitNotes::default();
        let terms = build_termspec(&parsed.terms, &ds, &ds.column_map(), &mut notes)
            .unwrap_or_else(|error| panic!("`{formula}`: {error}"));
        assert_eq!(coefficients_of_last_factor(&terms, &ds), wanted, "`{formula}` without {without:?}");
        assert!(
            notes.advisories.iter().any(|note| note.contains(silent)),
            "`{formula}` names what it left out: {notes:?}"
        );
    }
    let whole = parse_formula("y ~ g*h").expect("parse");
    let complete = data((9, 9));
    let mut notes = crate::fit_notes::FitNotes::default();
    build_termspec(&whole.terms, &complete, &complete.column_map(), &mut notes).expect("build");
    assert!(notes.advisories.is_empty(), "every combination occurs: {notes:?}");
    let mut zero = data((2, 1));
    zero.headers[3] = "zero".into();
    zero.schema.columns[3].name = "zero".into();
    zero.values.column_mut(3).fill(0.0);
    let error = try_build_formula("y ~ dose:zero", &zero).expect_err("a product that is zero everywhere has no effect to fit");
    assert!(error.to_string().contains("is zero in every row"), "{error}");
}

/// gam#1159: without main effects `f:g` is one mean for each combination, as `g` is one for each
/// level. Coding both factors against a reference level left 2 of the 6 columns.
#[test]
fn a_cross_of_factors_alone_has_a_mean_for_every_cell() {
    let ds = mixed_dataset(
        &[("y", &[]), ("f", &["f0", "f1", "f2"]), ("g", &["g0", "g1"])],
        (0..30).map(|i| vec![0.0, (i % 3) as f64, (i % 2) as f64]).collect(),
    );
    let terms = build_formula("y ~ f:g", &ds);
    let block = crate::smooth::build_random_effect_block(ds.values.view(), &terms.random_effect_terms[0])
        .expect("the cells");
    assert_eq!(block.width, 6);
    for (row, cell) in block.cell_of_row.iter().enumerate() {
        assert_eq!(*cell, Some((row % 3) * 2 + row % 2), "row {row}");
    }
}

/// #1561: each level of a factor `by=` has only its own rows, so the default number of centers
/// follows the smallest level. Sized from all rows, a level had half as many centers as rows.
#[test]
fn by_level_thin_plate_sizes_default_centers_from_the_smallest_level() {
    let centers = |ds: &Dataset, term: &str| {
        let mut basis = &build_formula(&format!("y ~ {term}"), ds).smooth_terms[0].basis;
        if let SmoothBasisSpec::ByVariable { inner, .. } = basis {
            basis = inner;
        }
        match basis {
            SmoothBasisSpec::ThinPlate { spec, .. } => spec.center_strategy.planned_num_centers(1),
            other => panic!("expected a thin-plate smooth, got {other:?}"),
        }
    };
    let ds = two_group_factor_dataset((60, 60), (180, 180));
    let (each, pooled) = (centers(&ds, "s(x, by=g, bs=tps)"), centers(&ds, "s(x, bs=tps)"));
    assert!(each < pooled, "{each} for a level, {pooled} for all rows");
    assert_eq!(each, centers(&line(60), "s(x, bs=tps)"));
}

/// #3179: a one-dimensional radial smooth starts no smaller than `s(x)` does on the same rows
/// (#1867). With a factor `by=` those are the rows of the smallest level.
#[test]
fn by_level_radial_univariate_floor_sizes_from_the_smallest_level_3179() {
    let (few, many) = (30, 30_000);
    let ds = two_group_factor_dataset((few, few), (many, many));
    let start = |data: &Dataset, formula: &str| {
        let spec = build_formula(formula, data);
        crate::smooth::starting_resolution(&spec.smooth_terms[0].basis, data.values.view(), None)
    };
    let floor = |rows| pilot_univariate_spline_basis_dim(ds.values.column(1), rows);
    assert!(floor(few + many) > floor(few), "the data tell the two floors apart");
    let by_level = start(&ds, "y ~ s(x, by=g, bs=duchon)");
    assert!(by_level.is_some(), "a default duchon(x) has a size of its own");
    assert_eq!(by_level, start(&line(few), "y ~ s(x, bs=duchon)"));
}

/// A `by=` smooth is sized from the rows it is fitted on: those of its level, or those
/// where the variable is not zero. The levels of one factor are one smooth.
#[test]
fn a_by_smooth_is_sized_from_its_own_rows() {
    use crate::smooth::{
        AdaptiveResolution, adaptive_resolution_support, levels_of_one_smooth, starting_resolution,
    };
    let n = 900;
    let rows = (0..n).map(|i| {
        let x = i as f64 / n as f64;
        vec![x.sin(), x, f64::from(u8::from(i % 3 == 0)), f64::from(u8::from(i % 9 != 0))]
    });
    let columns: [(&str, &[&str]); 4] = [("y", &[]), ("x", &[]), ("g", &["a", "b"]), ("z", &[])];
    let ds = mixed_dataset(&columns, rows.collect());
    let spec = build_formula("y ~ s(x, by=g) + s(x, by=z) + s(x)", &ds);
    let bases: Vec<_> = spec.smooth_terms.iter().map(|term| &term.basis).collect();
    assert_eq!(bases.len(), 4);
    // Two free functions and the cube root of the rows, at most 7 knots.
    for (basis, (rows, knots)) in bases.iter().zip([(600, 7), (300, 5), (800, 7), (900, 7)]) {
        assert_eq!(
            starting_resolution(basis, ds.values.view(), None),
            Some(AdaptiveResolution::InternalKnots(knots)),
            "{rows} rows"
        );
        assert_eq!(
            adaptive_resolution_support(basis, ds.values.view()),
            Some(AdaptiveResolution::InternalKnots(rows - DEFAULT_BSPLINE_DEGREE - 1))
        );
    }
    assert!(levels_of_one_smooth(bases[0], bases[1]));
    assert!(!levels_of_one_smooth(bases[1], bases[2]));
    assert!(!levels_of_one_smooth(bases[2], bases[3]));
}

/// `f(x)·z` contains `c·z`, which no other term has, so `f` is not centred (#4191: a tensor
/// neither). A binary variable is a factor, whose main effect has that part. `ti()` centres each
/// margin by its nature, and an explicit `identifiability=` wins.
#[test]
fn a_continuous_by_smooth_keeps_its_constant_in_the_penalised_block() {
    let rows = (0..60).map(|i| {
        let (x, x2) = (i as f64 / 59.0, ((7 * i) % 60) as f64 / 59.0);
        vec![0.0, x, x2, 0.3 * x - 0.1, f64::from(i % 2)]
    });
    let mut ds = continuous_dataset(&["y", "x", "x2", "z", "b"], rows.collect());
    ds.schema.columns[4].kind = ColumnKindTag::Binary;
    ds.column_kinds[4] = ColumnKindTag::Binary;
    for (terms, expected) in [
        ("s(x, by=z)", "None"),
        ("s(x, by=z, identifiability=sum_tozero)", "WeightedSumToZero"),
        ("s(x, by=b) + b", "WeightedSumToZero"),
        ("te(x, x2, by=z)", "None"),
        ("ti(x, x2, by=z)", "MarginalSumToZero"),
        ("te(x, x2, by=z, identifiability=sum_tozero)", "SumToZero"),
        ("te(x, x2, by=b) + b", "SumToZero"),
    ] {
        let spec = build_formula(&format!("y ~ {terms}"), &ds);
        let SmoothBasisSpec::ByVariable { inner, .. } = &spec.smooth_terms[0].basis else {
            panic!("{terms}: expected a by-smooth");
        };
        let policy = match inner.as_ref() {
            SmoothBasisSpec::BSpline1D { spec, .. } => format!("{:?}", spec.identifiability),
            SmoothBasisSpec::TensorBSpline { spec, .. } => format!("{:?}", spec.identifiability),
            other => panic!("{terms}: {other:?}"),
        };
        assert!(policy.starts_with(expected), "{terms}: {policy}");
    }
}

/// #3331: the pilot has the two null directions of its penalty and `⌈n^{1/3}⌉` penalized ones,
/// without a ceiling.
#[test]
fn pilot_internal_knots_follow_the_resolution_rate_not_a_fixed_cap() {
    for (n, dim) in [(100, 7), (1_000, 12), (10_000, 24), (100_000, 49), (500_000_000, 796)] {
        let knots = pilot_internal_knots(n, DEFAULT_BSPLINE_DEGREE, DEFAULT_PENALTY_ORDER);
        assert_eq!(knots + DEFAULT_BSPLINE_DEGREE + 1, dim, "n={n}");
    }
}

/// The default `s(x)` has no more functions than its covariate has values. A binary one once got
/// eight cubics, six of them held by the penalty alone. An explicit `k=` is kept.
#[test]
fn default_bspline_basis_dimension_is_capped_by_unique_covariate_values() {
    for (options, values, size, degree) in [
        ("", 2, 2, 1),
        ("", 3, 3, 2),
        ("", 4, 4, 3),
        ("", 5, 5, 3),
        ("", 16, 8, 3),
        (", k=8", 3, 8, 3),
    ] {
        let rows = (0..60).map(|i| vec![0.0, (i % values) as f64]);
        let ds = continuous_dataset(&["y", "x"], rows.collect());
        let terms = build_formula(&format!("y ~ s(x{options})"), &ds);
        let spec = bspline_spec(&terms, 0);
        assert_eq!((basis_size(spec), spec.degree), (size, degree), "s(x{options}), {values} values");
        assert!(spec.penalty_order <= spec.degree);
    }
}

/// #1425, #2469: the null directions that a design declares for a penalty and the rank of the root
/// the fit takes of it make up the block, for every kind of smooth. The root never has more
/// directions than the spectrum resolves. It has fewer where a builder declares a null direction
/// that its conditioning left resolvable (the harmonics of a cyclic smooth, gam#1561).
#[test]
fn canonical_penalty_partition_agrees_with_declared_nullity_across_families_2469() {
    let ds = square(240);
    for formula in [
        "y ~ s(x, bs=ps)",
        "y ~ s(x, bs=ps, k=40)",
        "y ~ s(x, bs=ps, double_penalty=false)",
        "y ~ s(x, bs=cr)",
        "y ~ s(x, bs=cyclic)",
        "y ~ s(x, bs=tps)",
        "y ~ s(x, z, bs=tps)",
        "y ~ s(x, bs=duchon)",
        "y ~ s(x, z, bs=duchon)",
        "y ~ s(x, bs=matern)",
        "y ~ s(x, z, bs=matern)",
        "y ~ te(x, z)",
    ] {
        let spec = build_formula(formula, &ds);
        let design = crate::smooth::build_term_collection_design(ds.values.view(), &spec)
            .unwrap_or_else(|error| panic!("{formula}: {error}"));
        assert!(!design.penalties.is_empty(), "{formula}");
        let declared = design.penalties.iter().zip(&design.nullspace_dims);
        for (idx, (penalty, &nullity)) in declared.enumerate() {
            let analysis =
                crate::basis::analyze_penalty_block(&penalty.local).expect("penalty spectrum");
            let root = crate::construction::canonicalize_penalty_spec_declared(
                &crate::PenaltySpec::from_blockwise_ref(penalty),
                design.design.ncols(),
                idx,
                nullity,
                formula,
            )
            .expect("canonical penalty");
            let rank = root.map_or(0, |root| root.rank());
            assert_eq!(rank + nullity, penalty.local.nrows(), "{formula}, block {idx}");
            assert!(rank <= analysis.rank, "{formula}, block {idx}: {rank} of {}", analysis.rank);
        }
    }
}

/// #2469: a covariate with no spread supports no smooth, so `col_minmax` refuses
/// it instead of boxing it to `(min, min + 1e-6)`, and a covariate whose spread is
/// real but below `1e-12` keeps its exact range instead of the same box.
#[test]
fn col_minmax_refuses_a_constant_column_and_keeps_a_tiny_real_range_2469() {
    assert!(
        col_minmax(array![2.5, 2.5, 2.5].view()).is_err(),
        "a constant column has no knot range"
    );
    let tiny = array![1.0, 1.0 + 4.0e-13, 1.0 + 2.0e-13];
    assert_eq!(col_minmax(tiny.view()), Ok((1.0, 1.0 + 4.0e-13)));
}

/// #2469: how many directions a penalty has is decided in one place, the spectrum's rounding band.
/// - Every smooth reports that rank, less the null directions it declares on top (a cyclic
///   harmonic, the `√ε` ridge of a Duchon smooth). The measured null space lies in the declared.
/// - The mass factor of a Matérn smooth resolves every mode at a short and at a long range; the
///   Gram of the factor has lost some at a long one.
/// - An eigenvalue below the retired cutoff `dim·1e-10·λmax` is kept.
#[test]
fn partition_owner_keeps_todays_ranks_where_they_are_correct_and_resolves_the_rest_2469() {
    use gam_linalg::roundoff::{factor_rank_partition, resolved_eigenvalue_count};
    use gam_linalg::utils::inf_norm;
    let rows = (0..240).map(|i| {
        let at = |step: usize| ((i * step) % 240) as f64 / 239.0;
        vec![0.0, at(1), at(37), at(53)]
    });
    let spatial = continuous_dataset(&["y", "x", "z", "w"], rows.collect());
    let factor = continuous_x_factor_dataset(180, 4);
    let cases = [
        (&spatial, "y ~ s(x, bs=ps, k=40)"),
        (&spatial, "y ~ s(x, bs=cr, k=30)"),
        (&spatial, "y ~ s(x, bs=cyclic, k=30)"),
        (&spatial, "y ~ s(x, z, w, bs=tps)"),
        (&spatial, "y ~ duchon(x)"),
        (&spatial, "y ~ duchon(x, z)"),
        (&spatial, "y ~ s(x, bs=matern, nu=3/2)"),
        (&spatial, "y ~ te(x, z, w, k=5)"),
        (&factor, "y ~ s(x, g, bs=fs, k=8)"),
        (&factor, "y ~ s(x, by=g, k=10)"),
    ];
    for (ds, formula) in cases {
        let spec = build_formula(formula, ds);
        let design = crate::smooth::build_term_collection_design(ds.values.view(), &spec)
            .unwrap_or_else(|error| panic!("{formula}: {error}"));
        for penalty in design.smooth.terms.iter().flat_map(|term| &term.active_penalties) {
            let analysis =
                crate::basis::analyze_penalty_block(&penalty.matrix).expect("penalty spectrum");
            let resolved = resolved_eigenvalue_count(&analysis.eigenvalues.to_vec(), 0.0);
            let mut removed = 0;
            if let Some(frame) = &penalty.info.structural_null_frame {
                removed = (frame.ncols() + resolved).saturating_sub(frame.nrows());
                assert!(penalty.nullity <= frame.ncols(), "{formula}: {}", penalty.nullity);
                // Davis–Kahan: a computed null eigenvector tilts by at most `p·ε·λmax / gap`,
                // and the gap is at least the rank cutoff.
                let null: Vec<usize> = (0..frame.nrows())
                    .filter(|&mode| analysis.eigenvalues[mode].abs() <= analysis.rank_tol)
                    .collect();
                let null = analysis.eigenvectors.select(ndarray::Axis(1), &null);
                let outside = &null - &frame.dot(&frame.t().dot(&null));
                let leak = inf_norm(outside.iter().copied());
                let largest = inf_norm(analysis.eigenvalues.iter().copied());
                let tilt = frame.nrows() as f64 * f64::EPSILON * largest / analysis.rank_tol;
                assert!(leak <= tilt, "{formula}: {leak:.3e} outside the declared frame");
            }
            let source = &penalty.info.source;
            assert_eq!(resolved - removed, penalty.info.effective_rank, "{formula} {source:?}");
        }
    }

    let side = 7;
    let dim = side * side;
    let centers = Array2::from_shape_fn((dim, 2), |(row, axis)| {
        [row / side, row % side][axis] as f64 / (side - 1) as f64
    });
    for (length_scale, gram_resolves_all) in [(0.25, true), (5.0, false)] {
        let ops = crate::basis::build_matern_collocation_operator_matrices(
            centers.view(),
            None,
            length_scale,
            crate::basis::MaternNu::FiveHalves,
            false,
            None,
            None,
        )
        .expect("collocation operators");
        let partition = factor_rank_partition(&ops.d0, 0.0).expect("mass factor partition");
        assert_eq!(
            partition.rank, dim,
            "ℓ={length_scale}: the collocation factor resolves every mass mode"
        );
        let filtered = crate::smooth::matern_operator_penalty_triplet_at_length_scale(
            centers.view(),
            None,
            None,
            crate::basis::MaternNu::FiveHalves,
            false,
            None,
            length_scale,
        )
        .expect("Matérn operator triplet");
        let mass = filtered
            .active
            .iter()
            .find(|penalty| matches!(penalty.info.source, PenaltySource::OperatorMass))
            .expect("mass block");
        let rank = mass.info.effective_rank;
        assert_eq!(rank == dim, gram_resolves_all, "ℓ={length_scale}: rank {rank} of {dim}");
    }

    let angle = 0.4_f64;
    let (cos, sin) = (angle.cos(), angle.sin());
    let rotation = array![
        [cos, -sin, 0.0, 0.0],
        [sin, cos, 0.0, 0.0],
        [0.0, 0.0, cos, -sin],
        [0.0, 0.0, sin, cos]
    ];
    let spectrum = Array2::from_diag(&array![1.0, 3.0e-4, 9.0e-7, 3.9e-10]);
    let straddle = rotation.dot(&spectrum).dot(&rotation.t());
    let analysis = crate::basis::analyze_penalty_block(&straddle).expect("straddle spectrum");
    assert_eq!(resolved_eigenvalue_count(&analysis.eigenvalues.to_vec(), 0.0), 4);
    let factored =
        crate::basis::ConstructiveQuadratic::try_from_dense_psd(straddle, "straddle Gram")
            .expect("PSD straddle Gram");
    assert_eq!(factored.factor().nrows(), 4);
}

/// At a kernel range far below the centre spacing the squares of the tension Gram's entries are
/// below the smallest positive number. The fit gets the block at Frobenius norm one there too.
#[test]
fn a_short_range_matern_tension_penalty_has_unit_norm() {
    let centers = array![[0.0], [0.15], [0.4], [0.5505], [0.8], [1.0]];
    for scaled_spacing in [100.0, 210.0, 250.0, 300.0, 350.0, 400.0] {
        let filtered = crate::smooth::matern_operator_penalty_triplet_at_length_scale(
            centers.view(),
            None,
            None,
            crate::basis::MaternNu::FiveHalves,
            false,
            None,
            5.0_f64.sqrt() * 0.15 / scaled_spacing,
        )
        .expect("Matérn operator triplet");
        let tension = filtered
            .active
            .iter()
            .find(|penalty| matches!(penalty.info.source, PenaltySource::OperatorTension))
            .expect("tension block");
        let norm = tension.matrix.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-12,
            "κr = {scaled_spacing}: the tension block has Frobenius norm {norm:e}"
        );
    }
}

/// The error a formula produces anywhere between parsing and the term spec.
fn formula_error(formula: &str, ds: &Dataset) -> String {
    let parsed = match parse_formula(formula) {
        Ok(parsed) => parsed,
        Err(err) => return err.to_string(),
    };
    match build_termspec(&parsed.terms, ds, &ds.column_map(), &mut Vec::new()) {
        Ok(spec) => panic!("`{formula}` must be rejected, but built {spec:?}"),
        Err(err) => err.to_string(),
    }
}

fn build_formula(formula: &str, ds: &Dataset) -> TermCollectionSpec {
    let parsed = parse_formula(formula).unwrap_or_else(|err| panic!("parse `{formula}`: {err}"));
    build_termspec(&parsed.terms, ds, &ds.column_map(), &mut Vec::new())
        .unwrap_or_else(|err| panic!("build `{formula}`: {err}"))
}

fn bspline_spec(spec: &TermCollectionSpec, idx: usize) -> &BSplineBasisSpec {
    match &spec.smooth_terms[idx].basis {
        SmoothBasisSpec::BSpline1D { spec, .. } => spec,
        other => panic!("expected a 1-D B-spline smooth, got {other:?}"),
    }
}

/// Every numeric smooth option is read strictly: a value that is not what the
/// option means is an error naming the term and the option, never a silently
/// substituted default (the old readers turned `degree=cubic` into the cubic
/// default and `penalty_order=two` into the second-order default).
#[test]
fn malformed_smooth_options_are_errors_that_name_the_term_and_option() {
    let ds = square(40);
    for (term, option) in [
        ("s(x, degree=cubic)", "degree"),
        ("s(x, degree=3.0)", "degree"),
        ("s(x, degree=all)", "degree"),
        ("s(x, degree=-1)", "degree"),
        ("s(x, penalty_order=two)", "penalty_order"),
        ("s(x, penalty_order=-1)", "penalty_order"),
        ("s(x, penalty_order=[1,2])", "penalty_order"),
        ("s(x, penalty_order=all)", "penalty_order"),
        ("s(x, k=ten)", "k"),
        ("s(x, double_penalty=maybe)", "double_penalty"),
    ] {
        let err = formula_error(&format!("y ~ {term}"), &ds);
        assert!(
            err.contains("in term s(x"),
            "`{term}`: the error must name the term, got: {err}"
        );
        assert!(
            err.contains(option),
            "`{term}`: the error must name `{option}`, got: {err}"
        );
    }
}

/// A B-spline's roughness penalty is the integrated squared `m`-th derivative, defined only for
/// `1 <= m <= degree`. An order outside that range was once clamped without a word. The error
/// names what lowered the degree: a small `k`, or a covariate with few values.
#[test]
fn penalty_order_outside_one_to_degree_is_an_error_not_a_clamp() {
    let ds = square(40);
    let rows = (0..30).map(|i| vec![0.0, (i % 3) as f64]);
    let three_valued = continuous_dataset(&["y", "x"], rows.collect());
    for (data, term, expected) in [
        (&ds, "s(x, degree=0)", vec!["degree=0", "piecewise-constant"]),
        (&ds, "s(x, penalty_order=0)", vec!["penalty_order=0"]),
        (&ds, "s(x, penalty_order=4)", vec!["in term s(x", "penalty_order=4 exceeds the spline degree 3"]),
        (&ds, "s(x, degree=1, penalty_order=2)", vec!["penalty_order=2 exceeds the spline degree 1"]),
        (&ds, "s(x, k=3, penalty_order=3)", vec!["degree=3 was reduced to 2", "k=3"]),
        (
            &three_valued,
            "s(x, penalty_order=3)",
            vec!["penalty_order=3 exceeds the spline degree 2", "only 3 unique values"],
        ),
        (&ds, "te(x, z, penalty_order=[2, 4])", vec!["tensor margin 1", "penalty_order=4"]),
        (&ds, "cyclic(x, penalty_order=5)", vec!["penalty_order=5"]),
    ] {
        let error = formula_error(&format!("y ~ {term}"), data);
        assert!(expected.iter().all(|part| error.contains(part)), "{term}: {error}");
    }
    for (data, term, order) in [
        (&three_valued, "s(x)", (2, 2)),
        (&ds, "s(x, penalty_order=3)", (3, 3)),
        (&ds, "s(x, degree=1)", (1, 1)),
    ] {
        let terms = build_formula(&format!("y ~ {term}"), data);
        let spec = bspline_spec(&terms, 0);
        assert_eq!((spec.degree, spec.penalty_order), order, "{term}");
    }
}

fn two_factor_dataset() -> Dataset {
    mixed_dataset(
        &[("y", &[]), ("x", &[]), ("f", &["f0", "f1", "f2"]), ("g", &["g0", "g1"])],
        (0..36)
            .map(|i| {
                let (x, f, g) = (i as f64 / 35.0, (i % 3) as f64, ((i / 3) % 2) as f64);
                vec![2.0 + x + f - g, x, f, g]
            })
            .collect(),
    )
}

/// The unpenalized part of a built design: the span of `X N`, with `N` the
/// joint null space of every penalty. Returns its rank and the distance of the
/// constant function from it. Rank one at zero distance is the default the
/// intercept rule promises: the constant is the one direction no penalty
/// shrinks, so a shift of `y` is absorbed at no cost while every other effect
/// can still be shrunk to zero.
fn unpenalized_span(ds: &Dataset, spec: &TermCollectionSpec) -> (usize, f64) {
    use gam_linalg::faer_ndarray::FaerEigh;
    let design = crate::smooth::build_term_collection_design(ds.values.view(), spec)
        .expect("design builds");
    let x = design.design.to_dense();
    let p = x.ncols();
    let mut penalty_sum = Array2::<f64>::zeros((p, p));
    for penalty in &design.penalties {
        let scale = penalty.local.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if scale > 0.0 {
            let range = penalty.col_range.clone();
            let mut block = penalty_sum.slice_mut(ndarray::s![range.clone(), range]);
            block.scaled_add(1.0 / scale, &penalty.local);
        }
    }
    let (s_evals, s_evecs) = FaerEigh::eigh(&penalty_sum, faer::Side::Lower).expect("penalty eigh");
    let s_max = s_evals.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    let null_cols = (0..p)
        .filter(|&j| s_evals[j].abs() <= 1e-10 * s_max)
        .collect::<Vec<_>>();
    let null_basis = s_evecs.select(ndarray::Axis(1), &null_cols);
    let unpenalized = x.dot(&null_basis);
    let ones = Array1::<f64>::ones(x.nrows());
    let normal = unpenalized.t().dot(&unpenalized);
    let (evals, evecs) = FaerEigh::eigh(&normal, faer::Side::Lower).expect("normal eigh");
    let cutoff = evals.iter().fold(0.0_f64, |m, v| m.max(v.abs())) * 1e-10;
    let rank = evals.iter().filter(|e| **e > cutoff).count();
    let projected = evecs.t().dot(&unpenalized.t().dot(&ones));
    let scaled = Array1::from_iter(
        projected
            .iter()
            .zip(evals.iter())
            .map(|(p, e)| if *e > cutoff { p / e } else { 0.0 }),
    );
    let fitted = unpenalized.dot(&evecs.dot(&scaled));
    let residual = (&fitted - &ones).iter().map(|v| v * v).sum::<f64>().sqrt();
    (rank, residual)
}

/// Removing the intercept from a formula in which `spanning` spans the
/// constant keeps it: the spec is exactly the intercept formula's, and the
/// constant is the design's only unpenalized direction.
fn assert_keeps_only_the_constant_free(ds: &Dataset, formula: &str, with_intercept: &str) {
    let spec = build_formula(formula, ds);
    assert_eq!(spec.level, ModelLevel::Intercept, "`{formula}` keeps the intercept");
    assert_eq!(
        format!("{spec:?}"),
        format!("{:?}", build_formula(with_intercept, ds)),
        "`{formula}` builds exactly `{with_intercept}`"
    );
    let (rank, residual) = unpenalized_span(ds, &spec);
    assert_eq!(rank, 1, "`{formula}`: only the constant is unpenalized");
    assert!(residual < 1e-8, "`{formula}`: the constant is unpenalized ({residual})");
}

/// `0 + g` (and `- 1`, and every spelling of the fixed factor) spans the
/// constant, so it keeps the intercept and is `g`: the full-level block keeps
/// its ridge, which beside the free intercept shrinks only the level
/// contrasts.
#[test]
fn no_intercept_factor_keeps_its_ridge_and_frees_only_the_constant() {
    let ds = two_factor_dataset();
    for formula in ["y ~ 0 + f", "y ~ f - 1", "y ~ 0 + factor(f)"] {
        assert_keeps_only_the_constant_free(&ds, formula, "y ~ f");
    }
    assert_keeps_only_the_constant_free(&ds, "y ~ 0 + f + g", "y ~ f + g");
}

/// A genuine random effect never spans the constant: its levels are mean-zero
/// deviations. `0 + group(f) + s(x)` keeps the intercept through the smooth,
/// and with nothing else spanning it the model has no constant at all.
#[test]
fn no_intercept_genuine_random_effect_does_not_span_the_constant() {
    let ds = two_factor_dataset();
    assert_keeps_only_the_constant_free(&ds, "y ~ 0 + group(f) + s(x)", "y ~ group(f) + s(x)");

    let spec = build_formula("y ~ 0 + x + group(f)", &ds);
    assert_eq!(spec.level, ModelLevel::NoIntercept);
    let design = crate::smooth::build_term_collection_design(ds.values.view(), &spec)
        .expect("design builds");
    assert!(design.intercept_range.is_empty(), "no all-ones column without a spanning term");
}

/// The cells of two factors span the constant, as the levels of one do: `0 + f:g` is `f:g`.
#[test]
fn no_intercept_indicator_interaction_keeps_the_cell_ridge() {
    let ds = two_factor_dataset();
    assert_keeps_only_the_constant_free(&ds, "y ~ 0 + f:g", "y ~ f:g");
    assert_keeps_only_the_constant_free(&ds, "y ~ 0 + f + f:g", "y ~ f + f:g");
}

/// A B-spline / tensor smooth spans the constant before its centring removes
/// it, so `0 + s(x)` is `s(x)`: the centred smooth keeps its null-space ridge
/// on the linear slope, and the constant is the intercept's alone.
#[test]
fn no_intercept_smooth_keeps_its_null_space_ridge() {
    let ds = square(40);
    for formula in ["y ~ 0 + s(x)", "y ~ s(x) - 1"] {
        let spec = build_formula(formula, &ds);
        let smooth = bspline_spec(&spec, 0);
        assert!(matches!(
            smooth.identifiability,
            BSplineIdentifiability::WeightedSumToZero { .. }
        ));
        assert!(smooth.double_penalty, "`{formula}`: the slope keeps its null-space ridge");
        assert_keeps_only_the_constant_free(&ds, formula, "y ~ s(x)");
    }
    assert_keeps_only_the_constant_free(&ds, "y ~ 0 + s(x) + s(z)", "y ~ s(x) + s(z)");
    assert_keeps_only_the_constant_free(
        &ds,
        "y ~ 0 + s(z) + s(x, identifiability=none)",
        "y ~ s(z) + s(x, identifiability=none)",
    );
    assert_keeps_only_the_constant_free(&ds, "y ~ 0 + te(x, z)", "y ~ te(x, z)");
}

/// A factor `by=` smooth's main effect is a fixed factor block, so it spans
/// the constant and keeps the intercept.
#[test]
fn no_intercept_factor_by_main_effect_spans_the_constant() {
    let ds = factor_dataset();
    assert_keeps_only_the_constant_free(&ds, "y ~ 0 + s(x, by=g)", "y ~ s(x, by=g)");
}

/// A parametric no-intercept model has no constant anywhere: `0 + x` is the
/// regression through the origin.
#[test]
fn no_intercept_parametric_model_passes_through_the_origin() {
    let ds = square(40);
    let spec = build_formula("y ~ 0 + x", &ds);
    assert_eq!(spec.level, ModelLevel::NoIntercept);
    let design = crate::smooth::build_term_collection_design(ds.values.view(), &spec)
        .expect("design builds");
    let dense = design.design.to_dense();
    assert_eq!(dense.ncols(), 1, "only the slope column remains");
    for (row, value) in dense.column(0).iter().enumerate() {
        assert!((value - ds.values[[row, 1]]).abs() < 1e-12);
    }
}

/// [`square`] with `x` from `lo` to `hi`.
fn square_over(lo: f64, hi: f64) -> Dataset {
    let mut ds = square(40);
    ds.values.column_mut(1).mapv_inplace(|x| lo + (hi - lo) * x);
    ds
}

/// The span of a margin's knot set, whatever its representation.
fn knot_span(spec: &BSplineBasisSpec) -> (f64, f64) {
    match &spec.knotspec {
        BSplineKnotSpec::Generate { data_range, .. } => *data_range,
        BSplineKnotSpec::Provided(knots) | BSplineKnotSpec::NaturalCubicRegression { knots } => {
            (knots[0], knots[knots.len() - 1])
        }
        other => panic!("knot span is not resolved at spec time for {other:?}"),
    }
}

/// `domain=[a, b]` fixes the interval the basis is built on, so two samples of
/// different extent inside it build the same smooth; without it the basis
/// follows each sample's own range.
#[test]
fn domain_fixes_the_bspline_interval_independently_of_the_sample() {
    let wide = square_over(0.0, 1.0);
    let narrow = square_over(0.2, 0.8);
    let formula = "y ~ s(x, k=8, domain=[-0.5, 1.5])";
    let a = build_formula(formula, &wide);
    let b = build_formula(formula, &narrow);
    assert_eq!(knot_span(bspline_spec(&a, 0)), (-0.5, 1.5));
    assert_eq!(
        format!("{:?}", bspline_spec(&a, 0).knotspec),
        format!("{:?}", bspline_spec(&b, 0).knotspec)
    );
    let a_default = build_formula("y ~ s(x, k=8)", &wide);
    let b_default = build_formula("y ~ s(x, k=8)", &narrow);
    assert_ne!(
        knot_span(bspline_spec(&a_default, 0)),
        knot_span(bspline_spec(&b_default, 0))
    );
    // The domain-built smooth assembles into a design like any other.
    let design = crate::smooth::build_term_collection_design(narrow.values.view(), &b)
        .expect("a domain wider than the data builds");
    assert_eq!(design.design.nrows(), narrow.values.nrows());

    // Numeric expressions are bounds too, and explicit interior knots are
    // placed inside the domain rather than the data range.
    let pi_domain = build_formula("y ~ s(x, domain=[0, pi])", &wide);
    assert_eq!(knot_span(bspline_spec(&pi_domain, 0)).1, std::f64::consts::PI);
    let explicit = build_formula("y ~ s(x, knots=[0.5, 1.2], domain=[0, 2])", &wide);
    assert_eq!(knot_span(bspline_spec(&explicit, 0)), (0.0, 2.0));
    // Quantile interior knots come from the data, boundary knots from the domain.
    let quantile = build_formula("y ~ s(x, knot_placement=quantile, domain=[-1, 2])", &wide);
    let BSplineKnotSpec::Provided(knots) = &bspline_spec(&quantile, 0).knotspec else {
        panic!("quantile placement on a domain resolves to an explicit knot vector");
    };
    assert_eq!((knots[0], knots[knots.len() - 1]), (-1.0, 2.0));
    assert!(knots.iter().filter(|&&t| t > -1.0 && t < 2.0).all(|&t| (0.0..=1.0).contains(&t)));
    // A cubic regression spline keeps its quantile value-knots inside and moves
    // its end knots to the domain.
    let cr = build_formula("y ~ s(x, bs=cr, k=6, domain=[-1, 2])", &wide);
    assert_eq!(knot_span(bspline_spec(&cr, 0)), (-1.0, 2.0));
}

/// `knots=[...]` gives the interior value knots of a `cr` smooth, in any order; the data's range or
/// `domain=` gives the outer two. A list fixes the size, so `k=` contradicts it. An option is
/// refused where it is not read: a list on a cyclic grid, `knot_placement=` where no knots are
/// generated, and a degree or a penalty order that `cr` does not have.
#[test]
fn explicit_knots_and_placement_are_honoured_or_refused() {
    let ds = square(40);
    for (options, expected) in [
        ("knots=[0.3, 0.6]", vec![0.0, 0.3, 0.6, 1.0]),
        ("knots=[0.6, 0.3]", vec![0.0, 0.3, 0.6, 1.0]),
        ("knots=[0.3, 0.6], domain=[-1, 2]", vec![-1.0, 0.3, 0.6, 2.0]),
    ] {
        let terms = build_formula(&format!("y ~ s(x, bs=cr, {options})"), &ds);
        let BSplineKnotSpec::NaturalCubicRegression { knots } = &bspline_spec(&terms, 0).knotspec
        else {
            panic!("{options}: expected value knots");
        };
        assert_eq!(knots.to_vec(), expected, "{options}");
        crate::smooth::build_term_collection_design(ds.values.view(), &terms)
            .unwrap_or_else(|error| panic!("{options}: {error}"));
    }
    build_formula("y ~ s(x, bs=cr, degree=3, penalty_order=2)", &ds);
    for (options, expected) in [
        ("bs=cr, k=8, knots=[0.3]", "not both"),
        ("bs=cr, knots=[0.3, 0.3]", "duplicate"),
        ("bs=cr, knots=[0.3, 1.5]", "strictly inside"),
        ("bs=cr, knot_placement=uniform", "does not apply to bs=cr"),
        ("bs=cr, degree=2", "degree=2 does not apply to bs=cr"),
        ("bs=cr, penalty_order=1", "penalty_order=1 does not apply to bs=cr"),
        ("periodic=true, period=1, knots=[0.2, 0.5]", "uniform cyclic grid"),
        ("periodic=true, period=1, knot_placement=quantile", "uniform cyclic grid"),
        ("knots=[0.3, 0.6], knot_placement=quantile", "cannot be combined"),
    ] {
        let error = formula_error(&format!("y ~ s(x, {options})"), &ds);
        assert!(error.contains(expected), "{options}: {error}");
    }
}

/// A tensor smooth takes one domain interval per margin, `none` keeping a
/// margin's data range, for both the default cr margins and B-spline margins.
#[test]
fn domain_applies_per_tensor_margin() {
    let ds = square(40);
    let cr = build_formula("y ~ te(x, z, domain=[[-1, 2], none])", &ds);
    let margins = &tensor_spec(&cr, 0).marginalspecs;
    assert_eq!(knot_span(&margins[0]), (-1.0, 2.0));
    assert_eq!(knot_span(&margins[1]), (0.0, 1.0));
    let ps = build_formula("y ~ te(x, z, bs=[ps, ps], domain=[[-1, 2], [0, 5]])", &ds);
    let margins = &tensor_spec(&ps, 0).marginalspecs;
    assert_eq!(knot_span(&margins[0]), (-1.0, 2.0));
    assert_eq!(knot_span(&margins[1]), (0.0, 5.0));
}

/// One `bs=` on `te()` names the basis of every margin; it never makes the product a curve.
#[test]
fn scalar_bs_on_te_is_broadcast_to_every_margin() {
    let ds = square(40);
    for (term, cr) in
        [("te(x, z, bs=ps)", false), ("te(x, z, bs='cr')", true), ("ti(x, z, bs=cr)", true)]
    {
        let terms = build_formula(&format!("y ~ {term}"), &ds);
        let margins = &tensor_spec(&terms, 0).marginalspecs;
        assert_eq!(margins.len(), 2, "{term}");
        for BSplineBasisSpec { knotspec, .. } in margins {
            let is_cr = matches!(knotspec, BSplineKnotSpec::NaturalCubicRegression { .. });
            assert_eq!(is_cr, cr, "{term}: {knotspec:?}");
        }
    }
    let error = formula_error("y ~ te(x, z, bs=re)", &ds);
    assert!(error.contains("'re' is not a penalized-spline margin"), "{error}");
}

/// Data outside a declared domain, a malformed interval, and a domain on a
/// periodic axis are errors that name the term and the option.
#[test]
fn domain_is_validated_against_the_data_and_its_own_shape() {
    let ds = square(40);
    let gap = formula_error("y ~ s(x, domain=[0, , 1])", &ds);
    assert!(gap.contains("domain=[0, , 1] must be an interval"), "{gap}");
    let outside = formula_error("y ~ s(x, domain=[0.1, 1])", &ds);
    assert!(outside.contains("in term s(x"), "{outside}");
    assert!(outside.contains("domain=[0.1, 1] does not contain the data"), "{outside}");
    assert!(outside.contains("column 'x' spans [0, 1]"), "{outside}");
    for (term, needle) in [
        ("s(x, domain=[0])", "must be an interval [lower, upper]"),
        ("s(x, domain=[0, 1, 2])", "must be an interval [lower, upper]"),
        ("s(x, domain=5)", "must be an interval [lower, upper]"),
        ("s(x, domain=[2, -1])", "must satisfy lower < upper"),
        ("s(x, domain=[low, 1])", "bound 'low' is not a number"),
        ("te(x, z, domain=[0, 1])", "needs one [lower, upper] interval (or none) per margin"),
        ("te(x, z, domain=[[0, 1]])", "needs one [lower, upper] interval (or none) per margin"),
        ("te(x, z, domain=[[0, 1], [0.5, 1]])", "tensor margin 1"),
        ("cyclic(x, period=1, domain=[0, 1])", "does not accept option `domain`"),
        ("s(x, period=1, domain=[0, 1])", "uniform cyclic grid"),
    ] {
        let err = formula_error(&format!("y ~ {term}"), &ds);
        assert!(err.contains("in term"), "`{term}`: {err}");
        assert!(err.contains("domain"), "`{term}`: {err}");
        assert!(err.contains(needle), "`{term}`: expected {needle:?} in {err}");
    }
}

fn prediction_design_dataset(n: usize) -> Dataset {
    let rows = (0..n).map(|i| {
        let at = |step: usize| ((i * step) % n) as f64 / (n - 1) as f64;
        vec![0.0, at(37), at(53), (i % 3) as f64]
    });
    mixed_dataset(&[("y", &[]), ("x", &[]), ("z", &[]), ("g", &["a", "b", "c"])], rows.collect())
}

/// The design of `formula` on `ds`, and the spec a saved model keeps of it.
fn fitted_and_frozen(
    formula: &str,
    ds: &Dataset,
) -> (crate::smooth::TermCollectionDesign, TermCollectionSpec) {
    let spec = build_formula(formula, ds);
    let fitted = crate::smooth::build_term_collection_design(ds.values.view(), &spec)
        .unwrap_or_else(|error| panic!("`{formula}` design: {error}"));
    let frozen = crate::smooth::freeze_term_collection_from_design(&spec, &fitted)
        .unwrap_or_else(|error| panic!("`{formula}` freeze: {error}"));
    (fitted, frozen)
}

fn largest_gap(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    gam_linalg::utils::inf_norm((a - b).iter().copied())
}

/// #3522: without an intercept column (`0 + …`, or an anchored smooth that sets the level) the
/// coefficients start with the linear terms. The saved layout once left a place for it.
#[test]
fn frozen_layout_is_the_fitted_layout_without_a_global_intercept() {
    let train = prediction_design_dataset(160);
    for formula in ["y ~ 0 + x + group(g)", "y ~ x + group(g) + s(z, bc=anchored)"] {
        let (fitted, frozen) = fitted_and_frozen(formula, &train);
        let layout = crate::smooth::frozen_term_collection_layout(&frozen, &train.feature_ranges())
            .unwrap_or_else(|error| panic!("`{formula}` layout: {error}"));
        assert_eq!(layout, fitted.column_layout(), "`{formula}`");
        assert_eq!(layout.ncols(), fitted.design.ncols(), "`{formula}`");
        assert!(layout.intercept_range.is_empty(), "`{formula}`");
        assert_eq!(layout.linear_ranges[0].1, 0..1, "`{formula}`: x has column 0");
        assert_eq!(layout.random_effect_ranges[0].1, 1..4, "`{formula}`: then the levels of g");
        assert!(layout.smooth_ranges.iter().all(|(_, smooth)| smooth.start == 4), "`{formula}`");
    }
}

/// The spec that a saved model keeps has to give the rows of the fit back. Two replays of it can
/// agree and both be wrong: a periodic `duchon()` was replayed with the kernel of another order.
#[test]
fn a_frozen_spec_rebuilds_the_design_it_was_fitted_with() {
    let train = prediction_design_dataset(160);
    let mut moved = Vec::new();
    for terms in PREDICTED_TERMS {
        let (fitted, frozen) = fitted_and_frozen(&format!("y ~ {terms}"), &train);
        let replay =
            crate::smooth::build_term_collection_prediction_design(train.values.view(), &frozen)
                .unwrap_or_else(|error| panic!("{terms}: {error}"));
        let rows = fitted.design.to_dense();
        let gap = largest_gap(&replay.design.to_dense(), &rows);
        let offset = (&replay.affine_offset - &fitted.affine_offset).mapv(f64::abs).sum();
        let scale = gam_linalg::utils::inf_norm(rows.iter().copied()).max(1.0);
        if !(gap <= 1e-9 * scale && offset <= 1e-9) {
            moved.push(format!("{terms}: {gap:.1e} of {scale:.1e}, offset {offset:.1e}"));
        }
    }
    assert!(moved.is_empty(), "{moved:#?}");
}

/// A prediction reads the design and its offset. They have to be those of the full build, and a
/// frozen smooth must not build its penalties for them.
#[test]
fn prediction_design_matches_full_build_without_realizing_penalties() {
    let train = prediction_design_dataset(160);
    let new_rows = new_prediction_rows();
    for terms in PREDICTED_TERMS {
        let (_, frozen) = fitted_and_frozen(&format!("y ~ {terms}"), &train);
        let full = crate::smooth::build_term_collection_design(new_rows.view(), &frozen)
            .unwrap_or_else(|error| panic!("{terms}: {error}"));
        let prediction =
            crate::smooth::build_term_collection_prediction_design(new_rows.view(), &frozen)
                .unwrap_or_else(|error| panic!("{terms}: {error}"));
        assert_eq!(prediction.design.to_dense(), full.design.to_dense(), "{terms}");
        assert_eq!(prediction.affine_offset, full.affine_offset, "{terms}");
        assert_eq!(prediction.layout, full.column_layout(), "{terms}");
        for (term, built) in frozen.smooth_terms.iter().zip(&full.smooth.terms) {
            assert!(!built.active_penalties.is_empty(), "{terms}: {}", term.name);
            let design_only = crate::smooth::build_single_local_smooth_term_for(
                new_rows.view(),
                term,
                &mut crate::basis::BasisWorkspace::default(),
                crate::smooth::SmoothPenaltyDemand::DesignOnly,
            )
            .unwrap_or_else(|error| panic!("{terms}, {}: {error}", term.name));
            let penalties = design_only.active_penalties.len() + design_only.dropped_penalties.len();
            assert_eq!(penalties, 0, "{terms}: {}", term.name);
        }
    }
}

const PREDICTED_TERMS: [&str; 51] = [
    "s(x) + g",
    "x + s(x) + s(z)",
    "s(x, double_penalty=true)",
    "s(x, bs=cr)",
    "s(x, bs=cr, double_penalty=true)",
    "s(x, bs=cyclic)",
    "s(x, shape=monotone_increasing)",
    "te(x, z)",
    "te(x, z, double_penalty=true)",
    "ti(x, z)",
    "t2(x, z)",
    "s(x) + te(x, z)",
    "s(x) + s(z) + ti(x, z)",
    "s(x, z)",
    "matern(x, z)",
    "duchon(x, z)",
    "curv(x, z, centers=12)",
    "mjs(x, z, centers=12)",
    "g + s(x, by=g)",
    "s(x, g, bs=fs)",
    "s(x, g, bs=re)",
    "x*g + z:g",
    "x + s(x, by=g)",
    "s(x) + s(g, x, bs=sz)",
    "duchon(x)",
    "duchon(x, centers=12, periodic=true, period=1)",
    "duchon(x, z, centers=12, length_scale=0.4)",
    "matern(x)",
    "s(x, bs=tps)",
    "s(x, bc=clamped)",
    "s(x, bc_left=anchored)",
    "s(x, identifiability=none)",
    "s(z) + te(x, z, identifiability=none)",
    "s(x, z, identifiability=none)",
    "duchon(x, z, identifiability=none)",
    "s(x, knot_placement=quantile)",
    "s(x, degree=2, penalty_order=1)",
    "te(x, z, bs=['cyclic','ps'])",
    "te(x, z, by=g)",
    "s(x, bs=curv)",
    "mjs(x)",
    "sphere(x, z, radians=true)",
    "sphere(x, z, radians=true, method=harmonic)",
    "pca(x, z, basis=[[1, 0.5], [-2, 1]])",
    "x + pca(x, z, basis=[[1, 0.5], [-2, 1]])",
    "s(x) + pca(x, z, basis=[[1, 0.5], [-2, 1]])",
    "g + pca(x, z, by=g, basis=[[1, 0.5], [-2, 1]])",
    "s(z, by=x)",
    "s(x) + x:z",
    "s(x) + s(x, by=z)",
    "0 + s(x)",
];

fn new_prediction_rows() -> Array2<f64> {
    Array2::from_shape_fn((37, 4), |(i, j)| match j {
        0 => 0.0,
        1 | 2 => ((i * (j + 11)) % 37) as f64 / 36.0,
        _ => (i % 3) as f64,
    })
}

/// Partial dependence evaluates one term on a grid. It gets that term's columns of the full
/// design, and the other terms are not built: building them made the cost grow with the model.
#[test]
fn term_prediction_columns_match_the_full_prediction_design() {
    use crate::smooth::{build_term_collection_prediction_design, build_term_prediction_columns};
    let train = prediction_design_dataset(160);
    let mut rows = new_prediction_rows();
    for terms in PREDICTED_TERMS {
        let (_, frozen) = fitted_and_frozen(&format!("y ~ {terms}"), &train);
        let full = build_term_collection_prediction_design(rows.view(), &frozen)
            .unwrap_or_else(|error| panic!("{terms}: {error}"));
        let layout = &full.layout;
        let ranges = [&layout.linear_ranges, &layout.random_effect_ranges, &layout.smooth_ranges];
        for (name, range) in ranges.into_iter().flatten() {
            let columns = build_term_prediction_columns(rows.view(), &frozen, name)
                .unwrap_or_else(|error| panic!("{terms}, {name}: {error}"));
            let expected = full.design.extract_columns(&range.clone().collect::<Vec<_>>());
            assert_eq!(columns, expected, "{terms}: {name}");
        }
    }
    let (_, frozen) = fitted_and_frozen("y ~ s(x) + s(z)", &train);
    let columns = build_term_prediction_columns(rows.view(), &frozen, "s(x)").expect("s(x)");
    rows.column_mut(2).fill(f64::NAN);
    assert!(build_term_collection_prediction_design(rows.view(), &frozen).is_err());
    let without_z = build_term_prediction_columns(rows.view(), &frozen, "s(x)");
    assert_eq!(without_z.expect("s(x) does not read z"), columns);
}

/// A search writes a length scale, a range or a curvature into a frozen spec. That moves the
/// smooth's design, so the constant has to be taken out of the new design. With the correction
/// of the old one the curve is not centred, and the intercept absorbs the difference.
#[test]
fn a_smooth_moved_by_a_search_is_centred_where_it_moved_to() {
    use crate::smooth as sm;
    use crate::smooth::SmoothBasisSpec as Basis;
    let train = prediction_design_dataset(160);
    let data = train.values.view();
    let ones = Array2::<f64>::ones((160, 1));
    for formula in
        ["y ~ matern(x, z, centers=12)", "y ~ mjs(x, z, centers=12)", "y ~ curv(x, z, centers=12)"]
    {
        let (fitted, mut moved) = fitted_and_frozen(formula, &train);
        let changed = match &moved.smooth_terms[0].basis {
            Basis::Matern { spec, .. } => {
                let length = spec.length_scale.resolved().expect("a frozen length scale");
                sm::set_spatial_length_scale(&mut moved, 0, 2.0 * length).map(|()| true)
            }
            Basis::MeasureJet { spec, .. } => {
                let psi: Vec<f64> =
                    sm::measure_jet_psi_seed(spec).iter().map(|value| value + 0.7).collect();
                sm::set_measure_jet_psi_dials(&mut moved, 0, &psi)
            }
            Basis::ConstantCurvature { .. } => {
                let (_, largest) = sm::constant_curvature_kappa_bounds(data, &moved, 0);
                sm::set_constant_curvature_kappa(&mut moved, 0, &[0.5 * largest])
            }
            other => panic!("`{formula}` built a {} smooth", other.structural_kind()),
        };
        assert!(changed.unwrap_or_else(|err| panic!("`{formula}` move: {err}")), "`{formula}`");

        let design = sm::build_term_collection_design(data, &moved)
            .unwrap_or_else(|err| panic!("`{formula}` moved design: {err}"));
        let curve = &design.smooth.term_designs[0];
        let shift = largest_gap(&curve.to_dense(), &fitted.smooth.term_designs[0].to_dense());
        assert!(shift > 1e-3, "`{formula}`: the move has to change the design, not by {shift:e}");
        let level = sm::orthogonality_relative_residual_for_design(curve, ones.view())
            .expect("the design and the constant have the same rows");
        assert!(level <= 1e-8, "`{formula}`: the moved smooth keeps a level of {level:e}");

        // A saved model has the correction of the design it was fitted on, whatever rows it is
        // evaluated on.
        let saved = sm::freeze_term_collection_from_design(&moved, &design)
            .unwrap_or_else(|err| panic!("`{formula}` second freeze: {err}"));
        let few = sm::build_term_collection_design(data.slice(s![..40, ..]), &saved)
            .unwrap_or_else(|err| panic!("`{formula}` design on 40 rows: {err}"));
        let same_rows = design.design.to_dense().slice(s![..40, ..]).to_owned();
        let gap = largest_gap(&few.design.to_dense(), &same_rows);
        assert!(gap <= 1e-9, "`{formula}`: the saved smooth differs on 40 of its rows by {gap:e}");
    }
}

/// `te(x, z)` and the curves of the groups are fitted beside `matern(x)`, so they are kept
/// orthogonal to its columns. When a search moves its length scale, its new columns count: with
/// the correction for the old ones the model holds part of the curve twice.
///
/// With six values of `x` the tensor contains every function of `x`, and its shared directions
/// are deleted instead. The columns of `matern(x)` turn inside that space all the same.
#[test]
fn a_moved_smooth_takes_along_the_smooths_that_gave_up_columns_to_it() {
    use crate::smooth as sm;
    let train = prediction_design_dataset(160);
    let mut coarse = train.clone();
    coarse.values.column_mut(1).mapv_inplace(|x| (5.0 * x).round() / 5.0);
    for (train, formula, expected) in [
        (&train, "y ~ matern(x, centers=8) + te(x, z, k=5) + s(x, g, bs=fs, k=5, double_penalty=false)", 2),
        (&coarse, "y ~ matern(x, centers=4) + te(x, z, k=6)", 1),
    ] {
        let data = train.values.view();
        let spec = build_formula(formula, train);
        let fitted = sm::build_term_collection_design(data, &spec).expect("training design");
        let mut moved = sm::freeze_term_collection_from_design(&spec, &fitted).expect("freeze");
        let owner = moved
            .smooth_terms
            .iter()
            .position(|term| matches!(term.basis, sm::SmoothBasisSpec::Matern { .. }))
            .expect("a Matérn smooth");
        let dependents: Vec<usize> = (0..moved.smooth_terms.len())
            .filter(|&index| {
                let chart = &moved.smooth_terms[index].frozen_parametric_residualization;
                chart.as_ref().is_some_and(|chart| chart.owner_terms.contains(&owner))
            })
            .collect();
        assert_eq!(dependents.len(), expected, "{formula}: they give up columns to `matern(x)`");

        let length = sm::get_spatial_length_scale(&moved, owner).expect("a frozen length scale");
        sm::set_spatial_length_scale(&mut moved, owner, 0.4 * length).expect("move");
        let design = sm::build_term_collection_design(data, &moved).expect("moved design");
        let overlap = |index: usize, columns: &gam_linalg::matrix::DesignMatrix| {
            let term = &design.smooth.term_designs[index];
            sm::orthogonality_relative_residual_for_design(term, columns.to_dense().view())
                .expect("the same rows")
        };
        for index in dependents {
            let name = &moved.smooth_terms[index].name;
            let old = overlap(index, &fitted.smooth.term_designs[owner]);
            assert!(old > 1e-4, "{name}: the move has to change the columns, not by {old:e}");
            let now = overlap(index, &design.smooth.term_designs[owner]);
            assert!(now <= 1e-8, "{name} still overlaps the moved smooth by {now:e}");
        }
    }
}

/// A continuous `x` with distinct values beside a categorical `g` whose level
/// labels are `levels`; row `i` holds level `i % levels.len()`.
fn categorical_coordinate_dataset(levels: &[&str]) -> Dataset {
    curve_and_factor(levels, (0..120).map(|i| (i as f64 / 119.0, i % levels.len())))
}

fn try_build_formula(formula: &str, ds: &Dataset) -> Result<TermCollectionSpec, TermBuilderError> {
    let parsed = parse_formula(formula).expect("formula parses");
    build_termspec(&parsed.terms, ds, &ds.column_map(), &mut Vec::new())
}

/// A term that reads its columns as positions once fitted the codes of a factor's levels. The
/// error names the column, its first text, and the terms that take a factor, which build.
#[test]
fn a_categorical_column_is_refused_as_a_numeric_coordinate() {
    let ds = categorical_coordinate_dataset(&["a", "b", "c"]);
    for term in [
        "s(g)",
        "linear(g)",
        "te(x, g)",
        "tps(x, g)",
        "matern(g)",
        "s(g, bs=cyclic)",
    ] {
        let formula = format!("y ~ s(x) + {term}");
        let error = try_build_formula(&formula, &ds).expect_err(term);
        let TermBuilderError::CategoricalCoordinate { column, level_count, first_non_numeric, .. } =
            &error
        else {
            panic!("{term}: {error:?}");
        };
        assert_eq!((column.as_str(), *level_count), ("g", 3), "{term}");
        let first = NonNumericCell { value: "a".to_string(), row: 1 };
        assert_eq!(first_non_numeric.as_ref(), Some(&first), "{term}");
        assert_eq!(error.error_category(), ErrorCategory::Formula);
        let message = error.to_string();
        let kind = term.split('(').next().expect("a term's name");
        for part in [kind, "'g' is categorical", "factor(g)", "group(g)", "s(x, by=g)", "fs(x, g)"] {
            assert!(message.contains(part), "{term}, {part}: {message}");
        }
    }
    for terms in ["s(x, by=g)", "fs(x, g)", "s(x) + s(g, bs=re)", "s(x) + factor(g)", "x + group(g)"] {
        build_formula(&format!("y ~ {terms}"), &ds);
    }
}

/// One stray text makes a column of numbers categorical: the error says where it is.
#[test]
fn a_stray_string_in_a_numeric_column_is_reported_with_its_row() {
    let ds = categorical_coordinate_dataset(&["1.5", "2.5", "oops"]);
    let error = formula_error("y ~ s(g)", &ds);
    assert!(error.contains("'oops' at row 3") && error.contains("meant to be numeric"), "{error}");
}

/// With `s(x, by=g) + x` the penalty of a level's curve leaves the level's slope `x·1_g` free. A
/// ridge on each slope gave strengths that the data can't tell apart, and a singular outer
/// Hessian. The slopes are therefore the term `x:g` with one ridge, written or not, and each curve
/// is orthogonal to its level's constant and slope.
#[test]
fn curves_per_level_leave_their_slopes_to_the_interaction_thm41() {
    let ds = curve_and_factor(&["a", "b"], (0..40).map(|i| (i as f64 / 39.0, i % 2)));
    let (design, frozen) = fitted_and_frozen("y ~ s(x, by=g) + x", &ds);
    assert_eq!(design.smooth.terms.len(), 2);
    for (index, term) in design.smooth.terms.iter().enumerate() {
        let name = &term.name;
        assert!(term.active_penalties.iter().all(|penalty| penalty.nullity == 0), "{name}");
        for level in [0.0, 1.0] {
            let line = Array2::from_shape_fn((40, 2), |(row, power)| {
                let inside = f64::from(u8::from(ds.values[[row, 2]] == level));
                inside * if power == 0 { 1.0 } else { ds.values[[row, 1]] }
            });
            let overlap = crate::smooth::orthogonality_relative_residual_for_design(
                &design.smooth.term_designs[index],
                line.view(),
            )
            .expect("the same rows");
            assert!(overlap <= 1e-10, "{name}, level {level}");
        }
    }
    let effects: Vec<(&str, usize)> = design
        .random_effect_ranges
        .iter()
        .map(|(name, range)| (name.as_str(), range.len()))
        .collect();
    assert_eq!(effects, [("g", 2), ("g:x", 1)]);
    let rebuilt = crate::smooth::build_term_collection_design(ds.values.view(), &frozen)
        .expect("the frozen spec builds");
    assert!(largest_gap(&rebuilt.design.to_dense(), &design.design.to_dense()) <= 1e-12);
    let (written, _) = fitted_and_frozen("y ~ s(x, by=g) + x + x:g", &ds);
    assert_eq!(written.design.to_dense(), design.design.to_dense());
}

/// In `s(x) + te(x, z)` the tensor's coefficients are placed so that they whiten its design. Its
/// null directions are weakly penalized there, and counting them by a rank test on the placed
/// penalty found 4 of 27, after which the fitted model could not predict.
#[test]
fn a_tensor_sharing_a_margin_with_a_smooth_rebuilds_from_its_frozen_spec() {
    let ds = square(1000);
    for formula in ["y ~ s(x) + te(x, z)", "y ~ s(x) + te(x, z, k=[14,14])"] {
        let (fitted, frozen) = fitted_and_frozen(formula, &ds);
        let rebuilt = crate::smooth::build_term_collection_design(ds.values.view(), &frozen)
            .unwrap_or_else(|error| panic!("`{formula}`: {error}"));
        let gap = largest_gap(&rebuilt.design.to_dense(), &fitted.design.to_dense());
        assert!(gap <= 1e-9, "`{formula}`: {gap:e}");
    }
}

/// Two-level factor frame whose group `a` covariate takes `rows_a` evenly
/// spaced values over `unique_a` distinct points, and group `b` likewise.
fn two_group_factor_dataset(
    (rows_a, unique_a): (usize, usize),
    (rows_b, unique_b): (usize, usize),
) -> Dataset {
    let group = |rows: usize, unique: usize, g: usize| {
        (0..rows).map(move |i| ((i % unique) as f64 / (unique - 1) as f64, g))
    };
    curve_and_factor(&["a", "b"], group(rows_a, unique_a, 0).chain(group(rows_b, unique_b, 1)))
}

/// #3264: the curves of `fs` and `sz` start where `s()` would on the smallest group's rows, with
/// no more functions than any group has values of `x`. The default size itself is that of `s()`
/// on all rows (#3149), under the same bound.
#[test]
fn factor_smooth_default_marginal_is_the_rank_bounded_group_pilot_3264() {
    use crate::smooth::{AdaptiveResolution, starting_resolution};
    let pilot = |rows| {
        pilot_internal_knots(rows, DEFAULT_BSPLINE_DEGREE, DEFAULT_PENALTY_ORDER)
            + DEFAULT_BSPLINE_DEGREE
            + 1
    };
    let bound = pilot(1_000);
    for (small, large, default, start) in [
        ((40, 40), (400, 400), 10, pilot(40)),
        ((1_000, bound), (1_000, 1_000), FACTOR_SMOOTH_PROVISIONED_BASIS_DIM.min(bound), bound),
        ((400, 4), (400, 400), 4, 4),
    ] {
        let ds = two_group_factor_dataset(small, large);
        for bs in ["fs", "sz"] {
            let terms = build_formula(&format!("y ~ s(x, g, bs={bs})"), &ds);
            let basis = &terms.smooth_terms[0].basis;
            let SmoothBasisSpec::FactorSmooth { spec } = basis else {
                panic!("{bs}: expected a factor smooth");
            };
            assert_eq!(basis_size(&spec.marginal), default, "{bs}, {small:?}");
            assert_eq!(spec.marginal.degree, DEFAULT_BSPLINE_DEGREE, "{bs}, {small:?}");
            let knots = start - DEFAULT_BSPLINE_DEGREE - 1;
            assert_eq!(
                starting_resolution(basis, ds.values.view(), None),
                Some(AdaptiveResolution::InternalKnots(knots)),
                "{bs}, {small:?}"
            );
        }
    }
}

/// The smooth of `formula` on the columns `x` (from -3 to 3) and `z` (from 0 to 1).
fn build_wrapping(formula: &str) -> Result<SmoothBasisSpec, String> {
    let rows = (0..60).map(|i| {
        let x = -3.0 + 6.0 * i as f64 / 59.0;
        vec![x.sin(), x, ((i * 7) % 60) as f64 / 59.0]
    });
    let ds = continuous_dataset(&["y", "x", "z"], rows.collect());
    let mut terms = try_build_formula(formula, &ds).map_err(|error| error.to_string())?;
    Ok(terms.smooth_terms.remove(0).basis)
}

/// `duchon(x, periodic=true, period=8)` wrapped at the observed range.
#[test]
fn a_periodic_duchon_smooth_wraps_at_its_period_or_the_observed_range() {
    for (options, expected) in [
        ("periodic=true, period=8", Some(8.0)),
        ("period=8", Some(8.0)),
        ("periodic=true", Some(6.0)),
        ("periodic=false", None),
    ] {
        let formula = format!("y ~ duchon(x, {options})");
        let SmoothBasisSpec::Duchon { spec, .. } = build_wrapping(&formula).expect(options) else {
            panic!("{formula} builds a Duchon smooth");
        };
        // A boundary would override the period.
        assert!(spec.boundary.period().is_none(), "{formula}");
        assert_eq!(spec.periodic, expected.map(|period: f64| vec![Some(period)]), "{formula}");
    }
}

/// These built a smooth whose ends did not meet, or one without an interaction.
#[test]
fn a_radial_smooth_that_cannot_wrap_says_what_can() {
    for (term, instead) in [
        ("matern(x, periodic=true)", "cyclic(x, period=<length>)"),
        ("s(x, bs=tps, period=8)", "cyclic(x, period=<length>)"),
        ("matern(x, z, period=[8, none])", "te(x, z, period=[...])"),
        ("s(x, z, bs=tps, period=[8, none])", "te(x, z, period=[...])"),
        ("duchon(x, z, period=[8, none], power=0)", "te(x, z, period=[...])"),
    ] {
        let error = build_wrapping(&format!("y ~ {term}")).expect_err(term);
        assert!(error.contains("cannot be periodic") && error.contains(instead), "{error}");
    }
}

/// `te(x, z, bs=cyclic)` names the basis of every margin, but only the vector form
/// used to make them wrap.
#[test]
fn a_scalar_cyclic_basis_wraps_every_tensor_margin() {
    for bs in ["cyclic", "c('cyclic', 'cyclic')"] {
        let SmoothBasisSpec::TensorBSpline { spec, .. } =
            build_wrapping(&format!("y ~ te(x, z, bs={bs}, k=5)")).expect(bs)
        else {
            panic!("te() builds a tensor product");
        };
        assert_eq!(spec.periods, vec![Some(6.0), Some(1.0)], "{bs}");
    }
}

#[test]
fn endpoint_conditions_are_read_per_end() {
    use BSplineEndpointBoundaryCondition::{Anchored, Clamped, Free};
    let read = |pairs: &[(&str, &str)]| {
        let options = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        parse_endpoint_conditions(&options).map(|conditions| (conditions.left, conditions.right))
    };
    let both = |value| Ok((Anchored { value }, Anchored { value }));
    assert_eq!(read(&[]), Ok((Free, Free)));
    assert_eq!(read(&[("bc", "clamped")]), Ok((Clamped, Clamped)));
    assert_eq!(read(&[("bc", "anchored")]), both(0.0));
    assert_eq!(read(&[("bc", "anchored"), ("anchor", "2.5")]), both(2.5));
    assert_eq!(
        read(&[("bc", "clamped"), ("bc_right", "anchored"), ("anchor_right", "-1")]),
        Ok((Clamped, Anchored { value: -1.0 }))
    );
    assert_eq!(
        read(&[("bc_left", "anchored"), ("anchor", "2"), ("anchor_left", "3")]),
        Ok((Anchored { value: 3.0 }, Free))
    );
    for (pairs, expected) in [
        (&[("anchor", "2.5")][..], "add bc=anchored"),
        (&[("bc_left", "anchored"), ("anchor_right", "1")], "add bc_right=anchored"),
        (&[("bc", "periodic")], "write period=<length>"),
        (&[("bc_left", "zero")], "use free, clamped or anchored"),
    ] {
        let error = read(pairs).expect_err(expected);
        assert!(error.contains(expected), "{error}");
    }
    let error = build_wrapping("y ~ te(x, z, bc=clamped)").expect_err("a tensor has no ends");
    assert!(error.contains("no end conditions"), "{error}");
}

#[test]
fn a_duchon_smooth_takes_its_order_and_power_or_the_cubic_kernel() {
    let built = |formula: &str| match build_wrapping(formula) {
        Ok(SmoothBasisSpec::Duchon { spec, .. }) => (spec.nullspace_order, spec.power),
        other => panic!("{formula}: {other:?}"),
    };
    use DuchonNullspaceOrder::{Degree, Linear, Zero};
    for (options, expected) in [
        ("", (Linear, 0.5)),
        (", order=0", (Zero, 0.5)),
        (", order=2", (Degree(2), 0.5)),
        (", power=0", (Linear, 0.0)),
        (", order=1, power=1.5", (Linear, 1.5)),
        (", length_scale=auto", (Linear, 0.0)),
        (", length_scale=auto, power=1", (Linear, 1.0)),
    ] {
        let formula = format!("y ~ duchon(x, z{options})");
        assert_eq!(built(&formula), expected, "{formula}");
    }
    for (options, expected) in [
        ("order=linear", "order=linear"),
        ("power=-1", "at least 0"),
        ("power=fast", "power=fast"),
        ("length_scale=auto, power=1.5", "requires an integer power"),
        ("nu=1.5", "does not accept option `nu`"),
    ] {
        let error = build_wrapping(&format!("y ~ duchon(x, z, {options})")).expect_err(options);
        assert!(error.contains(expected), "{options}: {error}");
    }
}

#[test]
fn a_numeric_option_may_be_a_product_with_pi_or_tau() {
    use std::f64::consts::{PI, TAU};
    for (raw, expected) in [
        ("24", 24.0),
        ("-1.5e2", -150.0),
        ("pi", PI),
        ("2*pi", TAU),
        ("2 * PI", TAU),
        ("0.5tau", PI),
        ("3 π", 3.0 * PI),
        ("τ*2", 2.0 * TAU),
    ] {
        assert_eq!(parse_numeric_expr(raw), Ok(expected), "{raw}");
    }
    for raw in ["", "2*", "none", "banana", "2+pi", "xpi"] {
        assert!(parse_numeric_expr(raw).is_err(), "{raw}");
    }
}
