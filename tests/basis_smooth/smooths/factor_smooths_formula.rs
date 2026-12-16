use csv::StringRecord;
use gam::inference::data::EncodedDataset;
use gam::inference::formula_dsl::{ParsedTerm, parse_formula};
use gam::inference::model::{ColumnKindTag, DataSchema, SchemaColumn};
use gam::matrix::LinearOperator;
use gam::smooth::{
    BySmoothKind, FactorSmoothFlavour, SmoothBasisSpec, build_term_collection_design,
};
use gam::term_builder::build_termspec;
use gam::{FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula};
use ndarray::Array2;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Poisson, Uniform};

fn ds() -> EncodedDataset {
    let n = 24;
    let mut values = Array2::<f64>::zeros((n, 5));
    for i in 0..n {
        values[[i, 0]] = i as f64 / (n as f64 - 1.0); // x
        values[[i, 1]] = (i % 3) as f64; // fac
        values[[i, 2]] = if i % 2 == 0 { 0.5 } else { 1.5 }; // z
        values[[i, 3]] = (i % 3) as f64; // ord_fac
        values[[i, 4]] = (n - i) as f64 / n as f64; // x2
    }
    let headers = vec!["x", "fac", "z", "ord_fac", "x2"]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
    let kinds = vec![
        ColumnKindTag::Continuous,
        ColumnKindTag::Categorical,
        ColumnKindTag::Continuous,
        ColumnKindTag::Categorical,
        ColumnKindTag::Continuous,
    ];
    EncodedDataset {
        headers: headers.clone(),
        values,
        schema: DataSchema {
            columns: headers
                .iter()
                .zip(kinds.iter())
                .map(|(name, kind)| SchemaColumn {
                    name: name.clone(),
                    kind: *kind,
                    levels: vec![],
                })
                .collect(),
        },
        column_kinds: kinds,
    }
}

#[test]
fn factor_smooth_aliases_parse_to_options() {
    for (formula, bs) in [
        ("y ~ s(x, fac, bs=\"fs\")", "fs"),
        ("y ~ fs(x, fac)", "fs"),
        ("y ~ s(x, fac, bs=fs, k=10)", "fs"),
        ("y ~ s(x, fac, bs=\"sz\")", "sz"),
        ("y ~ sz(x, fac)", "sz"),
    ] {
        let parsed = parse_formula(formula).unwrap_or_else(|e| panic!("{formula}: {e}"));
        let ParsedTerm::Smooth { options, .. } = &parsed.terms[0] else {
            panic!("expected smooth")
        };
        assert_eq!(options.get("bs").map(String::as_str), Some(bs));
    }
    for formula in ["y ~ s(x, by=fac)", "y ~ s(x, by=z, k=8)"] {
        let parsed = parse_formula(formula).unwrap_or_else(|e| panic!("{formula}: {e}"));
        let ParsedTerm::Smooth { options, .. } = &parsed.terms[0] else {
            panic!("expected smooth")
        };
        assert!(options.contains_key("by"));
    }
}

#[test]
fn by_fs_sz_and_random_slope_build_termspec() {
    let data = ds();
    let col_map = data.column_map();
    for formula in [
        "y ~ s(x, by=z)",
        "y ~ s(x, by=fac) + fac",
        "y ~ s(x) + s(x, by=ord_fac)",
        "y ~ s(x, fac, bs=\"fs\")",
        "y ~ s(x, fac, bs=\"fs\", penalty_order=1, k=10)",
        "y ~ fs(x, fac)",
        "y ~ s(fac, x, bs=\"sz\") + s(x)",
        "y ~ sz(fac, x)",
        "y ~ s(fac, x, bs=\"re\") + group(fac)",
        "y ~ te(x, x2, by=fac)",
        "y ~ s(x, by=fac, id=1)",
        "y ~ s(x) + s(x2, fac, bs=\"fs\", k=5) + s(z, k=20)",
    ] {
        let parsed = parse_formula(formula).unwrap_or_else(|e| panic!("parse {formula}: {e}"));
        let mut notes = Vec::new();
        let spec = build_termspec(&parsed.terms, &data, &col_map, &mut notes)
            .unwrap_or_else(|e| panic!("build {formula}: {e}"));
        let design = build_term_collection_design(data.values.view(), &spec)
            .unwrap_or_else(|e| panic!("design {formula}: {e}"));
        assert_eq!(design.design.nrows(), data.values.nrows(), "{formula}");
    }
}

#[test]
fn termspec_routes_new_constructs_to_new_variants() {
    let data = ds();
    let col_map = data.column_map();

    // A numeric `by=` gates the smooth by covariate value: `ByVariable::Numeric`
    // (#1981, resolving #1887).
    let parsed = parse_formula("y ~ s(x, by=z)").unwrap();
    let spec = build_termspec(&parsed.terms, &data, &col_map, &mut vec![]).unwrap();
    assert!(matches!(
        spec.smooth_terms[0].basis,
        SmoothBasisSpec::ByVariable {
            kind: BySmoothKind::Numeric,
            ..
        }
    ));

    // Unordered categorical `by=` expands to one independent per-level
    // `ByVariable::Level` smooth per training level (#1981) — `fac` here has
    // three levels {0, 1, 2}.
    let parsed = parse_formula("y ~ s(x, by=fac)").unwrap();
    let spec = build_termspec(&parsed.terms, &data, &col_map, &mut vec![]).unwrap();
    assert_eq!(spec.smooth_terms.len(), 3);
    assert!(spec.smooth_terms.iter().all(|term| matches!(
        term.basis,
        SmoothBasisSpec::ByVariable {
            kind: BySmoothKind::Level { .. },
            ..
        }
    )));

    let parsed = parse_formula("y ~ fs(x, fac)").unwrap();
    let spec = build_termspec(&parsed.terms, &data, &col_map, &mut vec![]).unwrap();
    assert!(
        matches!(spec.smooth_terms[0].basis, SmoothBasisSpec::FactorSmooth { ref spec } if matches!(spec.flavour, FactorSmoothFlavour::Fs { .. }))
    );
}

#[test]
fn factor_by_smooth_defers_level_offsets_to_explicit_random_intercept() {
    let data = ds();
    let col_map = data.column_map();

    let parsed = parse_formula("y ~ s(x, by=fac) + group(fac)").unwrap();
    let spec = build_termspec(&parsed.terms, &data, &col_map, &mut vec![]).unwrap();

    assert_eq!(
        spec.random_effect_terms
            .iter()
            .filter(|term| term.name == "fac")
            .count(),
        1,
        "the explicit group(fac) term should own the factor offsets; factor-by smooths must not add a second factor block"
    );
}

/// `s(x, g, bs=sz)` has one curvature penalty for every level of `g`. Beside a linear `x` its
/// null-space ridge is rebuilt, and the rebuild read one of them: that of the first level.
#[test]
fn a_sum_to_zero_smooth_beside_a_line_ignores_the_names_of_the_levels() {
    let mut rng = StdRng::seed_from_u64(3);
    let uniform = Uniform::new(0.0, 1.0).unwrap();
    let noise = Normal::new(0.0, 0.4).unwrap();
    let rows: Vec<(f64, usize, f64, f64)> = (0..360)
        .map(|i| {
            let level = [170, 290, 355].iter().filter(|&&end| i >= end).count();
            let x: f64 = uniform.sample(&mut rng);
            let eta = (std::f64::consts::TAU * x).sin()
                + [0.0, 0.8, -0.6, 0.3][level]
                + [0.5, -0.7, 1.1, 0.2][level] * x;
            let count = Poisson::new((0.5 + 0.5 * eta).exp()).unwrap().sample(&mut rng);
            (x, level, eta + noise.sample(&mut rng), count)
        })
        .collect();
    let mut moved = Vec::new();
    for (family, response) in [("gaussian", "y"), ("poisson", "count")] {
        let predictor = |names: [&str; 4]| {
            let headers = ["x", "g", "y", "count"].map(String::from).to_vec();
            let records = rows
                .iter()
                .map(|&(x, level, y, count)| {
                    let name = names[level].to_string();
                    StringRecord::from(vec![x.to_string(), name, y.to_string(), count.to_string()])
                })
                .collect();
            let data = encode_recordswith_inferred_schema(headers, records).expect("encode");
            let config =
                FitConfig { family: Some(family.to_string()), ..FitConfig::default() };
            let formula = format!("{response} ~ s(x, g, bs=sz) + x");
            match fit_from_formula(&formula, &data, &config).expect("fit") {
                FitResult::Standard(fit) => fit.design.design.apply(&fit.fit.beta),
                _ => panic!("expected a standard fit"),
            }
        };
        let named = predictor(["a", "b", "c", "d"]);
        let difference = &named - &predictor(["d", "c", "b", "a"]);
        let largest = difference.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
        moved.push((family, largest / named.std(0.0)));
    }
    println!("largest change over the spread of the predictor: {moved:?}");
    assert!(moved.iter().all(|(_, change)| *change < 0.01), "{moved:?}");
}
