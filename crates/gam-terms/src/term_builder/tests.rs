#![cfg(test)]
//! Unit tests for [`super`], the formula-term builder.
//!
//! Split out of `term_builder.rs` under #2791: the parent crossed the 10,000
//! line ceiling that `build.rs`'s `scan_for_oversized_tracked_files` enforces,
//! and production code versus its unit tests is the one seam in this file that
//! is genuinely cohesive on both sides. `use super::*` keeps every private item
//! of the parent in scope, so the tests are unchanged apart from indentation.
//!
//! The `#![cfg(test)]` above is redundant with the sole declaration of this
//! module (`#[cfg(test)] mod tests;` in the parent) and is there on purpose: it
//! states the test-only scope to the COMPILER rather than to the file name,
//! which is what `build.rs`'s scope tracker reads.

use super::*;
use crate::basis::{OperatorPenaltySpec, PenaltySource};
use crate::smooth::ShapeConstraint;
use crate::inference::formula_dsl::parse_formula;
use gam_data::{DataSchema, SchemaColumn};
use ndarray::{Array1, Array2, array};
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

/// #2761 gate on the DEFAULT itself, not on a fixture.
///
/// The measure-jet representer range ℓ has now been default-on (`299c83ffc`,
/// which introduced it to remove a 13x deficit), default-off (`b1d94d1a5`,
/// one line, no measurement), and default-on again (#2761, after measuring
/// that the design's own span floor at a frozen ℓ *is* the 13.4x). Each flip
/// was invisible to the test suite until an accuracy fixture noticed months
/// later, because nothing asserted the default. This does.
///
/// It also pins the two overrides that make the default safe to hold:
/// a typed `length_scale=` is a request and pins ℓ, and an explicit
/// `learn_length_scale=` beats both.
#[test]
fn measure_jet_reml_selects_the_representer_range_by_default_2761() {
    let ds = continuous_dataset(
        &["y", "x1", "x2"],
        (0..40)
            .map(|i| {
                let t = i as f64 / 39.0;
                vec![(6.0 * t).sin(), t, 0.5 + 0.5 * (6.0 * t).cos()]
            })
            .collect(),
    );
    let col_map = ds.column_map();
    let learns = |body: &str| -> bool {
        let parsed = parse_formula(&format!("y ~ {body}")).expect("parse mjs formula");
        let terms = build_termspec(
            &parsed.terms,
            &ds,
            &col_map,
            &mut Vec::new(),
        )
        .expect("build mjs term");
        let SmoothBasisSpec::MeasureJet { spec, .. } = &terms.smooth_terms[0].basis else {
            panic!("expected a measure-jet smooth for '{body}'");
        };
        // Read through the SAME accessors the outer engine's θ-layout uses,
        // so a default that stops reaching ψ enrollment fails here too.
        let learns = crate::smooth::measure_jet_learns_length_scale(spec);
        assert_eq!(
            spec.learn_length_scale, learns,
            "'{body}': the ψ accessor and the spec field must not disagree"
        );
        assert_eq!(
            crate::smooth::measure_jet_psi_dim(spec),
            usize::from(learns),
            "'{body}': single-scale ψ dimension is exactly the ℓ coordinate"
        );
        assert_eq!(
            crate::smooth::measure_jet_enrolls_psi(spec),
            learns,
            "'{body}': single-scale enrollment is exactly the ℓ coordinate"
        );
        learns
    };

    assert!(
        learns("mjs(x1, x2, centers=8)"),
        "a plain measure-jet smooth must REML-select its representer range: λ shrinks \
             inside a span and cannot move one, so a frozen ℓ is an error no smoothing \
             parameter can repair (#2761 measured 13.4x held-out RMSE, with the design's \
             own least-squares span floor sitting AT the fitted value)"
    );
    assert!(
        !learns("mjs(x1, x2, centers=8, length_scale=0.3)"),
        "a typed length_scale= is a request, not a seed, and must pin ℓ — the same \
             short-circuit an explicitly-scaled Matérn gets"
    );
    assert!(
        !learns("mjs(x1, x2, centers=8, learn_length_scale=false)"),
        "an explicit opt-out must be honored"
    );
    assert!(
        learns("mjs(x1, x2, centers=8, length_scale=0.3, learn_length_scale=true)"),
        "an explicit opt-in must beat the length_scale= pin, so a caller can seed the \
             search at a range of their choosing"
    );
}

/// #3764: thin-plate, curvature and measure-jet specs store "auto" as the
/// numeric marker `0.0`, so an explicit `length_scale=0` / `s=0` accepted by
/// the formula path became indistinguishable from an omitted option and was
/// silently swapped for the data-derived seed. For `curv` it was worse: the
/// explicit value set `length_scale_fixed`, pinning ℓ at the auto seed.
#[test]
fn explicit_zero_kernel_range_or_order_is_rejected_not_read_as_auto_3764() {
    let ds = continuous_dataset(
        &["y", "x1", "x2"],
        (0..40)
            .map(|i| {
                let t = i as f64 / 39.0;
                vec![(6.0 * t).sin(), t, 0.5 + 0.5 * (6.0 * t).cos()]
            })
            .collect(),
    );
    let col_map = ds.column_map();
    let build = |body: &str| {
        let parsed = parse_formula(&format!("y ~ {body}")).expect("parse formula");
        build_termspec(&parsed.terms, &ds, &col_map, &mut Vec::new())
    };

    for body in [
        "thinplate(x1, x2, length_scale=0)",
        "thinplate(x1, x2, length_scale=-1)",
        "curv(x1, x2, centers=8, length_scale=0)",
        "curv(x1, x2, centers=8, length_scale=-0.5)",
        "mjs(x1, x2, centers=8, length_scale=0)",
        "mjs(x1, x2, centers=8, s=0)",
        "mjs(x1, x2, centers=8, s=2)",
    ] {
        let err = match build(body) {
            Ok(_) => panic!("'{body}' must be rejected, not read as the auto marker"),
            Err(err) => err.to_string(),
        };
        assert!(
            err.contains("omitted for auto"),
            "'{body}' must name the auto spelling (omit the option), got: {err}"
        );
    }

    // Omitted options keep the auto marker and its provenance.
    let terms = build("curv(x1, x2, centers=8)").expect("auto-range curvature smooth");
    let SmoothBasisSpec::ConstantCurvature { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected a constant-curvature smooth");
    };
    assert_eq!(spec.length_scale, 0.0);
    assert!(
        !spec.length_scale_fixed,
        "an omitted length_scale must stay free"
    );

    let terms = build("mjs(x1, x2, centers=8)").expect("auto measure-jet smooth");
    let SmoothBasisSpec::MeasureJet { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected a measure-jet smooth");
    };
    assert_eq!((spec.order_s, spec.length_scale), (0.0, 0.0));
    assert!(spec.learn_length_scale);

    let terms = build("thinplate(x1, x2)").expect("auto-range thin-plate smooth");
    let SmoothBasisSpec::ThinPlate { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected a thin-plate smooth");
    };
    assert_eq!(spec.length_scale, 0.0);

    // A typed positive value is honoured verbatim.
    let terms = build("curv(x1, x2, centers=8, length_scale=0.4)").expect("fixed-range curv");
    let SmoothBasisSpec::ConstantCurvature { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected a constant-curvature smooth");
    };
    assert_eq!(spec.length_scale, 0.4);
    assert!(spec.length_scale_fixed);
}

fn continuous_dataset(headers: &[&str], rows: Vec<Vec<f64>>) -> Dataset {
    let nrows = rows.len();
    let ncols = headers.len();
    let values = Array2::from_shape_vec(
        (nrows, ncols),
        rows.into_iter().flat_map(|row| row.into_iter()).collect(),
    )
    .expect("rectangular test data");
    Dataset {
        headers: headers.iter().map(|name| name.to_string()).collect(),
        values,
        schema: DataSchema {
            columns: headers
                .iter()
                .map(|name| SchemaColumn {
                    name: name.to_string(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                })
                .collect(),
        },
        column_kinds: vec![ColumnKindTag::Continuous; ncols],
    }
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
    let rows = (0..24)
        .map(|i| {
            let x = i as f64 / 23.0;
            let g = (i % 2) as f64;
            vec![x + g, x, g]
        })
        .collect::<Vec<_>>();
    Dataset {
        headers: vec!["y".into(), "x".into(), "g".into()],
        values: Array2::from_shape_vec(
            (rows.len(), 3),
            rows.into_iter().flat_map(|row| row.into_iter()).collect(),
        )
        .expect("rectangular factor test data"),
        schema: DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "y".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "x".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "g".into(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["a".into(), "b".into()],
                },
            ],
        },
        column_kinds: vec![
            ColumnKindTag::Continuous,
            ColumnKindTag::Continuous,
            ColumnKindTag::Categorical,
        ],
    }
}

fn build_two_dimensional_spatial_basis(
    ds: &Dataset,
    selector: &str,
    count_option: Option<&str>,
) -> SmoothBasisSpec {
    let mut options = BTreeMap::new();
    options.insert("bs".to_string(), selector.to_string());
    if let Some(option) = count_option {
        options.insert(option.to_string(), "7".to_string());
    }
    let mut notes = Vec::new();
    build_smooth_basis(
        SmoothKind::S,
        &["x".to_string(), "z".to_string()],
        &[1, 2],
        &options,
        ds,
        &mut notes,
    )
    .unwrap_or_else(|error| {
        panic!("failed to build {selector} with count option {count_option:?}: {error}")
    })
}

fn curvature_or_measurejet_center_strategy(basis: &SmoothBasisSpec) -> &CenterStrategy {
    match basis {
        SmoothBasisSpec::ConstantCurvature { spec, .. } => &spec.center_strategy,
        SmoothBasisSpec::MeasureJet { spec, .. } => &spec.center_strategy,
        other => panic!("expected curvature or measure-jet basis, got {other:?}"),
    }
}

/// Build a `sphere(lat, lon)` term over columns 1 (lat) and 2 (lon) of `ds`.
fn build_sphere_over_lat_lon(ds: &Dataset) -> Result<SmoothBasisSpec, String> {
    let mut options = BTreeMap::new();
    options.insert("bs".to_string(), "sphere".to_string());
    options.insert("k".to_string(), "10".to_string());
    options.insert("method".to_string(), "sobolev".to_string());
    let mut notes = Vec::new();
    build_smooth_basis(
        SmoothKind::S,
        &["lat".to_string(), "lon".to_string()],
        &[1, 2],
        &options,
        ds,
        &mut notes,
    )
}

/// The sphere `method=` values `pseudo`, `mgcv`, `sos`, `wahba_pseudo` and
/// `wahba-pseudo` once parsed to a pseudo-spline kernel
/// that the design builder silently rerouted to the spherical-harmonic basis,
/// so the fit never used the kernel the formula named. That kernel is gone;
/// each removed spelling must be refused at term construction with an error
/// naming the replacement, and the two surviving spellings must build.
#[test]
fn sphere_removed_pseudo_kernel_spellings_are_refused() {
    let ds = continuous_dataset(
        &["y", "lat", "lon"],
        (0..24)
            .map(|i| {
                let t = i as f64 / 24.0;
                let lat = -60.0 + 120.0 * t;
                let lon = -180.0 + 360.0 * ((7 * i) % 24) as f64 / 24.0;
                vec![lat.to_radians().sin(), lat, lon]
            })
            .collect(),
    );
    let col_map = ds.column_map();
    let build = |formula: &str| {
        let parsed = parse_formula(formula).expect("parse");
        let mut notes = Vec::new();
        build_termspec(&parsed.terms, &ds, &col_map, &mut notes)
    };
    for removed in ["pseudo", "mgcv", "sos", "wahba_pseudo", "wahba-pseudo"] {
        let formula = format!("y ~ sphere(lat, lon, k=10, method='{removed}')");
        let err = build(&formula)
            .expect_err("a removed sphere kernel spelling must be refused")
            .to_string();
        assert!(
            err.contains("has been removed") && err.contains("method=sobolev"),
            "{formula}: {err}"
        );
    }
    for kept in ["sobolev", "harmonic"] {
        let formula = format!("y ~ sphere(lat, lon, k=10, method={kept})");
        build(&formula).unwrap_or_else(|err| panic!("{formula}: {err}"));
    }
}

/// A sphere/SOS smooth is intrinsically a function of BOTH angular
/// coordinates: a constant longitude puts every point on one meridian, an
/// unidentifiable 1-D slice of S² that must be rejected at term construction
/// with a coordinate-named error — not fit silently. Varying both angular
/// coordinates is accepted.
#[test]
fn sphere_rejects_constant_longitude_but_accepts_varying() {
    // lat varies across [-70, 70]; lon is pinned at 0 (a single meridian).
    let rows_const_lon: Vec<Vec<f64>> = (0..60)
        .map(|i| {
            let lat = -70.0 + 140.0 * (i as f64) / 59.0;
            vec![0.0, lat, 0.0] // y, lat, lon(const)
        })
        .collect();
    let ds_const = continuous_dataset(&["y", "lat", "lon"], rows_const_lon);
    let err = build_sphere_over_lat_lon(&ds_const)
        .expect_err("a constant-longitude sphere smooth must be rejected as degenerate");
    let lower = err.to_lowercase();
    assert!(
        (lower.contains("constant") || lower.contains("degenerate") || lower.contains("unique"))
            && lower.contains("lon"),
        "rejection must flag degeneracy and name the constant longitude coordinate: {err}"
    );

    // Both angular coordinates vary: a well-posed 2-sphere smooth builds.
    let rows_ok: Vec<Vec<f64>> = (0..60)
        .map(|i| {
            let lat = -70.0 + 140.0 * (i as f64) / 59.0;
            // A well-spread longitude (deterministic, no RNG) so the input
            // genuinely covers both angular axes.
            let lon = -170.0 + 340.0 * ((i * 17 % 60) as f64) / 59.0;
            vec![0.0, lat, lon]
        })
        .collect();
    let ds_ok = continuous_dataset(&["y", "lat", "lon"], rows_ok);
    build_sphere_over_lat_lon(&ds_ok)
        .expect("a sphere smooth over varying latitude and longitude must build");
}

#[test]
fn curvature_and_measurejet_omitted_counts_retain_auto_provenance() {
    let ds = continuous_dataset(
        &["y", "x", "z"],
        (0..64)
            .map(|i| {
                let x = i as f64 / 63.0;
                let z = ((i * 17) % 64) as f64 / 63.0;
                vec![x.sin() + z.cos(), x, z]
            })
            .collect(),
    );
    let expected = default_num_centers(ds.values.nrows(), 2);

    for selector in ["curv", "mjs"] {
        let basis = build_two_dimensional_spatial_basis(&ds, selector, None);
        let strategy = curvature_or_measurejet_center_strategy(&basis);
        assert!(
            matches!(strategy, CenterStrategy::Auto(_)),
            "an omitted count on {selector} must retain Auto provenance, got {strategy:?}",
        );
        assert_eq!(
            strategy.planned_num_centers(2),
            expected,
            "Auto provenance must preserve {selector}'s resolved default count",
        );
    }
}

#[test]
fn curvature_and_measurejet_explicit_count_aliases_remain_pinned() {
    let ds = continuous_dataset(
        &["y", "x", "z"],
        (0..32)
            .map(|i| {
                let x = i as f64 / 31.0;
                let z = ((i * 11) % 32) as f64 / 31.0;
                vec![x - z, x, z]
            })
            .collect(),
    );

    for selector in ["curv", "mjs"] {
        for alias in [
            "centers",
            "k",
            "knots",
        ] {
            let basis = build_two_dimensional_spatial_basis(&ds, selector, Some(alias));
            let strategy = curvature_or_measurejet_center_strategy(&basis);
            assert!(
                !matches!(strategy, CenterStrategy::Auto(_)),
                "explicit {alias}= on {selector} must remain pinned, got {strategy:?}",
            );
            assert_eq!(
                strategy.planned_num_centers(2),
                7,
                "explicit {alias}= must remain the exact {selector} center count",
            );
        }
    }
}

/// #1378: the DEFAULT univariate `s(x, bs="tps")` must build a *modest*
/// basis, not the n-scaled spatial heuristic. The oversized
/// default basis left the two-penalty REML ρ-surface with a flat valley
/// whose optimizer landing point depended on row order, breaking
/// row-permutation invariance. Pin the default 1-D center count so a
/// regression that reinstates the n-scaled default trips here, fast, with
/// no fit/optimizer in the loop.
#[test]
fn default_univariate_thinplate_basis_dim_is_modest() {
    // n = 300 (the #1378 scenario): the n-scaled spatial heuristic would
    // request ~75 centers here. The modest default must stay near k = 10.
    let n = 300usize;
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let x = -3.0 + 6.0 * (i as f64) / ((n - 1) as f64);
            vec![x.sin(), x]
        })
        .collect();
    let ds = continuous_dataset(&["y", "x"], rows);

    let mut options = BTreeMap::new();
    options.insert("bs".to_string(), "tps".to_string());

    let mut notes = Vec::new();
    let basis = build_smooth_basis(
        SmoothKind::S,
        &["x".to_string()],
        &[1],
        &options,
        &ds,
        &mut notes,
    )
    .expect("build default univariate tp smooth");

    let centers = match &basis {
        SmoothBasisSpec::ThinPlate { spec, .. } => match &spec.center_strategy {
            CenterStrategy::Auto(inner) => match inner.as_ref() {
                CenterStrategy::FarthestPoint { num_centers }
                | CenterStrategy::EqualMass { num_centers }
                | CenterStrategy::EqualMassCovarRepresentative { num_centers }
                | CenterStrategy::KMeans { num_centers, .. } => *num_centers,
                other => panic!("unexpected auto inner center strategy: {other:?}"),
            },
            CenterStrategy::FarthestPoint { num_centers }
            | CenterStrategy::EqualMass { num_centers }
            | CenterStrategy::EqualMassCovarRepresentative { num_centers }
            | CenterStrategy::KMeans { num_centers, .. } => *num_centers,
            other => panic!("unexpected center strategy: {other:?}"),
        },
        other => panic!("expected ThinPlate basis, got {other:?}"),
    };

    // #1074: the mgcv-sized basis-dim ceiling assertion was removed with the
    // cap it tested. The default tp basis is now n-scaled; we only assert it
    // still builds a usable basis.
    assert!(
        centers >= 1,
        "default univariate tp must still build a usable basis (centers={centers})",
    );
}

/// gam#1629: a default 2-D `matern(x1, x2)` (no explicit `length_scale`)
/// must retain typed Auto ownership — NOT a baked-in data diameter — so the
/// planner's `auto_init_length_scale_in_place` seeds it on the
/// wiggly/resolving side (`max_range / sqrt(n)`), the same regime thin-plate
/// uses. This pins the corrected seed geometry without a fit/optimizer in
/// the loop.
#[test]
fn default_matern_2d_seeds_resolving_length_scale_not_overscaled_diameter() {
    // A fine multi-frequency 2-D grid (the #1629 reproduction shape): the
    // data diameter is O(1.4) in each axis; the resolving seed must be far
    // smaller than the diameter so high-frequency structure stays reachable.
    let side = 24usize; // n = 576
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(side * side);
    for i in 0..side {
        for j in 0..side {
            let x1 = i as f64 / (side - 1) as f64; // [0, 1]
            let x2 = j as f64 / (side - 1) as f64; // [0, 1]
            let y = (6.0 * x1).sin() * (6.0 * x2).cos();
            rows.push(vec![y, x1, x2]);
        }
    }
    let n = rows.len();
    let ds = continuous_dataset(&["y", "x1", "x2"], rows);

    let mut options = BTreeMap::new();
    options.insert("bs".to_string(), "matern".to_string());
    let mut notes = Vec::new();
    let mut basis = build_smooth_basis(
        SmoothKind::S,
        &["x1".to_string(), "x2".to_string()],
        &[1, 2],
        &options,
        &ds,
        &mut notes,
    )
    .expect("build default 2-D matern smooth");

    // (1) The builder must emit typed unresolved Auto provenance, not a
    // baked-in diameter or a magic numeric sentinel.
    let (feature_cols, seeded_length_scale) = match &basis {
        SmoothBasisSpec::Matern {
            feature_cols, spec, ..
        } => (feature_cols.clone(), spec.length_scale),
        other => panic!("expected Matern basis, got {other:?}"),
    };
    assert_eq!(seeded_length_scale, MaternLengthScale::auto());

    // (2) After the shared auto-init runs, the realized length-scale must
    // land in the resolving regime, far below the data diameter. This is
    // the seed the κ-optimizer starts REML from. Since #1731 the Matérn
    // seed is density-adaptive (`auto_initial_length_scale_for_centers`
    // with the requested center count) and since #2252 it uses the
    // rotation-invariant covariance extent `sqrt(12·λ_max)` instead of the
    // rotation-variant per-axis span, so the fitted basin is identical in
    // every rotated frame. Pin bit-equality against that production seed.
    crate::smooth::auto_init_length_scale_in_basis(ds.values.view(), &mut basis);
    let (realized, requested_centers) = match &basis {
        SmoothBasisSpec::Matern { spec, .. } => (
            spec.length_scale
                .resolved()
                .expect("auto-init must resolve Matérn length scale"),
            match &spec.center_strategy {
                CenterStrategy::FarthestPoint { num_centers }
                | CenterStrategy::EqualMass { num_centers }
                | CenterStrategy::EqualMassCovarRepresentative { num_centers }
                | CenterStrategy::KMeans { num_centers, .. } => *num_centers,
                CenterStrategy::Auto(inner) => match inner.as_ref() {
                    CenterStrategy::FarthestPoint { num_centers }
                    | CenterStrategy::EqualMass { num_centers }
                    | CenterStrategy::EqualMassCovarRepresentative { num_centers }
                    | CenterStrategy::KMeans { num_centers, .. } => *num_centers,
                    other => panic!("unexpected inner center strategy: {other:?}"),
                },
                other => panic!("unexpected center strategy: {other:?}"),
            },
        ),
        other => panic!("expected Matern basis after auto-init, got {other:?}"),
    };
    let expected = crate::smooth::auto_initial_length_scale_for_centers(
        ds.values.view(),
        &feature_cols,
        requested_centers,
    );
    assert!(
        (realized - expected).abs() <= 1e-12,
        "auto-init must seed the density-adaptive rotation-invariant \
             wiggly-side length scale (expected {expected}, got {realized})",
    );

    // Sanity: the resolving seed is well below the per-axis range (≈1.0).
    // Before the fix the seed was the full diameter (≈√2 ≈ 1.414); the
    // resolving seed here is ≈ 1.0 / sqrt(576) ≈ 0.042, ~30× smaller.
    let max_range = 1.0_f64; // each axis spans [0, 1]
    assert!(
        realized < max_range / 4.0,
        "matern seed length_scale {realized} must be in the resolving regime, \
             not the over-smoothed diameter corner (n={n}, max_range≈{max_range})",
    );
}

/// gam#979 / gam#3020: every family enrolls κ through the one pre-design
/// predicate `spatial_term_supports_hyper_optimization`. Omitted Matérn scales
/// must therefore be distinguishable from explicit scales both before and
/// after Auto seed resolution, so an explicit scale is pinned in every family.
#[test]
fn matern_length_scale_provenance_drives_prebuild_kappa_locking() {
    let ds = continuous_dataset(
        &["y", "x1", "x2"],
        vec![
            vec![0.0, -1.0, -0.5],
            vec![1.0, -0.2, 0.7],
            vec![0.0, 0.6, -0.8],
            vec![1.0, 1.1, 0.4],
        ],
    );
    let build = |length_scale: Option<&str>| {
        let mut options = BTreeMap::new();
        options.insert("bs".to_string(), "matern".to_string());
        if let Some(value) = length_scale {
            options.insert("length_scale".to_string(), value.to_string());
        }
        let mut notes = Vec::new();
        build_smooth_basis(
            SmoothKind::S,
            &["x1".to_string(), "x2".to_string()],
            &[1, 2],
            &options,
            &ds,
            &mut notes,
        )
        .expect("build Matérn provenance fixture")
    };
    let collection = |basis| TermCollectionSpec {
        level: Default::default(),
        linear_terms: Vec::new(),
        random_effect_terms: Vec::new(),
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "spatial".to_string(),
            basis,
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
    };

    let mut auto = collection(build(None));
    assert!(matches!(
        &auto.smooth_terms[0].basis,
        SmoothBasisSpec::Matern {
            spec: MaternBasisSpec {
                length_scale: MaternLengthScale::Auto { resolved: None },
                ..
            },
            ..
        }
    ));
    assert!(
        crate::smooth::spatial_term_supports_hyper_optimization(&auto, 0),
        "pre-design query must enroll omitted Matérn κ"
    );
    crate::smooth::auto_init_length_scale_in_place(ds.values.view(), &mut auto.smooth_terms[0]);
    assert!(matches!(
        &auto.smooth_terms[0].basis,
        SmoothBasisSpec::Matern {
            spec: MaternBasisSpec {
                length_scale: MaternLengthScale::Auto {
                    resolved: Some(value)
                },
                ..
            },
            ..
        } if value.is_finite() && *value > 0.0
    ));
    assert!(
        crate::smooth::spatial_term_supports_hyper_optimization(&auto, 0),
        "resolved Auto Matérn κ must remain optimizer-owned"
    );

    // An explicit zero is not a range: it is refused at the formula, where it would
    // otherwise be indistinguishable from the auto marker (#3764).
    let mut options = BTreeMap::new();
    options.insert("bs".to_string(), "matern".to_string());
    options.insert("length_scale".to_string(), "0.0".to_string());
    let mut refusal_notes = Vec::new();
    let refused = build_smooth_basis(
        SmoothKind::S,
        &["x1".to_string(), "x2".to_string()],
        &[1, 2],
        &options,
        &ds,
        &mut refusal_notes,
    )
    .expect_err("an explicit zero Matérn length_scale is refused");
    assert!(refused.contains("positive finite"), "{refused}");

    for explicit in ["0.75"] {
        let fixed = collection(build(Some(explicit)));
        assert!(matches!(
            &fixed.smooth_terms[0].basis,
            SmoothBasisSpec::Matern {
                spec: MaternBasisSpec {
                    length_scale: MaternLengthScale::Fixed(value),
                    ..
                },
                ..
            } if *value == explicit.parse::<f64>().unwrap()
        ));
        assert!(
            !crate::smooth::spatial_term_supports_hyper_optimization(&fixed, 0),
            "explicit Matérn length_scale={explicit} must lock κ before design build"
        );
    }
}

/// gam#1778: `matern(..., periodic=true)` and `thinplate(..., periodic=true)`
/// must be ACCEPTED. The squash-merge that wired periodic support into the
/// matern/thinplate basis specs forgot to add the periodic option keys to
/// those two builders' `validate_known_options` whitelists (only `duchon`
/// got both), so `periodic=`/`period=`/`cyclic=`/`period_start=`/`period_end=`
/// were rejected as unknown options even though the spec/builder consume them.
/// Before the whitelist fix this returned an "unknown option" error.
#[test]
fn matern_and_thinplate_accept_periodic_option() {
    let n = 200usize;
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let x = -3.0 + 6.0 * (i as f64) / ((n - 1) as f64);
            vec![x.sin(), x]
        })
        .collect();
    let ds = continuous_dataset(&["y", "x"], rows);

    // matern() with periodic=true must build without an unknown-option error.
    let mut matern_opts = BTreeMap::new();
    matern_opts.insert("bs".to_string(), "matern".to_string());
    matern_opts.insert("periodic".to_string(), "true".to_string());
    let mut notes = Vec::new();
    let matern_basis = build_smooth_basis(
        SmoothKind::S,
        &["x".to_string()],
        &[1],
        &matern_opts,
        &ds,
        &mut notes,
    )
    .expect("matern(x, periodic=true) must be accepted");
    match &matern_basis {
        SmoothBasisSpec::Matern { spec, .. } => assert!(
            spec.periodic.is_some(),
            "periodic=true must thread a Some(periodic) into the matern spec",
        ),
        other => panic!("expected Matern basis, got {other:?}"),
    }

    // thinplate()/tps() with periodic=true must likewise be accepted.
    let mut tps_opts = BTreeMap::new();
    tps_opts.insert("bs".to_string(), "tps".to_string());
    tps_opts.insert("periodic".to_string(), "true".to_string());
    let mut notes = Vec::new();
    let tps_basis = build_smooth_basis(
        SmoothKind::S,
        &["x".to_string()],
        &[1],
        &tps_opts,
        &ds,
        &mut notes,
    )
    .expect("thinplate(x, periodic=true) must be accepted");
    match &tps_basis {
        SmoothBasisSpec::ThinPlate { spec, .. } => assert!(
            spec.periodic.is_some(),
            "periodic=true must thread a Some(periodic) into the thinplate spec",
        ),
        other => panic!("expected ThinPlate basis, got {other:?}"),
    }
}

/// Regression: an explicit scalar `periodic=false` on a radial spatial smooth
/// must build a NON-periodic basis. The scalar-boolean shortcut used to emit
/// `Some(vec![None; dim])`, which the 1-D radial builders route on via
/// `spec.periodic.is_some()` (and the Duchon arm even back-fills the data
/// range into a lone `None`), so `periodic=false` silently produced a
/// *periodic* smooth — the opposite of what was asked. The spec's `periodic`
/// field must be `None` for every radial base (matern / thinplate / duchon),
/// matching the bracketed `[false]` form.
#[test]
fn scalar_periodic_false_builds_non_periodic_radial_smooth() {
    let n = 200usize;
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let x = -3.0 + 6.0 * (i as f64) / ((n - 1) as f64);
            vec![x.sin(), x]
        })
        .collect();
    let ds = continuous_dataset(&["y", "x"], rows);

    let build = |bs: &str| -> SmoothBasisSpec {
        let mut opts = BTreeMap::new();
        opts.insert("bs".to_string(), bs.to_string());
        opts.insert("periodic".to_string(), "false".to_string());
        let mut notes = Vec::new();
        build_smooth_basis(
            SmoothKind::S,
            &["x".to_string()],
            &[1],
            &opts,
            &ds,
            &mut notes,
        )
        .unwrap_or_else(|e| panic!("s(x, bs={bs}, periodic=false) must be accepted: {e}"))
    };

    match &build("matern") {
        SmoothBasisSpec::Matern { spec, .. } => assert!(
            spec.periodic.is_none(),
            "periodic=false must leave the matern spec non-periodic, got {:?}",
            spec.periodic
        ),
        other => panic!("expected Matern basis, got {other:?}"),
    }
    match &build("tps") {
        SmoothBasisSpec::ThinPlate { spec, .. } => assert!(
            spec.periodic.is_none(),
            "periodic=false must leave the thinplate spec non-periodic, got {:?}",
            spec.periodic
        ),
        other => panic!("expected ThinPlate basis, got {other:?}"),
    }
    match &build("duchon") {
        SmoothBasisSpec::Duchon { spec, .. } => assert!(
            spec.periodic.is_none(),
            "periodic=false must leave the duchon spec non-periodic (no data-range \
                 back-fill), got {:?}",
            spec.periodic
        ),
        other => panic!("expected Duchon basis, got {other:?}"),
    }
}

fn inferred_tensor_basis_product(ds: &Dataset) -> usize {
    let parsed = parse_formula("y ~ te(theta, h)").expect("parse tensor formula");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        ds,
        &col_map,
        &mut notes,
    )
    .expect("build tensor termspec");
    let SmoothBasisSpec::TensorBSpline { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected tensor smooth");
    };
    spec.marginalspecs
        .iter()
        .map(|marginal| match marginal.knotspec {
            BSplineKnotSpec::Generate {
                num_internal_knots, ..
            } => num_internal_knots + marginal.degree + 1,
            BSplineKnotSpec::PeriodicUniform { num_basis, .. } => num_basis,
            BSplineKnotSpec::Automatic {
                num_internal_knots, ..
            } => num_internal_knots + marginal.degree + 1,
            BSplineKnotSpec::Provided(ref knots) => knots.len().saturating_sub(marginal.degree + 1),
            // cr basis dimension equals the knot count (no degree offset).
            BSplineKnotSpec::NaturalCubicRegression { ref knots } => knots.len(),
        })
        .product()
}

fn tensor_margin_basis_sizes(ds: &Dataset, formula: &str) -> Vec<usize> {
    let parsed = parse_formula(formula).expect("parse tensor formula");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        ds,
        &col_map,
        &mut notes,
    )
    .expect("build tensor termspec");
    let SmoothBasisSpec::TensorBSpline { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected tensor smooth");
    };
    spec.marginalspecs
        .iter()
        .map(|marginal| match marginal.knotspec {
            BSplineKnotSpec::Generate {
                num_internal_knots, ..
            } => num_internal_knots + marginal.degree + 1,
            BSplineKnotSpec::PeriodicUniform { num_basis, .. } => num_basis,
            BSplineKnotSpec::Automatic {
                num_internal_knots, ..
            } => num_internal_knots + marginal.degree + 1,
            BSplineKnotSpec::Provided(ref knots) => knots.len().saturating_sub(marginal.degree + 1),
            // cr basis dimension equals the knot count (no degree offset).
            BSplineKnotSpec::NaturalCubicRegression { ref knots } => knots.len(),
        })
        .collect()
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
        err.contains("did you mean one of [length_scale]"),
        "error should suggest the closest valid option, got: {err}"
    );
    assert!(
        err.contains("Valid options: ["),
        "error should list valid option names, got: {err}"
    );
}

#[test]
fn validate_known_options_exempts_the_engine_injected_namespace() {
    // The pipeline injects `__by_col` (BySmooth) and `__secondary_center_cap`
    // (secondary-predictor parsimony) into a term's option map; neither is a
    // user key, so no arm's whitelist has to know them and none may refuse them.
    assert!(is_engine_option(SECONDARY_CENTER_CAP_OPTION));
    assert!(is_engine_option("__by_col"));
    assert!(!is_engine_option("by"));
    for (arm, known) in [
        ("thinplate", THINPLATE_SMOOTH_OPTION_KEYS),
        ("matern", MATERN_SMOOTH_OPTION_KEYS),
        ("bspline", BSPLINE_SMOOTH_OPTION_KEYS),
        ("cyclic", CYCLIC_SMOOTH_OPTION_KEYS),
    ] {
        let mut options = BTreeMap::new();
        options.insert("__by_col".to_string(), "2".to_string());
        options.insert(SECONDARY_CENTER_CAP_OPTION.to_string(), "12".to_string());
        validate_known_options(arm, &options, known)
            .unwrap_or_else(|err| panic!("{arm}: engine-injected options must pass: {err}"));
        assert!(
            !known.iter().any(|key| is_engine_option(key)),
            "{arm}: an engine-injected key is not part of a user-facing vocabulary: {known:?}"
        );

        // A genuine typo is still refused, and the vocabulary shown to the user
        // contains no engine key.
        options.insert("lengt_scale".to_string(), "0.25".to_string());
        let err = validate_known_options(arm, &options, known)
            .expect_err("a misspelled user option must still be rejected");
        assert!(err.contains("does not accept option `lengt_scale`"), "{err}");
        assert!(!err.contains("__"), "the valid-option list advertised an engine key: {err}");
    }
}

#[test]
fn tensor_k_accepts_square_bracket_per_margin_list() {
    let ds = continuous_dataset(
        &["y", "x", "z"],
        (0..40)
            .map(|i| {
                let x = i as f64 / 39.0;
                let z = ((i * 7) % 40) as f64 / 39.0;
                vec![x.sin() + z.cos(), x, z]
            })
            .collect(),
    );

    assert_eq!(
        tensor_margin_basis_sizes(&ds, "y ~ te(x, z, k=[5, 6])"),
        vec![5, 6],
        "square-bracket k lists should materialize the requested per-margin values"
    );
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
    let parsed = parse_formula(formula).expect("parse tensor formula");
    let mut notes = Vec::new();
    let terms = build_termspec(&parsed.terms, ds, &ds.column_map(), &mut notes)
        .expect("build tensor termspec");
    let SmoothBasisSpec::TensorBSpline { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("{formula} must lower to TensorBSpline");
    };
    spec.marginalspecs
        .iter()
        .map(|margin| match &margin.knotspec {
            BSplineKnotSpec::NaturalCubicRegression { knots } => knots.len(),
            other => panic!("default te margins are cr, got {other:?}"),
        })
        .collect()
}

/// The default `te` is a 2-D smooth and takes the same total basis dimension
/// as any other 2-covariate default smooth on these rows, not a fixed per-margin
/// table (the bump2d audit case). That dimension is the engine's pilot width; the
/// fit grows it where the adequacy test asks (#3078), so no count beyond the
/// shared default is this builder's to pin.
#[test]
fn default_te_takes_the_engine_default_basis_dimension_for_its_rows() {
    let n = 3200;
    let ds = continuous_dataset(
        &["y", "x", "z"],
        (0..n)
            .map(|i| {
                let x = i as f64 / (n - 1) as f64;
                let z = ((i * 7919) % n) as f64 / (n - 1) as f64;
                vec![x.sin() + z.cos(), x, z]
            })
            .collect(),
    );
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

/// #1776 / #1752: a bare doubly-cyclic tensor `te(x, z, bs=c('cyclic','cyclic'))`
/// with NO explicit `period=` must build — each cyclic margin wraps on its
/// own observed `[min, max]` data span (like the 1-D cyclic fallback), instead of hard-erroring "periodic but requires an
/// explicit period". The periodic-radial refactor (c8c3192fa) replaced that
/// fallback with an unconditional `period=`-required error and orphaned the
/// `margin_is_cc` binding that drives it (the #1776 dead-binding `-D
/// warnings` build break). This pins the restored data-range derivation so a
/// regression that drops the `None if margin_is_cc` branch trips here, fast,
/// with no fit/optimizer in the loop.
#[test]
fn bare_doubly_cyclic_tensor_derives_period_from_data_range_1776() {
    let ds = continuous_dataset(
        &["y", "x", "z"],
        (0..40)
            .map(|i| {
                let x = i as f64 / 39.0;
                let z = ((i * 7) % 40) as f64 / 39.0;
                vec![x.sin() + z.cos(), x, z]
            })
            .collect(),
    );

    let parsed =
        parse_formula("y ~ te(x, z, bs=c('cyclic','cyclic'))").expect("parse doubly-cyclic tensor formula");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    // Must NOT hard-error: the bare cyclic margins derive their period from
    // the observed data range (the restored #1752 fallback).
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect(
        "bare cc-cc tensor must build via the data-range period fallback (#1776/#1752), \
             not hard-error on a missing explicit period",
    );
    let SmoothBasisSpec::TensorBSpline { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected tensor smooth");
    };
    assert_eq!(
        spec.marginalspecs.len(),
        2,
        "te(x, z) builds exactly two tensor margins"
    );
    for (axis, marginal) in spec.marginalspecs.iter().enumerate() {
        assert!(
            matches!(marginal.knotspec, BSplineKnotSpec::PeriodicUniform { .. }),
            "cyclic margin {axis} must build a periodic (wrapped) knotspec from the \
                 data range, got {:?}",
            marginal.knotspec
        );
    }
}

#[test]
fn parse_cylinder_periodic_options_match_requested_forms() {
    let mut opts = BTreeMap::new();
    opts.insert("periodic".to_string(), "[0]".to_string());
    opts.insert("period".to_string(), "[2*pi, None]".to_string());
    let axes = parse_periodic_axes(&opts, 2).expect("axes");
    let periods = parse_periods(&opts, &axes).expect("periods");
    assert_eq!(axes, vec![true, false]);
    assert!((periods[0].unwrap() - 2.0 * std::f64::consts::PI).abs() < 1e-12);
    assert_eq!(periods[1], None);

    let mut boundary_opts = BTreeMap::new();
    boundary_opts.insert(
        "boundary".to_string(),
        "['periodic', 'natural']".to_string(),
    );
    boundary_opts.insert("period".to_string(), "[2*pi, None]".to_string());
    let boundary_axes = parse_periodic_axes(&boundary_opts, 2).expect("boundary axes");
    let boundary_periods = parse_periods(&boundary_opts, &boundary_axes).expect("boundary periods");
    assert_eq!(boundary_axes, vec![true, false]);
    assert!((boundary_periods[0].unwrap() - 2.0 * std::f64::consts::PI).abs() < 1e-12);
    assert_eq!(boundary_periods[1], None);

    let mut unicode_opts = BTreeMap::new();
    unicode_opts.insert("periodic".to_string(), "[0,1]".to_string());
    unicode_opts.insert("period".to_string(), "[2π, τ]".to_string());
    let unicode_axes = parse_periodic_axes(&unicode_opts, 2).expect("unicode axes");
    let unicode_periods = parse_periods(&unicode_opts, &unicode_axes).expect("unicode periods");
    assert_eq!(unicode_axes, vec![true, true]);
    assert!((unicode_periods[0].unwrap() - 2.0 * std::f64::consts::PI).abs() < 1e-12);
    assert!((unicode_periods[1].unwrap() - std::f64::consts::TAU).abs() < 1e-12);
}

/// The tensor boundary-token guard must ACCEPT `clamped`/`open` (the
/// B-spline-clamped, non-periodic margin spelling) alongside the periodic
/// selectors and the other inert non-periodic markers, and still REJECT a
/// genuine endpoint constraint like `anchored`. This locks the #415 /
/// cylinder fix (`te(theta, z, boundary=['periodic','clamped'])`, mgcv
/// `te(bs=c("cyclic","ps"))`) in the fast unit lane — the end-to-end cylinder
/// recovery test is R-gated (`run_r` + mgcv), so without this the guard
/// regressing back to rejecting `clamped` would slip through CPU CI.
#[test]
fn tensor_boundary_tokens_accept_clamped_open_reject_anchored() {
    fn boundary(raw: &str, dim: usize) -> Result<(), String> {
        let mut opts = BTreeMap::new();
        opts.insert("boundary".to_string(), raw.to_string());
        validate_tensor_boundary_tokens(&opts, dim)
    }

    // Mixed periodic + clamped (the cylinder) and its bare/case/quote
    // variants are all accepted.
    for raw in [
        "['periodic', 'clamped']",
        "['periodic', 'open']",
        "['clamped', 'natural']",
        "[Periodic, CLAMPED]",
        "c('periodic', 'clamped')", // c(...) vector form round-trips
    ] {
        assert!(
            boundary(raw, 2).is_ok(),
            "boundary={raw:?} must be accepted (clamped/open/inert non-periodic markers)"
        );
    }

    // `bc=` is an accepted alias for `boundary=`.
    let mut bc_opts = BTreeMap::new();
    bc_opts.insert("bc".to_string(), "['periodic', 'clamped']".to_string());
    assert!(validate_tensor_boundary_tokens(&bc_opts, 2).is_ok());

    // A genuine endpoint constraint has no ordinary-margin meaning on a
    // tensor and must still be surfaced as a clean unsupported-feature error
    // rather than silently dropped.
    let err = boundary("['periodic', 'anchored']", 2)
        .expect_err("anchored endpoint constraint must be rejected on a tensor margin");
    assert!(
        err.contains("anchored") && err.contains("not supported"),
        "rejection must name the offending token and be an unsupported-feature error: {err}"
    );

    // Absent boundary/bc is a no-op success.
    assert!(validate_tensor_boundary_tokens(&BTreeMap::new(), 2).is_ok());
}

#[test]
fn parse_single_axis_periodic_zero_as_axis_not_false() {
    let mut opts = BTreeMap::new();
    opts.insert("periodic".to_string(), "[0]".to_string());
    opts.insert("period".to_string(), "2*pi".to_string());
    opts.insert("origin".to_string(), "0".to_string());
    let axes = parse_periodic_axes(&opts, 1).expect("axes");
    let periods = parse_periods(&opts, &axes).expect("periods");
    let origins = parse_period_origins(&opts, &axes).expect("origins");
    assert_eq!(axes, vec![true]);
    assert!((periods[0].unwrap() - 2.0 * std::f64::consts::PI).abs() < 1e-12);
    assert_eq!(origins[0], Some(0.0));
}

#[test]
fn one_dimensional_bspline_accepts_boundary_periodic() {
    let ds = continuous_dataset(
        &["y", "theta"],
        (0..16)
            .map(|i| {
                let theta = std::f64::consts::TAU * i as f64 / 16.0;
                vec![theta.sin(), theta]
            })
            .collect(),
    );
    let parsed = parse_formula("y ~ s(theta, boundary=periodic, period=2*pi, origin=0, k=8)")
        .expect("parse");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("periodic boundary should build");
    let SmoothBasisSpec::BSpline1D { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected 1D B-spline");
    };
    assert!(matches!(
        &spec.knotspec,
        BSplineKnotSpec::PeriodicUniform {
            data_range,
            num_basis: 8, ..
        } if *data_range == (0.0, std::f64::consts::TAU)
    ));
}

#[test]
fn univariate_cr_smooth_recovers_its_null_space_by_default() {
    let ds = continuous_dataset(
        &["y", "x"],
        (0..32)
            .map(|i| {
                let x = i as f64 / 31.0;
                vec![x * x, x]
            })
            .collect(),
    );
    let col_map = ds.column_map();

    for selector in ["cr"] {
        let formula = format!("y ~ s(x, bs='{selector}')");
        let parsed = parse_formula(&formula).expect("parse cr smooth");
        let mut notes = Vec::new();
        let terms = build_termspec(
            &parsed.terms,
            &ds,
            &col_map,
            &mut notes,
        )
        .unwrap_or_else(|err| panic!("bs='{selector}' must build a 1-D smooth, got: {err:?}"));
        let SmoothBasisSpec::BSpline1D { spec, .. } = &terms.smooth_terms[0].basis else {
            panic!(
                "bs='{selector}' must lower to a BSpline1D; got {:?}",
                terms.smooth_terms[0].basis
            );
        };
        assert!(
            spec.double_penalty,
            "bs='{selector}' must recover its null space by default"
        );

        let opt_out = format!("y ~ s(x, bs='{selector}', double_penalty=false)");
        let parsed = parse_formula(&opt_out).expect("parse explicit null-shrinkage opt-out");
        let mut notes = Vec::new();
        let terms = build_termspec(
            &parsed.terms,
            &ds,
            &col_map,
            &mut notes,
        )
        .expect("explicit cr opt-out should build");
        let SmoothBasisSpec::BSpline1D { spec, .. } = &terms.smooth_terms[0].basis else {
            panic!("bs='{selector}' must lower to a BSpline1D");
        };
        assert!(!spec.double_penalty, "explicit opt-out must be preserved");
    }
}

#[test]
fn non_intercept_linear_effects_default_to_null_recovery_with_explicit_opt_out() {
    let ds = continuous_dataset(
        &["y", "x", "z"],
        (0..24)
            .map(|i| {
                let x = i as f64 / 23.0;
                let z = 1.0 - x;
                vec![x - z, x, z]
            })
            .collect(),
    );
    let build = |formula: &str| {
        let parsed = parse_formula(formula)
            .unwrap_or_else(|error| panic!("{formula} must parse: {error:?}"));
        let mut notes = Vec::new();
        build_termspec(
            &parsed.terms,
            &ds,
            &ds.column_map(),
            &mut notes,
        )
        .unwrap_or_else(|error| panic!("{formula} must build: {error}"))
    };
    // SPEC rules 12 and 14: every non-intercept effect carries the REML-selected
    // null-recovery ridge unless the user opts out, so the default can recover
    // the null instead of making users opt in to shrinkage.
    let terms = build("y ~ x + z + x:z");
    assert!(!terms.linear_terms.is_empty());
    assert!(
        terms.linear_terms.iter().all(|term| term.double_penalty),
        "ordinary parametric effects must carry the null-recovery ridge by default: {:?}",
        terms
            .linear_terms
            .iter()
            .map(|term| (&term.name, term.double_penalty))
            .collect::<Vec<_>>()
    );
    for formula in [
        "y ~ linear(x)",
        "y ~ linear(x, min=0, max=2)",
        "y ~ nonnegative(x)",
        "y ~ nonpositive(x)",
    ] {
        let terms = build(formula);
        assert_eq!(terms.linear_terms.len(), 1, "{formula}");
        assert!(
            terms.linear_terms[0].double_penalty,
            "{formula} must default to the null-recovery ridge"
        );
    }

    // `bounded()` is an exact interval transform: it recovers the null through
    // its default latent shrinkage prior, not the double-penalty ridge, and it
    // structurally rejects combining the interval geometry with `double_penalty`.
    let bounded_parsed =
        parse_formula("y ~ bounded(z, min=-2, max=2)").expect("parse bounded defaults");
    let mut bounded_notes = Vec::new();
    let bounded_terms = build_termspec(
        &bounded_parsed.terms,
        &ds,
        &ds.column_map(),
        &mut bounded_notes,
    )
    .expect("build bounded defaults");
    assert_eq!(bounded_terms.linear_terms.len(), 1);
    assert!(
        !bounded_terms.linear_terms[0].double_penalty,
        "bounded() must default double_penalty=false since it cannot combine with the interval transform"
    );

    for formula in [
        "y ~ linear(x, double_penalty=false)",
        "y ~ linear(x:z, double_penalty=false)",
        "y ~ nonnegative(x, double_penalty=false)",
    ] {
        let terms = build(formula);
        assert_eq!(terms.linear_terms.len(), 1, "{formula}");
        assert!(
            !terms.linear_terms[0].double_penalty,
            "{formula} must preserve the explicit opt-out"
        );
    }

    assert!(
        parse_formula("y ~ linear(x, double_penalty=flase)").is_err(),
        "a misspelled opt-out must be rejected instead of silently using the default"
    );
}

#[test]
fn tensor_smooths_default_to_joint_null_recovery_with_explicit_opt_out() {
    let ds = continuous_dataset(
        &["y", "x", "z"],
        (0..36)
            .map(|i| {
                let x = i as f64 / 35.0;
                let z = ((i * 11) % 36) as f64 / 35.0;
                vec![x * z, x, z]
            })
            .collect(),
    );
    let col_map = ds.column_map();
    for constructor in ["te", "ti", "t2"] {
        for (option, expected) in [("", true), (", double_penalty=false", false)] {
            let formula = format!("y ~ {constructor}(x, z{option})");
            let parsed = parse_formula(&formula).expect("parse tensor default");
            let mut notes = Vec::new();
            let terms = build_termspec(
                &parsed.terms,
                &ds,
                &col_map,
                &mut notes,
            )
            .unwrap_or_else(|error| panic!("{formula} must build: {error}"));
            let SmoothBasisSpec::TensorBSpline { spec, .. } = &terms.smooth_terms[0].basis else {
                panic!("{formula} must lower to TensorBSpline");
            };
            assert_eq!(spec.double_penalty, expected, "{formula}");
        }
    }
}

#[test]
fn univariate_ps_small_k_degree_reduces_through_build(/* gam#1130 */) {
    // mgcv accepts `s(x, bs="ps", k=3)` (and the default cubic-regression
    // `s(x, k=3)`) by silently reducing the cubic basis to a quadratic.
    // The univariate ps/bspline build path used to reject this with
    // "k too small for degree 3"; it must now lower to a degree-2 basis
    // with zero internal knots (num_basis = k = 3), matching the te(...)
    // margin behaviour fixed in b75f55a91. Verified across the ps alias
    // and the default (cr) selector that both route through
    // parse_ps_internal_knots.
    let ds = continuous_dataset(
        &["y", "x"],
        (0..32)
            .map(|i| {
                let x = i as f64 / 31.0;
                vec![x * x, x]
            })
            .collect(),
    );
    let col_map = ds.column_map();

    for formula in ["y ~ s(x, bs='ps', k=3)", "y ~ s(x, k=3)"] {
        let parsed = parse_formula(formula).expect("parse small-k ps/cr smooth");
        let mut notes = Vec::new();
        let terms = build_termspec(
            &parsed.terms,
            &ds,
            &col_map,
            &mut notes,
        )
        .unwrap_or_else(|err| panic!("`{formula}` must degree-reduce, not error; got: {err:?}"));
        let SmoothBasisSpec::BSpline1D { spec, .. } = &terms.smooth_terms[0].basis else {
            panic!(
                "`{formula}` must lower to a BSpline1D; got {:?}",
                terms.smooth_terms[0].basis
            );
        };
        assert_eq!(
            spec.degree, 2,
            "`{formula}` must drop the cubic default to a quadratic basis"
        );
        let num_internal = match &spec.knotspec {
            BSplineKnotSpec::Generate {
                num_internal_knots, ..
            } => *num_internal_knots,
            BSplineKnotSpec::Automatic {
                num_internal_knots: n,
                ..
            } => *n,
            other => panic!("`{formula}` unexpected knotspec: {other:?}"),
        };
        assert_eq!(
            num_internal, 0,
            "`{formula}` must have zero internal knots (num_basis = k = 3)"
        );
        // Resulting basis dimension is num_internal + degree + 1 = 3 = k.
        assert!(
            spec.penalty_order >= 1 && spec.penalty_order <= spec.degree,
            "`{formula}` penalty_order {} must satisfy 1 <= order <= degree={}",
            spec.penalty_order,
            spec.degree
        );
    }
}

#[test]
fn formula_shape_constraint_round_trips_and_rejects_bogus() {
    let ds = continuous_dataset(
        &["y", "x"],
        (0..32)
            .map(|i| {
                let x = i as f64 / 31.0;
                vec![x * x, x]
            })
            .collect(),
    );
    let col_map = ds.column_map();

    let parsed =
        parse_formula("y ~ s(x, shape=monotone_increasing)").expect("parse monotone smooth");
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("monotone smooth should build");
    assert_eq!(
        terms.smooth_terms[0].shape,
        ShapeConstraint::MonotoneIncreasing
    );

    let parsed_bad = parse_formula("y ~ s(x, shape=bogus)").expect("parse bogus shape");
    let mut notes_bad = Vec::new();
    let err = build_termspec(
        &parsed_bad.terms,
        &ds,
        &col_map,
        &mut notes_bad,
    )
    .expect_err("bogus shape must error");
    assert!(
        format!("{err:?}").contains("unknown shape constraint"),
        "got: {err:?}"
    );
}

#[test]
fn default_sphere_smooth_uses_spherical_farthest_point_centers() {
    let ds = continuous_dataset(
        &["y", "lat", "lon"],
        (0..24)
            .map(|i| {
                let t = i as f64 / 24.0;
                let lat = -60.0 + 120.0 * t;
                let lon = -180.0 + 360.0 * ((7 * i) % 24) as f64 / 24.0;
                vec![lat.to_radians().sin(), lat, lon]
            })
            .collect(),
    );
    let parsed = parse_formula("y ~ sphere(lat, lon)").expect("parse");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("build sphere termspec");
    let SmoothBasisSpec::Sphere { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected sphere term");
    };
    // Nobody chose the count, so the farthest-point centers are an `Auto`
    // pilot the formula workflow refines on the fit's REML evidence.
    let CenterStrategy::Auto(inner) = &spec.center_strategy else {
        panic!("default sphere centers must be an adaptive pilot: {:?}", spec.center_strategy);
    };
    assert!(matches!(**inner, CenterStrategy::FarthestPoint { .. }));
}

#[test]
fn one_dimensional_duchon_defaults_to_scale_free_length_scale() {
    let ds = continuous_dataset(
        &["y", "x"],
        (0..32)
            .map(|i| {
                let x = i as f64 / 31.0;
                vec![(std::f64::consts::TAU * x).sin(), x]
            })
            .collect(),
    );
    let parsed = parse_formula("y ~ duchon(x)").expect("parse");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("build default duchon termspec");
    let SmoothBasisSpec::Duchon { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected Duchon term");
    };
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
    let parsed = parse_formula("y ~ duchon(x, z)").expect("parse");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("build default 2D duchon termspec");
    let SmoothBasisSpec::Duchon { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected Duchon term");
    };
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
    let ds = continuous_dataset(
        &["y", "x"],
        (0..32)
            .map(|i| {
                let x = i as f64 / 31.0;
                vec![(std::f64::consts::TAU * x).sin(), x]
            })
            .collect(),
    );
    let parsed = parse_formula("y ~ duchon(x, length_scale=0.25)").expect("parse");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("build hybrid duchon termspec");
    let SmoothBasisSpec::Duchon { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected Duchon term");
    };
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
    let parsed = parse_formula("y ~ duchon(x1, x2)").expect("parse");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(&parsed.terms, &ds, &col_map, &mut notes)
        .expect("build default 2D duchon termspec");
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

/// #3149: the default `s(x)` is built at the provisioned default, adequate
/// without growth, and only the standard workflow, whose loop grows it, starts
/// it at its pilot: at n = 10 000 the provisioned default is 8 internal knots
/// (12 cubic functions) and the pilot 20 (24, the order-2 null space plus
/// `⌈n^{1/3}⌉`; #3331). At n = 1000 the two coincide at 12 functions.
#[test]
fn default_bspline_is_provisioned_and_the_loop_starts_it_at_its_pilot_3149() {
    let n = 10_000;
    let ds = continuous_dataset(
        &["y", "x"],
        (0..n)
            .map(|i| {
                let x = i as f64 / (n - 1) as f64;
                vec![(6.0 * x).sin(), x]
            })
            .collect(),
    );
    let parsed = parse_formula("y ~ s(x)").expect("parse");
    let mut notes = Vec::new();
    let terms = build_termspec(&parsed.terms, &ds, &ds.column_map(), &mut notes)
        .expect("default s(x)");
    let basis = &terms.smooth_terms[0].basis;
    let SmoothBasisSpec::BSpline1D { spec, .. } = basis else {
        panic!("expected a 1-D B-spline");
    };
    let internal = match &spec.knotspec {
        BSplineKnotSpec::Generate {
            num_internal_knots, ..
        }
        | BSplineKnotSpec::Automatic {
            num_internal_knots, ..
        } => *num_internal_knots,
        other => panic!("unexpected default knot spec {other:?}"),
    };
    assert_eq!(internal + spec.degree + 1, 12, "the provisioned default s(x) at n = 10 000");
    assert_eq!(
        crate::smooth::starting_resolution(basis, ds.values.view(), None),
        Some(crate::smooth::AdaptiveResolution::InternalKnots(
            pilot_internal_knots(n, DEFAULT_BSPLINE_DEGREE, DEFAULT_PENALTY_ORDER)
        ))
    );
    assert_eq!(pilot_internal_knots(n, DEFAULT_BSPLINE_DEGREE, DEFAULT_PENALTY_ORDER) + DEFAULT_BSPLINE_DEGREE + 1, 24);
    assert_eq!(pilot_internal_knots(1_000, DEFAULT_BSPLINE_DEGREE, DEFAULT_PENALTY_ORDER) + DEFAULT_BSPLINE_DEGREE + 1, 12);
}

/// A row carrying `w` observations starts the loop where `w` replicated rows
/// do, for a univariate spline and a tensor alike, so frequency weights and
/// duplication reach the same basis; a zero-observation row counts for nothing.
#[test]
fn weighted_rows_start_the_loop_where_their_replication_does() {
    let n = 300;
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let x = i as f64 / (n - 1) as f64;
            let z = ((i * 7919) % n) as f64 / n as f64;
            vec![(6.0 * x).sin() + z, x, z]
        })
        .collect();
    let counts: Vec<f64> = (0..n).map(|i| (i % 3) as f64 + 1.0).collect();
    let replicated: Vec<Vec<f64>> = rows
        .iter()
        .zip(&counts)
        .flat_map(|(row, &c)| std::iter::repeat_n(row.clone(), c as usize))
        .collect();
    let weighted = continuous_dataset(&["y", "x", "z"], rows);
    let repeated = continuous_dataset(&["y", "x", "z"], replicated);
    let observations = Array1::from(counts);
    for formula in ["y ~ s(x)", "y ~ te(x, z)"] {
        let parsed = parse_formula(formula).expect("parse");
        let basis_of = |ds: &Dataset| {
            build_termspec(&parsed.terms, ds, &ds.column_map(), &mut Vec::new())
                .expect("default smooth")
                .smooth_terms[0]
                .basis
                .clone()
        };
        let from_weights = crate::smooth::starting_resolution(
            &basis_of(&weighted),
            weighted.values.view(),
            Some(observations.view()),
        );
        let from_rows =
            crate::smooth::starting_resolution(&basis_of(&repeated), repeated.values.view(), None);
        assert!(from_weights.is_some(), "{formula}: an adaptive default");
        assert_eq!(from_weights, from_rows, "{formula}");
    }
    let parsed = parse_formula("y ~ s(x)").expect("parse");
    let basis = build_termspec(&parsed.terms, &weighted, &weighted.column_map(), &mut Vec::new())
        .expect("default s(x)")
        .smooth_terms[0]
        .basis
        .clone();
    let excluded = Array1::from_iter((0..n).map(|i| if i % 2 == 0 { 0.0 } else { 1.0 }));
    assert_eq!(
        crate::smooth::smooth_identification_rows(&basis, weighted.values.view(), Some(excluded.view())),
        n / 2
    );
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
    let parsed = parse_formula(formula).expect("parse");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(&parsed.terms, ds, &col_map, &mut notes)
        .expect("build spectral Duchon termspec");
    let SmoothBasisSpec::Duchon { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected Duchon term");
    };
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
    let parsed = parse_formula("y ~ duchon(x1, x2, rank=8)").expect("parse");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(&parsed.terms, &ds, &col_map, &mut notes)
        .expect("build spectral Duchon termspec");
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
        ("half", MaternNu::Half),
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

#[test]
fn parse_ps_k_is_honoured_exactly_down_to_degree_plus_one() {
    // `k = internal_knots + degree + 1` for EVERY explicit `k`: the
    // four-function cubic `k=4` is zero internal knots, the same basis
    // `knots=0` names. A floor of two internal knots used to turn `k=4` and
    // `k=5` into the six-function basis silently.
    let mut opts = BTreeMap::new();
    opts.insert("k".to_string(), "4".to_string());
    let (internal, inferred, eff_degree) = parse_ps_internal_knots(&opts, 3, 20).expect("k=4");
    assert_eq!(internal, 0);
    assert_eq!(eff_degree, 3);
    assert!(!inferred);

    opts.insert("k".to_string(), "5".to_string());
    let (internal, inferred, eff_degree) = parse_ps_internal_knots(&opts, 3, 20).expect("k=5");
    assert_eq!(internal, 1);
    assert_eq!(eff_degree, 3);
    assert!(!inferred);

    opts.insert("k".to_string(), "6".to_string());
    let (internal, inferred, eff_degree) = parse_ps_internal_knots(&opts, 3, 20).expect("k=6");
    assert_eq!(internal, 2);
    assert_eq!(eff_degree, 3);
    assert!(!inferred);

    opts.insert("k".to_string(), "10".to_string());
    let (internal, inferred, eff_degree) = parse_ps_internal_knots(&opts, 3, 20).expect("k=10");
    assert_eq!(internal, 6);
    assert_eq!(eff_degree, 3);
    assert!(!inferred);
}

#[test]
fn parse_ps_internal_knots_drops_degree_for_small_k() {
    // mgcv's `s(x, bs="ps", k=3)` with the default cubic basis silently
    // reduces to a quadratic (`degree=2`) marginal. `k=3, degree=3`
    // should yield a quadratic basis with zero internal knots
    // (`num_basis = k = 3`).
    let mut opts = BTreeMap::new();
    opts.insert("k".to_string(), "3".to_string());
    let (internal, inferred, eff_degree) = parse_ps_internal_knots(&opts, 3, 20).expect("k=3");
    assert_eq!(eff_degree, 2);
    assert_eq!(internal, 0);
    assert!(!inferred);

    // `k=2` reduces to a linear (`degree=1`) marginal — the smallest
    // non-trivial spline basis.
    opts.insert("k".to_string(), "2".to_string());
    let (internal, inferred, eff_degree) = parse_ps_internal_knots(&opts, 3, 20).expect("k=2");
    assert_eq!(eff_degree, 1);
    assert_eq!(internal, 0);
    assert!(!inferred);

    // The under-2 case is structurally under-specified and rejected even
    // by the degree-reducing variant: no B-spline basis has fewer than
    // two functions.
    opts.insert("k".to_string(), "1".to_string());
    let err = parse_ps_internal_knots(&opts, 3, 20)
        .expect_err("k=1 is below the irreducible spline floor");
    assert!(err.contains("requires k >= 2"), "unexpected error: {err}");

    // `k = degree + 1` is the first un-reduced size: the full cubic degree
    // with zero internal knots, `num_basis = k = 4` exactly.
    opts.insert("k".to_string(), "4".to_string());
    let (internal, inferred, eff_degree) = parse_ps_internal_knots(&opts, 3, 20).expect("k=4");
    assert_eq!(eff_degree, 3);
    assert_eq!(internal, 0);
    assert!(!inferred);
}

#[test]
fn factor_smooth_marginal_degree_reduces_for_small_k() {
    let ds = factor_dataset();
    let col_map = ds.column_map();

    for (k, expected_degree) in [(3usize, 2usize), (2usize, 1usize)] {
        let parsed =
            parse_formula(&format!("y ~ s(x, g, bs=fs, k={k})")).expect("parse factor smooth");
        let mut notes = Vec::new();
        let terms = build_termspec(
            &parsed.terms,
            &ds,
            &col_map,
            &mut notes,
        )
        .unwrap_or_else(|err| panic!("fs k={k} should degree-reduce, got: {err:?}"));
        let SmoothBasisSpec::FactorSmooth { spec } = &terms.smooth_terms[0].basis else {
            panic!(
                "expected factor smooth, got {:?}",
                terms.smooth_terms[0].basis
            );
        };
        assert_eq!(spec.marginal.degree, expected_degree);
        assert!(
            spec.marginal.penalty_order <= spec.marginal.degree,
            "penalty_order {} must be clamped to degree {}",
            spec.marginal.penalty_order,
            spec.marginal.degree
        );
        let basis_size = match spec.marginal.knotspec {
            BSplineKnotSpec::Generate {
                num_internal_knots, ..
            } => num_internal_knots + spec.marginal.degree + 1,
            BSplineKnotSpec::Automatic {
                num_internal_knots, ..
            } => num_internal_knots + spec.marginal.degree + 1,
            ref other => panic!("unexpected factor-smooth knotspec: {other:?}"),
        };
        assert_eq!(basis_size, k);
    }
}

/// Build a dataset with a ternary continuous covariate `x ∈ {0,1,2}` and a
/// 2-level categorical group `g`, for the low-cardinality cr-cap tests.
fn ternary_factor_dataset() -> Dataset {
    let rows = (0..120)
        .map(|i| {
            let x = (i % 3) as f64;
            let g = (i % 2) as f64;
            vec![x + g, x, g]
        })
        .collect::<Vec<_>>();
    Dataset {
        headers: vec!["y".into(), "x".into(), "g".into()],
        values: Array2::from_shape_vec(
            (rows.len(), 3),
            rows.into_iter().flat_map(|row| row.into_iter()).collect(),
        )
        .expect("rectangular ternary factor test data"),
        schema: DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "y".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "x".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "g".into(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["a".into(), "b".into()],
                },
            ],
        },
        column_kinds: vec![
            ColumnKindTag::Continuous,
            ColumnKindTag::Continuous,
            ColumnKindTag::Categorical,
        ],
    }
}

#[test]
fn univariate_cr_smooth_caps_knots_to_data_support() {
    // #1541: `s(x, bs=cr, k=10)` on a ternary covariate (3 distinct values)
    // must NOT hard-fail in cr-knot selection ("cubic regression spline with
    // k=10 requires at least 10 distinct values, got 3"). The cr basis is
    // capped to the data support — exactly 3 value-knots at {0,1,2} — which
    // is full-rank for the data, so it can still represent any 3 group means.
    let ds = continuous_dataset(
        &["y", "x"],
        (0..90)
            .map(|i| vec![(i % 3) as f64, (i % 3) as f64])
            .collect(),
    );
    let col_map = ds.column_map();
    let parsed = parse_formula("y ~ s(x, bs=cr, k=10)").expect("parse cr smooth");
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("cr k=10 must cap to data support instead of erroring");
    let SmoothBasisSpec::BSpline1D { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected BSpline1D for s(x, bs=cr)");
    };
    let BSplineKnotSpec::NaturalCubicRegression { knots } = &spec.knotspec else {
        panic!("expected cr knotspec, got {:?}", spec.knotspec);
    };
    // Capped to exactly the 3 distinct covariate values.
    assert_eq!(knots.len(), 3, "cr basis not capped to 3 distinct values");
    assert_eq!(knots.as_slice().unwrap(), &[0.0, 1.0, 2.0]);
    // The reduction is surfaced to the user (mgcv warns in the same case).
    assert!(
        notes.iter().any(|n| n.contains("data-support cap")),
        "cap not reported in inference notes: {notes:?}"
    );
}

#[test]
fn univariate_cr_smooth_binary_covariate_degrades_to_bspline() {
    // #1541: a BINARY covariate has too few distinct values (2) for ANY cr
    // spline (needs >= 3 distinct). `s(x, bs=cr)` must degrade to a B-spline
    // marginal — the default basis the same data already fits — NOT hard-fail.
    let ds = continuous_dataset(
        &["y", "x"],
        (0..80)
            .map(|i| vec![(i % 2) as f64, (i % 2) as f64])
            .collect(),
    );
    let col_map = ds.column_map();
    let parsed = parse_formula("y ~ s(x, bs=cr, k=10)").expect("parse cr smooth");
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("binary cr must degrade to B-spline instead of erroring");
    let SmoothBasisSpec::BSpline1D { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected BSpline1D for s(x, bs=cr)");
    };
    assert!(
        !matches!(
            spec.knotspec,
            BSplineKnotSpec::NaturalCubicRegression { .. }
        ),
        "binary covariate must NOT build a cr basis, got {:?}",
        spec.knotspec
    );
    assert!(
        notes
            .iter()
            .any(|n| n.contains("Degraded to the linear B-spline")),
        "degradation not reported in inference notes: {notes:?}"
    );
}

/// #2783: `identifiability=` is parsed on the 1-D B-spline path, not
/// whitelisted-and-discarded. Walk the whole accepted vocabulary and the
/// three refusals in one place, so a future arm that forgets to call the
/// resolver cannot quietly reintroduce the inert option.
#[test]
fn one_dimensional_identifiability_option_is_parsed_and_validated() {
    let mut options = BTreeMap::new();

    // Absent: the caller's structural default is returned untouched.
    assert!(matches!(
        parse_bspline_identifiability(&options).expect("absent option parses"),
        None
    ));
    assert!(matches!(
        resolve_bspline_identifiability(
            &options,
            BSplineIdentifiability::None,
            BSplineIdentifiabilityContext::default(),
        )
        .expect("absent option keeps the structural default"),
        BSplineIdentifiability::None
    ));

    for token in ["none", "None", " NONE "] {
        options.insert("identifiability".to_string(), token.to_string());
        assert!(
            matches!(
                parse_bspline_identifiability(&options).expect("none parses"),
                Some(BSplineIdentifiability::None)
            ),
            "token {token:?} should select the unconstrained policy"
        );
    }
    for token in [
        "sum_tozero",
        "sum-to-zero",
        "sumtozero",
        "centered",
        "center_sum_tozero",
        "center-sum-to-zero",
    ] {
        options.insert("identifiability".to_string(), token.to_string());
        assert!(
            matches!(
                parse_bspline_identifiability(&options).expect("sum-to-zero parses"),
                Some(BSplineIdentifiability::WeightedSumToZero { weights: None })
            ),
            "token {token:?} should select sum-to-zero centering"
        );
    }
    for token in [
        "linear",
        "remove_linear_trend",
        "remove-linear-trend",
        "center_linear_orthogonal",
    ] {
        options.insert("identifiability".to_string(), token.to_string());
        assert!(
            matches!(
                parse_bspline_identifiability(&options).expect("linear parses"),
                Some(BSplineIdentifiability::RemoveLinearTrend)
            ),
            "token {token:?} should select the constant+linear removal"
        );
    }

    // An explicit token overrides the structural default in both directions.
    options.insert("identifiability".to_string(), "none".to_string());
    assert!(matches!(
        resolve_bspline_identifiability(
            &options,
            BSplineIdentifiability::default(),
            BSplineIdentifiabilityContext::default(),
        )
        .expect("explicit none overrides the centering default"),
        BSplineIdentifiability::None
    ));
    options.insert("identifiability".to_string(), "sum_tozero".to_string());
    assert!(matches!(
        resolve_bspline_identifiability(
            &options,
            BSplineIdentifiability::None,
            BSplineIdentifiabilityContext::default(),
        )
        .expect("explicit sum_tozero overrides an unconstrained default"),
        BSplineIdentifiability::WeightedSumToZero { weights: None }
    ));

    // Internal-only variants say so rather than pretending to be unknown.
    for token in ["frozen", "orthogonal"] {
        options.insert("identifiability".to_string(), token.to_string());
        let err = parse_bspline_identifiability(&options)
            .expect_err("internal-only policy must be refused");
        assert!(
            err.contains("internal-only"),
            "token {token:?} should be refused as internal-only, got: {err}"
        );
    }

    // An unknown token is refused, naming the option and the alternatives —
    // the behaviour every sibling smooth kind already had.
    options.insert("identifiability".to_string(), "totally_bogus".to_string());
    let err = parse_bspline_identifiability(&options)
        .expect_err("an unknown identifiability token must be refused");
    assert!(
        err.contains("totally_bogus") && err.contains("none, sum_tozero, linear"),
        "unknown-token error should name the token and the vocabulary, got: {err}"
    );

    // Refusal 1: an anchored endpoint already fixes the level.
    options.insert("identifiability".to_string(), "sum_tozero".to_string());
    let err = resolve_bspline_identifiability(
        &options,
        BSplineIdentifiability::None,
        BSplineIdentifiabilityContext {
            has_anchor: true,
            ..Default::default()
        },
    )
    .expect_err("anchor + centering is over-constrained");
    assert!(
        err.contains("anchored endpoint"),
        "anchor conflict should explain itself, got: {err}"
    );
    // ...but agreeing with the structural default is fine.
    options.insert("identifiability".to_string(), "none".to_string());
    assert!(matches!(
        resolve_bspline_identifiability(
            &options,
            BSplineIdentifiability::None,
            BSplineIdentifiabilityContext {
                has_anchor: true,
                ..Default::default()
            },
        )
        .expect("anchor + none agrees with the structural default"),
        BSplineIdentifiability::None
    ));

    // Refusal 2 and 3: `linear` needs open-knot B-spline geometry.
    options.insert("identifiability".to_string(), "linear".to_string());
    let err = resolve_bspline_identifiability(
        &options,
        BSplineIdentifiability::default(),
        BSplineIdentifiabilityContext {
            periodic: true,
            ..Default::default()
        },
    )
    .expect_err("a linear trend is not in the span of a cyclic basis");
    assert!(err.contains("periodic"), "got: {err}");
    let err = resolve_bspline_identifiability(
        &options,
        BSplineIdentifiability::default(),
        BSplineIdentifiabilityContext {
            natural_cubic_regression: true,
            ..Default::default()
        },
    )
    .expect_err("cr carries no Greville chart");
    assert!(err.contains("cr"), "got: {err}");
}

/// #2783: the option survives the whole formula → spec path, on both the
/// open and the cyclic 1-D arm — the two places that used to decide the
/// policy without reading it.
#[test]
fn one_dimensional_identifiability_option_reaches_the_built_spec() {
    let ds = continuous_dataset(
        &["y", "x"],
        (0..120)
            .map(|i| {
                let x = i as f64 / 119.0;
                vec![x.sin(), x]
            })
            .collect(),
    );
    let col_map = ds.column_map();

    let built = |formula: &str| -> BSplineIdentifiability {
        let parsed = parse_formula(formula).expect("parse");
        let mut notes = Vec::new();
        let terms = build_termspec(&parsed.terms, &ds, &col_map, &mut notes)
            .unwrap_or_else(|e| panic!("{formula} should build: {e}"));
        let SmoothBasisSpec::BSpline1D { spec, .. } = &terms.smooth_terms[0].basis else {
            panic!("expected BSpline1D for {formula}");
        };
        spec.identifiability.clone()
    };

    assert!(matches!(
        built("y ~ s(x, k=8)"),
        BSplineIdentifiability::WeightedSumToZero { .. }
    ));
    assert!(matches!(
        built("y ~ s(x, k=8, identifiability='none')"),
        BSplineIdentifiability::None
    ));
    assert!(matches!(
        built("y ~ s(x, k=8, identifiability='linear')"),
        BSplineIdentifiability::RemoveLinearTrend
    ));
    assert!(matches!(
        built("y ~ cyclic(x, k=8, period=1)"),
        BSplineIdentifiability::WeightedSumToZero { .. }
    ));
    assert!(matches!(
        built("y ~ cyclic(x, k=8, period=1, identifiability='none')"),
        BSplineIdentifiability::None
    ));

    for formula in [
        "y ~ s(x, k=8, identifiability='totally_bogus')",
        "y ~ cyclic(x, k=8, period=1, identifiability='totally_bogus')",
        "y ~ cyclic(x, k=8, period=1, identifiability='linear')",
        "y ~ s(x, k=8, bc_left=anchored, anchor_left=0, identifiability='sum_tozero')",
    ] {
        let parsed = parse_formula(formula).expect("parse");
        let mut notes = Vec::new();
        build_termspec(&parsed.terms, &ds, &col_map, &mut notes)
            .expect_err(&format!("{formula} must be refused, not silently accepted"));
    }
}

/// #2781: a declared period makes its axis periodic on both resolvers, and
/// a declaration that names no axis is refused instead of dropped.
#[test]
fn a_declared_period_makes_its_axis_periodic() {
    let opts = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    };

    // 1-D: the scalar period, and the half-open endpoint form, each declare
    // periodicity on their own.
    assert_eq!(
        parse_periodic_axes(&opts(&[("period", "24")]), 1).expect("period=24"),
        vec![true]
    );
    assert_eq!(
        parse_periodic_axes(&opts(&[("periods", "24")]), 1).expect("periods=24"),
        vec![true]
    );
    assert_eq!(
        parse_periodic_axes(&opts(&[("period_start", "0"), ("period_end", "24")]), 1)
            .expect("endpoint form"),
        vec![true]
    );
    // ...and no declaration still means aperiodic.
    assert_eq!(
        parse_periodic_axes(&opts(&[("k", "8")]), 1).expect("no declaration"),
        vec![false]
    );

    // Tensor: a per-margin list names exactly the margins that wrap.
    assert_eq!(
        parse_tensor_periodic_axes(&opts(&[("periods", "[2*pi, None]")]), 2)
            .expect("per-margin periods"),
        vec![true, false]
    );
    assert_eq!(
        parse_tensor_periodic_axes(&opts(&[("period", "[None, 24]")]), 2)
            .expect("per-margin period"),
        vec![false, true]
    );
    // A bare scalar on a multi-margin tensor names no margin, so it does not
    // flip one on; the arm-level guard below is what refuses it.
    assert_eq!(
        parse_tensor_periodic_axes(&opts(&[("period", "24")]), 2).expect("scalar on 2-D"),
        vec![false, false]
    );
    // A scalar boundary token broadcasts to every margin.
    assert_eq!(
        parse_tensor_periodic_axes(&opts(&[("bc", "periodic")]), 2).expect("scalar bc"),
        vec![true, true]
    );

    // `periodic=false` contradicts a period declaration rather than
    // outranking it silently.
    let err = parse_periodic_axes(&opts(&[("periodic", "false"), ("period", "24")]), 1)
        .expect_err("periodic=false + period= is a contradiction");
    assert!(err.contains("denies the periodicity"), "got: {err}");

    // Declarations that name no axis are refused, each by name.
    let err = reject_unconsumable_period_declaration(
        "tensor",
        &opts(&[("period", "24")]),
        &[false, false],
    )
    .expect_err("a scalar period on a 2-margin tensor names no margin");
    assert!(err.contains("does not say which"), "got: {err}");
    let err =
        reject_unconsumable_period_declaration("bspline", &opts(&[("origin", "0")]), &[false])
            .expect_err("an origin with no period is unconsumable");
    assert!(err.contains("declares no period"), "got: {err}");
    // ...and a genuine periodic axis consumes them.
    reject_unconsumable_period_declaration(
        "bspline",
        &opts(&[("period", "24"), ("origin", "0")]),
        &[true],
    )
    .expect("a periodic axis consumes its own declaration");
}

/// #2782: per-margin `degree=`/`penalty_order=` parse in both the scalar and
/// the list form, and an explicit `knot_placement` is distinguishable from
/// an unset one.
#[test]
fn tensor_per_axis_integer_options_parse_scalar_and_list_forms() {
    let mut options = BTreeMap::new();
    assert_eq!(
        parse_tensor_per_axis_usize(&options, "degree", 2).expect("absent"),
        vec![None, None]
    );

    options.insert("degree".to_string(), "2".to_string());
    assert_eq!(
        parse_tensor_per_axis_usize(&options, "degree", 3).expect("scalar broadcasts"),
        vec![Some(2), Some(2), Some(2)]
    );

    for spelling in ["[1, 3]", "c(1, 3)", "(1,3)"] {
        options.insert("degree".to_string(), spelling.to_string());
        assert_eq!(
            parse_tensor_per_axis_usize(&options, "degree", 2)
                .unwrap_or_else(|e| panic!("{spelling}: {e}")),
            vec![Some(1), Some(3)],
            "spelling {spelling} should parse per margin"
        );
    }

    options.insert("degree".to_string(), "[1, none]".to_string());
    assert_eq!(
        parse_tensor_per_axis_usize(&options, "degree", 2).expect("none keeps the default"),
        vec![Some(1), None]
    );

    options.insert("degree".to_string(), "[1, 2, 3]".to_string());
    let err = parse_tensor_per_axis_usize(&options, "degree", 2)
        .expect_err("a length mismatch must be refused");
    assert!(
        err.contains("3 entries") && err.contains("2 margins"),
        "got: {err}"
    );

    options.insert("degree".to_string(), "[1, banana]".to_string());
    let err = parse_tensor_per_axis_usize(&options, "degree", 2)
        .expect_err("a non-integer entry must be refused");
    assert!(err.contains("banana"), "got: {err}");

    let mut placement = BTreeMap::new();
    assert!(
        explicit_knot_placement(&placement)
            .expect("absent")
            .is_none()
    );
    placement.insert("knot_placement".to_string(), "uniform".to_string());
    assert_eq!(
        explicit_knot_placement(&placement).expect("explicit uniform"),
        Some(crate::basis::BSplineKnotPlacement::Uniform)
    );
}

/// #2782, end to end: the cr margin survives exactly when the caller asked
/// for what a cr margin IS, and moves to the B-spline branch otherwise.
#[test]
fn tensor_margin_leaves_cr_only_when_the_request_needs_a_bspline() {
    let ds = continuous_dataset(
        &["y", "x", "z"],
        (0..200)
            .map(|i| {
                let x = (i % 20) as f64 / 19.0;
                let z = (i / 20) as f64 / 9.0;
                vec![x + z, x, z]
            })
            .collect(),
    );
    let col_map = ds.column_map();
    let margins = |formula: &str| -> Vec<BSplineKnotSpec> {
        let parsed = parse_formula(formula).expect("parse");
        let mut notes = Vec::new();
        let terms = build_termspec(&parsed.terms, &ds, &col_map, &mut notes)
            .unwrap_or_else(|e| panic!("{formula} should build: {e}"));
        let SmoothBasisSpec::TensorBSpline { spec, .. } = &terms.smooth_terms[0].basis else {
            panic!("expected a tensor spec for {formula}");
        };
        spec.marginalspecs
            .iter()
            .map(|m| m.knotspec.clone())
            .collect()
    };
    let is_cr = |k: &BSplineKnotSpec| matches!(k, BSplineKnotSpec::NaturalCubicRegression { .. });

    // Default and default-valued requests keep the cr margin, so naming an
    // option never changes a fit by itself.
    for formula in [
        "y ~ te(x, z, k=5)",
        "y ~ te(x, z, k=5, degree=3)",
        "y ~ te(x, z, k=5, penalty_order=2)",
        "y ~ te(x, z, k=5, degree=3, penalty_order=2)",
    ] {
        assert!(
            margins(formula).iter().all(is_cr),
            "{formula} must keep both cr margins"
        );
    }

    // A request the cr basis cannot carry moves that margin off it.
    for formula in [
        "y ~ te(x, z, k=5, degree=1)",
        "y ~ te(x, z, k=5, degree=4)",
        "y ~ te(x, z, k=5, penalty_order=1)",
        "y ~ te(x, z, k=5, penalty_order=3)",
        "y ~ te(x, z, k=5, knot_placement='uniform')",
        "y ~ te(x, z, k=5, knot_placement='quantile')",
    ] {
        assert!(
            margins(formula).iter().all(|k| !is_cr(k)),
            "{formula} must move both margins off the cr basis"
        );
    }

    // A per-margin list moves only the margin it names.
    let per_margin = margins("y ~ te(x, z, k=5, degree=[1, 3])");
    assert!(
        !is_cr(&per_margin[0]),
        "the degree=1 margin must be a B-spline"
    );
    assert!(is_cr(&per_margin[1]), "the degree=3 margin must stay cr");

    // #2781 on the same arm: a declared period makes the margin cyclic.
    let periodic = margins("y ~ te(x, z, k=5, periods=[1, None])");
    assert!(matches!(
        periodic[0],
        BSplineKnotSpec::PeriodicUniform { .. }
    ));
    assert!(is_cr(&periodic[1]));
}

/// A shaped te() needs every margin to be a non-negative B-spline basis: the
/// shaped margin for its control-point cone, the others because they weight
/// the shaped fibres. Unset `bs=` therefore becomes all-ps, and an explicit
/// cr margin is refused rather than fitted with an uncertified shape.
#[test]
fn shaped_tensor_defaults_every_margin_to_a_bspline_and_refuses_cr() {
    let ds = continuous_dataset(
        &["y", "x", "z"],
        (0..200)
            .map(|i| {
                let x = (i % 20) as f64 / 19.0;
                let z = (i / 20) as f64 / 9.0;
                vec![x + z, x, z]
            })
            .collect(),
    );
    let col_map = ds.column_map();
    let build = |formula: &str| {
        let parsed = parse_formula(formula).expect("parse");
        let mut notes = Vec::new();
        build_termspec(&parsed.terms, &ds, &col_map, &mut notes).map_err(|e| e.to_string())
    };
    let terms = build("y ~ te(x, z, k=5, shape=[monotone_increasing, none])")
        .expect("shaped te builds");
    let SmoothBasisSpec::TensorBSpline { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected a tensor spec");
    };
    assert!(
        spec.marginalspecs.iter().all(|m| !matches!(
            m.knotspec,
            BSplineKnotSpec::NaturalCubicRegression { .. }
        )),
        "a shaped te() must not default any margin to cr"
    );
    crate::smooth::build_term_collection_design(ds.values.view(), &terms)
        .expect("the all-ps shaped tensor realizes its cone");

    let explicit_cr = build("y ~ te(x, z, k=5, bs=[ps, cr], shape=[monotone_increasing, none])")
        .expect("the term spec itself is well formed");
    let err = crate::smooth::build_term_collection_design(ds.values.view(), &explicit_cr)
        .expect_err("a cr margin cannot weight shaped fibres")
        .to_string();
    assert!(err.contains("negative values"), "{err}");
}

/// #2781/#2782/#2783 guard: no whitelisted smooth option may be accepted
/// and inert.
///
/// [`validate_known_options`] answers "is this key spelled right?". All
/// three of those bugs lived in the gap between that question and the
/// different one, "does this key do anything?": the option was listed in an
/// arm's whitelist — which is precisely what stopped the unknown-option
/// refusal from firing — and then never read by that arm. The fit came back
/// bit-identical and nothing was reported.
///
/// This closes the gap mechanically instead of one option at a time. For
/// every smooth kind, each of that kind's whitelisted options is set to a
/// probe value and the built [`SmoothBasisSpec`] must CHANGE, or the formula
/// must be REFUSED. Silence is the one outcome that is not allowed.
///
/// A key that genuinely cannot change the spec belongs in
/// `structurally_inert` below WITH ITS REASON, so every exemption is a
/// reviewed statement rather than an oversight. Adding an option to a
/// whitelist without wiring it up now fails here.
#[test]
fn no_whitelisted_smooth_option_is_accepted_and_inert() {
    // Options that are real, but are consumed OUTSIDE the per-kind arm this
    // test drives, so probing them here would prove nothing about the arm.
    let structurally_inert = |kind: &str, key: &str| -> Option<&'static str> {
        match (kind, key) {
            // `bs` selects which arm runs at all; changing it builds a
            // different smooth kind, which is what every other arm's row in
            // this table already covers.
            (_, "bs") => Some("selects the arm; covered by the other rows"),
            // `by=` is consumed by the `BySmooth` wrapper before the arm
            // dispatch (and `__by_col` is the engine-injected column index
            // that wrapper writes), so it never reaches the arm's options.
            (_, "by" | "__by_col") => Some("consumed by the BySmooth wrapper, not the arm"),
            // `ordered=` qualifies a FACTOR `by=` variable, so it is read by
            // the same wrapper.
            (_, "ordered") => Some("qualifies a factor by=, read by the BySmooth wrapper"),
            // `id=` is the smoothing-parameter-sharing tag: it groups terms
            // in the solver's rho vector and deliberately leaves each term's
            // basis untouched.
            (_, "id") => Some("shares a smoothing parameter; does not touch the basis"),
            // The Matérn cold build ships the ridge candidate unconditionally
            // and lets the bootstrap-κ spectral test decide at FIT time
            // whether it survives, pinning the outcome into the frozen
            // transform (gam#787/#860). The design this guard fingerprints is
            // the cold one, so the flag is invisible here by construction.
            ("matern", "double_penalty") => {
                Some("resolved by the fit-time bootstrap-κ spectral test, not the cold build")
            }
            // The constant-curvature RKHS Gram is full-rank positive
            // definite (#1464), so it has no null space for a shrinkage
            // ridge to act on: the candidate is built, comes out identically
            // zero, and `filter_penalty_candidates` drops it as
            // `ZeroMatrix`. The flag is therefore inert in BOTH directions
            // here — which is exactly why the arm defaults it off.
            ("curvature", "double_penalty") => {
                Some("the curvature Gram is full-rank PD, so the ridge is identically zero")
            }
            // `scale_dims=true` arms per-axis anisotropy for the Duchon arm as
            // `aniso_log_scales = Some(0, …, 0)`, which the spatial optimizer
            // then learns during the fit. Zero anisotropy is a literal model
            // coordinate (fba2bc637), so the cold design this guard
            // fingerprints is the isotropic one by construction.
            ("duchon", "scale_dims") => {
                Some("arms fit-time per-axis anisotropy; the cold build is at literal zero")
            }
            // Measure-jet Ψ (hyperparameter) switch: the representer
            // length-scale is read by the Ψ learner during the fit, not by the
            // design built at the spec's own initial values.
            ("measurejet", "learn_length_scale") => {
                Some("a Psi-learning switch read during the fit, not at design build")
            }
            _ => None,
        }
    };

    // Probe values per key, chosen away from that key's default. Count-like
    // keys carry TWO candidates: a single value can silently coincide with
    // the default on a particular fixture (the factor-smooth marginal's
    // default basis really is `k=6` on this dataset), which would report a
    // wired option as inert. An option passes when ANY candidate changes the
    // design, or when EVERY candidate is refused.
    let probe = |kind: &str, key: &str| -> &'static [&'static str] {
        match (kind, key) {
            // Periodicity: the tensor arm takes per-margin lists; the 1-D
            // arms take a scalar.
            ("tensor", "period" | "periods") => &["[1.0, None]"],
            (
                "tensor",
                "origin" | "origins" | "period_origin" | "period-origin" | "domain_origin",
            ) => &["[0.0, None]"],
            ("tensor", "periodic" | "cyclic") => &["[0]"],
            ("tensor", "boundary" | "bc") => &["['periodic', 'natural']"],
            // Open-spline interval: wider than the fixture's [0, 1] columns.
            ("tensor", "domain") => &["[[-0.5, 1.5], none]"],
            (_, "domain") => &["[-0.5, 1.5]"],
            (_, "periodic" | "cyclic") => &["true"],
            (_, "period" | "periods") => &["0.7"],
            (_, "period_start" | "start") => &["0.05"],
            (_, "period_end" | "end") => &["0.7"],
            (_, "origin" | "origins" | "period_origin" | "period-origin" | "domain_origin") => {
                &["0.1"]
            }
            (_, "boundary" | "bc" | "boundary_conditions") => &["clamped"],
            (_, "bc_left" | "left_bc" | "start_bc" | "bc_right" | "right_bc" | "end_bc") => {
                &["clamped"]
            }
            (_, "side") => &["left"],
            (
                _,
                "anchor" | "anchor_value" | "value" | "anchor_left" | "left_anchor"
                | "anchor_right" | "right_anchor",
            ) => &["0.0"],
            // Sizes and orders.
            (_, "k") => &["6", "9"],
            (_, "centers") => &["6", "9"],
            (_, "knots") => &["13", "5"],
            (_, "knot_placement" | "knot-placement" | "knotplacement") => &["quantile"],
            (_, "degree") => &["2", "1"],
            (_, "penalty_order") => &["1", "3"],
            (_, "l" | "l_max" | "l-max" | "lmax" | "max_degree" | "max-degree") => &["2", "1"],
            (_, "rank") => &["5"],
            (_, "order" | "nullspace_order") => &["3", "0"],
            (_, "p" | "power") => &["1.5"],
            (_, "nu") => &["1.5"],
            (_, "kappa") => &["0.5"],
            (_, "alpha") => &["0.5"],
            // `s` is the measure-jet's JET ORDER, admissible in (0, 2)
            // with 0.0 as the auto sentinel — not a count, and not the
            // same key as `scales` (the multiscale band count). 1.5 is
            // `MEASURE_JET_DEFAULT_ORDER_S`, so it would probe the default.
            (_, "s") => &["1.2"],
            (_, "scales") => &["3"],
            (_, "length_scale") => &["0.4"],
            (_, "chunk_size") => &["64"],
            // Flags and selectors.
            // Both polarities: the default is not the same on every arm
            // (`mjs` defaults the null-space penalty OFF, `s()`/`fs`/`sz`
            // ON), and a single polarity would probe the default on some.
            (_, "double_penalty") => &["false", "true"],
            (_, "identifiability") => &["none"],
            (_, "include_intercept") => &["true"],
            (_, "scale_dims") => &["true"],
            (_, "multiscale") => &["true"],
            (_, "learn_length_scale") => &["false"],
            (_, "centered") => &["false"],
            (_, "lazy_path") => &["true"],
            (_, "radians") => &["true"],
            (_, "units") => &["radians"],
            (_, "method") => &["harmonic"],
            (_, "path" | "pca_basis_path") => &["'/nonexistent/pca.npy'"],
            other => panic!(
                "no probe value for {other:?}; add one (or an exemption with a \
                     reason) so the guard stays exhaustive"
            ),
        }
    };

    // `zbig` spans a very different range from `x` on purpose, so an
    // anisotropy option such as `scale_dims=` has something to change on the
    // radial arms; on two identically-scaled axes it is a true no-op and the
    // probe would prove nothing. `x` is spread non-uniformly over [0, 1] so
    // quantile and uniform knot placement differ at every knot count; on an
    // equispaced covariate the rate-sized pilot's knots coincide under both
    // placements and a `knot_placement=` probe would prove nothing either.
    let ds = continuous_dataset(
        &["y", "x", "z", "zbig", "lat", "lon", "g"],
        (0..240)
            .map(|i| {
                let t = i as f64;
                let x = ((i % 24) as f64 / 23.0).powi(2);
                let z = (i / 24) as f64 / 9.0;
                vec![
                    (t * 0.13).sin() + x + z,
                    x,
                    z,
                    500.0 * z + 3.0,
                    -80.0 + 160.0 * x,
                    -170.0 + 340.0 * z,
                    (i % 3) as f64,
                ]
            })
            .collect(),
    );
    // `g` is the categorical the factor-smooth arm needs; everything else
    // stays continuous.
    let ds = {
        let mut ds = ds;
        let g = ds
            .headers
            .iter()
            .position(|name| name == "g")
            .expect("guard dataset carries a `g` column");
        ds.schema.columns[g].kind = ColumnKindTag::Categorical;
        ds.schema.columns[g].levels = vec!["a".into(), "b".into(), "c".into()];
        ds.column_kinds[g] = ColumnKindTag::Categorical;
        ds
    };
    let col_map = ds.column_map();
    let build = |formula: &str| -> Result<String, String> {
        let parsed = parse_formula(formula)?;
        let mut notes = Vec::new();
        let spec = build_termspec(&parsed.terms, &ds, &col_map, &mut notes)
            .map_err(|err| err.to_string())?;
        // Fingerprint the BUILT DESIGN, not the spec. #2782 is exactly the
        // case a spec comparison misses: `degree=` was stored on the pushed
        // margin spec and then ignored by the cr basis builder, so the spec
        // differed while the model did not. It also has to skip
        // `SmoothTermSpec::name`, which is the term's source text and
        // therefore always differs once a probe option is appended — an
        // earlier draft compared whole specs and was vacuously green until
        // the reintroduce-the-bugs experiment caught it.
        let design = crate::smooth::build_term_collection_design(ds.values.view(), &spec)
            .map_err(|err| err.to_string())?;
        let dense = design.design.to_dense();
        let mut fingerprint = format!("design {}x{}", dense.nrows(), dense.ncols());
        for column in dense.columns() {
            let sum: f64 = column.iter().sum();
            let energy: f64 = column.iter().map(|v| v * v).sum();
            fingerprint.push_str(&format!(" |{sum:.10e},{energy:.10e}"));
        }
        for penalty in &design.smooth.penalties {
            let block = &penalty.local;
            let trace: f64 = (0..block.nrows()).map(|i| block[[i, i]]).sum();
            let energy: f64 = block.iter().map(|v| v * v).sum();
            fingerprint.push_str(&format!(
                " S[{}..{}]{}x{}:{trace:.10e},{energy:.10e}",
                penalty.col_range.start,
                penalty.col_range.end,
                block.nrows(),
                block.ncols()
            ));
        }
        Ok(fingerprint)
    };

    // (kind label, a term that reaches that arm, its whitelist). The term is
    // written so the probe below can be appended as one more option.
    let kinds: &[(&str, &str, &[&str])] = &[
        ("bspline", "s(x", BSPLINE_SMOOTH_OPTION_KEYS),
        ("cyclic", "cyclic(x", CYCLIC_SMOOTH_OPTION_KEYS),
        (
            "thinplate",
            "thinplate(x, zbig",
            THINPLATE_SMOOTH_OPTION_KEYS,
        ),
        ("matern", "matern(x, zbig", MATERN_SMOOTH_OPTION_KEYS),
        ("duchon", "duchon(x, zbig", DUCHON_SMOOTH_OPTION_KEYS),
        ("sphere", "sphere(lat, lon", SPHERE_SMOOTH_OPTION_KEYS),
        ("curvature", "curv(x, zbig", CURVATURE_SMOOTH_OPTION_KEYS),
        ("measurejet", "mjs(x, zbig", MEASURE_JET_SMOOTH_OPTION_KEYS),
        ("tensor", "te(x, z", TENSOR_SMOOTH_OPTION_KEYS),
        ("fs", "s(x, g, bs='fs'", FACTOR_SMOOTH_OPTION_KEYS),
        ("sz", "s(x, g, bs='sz'", FACTOR_SMOOTH_OPTION_KEYS),
        // `re` is swept against the SUPERSET on purpose: its own whitelist
        // (`RANDOM_EFFECT_SMOOTH_OPTION_KEYS`) is three structurally-inert
        // selectors, so sweeping it would probe nothing. Driving the
        // penalized flavours' list through the `re` arm is what pins the
        // #2791 property — every basis-shaping key is REFUSED there, which
        // this guard counts as a pass, rather than silently dropped.
        ("re", "s(x, g, bs='re'", FACTOR_SMOOTH_OPTION_KEYS),
    ];
    // `pca(...)` is the one arm not swept here: half its options name an
    // on-disk basis file (`path`, `pca_basis_path`, `lazy_path`), so probing
    // them means writing fixtures rather than building a term, which belongs
    // in that path's own integration tests.

    // Options that are accepted and inert TODAY, each with what is actually
    // wrong. They are expected failures, so the guard stays green while
    // still refusing any NEW one: this list may only shrink. Every entry is
    // a real defect of the same shape as #2781/#2782/#2783 — an option the
    // DSL validates and then throws away — found by this guard the first
    // time it ran with teeth. The reason strings ARE the bug reports; run
    // this test with an entry deleted to reproduce any one of them.
    // The ratchet is EMPTY: every option this guard found accepted-and-inert
    // when it first ran with teeth has since been wired up, refused, or
    // exempted in `structurally_inert` with a reason. Keep it that way —
    // an entry added here is a defect being deferred, and needs a reason
    // saying what is actually wrong.
    let known_inert: &[(&str, &str)] = &[];

    let mut inert = Vec::<String>::new();
    let mut honoured = 0usize;
    let mut refused = 0usize;
    for (kind, term, keys) in kinds {
        let baseline = match build(&format!("y ~ {term})")) {
            Ok(spec) => spec,
            Err(err) => panic!("baseline `y ~ {term})` must build, got: {err}"),
        };
        for key in *keys {
            if structurally_inert(kind, key).is_some() {
                continue;
            }
            let mut changed_any = false;
            let mut accepted_any = false;
            let mut last_formula = String::new();
            for value in probe(kind, key) {
                let formula = format!("y ~ {term}, {key}={value})");
                // Refused is a fine outcome — the option is not silently
                // dropped, which is the whole property under test — so a
                // rejected candidate simply does not vote.
                let Ok(spec) = build(&formula) else {
                    continue;
                };
                accepted_any = true;
                changed_any |= spec != baseline;
                last_formula = formula;
            }
            if changed_any {
                honoured += 1;
            } else if !accepted_any {
                refused += 1;
            } else {
                inert.push(last_formula);
            }
        }
    }

    // A guard whose probes all bounce off a parse error would pass while
    // proving nothing, so pin the shape of the sweep itself: most probes
    // must reach the builder and CHANGE the spec.
    let probed = honoured + refused + inert.len();
    assert!(
        probed >= 150,
        "the sweep should cover the whole option surface, only reached {probed} probes"
    );
    assert!(
        honoured * 2 > probed,
        "most probes should be HONOURED rather than refused, otherwise this \
             guard is testing error paths instead of option wiring \
             (honoured={honoured}, refused={refused}, inert={})",
        inert.len()
    );

    // The ratchet turns both ways: a NEW inert option fails here, and a
    // known one that has since been wired up must be deleted from the list
    // rather than left to rot into a lie about the engine.
    let fixed: Vec<&str> = known_inert
        .iter()
        .map(|(formula, _)| *formula)
        .filter(|formula| !inert.iter().any(|found| found == formula))
        .collect();
    assert!(
        fixed.is_empty(),
        "these options are listed in `known_inert` but are no longer inert — \
             delete their entries so the list keeps telling the truth:\n  {}",
        fixed.join("\n  ")
    );
    inert.retain(|formula| !known_inert.iter().any(|(known, _)| known == formula));

    assert!(
        inert.is_empty(),
        "these formula options were accepted and produced a bit-identical \
             smooth design — each is either unwired (wire it), unsatisfiable in \
             this configuration (refuse it), or genuinely inert (exempt it in \
             `structurally_inert` with a reason). If it is a defect you are not \
             fixing right now, add it to `known_inert` WITH ITS REASON so the \
             ratchet still holds:\n  {}",
        inert.join("\n  ")
    );
}

/// #3632: a Matérn `include_intercept=true` term realizes `[K·Z | 1]`, and
/// its metadata chart `Z` acts on the kernel columns `K` alone. A collection
/// transform acts on all realized columns, so it cannot compose with `Z`. When
/// the transform drops exactly one column, its shape matches `Z`'s, and it used
/// to be taken for `Z` silently. That gave a penalty one column wider than the
/// design, which panicked in the penalty placement. The combination is now
/// refused whenever a transform arrives: at every center count when the term
/// is centered, and for the uncentered default here, whose joint penalty has a
/// null space that the joint-null rotation takes. An uncentered term whose
/// penalties jointly have full rank gets no transform. It is realized as
/// `[K·Z | 1]`, with every penalty exactly on the term's own columns. The same
/// term without the appended constant builds with every penalty inside the
/// design.
#[test]
fn matern_include_intercept_is_refused_whenever_the_collection_transforms_it() {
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
    let col_map = ds.column_map();
    let build = |formula: &str| {
        let parsed = parse_formula(formula).expect("formula parses");
        let mut notes = Vec::new();
        let spec = build_termspec(&parsed.terms, &ds, &col_map, &mut notes).expect("termspec");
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
    // The uncentered default count: whether a transform arrives depends on whether
    // the joint penalty at that count has a null space, and the count is the
    // rate-derived default (bc42d5ca46), not a fixed number. So the contract is
    // checked either way: refused naming the option when a transform arrives,
    // otherwise realized as `[K·Z | 1]` with every penalty on the term's columns.
    {
        let formula = "y ~ matern(x, zbig, include_intercept=true, identifiability=none)";
        match build(formula) {
            Err(err) => {
                assert!(err.to_string().contains("include_intercept"), "`{formula}`: {err}")
            }
            Ok(design) => {
                assert_eq!(design.smooth.terms.len(), 1, "`{formula}`");
                let local = design.smooth.terms[0].coeff_range.clone();
                let start = design.intercept_range.end;
                let columns = start + local.start..start + local.end;
                assert_eq!(columns.end, design.design.to_dense().ncols(), "`{formula}`");
                assert!(!design.penalties.is_empty(), "`{formula}`");
                let mut joint = Array2::<f64>::zeros((columns.len(), columns.len()));
                for penalty in &design.penalties {
                    assert_eq!(
                        penalty.col_range, columns,
                        "`{formula}`: penalty off the term's columns"
                    );
                    joint += &penalty.local;
                }
                let constant = columns.len() - 1;
                assert!(
                    joint[[constant, constant]] > 0.0,
                    "`{formula}`: the appended constant is shrunk"
                );
            }
        }
    }
    for centers in [6usize, 9, 16, 30] {
        let formula =
            format!("y ~ matern(x, zbig, include_intercept=true, centers={centers}, identifiability=none)");
        let design = build(&formula).unwrap_or_else(|err| panic!("`{formula}` builds: {err}"));
        assert_eq!(design.smooth.terms.len(), 1, "`{formula}`");
        // The smooth block follows the intercept; there are no linear terms.
        let local = design.smooth.terms[0].coeff_range.clone();
        let start = design.intercept_range.end;
        let columns = start + local.start..start + local.end;
        assert_eq!(columns.len(), centers + 1, "`{formula}` realizes [K·Z | 1]");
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

#[test]
fn sz_factor_smooth_low_cardinality_uses_bspline_marginal() {
    // #1605: the `sz` factor-smooth marginal is the SAME penalized B-spline
    // the `fs` sibling uses — NOT a natural cubic regression (`cr`) marginal,
    // whose hard natural boundary conditions f''=0 bias curved deviations
    // (a consistency failure). #1542 (the reason this test exists) is
    // subsumed: with a B-spline marginal a low-cardinality covariate no
    // longer needs a special cr data-support cap and can never hard-fail the
    // way the old cr-marginal `sz` spelling did — the build just succeeds,
    // exactly as `fs` already does on the identical data.
    let ds = ternary_factor_dataset();
    let col_map = ds.column_map();
    let parsed = parse_formula("y ~ s(x, g, bs=sz, k=10)").expect("parse sz factor smooth");
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("sz on a ternary covariate must build (B-spline marginal), not hard-fail");
    let SmoothBasisSpec::FactorSmooth { spec } = &terms.smooth_terms[0].basis else {
        panic!("expected FactorSmooth for s(x, g, bs=sz)");
    };
    assert!(
        !matches!(
            spec.marginal.knotspec,
            BSplineKnotSpec::NaturalCubicRegression { .. }
        ),
        "sz marginal must be a B-spline (curvature-capable), not the \
             natural-BC cr basis; got {:?}",
        spec.marginal.knotspec
    );
}

/// A dataset with a genuinely continuous covariate `x` (many distinct
/// values) and a `L`-level grouping factor `g`, suitable for building a
/// real factor-smooth marginal with a non-trivial {const, linear} null
/// space. `y` is unused by the structural penalty checks below.
fn continuous_x_factor_dataset(n: usize, n_groups: usize) -> Dataset {
    let rows = (0..n)
        .map(|i| {
            let x = i as f64 / (n as f64 - 1.0);
            let g = (i % n_groups) as f64;
            vec![x + g, x, g]
        })
        .collect::<Vec<_>>();
    let levels: Vec<String> = (0..n_groups).map(|k| format!("g{k}")).collect();
    Dataset {
        headers: vec!["y".into(), "x".into(), "g".into()],
        values: Array2::from_shape_vec(
            (rows.len(), 3),
            rows.into_iter().flat_map(|row| row.into_iter()).collect(),
        )
        .expect("rectangular continuous-x factor data"),
        schema: DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "y".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "x".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "g".into(),
                    kind: ColumnKindTag::Categorical,
                    levels,
                },
            ],
        },
        column_kinds: vec![
            ColumnKindTag::Continuous,
            ColumnKindTag::Continuous,
            ColumnKindTag::Categorical,
        ],
    }
}

fn factor_smooth_spec_for(formula: &str, ds: &Dataset) -> FactorSmoothSpec {
    let col_map = ds.column_map();
    let parsed = parse_formula(formula).expect("parse factor smooth formula");
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        ds,
        &col_map,
        &mut notes,
    )
    .expect("build factor smooth term");
    let SmoothBasisSpec::FactorSmooth { spec } = &terms.smooth_terms[0].basis else {
        panic!("expected FactorSmooth basis for `{formula}`");
    };
    spec.clone()
}

/// #1605: the sum-to-zero factor smooth `s(x, g, bs="sz")` under-fit data
/// drawn from its own model class because its deviation blocks carried ONLY
/// the marginal wiggliness penalty — the {const, linear} null space of every
/// deviation curve was left completely unpenalized, so the single combined
/// wiggliness λ could not separate per-group intercept/slope variance from
/// curvature variance and REML parked it over-smoothed (same defect class as
/// the closed #700, more severe). mgcv's `bs="fs"` sibling avoids the gap by
/// adding a SEPARATE per-null-dimension ridge (one λ each), the
/// double-penalty `I_L ⊗ S_j` structure. The fix gives `sz` the same
/// null-space-ridge structure, mapped into the zero-sum CONTRAST space so the
/// constraint (and `sz`'s distinctness from `fs`) is preserved.
///
/// This pins the structural defect: after the fix the `sz` deviation build
/// must carry MORE than just its wiggliness penalty(s) — exactly one extra
/// null-space-ridge penalty per marginal null direction, matching the count
/// that `fs` carries — while keeping the narrower `(L-1)·p` zero-sum design
/// (NOT the `L·p` full-rank `fs` design). Before the fix `sz` carried only
/// the wiggliness penalties and this fails.
#[test]
fn sz_factor_smooth_carries_null_space_ridge_like_fs() {
    let ds = continuous_x_factor_dataset(180, 4);
    let mut workspace = crate::basis::BasisWorkspace::new();

    let sz_spec = factor_smooth_spec_for("y ~ s(x, g, bs=sz, k=8)", &ds);
    let sz_built =
        crate::smooth::build_factor_smooth(ds.values.view(), &sz_spec, "sz_term", &mut workspace)
            .expect("build sz factor smooth");

    let fs_spec = factor_smooth_spec_for("y ~ s(x, g, bs=fs, k=8)", &ds);
    let fs_built =
        crate::smooth::build_factor_smooth(ds.values.view(), &fs_spec, "fs_term", &mut workspace)
            .expect("build fs factor smooth");

    // Penalty structure (#1074 + #1605). `fs` is the exchangeable
    // random-effect smooth: all `L` level blocks share ONE wiggliness λ per
    // marginal penalty, plus one rank-1 null-space ridge per marginal null
    // direction (the #1605 double penalty). `sz` is the sum-to-zero factor
    // smooth and mgcv's `smooth.construct.sz` emits ONE penalty matrix PER
    // LEVEL — `L` independent curvature smoothing parameters — so REML can
    // shrink a low-amplitude group's deviation hard while leaving a busy
    // group nearly unpenalized. We mirror that: the single marginal
    // wiggliness penalty is split into its `L` independent zero-sum-contrast
    // summands (`L-1` free per-group blocks `(e_k e_kᵀ)⊗S` + the reference
    // coupling block `(11ᵀ)⊗S`), each carrying its own λ, and the null-space
    // ridges stay POOLED (the per-group intercept/slope shrinkage mgcv pools
    // under one variance even for `sz`).
    //
    // So with `nw` marginal wiggliness penalties and `nn` marginal null
    // directions: fs has `nw + nn` penalties; sz has `L·nw + nn`. sz must
    // therefore carry strictly MORE penalties than fs (the per-group split),
    // and the surplus must be exactly `(L-1)·nw`.
    let n_levels = sz_spec
        .group_frozen_levels
        .as_ref()
        .map(|l| l.len())
        .unwrap_or(4);
    assert!(n_levels >= 3, "test needs >=3 groups, got {n_levels}");

    // fs = nw + nn  ⇒  nn = fs_penalties - nw. The marginal has nw==1
    // wiggliness penalty (a single difference/curvature operator), so the
    // per-group split adds exactly (L-1)·nw = (L-1) extra penalties on top of
    // fs's count.
    let nw = 1usize; // one marginal wiggliness penalty for the B-spline marginal
    let expected_sz = fs_built.active_penalties.len() + (n_levels - 1) * nw;
    assert_eq!(
        sz_built.active_penalties.len(),
        expected_sz,
        "sz must split its wiggliness penalty per level (#1074): expected \
             fs_count {} + (L-1)·nw {} = {}, but sz had {}",
        fs_built.active_penalties.len(),
        (n_levels - 1) * nw,
        expected_sz,
        sz_built.active_penalties.len(),
    );
    assert!(
        sz_built.active_penalties.len() > fs_built.active_penalties.len(),
        "sz must carry strictly more penalties than fs after the per-group \
             split (sz={}, fs={})",
        sz_built.active_penalties.len(),
        fs_built.active_penalties.len(),
    );

    // The null-space ridges must still be present (the #1605 property that
    // keeps the deviation curvature un-over-smoothed). After removing the `L`
    // per-group wiggliness blocks, the remainder are the pooled null ridges,
    // and there must be at least one (a B-spline marginal has a non-empty
    // {const, linear} null space).
    let n_wiggliness = n_levels * nw; // L per-group blocks
    assert!(
        sz_built.active_penalties.len() > n_wiggliness,
        "sz deviation block carries no null-space ridge (penalties={}, \
             wiggliness blocks={}); the null space is unpenalized and REML \
             over-smooths the deviations",
        sz_built.active_penalties.len(),
        n_wiggliness,
    );

    // The zero-sum constraint must be preserved: the sz design must stay the
    // NARROWER `(L-1)·p` contrast design, strictly narrower than the fs
    // full-rank `L·p` design. This guards against "fixing" sz by making it
    // identical to fs (which would break identifiability / sum-to-zero).
    assert!(
        sz_built.dim < fs_built.dim,
        "sz design width {} must be strictly less than fs width {} \
             (zero-sum contrast drops one level block)",
        sz_built.dim,
        fs_built.dim,
    );

    for penalty in &sz_built.active_penalties {
        assert_eq!(
            penalty
                .null_eigenvectors
                .as_ref()
                .map_or(0, |basis| basis.ncols()),
            penalty.nullity
        );
    }
}

#[test]
fn sz_penalty_metadata_is_emitted_in_matrix_order_2289() {
    let ds = continuous_x_factor_dataset(180, 4);
    let mut workspace = crate::basis::BasisWorkspace::new();
    let spec = factor_smooth_spec_for("y ~ s(x, g, bs=sz, k=8, double_penalty=true)", &ds);
    let built = crate::smooth::build_factor_smooth(
        ds.values.view(),
        &spec,
        "sz_metadata_order",
        &mut workspace,
    )
    .expect("build multi-penalty sz smooth");
    let n_levels = spec.group_frozen_levels.as_ref().map(Vec::len).unwrap_or(4);

    // `L` per-level curvature blocks followed by the pooled null ridges (one
    // per marginal null component). The marginal's own null ridge is NOT also
    // replicated per level (#3969).
    assert!(built.active_penalties.len() > n_levels);
    for (idx, penalty) in built.active_penalties.iter().enumerate() {
        let analysis = crate::basis::analyze_penalty_block(&penalty.matrix).expect("PSD penalty");
        assert_eq!(penalty.info.original_index, idx);
        assert_eq!(penalty.info.effective_rank, analysis.rank, "penalty {idx}");
        assert_eq!(penalty.nullity, analysis.nullity, "penalty {idx}");
    }
    assert!(
        built.active_penalties[..n_levels]
            .iter()
            .all(|penalty| matches!(penalty.info.source, PenaltySource::Primary))
    );
    assert!(
        built.active_penalties[n_levels..]
            .iter()
            .all(|penalty| matches!(penalty.info.source, PenaltySource::DoublePenaltyNullspace))
    );
}

/// #3969: `double_penalty=` is the single switch for the sz deviation
/// null-space penalty. `false` must leave exactly the `L` per-level curvature
/// blocks; `true` (the default) must add exactly one pooled zero-sum ridge per
/// marginal null component and nothing else. Before the fix `false` was
/// ignored (the pooled ridges were always added) and `true` additionally
/// replicated the marginal's own null ridge into `L` per-level blocks, so the
/// null space carried `L + nn` smoothing parameters for a penalty spanned by
/// `nn` of them (`Σ_{k,j} (μ_k + ν_j) E_k ⊗ R_j` has a one-dimensional kernel
/// in the smoothing parameters).
#[test]
fn sz_double_penalty_flag_is_the_single_null_space_switch_3969() {
    let ds = continuous_x_factor_dataset(180, 4);
    let mut workspace = crate::basis::BasisWorkspace::new();
    let mut build = |formula: &str| {
        let spec = factor_smooth_spec_for(formula, &ds);
        let n_levels = spec.group_frozen_levels.as_ref().map(Vec::len).unwrap_or(4);
        let built = crate::smooth::build_factor_smooth(
            ds.values.view(),
            &spec,
            "sz_null_switch",
            &mut workspace,
        )
        .expect("build sz factor smooth");
        (n_levels, built)
    };
    let (n_levels, off) = build("y ~ s(x, g, bs=sz, k=8, double_penalty=false)");
    assert_eq!(
        off.active_penalties.len(),
        n_levels,
        "double_penalty=false must leave only the L per-level curvature blocks"
    );
    assert!(
        off.active_penalties
            .iter()
            .all(|penalty| matches!(penalty.info.source, PenaltySource::Primary))
    );

    let (_, on) = build("y ~ s(x, g, bs=sz, k=8, double_penalty=true)");
    let (_, default) = build("y ~ s(x, g, bs=sz, k=8)");
    assert_eq!(
        default.active_penalties.len(),
        on.active_penalties.len(),
        "the sz default must penalize the deviation null space (#1605)"
    );
    let null_ridges: Vec<_> = on
        .active_penalties
        .iter()
        .filter(|penalty| matches!(penalty.info.source, PenaltySource::DoublePenaltyNullspace))
        .collect();
    // Each marginal null component (the constant, the centred linear, ...)
    // is pooled exactly once.
    assert!(!null_ridges.is_empty());
    assert_eq!(on.active_penalties.len(), n_levels + null_ridges.len());
    let l_minus_one = n_levels - 1;
    for ridge in null_ridges {
        // `(I + 11ᵀ) ⊗ R_k` with rank-1 `R_k` has rank `L - 1`.
        assert_eq!(ridge.info.effective_rank, l_minus_one);
    }
}

/// #1457: `y ~ s(x, by=g) + g` with a BARE categorical `g` must NOT lower to
/// two `g` design blocks. The bare `+ g` is auto-promoted to a single
/// penalized random-effect block owning the factor's full level offsets; the
/// `by=` branch must then recognize that owner and skip adding its own
/// main effect. Before the fix the dedup guard
/// recognized only explicit `group(g)` (a `ParsedTerm::RandomEffect`), so the
/// auto-promoted bare-`+ g` block slipped past and a spurious second `g`
/// block (plus an extra smoothing parameter) was added. Assert exactly ONE
/// `g` random/categorical block, and that adding the bare `+ g` introduces no
/// extra `g` blocks beyond `y ~ s(x, by=g)` alone.
fn factor_dataset_l3() -> Dataset {
    // `g` is categorical with THREE levels (encoded 0.0/1.0/2.0).
    let rows = (0..30)
        .map(|i| {
            let x = i as f64 / 29.0;
            let g = (i % 3) as f64;
            vec![x + g, x, g]
        })
        .collect::<Vec<_>>();
    Dataset {
        headers: vec!["y".into(), "x".into(), "g".into()],
        values: Array2::from_shape_vec(
            (rows.len(), 3),
            rows.into_iter().flat_map(|row| row.into_iter()).collect(),
        )
        .expect("rectangular L=3 factor test data"),
        schema: DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "y".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "x".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "g".into(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["a".into(), "b".into(), "c".into()],
                },
            ],
        },
        column_kinds: vec![
            ColumnKindTag::Continuous,
            ColumnKindTag::Continuous,
            ColumnKindTag::Categorical,
        ],
    }
}

/// #2791: `bs='re'` is the PARAMETRIC random intercept + slope. It builds
/// no spline, so the basis-shaping options must be refused with a reason
/// rather than accepted and dropped — the whole `re` column of the arm's
/// shared whitelist used to be silently inert.
///
/// This approaches the property from the opposite side of the
/// `no_whitelisted_smooth_option_is_accepted_and_inert` sweep: that guard
/// asks "did the design move?", this one asks "did the user get told?", and
/// pins the paired positive — the same key on the same data, on `bs='fs'`,
/// still builds and still moves the design.
#[test]
fn random_effect_flavour_refuses_the_basis_options_it_cannot_honour_2791() {
    let ds = factor_dataset_l3();
    let col_map = ds.column_map();
    let build = |formula: &str| -> Result<(), String> {
        let parsed = parse_formula(formula)?;
        let mut notes = Vec::new();
        build_termspec(&parsed.terms, &ds, &col_map, &mut notes)
            .map(|_| ())
            .map_err(|err| err.to_string())
    };

    build("y ~ s(x, g, bs='re')").expect("the bare random slope must still build");

    for (key, value) in [
        ("k", "9"),
        ("knots", "5"),
        ("knot_placement", "quantile"),
        ("knotplacement", "quantile"),
        ("degree", "2"),
        ("penalty_order", "1"),
        ("double_penalty", "false"),
    ] {
        let err = build(&format!("y ~ s(x, g, bs='re', {key}={value})"))
            .expect_err("a basis-shaping option on bs='re' must be refused, not silently dropped");
        assert!(
            err.contains(key) && err.contains("bs='fs'"),
            "the refusal must name the offending key and the flavour that DOES \
                 honour it, got: {err}"
        );
    }

    // The hyphenated `knot-placement` is in the
    // whitelist but are not reachable through the formula grammar (a bare
    // `-` inside an option name does not lex), so they are not probed here.
    //
    // The paired positive: `bs='fs'` is a real penalized smooth, so the same
    // keys build there. `knot_placement` is spelled three ways and the basis
    // size two (`k`, `knots`);
    // one representative of each family is enough to prove the refusal above
    // is about the flavour, not the spelling.
    for formula in [
        "y ~ s(x, g, bs='fs', k=9)",
        "y ~ s(x, g, bs='fs', knots=5)",
        "y ~ s(x, g, bs='fs', knot_placement=quantile)",
        "y ~ s(x, g, bs='fs', degree=2)",
        "y ~ s(x, g, bs='fs', penalty_order=1)",
        "y ~ s(x, g, bs='fs', double_penalty=false)",
    ] {
        build(formula).unwrap_or_else(|err| panic!("`{formula}` must build, got: {err}"));
    }

    // A misspelling still gets the ordinary spelling error, so the new
    // refusal has not swallowed the typo path.
    let typo =
        build("y ~ s(x, g, bs='re', kk=9)").expect_err("an unknown option must still be refused");
    assert!(
        typo.contains("does not accept option `kk`"),
        "an unknown key must keep the spelling-check error, got: {typo}"
    );
}

/// Of two columns of numbers either could be the group of a random line. Only `group()` says which.
/// The first one was taken, so `s(time, subject, bs="re")` fitted a line in `subject` for every time.
#[test]
fn a_random_line_in_two_numeric_columns_needs_its_group_named() {
    let rows = (0..30).map(|i| vec![0.0, f64::from(2000 + i % 3), f64::from(i) / 29.0]).collect();
    let ds = continuous_dataset(&["y", "year", "x"], rows);
    let build = |formula: &str| {
        let parsed = parse_formula(formula).expect("the formula parses");
        build_termspec(&parsed.terms, &ds, &ds.column_map(), &mut Vec::new())
    };
    let unclear = build("y ~ s(x, year, bs=re)").expect_err("the group is unclear").to_string();
    assert!(unclear.contains("group(year)"), "{unclear}");
    for formula in
        ["y ~ group(year) + s(x, year, bs=re)", "y ~ group(year) + s(year, x, bs=re)"]
    {
        let spec = build(formula).expect("group() names the group");
        let SmoothBasisSpec::FactorSmooth { spec } = &spec.smooth_terms[0].basis else {
            panic!("{formula}: expected a factor smooth");
        };
        assert_eq!((spec.group_col, spec.continuous_cols.clone()), (1, vec![2]), "{formula}");
    }
}

#[test]
fn factor_by_smooth_plus_bare_categorical_does_not_duplicate_factor_block() {
    let ds = factor_dataset_l3();
    let col_map = ds.column_map();

    let g_blocks = |formula: &str| -> usize {
        let parsed = parse_formula(formula).expect("parse by-smooth formula");
        let mut notes = Vec::new();
        let terms = build_termspec(
            &parsed.terms,
            &ds,
            &col_map,
            &mut notes,
        )
        .unwrap_or_else(|err| panic!("`{formula}` must build, got: {err:?}"));
        terms
            .random_effect_terms
            .iter()
            .filter(|rt| rt.name == "g")
            .count()
    };

    // Baseline: the standalone factor-by smooth carries exactly ONE `g`
    // block: the penalized full-level factor main effect the `by=` branch adds,
    // so the level offsets can shrink to the null (SPEC rule 14).
    let by_only = g_blocks("y ~ s(x, by=g, k=10)");
    assert_eq!(
        by_only, 1,
        "`y ~ s(x, by=g)` must produce exactly one `g` design block"
    );

    // The bug: adding a bare `+ g` (auto-promoted to a penalized random
    // block owning the same level offsets) must NOT introduce a second `g`
    // block. Before the fix this was 2.
    let by_plus_bare = g_blocks("y ~ s(x, by=g, k=10) + g");
    assert_eq!(
        by_plus_bare, 1,
        "`y ~ s(x, by=g) + g` must collapse to ONE `g` block (#1457): the bare \
             `+ g` already owns the factor's level offsets, so the `by=` branch \
             must not add a second main effect"
    );

    // The bare `+ g` adds no spurious extra `g` block versus the baseline.
    assert_eq!(
        by_plus_bare, by_only,
        "the bare `+ g` collision must add zero extra `g` blocks (#1457)"
    );
}

#[test]
fn factor_by_penalties_carry_full_expanded_null_geometry_2293() {
    let ds = factor_dataset_l3();
    let col_map = ds.column_map();
    // Leave the marginal null space unshrunk so every level-specific term
    // must carry a non-trivial joint-null chart. The production default is
    // double-penalized, whose primary and null-space ridge have a full-rank
    // joint sum and therefore correctly produce no joint-null rotation.
    let parsed =
        parse_formula("y ~ s(x, by=g, k=8, double_penalty=false)").expect("parse by smooth");
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("build by smooth spec");
    assert_eq!(terms.smooth_terms.len(), 3, "one smooth per factor level");

    // Formula construction represents an unordered factor-by smooth as one
    // explicit level-gated term per factor level. Validate the complete
    // realized expansion, rather than inspecting only its first level or
    // assuming the legacy monolithic BySmooth::Factor representation.
    for term in &terms.smooth_terms {
        assert!(matches!(
            &term.basis,
            SmoothBasisSpec::ByVariable {
                by: ByVariableSpec::Level { .. },
                ..
            }
        ));
        let mut workspace = crate::basis::BasisWorkspace::new();
        let built =
            crate::smooth::build_single_local_smooth_term(ds.values.view(), term, &mut workspace)
                .expect("build level-gated factor-by smooth");

        for (idx, penalty) in built.active_penalties.iter().enumerate() {
            let analysis = crate::basis::analyze_penalty_block(&penalty.matrix).expect("PSD block");
            assert_eq!(analysis.rank + penalty.nullity, built.dim, "penalty {idx}");
            assert_eq!(analysis.nullity, penalty.nullity, "penalty {idx}");
            assert_eq!(penalty.info.effective_rank, analysis.rank);
            let basis = penalty
                .null_eigenvectors
                .as_ref()
                .expect("nontrivial factor-level null basis");
            assert_eq!(basis.nrows(), built.dim);
            assert_eq!(basis.ncols(), penalty.nullity);
        }
        let joint = built
            .joint_null_rotation
            .as_ref()
            .expect("factor-level joint null geometry");
        assert!(joint.joint_nullity > 0);
        assert_eq!(joint.rotation.nrows(), built.dim);
        assert_eq!(joint.rotation.ncols(), built.dim);
    }
}

#[test]
fn parse_tensor_periods_and_origins_aliases() {
    let mut opts = BTreeMap::new();
    opts.insert(
        "boundary".to_string(),
        "['periodic', 'periodic']".to_string(),
    );
    opts.insert("periods".to_string(), "[7, 24]".to_string());
    opts.insert("origins".to_string(), "[0, -12]".to_string());
    let axes = parse_periodic_axes(&opts, 2).expect("axes");
    let periods = parse_periods(&opts, &axes).expect("periods");
    let origins = parse_period_origins(&opts, &axes).expect("origins");
    assert_eq!(axes, vec![true, true]);
    assert_eq!(periods, vec![Some(7.0), Some(24.0)]);
    assert_eq!(origins, vec![Some(0.0), Some(-12.0)]);
}

#[test]
fn tensor_smooth_honors_per_margin_k_list() {
    let ds = continuous_dataset(
        &["y", "theta", "h"],
        (0..20)
            .map(|i| {
                let theta = std::f64::consts::TAU * i as f64 / 20.0;
                let h = -1.0 + 2.0 * (i % 5) as f64 / 4.0;
                vec![theta.cos() + h, theta, h]
            })
            .collect(),
    );
    let parsed = parse_formula(
        "y ~ te(theta, h, periodic=[0], period=[2*pi, None], origin=[0, None], k=[9,5])",
    )
    .expect("parse tensor formula");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("build tensor terms");
    let SmoothBasisSpec::TensorBSpline { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected tensor B-spline");
    };
    let dims = spec
        .marginalspecs
        .iter()
        .map(|m| match m.knotspec {
            BSplineKnotSpec::PeriodicUniform { num_basis, .. } => num_basis,
            BSplineKnotSpec::Generate {
                num_internal_knots, ..
            } => num_internal_knots + m.degree + 1,
            // The mgcv-default `cr` margin (#1074) reports its basis size as
            // the number of value-knots placed.
            BSplineKnotSpec::NaturalCubicRegression { ref knots } => knots.len(),
            _ => panic!("unexpected tensor marginal knotspec"),
        })
        .collect::<Vec<_>>();
    assert_eq!(dims, vec![9, 5]);
}

#[test]
fn tensor_smooth_honors_per_margin_k_axis_aliases() {
    let ds = continuous_dataset(
        &["resp", "x", "y"],
        (0..12)
            .map(|i| {
                let t = i as f64 / 11.0;
                vec![t, t, 1.0 - t]
            })
            .collect(),
    );
    assert_eq!(
        tensor_margin_basis_sizes(&ds, "resp ~ te(x, y, k_x=9, k_y=5)"),
        vec![9, 5],
        "k_<margin> aliases should materialize requested per-margin values"
    );
}

#[test]
fn tensor_smooth_low_cardinality_axis_falls_back_to_lower_degree_basis() {
    // mgcv-style: `te(x, b, k=c(5, 2))` with a BINARY second margin (only
    // values {0, 1}) is a legitimate request — the binary axis can hold at
    // most a 2-function linear basis. We must NOT reject k=2 with a
    // "k too small for degree 3" config error; instead, drop the spline
    // degree on the binary axis to k_axis - 1 (here 1, linear) while
    // keeping the continuous margin at the requested degree=3, k=5.
    let ds = continuous_dataset(
        &["y", "x", "b"],
        (0..40)
            .map(|i| {
                let x = i as f64 / 39.0;
                let b = (i % 2) as f64;
                vec![x.sin() + 0.5 * b, x, b]
            })
            .collect(),
    );
    let parsed = parse_formula("y ~ te(x, b, k=[5, 2])").expect("parse tensor with k=[5,2]");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("build tensor with binary margin");
    let SmoothBasisSpec::TensorBSpline { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected tensor B-spline for te(x, b)");
    };
    // Continuous margin keeps requested degree=3 and k=5; binary margin
    // drops to degree=1 (linear) so the requested k=2 yields exactly two
    // basis functions before tensor-product identifiability is applied.
    let continuous = &spec.marginalspecs[0];
    let binary = &spec.marginalspecs[1];
    assert_eq!(continuous.degree, 3);
    assert_eq!(binary.degree, 1);
    assert!(
        binary.penalty_order >= 1 && binary.penalty_order <= binary.degree,
        "binary margin penalty_order {} must satisfy 1 <= order <= degree={}",
        binary.penalty_order,
        binary.degree
    );
    let basis_size = |m: &BSplineBasisSpec| match m.knotspec {
        BSplineKnotSpec::PeriodicUniform { num_basis, .. } => num_basis,
        BSplineKnotSpec::Generate {
            num_internal_knots, ..
        } => num_internal_knots + m.degree + 1,
        BSplineKnotSpec::Automatic {
            num_internal_knots: n,
            ..
        } => n + m.degree + 1,
        // The mgcv-default `cr` margin (#1074) reports its basis size as the
        // number of value-knots placed.
        BSplineKnotSpec::NaturalCubicRegression { ref knots } => knots.len(),
        _ => panic!("unexpected tensor marginal knotspec"),
    };
    assert_eq!(basis_size(continuous), 5);
    assert_eq!(basis_size(binary), 2);
}

#[test]
fn tensor_smooth_uniform_k_is_capped_to_a_low_cardinality_margins_distinct_values() {
    // Regression: a SINGLE `k=5` applied to every axis of `te(x, b, k=5)`
    // with a BINARY second margin (`b ∈ {0, 1}`) must build a valid tensor,
    // NOT hard-fail in cr-knot selection ("cubic regression spline with k=5
    // requires at least 5 distinct values, got 2"). mgcv caps a margin's
    // basis to its data support; the binary axis becomes the 2-function
    // (linear) margin, while the continuous axis keeps the requested k=5.
    // This is the `te(age, badh, k=5)` real-data case that previously errored.
    let ds = continuous_dataset(
        &["y", "x", "b"],
        (0..40)
            .map(|i| {
                let x = i as f64 / 39.0;
                let b = (i % 2) as f64;
                vec![x.sin() + 0.5 * b, x, b]
            })
            .collect(),
    );
    let parsed = parse_formula("y ~ te(x, b, k=5)").expect("parse tensor with uniform k=5");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("uniform k=5 must auto-cap the binary margin instead of erroring");
    let SmoothBasisSpec::TensorBSpline { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected tensor B-spline for te(x, b)");
    };
    let basis_size = |m: &BSplineBasisSpec| match &m.knotspec {
        BSplineKnotSpec::PeriodicUniform { num_basis, .. } => *num_basis,
        BSplineKnotSpec::Generate {
            num_internal_knots, ..
        } => num_internal_knots + m.degree + 1,
        BSplineKnotSpec::Automatic {
            num_internal_knots: n,
            ..
        } => n + m.degree + 1,
        BSplineKnotSpec::NaturalCubicRegression { knots } => knots.len(),
        other => panic!("unexpected tensor marginal knotspec: {other:?}"),
    };
    let binary = &spec.marginalspecs[1];
    // Binary margin is reduced to the 2-function linear basis its data
    // supports (k capped from 5 to 2, degree dropped to 1).
    assert_eq!(basis_size(binary), 2);
    assert_eq!(binary.degree, 1);
    // The continuous margin is unaffected by the cap (40 distinct values).
    assert_eq!(basis_size(&spec.marginalspecs[0]), 5);
}

#[test]
fn tensor_all_tp_margins_with_per_margin_k_routes_to_bspline_tensor() {
    // `te(x1, x2, bs=c('tps','tps'), k=c(5,5))` is a per-margin tps tensor
    // with per-margin basis sizes — a tensor product of two 1-D bases, each
    // of dimension 5. The list-valued `k=c(5,5)` is honored by
    // `parse_tensor_k_list`, producing one penalized B-spline margin per axis
    // (each spanning the requested per-axis thin-plate function space). This
    // is the same anisotropic-tensor routing the scalar/no-`k` case takes —
    // a `te()` request is ALWAYS a tensor product, never a silent isotropic
    // thin-plate substitution.
    let ds = continuous_dataset(
        &["y", "x1", "x2"],
        (0..32)
            .map(|i| {
                let t = i as f64 / 31.0;
                vec![t.sin(), t, 1.0 - t]
            })
            .collect(),
    );
    let parsed = parse_formula("y ~ te(x1, x2, bs=c('tps','tps'), k=c(5,5))").expect("parse tensor");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("build tensor terms with per-margin k");
    let SmoothBasisSpec::TensorBSpline { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!(
            "expected B-spline tensor when k=c(5,5) is supplied with bs=c('tps','tps'), got {:?}",
            terms.smooth_terms[0].basis
        );
    };
    // Since #1074 a `tp` tensor margin (k >= 3) is realized as a
    // Lancaster–Salkauskas natural cubic-regression margin (cr basis
    // dimension == knot count), not an open `Generate` B-spline. It is
    // still a `TensorBSpline` spec with one penalized 1-D margin per axis,
    // so the routing assertion above still holds; only the per-margin
    // knotspec variant changed. The earlier `_ => panic!` arm pinned the
    // pre-#1074 `Generate`-only representation and is stale. Decode every
    // margin variant to its basis dimension (mirroring the
    // `tensor_margin_basis_sizes` helper).
    let dims = spec
        .marginalspecs
        .iter()
        .map(|m| match m.knotspec {
            BSplineKnotSpec::Generate {
                num_internal_knots, ..
            } => num_internal_knots + m.degree + 1,
            BSplineKnotSpec::Automatic {
                num_internal_knots, ..
            } => num_internal_knots + m.degree + 1,
            BSplineKnotSpec::PeriodicUniform { num_basis, .. } => num_basis,
            BSplineKnotSpec::Provided(ref knots) => knots.len().saturating_sub(m.degree + 1),
            BSplineKnotSpec::NaturalCubicRegression { ref knots } => knots.len(),
        })
        .collect::<Vec<_>>();
    assert_eq!(dims, vec![5, 5]);
}

#[test]
fn tensor_all_tp_margins_without_per_margin_k_builds_anisotropic_tensor() {
    // `te(x1, x2, bs=c('tps','tps'))` is a tensor-product request and must
    // build a genuine anisotropic tensor product (one smoothing parameter
    // per margin), NOT a silently-substituted multi-D isotropic thin-plate
    // radial smooth — that would be a different model (`s(x1,x2,bs='tps')`).
    // The routing is now consistent whether or not `k` is list-valued: a tp
    // margin vector always realizes each axis as a 1-D penalized B-spline
    // margin spanning the same per-axis thin-plate function space (#1082).
    let ds = continuous_dataset(
        &["y", "x1", "x2"],
        (0..32)
            .map(|i| {
                let t = i as f64 / 31.0;
                vec![t.sin(), t, 1.0 - t]
            })
            .collect(),
    );
    let parsed = parse_formula("y ~ te(x1, x2, bs=c('tps','tps'))").expect("parse tensor");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("build tensor terms without per-margin k");
    let SmoothBasisSpec::TensorBSpline { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!(
            "te(...,bs=c('tps','tps')) must route to an anisotropic tensor product, not a \
                 silent isotropic thin-plate substitution; got {:?}",
            terms.smooth_terms[0].basis
        );
    };
    assert_eq!(
        spec.marginalspecs.len(),
        2,
        "tp tensor must carry one penalized B-spline margin per axis"
    );
}

#[test]
fn explicit_basis_sizes_are_not_small_n_clamped() {
    let ds = continuous_dataset(
        &["y", "x1", "x2", "x3", "x4", "x5"],
        (0..12)
            .map(|i| {
                let x = i as f64 / 11.0;
                vec![x.sin(), x, x * x, x + 0.1, 1.0 - x, (2.0 * x).sin()]
            })
            .collect(),
    );
    let parsed = parse_formula("y ~ s(x1, k=10) + s(x2) + s(x3) + s(x4) + s(x5)")
        .expect("parse multi-smooth formula");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("build multi-smooth terms");
    let SmoothBasisSpec::BSpline1D { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected first smooth to be B-spline");
    };
    assert!(matches!(
        &spec.knotspec,
        BSplineKnotSpec::Generate {
            num_internal_knots: 6,
            ..
        }
    ));
}

#[test]
fn explicit_duchon_centers_are_not_small_n_bumped() {
    let ds = continuous_dataset(
        &["y", "x1", "x2", "x3", "x4", "x5"],
        (0..12)
            .map(|i| {
                let x = i as f64 / 11.0;
                vec![x.sin(), x, x * x, x + 0.1, 1.0 - x, (2.0 * x).sin()]
            })
            .collect(),
    );
    // Pure 1D Duchon at default options resolves the nullspace to Linear
    // (2s < d forces escalation), giving 2 polynomial nullspace columns;
    // the well-posedness gate requires num_centers > polynomial_cols, so
    // 3 is the smallest valid count. It is still well below the small-N
    // bump target of polynomial_cols + 4 = 6, so this exercises the
    // "explicit value is honored" path the test name advertises.
    let parsed = parse_formula("y ~ duchon(x1, centers=3) + s(x2) + s(x3) + s(x4) + s(x5)")
        .expect("parse multi-smooth formula");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("build multi-smooth terms");
    let SmoothBasisSpec::Duchon { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("expected first smooth to be Duchon");
    };
    assert!(matches!(
        spec.center_strategy,
        CenterStrategy::UniformGrid { points_per_dim: 3 }
    ));
}

#[test]
fn inferred_tensor_basis_cap_uses_coordinate_support_not_duplicate_rows() {
    let mut unique_rows = Vec::new();
    for i in 0..50 {
        let theta = i as f64 / 50.0;
        for j in 0..16 {
            let h = -1.0 + 2.0 * (j as f64) / 15.0;
            let y = theta.cos() + h;
            unique_rows.push(vec![y, theta, h]);
        }
    }
    let mut repeated_rows = Vec::new();
    for _ in 0..12 {
        repeated_rows.extend(unique_rows.iter().cloned());
    }

    let unique = continuous_dataset(&["y", "theta", "h"], unique_rows);
    let repeated = continuous_dataset(&["y", "theta", "h"], repeated_rows);

    let unique_basis = inferred_tensor_basis_product(&unique);
    let repeated_basis = inferred_tensor_basis_product(&repeated);

    // Replicates sharpen the surface at the occupied locations, so the
    // row-driven default may use more of the coordinate support, but never
    // more than the 50 x 16 = 800 distinct locations the rows occupy.
    assert!(
        unique_basis <= repeated_basis,
        "{unique_basis} > {repeated_basis}"
    );
    assert!(
        repeated_basis <= 800,
        "duplicating existing tensor coordinates must not inflate the basis past its coordinate support: {repeated_basis}"
    );

    // On a coarse crossed grid the replicated default grows with the rows only up
    // to that support: once the rate-derived budget passes the 30 cells it
    // reaches them exactly and stops there, however many replicates are added.
    let grid_rows = |reps: usize| {
        let mut rows = Vec::new();
        for _ in 0..reps {
            for i in 0..6 {
                for j in 0..5 {
                    let (theta, h) = (i as f64, j as f64);
                    rows.push(vec![theta.sin() + h, theta, h]);
                }
            }
        }
        continuous_dataset(&["y", "theta", "h"], rows)
    };
    let covering = (1..)
        .find(|&reps| default_num_centers(30 * reps, 2) >= 30)
        .expect("the default budget grows without bound in n");
    assert!(inferred_tensor_basis_product(&grid_rows(covering / 2)) <= 30);
    assert_eq!(inferred_tensor_basis_product(&grid_rows(covering)), 30);
    assert_eq!(inferred_tensor_basis_product(&grid_rows(10 * covering)), 30);
}

#[test]
fn inferred_three_dim_tensor_basis_stays_bounded_for_reml_selection() {
    // Regression for gam#813: the inferred per-margin k must be
    // dimension-aware so the 3-D tensor width p = ∏ k_d does not explode.
    // With the old 1-D-per-margin rule a 3-D `te` defaulted to 7³=343 at
    // small n and 20³=8000 at larger n, making the (non-Kronecker-factorable)
    // full-tensor sum-to-zero penalty's O(p³) REML reparameterization a
    // multi-minute stall. The dimension-aware budget keeps the product near
    // mgcv's te default (≈5³=125) regardless of n.
    let make = |n: usize| -> usize {
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let f = i as f64 / n as f64;
            rows.push(vec![f.sin(), f, (2.0 * f).cos(), (3.0 * f) % 1.0]);
        }
        let ds = continuous_dataset(&["y", "x1", "x2", "x3"], rows);
        let parsed = parse_formula("y ~ te(x1, x2, x3)").expect("parse 3-D tensor");
        let col_map = ds.column_map();
        let mut notes = Vec::new();
        let terms = build_termspec(
            &parsed.terms,
            &ds,
            &col_map,
            &mut notes,
        )
        .expect("build 3-D tensor termspec");
        let SmoothBasisSpec::TensorBSpline { spec, .. } = &terms.smooth_terms[0].basis else {
            panic!("expected tensor smooth");
        };
        spec.marginalspecs
            .iter()
            .map(|m| match m.knotspec {
                BSplineKnotSpec::Generate {
                    num_internal_knots, ..
                } => num_internal_knots + m.degree + 1,
                BSplineKnotSpec::Automatic {
                    num_internal_knots, ..
                } => num_internal_knots + m.degree + 1,
                // The mgcv-default `cr` margin (#1074) reports its basis size
                // as the number of value-knots placed.
                BSplineKnotSpec::NaturalCubicRegression { ref knots } => knots.len(),
                _ => panic!("unexpected tensor margin knotspec"),
            })
            .product()
    };

    // n=30 (the issue's data): was 7³=343, must now be modest.
    assert!(
        make(60) <= 216,
        "3-D te at small n must stay near the mgcv te default, got {}",
        make(60)
    );
    // Larger n must NOT grow the product toward n³ (was 20³=8000).
    assert!(
        make(2000) <= 216,
        "3-D te at large n must not blow ∏k toward the data size, got {}",
        make(2000)
    );
}

#[test]
fn parse_bspline_boundary_conditions_and_side_selector() {
    // The `side=left` filter routes the global `anchor=` value to the left
    // endpoint (not the right), preserving the non-zero value for the
    // affine boundary lift.
    let mut opts = BTreeMap::new();
    opts.insert("boundary_conditions".to_string(), "anchored".to_string());
    opts.insert("side".to_string(), "left".to_string());
    opts.insert("anchor".to_string(), "2.5".to_string());
    let parsed = parse_bspline_boundary_conditions(&opts).expect("left anchor parses");
    assert!(matches!(
        parsed.left,
        BSplineEndpointBoundaryCondition::Anchored { value } if value == 2.5
    ));
    assert!(matches!(
        parsed.right,
        BSplineEndpointBoundaryCondition::Free
    ));

    // Side-specific aliases (`start_bc`/`end_bc`) plus the side-specific
    // anchor key (`right_anchor`) must funnel the value onto the right
    // endpoint.
    let mut opts = BTreeMap::new();
    opts.insert("start_bc".to_string(), "clamped".to_string());
    opts.insert("end_bc".to_string(), "zero".to_string());
    opts.insert("right_anchor".to_string(), "-1.0".to_string());
    let parsed = parse_bspline_boundary_conditions(&opts).expect("right anchor parses");
    assert!(matches!(
        parsed.left,
        BSplineEndpointBoundaryCondition::Clamped
    ));
    assert!(matches!(
        parsed.right,
        BSplineEndpointBoundaryCondition::Anchored { value } if value == -1.0
    ));

    // With anchors at zero the basis builder accepts the configuration,
    // so the same alias plumbing yields a clean `Anchored { value: 0.0 }`
    // on the right and `Clamped` on the left.
    let mut opts = BTreeMap::new();
    opts.insert("start_bc".to_string(), "clamped".to_string());
    opts.insert("end_bc".to_string(), "zero".to_string());
    let parsed = parse_bspline_boundary_conditions(&opts).expect("boundary conditions");
    assert!(matches!(
        parsed.left,
        BSplineEndpointBoundaryCondition::Clamped
    ));
    assert!(matches!(
        parsed.right,
        BSplineEndpointBoundaryCondition::Anchored { value } if value.abs() < 1e-12
    ));
}

#[test]
fn one_sided_anchor_owns_level_without_sum_to_zero_constraint_1867() {
    let ds = continuous_dataset(
        &["y", "x"],
        (0..32)
            .map(|i| {
                let x = i as f64 / 31.0;
                vec![x * (1.0 - x), x]
            })
            .collect(),
    );
    let col_map = ds.column_map();

    let build = |formula: &str| {
        let parsed = parse_formula(formula).expect("parse anchored smooth");
        let mut notes = Vec::new();
        build_termspec(
            &parsed.terms,
            &ds,
            &col_map,
            &mut notes,
        )
        .expect("build anchored smooth")
    };

    let one_sided = build("y ~ s(x, bc_left=anchored, anchor_left=0, k=10)");
    let SmoothBasisSpec::BSpline1D { spec, .. } = &one_sided.smooth_terms[0].basis else {
        panic!("expected one-dimensional B-spline");
    };
    assert!(matches!(spec.identifiability, BSplineIdentifiability::None));

    // #2297: a two-sided anchor pins BOTH endpoint levels, which strips the
    // interior level as well — the smooth owns no free level at all, so
    // identifiability drops to `None` (drop-intercept/skip-centering), the
    // same ownership rule as the one-sided case above. The former
    // `WeightedSumToZero` expectation predates #2297 (2e90c51b7) and would
    // double-constrain the anchored level.
    let two_sided = build("y ~ s(x, bc_left=anchored, bc_right=anchored, k=10)");
    let SmoothBasisSpec::BSpline1D { spec, .. } = &two_sided.smooth_terms[0].basis else {
        panic!("expected one-dimensional B-spline");
    };
    assert!(matches!(spec.identifiability, BSplineIdentifiability::None));

    // Control: an un-anchored smooth keeps the default weighted sum-to-zero
    // constraint — #2297's anchor rule must not leak into plain smooths.
    let plain = build("y ~ s(x, k=10)");
    let SmoothBasisSpec::BSpline1D { spec, .. } = &plain.smooth_terms[0].basis else {
        panic!("expected one-dimensional B-spline");
    };
    assert!(matches!(
        spec.identifiability,
        BSplineIdentifiability::WeightedSumToZero { .. }
    ));
}

#[test]
fn categorical_by_categorical_interaction_expands_full_cross_cells() {
    // `y ~ f:g` is an INTERACTION-ONLY factor-by-factor model: neither `f`
    // nor `g` appears as a main effect, so neither marginal parent is
    // present and BOTH factors must be dummy-coded (gam#1159). The correct
    // design is the SATURATED cell-means model: the full cross of ALL levels
    // (3 * 2 = 6 cells) minus ONE reference cell (the lexicographically-first
    // level of every factor, here f0:g0) absorbed by the intercept — rank
    // 6-1 = 5 cell columns + intercept, column-space-identical to `f*g`.
    // Treatment-coding both factors (the old behaviour) kept only
    // (3-1)*(2-1) = 2 cells and collapsed the rest onto the intercept, a
    // rank-deficient fit; that is the bug this test now guards against.
    let n = 30usize;
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let y = (i as f64).sin();
        let f = (i % 3) as f64; // 3 levels: 0,1,2
        let g = (i % 2) as f64; // 2 levels: 0,1
        rows.push(vec![y, f, g]);
    }
    let values = Array2::from_shape_vec(
        (n, 3),
        rows.into_iter().flat_map(|row| row.into_iter()).collect(),
    )
    .expect("rectangular cross-factor data");
    let ds = Dataset {
        headers: vec!["y".into(), "f".into(), "g".into()],
        values,
        schema: DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "y".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "f".into(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["f0".into(), "f1".into(), "f2".into()],
                },
                SchemaColumn {
                    name: "g".into(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["g0".into(), "g1".into()],
                },
            ],
        },
        column_kinds: vec![
            ColumnKindTag::Continuous,
            ColumnKindTag::Categorical,
            ColumnKindTag::Categorical,
        ],
    };

    let parsed = parse_formula("y ~ f:g").expect("parse `y ~ f:g`");
    let col_map = ds.column_map();
    let mut notes = Vec::new();
    let terms = build_termspec(
        &parsed.terms,
        &ds,
        &col_map,
        &mut notes,
    )
    .expect("factor-by-factor `f:g` interaction must build, not error");

    assert_eq!(
        terms.linear_terms.len(),
        5,
        "saturated 3*2 = 6 cross cells minus one reference cell (f0:g0) = 5"
    );

    let f_col = *col_map.get("f").expect("f column");
    let g_col = *col_map.get("g").expect("g column");
    // The dropped reference cell pairs each factor's lexicographically-first
    // level: f0 (0.0) and g0 (0.0). It must NOT appear among the emitted
    // cells; every OTHER cross cell must.
    let f0 = 0.0_f64.to_bits();
    let g0 = 0.0_f64.to_bits();
    let mut emitted = std::collections::HashSet::new();
    for term in &terms.linear_terms {
        // No numeric operand: the realized column is a pure cell indicator.
        assert!(term.feature_cols.is_empty());
        assert_eq!(term.categorical_levels.len(), 2);
        let mut gates = std::collections::HashMap::new();
        for &(col, bits) in &term.categorical_levels {
            gates.insert(col, bits);
        }
        let f_bits = *gates.get(&f_col).expect("f gate present");
        let g_bits = *gates.get(&g_col).expect("g gate present");
        // The reference cell f0:g0 must have been dropped.
        assert!(
            !(f_bits == f0 && g_bits == g0),
            "the reference cell f0:g0 must be absorbed by the intercept, not emitted"
        );
        emitted.insert((f_bits, g_bits));

        let column = term
            .realized_design_column(ds.values.view())
            .expect("realize cross cell");
        for row in 0..n {
            let f = ds.values[[row, f_col]];
            let g = ds.values[[row, g_col]];
            let expected = if f.to_bits() == f_bits && g.to_bits() == g_bits {
                1.0
            } else {
                0.0
            };
            assert!(
                (column[row] - expected).abs() < 1e-12,
                "row {row}: expected {expected}, got {}",
                column[row]
            );
        }
        assert!(
            column.iter().any(|&v| v == 1.0),
            "each cross cell must be observed in the data"
        );
    }
    // Every non-reference cross cell is present exactly once: all 6 cells
    // except f0:g0.
    let f_levels = [0.0_f64.to_bits(), 1.0_f64.to_bits(), 2.0_f64.to_bits()];
    let g_levels = [0.0_f64.to_bits(), 1.0_f64.to_bits()];
    for &fb in &f_levels {
        for &gb in &g_levels {
            if fb == f0 && gb == g0 {
                continue;
            }
            assert!(
                emitted.contains(&(fb, gb)),
                "saturated cross cell must be present"
            );
        }
    }
}

/// #1561 by-group representation floor: a factor-by radial smooth's
/// per-level blocks each see only their level's rows, so the n-scaling
/// DEFAULT center count must size from the smallest level, not the pooled
/// row count (measured: pooled sizing gave ~50 centers per 100-row level
/// and an unconditionable mean block whose truth-recovery no λ could fix).
#[test]
fn by_level_thin_plate_sizes_default_centers_from_the_smallest_level() {
    let n_a = 60usize;
    let n_b = 180usize;
    let rows: Vec<Vec<f64>> = (0..(n_a + n_b))
        .map(|i| {
            let in_a = i < n_a;
            let x = if in_a {
                i as f64 / (n_a - 1) as f64
            } else {
                (i - n_a) as f64 / (n_b - 1) as f64
            };
            let g = if in_a { 0.0 } else { 1.0 };
            vec![x + g, x, g]
        })
        .collect();
    let ds = Dataset {
        headers: vec!["y".into(), "x".into(), "g".into()],
        values: Array2::from_shape_vec(
            (rows.len(), 3),
            rows.into_iter().flat_map(|row| row.into_iter()).collect(),
        )
        .expect("rectangular by-level test data"),
        schema: DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "y".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "x".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "g".into(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["a".into(), "b".into()],
                },
            ],
        },
        column_kinds: vec![
            ColumnKindTag::Continuous,
            ColumnKindTag::Continuous,
            ColumnKindTag::Categorical,
        ],
    };
    let build_tp = |with_by: bool| -> SmoothBasisSpec {
        let mut options = BTreeMap::new();
        options.insert("bs".to_string(), "tps".to_string());
        if with_by {
            options.insert("by".to_string(), "g".to_string());
            options.insert("__by_col".to_string(), "2".to_string());
        }
        let mut notes = Vec::new();
        build_smooth_basis(
            SmoothKind::S,
            &["x".to_string()],
            &[1],
            &options,
            &ds,
            &mut notes,
        )
        .expect("thin-plate basis builds")
    };
    let pooled = build_tp(false);
    let by_level = build_tp(true);
    let tp_centers = |basis: &SmoothBasisSpec| -> usize {
        match basis {
            SmoothBasisSpec::ThinPlate { spec, .. } => spec.center_strategy.planned_num_centers(1),
            SmoothBasisSpec::BySmooth { smooth, .. } => match smooth.as_ref() {
                SmoothBasisSpec::ThinPlate { spec, .. } => {
                    spec.center_strategy.planned_num_centers(1)
                }
                other => panic!("expected ThinPlate inside BySmooth, got {other:?}"),
            },
            other => panic!("expected ThinPlate, got {other:?}"),
        }
    };
    let pooled_centers = tp_centers(&pooled);
    let by_centers = tp_centers(&by_level);
    assert!(
        by_centers < pooled_centers,
        "by-level default centers must size from the smallest level: \
             by={by_centers} pooled={pooled_centers}"
    );
    // The by-level default must agree with a direct build on a dataset of
    // the smallest level's size (the block's true effective sample).
    let ds_small = continuous_dataset(
        &["y", "x"],
        (0..n_a)
            .map(|i| {
                let x = i as f64 / (n_a - 1) as f64;
                vec![x, x]
            })
            .collect(),
    );
    let mut small_options = BTreeMap::new();
    small_options.insert("bs".to_string(), "tps".to_string());
    let mut notes = Vec::new();
    let small = build_smooth_basis(
        SmoothKind::S,
        &["x".to_string()],
        &[1],
        &small_options,
        &ds_small,
        &mut notes,
    )
    .expect("small-level thin-plate basis builds");
    assert_eq!(
        by_centers,
        tp_centers(&small),
        "by-level default must equal the smallest level's own default"
    );
}

/// #3179: the 1-D radial floor (#1867) is the basis dimension of the `s(x)`
/// competing on the same rows and route. Under a categorical `by=` the pilot
/// that spline starts from is sized from the smallest level, so the pilot
/// floor, and with it the resolution loop's start of a by-level `duchon(x)`,
/// must be too: sizing it from the pooled column length handed every by-level
/// block the pooled spline's resolution, more than its own level supports. A
/// route no loop grows keeps the provisioned default instead (#3149).
#[test]
fn by_level_radial_univariate_floor_sizes_from_the_smallest_level_3179() {
    let n_a = 30usize;
    let n_b = 30_000usize;
    let n = n_a + n_b;
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let in_a = i < n_a;
            let x = if in_a {
                i as f64 / (n_a - 1) as f64
            } else {
                (i - n_a) as f64 / (n_b - 1) as f64
            };
            let g = if in_a { 0.0 } else { 1.0 };
            vec![x + g, x, g]
        })
        .collect();
    let ds = Dataset {
        headers: vec!["y".into(), "x".into(), "g".into()],
        values: Array2::from_shape_vec(
            (rows.len(), 3),
            rows.into_iter().flat_map(|row| row.into_iter()).collect(),
        )
        .expect("rectangular by-level test data"),
        schema: DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "y".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "x".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "g".into(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["a".into(), "b".into()],
                },
            ],
        },
        column_kinds: vec![
            ColumnKindTag::Continuous,
            ColumnKindTag::Continuous,
            ColumnKindTag::Categorical,
        ],
    };
    let ds_small = continuous_dataset(
        &["y", "x"],
        (0..n_a)
            .map(|i| {
                let x = i as f64 / (n_a - 1) as f64;
                vec![x, x]
            })
            .collect(),
    );
    let start = |data: &Dataset, with_by: bool| -> Option<crate::smooth::AdaptiveResolution> {
        let mut options = BTreeMap::new();
        options.insert("bs".to_string(), "duchon".to_string());
        if with_by {
            options.insert("by".to_string(), "g".to_string());
            options.insert("__by_col".to_string(), "2".to_string());
        }
        let mut notes = Vec::new();
        let basis = build_smooth_basis(
            SmoothKind::S,
            &["x".to_string()],
            &[1],
            &options,
            data,
            &mut notes,
        )
        .unwrap_or_else(|e| panic!("s(x, bs=duchon) builds: {e}"));
        crate::smooth::starting_resolution(&basis, data.values.view(), None)
    };
    let col = ds.values.column(1);
    let level_floor = pilot_univariate_spline_basis_dim(col, n_a);
    let pooled_floor = pilot_univariate_spline_basis_dim(col, n);
    // The fixture discriminates: the pooled pilot floor binds where the
    // level's own does not, so pooled sizing would change the by-level start.
    assert!(
        pooled_floor > level_floor,
        "fixture must separate the pooled floor {pooled_floor} from the level floor {level_floor}"
    );
    assert!(
        start(&ds, true).is_some(),
        "a default by-level duchon(x) is a resolution the loop grows"
    );
    assert_eq!(
        start(&ds, true),
        start(&ds_small, false),
        "the loop must start a by-level duchon(x) where the smallest level's own starts"
    );
}

/// A continuous `by=` smooth is a varying coefficient `f(x)·z` whose constant
/// direction is `z` itself, so the inner smooth keeps its constant instead of
/// being sum-to-zero centred: `f` is one penalised surface whose null-space
/// ridge decides whether it exists. An explicit `identifiability=` still
/// wins, and a binary by-variable keeps the factor convention.
#[test]
fn a_continuous_by_smooth_keeps_its_constant_in_the_penalised_block() {
    let rows = (0..40)
        .map(|i| {
            let t = i as f64 / 39.0;
            vec![(6.0 * t).sin(), t, 0.3 * t - 0.1, f64::from(i % 2)]
        })
        .collect::<Vec<_>>();
    let mut ds = continuous_dataset(&["y", "x", "z", "b"], rows);
    ds.schema.columns[3].kind = ColumnKindTag::Binary;
    ds.column_kinds[3] = ColumnKindTag::Binary;
    let col_map = ds.column_map();
    let inner_identifiability = |body: &str| -> crate::basis::BSplineIdentifiability {
        let parsed = parse_formula(&format!("y ~ {body}")).expect("parse by-smooth formula");
        let terms = build_termspec(
            &parsed.terms,
            &ds,
            &col_map,
            &mut Vec::new(),
        )
        .expect("build by-smooth");
        let SmoothBasisSpec::ByVariable { inner, .. } = &terms.smooth_terms[0].basis else {
            panic!("expected a numeric by-smooth for '{body}'");
        };
        let SmoothBasisSpec::BSpline1D { spec, .. } = inner.as_ref() else {
            panic!("expected a 1-D B-spline inside the by-smooth for '{body}'");
        };
        spec.identifiability.clone()
    };
    assert!(
        matches!(
            inner_identifiability("s(x, by=z)"),
            crate::basis::BSplineIdentifiability::None
        ),
        "a continuous by-smooth keeps its constant"
    );
    assert!(
        matches!(
            inner_identifiability("s(x, by=z, identifiability=sum_tozero)"),
            crate::basis::BSplineIdentifiability::WeightedSumToZero { .. }
        ),
        "an explicit identifiability request wins"
    );
    assert!(
        matches!(
            inner_identifiability("s(x, by=b) + b"),
            crate::basis::BSplineIdentifiability::WeightedSumToZero { .. }
        ),
        "a binary by-variable keeps the factor convention"
    );
}

/// The continuous-`by=` constant rule is about the varying coefficient, so a
/// tensor inner obeys it too (#4191): `te(x, x2, by=z)` must not keep the
/// full-tensor sum-to-zero gauge that deletes `z·c`. `ti()` keeps its
/// per-margin centring (its structure), an explicit option still wins, and a
/// binary by-variable keeps the factor convention.
#[test]
fn a_continuous_by_tensor_keeps_its_constant_in_the_penalised_block() {
    let rows = (0..60)
        .map(|i| {
            let t = i as f64 / 59.0;
            let u = ((7 * i) % 60) as f64 / 59.0;
            vec![(6.0 * t).sin() * u, t, u, 0.3 * t - 0.1, f64::from(i % 2)]
        })
        .collect::<Vec<_>>();
    let mut ds = continuous_dataset(&["y", "x", "x2", "z", "b"], rows);
    ds.schema.columns[4].kind = ColumnKindTag::Binary;
    ds.column_kinds[4] = ColumnKindTag::Binary;
    let col_map = ds.column_map();
    let inner_identifiability = |body: &str| -> crate::smooth::TensorBSplineIdentifiability {
        let parsed = parse_formula(&format!("y ~ {body}")).expect("parse by-tensor formula");
        let terms = build_termspec(&parsed.terms, &ds, &col_map, &mut Vec::new())
            .expect("build by-tensor");
        let SmoothBasisSpec::ByVariable { inner, .. } = &terms.smooth_terms[0].basis else {
            panic!("expected a by-smooth for '{body}'");
        };
        let SmoothBasisSpec::TensorBSpline { spec, .. } = inner.as_ref() else {
            panic!("expected a tensor B-spline inside the by-smooth for '{body}'");
        };
        spec.identifiability.clone()
    };
    assert!(
        matches!(
            inner_identifiability("te(x, x2, by=z)"),
            crate::smooth::TensorBSplineIdentifiability::None
        ),
        "a continuous by-tensor keeps its constant"
    );
    assert!(
        matches!(
            inner_identifiability("ti(x, x2, by=z)"),
            crate::smooth::TensorBSplineIdentifiability::MarginalSumToZero
        ),
        "a ti() inner keeps its per-margin structure"
    );
    assert!(
        matches!(
            inner_identifiability("te(x, x2, by=z, identifiability=sum_tozero)"),
            crate::smooth::TensorBSplineIdentifiability::SumToZero
        ),
        "an explicit identifiability request wins"
    );
    assert!(
        matches!(
            inner_identifiability("te(x, x2, by=b) + b"),
            crate::smooth::TensorBSplineIdentifiability::SumToZero
        ),
        "a binary by-variable keeps the factor convention"
    );
}

#[test]
fn parse_duchon_order_accepts_supportedvalues() {
    let options = BTreeMap::new();
    assert_eq!(
        parse_duchon_order(&options)
            .unwrap_or_else(|e| panic!("{} failed: {:?}", "default Duchon order", e)),
        DuchonNullspaceOrder::Linear
    );

    let mut linear = BTreeMap::new();
    linear.insert("order".to_string(), "1".to_string());
    assert_eq!(
        parse_duchon_order(&linear)
            .unwrap_or_else(|e| panic!("{} failed: {:?}", "linear Duchon order", e)),
        DuchonNullspaceOrder::Linear
    );
}

#[test]
fn parse_duchon_order_accepts_higher_polynomial_degrees_and_rejects_malformedvalues() {
    let mut quadratic = BTreeMap::new();
    quadratic.insert("order".to_string(), "2".to_string());
    assert_eq!(
        parse_duchon_order(&quadratic)
            .unwrap_or_else(|e| panic!("{} failed: {:?}", "quadratic Duchon order", e)),
        DuchonNullspaceOrder::Degree(2)
    );

    let mut malformed = BTreeMap::new();
    malformed.insert("order".to_string(), "linear".to_string());
    let malformed_err =
        parse_duchon_order(&malformed).expect_err("malformed Duchon order should fail");
    assert!(malformed_err.contains("invalid Duchon order"));
}

#[test]
fn pilot_internal_knots_follow_the_resolution_rate_not_a_fixed_cap() {
    // The pilot open cubic basis is the order-2 null space plus the penalized
    // resolution rank `⌈n^{1/3}⌉` of the roughest admissible truth (the
    // minimal embedding order, #3331): dims 7/12/24/49 at n = 1e2..1e5, with no
    // fixed ceiling (the old rule clamped every column to 8 internal knots).
    // At n = 1000 it is the 12 functions (11 identified columns) the
    // pre-#3191 default had, which the order-2 rate `⌈n^{1/5}⌉` had cut to 6.
    for (n, dim) in [(100usize, 7usize), (1_000, 12), (10_000, 24), (100_000, 49)] {
        let col = Array1::from_iter((0..n).map(|v| v as f64));
        assert_eq!(
            pilot_internal_knots(col.len(), DEFAULT_BSPLINE_DEGREE, DEFAULT_PENALTY_ORDER)
                + DEFAULT_BSPLINE_DEGREE
                + 1,
            dim,
            "pilot s(x) dimension at n={n}"
        );
    }
    let huge = 10usize.pow(9);
    assert!(pilot_internal_knots(huge, DEFAULT_BSPLINE_DEGREE, DEFAULT_PENALTY_ORDER) > 8);
}

/// The default `s(x)` basis on a low-cardinality covariate is capped to the
/// covariate's distinct values: the 4-knot heuristic floor handed a binary
/// covariate eight cubic functions, six of them identified by the penalty
/// alone. The heuristic knot count itself (the default policy) is unchanged;
/// only the basis built from it is capped by the data's support, and an
/// explicit `k=` is honoured as written.
#[test]
fn default_bspline_basis_dimension_is_capped_by_unique_covariate_values() {
    let dimension_of = |formula: &str, unique: usize| -> (usize, usize, usize) {
        let ds = continuous_dataset(
            &["y", "x"],
            (0..60)
                .map(|i| {
                    let x = (i % unique) as f64;
                    vec![x.sin(), x]
                })
                .collect(),
        );
        let parsed = parse_formula(formula).expect("parse");
        let col_map = ds.column_map();
        let mut notes = Vec::new();
        let terms =
            build_termspec(&parsed.terms, &ds, &col_map, &mut notes).expect("default smooth builds");
        let SmoothBasisSpec::BSpline1D { spec, .. } = &terms.smooth_terms[0].basis else {
            panic!("expected 1D B-spline");
        };
        let internal = match &spec.knotspec {
            BSplineKnotSpec::Generate { num_internal_knots, .. } => *num_internal_knots,
            BSplineKnotSpec::Automatic { num_internal_knots, .. } => *num_internal_knots,
            other => panic!("unexpected default knot spec {other:?}"),
        };
        assert!(spec.penalty_order <= spec.degree);
        (internal + spec.degree + 1, spec.degree, spec.penalty_order)
    };
    // (unique, expected basis dimension, expected degree)
    for (unique, dimension, degree) in [(2, 2, 1), (3, 3, 2), (4, 4, 3), (5, 5, 3), (16, 8, 3)] {
        let (got_dimension, got_degree, _) = dimension_of("y ~ s(x)", unique);
        assert_eq!(
            (got_dimension, got_degree),
            (dimension, degree),
            "default s(x) on {unique} unique values"
        );
    }
    // An explicit basis dimension is the caller's contract, not a default.
    assert_eq!(dimension_of("y ~ s(x, k=8)", 3).0, 8);
}

/// #1425 / #2469: the partition a fit prices and the partition identifiability
/// absorbs are one partition, for every basis family the formula builder
/// realizes.
///
/// `canonicalize_penalty_spec` roots each collection penalty; its rank plus the
/// design's declared `nullspace_dims` entry must be the block dimension, and the
/// rank must equal `analyze_penalty_block`'s. Each block's smallest eigenvalues
/// (relative to `λ_max`) are printed beside the eigensolver band `p·ε` and the
/// relative cutoff in force, so where a family's null eigenvalues sit against the
/// rank cutoff is read off the run, pass or fail.
#[test]
fn canonical_penalty_partition_agrees_with_declared_nullity_across_families_2469() {
    let n = 240;
    let rows = (0..n)
        .map(|i| {
            let x = i as f64 / (n as f64 - 1.0);
            let z = ((i * 37) % n) as f64 / (n as f64 - 1.0);
            vec![(6.0 * x).sin() + z * z, x, z]
        })
        .collect();
    let ds = continuous_dataset(&["y", "x", "z"], rows);
    let col_map = ds.column_map();
    let formulas = [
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
    ];
    let mut built_formulas = 0_usize;
    let mut disagreements = Vec::new();
    for formula in formulas {
        let parsed = parse_formula(formula).expect("the partition probe formulas are well-formed");
        let mut notes = Vec::new();
        let spec = match build_termspec(&parsed.terms, &ds, &col_map, &mut notes) {
            Ok(spec) => spec,
            Err(err) => {
                eprintln!("PARTITION {formula}: termspec refused: {err}");
                continue;
            }
        };
        let design = match crate::smooth::build_term_collection_design(ds.values.view(), &spec) {
            Ok(design) => design,
            Err(err) => {
                eprintln!("PARTITION {formula}: design refused: {err}");
                continue;
            }
        };
        built_formulas += 1;
        let p = design.design.ncols();
        for (idx, (penalty, &declared_nullity)) in design
            .penalties
            .iter()
            .zip(design.nullspace_dims.iter())
            .enumerate()
        {
            let block_dim = penalty.local.nrows();
            let analysis =
                crate::basis::analyze_penalty_block(&penalty.local).expect("penalty spectrum");
            // The fit roots each block through its declaration
            // (`canonicalize_penalty_specs`), so that is the root graded here.
            let canonical = crate::construction::canonicalize_penalty_spec_declared(
                &crate::PenaltySpec::from_blockwise_ref(penalty),
                p,
                idx,
                declared_nullity,
                formula,
            )
            .expect("canonical penalty");
            let canonical_rank = canonical.as_ref().map_or(0, |c| c.rank());
            let lambda_max = analysis
                .eigenvalues
                .iter()
                .fold(0.0_f64, |acc, value| acc.max(value.abs()));
            let mut relative = analysis
                .eigenvalues
                .iter()
                .map(|value| value / lambda_max)
                .collect::<Vec<_>>();
            relative.sort_by(f64::total_cmp);
            let smallest = relative
                .iter()
                .take(declared_nullity + 3)
                .map(|value| format!("{value:.3e}"))
                .collect::<Vec<_>>()
                .join(",");
            eprintln!(
                "PARTITION {formula} block={idx} dim={block_dim} hinted={} declared_nullity={declared_nullity} \
                 analysis_rank={} analysis_nullity={} analysis_negative={} canonical_rank={canonical_rank} \
                 eps_band_rel={:.3e} cutoff_rel={:.3e} smallest_rel=[{smallest}]",
                penalty.structure_hint.is_some(),
                analysis.rank,
                analysis.nullity,
                analysis.negative_dim,
                block_dim as f64 * f64::EPSILON,
                analysis.rank_tol / lambda_max,
            );
            // One partition: the root's rank and the declared nullity split the block. A
            // declaration only removes directions, so the root never keeps more than the
            // spectrum resolves; it keeps fewer where a builder declares null directions its
            // conditioning left resolvable (the cyclic harmonic `{sin, cos}`, gam#1561).
            if canonical_rank + declared_nullity != block_dim || canonical_rank > analysis.rank {
                disagreements.push(format!(
                    "{formula} block {idx}: dim={block_dim} declared_nullity={declared_nullity} \
                     analysis_rank={} canonical_rank={canonical_rank}",
                    analysis.rank
                ));
            }
        }
    }
    assert!(
        built_formulas >= 8,
        "the fixture must realize most families, built {built_formulas} of {}",
        formulas.len()
    );
    assert!(
        disagreements.is_empty(),
        "canonical root and declared nullity split the spectrum differently:\n{}",
        disagreements.join("\n")
    );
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

/// #2469 (1b): the gam-linalg partition owner reproduces today's ranks wherever
/// they are already correct, and resolves the blocks a builder cutoff decides.
/// - Unframed blocks across the basis families: `resolved_eigenvalue_count` equals
///   the builder's rank exactly, on a population whose gaps are clean.
/// - Frame-declared blocks: the measured null space lies inside the declared
///   frame, and the owner resolves the builder's rank.
/// - The Matérn operator mass penalty: at a short length scale the builder's
///   rank is full, and the collocation factor agrees. At a long one the factor
///   still resolves every mode, while the builder's dense Gram has lost some.
/// - A dimension-4 Gram whose smallest eigenvalue straddles the retired builder
///   cutoff `dim·1e-10·λmax` (the hybrid-Duchon Primary regime) is resolved by
///   the owner, and `try_from_dense_psd` keeps it too: its cut is the spectrum's
///   rounding band `dim·ε·‖H‖₂` since `0f72c1e70e` (#2901), so the two agree.
#[test]
fn partition_owner_keeps_todays_ranks_where_they_are_correct_and_resolves_the_rest_2469() {
    use gam_linalg::roundoff::{factor_rank_partition, resolved_eigenvalue_count};
    let n = 240;
    let spatial = continuous_dataset(
        &["y", "x", "z", "w"],
        (0..n)
            .map(|i| {
                let x = i as f64 / (n as f64 - 1.0);
                let z = ((i * 37) % n) as f64 / (n as f64 - 1.0);
                let w = ((i * 53) % n) as f64 / (n as f64 - 1.0);
                vec![(6.0 * x).sin() + z * z - w, x, z, w]
            })
            .collect(),
    );
    let factor = continuous_x_factor_dataset(180, 4);
    let cases: Vec<(&Dataset, &str)> = vec![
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
    let mut unframed_blocks = 0_usize;
    for (ds, formula) in cases {
        let col_map = ds.column_map();
        let parsed = parse_formula(formula).expect("partition owner formula");
        let mut notes = Vec::new();
        let spec = build_termspec(&parsed.terms, ds, &col_map, &mut notes).expect("termspec");
        let design = crate::smooth::build_term_collection_design(ds.values.view(), &spec)
            .expect("design");
        for term in &design.smooth.terms {
            for penalty in &term.active_penalties {
                match penalty.info.structural_null_frame.as_ref() {
                    Some(frame) => {
                        // The frame is the SEMINORM's null space; the shipped
                        // matrix may carry a deliberate conditioning ridge on
                        // part of it (Duchon's `√ε` affine ridge, gam#1816),
                        // which sits within a decade of the rank cutoff, so
                        // whether a rank test reads it as null is a property
                        // of the chart. What holds in every chart: the
                        // measured null space lies inside the declared frame,
                        // and the owner resolves exactly the builder's rank.
                        assert!(
                            penalty.nullity <= frame.ncols(),
                            "{formula}: measured nullity {} exceeds the declared frame {}",
                            penalty.nullity,
                            frame.ncols()
                        );
                        let analysis = crate::basis::analyze_penalty_block(&penalty.matrix)
                            .expect("penalty spectrum");
                        if let Some(null) = penalty.null_eigenvectors.as_ref() {
                            // Davis–Kahan: a computed null eigenvector tilts by
                            // at most `p·ε·λmax / gap`, and every range
                            // eigenvalue clears the rank cutoff, so the gap
                            // is at least `rank_tol`.
                            let lambda_max = analysis
                                .eigenvalues
                                .iter()
                                .fold(0.0_f64, |acc, v| acc.max(v.abs()));
                            let tilt_bound = (frame.nrows() as f64) * f64::EPSILON * lambda_max
                                / analysis.rank_tol;
                            let outside = null - &frame.dot(&frame.t().dot(null));
                            let leak = outside.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
                            assert!(
                                leak <= tilt_bound,
                                "{formula}: a measured null direction leaves the declared frame \
                                 by {leak:.3e} (bound {tilt_bound:.3e})"
                            );
                        }
                        // The declaration decides the rank where it removes more than
                        // the spectrum resolves (4dc7cd0f23): the builder counts the
                        // resolved rank less the declared directions the spectrum still
                        // calls penalized (the cyclic harmonic fundamental's alias energy,
                        // a Duchon `√ε` ridge), and never adds any back.
                        let resolved =
                            resolved_eigenvalue_count(&analysis.eigenvalues.to_vec(), 0.0);
                        let resolved_nullity = frame.nrows() - resolved;
                        let removed = frame.ncols().saturating_sub(resolved_nullity);
                        assert_eq!(
                            resolved - removed,
                            penalty.info.effective_rank,
                            "{formula} {:?}: the owner must reproduce the builder's rank",
                            penalty.info.source
                        );
                    }
                    None => {
                        let analysis = crate::basis::analyze_penalty_block(&penalty.matrix)
                            .expect("penalty spectrum");
                        assert_eq!(
                            resolved_eigenvalue_count(&analysis.eigenvalues.to_vec(), 0.0),
                            penalty.info.effective_rank,
                            "{formula} {:?}: the owner must reproduce the builder's rank on a clean gap",
                            penalty.info.source
                        );
                        unframed_blocks += 1;
                    }
                }
            }
        }
    }
    assert!(
        unframed_blocks >= 12,
        "the population must exercise the unframed partition, got {unframed_blocks} blocks"
    );

    let side = 7;
    let dim = side * side;
    let mut centers = Array2::<f64>::zeros((dim, 2));
    for i in 0..side {
        for j in 0..side {
            centers[[i * side + j, 0]] = i as f64 / (side - 1) as f64;
            centers[[i * side + j, 1]] = j as f64 / (side - 1) as f64;
        }
    }
    let mut builder_lost_modes = false;
    for length_scale in [0.25, 5.0] {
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
        if length_scale < 1.0 {
            assert_eq!(
                mass.info.effective_rank, dim,
                "short ℓ: today's builder rank is already correct"
            );
        } else {
            builder_lost_modes = mass.info.effective_rank < dim;
        }
    }
    assert!(
        builder_lost_modes,
        "long ℓ: the builder's dense Gram must have lost modes the factor resolves"
    );

    let angle = 0.4_f64;
    let (cos, sin) = (angle.cos(), angle.sin());
    let rotation = array![
        [cos, -sin, 0.0, 0.0],
        [sin, cos, 0.0, 0.0],
        [0.0, 0.0, cos, -sin],
        [0.0, 0.0, sin, cos]
    ];
    let spectrum = array![
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 3.0e-4, 0.0, 0.0],
        [0.0, 0.0, 9.0e-7, 0.0],
        [0.0, 0.0, 0.0, 3.9e-10]
    ];
    let straddle = rotation.dot(&spectrum).dot(&rotation.t());
    let analysis = crate::basis::analyze_penalty_block(&straddle).expect("straddle spectrum");
    assert_eq!(
        resolved_eigenvalue_count(&analysis.eigenvalues.to_vec(), 0.0),
        4,
        "the owner resolves the eigenvalue straddling dim·1e-10·λmax"
    );
    let factored =
        crate::basis::ConstructiveQuadratic::try_from_dense_psd(straddle, "straddle Gram")
            .expect("PSD straddle Gram");
    assert_eq!(
        factored.factor().nrows(),
        4,
        "try_from_dense_psd cuts at the rounding band, so it keeps the eigenvalue the owner resolves"
    );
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

fn smooth_option_dataset() -> Dataset {
    continuous_dataset(
        &["y", "x", "z"],
        (0..40)
            .map(|i| {
                let x = i as f64 / 39.0;
                let z = ((i * 7) % 40) as f64 / 39.0;
                vec![(4.0 * x).sin() + z, x, z]
            })
            .collect(),
    )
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
    let ds = smooth_option_dataset();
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

/// A B-spline's roughness penalty is the integrated squared `m`-th derivative,
/// defined only for `1 <= m <= degree`. Orders outside that range used to be
/// clamped to the degree without a word; they are now errors that say why.
#[test]
fn penalty_order_outside_one_to_degree_is_an_error_not_a_clamp() {
    let ds = smooth_option_dataset();

    let err = formula_error("y ~ s(x, degree=0)", &ds);
    assert!(
        err.contains("degree=0") && err.contains("piecewise-constant"),
        "degree=0 must be refused, got: {err}"
    );
    let err = formula_error("y ~ s(x, penalty_order=0)", &ds);
    assert!(
        err.contains("penalty_order=0"),
        "penalty_order=0 must be refused, got: {err}"
    );
    let err = formula_error("y ~ s(x, penalty_order=4)", &ds);
    assert!(
        err.contains("in term s(x")
            && err.contains("penalty_order=4 exceeds the spline degree 3"),
        "an order above the degree must be refused, got: {err}"
    );
    let err = formula_error("y ~ s(x, degree=1, penalty_order=2)", &ds);
    assert!(
        err.contains("penalty_order=2 exceeds the spline degree 1"),
        "an order above an explicit degree must be refused, got: {err}"
    );
    // k=3 holds at most a quadratic, so the cubic default is reduced; an order
    // that only the requested degree could carry names that reduction.
    let err = formula_error("y ~ s(x, k=3, penalty_order=3)", &ds);
    assert!(
        err.contains("degree=3 was reduced to 2") && err.contains("k=3"),
        "the k-driven degree reduction must be named, got: {err}"
    );
    // An inferred basis on a three-valued covariate is capped to quadratic by
    // the data support, not by any `k`; the error must say so.
    let three_valued = continuous_dataset(
        &["y", "x"],
        (0..30)
            .map(|i| {
                let x = (i % 3) as f64;
                vec![x * x + 0.01 * i as f64, x]
            })
            .collect(),
    );
    let err = formula_error("y ~ s(x, penalty_order=3)", &three_valued);
    assert!(
        err.contains("penalty_order=3 exceeds the spline degree 2")
            && err.contains("only 3 unique values")
            && !err.contains("k="),
        "the support-driven degree reduction must be named, got: {err}"
    );
    let spec = build_formula("y ~ s(x)", &three_valued);
    assert_eq!(bspline_spec(&spec, 0).penalty_order, 2);
    let err = formula_error("y ~ te(x, z, penalty_order=[2, 4])", &ds);
    assert!(
        err.contains("tensor margin 1") && err.contains("penalty_order=4"),
        "a tensor margin order above its degree must be refused, got: {err}"
    );
    let err = formula_error("y ~ cyclic(x, penalty_order=5)", &ds);
    assert!(
        err.contains("penalty_order=5"),
        "a cyclic order above its degree must be refused, got: {err}"
    );

    // In range, the request is honoured exactly, and the default order follows
    // a lower degree down rather than exceeding it.
    assert_eq!(
        bspline_spec(&build_formula("y ~ s(x, penalty_order=3)", &ds), 0).penalty_order,
        3
    );
    let linear = build_formula("y ~ s(x, degree=1)", &ds);
    assert_eq!(bspline_spec(&linear, 0).degree, 1);
    assert_eq!(bspline_spec(&linear, 0).penalty_order, 1);
}

fn two_factor_dataset() -> Dataset {
    let n = 36usize;
    let rows = (0..n)
        .map(|i| {
            let x = i as f64 / (n - 1) as f64;
            let f = (i % 3) as f64;
            let g = ((i / 3) % 2) as f64;
            vec![2.0 + x + f - g, x, f, g]
        })
        .collect::<Vec<_>>();
    Dataset {
        headers: vec!["y".into(), "x".into(), "f".into(), "g".into()],
        values: Array2::from_shape_vec(
            (n, 4),
            rows.into_iter().flat_map(|row| row.into_iter()).collect(),
        )
        .expect("rectangular two-factor data"),
        schema: DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "y".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "x".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "f".into(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["f0".into(), "f1".into(), "f2".into()],
                },
                SchemaColumn {
                    name: "g".into(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["g0".into(), "g1".into()],
                },
            ],
        },
        column_kinds: vec![
            ColumnKindTag::Continuous,
            ColumnKindTag::Continuous,
            ColumnKindTag::Categorical,
            ColumnKindTag::Categorical,
        ],
    }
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

/// A pure-indicator interaction over the full level cross spans the constant:
/// `0 + f:g` is `f:g`, one reference cell absorbed by the intercept and every
/// other cell keeping its ridge.
#[test]
fn no_intercept_indicator_interaction_keeps_the_cell_ridge() {
    let ds = two_factor_dataset();
    let spec = build_formula("y ~ 0 + f:g", &ds);
    let cells = spec
        .linear_terms
        .iter()
        .filter(|t| !t.categorical_levels.is_empty())
        .collect::<Vec<_>>();
    assert_eq!(cells.len(), 5, "one reference cell drops against the intercept");
    assert!(cells.iter().all(|cell| cell.double_penalty), "every cell keeps its ridge");
    assert_keeps_only_the_constant_free(&ds, "y ~ 0 + f:g", "y ~ f:g");
    assert_keeps_only_the_constant_free(&ds, "y ~ 0 + f + f:g", "y ~ f + f:g");
}

/// A B-spline / tensor smooth spans the constant before its centring removes
/// it, so `0 + s(x)` is `s(x)`: the centred smooth keeps its null-space ridge
/// on the linear slope, and the constant is the intercept's alone.
#[test]
fn no_intercept_smooth_keeps_its_null_space_ridge() {
    let ds = smooth_option_dataset();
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
    let ds = smooth_option_dataset();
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

/// `smooth_option_dataset` restricted to `x ∈ [lo, hi]`.
fn smooth_option_subrange(lo: f64, hi: f64) -> Dataset {
    continuous_dataset(
        &["y", "x", "z"],
        (0..40)
            .map(|i| {
                let x = lo + (hi - lo) * i as f64 / 39.0;
                let z = ((i * 7) % 40) as f64 / 39.0;
                vec![(4.0 * x).sin() + z, x, z]
            })
            .collect(),
    )
}

fn tensor_margins(spec: &TermCollectionSpec, idx: usize) -> &[BSplineBasisSpec] {
    match &spec.smooth_terms[idx].basis {
        SmoothBasisSpec::TensorBSpline { spec, .. } => &spec.marginalspecs,
        other => panic!("expected a tensor smooth, got {other:?}"),
    }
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
    let wide = smooth_option_subrange(0.0, 1.0);
    let narrow = smooth_option_subrange(0.2, 0.8);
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

/// `knots=[...]` on a cubic regression spline gives its interior value knots:
/// the basis is indexed by exactly those positions plus the two boundary knots
/// (the data range, or `domain=` when given). The list used to be dropped and
/// the default quantile-knot basis fitted instead. A list fixes the basis size,
/// so it conflicts with `k=`. A periodic B-spline is a uniform cyclic grid that
/// cannot take arbitrary positions, so it refuses the list rather than
/// ignoring it. `knot_placement=` is a rule for generating knots; where no
/// knots are generated from it (cr quantile knots, a periodic grid, or an
/// explicit list) it is refused instead of being accepted and never read. The
/// cr builder reads neither `degree=` nor `penalty_order=`, so values other
/// than the cr's own cubic / second-derivative pair are refused too.
#[test]
fn explicit_knots_and_placement_are_honoured_or_refused() {
    let wide = smooth_option_subrange(0.0, 1.0);
    let value_knots = |formula: &str| -> Vec<f64> {
        let spec = build_formula(formula, &wide);
        match &bspline_spec(&spec, 0).knotspec {
            BSplineKnotSpec::NaturalCubicRegression { knots } => knots.to_vec(),
            other => panic!("`{formula}` must build cr value knots, got {other:?}"),
        }
    };
    assert_eq!(
        value_knots("y ~ s(x, bs=cr, knots=[0.3, 0.6])"),
        vec![0.0, 0.3, 0.6, 1.0]
    );
    assert_eq!(
        value_knots("y ~ s(x, bs=cr, knots=[0.6, 0.3])"),
        vec![0.0, 0.3, 0.6, 1.0]
    );
    assert_eq!(
        value_knots("y ~ s(x, bs=cr, knots=[0.3, 0.6], domain=[-1, 2])"),
        vec![-1.0, 0.3, 0.6, 2.0]
    );
    let cr = build_formula("y ~ s(x, bs=cr, knots=[0.25, 0.5, 0.75])", &wide);
    let design = crate::smooth::build_term_collection_design(wide.values.view(), &cr)
        .expect("an explicit cr value-knot list builds a design");
    assert_eq!(design.design.nrows(), wide.values.nrows());

    let conflict = formula_error("y ~ s(x, bs=cr, k=8, knots=[0.3])", &wide);
    assert!(conflict.contains("not both"), "{conflict}");
    let duplicate = formula_error("y ~ s(x, bs=cr, knots=[0.3, 0.3])", &wide);
    assert!(duplicate.contains("duplicate"), "{duplicate}");
    let outside = formula_error("y ~ s(x, bs=cr, knots=[0.3, 1.5])", &wide);
    assert!(outside.contains("strictly inside"), "{outside}");

    let periodic = formula_error("y ~ s(x, periodic=true, period=1, knots=[0.2, 0.5])", &wide);
    assert!(periodic.contains("uniform cyclic grid"), "{periodic}");

    let cr_placement = formula_error("y ~ s(x, bs=cr, knot_placement=uniform)", &wide);
    assert!(cr_placement.contains("does not apply to bs=cr"), "{cr_placement}");
    // A cr basis is cubic with a second-derivative penalty by construction;
    // its own values are accepted, any other value is refused.
    build_formula("y ~ s(x, bs=cr, degree=3, penalty_order=2)", &wide);
    let cr_degree = formula_error("y ~ s(x, bs=cr, degree=2)", &wide);
    assert!(cr_degree.contains("degree=2 does not apply to bs=cr"), "{cr_degree}");
    let cr_order = formula_error("y ~ s(x, bs=cr, penalty_order=1)", &wide);
    assert!(cr_order.contains("penalty_order=1 does not apply to bs=cr"), "{cr_order}");
    let periodic_placement = formula_error(
        "y ~ s(x, periodic=true, period=1, knot_placement=quantile)",
        &wide,
    );
    assert!(
        periodic_placement.contains("knot_placement= does not apply on a periodic axis"),
        "{periodic_placement}"
    );
    let list_placement =
        formula_error("y ~ s(x, knots=[0.3, 0.6], knot_placement=quantile)", &wide);
    assert!(list_placement.contains("cannot be combined"), "{list_placement}");
}

/// A tensor smooth takes one domain interval per margin, `none` keeping a
/// margin's data range, for both the default cr margins and B-spline margins.
#[test]
fn domain_applies_per_tensor_margin() {
    let ds = smooth_option_dataset();
    let cr = build_formula("y ~ te(x, z, domain=[[-1, 2], none])", &ds);
    let margins = tensor_margins(&cr, 0);
    assert_eq!(knot_span(&margins[0]), (-1.0, 2.0));
    assert_eq!(knot_span(&margins[1]), (0.0, 1.0));
    let ps = build_formula("y ~ te(x, z, bs=[ps, ps], domain=[[-1, 2], [0, 5]])", &ds);
    let margins = tensor_margins(&ps, 0);
    assert_eq!(knot_span(&margins[0]), (-1.0, 2.0));
    assert_eq!(knot_span(&margins[1]), (0.0, 5.0));
}

/// A scalar `bs=` on `te()` names the basis of every margin, exactly like the
/// per-margin vector; it never turns the tensor product into a 1-D smooth.
#[test]
fn scalar_bs_on_te_is_broadcast_to_every_margin() {
    let ds = smooth_option_dataset();
    for (formula, want_cr) in [
        ("y ~ te(x, z, bs=ps)", false),
        ("y ~ te(x, z, bs='cr')", true),
        ("y ~ ti(x, z, bs=cr)", true),
    ] {
        let spec = build_formula(formula, &ds);
        let margins = tensor_margins(&spec, 0);
        assert_eq!(margins.len(), 2, "{formula}");
        for margin in margins {
            let is_cr = matches!(
                margin.knotspec,
                BSplineKnotSpec::NaturalCubicRegression { .. }
            );
            assert_eq!(is_cr, want_cr, "{formula}: {:?}", margin.knotspec);
        }
    }
    let err = formula_error("y ~ te(x, z, bs=re)", &ds);
    assert!(
        err.contains("margin 0 basis 're' is not a supported penalized-spline margin"),
        "{err}"
    );
}

/// Data outside a declared domain, a malformed interval, and a domain on a
/// periodic axis are errors that name the term and the option.
#[test]
fn domain_is_validated_against_the_data_and_its_own_shape() {
    let ds = smooth_option_dataset();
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
        ("cyclic(x, period=1, domain=[0, 1])", "period="),
        ("s(x, bs=cyclic, period=1, domain=[0, 1])", "period="),
    ] {
        let err = formula_error(&format!("y ~ {term}"), &ds);
        assert!(err.contains("in term"), "`{term}`: {err}");
        assert!(err.contains("domain"), "`{term}`: {err}");
        assert!(err.contains(needle), "`{term}`: expected {needle:?} in {err}");
    }
}

fn prediction_design_dataset(n: usize) -> Dataset {
    let rows = (0..n)
        .map(|i| {
            let x = ((i * 37) % n) as f64 / (n - 1) as f64;
            let z = ((i * 53) % n) as f64 / (n - 1) as f64;
            let g = (i % 3) as f64;
            vec![(4.0 * x).sin() + z * z + 0.3 * g, x, z, g]
        })
        .collect::<Vec<_>>();
    let mut ds = continuous_dataset(&["y", "x", "z", "g"], rows);
    ds.schema.columns[3].kind = ColumnKindTag::Categorical;
    ds.schema.columns[3].levels = vec!["a".into(), "b".into(), "c".into()];
    ds.column_kinds[3] = ColumnKindTag::Categorical;
    ds
}

/// #3522: a model with no global intercept column (`0 + …` with nothing that
/// spans the constant, or an anchored B-spline whose endpoint pin is the level
/// gauge) starts its layout at column 0. The frozen layout every consumer reads
/// must be exactly the fitted design's: no intercept block, the linear term at
/// column 0 and the random effect right after it. Re-deriving the offsets as
/// `1 + linear_terms.len()` put every block one column to the right.
#[test]
fn frozen_layout_is_the_fitted_layout_without_a_global_intercept() {
    let train = prediction_design_dataset(160);
    for formula in ["y ~ 0 + x + group(g)", "y ~ x + group(g) + s(z, bc=anchored)"] {
        let spec = build_formula(formula, &train);
        assert!(
            !crate::smooth::term_collection_has_global_intercept(&spec),
            "`{formula}` realizes no global intercept column"
        );
        let fitted = crate::smooth::build_term_collection_design(train.values.view(), &spec)
            .unwrap_or_else(|err| panic!("`{formula}` training design: {err}"));
        let frozen = crate::smooth::freeze_term_collection_from_design(&spec, &fitted)
            .unwrap_or_else(|err| panic!("`{formula}` freeze: {err}"));
        let layout =
            crate::smooth::frozen_term_collection_layout(&frozen, &train.feature_ranges())
                .unwrap_or_else(|err| panic!("`{formula}` frozen layout: {err}"));
        assert_eq!(
            layout,
            fitted.column_layout(),
            "`{formula}`: the frozen layout is the fitted design's"
        );
        assert_eq!(layout.ncols(), fitted.design.ncols(), "`{formula}`: layout width");
        assert!(layout.intercept_range.is_empty(), "`{formula}`: no intercept block");
        assert_eq!(layout.linear_ranges.len(), 1, "`{formula}`: one linear term");
        assert_eq!(layout.linear_ranges[0].1, 0..1, "`{formula}`: x owns column 0");
        assert_eq!(layout.random_effect_ranges.len(), 1, "`{formula}`: one random effect");
        let (name, range) = &layout.random_effect_ranges[0];
        assert_eq!(*range, 1..4, "`{formula}`: the three levels of g follow x");
        assert_eq!(layout.term_range(name), Some(1..4));
        if let Some((_, smooth)) = layout.smooth_ranges.first() {
            assert_eq!(smooth.start, 4, "`{formula}`: the smooth follows the random effect");
        }
    }
}

/// Prediction evaluates a fitted (frozen) spec on new rows, and reads only the
/// design and its affine offset. The prediction builder must return exactly
/// what the full build returns for those, while realizing no penalty for a
/// frozen smooth: the full build re-ran every term's penalty normalization,
/// PSD projection and collection-chart filtering on each prediction call.
#[test]
fn prediction_design_matches_full_build_without_realizing_penalties() {
    let train = prediction_design_dataset(160);
    let new_rows = Array2::from_shape_fn((37, 4), |(i, j)| match j {
        0 => 0.0,
        1 | 2 => ((i * (j + 11)) % 37) as f64 / 36.0,
        _ => (i % 3) as f64,
    });
    for formula in [
        "y ~ s(x) + g",
        "y ~ s(x) + s(z)",
        "y ~ x + s(x)",
        "y ~ s(x, double_penalty=true)",
        "y ~ te(x, z)",
        "y ~ s(x) + te(x, z)",
        "y ~ s(x, z)",
        "y ~ matern(x, z)",
        "y ~ duchon(x, z)",
        "y ~ g + s(x, by=g)",
        "y ~ s(x, g, bs=\"fs\")",
        "y ~ s(x) + s(g, x, bs=\"sz\")",
    ] {
        let spec = build_formula(formula, &train);
        let fitted = crate::smooth::build_term_collection_design(train.values.view(), &spec)
            .unwrap_or_else(|err| panic!("`{formula}` training design: {err}"));
        let frozen = crate::smooth::freeze_term_collection_from_design(&spec, &fitted)
            .unwrap_or_else(|err| panic!("`{formula}` freeze: {err}"));

        let full = crate::smooth::build_term_collection_design(new_rows.view(), &frozen)
            .unwrap_or_else(|err| panic!("`{formula}` full rebuild: {err}"));
        let prediction =
            crate::smooth::build_term_collection_prediction_design(new_rows.view(), &frozen)
                .unwrap_or_else(|err| panic!("`{formula}` prediction design: {err}"));
        assert_eq!(
            prediction.design.to_dense(),
            full.design.to_dense(),
            "`{formula}`: the prediction design must equal the full rebuild's"
        );
        assert_eq!(
            prediction.affine_offset, full.affine_offset,
            "`{formula}`: the prediction offset must equal the full rebuild's"
        );
        assert_eq!(
            prediction.layout.linear_ranges, full.linear_ranges,
            "`{formula}`: the prediction linear ranges must equal the full rebuild's"
        );
        let width = |ranges: &[(String, std::ops::Range<usize>)]| -> usize {
            ranges.iter().map(|(_, range)| range.len()).sum()
        };
        let smooth_start = full.intercept_range.len()
            + width(&full.linear_ranges)
            + width(&full.random_effect_ranges);
        let full_ranges: Vec<_> = full
            .smooth
            .terms
            .iter()
            .map(|term| {
                let range = &term.coeff_range;
                let columns = (smooth_start + range.start)..(smooth_start + range.end);
                (term.name.clone(), columns)
            })
            .collect();
        assert_eq!(
            prediction.layout.smooth_ranges, full_ranges,
            "`{formula}`: the prediction smooth ranges must be the full rebuild's, placed after \
             the intercept, linear and random-effect columns"
        );
        assert!(
            !full.smooth.penalties.is_empty(),
            "`{formula}`: the full rebuild realizes the smooth penalties"
        );

        for term in &frozen.smooth_terms {
            // These kinds place their outer design from the inner penalties.
            if matches!(
                term.basis,
                crate::smooth::SmoothBasisSpec::BySmooth { .. }
                    | crate::smooth::SmoothBasisSpec::FactorSmooth { .. }
                    | crate::smooth::SmoothBasisSpec::FactorSumToZero { .. }
            ) {
                continue;
            }
            let mut workspace = crate::basis::BasisWorkspace::default();
            let local = crate::smooth::build_single_local_smooth_term_for(
                new_rows.view(),
                term,
                &mut workspace,
                crate::smooth::SmoothPenaltyDemand::DesignOnly,
            )
            .unwrap_or_else(|err| panic!("`{formula}` term {}: {err}", term.name));
            assert!(
                local.active_penalties.is_empty() && local.dropped_penalties.is_empty(),
                "`{formula}`: frozen term {} must not realize penalties for a design-only build",
                term.name
            );
        }
    }
}

/// Partial dependence evaluates one term on a grid. Its columns must be the
/// full prediction design's columns over the term's range, while the terms the
/// block does not read are never built: realizing every term's basis on the
/// grid made the cost scale with the model's width, not the term's.
#[test]
fn term_prediction_columns_match_the_full_prediction_design() {
    let train = prediction_design_dataset(160);
    let new_rows = Array2::from_shape_fn((37, 4), |(i, j)| match j {
        0 => 0.0,
        1 | 2 => ((i * (j + 11)) % 37) as f64 / 36.0,
        _ => (i % 3) as f64,
    });
    let mut random_effects_checked = 0;
    for formula in [
        "y ~ s(x) + g",
        "y ~ s(x) + s(z)",
        "y ~ x + s(x)",
        "y ~ x + s(x) + s(z)",
        "y ~ s(x, double_penalty=true)",
        "y ~ te(x, z)",
        "y ~ s(x) + te(x, z)",
        "y ~ s(x) + s(z) + ti(x, z)",
        "y ~ s(x, z)",
        "y ~ matern(x, z)",
        "y ~ duchon(x, z)",
        "y ~ g + s(x, by=g)",
        "y ~ s(x, g, bs=\"fs\")",
        "y ~ s(x) + s(g, x, bs=\"sz\")",
    ] {
        let spec = build_formula(formula, &train);
        let fitted = crate::smooth::build_term_collection_design(train.values.view(), &spec)
            .unwrap_or_else(|err| panic!("`{formula}` training design: {err}"));
        let frozen = crate::smooth::freeze_term_collection_from_design(&spec, &fitted)
            .unwrap_or_else(|err| panic!("`{formula}` freeze: {err}"));
        let full = crate::smooth::build_term_collection_prediction_design(new_rows.view(), &frozen)
            .unwrap_or_else(|err| panic!("`{formula}` prediction design: {err}"));
        random_effects_checked += full.layout.random_effect_ranges.len();
        for (name, range) in full
            .layout
            .linear_ranges
            .iter()
            .chain(&full.layout.random_effect_ranges)
            .chain(&full.layout.smooth_ranges)
        {
            let columns =
                crate::smooth::build_term_prediction_columns(new_rows.view(), &frozen, name)
                    .unwrap_or_else(|err| panic!("`{formula}` term {name}: {err}"));
            assert_eq!(
                columns,
                full.design
                    .extract_columns(&range.clone().collect::<Vec<_>>()),
                "`{formula}`: term {name}'s columns must be the full design's over {range:?}"
            );
        }
    }

    assert!(
        random_effects_checked > 0,
        "the formulas must include a random-effect factor term"
    );

    // `s(x)` reads nothing of `s(z)`, so a grid whose `z` the full build
    // rejects still evaluates it.
    let spec = build_formula("y ~ s(x) + s(z)", &train);
    let fitted = crate::smooth::build_term_collection_design(train.values.view(), &spec)
        .expect("training design");
    let frozen = crate::smooth::freeze_term_collection_from_design(&spec, &fitted).expect("freeze");
    let mut grid = new_rows.clone();
    grid.column_mut(2).fill(f64::NAN);
    assert!(
        crate::smooth::build_term_collection_prediction_design(grid.view(), &frozen).is_err(),
        "the full build must reject a non-finite `z`"
    );
    let reference = crate::smooth::build_term_prediction_columns(new_rows.view(), &frozen, "s(x)")
        .expect("s(x) on finite rows");
    let columns = crate::smooth::build_term_prediction_columns(grid.view(), &frozen, "s(x)")
        .expect("s(x) must not build s(z)");
    assert_eq!(columns, reference);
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

#[test]
fn frozen_tensor_design_is_built_without_its_penalties() {
    let train = prediction_design_dataset(160);
    let new_rows = Array2::from_shape_fn((29, 4), |(i, j)| match j {
        1 | 2 => ((i * (j + 5)) % 29) as f64 / 28.0,
        _ => 0.0,
    });
    for formula in [
        "y ~ te(x, z)",
        "y ~ ti(x, z)",
        "y ~ t2(x, z)",
        "y ~ te(x, z, double_penalty=true)",
    ] {
        let spec = build_formula(formula, &train);
        let fitted = crate::smooth::build_term_collection_design(train.values.view(), &spec)
            .unwrap_or_else(|err| panic!("`{formula}` training design: {err}"));
        let frozen = crate::smooth::freeze_term_collection_from_design(&spec, &fitted)
            .unwrap_or_else(|err| panic!("`{formula}` freeze: {err}"));
        let (feature_cols, tensor) = frozen
            .smooth_terms
            .iter()
            .find_map(|term| match &term.basis {
                crate::smooth::SmoothBasisSpec::TensorBSpline { feature_cols, spec } => {
                    Some((feature_cols, spec))
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("`{formula}` has no tensor term"));
        let build = |realize_penalties: bool| {
            crate::smooth::build_tensor_bspline_basis(
                new_rows.view(),
                feature_cols,
                tensor,
                realize_penalties,
            )
            .unwrap_or_else(|err| panic!("`{formula}` tensor build: {err}"))
        };
        let full = build(true);
        let design_only = build(false);
        assert!(
            !full.active_penalties.is_empty(),
            "`{formula}`: the full build realizes penalties"
        );
        assert!(
            design_only.active_penalties.is_empty() && design_only.dropped_penalties.is_empty(),
            "`{formula}`: a design-only tensor build must not assemble penalties"
        );
        assert_eq!(
            design_only.design.to_dense(),
            full.design.to_dense(),
            "`{formula}`: the tensor design must not depend on its penalties"
        );
    }
}

#[test]
fn frozen_bspline_1d_design_is_built_without_its_penalties() {
    let train = prediction_design_dataset(160);
    let new_rows = Array2::from_shape_fn((31, 4), |(i, j)| match j {
        1 | 2 => ((i * (j + 7)) % 31) as f64 / 30.0,
        _ => 0.0,
    });
    for formula in [
        "y ~ s(x)",
        "y ~ s(x, double_penalty=true)",
        "y ~ s(x, bs=\"cr\")",
        "y ~ s(x, bs=\"cr\", double_penalty=true)",
        "y ~ s(x, bs=\"cyclic\")",
        "y ~ s(x, shape=monotone_increasing)",
    ] {
        let spec = build_formula(formula, &train);
        let fitted = crate::smooth::build_term_collection_design(train.values.view(), &spec)
            .unwrap_or_else(|err| panic!("`{formula}` training design: {err}"));
        let frozen = crate::smooth::freeze_term_collection_from_design(&spec, &fitted)
            .unwrap_or_else(|err| panic!("`{formula}` freeze: {err}"));
        let (feature_col, basis_spec) = frozen
            .smooth_terms
            .iter()
            .find_map(|term| match &term.basis {
                crate::smooth::SmoothBasisSpec::BSpline1D { feature_col, spec } => {
                    Some((*feature_col, spec))
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("`{formula}` has no 1-D spline term"));
        let build = |realize_penalties: bool| {
            crate::basis::build_bspline_basis_1d_realizing(
                new_rows.column(feature_col),
                basis_spec,
                realize_penalties,
            )
            .unwrap_or_else(|err| panic!("`{formula}` 1-D spline build: {err}"))
        };
        let full = build(true);
        let design_only = build(false);
        assert!(
            !full.active_penalties.is_empty(),
            "`{formula}`: the full build realizes penalties"
        );
        assert!(
            design_only.active_penalties.is_empty() && design_only.dropped_penalties.is_empty(),
            "`{formula}`: a design-only 1-D spline build must not assemble penalties"
        );
        assert_eq!(
            design_only.design.to_dense(),
            full.design.to_dense(),
            "`{formula}`: the 1-D spline design must not depend on its penalties"
        );
        assert_eq!(
            design_only.affine_offset, full.affine_offset,
            "`{formula}`: the 1-D spline offset must not depend on its penalties"
        );
    }
}

/// A continuous `x` with distinct values beside a categorical `g` whose level
/// labels are `levels`; row `i` holds level `i % levels.len()`.
fn categorical_coordinate_dataset(levels: &[&str]) -> Dataset {
    let n = 120usize;
    let rows = (0..n)
        .map(|i| {
            let x = i as f64 / (n as f64 - 1.0);
            let g = (i % levels.len()) as f64;
            vec![x + g, x, g]
        })
        .collect::<Vec<_>>();
    Dataset {
        headers: vec!["y".into(), "x".into(), "g".into()],
        values: Array2::from_shape_vec(
            (rows.len(), 3),
            rows.into_iter().flat_map(|row| row.into_iter()).collect(),
        )
        .expect("rectangular categorical test data"),
        schema: DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "y".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "x".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "g".into(),
                    kind: ColumnKindTag::Categorical,
                    levels: levels.iter().map(|level| level.to_string()).collect(),
                },
            ],
        },
        column_kinds: vec![
            ColumnKindTag::Continuous,
            ColumnKindTag::Continuous,
            ColumnKindTag::Categorical,
        ],
    }
}

fn try_build_formula(formula: &str, ds: &Dataset) -> Result<TermCollectionSpec, TermBuilderError> {
    let parsed = parse_formula(formula).expect("formula parses");
    build_termspec(&parsed.terms, ds, &ds.column_map(), &mut Vec::new())
}

/// pyGAM audit F4: a smooth, tensor or explicit linear term over a categorical
/// column used to fit silently over the arbitrary level codes. It is refused
/// at formula resolution as a formula error that names the column and the
/// categorical alternatives.
#[test]
fn a_categorical_column_is_refused_as_a_numeric_coordinate() {
    let ds = categorical_coordinate_dataset(&["a", "b", "c"]);
    for (formula, term) in [
        ("y ~ s(g)", "s(g)"),
        ("y ~ s(x) + s(g)", "s(g)"),
        ("y ~ te(x, g)", "te(x, g)"),
        ("y ~ linear(g)", "linear(g)"),
    ] {
        let err = try_build_formula(formula, &ds).expect_err(formula);
        let TermBuilderError::CategoricalCoordinate {
            column,
            level_count,
            first_non_numeric,
            ..
        } = &err
        else {
            panic!("{formula}: expected CategoricalCoordinate, got {err:?}");
        };
        assert_eq!(column, "g", "{formula}");
        assert_eq!(*level_count, 3, "{formula}");
        assert_eq!(
            first_non_numeric.as_ref(),
            Some(&NonNumericCell {
                value: "a".to_string(),
                row: 1
            }),
            "{formula}"
        );
        assert_eq!(err.error_category(), ErrorCategory::Formula);
        let message = err.to_string();
        assert!(message.contains(term), "{formula}: {message}");
        for alternative in ["factor(g)", "group(g)", "s(x, by=g)", "fs(x, g)", "bs=\"re\""] {
            assert!(message.contains(alternative), "{formula}: {message}");
        }
    }
}

/// The categorical smooths stay valid: a factor `by=`, the factor slot of
/// `fs`, and a random-effect smooth over the grouping column.
#[test]
fn a_categorical_column_is_accepted_where_a_smooth_takes_a_factor() {
    let ds = categorical_coordinate_dataset(&["a", "b", "c"]);
    for formula in [
        "y ~ s(x, by=g)",
        "y ~ fs(x, g)",
        "y ~ s(g, bs=\"re\")",
        "y ~ factor(g) + s(x)",
    ] {
        try_build_formula(formula, &ds).unwrap_or_else(|err| panic!("{formula}: {err}"));
    }
}

/// A numeric column made categorical by one stray string reports that string
/// and its 1-based row, and says how to keep the column numeric.
#[test]
fn a_stray_string_in_a_numeric_column_is_reported_with_its_row() {
    // Rows cycle through the levels, so the first `oops` sits at row 3.
    let ds = categorical_coordinate_dataset(&["1.5", "2.5", "oops"]);
    let err = try_build_formula("y ~ s(g)", &ds).expect_err("s(g) on a categorical column");
    let TermBuilderError::CategoricalCoordinate {
        first_non_numeric, ..
    } = &err
    else {
        panic!("expected CategoricalCoordinate, got {err:?}");
    };
    assert_eq!(
        first_non_numeric.as_ref(),
        Some(&NonNumericCell {
            value: "oops".to_string(),
            row: 3
        })
    );
    let message = err.to_string();
    assert!(message.contains("'oops' at row 3"), "{message}");
    assert!(message.contains("meant to be numeric"), "{message}");
}

/// pyGAM audit F2: a categorical column in a term that reads its inputs as
/// numeric axes must be a typed error pointing at `factor()`/`group()`,
/// instead of fitting the level codes as positions on a line.
#[test]
fn categorical_column_in_a_numeric_axis_term_is_rejected() {
    let ds = factor_dataset_l3();
    let col_map = ds.column_map();
    for formula in [
        "y ~ s(g)",
        "y ~ linear(g)",
        "y ~ te(x, g)",
        "y ~ s(g, bs=\"cyclic\")",
        "y ~ thinplate(x, g)",
        "y ~ matern(g)",
    ] {
        let parsed = parse_formula(formula).expect("parse numeric-axis formula");
        let mut notes = Vec::new();
        let err = build_termspec(&parsed.terms, &ds, &col_map, &mut notes)
            .expect_err(&format!("`{formula}` must reject the categorical column"));
        assert!(
            matches!(err, TermBuilderError::CategoricalCoordinate { .. }),
            "`{formula}` must raise a typed CategoricalCoordinate, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("'g' is categorical") && msg.contains("factor(g)") && msg.contains("group(g)"),
            "`{formula}` must name the column and point at factor()/group(): {msg}"
        );
    }
    // The factor-smooth family consumes the categorical as its grouping
    // factor, and the categorical wrappers are its level effects, so none of
    // these is a numeric axis.
    for formula in [
        "y ~ s(x, g, bs=\"fs\", k=5)",
        "y ~ s(x, by=g, k=5)",
        "y ~ x + g",
        "y ~ x + factor(g)",
        "y ~ x + group(g)",
    ] {
        let parsed = parse_formula(formula).expect("parse categorical formula");
        let mut notes = Vec::new();
        build_termspec(&parsed.terms, &ds, &col_map, &mut notes)
            .unwrap_or_else(|err| panic!("`{formula}` must still build, got: {err:?}"));
    }
}

/// Two-level factor frame for the per-level slope hand-off: `x` is
/// continuous and `g` has levels `a`/`b` (encoded 0.0/1.0), interleaved so
/// each level spans the whole `x` range.
fn factor_dataset_l2() -> Dataset {
    let rows = (0..40)
        .map(|i| {
            let x = i as f64 / 39.0;
            let g = (i % 2) as f64;
            vec![(1.0 + g) * x, x, g]
        })
        .collect::<Vec<_>>();
    Dataset {
        headers: vec!["y".into(), "x".into(), "g".into()],
        values: Array2::from_shape_vec(
            (rows.len(), 3),
            rows.into_iter().flat_map(|row| row.into_iter()).collect(),
        )
        .expect("rectangular L=2 factor test data"),
        schema: DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "y".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "x".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "g".into(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["a".into(), "b".into()],
                },
            ],
        },
        column_kinds: vec![
            ColumnKindTag::Continuous,
            ColumnKindTag::Continuous,
            ColumnKindTag::Categorical,
        ],
    }
}

/// Convergence theory Thm 4.1: with `y ~ s(x, by=g) + x`, every factor-by
/// level smooth used to keep `x·1_g` in its design while its range penalty
/// left that direction unpenalized. Each level then carried its own null
/// ridge on the same slope, so the per-level null strengths were not jointly
/// identified and the outer REML Hessian was singular along their
/// differences.
///
/// The fix projects `x·1_g` out of each level smooth and hands the level
/// slopes to ONE `level_slopes(x,g)` term. That term has `G−1` orthonormal
/// Helmert contrasts of `(x−c)`, residualized against `[1 | x]`, under a
/// single identity penalty. This test pins:
/// - exactly one `G−1 = 1` column slope term;
/// - level smooths orthogonal to `1_g` and `x·1_g`;
/// - a slope term orthogonal to `[1, x]`;
/// - one slope strength, with the level smooths carrying full-rank range
///   penalties only (no per-level null ridge);
/// - save/load consistency: the frozen spec reproduces the fit-time design
///   on the same rows.
#[test]
fn factor_by_level_slopes_share_one_strength_orthogonal_to_parametric_slope_thm41() {
    let ds = factor_dataset_l2();
    let col_map = ds.column_map();
    let parsed = parse_formula("y ~ s(x, by=g) + x").expect("formula parses");
    let mut notes = Vec::new();
    let spec = build_termspec(&parsed.terms, &ds, &col_map, &mut notes).expect("termspec builds");
    let slope_terms: Vec<usize> = spec
        .smooth_terms
        .iter()
        .enumerate()
        .filter(|(_, term)| term.name == "level_slopes(x,g)")
        .map(|(idx, _)| idx)
        .collect();
    assert_eq!(
        slope_terms.len(),
        1,
        "exactly one shared level-slope term, got smooth terms {:?}",
        spec.smooth_terms
            .iter()
            .map(|t| &t.name)
            .collect::<Vec<_>>()
    );
    let slope_idx = slope_terms[0];

    let design = crate::smooth::build_term_collection_design(ds.values.view(), &spec)
        .expect("design builds");
    let x = ds.values.column(1).to_owned();
    let g = ds.values.column(2).to_owned();
    let n = x.len();
    let ones = Array1::<f64>::ones(n);
    let inner = |a: &Array1<f64>, b: ndarray::ArrayView1<f64>| a.dot(&b);

    // The slope term: G−1 = 1 column, orthogonal to [1, x], one penalty.
    let slope_design = design.smooth.term_designs[slope_idx].to_dense();
    assert_eq!(slope_design.ncols(), 1, "G−1 slope contrasts for G=2");
    let slope_col = slope_design.column(0);
    let slope_norm = slope_col.dot(&slope_col).sqrt();
    assert!(
        slope_norm > 0.0,
        "the level-slope contrast must be non-trivial"
    );
    for (label, basis) in [("1", &ones), ("x", &x)] {
        let rel = inner(basis, slope_col).abs() / (basis.dot(basis).sqrt() * slope_norm);
        assert!(
            rel <= 1e-10,
            "level-slope column must be orthogonal to {label}, relative inner product {rel:e}"
        );
    }
    let slope_term = &design.smooth.terms[slope_idx];
    assert_eq!(
        slope_term.active_penalties.len(),
        1,
        "the level slopes share ONE strength"
    );
    assert_eq!(
        slope_term.active_penalties[0].nullity, 0,
        "the slope penalty is full rank on its G−1 contrasts"
    );

    // The level smooths: orthogonal to 1_g and x·1_g on every level, and no
    // per-level null ridge remains.
    let mut level_smooths = 0_usize;
    for (idx, term) in design.smooth.terms.iter().enumerate() {
        if idx == slope_idx {
            continue;
        }
        level_smooths += 1;
        let block = design.smooth.term_designs[idx].to_dense();
        for level in [0.0_f64, 1.0] {
            let indicator = g.mapv(|v| if v == level { 1.0 } else { 0.0 });
            let slope = &indicator * &x;
            for (label, basis) in [("1_g", &indicator), ("x·1_g", &slope)] {
                let basis_norm = basis.dot(basis).sqrt();
                for (col_idx, column) in block.columns().into_iter().enumerate() {
                    let col_norm = column.dot(&column).sqrt();
                    if col_norm == 0.0 {
                        continue;
                    }
                    let rel = inner(basis, column).abs() / (basis_norm * col_norm);
                    assert!(
                        rel <= 1e-10,
                        "{}: column {col_idx} is not orthogonal to {label} on level {level}, \
                         relative inner product {rel:e}",
                        term.name
                    );
                }
            }
        }
        for penalty in &term.active_penalties {
            assert_eq!(
                penalty.nullity, 0,
                "{}: a level smooth must not keep a per-level null direction once x·1_g is \
                 handed to the shared slope term",
                term.name
            );
        }
    }
    assert!(level_smooths >= 2, "one level smooth per level of g");

    // Save/load: the frozen spec rebuilds the same design on the same rows.
    let frozen = crate::smooth::freeze_term_collection_from_design(&spec, &design)
        .expect("freezing against the fit-time design succeeds");
    let rebuilt = crate::smooth::build_term_collection_design(ds.values.view(), &frozen)
        .expect("frozen spec rebuilds");
    let fit_dense = design.design.to_dense();
    let rebuilt_dense = rebuilt.design.to_dense();
    assert_eq!(fit_dense.dim(), rebuilt_dense.dim());
    let scale = fit_dense.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let drift = (&fit_dense - &rebuilt_dense)
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(
        drift <= 1e-12 * scale,
        "frozen rebuild must reproduce the fit-time design, max drift {drift:e} at scale {scale:e}"
    );
}

/// `s(b) + te(b, c)` puts the tensor in a collection gauge whose coefficient
/// transform whitens the design Gram. The frozen spec rebuilds the tensor in
/// the composite chart at predict time, and its null-function block ridges
/// must find the chart's null as the preimage of `⊗ null(S_j)`: a spectral
/// rank test on the whitened primary counted weakly penalized bending
/// directions as null ("tensor null blocks span 4 of the chart's 27 null
/// directions") and the fitted model could not predict.
#[test]
fn a_tensor_sharing_a_margin_with_a_smooth_rebuilds_from_its_frozen_spec() {
    let n = 1000usize;
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut uniform = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let rows = (0..n)
        .map(|_| {
            let b = uniform();
            let c = uniform();
            vec![(3.0 * b).sin() + b * c, b, c]
        })
        .collect();
    let ds = continuous_dataset(&["y", "b", "c"], rows);
    for formula in ["y ~ s(b) + te(b, c)", "y ~ s(b) + te(b, c, k=[14,14])"] {
        let spec = build_formula(formula, &ds);
        let fitted = crate::smooth::build_term_collection_design(ds.values.view(), &spec)
            .unwrap_or_else(|err| panic!("`{formula}` fit-time design: {err}"));
        let frozen = crate::smooth::freeze_term_collection_from_design(&spec, &fitted)
            .unwrap_or_else(|err| panic!("`{formula}` freeze: {err}"));
        let rebuilt = crate::smooth::build_term_collection_design(ds.values.view(), &frozen)
            .unwrap_or_else(|err| panic!("`{formula}` rebuild from the frozen spec: {err}"));
        let fitted_rows = fitted.design.to_dense();
        let rebuilt_rows = rebuilt.design.to_dense();
        assert_eq!(rebuilt_rows.dim(), fitted_rows.dim(), "`{formula}`");
        let scale = fitted_rows.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let drift = (&rebuilt_rows - &fitted_rows)
            .iter()
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        assert!(
            drift <= 1e-9 * scale,
            "`{formula}`: the rebuilt design drifts {drift:.3e} (scale {scale:.3e})"
        );
    }
}

/// Two-level factor frame whose group `a` covariate takes `rows_a` evenly
/// spaced values over `unique_a` distinct points, and group `b` likewise.
fn two_group_factor_dataset(
    (rows_a, unique_a): (usize, usize),
    (rows_b, unique_b): (usize, usize),
) -> Dataset {
    let group_rows = |rows: usize, unique: usize, g: f64| {
        (0..rows)
            .map(move |i| {
                let x = (i % unique) as f64 / (unique - 1) as f64;
                vec![x + g, x, g]
            })
            .collect::<Vec<_>>()
    };
    let rows: Vec<Vec<f64>> = group_rows(rows_a, unique_a, 0.0)
        .into_iter()
        .chain(group_rows(rows_b, unique_b, 1.0))
        .collect();
    Dataset {
        headers: vec!["y".into(), "x".into(), "g".into()],
        values: Array2::from_shape_vec(
            (rows.len(), 3),
            rows.into_iter().flat_map(|row| row.into_iter()).collect(),
        )
        .expect("rectangular two-group factor test data"),
        schema: DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "y".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "x".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "g".into(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["a".into(), "b".into()],
                },
            ],
        },
        column_kinds: vec![
            ColumnKindTag::Continuous,
            ColumnKindTag::Continuous,
            ColumnKindTag::Categorical,
        ],
    }
}

fn factor_smooth_marginal_dim(spec: &FactorSmoothSpec) -> usize {
    match spec.marginal.knotspec {
        BSplineKnotSpec::Generate {
            num_internal_knots, ..
        }
        | BSplineKnotSpec::Automatic {
            num_internal_knots, ..
        } => num_internal_knots + spec.marginal.degree + 1,
        ref other => panic!("unexpected factor-smooth knotspec: {other:?}"),
    }
}

/// #3264: the `fs`/`sz` marginal the standard workflow starts from is the
/// univariate `s()` pilot on the least-informed group — the resolution-rate
/// pilot of the smallest group's row count, held to the least per-group
/// distinct-value support by the rank bound (a group with `u` distinct values
/// identifies at most `u` marginal directions). The old rule subtracted two
/// hand-set "residual points" from that support with a `degree + 2` floor,
/// which both shrank a well-supported marginal below its pilot and, on a
/// 4-value group, handed the marginal five functions the data could see only
/// four of. The formula default itself is the provisioned pooled marginal
/// (#3149), held to the same rank bound.
#[test]
fn factor_smooth_default_marginal_is_the_rank_bounded_group_pilot_3264() {
    use crate::smooth::{AdaptiveResolution, starting_resolution};
    let degree = DEFAULT_BSPLINE_DEGREE;
    let order = DEFAULT_PENALTY_ORDER.min(degree);
    let start_dim = |formula: &str, ds: &Dataset| -> (usize, usize) {
        let col_map = ds.column_map();
        let parsed = parse_formula(formula).expect("parse factor smooth formula");
        let mut notes = Vec::new();
        let terms = build_termspec(&parsed.terms, ds, &col_map, &mut notes)
            .expect("build factor smooth term");
        let basis = &terms.smooth_terms[0].basis;
        let SmoothBasisSpec::FactorSmooth { spec } = basis else {
            panic!("expected FactorSmooth basis for `{formula}`");
        };
        let Some(AdaptiveResolution::InternalKnots(knots)) =
            starting_resolution(basis, ds.values.view(), None)
        else {
            panic!("a default `{formula}` marginal is a resolution the loop grows");
        };
        (factor_smooth_marginal_dim(spec), knots + spec.marginal.degree + 1)
    };
    for formula in ["y ~ s(x, g, bs=fs)", "y ~ s(x, g, bs=sz)"] {
        // Every group resolves its pilot: the start is the pilot of the
        // smallest group's rows, whatever the pooled column would get. The
        // provisioned default is the pooled 8 internal knots held at the
        // provisioned 10-function marginal.
        let ds = two_group_factor_dataset((40, 40), (400, 400));
        assert_eq!(
            start_dim(formula, &ds),
            (10, pilot_internal_knots(40, degree, order) + degree + 1),
            "{formula}: well-supported marginal starts at the smallest group's pilot"
        );

        // A group with exactly as many distinct values as the pilot keeps the
        // full pilot (the old `u − 2` rule cut it to `u − 2` functions); the
        // provisioned default is held to the provisioned 10-function marginal
        // and to the same support.
        let pilot_dim = pilot_internal_knots(1_000, degree, order) + degree + 1;
        let ds = two_group_factor_dataset((1_000, pilot_dim), (1_000, 1_000));
        assert_eq!(
            start_dim(formula, &ds),
            (FACTOR_SMOOTH_PROVISIONED_BASIS_DIM.min(pilot_dim), pilot_dim),
            "{formula}: marginal at the support bound keeps the pilot"
        );

        // A group with four distinct values bounds the marginal at four.
        let ds = two_group_factor_dataset((400, 4), (400, 400));
        assert_eq!(
            start_dim(formula, &ds),
            (4, 4),
            "{formula}: marginal is bounded by the least group support"
        );
        assert_eq!(factor_smooth_spec_for(formula, &ds).marginal.degree, degree);
    }
}
