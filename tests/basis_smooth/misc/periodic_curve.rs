use crate::common::{dataset, grid, term_spec};
use gam::terms::basis::{
    BSplineBasisSpec, BSplineIdentifiability, BSplineKnotSpec, CenterStrategy, MaternBasisSpec,
    MaternIdentifiability, MaternNu, OneDimensionalBoundary, PeriodicBSplineBasisSpec,
    build_bspline_basis_1d, build_periodic_bspline_basis_1d,
    cyclic_bspline_derivative_penalty_matrix, periodic_bspline_first_derivative_nd,
};
use gam::terms::smooth::{
    ShapeConstraint, SmoothBasisSpec, SmoothTermSpec, TermCollectionSpec,
    build_term_collection_design,
};
use ndarray::{Array2, Axis, array};
use std::f64::consts::TAU;

fn periodic_derivative_dense(
    u: ndarray::ArrayView1<'_, f64>,
    spec: &PeriodicBSplineBasisSpec,
) -> Array2<f64> {
    let t = u.to_owned().insert_axis(Axis(1));
    periodic_bspline_first_derivative_nd(
        t.view(),
        (spec.origin, spec.origin + spec.period),
        spec.degree,
        spec.num_basis,
    )
    .unwrap()
    .index_axis(Axis(2), 0)
    .to_owned()
}

#[test]
fn periodic_basis_wraps_partitions_unity_and_has_periodic_derivative() {
    let u = array![0.0, 0.07, 0.25, 0.61, 0.999_999, 1.0, 1.07, -0.93];
    let spec = PeriodicBSplineBasisSpec::new(3, 12, 1.0, 0.0, 2);
    let basis = build_periodic_bspline_basis_1d(u.view(), &spec).unwrap();
    for row in basis.rows() {
        let sum: f64 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12, "row sum {sum}");
        assert!(row.iter().all(|v| *v >= -1e-14));
    }

    let endpoints = array![0.0, 1.0, 2.0, -1.0];
    let endpoint_basis = build_periodic_bspline_basis_1d(endpoints.view(), &spec).unwrap();
    for i in 1..endpoint_basis.nrows() {
        for j in 0..endpoint_basis.ncols() {
            assert!((endpoint_basis[[0, j]] - endpoint_basis[[i, j]]).abs() < 1e-12);
        }
    }

    let endpoint_deriv = periodic_derivative_dense(endpoints.view(), &spec);
    for i in 1..endpoint_deriv.nrows() {
        for j in 0..endpoint_deriv.ncols() {
            assert!((endpoint_deriv[[0, j]] - endpoint_deriv[[i, j]]).abs() < 1e-12);
        }
    }
}

#[test]
fn cyclic_derivative_penalty_wraps_and_has_constant_nullspace() {
    let s = cyclic_bspline_derivative_penalty_matrix(3, 10, 1.0, 2).unwrap();
    assert_eq!(s.nrows(), 10);
    assert_eq!(s.ncols(), 10);

    let ones = Array2::from_elem((10, 1), 1.0);
    let penalized = s.dot(&ones);
    let scale = s.iter().fold(0.0_f64, |m, value| m.max(value.abs()));
    assert!(penalized.iter().all(|v| v.abs() < 1e-12 * scale));

    for i in 0..10 {
        for j in 0..10 {
            assert!((s[[i, j]] - s[[(i + 1) % 10, (j + 1) % 10]]).abs() < 1e-12 * scale);
            assert_eq!(s[[i, j]], s[[j, i]]);
        }
    }
}

#[test]
fn periodic_bspline_terms_build_with_cyclic_penalty() {
    let x = array![0.0, 0.125, 0.25, 0.5, 0.75, 1.0];
    let data = Array2::from_shape_vec((x.len(), 1), x.to_vec()).unwrap();
    let term = SmoothTermSpec {
        frozen_parametric_residualization: None,
        name: "periodic_u".to_string(),
        basis: SmoothBasisSpec::BSpline1D {
            feature_col: 0,
            spec: BSplineBasisSpec {
                degree: 3,
                penalty_order: 2,
                knotspec: BSplineKnotSpec::PeriodicUniform {
                    data_range: (0.0, 1.0),
                    num_basis: 10,
                    adaptive: false,
                },
                double_penalty: true,
                identifiability: BSplineIdentifiability::None,
                boundary: OneDimensionalBoundary::Open,
                boundary_conditions: Default::default(),
            },
        },
        shape: ShapeConstraint::None.into(),
        joint_null_rotation: None,
    };
    let mut spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![term],
        level: Default::default(),
    };
    let design = build_term_collection_design(data.view(), &spec).unwrap();
    assert_eq!(design.smooth.terms.len(), 1);
    // Without centering the constant function survives. The harmonic cyclic
    // roughness leaves the constant and the fundamental harmonic unpenalized,
    // and their function-space ridge must remain separate from roughness
    // (#2783); dropping it would leave an unpenalized alias of the global
    // intercept.
    let penalties = &design.smooth.terms[0].active_penalties;
    assert_eq!(penalties.len(), 2);
    let roughness = penalties
        .iter()
        .find(|penalty| matches!(penalty.info.source, gam::terms::basis::PenaltySource::Primary))
        .expect("cyclic roughness penalty");
    let null_ridge = penalties
        .iter()
        .find(|penalty| {
            matches!(
                penalty.info.source,
                gam::terms::basis::PenaltySource::DoublePenaltyNullspace
            )
        })
        .expect("surviving null-function penalty");
    // The constant is annihilated exactly. The fundamental's spline representer
    // keeps a little alias energy, but the builder DECLARES the {1, sin, cos}
    // frame and the declaration decides the block's nullity (4dc7cd0f23): the
    // alias energy is not curvature, so `log|S|₊` must not price it (#2445).
    // The ridge spans the same frame.
    assert_eq!(roughness.nullity, 3);
    assert_eq!(null_ridge.nullity, null_ridge.matrix.ncols() - 3);
    let ones = ndarray::Array1::ones(roughness.matrix.ncols());
    assert!(
        roughness.matrix.dot(&ones).iter().all(|value| value.abs() < 1e-12)
    );
    assert!(ones.dot(&null_ridge.matrix.dot(&ones)) > 0.0);
    // Positive control for the harmonic seminorm: the discrete frequency-one mode
    // (the representer of sin θ) costs a vanishing fraction of the frequency-two
    // mode. The plain derivative roughness `∮(f'')²` charges them 1 : 16 up to
    // the basis's attenuation, far above this bar.
    let mode = |frequency: f64| {
        ndarray::Array1::from_shape_fn(roughness.matrix.ncols(), |a| {
            (2.0 * std::f64::consts::PI * frequency * a as f64 / roughness.matrix.ncols() as f64)
                .sin()
        })
    };
    let rayleigh = |v: &ndarray::Array1<f64>| v.dot(&roughness.matrix.dot(v)) / v.dot(v);
    let (fundamental, second) = (mode(1.0), mode(2.0));
    assert!(
        rayleigh(&fundamental) < 1e-3 * rayleigh(&second),
        "harmonic roughness must not charge the fundamental: {} vs second harmonic {}",
        rayleigh(&fundamental),
        rayleigh(&second)
    );

    // Centering removes the constant direction. The fundamental survives the
    // centering, so the cyclic smooth keeps a rank-2 null-function ridge with an
    // identified second lambda on top of a numerically full-rank roughness; only
    // a ridge with NO surviving null direction would carry an unidentified
    // lambda (#874). Test the constraint explicitly instead of assuming that
    // periodic knots override the caller's identifiability choice.
    let SmoothBasisSpec::BSpline1D { spec: basis_spec, .. } = &mut spec.smooth_terms[0].basis
    else {
        panic!("expected the declared B-spline basis");
    };
    basis_spec.identifiability = BSplineIdentifiability::WeightedSumToZero { weights: None };
    let centered = build_term_collection_design(data.view(), &spec).unwrap();
    let centered_penalties = &centered.smooth.terms[0].active_penalties;
    assert_eq!(centered_penalties.len(), 2);
    let centered_roughness = centered_penalties
        .iter()
        .find(|penalty| matches!(penalty.info.source, gam::terms::basis::PenaltySource::Primary))
        .expect("centered cyclic roughness penalty");
    let centered_ridge = centered_penalties
        .iter()
        .find(|penalty| {
            matches!(
                penalty.info.source,
                gam::terms::basis::PenaltySource::DoublePenaltyNullspace
            )
        })
        .expect("centered fundamental-harmonic ridge");
    // The declared frame survives the centering as `{sin, cos}`: the constant is
    // gone, and the fundamental is still declared null (4dc7cd0f23), so the
    // centered roughness counts those two directions null and the ridge charges
    // exactly them.
    assert_eq!(centered_roughness.nullity, 2);
    assert_eq!(
        centered_roughness.matrix.ncols(),
        roughness.matrix.ncols() - 1
    );
    assert_eq!(centered_ridge.info.effective_rank, 2);

    let built = build_bspline_basis_1d(
        x.view(),
        &BSplineBasisSpec {
            degree: 3,
            penalty_order: 2,
            knotspec: BSplineKnotSpec::PeriodicUniform {
                data_range: (0.0, 1.0),
                num_basis: 10,
                adaptive: false,
            },
            double_penalty: false,
            identifiability: BSplineIdentifiability::None,
            boundary: OneDimensionalBoundary::Open,
            boundary_conditions: Default::default(),
        },
    )
    .unwrap();
    match &built.metadata {
        gam::terms::basis::BasisMetadata::BSpline1D { periodic, .. } => {
            assert_eq!(*periodic, Some((0.0, 1.0, 10)));
        }
        other => panic!("unexpected metadata {other:?}"),
    }
}

/// The period was once dropped for the observed range in some spellings (#815, #816).
#[test]
fn every_cyclic_spelling_builds_one_periodic_basis() {
    let t: Vec<f64> = grid(40).iter().map(|u| 5.0 * u).collect();
    let data = dataset(&[("y", &t), ("t", &t)]);
    let shape = |term: &str| {
        let spec = term_spec(&format!("y ~ {term}"), &data).expect(term);
        let SmoothBasisSpec::BSpline1D { spec, .. } = &spec.smooth_terms[0].basis else {
            panic!("`{term}` is not a B-spline");
        };
        match spec.knotspec {
            BSplineKnotSpec::PeriodicUniform { data_range, num_basis, .. } => {
                (data_range, num_basis)
            }
            ref other => panic!("`{term}` is not periodic: {other:?}"),
        }
    };
    let turn = (0.0, TAU);
    for term in [
        "s(t, bs=cyclic, k=9, period=2*pi)",
        "s(t, periodic=true, k=9, period=2*pi)",
        "cyclic(t, k=9, period=2*pi)",
        "cyclic(t, k=9, period=6.283185307179586)",
        "cyclic(t, k=9, period_start=0, period_end=2*pi)",
        "cyclic(t, k=9, period_start=0, period_end=6.283185307179586)",
    ] {
        assert_eq!(shape(term), (turn, 9), "`{term}`");
    }
    let default = shape("cyclic(t, period_start=0, period_end=2*pi)");
    assert_eq!(shape("s(t, periodic=true, period_start=0, period_end=2*pi)"), default);
    assert_eq!(shape("cyclic(t, k=9)"), ((0.0, 5.0), 9));
    let refused = term_spec("y ~ s(t, type=periodic, k=9, period=1)", &data).expect_err("type=");
    assert!(refused.contains("use `bs`"), "{refused}");
}

#[test]
fn cylinder_formula_builds_tensor_with_periodic_margin() {
    let theta = [0.0, TAU, TAU / 2.0];
    let data = dataset(&[("y", &[0.0; 3]), ("theta", &theta), ("h", &[0.25, 0.25, 0.75])]);
    let terms = term_spec("y ~ s(theta, h, periodic=[0], period=[2*pi, None], k=8)", &data)
        .expect("cylinder");
    let SmoothBasisSpec::TensorBSpline { spec, .. } = &terms.smooth_terms[0].basis else {
        panic!("not a tensor product");
    };
    let [around, along] = [0, 1].map(|margin| &spec.marginalspecs[margin].knotspec);
    assert!(matches!(around, BSplineKnotSpec::PeriodicUniform { .. }), "{around:?}");
    assert!(matches!(along, BSplineKnotSpec::Generate { .. }), "{along:?}");
    let design = build_term_collection_design(data.values.view(), &terms).expect("design");
    let columns = design.smooth.term_designs[0].to_dense();
    for (start, end) in columns.row(0).iter().zip(columns.row(1)) {
        assert!((start - end).abs() < 1e-12, "{start} at 0 and {end} at 2π");
    }
}

#[test]
fn radial_periodic_smooth_uses_ghost_centers_but_freezes_original_centers() {
    let data = array![[0.0, 0.0], [TAU / 2.0, 0.5], [TAU, 1.0]];
    let centers: Array2<f64> = data.clone();
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "s(theta,h)".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: vec![0, 1],
                spec: MaternBasisSpec {
                    center_strategy: CenterStrategy::UserProvided(centers.clone()),
                    periodic: Some(vec![Some(TAU), None]),
                    length_scale: gam::terms::basis::MaternLengthScale::fixed(1.0),
                    nu: MaternNu::FiveHalves,
                    include_intercept: false,
                    double_penalty: true,
                    identifiability: MaternIdentifiability::None,
                    aniso_log_scales: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
        level: Default::default(),
    };

    let design = build_term_collection_design(data.view(), &spec).expect("radial periodic design");
    let dense = design.smooth.term_designs[0].to_dense();
    assert_eq!(dense.nrows(), 3);
    assert_eq!(
        dense.ncols(),
        centers.nrows() * 3,
        "one periodic axis should add ±period ghosts"
    );

    match &design.smooth.terms[0].metadata {
        gam::terms::basis::BasisMetadata::Matern {
            centers: frozen,
            periodic,
            ..
        } => {
            assert_eq!(
                frozen.nrows(),
                centers.nrows(),
                "metadata stores unexpanded centers"
            );
            assert_eq!(periodic.as_ref().unwrap()[0], Some(TAU));
        }
        other => panic!("expected Matern metadata, got {other:?}"),
    }
}
