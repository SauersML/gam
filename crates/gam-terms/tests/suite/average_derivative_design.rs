//! The derivative of a design by a covariate, which average derivatives are made of.

use crate::models::{cubic, curve, design, largest_gap, model, smooth};
use gam_terms::basis::{
    BSplineBasisSpec, BSplineBoundaryConditions, BSplineEndpointBoundaryCondition,
    BSplineIdentifiability, CenterStrategy, SpatialIdentifiability, ThinPlateBasisSpec,
};
use gam_terms::smooth::{
    SmoothBasisSpec, build_term_collection_derivative_design, freeze_term_collection_from_design,
};
use ndarray::{Array1, Array2, Axis};

/// The design of `s(x)` and of `x + s(x)` is differentiated exactly. Two central differences, with
/// the error of the second order taken out, are the reference.
///
/// The spec is frozen. Otherwise each shifted table would be centered on its own rows.
///
/// Beside `x` the curve is `X·T − C·R` with `C = [1 | x]`, and `C` moves with `x` too. Without its
/// part every average derivative of the curve is off by a constant (#2747).
#[test]
fn the_derivative_of_a_design_is_exact() {
    let data = Array2::from_shape_fn((200, 1), |(i, _)| {
        let t = i as f64 / 199.0;
        0.1 + 0.4 * (t + t * t)
    });
    for beside_x in [false, true] {
        let products: &[&[usize]] = if beside_x { &[&[0]] } else { &[] };
        let spec = model(products, [curve("s(x)", cubic((0.0, 1.0), 8))]);
        let fitted = design(data.view(), &spec);
        let frozen = freeze_term_collection_from_design(&spec, &fitted).expect("a frozen spec");
        if beside_x {
            let chart = frozen.smooth_terms[0].frozen_parametric_residualization.as_ref();
            let correction = &chart.expect("the curve shares columns with `x`").correction;
            assert_eq!(correction.nrows(), 2, "C = [1 | x]");
            let taken = correction.row(1).iter().any(|value| value.abs() > 1e-3);
            assert!(taken, "`x` takes next to nothing of the curve: {correction}");
        }
        let central = |step: f64| {
            let [above, below] = [step, -step]
                .map(|step| design((&data + step).view(), &frozen).design.to_dense());
            (above - below) / (2.0 * step)
        };
        let reference = (central(4e-5) * 4.0 - central(8e-5)) / 3.0;
        let exact = build_term_collection_derivative_design(data.view(), &frozen, 0)
            .expect("a derivative design");
        let gap = largest_gap(exact.design.view(), reference.view());
        assert!(gap < 1e-6, "beside `x`: {beside_x}, off by {gap:.1e}");
    }
}

/// The share of `target` outside the span of `design`'s columns.
fn share_outside_span(design: &Array2<f64>, target: &Array1<f64>) -> f64 {
    let mut basis: Vec<Array1<f64>> = Vec::new();
    let orthogonal_part = |basis: &[Array1<f64>], column: &Array1<f64>| {
        let mut rest = column.clone();
        for _ in 0..2 {
            for direction in basis {
                let along = direction.dot(&rest);
                rest.scaled_add(-along, direction);
            }
        }
        rest
    };
    for column in design.columns() {
        let column = column.to_owned();
        let rest = orthogonal_part(&basis, &column);
        let norm = rest.dot(&rest).sqrt();
        if norm > 1e-9 * column.dot(&column).sqrt() {
            basis.push(rest / norm);
        }
    }
    let rest = orthogonal_part(&basis, target);
    (rest.dot(&rest) / target.dot(target)).sqrt()
}

/// A smooth gives up only the functions of its variables that a linear term has. `x:z`
/// is no function of `x`: `y ~ s(x) + x:z` used to lose the straight line in `x`, which
/// no other term has, and `y ~ s(x) + z:x` did not.
#[test]
fn an_interaction_takes_only_its_own_product_from_a_smooth() {
    let data = Array2::from_shape_fn((160, 2), |(i, j)| {
        (i as f64 * [0.618_034, 0.414_214][j]).fract()
    });
    let (x, z) = (data.column(0).to_owned(), data.column(1).to_owned());
    let xz = &x * &z;
    let line = SmoothBasisSpec::BSpline1D { feature_col: 0, spec: cubic((0.0, 1.0), 6) };
    let surface = SmoothBasisSpec::ThinPlate {
        feature_cols: vec![0, 1],
        spec: ThinPlateBasisSpec {
            periodic: None,
            center_strategy: CenterStrategy::EqualMass { num_centers: 12 },
            length_scale: 1.0,
            double_penalty: false,
            identifiability: SpatialIdentifiability::OrthogonalToParametric,
            radial_reparam: None,
        },
        input_scale: None,
    };
    // The basis and the number of variables it carries.
    let (line, surface) = ((&line, 1), (&surface, 2));
    let cases: [((&SmoothBasisSpec, usize), &[usize], Option<&Array1<f64>>); 6] = [
        (line, &[0], Some(&x)),
        (line, &[0, 1], None),
        (line, &[1, 0], None),
        (surface, &[0], Some(&x)),
        (surface, &[0, 1], Some(&xz)),
        (surface, &[1, 0], Some(&xz)),
    ];
    for ((basis, variables), product, taken) in cases {
        let case = format!("product {product:?} beside {}", basis.structural_kind());
        let built = design(data.view(), &model(&[product], [smooth("smooth", basis.clone())]));
        let full = built.design.to_dense();
        for column in [&x, &z].into_iter().take(variables) {
            let outside = share_outside_span(&full, column);
            assert!(outside < 1e-7, "{case}: {outside:.1e} of a variable is in no term");
        }
        if let Some(column) = taken {
            let own = built.smooth.term_designs[0].to_dense();
            let cross = own.t().dot(column);
            let size = own.iter().map(|v| v * v).sum::<f64>().sqrt() * column.dot(column).sqrt();
            let overlap = cross.dot(&cross).sqrt() / size;
            assert!(overlap < 1e-8, "{case}: the smooth keeps {overlap:.1e} of the product");
        }
    }
}

/// A curve that is anchored at a value starts there with slope 0, whatever its coefficients.
#[test]
fn an_anchored_curve_starts_flat_at_its_anchor() {
    let data = Array1::linspace(0.0, 1.0, 41).insert_axis(Axis(1));
    let anchor = 1.75;
    let anchored = BSplineBasisSpec {
        identifiability: BSplineIdentifiability::None,
        boundary_conditions: BSplineBoundaryConditions {
            left: BSplineEndpointBoundaryCondition::Anchored { value: anchor },
            right: BSplineEndpointBoundaryCondition::Free,
        },
        ..cubic((0.0, 1.0), 7)
    };
    let spec = model(&[], [curve("anchored s(x)", anchored)]);
    let value = design(data.view(), &spec);
    let slope = build_term_collection_derivative_design(data.view(), &spec, 0)
        .expect("a derivative design");
    let zero = Array1::<f64>::zeros(value.design.ncols());
    let start = value.apply(zero.view()).expect("the values")[0];
    assert!((start - anchor).abs() < 1e-10, "{start}");
    let start = slope.apply(zero.view()).expect("the slopes")[0];
    assert!(start.abs() < 1e-10, "{start}");
    assert!(slope.affine_offset[0].abs() < 1e-10);
}
