//! B-splines and their derivatives, inside and outside the domain.

use gam::terms::basis::{
    BasisOptions, Dense, KnotSource, PeriodicBSplineBasisSpec, Sparse, SplineScratch,
    bspline_tensor_first_derivative, build_periodic_bspline_basis_1d, create_basis,
    evaluate_bspline_basis_scalar, evaluate_bspline_derivative_scalar,
    periodic_bspline_first_derivative_nd, sphere_first_derivative_nd,
};
use ndarray::{Array1, Array2, ArrayView1, Axis, array, s};

/// The derivatives of the given order at `x`, on which the dense and the sparse builder
/// must agree.
fn design(x: &[f64], knots: &Array1<f64>, degree: usize, order: usize) -> Array2<f64> {
    let options = || match order {
        0 => BasisOptions::value(),
        1 => BasisOptions::first_derivative(),
        _ => BasisOptions::second_derivative(),
    };
    let x = ArrayView1::from(x);
    let source = || KnotSource::Provided(knots.view());
    let (dense, _) = create_basis::<Dense>(x, source(), degree, options()).expect("dense");
    let (sparse, _) = create_basis::<Sparse>(x, source(), degree, options()).expect("sparse");
    let (pattern, values) = sparse.parts();
    let mut gap = dense.as_ref().clone();
    for column in 0..gap.ncols() {
        for i in pattern.col_ptr()[column]..pattern.col_ptr()[column + 1] {
            gap[[pattern.row_idx()[i], column]] -= values[i];
        }
    }
    let largest = dense.iter().fold(1.0_f64, |most, v| most.max(v.abs()));
    assert!(greatest(&gap) < 1e-12 * largest, "order {order}: dense and sparse differ");
    dense.as_ref().clone()
}

fn greatest(matrix: &Array2<f64>) -> f64 {
    matrix.iter().fold(0.0, |most, v| most.max(v.abs()))
}

/// Beyond a domain with repeated end knots the splines go on as straight lines, and beyond
/// one with simple end knots as constants. A point near the end of simple knots was once
/// moved by a period, and the sparse and the scalar evaluator kept a slope there (#1348).
#[test]
fn bspline_designs_match_their_derivatives_and_extend_beyond_the_domain() {
    let layouts = [(6, true, true), (6, false, true), (6, true, false), (37, true, true)];
    let cases = (1..=5_usize).flat_map(|degree| layouts.map(|layout| (degree, layout)));
    for (degree, (spans, even, clamped)) in cases {
        let what = format!("degree {degree}, {spans} spans, even {even}, clamped {clamped}");
        // The knots 0 to `spans` bound the domain from -2 to 3.
        let at = |i: f64| {
            let i = if clamped { i.clamp(0.0, spans as f64) } else { i };
            let u = i / spans as f64;
            5.0 * (if even { u } else { 0.3 * u + 0.7 * u * u }) - 2.0
        };
        let knots: Array1<f64> =
            (0..=spans + 2 * degree).map(|i| at(i as f64 - degree as f64)).collect();
        let design = |x: &[f64], order| design(x, &knots, degree, order);

        let inside: Vec<f64> = (0..3 * spans)
            .map(|i| (at((i / 3) as f64), at((i / 3 + 1) as f64), [0.2, 0.5, 0.8][i % 3]))
            .map(|(low, high, t)| low + t * (high - low))
            .collect();
        let values = design(&inside, 0);
        assert_eq!(values.ncols(), spans + degree, "{what}");
        assert!(values.iter().all(|&v| v > -1e-14), "{what}: a negative value");
        let sums = values.sum_axis(Axis(1));
        assert!(sums.iter().all(|sum| (sum - 1.0).abs() < 1e-12), "{what}: the sums are {sums}");
        let width = at(1.0) - at(0.0);
        let step = 1e-5 * width;
        for order in 1..=degree.min(2) {
            let shifted = |by: f64| {
                let x: Vec<f64> = inside.iter().map(|x| x + by).collect();
                design(&x, order - 1)
            };
            let gap = (shifted(step) - shifted(-step)) / (2.0 * step) - design(&inside, order);
            let gap = greatest(&gap) * width.powi(order as i32);
            assert!(gap < 1e-6, "{what}: derivative {order} is off by {gap}");
        }

        let outside = [-2.7, -2.01, 3.01, 3.4];
        let ends = [-2.0, 3.0];
        let [end_values, end_slopes] = [0, 1].map(|order| design(&ends, order));
        for (row, x) in outside.iter().enumerate() {
            let end = row / 2;
            let slope = &end_slopes.row(end) * if clamped { 1.0 } else { 0.0 };
            let value = &end_values.row(end) + &(&slope * (x - ends[end]));
            let second = Array1::zeros(slope.len());
            let expected = [value, slope, second];
            for (order, expected) in expected.iter().enumerate().take(degree + 1) {
                let gap = &design(&outside, order).row(row) - expected;
                assert!(gap.iter().all(|v| v.abs() < 1e-9), "{what}: order {order} at {x} is off");
            }
        }

        let first = design(&[&inside[..], &outside].concat(), 1);
        for (row, x) in inside.iter().chain(&outside).enumerate() {
            let mut found = vec![0.0; first.ncols()];
            evaluate_bspline_derivative_scalar(*x, knots.view(), degree, &mut found)
                .expect("a slope");
            let gap = &first.row(row) - &Array1::from(found.clone());
            assert!(gap.iter().all(|v| v.abs() < 1e-9), "{what}: the scalar slope at {x}");
            if row < inside.len() {
                let mut scratch = SplineScratch::new(degree);
                evaluate_bspline_basis_scalar(*x, knots.view(), degree, &mut found, &mut scratch)
                    .expect("a value");
                let gap = &values.row(row) - &Array1::from(found);
                assert!(gap.iter().all(|v| v.abs() < 1e-12), "{what}: the scalar value at {x}");
            }
        }
    }
}

/// The derivative of a spline is the difference of two of one degree less. A double knot,
/// at which it jumps, takes the value from the right.
#[test]
fn bspline_derivative_at_a_double_knot_is_the_difference_of_lower_splines() {
    let knots = array![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.5, 2.0, 2.0, 2.0];
    for x in [0.25, 0.5, 0.75, 1.0, 1.25] {
        let mut lower = [0.0; 8];
        let mut slope = [0.0; 7];
        let mut scratch = SplineScratch::new(1);
        evaluate_bspline_basis_scalar(x, knots.view(), 1, &mut lower, &mut scratch)
            .expect("values");
        evaluate_bspline_derivative_scalar(x, knots.view(), 2, &mut slope).expect("slopes");
        let part = |i: usize| {
            let width = knots[i + 2] - knots[i];
            if width > 0.0 { 2.0 * lower[i] / width } else { 0.0 }
        };
        for (i, slope) in slope.iter().enumerate() {
            let expected = part(i) - part(i + 1);
            assert!((slope - expected).abs() < 1e-11, "spline {i} at {x}: {slope}, {expected}");
        }
    }
}

#[test]
fn periodic_bsplines_close_with_their_derivatives() {
    for (degree, columns, period, origin) in
        [(3, 12, 1.0, 0.0), (3, 16, std::f64::consts::TAU, -1.2), (4, 11, 4.7, -0.35)]
    {
        let spec = PeriodicBSplineBasisSpec::new(degree, columns, period, origin, 2);
        let values = |x: &Array1<f64>| {
            build_periodic_bspline_basis_1d(x.view(), &spec).expect("values")
        };
        let slopes = |x: &Array1<f64>| {
            let x = x.clone().insert_axis(Axis(1));
            let range = (origin, origin + period);
            let jet = periodic_bspline_first_derivative_nd(x.view(), range, degree, columns);
            jet.expect("derivatives").index_axis_move(Axis(2), 0)
        };
        let phase = array![0.0, 1e-10, 0.031, 0.123_456, 0.25, 0.47, 0.777, 0.999, 1.0 - 1e-10];
        let x = phase.mapv(|u| origin + period * u);
        let (base, slope) = (values(&x), slopes(&x));
        assert_eq!(base.dim(), (x.len(), columns));
        assert!(base.iter().all(|&v| v > -1e-14), "a negative value");
        assert!(base.sum_axis(Axis(1)).iter().all(|sum| (sum - 1.0).abs() < 1e-12));
        for turns in [-3.0, 1.0, 4.0] {
            let turned = x.mapv(|x| x + turns * period);
            assert!(greatest(&(values(&turned) - &base)) < 1e-11, "{turns} turns move a value");
            assert!(greatest(&(slopes(&turned) - &slope)) < 1e-9, "{turns} turns move a slope");
        }
        // No step at the seam.
        for (matrix, bound) in [(&base, 1e-8), (&slope, 1e-6)] {
            let gap = &matrix.row(1) - &matrix.row(8);
            assert!(gap.iter().all(|v| v.abs() < bound), "a step at the seam: {gap}");
        }
        let step = 1e-6 * period;
        let gap = (values(&(&x + step)) - values(&(&x - step))) / (2.0 * step) - &slope;
        assert!(greatest(&gap) < 1e-5, "the slope is off by {}", greatest(&gap));
    }
}

#[test]
fn tensor_and_sphere_jets_are_derivatives() {
    let knots = [
        array![0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0],
        array![0.0, 0.0, 0.0, 0.4, 0.8, 1.0, 1.0, 1.0],
    ];
    let views = [knots[0].view(), knots[1].view()];
    let at = [0.33, 0.61];
    let point = array![[at[0], at[1]]];
    let jet = bspline_tensor_first_derivative(point.view(), &views, &[2, 2]).expect("a jet");
    let product = |at: [f64; 2]| -> Vec<f64> {
        let [one, other] = [0, 1].map(|axis| design(&[at[axis]], &knots[axis], 2, 0));
        one.iter().flat_map(|a| other.iter().map(move |b| a * b)).collect()
    };
    for (axis, by) in [(0, [1e-6, 0.0]), (1, [0.0, 1e-6])] {
        let [up, down] = [1.0, -1.0].map(|sign| product([0, 1].map(|j| at[j] + sign * by[j])));
        for (i, slope) in jet.slice(s![0, .., axis]).iter().enumerate() {
            let expected = (up[i] - down[i]) / 2e-6;
            assert!((slope - expected).abs() < 1e-7, "axis {axis}, {i}: {slope}, {expected}");
        }
    }

    // On the sphere the gradient has no part along the normal.
    let points = array![[0.0, 0.0, 1.0], [0.6, 0.8, 0.0], [0.5, 0.5, 0.5_f64.sqrt()]];
    let centers = Array2::eye(3);
    let jet = sphere_first_derivative_nd(points.view(), centers.view(), 2, true).expect("a jet");
    for (point, gradients) in points.rows().into_iter().zip(jet.outer_iter()) {
        assert!(gradients.dot(&point).iter().all(|v| v.abs() < 1e-10), "{gradients} at {point}");
    }
}
