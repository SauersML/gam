//! An I-spline is the integral of a B-spline of one degree less, scaled to grow by 1. Its three
//! evaluators differ in what they do outside of the knots' domain: hold the value, go on in a
//! straight line, or follow the integral over the whole line.

use super::bspline_rows::tests::{Case, by_definition, cases, domain_points};
use super::*;
use ndarray::aview1;

/// The `order`-th derivative of column `column`, from 1 on, by the recursive definition of
/// B-splines. At a knot it is the one from the right, or from the left if `from_left`.
fn slope(case: &Case, column: usize, order: usize, x: f64, from_left: bool) -> f64 {
    let knots = case.knots.as_slice().expect("contiguous");
    let width = knots[column + 1 + case.degree] - knots[column + 1];
    let spline = by_definition(knots, column + 1, case.degree - 1, order - 1, x, from_left);
    case.degree as f64 / width * spline
}

/// The integral of the first derivative over `[from, to]`, with a rule that is exact between knots.
fn growth(case: &Case, column: usize, from: f64, to: f64) -> f64 {
    let (nodes, weights) = gam_math::special::gauss_legendre(4);
    let spans = case.knots.windows(2).into_iter();
    spans
        .map(|span| (span[0].max(from), span[1].min(to)))
        .filter(|(low, high)| low < high)
        .map(|(low, high)| {
            let half = 0.5 * (high - low);
            let at = |node: f64| slope(case, column, 1, low + half * (1.0 + node), false);
            half * nodes.iter().zip(&weights).map(|(&node, w)| w * at(node)).sum::<f64>()
        })
        .sum()
}

/// On clamped, open, repeated, near and far knots, for the degrees 1 to 4 and every derivative.
///
/// A sum of B-splines' derivatives has a first derivative that is negative by its rounding (#3288),
/// and once had one that was not 0 where the value was held (#2695).
#[test]
fn an_i_spline_is_the_integral_of_a_b_spline_2695() {
    for case in cases().into_iter().filter(|case| case.degree > 1) {
        let (degree, knots) = (case.degree - 1, case.knots.view());
        let rows = BsplineRows::new(knots, case.degree, 0).expect("rows");
        let (left, right) = rows.domain();
        assert_eq!(ispline_modelling_interval(knots, degree).expect("knots"), Some((left, right)));
        let columns = rows.ncols() - 1;
        let inside = domain_points(&rows);
        let points: Vec<f64> = [left - 1e7, left - 0.3, right + 0.3, right + 1e7]
            .into_iter()
            .chain(knots.iter().copied())
            .chain(inside)
            .collect();
        let data = aview1(&points);

        let held = |order| {
            create_ispline_derivative_dense(data, &case.knots, degree, order).expect("held")
        };
        let ramp = |order| ispline_ramp_basis_dense(data, knots, degree, order).expect("ramp");
        let (value, first, whole) = (held(0), held(1), ramp(0));
        let at_the_end = create_ispline_dense(aview1(&[right]), knots, degree).expect("held");
        let (on, on_slope) =
            ispline_value_and_first_derivative(data, knots, degree).expect("continued");
        assert_eq!([value.dim(), whole.dim(), on.dim()], [(points.len(), columns); 3]);
        for ((row, column), &value) in value.indexed_iter() {
            let x = points[row];
            let at = format!("{}, degree {degree}, column {column} at {x}", case.name);
            let (start, end) = (knots[column + 1], knots[column + 1 + case.degree]);
            let near = |got: f64, want: f64, what: &str| {
                let gap = (got - want).abs();
                assert!(gap <= 1e-13 * want.abs().max(1.0), "{what}, {at}: {got:e}, not {want:e}");
            };

            near(value, growth(&case, column, left, x.min(right)), "held");
            assert!(value == 0.0 || x > start.max(left), "held, {at}: {value:e} before its start");
            let held_later = value == at_the_end[[0, column]];
            assert!(held_later || x < end.min(right), "held, {at}: {value:e} after its end");
            assert!(first[[row, column]] >= 0.0, "held, {at}: it falls");

            near(whole[[row, column]], growth(&case, column, start, x), "whole");
            assert!(whole[[row, column]] == 0.0 || x > start, "whole, {at}: not 0 before it");
            assert!(whole[[row, column]] == 1.0 || x < end, "whole, {at}: not 1 after it");

            let edge = x.clamp(left, right);
            let trend = slope(&case, column, 1, edge, edge == right);
            near(on[[row, column]], value + (x - edge) * trend, "continued");
            near(on_slope[[row, column]], trend, "continued slope");
        }

        for order in 1..=case.degree + 1 {
            let (held, whole) = (held(order), ramp(order));
            let functions = case.degree as f64 + 1.0;
            let band = gam_linalg::roundoff::accumulation_growth(16 * (case.degree + 1))
                * functions.powi(order as i32);
            // The last knot has the derivative from the inside if it is an end of the data, and not
            // where a ramp has just ended.
            let clamped = knots[knots.len() - 2] == knots[knots.len() - 1];
            let last = knots[knots.len() - 1];
            let wanted = |inner: bool| {
                Array2::from_shape_fn((points.len(), columns), |(row, column)| {
                    let x = points[row];
                    if inner && !(left..=right).contains(&x) {
                        return 0.0;
                    }
                    let from_left = if inner { x == right } else { clamped && x == last };
                    slope(&case, column, order, x, from_left)
                })
            };
            let largest = |m: ArrayView1<f64>| m.iter().fold(0.0_f64, |top, v| top.max(v.abs()));
            // One function's rounding is that of its own neighbours. A sum has that of all.
            let want = wanted(true);
            for (column, held) in held.columns().into_iter().enumerate() {
                let bar = band * largest(want.column(column));
                let gap = largest((&held - &want.column(column)).view());
                assert!(gap <= bar, "{}, {degree}, {order}, {column}: {gap:e}", case.name);
            }
            let want = wanted(false);
            let bar = band * want.iter().fold(0.0_f64, |top, v| top.max(v.abs()));
            let gap = (&whole - &want).iter().fold(0.0_f64, |top, v| top.max(v.abs()));
            assert!(gap <= bar, "whole, {}, {degree}, {order}: {gap:e}", case.name);
        }
    }
}

/// #3288: a column varies on a range if it grows somewhere in it, without a tolerance. Between two
/// neighbours of the points here, it does so in the middle or nowhere.
#[test]
fn a_column_varies_where_it_grows_3288() {
    for case in cases().into_iter().filter(|case| case.degree > 1) {
        let (degree, knots) = (case.degree - 1, case.knots.view());
        let (left, right) =
            ispline_modelling_interval(knots, degree).expect("knots").expect("a range");
        let mut points: Vec<f64> = knots.iter().map(|knot| knot.clamp(left, right)).collect();
        points.extend([left - 2.0, left - 1.0, right + 1.0, right + 2.0]);
        points.sort_by(f64::total_cmp);
        points.dedup();
        let middles: Vec<f64> = points.windows(2).map(|pair| 0.5 * (pair[0] + pair[1])).collect();
        let (_, slopes) = ispline_value_and_first_derivative(aview1(&middles), knots, degree)
            .expect("slopes");
        for from in 0..points.len() {
            for to in from + 1..points.len() {
                let found = ispline_columns_varying_on(knots, degree, points[from], points[to])
                    .expect("columns");
                let parts = slopes.slice(s![from..to, ..]);
                let grows: Vec<bool> =
                    parts.columns().into_iter().map(|c| c.iter().any(|&v| v > 0.0)).collect();
                let range = (points[from], points[to]);
                assert_eq!(found, grows, "{}, degree {degree}, {range:?}", case.name);
            }
        }
    }
}

/// #2695: a fit takes derivatives of a warp at an index that moves over its knots. A step in one of
/// them is a step in the objective. All but the last are continuous, at the ends too.
#[test]
fn a_warp_has_no_step_at_its_knots_2695() {
    for degree in 2..=5 {
        for inner in 0..=4 {
            let knots = monotone_warp_knots(-1.0, 2.0, degree, inner).expect("knots");
            assert!((knots[degree] + 1.0).abs() < 1e-14, "{knots}");
            assert!((knots[knots.len() - 1 - degree] - 2.0).abs() < 1e-14, "{knots}");
            for order in 0..degree {
                let beside = |step: f64| {
                    let points = &knots + step;
                    ispline_ramp_basis_dense(points.view(), knots.view(), degree - 1, order)
                        .expect("ramps")
                };
                let (before, after) = (beside(-1e-9), beside(1e-9));
                assert_eq!(before.ncols(), inner + degree);
                let step = (&after - &before).iter().fold(0.0_f64, |top, v| top.max(v.abs()));
                assert!(step < 1e-5, "degree {degree}, {inner} knots, order {order}: {step:e}");
            }
        }
    }
}
