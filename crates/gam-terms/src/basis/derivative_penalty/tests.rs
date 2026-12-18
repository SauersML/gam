//! A penalty is the integral of a squared derivative, whatever the knots, the degree and the units.
//! The integrals are known without a quadrature: on an interval for the powers that span the
//! splines, and on a circle for the splines themselves.

use super::*;
use std::f64::consts::TAU;

fn factorial(n: usize) -> f64 {
    (1..=n).map(|k| k as f64).product()
}

fn binomial(n: usize, k: usize) -> f64 {
    factorial(n) / (factorial(k) * factorial(n - k))
}

/// `(x − start)^power` from `start` on, and 0 before it. All powers up to the degree from the left
/// end, and the highest one from each inner knot, span the splines.
#[derive(Clone, Copy, Debug)]
struct Power {
    start: f64,
    power: usize,
}

impl Power {
    /// By Marsden's identity: for each B-spline, the mean over all products of `power` distances
    /// from `start` to its inner knots.
    fn coefficients(self, knots: &Array1<f64>, degree: usize) -> Array1<f64> {
        let count = knots.len() - degree - 1;
        Array1::from_shape_fn(count, |i| {
            let mut sums = vec![0.0_f64; self.power + 1];
            sums[0] = 1.0;
            for knot in knots.slice(s![i + 1..=i + degree]) {
                for j in (1..=self.power).rev() {
                    sums[j] += (knot - self.start).max(0.0) * sums[j - 1];
                }
            }
            sums[self.power] / binomial(degree, self.power)
        })
    }

    /// `∫ f^(order)(x) g^(order)(x) dx` up to `end`, as a sum of positive terms.
    fn integral(self, other: Self, order: usize, end: f64) -> f64 {
        let (near, far) = if self.start < other.start { (other, self) } else { (self, other) };
        let (Some(n), Some(k)) = (near.power.checked_sub(order), far.power.checked_sub(order))
        else {
            return 0.0;
        };
        let (gap, width) = (near.start - far.start, end - near.start);
        let term = |j: usize| {
            let powers = gap.powi((k - j) as i32) * width.powi((n + j + 1) as i32);
            binomial(k, j) * powers / (n + j + 1) as f64
        };
        let factors = factorial(near.power) / factorial(n) * factorial(far.power) / factorial(k);
        factors * (0..=k).map(term).sum::<f64>()
    }
}

/// For any two of the functions, given with their coefficients, `penalty` has the integral of the
/// product of their derivatives.
fn assert_integrals(
    case: &str,
    penalty: &Array2<f64>,
    functions: &[(Power, Array1<f64>)],
    order: usize,
    end: f64,
) {
    // How much of the smooth functions cancels grows with the order and with the nearest knots.
    let bar = [1e-12, 1e-12, 3e-11, 2e-9, 2e-9][order];
    let largest = penalty.mapv(f64::abs);
    for (f, left) in functions {
        for (g, right) in functions {
            let found = left.dot(&penalty.dot(right));
            let want = f.integral(*g, order, end);
            let size = f.integral(*f, order, end).sqrt() * g.integral(*g, order, end).sqrt();
            let allowed = if size > 0.0 {
                bar * size
            } else {
                // A free function: nothing is left but the rounding of the sum.
                1e-12 * left.mapv(f64::abs).dot(&largest.dot(&right.mapv(f64::abs)))
            };
            assert!(
                (found - want).abs() <= allowed,
                "{case}: {found:e} for {f:?} and {g:?}, not {want:e}"
            );
        }
    }
}

/// Splines on an interval, and the I-splines that are their sums from the right and 0 at the left
/// end, for knots far apart, close together and doubled, on years as on a range of `1e-13`.
#[test]
fn a_penalty_is_the_integral_of_a_squared_derivative() {
    let inner: [(&[f64], usize); 3] = [
        (&[0.11, 0.37, 0.52, 0.86], 4),
        (&[0.03, 0.21, 0.22, 0.68, 0.94], 3),
        (&[0.25, 0.5, 0.5, 0.75], 4),
    ];
    for (low, high) in [(-1.7_f64, 2.4_f64), (0.0, 1.0), (0.0, 1e-13), (1900.0, 2024.0)] {
        for (shares, highest) in inner {
            // At a double knot, a spline has one derivative less.
            let lost = usize::from(shares.windows(2).any(|pair| pair[0] == pair[1]));
            for degree in 1 + lost..=highest {
                let places = shares.iter().map(|share| low + share * (high - low));
                let knots = clamped_knots((low, high), places.clone(), degree);
                let from_the_end = (0..=degree).map(|power| Power { start: low, power });
                let splines: Vec<_> = from_the_end
                    .chain(places.map(|start| Power { start, power: degree }))
                    .map(|f| (f, f.coefficients(&knots, degree)))
                    .collect();
                // Without the constant, which no I-spline has.
                let i_splines: Vec<_> = splines[1..]
                    .iter()
                    .map(|(f, b)| (*f, &b.slice(s![1..]) - &b.slice(s![..-1])))
                    .collect();
                for order in 0..=degree - lost {
                    let case =
                        format!("degree {degree}, order {order}, {shares:?} of ({low}, {high})");
                    let factor = if order == 0 {
                        bspline_mass_factor(knots.view(), degree)
                    } else {
                        bspline_derivative_penalty_factor(knots.view(), degree, order)
                    };
                    let factor = fast_ata(&factor.expect("factor"));
                    assert_integrals(&format!("factor, {case}"), &factor, &splines, order, high);
                    if order > 0 {
                        let penalty =
                            bspline_derivative_penalty_matrix(knots.view(), degree, order)
                                .expect("penalty");
                        assert_eq!(penalty, penalty.t(), "{case}");
                        assert_integrals(&case, &penalty, &splines, order, high);
                    }
                    if degree == 1 {
                        continue;
                    }
                    let penalty = if order == 0 {
                        ispline_function_gram(knots.view(), degree - 1).expect("products")
                    } else {
                        let built =
                            ispline_function_penalties(knots.view(), degree - 1, order, false)
                                .expect("penalty");
                        assert_eq!(built.roughness_nullspace_dim, order - 1);
                        built.roughness
                    };
                    let case = format!("I-splines, {case}");
                    assert_integrals(&case, &penalty, &i_splines, order, high);
                }
            }
        }
    }
}

/// `∮ B_i^(m) B_j^(m)` for `count` equal functions on a circle, at the distance `h`. It is
/// `(−1)^m h^(1−2m) N^(2m)` for the cardinal spline `N` of the degree `2p + 1`, as far from its
/// middle as the two are apart. There all terms are whole numbers.
fn circle(degree: usize, count: usize, period: f64, order: usize) -> Array2<f64> {
    let (joined, power) = (2 * degree + 1, 2 * (degree - order) + 1);
    let sign = |k: usize| -> f64 { if k % 2 == 0 { 1.0 } else { -1.0 } };
    let step = period / count as f64;
    let scale = sign(order) * step.powi(1 - 2 * order as i32) / factorial(power);
    let spline = |x: usize| -> f64 {
        (0..x)
            .map(|k| sign(k) * binomial(joined + 1, k) * ((x - k) as f64).powi(power as i32))
            .sum()
    };
    Array2::from_shape_fn((count, count), |(i, j)| {
        let apart = (1..=joined).filter(|x| (x + j) % count == (i + degree + 1) % count);
        scale * apart.map(&spline).sum::<f64>()
    })
}

/// No entry is off by more than `bar` times the largest one.
fn assert_close(case: &str, found: &Array2<f64>, want: &Array2<f64>, bar: f64) {
    let largest = |matrix: &Array2<f64>| matrix.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let (gap, size) = (largest(&(found - want)), largest(want));
    assert!(gap <= bar * size, "{case}: off by {gap:e} of {size:e}");
}

/// Also where the circle is so small that a function meets its own other end.
#[test]
fn a_penalty_on_a_circle_is_the_integral_of_a_squared_derivative() {
    for degree in 1..=4 {
        for count in [degree + 1, degree + 2, 9] {
            for period in [1.0, 2.75, 1e-13] {
                for order in 0..=degree {
                    let case = format!("degree {degree}, {count} of {period}, order {order}");
                    let want = circle(degree, count, period, order);
                    let factor = if order == 0 {
                        cyclic_mass_factor(degree, count, period)
                    } else {
                        cyclic_bspline_derivative_penalty_factor(degree, count, period, order)
                    };
                    let factor = fast_ata(&factor.expect("factor"));
                    assert_close(&format!("factor, {case}"), &factor, &want, 1e-12);
                    if order > 0 {
                        let penalty =
                            cyclic_bspline_derivative_penalty_matrix(degree, count, period, order)
                                .expect("penalty");
                        assert_eq!(penalty, penalty.t(), "{case}");
                        assert_close(&case, &penalty, &want, 1e-12);
                    }
                }
            }
        }
    }
}

/// The harmonic roughness is `∮ (f^(m) + ω² (f − f̄)^(m−2))²`. By parts, its middle term is
/// `−2ω² ∮ (f^(m−1))²`. A level and the first wave are free, up to what a spline misses of a wave.
#[test]
fn a_level_and_the_first_wave_are_free_on_a_circle() {
    for (degree, count) in [(2, 3), (3, 4), (3, 24), (4, 9)] {
        for period in [1.0, 3.5, 0.25] {
            for order in 2..=degree {
                let omega_squared = (TAU / period).powi(2);
                let mut want = circle(degree, count, period, order)
                    - circle(degree, count, period, order - 1) * (2.0 * omega_squared)
                    + circle(degree, count, period, order - 2) * omega_squared.powi(2);
                if order == 2 {
                    // `∮ f̄²`, for the mean of the coefficients.
                    want -= omega_squared.powi(2) * period / (count * count) as f64;
                }
                let factor = cyclic_bspline_harmonic_penalty_factor(degree, count, period, order)
                    .expect("factor");
                let case = format!("degree {degree}, {count} of {period}, order {order}");
                assert_close(&case, &fast_ata(&factor), &want, 1e-11);
            }
        }
    }

    let count = 24;
    let wave = |frequency: usize, phase: f64| {
        Array1::from_shape_fn(count, |a| {
            (TAU * (frequency * a) as f64 / count as f64 + phase).sin()
        })
    };
    let frame = cyclic_harmonic_null_frame(count).expect("frame");
    assert_close("the frame's products", &fast_ata(&frame), &Array2::eye(3), 1e-12);
    let free = wave(1, 0.3) + 0.7;
    let left = &free - &frame.dot(&frame.t().dot(&free));
    assert!(left.iter().all(|entry| entry.abs() < 1e-12), "outside the frame: {left}");
    for order in [2, 3] {
        let factor =
            cyclic_bspline_harmonic_penalty_factor(3, count, 1.0, order).expect("factor");
        let roughness = |f: ArrayView1<f64>| {
            let rows = factor.dot(&f);
            rows.dot(&rows) / f.dot(&f)
        };
        let second = roughness(wave(2, 0.3).view());
        for (index, column) in frame.columns().into_iter().enumerate() {
            let share = roughness(column) / second;
            assert!(share < 1e-3, "order {order}: column {index} has {share:e} of the second wave");
        }
    }
}

/// The ridge of an I-spline basis is the square of a function's part along the straight line, which
/// the roughness leaves free, and nothing of the rest: `G l lᵀ G / (lᵀ G l)`, with the functions'
/// products `G` and the line `l`.
#[test]
fn the_ridge_charges_the_free_line_alone() {
    let degree = 3;
    let knots = clamped_knots((0.0, 1.0), [0.08, 0.31, 0.73, 0.95], degree);
    let built = ispline_function_penalties(knots.view(), degree - 1, 2, true).expect("penalties");
    let ridge = built.nullspace_shrinkage.expect("a ridge");
    let line = Power { start: 0.0, power: 1 }.coefficients(&knots, degree);
    let line = &line.slice(s![1..]) - &line.slice(s![..-1]);
    let products = ispline_function_gram(knots.view(), degree - 1).expect("products");
    let along = products.dot(&line);
    let want = Array2::from_shape_fn(ridge.dim(), |(i, j)| along[i] * along[j] / line.dot(&along));
    assert_close("ridge", &ridge, &want, 1e-10);
}

/// An integral that is infinite, not defined, or not a number that a matrix can hold.
#[test]
fn a_penalty_without_a_finite_value_is_refused() {
    let open = |inner: &[f64], degree: usize, order: usize| {
        let knots = clamped_knots((0.0, 1.0), inner.iter().copied(), degree);
        bspline_derivative_penalty_matrix(knots.view(), degree, order).expect_err("refused")
    };
    let closed = |degree: usize, count: usize, period: f64, order: usize| {
        cyclic_bspline_derivative_penalty_matrix(degree, count, period, order)
            .expect_err("refused")
    };
    let steps = "the second derivative of steps";
    for (case, error) in [(steps, open(&[0.2, 0.4, 0.6], 1, 2)), (steps, closed(1, 8, 1.0, 2))] {
        assert!(
            matches!(error, BasisError::InsufficientDegreeForDerivative { .. }),
            "{case}: {error}"
        );
    }
    let error = open(&[0.25, 0.5, 0.5, 0.5, 0.75], 3, 2);
    assert!(matches!(error, BasisError::InvalidKnotVector(_)), "a jump of the slope: {error}");
    for (case, error) in [
        ("a period whose third power overflows", closed(3, 8, 1e200, 2)),
        // The scale itself is still a number.
        ("a period whose penalty overflows", closed(3, 64, 1e-102, 2)),
        ("fewer functions than one has pieces", closed(3, 3, 1.0, 2)),
        ("no period", closed(3, 8, 0.0, 2)),
    ] {
        assert!(matches!(error, BasisError::InvalidInput(_)), "{case}: {error}");
    }
}
