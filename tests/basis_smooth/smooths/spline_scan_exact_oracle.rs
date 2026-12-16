//! The spline scan passes over the rows twice, in O(n). Its result is the posterior of an
//! integrated Wiener process, which this file also takes from the dense precision matrix of
//! all states. Of order 3 the first two rows need a smoother of their own (#1044).

use faer::Side;
use gam::faer_ndarray::FaerCholesky;
use gam::solver::spline_scan::{fit_spline_scan, fit_spline_scan_at};
use ndarray::{Array2, Axis, concatenate, s};

/// `a⁻¹ b` and the logarithm of the determinant of `a`. The entries of `a` span ten orders
/// of magnitude, so it is scaled to a unit diagonal and the solution is refined.
fn solve(a: &Array2<f64>, b: &Array2<f64>) -> (Array2<f64>, f64) {
    let scale = a.diag().mapv(|v| v.sqrt().recip()).insert_axis(Axis(1));
    let scaled = a * &scale * scale.t();
    let right = b * &scale;
    let factor = scaled.cholesky(Side::Lower).expect("a positive definite matrix");
    let mut x = factor.solve_mat(&right);
    for _ in 0..4 {
        let left = &right - &scaled.dot(&x);
        x += &factor.solve_mat(&left);
    }
    let log_determinant = 2.0 * (factor.diag().mapv(f64::ln).sum() - scale.mapv(f64::ln).sum());
    (x * &scale, log_determinant)
}

struct Dense {
    mean: Vec<f64>,
    var: Vec<f64>,
    /// Up to a constant that does not depend on the smoothing parameter.
    restricted_loglik: f64,
}

/// The state at a node holds the function and its first `order - 1` derivatives. A node of
/// weight zero has no observation.
fn dense(nodes: &[f64], y: &[f64], w: &[f64], log_lambda: f64, order: usize) -> Dense {
    let factorial = |k: usize| (1..=k).map(|v| v as f64).product::<f64>();
    let size = order * nodes.len();
    let mut precision = Array2::<f64>::zeros((size, size));
    for (t, pair) in nodes.windows(2).enumerate() {
        let step = pair[1] - pair[0];
        // The next state less the Taylor series of this one, and the covariance of that.
        let increment = Array2::from_shape_fn((order, 2 * order), |(i, j)| match j {
            j if j == order + i => 1.0,
            j if (i..order).contains(&j) => -step.powi((j - i) as i32) / factorial(j - i),
            _ => 0.0,
        });
        let covariance = Array2::from_shape_fn((order, order), |(i, j)| {
            let power = 2 * order - 1 - i - j;
            step.powi(power as i32)
                / (factorial(order - 1 - i) * factorial(order - 1 - j) * power as f64)
        });
        let states = order * t..order * (t + 2);
        precision
            .slice_mut(s![states.clone(), states])
            .scaled_add(log_lambda.exp(), &increment.t().dot(&solve(&covariance, &increment).0));
    }
    let mut right = Array2::zeros((size, 1));
    for t in 0..nodes.len() {
        precision[[order * t, order * t]] += w[t];
        right[[order * t, 0]] = w[t] * y[t];
    }
    let all = concatenate![Axis(1), right, Array2::eye(size)];
    let (solved, log_determinant) = solve(&precision, &all);
    let squares: f64 = y.iter().zip(w).map(|(y, w)| w * y * y).sum();
    let explained = right.column(0).dot(&solved.column(0));
    let free = (order * (nodes.len() - 1)) as f64 * log_lambda;
    Dense {
        mean: (0..nodes.len()).map(|t| solved[[order * t, 0]]).collect(),
        var: (0..nodes.len()).map(|t| solved[[order * t, order * t + 1]]).collect(),
        restricted_loglik: 0.5 * (free - log_determinant - squares + explained),
    }
}

type Columns = [Vec<f64>; 3];

/// Irregular rows with a hole between 0.45 and 0.7, and unequal weights.
fn with_a_hole() -> Columns {
    let place = |u: f64| if u < 0.45 { u } else { 0.7 + (u - 0.45) * 0.55 };
    columns((0..80).map(|i| place(f64::from(i) / 79.0)), |x| (6.0 * x).sin() + 0.5 * x * x)
}

/// The precision of order 3 grows with the fifth power of the density of the rows. On dense
/// rows it would be the dense matrix that is wrong, so these are one apart.
fn one_apart() -> Columns {
    columns((0..18).map(f64::from), |x| (0.6 * x).sin() + 0.04 * x * x)
}

fn columns(x: impl Iterator<Item = f64>, truth: fn(f64) -> f64) -> Columns {
    let x: Vec<f64> = x.collect();
    let noise = |i: usize| ((i as f64 * 0.618_033_988_749_894_9).fract() - 0.5) * 0.3;
    let y = x.iter().enumerate().map(|(i, &x)| truth(x) + noise(i)).collect();
    let w = (0..x.len()).map(|i| 1.0 + 0.5 * (i % 3) as f64).collect();
    [x, y, w]
}

/// Two posteriors are the same if they differ by a millionth of their own width.
#[track_caller]
fn assert_same(what: &str, scan: (f64, f64), dense: (f64, f64)) {
    let gap = (scan.0 - dense.0).abs() / dense.1.sqrt();
    assert!(gap <= 1e-6, "{what}: the mean is {} not {}", scan.0, dense.0);
    let gap = (scan.1 / dense.1 - 1.0).abs();
    assert!(gap <= 1e-6, "{what}: the variance is {} not {}", scan.1, dense.1);
}

#[test]
fn the_scan_is_the_dense_posterior() {
    for (order, [x, y, w], log_lambdas) in [
        (2, with_a_hole(), [-2.0, -1.0, 1.5, 3.0, 5.0]),
        (3, one_apart(), [-2.0, -0.5, 0.0, 1.5, 2.0]),
    ] {
        let mut constant = None;
        for log_lambda in log_lambdas {
            let scan = fit_spline_scan_at(&x, &y, &w, log_lambda, Some(1.0), order).expect("a fit");
            let dense = dense(&x, &y, &w, log_lambda, order);
            for t in 0..x.len() {
                let what = format!("order {order}, log λ = {log_lambda}, row {t}");
                assert_same(&what, (scan.mean[t], scan.var[t]), (dense.mean[t], dense.var[t]));
            }
            let gap = scan.restricted_loglik - dense.restricted_loglik;
            let first = *constant.get_or_insert(gap);
            assert!(
                (gap - first).abs() <= 1e-7 * dense.restricted_loglik.abs().max(1.0),
                "order {order}: the criteria differ by {first}, but by {gap} at {log_lambda}"
            );
        }
    }
}

/// The first two intervals of order 3 again have formulas of their own.
#[test]
fn the_scan_between_rows_is_the_dense_posterior() {
    let [x, y, w] = one_apart();
    let mut nodes: Vec<[f64; 3]> = (0..x.len()).map(|t| [x[t], y[t], w[t]]).collect();
    let between = [0, 1, 2, 5, 15].map(|t| 0.5 * (x[t] + x[t + 1]));
    nodes.extend(between.map(|x| [x, 0.0, 0.0]));
    nodes.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let [at, observed, weights] = [0, 1, 2].map(|j| nodes.iter().map(|node| node[j]).collect());
    let at: Vec<f64> = at;
    for order in [2, 3] {
        let scan = fit_spline_scan_at(&x, &y, &w, 0.0, Some(1.0), order).expect("a fit");
        let dense = dense(&at, &observed, &weights, 0.0, order);
        for (t, &x) in at.iter().enumerate() {
            let what = format!("order {order}, x = {x}");
            let scan = scan.predict(x).expect("a prediction");
            assert_same(&what, scan, (dense.mean[t], dense.var[t]));
        }
    }
}

#[test]
fn the_scan_crosses_a_hole_with_a_wider_band() {
    let [x, y, w] = with_a_hole();
    for order in [2, 3] {
        let fit = fit_spline_scan(&x, &y, &w, order).expect("a fit");
        let [left, middle, right] = [0.44, 0.575, 0.71].map(|x| fit.predict(x).expect("a value"));
        assert!(middle.1 > left.1.max(right.1), "order {order}: {left:?} {middle:?} {right:?}");
        let ends = left.0.min(right.0) - 0.75..left.0.max(right.0) + 0.75;
        assert!(ends.contains(&middle.0), "order {order}: {} is not in {ends:?}", middle.0);
    }
}
