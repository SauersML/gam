//! The residual cascade smooths scattered points with layers of ever finer bumps (#1032).

use super::residual_cascade_auto_route_quality::truth;
use faer::Side;
use gam::faer_ndarray::FaerCholesky;
use gam::solver::residual_cascade::{
    ResidualCascadeDesign, ResidualCascadeError, ResidualCascadeFit, ResidualCascadeState,
    fit_residual_cascade,
};
use gam::test_support::rng::TestRng;
use ndarray::{Array1, Array2, Axis};
use std::f64::consts::PI;

type Truth = fn(&[f64]) -> f64;

struct Data {
    x: [Vec<f64>; 2],
    y: Vec<f64>,
    w: Vec<f64>,
}

impl Data {
    /// Random points in the unit square, after `place` has moved their first covariate.
    fn new(n: usize, sd: f64, seed: u64, place: fn(f64) -> f64, truth: Truth) -> Self {
        let mut rng = TestRng::new(seed);
        let [mut x, mut z, mut y] = [(); 3].map(|()| Vec::with_capacity(n));
        for _ in 0..n {
            let point = [place(rng.unit()), rng.unit()];
            x.push(point[0]);
            z.push(point[1]);
            y.push(truth(&point) + sd * rng.normal());
        }
        let w = (0..n).map(|i| if i % 7 == 0 { 0.5 } else { 1.0 }).collect();
        Self { x: [x, z], y, w }
    }

    fn fit(&self, metric: [f64; 2]) -> Result<ResidualCascadeFit, ResidualCascadeError> {
        fit_residual_cascade(&[&self.x[0], &self.x[1]], &self.y, &self.w, &metric, 2.0)
    }

    fn design(&self, metric: [f64; 2], order: f64, levels: usize) -> ResidualCascadeDesign {
        let x: [&[f64]; 2] = [&self.x[0], &self.x[1]];
        ResidualCascadeDesign::build(&x, &self.y, &self.w, &metric, order, levels)
            .expect("a design")
    }
}

/// The mean of the fit, where it has a positive variance.
fn mean(fit: &ResidualCascadeFit) -> impl Fn(&[f64]) -> f64 {
    |point| {
        let (mean, variance) = fit.predict(point).expect("a prediction");
        assert!(variance > 0.0, "the variance at {point:?} is {variance}");
        mean
    }
}

/// The root mean square error on a grid.
fn error(truth: Truth, predict: impl Fn(&[f64]) -> f64) -> f64 {
    let at = |i: usize| (i as f64 + 0.5) / 30.0;
    let points = (0..900).map(|i| [at(i / 30), at(i % 30)]);
    (points.map(|p| (predict(&p) - truth(&p)).powi(2)).sum::<f64>() / 900.0).sqrt()
}

/// One more layer would not pay for its number of bumps.
#[track_caller]
fn assert_finished(fit: &ResidualCascadeFit) {
    let last = fit.refinement.as_ref().expect("the comparison with one more layer");
    let positive = last.gain >= 0.0 && last.occam >= 0.0 && last.tolerance > 0.0;
    assert!(positive && last.occam.is_finite() && last.tolerance.is_finite(), "{last}");
    assert!(last.gain <= last.tolerance && last.evidence <= 0.0, "{last}");
}

#[test]
fn cascade_recovers_planted_smooth() {
    let fit = Data::new(2500, 0.1, 0x1032_0002, |u| u, truth).fit([1.0, 1.0]).expect("a fit");
    assert!(fit.certificate.solve_rel_residual <= 1e-8);
    assert_finished(&fit);
    let error = error(truth, mean(&fit));
    assert!(error < 0.06, "the error is {error}");
    assert!((0.0025..0.04).contains(&fit.sigma2), "{} is not 0.01", fit.sigma2);
}

/// One bump of the same kind on each point, with an exact choice of the smoothing parameter
/// from a grid. The two norms are equivalent, so the errors differ by a factor.
#[test]
fn cascade_matches_dense_wendland_kernel_solve() {
    let n = 240;
    let data = Data::new(n, 0.05, 0x1032_0008, |u| u, truth);
    let bump = |r: f64| if r < 1.0 { (1.0 - r).powi(4) * (4.0 * r + 1.0) } else { 0.0 };
    let basis = |j: usize, point: &[f64]| match j {
        0 => 1.0,
        1 | 2 => 2.0 * point[j - 1] - 1.0,
        _ => bump((point[0] - data.x[0][j - 3]).hypot(point[1] - data.x[1][j - 3]) / 0.25),
    };
    let x = Array2::from_shape_fn((n, n + 3), |(i, j)| basis(j, &[data.x[0][i], data.x[1][i]]));
    let y = Array1::from(data.y.clone());
    let weighted = &x * &Array1::from(data.w.clone()).insert_axis(Axis(1));
    let (gram, right) = (weighted.t().dot(&x), weighted.t().dot(&y));
    let squares = data.y.iter().zip(&data.w).map(|(y, w)| w * y * y).sum::<f64>();
    let free = (n - 3) as f64;
    let mut best = (f64::NEG_INFINITY, Array1::zeros(0));
    for i in 0..25 {
        let log_lambda = -18.0 + 1.5 * f64::from(i);
        let mut a = gram.clone();
        a.diag_mut().iter_mut().skip(3).for_each(|v| *v += log_lambda.exp());
        let factor = a.cholesky(Side::Lower).expect("a positive definite matrix");
        let coefficients = factor.solvevec(&right);
        let left = squares - coefficients.dot(&right);
        let log_determinant = 2.0 * factor.diag().mapv(f64::ln).sum();
        let loglik = 0.5 * (n as f64 * log_lambda - log_determinant - free * (left / free).ln());
        if loglik > best.0 {
            best = (loglik, coefficients);
        }
    }
    let kernel = error(truth, |p| best.1.iter().enumerate().map(|(j, c)| c * basis(j, p)).sum());
    assert!(kernel <= 0.1, "the error of the dense kernel is {kernel}");
    // The data do not identify a fifth layer.
    let fit = data.design([1.0, 1.0], 2.5, 4).fit_reml().expect("a fit");
    let cascade = error(truth, mean(&fit));
    assert!(cascade <= 1.5 * kernel, "the errors are {cascade} and {kernel}");
}

/// The truth has its top inside the gap, where a plane would be off by 0.3 and more.
#[test]
fn gap_bridges_without_sagging_and_variance_grows() {
    let hill: Truth = |p| (PI * p[0]).sin() * (0.6 + 0.4 * p[1]);
    let around = |u: f64| if u < 0.5 { 0.7 * u } else { 0.3 + 0.7 * u };
    let fit = Data::new(3000, 0.05, 0x1032_000A, around, hill).fit([1.0, 1.0]).expect("a fit");
    let (mut squares, mut variances) = (0.0, Vec::new());
    for i in 0..200 {
        let p = [around((f64::from(i / 10) + 0.5) / 20.0), (f64::from(i % 10) + 0.5) / 10.0];
        let (mean, variance) = fit.predict(&p).expect("a prediction");
        squares += (mean - hill(&p)).powi(2);
        variances.push(variance);
    }
    let error = (squares / 200.0_f64).sqrt();
    assert!(error <= 0.15, "the error next to the gap is {error}");
    variances.sort_by(f64::total_cmp);
    let middle = [0.5, 0.5];
    let (mean, variance) = fit.predict(&middle).expect("a prediction");
    assert!((mean - hill(&middle)).abs() <= 0.25, "the bridge is at {mean}");
    assert!(variance >= 1.5 * variances[100], "{variance} is not above {}", variances[100]);
}

/// Four waves along each axis are too fine for the three layers a fit starts with. The layers
/// go on until there is a bump for each row. The next layer would lower the penalized error
/// by far more than a thousandth, the former limit, which refused this fit (#2759), but by
/// less than its bumps cost.
#[test]
fn smoothness_ceiling_forces_refinement_and_certifies_residual_bias() {
    let waves: Truth = |p| (4.0 * PI * p[0]).sin() * (4.0 * PI * p[1]).cos();
    let mut data = Data::new(6000, 0.02, 0x1032_000C, |u| u, waves);
    data.w.fill(1.0);
    let fit = data.fit([1.0, 1.0]).expect("a fit");
    assert!(fit.num_levels() > 3, "{} layers", fit.num_levels());
    assert_finished(&fit);
    assert_eq!(fit.num_centers(), 6000 - 3);
    let gain = fit.refinement.as_ref().expect("the comparison with one more layer").gain;
    assert!(gain > 0.02 * fit.rss_pen, "{gain} of {}", fit.rss_pen);
    let error = error(waves, mean(&fit));
    assert!(error < 0.2, "the error is {error}");
}

/// The number of steps of the iterative solver is bounded only for points that fill the plane.
#[test]
fn quasi_uniformity_guard_rejects_degenerate_metric_keeps_benign() {
    let data = Data::new(1200, 0.05, 0xCA5_CADE, |u| u, truth);
    let square = data.design([1.0, 1.0], 2.0, 2);
    assert!(square.quasi_uniformity_certified() && square.metric_scaled_aspect_ratio() < 5.0);
    data.fit([1.0, 1.0]).expect("a fit");
    let line = [1.0, 1e-5];
    assert!(!data.design(line, 2.0, 2).quasi_uniformity_certified());
    match data.fit(line) {
        Err(ResidualCascadeError::Computation(_)) => {}
        Err(error) => panic!("refused for another reason: {error}"),
        Ok(_) => panic!("fitted points on a line"),
    }
}

/// The saved fit holds no rows, only what a prediction needs.
#[test]
fn a_saved_cascade_predicts_the_same_and_is_checked() {
    let fit = Data::new(800, 0.1, 0x1032_0043, |u| u, truth).fit([1.0, 1.0]).expect("a fit");
    let good = fit.to_state().expect("the state");
    let json = serde_json::to_string(&good).expect("JSON");
    let read: ResidualCascadeState = serde_json::from_str(&json).expect("the state");
    let read = ResidualCascadeFit::from_state(&read).expect("the fit");
    assert_eq!((read.num_coeffs(), read.num_levels()), (fit.num_coeffs(), fit.num_levels()));
    for i in 0..289 {
        let point = [(f64::from(i / 17) + 0.37) / 17.0, (f64::from(i % 17) + 0.61) / 17.0];
        let [before, after] = [&fit, &read].map(|fit| fit.predict(&point).expect("a value"));
        assert!((before.0 - after.0).abs() <= 1e-9 * (1.0 + before.0.abs()), "{point:?}");
        assert!((before.1 - after.1).abs() <= 1e-9 * (1.0 + before.1.abs()), "{point:?}");
    }
    let spoil: [(&str, fn(&mut ResidualCascadeState)); 5] = [
        ("a coefficient is missing", |state| drop(state.coeff.pop())),
        ("the variance is negative", |state| state.sigma2 = -1.0),
        ("an entry of the factor is missing", |state| drop(state.predict_chol.pop())),
        ("the order is too high", |state| state.sobolev_s = 10.0),
        ("a pivot is zero", |state| state.predict_chol[0] = 0.0),
    ];
    for (what, spoil) in spoil {
        let mut state = good.clone();
        spoil(&mut state);
        assert!(ResidualCascadeFit::from_state(&state).is_err(), "{what}");
    }
}
