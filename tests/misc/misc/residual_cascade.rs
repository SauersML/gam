//! The residual cascade smooths scattered points with layers of ever finer bumps (#1032). It
//! stands in for a spline of two or three covariates that would take too much memory.

use crate::common::{config, dataset, eta_at, fit_standard};
use faer::Side;
use gam::basis::{SPATIAL_CENTER_CENTER_MAX_BYTES, default_num_centers};
use gam::faer_ndarray::FaerCholesky;
use gam::solver::residual_cascade::{
    ResidualCascadeDesign, ResidualCascadeError, ResidualCascadeFit, ResidualCascadeState,
    fit_residual_cascade,
};
use gam::test_support::rng::{Distributions, TestRng};
use gam::{
    FitConfig, FitRequest, FitResult, fit_from_formula, materialize, residual_cascade_fast_path,
    residual_cascade_structural_signature,
};
use ndarray::{Array1, Array2, Axis};
use std::f64::consts::PI;

type Truth = fn(&[f64]) -> f64;

fn truth(p: &[f64]) -> f64 {
    (2.0 * PI * p[0]).sin() * (2.0 * PI * p[1]).sin()
}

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

/// The spline that it stands in for has an equivalent norm, which leaves a factor between the
/// errors.
#[test]
fn cascade_recovers_planted_smooth() {
    let data = Data::new(2500, 0.1, 0x1032_0002, |u| u, truth);
    let fit = data.fit([1.0, 1.0]).expect("a fit");
    assert_finished(&fit);
    let error = error(truth, mean(&fit));
    assert!(error < 0.06, "the error is {error}");
    assert!((0.0025..0.04).contains(&fit.sigma2), "{} is not 0.01", fit.sigma2);

    let table = dataset(&[("x", &data.x[0]), ("z", &data.x[1]), ("y", &data.y), ("w", &data.w)]);
    let weights = FitConfig { weight_column: Some("w".to_owned()), ..config("gaussian") };
    let spline = fit_standard("y ~ duchon(x, z)", &table, &weights);
    let spline = self::error(truth, |p| eta_at(&spline, 4, &[(0, &p[..1]), (1, &p[1..])])[0]);
    assert!(error <= 2.0 * spline, "the errors are {error} and {spline}");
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
    assert!(gain > 0.02 * fit.rss_pen(), "{gain} of {}", fit.rss_pen());
    let error = error(waves, mean(&fit));
    assert!(error < 0.2, "the error is {error}");
}

/// The layers stop long before one of them could show anything along such a short axis.
#[test]
fn coordinates_of_very_different_range_are_refused() {
    let data = Data::new(1200, 0.05, 0xCA5_CADE, |u| u, truth);
    data.fit([1.0, 1.0]).expect("a fit");
    match data.fit([1.0, 1e-5]) {
        Err(ResidualCascadeError::Computation(reason)) => {
            assert!(reason.contains("scaled axis ranges"), "{reason}");
        }
        Err(error) => panic!("refused for another reason: {error}"),
        Ok(_) => panic!("fitted points on a line"),
    }
}

/// The saved fit holds no rows, only what a prediction needs.
#[test]
fn a_saved_cascade_predicts_the_same_and_is_checked() {
    let fit = Data::new(800, 0.1, 0x1032_0043, |u| u, truth).fit([1.0, 1.0]).expect("a fit");
    let good = fit.to_state();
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
    let spoil: [(&str, fn(&mut ResidualCascadeState)); 9] = [
        ("a coefficient is missing", |state| state.coeff.truncate(state.coeff.len() - 1)),
        ("the variance is negative", |state| state.sigma2 = -1.0),
        ("no row", |state| state.training_sample_size = 0),
        ("no range", |state| state.z_range[1] = 0.0),
        ("half a center", |state| state.levels[0].centers.truncate(1)),
        ("a value is missing", |state| {
            state.precision_values.truncate(state.precision_values.len() - 1);
        }),
        ("a row below the diagonal", |state| state.precision_row_idx[0] = 1),
        ("a column that ends before it starts", |state| state.precision_col_ptr[1] = 5),
        ("a pivot is negative", |state| state.precision_values[0] = -1.0),
    ];
    for (what, spoil) in spoil {
        let mut state = good.clone();
        spoil(&mut state);
        assert!(ResidualCascadeFit::from_state(&state).is_err(), "{what}");
    }
}

/// The cascade is another model than the spline of the formula. It takes only a single smooth of
/// scattered points with normal noise, and only when there are too many rows for the spline.
#[test]
fn only_a_scattered_smooth_with_many_rows_goes_to_the_cascade() {
    let mut rng = TestRng::new(1032);
    let [x, z] = [(); 2].map(|()| (0..800).map(|_| rng.unit()).collect::<Vec<f64>>());
    let y: Vec<f64> =
        x.iter().zip(&z).map(|(x, z)| rng.poisson((1.0 + truth(&[*x, *z])).exp()) as f64).collect();
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    for (formula, family, scattered) in [
        ("y ~ duchon(x, z)", "gaussian", true),
        ("y ~ duchon(x, z)", "poisson", false),
        ("y ~ duchon(x)", "gaussian", false),
        ("y ~ te(x, z)", "gaussian", false),
        ("y ~ x + duchon(x, z)", "gaussian", false),
    ] {
        let model = materialize(formula, &data, &config(family)).expect("a model");
        let FitRequest::Standard(request) = model.request else {
            panic!("{formula}, {family}: another kind of model");
        };
        let shape = residual_cascade_structural_signature(&request);
        let columns = shape.map(|shape| shape.feature_cols);
        assert_eq!(columns, scattered.then(|| vec![0, 1]), "{formula}, {family}");
        assert!(residual_cascade_fast_path(&request).is_none(), "{formula}, {family}: 800 rows");
    }
    let fit = fit_from_formula("y ~ duchon(x, z)", &data, &config("gaussian")).expect("a fit");
    assert!(matches!(fit, FitResult::Standard(_)));
}

/// With this many rows the spline would take too much memory. What the cascade refuses must not
/// be fitted in another way without a word. It refuses these points before it solves anything,
/// because they lie almost in a plane.
#[test]
fn a_refusal_of_the_cascade_is_the_answer_for_many_rows() {
    let n = 525_000;
    assert!(8 * n * default_num_centers(n, 3) > SPATIAL_CENTER_CENTER_MAX_BYTES);
    let mut rng = TestRng::new(3149);
    let [x, z, y, u] = [1.0, 1.0, 1.0, 1e-5]
        .map(|width| (0..n).map(|_| width * rng.unit()).collect::<Vec<f64>>());
    let data = dataset(&[("x", &x), ("z", &z), ("u", &u), ("y", &y)]);
    match fit_from_formula("y ~ duchon(x, z, u)", &data, &config("gaussian")) {
        Ok(_) => panic!("fitted in another way"),
        Err(error) => {
            let error = error.to_string();
            assert!(error.contains("scaled axis ranges"), "{error}");
        }
    }
}
