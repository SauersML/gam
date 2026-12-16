//! Fits and tensor designs on a hundred thousand to a million rows. The times are only
//! printed, because a shared machine has no steady times, but every fit must succeed.

use crate::common::{config, dataset, grid};
use gam::basis::{BSplineBasisSpec, BSplineIdentifiability, BSplineKnotSpec};
use gam::data::EncodedDataset;
use gam::linalg::matrix::{DesignMatrix, LinearOperator};
use gam::smooth::{
    ShapeConstraint, SmoothBasisSpec, SmoothTermSpec, TensorBSplineIdentifiability,
    TensorBSplineSpec, TermCollectionSpec, build_term_collection_design,
};
use gam::test_support::rng::TestRng;
use gam::{FitResult, fit_from_formula};
use gam_math::special::logistic;
use ndarray::{Array1, Array2};
use std::f64::consts::{PI, TAU};
use std::time::Instant;

const TUBE: &str = "y ~ te(theta, h, periodic=[0], period=[6.283185307179586, None])";

/// `n` even angles from 0 to 2π, without the end.
fn angles(n: usize) -> Vec<f64> {
    (0..n).map(|i| TAU * (i as f64) / (n as f64)).collect()
}

/// `n` rows around a cylinder of sixteen heights. The response has the row and its mean.
fn cylinder(n: usize, level: f64, mut response: impl FnMut(usize, f64) -> f64) -> EncodedDataset {
    let theta = angles(n);
    let h: Vec<f64> = (0..n).map(|i| -1.0 + 2.0 * ((i % 16) as f64) / 15.0).collect();
    let mean = |i: usize| {
        level + 0.55 * theta[i].cos() - 0.25 * (2.0 * theta[i]).sin() + 0.3 * h[i]
    };
    let y: Vec<f64> = (0..n).map(|i| response(i, mean(i))).collect();
    dataset(&[("theta", &theta), ("h", &h), ("y", &y)])
}

/// `n` latitudes and longitudes in degrees that cover the sphere evenly.
fn sphere(n: usize) -> [Vec<f64>; 2] {
    let lat = |i: usize| (1.0 - 2.0 * (i as f64) / (n as f64)).asin().to_degrees();
    let lon = |i: usize| (TAU * ((i as f64) * 0.61803398875).fract()).to_degrees() - 180.0;
    [(0..n).map(lat).collect(), (0..n).map(lon).collect()]
}

fn sphere_data(n: usize) -> EncodedDataset {
    let [lat, lon] = sphere(n);
    let mean = |(lat, lon): (&f64, &f64)| {
        1.0 + lat.to_radians().sin() + (2.0 * lon.to_radians()).cos() * lat.to_radians().cos()
    };
    let y: Vec<f64> = lat.iter().zip(&lon).map(mean).collect();
    dataset(&[("lat", &lat), ("lon", &lon), ("y", &y)])
}

/// Fit, print the time, and return the number of coefficients and the residual scale.
#[track_caller]
fn time_fit(formula: &str, data: &EncodedDataset, family: &str) -> (usize, f64) {
    let start = Instant::now();
    let result = fit_from_formula(formula, data, &config(family));
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let fit = match result {
        Ok(FitResult::Standard(result)) => result.fit,
        Ok(_) => panic!("`{formula}` did not return the standard fit"),
        Err(error) => panic!("`{formula}` failed after {ms:.0} ms: {error}"),
    };
    let p = fit.beta.len();
    eprintln!("{formula} ({family}): n={} p={p} {ms:.0} ms", data.values.nrows());
    assert!(p > 0 && fit.beta.iter().all(|b| b.is_finite()), "`{formula}`: {:?}", fit.beta);
    (p, fit.standard_deviation)
}

#[test]
fn large_scale_perf_cylinder_n1m() {
    time_fit(TUBE, &cylinder(1_000_000, 1.0, |_, mean| mean), "gaussian");
}

#[test]
fn large_scale_perf_periodic_1d_n1m() {
    let theta = angles(1_000_000);
    let y: Vec<f64> =
        theta.iter().map(|t| 0.5 + 0.4 * t.cos() - 0.2 * (2.0 * t).sin()).collect();
    let formula = "y ~ cyclic(theta, period_start=0, period_end=6.283185307179586)";
    time_fit(formula, &dataset(&[("theta", &theta), ("y", &y)]), "gaussian");
}

#[test]
fn large_scale_perf_bc_1d_n1m() {
    let x = grid(1_000_000);
    let y: Vec<f64> =
        x.iter().map(|x| x * (1.0 - x) * (1.0 + 0.5 * (PI * x).sin())).collect();
    time_fit("y ~ s(x, bc=anchored)", &dataset(&[("x", &x), ("y", &y)]), "gaussian");
}

#[test]
fn large_scale_perf_sphere_wahba_n100k() {
    time_fit("y ~ sphere(lat, lon, k=24)", &sphere_data(100_000), "gaussian");
}

#[test]
fn large_scale_perf_sphere_harmonic_n1m() {
    let formula = "y ~ sphere(lat, lon, method=harmonic, max_degree=4)";
    time_fit(formula, &sphere_data(1_000_000), "gaussian");
}

/// The truth is in the span up to an error of about 1e-3. The estimate of the residual
/// scale then has a relative bias of at most p/n and a relative standard error of
/// 1/√(2(n − p)). A fit that stops too early has more residual variance than that.
#[test]
fn large_scale_perf_cylinder_noisy_n100k_accuracy() {
    let (n, sd) = (100_000, 0.1);
    let mut rng = TestRng::new(42);
    let data = cylinder(n, 1.0, |_, mean| mean + sd * rng.normal());
    let (p, estimate) = time_fit(TUBE, &data, "gaussian");
    let (n, p) = (n as f64, p as f64);
    let bound = p / n + 4.0 / (2.0 * (n - p)).sqrt();
    let error = estimate / sd - 1.0;
    assert!(error.abs() <= bound, "the residual scale {estimate} is off by {error}, over {bound}");
}

#[test]
fn large_scale_perf_mixed_three_smooths_n100k() {
    let n = 100_000;
    let (theta, x, [lat, lon]) = (angles(n), grid(n), sphere(n));
    let y: Vec<f64> = (0..n)
        .map(|i| theta[i].cos() + x[i] * (1.0 - x[i]) + lat[i].to_radians().sin())
        .collect();
    let columns: [(&str, &[f64]); 5] =
        [("theta", &theta), ("x", &x), ("lat", &lat), ("lon", &lon), ("y", &y)];
    let formula = "y ~ cyclic(theta, period_start=0, period_end=6.283185307179586) \
                   + s(x, bc=anchored) + sphere(lat, lon, method=harmonic, max_degree=3)";
    time_fit(formula, &dataset(&columns), "gaussian");
}

#[test]
fn large_scale_perf_binomial_cylinder_n100k() {
    let data = cylinder(100_000, 0.0, |i, logit| {
        f64::from((i as f64 * 0.61803398875).fract() < logistic(logit))
    });
    time_fit(TUBE, &data, "binomial");
}

/// A tensor product of 8 and 16 functions over the unit square.
fn tensor(identifiability: TensorBSplineIdentifiability) -> TermCollectionSpec {
    let margin = |k: usize| BSplineBasisSpec {
        degree: 3,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::Generate {
            data_range: (0.0, 1.0),
            num_internal_knots: k - 4,
        },
        double_penalty: false,
        identifiability: BSplineIdentifiability::None,
        boundary_conditions: Default::default(),
        boundary: gam::basis::OneDimensionalBoundary::Open,
    };
    TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "te_xh".to_string(),
            basis: SmoothBasisSpec::TensorBSpline {
                feature_cols: vec![0, 1],
                spec: TensorBSplineSpec {
                    marginalspecs: vec![margin(8), margin(16)],
                    periods: vec![None, None],
                    double_penalty: false,
                    identifiability,
                    penalty_decomposition: Default::default(),
                    adaptive: false,
                },
            },
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
        level: Default::default(),
    }
}

/// Without a constraint on the tensor product its design stays sparse. The rotation of the
/// joint null space applies as an operator over it, so not even eight products with a
/// vector may write out the dense matrix. A sum-to-zero constraint needs that matrix.
#[test]
fn large_scale_perf_sparse_vs_dense_te_n1m_p128() {
    let steps = [0.6180339887498949, 0.7548776662466927];
    let points = Array2::from_shape_fn((1_000_000, 2), |(i, j)| {
        ((i as f64 + 0.5) * steps[j]).fract()
    });
    let cases = [
        (TensorBSplineIdentifiability::None, true),
        (TensorBSplineIdentifiability::SumToZero, false),
    ];
    for (identifiability, sparse) in cases {
        let start = Instant::now();
        let design = build_term_collection_design(points.view(), &tensor(identifiability))
            .expect("the tensor design");
        let build = start.elapsed().as_secs_f64() * 1e3;
        let term = &design.smooth.term_designs[0];
        let mut rng = TestRng::new(128);
        let start = Instant::now();
        for _ in 0..8 {
            let beta: Array1<f64> = (0..term.ncols()).map(|_| rng.normal()).collect();
            assert!(term.apply(&beta).sum().is_finite());
        }
        let products = start.elapsed().as_secs_f64() * 1e3;
        eprintln!("te(x, h) sparse={sparse}: built in {build:.0} ms, 8 products {products:.0} ms");
        let stayed_sparse = match term {
            DesignMatrix::Sparse(_) => true,
            DesignMatrix::Dense(dense) => {
                !dense.is_materialized_dense() && dense.as_dense_ref().is_none()
            }
        };
        assert_eq!(stayed_sparse, sparse, "the design is stored in the wrong form");
    }
}
