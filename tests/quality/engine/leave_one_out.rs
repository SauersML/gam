//! Approximate leave-one-out prediction and the variance of the fit, against
//! the refits they stand for. The penalty is held fixed, so every refit is a
//! solved penalized likelihood and no reference software is needed.

use faer::Side;
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_linalg::matrix::DesignMatrix;
use gam_solve::inference::alo::{
    AloPosterior, AloRowGeometry, MultiBlockAloDiagnostics, MultiBlockAloInput, compute_multiblock_alo,
};
use ndarray::{Array1, Array2, Axis, array};
use std::f64::consts::{PI, TAU};

const N: usize = 90;
const BASIS: usize = 6;

struct Problem {
    x: Array1<f64>,
    design: Array2<f64>,
    penalty: Array2<f64>,
    offset: Array1<f64>,
}

impl Problem {
    fn new() -> Self {
        let x = Array1::from_shape_fn(N, |i| (i as f64 + 0.5) / N as f64);
        Self {
            design: Array2::from_shape_fn((N, BASIS), |(i, k)| (PI * k as f64 * x[i]).cos()),
            penalty: Array2::from_diag(&Array1::from_shape_fn(BASIS, |k| {
                0.02 * (k as f64).powi(4)
            })),
            offset: x.mapv(|t| 0.3 * (5.0 * t).sin()),
            x,
        }
    }

    fn hessian(&self, weights: &Array1<f64>) -> Array2<f64> {
        let weighted = &self.design * &weights.view().insert_axis(Axis(1));
        self.design.t().dot(&weighted) + &self.penalty
    }

    fn solve(&self, weights: &Array1<f64>, right: &Array1<f64>) -> Array1<f64> {
        self.hessian(weights)
            .cholesky(Side::Lower)
            .expect("positive definite Hessian")
            .solvevec(right)
    }

    /// Linear predictor of the weighted least-squares fit.
    fn least_squares(&self, weights: &Array1<f64>, y: &Array1<f64>) -> Array1<f64> {
        let right = self.design.t().dot(&(weights * &(y - &self.offset)));
        self.design.dot(&self.solve(weights, &right)) + &self.offset
    }

    /// Linear predictor of the logistic fit, by Newton steps to rounding.
    fn logistic(&self, weights: &Array1<f64>, y: &Array1<f64>) -> Array1<f64> {
        let mut beta = Array1::<f64>::zeros(BASIS);
        for _ in 0..60 {
            let mean = (self.design.dot(&beta) + &self.offset).mapv(probability);
            let gradient = self.design.t().dot(&(weights * &(&mean - y))) + self.penalty.dot(&beta);
            let step = self.solve(&(weights * &mean.mapv(|m| m * (1.0 - m))), &gradient);
            beta -= &step;
            if step.iter().all(|s| s.abs() < 1e-12) {
                return self.design.dot(&beta) + &self.offset;
            }
        }
        panic!("the logistic refit did not converge");
    }

    /// Every row's quadratic likelihood `½·w·(η − response)²`.
    fn approximate(
        &self,
        eta: &Array1<f64>,
        weights: &Array1<f64>,
        response: &Array1<f64>,
    ) -> MultiBlockAloDiagnostics {
        compute_multiblock_alo(&MultiBlockAloInput {
            n_obs: N,
            coordinate_designs: &[DesignMatrix::from(self.design.clone())],
            coordinate_coefficient_ranges: &[0..BASIS],
            posterior: AloPosterior::Precision(&self.hessian(weights)),
            row: &|i| {
                Ok(AloRowGeometry {
                    nll_score: array![weights[i] * (eta[i] - response[i])],
                    observed_hessian: array![[weights[i]]],
                    coordinate_values: array![eta[i]],
                })
            },
        })
        .expect("leave-one-out diagnostics")
    }
}

fn probability(eta: f64) -> f64 {
    1.0 / (1.0 + (-eta).exp())
}

fn without(weights: &Array1<f64>, row: usize) -> Array1<f64> {
    let mut kept = weights.clone();
    kept[row] = 0.0;
    kept
}

fn rms(values: &Array1<f64>) -> f64 {
    (values.dot(values) / values.len() as f64).sqrt()
}

fn assert_close(name: &str, row: usize, got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-9 * want.abs().max(1.0),
        "{name}, row {row}: {got} against {want}"
    );
}

/// A Gaussian fit is linear in `y`, so moving one response by one unit gives a
/// column of the influence matrix, whose diagonal entry over the row's weight is the
/// posterior variance. Deleting a row gives the leave-one-out prediction.
#[test]
fn gaussian_leave_one_out_and_its_variance_equal_refits() {
    let problem = Problem::new();
    let weights = problem.x.mapv(|t| 1.25 + 0.75 * (9.0 * t).cos());
    let y = Array1::from_shape_fn(N, |i| {
        (TAU * problem.x[i]).sin() + 0.5 * (37.0 * i as f64).sin()
    });
    let eta = problem.least_squares(&weights, &y);
    let alo = problem.approximate(&eta, &weights, &y);

    for j in 0..N {
        let mut moved = y.clone();
        moved[j] += 1.0;
        let influence = problem.least_squares(&weights, &moved) - &eta;
        assert_close(
            "variance",
            j,
            alo.predictive_variance[j][0],
            influence[j] / weights[j],
        );
        assert_close(
            "eta_tilde",
            j,
            alo.eta_tilde[j][0],
            problem.least_squares(&without(&weights, j), &y)[j],
        );
    }
}

#[test]
fn logistic_leave_one_out_is_within_five_percent_of_refits() {
    let problem = Problem::new();
    let ones = Array1::<f64>::ones(N);
    let y = Array1::from_shape_fn(N, |i| {
        let uniform = (i as f64 * 0.618_033_988_749_894_9).fract();
        f64::from(uniform < probability(1.5 * (TAU * problem.x[i]).sin()))
    });
    let eta = problem.logistic(&ones, &y);
    let mean = eta.mapv(probability);
    let weights = mean.mapv(|m| m * (1.0 - m));
    let alo = problem.approximate(&eta, &weights, &(&eta + &((&y - &mean) / &weights)));
    let approximate = Array1::from_shape_fn(N, |i| alo.eta_tilde[i][0]);

    let refits = Array1::from_shape_fn(N, |i| problem.logistic(&without(&ones, i), &y)[i]);
    let (error, shift) = (rms(&(&approximate - &refits)), rms(&(&eta - &refits)));
    assert!(
        error <= 0.05 * shift,
        "error {error:.3e} against a deletion shift of {shift:.3e}"
    );
}
