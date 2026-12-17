//! The variance of a fitted row does not depend on the coordinates of the coefficients.

use super::*;
use gam_problem::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use gam_terms::smooth::BlockwisePenalty;
use ndarray::{Array1, Array2, ArrayView1};

const ROWS: usize = 200;

fn place(row: usize) -> f64 {
    2.0 * row as f64 / (ROWS - 1) as f64 - 1.0
}

/// `1`, `x`, `x²` without a penalty and two waves under one.
fn design() -> Array2<f64> {
    Array2::from_shape_fn((ROWS, 5), |(row, column)| {
        let x = place(row);
        [1.0, x, x * x, (3.0 * x).sin(), (5.0 * x).cos()][column]
    })
}

fn fitted(design: Array2<f64>, response: &Array1<f64>, likelihood: LikelihoodSpec) -> UnifiedFitResult {
    let options = FitOptions {
        max_iter: 200,
        tol: 1e-10,
        nullspace_dims: vec![0],
        ..FitOptions::default()
    };
    let penalty = Array2::from_diag(&Array1::from(vec![1.0, 16.0]));
    fit_gamwith_heuristic_log_lambdas(
        design,
        response.view(),
        Array1::ones(ROWS).view(),
        Array1::zeros(ROWS).view(),
        &[BlockwisePenalty::new(3..5, penalty)],
        None,
        likelihood,
        &options,
    )
    .expect("a small fit")
}

/// The conditional and the corrected covariance, each with its root.
fn covariances(fit: &UnifiedFitResult) -> [(&Array2<f64>, &Array2<f64>); 2] {
    [
        (fit.beta_covariance(), fit.beta_covariance_root()),
        (fit.beta_covariance_corrected(), fit.beta_covariance_corrected_root()),
    ]
    .map(|(covariance, root)| (covariance.expect("a covariance"), root.expect("its root")))
}

fn squares(root: &Array2<f64>, row: ArrayView1<'_, f64>) -> f64 {
    root.t().dot(&row).mapv(|part| part * part).sum()
}

/// `x + x²/2²²` in place of `x²` spans the same curves, and the covariance of its coefficients has
/// entries about 1e13 times as large as the variance of a row. The product with the covariance loses
/// that variance's digits, the root keeps them.
#[test]
fn nearly_collinear_columns_keep_the_variance_of_a_row() {
    let gaussian = LikelihoodSpec::new(
        ResponseFamily::Gaussian,
        InverseLink::Standard(StandardLink::Identity),
    );
    let plain = design();
    let response = Array1::from_shape_fn(ROWS, |row| {
        let x = place(row);
        1.0 + x - x * x + 0.5 * (3.0 * x).sin() + 0.3 * (12.9898 * row as f64).sin()
    });
    let mut skewed = plain.clone();
    let step = 2f64.powi(-22);
    for (row, mut values) in skewed.rows_mut().into_iter().enumerate() {
        let x = place(row);
        values[2] = x + step * (x * x);
    }
    let reference = fitted(plain.clone(), &response, gaussian.clone());
    let fit = fitted(skewed.clone(), &response, gaussian);
    for ((wide, wide_root), (narrow, _)) in covariances(&fit).into_iter().zip(covariances(&reference)) {
        let (mut root_error, mut product_error) = (0.0_f64, 0.0_f64);
        for (skewed, plain) in skewed.rows().into_iter().zip(plain.rows()) {
            let exact = plain.dot(&narrow.dot(&plain));
            root_error = root_error.max((squares(wide_root, skewed) / exact - 1.0).abs());
            product_error = product_error.max((skewed.dot(&wide.dot(&skewed)) / exact - 1.0).abs());
        }
        assert!(root_error <= 1e-6, "the root is off by {root_error:.1e}, the product by {product_error:.1e}");
        assert!(product_error >= 1e-4, "the columns are not collinear enough: {product_error:.1e}");
    }
}

/// The root is that of the published covariance where the weights come from the fit too.
#[test]
fn a_root_is_one_of_the_published_covariance() {
    let logit = LikelihoodSpec::new(
        ResponseFamily::Binomial,
        InverseLink::Standard(StandardLink::Logit),
    );
    let response = Array1::from_shape_fn(ROWS, |row| {
        let risk = 0.5 + 0.3 * (3.0 * place(row)).sin();
        f64::from((0.618_033_988_749_894_9 * row as f64).fract() < risk)
    });
    let fit = fitted(design(), &response, logit);
    for (covariance, root) in covariances(&fit) {
        for ((row, column), value) in root.dot(&root.t()).indexed_iter() {
            let size = (covariance[[row, row]] * covariance[[column, column]]).sqrt();
            let gap = (value - covariance[[row, column]]).abs();
            assert!(gap <= 1e-9 * size, "entry {row}, {column} is off by {gap:.1e} of {size:.1e}");
        }
    }
}
