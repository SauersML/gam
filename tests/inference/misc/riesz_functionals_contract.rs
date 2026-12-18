//! A functional of an unpenalized Gaussian line (#941): there is no bias to remove, and the
//! standard error from the influence of the rows is that of the delta method.

use faer::Side;
use gam::faer_ndarray::FaerCholesky;
use gam::inference::riesz::{SmoothFunctional, debias_with_penalty};
use ndarray::{Array1, Array2, Axis, array};

/// `y = 1.5 + 2x + e` on an even grid, where `e = ±0.3` in the pattern `+ − − +`, which is
/// orthogonal to the line. So the fit is the truth, and every residual is as large as the others,
/// which makes the two standard errors equal and not only close.
#[test]
fn functionals_of_an_unpenalized_line_are_exact() {
    let n = 400;
    let design = Array2::from_shape_fn((n, 2), |(row, column)| match column {
        0 => 1.0,
        _ => row as f64 - (n as f64 - 1.0) / 2.0,
    });
    let truth = array![1.5, 2.0];
    let noise = Array1::from_shape_fn(n, |row| 0.3 * [1.0, -1.0, -1.0, 1.0][row % 4]);
    let y = design.dot(&truth) + &noise;
    let hessian = design.t().dot(&design);
    let factor = hessian.cholesky(Side::Lower).expect("two independent columns");
    let beta = factor.solvevec(&design.t().dot(&y));
    let row_scores = &design * &(design.dot(&beta) - &y).insert_axis(Axis(1));

    let slope = Array2::from_shape_fn((n, 2), |(_, column)| column as f64);
    let [a, b] = [array![1.0, 35.0], array![1.0, -65.0]];
    let weights = Array1::from_shape_fn(n, |row| 1.0 + (row % 5) as f64);
    let mean = weights.dot(&design.dot(&truth)) / weights.sum();
    for (name, functional, expected) in [
        (
            "slope",
            SmoothFunctional::AverageDerivative { derivative_design: slope.view(), weights: None },
            2.0,
        ),
        (
            "difference of two predictions",
            SmoothFunctional::Contrast { design_row_a: a.view(), design_row_b: b.view() },
            200.0,
        ),
        (
            "weighted mean",
            SmoothFunctional::AverageValue {
                value_design: design.view(),
                weights: Some(weights.view()),
            },
            mean,
        ),
    ] {
        let gradient = functional.gradient().expect("a gradient");
        let unpenalized = Array2::<f64>::zeros((2, 2));
        let report = debias_with_penalty(
            beta.view(),
            gradient.view(),
            row_scores.view(),
            hessian.view(),
            unpenalized.view(),
        )
        .expect("an estimate");
        assert!((report.theta_plugin - expected).abs() < 1e-9, "{name}: {}", report.theta_plugin);
        assert_eq!(report.penalty_bias, 0.0, "{name}");
        assert_eq!(report.theta_onestep, report.theta_plugin, "{name}");
        let variance = noise.dot(&noise) / (n as f64 - 1.0);
        let delta = (variance * gradient.dot(&factor.solvevec(&gradient))).sqrt();
        assert!((report.se - delta).abs() < 1e-10, "{name}: {} beside {delta}", report.se);
    }
}
