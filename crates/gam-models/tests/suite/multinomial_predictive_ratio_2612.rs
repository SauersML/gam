//! The posterior mean and spread of a class probability, against posteriors that are known exactly.

use gam_models::multinomial_predictive::{
    MultinomialPredictiveModel, MultinomialPredictiveMoments,
};
use ndarray::{Array1, Array2, array};

fn moments(
    design: &Array2<f64>,
    row_weights: &Array1<f64>,
    penalty: &Array2<f64>,
    mode: &Array1<f64>,
    x_new: &Array2<f64>,
) -> MultinomialPredictiveMoments {
    MultinomialPredictiveModel {
        training_design: design.view(),
        row_weights: row_weights.view(),
        joint_penalty: penalty.view(),
        mode: mode.view(),
    }
    .predictive_moments(x_new.view(), true)
    .expect("a proper posterior")
}

/// The mean and the standard deviation of class `class` at row `row`.
fn spread(moments: &MultinomialPredictiveMoments, row: usize, class: usize) -> (f64, f64) {
    let mean = moments.class_mean[[row, class]];
    let second = moments.class_second_moment.as_ref().expect("requested");
    (mean, (second[[row, class, class]] - mean * mean).sqrt())
}

/// The probabilities of one group with `n_c` rows of class `c` have the posterior
/// `Dirichlet(n_c + ½)` under the Jeffreys prior, which counts half a row of each class.
#[test]
fn a_group_has_its_dirichlet_posterior() {
    let shares = [40.5_f64, 12.5, 3.5];
    let total: f64 = shares.iter().sum();
    let rows = 55;
    let found = moments(
        &Array2::ones((rows, 1)),
        &Array1::from_elem(rows, total / rows as f64),
        &Array2::zeros((2, 2)),
        &array![(shares[0] / shares[2]).ln(), (shares[1] / shares[2]).ln()],
        &array![[1.0]],
    );
    for (class, share) in shares.into_iter().enumerate() {
        let (mean, deviation) = spread(&found, 0, class);
        let exact = (share * (total - share) / (total + 1.0)).sqrt() / total;
        assert!((mean - share / total).abs() < 5e-4, "class {class}: {mean}");
        assert!((deviation / exact - 1.0).abs() < 1e-3, "class {class}: {deviation} for {exact}");
    }
}

/// #2612: two classes that separate but for a few rows, under a nearly flat penalty. The slope's
/// posterior is strongly skewed, and integrating over a Gaussian at the mode puts half its mass
/// where the likelihood has excluded it.
#[test]
fn a_quasi_separated_posterior_mean_is_the_exact_one_2612() {
    let (rows, ridge) = (200, 2.0e-4_f64);
    let x = |row: usize| -1.0 + 2.0 * row as f64 / (rows - 1) as f64;
    let first = |row: usize| (x(row) <= 0.0) != (x(row).abs() < 0.04);
    let predictor = |theta: [f64; 2], x: f64| theta[0] + theta[1] * x;
    let logistic = |eta: f64| 1.0 / (1.0 + (-eta).exp());
    let log_posterior = |theta: [f64; 2]| {
        let of_row = |row: usize| {
            let eta = predictor(theta, x(row));
            let picked = if first(row) { eta } else { 0.0 };
            picked - eta.max(0.0) - (-eta.abs()).exp().ln_1p()
        };
        (0..rows).map(of_row).sum::<f64>()
            - 0.5 * ridge * (theta[0] * theta[0] + theta[1] * theta[1])
    };

    // The data are symmetric about zero, so the intercept of the mode is zero, and the information
    // has no entry off its diagonal.
    let mut slope = 0.0_f64;
    let mut information = [0.0_f64; 2];
    for _ in 0..60 {
        let mut gradient = -ridge * slope;
        information = [ridge; 2];
        for row in 0..rows {
            let p = logistic(slope * x(row));
            gradient += (f64::from(u8::from(first(row))) - p) * x(row);
            information[0] += p * (1.0 - p);
            information[1] += p * (1.0 - p) * x(row) * x(row);
        }
        slope += gradient / information[1];
    }

    let points = [-0.8, -0.3, 0.02, 0.3, 0.8];
    let (nodes, reach) = (81, 9.0);
    let node = |i: usize| reach * (2.0 * i as f64 / (nodes - 1) as f64 - 1.0);
    let top = log_posterior([0.0, slope]);
    let mut mass = 0.0_f64;
    let mut sums = [[0.0_f64; 2]; 5];
    for i in 0..nodes {
        for j in 0..nodes {
            let theta = [node(i) / information[0].sqrt(), slope + node(j) / information[1].sqrt()];
            let density = (log_posterior(theta) - top).exp();
            mass += density;
            for (sum, x) in sums.iter_mut().zip(points) {
                let p = logistic(predictor(theta, x));
                sum[0] += density * p;
                sum[1] += density * p * p;
            }
        }
    }

    let with_intercept = |rows: usize, x: &dyn Fn(usize) -> f64| {
        Array2::from_shape_fn((rows, 2), |(row, j)| if j == 0 { 1.0 } else { x(row) })
    };
    let found = moments(
        &with_intercept(rows, &x),
        &Array1::ones(rows),
        &Array2::from_diag(&array![ridge, ridge]),
        &array![0.0, slope],
        &with_intercept(points.len(), &|row| points[row]),
    );
    for (row, sum) in sums.iter().enumerate() {
        let exact = sum[0] / mass;
        let exact_deviation = (sum[1] / mass - exact * exact).sqrt();
        let (mean, deviation) = spread(&found, row, 0);
        assert!((mean - exact).abs() < 1e-3, "x = {}: {mean} for {exact}", points[row]);
        assert!(
            (deviation - exact_deviation).abs() < 1e-3,
            "x = {}: {deviation} for {exact_deviation}",
            points[row]
        );
    }
}

/// A penalty that holds the slope at zero leaves the posterior of the model without a slope, to the
/// last digits and not only to the rounding of the penalty.
#[test]
fn a_strong_penalty_leaves_no_rounding() {
    let rows = 30;
    let slopes = Array2::from_shape_fn((rows, 2), |(row, j)| {
        if j == 0 { 1.0 } else { (row * 7 % 11) as f64 / 5.0 - 1.0 }
    });
    let ones = Array1::ones(rows);
    let intercept = (11.0_f64 / 19.0).ln();
    let without = moments(
        &Array2::ones((rows, 1)),
        &ones,
        &Array2::zeros((1, 1)),
        &array![intercept],
        &array![[1.0]],
    );
    let with = moments(
        &slopes,
        &ones,
        &Array2::from_diag(&array![0.0, 1e12]),
        &array![intercept, 0.0],
        &array![[1.0, 0.7]],
    );
    let ((mean, deviation), (held, held_deviation)) = (spread(&without, 0, 0), spread(&with, 0, 0));
    assert!((mean - held).abs() < 1e-11, "{held} for {mean}");
    assert!((deviation - held_deviation).abs() < 1e-9, "{held_deviation} for {deviation}");
}

/// Two equal columns that nothing penalizes: the posterior has no scale along their difference.
#[test]
fn an_unidentified_direction_has_no_posterior_mean() {
    let twice = Array2::ones((9, 2));
    let refused = MultinomialPredictiveModel {
        training_design: twice.view(),
        row_weights: Array1::ones(9).view(),
        joint_penalty: Array2::zeros((2, 2)).view(),
        mode: array![0.1, 0.1].view(),
    }
    .predictive_moments(twice.view(), false)
    .expect_err("no proper posterior");
    assert!(refused.to_string().contains("not positive definite"), "{refused}");
}
