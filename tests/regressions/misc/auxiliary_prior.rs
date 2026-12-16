use gam::terms::latent::aux_prior_reml_stats;
use ndarray::Array2;

/// One precision governs every coordinate of every row. With the rows alone counted it came
/// out too small, by the number of coordinates in a row.
#[test]
fn the_precision_of_the_auxiliary_prior_counts_every_coordinate() {
    for (rows, width, cell) in [(6, 1, 0.75), (4, 2, 2.0_f64.sqrt()), (7, 3, 0.5)] {
        let latent = Array2::from_elem((rows, width), cell);
        let targets = Array2::zeros((rows, width));
        let count = (rows * width) as f64;
        for fixed in [None, Some(0.3)] {
            let prior = aux_prior_reml_stats(latent.view(), targets.view(), fixed)
                .expect("residuals that are not zero");
            let precision = fixed.unwrap_or(1.0 / (cell * cell));
            assert!((prior.mu / precision - 1.0).abs() < 1e-12, "{} {precision}", prior.mu);
            let score = 0.5 * count * (precision * cell * cell - precision.ln());
            assert!((prior.score - score).abs() < 1e-12 * count, "{} {score}", prior.score);
        }
    }
}
