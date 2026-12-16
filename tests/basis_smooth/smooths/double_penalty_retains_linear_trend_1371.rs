//! The second penalty of `s(x)` once removed a clear slope: the search for the smoothing
//! parameters stopped on a flat shelf far from the optimum, in 5 of these 16 samples (#1371).

use crate::common::{config, dataset, fit_standard};
use gam::matrix::LinearOperator;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};

#[test]
fn double_penalty_retains_linear_trend_1371() {
    let unit = Uniform::new(0.0_f64, 1.0).expect("a range");
    let noise = Normal::new(0.0, 0.15).expect("a deviation");
    for seed in 7000..7016 {
        let mut rng = StdRng::seed_from_u64(seed);
        let (x, y): (Vec<f64>, Vec<f64>) = (0..800)
            .map(|_| unit.sample(&mut rng))
            .map(|x| (x, 2.0 + 3.0 * x + noise.sample(&mut rng)))
            .unzip();
        let fit = fit_standard("y ~ s(x)", &dataset(&[("x", &x), ("y", &y)]), &config("gaussian"));
        let mean = fit.design.design.apply(&fit.fit.beta);
        let center = x.iter().sum::<f64>() / 800.0;
        let moments = x.iter().zip(&mean).fold([0.0; 2], |[xy, xx], (x, mean)| {
            [xy + (x - center) * mean, xx + (x - center) * (x - center)]
        });
        let slope = moments[0] / moments[1];
        assert!((slope - 3.0).abs() < 0.3, "seed {seed}: the slope is {slope}, not 3");
    }
}
