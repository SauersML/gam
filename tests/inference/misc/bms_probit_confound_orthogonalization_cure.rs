use crate::common::{config, dataset};
use gam::test_support::rng::TestRng;
use gam::{FitConfig, FitResult, fit_from_formula};
use gam_math::probability::normal_cdf;
use std::f64::consts::TAU;

/// The risk and the slope of the score are smooth in the same covariate, and the score goes
/// with it, so parts of the two surfaces are the same. Those columns are taken out of the
/// slope. A penalty in place of that let the coefficients run away to 60.
#[test]
fn a_score_that_follows_the_covariate_leaves_bounded_coefficients() {
    let mut rng = TestRng::new(0x0B11_5C0F);
    let [mut x, mut z, mut y] = [(); 3].map(|()| Vec::new());
    for i in 0..400 {
        let at = (f64::from(i) + 0.5) / 400.0;
        let wave = TAU * at;
        // The variance is 2.4² / 12 + 0.15².
        let score = (2.4 * (at - 0.5) + 0.15 * rng.normal()) / 0.709;
        let risk = -0.1 + 0.9 * wave.sin() + 0.4 * (2.0 * wave).cos();
        let slope = 0.25 + 0.5 * wave.cos();
        let eta = risk * (1.0 + slope * slope).sqrt() + slope * score;
        x.push(at);
        z.push(score);
        y.push(f64::from(rng.unit() < normal_cdf(eta)));
    }
    let settings = FitConfig {
        z_column: Some("z".to_string()),
        slope_formula: Some("s(x, bs=ps, k=12, double_penalty=false)".to_string()),
        ..config("bernoulli-marginal-slope")
    };
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    let formula = "y ~ s(x, bs=ps, k=14, double_penalty=false)";
    let fit = match fit_from_formula(formula, &data, &settings) {
        Ok(FitResult::BernoulliMarginalSlope(fit)) => fit.fit,
        Ok(_) => panic!("not a marginal-slope fit"),
        Err(error) => panic!("{error}"),
    };
    assert!(fit.blocks[0].beta.iter().all(|b| b.abs() < 6.0), "{}", fit.blocks[0].beta);
    assert!(fit.beta.iter().all(|b| b.is_finite()), "{}", fit.beta);
    assert!(fit.outer_gradient_norm.is_none_or(|g| g < 1e-2), "{:?}", fit.outer_gradient_norm);
}
