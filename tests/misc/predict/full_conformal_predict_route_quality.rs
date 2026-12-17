//! The exact full-conformal band of `gam predict --conformal --training-data` (#1098).

use crate::common::{cli_fit, cli_predict, read_column, write_csv};
use gam::test_support::rng::TestRng;

/// Noise with three degrees of freedom, which a Gaussian model cannot represent. With no
/// smoothing parameter to choose, the band covers a new response with a probability between
/// 0.9 and 0.9 + 1/161 whatever the noise. Over the four fits the share has a standard
/// deviation of 0.014.
#[test]
fn gaussian_exact_full_conformal_covers_under_misspecification_and_is_efficient() {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let [train, model, new, out] =
        ["train.csv", "model.json", "new.csv", "out.csv"].map(|name| dir.path().join(name));
    let formula = "y ~ linear(x, double_penalty=false) + linear(x2, double_penalty=false) \
                   + linear(x3, double_penalty=false)";
    let mut rng = TestRng::new(1098);
    let (mut covered, mut width) = (0.0, 0.0);
    for _ in 0..4 {
        let [train_rows, new_rows] = [160, 400].map(|n| {
            let x: Vec<f64> = (0..n).map(|_| 4.0 * rng.unit() - 2.0).collect();
            let y = x.iter().map(|x| {
                let [a, b, c, d] = [(); 4].map(|()| rng.normal());
                let noise = a / (b * b + c * c + d * d).sqrt();
                2.0 + 1.5 * x - 0.8 * x * x + 0.3 * x.powi(3) + 0.6 * noise
            });
            let y = y.collect::<Vec<f64>>();
            let power = |k| x.iter().map(|x| x.powi(k)).collect::<Vec<f64>>();
            [power(1), power(2), power(3), y]
        });
        for (path, [x, x2, x3, y]) in [(&train, &train_rows), (&new, &new_rows)] {
            write_csv(path, &[("x", x), ("x2", x2), ("x3", x3), ("y", y)]);
        }
        cli_fit(&train, formula, &["--family", "gaussian"], &model);
        let labeled = train.to_str().expect("a UTF-8 path");
        let options = ["--conformal", "--level", "0.9", "--training-data", labeled];
        cli_predict(&model, &new, &options, &out);
        let [certificate, low, high] =
            ["conformal_certificate", "posterior_mean_lower", "posterior_mean_upper"]
                .map(|name| read_column(&out, name));
        assert!(certificate.iter().all(|&code| code == 0.0), "not exact: {certificate:?}");
        for ((low, high), y) in low.iter().zip(&high).zip(&new_rows[3]) {
            covered += f64::from(low <= y && y <= high) / 1600.0;
            width += (high - low) / 1600.0;
        }
    }
    assert!((0.85..=0.95).contains(&covered), "a 90% band covers {covered:.3}");
    // The interval of normal noise with the same variance is 1.97 wide, that of this noise 1.63.
    assert!(width < 2.4, "the mean width is {width:.3}");
}
