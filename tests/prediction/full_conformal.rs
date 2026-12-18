//! Bands for a new response that hold their level whatever the noise is.

use crate::common::{cli_fit, cli_predict, config, dataset, read_column, saved, write_csv};
use gam::test_support::rng::TestRng;
use gam_inference::predict::conformal_routes::split_conformal_prediction;
use gam_inference::predict::{PredictOptions, predict_table};

/// The exact band of `gam predict --conformal --training-data` (#1098).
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

/// Every twentieth error is ten times as large as the others. They set the spread that the model
/// finds, so its own 90 % band holds 95 % and is far too wide. The band from rows apart from the
/// fit holds 90 %. Their number is another one (#682), and their errors are measured in the spread
/// of a new response, not of the mean (#1054). Its share has a standard deviation of 0.011.
#[test]
fn a_split_conformal_band_holds_its_level_where_the_models_own_does_not() {
    let mut rng = TestRng::new(682);
    let [train, calibration, new] = [600, 1000, 4000].map(|rows| {
        let x: Vec<f64> = (0..rows).map(|_| 4.0 * rng.unit() - 2.0).collect();
        let mut response = |x: &f64| {
            let sd = if rng.unit() < 0.05 { 3.0 } else { 0.3 };
            (1.5 * x).sin() + sd * rng.normal()
        };
        let y: Vec<f64> = x.iter().map(&mut response).collect();
        dataset(&[("x", &x), ("y", &y)])
    });
    let model = saved("y ~ s(x)", &train, &config("gaussian"));
    let options = PredictOptions { level: Some(0.9), ..PredictOptions::default() };
    let split = split_conformal_prediction(&model, &new, &calibration, &options);
    let split = split.expect("a band from the calibration rows");
    let options = PredictOptions { observation_interval: true, ..options };
    let own = predict_table(&model, &new, &options).expect("the model's own band");
    let [split, own] = [
        (split, ["posterior_mean_lower", "posterior_mean_upper"]),
        (own, ["observation_lower", "observation_upper"]),
    ]
    .map(|(band, ends)| {
        let [lower, upper] = ends.map(|end| band.column(end).expect("an end"));
        let rows = lower.iter().zip(upper).zip(new.values.column(1));
        rows.filter(|((lower, upper), y)| *lower <= *y && *y <= *upper).count() as f64 / 4000.0
    });
    eprintln!("the split band holds {split:.4}, the model's own {own:.4}");
    assert!((0.867..=0.933).contains(&split), "a 90 % band holds {split}");
    assert!(own > 0.935, "the model's own band holds {own}, so this shows nothing");
}
