//! A row with prior weight `w` has the response variance `σ̂²/w`, so `gam predict
//! --observation-interval` prices its band from the row's own weight, and refuses new data without the
//! weights (#4479).

use crate::support::Scratch;

#[test]
fn predict_observation_interval_prices_each_row_from_its_prior_weight_4479() {
    let scratch = Scratch::new();
    let mut rows = String::from("x,y,w\n");
    for i in 0..48 {
        let x = i as f64 / 47.0;
        let y = 1.0 + 2.0 * x + 0.3 * (7.3 * i as f64).sin();
        rows.push_str(&format!("{x},{y},{}\n", [1.0, 2.0, 4.0][i % 3]));
    }
    scratch.write("train.csv", &rows);
    scratch.write("new.csv", "x,w\n0.5,1.0\n0.5,2.0\n0.5,4.0\n");
    scratch.write("unweighted.csv", "x\n0.5\n");
    let options = ["--family", "gaussian", "--weights-column", "w", "--out", "model.gam"];
    scratch.gam(&[&["fit", "train.csv", "y ~ x"][..], &options].concat());

    let predict = ["predict", "model.gam", "new.csv", "--level", "0.9", "--out", "band.csv"];
    // The observation band is given beside the posterior band, never alone.
    let error = scratch.refused(&[&predict[..], &["--observation-interval"]].concat());
    assert!(error.contains("requires --uncertainty"), "{error}");
    let both = [&predict[..], &["--uncertainty", "--observation-interval"]].concat();
    let mut unweighted = both.clone();
    unweighted[2] = "unweighted.csv";
    let error = scratch.refused(&unweighted);
    assert!(error.contains("'w'"), "the weight is asked for by name: {error}");

    scratch.gam(&both);
    let column = |name: &str| scratch.column("band.csv", name);
    let half_width = |band: &str| -> Vec<f64> {
        let (lower, upper) = (column(&format!("{band}_lower")), column(&format!("{band}_upper")));
        lower.iter().zip(&upper).map(|(lower, upper)| 0.5 * (upper - lower)).collect()
    };
    let (mean, lower) = (column("posterior_mean"), column("observation_lower"));
    let (credible, half) = (half_width("posterior_mean"), half_width("observation"));
    assert_eq!(mean.len(), 3);
    for row in 0..3 {
        assert!((mean[row] - mean[0]).abs() <= 1e-10 * mean[0].abs().max(1.0), "{mean:?}");
        let centre = lower[row] + half[row];
        assert!((centre - mean[row]).abs() <= 1e-9 * half[row], "row {row}: centred on {centre}");
        assert!(half[row] > credible[row], "row {row}: {} and {}", half[row], credible[row]);
    }
    assert!(half[0] > half[1] && half[1] > half[2], "a heavier row is less uncertain: {half:?}");
    // `Var(y) = σ̂²/w + Var(μ)` at one x, so the differences of the squares are as 1/2 to 3/4.
    let ratio = (half[0].powi(2) - half[1].powi(2)) / (half[0].powi(2) - half[2].powi(2));
    assert!((ratio - 2.0 / 3.0).abs() <= 1e-9, "{ratio} instead of 2/3");
}
