//! `gam predict` on a transformation-normal model: the posterior mean, and with
//! `--observation-interval` the quantiles of a fresh response.

use std::collections::HashMap;
use std::process::Command;

use gam_test_support::synthetic::SplitMixNormalRng;

#[test]
fn a_transformation_normal_model_predicts_its_posterior_mean_and_its_quantiles() {
    let dir = tempfile::tempdir().expect("temp dir");
    let gam = |args: &[&str]| {
        let output = Command::new(gam_test_support::gam_binary!())
            .args(args)
            .current_dir(dir.path())
            .output()
            .expect("spawn gam");
        let message = String::from_utf8_lossy(&output.stderr).into_owned();
        if output.status.success() { Ok(()) } else { Err(message) }
    };
    let mut rng = SplitMixNormalRng::new(0x2600_C7Du64);
    let table: String = (0..256).map(|_| format!("{}\n", rng.standard_normal().exp())).collect();
    std::fs::write(dir.path().join("train.csv"), format!("y\n{table}")).expect("write the data");
    std::fs::write(dir.path().join("new.csv"), "y\n1.0\n").expect("write the new row");
    gam(&["fit", "train.csv", "y ~ 1", "--family", "transformation-normal", "--out", "fit.gam"])
        .expect("fit");
    let predict = |flags: &[&str]| {
        let mut args = vec!["predict", "fit.gam", "new.csv", "--out", "out.csv"];
        args.extend(flags);
        gam(&args)?;
        let text = std::fs::read_to_string(dir.path().join("out.csv")).expect("the predictions");
        let (names, row) = text.trim_end().split_once('\n').expect("a header and one row");
        let cells = row.split(',').map(|cell| cell.parse::<f64>().expect("a number"));
        Ok::<_, String>(names.split(',').map(str::to_string).zip(cells).collect::<HashMap<_, _>>())
    };

    let point = predict(&[]).expect("the point");
    assert!(point["mean"] != point["mean_plugin"], "the plug-in was published as the mean: {point:?}");

    let band = predict(&["--uncertainty", "--observation-interval"]).expect("the observation band");
    assert_eq!(band["mean"], point["mean"], "an interval moved the point");
    assert!(band["observation_lower"] < band["mean"], "{band:?}");
    assert!(band["mean"] < band["observation_upper"], "{band:?}");
    assert!(!band.contains_key("std_error") && !band.contains_key("mean_lower"), "{band:?}");

    let named = ["--uncertainty", "--observation-interval", "--covariance-mode", "smoothing"];
    let refusal = predict(&named).expect_err("the band has no smoothing-corrected covariance");
    assert!(refusal.contains("ask for the conditional covariance"), "{refusal}");

    let refusal = predict(&["--uncertainty"]).expect_err("the spread of the mean is not known");
    assert!(refusal.contains("ask for the observation band"), "{refusal}");
}
