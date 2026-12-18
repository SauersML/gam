//! What `gam predict` writes for a saved model: the mean, its bands, and why a band is refused.

use crate::support::{SUBJECTS, Scratch, fixture, normal_draws};
use gam_math::probability::standard_normal_quantile;
use gam_test_support::synthetic::SplitMixNormalRng;
use std::collections::HashMap;
use std::path::Path;

/// The point prediction belongs to the model and its inputs, so `--uncertainty` only adds columns
/// beside it (#398). It once moved the mean by 1.45e-2 under a logit link (#1787) and by about 2.5 %
/// under the identity link (#2115).
#[test]
fn a_band_does_not_move_the_posterior_mean() {
    let new_data = fixture("bug_hunt_uncertainty_point_swap_newdata.csv");
    let (line, classes) = (
        fixture("bug_hunt_uncertainty_point_swap_gaussian_train.csv"),
        fixture("bug_hunt_uncertainty_point_swap_train.csv"),
    );
    for (train, family) in [
        (&line, &["--family", "gaussian"][..]),
        (&classes, &["--family", "binomial"]),
        (&classes, &["--family", "binomial", "--firth"]),
    ] {
        let scratch = Scratch::new();
        scratch.gam(&[&["fit", train, "y ~ s(x)", "--out", "model.gam"][..], family].concat());
        scratch.gam(&["predict", "model.gam", &new_data, "--out", "plain.csv"]);
        scratch.gam(&["predict", "model.gam", &new_data, "--uncertainty", "--out", "band.csv"]);
        let plain = scratch.column("plain.csv", "posterior_mean");
        let beside_band = scratch.column("band.csv", "posterior_mean");
        assert!(!plain.is_empty());
        assert_eq!(plain.len(), beside_band.len());
        for (row, (plain, beside_band)) in plain.iter().zip(&beside_band).enumerate() {
            assert!(
                (plain - beside_band).abs() <= 1e-9,
                "{family:?}, row {row}: the mean is {plain} alone and {beside_band} beside its band"
            );
        }
    }
}

/// `gam predict --uncertainty` says which coefficient covariance its band comes from (#2296), and a
/// point prediction that used none says nothing.
#[test]
fn a_band_names_the_covariance_it_comes_from_2296() {
    let scratch = Scratch::new();
    let train = fixture("bug_hunt_uncertainty_point_swap_gaussian_train.csv");
    let new_data = fixture("bug_hunt_uncertainty_point_swap_newdata.csv");
    scratch.gam(&["fit", &train, "y ~ s(x)", "--family", "gaussian", "--out", "model.gam"]);
    let predict = |extra: &[&str]| {
        let files = ["predict", "model.gam", &new_data, "--out", "out.csv"];
        scratch.gam(&[&files[..], extra].concat()).stdout
    };

    let plain = predict(&[]);
    assert!(!plain.contains("[covariance="), "{plain}");
    for (mode, source) in [("corrected", "smoothing-corrected"), ("conditional", "conditional")] {
        let printed = predict(&["--uncertainty", "--covariance-mode", mode]);
        assert!(printed.contains(&format!("[covariance={source}]")), "{mode}: {printed}");
    }
}

/// A row with prior weight `w` has the response variance `σ̂²/w`, so `gam predict
/// --observation-interval` prices its band from the row's own weight, and refuses new data without the
/// weights (#4479).
#[test]
fn an_observation_band_has_the_weight_of_its_row_4479() {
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
    assert!(error.contains("--uncertainty"), "{error}");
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

/// `rows` rows of `x`, `y` and a weight `w` of 1 and 100 in turn. The noise of `y` has the standard
/// deviation `0.3/√w`.
fn weighted_rows(rows: usize, seed: u64) -> String {
    let mut normal = normal_draws(seed);
    let row = |i: usize| {
        let (x, w) = (i as f64 / rows as f64, [1.0_f64, 100.0][i % 2]);
        format!("{x},{},{w}\n", 1.0 + x + (6.0 * x).sin() + 0.3 * normal() / w.sqrt())
    };
    let rows: String = (0..rows).map(row).collect();
    format!("x,y,w\n{rows}")
}

/// A split-conformal band and the replicates of `gam generate` have the noise of each row's own weight.
/// The band lies around the published mean and holds the responses of rows that nobody has seen.
#[test]
fn a_conformal_band_and_a_replicate_have_the_weight_of_their_row() {
    let scratch = Scratch::new();
    for (name, seed) in [("train.csv", 1), ("calibration.csv", 2), ("new.csv", 3)] {
        scratch.write(name, &weighted_rows(400, seed));
    }
    scratch.gam(&["fit", "train.csv", "y ~ s(x)", "--weights-column", "w", "--out", "model.gam"]);
    scratch.gam(&["predict", "model.gam", "new.csv", "--out", "plain.csv"]);
    let conformal = ["--conformal", "--calibration", "calibration.csv", "--level", "0.9"];
    let files = ["predict", "model.gam", "new.csv", "--out", "band.csv"];
    scratch.gam(&[&files[..], &conformal].concat());

    let [mean, lower, upper] = ["posterior_mean", "posterior_mean_lower", "posterior_mean_upper"]
        .map(|name| scratch.column("band.csv", name));
    assert_eq!(mean, scratch.column("plain.csv", "posterior_mean"));
    // Neighbours hardly differ in the standard error of the mean.
    for row in (0..400).step_by(2) {
        let [light, heavy] = [row, row + 1].map(|row| upper[row] - lower[row]);
        assert!(light > 3.0 * heavy, "row {row}: {light} and {heavy}");
        assert!((upper[row] + lower[row] - 2.0 * mean[row]).abs() < 1e-9, "row {row}");
    }
    let y = scratch.column("new.csv", "y");
    let held = (0..400).filter(|&row| lower[row] <= y[row] && y[row] <= upper[row]).count();
    // 360 are expected. The 400 rows of the calibration and the 400 new ones each bring a standard
    // deviation of 6, so 8.5 together.
    assert!((326..=394).contains(&held), "the band at 90 % holds {held} of 400 responses");

    scratch.write("two.csv", "x,w\n0.5,1\n0.5,100\n");
    let draws = ["--n-draws", "4000", "--seed", "7", "--out", "draws.csv"];
    scratch.gam(&[&["generate", "model.gam", "two.csv"][..], &draws].concat());
    let [row, value] = ["row", "value"].map(|name| scratch.column("draws.csv", name));
    let [light, heavy] = [0.0, 1.0].map(|wanted| {
        let drawn: Vec<f64> =
            row.iter().zip(&value).filter(|(row, _)| **row == wanted).map(|(_, y)| *y).collect();
        assert_eq!(drawn.len(), 4000);
        let mean = drawn.iter().sum::<f64>() / 4000.0;
        (drawn.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / 4000.0).sqrt()
    });
    // Each standard deviation of 4,000 draws has a relative error of 1.1 %.
    assert!((light / heavy / 10.0 - 1.0).abs() < 0.08, "{light} and {heavy}");
}

/// `--id-column` copies a column as it is written. Every cell here reads as a number, but a number has
/// no zeros in front of it, has no 2⁵³ + 1, and is never `NA`.
#[test]
fn the_id_column_is_copied_as_it_is_written() {
    let scratch = Scratch::new();
    let rows: String = (0..20).map(|i| format!("{i},{}\n", 2 * i + i % 3)).collect();
    scratch.write("train.csv", &format!("x,y\n{rows}"));
    let ids = ["00123", "9007199254740993", "NA", "1.10"];
    let rows: String = ids.iter().map(|id| format!("{id},{id},1.5\n")).collect();
    scratch.write("new.csv", &format!("id,posterior_mean,x\n{rows}"));
    scratch.gam(&["fit", "train.csv", "y ~ x", "--out", "model.gam"]);

    let files = ["predict", "model.gam", "new.csv", "--out", "out.csv", "--id-column"];
    scratch.gam(&[&files[..], &["id"]].concat());
    let (header, rows) = scratch.table("out.csv");
    assert_eq!(header[0], "id");
    assert_eq!(rows.iter().map(|row| &row[0]).collect::<Vec<_>>(), ids);
    // It can't take the name of a column that the prediction has.
    let error = scratch.refused(&[&files[..], &["posterior_mean"]].concat());
    assert!(error.contains("already contains id column 'posterior_mean'"), "{error}");
}

/// The predicted means on the grid of new data, which starts at `x = 0` and ends at `x = 1`.
fn fit_and_predict_mean(formula: &str) -> Vec<f64> {
    let scratch = Scratch::new();
    let train = fixture("bspline_nonzero_anchor_train.csv");
    let new_data = fixture("bspline_nonzero_anchor_newdata.csv");
    scratch.gam(&["fit", &train, formula, "--family", "gaussian", "--out", "model.gam"]);
    scratch.gam(&["predict", "model.gam", &new_data, "--out", "predicted.csv"]);
    scratch.column("predicted.csv", "posterior_mean")
}

/// A smooth anchored at a non-zero value keeps that value at the endpoint through fit, save, load and
/// predict (#2297). The anchor is a fixed offset of the design: the free columns vanish at the endpoint,
/// so the prediction there is the anchor whatever the data say. The data lie near 5 at `x = 0` and near
/// 8 at `x = 1`.
#[test]
fn an_anchored_smooth_keeps_its_value_at_the_endpoint_2297() {
    let anchored = fit_and_predict_mean("y ~ s(x, bc_left=anchored, anchor_left=1.0)");
    let free = fit_and_predict_mean("y ~ s(x)");
    assert_eq!((anchored.len(), free.len()), (7, 7));
    assert!(anchored.iter().chain(&free).all(|mean| mean.is_finite()));

    let (pin, unpinned) = (anchored[0], free[0]);
    assert!((pin - 1.0).abs() < 1e-4, "the anchor is 1, the prediction {pin}");
    assert!(unpinned > 3.0, "without an anchor the data decide, not {unpinned}");

    // The anchor holds one endpoint and moves nothing far from it.
    let (right, free_right) = (anchored[6], free[6]);
    assert!((right - free_right).abs() < 1.0, "{right} and {free_right} at the free endpoint");
    assert!(right - pin > 2.0, "the smooth rises from {pin} to the data, not to {right}");
}

/// A perfectly separated binomial fit is saved, and `predict` and `report` load it in processes of their
/// own (#2273). The save and the load each check the fit's convergence evidence, and the load once
/// refused what the save had accepted (#2316).
#[test]
fn a_separated_fit_is_saved_and_predicts_2273() {
    let scratch = Scratch::new();
    let data = fixture("exact_separation_binomial_n40_2273.csv");
    scratch.gam(&["fit", &data, "y ~ x", "--family", "binomial", "--out", "model.gam"]);
    // The zeros lie in [1, 3], the ones in [10, 12].
    scratch.write("grid.csv", "x\n2\n6\n11\n");
    scratch.gam(&["predict", "model.gam", "grid.csv", "--out", "predicted.csv"]);
    scratch.gam(&["report", "model.gam", &data, "report.html"]);

    let means = scratch.column("predicted.csv", "posterior_mean");
    let [zeros, between, ones] = means[..] else {
        panic!("one prediction per row of the grid: {means:?}");
    };
    assert!(zeros < 0.3 && ones > 0.7, "the fit separates the classes: {means:?}");
    assert!(zeros < between && between < ones, "{means:?}");
}

/// A Weibull model of six subjects in `model.gam`, and its predictions for them with the conditional
/// covariance in `predicted.csv`.
fn predict_six_subjects(scratch: &Scratch) {
    scratch.write("subjects.csv", SUBJECTS);
    let formula = "Surv(entry, exit, event) ~ x";
    let likelihood = ["--survival-likelihood", "weibull", "--out", "model.gam"];
    scratch.gam(&[&["fit", "subjects.csv", formula][..], &likelihood].concat());
    let band = ["--uncertainty", "--level", "0.95", "--covariance-mode", "conditional"];
    let files = ["predict", "model.gam", "subjects.csv", "--out", "predicted.csv"];
    scratch.gam(&[&files[..], &band].concat());
}

/// The survival band of `gam predict --uncertainty` is the image of η's credible interval under
/// `S = exp(-exp(η))` (#3560). It used to be the posterior mean ± z·sd(S), clamped to `[0, 1]`, which
/// is not a central interval of a skewed `S`.
#[test]
fn a_survival_band_is_the_image_of_the_interval_of_eta_3560() {
    let scratch = Scratch::new();
    predict_six_subjects(&scratch);
    // An active monotonicity constraint makes the interval that of the truncated law instead of
    // η ± z·se. The band is still that interval's image, which contains the plug-in survival.
    let constrained = scratch
        .model()
        .fit_result
        .as_ref()
        .and_then(|fit| fit.geometry.as_ref())
        .is_some_and(|geometry| geometry.constrained_posterior.is_some());
    let z = standard_normal_quantile(0.975).expect("a normal quantile");
    let survival = |eta: f64| (-eta.exp()).exp();
    let [eta, eta_se, plugin, lower, upper] =
        ["eta", "eta_std_error", "survival_prob_plugin", "mean_lower", "mean_upper"]
            .map(|name| scratch.column("predicted.csv", name));
    assert_eq!(eta.len(), 6);
    for row in 0..6 {
        let (lower, upper, plugin) = (lower[row], upper[row], plugin[row]);
        assert!(0.0 < lower && lower < upper && upper < 1.0, "row {row}: [{lower:e}, {upper:e}]");
        assert!(lower <= plugin && plugin <= upper, "row {row}: {plugin} in [{lower}, {upper}]");
        if !constrained {
            let z_se = z * eta_se[row];
            for (got, bound) in [(lower, eta[row] + z_se), (upper, eta[row] - z_se)] {
                // `exp(-exp(b))` turns a rounding of `b` into `exp(b)` times as much of itself.
                let want = survival(bound);
                let roundings = 2.0 + 4.0 * bound.exp() * (1.0 + bound.abs());
                assert!(
                    (got - want).abs() <= roundings * f64::EPSILON * want,
                    "row {row}: the band end {got:e} is not the transformed eta bound {want:e}"
                );
            }
        }
    }
}

/// The `std_error` of a survival prediction is the posterior SD of `survival_prob`, the quantity beside
/// it, and the SD of the index has the name `eta_std_error` (#4533).
#[test]
fn a_survival_standard_error_is_that_of_the_survival_4533() {
    let scratch = Scratch::new();
    predict_six_subjects(&scratch);
    assert_eq!(
        scratch.table("predicted.csv").0,
        [
            "eta",
            "survival_prob_plugin",
            "survival_prob",
            "failure_prob",
            "eta_std_error",
            "std_error",
            "mean_lower",
            "mean_upper"
        ],
    );
    let [eta_se, se] =
        ["eta_std_error", "std_error"].map(|name| scratch.column("predicted.csv", name));
    assert_eq!(se.len(), 6);
    for (row, (&eta_se, &se)) in eta_se.iter().zip(&se).enumerate() {
        assert!(eta_se > 0.0 && se > 0.0, "row {row}: {eta_se} and {se}");
        // `S(η) = exp(-exp(η))` has `|dS/dη| <= 1/e`, and a function with Lipschitz constant L has
        // `Var f(X) <= L² Var X`. The SD of η itself breaks this bound.
        let bound = eta_se / std::f64::consts::E;
        assert!(se <= bound * (1.0 + 1e-9), "row {row}: {se} is above {bound}");
    }
}

/// A transformation-normal model predicts its posterior mean, and with `--observation-interval` the
/// quantiles of a fresh response.
#[test]
fn a_transformation_normal_model_predicts_its_posterior_mean_and_its_quantiles() {
    let scratch = Scratch::new();
    let mut rng = SplitMixNormalRng::new(0x2600_C7Du64);
    let table: String = (0..256).map(|_| format!("{}\n", rng.standard_normal().exp())).collect();
    scratch.write("train.csv", &format!("y\n{table}"));
    scratch.write("new.csv", "y\n1.0\n");
    let family = ["--family", "transformation-normal", "--out", "fit.gam"];
    scratch.gam(&[&["fit", "train.csv", "y ~ 1"][..], &family].concat());
    let files = ["predict", "fit.gam", "new.csv", "--out", "out.csv"];
    let refused = |flags: &[&str]| scratch.refused(&[&files[..], flags].concat());
    let predict = |flags: &[&str]| -> HashMap<String, f64> {
        scratch.gam(&[&files[..], flags].concat());
        let (names, rows) = scratch.table("out.csv");
        assert_eq!(rows.len(), 1);
        let cells = rows[0].iter().map(|cell| cell.parse::<f64>().expect("a number"));
        names.into_iter().zip(cells).collect()
    };

    let point = predict(&[]);
    assert!(point["mean"] != point["mean_plugin"], "the plug-in was published as the mean: {point:?}");

    let band = predict(&["--uncertainty", "--observation-interval"]);
    assert_eq!(band["mean"], point["mean"], "an interval moved the point");
    assert!(band["observation_lower"] < band["mean"], "{band:?}");
    assert!(band["mean"] < band["observation_upper"], "{band:?}");
    assert!(!band.contains_key("std_error") && !band.contains_key("mean_lower"), "{band:?}");

    // The band has no smoothing-corrected covariance, and the spread of the mean is not known.
    let refusal =
        refused(&["--uncertainty", "--observation-interval", "--covariance-mode", "smoothing"]);
    assert!(refusal.contains("ask for the conditional covariance"), "{refusal}");
    let refusal = refused(&["--uncertainty"]);
    assert!(refusal.contains("no interval for the mean"), "{refusal}");
}

/// Whether each horse of the complete rows died, and its pulse, temperature and packed cell volume,
/// standardized.
fn write_horses(path: &Path) -> usize {
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/datasets/horse.csv");
    let mut reader = csv::Reader::from_path(source).expect("open horse.csv");
    let headers = reader.headers().expect("the header row").clone();
    let column = |name: &str| {
        headers.iter().position(|header| header == name).expect("a column of horse.csv")
    };
    let outcome = column("outcome");
    let measured = ["pulse", "rectal_temp", "packed_cell_volume"].map(column);
    let mut died = Vec::new();
    let mut values = [const { Vec::<f64>::new() }; 3];
    for record in reader.records() {
        let record = record.expect("a row of horse.csv");
        let row = measured.map(|index| record[index].parse::<f64>());
        if let ("lived" | "died" | "euthanized", [Ok(pulse), Ok(temperature), Ok(volume)]) =
            (&record[outcome], row)
        {
            died.push(&record[outcome] != "lived");
            for (column, value) in values.iter_mut().zip([pulse, temperature, volume]) {
                column.push(value);
            }
        }
    }
    let rows = died.len() as f64;
    for column in &mut values {
        let mean = column.iter().sum::<f64>() / rows;
        let variance = column.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / rows;
        column.iter_mut().for_each(|value| *value = (*value - mean) / variance.sqrt());
    }
    let mut writer = csv::Writer::from_path(path).expect("create the training table");
    writer.write_record(["y", "pulse", "temperature", "volume"]).expect("write the header");
    for (row, &died) in died.iter().enumerate() {
        let cells = [f64::from(died), values[0][row], values[1][row], values[2][row]];
        writer.write_record(cells.map(|cell| cell.to_string())).expect("write a row");
    }
    writer.flush().expect("write the training table");
    died.len()
}

/// `gam fit` refused to save a Bernoulli marginal-slope fit that had withheld its covariance, when its
/// penalized precision lived on the active coordinates of a gauge, although prediction lifts that
/// precision (gam#1561).
///
/// The horse-colic data ends in that state: 216 rows hold 49 distinct pulses, so a bin of the
/// empirical score measure cuts a group of equal scores, and the generated-regressor correction has
/// no derivative there.
#[test]
fn a_marginal_slope_fit_without_its_covariance_is_saved_and_predicts() {
    let scratch = Scratch::new();
    let rows = write_horses(&scratch.path("horses.csv"));
    let smooths = "s(temperature, bs=ps, knots=8, double_penalty=false) + \
                   s(volume, bs=ps, knots=8, double_penalty=false)";
    let formula = format!("y ~ {smooths}");
    let slope = ["--slope-formula", smooths, "--z-column", "pulse", "--out", "horses.gam"];
    scratch.gam(&[&["fit", "horses.csv", &formula][..], &slope].concat());

    // A withheld covariance has no band, and the refusal is the fit's own reason.
    let predict = ["predict", "horses.gam", "horses.csv", "--out", "predicted.csv"];
    let error = scratch.refused(&[&predict[..], &["--uncertainty"]].concat());
    assert!(error.contains("rows are tied"), "{error}");
    assert!(error.contains("no coefficient covariance"), "{error}");

    // The posterior mean integrates over the lifted precision. This class calls it `mean`.
    scratch.gam(&predict);
    let [mean, plugin] =
        ["mean", "mean_plugin"].map(|name| scratch.column("predicted.csv", name));
    assert_eq!(mean.len(), rows);
    assert!(mean.iter().chain(&plugin).all(|value| (0.0..=1.0).contains(value)));
    assert!(
        mean.iter().zip(&plugin).any(|(mean, plugin)| (mean - plugin).abs() > 1e-3),
        "the reported mean is the plug-in one"
    );
}
