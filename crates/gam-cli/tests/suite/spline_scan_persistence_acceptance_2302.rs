//! Persistence acceptance for #2302: a fresh `gam fit` process must save the
//! exact O(n) spline-scan posterior, and fresh `gam predict` / `gam report`
//! processes must consume that state without a dense fit or training design.

use crate::support::Scratch;
use gam::inference::model::FittedModel;

#[test]
fn fresh_processes_replay_saved_scan_for_predict_and_report() {
    let scratch = Scratch::new();
    let mut train = String::from("x,y\n");
    for i in 0..48 {
        let x = i as f64 / 47.0;
        let deterministic_noise = 0.025 * ((i % 7) as f64 - 3.0);
        train.push_str(&format!("{x},{}\n", (6.0 * x).sin() + 0.35 * x + deterministic_noise));
    }
    scratch.write("train.csv", &train);
    let query = [-0.25, 0.0, 0.375, 0.8, 1.0, 1.25];
    scratch.write("query.csv", &format!("x\n{}\n", query.map(|x: f64| x.to_string()).join("\n")));

    let formula = "y ~ s(x, bs=\"ps\", degree=3, penalty_order=2, double_penalty=False)";
    let fit = ["fit", "train.csv", formula, "--family", "gaussian", "--out", "scan_model.gam"];
    let printed = scratch.gam(&fit).stdout;
    assert!(printed.contains("spline-scan fit"), "{printed}");

    // This is the decisive representation check: predict/report receive neither
    // responses nor a dense design, and the persisted model has no dense fit to
    // fall back to. Their only executable posterior is `SavedSplineScan::state`.
    let saved =
        FittedModel::load_from_path(&scratch.path("scan_model.gam")).expect("load the saved scan");
    assert!(saved.payload().spline_scan.is_some());
    assert!(saved.payload().fit_result.is_none());
    assert!(saved.payload().resolved_termspec.is_none());
    let (feature_column, scan) = saved
        .saved_spline_scan()
        .expect("restore persisted scan state")
        .expect("model must carry the scan representation");
    assert_eq!(feature_column, "x");

    // The scan's posterior variance is conditional on the smoothing parameter, and it refuses the
    // corrected covariance that is the default (#2296).
    let band = ["--uncertainty", "--covariance-mode", "conditional", "--level", "0.9"];
    let files = ["predict", "scan_model.gam", "query.csv", "--out", "prediction.csv"];
    scratch.gam(&[&files[..], &band].concat());

    let (header, rows) = scratch.table("prediction.csv");
    assert_eq!(
        header,
        // The scan replays through the standard estimand-explicit writer
        // (#2785): identity link, so the plug-in pair and the posterior mean
        // are one value.
        [
            "linear_predictor_plugin",
            "mean_plugin",
            "posterior_mean",
            "linear_predictor_standard_error",
            "posterior_mean_standard_error",
            "posterior_mean_lower",
            "posterior_mean_upper",
        ]
    );
    assert_eq!(rows.len(), query.len());
    // The profiled σ̂² divides the innovations quadratic by n − order (48 rows,
    // cubic order 2), so the 90% band's multiplier is t_{0.95, 46}, not z_{0.95}.
    assert_eq!(scan.residual_degrees_of_freedom(), 46.0);
    let z = gam_math::probability::student_t_quantile(0.95, 46.0).expect("90% Student-t quantile");
    for ((row, &x), row_index) in rows.iter().zip(&query).zip(0..) {
        let (mean, variance) = scan.predict(x).expect("direct saved-scan prediction");
        let se = variance.max(0.0).sqrt();
        // The CSV carries each value's shortest round-trip decimal, so the
        // fresh process must print exactly the persisted scan's numbers.
        let exact = |value: f64| ryu::Buffer::new().format(value).to_string();
        let expected = [
            exact(mean),
            exact(mean),
            exact(mean),
            exact(se),
            exact(se),
            exact(mean - z * se),
            exact(mean + z * se),
        ];
        assert_eq!(
            row.iter().collect::<Vec<_>>(),
            expected.iter().map(String::as_str).collect::<Vec<_>>(),
            "fresh-process CLI prediction drifted from the persisted scan at row {row_index} (x={x})"
        );
    }

    // No DATA argument is supplied: a fresh report process has only the model
    // file, so a successful scalar report necessarily comes from the scan state.
    scratch.gam(&["report", "scan_model.gam"]);
    let report = scratch.read("scan_model.report.html");
    assert!(report.contains("Exact O(n) state-space spline scan for s(x)"));
    assert!(report.contains("no coefficient table is shown"));
    assert!(report.contains(&format!("EDF={:.3}", scan.edf())));
    assert!(report.contains(&format!("knots={}", scan.knots.len())));
}
