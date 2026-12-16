//! A Duchon spline starts with every penalty on, and the fit must turn off those it does
//! not need, or it would be worse than `s(x, bs = "ds")` of mgcv.

use gam::matrix::LinearOperator;
use gam::smooth::build_term_collection_design;
use gam::test_support::reference::{Column, rmse, run_r};
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};
use ndarray::Array2;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

/// DESELECTION RECOVERS TRUTH. Fit a Gaussian default `duchon(x, k=20)` (all
/// four penalties on) on a smooth sine. REML must deselect the blocks that do
/// not help, so the all-on default both recovers the truth (RMSE clearly below
/// the trivial predictor) AND matches-or-beats mgcv `s(x, bs="ds", k=20,
/// m=c(2,0))` within a 10% accuracy margin. If the always-on tension/mass/ridge
/// blocks ever degraded the fit, this would fail — that is exactly the
/// regression the all-on design must avoid.
#[test]
fn deselection_recovers_truth() {
    init_parallelism();

    // Smooth low-frequency truth: f(x) = sin(2π·x), one period over [0,1], which
    // a k=20 cubic Duchon basis resolves comfortably so REML can drive the error
    // to the noise floor if (and only if) it deselects the unhelpful penalties.
    let n = 200usize;
    let mut rng = StdRng::seed_from_u64(123);
    let noise = Normal::new(0.0, 0.05).expect("normal");
    let mut x: Vec<f64> = (0..n).map(|i| i as f64 / (n as f64 - 1.0)).collect();
    x.sort_by(|a, b| a.partial_cmp(b).expect("finite x"));
    let two_pi = 2.0 * std::f64::consts::PI;
    let y: Vec<f64> = x
        .iter()
        .map(|&t| (two_pi * t).sin() + noise.sample(&mut rng))
        .collect();

    let headers = ["x", "y"].into_iter().map(String::from).collect();
    let rows = x
        .iter()
        .zip(y.iter())
        .map(|(a, b)| csv::StringRecord::from(vec![a.to_string(), b.to_string()]))
        .collect();
    let ds = encode_recordswith_inferred_schema(headers, rows).expect("encode synthetic dataset");
    let x_idx = ds.column_map()["x"];

    let cfg = FitConfig {
        family: Some("gaussian".to_string()),
        ..FitConfig::default()
    };
    let result = fit_from_formula("y ~ duchon(x, k=20)", &ds, &cfg).expect("gam duchon fit");
    let FitResult::Standard(fit) = result else {
        panic!("expected a standard GAM fit for a gaussian Duchon smooth");
    };

    // Dense interior grid (avoid extrapolation edges).
    let m = 201usize;
    let x_test: Vec<f64> = (0..m)
        .map(|i| 0.005 + 0.99 * i as f64 / (m as f64 - 1.0))
        .collect();
    let y_truth: Vec<f64> = x_test.iter().map(|&t| (two_pi * t).sin()).collect();
    let mut grid = Array2::<f64>::zeros((m, ds.headers.len()));
    for (i, &t) in x_test.iter().enumerate() {
        grid[[i, x_idx]] = t;
    }
    let design = build_term_collection_design(grid.view(), &fit.resolvedspec)
        .expect("rebuild Duchon design at test grid");
    let gam_fitted: Vec<f64> = design.design.apply(&fit.fit.beta).to_vec();
    assert!(
        gam_fitted.iter().all(|v| v.is_finite()),
        "all-on default Duchon produced non-finite fitted values"
    );

    // (a) Genuine recovery: a constant predictor scores RMS(sin)≈0.707; a real
    // reconstruction of a single-period sine sits far below. 0.20 is a
    // non-degeneracy floor a deselecting all-on default must clear. This is a
    // statement about gam alone, so it is taken BEFORE the reference
    // subprocess: a host without R then withholds only the mgcv comparison,
    // not gam's own recovery coverage.
    let gam_truth_rmse = rmse(&gam_fitted, &y_truth);
    assert!(
        gam_truth_rmse < 0.20,
        "all-on default Duchon failed to recover sin(2πx): RMSE-vs-truth={gam_truth_rmse:.4} \
         (REML must deselect the unhelpful blocks; trivial predictor ≈ 0.707)"
    );

    // Same data fit by mgcv bs="ds", m=c(2,0): the mature Duchon baseline.
    let mut x_all = x.clone();
    x_all.extend_from_slice(&x_test);
    let mut y_all = y.clone();
    y_all.extend(std::iter::repeat_n(0.0, m));
    let mut is_train = vec![1.0; n];
    is_train.extend(std::iter::repeat_n(0.0, m));
    let r = run_r(
        &[
            Column::new("x", &x_all),
            Column::new("y", &y_all),
            Column::new("is_train", &is_train),
        ],
        r#"
        suppressPackageStartupMessages(library(mgcv))
        train <- df[df$is_train > 0.5, ]
        grid  <- df[df$is_train < 0.5, ]
        m <- gam(y ~ s(x, bs = "ds", k = 20, m = c(2, 0)), data = train, method = "REML")
        emit("fitted", as.numeric(predict(m, newdata = grid)))
        "#,
    );
    let mgcv_fitted = r.vector("fitted");
    assert_eq!(mgcv_fitted.len(), m, "mgcv prediction length mismatch");

    let mgcv_truth_rmse = rmse(mgcv_fitted, &y_truth);
    eprintln!(
        "duchon-deselection-recovers-truth: n={n} grid={m} sigma=0.05 \
         gam_truth_rmse={gam_truth_rmse:.4} mgcv_truth_rmse={mgcv_truth_rmse:.4}"
    );

    // (b) Match-or-beat mgcv on truth recovery within a 10% accuracy margin. The
    // all-on default must be at least as accurate as the mature Duchon — REML
    // deselecting the unused tension/mass/ridge blocks is what makes this hold.
    assert!(
        gam_truth_rmse <= mgcv_truth_rmse * 1.10,
        "all-on default Duchon recovers the truth worse than mgcv: \
         gam RMSE-vs-truth={gam_truth_rmse:.4} > 1.10 * mgcv RMSE-vs-truth={mgcv_truth_rmse:.4} \
         (the always-on penalties must be deselected by REML, not left to hurt)"
    );
}
