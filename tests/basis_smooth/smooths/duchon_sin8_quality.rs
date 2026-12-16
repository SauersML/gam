//! Duchon sin8 quality regression, framed by BASIS RESOLUTION against the mature
//! Duchon comparator (mgcv `bs="ds"`, `m=c(2,0)`, REML) on byte-identical data.
//!
//! sin(2π·8·x) at σ=0.10 is eight cycles of signal. Whether a Duchon smoother can
//! recover it is set by how many knots span those cycles. mgcv 1.8.41 shows three
//! regimes:
//!
//! * `centers=50` (~6 knots/period): the mature smoother ESCAPES the shelf —
//!   sum_edf≈47, truth RMSE≈0.049, max error≈0.19. This is a genuine-recovery
//!   regime, so we hold gam to an absolute max-error budget (a real statement
//!   about recovering a peak-2.0 sine) AND to match-or-beat mgcv on truth RMSE.
//! * DEFAULT rank: the mature smoother SHELVES to a near-flat fit — sum_edf≈2,
//!   truth RMSE≈0.70 (the trivial-predictor level). An absolute recovery budget
//!   is not a meaningful quality bar there because mgcv itself cannot meet one;
//!   the objective assertion is that gam shelves NO WORSE than mgcv on truth
//!   recovery. Escape is the job of an explicitly-resolved basis, not the default.
//! * `centers=20` (~2.5 knots/period, near-Nyquist): also resolution-limited, so
//!   again match-or-beat-mgcv on truth recovery at the same `k`, with a small
//!   slack factor for robustness near Nyquist.
//!
//! Every arm is therefore tied to a mature Duchon implementation at its own
//! resolution, and the absolute budget is asserted only where the basis can
//! actually support recovery.

use csv::StringRecord;
use gam::matrix::LinearOperator;
use gam::smooth::build_term_collection_design;
use gam::test_support::reference::{Column, rmse, run_r};
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};
use ndarray::Array2;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};

fn make_sin_dataset(freq: f64, sigma: f64, n: usize, seed: u64) -> gam::data::EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let ux = Uniform::new(0.0, 1.0).expect("uniform");
    let noise = Normal::new(0.0, sigma).expect("normal");
    let mut x: Vec<f64> = (0..n).map(|_| ux.sample(&mut rng)).collect();
    x.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let two_pi_f = 2.0 * std::f64::consts::PI * freq;
    let y_noisy: Vec<f64> = x
        .iter()
        .map(|&t| (two_pi_f * t).sin() + noise.sample(&mut rng))
        .collect();

    let headers = ["x", "y"].into_iter().map(String::from).collect();
    let rows: Vec<StringRecord> = x
        .iter()
        .zip(y_noisy.iter())
        .map(|(a, b)| StringRecord::from(vec![a.to_string(), b.to_string()]))
        .collect();
    encode_recordswith_inferred_schema(headers, rows).expect("encode sin dataset")
}

fn fit_and_predict(
    formula: &str,
    data: &gam::data::EncodedDataset,
    x_test: &[f64],
) -> Vec<f64> {
    let cfg = FitConfig {
        family: Some("gaussian".to_string()),
        ..FitConfig::default()
    };
    let result = fit_from_formula(formula, data, &cfg).expect("duchon fit succeeded");
    let FitResult::Standard(fit) = result else {
        panic!("expected standard fit")
    };
    let n = x_test.len();
    let mut m = Array2::<f64>::zeros((n, data.headers.len()));
    let x_col = data.column_map()["x"];
    for (i, &t) in x_test.iter().enumerate() {
        m[[i, x_col]] = t;
    }
    let test_design = build_term_collection_design(m.view(), &fit.resolvedspec)
        .expect("rebuild design from frozen spec");
    test_design.design.apply(&fit.fit.beta).to_vec()
}

fn mgcv_duchon_predict(data: &gam::data::EncodedDataset, x_test: &[f64], k: usize) -> Vec<f64> {
    let x_col = data.column_map()["x"];
    let y_col = data.column_map()["y"];
    let mut x_all = data.values.column(x_col).to_vec();
    x_all.extend_from_slice(x_test);
    let mut y_all = data.values.column(y_col).to_vec();
    y_all.extend(std::iter::repeat_n(0.0, x_test.len()));
    let mut is_train = vec![1.0; data.values.nrows()];
    is_train.extend(std::iter::repeat_n(0.0, x_test.len()));

    let r = run_r(
        &[
            Column::new("x", &x_all),
            Column::new("y", &y_all),
            Column::new("is_train", &is_train),
        ],
        &format!(
            r#"
            suppressPackageStartupMessages(library(mgcv))
            train <- df[df$is_train > 0.5, ]
            grid  <- df[df$is_train < 0.5, ]
            m <- gam(y ~ s(x, bs = "ds", k = {k}, m = c(2, 0)),
                     data = train, method = "REML")
            emit("fitted", as.numeric(predict(m, newdata = grid)))
            "#
        ),
    );
    r.vector("fitted").to_vec()
}

fn max_abs_err(yhat: &[f64], y: &[f64]) -> f64 {
    yhat.iter()
        .zip(y.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[test]
fn duchon_sin8_max_error_within_budget() {
    init_parallelism();
    let data = make_sin_dataset(8.0, 0.10, 240, 11);
    let x_test: Vec<f64> = (0..400).map(|i| 0.001 + 0.998 * i as f64 / 399.0).collect();
    let y_truth_test: Vec<f64> = x_test
        .iter()
        .map(|t| (2.0 * std::f64::consts::PI * 8.0 * t).sin())
        .collect();

    // ---- centers=50: genuine-recovery regime (mgcv escapes here) ----
    // A well-resolved basis must actually reconstruct the sine, so it carries BOTH
    // an absolute max-error budget and a match-or-beat-mgcv truth-RMSE check.
    // Truth peak-to-peak is 2.0; the measured MSI run reaches max_err≈0.11 (gam)
    // and ≈0.19 (mgcv), so 0.25 is a real recovery budget an order below the
    // ≈1.10 max error of the near-flat shelf — not the old 0.60 rubber-stamp.
    let c50 = fit_and_predict("y ~ duchon(x, centers=50)", &data, &x_test);
    let c50_max = max_abs_err(&c50, &y_truth_test);
    let c50_rmse = rmse(&c50, &y_truth_test);
    let c50_budget = 0.25_f64;
    // The absolute max-error budget is a statement about gam alone, so it is
    // taken BEFORE the mgcv call: on a host without R the missing interpreter
    // then withholds only the comparison it owns, not this budget.
    assert!(
        c50_max <= c50_budget,
        "well-resolved centers=50 Duchon oversmooths sin8 at σ=0.10: \
         max_err {c50_max:.4} > {c50_budget:.2} (truth peak=2.0)"
    );
    let mgcv_c50 = mgcv_duchon_predict(&data, &x_test, 50);
    let mgcv_c50_rmse = rmse(&mgcv_c50, &y_truth_test);
    eprintln!(
        "[duchon-sin8] duchon-centers50 max_err={c50_max:.4} truth_rmse={c50_rmse:.4}; \
         mgcv-ds-k50 truth_rmse={mgcv_c50_rmse:.4}"
    );
    assert!(
        c50_rmse <= 1.10 * mgcv_c50_rmse,
        "centers=50 Duchon recovers sin8 worse than mgcv bs=\"ds\" k=50: \
         gam truth_rmse={c50_rmse:.4} > 1.10 * mgcv={mgcv_c50_rmse:.4}"
    );

    // ---- default rank: resolution-limited regime (mgcv shelves here too) ----
    // At the default center count eight noisy cycles are under-resolved and the
    // mature Duchon collapses to a near-flat fit (truth RMSE≈0.70). An absolute
    // recovery budget is not meaningful (mgcv cannot meet one); the objective bar
    // is that gam shelves no worse than mgcv on truth recovery.
    let dflt = fit_and_predict("y ~ duchon(x)", &data, &x_test);
    let dflt_rmse = rmse(&dflt, &y_truth_test);
    let mgcv_dflt = mgcv_duchon_predict(&data, &x_test, 40);
    let mgcv_dflt_rmse = rmse(&mgcv_dflt, &y_truth_test);
    eprintln!(
        "[duchon-sin8] duchon-default truth_rmse={dflt_rmse:.4}; \
         mgcv-ds-k40 truth_rmse={mgcv_dflt_rmse:.4}"
    );
    assert!(
        dflt_rmse <= 1.10 * mgcv_dflt_rmse,
        "default-rank Duchon recovers sin8 worse than the equally resolution-limited \
         mgcv bs=\"ds\" k=40: gam truth_rmse={dflt_rmse:.4} > 1.10 * mgcv={mgcv_dflt_rmse:.4}"
    );

    let gam_centers20 = fit_and_predict("y ~ duchon(x, centers=20)", &data, &x_test);
    let mgcv_centers20 = mgcv_duchon_predict(&data, &x_test, 20);
    let gam_max = max_abs_err(&gam_centers20, &y_truth_test);
    let mgcv_max = max_abs_err(&mgcv_centers20, &y_truth_test);
    let gam_truth_rmse = rmse(&gam_centers20, &y_truth_test);
    let mgcv_truth_rmse = rmse(&mgcv_centers20, &y_truth_test);
    eprintln!(
        "[duchon-sin8] duchon-centers20 max_err={gam_max:.4} \
         truth_rmse={gam_truth_rmse:.4}; mgcv-ds-k20 max_err={mgcv_max:.4} \
         truth_rmse={mgcv_truth_rmse:.4}"
    );
    // Match-or-beat with a small slack factor: 20 knots over eight cycles is a
    // near-Nyquist design where an exact RMSE tie is fragile, so allow gam to be
    // within 10% of the mature mgcv `bs="ds"` k=20 truth-recovery RMSE.
    let slack = 1.10_f64;
    assert!(
        gam_truth_rmse <= slack * mgcv_truth_rmse,
        "near-Nyquist centers=20 Duchon must match-or-beat (within {slack:.2}×) mgcv \
         bs=\"ds\" k=20 on truth RMSE: gam={gam_truth_rmse:.4}, mgcv={mgcv_truth_rmse:.4} \
         (max_err gam={gam_max:.4}, mgcv={mgcv_max:.4})"
    );
}
