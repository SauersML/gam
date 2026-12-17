//! A Matérn smooth outside the training range. `terms_predict_the_truth_at_new_points`
//! has the bases that go on in a straight line (#806).

use gam::test_support::cli_harness::fit_then_predict_gaussian;

/// `matern(x)` on the noise-free line `y = 0.5 + 1.25·x`, `x ∈ [0, 2]`. A Matérn
/// kernel decays with distance, so far outside the hull the fit reverts toward
/// its mean (≈ the grand mean 1.75 here) — it does **not** stay pinned at the
/// boundary fitted value 3.0. The flat-clamp bug produced exactly the boundary
/// value; the correct extrapolation moves away from it while staying bounded.
#[test]
fn radial_matern_reverts_to_mean_instead_of_freezing_at_the_boundary() {
    let dir = tempfile::tempdir().expect("tempdir");
    let train = dir.path().join("train.csv");
    let pred_in = dir.path().join("pred.csv");
    let model = dir.path().join("model.json");
    let out = dir.path().join("out.csv");

    {
        let mut w = csv::Writer::from_path(&train).expect("train csv");
        w.write_record(["x", "y"]).unwrap();
        let n = 200usize;
        for i in 0..n {
            let x = 2.0 * i as f64 / (n - 1) as f64;
            w.write_record([format!("{x:.12}"), format!("{:.12}", 0.5 + 1.25 * x)])
                .unwrap();
        }
        w.flush().unwrap();
    }
    let probes: [f64; 3] = [1.0, 2.0, 8.0];
    {
        let mut w = csv::Writer::from_path(&pred_in).expect("pred csv");
        w.write_record(["x", "y"]).unwrap();
        for &x in &probes {
            w.write_record([format!("{x:.12}"), "0.0".to_string()])
                .unwrap();
        }
        w.flush().unwrap();
    }

    let preds = fit_then_predict_gaussian(&train, "y ~ matern(x)", &model, &pred_in, &out);
    let at = |x: f64| preds[probes.iter().position(|&p| (p - x).abs() < 1e-9).unwrap()];

    let boundary = at(2.0); // ≈ 3.0
    let far = at(8.0);
    // Moved meaningfully off the frozen boundary value (flat-clamp would give 0)…
    assert!(
        (far - boundary).abs() > 0.5,
        "matern(x) froze at the boundary: pred(8)={far:.4} vs boundary pred(2)={boundary:.4} \
         (|diff|={:.4} ≤ 0.5) — looks flat-clamped, not reverting to the kernel mean",
        (far - boundary).abs()
    );
    // …and is bounded (a Matérn fit reverts toward its mean far from the data; it
    // must not blow up). The in-hull data lives in [0.5, 3.0]; the mean is ≈ 1.75.
    assert!(
        far.abs() < 10.0 && (far - 1.75).abs() < 1.0,
        "matern(x) far extrapolation not a bounded revert-to-mean: pred(8)={far:.4} \
         (expected ≈ grand mean 1.75, |·| < 10)"
    );
}
