//! A Firth fit with a learned length scale has no outer Hessian over that length scale: the
//! second derivative of its Laplace correction is known in the smoothing parameters only. The
//! joint search must end on a certified optimum from gradients alone.
//!
//! The rows are the first 200 of the gam#3236 Gamma surface, with the response replaced by
//! whether it exceeds 2.

use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};

#[test]
fn firth_fit_learns_a_length_scale_from_gradients() {
    let csv_text = include_str!("fixtures/matern_gamma_surface_3236_seed0.csv");
    let records = csv::Reader::from_reader(csv_text.as_bytes())
        .records()
        .take(200)
        .map(|record| {
            let record = record.expect("fixture row");
            let y: f64 = record[0].parse().expect("y");
            StringRecord::from(vec![if y > 2.0 { "1" } else { "0" }, &record[1], &record[2]])
        })
        .collect();
    let headers = ["y", "x", "z"].map(str::to_string).to_vec();
    let data = encode_recordswith_inferred_schema(headers, records).expect("encode the rows");
    let config = FitConfig {
        family: Some("binomial".to_string()),
        firth: true,
        ..FitConfig::default()
    };
    let FitResult::Standard(result) = fit_from_formula("y ~ matern(x, z)", &data, &config)
        .unwrap_or_else(|error| panic!("the Firth fit must reach a certified optimum: {error}"))
    else {
        panic!("expected a standard fit");
    };
    let search = result
        .kappa_timing
        .expect("the length scale is learned by the joint search");
    eprintln!(
        "joint search: {} gradient evaluations in {:.3} s, {} value evaluations in {:.3} s; \
         criterion {:?}",
        search.eval_calls,
        search.eval_total_s,
        search.cost_calls,
        search.cost_total_s,
        result.fit.reml_score(),
    );
    assert!(search.eval_calls > 0, "the joint search ran on gradients");
    assert_eq!(search.efs_calls, 0, "the joint search took no fixed-point step");
}
