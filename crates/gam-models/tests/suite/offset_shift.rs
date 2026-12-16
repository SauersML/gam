//! An offset that carries nearly all of the response's variation leaves the smooth's own fit alone.

use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};

/// The effective degrees of freedom of `s(x)` for `y = f(x) + noise + slope·x` with offset `slope·x`.
fn edf_beside_an_offset(slope: f64) -> f64 {
    let rows = (0..200)
        .map(|i| {
            let x = (i as f64 + 0.5) / 200.0;
            let noise = 0.1 * ((i * 7919 % 101) as f64 / 50.0 - 1.0);
            let y = (12.0 * x).sin() + noise + slope * x;
            StringRecord::from(vec![x.to_string(), y.to_string(), (slope * x).to_string()])
        })
        .collect();
    let headers = ["x", "y", "off"].map(str::to_string).to_vec();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("encode the rows");
    let config = FitConfig {
        family: Some("gaussian".to_string()),
        offset_column: Some("off".to_string()),
        ..FitConfig::default()
    };
    let FitResult::Standard(result) = fit_from_formula("y ~ s(x)", &data, &config)
        .unwrap_or_else(|error| panic!("offset {slope}·x: {error}"))
    else {
        panic!("expected a standard fit");
    };
    result.fit.edf_total().expect("the fit reports its EDF")
}

#[test]
fn a_large_offset_does_not_oversmooth_the_response_beside_it() {
    let plain = edf_beside_an_offset(0.0);
    assert!(plain > 5.0, "sin(12x) needs a flexible smooth, got EDF {plain}");
    for slope in [1.0e3, 1.0e5] {
        let edf = edf_beside_an_offset(slope);
        assert!((edf - plain).abs() < 0.05, "offset {slope}·x: EDF {edf} against {plain}");
    }
}
