//! The criterion of a fit with latent coordinates is in the units of the response, like that
//! of a fit with observed ones: `y -> a*y` adds `(n - M_p) ln a` to both.

use csv::StringRecord;
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};
use serde_json::json;

const ROWS: usize = 40;

/// The criterion of `a*y ~ s(t)`, with `t` observed or latent under a prior around it.
fn criterion(scale: f64, latent: bool) -> f64 {
    let at = |row: usize| (row as f64 + 0.5) / ROWS as f64;
    let rows = (0..ROWS)
        .map(|row| {
            // Equidistributed noise of standard deviation 0.1.
            let noise = 0.1 * 12f64.sqrt() * ((row as f64 * 0.618_033_988_75).fract() - 0.5);
            let y = scale * ((6.0 * at(row)).sin() + noise);
            StringRecord::from(vec![at(row).to_string(), y.to_string()])
        })
        .collect();
    let headers = vec![if latent { "u" } else { "t" }.to_string(), "y".to_string()];
    let data = encode_recordswith_inferred_schema(headers, rows).expect("encode the rows");
    let around: Vec<[f64; 1]> = (0..ROWS).map(|row| [at(row)]).collect();
    let latents = json!({"t": {
        "n": ROWS,
        "d": 1,
        "init": around,
        "aux_prior": {"u": around, "strength": 400.0}
    }});
    let config = FitConfig { latents: latent.then_some(latents), ..FitConfig::default() };
    match fit_from_formula("y ~ s(t)", &data, &config).expect("the fit") {
        FitResult::Standard(result) => result.fit.reml_score().expect("a criterion"),
        _ => panic!("a Gaussian formula gives a standard fit"),
    }
}

#[test]
fn a_latent_fit_reports_its_criterion_in_response_units() {
    init_parallelism();
    let observed = criterion(1000.0, false) - criterion(1.0, false);
    assert!(observed > 0.9 * (ROWS - 2) as f64 * 1000f64.ln(), "{observed}");
    let latent = criterion(1000.0, true) - criterion(1.0, true);
    assert!((latent - observed).abs() < 0.01, "{latent} against {observed}");
}
