//! Events that a smooth can separate from all other rows have no best smoothing parameter: the
//! likelihood grows until every row is certain. A band that takes the parameter as known has no width
//! then. The default band averages over it, and says that a few events leave the curve open.

use gam_data::encode_recordswith_inferred_schema;
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use gam_inference::predict::{BandRequest, InferenceCovarianceMode, RowTerms, predict_gam_posterior};
use ndarray::Array1;

/// The widths of the default 95 % band of `y ~ s(x)` at evenly spaced rows.
fn widths(rows: usize, is_event: impl Fn(usize) -> bool) -> Array1<f64> {
    let records = (0..rows)
        .map(|row| {
            let x = (row as f64 + 0.5) / rows as f64;
            vec![u8::from(is_event(row)).to_string(), x.to_string()].into()
        })
        .collect();
    let data = encode_recordswith_inferred_schema(["y", "x"].map(String::from).to_vec(), records)
        .expect("encode a simulated dataset");
    let config = FitConfig { family: Some("binomial".to_string()), ..FitConfig::default() };
    let Ok(FitResult::Standard(model)) = fit_from_formula("y ~ s(x)", &data, &config) else {
        panic!("a binomial smooth is a standard fit");
    };
    let request = BandRequest {
        level: 0.95,
        covariance: InferenceCovarianceMode::SmoothingCorrected,
        observation: false,
    };
    let family = model.fit.likelihood_family.clone().expect("the fit names its family");
    let (design, offset) = (model.design.design.clone(), Array1::zeros(rows));
    let terms = RowTerms::default();
    let predicted =
        predict_gam_posterior(design, offset.view(), &family, &model.fit, Some(&request), terms)
            .expect("a prediction");
    let band = predicted.credible.expect("a band");
    &band.upper - &band.lower
}

#[test]
fn separated_events_leave_the_curve_open() {
    let tables = [
        ("one event in 50 rows", widths(50, |row| row == 25)),
        ("20 events in one block", widths(300, |row| (140..160).contains(&row))),
        ("events at both ends", widths(300, |row| !(8..292).contains(&row))),
    ];
    for (name, widths) in tables {
        let narrowest = widths.fold(f64::INFINITY, |least, &width| least.min(width));
        assert!(narrowest > 0.5, "{name}: the default band is only {narrowest} wide somewhere");
    }
}
