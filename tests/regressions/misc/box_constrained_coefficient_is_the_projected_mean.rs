//! A coefficient that `linear(x, min, max)` holds in a box has the law of the fit without
//! the box, moved to the nearest point of the box. For one coefficient that is a clamped
//! normal, whose moments have a closed form. The reported coefficient is its mean (#2705),
//! on the scale of the covariate as given (#791). Posterior draws stay in the box and
//! follow the same law (#1507), and what the box takes out of the fit is not counted as
//! noise.

use csv::StringRecord;
use gam::data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam::hmc::NutsConfig;
use gam::inference::model::FittedModel;
use gam::inference::model_payload_builders::fit_formula_to_payload;
use gam::sample::sample_saved_model;
use gam::{FitConfig, init_parallelism};
use gam_math::probability::{normal_cdf, normal_pdf};

fn fitted(formula: &str, data: &EncodedDataset) -> FittedModel {
    let payload = fit_formula_to_payload(formula.to_string(), data, &FitConfig::default())
        .expect("a certified fit");
    FittedModel::from_payload(payload)
}

/// Mean and variance of a standard normal clamped to `[low, high]`.
fn clamped(low: f64, high: f64) -> (f64, f64) {
    let (below, above) = (normal_cdf(low), normal_cdf(-high));
    let (at_low, at_high) = (normal_pdf(low), normal_pdf(high));
    let mean = low * below + high * above + at_low - at_high;
    let second = low * low * below + high * high * above + (1.0 - below - above)
        + low * at_low
        - high * at_high;
    (mean, second - mean * mean)
}

#[test]
fn a_boxed_coefficient_has_the_clamped_law_of_the_free_fit() {
    init_parallelism();
    // An even grid over [-1, 1], so the intercept does not move with the slope.
    let rows: Vec<[f64; 2]> = (0..41)
        .map(|i| {
            let x = -1.0 + i as f64 / 20.0;
            [x, 2.0 + 5.0 * x + 0.3 * (1.7 * i as f64).sin()]
        })
        .collect();
    let records = rows
        .iter()
        .map(|row| StringRecord::from(row.map(|value| format!("{value:.17e}")).to_vec()))
        .collect();
    let headers = ["x", "y"].map(str::to_string).to_vec();
    let data = encode_recordswith_inferred_schema(headers, records).expect("encode the fixture");
    let squares: f64 = rows.iter().map(|[x, _]| x * x).sum();

    let free = fitted("y ~ linear(x, double_penalty=false)", &data);
    let free = free.unified().expect("a standard fit");
    let center = free.beta[1];
    let sd = free.beta_covariance().expect("a covariance")[[1, 1]].sqrt();
    // The box in standard deviations from the free slope; 40 is out of reach.
    for (low, high) in
        [(-2.0, 40.0), (-0.5, 1.0), (1.0, 40.0), (0.5, 0.8), (3.0, 40.0), (-40.0, -9.0)]
    {
        let (min, max) = (center + low * sd, center + high * sd);
        let model = fitted(
            &format!("y ~ linear(x, min={min}, max={max}, double_penalty=false)"),
            &data,
        );
        let fit = model.unified().expect("a standard fit");
        let (mean, variance) = clamped(low, high);
        let reported = (fit.beta[1] - center) / sd;
        assert!((reported - mean).abs() < 5e-3, "[{low}, {high}]: mean {reported}, not {mean}");
        let spread = fit.beta_covariance().expect("a covariance")[[1, 1]] / (sd * sd);
        assert!((spread - variance).abs() < 1e-2, "[{low}, {high}]: {spread}, not {variance}");
        assert!(
            (fit.standard_deviation / free.standard_deviation - 1.0).abs() < 1e-9,
            "[{low}, {high}]: residual sd {} against {} without the box",
            fit.standard_deviation,
            free.standard_deviation
        );
        let deviance = free.deviance + (fit.beta[1] - center).powi(2) * squares;
        assert!(
            (fit.deviance / deviance - 1.0).abs() < 1e-9,
            "[{low}, {high}]: deviance {}, and {deviance} at the reported slope",
            fit.deviance
        );

        let config = NutsConfig { n_samples: 2000, seed: 1507, ..NutsConfig::for_dimension(2) };
        let draws = sample_saved_model(
            &model,
            data.values.view(),
            &data.column_map(),
            model.training_headers.as_ref(),
            &config,
        )
        .expect("posterior draws")
        .samples
        .column(1)
        .mapv(|slope| (slope - center) / sd);
        let count = draws.len() as f64;
        assert!(
            draws.iter().all(|&draw| draw > low - 1e-6 && draw < high + 1e-6),
            "[{low}, {high}]: a draw left the box"
        );
        let drawn = draws.sum() / count;
        assert!(
            (drawn - mean).abs() < 5e-3 + 5.0 * (variance / count).sqrt(),
            "[{low}, {high}]: the draws average {drawn}, not {mean}"
        );
        let on_bound = draws.iter().filter(|&&draw| draw < low + 1e-6).count() as f64 / count;
        assert!(
            (on_bound - normal_cdf(low)).abs() < 2.5 / count.sqrt(),
            "[{low}, {high}]: a share {on_bound} of the draws sits on the lower bound"
        );
    }
}
