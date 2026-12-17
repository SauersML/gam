//! Under a canonical link the averaged predictions of the training rows add up to the events that were
//! seen, as the plug-in ones do. Averaged over a normal at the mode of a skewed posterior they
//! came to half as many again with five events, and to 1e37 with one. A probability has a mean however
//! little is known about it. Under a log link a row whose predictor is hardly known is refused alone;
//! a fit in which every row is like that is refused, and the refusal names the events.

use faer::Side;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_linalg::matrix::DesignMatrix;
use gam_models::fit_orchestration::{FitConfig, FitResult, StandardFitResult, fit_from_formula};
use gam_predict::{
    BandRequest, InferenceCovarianceMode, PosteriorPrediction, RowTerms, predict_gam_posterior,
};
use gam_problem::EstimationError;
use gam_solve::model_types::PosteriorCenter;
use ndarray::{Array1, Array2, Axis};

/// Evenly spaced rows with a response of one at `events` and zero elsewhere.
fn data(rows: usize, events: &[usize]) -> EncodedDataset {
    let records = (0..rows)
        .map(|row| {
            let x = (row as f64 + 0.5) / rows as f64;
            let y = if events.contains(&row) { "1" } else { "0" };
            vec![y.to_string(), x.to_string()].into()
        })
        .collect();
    encode_recordswith_inferred_schema(["y", "x"].map(String::from).to_vec(), records)
        .expect("encode a simulated dataset")
}

/// A smooth, or why the fit itself was refused.
fn fitted(family: &str, rows: usize, events: &[usize]) -> Result<StandardFitResult, String> {
    let config = FitConfig {
        family: Some(family.to_string()),
        ..FitConfig::default()
    };
    match fit_from_formula("y ~ s(x)", &data(rows, events), &config) {
        Ok(FitResult::Standard(fit)) => Ok(fit),
        Ok(_) => panic!("a {family} smooth is a standard fit"),
        Err(error) => Err(format!("{family}, {rows} rows, events at {events:?}: {error}")),
    }
}

fn predicted(model: &StandardFitResult) -> Result<PosteriorPrediction, EstimationError> {
    predicted_at(model, model.design.design.clone())
}

fn predicted_at(
    model: &StandardFitResult,
    design: DesignMatrix,
) -> Result<PosteriorPrediction, EstimationError> {
    let offset = Array1::zeros(design.nrows());
    let family = model.fit.likelihood_family.clone().expect("the fit names its family");
    let request = BandRequest {
        level: 0.95,
        covariance: InferenceCovarianceMode::Conditional,
        observation: false,
    };
    let terms = RowTerms::default();
    predict_gam_posterior(design, offset.view(), &family, &model.fit, Some(&request), terms)
}

#[test]
fn averaged_predictions_add_up_to_the_events() {
    let events = [40, 130, 170, 220, 285];
    for family in ["binomial", "poisson"] {
        let model = fitted(family, 300, &events).expect("a fit");
        let found = predicted(&model).expect("five events have a posterior mean");
        assert!((found.mean_plugin.sum() / 5.0 - 1.0).abs() < 1e-6, "{}", found.mean_plugin.sum());
        assert!((found.mean.sum() / 5.0 - 1.0).abs() < 2e-3, "{family}: {}", found.mean.sum());
        // The band has the centre of the average, below the mode's.
        let band = found.credible.expect("its band");
        let center = 0.5 * (&band.eta_lower + &band.eta_upper);
        assert!((&center - &found.eta).sum() < 0.0, "{family}");
    }
}

/// The published covariance has the curvature at the mode. A prediction averages over the inverse of
/// the curvature that is averaged under that covariance itself, and five events make the two differ.
#[test]
fn the_covariance_is_the_inverse_of_its_own_averaged_curvature() {
    let model = fitted("binomial", 300, &[40, 130, 170, 220, 285]).expect("a fit");
    let fit = &model.fit;
    let at_mode = fit.beta_covariance().expect("a covariance");
    let covariance = at_mode + fit.covariance_change().expect("another covariance");
    let shift = fit.posterior_shift().expect("a centre").expect("beside the mode");
    let x = model.design.design.to_dense();
    let spreads = |covariance: &Array2<f64>| (&x.dot(covariance) * &x).sum_axis(Axis(1)).mapv(f64::sqrt);
    let (spread, mode) = (spreads(&covariance), x.dot(&fit.beta));
    let centre = &mode + &x.dot(shift);
    let bend = |eta: f64| 1.0 / ((1.0 + eta.exp()) * (1.0 + (-eta).exp()));
    let more: Array1<f64> = (0..300)
        .map(|row| {
            let (mut sum, mut mass) = (0.0, 0.0);
            for node in -80..=80 {
                let z = f64::from(node) / 10.0;
                let weight = (-0.5 * z * z).exp();
                sum += weight * bend(centre[row] + z * spread[row]);
                mass += weight;
            }
            sum / mass - bend(mode[row])
        })
        .collect();
    let invert = |matrix: &Array2<f64>| {
        let factor = matrix.cholesky(Side::Lower).expect("a positive definite matrix");
        factor.solve_mat(&Array2::eye(matrix.nrows()))
    };
    let curvature = invert(at_mode) + x.t().dot(&(&x * &more.insert_axis(Axis(1))));
    let wanted = spreads(&invert(&curvature));
    let found = predicted(&model).expect("a mean").credible.expect("its band").eta_standard_error;
    let published = spreads(at_mode);
    let mut moved = 0.0_f64;
    for row in 0..300 {
        assert!((spread[row] / wanted[row] - 1.0).abs() < 5e-3, "{} {}", spread[row], wanted[row]);
        assert!((found[row] / spread[row] - 1.0).abs() < 1e-8, "{} {}", found[row], spread[row]);
        moved = moved.max((spread[row] / published[row] - 1.0).abs());
    }
    assert!(moved > 0.02, "the spreads moved by {moved} at most");
}

#[test]
fn a_fit_of_one_or_two_events_adds_up_or_is_refused() {
    let (mut refused, mut unfitted) = (0, 0);
    for family in ["binomial", "poisson"] {
        for (rows, events) in [(50, vec![25]), (50, vec![10, 30]), (100, vec![48]), (200, vec![90, 140])] {
            let model = match fitted(family, rows, &events) {
                Ok(model) => model,
                // The search for the smoothing parameter can refuse its own optimum on a Poisson
                // response, whatever a prediction would then do.
                Err(reason) if family == "poisson" => {
                    eprintln!("[rare events] no fit: {reason}");
                    unfitted += 1;
                    continue;
                }
                Err(reason) => panic!("{reason}"),
            };
            let count = events.len();
            match predicted(&model) {
                Ok(found) => {
                    // The centre of a rate is also sought along rows too wide for a mean of their own,
                    // up to a limit. A wider one enters by its score at the coefficients.
                    let shift = model.fit.posterior_shift().expect("a centre").expect("a mode");
                    let center = &found.eta + &model.design.design.dot(shift);
                    let spread = &found.credible.as_ref().expect("its band").eta_standard_error;
                    let entered = |row: usize| match (found.mean[row], spread[row]) {
                        (mean, _) if mean.is_finite() => mean,
                        (_, wide) if wide > PosteriorCenter::WIDEST => found.mean_plugin[row],
                        (_, wide) => (center[row] + 0.5 * wide * wide).exp(),
                    };
                    let total: f64 = (0..rows).map(entered).sum();
                    let share = total / count as f64;
                    assert!((share - 1.0).abs() < 1e-2, "{family}, {rows} rows, {count}: {share}");
                }
                Err(error) => {
                    let noun = if count == 1 { "event" } else { "events" };
                    let evidence = format!("{count} {noun} in {rows} rows");
                    assert!(error.to_string().contains(&evidence), "{error}");
                    refused += 1;
                }
            }
        }
    }
    eprintln!("[rare events] of 8, {unfitted} not fitted and {refused} without a posterior mean");
    assert!(unfitted < 4, "no Poisson fit is left");
}

/// One row far outside the data has a predictor of standard deviation 3 or 40. Its probability has a
/// mean and a band; its rate has neither, and every other row keeps its own.
#[test]
fn a_row_that_is_hardly_known_does_not_touch_the_others() {
    for (family, width) in [("binomial", 3.0), ("binomial", 40.0), ("poisson", 3.0), ("poisson", 40.0)] {
        let model = fitted(family, 300, &[40, 130, 170, 220, 285]).expect("a fit");
        let known = predicted(&model).expect("every row has a mean");
        assert!(known.mean.iter().all(|mean| mean.is_finite()), "{family}");
        let known_band = known.credible.expect("its band");
        let (far, spread) = (7, known_band.eta_standard_error[7]);
        let mut design = model.design.design.to_dense();
        design.row_mut(far).mapv_inplace(|value| value * width / spread);
        let found = predicted_at(&model, design.into()).expect("the other rows have a mean");
        let band = found.credible.expect("its band");
        assert!((band.eta_standard_error[far] / width - 1.0).abs() < 1e-8, "{family}");
        assert!(found.mean_plugin[far].is_finite(), "{family}");
        for values in [&found.mean, &band.standard_error, &band.lower, &band.upper] {
            let value = values[far];
            let known = (0.0..=1.0).contains(&value);
            assert!(if family == "binomial" { known } else { value.is_nan() }, "{family}: {value}");
        }
        for (values, wanted) in [
            (&found.mean, &known.mean),
            (&band.eta_standard_error, &known_band.eta_standard_error),
            (&band.lower, &known_band.lower),
            (&band.upper, &known_band.upper),
        ] {
            for row in (0..300).filter(|&row| row != far) {
                let error = (values[row] - wanted[row]).abs();
                assert!(error <= 1e-9 * wanted[row].abs(), "{family}, row {row}: {error:e}");
            }
        }
    }
}

#[test]
fn a_posterior_without_a_centre_refuses_every_average() {
    let mut model = fitted("binomial", 300, &[40, 130, 170, 220, 285]).expect("a fit");
    model.fit.artifacts.posterior_center = PosteriorCenter::NotFound("too few events".to_string());
    let error = predicted(&model).expect_err("no centre");
    assert!(error.to_string().contains("too few events"), "{error}");
}
