//! Under a canonical link the averaged predictions of the training rows add up to the events that were
//! seen, as the plug-in ones do. Averaged over a normal at the mode of a skewed posterior they
//! came to half as many again with five events, and to 1e37 with one. A probability has a mean however
//! little is known about it. Under a log link a row whose predictor is hardly known is refused alone.

use faer::Side;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_linalg::matrix::DesignMatrix;
use gam_math::special::{logistic, softplus};
use gam_models::fit_orchestration::{FitConfig, FitResult, StandardFitResult, fit_from_formula};
use gam_inference::predict::{
    BandRequest, InferenceCovarianceMode, PosteriorPrediction, RowTerms, predict_gam_posterior,
};
use gam_problem::{EstimationError, InverseLink, StandardLink};
use gam_solve::estimate::reml::JeffreysHalfLogDet;
use gam_solve::model_types::PosteriorCenter;
use gam_test_support::rng::TestRng;
use ndarray::{Array1, Array2, Axis, s};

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
    fitted_as("y ~ s(x)", family, rows, events)
}

fn fitted_as(
    formula: &str,
    family: &str,
    rows: usize,
    events: &[usize],
) -> Result<StandardFitResult, String> {
    let config = FitConfig {
        family: Some(family.to_string()),
        ..FitConfig::default()
    };
    match fit_from_formula(formula, &data(rows, events), &config) {
        Ok(FitResult::Standard(fit)) => Ok(fit),
        Ok(_) => panic!("`{formula}` is a standard fit"),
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
        observation: true,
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
/// the curvature that is averaged under that covariance itself. Five events crowded at one end leave
/// the slope uncertain, and the two differ. Spread evenly, the events leave a flat line, and they agree.
#[test]
fn the_covariance_is_the_inverse_of_its_own_averaged_curvature() {
    let model = fitted("binomial", 300, &[2, 5, 9, 14, 20]).expect("a fit");
    let fit = &model.fit;
    let at_mode = fit.beta_covariance().expect("a covariance");
    let root = fit.posterior_root(InferenceCovarianceMode::Conditional).expect("another covariance");
    assert!(fit.posterior_root(InferenceCovarianceMode::SmoothingCorrected).is_some());
    let covariance = root.dot(&root.t());
    let shift = fit.posterior_shift(InferenceCovarianceMode::Conditional);
    let shift = shift.expect("a centre").expect("beside the mode");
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
fn a_fit_of_one_or_two_events_adds_up() {
    let mut unfitted = 0;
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
            let found = predicted(&model).expect("a posterior mean");
            let share = found.mean.sum() / events.len() as f64;
            assert!((share - 1.0).abs() < 1e-2, "{family}, {rows} rows, {events:?}: {share}");
        }
    }
    assert!(unfitted < 4, "no Poisson fit is left");
}

/// One row far outside the data has a predictor of standard deviation 3 or 40. It has a mean and its
/// bands, but for a rate at 40: the variance of that is past the range of `f64`. Every other row keeps
/// its own.
#[test]
fn a_row_that_is_hardly_known_does_not_touch_the_others() {
    let families = ["binomial", "binomial(cloglog)", "binomial(loglog)", "poisson"];
    for (family, width) in families.into_iter().flat_map(|family| [(family, 3.0), (family, 40.0)]) {
        let model = fitted(family, 300, &[40, 130, 170, 220, 285]).expect("a fit");
        let known = predicted(&model).expect("every row has a mean");
        assert!(known.mean.iter().all(|mean| mean.is_finite()), "{family}");
        let known_band = known.credible.expect("its band");
        let (far, spread) = (7, known_band.eta_standard_error[7]);
        let mut design = model.design.design.to_dense();
        design.row_mut(far).mapv_inplace(|value| value * width / spread);
        let found = predicted_at(&model, design.into()).expect("the other rows have a mean");
        let band = found.credible.expect("its band");
        let fresh = found.observation.expect("the band of a new response");
        assert!((band.eta_standard_error[far] / width - 1.0).abs() < 1e-8, "{family}");
        assert!(found.mean_plugin[far].is_finite(), "{family}");
        let (rate, bands) = (family == "poisson", [&band.standard_error, &band.lower, &band.upper]);
        for values in [&found.mean, &fresh.lower, &fresh.upper].into_iter().chain(bands) {
            let value = values[far];
            let known = (0.0..=if rate { f64::MAX } else { 1.0 }).contains(&value);
            let wanted = if rate && width == 40.0 { value.is_nan() } else { known };
            assert!(wanted, "{family} at {width}: {value}");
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

/// The mean of every row of a yes/no fit with the Jeffreys prior, by weighted draws from a wide law
/// about the normal the fit found, and how many draws the weights are worth.
fn averaged_by_draws(model: &StandardFitResult, y: &Array1<f64>) -> (Array1<f64>, f64) {
    const DRAWS: usize = 40_000;
    const FREEDOM: usize = 6;
    let (fit, x) = (&model.fit, model.design.design.to_dense());
    let link = InverseLink::Standard(StandardLink::Logit);
    let prior = JeffreysHalfLogDet::new(&link, &x, None).expect("the prior");
    let mut penalty = Array2::<f64>::zeros((x.ncols(), x.ncols()));
    for (block, &strength) in model.design.penalties.iter().zip(&fit.lambdas) {
        let columns = block.col_range.clone();
        penalty.slice_mut(s![columns.clone(), columns]).scaled_add(strength, &block.local);
    }
    let conditional = InferenceCovarianceMode::Conditional;
    let root = fit.posterior_root(conditional).expect("another covariance than the mode's");
    let center = &fit.beta + fit.posterior_shift(conditional).expect("a centre").expect("beside the mode");
    let mut rng = TestRng::new(4656);
    let mut draws = Vec::with_capacity(DRAWS);
    for _ in 0..DRAWS {
        let mut normal = Array1::from_shape_fn(root.ncols(), |_| rng.normal());
        let chi: f64 = (0..FREEDOM).map(|_| rng.normal().powi(2)).sum();
        normal *= (FREEDOM as f64 / chi).sqrt();
        let beta = &center + &root.dot(&normal);
        let eta = x.dot(&beta);
        let likelihood = eta.iter().zip(y).map(|(eta, y)| y * eta - softplus(*eta)).sum::<f64>();
        let target =
            likelihood + prior.at(&eta).expect("its density") - 0.5 * beta.dot(&penalty.dot(&beta));
        let power = 0.5 * (FREEDOM + root.ncols()) as f64;
        let drawn = -power * (normal.dot(&normal) / FREEDOM as f64).ln_1p();
        draws.push((target - drawn, eta.mapv(logistic)));
    }
    let highest = draws.iter().fold(f64::NEG_INFINITY, |highest, draw| highest.max(draw.0));
    let (mut mean, mut mass, mut squares) = (Array1::<f64>::zeros(y.len()), 0.0, 0.0);
    for (log_weight, means) in &draws {
        let weight = (log_weight - highest).exp();
        mean.scaled_add(weight, means);
        mass += weight;
        squares += weight * weight;
    }
    (mean / mass, mass * mass / squares)
}

/// Events that a straight line separates leave a fit to its Jeffreys prior. Averaged over the normal at
/// the mode, 12 events came to 17.8 (#4656).
#[test]
fn a_separated_fit_averages_over_its_own_posterior() {
    for (formula, rows, count) in [("y ~ x", 40, 4), ("y ~ s(x)", 300, 12), ("y ~ s(x)", 100, 30)] {
        let events: Vec<usize> = (rows - count..rows).collect();
        let model = fitted_as(formula, "binomial", rows, &events).expect("a fit");
        assert!(model.fit.artifacts.firth_bias_reduction, "{formula}: the fit has no Jeffreys prior");
        let y = Array1::from_shape_fn(rows, |row| f64::from(events.contains(&row)));
        let found = predicted(&model).expect("a mean");
        let (exact, worth) = averaged_by_draws(&model, &y);
        let error = (&found.mean - &exact).fold(0.0_f64, |most, error| most.max(error.abs()));
        eprintln!(
            "[separated] {formula}, {count} of {rows}: exact {:.3}, averaged {:.3}, plug-in {:.3}, \
             largest error {error:.4}, {worth:.0} draws",
            exact.sum(),
            found.mean.sum(),
            found.mean_plugin.sum()
        );
        assert!(worth > 4_000.0, "{formula}: the draws are worth {worth}");
        let off = (found.mean.sum() - exact.sum()).abs() / count as f64;
        assert!(off < 0.05 && error < 0.03, "{formula}: off by {off} an event and {error} in a row");
    }
}

#[test]
fn a_posterior_without_a_centre_refuses_every_average() {
    let mut model = fitted("binomial", 300, &[40, 130, 170, 220, 285]).expect("a fit");
    model.fit.artifacts.posterior_center = PosteriorCenter::NotFound("too few events".to_string());
    let error = predicted(&model).expect_err("no centre");
    assert!(error.to_string().contains("too few events"), "{error}");
    // The coefficients of a term's curve, of a difference and of the report.
    let mean = model.fit.posterior_mean(model.fit.published_covariance_mode());
    let error = mean.expect_err("no centre");
    assert!(error.to_string().contains("too few events"), "{error}");
}
