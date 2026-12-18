//! Survival with a location and a spread: `h(T) = μ(x) + σ(x) ε`, with a rising transformation `h`
//! of time that the data choose. The times here are lognormal, so `h` is the logarithm up to a
//! line. The model leaves that line open, and what it predicts does not depend on it.

use super::predict_at_training_rows;
use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_math::probability::{normal_cdf, standard_normal_quantile};
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model::{FittedModel, FittedModelPayload};
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_test_support::rng::TestRng;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

struct Lognormal {
    rows: usize,
    seed: u64,
    location: fn(f64) -> f64,
    log_spread: fn(f64) -> f64,
    /// The end of follow-up for a uniform draw.
    end: fn(f64) -> f64,
}

/// The spread of the logarithm runs over a factor of 11, and the steps of the solve with it. Along
/// the range of `x` both functions have one cycle, which eight functions resolve.
const WIDE: Lognormal = Lognormal {
    rows: 180,
    seed: 7,
    location: |x| (FRAC_PI_2 * x).sin(),
    log_spread: |x| 1.2 * (FRAC_PI_2 * x).cos(),
    end: |draw| (0.4 + 3.6 * draw).exp(),
};

const NARROW: Lognormal = Lognormal {
    rows: 400,
    seed: 2718,
    location: |x| 1.0 + 0.3 * (PI * x).sin(),
    log_spread: |x| -0.7 + 0.3 * x,
    end: |draw| -8.0 * draw.ln(),
};

impl Lognormal {
    /// The time that lies `z` spreads above the location at `x`.
    fn time(&self, x: f64, z: f64) -> f64 {
        ((self.location)(x) + (self.log_spread)(x).exp() * z).exp()
    }

    /// `[time, event, x]` of each row.
    fn rows(&self) -> Vec<[f64; 3]> {
        let mut rng = TestRng::new(self.seed);
        (0..self.rows)
            .map(|_| {
                let x = 4.0 * rng.unit() - 2.0;
                let (time, end) = (self.time(x, rng.normal()), (self.end)(rng.unit()));
                [time.min(end), f64::from(time <= end), x]
            })
            .collect()
    }
}

fn table(rows: &[[f64; 3]]) -> EncodedDataset {
    let records =
        rows.iter().map(|row| StringRecord::from(row.map(|value| value.to_string()).to_vec()));
    let names = ["time", "event", "x"].map(str::to_string).to_vec();
    encode_recordswith_inferred_schema(names, records.collect()).expect("a table")
}

fn fit(rows: &[[f64; 3]], location: &str, spread: &str) -> FittedModelPayload {
    let config = FitConfig {
        survival_likelihood: Some("location-scale".to_string()),
        survival_distribution: "gaussian".to_string(),
        noise_formula: Some(spread.to_string()),
        ..FitConfig::default()
    };
    fit_formula_to_payload(format!("Surv(time, event) ~ {location}"), &table(rows), &config)
        .unwrap_or_else(|error| panic!("{location}, spread {spread}: {error}"))
}

/// At the time that lies `z` spreads above the location, the index `−Φ⁻¹(S)` of the model is `z`.
/// The intercept once stood at zero, which moved all of them (the level). With all else known, a
/// level has a standard error of about one over the root of the number of events.
#[test]
fn a_location_and_a_spread_that_move_are_recovered_1569() {
    super::install();
    for (law, smooth) in [(WIDE, "s(x, k=8)"), (NARROW, "s(x)")] {
        let rows = law.rows();
        let events = rows.iter().map(|row| row[1]).sum::<f64>();
        let model = FittedModel::from_payload(fit(&rows, smooth, smooth));
        let places: Vec<[f64; 2]> = (0..20)
            .flat_map(|i| [-1.0, 0.0, 1.0].map(|z| [-1.9 + 0.2 * f64::from(i), z]))
            .collect();
        let there: Vec<[f64; 3]> = places.iter().map(|&[x, z]| [law.time(x, z), 1.0, x]).collect();
        let survival = predict_at_training_rows(&model, &table(&there)).survival;
        let off = |place: usize| {
            let share = survival[[place, 0]];
            -standard_normal_quantile(share).expect("a share of survivors") - places[place][1]
        };
        // Every second of three places is at the location itself.
        let level = (0..20).map(|i| off(3 * i + 1)).sum::<f64>() / 20.0;
        let size = ((0..60).map(|place| off(place).powi(2)).sum::<f64>() / 60.0).sqrt();
        let what = format!("{} rows with {events} events", law.rows);
        eprintln!("{what}: the level is off by {level:.3}, a place by {size:.3}");
        assert!(level.abs() <= 4.0 / events.sqrt(), "{what}: the level is off by {level}");
        assert!(size <= 0.35, "{what}: a place is off by {size} spreads");
    }
}

/// The model has every lognormal without a covariate in it, and no penalty charges for one, so its
/// mode cannot be less likely. With the intercept at zero it was, by 63 and by 127.
#[test]
fn a_fit_is_at_least_as_likely_as_every_lognormal_without_a_covariate() {
    super::install();
    let rows = WIDE.rows();
    let log_likelihood = |location: f64, log_spread: f64| -> f64 {
        let of_row = |&[time, event, _]: &[f64; 3]| {
            let z = (time.ln() - location) / log_spread.exp();
            if event == 1.0 {
                -0.5 * (z * z + TAU.ln()) - log_spread - time.ln()
            } else {
                normal_cdf(-z).ln()
            }
        };
        rows.iter().map(of_row).sum()
    };
    let steps = || (-40..=40).map(|step| 0.05 * f64::from(step));
    let best = steps()
        .flat_map(|location| steps().map(move |log_spread| (location, log_spread)))
        .map(|(location, log_spread)| log_likelihood(location, log_spread))
        .fold(f64::NEG_INFINITY, f64::max);
    for location in ["s(x, k=6)", "1"] {
        let fit = fit(&rows, location, "s(x, k=4)").fit_result.expect("a fit");
        let mode = fit.log_likelihood_at_mode();
        eprintln!("location {location}: {mode:.3}, and {best:.3} without a covariate");
        assert!(mode >= best, "location {location}: {mode} is below {best}");
    }
}
