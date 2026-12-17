//! A level of `group(g)` that training never saw is a new draw from the groups. It is predicted as
//! the model extended by that level predicts it, and its band covers the means of new groups. A
//! model whose predictor adds no variance per row still gives its band.

use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_math::probability::normal_cdf;
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_extension::ExtendGroupRequest;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_predict::{PredictOptions, Prediction, predict_table};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

/// The value of `η` in a group without an effect.
const POPULATION: f64 = -1.0;

/// `y ~ group(g)` on groups numbered from 0, whose effects are drawn from `N(0, spread²)`.
fn fitted(family: &str, groups: usize, rows: usize, spread: f64, seed: u64) -> FittedModel {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut records = Vec::with_capacity(groups * rows);
    for group in 0..groups {
        let effect: f64 = StandardNormal.sample(&mut rng);
        let eta = POPULATION + spread * effect;
        for _ in 0..rows {
            let y = if family == "gaussian" {
                let noise: f64 = StandardNormal.sample(&mut rng);
                eta + noise
            } else {
                f64::from(rng.random::<f64>() * (1.0 + (-eta).exp()) < 1.0)
            };
            records.push(vec![y.to_string(), group.to_string()].into());
        }
    }
    saved(family, "y ~ group(g)", &["y", "g"], records)
}

fn saved(family: &str, formula: &str, names: &[&str], records: Vec<StringRecord>) -> FittedModel {
    let headers = names.iter().map(|name| name.to_string()).collect();
    let dataset = encode_recordswith_inferred_schema(headers, records).expect("encode a sample");
    let formula = formula.to_string();
    let config = FitConfig {
        family: Some(family.to_string()),
        ..FitConfig::default()
    };
    let payload = fit_formula_to_payload(formula, &dataset, &config);
    FittedModel::from_payload(payload.expect("the sample fits"))
}

/// The covariates of `rows` in training order, with a band where `level` asks for one.
fn predicted<const N: usize>(
    model: &FittedModel,
    rows: &[[f64; N]],
    level: Option<f64>,
) -> Prediction {
    let headers = model.training_headers.as_ref().expect("the saved model names its columns");
    let records = rows.iter().map(|row| row.map(|value| value.to_string()).to_vec().into());
    let rows = encode_recordswith_inferred_schema(headers[1..].to_vec(), records.collect())
        .expect("encode the new rows");
    let options = PredictOptions {
        level,
        ..PredictOptions::default()
    };
    predict_table(model, &rows, &options).expect("valid rows")
}

#[test]
fn an_unseen_group_is_predicted_as_the_model_extended_by_it() {
    // The first level is a training one, the last is unknown to both models.
    let levels = [[3.0], [500.0], [900.0]];
    for family in ["gaussian", "binomial"] {
        let model = fitted(family, 40, 15, 1.0, 7);
        let mut extended = model.clone();
        extended
            .extend_with_group(ExtendGroupRequest {
                level: Some(serde_json::json!(500.0)),
                ..ExtendGroupRequest::default()
            })
            .expect("the model takes a new level");
        let ours = predicted(&model, &levels, Some(0.9));
        let theirs = predicted(&extended, &levels, Some(0.9));
        for ((name, ours), (_, theirs)) in ours.columns.iter().zip(&theirs.columns) {
            for (level, (ours, theirs)) in levels.iter().zip(ours.iter().zip(theirs)) {
                assert!(
                    (ours - theirs).abs() <= 1e-9 * theirs.abs(),
                    "{family}, {name}, level {level:?}: {ours} against {theirs}"
                );
            }
        }
        // Asking for a band does not move the mean.
        let mean = ours.column("posterior_mean").expect("a mean");
        let alone = predicted(&model, &levels, None);
        assert_eq!(Some(mean), alone.column("posterior_mean"), "{family}");
        if family == "binomial" {
            // Below one half, the average over groups lies above the value of an average group.
            let plugin = ours.column("mean_plugin").expect("a plug-in mean");
            assert!(mean[1] > 1.05 * plugin[1], "{} {}", mean[1], plugin[1]);
        }
    }
}

/// A new group's mean is `POPULATION + N(0, spread²)`, so the coverage of a band is known exactly.
#[test]
fn the_band_of_an_unseen_group_covers_the_means_of_new_groups() {
    let (samples, spread) = (30, 0.5);
    let mut covered = 0.0;
    for seed in 0..samples {
        let model = fitted("gaussian", 20, 10, spread, seed);
        let row = predicted(&model, &[[500.0]], Some(0.95));
        let below = |edge: &str| {
            normal_cdf((row.column(edge).expect("a band has edges")[0] - POPULATION) / spread)
        };
        covered += below("posterior_mean_upper") - below("posterior_mean_lower");
    }
    let covered = covered / samples as f64;
    eprintln!("[new groups] a 95 % band covers {covered:.3} of new groups, {samples} samples");
    assert!((0.88..0.98).contains(&covered), "{covered}");
}

/// With `s(x, g, bs="re")` a new group has its own level and slope, independent at the middle of
/// `x`, so its mean at `x` is `2x + N(0, 0.5² + (x - 0.5)²)`.
#[test]
fn the_band_of_an_unseen_group_contains_its_slope() {
    let (samples, points) = (20, [0.1, 0.5, 1.5]);
    let mut covered = [0.0; 3];
    for seed in 0..samples {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut draw = |spread: f64| {
            let z: f64 = StandardNormal.sample(&mut rng);
            spread * z
        };
        let mut records = Vec::new();
        for group in 0..40 {
            let (level, slope) = (draw(0.5), draw(1.0));
            for row in 0..15 {
                let x = f64::from(row) / 14.0;
                let y = 2.0 * x + level + slope * (x - 0.5) + draw(0.3);
                records.push(vec![y.to_string(), x.to_string(), format!("g{group}")].into());
            }
        }
        let model = saved("gaussian", "y ~ x + s(x, g, bs=\"re\")", &["y", "x", "g"], records);
        let row = predicted(&model, &points.map(|x| [x, 500.0]), Some(0.95));
        let edge = |name: &str| row.column(name).expect("a band has edges").to_vec();
        let (lower, upper) = (edge("posterior_mean_lower"), edge("posterior_mean_upper"));
        for (index, x) in points.into_iter().enumerate() {
            let spread = f64::hypot(0.5, x - 0.5);
            let below = |edge: f64| normal_cdf((edge - 2.0 * x) / spread);
            covered[index] += (below(upper[index]) - below(lower[index])) / samples as f64;
        }
    }
    eprintln!("[new groups] with slopes a 95 % band covers {covered:.3?} at x = {points:?}");
    assert!(covered.iter().all(|share| (0.88..0.98).contains(share)), "{covered:?}");
}

/// The law of a fit under inequality constraints takes no further variance, wherever its rows lie.
#[test]
fn a_constrained_fit_with_a_measure_jet_term_gives_its_band() {
    let mut rng = StdRng::seed_from_u64(11);
    let mut records = Vec::new();
    for row in 0..160 {
        let x = f64::from(row) / 159.0;
        let z: f64 = rng.random();
        let noise: f64 = StandardNormal.sample(&mut rng);
        let y = (6.0 * x).sin() + 2.0 * z + 0.3 * noise;
        records.push(vec![y.to_string(), x.to_string(), z.to_string()].into());
    }
    let formula = "y ~ mjs(x, centers=12) + s(z, shape=monotone_increasing)";
    let model = saved("gaussian", formula, &["y", "x", "z"], records);
    let geometry = model.fit_result.as_ref().and_then(|fit| fit.geometry.as_ref());
    assert!(geometry.is_some_and(|geometry| geometry.constrained_posterior.is_some()));
    // The last row lies far outside the data.
    let points = [[0.2, 0.5], [0.8, 0.1], [3.0, 0.5]];
    let row = predicted(&model, &points, Some(0.95));
    let edge = |name: &str| row.column(name).expect("a band has edges").to_vec();
    let (lower, upper) = (edge("posterior_mean_lower"), edge("posterior_mean_upper"));
    for (lower, upper) in lower.iter().zip(&upper) {
        assert!(lower < upper && (upper - lower).is_finite(), "{lower} {upper}");
    }
}
