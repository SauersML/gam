//! A level of `group(g)` that training never saw is a new draw from the groups. It is predicted as
//! the model extended by that level predicts it, and its band covers the means of new groups.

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
    let headers = ["y", "g"].map(String::from).to_vec();
    let dataset = encode_recordswith_inferred_schema(headers, records).expect("encode a sample");
    let formula = "y ~ group(g)".to_string();
    let config = FitConfig {
        family: Some(family.to_string()),
        ..FitConfig::default()
    };
    let payload = fit_formula_to_payload(formula, &dataset, &config);
    FittedModel::from_payload(payload.expect("a random intercept fits"))
}

/// One row for each of `levels`, with a band where `level` asks for one.
fn predicted(model: &FittedModel, levels: &[f64], level: Option<f64>) -> Prediction {
    let records = levels.iter().map(|group| vec![group.to_string()].into()).collect();
    let rows = encode_recordswith_inferred_schema(vec!["g".to_string()], records)
        .expect("encode the new rows");
    let options = PredictOptions {
        level,
        ..PredictOptions::default()
    };
    predict_table(model, &rows, &options).expect("an unseen group is a valid row")
}

#[test]
fn an_unseen_group_is_predicted_as_the_model_extended_by_it() {
    // The first level is a training one, the last is unknown to both models.
    let levels = [3.0, 500.0, 900.0];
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
                    "{family}, {name}, level {level}: {ours} against {theirs}"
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
        let row = predicted(&model, &[500.0], Some(0.95));
        let below = |edge: &str| {
            normal_cdf((row.column(edge).expect("a band has edges")[0] - POPULATION) / spread)
        };
        covered += below("posterior_mean_upper") - below("posterior_mean_lower");
    }
    let covered = covered / samples as f64;
    eprintln!("[new groups] a 95 % band covers {covered:.3} of new groups, {samples} samples");
    assert!((0.88..0.98).contains(&covered), "{covered}");
}
