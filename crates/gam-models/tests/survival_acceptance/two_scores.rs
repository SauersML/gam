//! Survival with two scores. The index of a row is `α + rᵀz`, and `α` reads the law of `rᵀz` at
//! the row's covariates, so that the average over the scores is the marginal survival. The scores
//! here are normal, and their correlation runs from `−0.8` to `0.8` with a covariate `x`: the
//! variance of `rᵀz` moves with `x`, and one covariance for all rows is wrong nearly everywhere.

use super::{install, predict_at_training_rows};
use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_math::probability::normal_cdf;
use gam_models::bms::{LatentLawConsumed, MovingLawArm};
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use gam_models::inference::model::{FittedModel, FittedModelPayload};
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_models::survival::lognormal_kernel::{FrailtyScale, FrailtySpec};
use gam_models::survival::marginal_slope::SurvivalMarginalSlopeFitResult;
use gam_test_support::calibration::standard_normal_quantile as normal_quantile;
use gam_test_support::rng::TestRng;
use ndarray::{Array1, Array2};

const N: usize = 3_000;
/// Where a saved model is held against its own law, the number of rows means nothing.
const FEW: usize = 600;
const SLOPES: [f64; 2] = [1.1, 0.9];

/// The root of `rises`, a function that goes up.
fn root(rises: impl Fn(f64) -> f64) -> f64 {
    let (mut low, mut high) = (-40.0, 40.0);
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if rises(middle) < 0.0 { low = middle } else { high = middle }
    }
    0.5 * (low + high)
}

/// The average of `Φ(−(α + bᵀz))` over the scores at `x`. The second score's own part is normal and
/// taken in closed form. The first's is averaged by the trapezoid rule over the normal draw that
/// `plant` maps, with a node at zero, where the maps here bend.
fn marginal_survival(alpha: f64, x: f64, plant: fn(f64) -> f64) -> f64 {
    let rho = 0.8 * x;
    let scale = (1.0 + SLOPES[1] * SLOPES[1] * (1.0 - rho * rho)).sqrt();
    let (mut mass, mut total) = (0.0, 0.0);
    for step in -80..=80 {
        let draw = 0.1 * f64::from(step);
        let weight = (-0.5 * draw * draw).exp();
        let drive = (SLOPES[0] + rho * SLOPES[1]) * plant(draw);
        mass += weight;
        total += weight * normal_cdf(-(alpha + drive) / scale);
    }
    total / mass
}

/// A table drawn from the model itself, and the true survival of each row at its own time. `plant`
/// maps the normal draw behind the first score.
fn table(rows: usize, seed: u64, plant: fn(f64) -> f64) -> (EncodedDataset, Vec<f64>) {
    let mut rng = TestRng::new(seed);
    let mut survival = Vec::with_capacity(rows);
    let records = (0..rows)
        .map(|_| {
            let x = 2.0 * rng.unit() - 1.0;
            let radius = (-2.0 * rng.unit().ln()).sqrt();
            let angle = std::f64::consts::TAU * rng.unit();
            let (z0, own) = (plant(radius * angle.cos()), radius * angle.sin());
            let rho = 0.8 * x;
            let z1 = rho * z0 + (1.0 - rho * rho).sqrt() * own;
            let drive = SLOPES[0] * z0 + SLOPES[1] * z1;
            let at_event = rng.unit().clamp(1e-6, 1.0 - 1e-6);
            // Over the scores, `Φ(−q(t))` survive to `t`, with `q(t) = −1.15 + 0.95 log t`.
            let alpha = -normal_quantile(at_event) - drive;
            let q = -normal_quantile(marginal_survival(alpha, x, plant));
            let death = ((q + 1.15) / 0.95).exp();
            let end = 0.35 + 5.0 * rng.unit();
            let time = death.min(end).clamp(1e-3, 1e3);
            survival.push(if time == death {
                at_event
            } else {
                let marginal = normal_cdf(1.15 - 0.95 * time.ln());
                normal_cdf(-(root(|alpha| marginal - marginal_survival(alpha, x, plant)) + drive))
            });
            let row = [time, f64::from(death <= end), x, x * x, z0, z1];
            StringRecord::from(row.map(|value| value.to_string()).to_vec())
        })
        .collect();
    let names = ["time", "event", "x", "x2", "z0", "z1"].map(str::to_string).to_vec();
    (encode_recordswith_inferred_schema(names, records).expect("a table"), survival)
}

fn config(latent_measure: &str) -> FitConfig {
    FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("z0".to_string()),
        slope_formula: Some("slope(z0, 1) + slope(z1, 1)".to_string()),
        latent_measure: Some(latent_measure.to_string()),
        time_num_internal_knots: 3,
        ..FitConfig::default()
    }
}

fn fit(
    data: &EncodedDataset,
    terms: &str,
    config: &FitConfig,
) -> Result<SurvivalMarginalSlopeFitResult, String> {
    match fit_from_formula(&format!("Surv(time, event) ~ {terms}"), data, config) {
        Ok(FitResult::SurvivalMarginalSlope(fit)) => Ok(fit),
        Ok(_) => panic!("{terms}: another kind of fit"),
        Err(error) => Err(error.to_string()),
    }
}

fn save(data: &EncodedDataset, terms: &str, latent_measure: &str) -> FittedModelPayload {
    let formula = format!("Surv(time, event) ~ {terms}");
    fit_formula_to_payload(formula, data, &config(latent_measure))
        .unwrap_or_else(|error| panic!("{terms}, {latent_measure}: {error}"))
}

/// The mean error of `survival`, and the standard error of this mean.
fn error(survival: impl Fn(usize) -> f64, truth: &[f64]) -> [f64; 2] {
    let off = Array1::from_shape_fn(truth.len(), |row| (survival(row) - truth[row]).abs());
    [off.mean().expect("rows"), off.std(1.0) / (truth.len() as f64).sqrt()]
}

/// The upper half of a score at half its size. This moves the bulk of the law.
fn upper_half_halved(draw: f64) -> f64 {
    if draw > 0.0 { 0.5 * draw } else { draw }
}

/// With one covariance for all rows the survival is wrong. On the joint law, moved by the
/// covariance at the row's covariates, it is right, and the default gets there by itself.
#[test]
fn the_survival_is_right_where_the_correlation_of_two_scores_moves_2929() {
    install();
    let (data, truth) = table(N, 0x2929_0000_0001, |draw| draw);

    // Without a covariate in the formula one covariance serves every row. The scores are normal, so
    // the declaration has nothing to warn about.
    let pooled = fit(&data, "1", &config("standard-normal")).expect("a fit");
    let consumed = &pooled.latent_law_consumed;
    let quiet = matches!(consumed, LatentLawConsumed::DeclaredGaussian { adequacy: None, .. });
    assert!(quiet, "normal scores are doubted: {consumed:?}");
    let design = pooled.slope_design.design.to_dense();
    let intercepts = &pooled.fit.blocks[2].beta;
    let slopes = Array1::from_shape_fn(2, |k| {
        design[[0, k]] * intercepts[k] + pooled.baseline_slope
    });
    let scale = (1.0 + slopes.dot(&pooled.score_covariance.dot(&slopes))).sqrt();
    let [wrong, noise] = error(
        |row| {
            let drive = slopes[0] * data.values[[row, 4]] + slopes[1] * data.values[[row, 5]];
            normal_cdf(-(pooled.fitted_exit_index[row] * scale + drive))
        },
        &truth,
    );

    for measure in ["global-empirical", "auto"] {
        let model = save(&data, "x + x2", measure);
        let law = model.survival_marginal_slope_joint_latent_law.as_ref().expect("a joint law");
        // Each score has one intercept, in the units that the law gives the score (#4331).
        let intercepts = &model.fit_result.as_ref().expect("a fit").blocks[2].beta;
        let baseline = model.baseline_slope.expect("a baseline slope");
        for k in 0..2 {
            let slope = (intercepts[k] + baseline) / law.score_scale[k];
            assert!((slope - SLOPES[k]).abs() < 0.15, "{measure}: score {k} has the slope {slope}");
        }
        let predicted = predict_at_training_rows(&FittedModel::from_payload(model), &data);
        let [right, _] = error(|row| predicted.survival[[row, 0]], &truth);
        eprintln!("{measure}: off by {right:.4}, with one covariance by {wrong:.4} ± {noise:.5}");
        assert!(right < 0.02, "{measure}: the survival is off by {right}");
        assert!(wrong > 2.0 * right && wrong >= 4.0 * noise, "one covariance is as good: {wrong}");
    }
}

/// Scores that are declared normal and are not: the declaration is kept, with a warning, where it
/// costs less than the noise of a law estimated from the same rows, and refused where it costs
/// more. A longer upper tail costs something too, on the few rows whose far nodes have almost no
/// probability, and that is where the noise of an estimate is large.
#[test]
fn scores_declared_normal_are_refused_where_that_costs_more_than_noise_2926_2968() {
    install();
    let declared = |seed: u64, plant: fn(f64) -> f64| {
        fit(&table(N, seed, plant).0, "1", &config("standard-normal"))
    };
    let shorter_tails: fn(f64) -> f64 =
        |draw| if draw.abs() > 1.8 { draw.signum() * (0.9 + 0.5 * draw.abs()) } else { draw };
    let longer_upper_tail: fn(f64) -> f64 =
        |draw| if draw > 1.0 { 1.5 * draw - 0.5 } else { draw };
    for (case, seed, plant, normal_is_closer) in [
        ("shorter tails", 0x2929_0000_0005, shorter_tails, true),
        ("a longer upper tail", 0x2929_0000_0006, longer_upper_tail, false),
    ] {
        let kept = declared(seed, plant).unwrap_or_else(|refusal| panic!("{case}: {refusal}"));
        match &kept.latent_law_consumed {
            LatentLawConsumed::DeclaredGaussian { adequacy: Some(_), residual: Some(cost), .. } => {
                assert_eq!(cost.closed_form_chosen, normal_is_closer, "{case}: {cost:?}");
            }
            other => panic!("{case}: no warning, {other:?}"),
        }
    }
    let refusal = declared(0x2929_0000_0006, upper_half_halved).err().expect("a refusal");
    for said in ["excess anchoring loss is beyond its sampling noise", "skew"] {
        assert!(refusal.contains(said), "{refusal}");
    }
}

/// The saved model has all that the index of a row needs. For normal scores this is
/// `q·√(1 + rᵀΣr) + rᵀz`. On an estimated law it is `α + rᵀz`, where the average of
/// `Φ(−(α + rᵀu))` over the nodes `u` is `Φ(−q)`.
#[test]
fn a_saved_model_gives_each_row_the_index_of_its_law_2929() {
    install();
    let (data, _) = table(FEW, 0x2929_0000_0002, |draw| draw);
    for (measure, terms, moves) in [
        ("global-empirical", "x + x2", true),
        ("standard-normal", "x + x2", true),
        ("standard-normal", "1", false),
    ] {
        let what = format!("{measure}, {terms}");
        let saved = serde_json::to_string(&save(&data, terms, measure)).expect("a saved model");
        let read: FittedModelPayload = serde_json::from_str(&saved).expect("the model read back");
        assert_eq!(read.z_columns, ["z0", "z1"]);
        let law = read.survival_marginal_slope_joint_latent_law.clone().expect("a joint law");
        assert_eq!(law.finite.is_some(), measure == "global-empirical", "{what}");
        assert_eq!(law.conditional.is_some(), moves, "{what}");
        let predicted = predict_at_training_rows(&FittedModel::from_payload(read), &data);

        let fit = fit(&data, terms, &config(measure)).expect("the same fit");
        let slope_design = fit.slope_design.design.to_dense();
        let slopes = Array1::from_shape_fn(2, |k| {
            slope_design[[0, k]] * fit.fit.blocks[2].beta[k] + fit.baseline_slope
        });
        let design = fit.marginal_design.design.to_dense();
        for row in 0..FEW {
            let factor = law.conditional.as_ref().map(|covariance| {
                let mut factor = Array2::zeros((2, 2));
                covariance.factor_into(design.row(row), &mut factor).expect("the row's covariance");
                factor
            });
            let q = fit.fitted_exit_index[row];
            let alpha = match (&law.finite, factor) {
                (Some(finite), Some(factor)) => {
                    let along = factor.t().dot(&slopes);
                    let mean = slopes.dot(&Array1::from(finite.score_mean.clone()));
                    let drives: Vec<f64> = finite
                        .residual_nodes
                        .iter()
                        .map(|node| mean + along[0] * node[0] + along[1] * node[1])
                        .collect();
                    root(|alpha| {
                        let survive = |(drive, weight): (&f64, &f64)| {
                            weight * normal_cdf(-(alpha + drive))
                        };
                        let average: f64 = drives.iter().zip(&finite.weights).map(survive).sum();
                        normal_cdf(-q) - average
                    })
                }
                (Some(_), None) => panic!("{what}: a covariance that does not move"),
                (None, factor) => {
                    let covariance = match factor {
                        Some(factor) => factor.dot(&factor.t()),
                        None => fit.score_covariance.clone(),
                    };
                    q * (1.0 + slopes.dot(&covariance.dot(&slopes))).sqrt()
                }
            };
            let score = |k: usize| {
                (data.values[[row, 4 + k]] - law.score_location[k]) / law.score_scale[k]
            };
            let index = alpha + slopes[0] * score(0) + slopes[1] * score(1);
            let (found, survival) = (predicted.linear_predictor[row], predicted.survival[[row, 0]]);
            let bar = if law.finite.is_some() { 1e-6 } else { 1e-9 * (1.0 + index.abs()) };
            assert!((found - index).abs() <= bar, "{what}, row {row}: {found}, not {index}");
            assert!((survival - normal_cdf(-found)).abs() < 1e-10, "{what}, row {row}: {survival}");
        }
    }
}

/// The first score is recorded as `0.6 x + 0.8 z`, so its mean moves with `x`. The default takes
/// the mean away and keeps the map with the model. What is left is normal, or has a law of its own.
#[test]
fn the_default_finds_the_law_of_a_score_whose_mean_moves_2949() {
    install();
    let normal: fn(f64) -> f64 = |draw| draw;
    let halved: fn(f64) -> f64 = upper_half_halved;
    for (seed, plant, arm) in [
        (0x2949_0000_0001, normal, MovingLawArm::LocationScaleGaussian),
        (0x2949_0000_0002, halved, MovingLawArm::LocationScaleEmpirical),
    ] {
        let (mut data, truth) = table(N, seed, plant);
        for mut row in data.values.rows_mut() {
            row[4] = 0.6 * row[2] + 0.8 * row[4];
        }
        let model = save(&data, "x + x2", "auto");
        match &model.latent_law_consumed {
            Some(LatentLawConsumed::EstimatedMovingLaw { arm: used, certificate: Some(_), .. }) => {
                assert_eq!(*used, arm);
            }
            other => panic!("{arm:?}: {other:?}"),
        }
        let predicted = predict_at_training_rows(&FittedModel::from_payload(model), &data);
        let [off, _] = error(|row| predicted.survival[[row, 0]], &truth);
        eprintln!("{arm:?}: the survival is off by {off:.4}");
        assert!(off < 0.02, "{arm:?}: the survival is off by {off}");
    }
}

/// The rows tell nothing about a frailty beside a free slope, and the length scale of a spatial
/// term has no derivative beside two scores (#2938). Both are said before anything is solved.
#[test]
fn a_learned_frailty_or_a_spatial_term_beside_two_scores_is_refused_by_name_2929() {
    install();
    let (data, _) = table(FEW, 0x2929_0000_0003, |draw| draw);
    let scale = FrailtyScale::Learned { initial_sigma: 0.5 };
    let learned =
        FitConfig { frailty: FrailtySpec::GaussianShift { scale }, ..config("standard-normal") };
    for (terms, config, said) in [
        ("x", learned, "a learned Gaussian-shift frailty σ is refused: σ is not identified"),
        (
            "matern(x, x2)",
            config("standard-normal"),
            "spatial length-scale term in the marginal formula of a per-score slope over K=2",
        ),
    ] {
        let refusal = fit(&data, terms, &config).err().expect("a refusal");
        assert!(refusal.contains(said), "{terms}: {refusal}");
    }
}
