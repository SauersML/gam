//! Survival marginal-slope models whose score `z` follows a finite law with the nodes `u` and the
//! weights `w`. The index `q` is that of the marginal survival, so a row has the anchor `a` with
//! `Σ w Φ(−(a + b u)) = Φ(−q)`, and the survival `Φ(−(a + b z))` (#2923). For a Gaussian score
//! this is the closed form `a = q √(1 + b²)`. On the skewed law below it is wrong by about 0.3.

use super::{install, predict_at_training_rows};
use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_math::probability::normal_cdf;
use gam_models::bms::{CLOSED_FORM_CERTIFICATE_ALPHA, LatentLawConsumed, LatentMeasureKind};
use gam_models::fit_orchestration::{DeclaredLatentLaw, FitConfig, FitResult, fit_from_formula};
use gam_models::inference::model::{FittedModel, FittedModelPayload};
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_test_support::calibration::standard_normal_quantile;
use gam_test_support::rng::TestRng;
use ndarray::Array1;

/// Rows of a test that looks at the accuracy of a fit.
const MANY: usize = 2_400;
/// Rows of a test that holds one fit against itself, where their number means nothing.
const FEW: usize = 600;
/// Large, because the error of the closed form grows with the slope.
const SLOPE: f64 = 1.6;
const FORMULA: &str = "Surv(time, event) ~ 1";

struct Law {
    nodes: Vec<f64>,
    weights: Vec<f64>,
}

impl Law {
    /// With mean 0 and variance 1, so that no scale of the score makes up for a wrong shape.
    fn standardized(nodes: Vec<f64>, weights: Vec<f64>) -> Self {
        let total: f64 = weights.iter().sum();
        let weights: Vec<f64> = weights.iter().map(|w| w / total).collect();
        let moment = |center: f64, power: i32| -> f64 {
            nodes.iter().zip(&weights).map(|(u, w)| w * (u - center).powi(power)).sum()
        };
        let mean = moment(0.0, 1);
        let sd = moment(mean, 2).sqrt();
        Self { nodes: nodes.iter().map(|u| (u - mean) / sd).collect(), weights }
    }

    fn on_grid(start: f64, step: f64, count: usize, density: impl Fn(f64) -> f64) -> Self {
        let nodes: Vec<f64> = (0..count).map(|k| start + step * k as f64).collect();
        let weights = nodes.iter().map(|&u| density(u)).collect();
        Self::standardized(nodes, weights)
    }

    /// Equal steps: for a normal density their error is far below the rounding.
    fn gaussian() -> Self {
        Self::on_grid(-8.0, 0.25, 65, |u| (-0.5 * u * u).exp())
    }

    fn skewed() -> Self {
        let bump = |u: f64, center: f64| (-2.0 * (u - center).powi(2)).exp();
        Self::on_grid(-2.5, 0.15, 41, |u| bump(u, -0.9) + 0.2 * bump(u, 2.8))
    }

    fn marginal_survival(&self, anchor: f64, slope: f64) -> f64 {
        let nodes = self.nodes.iter().zip(&self.weights);
        nodes.map(|(u, w)| w * normal_cdf(-(anchor + slope * u))).sum()
    }

    fn anchor(&self, q: f64, slope: f64) -> f64 {
        let (mut low, mut high) = (-40.0, 40.0);
        for _ in 0..64 {
            let middle = 0.5 * (low + high);
            if self.marginal_survival(middle, slope) > normal_cdf(-q) {
                low = middle;
            } else {
                high = middle;
            }
        }
        0.5 * (low + high)
    }

    fn survival(&self, q: f64, slope: f64, z: f64) -> f64 {
        normal_cdf(-(self.anchor(q, slope) + slope * z))
    }
}

struct Sample {
    data: EncodedDataset,
    scores: Vec<f64>,
    /// The marginal index of each row at its own time.
    index: Vec<f64>,
    law: Law,
}

/// Rows with the marginal index `−1.15 + 0.95 ln t`. A Gaussian score is continuous and gets the
/// sample moments 0 and 1, which the closed form assumes. Any other law gives the scores its nodes.
fn sample(n: usize, law: Law, gaussian: bool, seed: u64) -> Sample {
    let mut rng = TestRng::new(seed);
    let mut draw = || {
        let u = rng.unit();
        if gaussian {
            return standard_normal_quantile(u);
        }
        let mut below = 0.0;
        let mut nodes = law.nodes.iter().zip(&law.weights);
        let found = nodes.find(|(_, w)| {
            below += **w;
            u < below
        });
        *found.map_or(&law.nodes[law.nodes.len() - 1], |(node, _)| node)
    };
    let mut scores: Vec<f64> = (0..n).map(|_| draw()).collect();
    if gaussian {
        scores = Law::standardized(scores, vec![1.0; n]).nodes;
    }
    let mut index = Vec::with_capacity(n);
    let records = scores.iter().map(|z| {
        let survival = rng.unit().clamp(1e-6, 1.0 - 1e-6);
        let anchor = -standard_normal_quantile(survival) - SLOPE * z;
        let q = -standard_normal_quantile(law.marginal_survival(anchor, SLOPE));
        let event = ((q + 1.15) / 0.95).exp();
        let censored = 0.35 + 5.0 * rng.unit();
        let time = event.min(censored).clamp(1e-3, 1e3);
        index.push(-1.15 + 0.95 * time.ln());
        let status = u8::from(event <= censored);
        StringRecord::from(vec![time.to_string(), status.to_string(), z.to_string()])
    });
    let records = records.collect();
    let headers = ["time", "event", "z"].map(String::from).to_vec();
    let data = encode_recordswith_inferred_schema(headers, records).expect("a table");
    Sample { data, scores, index, law }
}

fn config() -> FitConfig {
    FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        time_num_internal_knots: 3,
        ..FitConfig::default()
    }
}

fn measure(name: &str) -> FitConfig {
    FitConfig { latent_measure: Some(name.to_string()), ..config() }
}

fn declared(law: &Law) -> FitConfig {
    let (nodes, weights) = (law.nodes.clone(), law.weights.clone());
    FitConfig { declared_latent_law: Some(DeclaredLatentLaw { nodes, weights }), ..config() }
}

struct Fitted {
    coefficients: Vec<f64>,
    log_likelihood: f64,
    index: Vec<f64>,
    slope: f64,
    consumed: &'static str,
    /// The finite law that the fit used, in the units of the score.
    law: Option<Law>,
}

fn fit(data: &EncodedDataset, config: &FitConfig) -> Fitted {
    let fit = fit_from_formula(FORMULA, data, config).expect("a fit");
    let FitResult::SurvivalMarginalSlope(fit) = fit else {
        panic!("not a marginal-slope fit");
    };
    // A fit on a finite law solves for the standardized score (#3477).
    let units = &fit.z_normalization;
    let slope = fit.slope_design.design.to_dense().row(0).dot(&fit.fit.blocks[2].beta);
    let law = match &fit.latent_measure {
        LatentMeasureKind::GlobalEmpirical { grid } => Some(Law {
            nodes: grid.nodes.iter().map(|u| units.mean + units.sd * u).collect(),
            weights: grid.weights.clone(),
        }),
        _ => None,
    };
    Fitted {
        coefficients: fit.fit.beta.to_vec(),
        log_likelihood: fit.fit.log_likelihood,
        index: fit.fitted_exit_index.to_vec(),
        slope: (slope + fit.baseline_slope) / units.sd,
        consumed: fit.latent_law_consumed.label(),
        law,
    }
}

fn rmse(one: &[f64], other: &[f64]) -> f64 {
    let squares = one.iter().zip(other).map(|(a, b)| (a - b).powi(2));
    (squares.sum::<f64>() / one.len() as f64).sqrt()
}

#[test]
fn anchored_fit_on_a_gaussian_law_reproduces_the_closed_form_2923() {
    install();
    let rows = sample(FEW, Law::gaussian(), true, 0x2923_0000_0001);
    let closed = fit(&rows.data, &measure("standard-normal"));
    let anchored = fit(&rows.data, &declared(&rows.law));
    assert!(closed.law.is_none() && anchored.law.is_some(), "the declared law is not used");
    // The likelihoods agree within 1e-7. Each search stops within its own tolerance.
    assert_eq!(closed.coefficients.len(), anchored.coefficients.len());
    for (one, other) in closed.coefficients.iter().zip(&anchored.coefficients) {
        assert!((one - other).abs() < 2e-3 * (1.0 + one.abs()), "coefficients {one}, {other}");
    }
    for (what, gap, limit) in [
        ("index", rmse(&closed.index, &anchored.index), 2e-3),
        ("log-likelihood", (closed.log_likelihood - anchored.log_likelihood).abs(), 1e-2),
        ("slope", (closed.slope - anchored.slope).abs(), 1e-3),
    ] {
        eprintln!("{what}: {gap:.2e}");
        assert!(gap < limit, "the {what} differs by {gap:e}");
    }
}

/// A fit that knows the law, declared or estimated from the score (#2926), gives each row its
/// survival. A fit on the Gaussian law does not, and a request for it is refused (#2968).
#[test]
fn only_a_fit_on_the_skewed_law_is_calibrated_2923_2926() {
    install();
    let rows = sample(MANY, Law::skewed(), false, 0x2923_0000_0002);
    let Err(refusal) = fit_from_formula(FORMULA, &rows.data, &measure("gaussian")) else {
        panic!("the score is taken for Gaussian");
    };
    let refusal = refusal.to_string();
    for part in ["excess anchoring loss is beyond its sampling noise", "Refused"] {
        assert!(refusal.contains(part), "{refusal}");
    }
    let truth: Vec<f64> = rows
        .index
        .iter()
        .zip(&rows.scores)
        .map(|(&q, &z)| rows.law.survival(q, SLOPE, z))
        .collect();
    // The mean error of the survival, and the standard error of this mean.
    let error = |fit: &Fitted| {
        let law = fit.law.as_ref().expect("a finite law");
        let errors: Array1<f64> = fit
            .index
            .iter()
            .zip(&rows.scores)
            .zip(&truth)
            .map(|((&q, &z), truth)| (law.survival(q, fit.slope, z) - truth).abs())
            .collect();
        (errors.sum() / MANY as f64, errors.std(1.0) / (MANY as f64).sqrt())
    };
    // The closed form, within the error of a sum over 65 nodes.
    let closed = fit(&rows.data, &declared(&Law::gaussian()));
    let anchored = fit(&rows.data, &declared(&rows.law));
    let default = fit(&rows.data, &config());
    assert_eq!(default.consumed, "estimated-global");
    for (name, fit) in [("closed", &closed), ("declared", &anchored), ("estimated", &default)] {
        eprintln!("{name}: slope {:.4}, error and its error {:.4?}", fit.slope, error(fit));
    }
    for fit in [&anchored, &default] {
        assert!(error(fit).0 < 0.02, "the survival is off by {:?}", error(fit));
        assert!((fit.slope - SLOPE).abs() < 0.15, "a slope of {}", fit.slope);
    }
    let (wrong, noise) = error(&closed);
    assert!(wrong > 2.0 * error(&anchored).0 && wrong >= 4.0 * noise, "{wrong}, {noise}");
    let [far, near] = [&closed, &anchored].map(|fit| (fit.slope - SLOPE).abs());
    assert!(far > 2.0 * near, "the slopes are off by {far} and {near}");
    assert!(anchored.log_likelihood > closed.log_likelihood + 20.0);
    let [far, near] = [&closed, &anchored].map(|fit| rmse(&fit.index, &rows.index));
    assert!(near < far, "the indices are off by {far} and {near}");
}

fn saved_law(payload: &FittedModelPayload) -> (&[f64], &[f64]) {
    match &payload.latent_measure {
        Some(LatentMeasureKind::GlobalEmpirical { grid }) => (&grid.nodes, &grid.weights),
        other => panic!("not a finite law: {other:?}"),
    }
}

#[test]
fn declared_law_is_persisted_and_replayed_at_prediction_2923() {
    install();
    let rows = sample(FEW, Law::skewed(), false, 0x2923_0000_0003);
    let config = declared(&rows.law);
    let Fitted { index, slope, .. } = fit(&rows.data, &config);
    let payload =
        fit_formula_to_payload(FORMULA.to_string(), &rows.data, &config).expect("a model");
    let units = payload.latent_z_normalization.expect("the units of the score");
    let nodes: Vec<f64> = rows.law.nodes.iter().map(|u| (u - units.mean) / units.sd).collect();
    assert_eq!(saved_law(&payload), (&nodes[..], &rows.law.weights[..]));
    let prediction = predict_at_training_rows(&FittedModel::from_payload(payload), &rows.data);
    let mut from_closed_form = 0.0_f64;
    for (row, (&q, &z)) in index.iter().zip(&rows.scores).enumerate() {
        let found = prediction.linear_predictor[row];
        let expected = rows.law.anchor(q, slope) + slope * z;
        assert!((found - expected).abs() < 1e-6, "row {row}: {found}, {expected}");
        let survival = prediction.survival[[row, 0]];
        assert!((survival - normal_cdf(-found)).abs() < 1e-10, "row {row}: {survival}");
        from_closed_form = from_closed_form.max((found - q * slope.hypot(1.0) - slope * z).abs());
    }
    assert!(from_closed_form > 1e-2, "this is the closed form, within {from_closed_form:e}");
}

/// A law with a node for each row is saved as declared, and used with fewer nodes (#2928).
#[test]
fn many_atom_declared_law_is_compressed_persisted_and_replayed_bitwise_2928() {
    install();
    let rows = sample(FEW, Law::skewed(), false, 0x2928_0000_0001);
    let node = |k: usize| standard_normal_quantile((k as f64 + 0.5) / FEW as f64);
    let atoms = (0..FEW).map(|k| (0.32 * node(k)).exp()).collect();
    let law = Law::standardized(atoms, vec![1.0; FEW]);
    let payload = fit_formula_to_payload(FORMULA.to_string(), &rows.data, &declared(&law))
        .expect("a model");
    let saved = payload.declared_latent_law.as_ref().expect("the declared law");
    assert_eq!((&saved.nodes, &saved.weights), (&law.nodes, &law.weights));
    let ledger = payload.declared_latent_law_compression.as_ref().expect("a compression");
    assert_eq!((ledger.atoms, ledger.nodes), (FEW, saved_law(&payload).0.len()));
    assert!(2 * ledger.nodes <= FEW, "{} of {FEW} nodes are left", ledger.nodes);
    assert_eq!(ledger.anchors_meeting_target, ledger.anchors_checked);
    for shares in [ledger.certified_error_over_target, ledger.measured_error_over_certified] {
        assert!(shares.iter().all(|share| share.is_some_and(|share| share <= 1.0)), "{shares:?}");
    }

    let text = serde_json::to_string(&payload).expect("a text");
    let loaded: FittedModelPayload = serde_json::from_str(&text).expect("a model");
    assert_eq!(loaded.latent_measure, payload.latent_measure);
    assert_eq!(loaded.declared_latent_law, payload.declared_latent_law);
    assert_eq!(loaded.declared_latent_law_compression, payload.declared_latent_law_compression);
    let [one, other] = [payload, loaded]
        .map(|payload| predict_at_training_rows(&FittedModel::from_payload(payload), &rows.data));
    assert_eq!(one.linear_predictor, other.linear_predictor);
    assert_eq!(one.survival, other.survival);
}

/// The anchor on a finite law cannot follow a slope that changes with time. Such a fit keeps the
/// closed form and records whether its test allows that (#2926).
#[test]
fn follow_up_varying_slope_default_records_its_certificate_decision_2926() {
    install();
    let rows = sample(MANY, Law::gaussian(), true, 0x2926_71E5_0000_0001);
    let moving = FitConfig { slope_time_k: Some(4), ..config() };
    let fit = fit_from_formula(FORMULA, &rows.data, &moving).expect("a fit");
    let FitResult::SurvivalMarginalSlope(fit) = fit else {
        panic!("not a marginal-slope fit");
    };
    let passes = |p: f64| p >= CLOSED_FORM_CERTIFICATE_ALPHA;
    match &fit.latent_law_consumed {
        LatentLawConsumed::EstimatedGaussianAdequate { residual: Some(test), .. } => {
            assert!(test.closed_form_chosen && passes(test.null_p_value), "{test:?}");
            let index = fit.fitted_exit_index.iter().zip(&rows.index);
            let errors = index.map(|(q, truth)| (normal_cdf(-q) - normal_cdf(-truth)).abs());
            let error = errors.sum::<f64>() / MANY as f64;
            assert!(error < 0.02, "the marginal survival is off by {error}");
        }
        LatentLawConsumed::GaussianUncertified { certificate: Some(test), missing, .. } => {
            assert!(!test.closed_form_chosen && !passes(test.null_p_value), "{test:?}");
            for part in ["expected to be the more accurate anchor", "D̂ =", "follow-up-varying slope"]
            {
                assert!(missing.contains(part), "{missing}");
            }
            let refusal = fit.latent_law_consumed.require_certified("this fit");
            let refusal = refusal.expect_err("the fit counts as certified");
            assert!(refusal.contains(missing.as_str()), "{refusal}");
        }
        other => panic!("no decision: {other:?}"),
    }
}
