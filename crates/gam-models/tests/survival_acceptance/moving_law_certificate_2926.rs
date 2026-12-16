//! Survival marginal-slope models whose score `z` has a law that moves with `x`. The default fit takes a
//! law of location and scale with a Gaussian residual. It compares that one with a fitted residual and
//! with local laws, by the loss of their anchors on rows that were left out (#2926). The anchors of a
//! row are read at the times of another row: its own exit time is an outcome of its score, and there
//! the wrong law won (#2949).
//!
//! A row with the anchor `a` has the survival `Φ(−(a + b z))`, and the mean of that over the law of its
//! score is `Φ(−q)`. Over a normal part of the law the mean is `Φ(−(a + b m)/√(1 + b² s²))`.

use super::{install, predict_at_training_rows};
use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_math::probability::normal_cdf;
use gam_models::bms::{LatentLawConsumed, MovingLawArm, MovingLawCertificate};
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_test_support::calibration::standard_normal_quantile;
use gam_test_support::rng::TestRng;

const SLOPE: f64 = 0.9;

/// The weight, the mean and the standard deviation of each normal part.
type Law = Vec<[f64; 3]>;

fn marginal_survival(law: &Law, anchor: f64) -> f64 {
    let part = |[weight, mean, sd]: &[f64; 3]| {
        weight * normal_cdf(-(anchor + SLOPE * mean) / (1.0 + (SLOPE * sd).powi(2)).sqrt())
    };
    law.iter().map(part).sum()
}

fn anchor(law: &Law, q: f64) -> f64 {
    let (mut low, mut high) = (-40.0, 40.0);
    for _ in 0..64 {
        let middle = 0.5 * (low + high);
        if marginal_survival(law, middle) > normal_cdf(-q) { low = middle } else { high = middle }
    }
    0.5 * (low + high)
}

struct Sample {
    data: EncodedDataset,
    /// The survival of each row at its own time.
    truth: Vec<f64>,
}

/// Rows with the marginal index `q = −1.15 + 0.95 ln t + 0.4 x`.
fn sample(n: usize, seed: u64, law: impl Fn(f64) -> Law) -> Sample {
    let mut rng = TestRng::new(seed);
    let mut truth = Vec::with_capacity(n);
    let records = (0..n).map(|_| {
        let x = rng.normal();
        let law = law(x);
        let u = rng.unit();
        let mut below = 0.0;
        let drawn = law.iter().find(|part| {
            below += part[0];
            u < below
        });
        let [_, mean, sd] = *drawn.unwrap_or(&law[law.len() - 1]);
        let z = mean + sd * rng.normal();
        let survival = rng.unit().clamp(1e-6, 1.0 - 1e-6);
        let censored = 0.35 + 5.0 * rng.unit();
        let start = -standard_normal_quantile(survival) - SLOPE * z;
        let q = -standard_normal_quantile(marginal_survival(&law, start));
        let event = ((q + 1.15 - 0.4 * x) / 0.95).exp();
        let time = event.min(censored).clamp(1e-3, 1e3);
        let q = -1.15 + 0.95 * time.ln() + 0.4 * x;
        truth.push(normal_cdf(-(anchor(&law, q) + SLOPE * z)));
        let row = [time, f64::from(event <= censored), z, x];
        StringRecord::from(row.map(|value| value.to_string()).to_vec())
    });
    let records = records.collect();
    let headers = ["time", "event", "z", "x"].map(String::from).to_vec();
    let data = encode_recordswith_inferred_schema(headers, records).expect("a table");
    Sample { data, truth }
}

/// The law that the fit used, and the error of the survival of each row.
fn fit(sample: &Sample, measure: Option<&str>) -> (LatentLawConsumed, Vec<f64>) {
    let config = FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        time_num_internal_knots: 3,
        latent_measure: measure.map(str::to_string),
        ..FitConfig::default()
    };
    let payload = fit_formula_to_payload("Surv(time, event) ~ x".to_string(), &sample.data, &config)
        .unwrap_or_else(|error| panic!("{measure:?}: {error}"));
    let law = payload.latent_law_consumed.clone().expect("a law");
    let predicted = predict_at_training_rows(&FittedModel::from_payload(payload), &sample.data);
    let survival = predicted.survival.column(0);
    (law, survival.iter().zip(&sample.truth).map(|(fitted, truth)| (fitted - truth).abs()).collect())
}

fn certificate(law: &LatentLawConsumed) -> &MovingLawCertificate {
    let LatentLawConsumed::EstimatedMovingLaw { certificate: Some(certificate), .. } = law else {
        panic!("the law is {}, without a certificate", law.label());
    };
    eprintln!("{}: {certificate:?}", law.label());
    certificate
}

/// Whether the residual of location and scale passed its screen as a Gaussian one.
fn is_gaussian(certificate: &MovingLawCertificate) -> bool {
    let mut arms = certificate.arms.iter();
    let arm = arms.find(|arm| arm.arm == MovingLawArm::LocationScaleGaussian).expect("an arm");
    assert!(arm.adequacy.is_some(), "there was no screen: {arm:?}");
    arm.admissible()
}

/// The weight of the upper of two normal parts grows with `x`, which no location and scale follow.
#[test]
fn a_survival_law_whose_shape_moves_is_certified_local_2926() {
    install();
    let sample = sample(10_000, 0x2926_5A9E_0000_0002, |x| {
        let upper = normal_cdf(1.5 * x);
        vec![[1.0 - upper, -0.8 + 0.2 * x, 0.45], [upper, 1.3 + 0.2 * x, 0.35]]
    });
    let (law, errors) = fit(&sample, None);
    let certificate = certificate(&law);
    assert_eq!(law.label(), "estimated-local");
    // The residuals of all rows together are a mixture, so the fit starts on their fitted law.
    assert!(!is_gaussian(certificate));
    assert_eq!(certificate.fitted, MovingLawArm::LocationScaleEmpirical);
    assert_eq!(certificate.argmin, MovingLawArm::Local);
    assert_eq!(certificate.chosen, MovingLawArm::Local);
    for arm in certificate.arms.iter().filter(|arm| arm.arm != MovingLawArm::Local) {
        assert!(arm.difference > arm.rule_se(), "no more than one standard error worse: {arm:?}");
    }
    // It is also closer to the truth.
    let (_, others) = fit(&sample, Some("conditional-location-scale"));
    let n = errors.len() as f64;
    let gaps: Vec<f64> = errors.iter().zip(&others).map(|(one, other)| one - other).collect();
    let mean = gaps.iter().sum::<f64>() / n;
    let variance = gaps.iter().map(|gap| (gap - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let error = (variance / n).sqrt();
    eprintln!("the local law is off by {mean:+.5} more, with an error of {error:.5}");
    assert!(mean < -error, "the local law is off by {mean:+.5} more, with an error of {error:.5}");
}

#[test]
fn a_survival_location_scale_law_is_certified_on_its_gaussian_residual_2926() {
    install();
    let sample = sample(6_000, 0x2926_1055_0000_0002, |x| vec![[1.0, 0.6 * x, 0.8]]);
    let (law, _) = fit(&sample, None);
    let certificate = certificate(&law);
    assert_eq!(law.label(), "estimated-location-scale-gaussian");
    assert!(is_gaussian(certificate));
    assert_eq!(certificate.fitted, MovingLawArm::LocationScaleGaussian);
    assert_eq!(certificate.chosen, MovingLawArm::LocationScaleGaussian);
}
