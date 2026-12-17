//! gam#4589: with delayed entry the marginal likelihood can have no value at the seed smoothing.
//! The smoothing search has one start, so it has to begin where the criterion can be evaluated.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};

struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

/// 300 left-truncated Weibull event times with log-hazard `0.8 x`, entry uniform up to 1.2 times
/// the baseline median, and exponential censoring after entry. `code` turns the running number
/// of an event into its event code.
fn cohort(seed: u64, shape: f64, code: fn(usize) -> u8) -> EncodedDataset {
    let mut rng = Lcg(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let median = 4.0 * std::f64::consts::LN_2.powf(1.0 / shape);
    let mut records = Vec::new();
    let mut events = 0;
    while records.len() < 300 {
        let x = 2.0 * rng.unit() - 1.0;
        let event = 4.0 * (-rng.unit().ln() / (0.8 * x).exp()).powf(1.0 / shape);
        let entry = 1.2 * median * rng.unit();
        let censored = entry - 6.0 * rng.unit().ln();
        if event > entry {
            events += usize::from(event <= censored);
            let status = if event <= censored { code(events) } else { 0 };
            records.push(StringRecord::from(vec![
                format!("{entry:.12}"),
                format!("{:.12}", event.min(censored)),
                status.to_string(),
                format!("{x:.12}"),
            ]));
        }
    }
    let headers = ["entry", "exit", "event", "x"].map(String::from).to_vec();
    encode_recordswith_inferred_schema(headers, records).expect("encode")
}

/// None of these cohorts has a criterion value at the seed smoothing.
#[test]
fn left_truncated_cohorts_fit_when_the_seed_smoothing_has_no_criterion_value() {
    for (seed, shape) in [(5, 0.7), (3, 1.0), (1, 1.5), (2, 3.0)] {
        let data = cohort(seed, shape, |_| 1);
        fit_from_formula("Surv(entry, exit, event) ~ x", &data, &FitConfig::default())
            .unwrap_or_else(|error| panic!("seed {seed}, shape {shape}: {error}"));
    }
}

/// Every third event has cause 2. The likelihood is a sum over the causes, each with the other
/// one censored, so the joint fit exists where the single-cause fits do and has their slopes. They
/// are not equal to the last digit, because the joint criterion also prices the mass of the
/// monotone cone and so chooses slightly other strengths. The difference has to stay well inside
/// the slope's sampling error.
#[test]
fn left_truncated_competing_risks_fit_like_their_causes_alone() {
    let fit = |data: &EncodedDataset| {
        match fit_from_formula("Surv(entry, exit, event) ~ x", data, &FitConfig::default()) {
            Ok(FitResult::SurvivalTransformation(fit)) => fit.fit,
            Ok(_) => panic!("expected a survival transformation fit"),
            Err(error) => panic!("{error}"),
        }
    };
    for (seed, shape) in [(5, 0.7), (3, 1.0), (1, 1.5), (2, 3.0)] {
        let joint = fit(&cohort(seed, shape, |k| if k % 3 == 0 { 2 } else { 1 }));
        let alone = [
            fit(&cohort(seed, shape, |k| u8::from(k % 3 != 0))),
            fit(&cohort(seed, shape, |k| u8::from(k % 3 == 0))),
        ];
        assert_eq!(joint.blocks.len(), 2);
        for (cause, (together, single)) in joint.blocks.iter().zip(&alone).enumerate() {
            let errors = single.beta_standard_errors().expect("standard errors");
            let error = *errors.last().expect("a slope");
            let slope = *together.beta.last().expect("a slope");
            let reference = *single.blocks[0].beta.last().expect("a slope");
            let told = format!(
                "seed {seed}, shape {shape}, cause {}: {slope} together, {reference} alone, standard error {error}",
                cause + 1
            );
            eprintln!("{told}");
            assert!((slope - reference).abs() < 0.5 * error, "{told}");
        }
    }
}
