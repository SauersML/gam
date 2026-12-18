#![cfg(test)]
//! #3711: the latent interval warm start picks its surrogate from the data. A
//! positive-weight exact failure gives the right-censored-at-L surrogate an
//! interior optimum. Without one, the fit takes the lower-endpoint event
//! surrogate directly. The choice no longer depends on whether a first solve
//! returned `Err`. A zero-weight exact row is dormant, so it does not count as
//! a failure.

use super::*;
use crate::fit_orchestration::{FitConfig, FitRequest, materialize};
use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_test_support::rng::TestRng;

const N_ROWS: usize = 40;
const WEIBULL_SCALE: f64 = 2.0;
const WEIBULL_SHAPE: f64 = 1.3;
const FRAILTY_SIGMA: f64 = 0.5;
/// Inspection visits every half unit up to `LAST_VISIT`; later events are
/// bracketed by `(LAST_VISIT, HORIZON]`.
const VISIT_STEP: f64 = 0.5;
const LAST_VISIT: f64 = 6.0;
const HORIZON: f64 = 7.0;

/// Every row is bracketed `(L, R]` by the inspection grid, so the formula path
/// marks every row with the interval sentinel.
fn all_interval_rows() -> gam_data::EncodedDataset {
    let mut rng = TestRng::new(0x3711_0834);
    let mut records = Vec::with_capacity(N_ROWS);
    for _ in 0..N_ROWS {
        let frailty = (FRAILTY_SIGMA * rng.normal()).exp();
        let t = WEIBULL_SCALE * (-rng.unit().ln() / frailty).powf(1.0 / WEIBULL_SHAPE);
        let (left, right) = if t > LAST_VISIT {
            (LAST_VISIT, HORIZON)
        } else {
            let visit = (t / VISIT_STEP).ceil().max(1.0);
            ((visit - 1.0) * VISIT_STEP, visit * VISIT_STEP)
        };
        records.push(StringRecord::from(vec![
            left.max(1e-6).to_string(),
            right.to_string(),
            "1".to_string(),
        ]));
    }
    encode_recordswith_inferred_schema(
        vec!["L".to_string(), "R".to_string(), "event".to_string()],
        records,
    )
    .expect("encode the interval-censored rows")
}

/// Fit the all-interval fixture after `edit` rewrites the materialized spec.
fn fit_interval_fixture(
    edit: impl FnOnce(&mut LatentSurvivalTermSpec),
) -> Result<LatentSurvivalTermFitResult, FitFailure> {
    let data = all_interval_rows();
    let cfg = FitConfig {
        survival_likelihood: Some("latent".to_string()),
        baseline_target: "weibull".to_string(),
        time_basis: "ispline".to_string(),
        frailty: FrailtySpec::HazardMultiplier {
            scale: FrailtyScale::Fixed {
                sigma: FRAILTY_SIGMA,
            },
            loading: HazardLoading::Full,
        },
        ..FitConfig::default()
    };
    let model = materialize("SurvInterval(L, R, event) ~ 1", &data, &cfg)
        .expect("materialize the interval-censored fixture");
    let FitRequest::LatentSurvival(request) = model.request else {
        panic!("expected a latent survival request for survival_likelihood=latent");
    };
    let mut spec = request.spec;
    assert!(
        spec.event_target
            .iter()
            .all(|&code| code == LATENT_SURVIVAL_EVENT_INTERVAL),
        "the fixture brackets every row"
    );
    edit(&mut spec);
    let pool = rayon::ThreadPoolBuilder::new()
        .stack_size(64 << 20)
        .build()
        .expect("survival worker pool");
    pool.install(|| fit_latent_survival_terms(request.data, spec, request.frailty, &request.options))
}

/// No row is an exact failure, one is, or one is and has no weight.
#[test]
fn an_interval_fit_starts_with_and_without_an_exact_failure_3711() {
    let cases: [(&str, Option<f64>); 3] =
        [("no failure", None), ("one failure", Some(1.0)), ("one failure without weight", Some(0.0))];
    for (case, failure) in cases {
        let fit = fit_interval_fixture(|spec| {
            if let Some(weight) = failure {
                spec.event_target[0] = 1;
                spec.weights[0] = weight;
            }
        })
        .unwrap_or_else(|error| panic!("{case}: {error:?}"));
        for state in &fit.fit.block_states {
            assert!(state.beta.iter().all(|v| v.is_finite()), "{case}: {:?}", state.beta);
        }
    }
}
