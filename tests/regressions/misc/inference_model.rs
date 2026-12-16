//! The estimator that a saved model names. An expectile fit has the working likelihood of a
//! Gaussian one.

use gam::inference::model::{
    FittedEstimator, FittedFamily, FittedModel, FittedModelPayload, ModelKind,
};
use gam::types::{LikelihoodSpec, StandardLink};

fn gaussian(estimator: FittedEstimator) -> FittedModelPayload {
    let family = FittedFamily::Standard {
        likelihood: LikelihoodSpec::gaussian_identity(),
        link: Some(StandardLink::Identity),
        latent_cloglog_state: None,
        mixture_state: None,
        sas_state: None,
    };
    let [formula, name] = ["y ~ 1", "gaussian"].map(str::to_string);
    let mut payload = FittedModelPayload::new(formula, ModelKind::Standard, family, name);
    payload.estimator = estimator;
    payload
}

#[test]
fn estimator_metadata_is_required_and_expectile_tau_is_validated() {
    let payload = gaussian(FittedEstimator::Expectile { tau: 0.9 });
    let mut saved = serde_json::to_value(&payload).expect("a saved model");
    saved.as_object_mut().expect("an object").remove("estimator").expect("the estimator");
    let read = serde_json::from_value::<FittedModelPayload>(saved);
    assert!(read.is_err(), "a model without its estimator was read");

    let wrong = FittedModel::from_payload(gaussian(FittedEstimator::Expectile { tau: 1.0 }));
    let error = wrong.validate_for_persistence().expect_err("no such expectile");
    assert!(error.to_string().contains("strictly in (0, 1)"), "{error}");
}

#[test]
fn expectile_fit_reports_its_estimator_not_the_gaussian_working_family() {
    let name = |estimator| FittedModel::from_payload(gaussian(estimator)).display_family_name();
    assert_eq!(name(FittedEstimator::Expectile { tau: 0.9 }), "Expectile(tau=0.9)");
    let plain = LikelihoodSpec::gaussian_identity();
    assert_eq!(name(FittedEstimator::Likelihood), plain.pretty_name());
}
