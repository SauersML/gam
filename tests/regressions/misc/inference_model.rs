use gam::families::survival::lognormal_kernel::FrailtySpec;
use gam::inference::model::{
    FittedEstimator, FittedFamily, FittedModel, FittedModelPayload,
};
use gam::types::{
    InverseLink, LatentCLogLogState, LikelihoodSpec, LinkComponent, MixtureLinkState,
    ResponseFamily, SasLinkState, StandardLink,
};
use ndarray::array;

#[test]
fn fitted_family_all_variants_round_trip_to_identical_json_bytes() {
    let variants = vec![
        FittedFamily::Standard {
            likelihood: LikelihoodSpec::new(
                ResponseFamily::Binomial,
                InverseLink::Standard(StandardLink::Logit),
            ),
            link: Some(StandardLink::Logit),
            latent_cloglog_state: Some(LatentCLogLogState { latent_sd: 1.25 }),
            mixture_state: Some(MixtureLinkState {
                components: vec![LinkComponent::Probit, LinkComponent::Logit],
                rho: array![0.2],
                pi: array![0.55, 0.45],
            }),
            sas_state: Some(SasLinkState {
                epsilon: 0.1,
                log_delta: -0.2,
                delta: 0.9,
            }),
        },
        FittedFamily::LocationScale {
            likelihood: LikelihoodSpec::gaussian_identity(),
            base_link: Some(InverseLink::Standard(StandardLink::Identity)),
        },
        FittedFamily::MarginalSlope {
            likelihood: LikelihoodSpec::binomial_probit(),
            base_link: InverseLink::Standard(StandardLink::Probit),
            frailty: FrailtySpec::None,
        },
        FittedFamily::Survival {
            likelihood: LikelihoodSpec::royston_parmar(),
            survival_likelihood: Some("aft".to_string()),
            survival_distribution: None,
            frailty: FrailtySpec::None,
        },
        FittedFamily::TransformationNormal {
            likelihood: LikelihoodSpec::gaussian_identity(),
        },
    ];

    for variant in variants {
        let bytes = serde_json::to_vec(&variant)
            .expect("each FittedFamily variant should serialize to JSON bytes");
        let decoded: FittedFamily =
            serde_json::from_slice(&bytes).expect("serialized FittedFamily should deserialize");
        let reencoded =
            serde_json::to_vec(&decoded).expect("deserialized FittedFamily should serialize again");
        assert_eq!(
            bytes, reencoded,
            "each FittedFamily variant should round-trip to the same JSON bytes"
        );
    }
}

#[test]
fn estimator_metadata_is_required_and_expectile_tau_is_validated() {
    let mut payload = FittedModelPayload::new(
        "y ~ 1".to_string(),
        FittedFamily::Standard {
            likelihood: LikelihoodSpec::gaussian_identity(),
            link: Some(StandardLink::Identity),
            latent_cloglog_state: None,
            mixture_state: None,
            sas_state: None,
        },
        "expectile(0.9)".to_string(),
    );
    payload.estimator = FittedEstimator::Expectile { tau: 0.9 };

    let mut encoded = serde_json::to_value(&payload).expect("serialize current payload");
    encoded
        .as_object_mut()
        .expect("payload JSON object")
        .remove("estimator");
    assert!(
        serde_json::from_value::<FittedModelPayload>(encoded).is_err(),
        "v13 must not decode a saved model whose estimator identity is absent"
    );

    payload.estimator = FittedEstimator::Expectile { tau: 1.0 };
    let error = FittedModel::from_payload(payload)
        .validate_for_persistence()
        .expect_err("tau=1 is not an expectile target");
    assert!(error.to_string().contains("strictly in (0, 1)"));
}

/// An expectile fit persists a Gaussian-identity working likelihood, but the
/// family name every surface reports (summary, CLI, Python `family_name`) is
/// the estimator it fitted, read from the saved tag.
#[test]
fn expectile_fit_reports_its_estimator_not_the_gaussian_working_family() {
    let gaussian_standard = || FittedFamily::Standard {
        likelihood: LikelihoodSpec::gaussian_identity(),
        link: Some(StandardLink::Identity),
        latent_cloglog_state: None,
        mixture_state: None,
        sas_state: None,
    };
    let mut payload = FittedModelPayload::new(
        "y ~ 1".to_string(),
        gaussian_standard(),
        "expectile".to_string(),
    );
    payload.estimator = FittedEstimator::Expectile { tau: 0.9 };
    assert_eq!(
        FittedModel::from_payload(payload).display_family_name(),
        "Expectile(tau=0.9)"
    );

    let gaussian = FittedModelPayload::new(
        "y ~ 1".to_string(),
        gaussian_standard(),
        "gaussian".to_string(),
    );
    assert_eq!(
        FittedModel::from_payload(gaussian).display_family_name(),
        LikelihoodSpec::gaussian_identity().pretty_name()
    );
}
