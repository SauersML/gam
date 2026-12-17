use gam::generative::{NoiseModel, generativespec_from_predict};
use gam::types::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use gam_predict::PredictResult;
use ndarray::Array1;

#[test]
fn bug_generativespec_from_predict_roundtrip_recovers_response_distribution() {
    let pred = PredictResult {
        eta: Array1::from_vec(vec![0.2, -0.3, 0.7]),
        mean: Array1::from_vec(vec![0.2, -0.3, 0.7]),
    };
    let like = LikelihoodSpec::new(
        ResponseFamily::Gaussian,
        InverseLink::Standard(StandardLink::Identity),
    );
    let spec = generativespec_from_predict(pred, like, Some(0.5), None, false)
        .expect("spec generation should succeed");
    match spec.noise {
        NoiseModel::Gaussian { sigma } => {
            assert!(
                sigma.iter().all(|v| (*v - 0.5).abs() < 1e-12),
                "predict -> generative round-trip should preserve the fitted Gaussian response scale"
            );
        }
        _ => panic!("predict -> generative round-trip should yield Gaussian noise model"),
    }
}
