//! The law of the score can move with the covariates. The fit starts with a normal law that
//! has a mean and a variance for each row, and compares it on data that were held out with
//! the residuals of that law and with the scores of similar rows. It takes the simplest law
//! that is within a standard error of the best (#2926).

use super::bms_estimated_latent_law_2926::{Law, settings};
use crate::common::dataset;
use crate::common::covariance::assert_covariance;
use crate::common::marginal_slope::fit;
use gam::FitConfig;
use gam::data::EncodedDataset;
use gam::estimate::{CovarianceDeclined, FitArtifacts};
use gam::families::bms::{
    BernoulliMarginalSlopeFitResult, LatentLawConsumed, LatentMeasureKind, MovingLawArm,
    MovingLawCertificate,
};
use gam::inference::model_payload_builders::fit_formula_to_payload;
use gam::test_support::rng::TestRng;
use gam_math::probability::normal_cdf;
use std::f64::consts::SQRT_2;

const SLOPE: f64 = 0.8;

/// The effects of two more scores, `r1` and `r2`. The mean over them is the model without them.
const MORE: [f64; 2] = [0.3, -0.2];

/// Rows of the model with this law of the score and this risk at the covariates.
fn rows(
    n: usize,
    seed: u64,
    law: fn([f64; 2]) -> Law,
    risk: fn([f64; 2]) -> f64,
) -> EncodedDataset {
    let mut rng = TestRng::new(seed);
    let mut columns = [(); 6].map(|()| Vec::with_capacity(n));
    let spread = (1.0 + MORE[0] * MORE[0] + MORE[1] * MORE[1]).sqrt();
    for _ in 0..n {
        let x = [rng.normal(), rng.normal()];
        let law = law(x);
        let part = usize::from(rng.unit() >= law.0[0][0]);
        let [_, mean, sd] = law.0[part];
        let score = mean + sd * rng.normal();
        let more = [rng.normal(), rng.normal()];
        let eta = spread * (law.anchor(risk(x), SLOPE) + SLOPE * score);
        let probability = normal_cdf(eta + MORE[0] * more[0] + MORE[1] * more[1]);
        let hit = f64::from(rng.unit() < probability);
        let row = [hit, score, x[0], x[1], more[0], more[1]];
        columns.iter_mut().zip(row).for_each(|(column, value)| column.push(value));
    }
    let [y, z, x1, x2, r1, r2] = &columns;
    dataset(&[("y", y), ("z", z), ("x1", x1), ("x2", x2), ("r1", r1), ("r2", r2)])
}

fn normal_law(n: usize) -> EncodedDataset {
    let law = |x: [f64; 2]| Law(vec![[1.0, 0.5 * x[0] + 0.3 * x[1], 0.66_f64.sqrt()]]);
    rows(n, 0x2926_1055_0000_0001, law, |x| -0.5 + 0.4 * x[0] - 0.3 * x[1])
}

fn plain() -> FitConfig {
    settings(None, None)
}

fn with_more_scores() -> FitConfig {
    FitConfig { residual_columns: vec!["r1".to_string(), "r2".to_string()], ..plain() }
}

/// The comparison that chose the law of the fit.
fn comparison(fit: &BernoulliMarginalSlopeFitResult) -> &MovingLawCertificate {
    match &fit.latent_law_consumed {
        LatentLawConsumed::EstimatedMovingLaw { arm, certificate: Some(certificate), .. } => {
            assert_eq!(*arm, certificate.chosen);
            certificate
        }
        other => panic!("the law {} has no comparison", other.label()),
    }
}

/// One normal law for a low covariate, another for a high one, and both between them. The
/// residuals are then not normal, so the fit does not start with the normal law.
#[test]
fn a_law_whose_shape_moves_is_certified_local_2926() {
    let law = |x: [f64; 2]| {
        let upper = normal_cdf(1.5 * x[0]);
        Law(vec![[1.0 - upper, -0.8 + 0.2 * x[0], 0.45], [upper, 1.3 + 0.2 * x[0], 0.35]])
    };
    let data = rows(10_000, 0x2926_5A9E_0000_0001, law, |x| -0.5 + 0.4 * x[0]);
    let fit = fit("y ~ x1", &data, &plain());
    assert_eq!(fit.latent_law_consumed.label(), "estimated-local");
    let measure = &fit.latent_measure;
    assert!(matches!(measure, LatentMeasureKind::LocalEmpirical { .. }), "{measure:?}");
    let certificate = comparison(&fit);
    assert_eq!(certificate.fitted, MovingLawArm::LocationScaleEmpirical);
    let best = (certificate.argmin, certificate.chosen);
    assert_eq!(best, (MovingLawArm::Local, MovingLawArm::Local));
    for score in &certificate.arms {
        if score.arm == MovingLawArm::LocationScaleGaussian {
            assert!(score.adequacy.is_some() && !score.admissible(), "{score:?}");
        }
        assert!(score.arm == MovingLawArm::Local || score.difference > score.row_se, "{score:?}");
    }
}

/// More scores in the model change neither the choice nor the covariance (#2985).
#[test]
fn a_location_scale_law_is_certified_on_its_gaussian_residual_2926() {
    let data = normal_law(10_000);
    for settings in [plain(), with_more_scores()] {
        let fit = fit("y ~ x1 + x2", &data, &settings);
        assert_eq!(fit.latent_law_consumed.label(), "estimated-location-scale-gaussian");
        let measure = &fit.latent_measure;
        assert!(matches!(measure, LatentMeasureKind::StandardNormal), "{measure:?}");
        let certificate = comparison(&fit);
        let normal = MovingLawArm::LocationScaleGaussian;
        assert_eq!((certificate.fitted, certificate.chosen), (normal, normal));
        let local = certificate.arms.iter().find(|score| score.arm == MovingLawArm::Local);
        assert!(local.is_some_and(|score| score.difference > score.row_se), "{local:?}");
        assert_covariance(&fit.fit);
    }
}

/// With more scores the closed form holds for all of them together, and its error is measured
/// there too (#2985).
#[test]
fn the_closed_form_is_certified_with_more_scores_2985() {
    gam::init_parallelism();
    let data = rows(4_000, 2986, |_| Law::normal(), |x| -0.3 + 0.4 * x[0]);
    let [with, without] = [with_more_scores(), plain()].map(|settings| {
        let fit = fit("y ~ x1", &data, &settings);
        assert_covariance(&fit.fit);
        match fit.latent_law_consumed {
            LatentLawConsumed::EstimatedGaussianAdequate { residual: Some(found), .. }
            | LatentLawConsumed::EstimatedGlobalByResidual { residual: found, .. } => found,
            other => panic!("the law {} has no error of the closed form", other.label()),
        }
    });
    // The noise of all anchors is nearly one normal value Z, which adds noise (Z² - 2).
    let noise = SQRT_2 * with.noise_energy.max(without.noise_energy);
    let errors = [with.excess_kl, without.excess_kl];
    let close = (errors[0] - errors[1]).abs() <= noise;
    assert!(close || errors[0].signum() == errors[1].signum(), "{errors:?} with noise {noise}");
    let saved = fit_formula_to_payload("y ~ x1".to_string(), &data, &with_more_scores());
    let law = saved.expect("a saved model").latent_law_consumed.expect("a law of the score");
    law.require_certified("a saved model").expect("a certificate");
}

/// The Hessian is saved, and a reader could make a covariance of it that is too small. So the
/// reason why the fit has none is saved as well (#2718, #2985).
#[test]
fn a_saved_fit_says_why_it_has_no_covariance() {
    let channel = "the basis at the score".to_string();
    for (declined, parts) in [
        (
            CovarianceDeclined::BmsGeneratedRegressorLatentMeasureNotStandardNormal {
                latent_measure: "global-empirical".to_string(),
                unavailable_channel: channel.clone(),
            },
            ["gam#2484", &channel],
        ),
        (
            CovarianceDeclined::BmsGeneratedRegressorResidualRepairChannelUnavailable {
                unavailable_channel: channel.clone(),
            },
            ["gam#2985", "residual repair block"],
        ),
    ] {
        let reason = declined.explain();
        assert!(parts.iter().all(|part| reason.contains(part)), "{reason}");
        let mut artifacts = FitArtifacts::default();
        artifacts.covariance_declined = Some(declined);
        let saved = serde_json::to_string(&artifacts).expect("saved artifacts");
        let read: FitArtifacts = serde_json::from_str(&saved).expect("the artifacts");
        assert_eq!(read.covariance_declined, artifacts.covariance_declined);
    }
}

/// The rows decide which data are held out, and all sums go in their order (#1045).
#[test]
fn the_moving_law_certificate_does_not_depend_on_the_worker_pool_2926() {
    let data = normal_law(3_000);
    let [wide, narrow] = [4, 2].map(|threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("a pool");
        pool.install(|| comparison(&fit("y ~ x1 + x2", &data, &plain())).clone())
    });
    let result = |c: &MovingLawCertificate| (c.argmin, c.chosen, c.rows, c.arms.len());
    assert_eq!(result(&wide), result(&narrow));
    let noise = wide.arms.iter().map(|score| score.row_se).fold(0.0, f64::max);
    for (a, b) in wide.arms.iter().zip(&narrow.arms) {
        assert_eq!(a.arm, b.arm);
        let moved = (a.loss - b.loss).abs().max((a.difference - b.difference).abs());
        assert!(moved <= 1e-6 * noise, "{a:?} is not {b:?}");
    }
}
