//! The law of the score can move with the covariates. The fit starts with a normal law that
//! has a mean and a variance for each row, and compares it on data that were held out with
//! the residuals of that law and with the scores of similar rows. It takes the simplest law
//! that is within a standard error of the best (#2926).

use super::bms_estimated_latent_law_2926::{Law, settings};
use crate::common::dataset;
use gam::data::EncodedDataset;
use gam::families::bms::{LatentLawConsumed, LatentMeasureKind, MovingLawArm, MovingLawCertificate};
use gam::test_support::rng::TestRng;
use gam::{FitResult, fit_from_formula};
use gam_math::probability::normal_cdf;

const SLOPE: f64 = 0.8;

/// Rows of the model with this law of the score and this risk at the covariates.
fn rows(
    n: usize,
    seed: u64,
    law: fn([f64; 2]) -> Law,
    risk: fn([f64; 2]) -> f64,
) -> EncodedDataset {
    let mut rng = TestRng::new(seed);
    let [mut x1, mut x2, mut z, mut y] = [(); 4].map(|()| Vec::with_capacity(n));
    for _ in 0..n {
        let x = [rng.normal(), rng.normal()];
        let law = law(x);
        let part = usize::from(rng.unit() >= law.0[0][0]);
        let [_, mean, sd] = law.0[part];
        let score = mean + sd * rng.normal();
        x1.push(x[0]);
        x2.push(x[1]);
        z.push(score);
        let probability = normal_cdf(law.anchor(risk(x), SLOPE) + SLOPE * score);
        y.push(f64::from(rng.unit() < probability));
    }
    dataset(&[("y", &y), ("z", &z), ("x1", &x1), ("x2", &x2)])
}

fn normal_law(n: usize) -> EncodedDataset {
    let law = |x: [f64; 2]| Law(vec![[1.0, 0.5 * x[0] + 0.3 * x[1], 0.66_f64.sqrt()]]);
    rows(n, 0x2926_1055_0000_0001, law, |x| -0.5 + 0.4 * x[0] - 0.3 * x[1])
}

/// The name and the points of the law that the fit used, and the comparison.
fn fit(
    formula: &str,
    data: &EncodedDataset,
) -> (&'static str, LatentMeasureKind, MovingLawCertificate) {
    let fit = match fit_from_formula(formula, data, &settings(None, None)) {
        Ok(FitResult::BernoulliMarginalSlope(fit)) => fit,
        Ok(_) => panic!("not a marginal-slope fit"),
        Err(error) => panic!("{error}"),
    };
    let name = fit.latent_law_consumed.label();
    match fit.latent_law_consumed {
        LatentLawConsumed::EstimatedMovingLaw { arm, certificate: Some(certificate), .. } => {
            assert_eq!(arm, certificate.chosen);
            (name, fit.latent_measure, certificate)
        }
        _ => panic!("the law {name} has no comparison"),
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
    let (name, measure, certificate) = fit("y ~ x1", &data);
    assert_eq!(name, "estimated-local");
    assert!(matches!(measure, LatentMeasureKind::LocalEmpirical { .. }), "{measure:?}");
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

#[test]
fn a_location_scale_law_is_certified_on_its_gaussian_residual_2926() {
    let (name, measure, certificate) = fit("y ~ x1 + x2", &normal_law(10_000));
    assert_eq!(name, "estimated-location-scale-gaussian");
    assert!(matches!(measure, LatentMeasureKind::StandardNormal), "{measure:?}");
    let normal = MovingLawArm::LocationScaleGaussian;
    assert_eq!((certificate.fitted, certificate.chosen), (normal, normal));
    let local = certificate.arms.iter().find(|score| score.arm == MovingLawArm::Local);
    assert!(local.is_some_and(|score| score.difference > score.row_se), "{local:?}");
}

/// The rows decide which data are held out, and all sums go in their order (#1045).
#[test]
fn the_moving_law_certificate_does_not_depend_on_the_worker_pool_2926() {
    let data = normal_law(3_000);
    let [wide, narrow] = [4, 2].map(|threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("a pool");
        pool.install(|| fit("y ~ x1 + x2", &data).2)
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
