//! gam#3724: a saved transformation-normal model's posterior draws come from the constrained
//! posterior the fit persisted, not from a Gaussian re-centred on the published coefficients.
//!
//! A CTN fit's Laplace posterior is `N(c, Σ)` with `c = mode − Σ·∇`, each draw moved to its nearest
//! point of the monotonicity cone `Aβ ≥ b`. The fit persists that law and publishes its mean as its
//! coefficients. Rejection sampling of `N(fit.beta, Σ)` on the cone, which this replaced, applies
//! the cone a second time. So the draws must have the law's mean, to five of their Monte Carlo
//! standard errors, and satisfy the cone.
//!
//! The fixture is the log-normal law of `ctn_transform_tails_2600`: `Y = exp(Z)`
//! gives `h(y) = ln y`, the shape CTN exists for.

use gam::hmc::{NUTS_CHAINS, NutsConfig, PosteriorSampler};
use gam::inference::model::{FittedModel, PredictModelClass};
use gam::inference::model_payload_builders::fit_formula_to_payload;
use gam::sample::sample_saved_model;
use gam::test_support::synthetic::SplitMixNormalRng;
use gam::{FitConfig, encode_recordswith_inferred_schema, init_parallelism};
use ndarray::Array2;

const N: usize = 256;

/// Monte Carlo standard errors allowed between the draw mean and the law's mean, per coordinate
/// (two-sided `P(|Z| > 5) ≈ 5.7e-7`).
const MONTE_CARLO_STANDARD_ERRORS: f64 = 5.0;

#[test]
fn transformation_normal_draws_come_from_the_persisted_constrained_law_3724() {
    init_parallelism();
    let mut rng = SplitMixNormalRng::new(0x3724_C7Du64);
    let y: Vec<f64> = (0..N).map(|_| rng.standard_normal().exp()).collect();
    let headers = vec!["y".to_string()];
    let rows: Vec<csv::StringRecord> = y
        .iter()
        .map(|value| csv::StringRecord::from(vec![format!("{value:.17e}")]))
        .collect();
    let dataset =
        encode_recordswith_inferred_schema(headers, rows).expect("encode the lognormal column");
    let config = FitConfig {
        transformation_normal: true,
        ..FitConfig::default()
    };
    let payload = fit_formula_to_payload("y ~ 1".to_string(), &dataset, &config)
        .expect("intercept-only transformation-normal fit");
    let model = FittedModel::from_payload(payload);
    assert_eq!(
        model.predict_model_class(),
        PredictModelClass::TransformationNormal,
        "the fixture must produce a transformation-normal model"
    );
    let fit = model.unified().expect("a saved CTN model carries its unified fit");
    let (_, law) = fit
        .constrained_law(fit.published_covariance_mode())
        .expect("the law under the covariance the fit publishes");
    let gauge = &fit.geometry.as_ref().expect("fit geometry").coefficient_gauge;
    let law_mean =
        gauge.t_full.dot(&law.posterior_mean().expect("its mean")) + &gauge.affine_shift;

    let frame = Array2::from_shape_fn((N, 1), |(i, _)| y[i]);
    let cfg = NutsConfig {
        n_samples: 1000,
        seed: 3724,
    };
    let draws = sample_saved_model(
        &model,
        frame.view(),
        &dataset.column_map(),
        Some(&dataset.headers),
        &cfg,
    )
    .expect("sample the saved transformation-normal posterior");

    assert_eq!(draws.sampler, PosteriorSampler::Laplace, "independent draws of a Laplace posterior");
    let p = law_mean.len();
    assert_eq!(draws.samples.nrows(), cfg.n_samples * NUTS_CHAINS);
    assert_eq!(draws.samples.ncols(), p);
    assert!(
        draws.samples.iter().all(|value| value.is_finite()),
        "every draw must be finite"
    );
    let monte_carlo_scale = draws.ess.sqrt().recip();
    let n_draws = draws.samples.nrows() as f64;
    for j in 0..p {
        let gap = (draws.posterior_mean[j] - law_mean[j]).abs();
        // Plus the rounding of an `n`-term mean, so a coordinate the gauge
        // fixes (sd 0) is compared at the precision its mean is computed to.
        let bound = MONTE_CARLO_STANDARD_ERRORS * draws.posterior_std[j] * monte_carlo_scale
            + n_draws * f64::EPSILON * law_mean[j].abs();
        println!(
            "[3724] coef {j}: draw mean {:.6e}, law's mean {:.6e}, gap {gap:.3e}, bound \
             {bound:.3e}",
            draws.posterior_mean[j], law_mean[j]
        );
        assert!(
            gap <= bound,
            "coefficient {j}: draw mean {} is {gap:.3e} from the law's mean {}, beyond {MONTE_CARLO_STANDARD_ERRORS} Monte Carlo standard errors \
             ({bound:.3e}; sd {}, ess {})",
            draws.posterior_mean[j],
            law_mean[j],
            draws.posterior_std[j],
            draws.ess
        );
    }
}
