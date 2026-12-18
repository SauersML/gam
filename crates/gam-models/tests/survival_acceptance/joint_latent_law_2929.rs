//! Survival marginal-slope models with two scores (gam#2929). A row's index is `α(q, r) + rᵀz`, and
//! its anchor reads the law of `rᵀz` at the row's covariates. Here the scores are standard normal
//! and their correlation runs from `−0.8` to `0.8` with a covariate `x`, so the variance of `rᵀz`
//! moves with `x` while the pooled covariance stays.

use super::{install, predict_at_training_rows};
use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_math::probability::normal_cdf;
use gam_models::bms::{
    CLOSED_FORM_CERTIFICATE_ALPHA, ClosedFormAnchorResidual, LatentLawConsumed,
    LatentNormalAdequacy, MovingLawArm,
};
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_test_support::calibration::standard_normal_quantile as normal_quantile;
use gam_test_support::rng::TestRng;
use ndarray::{Array1, Array2};

const N: usize = 3_000;
/// Rows of the test that holds a saved law against itself, where their number means nothing.
const FEW: usize = 600;
/// Planted per-score slopes on the probit survival index.
const SLOPES: [f64; 2] = [1.1, 0.9];
/// Marginal probit index at `t = 1`, and its drift per unit `log t`.
const LOCATION_LEVEL: f64 = -1.15;
const LOCATION_TREND: f64 = 0.95;
/// `Corr(z₀, z₁ | x) = 0.8·x` for `x ∈ [−1, 1]`.
const CORRELATION_AMPLITUDE: f64 = 0.8;

fn planted_index(time: f64) -> f64 {
    LOCATION_LEVEL + LOCATION_TREND * time.ln()
}

struct Fixture {
    data: gam_data::EncodedDataset,
    times: Vec<f64>,
    x: Vec<f64>,
    scores: Vec<[f64; 2]>,
    /// The true conditional survival of every subject at its own exit time.
    survival: Vec<f64>,
}

/// The mean of `Φ(−(α + bᵀz))` over the scores' law at `x`. The second score's own
/// innovation is Gaussian and taken in closed form; the first's is averaged by the
/// trapezoid rule over the normal draw that `plant` maps, with a node at zero, where
/// a planted map may bend.
fn marginal_survival(alpha: f64, x: f64, plant: &dyn Fn(f64, f64) -> f64) -> f64 {
    let rho = CORRELATION_AMPLITUDE * x;
    let scale = (1.0 + SLOPES[1] * SLOPES[1] * (1.0 - rho * rho)).sqrt();
    let (mut mass, mut total) = (0.0, 0.0);
    for step in -80..=80 {
        let draw = 0.1 * f64::from(step);
        let weight = (-0.5 * draw * draw).exp();
        mass += weight;
        total += weight * normal_cdf(-(alpha + (SLOPES[0] + rho * SLOPES[1]) * plant(draw, x)) / scale);
    }
    total / mass
}

/// Simulate `S(t | x, z) = Φ(−(α(t, x) + bᵀz))` with the anchor `α(t, x)` that makes
/// the marginal survival `Φ(−q(t))` at every `x`: `q(t)·c(x)` for Gaussian scores.
fn build_fixture(seed: u64) -> Fixture {
    build_fixture_with(N, seed, |e, _| e)
}

/// [`build_fixture`] with the first score's standard-normal innovation mapped
/// through `plant` at its `x`, and the outcome simulated on the scores as planted.
fn build_fixture_with(n: usize, seed: u64, plant: impl Fn(f64, f64) -> f64) -> Fixture {
    let headers = ["time", "event", "x", "x2", "z0", "z1"]
        .iter()
        .map(|name| name.to_string())
        .collect::<Vec<_>>();
    let mut rng = TestRng::new(seed);
    let mut rows = Vec::with_capacity(n);
    let mut times = Vec::with_capacity(n);
    let mut xs = Vec::with_capacity(n);
    let mut scores = Vec::with_capacity(n);
    let mut survival = Vec::with_capacity(n);
    for _ in 0..n {
        let x = 2.0 * rng.unit() - 1.0;
        let radius = (-2.0 * rng.unit().ln()).sqrt();
        let angle = std::f64::consts::TAU * rng.unit();
        let (e0, e1) = (plant(radius * angle.cos(), x), radius * angle.sin());
        let rho = CORRELATION_AMPLITUDE * x;
        let z = [e0, rho * e0 + (1.0 - rho * rho).sqrt() * e1];
        let drive = SLOPES[0] * z[0] + SLOPES[1] * z[1];
        let u = rng.unit().clamp(1e-6, 1.0 - 1e-6);
        // Φ(−η(T)) = u  ⇔  α(T, x) + bᵀz = −Φ⁻¹(u).
        let q = -normal_quantile(marginal_survival(-normal_quantile(u) - drive, x, &plant));
        let event_time = ((q - LOCATION_LEVEL) / LOCATION_TREND).exp();
        let censor = 0.35 + 5.0 * rng.unit();
        let (time, event) = if event_time <= censor {
            (event_time, 1u8)
        } else {
            (censor, 0u8)
        };
        let time = time.clamp(1e-3, 1e3);
        survival.push(if time == event_time {
            u
        } else {
            let marginal = normal_cdf(-planted_index(time));
            let (mut low, mut high) = (-40.0, 40.0);
            for _ in 0..50 {
                let alpha = 0.5 * (low + high);
                if marginal_survival(alpha, x, &plant) > marginal { low = alpha } else { high = alpha }
            }
            normal_cdf(-(0.5 * (low + high) + drive))
        });
        times.push(time);
        xs.push(x);
        scores.push(z);
        rows.push(StringRecord::from(vec![
            time.to_string(),
            event.to_string(),
            x.to_string(),
            (x * x).to_string(),
            z[0].to_string(),
            z[1].to_string(),
        ]));
    }
    let data = encode_recordswith_inferred_schema(headers, rows)
        .expect("encode the #2929 moving-correlation fixture");
    Fixture {
        data,
        times,
        x: xs,
        scores,
        survival,
    }
}

fn config(latent_measure: &str) -> FitConfig {
    FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("z0".to_string()),
        slope_formula: Some("slope(z0, 1) + slope(z1, 1)".to_string()),
        latent_measure: Some(latent_measure.to_string()),
        time_num_internal_knots: 3,
        ..FitConfig::default()
    }
}

struct Fitted {
    /// The slope on each score as recorded.
    slopes: [f64; 2],
    /// The slope on each score in the units the fit solved in,
    /// `(z_k − location_k)/scale_k` (gam#4331); equal to `slopes` for a fit
    /// that keeps the scores as given.
    standardized_slopes: [f64; 2],
    /// `(location_k, scale_k)` of each score's fit units.
    score_units: [(f64, f64); 2],
    exit_index: Vec<f64>,
    pooled_covariance: Array2<f64>,
    marginal_design: Array2<f64>,
    /// The index is anchored on a finite joint law of the scores, not in closed form.
    finite_law: bool,
    latent_law_consumed: LatentLawConsumed,
}

fn fit(data: &gam_data::EncodedDataset, formula: &str, config: &FitConfig) -> Fitted {
    let result = fit_from_formula(formula, data, config).expect("survival marginal-slope fit");
    let FitResult::SurvivalMarginalSlope(fit) = result else {
        panic!("expected a SurvivalMarginalSlope fit result");
    };
    // Two intercept-only slope surfaces: channel k is coefficient k plus the
    // common baseline slope, at every row.
    let slope_design = fit.slope_design.design.to_dense();
    let beta = &fit.fit.blocks[2].beta;
    assert_eq!(slope_design.ncols(), 2, "one intercept column per score surface");
    let standardized_slopes = [
        slope_design[[0, 0]] * beta[0] + fit.baseline_slope,
        slope_design[[0, 1]] * beta[1] + fit.baseline_slope,
    ];
    // A fit anchored on the joint law solves score k in its weighted standard
    // units and records the map on the law (gam#4331); the slope on the score
    // as recorded is the standardized slope over that score's scale.
    let score_units: [(f64, f64); 2] = std::array::from_fn(|k| {
        fit.joint_latent_law
            .as_ref()
            .map_or((0.0, 1.0), |law| (law.score_location[k], law.score_scale[k]))
    });
    let slopes = std::array::from_fn(|k| standardized_slopes[k] / score_units[k].1);
    Fitted {
        slopes,
        standardized_slopes,
        score_units,
        exit_index: fit.fitted_exit_index.to_vec(),
        pooled_covariance: fit.score_covariance.clone(),
        marginal_design: fit.marginal_design.design.to_dense(),
        finite_law: fit.joint_latent_law.as_ref().is_some_and(|law| law.finite.is_some()),
        latent_law_consumed: fit.latent_law_consumed.clone(),
    }
}

/// The data follow the model itself, so `Φ(−q(t))` is the marginal survival at every `x`. A fit on
/// the pooled covariance has one scale for all rows and is wrong. A fit on the joint law, moved by
/// the covariance at the row's covariates, gives each row its survival.
#[test]
fn anchored_joint_law_is_calibrated_where_the_pooled_closed_form_is_not_2929() {
    install();
    let fixture = build_fixture(0x2929_0000_0001);
    // The mean error of the survival, and the standard error of this mean.
    let error = |survival: &dyn Fn(usize) -> f64| {
        let off = |row: usize| (survival(row) - fixture.survival[row]).abs();
        let errors = Array1::from_shape_fn(N, off);
        (errors.sum() / N as f64, errors.std(1.0) / (N as f64).sqrt())
    };

    // Without a covariate in the formula one covariance serves every row. The scores are Gaussian,
    // so the declaration has nothing to warn about.
    let pooled = fit(&fixture.data, "Surv(time, event) ~ 1", &config("standard-normal"));
    assert!(!pooled.finite_law);
    let LatentLawConsumed::DeclaredGaussian { adequacy: None, residual: None, .. } =
        &pooled.latent_law_consumed
    else {
        panic!("Gaussian scores fail the screen: {:?}", pooled.latent_law_consumed);
    };
    let slopes = Array1::from_iter(pooled.slopes);
    let scale = (1.0 + slopes.dot(&pooled.pooled_covariance.dot(&slopes))).sqrt();
    let (wrong, noise) = error(&|row| {
        let [z0, z1] = fixture.scores[row];
        normal_cdf(-(pooled.exit_index[row] * scale + slopes[0] * z0 + slopes[1] * z1))
    });

    let formula = "Surv(time, event) ~ x + x2".to_string();
    let payload = fit_formula_to_payload(formula, &fixture.data, &config("global-empirical"))
        .expect("a model on the joint law");
    let law = payload.survival_marginal_slope_joint_latent_law.as_ref().expect("the joint law");
    // One intercept for each score, in the units the law standardizes that score to (gam#4331).
    let beta = &payload.fit_result.as_ref().expect("a fit").blocks[2].beta;
    let baseline = payload.baseline_slope.expect("a baseline slope");
    assert_eq!(beta.len(), 2);
    for k in 0..2 {
        let slope = (beta[k] + baseline) / law.score_scale[k];
        assert!((slope - SLOPES[k]).abs() < 0.15, "score {k} has the slope {slope}");
    }
    let prediction = predict_at_training_rows(&FittedModel::from_payload(payload), &fixture.data);
    let (anchored, _) = error(&|row| prediction.survival[[row, 0]]);
    eprintln!("mean error of the survival: pooled {wrong:.4} ({noise:.5}), joint law {anchored:.4}");
    assert!(anchored < 0.02, "the survival is off by {anchored}");
    assert!(wrong > 2.0 * anchored && wrong >= 4.0 * noise, "{wrong}, {noise}, {anchored}");
}

/// A Gaussian declaration on K = 2 scores whose first score's innovation is
/// planted through `plant`: the failing ledger and the declaration's excess
/// anchoring loss on the joint law, which the screen's failure makes the fit
/// measure (gam#2926), or, when that loss is beyond its sampling noise, the
/// refusal (gam#2968).
fn declared_on_planted_scores(
    seed: u64,
    plant: impl Fn(f64) -> f64,
) -> Result<
    (
        LatentNormalAdequacy,
        ClosedFormAnchorResidual,
    ),
    String,
> {
    let fixture = build_fixture_with(N, seed, |e, _| plant(e));
    let result = fit_from_formula(
        "Surv(time, event) ~ 1",
        &fixture.data,
        &config("standard-normal"),
    )
    .map_err(|error| error.to_string())?;
    let FitResult::SurvivalMarginalSlope(declared) = result else {
        panic!("expected a SurvivalMarginalSlope fit result");
    };
    let LatentLawConsumed::DeclaredGaussian {
        adequacy: Some(adequacy),
        residual: Some(certificate),
        ..
    } = &declared.latent_law_consumed
    else {
        panic!(
            "a Gaussian declaration on a score planted non-Gaussian must fail the shape screen and \
             record its excess anchoring loss; got {:?}",
            declared.latent_law_consumed
        )
    };
    assert_eq!(
        certificate.anchors,
        2 * N,
        "the declaration's certificate reads every row's exit and entry anchor on the joint law: \
         {certificate:?}"
    );
    let null_sd = (2.0 * certificate.noise_energy * certificate.noise_energy
        / certificate.null_modes)
        .sqrt();
    eprintln!(
        "[2926 declared K=2 planted] D̂ = {:.4}, null sd {null_sd:?}, D̂/null sd {:?}, null tail {:?}",
        certificate.excess_kl,
        certificate.excess_kl / null_sd,
        certificate.null_p_value
    );
    Ok((adequacy.clone(), certificate.clone()))
}

/// gam#2926: lighter tails beyond 1.8σ on the first of K = 2 scores, the bulk
/// untouched, fail the adequacy screen on the score's own kurtosis at n = 3 000,
/// and the declaration's certificate is measured on the joint law. The departure
/// is symmetric, so it moves each anchor only at second order: its anchoring error
/// stays below the estimated law's own sampling error, and the declaration is
/// kept (gam#2968). The screen rejects a departure the anchor does not pay for.
#[test]
fn a_gaussian_declaration_on_lighter_k2_tails_fails_the_screen_and_keeps_its_certificate_2926() {
    install();
    let lighter_tails = |e: f64| {
        if e.abs() > 1.8 {
            e.signum() * (1.8 + 0.5 * (e.abs() - 1.8))
        } else {
            e
        }
    };
    let (adequacy, certificate) = declared_on_planted_scores(0x2929_0000_0005, lighter_tails)
        .unwrap_or_else(|refusal| {
            panic!("a symmetric tail departure must not refuse the declaration: {refusal}")
        });
    eprintln!("[2926 declared K=2 lighter tails] {adequacy:?} | {certificate:?}");
    assert!(
        adequacy.excess_kurtosis.abs() > adequacy.excess_kurtosis_tol,
        "the lighter tails must fail the screen on the score's own kurtosis: {adequacy:?}"
    );
    assert!(
        certificate.residual_energy < certificate.noise_energy && certificate.closed_form_chosen,
        "a symmetric tail departure must leave the anchor within its sampling error: \
         {certificate:?}"
    );
}

/// gam#2926/gam#2968: the first of K = 2 scores stretched by half above +1σ fails
/// the adequacy screen on its own skewness at n = 3 000 and costs the declaration's
/// anchor a positive excess loss on the joint law, but not one beyond that loss's
/// own sampling noise at n = 3 000: the declaration is kept, its certificate
/// recording both.
#[test]
fn a_gaussian_declaration_on_a_mildly_skewed_k2_score_keeps_a_loss_within_noise_2968() {
    install();
    let upper_stretch = |e: f64| if e > 1.0 { 1.0 + 1.5 * (e - 1.0) } else { e };
    let (adequacy, certificate) = declared_on_planted_scores(0x2929_0000_0006, upper_stretch)
        .unwrap_or_else(|refusal| {
            panic!("a loss within its sampling noise must not refuse the declaration: {refusal}")
        });
    eprintln!("[2968 declared K=2 mild skew] {adequacy:?} | {certificate:?}");
    assert!(
        adequacy.skew.abs() > adequacy.skew_tol,
        "the stretched upper tail must fail the screen on the score's own skewness: {adequacy:?}"
    );
    assert!(
        certificate.excess_kl > 0.0
            && !certificate.closed_form_chosen
            && certificate.null_p_value < CLOSED_FORM_CERTIFICATE_ALPHA,
        "a skewed score must cost the declaration's anchor beyond the estimated law's own \
         sampling error: {certificate:?}"
    );
}

/// gam#2968: the upper half of the first of K = 2 scores halved, a skew that moves
/// the bulk of the law and so each anchor at first order, costs the declaration an
/// excess anchoring loss on the joint law beyond its sampling noise at n = 3 000:
/// the declaration is refused, naming the failed ledger. A stretched upper tail is
/// not this test: its loss sits on the few anchors whose far nodes the closed form
/// gives almost no probability, and so does its sampling noise.
#[test]
fn a_gaussian_declaration_on_a_skewed_k2_score_is_refused_beyond_noise_2968() {
    install();
    let upper_half_halved = |e: f64| if e > 0.0 { 0.5 * e } else { e };
    match declared_on_planted_scores(0x2929_0000_0006, upper_half_halved) {
        Ok((adequacy, certificate)) => panic!(
            "a strongly skewed K=2 score must refuse the Gaussian declaration; it was kept with \
             {adequacy:?} | {certificate:?}"
        ),
        Err(refusal) => {
            eprintln!("[2968 declared K=2 skewed] refused: {refusal}");
            assert!(
                refusal.contains("excess anchoring loss is beyond its sampling noise")
                    && refusal.contains("Refused")
                    && refusal.contains("skew"),
                "the declaration must be refused by its anchoring-loss test, naming the failed \
                 ledger: {refusal}"
            );
        }
    }
}

#[test]
fn joint_law_is_persisted_and_replayed_at_prediction_2929() {
    install();
    let fixture = build_fixture_with(FEW, 0x2929_0000_0002, |e, _| e);
    let config = config("global-empirical");
    let formula = "Surv(time, event) ~ x + x2";
    let fitted = fit(&fixture.data, formula, &config);
    assert!(fitted.finite_law);
    let payload = fit_formula_to_payload(formula.to_string(), &fixture.data, &config)
        .expect("fit the anchored K=2 model to a saved payload");
    let law = payload
        .survival_marginal_slope_joint_latent_law
        .clone()
        .expect("the saved K=2 model must carry its joint latent law");
    assert_eq!(law.score_dim, 2);
    let finite = law.finite.as_ref().expect("an estimated law is finite");
    assert_eq!(
        payload.z_columns,
        ["z0", "z1"],
        "the saved K=2 model must name both score columns"
    );

    let json = serde_json::to_string(&payload).expect("serialize the saved payload");
    let reloaded: gam_models::inference::model::FittedModelPayload =
        serde_json::from_str(&json).expect("deserialize the saved payload");
    let prediction = predict_at_training_rows(&FittedModel::from_payload(payload), &fixture.data);
    let replayed = predict_at_training_rows(&FittedModel::from_payload(reloaded), &fixture.data);

    // The anchor of the persisted law in every row's context, by bisection:
    // nodes μ + L(a_i)·ε_m, drive bᵀu_m, root of Σ_m w_m Φ(−(α + d_m)) = Φ(−q̂_i).
    let k = 2;
    let mut factor = Array2::<f64>::zeros((k, k));
    let mut worst_gap = 0.0_f64;
    let mut worst_roundtrip = 0.0_f64;
    for row in 0..FEW {
        match law.conditional.as_ref() {
            Some(model) => model
                .factor_into(fitted.marginal_design.row(row), &mut factor)
                .expect("conditional factor at a training row"),
            None => {
                for i in 0..k {
                    for j in 0..k {
                        factor[[i, j]] = finite.pooled_factor[i][j];
                    }
                }
            }
        }
        let drive: Vec<f64> = finite
            .residual_nodes
            .iter()
            .map(|epsilon| {
                (0..k)
                    .map(|i| {
                        let node = finite.score_mean[i]
                            + (0..=i).map(|j| factor[[i, j]] * epsilon[j]).sum::<f64>();
                        fitted.standardized_slopes[i] * node
                    })
                    .sum::<f64>()
            })
            .collect();
        let target = normal_cdf(-fitted.exit_index[row]);
        let (mut low, mut high) = (-40.0_f64, 40.0_f64);
        for _ in 0..200 {
            let mid = 0.5 * (low + high);
            let survival: f64 = drive
                .iter()
                .zip(finite.weights.iter())
                .map(|(d, w)| w * normal_cdf(-(mid + d)))
                .sum();
            if survival > target {
                low = mid;
            } else {
                high = mid;
            }
        }
        let alpha = 0.5 * (low + high);
        let z = fixture.scores[row];
        // The law's nodes live in the fit's standardized score units, so the
        // row reads each score through the persisted map.
        let expected = alpha
            + (0..k)
                .map(|i| {
                    let (location, scale) = fitted.score_units[i];
                    fitted.standardized_slopes[i] * (z[i] - location) / scale
                })
                .sum::<f64>();
        let saved = prediction.linear_predictor[row];
        worst_gap = worst_gap.max((saved - expected).abs());
        worst_roundtrip = worst_roundtrip.max((saved - replayed.linear_predictor[row]).abs());
        assert!(
            (prediction.survival[[row, 0]] - normal_cdf(-saved)).abs() < 1e-10,
            "row {row}: survival must be Φ(−η̂) with η̂ = {saved}"
        );
    }
    eprintln!(
        "[2929 replay] n={FEW} nodes={} conditional transport={} | max |η̂_saved − anchor of the \
         persisted law| = {worst_gap:.3e} | max |η̂_saved − η̂_json_roundtrip| = {worst_roundtrip:.3e}",
        finite.residual_nodes.len(),
        law.conditional.is_some(),
    );
    assert!(
        law.conditional.is_some(),
        "the moving correlation must reach the persisted law as a conditional transport"
    );
    assert!(
        worst_gap < 1e-6,
        "the saved K=2 model must replay the anchor of its persisted law; worst gap {worst_gap:.3e}"
    );
    assert_eq!(
        worst_roundtrip, 0.0,
        "a JSON round trip of the payload must predict bit for bit what the payload did"
    );
}

/// Scores that count as normal have their index in closed form, `q·√(1 + bᵀΣb) + bᵀz`. The saved
/// model gives it, where one covariance serves every row and where it moves with the covariates.
#[test]
fn normal_scores_are_saved_with_the_covariance_of_each_row_2929() {
    install();
    let fixture = build_fixture_with(FEW, 0x2929_0000_0005, |e, _| e);
    let config = config("standard-normal");
    for (terms, moves) in [("1", false), ("x + x2", true)] {
        let formula = format!("Surv(time, event) ~ {terms}");
        let fitted = fit(&fixture.data, &formula, &config);
        assert!(!fitted.finite_law, "{formula}: normal by declaration");
        let payload = fit_formula_to_payload(formula.clone(), &fixture.data, &config)
            .unwrap_or_else(|error| panic!("{formula}: {error}"));
        assert_eq!(payload.z_columns, ["z0", "z1"]);
        let saved = serde_json::to_string(&payload).expect("a saved model");
        let read = serde_json::from_str(&saved).expect("the model read back");
        let read = FittedModel::from_payload(read);
        let law = read.survival_marginal_slope_joint_latent_law.as_ref().expect("a joint law");
        assert_eq!((law.finite.is_some(), law.conditional.is_some()), (false, moves), "{formula}");
        let predicted = predict_at_training_rows(&read, &fixture.data).linear_predictor;
        let slopes = Array1::from_iter(fitted.slopes);
        for row in 0..FEW {
            let covariance = match &law.conditional {
                None => fitted.pooled_covariance.clone(),
                Some(model) => {
                    let mut factor = Array2::zeros((2, 2));
                    model
                        .factor_into(fitted.marginal_design.row(row), &mut factor)
                        .expect("the row's covariance");
                    factor.dot(&factor.t())
                }
            };
            let scale = (1.0 + slopes.dot(&covariance.dot(&slopes))).sqrt();
            let [z0, z1] = fixture.scores[row];
            let index = fitted.exit_index[row] * scale + slopes[0] * z0 + slopes[1] * z1;
            assert!(
                (predicted[row] - index).abs() <= 1e-9 * (1.0 + index.abs()),
                "{formula}, row {row}: {} against {index}",
                predicted[row]
            );
        }
    }
}

/// gam#2949: the default where a score's conditional mean moves. The first score is
/// recorded as `0.6·x + 0.8·z₀`, so the model simulated on `z₀` is the closed form on
/// the calibrated score, and the certificate must keep it. With the upper half of
/// `z₀` halved the residual is no Gaussian law: the finite joint law is chosen, saved
/// with the first score's map, and read back by prediction.
#[test]
fn the_default_certifies_the_joint_law_a_moving_score_follows_2949() {
    install();
    let formula = "Surv(time, event) ~ x + x2";
    let moving = |seed: u64, plant: &dyn Fn(f64, f64) -> f64| {
        let mut fixture = build_fixture_with(N, seed, plant);
        for row in 0..N {
            fixture.data.values[[row, 4]] = 0.6 * fixture.x[row] + 0.8 * fixture.scores[row][0];
        }
        fixture
    };
    let certified = |consumed: &LatentLawConsumed| match consumed {
        LatentLawConsumed::EstimatedMovingLaw { arm, certificate: Some(certificate), .. } => {
            eprintln!("[2949 K=2] {certificate:?}");
            assert_eq!(*arm, certificate.chosen);
            *arm
        }
        other => panic!("a moving score must be certified on the joint arms; got {other:?}"),
    };

    let gaussian = moving(0x2949_0000_0001, &|e, _| e);
    let fitted = fit(&gaussian.data, formula, &config("auto"));
    assert_eq!(certified(&fitted.latent_law_consumed), MovingLawArm::LocationScaleGaussian);
    for k in 0..2 {
        assert!(
            (fitted.slopes[k] - SLOPES[k]).abs() < 0.15,
            "the slope on calibrated score {k} must recover the planted one; got {:.4} vs {}",
            fitted.slopes[k],
            SLOPES[k]
        );
    }

    let fixture = moving(0x2949_0000_0002, &|e, _| if e > 0.0 { 0.5 * e } else { e });
    let payload = fit_formula_to_payload(formula.to_string(), &fixture.data, &config("auto"))
        .expect("fit the default K=2 model to a saved payload");
    let consumed = payload.latent_law_consumed.as_ref().expect("the saved model records its law");
    assert_eq!(certified(consumed), MovingLawArm::LocationScaleEmpirical);
    let law = payload.survival_marginal_slope_joint_latent_law.as_ref().expect("a joint law");
    assert!(
        law.score_calibrations.first().is_some_and(Option::is_some),
        "the moving score's map travels with the law"
    );
    let saved = serde_json::to_string(&payload).expect("serialize the saved payload");
    let read = serde_json::from_str(&saved).expect("deserialize the saved payload");
    let prediction = predict_at_training_rows(&FittedModel::from_payload(payload), &fixture.data);
    let replayed = predict_at_training_rows(&FittedModel::from_payload(read), &fixture.data);
    assert_eq!(prediction.survival, replayed.survival, "a saved law predicts bit for bit");
    let truth = &fixture.survival;
    let error = (0..N).map(|row| (prediction.survival[[row, 0]] - truth[row]).abs()).sum::<f64>()
        / N as f64;
    eprintln!("[2949 K=2 skewed residual] mean |Ŝ − S| = {error:.4}");
    assert!(error < 0.02, "the saved fit must be calibrated in context; mean |Ŝ − S| = {error:.4}");
}

/// The default on the same scores, each of which passes the screen for a normal law (gam#2926). The
/// fit in closed form is tested on the joint law of the scores, and is kept or solved again on that
/// law as the test says. Both are right about the marginal survival.
#[test]
fn default_on_several_scores_certifies_its_closed_form_on_the_joint_law_2926() {
    install();
    let fixture = build_fixture(0x2929_0000_0004);
    let fit = fit(&fixture.data, "Surv(time, event) ~ x + x2", &config("auto"));
    let (test, solved_again) = match &fit.latent_law_consumed {
        LatentLawConsumed::EstimatedGaussianAdequate { residual: Some(test), .. } => (test, false),
        LatentLawConsumed::EstimatedGlobalByResidual { residual: test, .. } => (test, true),
        other => panic!("no decision: {other:?}"),
    };
    assert_eq!(fit.finite_law, solved_again);
    assert_eq!(test.closed_form_chosen, !solved_again, "{test:?}");
    assert_eq!(test.null_p_value < CLOSED_FORM_CERTIFICATE_ALPHA, solved_again, "{test:?}");
    let error = |(&q, &time): (&f64, &f64)| (normal_cdf(-q) - normal_cdf(-planted_index(time))).abs();
    let error = fit.exit_index.iter().zip(&fixture.times).map(error).sum::<f64>() / N as f64;
    eprintln!("solved again: {solved_again}, mean error of the marginal survival {error:.4}");
    assert!(error < 0.02, "the marginal survival is off by {error}");
}

/// Two per-score configurations refuse at fit entry by name (gam#2938), before
/// any solve: a learned Gaussian frailty, which the likelihood does not
/// identify beside the surfaces' intercepts and constant offset, and a spatial
/// length-scale term in the marginal formula, whose ψ derivatives the fit does
/// not form on the per-score row program.
#[test]
fn per_score_fit_refuses_learned_frailty_and_spatial_marginal_by_name_2929() {
    install();
    let fixture = build_fixture(0x2929_0000_0003);
    let refusal = |formula: &str, config: &FitConfig| -> String {
        match fit_from_formula(formula, &fixture.data, config) {
            Ok(_) => panic!("the per-score fit `{formula}` must refuse, and it fitted"),
            Err(error) => format!("{error:?}"),
        }
    };
    let started = std::time::Instant::now();
    let frailty = FitConfig {
        frailty: gam_models::survival::lognormal_kernel::FrailtySpec::GaussianShift {
            scale: gam_models::survival::lognormal_kernel::FrailtyScale::Learned {
                initial_sigma: 0.5,
            },
        },
        ..config("standard-normal")
    };
    let error = refusal("Surv(time, event) ~ x", &frailty);
    assert!(
        error.contains(
            "a learned Gaussian-shift frailty σ is refused: σ is not identified by the likelihood"
        ),
        "a learned frailty on a per-score slope must refuse by name; got {error}"
    );
    let error = refusal("Surv(time, event) ~ matern(x, x2)", &config("standard-normal"));
    assert!(
        error.contains(
            "spatial length-scale term in the marginal formula of a per-score slope over K=2 \
             scores is refused"
        ),
        "a spatial marginal term on a per-score slope must refuse by name; got {error}"
    );
    eprintln!(
        "[2929 refusals] both per-score refusals fired by name in {:.3}s",
        started.elapsed().as_secs_f64()
    );
}
