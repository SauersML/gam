//! Survival with a covariate in the baseline and a slope on the score that is constant over time.
//! Every such fit was once refused: its criterion had one value alone and another beside its
//! derivatives (#2930).

use super::search_derivatives::fit_with_derivatives;
use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_math::probability::normal_cdf;
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use gam_models::survival::lognormal_kernel::{FrailtyScale, FrailtySpec};
use gam_models::survival::marginal_slope::SurvivalMarginalSlopeFitResult;
use gam_solve::model_types::{CurvatureAdmissibility, CurvatureEvidence};
use gam_test_support::calibration::standard_normal_quantile as normal_quantile;
use gam_test_support::rng::TestRng;

const SLOPE: f64 = 0.85;

/// When `Φ(−q)` survive in a population whose survival is `exp(−(t/λ)^k)`. A Weibull baseline holds
/// this one at a finite point. One that is linear in `log t` it reaches only in the limit
/// `k → 0`, and the search has no optimum there (#2969).
fn weibull_time(q: f64) -> f64 {
    let (log_scale, log_shape) = (1.202_f64, 0.516_f64);
    log_scale.exp() * (-normal_cdf(-q).ln()).powf((-log_shape).exp())
}

fn table(rows: impl Iterator<Item = [f64; 4]>) -> EncodedDataset {
    let records = rows
        .map(|row| StringRecord::from(row.map(|value| value.to_string()).to_vec()))
        .collect();
    let names = ["time", "event", "z", "x"].map(str::to_string).to_vec();
    encode_recordswith_inferred_schema(names, records).expect("a table")
}

/// 800 rows of the model itself, with a normal score.
fn cohort() -> EncodedDataset {
    let mut rng = TestRng::new(0x2930_0000_0001);
    table((0..800).map(|_| {
        let (z, x) = (rng.normal(), rng.normal());
        let index = -normal_quantile(rng.unit().clamp(1e-6, 1.0 - 1e-6));
        let q = (index - SLOPE * z) / (1.0 + SLOPE * SLOPE).sqrt();
        let (death, end) = (weibull_time(q - 0.4 * x), 0.35 + 5.0 * rng.unit());
        [death.min(end).clamp(1e-3, 1e3), f64::from(death <= end), z, x]
    }))
}

fn config(baseline: &str) -> FitConfig {
    FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        slope_formula: Some("1".to_string()),
        z_column: Some("z".to_string()),
        latent_measure: Some("gaussian".to_string()),
        baseline_target: baseline.to_string(),
        time_num_internal_knots: 3,
        ..FitConfig::default()
    }
}

fn fit(
    terms: &str,
    data: &EncodedDataset,
    config: &FitConfig,
) -> Result<SurvivalMarginalSlopeFitResult, String> {
    match fit_from_formula(&format!("Surv(time, event) ~ {terms}"), data, config) {
        Ok(FitResult::SurvivalMarginalSlope(fit)) => Ok(fit),
        Ok(_) => panic!("{terms}: another kind of fit"),
        Err(error) => Err(format!("{terms} over a {} baseline: {error}", config.baseline_target)),
    }
}

fn slope(fit: &SurvivalMarginalSlopeFitResult) -> f64 {
    fit.slope_design.design.to_dense().row(0).dot(&fit.fit.blocks[2].beta) + fit.baseline_slope
}

/// The parameters of a Weibull baseline are searched for beside the strengths, and a linear one has
/// none. Both searches start with the likelihood alone, and nothing here separates the events, so
/// neither may end with the Jeffreys prior (#2995).
#[test]
fn a_constant_slope_is_found_beside_covariates_2930() {
    super::install();
    let data = cohort();
    for (baseline, terms) in [("weibull", "x"), ("weibull", "s(x, k=5)"), ("linear", "x")] {
        let what = format!("{terms} over a {baseline} baseline");
        let fit = fit(terms, &data, &config(baseline)).unwrap_or_else(|error| panic!("{error}"));
        let slope = slope(&fit);
        assert!((slope - SLOPE).abs() < 0.25, "{what}: a slope of {slope}, not {SLOPE}");
        let evidence = &fit.fit.artifacts.jeffreys_arming_evidence;
        assert!(evidence.is_none(), "{what}: {evidence:?}");
    }
}

/// Every time is the one that `q(t) = −z` gives, so a steeper slope fits all rows better, up to
/// where the time block no longer has that curve. That takes a slope of thousands, and there the
/// fit has its optimum (#4592).
#[test]
fn rows_that_a_score_orders_completely_have_a_steep_slope_3467() {
    super::install();
    let mut rng = TestRng::new(0x3467_0000_0001);
    let data = table((0..400).map(|_| {
        let (z, x) = (rng.normal(), rng.normal());
        [weibull_time(-z).clamp(1e-3, 1e3), 1.0, z, x]
    }));
    let slope = slope(&fit("x", &data, &config("weibull")).expect("a fit"));
    assert!(slope > 1e3, "the rows are fitted ever better by a steeper slope, got {slope}");
}

/// The likelihood has the spread `σ` of a frailty only in a product with the slope, which is free.
/// The search once ran along the curve on which they balance (#2938).
#[test]
fn a_learned_frailty_beside_a_constant_slope_is_refused_by_name_2945() {
    super::install();
    let scale = FrailtyScale::Learned { initial_sigma: 0.5 };
    let config =
        FitConfig { frailty: FrailtySpec::GaussianShift { scale }, ..config("weibull") };
    let refusal = fit("x", &cohort(), &config).err().expect("a refusal");
    let said = "a learned Gaussian-shift frailty σ is refused: σ is not identified";
    assert!(refusal.contains(said), "{refusal}");
}

/// The Jeffreys prior is priced with the same curvature for a value alone and beside its
/// derivatives, and its part moves with the baseline (#2945). The fit then knows that it ends at a
/// minimum.
#[test]
fn the_search_for_a_weibull_baseline_has_its_derivatives_2930_2945() {
    super::install();
    let formula = "Surv(time, event) ~ x";
    let fit = fit_with_derivatives(formula, &cohort(), &config("weibull"), 1, |layout| {
        vec![("the start", layout.seed.clone()), ("beside the start", &layout.seed + 0.5)]
    });
    let certificate = fit.fit.convergence_evidence().outer_certificate().expect("a certificate");
    assert!(certificate.is_stationary(), "{certificate:?}");
    assert_eq!(certificate.curvature, CurvatureEvidence::Measured { psd: true });
    let verdict = certificate.curvature_verdict();
    assert!(matches!(verdict, CurvatureAdmissibility::Admissible), "{verdict}");
}
