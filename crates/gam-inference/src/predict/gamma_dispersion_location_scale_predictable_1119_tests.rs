#![cfg(test)]
//! gam#1119: a location-scale model of a family with a dispersion of its own carries the joint
//! posterior covariance of its two blocks and a total EDF, and predicts from them. The families whose
//! mean and precision are Fisher-orthogonal (Gamma, negative binomial, Tweedie) once assembled
//! neither, so they fitted and could not predict.
//!
//! The mean is `exp(0.5 + 0.6·x)` and, for the first two, the precision is `exp(0.7 + 0.4·cos(2x))`.

use gam_problem::BlockRole;
use gam_models::gamlss::DispersionFamilyKind;
use gam_terms::smooth::build_term_collection_design;
use gam_test_support::reference::pearson;
use crate::predict::test_support::init_parallelism;
use gam_data::encode_recordswith_inferred_schema;
use gam_models::fit_orchestration::{
    DispersionLocationScaleFitResult, FitConfig, FitResult, fit_from_formula,
};
use crate::predict::dispersion_location_scale::DispersionLocationScalePredictor;
use crate::predict::{BandRequest, InferenceCovarianceMode, PredictInput, RowTerms, with_posterior};
use ndarray::{Array1, Array2};

/// Deterministic seeded uniform in [0,1) (Numerical Recipes LCG, high bits).
struct Lcg(u64);
impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    /// Gamma(shape k>0, scale theta) via Marsaglia–Tsang (k>=1) with the
    /// Ahrens–Dieter boost for k<1, off a single reproducible LCG.
    fn gamma(&mut self, k: f64, theta: f64) -> f64 {
        if k < 1.0 {
            let g = self.gamma(k + 1.0, theta);
            let u = self.unit().max(1e-300);
            return g * u.powf(1.0 / k);
        }
        let d = k - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let u1 = self.unit().max(1e-300);
            let u2 = self.unit();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            let v = (1.0 + c * z).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u = self.unit().max(1e-300);
            if u.ln() < 0.5 * z * z + d - d * v + d * v.ln() {
                return d * v * theta;
            }
        }
    }
}

fn mu_true(x: f64) -> f64 {
    (0.5 + 0.6 * x).exp()
}
fn shape_true(x: f64) -> f64 {
    (0.7 + 0.4 * (2.0 * x).cos()).exp()
}

#[test]
fn gamma_dispersion_location_scale_assembles_covariance_and_is_predictable() {
    init_parallelism();
    let mut rng = Lcg(1119);
    let x: Vec<f64> = (0..600).map(|i| -2.0 + 4.0 * f64::from(i) / 599.0).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&x| rng.gamma(shape_true(x), mu_true(x) / shape_true(x)).max(1e-6))
        .collect();
    assert_dispersion_family_predictable("gamma", DispersionFamilyKind::Gamma, &x, &y, mu_true);
}

/// Fits both channels with `s(x)`, so the search over the smoothing parameters needs the joint
/// Hessian too.
fn assert_dispersion_family_predictable(
    family: &str,
    expected_kind: DispersionFamilyKind,
    x: &[f64],
    y: &[f64],
    mu_truth: impl Fn(f64) -> f64,
) {
    let n = x.len();
    assert_eq!(y.len(), n, "one response per row");
    let headers = vec!["x".to_string(), "y".to_string()];
    let records: Vec<csv::StringRecord> = (0..n)
        .map(|i| csv::StringRecord::from(vec![format!("{:.17e}", x[i]), format!("{:.17e}", y[i])]))
        .collect();
    let ds = encode_recordswith_inferred_schema(headers, records).expect("encode dispersion data");
    let col = ds.column_map();
    let x_idx = col["x"];
    let ncols = ds.headers.len();

    let cfg = FitConfig {
        family: Some(family.to_string()),
        noise_formula: Some("s(x, k=8)".to_string()),
        ..FitConfig::default()
    };
    let result =
        fit_from_formula("y ~ s(x, k=8)", &ds, &cfg).expect("gam dispersion location-scale fit");
    let FitResult::DispersionLocationScale(DispersionLocationScaleFitResult { fit, kind }) = result
    else {
        panic!("expected a DispersionLocationScale fit result for family={family}");
    };
    assert_eq!(
        kind, expected_kind,
        "{family} + noise_formula must route to {expected_kind:?}"
    );

    let beta_mu = fit
        .fit
        .block_by_role(BlockRole::Location)
        .expect("location (mean) block present")
        .beta
        .clone();
    let beta_noise = fit
        .fit
        .block_by_role(BlockRole::Scale)
        .expect("scale (log-precision) block present")
        .beta
        .clone();
    let p_mu = beta_mu.len();
    let p_disp = beta_noise.len();
    let p_total = p_mu + p_disp;

    let covariance = fit
        .fit
        .beta_covariance()
        .unwrap_or_else(|| panic!("{family} fit must carry a joint posterior covariance"));
    assert_eq!(
        covariance.dim(),
        (p_total, p_total),
        "{family} joint covariance must span both blocks"
    );
    assert!(
        covariance.iter().all(|v| v.is_finite()),
        "{family} joint covariance must be finite"
    );
    for i in 0..p_total {
        assert!(
            covariance[[i, i]] > 0.0,
            "{family} covariance diagonal entry {i} must be a positive posterior variance"
        );
    }

    let edf_total = fit
        .fit
        .edf_total()
        .unwrap_or_else(|| panic!("{family} dispersion fit must carry a finite total EDF"));
    assert!(
        edf_total.is_finite() && edf_total > 0.0 && edf_total <= p_total as f64 + 1e-6,
        "{family} total EDF must be finite in (0, p_total={p_total}], got {edf_total}"
    );

    let predictor = DispersionLocationScalePredictor {
        beta_mu: beta_mu.clone(),
        beta_noise: beta_noise.clone(),
        likelihood: kind.likelihood_spec(),
    };
    let grid_n = 40usize;
    let grid_x: Vec<f64> = (0..grid_n)
        .map(|i| -1.8 + 3.6 * (i as f64) / (grid_n as f64 - 1.0))
        .collect();
    let mut test_grid = Array2::<f64>::zeros((grid_n, ncols));
    for i in 0..grid_n {
        test_grid[[i, x_idx]] = grid_x[i];
    }
    let mean_design = build_term_collection_design(test_grid.view(), &fit.meanspec_resolved)
        .expect("rebuild mean design at grid");
    let disp_design = build_term_collection_design(test_grid.view(), &fit.noisespec_resolved)
        .expect("rebuild dispersion design at grid");

    let input = PredictInput {
        design: mean_design.design,
        offset: Array1::<f64>::zeros(grid_n),
        design_noise: Some(disp_design.design),
        offset_noise: Some(Array1::<f64>::zeros(grid_n)),
        auxiliary_scalar: None,
        auxiliary_matrix: None,
    };
    let bands = BandRequest {
        level: 0.95,
        covariance: InferenceCovarianceMode::Conditional,
        observation: true,
    };
    let pred = with_posterior(&predictor, &fit.fit, Some(&bands), |posterior| {
        posterior.predict(&input, RowTerms::default())
    })
    .and_then(|prediction| prediction)
    .unwrap_or_else(|error| panic!("a {family} location-scale fit must predict: {error}"));
    let credible = pred.credible.expect("a credible band");
    let observed = pred.observation.expect("an observation band");
    for row in 0..grid_n {
        let mean = pred.mean[row];
        assert!(mean.is_finite() && mean > 0.0, "{family} row {row}: mean {mean}");
        assert!(credible.eta_standard_error[row].is_finite());
        for (lower, upper) in [
            (credible.lower[row], credible.upper[row]),
            (observed.lower[row], observed.upper[row]),
        ] {
            assert!(
                lower <= mean && mean <= upper && upper.is_finite(),
                "{family} row {row}: [{lower}, {upper}] around {mean}"
            );
        }
    }

    let truth_mean: Vec<f64> = grid_x.iter().map(|&xi| mu_truth(xi)).collect();
    let pred_mean: Vec<f64> = pred.mean.to_vec();
    let corr = pearson(&pred_mean, &truth_mean);
    eprintln!(
        "[{family} dispersion predict] n={n} grid={grid_n} edf_total={edf_total:.3} \
         corr(pred,truth)={corr:.4}"
    );
    assert!(
        corr > 0.85,
        "{family} posterior-mean predictions must track the true mean trend: pearson={corr:.4}"
    );
}

#[test]
fn negbin_dispersion_location_scale_assembles_covariance_and_is_predictable() {
    gam_runtime::test_support::install_diagnostic_logger();
    init_parallelism();
    // Heteroscedastic-dispersion NB2: mean exp(0.5 + 0.6 x), varying size θ(x).
    let n = 600usize;
    let mut rng = Lcg(1119);
    let x: Vec<f64> = (0..n)
        .map(|i| -2.0 + 4.0 * (i as f64) / (n as f64 - 1.0))
        .collect();
    // NB2 as a Gamma–Poisson mixture: λ ~ Gamma(shape=θ, scale=μ/θ), y ~ Poisson(λ).
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let mu = mu_true(xi);
            let theta = shape_true(xi); // reuse a strictly positive varying precision
            let lambda = rng.gamma(theta, mu / theta).max(1e-9);
            // Poisson(lambda) via Knuth's product method off the same LCG.
            let l = (-lambda).exp();
            let mut k = 0u32;
            let mut p = 1.0_f64;
            loop {
                p *= rng.unit();
                if p <= l {
                    break;
                }
                k += 1;
                if k > 100_000 {
                    break;
                }
            }
            k as f64
        })
        .collect();
    // The family's one spelling; the `negbin` alias is refused by name (SPEC R25).
    assert_dispersion_family_predictable(
        "negative-binomial",
        DispersionFamilyKind::NegativeBinomial,
        &x,
        &y,
        mu_true,
    );
}

#[test]
fn tweedie_dispersion_location_scale_assembles_covariance_and_is_predictable() {
    init_parallelism();
    // Heteroscedastic-dispersion Tweedie (compound Poisson–Gamma, 1<p<2):
    // mean exp(0.5 + 0.6 x); positive-mass + a genuine point mass at zero.
    let n = 600usize;
    let p = 1.5_f64;
    let mut rng = Lcg(1119);
    let x: Vec<f64> = (0..n)
        .map(|i| -2.0 + 4.0 * (i as f64) / (n as f64 - 1.0))
        .collect();
    // Compound Poisson–Gamma with dispersion φ: N ~ Poisson(μ^{2−p}/(φ(2−p))),
    // jump sizes Gamma(α=(2−p)/(p−1), scale=φ(p−1)μ^{p−1}), y = Σ jumps (0 if N=0).
    let phi = 0.6_f64;
    let two_minus_p = 2.0 - p;
    let p_minus_1 = p - 1.0;
    let alpha = two_minus_p / p_minus_1;
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let mu = mu_true(xi);
            let lambda = mu.powf(two_minus_p) / (phi * two_minus_p);
            // Poisson(lambda) via Knuth.
            let l = (-lambda).exp();
            let mut count = 0u32;
            let mut pp = 1.0_f64;
            loop {
                pp *= rng.unit();
                if pp <= l {
                    break;
                }
                count += 1;
                if count > 100_000 {
                    break;
                }
            }
            if count == 0 {
                0.0
            } else {
                let scale = phi * p_minus_1 * mu.powf(p_minus_1);
                let mut total = 0.0;
                for _ in 0..count {
                    total += rng.gamma(alpha, scale);
                }
                total.max(0.0)
            }
        })
        .collect();
    // An explicit power is required (a893d85bc); fit at the simulated one.
    assert_dispersion_family_predictable(
        &format!("tweedie(p={p})"),
        DispersionFamilyKind::Tweedie { p },
        &x,
        &y,
        mu_true,
    );
}
