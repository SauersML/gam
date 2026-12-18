#![cfg(test)]
//! Binomial fits of separated, nearly separated and rare-event data must fit, not fail.
//!
//! A flat prior on the unpenalized block of `y ~ s(x)` (the intercept and the smooth's linear
//! null-space direction) gives an improper posterior as soon as that block admits a
//! (quasi-)separating direction, and the null-space shrinkage ridge does not cure it: REML drives
//! the ridge's λ to 0 along the separating direction. The Jeffreys (Firth) prior makes the
//! posterior proper. It is armed before the first solve where the realized design certifies
//! separation (#3129), quasi-complete separation along a null-space direction included, and for
//! every binomial link that `LikelihoodSpec::supports_firth` names.
//!
//! Each of these stopped one of the fits below, and only here is it seen in a whole fit:
//! - Weights `μ(1−μ)` near zero on the saturated rows left the outer search on a flat valley at
//!   `|g| ≈ 54`, evaluating the criterion hundreds of times (#1762).
//! - A converged, well-penalized fit was called unstable because its `η` separates the classes,
//!   which on such data the correct fit does (#2273).
//! - The Jeffreys curvature was missing from the solves of the non-canonical links, which then
//!   contracted linearly (#2273).
//! - `μ` rounds to 1 (cloglog at `η ≈ 3.62`, probit at `η ≈ 8.29`), and a variance built from `μ`
//!   alone is zero there; `V⁴` underflows at `V = 2.9e-84` (#2273).

use super::fit_from_formula;
use super::request::{FitConfig, FitResult, StandardFitResult};
use gam_data::EncodedDataset;
use gam_problem::jeffreys_arming::JeffreysArmingEvidence;
use ndarray::Array1;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Uniform};

/// The certified fit of `formula` to rows of `(x, y)`. A search that stalls is a typed error, so
/// the fit existing at all is the proof of convergence.
fn fit(data: &EncodedDataset, family: &str, formula: &str, firth: bool) -> StandardFitResult {
    let config = FitConfig { family: Some(family.to_string()), firth, ..FitConfig::default() };
    let rows = data.values.nrows();
    match fit_from_formula(formula, data, &config) {
        Ok(FitResult::Standard(result)) => result,
        Ok(_) => panic!("{formula}: expected a standard fit"),
        Err(error) => panic!("{family}, {formula}, {rows} rows, firth={firth}: {error}"),
    }
}

/// `n` rows with `x ~ U(-1, 1)` and `logit P(y = 1) = slope·x`.
fn nearly_separated(n: usize, slope: f64) -> EncodedDataset {
    let mut rng = StdRng::seed_from_u64(7);
    let covariate = Uniform::new(-1.0_f64, 1.0).unwrap();
    let unit = Uniform::new(0.0_f64, 1.0).unwrap();
    EncodedDataset::from_rows(
        ["x", "y"],
        (0..n).map(|_| {
            let x = covariate.sample(&mut rng);
            let p = 1.0 / (1.0 + (-slope * x).exp());
            [x, f64::from(unit.sample(&mut rng) < p)]
        }),
    )
}

/// About 6 % (slope 12) and 4 % (slope 16) of the rows lie on the other side of `x = 0`. The
/// search ends at a stationary point, and by its work: a healthy fit needs a few dozen criterion
/// evaluations, the stall of #1762 hundreds.
#[test]
fn near_separation_converges_without_a_stall_1762() {
    for slope in [12.0, 16.0] {
        let fit = fit(&nearly_separated(800, slope), "binomial", "y ~ s(x)", false).fit;
        let gradient = fit.outer_gradient_norm.expect("a searched fit reports its gradient");
        assert!(gradient < 5.0, "slope {slope}: |g| = {gradient:.3e}");
        assert!(fit.outer_cost_evals <= 120, "slope {slope}: {} evaluations", fit.outer_cost_evals);
    }
}

/// `n/2` rows of class 0 at `x = 1.0, 1.1, …` and `n/2` of class 1 at `x = 10.0, 10.1, …`. There
/// is a gap between the classes only for `n < 182`; at `n = 400` they share `[10, 20.9]` and the
/// maximum likelihood is finite.
fn two_runs(n: usize) -> EncodedDataset {
    let run = |start: f64, class: f64| {
        (0..n / 2).map(move |i| [start + 0.1 * i as f64, class])
    };
    EncodedDataset::from_rows(["x", "y"], run(1.0, 0.0).chain(run(10.0, 1.0)))
}

/// The estimator is a function of the data (#3129): a separated design is fitted under the
/// Jeffreys prior from the first solve, with the certificate as the recorded reason unless the
/// caller asked for the prior, and an overlapping design keeps the flat prior. The failures of
/// #2273 came and went with `n`, so each size of the report is fitted.
#[test]
fn exact_separation_is_fitted_under_the_jeffreys_prior_2273() {
    let sweeps: [(&str, bool, &[usize]); 5] = [
        ("y ~ x", false, &[6, 10, 20, 30, 40, 60, 80, 100, 150, 400]),
        ("y ~ x", true, &[40]),
        ("y ~ s(x)", false, &[40, 60, 80, 100]),
        ("y ~ x + link(type=probit)", false, &[6, 10, 40, 100]),
        ("y ~ x + link(type=cloglog)", false, &[6, 10, 40, 100]),
    ];
    for (formula, firth, sizes) in sweeps {
        for &n in sizes {
            let fit = fit(&two_runs(n), "binomial", formula, firth).fit;
            let label = format!("{formula}, n={n}, firth={firth}");
            let edf = fit.edf_total().expect("the fit has degrees of freedom");
            assert!(edf.is_finite() && edf > 0.0, "{label}: edf {edf}");
            let separated = n < 182;
            assert_eq!(fit.artifacts.firth_bias_reduction, firth || separated, "{label}: prior");
            let evidence = &fit.artifacts.jeffreys_arming_evidence;
            assert_eq!(evidence.is_some(), separated && !firth, "{label}: {evidence:?}");
        }
    }
}

/// Coefficients, their standard errors and the fitted means of a proper posterior are finite, and
/// the means lie inside `(0, 1)`.
#[test]
fn separated_and_rare_event_smooths_have_a_proper_posterior() {
    let step = |x: f64| f64::from(x > 0.5);
    let grid = |n: usize| (0..n).map(move |i| i as f64 / (n - 1) as f64);
    let table = |rows: Vec<[f64; 2]>| EncodedDataset::from_rows(["x", "y"], rows);
    let separated = table(grid(200).map(|x| [x, step(x)]).collect());
    // The rows tied at x = 0.5 alternate between the classes, so the separating hyperplane passes
    // through rows of both. No strict separator certifies this table: under a flat prior the ridge
    // of the null space ends at λ = 0 with |η| near 50.
    let quasi_separated = table(
        (0..198)
            .map(|i| {
                let x = (i % 11) as f64 / 10.0;
                [x, if i % 11 == 5 { f64::from(i / 11 % 2 == 0) } else { step(x) }]
            })
            .collect(),
    );
    let rare = table(
        grid(1000)
            .enumerate()
            .map(|(i, x)| [x, f64::from(matches!(i, 137 | 512 | 871))])
            .collect(),
    );
    for (label, data, firth) in [
        ("separated", &separated, false),
        ("quasi-separated", &quasi_separated, false),
        ("quasi-separated, firth", &quasi_separated, true),
        ("rare events", &rare, false),
    ] {
        let StandardFitResult { fit, design, .. } = fit(data, "binomial", "y ~ s(x)", firth);
        assert!(fit.beta.iter().all(|b| b.is_finite()), "{label}: {:?}", fit.beta);
        let errors = fit.beta_standard_errors().expect("a fit has a posterior covariance");
        assert!(errors.iter().all(|s| s.is_finite()), "{label}: {errors:?}");
        for eta in design.design.matrixvectormultiply(&fit.beta) {
            let mean = 1.0 / (1.0 + (-eta).exp());
            assert!(eta.is_finite() && mean > 0.0 && mean < 1.0, "{label}: η={eta} μ={mean}");
        }
    }
}

/// None of the 20 rows with `z = 1` has an event, and most others have. The maximum likelihood of
/// that coefficient is minus infinity, and the fit without a prior stopped somewhere on the way
/// there. Counting half a row more in each cell, as the prior does, puts it near −4.
#[test]
fn a_level_without_events_is_fitted_under_the_jeffreys_prior() {
    let data = EncodedDataset::from_rows(
        ["x", "z", "y"],
        (0..200).map(|i| {
            let level = i % 10 == 3;
            let x = 2.0 * (f64::from(i + 1) * 2.0_f64.sqrt()).fract() - 1.0;
            [x, f64::from(level), f64::from(!level && i % 2 == 0)]
        }),
    );
    let fit = fit(&data, "binomial", "y ~ x + z", false).fit;
    assert!(fit.artifacts.firth_bias_reduction);
    let reason = &fit.artifacts.jeffreys_arming_evidence;
    let named = matches!(
        reason,
        Some(JeffreysArmingEvidence::PrefitLinearSeparation { column_indices })
            if column_indices[..] == [2]
    );
    assert!(named, "{reason:?}");
    let error = fit.beta_standard_errors().expect("a fit has a posterior covariance")[2];
    assert!((-6.0..-1.0).contains(&fit.beta[2]), "{} ± {error}", fit.beta[2]);
    assert!(error > 0.0 && error < 4.0, "{} ± {error}", fit.beta[2]);
}

/// The Jeffreys prior moves the estimate of a Firth fit, but its tests are about the data. They
/// read the score of the likelihood, which is formed here from the response alone.
#[test]
fn the_tests_of_a_firth_fit_read_the_score_of_the_likelihood() {
    let n = 120;
    let ys = Array1::from_shape_fn(n, |i| f64::from(i % 7 == 0));
    let data = EncodedDataset::from_rows(
        ["x", "y"],
        (0..n).map(|i| [(i as f64 + 0.5) / n as f64, ys[i]]),
    );
    for family in ["binomial", "binomial(probit)"] {
        let StandardFitResult { fit, design, resolvedspec, .. } =
            fit(&data, family, "y ~ s(x, k=5)", true);
        let state = fit.artifacts.pirls.as_ref().expect("row state");
        let score = Array1::from_shape_fn(n, |i| {
            let eta = state.final_eta[i];
            if family == "binomial" {
                return ys[i] - 1.0 / (1.0 + (-eta).exp());
            }
            let mean = gam_math::probability::normal_cdf(eta);
            gam_math::probability::normal_pdf(eta) * (ys[i] - mean) / (mean * (1.0 - mean))
        });
        // Without a prior that moves the score there is nothing to tell apart.
        let working = &state.solveweights * &(&state.solveworking_response - &state.final_eta);
        let moved = (&working - &score).iter().fold(0.0_f64, |worst, v| worst.max(v.abs()));
        assert!(moved > 1e-3, "{family}: the prior moves no row's score by more than {moved:e}");

        let expected = design.design.transpose_vector_multiply(&score);
        let model = fit.artifacts.working_model.as_ref().expect("working model");
        for (got, want) in model.gradient.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-8, "{family}: {got} against {want}");
        }

        // The basis check of the same fit, had the solve carried no prior at this predictor.
        let mut plain = fit.clone();
        let state = plain.artifacts.pirls.as_mut().expect("row state");
        let response = &state.final_eta + &(&score / &state.solveweights);
        state.solveworking_response = response.into_shared();
        state.firth = gam_solve::pirls::FirthDiagnostics::Inactive;
        let ones = Array1::ones(n);
        let statistic = |fit| {
            let rows = super::drivers::basis_adequacy_report(
                data.values.view(),
                &design,
                &resolvedspec,
                fit,
                // No canonical family, so that the logit fit is tested at the fit too.
                &super::drivers::BasisAdequacyResponse {
                    y: ys.view(),
                    prior_weights: ones.view(),
                    canonical_family: None,
                },
            );
            rows[0].statistic.unwrap_or_else(|| panic!("{family}: {:?}", rows[0]))
        };
        let (got, want) = (statistic(&fit), statistic(&plain));
        assert!((got - want).abs() < 1e-8 * want.max(1.0), "{family}: {got} against {want}");
    }
}
