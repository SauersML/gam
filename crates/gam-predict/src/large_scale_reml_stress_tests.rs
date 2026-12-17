#![cfg(test)]
//! Coverage of the intervals of an anisotropic Duchon smooth of principal components:
//! simulated rows, a mean function in the span of the smooth, and the share of held-out
//! points inside the nominal 95 % interval, pooled over independent simulations.

use gam_models::fit_orchestration::drivers::fit_term_collection_forspec;
use crate::{
    BandRequest, InferenceCovarianceMode, IntervalReference, PosteriorPrediction, RowTerms,
    predict_gam_posterior,
};
use gam_problem::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use faer::Side;
use gam_linalg::faer_ndarray::FaerEigh;
use gam_solve::estimate::{FitOptions, UnifiedFitResult};
use gam_solve::model_types::SmoothingCorrectionMethod;
use gam_terms::basis::{
    CenterStrategy, DuchonBasisSpec, DuchonNullspaceOrder, DuchonOperatorPenaltySpec,
};
use gam_terms::smooth::{
    ShapeConstraint, SmoothBasisSpec, SmoothTermSpec, TermCollectionSpec,
    build_term_collection_design, freeze_term_collection_from_design,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

const NOISE_SD: f64 = 0.30;
const SEED_BASE: u64 = 0xB10B_0001_0001_0001;
// The coverage claim is a POOLED statistic: every per-row interval from every
// sim is aggregated into one `total_in / total_pts` fraction. With
// `N_COVERAGE_SIMS × N_COVERAGE_HOLDOUT` = 8 × 400 = 3200 pooled points, the
// empirical-coverage standard error is √(0.95·0.05/3200) ≈ 0.004, so the
// `coverage > 0.85` bound (true coverage ≈ 0.95) keeps a >20·SE margin. Reduced
// from 20 to 8 sims to keep this test under the 300s nextest SLOW budget; the
// pooled coverage estimate stays tight and the assertion is unchanged.
const N_COVERAGE_SIMS: usize = 8;
const N_COVERAGE_TRAIN: usize = 4_000;
const N_COVERAGE_HOLDOUT: usize = 400;
const K_COVERAGE: usize = 80;
const PC_DIM_COVERAGE: usize = 4;

/// The nominal level every interval here is built at. Its two-sided multiplier
/// is the fit's own interval reference, `IntervalReference::of_fit` (Student-t
/// on `n − edf` for this estimated-scale Gaussian fit, since 698df1148d), read
/// once per replicate. So the published interval, the widths the test reads
/// back from it and the intervals it builds itself use one multiplier at one
/// level, and the multiplier cannot drift from the one `predict()` uses.
const NOMINAL_COVERAGE: f64 = 0.95;

/// False-alarm budget for the two-sided coverage band, in standard errors of
/// the coverage estimate. It is not a tolerance on the statistics — the target
/// is `NOMINAL_COVERAGE` exactly and the standard error is computed from the
/// run — it is the rate at which a correctly calibrated fit is allowed to fail
/// this gate by chance, which at two-sided 3σ is 0.27% of runs.
const COVERAGE_BAND_SIGMAS: f64 = 3.0;

fn gaussian_identity_likelihood() -> LikelihoodSpec {
    LikelihoodSpec::new(
        ResponseFamily::Gaussian,
        InverseLink::Standard(StandardLink::Identity),
    )
}

// ─── Synthetic large-scale simulator ────────────────────────────────────────

/// Smooth ground-truth function on PC coordinates. Used both for
/// generating `y` and for evaluating reconstruction error.
///
/// The functional form mirrors the pipeline contract in
/// `production_pipeline_spec.md` and `large_scale_sim.py`: a sum of a
/// linear PC trend, a radial bump centered near the origin, and a
/// sinusoid on PC0. It is smooth, bounded, and not separable into
/// per-axis pieces — all properties an anisotropic Duchon smooth
/// should be able to track.
fn truth(row: &[f64]) -> f64 {
    let mut linear = 0.0;
    let coefs = [0.55, -0.40, 0.30, 0.20, -0.15, 0.10];
    for (j, &xj) in row.iter().enumerate() {
        if j < coefs.len() {
            linear += coefs[j] * xj;
        }
    }
    let mut dist2 = 0.0;
    for (j, &xj) in row.iter().enumerate() {
        let cj = match j {
            0 => 0.30,
            1 => -0.20,
            2 => 0.10,
            _ => 0.0,
        };
        let d = xj - cj;
        dist2 += d * d;
    }
    let radial_bump = 1.0 * (-dist2 / (2.0 * 0.8 * 0.8)).exp();
    let sinusoid = 0.4 * (std::f64::consts::PI * row[0]).sin();
    linear + radial_bump + sinusoid
}

/// Generate `(X, y, y_true)` with PC coordinates sampled iid from
/// the standard normal and `y = truth(X) + N(0, NOISE_SD²)`.
fn simulate(n: usize, pc_dim: usize, seed: u64) -> (Array2<f64>, Array1<f64>, Array1<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).expect("normal params must be valid");
    let noise = Normal::new(0.0, NOISE_SD).expect("noise params must be valid");

    let mut x = Array2::<f64>::zeros((n, pc_dim));
    let mut y = Array1::<f64>::zeros(n);
    let mut y_true = Array1::<f64>::zeros(n);
    for i in 0..n {
        let mut row = vec![0.0_f64; pc_dim];
        for j in 0..pc_dim {
            let v = normal.sample(&mut rng);
            x[[i, j]] = v;
            row[j] = v;
        }
        let f = truth(&row);
        y_true[i] = f;
        y[i] = f + noise.sample(&mut rng);
    }
    (x, y, y_true)
}

/// Length scale of the hybrid (Matérn-blended) Duchon kernel.
const HYBRID_LENGTH_SCALE: f64 = 1.0;

/// Build the anisotropic-hybrid Duchon term spec used throughout the
/// test.
fn duchon_aniso_pc_spec(name: &str, pc_dim: usize, k_centers: usize) -> TermCollectionSpec {
    // The smallest power whose kernel has the first derivatives that the default
    // penalties need: 2·(2 + power) > pc_dim + 1.
    let power = (pc_dim - 1) / 2;
    TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: name.to_string(),
            basis: SmoothBasisSpec::Duchon {
                feature_cols: (0..pc_dim).collect(),
                spec: DuchonBasisSpec {
                    radial_reparam: None,
                    center_strategy: CenterStrategy::FarthestPoint {
                        num_centers: k_centers,
                    },
                    // Hybrid Duchon — required for aniso_log_scales.
                    length_scale: Some(gam_terms::basis::MaternLengthScale::auto_resolved(HYBRID_LENGTH_SCALE)),
                    power: power as f64,
                    nullspace_order: DuchonNullspaceOrder::Linear,
                    identifiability: gam_terms::basis::SpatialIdentifiability::default(),
                    aniso_log_scales: Some(vec![0.0; pc_dim]),
                    operator_penalties: DuchonOperatorPenaltySpec::default(),

                    periodic: None,
                    boundary: gam_terms::basis::OneDimensionalBoundary::Open,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    }
}

fn fit_options() -> FitOptions {
    FitOptions {
        tol: 1e-5,
        ..FitOptions::default()
    }
}

fn gaussian_identity_posterior(
    design: ArrayView2<'_, f64>,
    fit: &UnifiedFitResult,
    offset: ArrayView1<'_, f64>,
    confidence_level: Option<f64>,
) -> PosteriorPrediction {
    let bands = confidence_level.map(|level| BandRequest {
        level,
        covariance: InferenceCovarianceMode::SmoothingCorrected,
        observation: false,
    });
    predict_gam_posterior(
        design.to_owned(),
        offset,
        &gaussian_identity_likelihood(),
        fit,
        bands.as_ref(),
        RowTerms::default(),
    )
    .expect("production Gaussian posterior prediction")
}

fn gaussian_identity_posterior_mean_interval(
    design: ArrayView2<'_, f64>,
    fit: &UnifiedFitResult,
    offset: ArrayView1<'_, f64>,
) -> (Array1<f64>, Array1<f64>, Array1<f64>) {
    let prediction = gaussian_identity_posterior(design, fit, offset, Some(NOMINAL_COVERAGE));
    let band = prediction.credible.expect("a credible band");
    (prediction.mean, band.lower, band.upper)
}

// ─── Coverage simulation ────────────────────────────────────────────────

/// Empirical coverage of the shipped nominal-95% mean interval, measured
/// against a mean function the fitted model can represent (#2708).
///
/// # Why the truth is drawn from the basis and not from `truth()`
///
/// A credible interval is a statement *conditional on the model*. `Vb` and
/// `Vp` describe how far `X·β̂` moves around `X·β` under resampling; neither
/// contains, or claims to contain, the gap between `X·β` and a mean function
/// outside the column span of `X`. Scoring the interval against an out-of-span
/// truth therefore measures basis truncation and reports it as miscalibration,
/// and no correct covariance can pass such a test.
///
/// That is not hypothetical here — it is what this fixture used to do, and it
/// is what #2708 was. Measured at `b49e5a662`, 8 × 400 = 3200 pooled
/// intervals, this exact configuration (`K_COVERAGE = 80`, `PC_DIM_COVERAGE =
/// 4`, `N_COVERAGE_TRAIN = 4000`):
///
/// ```text
///   analytic `truth()`      coverage 0.1769   mean_se 0.0496   mean|resid| 0.2438
///   in-model truth          coverage 0.9463 (Vb) / 0.9678 (Vp)
/// ```
///
/// Same centre count, same `n`, same solver, same covariance code. Only the
/// representability of the target changed, and coverage moved from 0.18 to
/// nominal. The residual under the analytic truth tracks its
/// `0.4·sin(π·x₀)` term in sign at 7 of 8 `x₀` bins at 0.5–0.8 of its
/// amplitude while the linear trend is recovered cleanly: 80 centres in 4-D is
/// a mean spacing of order 1.5 against a wavelength of 2.0, i.e. under
/// Nyquist, so the sinusoid is simply not in the span.
///
/// # Why the centre count is not the lever
///
/// Raising `K` was measured and does not reach nominal. Out-of-model coverage
/// at current main, 4 sims × 400 per arm:
///
/// ```text
///   K =  80   coverage 0.1794   rel_l2 0.3074   edf ≈  64
///   K = 160   coverage 0.3113   rel_l2 0.2600   edf ≈ 134
///   K = 320   coverage 0.6200   rel_l2 0.1896   edf ≈ 263
/// ```
///
/// Truncation error falls slowly while `edf` — and with it the posterior SE —
/// climbs toward `n`. The two do not cross at 0.95 at any centre count this
/// fixture could afford, so "add centres" trades one wrong answer for a
/// slower wrong answer.
///
/// # Why the bar is two-sided
///
/// The old bar was `coverage > 0.85`, which cannot detect an interval that is
/// too WIDE. #2728 is the proof: a sigma-point node placed 3309 nats above the
/// optimum inflated `J·V_ρ·Jᵀ` until `rms(se_corr)/rms(se_cond)` reached 5.45,
/// and the resulting over-wide interval moved this fixture's number from
/// 0.1769 *up* to 0.6447 — i.e. a catastrophic covariance defect pushed the
/// gate TOWARD passing. A one-sided coverage bar rewards inflation, so this
/// one is two-sided and is accompanied by a width guard.
#[test]
fn large_scale_reml_stress_coverage() {
    // The outer loop's seed ledger (ARC budget exhaustion, #2748 exhausted-seed
    // records) and the phase clocks are `log::debug!`/`log::debug!` lines; a test
    // binary without a logger prints none of them.
    gam_runtime::test_support::install_diagnostic_logger();
    // ── The in-model mean function ──────────────────────────────────────
    //
    // One pilot fit on the analytic DGP supplies the geometry: freezing its
    // design pins the centre set, the scaling, and every other data-dependent
    // choice, so every replicate below is fit in the SAME column span. Its
    // coefficient vector becomes the truth. Using a fitted `β̂` rather than a
    // synthetic draw keeps the target a realistic smooth function at a
    // realistic amplitude instead of white noise in coefficient space.
    let (x_pilot, y_pilot, _) = simulate(
        N_COVERAGE_TRAIN,
        PC_DIM_COVERAGE,
        SEED_BASE.wrapping_add(0xB1A5_0000),
    );
    let pilot_spec = duchon_aniso_pc_spec("duchon_pc_cov_pilot", PC_DIM_COVERAGE, K_COVERAGE);
    let weights = Array1::ones(N_COVERAGE_TRAIN);
    let offset_tr = Array1::<f64>::zeros(N_COVERAGE_TRAIN);
    let pilot = fit_term_collection_forspec(
        x_pilot.view(),
        y_pilot.view(),
        weights.view(),
        offset_tr.view(),
        &pilot_spec,
        gaussian_identity_likelihood(),
        &fit_options(),
    )
    .expect("coverage pilot Duchon-on-PC fit should succeed");
    let frozenspec = freeze_term_collection_from_design(&pilot_spec, &pilot.design)
        .expect("coverage pilot freeze must succeed");
    let beta_truth = pilot.fit.beta.clone();
    assert!(
        beta_truth.iter().all(|v| v.is_finite()),
        "the in-model truth's coefficient vector must be finite",
    );

    let mut in_conditional = 0usize;
    let mut in_corrected = 0usize;
    let mut total_pts = 0usize;
    let mut per_sim_corrected: Vec<f64> = Vec::new();
    let mut sum_sq_se_cond = 0.0_f64;
    let mut sum_sq_se_corr = 0.0_f64;
    // The nested arm of (2): `Vb + C₁`, with `C₁ = J·Var(ρ)·Jᵀ` the first-order
    // smoothing correction every fit retains beside its published one.
    let mut in_first_order = 0usize;
    // The premises' margins, printed whether or not they hold: the eigenvalue
    // premise as `λ_min(C₁) / band`, and pointwise nesting as the smallest
    // `rowᵀC₁row` against its quadratic-form band and against `rowᵀVb row`.
    let mut worst_eigen_ratio = f64::INFINITY;
    let mut worst_nesting_ratio = f64::INFINITY;
    let mut worst_relative_widening = f64::INFINITY;

    for sim_idx in 0..N_COVERAGE_SIMS {
        let train_seed = SEED_BASE.wrapping_add(0xC0DE_0000 + sim_idx as u64);
        let test_seed = SEED_BASE.wrapping_add(0xFADE_0000 + sim_idx as u64);
        let (x_tr, _, _) = simulate(N_COVERAGE_TRAIN, PC_DIM_COVERAGE, train_seed);
        let (x_te, _, _) = simulate(N_COVERAGE_HOLDOUT, PC_DIM_COVERAGE, test_seed);

        // Both designs are built from the SAME frozen spec, so the truth and
        // the fit live in one column span by construction rather than by
        // assumption.
        let train_design = build_term_collection_design(x_tr.view(), &frozenspec)
            .expect("coverage-sim train design build must succeed");
        let holdout_design = build_term_collection_design(x_te.view(), &frozenspec)
            .expect("coverage-sim holdout design build must succeed");
        let train_dense = train_design.design.to_dense();
        let holdout_dense = holdout_design.design.to_dense();
        let truth_te = holdout_dense.dot(&beta_truth);

        let mut y_tr = train_dense.dot(&beta_truth);
        let mut rng = StdRng::seed_from_u64(train_seed ^ 0x5EED_0F17);
        let noise = Normal::new(0.0, NOISE_SD).expect("noise params must be valid");
        for value in y_tr.iter_mut() {
            *value += noise.sample(&mut rng);
        }

        let fitted = fit_term_collection_forspec(
            x_tr.view(),
            y_tr.view(),
            weights.view(),
            offset_tr.view(),
            &frozenspec,
            gaussian_identity_likelihood(),
            &fit_options(),
        )
        .expect("coverage-sim Duchon-on-PC fit should succeed");
        // Fit existence is the sealed convergence proof (SPEC 20).

        let covariance_conditional = fitted
            .fit
            .beta_covariance()
            .expect("Gaussian identity coverage requires the conditional covariance")
            .clone();
        // (2) premise: the retained first-order correction is PSD within its own
        //     rounding band, so `Vb + C₁` nests the conditional interval pointwise.
        let correction_first_order = fitted
            .fit
            .smoothing_correction_first_order()
            .expect("an estimated-λ fit retains the first-order smoothing correction")
            .clone();
        let correction_band = correction_first_order.nrows() as f64
            * f64::EPSILON
            * correction_first_order.iter().map(|v| v * v).sum::<f64>().sqrt();
        let min_correction_eigenvalue = |matrix: &Array2<f64>| {
            let symmetric = (matrix + &matrix.t()) * 0.5;
            let (eigenvalues, _) =
                FaerEigh::eigh(&symmetric, Side::Lower).expect("correction eigendecomposition");
            eigenvalues.iter().copied().fold(f64::INFINITY, f64::min)
        };
        // C₁ has rank at most dim ρ, so λ_min(C₁) is roundoff by construction and an
        // eigenvalue premise sits at its own edge. It is printed, not asserted; the
        // asserted premise is the pointwise one nesting needs, at every holdout row.
        let correction_min = min_correction_eigenvalue(&correction_first_order);
        worst_eigen_ratio = worst_eigen_ratio.min(correction_min / correction_band);
        let correction_entry_max = correction_first_order
            .iter()
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        // Mutant control: some holdout row must refuse the sign-flipped correction.
        let mut flipped_correction_refused = false;
        let covariance_first_order = &covariance_conditional + &correction_first_order;
        let published_is_first_order = matches!(
            fitted.fit.smoothing_correction_method(),
            Some(SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace { .. })
        );
        // The multiplier `predict()` builds this fit's published interval with
        // (see `NOMINAL_COVERAGE`).
        let multiplier = IntervalReference::of_fit(&fitted.fit)
            .and_then(|reference| reference.central_multiplier(NOMINAL_COVERAGE))
            .expect("the coverage fit has an interval reference");
        let offset_te = Array1::<f64>::zeros(N_COVERAGE_HOLDOUT);
        let (pred_mean, pred_lower, pred_upper) = gaussian_identity_posterior_mean_interval(
            holdout_dense.view(),
            &fitted.fit,
            offset_te.view(),
        );
        assert!(pred_mean.iter().all(|v| v.is_finite()));

        let mut sim_in_corrected = 0usize;
        for i in 0..N_COVERAGE_HOLDOUT {
            let truth_i = truth_te[i];
            // The corrected interval is what `predict()` ships, and it is what
            // the half-width below reports.
            let se_corr = (pred_upper[i] - pred_lower[i]) / (2.0 * multiplier);
            let row = holdout_dense.row(i);
            let se_cond = row.dot(&covariance_conditional.dot(&row)).max(0.0).sqrt();
            let resid = truth_i - pred_mean[i];
            let variance_first_order = row.dot(&covariance_first_order.dot(&row)).max(0.0);
            let se_first_order = variance_first_order.sqrt();
            let widening = row.dot(&correction_first_order.dot(&row));
            let row_abs_sum = row.iter().map(|v| v.abs()).sum::<f64>();
            let nesting_band = 2.0
                * correction_first_order.nrows() as f64
                * f64::EPSILON
                * row_abs_sum
                * row_abs_sum
                * correction_entry_max;
            assert!(
                widening >= -nesting_band,
                "(2) replicate {sim_idx}, holdout row {i}: rowᵀC₁row = {widening:.3e} is below \
                 its quadratic-form band −{nesting_band:.3e}, so Vb + C₁ does not nest Vb there",
            );
            if -widening < -nesting_band {
                flipped_correction_refused = true;
            }
            worst_nesting_ratio =
                worst_nesting_ratio.min(widening / nesting_band.max(f64::MIN_POSITIVE));
            if se_cond > 0.0 {
                worst_relative_widening =
                    worst_relative_widening.min(widening / (se_cond * se_cond));
            }
            if resid.abs() <= multiplier * se_first_order {
                in_first_order += 1;
            }
            if published_is_first_order {
                // Positive control: where the published interval IS `Vb + C₁`, the
                // nested arm measures the published object. Two evaluations of one
                // quadratic form differ by at most `p·ε·Σ|rowᵢ||Vᵢⱼ||rowⱼ|` each.
                let row_l1 = row.iter().map(|v| v.abs()).sum::<f64>();
                let entry_max = covariance_first_order
                    .iter()
                    .fold(0.0_f64, |acc, v| acc.max(v.abs()));
                let variance_band = 2.0
                    * covariance_first_order.nrows() as f64
                    * f64::EPSILON
                    * row_l1
                    * row_l1
                    * entry_max;
                assert!(
                    (se_corr * se_corr - variance_first_order).abs() <= variance_band,
                    "(2) replicate {sim_idx} publishes FirstOrderIdentifiedSubspace, yet its \
                     interval variance {:.6e} is not Vb + C₁'s {variance_first_order:.6e} \
                     (band {variance_band:.3e})",
                    se_corr * se_corr
                );
            }

            if truth_i >= pred_lower[i] && truth_i <= pred_upper[i] {
                in_corrected += 1;
                sim_in_corrected += 1;
            }
            if resid.abs() <= multiplier * se_cond {
                in_conditional += 1;
            }
            total_pts += 1;
            sum_sq_se_cond += se_cond * se_cond;
            sum_sq_se_corr += se_corr * se_corr;
        }
        assert!(
            flipped_correction_refused,
            "(2) replicate {sim_idx}: no holdout row tells C₁ from −C₁, so the pointwise premise \
             would pass a sign-flipped correction",
        );
        per_sim_corrected.push(sim_in_corrected as f64 / N_COVERAGE_HOLDOUT as f64);
    }

    let points = total_pts.max(1) as f64;
    let coverage_conditional = in_conditional as f64 / points;
    let coverage_corrected = in_corrected as f64 / points;
    let rms_se_cond = (sum_sq_se_cond / points).sqrt();
    let rms_se_corr = (sum_sq_se_corr / points).sqrt();
    let width_ratio = rms_se_corr / rms_se_cond.max(f64::MIN_POSITIVE);

    // The two standard errors this number admits, both computed rather than
    // written down.
    //
    // The binomial one treats every interval as independent. They are not: the
    // `N_COVERAGE_HOLDOUT` points inside one replicate share a single `β̂` and
    // a single `ρ̂`, so it is optimistic by construction. The between-replicate
    // standard error of the per-replicate coverage has the replicate as its
    // unit and carries that dependence honestly. Gating on the LARGER of the
    // two never lets the optimistic one manufacture a failure.
    let binomial_se = (NOMINAL_COVERAGE * (1.0 - NOMINAL_COVERAGE) / points).sqrt();
    let replicates = per_sim_corrected.len() as f64;
    let mean_per_sim = per_sim_corrected.iter().sum::<f64>() / replicates.max(1.0);
    let between_sim_se = if replicates > 1.0 {
        (per_sim_corrected
            .iter()
            .map(|c| (c - mean_per_sim).powi(2))
            .sum::<f64>()
            / (replicates - 1.0)
            / replicates)
            .sqrt()
    } else {
        f64::INFINITY
    };
    let coverage_se = binomial_se.max(between_sim_se);

    eprintln!(
        "[large_scale_reml_stress_coverage] sims={N_COVERAGE_SIMS}, points={total_pts}, \
         in-model truth | coverage_conditional={coverage_conditional:.4} \
         coverage_corrected={coverage_corrected:.4} | binomial_se={binomial_se:.5} \
         between_sim_se={between_sim_se:.5} gate_se={coverage_se:.5} | \
         rms_se_cond={rms_se_cond:.5} rms_se_corr={rms_se_corr:.5} \
         width_ratio={width_ratio:.4} | per_sim={per_sim_corrected:?} | nested \
         first_order={in_first_order} conditional={in_conditional} \
         worst_eigen_ratio={worst_eigen_ratio:.3e} worst_nesting_ratio={worst_nesting_ratio:.3e} \
         worst_relative_widening={worst_relative_widening:.3e}",
    );

    // (1) CALIBRATION, two-sided. The conditional covariance is the object
    //     whose pointwise coverage is a nominal-95% claim once the target is
    //     in the span, so it is the one the equality is asserted on.
    let deviation = (coverage_conditional - NOMINAL_COVERAGE).abs();
    assert!(
        deviation <= COVERAGE_BAND_SIGMAS * coverage_se,
        "empirical coverage of the nominal-{NOMINAL_COVERAGE:.2} conditional mean \
         interval is {coverage_conditional:.4} ({in_conditional}/{total_pts}) against an \
         in-model truth: |{deviation:.4}| exceeds {COVERAGE_BAND_SIGMAS} × \
         {coverage_se:.5}. The truth here IS in the fitted span, so this is a \
         statement about the covariance path and nothing else.",
    );

    // (2) A smoothing correction must WIDEN a nested interval, and only a nested
    //     interval is asserted. Every holdout row satisfies `rowᵀC₁row ≥ −band`
    //     for the retained first-order correction `C₁ = J·Var(ρ)·Jᵀ` (asserted
    //     row by row above, with a row that refuses −C₁ required per replicate),
    //     so `Vb + C₁` contains the conditional interval at every point around the
    //     same posterior mean, and its coverage count cannot be lower. The premise
    //     is pointwise because `C₁` has rank at most `dim ρ`: its smallest eigenvalue
    //     is roundoff, and an eigenvalue premise would sit at its own edge.
    //
    //     The published interval is not compared with the conditional one. The
    //     default correction is sigma-point cubature, whose estimand
    //     `E_ρ[φH⁻¹] + Cov_ρ[β̂]` is not ⪰ `Vb` at `ρ̂`. A run measured
    //     published coverage 0.9422 against conditional 0.9431 over 3200 points,
    //     at width ratio 0.9968, while `Vb + C₁` covered 0.9437 at width ratio
    //     1.0023. A coverage inequality between intervals that do not nest is a
    //     zero-margin bar on sampling noise. The published covariance's dominance
    //     over the node-averaged conditional covariance is asserted inside gam-solve,
    //     where the cubature node set is reachable (gam#2735).
    assert!(
        in_first_order >= in_conditional,
        "the nested first-order interval Vb + C₁ covers {in_first_order}/{total_pts}, fewer \
         than the conditional interval's {in_conditional}. With C₁ PSD the intervals nest \
         pointwise around one mean, so the count cannot drop.",
    );

    // (3) …and must not exceed the thing it corrects. `Vp = Vb + Cov_ρ[β̂]`, so
    //     `rms(se_corr) ≤ √2 · rms(se_cond)` is exactly the statement that the
    //     smoothing-parameter term contributes no more VARIANCE than the
    //     conditional posterior it is added to. That is the dividing line at
    //     which the correction stops correcting an estimate and starts being
    //     the estimate — it is derived from which term dominates, not tuned.
    //     Measured at `b49e5a662`: 1.19 here, and 1.13–1.15 across `K ∈
    //     {80,160,320}` on the analytic DGP. #2728 shipped 5.45.
    let width_ratio_ceiling = 2.0_f64.sqrt();
    assert!(
        width_ratio <= width_ratio_ceiling,
        "the smoothing-parameter correction contributes more variance than the \
         conditional posterior it corrects: rms(se_corr)/rms(se_cond) = \
         {width_ratio:.4} > √2 = {width_ratio_ceiling:.4} (rms_se_cond={rms_se_cond:.5}, \
         rms_se_corr={rms_se_corr:.5}). This is the shape #2728 had, where the ratio \
         reached 5.45 and the resulting over-wide interval moved a ONE-SIDED coverage \
         gate toward passing.",
    );
}
