// Behavior tests for the gamlss family stack (real `#[cfg(test)] mod tests`).
// `super::*` resolves to the parent `gamlss` module, whose flat re-exports
// surface every concern-submodule item these tests exercise.
//
// The scope claim above is made to the compiler, not just to the filename: the
// sole declaration of this module (`crates/gam-models/src/gamlss.rs`) is
// `#[cfg(test)] mod tests;`, so the inner attribute below is a no-op that makes
// the test-only scope checkable in this file.
#![cfg(test)]

use super::*;
// Helpers exercised only by these tests; imported here (not at module scope)
// so they are not flagged unused in a non-test `--lib` build.
use super::dispersion_family::dispersion_row_kernel;

use super::test_support::dispersion_tweedie_nll_generic;
use crate::custom_family::CustomFamilyHyperLayout;
use crate::fit_orchestration::{FitConfig, FitResult, fit_from_formula};

/// Dense `Tower4<2>` Tweedie row NLL oracle: the #932 all-channels instantiation
/// of the single-source [`dispersion_tweedie_nll_generic`] that production runs
/// as `Order2<2>` (via `dispersion_tweedie_nll_order2`). Test-only — it lives
/// here in the gamlss test module (its sole consumer) rather than as a
/// production `src/` item with no production caller.
#[inline]
fn dispersion_tweedie_nll_tower(
    yi: f64,
    eta_mu: f64,
    eta_d: f64,
    p: f64,
    wi: f64,
) -> gam_math::jet_tower::Tower4<2> {
    dispersion_tweedie_nll_generic::<gam_math::jet_tower::Tower4<2>>(yi, eta_mu, eta_d, p, wi)
}
use gam_data::encode_recordswith_inferred_schema;
use gam_terms::basis::{CenterStrategy, MaternBasisSpec, MaternIdentifiability, MaternNu};
use gam_terms::smooth::{ShapeConstraint, SmoothBasisSpec, SmoothTermSpec};
use gam_test_support::binomial_location_scale_base_fixture;
use ndarray::{Array2, array};

/// σ floor for fixtures that build a Gaussian location-scale family or its row
/// kernels directly. Production fits derive the floor from the response's
/// recording grid (`gaussian_resolution_sigma_floor`); the kernels are exact
/// for any positive floor, so these fixtures pin one representative value.
const TEST_SIGMA_FLOOR: f64 = 0.01;

fn test_design_hyper_layout(
    derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
) -> CustomFamilyHyperLayout {
    let axis_count = derivative_blocks.iter().map(Vec::len).sum::<usize>();
    CustomFamilyHyperLayout::new(
        derivative_blocks.to_vec(),
        Vec::new(),
        Array1::zeros(axis_count),
    )
    .expect("test design hyper layout")
}

pub(crate) fn assert_rel_close(label: &str, actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "{label}: actual={actual:+.16e}, expected={expected:+.16e}, diff={:+.3e}, scale={scale:.3e}",
        actual - expected
    );
}

#[test]
// Regression for #1107: the Tweedie y=0 dispersion-channel curvature in the
// η_d = −log φ link must equal the observed-information second derivative
// ∂²(−ℓ)/∂η_d² = c/φ, NOT the Fisher-information shortcut 2c/φ. The shortcut
// drops the first-order score term (valid only when E[score]=0, which holds
// for the full density but not for the deterministic zero-mass branch alone)
// and was 2× too large there. This asserts the kernel's reported per-row curvature (`disp_weight`
// at unit prior weight) matches a centered finite-difference of the NLL.
pub(crate) fn tweedie_zero_mass_dispersion_curvature_matches_finite_difference() {
    // (p in (1,2), eta_mu, eta_d) cases spanning small/large μ and φ.
    let cases = [
        (1.3_f64, -2.0_f64, -1.0_f64),
        (1.5, -0.5, 0.5),
        (1.5, 1.0, -1.5),
        (1.7, 2.0, 2.0),
        (1.1, -3.0, 0.0),
    ];
    for (p, eta_mu, eta_d) in cases {
        let kind = DispersionFamilyKind::Tweedie { p };
        // NLL(η_d) = −loglik(η_d) at unit prior weight; loglik is the kernel's
        // reported log-likelihood contribution for this row.
        let nll = |ed: f64| -dispersion_row_kernel(kind, 0.0, eta_mu, ed, 1.0).loglik;
        let h = 1e-4;
        let fd_curv = (nll(eta_d + h) - 2.0 * nll(eta_d) + nll(eta_d - h)) / (h * h);

        let kernel = dispersion_row_kernel(kind, 0.0, eta_mu, eta_d, 1.0);
        // disp_weight at unit prior weight is exactly the per-row curvature.
        assert_rel_close(
            "tweedie y=0 dispersion curvature vs finite difference",
            kernel.disp_weight,
            fd_curv,
            1e-5,
        );

        // Closed-form guard: curvature must be c/φ, and a 2× error (the old
        // 2c/φ) would be caught by the FD check above but we pin it explicitly.
        let mu = (eta_mu as f64).exp();
        let phi = (-eta_d).exp();
        let c = mu.powf(2.0 - p) / (2.0 - p);
        assert_rel_close(
            "tweedie y=0 dispersion curvature equals c/phi (not 2c/phi)",
            kernel.disp_weight,
            c / phi,
            1e-10,
        );
    }
}

#[test]
// #932: the single-expression `dispersion_tweedie_nll_tower` IS the production
// Tweedie row NLL; its mechanically-derived gradient and Hessian channels must
// be the exact derivatives of its own value channel. Anchor every channel of
// the tower against centered finite differences of the value, in BOTH predictor
// directions (η_μ, η_d) and BOTH density branches (y > 0 exact series
// density, y = 0 point mass), so a dropped chain term or a sign flip in the Faà-di-Bruno
// composition shows up here independent of any closed-form witness.
pub(crate) fn tweedie_nll_tower_is_finite_difference_consistent() {
    // (p in (1,2), y, eta_mu, eta_d, weight); y = 0 hits the point-mass branch.
    let cases = [
        (1.5_f64, 0.0_f64, -0.7_f64, 0.4_f64, 0.9_f64),
        (1.5, 3.2, 0.6, -0.3, 1.2),
        (1.2, 0.0, 1.1, -0.8, 0.6),
        (1.8, 7.5, -0.4, 1.0, 1.3),
        (1.3, 2.0, 0.2, 0.7, 1.0),
    ];
    let eval = |p: f64, y: f64, em: f64, ed: f64, w: f64| -> f64 {
        dispersion_tweedie_nll_tower(y, em, ed, p, w).v
    };
    for (p, y, em, ed, w) in cases {
        let t = dispersion_tweedie_nll_tower(y, em, ed, p, w);
        let h = 1e-5;
        // value → gradient and gradient → Hessian, one direction at a time.
        for (axis, perturb) in [(0usize, [h, 0.0]), (1usize, [0.0, h])] {
            let vp = eval(p, y, em + perturb[0], ed + perturb[1], w);
            let vm = eval(p, y, em - perturb[0], ed - perturb[1], w);
            let fd_g = (vp - vm) / (2.0 * h);
            assert_rel_close(
                "tweedie tower gradient vs finite difference",
                t.g[axis],
                fd_g,
                1e-5,
            );
            // Diagonal Hessian via the gradient of a perturbed tower.
            let tp = dispersion_tweedie_nll_tower(y, em + perturb[0], ed + perturb[1], p, w);
            let tm = dispersion_tweedie_nll_tower(y, em - perturb[0], ed - perturb[1], p, w);
            let fd_h = (tp.g[axis] - tm.g[axis]) / (2.0 * h);
            assert_rel_close(
                "tweedie tower diagonal Hessian vs finite difference",
                t.h[axis][axis],
                fd_h,
                1e-5,
            );
        }
        // Mixed cross block — the #736 fragility shape — anchored both ways.
        let cross = {
            let tp = dispersion_tweedie_nll_tower(y, em + h, ed, p, w);
            let tm = dispersion_tweedie_nll_tower(y, em - h, ed, p, w);
            (tp.g[1] - tm.g[1]) / (2.0 * h)
        };
        assert_rel_close(
            "tweedie tower cross-Hessian vs finite difference",
            t.h[0][1],
            cross,
            1e-5,
        );
        assert_rel_close(
            "tweedie tower Hessian symmetry",
            t.h[0][1],
            t.h[1][0],
            1e-12,
        );
    }
}

/// Far in the tails the log-likelihood is the linear predictor itself, or its exponential: neither
/// is lost with the probability it belongs to.
#[test]
fn a_binomial_location_scale_log_likelihood_survives_a_rounded_probability() {
    let design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
        Array2::from_elem((2, 1), 1.0),
    ));
    for (link, threshold, expected) in [
        (StandardLink::Logit, array![-1000.0, 1000.0], -2000.0),
        (StandardLink::CLogLog, array![-20.0, 1000.0], -20.0_f64.exp() - 1000.0),
    ] {
        let family = BinomialLocationScaleFamily {
            y: array![0.0, 1.0],
            weights: Array1::ones(2),
            link_kind: InverseLink::Standard(link),
            threshold_design: Some(design.clone()),
            log_sigma_design: Some(design.clone()),
            jeffreys_armed: false,
        };
        let states = [threshold, array![0.0, 0.0]]
            .map(|eta| ParameterBlockState { beta: array![0.0], eta });
        let found = family.log_likelihood_only(&states).expect("a tail log-likelihood");
        assert!(
            (found - expected).abs() <= 1e-14 * expected.abs(),
            "{link:?}: {found}, exactly {expected}"
        );
    }
}

/// `σ = floor + e^η` runs from its floor to `1e152`, and the working sets stay exact. With
/// `κ = e^η/σ` a row on its mean has the location weight `1/σ²`, the scale weight `2κ²` and the
/// scale response `η − 1/(2κ)`. The step is that of the expected information: where `κ` is one the
/// log-likelihood falls on a straight line and has no curvature to divide by.
#[test]
fn gaussian_working_sets_are_exact_from_the_floor_to_the_far_tail() {
    let eta = array![350.0, 200.0, -20.0];
    let family = GaussianLocationScaleFamily {
        y: Array1::zeros(3),
        weights: Array1::ones(3),
        mu_design: None,
        log_sigma_design: None,
        sigma_floor: TEST_SIGMA_FLOOR,
        cached_row_scalars: std::sync::RwLock::new(None),
    };
    let states = |eta: &Array1<f64>| {
        [Array1::zeros(3), eta.clone()]
            .map(|eta| ParameterBlockState { beta: Array1::zeros(0), eta })
    };
    let eval = family.evaluate(&states(&eta)).expect("three representable rows");
    let working = |block: usize| match &eval.blockworking_sets[block] {
        BlockWorkingSet::Diagonal { working_response, working_weights } => {
            (working_response.clone(), working_weights.clone())
        }
        _ => panic!("block {block} has no diagonal working set"),
    };
    let (_, location) = working(GaussianLocationScaleFamily::BLOCK_MU);
    let (response, scale) = working(GaussianLocationScaleFamily::BLOCK_LOG_SIGMA);
    for (row, &eta) in eta.iter().enumerate() {
        let sigma = TEST_SIGMA_FLOOR + eta.exp();
        let kappa = eta.exp() / sigma;
        for (what, found, exact) in [
            ("location weight", location[row], sigma.recip() * sigma.recip()),
            ("scale weight", scale[row], 2.0 * kappa * kappa),
            ("scale response", response[row], eta - 0.5 / kappa),
        ] {
            assert!(
                (found / exact - 1.0).abs() <= 4.0 * f64::EPSILON,
                "{what} at {eta}: {found:e}, exactly {exact:e}"
            );
        }
    }

    let h = 1e-4;
    let [below, at, above] = [-h, 0.0, h].map(|step| {
        let moved = array![eta[0] + step, eta[1], eta[2]];
        family.log_likelihood_only(&states(&moved)).expect("a log-likelihood")
    });
    assert!(((above - below) / (2.0 * h) + 1.0).abs() < 1e-6, "the slope is minus one");
    assert!((above - 2.0 * at + below).abs() < 1e-5, "and there is no curvature");
}

#[test]
pub(crate) fn gaussian_exact_joint_path_refuses_unrepresentable_scale_atomically() {
    let mu_design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]]));
    let log_sigma_design =
        DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]]));
    let family = GaussianLocationScaleFamily {
        y: array![0.0],
        weights: array![1.0],
        mu_design: Some(mu_design.clone()),
        log_sigma_design: Some(log_sigma_design.clone()),
        sigma_floor: TEST_SIGMA_FLOOR,
        cached_row_scalars: std::sync::RwLock::new(None),
    };
    let beta_mu = array![0.0];
    let beta_ls = array![710.0];
    let states = vec![
        ParameterBlockState {
            beta: beta_mu.clone(),
            eta: mu_design.matrixvectormultiply(&beta_mu),
        },
        ParameterBlockState {
            beta: beta_ls.clone(),
            eta: log_sigma_design.matrixvectormultiply(&beta_ls),
        },
    ];

    let err = family
        .exact_newton_joint_hessian(&states)
        .expect_err("overflowing Gaussian scale must be refused");
    assert!(
        err.contains("row 0") && err.contains("Gaussian scale link"),
        "typed row refusal should identify the first row and quantity: {err}"
    );
}

pub(crate) fn simple_matern_term_collection(
    feature_cols: &[usize],
    length_scale: f64,
) -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: Vec::new(),
        random_effect_terms: Vec::new(),
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "spatial".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: feature_cols.to_vec(),
                spec: MaternBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::EqualMass { num_centers: 6 },
                    length_scale: gam_terms::basis::MaternLengthScale::auto_resolved(length_scale),
                    nu: MaternNu::ThreeHalves,
                    include_intercept: false,
                    identifiability: MaternIdentifiability::CenterSumToZero,
                    aniso_log_scales: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    }
}

pub(crate) fn empty_term_collection() -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: Vec::new(),
        random_effect_terms: Vec::new(),
        smooth_terms: Vec::new(),
        level: Default::default(),
    }
}

pub(crate) fn single_linear_term_collection(name: &str, col: usize) -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![gam_terms::smooth::LinearTermSpec {
            name: name.to_string(),
            feature_cols: vec![col],
            double_penalty: true,
            coefficient_geometry: gam_terms::smooth::LinearCoefficientGeometry::Unconstrained,
            coefficient_min: None,
            coefficient_max: None,
            frozen_function_mass: None,
        }],
        random_effect_terms: Vec::new(),
        smooth_terms: Vec::new(),
        level: Default::default(),
    }
}

pub(crate) fn spatial_fit_smoke_options() -> BlockwiseFitOptions {
    BlockwiseFitOptions {
        // The location-scale-wiggle spatial smoke test can need more than
        // 24 blockwise cycles after the final outer REML refit; keep the
        // tolerance unchanged and allow enough iterations for the same
        // convergence criterion to be reached deterministically.
        inner_max_cycles: 48,
        inner_tol: 1e-4,
        outer_tol: 1e-4,
        ..BlockwiseFitOptions::default()
    }
}

#[test]
pub(crate) fn binomial_location_scale_exact_probit_tailobjects_stay_finite() {
    let n = 6usize;
    let y = Array1::from_vec(vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
    let weights = Array1::from_elem(n, 1.0);
    let threshold_design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
        Array2::from_elem((n, 1), 1.0),
    ));
    let log_sigma_design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
        Array2::from_elem((n, 1), 1.0),
    ));
    let family = BinomialLocationScaleFamily {
        y,
        weights,
        link_kind: InverseLink::Standard(StandardLink::Probit),
        threshold_design: Some(threshold_design.clone()),
        log_sigma_design: Some(log_sigma_design.clone()),
        jeffreys_armed: false,
    };
    let beta_t = array![250.0];
    let beta_ls = array![0.0];
    let states = vec![
        ParameterBlockState {
            beta: beta_t.clone(),
            eta: threshold_design.matrixvectormultiply(&beta_t),
        },
        ParameterBlockState {
            beta: beta_ls.clone(),
            eta: log_sigma_design.matrixvectormultiply(&beta_ls),
        },
    ];

    let eval = family
        .evaluate(&states)
        .expect("evaluate tail-stable family");
    assert!(eval.log_likelihood.is_finite());
    let joint = family
        .exact_newton_joint_hessian(&states)
        .expect("joint hessian")
        .expect("expected exact joint hessian");
    assert!(joint.iter().all(|v| v.is_finite()));
    let direction = array![0.1, -0.2];
    let d_h = family
        .exact_newton_joint_hessian_directional_derivative(&states, &direction)
        .expect("joint dH")
        .expect("expected exact joint dH");
    assert!(d_h.iter().all(|v| v.is_finite()));
    let d2_h = family
        .exact_newton_joint_hessiansecond_directional_derivative(&states, &direction, &direction)
        .expect("joint d2H")
        .expect("expected exact joint d2H");
    assert!(d2_h.iter().all(|v| v.is_finite()));
}

/// A location-scale fit refuses wrong input before any search, as the caller's mistake and with the
/// reason in words.
#[test]
fn a_location_scale_fit_refuses_wrong_input_by_name() {
    let n = 8usize;
    let data = Array2::from_shape_fn((n, 2), |(i, j)| [i as f64, (i as f64).cos()][j]);
    let matern = || simple_matern_term_collection(&[0, 1], 0.4);
    let labels = || Array1::from_shape_fn(n, |i| (i % 2) as f64);
    let (options, kappa_options) =
        (BlockwiseFitOptions::default(), SpatialLengthScaleOptimizationOptions::default());
    let check = |refusal: Option<(gam_problem::FailureCategory, String)>, reason: &str| {
        let (category, message) = refusal.unwrap_or_else(|| panic!("must be refused: {reason}"));
        assert_eq!(category, gam_problem::FailureCategory::Input, "{message}");
        assert!(message.contains(reason), "{message}");
    };

    let mut weights = Array1::ones(n);
    weights[2] = -0.5;
    let spec = LocationScaleTermSpec {
        y: Array1::zeros(n),
        weights,
        meanspec: matern(),
        noisespec: matern(),
        mean_offset: Array1::zeros(n),
        noise_offset: Array1::zeros(n),
    };
    let refusal = fit_gaussian_location_scale_terms(data.view(), spec, &options, &kappa_options)
        .err()
        .map(|err| (err.category(), err.to_string()));
    check(refusal, "weights must be finite and non-negative");

    let mut two = labels();
    two[3] = 2.0;
    for (link, rows, y, noisespec, reason) in [
        (StandardLink::Probit, n, two, matern(), "binomial response must be finite in [0,1]"),
        (StandardLink::Probit, n - 1, labels(), matern(), "data row count must match response"),
        (StandardLink::Logit, n, labels(), matern(), "cannot have smooth, group or factor terms"),
        (
            StandardLink::Logit,
            n,
            labels(),
            empty_term_collection(),
            "intercept-only log_sigma is not a binomial scale model",
        ),
    ] {
        let spec = LocationScaleTermSpec {
            y,
            weights: Array1::ones(n),
            meanspec: matern(),
            noisespec,
            mean_offset: Array1::zeros(n),
            noise_offset: Array1::zeros(n),
        };
        let observed = data.slice(s![..rows, ..]);
        let link = InverseLink::Standard(link);
        let refusal =
            fit_binomial_location_scale_terms(observed, spec, link, &options, &kappa_options)
                .err()
                .map(|err| (err.category(), err.to_string()));
        check(refusal, reason);
    }
}

// "Fit finitely" requires an interior REML optimum to certify. Linear, noiseless
// data drives both Matern smooths to lambda -> +inf (a rail that cannot certify a
// stationary interior optimum), so the fixture must carry genuine mean curvature
// (finite mean lambda) and genuine heteroscedasticity (finite log-sigma lambda),
// with deterministic Gaussian residuals, so each block has an interior optimum.
#[test]
pub(crate) fn gaussian_location_scale_termswith_matern_spatial_blocks_fit_finitely() {
    let n = 48usize;
    let mut data = Array2::<f64>::zeros((n, 2));
    for i in 0..n {
        let t = i as f64 / (n as f64 - 1.0);
        data[[i, 0]] = t;
        data[[i, 1]] = (2.0 * std::f64::consts::PI * t).sin();
    }
    // Deterministic LCG -> uniform(0,1); probit gives standard-normal draws
    // (same generator idiom as the homoscedastic #365 fixture).
    let mut lcg: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_unit = || {
        lcg = lcg
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (lcg >> 11) as f64 / ((1u64 << 53) as f64);
        bits.clamp(1.0e-6, 1.0 - 1.0e-6)
    };
    let y = Array1::from_iter((0..n).map(|i| {
        let x0 = data[[i, 0]];
        let x1 = data[[i, 1]];
        // Mean with genuine curvature over the domain (one full sine period in
        // x0 plus an x1 tilt) — a Matern smooth with correlation 0.35 has real
        // structure to fit, so its lambda stays finite/interior.
        let true_mean = 0.6 * (2.0 * std::f64::consts::PI * x0).sin() + 0.2 * x1;
        // Heteroscedastic scale that rises across the domain so the log-sigma
        // Matern block has genuine signal and its lambda stays finite too.
        let true_log_sigma = -0.9 + 1.0 * x0;
        let z = standard_normal_quantile(next_unit()).expect("finite probit draw");
        true_mean + true_log_sigma.exp() * z
    }));
    let weights = Array1::from_elem(n, 1.0);
    let spec = LocationScaleTermSpec {
        y,
        weights,
        meanspec: simple_matern_term_collection(&[0, 1], 0.35),
        noisespec: simple_matern_term_collection(&[0, 1], 0.6),
        mean_offset: Array1::zeros(n),
        noise_offset: Array1::zeros(n),
    };
    // Production-sized outer budget: with genuine interior signal the REML
    // optimum is a real stationary point, so give the outer enough iterations to
    // reach and certify it (this is not budget-inflation to chase a saturated
    // rail — the honest optimum here is interior).
    let options = BlockwiseFitOptions {
        inner_max_cycles: 48,
        inner_tol: 1e-4,
        outer_max_iter: 60,
        outer_tol: 1e-4,
        ..BlockwiseFitOptions::default()
    };
    let fit = fit_gaussian_location_scale_terms(
        data.view(),
        spec,
        &options,
        &SpatialLengthScaleOptimizationOptions::default(),
    )
    .expect("gaussian location-scale spatial fit");
    assert!(fit.fit.penalized_objective().is_some_and(f64::is_finite));
    assert_eq!(fit.fit.block_states.len(), 2);
}

/// Issue #365 (primary symptom): a *homoscedastic* Gaussian fit with a
/// smooth `noise_formula` must NOT degrade the mean fit. The released
/// repro fed `y = 1 + 0.7x + sin(x) + N(0, σ²)` with constant σ to a model
/// carrying a smooth mean *and* a smooth log-σ block and got a mean RMSE of
/// ~1.5 (the predicted mean range collapsed inward toward the grand mean),
/// versus ~0.03 for a plain GAM. A smooth scale block that is free to
/// wiggle can absorb mean-residual structure into the variance, which lets
/// the joint REML over-smooth the mean block. This test pins the headline
/// contract directly: adding the smooth scale block to homoscedastic data
/// must leave the recovered mean tracking the truth, not flattened.
///
/// It is deterministic (LCG uniforms pushed through the probit to draw the
/// Gaussian residuals) and exercises the real end-to-end two-block joint
/// solve, not a synthetic linear-algebra stub. A mean-flattening regression
/// (the #365 failure mode) drives the RMSE far above the asserted bound.
#[test]
pub(crate) fn gaussian_location_scale_smooth_noise_homoscedastic_recovers_mean() {
    let n = 300usize;
    // Deterministic LCG -> uniform(0,1); probit gives standard-normal draws.
    let mut lcg: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next_unit = || {
        lcg = lcg
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // Top 53 bits -> (0,1), nudged off the open-interval endpoints so
        // the probit stays finite.
        let bits = (lcg >> 11) as f64 / ((1u64 << 53) as f64);
        bits.clamp(1.0e-6, 1.0 - 1.0e-6)
    };

    // x uniform on [-3, 3] (matches the released repro grid).
    let mut xs = Vec::with_capacity(n);
    for _ in 0..n {
        xs.push(-3.0 + 6.0 * next_unit());
    }
    let true_mean: Vec<f64> = xs.iter().map(|&x| 1.0 + 0.7 * x + x.sin()).collect();
    // Constant true scale: the data are homoscedastic (het = 0).
    let true_sigma = (-0.5_f64).exp();
    let y = Array1::from_iter((0..n).map(|i| {
        let z = standard_normal_quantile(next_unit()).expect("finite probit draw");
        true_mean[i] + true_sigma * z
    }));
    // Exercise the exact released formula path named by the regression report.
    // The old fixture substituted the spatial Matérn smoke helper for `s(x)`;
    // its three-penalty, five-column mean collapsed even when the scale block was
    // constant, so it did not isolate a location-scale failure. This dataset and
    // formula now pass through the same thin-plate materialization, joint fit,
    // and raw-response rescaling users invoke.
    let headers = vec!["x".to_string(), "y".to_string()];
    let rows = xs
        .iter()
        .zip(y.iter())
        .map(|(&x, &y)| csv::StringRecord::from(vec![format!("{x:.17e}"), format!("{y:.17e}")]))
        .collect();
    let dataset =
        encode_recordswith_inferred_schema(headers, rows).expect("encode homoscedastic fixture");
    let result = fit_from_formula(
        "y ~ s(x, bs='tps')",
        &dataset,
        &FitConfig {
            family: Some("gaussian".to_string()),
            noise_formula: Some("1 + s(x, bs='tps')".to_string()),
            ..FitConfig::default()
        },
    )
    .expect("gaussian location-scale smooth-noise homoscedastic formula fit");
    let FitResult::GaussianLocationScale(fit) = result else {
        panic!("homoscedastic noise formula must route to Gaussian location-scale");
    };

    // The mean block (BLOCK_MU = 0) carries identity-link η = predicted mean
    // (mean_offset is zero), so its state η is the fitted mean directly.
    let mean_eta = &fit.fit.fit.block_states[GaussianLocationScaleFamily::BLOCK_MU].eta;
    assert_eq!(mean_eta.len(), n);
    let mut sq_err = 0.0;
    for i in 0..n {
        let d = mean_eta[i] - true_mean[i];
        sq_err += d * d;
    }
    let mean_rmse = (sq_err / n as f64).sqrt();

    // A correctly converged mean tracks the truth to well within the noise
    // scale; the #365 collapse-to-grand-mean failure produces RMSE ~1.5.
    // The bound below is far below that failure level yet comfortably above
    // any honest small-n sampling/penalty bias, so it fails the bug and
    // passes the fix without being a tautology.
    assert!(
        mean_rmse < 0.5,
        "smooth noise_formula degraded the homoscedastic mean fit (issue #365): \
             mean RMSE = {mean_rmse:.4} (expected < 0.5; the regression produced ~1.5)"
    );
}

#[test]
pub(crate) fn binomial_location_scale_termswith_matern_spatial_blocks_fit_finitely() {
    let n = 36usize;
    let mut data = Array2::<f64>::zeros((n, 2));
    for i in 0..n {
        let t = i as f64 / (n as f64 - 1.0);
        data[[i, 0]] = t;
        data[[i, 1]] = (3.0 * std::f64::consts::PI * t).cos();
    }
    let y = Array1::from_iter((0..n).map(|i| if i % 5 == 0 || i % 7 == 0 { 1.0 } else { 0.0 }));
    let weights = Array1::from_elem(n, 1.0);
    let spec = LocationScaleTermSpec {
        y,
        weights,
        meanspec: simple_matern_term_collection(&[0, 1], 0.4),
        noisespec: empty_term_collection(),
        mean_offset: Array1::zeros(n),
        noise_offset: data.column(0).to_owned(),
    };
    let fit = fit_binomial_location_scale_terms(
        data.view(),
        spec,
        InverseLink::Standard(StandardLink::Probit),
        &spatial_fit_smoke_options(),
        &SpatialLengthScaleOptimizationOptions::default(),
    )
    .expect("binomial location-scale spatial fit");
    assert!(fit.fit.penalized_objective().is_some_and(f64::is_finite));
    assert_eq!(fit.fit.block_states.len(), 2);
    // The intercept is the gauge constant the builder removes: σ = e^{offset}.
    assert_eq!(fit.fit.block_states[1].beta.len(), 0);
}

pub(crate) fn assert_close_matrix(a: &Array2<f64>, b: &Array2<f64>, tol: f64, label: &str) {
    assert_eq!(a.dim(), b.dim(), "{label} shape mismatch");
    let max_err = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_err < tol,
        "{label} max error {max_err:.3e} >= {tol:.3e}"
    );
}

#[path = "tests_wiggle_ls.rs"]
mod wiggle_ls;

// gam#2647: the joint penalized Hessian's non-singularity, asserted.
#[path = "tests_2647_gauge.rs"]
mod gauge_2647;

/// gam#3879: the block builder refuses a log-sigma design that carries the
/// intercept, the exact scale gauge of `q = -threshold/sigma`, instead of
/// fitting the collapse it induces. The second half is the positive control:
/// the same term collection through `binomial_log_sigma_gauge_spec` builds, has
/// no intercept, and carries only the formula-native penalty.
#[test]
pub(crate) fn binomial_location_scale_builder_refuses_log_sigma_intercept_3879() {
    let n = 12usize;
    let mut data = Array2::<f64>::zeros((n, 2));
    for i in 0..n {
        let t = i as f64 / (n as f64 - 1.0);
        data[[i, 0]] = t;
        data[[i, 1]] = (2.0 * std::f64::consts::PI * t).sin();
    }
    let y = Array1::from_iter((0..n).map(|i| if i % 3 == 0 || i % 5 == 0 { 1.0 } else { 0.0 }));
    let likelihood =
        BinomialLocationScale { link_kind: InverseLink::Standard(StandardLink::Probit) };
    let spec = LocationScaleTermSpec {
        mean_offset: Array1::zeros(n),
        noise_offset: Array1::zeros(n),
        y,
        weights: Array1::from_elem(n, 1.0),
        meanspec: simple_matern_term_collection(&[0, 1], 0.45),
        noisespec: single_linear_term_collection("x0", 0),
    };
    let mean_design =
        build_term_collection_design(data.view(), &spec.meanspec).expect("mean design");
    let noise_design =
        build_term_collection_design(data.view(), &spec.noisespec).expect("noise design");
    assert!(
        !noise_design.intercept_range.is_empty(),
        "#3879 fixture premise: an ungauged log_sigma spec carries the intercept"
    );
    let blocks_on = |noise_design: &TermCollectionDesign| {
        let rho = Array1::zeros(mean_design.penalties.len() + noise_design.penalties.len());
        location_scale_blocks(&spec, &likelihood, &rho, [&mean_design, noise_design], None)
    };
    let err = match blocks_on(&noise_design) {
        Ok(_) => panic!("#3879: a binomial log_sigma design with an intercept must be refused"),
        Err(err) => err,
    };
    assert!(err.contains("exact scale gauge"), "{err}");

    let gauged = binomial_log_sigma_gauge_spec(single_linear_term_collection("x0", 0));
    let noise_design =
        build_term_collection_design(data.view(), &gauged).expect("gauge-fixed design");
    assert!(noise_design.intercept_range.is_empty());
    assert_eq!(noise_design.design.ncols(), 1);
    let blocks =
        blocks_on(&noise_design).expect("#3879: the gauge-fixed log_sigma design builds");
    // Without the declaration the solver reads the rank off the stored matrix, where a structural
    // zero can stand above the eigensolver's band (#2921).
    assert!(!mean_design.nullspace_dims.is_empty());
    assert_eq!(blocks[0].nullspace_dims, mean_design.nullspace_dims);
    assert_eq!(blocks[1].nullspace_dims, noise_design.nullspace_dims);
}
