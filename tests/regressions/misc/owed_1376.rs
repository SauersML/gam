//! Owed-work regression for #1376 — anisotropic 2-D Matérn κ outer-gradient
//! analytic ≠ FD (rel ≈ 0.85), wrong κ-derivative, full-outer-loop fit fails.
//!
//! ## Root cause
//!
//! The κ-optimizer's per-axis coordinate `psi_a` is decoded by
//! `spatial_term_psi_to_length_scale_and_aniso` into BOTH halves of the metric
//! at once:
//!
//!   ℓ = exp(−mean(psi)),   eta_a = psi_a − mean(psi)   (already mean-zero).
//!
//! In the Matérn kernel argument these recombine and the global scale cancels:
//!
//!   x² = r²/ℓ² = Σ_a exp(2·(psi_a − mean(psi)))·exp(2·mean(psi))·h_a²
//!              = Σ_a exp(2·psi_a)·h_a²,
//!
//! so the effective per-axis exponent is the RAW `psi_a`, and the criterion's
//! per-axis derivative is the NATIVE per-axis ψ derivative `∂φ/∂psi_a = q·s_a`
//! the per-axis builders already produce.
//!
//! An earlier #1376 attempt installed the cross-axis centering projection
//! `P = I − 11ᵀ/d` (∂/∂eta_a − (1/d)Σ ∂/∂eta_b) — the derivative w.r.t. `eta` at
//! FIXED ℓ. But the optimizer never fixes ℓ: it moves `psi`, which drives ℓ and
//! the contrast together. The centering omits the compensating `−(1/d)·∂/∂ln ℓ`
//! length-scale term — and that term exactly cancels the centering back to the
//! identity (since `Σ_c ∂φ/∂eta_c = −∂φ/∂ln ℓ` for the scale-invariant metric).
//! So the centered analytic gradient was sum-zero / antisymmetric while the FD of
//! the full criterion (which moves raw `psi`, hence ℓ AND the contrast) was not
//! — the rel ≈ 0.85 gap.
//!
//! ## What this guards
//!
//! At basis scope (fast, deterministic, no end-to-end fit): the analytic
//! anisotropic Matérn DESIGN per-axis first derivative must equal a central FD of
//! the realized design taken in the OPTIMIZER's coordinate frame (perturb `psi_a`,
//! decode to (ℓ, η), rebuild). The native derivative matches; the centered one
//! would not. As a direct anti-regression on the specific defect, the per-axis
//! derivatives must NOT sum to zero across axes (the centering forced
//! `Σ_a ∂/∂psi_a = 0`, which is the sum-zero signature of the bug).
//!
//! Reference-as-truth: every assertion is against a central FD of gam's own
//! realized design — never another tool's output.

use gam::terms::basis::{
    BasisWorkspace, CenterStrategy, MaternBasisSpec, MaternIdentifiability, MaternNu,
    build_matern_basis_log_kappa_aniso_derivatives, build_matern_basiswithworkspace,
};
use gam::{
    FitRequest, FitResult, StandardFitRequest,
    estimate::FitOptions,
    smooth::{
        ShapeConstraint, SmoothBasisSpec, SmoothTermSpec, SpatialLengthScaleOptimizationOptions,
        TermCollectionSpec,
    },
    types::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink},
};
use ndarray::{Array1, Array2};

/// Decode the κ-optimizer coordinate `psi` into (length_scale, aniso_log_scales)
/// exactly as `spatial_term_psi_to_length_scale_and_aniso` does.
fn psi_to_length_scale_and_eta(psi: &[f64]) -> (f64, Vec<f64>) {
    let psi_bar = psi.iter().sum::<f64>() / psi.len() as f64;
    ((-psi_bar).exp(), psi.iter().map(|&v| v - psi_bar).collect())
}

fn realized_design_at_psi(data: &Array2<f64>, spec: &MaternBasisSpec, psi: &[f64]) -> Array2<f64> {
    let (ls, eta) = psi_to_length_scale_and_eta(psi);
    let mut trial = spec.clone();
    trial.length_scale.set_resolved(ls);
    trial.aniso_log_scales = Some(eta);
    build_matern_basiswithworkspace(data.view(), &trial, &mut BasisWorkspace::default())
        .expect("realized aniso design build")
        .design
        .to_dense()
}

fn dataset() -> Array2<f64> {
    Array2::from_shape_vec(
        (10, 2),
        vec![
            -1.0, -0.6, -0.7, 0.1, -0.2, 0.9, 0.3, -0.3, 0.8, 0.5, 1.1, -0.1, 1.4, 0.8, 0.55,
            -0.45, -0.9, 0.2, 0.15, 1.2,
        ],
    )
    .unwrap()
}

/// MERGE GATE (#1376): the analytic anisotropic Matérn design per-axis first
/// derivative matches a central FD of the realized design in the optimizer's
/// raw-`psi` coordinate frame (ℓ and the centered contrast move together), and
/// the per-axis derivatives do NOT sum to zero — the centered-gauge bug would
/// fail both.
#[test]
fn aniso_matern_design_psi_derivative_matches_fd_and_is_not_sum_zero() {
    let data = dataset();
    // A 2-D anisotropic init with a non-trivial mean(psi) so the (wrong)
    // centering and the (correct) native derivative are clearly distinguishable.
    let psi0 = vec![0.40, -0.10];
    let (ls0, eta0) = psi_to_length_scale_and_eta(&psi0);
    let spec = MaternBasisSpec {
        center_strategy: CenterStrategy::UserProvided(data.clone()),
        periodic: None,
        length_scale: gam::terms::basis::MaternLengthScale::fixed(ls0),
        nu: MaternNu::FiveHalves,
        include_intercept: false,
        identifiability: Default::default(),
        aniso_log_scales: Some(eta0.clone()),
    };

    let deriv = build_matern_basis_log_kappa_aniso_derivatives(data.view(), &spec).unwrap();
    let dim = psi0.len();
    assert_eq!(
        deriv.design_first.len(),
        dim,
        "aniso design derivative builder must return one matrix per axis"
    );

    // Single-axis raw-psi FD of the realized design (decoded to (ℓ, η)).
    let h = 1e-6;
    for a in 0..dim {
        let mut psi_p = psi0.clone();
        psi_p[a] += h;
        let mut psi_m = psi0.clone();
        psi_m[a] -= h;
        let dplus = realized_design_at_psi(&data, &spec, &psi_p);
        let dminus = realized_design_at_psi(&data, &spec, &psi_m);
        let fd = (&dplus - &dminus).mapv(|v| v / (2.0 * h));
        let analytic = &deriv.design_first[a];
        assert_eq!(fd.raw_dim(), analytic.raw_dim(), "shape mismatch axis {a}");
        let scale = analytic.iter().fold(1.0_f64, |m, &v| m.max(v.abs()));
        let max_err = (&fd - analytic)
            .iter()
            .fold(0.0_f64, |m, &v| m.max(v.abs()));
        assert!(
            max_err < 1e-5 * scale,
            "aniso Matérn design psi-derivative mismatch on axis {a}: max_err={max_err:.3e} \
             (scale={scale:.3e}) — the centered #1376 gauge would fail this psi-frame FD"
        );
    }

    // Anti-regression on the specific defect: the centering projection forced
    // Σ_a ∂design/∂psi_a = 0 (all-ones common mode projected out). The correct
    // native derivatives do NOT sum to zero (the global-scale direction is real,
    // not a no-op of the optimizer coordinate).
    let mut common_mode = deriv.design_first[0].clone();
    for a in 1..dim {
        common_mode = &common_mode + &deriv.design_first[a];
    }
    let common_mode_max = common_mode.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let design_scale = deriv.design_first[0]
        .iter()
        .fold(1.0_f64, |m, &v| m.max(v.abs()));
    assert!(
        common_mode_max > 1e-3 * design_scale,
        "native aniso design psi-derivatives must NOT sum to zero (the centered \
         #1376 bug projected out the all-ones global-scale mode); got \
         max |Σ_a ∂design/∂psi_a| = {common_mode_max:.3e} (design scale {design_scale:.3e})"
    );
}

/// Deterministic anisotropic Gaussian signal: `y = sin(2·x1)` — strong signal on
/// axis 0, pure nuisance on axis 1. Mirrors `aniso_integration::simulate_aniso_gaussian`.
fn simulate_aniso_signal(n: usize) -> (Array2<f64>, Array1<f64>) {
    let mut x = Array2::<f64>::zeros((n, 2));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let x1 = (i as f64) / (n as f64 - 1.0) * 6.0 - 3.0;
        let x2 = ((i as f64 * 0.618_033_988_749_894_9).fract()) * 6.0 - 3.0;
        x[[i, 0]] = x1;
        x[[i, 1]] = x2;
        y[i] = (2.0 * x1).sin();
    }
    (x, y)
}

/// MERGE GATE (#1376 / #1404 Matérn recovery side): with the κ-gradient corrected
/// (native, un-centered per-axis derivative — the optimizer follows a gradient
/// consistent with the criterion it minimizes), the FULL anisotropic Matérn
/// outer-loop fit RECOVERS the planted `sin(2·x1)` signal to high R². Before the
/// centering fix the κ/eta gradient was MISDIRECTED (sum-zero/antisymmetric vs
/// the non-sum-zero criterion FD), so the optimizer picked a wrong global κ /
/// per-axis split and under-recovered. This is the predictive-quality companion
/// to the contrast-direction check in `aniso_integration`.
///
/// Reference-as-truth: R² is against the synthetic planted truth — never another
/// tool's output.
#[test]
fn aniso_matern_full_outer_loop_recovers_planted_signal_r2() {
    let n = 180;
    let (x, y) = simulate_aniso_signal(n);
    let y_true = y.clone();

    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "matern_2d_aniso".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: vec![0, 1],
                spec: MaternBasisSpec {
                    // Adequate basis capacity so R²>0.9 reflects the κ-gradient
                    // direction (the #1376 fix), not a Nyquist-starved basis: the
                    // planted sin(2·x1) spans ~3.8 periods over x1∈[-3,3], so the
                    // signal axis needs well over ~8 effective centers to resolve.
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 30 },
                    periodic: None,
                    length_scale: gam::terms::basis::MaternLengthScale::fixed(1.0),
                    nu: MaternNu::FiveHalves,
                    include_intercept: false,
                    identifiability: MaternIdentifiability::CenterSumToZero,
                    aniso_log_scales: Some(vec![0.0, 0.0]),
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };

    let result = gam::fit_model(FitRequest::Standard(StandardFitRequest {
        data: gam::solver::fit_orchestration::StandardFitData::shared(x),
        y: std::sync::Arc::new(y),
        weights: std::sync::Arc::new(Array1::ones(n)),
        offset: std::sync::Arc::new(Array1::zeros(n)),
        spec,
        family: LikelihoodSpec::new(
            ResponseFamily::Gaussian,
            InverseLink::Standard(StandardLink::Identity),
        ),
        options: FitOptions {
            resource_policy: gam_runtime::resource::ResourcePolicy::default_library(),
            latent_cloglog: None,
            mixture_link: None,
            optimize_mixture: false,
            sas_link: None,
            optimize_sas: false,
            compute_inference: false,
            skip_rho_posterior_inference: false,
            max_iter: 30,
            tol: 1e-6,
            nullspace_dims: vec![],
            linear_constraints: None,
            firth_bias_reduction: false,
            rho_prior: Default::default(),
            persistent_warm_start_store: None,
        },
        kappa_options: SpatialLengthScaleOptimizationOptions {
            enabled: true,
            max_outer_iter: 30,
            rel_tol: 1e-5,
        },
        wiggle: None,
        coefficient_groups: Vec::new(),
        penalty_block_gamma_priors: Vec::new(),
        latent_coord: None,
    }))
    .expect("anisotropic Matérn full-outer-loop fit should converge");

    let fitted = match result {
        FitResult::Standard(s) => s,
        _ => panic!("expected Standard fit result"),
    };

    let pred = fitted.design.design.to_dense().dot(&fitted.fit.beta);
    assert!(
        pred.iter().all(|v: &f64| v.is_finite()),
        "predictions must be finite"
    );

    // R² against the planted truth. The signal is noise-free and 1-D-effective
    // (sin(2·x1)), so a correctly-directed anisotropic fit — which tightens the
    // signal axis and loosens the nuisance axis — recovers it to high R². We
    // assert R²>0.9, the recovery bar the corrected κ-gradient must clear; a
    // misdirected gradient (the #1376 centering bug) picks a wrong global κ /
    // per-axis split and under-recovers.
    let y_mean = y_true.mean().unwrap_or(0.0);
    let ss_res: f64 = (&pred - &y_true).mapv(|v| v * v).sum();
    let ss_tot: f64 = y_true.iter().map(|&v| (v - y_mean) * (v - y_mean)).sum();
    let r2 = 1.0 - ss_res / ss_tot;
    assert!(
        r2 > 0.9,
        "aniso Matérn full-outer-loop fit must recover the planted sin(2·x1) signal \
         to R²>0.9; got R²={r2:.4} (ss_res={ss_res:.4e}, ss_tot={ss_tot:.4e}) — a \
         misdirected κ-gradient (the #1376 centering bug) under-recovers"
    );

    // Recovery direction: the optimizer must assign more detail (larger eta) to
    // the signal axis than the nuisance axis — the per-axis split the corrected
    // gradient drives toward.
    let resolved = &fitted.resolvedspec.smooth_terms[0];
    if let SmoothBasisSpec::Matern { spec, .. } = &resolved.basis
        && let Some(eta) = spec.aniso_log_scales.as_ref()
    {
        assert!(
            eta[0] > eta[1] + 0.1,
            "signal-axis eta ({:.4}) must exceed nuisance-axis eta ({:.4}) by ≥0.1",
            eta[0],
            eta[1]
        );
    }
}

/// The search must leave the SIGNAL axis tighter than the NUISANCE axis (`eta0 > eta1`) on
/// the noise-free `sin(2·x1)` signal, with 30 farthest-point centers (#1376).
/// `aniso_matern_design_psi_derivative_matches_fd_and_is_not_sum_zero` checks its gradient.
#[test]
fn aniso_matern_search_tightens_the_signal_axis_1376() {
    let n = 180;
    let (x, y) = simulate_aniso_signal(n);
    let y_true = y.clone();

    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "matern_2d_aniso".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: vec![0, 1],
                spec: MaternBasisSpec {
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 30 },
                    periodic: None,
                    length_scale: gam::terms::basis::MaternLengthScale::fixed(1.0),
                    nu: MaternNu::FiveHalves,
                    include_intercept: false,
                    identifiability: MaternIdentifiability::CenterSumToZero,
                    aniso_log_scales: Some(vec![0.0, 0.0]),
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };

    let result = gam::fit_model(FitRequest::Standard(StandardFitRequest {
        data: gam::solver::fit_orchestration::StandardFitData::shared(x),
        y: std::sync::Arc::new(y),
        weights: std::sync::Arc::new(Array1::ones(n)),
        offset: std::sync::Arc::new(Array1::zeros(n)),
        spec,
        family: LikelihoodSpec::new(
            ResponseFamily::Gaussian,
            InverseLink::Standard(StandardLink::Identity),
        ),
        options: FitOptions {
            resource_policy: gam_runtime::resource::ResourcePolicy::default_library(),
            latent_cloglog: None,
            mixture_link: None,
            optimize_mixture: false,
            sas_link: None,
            optimize_sas: false,
            compute_inference: false,
            skip_rho_posterior_inference: false,
            max_iter: 30,
            tol: 1e-6,
            nullspace_dims: vec![],
            linear_constraints: None,
            firth_bias_reduction: false,
            rho_prior: Default::default(),
            persistent_warm_start_store: None,
        },
        kappa_options: SpatialLengthScaleOptimizationOptions {
            enabled: true,
            max_outer_iter: 30,
            rel_tol: 1e-5,
        },
        wiggle: None,
        coefficient_groups: Vec::new(),
        penalty_block_gamma_priors: Vec::new(),
        latent_coord: None,
    }))
    .expect("the anisotropic Matérn fit converges");

    let FitResult::Standard(fitted) = result else {
        panic!("expected Standard fit result");
    };
    let prediction = fitted.design.design.to_dense().dot(&fitted.fit.beta);
    let residual = (&prediction - &y_true).mapv(|v| v * v).sum();
    let SmoothBasisSpec::Matern { spec, .. } = &fitted.resolvedspec.smooth_terms[0].basis else {
        panic!("expected a Matérn term");
    };
    let eta = spec.aniso_log_scales.as_deref().expect("fitted axis scales");
    assert!(
        residual.is_finite() && eta[0] > eta[1],
        "signal axis {:.4}, nuisance axis {:.4}, length scale {:?}, residual sum {residual:.4e}",
        eta[0],
        eta[1],
        spec.length_scale.resolved(),
    );
}
