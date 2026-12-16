//! The spatial length-scale (κ) search converges on a 1-D hybrid Duchon Gaussian
//! fit at every sample size from 600 to 16,000, and on the per-axis route at 600.
//! Each fit carries the certificate of its outer optimum (gam#2760) and follows
//! the curve it was given.

use gam::{
    FitRequest, FitResult, StandardFitRequest,
    basis::{
        CenterStrategy, DuchonBasisSpec, DuchonNullspaceOrder, DuchonOperatorPenaltySpec, OperatorPenaltySpec,
        OneDimensionalBoundary, SpatialIdentifiability,
    },
    estimate::FitOptions,
    smooth::{
        ShapeConstraint, SmoothBasisSpec, SmoothTermSpec, SpatialLengthScaleOptimizationOptions,
        TermCollectionSpec,
    },
    types::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink},
};
use ndarray::{Array1, Array2};
use std::time::Instant;

/// A noiseless `sin(t)` on a uniform grid.
fn simulate_1d_gaussian(n: usize) -> (Array2<f64>, Array1<f64>) {
    let mut x = Array2::<f64>::zeros((n, 1));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let t = (i as f64) / (n as f64 - 1.0) * 6.0 - 3.0;
        x[[i, 0]] = t;
        // gentle smooth signal — a well-conditioned target for the κ optimizer
        y[i] = (t).sin();
    }
    (x, y)
}

fn spec_1d(aniso: bool) -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "duchon_1d".to_string(),
            basis: SmoothBasisSpec::Duchon {
                feature_cols: vec![0],
                spec: DuchonBasisSpec {
                    radial_reparam: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 12 },
                    periodic: None,
                    length_scale: Some(gam::basis::MaternLengthScale::auto_resolved(1.0)),
                    power: 1.0,
                    nullspace_order: DuchonNullspaceOrder::Linear,
                    identifiability: SpatialIdentifiability::default(),
                    // None routes the isotropic κ optimizer; Some(_) routes the
                    // per-axis optimizer even for a single axis.
                    aniso_log_scales: if aniso { Some(vec![0.0]) } else { None },
                    operator_penalties: DuchonOperatorPenaltySpec {
                        mass: OperatorPenaltySpec::Active {
                            initial_log_lambda: 0.0,
                            prior: None,
                        },
                        tension: OperatorPenaltySpec::Active {
                            initial_log_lambda: 0.0,
                            prior: None,
                        },
                        stiffness: OperatorPenaltySpec::Active {
                            initial_log_lambda: 0.0,
                            prior: None,
                        },
                    },
                    boundary: OneDimensionalBoundary::Open,
                },
                // PRODUCTION geometry: None lets the 1-D axis auto-standardize
                // (#1214/#1215), the real default-fit path. An input_scale:[1.0]
                // pin would be a gamed gate masking the open geometry gap.
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
        level: Default::default(),
    }
}

fn fit_options() -> FitOptions {
    FitOptions {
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
    }
}

/// The outer certificate of one converged fit that follows `sin(t)`, or what is
/// wrong with it, so the test can tabulate every cell before it asserts. The fit has three active
/// penalties and κ, so an outer coordinate always exists and a missing
/// certificate is a defect.
fn certified_fit(n: usize, aniso: bool) -> Result<String, String> {
    let (x, y) = simulate_1d_gaussian(n);
    let truth = y.clone();
    let result = gam::fit_model(FitRequest::Standard(StandardFitRequest {
        data: gam::solver::fit_orchestration::StandardFitData::shared(x),
        y: std::sync::Arc::new(y),
        weights: std::sync::Arc::new(Array1::ones(n)),
        offset: std::sync::Arc::new(Array1::zeros(n)),
        spec: spec_1d(aniso),
        family: LikelihoodSpec::new(
            ResponseFamily::Gaussian,
            InverseLink::Standard(StandardLink::Identity),
        ),
        options: fit_options(),
        kappa_options: SpatialLengthScaleOptimizationOptions {
            enabled: true,
            rel_tol: 1e-5,
            ..Default::default()
        },
        wiggle: None,
        coefficient_groups: Vec::new(),
        penalty_block_gamma_priors: Vec::new(),
        latent_coord: None,
    }))
    .map_err(|e| format!("{e:?}"))?;
    let FitResult::Standard(s) = result else {
        return Err("expected Standard fit result".to_string());
    };
    // A search that ends at a flat curve or a line has a certificate too. The best line misses
    // `sin(t)` by 0.9 here; a cubic spline on 12 even knots by (5/384)·h⁴ = 1.2e-3.
    let errors = s.design.design.to_dense().dot(&s.fit.beta) - &truth;
    let worst = errors.iter().fold(0.0_f64, |top, error| top.max(error.abs()));
    if !errors.iter().all(|error| error.abs() <= 1e-2) {
        return Err(format!("the fit misses sin(t) by {worst:.3e}"));
    }
    let certificate = s
        .fit
        .convergence_evidence()
        .outer_certificate()
        .ok_or("the fit carries no certificate of its outer optimum")?;
    Ok(format!(
        "misses sin(t) by {worst:.1e} V={:?} rho={:?} outer_iters={} | {}",
        s.fit.reml_score(),
        s.fit.log_lambdas.to_vec(),
        s.fit.outer_iterations,
        certificate.summary(),
    ))
}

/// Every rung crosses the regime where the scalar-ρ incumbent used to fall
/// outside the joint search's box, and the larger ones the regime where the
/// gradient's rounding used to exceed its bound (gam#2760).
#[test]
fn kappa_search_converges_with_a_certificate_at_every_sample_size() {
    let mut refusals = Vec::new();
    for (n, aniso) in [
        (600, false),
        (600, true),
        (800, false),
        (1_000, false),
        (1_200, false),
        (2_000, false),
        (4_000, false),
        (8_000, false),
        (16_000, false),
    ] {
        let start = Instant::now();
        let outcome = certified_fit(n, aniso);
        eprintln!(
            "[kappa-ladder] n={n:>6} aniso={aniso} ({:.1}s) {outcome:?}",
            start.elapsed().as_secs_f64()
        );
        if let Err(reason) = outcome {
            refusals.push(format!("n={n} aniso={aniso}: {reason}"));
        }
    }
    assert!(
        refusals.is_empty(),
        "the κ search must converge against its own stationarity bound at every sample size; \
         refused at:\n  - {}",
        refusals.join("\n  - ")
    );
}
