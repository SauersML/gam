//! The spatial length-scale (κ) outer loop costs the same per trial at every
//! sample size, and certifies its optimum at every sample size.
//!
//! The Chebyshev-in-ψ Gram tensor (#1033) serves each κ trial of a
//! Gaussian-identity fit from k×k objects. The optimizer counts the row
//! elements its trials touch, so the claim is an exact integer, zero, and not a
//! wall-clock ratio.
//!
//! The rungs also hold gam#2760: this fixture used to be refused from n = 1000
//! up, because the joint ρ box pinned the scalar-ρ incumbent on its own wall.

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

/// `y = sin(t)` on an even grid, without noise.
fn simulate_1d_gaussian(n: usize) -> (Array2<f64>, Array1<f64>) {
    let mut x = Array2::<f64>::zeros((n, 1));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let t = (i as f64) / (n as f64 - 1.0) * 6.0 - 3.0;
        x[[i, 0]] = t;
        y[i] = (t).sin();
    }
    (x, y)
}

fn spec_1d(aniso: bool) -> TermCollectionSpec {
    // A hybrid Duchon term is the basis whose κ trials the Gram tensor serves in
    // full: its penalty is re-keyed from the frozen centers. Matérn is left out
    // of that path on purpose (#1274), so it would not test this claim.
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
                    // None routes the isotropic κ optimizer (the n-free-arming
                    // case); Some(_) routes the per-axis (anisotropic) optimizer
                    // even for a single axis — the discriminator under test.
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

/// Fit the fixture at `n` rows, or say what is wrong with the fit.
fn check_kappa_fit(n: usize, aniso: bool) -> Result<(), String> {
    let (x, y) = simulate_1d_gaussian(n);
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
            ..SpatialLengthScaleOptimizationOptions::default()
        },
        wiggle: None,
        coefficient_groups: Vec::new(),
        penalty_block_gamma_priors: Vec::new(),
        latent_coord: None,
    }))
    .map_err(|e| format!("refused: {e:?}"))?;
    let FitResult::Standard(result) = result else {
        return Err("not a standard fit".to_string());
    };
    // `y = sin(t)` needs coefficients of unit order. A collapsed smooth would
    // be cheap at every n, and wrong.
    let beta_norm = result.fit.beta.dot(&result.fit.beta).sqrt();
    if !(beta_norm.is_finite() && beta_norm >= 1e-3) {
        return Err(format!("the smooth collapsed: ‖β‖ = {beta_norm:e}"));
    }
    if result
        .fit
        .convergence_evidence()
        .outer_certificate()
        .is_none()
    {
        return Err("no outer certificate".to_string());
    }
    let timing = result
        .kappa_timing
        .ok_or("the κ optimizer did not run")?;
    if timing.nfree_skip_row_touches != 0 {
        return Err(format!(
            "κ trials touched {} row elements",
            timing.nfree_skip_row_touches
        ));
    }
    Ok(())
}

#[test]
fn kappa_fit_converges_on_the_isotropic_and_the_per_axis_route() {
    for aniso in [false, true] {
        assert_eq!(check_kappa_fit(600, aniso), Ok(()), "aniso = {aniso}");
    }
}

#[test]
fn kappa_search_certifies_without_touching_rows_at_every_sample_size() {
    let failures: Vec<String> = [1_000, 4_000, 16_000]
        .into_iter()
        .filter_map(|n| {
            let error = check_kappa_fit(n, false).err()?;
            Some(format!("n = {n}: {error}"))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
