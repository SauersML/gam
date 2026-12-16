//! The spatial length-scale (κ) search converges on a 1-D hybrid Duchon Gaussian
//! fit, on both optimizer routes and at every sample size of a short ladder
//! (gam#2760). `kappa_loop_n_scaling_ladder_probe` reads the certificate of the
//! same fixture at larger `n`.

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

/// Wall-clock seconds of one converged fit, or why it failed, so a test can
/// tabulate every cell before it asserts.
fn run_fit(n: usize, aniso: bool) -> Result<f64, String> {
    let (x, y) = simulate_1d_gaussian(n);
    let weights = Array1::ones(n);
    let offset = Array1::zeros(n);
    let kappa_options = SpatialLengthScaleOptimizationOptions {
        enabled: true,
        rel_tol: 1e-5,
        ..Default::default()
    };

    let t0 = Instant::now();
    let result = gam::fit_model(FitRequest::Standard(StandardFitRequest {
        data: gam::solver::fit_orchestration::StandardFitData::shared(x),
        y: std::sync::Arc::new(y),
        weights: std::sync::Arc::new(weights),
        offset: std::sync::Arc::new(offset),
        spec: spec_1d(aniso),
        family: LikelihoodSpec::new(
            ResponseFamily::Gaussian,
            InverseLink::Standard(StandardLink::Identity),
        ),
        options: fit_options(),
        kappa_options,
        wiggle: None,
        coefficient_groups: Vec::new(),
        penalty_block_gamma_priors: Vec::new(),
        latent_coord: None,
    }))
    .map_err(|e| format!("{e:?}"))?;
    let dt = t0.elapsed().as_secs_f64();

    match result {
        FitResult::Standard(s) => {
            if !s.fit.beta.iter().all(|v: &f64| v.is_finite()) {
                return Err("non-finite coefficients".to_string());
            }
            // `sin(t)` has unit-order amplitude, so a smooth that tracks it has a
            // non-trivial coefficient norm; a flattened fit does not.
            let beta_norm = s.fit.beta.iter().map(|v| v * v).sum::<f64>().sqrt();
            if beta_norm < 1e-3 {
                return Err(format!(
                    "κ fit collapsed to a near-zero smooth (‖β‖={beta_norm:.3e}); it must \
                     recover the sin(t) signal"
                ));
            }
            Ok(dt)
        }
        _ => Err("expected Standard fit result".to_string()),
    }
}

/// Diagnostic: which 1-D Gaussian κ configuration actually converges? Isolates
/// the optimizer path (isotropic-analytic vs per-axis), so a non-convergence
/// can be attributed to a real gradient/optimizer defect rather than a boundary
/// solution or a bad fixture.
#[test]
fn kappa_iso_1d_convergence_diagnostic() {
    let n = 600usize;
    let configs: [(&str, bool); 2] = [("iso  ", false), ("aniso", true)];
    eprintln!("[kappa-diag] n={n}  (1-D hybrid Duchon, Gaussian-identity, single penalty)");
    let mut outcomes = Vec::new();
    for (label, aniso) in configs {
        let r = run_fit(n, aniso);
        match &r {
            Ok(seconds) => eprintln!("[kappa-diag] {label}: CONVERGED in {seconds:.3}s"),
            Err(reason) => eprintln!("[kappa-diag] {label}: FAILED — {reason}"),
        }
        outcomes.push((label, r));
    }
    // gam#2760: at `n = 600` the scalar-ρ incumbent puts 4 of 5 coordinates below
    // the old joint ρ box, which pasted its lower wall onto them. The κ box is
    // derived from the point cloud (#2902), so the two cells differ only in which
    // optimizer routes the ψ block.
    for (label, outcome) in &outcomes {
        assert!(
            outcome.is_ok(),
            "[kappa-diag] {label}: the 1-D Gaussian κ fit must converge at n={n} on every \
             optimizer route; it refused with {:?}",
            outcome.as_ref().err(),
        );
    }
    eprintln!(
        "[kappa-diag] all {} configurations converged",
        outcomes.len()
    );
}

/// Pin the sample-size threshold at which the isotropic-analytic κ optimizer
/// tips from converging to non-converging on the *same* well-conditioned 1-D
/// Duchon Gaussian fixture (gentle `y=sin(t)`, 12 centers, single penalty).
/// n=600 converges; earlier runs showed n=1000 failing with a stuck
/// `grad_norm≈1.9e3`. This sweep brackets the transition so the defect report
/// carries an exact reproducer.
///
/// GATED as of gam#2760, for the same reason as
/// `kappa_iso_1d_convergence_diagnostic`: the transition it was written to
/// bracket is gone, so "the printed sweep is the deliverable" no longer buys
/// anything a pass/fail would not. There IS no threshold now — 600, 800, 1000
/// and 1200 all converge — and that sentence is the claim worth defending. It
/// is a cheap and sharp one: this sweep runs four fits in seconds, and each of
/// them crosses the regime where the scalar-ρ incumbent falls outside the joint
/// ±12 prior, so a regression of that #2760 root cause reappears here as a rung
/// going red rather than as a wall-clock mystery at 16k.
#[test]
fn kappa_iso_1d_n_threshold_sweep() {
    eprintln!("[kappa-nthresh] iso-1D hybrid Duchon, Gaussian, single penalty");
    let mut refusals = Vec::new();
    for &n in &[600usize, 800, 1000, 1200] {
        match run_fit(n, false) {
            Ok(seconds) => eprintln!("[kappa-nthresh] n={n:>5}: CONVERGED in {seconds:.1}s"),
            Err(reason) => {
                eprintln!("[kappa-nthresh] n={n:>5}: FAILED — {reason}");
                refusals.push((n, reason));
            }
        }
    }
    assert!(
        refusals.is_empty(),
        "[kappa-nthresh] the iso-1D κ fit must converge at every rung of this sweep — there is \
         no sample-size threshold left to bracket. Refused at: {:?}",
        refusals.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
    );
}
