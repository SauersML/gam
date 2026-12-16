//! The searched Matérn range must recover a smooth truth from any start.
//!
//! Truth = sin(2π x), σ = 0.10, n = 240. The range starts at values in
//! {0.02, 0.05, 0.1, 0.25, 0.5, 1.0}, two orders of magnitude, and REML searches
//! it together with the smoothing parameters. A start only names where the
//! search begins, so every one must reach a fit with RMSE ≤ 0.10.
//!
//! An explicit `matern(x, length_scale=L)` is a different request: it pins the
//! range at L (#3020), so a range far below the center spacing cannot represent
//! this truth and nothing here asks it to.

use gam::basis::{
    CenterStrategy, MaternBasisSpec, MaternIdentifiability, MaternLengthScale, MaternNu,
};
use gam::estimate::FitOptions;
use gam::matrix::LinearOperator;
use gam::smooth::{
    ShapeConstraint, SmoothBasisSpec, SmoothTermSpec, SpatialLengthScaleOptimizationOptions,
    TermCollectionSpec, build_term_collection_design,
};
use gam::test_support::reference::rmse;
use gam::types::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use gam::{FitRequest, FitResult, StandardFitRequest, init_parallelism};
use ndarray::{Array1, Axis};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};
use std::sync::Arc;

fn build_data(sigma: f64, n: usize, seed: u64) -> (Array1<f64>, Array1<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let ux = Uniform::new(0.0, 1.0).expect("uniform");
    let noise = Normal::new(0.0, sigma).expect("normal");
    let mut x: Vec<f64> = (0..n).map(|_| ux.sample(&mut rng)).collect();
    x.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let y = x
        .iter()
        .map(|&t| (2.0 * std::f64::consts::PI * t).sin() + noise.sample(&mut rng))
        .collect();
    (Array1::from_vec(x), y)
}

fn matern_spec(start: f64) -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "matern(x)".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: vec![0],
                spec: MaternBasisSpec {
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 20 },
                    periodic: None,
                    length_scale: MaternLengthScale::auto_resolved(start),
                    nu: MaternNu::FiveHalves,
                    include_intercept: false,
                    double_penalty: true,
                    identifiability: MaternIdentifiability::CenterSumToZero,
                    aniso_log_scales: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
        level: Default::default(),
    }
}

/// Fit from `start` and return the predictions at `x_test` with the range REML chose.
fn fit_predict(start: f64, x: &Array1<f64>, y: &Array1<f64>, x_test: &Array1<f64>) -> (Vec<f64>, f64) {
    let n = x.len();
    let result = gam::fit_model(FitRequest::Standard(StandardFitRequest {
        data: gam::solver::fit_orchestration::StandardFitData::shared(
            x.view().insert_axis(Axis(1)).to_owned(),
        ),
        y: Arc::new(y.clone()),
        weights: Arc::new(Array1::ones(n)),
        offset: Arc::new(Array1::zeros(n)),
        spec: matern_spec(start),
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
        kappa_options: SpatialLengthScaleOptimizationOptions::default(),
        wiggle: None,
        coefficient_groups: Vec::new(),
        penalty_block_gamma_priors: Vec::new(),
        latent_coord: None,
    }))
    .unwrap_or_else(|e| panic!("matern fit started at range {start} must converge: {e:?}"));
    let FitResult::Standard(fit) = result else {
        panic!("expected standard fit")
    };
    let SmoothBasisSpec::Matern { spec, .. } = &fit.resolvedspec.smooth_terms[0].basis else {
        panic!("expected a Matérn basis in the resolved spec")
    };
    let range = spec.length_scale.resolved().expect("a fitted range");
    let new_rows = x_test.view().insert_axis(Axis(1)).to_owned();
    let design =
        build_term_collection_design(new_rows.view(), &fit.resolvedspec).expect("rebuild design");
    (design.design.apply(&fit.fit.beta).to_vec(), range)
}

#[test]
fn searched_matern_range_recovers_the_truth_from_every_start() {
    init_parallelism();
    let (x, y) = build_data(0.10, 240, 19);
    let x_test = Array1::from_shape_fn(400, |i| 0.001 + 0.998 * i as f64 / 399.0);
    let y_truth: Vec<f64> = x_test
        .iter()
        .map(|&t| (2.0 * std::f64::consts::PI * t).sin())
        .collect();

    // Budget: 0.10 ~ σ. Good 1D smooth fits reach about 0.025 on this problem.
    let budget = 0.10_f64;
    let mut violations = Vec::<String>::new();
    for start in [0.02, 0.05, 0.10, 0.25, 0.50, 1.0] {
        let (yhat, range) = fit_predict(start, &x, &y, &x_test);
        let r = rmse(&yhat, &y_truth);
        eprintln!("[matern-range] start={start:.2} fitted={range:.4} rmse={r:.4}");
        if r > budget {
            violations.push(format!(
                "start={start}: fitted range {range:.4}, rmse {r:.4} > {budget:.2}"
            ));
        }
    }
    assert!(
        violations.is_empty(),
        "the searched Matérn range depends on where the search starts:\n  - {}",
        violations.join("\n  - "),
    );
}
