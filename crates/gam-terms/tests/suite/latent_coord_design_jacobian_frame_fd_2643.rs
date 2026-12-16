//! FD gate for #2643: the latent-coordinate design Jacobian must be the
//! derivative of the design the fit actually builds.
//!
//! `LatentCoordDesignDerivative::{new_matern,new_duchon}` are handed the
//! metadata's `centers` (STANDARDIZED, `x / input_scale`) together with its
//! `length_scale` (ORIGINAL units), and evaluate both against the RAW latent
//! coordinates. Three frames meet in one kernel evaluation, and the result is
//! the analytic `∂X/∂t` that `LatentCoordDerivativeOp` uses to steer the joint
//! `[rho, latent]` REML directions.
//!
//! The ground truth here is not a hand-written formula — it is
//! `build_term_collection_design` itself, which is literally what the
//! latent-coordinate driver re-runs on every θ (`spatial_optimization.rs`
//! `ensure_theta` writes the raw latent values into `data` and rebuilds through
//! the frozen spec). Central-differencing that rebuild is therefore the
//! definition of the quantity the operator claims to supply.
//!
//! Why this test did not exist: nothing pinned `local_design_jacobian_row` at
//! all, and — this is the trap — the defect is INVISIBLE at `input_scale == 1`,
//! where the standardized and original frames coincide. Any fixture built on
//! unit-spread latents passes while the shipped code is wrong. The
//! `input_scale == 1` arm below is kept precisely so a future reader can see
//! that the sensitivity is to σ and to nothing else.

use gam_terms::basis::BasisMetadata;
use gam_terms::basis::{
    CenterStrategy, DuchonBasisSpec, DuchonOperatorPenaltySpec, LatentCoordDesignDerivative,
    LocalDesignJacobianProvider, MaternBasisSpec, MaternIdentifiability, MaternLengthScale,
    MaternNu, OneDimensionalBoundary, SpatialIdentifiability, duchon_cubic_default,
};
use gam_terms::latent::{LatentCoordValues, LatentIdMode, LatentManifold};
use gam_terms::smooth::input_standardization::estimate_isotropic_scale;
use gam_terms::smooth::{
    ShapeConstraint, SmoothBasisSpec, SmoothTermSpec, TermCollectionSpec,
    build_term_collection_design, freeze_term_collection_from_design,
};
use ndarray::{Array1, Array2, s};

/// The user-facing kernel range, in ORIGINAL covariate units.
const USER_LENGTH_SCALE: f64 = 1.3;

/// Deterministic latent cloud whose realized `input_scale` is exactly
/// `target_sigma`.
///
/// The base point set is rescaled by `target_sigma / σ(base)` with `σ(base)`
/// MEASURED rather than written down, so the arms below name the frame ratio
/// they exercise instead of carrying a fitted normalizing literal.
fn latent_data(target_sigma: f64) -> Array2<f64> {
    let base: [[f64; 2]; 10] = [
        [-1.20, -0.40],
        [-0.65, 0.85],
        [-0.10, -0.95],
        [0.35, 0.30],
        [0.90, 1.15],
        [1.45, -0.20],
        [0.15, 1.50],
        [1.25, 0.55],
        [-0.85, 0.10],
        [0.60, -1.30],
    ];
    let mut data = Array2::<f64>::zeros((base.len(), 2));
    for (row, values) in base.iter().enumerate() {
        data[[row, 0]] = values[0];
        data[[row, 1]] = values[1];
    }
    let base_sigma = estimate_isotropic_scale(data.view())
        .expect("base isotropic scale")
        .get();
    data.mapv_inplace(|value| value * target_sigma / base_sigma);
    data
}

fn matern_basis() -> SmoothBasisSpec {
    SmoothBasisSpec::Matern {
        feature_cols: vec![0, 1],
        spec: MaternBasisSpec {
            center_strategy: CenterStrategy::EqualMass { num_centers: 5 },
            periodic: None,
            length_scale: MaternLengthScale::fixed(USER_LENGTH_SCALE),
            nu: MaternNu::FiveHalves,
            include_intercept: false,
            double_penalty: false,
            identifiability: MaternIdentifiability::None,
            aniso_log_scales: None,
        },
        input_scale: None,
    }
}

/// The scale-free Duchon smooth a formula asks for by default. In two dimensions
/// its power is one half, so its kernel `r³` is not of integer order.
fn default_duchon_basis() -> SmoothBasisSpec {
    let (nullspace_order, power) = duchon_cubic_default(2);
    assert_eq!(power, 0.5);
    SmoothBasisSpec::Duchon {
        feature_cols: vec![0, 1],
        spec: DuchonBasisSpec {
            center_strategy: CenterStrategy::EqualMass { num_centers: 7 },
            periodic: None,
            length_scale: None,
            power,
            nullspace_order,
            identifiability: SpatialIdentifiability::None,
            aniso_log_scales: None,
            operator_penalties: DuchonOperatorPenaltySpec::all_disabled(),
            boundary: OneDimensionalBoundary::Open,
            radial_reparam: None,
        },
        input_scale: None,
    }
}

fn fresh_spec(basis: SmoothBasisSpec) -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "latent_smooth".to_string(),
            basis,
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
        level: Default::default(),
    }
}

/// The design row the fit actually uses at latent configuration `data`.
///
/// `spec` must already be FROZEN (carrying `input_scale: Some(σ)` and
/// `CenterStrategy::UserProvided`), so σ and the centers are held fixed and the
/// only thing the difference quotient moves is the latent coordinate.
fn design_row(data: &Array2<f64>, spec: &TermCollectionSpec, row: usize) -> Array1<f64> {
    let built = build_term_collection_design(data.view(), spec).expect("design rebuild");
    // The operator's Jacobian spans this TERM's columns, not the collection's:
    // the assembled design also carries the parametric block. Offset the term's
    // local range by the smooth block's start exactly as the latent-coordinate
    // driver does when it hands columns to `LatentCoordDerivativeOp`.
    let p_total = built.design.ncols();
    let smooth_start = p_total.saturating_sub(built.smooth.total_smooth_cols());
    let range = &built.smooth.terms[0].coeff_range;
    let dense = built.design.to_dense();
    dense
        .row(row)
        .slice(s![smooth_start + range.start..smooth_start + range.end])
        .to_owned()
}

/// `∂ X[row, :] / ∂ t[row, axis]` by central difference of the production
/// rebuild.
fn finite_difference_row(
    data: &Array2<f64>,
    spec: &TermCollectionSpec,
    row: usize,
    axis: usize,
    step: f64,
) -> Array1<f64> {
    let mut plus = data.clone();
    plus[[row, axis]] += step;
    let mut minus = data.clone();
    minus[[row, axis]] -= step;
    let forward = design_row(&plus, spec, row);
    let backward = design_row(&minus, spec, row);
    (forward - backward) / (2.0 * step)
}

/// Build the operator exactly the way the latent-coordinate driver does
/// (`spatial_optimization.rs`, the `SmoothBasisSpec::Matern` and `Duchon` arms):
/// metadata `centers` and metadata `length_scale`, paired with the raw latent
/// values.
fn operator_under_test(
    data: &Array2<f64>,
    metadata: &BasisMetadata,
) -> LatentCoordDesignDerivative {
    let latent = std::sync::Arc::new(LatentCoordValues::from_matrix_with_manifold(
        data.view(),
        LatentIdMode::None,
        LatentManifold::Euclidean,
    ));
    match metadata {
        BasisMetadata::Matern {
            centers,
            length_scale,
            nu,
            include_intercept,
            identifiability_transform,
            input_scale,
            ..
        } => LatentCoordDesignDerivative::new_matern(
            latent,
            std::sync::Arc::new(centers.clone()),
            *input_scale,
            *length_scale,
            *nu,
            *include_intercept,
            identifiability_transform.clone(),
        ),
        BasisMetadata::Duchon {
            centers,
            length_scale,
            power,
            nullspace_order,
            identifiability_transform,
            input_scale,
            radial_reparam,
            ..
        } => LatentCoordDesignDerivative::new_duchon(
            latent,
            std::sync::Arc::new(centers.clone()),
            *input_scale,
            *length_scale,
            *power,
            *nullspace_order,
            radial_reparam.as_ref(),
            identifiability_transform.clone(),
        ),
        _ => panic!("fixture must produce Matérn or Duchon metadata"),
    }
    .expect("latent design derivative")
}

/// Worst relative disagreement between the analytic Jacobian and the central
/// difference, over a spread of (row, axis) pairs.
fn worst_relative_error(basis: SmoothBasisSpec, target_sigma: f64) -> (f64, f64) {
    let data = latent_data(target_sigma);
    let sigma = estimate_isotropic_scale(data.view())
        .expect("isotropic scale")
        .get();

    // Fit-time build, then freeze — this is the state the optimizer starts from.
    let fresh = fresh_spec(basis);
    let built = build_term_collection_design(data.view(), &fresh).expect("fresh design");
    let frozen = freeze_term_collection_from_design(&fresh, &built).expect("freeze");
    let metadata = built.smooth.terms[0].metadata.clone();

    let derivative = operator_under_test(&data, &metadata);

    // Step chosen relative to the coordinate spread so the central difference
    // sits near its own optimum (h ~ cbrt(eps) · scale) rather than in
    // cancellation or truncation.
    let step = f64::EPSILON.cbrt() * target_sigma.max(1e-3);

    let mut worst = 0.0_f64;
    for row in [0usize, 3, 7] {
        for axis in 0..2 {
            let analytic = derivative
                .local_design_jacobian_row(row, axis)
                .expect("analytic local design jacobian");
            let numeric = finite_difference_row(&data, &frozen, row, axis, step);
            assert_eq!(
                analytic.len(),
                numeric.len(),
                "analytic and FD Jacobian rows must span the same design columns"
            );
            // Scale the denominator on the LARGER of the two magnitudes so a
            // near-zero analytic value cannot make a large disagreement look
            // small, and add an absolute floor so exact zeros are comparable.
            let magnitude = analytic
                .iter()
                .chain(numeric.iter())
                .fold(0.0_f64, |acc, value| acc.max(value.abs()));
            let denominator = magnitude.max(1e-8);
            for (a, n) in analytic.iter().zip(numeric.iter()) {
                worst = worst.max((a - n).abs() / denominator);
            }
        }
    }
    eprintln!("[2643] sigma={sigma:.6} worst_relative_error={worst:.6e} step={step:.3e}");
    (sigma, worst)
}

/// The frame-agnostic control: at `input_scale == 1` the standardized and
/// original frames coincide, so the operator is correct *by coincidence*.
///
/// This arm is the reason the defect survived — it is what any fixture built on
/// unit-spread latents measures, and it passes on the broken code. It stays so
/// that a regression which reintroduces the frame error is still visibly a
/// σ-dependent one and cannot be explained away as a tolerance problem.
#[test]
fn latent_design_jacobian_agrees_with_the_rebuild_when_the_input_scale_is_one() {
    let (sigma, worst) = worst_relative_error(matern_basis(), 1.0);
    assert!(
        (sigma - 1.0).abs() < 5e-3,
        "control arm must sit at input_scale = 1, got sigma = {sigma}"
    );
    assert!(
        worst < 1e-5,
        "at input_scale = 1 the analytic latent design Jacobian must match the \
         central difference of the realized rebuild; worst relative error = {worst:e}"
    );
}

/// σ ≈ 0.29 — the spread a `LatentInitSpec::Random` initialisation produces
/// (`deterministic_unit(..) - 0.5`, sd ≈ 0.289 per axis).
#[test]
fn latent_design_jacobian_agrees_with_the_rebuild_at_a_small_input_scale() {
    let (sigma, worst) = worst_relative_error(matern_basis(), 0.289);
    assert!(
        sigma < 0.5,
        "this arm must exercise input_scale well below one, got sigma = {sigma}"
    );
    assert!(
        worst < 1e-5,
        "the analytic latent design Jacobian must be the derivative of the design \
         the fit rebuilds, at every input scale — not only at one. \
         sigma = {sigma}, worst relative error = {worst:e}"
    );
}

/// σ ≈ 0.74 — the spread the DEFAULT `LatentInitSpec::Pca` produces for d = 2
/// (axis 0 sd ≈ 1, remaining axes sd ≈ 0.289).
///
/// Two initialisations, two different σ, one gate: if only one arm moves, the
/// frame story is incomplete and the disagreement is something else.
#[test]
fn latent_design_jacobian_agrees_with_the_rebuild_at_the_default_pca_input_scale() {
    let (sigma, worst) = worst_relative_error(matern_basis(), 0.74);
    assert!(
        (0.5..1.0).contains(&sigma),
        "this arm must exercise the default Pca-init input scale, got sigma = {sigma}"
    );
    assert!(
        worst < 1e-5,
        "the analytic latent design Jacobian must be the derivative of the design \
         the fit rebuilds, at every input scale — not only at one. \
         sigma = {sigma}, worst relative error = {worst:e}"
    );
}

/// The operator used to round the kernel's order down to an integer, so for this
/// kernel it returned the derivative of `r² log r` instead of `r³`.
#[test]
fn latent_design_jacobian_agrees_with_the_rebuild_for_a_fractional_duchon_order() {
    let (sigma, worst) = worst_relative_error(default_duchon_basis(), 0.74);
    assert!(
        worst < 1e-5,
        "the analytic latent design Jacobian must be the derivative of the design \
         the fit rebuilds, for a Duchon kernel of fractional order too. \
         sigma = {sigma}, worst relative error = {worst:e}"
    );
}
