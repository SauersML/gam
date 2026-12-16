//! Analytic active-face adjoint for constrained Gaussian REML.
//!
//! At a locally constant active set, `A_a beta = b_a`, every coefficient
//! perturbation lies in `null(A_a)`.  If `Z` is an orthonormal basis of that
//! tangent space and
//!
//! ```text
//! H = X' W X + lambda S,
//! P = Z (Z' H Z)^-1 Z',
//! Q = Z (Z' S Z)^+ Z',
//! ```
//!
//! then `P` is the response kernel for the constrained KKT system and `Q` is
//! the penalty pseudo-inverse on the same face.  Crucially, the formulas below
//! retain the *full affine coefficient* `beta`; replacing it by `Z' beta`
//! loses the penalty cross and constant terms whenever `b_a != 0`.

use crate::active_set::{
    feasible_point_for_linear_constraints, solve_quadratic_with_linear_constraints,
};
use crate::estimate::EstimationError;
use crate::gaussian_reml::{
    AffineFaceReml, GaussianRemlBackwardResult, GaussianRemlEigenCache,
    finish_gaussian_reml_weight_vjp, gaussian_reml_multi_closed_form_with_cache,
    rho_is_box_active,
};
use faer::Side;
use gam_linalg::faer_ndarray::{FaerCholesky, rrqr_nullspace_basis, rrqr_with_permutation};
use gam_linalg::matrix::symmetrize_in_place;
use gam_problem::LinearInequalityConstraints;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};

/// Inputs to the single-penalty constrained Gaussian REML fit.
///
/// The public operation defines one criterion in both regimes: ordinary
/// closed-form Gaussian REML when the unconstrained optimum is interior, and
/// the exact affine-face restriction of that same criterion when constraints
/// bind.  There is deliberately no generic-GAM rho prior, shrinkage floor, or
/// ALO correction hidden in this low-level primitive.
pub struct ConstrainedGaussianRemlForwardProblem<'a> {
    pub x: ArrayView2<'a, f64>,
    pub y: ArrayView2<'a, f64>,
    pub penalty: ArrayView2<'a, f64>,
    pub weights: Option<ArrayView1<'a, f64>>,
    pub constraints: Option<&'a LinearInequalityConstraints>,
    pub init_lambda: Option<f64>,
}

/// Accepted state of the constrained Gaussian REML fit.
pub struct ConstrainedGaussianRemlForwardResult {
    pub lambda: f64,
    pub coefficients: Array2<f64>,
    pub fitted: Array2<f64>,
    pub reml_score: f64,
    pub edf: f64,
    pub active_indices: Array1<u64>,
}

/// Inputs to the constrained Gaussian REML active-face VJP.
///
/// Constraint geometry is deliberately non-differentiable.  `coefficients`
/// and `lambda` are the accepted forward state; unlike the old reduced helper,
/// this routine never launches a second smoothing optimization in backward.
pub struct ConstrainedGaussianRemlBackwardProblem<'a> {
    pub x: ArrayView2<'a, f64>,
    pub y: ArrayView2<'a, f64>,
    pub penalty: ArrayView2<'a, f64>,
    pub weights: Option<ArrayView1<'a, f64>>,
    pub a_inequality: ArrayView2<'a, f64>,
    pub b_inequality: ArrayView1<'a, f64>,
    pub active_indices: ArrayView1<'a, u64>,
    pub lambda: f64,
    pub coefficients: ArrayView2<'a, f64>,
    pub grad_coefficients: Option<ArrayView2<'a, f64>>,
    pub grad_fitted: Option<ArrayView2<'a, f64>>,
    pub grad_lambda: f64,
    pub grad_log_lambda: f64,
    pub grad_reml_score: f64,
    pub grad_edf: f64,
}

struct ActiveFace {
    a: Array2<f64>,
    b: Array1<f64>,
    z: Array2<f64>,
}

struct FaceState {
    penalty: Array2<f64>,
    weights: Array1<f64>,
    beta: Array2<f64>,
    residual: Array2<f64>,
    gram: Array2<f64>,
    p_response: Array2<f64>,
    q_penalty: Array2<f64>,
    penalty_rank: usize,
    residual_df: f64,
    rho_domain: (f64, f64),
}

struct VjpAccumulator {
    x: Array2<f64>,
    y: Array2<f64>,
    penalty: Array2<f64>,
    weights: Array1<f64>,
    lambda: f64,
}

impl VjpAccumulator {
    fn zeros(n: usize, p: usize, d: usize) -> Self {
        Self {
            x: Array2::zeros((n, p)),
            y: Array2::zeros((n, d)),
            penalty: Array2::zeros((p, p)),
            weights: Array1::zeros(n),
            lambda: 0.0,
        }
    }
}

/// Fit the pure single-penalty Gaussian REML criterion on the accepted affine
/// KKT face.  The active face and smoothing parameter are alternated until the
/// constrained quadratic solve returns the same face optimized by the scalar
/// REML step.  Because there are finitely many faces, a repeated non-fixed face
/// is a typed optimization failure rather than a best-effort fit.
pub fn constrained_gaussian_reml_forward(
    problem: ConstrainedGaussianRemlForwardProblem<'_>,
) -> Result<ConstrainedGaussianRemlForwardResult, EstimationError> {
    validate_forward_problem(&problem)?;
    let canonical_constraints = problem
        .constraints
        .map(LinearInequalityConstraints::canonicalized)
        .transpose()
        .map_err(|message| EstimationError::InvalidInput(message))?;

    let unconstrained = gaussian_reml_multi_closed_form_with_cache(
        problem.x,
        problem.y,
        problem.penalty,
        problem.weights,
        problem.init_lambda,
        None,
    )?;
    let Some(constraints) = canonical_constraints.as_ref() else {
        return Ok(unconstrained_result(unconstrained));
    };
    if constraints.a.nrows() == 0 {
        return Ok(unconstrained_result(unconstrained));
    }
    // The active set is decided in units of the largest coefficient or bound. Its
    // tolerances are absolute, so in the response's own units a response of size
    // `1e-9` would hold every row active and one of size `1e9` none.
    let unit = match coefficient_scale(constraints, unconstrained.coefficients.column(0)) {
        0.0 => 1.0,
        scale => scale,
    };
    let unit_constraints =
        LinearInequalityConstraints::new(constraints.a.clone(), &constraints.b / unit)
            .map_err(EstimationError::ParameterConstraintViolation)?;
    let unconstrained_active = binding_rows(
        &unit_constraints,
        (&unconstrained.coefficients.column(0) / unit).view(),
    );
    if unconstrained_active.is_empty() {
        return Ok(unconstrained_result(unconstrained));
    }

    let n = problem.x.nrows();
    let p = problem.x.ncols();
    let penalty = symmetric_average(problem.penalty);
    let weights = problem
        .weights
        .map_or_else(|| Array1::ones(n), |values| values.to_owned());
    let weighted_x = &problem.x.to_owned() * &weights.view().insert_axis(Axis(1));
    let gram = problem.x.t().dot(&weighted_x);
    let weighted_y = &problem.y.to_owned() * &weights.view().insert_axis(Axis(1));
    let rhs = &problem.x.t().dot(&weighted_y).column(0) / unit;
    let mut beta_start =
        feasible_point_for_linear_constraints(&unit_constraints, p).ok_or_else(|| {
            EstimationError::ParameterConstraintViolation(
                "constrained Gaussian REML could not construct a feasible coefficient seed"
                    .to_string(),
            )
        })?;
    let mut rho = unconstrained.rho;
    let mut active_hint: Vec<usize> = unconstrained_active
        .iter()
        .map(|&index| index as usize)
        .collect();
    let mut visited_faces: Vec<Vec<u64>> = Vec::new();

    loop {
        let lambda = gam_problem::checked_exp_log_strength(rho)
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
        let (qp_beta, qp_active) = solve_spectral_constrained_quadratic(
            &unconstrained.cache,
            &gram,
            &penalty,
            &rhs,
            lambda,
            &beta_start,
            &unit_constraints,
            Some(&active_hint),
        )?;
        let active = binding_rows(&unit_constraints, qp_beta.view());
        if active.is_empty() {
            return Err(EstimationError::GradientUnavailable {
                context: "constrained Gaussian REML forward",
                mode: "active-face selection reached an unresolved constraint transition",
            });
        }
        let active_key = active.to_vec();
        if visited_faces.iter().any(|seen| seen == &active_key) {
            return Err(EstimationError::GradientUnavailable {
                context: "constrained Gaussian REML forward",
                mode: "active-face smoothing iteration cycles at a constraint transition",
            });
        }
        visited_faces.push(active_key);

        let face =
            active_face_from_parts(constraints.a.view(), constraints.b.view(), active.view(), p)?;
        let accepted =
            affine_face_reml(problem.x, problem.y, penalty.view(), weights.view(), &face)?
                .optimize(rho)?;

        let accepted_beta = &accepted.coefficients.column(0) / unit;
        let (qp_check, next_hint) = solve_spectral_constrained_quadratic(
            &unconstrained.cache,
            &gram,
            &penalty,
            &rhs,
            accepted.lambda,
            &accepted_beta,
            &unit_constraints,
            Some(&qp_active),
        )?;
        let next_active = binding_rows(&unit_constraints, qp_check.view());
        if next_active == active {
            let beta_scale = accepted_beta
                .iter()
                .chain(qp_check.iter())
                .fold(1.0_f64, |scale, &value| scale.max(value.abs()));
            let agreement = accepted_beta
                .iter()
                .zip(qp_check.iter())
                .fold(0.0_f64, |maximum, (&left, &right)| {
                    maximum.max((left - right).abs())
                });
            let resolution = crate::pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL * beta_scale;
            if agreement > resolution {
                return Err(EstimationError::GradientUnavailable {
                    context: "constrained Gaussian REML forward",
                    mode: "affine-face optimum does not agree with its constrained KKT solve",
                });
            }
            return Ok(ConstrainedGaussianRemlForwardResult {
                lambda: accepted.lambda,
                fitted: problem.x.dot(&accepted.coefficients),
                coefficients: accepted.coefficients,
                reml_score: accepted.score,
                edf: accepted.edf,
                active_indices: active,
            });
        }

        beta_start = qp_check;
        rho = accepted.rho;
        active_hint = next_hint;
    }
}

/// Solve the KKT problem in the same data-whitened penalty modes as REML.
/// With `M = [B, B₀]`, `MᵀGM = diag(I, 0)` and `MᵀSM = diag(δ, I)`, the map
/// `β = M diag((1 + λδ)^(-1/2), λ^(-1/2)) u` gives an identity Hessian. This keeps
/// the active-face search and its terminal audit resolved even when the penalty
/// dominates the data by more than the natural coordinates can represent. The
/// data-null block `B₀` is empty unless `G` is singular (#3366).
fn solve_spectral_constrained_quadratic(
    cache: &GaussianRemlEigenCache,
    gram: &Array2<f64>,
    penalty: &Array2<f64>,
    rhs: &Array1<f64>,
    lambda: f64,
    beta_start: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
    warm_active_set: Option<&[usize]>,
) -> Result<(Array1<f64>, Vec<usize>), EstimationError> {
    let p = rhs.len();
    let data_rank = cache.coefficient_basis.ncols();
    let mut coefficient_map = Array2::<f64>::zeros((p, p));
    coefficient_map
        .slice_mut(s![.., ..data_rank])
        .assign(&cache.coefficient_basis);
    coefficient_map
        .slice_mut(s![.., data_rank..])
        .assign(&cache.data_null_basis);
    // M⁻¹β = [BᵀGβ; B₀ᵀSβ]: no inverse of the ill-conditioned penalized Hessian is formed.
    let mut transformed_start = Array1::<f64>::zeros(p);
    transformed_start
        .slice_mut(s![..data_rank])
        .assign(&cache.coefficient_basis.t().dot(&gram.dot(beta_start)));
    transformed_start
        .slice_mut(s![data_rank..])
        .assign(&cache.data_null_basis.t().dot(&penalty.dot(beta_start)));
    for index in 0..p {
        let curvature = if index < data_rank {
            1.0 + lambda * cache.classified_penalty_eigenvalue(index)
        } else {
            lambda
        };
        let scale = curvature.sqrt();
        coefficient_map
            .column_mut(index)
            .mapv_inplace(|value| value / scale);
        transformed_start[index] *= scale;
    }
    let transformed_constraints = LinearInequalityConstraints::new(
        constraints.a.dot(&coefficient_map),
        constraints.b.clone(),
    )
    .map_err(EstimationError::ParameterConstraintViolation)?;
    let (transformed_beta, active) = solve_quadratic_with_linear_constraints(
        &Array2::eye(p),
        &coefficient_map.t().dot(rhs),
        &transformed_start,
        &transformed_constraints,
        warm_active_set,
    )?;
    Ok((coefficient_map.dot(&transformed_beta), active))
}

fn validate_forward_problem(
    problem: &ConstrainedGaussianRemlForwardProblem<'_>,
) -> Result<(), EstimationError> {
    let n = problem.x.nrows();
    let p = problem.x.ncols();
    if problem.y.dim() != (n, 1) || problem.penalty.dim() != (p, p) {
        crate::bail_invalid_estim!(
            "constrained Gaussian REML forward input shapes are inconsistent"
        );
    }
    if let Some(weights) = problem.weights
        && weights.len() != n
    {
        crate::bail_invalid_estim!(
            "constrained Gaussian REML weights length {} does not match row count {n}",
            weights.len()
        );
    }
    if let Some(constraints) = problem.constraints
        && (constraints.a.ncols() != p || constraints.b.len() != constraints.a.nrows())
    {
        crate::bail_invalid_estim!(
            "constrained Gaussian REML constraint dimensions are inconsistent"
        );
    }
    if problem
        .x
        .iter()
        .chain(problem.y.iter())
        .chain(problem.penalty.iter())
        .any(|value| !value.is_finite())
    {
        crate::bail_invalid_estim!("constrained Gaussian REML inputs must be finite");
    }
    if let Some(weights) = problem.weights
        && weights
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
    {
        crate::bail_invalid_estim!(
            "constrained Gaussian REML weights must be finite and non-negative"
        );
    }
    Ok(())
}

fn unconstrained_result(
    result: crate::gaussian_reml::GaussianRemlMultiResult,
) -> ConstrainedGaussianRemlForwardResult {
    ConstrainedGaussianRemlForwardResult {
        lambda: result.lambda,
        coefficients: result.coefficients,
        fitted: result.fitted,
        reml_score: result.reml_score,
        edf: result.edf,
        active_indices: Array1::zeros(0),
    }
}

/// The largest coefficient or bound: the scale a slack of unit rows is read at.
fn coefficient_scale(constraints: &LinearInequalityConstraints, beta: ArrayView1<'_, f64>) -> f64 {
    beta.iter()
        .chain(constraints.b.iter())
        .fold(0.0_f64, |scale, value| scale.max(value.abs()))
}

fn binding_rows(
    constraints: &LinearInequalityConstraints,
    beta: ArrayView1<'_, f64>,
) -> Array1<u64> {
    let resolution = crate::pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL
        * coefficient_scale(constraints, beta);
    let mut active = Vec::new();
    for row in 0..constraints.a.nrows() {
        let normal = constraints.a.row(row);
        if normal.iter().all(|&value| value == 0.0) {
            continue;
        }
        let slack = normal.dot(&beta) - constraints.b[row];
        if slack <= resolution {
            active.push(row as u64);
        }
    }
    Array1::from_vec(active)
}

/// The REML problem of `face`, for the forward fit and its adjoint alike, so both
/// read one penalty rank and one ρ domain.
fn affine_face_reml(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    face: &ActiveFace,
) -> Result<AffineFaceReml, EstimationError> {
    // The minimum-norm point of `A_aβ = b_a`.
    let normal_coordinates = face
        .a
        .dot(&face.a.t())
        .cholesky(Side::Lower)
        .map_err(EstimationError::LinearSystemSolveFailed)?
        .solvevec(&face.b);
    let particular = face.a.t().dot(&normal_coordinates).insert_axis(Axis(1));
    AffineFaceReml::new(x, y, penalty, weights, face.z.clone(), particular)
}

/// Exact VJP on a certified, locally constant affine active face.
pub fn constrained_gaussian_reml_backward(
    problem: ConstrainedGaussianRemlBackwardProblem<'_>,
) -> Result<GaussianRemlBackwardResult, EstimationError> {
    validate_problem(&problem)?;
    let constraints = LinearInequalityConstraints::new(
        problem.a_inequality.to_owned(),
        problem.b_inequality.to_owned(),
    )
    .and_then(|constraints| constraints.canonicalized())
    .map_err(EstimationError::InvalidInput)?;
    let face = active_face_from_parts(
        constraints.a.view(),
        constraints.b.view(),
        problem.active_indices,
        problem.x.ncols(),
    )?;
    let state = face_state(&problem, &face)?;
    certify_strict_complementarity(&problem, &state, &face, &constraints)?;

    let n = problem.x.nrows();
    let p = problem.x.ncols();
    let d = problem.y.ncols();
    let mut out = VjpAccumulator::zeros(n, p, d);

    // Coefficient and fitted-value outputs share the KKT mode-response channel.
    let mut mode_seed = Array2::<f64>::zeros((p, d));
    if let Some(seed) = problem.grad_coefficients {
        mode_seed += &seed;
    }
    if let Some(seed) = problem.grad_fitted {
        mode_seed += &problem.x.t().dot(&seed);
        out.x += &seed.dot(&state.beta.t());
    }
    add_mode_vjp(&problem, &state, mode_seed.view(), 1.0, &mut out);

    out.lambda += problem.grad_lambda;
    out.lambda += problem.grad_log_lambda / problem.lambda;

    if problem.grad_reml_score != 0.0 {
        add_score_vjp(&problem, &state, problem.grad_reml_score, &mut out);
    }
    if problem.grad_edf != 0.0 {
        add_face_edf_vjp(&problem, &state, problem.grad_edf, &mut out);
    }

    // Every output other than the optimized score itself can pull through the
    // stationary smoothing root.  At an optimizer box face rho is locally
    // constant, so that root channel is exactly absent.
    if out.lambda != 0.0 && !rho_is_box_active(problem.lambda.ln(), state.rho_domain) {
        let curvature = rho_score_curvature(&problem, &state);
        let scale = rho_curvature_scale(&problem, &state);
        let resolution = f64::EPSILON.sqrt() * ((n + p + d).max(1) as f64).sqrt() * scale.max(1.0);
        if !curvature.is_finite() || curvature <= resolution {
            return Err(EstimationError::GradientUnavailable {
                context: "constrained Gaussian REML backward",
                mode: "active-face smoothing root has unresolved curvature",
            });
        }
        let root_seed = -problem.lambda * out.lambda / curvature;
        // The explicit lambda cotangent has now been consumed by the implicit
        // root.  The public result has no lambda-gradient field.
        add_rho_score_vjp(&problem, &state, root_seed, &mut out);
    }

    finish_gaussian_reml_weight_vjp(
        state.weights.view(),
        d,
        problem.grad_reml_score,
        &mut out.weights,
    );
    symmetrize_in_place(&mut out.penalty);
    Ok(GaussianRemlBackwardResult {
        grad_x: out.x,
        grad_y: out.y,
        grad_penalty: out.penalty,
        grad_weights: out.weights,
    })
}

fn validate_problem(
    problem: &ConstrainedGaussianRemlBackwardProblem<'_>,
) -> Result<(), EstimationError> {
    let n = problem.x.nrows();
    let p = problem.x.ncols();
    let d = problem.y.ncols();
    if d != 1 {
        crate::bail_invalid_estim!(
            "constrained Gaussian REML backward requires one response column; got {d}"
        );
    }
    if problem.y.nrows() != n
        || problem.penalty.dim() != (p, p)
        || problem.coefficients.dim() != (p, d)
        || problem.a_inequality.ncols() != p
        || problem.b_inequality.len() != problem.a_inequality.nrows()
    {
        crate::bail_invalid_estim!(
            "constrained Gaussian REML backward input shapes are inconsistent"
        );
    }
    if problem.active_indices.is_empty() {
        crate::bail_invalid_estim!(
            "constrained Gaussian REML active-face backward requires a non-empty active set"
        );
    }
    if let Some(weights) = problem.weights
        && weights.len() != n
    {
        crate::bail_invalid_estim!(
            "constrained Gaussian REML weights length {} does not match row count {n}",
            weights.len()
        );
    }
    if let Some(seed) = problem.grad_coefficients
        && seed.dim() != (p, d)
    {
        crate::bail_invalid_estim!(
            "constrained Gaussian REML coefficient cotangent shape mismatch"
        );
    }
    if let Some(seed) = problem.grad_fitted
        && seed.dim() != (n, d)
    {
        crate::bail_invalid_estim!("constrained Gaussian REML fitted cotangent shape mismatch");
    }
    if !problem.lambda.is_finite() || problem.lambda <= 0.0 {
        crate::bail_invalid_estim!(
            "constrained Gaussian REML backward requires a positive finite lambda"
        );
    }
    let all_finite = problem
        .x
        .iter()
        .chain(problem.y.iter())
        .chain(problem.penalty.iter())
        .chain(problem.coefficients.iter())
        .chain(problem.a_inequality.iter())
        .chain(problem.b_inequality.iter())
        .all(|value| value.is_finite());
    if !all_finite {
        crate::bail_invalid_estim!("constrained Gaussian REML backward inputs must be finite");
    }
    if let Some(weights) = problem.weights
        && weights
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
    {
        crate::bail_invalid_estim!(
            "constrained Gaussian REML weights must be finite and non-negative"
        );
    }
    Ok(())
}

fn active_face_from_parts(
    a_inequality: ArrayView2<'_, f64>,
    b_inequality: ArrayView1<'_, f64>,
    active_indices: ArrayView1<'_, u64>,
    p: usize,
) -> Result<ActiveFace, EstimationError> {
    let mut seen = vec![false; a_inequality.nrows()];
    let mut active = Array2::<f64>::zeros((active_indices.len(), p));
    let mut active_bounds = Array1::<f64>::zeros(active_indices.len());
    for (row, &raw_index) in active_indices.iter().enumerate() {
        let index = raw_index as usize;
        if index >= a_inequality.nrows() {
            crate::bail_invalid_estim!(
                "constrained Gaussian REML active index {index} is out of range"
            );
        }
        if seen[index] {
            crate::bail_invalid_estim!(
                "constrained Gaussian REML active index {index} occurs more than once"
            );
        }
        seen[index] = true;
        active.row_mut(row).assign(&a_inequality.row(index));
        active_bounds[row] = b_inequality[index];
    }

    // Canonicalize a redundant representation to independent face equations.
    // RRQR is run on A_a' so its pivoted columns name active constraint rows.
    let active_t = active.t().to_owned();
    let rrqr =
        rrqr_with_permutation(&active_t).map_err(EstimationError::LinearSystemSolveFailed)?;
    if rrqr.rank == 0 {
        return Err(EstimationError::GradientUnavailable {
            context: "constrained Gaussian REML backward",
            mode: "active constraint rows have zero numerical rank",
        });
    }
    let mut a = Array2::<f64>::zeros((rrqr.rank, p));
    let mut b = Array1::<f64>::zeros(rrqr.rank);
    for (row, &source) in rrqr.column_permutation.iter().take(rrqr.rank).enumerate() {
        a.row_mut(row).assign(&active.row(source));
        b[row] = active_bounds[source];
    }
    let (z, rank) = rrqr_nullspace_basis(&a.t().to_owned())
        .map_err(EstimationError::LinearSystemSolveFailed)?;
    if rank != rrqr.rank {
        return Err(EstimationError::GradientUnavailable {
            context: "constrained Gaussian REML backward",
            mode: "active-face rank certificate is inconsistent",
        });
    }
    Ok(ActiveFace { a, b, z })
}

fn face_state(
    problem: &ConstrainedGaussianRemlBackwardProblem<'_>,
    face: &ActiveFace,
) -> Result<FaceState, EstimationError> {
    let n = problem.x.nrows();
    let penalty = symmetric_average(problem.penalty);
    let weights = problem
        .weights
        .map_or_else(|| Array1::ones(n), |values| values.to_owned());
    let beta = problem.coefficients.to_owned();
    let fitted = problem.x.dot(&beta);
    let residual = problem.y.to_owned() - &fitted;
    let weighted_x = &problem.x.to_owned() * &weights.view().insert_axis(Axis(1));
    let gram = problem.x.t().dot(&weighted_x);

    let reml = affine_face_reml(problem.x, problem.y, penalty.view(), weights.view(), face)?;
    Ok(FaceState {
        p_response: reml.response_kernel(problem.lambda)?,
        q_penalty: reml.penalty_pseudoinverse()?,
        penalty_rank: reml.penalty_rank(),
        residual_df: reml.residual_df(),
        rho_domain: reml.rho_domain(),
        penalty,
        weights,
        beta,
        residual,
        gram,
    })
}

fn certify_strict_complementarity(
    problem: &ConstrainedGaussianRemlBackwardProblem<'_>,
    state: &FaceState,
    face: &ActiveFace,
    constraints: &LinearInequalityConstraints,
) -> Result<(), EstimationError> {
    let p = problem.x.ncols();
    let beta = state.beta.column(0);
    let tolerance = crate::pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL
        * coefficient_scale(constraints, beta);
    let mut active_mask = vec![false; constraints.a.nrows()];
    for &index in problem.active_indices {
        active_mask[index as usize] = true;
    }
    for row in 0..constraints.a.nrows() {
        let a = constraints.a.row(row);
        if a.iter().all(|&value| value == 0.0) {
            continue;
        }
        let slack = a.dot(&beta) - constraints.b[row];
        if active_mask[row] {
            if slack.abs() > tolerance {
                return Err(EstimationError::GradientUnavailable {
                    context: "constrained Gaussian REML backward",
                    mode: "reported active row is not on the accepted face",
                });
            }
        } else if slack <= tolerance {
            return Err(EstimationError::GradientUnavailable {
                context: "constrained Gaussian REML backward",
                mode: "inactive constraint is not strictly separated from the face",
            });
        }
    }

    // Stationarity for A beta >= b is grad f - A' mu = 0, mu >= 0.
    let weighted_residual = &state.residual.column(0) * &state.weights;
    let penalty_gradient = problem.lambda * state.penalty.dot(&beta);
    let gradient = &penalty_gradient - &problem.x.t().dot(&weighted_residual);
    let normal_gram = face.a.dot(&face.a.t());
    let normal_inverse = normal_gram
        .cholesky(Side::Lower)
        .map_err(EstimationError::LinearSystemSolveFailed)?
        .solve_mat(&Array2::<f64>::eye(face.a.nrows()));
    let multipliers = normal_inverse.dot(&face.a.dot(&gradient));
    let reconstructed = face.a.t().dot(&multipliers);
    let residual = &gradient - &reconstructed;
    let residual_inf = residual
        .iter()
        .fold(0.0_f64, |scale, &value| scale.max(value.abs()));
    // The operands whose cancellation leaves the gradient, which is itself rounding
    // on a weakly active face.
    let response_gradient = problem.x.t().dot(&(&problem.y.column(0) * &state.weights));
    let gradient_scale = penalty_gradient
        .iter()
        .chain(response_gradient.iter())
        .chain(reconstructed.iter())
        .fold(0.0_f64, |scale, &value| scale.max(value.abs()));
    let arithmetic_uncertainty =
        f64::EPSILON * ((p + face.a.nrows()).max(1) as f64) * gradient_scale;
    let normal_left_inverse = normal_inverse.dot(&face.a);
    let inverse_inf_norm = normal_left_inverse
        .rows()
        .into_iter()
        .map(|row| row.iter().map(|value| value.abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    // The accepted active-set solve is certified only to its public geometric
    // feasibility resolution.  Propagate that resolution through the normal
    // left inverse as a dual uncertainty as well: an O(1e-11) positive number
    // reconstructed from an O(1e-8)-accurate KKT state is not evidence of
    // strict complementarity.  Using arithmetic error alone incorrectly
    // blessed exactly the weak active-set transition this guard exists for.
    let solver_uncertainty = crate::pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL * gradient_scale;
    let multiplier_uncertainty =
        inverse_inf_norm * (residual_inf + arithmetic_uncertainty + solver_uncertainty);
    if multipliers
        .iter()
        .any(|&value| !value.is_finite() || value <= multiplier_uncertainty)
    {
        return Err(EstimationError::GradientUnavailable {
            context: "constrained Gaussian REML backward",
            mode: "active constraint is weakly active; the derivative is set-valued",
        });
    }
    Ok(())
}

fn add_mode_vjp(
    problem: &ConstrainedGaussianRemlBackwardProblem<'_>,
    state: &FaceState,
    seed: ArrayView2<'_, f64>,
    scale: f64,
    out: &mut VjpAccumulator,
) {
    if scale == 0.0 || seed.iter().all(|&value| value == 0.0) {
        return;
    }
    let u = state.p_response.dot(&seed) * scale;
    let xu = problem.x.dot(&u);
    let weighted_residual = &state.residual * &state.weights.view().insert_axis(Axis(1));
    let weighted_xu = &xu * &state.weights.view().insert_axis(Axis(1));
    out.y += &weighted_xu;
    out.x += &weighted_residual.dot(&u.t());
    out.x -= &weighted_xu.dot(&state.beta.t());
    out.weights += &(&xu * &state.residual).sum_axis(Axis(1));
    let s_beta = state.penalty.dot(&state.beta);
    let raw_penalty = u.dot(&state.beta.t());
    out.penalty -= &(symmetric_average(raw_penalty.view()) * problem.lambda);
    out.lambda -= (&u * &s_beta).sum();
}

fn add_score_vjp(
    problem: &ConstrainedGaussianRemlBackwardProblem<'_>,
    state: &FaceState,
    seed: f64,
    out: &mut VjpAccumulator,
) {
    let d = problem.y.ncols() as f64;
    let wxp =
        (&problem.x.to_owned() * &state.weights.view().insert_axis(Axis(1))).dot(&state.p_response);
    out.x += &(wxp * (seed * d));
    out.weights += &(row_quadratic(problem.x, &state.p_response) * (0.5 * seed * d));
    out.penalty += &((&state.p_response * problem.lambda - &state.q_penalty) * (0.5 * seed * d));
    let trace_ps = trace_product(&state.p_response, &state.penalty);
    out.lambda += seed * 0.5 * d * (trace_ps - state.penalty_rank as f64 / problem.lambda);

    for output in 0..problem.y.ncols() {
        let residual = state.residual.column(output);
        let beta = state.beta.column(output);
        let weighted_rss = residual.dot(&(&residual * &state.weights));
        let s_beta = state.penalty.dot(&beta);
        let energy = beta.dot(&s_beta);
        let deviance = weighted_rss + problem.lambda * energy;
        let tau = state.residual_df / deviance;
        let weighted_residual = &residual * &state.weights;
        out.y
            .column_mut(output)
            .scaled_add(seed * tau, &weighted_residual);
        let x_term = weighted_residual
            .insert_axis(Axis(1))
            .dot(&beta.insert_axis(Axis(0)));
        out.x -= &(x_term * (seed * tau));
        out.weights += &(&residual * &residual * (0.5 * seed * tau));
        let beta_outer = beta.insert_axis(Axis(1)).dot(&beta.insert_axis(Axis(0)));
        out.penalty += &(beta_outer * (0.5 * seed * tau * problem.lambda));
        out.lambda += 0.5 * seed * tau * energy;
    }
}

fn add_face_edf_vjp(
    problem: &ConstrainedGaussianRemlBackwardProblem<'_>,
    state: &FaceState,
    seed: f64,
    out: &mut VjpAccumulator,
) {
    let pgp = state.p_response.dot(&state.gram).dot(&state.p_response);
    let gram_seed = &state.p_response - &pgp;
    add_gram_vjp(problem.x, &state.weights, &gram_seed, seed, out);
    out.penalty -= &(pgp.clone() * (seed * problem.lambda));
    out.lambda -= seed * trace_product(&pgp, &state.penalty);
}

fn add_rho_score_vjp(
    problem: &ConstrainedGaussianRemlBackwardProblem<'_>,
    state: &FaceState,
    seed: f64,
    out: &mut VjpAccumulator,
) {
    if seed == 0.0 {
        return;
    }
    let psp = state.p_response.dot(&state.penalty).dot(&state.p_response);
    let gram_seed = psp.clone() * (-0.5 * seed * problem.lambda * problem.y.ncols() as f64);
    add_gram_vjp(problem.x, &state.weights, &gram_seed, 1.0, out);
    out.penalty += &((&state.p_response - &(psp * problem.lambda))
        * (0.5 * seed * problem.lambda * problem.y.ncols() as f64));

    for output in 0..problem.y.ncols() {
        let beta = state.beta.column(output);
        let residual = state.residual.column(output);
        let s_beta = state.penalty.dot(&beta);
        let energy = beta.dot(&s_beta);
        let weighted_rss = residual.dot(&(&residual * &state.weights));
        let deviance = weighted_rss + problem.lambda * energy;
        let energy_seed = 0.5 * seed * state.residual_df * problem.lambda / deviance;
        let beta_seed = s_beta.insert_axis(Axis(1)) * (2.0 * energy_seed);
        add_mode_vjp(problem, state, beta_seed.view(), 1.0, out);
        let beta_outer = beta.insert_axis(Axis(1)).dot(&beta.insert_axis(Axis(0)));
        out.penalty += &(&beta_outer * energy_seed);

        let deviance_seed =
            -0.5 * seed * state.residual_df * problem.lambda * energy / (deviance * deviance);
        let weighted_residual = &residual * &state.weights;
        out.y
            .column_mut(output)
            .scaled_add(2.0 * deviance_seed, &weighted_residual);
        let x_term = weighted_residual
            .insert_axis(Axis(1))
            .dot(&beta.insert_axis(Axis(0)));
        out.x -= &(x_term * (2.0 * deviance_seed));
        out.weights += &(&residual * &residual * deviance_seed);
        out.penalty += &(beta_outer * (deviance_seed * problem.lambda));
    }
}

fn rho_score_curvature(
    problem: &ConstrainedGaussianRemlBackwardProblem<'_>,
    state: &FaceState,
) -> f64 {
    let ps = state.p_response.dot(&state.penalty);
    let trace_ps = trace(&ps);
    let trace_psps = trace(&ps.dot(&ps));
    let mut value = 0.5
        * problem.y.ncols() as f64
        * (problem.lambda * trace_ps - problem.lambda * problem.lambda * trace_psps);
    for output in 0..problem.y.ncols() {
        let beta = state.beta.column(output);
        let residual = state.residual.column(output);
        let s_beta = state.penalty.dot(&beta);
        let energy = beta.dot(&s_beta);
        let curvature_energy = s_beta.dot(&state.p_response.dot(&s_beta));
        let deviance = residual.dot(&(&residual * &state.weights)) + problem.lambda * energy;
        let first = problem.lambda * energy;
        value += 0.5
            * state.residual_df
            * ((first - 2.0 * problem.lambda * problem.lambda * curvature_energy) / deviance
                - (first / deviance).powi(2));
    }
    value
}

fn rho_curvature_scale(
    problem: &ConstrainedGaussianRemlBackwardProblem<'_>,
    state: &FaceState,
) -> f64 {
    let ps = state.p_response.dot(&state.penalty);
    let mut scale = problem.y.ncols() as f64 * (problem.lambda * trace(&ps)).abs()
        + problem.y.ncols() as f64 * (problem.lambda * problem.lambda * trace(&ps.dot(&ps))).abs();
    for output in 0..problem.y.ncols() {
        let beta = state.beta.column(output);
        let residual = state.residual.column(output);
        let s_beta = state.penalty.dot(&beta);
        let energy = beta.dot(&s_beta);
        let curvature_energy = s_beta.dot(&state.p_response.dot(&s_beta));
        let deviance = residual.dot(&(&residual * &state.weights)) + problem.lambda * energy;
        scale += state.residual_df
            * ((problem.lambda * energy / deviance).abs()
                + (2.0 * problem.lambda * problem.lambda * curvature_energy / deviance).abs()
                + (problem.lambda * energy / deviance).powi(2));
    }
    scale
}

fn add_gram_vjp(
    x: ArrayView2<'_, f64>,
    weights: &Array1<f64>,
    gram_seed: &Array2<f64>,
    scale: f64,
    out: &mut VjpAccumulator,
) {
    let symmetric = symmetric_average(gram_seed.view());
    let x_seed = x.dot(&symmetric) * (2.0 * scale);
    out.x += &(&x_seed * &weights.view().insert_axis(Axis(1)));
    out.weights += &(row_quadratic(x, &symmetric) * scale);
}

fn row_quadratic(x: ArrayView2<'_, f64>, matrix: &Array2<f64>) -> Array1<f64> {
    let xm = x.dot(matrix);
    (&xm * &x).sum_axis(Axis(1))
}

fn symmetric_average(matrix: ArrayView2<'_, f64>) -> Array2<f64> {
    (&matrix + &matrix.t()) * 0.5
}

fn trace(matrix: &Array2<f64>) -> f64 {
    matrix.diag().sum()
}

fn trace_product(left: &Array2<f64>, right: &Array2<f64>) -> f64 {
    (&left.t() * right).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, s};

    struct Fixture {
        x: Array2<f64>,
        y: Array2<f64>,
        penalty: Array2<f64>,
        weights: Array1<f64>,
        constraints: LinearInequalityConstraints,
    }

    fn affine_fixture() -> Fixture {
        let n = 16usize;
        let mut x = Array2::<f64>::zeros((n, 3));
        let mut y = Array2::<f64>::zeros((n, 1));
        let mut weights = Array1::<f64>::zeros(n);
        for row in 0..n {
            let t = -1.0 + 2.0 * row as f64 / (n - 1) as f64;
            x[[row, 0]] = 1.0;
            x[[row, 1]] = t;
            x[[row, 2]] = t * t;
            y[[row, 0]] = 0.2 - 0.4 * t - 1.8 * t * t + 0.02 * (3.0 * t).sin();
            weights[row] = 0.7 + 0.6 * row as f64 / (n - 1) as f64;
        }
        let penalty = array![[0.30, 0.05, 0.08], [0.05, 1.00, 0.12], [0.08, 0.12, 1.20]];
        let constraints =
            LinearInequalityConstraints::new(array![[0.0, 0.0, 1.0]], array![0.1]).unwrap();
        Fixture {
            x,
            y,
            penalty,
            weights,
            constraints,
        }
    }

    fn fit_fixture(fixture: &Fixture) -> ConstrainedGaussianRemlForwardResult {
        constrained_gaussian_reml_forward(ConstrainedGaussianRemlForwardProblem {
            x: fixture.x.view(),
            y: fixture.y.view(),
            penalty: fixture.penalty.view(),
            weights: Some(fixture.weights.view()),
            constraints: Some(&fixture.constraints),
            init_lambda: None,
        })
        .unwrap_or_else(|error| panic!("affine constrained REML fit failed: {error}"))
    }

    /// `(W, S) → (cW, cS)` only rescales `σ²`, which the profile integrates out, so
    /// the score of the observed responses does not move. That holds for a free fit
    /// and on a binding face alike only if both carry the observation measure
    /// `−½log|W|`; without it the face's score moves by `½n·ln c`.
    #[test]
    fn free_and_binding_scores_are_both_densities_of_the_observed_response() {
        for (bound, binds) in [(-10.0, false), (0.1, true)] {
            let mut fixture = affine_fixture();
            fixture.constraints.b[0] = bound;
            let fit = fit_fixture(&fixture);
            assert_eq!(!fit.active_indices.is_empty(), binds);
            fixture.weights *= 7.0;
            fixture.penalty *= 7.0;
            let scaled = fit_fixture(&fixture);
            assert!(
                (scaled.reml_score - fit.reml_score).abs() <= 1e-9 * (1.0 + fit.reml_score.abs()),
                "binding {binds}: {} against {}",
                scaled.reml_score,
                fit.reml_score
            );
            assert!((scaled.lambda.ln() - fit.lambda.ln()).abs() <= 1e-8);
        }
    }

    /// The fit of `c·y` under `β ≥ c·b` is `c` times the fit of `y` under `β ≥ b`, on
    /// the same face at the same strength, in any units. The second constraint
    /// is slack.
    #[test]
    fn the_constrained_fit_is_equivariant_to_the_response_units() {
        let fixture = |unit: f64| {
            let mut fixture = affine_fixture();
            fixture.y *= unit;
            fixture.constraints = LinearInequalityConstraints::new(
                array![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
                array![0.1 * unit, -0.5 * unit],
            )
            .unwrap();
            let fit = fit_fixture(&fixture);
            let backward =
                constrained_gaussian_reml_backward(ConstrainedGaussianRemlBackwardProblem {
                    x: fixture.x.view(),
                    y: fixture.y.view(),
                    penalty: fixture.penalty.view(),
                    weights: Some(fixture.weights.view()),
                    a_inequality: fixture.constraints.a.view(),
                    b_inequality: fixture.constraints.b.view(),
                    active_indices: fit.active_indices.view(),
                    lambda: fit.lambda,
                    coefficients: fit.coefficients.view(),
                    grad_coefficients: Some(array![[0.7], [-0.3], [1.1]].view()),
                    grad_fitted: None,
                    grad_lambda: 0.0,
                    grad_log_lambda: 0.0,
                    grad_reml_score: 0.0,
                    grad_edf: 0.0,
                })
                .unwrap_or_else(|error| panic!("unit {unit} backward: {error}"));
            (fit, backward.grad_y)
        };
        let (base, base_gradient) = fixture(1.0);
        assert_eq!(base.active_indices, array![0]);
        for unit in [1e-10, 1e10] {
            let (scaled, scaled_gradient) = fixture(unit);
            assert_eq!(scaled.active_indices, base.active_indices, "unit {unit}");
            assert!((scaled.lambda.ln() - base.lambda.ln()).abs() <= 1e-7, "unit {unit}");
            for (value, expected) in scaled.coefficients.iter().zip(base.coefficients.iter()) {
                assert!(
                    (value / unit - expected).abs() <= 1e-8,
                    "unit {unit}: {value} against {expected}"
                );
            }
            // `β̂` is homogeneous of degree one in `(y, b)`, so its derivative in `y`
            // does not carry the unit.
            for (value, expected) in scaled_gradient.iter().zip(base_gradient.iter()) {
                assert!(
                    (value - expected).abs() <= 1e-6 * (1.0 + expected.abs()),
                    "unit {unit}: grad_y {value} against {expected}"
                );
            }
        }
    }

    fn scalar_loss(result: &ConstrainedGaussianRemlForwardResult) -> f64 {
        let coefficient_seed = array![[0.7], [-0.3], [1.1]];
        let fitted_seed = Array2::from_shape_fn(result.fitted.dim(), |(row, _)| {
            0.2 + row as f64 / result.fitted.nrows() as f64
        });
        (&result.coefficients * &coefficient_seed).sum()
            + (&result.fitted * &fitted_seed).sum()
            + 0.23 * result.lambda
            + 0.41 * result.lambda.ln()
            + 0.67 * result.reml_score
            - 0.29 * result.edf
    }

    fn finite_difference_step(value: f64) -> f64 {
        f64::EPSILON.cbrt() * value.abs().max(1.0)
    }

    fn assert_fd(analytic: f64, numerical: f64, label: &str) {
        let tolerance = 64.0 * f64::EPSILON.cbrt() * (1.0 + analytic.abs().max(numerical.abs()));
        assert!(
            (analytic - numerical).abs() <= tolerance,
            "{label}: analytic={analytic:.12e}, numerical={numerical:.12e}, tolerance={tolerance:.3e}"
        );
    }

    #[test]
    fn constrained_kkt_solve_preserves_data_curvature_below_a_large_rotated_penalty() {
        let gram = Array2::eye(3);
        let root = array![[1.0, -1.0, 0.5]];
        let penalty = root.t().dot(&root);
        // G = I is already its own Cholesky factor. Construct the production
        // cache directly so this oracle also covers classification of its raw
        // penalty spectrum, independently of the affine-profile machinery.
        let cache = crate::gaussian_reml::gaussian_reml_eigen_cache_from_lower(
            gram.clone(), penalty.view(), None, 0,
        )
        .unwrap();
        let constraints =
            LinearInequalityConstraints::new(array![[0.0, 0.0, 1.0]], array![0.1]).unwrap();
        for rho in [0.0_f64, 30.0, 45.0] {
            let lambda = rho.exp();
            let (beta, active) = solve_spectral_constrained_quadratic(
                &cache,
                &gram,
                &penalty,
                &array![0.0, 0.0, -1.0],
                lambda,
                &array![0.0, 0.0, 0.1],
                &constraints,
                Some(&[0]),
            )
            .unwrap();
            // On β₂ = 0.1, the exact normal equations give β₀ = -β₁
            // and (1 + 2λ) β₀ = -0.05λ. No spectral solver is used by
            // this oracle, and the natural Hessian loses its null curvature
            // entirely at the final strength.
            let first = -0.05 / (2.0 + 1.0 / lambda);
            let expected = array![first, -first, 0.1];
            assert_eq!(active, vec![0]);
            assert!(
                (&beta - &expected).iter().all(|error| error.abs() < 1e-10),
                "rho={rho}: beta={beta:?}, expected={expected:?}",
            );
        }
    }

    #[test]
    fn active_nonzero_affine_face_vjp_matches_central_differences() {
        let fixture = affine_fixture();
        let fit = fit_fixture(&fixture);
        assert_eq!(fit.active_indices.as_slice().unwrap(), &[0]);
        assert!((fit.coefficients[[2, 0]] - 0.1).abs() <= 1.0e-8);

        let coefficient_seed = array![[0.7], [-0.3], [1.1]];
        let fitted_seed = Array2::from_shape_fn(fit.fitted.dim(), |(row, _)| {
            0.2 + row as f64 / fit.fitted.nrows() as f64
        });
        let backward = constrained_gaussian_reml_backward(ConstrainedGaussianRemlBackwardProblem {
            x: fixture.x.view(),
            y: fixture.y.view(),
            penalty: fixture.penalty.view(),
            weights: Some(fixture.weights.view()),
            a_inequality: fixture.constraints.a.view(),
            b_inequality: fixture.constraints.b.view(),
            active_indices: fit.active_indices.view(),
            lambda: fit.lambda,
            coefficients: fit.coefficients.view(),
            grad_coefficients: Some(coefficient_seed.view()),
            grad_fitted: Some(fitted_seed.view()),
            grad_lambda: 0.23,
            grad_log_lambda: 0.41,
            grad_reml_score: 0.67,
            grad_edf: -0.29,
        })
        .unwrap_or_else(|error| panic!("affine constrained REML backward failed: {error}"));

        for row in 0..fixture.x.nrows() {
            for col in 0..fixture.x.ncols() {
                let step = finite_difference_step(fixture.x[[row, col]]);
                let mut plus = affine_fixture();
                let mut minus = affine_fixture();
                plus.x[[row, col]] += step;
                minus.x[[row, col]] -= step;
                let numerical = (scalar_loss(&fit_fixture(&plus))
                    - scalar_loss(&fit_fixture(&minus)))
                    / (2.0 * step);
                assert_fd(backward.grad_x[[row, col]], numerical, "grad_x");
            }
        }
        for row in 0..fixture.y.nrows() {
            let step = finite_difference_step(fixture.y[[row, 0]]);
            let mut plus = affine_fixture();
            let mut minus = affine_fixture();
            plus.y[[row, 0]] += step;
            minus.y[[row, 0]] -= step;
            let numerical = (scalar_loss(&fit_fixture(&plus)) - scalar_loss(&fit_fixture(&minus)))
                / (2.0 * step);
            assert_fd(backward.grad_y[[row, 0]], numerical, "grad_y");
        }
        for row in 0..fixture.penalty.nrows() {
            for col in 0..fixture.penalty.ncols() {
                let step = finite_difference_step(fixture.penalty[[row, col]]);
                let mut plus = affine_fixture();
                let mut minus = affine_fixture();
                plus.penalty[[row, col]] += step;
                minus.penalty[[row, col]] -= step;
                let numerical = (scalar_loss(&fit_fixture(&plus))
                    - scalar_loss(&fit_fixture(&minus)))
                    / (2.0 * step);
                assert_fd(backward.grad_penalty[[row, col]], numerical, "grad_penalty");
            }
        }
        for row in 0..fixture.weights.len() {
            let step = finite_difference_step(fixture.weights[row]);
            let mut plus = affine_fixture();
            let mut minus = affine_fixture();
            plus.weights[row] += step;
            minus.weights[row] -= step;
            let numerical = (scalar_loss(&fit_fixture(&plus)) - scalar_loss(&fit_fixture(&minus)))
                / (2.0 * step);
            assert_fd(backward.grad_weights[row], numerical, "grad_weights");
        }
    }

    #[test]
    fn weakly_active_exact_kkt_state_has_no_derivative() {
        let n = 24usize;
        let mut x = Array2::<f64>::zeros((n, 3));
        let mut cubic = Array1::<f64>::zeros(n);
        for row in 0..n {
            let t = -1.0 + 2.0 * row as f64 / (n - 1) as f64;
            x[[row, 0]] = 1.0;
            x[[row, 1]] = t;
            x[[row, 2]] = t * t;
            cubic[row] = t * t * t;
        }
        let slope_projection = x.column(1).dot(&cubic) / x.column(1).dot(&x.column(1));
        let orthogonal = &cubic - &(x.column(1).to_owned() * slope_projection);
        let mut y = Array2::<f64>::from_elem((n, 1), 0.3);
        y.slice_mut(s![.., 0]).scaled_add(0.1, &orthogonal);
        let beta = array![[0.3], [0.0], [0.0]];
        let penalty = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let weights = Array1::<f64>::ones(n);
        let a = array![[0.0, 0.0, 1.0]];
        let b = array![0.0];
        let active = array![0_u64];
        let seed = Array2::<f64>::ones((3, 1));
        let result = constrained_gaussian_reml_backward(ConstrainedGaussianRemlBackwardProblem {
            x: x.view(),
            y: y.view(),
            penalty: penalty.view(),
            weights: Some(weights.view()),
            a_inequality: a.view(),
            b_inequality: b.view(),
            active_indices: active.view(),
            lambda: 1.0,
            coefficients: beta.view(),
            grad_coefficients: Some(seed.view()),
            grad_fitted: None,
            grad_lambda: 0.0,
            grad_log_lambda: 0.0,
            grad_reml_score: 0.0,
            grad_edf: 0.0,
        });
        match result {
            Err(EstimationError::GradientUnavailable { mode, .. }) => {
                assert!(mode.contains("weakly active"), "unexpected mode: {mode}");
            }
            Err(error) => panic!("expected GradientUnavailable, got {error}"),
            Ok(_) => panic!("weakly active KKT state unexpectedly returned a gradient"),
        }
    }
}
