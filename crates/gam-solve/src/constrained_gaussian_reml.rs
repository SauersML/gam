//! Gaussian REML under linear inequality constraints, and its reverse mode.
//!
//! Where the constraints bind, `A_aβ = b_a`, the fit is the closed form on that affine face
//! ([`AffineFaceReml`]), and its reverse mode is that of every closed-form fit
//! (`gaussian_reml/modal_fit.rs`). This module finds the face, and certifies before a derivative is
//! taken that a small change of the inputs leaves it where it is.

use crate::active_set::{
    feasible_point_for_linear_constraints, solve_quadratic_with_linear_constraints,
};
use crate::estimate::EstimationError;
use crate::gaussian_reml::{
    AffineFaceReml, FittedData, GaussianRemlBackwardResult, GaussianRemlEigenCache,
    OutputCotangents, gaussian_reml_multi_closed_form_backward,
    gaussian_reml_multi_closed_form_with_cache, gaussian_reml_weights, rho_is_box_active,
    validate_gaussian_reml_backward_upstreams,
};
use faer::Side;
use gam_linalg::faer_ndarray::{FaerCholesky, rrqr_nullspace_basis, rrqr_with_permutation};
use gam_linalg::matrix::symmetrize;
use gam_problem::LinearInequalityConstraints;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};

/// One response, one penalty and the constraints `Aβ ≥ b`.
///
/// There is one criterion: that of the closed form where no constraint binds, and its restriction
/// to the affine face where some do. It has no prior on `ρ`, no floor under `λ` and no ALO
/// correction.
pub struct ConstrainedGaussianRemlProblem<'a> {
    pub x: ArrayView2<'a, f64>,
    pub y: ArrayView2<'a, f64>,
    pub penalty: ArrayView2<'a, f64>,
    pub weights: Option<ArrayView1<'a, f64>>,
    pub constraints: &'a LinearInequalityConstraints,
}

pub struct ConstrainedGaussianRemlFit {
    pub lambda: f64,
    pub coefficients: Array2<f64>,
    pub fitted: Array2<f64>,
    pub reml_score: f64,
    pub edf: f64,
    /// The rows of the constraints that bind.
    pub active_indices: Array1<u64>,
}

/// The coefficients with `Aβ = b` on the binding rows. `z` spans the directions within.
struct ActiveFace {
    a: Array2<f64>,
    b: Array1<f64>,
    z: Array2<f64>,
}

/// Fit the pure single-penalty Gaussian REML criterion on the accepted affine
/// KKT face.  The active face and smoothing parameter are alternated until the
/// constrained quadratic solve returns the same face optimized by the scalar
/// REML step.  Because there are finitely many faces, a repeated non-fixed face
/// is a typed optimization failure rather than a best-effort fit.
pub fn constrained_gaussian_reml_forward(
    problem: &ConstrainedGaussianRemlProblem<'_>,
) -> Result<ConstrainedGaussianRemlFit, EstimationError> {
    let ConstrainedGaussianRemlProblem { x, y, penalty, weights, constraints } = *problem;
    let p = x.ncols();
    if y.ncols() != 1 || constraints.a.ncols() != p {
        crate::bail_invalid_estim!(
            "constrained Gaussian REML takes one response and constraints on {p} coefficients; got \
             {} responses and constraints on {}",
            y.ncols(),
            constraints.a.ncols()
        );
    }
    let constraints = constraints.canonicalized().map_err(EstimationError::InvalidInput)?;
    let unconstrained =
        gaussian_reml_multi_closed_form_with_cache(x, y, penalty, weights, None, None)?;
    // The active set is decided in units of the largest coefficient or bound. Its
    // tolerances are absolute, so in the response's own units a response of size
    // `1e-9` would hold every row active and one of size `1e9` none.
    let unit = match coefficient_scale(&constraints, unconstrained.coefficients.column(0)) {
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
        return Ok(ConstrainedGaussianRemlFit {
            lambda: unconstrained.lambda,
            coefficients: unconstrained.coefficients,
            fitted: unconstrained.fitted,
            reml_score: unconstrained.reml_score,
            edf: unconstrained.edf,
            active_indices: unconstrained_active,
        });
    }

    let penalty = symmetrize(&penalty);
    let weights = gaussian_reml_weights(x.nrows(), weights)?;
    let weighted_x = &x.to_owned() * &weights.view().insert_axis(Axis(1));
    let gram = x.t().dot(&weighted_x);
    let weighted_y = &y.to_owned() * &weights.view().insert_axis(Axis(1));
    let rhs = &x.t().dot(&weighted_y).column(0) / unit;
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

        let face = ActiveFace::new(&constraints, active.view())?;
        let accepted = face.criterion(x, y, penalty.view(), weights.view())?.optimize(rho)?;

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
            return Ok(ConstrainedGaussianRemlFit {
                lambda: accepted.lambda,
                fitted: x.dot(&accepted.coefficients),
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

impl ActiveFace {
    /// A pivoted QR of `A_aᵀ` names independent rows among the binding ones.
    fn new(
        constraints: &LinearInequalityConstraints,
        active: ArrayView1<'_, u64>,
    ) -> Result<Self, EstimationError> {
        let binding: Vec<usize> = active.iter().map(|&row| row as usize).collect();
        let rrqr = rrqr_with_permutation(&constraints.a.select(Axis(0), &binding).t().to_owned())
            .map_err(EstimationError::LinearSystemSolveFailed)?;
        let independent: Vec<usize> =
            rrqr.column_permutation.iter().take(rrqr.rank).map(|&column| binding[column]).collect();
        let a = constraints.a.select(Axis(0), &independent);
        let b = constraints.b.select(Axis(0), &independent);
        let (z, rank) = rrqr_nullspace_basis(&a.t().to_owned())
            .map_err(EstimationError::LinearSystemSolveFailed)?;
        if rank != rrqr.rank {
            return Err(EstimationError::GradientUnavailable {
                context: "constrained Gaussian REML",
                mode: "active-face rank certificate is inconsistent",
            });
        }
        Ok(Self { a, b, z })
    }

    /// The criterion on this face, for the fit and its reverse mode alike, so both read one penalty
    /// rank and one `ρ` domain.
    fn criterion(
        &self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        penalty: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<AffineFaceReml, EstimationError> {
        // The minimum-norm point of `A_aβ = b_a`.
        let normal_coordinates = self
            .a
            .dot(&self.a.t())
            .cholesky(Side::Lower)
            .map_err(EstimationError::LinearSystemSolveFailed)?
            .solvevec(&self.b);
        let particular = self.a.t().dot(&normal_coordinates).insert_axis(Axis(1));
        AffineFaceReml::new(x, y, penalty, weights, self.z.clone(), particular)
    }
}

/// The derivative of a loss by the inputs of `problem`, from its derivatives by the outputs of
/// `fit`, which is the fit of that problem. The constraints are held fixed.
pub fn constrained_gaussian_reml_backward(
    problem: &ConstrainedGaussianRemlProblem<'_>,
    fit: &ConstrainedGaussianRemlFit,
    grad_lambda: f64,
    grad_coefficients: Option<ArrayView2<'_, f64>>,
    grad_fitted: Option<ArrayView2<'_, f64>>,
    grad_reml_score: f64,
    grad_edf: f64,
) -> Result<GaussianRemlBackwardResult, EstimationError> {
    let ConstrainedGaussianRemlProblem { x, y, penalty, weights, constraints } = *problem;
    if fit.active_indices.is_empty() {
        // The unconstrained optimum satisfies the constraints strictly, and so does that of every
        // nearby problem.
        return gaussian_reml_multi_closed_form_backward(
            x,
            y,
            penalty,
            weights,
            Some(fit.lambda),
            grad_lambda,
            grad_coefficients,
            grad_fitted,
            grad_reml_score,
            grad_edf,
        );
    }
    validate_gaussian_reml_backward_upstreams(
        x,
        y,
        penalty,
        grad_lambda,
        grad_coefficients,
        grad_fitted,
        grad_reml_score,
        grad_edf,
    )?;
    let constraints = constraints.canonicalized().map_err(EstimationError::InvalidInput)?;
    let face = ActiveFace::new(&constraints, fit.active_indices.view())?;
    let penalty = symmetrize(&penalty);
    let weights = gaussian_reml_weights(x.nrows(), weights)?;
    let reml = face.criterion(x, y, penalty.view(), weights.view())?;
    let residual = &y - &fit.fitted;
    let data = FittedData {
        design: x,
        weights: weights.view(),
        coefficients: fit.coefficients.view(),
        residual: residual.view(),
        strengths: ArrayView1::from(std::slice::from_ref(&fit.lambda)),
    };
    certify_strict_complementarity(&data, y, &penalty, fit, &face, &constraints)?;

    let modal = reml.modal_fit(fit.lambda);
    let mut inputs = modal.reverse(
        &data,
        &OutputCotangents {
            coefficients: grad_coefficients,
            fitted: grad_fitted,
            log_strengths: Array1::from_elem(1, grad_lambda * fit.lambda),
            reml_score: grad_reml_score,
            edf: Array1::from_elem(1, grad_edf),
        },
        |alpha| {
            // At an optimizer box face rho is locally constant.
            if alpha[0] == 0.0 || rho_is_box_active(fit.lambda.ln(), reml.rho_domain()) {
                return Ok(Array1::zeros(1));
            }
            let (curvature, magnitude) = modal.hessian();
            let (curvature, magnitude) = (curvature[[0, 0]], magnitude[[0, 0]]);
            let count = x.nrows() + x.ncols() + 1;
            let resolution =
                f64::EPSILON.sqrt() * (count as f64).sqrt() * (2.0 * magnitude).max(1.0);
            if !curvature.is_finite() || curvature <= resolution {
                return Err(EstimationError::GradientUnavailable {
                    context: "constrained Gaussian REML backward",
                    mode: "active-face smoothing root has unresolved curvature",
                });
            }
            Ok(alpha * -curvature.recip())
        },
        |_| reml.penalty_pseudoinverse(),
    )?;
    Ok(GaussianRemlBackwardResult {
        grad_x: inputs.design,
        grad_y: inputs.response,
        grad_penalty: inputs.penalties.swap_remove(0),
        grad_weights: inputs.weights,
    })
}

/// Refuses a derivative where a small change of the inputs can move the face: a free row that
/// touches it, or a binding row whose multiplier isn't resolved from zero.
fn certify_strict_complementarity(
    data: &FittedData<'_>,
    y: ArrayView2<'_, f64>,
    penalty: &Array2<f64>,
    fit: &ConstrainedGaussianRemlFit,
    face: &ActiveFace,
    constraints: &LinearInequalityConstraints,
) -> Result<(), EstimationError> {
    let p = data.design.ncols();
    let beta = data.coefficients.column(0);
    let tolerance = crate::pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL
        * coefficient_scale(constraints, beta);
    let mut active_mask = vec![false; constraints.a.nrows()];
    for &index in &fit.active_indices {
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
    let weighted_residual = &data.residual.column(0) * &data.weights;
    let penalty_gradient = fit.lambda * penalty.dot(&beta);
    let gradient = &penalty_gradient - &data.design.t().dot(&weighted_residual);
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
    let response_gradient = data.design.t().dot(&(&y.column(0) * &data.weights));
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

    impl Fixture {
        fn problem(&self) -> ConstrainedGaussianRemlProblem<'_> {
            ConstrainedGaussianRemlProblem {
                x: self.x.view(),
                y: self.y.view(),
                penalty: self.penalty.view(),
                weights: Some(self.weights.view()),
                constraints: &self.constraints,
            }
        }
    }

    fn fit_fixture(fixture: &Fixture) -> ConstrainedGaussianRemlFit {
        constrained_gaussian_reml_forward(&fixture.problem())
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
            let seed = array![[0.7], [-0.3], [1.1]];
            let backward = constrained_gaussian_reml_backward(
                &fixture.problem(),
                &fit,
                0.0,
                Some(seed.view()),
                None,
                0.0,
                0.0,
            )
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

    fn scalar_loss(result: &ConstrainedGaussianRemlFit) -> f64 {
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
            gram.clone(), penalty.view(), 0,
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
        let backward = constrained_gaussian_reml_backward(
            &fixture.problem(),
            &fit,
            0.23 + 0.41 / fit.lambda,
            Some(coefficient_seed.view()),
            Some(fitted_seed.view()),
            0.67,
            -0.29,
        )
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
        let constraints =
            LinearInequalityConstraints::new(array![[0.0, 0.0, 1.0]], array![0.0]).unwrap();
        let fit = ConstrainedGaussianRemlFit {
            lambda: 1.0,
            fitted: x.dot(&beta),
            coefficients: beta,
            reml_score: 0.0,
            edf: 0.0,
            active_indices: array![0],
        };
        let result = constrained_gaussian_reml_backward(
            &ConstrainedGaussianRemlProblem {
                x: x.view(),
                y: y.view(),
                penalty: penalty.view(),
                weights: None,
                constraints: &constraints,
            },
            &fit,
            0.0,
            Some(Array2::ones((3, 1)).view()),
            None,
            0.0,
            0.0,
        );
        match result {
            Err(EstimationError::GradientUnavailable { mode, .. }) => {
                assert!(mode.contains("weakly active"), "unexpected mode: {mode}");
            }
            Err(error) => panic!("expected GradientUnavailable, got {error}"),
            Ok(_) => panic!("weakly active KKT state unexpectedly returned a gradient"),
        }
    }
}
