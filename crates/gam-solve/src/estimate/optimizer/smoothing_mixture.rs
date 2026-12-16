//! The smoothing-corrected posterior of a constrained standard fit (gam#3229).

use super::inference_factor::certify_factorized_inference_solve;
use super::*;
use gam_linalg::matrix::FactorizedSystem;
use gam_linalg::roundoff::SymmetricAssembly;

/// One node precision of a factorized fit's smoothing mixture (gam#3229): the
/// dense `M̂ + Σ_k expm1(δ_k) R_kᵀR_k` in the original basis, factored once and
/// served through certified solves, with no inverse formed.
struct FactoredNodePrecision {
    matrix: gam_linalg::matrix::SymmetricMatrix,
    factor: Box<dyn FactorizedSystem>,
}

impl FactoredNodePrecision {
    fn factor(
        precision: &Array2<f64>,
        drift_roots: &[Array2<f64>],
        weights: &[f64],
    ) -> Result<Self, String> {
        let mut node = precision.clone();
        for (root, &weight) in drift_roots.iter().zip(weights) {
            node.scaled_add(weight, &root.t().dot(root));
        }
        gam_linalg::matrix::symmetrize_in_place(&mut node);
        Self::from_matrix(node)
    }

    /// Factor a node precision already formed, and mirrored, by
    /// [`crate::constrained_posterior::SmoothingMixture::node_precision`].
    fn from_matrix(node: Array2<f64>) -> Result<Self, String> {
        let matrix = gam_linalg::matrix::SymmetricMatrix::Dense(node);
        let factor = matrix.factorize(SymmetricAssembly::Mirrored)?;
        Ok(Self { matrix, factor })
    }
}

/// A dense route's mixture beside the covariance it publishes; a dense build
/// that formed none is a wiring defect, reported as the reason.
pub(super) fn dense_mixture_with_covariance(
    mixture: crate::constrained_posterior::SmoothingMixture,
) -> Result<(crate::constrained_posterior::SmoothingMixture, Array2<f64>), String> {
    match mixture.covariance().cloned() {
        Some(published) => Ok((mixture, published)),
        None => Err("a dense smoothing mixture formed no covariance".to_string()),
    }
}

/// The published standard errors of a factorized fit's smoothing mixture
/// (gam#3229): per node, the published diagonal of its truncated law through
/// the same chunked solve and the same `factorized_standard_errors` judgement
/// the conditional standard errors take, with `H_t⁻¹ = Qsᵀ·M_i⁻¹·Qs` served by
/// the node's own factor; then `diag Σ_i w_i [V_i + (m_i − m̄)(m_i − m̄)ᵀ]` in the
/// published coordinates, whose spread term reads `M·(m_i − m̄)`. The cost is
/// one factorization and one chunked diagonal pass per node.
pub(super) fn factorized_mixture_standard_errors(
    mixture: &crate::constrained_posterior::SmoothingMixture,
    geometry: &crate::constrained_posterior::ConstrainedPosteriorGeometry,
    penalized_hessian: &Array2<f64>,
    conditioning: &crate::estimate::penalty::ParametricColumnConditioning,
    qs: &Array2<f64>,
    chunk_cols: usize,
) -> Result<Result<Array1<f64>, String>, EstimationError> {
    use crate::constrained_posterior::NodeSolve;

    let factor_node = |index: usize| {
        mixture
            .node_precision(penalized_hessian.view(), index)
            .and_then(FactoredNodePrecision::from_matrix)
    };
    let nodes = match mixture.node_truncations(
        penalized_hessian.view(),
        &geometry.constraints,
        factor_node,
    ) {
        Ok(nodes) => nodes,
        Err(reason) => return Ok(Err(reason)),
    };
    let weight = 1.0 / nodes.len() as f64;
    let p = penalized_hessian.nrows();
    let mut mean = Array1::<f64>::zeros(p);
    for (_, truncation) in &nodes {
        mean.scaled_add(weight, &truncation.mean);
    }
    let mut variance = Array1::<f64>::zeros(qs.nrows());
    for (index, (node, truncation)) in nodes.iter().enumerate() {
        let inverse_diagonal = crate::estimate::penalty::factorized_published_inverse_diagonal(
            conditioning,
            qs,
            chunk_cols,
            |rhs, rows| {
                node.solve(&qs.dot(rhs))
                    .map(|solved| qs.t().dot(&solved))
                    .map_err(|reason| {
                        EstimationError::RemlOptimizationFailed(format!(
                            "smoothing mixture node {index} standard errors at rows {}..{}: \
                             {reason}",
                            rows.start, rows.end
                        ))
                    })
            },
        )?;
        let node_standard_errors = crate::estimate::penalty::factorized_standard_errors(
            conditioning,
            &inverse_diagonal,
            mixture.covariance_scale(),
            None,
            truncation.correction.as_ref(),
            false,
        )?;
        let spread = conditioning
            .left_multiply_by_m(&(&truncation.mean - &mean).insert_axis(ndarray::Axis(1)));
        for row in 0..variance.len() {
            variance[row] += weight
                * (node_standard_errors[row] * node_standard_errors[row]
                    + spread[[row, 0]] * spread[[row, 0]]);
        }
    }
    Ok(Ok(variance.mapv(f64::sqrt)))
}

impl crate::constrained_posterior::NodeSolve for FactoredNodePrecision {
    fn solve(&self, rhs: &Array2<f64>) -> Result<Array2<f64>, String> {
        let solution = self.factor.solvemulti(rhs)?;
        certify_factorized_inference_solve(
            &self.matrix,
            rhs,
            &solution,
            "smoothing mixture node solve",
        )
        .map_err(|error| error.to_string())?;
        Ok(solution)
    }
}

impl crate::constrained_posterior::NodePrecision for FactoredNodePrecision {
    fn dense_inverse(&self) -> Option<Result<Array2<f64>, String>> {
        None
    }
}

/// The penalty drifts of a standard fit as roots in the original basis the
/// constrained posterior lives in (gam#3229): `R_k = √λ_k·[root_k]·Qsᵀ`, with
/// `[root_k]` the canonical penalty's root embedded at its columns of the
/// transformed frame, so `R_kᵀR_k = λ_k·Qs·S̃_k·Qsᵀ` over the penalties `H_t`
/// carries, in the order `lambdas` and `V_ρ` name them.
fn standard_route_drift_roots(
    pirls_res: &crate::pirls::PirlsResult,
    lambdas: &Array1<f64>,
) -> Result<Vec<Array2<f64>>, EstimationError> {
    let applied_penalties = pirls_res
        .reparam_result
        .applied_penalties()
        .map_err(|error| {
            EstimationError::LayoutError(format!(
                "projecting the smoothing mixture's penalty drifts onto the reparameterization's \
                 penalized subspace failed: {error}"
            ))
        })?;
    if applied_penalties.len() != lambdas.len() {
        return Err(EstimationError::RemlOptimizationFailed(format!(
            "smoothing mixture: {} penalties for {} strengths",
            applied_penalties.len(),
            lambdas.len()
        )));
    }
    let qs = &pirls_res.reparam_result.qs;
    let p_t = qs.ncols();
    applied_penalties
        .iter()
        .zip(lambdas.iter())
        .map(|(penalty, &lambda)| {
            let range = &penalty.col_range;
            let root = &penalty.root;
            if root.ncols() != range.len() {
                return Err(EstimationError::LayoutError(format!(
                    "smoothing mixture: a penalty root has {} columns on a {}-column block",
                    root.ncols(),
                    range.len()
                )));
            }
            let mut embedded = Array2::<f64>::zeros((root.nrows(), p_t));
            embedded
                .slice_mut(ndarray::s![.., range.clone()])
                .assign(root);
            Ok(embedded.dot(&qs.t()) * lambda.sqrt())
        })
        .collect()
}

/// The smoothing-corrected θ-mixture of a standard constrained fit (gam#3229),
/// in the frame its constrained posterior geometry lives in: the original
/// internal basis, where `penalized_hessian` is `Qs·H_t·Qsᵀ`. A dense fit
/// factors and inverts each node ([`crate::constrained_posterior::DenseNodePrecision`])
/// and carries the mixture's covariance; a factorized one factors each node and
/// reads it through solves ([`FactoredNodePrecision`]), carrying none.
///
/// A MOMENT or node failure is `Ok(Err(reason))`, which the caller publishes as
/// the typed absence: the corrected covariance refines an already-published
/// conditional one, and #2601 is on record for letting a failure to refine the
/// uncertainty destroy a converged point estimate. A STRUCTURAL mismatch
/// between the penalties, the strengths and `V_ρ` is fatal, because that is a
/// wiring defect and no absence describes it.
pub(super) fn standard_route_smoothing_mixture(
    geometry: &crate::constrained_posterior::ConstrainedPosteriorGeometry,
    penalized_hessian: &Array2<f64>,
    covariance_scale: f64,
    pirls_res: &crate::pirls::PirlsResult,
    lambdas: &Array1<f64>,
    rho_covariance: Option<&Array2<f64>>,
    dense: bool,
) -> Result<Result<crate::constrained_posterior::SmoothingMixture, String>, EstimationError> {
    let Some(rho_covariance) = rho_covariance else {
        return Ok(Err(
            "the smoothing correction published no rho covariance to place the mixture's \
             nodes with"
                .to_string(),
        ));
    };
    if rho_covariance.dim() != (lambdas.len(), lambdas.len()) {
        return Err(EstimationError::RemlOptimizationFailed(format!(
            "smoothing mixture: {} strengths against a {:?} rho covariance",
            lambdas.len(),
            rho_covariance.dim()
        )));
    }
    let center = match geometry.unconstrained_center() {
        Ok(center) => center,
        Err(reason) => return Ok(Err(reason)),
    };
    let roots = standard_route_drift_roots(pirls_res, lambdas)?;
    let precision_center = penalized_hessian.dot(center);
    let inputs = crate::constrained_posterior::SmoothingMixtureInputs {
        center: center.view(),
        precision_center: precision_center.view(),
        covariance_scale,
        drift_roots: &roots,
        rho_covariance: rho_covariance.view(),
        constraints: &geometry.constraints,
    };
    Ok(if dense {
        crate::constrained_posterior::SmoothingMixture::build(inputs, |weights| {
            crate::constrained_posterior::DenseNodePrecision::factor(
                penalized_hessian.view(),
                &roots,
                weights,
            )
        })
    } else {
        crate::constrained_posterior::SmoothingMixture::build(inputs, |weights| {
            FactoredNodePrecision::factor(penalized_hessian, &roots, weights)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constrained_posterior::DenseNodePrecision;
    use ndarray::array;

    /// A parametric covariate far from zero is centred and scaled for the solve. The
    /// published mixture is in the original coefficients like the covariance and the
    /// Hessian beside it.
    #[test]
    fn the_mixture_moves_with_its_columns() {
        let n = 60;
        let x = Array2::from_shape_fn((n, 4), |(i, j)| {
            let t = (i as f64 + 0.5) / n as f64;
            [1.0, 40.0 + 5.0 * (11.0 * t).sin(), t - 0.5, (6.0 * t).cos()][j]
        });
        let y = Array1::from_shape_fn(n, |i| {
            0.3 * x[[i, 1]] + 0.1 * x[[i, 2]] + 0.7 * x[[i, 3]] + 0.5 * ((i * i) as f64).sin()
        });
        let options = FitOptions {
            compute_inference: true,
            max_iter: 200,
            tol: 1e-10,
            nullspace_dims: vec![0],
            linear_constraints: Some(
                gam_problem::LinearInequalityConstraints::new(
                    array![[0.0, 0.0, 1.0, 0.0]],
                    array![0.0],
                )
                .expect("one bound on one coefficient"),
            ),
            ..FitOptions::default()
        };
        let fit = fit_gamwith_heuristic_log_lambdas(
            x,
            y.view(),
            Array1::ones(n).view(),
            Array1::zeros(n).view(),
            &[BlockwisePenalty::new(2..4, Array2::eye(2))],
            None,
            LikelihoodSpec::gaussian_identity(),
            &options,
        )
        .expect("a bounded Gaussian fit");
        let geometry = fit.geometry.as_ref().expect("a constrained fit keeps its geometry");
        let posterior = geometry.constrained_posterior.as_ref().expect("a truncated posterior");
        let mixture = posterior.smoothing_mixture().expect("one smoothing parameter was searched");
        let corrected = fit.covariance_corrected.as_ref().expect("a corrected covariance");
        let published = mixture.covariance().expect("a dense fit");
        let largest = corrected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (&a, &b) in published.iter().zip(corrected) {
            assert!((a - b).abs() <= 1e-10 * largest, "covariance {a:e} against {b:e}");
        }
        // A predictor rebuilds the node laws from the published Hessian.
        let hessian = geometry.penalized_hessian.as_array();
        let nodes = mixture
            .node_truncations(hessian.view(), &posterior.constraints, |index| {
                DenseNodePrecision::factor(
                    mixture.node_precision(hessian.view(), index)?.view(),
                    &[],
                    &[],
                )
            })
            .expect("the node laws");
        let mean = nodes
            .iter()
            .fold(Array1::<f64>::zeros(4), |sum, (_, node)| sum + &node.mean)
            / nodes.len() as f64;
        for (&a, &b) in mean.iter().zip(mixture.mean()) {
            assert!((a - b).abs() <= 1e-8 * largest.sqrt(), "mean {a:e} against {b:e}");
        }
    }
}
