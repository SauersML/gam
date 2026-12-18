//! The certified factors of the accepted Hessian that every reported solve reads.

use super::inference::{AcceptedFit, applied_penalties};
use super::*;
use gam_linalg::matrix::FactorizedSystem;
use gam_linalg::roundoff::SymmetricAssembly;

/// The η band of a strict SPD solve of `hessian` (#4038): the unpivoted
/// Cholesky band of [`gam_linalg::roundoff::cholesky_solve_backward_band`],
/// plus, for a dense `hessian`, the asymmetry the factor never read (the dense
/// factorization reads one triangle while the residual is formed with the
/// stored matrix).
fn strict_cholesky_solve_band(hessian: &gam_linalg::matrix::SymmetricMatrix) -> f64 {
    let cholesky = gam_linalg::roundoff::cholesky_solve_backward_band(hessian.nrows());
    match hessian {
        gam_linalg::matrix::SymmetricMatrix::Dense(dense) => {
            cholesky
                + gam_linalg::utils::symmetric_part_defect_band(dense, hessian.max_abs_entry())
        }
        gam_linalg::matrix::SymmetricMatrix::Sparse(_) => cholesky,
    }
}

pub(super) fn certify_factorized_inference_solve(
    hessian: &gam_linalg::matrix::SymmetricMatrix,
    rhs: &Array2<f64>,
    solution: &Array2<f64>,
    label: &str,
) -> Result<(), EstimationError> {
    let residual = hessian.dot_matrix(solution) - rhs;
    gam_linalg::utils::certify_linear_system_residual(
        hessian.nrows(),
        hessian.max_abs_entry(),
        rhs,
        solution,
        &residual,
        strict_cholesky_solve_band(hessian),
        label,
    )
    .map_err(|error| {
        EstimationError::RemlOptimizationFailed(format!(
            "exact factorized inference solve did not certify: {error}"
        ))
    })
}

/// The accepted inference factor of the transformed penalized Hessian: its
/// strict Cholesky, or, when that refuses, its inverse on the identified
/// subspace PIRLS solved it on and the criterion scored (#2901 V22).
pub(in crate::estimate) enum InferenceHessianFactor {
    Strict(Box<dyn FactorizedSystem>),
    Identified(crate::estimate::identified_hessian::IdentifiedHessianInverse),
}

impl InferenceHessianFactor {
    /// Factor the exact Hessian PIRLS minted, with no diagonal added. When the strict
    /// factor refuses, a dense `H` is taken on its identified subspace.
    pub(in crate::estimate) fn new(
        hessian: &gam_linalg::matrix::SymmetricMatrix,
        observations: usize,
        penalty_rank: usize,
    ) -> Result<Self, EstimationError> {
        let reason = match hessian.factorize(SymmetricAssembly::penalized_gram(
            observations,
            penalty_rank,
        )) {
            Ok(factor) => return Ok(Self::Strict(factor)),
            Err(reason) => reason,
        };
        let gam_linalg::matrix::SymmetricMatrix::Dense(dense) = hessian else {
            return Err(EstimationError::RemlOptimizationFailed(format!(
                "exact inference Hessian factorization failed: {reason}"
            )));
        };
        let inverse =
            crate::estimate::identified_hessian::IdentifiedHessianInverse::from_dense(dense, penalty_rank)?;
        log::debug!(
            "[#2901 V22] the penalized Hessian is singular on {} of {} coefficient directions \
             (strict factorization: {reason}); inference is taken on its identified subspace",
            dense.nrows().saturating_sub(inverse.rank()),
            dense.nrows(),
        );
        Ok(Self::Identified(inverse))
    }

    /// Solve `H·X = B` and certify it: against `B` for the strict factor, and
    /// against its identified part `U·Uᵀ·B` for the identified inverse, whose
    /// solution is the min-norm one.
    pub(in crate::estimate) fn certified_solve(
        &self,
        hessian: &gam_linalg::matrix::SymmetricMatrix,
        rhs: &Array2<f64>,
        label: &str,
    ) -> Result<Array2<f64>, EstimationError> {
        match self {
            Self::Strict(factor) => {
                let solution = factor.solvemulti(rhs).map_err(|reason| {
                    EstimationError::RemlOptimizationFailed(format!(
                        "{label}: exact factorized solve failed: {reason}"
                    ))
                })?;
                certify_factorized_inference_solve(hessian, rhs, &solution, label)?;
                Ok(solution)
            }
            // The identified inverse exists only for a dense Hessian.
            Self::Identified(inverse) => match hessian {
                gam_linalg::matrix::SymmetricMatrix::Dense(dense) => inverse
                    .certified_solve(dense, rhs, label)
                    .map_err(|error| {
                        EstimationError::RemlOptimizationFailed(format!(
                            "exact factorized inference solve did not certify: {error}"
                        ))
                    }),
                gam_linalg::matrix::SymmetricMatrix::Sparse(_) => {
                    Err(EstimationError::RemlOptimizationFailed(format!(
                        "{label}: an identified-subspace inverse is certified only against the \
                         dense Hessian it was taken on"
                    )))
                }
            },
        }
    }
}

/// The degrees of freedom of a sparse fit that forms no square matrix, from one certified solve for each
/// penalty. `tr_k ≤ rank_k` holds by the inertia of `H − λ_k S̃_k` where a weight is negative (#2901).
pub(super) fn degrees_of_freedom_by_solves(
    fit: &AcceptedFit<'_, '_>,
    factor: &InferenceHessianFactor,
    hessian: &faer::sparse::SparseColMat<usize, f64>,
) -> Result<EdfBundle, EstimationError> {
    let pirls = fit.pirls;
    let formed = &pirls.stabilizedhessian_transformed;
    let p = formed.nrows();
    let structural = !fit.state.config.firth_bias_reduction
        && pirls.finalweights.iter().all(|weight| weight.is_finite() && *weight >= 0.0);
    let solve = |rhs: &Array2<f64>| factor.certified_solve(formed, rhs, "penalty-block EDF trace");
    let inverse_one_norm = inverse_one_norm_estimate(p, solve)?;
    let (mut traces, mut bands) = (Vec::new(), Vec::new());
    let (mut bounds, mut ranks) = (Vec::new(), Vec::new());
    for (penalty, &lambda) in applied_penalties(pirls)?.iter().zip(fit.lambdas) {
        ranks.push(penalty.rank());
        bounds.push(if structural {
            EdfRankBound::Certified(EdfRankCertificate::Structural)
        } else {
            let block = penalty.root.t().dot(&penalty.root) * lambda;
            let governor = gam_runtime::resource::MemoryGovernor::global();
            sparse_numerical_rank_bound(hessian, block.view(), penalty.col_range.start, governor)?
        });
        // `S̃_k = R_k·R_kᵀ`.
        let mut root = Array2::<f64>::zeros((p, penalty.rank()));
        root.slice_mut(s![penalty.col_range.clone(), ..]).assign(&penalty.root.t());
        if root.is_empty() {
            traces.push(0.0);
            bands.push(0.0);
            continue;
        }
        let solution = solve(&root)?;
        let residual = formed.dot_matrix(&solution) - &root;
        traces.push(lambda * (&solution * &root).sum());
        let band = gam_linalg::roundoff::solved_penalty_trace_band(
            lambda,
            root.view(),
            solution.view(),
            residual.view(),
            formed.max_abs_entry(),
            inverse_one_norm,
        );
        bands.push(band.map_err(EstimationError::InvalidInput)?);
    }
    let nullity = p.saturating_sub(pirls.reparam_result.e_transformed.nrows()) as f64;
    penalized_edf_bundle_within_bands(&traces, &bands, &bounds, &ranks, p, nullity)
}

/// Hager–Higham estimate of `‖H⁻¹‖₁` from the factor's own solves, for the bands of the traces (#2901). It
/// is a lower bound, so the bands' second-order term is an estimate.
fn inverse_one_norm_estimate(
    dimension: usize,
    solve_matrix: impl Fn(&Array2<f64>) -> Result<Array2<f64>, EstimationError>,
) -> Result<f64, EstimationError> {
    let solve = |values: &mut [f64]| -> Result<(), EstimationError> {
        let rhs = Array2::from_shape_fn((dimension, 1), |(row, _)| values[row]);
        for (slot, value) in values.iter_mut().zip(solve_matrix(&rhs)?.iter()) {
            *slot = *value;
        }
        Ok(())
    };
    gam_linalg::condition::estimate_inverse_one_norm(dimension, solve, solve)
}
