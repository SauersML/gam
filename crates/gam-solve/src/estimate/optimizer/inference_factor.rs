//! The certified factors of the accepted Hessian that every reported solve reads.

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
    })?;
    Ok(())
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

    /// [`penalty_block_traces`] on this factor of `hessian`.
    pub(in crate::estimate) fn penalty_block_traces(
        &self,
        hessian: &gam_linalg::matrix::SymmetricMatrix,
        roots: impl Iterator<Item = Array2<f64>>,
        lambdas: &Array1<f64>,
    ) -> Result<(Vec<f64>, Vec<f64>), EstimationError> {
        penalty_block_traces(
            roots,
            lambdas,
            hessian.max_abs_entry(),
            self.inverse_one_norm_estimate(hessian.nrows())?,
            |root| {
                let solution = self.certified_solve(hessian, root, "penalty-block EDF trace")?;
                let solved_rhs = self.solved_rhs(root);
                let residual = hessian.dot_matrix(&solution) - &solved_rhs;
                Ok((solution, solved_rhs, residual))
            },
        )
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

    pub(super) fn certified_vector_solve(
        &self,
        hessian: &gam_linalg::matrix::SymmetricMatrix,
        rhs: &Array1<f64>,
        label: &str,
    ) -> Result<Array1<f64>, EstimationError> {
        let rhs = rhs.view().insert_axis(Axis(1)).to_owned();
        Ok(self.certified_solve(hessian, &rhs, label)?.column(0).to_owned())
    }

    /// `(coefficients, penalty nullity)` for the EDF bundle. An identified
    /// inverse counts only its identified directions, and every unidentified
    /// direction lies in the penalty's null space, so it leaves that nullity too.
    pub(in crate::estimate) fn edf_dimensions(&self, coefficients: usize, penalty_nullity: f64) -> (usize, f64) {
        match self {
            Self::Strict(_) => (coefficients, penalty_nullity),
            Self::Identified(inverse) => {
                let unidentified = coefficients.saturating_sub(inverse.rank());
                (
                    inverse.rank(),
                    (penalty_nullity - unidentified as f64).max(0.0),
                )
            }
        }
    }

    fn identified(&self) -> Option<&crate::estimate::identified_hessian::IdentifiedHessianInverse> {
        match self {
            Self::Strict(_) => None,
            Self::Identified(inverse) => Some(inverse),
        }
    }

    /// The right-hand side a solve is certified against: `B` for the strict
    /// factor, `U·Uᵀ·B` for the identified inverse.
    fn solved_rhs(&self, rhs: &Array2<f64>) -> Array2<f64> {
        match self {
            Self::Strict(_) => rhs.clone(),
            Self::Identified(inverse) => inverse.project(rhs),
        }
    }

    fn inverse_one_norm_estimate(&self, dimension: usize) -> Result<f64, EstimationError> {
        inverse_one_norm_estimate(dimension, |rhs| match self {
            Self::Strict(factor) => factor.solvemulti(rhs).map_err(|reason| {
                EstimationError::RemlOptimizationFailed(format!(
                    "EDF trace band: exact factorized solve failed: {reason}"
                ))
            }),
            Self::Identified(inverse) => Ok(inverse.apply(rhs)),
        })
    }
}

/// Hager–Higham estimate of `‖H⁻¹‖₁` from the factor's own solves, for the EDF
/// trace bands (#2901). It is a lower bound, so the bands' second-order term is
/// an estimate.
fn inverse_one_norm_estimate<E>(
    dimension: usize,
    solve_matrix: impl Fn(&Array2<f64>) -> Result<Array2<f64>, E>,
) -> Result<f64, E> {
    let solve = |values: &mut [f64]| -> Result<(), E> {
        let rhs = Array2::from_shape_fn((dimension, 1), |(row, _)| values[row]);
        for (slot, value) in values.iter_mut().zip(solve_matrix(&rhs)?.iter()) {
            *slot = *value;
        }
        Ok(())
    };
    gam_linalg::condition::estimate_inverse_one_norm(dimension, solve, solve)
}

/// Every block's penalty trace `λ_k·tr(H⁻¹S̃_k)`, for `roots` with `S̃_k = R_k·R_kᵀ`, and
/// the rounding band of the solve that formed it (#2901). `solve(R)` is `H⁻¹R`, the
/// right-hand side it was certified against and its residual.
pub(super) fn penalty_block_traces(
    roots: impl Iterator<Item = Array2<f64>>,
    lambdas: &Array1<f64>,
    hessian_max_abs: f64,
    inverse_one_norm: f64,
    solve: impl Fn(&Array2<f64>) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>), EstimationError>,
) -> Result<(Vec<f64>, Vec<f64>), EstimationError> {
    let mut traces = Vec::with_capacity(lambdas.len());
    let mut bands = Vec::with_capacity(lambdas.len());
    for (root, &lambda) in roots.zip(lambdas) {
        if root.is_empty() {
            traces.push(0.0);
            bands.push(0.0);
            continue;
        }
        let (solution, solved_rhs, residual) = solve(&root)?;
        traces.push(lambda * (&solution * &root).sum());
        bands.push(
            gam_linalg::roundoff::solved_penalty_trace_band(
                lambda,
                solved_rhs.view(),
                solution.view(),
                residual.view(),
                hessian_max_abs,
                inverse_one_norm,
            )
            .map_err(EstimationError::InvalidInput)?,
        );
    }
    Ok((traces, bands))
}

/// The original-basis penalized Hessian's factor for the dense inference
/// bundle: a certified strict Cholesky, or, when the transformed factor was
/// identified, the same identified inverse rotated through `Qs`.
pub(super) enum OriginalBasisHessianFactor<'a> {
    Strict(gam_linalg::utils::CertifiedSpdFactor<'a>),
    Identified {
        hessian: &'a Array2<f64>,
        inverse: crate::estimate::identified_hessian::IdentifiedHessianInverse,
        label: &'static str,
    },
}

impl<'a> OriginalBasisHessianFactor<'a> {
    pub(super) fn new(
        hessian: &'a Array2<f64>,
        transformed: Option<&InferenceHessianFactor>,
        qs: &Array2<f64>,
        label: &'static str,
    ) -> Result<Self, gam_linalg::utils::CertifiedSymmetricSolveError> {
        match transformed.and_then(InferenceHessianFactor::identified) {
            Some(inverse) => Ok(Self::Identified {
                hessian,
                inverse: inverse.rotated(qs),
                label,
            }),
            // `hessian` is `map_hessian_to_original_basis`'s congruence
            // `Qs·H·Qsᵀ`, symmetrized there: both triangles hold one value.
            None => gam_linalg::utils::certified_spd_factorize(
                hessian,
                SymmetricAssembly::Mirrored,
                label,
            )
            .map(Self::Strict),
        }
    }

    pub(super) fn solve_matrix(
        &self,
        rhs: &Array2<f64>,
    ) -> Result<Array2<f64>, gam_linalg::utils::CertifiedSymmetricSolveError> {
        match self {
            Self::Strict(factor) => factor.solve_matrix(rhs).map(|solved| solved.0),
            Self::Identified {
                hessian,
                inverse,
                label,
            } => inverse.certified_solve(hessian, rhs, label),
        }
    }

    pub(super) fn inverse(&self) -> Result<Array2<f64>, gam_linalg::utils::CertifiedSymmetricSolveError> {
        match self {
            Self::Strict(factor) => factor
                .inverse()
                .map(gam_linalg::utils::CertifiedSpdInverse::into_inverse),
            Self::Identified {
                hessian,
                inverse,
                label,
            } => inverse.certified_inverse(hessian, label),
        }
    }

    /// The right-hand side a solve is certified against: `B` for the strict
    /// factor, `U·Uᵀ·B` for the identified inverse.
    pub(super) fn solved_rhs(&self, rhs: &Array2<f64>) -> Array2<f64> {
        match self {
            Self::Strict(_) => rhs.clone(),
            Self::Identified { inverse, .. } => inverse.project(rhs),
        }
    }

    pub(super) fn inverse_one_norm_estimate(
        &self,
        dimension: usize,
    ) -> Result<f64, gam_linalg::utils::CertifiedSymmetricSolveError> {
        inverse_one_norm_estimate(dimension, |rhs| self.solve_matrix(rhs))
    }
}
