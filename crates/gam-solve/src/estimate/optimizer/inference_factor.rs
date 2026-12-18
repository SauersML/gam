//! Products with the inverse of the accepted Hessian `H`, in the basis of the conditioned design.

use super::inference::{AcceptedFit, applied_penalties};
use super::mode_inverse::ModeInverse;
use super::*;
use gam_linalg::faer_ndarray::{fast_ab, fast_atb};
use gam_linalg::matrix::{FactorizedSystem, SymmetricMatrix};
use gam_linalg::roundoff::{SymmetricAssembly, cholesky_solve_backward_band};
use gam_linalg::utils::certify_linear_system_residual;
use std::borrow::Cow;

/// The factor of the sparse `H` of a fit whose square matrices don't fit. A sparse fit is solved in the
/// basis of its design.
pub(super) struct SparseFactor<'f> {
    hessian: &'f SymmetricMatrix,
    factor: Box<dyn FactorizedSystem>,
}

impl<'f> SparseFactor<'f> {
    /// No diagonal is added to `H`.
    pub(super) fn of(fit: &AcceptedFit<'f, '_>) -> Result<Self, EstimationError> {
        let hessian = &fit.pirls.penalized_hessian_transformed;
        let penalized = fit.pirls.reparam_result.e_transformed.nrows();
        let assembly = SymmetricAssembly::penalized_gram(fit.state.y.len(), penalized);
        let factor = hessian.factorize(assembly).map_err(|reason| {
            EstimationError::RemlOptimizationFailed(format!(
                "exact inference Hessian factorization failed: {reason}"
            ))
        })?;
        Ok(Self { hessian, factor })
    }

    /// `H⁻¹·B`, certified against `B`.
    pub(super) fn times(
        &self,
        rhs: &Array2<f64>,
        label: &str,
    ) -> Result<Array2<f64>, EstimationError> {
        let solution = self.factor.solvemulti(rhs).map_err(|reason| {
            EstimationError::RemlOptimizationFailed(format!(
                "{label}: exact factorized solve failed: {reason}"
            ))
        })?;
        let size = self.hessian.nrows();
        let residual = self.hessian.dot_matrix(&solution) - rhs;
        certify_linear_system_residual(
            size,
            self.hessian.max_abs_entry(),
            rhs,
            &solution,
            &residual,
            cholesky_solve_backward_band(size),
            label,
        )
        .map_err(|error| {
            EstimationError::RemlOptimizationFailed(format!(
                "exact factorized inference solve did not certify: {error}"
            ))
        })?;
        Ok(solution)
    }
}

/// `H⁻¹` by its products.
#[derive(Clone, Copy)]
pub(super) enum InverseHessian<'a> {
    /// `Z` with `Z·Zᵀ = H⁻¹`.
    Root(&'a Array2<f64>),
    Factor(&'a SparseFactor<'a>),
}

impl<'a> InverseHessian<'a> {
    /// `H⁻¹·B`.
    pub(super) fn times(self, rhs: &Array2<f64>, label: &str) -> Result<Array2<f64>, EstimationError> {
        match self {
            Self::Root(root) => Ok(fast_ab(root, &fast_atb(root, rhs))),
            Self::Factor(factor) => factor.times(rhs, label),
        }
    }

    /// `bᵀH⁻¹b` of every row `b`.
    pub(super) fn variances(
        self,
        rows: &Array2<f64>,
        label: &str,
    ) -> Result<Array1<f64>, EstimationError> {
        Ok(match self {
            Self::Root(root) => fast_ab(rows, root).mapv(|value| value * value).sum_axis(Axis(1)),
            Self::Factor(factor) => {
                let solved = factor.times(&rows.t().to_owned(), label)?;
                (rows * &solved.t()).sum_axis(Axis(1))
            }
        })
    }

    /// `Z`, which is formed for the sparse `fit` that has only a factor.
    pub(super) fn root(
        self,
        fit: &AcceptedFit<'_, '_>,
    ) -> Result<Cow<'a, Array2<f64>>, EstimationError> {
        Ok(match self {
            Self::Root(root) => Cow::Borrowed(root),
            Self::Factor(_) => {
                Cow::Owned(ModeInverse::of(fit.state, fit.pirls, fit.lambdas)?.into_root())
            }
        })
    }
}

/// The degrees of freedom of a sparse fit that forms no square matrix, from one certified solve for each
/// penalty. `tr_k ≤ rank_k` holds by the inertia of `H − λ_k S̃_k` where a weight is negative (#2901).
pub(super) fn degrees_of_freedom_by_solves(
    fit: &AcceptedFit<'_, '_>,
    factor: &SparseFactor<'_>,
    hessian: &faer::sparse::SparseColMat<usize, f64>,
) -> Result<EdfBundle, EstimationError> {
    let pirls = fit.pirls;
    let formed = &pirls.penalized_hessian_transformed;
    let p = formed.nrows();
    let structural = pirls.finalweights.iter().all(|weight| weight.is_finite() && *weight >= 0.0);
    let solve = |rhs: &Array2<f64>| factor.times(rhs, "penalty-block EDF trace");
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
