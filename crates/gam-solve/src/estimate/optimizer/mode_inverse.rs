//! A square root of the inverse of the accepted penalized Hessian, and what inference reads off it.
//!
//! With `Z·Zᵀ = H⁻¹` and `Q_k = √λ_k·R_k·Z`, penalty `k` takes `‖Q_k‖²` of the rank of `H` from the
//! degrees of freedom, and `F = H⁻¹XᵀWX` keeps the rest. So the degrees of freedom, `F` and the
//! covariances are read off one matrix, and what one of them says the others say too.
//!
//! A dense fit is priced on a factorization of the rows `B`, with `H = BᵀB` less the rows of negative
//! weight (`crate::estimate::reml::penalized_root`), and `Z` is the root of that factorization. The
//! formed `H` has the rounding of its largest penalty, and a direction that the data hold weakly
//! is below that once the penalty is at its limit. A sparse fit is priced on the factor of `H`, and `Z`
//! is the root of that factor.
//!
//! `H` is `XᵀWX + S` in every fit. A Jeffreys prior bends the criterion and the mode besides, which
//! [`ModeInverse::slopes`] takes in.
//!
//! # Constraints
//! While its active rows `a` stay active, a mode answers the right-hand side of its normal equations
//! with the inverse of `H` along the directions that they leave free, and not with `H⁻¹`. That is
//! `Z'·Z'ᵀ` with `Z' = Z(1 − M·Mᵀ)`, where `M` spans the columns of `Zᵀaᵀ`. The degrees of freedom are
//! those of the fit on that face. The trace without the constraints also counts the directions
//! they took away, so `σ̂² = RSS/(n − edf)` read from it is too large (Meyer and Woodroofe 2000).

use super::inference::{AcceptedFit, applied_penalties};
use super::*;
use crate::estimate::active_face::penalty_root_on_face;
use crate::estimate::reml::penalized_root::{PenalizedRoot, PenaltyComponents, RowTriangle};
use crate::estimate::reml::reml_outer_engine::HessianFactorization;
use gam_linalg::faer_ndarray::{FaerCholesky, FaerEigh, fast_ab, fast_abt, fast_atb};
use gam_linalg::matrix::SymmetricMatrix;
use gam_linalg::roundoff::{SymmetricAssembly, accumulation_growth};

pub(in crate::estimate) struct ModeInverse {
    /// `Z`, in the conditioned original basis.
    root: Array2<f64>,
    /// `M`, orthonormal, without a column where no constraint is active.
    held: Array2<f64>,
    /// The factorization of the rows, where the criterion is priced on one.
    rows: Option<Arc<PenalizedRoot>>,
    /// The penalties that the fit applied, and `λ`.
    pub(in crate::estimate) penalties: Arc<Vec<CanonicalPenalty>>,
    pub(in crate::estimate) strengths: Array1<f64>,
    /// What an eigenvalue of `Q_kᵀQ_k`, which is at most one, can be off by.
    rounding: f64,
}

fn square_sum(matrix: &Array2<f64>) -> f64 {
    matrix.iter().map(|value| value * value).sum()
}

/// An orthonormal basis of what the columns span. A column of which only its own rounding is left beside
/// the others adds nothing.
fn basis_of(columns: &Array2<f64>) -> Array2<f64> {
    let size = columns.nrows();
    let mut basis = Array2::<f64>::zeros((size, 0));
    for column in columns.columns() {
        let mut left = column.to_owned();
        for _ in 0..2 {
            left -= &basis.dot(&basis.t().dot(&left));
        }
        let [own, left_over] = [column.dot(&column), left.dot(&left)].map(f64::sqrt);
        if left_over > accumulation_growth(size) * own {
            left /= left_over;
            basis = ndarray::concatenate![Axis(1), basis, left.insert_axis(Axis(1))];
        }
    }
    basis
}

impl ModeInverse {
    /// `H⁻¹` at the mode of `fit`, whose penalties have these `strengths`, as if no constraint were active.
    pub(in crate::estimate) fn of(
        state: &RemlState<'_>,
        fit: &PirlsResult,
        strengths: &Array1<f64>,
    ) -> Result<Self, EstimationError> {
        let penalties = crate::estimate::reml::applied_canonical_penalties_for(
            &fit.reparam_result,
            &state.canonical_penalties,
        )?;
        let (root, rows, rounding) = match &fit.stabilizedhessian_transformed {
            SymmetricMatrix::Dense(_) => {
                let rows = match &fit.penalized_root {
                    Some(rows) => Arc::clone(rows),
                    None => {
                        let lambdas = strengths.to_vec();
                        let components = PenaltyComponents {
                            canonical: &penalties,
                            projected: None,
                            lambdas: &lambdas,
                        };
                        let data = RowTriangle::of_curvature(state.x(), fit.finalweights.view())?;
                        Arc::new(PenalizedRoot::of_curvature(&data, &components)?)
                    }
                };
                let root = rows.coefficients_of_the_basis().clone();
                // `p` reflections, each of some sixteen roundings an entry (Higham, Lemma 19.3).
                let rounding = accumulation_growth(16 * rows.dim() * rows.dim());
                (root, Some(rows), rounding)
            }
            // In the basis of the design.
            SymmetricMatrix::Sparse(_) => {
                let hessian = fit.dense_stabilizedhessian_transformed("the inverse at the mode")?;
                let root = gam_linalg::utils::certified_spd_factorize(
                    &hessian,
                    SymmetricAssembly::Mirrored,
                    "posterior covariance",
                )
                .map_err(|error| {
                    EstimationError::RemlOptimizationFailed(format!(
                        "posterior covariance requires an exact SPD Hessian factorization: {error}"
                    ))
                })?
                .inverse_root();
                let condition = square_sum(&hessian).sqrt() * square_sum(&root);
                (root, None, accumulation_growth(hessian.nrows()) * condition)
            }
        };
        let held = Array2::zeros((root.ncols(), 0));
        Ok(Self { root, held, rows, penalties, strengths: strengths.clone(), rounding })
    }

    /// The same for the accepted fit, with the constraints that are active.
    pub(super) fn at(fit: &AcceptedFit<'_, '_>) -> Result<Self, EstimationError> {
        let mut inverse = Self::of(fit.state, fit.pirls, fit.lambdas)?;
        if let Some(nearest) = fit.nearest {
            let qs = &fit.pirls.reparam_result.qs;
            inverse.held = basis_of(&fast_abt(&fast_atb(&inverse.root, qs), &nearest.active));
        }
        Ok(inverse)
    }

    /// `Z`.
    pub(super) fn root(&self) -> &Array2<f64> {
        &self.root
    }

    pub(super) fn into_root(self) -> Array2<f64> {
        self.root
    }

    /// `H⁻¹`, whether a constraint is active or not.
    pub(super) fn covariance(&self) -> Array2<f64> {
        let mut covariance = fast_abt(&self.root, &self.root);
        gam_linalg::matrix::symmetrize_in_place(&mut covariance);
        covariance
    }

    /// `H⁻¹` times the penalized gradient of `fit`, the way from its coefficients to the minimum of its
    /// parabola with the sign turned.
    pub(super) fn step(&self, fit: &PirlsResult) -> Array1<f64> {
        let gradient = fit.reparam_result.qs.dot(&fit.penalized_gradient_transformed);
        self.root.dot(&self.root.t().dot(&gradient))
    }

    /// What is left of rows in the basis `Z` along the directions that the active constraints leave free.
    fn free(&self, image: Array2<f64>) -> Array2<f64> {
        if self.held.is_empty() {
            return image;
        }
        let taken = fast_abt(&fast_ab(&image, &self.held), &self.held);
        image - taken
    }

    /// How many directions the fit has.
    fn rank(&self) -> usize {
        self.root.ncols() - self.held.ncols()
    }

    /// `Q_k`.
    fn penalized(&self, index: usize) -> Array2<f64> {
        match &self.rows {
            Some(rows) => rows.penalized_rows(index).to_owned(),
            None => {
                let penalty = &self.penalties[index];
                let root = self.root.slice(s![penalty.col_range.clone(), ..]);
                fast_ab(&penalty.root, &root) * self.strengths[index].sqrt()
            }
        }
    }

    /// `J = ∂β̂/∂ρ`, one column for each strength, of the mode of `fit` without its constraints.
    ///
    /// `J_k = −(H − H_Φ)⁻¹·λ_k S̃_k β̂`, with `H_Φ` the curvature of a Jeffreys prior where the fit has one. `Z` is
    /// the root for `H = XᵀWX + S` without it, so it is taken off here: `ZᵀHZ` is the identity and
    /// `H − H_Φ` is `1 − ZᵀH_ΦZ` in this basis. There `λ_k S̃_k β̂` is `Q_kᵀ·√λ_k·R_k β̂`.
    pub(in crate::estimate) fn slopes(
        &self,
        state: &RemlState<'_>,
        fit: &PirlsResult,
    ) -> Result<Array2<f64>, EstimationError> {
        let mode = fit.reparam_result.qs.dot(fit.beta_transformed.as_ref());
        let mut pulls = Array2::zeros((self.root.ncols(), self.penalties.len()));
        for (index, penalty) in self.penalties.iter().enumerate() {
            let held = penalty.root.dot(&mode.slice(s![penalty.col_range.clone()]));
            let pull = self.penalized(index).t().dot(&held) * self.strengths[index].sqrt();
            pulls.column_mut(index).assign(&pull);
        }
        if let Some(prior) = state.jeffreys_curvature(fit)? {
            let left = Array2::eye(self.root.ncols())
                - fast_atb(&self.root, &fast_ab(&prior, &self.root));
            let factor = left.cholesky(faer::Side::Lower).map_err(|reason| {
                EstimationError::RemlOptimizationFailed(format!(
                    "the posterior under the Jeffreys prior has no curvature at its mode: {reason:?}"
                ))
            })?;
            factor.solve_mat_in_place(&mut pulls);
        }
        Ok(-fast_ab(&self.root, &pulls))
    }

    /// The degrees of freedom of the fit, on the face that the active constraints leave.
    ///
    /// `‖Q_k‖²` is at most the rank of the penalty where no other part of `H` is negative (#2901).
    /// Nonnegative weights give that for every penalty. An observed weight can be negative, and then the
    /// largest eigenvalue of `Q_kQ_kᵀ` says it.
    pub(super) fn degrees_of_freedom(
        &self,
        fit: &AcceptedFit<'_, '_>,
    ) -> Result<EdfBundle, EstimationError> {
        let pirls = fit.pirls;
        let structural =
            pirls.finalweights.iter().all(|weight| weight.is_finite() && *weight >= 0.0);
        let free = match fit.nearest {
            Some(nearest) => crate::active_set::free_basis_of_rows(&nearest.active)?,
            None => None,
        };
        let penalties = applied_penalties(pirls)?;
        let (mut traces, mut bands) = (Vec::new(), Vec::new());
        let (mut bounds, mut ranks) = (Vec::new(), Vec::new());
        for (index, penalty) in penalties.iter().enumerate() {
            let rank = match &free {
                Some(free) => {
                    let free = free.slice(s![penalty.col_range.clone(), ..]);
                    penalty_root_on_face(penalty.root.view(), free)?.nrows()
                }
                None => penalty.rank(),
            };
            let held = self.free(self.penalized(index));
            traces.push(square_sum(&held));
            // Every row of `Q_k` is rounded, one along a held direction too.
            bands.push(self.rounding * penalty.rank() as f64);
            ranks.push(rank);
            bounds.push(if structural || held.is_empty() {
                EdfRankBound::Certified(EdfRankCertificate::Structural)
            } else {
                let (shares, _) = fast_abt(&held, &held)
                    .eigh(faer::Side::Lower)
                    .map_err(EstimationError::EigendecompositionFailed)?;
                let (smallest_pivot, band) =
                    (1.0 - shares.fold(0.0_f64, |most, &share| most.max(share)), self.rounding);
                if smallest_pivot >= -band {
                    EdfRankBound::Certified(EdfRankCertificate::Numerical { smallest_pivot, band })
                } else {
                    EdfRankBound::Uncertified { smallest_pivot, band }
                }
            });
        }
        let joint = &pirls.reparam_result.e_transformed;
        let joint_rank = match &free {
            Some(free) => penalty_root_on_face(joint.view(), free.view())?.nrows(),
            None => joint.nrows(),
        };
        let nullity = self.rank().saturating_sub(joint_rank) as f64;
        penalized_edf_bundle_within_bands(&traces, &bands, &bounds, &ranks, self.rank(), nullity)
    }

    /// `F = Z'·Z'ᵀ·XᵀWX` and `Z'·Z'ᵀ·XᵀWX·Z'·Z'ᵀ`, with `gram` the formed `XᵀWX`.
    ///
    /// `F` is not symmetric: the reference degrees of freedom `tr(F²)` read it (gam#1027). Its trace is the
    /// degrees of freedom. From the rows `R` of the data it is `Z'·(R·Z')ᵀ·R`, and no direction of
    /// `R·Z'` is longer than one, so the error grows with the root of `cond(H)`. A product with
    /// `H⁻¹` put `H·F` 3.9% away from `XᵀWX` at `cond(H) = 2.1e8` (#2668), and a solve for it loses
    /// every digit of a column that nearly repeats others. Where `H` is known as a sum alone,
    /// `F = 1 − Z·Σ_k Q_kᵀ·√λ_k·R_k` has the same error, as long as `Z·Zᵀ·H` is the identity.
    pub(super) fn influence(&self, gram: &Array2<f64>) -> [Array2<f64>; 2] {
        let root = self.free(self.root.clone());
        let influence = match &self.rows {
            Some(rows) => {
                let [(seen, image), (against, taken)] = rows.of_the_data();
                let mut turned = fast_atb(&self.free(image.to_owned()), &seen);
                if !taken.is_empty() {
                    turned -= &fast_atb(&self.free(taken.to_owned()), &against);
                }
                fast_ab(&root, &turned)
            }
            None if self.rank() < root.nrows() => fast_ab(&root, &fast_atb(&root, gram)),
            None => {
                let mut influence = Array2::<f64>::eye(root.nrows());
                for (index, penalty) in self.penalties.iter().enumerate() {
                    let answer = fast_abt(&root, &self.penalized(index));
                    let taken = fast_ab(&answer, &penalty.root) * self.strengths[index].sqrt();
                    let mut columns = influence.slice_mut(s![.., penalty.col_range.clone()]);
                    columns -= &taken;
                }
                influence
            }
        };
        let mut frequentist = fast_abt(&fast_ab(&influence, &root), &root);
        gam_linalg::matrix::symmetrize_in_place(&mut frequentist);
        [influence, frequentist]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// Beside a column of 1e8 a second one of 1e-8 is a direction, and what only the rounding of the
    /// first one leaves of a third is none.
    #[test]
    fn a_column_counts_by_its_own_length() {
        let columns = array![[1e8, 1e8, 3e8], [1e8, 1e8, 3e8], [0.0, 1e-3, 0.0]];
        let basis = basis_of(&columns);
        assert_eq!(basis.ncols(), 2, "{basis}");
        let gap = basis.t().dot(&basis) - Array2::<f64>::eye(2);
        assert!(gap.iter().all(|gap| gap.abs() < 1e-14), "{gap}");
        let small = basis_of(&array![[1e8, 0.0], [1e8, 1e-8], [0.0, 1e-8]]);
        assert_eq!(small.ncols(), 2, "{small}");
    }
}
