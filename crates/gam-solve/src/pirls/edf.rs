use crate::estimate::EstimationError;
use crate::estimate::reml::penalized_root::{PenalizedFit, PenalizedRoot};
use gam_linalg::faer_ndarray::{FaerLblt, array2_to_matmut};
use gam_linalg::matrix::SymmetricMatrix;
use gam_linalg::roundoff::SymmetricAssembly;
use gam_linalg::sparse_exact::{SparseExactFactor, solve_sparse_spdmulti};
use gam_problem::Coefficients;
use ndarray::Array2;
use std::sync::Arc;

use super::PirlsPenalty;

/// Result of the stable penalized least squares solve
#[derive(Clone)]
pub(crate) struct StablePLSResult {
    /// Solution vector beta
    pub beta: Coefficients,
    /// Final penalized Hessian matrix (sparse or dense depending on solve path)
    pub penalized_hessian: SymmetricMatrix,
    /// Effective degrees of freedom
    pub edf: f64,
    /// The factorization of a solve through the rows' root and what the fit reads off it.
    pub root: Option<(Arc<PenalizedRoot>, PenalizedFit)>,
}

/// EDF from the factorization of a dense penalized Hessian, which may be indefinite where
/// constraints hold the coefficients (#2901).
pub(super) fn calculate_edf_from_factor(
    factor: &FaerLblt,
    penalty: &PirlsPenalty,
) -> Result<f64, EstimationError> {
    edf_from_solve(&penalty.root, |mut rhs| {
        factor.solve_in_place(array2_to_matmut(&mut rhs));
        Some(rhs)
    })
}

/// EDF from an already-factorized sparse penalized Hessian.
///
/// `tr(H⁻¹ S_λ) = tr(H⁻¹ EᵀE)` is exact either way it is formed: as
/// `Σ_r e_r H⁻¹ e_rᵀ` against the Takahashi selected inverse (every pair inside
/// a row's support is a nonzero of `S_λ ⊆ H`, so on the selected pattern), or by
/// solving `H X = Eᵀ` for all `r` columns. The first costs the recurrence
/// `Σ_j c_j²` over `L`'s column counts, the second `4·nnz(L)·r`; the cheaper one
/// is taken. For a many-level random effect `r` is the level count and the
/// recurrence is linear in it, where the solves are quadratic.
pub(super) fn calculate_edf_from_sparse_factor(
    factor: &SparseExactFactor,
    penalty: &PirlsPenalty,
) -> Result<f64, EstimationError> {
    let root = &penalty.root;
    let solve_flops = factor.factor_nnz().saturating_mul(4 * root.nrows());
    if factor.selected_inverse_flops() < solve_flops {
        let trace = factor
            .selected_inverse()
            .map_or(f64::NAN, |inverse| inverse.trace_root_gram(root.view(), 0));
        return edf_from_trace(root, trace);
    }
    edf_from_solve(root, |rhs| solve_sparse_spdmulti(factor, &rhs).ok())
}

/// EDF of a penalized Hessian on either storage.
///
/// The factorization is a certified Cholesky, so an indefinite `H` is refused
/// rather than turned into an EDF. `X'WX` comes from `fast_xt_diag_x`, which
/// mirrors, so the penalty root's Gram over `r` rows is the only term that can
/// separate the two triangles.
pub(super) fn calculate_edf(
    penalized_hessian: &SymmetricMatrix,
    penalty: &PirlsPenalty,
) -> Result<f64, EstimationError> {
    let assembly = SymmetricAssembly::penalized_gram(0, penalty.rank());
    edf_from_solve(&penalty.root, |rhs| {
        penalized_hessian.factorize(assembly).ok()?.solvemulti(&rhs).ok()
    })
}

/// `p − tr(H⁻¹S)` for `S = EᵀE`, where `solve` maps `Eᵀ` to `H⁻¹Eᵀ`.
fn edf_from_solve(
    root: &Array2<f64>,
    solve: impl FnOnce(Array2<f64>) -> Option<Array2<f64>>,
) -> Result<f64, EstimationError> {
    if root.nrows() == 0 {
        return Ok(root.ncols() as f64);
    }
    let trace = solve(root.t().to_owned()).map_or(f64::NAN, |solution| {
        solution
            .iter()
            .zip(root.t())
            .fold(0.0, |trace, (&solved, &entry)| trace + solved * entry)
    });
    edf_from_trace(root, trace)
}

/// The EDF for `trace = tr(H⁻¹S)`, at least the dimension the penalty leaves free.
/// `clamp` passes NaN through, so a trace that is not a number is refused first.
fn edf_from_trace(root: &Array2<f64>, trace: f64) -> Result<f64, EstimationError> {
    if !trace.is_finite() {
        return Err(EstimationError::InnerSolveUnresolvedAtRho {
            context: "the penalized trace tr(H^-1 S)",
        });
    }
    let (rank, p) = root.dim();
    Ok((p as f64 - trace).clamp(p.saturating_sub(rank) as f64, p as f64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_linalg::matrix::SymmetricMatrix;
    use ndarray::array;

    /// Regression: a penalty with MORE rows than coefficient columns (`r > p`)
    /// is legitimate for factor-smooth / random-slope / random-effect
    /// structures whose penalty roots are stacked or full-rank. The
    /// min-penalty-dof floor `mp = max(p - r, 0)` must be computed in `f64`,
    /// because the `usize` subtraction `p - r` underflows and panics with
    /// "attempt to subtract with overflow" when `r > p`. This exercises the
    /// `r > p` path on the dense EDF entry point and asserts that the floor is
    /// honored (no panic, finite EDF in `[0, p]`).
    #[test]
    pub(crate) fn calculate_edf_floors_when_penalty_rank_exceeds_coefficient_dim() {
        // p = 2 coefficients, r = 3 penalty rows (r > p).
        let p = 2usize;
        // SPD penalized Hessian (well-conditioned, dense path).
        let hessian = SymmetricMatrix::Dense(array![[4.0, 1.0], [1.0, 3.0]]);
        // e_transformed has shape (r, p) = (3, 2): more penalty rows than
        // coefficient columns — the factor/random-slope structure.
        let e_transformed = array![[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]];
        assert_eq!(e_transformed.nrows(), 3);
        assert_eq!(e_transformed.ncols(), p);

        let penalty = PirlsPenalty {
            gram: e_transformed.t().dot(&e_transformed),
            root: e_transformed,
        };
        let edf = calculate_edf(&hessian, &penalty)
            .expect("EDF solve should succeed for an SPD Hessian with r > p");

        // mp = max(p - r, 0) = 0, so the EDF is floored at 0 and capped at p.
        assert!(
            edf.is_finite(),
            "EDF must be finite for r > p penalty, got {edf}"
        );
        assert!(
            (0.0..=p as f64).contains(&edf),
            "EDF must lie in [0, {p}] for r > p penalty, got {edf}"
        );
    }

    /// The sparse-factor EDF, in both of its exact forms (selected-inverse
    /// contraction and multi-RHS solve), equals the dense-solve EDF on a
    /// random-effect-shaped system: a ridge root over `levels` indicator
    /// columns next to a dense smooth block.
    #[test]
    fn sparse_factor_edf_matches_dense_edf() {
        use faer::sparse::{SparseColMat, Triplet};
        use gam_linalg::sparse_exact::factorize_sparse_spd;

        let levels = 9usize;
        let smooth = 3usize;
        let p = levels + smooth;
        let n = 60usize;
        let mut x = Array2::<f64>::zeros((n, p));
        for i in 0..n {
            x[[i, i % levels]] = 1.0;
            let t = i as f64 / n as f64;
            x[[i, levels]] = t;
            x[[i, levels + 1]] = (3.0 * t).sin();
            x[[i, levels + 2]] = t * t - 0.3;
        }
        // Ridge root on the levels, second-difference-like root on the smooth.
        let r = levels + 2;
        let mut e = Array2::<f64>::zeros((r, p));
        for l in 0..levels {
            e[[l, l]] = 0.7 + 0.1 * l as f64;
        }
        e[[levels, levels]] = 1.3;
        e[[levels, levels + 1]] = -2.6;
        e[[levels, levels + 2]] = 1.3;
        e[[levels + 1, levels + 1]] = 0.9;
        e[[levels + 1, levels + 2]] = -0.9;
        let s = e.t().dot(&e);
        let h = x.t().dot(&x) + &s;

        let triplets: Vec<Triplet<usize, usize, f64>> = (0..p)
            .flat_map(|j| (0..=j).map(move |i| (i, j)))
            .filter(|&(i, j)| h[[i, j]] != 0.0)
            .map(|(i, j)| Triplet::new(i, j, h[[i, j]]))
            .collect();
        let h_sparse = SparseColMat::try_new_from_triplets(p, p, &triplets).unwrap();
        let factor = factorize_sparse_spd(&h_sparse).unwrap();

        let penalty = PirlsPenalty {
            gram: s,
            root: e.clone(),
        };
        let dense_edf = calculate_edf(&SymmetricMatrix::Dense(h), &penalty).unwrap();
        let sparse_edf = calculate_edf_from_sparse_factor(&factor, &penalty).unwrap();
        let tol = 1e-12 * p as f64;
        assert!(
            (sparse_edf - dense_edf).abs() <= tol,
            "sparse-factor EDF {sparse_edf} vs dense {dense_edf}"
        );

        let taka = factor.selected_inverse().unwrap();
        let trace_selected = taka.trace_root_gram(e.view(), 0);
        let sol = solve_sparse_spdmulti(&factor, &e.t().to_owned()).unwrap();
        let trace_solved: f64 = (0..r)
            .map(|k| (0..p).map(|i| sol[[i, k]] * e[[k, i]]).sum::<f64>())
            .sum();
        assert!(
            (trace_selected - trace_solved).abs() <= tol,
            "selected-inverse trace {trace_selected} vs solved {trace_solved}"
        );
        assert!(
            (p as f64 - trace_selected - dense_edf).abs() <= tol,
            "selected-inverse EDF {} vs dense {dense_edf}",
            p as f64 - trace_selected
        );
    }
}
