//! Penalized least-squares solver and Gaussian fast paths.
//!
//! Owns:
//! - `GaussianFixedCache` — `XᵀWX`/`XᵀW(y−offset)` cache for the
//!   Gaussian-Identity short-circuit that the REML outer loop reuses across
//!   smoothing-parameter candidates.
//! - `SparseXtwxPrecomputed` — the sparse-pattern-aligned twin of the above
//!   for designs that take the sparse-native PIRLS path.
//! - `solve_penalized_least_squares_implicit` — identity/Gaussian implicit
//!   PLS, dense and sparse-native paths.

use super::loop_driver::max_symmetric_asymmetry;
use super::{
    PirlsPenalty, PirlsWorkspace, SparseXtWxCache, StablePLSResult, WorkingReparamTransform,
    calculate_edf_from_sparse_factor, calculate_edfwithworkspace_from_factor,
    certify_sparse_penalized_hessian, solve_sparse_spd,
};
use super::{
    calculate_deviance_from_eta, computeworkingweight_derivatives_from_eta,
    pirls_data_log_kernel_from_eta,
};
use crate::estimate::EstimationError;
use faer::Side;
use faer::sparse::SparseColMat;
use gam_linalg::faer_ndarray::{
    FaerEigh, FaerLinalgError, FaerSymmetricFactor, array1_to_col_matmut,
};
use gam_linalg::matrix::{DesignMatrix, SymmetricMatrix};
use gam_linalg::utils::{StableSolver, array_is_finite, inf_norm};
use gam_problem::{Coefficients, GlmLikelihoodSpec, InverseLink};
use ndarray::{ArcArray1, Array1, Array2, ArrayView1, ShapeBuilder};
use std::sync::Arc;

/// Once-built, hyperparameter-invariant length-`n` row carrier for a
/// Gaussian-identity sufficient-statistic-only evaluation.
///
/// On the n-free κ skip path and fixed-design value-only ρ path (#2435), the
/// inner "solve" is a zero-iteration synthesis whose every
/// length-`n` array is a trial-INVARIANT placeholder — the row predictions are
/// not recomputed, so `η ≡ μ ≡ offset`, the working response `z ≡ y`, the
/// score/Hessian weights `w ≡ priorweights`, and the working-weight
/// derivatives are `computeworkingweight_derivatives_from_eta(offset)` — all
/// functions of the frozen `(offset, y, weights)` and the fixed link, never of
/// the trial ψ. Re-materialising them on every κ callback is the O(n)-per-call
/// regression #1868 tracks (~16·n element touches per trial).
///
/// Building them **once per surface** and sharing them by `ArcArray1` (a reference-counted
/// ndarray whose `.clone()` is O(1)) lets each trial's `PirlsResult` reuse the
/// same rows with zero per-callback row work, so the κ outer loop touches only
/// k×k objects per trial — the #1033 architectural invariant. The two cached
/// scalars (the P-IRLS data log-kernel at `μ=offset`,
/// `max_abs_eta = ‖offset‖∞`) are the only other length-`n` reductions the
/// synthesis performed per trial.
#[derive(Debug, Clone)]
pub struct GaussianFrozenRows {
    /// `η ≡ μ ≡ offset` (identity link, stale rows) — shared by the
    /// `final_offset`, `final_eta`, `finalmu`, and `solvemu` result fields.
    pub eta: ArcArray1<f64>,
    /// Working response `z ≡ y` — shared by `solveworking_response`.
    pub z: ArcArray1<f64>,
    /// Score/Hessian weights `w ≡ priorweights` — shared by `finalweights`
    /// and `solveweights`.
    pub weights: ArcArray1<f64>,
    /// `dμ/dη` at `η=offset`.
    pub solve_dmu_deta: ArcArray1<f64>,
    /// `d²μ/dη²` at `η=offset`.
    pub solve_d2mu_deta2: ArcArray1<f64>,
    /// `d³μ/dη³` at `η=offset`.
    pub solve_d3mu_deta3: ArcArray1<f64>,
    /// `dW_H/dη` at `η=offset`.
    pub solve_c_array: ArcArray1<f64>,
    /// `d²W_H/dη²` at `η=offset`.
    pub solve_d_array: ArcArray1<f64>,
    /// Trial-invariant zero-iteration P-IRLS data log-kernel. For a profiled
    /// Gaussian this is exactly negative one half of the raw weighted RSS, not
    /// a physical unit-dispersion likelihood.
    pub log_likelihood: f64,
    /// `‖offset‖∞` — the trial-invariant `max_abs_eta`.
    pub max_abs_eta: f64,
}

impl GaussianFrozenRows {
    /// Build the hyperparameter-invariant row carrier ONCE from the fit's frozen
    /// `(offset, y, weights)` and fixed link. This is the single O(n)
    /// materialization the sufficient-statistic lane is allowed to pay, amortized
    /// across every κ or value-only ρ trial; subsequent callbacks share these
    /// rows O(1) and touch zero length-`n` objects (#1868/#2435).
    ///
    /// The values are bit-identical to what the loop_driver stale-row synthesis
    /// used to re-materialise per trial: `η ≡ μ ≡ offset` (the tensor path is
    /// Gaussian-identity, so the row predictions are stale placeholders), the
    /// working-weight derivatives are `computeworkingweight_derivatives_from_eta`
    /// at `η=offset` (constant `(1,0,0,0,0)` for Gaussian-identity), and the two
    /// scalars are the zero-iteration P-IRLS data log-kernel and `‖offset‖∞`.
    pub(crate) fn build(
        offset: ArrayView1<'_, f64>,
        y: ArrayView1<'_, f64>,
        weights: ArrayView1<'_, f64>,
        likelihood: &GlmLikelihoodSpec,
        inverse_link: &InverseLink,
    ) -> Result<Self, EstimationError> {
        let eta_owned = offset.to_owned();
        let (solve_c_array, solve_d_array, solve_dmu_deta, solve_d2mu_deta2, solve_d3mu_deta3) =
            computeworkingweight_derivatives_from_eta(
                likelihood,
                inverse_link,
                y,
                &eta_owned,
                weights,
            )?;
        let deviance = calculate_deviance_from_eta(
            y.view(),
            &eta_owned,
            likelihood,
            inverse_link,
            weights.view(),
        )?;
        let log_likelihood = pirls_data_log_kernel_from_eta(
            y,
            &eta_owned,
            likelihood,
            inverse_link,
            weights,
            deviance,
        )?;
        let max_abs_eta = inf_norm(eta_owned.iter().copied());
        Ok(Self {
            eta: eta_owned.into_shared(),
            z: y.to_owned().into_shared(),
            weights: weights.to_owned().into_shared(),
            solve_dmu_deta: solve_dmu_deta.into_shared(),
            solve_d2mu_deta2: solve_d2mu_deta2.into_shared(),
            solve_d3mu_deta3: solve_d3mu_deta3.into_shared(),
            solve_c_array: solve_c_array.into_shared(),
            solve_d_array: solve_d_array.into_shared(),
            log_likelihood,
            max_abs_eta,
        })
    }
}

/// Reusable `XᵀWX` and `XᵀW(y − offset)` for Gaussian + Identity REML fits.
///
/// The Gaussian-identity P-IRLS short-circuit solves a single linear system
/// `(XᵀWX + Σ λ_k S_k + ρ·I) β = XᵀW(y − offset)`. The right-hand-side matrix
/// and vector are independent of the smoothing parameters `λ`, so when the
/// outer REML loop evaluates the same problem at many `(λ_1, …, λ_k)`
/// candidates we only need to assemble them **once** before the loop and
/// reuse them inside every inner PIRLS call.
///
/// Stored in *original* coordinates (no Qs rotation applied). When the
/// inner solver uses a `WorkingReparamTransform`, it conjugates / projects
/// these matrices on the fly — that step is O(p³) / O(p²), independent of N.
#[derive(Debug)]
pub struct GaussianFixedCache {
    /// `XᵀWX` in the original coefficient basis. Symmetric, p × p.
    pub xtwx_orig: Array2<f64>,
    /// `XᵀW(y − offset)` in the original basis. Length p.
    pub xtwy_orig: Array1<f64>,
    /// `(y − offset)ᵀW(y − offset)`.
    ///
    /// Together with `xtwx_orig` and `xtwy_orig`, this is the last scalar
    /// sufficient statistic needed to evaluate the Gaussian penalized RSS
    /// exactly at any λ without re-streaming the rows.
    pub centered_weighted_y_sq: f64,
    /// When true, the caller is deliberately serving a design-moving trial from
    /// sufficient statistics and the `DesignMatrix` rows on the current REML
    /// surface may be a stale reference surface. Consumers must not apply those
    /// rows for fitted values, RSS, or likelihood summaries.
    pub row_prediction_is_stale: bool,
    /// `XᵀWX` precomputed for the sparse path, aligned with the symbolic
    /// pattern of `SparseXtWxCache::new(x)` on the original sparse design.
    /// `None` when the design has no sparse form (e.g. dense-only fits).
    ///
    /// The sparse REML path rebuilds `H = XᵀWX + Sλ + δI` per outer
    /// evaluation. For Gaussian-Identity the weights never change, so the
    /// `XᵀWX` contribution is invariant across the outer loop and can be
    /// scattered from this cached values vector instead of re-doing the
    /// O(nnz²/n) SpGEMM each call.
    pub xtwx_sparse_orig: Option<Arc<SparseXtwxPrecomputed>>,
    /// #1868 / #1033: the once-built ψ-invariant frozen row bundle for the
    /// n-free κ-trial skip path. Present exactly when `row_prediction_is_stale`
    /// is `true` and the producer (`gaussian_fixed_cache_at` via
    /// `install_psi_gram_statistics`) attached it. When present the Gaussian
    /// zero-iteration inner synthesis shares these length-`n` placeholders O(1)
    /// instead of re-materialising `offset`/`y`/`weights` and the working-weight
    /// derivatives per trial. `None` on the exact (non-stale) path, where the
    /// rows are freshly realised from the design.
    pub frozen_rows: Option<Arc<GaussianFrozenRows>>,
}

/// Precomputed numerical values of `XᵀWX` aligned with the symbolic pattern
/// that `SparseXtWxCache::new(x)` produces on its first call. Two such caches
/// built from the same sparse `x` produce byte-identical symbolic patterns
/// (faer's `sparse_sparse_matmul_symbolic` is deterministic), so the cached
/// values can be installed back into a fresh `SparseXtWxCache` for the same
/// `x` without rerunning the SpGEMM.
///
/// We snapshot the symbolic pattern (`col_ptr` / `row_idx`) alongside the
/// values so the consumer can verify pattern equivalence and fall through to
/// the per-call recomputation if anything diverges (e.g. an `x` with a
/// different symbolic shape sneaks in).
#[derive(Debug, Clone)]
pub struct SparseXtwxPrecomputed {
    pub xtwx_symbolic_col_ptr: Vec<usize>,
    pub xtwx_symbolic_row_idx: Vec<usize>,
    pub xtwxvalues: Vec<f64>,
}

impl SparseXtwxPrecomputed {
    /// Build the precomputed `XᵀWX` value layout for `x` at the given
    /// `weights`. The output reuses the same construction path the inner
    /// PIRLS workspace uses, so it lands in exactly the symbolic pattern
    /// the consumer expects.
    pub fn build(
        x: &SparseColMat<usize, f64>,
        weights: &Array1<f64>,
    ) -> Result<Self, EstimationError> {
        let mut cache = SparseXtWxCache::new(x)?;
        cache.compute_numeric(x, weights)?;
        Ok(Self {
            xtwx_symbolic_col_ptr: cache.xtwx_symbolic.col_ptr().to_vec(),
            xtwx_symbolic_row_idx: cache.xtwx_symbolic.row_idx().to_vec(),
            xtwxvalues: cache.xtwxvalues,
        })
    }
}

/// Identity-link solver that operates in original or QS-transformed coordinates
/// without materializing X·Qs.  When the design is sparse and `qs` is `None`
/// (sparse-native path), uses sparse Cholesky for O(nnz^{1.5}) cost instead
/// of the O(p³) dense Cholesky.
pub(super) fn solve_penalized_least_squares_implicit(
    x_original: &DesignMatrix,
    transform: Option<&WorkingReparamTransform>,
    z: ArrayView1<f64>,
    weights: ArrayView1<f64>,
    offset: ArrayView1<f64>,
    penalty: &PirlsPenalty,
    workspace: &mut PirlsWorkspace,
    gaussian_fixed_cache: Option<&GaussianFixedCache>,
) -> Result<(StablePLSResult, usize), EstimationError> {
    let p_dim = penalty.dim();

    // ── Sparse-native fast path ──────────────────────────────────────────
    // When design is sparse and we are in original coordinates (qs = None),
    // assemble the penalized Hessian in sparse format and solve with sparse
    // Cholesky.  This avoids O(p²) dense X'WX and O(p³) dense factorization.
    //
    // A cache whose rows are a stale reference (a design-moving ψ tensor) and
    // that carries no sparse `XᵀWX` is served by the dense branch from its
    // coefficient-space Gram: assembling from those rows would evaluate the
    // wrong ψ.
    let rows_stale_without_sparse_gram = gaussian_fixed_cache
        .is_some_and(|c| c.row_prediction_is_stale && c.xtwx_sparse_orig.is_none());
    if transform.is_none()
        && !rows_stale_without_sparse_gram
        && let Some(x_sparse) = x_original.as_sparse()
    {
        let PirlsPenalty::Dense { s_transformed, .. } = penalty;
        let weights_owned = weights.to_owned();

        // Gaussian-Identity fast path: the inner sparse `XᵀWX` is invariant
        // across the outer REML loop because the IRLS weights are constant
        // (W = priorweights). The cached values land in the inner workspace
        // and bypass the per-eval SpGEMM.
        let precomputed_xtwx =
            gaussian_fixed_cache.and_then(|c| c.xtwx_sparse_orig.as_ref().map(|arc| arc.as_ref()));

        // 1. Sparse penalized Hessian: H = X'diag(w)X + S_λ, with no
        //    stabilization ridge (#2901 V22). The Cholesky factor is reused from
        //    the SPD check so we avoid factorizing the same matrix twice.
        let (h_sparse, factor) =
            certify_sparse_penalized_hessian(workspace.assemble_sparse_penalized_hessian(
                x_sparse,
                &weights_owned,
                s_transformed,
                precomputed_xtwx,
            )?)?;

        // 2. RHS = X'W(z - offset). The Gaussian cache already holds
        //    `XᵀW(y − offset)`, so a cached solve never walks the rows.
        let rhs = if let Some(cache) = gaussian_fixed_cache {
            cache.xtwy_orig.clone()
        } else {
            let mut wz = z.to_owned();
            wz -= &offset;
            wz *= &weights_owned;
            x_original.transpose_vector_multiply(&wz)
        };

        // 3. Sparse Cholesky solve (factor reused from step 1)
        let gram = &workspace
            .sparse_penalized_system_cache
            .as_ref()
            .expect("the assembly in step 1 installed the cache")
            .xtwx_cache;
        let betavec = refined_solution(
            &rhs,
            penalty,
            |beta| gram.apply(beta),
            |rhs| Ok(solve_sparse_spd(&factor, &rhs)?),
        )?;

        // 4. EDF — reuse the sparse Cholesky factor from step 1 to avoid a
        // second O(nnz·…) factorization of the identical penalized Hessian.
        let h_sym = SymmetricMatrix::Sparse(h_sparse);
        let edf = calculate_edf_from_sparse_factor(&factor, penalty)?;

        return Ok((
            StablePLSResult {
                beta: Coefficients::new(betavec),
                penalized_hessian: h_sym,
                edf,
            },
            p_dim,
        ));
    }

    // ── Dense / QS-rotated path ──────────────────────────────────────────

    // 1. Prepare the row-weighted response only when no exact Gaussian
    // sufficient statistics were supplied. A cached solve consumes XᵀWX and
    // XᵀW(y-offset) directly, so materializing W(z-offset) would be an unused
    // O(n) allocation and traversal on every rho candidate (#2435).
    if gaussian_fixed_cache.is_none() {
        if workspace.wz.len() != z.len() {
            workspace.wz = Array1::zeros(z.len());
        }
        workspace.wz.assign(&z);
        workspace.wz -= &offset;
        workspace.wz *= &weights;
    }

    // 2. Form X'WX: compute in original coordinates, then rotate by Qs.
    //
    // Gaussian + Identity REML reuses a precomputed `XᵀWX` (the weights and
    // design never change across the outer loop in that family), so when the
    // caller supplied a `GaussianFixedCache` we skip the O(N·p²) dense
    // assembly here and adopt the cached matrix as-is.
    let xtwx_orig = if let Some(cache) = gaussian_fixed_cache {
        // Cache hit: weights and design are invariant for Gaussian-Identity
        // across the outer REML loop, so adopt the precomputed XᵀWX directly
        // and avoid the O(N·p²) dense assembly entirely.
        let p = x_original.ncols();
        if cache.xtwx_orig.nrows() != p || cache.xtwx_orig.ncols() != p {
            return Err(EstimationError::InvalidInput(format!(
                "GaussianFixedCache XᵀWX shape {}×{} does not match design p={}",
                cache.xtwx_orig.nrows(),
                cache.xtwx_orig.ncols(),
                p,
            )));
        }
        cache.xtwx_orig.clone()
    } else {
        let weights_owned = weights.to_owned();
        match x_original {
            // Only materialized dense designs can use the shared dense assembly path.
            // Lazy operator-backed dense designs route to diag_xtw_x like sparse.
            DesignMatrix::Dense(x_dense) if x_dense.is_materialized_dense() => {
                let p = x_dense.ncols();
                let x_dense = x_dense.to_dense_arc();
                if workspace.hessian_buf.nrows() != p || workspace.hessian_buf.ncols() != p {
                    workspace.hessian_buf = Array2::zeros((p, p).f());
                } else {
                    workspace.hessian_buf.fill(0.0);
                }
                PirlsWorkspace::add_dense_xtwx_signed(
                    &weights_owned,
                    x_dense.as_ref(),
                    &mut workspace.hessian_buf,
                );
                std::mem::take(&mut workspace.hessian_buf)
            }
            _ => {
                // Operator-form fallback: sparse designs and lazy operator-backed
                // dense designs cannot be densified, so route through the signed
                // XᵀWX operator.
                gam_linalg::matrix::xt_diag_x_signed(
                    x_original,
                    gam_linalg::matrix::FiniteSignedWeightsView::try_from_array(&weights_owned)
                        .map_err(EstimationError::InvalidInput)?,
                )
                .map(|h| h.to_dense())
                .map_err(EstimationError::InvalidInput)?
            }
        }
    };
    let xtwx_orig_asym = max_symmetric_asymmetry(&xtwx_orig);
    let xtwx_transformed = if let Some(transform) = transform {
        transform.conjugate_matrix(&xtwx_orig)
    } else {
        xtwx_orig
    };
    let mut penalized_hessian = xtwx_transformed.clone();
    penalty.add_to_hessian(&mut penalized_hessian);

    // 3. Form X'Wz: compute in original coordinates, then rotate.
    //    With the Gaussian-Identity cache `z = y` and `wz = W·(y − offset)`
    //    is identical across outer iterations, so reuse the precomputed
    //    `XᵀW(y − offset)` directly.
    let xtwy_orig = if let Some(cache) = gaussian_fixed_cache {
        assert_eq!(
            cache.xtwy_orig.len(),
            x_original.ncols(),
            "GaussianFixedCache XᵀW(y−offset) length must match design p"
        );
        cache.xtwy_orig.clone()
    } else {
        x_original.transpose_vector_multiply(&workspace.wz)
    };
    if workspace.vec_buf_p.len() != p_dim {
        workspace.vec_buf_p = Array1::zeros(p_dim);
    }
    if let Some(transform) = transform {
        workspace
            .vec_buf_p
            .assign(&transform.apply_transpose(&xtwy_orig));
    } else {
        workspace.vec_buf_p.assign(&xtwy_orig);
    }

    {
        // The penalized Hessian is assembled from symmetric pieces (XᵀWX and
        // the penalty), so any asymmetry is pure floating-point accumulation
        // error; anything above that accumulation's band signals a genuine
        // assembly bug. The band is `n` row products and `p²` penalty and
        // conjugation products at the matrix's own scale, the objective band's
        // accounting, not an absolute `1e-8` that a large-scale Hessian exceeds
        // on arithmetic alone (#2469).
        let asymmetry_band = gam_linalg::roundoff::accumulation_growth(
            x_original.nrows() + p_dim * p_dim,
        ) * penalized_hessian
            .iter()
            .fold(0.0_f64, |largest, value| largest.max(value.abs()));
        let xtwx_asym = max_symmetric_asymmetry(&xtwx_transformed);
        let penalty_asym = match penalty {
            PirlsPenalty::Dense { s_transformed, .. } => max_symmetric_asymmetry(s_transformed),
        };
        let total_asym = max_symmetric_asymmetry(&penalized_hessian);
        assert!(
            total_asym <= asymmetry_band,
            "implicit PLS penalized Hessian asymmetry too large: total={total_asym:.3e}, xtwx_orig={xtwx_orig_asym:.3e}, xtwx={xtwx_asym:.3e}, penalty={penalty_asym:.3e}, band={asymmetry_band:.3e}",
        );
    }

    // 4. No stabilization ridge (#2901 V22, SPEC rules 5 and 23). H is exactly
    // `XᵀWX + S_λ`: no δI is added, no `δ·μ` enters the RHS, and the returned
    // matrix is the one the outer criterion reads. A strict Cholesky certifies a
    // positive-definite H. When it refuses, H is solved on its numerically
    // identified subspace by `minimum_norm_pls_solve`.
    let (betavec, edf) = match StableSolver::new().factorize(&penalized_hessian) {
        Ok(factor @ FaerSymmetricFactor::Llt(_)) => {
            // 5. Solve
            let betavec = refined_solution(
                &workspace.vec_buf_p,
                penalty,
                |beta| xtwx_transformed.dot(beta),
                |mut rhs| {
                    let mut rhsview = array1_to_col_matmut(&mut rhs);
                    factor.solve_in_place(rhsview.as_mut());
                    Ok(rhs)
                },
            )?;
            if !array_is_finite(&betavec) {
                return Err(EstimationError::LinearSystemSolveFailed(
                    FaerLinalgError::FactorizationFailed {
                        context: "PIRLS implicit PLS non-finite solve",
                    },
                ));
            }

            // 6. EDF — reuse the factor already produced in step 5 to avoid a
            // second O(p³) factorization of the identical Hessian.
            let edf = calculate_edfwithworkspace_from_factor(&factor, penalty, workspace)?;
            (betavec, edf)
        }
        _ => minimum_norm_pls_solve(&penalized_hessian, &workspace.vec_buf_p, penalty)?,
    };

    Ok((
        StablePLSResult {
            beta: Coefficients::new(betavec),
            penalized_hessian: SymmetricMatrix::Dense(penalized_hessian),
            edf,
        },
        p_dim,
    ))
}

/// Solves `(XᵀWX + S_λ)·β = rhs` with a factorization of the assembled matrix, and refines the
/// solution in that factorization.
///
/// The assembled matrix is rounded at the size of its largest entry, so a large smoothing
/// parameter costs it digits of `XᵀWX`. The solution then keeps a residual `r`, and its penalized
/// deviance lies `rᵀH⁻¹r` above the minimum. The residual is therefore formed from the two parts
/// by themselves, the penalty through its root.
///
/// A step is taken while that excess is above the rounding of `rhsᵀβ`, the share of the penalized
/// deviance the coefficients explain, and as long as each step at least halves it. Where one solve
/// is enough, its solution is returned unchanged.
fn refined_solution(
    rhs: &Array1<f64>,
    penalty: &PirlsPenalty,
    gram_times: impl Fn(&Array1<f64>) -> Array1<f64>,
    solve: impl Fn(Array1<f64>) -> Result<Array1<f64>, EstimationError>,
) -> Result<Array1<f64>, EstimationError> {
    let next_step = |beta: &Array1<f64>| {
        let residual = rhs - &gram_times(beta) - &penalty.apply(beta);
        let step = solve(residual.clone())?;
        let excess = residual.dot(&step);
        Ok::<_, EstimationError>((step, excess))
    };
    let mut beta = solve(rhs.clone())?;
    let (mut step, mut excess) = next_step(&beta)?;
    while excess > f64::EPSILON * rhs.dot(&beta).abs() {
        let refined = &beta + &step;
        let (following, left) = next_step(&refined)?;
        if !(left < 0.5 * excess) {
            break;
        }
        (beta, step, excess) = (refined, following, left);
    }
    Ok(beta)
}

/// Minimum-norm penalized least squares on the numerically identified subspace
/// of `H = XᵀWX + S_λ`, for an H that a strict Cholesky refused (#2901 V22).
///
/// With `H = V Λ Vᵀ` and the rounding band `τ = p·ε·‖H‖₂`, the identified
/// directions are those with `λ_i > τ`:
///
///   β   = Σ_{λ_i > τ} v_i (v_iᵀ r) / λ_i,
///   EDF = tr(H⁺ XᵀWX) = rank − tr(H⁺ S_λ) = rank − Σ_{λ_i > τ} v_iᵀ S_λ v_i / λ_i.
///
/// No ridge is added and no eigenvalue is floored. An eigenvalue below `−τ` is
/// material indefiniteness, which `XᵀWX + S_λ` with non-negative weights cannot
/// have, so it is refused.
fn minimum_norm_pls_solve(
    penalized_hessian: &Array2<f64>,
    rhs: &Array1<f64>,
    penalty: &PirlsPenalty,
) -> Result<(Array1<f64>, f64), EstimationError> {
    let p = penalized_hessian.nrows();
    let (eigenvalues, eigenvectors) = penalized_hessian
        .eigh(Side::Lower)
        .map_err(EstimationError::LinearSystemSolveFailed)?;
    let spectral_radius = eigenvalues
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    let rounding_band = f64::EPSILON * p as f64 * spectral_radius;
    let min_eigenvalue = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    if !(min_eigenvalue >= -rounding_band) {
        return Err(EstimationError::HessianNotPositiveDefinite { min_eigenvalue });
    }
    let mut beta = Array1::<f64>::zeros(p);
    let mut rank = 0usize;
    let mut penalty_trace = 0.0;
    for (k, &lambda) in eigenvalues.iter().enumerate() {
        if lambda <= rounding_band {
            continue;
        }
        rank += 1;
        let v = eigenvectors.column(k);
        beta.scaled_add(v.dot(rhs) / lambda, &v);
        let penalty_energy = match penalty {
            PirlsPenalty::Dense { e_transformed, .. } => {
                let root_v = e_transformed.dot(&v);
                root_v.dot(&root_v)
            }
        };
        penalty_trace += penalty_energy / lambda;
    }
    if !array_is_finite(&beta) || !penalty_trace.is_finite() {
        return Err(EstimationError::LinearSystemSolveFailed(
            FaerLinalgError::FactorizationFailed {
                context: "PIRLS implicit PLS minimum-norm solve",
            },
        ));
    }
    let edf = (rank as f64 - penalty_trace).clamp(0.0, rank as f64);
    Ok((beta, edf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// At `λ = e³⁶` only the straight line is left that second differences do not see, and two
    /// sums give that line. A single solve of the assembled system misses it by about 1e-2 in the
    /// penalized deviance.
    #[test]
    fn a_heavily_penalized_solve_returns_the_line_the_penalty_leaves_free() {
        let (n, p) = (20_000, 10);
        let y = Array1::from_shape_fn(n, |i| i as f64 / n as f64 + (0.7 * i as f64).sin());
        let mut x = Array2::<f64>::zeros((n, p));
        let mut triplets = Vec::new();
        for row in 0..n {
            let t = (row as f64 + 0.5) / n as f64 * (p - 1) as f64;
            let knot = (t as usize).min(p - 2);
            let right = t - knot as f64;
            for (col, value) in [(knot, 1.0 - right), (knot + 1, right)] {
                x[[row, col]] = value;
                triplets.push(faer::sparse::Triplet::new(row, col, value));
            }
        }
        let root = 18.0_f64.exp();
        let e_transformed = Array2::from_shape_fn((p - 2, p), |(row, col)| match col.wrapping_sub(row) {
            0 | 2 => root,
            1 => -2.0 * root,
            _ => 0.0,
        });
        let penalty = PirlsPenalty::Dense {
            s_transformed: e_transformed.t().dot(&e_transformed),
            e_transformed,
        };
        let lines = Array2::from_shape_fn((p, 2), |(j, k)| (j as f64).powi(k as i32));
        let seen = x.dot(&lines);
        let (gram, target) = (seen.t().dot(&seen), seen.t().dot(&y));
        let level = gram[[1, 1]] * target[0] - gram[[0, 1]] * target[1];
        let slope = gram[[0, 0]] * target[1] - gram[[0, 1]] * target[0];
        let determinant = gram[[0, 0]] * gram[[1, 1]] - gram[[0, 1]] * gram[[0, 1]];
        let free = lines.dot(&array![level / determinant, slope / determinant]);

        let sparse = SparseColMat::try_new_from_triplets(n, p, &triplets).expect("sparse design");
        let dense = gam_linalg::matrix::DenseDesignMatrix::from(x.clone());
        for design in [DesignMatrix::Dense(dense), DesignMatrix::from(sparse)] {
            let (fit, _) = solve_penalized_least_squares_implicit(
                &design,
                None,
                y.view(),
                Array1::ones(n).view(),
                Array1::zeros(n).view(),
                &penalty,
                &mut PirlsWorkspace::new(n, p),
                None,
            )
            .expect("the penalized solve");
            let miss = x.dot(&(fit.beta.as_ref() - &free));
            let excess = miss.dot(&miss);
            assert!(
                excess < 1e-9,
                "sparse design: {}, penalized deviance {excess:.3e} above its minimum",
                design.as_sparse().is_some()
            );
        }
    }
}
