//! Penalized least-squares solver and Gaussian fast paths.
//!
//! Owns:
//! - `GaussianFixedCache` — `XᵀWX`/`XᵀW(y−offset)` and the root of the rows for
//!   the Gaussian-Identity short-circuit that the REML outer loop reuses across
//!   smoothing-parameter candidates.
//! - `solve_penalized_least_squares_implicit` — identity/Gaussian implicit
//!   PLS, dense and sparse-native paths.

use super::loop_driver::max_symmetric_asymmetry;
use super::{
    PirlsPenalty, StablePLSResult, WorkingReparamTransform,
    calculate_edf_from_sparse_factor,
    certify_sparse_penalized_hessian, solve_sparse_spd, sparse_penalized_hessian,
};
use super::{
    calculate_deviance_from_eta, computeworkingweight_derivatives_from_eta,
    pirls_data_log_kernel_from_eta,
};
use crate::estimate::EstimationError;
use faer::sparse::SparseColMat;
use gam_linalg::faer_ndarray::shortest_least_squares;
use gam_linalg::matrix::{DesignMatrix, SymmetricMatrix};
use gam_linalg::sparse_exact::dense_to_sparse_symmetric_upper;
use gam_linalg::utils::inf_norm;
use gam_problem::{Coefficients, GlmLikelihoodSpec, InverseLink};
use ndarray::{ArcArray1, Array1, Array2, ArrayView1, Axis, s};
use std::sync::{Arc, OnceLock};

/// Once-built, hyperparameter-invariant length-`n` row carrier for a
/// Gaussian-identity sufficient-statistic-only evaluation.
///
/// On the fixed-design criterion-only ρ path (#2435) the inner "solve" is a
/// zero-iteration synthesis whose length-`n` arrays are placeholders: the row
/// predictions are not recomputed, so `η ≡ μ ≡ offset`, the working response
/// `z ≡ y`, the score/Hessian weights `w ≡ priorweights`, and the
/// working-weight derivatives are those at `η = offset`. All are functions of
/// `(offset, y, weights)` and the fixed link, never of ρ.
///
/// Building them once per surface and sharing them by `ArcArray1` (O(1) clone)
/// lets each trial's `PirlsResult` carry them with no per-trial row work. The
/// two scalars (the data log-kernel at `μ = offset` and `‖offset‖∞`) are the
/// only other length-`n` reductions the synthesis needs.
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
    /// Build the row carrier once from the fit's `(offset, y, weights)` and fixed
    /// link; every criterion-only ρ trial then shares it.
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
    /// A fit whose residual was summed over the rows.
    pub reference: GaussianReferenceFit,
    /// The upper triangle of `XᵀWX` for the sparse path, or `None` when the design
    /// is not stored sparse.
    pub xtwx_sparse_orig: Option<Arc<SparseColMat<usize, f64>>>,
    /// The root of the rows, formed by the first dense solve.
    row_root: OnceLock<GaussianRowRoot>,
}

/// `√W·[X  y − offset] = Q·[R q; 0 ρ]` with orthonormal columns in `Q`: all that a penalized
/// Gaussian fit needs of the rows, at their own rounding and not at that of `XᵀWX`.
#[derive(Debug)]
pub(crate) struct GaussianRowRoot {
    /// `R`.
    root: Array2<f64>,
    /// `q`.
    response: Array1<f64>,
    /// `ρ²`, the weighted sum of squares that no coefficients reach.
    unreachable: f64,
}

impl GaussianRowRoot {
    fn new(
        design: &DesignMatrix,
        weights: ArrayView1<'_, f64>,
        response: ArrayView1<'_, f64>,
    ) -> Result<Self, EstimationError> {
        let (factor, _) = crate::estimate::reml::laml_logdet::weighted_row_root(
            design,
            weights,
            Some(response),
            gam_runtime::resource::MemoryGovernor::global(),
        )
        .map_err(EstimationError::InvalidInput)?;
        let p = design.ncols();
        let kept = factor.nrows().min(p);
        Ok(Self {
            root: factor.slice(s![..kept, ..p]).to_owned(),
            response: factor.slice(s![..kept, p]).to_owned(),
            unreachable: factor.slice(s![kept.., p]).iter().map(|v| v * v).sum(),
        })
    }

    /// `XᵀW(Xβ + offset − y)` and the weighted residual sum of squares at `beta`.
    fn score_and_weighted_rss(&self, beta: &Array1<f64>) -> (Array1<f64>, f64) {
        let miss = self.root.dot(beta) - &self.response;
        (self.root.t().dot(&miss), self.unreachable + miss.dot(&miss))
    }
}

/// A coefficient vector near every penalized fit, with its residual `r = y − offset − Xβ`.
#[derive(Debug)]
pub struct GaussianReferenceFit {
    pub beta: Array1<f64>,
    /// `XᵀWr`.
    pub score: Array1<f64>,
    /// `rᵀWr`.
    pub weighted_rss: f64,
}

impl GaussianFixedCache {
    /// The products of one design, weights and response.
    pub fn new(
        xtwx_orig: Array2<f64>,
        xtwy_orig: Array1<f64>,
        reference: GaussianReferenceFit,
        xtwx_sparse_orig: Option<Arc<SparseColMat<usize, f64>>>,
    ) -> Self {
        Self { xtwx_orig, xtwy_orig, reference, xtwx_sparse_orig, row_root: OnceLock::new() }
    }

    /// `XᵀWXβ − XᵀW(y − offset)` and the weighted residual sum of squares at `beta`, in the
    /// original basis and without the rows.
    ///
    /// After a dense solve both come from the root it used. A sparse solve forms no root, and
    /// there both are taken as differences to the reference fit. Taken from `(y − offset)ᵀW(y − offset)`,
    /// the residual sum would lose the digits by which that is larger.
    pub fn score_and_weighted_rss(&self, beta: &Array1<f64>) -> (Array1<f64>, f64) {
        if let Some(rows) = self.row_root.get() {
            return rows.score_and_weighted_rss(beta);
        }
        let start = &self.reference;
        let step = beta - &start.beta;
        let mut score = self.xtwx_orig.dot(&step);
        score -= &start.score;
        let rss = start.weighted_rss - step.dot(&start.score) + step.dot(&score);
        (score, rss.max(0.0))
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
    gaussian_fixed_cache: Option<&GaussianFixedCache>,
) -> Result<StablePLSResult, EstimationError> {
    let p_dim = penalty.dim();
    // `XᵀW(z − offset)` in original coordinates. The Gaussian cache holds it for
    // `z = y`, so a cached solve never walks the rows (#2435).
    let weighted_response = || match gaussian_fixed_cache {
        Some(cache) => cache.xtwy_orig.clone(),
        None => x_original.transpose_vector_multiply(&((&z - &offset) * &weights)),
    };
    // `XᵀWX·v` in original coordinates, without the penalty that rounds the assembled matrix.
    let gram_times = |v: &Array1<f64>| match gaussian_fixed_cache {
        Some(cache) => cache.xtwx_orig.dot(v),
        None => {
            let weighted_fit = x_original.matrixvectormultiply(v) * &weights;
            x_original.transpose_vector_multiply(&weighted_fit)
        }
    };

    // ── Sparse-native fast path ──────────────────────────────────────────
    // When design is sparse and we are in original coordinates (qs = None),
    // assemble the penalized Hessian in sparse format and solve with sparse
    // Cholesky.  This avoids O(p²) dense X'WX and O(p³) dense factorization.
    if transform.is_none()
        && let Some(x_sparse) = x_original.as_sparse()
    {
        // 1. H = X'diag(w)X + S_λ, with no stabilization ridge (#2901 V22). The
        //    product is the cached one for a Gaussian-identity fit, whose weights
        //    never move, and the factor of the SPD check serves the solve.
        let (h_sparse, factor) = certify_sparse_penalized_hessian(sparse_penalized_hessian(
            x_sparse,
            &weights.to_owned(),
            &dense_to_sparse_symmetric_upper(&penalty.gram),
            gaussian_fixed_cache.and_then(|cache| cache.xtwx_sparse_orig.as_deref()),
        )?)?;

        // 2. Sparse Cholesky solve (factor reused from step 1)
        let betavec = refined_solution(&weighted_response(), penalty, gram_times, |rhs| {
            Ok(solve_sparse_spd(&factor, rhs)?)
        })?;

        // 3. EDF — reuse the sparse Cholesky factor from step 1 to avoid a
        // second O(nnz·…) factorization of the identical penalized Hessian.
        let edf = calculate_edf_from_sparse_factor(&factor, penalty)?;

        return Ok(StablePLSResult {
            beta: Coefficients::new(betavec),
            penalized_hessian: SymmetricMatrix::Sparse(h_sparse),
            edf,
        });
    }

    // ── Dense / QS-rotated path ──────────────────────────────────────────

    // 1. H = X'WX + S_λ, the matrix the outer criterion reads: compute X'WX in original
    //    coordinates, then rotate by Qs. No stabilization ridge (#2901 V22, SPEC rules 5 and 23).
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
        super::gam_working_model::GamWorkingModel::compute_xtwx_blas(x_original, &weights.to_owned())?
    };
    let mut penalized_hessian = match transform {
        Some(transform) => transform.conjugate_matrix(&xtwx_orig),
        None => xtwx_orig,
    };
    penalty.add_to_hessian(&mut penalized_hessian);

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
        let total_asym = max_symmetric_asymmetry(&penalized_hessian);
        assert!(
            total_asym <= asymmetry_band,
            "implicit PLS penalized Hessian asymmetry too large: {total_asym:.3e}, band={asymmetry_band:.3e}",
        );
    }

    // 2. The coefficients are not solved from `H`, which is rounded at its largest entry: a length
    //    scale beyond the data's range leaves the design directions whose curvature is below that
    //    rounding, and the fit then keeps or loses them by chance. They minimize
    //    `‖[R·Qs; E]·β − [q; 0]‖` instead, with the root `R` of the rows and `E` of the penalty.
    //    The degrees of freedom are the share of the rows in what the columns span.
    let from_the_rows =
        || GaussianRowRoot::new(x_original, weights, (&z - &offset).view());
    let fresh;
    let rows = match gaussian_fixed_cache {
        Some(cache) => match cache.row_root.get() {
            Some(rows) => rows,
            None => {
                let rows = from_the_rows()?;
                cache.row_root.get_or_init(|| rows)
            }
        },
        None => {
            fresh = from_the_rows()?;
            &fresh
        }
    };
    let seen = rows.root.nrows();
    let mut stacked = Array2::<f64>::zeros((seen + penalty.root.nrows(), p_dim));
    match transform {
        Some(transform) => stacked
            .slice_mut(s![..seen, ..])
            .assign(&gam_linalg::faer_ndarray::fast_ab(&rows.root, transform.0.as_ref())),
        None => stacked.slice_mut(s![..seen, ..]).assign(&rows.root),
    }
    stacked.slice_mut(s![seen.., ..]).assign(&penalty.root);
    let mut target = Array1::<f64>::zeros(stacked.nrows());
    target.slice_mut(s![..seen]).assign(&rows.response);
    // A column is measured by what it has in the rows, before the rotation cancels any of it: what
    // is left of a column that the rows don't see is then no direction of its own. A column that no
    // row touches is measured by its penalty.
    let length = |column: ArrayView1<'_, f64>| column.dot(&column).sqrt();
    let in_rows = rows.root.map_axis(Axis(0), length);
    let mut size = transform.map_or(in_rows.clone(), |turn| turn.column_norms(&in_rows));
    for (size, column) in size.iter_mut().zip(penalty.root.columns()) {
        if *size == 0.0 {
            *size = Some(length(column)).filter(|&own| own > 0.0).unwrap_or(1.0);
        }
    }
    let fit = shortest_least_squares(&stacked, &target, &size)
        .map_err(EstimationError::LinearSystemSolveFailed)?;
    let edf = fit.range.slice(s![..seen, ..]).iter().map(|v| v * v).sum();

    Ok(StablePLSResult {
        beta: Coefficients::new(fit.solution),
        penalized_hessian: SymmetricMatrix::Dense(penalized_hessian),
        edf,
    })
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
    solve: impl Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
) -> Result<Array1<f64>, EstimationError> {
    let next_step = |beta: &Array1<f64>| {
        let residual = rhs - &gram_times(beta) - &penalty.apply(beta);
        let step = solve(&residual)?;
        let excess = residual.dot(&step);
        Ok::<_, EstimationError>((step, excess))
    };
    let mut beta = solve(rhs)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// The design `Q·D·Vᵀ` has singular values down to `1e-9`, whose squares lie below the
    /// rounding of `XᵀX`, and the response lies along the weakest of them too. For the penalty
    /// `μ²‖β‖²` the smallest penalized deviance is known in closed form,
    /// `ρ² + Σ c_j² μ²/(d_j² + μ²)`.
    #[test]
    fn a_direction_below_the_rounding_of_the_gram_stays_in_the_fit() {
        let (n, p) = (400, 10);
        let waves = Array2::from_shape_fn((n, p + 1), |(row, col)| {
            let angle = std::f64::consts::PI * (row as f64 + 0.5) / n as f64;
            let height = if col == 0 { 1.0 } else { 2.0 };
            (height / n as f64).sqrt() * (angle * col as f64).cos()
        });
        let reach = Array1::from_shape_fn(p, |j| 10f64.powi(-(j as i32)));
        let turn = Array2::from_shape_fn((p, p), |(i, j)| {
            f64::from(u8::from(i == j)) - 2.0 / p as f64
        });
        let x = (&waves.slice(s![.., ..p]) * &reach).dot(&turn);
        let y = waves.sum_axis(Axis(1));
        let design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x.clone()));
        let (weights, offset) = (Array1::ones(n), Array1::zeros(n));
        for strength in [1e-9_f64, 3e-9, 1e-8] {
            let root = Array2::<f64>::eye(p) * strength;
            let penalty = PirlsPenalty { gram: root.t().dot(&root), root };
            let fit = solve_penalized_least_squares_implicit(
                &design,
                None,
                y.view(),
                weights.view(),
                offset.view(),
                &penalty,
                None,
            )
            .expect("the penalized solve");
            let beta = fit.beta.as_ref();
            let left = &y - &x.dot(beta);
            let found = left.dot(&left) + penalty.quadratic(beta);
            let kept = |d: f64| d * d / (d * d + strength * strength);
            let least = 1.0 + reach.iter().map(|&d| 1.0 - kept(d)).sum::<f64>();
            assert!((found / least - 1.0).abs() < 1e-5, "{found} for {least} at {strength}");
            let edf: f64 = reach.iter().map(|&d| kept(d)).sum();
            assert!((fit.edf - edf).abs() < 1e-5, "edf {} for {edf} at {strength}", fit.edf);

            let rows = GaussianRowRoot::new(&design, weights.view(), y.view()).expect("a root");
            let (score, rss) = rows.score_and_weighted_rss(beta);
            assert!((rss / left.dot(&left) - 1.0).abs() < 1e-6, "{rss} for {}", left.dot(&left));
            let score_gap = &score + &x.t().dot(&left);
            assert!(score_gap.iter().all(|gap| gap.abs() < 1e-6), "{score_gap}");
        }
    }

    /// A penalty of 9e16 on one column puts the rounding band of the assembled matrix at 120, above
    /// the 50 that the data give each wave. Two equal columns make the matrix singular, so the
    /// waves are kept or lost by the rank decision.
    #[test]
    fn a_strong_penalty_beside_two_equal_columns_leaves_the_other_columns_alone() {
        let (n, p) = (100, 6);
        let x = Array2::from_shape_fn((n, p), |(row, col)| {
            let angle = std::f64::consts::PI * (row as f64 + 0.5) / n as f64;
            (angle * col.saturating_sub(1) as f64).cos()
        });
        let y = x.dot(&array![1.0, 2.0, 2.0, -1.0, 0.5, 5.0]);
        let mut root = Array2::<f64>::zeros((1, p));
        root[[0, p - 1]] = 3e8;
        let penalty = PirlsPenalty { gram: root.t().dot(&root), root };
        let fit = solve_penalized_least_squares_implicit(
            &DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x)),
            None,
            y.view(),
            Array1::ones(n).view(),
            Array1::zeros(n).view(),
            &penalty,
            None,
        )
        .expect("the penalized solve");
        // The shortest solution splits the level evenly.
        let expected = array![1.5, 1.5, 2.0, -1.0, 0.5, 0.0];
        let found = fit.beta.as_ref();
        let miss = (found - &expected).fold(0.0_f64, |worst, gap| worst.max(gap.abs()));
        assert!(miss < 1e-12, "coefficients {found} for {expected}, edf {}", fit.edf);
        assert!((fit.edf - 4.0).abs() < 1e-12, "edf {}", fit.edf);
    }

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
        let penalty_root = Array2::from_shape_fn((p - 2, p), |(row, col)| match col.wrapping_sub(row) {
            0 | 2 => root,
            1 => -2.0 * root,
            _ => 0.0,
        });
        let penalty = PirlsPenalty {
            gram: penalty_root.t().dot(&penalty_root),
            root: penalty_root,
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
            let fit = solve_penalized_least_squares_implicit(
                &design,
                None,
                y.view(),
                Array1::ones(n).view(),
                Array1::zeros(n).view(),
                &penalty,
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
