use super::*;

/// Extended Fellner–Schall update for ρ and penalty-like (τ) hyperparameters.
///
/// Universal-form multiplicative log-λ update driven by the *full* outer
/// gradient `g_full = ∂V_total/∂θ_i`:
///
/// ```text
///   Δρ_i = log( 1 − 2 · g_full[i] / q_eff_i ).
/// ```
///
/// `q_eff_i = 2 · penalty_term_i` is the penalty-quadratic contribution
/// that [`OuterFirstOrder::data_fit_rate`] pairs with the rest of the
/// gradient — i.e. `2·a_i` for `Fixed` dispersion, `2·f′·a_i / φ̂`
/// for `ProfiledGaussian`. Since `g_full = (q_eff + t − d)/2 + g_extra`
/// covers both the base REML/LAML stationarity (`g_extra = 0`,
/// recovering the canonical `log((d − t)/q_eff)`) and any out-of-band
/// augmentations — Tierney–Kadane corrections, smoothing-parameter
/// priors, Firth bias-reduction — the step
/// automatically targets the right *augmented* stationarity without any
/// per-augmentation post-correction.
///
/// At any stationary point of `V_total`, `g_full = 0`, so `Δρ = 0`.
/// In the over-correction regime (`2·g_full ≥ q_eff`) the multiplicative
/// form has no root and the helper `efs_log_step_from_grad` returns the
/// multiplicative model's Newton step `−2·g_full/q_eff`; the outer cost
/// line-search sizes it and the canonical formula resumes once the
/// iterate re-enters the stable regime. In the pathological regime
/// (`q_eff ≤ 0`, e.g. when the inner solver placed `β̂` exactly on
/// `null(S)`) the step is zero and the iteration relies on the outer
/// fallback.
///
/// ## EFS does not generalize to ψ coordinates
///
/// EFS needs `A_k = ∂S/∂ρ_k ⪰ 0` and a parameter-independent nullspace.
/// For ψ (design-moving) coordinates, `B_{ψ_j}` contains design-motion
/// and likelihood-curvature terms with potentially mixed inertia. The
/// scalar counterexample shows that no update
/// rule based only on `{a, tr(H⁻¹B), tr(H⁻¹BH⁻¹B)}` can be a universal
/// descent direction for V on a ψ. ψ coordinates use the preconditioned
/// gradient step in [`compute_hybrid_efs_update`] instead.
///
/// ## Hessian-drift corrections
///
/// `g_full` is the same gradient `reml_laml_evaluate` produces in
/// `EvalMode::ValueAndGradient`, which already includes the third-
/// derivative `C[v_k]` IFT correction for non-Gaussian families. The
/// EFS step inherits this correction automatically through `g_full`.
/// Gaussian/quadratic likelihoods have beta-independent observed Hessians,
/// so `C[v_k] = 0` and the classical trace fixed point is exact. For
/// non-Gaussian likelihoods, the pure MacKay/Tipping explicit-trace update
/// is exact only after the logdet Hessian-drift correction is included in
/// the outer gradient.
///
/// # Arguments
/// - `solution`: Converged inner state (β̂, H, penalties, HessianFactorization).
/// - `rho`: Current log-smoothing parameters.
/// - `gradient`: Full outer gradient `∂V_total/∂θ`, length
///   `n_rho + n_ext`. The caller must run
///   [`EvalMode::ValueAndGradient`] when
///   evaluating the cost so this slice is available.
///
/// # Returns
/// A vector of additive steps for all coordinates: first the ρ block,
/// then the ext block (in the same order as `solution.ext_coords`).
/// Apply as `θ_i^new = θ_i + step[i]`. Steps for ψ coordinates
/// (`is_penalty_like == false`) are always 0; the hybrid update handles
/// them.
///
/// Steps are returned whole: the outer fixed-point bridge clips them to the
/// outer domain and sizes them by its cost line search (#2902).
pub fn compute_efs_update(
    solution: &InnerSolution<'_>,
    rho: &[f64],
    gradient: &[f64],
) -> Result<Vec<f64>, String> {
    let k = rho.len();
    let ext_dim = solution.ext_coords.len();
    let total = k + ext_dim;
    assert_eq!(
        gradient.len(),
        total,
        "compute_efs_update: gradient length {} != n_rho({k}) + n_ext({ext_dim})",
        gradient.len(),
    );
    let mut steps = vec![0.0; total];

    let profiled = solution.profiled_scale()?;
    let lambdas = gam_problem::checked_exp_log_strengths(rho.iter().copied())
        .map_err(|error| format!("EFS rho: {error}"))?;
    let rho_rates = PenaltyEnergies::new(&lambdas, &solution.penalty_coords, &solution.beta)
        .map_err(|error| format!("EFS penalty energies: {error}"))?
        .rho_rates;

    // ── ρ coordinates: universal-form EFS with the gamma-precision-rate q_eff.
    for idx in 0..k {
        let q_eff = efs_q_eff_with_gamma_rate(
            efs_q_eff(rho_rates[idx], profiled.as_ref()),
            lambdas[idx],
            &solution.rho_prior,
            idx,
        );
        if let Some(step) = efs_log_step_from_grad(q_eff, gradient[idx]) {
            steps[idx] = step;
        }
    }

    // ── Extended penalty-like (τ) coordinates: same Wood–Fasiolo update, bare
    // q_eff. ψ (design-moving) ext coords are skipped (left at 0.0): EFS has no
    // convergence guarantee there.
    for (ext_idx, coord) in solution.ext_coords.iter().enumerate() {
        if coord.is_penalty_like {
            let q_eff = efs_q_eff(coord.a, profiled.as_ref());
            if let Some(step) = efs_log_step_from_grad(q_eff, gradient[k + ext_idx]) {
                steps[k + ext_idx] = step;
            }
        }
    }

    Ok(steps)
}

/// Minimum number of independent ψ-ψ Gram entries before exact trace assembly
/// fans out with rayon.  This is expressed in upper-triangle pair count rather
/// than `n_psi` so 5 ψ coordinates (15 pairs) stay serial while moderate
/// anisotropic/design-moving blocks parallelize.
pub(crate) const HYBRID_EFS_GRAM_PAIR_PAR_THRESHOLD: usize = 24;

/// Result of the hybrid EFS update, containing both the step vector and
/// metadata needed for backtracking on the ψ block.
pub struct HybridEfsResult {
    /// Combined step vector (EFS for ρ/τ, preconditioned gradient for ψ).
    pub steps: Vec<f64>,
    /// Indices of ψ (design-moving) coordinates in the full θ vector.
    /// Empty if no ψ coordinates are present.
    pub psi_indices: Vec<usize>,
    /// Raw REML/LAML gradient restricted to ψ coordinates.
    /// Length matches `psi_indices.len()`.
    pub psi_gradient: Vec<f64>,
}

/// Hybrid EFS + preconditioned gradient update.
///
/// Computes a combined step for all hyperparameters:
/// - **ρ (penalty-like) coordinates**: standard EFS multiplicative fixed-point
///   update, identical to [`compute_efs_update`].
/// - **ψ (design-moving) coordinates**: safeguarded preconditioned gradient step
///   using the trace Gram matrix as preconditioner:
///
///   ```text
///   Δψ = -G⁺ g_ψ
///   ```
///
///   where:
///   - `g_ψ` is the REML/LAML gradient restricted to the ψ block
///   - `G_{de} = tr(H⁻¹ B_d H⁻¹ B_e)` is the trace Gram matrix for ψ-ψ pairs
///   - `G⁺` is the Moore-Penrose pseudoinverse, truncated at the eigensolver's
///     rounding band `n·ε·λ_max`
///
/// `G` is the natural metric on the ψ-subspace induced by the penalized
/// likelihood. It gives no monotone fixed point, because `B_ψ` may have mixed
/// inertia: the norm `tr(H⁻¹BH⁻¹B)` is positive but does not bound the true
/// curvature. The step is therefore taken whole, and the outer bridge clips the
/// combined step to the outer domain and sizes it by a cost line search.
///
/// # Arguments
/// - `solution`: Converged inner state (β̂, H, penalties, HessianFactorization).
/// - `rho`: Current log-smoothing parameters.
/// - `gradient`: Full REML/LAML gradient ∂V/∂θ (length = n_rho + n_ext).
///   Must be provided; the hybrid needs the gradient for ψ coordinates.
///
/// # Returns
/// A [`HybridEfsResult`] containing the combined step vector and metadata
/// for backtracking.
pub fn compute_hybrid_efs_update(
    solution: &InnerSolution<'_>,
    rho: &[f64],
    gradient: &[f64],
) -> Result<HybridEfsResult, String> {
    let k = rho.len();
    let hop = &*solution.hessian_op;
    let ext_dim = solution.ext_coords.len();
    let total = k + ext_dim;
    assert_eq!(
        gradient.len(),
        total,
        "compute_hybrid_efs_update: gradient length {} != n_rho({k}) + n_ext({ext_dim})",
        gradient.len(),
    );

    // ψ entries come back as 0.0 and are filled below.
    let mut steps = compute_efs_update(solution, rho, gradient)?;

    let psi: Vec<usize> = (0..ext_dim)
        .filter(|&ext_idx| !solution.ext_coords[ext_idx].is_penalty_like)
        .collect();
    let psi_indices: Vec<usize> = psi.iter().map(|&ext_idx| k + ext_idx).collect();
    let psi_gradient: Vec<f64> = psi_indices.iter().map(|&gi| gradient[gi]).collect();

    // The step is taken whole: the outer bridge's line search sizes it together
    // with the ρ/τ block.
    let drifts = psi.iter().map(|&ext_idx| &solution.ext_coords[ext_idx].drift);
    let gram = psi_trace_gram(hop, drifts);
    let delta_psi = pseudoinverse_times_vec(&gram, &psi_gradient)?;
    for (&global_idx, delta) in psi_indices.iter().zip(&delta_psi) {
        steps[global_idx] = -delta;
    }

    Ok(HybridEfsResult {
        steps,
        psi_indices,
        psi_gradient,
    })
}

/// The trace Gram matrix `G_{de} = tr(H⁻¹ B_d H⁻¹ B_e)` of the ψ drifts.
fn psi_trace_gram<'a>(
    hop: &dyn HessianFactorization,
    drifts: impl Iterator<Item = &'a HyperCoordDrift>,
) -> Array2<f64> {
    // Where `H₊⁻¹ = F·Fᵀ` is held, each drift is projected once and not once for every pair.
    let held = match hop.as_exact_dense_spectral() {
        Some(spectral) => Some((&spectral.w_factor, &spectral.projected_factor_cache)),
        None => hop.inverse_root().map(|root| (&root.factor, &root.products)),
    };
    if let Some((factor, cache)) = held {
        use gam_linalg::faer_ndarray::{fast_ab, fast_atb};
        let projected: Vec<Array2<f64>> = drifts
            .map(|drift| match hyper_coord_drift_operator_arc(drift, hop.dim()) {
                Some(op) => op.projected_matrix_cached(factor, cache),
                None => fast_atb(factor, &fast_ab(&drift.materialize(), factor)),
            })
            .collect();
        return symmetric_from_pairs(projected.len(), |d, e| {
            dense::trace_product(&projected[d], &projected[e])
        });
    }
    if let Some(root) = hop.inverse_root() {
        let projected: Vec<Array2<f64>> = drifts
            .map(|drift| match hyper_coord_drift_operator_arc(drift, hop.dim()) {
                Some(op) => op.projected_matrix_cached(&root.factor, &root.products),
                None => root.projected(&drift.materialize()),
            })
            .collect();
        return symmetric_from_pairs(projected.len(), |d, e| {
            gam_linalg::dense::trace_product(&projected[d], &projected[e])
        });
    }
    let drifts: Vec<(Option<Arc<dyn HyperOperator>>, Option<Array2<f64>>)> = drifts
        .map(|drift| {
            let op = hyper_coord_drift_operator_arc(drift, hop.dim());
            let dense = op.is_none().then(|| drift.materialize());
            (op, dense)
        })
        .collect();
    symmetric_from_pairs(drifts.len(), |d, e| {
        let ((left_op, left_dense), (right_op, right_dense)) = (&drifts[d], &drifts[e]);
        trace_hinv_cached_drift_cross(
            hop,
            left_dense.as_ref(),
            left_op.as_deref(),
            right_dense.as_ref(),
            right_op.as_deref(),
        )
    })
}

/// The symmetric matrix whose upper triangle is `entry(row, column)`.
fn symmetric_from_pairs(n: usize, entry: impl Fn(usize, usize) -> f64 + Sync) -> Array2<f64> {
    let pair_count = n * (n + 1) / 2;
    let value = |pair_idx: usize| {
        let (row, column) = upper_triangle_pair_from_index(pair_idx, n);
        entry(row, column)
    };
    let values: Vec<f64> = if pair_count >= HYBRID_EFS_GRAM_PAIR_PAR_THRESHOLD
        && gam_runtime::parallel::at_top_level()
    {
        gam_runtime::parallel::fan_out(|| (0..pair_count).into_par_iter().map(value).collect())
    } else {
        (0..pair_count).map(value).collect()
    };
    let mut out = Array2::<f64>::zeros((n, n));
    for (pair_idx, value) in values.into_iter().enumerate() {
        let (row, column) = upper_triangle_pair_from_index(pair_idx, n);
        out[[row, column]] = value;
        out[[column, row]] = value;
    }
    out
}

/// Compute G⁺ v where G⁺ is the pseudoinverse of the positive semi-definite
/// Gram matrix G.
///
/// Uses the eigendecomposition truncated at the eigensolver's rounding band: an
/// eigenvalue at or below `n·ε·λ_max` (negative ones included, which a Gram
/// matrix only produces by rounding) is indistinguishable from zero and
/// contributes nothing.
pub(crate) fn pseudoinverse_times_vec(
    gram: &ndarray::Array2<f64>,
    v: &[f64],
) -> Result<ndarray::Array1<f64>, String> {
    let n = gram.nrows();
    assert_eq!(n, v.len(), "pseudoinverse_times_vec dimension mismatch");
    if n == 0 {
        return Ok(ndarray::Array1::zeros(0));
    }

    let (eigenvalues, eigenvectors) = gram
        .eigh(faer::Side::Lower)
        .map_err(|error| format!("EFS trace Gram eigendecomposition: {error}"))?;

    let max_eval = eigenvalues.iter().cloned().fold(0.0_f64, f64::max);
    let cutoff = n as f64 * f64::EPSILON * max_eval;

    // G⁺ v = Q diag(1/λ_i for λ_i > cutoff, else 0) Q^T v
    let qt_v: Vec<f64> = (0..n)
        .map(|i| (0..n).map(|row| eigenvectors[[row, i]] * v[row]).sum())
        .collect();

    let mut result = ndarray::Array1::zeros(n);
    for i in 0..n {
        if eigenvalues[i] > cutoff {
            let scale = qt_v[i] / eigenvalues[i];
            for row in 0..n {
                result[row] += scale * eigenvectors[[row, i]];
            }
        }
    }
    Ok(result)
}
