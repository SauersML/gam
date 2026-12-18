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
/// descent direction for V on a ψ. A search with ψ coordinates runs on the
/// gradient.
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
/// (`is_penalty_like == false`) are always 0.
///
/// Steps are returned whole: the per-atom walk clips them to the outer domain and
/// sizes them by its cost line search (#2902).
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
