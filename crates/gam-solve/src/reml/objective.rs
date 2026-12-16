use super::*;

use gam_terms::construction::PenaltyFrame;

/// The fitted Hessian is identified by the union of the likelihood span and
/// the penalty span. Row normalization removes smoothing strength before rank
/// revelation: a large λ must never erase another block's data curvature.
pub(crate) fn firth_penalized_structural_rank(
    likelihood_basis: &Array2<f64>,
    penalty_root: &Array2<f64>,
) -> Result<usize, EstimationError> {
    use gam_linalg::faer_ndarray::rrqr_with_permutation;
    let p = likelihood_basis.nrows();
    if penalty_root.ncols() != p {
        crate::bail_invalid_estim!(
            "Firth likelihood and penalty spans use different coefficient frames"
        );
    }
    let mut root = Array2::<f64>::zeros((likelihood_basis.ncols() + penalty_root.nrows(), p));
    root.slice_mut(ndarray::s![..likelihood_basis.ncols(), ..])
        .assign(&likelihood_basis.t());
    root.slice_mut(ndarray::s![likelihood_basis.ncols().., ..])
        .assign(penalty_root);
    // The likelihood basis may have been projected onto an active face: its
    // zero rows must retain their roundoff scale, not be normalized into
    // fictitious directions. Only the λ-scaled penalty rows need rescaling.
    for mut row in root
        .slice_mut(ndarray::s![likelihood_basis.ncols().., ..])
        .rows_mut()
    {
        let scale = row
            .iter()
            .fold(0.0_f64, |largest, value| largest.max(value.abs()));
        if scale > 0.0 {
            row.mapv_inplace(|value| value / scale);
            let norm = row.dot(&row).sqrt();
            row.mapv_inplace(|value| value / norm);
        }
    }
    rrqr_with_permutation(&root)
        .map(|factor| factor.rank)
        .map_err(EstimationError::LinearSystemSolveFailed)
}

impl<'a> RemlState<'a> {
    /// Compute the scalar outer objective value used by the planner-selected
    /// outer optimizer.
    ///
    /// Full objective reference.
    /// This function returns the scalar outer cost minimized over ρ.
    ///
    /// Non-Gaussian branch (negative LAML form used by optimizer):
    ///   V_LAML(ρ) =
    ///      -ℓ(β̂(ρ))
    ///      + 0.5 β̂(ρ)ᵀ S(ρ) β̂(ρ)
    ///      + 0.5 log|H(ρ)|
    ///      - 0.5 log|S(ρ)|_+
    ///      + const
    ///
    /// where:
    ///   S(ρ) = Σ_k exp(ρ_k) S_k + δI
    ///   H(ρ) = -∇²ℓ(β̂(ρ)) + S(ρ)
    ///
    /// Gaussian identity-link REML branch:
    ///   V_REML(ρ, φ) =
    ///      D_p(ρ)/(2φ)
    ///      + (n_r/2) log φ
    ///      + 0.5 log|H(ρ)|
    ///      - 0.5 log|S(ρ)|_+
    ///      + const
    ///
    /// with profiled φ:
    ///   φ̂(ρ) = D_p(ρ)/n_r
    ///   V_REML,prof(ρ) =
    ///      (n_r/2) log D_p(ρ)
    ///      + 0.5 log|H(ρ)|
    ///      - 0.5 log|S(ρ)|_+
    ///      + const.
    ///
    /// Consistency rule enforced throughout:
    ///   The same stabilized matrices/factorizations are used for
    ///   objective and gradient/Hessian terms. Mixing different H/S variants
    ///   causes deterministic gradient mismatch and unstable outer optimization.
    ///
    /// Determinant conventions:
    ///   - log|H| may use positive-part/stabilized spectrum conventions when needed.
    ///   - log|S|_+ follows fixed-rank pseudo-determinant conventions in the
    ///     transformed penalty basis, optionally including ridge policy.
    /// These conventions are mirrored in gradient code via corresponding trace terms.
    pub(crate) fn compute_cost(&self, p: &Array1<f64>) -> Result<f64, EstimationError> {
        self.compute_cost_with_ext_count(p, 0)
    }

    /// Per-ρ-coordinate canonical keys in NATIVE (formula) order.
    ///
    /// `keys[i]` is a stable, formula-order-independent fingerprint of the
    /// penalty coordinate that ρ-coordinate `i` controls. The outer REML driver
    /// uses these to present an identical *canonical* coordinate layout to the
    /// smoothing-parameter optimizer no matter which order the user wrote the
    /// smooth terms / tensor margins — so the flat double-penalty REML valley is
    /// resolved order-invariantly (#1538/#1539).
    ///
    /// Each key combines two formula-order-independent signatures:
    ///
    ///  1. The penalty's STRUCTURAL key (see
    ///     [`super::reml_outer_engine::PenaltyCoordinate::canonical_structural_key`])
    ///     — distinguishes a range block from its null-space ridge, and one
    ///     tensor margin's penalty family from another.
    ///  2. A DATA-dependent block signature: the outer REML gradient evaluated
    ///     once at the symmetric reference ρ = 0 (all λ = 1). `g[i]` depends only
    ///     on block `i`'s data + penalty, so it carries the SAME value for, e.g.,
    ///     `s(x)`'s range coordinate whether `s(x)` was written first or second.
    ///     This is what breaks the x↔z symmetry when two smooths share an
    ///     identical spline basis (so their penalty matrices — and hence their
    ///     structural keys — are equal): without it the canonical order would be
    ///     ambiguous and the optimizer's order-dependence would survive.
    ///
    /// Returns `None` when the penalty-coordinate count does not match the
    /// expected ρ dimension, or when the reference gradient cannot be evaluated
    /// (so the caller falls back to the native layout untouched rather than risk
    /// a misaligned permutation). For Gaussian additive `s()` smooths the
    /// coordinates are the (range + null-space) double-penalty blocks; for `te()`
    /// they are the per-margin Kronecker coordinates plus the appended
    /// null-space ridge.
    pub(crate) fn canonical_rho_keys(&self, expected_rho_dim: usize) -> Option<Vec<u64>> {
        use std::hash::{Hash, Hasher};
        let coords = self.build_penalty_coords();
        if coords.len() != expected_rho_dim || expected_rho_dim == 0 {
            return None;
        }
        // Symmetric reference point ρ = 0 (every λ = 1): identical for every
        // term order, so the per-coordinate gradient there is a clean
        // block-attached, order-invariant data signature. A failure to evaluate
        // (degenerate inner solve) disables canonicalization rather than
        // permuting on an unreliable signature.
        let reference = ndarray::Array1::<f64>::zeros(expected_rho_dim);
        let grad = self.compute_gradient(&reference).ok()?;
        if grad.len() != expected_rho_dim || !grad.iter().all(|v| v.is_finite()) {
            return None;
        }
        // Quantize the data signature to a coarse relative grid so floating
        // round-off cannot split two coordinates that are genuinely identical.
        let quant = |v: f64| -> i64 {
            if v.is_finite() {
                (v * 1.0e6).round() as i64
            } else {
                0
            }
        };
        Some(
            coords
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let mut hasher = std::collections::hash_map::DefaultHasher::new();
                    c.canonical_structural_key().hash(&mut hasher);
                    quant(grad[i]).hash(&mut hasher);
                    hasher.finish()
                })
                .collect(),
        )
    }

    pub(crate) fn compute_cost_with_ext_count(
        &self,
        p: &Array1<f64>,
        synthetic_ext_count: usize,
    ) -> Result<f64, EstimationError> {
        self.compute_cost_charging(p, synthetic_ext_count)
    }

    fn compute_cost_charging(
        &self,
        p: &Array1<f64>,
        synthetic_ext_count: usize,
    ) -> Result<f64, EstimationError> {
        let cost_call_idx = {
            let mut calls = self
                .arena
                .cost_eval_count
                .write()
                .expect("cost-eval counter lock is never held across a panic");
            *calls += 1;
            *calls
        };
        let t_eval_start = std::time::Instant::now();
        {
            let prefix: Vec<String> = p.iter().take(4).map(|v| format!("{:.3}", v)).collect();
            log::trace!(
                "[REML] eval#{} begin cost-only | rho[..4]=[{}] | k={}",
                cost_call_idx,
                prefix.join(","),
                p.len()
            );
        }
        let rho_key = self.rhokey_sanitized(p);
        if let Some(eval) = self.cached_outer_eval_at(p, &rho_key)? {
            log::trace!(
                "[REML] eval#{} cache hit | cost {:.6e} | elapsed {:.1}ms",
                cost_call_idx,
                eval.cost,
                t_eval_start.elapsed().as_secs_f64() * 1000.0
            );
            return Ok(eval.cost);
        }
        // Cost-order short-circuit (#778). The configured ρ-prior cost is the
        // *cheapest* additive term in the objective — `O(K)`, a function of ρ
        // alone, with no dependence on the inner P-IRLS solve. The unified
        // evaluator forms the final cost as
        //   V(ρ) = data_term(ρ) + prior_cost(ρ) + barrier_cost(β̂),
        // where `data_term` (the inner solve + the `O(K³)` penalty/Hessian
        // log-determinants) is the dominant cost and is always finite for a
        // feasible inner solve, while `prior_cost` saturates to `+∞` whenever ρ
        // leaves the prior's support (Saturate policy, see
        // `evaluate_configured_rho_prior`). When the cheap prior term is already
        // non-finite the sum is `+∞` regardless of the data term, so the outer
        // optimizer will reject this step — evaluate it first and return `+∞`
        // without paying for the inner P-IRLS solve or the log-determinant
        // assembly. This is exact, not an approximation: it reproduces the value
        // the full path would return (`build_prior` projects the identical
        // configured-prior cost from `ConfiguredRhoPriorAtom`).
        let prior_cost = self.configured_rho_prior_atom(p).cost();
        if !prior_cost.is_finite() {
            log::trace!(
                "[REML] eval#{} prior short-circuit | prior_cost {:.6e} | rejecting step \
                 without inner solve | elapsed {:.1}ms",
                cost_call_idx,
                prior_cost,
                t_eval_start.elapsed().as_secs_f64() * 1000.0
            );
            // Out-of-support ρ saturates the prior to `+∞` (never `−∞`/`NaN`,
            // since the configured prior's Saturate policy folds to `+∞`); return
            // the `+∞` retreat signal explicitly to match the `obtain_eval_bundle`
            // failure paths below that also return `f64::INFINITY` on an
            // infeasible step.
            return Ok(f64::INFINITY);
        }
        let t_pirls = std::time::Instant::now();
        let bundle = match self.obtain_outer_eval_bundle(p) {
            Ok(bundle) => bundle,
            Err(EstimationError::InnerSolveUnresolvedAtRho { context }) => {
                self.cache_manager.invalidate_eval_bundle();
                // The penalized object did not resolve HERE; a heavier penalty
                // can resolve it, so the point is priced at +inf and the search
                // steps away. A lambda-free failure no longer reaches this arm
                // (#4468): it is not a fact about this rho and is returned.
                log::trace!(
                    "the penalized inner solve did not resolve at this rho ({context}); \
                     returning +inf cost to retreat."
                );
                return Ok(f64::INFINITY);
            }
            Err(EstimationError::PerfectSeparationDetected { .. })
            | Err(EstimationError::PirlsDidNotConverge { .. }) => {
                self.cache_manager.invalidate_eval_bundle();
                log::trace!(
                    "P-IRLS separation/non-convergence at current rho; returning +inf cost to retreat."
                );
                return Ok(f64::INFINITY);
            }
            Err(e) => {
                self.cache_manager.invalidate_eval_bundle();
                return Err(e);
            }
        };
        let pirls_ms = t_pirls.elapsed().as_secs_f64() * 1000.0;
        // #2465 instance 4: the backend label never travels alone. #2449
        // tabulated `backend DenseSpectral` from THIS line on both sides of a
        // 12x per-trial cost change and could conclude only "it is not a
        // backend switch" -- the label is two-valued, so it cannot say which of
        // the routes to it was taken, nor whether a density was measured at
        // all.
        log::trace!(
            "[REML] eval#{} pirls done | elapsed {:.1}ms | backend {:?} | {}",
            cost_call_idx,
            pirls_ms,
            bundle.backend_kind(),
            bundle.geometry.basis()
        );
        if bundle.backend_kind() == GeometryBackendKind::SparseExactSpd {
            let t_assemble = std::time::Instant::now();
            let result = if synthetic_ext_count == 0 {
                self.evaluate_unified_sparse(
                    p,
                    &bundle,
                    super::reml_outer_engine::EvalMode::ValueOnly,
                )?
            } else {
                self.evaluate_unified_value_only_with_synthetic_ext_count(
                    p,
                    &bundle,
                    synthetic_ext_count,
                    true,
                )?
            };
            let cost = result.cost;
            log::trace!(
                "[REML] eval#{} sparse cost {:.6e} | assemble {:.1}ms | total {:.1}ms",
                cost_call_idx,
                cost,
                t_assemble.elapsed().as_secs_f64() * 1000.0,
                t_eval_start.elapsed().as_secs_f64() * 1000.0
            );
            return Ok(cost);
        }
        {
            // Validation and diagnostics (before delegating to unified evaluator).
            let pirls_result = bundle.pirls_result.as_ref();

            if !p.is_empty() {
                let k_lambda = p.len();
                let k_r = pirls_result.reparam_result.canonical_transformed.len();
                let k_d = pirls_result.reparam_result.det1.len();
                if !(k_lambda == k_r && k_r == k_d) {
                    return Err(EstimationError::LayoutError(format!(
                        "Penalty dimension mismatch: lambdas={}, R={}, det1={}",
                        k_lambda, k_r, k_d
                    )));
                }
                if self.nullspace_dims.len() != k_lambda {
                    return Err(EstimationError::LayoutError(format!(
                        "Nullspace dimension mismatch: expected {} entries, got {}",
                        k_lambda,
                        self.nullspace_dims.len()
                    )));
                }
            }

            // Hot diagnostics walk the Hessian eigenspectrum and emit
            // ill-conditioning warnings. They are only meaningful for fully
            // converged inner modes — partial fits that ran out of inner
            // iterations routinely yield indefinite Hessians, and
            // surfacing those as `Penalized Hessian not PD` warnings would
            // confuse log readers and mask real production-fit issues.
            let want_hot_diag = !pirls_result.status.is_failed_max_iterations()
                && self.should_compute_hot_diagnostics(cost_call_idx);
            if want_hot_diag {
                // Eigenvalue diagnostics require dense; only pay the cost when
                // hot diagnostics are requested.
                let pht_dense = pirls_result.penalized_hessian_transformed.to_dense();
                if let Ok((eigs, _)) = pht_dense.eigh(Side::Lower)
                    && let Some(min_eig) = eigs.iter().cloned().reduce(f64::min)
                {
                    if gam_problem::diagnostics::should_emit_h_min_eig_diag(min_eig) {
                        log::trace!(
                            "[Diag] H min_eig={:.3e}",
                            min_eig
                        );
                    }
                    if min_eig <= 0.0 {
                        log::debug!(
                            "Penalized Hessian not PD (min eig <= 0)."
                        );
                    }
                    // An eigenvalue inside the eigensolver's own rounding band
                    // `p·ε·‖H‖₂` cannot be told apart from zero.
                    let spectral_scale = eigs.iter().fold(0.0_f64, |acc, e| acc.max(e.abs()));
                    let resolvable_floor = eigs.len() as f64 * f64::EPSILON * spectral_scale;
                    if !min_eig.is_finite() || min_eig <= resolvable_floor {
                        let condition_number = symmetric_spectrum_condition_number(&pht_dense);
                        log::debug!(
                            "Penalized Hessian extremely ill-conditioned (cond={:.3e}); continuing.",
                            condition_number
                        );
                    }
                }
            }
        }
        // Delegate to the unified evaluator for the actual formula computation.
        // This ensures cost and gradient share the exact same formula.
        let t_assemble = std::time::Instant::now();
        let result = if synthetic_ext_count == 0 {
            self.evaluate_unified(p, &bundle, super::reml_outer_engine::EvalMode::ValueOnly)?
        } else {
            self.evaluate_unified_value_only_with_synthetic_ext_count(
                p,
                &bundle,
                synthetic_ext_count,
                false,
            )?
        };
        let cost = result.cost;
        log::trace!(
            "[REML] eval#{} dense cost {:.6e} | assemble {:.1}ms | total {:.1}ms",
            cost_call_idx,
            cost,
            t_assemble.elapsed().as_secs_f64() * 1000.0,
            t_eval_start.elapsed().as_secs_f64() * 1000.0
        );
        Ok(cost)
    }

    ///
    /// Exact non-Laplace evidence identities (reference comments; not runtime path)
    /// We optimize a Laplace-style outer objective for scalability, but the exact
    /// marginal likelihood for non-Gaussian models can be written analytically as:
    ///
    ///   L(ρ) = ∫ exp(l(β) - 0.5 βᵀ S(ρ) β) dβ,   S(ρ)=Σ_k exp(ρ_k) S_k.
    ///
    /// Universal exact gradient identity (when differentiation under the integral
    /// is justified and L(ρ) < ∞):
    ///
    ///   ∂_{ρ_k} log L(ρ)
    ///   = -0.5 * exp(ρ_k) * E_{π(β|y,ρ)}[ βᵀ S_k β ].
    ///
    /// Laplace bridge to implemented terms:
    /// - If π(β|y,ρ) is approximated locally by N(β̂, H^{-1}), then
    ///     E[βᵀ S_k β] ≈ β̂ᵀ S_k β̂ + tr(H^{-1} S_k),
    ///   giving the familiar quadratic + trace structure.
    /// - In this code those appear as:
    ///     0.5 * β̂ᵀ S_k^ρ β̂,
    ///     -0.5 * tr(S^+ S_k^ρ),
    ///     +0.5 * tr(H^{-1} H_k).
    ///
    /// Why this does NOT collapse to only tr(H^{-1}S_k):
    /// - The exact identity differentiates the true integral measure.
    /// - LAML differentiates a moving approximation:
    ///     V_LAML(ρ) = -ℓ(β̂(ρ)) + 0.5 β̂(ρ)ᵀ S(ρ) β̂(ρ)
    ///                 + 0.5 log|H(ρ)| - 0.5 log|S(ρ)|_+.
    /// - Here both center β̂(ρ) and curvature H(ρ) move with ρ.
    /// - For non-Gaussian families, H_k includes the third-derivative tensor path
    ///   through β̂(ρ), i.e. H_k != S_k^ρ. These are the explicit dH/dρ_k terms
    ///   retained below to differentiate the Laplace objective exactly.
    ///
    /// For Bernoulli-logit, an exact Pólya-Gamma augmentation gives:
    ///
    ///   L(ρ) = 2^{-n} (2π)^{p/2}
    ///          E_{ω_i ~ PG(1,0)} [ |Q(ω,ρ)|^{-1/2} exp(0.5 bᵀ Q^{-1} b) ],
    ///   Q(ω,ρ)=S(ρ)+XᵀΩX, b=Xᵀ(y-1/2).
    ///
    /// and
    ///
    ///   ∂_{ρ_k} log L
    ///   = -0.5 * exp(ρ_k) *
    ///     E_{ω|y,ρ}[ tr(S_k Q^{-1}) + μᵀ S_k μ ],  μ=Q^{-1}b.
    /// Equivalently, since β|ω,y,ρ ~ N(μ,Q^{-1}):
    ///   E[βᵀS_kβ | ω,y,ρ] = tr(S_k Q^{-1}) + μᵀS_kμ.
    ///
    /// yielding exact (but high-dimensional) contour integrals / series after
    /// analytically integrating β.
    ///
    /// Practical note:
    /// - These are exact equalities but generally not polynomial-time tractable
    ///   for arbitrary dense (X, n, p).
    /// - This code therefore uses deterministic Laplace/implicit-differentiation
    ///   machinery for the main optimizer path, with exact tensor terms where
    ///   feasible (H_k, H_{kℓ}, c/d arrays), and scalable trace backends.
    ///
    /// Full outer-derivative reference (exact system, sign convention used here).
    /// This optimizer minimizes an outer cost V(ρ).
    ///
    /// Common definitions:
    ///   λ_k = exp(ρ_k)
    ///   S(ρ) = Σ_k λ_k S_k + δI
    ///   A_k = ∂S/∂ρ_k = λ_k S_k
    ///   A_{kℓ} = ∂²S/(∂ρ_k∂ρ_ℓ) = δ_{kℓ} A_k
    ///
    /// Inner mode (β̂):
    ///   ∇_β ℓ(β̂) - S(ρ) β̂ = 0
    ///
    /// Curvature:
    ///   H(ρ) = -∇²_β ℓ(β̂(ρ)) + S(ρ)
    ///
    ///   w_i = -∂²ℓ_i/∂η_i²
    ///   d_i = -∂³ℓ_i/∂η_i³
    ///   e_i = -∂⁴ℓ_i/∂η_i⁴
    ///
    /// Then:
    ///   H_k = A_k + Xᵀ diag(d ⊙ u_k) X,     u_k := X B_k
    ///   H_{kℓ} = δ_{kℓ}A_k + Xᵀ diag(e ⊙ u_k ⊙ u_ℓ + d ⊙ u_{kℓ}) X
    ///
    /// with implicit derivatives:
    ///   B_k := ∂β̂/∂ρ_k = -H^{-1}(A_k β̂)
    ///   H B_{kℓ} = -(H_ℓ B_k + δ_{kℓ}A_k β̂ + A_k B_ℓ)
    ///
    /// Non-Gaussian negative LAML cost:
    ///   V(ρ) = -ℓ(β̂) + 0.5 β̂ᵀSβ̂ + 0.5 log|H| - 0.5 log|S|_+
    ///
    /// Exact gradient:
    ///   g_k = 0.5 β̂ᵀA_kβ̂ + 0.5 tr(H^{-1}H_k) - 0.5 ∂_k log|S|_+
    ///
    /// Exact Hessian decomposition:
    ///   ∂²V/(∂ρ_k∂ρ_ℓ) = Q_{kℓ} + L_{kℓ} + P_{kℓ}
    ///
    ///   Q_{kℓ} = 0.5 δ_{kℓ} β̂ᵀA_kβ̂ - B_ℓᵀ H B_k
    ///
    ///   L_{kℓ} = 0.5 [ tr(H^{-1}H_{kℓ}) - tr(H^{-1}H_k H^{-1}H_ℓ) ]
    ///
    ///   P_{kℓ} = -0.5 ∂²_{kℓ} log|S|_+
    ///
    /// Here, this function computes the exact gradient terms (including dH/dρ_k via d_i).
    /// The full exact Hessian is not assembled in this loop because it requires B_{kℓ}
    /// solves and fourth-derivative terms for every (k,ℓ) pair.
    ///
    /// Gaussian REML note:
    ///   In identity-link Gaussian, d=e=0 so H_k=A_k and H_{kℓ}=δ_{kℓ}A_k.
    ///   With profiled φ, use either:
    ///   - explicit profiled objective derivatives, or
    ///   - Schur complement in (ρ, log φ):
    ///       H_prof = H_{ρρ} - H_{ρα} H_{αα}^{-1} H_{αρ}.
    ///
    /// Pseudo-determinant note:
    ///   The code uses fixed-rank/stabilized conventions for log|S|_+ to keep objective
    ///   derivatives smooth and consistent with the transformed penalty basis used by PIRLS.
    ///
    /// This is the core gradient evaluator for outer optimization. The
    /// centralized planner may feed it to ARC, BFGS, or an EFS variant,
    /// depending on available curvature information.
    /// The calculation differs significantly between the Gaussian (REML) and non-Gaussian (LAML) cases.
    ///
    /// # Mathematical Basis (Gaussian/REML Case)
    ///
    /// For Gaussian models (Identity link), we minimize the negative REML log-likelihood, which serves as our cost function.
    /// From Wood (2011, JRSSB, Eq. 4), the cost function to minimize is:
    ///
    ///   Cost(ρ) = -l_r(ρ) = D_p / (2φ) + (1/2)log|XᵀWX + S(ρ)| - (1/2)log|S(ρ)|_+
    ///
    /// where D_p is the penalized deviance, H = XᵀWX + S(ρ) is the penalized Hessian, S(ρ) is the total
    /// penalty matrix, and |S(ρ)|_+ is the pseudo-determinant.
    ///
    /// The gradient ∇Cost(ρ) is computed term-by-term. For the penalized
    /// likelihood part of the objective, the **envelope theorem** removes
    /// the indirect beta-mode derivative at an exact inner optimum. This is
    /// an objective-gradient statement only: a generic downstream VJP that
    /// explicitly seeds β̂ or μ̂ still has to propagate those seeds through
    /// the inner KKT system.
    ///
    /// # Mathematical Basis (Non-Gaussian/LAML Case)
    ///
    /// For non-Gaussian models, the envelope theorem still removes the
    /// beta-mode derivative of the penalized likelihood part at stationarity,
    /// but it does not remove the beta-dependence of the Laplace determinant.
    /// Exact LAML therefore differentiates the observed IRLS Hessian
    /// H_obs(β̂,ρ), including its curvature derivatives. Gaussian/identity
    /// and frozen-quadratic PIRLS are the cases where those terms vanish.
    ///
    /// This method handles two distinct statistical criteria for marginal likelihood optimization:
    ///
    /// - For Gaussian models (Identity link), this calculates the exact REML gradient
    ///   (Restricted Maximum Likelihood).
    /// - For non-Gaussian GLMs, this calculates the LAML gradient (Laplace Approximate
    ///   Marginal Likelihood) as derived in Wood (2011, Appendix C & D).
    ///
    /// # Mathematical Theory
    ///
    /// The gradient calculation requires careful application of the chain rule
    /// and envelope theorem due to the nested optimization structure of GAMs:
    ///
    /// - The inner loop (P-IRLS) finds coefficients β̂ that maximize the penalized log-likelihood
    ///   for a fixed set of smoothing parameters ρ.
    /// - The outer loop finds smoothing parameters ρ that maximize the
    ///   marginal likelihood using the centralized outer-strategy planner.
    ///
    /// Since β̂ is an implicit function of ρ, the total derivative is:
    ///
    ///    dV_R/dρ_k = (∂V_R/∂β̂)ᵀ(∂β̂/∂ρ_k) + ∂V_R/∂ρ_k
    ///
    /// For the profiled penalized-likelihood terms, (∂V_R/∂β̂) = 0 at the
    /// optimum β̂, so that part's indirect term vanishes. Determinant terms
    /// and explicit downstream β̂/μ̂ losses are handled separately.
    ///
    /// # Key Distinction Between REML and LAML Gradients
    ///
    /// - Gaussian (REML): the Hessian-side curvature is beta-independent, so
    ///   the determinant drift is just λ_k S_k and the indirect β̂ terms
    ///   vanish from the outer objective gradient.
    /// - Non-Gaussian (LAML): the determinant differentiates
    ///   H_obs(β̂,ρ). The implementation keeps the β̂-sensitivity term
    ///   through c/d/e curvature arrays rather than pretending the logdet
    ///   only sees λ_k S_k.
    // Stage: Start with the chain rule for any λₖ,
    //     dV/dλₖ = ∂V/∂λₖ  (holding β̂ fixed)  +  (∂V/∂β̂)ᵀ · (∂β̂/∂λₖ).
    //     The first summand is called the direct part, the second the indirect part.
    //
    // Stage: Note the two outer criteria—Gaussian likelihood maximizes REML, while non-Gaussian likelihood
    //     maximizes a Laplace approximation to the marginal likelihood (LAML). These objectives respond differently to β̂.
    //
    //     2.1  Gaussian case, REML.
    //          The REML construction integrates the fixed effects out of the likelihood.  At the optimum
    //          the partial derivative ∂V/∂β̂ is exactly zero.  The indirect part therefore vanishes.
    //          What remains is the direct derivative of the penalty and determinant terms.  The penalty
    //          contribution is found by differentiating −½ β̂ᵀ S_λ β̂ / σ² with respect to λₖ; this yields
    //          −½ β̂ᵀ Sₖ β̂ / σ².  No opposing term exists, so the quantity stays in the REML gradient.
    //          The code path selected by LinkFunction::Identity therefore computes
    //          beta_term = β̂ᵀ Sₖ β̂ and places it inside
    //          gradient[k] = 0.5 * λₖ * (beta_term / σ² − trace_term).
    //
    //     2.2  Non-Gaussian case, LAML.
    //          The minimized Laplace cost contains +½ log |H_p| with
    //          H_p = Xᵀ W_obs(β̂) X + S_λ. Because W_obs depends on β̂,
    //          the total derivative includes dW_obs/dλₖ via β̂.
    //          Differentiating the optimality condition for β̂ gives
    //          ∂β̂/∂λₖ = −H_p⁻¹ Sₖ β̂. The penalized log-likelihood part
    //          still obeys the envelope theorem, so its direct λ derivative
    //          is −½ β̂ᵀ Sₖ β̂ with no implicit beta term.
    //          The resulting cost gradient combines four pieces:
    //            +½ λₖ β̂ᵀ Sₖ β̂
    //            +½ λₖ tr(H_p⁻¹ Sₖ)
    //            +½ tr(H_p⁻¹ Xᵀ ∂W/∂λₖ X)
    //            −½ λₖ tr(S_λ⁺ Sₖ)
    //
    // Stage: Remember that the sign of ∂β̂/∂λₖ matters; from the implicit-function theorem the linear solve reads
    //     −H_p (∂β̂/∂λₖ) = λₖ Sₖ β̂, giving the minus sign used above.  With that sign the indirect and
    //     direct quadratic pieces are exact negatives, which is what the algebra requires.
    /// Build the exact Jeffreys operator in the same coefficient basis used by
    /// the outer Hessian operator and derivative provider.
    ///
    /// If the outer solve is projected to a free subspace `β = Z β_free`, the
    /// Jeffreys term must also be evaluated on `X_eff = X Z`. Reusing the
    /// cached full-basis operator in that situation would recreate the original
    /// value/derivative mismatch this code is meant to eliminate.
    pub(crate) fn build_dense_firth_operator_for_outer_basis(
        &self,
        pirls_result: &PirlsResult,
        bundle: &EvalShared,
        free_basis_opt: &Option<Array2<f64>>,
    ) -> Result<Option<std::sync::Arc<super::FirthDenseOperator>>, EstimationError> {
        let Some(jeffreys_link) = reml_robust_jeffreys_link(&self.config) else {
            return Ok(None);
        };

        if free_basis_opt.is_none() {
            if let Some(cached) = bundle.firth_dense_operator.clone() {
                return Ok(Some(cached));
            }
        }

        // Borrow the governed dense design: `to_dense()` would deep-copy the
        // n×p matrix before the operator copies it again.
        let x_dense = pirls_result
            .x_transformed
            .try_to_dense_arc("the dense Firth operator requires dense transformed design")
            .map_err(EstimationError::InvalidInput)?;
        // No problem-scale gate: the inner solve carries Φ whenever Firth is
        // requested, so the projected outer basis must too (#825, #2900).
        let x_projected = free_basis_opt.as_ref().map(|z| {
            gam_linalg::matrix::DenseRightProductView::new(x_dense.as_ref())
                .with_factor(z)
                .materialize()
        });
        Ok(Some(std::sync::Arc::new(
            Self::build_firth_dense_operator_for_link(
                &jeffreys_link,
                x_projected.as_ref().unwrap_or_else(|| x_dense.as_ref()),
                &pirls_result.final_eta.to_owned(),
                self.weights,
            )?,
        )))
    }

    /// Build the derivative provider, dispersion handling, zeroed TK placeholders,
    /// exact Firth operator, log-likelihood, and barrier config
    /// that are common to all dense evaluation paths.
    ///
    /// # Arguments
    /// - `pirls_result`: the inner-loop solution
    /// - `bundle`: the evaluation bundle (carries h_total, firth operator, etc.)
    /// - `free_basis_opt`: optional constraint-projection basis
    /// - `include_firth_derivs`: whether to wrap the derivative provider with
    ///   Firth-aware derivatives
    ///
    /// The actual Tierney-Kadane correction is added outside the unified
    /// evaluator so value, gradient, and Hessian can all come from the same
    /// invariant scalar correction.
    pub(crate) fn build_dense_derivative_context(
        &self,
        pirls_result: &PirlsResult,
        bundle: &EvalShared,
        free_basis_opt: &Option<Array2<f64>>,
        include_firth_derivs: bool,
    ) -> Result<DerivativeContext, EstimationError> {
        use super::reml_outer_engine::{
            DispersionHandling, GaussianDerivatives, SinglePredictorGlmDerivatives,
        };

        let is_gaussian_identity = reml_is_gaussian_identity(&pirls_result.likelihood);
        let firth_op =
            self.build_dense_firth_operator_for_outer_basis(pirls_result, bundle, free_basis_opt)?;

        // Derivative provider.
        let firth_active_for_derivs = include_firth_derivs && firth_op.is_some();
        let deriv_provider: Box<dyn super::reml_outer_engine::HessianDerivativeProvider> =
            if is_gaussian_identity || pirls_result.derivatives_unsupported {
                Box::new(GaussianDerivatives)
            } else {
                let (hessian_weights, c_array, d_array) =
                    self.hessian_surface_arrays(pirls_result)?;
                let x_transformed = if let Some(z) = free_basis_opt.as_ref() {
                    // Project the design: X_proj = X Z
                    let x_dense = pirls_result.x_transformed.to_dense();
                    gam_linalg::matrix::DesignMatrix::Dense(
                        gam_linalg::matrix::DenseDesignMatrix::from(x_dense.dot(z)),
                    )
                } else {
                    pirls_result.x_transformed.clone()
                };
                let base = SinglePredictorGlmDerivatives {
                    c_array,
                    d_array: Some(d_array),
                    hessian_weights,
                    x_transformed,
                };
                if firth_active_for_derivs {
                    if let Some(firth_op) = firth_op.clone() {
                        Box::new(super::reml_outer_engine::FirthAwareGlmDerivatives::new(
                            base, firth_op,
                        ))
                    } else {
                        Box::new(base)
                    }
                } else {
                    Box::new(base)
                }
            };

        // Dispersion handling.
        let dispersion = if is_gaussian_identity {
            DispersionHandling::ProfiledGaussian
        } else {
            DispersionHandling::Fixed {
                phi: reml_fixed_glm_dispersion(&pirls_result.likelihood)?,
                include_logdet_h: true,
                include_logdet_s: true,
            }
        };

        // For the Gaussian family the omitting-constants log-likelihood is
        // exactly `-0.5 * deviance` for any phi (deviance = Σ w·(y-μ)²/phi,
        // log-lik = Σ -0.5·w·(y-μ)²/phi). PIRLS already carries the k-space
        // `deviance` on `pirls_result`, computed from the sufficient statistics
        // on the #1033 ψ-tensor fast path where `finalmu` is a STALE reference
        // surface (`= offset`). Recomputing the log-likelihood from `finalmu`
        // here would (a) cost an O(n) row reduction every outer trial and
        // (b) read the stale rows, yielding a β̂/ψ-independent wrong value.
        // Reuse the cached deviance to stay n-free AND correct; this is
        // bit-identical to the recompute whenever the rows are live. Non-
        // Gaussian families never arm the n-free cache, so they recompute.
        let log_likelihood = if is_gaussian_identity {
            -0.5 * pirls_result.deviance
        } else {
            crate::pirls::calculate_loglikelihood_omitting_constants_from_eta(
                self.y,
                &pirls_result.final_eta.to_owned(),
                &pirls_result.likelihood,
                &self.runtime_inverse_link(),
                self.weights,
            )?
        };

        // Construct barrier config for monotonicity constraints when no
        // active-set projection is in effect (barrier indices are in the
        // full transformed-coefficient space).
        //
        // gam#2765: a barrier prices the same inequality rows the constrained Laplace term
        // prices — as curvature added to the criterion's `H`, rather than as the truncation of
        // the integral `H` appears in. Where the term is priced it is the one rule for those
        // rows, so no barrier is installed beside it.
        let barrier_config =
            if free_basis_opt.is_none() && !self.prices_constrained_laplace(pirls_result) {
                pirls_result
                    .linear_constraints_transformed
                    .as_ref()
                    .and_then(Self::barrier_config_from_constraints)
            } else {
                None
            };

        Ok(DerivativeContext {
            deriv_provider,
            dispersion,
            log_likelihood,
            firth_op,
            barrier_config,
        })
    }

    /// Build the dispersion handling, derivative provider, log-likelihood,
    /// exact Firth operator, and barrier config that are common
    /// to both sparse evaluation paths (`evaluate_unified_sparse` and
    /// `evaluate_efs` when sparse-dispatched).
    ///
    /// TK correction is NOT included here because the sparse paths compute
    /// it via sparse Cholesky solves with completely different logic.
    pub(crate) fn build_sparse_derivative_context(
        &self,
        pirls_result: &PirlsResult,
        bundle: &EvalShared,
    ) -> Result<DerivativeContext, EstimationError> {
        use super::reml_outer_engine::{
            DispersionHandling, FirthAwareGlmDerivatives, GaussianDerivatives,
            SinglePredictorGlmDerivatives,
        };

        let is_gaussian_identity = reml_is_gaussian_identity(&pirls_result.likelihood);

        // Sparse exact still uses the same dense Jeffreys operator; only the
        // H^{-1} applications move to the sparse Cholesky operator.
        let firth_op = if let Some(jeffreys_link) = reml_robust_jeffreys_link(&self.config) {
            if let Some(cached) = bundle.firth_dense_operator_original.clone() {
                Some(cached)
            } else {
                let x_dense = self
                    .x()
                    .try_to_dense_arc(
                        "sparse exact REML runtime requires dense design for Firth operator",
                    )
                    .map_err(EstimationError::InvalidInput)?;
                Some(std::sync::Arc::new(
                    Self::build_firth_dense_operator_for_link(
                        &jeffreys_link,
                        x_dense.as_ref(),
                        &pirls_result.final_eta.to_owned(),
                        self.weights,
                    )?,
                ))
            }
        } else {
            None
        };

        // Dispersion and derivative provider depend on family.
        let (dispersion, deriv_provider): (
            _,
            Box<dyn super::reml_outer_engine::HessianDerivativeProvider>,
        ) = if is_gaussian_identity {
            (
                DispersionHandling::ProfiledGaussian,
                Box::new(GaussianDerivatives),
            )
        } else if pirls_result.derivatives_unsupported {
            (
                DispersionHandling::Fixed {
                    phi: reml_fixed_glm_dispersion(&pirls_result.likelihood)?,
                    include_logdet_h: true,
                    include_logdet_s: true,
                },
                Box::new(GaussianDerivatives),
            )
        } else {
            let (hessian_weights, c_array, d_array) = self.hessian_surface_arrays(pirls_result)?;
            (
                DispersionHandling::Fixed {
                    phi: reml_fixed_glm_dispersion(&pirls_result.likelihood)?,
                    include_logdet_h: true,
                    include_logdet_s: true,
                },
                {
                    let base = SinglePredictorGlmDerivatives {
                        c_array,
                        d_array: Some(d_array),
                        hessian_weights,
                        x_transformed: self.x().clone(),
                    };
                    // Match the dense exact path: when Firth-logit is
                    // active, the directional log|H_total| drift includes
                    // -D(H_phi)[B_k]. The sparse backend differs only in how
                    // B_k = H^{-1} rhs is solved.
                    if let Some(firth_op) = firth_op.clone() {
                        Box::new(FirthAwareGlmDerivatives::new(base, firth_op))
                    } else {
                        Box::new(base)
                    }
                },
            )
        };

        // Gaussian: omitting-constants log-likelihood ≡ -0.5·deviance for any
        // phi. PIRLS carries the k-space `deviance` on the result; on the #1033
        // ψ-tensor fast path `finalmu` is a STALE reference surface (= offset),
        // so recomputing from it would be an O(n) row reduction AND a wrong,
        // β̂/ψ-independent value. Reuse the cached deviance: n-free + correct,
        // bit-identical to the recompute when the rows are live. Non-Gaussian
        // families never arm the n-free cache, so they keep the row recompute.
        let log_likelihood = if is_gaussian_identity {
            -0.5 * pirls_result.deviance
        } else {
            crate::pirls::calculate_loglikelihood_omitting_constants_from_eta(
                self.y,
                &pirls_result.final_eta.to_owned(),
                &pirls_result.likelihood,
                &self.runtime_inverse_link(),
                self.weights,
            )?
        };

        // Construct barrier config for monotonicity constraints.
        // The sparse path operates in the original (non-reparameterized)
        // coordinate system, so use the original linear constraints.
        let barrier_config = self
            .linear_constraints
            .as_ref()
            .and_then(Self::barrier_config_from_constraints);

        Ok(DerivativeContext {
            deriv_provider,
            dispersion,
            log_likelihood,
            firth_op,
            barrier_config,
        })
    }

    // ═══════════════════════════════════════════════════════════════════════════
    //  Unified inner-solution assembly
    // ═══════════════════════════════════════════════════════════════════════════

    /// Build penalty coordinates from canonical penalties.
    pub(crate) fn build_penalty_coords(&self) -> Vec<super::reml_outer_engine::PenaltyCoordinate> {
        self.canonical_penalties
            .iter()
            .map(|cp| cp.to_penalty_coordinate())
            .collect()
    }

    /// The penalized inner KKT residual `r = ∇_β L_pen(β̂)` at the accepted
    /// P-IRLS iterate, in the STABLE/TRANSFORMED coefficient basis, for engaging
    /// the inner-KKT envelope correction `Ṽ = V − ½·rᵀH⁻¹r` on design-moving
    /// outer paths (ψ/anisotropy and flexible-link coordinates).
    ///
    /// The correction is engaged UNCONDITIONALLY whenever the residual is
    /// well-defined — it is the exact second-order value/gradient at the
    /// Newton-refined mode `β* = β̂ − H⁻¹r`, and it vanishes as `r → 0`, so a
    /// fully-converged inner solve is unchanged while a β̂ certified at a finite
    /// inner KKT tolerance gets the stationary-mode gradient the raw β̂
    /// silently misreports. There is deliberately NO relative-residual gate: a
    /// threshold that suppressed the correction above some tolerance would
    /// silently present a non-stationary iterate as exact-KKT to the outer
    /// evaluator (gam#2062), which is exactly the failure this fix removes.
    ///
    /// Returns `None` (presenting exact-KKT, as before) only when the correction
    /// is genuinely inapplicable:
    ///   * Firth bias reduction is active — the penalized Hessian is a
    ///     reduced-rank Jeffreys-identifiable pseudo-object carrying the Firth
    ///     score; that correction needs the `HardPseudo` kernel and is out of
    ///     scope here (tracked separately as gam#1821);
    ///   * the stored residual is empty or non-finite.
    fn standard_inner_kkt_residual_transformed(
        &self,
        pirls_result: &PirlsResult,
        firth_active: bool,
    ) -> Option<Array1<f64>> {
        if firth_active {
            return None;
        }
        let r = &pirls_result.penalized_gradient_transformed;
        if r.is_empty() || r.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(r.clone())
    }

    /// The constraint system and KKT gradient the constrained Laplace term reads on the standard
    /// route (gam#2765).
    ///
    /// A shape- or box-constrained inner solve converges to a KKT point of
    /// `F(β) = −ℓ(β) + ½βᵀS_λβ` on `Aβ ≥ b`, so `∇F(β̂) = A_actᵀμ` up to the residual the
    /// inner certificate measures, and [`PirlsResult::penalized_gradient_transformed`] is exactly
    /// that vector — `Sβ̂ − ∇ℓ(β̂)` — in the same transformed frame `A`, `b` and `β̂` live in.
    ///
    /// The term reads the WHOLE system, not the active face. That is the point: the face
    /// determinant `½log|ZᵀMZ|` is taken over a space whose DIMENSION moves with the active set,
    /// so the criterion drops by that dimension's own log-eigenvalue at every face change, while
    /// `L = ½ln|M| + C` names no active set at all (gam#3234).
    ///
    /// `None` exactly where [`Self::prices_constrained_laplace`] says the term does not describe
    /// this criterion, and a non-finite or mis-shaped gradient is refused rather than dropped: a
    /// silently absent term is the discontinuity this removes.
    ///
    /// Under Firth bias reduction this gradient is still the right vector: P-IRLS folds the
    /// Jeffreys score into its working response, so the stored residual is `∇E` for
    /// `E = −ℓ + ½βᵀS_λβ − Φ`, and the evaluation bundle subtracts `H_φ` from the precision, so
    /// the pair the term reads describes one objective
    /// (`the_firth_inner_gradient_carries_the_jeffreys_score_2765`).
    ///
    /// At profiled Gaussian dispersion the integral is `∫_{Aβ ≥ b} exp(−E(β)/φ̂)`, so the term
    /// is priced on the posterior `φ̂` describes and the scale travels on the input (gam#3234).
    /// It is read through the same [`profiled_gaussian_scale`] the criterion's own
    /// `½ν·log(2πφ̂)` reads, from the same four quantities, so the two cannot disagree.
    fn standard_cone_normalizer_input(
        &self,
        pirls_result: &PirlsResult,
        ctx: &DerivativeContext,
        nullspace_dim: f64,
    ) -> Result<
        Option<std::sync::Arc<super::reml_outer_engine::ConeNormalizerInput>>,
        EstimationError,
    > {
        if !self.prices_constrained_laplace(pirls_result) {
            return Ok(None);
        }
        let lin = pirls_result
            .linear_constraints_transformed
            .as_ref()
            .ok_or_else(|| {
                EstimationError::InvalidInput(
                    "the constrained Laplace term was selected for a fit that declares no linear \
                     inequality rows (gam#2765)"
                        .to_string(),
                )
            })?;
        let gradient = &pirls_result.penalized_gradient_transformed;
        if gradient.len() != lin.a.ncols() || gradient.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_estim!(
                "the constrained Laplace term reads the inner KKT gradient over {} coefficients; \
                 the converged penalized gradient has {} entries and {} of them are non-finite \
                 (gam#2765)",
                lin.a.ncols(),
                gradient.len(),
                gradient.iter().filter(|value| !value.is_finite()).count()
            );
        }
        let profiled_scale = match ctx.dispersion {
            super::reml_outer_engine::DispersionHandling::ProfiledGaussian => Some(
                super::reml_outer_engine::profiled_gaussian_scale(
                    ctx.log_likelihood,
                    pirls_result.stable_penalty_term,
                    self.positive_weight_observation_count(),
                    nullspace_dim,
                    self.gaussian_dp_floor_scale(),
                )
                .map_err(EstimationError::InvalidInput)?
                .scale,
            ),
            super::reml_outer_engine::DispersionHandling::Fixed { .. } => None,
        };
        Ok(Some(std::sync::Arc::new(
            super::reml_outer_engine::ConeNormalizerInput {
                rows: lin.a.clone(),
                bounds: lin.b.clone(),
                gradient: gradient.clone(),
                // The active geometry is resolved once, by the unified evaluator, which installs
                // the tangent-projected mode response and the matching `ġ = M_true β̂̇ + ∂_θ∇F`
                // from the same `Z`. Publishing a motion here would be a second reading of it.
                gradient_motion: super::reml_outer_engine::ConeGradientMotion::Stationary,
                // On the standard route `A` and `b` are the fit's own
                // `PirlsResult::linear_constraints_transformed`, fixed for the fit, so no outer
                // coordinate moves them (gam#3171).
                constraint_motion: None,
                profiled_scale,
            },
        )))
    }

    /// Frame-mapped inner KKT residual for the ORIGINAL-basis assembly builders
    /// (`build_dense_original_assembly`, `build_sparse_assembly`). The stored
    /// residual lives in the transformed frame; the penalized score rotates with
    /// the orthogonal reparameterization exactly as `β` does (`β_o = Qs·β_t`),
    /// so `r_o = Qs·r_t`. These builders are only reached on the unconstrained
    /// QS frame, so there is no active-constraint normal component to strip.
    fn inner_kkt_residual_original_basis(
        &self,
        pirls_result: &PirlsResult,
        firth_active: bool,
    ) -> Option<crate::model_types::ProjectedKktResidual> {
        let r_t = self.standard_inner_kkt_residual_transformed(pirls_result, firth_active)?;
        let r_o = match pirls_result.coordinate_frame {
            pirls::PirlsCoordinateFrame::OriginalSparseNative => r_t,
            pirls::PirlsCoordinateFrame::TransformedQs => pirls_result.reparam_result.qs.dot(&r_t),
        };
        // The original-basis builders are reached only on the unconstrained QS
        // frame (see this function's doc and `build_auto_assembly`'s routing),
        // so no direction was removed and the free subspace is the whole
        // coefficient space. Record that rather than leaving `free_rank = None`.
        let free_rank = r_o.len();
        Some(
            crate::model_types::ProjectedKktResidual::from_active_projected(r_o)
                .with_free_rank(free_rank),
        )
    }

    /// Pack a `DerivativeContext` plus backend-specific pieces into an
    /// `InnerAssembly`. All three assembly builders (`build_dense_assembly`,
    /// `build_sparse_assembly`, `build_dense_original_assembly`) delegate
    /// here to avoid repeating the 18-field struct literal.
    /// The inner residual an assembly presents to the unified evaluator (#2954).
    ///
    /// `populate` says whether the evaluator applies the inner-KKT envelope
    /// correction; without it the assembly presents exact KKT and the value is
    /// the raw criterion at `β̂`. An armed certificate capture is handed the
    /// residual either way, so the certificate's band can charge the error the
    /// inner mode leaves in `V` where this assembly declines to correct it: the
    /// normal-equation residual of a direct Gaussian-identity solve, or the
    /// iterative inner Newton's own final penalized gradient.
    fn presented_inner_kkt_residual(
        &self,
        residual: Option<crate::model_types::ProjectedKktResidual>,
        populate: bool,
    ) -> Option<crate::model_types::ProjectedKktResidual> {
        if let Some(residual) = residual.as_ref() {
            let source = if self.gaussian_fixed_cache_eligible() {
                crate::estimate::outer_eval_capture::InnerResidualSource::NormalEquations
            } else {
                crate::estimate::outer_eval_capture::InnerResidualSource::InnerGradient
            };
            crate::estimate::outer_eval_capture::stash_certificate_band_residual(
                residual.clone(),
                source,
            );
        }
        residual.filter(|_| populate)
    }

    pub(crate) fn finish_assembly(
        &self,
        pirls_result: &PirlsResult,
        ctx: DerivativeContext,
        hessian_op: std::sync::Arc<dyn super::reml_outer_engine::HessianFactorization>,
        beta: Array1<f64>,
        penalty_logdet: super::reml_outer_engine::PenaltyLogdetDerivs,
        penalty_rank: usize,
        nullspace_dim: f64,
        hessian_logdet_correction: f64,
        penalty_subspace_trace: Option<
            std::sync::Arc<super::reml_outer_engine::PenaltySubspaceTrace>,
        >,
        free_basis: Option<&Array2<f64>>,
        inner_kkt_residual: Option<crate::model_types::ProjectedKktResidual>,
        cone_normalizer: Option<std::sync::Arc<super::reml_outer_engine::ConeNormalizerInput>>,
    ) -> Result<super::assembly::InnerAssembly<'static>, EstimationError> {
        // When a linear-inequality active set reduces the inner solve to the
        // free subspace `β = z β_f`, the penalty coordinates must be restricted
        // onto the same subspace so each `coord.dim()` matches the reduced
        // `beta.len()` that `InnerSolutionBuilder::build` asserts. The Hessian
        // operator and `e_for_logdet` are already projected by the caller; this
        // moves the penalty roots in lockstep (`R_k → R_k z`). The face is
        // affine — every point on it is `z β_f + (I − z zᵀ) β̂`, and the
        // off-face part is non-zero whenever an active constraint has a
        // non-zero right-hand side — so each restricted coordinate also carries
        // the root-space offset `R_k(μ_k − (I − z zᵀ) β̂)`, read at the converged
        // face point `β̂_transformed`. Without it the reduced shifted score is
        // `zᵀS_k z (β_f − zᵀμ_k)` instead of `zᵀS_k(β̂ − μ_k)` and the outer
        // ρ-gradient disagrees with the value (gam#4170).
        //
        // Frame consistency (#509 second face): the free basis `z`, the
        // projected Hessian `ZᵀHZ`, the projected design `XZ`, and the reduced
        // `β = Zᵀβ_transformed` all live in the TRANSFORMED (post-Qs / post
        // box-reparam `T`) PIRLS frame. The penalty coordinates feed the inner
        // penalty quadratic `½βᵀS_kβ` and the IFT mode-response RHS `S_kβ`, so
        // they must live in that same transformed frame; otherwise a
        // non-orthogonal reparameterization (cumulative-sum `T` and the
        // stabilizing `Qs` for a monotone box-reparam smooth) desyncs the outer
        // gradient from the cost (analytic ≠ central-difference) and the Arc
        // trust-region rejects every step. `build_penalty_coords()` returns the
        // ORIGINAL-frame (pre-Qs) roots; under an active set, read the
        // TRANSFORMED-frame `ReparamResult::applied_penalties` instead (the same
        // per-component penalties the projected `log|S|₊` derivatives read). When `Qs = I` (no reparameterization) the two frames coincide,
        // so this is a no-op for the ordinary active-set paths.
        //
        // Null-split consistency (#2454). The reparameterization splits the
        // coefficient space into a LAMBDA-INVARIANT penalized subspace and its
        // complement `U_⊥` (`reparam_result.u_truncated`, transformed frame),
        // and rebuilds the penalty the criterion applies as
        // `S̃(λ) = E(λ)ᵀE(λ)` on the penalized subspace ALONE. The inner solve,
        // `H`, `log|S|₊` and the criterion VALUE all use `S̃`. The per-block
        // canonical `S_k`, whose own root rank can EXCEED the split's penalized
        // rank, therefore describes a different penalty — and every outer
        // derivative channel reads these coordinates. Project them onto the
        // same subspace so `Σ_k λ_k S̃_k = S̃` holds exactly and, `Π` being
        // λ-invariant, `∂S̃/∂ρ_k = λ_k S̃_k` with no approximation. Without
        // this the penalty quadratic charges `β̂`'s energy in the discarded
        // directions — energy the criterion never paid — and `∂/∂ρ_k`
        // multiplies it by `λ_k`, contaminating the outer gradient with an
        // additive `c·λ` that is invisible at `‖ρ‖ ≤ 1` and sign-flips it a
        // dozen e-folds up. A no-op when the split declares nothing null.
        let null_split = pirls_result.reparam_result.null_split();
        // gam#2765: a constrained mode pricing the constrained Laplace term keeps the FULL
        // coefficient space, so it has no free basis to project onto — but it is assembled in
        // the transformed frame all the same, beside `β̂_transformed`, the transformed Hessian
        // and the transformed constraint rows. The penalty coordinates are therefore read from
        // the reparameterization exactly as the face-reduced branch reads them, and only the
        // projection onto `z` is the face's own.
        let transformed_frame = free_basis.is_some() || cone_normalizer.is_some();
        let penalty_coords = if transformed_frame {
            let face_point = pirls_result.beta_transformed.as_ref().view();
            let onto_face = |coord: super::reml_outer_engine::PenaltyCoordinate| match free_basis {
                Some(z) => coord.project_into_subspace(z, face_point),
                None => coord,
            };
            let original_coords = self.build_penalty_coords();
            if pirls_result.reparam_result.canonical_transformed.len() == original_coords.len() {
                pirls_result
                    .reparam_result
                    .applied_penalties()
                    .map_err(|error| {
                        EstimationError::LayoutError(format!(
                            "reading the constrained fit's penalty coordinates in the \
                             reparameterization's penalized subspace failed: {error}"
                        ))
                    })?
                    .iter()
                    .map(|cp| onto_face(cp.to_penalty_coordinate()))
                    .collect()
            } else {
                original_coords
                    .iter()
                    .map(|coord| {
                        onto_face(null_split.project_coordinate(coord, PenaltyFrame::Original))
                    })
                    .collect()
            }
        } else {
            self.build_penalty_coords()
                .iter()
                .map(|coord| null_split.project_coordinate(coord, PenaltyFrame::Original))
                .collect()
        };
        if crate::estimate::outer_eval_capture::rho_outer_audit_enabled() {
            let transformed = &pirls_result.reparam_result.canonical_transformed;
            let original = self.build_penalty_coords();
            let quad = |coord: &super::reml_outer_engine::PenaltyCoordinate| {
                if coord.dim() == beta.len() {
                    coord.shifted_quadratic(&beta, 1.0)
                } else {
                    f64::NAN
                }
            };
            let qs = &pirls_result.reparam_result.qs;
            let qs_deviation = if qs.nrows() == qs.ncols() {
                (0..qs.nrows())
                    .flat_map(|i| (0..qs.ncols()).map(move |j| (i, j)))
                    .map(|(i, j)| (qs[[i, j]] - if i == j { 1.0 } else { 0.0 }).abs())
                    .fold(0.0_f64, f64::max)
            } else {
                f64::NAN
            };
            let st = &pirls_result.reparam_result.s_transformed;
            let et = &pirls_result.reparam_result.e_transformed;
            let rotated = if qs.ncols() == beta.len() && qs.nrows() == beta.len() {
                qs.t().dot(&beta)
            } else {
                beta.clone()
            };
            let sq = |m: &ndarray::Array2<f64>, v: &Array1<f64>| -> f64 {
                if m.ncols() == v.len() {
                    v.dot(&m.dot(v))
                } else {
                    f64::NAN
                }
            };
            let esq = |m: &ndarray::Array2<f64>, v: &Array1<f64>| -> f64 {
                if m.ncols() == v.len() {
                    let mv = m.dot(v);
                    mv.dot(&mv)
                } else {
                    f64::NAN
                }
            };
            let u_perp = &pirls_result.reparam_result.u_truncated;
            let (beta_null_energy, projected_beta) = if u_perp.nrows() == rotated.len() {
                let coeffs = u_perp.t().dot(&rotated);
                (coeffs.dot(&coeffs), &rotated - &u_perp.dot(&coeffs))
            } else {
                (f64::NAN, rotated.clone())
            };
            crate::estimate::outer_eval_capture::record_rho_penalty_frame(
                crate::estimate::outer_eval_capture::PenaltyFrameAudit {
                    p: beta.len(),
                    e_rows: et.nrows(),
                    null_dim: u_perp.ncols(),
                    beta_null_energy,
                    coordinate_frame: match pirls_result.coordinate_frame {
                        pirls::PirlsCoordinateFrame::OriginalSparseNative => "OriginalSparseNative",
                        pirls::PirlsCoordinateFrame::TransformedQs => "TransformedQs",
                    },
                    s_transformed_quadratic: sq(st, &beta),
                    s_transformed_quadratic_rotated: sq(st, &rotated),
                    e_transformed_quadratic: esq(et, &beta),
                    e_transformed_quadratic_rotated: esq(et, &rotated),
                    stable_penalty_term: pirls_result.stable_penalty_term,
                    original_frame_blocks: original.iter().map(quad).collect(),
                    transformed_frame_blocks: transformed
                        .iter()
                        .map(|cp| {
                            let coord = cp.to_penalty_coordinate();
                            if coord.dim() == rotated.len() {
                                coord.shifted_quadratic(&rotated, 1.0)
                            } else {
                                f64::NAN
                            }
                        })
                        .collect(),
                    projected_frame_blocks: transformed
                        .iter()
                        .map(|cp| {
                            let coord = cp.to_penalty_coordinate();
                            if coord.dim() == projected_beta.len() {
                                coord.shifted_quadratic(&projected_beta, 1.0)
                            } else {
                                f64::NAN
                            }
                        })
                        .collect(),
                    qs_deviation_from_identity: qs_deviation,
                    // The rank the criterion's `log|S(λ)|₊` actually ranges over —
                    // the pseudo-logdet's own count — not `beta.len() − nullspace_dim`,
                    // which subtracted a null dimension measured on `H`'s frame from a
                    // coefficient length in another frame and reported a rank the
                    // criterion never charged (gam#2454: `logdet_rank = 10` beside a
                    // `log|S|₊` growing at exactly 9 per unit ρ).
                    penalty_logdet_rank: penalty_rank,
                    penalty_logdet_value: penalty_logdet.value,
                },
            );
        }
        Ok(super::assembly::InnerAssembly {
            // The single-eta GLM lane prices its logdet on the same operator its
            // inner solve converged against, so the mode response has nothing to
            // separate from (#2612).
            mode_response_op: None,
            log_likelihood: ctx.log_likelihood,
            penalty_quadratic: pirls_result.stable_penalty_term,
            beta,
            // Effective sample size for the REML/LAML criterion. A prior weight
            // of exactly 0 makes a row contribute nothing to any weighted
            // cross-product (XᵀWX, XᵀWy) or to the weighted deviance, so it is
            // statistically equivalent to an absent row. The ONLY channel left
            // by which it could still perturb λ selection / EDF / dispersion is
            // the explicit observation count `n` that enters the profiled-scale
            // denominator `(n − M_p)` and the `(n−M_p)/2·log(2πφ̂)` REML term.
            // Counting zero-weight rows there puts a deviance numerator that
            // already excludes them over a denominator that does not, biasing φ̂
            // low, shifting the selected λ, and shrinking every SE. Use the
            // count of positive-weight rows (R's `n.ok = nobs − Σ[w==0]`, mgcv's
            // dropped zero-weight observations) — identical to the effective `n`
            // estimate.rs uses for the dispersion denominator (#584). With no
            // weights / all weights 1 this equals `self.y.len()`.
            n_observations: self.positive_weight_observation_count(),
            hessian_op,
            penalty_coords,
            penalty_logdet,
            dispersion: ctx.dispersion,
            rho_curvature_scale: 1.0,
            // EFS must see the prior the deterministic criterion actually
            // evaluates. In particular, an unset `Flat` coordinate stays flat;
            // the proper PC prior derived for posterior sampling must never
            // leak into a fitting update.
            rho_prior: self.rho_prior.clone(),
            hessian_logdet_correction,
            penalty_subspace_trace,
            deriv_provider: Some(ctx.deriv_provider),
            firth: ctx
                .firth_op
                .map(crate::estimate::reml::reml_outer_engine::ExactJeffreysTerm::new),
            nullspace_dim: Some(nullspace_dim),
            barrier_config: ctx.barrier_config,
            ext_coords: Vec::new(),
            ext_coord_pair_fn: None,
            rho_ext_pair_fn: None,
            fixed_drift_deriv: None,
            contracted_psi_second_order: None,
            kkt_residual: inner_kkt_residual,
            // The mode response of a constrained mode lives in the tangent of the active face.
            // The unified evaluator builds that response from this block and reads the same
            // geometry for the motion `ġ = M_true β̂̇ + ∂_θ∇F` of the gradient the constrained
            // Laplace term prices (gam#2765). It is recorded only where the term is priced: the
            // face-reduced criterion already carries the active geometry in its own basis.
            active_constraints: cone_normalizer.as_ref().and_then(|_| {
                let lin = pirls_result.linear_constraints_transformed.as_ref()?;
                let face =
                    crate::active_set::active_face(pirls_result.beta_transformed.as_ref(), lin)?;
                if face.active_idx.is_empty() {
                    return None;
                }
                Some(std::sync::Arc::new(
                    crate::model_types::ActiveLinearConstraintBlock { a: face.a_active },
                ))
            }),
            cone_normalizer,
        })
    }

    /// Build an `InnerAssembly` using the dense-transformed backend.
    ///
    /// Shared ingredient builder for all dense-spectral evaluation paths
    /// (normal, ext-coord, and EFS). Callers may set `ext_coords` and pair
    /// functions on the returned assembly before passing it to
    /// `assemble_and_evaluate` or `assemble_and_evaluate_efs`.
    pub(crate) fn build_dense_assembly(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
        force_spectral_logdet: bool,
        populate_inner_kkt: bool,
    ) -> Result<super::assembly::InnerAssembly<'static>, EstimationError> {
        use super::reml_outer_engine::{DenseCholeskyOperator, DenseSpectralOperator};
        use std::borrow::Cow;

        let pirls_result = bundle.pirls_result.as_ref();

        // gam#2765: one rule for one quantity. Where the constrained Laplace term prices the
        // criterion, the criterion is the full-space `L = ½ln|M| + C`, so there is no face to
        // reduce onto; where it does not, the face determinant stays exactly as it is. The term
        // itself is built below, once the derivative context names the dispersion its posterior
        // is priced at.
        let prices_cone = self.prices_constrained_laplace(pirls_result);
        let free_basis_opt = self.criterion_free_basis(pirls_result);
        let (h_for_operator, e_for_logdet) = if let Some(z) = free_basis_opt.as_ref() {
            (
                Cow::Owned(Self::projectwith_basis(bundle.h_total.as_ref(), z)),
                Cow::Owned(pirls_result.reparam_result.e_transformed.dot(z)),
            )
        } else {
            (
                Cow::Borrowed(bundle.h_total.as_ref()),
                Cow::Borrowed(&pirls_result.reparam_result.e_transformed),
            )
        };

        // Firth uses the exact pseudodeterminant on the union of likelihood
        // and penalty spans. Its rank must be determined BEFORE λ scales the
        // Hessian: a relative Hessian cutoff deletes identifiable weaker
        // smooth blocks and leaves the spurious −rank(S_k)/2 score (#2835).
        // The operator below receives that structural rank and uses exact
        // kernels; every other fit is priced on H's identified subspace at its
        // rounding band (#2901 V22).
        let structural_rank = bundle
            .firth_dense_operator
            .as_ref()
            .map(|firth| {
                let likelihood_basis = free_basis_opt
                    .as_ref()
                    .map_or_else(|| firth.q_basis.clone(), |z| z.t().dot(&firth.q_basis));
                firth_penalized_structural_rank(&likelihood_basis, e_for_logdet.as_ref())
            })
            .transpose()?;

        let c_nontrivial = pirls_result.solve_c_nontrivial;

        // The Hessian-side kernel is intrinsic to H_pen (#901) and does not
        // need `range(S_+)`. The penalty rank bounds H's identified rank
        // below, so it is computed before the Hessian operator.
        let (penalty_rank, penalty_logdet) = self.dense_penalty_logdet_derivs(
            rho,
            e_for_logdet.as_ref(),
            &[],
            bundle,
            mode,
            free_basis_opt.as_ref(),
        )?;

        // For ValueOnly evaluations on the SPD fast path (no Firth, no hard
        // linear constraints), use a Cholesky-backed operator.  LLT costs
        // O(p³/3) versus the O(9·p³) full eigendecomposition, giving a
        // multi-× speedup per line-search probe.  ValueOnly returns before
        // any gradient trace call, so the operator only needs to serve
        // `logdet()` and `solve()`/`solve_multi()` — both provided by LLT.
        //
        // The LLT prices the exact `Σ ln σ_j`; every derivative lane prices
        // `log|H|₊` on H's identified subspace. The certificate holds the
        // factorization error `2γ_p‖H‖_F‖H⁻¹‖_F` inside the value envelope
        // `√ε·max(|log|H||, 1)`, which bounds `κ(H)` far below `1/(pε)`: every
        // eigenvalue clears the rounding band, so the two scalars coincide.
        //
        // c-nontrivial fits and design-moving ψ coordinates
        // (`force_spectral_logdet`, #1376) stay on the spectral path even for
        // value-only probes (#901).
        // A spectral operator priced on the full transformed frame publishes its
        // rank decision (#2959 D1). One priced on an active-constraint face's
        // free basis does not: its matrix is the face's projection, whose rank
        // the identified-rank certificate does not evaluate.
        // gam#2765: where the constrained Laplace term prices the criterion, this operator is
        // `M`, which the assembly demotes to the mode-response system and replaces by `Λ` as the
        // criterion's log-determinant operator. Its identified rank is then not the rank the
        // criterion charges, so it is not published as one.
        let publish_spectral = |operator: std::sync::Arc<DenseSpectralOperator>| {
            if free_basis_opt.is_none() && !prices_cone {
                bundle.publish_criterion_rank_decision(|| super::CriterionRankDecision {
                    predicate: if structural_rank.is_some() {
                        super::CriterionRankPredicate::StructuralRank
                    } else {
                        super::CriterionRankPredicate::IdentifiedSubspace
                    },
                    frame: super::CriterionFrame::Transformed,
                    penalty_rank,
                    hessian: std::sync::Arc::clone(&bundle.h_total),
                    operator: std::sync::Arc::clone(&operator),
                });
            }
            operator
        };
        let hessian_op: std::sync::Arc<dyn super::reml_outer_engine::HessianFactorization> = if mode
            == super::reml_outer_engine::EvalMode::ValueOnly
            && structural_rank.is_none()
            && free_basis_opt.is_none()
            && !c_nontrivial
            && !force_spectral_logdet
        {
            match DenseCholeskyOperator::from_spd_with_logdet_agreement(
                h_for_operator.as_ref(),
            ) {
                Ok(chol_op) => std::sync::Arc::new(chol_op),
                Err(_) => publish_spectral(std::sync::Arc::new(
                    DenseSpectralOperator::from_symmetric_on_identified_subspace(
                        h_for_operator.as_ref(),
                        penalty_rank,
                    )
                    .map_err(|e| {
                        EstimationError::InvalidInput(format!(
                            "DenseSpectralOperator from PIRLS Hessian: {e}"
                        ))
                    })?,
                )),
            }
        } else {
            publish_spectral(std::sync::Arc::new(
                if let Some(rank) = structural_rank {
                    DenseSpectralOperator::from_symmetric_with_structural_rank(
                        h_for_operator.as_ref(),
                        rank,
                    )
                } else {
                    DenseSpectralOperator::from_symmetric_on_identified_subspace(
                        h_for_operator.as_ref(),
                        penalty_rank,
                    )
                }
                .map_err(|e| {
                    EstimationError::InvalidInput(format!(
                        "DenseSpectralOperator from PIRLS Hessian: {e}"
                    ))
                })?,
            ))
        };

        let beta = if let Some(z) = free_basis_opt.as_ref() {
            z.t().dot(pirls_result.beta_transformed.as_ref())
        } else {
            pirls_result.beta_transformed.as_ref().clone()
        };

        let nullspace_dim = h_for_operator.ncols().saturating_sub(penalty_rank) as f64;

        // `log|H|₊`, its gradient and cross traces and the `H⁺` solves are all
        // projections of the one operator above, exact on H's identified
        // subspace, so no pseudo-logdet correction and no separate `H_pen⁺`
        // kernel is installed (#901, #2765, #2901 V22). Canonical Gaussian is
        // no exception: its fit was solved on the same subspace.
        let hessian_logdet_correction = 0.0_f64;

        // #1271 diagnostic: dump the REML logdet internals at every dense
        // evaluation so the rank/logdet mechanism is visible in the test log.
        // Pure logging — no numeric behavior change. Routed through `log::debug!`
        // so it is harmless in production (default off) and captured by a
        // test-installed logger in the #1271 probe.
        if log::log_enabled!(log::Level::Debug) {
            use faer::Side;
            use gam_linalg::faer_ndarray::FaerEigh;
            let h_logdet = hessian_op.logdet();
            let (h_above_one, h_min, h_max) = match h_for_operator.as_ref().eigh(Side::Lower) {
                Ok((evals, _)) => {
                    let above = evals.iter().filter(|&&s| s > 1.0).count();
                    let mn = evals.iter().copied().fold(f64::INFINITY, f64::min);
                    let mx = evals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    (above as i64, mn, mx)
                }
                Err(_) => (-1, f64::NAN, f64::NAN),
            };
            let rho_str = rho
                .iter()
                .map(|r| format!("{r:.4}"))
                .collect::<Vec<_>>()
                .join(",");
            let lam_str = rho
                .iter()
                .map(|r| format!("{:.3e}", r.exp()))
                .collect::<Vec<_>>()
                .join(",");
            log::debug!(
                "[#1271-diag] p={p} penalty_rank={pr} nullspace_dim={nd} \
                 logS={ls:.6} logH={lh:.6} half_diff={hd:.6} \
                 h_above1={ha} h_min={hmin:.3e} h_max={hmax:.3e} \
                 rho=[{rho_str}] lambda=[{lam_str}]",
                p = h_for_operator.ncols(),
                pr = penalty_rank,
                nd = nullspace_dim,
                ls = penalty_logdet.value,
                lh = h_logdet,
                hd = 0.5 * (h_logdet - penalty_logdet.value),
                ha = h_above_one,
                hmin = h_min,
                hmax = h_max,
            );
        }

        let ctx =
            self.build_dense_derivative_context(pirls_result, bundle, &free_basis_opt, true)?;
        let cone_normalizer =
            self.standard_cone_normalizer_input(pirls_result, &ctx, nullspace_dim)?;
        // Inner-KKT envelope residual (transformed frame). Only the
        // unconstrained branch maps a raw transformed residual directly onto the
        // Hessian operator; under an active-set free basis the stationarity
        // vector additionally carries a constraint-normal (Lagrange multiplier)
        // component this standard path does not strip, so present exact-KKT
        // there (unchanged behaviour) rather than a mis-projected residual.
        //
        // gam#2765: a constrained mode pricing the constrained Laplace term has no free basis
        // either, but its stationarity vector is `A_actᵀμ + r` — the term reads that whole
        // vector as the KKT gradient, and the envelope correction `−½rᵀH⁻¹r` would charge the
        // multiplier as if it were a convergence residual. Present exact KKT there, as the
        // face-reduced branch already does.
        let presented = populate_inner_kkt
            || crate::estimate::outer_eval_capture::certificate_parts_capture_enabled();
        let inner_kkt_residual =
            if presented && free_basis_opt.is_none() && cone_normalizer.is_none() {
                self.standard_inner_kkt_residual_transformed(
                    pirls_result,
                    bundle.firth_dense_operator.is_some(),
                )
                // Guarded by the two conditions directly above: this arm runs only with an empty
                // active set, so the free subspace is the whole coefficient space.
                .map(|r| {
                    let free_rank = r.len();
                    crate::model_types::ProjectedKktResidual::from_active_projected(r)
                        .with_free_rank(free_rank)
                })
            } else {
                None
            };
        let inner_kkt_residual =
            self.presented_inner_kkt_residual(inner_kkt_residual, populate_inner_kkt);
        self.finish_assembly(
            pirls_result,
            ctx,
            hessian_op,
            beta,
            penalty_logdet,
            penalty_rank,
            nullspace_dim,
            hessian_logdet_correction,
            None,
            free_basis_opt.as_ref(),
            inner_kkt_residual,
            cone_normalizer,
        )
    }

    /// Build an `InnerAssembly` using the sparse-exact backend.
    ///
    /// Shared ingredient builder for all sparse Cholesky evaluation paths.
    pub(crate) fn build_sparse_assembly(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
        populate_inner_kkt: bool,
    ) -> Result<super::assembly::InnerAssembly<'static>, EstimationError> {
        use super::reml_outer_engine::{
            HessianFactorization, PenaltyLogdetDerivs, SparseCholeskyOperator,
        };
        let sparse = bundle.sparse_exact.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput("missing sparse exact evaluation payload".to_string())
        })?;
        let pirls_result = bundle.pirls_result.as_ref();

        let beta = self.sparse_exact_beta_original(pirls_result);
        let p_dim = beta.len();
        let hessian_op: std::sync::Arc<dyn HessianFactorization> = {
            let mut op = SparseCholeskyOperator::new(sparse.factor.clone(), sparse.logdet_h, p_dim);
            if let Some(ref taka) = sparse.takahashi {
                op = op.with_takahashi(taka.clone());
            }
            op = op.with_hessian(sparse.hessian.clone());
            std::sync::Arc::new(op)
        };

        log::trace!(
            "SparseCholeskyOperator: dim={}, active_rank={}",
            hessian_op.dim(),
            hessian_op.active_rank()
        );

        let nullspace_dim = p_dim.saturating_sub(sparse.penalty_rank) as f64;
        let det2 = if mode == super::reml_outer_engine::EvalMode::ValueGradientHessian {
            let lambdas =
                Array1::from_vec(gam_problem::checked_exp_log_strengths(rho.iter().copied())?);
            let (_, det2) =
                self.structural_penalty_logdet_derivatives_block_local(&lambdas, bundle)?;
            Some(det2)
        } else {
            None
        };
        let penalty_logdet = PenaltyLogdetDerivs {
            value: sparse.logdet_s_pos,
            first: sparse.det1_values.as_ref().clone(),
            second: det2,
        };

        let ctx = self.build_sparse_derivative_context(pirls_result, bundle)?;
        // Sparse-exact `log|H|` is the ordinary Cholesky log determinant of
        //
        //     H(ρ) = X'W(ρ)X + S_λ(ρ),
        //
        // with no stabilization ridge (#2901 V22). Every sparse evaluation
        // assembles that same declared matrix. It attempts one factorization and
        // either returns its exact log determinant or refuses with
        // `HessianNotPositiveDefinite`; the Gershgorin lower bound is diagnostic
        // only and never selects a shift (#2657). So no pseudo-logdet floor or
        // range(S_+) projection correction belongs in this path.
        //
        // This argument makes no claim about n versus p. Sparse-native selection
        // observes sparsity, not n, so a wide system remains eligible. A
        // rank-deficient sparse H has no Cholesky factor and is refused.
        // Sparse-exact assembles β and H in the original basis (see `beta =
        // sparse_exact_beta_original`), so the envelope residual is mapped to
        // that basis. Sparse-native fits are unconstrained on this path.
        let presented = populate_inner_kkt
            || crate::estimate::outer_eval_capture::certificate_parts_capture_enabled();
        let inner_kkt_residual = if presented {
            self.inner_kkt_residual_original_basis(
                pirls_result,
                bundle.firth_dense_operator.is_some()
                    || bundle.firth_dense_operator_original.is_some(),
            )
        } else {
            None
        };
        let inner_kkt_residual =
            self.presented_inner_kkt_residual(inner_kkt_residual, populate_inner_kkt);
        self.finish_assembly(
            pirls_result,
            ctx,
            hessian_op,
            beta,
            penalty_logdet,
            sparse.penalty_rank,
            nullspace_dim,
            0.0,
            None,
            None,
            inner_kkt_residual,
            // The sparse-exact backend runs in the original, untransformed frame and assembles
            // no constrained fit; a constrained mode is routed to the dense builder above.
            None,
        )
    }

    /// Build an `InnerAssembly` using the dense original-basis backend.
    ///
    /// Used when QS-transformed coordinates have no active constraints,
    /// allowing us to work in the original basis for better numerical
    /// stability with extended ψ coordinates. TK correction is zeroed
    /// in the assembly and applied post-hoc by `assemble_and_evaluate`.
    pub(crate) fn build_dense_original_assembly(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
        force_spectral_logdet: bool,
        populate_inner_kkt: bool,
    ) -> Result<super::assembly::InnerAssembly<'static>, EstimationError> {
        use super::reml_outer_engine::{DenseSpectralOperator, PseudoLogdetMode};

        let pirls_result = bundle.pirls_result.as_ref();

        let mut h_total_original =
            self.bundle_matrix_in_original_basis(pirls_result, bundle.h_total.as_ref());

        let beta = self.sparse_exact_beta_original(pirls_result);

        // Barrier Hessian diagonal: restore ORIGINAL-basis barrier curvature
        // on `h_total_original`.
        //
        // `prepare_dense_eval_bundle` (runtime.rs:2192-2202) adds
        // `τ · diag(1/Δ_j²)` to `bundle.h_total` IN THE TRANSFORMED BASIS,
        // gated on
        // `barrier_config_from_constraints(pirls_result
        //  .linear_constraints_transformed)`.  That gate only accepts
        // simple-bound rows (exactly one nonzero = 1.0 in the transformed
        // constraint matrix).  `build_transformed_lower_bound_constraints`
        // / `build_transformed_linear_constraints` rotate each original
        // simple bound `e_jᵀ β_o ≥ b` into `qs.row(j)ᵀ β_t ≥ b`; for
        // non-trivial `Qs` that row is dense, so the transformed-basis
        // gate typically returns `None` and no barrier is added to
        // `bundle.h_total`.  The edge case where it DOES fire is when
        // `qs.row(j)` happens to equal some standard basis vector `e_kᵀ`
        // (Qs permutation-or-identity on that row), and the bundle then
        // carries `τ / (β_t[k] − b)²` at position `[k, k]` in the
        // transformed Hessian.
        //
        // After `bundle_matrix_in_original_basis` rotates by `Qs · ... ·
        //  Qsᵀ`, any such transformed diagonal increment becomes `Qs ·
        //  diag(τ/Δ_t²) · Qsᵀ` in the original basis — which is a
        // DIFFERENT matrix than the correct original-basis barrier
        // `τ · diag(1/Δ_o²)` at the original simple-bound indices.  Even
        // in the identity-preserving edge case, double-adding is wrong.
        //
        // Clean invariant: strip the rotated transformed-basis barrier
        // first, then apply the ORIGINAL-basis barrier directly.  The
        // transformed-basis barrier is reproducible: we can rebuild its
        // `BarrierConfig` from `pirls_result.linear_constraints_
        //  transformed` and its β from `pirls_result.beta_transformed`,
        // rotate the resulting diagonal up into the original basis via
        // `Qs · D · Qsᵀ`, and subtract it.  Then add the correct
        // `τ · diag_o(1/Δ_o²)` using `self.linear_constraints` and
        // `β_original`.
        //
        // This makes `log|H|`, its ρ-gradient (`trace_logdet_gradient(
        //  dH/dρ)` in unified.rs), and the `barrier_cost` added at
        // unified.rs:3106-3112 all derive from the same penalized
        // Hessian surface `X'WX + S − H_φ + τ·diag_o(1/Δ_o²)`, which
        // the `BarrierDerivativeProvider` at unified.rs:3133-3150
        // differentiates in the original basis via
        // `self.linear_constraints`-derived config.
        let transformed_barrier_to_strip = pirls_result
            .linear_constraints_transformed
            .as_ref()
            .and_then(Self::barrier_config_from_constraints);
        if let Some(ref barrier_cfg_t) = transformed_barrier_to_strip {
            let mut diag_trans = Array2::<f64>::zeros((beta.len(), beta.len()));
            let beta_t = pirls_result.beta_transformed.as_ref();
            match barrier_cfg_t.add_barrier_hessian_diagonal(&mut diag_trans, beta_t) {
                Ok(()) => {
                    let qs = &pirls_result.reparam_result.qs;
                    // diag_orig_form = Qs · diag_trans · Qsᵀ — the rotated
                    // form of whatever transformed barrier already sits in
                    // bundle.h_total.
                    let tmp = qs.dot(&diag_trans);
                    let rotated = tmp.dot(&qs.t());
                    h_total_original -= &rotated;
                }
                Err(e) => {
                    log::debug!(
                        "Transformed-basis barrier-diagonal reconstruction failed ({e}); \
                         leaving bundle Hessian unchanged before adding original-basis barrier"
                    );
                }
            }
        }
        if let Some(barrier_cfg) = self
            .linear_constraints
            .as_ref()
            .and_then(Self::barrier_config_from_constraints)
            && let Err(e) = barrier_cfg.add_barrier_hessian_diagonal(&mut h_total_original, &beta)
        {
            log::debug!(
                "Original-basis barrier Hessian diagonal skipped: {e}; \
                     cost/gradient/logdet consistency may regress on infeasible \
                     candidates (slack ≤ 0).  BFGS line search must maintain \
                     feasibility for the barrier-aware outer objective."
            );
        }

        // Match the transformed assembly's structural-rank Firth operator.
        // A strong penalty changes curvature, never coefficient identifiability.
        let structural_rank = if let Some(firth) = bundle.firth_dense_operator_original.as_ref() {
            let root_original = pirls_result
                .reparam_result
                .e_transformed
                .dot(&pirls_result.reparam_result.qs.t());
            Some(firth_penalized_structural_rank(&firth.q_basis, &root_original)?)
        } else if let Some(firth) = bundle.firth_dense_operator.as_ref() {
            let qs = &pirls_result.reparam_result.qs;
            let root_original = pirls_result.reparam_result.e_transformed.dot(&qs.t());
            Some(firth_penalized_structural_rank(&qs.dot(&firth.q_basis), &root_original)?)
        } else {
            None
        };
        let e_for_logdet = &pirls_result.reparam_result.e_transformed;
        // The Hessian-side kernel is intrinsic to H_pen (#901) and does not
        // consume `range(S_+)`. The penalty rank bounds H's identified rank,
        // so it is computed before the operator.
        let (penalty_rank, penalty_logdet) = self.dense_penalty_logdet_derivs(
            rho,
            e_for_logdet,
            &[],
            bundle,
            mode,
            // Original-basis assembly is only used when there are no active
            // constraints, so no constraint-free projection applies here.
            None,
        )?;

        // All evaluation orders use the spectral operator in this original
        // basis. Unlike `build_dense_assembly`, there is no value-only
        // Cholesky shortcut here (#2834).
        // The root must use the applied split-projected penalties, just as
        // the inner solve and the outer penalty derivatives do (#2834).
        // `reml::laml_logdet` builds the complete operator from this root
        // instead of from the assembled matrix's spectrum, whose error is
        // `O(ε·κ(H))` — the residual noise that stalls the outer line search
        // once one λ has run away. It checks that the root reproduces the
        // caller's `H` to the roundoff of the assembled sum and declines
        // otherwise, so an active-constraint projection or a frame mismatch
        // keeps the assembled value. That roundoff grows with λ and can hide a
        // Jeffreys term, so a Firth fit does not ask for the root.
        let root_lambdas: Vec<f64> = gam_problem::checked_exp_log_strengths(rho.iter().copied())?;
        let root_penalties = bundle.applied_canonical_penalties(&self.canonical_penalties)?;
        let root_inputs = super::laml_logdet::HessianRootInputs {
            design: self.x(),
            weights: pirls_result.finalweights.view(),
            penalties: root_penalties.as_slice(),
            lambdas: &root_lambdas,
            data_root: Some(&self.data_root_cache),
        };
        let hessian_op: std::sync::Arc<dyn super::reml_outer_engine::HessianFactorization> = {
            use super::reml_outer_engine::HessianFactorization as _;
            let build_spectral = || -> Result<std::sync::Arc<DenseSpectralOperator>, EstimationError> {
                let assembled = if let Some(rank) = structural_rank {
                    DenseSpectralOperator::from_symmetric_with_structural_rank(
                        &h_total_original,
                        rank,
                    )
                } else {
                    DenseSpectralOperator::from_symmetric_on_identified_subspace(
                        &h_total_original,
                        penalty_rank,
                    )
                };
                let refused = |e: String| {
                    EstimationError::InvalidInput(format!(
                        "DenseSpectralOperator from original-basis PIRLS Hessian: {e}"
                    ))
                };
                let op = match assembled {
                    Ok(op) => op,
                    // `XᵀWX + S_λ` is PSD by construction. When the identified-subspace
                    // route refuses it as materially indefinite, either a term outside
                    // that sum is present or the assembled spectrum carries error beyond
                    // the band it is judged at. A root that reproduces this `H` and
                    // resolves every mode shows it is the second case (gam#2735). A
                    // Firth term lies outside the sum, so a refusal with one present
                    // stands.
                    Err(e) if structural_rank.is_none() => {
                        return bundle
                            .root_scale_hessian_operator
                            .get_or_init(|| {
                                super::laml_logdet::root_scale_hessian_operator_for_refused_assembly(
                                    &root_inputs,
                                    &h_total_original,
                                    PseudoLogdetMode::PositiveDefinite,
                                )
                                .map(std::sync::Arc::new)
                            })
                            .as_ref()
                            .map(std::sync::Arc::clone)
                            .ok_or_else(|| refused(e));
                    }
                    Err(e) => return Err(refused(e)),
                };
                // The root carries `XᵀWX + S_λ` alone. At a large enough λ the Jeffreys
                // curvature fits inside the root's own assembly tolerance, so the root
                // cannot tell that it is missing: a Firth fit keeps the assembled matrix.
                if structural_rank.is_none()
                    && let Some(lift) = op.logdet_regularization_lift()
                    && lift.abs() <= f64::EPSILON.sqrt() * (1.0 + op.logdet().abs())
                    && let Some(exact) = bundle.root_scale_hessian_operator.get_or_init(|| {
                        if super::laml_logdet::assembled_logdet_is_resolved(
                            op.raw_spectrum(),
                            op.logdet(),
                        ) {
                            return None;
                        }
                        super::laml_logdet::root_scale_hessian_operator(
                            &root_inputs,
                            &h_total_original,
                            op.raw_spectrum(),
                            op.logdet(),
                            PseudoLogdetMode::PositiveDefinite,
                        )
                        .map(std::sync::Arc::new)
                    })
                {
                    return Ok(std::sync::Arc::clone(exact));
                }
                Ok(std::sync::Arc::new(op))
            };
            // The scalar objective and its derivatives must be projections of
            // one numerical operator.  A former value-only shortcut priced
            // `log|H|` from Cholesky while derivative-bearing requests used the
            // spectral operator.  At a legitimate lambda-infinity face the
            // assembled natural-parameter Hessian is ill-conditioned enough
            // that those factorizations resolve its smallest modes differently;
            // the optimizer then ranked one surface and differentiated another
            // (#2834).  Always use the spectral operator here.  This is not a
            // fallback or an audit relaxation: it removes the second objective
            // definition, while the root-scale logdet upgrade above still
            // handles the conditioning wall when the assembled spectrum cannot.
            if force_spectral_logdet {
                log::trace!(
                    "using the canonical spectral Hessian operator for moving-design coordinates"
                );
            }
            let operator = build_spectral()?;
            bundle.publish_criterion_rank_decision(|| {
                let root_priced = bundle
                    .root_scale_hessian_operator
                    .get()
                    .and_then(Option::as_ref)
                    .is_some_and(|root| std::sync::Arc::ptr_eq(root, &operator));
                super::CriterionRankDecision {
                    predicate: if root_priced {
                        super::CriterionRankPredicate::RootScale
                    } else if structural_rank.is_some() {
                        super::CriterionRankPredicate::StructuralRank
                    } else {
                        super::CriterionRankPredicate::IdentifiedSubspace
                    },
                    frame: super::CriterionFrame::Original,
                    penalty_rank,
                    hessian: std::sync::Arc::new(h_total_original.clone()),
                    operator: std::sync::Arc::clone(&operator),
                }
            });
            operator
        };

        let nullspace_dim = beta.len().saturating_sub(penalty_rank) as f64;

        // As in `build_dense_assembly`, `log|H|₊`, its traces and the `H⁺`
        // solves are projections of the one operator above, exact on H's
        // identified subspace in the basis the ψ/τ drift matrices are produced
        // in, so no pseudo-logdet correction and no separate kernel is
        // installed (#901, #2765, #2901 V22).
        let hessian_logdet_correction = 0.0_f64;

        // #1271 diagnostic (twin of the build_dense_assembly probe): this is the
        // path the unconstrained Gaussian tp fit actually takes. Dump REML
        // logdet internals per dense original-basis evaluation. Pure logging via
        // log::debug! (default-off in production, no numeric behavior change).
        if log::log_enabled!(log::Level::Debug) {
            use faer::Side;
            use gam_linalg::faer_ndarray::FaerEigh;
            let h_logdet = hessian_op.logdet();
            let (h_above_one, h_min, h_max, h_eig_str) = match h_total_original.eigh(Side::Lower) {
                Ok((evals, _)) => {
                    let above = evals.iter().filter(|&&s| s > 1.0).count();
                    let mn = evals.iter().copied().fold(f64::INFINITY, f64::min);
                    let mx = evals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut sorted: Vec<f64> = evals.to_vec();
                    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                    let s = sorted
                        .iter()
                        .map(|v| format!("{v:.3e}"))
                        .collect::<Vec<_>>()
                        .join(",");
                    (above as i64, mn, mx, s)
                }
                Err(_) => (-1, f64::NAN, f64::NAN, String::from("err")),
            };
            // Penalty Sλ = EᵀE eigenvalues (the SAME e_for_logdet that feeds
            // log|S|+). Sorted spectrum is basis-invariant; compare per-mode λ·d_i
            // against the sorted H spectrum to see which modes are data-dominated
            // (high EDF: λ·d ≪ H eig) vs penalty-crushed (λ·d ≈ H eig).
            let s_eig_str = {
                let s_lambda = e_for_logdet.t().dot(e_for_logdet);
                match s_lambda.eigh(Side::Lower) {
                    Ok((mut evals, _)) => {
                        let v = evals
                            .as_slice_mut()
                            .expect("eigh returns an owned standard-layout eigenvalue vector");
                        v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                        v.iter()
                            .map(|x| format!("{x:.3e}"))
                            .collect::<Vec<_>>()
                            .join(",")
                    }
                    Err(_) => String::from("err"),
                }
            };
            let rho_str = rho
                .iter()
                .map(|r| format!("{r:.4}"))
                .collect::<Vec<_>>()
                .join(",");
            let lam_str = rho
                .iter()
                .map(|r| format!("{:.3e}", r.exp()))
                .collect::<Vec<_>>()
                .join(",");
            let rss = pirls_result.deviance;
            let pen = pirls_result.stable_penalty_term;
            let dp = rss + pen;
            let pedf = pirls_result.edf;
            log::debug!(
                "[#1271-diag] path=orig p={p} penalty_rank={pr} nullspace_dim={nd} \
                 rss={rss:.6} pen={pen:.6} Dp={dp:.6} pirls_edf={pedf:.4} \
                 logS={ls:.6} logH={lh:.6} half_diff={hd:.6} \
                 h_above1={ha} h_min={hmin:.3e} h_max={hmax:.3e} \
                 rho=[{rho_str}] lambda=[{lam_str}]\n  H_eig=[{h_eig_str}]\n  Slam_eig=[{s_eig_str}]",
                p = beta.len(),
                pr = penalty_rank,
                nd = nullspace_dim,
                ls = penalty_logdet.value,
                lh = h_logdet,
                hd = 0.5 * (h_logdet - penalty_logdet.value),
                ha = h_above_one,
                hmin = h_min,
                hmax = h_max,
            );
        }

        let ctx = self.build_sparse_derivative_context(pirls_result, bundle)?;
        // Original-basis envelope residual: `β` and `H` here are rotated into
        // the original basis, and `build_dense_original_assembly` is only ever
        // reached on the unconstrained QS frame, so the transformed residual
        // maps up cleanly via the same orthogonal `Qs`.
        let presented = populate_inner_kkt
            || crate::estimate::outer_eval_capture::certificate_parts_capture_enabled();
        let inner_kkt_residual = if presented {
            self.inner_kkt_residual_original_basis(
                pirls_result,
                bundle.firth_dense_operator.is_some()
                    || bundle.firth_dense_operator_original.is_some(),
            )
        } else {
            None
        };
        let inner_kkt_residual =
            self.presented_inner_kkt_residual(inner_kkt_residual, populate_inner_kkt);
        self.finish_assembly(
            pirls_result,
            ctx,
            hessian_op,
            beta,
            penalty_logdet,
            penalty_rank,
            nullspace_dim,
            hessian_logdet_correction,
            None,
            None,
            inner_kkt_residual,
            // Reached only on an unconstrained QS frame (`build_auto_assembly`), so there is no
            // constraint system for the term to price.
            None,
        )
    }

    /// Build an `InnerAssembly` by auto-detecting the backend.
    ///
    /// - Sparse-exact SPD  → `build_sparse_assembly`
    /// - QS-transformed + unconstrained (with or without ext_coords)
    ///     → `build_dense_original_assembly`
    /// - Otherwise → `build_dense_assembly` (used only when active
    ///     inequality constraints force evaluation in the transformed frame)
    ///
    /// Coordinate-frame correctness.
    /// `self.canonical_penalties` — which `build_penalty_coords()` feeds into
    /// the outer gradient as `PenaltyCoordinate::{DenseRoot, BlockRoot}` — is
    /// stored in the ORIGINAL (pre-`Qs`) coefficient basis. PIRLS, however,
    /// runs in the QS-transformed frame and reports `β_transformed =
    /// Qsᵀ · β_original`. If we hand the assembly `β_transformed` together
    /// with original-basis penalty roots, then `coord.apply_penalty(β, λ)`
    /// silently returns `λ · S_orig · β_t`, which is **not** a valid
    /// `∂(½ βᵀ Sβ)/∂ρₖ` in any single basis (the scalar `βᵀSβ` is invariant,
    /// but `Sβ` is not). That inconsistency is what starved BFGS of descent
    /// steps on large-n binomial+logit — only 2/200 line searches accepted —
    /// because the analytic gradient disagreed with the cost by a term that
    /// grew with the off-diagonal structure of `Qs`.
    ///
    /// Dispatching the unconstrained dense path through
    /// `build_dense_original_assembly` keeps `β`, the Hessian operator, the
    /// GLM derivative design, and the penalty coordinates all in the same
    /// (original) basis, restoring cost–gradient consistency. The only path
    /// that still needs `build_dense_assembly` is the monotonicity/active-set
    /// branch, where `free_basis_opt` already rotates everything into a reduced QS
    /// subspace (penalty-coord fast path uses `build_dense_assembly` there because
    /// the projected-`Z` original-basis route is unavailable in that subspace).
    /// The evaluation bundle at `rho` and the rank decision the dense criterion
    /// priced there (#2959 D1).
    ///
    /// An outer evaluation served from the outer-eval cache builds no assembly,
    /// and a value-only probe prices a Cholesky that decides no rank, so the
    /// decision may not be published yet. Then the criterion's own builder is run
    /// once at a derivative order, which prices the spectral operator and
    /// publishes the decision: the decision is always the builder's, never a
    /// second call to its predicate. The sparse route prices a strict
    /// factorization and publishes none.
    pub(crate) fn criterion_rank_decision_at(
        &self,
        rho: &Array1<f64>,
    ) -> Result<(EvalShared, Option<std::sync::Arc<super::CriterionRankDecision>>), EstimationError>
    {
        let bundle = self.obtain_eval_bundle(rho)?;
        if bundle.criterion_rank_decision().is_none()
            && bundle.backend_kind() != GeometryBackendKind::SparseExactSpd
        {
            self.build_auto_assembly(
                rho,
                &bundle,
                super::reml_outer_engine::EvalMode::ValueAndGradient,
                false,
                false,
            )?;
        }
        let decision = bundle.criterion_rank_decision();
        Ok((bundle, decision))
    }

    pub(crate) fn build_auto_assembly(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
        force_spectral_logdet: bool,
        populate_inner_kkt: bool,
    ) -> Result<super::assembly::InnerAssembly<'static>, EstimationError> {
        if bundle.backend_kind() == GeometryBackendKind::SparseExactSpd {
            // Sparse-exact `log|H|` is Cholesky-derived and its gradient traces
            // are paired against the SAME exact factorization, so there is no
            // floored-vs-exact desync to suppress here (#1376 affects only the
            // dense smooth-floored spectral gradient paths).
            return self.build_sparse_assembly(rho, bundle, mode, populate_inner_kkt);
        }
        // The original-basis dense path keeps β, the Hessian operator, the GLM
        // derivative design, and the penalty coordinates in one (original)
        // basis. It applies only to an UNCONSTRAINED QS frame: an active-set /
        // monotonicity reduced subspace re-expresses the penalty coordinates
        // through its projected `Z`, so that case is assembled in the
        // transformed frame by `build_dense_assembly` — the correct routing for
        // that subspace, not a fallback pending further work.
        let unconstrained_qs_frame = matches!(
            bundle.pirls_result.coordinate_frame,
            pirls::PirlsCoordinateFrame::TransformedQs
        ) && !self.criterion_leaves_the_original_basis(bundle.pirls_result.as_ref());
        if unconstrained_qs_frame {
            self.build_dense_original_assembly(
                rho,
                bundle,
                mode,
                force_spectral_logdet,
                populate_inner_kkt,
            )
        } else {
            // Reached for the transformed-QS active-set branch (where
            // `free_basis_opt` rotates into a reduced subspace) or a non-QS
            // frame: the original-basis penalty-coord fast path does not apply,
            // so assemble in the evaluation frame via `build_dense_assembly`.
            log::trace!(
                "[reml-assembly] build_dense_assembly path \
                 (transformed-QS active-set, or non-QS frame)"
            );
            self.build_dense_assembly(rho, bundle, mode, force_spectral_logdet, populate_inner_kkt)
        }
    }

    /// Build an assembly for an objective carrying design-moving outer
    /// coordinates (Matérn/Duchon/tensor ψ, anisotropy, or a flexible-link
    /// extension). These paths may deliberately accept a capped inner iterate,
    /// so they must all expose the stored inner KKT residual to the unified
    /// evaluator. Keeping that policy at one seam prevents value-only probes,
    /// gradient/Hessian evaluations, and EFS diagnostics from silently choosing
    /// different stationary-mode objectives.
    fn build_design_moving_assembly(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
        force_spectral_logdet: bool,
        force_sparse: bool,
    ) -> Result<super::assembly::InnerAssembly<'static>, EstimationError> {
        if force_sparse {
            self.build_sparse_assembly(rho, bundle, mode, true)
        } else {
            self.build_auto_assembly(rho, bundle, mode, force_spectral_logdet, true)
        }
    }

    /// Build the soft prior tuple for the given mode.
    pub(crate) fn build_prior(
        &self,
        rho: &Array1<f64>,
        mode: super::reml_outer_engine::EvalMode,
    ) -> Option<(f64, Array1<f64>, Option<Array2<f64>>)> {
        let configured = self.configured_rho_prior_atom(rho);
        let cost = configured.cost();
        if mode == super::reml_outer_engine::EvalMode::ValueOnly {
            return (cost.abs() > 0.0).then(|| (cost, Array1::zeros(rho.len()), None));
        }

        let gradient = configured.gradient().clone();
        let hessian = if mode == super::reml_outer_engine::EvalMode::ValueGradientHessian {
            configured
                .hessian()
                .filter(|hess| hess.iter().any(|&v| v != 0.0))
                .cloned()
        } else {
            None
        };

        (cost.abs() > 0.0 || gradient.iter().any(|&v| v != 0.0))
            .then_some((cost, gradient, hessian))
    }

    /// One rendering of the unified evaluator's typed verdicts (gam#2765).
    ///
    /// A fold at the inner mode and a constrained Laplace term that cannot be formed are both
    /// refusals OF THIS TRIAL POINT, with no value or derivative standing in for one, so the
    /// outer search must see `TrialPointRefused` and not a fit-level failure. `stage` names where
    /// the refusal was raised, since the term is priced when the solution is assembled and the
    /// rest of the criterion when it is evaluated.
    fn refused_trial_point(
        error: super::reml_outer_engine::RemlLamlError,
        mode: super::reml_outer_engine::EvalMode,
        stage: &str,
    ) -> EstimationError {
        match error {
            super::reml_outer_engine::RemlLamlError::InnerModeFold(fold) => {
                EstimationError::TrialPointRefused {
                    reason: format!("the {mode:?} {stage} refused this trial point: {fold}"),
                }
            }
            super::reml_outer_engine::RemlLamlError::ConeNormalizer(refusal) => {
                EstimationError::TrialPointRefused {
                    reason: format!("the {mode:?} {stage} refused this trial point: {refusal}"),
                }
            }
            super::reml_outer_engine::RemlLamlError::Failed(reason) => {
                EstimationError::InvalidInput(reason)
            }
        }
    }

    /// Single assembly point: evaluate an `InnerAssembly`, compute prior, and
    /// apply TK correction.
    ///
    /// All `evaluate_unified*` methods funnel through here.
    pub(crate) fn assemble_and_evaluate(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
        assembly: super::assembly::InnerAssembly<'static>,
    ) -> Result<super::reml_outer_engine::RemlLamlResult, EstimationError> {
        crate::estimate::outer_eval_capture::begin_rho_outer_audit_eval();
        let prior = self.build_prior(rho, mode);
        self.validate_tk_ext_coords(mode, &assembly.ext_coords)?;
        let tk_atom = self.tierney_kadane_terms(rho, bundle, mode, &assembly.ext_coords)?;
        let assembly_ext_len = assembly.ext_coords.len();
        // gam#2765: assembling prices the constrained Laplace term, which can refuse this trial
        // point by its typed verdict exactly as evaluating it can.
        let mut inner_solution = assembly
            .build()
            .map_err(|error| Self::refused_trial_point(error, mode, "assembly"))?;
        inner_solution.gaussian_weight_log_sum_half = self.gaussian_weight_log_sum_half();
        inner_solution.dp_floor_scale = self.gaussian_dp_floor_scale();
        let solution_beta = inner_solution.beta.clone();
        let result = super::assembly::evaluate_solution(
            &inner_solution,
            rho.as_slice()
                .expect("rho is an owned standard-layout 1-D array"),
            mode,
            prior,
        )
        .map_err(|error| Self::refused_trial_point(error, mode, "evaluation"))?;
        let result = self.apply_theta_correction_atom_to_result(result, &tk_atom)?;
        // Adaptive, block-local Laplace-to-sampling fallback (issue #784): where
        // a curvature direction is too non-Gaussian for the Laplace summary,
        // splice in the importance-sampled block marginal correction. Reuses
        // the same value+gradient splicing contract as the TK correction so the
        // outer REML/LAML stays consistent. A no-op when every direction is
        // Laplace-trustworthy.
        let own_value_band = super::block_quadrature_correction::laplace_value_band(
            &result.criterion_components,
            result.ift_residual_energy,
            self.y.len(),
            solution_beta.len(),
        );
        let block_terms = self.block_local_quadrature_correction(
            rho,
            bundle,
            assembly_ext_len,
            mode == super::reml_outer_engine::EvalMode::ValueGradientHessian,
            own_value_band,
        )?;
        let block_atom = super::atoms::ThetaOnlyCorrectionAtom::from_tk_terms(
            "sampled_block_marginal",
            block_terms,
        );
        let mut result = self.apply_theta_correction_atom_to_result(result, &block_atom)?;
        // A latched correction whose `Δ_b` has no closed-form ρ-Hessian: the
        // spliced criterion declares none rather than the Laplace Hessian
        // without `∂²Δ_b`. Otherwise the atom carried `∂²(−Δ_b)` in.
        if self.block_correction_hessian_refusal().is_some() {
            result.hessian = HessianValue::Unavailable;
        }
        let components = [
            result.criterion_components.fixed_beta,
            result.criterion_components.logdet_h,
            result.criterion_components.logdet_s,
            result.criterion_components.kkt,
        ];
        crate::estimate::outer_eval_capture::record_outer_criterion_components(
            result.cost,
            components,
        );
        // The seed probe's other half: the selected coefficient mode and its
        // analytic mode response, published beside the criterion components.
        // It was once emitted only from the custom-family evaluator, so no
        // standard fit could hand a test a coefficient mode to difference. The
        // standard path has both halves of the evidence right here, so it
        // publishes them exactly as the custom-family path does. Guarded on
        // `outer_seed_capture_armed()` so an ordinary fit pays a thread-local
        // read rather than a coefficient clone per outer evaluation (#2460).
        if crate::estimate::outer_eval_capture::outer_seed_capture_armed() {
            let ext_cols = result
                .ext_mode_response_cols
                .as_ref()
                .and_then(|cols| self.mode_response_cols_for_warm_start(bundle, cols));
            crate::estimate::outer_eval_capture::record_outer_selected_mode(
                solution_beta.clone(),
                ext_cols,
            );
        }
        crate::estimate::outer_eval_capture::record_rho_outer_criterion(result.cost, components);
        crate::estimate::outer_eval_capture::record_certificate_criterion(
            crate::estimate::outer_eval_capture::CertificateCriterion {
                cost: result.cost,
                fixed_beta: components[0],
                logdet_h: components[1],
                logdet_s: components[2],
                kkt: components[3],
                inner_residual_energy: result.ift_residual_energy,
            },
        );
        // This value/derivative tuple is the genuine REML/LAML criterion. An
        // optimizer-only diagnostic must never mutate it: a former hard-gated
        // ALO augmentation introduced a finite objective jump when leverage
        // crossed its activation threshold, so identical rho points alternated
        // between two costs and no stationary optimum existed (#1867).
        self.store_ift_mode_response_cache_from_result(rho, bundle, &result);
        if let Some(polish_step) = result.inner_polish_step.as_ref() {
            self.apply_inner_polish_step_to_warm_start(bundle, &solution_beta, polish_step);
        }
        Ok(result)
    }

    pub(crate) fn assemble_and_evaluate_efs(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        assembly: super::assembly::InnerAssembly<'static>,
    ) -> Result<gam_problem::EfsEval, EstimationError> {
        use super::reml_outer_engine::{compute_efs_update, compute_hybrid_efs_update};

        let beta = assembly.beta.clone();
        let has_psi = assembly.ext_coords.iter().any(|c| !c.is_penalty_like);
        // Always evaluate cost + gradient: the EFS update uses the
        // universal-form `Δρ = log(1 − 2·g_full / q_eff)` for ρ and τ
        // coordinates, which folds Tierney–Kadane corrections, smoothing-
        // parameter priors, Firth bias-reduction and monotonicity barriers
        // into the multiplicative target through their gradient channel. Without the gradient
        // the EFS step targets the wrong stationarity equation whenever
        // any of those terms are active.
        let eval_mode = super::reml_outer_engine::EvalMode::ValueAndGradient;
        self.validate_tk_ext_coords(eval_mode, &assembly.ext_coords)?;
        let tk_atom = self.tierney_kadane_terms(rho, bundle, eval_mode, &assembly.ext_coords)?;
        let assembly_ext_len = assembly.ext_coords.len();
        let mut inner_solution = assembly
            .build()
            .map_err(|error| Self::refused_trial_point(error, eval_mode, "EFS assembly"))?;
        inner_solution.gaussian_weight_log_sum_half = self.gaussian_weight_log_sum_half();
        inner_solution.dp_floor_scale = self.gaussian_dp_floor_scale();
        let inner_hessian_scale = super::reml_outer_engine::hessian_factorization_geometric_scale(
            inner_solution.hessian_op.as_ref(),
        );

        let prior = self.build_prior(rho, eval_mode);
        let cost_result = super::assembly::evaluate_solution(
            &inner_solution,
            rho.as_slice()
                .expect("rho is an owned standard-layout 1-D array"),
            eval_mode,
            prior,
        )
        .map_err(|error| Self::refused_trial_point(error, eval_mode, "EFS evaluation"))?;
        let cost_result = self.apply_theta_correction_atom_to_result(cost_result, &tk_atom)?;
        // Fold the #784 adaptive block-local Laplace-to-sampling correction into
        // the EFS objective too, so the EFS fixed-point and the BFGS/Newton path
        // (`assemble_and_evaluate`) optimize the SAME marginal-likelihood
        // surface. The correction enters through the gradient channel exactly
        // like TK, which the universal EFS step already folds in. No-op when no
        // direction is non-Gaussian.
        let own_value_band = super::block_quadrature_correction::laplace_value_band(
            &cost_result.criterion_components,
            cost_result.ift_residual_energy,
            self.y.len(),
            beta.len(),
        );
        let block_terms = self.block_local_quadrature_correction(
            rho,
            bundle,
            assembly_ext_len,
            false,
            own_value_band,
        )?;
        let block_atom = super::atoms::ThetaOnlyCorrectionAtom::from_tk_terms(
            "sampled_block_marginal",
            block_terms,
        );
        let mut cost_result =
            self.apply_theta_correction_atom_to_result(cost_result, &block_atom)?;
        if self.block_correction_hessian_refusal().is_some() {
            cost_result.hessian = HessianValue::Unavailable;
        }
        crate::estimate::outer_eval_capture::record_outer_criterion_components(
            cost_result.cost,
            [
                cost_result.criterion_components.fixed_beta,
                cost_result.criterion_components.logdet_h,
                cost_result.criterion_components.logdet_s,
                cost_result.criterion_components.kkt,
            ],
        );
        self.store_ift_mode_response_cache_from_result(rho, bundle, &cost_result);
        let gradient =
            cost_result
                .gradient
                .as_ref()
                .ok_or(EstimationError::GradientUnavailable {
                    context: "EFS needs a gradient; switch to BFGS",
                    mode: "ValueAndGradient",
                })?;

        let efs_eval = if has_psi {
            let hybrid = compute_hybrid_efs_update(
                &inner_solution,
                rho.as_slice()
                    .expect("rho is an owned standard-layout 1-D array"),
                gradient
                    .as_slice()
                    .expect("the outer gradient is an owned standard-layout 1-D array"),
            )
            .map_err(EstimationError::InvalidInput)?;
            let psi_gradient = if hybrid.psi_indices.is_empty() {
                None
            } else {
                Some(ndarray::Array1::from_vec(hybrid.psi_gradient))
            };
            let psi_indices = if hybrid.psi_indices.is_empty() {
                None
            } else {
                Some(hybrid.psi_indices)
            };
            gam_problem::EfsEval {
                cost: cost_result.cost,
                steps: hybrid.steps,
                beta: Some(beta),
                psi_gradient,
                psi_indices,
                inner_hessian_scale,
                consecutive_restored_incumbents: None,
            }
        } else {
            let steps = compute_efs_update(
                &inner_solution,
                rho.as_slice()
                    .expect("rho is an owned standard-layout 1-D array"),
                gradient
                    .as_slice()
                    .expect("the outer gradient is an owned standard-layout 1-D array"),
            )
            .map_err(EstimationError::InvalidInput)?;
            gam_problem::EfsEval {
                cost: cost_result.cost,
                steps,
                beta: Some(beta),
                psi_gradient: None,
                psi_indices: None,
                inner_hessian_scale,
                consecutive_restored_incumbents: None,
            }
        };

        Ok(efs_eval)
    }

    /// Evaluate the REML/LAML objective (and optionally gradient) through the
    /// unified evaluator, using a pre-obtained eval bundle.
    ///
    /// This is the single bridge from the existing PIRLS infrastructure to the
    /// unified `reml_laml_evaluate` function. Both `compute_cost` and
    /// `compute_gradient` ultimately delegate here, ensuring that cost and
    /// gradient share the exact same formula.
    pub(crate) fn evaluate_unified(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
    ) -> Result<super::reml_outer_engine::RemlLamlResult, EstimationError> {
        // Dispatch through `build_auto_assembly` rather than hard-wiring
        // `build_dense_assembly`.
        //
        // `build_dense_assembly` keeps β and H in PIRLS's QS-transformed frame
        // while `self.canonical_penalties` (consumed by the outer gradient via
        // `build_penalty_coords()`) stays in the ORIGINAL basis. The scalar
        // cost is invariant to that rotation, but `coord.apply_penalty(β, λ)`
        // is not: it returns `λ S_orig β_t`, which is neither `λ S_orig β_orig`
        // nor `λ S_t β_t`. That fed a miscalibrated `½ βᵀ Sβ` first partial
        // into BFGS on unconstrained dense problems (n=320k, p=71, duchon),
        // which accepted only 2/200 line-search steps before stalling while
        // an independent numeric check on the same cost showed descent
        // progress. `build_auto_assembly` routes unconstrained
        // `TransformedQs` fits through `build_dense_original_assembly`, which
        // maps β and H back to the original basis so every ingredient agrees
        // with the canonical-penalty coordinate frame.
        // No design-moving ψ on this bridge (pure-ρ cost/gradient): the LLT
        // value-only fast path stays eligible. Pure-ρ fits present exact-KKT
        // (no inner-KKT envelope), so this path is byte-unchanged.
        let assembly = self.build_auto_assembly(rho, bundle, mode, false, false)?;
        self.assemble_and_evaluate(rho, bundle, mode, assembly)
    }

    /// Sparse-exact bridge: delegates to `build_sparse_assembly` + `assemble_and_evaluate`.
    pub(crate) fn evaluate_unified_sparse(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
    ) -> Result<super::reml_outer_engine::RemlLamlResult, EstimationError> {
        let assembly = self.build_sparse_assembly(rho, bundle, mode, false)?;
        self.assemble_and_evaluate(rho, bundle, mode, assembly)
    }

    pub(crate) fn evaluate_unified_value_only_with_synthetic_ext_count(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        synthetic_ext_count: usize,
        force_sparse: bool,
    ) -> Result<super::reml_outer_engine::RemlLamlResult, EstimationError> {
        assert!(synthetic_ext_count > 0);
        let mode = super::reml_outer_engine::EvalMode::ValueOnly;
        // #1376: a synthetic ext count is installed only when the outer vector
        // carries design-moving ψ coordinates (the Matérn/Duchon log-κ / aniso
        // axes whose value-only probes must dimension-match the gradient path).
        // Force the smooth-floored spectral `log|H|` here so this value-only
        // probe evaluates the SAME floored determinant the gradient path
        // differentiates — otherwise the LLT fast path's exact `Σ ln σ` desyncs
        // from the analytic `tr(G_ε Ḣ)` on the ψ block (the headline #1376 gap).
        let mut assembly =
            self.build_design_moving_assembly(rho, bundle, mode, true, force_sparse)?;
        let p_dim = assembly.beta.len();
        assembly.ext_coords = (0..synthetic_ext_count)
            .map(|_| super::reml_outer_engine::HyperCoord {
                a: 0.0,
                g: Array1::zeros(p_dim),
                drift: super::reml_outer_engine::HyperCoordDrift::none(),
                ld_s: 0.0,
                b_depends_on_beta: false,
                is_penalty_like: false,
                firth_g: None,
                tk_eta_fixed: None,
                tk_x_fixed: None,
            })
            .collect();
        self.assemble_and_evaluate(rho, bundle, mode, assembly)
    }

    /// Evaluate the unified REML/LAML objective with anisotropic ψ ext_coords
    /// injected into the `InnerSolution`.
    ///
    /// This is the primary bridge for joint [ρ, ψ] optimization of anisotropic
    /// spatial smooths. It:
    /// 1. Obtains the PIRLS bundle at the current ρ (with the design already
    ///    rebuilt for the current ψ).
    /// 2. Builds `HyperCoord` ext_coords from the supplied `DirectionalHyperParam`
    ///    list via the dense/transformed or sparse/native τ builders, depending
    ///    on the active backend.
    /// 3. Builds the full `InnerSolution` (mirroring `evaluate_unified`), injects
    ///    the ext_coords, and calls `reml_laml_evaluate`.
    ///
    /// The caller is responsible for rebuilding the `RemlState` with the design
    /// X(ψ) and penalties S(ψ) corresponding to the current ψ values before
    /// calling this method. The unified evaluator then preserves the backend:
    /// dense spectral paths stay dense, and sparse exact paths stay sparse.
    pub(crate) fn evaluate_unified_with_psi_ext(
        &self,
        rho: &Array1<f64>,
        cache_theta: Option<&Array1<f64>>,
        mode: super::reml_outer_engine::EvalMode,
        hyper_dirs: &[crate::estimate::reml::DirectionalHyperParam],
    ) -> Result<super::reml_outer_engine::RemlLamlResult, EstimationError> {
        let t0 = std::time::Instant::now();
        let bundle = if let Some(theta) = cache_theta {
            self.obtain_eval_bundle_for_outer_theta(rho, theta)?
        } else {
            self.obtain_eval_bundle(rho)?
        };
        let pirls_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = std::time::Instant::now();
        let (ext_coords, ext_pair_fn, rho_ext_pair_fn, fixed_drift_deriv) = if !hyper_dirs
            .is_empty()
        {
            if mode == super::reml_outer_engine::EvalMode::ValueGradientHessian {
                let (coords, epf, repf, fixed_drift_deriv) =
                    self.build_tau_unified_objects_from_bundle(rho, &bundle, hyper_dirs)?;
                (coords, Some(epf), Some(repf), fixed_drift_deriv)
            } else if bundle.backend_kind() == GeometryBackendKind::SparseExactSpd {
                (
                    self.build_tau_hyper_coords_sparse_exact(rho, &bundle, hyper_dirs, false)?,
                    None,
                    None,
                    None,
                )
            } else if matches!(
                bundle.pirls_result.coordinate_frame,
                pirls::PirlsCoordinateFrame::TransformedQs
            ) && !self.criterion_leaves_the_original_basis(bundle.pirls_result.as_ref())
            {
                (
                    self.build_tau_hyper_coords_original_basis(rho, &bundle, hyper_dirs, false)?,
                    None,
                    None,
                    None,
                )
            } else {
                (
                    self.build_tau_hyper_coords(rho, &bundle, hyper_dirs, false)?,
                    None,
                    None,
                    None,
                )
            }
        } else {
            (Vec::new(), None, None, None)
        };
        // gam#2987: θ carries one ψ coordinate per direction, so a builder that
        // returned a different number would give the outer plan a gradient of
        // the wrong length.
        if ext_coords.len() != hyper_dirs.len() {
            return Err(EstimationError::LayoutError(format!(
                "the τ-coordinate builder returned {} coordinates for {} ψ directions \
                 ({mode:?} evaluation)",
                ext_coords.len(),
                hyper_dirs.len()
            )));
        }
        let tau_build_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let t2 = std::time::Instant::now();
        // #1376: when this evaluation carries a design-moving ψ coordinate
        // (e.g. the Matérn/Duchon log-κ axis), force the smooth-floored spectral
        // `log|H|` even on a value-only probe so the cost matches the floored
        // determinant the gradient path differentiates via `tr(G_ε Ḣ)`.
        let force_spectral_logdet = ext_coords.iter().any(|c| !c.is_penalty_like);
        // #2305: the ψ/aniso path and the SAS/mixture link-extension path are
        // the same nested-optimization object. Both must evaluate the stationary
        // inner mode when a capped P-IRLS iterate carries a nonzero KKT residual.
        let mut assembly =
            self.build_design_moving_assembly(rho, &bundle, mode, force_spectral_logdet, false)?;
        assembly.ext_coords = ext_coords;
        assembly.ext_coord_pair_fn = ext_pair_fn;
        assembly.rho_ext_pair_fn = rho_ext_pair_fn;
        assembly.fixed_drift_deriv = fixed_drift_deriv;
        let result = self.assemble_and_evaluate(rho, &bundle, mode, assembly);
        let reml_eval_ms = t2.elapsed().as_secs_f64() * 1000.0;

        log::debug!(
            "[outer-timing] evaluate_unified_with_psi_ext: PIRLS={:.1}ms  tau_build={:.1}ms  reml_eval={:.1}ms  total={:.1}ms",
            pirls_ms,
            tau_build_ms,
            reml_eval_ms,
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        result
    }

    /// Compute EFS (Extended Fellner-Schall) evaluation: runs the inner solve
    /// at the given rho, computes the REML/LAML cost, and returns the EFS
    /// step vector from `compute_efs_update`.
    ///
    /// This is the entry point called by the EFS branch of `run_outer` via
    /// the `OuterObjective::eval_efs` method.
    pub(crate) fn compute_efs_steps(
        &self,
        p: &Array1<f64>,
    ) -> Result<gam_problem::EfsEval, EstimationError> {
        let bundle = match self.obtain_eval_bundle(p) {
            Ok(bundle) => bundle,
            Err(EstimationError::InnerSolveUnresolvedAtRho { context }) => {
                self.cache_manager.invalidate_eval_bundle();
                return Err(EstimationError::RemlOptimizationFailed(format!(
                    "the penalized inner solve did not resolve during EFS evaluation ({context})"
                )));
            }
            Err(e) => {
                self.cache_manager.invalidate_eval_bundle();
                return Err(e);
            }
        };

        self.evaluate_efs(p, &bundle, Vec::new())
    }

    /// EFS evaluation with anisotropic or isotropic ψ ext_coords injected.
    pub(crate) fn compute_efs_steps_with_psi_ext(
        &self,
        rho: &Array1<f64>,
        hyper_dirs: &[crate::estimate::reml::DirectionalHyperParam],
    ) -> Result<gam_problem::EfsEval, EstimationError> {
        let bundle = match self.obtain_eval_bundle(rho) {
            Ok(bundle) => bundle,
            Err(EstimationError::InnerSolveUnresolvedAtRho { context }) => {
                self.cache_manager.invalidate_eval_bundle();
                return Err(EstimationError::RemlOptimizationFailed(format!(
                    "the penalized inner solve did not resolve during psi-ext EFS \
                     evaluation ({context})"
                )));
            }
            Err(e) => {
                self.cache_manager.invalidate_eval_bundle();
                return Err(e);
            }
        };

        let ext_coords = if !hyper_dirs.is_empty() {
            if bundle.backend_kind() == GeometryBackendKind::SparseExactSpd {
                self.build_tau_hyper_coords_sparse_exact(rho, &bundle, hyper_dirs, false)?
            } else if matches!(
                bundle.pirls_result.coordinate_frame,
                pirls::PirlsCoordinateFrame::TransformedQs
            ) && !self.criterion_leaves_the_original_basis(bundle.pirls_result.as_ref())
            {
                self.build_tau_hyper_coords_original_basis(rho, &bundle, hyper_dirs, false)?
            } else {
                self.build_tau_hyper_coords(rho, &bundle, hyper_dirs, false)?
            }
        } else {
            Vec::new()
        };

        if ext_coords.is_empty() {
            return self.compute_efs_steps(rho);
        }

        self.evaluate_efs(rho, &bundle, ext_coords)
    }

    pub(crate) fn compute_gradient(&self, p: &Array1<f64>) -> Result<Array1<f64>, EstimationError> {
        self.arena
            .lastgradient_used_stochastic_fallback
            .store(false, Ordering::Relaxed);
        let t_eval_start = std::time::Instant::now();
        {
            let prefix: Vec<String> = p.iter().take(4).map(|v| format!("{:.3}", v)).collect();
            log::trace!(
                "[REML] grad-only begin | rho[..4]=[{}] | k={}",
                prefix.join(","),
                p.len()
            );
        }
        let rho_key = self.rhokey_sanitized(p);
        if let Some(eval) = self.cached_outer_eval_at(p, &rho_key)? {
            let gnorm = eval.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
            log::trace!(
                "[REML] grad-only cache hit | |g| {:.3e} | elapsed {:.1}ms",
                gnorm,
                t_eval_start.elapsed().as_secs_f64() * 1000.0
            );
            return Ok(eval.gradient);
        }
        let t_pirls = std::time::Instant::now();
        let bundle = match self.obtain_outer_eval_bundle(p) {
            Ok(bundle) => bundle,
            Err(e) => {
                self.cache_manager.invalidate_eval_bundle();
                return Err(e);
            }
        };
        let pirls_ms = t_pirls.elapsed().as_secs_f64() * 1000.0;
        log::trace!(
            "[REML] grad-only pirls done | elapsed {:.1}ms | backend {:?} | {}",
            pirls_ms,
            bundle.backend_kind(),
            bundle.geometry.basis()
        );
        let t_assemble = std::time::Instant::now();
        if bundle.backend_kind() == GeometryBackendKind::SparseExactSpd {
            // Exact analytic LAML ρ-gradient for any penalty layout, including
            // repeated/shared col_range `by`-factor smooths. `rho_derivatives_
            // from_penalties` maps every component into its merged eigenspace
            // block span and forms tr(W'S_kW) and the cross-terms tr(Y_kY_l)
            // within that shared span, so penalties that share a coefficient
            // block contribute the correct coupled logdet derivative. This is
            // the exact gradient of the REML cost `result.cost`.
            let result = self.evaluate_unified_sparse(
                p,
                &bundle,
                super::reml_outer_engine::EvalMode::ValueAndGradient,
            )?;
            let grad = result
                .gradient
                .ok_or(EstimationError::GradientUnavailable {
                    context: "REML sparse gradient evaluation requires gradient",
                    mode: "ValueAndGradient",
                })?;
            let gnorm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
            log::trace!(
                "[REML] grad-only sparse done | |g| {:.3e} | assemble {:.1}ms | total {:.1}ms",
                gnorm,
                t_assemble.elapsed().as_secs_f64() * 1000.0,
                t_eval_start.elapsed().as_secs_f64() * 1000.0
            );
            return Ok(grad);
        }
        let result = self.evaluate_unified(
            p,
            &bundle,
            super::reml_outer_engine::EvalMode::ValueAndGradient,
        )?;
        let grad = result
            .gradient
            .ok_or(EstimationError::GradientUnavailable {
                context: "REML dense gradient evaluation requires gradient",
                mode: "ValueAndGradient",
            })?;
        let gnorm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        log::trace!(
            "[REML] grad-only dense done | |g| {:.3e} | assemble {:.1}ms | total {:.1}ms",
            gnorm,
            t_assemble.elapsed().as_secs_f64() * 1000.0,
            t_eval_start.elapsed().as_secs_f64() * 1000.0
        );
        Ok(grad)
    }

    pub(crate) fn compute_cost_and_gradient(
        &self,
        p: &Array1<f64>,
    ) -> Result<(f64, Array1<f64>), EstimationError> {
        let eval = self.compute_outer_eval_with_order(
            p,
            crate::rho_optimizer::OuterEvalOrder::ValueAndGradient,
        )?;
        Ok((eval.cost, eval.gradient))
    }

    pub(crate) fn compute_outer_eval_with_order(
        &self,
        p: &Array1<f64>,
        order: crate::rho_optimizer::OuterEvalOrder,
    ) -> Result<OuterEval, EstimationError> {
        self.arena
            .lastgradient_used_stochastic_fallback
            .store(false, Ordering::Relaxed);
        let allow_second_order = matches!(
            order,
            crate::rho_optimizer::OuterEvalOrder::ValueGradientHessian
        ) && self.analytic_outer_hessian_enabled();
        let t_eval_start = std::time::Instant::now();
        {
            let prefix: Vec<String> = p.iter().take(4).map(|v| format!("{:.3}", v)).collect();
            log::trace!(
                "[REML] outer-eval begin {:?} | rho[..4]=[{}] | k={} | 2nd-order={}",
                order,
                prefix.join(","),
                p.len(),
                allow_second_order
            );
        }
        let rho_key = self.rhokey_sanitized(p);
        if let Some(eval) = self.cached_outer_eval_at(p, &rho_key)? {
            let cache_satisfies_request = !allow_second_order || eval.hessian.is_analytic();
            if cache_satisfies_request {
                let gnorm = eval.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
                log::trace!(
                    "[REML] outer-eval cache hit | cost {:.6e} | |g| {:.3e} | elapsed {:.1}ms",
                    eval.cost,
                    gnorm,
                    t_eval_start.elapsed().as_secs_f64() * 1000.0
                );
                return Ok(eval);
            }
        }

        let t_pirls = std::time::Instant::now();
        let bundle = match self.obtain_outer_eval_bundle(p) {
            Ok(bundle) => bundle,
            Err(err) if err.is_inner_solve_retreat() => {
                self.cache_manager.invalidate_eval_bundle();
                log::trace!(
                    "P-IRLS inner-solve retreat at current rho ({}); returning infeasible outer eval.",
                    err
                );
                return Ok(OuterEval::infeasible(p.len()));
            }
            Err(err) => {
                self.cache_manager.invalidate_eval_bundle();
                return Err(err);
            }
        };

        // Genuinely value-only fulfilment (#979). A `Value` request never needs
        // the outer gradient. The inner solve above (`obtain_outer_eval_bundle`) has
        // already established its owned mode, so assemble only the scalar cost,
        // return a zero-length gradient, and surface the coefficient hint for a
        // typed reactive waypoint when one is active. Line-search, screening,
        // and domain probes therefore avoid the k²·n·p² LAML gradient assembly.
        // ValueAndGradient and ValueGradientHessian are unchanged.
        if matches!(order, crate::rho_optimizer::OuterEvalOrder::Value) {
            let t_assemble = std::time::Instant::now();
            let result = if bundle.backend_kind() == GeometryBackendKind::SparseExactSpd {
                self.evaluate_unified_sparse(
                    p,
                    &bundle,
                    super::reml_outer_engine::EvalMode::ValueOnly,
                )?
            } else {
                self.evaluate_unified(p, &bundle, super::reml_outer_engine::EvalMode::ValueOnly)?
            };
            let cost = result.cost;
            log::trace!(
                // The four atoms, not just their sum. `cost` alone cannot say
                // WHICH term moved, and #2748 spent a measurement cycle
                // discovering that a 0.865 jump between two adjacent
                // line-search trial points was invisible in every atom the
                // `[#1271-diag]` line publishes — because that line publishes
                // the inner solve's quantities, and the criterion's own
                // decomposition was never printed anywhere.
                "[REML] outer-eval value-only done | cost {:.12e} | \
                 fixed_beta {:.12e} logdet_h {:.12e} logdet_s {:.12e} kkt {:.12e} | \
                 assemble {:.1}ms | total {:.1}ms",
                cost,
                result.criterion_components.fixed_beta,
                result.criterion_components.logdet_h,
                result.criterion_components.logdet_s,
                result.criterion_components.kkt,
                t_assemble.elapsed().as_secs_f64() * 1000.0,
                t_eval_start.elapsed().as_secs_f64() * 1000.0
            );
            // Deliberately NOT cached into `store_outer_eval_with_provenance`: that cache serves
            // gradient/Hessian-bearing requests, and a gradient-free entry would
            // force a re-evaluation the moment the optimiser asks for a real
            // gradient at the same ρ. A value-only probe is cheap to repeat.
            return Ok(OuterEval::value_only(
                cost,
                p.len(),
                self.current_original_basis_beta(),
            ));
        }

        // `Value` returned above. A ValueGradientHessian order whose analytic
        // outer Hessian is disabled is fulfilled as value+gradient with the
        // Hessian reported Unavailable.
        let eval_mode = if allow_second_order {
            super::reml_outer_engine::EvalMode::ValueGradientHessian
        } else {
            super::reml_outer_engine::EvalMode::ValueAndGradient
        };

        let pirls_ms = t_pirls.elapsed().as_secs_f64() * 1000.0;
        log::trace!(
            "[REML] outer-eval pirls done | elapsed {:.1}ms | backend {:?} | mode {:?} | {}",
            pirls_ms,
            bundle.backend_kind(),
            eval_mode,
            bundle.geometry.basis()
        );

        let t_assemble = std::time::Instant::now();
        let mut result = if bundle.backend_kind() == GeometryBackendKind::SparseExactSpd {
            self.evaluate_unified_sparse(p, &bundle, eval_mode)?
        } else {
            self.evaluate_unified(p, &bundle, eval_mode)?
        };
        let assemble_ms = t_assemble.elapsed().as_secs_f64() * 1000.0;

        let gradient = result
            .gradient_for_mode(eval_mode, p.len())
            .map_err(|reason| EstimationError::TrialPointRefused { reason })?;

        let hessian = if allow_second_order {
            result.hessian
        } else {
            HessianValue::Unavailable
        };

        // Cost, gradient, and optional Hessian are projections of the same
        // certified-mode evaluator result.
        let cost = result.cost;
        let components = result.criterion_components;
        let eval = OuterEval {
            cost,
            gradient,
            hessian,
            inner_beta_hint: self.current_original_basis_beta(),
        };
        {
            let gnorm = eval.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
            log::trace!(
                "[REML] outer-eval done | cost {:.12e} | |g| {:.3e} | \
                 fixed_beta {:.12e} logdet_h {:.12e} logdet_s {:.12e} kkt {:.12e} | \
                 assemble {:.1}ms | total {:.1}ms",
                eval.cost,
                gnorm,
                components.fixed_beta,
                components.logdet_h,
                components.logdet_s,
                components.kkt,
                assemble_ms,
                t_eval_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        self.cache_manager.store_outer_eval_with_provenance(
            &rho_key,
            &eval,
            Some(&self.inner_problem_identity()),
        );
        Ok(eval)
    }

    // ═══════════════════════════════════════════════════════════════════════════
    //  Unified REML evaluation with link-parameter ext_coords
    // ═══════════════════════════════════════════════════════════════════════════

    /// Evaluate the unified REML/LAML objective with SAS or mixture link
    /// parameters injected as ext_coords into the `InnerSolution`.
    ///
    /// This replaces the manual gradient computation in the outer optimizer's
    /// eval_fn closure. The link parameter derivatives (du/dθ, dW/dθ, dℓ/dθ)
    /// are wrapped as `HyperCoord` objects and passed through the same unified
    /// evaluator that handles ρ coordinates, giving a single Newton/BFGS step
    /// over `[ρ, θ_link]` jointly.
    ///
    /// # Parameters
    ///
    /// - `rho`: log-smoothing parameters (penalty coordinates only, length k)
    /// - `mode`: evaluation mode (cost-only, cost+gradient, cost+gradient+Hessian)
    ///
    /// # Returns
    ///
    /// `RemlLamlResult` whose gradient (when requested) has length `k + aux_dim`,
    /// with the link parameters appended after the ρ coordinates, in the
    /// coordinates the outer optimizer searches.
    /// Build link ext_coords from the current runtime link state.
    pub(crate) fn build_link_ext_coords(
        &self,
        bundle: &EvalShared,
    ) -> Result<Vec<super::reml_outer_engine::HyperCoord>, EstimationError> {
        if let Some(sas_state) = &self.runtime_sas_link_state {
            let is_beta_logistic = matches!(
                self.config.link_function(),
                gam_problem::LinkFunction::BetaLogistic
            );
            self.build_sas_link_ext_coords(bundle, sas_state, is_beta_logistic)
        } else if let Some(mix_state) = &self.runtime_mixture_link_state {
            self.build_mixture_link_ext_coords(bundle, mix_state)
        } else {
            // Student-t (ln σ, ln ν); empty for every other family.
            self.build_student_t_ext_coords(bundle)
        }
    }

    /// Check that Firth/Jeffreys is not active (incompatible with link ext_coords).
    pub(crate) fn reject_firth_link_ext(&self) -> Result<(), EstimationError> {
        if reml_robust_jeffreys_link(&self.config).is_some() {
            crate::bail_invalid_estim!(
                "link-parameter ext_coord optimization is incompatible with \
                 Firth-adjusted outer gradients"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Rotate link-parameter `HyperCoord`s from the PIRLS transformed basis
    /// into the original coefficient basis, gated on the same predicate
    /// `build_auto_assembly` uses to select `build_dense_original_assembly`.
    ///
    /// The SAS / mixture / beta-logistic link-ext builders
    /// (`build_sas_link_ext_coords`, `build_mixture_link_ext_coords`) form
    /// `g_j = −X_tᵀ·du/dθ_j` and `B_j = X_tᵀ·diag(dW/dθ_j)·X_t` from
    /// `pirls_result.x_transformed`, i.e. in the transformed basis.  When
    /// PIRLS is in `TransformedQs` with no active constraints,
    /// `build_auto_assembly` routes through `build_dense_original_assembly`
    /// — which reports `β` and `H` in the ORIGINAL basis.  Attaching
    /// transformed-basis `(g_j, B_j)` to an original-basis assembly would
    /// evaluate `coord.g·β` and `coord.drift·v` across mismatched frames.
    ///
    /// Under an orthogonal rotation `Qs` with `β_original = Qs·β_transformed`
    /// (matching `sparse_exact_beta_original` /
    /// `bundle_matrix_in_original_basis`), the covariant / bilinear
    /// transformation laws give
    ///
    ///   g_original = Qs · g_transformed                   (covariant vector)
    ///   B_original = Qs · B_transformed · Qsᵀ            (bilinear form)
    ///
    /// derived from scalar invariance `⟨g_o, β_o⟩ = ⟨g_t, β_t⟩` and
    /// `β_oᵀ B_o β_o = β_tᵀ B_t β_t`, both under `β_o = Qs β_t`.
    ///
    /// Scalars (`a`, `ld_s`) and semantic flags (`b_depends_on_beta`,
    /// `is_penalty_like`) are basis-invariant by construction.  The
    /// `HyperCoordDrift::block_local` and `operator` variants are not
    /// handled by this helper — the link-ext builders must emit only
    /// the `dense` variant (`HyperCoordDrift::from_dense`), and the
    /// helper returns an error if that invariant is broken so a future
    /// builder change trips it immediately rather than silently
    /// regressing SAS/mixture optimisation.
    pub(crate) fn rotate_link_ext_coords_to_original(
        &self,
        bundle: &EvalShared,
        coords: &mut [super::reml_outer_engine::HyperCoord],
    ) -> Result<(), EstimationError> {
        if coords.is_empty() {
            return Ok(());
        }
        let pirls_result = bundle.pirls_result.as_ref();
        // Sparse-native (OriginalSparseNative) path is structurally
        // identity-rotated: `make_reparam_operator` sets
        // `x_transformed = x_original` and `sparse_exact_beta_original`
        // returns β verbatim, so link-ext coords built from
        // `pirls_result.x_transformed` are already in the original basis
        // that `build_sparse_assembly` reports `β` and `H` in.  The gate
        // below therefore returns Ok(()) without touching coords whenever
        // the frame is OriginalSparseNative — the analogue of 4ec0208f's
        // dense rotation is a no-op on sparse, not a missing fix.
        let needs_rotation = matches!(
            pirls_result.coordinate_frame,
            pirls::PirlsCoordinateFrame::TransformedQs
        ) && !self.criterion_leaves_the_original_basis(pirls_result);
        if !needs_rotation {
            return Ok(());
        }
        let qs = &pirls_result.reparam_result.qs;
        let qs_t = qs.t();
        for (coord_idx, coord) in coords.iter_mut().enumerate() {
            if coord.g.len() == qs.nrows() {
                coord.g = qs.dot(&coord.g);
            }
            // Invariant guard: link-ext builders must emit ONLY the
            // `dense` variant of `HyperCoordDrift`.  `block_local` and
            // `operator` variants would require distinct rotations
            // (block-local would lose its block structure under
            // arbitrary `Qs`; operator-backed drifts would need a
            // wrapping `RotatedHyperOperator`).  If a future link-ext
            // builder ever populates either variant, this guard
            // refuses rather than silently running a partial rotation
            // that regresses SAS/mixture optimisation.
            if coord.drift.block_local.is_some() || coord.drift.operator.is_some() {
                crate::bail_invalid_estim!(
                    "link-ext HyperCoord[{coord_idx}] carries a non-dense drift \
                     variant (block_local={} operator={}); the coord-frame rotation \
                     helper only handles `HyperCoordDrift::from_dense`.  Update the \
                     link-ext builder (or extend `rotate_link_ext_coords_to_original`) \
                     before attaching non-dense drifts to original-basis assemblies.",
                    coord.drift.block_local.is_some(),
                    coord.drift.operator.is_some(),
                );
            }
            if let Some(b) = coord.drift.dense.as_mut()
                && b.nrows() == qs.nrows()
                && b.ncols() == qs.nrows()
            {
                // B_original = Qs · B_transformed · Qsᵀ
                let tmp = qs.dot(&*b);
                *b = tmp.dot(&qs_t);
            }
        }
        Ok(())
    }

    pub(crate) fn evaluate_unified_with_link_ext(
        &self,
        rho: &Array1<f64>,
        mode: super::reml_outer_engine::EvalMode,
    ) -> Result<super::reml_outer_engine::RemlLamlResult, EstimationError> {
        self.reject_firth_link_ext()?;
        let bundle = self.obtain_eval_bundle(rho)?;
        let mut ext_coords = self.build_link_ext_coords(&bundle)?;

        if ext_coords.is_empty() {
            return self.evaluate_unified(rho, &bundle, mode);
        }

        // Rotate link-ext coords to match the basis `build_auto_assembly`
        // will pick for the assembly (original basis under TransformedQs +
        // no active constraints).  See `rotate_link_ext_coords_to_original`.
        self.rotate_link_ext_coords_to_original(&bundle, &mut ext_coords)?;

        // #1376: a non-empty ext block here means a value-only probe must agree
        // with the gradient path's smooth-floored `log|H|`; force the spectral
        // logdet so the LLT exact-determinant fast path cannot desync the cost.
        let force_spectral_logdet = ext_coords.iter().any(|c| !c.is_penalty_like);
        // #1876: the SAS/mixture flexible-link inner β̂ is certified at a finite
        // KKT tolerance; the link-parameter gradient is hypersensitive to the
        // remaining residual (`coord.g ~ 1e4`+), so a ~1e-4 β̂ error
        // silently collapses the ε gradient to near-zero and the optimizer
        // stalls at the wrong skewness. Engage the inner-KKT envelope correction
        // `Ṽ = V − ½·rᵀH⁻¹r` (populate_inner_kkt = true) so the outer value AND
        // gradient are the true stationary-mode quantities rather than the raw
        // β̂ values. The optimizer's cost closure routes through this same
        // evaluator (value-only), so cost and gradient stay in sync. The
        // correction vanishes as `r → 0`, so a converged inner solve is
        // unchanged.
        let mut assembly =
            self.build_design_moving_assembly(rho, &bundle, mode, force_spectral_logdet, false)?;
        let ext_dim = ext_coords.len();
        let p_dim = ext_coords.first().map(|coord| coord.g.len()).unwrap_or(0);
        assembly.ext_coords = ext_coords;
        if mode == super::reml_outer_engine::EvalMode::ValueGradientHessian {
            // ── rho–link block ──
            //
            // Every ingredient of this pair is a PENALTY quantity: `a` is
            // `∂²(½βᵀS(λ)β)/∂ρ_k∂θ_i`, `g` is `∂(λ_k S_k β)/∂θ_i` and `b_mat` is
            // `∂(λ_k S_k)/∂θ_i`. Link-shape parameters do not enter the penalty
            // matrices at all, so all three really are zero here. Installing the
            // callback is still required: the unified Hessian builder then
            // evaluates the nonzero profiled cross terms from the first-order
            // link drifts and IFT mode responses.
            //
            // This justification is specific to the rho–link block. It does NOT
            // transfer to the link–link block below, whose second partials are
            // LIKELIHOOD quantities (#2665).
            assembly.rho_ext_pair_fn = Some(Box::new(move |_, _| {
                Ok(super::reml_outer_engine::HyperCoordPair {
                    a: 0.0,
                    g: Array1::zeros(p_dim),
                    b_mat: Array2::zeros((p_dim, p_dim)),
                    b_operator: None,
                    ld_s: 0.0,
                })
            }));

            // ── link–link block ──
            //
            // #2665: this install used to carry the same zeros as the rho–link
            // one above, under the same comment. That asserted
            // `−∂²ℓ/∂θ_i∂θ_j = 0`, i.e. that the log-likelihood has no second
            // derivative in the link-shape parameters — not a penalty statement
            // at all, and false. The analytic link–link Hessian block then
            // reduced to first-order drifts plus the IFT correction, which on
            // the SAS fixtures reads as a sign flip (`λ_min = −1721.5` where the
            // true directional curvature is `+121.6`) and refuses otherwise
            // sound fits on `hessian_psd=NO`.
            //
            // `build_link_ext_pair_callback` computes the genuine block. The
            // callback must be REPLACED, never dropped: `ext_coord_pair_fn`
            // being `Some` is what makes the unified builder evaluate the
            // profiled cross terms at all.
            let ext_pair_fn: Box<
                dyn Fn(usize, usize) -> super::reml_outer_engine::HyperCoordPairResult
                    + Send
                    + Sync,
            > = match self.build_link_ext_pair_objects(&bundle)? {
                Some(objects) => {
                    // `D_β B_i[·]`, the cross term between explicit link-parameter
                    // movement and β̂ movement in the second Hessian drift. Left at
                    // `None` it is silently dropped from every rho-link and
                    // link-link entry, which is the same class of omission as the
                    // zero pair above.
                    assembly.fixed_drift_deriv = Some(objects.drift_fn);
                    objects.pair_fn
                }
                // No flexible-link family is active, so there is no link–link
                // likelihood curvature to install. Unreachable while
                // `ext_coords` is non-empty (the same runtime link state builds
                // both), and a structural zero rather than an assumed one.
                None => Box::new(move |_, _| {
                    Ok(super::reml_outer_engine::HyperCoordPair {
                        a: 0.0,
                        g: Array1::zeros(p_dim),
                        b_mat: Array2::zeros((p_dim, p_dim)),
                        b_operator: None,
                        ld_s: 0.0,
                    })
                }),
            };
            assembly.ext_coord_pair_fn = Some(ext_pair_fn);
            assert!(ext_dim > 0);
        }
        self.assemble_and_evaluate(rho, &bundle, mode, assembly)
    }

    /// EFS evaluation with link-parameter ext_coords injected.
    pub(crate) fn compute_efs_steps_with_link_ext(
        &self,
        rho: &Array1<f64>,
    ) -> Result<gam_problem::EfsEval, EstimationError> {
        self.reject_firth_link_ext()?;
        let bundle = self.obtain_eval_bundle(rho)?;
        let mut ext_coords = self.build_link_ext_coords(&bundle)?;

        if ext_coords.is_empty() {
            return self.compute_efs_steps(rho);
        }

        // Same rotation gate as `evaluate_unified_with_link_ext`: the EFS
        // path eventually builds its assembly via `build_auto_assembly`
        // inside `evaluate_efs`, which picks original basis under the same
        // predicate.
        self.rotate_link_ext_coords_to_original(&bundle, &mut ext_coords)?;

        self.evaluate_efs(rho, &bundle, ext_coords)
    }

    /// Unified EFS bridge: auto-dispatches backend, injects ext_coords,
    /// and evaluates via `assemble_and_evaluate_efs`.
    pub(crate) fn evaluate_efs(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        ext_coords: Vec<super::reml_outer_engine::HyperCoord>,
    ) -> Result<gam_problem::EfsEval, EstimationError> {
        // #1376: force the smooth-floored spectral `log|H|` whenever a
        // design-moving ψ ext coordinate is present so the value matches the
        // gradient path's floored determinant (the LLT exact-`Σ ln σ` fast path
        // desyncs from `tr(G_ε Ḣ)` on the ψ block otherwise).
        let force_spectral_logdet = ext_coords.iter().any(|c| !c.is_penalty_like);
        let mut assembly = self.build_design_moving_assembly(
            rho,
            bundle,
            super::reml_outer_engine::EvalMode::ValueOnly,
            force_spectral_logdet,
            false,
        )?;
        assembly.ext_coords = ext_coords;
        self.assemble_and_evaluate_efs(rho, bundle, assembly)
    }
}

pub(crate) fn positive_penalty_rank_and_logdet(eigenvalues: &[f64]) -> (usize, f64) {
    let threshold = super::reml_outer_engine::positive_eigenvalue_threshold(eigenvalues);
    let rank = eigenvalues.iter().filter(|&&ev| ev > threshold).count();
    let log_det = super::reml_outer_engine::exact_pseudo_logdet(eigenvalues, threshold);
    (rank, log_det)
}

#[cfg(test)]
mod tk_math_tests {
    use super::*;
    use crate::mixture_link::{
        beta_logistic_inverse_link_jet, beta_logistic_inverse_link_pdffourth_derivative,
        beta_logistic_inverse_link_pdfthird_derivative, inverse_link_jet_for_inverse_link,
        inverse_link_pdffourth_derivative_for_inverse_link,
        inverse_link_pdfthird_derivative_for_inverse_link, mixture_inverse_link_jet,
        sas_inverse_link_jet, sas_inverse_link_pdffourth_derivative,
        sas_inverse_link_pdfthird_derivative, state_fromspec,
    };
    use crate::pirls::{VarianceJet, e_obs_from_jets};
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerCholesky;
    use gam_problem::{LinkComponent, MixtureLinkSpec};
    use ndarray::array;
    use num_dual::{Dual3_64, Dual64, DualNum, third_derivative};

    #[test]
    pub(crate) fn flat_deterministic_criterion_is_zero_for_every_rho_2623() {
        use crate::rho_prior_eval::{InvalidPriorPolicy, evaluate};
        let rho = array![-30.0, -20.0, -4.7, 0.0, 30.0];
        let eval = evaluate(&RhoPrior::Flat, &rho, InvalidPriorPolicy::HardError)
            .expect("Flat is valid at every finite rho");
        assert_eq!(eval.cost, 0.0);
        assert_eq!(eval.gradient, Array1::<f64>::zeros(rho.len()));
        assert_eq!(eval.hessian, None);
    }

    #[test]
    pub(crate) fn reml_state_does_not_rewrite_flat_before_prior_evaluation_2623() {
        let y = array![0.0, 1.0, 0.0];
        let x = array![[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]];
        let weights = Array1::ones(y.len());
        let offset = Array1::zeros(y.len());
        let penalty = array![[0.0, 0.0], [0.0, 1.0]];
        let canonical = gam_terms::construction::canonicalize_penalty_specs(
            &[PenaltySpec::Dense(penalty)],
            &[1],
            x.ncols(),
            "flat-prior regression",
        )
        .map(|(canonical, _)| canonical)
        .expect("canonicalize penalty");
        let config = RemlConfig::external(
            GlmLikelihoodSpec::canonical(LikelihoodSpec::new(
                ResponseFamily::Binomial,
                InverseLink::Standard(StandardLink::Logit),
            )),
            1e-12,
            false,
        );
        let mut state = RemlState::newwith_offset(
            y.view(),
            x,
            weights.view(),
            offset.view(),
            canonical,
            2,
            &config,
            Some(vec![1]),
            None,
            None,
        )
        .expect("build RemlState");
        state.set_rho_prior(RhoPrior::Flat);

        // −4.7 lies below the former hidden barrier gate
        // `−2 ln(10) ≈ −4.605`. The configured criterion must still be exactly
        // flat here: no response-dependent threshold is part of REML/LAML.
        let eval = state.evaluate_configured_rho_prior(&array![-4.7]);
        assert_eq!(eval.cost, 0.0);
        assert_eq!(eval.gradient, array![0.0]);
        assert_eq!(eval.hessian, None);
    }

    /// Issues #2450/#2623. The ρ-posterior samplers target
    /// `exp(−criterion(ρ))`, so they need a proper density. The deterministic
    /// criterion remains pure REML/LAML: an unset prior contributes exactly zero
    /// at every finite ρ, with no response-dependent hidden gate.
    ///
    /// Both halves have to stay true at once, and this pins them together: the
    /// The correction a sampler adds is therefore the whole PC prior, including
    /// the `+1/2` upper-tail gradient that makes the sampled density decay like
    /// `e^{−ρ/2}` instead of running flat.
    #[test]
    pub(crate) fn sampler_prior_correction_restores_the_density_the_criterion_must_not_have_2450() {
        use crate::rho_prior_eval::{
            pc_prior_rate, pc_prior_terms, rho_distribution_default_terms,
        };
        let upper = RHO_DISTRIBUTION_PC_UPPER;
        let theta = pc_prior_rate(upper, RHO_DISTRIBUTION_PC_TAIL_PROB);

        for &r in &[-30.0, -20.0, -4.7, 0.0, 5.0, 30.0] {
            assert_eq!(
                rho_distribution_default_terms(theta, r),
                pc_prior_terms(theta, r),
                "the sampler correction is the PC prior at ρ={r}"
            );
        }

        // The mechanism, made executable: the restored upper-tail gradient tends to
        // `+1/2`, so the sampled density decays like `e^{−ρ/2}`. The shortfall is
        // exactly `(θ/2)·e^{−ρ/2}`, which is below 1e-7 by ρ = 30 — the ρ box bound,
        // i.e. the far edge of the region a sampler can reach.
        let (_, tail_grad, _) = rho_distribution_default_terms(theta, 30.0);
        let shortfall = 0.5 * theta * (-0.5 * 30.0f64).exp();
        assert!(
            (0.5 - tail_grad - shortfall).abs() < 1e-15,
            "the tail shortfall must be exactly (θ/2)e^{{-ρ/2}}: {} vs {shortfall}",
            0.5 - tail_grad
        );
        assert!(
            shortfall < 1e-7,
            "the restored upper-tail gradient must have reached +1/2 by the box bound, \
             shortfall {shortfall}"
        );
    }

    #[test]
    pub(crate) fn penalty_rank_uses_actual_positive_eigenspace_not_root_rows() {
        let e = array![[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0],];
        let s = e.t().dot(&e);
        let (evals, _) = s.eigh(Side::Lower).expect("penalty eigensystem");
        let (rank, log_det) = positive_penalty_rank_and_logdet(evals.as_slice().unwrap());

        assert_eq!(rank, 1);
        assert!(
            (log_det - 2.0_f64.ln()).abs() < 1e-12,
            "logdet should use the single positive eigenvalue, got {log_det}"
        );
    }

    pub(crate) fn solve_vec(h: &Array2<f64>, rhs: &Array1<f64>) -> Array1<f64> {
        h.cholesky(Side::Lower).expect("chol(H)").solvevec(rhs)
    }

    pub(crate) fn solve_xt(h: &Array2<f64>, x: &Array2<f64>) -> Array2<f64> {
        let mut xt = x.t().to_owned();
        h.cholesky(Side::Lower)
            .expect("chol(H)")
            .solve_mat_in_place(&mut xt);
        xt
    }

    /// Closed-form TK scalar V_TK in any DualNum-compatible field, for a
    /// scalar (1×1) Hessian H.  Restricting to p = 1 keeps the matrix
    /// solve to a single division, which lets us evaluate the entire
    /// V_TK formula in Dual64 and read the analytic derivative directly
    /// from the dual part.
    ///
    /// All quantities derive from the same closed forms used by
    /// `tk_scalar_from_shared`, just expanded for the n×1 case:
    ///   K_ij = (x_i * x_j) / h
    ///   h_ii = K_ii = x_i² / h
    ///   m_i  = c_i * h_ii
    ///   y    = (Σ x_i m_i) / h          (since H⁻¹ is 1/h)
    ///   q    = Σ x_i m_i
    ///   V_TK = −¹⁄₈ Σ d_i h_ii²
    ///          + ¹⁄₁₂ Σᵢⱼ c_i c_j K_ij³
    ///          + ¹⁄₈ q · y
    pub(crate) fn tk_scalar_dual<D: DualNum<f64> + Copy>(h: D, x: &[D], c: &[D], d_arr: &[D]) -> D {
        let n = x.len();
        let inv_h = D::one() / h;
        let mut h_diag = vec![D::from(0.0); n];
        for i in 0..n {
            h_diag[i] = x[i] * x[i] * inv_h;
        }
        let mut d_term = D::from(0.0);
        for i in 0..n {
            d_term += d_arr[i] * h_diag[i] * h_diag[i];
        }
        d_term *= D::from(-0.125);

        let mut c_term = D::from(0.0);
        for i in 0..n {
            for j in 0..n {
                let k_ij = x[i] * x[j] * inv_h;
                c_term += c[i] * c[j] * k_ij * k_ij * k_ij;
            }
        }
        c_term *= D::from(1.0 / 12.0);

        let mut q = D::from(0.0);
        for i in 0..n {
            q += x[i] * c[i] * h_diag[i];
        }
        let q_term = D::from(0.125) * q * q * inv_h;

        d_term + c_term + q_term
    }

    /// Verify that `tk_gradient_from_shared` computes the exact analytic
    /// directional derivative ∂V_TK/∂θ along a hand-chosen direction
    /// (h_dot, x_dot, c_dot = d⊙η_dot, d_dot = e⊙η_dot).
    ///
    /// Reference is computed via dual-number AD on the closed-form
    /// scalar in [`tk_scalar_dual`].  The setup uses p = 1 so the matrix solve
    /// inside H reduces to a scalar division, which Dual64 handles
    /// natively.
    #[test]
    pub(crate) fn tierney_kadane_gradient_matches_dual_ad_reference_scalarhessian() {
        // p = 1, n = 4 toy problem.
        let x_vec = vec![1.3_f64, -0.4, 0.7, -0.9];
        let h_val = 2.5_f64;
        let c = array![0.21_f64, -0.13, 0.18, 0.07];
        let d = array![-0.05_f64, 0.09, 0.04, -0.07];
        let e = array![0.03_f64, -0.04, 0.02, 0.018];
        let eta_dot = array![0.11_f64, -0.06, 0.07, -0.085];
        let x_dot_vec = vec![0.025_f64, -0.018, 0.022, -0.014];
        let h_dot_val = 0.07_f64;

        // Build dual versions of (h, x, c, d) at θ = 0 with derivatives
        // (h_dot, x_dot, c_dot = d ⊙ η_dot, d_dot = e ⊙ η_dot).  This is
        // the same chain rule the production code applies internally.
        let h_dual = Dual64::new(h_val, h_dot_val);
        let x_dual: Vec<Dual64> = x_vec
            .iter()
            .zip(x_dot_vec.iter())
            .map(|(&v, &dv)| Dual64::new(v, dv))
            .collect();
        let c_dual: Vec<Dual64> = c
            .iter()
            .zip(d.iter().zip(eta_dot.iter()))
            .map(|(&cv, (&dv, &edot))| Dual64::new(cv, dv * edot))
            .collect();
        let d_dual: Vec<Dual64> = d
            .iter()
            .zip(e.iter().zip(eta_dot.iter()))
            .map(|(&dv, (&ev, &edot))| Dual64::new(dv, ev * edot))
            .collect();

        let v_tk_dual = tk_scalar_dual(h_dual, &x_dual, &c_dual, &d_dual);
        let dv_tk_ad = v_tk_dual.eps;
        let v_tk_value = v_tk_dual.re;

        // Sanity-check the closed-form scalar against the production
        // `tk_scalar_from_shared` at θ = 0.
        let x_mat = Array2::from_shape_vec((4, 1), x_vec.clone()).unwrap();
        let h_mat = Array2::from_shape_vec((1, 1), vec![h_val]).unwrap();
        let z_mat = solve_xt(&h_mat, &x_mat);
        let solve = |rhs: &Array1<f64>| -> Result<Array1<f64>, EstimationError> {
            Ok(solve_vec(&h_mat, rhs))
        };
        let shared = RemlState::tk_shared_intermediates(
            &x_mat,
            &z_mat,
            &c,
            "tk scalar dual baseline",
            &solve,
        )
        .expect("shared TK intermediates");
        let mut gram = Array2::<f64>::zeros((TK_BLOCK_SIZE, TK_BLOCK_SIZE));
        let v_tk_prod = RemlState::tk_scalar_from_shared(&x_mat, &z_mat, &d, &shared, &mut gram)
            .expect("TK scalar (production)");
        let scalar_rel =
            (v_tk_value - v_tk_prod).abs() / v_tk_value.abs().max(v_tk_prod.abs()).max(1.0e-14);
        assert!(
            scalar_rel < 1.0e-12,
            "TK scalar mismatch (production vs closed-form): prod={v_tk_prod:.12e}, dual_re={v_tk_value:.12e}, rel={scalar_rel:.3e}"
        );

        // Production analytic derivative through the same
        // `tk_gradient_from_shared` path that runs in REML evaluation.
        // We treat the derivative as a single ext coordinate so the
        // returned gradient[0] is precisely ∂V_TK/∂θ.
        let h_dot_mat = Array2::from_shape_vec((1, 1), vec![h_dot_val]).unwrap();
        let x_dot_mat = Array2::from_shape_vec((4, 1), x_dot_vec.clone()).unwrap();
        let gradient = RemlState::tk_gradient_from_shared(
            &x_mat,
            &z_mat,
            &c,
            &d,
            &e,
            &[],
            &[],
            &[h_dot_mat],
            &[Some(eta_dot.clone())],
            &[Some(x_dot_mat)],
            &[Array1::<f64>::zeros(x_mat.nrows())],
            &shared,
            &mut gram,
        )
        .expect("analytic TK derivative");
        let analytic = gradient[0];

        let rel = (analytic - dv_tk_ad).abs() / analytic.abs().max(dv_tk_ad.abs()).max(1.0e-14);
        assert!(
            rel < 1.0e-12,
            "Tierney-Kadane analytic c/d propagation does not match Dual64 AD reference: analytic={analytic:.12e}, ad={dv_tk_ad:.12e}, rel={rel:.3e}"
        );
    }

    // ---------------------------------------------------------------------
    //  Analytic e_i = ∂³W_obs/∂η³ vs. Dual3 AD across non-Logit links.
    //
    //  These tests verify the general observed-Hessian path that
    //  `RemlState::hessian_cde_arrays` invokes for every non-canonical link
    //  (Probit, CLogLog, SAS, BetaLogistic, Mixture).  The reference is
    //  `num_dual::third_derivative`, which evaluates W_obs(η₀+δ) in
    //  third-order dual arithmetic and extracts ∂³W_obs/∂δ³ at δ=0
    //  symbolically.
    //
    //  The trick is that Dual3 only carries (re, v1, v2, v3) so any
    //  Taylor truncation of μ to order δ³ is propagated *exactly* through
    //  Dual3 arithmetic.  We therefore parametrise μ(δ), μ'(δ), μ''(δ)
    //  as length-(4..6) Taylor polynomials whose coefficients come from
    //  the *independently derived* closed-form helpers in
    //  `mixture_link.rs` (μ⁽ᵏ⁾(η₀) for k ∈ 0..5).  This makes the test
    //  link-agnostic: the same AD machinery validates the polynomial
    //  formula in `pirls::e_obs_from_jets` for every link.
    // ---------------------------------------------------------------------

    /// Build a Dual3 polynomial in δ representing
    ///   μ(η₀ + δ) ≈ Σ_{k=0..5} μ⁽ᵏ⁾(η₀)·δᵏ/k!
    /// truncated at δ³ – Dual3's arithmetic discards higher-order terms
    /// anyway, so the propagated (re, v1, v2, v3) match the analytic
    /// values μ⁽⁰⁾..μ⁽³⁾(η₀) exactly.
    pub(crate) fn taylor_mu_dual3(delta: Dual3_64, h0: f64, h1: f64, h2: f64, h3: f64) -> Dual3_64 {
        let inv2 = 0.5_f64;
        let inv6 = 1.0_f64 / 6.0_f64;
        let d2 = delta * delta;
        let d3 = d2 * delta;
        Dual3_64::from_re(h0) + delta * h1 + d2 * (h2 * inv2) + d3 * (h3 * inv6)
    }

    /// Same Taylor expansion as [`taylor_mu_dual3`] but starting one order
    /// later in the η-jet, so that the resulting Dual3 represents
    ///   ∂μ/∂η at η₀+δ ≈ Σ_{k=0..4} μ⁽ᵏ⁺¹⁾(η₀)·δᵏ/k!
    /// (used as the closed-form `h1(δ)` carrier inside W_obs).
    pub(crate) fn taylor_mu_eta_dual3(
        delta: Dual3_64,
        h1: f64,
        h2: f64,
        h3: f64,
        h4: f64,
    ) -> Dual3_64 {
        let inv2 = 0.5_f64;
        let inv6 = 1.0_f64 / 6.0_f64;
        let d2 = delta * delta;
        let d3 = d2 * delta;
        Dual3_64::from_re(h1) + delta * h2 + d2 * (h3 * inv2) + d3 * (h4 * inv6)
    }

    /// Closed-form `h2(δ)` carrier (= ∂²μ/∂η² at η₀+δ) as a Dual3 Taylor
    /// polynomial – picks up `h5` in its δ³ coefficient.
    pub(crate) fn taylor_mu_etaeta_dual3(
        delta: Dual3_64,
        h2: f64,
        h3: f64,
        h4: f64,
        h5: f64,
    ) -> Dual3_64 {
        let inv2 = 0.5_f64;
        let inv6 = 1.0_f64 / 6.0_f64;
        let d2 = delta * delta;
        let d3 = d2 * delta;
        Dual3_64::from_re(h2) + delta * h3 + d2 * (h4 * inv2) + d3 * (h5 * inv6)
    }

    /// Closed-form W_obs for a binomial likelihood with arbitrary link:
    ///   W_obs(η) = h₁²/(φV) − (y−μ)·(h₂·V − h₁²·V_μ)/(φV²)
    /// where V(μ)=μ(1−μ) and V_μ(μ)=1−2μ.  Built entirely from the three
    /// Taylor carriers (mu, mu_eta, mu_etaeta) using only num_dual ops.
    pub(crate) fn binomial_w_obs_dual3(
        mu: Dual3_64,
        mu_eta: Dual3_64,
        mu_etaeta: Dual3_64,
        y: f64,
        phi: f64,
    ) -> Dual3_64 {
        let one = Dual3_64::from_re(1.0);
        let two = Dual3_64::from_re(2.0);
        let v = mu * (one - mu);
        let v_mu = one - two * mu;
        let h1sq = mu_eta * mu_eta;
        // φ enters as a constant scalar — fold it into the existing
        // Dual3 multiplications via `Mul<F>` instead of allocating a new
        // Dual3 carrier (mathematically identical, just lighter).
        let phi_v = v * phi;
        let fisher = h1sq / phi_v;
        let resid = Dual3_64::from_re(y) - mu;
        let t_prime = (mu_etaeta * v - h1sq * v_mu) / (phi_v * v);
        fisher - resid * t_prime
    }

    /// Drive `pirls::e_obs_from_jets` and Dual3 AD for the same scalar
    /// fixture and assert the analytic 3rd-η-derivative of W_obs matches
    /// the AD reference to floating-point tolerance.
    pub(crate) fn assert_e_obs_matches_dual3_ad(
        link_label: &str,
        eta0: f64,
        y: f64,
        h0: f64,
        h1: f64,
        h2: f64,
        h3: f64,
        h4: f64,
        h5: f64,
        phi: f64,
        tol: f64,
    ) {
        let v = h0 * (1.0 - h0);
        let vj = VarianceJet::bernoulli(h0);
        assert!(
            v.is_finite() && v > 0.0,
            "fixture {link_label} (eta={eta0}) has degenerate V(μ)={v}; pick a non-saturated point"
        );
        let analytic = e_obs_from_jets(y - h0, h1, h2, h3, h4, h5, vj, phi, 1.0);

        let (_, _, _, d3_w) = third_derivative(
            |delta| {
                let mu = taylor_mu_dual3(delta, h0, h1, h2, h3);
                let mu_eta = taylor_mu_eta_dual3(delta, h1, h2, h3, h4);
                let mu_etaeta = taylor_mu_etaeta_dual3(delta, h2, h3, h4, h5);
                binomial_w_obs_dual3(mu, mu_eta, mu_etaeta, y, phi)
            },
            0.0_f64,
        );

        let scale = analytic.abs().max(d3_w.abs()).max(1.0e-12);
        let rel = (analytic - d3_w).abs() / scale;
        assert!(
            rel < tol,
            "{link_label}: analytic e_obs ({analytic:.12e}) does not match Dual3 AD ({d3_w:.12e}) at eta={eta0}, y={y}; rel={rel:.3e}"
        );
    }

    /// Probit + Bernoulli: closed-form e_obs (via `pirls::e_obs_from_jets`)
    /// matches the Dual3-AD third η-derivative of W_obs at every fixture
    /// point.  This is the production link for large-scale GAMLSS
    /// marginal-slope inference, so we cover both shoulders and the
    /// origin to exercise the (η³,η²,η) polynomial structure of the
    /// Probit jets.
    #[test]
    pub(crate) fn e_obs_from_jets_matches_dual3_ad_probit_bernoulli() {
        let etas = [-1.4_f64, -0.4, 0.0, 0.6, 1.3];
        let ys = [0.0_f64, 1.0];
        let probit = InverseLink::Standard(StandardLink::Probit);
        for &eta in &etas {
            let jet = inverse_link_jet_for_inverse_link(&probit, eta).expect("probit jet");
            let h4 =
                inverse_link_pdfthird_derivative_for_inverse_link(&probit, eta).expect("probit h4");
            let h5 = inverse_link_pdffourth_derivative_for_inverse_link(&probit, eta)
                .expect("probit h5");
            for &y in &ys {
                assert_e_obs_matches_dual3_ad(
                    "probit", eta, y, jet.mu, jet.d1, jet.d2, jet.d3, h4, h5, 1.0, 1.0e-9,
                );
            }
        }
    }

    /// CLogLog + Bernoulli: same AD vs analytic check.  CLogLog is the
    /// canonical hazard-link for survival models so its W_obs has a
    /// non-trivial residual term that exercises the full (h₁..h₅,
    /// V₀..V₂) polynomial composition inside `e_obs_from_jets`.
    #[test]
    pub(crate) fn e_obs_from_jets_matches_dual3_ad_cloglog_bernoulli() {
        let etas = [-1.6_f64, -0.5, 0.0, 0.4, 1.2];
        let ys = [0.0_f64, 1.0];
        let cloglog = InverseLink::Standard(StandardLink::CLogLog);
        for &eta in &etas {
            let jet = inverse_link_jet_for_inverse_link(&cloglog, eta).expect("cloglog jet");
            let h4 = inverse_link_pdfthird_derivative_for_inverse_link(&cloglog, eta)
                .expect("cloglog h4");
            let h5 = inverse_link_pdffourth_derivative_for_inverse_link(&cloglog, eta)
                .expect("cloglog h5");
            for &y in &ys {
                assert_e_obs_matches_dual3_ad(
                    "cloglog", eta, y, jet.mu, jet.d1, jet.d2, jet.d3, h4, h5, 1.0, 1.0e-9,
                );
            }
        }
    }

    /// Logit + Bernoulli (canonical fast-path consistency check):
    /// `hessian_cde_arrays` ships canonical Logit through a dedicated
    /// fast path that returns `pw·μ⁽⁴⁾(η)` (since W = h₁ for the
    /// canonical pairing).  Independently, the *general* observed-Hessian
    /// path in `pirls::e_obs_from_jets` must produce the identical value
    /// when evaluated on the same Logit jets, otherwise the two paths
    /// would disagree on outer-gradient propagation.  We additionally
    /// sanity-check both quantities against Dual3 AD.
    #[test]
    pub(crate) fn e_obs_from_jets_matches_dual3_ad_logit_bernoulli_canonical_consistency() {
        let etas = [-1.7_f64, -0.6, 0.0, 0.5, 1.4];
        let ys = [0.0_f64, 1.0];
        let logit = InverseLink::Standard(StandardLink::Logit);
        for &eta in &etas {
            let jet = inverse_link_jet_for_inverse_link(&logit, eta).expect("logit jet");
            let h4 =
                inverse_link_pdfthird_derivative_for_inverse_link(&logit, eta).expect("logit h4");
            let h5 =
                inverse_link_pdffourth_derivative_for_inverse_link(&logit, eta).expect("logit h5");

            // The (y−μ) residual term in the general formula must drop
            // out when y is replaced by μ; pick y = μ to isolate
            // W_F = h₁²/V = h₁ on the Logit canonical pairing and confirm
            // that path returns h⁽⁴⁾, which is exactly the value the
            // canonical fast-path stores in `e_array`.
            let canonical_fast_path = h4; // W = h₁ ⇒ ∂³W/∂η³ = h⁽⁴⁾.
            let general_at_y_eq_mu = e_obs_from_jets(
                0.0,
                jet.d1,
                jet.d2,
                jet.d3,
                h4,
                h5,
                VarianceJet::bernoulli(jet.mu),
                1.0,
                1.0,
            );
            let rel_fast = (general_at_y_eq_mu - canonical_fast_path).abs()
                / canonical_fast_path.abs().max(1.0e-12);
            assert!(
                rel_fast < 1.0e-10,
                "Logit canonical fast path ({canonical_fast_path:.12e}) does not match general e_obs at y=μ ({general_at_y_eq_mu:.12e}) at eta={eta}; rel={rel_fast:.3e}"
            );

            for &y in &ys {
                assert_e_obs_matches_dual3_ad(
                    "logit", eta, y, jet.mu, jet.d1, jet.d2, jet.d3, h4, h5, 1.0, 1.0e-9,
                );
            }
        }
    }

    /// SAS + Bernoulli: validate `e_obs_from_jets` against Dual3 AD using
    /// the closed-form SAS jets `(μ, h₁..h₃)` from `sas_inverse_link_jet`
    /// plus the analytic `h₄, h₅` helpers.  Two SAS shape parameters are
    /// covered to exercise both the symmetric (ε≈0) and skewed regimes.
    #[test]
    pub(crate) fn e_obs_from_jets_matches_dual3_ad_sas_bernoulli() {
        let etas = [-1.1_f64, -0.3, 0.0, 0.5, 1.0];
        let ys = [0.0_f64, 1.0];
        let configs = [(-0.25_f64, 0.35_f64), (0.4_f64, -0.2_f64)];
        for &(epsilon, log_delta) in &configs {
            let state = crate::mixture_link::sas_link_state_from_raw(epsilon, log_delta)
                .expect("sas state");
            let link = InverseLink::Sas(state);
            for &eta in &etas {
                let jet = sas_inverse_link_jet(eta, state.epsilon, state.log_delta)
                    .expect("finite SAS eta");
                let h4 = sas_inverse_link_pdfthird_derivative(eta, state.epsilon, state.log_delta)
                    .expect("finite SAS eta");
                let h5 = sas_inverse_link_pdffourth_derivative(eta, state.epsilon, state.log_delta)
                    .expect("finite SAS eta");
                // Cross-check the Result-returning dispatch path used by
                // `hessian_cde_arrays` against the direct closed-form
                // helpers — both must return the same h₄, h₅.
                let h4_dispatch = inverse_link_pdfthird_derivative_for_inverse_link(&link, eta)
                    .expect("sas h4 via dispatch");
                let h5_dispatch = inverse_link_pdffourth_derivative_for_inverse_link(&link, eta)
                    .expect("sas h5 via dispatch");
                assert!(
                    (h4 - h4_dispatch).abs() <= 1.0e-12 * h4.abs().max(1.0),
                    "sas h4 dispatch mismatch at eta={eta}, eps={epsilon}, log_delta={log_delta}: direct={h4} dispatch={h4_dispatch}"
                );
                assert!(
                    (h5 - h5_dispatch).abs() <= 1.0e-12 * h5.abs().max(1.0),
                    "sas h5 dispatch mismatch at eta={eta}, eps={epsilon}, log_delta={log_delta}: direct={h5} dispatch={h5_dispatch}"
                );
                for &y in &ys {
                    assert_e_obs_matches_dual3_ad(
                        "sas", eta, y, jet.mu, jet.d1, jet.d2, jet.d3, h4, h5, 1.0, 1.0e-9,
                    );
                }
            }
        }
    }

    /// BetaLogistic + Bernoulli: the third production-grade flexible link
    /// shipped by the GAMLSS marginal-slope family.  Same Dual3 AD test
    /// against `e_obs_from_jets`, exercised at two (delta, ε) shape pairs.
    #[test]
    pub(crate) fn e_obs_from_jets_matches_dual3_ad_beta_logistic_bernoulli() {
        let etas = [-1.0_f64, -0.25, 0.0, 0.4, 0.9];
        let ys = [0.0_f64, 1.0];
        let configs = [(0.18_f64, -0.22_f64), (-0.3_f64, 0.4_f64)];
        for &(epsilon, log_delta) in &configs {
            let delta = log_delta.exp();
            let state = SasLinkState {
                epsilon,
                log_delta,
                delta,
            };
            let link = InverseLink::BetaLogistic(state);
            for &eta in &etas {
                let jet = beta_logistic_inverse_link_jet(eta, state.log_delta, state.epsilon);
                let h4 = beta_logistic_inverse_link_pdfthird_derivative(
                    eta,
                    state.log_delta,
                    state.epsilon,
                );
                let h5 = beta_logistic_inverse_link_pdffourth_derivative(
                    eta,
                    state.log_delta,
                    state.epsilon,
                );
                let h4_dispatch = inverse_link_pdfthird_derivative_for_inverse_link(&link, eta)
                    .expect("beta-logistic h4 dispatch");
                let h5_dispatch = inverse_link_pdffourth_derivative_for_inverse_link(&link, eta)
                    .expect("beta-logistic h5 dispatch");
                assert!(
                    (h4 - h4_dispatch).abs() <= 1.0e-12 * h4.abs().max(1.0),
                    "beta-logistic h4 dispatch mismatch at eta={eta}: direct={h4} dispatch={h4_dispatch}"
                );
                assert!(
                    (h5 - h5_dispatch).abs() <= 1.0e-12 * h5.abs().max(1.0),
                    "beta-logistic h5 dispatch mismatch at eta={eta}: direct={h5} dispatch={h5_dispatch}"
                );
                for &y in &ys {
                    assert_e_obs_matches_dual3_ad(
                        "beta-logistic",
                        eta,
                        y,
                        jet.mu,
                        jet.d1,
                        jet.d2,
                        jet.d3,
                        h4,
                        h5,
                        1.0,
                        1.0e-9,
                    );
                }
            }
        }
    }

    /// Mixture-of-links + Bernoulli: μ is a convex combination of standard
    /// component inverse links, so every η-derivative is the matching
    /// convex combination of the per-component derivatives.  We cover a
    /// 4-component Probit/Logit/CLogLog/Cauchit mixture to exercise the
    /// dispatch path inside `inverse_link_pdf{third,fourth}_derivative_for_inverse_link`.
    #[test]
    pub(crate) fn e_obs_from_jets_matches_dual3_ad_mixture_bernoulli() {
        let spec = MixtureLinkSpec {
            components: vec![
                LinkComponent::Probit,
                LinkComponent::Logit,
                LinkComponent::CLogLog,
                LinkComponent::Cauchit,
            ],
            initial_rho: Array1::from_vec(vec![0.35, -0.45, 0.2]),
        };
        let state = state_fromspec(&spec).expect("mixture state");
        let link = InverseLink::Mixture(state.clone());
        let etas = [-1.2_f64, -0.4, 0.0, 0.5, 1.1];
        let ys = [0.0_f64, 1.0];
        for &eta in &etas {
            let jet = mixture_inverse_link_jet(&state, eta);
            let h4 = inverse_link_pdfthird_derivative_for_inverse_link(&link, eta)
                .expect("mixture h4 dispatch");
            let h5 = inverse_link_pdffourth_derivative_for_inverse_link(&link, eta)
                .expect("mixture h5 dispatch");
            for &y in &ys {
                assert_e_obs_matches_dual3_ad(
                    "mixture", eta, y, jet.mu, jet.d1, jet.d2, jet.d3, h4, h5, 1.0, 1.0e-9,
                );
            }
        }
    }
}

#[cfg(test)]
mod lm_lambda_warm_start_tests {
    use super::lm_lambda_warm_start_hint;

    #[test]
    pub(crate) fn pathological_cached_lambdas_fall_through_to_the_undamped_start() {
        // Non-finite or non-positive cached values must return None so PIRLS
        // starts undamped; a pathological cache slot cannot poison the start.
        assert_eq!(lm_lambda_warm_start_hint(f64::NAN, 5, true), None);
        assert_eq!(lm_lambda_warm_start_hint(f64::INFINITY, 5, true), None);
        assert_eq!(lm_lambda_warm_start_hint(0.0, 5, true), None);
        assert_eq!(lm_lambda_warm_start_hint(-1e-3, 5, true), None);
    }

    #[test]
    pub(crate) fn no_feedback_yet_falls_through_to_the_undamped_start() {
        // (last_iters == 0, last_converged == false) is the sentinel
        // `clear_warm_start_adaptive_signals` writes — there is no previous
        // solve whose damping could be reused.
        assert_eq!(lm_lambda_warm_start_hint(1e-5, 0, false), None);
    }

    #[test]
    pub(crate) fn a_recorded_damping_passes_through_unchanged() {
        // The hint carries the previous solve's damping as it was; the only
        // clamp is PIRLS's own arithmetic window, owned by `loop_guard`.
        for &(lambda, iters, converged) in &[
            (1e-12, 1, true),
            (1e-9, 2, true),
            (1e-5, 5, true),
            (0.5, 12, true),
            (2.0, 12, true),
            (0.5, 5, false),
        ] {
            assert_eq!(lm_lambda_warm_start_hint(lambda, iters, converged), Some(lambda));
        }
    }
}

#[cfg(test)]
mod ift_warm_start_tests {
    use super::*;
    use gam_linalg::matrix::SymmetricMatrix;
    use gam_terms::construction::CanonicalPenalty;
    use ndarray::Array2;

    #[test]
    pub(crate) fn joint_ift_cache_rejects_pending_theta_when_extended_hyperparameters_change() {
        let cache = super::IftJointModeResponseRuntimeCache {
            theta: Array1::from_vec(vec![0.1, -0.2, 0.5]),
            rho_dim: 2,
            beta_original: Array1::from_vec(vec![1.0]),
            mode_response_cols: Array2::zeros((1, 3)),
            active_constraints: false,
        };
        let pending_theta = Array1::from_vec(vec![0.1, -0.2, 0.9]);
        let new_rho = Array1::from_vec(vec![0.1, -0.2]);

        assert!(
            !super::joint_ift_cache_matches_theta(&cache, &pending_theta, &new_rho),
            "extended hyperparameters must participate in joint IFT cache validity"
        );
    }

    /// Test-only entry into `predict_warm_start_beta_ift_inner_with_outcome`
    /// that drops the outcome — the production
    /// `RemlState::predict_warm_start_beta_ift_with_outcome` path uses the
    /// outcome to bookkeep the IFT cache, but the regression tests below
    /// only assert on `Coefficients`.
    pub(crate) fn predict_warm_start_beta_ift_inner(
        cache: &super::IftWarmStartCache,
        canonical_penalties: &[CanonicalPenalty],
        new_rho: &Array1<f64>,
        p: usize,
        trust_radius: Option<f64>,
    ) -> Option<Coefficients> {
        super::predict_warm_start_beta_ift_inner_with_outcome(
            cache,
            canonical_penalties,
            new_rho,
            p,
            trust_radius,
            None,
        )
        .map(|(coef, _outcome)| coef)
    }

    /// Variant taking a pre-built `&dyn FactorizedSystem` so the caller can
    /// reuse a cached Cholesky factor across successive predict calls. The
    /// negative-test below verifies the factor argument is actually consumed
    /// (vs silently ignored) by the inner-with-outcome path.
    pub(super) fn predict_warm_start_beta_ift_with_factor(
        cache: &super::IftWarmStartCache,
        canonical_penalties: &[CanonicalPenalty],
        new_rho: &Array1<f64>,
        p: usize,
        trust_radius: Option<f64>,
        factor_override: &dyn gam_linalg::matrix::FactorizedSystem,
    ) -> Option<Coefficients> {
        super::predict_warm_start_beta_ift_inner_with_outcome(
            cache,
            canonical_penalties,
            new_rho,
            p,
            trust_radius,
            Some(factor_override),
        )
        .map(|(coef, _outcome)| coef)
    }

    /// Build a CanonicalPenalty from a dense p×p SPD-ish penalty matrix by
    /// taking its eigendecomposition and packing the positive-eigenvalue
    /// components into the `rank × p` root.
    pub(crate) fn dense_canonical_from_local(local: Array2<f64>, p: usize) -> CanonicalPenalty {
        use faer::Side;
        use gam_linalg::faer_ndarray::FaerEigh;
        let (evals, evecs) = local.eigh(Side::Lower).expect("eigh penalty");
        let mut rows: Vec<Array1<f64>> = Vec::new();
        let mut positive_eigenvalues: Vec<f64> = Vec::new();
        for (idx, &lam) in evals.iter().enumerate() {
            if lam > 1e-12 {
                let scale = lam.sqrt();
                let v = evecs.column(idx).to_owned();
                rows.push(v.mapv(|x| x * scale));
                positive_eigenvalues.push(lam);
            }
        }
        let rank = rows.len();
        let mut root = Array2::<f64>::zeros((rank, p));
        for (i, row) in rows.iter().enumerate() {
            for j in 0..p {
                root[[i, j]] = row[j];
            }
        }
        let nullity = p - rank;
        CanonicalPenalty {
            root: root.into_shared(),
            col_range: 0..p,
            total_dim: p,
            nullity,
            local: local.into_shared(),
            positive_eigenvalues,
            op: None,
        }
    }

    /// Verify the IFT predictor satisfies the linearized FOC:
    /// `H_pen · (β_predict − β_cur) ≈ −Σ_k Δρ_k · e^{ρ_k} · S_k · β_cur`.
    /// Tested in the original-basis path (`frame_was_original = true`).
    #[test]
    pub(crate) fn ift_predictor_satisfies_linearized_foc_original_basis() {
        let p = 5usize;
        // Hand-built S_1, S_2 — diagonal-dominant SPD blocks so the
        // local matrices have full rank and the FOC is non-trivial.
        let s1 = Array2::from_shape_vec(
            (p, p),
            vec![
                2.0, 0.3, 0.0, 0.0, 0.0, 0.3, 2.5, 0.4, 0.0, 0.0, 0.0, 0.4, 1.8, 0.2, 0.0, 0.0,
                0.0, 0.2, 1.2, 0.1, 0.0, 0.0, 0.0, 0.1, 1.5,
            ],
        )
        .unwrap();
        let s2 = Array2::from_shape_vec(
            (p, p),
            vec![
                1.1, 0.0, 0.2, 0.0, 0.1, 0.0, 0.9, 0.0, 0.3, 0.0, 0.2, 0.0, 1.4, 0.0, 0.2, 0.0,
                0.3, 0.0, 1.7, 0.0, 0.1, 0.0, 0.2, 0.0, 2.1,
            ],
        )
        .unwrap();
        let cp1 = dense_canonical_from_local(s1.clone(), p);
        let cp2 = dense_canonical_from_local(s2.clone(), p);
        let canonical = vec![cp1, cp2];

        // Cached β at converged solve.
        let beta_cur = ndarray::array![0.4, -0.7, 0.2, 0.9, -0.3];
        // Cached ρ.
        let rho_cur = ndarray::array![0.2_f64, -0.1];
        // H_pen at the cached solve. Doesn't have to literally equal
        // ∇²D + Σ e^ρ_k S_k for the linear-FOC check; it just has to
        // be SPD and consistent with what the predictor uses. Keep it
        // simple: use ∇²D = identity and add the penalties.
        let mut h_pen = Array2::<f64>::eye(p);
        for (k_idx, cp) in canonical.iter().enumerate() {
            let lam = rho_cur[k_idx].exp();
            for i in 0..p {
                for j in 0..p {
                    h_pen[[i, j]] += lam * cp.local[[i, j]];
                }
            }
        }

        let cache = super::super::IftWarmStartCache {
            beta_original: beta_cur.clone(),
            rho: rho_cur.clone(),
            penalized_hessian_transformed: SymmetricMatrix::Dense(h_pen.clone()),
            qs: Array2::eye(p),
            frame_was_original: true,
            lambda_s_beta_blocks: None,
        };

        // Small Δρ — well within the 2.0 cap.
        let new_rho = ndarray::array![0.25_f64, -0.05];
        let predicted = predict_warm_start_beta_ift_inner(&cache, &canonical, &new_rho, p, None)
            .expect("IFT predictor should accept small Δρ");

        // Check the linearized FOC residual:
        //   H_pen · (β_pred − β_cur) + Σ_k Δρ_k · e^{ρ_k} · S_k · β_cur ≈ 0
        let dbeta = &predicted.0 - &beta_cur;
        let lhs = h_pen.dot(&dbeta);
        let mut rhs = Array1::<f64>::zeros(p);
        for (k_idx, cp) in canonical.iter().enumerate() {
            let drho = new_rho[k_idx] - rho_cur[k_idx];
            let scale = drho * rho_cur[k_idx].exp();
            let sb = cp.local.dot(&beta_cur);
            for i in 0..p {
                rhs[i] += scale * sb[i];
            }
        }
        // residual should be tiny (linear-FOC is exactly satisfied by the IFT
        // predictor up to factorization round-off).
        let residual: f64 = lhs
            .iter()
            .zip(rhs.iter())
            .map(|(&a, &b)| (a + b) * (a + b))
            .sum::<f64>()
            .sqrt();
        let scale: f64 = rhs.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        assert!(
            residual / scale < 1e-9,
            "IFT predictor violates linearized FOC: residual {residual:.3e}, scale {scale:.3e}"
        );

        // β_predict should be different from β_cur (otherwise the predictor
        // is a no-op and the test is meaningless).
        let dbeta_norm: f64 = dbeta.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(
            dbeta_norm > 1e-6,
            "IFT predictor produced zero β-update; check that Δρ propagated"
        );
    }

    /// The lambda_s_beta_blocks precompute path (commit 2f2670b7) must
    /// produce BIT-EQUIVALENT output to the inline-mat-vec fallback.
    /// The 4 existing IFT tests pass `None` for the precompute field,
    /// leaving the fast path untested. This test populates the field
    /// from the same penalties the fallback would use and asserts both
    /// β_predict are identical to ~floating-point round-off.
    #[test]
    pub(crate) fn ift_predictor_precompute_path_matches_inline_path() {
        let p = 5usize;
        let s1 = Array2::from_shape_vec(
            (p, p),
            vec![
                1.0, 0.2, 0.0, 0.0, 0.0, 0.2, 1.5, 0.1, 0.0, 0.0, 0.0, 0.1, 1.3, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
        )
        .unwrap();
        let s2 = Array2::from_shape_vec(
            (p, p),
            vec![
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.1, 0.05, 0.0, 0.0,
                0.0, 0.05, 1.7, 0.0, 0.0, 0.0, 0.0, 0.0, 2.1,
            ],
        )
        .unwrap();
        let cp1 = dense_canonical_from_local(s1, p);
        let cp2 = dense_canonical_from_local(s2, p);
        let canonical = vec![cp1.clone(), cp2.clone()];

        let beta_cur = ndarray::array![0.4_f64, -0.7, 0.2, 0.9, -0.3];
        let rho_cur = ndarray::array![0.2_f64, -0.1];

        // Build H_pen consistently with the cached solve.
        let mut h_pen = Array2::<f64>::eye(p);
        for (k_idx, cp) in canonical.iter().enumerate() {
            let lam = rho_cur[k_idx].exp();
            for i in 0..p {
                for j in 0..p {
                    h_pen[[i, j]] += lam * cp.local[[i, j]];
                }
            }
        }

        // Precompute the per-penalty `S_k · β_cur` blocks the same way
        // updatewarm_start_from does at cache-write time.
        let lambda_s_beta_blocks: Vec<ndarray::Array1<f64>> = canonical
            .iter()
            .map(|cp| {
                let r = &cp.col_range;
                let beta_block = beta_cur.slice(s![r.start..r.end]);
                cp.local.dot(&beta_block)
            })
            .collect();

        let cache_inline = super::super::IftWarmStartCache {
            beta_original: beta_cur.clone(),
            rho: rho_cur.clone(),
            penalized_hessian_transformed: SymmetricMatrix::Dense(h_pen.clone()),
            qs: Array2::eye(p),
            frame_was_original: true,
            lambda_s_beta_blocks: None,
        };
        let cache_precompute = super::super::IftWarmStartCache {
            beta_original: beta_cur.clone(),
            rho: rho_cur.clone(),
            penalized_hessian_transformed: SymmetricMatrix::Dense(h_pen.clone()),
            qs: Array2::eye(p),
            frame_was_original: true,
            lambda_s_beta_blocks: Some(lambda_s_beta_blocks),
        };

        let new_rho = ndarray::array![0.25_f64, -0.05];
        let predicted_inline =
            predict_warm_start_beta_ift_inner(&cache_inline, &canonical, &new_rho, p, None)
                .expect("inline-path predict");
        let predicted_precompute =
            predict_warm_start_beta_ift_inner(&cache_precompute, &canonical, &new_rho, p, None)
                .expect("precompute-path predict");

        // Bit-equivalent: the precompute path multiplies and accumulates
        // in the same order as the inline path, so the two should agree
        // to round-off at most a few ULPs.
        for i in 0..p {
            let diff = (predicted_inline.0[i] - predicted_precompute.0[i]).abs();
            assert!(
                diff < 1e-12,
                "precompute and inline IFT paths diverged at index {i}: \
                 inline={} precompute={} diff={:.3e}",
                predicted_inline.0[i],
                predicted_precompute.0[i],
                diff,
            );
        }

        // Defensive: if the precompute length disagrees with
        // canonical_penalties.len(), the predictor must fall back to
        // inline-mat-vec rather than mis-indexing.
        let cache_wrong_len = super::super::IftWarmStartCache {
            beta_original: beta_cur.clone(),
            rho: rho_cur.clone(),
            penalized_hessian_transformed: SymmetricMatrix::Dense(h_pen.clone()),
            qs: Array2::eye(p),
            frame_was_original: true,
            lambda_s_beta_blocks: Some(vec![ndarray::Array1::zeros(0)]), // length 1, expected 2
        };
        let predicted_fallback =
            predict_warm_start_beta_ift_inner(&cache_wrong_len, &canonical, &new_rho, p, None)
                .expect("wrong-length precompute should still predict via inline fallback");
        for i in 0..p {
            let diff = (predicted_inline.0[i] - predicted_fallback.0[i]).abs();
            assert!(
                diff < 1e-12,
                "wrong-length precompute fell back incorrectly at index {i}",
            );
        }

        // Exercise the `_with_factor` production path: build the
        // factor manually, pass it in, verify the output matches the
        // inline-factorize path. This covers the H_pen factor cache
        // (commit ec18559d) which the integration tests only touch
        // transitively.
        let pre_built_factor = SymmetricMatrix::Dense(h_pen.clone())
            // `h_pen` is `2·I`: structurally symmetric.
            .factorize(gam_linalg::roundoff::SymmetricAssembly::Mirrored)
            .expect("factorize for _with_factor test");
        let predicted_via_factor = predict_warm_start_beta_ift_with_factor(
            &cache_inline,
            &canonical,
            &new_rho,
            p,
            None,
            pre_built_factor.as_ref(),
        )
        .expect("with_factor predict");
        for i in 0..p {
            let diff = (predicted_inline.0[i] - predicted_via_factor.0[i]).abs();
            assert!(
                diff < 1e-12,
                "_with_factor and inline paths diverged at index {i}: \
                 inline={} factor={} diff={:.3e}",
                predicted_inline.0[i],
                predicted_via_factor.0[i],
                diff,
            );
        }

        // Negative test: pass a DIFFERENT factor than the one matching
        // cache.penalized_hessian_transformed, and verify the predictor
        // actually USES it (vs silently ignoring and re-factorizing
        // internally). With a perturbed H, the prediction must
        // differ measurably from the inline-path prediction.
        let mut h_perturbed = h_pen.clone();
        for i in 0..p {
            // Add 5× to diagonal — produces a factor that maps
            // back-solves to noticeably smaller magnitudes.
            h_perturbed[[i, i]] *= 5.0;
        }
        let perturbed_factor = SymmetricMatrix::Dense(h_perturbed)
            // Diagonal scaling of a diagonal matrix: still structurally symmetric.
            .factorize(gam_linalg::roundoff::SymmetricAssembly::Mirrored)
            .expect("factorize perturbed H");
        let predicted_with_wrong_factor = predict_warm_start_beta_ift_with_factor(
            &cache_inline,
            &canonical,
            &new_rho,
            p,
            None,
            perturbed_factor.as_ref(),
        )
        .expect("with_factor predict (wrong factor)");
        let mut max_diff = 0.0_f64;
        for i in 0..p {
            let diff = (predicted_inline.0[i] - predicted_with_wrong_factor.0[i]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
        assert!(
            max_diff > 1e-3,
            "wrong factor produced bit-identical output (max_diff={:.3e}); \
             _with_factor path is silently ignoring its factor argument",
            max_diff,
        );
    }

    /// Verify the basis-conversion path: when frame_was_original=false,
    /// solving with H in transformed basis and round-tripping through qs
    /// (which is orthogonal) must produce the SAME prediction as solving
    /// in original basis with H_orig = qs · H_tfd · qs^T.
    #[test]
    pub(crate) fn ift_predictor_basis_conversion_matches_original() {
        let p = 4usize;
        let s1 = Array2::from_shape_vec(
            (p, p),
            vec![
                1.5, 0.2, 0.0, 0.0, 0.2, 1.8, 0.1, 0.0, 0.0, 0.1, 1.2, 0.05, 0.0, 0.0, 0.05, 1.4,
            ],
        )
        .unwrap();
        let cp1 = dense_canonical_from_local(s1.clone(), p);
        let canonical = vec![cp1];

        let beta_cur = ndarray::array![0.5, -0.3, 0.8, 0.2];
        let rho_cur = ndarray::array![0.1_f64];

        // H_orig = I + e^ρ · S
        let mut h_orig = Array2::<f64>::eye(p);
        let lam = rho_cur[0].exp();
        for i in 0..p {
            for j in 0..p {
                h_orig[[i, j]] += lam * canonical[0].local[[i, j]];
            }
        }

        // Build a non-trivial orthogonal qs (Gram-Schmidt of a random-ish basis).
        let raw = Array2::from_shape_vec(
            (p, p),
            vec![
                1.0, 0.5, 0.0, 0.1, 0.0, 1.0, 0.3, 0.0, 0.2, 0.0, 1.0, 0.4, 0.0, 0.1, 0.0, 1.0,
            ],
        )
        .unwrap();
        let (q, _r) = {
            use gam_linalg::faer_ndarray::FaerQr;
            raw.qr().expect("QR")
        };
        let qs: Array2<f64> = q;
        // Sanity: qs is orthogonal.
        let qq = qs.t().dot(&qs);
        for i in 0..p {
            for j in 0..p {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (qq[[i, j]] - target).abs() < 1e-10,
                    "qs not orthogonal at [{},{}]: {}",
                    i,
                    j,
                    qq[[i, j]]
                );
            }
        }

        let h_tfd = qs.t().dot(&h_orig).dot(&qs);

        let cache_tfd = super::super::IftWarmStartCache {
            beta_original: beta_cur.clone(),
            rho: rho_cur.clone(),
            penalized_hessian_transformed: SymmetricMatrix::Dense(h_tfd),
            qs: qs.clone(),
            frame_was_original: false,
            lambda_s_beta_blocks: None,
        };
        let cache_orig = super::super::IftWarmStartCache {
            beta_original: beta_cur.clone(),
            rho: rho_cur.clone(),
            penalized_hessian_transformed: SymmetricMatrix::Dense(h_orig.clone()),
            qs: Array2::eye(p),
            frame_was_original: true,
            lambda_s_beta_blocks: None,
        };

        let new_rho = ndarray::array![0.3_f64];
        let predicted_tfd =
            predict_warm_start_beta_ift_inner(&cache_tfd, &canonical, &new_rho, p, None)
                .expect("tfd predict");
        let predicted_orig =
            predict_warm_start_beta_ift_inner(&cache_orig, &canonical, &new_rho, p, None)
                .expect("orig predict");

        for i in 0..p {
            assert!(
                (predicted_tfd.0[i] - predicted_orig.0[i]).abs() < 1e-10,
                "basis-conversion path mismatch at index {i}: tfd={}, orig={}",
                predicted_tfd.0[i],
                predicted_orig.0[i],
            );
        }
    }

    /// The IFT predictor's step admission is its measured trust radius, not
    /// a fixed |Δρ| budget: an unmeasured predictor takes the step, and a
    /// measured radius rejects exactly the steps at or beyond it. A hand-set
    /// 2.0 cap used to reject this |Δρ| = 3 step with no measurement behind
    /// it (gam#2902).
    #[test]
    pub(crate) fn ift_predictor_rejects_large_drho() {
        let p = 3usize;
        let s1 = Array2::from_shape_vec((p, p), vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
            .unwrap();
        let cp1 = dense_canonical_from_local(s1, p);
        let canonical = vec![cp1];
        let beta_cur = ndarray::array![1.0, 1.0, 1.0];
        let rho_cur = ndarray::array![0.0_f64];
        let h_pen = Array2::<f64>::eye(p) * 2.0;
        let cache = super::super::IftWarmStartCache {
            beta_original: beta_cur,
            rho: rho_cur,
            penalized_hessian_transformed: SymmetricMatrix::Dense(h_pen),
            qs: Array2::eye(p),
            frame_was_original: true,
            lambda_s_beta_blocks: None,
        };
        let new_rho = ndarray::array![3.0_f64];
        let unmeasured = predict_warm_start_beta_ift_inner(&cache, &canonical, &new_rho, p, None);
        assert!(
            unmeasured.is_some(),
            "an unmeasured predictor must take the |Δρ| = 3 step, not a hand-set budget's refusal"
        );
        let inside = predict_warm_start_beta_ift_inner(&cache, &canonical, &new_rho, p, Some(4.0));
        assert!(
            inside.is_some(),
            "|Δρ| = 3 inside a measured radius of 4 must be accepted"
        );
        let beyond = predict_warm_start_beta_ift_inner(&cache, &canonical, &new_rho, p, Some(2.0));
        assert!(
            beyond.is_none(),
            "|Δρ| = 3 beyond a measured radius of 2 must be rejected, got {beyond:?}"
        );
    }

    /// All Δρ below the eps floor (effectively-zero outer step) must
    /// return Some(β_cur, Noop) — preserving the cached β unchanged.
    /// The inner predictor short-circuits identity predictions before
    /// paying a fresh O(p³)/3 Cholesky; this test exercises that
    /// contract directly. The production
    /// `RemlState::predict_warm_start_beta_ift_with_outcome` wraps the
    /// same check in front of the H_pen factor lookup so the cache miss
    /// is also avoided.
    #[test]
    pub(crate) fn ift_predictor_returns_noop_when_all_drho_below_eps() {
        use crate::estimate::reml::IftWarmStartCache;

        let p = 3usize;
        let s1 = Array2::from_shape_vec((p, p), vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
            .unwrap();
        let cp1 = dense_canonical_from_local(s1, p);
        let canonical = vec![cp1];
        let beta_cur = ndarray::array![0.5_f64, -0.3, 1.7];
        let rho_cur = ndarray::array![0.0_f64];
        let h_pen = Array2::<f64>::eye(p) * 2.0;
        let cache = IftWarmStartCache {
            beta_original: beta_cur.clone(),
            rho: rho_cur,
            penalized_hessian_transformed: SymmetricMatrix::Dense(h_pen),
            qs: Array2::eye(p),
            frame_was_original: true,
            lambda_s_beta_blocks: None,
        };
        // Δρ = 0: every component of the new ρ is the cached ρ.
        let new_rho = ndarray::array![0.0_f64];
        let predicted = predict_warm_start_beta_ift_inner(&cache, &canonical, &new_rho, p, None)
            .expect("noop must return Some(β_cur)");
        for i in 0..p {
            assert_eq!(
                predicted.0[i], beta_cur[i],
                "noop must return cached β bit-equal at idx {i}: got {} vs cached {}",
                predicted.0[i], beta_cur[i]
            );
        }
    }

    /// Empty ρ in the cache (the in-between state where
    /// updatewarm_start_from has populated β/H but record_warm_start_rho
    /// has not stamped ρ yet) must return None.
    #[test]
    pub(crate) fn ift_predictor_rejects_unstamped_cache() {
        let p = 2usize;
        let cache = super::super::IftWarmStartCache {
            beta_original: ndarray::array![1.0, 2.0],
            rho: Array1::zeros(0),
            penalized_hessian_transformed: SymmetricMatrix::Dense(Array2::eye(p)),
            qs: Array2::eye(p),
            frame_was_original: true,
            lambda_s_beta_blocks: None,
        };
        let new_rho = ndarray::array![0.1_f64];
        let predicted = predict_warm_start_beta_ift_inner(&cache, &[], &new_rho, p, None);
        assert!(predicted.is_none());
    }

    #[test]
    pub(crate) fn parallel_lambda_s_beta_blocks_matches_serial() {
        use rayon::prelude::*;
        let p = 50usize;
        let n_penalties = 8usize;
        let mut canonical = Vec::with_capacity(n_penalties);
        for k in 0..n_penalties {
            let scale = (k as f64 + 1.0) * 0.5;
            let mut s = Array2::<f64>::zeros((p, p));
            for i in 0..p {
                s[[i, i]] = scale;
                if i + 1 < p {
                    s[[i, i + 1]] = scale * 0.1;
                    s[[i + 1, i]] = scale * 0.1;
                }
            }
            canonical.push(dense_canonical_from_local(s, p));
        }
        let beta_cur =
            ndarray::Array1::from_shape_fn(p, |i| (i as f64 * 0.1).sin() + (i as f64 * 0.05).cos());
        // Serial reference.
        let serial: Vec<ndarray::Array1<f64>> = canonical
            .iter()
            .map(|cp| {
                let r = &cp.col_range;
                let beta_block = beta_cur.slice(s![r.start..r.end]);
                cp.local.dot(&beta_block)
            })
            .collect();
        // Parallel (matches the writer at line ~2272).
        let parallel: Vec<ndarray::Array1<f64>> = canonical
            .par_iter()
            .map(|cp| {
                let r = &cp.col_range;
                let beta_block = beta_cur.slice(s![r.start..r.end]);
                cp.local.dot(&beta_block)
            })
            .collect();
        assert_eq!(serial.len(), parallel.len());
        for (s_block, p_block) in serial.iter().zip(parallel.iter()) {
            assert_eq!(s_block.len(), p_block.len());
            for (a, b) in s_block.iter().zip(p_block.iter()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "parallel mat-vec diverged from serial: {a} vs {b}",
                );
            }
        }
    }

    /// Pin down the NaN-sentinel discipline for the IFT residual
    /// atomic. The `0` sentinel previously used would have collided
    /// with `f64::to_bits(0.0) == 0`, making a residual of exactly 0
    /// indistinguishable from "no signal yet". The new sentinel
    /// (`IFT_RESIDUAL_NO_SIGNAL_BITS`, a quiet-NaN bit pattern)
    /// encodes "no signal" via NaN's self-inequality, so any finite
    /// non-negative value is unambiguously genuine signal.
    #[test]
    pub(crate) fn ift_residual_sentinel_is_distinguishable_from_zero() {
        use super::IFT_RESIDUAL_NO_SIGNAL_BITS;
        // Sentinel decodes to NaN.
        assert!(
            f64::from_bits(IFT_RESIDUAL_NO_SIGNAL_BITS).is_nan(),
            "sentinel must decode to NaN so reads can detect 'no signal yet'",
        );
        // 0.0 round-trips as 0 bits — distinct from the sentinel, so
        // a stored residual of 0.0 would not be confused with the
        // no-signal state.
        assert_eq!(0.0_f64.to_bits(), 0, "f64::to_bits(0.0) is 0 by IEEE 754");
        assert_ne!(
            IFT_RESIDUAL_NO_SIGNAL_BITS, 0,
            "sentinel must not collide with f64::to_bits(0.0)",
        );
        // The reader's `r.is_finite() && r >= 0.0` predicate accepts
        // 0.0 (a real signal) and rejects the NaN sentinel.
        let r_zero = f64::from_bits(0.0_f64.to_bits());
        assert!(r_zero.is_finite() && r_zero >= 0.0, "0.0 is genuine signal");
        let r_sentinel = f64::from_bits(IFT_RESIDUAL_NO_SIGNAL_BITS);
        assert!(
            !(r_sentinel.is_finite() && r_sentinel >= 0.0),
            "sentinel must fail the reader's accept predicate",
        );
        // Any finite non-negative residual round-trips through
        // `to_bits` / `from_bits` losslessly.
        for &val in &[0.0_f64, 1e-10, 0.05, 0.5, 4.0] {
            let bits = val.to_bits();
            let back = f64::from_bits(bits);
            assert_eq!(back, val, "round-trip failed for {val}");
        }
    }

    /// Dim-mismatch rejection paths must return None (so the caller
    /// falls through to tangent-line / flat warm-start) rather than
    /// dereferencing into mismatched arrays. The new structured
    /// markers added in this commit make these silent failure modes
    /// visible in production logs as bug signals.
    #[test]
    pub(crate) fn ift_predictor_rejects_dim_mismatches() {
        let p = 3usize;
        let s1 = Array2::from_shape_vec((p, p), vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
            .unwrap();
        let cp1 = dense_canonical_from_local(s1, p);
        let canonical = vec![cp1];
        let beta_cur = ndarray::array![1.0_f64, 1.0, 1.0];
        let rho_cur = ndarray::array![0.0_f64];
        let cache = super::super::IftWarmStartCache {
            beta_original: beta_cur,
            rho: rho_cur,
            penalized_hessian_transformed: SymmetricMatrix::Dense(Array2::<f64>::eye(p) * 2.0),
            qs: Array2::eye(p),
            frame_was_original: true,
            lambda_s_beta_blocks: None,
        };
        // new_rho dim mismatch: cache has 1 ρ, caller passes 2.
        let bad_new_rho = ndarray::array![0.1_f64, 0.2];
        assert!(
            predict_warm_start_beta_ift_inner(&cache, &canonical, &bad_new_rho, p, None).is_none(),
            "new_rho dim mismatch must reject",
        );
        // penalty_penalties dim mismatch: cache has 1 ρ, caller passes 0 penalties.
        let new_rho = ndarray::array![0.1_f64];
        assert!(
            predict_warm_start_beta_ift_inner(&cache, &[], &new_rho, p, None).is_none(),
            "penalty dim mismatch must reject",
        );
        // beta dim mismatch: cache has p=3 β, caller passes p=4.
        assert!(
            predict_warm_start_beta_ift_inner(&cache, &canonical, &new_rho, 4, None).is_none(),
            "beta dim mismatch must reject",
        );
    }

}

#[cfg(test)]
mod warm_start_key_stability_tests {
    use super::analytic_penalty_registry_fingerprint;
    use gam_terms::analytic_penalties::{
        AnalyticPenaltyKind, AnalyticPenaltyRegistry, IsometryPenalty, PsiSlice,
    };
    use ndarray::{Array2, Array3};
    use std::sync::Arc;

    pub(crate) fn duchon_like_registry() -> AnalyticPenaltyRegistry {
        // A single isometry (Duchon-style) penalty, matching the marginal-slope
        // `duchon(...)` fit in issue #1048. Its Jacobian-derivative caches start
        // empty (`None`) exactly as a cold fit opens its warm-start session.
        let mut registry = AnalyticPenaltyRegistry::new();
        let target = PsiSlice::full(6, Some(2));
        registry.push(AnalyticPenaltyKind::Isometry(Arc::new(
            IsometryPenalty::new_euclidean(target, 3),
        )));
        registry
    }

    pub(crate) fn populate_lazy_caches(registry: &AnalyticPenaltyRegistry) {
        // Mimic the SAE/IFT outer driver refreshing the θ-dependent Jacobian
        // derivative caches mid-fit. These are pure functions of basis + θ and
        // are recomputable; their *population state* must never reach the key.
        for penalty in &registry.penalties {
            if let AnalyticPenaltyKind::Isometry(p) = penalty {
                let jac = Arc::new(Array2::from_elem((4, 6), 0.123_f64));
                let jac2 = Arc::new(Array2::from_elem((4, 12), -0.456_f64));
                p.refresh_caches(Some(jac), Some(jac2));
                let jac3 = Arc::new(Array3::from_elem((4, 3, 8), 0.789_f64));
                p.set_third_decoder_derivative(Some(jac3));
            }
        }
    }

    /// Regression for #1048: populating the lazily-refreshed, θ-dependent
    /// isometry Jacobian caches (`jacobian_cache` / `jacobian_second_cache` /
    /// `third_decoder_derivative`) must NOT change the persistent warm-start
    /// fingerprint. Before the fix the key hashed the live cache snapshot, so a
    /// repeat fit — which opens its session with those caches already populated
    /// from the prior run's converged θ — drifted to a different key and missed
    /// the outer `skip-outer-validation` warm hit, re-paying the full outer
    /// REML optimization (~30× slower repeat fits).
    #[test]
    pub(crate) fn lazy_jacobian_caches_do_not_perturb_warm_start_fingerprint() {
        let registry = duchon_like_registry();
        let cold = analytic_penalty_registry_fingerprint(&registry);
        populate_lazy_caches(&registry);
        let warm = analytic_penalty_registry_fingerprint(&registry);
        assert_eq!(
            cold, warm,
            "warm-start key drifted after lazily-refreshed Jacobian caches were \
             populated; the outer skip-outer-validation hit would be lost (#1048)"
        );
    }

    /// Two registries that are structurally identical but differ only in
    /// whether their derived caches are populated must hash identically — this
    /// is the cross-fit invariant the repeat-fit warm hit relies on (cold fit:
    /// caches empty; repeat fit: caches full).
    #[test]
    pub(crate) fn cold_and_warm_registries_share_one_fingerprint() {
        let cold_registry = duchon_like_registry();
        let warm_registry = duchon_like_registry();
        populate_lazy_caches(&warm_registry);
        assert_eq!(
            analytic_penalty_registry_fingerprint(&cold_registry),
            analytic_penalty_registry_fingerprint(&warm_registry),
            "cold (empty-cache) and warm (full-cache) registries must produce the \
             same warm-start key so the second identical fit hits the warm skip (#1048)"
        );
    }
}
