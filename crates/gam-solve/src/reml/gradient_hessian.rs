use super::*;
use gam_problem::OrderedRhoBounds;
use std::sync::RwLock;

/// A certified positive-definite factor of one of the Firth Laplace
/// correction's curvature matrices (`H_F` or `H₀`): Cholesky when it
/// succeeds, otherwise a symmetric eigendecomposition whose every eigenvalue
/// clears the eigensolver's rounding band `γ_p·max|λ|`. Anything else is
/// refused, because the Laplace correction is undefined off the
/// positive-definite cone.
pub(crate) enum TkSpdFactor {
    Cholesky(gam_linalg::faer_ndarray::FaerCholeskyFactor),
    Eigh {
        evals: Array1<f64>,
        evecs: Array2<f64>,
    },
}

impl TkSpdFactor {
    pub(crate) fn new(h: &Array2<f64>, label: &str) -> Result<Self, EstimationError> {
        if let Ok(chol) = h.cholesky(Side::Lower) {
            return Ok(Self::Cholesky(chol));
        }
        let Ok((evals, evecs)) = h.eigh(Side::Lower) else {
            crate::bail_invalid_estim!("Tierney-Kadane correction could not factor {label}");
        };
        let spectral_scale = evals.iter().fold(0.0_f64, |acc, ev| acc.max(ev.abs()));
        let resolvable_eigenvalue =
            gam_linalg::roundoff::accumulation_growth(evals.len()) * spectral_scale;
        if let Some((idx, ev)) = evals
            .iter()
            .enumerate()
            .find(|(_, ev)| **ev <= resolvable_eigenvalue)
        {
            crate::bail_invalid_estim!(
                "Tierney-Kadane correction requires {label} to be positive definite; \
                 eigenvalue {idx} is {ev}"
            );
        }
        Ok(Self::Eigh { evals, evecs })
    }

    pub(crate) fn solve_vec(&self, rhs: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Cholesky(chol) => chol.solvevec(rhs),
            Self::Eigh { evals, evecs } => {
                let coeffs = evecs.t().dot(rhs) / evals;
                evecs.dot(&coeffs)
            }
        }
    }

    pub(crate) fn solve_mat(&self, rhs: &Array2<f64>) -> Array2<f64> {
        match self {
            Self::Cholesky(chol) => {
                let mut solved = rhs.clone();
                chol.solve_mat_in_place(&mut solved);
                solved
            }
            Self::Eigh { evals, evecs } => {
                let mut coeffs = evecs.t().dot(rhs);
                for (mut row, &ev) in coeffs.rows_mut().into_iter().zip(evals.iter()) {
                    row /= ev;
                }
                evecs.dot(&coeffs)
            }
        }
    }

    pub(crate) fn inverse(&self) -> Array2<f64> {
        let p = match self {
            Self::Cholesky(chol) => chol.diag().len(),
            Self::Eigh { evals, .. } => evals.len(),
        };
        let mut inv = self.solve_mat(&Array2::<f64>::eye(p));
        gam_linalg::matrix::symmetrize_in_place(&mut inv);
        inv
    }

    pub(crate) fn log_det(&self) -> f64 {
        match self {
            Self::Cholesky(chol) => 2.0 * chol.diag().iter().map(|v| v.ln()).sum::<f64>(),
            Self::Eigh { evals, .. } => evals.iter().map(|v| v.ln()).sum(),
        }
    }
}

/// `tr(A B) = Σ_ij A_ij B_ji`.
pub(crate) fn tk_trace_product(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    ndarray::Zip::from(a)
        .and(&b.t())
        .fold(0.0, |acc, &x, &y| acc + x * y)
}

impl<'a> RemlState<'a> {
    pub(crate) const POLISH_NORM_RATIO: f64 = 0.25;

    /// The measured trust radius of `source` (see [`WarmStartTrustState`]);
    /// `None` until that predictor has had an error measured, in which case
    /// nothing yet says it loses to the flat seed.
    pub(crate) fn warm_start_trust_radius(
        &self,
        source: WarmStartPredictionSource,
    ) -> Option<f64> {
        let state = self
            .warm_start_trust
            .lock()
            .expect("warm-start trust mutex poisoned");
        match source {
            WarmStartPredictionSource::Ift => state.ift_radius,
            WarmStartPredictionSource::TangentLine => state.tangent_radius,
            WarmStartPredictionSource::Flat => None,
        }
    }

    /// Remember the step metric of the prediction about to seed the inner
    /// solve, so the converged β can measure that predictor's trust radius.
    pub(crate) fn stage_warm_start_prediction_step(
        &self,
        source: WarmStartPredictionSource,
        step: f64,
    ) {
        self.warm_start_trust
            .lock()
            .expect("warm-start trust mutex poisoned")
            .pending = Some((source, step));
    }

    pub(crate) fn take_staged_warm_start_prediction_step(
        &self,
    ) -> Option<(WarmStartPredictionSource, f64)> {
        self.warm_start_trust
            .lock()
            .expect("warm-start trust mutex poisoned")
            .pending
            .take()
    }

    pub(crate) fn clear_warm_start_trust_state(&self) {
        *self
            .warm_start_trust
            .lock()
            .expect("warm-start trust mutex poisoned") = Default::default();
    }

    /// Measure `source`'s trust radius from one converged solve: the
    /// prediction at step metric `step` missed the converged β by
    /// `predicted_error`, the flat seed by `flat_error`. The prediction's
    /// error grows one order faster in the step than the flat seed's, so the
    /// step at which the two cross is `step · flat_error / predicted_error`
    /// (unbounded when the prediction was exact). Returns the new radius, or
    /// `None` when the solve carries no information (both errors zero, or a
    /// non-finite input).
    pub(crate) fn record_warm_start_prediction_error(
        &self,
        source: WarmStartPredictionSource,
        step: f64,
        predicted_error: f64,
        flat_error: f64,
    ) -> Option<f64> {
        if !(step.is_finite() && predicted_error.is_finite() && flat_error.is_finite())
            || step < 0.0
            || predicted_error < 0.0
            || flat_error < 0.0
            || (predicted_error == 0.0 && flat_error == 0.0)
        {
            return None;
        }
        let radius = if predicted_error == 0.0 {
            f64::INFINITY
        } else {
            step * flat_error / predicted_error
        };
        let mut state = self
            .warm_start_trust
            .lock()
            .expect("warm-start trust mutex poisoned");
        match source {
            WarmStartPredictionSource::Ift => state.ift_radius = Some(radius),
            WarmStartPredictionSource::TangentLine => state.tangent_radius = Some(radius),
            WarmStartPredictionSource::Flat => return None,
        }
        Some(radius)
    }

    pub(crate) fn apply_inner_polish_step_to_warm_start(
        &self,
        bundle: &EvalShared,
        solution_beta: &Array1<f64>,
        polish_step: &Array1<f64>,
    ) {
        if !self.warm_start_enabled.load(Ordering::Relaxed)
            || solution_beta.len() != polish_step.len()
        {
            return;
        }
        let polish_norm_squared = polish_step.dot(polish_step);
        let beta_norm_squared = solution_beta.dot(solution_beta);
        if !polish_norm_squared.is_finite()
            || !beta_norm_squared.is_finite()
            || polish_norm_squared > Self::POLISH_NORM_RATIO * beta_norm_squared
        {
            log::debug!(
                "[POLISH-SKIP] reason=large_step polish_norm²={} beta_norm²={}",
                polish_norm_squared,
                beta_norm_squared
            );
            return;
        }
        let polished_solution_beta = solution_beta - polish_step;
        let pirls_result = bundle.pirls_result.as_ref();
        let beta_original = match pirls_result.coordinate_frame {
            pirls::PirlsCoordinateFrame::OriginalSparseNative => {
                if self.criterion_leaves_the_original_basis(pirls_result) {
                    return;
                }
                polished_solution_beta
            }
            pirls::PirlsCoordinateFrame::TransformedQs => {
                if self.criterion_leaves_the_original_basis(pirls_result)
                    || polished_solution_beta.len() != self.p
                {
                    return;
                }
                polished_solution_beta
            }
        };
        if beta_original.len() != self.p || beta_original.iter().any(|v| !v.is_finite()) {
            return;
        }
        // The unified evaluator already paid for w = H^{-1}r to form the IFT
        // residual correction, so β - w is a free one-step inner polish. Store
        // it as the next warm start and keep the IFT cache's β-dependent rhs
        // precompute in sync with the polished coefficient vector.
        self.warm_start_beta
            .write()
            .expect("warm-start beta lock poisoned")
            .replace(Coefficients::new(beta_original.clone()));
        if self
            .ift_warm_start_cache
            .read()
            .expect("IFT warm-start cache lock poisoned")
            .is_some()
        {
            let lambda_s_beta_blocks = {
                use rayon::prelude::*;
                let blocks: Vec<ndarray::Array1<f64>> = self
                    .canonical_penalties
                    .par_iter()
                    .map(|cp| {
                        let r = &cp.col_range;
                        let beta_block = beta_original.slice(s![r.start..r.end]);
                        cp.local.dot(&beta_block)
                    })
                    .collect();
                (!blocks.is_empty()).then_some(blocks)
            };
            if let Some(cache) = self
                .ift_warm_start_cache
                .write()
                .expect("IFT warm-start cache lock poisoned")
                .as_mut()
            {
                cache.beta_original = beta_original.clone();
                cache.lambda_s_beta_blocks = lambda_s_beta_blocks;
            }
        }
    }

    pub(crate) fn analytic_outer_hessian_enabled(&self) -> bool {
        // The Tierney-Kadane outer ρ-Hessian is analytic for every Firth link:
        // its fourth η-derivative of the observed-information surface comes
        // from the six-order Bernoulli log jet
        // (`pirls::bernoulli_observed_information_jet`), and canonical-logit
        // row-pair jets run by blocked row pairs or through design tensors,
        // whichever predicted work is smaller
        // (`TkRowPairRoute::predicted_rho_hessian`, #2900).
        //
        // A latched #784 block correction splices `Δ_b` with its exact
        // gradient and ρ-Hessian, unless `Δ_b` has no closed-form Hessian on
        // this fit, when the criterion it defines has none.
        self.block_correction_hessian_refusal().is_none()
    }

    pub(crate) fn sparse_exact_beta_original(&self, pirls_result: &PirlsResult) -> Array1<f64> {
        match pirls_result.coordinate_frame {
            pirls::PirlsCoordinateFrame::OriginalSparseNative => {
                pirls_result.beta_transformed.as_ref().clone()
            }
            pirls::PirlsCoordinateFrame::TransformedQs => pirls_result
                .reparam_result
                .qs
                .dot(pirls_result.beta_transformed.as_ref()),
        }
    }

    pub(crate) fn bundle_matrix_in_original_basis(
        &self,
        pirls_result: &PirlsResult,
        matrix: &Array2<f64>,
    ) -> Array2<f64> {
        match pirls_result.coordinate_frame {
            pirls::PirlsCoordinateFrame::OriginalSparseNative => matrix.clone(),
            pirls::PirlsCoordinateFrame::TransformedQs => {
                let qs = &pirls_result.reparam_result.qs;
                let tmp = gam_linalg::faer_ndarray::fast_ab(qs, matrix);
                gam_linalg::faer_ndarray::fast_abt(&tmp, qs)
            }
        }
    }

    pub(crate) fn dense_penalty_logdet_derivs(
        &self,
        rho: &Array1<f64>,
        e_for_logdet: &Array2<f64>,
        penalty_roots: &[Array2<f64>],
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
        free_basis: Option<&Array2<f64>>,
    ) -> Result<(usize, super::reml_outer_engine::PenaltyLogdetDerivs), EstimationError> {
        let logdet_s_start = std::time::Instant::now();
        let lambdas =
            Array1::from_vec(gam_problem::checked_exp_log_strengths(rho.iter().copied())?);

        // Active-constraint projection consistency (#1380). When an active
        // shape/box constraint reduces the smooth to a constraint-free subspace
        // `Z` (columns = `null(A_active)`), the LAML cost's `½(log|H| − log|S|₊)`
        // pair must be evaluated on ONE common subspace. The Hessian side is
        // already projected (`h_for_operator = ZᵀHZ`, see `build_dense_assembly`),
        // but the penalty side below is assembled from the FULL-width canonical
        // penalties `Σ λ_k S_k` (rank/value/derivatives over the unprojected
        // p-space). That mismatch makes `log|S|₊` grow like `(rank_full/2)·Σρ`
        // while the projected `log|H|` grows only like `(dim(Z)/2)·Σρ`, so the
        // pair `½(log|H| − log|S|₊) → −((rank_full − dim Z)/2)·Σρ` decreases
        // without bound as λ → ∞ — the REML objective then rails λ to its
        // ceiling and the convex/concave smooth collapses to the flat linear
        // corner (EDF pinned, R² ≈ 0) even on a clean convex signal an
        // unconstrained `s(x)` recovers at R² ≈ 0.99.
        //
        // Fix: when `Z` is active, project each per-component penalty root onto
        // `Z` (`R_k ← R_k·Z`, so `S_k ↦ Zᵀ S_k Z`) and form the penalty logdet,
        // rank, and exact ρ-derivatives from the SAME projected components. Both
        // halves of the LAML pair then live in `range(Z)`; `log|S|₊` and
        // `log|H|` grow at the matched rate and the objective regains the proper
        // interior minimum in λ. The unconstrained / no-active-constraint path
        // (`free_basis = None`) is byte-for-byte unchanged.
        if let Some(z) = free_basis
            && !self.canonical_penalties.is_empty()
            && self.canonical_penalties.len() == rho.len()
        {
            // Frame consistency (#509 second face / completes #1380 & #1654).
            // The active-constraint free basis `z` is built from
            // `pr.linear_constraints_transformed` / `pr.beta_transformed`, so it
            // lives in the TRANSFORMED (post-Qs, and post box-reparam `T`) PIRLS
            // frame — the same frame as the Hessian side `h_for_operator = ZᵀHZ`
            // and `e_for_logdet = E_transformed·Z`. The penalty roots projected
            // here MUST live in that same transformed frame, otherwise
            // `Zᵀ S Z` mixes two coordinate systems and `log|S|₊` (and its
            // ρ-derivatives) desync from the projected `log|H|` whenever the
            // reparameterization is non-orthogonal. `self.canonical_penalties`
            // are the ORIGINAL-frame (pre-Qs) block-local roots; for a
            // shape-constrained smooth under the box reparameterization the
            // cumulative-sum `T` and the stabilizing `Qs` are both non-orthogonal,
            // so the original-frame projection produced a wrong outer REML
            // gradient (verified analytic ≠ central-difference), the Arc
            // trust-region rejected every step, and the monotone fit parked at
            // its under-smoothed seed. Use the TRANSFORMED-frame canonical roots
            // (`reparam_result.canonical_transformed`, the same per-component
            // roots every other transformed-frame penalty assembly reads) so both
            // halves of the LAML pair live in `range(Z)` of one frame. The roots
            // are orthogonal-invariant when `Qs = I` (no reparameterization), so
            // this is a no-op for the unconstrained / non-reparameterized paths.
            //
            // The SAME argument applies to the reparameterization's own
            // subspace split (#2454): `H` carries `S̃ = Π(Σλ_kS_k)Π`, so the
            // roots projected onto `Z` must already be the split-projected
            // ones or `log|S|₊` charges directions `log|H|` cannot inflate —
            // the two projections compose, `Zᵀ Π S_k Π Z`, and both must be
            // applied for the LAML pair to live on one subspace.
            let reparam = &bundle.pirls_result.reparam_result;
            let applied = if reparam.canonical_transformed.len() == rho.len() {
                reparam.applied_penalties().map_err(|error| {
                    EstimationError::LayoutError(format!(
                        "projecting the constraint-reduced penalty roots onto the \
                         reparameterization's penalized subspace failed: {error}"
                    ))
                })?
            } else {
                let null_split = reparam.null_split();
                self.canonical_penalties
                    .iter()
                    .map(|penalty| {
                        null_split
                            .project_canonical(penalty, gam_terms::construction::PenaltyFrame::Original)
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|error| {
                        EstimationError::LayoutError(format!(
                            "projecting the constraint-reduced original-frame penalty roots onto \
                             the reparameterization's penalized subspace failed: {error}"
                        ))
                    })?
            };
            let projected_roots: Vec<Array2<f64>> = applied
                .iter()
                .map(|penalty| penalty.full_width_root().dot(z))
                .collect();
            let (value, penalty_rank, det1, det2_full) = self
                .structural_penalty_logdet_value_and_derivatives(&projected_roots, &lambdas)?;
            log::debug!(
                "[STAGE] logdet S (Z-projected) rho_dim={} penalty_rank={} elapsed={:.3}s",
                rho.len(),
                penalty_rank,
                logdet_s_start.elapsed().as_secs_f64(),
            );
            let det2 = if mode == super::reml_outer_engine::EvalMode::ValueGradientHessian {
                Some(det2_full)
            } else {
                None
            };
            return Ok((
                penalty_rank,
                super::reml_outer_engine::PenaltyLogdetDerivs {
                    value,
                    first: det1,
                    second: det2,
                },
            ));
        }
        // Value, rank, and ρ-derivatives of `log|Σ λ_k S_k|₊` ALL come from one
        // [`PenaltyPseudologdet`] (one eigendecomposition, one positive
        // eigenspace) so the analytic gradient differentiates exactly the value
        // the cost reports. A previous split — value from the structural-rank
        // `fixed_subspace_penalty_rank_and_logdet_from_subspace` (top-`rank`
        // eigenvalues) but derivatives from the eigenvalue-thresholded
        // `PenaltyPseudologdet` — let the two range over different eigenspaces
        // whenever a penalty eigenvalue sat near the noise band, which
        // sign-/scale-corrupted the GLM ρ-gradient against FD while the cost
        // stayed FD-consistent (#901: the canonical-empty Gaussian path was
        // immune because there BOTH value and derivative use the same
        // threshold). The penalty logdet is orthogonal-invariant, so the
        // original-basis canonical penalties give the same result as
        // transformed-basis roots.
        let (penalty_rank, log_det_s, det1, det2_full) = if !self.canonical_penalties.is_empty()
            && self.canonical_penalties.len() == rho.len()
        {
            let (value, rank, det1, det2) =
                self.structural_penalty_logdet_value_and_derivatives_block_local(&lambdas, bundle)?;
            (rank, value, det1, det2)
        } else if !penalty_roots.is_empty() {
            let (value, rank, det1, det2) =
                self.structural_penalty_logdet_value_and_derivatives(penalty_roots, &lambdas)?;
            (rank, value, det1, det2)
        } else {
            // No canonical penalties (or a length mismatch),
            // and no penalty roots. This branch carries the combined penalty
            // `log|Σ λ_k S_k|₊` value+rank from the subspace eigensystem of the
            // assembled `E` (the eigenvalues of `EᵀE = Σ λ_k S_k`), but the
            // per-component matrices `S_k` are NOT available here, so the exact
            // ρ-derivatives `∂/∂ρ_k log|ΣλS|₊ = λ_k·tr((ΣλS)⁺ S_k)` (and the
            // second derivative) cannot be formed component-wise from this
            // object. The two branches above each own a per-component
            // representation (`canonical_penalties`, explicit roots) and produce
            // the exact `det1`/`det2` from the SAME positive eigenspace as the
            // value.
            //
            // REACHABILITY: the cost path keeps `rho.len()` in lockstep with
            // `canonical_penalties.len()` (the smoothing-parameter coordinate is
            // one λ per canonical penalty), so any penalized fit (`rho.len() > 0`)
            // routes through the `canonical_penalties` branch above, where the
            // exact derivatives ARE formed. `canonical_penalties` is empty ONLY
            // when there are no smoothing parameters at all, i.e. `rho.len() == 0`
            // — and then the derivative arrays are genuinely empty (`(0,)`/`(0,0)`),
            // which is exact, not a desync. Returning identically-zero
            // `rho.len()`-sized derivatives for a ρ-dependent cost term would be
            // the #901 objective↔gradient desync bug class, so this branch must
            // NEVER reach the outer optimizer with `rho.len() > 0` while reporting
            // a zero gradient. Fail loud instead of silently mis-optimizing ρ if a
            // future penalty configuration ever lands a penalized fit here without
            // a per-component representation.
            //
            // This branch is the only consumer of the `EᵀE` eigensystem, so it
            // is formed here rather than by the callers on every evaluation.
            let subspace = self.compute_penalty_subspace(e_for_logdet)?;
            let (rank, value) = self.fixed_subspace_penalty_rank_and_logdet_from_subspace(&subspace);
            if !rho.is_empty() {
                crate::bail_invalid_estim!(
                    "penalty log|Σλ S|₊ ρ-derivatives unavailable: rho_dim={} but no canonical \
                     penalties and no penalty roots provide a per-component \
                     S_k representation. The combined EᵀE subspace eigensystem yields the value \
                     and rank but cannot form the exact ρ-gradient λ_k·tr((ΣλS)⁺ S_k) — refusing \
                     to feed the outer REML optimizer an identically-zero gradient for a \
                     ρ-dependent cost term (#901 objective↔gradient desync). penalty_rank={}",
                    rho.len(),
                    rank
                );
            }
            (
                rank,
                value,
                Array1::zeros(rho.len()),
                Array2::zeros((rho.len(), rho.len())),
            )
        };
        log::debug!(
            "[STAGE] logdet S rho_dim={} penalty_rank={} elapsed={:.3}s",
            rho.len(),
            penalty_rank,
            logdet_s_start.elapsed().as_secs_f64(),
        );

        let det2 = if mode == super::reml_outer_engine::EvalMode::ValueGradientHessian {
            Some(det2_full)
        } else {
            None
        };
        Ok((
            penalty_rank,
            super::reml_outer_engine::PenaltyLogdetDerivs {
                value: log_det_s,
                first: det1,
                second: det2,
            },
        ))
    }

    pub(crate) fn tk_shared_intermediates<S>(
        x_dense: &Array2<f64>,
        z: &Array2<f64>,
        c_array: &Array1<f64>,
        context: &str,
        h_inv_solve: &S,
    ) -> Result<TkSharedIntermediates, EstimationError>
    where
        S: Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
    {
        let active = c_array.iter().filter(|value| **value != 0.0).count();
        let route = TkRowPairRoute::predicted(x_dense.nrows(), active, x_dense.ncols());
        Self::tk_shared_intermediates_with_route(x_dense, z, c_array, context, h_inv_solve, route)
    }

    /// [`Self::tk_shared_intermediates`] with the row-pair route chosen by the
    /// caller instead of by predicted work.
    pub(crate) fn tk_shared_intermediates_with_route<S>(
        x_dense: &Array2<f64>,
        z: &Array2<f64>,
        c_array: &Array1<f64>,
        context: &str,
        h_inv_solve: &S,
        route: TkRowPairRoute,
    ) -> Result<TkSharedIntermediates, EstimationError>
    where
        S: Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
    {
        let n = x_dense.nrows();
        let active_blocks = Self::tk_active_blocks(c_array);
        let row_pair_tensor = match route {
            TkRowPairRoute::RowPairs => None,
            TkRowPairRoute::Tensor => {
                Self::tk_row_pair_tensor(x_dense, z, c_array, context, h_inv_solve)?
            }
        };
        use rayon::prelude::*;
        // `z` is `H⁻¹Xᵀ` stored `p × n`, so its column `i` is a stride-`n`
        // walk: a per-row dot against it is a cache miss per element and
        // falls to ndarray's generic (non-unrolled) kernel. Measured on the
        // Duchon 6-D fits (n = 50,000): 17 % (p = 100) and 31 % (p = 500) of
        // the whole fit inside this and the `h′` loop below. One contiguous
        // transpose costs `O(n·p)` memory traffic and makes every row dot a
        // unit-stride kernel.
        let z_transposed = z.t();
        let z_rows = z_transposed.as_standard_layout();
        let h_diag_vec: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|i| {
                let val = x_dense.row(i).dot(&z_rows.row(i));
                if !val.is_finite() {
                    crate::bail_invalid_estim!(
                        "{context} produced non-finite leverage at row {i}: {val}"
                    );
                }
                Ok(val)
            })
            .collect::<Result<_, _>>()?;
        let h_diag = Array1::from(h_diag_vec);
        let m_vec = c_array * &h_diag;
        let x_m = gam_linalg::faer_ndarray::fast_atv(x_dense, &m_vec);
        let y = h_inv_solve(&x_m)?;
        Ok(TkSharedIntermediates {
            h_diag,
            x_m,
            y,
            active_blocks,
            row_pair_tensor,
        })
    }

    /// Contract the TK row-pair sums through `T = Σ_j c_j x_j⊗x_j⊗x_j`.
    ///
    /// With `z_i = H⁻¹x_i` and `K_ij = x_iᵀz_j` (symmetric, because `H` is),
    /// every row-pair sum the TK value and gradient need is a contraction of `T`:
    ///
    /// ```text
    ///   r_i = T[z_i, z_i, ·] = Σ_j c_j K_ij² x_j,     s_i = r_iᵀz_i = Σ_j c_j K_ij³,
    ///   Σ_ij c_i c_j K_ij³           = Σ_i c_i s_i,
    ///   Σ_ij c'_i c_j K_ij³          = Σ_i c'_i s_i,
    ///   Σ_ij c_i c_j K_ij² z_i z_jᵀ  = (Σ_i c_i z_i r_iᵀ) H⁻¹,
    ///   Σ_ij c_i c_j K_ij² x'_iᵀz_j  = Σ_i c_i x'_iᵀ H⁻¹ r_i.
    /// ```
    ///
    /// Building `T` and every `r_i` costs `O(n·p³)` products with `p³` working
    /// memory, against `O(n²·p)` for the row-pair gram. `T` is held as a `p²×p`
    /// matrix and rows are processed `p` at a time, so the one chunk of
    /// `vec(x xᵀ)` or `vec(z zᵀ)` rows alive beside it has the same `p³`
    /// footprint. Returns `None` when the memory ledger cannot admit the working
    /// set, in which case the row-pair route runs.
    fn tk_row_pair_tensor<S>(
        x_dense: &Array2<f64>,
        z: &Array2<f64>,
        c_array: &Array1<f64>,
        context: &str,
        h_inv_solve: &S,
    ) -> Result<Option<TkRowPairTensor>, EstimationError>
    where
        S: Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
    {
        let n = x_dense.nrows();
        let p = x_dense.ncols();
        let governor = gam_runtime::resource::MemoryGovernor::global();
        let working = match governor.try_reserve_dense_f64_copies(p.saturating_mul(p), p, 2, context)
        {
            Ok(reservation) => reservation,
            Err(error) => {
                log::debug!(
                    "{context}: Tierney-Kadane tensor working set refused by the memory ledger \
                     ({error}); evaluating row pairs"
                );
                return Ok(None);
            }
        };
        let results = match governor.try_reserve_dense_f64(n, p.saturating_add(1), context) {
            Ok(reservation) => reservation,
            Err(error) => {
                log::debug!(
                    "{context}: Tierney-Kadane tensor results refused by the memory ledger \
                     ({error}); evaluating row pairs"
                );
                return Ok(None);
            }
        };
        let chunk = p.max(1);
        let t_mat = Self::tk_weighted_design_tensor(x_dense, c_array);
        let mut outer = Array2::<f64>::zeros((chunk, p * p));

        // Contiguous rows of `Zᵀ` (see `tk_shared_intermediates_with_route`).
        let z_transposed = z.t();
        let z_rows = z_transposed.as_standard_layout();
        let mut r = Array2::<f64>::zeros((n, p));
        for start in (0..n).step_by(chunk) {
            let end = (start + chunk).min(n);
            for (offset, row) in (start..end).enumerate() {
                let z_row = z_rows.row(row);
                for a in 0..p {
                    let z_a = z_row[a];
                    for b in 0..p {
                        outer[[offset, a * p + b]] = z_a * z_row[b];
                    }
                }
            }
            let rows = end - start;
            let block = gam_linalg::faer_ndarray::fast_ab(&outer.slice(s![..rows, ..]), &t_mat);
            r.slice_mut(s![start..end, ..]).assign(&block);
        }
        drop(outer);
        drop(t_mat);
        drop(working);

        let mut s_vec = Array1::<f64>::zeros(n);
        ndarray::Zip::from(&mut s_vec)
            .and(r.rows())
            .and(z_rows.rows())
            .par_for_each(|out, r_row, z_row| *out = r_row.dot(&z_row));
        if let Some(row) = s_vec.iter().position(|value| !value.is_finite()) {
            crate::bail_invalid_estim!(
                "{context}: Tierney-Kadane tensor contraction is non-finite at row {row}"
            );
        }

        let mut h_inv = Array2::<f64>::zeros((p, p));
        let mut unit = Array1::<f64>::zeros(p);
        for column in 0..p {
            unit[column] = 1.0;
            let solved = h_inv_solve(&unit)?;
            unit[column] = 0.0;
            if solved.len() != p {
                crate::bail_invalid_estim!(
                    "{context}: H⁻¹ column solve returned length {}, expected {p}",
                    solved.len()
                );
            }
            h_inv.column_mut(column).assign(&solved);
        }
        gam_linalg::matrix::symmetrize_in_place(&mut h_inv);

        Ok(Some(TkRowPairTensor {
            r,
            s: s_vec,
            h_inv,
            _reservation: results,
        }))
    }

    /// `Σ_i c_i values_i` over the weighted rows of `active_blocks`.
    fn tk_active_weighted_sum(active_blocks: &[TkActiveBlock], values: &Array1<f64>) -> f64 {
        let mut total = 0.0;
        for block in active_blocks {
            for &(offset, c_i) in &block.entries {
                total += c_i * values[block.start + offset];
            }
        }
        total
    }

    /// The direct `c`-derivative of `¹⁄₁₂ Σ_ij c_i c_j K_ij³` along `c'`, which is
    /// `¹⁄₁₂ Σ_ij (c'_i c_j + c_i c'_j) K_ij³ = ¹⁄₆ Σ_i c'_i s_i`.
    fn tk_tensor_direct_c_term(c_prime: &Array1<f64>, tensor: &TkRowPairTensor) -> f64 {
        c_prime.dot(&tensor.s) / 6.0
    }

    /// `−¼ Σ_ij c_i c_j K_ij² z_i z_jᵀ = −¼ (Σ_i c_i z_i r_iᵀ) H⁻¹`, symmetrized.
    fn tk_tensor_active_total(
        z: &Array2<f64>,
        active_blocks: &[TkActiveBlock],
        tensor: &TkRowPairTensor,
    ) -> Array2<f64> {
        let mut weighted_z = Array2::<f64>::zeros(z.raw_dim());
        for block in active_blocks {
            for &(offset, c_i) in &block.entries {
                let row = block.start + offset;
                weighted_z
                    .column_mut(row)
                    .assign(&z.column(row).mapv(|value| c_i * value));
            }
        }
        // `weighted_z` is p×n with columns `c_i z_i`; `r` is n×p with rows `r_i`.
        let g = gam_linalg::faer_ndarray::fast_ab(&weighted_z, &tensor.r);
        let mut total = gam_linalg::faer_ndarray::fast_ab(&g, &tensor.h_inv);
        gam_linalg::matrix::symmetrize_in_place(&mut total);
        total.mapv_inplace(|value| -0.25 * value);
        total
    }

    /// `Σ_i c_i x'_iᵀ H⁻¹ r_i = ⟨H⁻¹, Σ_i c_i x'_i r_iᵀ⟩`, the tensor form of
    /// `Σ_ij c_i c_j K_ij² x'_iᵀz_j`.
    fn tk_tensor_design_k_term(
        x_theta: &Array2<f64>,
        c_array: &Array1<f64>,
        tensor: &TkRowPairTensor,
    ) -> f64 {
        let mut weighted_x = x_theta.to_owned();
        for (mut row, &c_i) in weighted_x.rows_mut().into_iter().zip(c_array.iter()) {
            row.mapv_inplace(|value| c_i * value);
        }
        let pairing = gam_linalg::faer_ndarray::fast_atb(&weighted_x, &tensor.r);
        pairing
            .iter()
            .zip(tensor.h_inv.iter())
            .map(|(&left, &right)| left * right)
            .sum::<f64>()
    }

    /// `T = Σ_j w_j x_j⊗x_j⊗x_j` as a `p²×p` matrix indexed `T[a·p + b, c]`,
    /// accumulated `p` rows at a time so the chunk of `vec(x xᵀ)` rows beside it
    /// has the same `p³` footprint.
    fn tk_weighted_design_tensor(x_dense: &Array2<f64>, weights: &Array1<f64>) -> Array2<f64> {
        let n = x_dense.nrows();
        let p = x_dense.ncols();
        let chunk = p.max(1);
        let mut outer = Array2::<f64>::zeros((chunk, p * p));
        let mut weighted = Array2::<f64>::zeros((chunk, p));
        let mut tensor = Array2::<f64>::zeros((p * p, p));
        for start in (0..n).step_by(chunk) {
            let end = (start + chunk).min(n);
            for (offset, row) in (start..end).enumerate() {
                let x_row = x_dense.row(row);
                let weight = weights[row];
                for a in 0..p {
                    let x_a = x_row[a];
                    for b in 0..p {
                        outer[[offset, a * p + b]] = x_a * x_row[b];
                    }
                    weighted[[offset, a]] = weight * x_a;
                }
            }
            let rows = end - start;
            tensor += &gam_linalg::faer_ndarray::fast_atb(
                &outer.slice(s![..rows, ..]),
                &weighted.slice(s![..rows, ..]),
            );
        }
        tensor
    }

    /// The ρ-Hessian block of `¹⁄₁₂ Σ_ij c_i c_j K_ij³` through design tensors.
    ///
    /// `c_v`, `c_g` (n×k) and `c_h` (n×k×k) are the value, ρ-gradient and
    /// ρ-Hessian parts of the per-row `c` jets. Row `i` of `xk0 = XH⁻¹` is
    /// `z_i = H⁻¹x_i` and row `i` of `xka[a] = XK_a` is `K_a x_i`. Define
    /// `T_w = Σ_j w_j x_j⊗x_j⊗x_j`, `r_i = T_c[z_i, z_i, ·]`, `s_i = r_iᵀz_i`
    /// and `s⁽ᵇ⁾_i = T_{c_g[·,b]}[z_i, z_i, z_i]`. Relabelling `i ↔ j` under the
    /// symmetry of `H⁻¹`, `K_a` and `K_ab` turns every row-pair sum of the jet
    /// product `c_i c_j K_ij³` into a row-local one:
    ///
    /// ```text
    ///   12·H[a,b] = 2 Σ_i c_h[i,a,b] s_i + Σ_i (c_g[i,a] s⁽ᵇ⁾_i + c_g[i,b] s⁽ᵃ⁾_i)
    ///             + 3 ⟨K_ab, W⟩ + 6 Σ_i c_v[i] T_c[z_i, K_a x_i, K_b x_i]
    ///             + 6 Σ_i c_g[i,a] r_iᵀK_b x_i + 6 Σ_i c_g[i,b] r_iᵀK_a x_i,
    ///   W = Σ_i c_v[i] x_i r_iᵀ.
    /// ```
    ///
    /// The second derivative `K_ab` enters only through `⟨K_ab, W⟩`, so this
    /// returns the other terms over 12 together with `W`, and the caller folds
    /// `¼ W` into the one trace it contracts against every `K_ab` (see
    /// [`Self::tk_hessian_rho_canonical_logit_with_route`]).
    ///
    /// That costs `O(n·((2 + 3k)·p³ + k²·p²))` against
    /// `O(n²·((2 + k)·p + k²))` for [`Self::tk_rho_hessian_pair_blocks`]. Returns
    /// `None` when the memory ledger cannot admit the `(1 + k)·p³` tensors, in
    /// which case the row-block route runs.
    fn tk_rho_hessian_pair_tensor(
        x_dense: &Array2<f64>,
        xk0: &Array2<f64>,
        xka: &[Array2<f64>],
        c_v: &Array1<f64>,
        c_g: &Array2<f64>,
        c_h: &ndarray::Array3<f64>,
    ) -> Result<Option<(Array2<f64>, Array2<f64>)>, EstimationError> {
        let n = x_dense.nrows();
        let p = x_dense.ncols();
        let k = c_g.ncols();
        let context = "Tierney-Kadane rho-Hessian design tensors";
        let working = match gam_runtime::resource::MemoryGovernor::global()
            .try_reserve_dense_f64_copies(p.saturating_mul(p), p, k.saturating_add(1), context)
        {
            Ok(reservation) => reservation,
            Err(error) => {
                log::debug!("{context} refused by the memory ledger ({error}); evaluating row pairs");
                return Ok(None);
            }
        };
        let t_c = Self::tk_weighted_design_tensor(x_dense, c_v);
        let t_g: Vec<Array2<f64>> = (0..k)
            .map(|b| Self::tk_weighted_design_tensor(x_dense, &c_g.column(b).to_owned()))
            .collect();
        let total = gam_linalg::pairwise_reduce::par_deterministic_block_fold(
            n,
            |range: core::ops::Range<usize>| {
                let mut local = Array2::<f64>::zeros((k, k));
                let mut w = Array2::<f64>::zeros((p, p));
                for row in range {
                    let z = xk0.row(row);
                    let x_row = x_dense.row(row);
                    let zz = Array1::from_shape_fn(p * p, |index| z[index / p] * z[index % p]);
                    let r = t_c.t().dot(&zz);
                    let s = r.dot(&z);
                    let s_g: Vec<f64> = t_g.iter().map(|t| t.t().dot(&zz).dot(&z)).collect();
                    let r_w: Vec<f64> = (0..k).map(|a| r.dot(&xka[a].row(row))).collect();
                    let tw: Vec<Array1<f64>> = (0..k).map(|b| t_c.dot(&xka[b].row(row))).collect();
                    for a in 0..k {
                        let w_a = xka[a].row(row);
                        let zw_a =
                            Array1::from_shape_fn(p * p, |index| z[index / p] * w_a[index % p]);
                        for b in 0..k {
                            let triple = zw_a.dot(&tw[b]);
                            local[[a, b]] += (2.0 * c_h[[row, a, b]] * s
                                + c_g[[row, a]] * s_g[b]
                                + c_g[[row, b]] * s_g[a]
                                + 6.0 * c_v[row] * triple
                                + 6.0 * c_g[[row, a]] * r_w[b]
                                + 6.0 * c_g[[row, b]] * r_w[a])
                                / 12.0;
                        }
                    }
                    for u in 0..p {
                        let scaled = c_v[row] * x_row[u];
                        for v in 0..p {
                            w[[u, v]] += scaled * r[v];
                        }
                    }
                }
                (local, w)
            },
            |(mut left, mut left_w), (right, right_w)| {
                left += &right;
                left_w += &right_w;
                (left, left_w)
            },
        )
        .unwrap_or_else(|| (Array2::<f64>::zeros((k, k)), Array2::<f64>::zeros((p, p))));
        // The ledger charge covers the design tensors, so it is released after them.
        drop((t_c, t_g));
        drop(working);
        if total.0.iter().chain(total.1.iter()).any(|value| !value.is_finite()) {
            crate::bail_invalid_estim!("{context} produced a non-finite entry");
        }
        Ok(Some(total))
    }

    /// The ρ-Hessian block of `¹⁄₁₂ Σ_ij c_i c_j K_ij³` by row blocks.
    ///
    /// The inputs are those of [`Self::tk_rho_hessian_pair_tensor`], so the
    /// row-pair entries are `K_ij = z_i·x_j` and `(K_a)_ij = (K_a x_i)·x_j`. With
    /// `r_i = Σ_j c_j K_ij² x_j`, `s_i = Σ_j c_j K_ij³` and
    /// `s⁽ᵇ⁾_i = Σ_j c_g[j,b] K_ij³`, the same relabelling gives
    ///
    /// ```text
    ///   12·H[a,b] = 2 Σ_i c_h[i,a,b] s_i + Σ_i (c_g[i,a] s⁽ᵇ⁾_i + c_g[i,b] s⁽ᵃ⁾_i)
    ///             + 3 ⟨K_ab, W⟩ + 6 Σ_i c_g[i,a] r_iᵀK_b x_i + 6 Σ_i c_g[i,b] r_iᵀK_a x_i
    ///             + 6 Σ_ij c_v[i] c_v[j] K_ij (K_a)_ij (K_b)_ij,
    ///   W = Σ_i c_v[i] x_i r_iᵀ,
    /// ```
    ///
    /// and, like the tensor route, it returns every term but `⟨K_ab, W⟩` over 12
    /// together with `W`.
    ///
    /// Each row block `I` walks the column tiles `J`, forming `K_IJ` and every
    /// `(K_a)_IJ` with one GEMM each, so the last sum is a `k×k` Gram of the
    /// tiles `(K_a)_IJ` under the weights `c_i c_j K_ij`. That costs
    /// `O(n²·((2 + k)·p + k²))` products in `O(k·BASE_CHUNK²)` working memory,
    /// against the `O(n²·k²·p)` of evaluating the jet product row pair by row pair.
    fn tk_rho_hessian_pair_blocks(
        x_dense: &Array2<f64>,
        xk0: &Array2<f64>,
        xka: &[Array2<f64>],
        c_v: &Array1<f64>,
        c_g: &Array2<f64>,
        c_h: &ndarray::Array3<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>), EstimationError> {
        use gam_linalg::faer_ndarray::{fast_ab, fast_abt, fast_atb};
        let n = x_dense.nrows();
        let p = x_dense.ncols();
        let k = c_g.ncols();
        let tile = gam_linalg::pairwise_reduce::BASE_CHUNK;
        // Right-hand sides shared by every block: `[c_v | c_g]` for `s` and
        // `s⁽ᵇ⁾`, and the `c_v`-weighted design for `r`.
        let mut weights = Array2::<f64>::zeros((n, k + 1));
        weights.column_mut(0).assign(c_v);
        weights.slice_mut(s![.., 1..]).assign(c_g);
        let cx = x_dense * &c_v.view().insert_axis(Axis(1));
        let folded = gam_linalg::pairwise_reduce::par_deterministic_block_fold(
            n,
            |range: core::ops::Range<usize>| {
                gam_problem::with_nested_parallel(|| {
                    let lo = range.start;
                    let m = range.len();
                    let xk0_rows = xk0.slice(s![range.clone(), ..]);
                    // Block `a` of `stacked` holds the rows `K_a x_i`, i ∈ I, so one
                    // GEMM against a column tile gives every `(K_a)_IJ`.
                    let mut stacked = Array2::<f64>::zeros((k * m, p));
                    for (a, xk) in xka.iter().enumerate() {
                        stacked
                            .slice_mut(s![a * m..(a + 1) * m, ..])
                            .assign(&xk.slice(s![range.clone(), ..]));
                    }
                    let mut r = Array2::<f64>::zeros((m, p));
                    let mut cubes = Array2::<f64>::zeros((m, k + 1));
                    let mut triple = Array2::<f64>::zeros((k, k));
                    let mut start = 0;
                    while start < n {
                        let end = (start + tile).min(n);
                        let t = end - start;
                        let x_tile = x_dense.slice(s![start..end, ..]);
                        let k0 = fast_abt(&xk0_rows, &x_tile);
                        let squares = &k0 * &k0;
                        r += &fast_ab(&squares, &cx.slice(s![start..end, ..]));
                        let cubes_tile = &squares * &k0;
                        cubes += &fast_ab(&cubes_tile, &weights.slice(s![start..end, ..]));
                        let ka = fast_abt(&stacked, &x_tile)
                            .into_shape_with_order((k, m * t))
                            .expect("a standard-layout (k·m)×t product reshapes to k×(m·t)");
                        let pair_weight = Array1::from_shape_fn(m * t, |index| {
                            let (i, j) = (index / t, index % t);
                            c_v[lo + i] * c_v[start + j] * k0[[i, j]]
                        });
                        triple += &fast_abt(&ka, &(&ka * &pair_weight));
                        start = end;
                    }
                    let c_g_rows = c_g.slice(s![range.clone(), ..]);
                    let mut local = Array2::<f64>::zeros((k, k));
                    for i in 0..m {
                        let s_i = cubes[[i, 0]];
                        for a in 0..k {
                            for b in 0..k {
                                local[[a, b]] += 2.0 * c_h[[lo + i, a, b]] * s_i;
                            }
                        }
                    }
                    let cubes_g = fast_atb(&c_g_rows, &cubes.slice(s![.., 1..]));
                    local += &cubes_g;
                    local += &cubes_g.t();
                    // `q[i, b] = r_iᵀ K_b x_i`.
                    let q = Array2::from_shape_fn((m, k), |(i, b)| {
                        stacked.row(b * m + i).dot(&r.row(i))
                    });
                    let cq = fast_atb(&c_g_rows, &q);
                    local += &(&cq * 6.0);
                    local += &(&cq.t() * 6.0);
                    local += &(&triple * 6.0);
                    let w = fast_atb(&cx.slice(s![range.clone(), ..]), &r);
                    (local, w)
                })
            },
            |(mut left, mut left_w), (right, right_w)| {
                left += &right;
                left_w += &right_w;
                (left, left_w)
            },
        );
        let Some((mut total, w)) = folded else {
            return Ok((Array2::zeros((k, k)), Array2::zeros((p, p))));
        };
        total.mapv_inplace(|value| value / 12.0);
        if total.iter().chain(w.iter()).any(|value| !value.is_finite()) {
            crate::bail_invalid_estim!(
                "Tierney-Kadane rho-Hessian row blocks produced a non-finite entry"
            );
        }
        Ok((total, w))
    }

    pub(crate) fn tk_scalar_from_shared(
        x_dense: &Array2<f64>,
        z: &Array2<f64>,
        d_array: &Array1<f64>,
        shared: &TkSharedIntermediates,
        gram: &mut Array2<f64>,
    ) -> Result<f64, EstimationError> {
        let q_term = -0.125
            * d_array
                .iter()
                .zip(shared.h_diag.iter())
                .map(|(&d_i, &h_i)| d_i * h_i * h_i)
                .sum::<f64>();
        let t2_term = 0.125 * shared.x_m.dot(&shared.y);

        let t1_sum = match shared.row_pair_tensor.as_ref() {
            Some(tensor) => Self::tk_active_weighted_sum(&shared.active_blocks, &tensor.s),
            None => {
                let mut t1_sum = 0.0_f64;
                for (j_block_idx, j_block) in shared.active_blocks.iter().enumerate() {
                    let j0 = j_block.start;
                    let j1 = j_block.end;
                    for i_block in &shared.active_blocks[..=j_block_idx] {
                        let i0 = i_block.start;
                        let i1 = i_block.end;
                        Self::tk_fill_gram_block(x_dense, z, i0, i1, j0, j1, gram);
                        let mut block_sum = 0.0_f64;
                        for &(bi, ci) in &i_block.entries {
                            for &(bj, cj) in &j_block.entries {
                                let kij = gram[[bi, bj]];
                                block_sum += ci * cj * kij * kij * kij;
                            }
                        }
                        t1_sum += if i0 == j0 { block_sum } else { 2.0 * block_sum };
                    }
                }
                t1_sum
            }
        };

        let value = q_term + t1_sum / 12.0 + t2_term;
        if !value.is_finite() {
            crate::bail_invalid_estim!(
                "Tierney-Kadane correction produced non-finite value: {value}"
            );
        }
        Ok(value)
    }

    pub(crate) fn tk_active_blocks(c_array: &Array1<f64>) -> Vec<TkActiveBlock> {
        let n = c_array.len();
        let mut blocks = Vec::with_capacity(n.div_ceil(TK_BLOCK_SIZE));
        for start in (0..n).step_by(TK_BLOCK_SIZE) {
            let end = (start + TK_BLOCK_SIZE).min(n);
            let entries = c_array
                .slice(s![start..end])
                .iter()
                .enumerate()
                .filter_map(|(offset, &value)| (value != 0.0).then_some((offset, value)))
                .collect::<Vec<_>>();
            if !entries.is_empty() {
                blocks.push(TkActiveBlock {
                    start,
                    end,
                    entries,
                });
            }
        }
        blocks
    }

    pub(crate) fn tk_active_weighted_trace(
        active_blocks: &[TkActiveBlock],
        x_vk: &Array1<f64>,
        lev_p: &Array1<f64>,
    ) -> f64 {
        let mut trace = 0.0;
        for block in active_blocks {
            for &(offset, c_i) in &block.entries {
                let i = block.start + offset;
                trace += c_i * x_vk[i] * lev_p[i];
            }
        }
        trace
    }

    pub(crate) fn tk_fill_gram_block(
        x_dense: &Array2<f64>,
        z: &Array2<f64>,
        i0: usize,
        i1: usize,
        j0: usize,
        j1: usize,
        gram: &mut Array2<f64>,
    ) {
        let rows = i1 - i0;
        let cols = j1 - j0;
        assert!(rows <= gram.nrows());
        assert!(cols <= gram.ncols());
        let x_block = x_dense.slice(s![i0..i1, ..]);
        let z_block = z.slice(s![.., j0..j1]);
        let mut target = gram.slice_mut(s![..rows, ..cols]);
        ndarray::linalg::general_mat_mul(1.0, &x_block, &z_block, 0.0, &mut target);
    }

    pub(crate) fn tk_fill_gram_block_entries_scalar(
        x_dense: &Array2<f64>,
        z: &Array2<f64>,
        i_block: &TkActiveBlock,
        j_block: &TkActiveBlock,
        gram: &mut Array2<f64>,
    ) {
        let p = x_dense.ncols();
        for &(bi, _) in &i_block.entries {
            let ii = i_block.start + bi;
            for &(bj, _) in &j_block.entries {
                let jj = j_block.start + bj;
                gram[[bi, bj]] = (0..p)
                    .map(|col| x_dense[[ii, col]] * z[[col, jj]])
                    .sum::<f64>();
            }
        }
    }

    pub(crate) fn tk_gradient_from_shared(
        x_dense: &Array2<f64>,
        z: &Array2<f64>,
        c_array: &Array1<f64>,
        d_array: &Array1<f64>,
        e_array: &Array1<f64>,
        tk_penalties: &[gam_terms::construction::CanonicalPenalty],
        lambdas: &[f64],
        ext_drifts: &[Array2<f64>],
        ext_eta_fixed: &[Option<Array1<f64>>],
        ext_x_fixed: &[Option<Array2<f64>>],
        x_vks: &[Array1<f64>],
        shared: &TkSharedIntermediates,
        gram: &mut Array2<f64>,
    ) -> Result<Array1<f64>, EstimationError> {
        let n = x_dense.nrows();
        let p = x_dense.ncols();
        let k = tk_penalties.len();
        let total_k = k + ext_drifts.len();
        if x_vks.len() != total_k {
            crate::bail_invalid_estim!(
                "Tierney-Kadane correction internal gradient arity mismatch: {} response modes for {} coordinates",
                x_vks.len(),
                total_k
            );
        }
        let x_y = gam_linalg::faer_ndarray::fast_av(x_dense, &shared.y);

        let mut diag_combined = Array1::<f64>::zeros(n);
        ndarray::Zip::from(&mut diag_combined)
            .and(d_array)
            .and(&shared.h_diag)
            .and(c_array)
            .and(&x_y)
            .par_for_each(|o, &d, &h, &c, &xy| *o = d * h - c * xy);
        // Deterministic parallel row reduction: length-only pairwise tree so
        // the accumulated float result never depends on thread count or work
        // stealing (#2228 determinism probe — rayon fold/reduce grouping is
        // demand-driven and made this sum nondeterministic run-to-run).
        let mut p_total = gam_linalg::pairwise_reduce::par_deterministic_block_fold(
            n,
            |range: core::ops::Range<usize>| {
                let mut local = Array2::<f64>::zeros((p, p));
                for i in range {
                    let wi = diag_combined[i];
                    if wi == 0.0 {
                        continue;
                    }
                    for a in 0..p {
                        let wa = wi * z[[a, i]];
                        for b in a..p {
                            let val = wa * z[[b, i]];
                            local[[a, b]] += val;
                            if a != b {
                                local[[b, a]] += val;
                            }
                        }
                    }
                }
                local
            },
            |mut left, right| {
                left += &right;
                left
            },
        )
        .unwrap_or_else(|| Array2::<f64>::zeros((p, p)));
        p_total.mapv_inplace(|v| 0.25 * v);
        for a in 0..p {
            for b in 0..p {
                p_total[[a, b]] -= 0.125 * shared.y[a] * shared.y[b];
            }
        }

        let active_total = match shared.row_pair_tensor.as_ref() {
            Some(tensor) => Self::tk_tensor_active_total(z, &shared.active_blocks, tensor),
            None => {
                let active_pairs: Vec<(usize, usize)> = (0..shared.active_blocks.len())
                    .flat_map(|j_block_idx| {
                        (0..=j_block_idx).map(move |i_block_idx| (i_block_idx, j_block_idx))
                    })
                    .collect();
                // Same deterministic tree over the active block-pair list (order is
                // the deterministic `active_pairs` construction above).
                gam_linalg::pairwise_reduce::par_deterministic_block_fold(
                    active_pairs.len(),
                    |pair_range: core::ops::Range<usize>| {
                        let mut local = Array2::<f64>::zeros((p, p));
                        for &(i_block_idx, j_block_idx) in &active_pairs[pair_range] {
                            let i_block = &shared.active_blocks[i_block_idx];
                            let j_block = &shared.active_blocks[j_block_idx];
                            let sym_factor = if i_block_idx == j_block_idx { 1.0 } else { 2.0 };
                            for &(bi, ci) in &i_block.entries {
                                let ii = i_block.start + bi;
                                for &(bj, cj) in &j_block.entries {
                                    let jj = j_block.start + bj;
                                    let gij = (0..p)
                                        .map(|col| x_dense[[ii, col]] * z[[col, jj]])
                                        .sum::<f64>();
                                    let weight = ci * cj * gij * gij;
                                    let scale = -0.25 * weight * sym_factor;
                                    if ii == jj {
                                        for a in 0..p {
                                            let za = z[[a, ii]];
                                            for b in a..p {
                                                let val = scale * za * z[[b, ii]];
                                                local[[a, b]] += val;
                                                if a != b {
                                                    local[[b, a]] += val;
                                                }
                                            }
                                        }
                                    } else {
                                        let half_scale = 0.5 * scale;
                                        for a in 0..p {
                                            let z_ii_a = z[[a, ii]];
                                            let z_jj_a = z[[a, jj]];
                                            for b in 0..p {
                                                local[[a, b]] += half_scale
                                                    * (z_ii_a * z[[b, jj]] + z_jj_a * z[[b, ii]]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        local
                    },
                    |mut left, right| {
                        left += &right;
                        left
                    },
                )
                .unwrap_or_else(|| Array2::<f64>::zeros((p, p)))
            }
        };
        p_total += &active_total;

        let xp = gam_linalg::faer_ndarray::fast_ab(x_dense, &p_total);
        let mut lev_p = Array1::<f64>::zeros(n);
        ndarray::Zip::from(&mut lev_p)
            .and(xp.rows())
            .and(x_dense.rows())
            .par_for_each(|o, xp_row, x_row| *o = xp_row.dot(&x_row));


        let mut gradient = Array1::<f64>::zeros(total_k);
        // The dominant `O(n²·p)` direct term for all `k` canonical directions
        // shares one gram assembly (the row-pair block is direction-independent):
        // fill each block once and reuse it, cutting the per-eval cost from
        // `O(k·n²·p)` to `O(n²·p)` bit-identically (#1575).
        let canonical_direct = Self::tk_direct_gradient_canonical_batched(
            x_dense, z, c_array, d_array, e_array, x_vks, k, shared, gram,
        )?;
        for idx in 0..k {
            let cp = &tk_penalties[idx];
            let r = &cp.col_range;
            let p_block = p_total.slice(s![r.start..r.end, r.start..r.end]);
            let rk_p = cp.root.dot(&p_block);
            let trace_ak_p = lambdas[idx]
                * (0..cp.rank())
                    .map(|row| rk_p.row(row).dot(&cp.root.row(row)))
                    .sum::<f64>();
            let correction_trace =
                Self::tk_active_weighted_trace(&shared.active_blocks, &x_vks[idx], &lev_p);
            let direct = canonical_direct[idx];
            gradient[idx] = trace_ak_p - correction_trace + direct;
        }
        let ext_values = (0..ext_drifts.len())
            .into_par_iter()
            .map(|extra_idx| -> Result<(usize, f64), EstimationError> {
                let drift = &ext_drifts[extra_idx];
                if drift.raw_dim() != p_total.raw_dim() {
                    crate::bail_invalid_estim!(
                        "Tierney-Kadane ext penalty drift shape mismatch: expected {}x{}, got {}x{}",
                        p,
                        p,
                        drift.nrows(),
                        drift.ncols()
                    );
                }
                let mut trace_ak_p = 0.0;
                for row in 0..p {
                    for col in 0..p {
                        trace_ak_p += drift[[row, col]] * p_total[[col, row]];
                    }
                }
                let x_vk_idx = k + extra_idx;
                let correction_trace =
                    Self::tk_active_weighted_trace(&shared.active_blocks, &x_vks[x_vk_idx], &lev_p);
                let mut eta_total = x_vks[x_vk_idx].mapv(|value| -value);
                if let Some(eta_fixed) = ext_eta_fixed
                    .get(extra_idx)
                    .and_then(|value| value.as_ref())
                {
                    if eta_fixed.len() != n {
                        crate::bail_invalid_estim!(
                            "Tierney-Kadane ext fixed eta length mismatch: expected {}, got {}",
                            n,
                            eta_fixed.len()
                        );
                    }
                    eta_total += eta_fixed;
                }
                let x_fixed = ext_x_fixed.get(extra_idx).and_then(|value| value.as_ref());
                if let Some(x_fixed) = x_fixed
                    && x_fixed.raw_dim() != x_dense.raw_dim() {
                        crate::bail_invalid_estim!(
                            "Tierney-Kadane ext fixed design shape mismatch: expected {}x{}, got {}x{}",
                            x_dense.nrows(),
                            x_dense.ncols(),
                            x_fixed.nrows(),
                            x_fixed.ncols()
                        );
                    }
                let mut local_gram = Array2::<f64>::zeros((TK_BLOCK_SIZE, TK_BLOCK_SIZE));
                let direct = Self::tk_direct_gradient_from_cd_and_design(
                    x_dense,
                    z,
                    c_array,
                    d_array,
                    e_array,
                    &eta_total,
                    x_fixed,
                    shared,
                    &mut local_gram,
                    false,
                )?;
                Ok((x_vk_idx, trace_ak_p - correction_trace + direct))
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (idx, value) in ext_values {
            gradient[idx] = value;
        }

        for g in gradient.iter_mut() {
            if !g.is_finite() {
                crate::bail_invalid_estim!(
                    "Tierney-Kadane correction produced a non-finite gradient entry"
                );
            }
        }
        Ok(gradient)
    }

    /// Direct analytic derivative of the TK scalar through the per-row
    /// curvature carriers and design rows, with `H⁻¹` held fixed.
    ///
    /// For
    ///   V_TK = -1/8 Σ d_i h_i^2 + 1/12 Σ c_i c_j K_ij^3 + 1/8 qᵀH⁻¹q,
    /// where `h_i = K_ii`, `K_ij = x_iᵀH⁻¹x_j`, and `q = Xᵀ(c ⊙ h)`,
    /// the direct terms are:
    ///   c' = d ⊙ η',  d' = e ⊙ η',
    ///   h'_i = 2 x'ᵢᵀH⁻¹x_i,
    ///   K'_ij = x'ᵢᵀH⁻¹x_j + x'ⱼᵀH⁻¹x_i,
    ///   q' = Xᵀ(c'⊙h + c⊙h') + X'ᵀ(c⊙h).
    /// The remaining `H`-drift part of dV_TK/dθ is assembled by
    /// `tk_gradient_from_shared`.
    /// Batched direct TK ρ-gradient for the `k` canonical smoothing directions,
    /// sharing the dominant `O(n²·p)` gram assembly.
    ///
    /// The per-direction [`tk_direct_gradient_from_cd_and_design`] refills the
    /// row-pair gram block `Gᵢⱼ = xᵢᵀH⁻¹xⱼ` (`tk_fill_gram_block`) for EVERY
    /// canonical direction, yet that block depends only on `(x_dense, z)` — it is
    /// identical across directions (only the per-row `c/c'` weights differ). For
    /// the default-ON binomial/logit Firth path this gram assembly is the
    /// dominant `O(n²·p)` cost of every outer gradient evaluation, so refilling
    /// it `k` times is a `k×` waste (#1575). Here each gram block is filled ONCE
    /// and consumed by all `k` directions, cutting the dominant term from
    /// `O(k·n²·p)` to `O(n²·p) + O(k·n²)` with no accuracy change.
    ///
    /// The result is BIT-IDENTICAL to calling
    /// `tk_direct_gradient_from_cd_and_design` per direction (canonical case:
    /// `x_fixed = None`, dense kernels): each direction accumulates `c_term`
    /// over the SAME `(j_block outer, i_block ≤ j_block)` order and the SAME
    /// entry order, reading the identical `tk_fill_gram_block` values. The active
    /// block set is the UNION over directions (a row participates if `c_array` OR
    /// any direction's `c'` is nonzero); a row absent from a given direction's
    /// own active set has `c = c' = 0` there and contributes exactly `0.0` to its
    /// `c_term`, and `+= sym·0.0` at the union's extra block-pairs leaves the
    /// per-direction running sum unchanged — so `direct[idx]` equals the
    /// per-direction value byte-for-byte. Locked by
    /// `tk_direct_gradient_canonical_batched_matches_per_direction_bit_identical_1575`.
    pub(crate) fn tk_direct_gradient_canonical_batched(
        x_dense: &Array2<f64>,
        z: &Array2<f64>,
        c_array: &Array1<f64>,
        d_array: &Array1<f64>,
        e_array: &Array1<f64>,
        x_vks: &[Array1<f64>],
        k: usize,
        shared: &TkSharedIntermediates,
        gram: &mut Array2<f64>,
    ) -> Result<Vec<f64>, EstimationError> {
        let n = x_dense.nrows();

        // Per-direction working weights and the cheap (non-gram) gradient terms.
        // These replicate the canonical-path arithmetic of
        // `tk_direct_gradient_from_cd_and_design` (x_fixed = None ⇒ h' = 0, so
        // the `-0.25·Σ d·h·h'` term and the `X'ᵀ(c⊙h)` / `c⊙h'` contributions
        // vanish identically) term-for-term, in the identical association
        // `d_term + c_term + q_term`.
        let mut c_primes: Vec<Array1<f64>> = Vec::with_capacity(k);
        let mut d_terms = vec![0.0_f64; k];
        let mut q_terms = vec![0.0_f64; k];
        for idx in 0..k {
            let eta_total = x_vks[idx].mapv(|value| -value);
            let mut c_prime = Array1::<f64>::zeros(n);
            let mut d_prime = Array1::<f64>::zeros(n);
            ndarray::Zip::from(&mut c_prime)
                .and(d_array)
                .and(&eta_total)
                .par_for_each(|out, &d, &eta| *out = d * eta);
            ndarray::Zip::from(&mut d_prime)
                .and(e_array)
                .and(&eta_total)
                .par_for_each(|out, &e, &eta| *out = e * eta);
            // q' = Xᵀ(c'⊙h)  (h' = 0 for canonical penalties).
            let q_weight_prime = &c_prime * &shared.h_diag;
            let q_prime = gam_linalg::faer_ndarray::fast_atv(x_dense, &q_weight_prime);
            q_terms[idx] = 0.25 * q_prime.dot(&shared.y);
            d_terms[idx] = -0.125
                * d_prime
                    .iter()
                    .zip(shared.h_diag.iter())
                    .map(|(&dp, &h)| dp * h * h)
                    .sum::<f64>();
            c_primes.push(c_prime);
        }

        let c_terms: Vec<f64> = match shared.row_pair_tensor.as_ref() {
            Some(tensor) => c_primes
                .iter()
                .map(|c_prime| Self::tk_tensor_direct_c_term(c_prime, tensor))
                .collect(),
            None => {
                // Union active-block structure over all directions (see doc comment):
                // filling each gram block once and letting every direction sum over the
                // union is bit-identical to per-direction blocks.
                let mut blocks: Vec<TkActiveBlock> = Vec::with_capacity(n.div_ceil(TK_BLOCK_SIZE));
                for start in (0..n).step_by(TK_BLOCK_SIZE) {
                    let end = (start + TK_BLOCK_SIZE).min(n);
                    let mut entries: Vec<(usize, f64)> = Vec::new();
                    for offset in 0..(end - start) {
                        let row = start + offset;
                        let active =
                            c_array[row] != 0.0 || c_primes.iter().any(|cp| cp[row] != 0.0);
                        if active {
                            entries.push((offset, 0.0));
                        }
                    }
                    if !entries.is_empty() {
                        blocks.push(TkActiveBlock {
                            start,
                            end,
                            entries,
                        });
                    }
                }

                let mut c_terms = vec![0.0_f64; k];
                for (j_block_idx, j_block) in blocks.iter().enumerate() {
                    let j0 = j_block.start;
                    let j1 = j_block.end;
                    for i_block in &blocks[..=j_block_idx] {
                        let i0 = i_block.start;
                        let i1 = i_block.end;
                        // Fill the gram block ONCE; consume it for every direction.
                        Self::tk_fill_gram_block(x_dense, z, i0, i1, j0, j1, gram);
                        let sym_factor = if i0 == j0 { 1.0 } else { 2.0 };
                        for idx in 0..k {
                            let cp = &c_primes[idx];
                            let mut block_sum = 0.0_f64;
                            for &(bi, _) in &i_block.entries {
                                let ii = i0 + bi;
                                let ci = c_array[ii];
                                let cpi = cp[ii];
                                for &(bj, _) in &j_block.entries {
                                    let jj = j0 + bj;
                                    let cj = c_array[jj];
                                    let gij = gram[[bi, bj]];
                                    let cpj = cp[jj];
                                    let c_direct = (cpi * cj + ci * cpj) * gij * gij * gij / 12.0;
                                    block_sum += c_direct;
                                }
                            }
                            c_terms[idx] += sym_factor * block_sum;
                        }
                    }
                }
                c_terms
            }
        };

        let mut out = Vec::with_capacity(k);
        for idx in 0..k {
            let value = d_terms[idx] + c_terms[idx] + q_terms[idx];
            if !value.is_finite() {
                crate::bail_invalid_estim!(
                    "Tierney-Kadane direct c/d derivative produced non-finite value: {value}"
                );
            }
            out.push(value);
        }
        Ok(out)
    }

    pub(crate) fn tk_direct_gradient_from_cd_and_design(
        x_dense: &Array2<f64>,
        z: &Array2<f64>,
        c_array: &Array1<f64>,
        d_array: &Array1<f64>,
        e_array: &Array1<f64>,
        eta_total: &Array1<f64>,
        x_fixed: Option<&Array2<f64>>,
        shared: &TkSharedIntermediates,
        gram: &mut Array2<f64>,
        use_dense_kernels: bool,
    ) -> Result<f64, EstimationError> {
        let n = x_dense.nrows();
        if eta_total.len() != n || e_array.len() != n {
            crate::bail_invalid_estim!(
                "Tierney-Kadane direct derivative length mismatch: n={}, eta={}, e={}",
                n,
                eta_total.len(),
                e_array.len()
            );
        }

        let mut c_prime = Array1::<f64>::zeros(n);
        let mut d_prime = Array1::<f64>::zeros(n);
        ndarray::Zip::from(&mut c_prime)
            .and(d_array)
            .and(eta_total)
            .par_for_each(|out, &d, &eta| *out = d * eta);
        ndarray::Zip::from(&mut d_prime)
            .and(e_array)
            .and(eta_total)
            .par_for_each(|out, &e, &eta| *out = e * eta);

        let mut h_prime = Array1::<f64>::zeros(n);
        let mut design_q_prime = Array1::<f64>::zeros(x_dense.ncols());
        let has_design_deriv = x_fixed.is_some();
        if let Some(x_theta) = x_fixed {
            let ch = c_array * &shared.h_diag;
            design_q_prime += &gam_linalg::faer_ndarray::fast_atv(x_theta, &ch);
            // Contiguous rows of `Zᵀ` instead of stride-`n` columns of `Z`
            // (see `tk_shared_intermediates` for the measurement).
            let z_transposed = z.t();
            let z_rows = z_transposed.as_standard_layout();
            ndarray::Zip::from(&mut h_prime)
                .and(x_theta.rows())
                .and(z_rows.rows())
                .par_for_each(|o, xr, zr| *o = 2.0 * xr.dot(&zr));
        }

        let q_weight_prime = &(&c_prime * &shared.h_diag) + &(c_array * &h_prime);
        let q_prime = gam_linalg::faer_ndarray::fast_atv(x_dense, &q_weight_prime) + design_q_prime;
        let q_term_prime = 0.25 * q_prime.dot(&shared.y);

        let d_term_prime = -0.125
            * d_prime
                .iter()
                .zip(shared.h_diag.iter())
                .map(|(&dp, &h)| dp * h * h)
                .sum::<f64>()
            - 0.25
                * d_array
                    .iter()
                    .zip(shared.h_diag.iter())
                    .zip(h_prime.iter())
                    .map(|((&d, &h), &hp)| d * h * hp)
                    .sum::<f64>();

        let c_term_prime = match shared.row_pair_tensor.as_ref() {
            Some(tensor) => {
                // `¹⁄₄ Σ_ij c_i c_j K_ij² K'_ij` with `K'_ij = x'_iᵀz_j + x'_jᵀz_i` is
                // `¹⁄₂ Σ_ij c_i c_j K_ij² x'_iᵀz_j` by the symmetry of `K`.
                let design_term = x_fixed.map_or(0.0, |x_theta| {
                    0.5 * Self::tk_tensor_design_k_term(x_theta, c_array, tensor)
                });
                Self::tk_tensor_direct_c_term(&c_prime, tensor) + design_term
            }
            None => {
                let direct_blocks = Self::tk_cd_direct_active_blocks(c_array, &c_prime);
                let mut c_term_prime = 0.0_f64;
                // Hoist per-block-pair scratch outside the double loop. Both buffers
                // are sized at TK_BLOCK_SIZE × TK_BLOCK_SIZE; per-iteration we take
                // sub-views matching the actual (rows, cols) of the current block.
                let mut block_scratch = Array2::<f64>::zeros((TK_BLOCK_SIZE, TK_BLOCK_SIZE));
                let mut reverse_scratch = Array2::<f64>::zeros((TK_BLOCK_SIZE, TK_BLOCK_SIZE));
                for (j_block_idx, j_block) in direct_blocks.iter().enumerate() {
                    let j0 = j_block.start;
                    let j1 = j_block.end;
                    for i_block in &direct_blocks[..=j_block_idx] {
                        let i0 = i_block.start;
                        let i1 = i_block.end;
                        if use_dense_kernels {
                            Self::tk_fill_gram_block(x_dense, z, i0, i1, j0, j1, gram);
                        } else {
                            Self::tk_fill_gram_block_entries_scalar(
                                x_dense, z, i_block, j_block, gram,
                            );
                        }

                        let design_gram_active = if has_design_deriv && use_dense_kernels {
                            let x_theta = x_fixed.expect("design derivative checked above");
                            let rows = i1 - i0;
                            let cols = j1 - j0;
                            let mut block = block_scratch.slice_mut(s![..rows, ..cols]);
                            let x_theta_i = x_theta.slice(s![i0..i1, ..]);
                            let z_j = z.slice(s![.., j0..j1]);
                            ndarray::linalg::general_mat_mul(1.0, &x_theta_i, &z_j, 0.0, &mut block);
                            let mut reverse = reverse_scratch.slice_mut(s![..cols, ..rows]);
                            let x_theta_j = x_theta.slice(s![j0..j1, ..]);
                            let z_i = z.slice(s![.., i0..i1]);
                            ndarray::linalg::general_mat_mul(
                                1.0,
                                &x_theta_j,
                                &z_i,
                                0.0,
                                &mut reverse,
                            );
                            true
                        } else {
                            false
                        };

                        let mut block_sum = 0.0_f64;
                        for &(bi, _) in &i_block.entries {
                            let ii = i0 + bi;
                            let ci = c_array[ii];
                            let cpi = c_prime[ii];
                            for &(bj, _) in &j_block.entries {
                                let jj = j0 + bj;
                                let cj = c_array[jj];
                                let gij = gram[[bi, bj]];
                                let cpj = c_prime[jj];
                                let c_direct = (cpi * cj + ci * cpj) * gij * gij * gij / 12.0;
                                let k_direct = if design_gram_active {
                                    let kp = block_scratch[[bi, bj]] + reverse_scratch[[bj, bi]];
                                    0.25 * ci * cj * gij * gij * kp
                                } else if let Some(x_theta) = x_fixed {
                                    let kp = (0..x_dense.ncols())
                                        .map(|col| {
                                            x_theta[[ii, col]] * z[[col, jj]]
                                                + x_theta[[jj, col]] * z[[col, ii]]
                                        })
                                        .sum::<f64>();
                                    0.25 * ci * cj * gij * gij * kp
                                } else {
                                    0.0
                                };
                                block_sum += c_direct + k_direct;
                            }
                        }
                        let sym_factor = if i0 == j0 { 1.0 } else { 2.0 };
                        c_term_prime += sym_factor * block_sum;
                    }
                }
                c_term_prime
            }
        };

        let value = d_term_prime + c_term_prime + q_term_prime;
        if !value.is_finite() {
            crate::bail_invalid_estim!(
                "Tierney-Kadane direct c/d derivative produced non-finite value: {value}"
            );
        }
        Ok(value)
    }

    pub(crate) fn tk_cd_direct_active_blocks(
        c_array: &Array1<f64>,
        c_prime: &Array1<f64>,
    ) -> Vec<TkActiveBlock> {
        let n = c_array.len();
        let mut blocks = Vec::with_capacity(n.div_ceil(TK_BLOCK_SIZE));
        for start in (0..n).step_by(TK_BLOCK_SIZE) {
            let end = (start + TK_BLOCK_SIZE).min(n);
            let mut entries = Vec::new();
            for offset in 0..(end - start) {
                let idx = start + offset;
                if c_array[idx] != 0.0 || c_prime[idx] != 0.0 {
                    entries.push((offset, 0.0));
                }
            }
            if !entries.is_empty() {
                blocks.push(TkActiveBlock {
                    start,
                    end,
                    entries,
                });
            }
        }
        blocks
    }

    pub(crate) fn tk_penalty_dense(
        cp: &gam_terms::construction::CanonicalPenalty,
        lambda: f64,
        p: usize,
    ) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros((p, p));
        let r = &cp.col_range;
        for a in 0..cp.block_dim() {
            for b in 0..cp.block_dim() {
                let mut val = 0.0;
                for row in 0..cp.rank() {
                    val += cp.root[[row, a]] * cp.root[[row, b]];
                }
                out[[r.start + a, r.start + b]] = lambda * val;
            }
        }
        out
    }

    pub(crate) fn tk_xt_diag_x(x_dense: &Array2<f64>, diag: &Array1<f64>) -> Array2<f64> {
        Self::xt_diag_x_dense(x_dense, diag)
    }

    /// `A_k (β̂ − μ_k) = λ_k S_k (β̂ − μ_k)` in the full coefficient vector: the
    /// right-hand side of the mode response `H_F ∂β̂/∂ρ_k = −A_k (β̂ − μ_k)`,
    /// with the penalty centred on its prior mean exactly as the inner
    /// objective's `½ (β − μ_k)ᵀ A_k (β − μ_k)` term is.
    pub(crate) fn tk_penalty_mode_rhs(
        cp: &gam_terms::construction::CanonicalPenalty,
        lambda: f64,
        beta: &Array1<f64>,
        p: usize,
    ) -> Array1<f64> {
        let r = &cp.col_range;
        let beta_block = beta.slice(s![r.start..r.end]);
        let r_beta = cp.root.dot(&beta_block);
        let mut out = Array1::<f64>::zeros(p);
        for a in 0..cp.block_dim() {
            out[r.start + a] = (0..cp.rank())
                .map(|row| cp.root[[row, a]] * r_beta[row])
                .sum::<f64>()
                * lambda;
        }
        out
    }

    /// Exact ρ-Hessian of the Firth Laplace correction atom
    /// (see [`Self::tierney_kadane_analytic_core`]),
    ///
    /// ```text
    ///   C(ρ) = ½ log|H₀| − ½ log|H_F| − ½ tr(H₀⁻¹ H_φ) − TK(H₀),
    /// ```
    ///
    /// with every piece evaluated at the Firth mode `β̂(ρ)`.
    pub(crate) fn tk_hessian_rho_canonical_logit(
        x_dense: &Array2<f64>,
        c_array: &Array1<f64>,
        d_array: &Array1<f64>,
        e_array: &Array1<f64>,
        f_array: &Array1<f64>,
        tk_penalties: &[gam_terms::construction::CanonicalPenalty],
        lambdas: &[f64],
        beta: &Array1<f64>,
        firth_op: &super::FirthDenseOperator,
        hphi: &Array2<f64>,
        h_f: &TkSpdFactor,
        h_0: &TkSpdFactor,
    ) -> Result<Array2<f64>, EstimationError> {
        let route = TkRowPairRoute::predicted_rho_hessian(
            x_dense.nrows(),
            x_dense.ncols(),
            tk_penalties.len(),
        );
        Self::tk_hessian_rho_canonical_logit_with_route(
            x_dense,
            c_array,
            d_array,
            e_array,
            f_array,
            tk_penalties,
            lambdas,
            beta,
            firth_op,
            hphi,
            h_f,
            h_0,
            route,
        )
        .map(|(hessian, _)| hessian)
    }

    /// [`Self::tk_hessian_rho_canonical_logit`] with the row-pair route chosen by
    /// the caller, returning the route that actually ran (the tensor route falls
    /// back to row pairs when the memory ledger refuses its tensors).
    ///
    /// The mode moves on the Firth surface, so its derivatives are solved
    /// against `H_F`:
    ///
    /// ```text
    ///   β_i  = −v_i,  v_i = H_F⁻¹ A_i (β̂ − μ_i),
    ///   β_ij = H_F⁻¹ ( Ḣ_F,j v_i + A_i v_j − δ_ij A_i (β̂ − μ_i) ),
    /// ```
    ///
    /// with `Ḣ₀,i = A_i + Xᵀdiag(c ⊙ η_i)X`, `Ḣ_φ,i = DH_φ[β_i]`,
    /// `Ḣ_F,i = Ḣ₀,i − Ḣ_φ,i`, `η_i = Xβ_i`, and the second derivatives
    ///
    /// ```text
    ///   Ḧ₀,ij = Xᵀdiag(c ⊙ η_ij + d ⊙ η_i ⊙ η_j)X + δ_ij A_i,   η_ij = Xβ_ij,
    ///   Ḧ_φ,ij = DH_φ[β_ij] + D²H_φ[β_i, β_j].
    /// ```
    ///
    /// The determinant part is differentiated in closed form (below); the
    /// Tierney–Kadane scalar is carried in second-order ρ-jets on `K = H₀⁻¹`.
    pub(crate) fn tk_hessian_rho_canonical_logit_with_route(
        x_dense: &Array2<f64>,
        c_array: &Array1<f64>,
        d_array: &Array1<f64>,
        e_array: &Array1<f64>,
        f_array: &Array1<f64>,
        tk_penalties: &[gam_terms::construction::CanonicalPenalty],
        lambdas: &[f64],
        beta: &Array1<f64>,
        firth_op: &super::FirthDenseOperator,
        hphi: &Array2<f64>,
        h_f: &TkSpdFactor,
        h_0: &TkSpdFactor,
        route: TkRowPairRoute,
    ) -> Result<(Array2<f64>, TkRowPairRoute), EstimationError> {
        let n = x_dense.nrows();
        let p = x_dense.ncols();
        let k = tk_penalties.len();
        if k == 0 {
            return Ok((Array2::zeros((0, 0)), route));
        }
        if c_array.len() != n || d_array.len() != n || e_array.len() != n || f_array.len() != n {
            crate::bail_invalid_estim!(
                "Tierney-Kadane Hessian derivative arrays have inconsistent lengths"
            );
        }
        if hphi.dim() != (p, p) {
            crate::bail_invalid_estim!(
                "Tierney-Kadane Hessian Jeffreys curvature is {}x{}, expected {p}x{p}",
                hphi.nrows(),
                hphi.ncols()
            );
        }

        let k_mat = h_0.inverse();
        let g_f = h_f.inverse();

        let mut a_mats = Vec::with_capacity(k);
        let mut mode_rhs = Vec::with_capacity(k);
        let mut v = Vec::with_capacity(k);
        let mut eta_i = Vec::with_capacity(k);
        for idx in 0..k {
            let a = Self::tk_penalty_dense(&tk_penalties[idx], lambdas[idx], p);
            let rhs = Self::tk_penalty_mode_rhs(&tk_penalties[idx], lambdas[idx], beta, p);
            let vi = h_f.solve_vec(&rhs);
            let bi = vi.mapv(|value| -value);
            let ei = gam_linalg::faer_ndarray::fast_av(x_dense, &bi);
            a_mats.push(a);
            mode_rhs.push(rhs);
            v.push(vi);
            eta_i.push(ei);
        }

        // Each per-penalty Firth direction depends only on eta_i[idx], so it is
        // built once and shared by the first-derivative blocks, by the Jeffreys
        // trace jet of the determinant part, and by the second-order trace
        // against `Ω` below (#1575). The k builds are independent O(n·r²)
        // reduced-Gram passes, fanned across Rayon with the nested-BLAS guard
        // when there is more than one direction and more than one thread;
        // index-ordered collection keeps the Vec identical to the serial build.
        let fan_units = k > 1 && rayon::current_num_threads() > 1;
        let firth_dir_i: Vec<super::FirthDirection> = if fan_units {
            use rayon::prelude::*;
            eta_i
                .par_iter()
                .map(|e| {
                    gam_problem::with_nested_parallel(|| firth_op.direction_from_deta(e.clone()))
                })
                .collect()
        } else {
            eta_i
                .iter()
                .map(|e| firth_op.direction_from_deta(e.clone()))
                .collect()
        };

        // First-derivative blocks Ḣ₀,i and Ḣ_φ,i — k independent full-data
        // passes, fanned out under the same rule as the directions above.
        let compute_h_i = |idx: usize| -> (Array2<f64>, Array2<f64>) {
            let diag = c_array * &eta_i[idx];
            let mut h0 = &a_mats[idx] + &Self::tk_xt_diag_x(x_dense, &diag);
            gam_linalg::matrix::symmetrize_in_place(&mut h0);
            let phi = firth_op.hphi_direction(&firth_dir_i[idx]);
            (h0, phi)
        };
        let first_blocks: Vec<(Array2<f64>, Array2<f64>)> = if fan_units {
            use rayon::prelude::*;
            (0..k)
                .into_par_iter()
                .map(|idx| gam_problem::with_nested_parallel(|| compute_h_i(idx)))
                .collect()
        } else {
            (0..k).map(compute_h_i).collect()
        };
        let (h0_i, phi_i): (Vec<Array2<f64>>, Vec<Array2<f64>>) = first_blocks.into_iter().unzip();
        let hf_i: Vec<Array2<f64>> = h0_i.iter().zip(&phi_i).map(|(h0, phi)| h0 - phi).collect();

        let mut beta_ij: Vec<Vec<Array1<f64>>> = (0..k)
            .map(|_| (0..k).map(|_| Array1::<f64>::zeros(p)).collect())
            .collect();
        for i in 0..k {
            for j in 0..=i {
                let mut rhs = hf_i[j].dot(&v[i]);
                rhs += &a_mats[i].dot(&v[j]);
                if i == j {
                    rhs -= &mode_rhs[i];
                }
                let bij = h_f.solve_vec(&rhs);
                beta_ij[i][j] = bij.clone();
                beta_ij[j][i] = bij;
            }
        }

        use gam_linalg::faer_ndarray::{fast_ab, fast_atb};
        // Row `r` of a product `XΩ` is `Ωx_r` for symmetric `Ω`, so the row
        // leverage `ℓ = diag(XΩXᵀ)` is the row-wise dot of `XΩ` with `X`; the
        // jets below read `XK` and `XK_a` as GEMM operands the same way.
        let row_dots =
            |product: &Array2<f64>| -> Array1<f64> { (product * x_dense).sum_axis(Axis(1)) };
        let eta_mat = Array2::from_shape_fn((n, k), |(row, a)| eta_i[a][row]);
        // `tr(Ḧ₀,ab Ω)` for a symmetric `Ω`, with no p×p second derivative
        // formed. `Ḧ₀,ab = Xᵀ diag(c ∘ Xβ_ab + d ∘ η_a ∘ η_b) X + δ_ab A_a`, so
        // with `ℓ = diag(XΩXᵀ)`
        //
        //   tr(Ḧ₀,ab Ω) = (Xᵀ(c ∘ ℓ))·β_ab + Σ_r d_r ℓ_r η_a,r η_b,r + δ_ab ⟨A_a, Ω⟩,
        //
        // one O(n·p²) apply for the leverage plus O(k²) dots, against the
        // O(k²) dense p×p assemblies it replaces (fz0034).
        let h0_second_trace = |omega: &Array2<f64>| -> Array2<f64> {
            let leverage = row_dots(&fast_ab(x_dense, omega));
            let gamma = x_dense.t().dot(&(c_array * &leverage));
            let d_leverage = d_array * &leverage;
            let eta_gram =
                fast_atb(&eta_mat, &(&eta_mat * &d_leverage.view().insert_axis(Axis(1))));
            Array2::from_shape_fn((k, k), |(a, b)| {
                let mut value = gamma.dot(&beta_ij[a][b]) + eta_gram[[a, b]];
                if a == b {
                    value += (&a_mats[a] * omega).sum();
                }
                value
            })
        };

        // Determinant part D = ½ log|H₀| − ½ log|H_F| − ½ tr(G₀H_φ), G₀ = H₀⁻¹,
        // G_F = H_F⁻¹. Its first derivative is
        //   Ḋ_i = tr(M_H Ḣ₀,i) + tr(M_φ Ḣ_φ,i),
        //   M_H = ½ (G₀ − G_F + G₀H_φG₀),   M_φ = ½ (G_F − G₀),
        // and differentiating M_H, M_φ once more gives, with
        //   P_i = G₀Ḣ₀,i,  Q_i = G_FḢ_F,i,  R_i = G₀Ḣ_φ,i,  Σ = G₀H_φ,
        //   D̈_ij = tr(M_H Ḧ₀,ij) + tr(M_φ Ḧ_φ,ij)
        //        + ½ [ tr(Q_jQ_i) − tr(P_jP_i) − tr(P_jΣP_i) − tr(P_iΣP_j)
        //              + tr(R_jP_i) + tr(P_jR_i) ].
        // `M_H` and `M_φ` are symmetric and fixed across the pair loop, so both
        // second-derivative traces are read through the identities above rather
        // than from a materialized `Ḧ₀,ij` / `Ḧ_φ,ij` (fz0034).
        let sigma = k_mat.dot(hphi);
        let m_h = 0.5 * (&k_mat - &g_f + &sigma.dot(&k_mat));
        let m_phi = 0.5 * (&g_f - &k_mat);
        let p_mats: Vec<Array2<f64>> = h0_i.iter().map(|h| k_mat.dot(h)).collect();
        let q_mats: Vec<Array2<f64>> = hf_i.iter().map(|h| g_f.dot(h)).collect();
        let r_mats: Vec<Array2<f64>> = phi_i.iter().map(|h| k_mat.dot(h)).collect();
        let ps_mats: Vec<Array2<f64>> = p_mats.iter().map(|pm| pm.dot(&sigma)).collect();
        let h0_second_m_h = h0_second_trace(&m_h);
        // `Ḧ_φ,ij = DH_φ[β_ij] + D²H_φ[β_i, β_j]`, so `tr(M_φ Ḧ_φ,ij)` is the
        // trace jet of `H_φ` at the fixed `M_φ`: its linear part contracts the
        // mode's second derivative `η_ij = Xβ_ij`, its k×k part is the mixed
        // second directional derivative already traced.
        let (phi_linear, phi_second) = firth_op.hphi_direction_trace_jet(&m_phi, &firth_dir_i)?;
        let phi_gamma = x_dense.t().dot(&phi_linear);
        let mut det_hessian = Array2::<f64>::zeros((k, k));
        for i in 0..k {
            for j in 0..=i {
                let value = h0_second_m_h[[i, j]]
                    + phi_gamma.dot(&beta_ij[i][j])
                    + phi_second[[i, j]]
                    + 0.5
                        * (tk_trace_product(&q_mats[j], &q_mats[i])
                            - tk_trace_product(&p_mats[j], &p_mats[i])
                            - tk_trace_product(&ps_mats[j], &p_mats[i])
                            - tk_trace_product(&ps_mats[i], &p_mats[j])
                            + tk_trace_product(&r_mats[j], &p_mats[i])
                            + tk_trace_product(&p_mats[j], &r_mats[i]));
                det_hessian[[i, j]] = value;
                det_hessian[[j, i]] = value;
            }
        }

        // `K_a = -K Ḣ₀,a K` and
        // `K_ab = K Ḣ₀,b K Ḣ₀,a K + K Ḣ₀,a K Ḣ₀,b K - K Ḧ₀,ab K` with `K = H₀⁻¹`.
        // `M_a = K Ḣ₀,a` and `P_a = K Ḣ₀,a K` are formed once. The second
        // derivatives `K_ab` are never formed: every term of the jet sums below
        // that reads one is linear in it, so they are gathered into one trace
        // `⟨K_ab, Π⟩` against a single symmetric `Π`, contracted at the end.
        let compute_m_p = |idx: usize| -> (Array2<f64>, Array2<f64>) {
            let m = fast_ab(&k_mat, &h0_i[idx]);
            let p_mat = fast_ab(&m, &k_mat);
            (m, p_mat)
        };
        let m_p: Vec<(Array2<f64>, Array2<f64>)> = if fan_units {
            use rayon::prelude::*;
            (0..k)
                .into_par_iter()
                .map(|idx| gam_problem::with_nested_parallel(|| compute_m_p(idx)))
                .collect()
        } else {
            (0..k).map(compute_m_p).collect()
        };
        let k_i: Vec<Array2<f64>> = m_p
            .iter()
            .map(|(_, p_mat)| {
                let mut ki = p_mat.mapv(|value| -value);
                gam_linalg::matrix::symmetrize_in_place(&mut ki);
                ki
            })
            .collect();

        #[derive(Clone)]
        struct Jet {
            pub(crate) v: f64,
            pub(crate) g: Array1<f64>,
            pub(crate) h: Array2<f64>,
        }
        impl Jet {
            pub(crate) fn constant(v: f64, k: usize) -> Self {
                Self {
                    v,
                    g: Array1::zeros(k),
                    h: Array2::zeros((k, k)),
                }
            }
            pub(crate) fn add(&self, other: &Self) -> Self {
                Self {
                    v: self.v + other.v,
                    g: &self.g + &other.g,
                    h: &self.h + &other.h,
                }
            }
            pub(crate) fn scale(&self, a: f64) -> Self {
                Self {
                    v: self.v * a,
                    g: self.g.mapv(|x| x * a),
                    h: self.h.mapv(|x| x * a),
                }
            }
            pub(crate) fn mul(&self, other: &Self) -> Self {
                let k = self.g.len();
                let mut h = &self.h * other.v + &other.h * self.v;
                for i in 0..k {
                    for j in 0..k {
                        h[[i, j]] += self.g[i] * other.g[j] + other.g[i] * self.g[j];
                    }
                }
                Self {
                    v: self.v * other.v,
                    g: &self.g * other.v + &other.g * self.v,
                    h,
                }
            }
            pub(crate) fn square(&self) -> Self {
                self.mul(self)
            }
        }

        // Row `i` of `XK` and `XK_a` is `Kx_i` and `K_a x_i` (both symmetric),
        // so the diagonal jet `x_iᵀ(K, K_a)x_i` is a row-wise dot of each
        // product with `X`, and the row-pair sums below read `XK` and `XK_a` as
        // GEMM operands.
        let xk0 = fast_ab(x_dense, &k_mat);
        let xka: Vec<Array2<f64>> = k_i.iter().map(|ki| fast_ab(x_dense, ki)).collect();
        let hdiag_v = row_dots(&xk0);
        let hdiag_g: Vec<Array1<f64>> = xka.iter().map(|xk| row_dots(xk)).collect();
        // The `x_iᵀK_ab x_i` part of the jet is left zero: it enters only
        // linearly and is traced through `Π` below.
        let hdiag: Vec<Jet> = (0..n)
            .map(|row| {
                let mut jet = Jet::constant(hdiag_v[row], k);
                for a in 0..k {
                    jet.g[a] = hdiag_g[a][row];
                }
                jet
            })
            .collect();
        let mut cjet = Vec::with_capacity(n);
        let mut djet = Vec::with_capacity(n);
        for row in 0..n {
            let mut eta = Jet::constant(0.0, k);
            for a in 0..k {
                eta.g[a] = eta_i[a][row];
                for b in 0..k {
                    eta.h[[a, b]] = x_dense.row(row).dot(&beta_ij[a][b]);
                }
            }
            let mut c = Jet::constant(c_array[row], k);
            let mut d = Jet::constant(d_array[row], k);
            for a in 0..k {
                c.g[a] = d_array[row] * eta.g[a];
                d.g[a] = e_array[row] * eta.g[a];
                for b in 0..k {
                    c.h[[a, b]] = d_array[row] * eta.h[[a, b]] + e_array[row] * eta.g[a] * eta.g[b];
                    d.h[[a, b]] = e_array[row] * eta.h[[a, b]] + f_array[row] * eta.g[a] * eta.g[b];
                }
            }
            cjet.push(c);
            djet.push(d);
        }

        let mut total = Jet::constant(0.0, k);
        for row in 0..n {
            total = total.add(&djet[row].mul(&hdiag[row].square()).scale(-0.125));
        }
        // `¹⁄₁₂ Σ_ij c_i c_j K_ij³` in second-order ρ-jets: through the design
        // tensor when that route was chosen and the ledger admits it, else by row
        // blocks. Only `total.h` is returned, so either route supplies the
        // ρ-Hessian block alone, less its `¼ ⟨K_ab, W⟩` term.
        let c_v = Array1::from_shape_fn(n, |row| cjet[row].v);
        let c_g = Array2::from_shape_fn((n, k), |(row, a)| cjet[row].g[a]);
        let c_h = ndarray::Array3::from_shape_fn((n, k, k), |(row, a, b)| cjet[row].h[[a, b]]);
        let tensor_pairs = match route {
            TkRowPairRoute::RowPairs => None,
            TkRowPairRoute::Tensor => {
                Self::tk_rho_hessian_pair_tensor(x_dense, &xk0, &xka, &c_v, &c_g, &c_h)?
            }
        };
        let (pair_w, used_route) = match tensor_pairs {
            Some((pair_hessian, w)) => {
                total.h += &pair_hessian;
                (w, TkRowPairRoute::Tensor)
            }
            None => {
                let (pair_hessian, w) =
                    Self::tk_rho_hessian_pair_blocks(x_dense, &xk0, &xka, &c_v, &c_g, &c_h)?;
                total.h += &pair_hessian;
                (w, TkRowPairRoute::RowPairs)
            }
        };
        // `⅛ qᵀ K q` for the jet vector `q = Xᵀ(c ∘ h)` and the jet matrix
        // `(K, K_a, K_ab)`. With `q = (q_v, q_g, q_h)`, `u = K q_v` and
        // `V[:, b] = K_b q_v`, the ρ-Hessian part of the product is
        //
        //   Σ_a q_h[a]·2u_a + q_vᵀ K_ab q_v + 2(q_gᵀV + Vᵀq_g) + 2 q_gᵀ K q_g,
        //
        // so it is a handful of GEMMs and `k²` quadratic forms rather than `p²`
        // jet products. `q_vᵀ K_ab q_v` joins `Π` below.
        let mut wh_v = Array1::<f64>::zeros(n);
        let mut wh_g = Array2::<f64>::zeros((n, k));
        let mut wh_h = Array2::<f64>::zeros((n, k * k));
        for row in 0..n {
            let wh = cjet[row].mul(&hdiag[row]);
            wh_v[row] = wh.v;
            wh_g.row_mut(row).assign(&wh.g);
            wh_h.row_mut(row).assign(
                &wh.h
                    .into_shape_with_order(k * k)
                    .expect("a standard-layout k×k jet Hessian flattens"),
            );
        }
        let q_v = x_dense.t().dot(&wh_v);
        let q_g = fast_atb(x_dense, &wh_g);
        let u = k_mat.dot(&q_v);
        let xu = x_dense.dot(&u);
        let v_mat = Array2::from_shape_fn((p, k), |(row, b)| k_i[b].row(row).dot(&q_v));
        let qh_u = wh_h
            .t()
            .dot(&xu)
            .into_shape_with_order((k, k))
            .expect("a length-k² vector reshapes to k×k");
        let qg_v = fast_atb(&q_g, &v_mat);
        let qg_k_qg = fast_atb(&q_g, &fast_ab(&k_mat, &q_g));
        let quadratic = &qh_u * 2.0 + &(&qg_v * 2.0) + &(&qg_v.t() * 2.0) + &(&qg_k_qg * 2.0);
        total.h += &(&quadratic * 0.125);

        // Every term above that reads `K_ab` is linear in it: the diagonal jet
        // `h_i = x_iᵀ(K, K_a, K_ab)x_i` reaches `-⅛ Σ d h²` and `⅛ qᵀKq` only
        // through `x_iᵀK_ab x_i` (its jet part is left zero above), the
        // quadratic reads `q_vᵀK_ab q_v`, and the row pairs read `⟨K_ab, W⟩`.
        // So the whole `K_ab` part is `⟨K_ab, Π⟩` with
        //
        //   Π = Xᵀ diag(ω) X + ⅛ q_v q_vᵀ + ¼ sym(W),
        //   ω = -¼ d ∘ h + ¼ c ∘ (X u).
        //
        // With `Ω = K Π K` and `J_a = M_a Ω`, cyclicity of the trace gives
        //
        //   ⟨K_ab, Π⟩ = tr(Ḣ₀,a J_b) + tr(Ḣ₀,b J_a) - tr(Ḧ₀,ab Ω),
        //
        // and `Ḧ₀,ab` traces against `Ω` through the row leverage above, so no
        // p×p second derivative of `H₀` or `K` is ever formed. The refinement's
        // curvature is `H₀`'s alone (#3507), so the Jeffreys part enters here
        // only through `K`; `D²H_φ` reaches the criterion through the
        // determinant part's `tr(M_φ Ḧ_φ,ij)` above and nowhere else.
        let omega_weights = Array1::from_shape_fn(n, |row| {
            0.25 * (c_array[row] * xu[row] - d_array[row] * hdiag_v[row])
        });
        let mut pi = Self::tk_xt_diag_x(x_dense, &omega_weights);
        for a in 0..p {
            for b in 0..p {
                pi[[a, b]] += 0.125 * (q_v[a] * q_v[b] + pair_w[[a, b]] + pair_w[[b, a]]);
            }
        }
        let mut omega = fast_ab(&fast_ab(&k_mat, &pi), &k_mat);
        gam_linalg::matrix::symmetrize_in_place(&mut omega);
        // `tr(Ḣ₀,a J_b)` is the Frobenius product of the symmetric `Ḣ₀,a` with
        // `J_b`, so the `k×k` block is one Gram of the flattened blocks.
        let flatten = |mats: Vec<Array2<f64>>| -> Array2<f64> {
            let mut out = Array2::<f64>::zeros((p * p, k));
            for (a, mat) in mats.into_iter().enumerate() {
                out.column_mut(a).assign(
                    &mat.as_standard_layout()
                        .into_owned()
                        .into_shape_with_order(p * p)
                        .expect("a standard-layout p×p block flattens"),
                );
            }
            out
        };
        let flat_h = flatten(h0_i.clone());
        let flat_j = flatten(m_p.iter().map(|(m, _)| fast_ab(m, &omega)).collect());
        let hj = fast_atb(&flat_h, &flat_j);
        let h0_second_omega = h0_second_trace(&omega);
        for a in 0..k {
            for b in 0..k {
                total.h[[a, b]] += hj[[a, b]] + hj[[b, a]] - h0_second_omega[[a, b]];
            }
        }
        let hessian = det_hessian - &total.h;
        if hessian.iter().any(|v| !v.is_finite()) {
            crate::bail_invalid_estim!(
                "Tierney-Kadane analytic Hessian produced a non-finite entry"
            );
        }
        Ok((hessian, used_route))
    }

    /// The Firth Laplace correction atom.
    ///
    /// The inner Firth solve maximizes the Jeffreys-penalized log posterior, so
    /// the outer criterion approximates `−log ∫ exp(−F(β)) dβ` with
    ///
    /// ```text
    ///   F(β) = F₀(β) − Φ(β),   F₀ = −ℓ(β) + ½ Σ_k (β − μ_k)ᵀA_k(β − μ_k),
    ///   Φ(β) = ½ log|Xᵀ W(β) X|  (on the identifiable subspace),
    ///   H₀ = ∇²F₀ = XᵀWX + S,   H_φ = ∇²Φ,   H_F = ∇²F = H₀ − H_φ.
    /// ```
    ///
    /// The main objective carries `F(β̂) + ½ log|H_F| − ½ log|S|₊`. Using
    /// `½ log|H_F|` as the Laplace curvature is where that criterion departs
    /// from a consistent approximation: `H₀ = O(n)` while `H_φ = O(1)`, and
    /// `H_F` is exactly singular where the Firth mode bifurcates (the
    /// separated-data pitchfork, #3507), so `½ log|H_F| → −∞` there and the
    /// criterion is unbounded below. Expanding the curvature term to the same
    /// order as the Tierney–Kadane refinement,
    ///
    /// ```text
    ///   ½ log|H_F| = ½ log|H₀| + ½ log|I − H₀⁻¹H_φ|
    ///              = ½ log|H₀| − ½ tr(H₀⁻¹H_φ) + O(n⁻²),
    /// ```
    ///
    /// and the refinement's third and fourth derivatives are those of `F₀`
    /// (the `c`, `d` arrays; `Φ`'s are `O(1)` against `O(n)`), contracted
    /// through `H₀⁻¹`. The refinement value
    /// `TK = −⅛ Σ d_i h_i² + ¹⁄₁₂ Σ c_i c_j K_ij³ + ⅛ qᵀH₀⁻¹q` is the
    /// log-ratio `log(∫e^{−F} / Laplace)`, so it lowers the cost. The criterion
    /// is therefore
    ///
    /// ```text
    ///   V = F(β̂) + ½ log|H₀| − ½ tr(H₀⁻¹H_φ) − TK(H₀) − ½ log|S|₊,
    /// ```
    ///
    /// finite wherever `H₀` is positive definite, and the atom returned here
    /// is its difference from the main objective,
    ///
    /// ```text
    ///   C = ½ log|H₀| − ½ log|H_F| − ½ tr(H₀⁻¹H_φ) − TK(H₀),
    /// ```
    ///
    /// with its gradient over the ρ and external coordinates and its exact
    /// ρ-Hessian block. Both determinants are full-rank here: `H_F` and `H₀`
    /// arrive as certified positive-definite factors.
    pub(crate) fn tierney_kadane_analytic_core(
        x_dense: &Array2<f64>,
        c_array: &Array1<f64>,
        d_array: &Array1<f64>,
        e_array: &Array1<f64>,
        f_array: &Array1<f64>,
        tk_penalties: &[gam_terms::construction::CanonicalPenalty],
        lambdas: &[f64],
        ext_coords: &[super::reml_outer_engine::HyperCoord],
        beta: &Array1<f64>,
        firth_op: &super::FirthDenseOperator,
        hphi: &Array2<f64>,
        h_f: &TkSpdFactor,
        h_0: &TkSpdFactor,
        compute_gradient: bool,
        compute_hessian: bool,
    ) -> Result<super::atoms::TierneyKadaneAtom, EstimationError> {
        let n = x_dense.nrows();
        let p = x_dense.ncols();
        let k = tk_penalties.len();
        if hphi.dim() != (p, p) {
            crate::bail_invalid_estim!(
                "Tierney-Kadane Jeffreys curvature is {}x{}, expected {p}x{p}",
                hphi.nrows(),
                hphi.ncols()
            );
        }

        let g_0 = h_0.inverse();
        let sigma = g_0.dot(hphi);
        let trace_sigma: f64 = sigma.diag().sum();
        let det_value = 0.5 * (h_0.log_det() - h_f.log_det()) - 0.5 * trace_sigma;

        let z = h_0.solve_mat(&x_dense.t().to_owned());
        let h0_solve = |rhs: &Array1<f64>| -> Result<Array1<f64>, EstimationError> {
            Ok(h_0.solve_vec(rhs))
        };
        let shared = Self::tk_shared_intermediates(
            x_dense,
            &z,
            c_array,
            "Tierney-Kadane correction",
            &h0_solve,
        )?;
        let mut gram = Array2::<f64>::zeros((TK_BLOCK_SIZE, TK_BLOCK_SIZE));
        let tk_value = Self::tk_scalar_from_shared(x_dense, &z, d_array, &shared, &mut gram)?;
        let value = det_value - tk_value;
        if !value.is_finite() {
            crate::bail_invalid_estim!(
                "Firth Laplace correction produced a non-finite value: determinant part \
                 {det_value}, Tierney-Kadane part {tk_value}"
            );
        }
        if !compute_gradient {
            return Ok(super::atoms::TierneyKadaneAtom::from_terms(
                TkCorrectionTerms {
                    value,
                    gradient: None,
                    hessian: None,
                },
            ));
        }

        // Mode responses on the Firth surface: β_ρk = −H_F⁻¹A_k(β̂ − μ_k), and
        // for an external coordinate β_τ = −H_F⁻¹g_τ. `x_vks` holds `−Xβ_θ`.
        let mut x_vks: Vec<Array1<f64>> = Vec::with_capacity(k + ext_coords.len());
        for idx in 0..k {
            let rhs = Self::tk_penalty_mode_rhs(&tk_penalties[idx], lambdas[idx], beta, p);
            let v_k = h_f.solve_vec(&rhs);
            x_vks.push(gam_linalg::faer_ndarray::fast_av(x_dense, &v_k));
        }
        // An external coordinate's drift is the fixed-β partial of `H_F`, which
        // carries `−H_φ,τ|β` whenever its design moves. `H₀`'s drift adds it
        // back, and the Jeffreys drift is kept for the determinant part.
        let eye = Array2::<f64>::eye(p);
        let mut ext_drifts = Vec::with_capacity(ext_coords.len());
        let mut ext_hphi_tau: Vec<Option<Array2<f64>>> = Vec::with_capacity(ext_coords.len());
        let mut ext_eta_fixed = Vec::with_capacity(ext_coords.len());
        let mut ext_x_fixed = Vec::with_capacity(ext_coords.len());
        for coord in ext_coords {
            let mut drift = coord.drift.materialize();
            if drift.ncols() != p || drift.nrows() != p {
                crate::bail_invalid_estim!(
                    "Tierney-Kadane ext drift shape mismatch: expected {p}x{p}, got {}x{}",
                    drift.nrows(),
                    drift.ncols()
                );
            }
            if coord.g.len() != p {
                crate::bail_invalid_estim!(
                    "Tierney-Kadane ext mode RHS length mismatch: expected {p}, got {}",
                    coord.g.len()
                );
            }
            let beta_theta = h_f.solve_vec(&coord.g);
            x_vks.push(gam_linalg::faer_ndarray::fast_av(x_dense, &beta_theta));
            let hphi_tau = match coord.tk_x_fixed.as_ref() {
                Some(x_tau) if x_tau.iter().any(|value| *value != 0.0) => {
                    if x_tau.dim() != (n, p) {
                        crate::bail_invalid_estim!(
                            "Tierney-Kadane ext fixed design shape mismatch: expected {n}x{p}, got {}x{}",
                            x_tau.nrows(),
                            x_tau.ncols()
                        );
                    }
                    let Some(kernel) = Self::firth_exact_tau_kernel(firth_op, x_tau, beta, true)
                        .tau_kernel
                    else {
                        crate::bail_invalid_estim!(
                            "Tierney-Kadane ext coordinate's Jeffreys design-drift kernel is missing"
                        );
                    };
                    let hphi_tau =
                        Self::firth_hphi_tau_partial_apply(firth_op, x_tau, &kernel, &eye);
                    drift += &hphi_tau;
                    Some(hphi_tau)
                }
                _ => None,
            };
            ext_drifts.push(drift);
            ext_hphi_tau.push(hphi_tau);
            ext_eta_fixed.push(coord.tk_eta_fixed.clone());
            ext_x_fixed.push(coord.tk_x_fixed.clone());
        }

        let tk_gradient = Self::tk_gradient_from_shared(
            x_dense,
            &z,
            c_array,
            d_array,
            e_array,
            tk_penalties,
            lambdas,
            &ext_drifts,
            &ext_eta_fixed,
            &ext_x_fixed,
            &x_vks,
            &shared,
            &mut gram,
        )?;

        // Determinant part: Ḋ = tr(M_H Ḣ₀) + tr(M_φ Ḣ_φ) with
        //   M_H = ½ (G₀ − G_F + G₀H_φG₀),   M_φ = ½ (G_F − G₀),
        //   Ḣ₀ = (A_k | ∂H₀/∂τ|β) + Xᵀdiag(c ⊙ η̇)X,   η̇ = −x_vk,
        //   Ḣ_φ = (0 | H_φ,τ|β) + DH_φ[β̇].
        let g_f = h_f.inverse();
        let m_h = 0.5 * (&g_0 - &g_f + &sigma.dot(&g_0));
        let m_phi = 0.5 * (&g_f - &g_0);
        // `tr(M_φ DH_φ[β̇])` for every coordinate shares one contraction of the
        // symmetric `M_φ`, so each entry costs one Firth direction instead of a
        // materialized `DH_φ[β̇]`.
        let m_phi_trace_kernel = firth_op.hphi_direction_trace_kernel(&m_phi)?;
        let x_mh = gam_linalg::faer_ndarray::fast_ab(x_dense, &m_h);
        let mut lev_mh = Array1::<f64>::zeros(n);
        ndarray::Zip::from(&mut lev_mh)
            .and(x_mh.rows())
            .and(x_dense.rows())
            .par_for_each(|o, xm_row, x_row| *o = xm_row.dot(&x_row));
        let total_k = k + ext_coords.len();
        let det_gradient_entry = |idx: usize| -> f64 {
            let eta_dot = x_vks[idx].mapv(|value| -value);
            let curvature_trace: f64 = c_array
                .iter()
                .zip(eta_dot.iter())
                .zip(lev_mh.iter())
                .map(|((&c, &eta), &lev)| c * eta * lev)
                .sum();
            let drift_trace = if idx < k {
                let cp = &tk_penalties[idx];
                let r = &cp.col_range;
                let block = m_h.slice(s![r.start..r.end, r.start..r.end]);
                let rk_m = cp.root.dot(&block);
                lambdas[idx]
                    * (0..cp.rank())
                        .map(|row| rk_m.row(row).dot(&cp.root.row(row)))
                        .sum::<f64>()
            } else {
                tk_trace_product(&m_h, &ext_drifts[idx - k])
            };
            let mut phi_trace = firth_op
                .hphi_direction_trace(&m_phi_trace_kernel, &firth_op.direction_from_deta(eta_dot));
            if idx >= k
                && let Some(hphi_tau) = ext_hphi_tau[idx - k].as_ref()
            {
                phi_trace += tk_trace_product(&m_phi, hphi_tau);
            }
            drift_trace + curvature_trace + phi_trace
        };
        let det_gradient: Vec<f64> = if total_k > 1 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            (0..total_k)
                .into_par_iter()
                .map(|idx| gam_problem::with_nested_parallel(|| det_gradient_entry(idx)))
                .collect()
        } else {
            (0..total_k).map(det_gradient_entry).collect()
        };
        let gradient = Array1::from(det_gradient) - &tk_gradient;
        if gradient.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_estim!(
                "Firth Laplace correction produced a non-finite gradient entry"
            );
        }
        let hessian = if compute_hessian {
            Some(Self::tk_hessian_rho_canonical_logit(
                x_dense,
                c_array,
                d_array,
                e_array,
                f_array,
                tk_penalties,
                lambdas,
                beta,
                firth_op,
                hphi,
                h_f,
                h_0,
            )?)
        } else {
            None
        };
        Ok(super::atoms::TierneyKadaneAtom::from_terms(
            TkCorrectionTerms {
                value,
                gradient: Some(gradient),
                hessian,
            },
        ))
    }

    /// The Firth Laplace correction atom at the current inner mode: the
    /// difference between the consistent Firth Laplace criterion and the main
    /// objective's `½ log|H_F|` (see [`Self::tierney_kadane_analytic_core`]).
    pub(crate) fn tierney_kadane_terms(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
        ext_coords: &[super::reml_outer_engine::HyperCoord],
    ) -> Result<super::atoms::TierneyKadaneAtom, EstimationError> {
        if reml_is_gaussian_identity(&self.config.likelihood) {
            return Ok(super::atoms::TierneyKadaneAtom::from_terms(
                TkCorrectionTerms {
                    value: 0.0,
                    gradient: None,
                    hessian: None,
                },
            ));
        }
        if reml_robust_jeffreys_link(&self.config).is_none() {
            return Ok(super::atoms::TierneyKadaneAtom::from_terms(
                TkCorrectionTerms {
                    value: 0.0,
                    gradient: None,
                    hessian: None,
                },
            ));
        }
        let compute_gradient = compute_gradient_for_tk(mode);
        let zero_correction = || {
            super::atoms::TierneyKadaneAtom::from_terms(TkCorrectionTerms {
                value: 0.0,
                gradient: if compute_gradient {
                    Some(Array1::zeros(rho.len() + ext_coords.len()))
                } else {
                    None
                },
                hessian: if mode == super::reml_outer_engine::EvalMode::ValueGradientHessian {
                    Some(Array2::zeros((
                        rho.len() + ext_coords.len(),
                        rho.len() + ext_coords.len(),
                    )))
                } else {
                    None
                },
            })
        };

        // The refinement is part of the Firth objective at every problem scale,
        // like the Jeffreys operator it refines (#2900). Its row-pair sums run by
        // blocked row pairs or through the design tensor, whichever predicted work
        // is smaller (`TkRowPairRoute`), so neither the value, the gradient nor the
        // ρ-Hessian changes at a size window.
        let pirls_result = bundle.pirls_result.as_ref();
        let (c_array, d_array, e_array) = self.hessian_cde_arrays(pirls_result)?;
        // `f = d⁴W_obs/dη⁴` enters only the analytic outer Hessian; value and
        // gradient use c/d/e alone.
        let f_array = if mode == super::reml_outer_engine::EvalMode::ValueGradientHessian {
            self.hessian_f_array(pirls_result)?
        } else {
            Array1::zeros(e_array.len())
        };
        if let Some(idx) = c_array.iter().position(|v| !v.is_finite()) {
            crate::bail_invalid_estim!(
                "Tierney-Kadane correction received non-finite c derivative at row {idx}: {}",
                c_array[idx]
            );
        }
        if let Some(idx) = d_array.iter().position(|v| !v.is_finite()) {
            crate::bail_invalid_estim!(
                "Tierney-Kadane correction received non-finite d derivative at row {idx}: {}",
                d_array[idx]
            );
        }
        if c_array.is_empty() || d_array.is_empty() {
            return Ok(zero_correction());
        }

        // Firth fits run the dense inner solver (`inner_strategy` routes every
        // Jeffreys-penalized fit there), so a sparse-exact bundle never reaches
        // this correction; a bundle that did would carry no `H_φ` split and is
        // refused rather than corrected against the wrong curvature.
        if bundle.sparse_exact.is_some() {
            crate::bail_invalid_estim!(
                "the Firth Laplace correction requires the dense Firth Hessian; \
                 a sparse-exact bundle reached it"
            );
        }

        let free_basis_opt = self.criterion_free_basis(pirls_result);
        let use_original_basis = matches!(
            pirls_result.coordinate_frame,
            pirls::PirlsCoordinateFrame::TransformedQs
        ) && free_basis_opt.is_none();
        // `firth_bias_reduction == true` here: the early return above bails
        // out otherwise, so h_total is the only TK-relevant operator.
        let h_tk_source = bundle.h_total.as_ref();
        let h_tk_eval = if use_original_basis {
            self.bundle_matrix_in_original_basis(pirls_result, h_tk_source)
        } else if let Some(z) = free_basis_opt.as_ref() {
            Self::projectwith_basis(h_tk_source, z)
        } else {
            h_tk_source.clone()
        };
        let x_eff_dense = if use_original_basis {
            self.x()
                .try_to_dense_arc("Tierney-Kadane correction requires dense original design access")
                .map_err(EstimationError::InvalidInput)?
                .as_ref()
                .clone()
        } else if let Some(z) = free_basis_opt.as_ref() {
            pirls_result.x_transformed.to_dense().dot(z)
        } else {
            pirls_result.x_transformed.to_dense()
        };

        let p_eff = x_eff_dense.ncols();
        // These penalties are consumed below as `A_k β̂ = λ_k S_k β̂` and
        // `tr(λ_k S_k P)` — both of them `∂H/∂ρ_k` objects. `H` contains the
        // split-projected `S̃(λ) = E(λ)ᵀE(λ)`, so the penalty spelled here has
        // to be `λ_k Π S_k Π` for exactly the reason it does in the outer
        // ρ-gradient (#2454): the difference between the two is β̂'s energy in
        // the directions the λ-invariant split declares null, multiplied by
        // `λ_k` — an additive `c·λ` that is invisible at `‖ρ‖ ≤ 1` and grows
        // without bound above it.
        //
        // `project_canonical` returns the penalty untouched when the projection
        // is below the roots' own representation noise, which is the ordinary
        // case, so the #1575 batched hot path pays only a comparison. The
        // sparse-native original-basis arm reads the bundle's cached applied
        // set (`Π` is λ-invariant, so it is built once per bundle); the
        // transformed arms read the engine's `applied_penalties`, and the
        // active-set arm composes the two projections in the order
        // `Zᵀ (Π S_k Π) Z`.
        let tk_penalties: Vec<gam_terms::construction::CanonicalPenalty> = if use_original_basis {
            bundle
                .applied_canonical_penalties(&self.canonical_penalties)?
                .as_ref()
                .clone()
        } else {
            let transformed = pirls_result
                .reparam_result
                .applied_penalties()
                .map_err(|error| {
                    EstimationError::LayoutError(format!(
                        "projecting the Tierney-Kadane penalty blocks onto the \
                         reparameterization's penalized subspace failed: {error}"
                    ))
                })?;
            match free_basis_opt.as_ref() {
                Some(z) => transformed
                    .iter()
                    .map(|cp| {
                        gam_terms::construction::CanonicalPenalty::from_dense_root(
                            cp.full_width_root().dot(z),
                            p_eff,
                        )
                    })
                    .collect(),
                None => transformed,
            }
        };
        let lambdas = gam_problem::checked_exp_log_strengths(rho.iter().copied())?;
        let beta = if use_original_basis {
            self.sparse_exact_beta_original(pirls_result)
        } else if let Some(z) = free_basis_opt.as_ref() {
            z.t().dot(pirls_result.beta_transformed.as_ref())
        } else {
            pirls_result.beta_transformed.as_ref().clone()
        };
        // The early return above guarantees a Jeffreys link here.
        let firth_op = Self::build_firth_dense_operator_for_link(
            &self.runtime_inverse_link(),
            &x_eff_dense,
            &pirls_result.final_eta.to_owned(),
            self.weights,
        )?;
        // `h_total` is the Firth Hessian `H_F = H₀ − H_φ`; the plain penalized
        // information `H₀` is recovered by adding the Jeffreys curvature back.
        let hphi = firth_op.hphi_at_mode()?;
        let h_f = TkSpdFactor::new(&h_tk_eval, "the Firth Hessian H_F")?;
        let mut h0_dense = &h_tk_eval + &hphi;
        gam_linalg::matrix::symmetrize_in_place(&mut h0_dense);
        let h_0 = TkSpdFactor::new(&h0_dense, "the penalized information H_0")?;

        Self::tierney_kadane_analytic_core(
            &x_eff_dense,
            &c_array,
            &d_array,
            &e_array,
            &f_array,
            &tk_penalties,
            &lambdas,
            ext_coords,
            &beta,
            &firth_op,
            &hphi,
            &h_f,
            &h_0,
            compute_gradient,
            mode == super::reml_outer_engine::EvalMode::ValueGradientHessian,
        )
    }

    pub(crate) fn validate_tk_ext_coords(
        &self,
        mode: super::reml_outer_engine::EvalMode,
        ext_coords: &[super::reml_outer_engine::HyperCoord],
    ) -> Result<(), EstimationError> {
        if reml_is_gaussian_identity(&self.config.likelihood)
            || reml_robust_jeffreys_link(&self.config).is_none()
            || !compute_gradient_for_tk(mode)
        {
            return Ok(());
        }
        for (idx, coord) in ext_coords.iter().enumerate() {
            if coord.tk_eta_fixed.is_none() || coord.tk_x_fixed.is_none() {
                crate::bail_invalid_estim!(
                    "Tierney-Kadane external gradient coordinate {idx} is missing analytic fixed-beta design/eta derivative carriers"
                );
            }
        }
        Ok(())
    }

    pub(crate) fn apply_theta_correction_atom_to_result<A>(
        &self,
        mut result: super::reml_outer_engine::RemlLamlResult,
        correction: &A,
    ) -> Result<super::reml_outer_engine::RemlLamlResult, EstimationError>
    where
        A: super::atoms::ThetaCorrectionProjection + ?Sized,
    {
        let correction_cost = correction.cost();
        result.cost += correction_cost;
        result.criterion_components.fixed_beta += correction_cost;
        if let Some(correction_hess) = correction.hessian() {
            crate::objective_base::add_rho_block_dense_to_hessian(
                &mut result.hessian,
                correction_hess,
            )
            .map_err(EstimationError::InvalidInput)?;
        }
        if let (Some(ref mut grad), Some(correction_grad)) =
            (result.gradient.as_mut(), correction.gradient())
        {
            if correction_grad.len() == grad.len() {
                **grad += correction_grad;
            } else {
                // The unified evaluator returns one gradient entry per
                // (ρ, ext_coord) coordinate; theta-only correction atoms must
                // emit exactly the same coordinate layout. An arity mismatch
                // means the correction and evaluator were assembled against
                // different coordinate sets, which would yield a structurally
                // inconsistent total gradient and is therefore rejected
                // outright instead of silently zero-padding or truncating.
                crate::bail_invalid_estim!(
                    "{} gradient coordinate count mismatch: evaluator produced {} entries, correction atom produced {}; this indicates the correction term and the unified evaluator were assembled against different coordinate sets",
                    correction.name(),
                    grad.len(),
                    correction_grad.len()
                );
            }
        }
        Ok(result)
    }

    /// Build the inverse link from the runtime link state, mirroring the
    /// dispatch in `hessian_cde_arrays`. Used by the #784 block-local sampled
    /// marginalization to evaluate μ at displaced η.
    pub(crate) fn runtime_inverse_link(&self) -> InverseLink {
        let link_function = self.config.link_function();
        if let Some(state) = self.runtime_mixture_link_state.clone() {
            InverseLink::Mixture(state)
        } else if let Some(state) = self.runtime_sas_link_state {
            if matches!(link_function, LinkFunction::BetaLogistic) {
                InverseLink::BetaLogistic(state)
            } else {
                InverseLink::Sas(state)
            }
        } else {
            self.config.link_kind.clone()
        }
    }


    pub(super) fn should_compute_hot_diagnostics(&self, eval_idx: u64) -> bool {
        // Keep expensive diagnostics out of the hot path unless they can
        // be surfaced. This has zero effect on optimization math.
        // Emit on the first eval and then once every this-many evals so a long
        // outer optimization leaves a periodic trace without flooding the log.
        const HOT_DIAGNOSTIC_EVAL_INTERVAL: u64 = 200;
        log::log_enabled!(log::Level::Debug)
            && (eval_idx == 1 || eval_idx.is_multiple_of(HOT_DIAGNOSTIC_EVAL_INTERVAL))
    }

    pub(crate) fn invalidate_link_dependent_state(&self) {
        self.cache_manager.clear_eval_and_factor_caches();
        self.cache_manager
            .pirls_cache
            .write()
            .expect("PIRLS result cache lock poisoned")
            .clear();
        // Under a link change the previous link's working-weight
        // curvature differs from the new link's, so the previous
        // solve's β / H_pen / Cholesky factor / damping / iter-count
        // / IFT residual / tangent-line history are all calibrated to
        // the wrong geometry. Wipe in lockstep — see
        // `clear_warm_start_predictor_state` and
        // `clear_warm_start_adaptive_signals` for the per-slot
        // staleness arguments.
        self.clear_warm_start_predictor_state();
        self.clear_warm_start_adaptive_signals();
    }

    /// Wipe every RwLock-guarded slot used by the warm-start
    /// predictors (tangent-line and IFT). Called on link change, on
    /// surface reset, on outer-seed restart, on failed PIRLS solve,
    /// and any other event where the cached `(β, ρ, H_pen, qs,
    /// factor)` is no longer calibrated to the geometry the next
    /// solve will see.
    ///
    /// Single source of truth: any new warm-start RwLock added to
    /// `RemlObjectiveState` MUST be wiped here, otherwise the
    /// warm-start machinery can leak stale state across the
    /// invalidation boundary and produce β-drift regressions
    /// (caught by `tests/warm_start_quality_regression.rs`).
    pub(crate) fn clear_warm_start_predictor_state(&self) {
        self.warm_start_beta
            .write()
            .expect("warm-start beta lock poisoned")
            .take();
        self.warm_start_rho
            .write()
            .expect("warm-start rho lock poisoned")
            .take();
        self.prev_warm_start_beta
            .write()
            .expect("previous warm-start beta lock poisoned")
            .take();
        self.prev_warm_start_rho
            .write()
            .expect("previous warm-start rho lock poisoned")
            .take();
        self.ift_warm_start_cache
            .write()
            .expect("IFT warm-start cache lock poisoned")
            .take();
        self.ift_cached_factor
            .write()
            .expect("IFT cached factor lock poisoned")
            .take();
        self.clear_ift_mode_response_cache();
    }

    pub(crate) fn pending_joint_ift_theta(&self) -> Option<Array1<f64>> {
        latest_outer_theta_for_ift()
    }

    pub(crate) fn clear_joint_ift_mode_response_cache(&self) {
        *self
            .ift_joint_mode_response_slot
            .lock()
            .expect("IFT joint mode-response slot mutex poisoned") = None;
    }

    pub(crate) fn clear_ift_mode_response_cache(&self) {
        *self
            .ift_mode_response_slot
            .lock()
            .expect("IFT mode-response slot mutex poisoned") = None;
    }

    pub(crate) fn mode_response_cols_for_warm_start(
        &self,
        bundle: &EvalShared,
        cols: &Array2<f64>,
    ) -> Option<Array2<f64>> {
        if cols.ncols() == 0 || cols.nrows() != self.p {
            return None;
        }
        if bundle.backend_kind() == GeometryBackendKind::SparseExactSpd {
            return Some(cols.clone());
        }
        match bundle.pirls_result.coordinate_frame {
            pirls::PirlsCoordinateFrame::OriginalSparseNative => Some(cols.clone()),
            pirls::PirlsCoordinateFrame::TransformedQs
                if !self.criterion_leaves_the_original_basis(bundle.pirls_result.as_ref()) =>
            {
                // `build_auto_assembly` routes this case through
                // `build_dense_original_assembly`, so evaluator columns are
                // already in the same original basis as the warm-start β.
                Some(cols.clone())
            }
            _ => None,
        }
    }

    pub(crate) fn store_ift_mode_response_cache_from_result(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        result: &super::reml_outer_engine::RemlLamlResult,
    ) {
        let rho_cols = result
            .rho_mode_response_cols
            .as_ref()
            .and_then(|cols| self.mode_response_cols_for_warm_start(bundle, cols));
        let ext_cols = result
            .ext_mode_response_cols
            .as_ref()
            .and_then(|cols| self.mode_response_cols_for_warm_start(bundle, cols));
        if rho_cols.is_none() && ext_cols.is_none() {
            if result.gradient.is_none() {
                return;
            }
            self.clear_ift_mode_response_cache();
            self.clear_joint_ift_mode_response_cache();
            return;
        }
        let rho_col_count = rho_cols.as_ref().map_or(0, Array2::ncols);
        let ext_col_count = ext_cols.as_ref().map_or(0, Array2::ncols);
        *self
            .ift_mode_response_slot
            .lock()
            .expect("IFT mode-response slot mutex poisoned") = Some(IftModeResponseRuntimeCache {
            rho: rho.clone(),
            rho_mode_response_cols: rho_cols.clone(),
            ext_mode_response_cols: ext_cols.clone(),
        });
        log::trace!(
            "[IFT-CACHE] outcome=mode_response_store rho_cols={} ext_cols={} p={}",
            rho_col_count,
            ext_col_count,
            self.p,
        );

        let Some(theta) = self.pending_joint_ift_theta() else {
            self.clear_joint_ift_mode_response_cache();
            return;
        };
        if theta.len() <= rho.len() || theta.len() != rho.len() + ext_col_count {
            self.clear_joint_ift_mode_response_cache();
            return;
        }
        let Some(rho_cols_ref) = rho_cols.as_ref() else {
            self.clear_joint_ift_mode_response_cache();
            return;
        };
        let Some(ext_cols_ref) = ext_cols.as_ref() else {
            self.clear_joint_ift_mode_response_cache();
            return;
        };
        if rho_cols_ref.nrows() != self.p
            || rho_cols_ref.ncols() != rho.len()
            || ext_cols_ref.nrows() != self.p
            || ext_cols_ref.ncols() != ext_col_count
        {
            self.clear_joint_ift_mode_response_cache();
            return;
        }
        let active_constraints =
            self.criterion_leaves_the_original_basis(bundle.pirls_result.as_ref());
        if active_constraints {
            self.clear_joint_ift_mode_response_cache();
            log::debug!(
                "[IFT-REJECTED] reason=active_constraints joint_dim={}",
                theta.len()
            );
            return;
        }
        let beta_original = match bundle.pirls_result.coordinate_frame {
            pirls::PirlsCoordinateFrame::OriginalSparseNative => {
                bundle.pirls_result.beta_transformed.as_ref().clone()
            }
            pirls::PirlsCoordinateFrame::TransformedQs => bundle
                .pirls_result
                .reparam_result
                .qs
                .dot(bundle.pirls_result.beta_transformed.as_ref()),
        };
        if beta_original.len() != self.p || beta_original.iter().any(|v| !v.is_finite()) {
            self.clear_joint_ift_mode_response_cache();
            return;
        }
        let mut mode_response_cols = Array2::<f64>::zeros((self.p, theta.len()));
        mode_response_cols
            .slice_mut(s![.., ..rho.len()])
            .assign(rho_cols_ref);
        mode_response_cols
            .slice_mut(s![.., rho.len()..])
            .assign(ext_cols_ref);
        if mode_response_cols.iter().any(|v| !v.is_finite()) {
            self.clear_joint_ift_mode_response_cache();
            return;
        }
        *self
            .ift_joint_mode_response_slot
            .lock()
            .expect("IFT joint mode-response slot mutex poisoned") =
            Some(IftJointModeResponseRuntimeCache {
                theta,
                rho_dim: rho.len(),
                beta_original,
                mode_response_cols,
                active_constraints,
            });
        log::trace!(
            "[IFT-CACHE] outcome=joint_mode_response_store rho_cols={} ext_cols={} p={}",
            rho_col_count,
            ext_col_count,
            self.p,
        );
    }

    pub(crate) fn cached_ift_rho_mode_response_cols(
        &self,
        cache: &super::IftWarmStartCache,
    ) -> Option<Array2<f64>> {
        let guard = self
            .ift_mode_response_slot
            .lock()
            .expect("IFT mode-response slot mutex poisoned");
        let cached = guard.as_ref()?;
        if cached.rho.len() != cache.rho.len()
            || cached
                .rho
                .iter()
                .zip(cache.rho.iter())
                .any(|(&a, &b)| a.to_bits() != b.to_bits())
        {
            return None;
        }
        if cached
            .ext_mode_response_cols
            .as_ref()
            .is_some_and(|cols| cols.nrows() != self.p)
        {
            return None;
        }
        let cols = cached.rho_mode_response_cols.as_ref()?;
        if cols.nrows() != self.p || cols.ncols() != cache.rho.len() {
            return None;
        }
        Some(cols.clone())
    }

    pub(crate) fn predict_warm_start_beta_joint_ift_with_outcome(
        &self,
        new_rho: &Array1<f64>,
        trust_radius: Option<f64>,
    ) -> Option<(Coefficients, IftPredictionOutcome)> {
        let theta = self.pending_joint_ift_theta()?;
        let cache = {
            let guard = self
                .ift_joint_mode_response_slot
                .lock()
                .expect("IFT joint mode-response slot mutex poisoned");
            guard.as_ref()?.clone()
        };
        if cache.active_constraints {
            log::debug!(
                "[IFT-REJECTED] reason=active_constraints joint_dim={}",
                cache.theta.len(),
            );
            return None;
        }
        if !joint_ift_cache_matches_theta(&cache, &theta, new_rho)
            || cache.beta_original.len() != self.p
            || cache.mode_response_cols.nrows() != self.p
            || cache.mode_response_cols.ncols() != cache.theta.len()
        {
            return None;
        }

        let mut max_abs_dtheta = 0.0_f64;
        let dtheta: Array1<f64> = theta
            .iter()
            .zip(cache.theta.iter())
            .map(|(&new_value, &old_value)| {
                let d = new_value - old_value;
                if !d.is_finite() {
                    return f64::INFINITY;
                }
                if d.abs() > max_abs_dtheta {
                    max_abs_dtheta = d.abs();
                }
                d
            })
            .collect();
        if max_abs_dtheta.is_finite() && dtheta.iter().all(|d| *d == 0.0) {
            log::debug!(
                "[IFT-NOOP] reason=all_dtheta_zero max_dtheta={:.3e} joint_dim={}",
                max_abs_dtheta,
                cache.theta.len(),
            );
            return Some((
                Coefficients::new(cache.beta_original),
                IftPredictionOutcome::Noop,
            ));
        }
        // Beyond the measured trust radius the flat seed is the better one
        // (see `WarmStartTrustState`).
        if !max_abs_dtheta.is_finite() || trust_radius.is_some_and(|r| max_abs_dtheta >= r) {
            log::debug!(
                "[IFT-REJECTED] reason=large_dtheta max_dtheta={:.3e} cap={:.3e} joint_dim={}",
                max_abs_dtheta,
                trust_radius.unwrap_or(f64::INFINITY),
                cache.theta.len(),
            );
            return None;
        }

        let solution_original = cache.mode_response_cols.dot(&dtheta);
        if !solution_original.iter().all(|v| v.is_finite()) {
            log::debug!(
                "[IFT-REJECTED] reason=non_finite_solution max_dtheta={:.3e} joint_dim={}",
                max_abs_dtheta,
                cache.theta.len(),
            );
            return None;
        }

        let mut predicted = cache.beta_original;
        for (target, &correction) in predicted.iter_mut().zip(solution_original.iter()) {
            *target -= correction;
        }
        if !predicted.iter().all(|v| v.is_finite()) {
            log::debug!(
                "[IFT-REJECTED] reason=non_finite_predicted max_dtheta={:.3e} joint_dim={}",
                max_abs_dtheta,
                cache.theta.len(),
            );
            return None;
        }
        log::debug!(
            "[IFT-CACHE] outcome=joint_mode_response_hit joint_dim={} rho_dim={} p={}",
            cache.theta.len(),
            cache.rho_dim,
            self.p,
        );
        log::trace!(
            "[warm-start] joint IFT prediction reused mode responses: max|Δθ|={:.3e}, ‖Δβ‖={:.3e}",
            max_abs_dtheta,
            solution_original.dot(&solution_original).sqrt(),
        );
        self.stage_warm_start_prediction_step(WarmStartPredictionSource::Ift, max_abs_dtheta);
        Some((
            Coefficients::new(predicted),
            IftPredictionOutcome::Predicted,
        ))
    }

    pub(crate) fn joint_ift_cache_matches_pending_theta(&self, new_rho: &Array1<f64>) -> bool {
        let Some(theta) = self.pending_joint_ift_theta() else {
            return false;
        };
        let guard = self
            .ift_joint_mode_response_slot
            .lock()
            .expect("IFT joint mode-response slot mutex poisoned");
        let Some(cache) = guard.as_ref() else {
            return false;
        };
        joint_ift_cache_matches_theta(cache, &theta, new_rho)
    }

    /// Wipe every atomic-bit-packed signal used by the adaptive
    /// policies (inner convergence report, IFT |Δρ| cap, LM-λ
    /// hint clamp). Called from the same invalidation paths as
    /// `clear_warm_start_predictor_state`, plus from
    /// `execute_pirls_if_needed`'s failure branch.
    ///
    /// Single source of truth: any new adaptive-policy atomic added
    /// to `RemlObjectiveState` MUST be wiped here. The β-drift
    /// regression tests will catch correctness bugs from a stale
    /// β / H, but stale POLICY signals only surface as performance
    /// regressions (the inner solve takes longer than it should),
    /// which the bench runner's [PHASE summary] line catches via
    /// the `pirls_conv_*` and `ift_*` fields.
    pub(crate) fn clear_warm_start_adaptive_signals(&self) {
        self.last_inner_iters.store(0, Ordering::Relaxed);
        self.last_inner_converged.store(false, Ordering::Relaxed);
        self.last_pirls_lm_lambda.store(0, Ordering::Relaxed);
        // Use the NaN sentinel (not literal 0) so a residual of exactly
        // 0.0 — possible if β_predicted matched β_converged element-wise
        // — is not confused with "no signal yet".
        self.last_ift_prediction_residual
            .store(IFT_RESIDUAL_NO_SIGNAL_BITS, Ordering::Relaxed);
        self.clear_warm_start_trust_state();
    }

    pub(crate) fn set_link_states(
        &mut self,
        mixture_link_state: Option<gam_problem::MixtureLinkState>,
        sas_link_state: Option<SasLinkState>,
    ) {
        let changed = self.runtime_mixture_link_state != mixture_link_state
            || self.runtime_sas_link_state != sas_link_state;
        if !changed {
            return;
        }
        self.runtime_mixture_link_state = mixture_link_state;
        self.runtime_sas_link_state = sas_link_state;
        *self
            .persistent_warm_start_key
            .write()
            .expect("persistent warm-start key lock poisoned") = None;
        self.persistent_warm_start_loaded
            .store(false, Ordering::Relaxed);
        self.invalidate_link_dependent_state();
    }

    /// Install the Student-t `(σ, ν)` the next evaluation is taken at. They are
    /// outer hyperparameters on the same footing as a flexible link's shape, so
    /// a change invalidates exactly what [`Self::set_link_states`] does.
    pub(crate) fn set_student_t_state(
        &mut self,
        sigma: f64,
        nu: f64,
    ) -> Result<(), EstimationError> {
        if self.config.likelihood.student_t_parameters().is_none() {
            crate::bail_invalid_estim!(
                "Student-t (sigma, nu) installed on a {} fit",
                self.config.likelihood.spec.response.name()
            );
        }
        self.install_student_t_state(sigma, nu);
        Ok(())
    }

    /// Restore the Student-t `(σ, ν)` carried by `likelihood` — the outer
    /// seed-reset hook's counterpart of [`Self::set_student_t_state`]. A no-op
    /// for every other family.
    pub(crate) fn restore_student_t_state(&mut self, likelihood: &GlmLikelihoodSpec) {
        if self.config.likelihood.student_t_parameters().is_some()
            && let Some(Ok((sigma, nu))) = likelihood.student_t_parameters()
        {
            self.install_student_t_state(sigma, nu);
        }
    }

    fn install_student_t_state(&mut self, sigma: f64, nu: f64) {
        if let Some(Ok(current)) = self.config.likelihood.student_t_parameters()
            && current == (sigma, nu)
        {
            return;
        }
        let mut config = self.config.as_ref().clone();
        config.likelihood = config.likelihood.clone().with_student_t(sigma, nu);
        self.config = Arc::new(config);
        *self
            .persistent_warm_start_key
            .write()
            .expect("persistent warm-start key lock poisoned") = None;
        self.persistent_warm_start_loaded
            .store(false, Ordering::Relaxed);
        self.invalidate_link_dependent_state();
    }

    /// Returns the eta-derivative carriers (c = dW/deta, d = d^2W/deta^2) for
    /// the exact Hessian surface that PIRLS accepted at the mode.
    ///
    /// For canonical links these coincide with the Fisher arrays; for
    /// non-canonical links they carry the clamped **observed-information**
    /// curvature used on the PIRLS left-hand side, including the residual-
    /// dependent corrections:
    ///   c_obs = c_Fisher + h'*B - (y-mu)*B_eta
    ///   d_obs = d_Fisher + h''*B + 2*h'*B_eta - (y-mu)*B_etaeta
    ///
    /// These flow into the outer REML gradient's C[v] correction term and
    /// the outer Hessian's Q[v_k, v_l] correction term. Using the observed
    /// versions is required for the exact Laplace approximation; Fisher
    /// versions would yield a PQL-type surrogate. See response.md Section 3.
    pub(crate) fn hessian_cd_arrays(
        &self,
        pirls_result: &PirlsResult,
    ) -> Result<(Array1<f64>, Array1<f64>), EstimationError> {
        Ok((
            pirls_result.solve_c_array.to_owned(),
            pirls_result.solve_d_array.to_owned(),
        ))
    }

    pub(crate) fn hessian_surface_arrays(
        &self,
        pirls_result: &PirlsResult,
    ) -> Result<(Array1<f64>, Array1<f64>, Array1<f64>), EstimationError> {
        let (c_array, d_array) = self.hessian_cd_arrays(pirls_result)?;
        crate::pirls::exact_hessian_surface_arrays(
            pirls_result.final_weights_signed(),
            &c_array,
            &d_array,
            &pirls_result.final_eta.to_owned(),
        )
    }

    /// Returns the (c, d, e) per-row mode-curvature carriers required for
    /// the analytic Tierney–Kadane c/d derivative propagation.
    ///
    /// `c` and `d` are the same observed-information arrays returned by
    /// [`hessian_cd_arrays`] (cᵢ = ∂Wᵢ/∂ηᵢ, dᵢ = ∂²Wᵢ/∂ηᵢ²); `e` is the
    /// next term in the η-Taylor expansion, eᵢ = ∂³Wᵢ/∂ηᵢ³, so that
    /// ∂c/∂θ |_β = d ⊙ ∂η/∂θ and ∂d/∂θ |_β = e ⊙ ∂η/∂θ along any chain
    /// rule that flows through η.  This is precisely what
    /// `tk_direct_gradient_from_cd_and_design` consumes.
    ///
    /// For canonical Logit on a binomial likelihood, W = h'(η)²/V(μ)
    /// reduces to W = h'(η) (because V(μ) = h'(η) for the canonical
    /// pairing μ(1−μ)), so ∂³W/∂η³ = h''''(η) and the closed-form 5-jet
    /// (`mixture_link::logit_inverse_link_jet5`) gives that exactly. We
    /// clamp to zero in saturated tails where the jet is dominated by
    /// floating-point noise (matching the existing `c_array`/`d_array`
    /// saturation handling).
    ///
    /// For non-canonical Bernoulli links (Probit, CLogLog, SAS,
    /// BetaLogistic, Mixture) eᵢ is the third η-derivative of the row's
    /// observed information from `pirls::bernoulli_observed_information_jet`,
    /// linear in the derivatives of log μ and log(1−μ), so no division by
    /// V = μ(1−μ) occurs where μ' and 1−μ underflow together (#3317).
    ///
    /// Every other exact-curvature family uses the analytic
    /// `pirls::e_obs_from_jets` formula. It expresses
    ///   ∂³W_obs/∂η³ = W_F''' + h₃ T₁ + 3 h₂ T₂ + 3 h₁ T₃ − (y−μ) T₄
    /// where T = h₁/(φV), T_k = ∂^k T/∂η^k, and W_F = h₁ T. Everything
    /// is closed-form in h₁..h₅ (inverse-link jet plus
    /// `inverse_link_pdf{third,fourth}_derivative_for_inverse_link`)
    /// and the variance jet V, V₁..V₄. The production path is fully
    /// analytic.
    pub(crate) fn hessian_cde_arrays(
        &self,
        pirls_result: &PirlsResult,
    ) -> Result<(Array1<f64>, Array1<f64>, Array1<f64>), EstimationError> {
        let c_array = pirls_result.solve_c_array.to_owned();
        let d_array = pirls_result.solve_d_array.to_owned();
        let n = d_array.len();
        let mut e_array = Array1::<f64>::zeros(n);

        let inverse_link = self.runtime_inverse_link();

        // Canonical-Logit fast path: W = h'(η), so ∂³W/∂η³ = h''''(η)
        // taken from the dedicated 5-jet (no variance-jet machinery).
        // Mixture links advertise `link_function() == Logit` but are
        // non-canonical; route them through the general path below.
        let canonical_logit =
            matches!(
                reml_spec(&pirls_result.likelihood).response,
                ResponseFamily::Binomial
            ) && matches!(&inverse_link, InverseLink::Standard(StandardLink::Logit));

        if canonical_logit {
            // Canonical Logit fast path: per-row 5-jet evaluation, no
            // cross-row dependency. At large-scale n the 5-jet exp/log work
            // is the dominant cost.
            use rayon::prelude::*;
            let final_eta = &pirls_result.final_eta;
            let weights = &self.weights;
            let e_s = e_array.as_slice_mut().expect("e_array must be contiguous");
            e_s.par_iter_mut().enumerate().for_each(|(i, e_o)| {
                let jet = crate::mixture_link::logit_inverse_link_jet5(final_eta[i]);
                *e_o = weights[i] * jet.d4;
            });
            if let Some((i, &value)) = e_array.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(EstimationError::PirlsRowGeometryUnrepresentable {
                    row: i,
                    quantity: "observed Hessian d3W/deta3",
                    eta: final_eta[i],
                    value,
                });
            }
            return Ok((c_array, d_array, e_array));
        }

        // General observed-information path for the non-canonical Bernoulli
        // links (Probit, CLogLog, SAS, BetaLogistic, Mixture), armed by the
        // Tierney-Kadane correction for Firth-penalized binomial fits
        // (`reml_jeffreys_supported_link`). The EDM formula is the family's own,
        // so it also serves the #784 mixed-axis term on every exact-curvature
        // family, Poisson-log included.
        let likelihood = &pirls_result.likelihood;
        let weight_family = pirls::weight_family_for_glm_likelihood(likelihood)?;
        let phi = reml_fixed_glm_dispersion(likelihood)?;
        let dmu_deta = &pirls_result.solve_dmu_deta;
        let d2mu_deta2 = &pirls_result.solve_d2mu_deta2;
        let d3mu_deta3 = &pirls_result.solve_d3mu_deta3;
        if dmu_deta.len() != n || d2mu_deta2.len() != n || d3mu_deta3.len() != n {
            crate::bail_invalid_estim!(
                "Tierney-Kadane e_obs requires populated solve_*mu_deta arrays (n={}, dmu={}, d2mu={}, d3mu={}); ensure PIRLS rehydration ran",
                n,
                dmu_deta.len(),
                d2mu_deta2.len(),
                d3mu_deta3.len(),
            );
        }
        let mu = &pirls_result.solvemu;
        if mu.len() != n {
            crate::bail_invalid_estim!(
                "Tierney-Kadane e_obs requires solvemu populated (n={}, len={})",
                n,
                mu.len(),
            );
        }
        // Noncanonical observed-information path: each row's
        // e_i depends only on (eta[i], mu[i], priorweights[i], y[i], dmu/d2/d3
        // jets at row i, and the inverse-link's higher-order pdf derivatives
        // evaluated at the exact eta). No carrier crosses rows. Compute into an
        // indexed certificate vector, then scan in row order for deterministic
        // failure selection before publishing the array.
        use rayon::prelude::*;
        let final_eta = &pirls_result.final_eta;
        let weights = &self.weights;
        let y_view = &self.y;
        let inverse_link_ref = &inverse_link;
        let certified: Vec<Result<f64, EstimationError>> = (0..n)
            .into_par_iter()
            .map(|i| -> Result<f64, EstimationError> {
                let eta_raw = final_eta[i];
                let e_i = if matches!(weight_family, pirls::WeightFamily::Binomial) {
                    // #3317 — a Bernoulli row's jet is linear in the two sides'
                    // log-probability jets, which never divide by μ(1−μ).
                    pirls::bernoulli_observed_information_jet(
                        inverse_link_ref,
                        eta_raw,
                        y_view[i],
                        phi,
                        weights[i],
                    )?[3]
                } else {
                    let h1 = dmu_deta[i];
                    let h2 = d2mu_deta2[i];
                    let h3 = d3mu_deta3[i];
                    let h4 = crate::mixture_link::inverse_link_pdfthird_derivative_for_inverse_link(
                        inverse_link_ref,
                        eta_raw,
                    )?;
                    let h5 = crate::mixture_link::inverse_link_pdffourth_derivative_for_inverse_link(
                        inverse_link_ref,
                        eta_raw,
                    )?;
                    if !h1.is_finite()
                        || !h2.is_finite()
                        || !h3.is_finite()
                        || !h4.is_finite()
                        || !h5.is_finite()
                    {
                        return Err(EstimationError::PirlsRowGeometryUnrepresentable {
                            row: i,
                            quantity: "observed Hessian inverse-link five-jet",
                            eta: eta_raw,
                            value: h5,
                        });
                    }
                    let mu_i = mu[i];
                    // #2273 — the complement comes from the LINK, not from `1.0 -
                    // mu`: a saturated cloglog/probit row has `mu == 1.0` exactly,
                    // and `V = mu*(1-mu)` would be a hard zero the whole
                    // observed-information jet then divides by.
                    let one_minus_mu = crate::mixture_link::inverse_link_complement_for_inverse_link(
                        inverse_link_ref,
                        eta_raw,
                        mu_i,
                    );
                    let vj = pirls::variance_jet_for_weight_family(weight_family, mu_i, one_minus_mu);
                    if !(vj.v.is_finite() && vj.v > 0.0) {
                        return Err(EstimationError::PirlsRowGeometryUnrepresentable {
                            row: i,
                            quantity: "observed Hessian variance",
                            eta: eta_raw,
                            value: vj.v,
                        });
                    }
                    let pw = weights[i];
                    let y_i = y_view[i];
                    let resid_i = pirls::bernoulli_pair_residual(weight_family, y_i, mu_i, one_minus_mu);
                    pirls::e_obs_from_jets(resid_i, h1, h2, h3, h4, h5, vj, phi, pw)
                };
                if e_i.is_finite() {
                    Ok(e_i)
                } else {
                    Err(EstimationError::PirlsRowGeometryUnrepresentable {
                        row: i,
                        quantity: "observed Hessian d3W/deta3",
                        eta: eta_raw,
                        value: e_i,
                    })
                }
            })
            .collect();
        e_array = Array1::from_vec(certified.into_iter().collect::<Result<_, _>>()?);

        Ok((c_array, d_array, e_array))
    }

    /// `fᵢ = ∂⁴W_obs/∂η⁴` per row, the carrier the analytic Tierney-Kadane
    /// outer ρ-Hessian adds to c/d/e. Canonical Logit reads it from the
    /// closed-form 5-jet (`W = h'(η)`, so `f = h⁽⁵⁾`). Every other Bernoulli
    /// link takes it from `pirls::bernoulli_observed_information_jet`, linear
    /// in the sixth η-derivatives of log μ and log(1−μ), so no division by
    /// V = μ(1−μ) occurs where μ' and 1−μ underflow together (#3317, #3203).
    pub(crate) fn hessian_f_array(
        &self,
        pirls_result: &PirlsResult,
    ) -> Result<Array1<f64>, EstimationError> {
        use rayon::prelude::*;
        if !matches!(
            reml_spec(&pirls_result.likelihood).response,
            ResponseFamily::Binomial
        ) {
            crate::bail_invalid_estim!(
                "Tierney-Kadane d4W/deta4 is defined only for the Bernoulli Firth likelihood"
            );
        }
        let inverse_link = self.runtime_inverse_link();
        let final_eta = &pirls_result.final_eta;
        let weights = &self.weights;
        let n = final_eta.len();
        if matches!(&inverse_link, InverseLink::Standard(StandardLink::Logit)) {
            let mut f_array = Array1::<f64>::zeros(n);
            let f_s = f_array.as_slice_mut().expect("f_array must be contiguous");
            f_s.par_iter_mut().enumerate().for_each(|(i, f_o)| {
                let jet = crate::mixture_link::logit_inverse_link_jet5(final_eta[i]);
                *f_o = weights[i] * jet.d5;
            });
            if let Some((i, &value)) = f_array.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(EstimationError::PirlsRowGeometryUnrepresentable {
                    row: i,
                    quantity: "observed Hessian d4W/deta4",
                    eta: final_eta[i],
                    value,
                });
            }
            return Ok(f_array);
        }
        let phi = reml_fixed_glm_dispersion(&pirls_result.likelihood)?;
        let y_view = &self.y;
        let inverse_link_ref = &inverse_link;
        // Per-row certificates, scanned in row order so the reported failing
        // row is deterministic.
        let certified: Vec<Result<f64, EstimationError>> = (0..n)
            .into_par_iter()
            .map(|i| -> Result<f64, EstimationError> {
                let eta_raw = final_eta[i];
                let f_i = pirls::bernoulli_observed_information_jet(
                    inverse_link_ref,
                    eta_raw,
                    y_view[i],
                    phi,
                    weights[i],
                )?[4];
                if f_i.is_finite() {
                    Ok(f_i)
                } else {
                    Err(EstimationError::PirlsRowGeometryUnrepresentable {
                        row: i,
                        quantity: "observed Hessian d4W/deta4",
                        eta: eta_raw,
                        value: f_i,
                    })
                }
            })
            .collect();
        Ok(Array1::from_vec(
            certified.into_iter().collect::<Result<_, _>>()?,
        ))
    }

    /// The directions of `rho` along which this criterion is EXACTLY constant
    /// by construction of its penalty map, at `rho` (#2676).
    ///
    /// Orthonormal columns, `k x d`, or `None` when the penalty map carries no
    /// redundancy — which is every ordinary model, and which leaves the outer
    /// certificate on its pre-#2676 path bit for bit.
    ///
    /// The invariance itself is a property of the `S_i` alone and is cached;
    /// only the lift `t = diag(lambda)^{-1} w` depends on where the optimizer
    /// currently is. See [`crate::penalty_invariance`] for why the certificate
    /// must not judge these directions.
    pub(crate) fn criterion_invariant_directions(
        &self,
        rho: &Array1<f64>,
    ) -> Option<ndarray::Array2<f64>> {
        let k = self.canonical_penalties.len();
        if k == 0 || rho.len() != k {
            // Loud enough to find, quiet enough to leave on: a silent decline
            // here looks exactly like "this penalty map has no redundancy", and
            // the two have opposite meanings for the certificate.
            if k > 0 {
                log::trace!(
                    "[#2676] invariance declined: the caller passed {} rho coordinate(s) for a \
                     penalty map of {k}",
                    rho.len(),
                );
            }
            return None;
        }
        // Deliberately NOT cached on the state. On a spatial route the penalty
        // map is rebuilt at every psi (`reset_surface`), and the invariance is a
        // property of the CURRENT `S_i`: the redundancy's coefficient
        // (`S_2 = c(psi) S_0`) moves with psi, so a once-per-fit cache would
        // deflate a direction the criterion is no longer flat along. The Gram is
        // `O(k^2 * block^2)` and this hook runs only at certification, a handful
        // of times per outer run.
        let invariance =
            match crate::penalty_invariance::PenaltyMapInvariance::from_canonical_penalties(
                self.canonical_penalties.as_slice(),
                self.p,
            ) {
                Ok(invariance) => invariance,
                Err(error) => {
                    // Not a refusal: an unformable Gram means the certificate
                    // simply has no invariance to excuse, which is exactly where
                    // it stood before this hook existed.
                    log::trace!("[#2676] penalty-map invariance unavailable: {error}");
                    return None;
                }
            };
        if invariance.dimension() == 0 {
            return None;
        }
        log::debug!(
            "[#2676] the penalty map carries an exact {}-dimensional invariance (k={k}, \
             resolution={:.3e}); the outer curvature certificate deflates it instead of judging \
             a chain-rule term against its own absolute value",
            invariance.dimension(),
            invariance.resolution(),
        );
        let lambdas = rho.mapv(f64::exp);
        invariance.theta_directions(&lambdas, k, 0)
    }

    // Gamma(a, b) precision hyperprior identity.
    //
    // For one penalty block, lambda = exp(rho) and
    // p(lambda) proportional to lambda^(a-1) exp(-b lambda). REML/LAML
    // smoothing-parameter optimization targets the mode in lambda, expressed
    // on the rho coordinate for numerical stability. Therefore no
    // change-of-variables Jacobian is added here; the hyperprior contributes
    //
    //     -log p(exp(rho)) = b exp(rho) - (a - 1) rho + constant.
    //
    // The likelihood/penalty part already contributes the usual
    // nu_p/2 log(lambda) - lambda (beta-mu_p)' S_p (beta-mu_p)/2
    // terms through the assembled
    // penalty coordinates. Adding the term below gives the conditional MAP
    // score
    //
    //     d/dlambda: (a - 1 + nu_p/2)/lambda
    //         - (b + (beta-mu_p)' S_p (beta-mu_p)/2) = 0,
    //
    // hence lambda* = (a - 1 + nu_p/2)
    //     / (b + (beta-mu_p)' S_p (beta-mu_p)/2), reducing to the existing
    // MacKay/Tipping fixed point when (a, b) = (1, 0).
    /// Evaluate the configured ρ prior through the shared
    /// [`rho_prior_eval`](crate::rho_prior_eval) engine under the REML/LAML
    /// invalid-prior policy
    /// ([`Saturate`](crate::rho_prior_eval::InvalidPriorPolicy::Saturate)): a
    /// malformed prior folds into the objective as `+inf` cost (and `NaN`
    /// gradient/Hessian) so the outer optimizer steps away from it. The math
    /// itself is shared with custom-family handling.
    pub(crate) fn evaluate_configured_rho_prior(
        &self,
        rho: &Array1<f64>,
    ) -> crate::rho_prior_eval::RhoPriorEval {
        // Evaluate the prior at the weight-anchored coordinate `ρ̃ = ρ − log g(w)`
        // (see [`rho_weight_anchor`](Self::rho_weight_anchor)) so the selected λ̂
        // is exactly invariant to a global weight rescale `w → c·w` (issue #877).
        // The anchor is a ρ-independent constant, so d/dρ̃ = d/dρ: the returned
        // gradient and Hessian are already correct w.r.t. ρ. For unweighted fits
        // the anchor is 0 and `rho_eff` aliases `rho` (byte-identical behaviour).
        let anchor = self.rho_weight_anchor();
        let rho_anchored = (anchor != 0.0).then(|| rho.mapv(|r| r - anchor));
        let rho_eff: &Array1<f64> = rho_anchored.as_ref().unwrap_or(rho);
        crate::rho_prior_eval::evaluate(
            &self.rho_prior,
            rho_eff,
            crate::rho_prior_eval::InvalidPriorPolicy::Saturate,
        )
        .expect("Saturate policy never errors")
    }

    /// The amount by which a consumer needing a ρ *distribution* must correct
    /// the criterion's ρ-prior contribution (#2450).
    ///
    /// [`evaluate_configured_rho_prior`](Self::evaluate_configured_rho_prior)
    /// evaluates an unset coordinate as exactly flat. That is right for the
    /// deterministic REML/LAML criterion and wrong for anything that has to be
    /// a density: a flat ρ posterior is improper on a finite λ=∞ face.
    ///
    /// `RHO_DISTRIBUTION_PC_UPPER` and `RHO_DISTRIBUTION_PC_TAIL_PROB` calibrate
    /// the weak PC default for exactly this purpose. Explicit Gamma precision
    /// priors also need the log-precision Jacobian. Every distribution consumer
    /// adds the same correction to the fitting criterion.
    ///
    /// The samplers consume the cost and gradient; the curvature (diagonal,
    /// since every term is per-coordinate) is what places them on the sampled
    /// density's own Laplace geometry (#3293).
    pub(crate) fn rho_prior_distribution_correction(
        &self,
        rho: &Array1<f64>,
    ) -> Result<crate::rho_prior_eval::DistributionCorrection, EstimationError> {
        // The SAME weight anchoring the criterion's own prior evaluation uses
        // (#877), so the correction is taken at the coordinate the terms it
        // corrects were evaluated at.
        let anchor = self.rho_weight_anchor();
        let theta = crate::rho_prior_eval::pc_prior_rate(
            RHO_DISTRIBUTION_PC_UPPER,
            RHO_DISTRIBUTION_PC_TAIL_PROB,
        );
        let anchored = rho.mapv(|r| r - anchor);
        crate::rho_prior_eval::distribution_correction(&self.rho_prior, &anchored, theta)
            .map_err(|error| EstimationError::TrialPointRefused {
                reason: format!("invalid smoothing posterior prior: {error:?}"),
            })
    }

    /// Emit the configured ρ-prior as a criterion atom after every REML/LAML
    /// prior policy has been applied. Callers project cost, gradient, and
    /// Hessian from this one object instead of making separate evaluator calls.
    pub(crate) fn configured_rho_prior_atom(
        &self,
        rho: &Array1<f64>,
    ) -> super::atoms::ConfiguredRhoPriorAtom {
        super::atoms::ConfiguredRhoPriorAtom {
            eval: self.evaluate_configured_rho_prior(rho),
        }
    }

    /// ½·Σᵢ log(wᵢ) over the positive-weight rows — the per-observation
    /// Gaussian normalization constant that the log-likelihood drops.
    ///
    /// `Var(yᵢ) = φ/wᵢ` under inverse-variance prior weights, so the full
    /// weighted-Gaussian normalization is `½ Σ log(2π φ/wᵢ) =
    /// (n/2) log(2πφ) − ½ Σ log wᵢ`; the `calculate_loglikelihood_omitting_constants_from_eta`
    /// helper omits the `−½ Σ log wᵢ` piece. The `ProfiledGaussian` REML cost
    /// adds it back (`InnerSolution::gaussian_weight_log_sum_half`) so the
    /// objective VALUE is exactly invariant to a global prior-weight rescale
    /// `w → c·w`: the invariance-preserving `λ → c·λ` otherwise inflates the cost
    /// value by `(n/2) log c`. This term only restores the *value*; it is a
    /// ρ-independent constant and so cannot move the argmin. The *argmin*
    /// invariance of the selected λ̂ — the substance of issue #877 — is restored
    /// separately by [`rho_weight_anchor`](Self::rho_weight_anchor), which
    /// evaluates the configured ρ-prior at the weight-anchored coordinate.
    /// With all weights 1 this is exactly 0. Summed over the SAME positive-weight rows
    /// counted in `n_observations` (zero-weight rows are dropped; `log(0)` is
    /// undefined).
    pub(crate) fn gaussian_weight_log_sum_half(&self) -> f64 {
        // #1033: `½·Σ log wᵢ` is a pure function of the fit-invariant `weights`
        // view (never reassigned by `reset_surface`), so memoize the O(n)
        // reduction once per fit. Every subsequent in-window κ-trial eval reads
        // the cached scalar instead of re-scanning n rows — the per-trial eval
        // then touches only k-dim objects.
        *self
            .gaussian_weight_log_sum_half_cache
            .get_or_init(|| self.gaussian_weight_log_sum_half_uncached())
    }

    fn gaussian_weight_log_sum_half_uncached(&self) -> f64 {
        0.5 * self
            .weights
            .iter()
            .filter(|&&wi| wi > 0.0)
            .map(|&wi| wi.ln())
            .sum::<f64>()
    }

    /// Number of observations that participate in the likelihood after
    /// zero-weight rows are dropped.
    ///
    /// This is a fit-invariant sufficient statistic of `weights`. Carry it
    /// across outer evaluations instead of re-deriving it from all rows while
    /// assembling every trial objective.
    pub(crate) fn positive_weight_observation_count(&self) -> usize {
        *self
            .positive_weight_observation_count_cache
            .get_or_init(|| self.weights.iter().filter(|&&weight| weight > 0.0).count())
    }

    /// The scale of the profiled Gaussian deviance's floor ([`crate::estimate::smooth_floor_dp`]).
    ///
    /// The floor is 1e-8 of what the smooths have to explain: the weighted sum of squares of
    /// `z = y − offset` that the other columns leave. A fit whose residual is below that is exact
    /// for every purpose. Without a floor there, `log D_p` rewards each further digit of an exact
    /// fit, down to digits that are rounding, where the search finds no optimum. Neither an offset
    /// nor the trend of a linear term counts, however large it is: the residual beside it is
    /// signal.
    ///
    /// Where the smooths have nothing to explain, a residual whose norm is `√u` of that of `z` is
    /// exact too, so the floor is never below `u·Σ wᵢ(zᵢ − z̄_w)²`. A length-scale search on
    /// tabulated products takes its residual as a difference of sums over the rows, and there the
    /// rounding of such a sum, `γ_n` in place of `u`, is the bound. It is formed once, from the
    /// first design, and kept for the whole fit (#1033), so the criterion stays one function while
    /// a length scale moves the design. A constant `z` has no magnitude of its own and takes 1.
    pub(crate) fn gaussian_dp_floor_scale(&self) -> f64 {
        use gam_linalg::roundoff::{UNIT_ROUNDOFF, accumulation_growth};
        *self.gaussian_dp_floor_scale_cache.get_or_init(|| {
            let rows = || {
                self.y
                    .iter()
                    .zip(self.offset.iter())
                    .zip(self.weights.iter())
                    .map(|((&y, &offset), &weight)| (weight, y - offset))
                    .filter(|&(weight, z)| weight > 0.0 && z.is_finite())
            };
            let (weight, total) = rows().fold((0.0, 0.0), |(weight, total), (w, z)| {
                (weight + w, total + w * z)
            });
            let center: f64 = total / weight;
            let spread: f64 = rows().map(|(w, z)| w * (z - center) * (z - center)).sum();
            let to_explain = self.sum_of_squares_beside_the_smooths().unwrap_or(spread);
            let rounding = if self.residual_from_tabulated_products {
                accumulation_growth(self.positive_weight_observation_count())
            } else {
                UNIT_ROUNDOFF
            };
            let scale = (rounding * spread).max(1.0e-8 * to_explain) / UNIT_ROUNDOFF;
            if scale.is_finite() && scale > 0.0 { scale } else { 1.0 }
        })
    }

    /// The weighted sum of squares of `y − offset` that a least-squares fit on the columns outside
    /// the smooths leaves: those without a penalty, and the linear terms with a ridge of their own.
    /// In a model of linear terms alone the ridges are all there is to choose, and they count.
    /// `None` when the fit has no products to solve it from.
    ///
    /// The coefficients come from the products, the residual from the rows. Whatever the
    /// coefficients lack, by rounding or in a direction the columns don't resolve, only makes the
    /// result larger.
    fn sum_of_squares_beside_the_smooths(&self) -> Option<f64> {
        let products = self.gaussian_fixed_cache_if_eligible()?;
        let with_smooths = self
            .canonical_penalties
            .iter()
            .any(|penalty| penalty.col_range.len() > 1);
        let counted = self
            .canonical_penalties
            .iter()
            .filter(|penalty| !with_smooths || penalty.col_range.len() > 1);
        let columns = crate::estimate::unpenalized_columns(counted, self.p);
        let unit = Array1::from_iter(columns.iter().map(|&column| {
            let square = products.xtwx_orig[[column, column]];
            if square > 0.0 { square.sqrt().recip() } else { 0.0 }
        }));
        let q = columns.len();
        let gram = Array2::from_shape_fn((q, q), |(row, col)| {
            unit[row] * products.xtwx_orig[[columns[row], columns[col]]] * unit[col]
        });
        let moment = Array1::from_shape_fn(q, |row| unit[row] * products.xtwy_orig[columns[row]]);
        let mut beta = Array1::<f64>::zeros(self.p);
        if q > 0 {
            let (values, vectors) = gram.eigh(Side::Lower).ok()?;
            let rows = self.positive_weight_observation_count();
            let resolved = q as f64 * gam_linalg::roundoff::accumulation_growth(rows);
            for (&value, vector) in values.iter().zip(vectors.columns()) {
                if value > resolved {
                    let along = vector.dot(&moment) / value;
                    for (row, &column) in columns.iter().enumerate() {
                        beta[column] += along * unit[row] * vector[row];
                    }
                }
            }
        }
        let fitted = self.x.apply_view(beta.view());
        let left = ndarray::Zip::from(self.y)
            .and(&self.offset)
            .and(self.weights)
            .and(&fitted)
            .fold(0.0, |sum, &y, &offset, &weight, &fitted| {
                let left = y - offset - fitted;
                if weight > 0.0 { sum + weight * left * left } else { sum }
            });
        left.is_finite().then_some(left)
    }

    /// Geometric-mean log-weight anchor `log g(w) = (1/n₊)·Σ log wᵢ` over the
    /// positive-weight rows — **but only for a profiled-dispersion family**
    /// (Gaussian-identity). Fixed-dispersion families return exactly `0`.
    ///
    /// The configured outer ρ-prior is evaluated at the weight-anchored
    /// coordinate `ρ̃ = ρ − log g(w)` so that the selected λ̂ is *exactly*
    /// invariant to a global prior-weight rescale `w → c·w` (issue #877). Under
    /// inverse-variance weights the penalized Hessian is `XᵀWX + λS`, so the
    /// pure-REML optimum drifts by `ρ̂ → ρ̂ + log c` while the fit (β̂, EDF,
    /// predictions) is unchanged. A prior on *raw* ρ (e.g. the default
    /// `Normal{0, sd}`) would then pull the optimum back by `log(c)/sd²`,
    /// breaking the invariance — the exact defect #877 reports (λ̂ ratio 810×
    /// not 1000×). Anchoring removes it: `log g(c·w) = log c + log g(w)` drifts
    /// identically to ρ̂, so the prior's view `ρ̃` — hence its cost, gradient and
    /// curvature — is identical at the rescaled optimum. The
    /// [`gaussian_weight_log_sum_half`](Self::gaussian_weight_log_sum_half) cost
    /// term keeps the objective *value* invariant; this keeps its *argmin*
    /// invariant. With all weights 1 the anchor is exactly 0, so unweighted fits
    /// (the overwhelming majority) stay byte-identical.
    ///
    /// # Why this is gated on profiled dispersion (issue #893)
    ///
    /// The drift `ρ̂ → ρ̂ + log c` and the fit-invariance it compensates are a
    /// *profiled*-dispersion phenomenon: only when the scale φ̂ absorbs the
    /// weight magnitude (`Var = φ/w`, φ profiled) does a global rescale leave
    /// β̂/EDF fixed, so that the only correct response is to slide λ̂ — and the
    /// prior must slide with it. For a **fixed-dispersion** family (φ ≡ 1:
    /// Poisson, binomial, …) the weight has a *different* meaning entirely: a
    /// uniform prior weight `w = c` is exact `c`-fold row replication, and
    /// genuinely more data. Two encodings of the same data — one row with
    /// weight `c` vs `c` literal copies — share an identical penalized deviance
    /// `D_p` and identical `XᵀWX`, hence an identical fixed-dispersion LAML
    /// objective `V(ρ)` and an identical pure-LAML optimum `ρ̂₀` (there is no
    /// `log c` drift; the data and Occam terms are weighted differently, but
    /// *identically* between the two encodings). They differ only in their
    /// per-row log-weight mean — `log c` for the weighted row, `0` for the
    /// replicated copies. Applying the geometric-mean anchor would therefore
    /// evaluate the regularizing prior at *different* `ρ̃` for the two encodings
    /// (`ρ − log c` vs `ρ`), pulling λ̂ apart and making the weighted encoding
    /// systematically over-smooth (issue #893). The encoding-invariant choice
    /// is anchor `0`: the prior then acts identically on both encodings (it does
    /// not need to track the optimum — being O(1) against the O(Σwᵢ) data
    /// curvature, it is negligible either way; what matters is that it is the
    /// *same* for the two encodings). Concretely the only weight summary that is
    /// invariant under `w=c ↔ c-fold replication` is the total weight `Σwᵢ`, not
    /// the per-row geometric mean `log g(w)` or the row count `n₊`.
    pub(crate) fn rho_weight_anchor(&self) -> f64 {
        // Fixed-dispersion families: no profiled scale to absorb the weight
        // magnitude, so there is no `log c` optimum drift to compensate and a
        // nonzero anchor would break the `w=c ⇔ c-fold replication` equivalence
        // in λ-selection (issue #893). Only Gaussian-identity is profiled here
        // (see the `ProfiledGaussian` vs `Fixed` split in `build_*_context`).
        if !reml_is_gaussian_identity(&self.config.likelihood) {
            return 0.0;
        }
        // The anchor is a sufficient statistic of immutable prior weights, not
        // a property of rho. Carry it across outer evaluations instead of
        // re-scanning every observation each time the rho prior is evaluated.
        *self.rho_weight_anchor_cache.get_or_init(|| {
            let mut sum = 0.0;
            let mut count = 0usize;
            for &wi in self.weights.iter() {
                if wi > 0.0 {
                    sum += wi.ln();
                    count += 1;
                }
            }
            if count == 0 { 0.0 } else { sum / count as f64 }
        })
    }

    /// Pin every λ-search-frozen likelihood nuisance (NB θ, Tweedie φ, Gamma
    /// shape, Beta precision, GLM dispersion) that the outer loop has already
    /// captured into `likelihood`, so each inner solve of the λ search, and
    /// every quantity read off the search's likelihood, sees the same
    /// stationary criterion `F(ρ) = REML(ρ, ψ_frozen)`.
    pub(crate) fn apply_lambda_search_freezes(
        &self,
        likelihood: &mut GlmLikelihoodSpec,
    ) -> Result<(), EstimationError> {
        let resolved_likelihood_scale = likelihood
            .resolved_scale()
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
        // Negative-Binomial λ-search θ freeze (#1082). With θ estimated,
        // the inner solver re-derives θ from each outer iterate's warm-start
        // η, so the NB working response / deviance / penalty-logdet — and
        // thus the REML criterion — drift every outer evaluation, defeating
        // the projected-gradient convergence test and grinding the loop to
        // max_iter. Once the first non-screening solve has fixed a
        // data-driven θ (captured into `frozen_negbin_theta` by
        // `execute_pirls_if_needed`), pin every subsequent λ-search inner
        // solve to that value so
        // `F(ρ) = REML(ρ, θ_frozen)` is a stationary function of ρ. θ is
        // still ML-refreshed at the single final reported fit (the
        // `refine_dispersion_at_converged_eta = true` accept-fit in
        // `optimizer.rs`), exactly as the dispersion-at-converged-η contract
        // requires. No effect on non-NB or user-fixed-θ specs.
        apply_frozen_search_scale(
            likelihood,
            matches!(
                resolved_likelihood_scale,
                gam_problem::ResolvedLikelihoodScale::NegativeBinomial {
                    estimated: true,
                    ..
                }
            ),
            self.frozen_negbin_theta.load(Ordering::Relaxed),
            "frozen negative-binomial theta",
            |likelihood, value| likelihood.with_negbin_theta_frozen_for_search(value),
        )?;
        // Tweedie λ-search φ freeze (#1477). The same drift mechanism as the
        // NB θ freeze above, with a sharper failure mode: the Tweedie LAML
        // `−ℓ(β̂)` omits the φ-dependent saddlepoint normalizer, so a φ
        // re-estimated from each outer iterate's warm-start η does not merely
        // make `F(ρ)` drift — it makes the criterion REWARD dispersion
        // inflation, railing a double-penalty null-space `λ` to the box bound
        // and shipping a boundary blow-up (#1477). Pin every λ-search inner
        // solve to the first converged solve's Pearson φ so
        // `F(ρ) = REML(ρ, φ_frozen)` is stationary in ρ; φ is still refreshed
        // at the single final reported fit. No effect on non-Tweedie or
        // user-fixed-φ specs.
        apply_frozen_search_scale(
            likelihood,
            matches!(
                resolved_likelihood_scale,
                gam_problem::ResolvedLikelihoodScale::Tweedie {
                    estimated: true,
                    ..
                }
            ),
            self.frozen_tweedie_phi.load(Ordering::Relaxed),
            "frozen Tweedie dispersion",
            |likelihood, value| likelihood.with_tweedie_phi_frozen_for_search(value),
        )?;
        // Gamma λ-search shape freeze (#1074). Same drift mechanism as the NB
        // θ and Tweedie φ freezes above: with the shape `k` estimated, the
        // inner solver re-derives it from each outer iterate's warm-start η,
        // so `k` — and through it BOTH the Gamma curvature `H = k·XᵀX + λS`
        // and the data-fit `−ℓ = k·½D` (the `k`-saturated normalizer is
        // dropped, #359) — jumps with ρ. The realized REML cost then develops
        // deterministic spikes (a flat warm-start η at a just-rejected
        // over-smoothed trial gives a small `k`, the fitted-surface η at the
        // neighbor a ~2× larger one), the analytic outer gradient (which
        // holds `k` fixed) can never match the cost's `k(ρ)` motion, the
        // projected gradient floors well above tolerance, and the ARC descent
        // stalls and rails λ to the over-smoothed corner (the #1074 te/Gamma
        // tensor under-recovery). Pin every λ-search inner solve to the first
        // converged solve's MLE `k` so `F(ρ) = REML(ρ, k_frozen)` is
        // stationary in ρ; `k` is still refreshed at the single final
        // reported fit. No effect on non-Gamma or user-fixed-shape specs.
        apply_frozen_search_scale(
            likelihood,
            matches!(
                resolved_likelihood_scale,
                gam_problem::ResolvedLikelihoodScale::Gamma {
                    estimated: true,
                    ..
                }
            ),
            self.frozen_gamma_shape.load(Ordering::Relaxed),
            "frozen Gamma shape",
            |likelihood, value| likelihood.with_gamma_shape_frozen_for_search(value),
        )?;
        // Beta λ-search precision freeze (#2369). Same drift mechanism as the
        // NB θ / Tweedie φ / Gamma shape freezes above, and the same
        // stalled-outer symptom: with φ estimated, the inner solver
        // re-derives it by the Pearson moment estimator from each outer
        // iterate's warm-start η. The Beta precision does not factor out of
        // the digamma mean score (`∂ℓ/∂β = φ·Σ xᵢ(y*ᵢ − μ*ᵢ)`), so a φ that
        // swings with η moves BOTH the mean fit β̂(ρ) and the REML data-fit /
        // log-det terms with ρ; the analytic outer gradient holds φ fixed and
        // can never match that motion, the projected gradient floors above
        // tolerance, and the optimizer refuses ("NOT STATIONARY") for EVERY
        // fit — the family-unusable #2369 signature. Pin every λ-search inner
        // solve to the first converged solve's Pearson φ so
        // `F(ρ) = REML(ρ, φ_frozen)` is stationary in ρ; φ is still refreshed
        // at the single final reported fit. No effect on non-Beta or
        // user-fixed-φ specs.
        apply_frozen_search_scale(
            likelihood,
            matches!(
                resolved_likelihood_scale,
                gam_problem::ResolvedLikelihoodScale::BetaPrecision {
                    estimated: true,
                    ..
                }
            ),
            self.frozen_beta_phi.load(Ordering::Relaxed),
            "frozen Beta precision",
            |likelihood, value| likelihood.with_beta_phi_frozen_for_search(value),
        )?;
        // Gaussian (non-identity link) / inverse Gaussian dispersion φ: the
        // same λ-search freeze as the Tweedie φ.
        apply_frozen_search_scale(
            likelihood,
            matches!(
                resolved_likelihood_scale,
                gam_problem::ResolvedLikelihoodScale::Dispersion {
                    estimated: true,
                    ..
                }
            ),
            self.frozen_dispersion_phi.load(Ordering::Relaxed),
            "frozen dispersion",
            |likelihood, value| likelihood.with_dispersion_phi_frozen_for_search(value),
        )?;
        Ok(())
    }

    /// The row weights `W` of the data curvature `XᵀWX` that the λ search's
    /// penalized Hessian `XᵀWX + S_λ` starts from: the Fisher working weight
    /// `w·(dμ/dη)²/V(μ)` at the cold P-IRLS start, under the search's likelihood
    /// with every captured λ-search nuisance pinned
    /// ([`pirls::start_working_weights`]). No inner solve runs, so the weights
    /// exist at every ρ, including where the solve refuses; they refuse only when
    /// the start itself is outside the family's domain (a non-positive mean
    /// under a reciprocal link), where no fit exists either.
    pub(crate) fn start_curvature_weights(&self) -> Result<Array1<f64>, EstimationError> {
        let mut pirls_config = self.config.as_pirls_config();
        pirls_config.link_kind = self.runtime_inverse_link();
        self.apply_lambda_search_freezes(&mut pirls_config.likelihood)?;
        pirls::start_working_weights(
            self.x(),
            self.y,
            self.weights,
            self.offset.view(),
            &pirls_config,
        )
    }

    /// mgcv-style analytic initial smoothing-parameter seed (`initial.sp`).
    ///
    /// For each penalty block `j` this sets
    /// `ρ_j = ln( tr(XᵀWX over block j's columns) / tr(S_j) )` — the
    /// *commensurate-curvature* start that balances the Fisher-information block
    /// against the penalty block, so `λ_j S_j` and the data curvature enter the
    /// penalized Hessian `XᵀWX + λ_j S_j` at the same scale. Because `tr(XᵀWX)`
    /// carries the working-weight magnitude, `exp(ρ_j)` is already the correctly
    /// scaled `λ_j` (no separate weight anchoring needed).
    ///
    /// `W` is the Fisher working weight `w·(dμ/dη)²/V(μ)` at the cold P-IRLS
    /// start ([`Self::start_curvature_weights`]), not the prior weight: only a
    /// working weight makes the seed equivariant under a change of units of
    /// `y`. Rescaling `y → c·y` scales the working weight of a non-log link by a
    /// power of `c` (`μ³/4` for the inverse-Gaussian `1/μ²` link, `μ²` for the
    /// Gamma inverse link) and the optimal `λ` with it; a prior-weight seed
    /// stays put, so in small units it sits on the over-smoothing plateau
    /// `λ → ∞`, where the REML gradient vanishes and the outer solve certifies
    /// the intercept-only fit. The start weight needs no pilot solve, so the
    /// seed exists even where the inner solve at `base` refuses, which is where
    /// a second start matters most.
    ///
    /// This replaces the banned log-λ **grid** prepass (#2069 / #1575): a single
    /// data-derived estimate, no lattice search. A smooth whose penalized
    /// subspace carries little data support has a small `tr(XᵀWX)` there and so
    /// receives a *large* `λ_j` by construction — landing the high-λ
    /// (over-smoothing) basin of a double-penalty null-space smooth (#1266) or a
    /// collapsing-kernel spatial smooth (#1464) analytically, which is exactly
    /// what the grid was bolted on to reach.
    ///
    /// `ρ[j] ↔ canonical_penalties[j]` for the leading smoothing coordinates (the
    /// same 1:1 layout the λ-assembly uses); any trailing ext/ψ coordinates in
    /// `base` are not smoothing parameters and are passed through unchanged.
    /// Returns `Ok(None)` only when there is no smoothing coordinate to seed.
    /// Every failure is an `Err` with its own type: a start outside the
    /// family's domain (no inner solve could start from that data either), the
    /// design Gram diagonal, and a Gram whose length disagrees with the
    /// problem's.
    pub(crate) fn analytic_initial_sp_rho(
        &self,
        base: &Array1<f64>,
        bounds: OrderedRhoBounds,
    ) -> Result<Option<Array1<f64>>, EstimationError> {
        let n_pen = self.canonical_penalties.len();
        let n_rho = base.len().min(n_pen);
        if n_rho == 0 {
            return Ok(None);
        }
        let weights = self.start_curvature_weights()?;
        let gram_diag = self.x.diag_gram(&weights).map_err(|reason| {
            EstimationError::RemlOptimizationFailed(format!(
                "analytic initial-sp seed: design Gram diagonal unavailable: {reason}"
            ))
        })?;
        if gram_diag.len() != self.p {
            return Err(EstimationError::LayoutError(format!(
                "analytic initial-sp seed: design Gram diagonal has {} entries, expected {}",
                gram_diag.len(),
                self.p
            )));
        }
        // `bounds` is ordered by construction (`OrderedRhoBounds`); no defensive
        // swap — an inverted box was refused where the start bounds are built (#2379).
        let mut rho = base.clone();
        for j in 0..n_rho {
            let pen = &self.canonical_penalties[j];
            // tr(S_j): the penalty is PSD, so its trace is the sum of its
            // positive eigenvalues (cached at construction).
            let tr_s: f64 = pen.positive_eigenvalues.iter().sum();
            if let Some(rho_j) = crate::seeding::commensurate_curvature_rho(
                gram_diag.view(),
                pen.col_range.clone(),
                tr_s,
            ) {
                rho[j] = bounds.clamp(rho_j);
            }
        }
        Ok(Some(rho))
    }

    /// Returns the effective Hessian and the ridge value used (if any).
    /// Uses the same Hessian matrix in both cost and gradient calculations.
    ///
    /// PIRLS folds any stabilization ridge directly into the penalized objective:
    ///   l_p(beta; rho) = l(beta) - 0.5 * beta^T (S_lambda + ridge I) beta.
    /// Therefore the curvature used in LAML is
    ///   H_eff = X' W_H X + S_lambda + ridge I,
    /// and adding another ridge here places the Laplace expansion on a different surface.
    ///
    /// IMPORTANT: W_H here is the **final observed-information** weight for
    /// non-canonical links (or Fisher weight for canonical links, where the two
    /// coincide). PIRLS may rehydrate final Laplace curvature arrays after compacting
    /// the accepted state; reusing `stabilizedhessian_transformed` would then evaluate
    /// log|H_eff| on the accepted-step weights while the hyper-gradient differentiates
    /// the final curvature arrays. Rebuilding from `finalweights` keeps the REML value
    /// and hyper-derivative on the same Hessian surface.
    ///
    pub(super) fn effectivehessian(
        &self,
        pr: &PirlsResult,
    ) -> Result<Array2<f64>, EstimationError> {
        // Use the same H = X' W X + S that PIRLS built. W is the exact signed
        // statistical curvature, and no stabilization ridge is added
        // (#2901 V22).
        //
        // No factorization gates it here. H at a converged mode may be singular
        // along directions neither the design nor the penalty identifies (an
        // intercept beside unconstrained B-spline blocks, #1575), and the
        // criterion is built for that: its operator factors H by Cholesky and
        // otherwise scores it on its identified subspace (#2901 V22), refusing
        // there what it cannot score. A strict SPD factor here, whose factor was
        // thrown away, refused exactly those fits before the criterion could
        // decide (#3696 made it strict; it had been a vacuous LBLᵀ).
        let h = pr.stabilizedhessian_transformed.to_dense();
        if h.iter().any(|value| !value.is_finite()) {
            return Err(EstimationError::InnerSolveUnresolvedAtRho {
                context: "penalized Hessian has non-finite entries",
            });
        }
        Ok(h)
    }

    pub(crate) fn newwith_offset<X>(
        y: ArrayView1<'a, f64>,
        x: X,
        weights: ArrayView1<'a, f64>,
        offset: ArrayView1<'_, f64>,
        canonical_penalties: Vec<gam_terms::construction::CanonicalPenalty>,
        p: usize,
        config: &'a RemlConfig,
        nullspace_dims: Option<Vec<usize>>,
        coefficient_lower_bounds: Option<Array1<f64>>,
        linear_constraints: Option<crate::pirls::LinearInequalityConstraints>,
    ) -> Result<Self, EstimationError>
    where
        X: Into<DesignMatrix>,
    {
        Self::newwith_offset_shared(
            y,
            x,
            weights,
            offset,
            Arc::new(canonical_penalties),
            p,
            Arc::new(config.clone()),
            nullspace_dims,
            coefficient_lower_bounds,
            linear_constraints,
        )
    }

    pub(crate) fn newwith_offset_shared<X>(
        y: ArrayView1<'a, f64>,
        x: X,
        weights: ArrayView1<'a, f64>,
        offset: ArrayView1<'_, f64>,
        canonical_penalties: Arc<Vec<gam_terms::construction::CanonicalPenalty>>,
        p: usize,
        config: Arc<RemlConfig>,
        nullspace_dims: Option<Vec<usize>>,
        coefficient_lower_bounds: Option<Array1<f64>>,
        linear_constraints: Option<crate::pirls::LinearInequalityConstraints>,
    ) -> Result<Self, EstimationError>
    where
        X: Into<DesignMatrix>,
    {
        let x = x.into();

        // Single-shot structural redundancy diagnostic. Fires exactly once
        // per RemlState construction — see
        // `gam_terms::construction::report_penalty_pair_redundancy` for the
        // logging policy. O(k² · block_dim²); negligible at fit-prep.
        gam_terms::construction::report_penalty_pair_redundancy(canonical_penalties.as_ref());

        let expected_len = canonical_penalties.len();
        let nullspace_dims = match nullspace_dims {
            Some(dims) => {
                if dims.len() != expected_len {
                    crate::bail_invalid_estim!(
                        "nullspace_dims length {} does not match penalties {}",
                        dims.len(),
                        expected_len
                    );
                }
                dims
            }
            None => vec![0; expected_len],
        };

        let reparam_invariant =
            precompute_reparam_invariant_from_canonical(&canonical_penalties, p)?;

        let sparse_penalty_block_count =
            sparse_penalty_block_count_from_canonical(canonical_penalties.as_ref(), p)?;

        let runtime_mixture_link_state = config.link_kind.mixture_state().cloned();
        let runtime_sas_link_state = config.link_kind.sas_state().copied();
        let pirls_cache_budget = pirls_cache_byte_budget(&x);

        Ok(Self {
            y,
            x,
            weights,
            offset: offset.to_owned(),
            canonical_penalties,
            reparam_invariant,
            sparse_penalty_block_count,
            p,
            config,
            runtime_mixture_link_state,
            runtime_sas_link_state,
            nullspace_dims,
            coefficient_lower_bounds,
            linear_constraints,
            rho_prior: RhoPrior::Flat,
            cache_manager: EvalCacheManager::new(pirls_cache_budget),
            arena: RemlArena::new(),
            warm_start_beta: RwLock::new(None),
            warm_start_rho: RwLock::new(None),
            prev_warm_start_beta: RwLock::new(None),
            prev_warm_start_rho: RwLock::new(None),
            block_correction_admission: AtomicUsize::new(0),
            block_correction_value_band: std::sync::Mutex::new(None),
            block_correction_decision: std::sync::Mutex::new(
                BlockCorrectionDecision::AtFirstEngagedEvaluation,
            ),
            block_correction_axis_orders: std::sync::Mutex::new(None),
            warm_start_trust: std::sync::Mutex::new(Default::default()),
            ift_mode_response_slot: std::sync::Mutex::new(None),
            ift_joint_mode_response_slot: std::sync::Mutex::new(None),
            warm_start_enabled: AtomicBool::new(true),
            last_inner_iters: Arc::new(AtomicUsize::new(0)),
            last_inner_converged: Arc::new(AtomicBool::new(false)),
            ift_warm_start_cache: RwLock::new(None),
            last_pirls_lm_lambda: Arc::new(AtomicU64::new(0)),
            frozen_negbin_theta: Arc::new(AtomicU64::new(0)),
            frozen_tweedie_phi: Arc::new(AtomicU64::new(0)),
            frozen_gamma_shape: Arc::new(AtomicU64::new(0)),
            frozen_beta_phi: Arc::new(AtomicU64::new(0)),
            frozen_dispersion_phi: Arc::new(AtomicU64::new(0)),
            last_ift_prediction_residual: Arc::new(AtomicU64::new(IFT_RESIDUAL_NO_SIGNAL_BITS)),
            ift_cached_factor: RwLock::new(None),
            gaussian_fixed_cache: RwLock::new(None),
            gaussian_cost_only_frozen_rows: RwLock::new(None),
            gaussian_psi_gram_deriv: RwLock::new(None),
            glm_psi_gram_deriv: RwLock::new(None),
            glm_first_step_gram: RwLock::new(None),
            flat_glm_first_step_gram: RwLock::new(None),
            persistent_warm_start_key: RwLock::new(None),
            persistent_latent_values_fingerprint: None,
            persistent_latent_values_cache: RwLock::new(PersistentLatentValuesCache::default()),
            analytic_penalty_registry_fingerprint: 0,
            persistent_warm_start_loaded: AtomicBool::new(false),
            persistent_warm_start_store_suppression: AtomicUsize::new(0),
            persistent_warm_start_store: std::sync::OnceLock::new(),
            gaussian_weight_log_sum_half_cache: std::sync::OnceLock::new(),
            gaussian_dp_floor_scale_cache: std::sync::OnceLock::new(),
            residual_from_tabulated_products: false,
            positive_weight_observation_count_cache: std::sync::OnceLock::new(),
            rho_weight_anchor_cache: std::sync::OnceLock::new(),
            data_root_cache: Default::default(),
            penalty_unit_spectra: RwLock::new(None),
        })
    }

    /// The λ-free spectra of `canonical_penalties`, built on first use and
    /// shared by every evaluation of that list.
    ///
    /// The spectra hold the list they were built from, so a list installed
    /// later by [`Self::reset_surface`] or
    /// [`Self::refresh_canonical_penalty_surface`] is a different allocation
    /// and gets fresh spectra here; stale ones can never be read against it.
    pub(crate) fn penalty_unit_spectra(&self) -> Arc<super::penalty_logdet::PenaltyUnitSpectra> {
        if let Some(spectra) = self
            .penalty_unit_spectra
            .read()
            .expect("penalty spectra lock poisoned")
            .as_ref()
            .filter(|spectra| spectra.serves(&self.canonical_penalties))
        {
            return Arc::clone(spectra);
        }
        let mut slot = self
            .penalty_unit_spectra
            .write()
            .expect("penalty spectra lock poisoned");
        match slot.as_ref() {
            Some(spectra) if spectra.serves(&self.canonical_penalties) => Arc::clone(spectra),
            _ => {
                let spectra = Arc::new(super::penalty_logdet::PenaltyUnitSpectra::new(Arc::clone(
                    &self.canonical_penalties,
                )));
                *slot = Some(Arc::clone(&spectra));
                spectra
            }
        }
    }

    pub(in crate::estimate) fn reset_surface<X>(
        &mut self,
        x: X,
        canonical_penalties: Arc<Vec<gam_terms::construction::CanonicalPenalty>>,
        p: usize,
        nullspace_dims: Vec<usize>,
        coefficient_lower_bounds: Option<Array1<f64>>,
        linear_constraints: Option<crate::pirls::LinearInequalityConstraints>,
    ) -> Result<(), EstimationError>
    where
        X: Into<DesignMatrix>,
    {
        let expected_len = canonical_penalties.len();
        if nullspace_dims.len() != expected_len {
            crate::bail_invalid_estim!(
                "nullspace_dims length {} does not match penalties {}",
                nullspace_dims.len(),
                expected_len
            );
        }

        let reparam_invariant =
            precompute_reparam_invariant_from_canonical(&canonical_penalties, p)?;
        let sparse_penalty_block_count =
            sparse_penalty_block_count_from_canonical(canonical_penalties.as_ref(), p)?;

        self.x = x.into();
        self.canonical_penalties = canonical_penalties;
        self.reparam_invariant = reparam_invariant;
        self.sparse_penalty_block_count = sparse_penalty_block_count;
        self.p = p;
        self.nullspace_dims = nullspace_dims;
        self.coefficient_lower_bounds = coefficient_lower_bounds;
        self.linear_constraints = linear_constraints;
        // The Gaussian-fixed cache is keyed to (X, y, w, offset); replacing the
        // design invalidates it. The new surface will repopulate it on demand.
        *self
            .gaussian_fixed_cache
            .write()
            .expect("Gaussian fixed-design cache lock poisoned") = None;
        // The conditioned-frame ψ-gram derivative is keyed to the same design;
        // a new design invalidates it. The installing trial repopulates it.
        *self
            .gaussian_psi_gram_deriv
            .write()
            .expect("Gaussian psi-Gram derivative cache lock poisoned") = None;
        // The GLM frozen-W conditioned-frame ψ-gram derivative is keyed to the
        // same design + ψ; a new design invalidates it. The installing trial
        // repopulates it.
        *self
            .glm_psi_gram_deriv
            .write()
            .expect("GLM psi-Gram derivative cache lock poisoned") = None;
        // The frozen-W GLM first-step Gram is keyed to the same design + ψ; a
        // new design invalidates it. The installing trial repopulates it.
        *self
            .glm_first_step_gram
            .write()
            .expect("GLM first-step Gram cache lock poisoned") = None;
        // The flat-warm-start GLM first-step Gram is keyed to the previous
        // surface's design and warm β; a surface reset invalidates both.
        *self
            .flat_glm_first_step_gram
            .write()
            .expect("flat-GLM first-step Gram cache lock poisoned") = None;
        // The root-scale operator's data root is keyed to the same design.
        self.data_root_cache.clear();
        *self
            .persistent_warm_start_key
            .write()
            .expect("persistent warm-start key lock poisoned") = None;
        self.persistent_warm_start_loaded
            .store(false, Ordering::Relaxed);
        self.persistent_warm_start_store_suppression
            .store(0, Ordering::Relaxed);
        self.cache_manager.clear_eval_and_factor_caches();
        self.cache_manager
            .pirls_cache
            .write()
            .expect("PIRLS result cache lock poisoned")
            .clear();
        // The new surface has a different design / penalty system /
        // working-weight curvature, so every warm-start signal calibrated
        // to the previous surface is now stale. Wipe in lockstep — see
        // the helpers' doc-comments for the per-slot staleness arguments.
        self.clear_warm_start_predictor_state();
        self.clear_warm_start_adaptive_signals();
        // The frozen nuisances (NB θ #1082, Tweedie φ #1477, Gamma shape #1074,
        // Beta φ #2369) survive the reset. Each defines the criterion for the
        // whole search, design-moving coordinates included, and the joint
        // evaluator anchors it once on its construction surface
        // (`ExternalJointHyperEvaluator::anchor_fit_nuisance`). Re-freezing on
        // every new surface made `V(ρ, ψ)` read `ν(ψ)` while the analytic
        // ψ-gradient holds `ν` fixed, the #1074 `k(ρ)` defect one coordinate
        // over. On #2817's gamma-log `matern(x, z)` fit the ρ = 0 anchor
        // alternated between shapes 4.4642 and 4.2889 on adjacent κ trials at
        // ψ ≈ −0.5953, and the κ search spent 1133 evaluations with 23 failed
        // line searches.
        Ok(())
    }

    /// #1033: refresh ONLY the canonical-penalty surface in k-space, keeping the
    /// realized n×k design `self.x` (and the externally-installed Gaussian Gram
    /// cache) untouched.
    ///
    /// On the certified κ-loop fast path the design coordinate ψ does NOT move
    /// the rows we re-stream — the n-free `PsiGramTensor` serves `XᵀWX(ψ)/XᵀWz(ψ)`
    /// — but for a spatial smooth ψ ALSO moves the penalty matrix `S(ψ)` (the
    /// Duchon/Matérn Hilbert scale is built as a function of the length scale).
    /// `reset_surface` is the only place the canonical penalty surface
    /// (`reparam_invariant` / `sparse_penalty_block_count`)
    /// is rebuilt, and the fast path skips it — so without this the inner solve
    /// would pair `XᵀWX(ψ_new)` with the STALE `S(ψ_old)` and converge to the
    /// wrong β̂ / κ-optimum. This re-keys `S(ψ_new)` from the supplied canonical
    /// penalties (a k×k object built from the basis centers, not the data rows,
    /// so the refresh stays n-free) and re-runs exactly the two k-space penalty
    /// derivations `reset_surface` runs — nothing design- or n-shaped.
    ///
    /// It does NOT touch `self.x`, the Gaussian-fixed Gram cache, or the
    /// conditioned-frame ψ-gram derivative: those are re-keyed to ψ_new by the
    /// tensor lane independently. It DOES invalidate the eval/factor/PIRLS caches
    /// (the penalized Hessian `H_λ = QsᵀXᵀWXQs + S(ψ)` changed), so the next inner
    /// solve refactors against the correct penalty.
    pub(crate) fn refresh_canonical_penalty_surface(
        &mut self,
        canonical_penalties: Arc<Vec<gam_terms::construction::CanonicalPenalty>>,
        nullspace_dims: Vec<usize>,
    ) -> Result<(), EstimationError> {
        if canonical_penalties.len() != self.canonical_penalties.len() {
            crate::bail_invalid_estim!(
                "refresh_canonical_penalty_surface: penalty count changed ({} → {}) — the \
                 fast path requires a fixed penalty topology",
                self.canonical_penalties.len(),
                canonical_penalties.len()
            );
        }
        if nullspace_dims.len() != canonical_penalties.len() {
            crate::bail_invalid_estim!(
                "refresh_canonical_penalty_surface: nullspace_dims length {} does not match \
                 penalties {}",
                nullspace_dims.len(),
                canonical_penalties.len()
            );
        }
        let p = self.p;
        let reparam_invariant =
            precompute_reparam_invariant_from_canonical(&canonical_penalties, p)?;
        let sparse_penalty_block_count =
            sparse_penalty_block_count_from_canonical(canonical_penalties.as_ref(), p)?;

        self.canonical_penalties = canonical_penalties;
        self.reparam_invariant = reparam_invariant;
        self.sparse_penalty_block_count = sparse_penalty_block_count;
        self.nullspace_dims = nullspace_dims;
        // The penalized Hessian / logdet depend on S(ψ); a new penalty
        // invalidates every memoized factorization and eval. The design-keyed
        // Gaussian Gram cache and its ψ-derivative are NOT cleared here: those
        // are re-keyed to ψ_new by the tensor lane (`install_psi_gram_statistics`).
        self.cache_manager.clear_eval_and_factor_caches();
        self.cache_manager
            .pirls_cache
            .write()
            .expect("PIRLS result cache lock poisoned")
            .clear();
        Ok(())
    }

    pub(crate) fn set_rho_prior(&mut self, prior: RhoPrior) {
        self.rho_prior = prior;
        *self
            .persistent_warm_start_key
            .write()
            .expect("persistent warm-start key lock poisoned") = None;
        self.persistent_warm_start_loaded
            .store(false, Ordering::Relaxed);
    }

    pub(in crate::estimate) fn set_analytic_penalty_registry_fingerprint(
        &mut self,
        fingerprint: u64,
    ) {
        if self.analytic_penalty_registry_fingerprint == fingerprint {
            return;
        }
        self.analytic_penalty_registry_fingerprint = fingerprint;
        *self
            .persistent_warm_start_key
            .write()
            .expect("persistent warm-start key lock poisoned") = None;
        self.persistent_warm_start_loaded
            .store(false, Ordering::Relaxed);
    }

    pub(crate) fn set_persistent_latent_values_fingerprint(&mut self, fingerprint: u64) {
        self.persistent_latent_values_fingerprint = Some(fingerprint);
    }

    /// Creates a sanitized cache key from rho values.
    /// Returns None if any component is NaN, in which case caching is skipped.
    /// Maps -0.0 to 0.0 to ensure consistency in caching.
    pub(crate) fn rhokey_sanitized(&self, rho: &Array1<f64>) -> Option<Vec<u64>> {
        super::rho_key::sanitized_rhokey(rho)
    }

    pub(super) fn prepare_eval_bundlewithkey(
        &self,
        rho: &Array1<f64>,
        key: Option<Vec<u64>>,
    ) -> Result<EvalShared, EstimationError> {
        self.prepare_eval_bundlewithkey_and_row_policy(rho, key, BundleRows::Observed)
    }

    /// Build the bundle at `rho`. `rows` is the row policy the caller admits:
    /// `SufficientStatistics` takes the coefficient-space Gaussian solve when
    /// the surface is eligible, and the returned bundle's `rows` records what
    /// the solve actually produced.
    fn prepare_eval_bundlewithkey_and_row_policy(
        &self,
        rho: &Array1<f64>,
        key: Option<Vec<u64>>,
        rows: BundleRows,
    ) -> Result<EvalShared, EstimationError> {
        // #1575 observability: count every genuine (cache-missing) full-n inner
        // P-IRLS solve. Callers funnel cache hits through `obtain_eval_bundle*`,
        // which only reaches here on a miss, so this counts exactly the
        // expensive solves the #1575 slowdown is measured in. Relaxed ordering
        // is sufficient — this is a monotone diagnostic counter, never read on
        // the math path.
        self.arena
            .inner_pirls_solve_count
            .fetch_add(1, Ordering::Relaxed);
        let decision = self.select_reml_geometry(rho)?;
        // #2569: since #2413 replaced the small-problem size heuristic, the
        // MEASURED penalized-Hessian density is the routing authority — but the
        // decision was observable on only one of its two outcomes. A fit that
        // routed dense logged nothing, so `penalized_hessian_too_dense` (a
        // density genuinely measured above the threshold) could not be told from
        // `design_not_sparse`, `constraints_present`,
        // `firth_bias_reduction_active` — none of
        // which measures a density at all.
        // "Which side of SPARSE_HESSIAN_MAX_DENSITY does this design land on"
        // was therefore unanswerable from a log for exactly the shapes where it
        // decides the cost. Report the decision itself, with the threshold it
        // was compared against, on BOTH branches.
        log::debug!(
            "[reml-geometry] {} {}",
            match decision.geometry {
                RemlGeometry::SparseExactSpd => "sparse_exact_spd",
                RemlGeometry::DenseSpectral => "dense_spectral",
            },
            decision.basis(),
        );
        match decision.geometry {
            RemlGeometry::SparseExactSpd => {
                match self.prepare_sparse_eval_bundlewithkey(
                    rho,
                    key.clone(),
                    rows,
                    decision.clone(),
                )? {
                    Some(bundle) => Ok(bundle),
                    None => {
                        // P-IRLS routes its own linear solve and returned its
                        // mode outside the sparse-native frame, so the sparse
                        // exact system has no coordinates to be assembled in.
                        // This is the only way the sparse builder declines. Every
                        // error it raises (an inner-solve retreat, a non-SPD
                        // factorization) propagates, so the outer loop sees it
                        // instead of a second solve on another surface (#3636).
                        //
                        // The bundle records the geometry it was BUILT with,
                        // and here that is not the routing verdict: the
                        // structural quantities still say sparse was the right
                        // route, so the label must carry the reason it was not
                        // taken (#2465).
                        let rerouted = SparseRemlDecision {
                            geometry: RemlGeometry::DenseSpectral,
                            reason: "pirls_frame_not_sparse_native",
                            ..decision
                        };
                        log::debug!("[reml-geometry] dense_spectral {}", rerouted.basis());
                        self.prepare_dense_eval_bundlewithkey(rho, key, rows, rerouted)
                    }
                }
            }
            RemlGeometry::DenseSpectral => {
                self.prepare_dense_eval_bundlewithkey(rho, key, rows, decision)
            }
        }
    }

    /// The bundle at `rho` with fitted observation rows, for consumers that
    /// read them (post-fit inference, ext-coordinate builders, EFS).
    pub(crate) fn obtain_eval_bundle(
        &self,
        rho: &Array1<f64>,
    ) -> Result<EvalShared, EstimationError> {
        let key = self.rhokey_sanitized(rho);
        if let Some(existing) = self
            .cache_manager
            .cached_eval_bundle(&key)
            .filter(|bundle| bundle.rows == BundleRows::Observed)
        {
            return Ok(existing);
        }
        let bundle = self.prepare_eval_bundlewithkey(rho, key)?;
        self.cache_manager.store_eval_bundle(bundle.clone());
        Ok(bundle)
    }

    /// The bundle at `rho` for the pure-ρ outer criterion: its value, gradient
    /// and Hessian.
    ///
    /// On an eligible fixed-design Gaussian identity surface every one of those
    /// is a function of `XᵀWX`, `XᵀW(y−offset)`, `(y−offset)ᵀW(y−offset)` and
    /// the penalties (the dispersion is profiled from the deviance, the
    /// log-likelihood is `−½·deviance`, and `∂H/∂ρ_k = λ_k S_k` because the
    /// working weights do not move), so a cache miss solves in coefficient
    /// space and an outer iteration costs no pass over the `n` rows. Any cached
    /// bundle at `rho` serves, whichever rows it carries; one built here is
    /// cached marked `SufficientStatistics`, so `obtain_eval_bundle` still
    /// realises fitted rows for the consumers that read them.
    pub(crate) fn obtain_outer_eval_bundle(
        &self,
        rho: &Array1<f64>,
    ) -> Result<EvalShared, EstimationError> {
        if !self.gaussian_fixed_cache_eligible() {
            return self.obtain_eval_bundle(rho);
        }
        let key = self.rhokey_sanitized(rho);
        if let Some(existing) = self.cache_manager.cached_eval_bundle(&key) {
            return Ok(existing);
        }
        let bundle = self.prepare_eval_bundlewithkey_and_row_policy(
            rho,
            key,
            BundleRows::SufficientStatistics,
        )?;
        self.cache_manager.store_eval_bundle(bundle.clone());
        Ok(bundle)
    }

    /// Fixes audit answer C for design-moving ext-coords: when the realized
    /// design has been rebuilt from a full outer vector `(rho, psi/z)`, the
    /// PIRLS bundle cache key must include those ext-coords rather than rho
    /// alone.
    pub(crate) fn obtain_eval_bundle_for_outer_theta(
        &self,
        rho: &Array1<f64>,
        theta: &Array1<f64>,
    ) -> Result<EvalShared, EstimationError> {
        let key = self.rhokey_sanitized(theta);
        if let Some(existing) = self
            .cache_manager
            .cached_eval_bundle(&key)
            .filter(|bundle| bundle.rows == BundleRows::Observed)
        {
            return Ok(existing);
        }
        let bundle = self.prepare_eval_bundlewithkey(rho, key)?;
        self.cache_manager.store_eval_bundle(bundle.clone());
        Ok(bundle)
    }

    pub(crate) fn objective_innerhessian(
        &self,
        rho: &Array1<f64>,
    ) -> Result<Array2<f64>, EstimationError> {
        let bundle = self.obtain_eval_bundle(rho)?;
        if let Some(sparse) = bundle.sparse_exact.as_ref() {
            let h = gam_linalg::sparse_exact::assemble_sparse_factor_h_dense(&sparse.factor)?;
            if h.nrows() != self.p || h.ncols() != self.p {
                crate::bail_invalid_estim!(
                    "sparse exact objective inner Hessian shape {}x{} != {}x{}",
                    h.nrows(),
                    h.ncols(),
                    self.p,
                    self.p
                );
            }
            return Ok(h);
        }
        Ok(bundle.h_total.as_ref().clone())
    }

    /// Whether this FIT's criterion prices the constrained Laplace term `L = ½ln|M| + C` over the
    /// feasible cone (gam#2765) instead of a determinant over the active face's free subspace.
    ///
    /// It prices the term whenever the model declares inequality rows — active or not, at
    /// profiled or fixed dispersion. Which rows are active is exactly what the criterion must
    /// stop depending on, and a term switched on at the moment a row activates would trade one
    /// jump for another; the rows' own declaration is the only thing that decides it.
    ///
    /// Coefficient lower bounds are such rows. P-IRLS merges them into the one transformed system
    /// the criterion reads (`build_transformed_lower_bound_constraints` then
    /// `merge_linear_constraints`, `crates/gam-solve/src/pirls/loop_driver.rs`), so a box-bounded
    /// fit has an active face, a face determinant and the same O(1) fall at every face change as
    /// a shape-constrained one. Reading only `linear_constraints` here left those fits on the
    /// determinant this term replaces; the predicate reads both declarations, which is the same
    /// pair `select_reml_geometry` reads when it routes a constrained fit to the dense backend.
    ///
    /// Firth bias reduction is NOT an exception, and the earlier claim that it was is retracted
    /// here. The inner objective under Firth is `E = −ℓ + ½βᵀS_λβ − Φ`, and both halves of the
    /// pair the term reads describe exactly that objective:
    /// * P-IRLS folds the Jeffreys linear-predictor score into its working response before
    ///   forming `XᵀW(η − z)`, so `PirlsResult::penalized_gradient_transformed` is
    ///   `Sβ̂ − ∇ℓ(β̂) − ∇Φ(β̂) = ∇E(β̂)`, not `Sβ̂ − ∇ℓ(β̂)` as its own doc comment reads
    ///   (`crates/gam-solve/src/pirls/gam_working_model.rs`, the `firth_bias_reduction` block);
    ///   and
    /// * the evaluation bundle subtracts the Jeffreys curvature, `h_total -= H_φ`, so the
    ///   precision is `∇²E` too ([`Self::prepare_dense_eval_bundlewithkey`]).
    /// The one Firth object that is NOT the Firth objective's is the inner-KKT envelope kernel,
    /// which is why `standard_inner_kkt_residual_transformed` still declines there (gam#1821) —
    /// and a constrained mode presents exact KKT anyway.
    ///
    /// This is the fit-level answer, decided before any inner solve, because the outer plan needs
    /// it: a criterion carrying the term is not an EFS fixed point, and at profiled dispersion it
    /// declares no outer Hessian (see [`Self::declares_analytic_outer_hessian`]). It agrees with
    /// the per-evaluation answer on every reachable fit: `select_reml_geometry` routes a declared
    /// constraint set to the dense backend by name (`constraints_present`) and nothing reroutes
    /// back, so a constrained mode is never assembled where no term is priced.
    pub(crate) fn fit_prices_constrained_laplace(&self) -> bool {
        let declares_rows = self
            .linear_constraints
            .as_ref()
            .is_some_and(|lin| lin.a.nrows() > 0);
        // A bound is a row only where it is finite, which is the same test the transformed
        // system is built under.
        let declares_bounds = self
            .coefficient_lower_bounds
            .as_ref()
            .is_some_and(|bounds| bounds.iter().any(|bound| bound.is_finite()));
        declares_rows || declares_bounds
    }

    /// [`Self::fit_prices_constrained_laplace`] at one inner mode, which additionally carries the
    /// transformed rows the term reads.
    pub(crate) fn prices_constrained_laplace(&self, pr: &PirlsResult) -> bool {
        self.fit_prices_constrained_laplace()
            && pr
                .linear_constraints_transformed
                .as_ref()
                .is_some_and(|lin| lin.a.nrows() > 0)
    }

    /// Whether this fit publishes an analytic outer Hessian to the outer plan. The plan reads
    /// this before the search starts, so a fit without one searches gradient-only rather than on
    /// an ARC route that would be handed a refusal at its first second-order request.
    ///
    /// A criterion carrying the constrained Laplace term at PROFILED dispersion publishes one too
    /// (gam#3234): `d²L` there carries the profiled scale's second-order channel,
    /// `ℓ_{i,j} = φ̂̈_ij/φ̂ − ℓ_iℓ_j` read off `d²D_p`, which the evaluator assembles beside the
    /// fixed-scale pair motions (`ProfiledConeHessianScale`).
    pub(crate) fn declares_analytic_outer_hessian(&self) -> bool {
        self.analytic_outer_hessian_enabled()
    }

    /// Whether this fit's criterion is assembled in the TRANSFORMED PIRLS frame rather than the
    /// original basis.
    ///
    /// Two constructions leave the original basis: an active face, whose free basis `Z` rotates
    /// every object into a reduced transformed subspace, and a constrained mode pricing the
    /// constrained Laplace term, which stays full-space but keeps the transformed frame its rows,
    /// bounds and mode live in (gam#2765). Every consumer that asks "are these coefficient-space
    /// columns already in the original basis?" reads this one predicate, so a fit cannot be
    /// assembled in one frame and warm-started from another.
    pub(crate) fn criterion_leaves_the_original_basis(&self, pr: &PirlsResult) -> bool {
        self.prices_constrained_laplace(pr) || self.active_constraint_free_basis(pr).is_some()
    }

    /// The free basis this fit's CRITERION is reduced onto, or `None` where it is not reduced.
    ///
    /// One rule for one decision (gam#2765): where the constrained Laplace term prices the
    /// criterion there is no face to reduce onto, and every object the criterion is assembled
    /// from — the Hessian, the penalty roots, the design the Firth operator is built on, the
    /// Tierney-Kadane correction's own evaluation basis — must read the same answer, or two of
    /// them describe different spaces.
    pub(crate) fn criterion_free_basis(&self, pr: &PirlsResult) -> Option<Array2<f64>> {
        if self.prices_constrained_laplace(pr) {
            None
        } else {
            self.active_constraint_free_basis(pr)
        }
    }

    pub(crate) fn active_constraint_free_basis(&self, pr: &PirlsResult) -> Option<Array2<f64>> {
        let lin = pr.linear_constraints_transformed.as_ref()?;
        // The active face the constrained solver and the outer KKT gate certify:
        // scaled slack `(aᵢᵀβ − bᵢ)/‖aᵢ‖` within the primal feasibility contract, on
        // unit-scaled rows (#2469).
        let face = crate::active_set::active_face(pr.beta_transformed.as_ref(), lin)?;
        if face.active_idx.is_empty() {
            return None;
        }
        // Orthonormal basis for null(A_active): the SVD's own rank band, completed by
        // pivoted Gram-Schmidt with no cutoff on an accepted residual.
        let (rank, null_basis) = crate::active_set::null_space_of_rows(&face.a_active)?;
        if rank == 0 {
            return None;
        }
        Some(null_basis)
    }

    /// Construct a `BarrierConfig` from linear inequality constraints `A β ≥ b`
    /// by extracting rows that represent simple coordinate bounds (β_j ≥ b_i).
    ///
    /// Delegates to `BarrierConfig::from_constraints`.
    pub(crate) fn barrier_config_from_constraints(
        constraints: &crate::pirls::LinearInequalityConstraints,
    ) -> Option<super::reml_outer_engine::BarrierConfig> {
        super::reml_outer_engine::BarrierConfig::from_constraints(Some(constraints))
    }

    pub(super) fn enforce_constraint_kkt(&self, pr: &PirlsResult) -> Result<(), EstimationError> {
        let Some(kkt) = pr.constraint_kkt.as_ref() else {
            return Ok(());
        };
        // On a genuinely degenerate boundary face (linearly-dependent active
        // rows), the active-row multipliers are non-unique and a strict 5e-6
        // stationarity check is unreachable by construction. The inner
        // active-set solver already certifies such iterates via its
        // `degenerate_boundary_ok` clause at the relaxed
        // `ACTIVE_SET_KKT_DEGENERATE_STATIONARITY_TOL` tolerance — without
        // matching that here, the outer startup gate would refuse a
        // legitimately converged constrained optimum. This relaxation is gated
        // strictly on `working_set_rank_deficient`; it does NOT fire for
        // `shape=concave`/`shape=convex`, whose active rows are independent
        // coordinate lower bounds `γ_j ≥ 0` (full rank). Those converge from a
        // strictly-interior cold seed (`project_point_strictly_into_feasible_cone`)
        // and are held to the strict tolerance — their cold-vs-warm cache
        // divergence (#873) was a seed problem, not a degeneracy. Primal / dual
        // / complementarity stay on their strict tolerances; only the
        // stationarity channel — the one mathematically unreachable on a
        // rank-deficient face — gets the matching relaxation.
        let stationarity_tol = if kkt.working_set_rank_deficient {
            crate::active_set::ACTIVE_SET_KKT_DEGENERATE_STATIONARITY_TOL
        } else {
            KKT_TOL_STAT
        };
        // Scale-invariant stationarity, matching the inner active-set solver's
        // own acceptance contract: the stationarity residual `‖grad − Aᵀλ‖∞` is
        // certified relative to the gradient's natural scale — the magnitude of
        // the operands whose cancellation formed it, stored on the diagnostics
        // by the solve that formed `grad` — and only relative to it. The
        // profiled-REML / least-squares gradient is O(n) in magnitude even at a
        // genuine constrained optimum (issue #879), so the residual bottoms out
        // at an absolute value (≈5.8e-5 on the n=400 #989 repro) that a fixed
        // `5e-6` bar can never meet — even though the inner solver already
        // converged on the relative ratio. Judging the ratio alone, the outer
        // gate stops on the same point the solver does instead of spuriously
        // aborting a reachable constrained optimum (issue #989), and rescaling
        // the objective by any factor leaves the verdict unchanged. `bounded()`,
        // which solves via the exact-interval path rather than this active-set
        // gate, was unaffected — hence the two documented ways to bound a
        // coefficient disagreed.
        //
        // The dual-feasibility and complementarity channels carry the same
        // gradient units (`λ` solves `g = Aᵀλ` on unit rows) and are judged in
        // the same frame. Held to a bare absolute bar they made convergence
        // depend on the response's units: `y → 1e6·y` on a monotone smooth
        // scales `g` and `λ` by 1e6 and was refused at `comp = 9.65e-5` under
        // `‖g‖∞ = 1.5e6` — a relative complementarity of 6e-11.
        let gradient_scale = kkt.gradient_scale;
        let exceeds = |residual: f64, tolerance: f64| {
            crate::active_set::exceeds_at_gradient_scale(residual, tolerance, gradient_scale)
        };
        if kkt.primal_feasibility > KKT_TOL_PRIMAL
            || exceeds(kkt.dual_feasibility, KKT_TOL_DUAL)
            || exceeds(kkt.complementarity, KKT_TOL_COMP)
            || exceeds(kkt.stationarity, stationarity_tol)
        {
            let mut worstrow_msg = String::new();
            if let Some(lin) = pr.linear_constraints_transformed.as_ref() {
                let mut worst = 0.0_f64;
                let mut worstrow = 0usize;
                for i in 0..lin.a.nrows() {
                    let slack = lin.a.row(i).dot(&pr.beta_transformed.0) - lin.b[i];
                    let viol = (-slack).max(0.0);
                    if viol > worst {
                        worst = viol;
                        worstrow = i;
                    }
                }
                if worst > 0.0 {
                    worstrow_msg = format!("; worstrow={} worstviolation={:.3e}", worstrow, worst);
                }
            }
            // A bare `stat` cannot distinguish the two ways stationarity fails,
            // and they call for opposite responses. Split the refused residual
            // by whether ANY multiplier could have closed it (#2601):
            //
            //   unreachable — orthogonal to span(A_activeᵀ). No λ removes it;
            //                 the inner solve has not converged in a FREE
            //                 direction the constraints never touch.
            //   blocked     — inside the active row space but not expressible
            //                 with λ ≥ 0; the iterate is on the wrong side of
            //                 the cone, i.e. the working face is wrong.
            //
            // Without this, `stat_rel = 1.000e0` reads as "the projector found
            // nothing" when in fact it found multipliers that were simply
            // dwarfed by a free-direction residual.
            let reachability_msg = pr
                .linear_constraints_transformed
                .as_ref()
                .and_then(|lin| {
                    crate::active_set::stationarity_residual_reachability(
                        pr.beta_transformed.as_ref(),
                        &pr.penalized_gradient_transformed,
                        lin,
                    )
                })
                .map(|(unreachable, blocked)| {
                    format!("; unreachable={unreachable:.3e} blocked={blocked:.3e}")
                })
                .unwrap_or_default();
            return Err(EstimationError::ParameterConstraintViolation(format!(
                "KKT residuals exceed tolerance: primal={:.3e}, dual={:.3e}, comp={:.3e}, stat={:.3e} (stat_rel={:.3e} vs tol={:.3e}{}; gradient_scale={:.3e}); active={}/{}{}{}{}",
                kkt.primal_feasibility,
                kkt.dual_feasibility,
                kkt.complementarity,
                kkt.stationarity,
                kkt.stationarity / gradient_scale,
                stationarity_tol,
                if kkt.working_set_rank_deficient {
                    ", degenerate face"
                } else {
                    ""
                },
                kkt.gradient_scale,
                kkt.n_active,
                kkt.n_constraints,
                worstrow_msg,
                reachability_msg,
                // A refusal is not a measurement: without this the reader cannot
                // tell `stat` from an unprojected gradient (#2601).
                kkt.cone_projection_note()
            )));
        }
        Ok(())
    }

    pub(super) fn projectwith_basis(matrix: &Array2<f64>, z: &Array2<f64>) -> Array2<f64> {
        let zt_m = gam_linalg::faer_ndarray::fast_atb(z, matrix);
        gam_linalg::faer_ndarray::fast_ab(&zt_m, z)
    }

    pub(super) fn compute_penalty_subspace(
        &self,
        e_transformed: &Array2<f64>,
    ) -> Result<PenaltySubspace, EstimationError> {
        let p = e_transformed.ncols();
        if e_transformed.nrows() == 0 || p == 0 {
            return Ok(PenaltySubspace {
                evals: Array1::zeros(p),
                rank: 0,
            });
        }
        let cached =
            self.cache_manager
                .cached_penalty_subspace(e_transformed, || {
                    let s_lambda = e_transformed.t().dot(e_transformed);
                    let (evals, _) = s_lambda
                        .eigh(Side::Lower)
                        .map_err(EstimationError::EigendecompositionFailed)?;
                    let rank = if self.canonical_penalties.is_empty() {
                        positive_penalty_rank_and_logdet(
                            evals
                                .as_slice()
                                .expect("eigh returns an owned contiguous eigenvalue Array1"),
                        )
                        .0
                    } else {
                        self.canonical_penalties
                            .iter()
                            .map(gam_terms::construction::CanonicalPenalty::rank)
                            .sum::<usize>()
                            .min(p)
                    };
                    Ok(PenaltySubspace { evals, rank })
                })?;
        Ok(PenaltySubspace {
            evals: cached.evals.clone(),
            rank: cached.rank,
        })
    }

    pub(crate) fn fixed_subspace_penalty_rank_and_logdet_from_subspace(
        &self,
        penalty_subspace: &PenaltySubspace,
    ) -> (usize, f64) {
        if penalty_subspace.rank == 0 || penalty_subspace.evals.is_empty() {
            return (0, 0.0);
        }

        if self.canonical_penalties.is_empty() {
            return positive_penalty_rank_and_logdet(
                penalty_subspace
                    .evals
                    .as_slice()
                    .expect("penalty-subspace eigenvalues are an owned contiguous Array1"),
            );
        }

        // eigh returns eigenvalues sorted ascending; the structural null
        // directions live at the bottom of the spectrum. Sum the top
        // `structural_rank` log-eigenvalues for log|S|+.
        let p = penalty_subspace.evals.len();
        let evals_slice = penalty_subspace
            .evals
            .as_slice()
            .expect("penalty-subspace eigenvalues are an owned contiguous Array1");
        let log_det: f64 = evals_slice
            .iter()
            .skip(p.saturating_sub(penalty_subspace.rank))
            .filter_map(|&ev| if ev > 0.0 { Some(ev.ln()) } else { None })
            .sum();

        (penalty_subspace.rank, log_det)
    }

    /// Intrinsic pseudo-logdet of the penalized Hessian `H_pen = X'WX + Sλ
    /// (− H_φ)` over its own identified subspace `range(H_pen)`, together with
    /// the matching trace kernel `H_pen⁺` in spectral form: `u_s` holds the
    /// kept eigenvectors `U_H` (σ above the pseudo-determinant threshold) and
    /// `h_proj_inverse = diag(1/σ_a)`, so the [`PenaltySubspaceTrace`]
    /// identities reproduce exactly `tr(H_pen⁺ · A)` for ANY drift `A`.
    ///
    /// ## Why the identified quotient, not range(Sλ) (#901)
    ///
    /// The previous realization projected onto `range(Sλ)`: value
    /// `log|U_Sᵀ H U_S|₊` with kernel `(U_Sᵀ H U_S)⁻¹`. That is the wrong
    /// object. Split `H` over `range(S) ⊕ ker(S)` as `[[A, B], [Bᵀ, C]]`:
    /// the projected logdet is `log det A`, while the determinant on the
    /// identified quotient is `log det A + log det(C − BᵀA⁻¹B)`. The dropped
    /// Schur term is the curvature of likelihood-identified but penalty-null
    /// directions (the unpenalized trend/intercept block), and for non-Gaussian
    /// families it is θ-dependent through the GLM weights `W(β̂(θ))` — so both
    /// the projected VALUE and every ρ/ψ trace built on the projected kernel
    /// were genuinely wrong, not numerically noisy (sign-flipped ρ-gradients
    /// and ~1e5 κ-gradient blow-ups in the iso-κ Duchon FD drivers). Gaussian
    /// identity passes only because `c ≡ 0` keeps this path uninstalled.
    ///
    /// The correct LAML determinant term (mgcv's generalized determinant, and
    /// the dual of the #752 fix which moved the BMS joint path to
    /// `range(H+Sλ)`) is the intrinsic pseudo-logdet
    ///
    /// ```text
    ///   ½ log|H_pen|₊ = ½ Σ_{σ_a > thr} log σ_a ,
    /// ```
    ///
    /// dropping only the truly unidentified directions `ker(H_pen) =
    /// ker(X'WX) ∩ ker(Sλ)` — exactly the directions `½ log|Sλ|₊` also omits,
    /// keeping the LAML ratio consistent.
    ///
    /// ## Why one spectral kernel serves ρ AND ψ (moving subspaces included)
    ///
    /// On a constant-rank stratum the first derivative of a pseudo-logdet
    /// along ANY symmetric drift `Ḣ` is
    ///
    /// ```text
    ///   d log|H|₊ [Ḣ] = tr(H⁺ · Ḣ)
    /// ```
    ///
    /// — first-order eigenvector motion cancels (`u̇_aᵀ H u_a + u_aᵀ H u̇_a =
    /// 2 σ_a u_aᵀ u̇_a = 0` by normalization), so there is NO moving-subspace
    /// correction term to track. This is what kills the ψ = log κ bug class:
    /// `range(Sλ(ψ))` rotates with ψ and the old fixed-`U_S` kernel dropped
    /// the `dU_S/dψ` term that finite differences capture; `range(H_pen)` as
    /// the intrinsic spectral object needs no external basis bookkeeping at
    /// all. Likewise the GLM IFT correction `D_β H[v] = X' diag(c ⊙ X v) X`,
    /// which leaks onto `null(Sλ)` (intercept column), is now traced against
    /// the SAME object whose logdet the cost reports — value and gradient are
    /// one spectral decomposition and cannot drift apart (the structural cure
    /// for the objective↔gradient desync class, #752/#748/#808).
    ///
    /// Rank-change points (an eigenvalue crossing the threshold) are genuine
    /// non-differentiability points of the criterion; the domain is a union
    /// of constant-rank strata and FD probes are only meaningful within one.
    /// `penalty_rank` is `rank(S_λ)` in the same basis as `h_total`, and it is
    /// what stops this pseudo-logdet from being a discontinuous function of ρ
    /// (#2748).
    ///
    /// `H_pen = XᵀWX + S_λ` with both terms PSD, so `vᵀH v ≥ vᵀS_λ v` and
    /// therefore `null(H_pen) ⊆ null(S_λ)`: the Hessian can have AT MOST the
    /// penalty's nullity, whatever any magnitude threshold on its spectrum
    /// says. Dropping more directions than that is provably wrong, and it is a
    /// jump of `ln σ` in the criterion the outer search descends.
    ///
    /// It was firing. On `haberman_5yr` fold 4 the model is FULL rank
    /// (`penalty_rank = p = 34`, `nullspace_dim = 0`), the outer search railed
    /// two penalties (`λ = 1.5e12` and `1.06e13`) so `max|σ| = 7.48e12`, and
    /// the relative threshold `100·p·ε·max|σ|` became `5.64` — landing on a
    /// GENUINE curvature direction at `σ ≈ 5.6`, three thousand times the
    /// eigensolver's own noise. Crossing it moved the criterion by
    /// `½·ln 5.6 = 0.86` for a `Δρ` of `3e-4`, against `|g| = 3.3`: the base
    /// point sat on the low side of the jump and no trial point could beat it,
    /// so the fit died with `StepSizeTooSmall after 50 attempt(s)`.
    ///
    /// The band still identifies the null space where one exists — the bound
    /// only refuses to let it claim MORE nullity than the penalty structurally
    /// has, which for a full-rank model means the pseudo-logdet is the full
    /// logdet at every ρ, and `C∞` again. The band is now H's own rounding band
    /// `p·ε·‖H‖₂` ([`DenseSpectralOperator::identified_rank`], #2901 V22), the
    /// one the PIRLS minimum-norm solve and the criterion's operator use.
    ///
    /// It reads an eigensystem the caller already holds, so post-fit inference
    /// summarizes the fit on the subspace the criterion scored it on.
    ///
    /// [`DenseSpectralOperator::identified_rank`]: super::reml_outer_engine::DenseSpectralOperator::identified_rank
    pub(crate) fn intrinsic_hessian_pseudo_logdet_parts_from_eigensystem(
        h_evals: &[f64],
        h_evecs: &Array2<f64>,
        penalty_rank: usize,
    ) -> Result<(f64, Option<super::reml_outer_engine::PenaltySubspaceTrace>), EstimationError>
    {
        let p = h_evals.len();
        if p == 0 {
            return Ok((0.0, None));
        }
        if h_evecs.dim() != (p, p) {
            crate::bail_invalid_estim!(
                "intrinsic_hessian_pseudo_logdet_parts: {p} eigenvalues against a {}x{} eigenvector matrix",
                h_evecs.nrows(),
                h_evecs.ncols()
            );
        }
        // The kept set is the top `identified_rank` eigenvalues: those above H's
        // rounding band, and never fewer than the penalty's own rank, because
        // `null(H_pen) ⊆ null(S_λ)` (#2748). The rank rule has one definition,
        // shared with the criterion's operator.
        let rank = super::reml_outer_engine::DenseSpectralOperator::identified_rank(
            h_evals,
            penalty_rank,
        );
        let mut order: Vec<usize> = (0..p).collect();
        order.sort_by(|&a, &b| h_evals[b].total_cmp(&h_evals[a]));
        let mut kept: Vec<usize> = order.into_iter().take(rank).collect();
        kept.sort_unstable();
        if kept.is_empty() {
            // No positive curvature anywhere: nothing identified, nothing to
            // correct — mirrors the structurally-null-penalty contract.
            return Ok((0.0, None));
        }
        // Rank-guarded full log|H| (#1426 part A). When EVERY eigenvalue clears
        // the rounding band, H is full rank: there is no genuinely-null
        // direction, so the pseudo-logdet is *identically* the full logdet
        // `Σ_j ln μ_j`, and the LAML determinant pair `½(log|H| − log|S|₊)`
        // never orphans a small-but-real H direction that the penalty side
        // keeps — the #1426 Occam-pair-inversion hazard. Only in the genuinely
        // rank-deficient case, `kept.len() < p`, is the sum restricted to the
        // kept set, which drops the (p − rank)·ln ε divergence over true-null
        // directions (#901).
        let log_det = if kept.len() == p {
            h_evals.iter().map(|&s| s.ln()).sum()
        } else {
            kept.iter().map(|&j| h_evals[j].ln()).sum()
        };

        // Spectral form of H_pen⁺: U_H (p × r) and diag(1/σ). In this basis
        // `h_proj_inverse = (U_Hᵀ H U_H)⁻¹ = diag(1/σ)` EXACTLY, so the two
        // historical readings of the kernel ("projected inverse" vs "range
        // block of the full pseudo-inverse") coincide and every
        // `PenaltySubspaceTrace` consumer — drift traces, the IFT
        // `bilinear_pseudo_inverse` cost correction, KKT-residual reduction,
        // projected leverages — operates on the one true `H_pen⁺`.
        let r = kept.len();
        let mut u_s = Array2::<f64>::zeros((p, r));
        let mut h_proj_inverse = Array2::<f64>::zeros((r, r));
        for (out_col, &src_col) in kept.iter().enumerate() {
            for row in 0..p {
                u_s[[row, out_col]] = h_evecs[[row, src_col]];
            }
            h_proj_inverse[[out_col, out_col]] = 1.0 / h_evals[src_col];
        }
        // The eigenpairs the kernel drops, from the same decomposition: its derivative couples
        // them to the kept ones (`PenaltySubspaceTrace::pseudo_inverse_rotation`).
        let dropped: Vec<usize> = (0..p).filter(|index| !kept.contains(index)).collect();
        let mut dropped_basis = Array2::<f64>::zeros((p, dropped.len()));
        let mut dropped_eigenvalues = Array1::<f64>::zeros(dropped.len());
        for (out_col, &src_col) in dropped.iter().enumerate() {
            for row in 0..p {
                dropped_basis[[row, out_col]] = h_evecs[[row, src_col]];
            }
            dropped_eigenvalues[out_col] = h_evals[src_col];
        }

        Ok((
            log_det,
            Some(super::reml_outer_engine::PenaltySubspaceTrace {
                u_s,
                h_proj_inverse,
                dropped_basis,
                dropped_eigenvalues,
                // Filled by the caller: only it holds the operator's own
                // `logdet()` that this pseudo-determinant replaces (#2765).
                logdet_correction: 0.0,
            }),
        ))
    }

    pub(super) fn updatewarm_start_from(&self, pr: &PirlsResult) {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return;
        }
        match pr.status {
            pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum => {
                self.update_flat_glm_first_step_gram_from(pr);
                let frame_was_original = matches!(
                    pr.coordinate_frame,
                    pirls::PirlsCoordinateFrame::OriginalSparseNative
                );
                let beta_original = match pr.coordinate_frame {
                    pirls::PirlsCoordinateFrame::OriginalSparseNative => {
                        pr.beta_transformed.as_ref().clone()
                    }
                    pirls::PirlsCoordinateFrame::TransformedQs => {
                        pr.reparam_result.qs.dot(pr.beta_transformed.as_ref())
                    }
                };
                // Shift the (ρ, β) history one step before storing the new
                // pair, so the previous-pair slot always holds the
                // pre-most-recent solve. Used by
                // `predict_warm_start_beta_with_source` for tangent-line
                // extrapolation across outer iterations.
                {
                    let mut prev_beta_w = self
                        .prev_warm_start_beta
                        .write()
                        .expect("previous warm-start beta lock poisoned");
                    let mut prev_rho_w = self
                        .prev_warm_start_rho
                        .write()
                        .expect("previous warm-start rho lock poisoned");
                    let mut cur_beta_w = self
                        .warm_start_beta
                        .write()
                        .expect("warm-start beta lock poisoned");
                    let mut cur_rho_w = self
                        .warm_start_rho
                        .write()
                        .expect("warm-start rho lock poisoned");
                    *prev_beta_w = cur_beta_w.take();
                    *prev_rho_w = cur_rho_w.take();
                    cur_beta_w.replace(Coefficients::new(beta_original.clone()));
                }
                // IFT warm-start cache: stash β / H_pen / qs from this
                // solve so the next outer iter's predictor can apply
                // `dβ/dρ_k = -H^{-1}(e^{ρ_k} S_k β)` directly. ρ is
                // populated by `record_warm_start_rho` immediately
                // after this call returns; until then the slot holds
                // an empty `rho` placeholder that the predictor
                // detects and skips.
                // Precompute the per-penalty `S_k · β_cur` block-local
                // mat-vecs once at cache-write time so the IFT
                // predictor's per-call rhs construction skips the
                // `O(block²)` mat-vec on every penalty. At large-scale
                // CTN this saves a few ms per predict call; combined
                // with the H_pen factor cache (commit ec18559d) the
                // predictor's per-call work is now dominated by the
                // back-solve plus the `O(p)` rhs accumulation.
                let lambda_s_beta_blocks: Option<Vec<ndarray::Array1<f64>>> = {
                    // Parallelize across penalties: each `S_k · β_cur`
                    // mat-vec is independent of the others. At large-scale-
                    // scale CTN with p ≈ several thousand and ~10
                    // penalties, the serial precompute is ~250M flops
                    // per cache write — repeated 5-10× per fit as the
                    // outer optimizer accepts new ρ. Parallelizing
                    // across rayon's thread pool brings this down to
                    // (~250M / cores) flops per write, eliminating
                    // the precompute as a meaningful large-scale
                    // serial cost.
                    use rayon::prelude::*;
                    let blocks: Vec<ndarray::Array1<f64>> = self
                        .canonical_penalties
                        .par_iter()
                        .map(|cp| {
                            let r = &cp.col_range;
                            let beta_block = beta_original.slice(s![r.start..r.end]);
                            cp.local.dot(&beta_block)
                        })
                        .collect();
                    if blocks.is_empty() {
                        None
                    } else {
                        Some(blocks)
                    }
                };
                {
                    let mut cache_w = self
                        .ift_warm_start_cache
                        .write()
                        .expect("IFT warm-start cache lock poisoned");
                    cache_w.replace(super::IftWarmStartCache {
                        beta_original,
                        rho: ndarray::Array1::zeros(0),
                        penalized_hessian_transformed: pr.penalized_hessian_transformed.clone(),
                        qs: pr.reparam_result.qs.clone(),
                        frame_was_original,
                        lambda_s_beta_blocks,
                    });
                }
                // The factor cache holds the Cholesky of the PREVIOUS
                // H_pen; replacing the IFT cache invalidates it. Drop
                // here so the next predict call lazily refactors the
                // new H_pen and stashes the new factor.
                self.ift_cached_factor
                    .write()
                    .expect("IFT cached factor lock poisoned")
                    .take();
                self.clear_ift_mode_response_cache();
            }
            _ => {
                // On a failed solve, drop both the current pair AND the
                // history — the tangent prediction would be misleading.
                // Adaptive signals are wiped by `execute_pirls_if_needed`'s
                // failure branch (where `pirls_result.iteration` is
                // available for the schedule's geometric backoff
                // accounting), so we only clear predictor state here.
                self.clear_warm_start_predictor_state();
            }
        }
    }

    fn update_flat_glm_first_step_gram_from(&self, pr: &PirlsResult) {
        if self.config.firth_bias_reduction
            || matches!(
                reml_spec(&self.config.likelihood).response,
                ResponseFamily::Gaussian
            )
            || pr.cache_compacted
            || pr.reparam_result.s_transformed.nrows() != pr.penalized_hessian_transformed.nrows()
            || pr.reparam_result.s_transformed.ncols() != pr.penalized_hessian_transformed.ncols()
        {
            *self
                .flat_glm_first_step_gram
                .write()
                .expect("flat-GLM first-step Gram cache lock poisoned") = None;
            return;
        }

        let mut gram_transformed = pr.penalized_hessian_transformed.to_dense();
        gram_transformed -= &pr.reparam_result.s_transformed;
        gam_linalg::matrix::symmetrize_in_place(&mut gram_transformed);

        let mut gram_original = match pr.coordinate_frame {
            pirls::PirlsCoordinateFrame::OriginalSparseNative => gram_transformed,
            pirls::PirlsCoordinateFrame::TransformedQs => {
                let left =
                    gam_linalg::faer_ndarray::fast_ab(&pr.reparam_result.qs, &gram_transformed);
                gam_linalg::faer_ndarray::fast_ab(&left, &pr.reparam_result.qs.t().to_owned())
            }
        };
        gam_linalg::matrix::symmetrize_in_place(&mut gram_original);
        if gram_original.nrows() == self.p
            && gram_original.ncols() == self.p
            && gram_original.iter().all(|value| value.is_finite())
        {
            // The cache entry can outlive the current outer trial, so its
            // dense bytes must be charged on the joint ledger for exactly the
            // entry's lifetime. A refusal under joint memory pressure skips
            // caching — the warm-started trial then restreams the Gram, which
            // is the memory-safe fallback this cache only accelerates.
            let governor = gam_runtime::resource::MemoryGovernor::global();
            *self
                .flat_glm_first_step_gram
                .write()
                .expect("flat-GLM first-step Gram cache lock poisoned") = governor
                .try_reserve_dense_f64(self.p, self.p, "reml::flat_glm_first_step_gram")
                .ok()
                .map(|reservation| reservation.bind(Arc::new(gram_original)));
        } else {
            *self
                .flat_glm_first_step_gram
                .write()
                .expect("flat-GLM first-step Gram cache lock poisoned") = None;
        }
    }

    /// Record the ρ at which the most recent successful warm-start β was
    /// obtained. Called immediately after `updatewarm_start_from` succeeds
    /// (the caller knows the ρ that produced the inner solve).
    pub(super) fn record_warm_start_rho(&self, rho: &Array1<f64>) {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return;
        }
        self.warm_start_rho
            .write()
            .expect("warm-start rho lock poisoned")
            .replace(rho.to_owned());
        // Stamp the IFT cache's ρ slot so the predictor can compute
        // Δρ = ρ_new − ρ_cache. Skipped if the slot was cleared in
        // between (e.g. a concurrent failure path); the predictor will
        // see an empty `rho` (length 0) and fall back to the
        // tangent-line / flat warm-start path.
        if let Some(cache) = self
            .ift_warm_start_cache
            .write()
            .expect("IFT warm-start cache lock poisoned")
            .as_mut()
        {
            cache.rho = rho.to_owned();
        }
    }

    /// Outer-loop [`gam_runtime::warm_start::Session`] for this fit, derived from the
    /// same realized-fit-context key as the inner beta record. Disjoint
    /// keyspace, so inner and outer payloads don't collide.
    ///
    /// Returns `None` unless the caller supplied an explicit store root.
    pub(crate) fn outer_cache_session(
        &self,
    ) -> Option<std::sync::Arc<gam_runtime::warm_start::Session>> {
        let store = self.persistent_warm_start_store()?;
        let key = self.persistent_warm_start_cache_key()?;
        crate::persistent_warm_start::open_outer_session(store, &key)
    }

    pub(crate) fn attach_persistent_warm_start_store(
        &self,
        store: gam_runtime::warm_start::ConfiguredWarmStartStore,
    ) {
        self.persistent_warm_start_store
            .set(store)
            .expect("persistent warm-start store may be attached only once");
    }

    pub(crate) fn persistent_warm_start_store(
        &self,
    ) -> Option<&gam_runtime::warm_start::ConfiguredWarmStartStore> {
        if !self.warm_start_enabled.load(Ordering::Relaxed)
            || self
                .persistent_warm_start_store_suppression
                .load(Ordering::Relaxed)
                > 0
        {
            return None;
        }
        self.persistent_warm_start_store.get()
    }

    pub(crate) fn persistent_warm_start_cache_key(&self) -> Option<String> {
        if let Some(key) = self
            .persistent_warm_start_key
            .read()
            .expect("persistent warm-start key lock poisoned")
            .clone()
        {
            return Some(key);
        }
        let mut hasher = Fingerprinter::new();
        hasher.write_str("gamfit-persistent-warm-start-v2");
        // Use the cache schema tag (NOT CARGO_PKG_VERSION) so routine
        // library version bumps don't invalidate users' on-disk
        // warm-start caches.
        hasher.write_str(&crate::persistent_warm_start::cache_schema_tag());
        hasher.write_usize(self.y.len());
        hasher.write_usize(self.p);
        hasher.write_str(&format!("{:?}", self.config.likelihood));
        hasher.write_str(&format!("{:?}", self.config.link_kind));
        hasher.write_f64(self.config.pirls_convergence_tolerance);
        hasher.write_f64(self.config.reml_convergence_tolerance);
        hasher.write_usize(self.config.max_iterations);
        hasher.write_bool(self.config.firth_bias_reduction);
        hasher.write_str(&format!("{:?}", self.runtime_mixture_link_state));
        hasher.write_str(&format!("{:?}", self.runtime_sas_link_state));
        hasher.write_str(&format!("{:?}", self.rho_prior));

        hash_array_view(&mut hasher, self.y);
        hash_array_view(&mut hasher, self.weights);
        hash_array_view(&mut hasher, self.offset.view());
        if hash_design_matrix(&mut hasher, &self.x).is_err() {
            return None;
        }
        hash_canonical_penalties(&mut hasher, self.canonical_penalties.as_ref());
        // Analytic penalties alter the realized fit even when X and canonical S match.
        hasher.write_u64(self.analytic_penalty_registry_fingerprint);
        hasher.write_usize(self.nullspace_dims.len());
        for &dim in &self.nullspace_dims {
            hasher.write_usize(dim);
        }
        match self.coefficient_lower_bounds.as_ref() {
            Some(bounds) => {
                hasher.write_bool(true);
                hash_array_view(&mut hasher, bounds.view());
            }
            None => hasher.write_bool(false),
        }
        match self.linear_constraints.as_ref() {
            Some(constraints) => {
                hasher.write_bool(true);
                hash_array2(&mut hasher, &constraints.a);
                hash_array_view(&mut hasher, constraints.b.view());
            }
            None => hasher.write_bool(false),
        }
        let key = hasher.finish_hex();
        self.persistent_warm_start_key
            .write()
            .expect("persistent warm-start key lock poisoned")
            .replace(key.clone());
        Some(key)
    }

    pub(crate) fn persistent_latent_values_cache_key(&self) -> Option<String> {
        let latent_fingerprint = self.persistent_latent_values_fingerprint?;
        self.persistent_warm_start_cache_key()
            .map(|key| format!("persistent-latent-values-v2:{key}:{latent_fingerprint:016x}"))
    }

    pub(crate) fn load_persistent_latent_values(
        &self,
        n_obs: usize,
        latent_dim: usize,
    ) -> Option<Array2<f64>> {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return None;
        }
        let key = self.persistent_latent_values_cache_key()?;
        self.persistent_latent_values_cache
            .write()
            .expect("persistent latent-values cache lock poisoned")
            .lookup(&key, n_obs, latent_dim)
    }

    pub(crate) fn store_persistent_latent_values(&self, values: &Array2<f64>) {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return;
        }
        let Some(key) = self.persistent_latent_values_cache_key() else {
            return;
        };
        self.persistent_latent_values_cache
            .write()
            .expect("persistent latent-values cache lock poisoned")
            .insert(key, values.clone());
    }

    pub(crate) fn load_persistent_warm_start_once(&self) {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return;
        }
        let Some(store) = self.persistent_warm_start_store() else {
            return;
        };
        if self
            .persistent_warm_start_loaded
            .swap(true, Ordering::Relaxed)
        {
            return;
        }
        if self
            .warm_start_beta
            .read()
            .expect("warm-start beta lock poisoned")
            .is_some()
        {
            return;
        }
        let Some(key) = self.persistent_warm_start_cache_key() else {
            return;
        };
        let Some(record) = load_record(store, &key) else {
            return;
        };
        if !record.is_compatible(&key, self.y.len(), self.p) {
            return;
        }
        let rho_len = record.rho.len();
        if rho_len != self.canonical_penalties.len() {
            return;
        }
        {
            self.warm_start_beta
                .write()
                .expect("warm-start beta lock poisoned")
                .replace(Coefficients::new(Array1::from_vec(record.beta)));
            self.warm_start_rho
                .write()
                .expect("warm-start rho lock poisoned")
                .replace(Array1::from_vec(record.rho));
            *self
                .prev_warm_start_beta
                .write()
                .expect("previous warm-start beta lock poisoned") = record
                .prev_beta
                .map(|beta| Coefficients::new(Array1::from_vec(beta)));
            *self
                .prev_warm_start_rho
                .write()
                .expect("previous warm-start rho lock poisoned") =
                record.prev_rho.map(Array1::from_vec);
        }
        self.last_inner_iters
            .store(record.last_inner_iters, Ordering::Relaxed);
        self.last_inner_converged
            .store(record.last_inner_converged, Ordering::Relaxed);
        self.last_pirls_lm_lambda.store(
            record
                .last_pirls_lm_lambda
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(f64::to_bits)
                .unwrap_or(0),
            Ordering::Relaxed,
        );
        self.last_ift_prediction_residual.store(
            finite_nonnegative_bits_or_no_signal(record.last_ift_prediction_residual),
            Ordering::Relaxed,
        );
        log::debug!("[warm-start-cache] restored persistent warm start key={key}");
    }

    pub(crate) fn store_persistent_warm_start(&self) {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return;
        }
        let Some(store) = self.persistent_warm_start_store() else {
            return;
        };
        // Disk persistence is a process-recovery checkpoint, not part of the
        // REML objective. The in-memory warm start is updated on every
        // successful PIRLS solve above; writing JSON/bin records here on every
        // outer trial puts filesystem eviction scans directly in the optimizer
        // hot loop. Checkpoint sparsely so long fits remain recoverable while
        // ordinary fits and posterior probes stay CPU-bound.
        let eval_count = *self
            .arena
            .cost_eval_count
            .read()
            .expect("arena cost-eval counter lock poisoned");
        if eval_count % 1024 != 0 {
            return;
        }
        let Some(key) = self.persistent_warm_start_cache_key() else {
            return;
        };
        let Some(beta) = self
            .warm_start_beta
            .read()
            .expect("warm-start beta lock poisoned")
            .as_ref()
            .cloned()
        else {
            return;
        };
        let rho_opt: Option<Array1<f64>> = self
            .warm_start_rho
            .read()
            .expect("warm-start rho lock poisoned")
            .clone();
        let Some(rho) = rho_opt else {
            return;
        };
        if beta.0.len() != self.p || rho.len() != self.canonical_penalties.len() {
            return;
        }
        let mut record = PersistentWarmStartRecord::new(key, self.y.len(), self.p);
        record.updated_unix_secs = record.created_unix_secs;
        record.rho = rho.to_vec();
        record.beta = beta.0.to_vec();
        record.prev_rho = self
            .prev_warm_start_rho
            .read()
            .expect("previous warm-start rho lock poisoned")
            .as_ref()
            .map(|rho: &Array1<f64>| rho.to_vec());
        record.prev_beta = self
            .prev_warm_start_beta
            .read()
            .expect("previous warm-start beta lock poisoned")
            .as_ref()
            .map(|coefficients| coefficients.0.to_vec());
        record.last_inner_iters = self.last_inner_iters.load(Ordering::Relaxed);
        record.last_inner_converged = self.last_inner_converged.load(Ordering::Relaxed);
        record.last_pirls_lm_lambda =
            finite_positive_from_bits(self.last_pirls_lm_lambda.load(Ordering::Relaxed));
        record.last_ift_prediction_residual =
            finite_nonnegative_from_bits(self.last_ift_prediction_residual.load(Ordering::Relaxed));
        store_record(store, &record);
    }

    /// Run one canonical computation without consulting or mutating the
    /// configured cross-process store, then restore the caller's capability.
    ///
    /// This scopes both reads and writes. It is used by posterior probes and by
    /// design-moving nuisance anchors whose result must be independent of cache
    /// history.
    pub(crate) fn without_persistent_warm_start_store<T>(&self, f: impl FnOnce() -> T) -> T {
        struct StoreSuppressionGuard<'a>(&'a AtomicUsize);
        impl Drop for StoreSuppressionGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }

        self.persistent_warm_start_store_suppression
            .fetch_add(1, Ordering::Relaxed);
        let guard = StoreSuppressionGuard(&self.persistent_warm_start_store_suppression);
        let out = f();
        drop(guard);
        out
    }

    /// Predict β at `new_rho` via the implicit-function-theorem first-order
    /// expansion
    /// `β_predict = β_cur − Σ_k Δρ_k · H_pen^{-1} · (e^{ρ_cur_k} S_k β_cur)`,
    /// surfacing the outcome (Predicted vs Noop) so callers can map directly
    /// onto `WarmStartPredictionSource` without re-deriving noop-ness via an
    /// O(p) array comparison against the cached β.
    ///
    /// Returns `None` (caller falls back to tangent-line / flat warm-start) when:
    /// * the IFT cache is empty (no prior converged solve, or one was invalidated),
    /// * ρ has been stamped yet (length 0 — see `record_warm_start_rho`),
    /// * max |Δρ_k| reaches the IFT trust radius measured from this
    ///   predictor's last error (`WarmStartTrustState`): past it the
    ///   second-order error of the linearization exceeds the first-order
    ///   error of the flat seed,
    /// * factorization or back-solve fails / produces non-finite output.
    ///
    /// The factor is cached at `self.ift_cached_factor` and reused across
    /// successive predict calls until the IFT cache itself is replaced (a
    /// new `updatewarm_start_from`) or invalidated (failed solve, link
    /// change, surface reset). At large scale (p ≈ several thousand)
    /// the dense Cholesky is O(p³)/3 — multiple seconds per refactor —
    /// so caching saves real wall time across the typical 5-10 IFT
    /// predict calls per outer fit.
    pub(crate) fn predict_warm_start_beta_ift_with_outcome(
        &self,
        new_rho: &Array1<f64>,
    ) -> Option<(Coefficients, IftPredictionOutcome)> {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return None;
        }
        let trust_radius = self.warm_start_trust_radius(WarmStartPredictionSource::Ift);
        if self.joint_ift_cache_matches_pending_theta(new_rho) {
            return self.predict_warm_start_beta_joint_ift_with_outcome(new_rho, trust_radius);
        }
        let cache_guard = self
            .ift_warm_start_cache
            .read()
            .expect("IFT warm-start cache lock poisoned");
        let cache = cache_guard.as_ref()?;
        // Early short-circuit: detect both the no-op case (every
        // |Δρ_k| below the numerical-noise floor → predictor reduces
        // to identity) AND the large-Δρ rejection case (|Δρ| reaches
        // the measured trust radius → predictor would reject) BEFORE acquiring
        // the H_pen factor. The inner function detects both cases and
        // returns the same outcome, but only AFTER the factor cache
        // lookup — which on a miss pays a fresh O(p³)/3 Cholesky
        // (multiple seconds at large-scale p) for a prediction
        // that's about to be discarded.
        //
        // The dim-check guards mirror the inner function's so an
        // ambiguous case (rho-not-stamped, dim mismatch) falls through
        // and lets the inner function emit its precise rejection
        // marker, preserving the single-source-of-truth contract.
        let mut step = None;
        if !cache.rho.is_empty() && cache.rho.len() == new_rho.len() {
            let mut max_abs_drho = 0.0_f64;
            let mut any_non_finite = false;
            for i in 0..cache.rho.len() {
                let d = new_rho[i] - cache.rho[i];
                if !d.is_finite() {
                    any_non_finite = true;
                    max_abs_drho = f64::INFINITY;
                    break;
                }
                if d.abs() > max_abs_drho {
                    max_abs_drho = d.abs();
                }
            }
            // No-op case: every Δρ_k is exactly zero.
            if !any_non_finite && max_abs_drho == 0.0 {
                // Same NOOP marker the inner function would emit, so the
                // bench runner aggregator's count is preserved across
                // both the early-out path and the post-factor path.
                log::debug!(
                    "[IFT-NOOP] reason=all_drho_zero max_drho={:.3e} drho_dim={}",
                    max_abs_drho,
                    cache.rho.len(),
                );
                return Some((
                    Coefficients::new(cache.beta_original.clone()),
                    IftPredictionOutcome::Noop,
                ));
            }
            // Large-Δρ rejection: |Δρ| reaches the measured trust
            // radius. Same marker as the inner function emits so the
            // rejection-rate aggregator (`_IFT_REJECTED_PATTERN` in
            // runner.py) is preserved across both paths.
            if !max_abs_drho.is_finite() || trust_radius.is_some_and(|r| max_abs_drho >= r) {
                log::debug!(
                    "[IFT-REJECTED] reason=large_drho max_drho={:.3e} cap={:.3e} drho_dim={}",
                    max_abs_drho,
                    trust_radius.unwrap_or(f64::INFINITY),
                    cache.rho.len(),
                );
                return None;
            }
            step = Some(max_abs_drho);
        }
        let stage = |prediction: Option<(Coefficients, IftPredictionOutcome)>| {
            if let (Some((_, IftPredictionOutcome::Predicted)), Some(step)) = (&prediction, step) {
                self.stage_warm_start_prediction_step(WarmStartPredictionSource::Ift, step);
            }
            prediction
        };
        if let Some(rho_mode_response_cols) = self.cached_ift_rho_mode_response_cols(cache) {
            if let Some(prediction) = predict_warm_start_beta_ift_from_mode_response_cols(
                cache,
                new_rho,
                self.p,
                trust_radius,
                &rho_mode_response_cols,
            ) {
                log::debug!(
                    "[IFT-CACHE] outcome=mode_response_hit drho_dim={} p={}",
                    new_rho.len(),
                    self.p,
                );
                return stage(Some(prediction));
            }
            log::trace!(
                "[IFT-CACHE] outcome=mode_response_fallback drho_dim={} p={}",
                new_rho.len(),
                self.p,
            );
        }
        // Get the cached factor or lazily compute it. Holding the
        // ift_warm_start_cache read lock while we acquire the factor's
        // lock is safe: cache invalidation (writer) takes the cache
        // write lock first, then the factor write lock, so a reader
        // holding the cache lock prevents the writer from advancing
        // and we never observe a factor that doesn't match the cached
        // matrix.
        let factor_arc: Arc<dyn gam_linalg::matrix::FactorizedSystem> = {
            let read_guard = self
                .ift_cached_factor
                .read()
                .expect("IFT cached factor lock poisoned");
            if let Some(arc) = read_guard.as_ref() {
                // Cache hit: H_pen factor was already computed by an
                // earlier predict call at the same surface. The
                // [IFT-CACHE] marker validates that the factor cache
                // (commit ec18559d) is paying off at large scale —
                // every cache hit avoids a fresh O(p³)/3 Cholesky,
                // which is multiple seconds at p ≈ several thousand.
                log::debug!(
                    "[IFT-CACHE] outcome=hit drho_dim={} p={}",
                    new_rho.len(),
                    self.p,
                );
                Arc::clone(arc)
            } else {
                // release-early-on-purpose: upgrade from read access to write access without deadlocking.
                drop(read_guard);
                let factorize_start = std::time::Instant::now();
                // The cached PIRLS Hessian: mirrored design half, penalty Gram
                // over at most `p` rows.
                let cached_assembly = gam_linalg::roundoff::SymmetricAssembly::penalized_gram(
                    0,
                    cache.penalized_hessian_transformed.nrows(),
                );
                let cached_factor = cache
                    .penalized_hessian_transformed
                    .factorize(cached_assembly);
                let new_factor = match cached_factor {
                    Ok(f) => f,
                    Err(_) => {
                        log::debug!(
                            "[IFT-REJECTED] reason=hessian_factorize_failed_cached drho_dim={}",
                            new_rho.len(),
                        );
                        return None;
                    }
                };
                // Cache miss: paid the Cholesky once. Subsequent predict
                // calls at the same surface will hit the cache.
                log::debug!(
                    "[IFT-CACHE] outcome=miss drho_dim={} p={} elapsed={:.3}s",
                    new_rho.len(),
                    self.p,
                    factorize_start.elapsed().as_secs_f64(),
                );
                let arc: Arc<dyn gam_linalg::matrix::FactorizedSystem> = Arc::from(new_factor);
                let mut write_guard = self
                    .ift_cached_factor
                    .write()
                    .expect("IFT cached factor lock poisoned");
                // Race window: another reader may have populated the
                // slot between our drop(read_guard) and the write lock
                // acquisition. Prefer the existing entry to keep the
                // single-factor invariant and avoid tearing.
                if let Some(existing) = write_guard.as_ref() {
                    Arc::clone(existing)
                } else {
                    *write_guard = Some(Arc::clone(&arc));
                    arc
                }
            }
        };
        stage(predict_warm_start_beta_ift_inner_with_outcome(
            cache,
            self.canonical_penalties.as_ref(),
            new_rho,
            self.p,
            trust_radius,
            Some(factor_arc.as_ref()),
        ))
    }

    /// Predict β at `new_rho` together with a tag identifying which
    /// predictor produced it (IFT first-order Jacobian or tangent-line
    /// extrapolation across the last two (ρ, β) pairs). Returns `None`
    /// when no predictor can be applied — the warm-start machinery is
    /// disabled, neither cache is populated, the ρ-step direction is
    /// degenerate, or the secant position `|α + 1|` reaches the tangent
    /// trust radius measured from that predictor's last error
    /// (`WarmStartTrustState`).
    ///
    /// Callers fall back to the stored `warm_start_beta` (`β(ρ_k)` —
    /// the standard "use last β as-is" warm start) on `None`. So this
    /// is strictly an improvement: when prediction is safe, we use it;
    /// otherwise we use the existing flat warm-start. The source tag
    /// drives per-predictor quality markers (the [IFT-QUALITY] /
    /// [TANGENT-QUALITY] chain in `execute_pirls_if_needed`) so each
    /// marker is attributed correctly to the predictor that actually
    /// produced the β.
    pub(crate) fn predict_warm_start_beta_with_source(
        &self,
        new_rho: &Array1<f64>,
    ) -> Option<(Coefficients, WarmStartPredictionSource)> {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return None;
        }
        // A step staged by an earlier call belongs to a prediction that
        // never reached a converged solve; it must not be attributed to
        // this one.
        self.take_staged_warm_start_prediction_step();
        // #1082 / #1033: fixed-design non-Gaussian outer trials can reuse the
        // previous converged data-fit Gram for the next first Fisher step only
        // when the seed is exactly the previous beta. Prefer that flat seed once
        // the Gram exists; IFT/tangent predictions would change W(eta) and force
        // the dense X'WX rebuild this cache is meant to retire.
        if !self.config.firth_bias_reduction
            && !matches!(
                reml_spec(&self.config.likelihood).response,
                ResponseFamily::Gaussian
            )
            && self
                .flat_glm_first_step_gram
                .read()
                .expect("flat-GLM first-step Gram cache lock poisoned")
                .is_some()
            && let Some(cur_beta) = self
                .warm_start_beta
                .read()
                .expect("warm-start beta lock poisoned")
                .clone()
        {
            return Some((cur_beta, WarmStartPredictionSource::Flat));
        }
        // Try the IFT-based predictor first. It uses the exact first-order
        // Jacobian of β(ρ) at the cached solve and beats the tangent-line
        // predictor whenever a converged H_pen is available — which is
        // every call after the first successful PIRLS solve.
        //
        // Source disambiguation: IFT returns Some(β_cur) on noop (all
        // Δρ_k below the per-component eps floor). The tangent-line
        // path makes the same distinction explicit by tagging Flat
        // (commit 1b77588b). The IFT inner predictor exposes the
        // outcome directly via `predict_warm_start_beta_ift_with_outcome`,
        // eliminating the O(p) array-comparison-against-cached-β that
        // the prior implementation needed to re-derive noop-ness here.
        // Map outcome → source enum without further work.
        if let Some((predicted, outcome)) = self.predict_warm_start_beta_ift_with_outcome(new_rho) {
            log::trace!("[warm-start] IFT prediction accepted");
            let source = match outcome {
                IftPredictionOutcome::Predicted => WarmStartPredictionSource::Ift,
                IftPredictionOutcome::Noop => WarmStartPredictionSource::Flat,
            };
            return Some((predicted, source));
        }
        let cur_beta = self
            .warm_start_beta
            .read()
            .expect("warm-start beta lock poisoned")
            .clone()?;
        let cur_rho: Option<Array1<f64>> = self
            .warm_start_rho
            .read()
            .expect("warm-start rho lock poisoned")
            .clone();
        let prev_beta: Option<Coefficients> = self
            .prev_warm_start_beta
            .read()
            .expect("previous warm-start beta lock poisoned")
            .clone();
        let prev_rho: Option<Array1<f64>> = self
            .prev_warm_start_rho
            .read()
            .expect("previous warm-start rho lock poisoned")
            .clone();
        let (cur_rho, prev_beta, prev_rho): (Array1<f64>, Coefficients, Array1<f64>) =
            match (cur_rho, prev_beta, prev_rho) {
                (Some(cr), Some(pb), Some(pr)) => (cr, pb, pr),
                // No history yet — first call after a fresh successful
                // solve (only one (ρ, β) pair stashed). Silent fallback
                // is the right behavior; emitting a marker here would
                // just be noise on every first call.
                _ => return Some((cur_beta, WarmStartPredictionSource::Flat)),
            };
        // Dimension mismatch paths below are bug signals: state-machine
        // inconsistency between (β, ρ) cache and current state. Emit
        // structured markers so the bench runner can detect non-zero
        // counts as a regression signal. The wipe helpers from commit
        // 6f7cbfc8 should have cleared these slots before the layout
        // shifted; non-zero count indicates a missed invalidation.
        if cur_rho.len() != new_rho.len() || cur_rho.len() != prev_rho.len() {
            log::debug!(
                "[TANGENT-REJECTED] reason=rho_dim_mismatch new_rho_dim={} cur_rho_dim={} prev_rho_dim={}",
                new_rho.len(),
                cur_rho.len(),
                prev_rho.len(),
            );
            return Some((cur_beta, WarmStartPredictionSource::Flat));
        }
        if cur_beta.0.len() != prev_beta.0.len() {
            log::debug!(
                "[TANGENT-REJECTED] reason=beta_dim_mismatch cur_beta_dim={} prev_beta_dim={}",
                cur_beta.0.len(),
                prev_beta.0.len(),
            );
            return Some((cur_beta, WarmStartPredictionSource::Flat));
        }
        // d_rho = ρ_k − ρ_{k-1}; step_rho = ρ_new − ρ_k.
        // A previous ρ-step of exactly zero length is no direction the tangent
        // predictor can extrapolate along; any nonzero one is.
        let d_rho_norm_sq: f64 = cur_rho
            .iter()
            .zip(prev_rho.iter())
            .map(|(c, p)| (c - p) * (c - p))
            .sum();
        if !d_rho_norm_sq.is_finite() || d_rho_norm_sq == 0.0 {
            // Degenerate Δρ direction (the previous ρ-step had zero or
            // unfinite length). Diagnostic rather than bug: this fires
            // when the outer optimizer landed on a flat region or the
            // ρ history collapsed. Surfacing the case lets the bench
            // runner see flat-region traces.
            log::debug!(
                "[TANGENT-REJECTED] reason=degenerate_drho d_rho_norm_sq={:.3e}",
                d_rho_norm_sq,
            );
            return Some((cur_beta, WarmStartPredictionSource::Flat));
        }
        let step_dot_d: f64 = new_rho
            .iter()
            .zip(cur_rho.iter())
            .zip(prev_rho.iter())
            .map(|((n, c), p)| (n - c) * (c - p))
            .sum();
        let alpha = step_dot_d / d_rho_norm_sq;
        if !alpha.is_finite() {
            // Non-finite α (NaN or Inf). Real bug signal — the
            // numerator or denominator overflowed. Should never happen
            // if d_rho_norm_sq passed the prior finiteness check.
            log::debug!(
                "[TANGENT-REJECTED] reason=nonfinite_alpha step_dot_d={:.3e} d_rho_norm_sq={:.3e}",
                step_dot_d,
                d_rho_norm_sq,
            );
            return Some((cur_beta, WarmStartPredictionSource::Flat));
        }
        // The secant through (ρ_prev, β_prev) and (ρ_cur, β_cur) is read at
        // position 1 + α; it is the better seed while |α + 1| stays inside
        // the measured tangent trust radius (see `WarmStartTrustState`).
        // Interpolation (−1 < α < 0) and extrapolation are the same rule.
        let secant_position = (alpha + 1.0).abs();
        let trust_radius = self.warm_start_trust_radius(WarmStartPredictionSource::TangentLine);
        if trust_radius.is_some_and(|r| secant_position >= r) {
            // Emit a structured reject marker so the bench runner can
            // count tangent-line rejections alongside IFT ones.
            log::debug!(
                "[TANGENT-REJECTED] reason=alpha_beyond_trust_radius alpha={:.3e} cap={:.3e}",
                alpha,
                trust_radius.unwrap_or(f64::INFINITY),
            );
            return Some((cur_beta, WarmStartPredictionSource::Flat));
        }
        let alpha_cap = trust_radius.unwrap_or(f64::INFINITY);
        // Tangent noop short-circuit: when α is below the
        // numerical-noise floor, `c + α · (c − pp) ≈ c` to machine
        // precision and the per-coefficient mat-add is wasted work.
        // Symmetric to the IFT-NOOP path (commit d437aed1 / 52372fd5)
        // and tagged with the same `[TANGENT-NOOP]` marker so the
        // bench runner can distinguish "tangent-line ran with
        // negligible step" from "tangent-line produced a real
        // prediction" without inferring it from the alpha
        // distribution. Returns Flat source so the
        // [TANGENT-QUALITY] block in execute_pirls_if_needed
        // doesn't fire on a near-identity prediction (would
        // contaminate the residual percentile distribution with
        // ~zero residuals — same bug class as commit 52372fd5). The prediction
        // is a no-op exactly when it reproduces the current β representably.
        let mut predicted = cur_beta.0.clone();
        for ((p, c), pp) in predicted
            .iter_mut()
            .zip(cur_beta.0.iter())
            .zip(prev_beta.0.iter())
        {
            *p = c + alpha * (c - pp);
        }
        if predicted.iter().zip(cur_beta.0.iter()).all(|(p, c)| p == c) {
            log::debug!(
                "[TANGENT-NOOP] reason=prediction_equals_current alpha={:.3e}",
                alpha,
            );
            return Some((cur_beta, WarmStartPredictionSource::Flat));
        }
        if !predicted.iter().all(|v: &f64| v.is_finite()) {
            log::debug!(
                "[TANGENT-REJECTED] reason=non_finite_predicted alpha={:.3e} cap={:.3e}",
                alpha,
                alpha_cap,
            );
            return Some((cur_beta, WarmStartPredictionSource::Flat));
        }
        log::debug!(
            "[TANGENT-PREDICT] alpha={:.3e} cap={:.3e} drho_step_norm_sq={:.3e} drho_prev_norm_sq={:.3e}",
            alpha,
            alpha_cap,
            step_dot_d.abs(),
            d_rho_norm_sq,
        );
        self.stage_warm_start_prediction_step(
            WarmStartPredictionSource::TangentLine,
            secant_position,
        );
        Some((
            Coefficients::new(predicted),
            WarmStartPredictionSource::TangentLine,
        ))
    }

    pub(crate) fn setwarm_start_original_beta(&self, beta_original: Option<ArrayView1<'_, f64>>) {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return;
        }
        // Whenever an external caller substitutes the warm-start β
        // (e.g. a multi-start seed selector), every other piece of
        // warm-start state was calibrated to the OLD β at the OLD ρ
        // and is now stale: the IFT cache's H_pen and qs were assembled
        // against the old β; the cached factor is the Cholesky of the
        // OLD H_pen; the ρ pair (warm_start_rho, prev_*) was the OLD β's
        // ρ-trajectory; the LM-λ hint was the damping that worked at
        // the OLD geometry; the inner-PIRLS feedback signals reflect
        // the OLD solve's convergence behavior; the IFT residual was
        // measured against the OLD predictor.
        //
        // Without this wipe, the IFT predictor would seed PIRLS with
        // `β_new − H_old^{-1} · (e^{ρ_old_k} S_k · β_new)` — using the
        // new β as a substitute for the old β in a Jacobian
        // calibrated against the old β. That is mathematically wrong
        // and would produce arbitrary predictions, not just degraded
        // ones. Similarly the LM-λ hint would clamp to a value
        // calibrated to a curvature that no longer applies.
        //
        // Wipe everything EXCEPT `warm_start_beta` only when an external
        // caller actually supplies a replacement β. Passing `None` means the
        // caller has no new seed; preserve the current warm-start state.
        if let Some(beta) = beta_original {
            self.clear_warm_start_predictor_state();
            self.clear_warm_start_adaptive_signals();
            if beta.len() == self.p {
                if !beta.iter().all(|v: &f64| v.is_finite()) {
                    // Caller supplied a β with NaN / Inf entries — would
                    // poison the next PIRLS solve immediately. Refuse
                    // (slot remains cleared) and log so the source of
                    // the bad seed is debuggable.
                    log::debug!(
                        "[warm-start] external β setter rejected non-finite seed (len={}); slot left empty",
                        beta.len(),
                    );
                    return;
                }
                self.warm_start_beta
                    .write()
                    .expect("warm-start beta lock poisoned")
                    .replace(Coefficients::new(beta.to_owned()));
            } else {
                // Length mismatch — common bug when a caller forgets to
                // re-derive β under a basis transformation. Surface it
                // rather than silently dropping; the slot is already
                // cleared.
                log::debug!(
                    "[warm-start] external β setter rejected length mismatch: got {}, expected {}",
                    beta.len(),
                    self.p,
                );
            }
        }
    }

    pub(crate) fn current_original_basis_beta(&self) -> Option<Array1<f64>> {
        let beta_guard = self.warm_start_beta.read().ok()?;
        let beta = beta_guard.as_ref()?;
        if beta.0.len() == self.p && beta.0.iter().all(|v: &f64| v.is_finite()) {
            Some(beta.0.clone())
        } else {
            None
        }
    }

    /// The inner problem an evaluation at ρ solves and prices, besides ρ itself
    /// (#4595); see [`InnerProblemIdentity`].
    pub(crate) fn inner_problem_identity(&self) -> InnerProblemIdentity {
        let bits = |cell: &AtomicU64| cell.load(Ordering::Relaxed);
        // Each lock is taken and released on its own, never two at once.
        let decision = *self
            .block_correction_decision
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let latch = self
            .block_correction_axis_orders
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let value_band = self
            .block_correction_value_band
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .map(f64::to_bits);
        InnerProblemIdentity {
            frozen_scales: [
                bits(&self.frozen_negbin_theta),
                bits(&self.frozen_tweedie_phi),
                bits(&self.frozen_gamma_shape),
                bits(&self.frozen_beta_phi),
                bits(&self.frozen_dispersion_phi),
            ],
            mixture_link: self.runtime_mixture_link_state.clone(),
            sas_link: self.runtime_sas_link_state,
            student_t: match self.config.likelihood.student_t_parameters() {
                Some(Ok((sigma, nu))) => Some((sigma.to_bits(), nu.to_bits())),
                _ => None,
            },
            rho_prior: self.rho_prior.clone(),
            block_correction: (
                self.block_correction_admission.load(Ordering::Relaxed),
                decision,
                latch,
                value_band,
            ),
            penalties: ArcIdentity(Arc::clone(&self.canonical_penalties)),
            first_step_gram: self.glm_first_step_gram().map(ArcIdentity),
        }
    }

    pub(crate) fn reset_outer_seed_state(&self) {
        // When the inner mode is seed-independent, every inner solve, and every
        // outer evaluation built on one, is a function of its key alone, so what
        // the state already holds is what a cold restart would rebuild, bit for
        // bit: the bundle, the PIRLS LRU, the outer-eval LRU and the warm start
        // that publishes each evaluation's `inner_beta_hint` all survive.
        if !self.inner_mode_is_seed_independent() {
            // Drop what depends on the previous trajectory: a warm-started β
            // came from it, so reusing one on a restart would bit-replay the
            // prior attempt instead of solving from the new seed. A cold solve
            // of the current problem did not, and is exactly what the restart
            // would compute again at its key, so it stays (#4595).
            self.cache_manager
                .retain_seed_independent(&self.inner_problem_identity());
            // The outer is restarting from a fresh seed — the previous
            // trajectory's warm-start signals are calibrated to a different
            // ρ-path and would mislead the predictors. Wipe them so the first
            // solve at the new seed starts fully cold.
            self.clear_warm_start_predictor_state();
        }
        // The previous trajectory's adaptive signals would mislead the adaptive
        // warm-start policies of the next one.
        self.clear_warm_start_adaptive_signals();
    }

    /// Take a cached seed-independent solve at `rho` as the cold solve this
    /// state would otherwise run there (#4595), with the same effect on the
    /// state: the warm start, the ρ it was solved at, the inner-progress
    /// feedback and the damping hint are what a converged solve leaves behind,
    /// so the evaluations after it proceed exactly as after the solve itself.
    fn adopt_seed_independent_solve(&self, rho: &Array1<f64>, solved: &PirlsResult) {
        self.updatewarm_start_from(solved);
        self.record_warm_start_rho(rho);
        self.last_inner_iters
            .store(solved.iteration, Ordering::Relaxed);
        self.last_inner_converged.store(true, Ordering::Relaxed);
        if solved.final_lm_lambda.is_finite() && solved.final_lm_lambda > 0.0 {
            self.last_pirls_lm_lambda
                .store(solved.final_lm_lambda.to_bits(), Ordering::Relaxed);
        }
    }

    /// The cached outer evaluation at `rho`, if any. With no warm start held,
    /// a hit replays the cold solve this state would run at `rho` (#4595), so
    /// the solve it was built on is adopted as that solve's effect on the state
    /// ([`Self::adopt_seed_independent_solve`]).
    pub(crate) fn cached_outer_eval_at(
        &self,
        rho: &Array1<f64>,
        rho_key: &Option<Vec<u64>>,
    ) -> Result<Option<OuterEval>, EstimationError> {
        let Some(eval) = self.cache_manager.cached_outer_eval(rho_key) else {
            return Ok(None);
        };
        let no_warm_start = self
            .warm_start_beta
            .read()
            .expect("warm-start beta lock poisoned")
            .is_none();
        if no_warm_start && let Some(key) = rho_key {
            let problem = self.inner_problem_identity();
            let solved = {
                let mut cache = self
                    .cache_manager
                    .pirls_cache
                    .write()
                    .expect("PIRLS result cache lock poisoned");
                if cache.is_seed_independent_solve_of(key, &problem) {
                    cache.get(key)
                } else {
                    None
                }
            };
            if let Some(solved) = solved {
                let solved = if solved.cache_compacted {
                    let mut pirls_config = self.config.as_pirls_config();
                    pirls_config.link_kind = self.runtime_inverse_link();
                    Arc::new(solved.rehydrate_after_reml_cache(
                        self.x(),
                        self.y,
                        self.weights,
                        self.offset.view(),
                        &pirls_config.link_kind,
                    )?)
                } else {
                    solved
                };
                self.adopt_seed_independent_solve(rho, solved.as_ref());
            }
        }
        Ok(Some(eval))
    }

    /// Whether the inner mode at a key is a function of that key and the frozen
    /// state alone. An eligible Gaussian-identity fit has no inner iteration: its
    /// mode is one direct penalized least-squares solve, which no warm start or
    /// adaptive signal reaches.
    fn inner_mode_is_seed_independent(&self) -> bool {
        self.gaussian_fixed_cache_eligible()
    }

    // Accessor methods for private fields
    pub(crate) fn x(&self) -> &DesignMatrix {
        &self.x
    }

    /// Return a Gaussian-Identity `XᵀWX` / `XᵀW(y−offset)` cache when the
    /// outer-loop preconditions for the Identity short-circuit hold, building
    /// it lazily on the first call.  Returns `None` otherwise — callers must
    /// then route through the non-cached path.
    ///
    /// Preconditions: family `GaussianIdentity` + standard `Identity` link
    /// + no Firth bias reduction + no coefficient lower bounds + no linear
    /// inequality constraints.  These exactly match the gate in
    /// `solve_penalized_least_squares_implicit` so the cache is only ever
    /// consulted where it is mathematically equivalent to streaming the
    /// dense `XᵀWX` from scratch.
    /// True iff this state satisfies the static Gaussian-identity
    /// sufficient-statistic eligibility (the gate `gaussian_fixed_cache_if_eligible`
    /// applies before building or returning a cache).
    pub(crate) fn gaussian_fixed_cache_eligible(&self) -> bool {
        let spec = reml_spec(&self.config.likelihood);
        let family_ok = matches!(spec.response, ResponseFamily::Gaussian);
        let link_ok = matches!(
            self.config.link_kind,
            gam_problem::InverseLink::Standard(StandardLink::Identity)
        );
        family_ok
            && link_ok
            && !self.config.firth_bias_reduction
            && self.coefficient_lower_bounds.is_none()
            && self.linear_constraints.is_none()
    }

    /// Install an externally assembled Gaussian sufficient-statistic cache
    /// (#1033b): the certified ψ-Gram tensor assembles `XᵀWX(ψ)/XᵀWy(ψ)/yᵀWy`
    /// n-free per design-moving trial, and this hands it to the same slot the
    /// streamed builder fills, so every consumer (dense PLS fast path, sparse
    /// scatter, final accept-fit) picks it up via the read fast path.
    /// Refuses (returns false) when the state is statically ineligible or the
    /// shape disagrees with the current design — the caller then leaves the
    /// streamed path to do its usual work.
    pub(crate) fn install_gaussian_fixed_cache(
        &self,
        cache: Arc<crate::pirls::GaussianFixedCache>,
    ) -> bool {
        if !self.gaussian_fixed_cache_eligible()
            || cache.xtwx_orig.nrows() != self.p
            || cache.xtwx_orig.ncols() != self.p
            || cache.xtwy_orig.len() != self.p
        {
            return false;
        }
        *self
            .gaussian_fixed_cache
            .write()
            .expect("Gaussian fixed-design cache lock poisoned") = Some(cache);
        true
    }

    /// Install the frozen-weight first-Fisher-step data-fit Gram `XᵀWX` for the
    /// GLM design-moving ψ-sweep (#1111 / #1033 mechanism (c)). The Gram is in
    /// the conditioned (original / `x_fit`) column frame and must match the
    /// current `p`. Returns whether it was installed; a shape mismatch refuses
    /// (the GLM inner then restreams the first-iteration Gram as usual).
    ///
    /// NOT family-gated: this is the GLM lane's own slot. The caller
    /// ([`SpatialJointContext::eval_full`]) only installs it after certifying
    /// that the trial's converged working weight has not drifted past tolerance
    /// from the frozen snapshot, so the frozen-W Gram is a faithful stand-in for
    /// the trial's first-iteration `XᵀWX`.
    pub(crate) fn install_glm_first_step_gram(&self, gram: Arc<ndarray::Array2<f64>>) -> bool {
        if gram.nrows() != self.p || gram.ncols() != self.p {
            return false;
        }
        *self
            .glm_first_step_gram
            .write()
            .expect("GLM first-step Gram cache lock poisoned") = Some(gram);
        true
    }

    /// Clear any installed frozen-W GLM first-step Gram. Called per-trial before
    /// (re)installing for the current ψ, so a stale previous-ψ Gram is never
    /// consumed when the current trial is out-of-window or has drifted.
    pub(crate) fn clear_glm_first_step_gram(&self) {
        *self
            .glm_first_step_gram
            .write()
            .expect("GLM first-step Gram cache lock poisoned") = None;
    }

    /// The frozen-W GLM first-step Gram for the current in-window drift-OK trial,
    /// if installed. Consumed exactly once by the GLM inner P-IRLS first
    /// iteration; `None` keeps the streamed first-iteration Gram.
    pub(crate) fn glm_first_step_gram(&self) -> Option<Arc<ndarray::Array2<f64>>> {
        self.glm_first_step_gram
            .read()
            .expect("GLM first-step Gram cache lock poisoned")
            .as_ref()
            .map(Arc::clone)
    }

    pub(crate) fn flat_glm_first_step_gram(&self) -> Option<Arc<ndarray::Array2<f64>>> {
        self.flat_glm_first_step_gram
            .read()
            .expect("flat-GLM first-step Gram cache lock poisoned")
            .as_ref()
            .map(|governed| Arc::clone(governed.as_ref()))
    }

    /// Install the conditioned-frame exact ψ-derivative pair
    /// `(∂XᵀWX/∂ψ, ∂XᵀW(y−offset)/∂ψ)` for the single design-moving spatial
    /// hyperparameter (#1033b). Shapes must match the current `p` (k×k Gram
    /// derivative, k-vector rhs derivative) and the Gaussian-fixed cache must
    /// be eligible — the gradient lane that consumes this only fires for
    /// Gaussian-identity. Returns whether the pair was installed.
    pub(crate) fn install_gaussian_psi_gram_deriv(
        &self,
        deriv: Arc<(ndarray::Array2<f64>, ndarray::Array1<f64>)>,
    ) -> bool {
        if !self.gaussian_fixed_cache_eligible()
            || deriv.0.nrows() != self.p
            || deriv.0.ncols() != self.p
            || deriv.1.len() != self.p
        {
            return false;
        }
        *self
            .gaussian_psi_gram_deriv
            .write()
            .expect("Gaussian psi-Gram derivative cache lock poisoned") = Some(deriv);
        true
    }

    /// Clear the ψ-keyed Gaussian sufficient-statistics cache (`XᵀWX(ψ)`,
    /// `XᵀW(y−offset)(ψ)`) and its conditioned-frame ψ-derivative pair (#1033).
    ///
    /// Both slots are keyed to a SPECIFIC trial ψ from the certified ψ-Gram
    /// tensor. The slow path nulls them inside [`Self::reset_surface`], but the
    /// design-revision fast path skips `reset_surface`, so a trial that lands
    /// OFF the certified ψ-window (or otherwise cannot re-install) must clear
    /// the previous in-window ψ's Gram explicitly — otherwise the inner
    /// Gaussian PLS would read a STALE Gram keyed to the wrong ψ. With the slot
    /// cleared the inner solver restreams the exact Gram for this trial's
    /// design, as it does whenever no tensor is installed.
    pub(crate) fn clear_gaussian_fixed_cache(&self) {
        *self
            .gaussian_fixed_cache
            .write()
            .expect("Gaussian fixed-design cache lock poisoned") = None;
        *self
            .gaussian_psi_gram_deriv
            .write()
            .expect("Gaussian psi-Gram derivative cache lock poisoned") = None;
    }

    /// Clear ONLY the conditioned-frame Gaussian ψ-derivative pair (#1033),
    /// keeping the value-lane `gaussian_fixed_cache` intact. Used when a trial's
    /// ψ lies inside the certified VALUE window (so the n-free Gram is sound)
    /// but OUTSIDE the narrower certified GRADIENT sub-window: the value cache
    /// stays, but a derivative pair keyed to a prior in-sub-window ψ must be
    /// dropped so the gradient lane falls back to the exact ∂X/∂ψ slab for this
    /// trial instead of reading a stale derivative on the fast path.
    pub(crate) fn clear_gaussian_psi_gram_deriv(&self) {
        *self
            .gaussian_psi_gram_deriv
            .write()
            .expect("Gaussian psi-Gram derivative cache lock poisoned") = None;
    }

    /// Conditioned-frame exact ψ-derivative pair, when installed for the
    /// current in-window Gaussian trial (#1033b). `None` keeps the slab path.
    pub(crate) fn gaussian_psi_gram_deriv(
        &self,
    ) -> Option<Arc<(ndarray::Array2<f64>, ndarray::Array1<f64>)>> {
        self.gaussian_psi_gram_deriv
            .read()
            .expect("Gaussian psi-Gram derivative cache lock poisoned")
            .as_ref()
            .map(Arc::clone)
    }

    /// Install the conditioned-frame exact ψ-derivative pair
    /// `(∂XᵀWX/∂ψ, ∂XᵀW(y−offset)/∂ψ)` for the single design-moving spatial
    /// hyperparameter in the GLM frozen-W lane (#1033 / #1111). Shapes must
    /// match the current `p` (k×k Gram derivative, k-vector rhs derivative).
    /// NOT family-gated (the GLM lane's own slot, like `glm_first_step_gram`):
    /// the caller only installs it after `gradient_pair_if_sound` certified the
    /// trial's working weight is within `GRADIENT_WEIGHT_DRIFT_RTOL` of the
    /// frozen snapshot. Returns whether the pair was installed; a shape
    /// mismatch refuses (the gradient then keeps the exact ∂X/∂ψ slab path).
    pub(crate) fn install_glm_psi_gram_deriv(
        &self,
        deriv: Arc<(ndarray::Array2<f64>, ndarray::Array1<f64>)>,
    ) -> bool {
        if deriv.0.nrows() != self.p || deriv.0.ncols() != self.p || deriv.1.len() != self.p {
            return false;
        }
        *self
            .glm_psi_gram_deriv
            .write()
            .expect("GLM psi-Gram derivative cache lock poisoned") = Some(deriv);
        true
    }

    /// Clear any installed GLM frozen-W conditioned-frame ψ-gram derivative.
    /// Called per-trial before (re)installing for the current ψ, so a stale
    /// previous-ψ derivative is never consumed when the current trial is
    /// out-of-window or has drifted.
    pub(crate) fn clear_glm_psi_gram_deriv(&self) {
        *self
            .glm_psi_gram_deriv
            .write()
            .expect("GLM psi-Gram derivative cache lock poisoned") = None;
    }

    /// Conditioned-frame exact ψ-derivative pair for the current in-window
    /// drift-OK GLM trial, when installed (#1033 / #1111). Consumed by the GLM
    /// ψ-gradient HyperCoord to serve `a_j` / `g_j` n-free (`B_j` stays the
    /// exact slab). `None` keeps the slab path.
    pub(crate) fn glm_psi_gram_deriv(
        &self,
    ) -> Option<Arc<(ndarray::Array2<f64>, ndarray::Array1<f64>)>> {
        self.glm_psi_gram_deriv
            .read()
            .expect("GLM psi-Gram derivative cache lock poisoned")
            .as_ref()
            .map(Arc::clone)
    }

    /// Return the currently installed Gaussian sufficient-statistic cache
    /// without constructing one from `self.x`. The ψ fast path uses this to
    /// capture the exact slow-reset anchor cache, if the slow Gaussian solve
    /// already built it, while preserving the no-new-row-pass contract.
    pub(crate) fn installed_gaussian_fixed_cache(
        &self,
    ) -> Option<Arc<crate::pirls::GaussianFixedCache>> {
        self.gaussian_fixed_cache
            .read()
            .expect("Gaussian fixed-design cache lock poisoned")
            .as_ref()
            .map(Arc::clone)
    }

    /// The least-squares fit, each coefficient held by `√u` of its own curvature so that it
    /// exists at any rank. Its residual is formed over the rows, and need only be small.
    fn gaussian_reference_fit(
        &self,
        xtwx: &Array2<f64>,
        xtwy: &Array1<f64>,
    ) -> Option<crate::pirls::GaussianReferenceFit> {
        let scale = xtwx.diag().mapv(|v| if v > 0.0 { v.sqrt().recip() } else { 1.0 });
        let mut curvature =
            Array2::from_shape_fn(xtwx.dim(), |(i, j)| scale[i] * xtwx[[i, j]] * scale[j]);
        curvature.diag_mut().mapv_inplace(|v| v + gam_linalg::roundoff::UNIT_ROUNDOFF.sqrt());
        let beta = curvature.cholesky(Side::Lower).ok()?.solvevec(&(xtwy * &scale)) * &scale;
        let mut residual = self.y.to_owned();
        residual -= &self.offset;
        residual -= &gam_linalg::matrix::LinearOperator::apply(&self.x, &beta);
        let weighted = &residual * &self.weights;
        Some(crate::pirls::GaussianReferenceFit {
            score: self.x.transpose_vector_multiply(&weighted),
            weighted_rss: weighted.dot(&residual),
            beta,
        })
    }

    pub(crate) fn gaussian_fixed_cache_if_eligible(
        &self,
    ) -> Option<Arc<crate::pirls::GaussianFixedCache>> {
        // Static eligibility — these only depend on data the outer loop
        // never mutates, so the gate is correct once and stays correct.
        if !self.gaussian_fixed_cache_eligible() {
            return None;
        }
        // Fast path — already populated.
        {
            let guard = self
                .gaussian_fixed_cache
                .read()
                .expect("Gaussian fixed-design cache lock poisoned");
            if let Some(cache) = guard.as_ref() {
                return Some(Arc::clone(cache));
            }
        }
        // First-call construction. Re-check under the write lock so two
        // concurrent callers cannot both pay the O(N·p²) bill.
        let mut guard = self
            .gaussian_fixed_cache
            .write()
            .expect("Gaussian fixed-design cache lock poisoned");
        if let Some(cache) = guard.as_ref() {
            return Some(Arc::clone(cache));
        }
        let build_start = std::time::Instant::now();
        let weights_owned = self.weights.to_owned();
        // wz_minus_offset = (y - offset) elementwise; cache stores XᵀW(y−offset).
        let mut wz = self.y.to_owned();
        wz -= &self.offset;
        wz *= &weights_owned;
        let centered_weighted_y_sq = self
            .y
            .iter()
            .zip(self.offset.iter())
            .zip(weights_owned.iter())
            .map(|((&y, &offset), &w)| {
                let centered = y - offset;
                w * centered * centered
            })
            .sum::<f64>();
        let finite_weights =
            match gam_linalg::matrix::FiniteSignedWeightsView::try_from_array(&weights_owned) {
                Ok(weights) => weights,
                Err(_) => return None,
            };
        let xtwx = match gam_linalg::matrix::LinearOperator::xt_diag_x_signed_op(
            &self.x,
            finite_weights,
        ) {
            Ok(m) => m,
            Err(e) => {
                log::debug!("[gaussian-fixed-cache] disabling cache: failed to build XᵀWX: {e}");
                return None;
            }
        };
        let xtwy = self.x.transpose_vector_multiply(&wz);
        let reference = self.gaussian_reference_fit(&xtwx, &xtwy)?;
        // Build the matching sparse-path XᵀWX as well, when the design
        // exposes a sparse form. The sparse REML path rebuilds
        // H = XᵀWX + Sλ + δI per outer eval, so caching the constant
        // XᵀWX contribution lets the inner assemble skip the SpGEMM.
        let xtwx_sparse_orig = if let Some(sparse_design) = self.x.as_sparse() {
            let sparse_start = std::time::Instant::now();
            match crate::pirls::SparseXtwxPrecomputed::build(sparse_design.as_ref(), &weights_owned)
            {
                Ok(precomp) => {
                    log::debug!(
                        "[gaussian-fixed-cache] sparse XᵀWX nnz={} built in {:.3} ms",
                        precomp.xtwxvalues.len(),
                        sparse_start.elapsed().as_secs_f64() * 1e3
                    );
                    Some(Arc::new(precomp))
                }
                Err(e) => {
                    log::debug!(
                        "[gaussian-fixed-cache] sparse XᵀWX build failed; falling back: {e}"
                    );
                    None
                }
            }
        } else {
            None
        };
        let cache = Arc::new(crate::pirls::GaussianFixedCache {
            xtwx_orig: xtwx,
            xtwy_orig: xtwy,
            centered_weighted_y_sq,
            reference: Some(reference),
            row_prediction_is_stale: false,
            xtwx_sparse_orig,
            // Exact (non-stale) path: rows are freshly realised from the design,
            // so there is no shared frozen-row bundle to attach (#1868).
            frozen_rows: None,
        });
        log::debug!(
            "[gaussian-fixed-cache] built p={} n={} in {:.3} ms",
            self.p,
            self.y.len(),
            build_start.elapsed().as_secs_f64() * 1e3
        );
        *guard = Some(Arc::clone(&cache));
        Some(cache)
    }

    /// Return the shared fixed-design Gaussian row placeholders used only by
    /// pure-ρ outer criterion evaluations (value, gradient and Hessian).
    ///
    /// The exact coefficient solve, score, deviance, Hessian, and REML value
    /// and its ρ-derivatives still come from `GaussianFixedCache` sufficient
    /// statistics. The row carrier exists solely because `PirlsResult` also
    /// transports observation-scale diagnostics that the criterion never
    /// reads. Building these invariant arrays once keeps distinct rho trials in
    /// coefficient space; bundles built on them are marked
    /// `BundleRows::SufficientStatistics`, so row consumers and the final fit
    /// still receive fitted rows (#2435).
    fn gaussian_cost_only_frozen_rows_if_eligible(
        &self,
    ) -> Result<Option<Arc<crate::pirls::GaussianFrozenRows>>, EstimationError> {
        if !self.gaussian_fixed_cache_eligible() {
            return Ok(None);
        }
        {
            let guard = self
                .gaussian_cost_only_frozen_rows
                .read()
                .expect("Gaussian cost-only frozen-row cache lock poisoned");
            if let Some(rows) = guard.as_ref() {
                return Ok(Some(Arc::clone(rows)));
            }
        }
        let mut guard = self
            .gaussian_cost_only_frozen_rows
            .write()
            .expect("Gaussian cost-only frozen-row cache lock poisoned");
        if let Some(rows) = guard.as_ref() {
            return Ok(Some(Arc::clone(rows)));
        }
        let rows = Arc::new(crate::pirls::GaussianFrozenRows::build(
            self.offset.view(),
            self.y,
            self.weights,
            &self.config.likelihood,
            &self.runtime_inverse_link(),
        )?);
        *guard = Some(Arc::clone(&rows));
        Ok(Some(rows))
    }

    pub(crate) fn canonical_penalties(&self) -> &[gam_terms::construction::CanonicalPenalty] {
        &self.canonical_penalties
    }

    pub(super) fn prepare_dense_eval_bundlewithkey(
        &self,
        rho: &Array1<f64>,
        key: Option<Vec<u64>>,
        rows: BundleRows,
        decision: SparseRemlDecision,
    ) -> Result<EvalShared, EstimationError> {
        let (pirls_result, rows) = self.execute_pirls_if_needed(rho, rows)?;
        let mut h_total = self.effectivehessian(pirls_result.as_ref())?;
        let mut firth_dense_operator: Option<Arc<FirthDenseOperator>> = None;
        if let Some(jeffreys_link) = reml_robust_jeffreys_link(&self.config) {
            // Built at every problem scale: the inner P-IRLS arms the Jeffreys
            // penalty whenever Firth is requested (`firth_active` in
            // `loop_driver`), so the outer value, gradient and IFT Jacobian must
            // carry the same Φ at every n and p or they differentiate a
            // different objective than the mode the inner solve converged on
            // (#825, #2900).
            let x_dense = pirls_result
                .x_transformed
                .try_to_dense_arc(
                    "dense REML eval bundle requires dense transformed design for Firth operator",
                )
                .map_err(EstimationError::InvalidInput)?;
            let firth_build_start = std::time::Instant::now();
            let firth_op = Arc::new(Self::build_firth_dense_operator_for_link(
                &jeffreys_link,
                x_dense.as_ref(),
                &pirls_result.final_eta.to_owned(),
                self.weights,
            )?);
            log::trace!(
                "[Firth-op] build n={} p={} r={} half_logdet={:.3e} elapsed={:.3}s",
                firth_op.x_dense.nrows(),
                firth_op.x_dense.ncols(),
                firth_op.k_reduced.nrows(),
                firth_op.half_log_det,
                firth_build_start.elapsed().as_secs_f64(),
            );
            // Firth-adjusted inner Jacobian for implicit differentiation:
            //   H_total = Xᵀ W X + S - H_φ,
            //   H_φ     = ∇²_β Φ
            //          = 0.5 [ Xᵀ diag(w'' ⊙ h) X - Bᵀ P B ].
            // This keeps B_k/B_{kl} solves on the same objective surface as
            // the Firth-augmented stationarity system.
            //
            // Conceptually Φ is the identifiable-subspace Jeffreys term
            // obtained by evaluating W on a canonical orthonormal basis of
            // the transformed design column space. The hphi block below is
            // therefore the curvature of that basis-invariant penalty,
            // represented in the current transformed basis.
            // A non-finite H_φ is refused rather than skipped: dropping it would
            // hand the outer criterion the plain `Xᵀ W X + S` while the inner
            // solve converged on the Firth surface.
            h_total -= &firth_op.hphi_at_mode()?;
            firth_dense_operator = Some(firth_op);
        }

        // Add log-barrier Hessian diagonal for monotonicity-constrained coefficients.
        // This augments the penalized Hessian before the spectral decomposition so
        // that logdet, trace, and solve operations all reflect the barrier curvature.
        //
        // gam#2765: not where the constrained Laplace term prices those same rows. The term
        // reads the pair `(∇E(β̂), ∇²E(β̂))` and forms the KKT multipliers from it; P-IRLS
        // carries no barrier in its gradient, so a barrier added to this matrix alone would make
        // the two halves of that pair describe different objectives, and the multipliers,
        // the sites and the truncation would all be read off a curvature the mode was never
        // found on. The term IS the rows' treatment there, and it is the only one.
        //
        // That leaves the barrier with no consumer: it exists only for declared inequality rows,
        // and a fit with those is routed here by `select_reml_geometry` and prices the term. It
        // is gated rather than deleted because the deletion is a removal of pub items
        // (`BarrierConfig`, `BarrierDerivativeProvider`, `OuterCapability::barrier_config`) with
        // its own ledger entries, and this change is the evidence that removal needs.
        if !self.fit_prices_constrained_laplace()
            && let Some(ref lin) = pirls_result.linear_constraints_transformed
            && let Some(barrier_cfg) = Self::barrier_config_from_constraints(lin)
        {
            let beta_t = pirls_result.beta_transformed.as_ref();
            if let Err(e) = barrier_cfg.add_barrier_hessian_diagonal(&mut h_total, beta_t) {
                log::debug!("Barrier Hessian diagonal skipped: {e}");
            }
        }

        Ok(EvalShared {
            key,
            pirls_result,
            rows,
            geometry: decision,
            h_total: Arc::new(h_total),
            sparse_exact: None,
            firth_dense_operator,
            firth_dense_operator_original: None,
            penalty_pseudologdet: std::sync::OnceLock::new(),
            root_scale_hessian_operator: std::sync::OnceLock::new(),
            criterion_rank_decision: Arc::new(std::sync::OnceLock::new()),
            applied_canonical_penalties: std::sync::OnceLock::new(),
            penalty_scores_at_mode: std::sync::OnceLock::new(),
            block_local_correction: Default::default(),
        })
    }

    /// The sparse exact-SPD bundle at `rho`, or `None` when the inner solve
    /// returned its mode outside the sparse-native frame. P-IRLS routes its own
    /// linear solve, so such a mode has no sparse exact system to assemble.
    /// Every other failure is an error of this evaluation and is returned as one
    /// (#3636).
    pub(super) fn prepare_sparse_eval_bundlewithkey(
        &self,
        rho: &Array1<f64>,
        key: Option<Vec<u64>>,
        rows: BundleRows,
        decision: SparseRemlDecision,
    ) -> Result<Option<EvalShared>, EstimationError> {
        // Routing excludes constraints before choosing this backend. Refuse
        // misuse here too: its Hessian contains no constraint curvature.
        if self.linear_constraints.is_some() || self.coefficient_lower_bounds.is_some() {
            crate::bail_invalid_estim!("sparse exact geometry does not support coefficient constraints");
        }
        let (pirls_result, rows) = self.execute_pirls_if_needed(rho, rows)?;
        if !matches!(
            pirls_result.coordinate_frame,
            pirls::PirlsCoordinateFrame::OriginalSparseNative
        ) {
            return Ok(None);
        }
        let x_sparse = self.x().as_sparse().ok_or_else(|| {
            EstimationError::InvalidInput(
                "sparse exact geometry requires sparse original design".to_string(),
            )
        })?;

        let lambdas =
            Array1::from_vec(gam_problem::checked_exp_log_strengths(rho.iter().copied())?);
        // The sparse-native inner solve takes its penalty from
        // `sparse_native_reparam.s_transformed` -- the split-projected `S~` in
        // identity coordinates -- so the outer system it is graded against, and
        // the `log|S|_+` that normalizes it, have to be built from the same
        // components (#2454). `Pi` is lambda-invariant, so this is computed once
        // here and seeded into the bundle's cache below rather than rebuilt.
        let applied_penalties = super::applied_canonical_penalties_for(
            &pirls_result.reparam_result,
            &self.canonical_penalties,
        )?;
        let mut s_lambda = Array2::<f64>::zeros((self.p, self.p));
        for (k, cp) in applied_penalties.iter().enumerate() {
            if k < lambdas.len() && lambdas[k] != 0.0 {
                cp.accumulate_weighted(&mut s_lambda, lambdas[k]);
            }
        }
        let mut workspace = PirlsWorkspace::new(self.y.len(), self.p);
        // Gaussian-Identity fast path: reuse the per-RemlState `XᵀWX` cache
        // built once from constant weights. The outer REML loop never
        // mutates W for Gaussian, so the inner sparse assemble can scatter
        // these values directly instead of re-running the SpGEMM.
        let gaussian_cache = self.gaussian_fixed_cache_if_eligible();
        let precomputed_xtwx = gaussian_cache
            .as_ref()
            .and_then(|c| c.xtwx_sparse_orig.as_ref().map(|arc| arc.as_ref()));
        let (hessian_weights, _, _) = self.hessian_surface_arrays(pirls_result.as_ref())?;
        let sparse_system = assemble_and_factor_sparse_penalized_system(
            &mut workspace,
            x_sparse,
            &hessian_weights,
            &s_lambda,
            precomputed_xtwx,
        )?;
        let lambdas_slice = lambdas.as_slice().ok_or_else(|| {
            EstimationError::InvalidInput(
                "non-contiguous lambda storage in sparse penalty logdet".to_string(),
            )
        })?;
        let spectra = self.penalty_unit_spectra();
        let penalty_logdet = if spectra.serves(&applied_penalties) {
            super::penalty_logdet::PenaltyPseudologdet::from_penalty_spectra(
                &spectra,
                lambdas_slice,
                self.p,
            )
        } else {
            super::penalty_logdet::PenaltyPseudologdet::from_penalties(
                &applied_penalties,
                lambdas_slice,
                self.p,
            )
        }
        .map_err(EstimationError::InvalidInput)?;
        let penalty_rank = penalty_logdet.rank();
        let logdet_s_pos = penalty_logdet.value();
        let (det1_values, _) =
            penalty_logdet.rho_derivatives_from_penalties(&applied_penalties, lambdas_slice);
        // Built at every problem scale, for the same reason as the dense bundle:
        // the inner solve carries Φ whenever Firth is requested (#825, #2900).
        let firth_dense_operator_original = if let Some(jeffreys_link) =
            reml_robust_jeffreys_link(&self.config)
        {
            let x_dense = self
                .x()
                .try_to_dense_arc("sparse exact REML runtime requires dense design for Firth operator")
                .map_err(EstimationError::InvalidInput)?;
            Some(Arc::new(Self::build_firth_dense_operator_for_link(
                &jeffreys_link,
                x_dense.as_ref(),
                &pirls_result.final_eta.to_owned(),
                self.weights,
            )?))
        } else {
            None
        };

        Ok(Some(EvalShared {
            key,
            pirls_result,
            rows,
            geometry: decision,
            h_total: Arc::new(Array2::zeros((0, 0))),
            sparse_exact: Some(Arc::new({
                let factor = Arc::new(sparse_system.factor);
                // Takahashi selected inverse on the filled pattern of the factor
                // already computed for log|H| (#3634): H^{-1} entries there make
                // trace computations O(nnz) instead of O(p) column solves, and
                // refactoring the same H to get them would double the dominant
                // per-evaluation cost.
                let takahashi = Some(Arc::new(factor.selected_inverse()?));
                SparseExactEvalData {
                    factor,
                    takahashi,
                    hessian: Arc::new(sparse_system.h_sparse),
                    logdet_h: sparse_system.logdet_h,
                    logdet_s_pos,
                    penalty_rank,
                    det1_values: Arc::new(det1_values),
                }
            })),
            firth_dense_operator: None,
            firth_dense_operator_original,
            penalty_pseudologdet: std::sync::OnceLock::new(),
            root_scale_hessian_operator: std::sync::OnceLock::new(),
            criterion_rank_decision: Arc::new(std::sync::OnceLock::new()),
            // Seeded, not left empty: this bundle's sparse system and its
            // `logdet_s_pos` / `det1_values` were already built from THESE
            // components, and a later consumer re-deriving them would be free
            // to land on a different set (#2454).
            applied_canonical_penalties: {
                let cell = std::sync::OnceLock::new();
                // A freshly constructed cell cannot already be occupied, so
                // seeding it is infallible. `get_or_init` says that directly
                // instead of producing a `Result` that has to be discarded
                // (`let _ =` is banned — the scanner aborted the root build).
                cell.get_or_init(|| applied_penalties);
                cell
            },
            penalty_scores_at_mode: std::sync::OnceLock::new(),
            block_local_correction: Default::default(),
        }))
    }

    /// Runs the inner P-IRLS loop, caching the result. `rows` is the row kind
    /// the caller can consume; the returned kind is what the result carries
    /// (`SufficientStatistics` is only honoured when the frozen Gaussian
    /// carrier exists).
    fn execute_pirls_if_needed(
        &self,
        rho: &Array1<f64>,
        rows: BundleRows,
    ) -> Result<(Arc<PirlsResult>, BundleRows), EstimationError> {
        let use_cache = self
            .cache_manager
            .pirls_cache_enabled
            .load(Ordering::Relaxed);
        // Use sanitized key to handle NaN and -0.0 vs 0.0 issues
        let key_opt = self.rhokey_sanitized(rho);
        // With no warm start held, the solve this call would run is a cold one
        // (#4595), so a cached seed-independent solve of the current problem IS
        // that solve; see `adopt_seed_independent_solve`.
        let cold_problem = self
            .warm_start_beta
            .read()
            .expect("warm-start beta lock poisoned")
            .is_none()
            .then(|| self.inner_problem_identity());
        if use_cache
            && let Some(key) = &key_opt
            && let Some((cached, replays_cold_solve)) = {
                let mut cache = self
                    .cache_manager
                    .pirls_cache
                    .write()
                    .expect("PIRLS result cache lock poisoned");
                let replays_cold_solve = cold_problem
                    .as_ref()
                    .is_some_and(|problem| cache.is_seed_independent_solve_of(key, problem));
                cache.get(key).map(|cached| (cached, replays_cold_solve))
            }
        {
            // Do not overwrite the current warm start from cache hits.
            // Line search / multi-eval outer loops revisit older rho keys and
            // replacing a recent nearby beta with an older cached mode can
            // materially slow subsequent PIRLS convergence.
            let cached = if cached.cache_compacted {
                let mut pirls_config = self.config.as_pirls_config();
                pirls_config.link_kind = self.runtime_inverse_link();
                Arc::new(cached.rehydrate_after_reml_cache(
                    self.x(),
                    self.y,
                    self.weights,
                    self.offset.view(),
                    &pirls_config.link_kind,
                )?)
            } else {
                cached
            };
            if replays_cold_solve {
                self.adopt_seed_independent_solve(rho, cached.as_ref());
            }
            return Ok((cached, BundleRows::Observed));
        }

        // Run P-IRLS with original matrices to perform fresh reparameterization
        // The returned result will include the transformation matrix qs.
        //
        // Warm-start: try the tangent-line prediction first (uses last
        // two (ρ, β) pairs to extrapolate β at the new ρ; falls back to
        // the flat last-β when no history). Either path produces a
        // `Coefficients` value used as the inner Newton's seed.
        self.load_persistent_warm_start_once();
        let predicted_warm_start_with_source = if self.warm_start_enabled.load(Ordering::Relaxed) {
            self.predict_warm_start_beta_with_source(rho)
        } else {
            None
        };
        let predicted_warm_start = predicted_warm_start_with_source
            .as_ref()
            .map(|(c, _)| c.clone());
        let prediction_source = predicted_warm_start_with_source.as_ref().map(|(_, s)| *s);
        // The flat seed the prediction competed with, kept so the converged
        // β can measure which of the two was closer (the predictor's trust
        // radius, `record_warm_start_prediction_error`).
        let flat_seed_for_trust = match prediction_source {
            Some(WarmStartPredictionSource::Ift) | Some(WarmStartPredictionSource::TangentLine) => {
                self.warm_start_beta
                    .read()
                    .expect("warm-start beta lock poisoned")
                    .clone()
            }
            Some(WarmStartPredictionSource::Flat) | None => None,
        };
        let trust_radius_before = self.warm_start_trust_radius(WarmStartPredictionSource::Ift);
        let cost_only_gaussian_rows = if rows == BundleRows::SufficientStatistics {
            self.gaussian_cost_only_frozen_rows_if_eligible()?
        } else {
            None
        };
        // A request for sufficient-statistic rows is only honoured when the
        // frozen carrier exists; otherwise the solve realises real rows and
        // the bundle must say so, or row readers would refuse a valid one.
        let realised_rows = if cost_only_gaussian_rows.is_some() {
            BundleRows::SufficientStatistics
        } else {
            BundleRows::Observed
        };
        let mut seed_independent_problem: Option<InnerProblemIdentity> = None;
        let pirls_result = {
            let warm_start_holder = self
                .warm_start_beta
                .read()
                .expect("warm-start beta lock poisoned");
            let fallback_warm_start_ref = if self.warm_start_enabled.load(Ordering::Relaxed) {
                warm_start_holder.as_ref()
            } else {
                None
            };
            let warm_start_ref = predicted_warm_start.as_ref().or(fallback_warm_start_ref);
            let mut pirls_config = self.config.as_pirls_config();
            // Every inner solve — value or gradient, mid-search or terminal —
            // resolves the mode at the accuracy the outer derivative budget
            // permits, under the full configured iteration budget (#3536). The
            // outer gradient is the envelope derivative at the inner mode; an
            // inner mode resolved looser than the outer tolerance puts an
            // O(‖r‖) error into that gradient, and a value and a gradient taken
            // at different inner fidelities at one rho describe two different
            // functions (#2309, #2668). The derivative-budget floor honours a
            // tighter caller tolerance.
            pirls_config.convergence_tolerance = pirls_config
                .convergence_tolerance
                .min(self.config.reml_convergence_tolerance / INNER_KKT_REML_DIVISOR);
            pirls_config.link_kind = self.runtime_inverse_link();
            self.apply_lambda_search_freezes(&mut pirls_config.likelihood)?;
            // Levenberg-Marquardt damping warm-start: the λ the previous
            // successful PIRLS solve at this surface ended on (0 = no hint).
            // It encodes the curvature regime that solve settled into; PIRLS
            // clamps it into the damping window its arithmetic resolves, and
            // the Madsen rejection trajectory absorbs a start that is too small.
            let cached_lambda_bits = self.last_pirls_lm_lambda.load(Ordering::Relaxed);
            if cached_lambda_bits != 0 {
                let cached_lambda = f64::from_bits(cached_lambda_bits);
                let last_iters = self.last_inner_iters.load(Ordering::Relaxed);
                let last_converged = self.last_inner_converged.load(Ordering::Relaxed);
                pirls_config.initial_lm_lambda =
                    lm_lambda_warm_start_hint(cached_lambda, last_iters, last_converged);
            }
            // Gaussian + Identity outer REML reuses a precomputed XᵀWX and
            // XᵀW(y − offset) across every inner solve; for other families /
            // links this returns None and the inner solver falls back to the
            // streaming GEMM.
            let cache_handle = self.gaussian_fixed_cache_if_eligible();
            // #1111 / #1033 mechanism (c): the frozen-W first-Fisher-step Gram
            // (installed by the spatial GLM ψ-trial when it covers ψ and the
            // working weight has not drifted) serves the GLM inner P-IRLS first
            // iteration's XᵀWX n-free.
            let staged_glm_first_step_handle = self.glm_first_step_gram();
            let flat_glm_first_step_handle = if staged_glm_first_step_handle.is_none()
                && !self.config.firth_bias_reduction
                && warm_start_ref.is_some()
                && (predicted_warm_start.is_none()
                    || matches!(prediction_source, Some(WarmStartPredictionSource::Flat)))
            {
                self.flat_glm_first_step_gram()
            } else {
                None
            };
            let glm_first_step_handle = staged_glm_first_step_handle.or(flat_glm_first_step_handle);
            // A solve that starts from no warm start, no damping hint and no
            // first-step Gram reads nothing the search path left behind: it is
            // a function of ρ and the problem alone (#4595). The problem is
            // read here, before the solve can freeze a λ-search scale.
            if warm_start_ref.is_none() && cached_lambda_bits == 0 && glm_first_step_handle.is_none()
            {
                seed_independent_problem = Some(self.inner_problem_identity());
            }
            let problem = pirls::PirlsProblem {
                x: &self.x,
                offset: self.offset.view(),
                y: self.y,
                priorweights: self.weights,
                gaussian_fixed_cache: cache_handle.as_deref(),
                glm_first_step_gram: glm_first_step_handle.as_deref(),
            };
            let penalty = pirls::PenaltyConfig {
                canonical_penalties: &self.canonical_penalties,
                reparam_invariant: Some(&self.reparam_invariant),
                p: self.p,
                coefficient_lower_bounds: self.coefficient_lower_bounds.as_ref(),
                linear_constraints_original: self.linear_constraints.as_ref(),
            };
            let pirls_start = std::time::Instant::now();
            let result = pirls::fit_model_for_fixed_rho_configured(
                LogSmoothingParamsView::new(rho.view())?,
                problem,
                penalty,
                &pirls_config,
                warm_start_ref,
                // REML cost eval: never re-profile the family dispersion (Gamma
                // shape / Beta precision) against the trial λ's residuals — that
                // would couple the scale to λ and bias selection (#678, #769).
                false,
                cost_only_gaussian_rows.as_ref(),
            );
            let pirls_elapsed = pirls_start.elapsed();
            if let Ok((ref res, ref wm)) = result {
                // Surface every PIRLS call at INFO so CI logs
                // reveal exactly which inner solves dominate wall-clock at
                // large scale — the main signal for "what's the slow path"
                // when an outer BFGS / line-search step blows past the
                // 2400 s job budget.
                // #2465 instance 4: this line's `elapsed=` moved 11.4x at
                // n=320k when the frozen-row bundle began reaching the
                // Gaussian PLS dispatch (#2544, `156e17ac9`), and it read
                // IDENTICALLY on both sides of that change -- same
                // `iters=1 status=Converged` -- because the row source the
                // cost swings on was not on it. Recovering it cost two
                // thread-local censuses and a purpose-built counter. The
                // source is a value already in hand here, so name it, and
                // separate the two ways a solve can carry real rows: a
                // derivative request needs them by contract, while a
                // value-only request that has them found no frozen bundle to
                // synthesize from.
                let row_source = match (rows, cost_only_gaussian_rows.is_some()) {
                    (_, true) => "frozen",
                    (BundleRows::SufficientStatistics, false) => "full(no-frozen-bundle)",
                    (BundleRows::Observed, false) => "full(derivative-request)",
                };
                log::debug!(
                    "[STAGE] inner pirls solve iters={} status={:?} max_eta={:.1} jeffreys_logdet={} rows={} elapsed={:.3}s",
                    wm.iterations,
                    res.status,
                    res.max_abs_eta,
                    res.jeffreys_logdet()
                        .map(|v| format!("{v:.3e}"))
                        .unwrap_or_else(|| "none".to_string()),
                    row_source,
                    pirls_elapsed.as_secs_f64(),
                );
            }
            // #2519/#2614: a warm-started inner solve that does not reach a
            // valid minimum is retried ONCE from a cold start before its
            // verdict is allowed to stand.
            //
            // Measured on the #1575 binomial/logit fixture (runs 30455350636
            // and 30456083017): at rho displacements of 1e-7, 1e-9 and 1e-12
            // from a mode certified to an inner gradient of 3.3e-14, the
            // warm-started solve stops at ~6e-4 and the outer evaluation
            // reports the infeasible +inf, while the identical rho solves in
            // five iterations from a cold start. Counted over one ladder: 3/5
            // refusals with the warm start, 0/5 with it disabled, and clearing
            // the Levenberg-Marquardt damping hint instead changes nothing
            // (3/5) -- so the initializer is the datum, not the damping.
            //
            // The consequence is not a slower search, it is a wrong criterion.
            // The outer cost at ONE rho took three values 0.5*ln(1e8) = 9.21
            // apart, so no step can achieve the O(1e-4) Armijo decrease the
            // line search asks for, the first outer line search fails, and the
            // fit is refused outright.
            //
            // This relaxes nothing. The retry solves the SAME inner problem
            // with the SAME configuration and the SAME convergence tolerance;
            // only the initializer changes, and a point that fails both ways
            // keeps its original verdict. It costs one extra inner solve on
            // exactly the path that today returns a wrong +inf. The
            // first-Fisher-step Gram is deliberately not carried into the retry: the flat variant
            // is admissible only when a warm start supplied its frozen working
            // weight.
            let warm_started_non_minimum = warm_start_ref.is_some()
                && match &result {
                    Ok((res, _)) => {
                        !matches!(
                            res.status,
                            pirls::PirlsStatus::Converged
                                | pirls::PirlsStatus::StalledAtValidMinimum
                        )
                    }
                    Err(_) => false,
                };
            if warm_started_non_minimum {
                let problem_cold = pirls::PirlsProblem {
                    x: &self.x,
                    offset: self.offset.view(),
                    y: self.y,
                    priorweights: self.weights,
                    gaussian_fixed_cache: cache_handle.as_deref(),
                    glm_first_step_gram: None,
                };
                let penalty_cold = pirls::PenaltyConfig {
                    canonical_penalties: &self.canonical_penalties,
                    reparam_invariant: Some(&self.reparam_invariant),
                    p: self.p,
                    coefficient_lower_bounds: self.coefficient_lower_bounds.as_ref(),
                    linear_constraints_original: self.linear_constraints.as_ref(),
                };
                let cold = pirls::fit_model_for_fixed_rho_configured(
                    LogSmoothingParamsView::new(rho.view())?,
                    problem_cold,
                    penalty_cold,
                    &pirls_config,
                    None,
                    false,
                    cost_only_gaussian_rows.as_ref(),
                );
                let cold_reached_minimum = matches!(
                    &cold,
                    Ok((res, _)) if matches!(
                        res.status,
                        pirls::PirlsStatus::Converged
                            | pirls::PirlsStatus::StalledAtValidMinimum
                    )
                );
                if cold_reached_minimum {
                    log::debug!(
                        "[PIRLS] the warm-started inner solve did not reach a valid minimum \
                         and the cold retry did; taking the cold solve (#2519)"
                    );
                    cold
                } else {
                    result
                }
            } else {
                result
            }
        };

        if let Err(e) = &pirls_result {
            log::debug!("[GAM COST]   -> P-IRLS INNER LOOP FAILED. Error: {e:?}");
            // Keep the previous successful warm start even when a trial point
            // fails. Outer line search commonly probes unstable candidates and
            // then returns to nearby feasible rho values where the prior warm
            // beta remains the best initializer.
        }

        let (pirls_result, _) = pirls_result?; // Propagate error if it occurred
        let pirls_result = Arc::new(pirls_result);
        let resolved_likelihood_scale = pirls_result
            .likelihood
            .resolved_scale()
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
        // Capture the data-driven NB θ from the first converged λ-search solve
        // and freeze it for the rest of the search (#1082).
        if matches!(
            resolved_likelihood_scale,
            gam_problem::ResolvedLikelihoodScale::NegativeBinomial {
                estimated: true,
                ..
            }
        ) && self.frozen_negbin_theta.load(Ordering::Relaxed) == 0
            && matches!(
                pirls_result.status,
                pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum
            )
        {
            // #2363 (the #2361 class, negative-binomial instance): estimate θ
            // at this solve's CONVERGED η. The resolved scale was profiled from
            // the seed η before P-IRLS, so copying it here made the supposedly
            // fixed outer surface depend on whether the seed came from a cold
            // start or the persistent cache. This is one O(n) profile at an η
            // the accepted solve already produced, performed once per search;
            // θ remains frozen across every subsequent ρ evaluation.
            let theta = pirls::estimate_negbin_theta_from_eta(
                self.y,
                &pirls_result.final_eta.to_owned(),
                self.weights,
            )?;
            if !(theta.is_finite() && theta > 0.0) {
                return Err(EstimationError::InvalidInput(format!(
                    "converged-η negative-binomial freeze produced an invalid θ: {theta:?}"
                )));
            }
            self.frozen_negbin_theta
                .store(theta.to_bits(), Ordering::Relaxed);
            log::debug!(
                "[OUTER] negative-binomial λ-search θ frozen at {theta:.6e} (#1082/#2363, \
                 measured at the converged η); outer REML criterion now stationary in ρ"
            );
        }
        // Capture the data-driven Tweedie φ from the first converged
        // λ-search solve and freeze it for the rest of the search (#1477),
        // exactly as for the NB θ above.
        //
        // In the standard fit that first solve is the canonical anchor
        // `freeze_lambda_search_nuisance_at_canonical_anchor` (estimate/optimizer.rs)
        // runs at ρ = 0 before any warm start is attached, so the value captured
        // here is a function of (data, model spec) and not of whichever seed the
        // persistent cache donated (#2363). This branch remains the general
        // capture path for any caller that reaches the λ-search without it.
        if matches!(
            resolved_likelihood_scale,
            gam_problem::ResolvedLikelihoodScale::Tweedie {
                estimated: true,
                ..
            }
        ) && self.frozen_tweedie_phi.load(Ordering::Relaxed) == 0
            && matches!(
                pirls_result.status,
                pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum
            )
        {
            // #2363 (the #2361 class, Tweedie instance): estimate φ at this
            // solve's CONVERGED η, not at whatever value the inner solve
            // happened to leave on the resolved scale. The resolved value was
            // measured at the warm-start seed η, so it is warm-cache
            // path-dependent: a cold machine freezes the φ of a half-converged
            // mean (measured on the #2363 fixture: cold froze φ≈2.26 vs the
            // converged-η value) and the entire outer criterion inherits the
            // mis-specified dispersion. One O(n) Pearson evaluation at an η
            // the solve already produced — still captured once and held fixed
            // for every subsequent ρ, exactly as #1477 requires.
            let p = match reml_spec(&self.config.likelihood).response {
                ResponseFamily::Tweedie { p } => p,
                other => {
                    return Err(EstimationError::InvalidInput(format!(
                        "tweedie λ-search freeze reached with non-Tweedie response {other:?}"
                    )));
                }
            };
            // The frozen λ-search scale is the plug-in (edf-free) estimate:
            // charging the edf of the first solve's λ would tie the frozen
            // scale to one trial ρ. The reported fit re-estimates it on the
            // residual degrees of freedom n₊ − edf at the converged λ (#4075).
            let phi = pirls::estimate_tweedie_phi_from_eta(
                self.y,
                &pirls_result.final_eta.to_owned(),
                self.weights,
                p,
                0.0,
            )?;
            self.frozen_tweedie_phi
                .store(phi.to_bits(), Ordering::Relaxed);
            log::debug!(
                "[OUTER] tweedie λ-search φ frozen at {phi:.6e} (#1477/#2363, \
                 measured at the converged η); outer LAML criterion now stationary in ρ"
            );
        }
        // Capture the data-driven Gamma shape `k = 1/φ` from the first converged
        // λ-search solve and freeze it for the rest of the search
        // (#1074), exactly as for the NB θ and Tweedie φ above. The first solve
        // estimated `k` from the seed η via the converged-η Gamma-shape MLE (this
        // branch only runs when no frozen value exists yet), so the captured
        // value is the seed-fit `k` the estimated path would have used — we
        // simply stop letting it drift with each warm-start η (which makes both
        // the curvature `H = k·XᵀX + λS` and the data-fit `k·½D` jump with ρ and
        // rails λ to the over-smoothed corner) on subsequent outer evaluations.
        // Which solve is "first" is itself pinned by the canonical anchor at
        // ρ = 0 (#2363, see the Tweedie block above).
        if matches!(
            resolved_likelihood_scale,
            gam_problem::ResolvedLikelihoodScale::Gamma {
                estimated: true,
                ..
            }
        ) && self.frozen_gamma_shape.load(Ordering::Relaxed) == 0
            && matches!(
                pirls_result.status,
                pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum
            )
        {
            // Estimate the shape at this solve's CONVERGED η, not at whatever
            // value the inner solve happened to leave on `likelihood`. The
            // λ-search runs with `refine_dispersion_at_converged_eta = false`
            // (deliberately — re-profiling ν against each trial λ's residuals
            // would couple the scale to λ and reward over-smoothing), so on a
            // COLD start the resolved value is the shape measured at the
            // half-converged warm-start η, whose leftover spread in μ inflates
            // the Gamma deviance and biases ν DOWN by >2× (the same cold-start
            // contamination `loop_driver`'s converged-η refresh loop documents).
            // Freezing THAT value pins the entire outer criterion to a
            // mis-specified dispersion: measured on `y ~ s(x)`, n=800, true
            // ν=4, a warm cache froze ν=3.96 and converged while a cold one
            // froze ν=1.22 and ground to max_iter at |Pg|=16.5 (#2361).
            //
            // This is one O(n) shape evaluation at an η the solve has already
            // produced — no re-solve, and NOT a per-λ re-profile: the value is
            // still captured once and held fixed for every subsequent ρ, so
            // `F(ρ) = REML(ρ, ν_frozen)` stays stationary in ρ exactly as #1074
            // requires. It only makes the captured ν the ML shape at a
            // converged mean instead of at a half-converged one.
            // Plug-in (edf-free) frozen value, as for the Tweedie φ above.
            let shape = pirls::estimate_gamma_shape_from_eta(
                &pirls_result.likelihood.spec.link,
                self.y,
                &pirls_result.final_eta.to_owned(),
                self.weights,
                0.0,
            )?;
            self.frozen_gamma_shape
                .store(shape.to_bits(), Ordering::Relaxed);
            log::debug!(
                "[OUTER] gamma λ-search shape frozen at {shape:.6e} (#1074/#2361, \
                 measured at the converged η); outer REML criterion now stationary in ρ"
            );
        }
        // Capture the data-driven Beta precision `phi` from the first converged
        // λ-search solve and freeze it for the rest of the search
        // (#2369), exactly as for the NB θ / Tweedie φ / Gamma shape above.
        // Measure `phi` at this solve's CONVERGED η, not at whatever value the
        // per-solve moment lock left on `likelihood`: the λ-search runs with
        // `refine_dispersion_at_converged_eta = false`, so on a COLD start the
        // resolved value is the Pearson φ measured at the half-converged
        // warm-start η — at the null predictor (μ ≈ 0.5) the residuals capture
        // the full MARGINAL spread of y instead of its conditional spread, so
        // that φ is far too small (the #2369 sibling "frozen at the null
        // predictor" mean-attenuation bug). Freezing THAT value would pin the
        // whole outer criterion to a mis-specified dispersion. This is one O(n)
        // Pearson evaluation at an η the solve has already produced — no
        // re-solve, and NOT a per-λ re-profile: the value is captured once and
        // held fixed for every subsequent ρ, so `F(ρ) = REML(ρ, φ_frozen)` stays
        // stationary in ρ exactly as #2369 requires. The single final reported
        // fit still Pearson-refreshes φ at its own converged η. Which solve is
        // "first" is pinned by the canonical anchor at ρ = 0 (#2363, see the
        // Tweedie block above) — Beta is the family where letting the cache pick
        // it moved the reported criterion by 16%.
        if matches!(
            resolved_likelihood_scale,
            gam_problem::ResolvedLikelihoodScale::BetaPrecision {
                estimated: true,
                ..
            }
        ) && self.frozen_beta_phi.load(Ordering::Relaxed) == 0
            && matches!(
                pirls_result.status,
                pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum
            )
        {
            let phi = pirls::estimate_beta_phi_from_eta(
                self.y,
                &pirls_result.final_eta.to_owned(),
                self.weights,
            )?;
            if !(phi.is_finite() && phi > 0.0) {
                return Err(EstimationError::InvalidInput(format!(
                    "converged-η Beta precision freeze produced an invalid φ: {phi:?}"
                )));
            }
            self.frozen_beta_phi.store(phi.to_bits(), Ordering::Relaxed);
            log::debug!(
                "[OUTER] beta λ-search precision frozen at {phi:.6e} (#2369, \
                 measured at the converged η); outer REML criterion now stationary in ρ"
            );
        }
        // Capture the Gaussian (non-identity link) / inverse Gaussian dispersion
        // MLE at the first converged solve's η and hold it for the rest of the
        // search, exactly as the Tweedie φ above.
        if matches!(
            resolved_likelihood_scale,
            gam_problem::ResolvedLikelihoodScale::Dispersion {
                estimated: true,
                ..
            }
        ) && self.frozen_dispersion_phi.load(Ordering::Relaxed) == 0
            && matches!(
                pirls_result.status,
                pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum
            )
        {
            let spec = reml_spec(&self.config.likelihood);
            // Plug-in (edf-free) frozen value, as for the Tweedie φ above.
            let phi = pirls::estimate_dispersion_phi_from_eta(
                &spec.response,
                &spec.link,
                self.y,
                &pirls_result.final_eta.to_owned(),
                self.weights,
                0.0,
            )?;
            self.frozen_dispersion_phi
                .store(phi.to_bits(), Ordering::Relaxed);
            log::debug!(
                "[OUTER] dispersion λ-search φ frozen at {phi:.6e} (measured at the \
                 converged η); outer REML criterion now stationary in ρ"
            );
        }
        // Check the status returned by the P-IRLS routine.
        match pirls_result.status {
            pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum => {
                // Audit a claimed minimum before caching or evaluating it.
                // An unfinished solve belongs to the non-convergence arm
                // below: that arm records cap feedback and refuses this
                // trial. Checking its KKT residual first instead turns
                // ordinary trial non-convergence into a fatal constraint
                // error and prevents the outer search from recovering.
                self.enforce_constraint_kkt(pirls_result.as_ref())?;
                if let Some(predicted) = predicted_warm_start.as_ref() {
                    let converged_original = match pirls_result.coordinate_frame {
                        pirls::PirlsCoordinateFrame::OriginalSparseNative => {
                            pirls_result.beta_transformed.as_ref().clone()
                        }
                        pirls::PirlsCoordinateFrame::TransformedQs => pirls_result
                            .reparam_result
                            .qs
                            .dot(pirls_result.beta_transformed.as_ref()),
                    };
                    // Which predictor produced the β P-IRLS actually
                    // consumed decides which quality marker carries
                    // this residual. `WarmStartPredictionSource`'s own
                    // contract says both accepting branches are
                    // narrated so the bench runner attributes residual
                    // percentiles per predictor; only the `Ift` arm was
                    // wired, so every tangent-line accept was silently
                    // unmeasured and `[TANGENT-QUALITY]` had no
                    // producer at all (gam#2617).
                    let quality_source = match prediction_source {
                        Some(WarmStartPredictionSource::Ift)
                        | Some(WarmStartPredictionSource::TangentLine) => prediction_source,
                        Some(WarmStartPredictionSource::Flat) | None => None,
                    };
                    if quality_source.is_some() && predicted.0.len() == converged_original.len() {
                        let mut diff_sq = 0.0_f64;
                        let mut conv_sq = 0.0_f64;
                        for (p_val, c_val) in predicted.0.iter().zip(converged_original.iter()) {
                            let d = c_val - p_val;
                            diff_sq += d * d;
                            conv_sq += c_val * c_val;
                        }
                        let conv_norm = conv_sq.sqrt();
                        let pred_residual = diff_sq.sqrt();
                        let quality = pred_residual / (1.0 + conv_norm);
                        // The same solve measures the predictor's trust
                        // radius: its miss against the flat seed's miss, at
                        // the step it was asked to take.
                        let staged = self.take_staged_warm_start_prediction_step();
                        let flat_residual = flat_seed_for_trust
                            .as_ref()
                            .filter(|flat| flat.0.len() == converged_original.len())
                            .map(|flat| {
                                flat.0
                                    .iter()
                                    .zip(converged_original.iter())
                                    .map(|(f_val, c_val)| (c_val - f_val) * (c_val - f_val))
                                    .sum::<f64>()
                                    .sqrt()
                            });
                        let trust_radius = match (quality_source, staged, flat_residual) {
                            (Some(source), Some((staged_source, step)), Some(flat_residual))
                                if staged_source == source =>
                            {
                                self.record_warm_start_prediction_error(
                                    source,
                                    step,
                                    pred_residual,
                                    flat_residual,
                                )
                            }
                            _ => None,
                        };
                        if quality.is_finite() && quality >= 0.0 {
                            if matches!(quality_source, Some(WarmStartPredictionSource::Ift)) {
                                // `ift` is the radius this prediction was
                                // admitted under, `cap_predicted` the radius
                                // it measured for the next one.
                                let admitted_under = trust_radius_before
                                    .unwrap_or(f64::INFINITY);
                                log::debug!(
                                    "[IFT-QUALITY] quality={:.3e} ift={:.3e} pred_residual={:.3e} cap_predicted={:.3e} iters={}",
                                    quality,
                                    admitted_under,
                                    pred_residual,
                                    trust_radius.unwrap_or(admitted_under),
                                    pirls_result.iteration,
                                );
                                self.last_ift_prediction_residual
                                    .store(quality.to_bits(), Ordering::Relaxed);
                            } else {
                                log::debug!(
                                    "[TANGENT-QUALITY] quality={:.3e} pred_residual={:.3e} iters={}",
                                    quality,
                                    pred_residual,
                                    pirls_result.iteration,
                                );
                            }
                        }
                    }
                }
                self.updatewarm_start_from(pirls_result.as_ref());
                // Record the ρ that produced this β so the next call
                // can extrapolate. Only meaningful after a successful
                // solve (updatewarm_start_from clears history on
                // failure); recording here is harmless on failure
                // because the warm_start_beta will be None.
                self.record_warm_start_rho(rho);
                // Inner-PIRLS feedback signal for the adaptive cap
                // schedule: record actual iteration count and
                // converged flag.
                self.last_inner_iters
                    .store(pirls_result.iteration, Ordering::Relaxed);
                self.last_inner_converged.store(true, Ordering::Relaxed);
                // Persist the converged λ_LM so the next PIRLS call
                // at this surface can seed near the right damping.
                // Only stash finite-positive values; failure modes
                // (NaN, ≤0) fall through to the cold default.
                if pirls_result.final_lm_lambda.is_finite() && pirls_result.final_lm_lambda > 0.0 {
                    self.last_pirls_lm_lambda
                        .store(pirls_result.final_lm_lambda.to_bits(), Ordering::Relaxed);
                }
                self.store_persistent_warm_start();
                // Cache only if key is valid (not NaN).
                if use_cache
                    && cost_only_gaussian_rows.is_none()
                    && let Some(key) = key_opt
                {
                    self.cache_manager
                        .pirls_cache
                        .write()
                        .expect("PIRLS result cache lock poisoned")
                        .insert_with_provenance(
                            key,
                            Arc::new(pirls_result.compact_for_reml_cache()),
                            seed_independent_problem,
                        );
                }
                Ok((pirls_result, realised_rows))
            }
            pirls::PirlsStatus::Unstable => {
                // The fit was unstable. This is where we throw our specific, user-friendly error.
                // Pass the diagnostic info into the error
                Err(EstimationError::PerfectSeparationDetected {
                    iteration: pirls_result.iteration,
                    max_abs_eta: pirls_result.max_abs_eta,
                })
            }
            pirls::PirlsStatus::MaxIterationsReached
            | pirls::PirlsStatus::LmStepSearchExhausted => {
                let kind = match pirls_result.status {
                    pirls::PirlsStatus::LmStepSearchExhausted => "LM step search exhausted",
                    _ => "max iterations reached",
                };
                let configured_cap = self.config.max_iterations;
                log::debug!(
                    "P-IRLS could not certify a valid minimum: {kind} (gradient norm \
                     {:.3e}, iter {} of configured budget {})",
                    pirls_result.lastgradient_norm,
                    pirls_result.iteration,
                    configured_cap,
                );
                self.last_inner_iters
                    .store(pirls_result.iteration, Ordering::Relaxed);
                self.last_inner_converged.store(false, Ordering::Relaxed);
                // A failed solve says nothing useful about the
                // right damping for the next call; reset the LM
                // hint to "no signal" so the next solve cold-starts.
                self.last_pirls_lm_lambda.store(0, Ordering::Relaxed);
                // A failed solve also invalidates the IFT residual
                // signal — there's no meaningful "predicted vs
                // converged" datum to feed back. NaN sentinel rather
                // than literal 0 — see `IFT_RESIDUAL_NO_SIGNAL_BITS`.
                // The staged prediction step is dropped for the same
                // reason; the trust radii measured by earlier converged
                // solves still describe this surface and are kept.
                self.last_ift_prediction_residual
                    .store(IFT_RESIDUAL_NO_SIGNAL_BITS, Ordering::Relaxed);
                self.take_staged_warm_start_prediction_step();
                Err(EstimationError::PirlsDidNotConverge {
                    iterations: pirls_result.iteration,
                    budget: configured_cap,
                    stop: kind.to_string(),
                    last_change: pirls_result.lastgradient_norm,
                })
            }
        }
    }
}

#[cfg(test)]
mod stateless_pirls_tests {
    use super::*;

    impl<'a> RemlState<'a> {
        /// Stateless inner P-IRLS fit at `rho`, for tests that need the
        /// converged mode at a fixed ρ without touching any cross-call state.
        ///
        /// This is [`execute_pirls_if_needed`] with every form of cross-call state
        /// removed: no PIRLS-cache lookup or insert, no warm-start I/O, no
        /// adaptive LM-lambda hint, no outer-cap reads and no feedback writes.
        /// The KKT certificate is still enforced on the converged mode. The
        /// math is bit-identical to the non-EFS branch of
        /// `execute_pirls_if_needed`.
        pub(crate) fn execute_pirls_stateless_for_test(
            &self,
            rho: &Array1<f64>,
        ) -> Result<Arc<PirlsResult>, EstimationError> {
            let mut pirls_config = self.config.as_pirls_config();
            pirls_config.link_kind = self.runtime_inverse_link();
            self.apply_lambda_search_freezes(&mut pirls_config.likelihood)?;

            // Gaussian + Identity outer REML reuses a precomputed XᵀWX and
            // XᵀW(y − offset) across every inner solve; for other families /
            // links this returns None and the inner solver falls back to the
            // streaming GEMM. Reading this cache is non-mutating (the cache
            // belongs to the surface, not to a particular outer iteration), so
            // it is safe to reuse here for parity with `execute_pirls_if_needed`.
            let cache_handle = self.gaussian_fixed_cache_if_eligible();
            let glm_first_step_handle = self.glm_first_step_gram();
            let problem = pirls::PirlsProblem {
                x: &self.x,
                offset: self.offset.view(),
                y: self.y,
                priorweights: self.weights,
                gaussian_fixed_cache: cache_handle.as_deref(),
                glm_first_step_gram: glm_first_step_handle.as_deref(),
            };
            let penalty = pirls::PenaltyConfig {
                canonical_penalties: &self.canonical_penalties,
                reparam_invariant: Some(&self.reparam_invariant),
                p: self.p,
                coefficient_lower_bounds: self.coefficient_lower_bounds.as_ref(),
                linear_constraints_original: self.linear_constraints.as_ref(),
            };

            let pirls_start = std::time::Instant::now();
            let result = pirls::fit_model_for_fixed_rho_configured(
                LogSmoothingParamsView::new(rho.view())?,
                problem,
                penalty,
                &pirls_config,
                // Cold start: no warm-start state is read.
                None,
                // Gamma scale refinement stays OFF (only the final reported fit
                // refines — see #678).
                false,
                None,
            );
            let pirls_elapsed = pirls_start.elapsed();
            let rho_text = rho
                .iter()
                .map(|v| format!("{v:.3}"))
                .collect::<Vec<_>>()
                .join(",");
            match result {
                Ok((ref res, ref wm)) => log::debug!(
                    "[STAGE] stateless pirls solve rho=[{rho_text}] iters={} status={:?} max_eta={:.1} elapsed={:.3}s",
                    wm.iterations,
                    res.status,
                    res.max_abs_eta,
                    pirls_elapsed.as_secs_f64(),
                ),
                Err(ref error) => log::debug!(
                    "[STAGE] stateless pirls solve rho=[{rho_text}] FAILED in {:.3}s: {error}",
                    pirls_elapsed.as_secs_f64(),
                ),
            }
            let (pirls_result, _) = result?;
            let pirls_result = Arc::new(pirls_result);

            // Enforce KKT on the converged mode.
            self.enforce_constraint_kkt(pirls_result.as_ref())?;

            match pirls_result.status {
                pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum => {
                    Ok(pirls_result)
                }
                pirls::PirlsStatus::Unstable => Err(EstimationError::PerfectSeparationDetected {
                    iteration: pirls_result.iteration,
                    max_abs_eta: pirls_result.max_abs_eta,
                }),
                pirls::PirlsStatus::MaxIterationsReached
                | pirls::PirlsStatus::LmStepSearchExhausted => {
                    // The stateless solve runs under the configured budget
                    // (no scheduled cap), so that is the budget reported.
                    Err(EstimationError::PirlsDidNotConverge {
                        iterations: pirls_result.iteration,
                        budget: self.config.max_iterations,
                        stop: format!("{:?}", pirls_result.status),
                        last_change: pirls_result.lastgradient_norm,
                    })
                }
            }
        }
    }
}

/// Pin an estimated likelihood-scale nuisance parameter to the value frozen for
/// the lambda search, then re-resolve the scale so an invalid freeze fails here
/// rather than inside PIRLS.
///
/// The negative-binomial theta, Tweedie phi, Gamma shape and Beta precision
/// freezes are one procedure over four fields, and both PIRLS entry points run
/// it. Seven copies of the body is what let them drift; this is the single one.
fn apply_frozen_search_scale(
    likelihood: &mut GlmLikelihoodSpec,
    estimated: bool,
    frozen_bits: u64,
    label: &str,
    freeze: impl FnOnce(GlmLikelihoodSpec, f64) -> GlmLikelihoodSpec,
) -> Result<(), EstimationError> {
    if !estimated || frozen_bits == 0 {
        return Ok(());
    }
    let value = f64::from_bits(frozen_bits);
    if !(value.is_finite() && value > 0.0) {
        return Err(EstimationError::InvalidInput(format!(
            "{label} is invalid: {value:?}"
        )));
    }
    *likelihood = freeze(likelihood.clone(), value);
    likelihood
        .resolved_scale()
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    Ok(())
}

/// What the IFT predictor's inner computation actually did with the
/// β it returned. Surfaced by the inner predictor so callers don't
/// need to re-derive noop-ness via O(p) array comparison against
/// the cached β. Production callers map this onto the higher-level
/// `WarmStartPredictionSource` enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IftPredictionOutcome {
    /// The predictor computed a real Δβ (`any_active=true`) and the
    /// returned Coefficients differs from the cached β.
    Predicted,
    /// All Δρ_k were below the per-component eps floor, so the
    /// predictor returned the cached β unchanged. The
    /// [IFT-NOOP] marker has already been emitted at the inner
    /// predictor's noop branch; callers should NOT re-emit a
    /// quality probe on the returned β.
    Noop,
}

/// Tag identifying which branch of the warm-start linear-predictor
/// stack actually produced the β returned by
/// `predict_warm_start_beta_with_source`. Used by the caller in
/// `execute_pirls_if_needed` to emit per-predictor quality markers
/// (`[IFT-QUALITY]` vs `[TANGENT-QUALITY]`) so the bench runner's
/// residual percentile aggregations are correctly attributed instead
/// of mistakenly bucketing tangent-line predictions into IFT stats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WarmStartPredictionSource {
    /// The IFT predictor produced a non-identity β (the cache was
    /// populated and the step stayed inside its measured trust radius).
    Ift,
    /// The tangent-line predictor produced a non-identity β (the IFT
    /// predictor returned None for non-cache reasons, so the
    /// fallback chain reached tangent-line and it accepted).
    TangentLine,
    /// Both predictors fell through (no history, dim mismatch,
    /// large Δρ, non-finite intermediate, etc.) — the returned
    /// β is the cached `warm_start_beta` unchanged. Same outcome
    /// as the original "use last β as-is" warm start.
    Flat,
}

/// Bit-pattern sentinel used by `RemlObjectiveState::last_ift_prediction_residual`
/// to encode "no signal yet" unambiguously. Decodes via `f64::from_bits`
/// to a quiet NaN — readers detect the sentinel via NaN's
/// self-inequality (NaN.is_finite() == false), so no value-comparison
/// trickery is needed.
///
/// The original `0` sentinel collided with `f64::to_bits(0.0) == 0`,
/// which would have made a true residual of exactly 0 (mathematically
/// possible if β_predicted matched β_converged element-wise) silently
/// indistinguishable from "predictor never reported". Any standard
/// quiet-NaN bit pattern works; we use the one Rust's `f64::NAN`
/// canonicalizes to (mantissa MSB = 1, sign = 0, exponent = all 1s).
///
/// `pub(crate)` so the bridge's `InnerProgressFeedback::snapshot` (in
/// `crate::rho_optimizer`) can reference the same constant —
/// both ends of this atomic must use the same sentinel discipline,
/// otherwise a residual-of-zero round-trips correctly through the
/// writer but the reader treats it as "no signal" and silently
/// drops the adaptive cap-margin signal.
pub(crate) const IFT_RESIDUAL_NO_SIGNAL_BITS: u64 = 0x7ff8_0000_0000_0000;

/// The LM damping the previous successful PIRLS solve at this surface ended
/// on, as the `initial_lm_lambda` warm start for the next one.
///
/// Returns `None` for a non-finite or non-positive `cached_lambda`, and when
/// the caller has not recorded feedback yet (`last_iters == 0` AND
/// `!last_converged`, the sentinel `clear_warm_start_adaptive_signals`
/// writes): PIRLS then starts undamped. Otherwise the value passes through
/// unchanged; PIRLS clamps it into the damping window the arithmetic resolves
/// (`loop_guard::MADSEN_DAMPING_FLOOR ..= MADSEN_DAMPING_CAP`).
pub(crate) fn lm_lambda_warm_start_hint(
    cached_lambda: f64,
    last_iters: usize,
    last_converged: bool,
) -> Option<f64> {
    if !cached_lambda.is_finite() || cached_lambda <= 0.0 {
        return None;
    }
    if last_iters == 0 && !last_converged {
        return None;
    }
    Some(cached_lambda)
}

pub(crate) fn predict_warm_start_beta_ift_inner_with_outcome(
    cache: &super::IftWarmStartCache,
    canonical_penalties: &[gam_terms::construction::CanonicalPenalty],
    new_rho: &Array1<f64>,
    p: usize,
    trust_radius: Option<f64>,
    factor_override: Option<&dyn gam_linalg::matrix::FactorizedSystem>,
) -> Option<(Coefficients, IftPredictionOutcome)> {
    // Cache populated but ρ not yet stamped (happens between
    // updatewarm_start_from and record_warm_start_rho on the first solve).
    // This is the *expected* race window during normal operation — silent
    // None is correct; emitting a marker would just be noise on every
    // first call.
    if cache.rho.is_empty() {
        return None;
    }
    let k = cache.rho.len();
    // Dimension consistency check. A mismatch here is a state-machine
    // bug signal — the cache was populated under a different penalty
    // layout than the predictor is being asked to use. Emit a structured
    // [IFT-REJECTED] marker so the bench runner counts these. If the
    // count is ever non-zero in production, we have a real inconsistency
    // in the cache invalidation chain; reset_surface, link change, and
    // similar should have wiped the cache before the layout shifted.
    if new_rho.len() != k {
        log::debug!(
            "[IFT-REJECTED] reason=rho_dim_mismatch new_rho_dim={} cache_rho_dim={}",
            new_rho.len(),
            k,
        );
        return None;
    }
    if canonical_penalties.len() != k {
        log::debug!(
            "[IFT-REJECTED] reason=penalty_dim_mismatch penalties_dim={} cache_rho_dim={}",
            canonical_penalties.len(),
            k,
        );
        return None;
    }
    if cache.beta_original.len() != p {
        log::debug!(
            "[IFT-REJECTED] reason=beta_dim_mismatch cache_beta_dim={} expected_p={}",
            cache.beta_original.len(),
            p,
        );
        return None;
    }

    // Trust-radius guard: beyond the measured radius (see
    // `WarmStartTrustState`) the flat seed is the better one, so the
    // prediction is rejected in toto. It is never partially clipped: a
    // clipped step is not the first-order prediction the radius measures.
    let mut max_abs_drho = 0.0_f64;
    let model_upper_bounds = current_outer_rho_model_upper_bounds_for_ift();
    let upper_active = |idx: usize| -> bool {
        model_upper_bounds
            .as_ref()
            .and_then(|bounds| bounds.get(idx))
            .is_some_and(|upper| cache.rho[idx] >= upper - 1.0e-8)
    };

    let drho: Array1<f64> = (0..k)
        .map(|i| {
            if upper_active(i) {
                return 0.0;
            }
            let d = new_rho[i] - cache.rho[i];
            if !d.is_finite() {
                max_abs_drho = f64::INFINITY;
                return f64::INFINITY;
            }
            if d.abs() > max_abs_drho {
                max_abs_drho = d.abs();
            }
            d
        })
        .collect();
    if !max_abs_drho.is_finite()
        || (max_abs_drho > 0.0 && trust_radius.is_some_and(|r| max_abs_drho >= r))
    {
        // Emit a structured reject marker so the bench runner can
        // count predictor rejections alongside accepts (the
        // `[IFT-QUALITY]` markers count only the accepts). The
        // accept/reject ratio at large scale tells us how often
        // the warm-start machinery is actually delivering, vs
        // falling through to flat warm-start at every accepted
        // outer iter.
        log::debug!(
            "[IFT-REJECTED] reason=large_drho max_drho={:.3e} cap={:.3e} drho_dim={}",
            max_abs_drho,
            trust_radius.unwrap_or(f64::INFINITY),
            k,
        );
        return None;
    }

    // Build Σ_k Δρ_k · e^{ρ_cur_k} · S_k · β_cur in the ORIGINAL basis.
    // Aggregating into a single rhs lets us factor H once and back-solve
    // exactly once, instead of k times. Mathematically:
    //   Σ_k Δρ_k H^{-1} v_k = H^{-1} (Σ_k Δρ_k v_k)
    // since H^{-1} is linear in its rhs.
    let beta_cur = &cache.beta_original;
    let mut rhs_original = Array1::<f64>::zeros(p);
    let mut any_active = false;
    // Use the precomputed `S_k · β_cur` blocks (cache write-time
    // hook) when available. Falls back to recomputing the local
    // mat-vec when the cache predates this commit's writer hook
    // (None) or the precomputation length disagrees with the
    // current canonical_penalties (defensive: guards against
    // racing replace events).
    let precomputed_ok = match &cache.lambda_s_beta_blocks {
        Some(blocks) => blocks.len() == canonical_penalties.len(),
        None => false,
    };
    for (idx, cp) in canonical_penalties.iter().enumerate() {
        let dr = drho[idx];
        // A component whose Δρ_k is exactly zero contributes nothing to the
        // right-hand side.
        if dr == 0.0 {
            continue;
        }
        any_active = true;
        let r = &cp.col_range;
        // S_k · β_cur is block-local: only β_cur[r] contributes,
        // and the result lives in r as well.
        let scale = dr * cache.rho[idx].exp();
        let mut rhs_slice = rhs_original.slice_mut(s![r.start..r.end]);
        if precomputed_ok {
            let blocks = cache.lambda_s_beta_blocks.as_ref().expect(
                "precomputed_ok is set only when lambda_s_beta_blocks is Some with a \
                 matching block length",
            );
            let sb_block = &blocks[idx];
            // Defensive: a fresh canonical_penalty may have a different
            // col_range size than the cache's precomputation captured.
            // If so, fall through to the recompute path for this
            // index. (Should not happen in practice — the cache is
            // invalidated whenever the penalty layout changes.)
            if sb_block.len() == rhs_slice.len() {
                for (target, src) in rhs_slice.iter_mut().zip(sb_block.iter()) {
                    *target += scale * *src;
                }
                continue;
            }
        }
        let beta_block = beta_cur.slice(s![r.start..r.end]);
        let sb_block = cp.local.dot(&beta_block);
        for (target, src) in rhs_slice.iter_mut().zip(sb_block.iter()) {
            *target += scale * *src;
        }
    }

    if !any_active {
        // All Δρ are below the eps floor — predictor reduces to identity.
        // Returning the cached β here is equivalent to the flat warm-start
        // and slightly better than the tangent-line predictor (which the
        // caller would otherwise try), since the IFT cache reflects a
        // genuinely converged solve.
        //
        // Emit a structured no-op marker so the bench runner's accept /
        // reject ratio (commit fec27c97) can distinguish:
        //   accept  → predictor produced a non-identity β prediction
        //   reject  → predictor fell through to caller's tangent-line / flat
        //   noop    → predictor returned identity (this branch). The outer
        //             made an effectively-zero ρ-step; warm-start was free.
        // Without this marker, "noop" calls would inflate the accept count
        // because the predictor returns Some(β) — masking how often the
        // outer is actually exercising the linearization.
        log::debug!(
            "[IFT-NOOP] reason=all_drho_below_eps max_drho={:.3e} drho_dim={}",
            max_abs_drho,
            k,
        );
        return Some((
            Coefficients::new(beta_cur.clone()),
            IftPredictionOutcome::Noop,
        ));
    }

    if !rhs_original.iter().all(|v| v.is_finite()) {
        log::debug!(
            "[IFT-REJECTED] reason=non_finite_rhs max_drho={:.3e} drho_dim={}",
            max_abs_drho,
            k,
        );
        return None;
    }

    // Convert rhs to the basis H_pen lives in, solve, convert back.
    let solve_in_original = cache.frame_was_original;
    let rhs_in_h_basis = if solve_in_original {
        rhs_original
    } else {
        // rhs_tfd = qs^T · rhs_original. Dimension check: qs is p×p.
        if cache.qs.nrows() != p || cache.qs.ncols() != p {
            log::debug!(
                "[IFT-REJECTED] reason=qs_dim_mismatch qs_dim={}x{} expected_p={}",
                cache.qs.nrows(),
                cache.qs.ncols(),
                p,
            );
            return None;
        }
        cache.qs.t().dot(&rhs_original)
    };

    // Use the caller's pre-built factor when present (the method-level
    // wrapper threads in a cached Cholesky); otherwise factorize inline.
    let owned_factor;
    let factor_ref: &dyn gam_linalg::matrix::FactorizedSystem = match factor_override {
        Some(f) => f,
        None => {
            // Same cached PIRLS Hessian as the `_with_factor` path above.
            let cached_assembly = gam_linalg::roundoff::SymmetricAssembly::penalized_gram(
                0,
                cache.penalized_hessian_transformed.nrows(),
            );
            let cached_factor = cache
                .penalized_hessian_transformed
                .factorize(cached_assembly);
            owned_factor = match cached_factor {
                Ok(f) => f,
                Err(_) => {
                    log::debug!(
                        "[IFT-REJECTED] reason=hessian_factorize_failed max_drho={:.3e} drho_dim={}",
                        max_abs_drho,
                        k,
                    );
                    return None;
                }
            };
            owned_factor.as_ref()
        }
    };
    let solution_in_h_basis = match factor_ref.solve(&rhs_in_h_basis) {
        Ok(u) => u,
        Err(_) => {
            log::debug!(
                "[IFT-REJECTED] reason=hessian_solve_failed max_drho={:.3e} drho_dim={}",
                max_abs_drho,
                k,
            );
            return None;
        }
    };
    let solution_original = if solve_in_original {
        solution_in_h_basis
    } else {
        cache.qs.dot(&solution_in_h_basis)
    };

    if !solution_original.iter().all(|v| v.is_finite()) {
        log::debug!(
            "[IFT-REJECTED] reason=non_finite_solution max_drho={:.3e} drho_dim={}",
            max_abs_drho,
            k,
        );
        return None;
    }

    // β_predict = β_cur − H^{-1} · (Σ_k Δρ_k e^{ρ_k} S_k β_cur).
    // (The sign convention: dβ/dρ_k = −H^{-1}(e^{ρ_k}S_k β), so
    //  Δβ = −Σ_k Δρ_k H^{-1}(e^{ρ_k}S_k β) = −solution_original.)
    let mut predicted = beta_cur.clone();
    for (target, &correction) in predicted.iter_mut().zip(solution_original.iter()) {
        *target -= correction;
    }
    if !predicted.iter().all(|v| v.is_finite()) {
        log::debug!(
            "[IFT-REJECTED] reason=non_finite_predicted max_drho={:.3e} drho_dim={}",
            max_abs_drho,
            k,
        );
        return None;
    }
    log::trace!(
        "[warm-start] IFT prediction: max|Δρ|={:.3e}, ‖rhs‖={:.3e}, ‖Δβ‖={:.3e}",
        max_abs_drho,
        rhs_in_h_basis.dot(&rhs_in_h_basis).sqrt(),
        solution_original.dot(&solution_original).sqrt(),
    );
    Some((
        Coefficients::new(predicted),
        IftPredictionOutcome::Predicted,
    ))
}

pub(crate) fn predict_warm_start_beta_ift_from_mode_response_cols(
    cache: &super::IftWarmStartCache,
    new_rho: &Array1<f64>,
    p: usize,
    trust_radius: Option<f64>,
    rho_mode_response_cols: &Array2<f64>,
) -> Option<(Coefficients, IftPredictionOutcome)> {
    if cache.rho.is_empty() {
        return None;
    }
    let k = cache.rho.len();
    if new_rho.len() != k {
        log::debug!(
            "[IFT-REJECTED] reason=rho_dim_mismatch new_rho_dim={} cache_rho_dim={}",
            new_rho.len(),
            k,
        );
        return None;
    }
    if cache.beta_original.len() != p {
        log::debug!(
            "[IFT-REJECTED] reason=beta_dim_mismatch cache_beta_dim={} expected_p={}",
            cache.beta_original.len(),
            p,
        );
        return None;
    }
    if rho_mode_response_cols.nrows() != p || rho_mode_response_cols.ncols() != k {
        return None;
    }

    let mut max_abs_drho = 0.0_f64;
    let model_upper_bounds = current_outer_rho_model_upper_bounds_for_ift();
    let upper_active = |idx: usize| -> bool {
        model_upper_bounds
            .as_ref()
            .and_then(|bounds| bounds.get(idx))
            .is_some_and(|upper| cache.rho[idx] >= upper - 1.0e-8)
    };

    let drho: Array1<f64> = (0..k)
        .map(|i| {
            if upper_active(i) {
                return 0.0;
            }
            let d = new_rho[i] - cache.rho[i];
            if !d.is_finite() {
                max_abs_drho = f64::INFINITY;
                return f64::INFINITY;
            }
            if d.abs() > max_abs_drho {
                max_abs_drho = d.abs();
            }
            d
        })
        .collect();
    if !max_abs_drho.is_finite()
        || (max_abs_drho > 0.0 && trust_radius.is_some_and(|r| max_abs_drho >= r))
    {
        log::debug!(
            "[IFT-REJECTED] reason=large_drho max_drho={:.3e} cap={:.3e} drho_dim={}",
            max_abs_drho,
            trust_radius.unwrap_or(f64::INFINITY),
            k,
        );
        return None;
    }

    if drho.iter().all(|d| *d == 0.0) {
        log::debug!(
            "[IFT-NOOP] reason=all_drho_zero max_drho={:.3e} drho_dim={}",
            max_abs_drho,
            k,
        );
        return Some((
            Coefficients::new(cache.beta_original.clone()),
            IftPredictionOutcome::Noop,
        ));
    }

    let solution_original = rho_mode_response_cols.dot(&drho);
    if !solution_original.iter().all(|v| v.is_finite()) {
        return None;
    }

    let mut predicted = cache.beta_original.clone();
    for (target, &correction) in predicted.iter_mut().zip(solution_original.iter()) {
        *target -= correction;
    }
    if !predicted.iter().all(|v| v.is_finite()) {
        log::debug!(
            "[IFT-REJECTED] reason=non_finite_predicted max_drho={:.3e} drho_dim={}",
            max_abs_drho,
            k,
        );
        return None;
    }
    log::trace!(
        "[warm-start] IFT prediction reused mode responses: max|Δρ|={:.3e}, ‖Δβ‖={:.3e}",
        max_abs_drho,
        solution_original.dot(&solution_original).sqrt(),
    );
    Some((
        Coefficients::new(predicted),
        IftPredictionOutcome::Predicted,
    ))
}

#[cfg(test)]
mod firth_hessian_direction_reuse_tests {
    use super::*;
    use gam_problem::{InverseLink, StandardLink};
    use gam_terms::construction::CanonicalPenalty;
    use ndarray::{Array1, Array2};

    // Small deterministic logit design used to exercise the Firth outer-Hessian
    // direction path that #1575 made redundant-free.
    fn synthetic_logit_setup() -> (
        Array2<f64>,
        Array1<f64>,
        super::super::FirthDenseOperator,
        Vec<CanonicalPenalty>,
        Vec<f64>,
    ) {
        let n = 24usize;
        let p = 6usize;
        let mut x = Array2::<f64>::zeros((n, p));
        for i in 0..n {
            let t = (i as f64) / (n as f64 - 1.0);
            x[[i, 0]] = 1.0;
            x[[i, 1]] = t;
            x[[i, 2]] = t * t;
            x[[i, 3]] = (3.0 * t).sin();
            x[[i, 4]] = (2.0 * t).cos();
            x[[i, 5]] = (t - 0.5).abs();
        }
        // A bounded β keeps η finite so the logit weights are strictly positive
        // (the regime the Firth reduced-Fisher operator is built for).
        let beta = Array1::from(vec![0.2_f64, -0.4, 0.3, 0.1, -0.2, 0.15]);
        let eta = x.dot(&beta);
        let op = super::super::FirthDenseOperator::build_for_link(
            &InverseLink::Standard(StandardLink::Logit),
            &x,
            &eta,
        )
        .expect("firth operator");

        // Two block-local canonical penalties (k = 2) over disjoint coordinate
        // ranges, mirroring how distinct smooths map onto coefficient blocks.
        let mut root_a = Array2::<f64>::zeros((2, p));
        root_a[[0, 1]] = 1.0;
        root_a[[1, 2]] = 1.0;
        let mut root_b = Array2::<f64>::zeros((2, p));
        root_b[[0, 3]] = 1.0;
        root_b[[1, 4]] = 1.0;
        let penalties = vec![
            CanonicalPenalty::from_dense_root(root_a, p),
            CanonicalPenalty::from_dense_root(root_b, p),
        ];
        let lambdas = vec![0.7_f64, 1.3_f64];
        (x, beta, op, penalties, lambdas)
    }

    // A test `H₀` (any SPD matrix) with the Jeffreys curvature split off:
    // `H_F = H₀ − H_φ`, both as certified factors, the way
    // `tierney_kadane_terms` hands them to the correction.
    fn firth_test_factors(
        op: &super::super::FirthDenseOperator,
        h_0: &Array2<f64>,
    ) -> (Array2<f64>, TkSpdFactor, TkSpdFactor) {
        let hphi = op.hphi_at_mode().expect("finite Jeffreys curvature");
        let h_f = TkSpdFactor::new(&(h_0 - &hphi), "the test H_F").expect("SPD test H_F");
        let h_0 = TkSpdFactor::new(h_0, "the test H_0").expect("SPD test H_0");
        (hphi, h_f, h_0)
    }

    // The #1575 fix replaces per-(i,j)-pair rebuilds of the per-penalty Firth
    // directions with a single precomputed reuse. This locks in the invariant
    // that makes the substitution exact: a reused FirthDirection feeds
    // hphisecond_direction_apply to the same bits as a freshly rebuilt one.
    #[test]
    fn reused_firth_direction_matches_freshly_rebuilt_second_derivative() {
        let (x, _beta, op, _pen, _lam) = synthetic_logit_setup();
        let p = x.ncols();
        // Two distinct β-directions, exactly as eta_i[i]/eta_i[j] would be.
        let deta_i = x.dot(&Array1::from(vec![0.5, -0.1, 0.2, 0.0, 0.3, -0.4]));
        let deta_j = x.dot(&Array1::from(vec![-0.2, 0.4, -0.3, 0.1, 0.0, 0.25]));

        // Reuse path (what the fixed loop does): build each direction once.
        let dir_i_once = op.direction_from_deta(deta_i.clone());
        let dir_j_once = op.direction_from_deta(deta_j.clone());
        let eye = Array2::<f64>::eye(p);
        let reused = op.hphisecond_direction_apply(&dir_i_once, &dir_j_once, &eye);

        // Rebuild path (the pre-fix loop body): build fresh directions per use.
        let fresh = op.hphisecond_direction_apply(
            &op.direction_from_deta(deta_i.clone()),
            &op.direction_from_deta(deta_j.clone()),
            &eye,
        );

        assert_eq!(
            reused, fresh,
            "reusing a precomputed FirthDirection must be bit-identical to rebuilding it"
        );
        // Sanity: the operator is doing real work (not returning zeros).
        assert!(
            reused.iter().any(|v| v.abs() > 0.0),
            "second directional derivative should be non-trivial"
        );
        assert!(
            reused.iter().all(|v| v.is_finite()),
            "second directional derivative must be finite"
        );
    }

    // Drives the full changed function end-to-end and checks the Firth outer
    // Hessian it produces is symmetric and finite. Exercises the precompute-
    // -and-reuse path for every (i,j) pair (k=2 -> 3 pairs, each reusing the
    // 2 precomputed directions).
    #[test]
    fn tk_hessian_rho_canonical_logit_firth_is_symmetric_and_finite() {
        let (x, beta, op, penalties, lambdas) = synthetic_logit_setup();
        let n = x.nrows();
        // Tierney-Kadane derivative arrays for the canonical logit working
        // model; any smooth bounded values suffice to exercise the assembly.
        let c_array = Array1::from_elem(n, 0.05_f64);
        let d_array = Array1::from_elem(n, -0.02_f64);
        let e_array = Array1::from_elem(n, 0.01_f64);
        let f_array = Array1::from_elem(n, -0.005_f64);

        // An explicit SPD H to invert: Xᵀ diag(w) X + ridge, solved via faer.
        let p = x.ncols();
        let xtwx = RemlState::tk_xt_diag_x(&x, &op.pirls_hat_diag());
        let mut h = xtwx;
        for d in 0..p {
            h[[d, d]] += 1.0;
        }
        let (hphi, h_f, h_0) = firth_test_factors(&op, &h);

        let hess = RemlState::tk_hessian_rho_canonical_logit(
            &x,
            &c_array,
            &d_array,
            &e_array,
            &f_array,
            &penalties,
            &lambdas,
            &beta,
            &op,
            &hphi,
            &h_f,
            &h_0,
        )
        .expect("tk hessian");

        let k = penalties.len();
        assert_eq!(hess.dim(), (k, k));
        assert!(
            hess.iter().all(|v| v.is_finite()),
            "Firth outer Hessian must be finite: {hess:?}"
        );
        for i in 0..k {
            for j in 0..k {
                assert!(
                    (hess[[i, j]] - hess[[j, i]]).abs() <= 1e-9,
                    "Firth outer Hessian must be symmetric: ({i},{j}) {} vs {}",
                    hess[[i, j]],
                    hess[[j, i]]
                );
            }
        }
    }

    // A wider logit design with k=4 penalties, exercising the Rayon-fanned
    // first-derivative (h_i) loops and the per-direction Firth trace jet of
    // `tk_hessian_rho_canonical_logit` (#1575).
    fn synthetic_logit_setup_k4() -> (
        Array2<f64>,
        Array1<f64>,
        super::super::FirthDenseOperator,
        Vec<CanonicalPenalty>,
        Vec<f64>,
    ) {
        let n = 96usize;
        let p = 9usize;
        let mut x = Array2::<f64>::zeros((n, p));
        for i in 0..n {
            let t = (i as f64) / (n as f64 - 1.0);
            x[[i, 0]] = 1.0;
            x[[i, 1]] = t;
            x[[i, 2]] = t * t;
            x[[i, 3]] = (3.0 * t).sin();
            x[[i, 4]] = (2.0 * t).cos();
            x[[i, 5]] = (t - 0.5).abs();
            x[[i, 6]] = (5.0 * t).sin();
            x[[i, 7]] = (4.0 * t).cos();
            x[[i, 8]] = t * t * t;
        }
        let beta = Array1::from(vec![0.2_f64, -0.4, 0.3, 0.1, -0.2, 0.15, 0.05, -0.1, 0.12]);
        let eta = x.dot(&beta);
        let op = super::super::FirthDenseOperator::build_for_link(
            &InverseLink::Standard(StandardLink::Logit),
            &x,
            &eta,
        )
        .expect("firth operator");

        // Four block-local canonical penalties (k = 4) over disjoint coordinate
        // ranges (cols 1..2, 3..4, 5..6, 7..8).
        let mut penalties = Vec::with_capacity(4);
        for (a, b) in [(1usize, 2usize), (3, 4), (5, 6), (7, 8)] {
            let mut root = Array2::<f64>::zeros((2, p));
            root[[0, a]] = 1.0;
            root[[1, b]] = 1.0;
            penalties.push(CanonicalPenalty::from_dense_root(root, p));
        }
        let lambdas = vec![0.7_f64, 1.3, 0.5, 1.1];
        (x, beta, op, penalties, lambdas)
    }

    fn tk_hessian_for_k4_setup(
        x: &Array2<f64>,
        beta: &Array1<f64>,
        op: &super::super::FirthDenseOperator,
        penalties: &[CanonicalPenalty],
        lambdas: &[f64],
    ) -> Array2<f64> {
        let n = x.nrows();
        let p = x.ncols();
        let c_array = Array1::from_elem(n, 0.05_f64);
        let d_array = Array1::from_elem(n, -0.02_f64);
        let e_array = Array1::from_elem(n, 0.01_f64);
        let f_array = Array1::from_elem(n, -0.005_f64);
        let xtwx = RemlState::tk_xt_diag_x(x, &op.pirls_hat_diag());
        let mut h = xtwx;
        for d in 0..p {
            h[[d, d]] += 1.0;
        }
        let (hphi, h_f, h_0) = firth_test_factors(op, &h);
        RemlState::tk_hessian_rho_canonical_logit(
            x,
            &c_array,
            &d_array,
            &e_array,
            &f_array,
            penalties,
            lambdas,
            beta,
            op,
            &hphi,
            &h_f,
            &h_0,
        )
        .expect("tk hessian")
    }

    // #2900: `tk_rho_hessian_pair_tensor` and `tk_rho_hessian_pair_blocks` must
    // both reproduce the row-pair jet sum they replace,
    // `¹⁄₁₂ Σ_ij (c_i c_j K_ij³).h`, expanded here term for term with the
    // `Jet::mul` rule. The fixture is synthetic, and the reference is that block
    // alone, so agreement cannot be carried by other Hessian terms. The magnitude
    // floor keeps it from passing on zeros.
    #[test]
    fn tk_rho_hessian_pair_tensor_matches_the_row_pair_jet_sum_2900() {
        // 30 rows fit one `BASE_CHUNK` block; 300 rows span several row blocks
        // and column tiles, including a ragged last tile.
        for n in [30usize, 300] {
            tk_rho_hessian_pair_routes_match_the_row_pair_jet_sum(n);
        }
    }

    fn tk_rho_hessian_pair_routes_match_the_row_pair_jet_sum(n: usize) {
        let p = 4usize;
        let k = 2usize;
        let x = Array2::from_shape_fn((n, p), |(i, j)| {
            ((i as f64 + 1.0) * (j as f64 + 0.5) * 0.37).sin()
        });
        let sym = |seed: f64, diag: f64| {
            Array2::from_shape_fn((p, p), |(a, b)| {
                0.1 * (((a + b) as f64 + seed) * 0.8).cos() + if a == b { diag } else { 0.0 }
            })
        };
        let k_mat = sym(0.3, 1.2);
        let k_i: Vec<Array2<f64>> = (0..k).map(|a| sym(1.1 + a as f64, 0.2)).collect();
        let k_ij: Vec<Vec<Array2<f64>>> = (0..k)
            .map(|a| (0..k).map(|b| sym(2.3 + (a + b) as f64, 0.1)).collect())
            .collect();
        let xk0 = x.dot(&k_mat);
        let xka: Vec<Array2<f64>> = k_i.iter().map(|ki| x.dot(ki)).collect();
        let c_v = Array1::from_shape_fn(n, |i| 0.2 + 0.1 * ((i as f64) * 0.61).sin());
        let c_g = Array2::from_shape_fn((n, k), |(i, a)| 0.05 * ((i as f64) * (a as f64 + 0.9)).cos());
        let c_h = ndarray::Array3::from_shape_fn((n, k, k), |(i, a, b)| {
            0.03 * ((i as f64) * ((a + b) as f64 + 0.4)).sin()
        });

        let mut reference = Array2::<f64>::zeros((k, k));
        for i in 0..n {
            for j in 0..n {
                let kv = x.row(i).dot(&xk0.row(j));
                let ka: Vec<f64> = (0..k).map(|a| x.row(i).dot(&xka[a].row(j))).collect();
                let cc_v = c_v[i] * c_v[j];
                let cc_g: Vec<f64> = (0..k).map(|a| c_g[[i, a]] * c_v[j] + c_v[i] * c_g[[j, a]]).collect();
                for a in 0..k {
                    for b in 0..k {
                        let kab = x.row(i).dot(&k_ij[a][b].dot(&x.row(j)));
                        let cc_h = c_h[[i, a, b]] * c_v[j]
                            + c_v[i] * c_h[[j, a, b]]
                            + c_g[[i, a]] * c_g[[j, b]]
                            + c_g[[j, a]] * c_g[[i, b]];
                        let q_h = 3.0 * kv * kv * kab + 6.0 * kv * ka[a] * ka[b];
                        let q_g_a = 3.0 * kv * kv * ka[a];
                        let q_g_b = 3.0 * kv * kv * ka[b];
                        reference[[a, b]] += (cc_h * kv * kv * kv
                            + q_h * cc_v
                            + cc_g[a] * q_g_b
                            + q_g_a * cc_g[b])
                            / 12.0;
                    }
                }
            }
        }

        // Each route returns the block less its `¼ ⟨K_ab, W⟩` term together with
        // `W`, so the reference is matched only once `W` is traced against `K_ab`.
        let tensor = RemlState::tk_rho_hessian_pair_tensor(&x, &xk0, &xka, &c_v, &c_g, &c_h)
            .expect("tensor pair block")
            .expect("the ledger admits a 4-column design tensor");
        let blocks = RemlState::tk_rho_hessian_pair_blocks(&x, &xk0, &xka, &c_v, &c_g, &c_h)
            .expect("row-block pair block");
        for (route, (block, w)) in [("tensor", &tensor), ("row blocks", &blocks)] {
            for a in 0..k {
                for b in 0..k {
                    let left = reference[[a, b]];
                    let right = block[[a, b]] + 0.25 * (&k_ij[a][b] * w).sum();
                    assert!(left.abs() > 1e-6, "reference[{a},{b}] = {left:e} is too small to compare");
                    let rel = (left - right).abs() / left.abs();
                    assert!(
                        rel < 1e-10,
                        "n={n} pair block[{a},{b}]: row-pair jets {left:.15e}, {route} {right:.15e}, rel {rel:e}"
                    );
                }
            }
        }
    }

    // #2900: the whole ρ-Hessian on the k=4 Firth fixture through both routes. The
    // returned route shows the tensor path ran. The block itself is pinned by the
    // synthetic test above; this one pins its wiring into the jet assembly.
    #[test]
    fn tk_hessian_tensor_route_matches_row_pairs_2900() {
        let (x, beta, op, penalties, lambdas) = synthetic_logit_setup_k4();
        let n = x.nrows();
        let p = x.ncols();
        let c_array = Array1::from_shape_fn(n, |i| 0.05 + 0.02 * ((i as f64) * 0.37).sin());
        let d_array = Array1::from_shape_fn(n, |i| -0.02 + 0.01 * ((i as f64) * 0.53).cos());
        let e_array = Array1::from_shape_fn(n, |i| 0.01 + 0.004 * ((i as f64) * 0.71).sin());
        let f_array = Array1::from_shape_fn(n, |i| -0.005 + 0.002 * ((i as f64) * 0.29).cos());
        let mut h = RemlState::tk_xt_diag_x(&x, &op.pirls_hat_diag());
        for d in 0..p {
            h[[d, d]] += 1.0;
        }
        let (hphi, h_f, h_0) = firth_test_factors(&op, &h);
        let hessian = |route: TkRowPairRoute| {
            RemlState::tk_hessian_rho_canonical_logit_with_route(
                &x,
                &c_array,
                &d_array,
                &e_array,
                &f_array,
                &penalties,
                &lambdas,
                &beta,
                &op,
                &hphi,
                &h_f,
                &h_0,
                route,
            )
            .expect("tk hessian")
        };
        let (pairs, pairs_route) = hessian(TkRowPairRoute::RowPairs);
        let (tensor, tensor_route) = hessian(TkRowPairRoute::Tensor);
        assert_eq!(pairs_route, TkRowPairRoute::RowPairs);
        assert_eq!(
            tensor_route,
            TkRowPairRoute::Tensor,
            "the ledger must admit the fixture's design tensors"
        );
        let k = penalties.len();
        assert_eq!(tensor.dim(), (k, k));
        for a in 0..k {
            for b in 0..k {
                let left = pairs[[a, b]];
                let right = tensor[[a, b]];
                assert!(left.abs() > 1e-12, "H[{a},{b}] = {left:e} is too small to compare");
                let rel = (left - right).abs() / left.abs();
                assert!(
                    rel < 1e-9,
                    "TK rho-Hessian[{a},{b}]: row pairs {left:.15e}, tensor {right:.15e}, rel {rel:e}"
                );
            }
        }
    }

    /// The TK ρ-Hessian with every second derivative materialized: `Ḧ₀,ab`,
    /// `Ḧ_φ,ab` and `K_ab = K Ḣ₀,b K Ḣ₀,a K + K Ḣ₀,a K Ḣ₀,b K − K Ḧ₀,ab K`, the
    /// determinant part's two second-derivative traces taken against those
    /// blocks, and the jet sums expanded by hand: `−⅛ Σ d h²`, the pair block
    /// (its `K_ab` term traced directly) and `⅛ qᵀKq`. The production assembly
    /// forms none of them, so this pins both of its identities: the trace
    /// `⟨K_ab, Π⟩` and the row-leverage reading of `tr(M Ḧ)`.
    fn tk_hessian_materialized_reference(
        x: &Array2<f64>,
        c: &Array1<f64>,
        d: &Array1<f64>,
        e: &Array1<f64>,
        f: &Array1<f64>,
        penalties: &[CanonicalPenalty],
        lambdas: &[f64],
        beta: &Array1<f64>,
        firth_op: &super::super::FirthDenseOperator,
        hphi: &Array2<f64>,
        h_f: &TkSpdFactor,
        h_0: &TkSpdFactor,
    ) -> Array2<f64> {
        let n = x.nrows();
        let p = x.ncols();
        let k = penalties.len();
        let k_mat = h_0.inverse();
        let g_f = h_f.inverse();
        let a_mats: Vec<Array2<f64>> = (0..k)
            .map(|a| RemlState::tk_penalty_dense(&penalties[a], lambdas[a], p))
            .collect();
        let mode_rhs: Vec<Array1<f64>> = (0..k)
            .map(|a| RemlState::tk_penalty_mode_rhs(&penalties[a], lambdas[a], beta, p))
            .collect();
        let v: Vec<Array1<f64>> = mode_rhs.iter().map(|rhs| h_f.solve_vec(rhs)).collect();
        let eta: Vec<Array1<f64>> = (0..k).map(|a| -x.dot(&v[a])).collect();
        let dirs: Vec<super::super::FirthDirection> = eta
            .iter()
            .map(|deta| firth_op.direction_from_deta(deta.clone()))
            .collect();
        let eye = Array2::<f64>::eye(p);
        let sym = |mut m: Array2<f64>| {
            gam_linalg::matrix::symmetrize_in_place(&mut m);
            m
        };
        let h0_a: Vec<Array2<f64>> = (0..k)
            .map(|a| sym(&a_mats[a] + &RemlState::tk_xt_diag_x(x, &(c * &eta[a]))))
            .collect();
        let phi_a: Vec<Array2<f64>> = dirs
            .iter()
            .map(|dir| firth_op.hphi_direction(dir))
            .collect();
        let hf_a: Vec<Array2<f64>> = h0_a.iter().zip(&phi_a).map(|(h0, phi)| h0 - phi).collect();
        let mut beta_ab = vec![vec![Array1::<f64>::zeros(p); k]; k];
        let mut h0_ab = vec![vec![Array2::<f64>::zeros((p, p)); k]; k];
        let mut phi_ab = vec![vec![Array2::<f64>::zeros((p, p)); k]; k];
        let mut k_ab = vec![vec![Array2::<f64>::zeros((p, p)); k]; k];
        for i in 0..k {
            for j in 0..=i {
                let mut rhs = hf_a[j].dot(&v[i]) + a_mats[i].dot(&v[j]);
                if i == j {
                    rhs -= &mode_rhs[i];
                }
                let bij = h_f.solve_vec(&rhs);
                let eta_ij = x.dot(&bij);
                let mut h0 =
                    RemlState::tk_xt_diag_x(x, &(c * &eta_ij + &(d * &(&eta[i] * &eta[j]))));
                if i == j {
                    h0 += &a_mats[i];
                }
                let h0 = sym(h0);
                let phi = sym(
                    firth_op.hphi_direction(&firth_op.direction_from_deta(eta_ij))
                        + firth_op.hphisecond_direction_apply(&dirs[i], &dirs[j], &eye),
                );
                let kh_i = k_mat.dot(&h0_a[i]).dot(&k_mat);
                let kh_j = k_mat.dot(&h0_a[j]).dot(&k_mat);
                let kij = sym(
                    k_mat.dot(&h0_a[j]).dot(&kh_i) + k_mat.dot(&h0_a[i]).dot(&kh_j)
                        - k_mat.dot(&h0).dot(&k_mat),
                );
                for (a, b) in [(i, j), (j, i)] {
                    beta_ab[a][b] = bij.clone();
                    h0_ab[a][b] = h0.clone();
                    phi_ab[a][b] = phi.clone();
                    k_ab[a][b] = kij.clone();
                }
            }
        }
        // Determinant part: `tr(M_H Ḧ₀,ab) + tr(M_φ Ḧ_φ,ab)` against the
        // materialized blocks, plus the first-derivative products.
        let sigma = k_mat.dot(hphi);
        let m_h = 0.5 * (&k_mat - &g_f + &sigma.dot(&k_mat));
        let m_phi = 0.5 * (&g_f - &k_mat);
        let p_mats: Vec<Array2<f64>> = h0_a.iter().map(|h| k_mat.dot(h)).collect();
        let q_mats: Vec<Array2<f64>> = hf_a.iter().map(|h| g_f.dot(h)).collect();
        let r_mats: Vec<Array2<f64>> = phi_a.iter().map(|h| k_mat.dot(h)).collect();
        let ps_mats: Vec<Array2<f64>> = p_mats.iter().map(|pm| pm.dot(&sigma)).collect();
        let mut det_hessian = Array2::<f64>::zeros((k, k));
        for a in 0..k {
            for b in 0..k {
                det_hessian[[a, b]] = tk_trace_product(&m_h, &h0_ab[a][b])
                    + tk_trace_product(&m_phi, &phi_ab[a][b])
                    + 0.5
                        * (tk_trace_product(&q_mats[b], &q_mats[a])
                            - tk_trace_product(&p_mats[b], &p_mats[a])
                            - tk_trace_product(&ps_mats[b], &p_mats[a])
                            - tk_trace_product(&ps_mats[a], &p_mats[b])
                            + tk_trace_product(&r_mats[b], &p_mats[a])
                            + tk_trace_product(&p_mats[b], &r_mats[a]));
            }
        }
        let k_a: Vec<Array2<f64>> = h0_a
            .iter()
            .map(|h| sym(-k_mat.dot(h).dot(&k_mat)))
            .collect();
        let xi = |row: usize| x.row(row).to_owned();
        // Per-row jets `(value, gradient, Hessian)` of η, h, c and d.
        let mut total = Array2::<f64>::zeros((k, k));
        let mut c_g = Array2::<f64>::zeros((n, k));
        let mut c_h = ndarray::Array3::<f64>::zeros((n, k, k));
        let mut ch_v = Array1::<f64>::zeros(n);
        let mut ch_g = Array2::<f64>::zeros((n, k));
        let mut ch_h = ndarray::Array3::<f64>::zeros((n, k, k));
        for row in 0..n {
            let x_row = xi(row);
            let h_v = x_row.dot(&k_mat.dot(&x_row));
            let h_g: Vec<f64> = (0..k).map(|a| x_row.dot(&k_a[a].dot(&x_row))).collect();
            for a in 0..k {
                c_g[[row, a]] = d[row] * eta[a][row];
            }
            let d_g: Vec<f64> = (0..k).map(|a| e[row] * eta[a][row]).collect();
            ch_v[row] = c[row] * h_v;
            for a in 0..k {
                ch_g[[row, a]] = c_g[[row, a]] * h_v + c[row] * h_g[a];
            }
            for a in 0..k {
                for b in 0..k {
                    let eta_ab = x_row.dot(&beta_ab[a][b]);
                    let h_h = x_row.dot(&k_ab[a][b].dot(&x_row));
                    c_h[[row, a, b]] = d[row] * eta_ab + e[row] * eta[a][row] * eta[b][row];
                    let d_h = e[row] * eta_ab + f[row] * eta[a][row] * eta[b][row];
                    // `-⅛ d h²`.
                    total[[a, b]] -= 0.125
                        * (d_h * h_v * h_v
                            + 2.0 * h_v * (d_g[a] * h_g[b] + d_g[b] * h_g[a])
                            + 2.0 * d[row] * (h_g[a] * h_g[b] + h_v * h_h));
                    ch_h[[row, a, b]] = c_h[[row, a, b]] * h_v
                        + c_g[[row, a]] * h_g[b]
                        + c_g[[row, b]] * h_g[a]
                        + c[row] * h_h;
                }
            }
        }
        // `¹⁄₁₂ Σ_ij c_i c_j K_ij³`: the row-block route, pinned against the
        // row-pair jet sum by its own test, with `¼ ⟨K_ab, W⟩` traced here.
        let xk0 = x.dot(&k_mat);
        let xka: Vec<Array2<f64>> = k_a.iter().map(|ka| x.dot(ka)).collect();
        let (pairs, w) =
            RemlState::tk_rho_hessian_pair_blocks(x, &xk0, &xka, c, &c_g, &c_h).expect("pairs");
        total += &pairs;
        // `⅛ qᵀKq` with `q = Xᵀ(c ∘ h)`.
        let q_v = x.t().dot(&ch_v);
        let q_g: Vec<Array1<f64>> = (0..k).map(|a| x.t().dot(&ch_g.column(a))).collect();
        for a in 0..k {
            for b in 0..k {
                total[[a, b]] += 0.25 * (&k_ab[a][b] * &w).sum();
                let q_h = x
                    .t()
                    .dot(&Array1::from_shape_fn(n, |row| ch_h[[row, a, b]]));
                total[[a, b]] += 0.125
                    * (2.0 * q_h.dot(&k_mat.dot(&q_v))
                        + 2.0 * q_g[a].dot(&k_mat.dot(&q_g[b]))
                        + 2.0 * q_g[a].dot(&k_a[b].dot(&q_v))
                        + 2.0 * q_g[b].dot(&k_a[a].dot(&q_v))
                        + q_v.dot(&k_ab[a][b].dot(&q_v)));
            }
        }
        det_hessian - &total
    }

    // The trace-only ρ-Hessian, which never forms `Ḧ₀,ab`, `Ḧ_φ,ab` or `K_ab`,
    // equals the materialized reference to round-off.
    #[test]
    fn tk_hessian_trace_identity_matches_materialized_second_derivatives() {
        let (x, beta, op, penalties, lambdas) = synthetic_logit_setup_k4();
        let n = x.nrows();
        let p = x.ncols();
        let c_array = Array1::from_shape_fn(n, |i| 0.05 + 0.02 * ((i as f64) * 0.37).sin());
        let d_array = Array1::from_shape_fn(n, |i| -0.02 + 0.01 * ((i as f64) * 0.53).cos());
        let e_array = Array1::from_shape_fn(n, |i| 0.01 + 0.004 * ((i as f64) * 0.71).sin());
        let f_array = Array1::from_shape_fn(n, |i| -0.005 + 0.002 * ((i as f64) * 0.29).cos());
        let mut h = RemlState::tk_xt_diag_x(&x, &op.pirls_hat_diag());
        for d in 0..p {
            h[[d, d]] += 1.0;
        }
        let (hphi, h_f, h_0) = firth_test_factors(&op, &h);
        let got = RemlState::tk_hessian_rho_canonical_logit(
            &x, &c_array, &d_array, &e_array, &f_array, &penalties, &lambdas, &beta, &op, &hphi,
            &h_f, &h_0,
        )
        .expect("tk hessian");
        let reference = tk_hessian_materialized_reference(
            &x, &c_array, &d_array, &e_array, &f_array, &penalties, &lambdas, &beta, &op, &hphi,
            &h_f, &h_0,
        );
        let scale = reference.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(
            scale > 1e-8,
            "reference Hessian is too small to compare: {reference:?}"
        );
        for a in 0..penalties.len() {
            for b in 0..penalties.len() {
                let diff = (got[[a, b]] - reference[[a, b]]).abs();
                assert!(
                    diff <= 1e-10 * scale,
                    "H[{a},{b}]: trace {:.15e}, materialized {:.15e}",
                    got[[a, b]],
                    reference[[a, b]]
                );
            }
        }
    }

    // The #1575 Rayon fan-out of the first-derivative and trace-jet loops
    // must not perturb the assembled Firth outer Hessian: repeated evaluation is
    // BIT-IDENTICAL (no race / mis-indexed write-back), and the result is
    // symmetric and finite. Determinism across repeats is the load-bearing guard
    // — a parallel write-back bug would surface as run-to-run drift or asymmetry.
    #[test]
    fn tk_hessian_rho_canonical_logit_firth_is_deterministic_under_parallel_fanout_k4() {
        let (x, beta, op, penalties, lambdas) = synthetic_logit_setup_k4();
        let k = penalties.len();
        // The fan-out this test guards is gated on `rayon::current_num_threads() > 1`
        // (the `fan_units` branch in this module). On a single-core runner or under
        // `RAYON_NUM_THREADS=1` that gate is false and the assembly silently takes
        // the SERIAL path — so without pinning a multi-threaded pool the
        // determinism guard would be vacuous (it would "pass" while exercising none
        // of the parallel write-back it is named for). Run every assembly inside a
        // dedicated >1-thread pool so the parallel path is guaranteed regardless of
        // the ambient environment.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("build a 4-thread pool for the fan-out determinism guard");
        assert!(
            pool.current_num_threads() > 1,
            "the #1575 fan-out guard requires a >1-thread pool to be non-vacuous"
        );
        let run = || pool.install(|| tk_hessian_for_k4_setup(&x, &beta, &op, &penalties, &lambdas));
        let first = run();
        assert_eq!(first.dim(), (k, k));
        assert!(
            first.iter().all(|v| v.is_finite()),
            "Firth outer Hessian must be finite: {first:?}"
        );
        // Symmetric to working precision (each (i,j) and (j,i) cell is filled from
        // the same pair pass, so this also pins the index-ordered write-back).
        for i in 0..k {
            for j in 0..k {
                assert!(
                    (first[[i, j]] - first[[j, i]]).abs() <= 1e-9,
                    "Firth outer Hessian must be symmetric: ({i},{j}) {} vs {}",
                    first[[i, j]],
                    first[[j, i]]
                );
            }
        }
        // Re-run several times: the Rayon-fanned assembly must return BYTE-FOR-BYTE
        // the same matrix every time (the inner faer GEMMs are pinned to Par::Seq
        // inside with_nested_parallel, and the reduction is index-ordered).
        for rep in 0..4 {
            let again = run();
            assert_eq!(
                first.mapv(|v| v.to_bits()),
                again.mapv(|v| v.to_bits()),
                "parallel-fanned Firth outer Hessian must be bit-identical across runs (rep {rep})"
            );
        }
        // Sanity: the off-diagonal mixed second derivatives are non-trivial, so the
        // assembly is doing real work (not returning zeros).
        assert!(
            (0..k).any(|i| (0..k).any(|j| i != j && first[[i, j]].abs() > 0.0)),
            "k=4 Firth outer Hessian should have non-zero mixed second derivatives"
        );
    }

    // #1575: the batched canonical direct TK ρ-gradient shares one `O(n²·p)` gram
    // assembly across all `k` directions. This locks the invariant that makes the
    // substitution a pure perf win: `tk_direct_gradient_canonical_batched[idx]` is
    // BIT-IDENTICAL to the per-direction `tk_direct_gradient_from_cd_and_design`
    // it replaces. Uses n > TK_BLOCK_SIZE (multiple blocks incl. an off-diagonal
    // sym-factor-2 pair) and a scattered `c = 0` set (with one direction's `c'`
    // also vanishing there) so the union active-block path is exercised where a
    // direction's OWN active set is strictly smaller than the union.
    #[test]
    fn tk_direct_gradient_canonical_batched_matches_per_direction_bit_identical_1575() {
        let n = 200usize;
        let p = 4usize;
        let k = 3usize;
        let mut x_dense = Array2::<f64>::zeros((n, p));
        let mut z = Array2::<f64>::zeros((p, n));
        let mut c_array = Array1::<f64>::zeros(n);
        let mut d_array = Array1::<f64>::zeros(n);
        let mut e_array = Array1::<f64>::zeros(n);
        for i in 0..n {
            let t = (i as f64) / (n as f64);
            for j in 0..p {
                x_dense[[i, j]] = (0.3 + j as f64 * 0.11) * ((t * (j as f64 + 1.3)).sin() + 0.5);
                z[[j, i]] = 0.2 * ((t * (j as f64 + 0.7)).cos() - 0.1 * j as f64);
            }
            // Scattered c = 0 rows so a direction whose c' also vanishes there is
            // absent from that direction's own active blocks (union ≠ per-dir).
            c_array[i] = if i % 17 == 0 {
                0.0
            } else {
                0.15 * (t - 0.4).sin() + 0.2
            };
            d_array[i] = 0.1 * (t * 2.1).cos() - 0.05;
            e_array[i] = 0.07 * (t * 1.3).sin() + 0.03;
        }
        let mut x_vks: Vec<Array1<f64>> = Vec::with_capacity(k);
        for idx in 0..k {
            let mut v = Array1::<f64>::zeros(n);
            for i in 0..n {
                let t = (i as f64) / (n as f64);
                v[i] = if idx == 0 && i % 17 == 0 {
                    0.0
                } else {
                    0.4 * ((t * (idx as f64 + 1.1)).sin() + 0.2 * idx as f64)
                };
            }
            x_vks.push(v);
        }

        let solve = |rhs: &Array1<f64>| -> Result<Array1<f64>, EstimationError> { Ok(rhs.clone()) };
        // Row pairs explicitly: this fixture's `z` is not `H⁻¹Xᵀ`, and the gram
        // batching is what it pins.
        let shared = RemlState::tk_shared_intermediates_with_route(
            &x_dense,
            &z,
            &c_array,
            "batched-bit-identity test",
            &solve,
            TkRowPairRoute::RowPairs,
        )
        .expect("shared TK intermediates");

        // Per-direction reference (the pre-#1575 path).
        let mut gram_ref = Array2::<f64>::zeros((TK_BLOCK_SIZE, TK_BLOCK_SIZE));
        let mut reference = Vec::with_capacity(k);
        for idx in 0..k {
            let eta_total = x_vks[idx].mapv(|value| -value);
            let direct = RemlState::tk_direct_gradient_from_cd_and_design(
                &x_dense,
                &z,
                &c_array,
                &d_array,
                &e_array,
                &eta_total,
                None,
                &shared,
                &mut gram_ref,
                true,
            )
            .expect("per-direction direct gradient");
            reference.push(direct);
        }

        // Batched (the #1575 shared-gram fast path).
        let mut gram_batched = Array2::<f64>::zeros((TK_BLOCK_SIZE, TK_BLOCK_SIZE));
        let batched = RemlState::tk_direct_gradient_canonical_batched(
            &x_dense,
            &z,
            &c_array,
            &d_array,
            &e_array,
            &x_vks,
            k,
            &shared,
            &mut gram_batched,
        )
        .expect("batched direct gradient");

        assert_eq!(
            batched.len(),
            k,
            "batched must return one value per direction"
        );
        for idx in 0..k {
            assert!(
                reference[idx].is_finite() && reference[idx].abs() > 0.0,
                "reference direct[{idx}] should be a non-trivial finite value: {}",
                reference[idx]
            );
            assert_eq!(
                batched[idx].to_bits(),
                reference[idx].to_bits(),
                "batched direct[{idx}] ({}) is not bit-identical to the per-direction \
                 value ({})",
                batched[idx],
                reference[idx]
            );
        }
    }

    // #2900: the tensor route contracts the same row-pair sums through
    // `T = Σ_j c_j x_j⊗x_j⊗x_j` instead of the row-pair gram. With a genuine
    // `z = H⁻¹Xᵀ` both routes must give the TK value and the whole gradient
    // (canonical directions and an ext coordinate with a design derivative) to
    // roundoff. The magnitude floors keep agreement from passing on zeros, and
    // the `is_some` check keeps a silent ledger fallback from comparing row
    // pairs with themselves.
    #[test]
    fn tk_tensor_route_matches_row_pairs_2900() {
        let (x_dense, _beta, _op, penalties, lambdas) = synthetic_logit_setup();
        let n = x_dense.nrows();
        let p = x_dense.ncols();
        let mut h = x_dense.t().dot(&x_dense);
        for j in 0..p {
            h[[j, j]] += 0.5 * (j as f64 + 1.0);
        }
        let chol = h.cholesky(Side::Lower).expect("chol(H)");
        let mut z = x_dense.t().to_owned();
        chol.solve_mat_in_place(&mut z);
        let solve = |rhs: &Array1<f64>| -> Result<Array1<f64>, EstimationError> {
            Ok(chol.solvevec(rhs))
        };
        let c_array = Array1::from_shape_fn(n, |i| 0.2 + 0.15 * ((i as f64) * 0.61).sin());
        let d_array = Array1::from_shape_fn(n, |i| 0.1 * ((i as f64) * 0.43).cos() - 0.04);
        let e_array = Array1::from_shape_fn(n, |i| 0.07 * ((i as f64) * 0.29).sin() + 0.02);
        let k = penalties.len();
        let x_vks: Vec<Array1<f64>> = (0..k + 1)
            .map(|idx| {
                Array1::from_shape_fn(n, |i| 0.3 * ((i as f64 + 1.0) * (idx as f64 + 0.7)).sin())
            })
            .collect();
        let drift = Array2::from_shape_fn((p, p), |(a, b)| {
            0.05 * (((a + b) as f64) * 0.9).cos() + if a == b { 0.1 } else { 0.0 }
        });
        let eta_fixed = Array1::from_shape_fn(n, |i| 0.04 * ((i as f64) * 1.7).cos());
        let x_fixed =
            Array2::from_shape_fn((n, p), |(i, j)| 0.03 * ((i as f64) * (j as f64 + 1.1)).sin());

        let pairs = RemlState::tk_shared_intermediates_with_route(
            &x_dense,
            &z,
            &c_array,
            "tensor route test",
            &solve,
            TkRowPairRoute::RowPairs,
        )
        .expect("row-pair shared intermediates");
        let tensor = RemlState::tk_shared_intermediates_with_route(
            &x_dense,
            &z,
            &c_array,
            "tensor route test",
            &solve,
            TkRowPairRoute::Tensor,
        )
        .expect("tensor shared intermediates");
        assert!(pairs.row_pair_tensor.is_none());
        assert!(
            tensor.row_pair_tensor.is_some(),
            "the ledger must admit a {p}-column tensor, or this test compares row pairs with themselves"
        );

        let mut gram = Array2::<f64>::zeros((TK_BLOCK_SIZE, TK_BLOCK_SIZE));
        let value_pairs = RemlState::tk_scalar_from_shared(&x_dense, &z, &d_array, &pairs, &mut gram)
            .expect("row-pair TK value");
        let value_tensor =
            RemlState::tk_scalar_from_shared(&x_dense, &z, &d_array, &tensor, &mut gram)
                .expect("tensor TK value");
        assert!(value_pairs.abs() > 1e-8, "TK value {value_pairs:e} is too small to compare");
        let value_rel = (value_pairs - value_tensor).abs() / value_pairs.abs();
        assert!(
            value_rel < 1e-10,
            "TK value: row pairs {value_pairs:.15e}, tensor {value_tensor:.15e}, rel {value_rel:e}"
        );

        let gradient = |shared: &TkSharedIntermediates, gram: &mut Array2<f64>| {
            RemlState::tk_gradient_from_shared(
                &x_dense,
                &z,
                &c_array,
                &d_array,
                &e_array,
                &penalties,
                &lambdas,
                std::slice::from_ref(&drift),
                &[Some(eta_fixed.clone())],
                &[Some(x_fixed.clone())],
                &x_vks,
                shared,
                gram,
            )
            .expect("TK gradient")
        };
        let grad_pairs = gradient(&pairs, &mut gram);
        let grad_tensor = gradient(&tensor, &mut gram);
        assert_eq!(grad_pairs.len(), k + 1);
        for idx in 0..grad_pairs.len() {
            let left = grad_pairs[idx];
            let right = grad_tensor[idx];
            assert!(left.abs() > 1e-10, "gradient[{idx}] = {left:e} is too small to compare");
            let rel = (left - right).abs() / left.abs();
            assert!(
                rel < 1e-10,
                "TK gradient[{idx}]: row pairs {left:.15e}, tensor {right:.15e}, rel {rel:e}"
            );
        }
    }

    // #1575 measurement: at the `n` where the default-ON binomial/logit Firth path
    // pays its dominant `O(n²·p)` direct-gradient cost, the shared-gram batched
    // path is materially faster than refilling the gram `k` times — while staying
    // bit-identical. Reports a same-build, same-box before/after ratio (wall time
    // on a shared CI box is noisy, so the ASSERTION is bit-identity, not a time
    // bound; the printed ratio is the measurement).
    #[test]
    fn tk_direct_gradient_batched_faster_than_per_direction_bit_identical_1575() {
        let n = 2000usize;
        let p = 4usize;
        let k = 3usize;
        let mut x_dense = Array2::<f64>::zeros((n, p));
        let mut z = Array2::<f64>::zeros((p, n));
        let mut c_array = Array1::<f64>::zeros(n);
        let mut d_array = Array1::<f64>::zeros(n);
        let mut e_array = Array1::<f64>::zeros(n);
        for i in 0..n {
            let t = (i as f64) / (n as f64);
            for j in 0..p {
                x_dense[[i, j]] = (0.3 + j as f64 * 0.11) * ((t * (j as f64 + 1.3)).sin() + 0.5);
                z[[j, i]] = 0.2 * ((t * (j as f64 + 0.7)).cos() - 0.1 * j as f64);
            }
            c_array[i] = 0.15 * (t - 0.4).sin() + 0.2;
            d_array[i] = 0.1 * (t * 2.1).cos() - 0.05;
            e_array[i] = 0.07 * (t * 1.3).sin() + 0.03;
        }
        let x_vks: Vec<Array1<f64>> = (0..k)
            .map(|idx| {
                Array1::from_shape_fn(n, |i| {
                    let t = (i as f64) / (n as f64);
                    0.4 * ((t * (idx as f64 + 1.1)).sin() + 0.2 * idx as f64)
                })
            })
            .collect();

        let solve = |rhs: &Array1<f64>| -> Result<Array1<f64>, EstimationError> { Ok(rhs.clone()) };
        let shared =
            RemlState::tk_shared_intermediates_with_route(
                &x_dense,
                &z,
                &c_array,
                "perf test",
                &solve,
                TkRowPairRoute::RowPairs,
            )
                .expect("shared TK intermediates");

        let reps = 20usize;
        let mut gram = Array2::<f64>::zeros((TK_BLOCK_SIZE, TK_BLOCK_SIZE));

        // Time the per-direction (pre-#1575) path.
        let t_ref = std::time::Instant::now();
        for _ in 0..reps {
            for idx in 0..k {
                let eta_total = x_vks[idx].mapv(|value| -value);
                std::hint::black_box(
                    RemlState::tk_direct_gradient_from_cd_and_design(
                        &x_dense, &z, &c_array, &d_array, &e_array, &eta_total, None, &shared,
                        &mut gram, true,
                    )
                    .expect("per-direction direct"),
                );
            }
        }
        let dt_ref = t_ref.elapsed().as_secs_f64();

        // Time the batched (#1575) path.
        let t_bat = std::time::Instant::now();
        for _ in 0..reps {
            std::hint::black_box(
                RemlState::tk_direct_gradient_canonical_batched(
                    &x_dense, &z, &c_array, &d_array, &e_array, &x_vks, k, &shared, &mut gram,
                )
                .expect("batched direct"),
            );
        }
        let dt_bat = t_bat.elapsed().as_secs_f64();

        eprintln!(
            "#1575 tk_direct_gradient n={n} p={p} k={k} reps={reps}: \
             per_direction={dt_ref:.4}s  batched={dt_bat:.4}s  speedup={:.2}x",
            dt_ref / dt_bat.max(1e-12)
        );

        // Final values for the bit-identity assertion.
        let mut ref_last = vec![0.0_f64; k];
        for idx in 0..k {
            let eta_total = x_vks[idx].mapv(|value| -value);
            ref_last[idx] = RemlState::tk_direct_gradient_from_cd_and_design(
                &x_dense, &z, &c_array, &d_array, &e_array, &eta_total, None, &shared, &mut gram,
                true,
            )
            .expect("per-direction direct");
        }
        let batched_last = RemlState::tk_direct_gradient_canonical_batched(
            &x_dense, &z, &c_array, &d_array, &e_array, &x_vks, k, &shared, &mut gram,
        )
        .expect("batched direct");

        for idx in 0..k {
            assert_eq!(
                batched_last[idx].to_bits(),
                ref_last[idx].to_bits(),
                "batched direct[{idx}] not bit-identical to per-direction at n={n}"
            );
        }
    }
}

#[cfg(test)]
mod tests_single_fidelity_inner_solve_3536 {
    use super::super::super::RemlConfig;
    use super::super::super::tests::{binomial_logit_glm_spec, build_logit_state};
    use super::BundleRows;
    use super::INNER_KKT_REML_DIVISOR;
    use ndarray::{Array1, array};
    use std::sync::atomic::Ordering;

    /// #3536: a value probe and a gradient request at one rho are answered by
    /// ONE inner mode, solved once, at the outer-derivative tolerance
    /// `min(pirls_tol, reml_tol / INNER_KKT_REML_DIVISOR)`. There is no
    /// outer-driven iteration cap or looser mid-search tolerance that could
    /// make the gradient describe a different inner mode than the value.
    #[test]
    fn value_and_gradient_share_one_inner_mode_at_the_outer_derivative_tolerance() {
        let y = array![0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let w = Array1::<f64>::ones(y.len());
        let x = array![
            [1.0, -1.0, 0.2],
            [1.0, -0.5, -0.4],
            [1.0, 0.0, 0.7],
            [1.0, 0.4, -0.3],
            [1.0, 0.9, 0.1],
            [1.0, 1.3, -0.6],
        ];
        let s0 = array![[0.0, 0.0, 0.0], [0.0, 1.1, 0.15], [0.0, 0.15, 0.8],];
        let rho = array![0.0];
        // A loose outer tolerance, so the derivative-budget tightening is the
        // binding term rather than the inner floor.
        let cfg = RemlConfig::external(binomial_logit_glm_spec(), 1e-4, false);
        let state = build_logit_state(&y, &w, &x, &s0, &cfg);

        state
            .compute_outer_eval_with_order(&rho, crate::rho_optimizer::OuterEvalOrder::Value)
            .expect("value probe should succeed");
        let value_mode = state
            .execute_pirls_if_needed(&rho, BundleRows::Observed)
            .expect("value mode is cached")
            .0;

        let expected_tol = cfg
            .pirls_convergence_tolerance
            .min(cfg.reml_convergence_tolerance / INNER_KKT_REML_DIVISOR);
        assert_eq!(
            value_mode.final_kkt_tolerance,
            Some(expected_tol),
            "the value probe's inner solve must be certified at the outer-derivative tolerance"
        );

        // A fresh solve records its iteration count; a cache answer does not.
        let untouched = usize::MAX;
        state.last_inner_iters.store(untouched, Ordering::Relaxed);
        state
            .compute_outer_eval_with_order(
                &rho,
                crate::rho_optimizer::OuterEvalOrder::ValueAndGradient,
            )
            .expect("gradient request should succeed");
        let gradient_mode = state
            .execute_pirls_if_needed(&rho, BundleRows::Observed)
            .expect("gradient mode is cached")
            .0;
        assert_eq!(
            state.last_inner_iters.load(Ordering::Relaxed),
            untouched,
            "the gradient request re-ran P-IRLS instead of reusing the value probe's mode"
        );
        assert_eq!(
            gradient_mode.beta_transformed.as_ref(),
            value_mode.beta_transformed.as_ref()
        );
    }
}

#[cfg(test)]
#[path = "sparse_refusal_tests.rs"]
mod sparse_refusal_tests;
