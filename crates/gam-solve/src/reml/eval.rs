use super::inner_strategy::GeometryBackendKind;
use super::penalty_logdet::PenaltyPseudologdet;
use super::*;
use crate::model_types::SmoothingCorrectionMethod;
use std::sync::atomic::Ordering;

/// Structured outcome of [`RemlState::compute_smoothing_correction_outcome`].
///
/// `FirstOrder` carries the analytic correction `J V_ρ Jᵀ` as its square-root
/// factor `B`, `J V_ρ Jᵀ = B Bᵀ` (absent only when there is nothing to
/// correct: no smoothing parameters). A route that publishes a dense
/// covariance forms the matrix from it; the factorized route keeps `B`
/// (#3283). `Unavailable` is the one branch where the exact first-order
/// geometry could not be formed; its typed reason is preserved instead of
/// presenting a missing matrix as a routine skip.
#[derive(Clone, Debug)]
pub enum SmoothingCorrectionOutcome {
    /// The analytic first-order correction.
    FirstOrder {
        factor: Option<Array2<f64>>,
        rho_covariance: Option<Array2<f64>>,
        method: Option<SmoothingCorrectionMethod>,
    },
    /// Exact first-order geometry was unavailable.
    Unavailable {
        reason: SmoothingCorrectionUnavailable,
        rho_covariance: Option<Array2<f64>>,
    },
}

impl SmoothingCorrectionOutcome {
    /// Consume the outcome without discarding how the matrix was made:
    /// `(factor, method)`, the correction's square-root factor `B`.
    pub(crate) fn into_correction_with_method(
        self,
    ) -> (Option<Array2<f64>>, Option<SmoothingCorrectionMethod>) {
        match self {
            SmoothingCorrectionOutcome::FirstOrder { factor, method, .. } => (factor, method),
            SmoothingCorrectionOutcome::Unavailable { .. } => (None, None),
        }
    }

    /// Read the regularized inverse outer Hessian `Cov(rho_hat)`, when the
    /// selected path produced one. This is consumed by higher-order LR
    /// inference and does not affect the covariance correction matrix.
    pub fn rho_covariance(&self) -> Option<&Array2<f64>> {
        match self {
            SmoothingCorrectionOutcome::FirstOrder { rho_covariance, .. }
            | SmoothingCorrectionOutcome::Unavailable { rho_covariance, .. } => {
                rho_covariance.as_ref()
            }
        }
    }
}

/// The refusal a caller that NEEDS a dense outer rho-Hessian gets when the
/// criterion declares it has none.
///
/// One text, named once, so the two wrappers that turn the declaration into an
/// error cannot describe it differently.
fn declared_no_outer_hessian() -> EstimationError {
    EstimationError::InvalidInput(
        "this fit's outer criterion declares no rho-Hessian -- its #784 block correction has no \
         closed-form rho-Hessian on this fit -- so there is no matrix to return here"
            .to_string(),
    )
}

/// Process-wide count of numerical failures inside
/// [`RemlState::compute_smoothing_correction_outcome`]: the exact first-order
/// geometry could not be formed on a fit that has smoothing parameters.
pub(crate) static SMOOTHING_CORRECTION_NUMERICAL_FAILURE_COUNT: AtomicU64 = AtomicU64::new(0);

impl<'a> RemlState<'a> {
    /// Compute the pseudo-logdet `log|Σ λ_k S_k|₊`, its rank, and its first and
    /// second derivatives with respect to ρ — all from one eigendecomposition.
    ///
    /// On the positive eigenspace of `Σ λ_k S_k`:
    ///
    ///   ∂_k L = tr(S⁺ Aₖ)
    ///   ∂²_kl L = δ_{kl} ∂_k L − λₖ λₗ tr(S⁺ Sₖ S⁺ Sₗ)
    ///
    /// where Aₖ = λₖ Sₖ and S⁺ is the pseudoinverse on that eigenspace.
    ///
    /// The value `log|Σ λ_k S_k|₊` and its ρ-derivatives must range over the
    /// SAME positive eigenspace, or the analytic gradient differentiates a
    /// different function than the cost reports (the objective↔gradient desync
    /// class). Sourcing both from one [`PenaltyPseudologdet`] is the structural
    /// cure — the rank convention (eigenvalue-threshold over `Σ λ_k S_k`) is
    /// identical on both sides by construction (#901: a separate
    /// structural-rank value path desynced the GLM ρ-gradient against FD).
    pub(super) fn structural_penalty_logdet_value_and_derivatives(
        &self,
        rs_transformed: &[Array2<f64>],
        lambdas: &Array1<f64>,
    ) -> Result<(f64, usize, Array1<f64>, Array2<f64>), EstimationError> {
        let k_count = lambdas.len();
        if rs_transformed.len() != k_count {
            return Err(EstimationError::LayoutError(format!(
                "Penalty root/lambda count mismatch in structural logdet derivatives: roots={}, lambdas={}",
                rs_transformed.len(),
                k_count
            )));
        }
        if k_count == 0 {
            return Ok((
                0.0,
                0,
                Array1::zeros(k_count),
                Array2::zeros((k_count, k_count)),
            ));
        }

        // Build S_k = R_k^T R_k for each penalty component.
        let s_k_matrices: Vec<Array2<f64>> = rs_transformed
            .iter()
            .map(|r_k| gam_linalg::faer_ndarray::fast_atb(r_k, r_k))
            .collect();

        let lambdas_slice = lambdas
            .as_slice()
            .expect("owned Array1 is contiguous, so as_slice always succeeds");

        let pld = PenaltyPseudologdet::from_components(&s_k_matrices, lambdas_slice, 0.0)
            .map_err(EstimationError::LayoutError)?;

        let value = pld.value();
        let rank = pld.rank();
        let (det1, det2) = pld.rho_derivatives(&s_k_matrices, lambdas_slice);
        Ok((value, rank, det1, det2))
    }

    /// Block-local penalty logdet derivatives using `CanonicalPenalty`.
    ///
    /// When all penalties are block-disjoint, the eigendecomposition factorizes
    /// per-block at O(block_p³) instead of O(p³). Falls back to the dense path
    /// when blocks overlap.
    pub(super) fn structural_penalty_logdet_derivatives_block_local(
        &self,
        lambdas: &Array1<f64>,
        bundle: &EvalShared,
    ) -> Result<(Array1<f64>, Array2<f64>), EstimationError> {
        let (_, _, det1, det2) =
            self.structural_penalty_logdet_value_and_derivatives_block_local(lambdas, bundle)?;
        Ok((det1, det2))
    }

    /// Same as [`structural_penalty_logdet_derivatives_block_local`] but also
    /// returns the pseudo-logdet VALUE and rank from the SAME object the
    /// derivatives are taken on — see
    /// [`structural_penalty_logdet_value_and_derivatives`] for why value and
    /// derivative must share one positive eigenspace (#901).
    pub(super) fn structural_penalty_logdet_value_and_derivatives_block_local(
        &self,
        lambdas: &Array1<f64>,
        bundle: &EvalShared,
    ) -> Result<(f64, usize, Array1<f64>, Array2<f64>), EstimationError> {
        let k_count = self.canonical_penalties.len();
        if k_count == 0 || lambdas.len() != k_count {
            return Ok((
                0.0,
                0,
                Array1::zeros(k_count),
                Array2::zeros((k_count, k_count)),
            ));
        }

        let lambdas_slice = lambdas
            .as_slice()
            .expect("owned Array1 is contiguous, so as_slice always succeeds");

        // ONE factorization per evaluation point (#931): the same object also
        // serves the τ/ψ hyper-coordinate components in hyper.rs, so the
        // ridge and positive-eigenspace threshold of `log|Sλ|₊` are decided
        // exactly once for value, ρ-derivatives, and τ components alike.
        let pld = bundle.penalty_pseudologdet_original(
            &self.canonical_penalties,
            &self.penalty_unit_spectra(),
            lambdas_slice,
            self.p,
        )?;

        // The derivative contraction must read the SAME penalty components the
        // factorization was built from (#2454): `∂log|S̃|₊/∂ρ_k = λ_k tr(S̃⁺S̃_k)`
        // is only the derivative of `pld.value()` when `S̃_k` is the block
        // whose weighted sum `pld` factorized.
        let applied = bundle.applied_canonical_penalties(&self.canonical_penalties)?;
        let value = pld.value();
        let rank = pld.rank();
        let (det1, det2) = pld.rho_derivatives_from_penalties(&applied, lambdas_slice);
        Ok((value, rank, det1, det2))
    }

    /// The outer rho-Hessian at `rho`, or `Ok(None)` when THIS CRITERION
    /// DECLARES it has none.
    ///
    /// `Ok(None)` is a property of the model and `Err` is a failure, and this
    /// is where the two stop being the same thing. The criterion states which
    /// it is on `RemlLamlResult::hessian_absence`; before it did, both arrived
    /// as `HessianValue::Unavailable` and were flattened into one string, so a
    /// consumer could only read a declaration as a failure -- which is how a
    /// shape-constrained fit at profiled dispersion, whose criterion correctly
    /// declares no Hessian (gam#3234), was refused outright (gam#1561).
    ///
    /// An envelope suppression still errors: it is a numerical event at THIS
    /// trial, and a caller asking for the Hessian at a point whose gradient is
    /// already invalid should hear about it.
    pub(super) fn compute_lamlhessian_or_declared_absent_from_bundle(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
    ) -> Result<Option<Array2<f64>>, EstimationError> {
        let mode = super::reml_outer_engine::EvalMode::ValueGradientHessian;
        let result = if bundle.backend_kind() == GeometryBackendKind::SparseExactSpd {
            self.evaluate_unified_sparse(rho, bundle, mode)?
        } else {
            self.evaluate_unified(rho, bundle, mode)?
        };
        if result
            .hessian_absence
            .is_some_and(super::reml_outer_engine::OuterHessianAbsence::is_declared_by_criterion)
        {
            return Ok(None);
        }
        let dense = result
            .hessian
            .materialize_dense()
            .map_err(|error| EstimationError::RemlOptimizationFailed(error.to_string()))?
            .ok_or_else(|| {
                EstimationError::RemlOptimizationFailed(format!(
                    "the unified evaluation returned no outer rho-Hessian in VGH mode, and the \
                     criterion did not declare that it has none: {:?}",
                    result.hessian_absence
                ))
            })?;
        Ok(Some(dense))
    }

    /// The outer rho-Hessian at `rho`, or `Ok(None)` when THIS CRITERION
    /// DECLARES it has none
    /// ([`Self::compute_lamlhessian_or_declared_absent_from_bundle`]).
    ///
    /// A caller that needs a dense matrix, and has nothing to say about a
    /// model that has none, calls [`Self::compute_lamlhessian_consistent`],
    /// which turns the declaration into a refusal that names it. A caller
    /// whose own output is DEFINED without the Hessian -- the smoothing
    /// correction, whose absence leaves the uncorrected covariance -- reads
    /// the `Option` and reports which of the two happened.
    pub(crate) fn compute_lamlhessian_consistent_or_declared_absent(
        &self,
        rho: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, EstimationError> {
        let bundle = self.obtain_outer_eval_bundle(rho)?;
        let hessian = self.compute_lamlhessian_or_declared_absent_from_bundle(rho, &bundle);
        // Read after the evaluation: a first evaluation is what latches the
        // #784 block, and with it whether `Δ_b` has a closed-form ρ-Hessian.
        if let Some(reason) = self.block_correction_hessian_refusal() {
            crate::bail_invalid_estim!(
                "the latched #784 block-local correction's outer rho-Hessian does not exist \
                 here: {reason}"
            );
        }
        hessian
    }

    pub(crate) fn compute_lamlhessian_consistent(
        &self,
        rho: &Array1<f64>,
    ) -> Result<Array2<f64>, EstimationError> {
        self.compute_lamlhessian_consistent_or_declared_absent(rho)?
            .ok_or_else(declared_no_outer_hessian)
    }

    /// The smoothing-parameter correction of the coefficient covariance,
    /// `V_c = V_β + J V_ρ Jᵀ` (Wood, Pya & Säfken 2016, §3.1, mgcv's `Vc1`).
    ///
    /// `J = ∂β̂/∂ρ` comes from the implicit function theorem at the converged
    /// mode and `V_ρ` from the certified inverse of the LAML ρ-Hessian on its
    /// identified subspace (`invert_identified_rho_hessian`), judged off the
    /// `railed` coordinates exactly as the outer certificate judged it: a
    /// coordinate certified at its rail is held fixed there. Both are exact
    /// analytic objects the outer optimizer already needed, so the correction
    /// is one p×k sensitivity solve and a k×k inverse, for ANY number of
    /// smoothing parameters: there is no dimension gate, no sampling budget
    /// and no alternative estimand to fall back to. When the exact geometry
    /// cannot be formed the outcome says why (`Unavailable`), never silently
    /// substituting a different matrix.
    pub(crate) fn compute_smoothing_correction_outcome(
        &self,
        final_rho: &Array1<f64>,
        final_lambdas: &Array1<f64>,
        final_fit: &PirlsResult,
        outer_gradient: &Array1<f64>,
        outer_hessian: Option<&Array2<f64>>,
        caller_measured_hessian_error: &[gam_linalg::curvature_resolution::MeasuredHessianError],
        railed: &[usize],
    ) -> SmoothingCorrectionOutcome {
        let first_order = super::compute_smoothing_correction(
            self,
            final_rho,
            final_lambdas,
            final_fit,
            outer_gradient,
            railed,
            outer_hessian,
            caller_measured_hessian_error,
        );
        let outcome = match first_order.status {
            SmoothingCorrectionStatus::Unavailable(reason) => SmoothingCorrectionOutcome::Unavailable {
                reason,
                rho_covariance: first_order.rho_covariance,
            },
            _ => {
                let method = first_order.factor.as_ref().map(|_| {
                    SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace {
                        active_rank: first_order.active_rank.unwrap_or(0),
                        rho_dimension: final_rho.len(),
                    }
                });
                SmoothingCorrectionOutcome::FirstOrder {
                    factor: first_order.factor,
                    rho_covariance: first_order.rho_covariance,
                    method,
                }
            }
        };
        match &outcome {
            SmoothingCorrectionOutcome::FirstOrder { method, .. } => {
                log::debug!("[smoothing-correction] branch=first-order method={method:?}");
            }
            SmoothingCorrectionOutcome::Unavailable { reason, .. } => {
                SMOOTHING_CORRECTION_NUMERICAL_FAILURE_COUNT.fetch_add(1, Ordering::Relaxed);
                log::debug!(
                    "[smoothing-correction] branch=unavailable reason={reason:?} failure_count={}",
                    SMOOTHING_CORRECTION_NUMERICAL_FAILURE_COUNT.load(Ordering::Relaxed),
                );
            }
        }
        outcome
    }
}

#[cfg(test)]
mod smoothing_correction_outcome_tests {
    //! Unit tests for the structured [`SmoothingCorrectionOutcome`] type and
    //! the analytic first-order correction it carries.
    use super::*;
    use ndarray::array;
    use std::sync::atomic::Ordering;

    fn make_first_order(with_matrix: bool) -> SmoothingCorrectionOutcome {
        SmoothingCorrectionOutcome::FirstOrder {
            factor: with_matrix.then(|| array![[1.0, 0.0], [0.0, 1.0]]),
            rho_covariance: None,
            method: with_matrix.then_some(
                SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace {
                    active_rank: 1,
                    rho_dimension: 1,
                },
            ),
        }
    }

    #[test]
    pub(crate) fn first_order_extraction_carries_matrix_and_method() {
        let (mat, method) = make_first_order(true).into_correction_with_method();
        assert_eq!(mat.expect("first-order matrix").dim(), (2, 2));
        assert!(matches!(
            method,
            Some(SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace { .. })
        ));
    }

    #[test]
    pub(crate) fn first_order_without_matrix_returns_none() {
        let (mat, method) = make_first_order(false).into_correction_with_method();
        assert!(mat.is_none());
        assert!(method.is_none());
    }

    #[test]
    pub(crate) fn severity_counter_is_monotonic() {
        let before = SMOOTHING_CORRECTION_NUMERICAL_FAILURE_COUNT.load(Ordering::Relaxed);
        SMOOTHING_CORRECTION_NUMERICAL_FAILURE_COUNT.fetch_add(1, Ordering::Relaxed);
        let after = SMOOTHING_CORRECTION_NUMERICAL_FAILURE_COUNT.load(Ordering::Relaxed);
        assert!(
            after > before,
            "numerical-failure counter must be monotonic ({} -> {})",
            before,
            after
        );
    }

    /// #582 — the smoothing-parameter correction must be response-scale
    /// equivariant: under `y → c·y` the returned correction (and hence
    /// `Vp = Vb + correction`) must scale by exactly `c²`, never `c⁴`.
    ///
    /// `J = −H⁻¹ λ S β̂` scales by `c` with β̂, while the profiled Gaussian
    /// REML ρ-Hessian (and so `V_ρ`) is scale-invariant, so `J V_ρ Jᵀ` scales
    /// by `c²`. The fixture calls
    /// [`RemlState::compute_smoothing_correction_outcome`] directly at a
    /// certified stationary ρ̂ found by bisection of the scalar outer gradient.
    #[test]
    pub(crate) fn first_order_smoothing_correction_is_response_scale_equivariant() {
        use crate::estimate::PenaltySpec;
        use gam_problem::{
            GlmLikelihoodSpec, InverseLink, LikelihoodSpec, ResponseFamily, StandardLink,
        };

        // Deterministic small Gaussian identity design (n=24, p=4: intercept +
        // 3 penalized columns).
        fn design(scale: f64) -> (Array2<f64>, Array1<f64>) {
            let n = 24usize;
            let p = 4usize;
            let mut x = Array2::<f64>::zeros((n, p));
            let mut y = Array1::<f64>::zeros(n);
            for i in 0..n {
                let t = (i as f64) / ((n - 1) as f64);
                let tau = std::f64::consts::TAU;
                x[[i, 0]] = 1.0;
                x[[i, 1]] = t;
                x[[i, 2]] = (tau * t).sin();
                x[[i, 3]] = (tau * t).cos();
                let base =
                    0.7 + 0.9 * t + 0.5 * (tau * t).sin() + 0.05 * ((i as f64) * 2.399_963).sin();
                y[i] = scale * base;
            }
            (x, y)
        }

        // Ridge on the 3 non-intercept columns; nullspace dim 1 (the intercept).
        let p = 4usize;
        let mut s = Array2::<f64>::zeros((p, p));
        for j in 1..p {
            s[[j, j]] = 1.0;
        }

        let run = |scale: f64, judged: Option<Array2<f64>>| -> Array2<f64> {
            let (x, y) = design(scale);
            let n = x.nrows();
            let w = Array1::<f64>::ones(n);
            let offset = Array1::<f64>::zeros(n);

            let spec = PenaltySpec::Dense(s.clone());
            let canonical =
                gam_terms::construction::canonicalize_penalty_specs(&[spec], &[1], p, "test")
                    .map(|(canonical, _)| canonical)
                    .expect("canonicalize penalty");
            let cfg = RemlConfig::external(
                GlmLikelihoodSpec::canonical(LikelihoodSpec::new(
                    ResponseFamily::Gaussian,
                    InverseLink::Standard(StandardLink::Identity),
                )),
                1e-12,
                false,
            );
            let state = RemlState::newwith_offset(
                y.view(),
                x.clone(),
                w.view(),
                offset.view(),
                canonical,
                p,
                &cfg,
                Some(vec![1]),
                None,
                None,
            )
            .expect("build RemlState");

            // ρ̂ by root-finding the outer stationarity condition (#2614): the
            // identification floor `Σ_k |g_k|·v_k²` is calibrated for the
            // RESIDUAL gradient of a converged fit, so a non-stationary ρ
            // would mask the only direction. The root is scale-invariant for
            // profiled Gaussian REML, so both runs bisect to the same ρ̂.
            let outer_gradient_at = |candidate: f64| -> f64 {
                let probe = Array1::from_vec(vec![candidate]);
                state
                    .compute_gradient(&probe)
                    .unwrap_or_else(|err| panic!("outer gradient at rho={candidate}: {err}"))[0]
            };
            const FIXTURE_RHO_BOX: f64 = 30.0;
            let mut lo_rho = 1.0 - FIXTURE_RHO_BOX;
            let mut hi_rho = FIXTURE_RHO_BOX - 1.0;
            let g_lo = outer_gradient_at(lo_rho);
            let g_hi = outer_gradient_at(hi_rho);
            assert!(
                g_lo < 0.0 && g_hi > 0.0,
                "the REML profile has no interior stationary ρ on this design at \
                 scale {scale}: g({lo_rho}) = {g_lo:.6e}, g({hi_rho}) = {g_hi:.6e}"
            );
            let mut bisections = 0usize;
            while hi_rho - lo_rho > 1e-13 * (1.0 + hi_rho.abs()) && bisections < 200 {
                let mid = 0.5 * (lo_rho + hi_rho);
                if outer_gradient_at(mid) > 0.0 {
                    hi_rho = mid;
                } else {
                    lo_rho = mid;
                }
                bisections += 1;
            }
            let final_rho = Array1::from_vec(vec![0.5 * (lo_rho + hi_rho)]);

            let final_fit = state
                .execute_pirls_stateless_for_test(&final_rho)
                .expect("inner PIRLS at the converged rho");
            let finalgrad = state
                .compute_gradient(&final_rho)
                .unwrap_or_else(|err| panic!("outer gradient at rho={final_rho:?}: {err}"));
            let finalgrad_norm = finalgrad.dot(&finalgrad).sqrt();
            let stationarity_tol = 1e-6 * (1.0 + final_fit.deviance.abs());
            assert!(
                finalgrad_norm <= stationarity_tol,
                "the ρ bracket did not reach stationarity in {bisections} bisections: \
                 ρ̂ = {final_rho:?}, |g| = {finalgrad_norm:.6e} exceeds {stationarity_tol:.6e}"
            );

            let final_lambdas = Array1::from_vec(
                gam_problem::checked_exp_log_strengths(final_rho.iter().copied())
                    .expect("test rho lies in exact strength domain"),
            );
            let outcome = state.compute_smoothing_correction_outcome(
                &final_rho,
                &final_lambdas,
                final_fit.as_ref(),
                &finalgrad,
                judged.as_ref(),
                &[],
                &[],
            );
            let outcome_description = format!("{outcome:?}");
            let (factor, method) = outcome.into_correction_with_method();
            assert!(
                matches!(
                    method,
                    Some(SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace {
                        active_rank: 1,
                        rho_dimension: 1,
                    })
                ),
                "an identified stationary ρ̂ must yield the analytic first-order \
                 correction; got {outcome_description}"
            );
            crate::estimate::smoothing_correction::smoothing_correction_gram(&factor.unwrap_or_else(
                || panic!("first-order outcome carries no matrix: {outcome_description}"),
            ))
        };

        let c = 1000.0_f64;
        let c2 = c * c;

        let corr1 = run(1.0, None);
        let corrc = run(c, None);

        // The matrix the outer certificate judged is the one inverted (#2748).
        let judged = run(1.0, Some(Array2::from_elem((1, 1), 1.0)));
        let doubled = run(1.0, Some(Array2::from_elem((1, 1), 2.0)));
        for (&once, &half) in judged.iter().zip(doubled.iter()) {
            assert!((once - 2.0 * half).abs() <= 1e-12 * once.abs(), "{once:e} against {half:e}");
        }

        // The correction must be materially non-zero (so the equivariance check
        // is not vacuous) and finite.
        let frob1 = corr1.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            frob1.is_finite() && frob1 > 0.0,
            "scale-1 correction must be finite and non-zero (‖corr‖={frob1:.3e})"
        );
        assert_eq!(corr1.dim(), corrc.dim(), "correction shape mismatch across scales");

        // Property under test: every entry scales by exactly c² (never c⁴).
        let mut worst_rel = 0.0_f64;
        let (mut wi, mut wj) = (0usize, 0usize);
        for i in 0..p {
            for j in 0..p {
                let expected = c2 * corr1[[i, j]];
                let got = corrc[[i, j]];
                let denom = expected.abs().max(c2 * frob1 * 1e-12).max(1e-300);
                let rel = (got - expected).abs() / denom;
                if rel > worst_rel {
                    worst_rel = rel;
                    wi = i;
                    wj = j;
                }
            }
        }
        assert!(
            worst_rel < 1e-6,
            "smoothing correction is not response-scale equivariant: \
             corr[{wi},{wj}] scales by {factor:.3e}·c² instead of c² \
             (corr@1={a:.6e}, corr@{c}={b:.6e}, expected {e:.6e}, rel {worst_rel:.3e}) (#582).",
            factor = corrc[[wi, wj]] / (c2 * corr1[[wi, wj]]).abs().max(1e-300),
            a = corr1[[wi, wj]],
            b = corrc[[wi, wj]],
            e = c2 * corr1[[wi, wj]],
        );
    }
}
