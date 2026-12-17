use super::*;


impl<'a> RemlState<'a> {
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
        let (_, _, _, det1, det2) =
            self.structural_penalty_logdet_value_and_derivatives_block_local(lambdas, bundle)?;
        Ok((det1, det2))
    }

    /// Same as [`structural_penalty_logdet_derivatives_block_local`] but also
    /// returns the pseudo-logdet VALUE, its rounding error and rank from the SAME object the
    /// derivatives are taken on: value and derivative must share one positive
    /// eigenspace, or the gradient differentiates another function (#901).
    pub(super) fn structural_penalty_logdet_value_and_derivatives_block_local(
        &self,
        lambdas: &Array1<f64>,
        bundle: &EvalShared,
    ) -> Result<(f64, f64, usize, Array1<f64>, Array2<f64>), EstimationError> {
        let k_count = self.canonical_penalties.len();
        if k_count == 0 || lambdas.len() != k_count {
            return Ok((
                0.0,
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
        Ok((value, pld.value_error(), rank, det1, det2))
    }

    /// The outer Hessian over `ρ` at `rho`, dense. An evaluation whose gradient the envelope check
    /// suppressed has none, and is an error here.
    pub(crate) fn compute_lamlhessian(&self, rho: &Array1<f64>) -> Result<Array2<f64>, EstimationError> {
        let bundle = self.obtain_outer_eval_bundle(rho)?;
        self.compute_lamlhessian_from_bundle(rho, &bundle)
    }

    pub(super) fn compute_lamlhessian_from_bundle(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
    ) -> Result<Array2<f64>, EstimationError> {
        let mode = super::reml_outer_engine::EvalMode::ValueGradientHessian;
        let result = self.evaluate_unified(rho, bundle, mode)?;
        result
            .hessian
            .materialize_dense()
            .map_err(|error| EstimationError::RemlOptimizationFailed(error.to_string()))?
            .ok_or_else(|| {
                EstimationError::RemlOptimizationFailed(format!(
                    "the evaluation returned no outer rho-Hessian: {:?}",
                    result.hessian_absence
                ))
            })
    }
}

#[cfg(test)]
mod smoothing_correction_scale_tests {
    use super::*;

    /// #582 — the smoothing-parameter correction must be response-scale
    /// equivariant: under `y → c·y` the returned correction (and hence
    /// `Vp = Vb + correction`) must scale by exactly `c²`, never `c⁴`.
    ///
    /// `J = −H⁻¹ λ S β̂` scales by `c` with β̂, while the profiled Gaussian
    /// REML ρ-Hessian (and so `V_ρ`) is scale-invariant, so `J V_ρ Jᵀ` scales
    /// by `c²`. The fixture corrects at a stationary ρ̂ found by bisection of the
    /// scalar outer gradient.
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
            let correction = crate::estimate::smoothing_correction::first_order_correction(
                &state,
                &final_rho,
                &final_lambdas,
                final_fit.as_ref(),
                &finalgrad,
                judged.as_ref(),
                &[],
                &[],
            )
            .unwrap_or_else(|error| panic!("the correction at an identified optimum: {error}"));
            assert_eq!(correction.factor.ncols(), 1, "the one direction of rho is resolved");
            crate::estimate::smoothing_correction::smoothing_correction_gram(&correction.factor)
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
