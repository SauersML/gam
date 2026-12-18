//! Canonical `InnerSolution` assembler.
//!
//! No production code outside this module may construct an `InnerSolution` or
//! call `reml_laml_evaluate(...)`.
//! Tests are exempt.
//!
//! All families and runtime paths provide ingredients and call
//! [`InnerAssembly::evaluate`] or [`InnerAssembly::build`].

use super::reml_outer_engine::{
    ConeNormalizerTerm, ContractedPsiSecondOrderFn, DispersionHandling,
    EvalMode, FixedDriftDerivFn, FreeCurvature, GaussianDerivatives, HessianDerivativeProvider,
    HessianFactorization, HyperCoord, HyperCoordPairFn, HyperCoordPairResult, InnerSolution,
    PenaltyCoordinate, PenaltyLogdetDerivs, PenaltySubspaceTrace, PseudoLogdetMode, RemlLamlError,
    RemlLamlResult, SharedFixedDriftDerivFn, factor_joint_hessian, factor_penalized_curvature,
    memoized_pair_fn,
    reml_laml_evaluate,
};
use crate::model_types::ProjectedKktResidual;
use gam_linalg::faer_ndarray::fast_xt_diag_x;
use ndarray::{Array1, Array2};
use std::sync::Arc;

// ═══════════════════════════════════════════════════════════════════════════
//  Weighted dense-design products
// ═══════════════════════════════════════════════════════════════════════════

/// Compute `xᵀ diag(diag) x` through the shared streamed symmetric kernel
/// ([`fast_xt_diag_x`]), which accumulates the lower triangle and mirrors it, so
/// the Gram is exactly symmetric: a full GEMM of `xᵀ·(diag·x)` rounds `[a, b]`
/// and `[b, a]` along different accumulation orders. Signed `diag` is kept
/// exactly (`Xᵀ·(D·X)`, never a square root). One path serves every size and pool
/// width, so the bits never depend on `RAYON_NUM_THREADS`.
pub(crate) fn xt_diag_x_dense(x: &Array2<f64>, diag: &Array1<f64>) -> Array2<f64> {
    assert_eq!(diag.len(), x.nrows(), "diag length must match row count");
    fast_xt_diag_x(x, diag)
}

// ═══════════════════════════════════════════════════════════════════════════
//  InnerAssembly — the single entry point for InnerSolution construction
// ═══════════════════════════════════════════════════════════════════════════

/// All ingredients needed to assemble an `InnerSolution`.
///
/// Callers fill in the required fields and override optional ones as needed.
/// The assembler builds the `InnerSolution` and calls `reml_laml_evaluate` — the
/// only production code path that does so.
pub struct InnerAssembly<'dp> {
    // === Required core ===
    pub log_likelihood: f64,
    pub penalty_quadratic: f64,
    pub beta: Array1<f64>,
    pub n_observations: usize,
    pub hessian_op: std::sync::Arc<dyn HessianFactorization>,
    /// Distinct operator for the IFT mode response `v_k = ∂β̂/∂θ_k`; see
    /// [`InnerSolution::mode_response_op`]. `None` — the default every caller
    /// wants unless the criterion's `log|·|` is deliberately taken on a
    /// curvature surrogate — keeps the mode response on `hessian_op`.
    pub mode_response_op: Option<std::sync::Arc<dyn HessianFactorization>>,
    pub penalty_coords: Vec<PenaltyCoordinate>,
    pub penalty_logdet: PenaltyLogdetDerivs,
    pub dispersion: DispersionHandling,
    pub rho_curvature_scale: f64,
    pub rho_prior: gam_problem::RhoPrior,
    pub hessian_logdet_correction: f64,
    pub penalty_subspace_trace: Option<Arc<PenaltySubspaceTrace>>,
    /// See [`InnerSolution::free_curvature`].
    pub free_curvature: Option<Arc<FreeCurvature>>,

    // === Optional decorations (sensible defaults when None/zero) ===
    pub deriv_provider: Option<Arc<dyn HessianDerivativeProvider + 'dp>>,
    /// What a Jeffreys-penalized fit adds to the criterion. The coupled joint
    /// path installs `ExactJeffreysTerm::value_only`, so the cost subtracts the
    /// same gated `Φ(β̂)` its inner Newton optimized (gam#979).
    pub firth: Option<crate::estimate::reml::reml_outer_engine::ExactJeffreysTerm>,
    pub nullspace_dim: Option<f64>,
    pub kkt_residual: Option<ProjectedKktResidual>,
    /// Active linear-inequality constraint rows at the converged inner
    /// iterate. When `Some`, the unified evaluator builds the
    /// constraint-aware kernel `K_T = K_S − K_S Aᵀ (A K_S Aᵀ)⁻¹ A K_S`
    /// for per-coordinate mode responses `v_k = ∂β/∂ρ_k`.
    pub active_constraints: Option<Arc<crate::model_types::ActiveLinearConstraintBlock>>,
    /// The constraint system and KKT gradient the constrained Laplace term reads (gam#2765);
    /// `None` prices no truncation. [`Self::build`] prices the term from it and installs the
    /// precision the criterion's log-determinant is then taken on.
    pub cone_normalizer: Option<Arc<crate::estimate::reml::reml_outer_engine::ConeNormalizerInput>>,

    // === Extended hyperparameter coordinates ===
    pub ext_coords: Vec<HyperCoord>,
    pub ext_coord_pair_fn: Option<Box<dyn Fn(usize, usize) -> HyperCoordPairResult + Send + Sync>>,
    pub rho_ext_pair_fn: Option<Box<dyn Fn(usize, usize) -> HyperCoordPairResult + Send + Sync>>,
    pub fixed_drift_deriv: Option<FixedDriftDerivFn>,
    /// Direction-contracted ψψ second-order hook (#740). When set, the outer Hessian reads its ψψ
    /// block from one call per ψ coordinate instead of the `K²` pairs.
    pub contracted_psi_second_order: Option<ContractedPsiSecondOrderFn>,
}

impl<'dp> InnerAssembly<'dp> {
    /// The parts that every mode has and nothing optional, as [`InnerSolution::new`].
    pub(crate) fn of_mode(
        log_likelihood: f64,
        penalty_quadratic: f64,
        beta: Array1<f64>,
        n_observations: usize,
        hessian_op: Arc<dyn HessianFactorization>,
        penalty_coords: Vec<PenaltyCoordinate>,
        penalty_logdet: PenaltyLogdetDerivs,
        dispersion: DispersionHandling,
    ) -> Self {
        Self {
            log_likelihood,
            penalty_quadratic,
            beta,
            n_observations,
            hessian_op,
            mode_response_op: None,
            penalty_coords,
            penalty_logdet,
            dispersion,
            rho_curvature_scale: 1.0,
            rho_prior: gam_problem::RhoPrior::Flat,
            hessian_logdet_correction: 0.0,
            penalty_subspace_trace: None,
            free_curvature: None,
            deriv_provider: None,
            firth: None,
            nullspace_dim: None,
            kkt_residual: None,
            active_constraints: None,
            cone_normalizer: None,
            ext_coords: Vec::new(),
            ext_coord_pair_fn: None,
            rho_ext_pair_fn: None,
            fixed_drift_deriv: None,
            contracted_psi_second_order: None,
        }
    }

    /// Price the constrained Laplace term at this mode and install the precision the criterion's
    /// log-determinant is taken on (gam#2765).
    ///
    /// A constrained mode's Laplace integral runs over the feasible cone, and its log-normalizer
    /// `L = ½ln|M| + C` is ONE quantity. Priced through the covariance form the two halves are
    /// separately singular where an active row's normal curvature `σ` crosses zero: `½ln|M|`
    /// falls to `−∞` and `C` rises to `+∞`, and past the crossing the kept spectrum drops the
    /// direction from both, so their sum loses `ln μ`. `ConeLaplace` prices `L` in the natural
    /// parameters of its constraint sites instead, where nothing forms `M⁻¹`, `W` or `ln|M|`, and
    /// publishes `Λ = M + AᵀT̃A`, positive definite wherever the mode is a strict minimum on the
    /// cone.
    ///
    /// Installing `Λ` as `hessian_op` is what makes the term's derivatives the criterion's own.
    /// `ConeLaplace::first_order` returns `dL/dθ` less `½tr(Λ⁻¹Ṁ)` and `ConeLaplace::second_order`
    /// returns `d²L` less `½tr(Λ⁻¹M̈) − ½tr(Λ⁻¹Ṁ_lΛ⁻¹Ṁ_k)`, and those two are exactly the
    /// log-determinant traces the evaluator already takes on `hessian_op` against the precision
    /// drifts `Ṁ`. The mode response is differentiated through the inner stationarity system,
    /// which is `M` and not `Λ` (#2612), so the operator `Λ` displaces becomes
    /// [`InnerSolution::mode_response_op`] wherever the caller installed none.
    ///
    /// `hessian_logdet_correction` survives the substitution unchanged: it un-scales a uniform
    /// curvature rescale, `−p·log s`, and `Λ_op = M_op + s·AᵀT̃A = s·Λ` carries the same `s` in
    /// the same way, so `log|Λ_op| + correction` is `log|Λ|`. A kept-spectrum
    /// [`PenaltySubspaceTrace`] does not: it is a second rule for the same log-determinant, and
    /// is refused here by name.
    ///
    /// A profiled Gaussian scale is carried, not refused (gam#3234): the producer reads `φ̂` from
    /// [`profiled_gaussian_scale`](super::reml_outer_engine::profiled_gaussian_scale) and puts it
    /// on the input, [`ConeNormalizerTerm::price`] divides the precision and the gradient by it,
    /// and the criterion's log-determinant is taken on `Λ̃ = M + φ̂AᵀT̃A`, whose `φ̂` is the same
    /// one `½ν·log(2πφ̂)` already prices. The two must agree about the dispersion they describe,
    /// which is checked here rather than assumed.
    fn price_cone_normalizer(&mut self) -> Result<Option<Arc<ConeNormalizerTerm>>, RemlLamlError> {
        let Some(input) = self.cone_normalizer.take() else {
            return Ok(None);
        };
        // Maximum penalized likelihood takes no `½log|H|`, so it takes no cone term either: the
        // criterion it prices is not a Laplace integral over anything.
        if matches!(
            self.dispersion,
            DispersionHandling::Fixed {
                include_logdet_h: false,
                ..
            }
        ) {
            return Ok(None);
        }
        let profiled_dispersion = matches!(self.dispersion, DispersionHandling::ProfiledGaussian);
        if profiled_dispersion != input.profiled_scale.is_some() {
            return Err(RemlLamlError::Failed(format!(
                "the constrained Laplace term's input declares profiled_scale = {:?} against a \
                 {} solution: the posterior it truncates and the criterion's own scale term would \
                 describe two different dispersions (gam#2765, gam#3234)",
                input.profiled_scale,
                if profiled_dispersion {
                    "profiled-Gaussian"
                } else {
                    "fixed-dispersion"
                }
            )));
        }
        if self.penalty_subspace_trace.is_some() {
            return Err(RemlLamlError::Failed(
                "the constrained Laplace term takes the criterion's log-determinant on \
                 Λ = M + AᵀT̃A, which is positive definite and of full rank at a strict cone \
                 minimum, so a kept-spectrum penalty-subspace kernel beside it is a second rule \
                 for one log-determinant (gam#2765)"
                    .to_string(),
            ));
        }
        // Operator-side objects carry the curvature scale `s`: `M_op = s·M` (see
        // `InnerSolution::rho_curvature_scale`). The term is priced in the objective's own units,
        // so the assembled operator is divided by `s` on the way in and `Λ` multiplied by it on
        // the way out, which leaves `s` exactly where the unconstrained criterion already carries
        // it.
        let scale = self.rho_curvature_scale;
        let precision_op = self
            .hessian_op
            .assemble_h_dense_for_tangent_projection()
            .map_err(|error| {
                RemlLamlError::Failed(format!(
                    "the constrained Laplace term needs the dense precision its criterion \
                     prices: {error} (gam#2765)"
                ))
            })?;
        let precision = if scale == 1.0 {
            precision_op
        } else {
            precision_op.mapv(|value| value / scale)
        };
        let (term, mut lambda) = ConeNormalizerTerm::price(&input, &self.beta, &precision)
            .map_err(RemlLamlError::ConeNormalizer)?;
        if scale != 1.0 {
            lambda.mapv_inplace(|value| value * scale);
        }
        // `Λ` is positive definite at a strict cone minimum, which `ConeLaplace` has just
        // certified, so one LLT serves its log-determinant, traces and solves, with no rank floor
        // and no regularization. The LLT's error does not move with the units of a coefficient. An
        // eigensolver's `p·ε·‖Λ‖₂·Σ1/σᵢ` does: where the smoothing strengths run apart it passed
        // the criterion's statistical resolution, and the search stopped short of the optimum
        // (gam#4567). Where `M` came as its parts, `Λ` stays in parts too, and the rounding of a
        // strong penalty stays out of it (gam#3209).
        let mode = PseudoLogdetMode::PositiveDefinite;
        let installed = match self.hessian_op.penalized_parts() {
            Some(parts) => {
                factor_penalized_curvature(parts.with_added(scale, &term.added_precision()), mode)
            }
            None => factor_joint_hessian(&lambda, mode),
        }
        .map_err(|error| {
            RemlLamlError::Failed(format!(
                "the constrained Laplace term's precision Λ = M + AᵀT̃A is not a positive \
                 definite operator: {error} (gam#2765)"
            ))
        })?;
        let displaced = std::mem::replace(&mut self.hessian_op, installed);
        if self.mode_response_op.is_none() {
            self.mode_response_op = Some(displaced);
        }
        log::debug!(
            "[2765-CONE] value={:.9e} log_det_half={:.9e} share={:.9e} band={:e} \
             retained_rows={} ep_sweeps={} ep_fraction={:e}",
            term.laplace.value(),
            term.laplace.log_det_half(),
            term.laplace.share(),
            term.laplace.value_band(),
            term.laplace.retained_rows(),
            term.laplace.sweeps(),
            term.laplace.ep_step_fraction(),
        );
        Ok(Some(Arc::new(term)))
    }

    /// Every part has to describe the same coefficients and the same penalties.
    fn assert_consistent(&self) {
        let (p, k) = (self.beta.len(), self.penalty_coords.len());
        assert_eq!(self.hessian_op.dim(), p, "InnerAssembly: Hessian dimension against beta");
        for (idx, coord) in self.penalty_coords.iter().enumerate() {
            assert_eq!(coord.dim(), p, "InnerAssembly: penalty coordinate {idx} against beta");
        }
        assert_eq!(
            self.penalty_logdet.first.len(),
            k,
            "InnerAssembly: penalty logdet gradient against penalty coordinates"
        );
        if let Some(second) = self.penalty_logdet.second.as_ref() {
            assert_eq!(
                second.dim(),
                (k, k),
                "InnerAssembly: penalty logdet Hessian against penalty coordinates"
            );
        }
        if let Some(active) = self.active_constraints.as_ref() {
            assert_eq!(active.a.ncols(), p, "InnerAssembly: active constraints against beta");
        }
    }

    /// Build the `InnerSolution` from these ingredients.
    pub fn build(mut self) -> Result<InnerSolution<'dp>, RemlLamlError> {
        self.assert_consistent();
        let cone_normalizer = self.price_cone_normalizer()?;
        // A criterion that prices the constrained Laplace term reads each fixed-β pair object twice,
        // once in its own outer Hessian and once in the log-determinant's (gam#2765).
        let priced = cone_normalizer.is_some();
        let pairs = |f: Option<Box<dyn Fn(usize, usize) -> HyperCoordPairResult + Send + Sync>>| {
            let f = f.map(HyperCoordPairFn::from);
            if priced { f.map(memoized_pair_fn) } else { f }
        };
        let plain = InnerSolution::new(
            self.log_likelihood,
            self.penalty_quadratic,
            self.beta,
            self.n_observations,
            self.hessian_op,
            self.penalty_coords,
            self.penalty_logdet,
            self.dispersion,
        );
        Ok(InnerSolution {
            mode_response_op: self.mode_response_op,
            rho_curvature_scale: self.rho_curvature_scale,
            rho_prior: self.rho_prior,
            hessian_logdet_correction: self.hessian_logdet_correction,
            penalty_subspace_trace: self.penalty_subspace_trace,
            free_curvature: self.free_curvature,
            deriv_provider: self.deriv_provider.unwrap_or_else(|| Arc::new(GaussianDerivatives)),
            firth: self.firth,
            nullspace_dim: self.nullspace_dim.unwrap_or(plain.nullspace_dim),
            kkt_residual: self.kkt_residual,
            active_constraints: self.active_constraints,
            cone_normalizer,
            ext_coords: self.ext_coords,
            ext_coord_pair_fn: pairs(self.ext_coord_pair_fn),
            rho_ext_pair_fn: pairs(self.rho_ext_pair_fn),
            fixed_drift_deriv: self.fixed_drift_deriv.map(SharedFixedDriftDerivFn::from),
            contracted_psi_second_order: self.contracted_psi_second_order,
            ..plain
        })
    }

    /// Build and evaluate in one step.
    pub fn evaluate(
        self,
        rho: &[f64],
        mode: EvalMode,
        prior: Option<(f64, Array1<f64>, Option<Array2<f64>>)>,
    ) -> Result<RemlLamlResult, super::reml_outer_engine::RemlLamlError> {
        let solution = self.build()?;
        // The rho outer audit is a thread-local and a no-op unless armed. This
        // route gets the same fresh window and criterion record as the standard
        // assemble-and-evaluate path. Without them the coupled custom-family route
        // published its per-coordinate gradient parts but never the value
        // components those parts differentiate (#2695).
        crate::estimate::outer_eval_capture::begin_rho_outer_audit_eval();
        let result = reml_laml_evaluate(&solution, rho, mode, prior)?;
        crate::estimate::outer_eval_capture::record_rho_outer_criterion(
            result.cost,
            [
                result.criterion_components.fixed_beta,
                result.criterion_components.logdet_h,
                result.criterion_components.logdet_s,
                result.criterion_components.kkt,
            ],
        );
        crate::estimate::outer_eval_capture::record_certificate_criterion(
            crate::estimate::outer_eval_capture::CertificateCriterion {
                cost: result.cost,
                fixed_beta: result.criterion_components.fixed_beta,
                logdet_h: result.criterion_components.logdet_h,
                logdet_s: result.criterion_components.logdet_s,
                kkt: result.criterion_components.kkt,
                inner_residual_energy: result.ift_residual_energy,
            },
        );
        Ok(result)
    }
}

/// Evaluate a pre-built `InnerSolution` through the unified evaluator.
///
/// Use this when the caller needs the `InnerSolution` to outlive the evaluation
/// (e.g., for EFS step computation after evaluation). Prefer
/// [`InnerAssembly::evaluate`] when the solution is not needed afterwards.
pub fn evaluate_solution(
    solution: &InnerSolution<'_>,
    rho: &[f64],
    mode: EvalMode,
    prior: Option<(f64, Array1<f64>, Option<Array2<f64>>)>,
) -> Result<RemlLamlResult, super::reml_outer_engine::RemlLamlError> {
    reml_laml_evaluate(solution, rho, mode, prior)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::Array2;

    pub(crate) fn assert_matrix_close(
        got: &Array2<f64>,
        expected: &Array2<f64>,
        epsilon: f64,
        max_relative: f64,
    ) {
        assert_eq!(got.dim(), expected.dim());
        for ((i, j), &value) in got.indexed_iter() {
            assert_relative_eq!(
                value,
                expected[[i, j]],
                epsilon = epsilon,
                max_relative = max_relative
            );
        }
    }

    pub(crate) fn deterministic_matrix(n: usize, p: usize, phase: f64) -> Array2<f64> {
        Array2::from_shape_fn((n, p), |(i, j)| {
            let a = ((i as f64 + 1.0) * (j as f64 + 3.0) + phase).sin();
            let b = ((i as f64 + 5.0) / (j as f64 + 2.0) + phase).cos();
            0.25 * a + 0.75 * b
        })
    }

    pub(crate) fn deterministic_weights(n: usize) -> Array1<f64> {
        Array1::from_shape_fn(n, |i| {
            if i % 17 == 0 {
                0.0
            } else {
                0.2 + ((i as f64 + 1.0) * 0.013).sin().abs()
            }
        })
    }

    pub(crate) fn weighted_cross_reference(
        left: &Array2<f64>,
        right: &Array2<f64>,
        weights: &Array1<f64>,
    ) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros((left.ncols(), right.ncols()));
        for i in 0..weights.len() {
            for a in 0..left.ncols() {
                let scaled = weights[i] * left[[i, a]];
                for b in 0..right.ncols() {
                    out[[a, b]] += scaled * right[[i, b]];
                }
            }
        }
        out
    }

    fn assert_bitwise_symmetric(got: &Array2<f64>) {
        for i in 0..got.nrows() {
            for j in 0..i {
                assert_eq!(
                    got[[i, j]].to_bits(),
                    got[[j, i]].to_bits(),
                    "Gram entry [{i}, {j}] = {:e} differs from its transpose [{j}, {i}] = {:e}",
                    got[[i, j]],
                    got[[j, i]]
                );
            }
        }
    }

    /// Every PIRLS Hessian is formed here, small or large, so the Gram must be
    /// exactly symmetric on both sides of the row-split threshold.
    #[test]
    pub(crate) fn xt_diag_x_dense_is_exactly_symmetric_small_and_large() {
        for (n, p) in [(768, 96), (40_000, 24)] {
            let x = deterministic_matrix(n, p, 1.1);
            let weights = deterministic_weights(x.nrows());
            let got = xt_diag_x_dense(&x, &weights);
            let expected = weighted_cross_reference(&x, &x, &weights);
            assert_matrix_close(&got, &expected, 1e-9, 5e-12);
            assert_bitwise_symmetric(&got);
        }
    }

    /// Observed-information weights are signed; the Gram keeps their sign.
    #[test]
    pub(crate) fn xt_diag_x_dense_keeps_signed_weights_at_scale() {
        let x = deterministic_matrix(40_000, 12, 0.4);
        let weights = Array1::from_shape_fn(x.nrows(), |i| ((i as f64) * 0.37).sin());
        let got = xt_diag_x_dense(&x, &weights);
        let expected = weighted_cross_reference(&x, &x, &weights);
        assert_matrix_close(&got, &expected, 1e-9, 5e-12);
    }

    /// The Gram every large fit forms carries the same bits at every pool width. A branch that
    /// went parallel only when the pool had more than one worker summed the rows in a different
    /// order from the one-worker GEMM, so a fit's bits followed `RAYON_NUM_THREADS`.
    #[test]
    pub(crate) fn the_dense_gram_is_bitwise_identical_across_pool_widths() {
        let x = deterministic_matrix(60_000, 20, 0.9);
        let weights = deterministic_weights(x.nrows());
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("test pool")
                .install(|| xt_diag_x_dense(&x, &weights))
        };
        let one = run(1);
        for threads in [2, 3, 8] {
            for (a, b) in one.iter().zip(run(threads).iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "Gram differs at {threads} threads");
            }
        }
    }
}
