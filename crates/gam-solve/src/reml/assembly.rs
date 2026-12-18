//! From the parts of an inner solve to the criterion.
//!
//! Every family and every path hands its parts to [`InnerAssembly::evaluate`] or
//! [`InnerAssembly::build`], so that a constrained mode has its cone priced exactly once.

use super::reml_outer_engine::{
    ConeNormalizerInput, ConeNormalizerTerm, DispersionHandling, EvalMode, InnerSolution,
    RemlLamlError, RemlLamlResult, memoized_pair_fn, reml_laml_evaluate,
};
use ndarray::{Array1, Array2};
use std::sync::Arc;

/// An inner mode, and the cone its posterior lives on where inequality constraints bound it.
pub struct InnerAssembly<'dp> {
    /// The mode with no constrained Laplace term priced yet.
    pub solution: InnerSolution<'dp>,
    /// The constraint system and KKT gradient the constrained Laplace term reads (gam#2765);
    /// `None` prices no truncation. [`Self::build`] prices the term from it and installs the
    /// precision the criterion's log-determinant is then taken on.
    pub cone: Option<Arc<ConeNormalizerInput>>,
}

impl<'dp> InnerAssembly<'dp> {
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
    /// [`PenaltySubspaceTrace`](super::reml_outer_engine::PenaltySubspaceTrace) does not: it is a
    /// second rule for the same log-determinant, and is refused here by name.
    ///
    /// A profiled Gaussian scale is carried, not refused (gam#3234): the producer reads `φ̂` from
    /// [`profiled_gaussian_scale`](super::reml_outer_engine::profiled_gaussian_scale) and puts it
    /// on the input, [`ConeNormalizerTerm::price`] divides the precision and the gradient by it,
    /// and the criterion's log-determinant is taken on `Λ̃ = M + φ̂AᵀT̃A`, whose `φ̂` is the same
    /// one `½ν·log(2πφ̂)` already prices. The two must agree about the dispersion they describe,
    /// which is checked here rather than assumed.
    fn price_cone(&mut self) -> Result<(), RemlLamlError> {
        let Some(input) = self.cone.take() else {
            return Ok(());
        };
        let solution = &mut self.solution;
        // Maximum penalized likelihood takes no `½log|H|`, so it takes no cone term either: the
        // criterion it prices is not a Laplace integral over anything.
        if matches!(
            solution.dispersion,
            DispersionHandling::Fixed {
                include_logdet_h: false,
                ..
            }
        ) {
            return Ok(());
        }
        let profiled_dispersion =
            matches!(solution.dispersion, DispersionHandling::ProfiledGaussian);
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
        if solution.penalty_subspace_trace.is_some() {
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
        let scale = solution.rho_curvature_scale;
        let precision_op = solution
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
        let term = ConeNormalizerTerm::price(&input, &solution.beta, &precision)
            .map_err(RemlLamlError::ConeNormalizer)?;
        // `Λ` is positive definite at a strict cone minimum, which `ConeLaplace` has just
        // certified, so one factor serves its log-determinant, traces and solves, with no rank floor
        // and no regularization. The factor's error does not move with the units of a coefficient. An
        // eigensolver's `p·ε·‖Λ‖₂·Σ1/σᵢ` does: where the smoothing strengths run apart it passed
        // the criterion's statistical resolution, and the search stopped short of the optimum
        // (gam#4567).
        let installed =
            solution.hessian_op.with_added(scale, &term.added_rows()).map_err(|error| {
                RemlLamlError::Failed(format!(
                    "the constrained Laplace term's precision Λ = M + AᵀT̃A is not a positive \
                     definite operator: {error} (gam#2765)"
                ))
            })?;
        let displaced = std::mem::replace(&mut solution.hessian_op, installed);
        if solution.mode_response_op.is_none() {
            solution.mode_response_op = Some(displaced);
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
        solution.cone_normalizer = Some(Arc::new(term));
        // This criterion reads each fixed-β pair object twice, once in its own outer Hessian and
        // once in the log-determinant's.
        for pair in [&mut solution.ext_coord_pair_fn, &mut solution.rho_ext_pair_fn] {
            *pair = pair.take().map(memoized_pair_fn);
        }
        Ok(())
    }

    /// Every part has to describe the same coefficients and the same penalties.
    fn assert_consistent(&self) {
        let solution = &self.solution;
        let (p, k) = (solution.beta.len(), solution.penalty_coords.len());
        assert_eq!(solution.hessian_op.dim(), p, "InnerAssembly: Hessian dimension against beta");
        for (idx, coord) in solution.penalty_coords.iter().enumerate() {
            assert_eq!(coord.dim(), p, "InnerAssembly: penalty coordinate {idx} against beta");
        }
        assert_eq!(
            solution.penalty_logdet.first.len(),
            k,
            "InnerAssembly: penalty logdet gradient against penalty coordinates"
        );
        if let Some(second) = solution.penalty_logdet.second.as_ref() {
            assert_eq!(
                second.dim(),
                (k, k),
                "InnerAssembly: penalty logdet Hessian against penalty coordinates"
            );
        }
        if let Some(active) = solution.active_constraints.as_ref() {
            assert_eq!(active.a.ncols(), p, "InnerAssembly: active constraints against beta");
        }
    }

    /// The solution, with the constrained Laplace term of its cone.
    pub fn build(mut self) -> Result<InnerSolution<'dp>, RemlLamlError> {
        self.assert_consistent();
        self.price_cone()?;
        Ok(self.solution)
    }

    /// Build and evaluate in one step.
    pub fn evaluate(
        self,
        rho: &[f64],
        mode: EvalMode,
        prior: Option<(f64, Array1<f64>, Option<Array2<f64>>)>,
    ) -> Result<RemlLamlResult, RemlLamlError> {
        let solution = self.build()?;
        crate::estimate::outer_eval_capture::begin_rho_outer_audit_eval();
        let result = reml_laml_evaluate(&solution, rho, mode, prior)?;
        crate::estimate::outer_eval_capture::record_criterion(&result);
        Ok(result)
    }
}
