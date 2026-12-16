//! One BMS FLEX row under a finite latent law as a typed expression.
//!
//! The program freezes the scalar root, the spline-span stacks and the unary
//! derivative stacks once, then evaluates the row's negative log-likelihood in
//! any [`RuntimeJetScalar`]. Its cost is dense in the row's primary width:
//! `super::empirical_flex_row` is the lowering the fit reads, and this
//! expression is the reference it is held to.

use super::hessian_paths::PrimarySlices;
use gam_math::jet_scalar::{RuntimeJetScalar, filtered_implicit_solve_runtime_scalar};

/// One compiled index expression
/// `scale * (a + b*z + b*score_warp + link_warp)`.
#[derive(Clone)]
pub(super) struct BmsFlexIndexProgram {
    pub(super) z: f64,
    pub(super) score_values: Vec<f64>,
    pub(super) link_stacks: Vec<[f64; 5]>,
}

/// One weighted calibration-CDF node in the row program.
#[derive(Clone)]
pub(super) struct BmsFlexCalibrationProgramNode {
    pub(super) index: BmsFlexIndexProgram,
    pub(super) weight: f64,
    pub(super) cdf_stack: [f64; 5],
}

/// The BMS FLEX row expression. Rigid BMS is its `h = w = None`, dimension-two
/// specialization.
#[derive(Clone)]
pub(super) struct BmsFlexRowProgram {
    pub(super) primary: PrimarySlices,
    pub(super) intercept_root: f64,
    /// The reciprocal of the calibration's intercept derivative at the root.
    pub(super) inv_f_a: f64,
    pub(super) scale: f64,
    pub(super) mu_stack: [f64; 5],
    pub(super) calibration: Vec<BmsFlexCalibrationProgramNode>,
    pub(super) observed: BmsFlexIndexProgram,
    pub(super) observed_sign: f64,
    pub(super) observed_neglog_stack: [f64; 5],
}

impl BmsFlexRowProgram {
    /// The index expression BEFORE its `scale`: `a + b*z + b*score_warp +
    /// link_warp`. Callers fold `scale` into the operation that consumes the
    /// index (the calibration sum's input scales, the observed term's sign),
    /// so no per-node jet is written only to be rescaled.
    #[inline]
    fn evaluate_index<'arena, S: RuntimeJetScalar<'arena>>(
        &self,
        a: &S,
        vars: &[S],
        index: &BmsFlexIndexProgram,
        workspace: &'arena S::Workspace,
    ) -> S {
        let dimension = a.dimension();
        let b = &vars[self.primary.slope];
        // Every step below is one fused jet operation: the runtime jets
        // allocate and stream a fresh `(1 + lanes)·(d + d²)` block per
        // operation, so `u = a + z·b`, the score, the score product and each
        // warp term are formed as single operations rather than as chains of
        // scale/add/mul whose intermediates are written once and read once.
        let u = S::linear_combination(&[a.clone(), b.clone()], &[1.0, index.z], dimension, workspace);
        let mut inside = u.clone();

        if let Some(range) = self.primary.h.as_ref() {
            let score =
                S::linear_combination(&vars[range.clone()], &index.score_values, dimension, workspace);
            inside = b.multiply_add(&score, &inside);
        }

        if let Some(range) = self.primary.w.as_ref() {
            // `Σ_local β_local · b_local(u)` over the link-deviation basis. Every
            // term composes at the SAME point `u`, so the loop this replaced
            // allocated and streamed `2·|w|` derivative blocks — a composition
            // and a product per coefficient — that all re-read one `u`. The
            // fused form is one block (gam#979).
            inside = S::weighted_compose_sum(
                &vars[range.clone()],
                &u,
                &index.link_stacks,
                &inside,
            );
        }
        inside
    }

    /// Interpret the canonical program in a runtime-sized derivative algebra.
    /// `lift_iters` is two for Order2, three for OneSeed, and four for TwoSeed.
    pub(super) fn evaluate<'arena, S: RuntimeJetScalar<'arena>>(
        &self,
        vars: &[S],
        lift_iters: usize,
        workspace: &'arena S::Workspace,
    ) -> Result<S, String> {
        let primaries = self.primary.total;
        if vars.len() != primaries {
            return Err(format!(
                "BMS FLEX row program received {} primaries, expected {primaries}",
                vars.len()
            ));
        }
        // The jets' free axes are the primaries themselves, or a fixed set of
        // directions of the primary space for a projected contraction (gam#2922).
        // Every primary must carry the same ones.
        let dimension = vars.first().map_or(primaries, |var| var.dimension());
        if vars.iter().any(|var| var.dimension() != dimension) {
            return Err("BMS FLEX row program received a mismatched jet dimension".to_string());
        }

        let neg_mu = vars[self.primary.q].compose_unary(self.mu_stack).neg();
        // The calibration residual `Σ_k w_k F(η_k) − μ` over the whole grid is
        // one composed sum with the node weights folded into the CDF stacks:
        // one result block instead of a compose, a scale and an add per node.
        let calibration_stacks: Vec<[f64; 5]> = self
            .calibration
            .iter()
            .map(|node| {
                let mut stack = node.cdf_stack;
                for entry in stack.iter_mut() {
                    *entry *= node.weight;
                }
                stack
            })
            .collect();
        // `F(scale·x)` is the composed sum's affine input law, so the index
        // scale rides in the input scales instead of a `scale` pass that
        // wrote a fresh `(1 + lanes)·(d + d²)` block per node (gam#3290).
        let calibration_scales = vec![self.scale; self.calibration.len()];
        let constraint = |a: &S| -> S {
            let etas: Vec<S> = self
                .calibration
                .iter()
                .map(|node| self.evaluate_index(a, vars, &node.index, workspace))
                .collect();
            S::affine_composed_sum(
                &etas,
                &calibration_scales,
                &calibration_stacks,
                dimension,
                workspace,
            )
            .add(&neg_mu)
        };
        let intercept = filtered_implicit_solve_runtime_scalar(
            self.intercept_root,
            self.inv_f_a,
            lift_iters,
            dimension,
            workspace,
            constraint,
        );
        let signed = self
            .evaluate_index(&intercept, vars, &self.observed, workspace)
            .scale(self.scale * self.observed_sign);
        Ok(signed.compose_unary(self.observed_neglog_stack))
    }
}
