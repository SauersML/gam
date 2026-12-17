//! The rigid per-row `RowKernel<4>` implementation and its Jacobian-action
//! assembly helpers: the memory-efficient row-at-a-time kernel used on the
//! no-flex hot path.

use super::*;

use gam_math::jet_scalar::JetScalar;

/// One coefficient block's columns and its designs, each with the primaries it moves.
type HessianBlock<'a> = (core::ops::Range<usize>, Vec<(Vec<usize>, &'a DesignMatrix)>);

// ── RowKernel<4> implementation ───────────────────────────────────────

pub(crate) struct SurvivalMarginalSlopeRowKernel<const P: usize, G: SlopeRowGeometry<P>> {
    pub(crate) family: SurvivalMarginalSlopeFamily,
    pub(crate) block_states: Vec<ParameterBlockState>,
    pub(crate) slices: BlockSlices,
    pub(crate) geometry: std::marker::PhantomData<G>,
}

impl<const P: usize, G: SlopeRowGeometry<P>> SurvivalMarginalSlopeRowKernel<P, G> {
    pub(crate) fn new(
        family: SurvivalMarginalSlopeFamily,
        block_states: Vec<ParameterBlockState>,
    ) -> Self {
        assert_eq!(
            family.slope_is_follow_up_varying(),
            G::FOLLOW_UP_VARYING,
            "row kernel primary frame does not match the family's slope layout",
        );
        assert_eq!(
            family.anchored_law_active(),
            G::ANCHORED,
            "row kernel primary frame does not match the family's latent law",
        );
        let slices = block_slices(&family, &block_states);
        Self {
            family,
            block_states,
            slices,
            geometry: std::marker::PhantomData,
        }
    }

    /// The slope block's `(primary, design)` channels for this frame.
    #[inline]
    pub(crate) fn slope_channels(&self) -> SlopeChannelDesigns<'_> {
        self.family.slope_layout.primary_channels()
    }
}

#[cfg(all(test, target_os = "linux"))]
mod rigid_row_admission_tests {
    use super::*;

    fn inputs(wi: f64, di: f64) -> RigidRowInputs<'static> {
        RigidRowInputs {
            row: 7,
            wi,
            wi_entry: wi,
            di,
            z_sum: 0.0,
            covariance_ones: 1.0,
            probit_scale: 1.0,
            qd1_lower: 0.0,
            anchor: None,
        }
    }

    fn admit(primaries: [f64; 4], inputs: &RigidRowInputs) -> Result<(), String> {
        let [neg_eta0, neg_eta1, adjusted_derivative] =
            rigid_row_admission_witnesses::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>(
                &primaries, inputs,
            );
        validate_rigid_row_admission::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>(
            primaries[2],
            inputs,
            neg_eta0,
            neg_eta1,
            adjusted_derivative,
        )
    }

    #[test]
    fn scalar_gpu_admission_witnesses_match_cpu_signed_margin_domain() {
        for primaries in [[f64::NAN, 0.0, 1.0, 0.0], [0.0, f64::INFINITY, 1.0, 0.0]] {
            let error = admit(primaries, &inputs(1.0, 0.0))
                .expect_err("active non-finite signed margin must be rejected");
            assert!(error.contains("non-finite signed margin"));
        }

        admit(
            [f64::NEG_INFINITY, f64::NEG_INFINITY, 1.0, 0.0],
            &inputs(1.0, 0.0),
        )
        .expect("positive-infinity signed margins are the admitted saturated tail");
        admit([f64::NAN, f64::NAN, 1.0, 0.0], &inputs(0.0, 0.0))
            .expect("zero-weight margins do not contribute to the row");
    }
}

/// The row's primary point in the frame `G` declares.
///
/// The three location channels come from the family's dynamic-`q` geometry. The
/// slope channels come from the slope layout: one channel when the slope is
/// time-constant, three (entry, exit, exit-rate) when it varies along follow-up
/// (gam#2765).
pub(crate) fn rigid_row_kernel_primaries<const P: usize, G: SlopeRowGeometry<P>>(
    family: &SurvivalMarginalSlopeFamily,
    block_states: &[ParameterBlockState],
    row: usize,
) -> Result<[f64; P], String> {
    let q_geom = family.row_dynamic_q_values(row, block_states)?;
    let mut primaries = [0.0; P];
    primaries[PRIMARY_Q0] = q_geom.q0;
    primaries[PRIMARY_Q1] = q_geom.q1;
    primaries[PRIMARY_QD1] = q_geom.qd1;
    let slope = family.row_slope_channels(row, block_states)?;
    if G::FOLLOW_UP_VARYING {
        primaries[PRIMARY_SLOPE] = slope.entry;
        primaries[PRIMARY_SLOPE_EXIT] = slope.exit;
        primaries[PRIMARY_SLOPE_RATE] = slope.rate;
    } else {
        primaries[PRIMARY_SLOPE] = slope.exit;
    }
    Ok(primaries)
}

/// The scalar-independent per-row inputs the generic rigid row NLL
/// ([`rigid_row_nll`]) consumes: the f64 quantities computed ONCE per row and
/// reused across every derivative order.
pub(crate) struct RigidRowInputs<'a> {
    pub(crate) row: usize,
    pub(crate) wi: f64,
    /// The weight of the entry survival factor `log Φ(−η₀)`: `wi` for a
    /// delayed entry and `0` for a row entering at the time origin, where
    /// `S(0) = 1` and the factor is absent (gnomon#2336).
    pub(crate) wi_entry: f64,
    pub(crate) di: f64,
    pub(crate) z_sum: f64,
    pub(crate) covariance_ones: f64,
    pub(crate) probit_scale: f64,
    pub(crate) qd1_lower: f64,
    /// The declared finite law this row's index is anchored on (gam#2923):
    /// `Some` exactly when the family runs the anchored frame, in which case
    /// the marginal identity is solved on it instead of lowered in closed
    /// form. `None` is the standard-normal law and the Gaussian closed form.
    pub(crate) anchor: Option<AnchorRowContext<'a>>,
}

/// Resolve the row's scalar inputs (shared-score summary, probit scale,
/// monotonicity floor, declared law). Pure f64 — no jet arithmetic.
pub(crate) fn rigid_row_inputs<'a>(
    family: &'a SurvivalMarginalSlopeFamily,
    block_states: &[ParameterBlockState],
    row: usize,
    context: &str,
) -> Result<RigidRowInputs<'a>, String> {
    let (z_sum, covariance_ones) = family.exact_shared_score_summary(row, block_states, context)?;
    Ok(RigidRowInputs {
        row,
        wi: family.weights[row],
        wi_entry: family.entry_weight(row),
        di: family.event[row],
        z_sum,
        covariance_ones,
        probit_scale: family.probit_frailty_scale(),
        qd1_lower: family.time_derivative_lower_bound(),
        anchor: family.latent_law.as_ref().map(|law| law.row_context(row)),
    })
}

/// Admission witnesses for a primary frame, obtained by applying its feature
/// map to the sliced witness surface emitted from the sole rigid likelihood
/// declaration.
#[inline(always)]
pub(crate) fn rigid_row_admission_witnesses<const P: usize, G: SlopeRowGeometry<P>>(
    primaries: &[f64; P],
    inputs: &RigidRowInputs,
) -> [f64; 3] {
    let features = G::feature_frame(primaries, inputs);
    rigid_feature_frame_witnesses(
        &features,
        inputs.probit_scale,
        follow_up_varying_flag::<P, G>(),
    )
}

/// The survival marginal-slope row negative log-likelihood, evaluated over a
/// generic [`JetScalar`] after mechanically constructing the nine semantic
/// features consumed by the sole `rigid_feature_program` AST (#736/#932). The
/// feature map belongs to the frame `G`; all probability algebra lives in the
/// feature program. Its `Tower4` instantiation is the oracle the direct
/// lowerings and [`rigid_row_derivative`] are tested against.
pub(crate) fn rigid_row_nll<const P: usize, G: SlopeRowGeometry<P>, S: JetScalar<P>>(
    vars: &[S; P],
    inputs: &RigidRowInputs,
) -> Result<S, String> {
    let features = G::feature_frame(vars, inputs);
    let (nll, [neg_eta0, neg_eta1, adjusted_derivative]) =
        rigid_feature_frame_program::<P, S>(
            &features,
            inputs.wi,
            inputs.wi_entry,
            inputs.di,
            inputs.probit_scale,
            follow_up_varying_flag::<P, G>(),
        );

    validate_rigid_row_admission::<P, G>(
        vars[PRIMARY_QD1].value(),
        inputs,
        neg_eta0,
        neg_eta1,
        adjusted_derivative,
    )?;
    Ok(nll)
}

/// `∂/∂z` of the rigid row NLL's PRIMARY gradient: the mixed `(primary, latent
/// score)` second derivative, before any block-Jacobian scatter (gam#2768).
///
/// Owned by the frame ([`SlopeRowGeometry::row_primary_mixed_in_z`]); this is
/// the frame-generic entry every caller reads it through.
#[inline]
pub(crate) fn rigid_row_primary_mixed_in_z<const P: usize, G: SlopeRowGeometry<P>>(
    primaries: &[f64; P],
    inputs: &RigidRowInputs,
) -> Result<[f64; P], String> {
    G::row_primary_mixed_in_z(primaries, inputs)
}

/// Direct value/gradient/Hessian lowering of the canonical nine-feature row
/// program followed by the universal second-order pullback into the frame `G`.
/// Owned by the frame ([`SlopeRowGeometry::row_order2`]); this is the
/// frame-generic entry every caller reads it through.
#[inline(always)]
pub(crate) fn rigid_row_order2<const P: usize, G: SlopeRowGeometry<P>>(
    primaries: &[f64; P],
    inputs: &RigidRowInputs,
) -> Result<(f64, [f64; P], [[f64; P]; P]), String> {
    G::row_order2(primaries, inputs)
}

/// Apply the scalar domain contract shared by the ordinary row evaluator and
/// the already-admitted GPU gather. The three witnesses come from the same
/// `row_program!` declaration: directly from the generic program on CPU and
/// from its dependency-sliced scalar witness schedule during GPU admission.
///
/// Inlined into every row: the check is three compares on the success path,
/// and the error constructors below are cold and out of line, so the row
/// loop never carries their formatting (the previous out-of-line call per
/// row was part of `RIGID-SCALAR-932`'s deficit).
#[inline(always)]
pub(crate) fn validate_rigid_row_admission<const P: usize, G: SlopeRowGeometry<P>>(
    qd1: f64,
    inputs: &RigidRowInputs,
    neg_eta0: f64,
    neg_eta1: f64,
    adjusted_derivative: f64,
) -> Result<(), String> {
    let RigidRowInputs {
        row,
        wi,
        di,
        qd1_lower,
        ..
    } = *inputs;
    if survival_derivative_guard_violated(qd1, qd1_lower) {
        return Err(monotonicity_violation(row, qd1, qd1_lower, adjusted_derivative));
    }

    // `q′(t) ≥ derivative_guard` is the MARGINAL monotonicity constraint — the
    // population survival index has to be increasing — and the inner solver
    // holds it as a linear inequality on the time block. With a time-constant
    // slope it also implies the likelihood-domain condition `η′₁ > 0`, because
    // `η′₁ = q′·c` and `c ≥ 1`; that implication is exactly what a
    // follow-up-varying slope breaks, since `η′₁` picks up `q₁·c′₁ + ṡ·ż` which
    // carry no sign (gam#2765). `log η′₁` is in the row program, so the honest
    // place for the extra condition is the likelihood domain: outside it the
    // objective is `+∞` and the step is rejected, rather than a `NaN` reaching
    // the solver. On the static frame this branch is unreachable given the
    // guard above, so it changes no existing fit.
    if inputs.di != 0.0 && !(adjusted_derivative > 0.0) {
        return Err(nonpositive_transformed_derivative(row, G::NAME, adjusted_derivative, qd1));
    }

    // Mirror the exact closed-form contract
    // (`signed_probit_neglog_derivatives_up_to_fourth`): the saturated `+∞`
    // tail is the legitimate zero-survival limit, but `-∞`/NaN signed margins
    // are domain failures that must surface as an error rather than being
    // masked into a NaN/∞-laden derivative stack by `unary_derivatives_neglog_phi`.
    // The guard respects zero weight (those terms drop out entirely).
    // A weighted margin must be finite or `+inf`; that is `margin > -inf`,
    // one compare, false for NaN as every comparison with NaN is.
    // The entry margin is read only when the row carries an entry factor; a row
    // entering at the time origin has none (gnomon#2336).
    if inputs.wi_entry != 0.0 && !(neg_eta0 > f64::NEG_INFINITY) {
        return Err(nonfinite_signed_margin(row, G::NAME, neg_eta0));
    }
    if wi * (1.0 - di) != 0.0 && !(neg_eta1 > f64::NEG_INFINITY) {
        return Err(nonfinite_signed_margin(row, G::NAME, neg_eta1));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn monotonicity_violation(row: usize, qd1: f64, qd1_lower: f64, adjusted_derivative: f64) -> String {
    SurvivalMarginalSlopeError::MonotonicityViolation {
        reason: format!(
            "survival marginal-slope monotonicity violated at row {row}: raw time derivative={qd1:.3e} must be at least derivative_guard={qd1_lower:.3e}; transformed time derivative={adjusted_derivative:.3e}"
        ),
    }
    .into()
}

#[cold]
#[inline(never)]
fn nonpositive_transformed_derivative(
    row: usize,
    frame: &str,
    adjusted_derivative: f64,
    qd1: f64,
) -> String {
    SurvivalMarginalSlopeError::MonotonicityViolation {
        reason: format!(
            "survival marginal-slope transformed time derivative must be positive at row {row} on the {frame} frame: got {adjusted_derivative:.3e} (raw time derivative={qd1:.3e})"
        ),
    }
    .into()
}

#[cold]
#[inline(never)]
fn nonfinite_signed_margin(row: usize, frame: &str, margin: f64) -> String {
    SurvivalMarginalSlopeError::NumericalFailure {
        reason: format!(
            "non-finite signed margin in rigid survival marginal-slope row tower at row {row} on the {frame} frame: {margin} (on a declared latent law this is an anchor solve that did not converge)"
        ),
    }
    .into()
}

/// The model a rigid cache build on frame `G` asks the device row jet for,
/// read from the frame's own declarations.
pub(crate) const fn rigid_row_jet_model<const P: usize, G: SlopeRowGeometry<P>>()
-> crate::gpu_kernels::survival_rowjet::SurvivalRowJetModel {
    crate::gpu_kernels::survival_rowjet::SurvivalRowJetModel {
        follow_up_varying_slope: G::FOLLOW_UP_VARYING,
        anchored_latent_law: G::ANCHORED,
    }
}

/// Which kernel evaluates an `n`-row rigid cache build on frame `G`: the one
/// decision, read at fit entry (where `gpu=required` for a frame the row jet
/// does not compute is refused before any seed) and by every batched build.
pub(crate) fn rigid_row_jet_decision<const P: usize, G: SlopeRowGeometry<P>>(
    n: usize,
) -> Result<gam_gpu::GpuDecision, String> {
    crate::gpu_kernels::survival_rowjet::survival_rigid_row_vgh_decision(
        &rigid_row_jet_model::<P, G>(),
        n,
    )
}

/// The row NLL as a [`gam_math::jet_tower::RowProgram`], whose
/// [`gam_math::jet_tower::program_full_tower`] is the dense oracle (#932).
impl<const P: usize, G: SlopeRowGeometry<P>> gam_math::jet_tower::RowProgram<P>
    for SurvivalMarginalSlopeRowKernel<P, G>
{
    fn n_rows(&self) -> usize {
        self.family.n
    }

    fn primaries(&self, row: usize) -> Result<[f64; P], String> {
        rigid_row_kernel_primaries::<P, G>(&self.family, &self.block_states, row)
    }

    fn eval<S: JetScalar<P>>(&self, row: usize, p: &[S; P]) -> Result<S, String> {
        let inputs = rigid_row_inputs(
            &self.family,
            &self.block_states,
            row,
            "survival marginal-slope rigid row program",
        )?;
        rigid_row_nll::<P, G, S>(p, &inputs)
    }
}

impl<const P: usize, G: SlopeRowGeometry<P>> SurvivalMarginalSlopeRowKernel<P, G> {
    /// Every row's `(nll, grad, hess)` through the A100 NVRTC survival row jet
    /// (#932-GPU): gather every row's primaries and scalar inputs, then run the
    /// device dispatcher ([`crate::gpu_kernels::survival_rowjet`]), which
    /// evaluates the same order-2 `rigid_row_nll` lowering for all `n` rows in
    /// parallel. The host gather applies the canonical derivative and
    /// signed-margin domain checks before launch, because the device kernel
    /// consumes already-admitted primaries.
    #[cfg(target_os = "linux")]
    pub(super) fn rigid_row_jet_on_device(
        &self,
    ) -> Result<(Vec<f64>, Vec<[f64; P]>, Vec<[[f64; P]; P]>), String> {
        use crate::gpu_kernels::survival_rowjet::{SurvivalRowInputs, survival_rigid_row_vgh};
        let n = self.family.n;
        let probit_scale = self.family.probit_frailty_scale();
        // Gather per-row inputs in parallel (the pure-f64 score summary + primary
        // projections — the same quantities the per-row path computes).
        let gather: Result<Vec<SurvivalRowInputs>, String> = (0..n)
            .into_par_iter()
            .map(|row| {
                let p = rigid_row_kernel_primaries::<P, G>(&self.family, &self.block_states, row)?;
                let inputs = rigid_row_inputs(
                    &self.family,
                    &self.block_states,
                    row,
                    "survival marginal-slope rigid row kernel (batched)",
                )?;
                let [neg_eta0, neg_eta1, adjusted_derivative] =
                    rigid_row_admission_witnesses::<P, G>(&p, &inputs);
                validate_rigid_row_admission::<P, G>(
                    p[PRIMARY_QD1],
                    &inputs,
                    neg_eta0,
                    neg_eta1,
                    adjusted_derivative,
                )?;
                Ok(SurvivalRowInputs {
                    // `G::FOLLOW_UP_VARYING` is false on this branch, so
                    // `P == STATIC_SLOPE_PRIMARIES` and this is a copy, not
                    // a truncation.
                    primaries: std::array::from_fn(|axis| p[axis]),
                    wi: inputs.wi,
                    wi_entry: inputs.wi_entry,
                    di: inputs.di,
                    z_sum: inputs.z_sum,
                    cov_ones: inputs.covariance_ones,
                })
            })
            .collect();
        let rows = gather?;
        let ch = survival_rigid_row_vgh(&rows, probit_scale)?;
        let mut grads = vec![[0.0_f64; P]; n];
        let mut hesss = vec![[[0.0_f64; P]; P]; n];
        for row in 0..n {
            for a in 0..STATIC_SLOPE_PRIMARIES {
                grads[row][a] = ch.grad[row * STATIC_SLOPE_PRIMARIES + a];
                for b in 0..STATIC_SLOPE_PRIMARIES {
                    hesss[row][a][b] =
                        ch.hess[row * STATIC_SLOPE_PRIMARIES * STATIC_SLOPE_PRIMARIES
                            + a * STATIC_SLOPE_PRIMARIES
                            + b];
                }
            }
        }
        Ok((ch.value, grads, hesss))
    }
}

impl<const P: usize, G: SlopeRowGeometry<P>> RowKernel<P>
    for SurvivalMarginalSlopeRowKernel<P, G>
{
    fn n_coefficients(&self) -> usize {
        self.slices.total
    }

    fn row_kernel(&self, row: usize) -> Result<(f64, [f64; P], [[f64; P]; P]), String> {
        // #932: the macro lowers value/gradient/Hessian directly from the SAME
        // parsed SSA graph as `rigid_row_nll` and CUDA. No dense higher-order
        // tower, forward order-two jet, dependency mask, or hand chain rule is
        // built on this inner-Newton hot path.
        let inputs = rigid_row_inputs(
            &self.family,
            &self.block_states,
            row,
            "survival marginal-slope rigid row kernel",
        )?;
        let p = rigid_row_kernel_primaries::<P, G>(&self.family, &self.block_states, row)?;
        rigid_row_order2::<P, G>(&p, &inputs)
    }

    fn row_third_contracted(&self, row: usize, dir: &[f64; P]) -> Result<[[f64; P]; P], String> {
        let third = self.family.row_derivative::<P, G>(row, &self.block_states, 3)?;
        Ok(third.contract(dir).matrix())
    }

    fn row_fourth_contracted(
        &self,
        row: usize,
        dir_u: &[f64; P],
        dir_v: &[f64; P],
    ) -> Result<[[f64; P]; P], String> {
        let fourth = self.family.row_derivative::<P, G>(row, &self.block_states, 4)?;
        Ok(fourth.contract(dir_u).contract(dir_v).matrix())
    }

    /// Batched all-rows `(nll, grad, hess)` through the device row jet
    /// ([`Self::rigid_row_jet_on_device`]), under the one row-kernel decision.
    /// A frame outside the row jet's declaration, `off`, a host without a
    /// device, and a shape whose CPU executor timed faster return `None` and
    /// take the ordinary per-row cache path. Under `auto` a shape this process
    /// has not timed races the per-row loop against the device pass once and
    /// returns the per-row result (gam#3024). Once the device is selected,
    /// probe/compile/launch/transfer failures are returned and never hidden by
    /// a CPU retry.
    fn batched_value_grad_hess_all(
        &self,
    ) -> Option<Result<(Vec<f64>, Vec<[f64; P]>, Vec<[[f64; P]; P]>), String>> {
        // The device pullback is written for the four-primary Gaussian frame,
        // and the decision reads that declaration: a follow-up-varying slope, or
        // a declared latent law, takes the ordinary per-row CPU path under
        // `auto` rather than a silently different lowering, and is refused
        // under `required`.
        match rigid_row_jet_decision::<P, G>(self.family.n) {
            Err(error) => Some(Err(error)),
            #[cfg(target_os = "linux")]
            Ok(decision) => {
                if let Some(shape) = decision.race {
                    Some(gam_gpu::race_row_kernel(
                        shape,
                        || crate::row_kernel::evaluate_every_row(self),
                        || self.rigid_row_jet_on_device().map(|_| ()),
                    ))
                } else if decision.use_gpu {
                    Some(self.rigid_row_jet_on_device())
                } else {
                    None
                }
            }
            // The row jet is compiled only on Linux, so off it no decision
            // selects the device or races it, and the per-row path handles
            // every row.
            #[cfg(not(target_os = "linux"))]
            Ok(_) => None,
        }
    }

    fn jacobian_action(&self, row: usize, d_beta: &[f64]) -> [f64; P] {
        let d_beta = ndarray::ArrayView1::from(d_beta);
        let d_time = d_beta.slice(s![self.slices.time.clone()]);
        let d_marginal = d_beta.slice(s![self.slices.marginal.clone()]);
        let d_slope = d_beta.slice(s![self.slices.slope.clone()]);
        let mut action = [0.0; P];
        let marginal = self.family.marginal_design.dot_row_view(row, d_marginal);
        action[PRIMARY_Q0] = self.family.design_entry.dot_row_view(row, d_time) + marginal;
        action[PRIMARY_Q1] = self.family.design_exit.dot_row_view(row, d_time) + marginal;
        action[PRIMARY_QD1] = self
            .family
            .design_derivative_exit
            .dot_row_view(row, d_time);
        for &(primary, design) in self.slope_channels().as_slice() {
            action[primary] = design.dot_row_view(row, d_slope);
        }
        action
    }

    fn jacobian_action_matrix_rows(
        &self,
        factor: ArrayView2<'_, f64>,
        start: usize,
        end: usize,
    ) -> Array2<f64> {
        assert_eq!(
            factor.nrows(),
            self.slices.total,
            "survival marginal-slope tiled Jacobian factor width must match coefficients",
        );
        // Block-tiled build for one row-tile: dense designs slice to a
        // contiguous row block and GEMM (`fast_ab`), operator/sparse designs
        // fall to a row-local dot over the range. Bounds peak memory to the
        // tile while keeping BLAS-3 on the materialized designs.
        let b = end.saturating_sub(start);
        self.assemble_jf(factor, b, |design, factor_block| {
            crate::row_kernel::row_kernel_design_jf_rows(design, factor_block, start, end)
        })
    }

    fn jacobian_transpose_action(&self, row: usize, v: &[f64; P], out: &mut [f64]) {
        {
            let mut time = ndarray::ArrayViewMut1::from(&mut out[self.slices.time.clone()]);
            self.family
                .design_entry
                .axpy_row_into(row, v[PRIMARY_Q0], &mut time)
                .expect("time entry axpy dim mismatch");
            self.family
                .design_exit
                .axpy_row_into(row, v[PRIMARY_Q1], &mut time)
                .expect("time exit axpy dim mismatch");
            self.family
                .design_derivative_exit
                .axpy_row_into(row, v[PRIMARY_QD1], &mut time)
                .expect("time deriv axpy dim mismatch");
        }
        {
            let mut marginal = ndarray::ArrayViewMut1::from(&mut out[self.slices.marginal.clone()]);
            self.family
                .marginal_design
                .axpy_row_into(row, v[PRIMARY_Q0] + v[PRIMARY_Q1], &mut marginal)
                .expect("marginal axpy dim mismatch");
        }
        {
            let mut slope = ndarray::ArrayViewMut1::from(&mut out[self.slices.slope.clone()]);
            for &(primary, design) in self.slope_channels().as_slice() {
                design
                    .axpy_row_into(row, v[primary], &mut slope)
                    .expect("slope axpy dim mismatch");
            }
        }
    }

    fn add_pullback_hessian(&self, row: usize, h: &[[f64; P]; P], target: &mut Array2<f64>) {
        let mut h_arr = Array2::<f64>::zeros((P, P));
        for a in 0..P {
            for b in 0..P {
                h_arr[[a, b]] = h[a][b];
            }
        }
        self.family
            .add_pullback_primary_hessian(target, row, &self.slices, &h_arr);
    }

    /// The rigid joint Hessian `Σ_r w_r J_rᵀ H_r J_r`, block by block.
    ///
    /// Each leaf of the row fold weighs its design rows by the primary Hessians
    /// and closes every block with sequential matrix products, so the rows are
    /// read once, in cache, and the result does not depend on the pool width. A
    /// leaf holds at least as many rows as there are coefficients, so summing the
    /// leaves costs less than forming them.
    fn hessian_dense_override(
        &self,
        rows: &crate::row_kernel::RowSet,
        row_hessians: &[[[f64; P]; P]],
    ) -> Option<Result<Array2<f64>, String>> {
        let total = self.slices.total;
        let blocks = self.hessian_blocks();
        let count = rows.walk_len(self.family.n);
        let leaf = total.max(gam_linalg::pairwise_reduce::BASE_CHUNK);
        let folded = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold_by_work(
            count.div_ceil(leaf),
            leaf,
            |leaves| {
                let positions = leaves.start * leaf..(leaves.end * leaf).min(count);
                self.hessian_leaf(&blocks, rows, positions, row_hessians)
            },
            |left, right| Ok::<_, String>(left + right),
        );
        Some(folded.map(|dense| {
            let mut dense = dense.unwrap_or_else(|| Array2::zeros((total, total)));
            for (at, (left, _)) in blocks.iter().enumerate() {
                for (right, _) in &blocks[at + 1..] {
                    let upper = dense.slice(s![left.clone(), right.clone()]).to_owned();
                    dense.slice_mut(s![right.clone(), left.clone()]).assign(&upper.t());
                }
            }
            dense
        }))
    }

    fn add_diagonal_quadratic(&self, row: usize, h: &[[f64; P]; P], diag: &mut [f64]) {
        let designs: [(usize, &DesignMatrix); 3] = [
            (PRIMARY_Q0, &self.family.design_entry),
            (PRIMARY_Q1, &self.family.design_exit),
            (PRIMARY_QD1, &self.family.design_derivative_exit),
        ];
        for &(pi, des) in &designs {
            {
                let mut td = ndarray::ArrayViewMut1::from(&mut diag[self.slices.time.clone()]);
                des.squared_axpy_row_into(row, h[pi][pi], &mut td)
                    .expect("time squared_axpy dim mismatch");
            }
            for &(pj, des_j) in &designs {
                if pj <= pi {
                    continue;
                }
                let mut td = ndarray::ArrayViewMut1::from(&mut diag[self.slices.time.clone()]);
                des.crossdiag_axpy_row_into(row, des_j, 2.0 * h[pi][pj], &mut td)
                    .expect("time crossdiag dim mismatch");
            }
        }
        {
            let alpha =
                h[PRIMARY_Q0][PRIMARY_Q0] + 2.0 * h[PRIMARY_Q0][PRIMARY_Q1] + h[PRIMARY_Q1][PRIMARY_Q1];
            let mut md = ndarray::ArrayViewMut1::from(&mut diag[self.slices.marginal.clone()]);
            self.family
                .marginal_design
                .squared_axpy_row_into(row, alpha, &mut md)
                .expect("marginal squared_axpy dim mismatch");
        }
        {
            let channels = self.slope_channels();
            let slope_designs = channels.as_slice();
            for (index, &(primary, design)) in slope_designs.iter().enumerate() {
                let mut gd =
                    ndarray::ArrayViewMut1::from(&mut diag[self.slices.slope.clone()]);
                design
                    .squared_axpy_row_into(row, h[primary][primary], &mut gd)
                    .expect("slope squared_axpy dim mismatch");
                for &(other_primary, other_design) in &slope_designs[index + 1..] {
                    design
                        .crossdiag_axpy_row_into(
                            row,
                            other_design,
                            2.0 * h[primary][other_primary],
                            &mut gd,
                        )
                        .expect("slope crossdiag dim mismatch");
                }
            }
        }
    }

    /// The directional derivatives of the joint Hessian along every coefficient
    /// axis, from one list of third derivatives per walked row (gam#979).
    fn directional_derivative_all_axes_dense_override(
        &self,
        rows: &crate::row_kernel::RowSet,
        p: usize,
    ) -> Option<Result<Vec<Array2<f64>>, String>> {
        if p != self.n_coefficients() {
            return Some(Err(format!(
                "survival marginal-slope directional_derivative_all_axes_dense_override: \
                 axis count {p} disagrees with n_coefficients() {}",
                self.n_coefficients(),
            )));
        }
        Some(self.row_derivatives(rows, 3).and_then(|third| {
            let tensors: Vec<_> = third.iter().map(|list| list.tensor()).collect();
            self.all_axes_primary_tensor_pullback(rows, &tensors)
        }))
    }

    /// The second directional derivatives of the joint Hessian along `d_beta_u`
    /// and every coefficient axis (gam#979).
    fn second_directional_derivative_all_axes_dense_override(
        &self,
        rows: &crate::row_kernel::RowSet,
        d_beta_u: &[f64],
    ) -> Option<Result<Vec<Array2<f64>>, String>> {
        if d_beta_u.len() != self.n_coefficients() {
            return Some(Err(format!(
                "survival marginal-slope second_directional_derivative_all_axes_dense_override: \
                 fixed direction has {} entries, expected {}",
                d_beta_u.len(),
                self.n_coefficients(),
            )));
        }
        Some(self.row_derivatives(rows, 4).and_then(|fourth| {
            self.second_directional_derivative_from_lists(rows, d_beta_u, &fourth)
        }))
    }
}

impl<const P: usize, G: SlopeRowGeometry<P>> SurvivalMarginalSlopeRowKernel<P, G> {
    /// Assemble the `(n_out × P·rank)` joint Jacobian-action projection `Jᵢ · F`
    /// from the four primary axes — `[entry+marginal | exit+marginal |
    /// derivative | slope]` — given a per-axis builder `axis(design,
    /// factor_block)` that produces that design's `n_out × rank` contribution.
    /// The whole-projection path passes the batched builder; the block-tiled
    /// path passes the row-range builder. Either way at most one axis transient
    /// is alive at a time: the marginal block feeds both the entry and exit
    /// axes, so it is built once and dropped, and every other axis is a
    /// statement-scoped temporary — keeping the assembly peak at
    /// `output + one n_out×rank block` rather than five blocks at once.
    pub(crate) fn assemble_jf<F>(
        &self,
        factor: ArrayView2<'_, f64>,
        n_out: usize,
        axis: F,
    ) -> Array2<f64>
    where
        F: Fn(&DesignMatrix, ArrayView2<'_, f64>) -> Array2<f64>,
    {
        let rank = factor.ncols();
        if rank == 0 {
            return Array2::<f64>::zeros((n_out, 0));
        }
        let f_time = factor.slice(s![self.slices.time.clone(), ..]);
        let f_marginal = factor.slice(s![self.slices.marginal.clone(), ..]);
        let f_slope = factor.slice(s![self.slices.slope.clone(), ..]);

        let jf_marginal = axis(&self.family.marginal_design, f_marginal);
        let mut axis0 = axis(&self.family.design_entry, f_time);
        axis0 += &jf_marginal;
        let mut axis1 = axis(&self.family.design_exit, f_time);
        axis1 += &jf_marginal;
        let axis2 = axis(&self.family.design_derivative_exit, f_time);
        // One slot per primary, filled by index rather than by push order, so a
        // frame whose slope owns three primaries cannot silently pack them into
        // the wrong axes.
        let mut slots: [Option<Array2<f64>>; P] = std::array::from_fn(|_| None);
        slots[PRIMARY_Q0] = Some(axis0);
        slots[PRIMARY_Q1] = Some(axis1);
        slots[PRIMARY_QD1] = Some(axis2);
        for &(primary, design) in self.slope_channels().as_slice() {
            slots[primary] = Some(axis(design, f_slope));
        }
        let axes: [(usize, Array2<f64>); P] = std::array::from_fn(|primary| {
            (
                primary,
                slots[primary].take().expect(
                    "every primary of the frame owns exactly one J·F axis: the three location \
                     channels plus the slope layout's follow-up channels",
                ),
            )
        });
        crate::row_kernel::row_kernel_pack_jf_axes::<P>(n_out, rank, axes)
    }
}

impl<const P: usize, G: SlopeRowGeometry<P>> SurvivalMarginalSlopeRowKernel<P, G> {
    /// The coefficient blocks, each with its designs and the primaries a design
    /// moves. The block with fewer designs comes first, because a pair of blocks
    /// costs one matrix product per design of its first block.
    fn hessian_blocks(&self) -> [HessianBlock<'_>; 3] {
        let family = &self.family;
        [
            (
                self.slices.marginal.clone(),
                vec![(vec![PRIMARY_Q0, PRIMARY_Q1], &family.marginal_design)],
            ),
            (
                self.slices.slope.clone(),
                self.slope_channels()
                    .as_slice()
                    .iter()
                    .map(|&(primary, design)| (vec![primary], design))
                    .collect(),
            ),
            (
                self.slices.time.clone(),
                vec![
                    (vec![PRIMARY_Q0], &family.design_entry),
                    (vec![PRIMARY_Q1], &family.design_exit),
                    (vec![PRIMARY_QD1], &family.design_derivative_exit),
                ],
            ),
        ]
    }

    /// The upper blocks of the joint Hessian over the walk positions `positions`.
    fn hessian_leaf(
        &self,
        blocks: &[HessianBlock<'_>; 3],
        rows: &crate::row_kernel::RowSet,
        positions: core::ops::Range<usize>,
        row_hessians: &[[[f64; P]; P]],
    ) -> Result<Array2<f64>, String> {
        // A sparse design whose dense form exceeds this adds its stored entries'
        // outer products; every other design is read as dense rows.
        const SPARSE_PANEL_BYTES: usize = 64 << 20;
        let row_count = rows.walk_len(self.family.n);
        let walked: Vec<(usize, f64)> =
            positions.clone().map(|position| rows.row_at(position)).collect();
        let panels = blocks
            .iter()
            .flat_map(|(_, members)| members)
            .map(|&(_, design)| {
                if design.is_sparse()
                    && gam_runtime::resource::dense_f64_bytes(row_count, design.ncols())
                        .is_none_or(|bytes| bytes > SPARSE_PANEL_BYTES)
                {
                    return Ok(None);
                }
                match rows {
                    crate::row_kernel::RowSet::All => super::block_jacobians::design_row_block(
                        design,
                        positions.clone(),
                        "survival marginal-slope joint Hessian",
                    ),
                    crate::row_kernel::RowSet::Subsample { .. } => design
                        .try_row_gather(&walked.iter().map(|&(row, _)| row).collect::<Vec<_>>())
                        .map(Into::into)
                        .map_err(|error| {
                            format!("survival marginal-slope joint Hessian: design row gather failed: {error}")
                        }),
                }
                .map(Some)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let weight = |at: usize, left: &[usize], right: &[usize]| {
            let (row, row_weight) = walked[at];
            let entries = left.iter().map(|&a| right.iter().map(|&b| row_hessians[row][a][b]).sum::<f64>());
            row_weight * entries.sum::<f64>()
        };
        let mut dense = Array2::<f64>::zeros((self.slices.total, self.slices.total));
        let mut left_at = 0;
        for (at, (left_columns, left_members)) in blocks.iter().enumerate() {
            let left_panels = &panels[left_at..left_at + left_members.len()];
            let mut right_at = left_at;
            for (right_columns, right_members) in &blocks[at..] {
                let right_panels = &panels[right_at..right_at + right_members.len()];
                let mut target = dense.slice_mut(s![left_columns.clone(), right_columns.clone()]);
                for ((left, left_design), left_panel) in left_members.iter().zip(left_panels) {
                    let mut weighted = Array2::<f64>::zeros((walked.len(), right_columns.len()));
                    for ((right, right_design), right_panel) in right_members.iter().zip(right_panels) {
                        for (local, &(row, _)) in walked.iter().enumerate() {
                            let weight = weight(local, left, right);
                            match (left_panel, right_panel) {
                                (Some(_), Some(panel)) => {
                                    weighted.row_mut(local).scaled_add(weight, &panel.row(local))
                                }
                                _ => left_design.row_outer_into_view(
                                    row,
                                    right_design,
                                    weight,
                                    target.view_mut(),
                                )?,
                            }
                        }
                    }
                    if let Some(panel) = left_panel {
                        target += &gam_linalg::faer_ndarray::fast_atb_with_parallelism(
                            panel,
                            &weighted,
                            faer::Par::Seq,
                        );
                    }
                }
                right_at += right_members.len();
            }
            left_at += left_members.len();
        }
        Ok(dense)
    }

    /// `Σ_r Jᵀ K_r J` with `K_r = per_row(r, JWJᵀ)` and `J` the row's Jacobian.
    ///
    /// Each leaf of the row fold is three matrix products with its Jacobian rows,
    /// and the result does not depend on the pool width.
    pub(super) fn chunked_pullback_reduce(
        &self,
        weight: &Array2<f64>,
        per_row: impl Fn(usize, &[[f64; P]; P]) -> Result<[[f64; P]; P], String> + Sync,
    ) -> Result<Array2<f64>, String> {
        let (n, p) = (self.family.n, self.slices.total);
        if weight.dim() != (p, p) {
            return Err(format!(
                "survival contracted trace Hessian: trace weight {:?}, expected ({p}, {p})",
                weight.dim()
            ));
        }
        let identity = Array2::<f64>::eye(p);
        let folded = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            n,
            |rows| self.pullback_chunk(rows, identity.view(), weight, &per_row),
            |left, right| Ok::<_, String>(left + right),
        )?;
        Ok(folded.unwrap_or_else(|| Array2::zeros((p, p))))
    }

    /// One block of [`Self::chunked_pullback_reduce`], out of line so that `per_row`'s
    /// row program is not part of Rayon's split frame (gam#2967).
    #[inline(never)]
    fn pullback_chunk(
        &self,
        rows: core::ops::Range<usize>,
        identity: ArrayView2<'_, f64>,
        weight: &Array2<f64>,
        per_row: &impl Fn(usize, &[[f64; P]; P]) -> Result<[[f64; P]; P], String>,
    ) -> Result<Array2<f64>, String> {
        let jacobian = self
            .jacobian_action_matrix_rows(identity, rows.start, rows.end)
            .into_shape_with_order((rows.len() * P, self.slices.total))
            .map_err(|error| format!("survival contracted trace Hessian: {error}"))?;
        let weighted = jacobian.dot(weight);
        let mut pulled = Array2::<f64>::zeros(jacobian.dim());
        for (position, row) in rows.enumerate() {
            let at = position * P;
            let projected = std::array::from_fn(|a| {
                std::array::from_fn(|b| weighted.row(at + a).dot(&jacobian.row(at + b)))
            });
            let kernel = per_row(row, &projected)?;
            for a in 0..P {
                for b in 0..P {
                    pulled.row_mut(at + a).scaled_add(kernel[a][b], &jacobian.row(at + b));
                }
            }
        }
        Ok(jacobian.t().dot(&pulled))
    }

    /// Pull back a symmetric primary third tensor along every coefficient axis.
    /// Higher information derivatives first contract their fixed directions
    /// into this tensor, so all orders share the same assembly
    /// ([`crate::row_kernel::all_axes_symmetric_tensor_pullback`]).
    pub(super) fn all_axes_primary_tensor_pullback(
        &self,
        rows: &crate::row_kernel::RowSet,
        tensors: &[[[[f64; P]; P]; P]],
    ) -> Result<Vec<Array2<f64>>, String> {
        use crate::row_kernel::AllAxesPullbackError;
        crate::row_kernel::all_axes_symmetric_tensor_pullback(self, rows, tensors).map_err(|error| match error {
            AllAxesPullbackError::TensorRowCount { .. } => {
                "survival all-axes primary tensor row count mismatch".to_string()
            }
            AllAxesPullbackError::TileShape { got, expected } => format!(
                "survival marginal-slope all-axes J·I tile shape {got:?}, expected {expected:?}"
            ),
        })
    }

    /// The second directional derivatives along `direction` and every coefficient
    /// axis, from the fourth derivatives of the walked rows.
    fn second_directional_derivative_from_lists(
        &self,
        rows: &crate::row_kernel::RowSet,
        direction: &[f64],
        fourth: &[G::Derivative],
    ) -> Result<Vec<Array2<f64>>, String> {
        let tensors: Vec<_> = fourth
            .par_iter()
            .enumerate()
            .map(|(position, list)| {
                let along = self.jacobian_action(rows.row_at(position).0, direction);
                list.contract(&along).tensor()
            })
            .collect();
        self.all_axes_primary_tensor_pullback(rows, &tensors)
    }

    /// The second directional derivatives along each of `directions` and every
    /// coefficient axis. The fourth derivatives of the rows depend only on the
    /// coefficient snapshot, so the batch shares them.
    pub(crate) fn second_directional_derivative_all_axes_each(
        &self,
        directions: &[&[f64]],
        consume: &mut dyn FnMut(usize, Vec<Array2<f64>>) -> Result<(), String>,
    ) -> Result<(), String> {
        let p = self.n_coefficients();
        if let Some(direction) = directions.iter().find(|direction| direction.len() != p) {
            return Err(format!(
                "survival marginal-slope batched second directional derivative: direction has {} \
                 entries, expected {p}",
                direction.len()
            ));
        }
        let rows = crate::row_kernel::RowSet::All;
        let fourth = self.row_derivatives(&rows, 4)?;
        for (index, direction) in directions.iter().enumerate() {
            consume(index, self.second_directional_derivative_from_lists(&rows, direction, &fourth)?)?;
        }
        Ok(())
    }
}
