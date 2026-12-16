//! The rigid per-row `RowKernel<4>` implementation and its Jacobian-action
//! assembly helpers: the memory-efficient row-at-a-time kernel used on the
//! no-flex hot path.

use super::*;

use gam_math::jet_scalar::JetScalar;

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

    fn jacobian_action_matrix(&self, factor: ArrayView2<'_, f64>) -> Option<Array2<f64>> {
        if factor.nrows() != self.slices.total {
            return None;
        }
        self.tiled_jacobian_action_matrix(factor)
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

    /// Storage-aware block assembly of the rigid survival joint Hessian.
    ///
    /// Every coefficient block is the weighted cross-product
    ///
    /// ```text
    /// Σᵢ wᵢ xᵢ yᵢᵀ = Xᵀ diag(w) Y.
    /// ```
    ///
    /// Every pair whose dense row panels fit the fixed working-set budget uses
    /// bounded, row-chunked BLAS-3 Grams, irrespective of its source storage.
    /// A sparse pair stays on the sparse-aware row-outer primitive only when
    /// densifying both panels would exceed that budget. This decision is made
    /// per block pair, not for the whole Hessian: sparse is a storage choice,
    /// not a reason to force a small 800×12 derivative design through thousands
    /// of scalar row-view updates.
    /// Operator panels are materialized under a fixed byte budget, while
    /// materialized designs are borrowed as zero-copy views. Every `RowSet` is
    /// handled: the Grams run over the row set's walk positions, with each
    /// walked row's Horvitz–Thompson weight folded into its Gram weights.
    fn hessian_dense_override(
        &self,
        rows: &crate::row_kernel::RowSet,
        row_hessians: &[[[f64; P]; P]],
    ) -> Option<Result<Array2<f64>, String>> {
        if row_hessians.len() != self.family.n {
            return Some(Err(format!(
                "survival marginal-slope hessian_dense_override row-Hessian length mismatch: \
                 got {}, expected {}",
                row_hessians.len(),
                self.family.n,
            )));
        }

        let time_designs = [
            &self.family.design_entry,
            &self.family.design_exit,
            &self.family.design_derivative_exit,
        ];
        let marginal_design = &self.family.marginal_design;
        let slope_channels = self.slope_channels();
        let slope_designs = slope_channels.as_slice();

        Some((|| {
            /// Design rows at walk positions `positions` of `rows`: the
            /// contiguous full-data block under `RowSet::All`, the stored rows
            /// gathered in walk order under a subsample.
            fn dense_chunk<'a>(
                design: &'a DesignMatrix,
                rows: &crate::row_kernel::RowSet,
                positions: std::ops::Range<usize>,
                label: &str,
            ) -> Result<ndarray::CowArray<'a, f64, ndarray::Ix2>, String> {
                let (start, end) = (positions.start, positions.end);
                match rows {
                    crate::row_kernel::RowSet::All => match design.as_dense_ref() {
                        Some(full) => Ok(full.slice(s![positions, ..]).into()),
                        None => design.try_row_chunk(positions).map(Into::into).map_err(|error| {
                            format!(
                                "survival marginal-slope dense Hessian {label} \
                                 try_row_chunk({start}..{end}): {error}"
                            )
                        }),
                    },
                    crate::row_kernel::RowSet::Subsample { rows: stored, .. } => {
                        let indices = stored[positions].iter().map(|row| row.index).collect::<Vec<_>>();
                        design.try_row_gather(&indices).map(Into::into).map_err(|error| {
                            format!(
                                "survival marginal-slope dense Hessian {label} \
                                 try_row_gather over positions {start}..{end}: {error}"
                            )
                        })
                    }
                }
            }

            /// `target += Σ_k weights[k] · left[r_k]ᵀ right[r_k]` over the walk
            /// positions `k` of `rows`, `r_k` the walked full-data row.
            fn add_weighted_cross(
                left: &DesignMatrix,
                right: &DesignMatrix,
                rows: &crate::row_kernel::RowSet,
                weights: &Array1<f64>,
                mut target: ndarray::ArrayViewMut2<'_, f64>,
                label: &str,
            ) -> Result<(), String> {
                let n = weights.len();
                if left.nrows() != right.nrows() || rows.walk_len(left.nrows()) != n {
                    return Err(format!(
                        "survival marginal-slope Hessian {label} row mismatch: \
                         left={} right={} weights={n}",
                        left.nrows(),
                        right.nrows(),
                    ));
                }
                // Storage does not determine the arithmetic schedule. A
                // sparse panel that is small enough to fit the same bounded
                // dense working set is materialized once per chunk and closed
                // by BLAS-3; only an over-budget sparse pair streams row outers.
                const PANEL_BUDGET_BYTES: usize = 64 * 1024 * 1024;
                const MAX_CHUNK_ROWS: usize = 8_192;
                let columns_per_row = left
                    .ncols()
                    .saturating_add(right.ncols())
                    .max(1);
                let bytes_per_row =
                    columns_per_row.saturating_mul(std::mem::size_of::<f64>());
                let full_panel_bytes = n.saturating_mul(bytes_per_row);
                let sparse_requires_streaming = (left.is_sparse() || right.is_sparse())
                    && full_panel_bytes > PANEL_BUDGET_BYTES;
                if sparse_requires_streaming {
                    for position in 0..n {
                        let weight = weights[position];
                        if weight == 0.0 {
                            continue;
                        }
                        let row = rows.row_at(position).0;
                        left.row_outer_into_view(
                            row,
                            right,
                            weight,
                            target.view_mut(),
                        )
                        .map_err(|error| {
                            format!(
                                "survival marginal-slope sparse Hessian {label} row {row}: {error}"
                            )
                        })?;
                    }
                    return Ok(());
                }

                // Bound the two simultaneous dense/operator/sparse panels. A
                // wide pair gets shorter chunks automatically; a narrow pair
                // gets at most 8K rows so each Gram is cache-friendly.
                let chunk_rows = (PANEL_BUDGET_BYTES / bytes_per_row)
                    .max(1)
                    .min(MAX_CHUNK_ROWS);
                // Each chunk's Gram is closed on its own worker with a
                // sequential GEMM, then added into the target in chunk order.
                // Issued from a serial chunk loop, every GEMM fanned out to the
                // whole pool and the pool spent the assembly waiting at faer's
                // barrier (gnomon#2337). The additions below keep the serial
                // loop's order, so the assembled block is unchanged.
                use rayon::iter::{IntoParallelIterator, ParallelIterator};
                let starts: Vec<usize> = (0..n).step_by(chunk_rows).collect();
                let grams = starts
                    .into_par_iter()
                    .map(|start| -> Result<Array2<f64>, String> {
                        gam_problem::with_nested_parallel(|| {
                            let end = (start + chunk_rows).min(n);
                            let left_chunk =
                                dense_chunk(left, rows, start..end, &format!("{label}/left"))?;
                            let right_chunk =
                                dense_chunk(right, rows, start..end, &format!("{label}/right"))?;
                            let local_weights = weights.slice(s![start..end]).to_owned();
                            Ok(gam_linalg::faer_ndarray::fast_xt_diag_y(
                                &left_chunk,
                                &local_weights,
                                &right_chunk,
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                for gram in grams {
                    target.scaled_add(1.0, &gram);
                }
                Ok(())
            }

            let n = row_hessians.len();
            for (label, design) in [
                ("time-entry", time_designs[0]),
                ("time-exit", time_designs[1]),
                ("time-derivative", time_designs[2]),
                ("marginal", marginal_design),
            ]
            .into_iter()
            .chain(
                slope_designs
                    .iter()
                    .map(|&(_, design)| ("slope", design)),
            ) {
                if design.nrows() != n {
                    return Err(format!(
                        "survival marginal-slope dense Hessian {label} rows={} != hessians={n}",
                        design.nrows(),
                    ));
                }
            }
            // Per walk position: the walked row's primary Hessian entry times its
            // Horvitz–Thompson weight.
            let weights: [[Array1<f64>; P]; P] = std::array::from_fn(|primary_a| {
                std::array::from_fn(|primary_b| {
                    Array1::from_iter((0..rows.walk_len(n)).map(|position| {
                        let (row, weight) = rows.row_at(position);
                        weight * row_hessians[row][primary_a][primary_b]
                    }))
                })
            });
            let mut dense =
                Array2::<f64>::zeros((self.slices.total, self.slices.total));

            for primary_a in 0..3 {
                for primary_b in 0..3 {
                    add_weighted_cross(
                        time_designs[primary_a],
                        time_designs[primary_b],
                        rows,
                        &weights[primary_a][primary_b],
                        dense.slice_mut(s![
                            self.slices.time.clone(),
                            self.slices.time.clone()
                        ]),
                        "time/time",
                    )?;
                }
            }

            let mm_weight =
                &weights[0][0] + &weights[0][1] + &weights[1][0] + &weights[1][1];
            add_weighted_cross(
                marginal_design,
                marginal_design,
                rows,
                &mm_weight,
                dense.slice_mut(s![
                    self.slices.marginal.clone(),
                    self.slices.marginal.clone()
                ]),
                "marginal/marginal",
            )?;
            for &(primary_left, design_left) in slope_designs {
                for &(primary_right, design_right) in slope_designs {
                    add_weighted_cross(
                        design_left,
                        design_right,
                        rows,
                        &weights[primary_left][primary_right],
                        dense.slice_mut(s![
                            self.slices.slope.clone(),
                            self.slices.slope.clone()
                        ]),
                        "slope/slope",
                    )?;
                }
                let mg_weight =
                    &weights[PRIMARY_Q0][primary_left] + &weights[PRIMARY_Q1][primary_left];
                add_weighted_cross(
                    marginal_design,
                    design_left,
                    rows,
                    &mg_weight,
                    dense.slice_mut(s![
                        self.slices.marginal.clone(),
                        self.slices.slope.clone()
                    ]),
                    "marginal/slope",
                )?;
            }

            for primary_a in 0..3 {
                for &(primary_slope, design_slope) in slope_designs {
                    add_weighted_cross(
                        time_designs[primary_a],
                        design_slope,
                        rows,
                        &weights[primary_a][primary_slope],
                        dense.slice_mut(s![
                            self.slices.time.clone(),
                            self.slices.slope.clone()
                        ]),
                        "time/slope",
                    )?;
                }
                let tm_weight = &weights[primary_a][0] + &weights[primary_a][1];
                add_weighted_cross(
                    time_designs[primary_a],
                    marginal_design,
                    rows,
                    &tm_weight,
                    dense.slice_mut(s![
                        self.slices.time.clone(),
                        self.slices.marginal.clone()
                    ]),
                    "time/marginal",
                )?;
            }

            // Match the rigid pullback's symmetry contract: the primary
            // Hessian is symmetric, and each off-diagonal coefficient block is
            // assembled once then mirrored exactly.
            for (upper_rows, upper_columns, lower_rows, lower_columns) in [
                (
                    self.slices.marginal.clone(),
                    self.slices.slope.clone(),
                    self.slices.slope.clone(),
                    self.slices.marginal.clone(),
                ),
                (
                    self.slices.time.clone(),
                    self.slices.slope.clone(),
                    self.slices.slope.clone(),
                    self.slices.time.clone(),
                ),
                (
                    self.slices.time.clone(),
                    self.slices.marginal.clone(),
                    self.slices.marginal.clone(),
                    self.slices.time.clone(),
                ),
            ] {
                let upper = dense
                    .slice(s![upper_rows, upper_columns])
                    .to_owned();
                dense
                    .slice_mut(s![lower_rows, lower_columns])
                    .assign(&upper.t());
            }

            static HESSIAN_STORAGE_LOGGED: std::sync::Once = std::sync::Once::new();
            HESSIAN_STORAGE_LOGGED.call_once(|| {
                log::debug!(
                    "[STAGE] survival marginal-slope hybrid Hessian assembly: \
                     sparse=({},{},{},{},{}) dims=({},{},{},{},{})",
                    time_designs[0].is_sparse(),
                    time_designs[1].is_sparse(),
                    time_designs[2].is_sparse(),
                    marginal_design.is_sparse(),
                    slope_designs.iter().any(|&(_, d)| d.is_sparse()),
                    time_designs[0].ncols(),
                    time_designs[1].ncols(),
                    time_designs[2].ncols(),
                    marginal_design.ncols(),
                    slope_designs[0].1.ncols(),
                );
            });
            Ok(dense)
        })())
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

    /// The whole-projection `J · F` (`n × P·rank`), built one row tile at a time
    /// with [`Self::assemble_jf`]'s channel map. Each tile forms every channel's
    /// product through the design's `row_chunk_matmul_into` (its rows times the
    /// factor block in one sequential GEMM, unless an operator keeps the
    /// association of its own `apply`), adds the marginal block, formed once per
    /// tile, into both location channels, and writes its own rows of the output.
    ///
    /// The former build formed each channel over all rows, paid one full matvec
    /// per factor column on an operator-backed design, then packed five
    /// `n × rank` blocks and added the marginal block into the output on one
    /// thread: 9.7 s of the 12.1 s of single-threaded J·F time on the AoU death
    /// fit (gnomon#2337). Tiles write disjoint rows, so the result does not
    /// depend on the pool width, and a dense design's entries are the same
    /// k-ordered GEMM sums as before.
    fn tiled_jacobian_action_matrix(&self, factor: ArrayView2<'_, f64>) -> Option<Array2<f64>> {
        let governor = gam_runtime::resource::MemoryGovernor::global();
        self.tiled_jacobian_action_matrix_within(
            factor,
            &|bytes| {
                governor
                    .try_reserve(bytes, "survival marginal-slope J·F row tiles")
                    .ok()
            },
            &|| governor.remaining_bytes(),
        )
    }

    /// [`Self::tiled_jacobian_action_matrix`] with its tile buffers reserved
    /// through `reserve`, which answers a byte request with a held reservation
    /// or `None` for a refusal.
    ///
    /// Every tile in flight holds its buffers' reservation. On a refusal the
    /// build first runs fewer tiles at once, then halves the tile height, down to
    /// 32 rows. Tiles are near-equal slices of at least that many rows, so no
    /// GEMM runs on a sliver, and on a dense design neither the tile height nor
    /// the number in flight changes a bit of the result. When not even one
    /// minimal tile is admitted, or a design cannot produce its rows, the build
    /// returns `None`, the caller's cue for its per-row route,
    /// and says so once per fit with the refused tile's size and the budget left.
    pub(super) fn tiled_jacobian_action_matrix_within(
        &self,
        factor: ArrayView2<'_, f64>,
        reserve: &dyn Fn(usize) -> Option<gam_runtime::resource::MemoryReservation>,
        remaining: &dyn Fn() -> usize,
    ) -> Option<Array2<f64>> {
        // Tile height to aim for, and the least it is halved to under refusal.
        const JF_TILE_ROWS: usize = 256;
        const JF_MIN_TILE_ROWS: usize = 32;

        let n = self.family.n;
        let rank = factor.ncols();
        if rank == 0 {
            return Some(Array2::<f64>::zeros((n, 0)));
        }
        let block = |range: std::ops::Range<usize>| {
            factor.slice(s![range, ..]).as_standard_layout().into_owned()
        };
        let f_time = block(self.slices.time.clone());
        let f_marginal = block(self.slices.marginal.clone());
        let f_slope = block(self.slices.slope.clone());
        // (design, factor block, adds the marginal block), one per primary,
        // filled by index as `assemble_jf` fills its slots.
        let mut slots: [Option<(&DesignMatrix, &Array2<f64>, bool)>; P] =
            std::array::from_fn(|_| None);
        slots[PRIMARY_Q0] = Some((&self.family.design_entry, &f_time, true));
        slots[PRIMARY_Q1] = Some((&self.family.design_exit, &f_time, true));
        slots[PRIMARY_QD1] = Some((&self.family.design_derivative_exit, &f_time, false));
        for &(primary, design) in self.slope_channels().as_slice() {
            slots[primary] = Some((design, &f_slope, false));
        }
        let channels: [(&DesignMatrix, &Array2<f64>, bool); P] = std::array::from_fn(|primary| {
            slots[primary].expect(
                "every primary of the frame owns exactly one J·F axis: the three location \
                 channels plus the slope layout's follow-up channels",
            )
        });
        let max_cols = channels
            .iter()
            .map(|(design, _, _)| design.ncols())
            .fold(self.family.marginal_design.ncols(), usize::max);

        let mut out = Array2::<f64>::zeros((n, P * rank));
        if n == 0 {
            return Some(out);
        }
        // Per tile in flight: one channel product and the marginal product, and
        // inside `row_chunk_matmul_into` the design rows and their GEMM result,
        // with room for a coefficient transform's inner rows up to twice the
        // design's width.
        let tile_bytes =
            |rows: usize| gam_runtime::resource::dense_f64_bytes(rows, 2 * max_cols + 3 * rank);
        let mut target_rows = JF_TILE_ROWS;
        let (n_tiles, in_flight, tile_buffers) = loop {
            let n_tiles = (n / target_rows).max(1);
            let bytes = tile_bytes(n.div_ceil(n_tiles))?;
            let mut in_flight = rayon::current_num_threads().clamp(1, n_tiles);
            let admitted = loop {
                match reserve(bytes.checked_mul(in_flight)?) {
                    Some(reservation) => break Some(reservation),
                    None if in_flight > 1 => in_flight = in_flight.div_ceil(2),
                    None => break None,
                }
            };
            match admitted {
                Some(reservation) => break (n_tiles, in_flight, reservation),
                None if target_rows > JF_MIN_TILE_ROWS => target_rows /= 2,
                None => {
                    self.warn_jf_row_route_once(&format!(
                        "the memory governor refused one {bytes}-byte J·F row tile with {} bytes \
                         of budget left",
                        remaining()
                    ));
                    return None;
                }
            }
        };

        // Tile t is rows [t·n/n_tiles, (t+1)·n/n_tiles); slot s runs tiles
        // [s·n_tiles/in_flight, (s+1)·n_tiles/in_flight) on its own buffers.
        let tile_start = |tile: usize| tile * n / n_tiles;
        let mut slot_views = Vec::with_capacity(in_flight);
        let mut rest = out.view_mut();
        let mut consumed = 0;
        for slot in 0..in_flight {
            let first_tile = slot * n_tiles / in_flight;
            let end_row = tile_start((slot + 1) * n_tiles / in_flight);
            let (head, tail) = rest.split_at(Axis(0), end_row - consumed);
            slot_views.push((first_tile, (slot + 1) * n_tiles / in_flight, head));
            rest = tail;
            consumed = end_row;
        }
        let max_tile_rows = n.div_ceil(n_tiles);
        let built = slot_views.into_par_iter().try_for_each(|(first_tile, end_tile, mut slot_rows)| {
            let mut product = Array2::<f64>::zeros((max_tile_rows, rank));
            let mut marginal = Array2::<f64>::zeros((max_tile_rows, rank));
            let slot_start = tile_start(first_tile);
            for tile in first_tile..end_tile {
                let global = tile_start(tile)..tile_start(tile + 1);
                let len = global.len();
                let local = global.start - slot_start;
                self.family
                    .marginal_design
                    .row_chunk_matmul_into(global.clone(), f_marginal.view(), marginal.slice_mut(s![..len, ..]))
                    .map_err(|error| error.to_string())?;
                for (primary, &(design, factor_block, adds_marginal)) in channels.iter().enumerate() {
                    design
                        .row_chunk_matmul_into(global.clone(), factor_block.view(), product.slice_mut(s![..len, ..]))
                        .map_err(|error| error.to_string())?;
                    let mut target = slot_rows.slice_mut(s![
                        local..local + len,
                        primary * rank..(primary + 1) * rank
                    ]);
                    for i in 0..len {
                        for j in 0..rank {
                            target[[i, j]] = if adds_marginal {
                                product[[i, j]] + marginal[[i, j]]
                            } else {
                                product[[i, j]]
                            };
                        }
                    }
                }
            }
            Ok::<(), String>(())
        });
        drop(tile_buffers);
        match built {
            Ok(()) => Some(out),
            Err(reason) => {
                self.warn_jf_row_route_once(&format!("a design refused its J·F row tile: {reason}"));
                None
            }
        }
    }

    /// Log, once per fit, why J·F falls to the per-row route. A fit is
    /// identified by its family's shared weight vector, which every clone of
    /// the family and every kernel built from it hold.
    fn warn_jf_row_route_once(&self, reason: &str) {
        static LAST_FIT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let fit = Arc::as_ptr(&self.family.weights) as usize;
        if LAST_FIT.swap(fit, std::sync::atomic::Ordering::Relaxed) != fit {
            log::debug!(
                "[survival-marginal-slope] {reason}, so this fit builds J·F one row at a time, which \
                 is slower"
            );
        }
    }
}

impl<const P: usize, G: SlopeRowGeometry<P>> SurvivalMarginalSlopeRowKernel<P, G> {
    /// `Σ_r Jᵀ K_r J` with `K_r = per_row(r, JWJᵀ)` and `J` the row's Jacobian.
    ///
    /// Rows run in fixed blocks, each three matrix products with the block's
    /// Jacobian rows, and the blocks sum in order, so the result does not depend
    /// on the pool width.
    pub(super) fn chunked_pullback_reduce(
        &self,
        weight: &Array2<f64>,
        per_row: impl Fn(usize, &[[f64; P]; P]) -> Result<[[f64; P]; P], String> + Sync,
    ) -> Result<Array2<f64>, String> {
        use crate::outer_subsample::{ARROW_ROW_CHUNK, arrow_row_chunk_count};
        let (n, p) = (self.family.n, self.slices.total);
        if weight.dim() != (p, p) {
            return Err(format!(
                "survival contracted trace Hessian: trace weight {:?}, expected ({p}, {p})",
                weight.dim()
            ));
        }
        let identity = Array2::<f64>::eye(p);
        let blocks = (0..arrow_row_chunk_count(n))
            .into_par_iter()
            .map(|block| {
                let start = block * ARROW_ROW_CHUNK;
                let rows = start..(start + ARROW_ROW_CHUNK).min(n);
                self.pullback_chunk(rows, identity.view(), weight, &per_row)
            })
            .collect::<Result<Vec<Array2<f64>>, String>>()?;
        Ok(blocks.into_iter().fold(Array2::zeros((p, p)), |total, block| total + block))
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
