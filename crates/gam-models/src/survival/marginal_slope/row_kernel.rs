//! The rows of the rigid frames: their primaries, their inputs, the domain a row is admitted in,
//! and the joint loss of all of them through the shared row walks.

use super::*;
use crate::gamlss::SharedDesign;
use crate::gamlss::channel_rows::{Channels, Moved, RowLoss, SecondOrderRow};
use crate::gamlss::likelihood_rows::{PointDerivatives, PointRows, RowWorkspace};
use gam_linalg::pairwise_reduce::pairwise_sum;
use gam_math::jet_scalar::JetScalar;
use smallvec::smallvec;
use std::ops::RangeInclusive;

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

/// Apply the scalar domain contract of a row. The three witnesses come from the same
/// `row_program!` declaration as its value.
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

/// A rigid row's derivatives of one or several orders from the third on, one list for each.
pub(crate) struct RigidRowLists<D>(Vec<D>);

impl<D> RigidRowLists<D> {
    fn list<const P: usize>(&self, order: usize) -> Result<&D, String>
    where
        D: RowDerivative<P>,
    {
        let list = self.0.iter().find(|list| list.order() == order);
        list.ok_or_else(|| format!("a rigid row's derivatives of order {order} were not built"))
    }
}

impl<const P: usize, D: RowDerivative<P>> RowLoss<P> for RigidRowLists<D> {
    fn gradient(&self) -> Result<[f64; P], String> {
        Err("the lists of a rigid row do not hold its gradient".to_string())
    }

    fn curvature(&self, along: &[&[f64; P]]) -> Result<[[f64; P]; P], String> {
        let list = *self.list::<P>(along.len() + 2)?;
        Ok(along.iter().fold(list, |list, step| list.contract(step)).matrix())
    }

    fn slope_against(&self, gram: &[[f64; P]; P], along: &[usize]) -> Result<[f64; P], String> {
        let traced = self.list::<P>(3)?.trace(gram).vector();
        Ok(std::array::from_fn(|a| if along.contains(&a) { traced[a] } else { 0.0 }))
    }

    fn curvature_against(
        &self,
        gram: &[[f64; P]; P],
        along: &[(usize, usize)],
    ) -> Result<[[f64; P]; P], String> {
        let traced = self.list::<P>(4)?.trace(gram).matrix();
        let mut curvature = [[0.0; P]; P];
        for &(a, b) in along {
            curvature[a][b] = traced[a][b];
            curvature[b][a] = traced[b][a];
        }
        Ok(curvature)
    }
}

/// The rows of a rigid frame without a time wiggle, at fixed block states. Their primaries are
/// linear in the coefficients, so the walks over [`Channels`] serve every derivative of the
/// joint objective.
pub(crate) struct RigidRows<const P: usize, G: SlopeRowGeometry<P>> {
    pub(super) family: SurvivalMarginalSlopeFamily,
    pub(super) block_states: Vec<ParameterBlockState>,
    pub(super) slices: BlockSlices,
    pub(super) channels: Channels,
    geometry: std::marker::PhantomData<G>,
}

impl<const P: usize, G: SlopeRowGeometry<P>> RigidRows<P, G> {
    pub(crate) fn new(
        family: &SurvivalMarginalSlopeFamily,
        block_states: &[ParameterBlockState],
    ) -> Self {
        assert_eq!(
            family.slope_is_follow_up_varying(),
            G::FOLLOW_UP_VARYING,
            "the rows' primary frame does not match the family's slope layout",
        );
        assert_eq!(
            family.anchored_law_active(),
            G::ANCHORED,
            "the rows' primary frame does not match the family's latent law",
        );
        let slices = block_slices(family, block_states);
        let (time, marginal) = (slices.time.start, slices.marginal.start);
        let mut channels: Vec<(usize, SharedDesign, Moved)> = vec![
            (time, SharedDesign::new(&family.design_entry), smallvec![PRIMARY_Q0]),
            (time, SharedDesign::new(&family.design_exit), smallvec![PRIMARY_Q1]),
            (time, SharedDesign::new(&family.design_derivative_exit), smallvec![PRIMARY_QD1]),
            (marginal, SharedDesign::new(&family.marginal_design), smallvec![PRIMARY_Q0, PRIMARY_Q1]),
        ];
        for &(primary, design) in family.slope_layout.primary_channels().as_slice() {
            channels.push((slices.slope.start, SharedDesign::new(design), smallvec![primary]));
        }
        Self {
            family: family.clone(),
            block_states: block_states.to_vec(),
            slices,
            channels: Channels::moving(channels),
            geometry: std::marker::PhantomData,
        }
    }

    fn reading<R: RowLoss<P>>(&self, rows: Vec<R>) -> PointRows<P, R> {
        PointRows { channels: self.channels.clone(), rows }
    }

    pub(super) fn row_point(&self, row: usize) -> Result<([f64; P], RigidRowInputs<'_>), String> {
        let context = "survival marginal-slope row";
        let inputs = rigid_row_inputs(&self.family, &self.block_states, row, context)?;
        let primaries = rigid_row_kernel_primaries::<P, G>(&self.family, &self.block_states, row)?;
        Ok((primaries, inputs))
    }

    /// The log-likelihood, and the rows of the loss to second order.
    pub(crate) fn to_second_order(
        &self,
    ) -> Result<(f64, PointRows<P, SecondOrderRow<P>>), String> {
        let rows = (0..self.family.n).into_par_iter().map(|row| self.second_order_row(row));
        let rows = rows.collect::<Result<Vec<_>, String>>()?;
        let (values, rows): (Vec<f64>, Vec<SecondOrderRow<P>>) = rows.into_iter().unzip();
        Ok((-pairwise_sum(&values), self.reading(rows)))
    }

    /// Out of line, like [`Self::row_lists`], so that the row program is not part of Rayon's split
    /// frame (gam#2967).
    #[inline(never)]
    fn second_order_row(&self, row: usize) -> Result<(f64, SecondOrderRow<P>), String> {
        let (primaries, inputs) = self.row_point(row)?;
        let (value, gradient, hessian) = rigid_row_order2::<P, G>(&primaries, &inputs)?;
        Ok((value, SecondOrderRow { gradient, hessian }))
    }

    /// The rows' derivatives of the orders `orders`. They depend on the coefficients alone, so all
    /// directions and weights at one point share them (gam#979, gam#2979).
    pub(crate) fn lists(
        &self,
        orders: RangeInclusive<usize>,
    ) -> Result<PointRows<P, RigidRowLists<G::Derivative>>, String> {
        let rows = (0..self.family.n).into_par_iter().map(|row| self.row_lists(row, orders.clone()));
        Ok(self.reading(rows.collect::<Result<Vec<_>, String>>()?))
    }

    #[inline(never)]
    fn row_lists(
        &self,
        row: usize,
        orders: RangeInclusive<usize>,
    ) -> Result<RigidRowLists<G::Derivative>, String> {
        let (primaries, inputs) = self.row_point(row)?;
        let lists = orders.map(|order| rigid_row_derivative::<P, G>(order, &primaries, &inputs));
        lists.collect::<Result<Vec<_>, String>>().map(RigidRowLists)
    }

    /// `⟨W, D H²[e_a, e_b]⟩` along whatever moves the primaries of a row by its `directions` and
    /// leaves the row's Jacobian fixed: coefficient directions (gam#2894) or the offsets of a
    /// baseline chart (gam#2930).
    pub(crate) fn trace_curvature_along(
        &self,
        weight: &Array2<f64>,
        directions: impl Fn(usize) -> Result<RowDirections<P>, String> + Sync,
    ) -> Result<Array2<f64>, String> {
        let rows = (0..self.family.n).into_par_iter().map(|row| {
            let along = self.row_derivative_along(row, 4, directions(row)?)?;
            Ok(RigidRowLists(vec![along]))
        });
        self.reading(rows.collect::<Result<Vec<_>, String>>()?).trace_curvature(weight)
    }

    pub(crate) fn workspace(self) -> Result<RowWorkspace, String> {
        let (log_likelihood, rows) = self.to_second_order()?;
        Ok(RowWorkspace::new(
            Box::new(rows),
            Some(0),
            move || Ok(log_likelihood),
            move |directions| Ok(Box::new(self.lists(3..=directions + 2)?)),
        ))
    }
}

impl SurvivalMarginalSlopeFamily {
    /// The log-likelihood and the loss to second order, on the frames [`RigidRows`] serves.
    pub(crate) fn rigid_second_order(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Box<dyn PointDerivatives>), String> {
        in_slope_frame!(self, P, Frame, {
            let (log_likelihood, rows) =
                RigidRows::<P, Frame>::new(self, block_states).to_second_order()?;
            Ok((log_likelihood, Box::new(rows)))
        })
    }

    /// The loss for derivatives of the Hessian, from the rows' derivatives of the orders `orders`.
    pub(crate) fn rigid_loss(
        &self,
        block_states: &[ParameterBlockState],
        orders: RangeInclusive<usize>,
    ) -> Result<Box<dyn PointDerivatives>, String> {
        in_slope_frame!(self, P, Frame, {
            Ok(Box::new(RigidRows::<P, Frame>::new(self, block_states).lists(orders)?))
        })
    }
}
