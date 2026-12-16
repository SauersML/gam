//! Shared kernels and outer-evaluation infrastructure for the
//! marginal-slope family of GAMs (BMS, survival, latent survival).

use crate::cubic_cell_kernel::{self, DenestedPartitionCell, LocalSpanCubic};
use crate::custom_family::{CustomFamilyBlockPsiDerivative, ParameterBlockSpec};
use crate::outer_subsample::WeightedOuterRow;
use gam_math::jet_scalar::{JetScalar, OneSeed, Order2, TwoSeed};
use gam_math::nested_dual::JetField;
use ndarray::{Array1, Array2, Axis};
use std::ops::Range;
use std::sync::Arc;

/// Canonical inner-cache `beta_seed` validator passed to the generic
/// outer-engine (`optimize_spatial_length_scale_exact_joint_typed`).
///
/// The outer solver hands back the converged inner `beta` at each accepted
/// ρ-step so the next inner solve can warm-start from it. This guards that
/// cached vector for non-finite entries (which would poison the warm start)
/// and, when clean, stashes it into the caller's `pending` cell.
///
/// This is the single source of truth for the seed callback: every family
/// that wires up the exact-joint outer engine (survival location-scale,
/// bernoulli marginal-slope, survival marginal-slope) routes through here
/// instead of re-deriving the identical closure, which previously drifted in
/// error construction (`EstimationError::InvalidInput(...)` vs
/// `bail_invalid_estim!`).
pub(crate) fn make_beta_seed_validator(
    pending: &std::cell::RefCell<Option<Array1<f64>>>,
) -> impl FnMut(
    &Array1<f64>,
) -> Result<gam_solve::rho_optimizer::SeedOutcome, crate::model_types::EstimationError>
+ '_ {
    move |beta: &Array1<f64>| {
        bail_if_cached_beta_non_finite(beta)?;
        // Stage the seed for promotion at the next eval, where the freshly
        // built per-block widths are known. A width mismatch is reconciled
        // there (the eval's `from_cached_beta` logs and falls back to a cold
        // β for that step) — never an error that aborts the fit. Staging a
        // finite β always succeeds, so the contract reply is `Installed`.
        pending.replace(Some(beta.clone()));
        Ok(gam_solve::rho_optimizer::SeedOutcome::Installed)
    }
}

/// Canonical non-finite guard on a cached inner `beta`.
///
/// Single source of truth for the `"cached inner beta contains non-finite
/// entries"` check + error: the full seed closure
/// (`make_beta_seed_validator`) and the bare warm-start length-then-finite
/// guards in `custom_family` all route through this so the predicate and the
/// error construction (`EstimationError::InvalidInput`) never drift apart.
pub use gam_problem::bail_if_cached_beta_non_finite;

#[inline]
pub(crate) const fn eval_coeff4_at(coefficients: &[f64; 4], z: f64) -> f64 {
    ((coefficients[3] * z + coefficients[2]) * z + coefficients[1]) * z + coefficients[0]
}

#[inline]
pub(crate) fn add_scaled_coeff4(target: &mut [f64; 4], source: &[f64; 4], scale: f64) {
    for j in 0..4 {
        target[j] += scale * source[j];
    }
}

#[inline]
fn coeff4_dot(left: &[f64; 4], right: &[f64; 4]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2] + left[3] * right[3]
}

#[inline]
pub(crate) const fn scale_coeff4(source: [f64; 4], scale: f64) -> [f64; 4] {
    [
        source[0] * scale,
        source[1] * scale,
        source[2] * scale,
        source[3] * scale,
    ]
}

pub fn probit_frailty_scale(gaussian_frailty_sd: Option<f64>) -> f64 {
    let sigma = gaussian_frailty_sd.unwrap_or(0.0);
    if sigma <= 0.0 {
        1.0
    } else {
        crate::survival::lognormal_kernel::ProbitFrailtyScaleJet::from_log_sigma(sigma.ln()).s
    }
}

/// One auxiliary-parameter channel's objective, full primary gradient, and
/// symmetric primary Hessian.
pub(crate) struct DirectionalPrimaryTerms {
    pub(crate) objective: f64,
    pub(crate) grad: Array1<f64>,
    pub(crate) hess: Array2<f64>,
}

fn order2_primary_terms<const K: usize>(channel: Order2<K>) -> DirectionalPrimaryTerms {
    let gradient = channel.g();
    let hessian = channel.h();
    DirectionalPrimaryTerms {
        objective: channel.value(),
        grad: Array1::from_vec(gradient.to_vec()),
        hess: Array2::from_shape_fn((K, K), |(row, column)| hessian[row][column]),
    }
}

/// Differentiate a generic order-two primary program once with respect to one
/// auxiliary scalar parameter.
///
/// The primary variables carry their ordinary value/gradient/Hessian seeds in
/// the [`OneSeed::base`] channel while `parameter` carries only the auxiliary
/// derivative in [`OneSeed::eps`]. The resulting epsilon `Order2` therefore is
/// the auxiliary derivative of the objective, its complete primary gradient,
/// and its complete primary Hessian. This replaces the old
/// `1 + K + K(K+1)/2` separate bitmask-jet evaluations with one evaluation of
/// the same row expression.
pub(crate) fn first_parameter_order2_terms<const K: usize, Eval>(
    primaries: [f64; K],
    parameter: f64,
    parameter_first: f64,
    eval: Eval,
) -> Result<DirectionalPrimaryTerms, String>
where
    Eval: FnOnce(&[OneSeed<K>; K], &OneSeed<K>) -> Result<OneSeed<K>, String>,
{
    let zero = <Order2<K> as JetScalar<K>>::constant(0.0);
    let variables = std::array::from_fn(|axis| OneSeed {
        base: <Order2<K> as JetScalar<K>>::variable(primaries[axis], axis),
        eps: zero,
    });
    let parameter_jet = OneSeed {
        base: <Order2<K> as JetScalar<K>>::constant(parameter),
        eps: <Order2<K> as JetScalar<K>>::constant(parameter_first),
    };
    eval(&variables, &parameter_jet).map(|output| order2_primary_terms(output.eps))
}

/// Differentiate a generic order-two primary program once to second order in
/// one auxiliary scalar parameter.
///
/// Both nilpotent directions represent the same external coordinate. Seeding
/// `eps_del` with the parameter's own second derivative supplies the complete
/// chain rule, and the output `eps_del` channel contains the second auxiliary
/// derivative of `(objective, primary gradient, primary Hessian)`.
pub(crate) fn second_parameter_order2_terms<const K: usize, Eval>(
    primaries: [f64; K],
    parameter: f64,
    parameter_first: f64,
    parameter_second: f64,
    eval: Eval,
) -> Result<DirectionalPrimaryTerms, String>
where
    Eval: FnOnce(&[TwoSeed<K>; K], &TwoSeed<K>) -> Result<TwoSeed<K>, String>,
{
    let zero = <Order2<K> as JetScalar<K>>::constant(0.0);
    let variables = std::array::from_fn(|axis| TwoSeed {
        base: <Order2<K> as JetScalar<K>>::variable(primaries[axis], axis),
        eps: zero,
        del: zero,
        eps_del: zero,
    });
    let parameter_jet = TwoSeed {
        base: <Order2<K> as JetScalar<K>>::constant(parameter),
        eps: <Order2<K> as JetScalar<K>>::constant(parameter_first),
        del: <Order2<K> as JetScalar<K>>::constant(parameter_first),
        eps_del: <Order2<K> as JetScalar<K>>::constant(parameter_second),
    };
    eval(&variables, &parameter_jet).map(|output| order2_primary_terms(output.eps_del))
}

/// Differentiate an order-two primary program once in an auxiliary parameter
/// and once along a primary-space direction, in one [`TwoSeed`] evaluation.
/// The mixed `eps_del` `Order2` supplies the directional derivative of the
/// auxiliary objective/gradient/Hessian without rebuilding the row program for
/// every unit primary axis.
pub(crate) fn first_parameter_directional_order2_terms<const K: usize, Eval>(
    primaries: [f64; K],
    direction: &[f64; K],
    parameter: f64,
    parameter_first: f64,
    eval: Eval,
) -> Result<DirectionalPrimaryTerms, String>
where
    Eval: FnOnce(&[TwoSeed<K>; K], &TwoSeed<K>) -> Result<TwoSeed<K>, String>,
{
    let zero = <Order2<K> as JetScalar<K>>::constant(0.0);
    let variables = std::array::from_fn(|axis| TwoSeed {
        base: <Order2<K> as JetScalar<K>>::variable(primaries[axis], axis),
        eps: zero,
        del: <Order2<K> as JetScalar<K>>::constant(direction[axis]),
        eps_del: zero,
    });
    let parameter_jet = TwoSeed {
        base: <Order2<K> as JetScalar<K>>::constant(parameter),
        eps: <Order2<K> as JetScalar<K>>::constant(parameter_first),
        del: zero,
        eps_del: zero,
    };
    eval(&variables, &parameter_jet).map(|output| order2_primary_terms(output.eps_del))
}

fn zero_local_span_cubic() -> LocalSpanCubic {
    LocalSpanCubic {
        left: 0.0,
        right: 1.0,
        c0: 0.0,
        c1: 0.0,
        c2: 0.0,
        c3: 0.0,
    }
}

pub(crate) fn build_denested_partition_cells(
    a: f64,
    b: f64,
    score_warp: Option<&crate::bms::DeviationRuntime>,
    beta_h: Option<&Array1<f64>>,
    link_dev: Option<&crate::bms::DeviationRuntime>,
    beta_w: Option<&Array1<f64>>,
    scale: f64,
) -> Result<Vec<DenestedPartitionCell>, String> {
    let score_breaks = score_warp
        .map(|runtime| runtime.breakpoints().to_vec())
        .unwrap_or_default();
    let link_breaks = link_dev
        .map(|runtime| runtime.breakpoints().to_vec())
        .unwrap_or_default();

    let mut cells = cubic_cell_kernel::build_denested_partition_cells_with_tails(
        a,
        b,
        &score_breaks,
        &link_breaks,
        |z| {
            if let (Some(runtime), Some(beta)) = (score_warp, beta_h) {
                runtime.local_cubic_at(beta.view(), z)
            } else {
                Ok(zero_local_span_cubic())
            }
        },
        |u| {
            if let (Some(runtime), Some(beta)) = (link_dev, beta_w) {
                runtime.local_cubic_at(beta.view(), u)
            } else {
                Ok(zero_local_span_cubic())
            }
        },
    )?;
    if scale != 1.0 {
        for partition_cell in &mut cells {
            partition_cell.cell.c0 *= scale;
            partition_cell.cell.c1 *= scale;
            partition_cell.cell.c2 *= scale;
            partition_cell.cell.c3 *= scale;
        }
    }
    Ok(cells)
}

pub(crate) struct ObservedDenestedCellPartials {
    pub(crate) coeff: [f64; 4],
    pub(crate) dc_da: [f64; 4],
    pub(crate) dc_db: [f64; 4],
    pub(crate) dc_daa: [f64; 4],
    pub(crate) dc_dab: [f64; 4],
    pub(crate) dc_dbb: [f64; 4],
    pub(crate) dc_daaa: [f64; 4],
    pub(crate) dc_daab: [f64; 4],
    pub(crate) dc_dabb: [f64; 4],
    pub(crate) dc_dbbb: [f64; 4],
}

impl ObservedDenestedCellPartials {
    /// The index's coefficient cubic on a score span and a link span, with its
    /// partials in `(a, b)`.
    pub(crate) fn on_spans(
        score_span: LocalSpanCubic,
        link_span: LocalSpanCubic,
        a: f64,
        b: f64,
        scale: f64,
    ) -> Self {
        let scaled = |cubic| scale_coeff4(cubic, scale);
        let (dc_da, dc_db) =
            cubic_cell_kernel::denested_cell_coefficient_partials(score_span, link_span, a, b);
        let (dc_daa, dc_dab, dc_dbb) =
            cubic_cell_kernel::denested_cell_second_partials(score_span, link_span, a, b);
        let (dc_daaa, dc_daab, dc_dabb, dc_dbbb) =
            cubic_cell_kernel::denested_cell_third_partials(link_span);
        Self {
            coeff: scaled(cubic_cell_kernel::denested_cell_coefficients(score_span, link_span, a, b)),
            dc_da: scaled(dc_da),
            dc_db: scaled(dc_db),
            dc_daa: scaled(dc_daa),
            dc_dab: scaled(dc_dab),
            dc_dbb: scaled(dc_dbb),
            dc_daaa: scaled(dc_daaa),
            dc_daab: scaled(dc_daab),
            dc_dabb: scaled(dc_dabb),
            dc_dbbb: scaled(dc_dbbb),
        }
    }
}

pub(crate) fn observed_denested_cell_partials(
    z_obs: f64,
    a: f64,
    b: f64,
    score_warp: Option<&crate::bms::DeviationRuntime>,
    beta_h: Option<&Array1<f64>>,
    link_dev: Option<&crate::bms::DeviationRuntime>,
    beta_w: Option<&Array1<f64>>,
    scale: f64,
) -> Result<ObservedDenestedCellPartials, String> {
    let (score_span, link_span) =
        observed_denested_spans(z_obs, a, b, score_warp, beta_h, link_dev, beta_w)?;
    Ok(ObservedDenestedCellPartials::on_spans(score_span, link_span, a, b, scale))
}

/// The observed score-warp span at `z_obs` and link-deviation span at `a + b·z_obs`,
/// with the zero cubic standing in for an absent deviation.
fn observed_denested_spans(
    z_obs: f64,
    a: f64,
    b: f64,
    score_warp: Option<&crate::bms::DeviationRuntime>,
    beta_h: Option<&Array1<f64>>,
    link_dev: Option<&crate::bms::DeviationRuntime>,
    beta_w: Option<&Array1<f64>>,
) -> Result<(LocalSpanCubic, LocalSpanCubic), String> {
    let u_obs = a + b * z_obs;
    let score_span_obs = if let (Some(runtime), Some(beta_h)) = (score_warp, beta_h) {
        runtime.local_cubic_at(beta_h.view(), z_obs)?
    } else {
        zero_local_span_cubic()
    };
    let link_span_obs = if let (Some(runtime), Some(beta_w)) = (link_dev, beta_w) {
        runtime.local_cubic_at(beta_w.view(), u_obs)?
    } else {
        zero_local_span_cubic()
    };
    Ok((score_span_obs, link_span_obs))
}

/// `(coeff, dc_da, dc_daa)` of [`observed_denested_cell_partials`], the three channels a
/// calibration Newton step reads, from the same spans and kernels and so bit-identical
/// to those fields, without the slope and third partials that step discards.
pub(crate) fn observed_denested_calibration_newton_coefficients(
    z_obs: f64,
    a: f64,
    b: f64,
    score_warp: Option<&crate::bms::DeviationRuntime>,
    beta_h: Option<&Array1<f64>>,
    link_dev: Option<&crate::bms::DeviationRuntime>,
    beta_w: Option<&Array1<f64>>,
    scale: f64,
) -> Result<([f64; 4], [f64; 4], [f64; 4]), String> {
    let (score_span_obs, link_span_obs) =
        observed_denested_spans(z_obs, a, b, score_warp, beta_h, link_dev, beta_w)?;
    let coeff = scale_coeff4(
        cubic_cell_kernel::denested_cell_coefficients(score_span_obs, link_span_obs, a, b),
        scale,
    );
    let (dc_da_raw, _) =
        cubic_cell_kernel::denested_cell_coefficient_partials(score_span_obs, link_span_obs, a, b);
    let (dc_daa_raw, _, _) =
        cubic_cell_kernel::denested_cell_second_partials(score_span_obs, link_span_obs, a, b);
    Ok((
        coeff,
        scale_coeff4(dc_da_raw, scale),
        scale_coeff4(dc_daa_raw, scale),
    ))
}

pub(crate) fn add_two_surface_psi_outer(
    block_i: usize,
    psi_row_i: &Array1<f64>,
    block_j: usize,
    psi_row_j: &Array1<f64>,
    alpha: f64,
    marginal_block: usize,
    slope_block: usize,
    h_mm: &mut Array2<f64>,
    h_gg: &mut Array2<f64>,
    h_mg: &mut Array2<f64>,
) {
    if alpha == 0.0 {
        return;
    }
    let col_i = psi_row_i.view().insert_axis(Axis(1));
    let row_j = psi_row_j.view().insert_axis(Axis(0));

    if block_i == block_j {
        let col_j = psi_row_j.view().insert_axis(Axis(1));
        let row_i = psi_row_i.view().insert_axis(Axis(0));
        let target = match block_i {
            b if b == marginal_block => h_mm,
            b if b == slope_block => h_gg,
            _ => return,
        };
        ndarray::linalg::general_mat_mul(alpha, &col_i, &row_j, 1.0, target);
        ndarray::linalg::general_mat_mul(alpha, &col_j, &row_i, 1.0, target);
    } else {
        let (marginal_row, slope_row) = if block_i == marginal_block {
            (psi_row_i, psi_row_j)
        } else {
            (psi_row_j, psi_row_i)
        };
        let m_col = marginal_row.view().insert_axis(Axis(1));
        let g_row = slope_row.view().insert_axis(Axis(0));
        ndarray::linalg::general_mat_mul(alpha, &m_col, &g_row, 1.0, h_mg);
    }
}

pub(crate) fn add_optional_vector(left: &mut Option<Array1<f64>>, right: &Option<Array1<f64>>) {
    if let (Some(left), Some(right)) = (left.as_mut(), right.as_ref()) {
        *left += right;
    }
}

pub(crate) fn add_optional_matrix(left: &mut Option<Array2<f64>>, right: &Option<Array2<f64>>) {
    if let (Some(left), Some(right)) = (left.as_mut(), right.as_ref()) {
        *left += right;
    }
}

pub(crate) fn psi_derivative_location(
    derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
    psi_index: usize,
) -> Option<(usize, usize)> {
    let mut cursor = 0usize;
    for (block_idx, block) in derivative_blocks.iter().enumerate() {
        if psi_index < cursor + block.len() {
            return Some((block_idx, psi_index - cursor));
        }
        cursor += block.len();
    }
    None
}

/// Predicate used by every marginal-slope family's persistent-warm-start
/// fingerprint guard: the caller's parameter blocks must each have row count
/// matching the family's `n`, and the list must be non-empty.
#[inline]
pub(crate) fn parameter_block_specs_match_rows(
    specs: &[ParameterBlockSpec],
    expected_n: usize,
) -> bool {
    !specs.is_empty()
        && specs
            .iter()
            .all(|spec| spec.design.nrows() == expected_n && spec.offset.len() == expected_n)
}

#[derive(Clone, Copy)]
pub(crate) struct CoeffSupport {
    pub(crate) include_primary: bool,
    pub(crate) include_h: bool,
    pub(crate) include_w: bool,
}

impl CoeffSupport {
    #[inline]
    pub(crate) fn without_primary(self) -> Self {
        Self {
            include_primary: false,
            ..self
        }
    }
}

pub(crate) struct SparsePrimaryCoeffJetView<'a> {
    primary_index: usize,
    h_range: Option<Range<usize>>,
    w_range: Option<Range<usize>>,
    pub(crate) first: &'a [[f64; 4]],
    pub(crate) a_first: &'a [[f64; 4]],
    pub(crate) b_first: &'a [[f64; 4]],
    pub(crate) aa_first: &'a [[f64; 4]],
    pub(crate) ab_first: &'a [[f64; 4]],
    pub(crate) bb_first: &'a [[f64; 4]],
    pub(crate) aaa_first: &'a [[f64; 4]],
    pub(crate) aab_first: &'a [[f64; 4]],
    pub(crate) abb_first: &'a [[f64; 4]],
    pub(crate) bbb_first: &'a [[f64; 4]],
}

impl<'a> SparsePrimaryCoeffJetView<'a> {
    pub(crate) fn new(
        primary_index: usize,
        h_range: Option<&Range<usize>>,
        w_range: Option<&Range<usize>>,
        first: &'a [[f64; 4]],
        a_first: &'a [[f64; 4]],
        b_first: &'a [[f64; 4]],
        aa_first: &'a [[f64; 4]],
        ab_first: &'a [[f64; 4]],
        bb_first: &'a [[f64; 4]],
        aaa_first: &'a [[f64; 4]],
        aab_first: &'a [[f64; 4]],
        abb_first: &'a [[f64; 4]],
        bbb_first: &'a [[f64; 4]],
    ) -> Self {
        Self {
            primary_index,
            h_range: h_range.cloned(),
            w_range: w_range.cloned(),
            first,
            a_first,
            b_first,
            aa_first,
            ab_first,
            bb_first,
            aaa_first,
            aab_first,
            abb_first,
            bbb_first,
        }
    }

    #[inline]
    fn in_h_range(&self, idx: usize) -> bool {
        self.h_range
            .as_ref()
            .map(|range| range.contains(&idx))
            .unwrap_or(false)
    }

    #[inline]
    fn in_w_range(&self, idx: usize) -> bool {
        self.w_range
            .as_ref()
            .map(|range| range.contains(&idx))
            .unwrap_or(false)
    }

    #[inline]
    fn param_supported(&self, idx: usize, support: CoeffSupport) -> bool {
        (support.include_primary && idx == self.primary_index)
            || (support.include_h && self.in_h_range(idx))
            || (support.include_w && self.in_w_range(idx))
    }

    pub(crate) fn directional_family(
        &self,
        family: &[[f64; 4]],
        dir: &Array1<f64>,
        support: CoeffSupport,
    ) -> [f64; 4] {
        let mut out = [0.0; 4];
        if support.include_primary {
            add_scaled_coeff4(
                &mut out,
                &family[self.primary_index],
                dir[self.primary_index],
            );
        }
        if support.include_h
            && let Some(h_range) = self.h_range.as_ref()
        {
            for idx in h_range.clone() {
                add_scaled_coeff4(&mut out, &family[idx], dir[idx]);
            }
        }
        if support.include_w
            && let Some(w_range) = self.w_range.as_ref()
        {
            for idx in w_range.clone() {
                add_scaled_coeff4(&mut out, &family[idx], dir[idx]);
            }
        }
        out
    }

    pub(crate) fn add_directional_family_adjoint(
        &self,
        family: &[[f64; 4]],
        coeff_adjoint: &[f64; 4],
        support: CoeffSupport,
        direction_adjoint: &mut [f64],
    ) {
        assert!(direction_adjoint.len() > self.primary_index);
        if support.include_primary {
            direction_adjoint[self.primary_index] +=
                coeff4_dot(coeff_adjoint, &family[self.primary_index]);
        }
        if support.include_h
            && let Some(h_range) = self.h_range.as_ref()
        {
            for idx in h_range.clone() {
                direction_adjoint[idx] += coeff4_dot(coeff_adjoint, &family[idx]);
            }
        }
        if support.include_w
            && let Some(w_range) = self.w_range.as_ref()
        {
            for idx in w_range.clone() {
                direction_adjoint[idx] += coeff4_dot(coeff_adjoint, &family[idx]);
            }
        }
    }

    pub(crate) fn mixed_directional_from_b_family(
        &self,
        family: &[[f64; 4]],
        dir_u: &Array1<f64>,
        dir_v: &Array1<f64>,
        support: CoeffSupport,
    ) -> [f64; 4] {
        let mut out = [0.0; 4];
        let dir_u_primary = dir_u[self.primary_index];
        let dir_v_primary = dir_v[self.primary_index];
        if support.include_primary {
            add_scaled_coeff4(
                &mut out,
                &family[self.primary_index],
                dir_u_primary * dir_v_primary,
            );
        }
        if support.include_h
            && let Some(h_range) = self.h_range.as_ref()
        {
            for idx in h_range.clone() {
                add_scaled_coeff4(
                    &mut out,
                    &family[idx],
                    dir_u_primary * dir_v[idx] + dir_v_primary * dir_u[idx],
                );
            }
        }
        if support.include_w
            && let Some(w_range) = self.w_range.as_ref()
        {
            for idx in w_range.clone() {
                add_scaled_coeff4(
                    &mut out,
                    &family[idx],
                    dir_u_primary * dir_v[idx] + dir_v_primary * dir_u[idx],
                );
            }
        }
        out
    }

    pub(crate) fn param_directional_from_b_family(
        &self,
        family: &[[f64; 4]],
        param: usize,
        dir: &Array1<f64>,
        support: CoeffSupport,
    ) -> [f64; 4] {
        if param == self.primary_index {
            return self.directional_family(family, dir, support);
        }
        if self.param_supported(param, support.without_primary()) {
            let mut out = [0.0; 4];
            add_scaled_coeff4(&mut out, &family[param], dir[self.primary_index]);
            return out;
        }
        [0.0; 4]
    }

    pub(crate) fn add_param_directional_from_b_family_adjoint(
        &self,
        family: &[[f64; 4]],
        param: usize,
        coeff_adjoint: &[f64; 4],
        support: CoeffSupport,
        direction_adjoint: &mut [f64],
    ) {
        assert!(direction_adjoint.len() > self.primary_index);
        if param == self.primary_index {
            self.add_directional_family_adjoint(family, coeff_adjoint, support, direction_adjoint);
        } else if self.param_supported(param, support.without_primary()) {
            direction_adjoint[self.primary_index] += coeff4_dot(coeff_adjoint, &family[param]);
        }
    }

    pub(crate) fn param_mixed_from_bb_family(
        &self,
        family: &[[f64; 4]],
        param: usize,
        dir_u: &Array1<f64>,
        dir_v: &Array1<f64>,
        support: CoeffSupport,
    ) -> [f64; 4] {
        if param == self.primary_index {
            return self.mixed_directional_from_b_family(family, dir_u, dir_v, support);
        }
        if self.param_supported(param, support.without_primary()) {
            let mut out = [0.0; 4];
            add_scaled_coeff4(
                &mut out,
                &family[param],
                dir_u[self.primary_index] * dir_v[self.primary_index],
            );
            return out;
        }
        [0.0; 4]
    }

    pub(crate) fn pair_from_b_family(
        &self,
        family: &[[f64; 4]],
        u: usize,
        v: usize,
        support: CoeffSupport,
    ) -> [f64; 4] {
        if u == self.primary_index && v == self.primary_index {
            if support.include_primary {
                return family[self.primary_index];
            }
            return [0.0; 4];
        }
        if u == self.primary_index && self.param_supported(v, support.without_primary()) {
            return family[v];
        }
        if v == self.primary_index && self.param_supported(u, support.without_primary()) {
            return family[u];
        }
        [0.0; 4]
    }

    pub(crate) fn pair_directional_from_bb_family(
        &self,
        family: &[[f64; 4]],
        u: usize,
        v: usize,
        dir: &Array1<f64>,
        support: CoeffSupport,
    ) -> [f64; 4] {
        if u == self.primary_index && v == self.primary_index {
            return self.directional_family(family, dir, support);
        }
        if u == self.primary_index && self.param_supported(v, support.without_primary()) {
            let mut out = [0.0; 4];
            add_scaled_coeff4(&mut out, &family[v], dir[self.primary_index]);
            return out;
        }
        if v == self.primary_index && self.param_supported(u, support.without_primary()) {
            let mut out = [0.0; 4];
            add_scaled_coeff4(&mut out, &family[u], dir[self.primary_index]);
            return out;
        }
        [0.0; 4]
    }

    pub(crate) fn add_pair_directional_from_bb_family_adjoint(
        &self,
        family: &[[f64; 4]],
        u: usize,
        v: usize,
        coeff_adjoint: &[f64; 4],
        support: CoeffSupport,
        direction_adjoint: &mut [f64],
    ) {
        assert!(direction_adjoint.len() > self.primary_index);
        if u == self.primary_index && v == self.primary_index {
            self.add_directional_family_adjoint(family, coeff_adjoint, support, direction_adjoint);
        } else if u == self.primary_index && self.param_supported(v, support.without_primary()) {
            direction_adjoint[self.primary_index] += coeff4_dot(coeff_adjoint, &family[v]);
        } else if v == self.primary_index && self.param_supported(u, support.without_primary()) {
            direction_adjoint[self.primary_index] += coeff4_dot(coeff_adjoint, &family[u]);
        }
    }

    pub(crate) fn pair_mixed_from_bbb_family(
        &self,
        family: &[[f64; 4]],
        u: usize,
        v: usize,
        dir_u: &Array1<f64>,
        dir_v: &Array1<f64>,
        support: CoeffSupport,
    ) -> [f64; 4] {
        if u == self.primary_index && v == self.primary_index {
            return self.mixed_directional_from_b_family(family, dir_u, dir_v, support);
        }
        if u == self.primary_index && self.param_supported(v, support.without_primary()) {
            let mut out = [0.0; 4];
            add_scaled_coeff4(
                &mut out,
                &family[v],
                dir_u[self.primary_index] * dir_v[self.primary_index],
            );
            return out;
        }
        if v == self.primary_index && self.param_supported(u, support.without_primary()) {
            let mut out = [0.0; 4];
            add_scaled_coeff4(
                &mut out,
                &family[u],
                dir_u[self.primary_index] * dir_v[self.primary_index],
            );
            return out;
        }
        [0.0; 4]
    }
}

/// Row-index iteration choice for outer-only score/gradient passes.
#[derive(Debug, Clone)]
pub(crate) enum OuterRowIter {
    /// Full data: iterate `0..n`.
    All { n: usize },
    /// Subsample: iterate `subsample.mask`.
    Subset { mask: Arc<Vec<usize>> },
}

impl OuterRowIter {
    /// Materialize the row indices as a `Vec<usize>`. Useful for callers
    /// that want a `IntoParallelIterator<Item = usize>` source — `Vec<usize>`
    /// satisfies that trait via rayon's blanket impl.
    pub fn to_vec(&self) -> Vec<usize> {
        match self {
            OuterRowIter::All { n } => (0..*n).collect(),
            OuterRowIter::Subset { mask } => mask.as_ref().clone(),
        }
    }
}

/// Choose the row-iteration strategy for an outer-only pass. When
/// `opts.outer_score_subsample` is `Some`, returns the subsample mask;
/// otherwise returns the full range `0..n`.
///
/// Callers using this helper iterate over row indices and must additionally
/// consult [`outer_row_weights_by_index`] (or [`outer_weighted_rows`]) for
/// per-row HT weights — a single global rescale is biased under stratified
/// sampling and is no longer exposed.
pub(crate) fn outer_row_indices(
    opts: &crate::custom_family::BlockwiseFitOptions,
    n: usize,
) -> OuterRowIter {
    match opts.outer_score_subsample.as_ref() {
        Some(s) => OuterRowIter::Subset {
            mask: Arc::clone(&s.mask),
        },
        None => OuterRowIter::All { n },
    }
}

/// Per-row HT-weighted iteration: returns one `WeightedOuterRow` per
/// retained row when a subsample is active; otherwise returns
/// `(index, weight = 1.0, stratum = 0)` for every row in `0..n`.
pub(crate) fn outer_weighted_rows(
    opts: &crate::custom_family::BlockwiseFitOptions,
    n: usize,
) -> Vec<WeightedOuterRow> {
    match opts.outer_score_subsample.as_ref() {
        Some(s) => s.rows.as_ref().clone(),
        None => (0..n)
            .map(|index| WeightedOuterRow {
                index,
                weight: 1.0,
                stratum: 0,
            })
            .collect(),
    }
}

/// Dense-by-row HT weights of length `n`. Masked rows carry their HT
/// weight; unmasked rows default to 1.0 so that callers who index by row
/// regardless of subsampling still get a valid scalar (the consumer is
/// expected to iterate only over `outer_row_indices`).
pub(crate) fn outer_row_weights_by_index(
    opts: &crate::custom_family::BlockwiseFitOptions,
    n: usize,
) -> Vec<f64> {
    match opts.outer_score_subsample.as_ref() {
        Some(s) => {
            let mut weights = vec![1.0; n];
            for r in s.rows.iter() {
                if r.index < n {
                    weights[r.index] = r.weight;
                }
            }
            weights
        }
        None => vec![1.0; n],
    }
}

/// Shared monotonicity line-search safeguard for linear inequality constraints
/// `A·beta >= b` — the barrier-hook entry point both survival families use.
///
/// The GEOMETRY is not this function's to define. It is
/// [`gam_problem::LinearInequalityConstraints::max_contract_feasible_step`],
/// the single fraction-to-boundary rule denominated in the unit-normalized row
/// metric and at the `PRIMAL_FEASIBILITY_TOL` the solver certifies its own
/// iterates against. What lives here is the globalization policy layered on
/// top: a clipped step lands ON its blocking face, so the row can enter the
/// active-set solver's working face on the next cycle — see
/// `apply_feasible_step_boundary_backoff` for why no retreat is applied.
///
/// Before gam#2719 this function carried a rule of its own, and the two halves
/// of that rule disagreed: the ITERATE got a `1e-8` band (a slack of `-1e-9`
/// counted as "at the boundary", gam#797's fix) while the STEP got none, so
/// `slack == 0` with ANY negative drift produced `alpha = 0`. Measured on the
/// survival location-scale linkwiggle witness, 314 of 379 refusals were of
/// steps whose endpoint violated nothing at the declared tolerance, with drifts
/// as small as `-3.3e-18`.
///
/// A returned `alpha` of `0.0` is an ANSWER, not a failure: a row is active at
/// `beta` and `direction` points out of it by more than round-off. The caller
/// must restore feasibility by projecting onto that face — no smaller step can
/// help, because `slack / -drift` is invariant under `direction -> c·direction`
/// once its numerator is zero.
pub(crate) fn feasible_step_fraction(
    constraints: &gam_problem::LinearInequalityConstraints,
    beta: &Array1<f64>,
    direction: &Array1<f64>,
) -> Result<f64, gam_problem::ContractFeasibleStepError> {
    let limit = constraints.max_contract_feasible_step(beta.view(), direction.view())?;
    Ok(apply_feasible_step_boundary_backoff(&limit))
}

/// The clipped step lands ON the blocking face: a binding constraint returns
/// the exact ratio-test fraction `α = slack/−drift`, and a step that was not
/// clipped at all is taken whole.
///
/// # Why there is no retreat off the face (gam#2695, gam#2714)
///
/// These hooks feed an ACTIVE-SET solver. Its whole mechanism is that a row a
/// step runs into becomes part of the working face — the reduced-face Newton
/// then solves on that face, the projected KKT residual drops the component
/// the face absorbs, and the certificate can fire. A row only enters the face
/// when it is tight at the accepted point (`ACTIVE_SET_WORKING_FACE_TOL`), so
/// any rule that stops the iterate short of the face — the old `0.995·α`
/// (which kept `1/200` of the slack per clipped cycle and walked one warp
/// coefficient from `1e-3` to `1e-163` over 400 cycles), and the one-tolerance
/// retreat that replaced it (which parked the iterate at scaled slack exactly
/// `1e-8`, a hundred times outside the face tolerance) — leaves the row
/// permanently inactive. Measured on the survival location-scale 1569 witness:
/// the QP listed time-block row 10 as active on every cycle, the accepted face
/// never contained it, the ambient trust step drove into it at scaled drift
/// `−0.08` against slack `1e-8`, and the accepted steps were `9.9e-7`, `1e-22`
/// for sixty cycles.
///
/// Round-off cannot make the face unsafe. The contract every gate certifies
/// against is `slack ≥ −PRIMAL_FEASIBILITY_TOL`, and a point that the exact
/// ratio test lands on the face sits within a few ulps of it, eight orders
/// inside that band. Nor is the face singular for these objectives: the row
/// programs that evaluate a logarithm at a bounded quantity carry their own
/// guard — `log g` below the event-Jacobian floor is a continued logarithm,
/// finite and differentiable at the guard — so the interior-point rationale
/// for stopping strictly short does not apply, and the face must be reachable.
///
/// A direction that points INTO a row the iterate already sits on gets
/// `α = 0` (the zero-numerator ratio), which the caller answers with a
/// projection onto the cone — the blocking-row exchange — not with a shorter
/// step, because `0/−drift` is invariant under shrinking the direction.
fn apply_feasible_step_boundary_backoff(limit: &gam_problem::ContractFeasibleStep) -> f64 {
    if limit.fraction >= 1.0 {
        return 1.0;
    }
    limit.fraction.clamp(0.0, 1.0)
}

/// Family-specific ψ-calculus hooks for the shared exact-Newton joint-ψ
/// workspace.
///
/// The two marginal-slope families (Bernoulli marginal-slope and survival
/// marginal-slope) build an `ExactNewtonJointPsiWorkspace` whose four methods
/// share a single skeleton: a σ-auxiliary (log-σ frailty) dispatch branch on
/// top of a family-specific non-σ row pass. The skeleton lives once in
/// `MarginalSlopeExactNewtonPsiWorkspace`; each family supplies only the
/// resolved per-call operations here, holding its own block states, specs,
/// derivative blocks, cache and outer-subsample options internally.
///
/// Implementors own all workspace state, so every hook takes only the ψ index /
/// pair / direction. The two genuine per-family policy differences in the
/// second-order σ-aux branch are encoded as
/// [`both_sigma_aux_second_order`](Self::both_sigma_aux_second_order) (which
/// pure-σ pairs are admissible) and
/// [`mixed_sigma_aux_second_order`](Self::mixed_sigma_aux_second_order) (how a
/// mixed σ / non-σ pair is handled) rather than being harmonized away.
pub trait MarginalSlopePsiFamily: Send + Sync {
    /// True when ψ index `psi_index` addresses the log-σ frailty auxiliary
    /// parameter rather than a spatial / spline derivative axis.
    fn is_sigma_aux(&self, psi_index: usize) -> bool;

    /// First-order joint-ψ terms for the σ-auxiliary parameter.
    fn sigma_first_order_terms(
        &self,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String>;

    /// First-order joint-ψ terms for a non-σ derivative axis `psi_index`.
    fn psi_first_order_terms(
        &self,
        psi_index: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String>;

    /// Batched first-order joint-ψ terms over all derivative axes (used by the
    /// outer score sweep). Returns `Ok(None)` when the batched fast path is
    /// unavailable for the current configuration so the caller falls back to
    /// per-axis evaluation.
    fn psi_first_order_terms_all(
        &self,
    ) -> Result<Option<Vec<gam_problem::ExactNewtonJointPsiTerms>>, String>;

    /// Whether the σ-aux second-order branch should treat `(psi_i, psi_j)` as a
    /// pure-σ pair (dispatching to [`sigma_second_order_terms`](Self::sigma_second_order_terms)).
    /// Any σ-touching pair that is not pure-σ routes through
    /// [`mixed_sigma_aux_second_order`](Self::mixed_sigma_aux_second_order).
    fn both_sigma_aux_second_order(&self, psi_i: usize, psi_j: usize) -> bool;

    /// Second-order joint-ψ terms for a pure σ / σ pair.
    fn sigma_second_order_terms(
        &self,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String>;

    /// Per-family policy for a mixed σ / non-σ second-order pair: one family
    /// rejects it (no cross auxiliary terms available), the other returns
    /// `Ok(None)`.
    fn mixed_sigma_aux_second_order(
        &self,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String>;

    /// Second-order joint-ψ terms for a non-σ derivative-axis pair.
    fn psi_second_order_terms(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String>;

    /// Direction-contracted second-order ψ terms over the non-σ derivative
    /// axes (#740). `alpha_psi` is the full ψ-block weight vector; the
    /// contraction is against the combined non-σ direction
    /// `ψ(α) = Σ_j alpha_psi[j] · ψ_j`, streaming the family's rows ONCE so the
    /// profiled θ-HVP operator applies one combined-direction n-pass per matvec
    /// instead of `K²` per-pair [`Self::psi_second_order_terms`] passes.
    ///
    /// Default `None` keeps the family on the exact per-pair path. The generic
    /// workspace only calls this when no σ-auxiliary axis carries weight (a σ
    /// term routes the whole direction back to the per-pair fallback), so an
    /// override only handles the pure non-σ derivative axes — the same domain
    /// as [`Self::psi_second_order_terms`].
    fn psi_second_order_terms_contracted(
        &self,
        _: &[f64],
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderContracted>, String> {
        // Default implementation ignores this parameter.
        Ok(None)
    }

    fn hessian_directional_derivatives_all_beta_axes(
        &self,
        psi_index: usize,
        total: usize,
    ) -> Result<Option<Vec<gam_problem::DriftDerivResult>>, String>;

    /// The family's [`gam_problem::ExactNewtonJointPsiAxisContractions`] over the non-σ
    /// derivative axes. Default `None` keeps the family on the materializing route. The
    /// generic workspace calls it only when no axis is σ-auxiliary.
    fn psi_all_beta_axes_contractions(
        &self,
    ) -> Option<&dyn gam_problem::ExactNewtonJointPsiAxisContractions> {
        None
    }

    /// Hessian directional derivative for the σ-auxiliary parameter, returned
    /// as a dense matrix (the generic wraps it into
    /// [`DriftDerivResult::Dense`](gam_problem::DriftDerivResult::Dense)).
    fn sigma_hessian_directional_derivative(
        &self,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String>;

    /// Hessian directional derivative for a non-σ derivative axis, returned as
    /// a hyper-operator (the generic wraps it into
    /// [`DriftDerivResult::Operator`](gam_problem::DriftDerivResult::Operator)).
    fn psi_hessian_directional_derivative(
        &self,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Arc<dyn gam_problem::HyperOperator>>, String>;

    fn hessian_second_directional_derivative_all_beta_axes(
        &self,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        Err(format!("marginal-slope exact third information derivatives are unavailable for psi axis {psi_index} and coefficient direction of length {}", d_beta_flat.len()))
    }

    fn second_order_hessian_directional_derivative_all_beta_axes(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        Err(format!("marginal-slope exact third information derivatives are unavailable for psi pair ({psi_i}, {psi_j})"))
    }
}

/// Generic exact-Newton joint-ψ workspace shared by the marginal-slope
/// families. Owns the σ-auxiliary dispatch skeleton and delegates every
/// family-specific operation to its [`MarginalSlopePsiFamily`] impl.
pub(crate) struct MarginalSlopeExactNewtonPsiWorkspace<F: MarginalSlopePsiFamily> {
    family: F,
}

impl<F: MarginalSlopePsiFamily> MarginalSlopeExactNewtonPsiWorkspace<F> {
    pub fn new(family: F) -> Self {
        Self { family }
    }
}

impl<F: MarginalSlopePsiFamily> gam_problem::ExactNewtonJointPsiAxisContractions
    for MarginalSlopeExactNewtonPsiWorkspace<F>
{
    fn hessian_all_beta_axes_contractions(
        &self,
        kernels: &dyn Fn() -> Vec<Array2<f64>>,
        mixed_weights: &[Array2<f64>],
    ) -> Result<Option<Vec<(Array2<f64>, Array1<f64>)>>, String> {
        // A σ-auxiliary axis has no directional row kernel in the family's pass.
        if (0..mixed_weights.len()).any(|psi_index| self.family.is_sigma_aux(psi_index)) {
            return Ok(None);
        }
        self.family
            .psi_all_beta_axes_contractions()
            .map_or(Ok(None), |contractor| {
                contractor.hessian_all_beta_axes_contractions(kernels, mixed_weights)
            })
    }
}

impl<F: MarginalSlopePsiFamily> gam_problem::ExactNewtonJointPsiWorkspace
    for MarginalSlopeExactNewtonPsiWorkspace<F>
{
    fn first_order_terms(
        &self,
        psi_index: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        if self.family.is_sigma_aux(psi_index) {
            return self.family.sigma_first_order_terms();
        }
        self.family.psi_first_order_terms(psi_index)
    }

    fn first_order_terms_all(
        &self,
    ) -> Result<Option<Vec<gam_problem::ExactNewtonJointPsiTerms>>, String> {
        self.family.psi_first_order_terms_all()
    }

    fn second_order_terms(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String> {
        if self.family.is_sigma_aux(psi_i) || self.family.is_sigma_aux(psi_j) {
            if self.family.both_sigma_aux_second_order(psi_i, psi_j) {
                return self.family.sigma_second_order_terms();
            }
            return self.family.mixed_sigma_aux_second_order();
        }
        self.family.psi_second_order_terms(psi_i, psi_j)
    }

    fn second_order_terms_contracted(
        &self,
        alpha_psi: &[f64],
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderContracted>, String> {
        // The σ-auxiliary axes do not participate in the family's combined
        // non-σ row stream (their second-order terms come from a separate
        // σ/σ and mixed-σ path with no directional row kernel). If any
        // σ-aux axis carries weight in this applied direction, decline the
        // contracted fast path entirely so the caller keeps the exact
        // per-pair assembly — the contracted hook is a representation/cost
        // choice, never an approximation, so falling back is the correct
        // behaviour rather than dropping the σ contribution.
        for (j, &weight) in alpha_psi.iter().enumerate() {
            if weight != 0.0 && self.family.is_sigma_aux(j) {
                return Ok(None);
            }
        }
        self.family.psi_second_order_terms_contracted(alpha_psi)
    }

    fn hessian_directional_derivatives_all_beta_axes(
        &self,
        psi_index: usize,
        total: usize,
    ) -> Result<Option<Vec<gam_problem::DriftDerivResult>>, String> {
        self.family
            .hessian_directional_derivatives_all_beta_axes(psi_index, total)
    }

    fn all_beta_axes_contractions(
        &self,
    ) -> Option<&dyn gam_problem::ExactNewtonJointPsiAxisContractions> {
        self.family
            .psi_all_beta_axes_contractions()
            .map(|_| self as &dyn gam_problem::ExactNewtonJointPsiAxisContractions)
    }

    fn hessian_directional_derivative(
        &self,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<gam_problem::DriftDerivResult>, String> {
        if self.family.is_sigma_aux(psi_index) {
            return self
                .family
                .sigma_hessian_directional_derivative(d_beta_flat)
                .map(|result| result.map(gam_problem::DriftDerivResult::Dense));
        }
        self.family
            .psi_hessian_directional_derivative(psi_index, d_beta_flat)
            .map(|result| result.map(gam_problem::DriftDerivResult::Operator))
    }

    fn hessian_second_directional_derivative_all_beta_axes(
        &self,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        self.family
            .hessian_second_directional_derivative_all_beta_axes(psi_index, d_beta_flat)
    }

    fn second_order_hessian_directional_derivative_all_beta_axes(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        self.family
            .second_order_hessian_directional_derivative_all_beta_axes(psi_i, psi_j)
    }
}

/// Process-stable worker-count estimate used for **chunk-boundary sizing only**.
///
/// Reproducibility contract (#1045): the boundaries of the row-reduction chunks
/// — and therefore the floating-point association of the per-chunk sums that
/// feed the marginal-slope REML optimum — must NOT depend on the size of the
/// rayon worker pool that happens to be executing the fit. Sizing chunks to the
/// live `rayon::current_num_threads()` broke that contract: installing a
/// narrower worker pool (exactly the #1045 perf lever — shrink the pool so the
/// per-fit `crossbeam_epoch` bookkeeping stops dominating small-`n` loops)
/// regrouped the per-chunk row sums and, through the iterative REML optimizer
/// near a flat optimum, steered the fit to a different `(ρ, λ)`. That is a
/// reproducibility defect, not a perf win.
///
/// This returns the machine parallelism captured once for the process — a fixed
/// deployment property, independent of how many workers a scoped
/// `ThreadPool::install` exposes — so shrinking (or widening) the executing
/// pool leaves the chunk boundaries, the reduction tree, and hence the fit
/// unchanged. rayon still fans the fixed chunks across whatever workers are
/// present, so parallelism is fully preserved. In production, where gam owns a
/// single global pool sized to the machine, this equals the previous
/// `current_num_threads()` value, so the fit's numerics are preserved.
pub(crate) fn reproducible_chunk_parallelism() -> usize {
    use std::sync::OnceLock;
    static CACHED: OnceLock<usize> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1)
    })
}

/// Deterministic-order parallel reduction over a row-index slice.
///
/// Splits `rows` into contiguous chunks sized to saturate the rayon pool
/// (several chunks per worker, floored so small `n` stays coarse), processes
/// each chunk sequentially in parallel via `process_row`, and combines the
/// per-chunk accumulators in chunk-index order via `combine` on the calling
/// thread. The chunk count is a pure function of `(rows.len(),
/// reproducible_chunk_parallelism())` — the latter a process constant, NOT the
/// live scoped-pool worker count — so the reduction tree is fixed across calls
/// and across pool sizes regardless of rayon's work-stealing decisions.
///
/// `try_fold/try_reduce` over `rows.into_par_iter()` does **not** have
/// this property: rayon's adaptive splitter sets chunk boundaries based
/// on `current_num_threads()` and runtime work-stealing, so two calls
/// with identical inputs can return ULP-different floating-point sums
/// when the rayon pool has different concurrent activity. Tests that
/// compare two reductions and rely on bit-for-bit equality flake under
/// load with that pattern. This primitive is the per-family deterministic
/// row-reduction that the bernoulli / survival sigma-ψ paths funnel
/// through; their per-row contributions are the dominant non-deterministic
/// source in the marginal-slope outer-loop score / Hessian sums.
pub(crate) fn chunked_row_reduction<Item, Acc, Init, Process, Combine>(
    rows: &[Item],
    init: Init,
    process_row: Process,
    combine: Combine,
) -> Result<Acc, String>
where
    Item: Sync + Copy,
    Acc: Send,
    Init: Fn() -> Acc + Sync,
    Process: Fn(Item, &mut Acc) -> Result<(), String> + Sync,
    Combine: FnMut(&mut Acc, Acc),
{
    use rayon::iter::{IntoParallelIterator, ParallelIterator};
    let n = rows.len();
    if n == 0 {
        return Ok(combine_in_order(&init, Vec::new(), combine));
    }
    // The chunk count is sized so the heavy reduction phases actually saturate
    // the rayon pool: a fixed `32` left half of a 64-core box idle whenever the
    // pool had more than 32 workers, capping utilization at ~50% on the biobank
    // coord-corrections / row-stream phases. Targeting several chunks per worker
    // keeps load balanced across an uneven row-cost tail (work-stealing still
    // moves whole chunks, never partial sums) without flooding the sequential
    // `combine` with tiny partials. The count is a pure function of
    // `(rows.len(), reproducible_chunk_parallelism())`; the latter is the
    // process-stable machine parallelism (NOT the live scoped-pool worker
    // count), so chunk boundaries are invariant to the executing pool size and
    // the ordered `Vec` collect + sequential `combine` keep the reduction
    // bit-for-bit deterministic regardless of pool size or work-stealing.
    const CHUNKS_PER_WORKER: usize = 4;
    const MIN_CHUNK_COUNT: usize = 32;
    const MIN_ROWS_PER_CHUNK: usize = 64;
    let workers = reproducible_chunk_parallelism();
    let target_chunk_count = workers
        .saturating_mul(CHUNKS_PER_WORKER)
        .max(MIN_CHUNK_COUNT);
    // Never carve chunks below `MIN_ROWS_PER_CHUNK` rows: for small `n` the
    // scheduler/partial-accumulator overhead would dominate the row arithmetic.
    let chunk_count = target_chunk_count
        .min(n.div_ceil(MIN_ROWS_PER_CHUNK))
        .max(1);
    let chunk_size = n.div_ceil(chunk_count).max(1);
    let n_chunks = n.div_ceil(chunk_size);
    // `(0..n_chunks).into_par_iter()` is `IndexedParallelIterator`, so the
    // `.collect::<Vec<_>>()` below preserves chunk-index order regardless
    // of work-stealing. That ordered `Vec` is what makes the sequential
    // `combine` deterministic.
    let chunk_states: Vec<Acc> = (0..n_chunks)
        .into_par_iter()
        .map(|chunk_idx| -> Result<Acc, String> {
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(n);
            reduce_row_chunk(&rows[start..end], &init, &process_row)
        })
        .collect::<Result<Vec<Acc>, String>>()?;
    Ok(combine_in_order(&init, chunk_states, combine))
}

/// One chunk of [`chunked_row_reduction`]: a fresh accumulator folded over the
/// chunk's rows, in order.
///
/// Out of line on purpose (gam#2967). The chunk is mapped inside Rayon's split
/// frame, and a split frame stays live across every join below it, so a worker
/// that steals while it waits stacks one split frame per nesting level. With the
/// row program inlined into the map closure, its by-value locals (the survival
/// marginal-slope fifth- and sixth-order row tensors among them) became part of
/// every split frame: 77,824 to 98,304 bytes each in gnomon's release build,
/// which overflowed 2 MiB default workers. Here they sit in this leaf frame, which
/// is live at most once per stack whatever the inliner does, and the split frame
/// holds the chunk bounds and three references.
#[inline(never)]
fn reduce_row_chunk<Item, Acc, Init, Process>(
    rows: &[Item],
    init: &Init,
    process_row: &Process,
) -> Result<Acc, String>
where
    Item: Copy,
    Init: Fn() -> Acc,
    Process: Fn(Item, &mut Acc) -> Result<(), String>,
{
    let mut acc = init();
    for &item in rows {
        process_row(item, &mut acc)?;
    }
    Ok(acc)
}

/// The chunk accumulators of [`chunked_row_reduction`] merged in chunk-index
/// order into a fresh one. Out of line for the reason [`reduce_row_chunk`] gives:
/// the reduction's own frame is live across the collect's joins, and a caller that
/// runs inside a Rayon job is stacked once per nesting level.
#[inline(never)]
fn combine_in_order<Acc, Init, Combine>(init: &Init, chunks: Vec<Acc>, mut combine: Combine) -> Acc
where
    Init: Fn() -> Acc,
    Combine: FnMut(&mut Acc, Acc),
{
    let mut total = init();
    for chunk in chunks {
        combine(&mut total, chunk);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_box() -> gam_problem::LinearInequalityConstraints {
        gam_problem::LinearInequalityConstraints::new(
            ndarray::array![[1.0, 0.0], [0.0, 1.0]],
            ndarray::array![0.0, 0.0],
        )
        .expect("constraint construction")
    }

    #[test]
    fn feasible_step_fraction_refuses_a_non_finite_direction_2721() {
        let constraints = unit_box();
        let beta = ndarray::array![1.0, 1.0];
        // Positive control: a finite BINDING direction is evaluated and clipped,
        // so the refusal below is about finiteness and not about this fixture
        // failing to reach the rule at all.
        let bounded = feasible_step_fraction(&constraints, &beta, &ndarray::array![-2.0, 0.0])
            .expect("a finite direction must be evaluated");
        assert!(
            bounded > 0.0 && bounded < 1.0,
            "a binding finite direction should clip the step, got {bounded}"
        );
        // The defect (gam#2721): `drift < 0.0` is false for NaN, so the row
        // contributed nothing to the minimum and this returned Ok(1.0) -- a
        // non-finite step certified as fully feasible.
        let refusal = feasible_step_fraction(&constraints, &beta, &ndarray::array![f64::NAN, 0.0])
            .expect_err("a non-finite direction component must be refused");
        match refusal {
            gam_problem::ContractFeasibleStepError::NonFinite { row, .. } => {
                assert_eq!(row, 0, "the refusal must name the offending row");
            }
            other => panic!("the refusal must name the non-finite quantity, got: {other:?}"),
        }
    }

    /// gam#2719. The step rule and the point rule are the same rule: a step
    /// whose endpoint the constraint carrier calls feasible must not be
    /// refused. At `beta` exactly on a face, a drift far below the
    /// primal-feasibility contract leaves the whole step admissible.
    #[test]
    fn feasible_step_fraction_admits_a_sub_tolerance_drift_off_an_active_row() {
        let constraints = unit_box();
        let on_the_face = ndarray::array![0.0, 1.0];
        let admitted = feasible_step_fraction(
            &constraints,
            &on_the_face,
            &ndarray::array![-3.291_437e-18, 0.5],
        )
        .expect("an in-band drift keeps a feasible origin");
        assert_eq!(
            admitted, 1.0,
            "a drift ten orders below the contract must not limit the step"
        );
        // Positive control on the same fixture: a drift ABOVE the contract still
        // blocks, and blocks completely — the slack is exactly zero.
        let blocked =
            feasible_step_fraction(&constraints, &on_the_face, &ndarray::array![-1.0e-6, 0.5])
                .expect("an out-of-band drift is an answer, not an error");
        assert_eq!(blocked, 0.0);
    }

    /// The blocked answer is invariant under shrinking the direction, which is
    /// why answering it with a trust-radius shrink cannot converge: quartering
    /// the step quarters the drift and leaves `0 / -drift` at zero. This is the
    /// mechanism behind the witness fit's 24-attempts-per-cycle ladder.
    ///
    /// The ladder terminates for one reason only — the drift itself eventually
    /// falls inside the primal-feasibility contract, at which point the step is
    /// no longer a violation and is admitted whole. With `|drift| = 4^-k` that
    /// is the first `k` with `4^-k <= 1e-8`, i.e. `k = 14`. Pinning the exact
    /// crossing is what makes this a bounded relief and not a widened
    /// tolerance: rung 13 still blocks.
    #[test]
    fn a_zero_numerator_ratio_is_invariant_under_shrinking_the_step() {
        let constraints = unit_box();
        let on_the_face = ndarray::array![0.0, 1.0];
        let mut direction = ndarray::array![-1.0, 0.5];
        let mut first_admitting_rung = None;
        for attempt in 0..24 {
            let alpha = feasible_step_fraction(&constraints, &on_the_face, &direction)
                .expect("a feasible origin at every rung of the ladder");
            if alpha == 0.0 {
                assert!(
                    first_admitting_rung.is_none(),
                    "the answer must not oscillate: rung {attempt} blocks after rung {:?} admitted",
                    first_admitting_rung
                );
            } else {
                assert_eq!(alpha, 1.0, "rung {attempt} must admit the step whole");
                first_admitting_rung.get_or_insert(attempt);
            }
            direction.mapv_inplace(|value| value * 0.25);
        }
        assert_eq!(
            first_admitting_rung,
            Some(14),
            "the ladder must re-derive the same zero until the drift enters the \
             contract band, and cross exactly where 4^-k reaches 1e-8"
        );
    }

    /// gam#2695 — the property the multiplicative backoff denied: a coefficient
    /// walking to its own bound REACHES it, in a bounded number of clipped
    /// steps, so the row can become active.
    ///
    /// This is the regression test in its most direct form. Under `α ← 0.995·α`
    /// the surviving slack is `0.005·s` after every clipped step, so the
    /// sequence is `s·200^{-k}` and no `k` reaches the face — the witness fit
    /// spent 400 cycles walking one warp coefficient from `1e-3` to `1e-163`.
    /// The loop below reproduces exactly that walk and asserts it terminates.
    #[test]
    fn a_coefficient_walking_to_its_bound_reaches_it_in_bounded_steps_2695() {
        let constraints = unit_box();
        let mut beta = ndarray::array![1.0e-3, 1.0];
        // A fixed direction driving coordinate 0 to its `>= 0` bound, exactly
        // the shape of the link-wiggle cone's binding coordinate.
        let direction = ndarray::array![-1.0e-2, 0.0];
        let mut clipped_steps = 0usize;
        let mut blocked = false;
        for _ in 0..64 {
            let alpha = feasible_step_fraction(&constraints, &beta, &direction)
                .expect("a feasible origin at every step");
            if alpha <= 0.0 {
                blocked = true;
                break;
            }
            beta = &beta + &(&direction * alpha);
            clipped_steps += 1;
            assert!(
                beta[0] >= -gam_problem::PRIMAL_FEASIBILITY_TOL,
                "a clipped step must never leave the contract band, got β₀ = {:.3e}",
                beta[0]
            );
        }
        assert!(
            blocked,
            "the walk must reach the face and report BlockedByActiveFace (α = 0);              after {clipped_steps} clipped steps β₀ is still {:.3e}",
            beta[0],
        );
        // The bound is not decoration. Under the old multiplicative rule this
        // needed 80 steps to fall from 1e-3 to 1e-8 and never blocked at all;
        // an absolute retreat gets there in one.
        assert_eq!(
            clipped_steps, 1,
            "a clipped step lands on the face, so the very next step is blocked; took \
             {clipped_steps} clipped steps"
        );
    }

    /// The other half of the same rule, and the half the backoff exists for: a
    /// step with room to spare is NOT left balanced on the face. It stops one
    /// primal-feasibility tolerance short of it — an absolute margin in the
    /// scaled-slack metric, so it does not depend on how far the step travelled.
    #[test]
    fn a_clipped_step_lands_on_the_face_2695() {
        let constraints = unit_box();
        let beta = ndarray::array![1.0, 1.0];
        for scale in [1.0_f64, 1.0e3] {
            let direction = ndarray::array![-2.0 * scale, 0.0];
            let alpha = feasible_step_fraction(&constraints, &beta, &direction)
                .expect("a binding direction is clipped, not refused");
            let landed = &beta + &(&direction * alpha);
            assert!(
                landed[0].abs() <= 1.0e-12,
                "the clipped endpoint must sit ON the face (row tight at the working-face \
                 tolerance) whatever the direction's length, got {:.3e} at scale {scale}",
                landed[0]
            );
            assert!(
                landed[0] >= -gam_problem::PRIMAL_FEASIBILITY_TOL,
                "and inside the contract band, got {:.3e}",
                landed[0]
            );
        }
    }
}

/// Horvitz-Thompson semantics of the stratified outer-score subsample and its
/// row helpers, beside the crate-private helpers they pin (moved from
/// tests/inference/misc/subsample_outer_integration.rs and
/// tests/regressions/families/family_suite.rs, #2899).
#[cfg(test)]
mod outer_row_tests {
    use super::*;
    use crate::outer_subsample::OuterScoreSubsample;

    #[test]
    fn outer_row_indices_and_weights_round_trip_to_full_n_when_no_subsample() {
        use crate::custom_family::BlockwiseFitOptions;
        let opts = BlockwiseFitOptions::default();
        let n = 100;
        // Full-data path: per-row HT weights are all 1.0 (no subsample).
        let weights = outer_row_weights_by_index(&opts, n);
        assert_eq!(weights.len(), n);
        for (i, w) in weights.iter().enumerate() {
            assert!(
                (w - 1.0).abs() < 1e-12,
                "row {i} weight should be 1.0 in full-data path, got {w}"
            );
        }
        let indices = outer_row_indices(&opts, n).to_vec();
        assert_eq!(indices.len(), n);
        let expected: Vec<usize> = (0..n).collect();
        assert_eq!(indices, expected);
    }

    // ---------------------------------------------------------------------------
    // Per-row Horvitz-Thompson semantics.
    //
    // `OuterScoreSubsample` carries per-row inverse-inclusion weights w_i =
    // N_h / k_h for the row's stratum. The stratified builder uses
    // ceil(k * N_h / n).max(1), so per-stratum sampling fractions are unequal:
    //   - the "max(1)" boost produces large w for a one-row sample of a rare
    //     stratum, exactly the design knob that lets rare classes contribute
    //     to the outer score
    //   - the "ceil" boost makes most strata sample slightly above the global
    //     rate, so per-row HT weights lie below n/m in the bulk and above n/m
    //     in the rare tail
    // A single global rescale by mean(w) under-weights rare strata and over-
    // weights common strata; that bias is exactly what the per-row weights
    // recover.
    // ---------------------------------------------------------------------------

    #[test]
    fn per_row_ht_weight_recovers_full_data_sum_under_constant_within_stratum() {
        // Construct a tiny dataset where every row in a given stratum has the
        // same per-row contribution `c_h`, so the full-data sum is exactly
        // sum_h N_h * c_h. The HT estimator should reproduce that exactly:
        //   sum_{i in mask} w_i * c_{h(i)} = sum_h k_h * (N_h/k_h) * c_h
        //                                  = sum_h N_h * c_h
        // The deliberately-unequal stratum sizes (1 row in stratum A, many
        // in stratum B) force the builder into the "max(1) for the rare
        // stratum, ceil for the bulk" regime, which is the exact case where
        // the legacy global-scale would give the wrong answer.
        use std::sync::Arc;
        let n_full = 100usize;
        // Stratum A: a single rare row at index 0; per-row contribution c_A = 7.0.
        // Stratum B: rows 1..n_full; per-row contribution c_B = 1.0.
        let c_at = |i: usize| -> f64 { if i == 0 { 7.0 } else { 1.0 } };
        let true_sum: f64 = (0..n_full).map(c_at).sum();
        assert!((true_sum - (7.0 + 99.0)).abs() < 1e-12);

        // Subsample: row 0 (the rare A row at k_A=1, N_A=1, w_A=1) plus rows
        // 1..3 from the bulk (k_B=2, N_B=99, w_B=49.5). The legacy global
        // weight_scale would be n/m = 100/3 ~ 33.33 and would *bias* both
        // contributions; the correct HT estimator multiplies row 0 by 1.0 and
        // rows 1..3 by N_B/k_B = 49.5.
        let weighted_rows = vec![
            WeightedOuterRow {
                index: 0,
                weight: 1.0,
                stratum: 0,
            },
            WeightedOuterRow {
                index: 1,
                weight: 49.5,
                stratum: 1,
            },
            WeightedOuterRow {
                index: 2,
                weight: 49.5,
                stratum: 1,
            },
        ];
        let s = OuterScoreSubsample::from_weighted_rows(weighted_rows, n_full, 0);

        // Per-row HT estimator (the new contract): sum w_i * c_i over masked rows.
        let ht_sum: f64 = s.rows.iter().map(|r| r.weight * c_at(r.index)).sum();
        // = 1*7 + 49.5*1 + 49.5*1 = 7 + 99 = 106 = true_sum
        assert!(
            (ht_sum - true_sum).abs() < 1e-9,
            "HT estimator must recover full-data sum: got {ht_sum}, want {true_sum}",
        );

        // The legacy global rescale (n_full / m = 33.33) would give a
        // demonstrably biased estimate.
        let m = s.mask.len() as f64;
        let masked_sum: f64 = s.mask.iter().map(|&i| c_at(i)).sum();
        let legacy_global = (n_full as f64 / m) * masked_sum;
        // legacy = 33.33 * (7 + 1 + 1) = 33.33 * 9 = 300, far from 106.
        assert!(
            (legacy_global - true_sum).abs() > 50.0,
            "legacy global rescale must be biased here; got {legacy_global} vs true {true_sum}",
        );

        // Routing through `outer_row_weights_by_index` gives the same row-
        // indexed weights an outer-loop hot path would consume.
        use crate::custom_family::BlockwiseFitOptions;
        let mut opts = BlockwiseFitOptions::default();
        opts.outer_score_subsample = Some(Arc::new(s));
        let weights = outer_row_weights_by_index(&opts, n_full);
        assert_eq!(weights.len(), n_full);
        assert!((weights[0] - 1.0).abs() < 1e-12);
        assert!((weights[1] - 49.5).abs() < 1e-12);
        assert!((weights[2] - 49.5).abs() < 1e-12);
        // Unmasked rows default to 1.0 (irrelevant for a subsample iter).
        assert!((weights[50] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn bug_marginal_slope_outer_weighted_rows_match_documented_row_weights() {
        let rows = vec![
            WeightedOuterRow {
                index: 1,
                weight: 2.5,
                stratum: 4,
            },
            WeightedOuterRow {
                index: 3,
                weight: 5.0,
                stratum: 7,
            },
        ];
        let mut opts = crate::custom_family::BlockwiseFitOptions::default();
        opts.outer_score_subsample = Some(OuterScoreSubsample::from_weighted_rows(rows, 5, 123).into());

        let weighted = outer_weighted_rows(&opts, 5);
        assert_eq!(
            weighted.len(),
            2,
            "outer_weighted_rows must return only retained rows when a subsample is active."
        );
        assert!(
            (weighted[0].weight - 2.5).abs() < 1e-12 && (weighted[1].weight - 5.0).abs() < 1e-12,
            "outer_weighted_rows must preserve per-row Horvitz-Thompson weights exactly."
        );

        let dense = outer_row_weights_by_index(&opts, 5);
        assert!(
            (dense[1] - 2.5).abs() < 1e-12 && (dense[3] - 5.0).abs() < 1e-12,
            "outer_row_weights_by_index must place retained-row weights at their original row indices."
        );
    }
}
