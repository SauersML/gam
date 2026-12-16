//! Shared kernels and outer-evaluation infrastructure for the
//! marginal-slope family of GAMs (BMS, survival, latent survival).
//!
//! # Outer-row subsampling
//!
//! At large scale (n ≥ tens of thousands) the outer rho-gradient is
//! a sum-over-rows trace whose per-row cost is dominated by the cubic
//! cell-moment kernel. The pieces here — `auto_outer_target_k`,
//! `auto_outer_score_subsample`, `maybe_install_auto_outer_subsample`,
//! and `build_outer_score_subsample` — implement a stratified
//! Horvitz–Thompson estimator that replaces the full row sum with an
//! unbiased sample, gated by
//! [`crate::custom_family::BlockwiseFitOptions::auto_outer_subsample`]
//! and enabled by default. The Bernoulli marginal-slope family installs it
//! from its outer gradient kernel; `crate::outer_subsample::exact_outer_options`
//! turns it off for an exact outer evaluation.
//!
//! `maybe_install_auto_outer_subsample` is that family's entry point: it
//! consults the per-family phase counter and the
//! per-family last-ρ mutex (used to detect distinct outer steps),
//! installs a stratified mask for the first `AUTO_OUTER_PHASE1_BUDGET`
//! outer evaluations, and reverts to full data afterward so the BFGS/ARC
//! convergence target `outer_tol` is reached on exact gradients
//! rather than chasing the stochastic noise floor.
//!
//! This subsampling is **complementary** to the trace-estimator tier
//! system documented at the top of `solver::reml::reml_outer_engine` (exact /
//! Hutchinson multi-target / Hutch++ single-target). They operate on
//! orthogonal axes — the trace estimators reduce work *within* the
//! Hessian structure for a fixed row set; subsampling reduces the row
//! set itself for the family-specific row-trace path.

use crate::cubic_cell_kernel::{self, DenestedPartitionCell, LocalSpanCubic};
use crate::custom_family::{CustomFamilyBlockPsiDerivative, ParameterBlockSpec};
use crate::outer_subsample::{OuterScoreSubsample, WeightedOuterRow};
use gam_linalg::utils::splitmix64;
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

// ---------------------------------------------------------------------------
// Outer-only stratified row subsample (Phase 1 scaffolding).
//
// The large-scale outer-loop score/gradient passes do O(n) work per outer
// evaluation, which dominates wall-clock once n grows past ~10^5. To keep
// outer-loop iterations tractable while leaving the inner PIRLS solve and the
// final covariance assembly untouched, outer-only hot loops can be redirected
// to iterate over a small stratified subsample with a constant rescaling
// factor, sampled once per fit and shared via `Arc`. The subsample is
// stratified by event/outcome × z-deciles (≤ 200 strata) so that the rescaled
// estimator inherits the same support coverage as the full-data estimator.
//
// This module defines only the types and helpers; Phase 2 wires them into
// per-row hot loops. Default state (`outer_score_subsample = None`) keeps the
// legacy full-data behavior bit-for-bit.

/// Noise floor on the automatic outer-score subsample size `K`.
///
/// At large scale (n ≥ tens of thousands) the marginal-slope outer
/// rho-gradient computes a sum-over-rows trace
/// `tr(F Fᵀ M_k) = Σ_i row_i(k)` whose per-row work is dominated by
/// the cell-moment kernel. Stratified Horvitz–Thompson subsampling
/// replaces the full sum with an unbiased estimator using `K` of `N`
/// rows; the trace cost drops from `O(N · cell_work)` to
/// `O(K · cell_work)`.
///
/// # Math
///
/// Estimator `T̂ = Σ_{i∈S} w_i · row_i` with HT weights
/// `w_i = N_h / K_h` (per-stratum) is unbiased: `E[T̂] = T`.
///
/// Variance under stratified SRS without replacement:
/// `Var(T̂) = Σ_h N_h² (1 − K_h/N_h) S_h² / K_h`
/// where `S_h²` is the within-stratum variance of per-row contributions.
/// With proportional allocation `K_h = K · N_h/N`, the standard deviation
/// of `T̂` relative to `T` is roughly
/// `σ(T̂)/T ≈ (1/√K) · √(1 − K/N) · cv_within`
/// where `cv_within` is the within-stratum coefficient of variation.
///
/// The noise target `K = max(AUTO_OUTER_MIN_K, round(n · AUTO_OUTER_TARGET_FRACTION))`
/// keeps the relative gradient-noise σ below ≈ 1 % across realistic
/// `n` ∈ [30 000, 300 000+], assuming `cv_within ≲ 1` (which holds for
/// marginal-slope contributions because the z-decile stratification absorbs
/// the dominant inhomogeneity). 10 000 gives `σ/T ≤ 1 %` for cv_within ≤ 1
/// whenever this noise target, not the work budget, sets `K`.
const AUTO_OUTER_MIN_K: usize = 10_000;

/// Target ratio `K / n` of the noise rule once `n ≫ AUTO_OUTER_MIN_K`.
const AUTO_OUTER_TARGET_FRACTION: f64 = 0.10;

/// Seed of the stratified mask. One fixed seed makes the mask deterministic at
/// a given `n`, so common random numbers hold across outer iterations.
const AUTO_OUTER_SUBSAMPLE_SEED: u64 = 0xA075_8A8B_1ED5_5B5C;

/// Half-billion outer-derivative work units per evaluation. The cap
/// `K_work = AUTO_OUTER_WORK_BUDGET / outer_work_per_k_unit` keeps one sampled
/// outer evaluation within this much work, whatever `K` the noise rule asks for.
pub(crate) const AUTO_OUTER_WORK_BUDGET: u64 = 500_000_000;

/// Absolute floor on `K` chosen by the auto schedule. Even when the work
/// budget would drive `K` to a handful of rows the stratified mask cannot
/// usefully shrink below `MIN_K_FLOOR` without collapsing entire deciles
/// of `z`-strata. Set so the resulting gradient noise (~3 %) is still
/// usable for BFGS Phase 1 progress when the family is very expensive.
pub(crate) const AUTO_OUTER_MIN_K_FLOOR: usize = 1_000;

/// Number of distinct outer steps a marginal-slope family evaluates on the
/// sampled measure (Phase 1) before it reverts to full data. Every family
/// shares one budget, and both the installer and the family's
/// `outer_derivative_pilot_schedule` read it, so the two cannot disagree.
pub(crate) const AUTO_OUTER_PHASE1_BUDGET: usize = 12;

/// Reason the auto schedule chose the reported `K`. Used by the
/// `[family auto-subsample]` log line so operators can tell whether the
/// noise model, the work budget, the `MIN_K_FLOOR`, or `n` itself
/// determined the subsample size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AutoOuterCapReason {
    Noise,
    Work,
    Floor,
    NFull,
}

impl AutoOuterCapReason {
    pub fn as_str(self) -> &'static str {
        match self {
            AutoOuterCapReason::Noise => "noise",
            AutoOuterCapReason::Work => "work",
            AutoOuterCapReason::Floor => "floor",
            AutoOuterCapReason::NFull => "n",
        }
    }
}

/// Outcome of [`auto_outer_target_k`]: the
/// chosen `K`, the underlying noise-only choice, the work-budget cap,
/// and which constraint won.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AutoOuterKChoice {
    pub k: usize,
    pub k_noise: usize,
    pub k_work: usize,
    pub cap_reason: AutoOuterCapReason,
}

/// The automatic outer-score subsample size for `n` rows, with the noise-only
/// `K`, the work-budget cap, and which constraint set the final value.
/// [`maybe_install_auto_outer_subsample`] reports the `cap_reason` in the
/// auto-subsample log line.
///
/// Only the per-K work cost is family-specific. `outer_work_per_k_unit` is
/// *not* a per-row quantity: it is `predicted_outer_gradient_work / K` at the
/// family's reference operating point, i.e. how many work units each
/// additional row in the K-subsample contributes summed over all n. The cap
/// `K_work = AUTO_OUTER_WORK_BUDGET / outer_work_per_k_unit` guarantees a
/// single outer evaluation never exceeds [`AUTO_OUTER_WORK_BUDGET`] work
/// units regardless of the noise-only target. A cost of 1 leaves no effective
/// work cap beyond `K ≤ n`.
///
/// Calibration recipe: from a profiled run,
///     outer_work_per_k_unit = predicted outer-gradient work / K.
/// The Bernoulli marginal-slope kernel costs about 50_000 units per K unit at
/// large scale, which with `AUTO_OUTER_WORK_BUDGET = 5×10⁸` caps K at 10_000.
///
/// Returns `None` when the combined noise, work and floor rule would keep
/// every row (the caller should not subsample).
pub(crate) fn auto_outer_target_k(n: usize, outer_work_per_k_unit: u64) -> Option<AutoOuterKChoice> {
    let k_noise_raw = ((n as f64) * AUTO_OUTER_TARGET_FRACTION).round() as usize;
    let k_noise = k_noise_raw.max(AUTO_OUTER_MIN_K);
    let work_per_k = outer_work_per_k_unit.max(1);
    let k_work_u64 = AUTO_OUTER_WORK_BUDGET / work_per_k;
    let k_work = usize::try_from(k_work_u64).unwrap_or(usize::MAX);
    // Combine noise + work + n + floor in a single comparison so we
    // can attribute the binding constraint exactly once.
    let mut k = k_noise.min(k_work);
    let mut cap_reason = if k_work < k_noise {
        AutoOuterCapReason::Work
    } else {
        AutoOuterCapReason::Noise
    };
    if k < AUTO_OUTER_MIN_K_FLOOR {
        k = AUTO_OUTER_MIN_K_FLOOR;
        cap_reason = AutoOuterCapReason::Floor;
    }
    if k > n {
        k = n;
        cap_reason = AutoOuterCapReason::NFull;
    }
    if k >= n {
        // Borderline: the auto schedule would cover the whole
        // dataset. Subsampling buys nothing.
        return None;
    }
    Some(AutoOuterKChoice {
        k,
        k_noise,
        k_work,
        cap_reason,
    })
}

/// Build a stratified outer-score subsample automatically from problem
/// characteristics. Returns `None` for problems too small to benefit
/// (the caller should fall back to the full-data path).
///
/// Stratification matches `build_outer_score_subsample`: 100 z-deciles
/// × the supplied secondary stratum (typically the {0, 1} response
/// indicator). When `stratum_secondary` is `None` the secondary
/// dimension collapses to a single bin. A secondary stratum whose length
/// differs from `z` is a caller error that `build_outer_score_subsample`
/// asserts against; it never silently reverts to the full row measure.
///
/// The returned mask carries proper Horvitz–Thompson weights so that
/// `Σ_{i ∈ mask} weight_i · row_i` is an unbiased estimate of the
/// full row sum. `outer_work_per_k_unit` is the family's per-K work cost
/// (see [`auto_outer_target_k`]).
pub(crate) fn auto_outer_score_subsample(
    z: &[f64],
    stratum_secondary: Option<&[u8]>,
    outer_work_per_k_unit: u64,
) -> Option<OuterScoreSubsample> {
    let n = z.len();
    let k = auto_outer_target_k(n, outer_work_per_k_unit)?.k;
    let secondary_storage;
    let secondary: &[u8] = if let Some(s) = stratum_secondary {
        s
    } else {
        secondary_storage = vec![0u8; n];
        &secondary_storage
    };
    Some(build_outer_score_subsample(
        z,
        secondary,
        k,
        AUTO_OUTER_SUBSAMPLE_SEED,
    ))
}

/// Two-phase auto-subsample guard shared across marginal-slope families.
///
/// Returns `Some(cloned_options)` carrying a freshly stratified
/// Horvitz-Thompson mask when `options.auto_outer_subsample` is enabled, the
/// caller has not already supplied a mask, and
/// the per-family phase counter is below `AUTO_OUTER_PHASE1_BUDGET`. Returns `None`
/// when the caller's options should be used unchanged (either subsample
/// is disabled / pre-installed, the budget is exhausted, or the problem
/// is too small for `auto_outer_score_subsample` to find a benefit).
///
/// The `phase_counter` and `last_rho` pair together implement
/// distinct-step detection: line searches re-call the family at the
/// same ρ during step-size retries, but the budget is meant to count
/// outer iterations, not function evaluations. The counter only ticks
/// when the incoming ρ differs from the last observed ρ in L2 by
/// > 1e-10 — well below any meaningful BFGS step on log-scale ρ, well
/// > above float-noise from cloning. The mutex around `last_rho` is the
/// > minimal coordination needed: `(counter, last_rho)` must update
/// > together so two threads cannot both decide "new ρ" and double-bump.
///
/// The transition at `phase_idx == AUTO_OUTER_PHASE1_BUDGET` is logged exactly
/// once via `log::debug!` with the supplied `family_label`. Each phase-1
/// install also logs the planned mask size and predicted gradient
/// noise. Callers running with auto-subsample disabled see no logging.
pub(crate) fn maybe_install_auto_outer_subsample(
    options: &crate::custom_family::BlockwiseFitOptions,
    z: &[f64],
    stratum_secondary: Option<&[u8]>,
    outer_rho_key: &[f64],
    phase_counter: &Arc<std::sync::atomic::AtomicUsize>,
    last_rho: &Arc<std::sync::Mutex<Option<Array1<f64>>>>,
    family_label: &'static str,
    outer_work_per_k_unit: u64,
) -> Option<crate::custom_family::BlockwiseFitOptions> {
    if options.outer_score_subsample.is_some() || !options.auto_outer_subsample {
        return None;
    }
    // Establish that this problem will actually use a row sample before
    // advancing the pilot counter.  The exact-polish lifecycle treats a zero
    // counter as proof that no approximate derivative measure ran; counting a
    // small-n no-op here would otherwise force a redundant second optimization.
    // Only the family's measured per-K work cost is family-specific. The noise
    // target, the floor and the no-benefit rule (`K ≥ n` keeps every row) are
    // shared constants, so no caller can switch the row measure or its
    // budgets at a row-count window (#2897).
    let choice = auto_outer_target_k(z.len(), outer_work_per_k_unit)?;
    let phase_idx = {
        let mut guard = last_rho
            .lock()
            .expect("auto_subsample_last_rho mutex poisoned");
        let new_step = match guard.as_ref() {
            None => true,
            Some(prev) if prev.len() != outer_rho_key.len() => true,
            Some(prev) => {
                let mut sq = 0.0_f64;
                for (a, b) in outer_rho_key.iter().zip(prev.iter()) {
                    let d = a - b;
                    sq += d * d;
                }
                // The phase-1 budget counts outer iterations, not evaluations: keys
                // that differ only inside the distance's own rounding band `γ·‖ρ‖`
                // are one outer step evaluated again.
                let norm = outer_rho_key.iter().map(|v| v * v).sum::<f64>().sqrt();
                sq.sqrt()
                    > gam_linalg::roundoff::accumulation_growth(3 * outer_rho_key.len() + 1)
                        * norm
            }
        };
        if new_step {
            *guard = Some(Array1::from(outer_rho_key.to_vec()));
            phase_counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        } else {
            let current = phase_counter.load(std::sync::atomic::Ordering::SeqCst);
            // The generic runner can promote an early-stopped pilot directly
            // to `AUTO_OUTER_PHASE1_BUDGET` while remaining at the same rho checkpoint.
            // Preserve that exact-phase marker; subtract one only while the
            // counter still denotes an ordinary repeated Phase-1 evaluation.
            if current >= AUTO_OUTER_PHASE1_BUDGET {
                current
            } else {
                current.saturating_sub(1)
            }
        }
    };
    if phase_idx >= AUTO_OUTER_PHASE1_BUDGET {
        // Mark the exact phase explicitly. A raw counter equal to the budget
        // can also mean "the last sampled evaluation just completed"; the
        // post-budget sentinel lets the generic runner distinguish that state
        // from a full-data evaluation that has already occurred.
        phase_counter.fetch_max(
            AUTO_OUTER_PHASE1_BUDGET.saturating_add(1),
            std::sync::atomic::Ordering::SeqCst,
        );
        if phase_idx == AUTO_OUTER_PHASE1_BUDGET {
            log::debug!(
                "[{family_label} auto-subsample] Phase 1 budget exhausted after {} evals; \
                 Phase 2 (full data) for remaining iterations",
                AUTO_OUTER_PHASE1_BUDGET
            );
        }
        return None;
    }
    let mask = auto_outer_score_subsample(z, stratum_secondary, outer_work_per_k_unit)?;
    let n_full = mask.n_full;
    let k = mask.len();
    log::debug!(
        "[{family_label} auto-subsample] phase=1 eval={}/{} n={} K={} fraction={:.3} expected_grad_noise={:.2}% work_per_k_unit={} k_noise={} k_work={} cap_reason={}",
        phase_idx + 1,
        AUTO_OUTER_PHASE1_BUDGET,
        n_full,
        k,
        k as f64 / n_full.max(1) as f64,
        100.0 * (1.0 / (k as f64).sqrt()) * (1.0 - k as f64 / n_full.max(1) as f64).sqrt(),
        outer_work_per_k_unit,
        choice.k_noise,
        choice.k_work,
        choice.cap_reason.as_str(),
    );
    let mut cloned = options.clone();
    cloned.outer_score_subsample = Some(Arc::new(mask));
    Some(cloned)
}

/// Build a deterministic stratified row subsample of size ≥ `k` from
/// `(z, stratum_secondary)`.
///
/// Stratification: 100 z-deciles × distinct values of `stratum_secondary`
/// (typically the {0,1} event/outcome indicator, giving ≤ 200 strata).
/// Each non-empty stratum contributes `ceil(k * stratum_size / n)` rows
/// drawn via a splitmix64-keyed Fisher-Yates partial shuffle so the result
/// is reproducible from `(seed, stratum_id)`.
///
/// The returned mask is sorted, deduplicated, and never empty when `n > 0`.
/// Per-row weights `w_i = N_h / k_h` (Horvitz-Thompson inverse-inclusion
/// weights for the stratum the row came from) are assigned to
/// `OuterScoreSubsample::rows`, and `weight_scale` is reported as the mean
/// of those weights for diagnostics only.
///
/// Panics if `z.len() != stratum_secondary.len()`.
pub(crate) fn build_outer_score_subsample(
    z: &[f64],
    stratum_secondary: &[u8],
    k: usize,
    seed: u64,
) -> OuterScoreSubsample {
    let n = z.len();
    assert_eq!(
        n,
        stratum_secondary.len(),
        "build_outer_score_subsample: z and stratum_secondary must have equal length",
    );

    if n == 0 {
        return OuterScoreSubsample::with_uniform_weight(Vec::new(), 0, seed, 1.0);
    }

    // If the requested subsample covers the full dataset (or more), short-
    // circuit to the full row set with weight 1.0 — this is a no-op
    // relative to the legacy full-data path.
    if k >= n {
        let mask: Vec<usize> = (0..n).collect();
        return OuterScoreSubsample::with_uniform_weight(mask, n, seed, 1.0);
    }

    // Q = 100 z-deciles. Sort indices by z and split into Q ~equal chunks.
    const Q: usize = 100;
    let mut z_order: Vec<usize> = (0..n).collect();
    z_order.sort_by(|&a, &b| z[a].partial_cmp(&z[b]).unwrap_or(std::cmp::Ordering::Equal));
    // decile[i] = bin index in 0..Q for row i
    let mut decile = vec![0u16; n];
    for (rank, &row) in z_order.iter().enumerate() {
        // Map rank in 0..n to bin in 0..Q. Using floor((rank * Q) / n)
        // keeps bin sizes within ±1 row of n/Q.
        let bin = (rank * Q) / n;
        let bin = bin.min(Q - 1);
        decile[row] = bin as u16;
    }

    // Distinct secondary values (the canonical use case is {0,1}, but the
    // general u8 alphabet is supported transparently).
    let mut distinct_secondary: Vec<u8> = stratum_secondary.to_vec();
    distinct_secondary.sort_unstable();
    distinct_secondary.dedup();
    // stratum index = secondary_rank * Q + decile, where secondary_rank is
    // the position of the row's secondary value in `distinct_secondary`.
    let mut secondary_rank = vec![0u16; 256];
    for (rank, &val) in distinct_secondary.iter().enumerate() {
        secondary_rank[val as usize] = rank as u16;
    }
    let n_strata = distinct_secondary.len() * Q;

    // Bucket rows by stratum.
    let mut strata: Vec<Vec<usize>> = vec![Vec::new(); n_strata];
    for i in 0..n {
        let s = secondary_rank[stratum_secondary[i] as usize] as usize * Q + decile[i] as usize;
        strata[s].push(i);
    }

    // For each non-empty stratum, draw ceil(k * stratum_size / n) rows and
    // tag each retained row with its HT weight w_h = N_h / k_h.
    let mut picked: Vec<WeightedOuterRow> = Vec::with_capacity(k + n_strata);
    for (stratum_id, rows) in strata.iter().enumerate() {
        if rows.is_empty() {
            continue;
        }
        let take = (k as u128 * rows.len() as u128).div_ceil(n as u128) as usize;
        let take = take.max(1).min(rows.len());
        // HT inverse-inclusion weight for this stratum: w_h = N_h / k_h.
        // Identical for every row drawn from `stratum_id`.
        let w_h = rows.len() as f64 / take as f64;
        let stratum_tag = stratum_id as u32;

        // Deterministic key from (seed, stratum_id).
        let mut state = seed ^ (stratum_id as u64).wrapping_mul(0x9E3779B97F4A7C15);
        // Mix once so even seed=0, stratum_id=0 produces a non-trivial state.
        splitmix64(&mut state);

        if take == rows.len() {
            for &index in rows.iter() {
                picked.push(WeightedOuterRow {
                    index,
                    weight: w_h,
                    stratum: stratum_tag,
                });
            }
        } else {
            // Fisher-Yates partial shuffle: produce `take` distinct rows.
            let mut buf: Vec<usize> = rows.clone();
            let m = buf.len();
            for i in 0..take {
                let r = splitmix64(&mut state);
                let j = i + (r as usize) % (m - i);
                buf.swap(i, j);
            }
            for &index in &buf[..take] {
                picked.push(WeightedOuterRow {
                    index,
                    weight: w_h,
                    stratum: stratum_tag,
                });
            }
        }
    }

    // `from_weighted_rows` sorts + dedups by index. Strata are disjoint by
    // construction so dedup is a no-op, but we route through the constructor
    // so the OuterScoreSubsample contract stays in one place.
    OuterScoreSubsample::from_weighted_rows(picked, n, seed)
}

// ---------------------------------------------------------------------------
// Outer-row iteration helpers.
//
// These wrap the choice between "iterate 0..n" (default) and "iterate
// `subsample.mask`" so per-row hot loops in Phase 2 can call a single helper
// rather than branch by hand. We expose both an enum that callers can match
// on directly (cheap path: a `Range` plus a `Arc<Vec<usize>>`) and a
// `Vec<usize>`-returning convenience that satisfies
// `IntoParallelIterator<Item = usize>` via `Vec`'s rayon impl.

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

    #[test]
    fn auto_outer_score_subsample_skips_small_problems() {
        let n = 1000;
        let z: Vec<f64> = (0..n).map(|i| i as f64).collect();
        assert!(
            auto_outer_score_subsample(&z, None, 1).is_none(),
            "n={n}: the noise target K = AUTO_OUTER_MIN_K keeps every row, so nothing is subsampled"
        );
    }

    #[test]
    fn auto_outer_score_subsample_returns_target_k_above_threshold() {
        let n = 60_000;
        let z: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let mask = auto_outer_score_subsample(&z, None, 1)
            .expect("n=60000 should auto-subsample without a work cap");
        // AUTO_OUTER_TARGET_FRACTION=0.10 and AUTO_OUTER_MIN_K=10000 → K = max(10000, 6000) = 10000.
        assert_eq!(mask.n_full, n);
        assert!(
            mask.len() >= 9_900 && mask.len() <= 10_200,
            "expected K≈10_000, got {}",
            mask.len()
        );
        // HT weights should reconstruct n_full in expectation: sum of
        // per-row weights ≈ n_full (allowing for small allocation rounding).
        let weight_sum: f64 = mask.rows.iter().map(|r| r.weight).sum();
        let rel_err = (weight_sum - n as f64).abs() / n as f64;
        assert!(
            rel_err < 0.02,
            "HT weight sum {weight_sum:.3} should ≈ n_full={n}, rel_err={rel_err:.4}"
        );
    }

    #[test]
    fn sampled_outer_schedule_promotes_same_checkpoint_to_exact_measure_979() {
        let options = crate::custom_family::BlockwiseFitOptions::default();
        let phase_counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let last_rho = Arc::new(std::sync::Mutex::new(None));
        let phase_budget = AUTO_OUTER_PHASE1_BUDGET;
        let rho = [0.25, -0.5];

        // A small problem never installs a sample and therefore must not ask
        // the generic runner for a redundant exact-polish solve.
        let small_z: Vec<f64> = (0..1_000).map(|i| i as f64).collect();
        assert!(
            maybe_install_auto_outer_subsample(
                &options,
                &small_z,
                None,
                &rho,
                &phase_counter,
                &last_rho,
                "test-small",
                1,
            )
            .is_none()
        );
        let schedule = crate::custom_family::OuterDerivativePilotSchedule::new(
            Arc::clone(&phase_counter),
            phase_budget,
        );
        assert!(!schedule.enter_exact_phase());
        assert_eq!(phase_counter.load(std::sync::atomic::Ordering::SeqCst), 0);

        // Once a large problem actually installs its sampled measure, the
        // transition is single-shot and the SAME checkpoint rho immediately
        // evaluates on full data (no one-evaluation sampled leak into polish).
        let large_z: Vec<f64> = (0..40_000).map(|i| (i as f64).sin()).collect();
        assert!(
            maybe_install_auto_outer_subsample(
                &options,
                &large_z,
                None,
                &rho,
                &phase_counter,
                &last_rho,
                "test-large",
                1,
            )
            .is_some()
        );
        assert!(schedule.enter_exact_phase());
        assert!(!schedule.enter_exact_phase());
        assert_eq!(
            phase_counter.load(std::sync::atomic::Ordering::SeqCst),
            phase_budget + 1
        );

        // Exact boundary regression: `counter == budget` is still the state
        // immediately after the last sampled point, not proof that a full-data
        // derivative has run. It must request one exact-polish continuation.
        let boundary_counter = Arc::new(std::sync::atomic::AtomicUsize::new(phase_budget));
        let boundary_schedule = crate::custom_family::OuterDerivativePilotSchedule::new(
            Arc::clone(&boundary_counter),
            phase_budget,
        );
        assert!(boundary_schedule.enter_exact_phase());
        assert_eq!(
            boundary_counter.load(std::sync::atomic::Ordering::SeqCst),
            phase_budget + 1
        );
        assert!(!boundary_schedule.enter_exact_phase());
        assert!(
            maybe_install_auto_outer_subsample(
                &options,
                &large_z,
                None,
                &rho,
                &phase_counter,
                &last_rho,
                "test-large",
                1,
            )
            .is_none(),
            "the first exact-polish evaluation at the pilot checkpoint must use full data",
        );
    }

    #[test]
    fn auto_outer_score_subsample_horvitz_thompson_unbiased() {
        // On a synthetic per-row contribution `t_i = z_i² + 1`, verify
        // the HT-weighted sum over the auto-mask matches the full sum
        // within 3 standard deviations of the predicted estimator
        // variance. This guards against silent regressions in either
        // the stratified mask construction or the weight assignment.
        let n = 50_000;
        let z: Vec<f64> = (0..n)
            .map(|i| ((i as f64) / n as f64) * 2.0 - 1.0)
            .collect();
        let stratum: Vec<u8> = (0..n).map(|i| if i % 3 == 0 { 1 } else { 0 }).collect();
        let t: Vec<f64> = z.iter().map(|zi| zi * zi + 1.0).collect();
        let exact: f64 = t.iter().sum();
        let mask = auto_outer_score_subsample(&z, Some(&stratum), 1)
            .expect("n=50000 should auto-subsample");
        let estimate: f64 = mask.rows.iter().map(|r| r.weight * t[r.index]).sum();
        // Predicted standard error: σ ≈ (1/√K) · √(1 − K/N) · cv · |T|.
        // For t_i ∈ [1, 2], cv ≲ 0.4. Be generous (factor 5) to keep
        // the test robust against PRNG-dependent allocation jitter.
        let k = mask.len();
        let predicted_se =
            exact * 0.4 * (1.0 / (k as f64).sqrt()) * (1.0 - k as f64 / n as f64).sqrt();
        let observed_err = (estimate - exact).abs();
        assert!(
            observed_err < 5.0 * predicted_se.max(1.0),
            "HT estimate {estimate:.3} vs exact {exact:.3}: err={observed_err:.3} exceeds 5×predicted_se={:.3}",
            predicted_se
        );
    }

    #[test]
    fn subsample_full_n_equals_no_subsample() {
        // mask = (0..n) — the all-rows subsample should have weight_scale 1.0
        // and outer_row_indices should yield the same sorted set in both
        // Some(mask=full) and None modes.
        let n: usize = 1024;
        let z: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let secondary: Vec<u8> = (0..n).map(|i| (i % 2) as u8).collect();
        let s = build_outer_score_subsample(&z, &secondary, n, 0xDEADBEEF);
        assert_eq!(s.len(), n);
        assert!((s.weight_scale - 1.0).abs() < 1e-12);

        let mut full = crate::custom_family::BlockwiseFitOptions::default();
        let from_none = outer_row_indices(&full, n).to_vec();
        full.outer_score_subsample = Some(Arc::new(s));
        let from_some = outer_row_indices(&full, n).to_vec();

        let mut a = from_none.clone();
        let mut b = from_some.clone();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b);
        assert_eq!(a, (0..n).collect::<Vec<_>>());
    }

    #[test]
    fn stratification_covers_all_strata() {
        // Synthetic with 2 secondary classes × 100 z-deciles. Every
        // non-empty (secondary, decile) stratum must contribute ≥ 1 row.
        let n: usize = 20_000;
        let z: Vec<f64> = (0..n).map(|i| (i as f64) * 0.001).collect();
        let secondary: Vec<u8> = (0..n).map(|i| (i % 2) as u8).collect();
        let k = 2_000;
        let s = build_outer_score_subsample(&z, &secondary, k, 12345);
        assert!(s.len() >= k, "subsample size {} < k {}", s.len(), k);

        // Recompute deciles to label rows.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| z[a].partial_cmp(&z[b]).unwrap());
        let mut decile = vec![0usize; n];
        for (rank, &row) in order.iter().enumerate() {
            decile[row] = ((rank * 100) / n).min(99);
        }
        // For each (sec, dec), is there at least one row in mask?
        let mut covered = [false; 200];
        for &row in s.mask.iter() {
            let stratum = secondary[row] as usize * 100 + decile[row];
            covered[stratum] = true;
        }
        // All 200 strata are non-empty in this synthetic, so all must be
        // covered.
        for (stratum, &c) in covered.iter().enumerate() {
            assert!(c, "stratum {} uncovered", stratum);
        }
    }

    #[test]
    fn deterministic_seed() {
        // Same inputs + seed must produce identical masks; different seeds
        // produce different masks (with overwhelming probability for these
        // sizes).
        let n: usize = 5_000;
        let z: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let secondary: Vec<u8> = (0..n).map(|i| (i % 2) as u8).collect();
        let k = 800;
        let a = build_outer_score_subsample(&z, &secondary, k, 0xABCDEF);
        let b = build_outer_score_subsample(&z, &secondary, k, 0xABCDEF);
        let c = build_outer_score_subsample(&z, &secondary, k, 0xFEDCBA);
        assert_eq!(a.mask.as_ref(), b.mask.as_ref());
        assert_ne!(a.mask.as_ref(), c.mask.as_ref());
    }

    #[test]
    fn weight_scale_correct() {
        // n=10000, k=2000 → weight_scale ≈ 5.0 (allow small overshoot from
        // ceil(k * stratum_size / n) summed across strata).
        let n: usize = 10_000;
        let z: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let secondary: Vec<u8> = (0..n).map(|i| (i % 2) as u8).collect();
        let k = 2_000;
        let s = build_outer_score_subsample(&z, &secondary, k, 7);
        assert!(s.len() >= k);
        // overshoot bounded by number of strata (one extra row per stratum
        // from the ceil); for 2 × 100 = 200 strata, overshoot ≤ 200.
        assert!(
            s.len() <= k + 200,
            "subsample {} much larger than expected",
            s.len()
        );
        let scale = s.weight_scale;
        // expected ≈ 5.0; allow ±10% for the ceiling overshoot.
        assert!(
            (scale - 5.0).abs() < 0.5,
            "weight_scale {} not near 5.0",
            scale
        );
    }
}

// Regression guards for the large-scale 8h-hang investigation, moved here from
// the root `regressions` binary (`misc::subsample_k_cap_and_audit`) so the
// auto outer-subsample items they exercise stay crate-private.
//
// `maybe_install_auto_outer_subsample` used to build its subsample options from
// the defaults and discard the `outer_work_per_k_unit` argument. At large-scale
// n the noise-only rule then picked K ≈ 0.10·n = 19_661, ~9× larger than the
// survival family's intended K ≈ 2_000 at the time. The first outer analytic
// Hessian evaluation then exhausted RAM and disk; the kernel killed the process
// with SIGKILL (exit 137) after 8h of silent grinding. These tests guard that
// fix and document the K-cap multiplier quantitatively.
#[cfg(test)]
mod subsample_k_cap_tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    const LARGE_SCALE_N: usize = 195_780;
    const SURVIVAL_WORK_PER_K_UNIT: u64 = 250_000;
    const OBSERVED_K_IN_RUN: usize = 19_661;

    // -------- H1: auto_outer_target_k math --------

    #[test]
    fn h1a_target_k_with_default_work_per_k_picks_noise_rule() {
        let choice =
            auto_outer_target_k(LARGE_SCALE_N, 1).expect("large-scale n should auto-subsample");
        assert_eq!(
            choice.cap_reason,
            AutoOuterCapReason::Noise,
            "default work_per_k=1 should leave the noise rule binding; got cap_reason={:?}",
            choice.cap_reason
        );
        // round(0.10 * 195_780) = 19_578, max(AUTO_OUTER_MIN_K = 10_000) leaves 19_578.
        assert_eq!(choice.k_noise, 19_578, "k_noise math: round(0.1 n)");
        assert_eq!(choice.k, 19_578, "k = noise rule when work cap is inactive");
        // k_work = 5e8 / 1 = 5e8: effectively no cap at n=195_780.
        let expected_k_work = (AUTO_OUTER_WORK_BUDGET / 1) as usize;
        assert_eq!(choice.k_work, expected_k_work);
    }

    #[test]
    fn h1b_target_k_with_survival_work_per_k_picks_work_rule() {
        // A per-K cost of 250_000, the survival cost at the time of the 8h hang,
        // binds the work cap at 2_000.
        let choice = auto_outer_target_k(LARGE_SCALE_N, SURVIVAL_WORK_PER_K_UNIT)
            .expect("large-scale n should auto-subsample");
        let expected_k_work = (AUTO_OUTER_WORK_BUDGET / SURVIVAL_WORK_PER_K_UNIT) as usize;
        assert_eq!(
            choice.k_work, expected_k_work,
            "k_work = 5e8 / 250_000 = 2_000"
        );
        assert_eq!(
            choice.cap_reason,
            AutoOuterCapReason::Work,
            "work cap should bind at a per-K cost of 250_000"
        );
        assert_eq!(choice.k, expected_k_work);
        assert!(
            choice.k < OBSERVED_K_IN_RUN / 5,
            "if the 250_000 per-K cost were applied, K would be ~2k; got k={}",
            choice.k
        );
        // sanity: floor still respected
        assert!(choice.k >= AUTO_OUTER_MIN_K_FLOOR);
    }

    // -------- H1: maybe_install_auto_outer_subsample's argument is dead --------

    #[test]
    fn h1c_maybe_install_honors_outer_work_per_k_unit_argument() {
        // Regression guard for the K-cap bypass in maybe_install_auto_outer_subsample.
        // Pre-fix: the function built its subsample options from the defaults
        // and discarded the `outer_work_per_k_unit` argument, so the work-budget
        // cap never bound; the noise-only rule picked K ≈ 0.10·n (≈ 19_661 at
        // large-scale n=195_780) instead of the survival family's intended K ≈ 2_000.
        // That ~9× inflation drove the observed 8h large-scale hang (exit 137).
        //
        // Post-fix: the function passes `outer_work_per_k_unit` to the target-K
        // rule, so the cap binds and K lands near 2_000.
        let z: Vec<f64> = (0..LARGE_SCALE_N)
            .map(|i| (i as f64) / (LARGE_SCALE_N as f64))
            .collect();
        let stratum: Vec<u8> = (0..LARGE_SCALE_N).map(|i| (i & 1) as u8).collect();
        let opts_struct = crate::custom_family::BlockwiseFitOptions {
            auto_outer_subsample: true,
            ..Default::default()
        };
        let counter = Arc::new(AtomicUsize::new(0));
        let last = Arc::new(Mutex::new(None::<Array1<f64>>));
        let rho = vec![0.0_f64; 17];

        let installed = maybe_install_auto_outer_subsample(
            &opts_struct,
            &z,
            Some(&stratum),
            &rho,
            &counter,
            &last,
            "h1c-test",
            SURVIVAL_WORK_PER_K_UNIT,
        )
        .expect("auto-subsample should install at large-scale n");

        let mask = installed
            .outer_score_subsample
            .as_ref()
            .expect("installed options must carry the mask");
        let k = mask.len();
        let expected_work_capped_k = (AUTO_OUTER_WORK_BUDGET / SURVIVAL_WORK_PER_K_UNIT) as usize;

        // With the cap honoured, K is at most a small stratification ceil
        // overshoot above 2_000. Allow a generous overshoot bound (×1.5)
        // since stratum count depends on the synthetic z distribution.
        let allowed_overshoot = expected_work_capped_k + expected_work_capped_k / 2;
        assert!(
            k <= allowed_overshoot,
            "outer_work_per_k_unit must be honoured. Expected K ≤ {} (work-cap with ceil overshoot); \
             got K = {}. Live-run buggy value was K = {} ≈ 9× this.",
            allowed_overshoot,
            k,
            OBSERVED_K_IN_RUN,
        );
        // Floor: the cap should not collapse below the AUTO_OUTER_MIN_K_FLOOR.
        assert!(
            k >= AUTO_OUTER_MIN_K_FLOOR,
            "K must stay above the {} floor; got {}",
            AUTO_OUTER_MIN_K_FLOOR,
            k,
        );
        // Strict: K is far below the buggy fallback.
        assert!(
            k < OBSERVED_K_IN_RUN / 5,
            "K should be ~10× smaller than the buggy fallback; got K={}",
            k,
        );
    }

    #[test]
    fn h1d_direct_capped_options_do_produce_small_k() {
        // Independent line of evidence: when the per-K cost goes straight to
        // `auto_outer_score_subsample`, bypassing
        // `maybe_install_auto_outer_subsample`, the mask comes out small. This
        // proves the cap mechanism itself works independently of the installer.
        let z: Vec<f64> = (0..LARGE_SCALE_N)
            .map(|i| (i as f64) / (LARGE_SCALE_N as f64))
            .collect();
        let stratum: Vec<u8> = (0..LARGE_SCALE_N).map(|i| (i & 1) as u8).collect();
        let mask = auto_outer_score_subsample(&z, Some(&stratum), SURVIVAL_WORK_PER_K_UNIT)
            .expect("capped subsample should still install at large-scale n");
        let k = mask.len();
        let expected_work_capped_k = (AUTO_OUTER_WORK_BUDGET / SURVIVAL_WORK_PER_K_UNIT) as usize;
        // Allow stratification ceil overshoot (≤ 2 × stratum_count rows over).
        assert!(
            k >= expected_work_capped_k && k <= expected_work_capped_k + 500,
            "expected K near {} (work cap); got K={}",
            expected_work_capped_k,
            k,
        );
    }

    // -------- H3-quantitative: K-cap-bypass resource multiplier ----------
    //
    // The user's failed run died with exit 137 (SIGKILL by OOM/disk) after
    // 8h post-`eval=1/12`. RAM was at 67G/85G during the run; disk hit
    // 100% by the end. The mechanism is consistent with the K-cap bypass
    // inflating per-outer-eval working set ≈ 10× over intended.
    //
    // This test makes the multiplier concrete: same n, same z, same
    // strata; only the `outer_work_per_k_unit` differs. K_buggy / K_capped
    // is the resource-consumption multiplier per outer evaluation.

    #[test]
    fn h3a_uncapped_vs_capped_subsample_size_ratio_is_about_10x() {
        // Documents the resource-consumption multiplier the cap saves.
        // Same n, same z, same strata; only `outer_work_per_k_unit` differs.
        // Outer Hessian per-direction work scales linearly in K when the
        // HT-weighted row pass dominates, so this K ratio is the wall-time
        // and intermediate-working-set blowup a family at this per-K cost
        // would suffer if the cap argument were not honoured.
        let z: Vec<f64> = (0..LARGE_SCALE_N)
            .map(|i| (i as f64) / (LARGE_SCALE_N as f64))
            .collect();
        let stratum: Vec<u8> = (0..LARGE_SCALE_N).map(|i| (i & 1) as u8).collect();

        let k_uncapped = auto_outer_score_subsample(&z, Some(&stratum), 1)
            .expect("uncapped default still installs at large-scale n")
            .len();

        let k_capped = auto_outer_score_subsample(&z, Some(&stratum), SURVIVAL_WORK_PER_K_UNIT)
            .expect("capped install at large-scale n")
            .len();

        let multiplier = (k_uncapped as f64) / (k_capped as f64);
        assert!(
            multiplier > 7.0 && multiplier < 12.0,
            "expected ~10x K multiplier between uncapped and capped paths; \
             got K_uncapped={} K_capped={} ratio={:.2}",
            k_uncapped,
            k_capped,
            multiplier,
        );
        assert!(
            k_capped <= 2_500,
            "capped K should ≤ 2500, got {}",
            k_capped
        );
        assert!(
            k_uncapped >= 19_000,
            "uncapped K should ≥ 19_000, got {}",
            k_uncapped
        );
        eprintln!(
            "H3a: K_uncapped={} K_capped={} multiplier={:.2}x (the resource ratio the cap argument saves)",
            k_uncapped, k_capped, multiplier
        );
    }
}

/// Horvitz-Thompson semantics of the stratified outer-score subsample and its
/// row helpers, beside the crate-private helpers they pin (moved from
/// tests/inference/misc/subsample_outer_integration.rs and
/// tests/regressions/families/family_suite.rs, #2899).
#[cfg(test)]
mod outer_row_tests {
    use super::*;

    #[test]
    fn build_outer_score_subsample_is_deterministic_per_seed() {
        let n = 5000;
        let z: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let secondary: Vec<u8> = (0..n).map(|i| (i % 3 == 0) as u8).collect();
        let s1 = build_outer_score_subsample(&z, &secondary, 1000, 0x123456789ABCDEF);
        let s2 = build_outer_score_subsample(&z, &secondary, 1000, 0x123456789ABCDEF);
        assert_eq!(s1.mask, s2.mask, "same seed must produce identical mask");
        let s3 = build_outer_score_subsample(&z, &secondary, 1000, 0xDEADBEEF);
        assert_ne!(
            s1.mask, s3.mask,
            "different seeds must produce different masks"
        );
    }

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
    fn stratified_builder_assigns_unequal_per_row_weights() {
        // The stratified builder produces a real subsample with per-row
        // weights that are NOT all equal (which is what motivated the HT fix
        // in the first place). Verify against the canonical 100-z-decile x
        // {0,1}-event design: rare strata get max(1)-boosted to k=1 while
        // bulk strata get ceil()-boosted to k > 1, so weight ratios across
        // strata exceed 1.
        let n = 50_000usize;
        // Heavily imbalanced secondary class (rate ~ 0.5%) so most strata in
        // class 1 collapse to k=1 with N=~250 (w ~ 250) while class-0 strata
        // run at k_h ~ ceil(K * N_h/n) (w ~ n/k_h ~ 12.5 at K=4_000).
        let z: Vec<f64> = (0..n).map(|i| (i as f64) * 1e-3).collect();
        let secondary: Vec<u8> = (0..n)
            .map(|i| if i % 200 == 0 { 1u8 } else { 0u8 })
            .collect();
        let k = 4_000usize;
        let s = build_outer_score_subsample(&z, &secondary, k, 0xC0FFEE_5EED);

        let weights: Vec<f64> = s.rows.iter().map(|r| r.weight).collect();
        let min_w = weights.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_w = weights.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            max_w / min_w > 2.0,
            "stratified weights must vary across strata; got min={min_w} max={max_w}",
        );

        // The mean weight is the diagnostic `weight_scale`. It should be
        // *strictly between* min and max, demonstrating that any single
        // global rescale is wrong for at least some strata.
        let mean_w: f64 = weights.iter().sum::<f64>() / weights.len() as f64;
        assert!(
            mean_w > min_w && mean_w < max_w,
            "mean weight {mean_w} must lie strictly between min {min_w} and max {max_w}",
        );
        assert!((s.weight_scale - mean_w).abs() < 1e-9);

        // HT identity: sum of per-row weights equals n_full to within the
        // ceil()/max(1) overshoot bound (one extra unit per stratum that
        // boosted past its proportional allocation).
        let total_weight: f64 = weights.iter().sum();
        assert!(
            total_weight >= n as f64 - 200.0 && total_weight <= n as f64 + 200.0,
            "Σ w_i = {total_weight} must approximate n_full = {n} within stratum-count bound",
        );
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
