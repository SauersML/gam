//! A latent family's terms along its baseline-chart axes: first order (#2714), axis pairs
//! (#2677) and their coefficient motion (#4510).
//!
//! The chart moves only the additive time offsets, so with `d_a = ∂q_i/∂θ_a` and
//! `d_ab = ∂²q_i/∂θ_a∂θ_b` every term is a row derivative along those directions. The
//! background-scale axis `ln m` of a loaded/unloaded chart moves no offset; it is read through
//! `φ_i = ∂ℓ_i/∂ln m`.

use super::*;
use crate::survival::construction::SurvivalBaselineOffsetGeometry;

/// Which axes of a chart pair move the offsets.
enum ChartPair {
    /// `(ln m, ln m)`.
    Scale,
    /// `ln m` with this loaded axis.
    ScaleAndOffset(usize),
    /// Two loaded axes.
    Offsets,
}

fn is_scale_axis(rows: &SurvivalBaselineOffsetGeometry, axis: usize) -> bool {
    rows.unloaded.as_ref().is_some_and(|unloaded| unloaded.axis == axis)
}

fn chart_pair(rows: &SurvivalBaselineOffsetGeometry, axis_i: usize, axis_j: usize) -> ChartPair {
    match (is_scale_axis(rows, axis_i), is_scale_axis(rows, axis_j)) {
        (true, true) => ChartPair::Scale,
        (true, false) => ChartPair::ScaleAndOffset(axis_j),
        (false, true) => ChartPair::ScaleAndOffset(axis_i),
        (false, false) => ChartPair::Offsets,
    }
}

pub(super) trait LatentChartPasses: LatentRowFamily {
    /// Refuses a chart without one of `axes`, or one realized over other rows.
    fn require_chart_axes(
        &self,
        rows: &SurvivalBaselineOffsetGeometry,
        axes: &[usize],
    ) -> Result<(), String> {
        let (n, dim) = (self.row_weights().len(), rows.theta.len());
        if axes.iter().all(|&axis| axis < dim)
            && rows.offset_exit_theta_first.dim() == (n, dim)
            && rows.offset_exit_theta_second.dim() == (n, dim, dim)
        {
            return Ok(());
        }
        Err(format!(
            "latent {} baseline chart axes {axes:?} are outside a {dim}-coordinate chart with first partials {:?} and second partials {:?} for {n} observations",
            Self::LABEL,
            rows.offset_exit_theta_first.dim(),
            rows.offset_exit_theta_second.dim(),
        ))
    }

    /// `d_a`, over the primaries this family's time designs move.
    fn chart_direction(
        &self,
        rows: &SurvivalBaselineOffsetGeometry,
        row: usize,
        axis: usize,
    ) -> Array1<f64> {
        let mut direction = Array1::<f64>::zeros(LATENT_SURVIVAL_PRIMARY_DIM);
        for (primary, _) in self.time_designs() {
            direction[primary] = match primary {
                LATENT_SURVIVAL_PRIMARY_Q_ENTRY => &rows.offset_entry_theta_first,
                LATENT_SURVIVAL_PRIMARY_Q_EXIT => &rows.offset_exit_theta_first,
                LATENT_SURVIVAL_PRIMARY_QDOT_EXIT => &rows.derivative_offset_exit_theta_first,
                _ => &rows.offset_right_theta_first,
            }[[row, axis]];
        }
        direction
    }

    /// `d_ab`, over the same primaries.
    fn chart_second_direction(
        &self,
        rows: &SurvivalBaselineOffsetGeometry,
        row: usize,
        axis_a: usize,
        axis_b: usize,
    ) -> Array1<f64> {
        let mut direction = Array1::<f64>::zeros(LATENT_SURVIVAL_PRIMARY_DIM);
        for (primary, _) in self.time_designs() {
            direction[primary] = match primary {
                LATENT_SURVIVAL_PRIMARY_Q_ENTRY => &rows.offset_entry_theta_second,
                LATENT_SURVIVAL_PRIMARY_Q_EXIT => &rows.offset_exit_theta_second,
                LATENT_SURVIVAL_PRIMARY_QDOT_EXIT => &rows.derivative_offset_exit_theta_second,
                _ => &rows.offset_right_theta_second,
            }[[row, axis_a, axis_b]];
        }
        direction
    }

    /// Fixed-β first-order terms of baseline-chart axis `axis` (#2714):
    ///
    /// ```text
    ///   V_θ = −Σ_i w_i ∇ℓ_i·d_i,
    ///   g_θ = Σ_i w_i X_iᵀ (−∇²ℓ_i d_i),
    ///   H_θ = Σ_i w_i X_iᵀ (−∇³ℓ_i[d_i]) X_i,
    /// ```
    ///
    /// and for `ln m` the same with `−φ_i`, `−∇φ_i` and `−∇²φ_i`. The Jeffreys information is the
    /// observed Hessian, so `H_θ` is also its explicit θ-derivative.
    fn baseline_theta_psi_terms_dense(
        &self,
        block_states: &[ParameterBlockState],
        rows: &SurvivalBaselineOffsetGeometry,
        axis: usize,
    ) -> Result<gam_problem::ExactNewtonJointPsiTerms, String> {
        self.require_chart_axes(rows, &[axis])?;
        let scale = is_scale_axis(rows, axis);
        let (objective_psi, score_psi, hessian_psi) =
            self.sum_channels(block_states, "baseline psi terms", |at| {
                if scale {
                    let (value, gradient, curvature) =
                        self.row_scale_channels(at, LatentBackgroundScaleOrder::First)?;
                    return Ok((-value, -gradient, -curvature));
                }
                let direction = self.chart_direction(rows, at.row_idx, axis);
                let (gradient, information, third) = self.row_one_seed(at, &direction)?;
                Ok((-gradient.dot(&direction), information.dot(&direction), third))
            })?;
        Ok(gam_problem::ExactNewtonJointPsiTerms {
            objective_psi,
            score_psi,
            hessian_psi,
            hessian_psi_operator: None,
        })
    }

    /// `D_β H_θ[u] = Σ_i w_i X_iᵀ (−∇⁴ℓ_i[d_i, X_i u]) X_i` for baseline-chart axis `axis`
    /// (#2714), and `−∇³φ_i[X_i u]` for `ln m`: the mixed information derivative the explicit
    /// Jeffreys score and curvature read along every coefficient axis.
    fn baseline_theta_hessian_directional_derivative_dense(
        &self,
        block_states: &[ParameterBlockState],
        rows: &SurvivalBaselineOffsetGeometry,
        axis: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        self.require_chart_axes(rows, &[axis])?;
        let slices = self.slices_for("baseline psi dH", &[d_beta_flat])?;
        let scale = is_scale_axis(rows, axis);
        self.sum_information(block_states, "baseline psi information derivative", |at| {
            let moved = self.row_primary_direction_from_flat(at.row_idx, &slices, d_beta_flat);
            if scale {
                self.row_scale_third(at, &moved).map(|third| -third)
            } else {
                self.row_fourth(at, &self.chart_direction(rows, at.row_idx, axis), &moved)
            }
        })
    }

    /// Fixed-β second-order terms of baseline-chart axes `axis_i` and `axis_j` (#2677):
    ///
    /// ```text
    ///   V_ab = −Σ_i w_i (∇ℓ_i·d_ab + ∇²ℓ_i[d_a, d_b]),
    ///   g_ab = Σ_i w_i X_iᵀ (−∇³ℓ_i[d_a, d_b] − ∇²ℓ_i d_ab),
    ///   H_ab = Σ_i w_i X_iᵀ (−∇⁴ℓ_i[d_a, d_b] − ∇³ℓ_i[d_ab]) X_i.
    /// ```
    ///
    /// The pair of `ln m` with a loaded axis `a` reads `φ_i` along `d_a`: `V = −Σ w ∇φ·d_a`,
    /// `g = −Σ w Xᵀ ∇²φ d_a`, `H = −Σ w Xᵀ ∇³φ[d_a] X`. The pair `(ln m, ln m)` reads
    /// `∂²ℓ_i/∂(ln m)²` ([`latent_survival_row_background_scale_jet`]).
    fn baseline_theta_psisecond_order_terms_dense(
        &self,
        block_states: &[ParameterBlockState],
        rows: &SurvivalBaselineOffsetGeometry,
        axis_i: usize,
        axis_j: usize,
    ) -> Result<gam_problem::ExactNewtonJointPsiSecondOrderTerms, String> {
        self.require_chart_axes(rows, &[axis_i, axis_j])?;
        let (objective_psi_psi, score_psi_psi, hessian_psi_psi) =
            self.sum_channels(block_states, "baseline psi pair terms", |at| {
                match chart_pair(rows, axis_i, axis_j) {
                    ChartPair::Scale => {
                        let (value, gradient, curvature) =
                            self.row_scale_channels(at, LatentBackgroundScaleOrder::Second)?;
                        Ok((-value, -gradient, -curvature))
                    }
                    ChartPair::ScaleAndOffset(loaded) => {
                        let direction = self.chart_direction(rows, at.row_idx, loaded);
                        let (_, gradient, curvature) =
                            self.row_scale_channels(at, LatentBackgroundScaleOrder::First)?;
                        let third = self.row_scale_third(at, &direction)?;
                        Ok((-gradient.dot(&direction), -curvature.dot(&direction), -third))
                    }
                    ChartPair::Offsets => {
                        let direction_i = self.chart_direction(rows, at.row_idx, axis_i);
                        let direction_j = self.chart_direction(rows, at.row_idx, axis_j);
                        let direction_ij =
                            self.chart_second_direction(rows, at.row_idx, axis_i, axis_j);
                        let (gradient, information, third_i) = self.row_one_seed(at, &direction_i)?;
                        let third_ij = self.row_third(at, &direction_ij)?;
                        let fourth = self.row_fourth(at, &direction_i, &direction_j)?;
                        Ok((
                            -gradient.dot(&direction_ij)
                                + direction_i.dot(&information.dot(&direction_j)),
                            third_i.dot(&direction_j) + information.dot(&direction_ij),
                            fourth + third_ij,
                        ))
                    }
                }
            })?;
        Ok(gam_problem::ExactNewtonJointPsiSecondOrderTerms {
            objective_psi_psi,
            score_psi_psi,
            hessian_psi_psi,
            hessian_psi_psi_operator: None,
        })
    }

    /// `{D_β ∂²_{ψ_iψ_j}H[e_a]}` over every coefficient axis (#4510): the
    /// coefficient motion of [`Self::baseline_theta_psisecond_order_terms_dense`]'s
    /// information derivative, which an armed Jeffreys curvature reads for every
    /// active chart pair. Differentiating that pair's row kernel once more in β
    /// adds one seed and nothing else, because the chart moves only the offsets:
    ///
    /// ```text
    ///   D_βH_ab[e_γ]_i = X_iᵀ (−∇⁵ℓ_i[d_a, d_b, e_γ] − ∇⁴ℓ_i[d_ab, e_γ]) X_i.
    /// ```
    ///
    /// A pair `(ln m, a)` reads `−∇⁴φ_i[d_a, e_γ]` and the pair `(ln m, ln m)` reads
    /// `−∇³(∂φ_i/∂ln m)[e_γ]`.
    fn baseline_theta_psisecond_order_hessian_axes_dense(
        &self,
        block_states: &[ParameterBlockState],
        rows: &SurvivalBaselineOffsetGeometry,
        axis_i: usize,
        axis_j: usize,
    ) -> Result<Vec<Array2<f64>>, String> {
        self.require_chart_axes(rows, &[axis_i, axis_j])?;
        self.joint_hessian_axes_from_primary_lifts(
            block_states,
            "baseline psi pair coefficient motion",
            |at, seed| match chart_pair(rows, axis_i, axis_j) {
                ChartPair::Scale => self.row_second_scale_third(at, seed).map(|third| -third),
                ChartPair::ScaleAndOffset(loaded) => self
                    .row_scale_fourth(at, &self.chart_direction(rows, at.row_idx, loaded), seed)
                    .map(|fourth| -fourth),
                ChartPair::Offsets => {
                    let fifth = self.row_fifth(
                        at,
                        &self.chart_direction(rows, at.row_idx, axis_i),
                        &self.chart_direction(rows, at.row_idx, axis_j),
                        seed,
                    )?;
                    let fourth = self.row_fourth(
                        at,
                        &self.chart_second_direction(rows, at.row_idx, axis_i, axis_j),
                        seed,
                    )?;
                    Ok(fifth + fourth)
                }
            },
        )
    }

    /// `{∂_ψ D²_βH[v, e_a]}` over every coefficient axis (#4510): the mixed third
    /// information derivative the ψ-moving Jeffreys completion reads. A loaded axis enters as one
    /// more seed of the same row lift:
    ///
    /// ```text
    ///   loaded θ:  ∂_θ D²_βH[v, e_γ]_i = X_iᵀ (−∇⁵ℓ_i[d_θ, X_i v, e_γ]) X_i,
    ///   ln m:      ∂_{ln m} D²_βH[v, e_γ]_i = X_iᵀ (−∇⁴φ_i[X_i v, e_γ]) X_i.
    /// ```
    fn baseline_theta_psihessian_second_directional_axes_dense(
        &self,
        block_states: &[ParameterBlockState],
        rows: &SurvivalBaselineOffsetGeometry,
        axis: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Vec<Array2<f64>>, String> {
        self.require_chart_axes(rows, &[axis])?;
        let slices = self.slices_for("baseline psi d2H", &[d_beta_flat])?;
        let scale = is_scale_axis(rows, axis);
        self.joint_hessian_axes_from_primary_lifts(
            block_states,
            "baseline psi second coefficient motion",
            |at, seed| {
                let moved = self.row_primary_direction_from_flat(at.row_idx, &slices, d_beta_flat);
                if scale {
                    self.row_scale_fourth(at, &moved, seed).map(|fourth| -fourth)
                } else {
                    self.row_fifth(at, &self.chart_direction(rows, at.row_idx, axis), &moved, seed)
                }
            },
        )
    }
}

impl<F: LatentRowFamily> LatentChartPasses for F {}

/// `∇⁴φ[u, v]` of [`latent_survival_row_unloaded_scale_jet`] from one two-seed
/// lift, masked to the live primaries (#4510).
///
/// `∇³φ[u]` ([`latent_survival_row_unloaded_scale_third`]) is what a chart pair
/// `(ln m, loaded)` contributes to the information derivative; this is its motion
/// in a second coefficient direction, the one an armed Jeffreys curvature reads.
pub(super) fn latent_survival_row_unloaded_scale_fourth(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    direction_u: &Array1<f64>,
    direction_v: &Array1<f64>,
    include_log_sigma: bool,
) -> Result<Array2<f64>, LatentSurvivalError> {
    let dim = LATENT_SURVIVAL_PRIMARY_DIM;
    if include_log_sigma {
        let backend = LatentTwoSeedBackend {
            direction_u: std::array::from_fn(|a| direction_u[a]),
            direction_v: std::array::from_fn(|a| direction_v[a]),
        };
        let fourth = latent_survival_row_unloaded_scale_jet::<LATENT_SURVIVAL_PRIMARY_DIM, _>(
            &backend, kernels, row, point,
        )?
        .contracted_fourth();
        Ok(Array2::from_shape_fn((dim, dim), |(a, b)| fourth[a][b]))
    } else {
        let backend = LatentTwoSeedBackend {
            direction_u: std::array::from_fn(|a| direction_u[a]),
            direction_v: std::array::from_fn(|a| direction_v[a]),
        };
        let fourth =
            latent_survival_row_unloaded_scale_jet::<LATENT_SURVIVAL_PRIMARY_LOG_SIGMA, _>(
                &backend, kernels, row, point,
            )?
            .contracted_fourth();
        let live = |a: usize| a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA;
        Ok(Array2::from_shape_fn((dim, dim), |(a, b)| {
            if live(a) && live(b) {
                fourth[a][b]
            } else {
                0.0
            }
        }))
    }
}

/// `∇³(∂φ/∂ln m)[u]` of [`latent_survival_row_background_scale_jet`] at order
/// `Second`, from one one-seed lift, masked to the live primaries (#4510): the
/// coefficient motion of the `(ln m, ln m)` pair's information derivative
/// `−∇²(∂φ/∂ln m)`.
pub(super) fn latent_survival_row_unloaded_scale_second_third(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    direction: &Array1<f64>,
    include_log_sigma: bool,
) -> Result<Array2<f64>, LatentSurvivalError> {
    let dim = LATENT_SURVIVAL_PRIMARY_DIM;
    if include_log_sigma {
        let backend = LatentOneSeedBackend {
            direction: std::array::from_fn(|a| direction[a]),
        };
        let third = latent_survival_row_background_scale_jet::<LATENT_SURVIVAL_PRIMARY_DIM, _>(
            &backend,
            kernels,
            row,
            point,
            LatentBackgroundScaleOrder::Second,
        )?
        .contracted_third();
        Ok(Array2::from_shape_fn((dim, dim), |(a, b)| third[a][b]))
    } else {
        let backend = LatentOneSeedBackend {
            direction: std::array::from_fn(|a| direction[a]),
        };
        let third =
            latent_survival_row_background_scale_jet::<LATENT_SURVIVAL_PRIMARY_LOG_SIGMA, _>(
                &backend,
                kernels,
                row,
                point,
                LatentBackgroundScaleOrder::Second,
            )?
            .contracted_third();
        let live = |a: usize| a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA;
        Ok(Array2::from_shape_fn((dim, dim), |(a, b)| {
            if live(a) && live(b) { third[a][b] } else { 0.0 }
        }))
    }
}

/// `∇⁴φ_bin[u, v]` of [`latent_binary_row_unloaded_scale_jet`] from one two-seed
/// fixed-σ lift, masked to the live primaries (#4510): the binary twin of
/// [`latent_survival_row_unloaded_scale_fourth`].
pub(super) fn latent_binary_row_unloaded_scale_fourth(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    event: u8,
    direction_u: &Array1<f64>,
    direction_v: &Array1<f64>,
) -> Result<Array2<f64>, LatentSurvivalError> {
    let dim = LATENT_SURVIVAL_PRIMARY_DIM;
    let live = |a: usize| a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA;
    let backend = LatentTwoSeedBackend {
        direction_u: std::array::from_fn(|a| direction_u[a]),
        direction_v: std::array::from_fn(|a| direction_v[a]),
    };
    let fourth = latent_binary_row_unloaded_scale_jet(&backend, kernels, row, point, event)?
        .contracted_fourth();
    Ok(Array2::from_shape_fn((dim, dim), |(a, b)| {
        if live(a) && live(b) {
            fourth[a][b]
        } else {
            0.0
        }
    }))
}

/// `∇³(∂φ_bin/∂ln m)[u]` of [`latent_binary_row_background_scale_jet`] at order
/// `Second`, from one one-seed fixed-σ lift, masked to the live primaries
/// (#4510): the binary twin of [`latent_survival_row_unloaded_scale_second_third`].
pub(super) fn latent_binary_row_unloaded_scale_second_third(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    event: u8,
    direction: &Array1<f64>,
) -> Result<Array2<f64>, LatentSurvivalError> {
    let dim = LATENT_SURVIVAL_PRIMARY_DIM;
    let live = |a: usize| a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA;
    let backend = LatentOneSeedBackend {
        direction: std::array::from_fn(|a| direction[a]),
    };
    let third = latent_binary_row_background_scale_jet(
        &backend,
        kernels,
        row,
        point,
        event,
        LatentBackgroundScaleOrder::Second,
    )?
    .contracted_third();
    Ok(Array2::from_shape_fn((dim, dim), |(a, b)| {
        if live(a) && live(b) { third[a][b] } else { 0.0 }
    }))
}
