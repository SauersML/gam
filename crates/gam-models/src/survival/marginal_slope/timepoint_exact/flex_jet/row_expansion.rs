//! The Taylor expansion of one flexible row in its primaries.
//!
//! At a timepoint the calibration equation `F(a, θ) = Φ(−q)` defines the intercept `a(θ)`. Every
//! cell of `F`, or node of a finite law, reads the intercept, the slope and the few basis
//! functions that are not zero on it, so it is expanded once in those variables alone. The sums
//! `F = Σ_j a^j F_j(θ)` and `∂F/∂a = Σ_j a^j D_j(θ)` then give the implicit root and the density
//! normalization without another pass over the cells.

use super::taylor::{FlexRowDerivatives, Taylor, TaylorLayout};
use super::*;

/// The primaries a cell's coefficients read, ascending; the slope `g` comes first.
fn cell_axes(fixed: &DenestedCellPrimaryFixedPartials, g: usize) -> Vec<usize> {
    let tables = [
        &fixed.coeff_u,
        &fixed.coeff_au,
        &fixed.coeff_bu,
        &fixed.coeff_aau,
        &fixed.coeff_abu,
        &fixed.coeff_bbu,
        &fixed.coeff_aaau,
        &fixed.coeff_aabu,
        &fixed.coeff_abbu,
        &fixed.coeff_bbbu,
    ];
    (0..fixed.coeff_u.len())
        .filter(|&u| u == g || tables.iter().any(|table| table[u] != [0.0; 4]))
        .collect()
}

/// The intercept, the slope and the motions of all `p` primaries in the variables `(a, axes…)` of
/// one cell. A primary the cell does not read is the constant zero.
fn cell_primaries<'l, const ORDER: usize>(
    layout: &'l TaylorLayout,
    [a, b]: [f64; 2],
    axes: &[usize],
    p: usize,
) -> (Taylor<'l, ORDER>, Taylor<'l, ORDER>, Vec<Taylor<'l, ORDER>>) {
    let variables = axes.len() + 1;
    let mut du = vec![Taylor::constant(layout, variables, 0.0); p];
    for (local, axis) in axes.iter().enumerate() {
        du[*axis] = Taylor::variable(layout, variables, local + 1, 0.0);
    }
    let a_jet = Taylor::variable(layout, variables, 0, a);
    (a_jet, Taylor::variable(layout, variables, 1, b), du)
}

/// `F = Σ_j a^j F_j(θ)` and, where `with_density`, `∂F/∂a = Σ_j a^j D_j(θ)` of a timepoint's
/// calibration around `(a, b)`, as the lists of `F_j` and `D_j` in all `p` primaries. The value of
/// `F` is left out: it is zero at the root.
fn calibration_powers<'l, const ORDER: usize>(
    layout: &'l TaylorLayout,
    calibration: &CalibrationJetInputs<'_>,
    at: [f64; 2],
    g: usize,
    p: usize,
    with_density: bool,
) -> (Vec<Taylor<'l, ORDER>>, Option<Vec<Taylor<'l, ORDER>>>) {
    let powers = || -> Vec<Taylor<'l, ORDER>> {
        (0..=ORDER).map(|j| Taylor::zeros(layout, p, 0.0, 1, ORDER - j)).collect()
    };
    let mut mass = powers();
    let mut density = with_density.then(powers);
    match calibration {
        CalibrationJetInputs::Cells(cells) => {
            let weight = std::f64::consts::TAU.recip();
            for cell in cells {
                let axes = cell_axes(cell.fixed, g);
                let (a, b, du) = cell_primaries::<ORDER>(layout, at, &axes, p);
                let ab = ab_monomials(&tangent_jet(&a), &du[g]);
                let eta = cell_coeff_jets(cell.base_pos_coeffs, cell.fixed, g, &ab, &du);
                let left = cell_edge_jet(&a, &b, cell.left_edge, cell.cell_left);
                let right = cell_edge_jet(&a, &b, cell.right_edge, cell.cell_right);
                let moments =
                    base_moment_jets(&eta, left.as_ref(), right.as_ref(), cell.numeric_moments);
                let terms: [Taylor<'l, ORDER>; 4] =
                    std::array::from_fn(|k| eta[k].moment_term(&moments[k]));
                a.combination(terms.iter().map(|term| (weight, term)))
                    .split_intercept(&axes, &mut mass);
                if let Some(density) = &mut density {
                    let chi = cell_chi_poly_jets(cell.fixed, g, &ab, &du);
                    let terms: [Taylor<'l, ORDER>; 4] =
                        std::array::from_fn(|k| chi[k].mul(&moments[k]));
                    a.combination(terms.iter().map(|term| (weight, term)))
                        .split_intercept(&axes, density);
                }
            }
        }
        CalibrationJetInputs::Law { nodes, scale } => {
            for node in nodes.iter() {
                let score = node.score_basis.iter().map(|(axis, _)| *axis);
                let link = node.link_basis.iter().map(|(axis, _)| *axis);
                let axes: Vec<usize> = std::iter::once(g).chain(score).chain(link).collect();
                let (a, b, du) = cell_primaries::<ORDER>(layout, at, &axes, p);
                let unit = a.constant_like(1.0);
                let argument = law_node_argument_jet(&a, &b, node);
                let eta = law_node_eta_jet(&argument, &b, &du, node, *scale, &unit);
                eta.compose_unary_order5(normal_cdf_tangent_stack(eta.value()))
                    .scale(node.weight)
                    .split_intercept(&axes, &mut mass);
                if let Some(density) = &mut density {
                    eta.compose_unary_order5(normal_pdf_stack(eta.value()))
                        .mul(&law_node_chi_jet(&argument, &du, node, *scale, &unit))
                        .scale(node.weight)
                        .split_intercept(&axes, density);
                }
            }
        }
    }
    (mass, density)
}

/// Where a flexible row is expanded: the marginal indices `[q0, q1, dq1/dt]`, the slope, the score
/// warp's and the link deviation's coefficients, and the absorbed-influence offset of the index.
#[derive(Clone, Copy)]
pub(crate) struct FlexRowPoint<'a> {
    pub(crate) q: [f64; 3],
    pub(crate) slope: f64,
    pub(crate) beta_h: Option<&'a Array1<f64>>,
    pub(crate) beta_w: Option<&'a Array1<f64>>,
    pub(crate) o_infl: f64,
}

/// The observed index `η`, its slope `χ = ∂η/∂a` and the density normalization `D = ∂F/∂a` of one
/// timepoint, in all primaries.
pub(super) struct TimepointExpansion<'l, const ORDER: usize> {
    pub(super) eta: Taylor<'l, ORDER>,
    pub(super) chi: Taylor<'l, ORDER>,
    /// The constant one where it was not asked for.
    pub(super) density: Taylor<'l, ORDER>,
}

impl SurvivalMarginalSlopeFamily {
    /// Row `row` at its entry or its exit, whichever `slot` names.
    pub(super) fn flex_timepoint_expansion<'l, const ORDER: usize>(
        &self,
        layout: &'l TaylorLayout,
        row: usize,
        primary: &FlexPrimarySlices,
        point: &FlexRowPoint<'_>,
        slot: SurvivalInterceptSlotKind,
        with_density: bool,
    ) -> Result<TimepointExpansion<'l, ORDER>, String> {
        let (g, p) = (primary.g, primary.total);
        let (q, q_axis) = match slot {
            SurvivalInterceptSlotKind::Entry => (point.q[0], primary.q0),
            SurvivalInterceptSlotKind::Exit => (point.q[1], primary.q1),
        };
        let FlexRowPoint { slope: b, beta_h, beta_w, .. } = *point;
        let (a, _) =
            self.solve_row_survival_intercept_with_slot(q, b, beta_h, beta_w, Some((row, slot)))?;
        let cached = self.build_cached_partition_with_moment_order(
            row,
            primary,
            a,
            b,
            beta_h,
            beta_w,
            // The gradient alone reads the moments of the Hessian's pass, so the two agree.
            moment_degree(ORDER.max(2)),
        )?;
        let calibration = calibration_from_cached(&cached);
        let (mass, density) =
            calibration_powers::<ORDER>(layout, &calibration, [a, b], g, p, with_density);
        let slope = mass[1].value();
        if !slope.is_finite() || slope <= 0.0 {
            return Err(SurvivalMarginalSlopeError::NumericalFailure {
                reason: format!(
                    "survival marginal-slope row {row}: the calibration's slope in the intercept is \
                     {slope:.3e} at intercept {a:.6e} and slope {b:.6e}"
                ),
            }
            .into());
        }
        // F(a, θ) + Φ(−q) − 1 = 0, of which the root carries the value.
        let tail = Taylor::variable(layout, p, q_axis, q)
            .compose_unary_order5(normal_cdf_tangent_stack(q))
            .neg();
        let da = Taylor::implicit_root(&mass, &tail);

        let du: Vec<Taylor<'l, ORDER>> =
            (0..p).map(|axis| Taylor::variable(layout, p, axis, 0.0)).collect();
        let ab = ab_monomials(&da, &du[g]);
        let (coefficients, fixed) = observed_fixed_for(self, primary, row, a, b, beta_h, beta_w)?;
        let z = self.observed_score_projection(row);
        let mut eta =
            eval_coeff_jet_at(&cell_coeff_jets(coefficients, &fixed, g, &ab, &du), z);
        eta = eta.with_value(eta.value() + point.o_infl);
        if let Some(axis) = primary.infl {
            // The absorbed influence shifts the index and nothing else (gam#461).
            eta = eta.add(&du[axis]);
        }
        let chi = eval_coeff_jet_at(&cell_chi_poly_jets(&fixed, g, &ab, &du), z);
        let density = match density {
            Some(powers) => Taylor::substitute(&powers, &da, ORDER),
            None => da.constant_like(1.0),
        };
        Ok(TimepointExpansion { eta, chi, density })
    }

    /// The derivatives of row `row`'s negative log-likelihood through order `ORDER` in its
    /// primaries, at the fit's current states and the marginal indices `q`.
    pub(crate) fn flex_row_derivatives<const ORDER: usize>(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        primary: &FlexPrimarySlices,
        q: [f64; 3],
    ) -> Result<FlexRowDerivatives, String> {
        let point = FlexRowPoint {
            q,
            slope: block_states[2].eta[row],
            beta_h: self.flex_score_beta(block_states)?,
            beta_w: self.flex_link_beta(block_states)?,
            o_infl: self.influence_index_offset(row, block_states)?,
        };
        self.flex_row_derivatives_at::<ORDER>(row, primary, &point)
    }

    /// [`Self::flex_row_derivatives`] at an explicit point.
    pub(crate) fn flex_row_derivatives_at<const ORDER: usize>(
        &self,
        row: usize,
        primary: &FlexPrimarySlices,
        point: &FlexRowPoint<'_>,
    ) -> Result<FlexRowDerivatives, String> {
        self.ensure_scalar_flex_exact_score_geometry("flex_row_derivatives")?;
        let [_, q1, qd1] = point.q;
        if survival_derivative_guard_violated(qd1, self.derivative_guard) {
            return Err(SurvivalMarginalSlopeError::MonotonicityViolation {
                reason: format!(
                    "survival marginal-slope monotonicity violated at row {row}: qd1={qd1:.3e} < guard={:.3e}",
                    self.derivative_guard
                ),
            }
            .into());
        }
        let p = primary.total;
        let shared = self.taylor_layout.through(ORDER, p)?;
        let layout: &TaylorLayout = &shared;
        let (weight, event) = (self.weights[row], self.event[row]);
        let entry_weight = self.entry_weight(row);
        // A row that enters at the time origin has no entry factor (gam#2336).
        let eta0 = if entry_weight == 0.0 {
            Taylor::constant(layout, p, 0.0)
        } else {
            let slot = SurvivalInterceptSlotKind::Entry;
            self.flex_timepoint_expansion::<ORDER>(layout, row, primary, point, slot, false)?.eta
        };
        let slot = SurvivalInterceptSlotKind::Exit;
        let is_event = weight * event != 0.0;
        let exit =
            self.flex_timepoint_expansion::<ORDER>(layout, row, primary, point, slot, is_event)?;
        if !exit.chi.value().is_finite() || exit.chi.value() <= 0.0 {
            return Err(SurvivalMarginalSlopeError::NumericalFailure {
                reason: format!(
                    "survival marginal-slope row {row} produced non-positive observed chi1={:.3e}",
                    exit.chi.value()
                ),
            }
            .into());
        }
        let nll = flex_row_nll(
            &eta0,
            &exit.eta,
            &exit.chi,
            &exit.density,
            &Taylor::variable(layout, p, primary.q1, q1),
            &Taylor::variable(layout, p, primary.qd1, qd1),
            surv_stack(eta0.value())?,
            surv_stack(exit.eta.value())?,
            weight,
            entry_weight,
            event,
        );
        let constant = weight * event * std::f64::consts::TAU.ln();
        Ok(FlexRowDerivatives::new(
            &shared,
            &nll.with_value(nll.value() + constant),
        ))
    }

    /// A flexible row's value, primary gradient and primary Hessian.
    pub(crate) fn compute_row_flex_primary_gradient_hessian_exact(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        q: &SurvivalMarginalSlopeDynamicRow,
        primary: &FlexPrimarySlices,
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        let row =
            self.flex_row_derivatives::<2>(row, block_states, primary, [q.q0, q.q1, q.qd1])?;
        Ok((row.value(), row.gradient(), row.hessian()))
    }

    /// `ℓ³[dir]` of a flexible row: `Σ_c ℓ_abc dir_c`.
    pub(crate) fn row_flex_primary_third_contracted_exact(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        dir: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        let q = self.row_dynamic_q_values(row, block_states)?;
        let primary = flex_primary_slices(self);
        let row = self.flex_row_derivatives::<3>(row, block_states, &primary, [q.q0, q.q1, q.qd1])?;
        Ok(row.third(dir))
    }

    /// `ℓ⁴[u, v]` of a flexible row: `Σ_cd ℓ_abcd u_c v_d`.
    pub(crate) fn row_flex_primary_fourth_contracted_exact(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        dir_u: &Array1<f64>,
        dir_v: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        let q = self.row_dynamic_q_values(row, block_states)?;
        let primary = flex_primary_slices(self);
        let row = self.flex_row_derivatives::<4>(row, block_states, &primary, [q.q0, q.q1, q.qd1])?;
        Ok(row.fourth(dir_u, dir_v))
    }
}
