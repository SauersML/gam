use super::*;

use super::channel_rows::Tied;
use super::family_solver::hessian_along;
use super::wiggle_row::{Bend, EXIT_ORDERS, LINK_WIGGLE, LOCATION, TIME_WIGGLE};
use crate::gamlss::channel_rows::ChannelRow;
use gam_math::jet_scalar::{JetScalar, Order2AtomChannels};
use gam_row_macros::{row_atom, row_program};
use gam_problem::row_reduction::{
    ARROW_ROW_CHUNK, arrow_row_chunk_count, par_reduce_rows,
};
use gam_solve::inference::alo::AloRowGeometry;

/// Render a shared barrier-step refusal into the location-scale error
/// vocabulary, preserving the distinction the shared rule draws: a width
/// disagreement is a dimension fault, everything else is a statement about the
/// constraint geometry at the current iterate.
fn map_barrier_step_error(
    block: &str,
    error: gam_problem::ContractFeasibleStepError,
) -> String {
    let reason = format!("survival location-scale {block} step: {error}");
    match error {
        gam_problem::ContractFeasibleStepError::Dimension { .. } => {
            SurvivalLocationScaleError::DimensionMismatch { reason }.into()
        }
        _ => SurvivalLocationScaleError::ConstraintViolation { reason }.into(),
    }
}

/// Build the row predictor state with possibly distinct entry/exit
/// evaluations of threshold and sigma.
///
/// `h0` and `h1` are the time transform's scaled shares of the residuals
/// (`hs_*` in [`SurvivalDynamicGeometry`]). `d_raw` and `qdot1` are the time
/// transform's and the location channel's shares of the unscaled event
/// Jacobian `ĝ` (`time_rate_exit` and `qdot_exit`), and `log_rate_scale` is
/// `−eta_ls` at exit. `entry_active` is false for a row entering at the origin,
/// which carries no `S(entry)` factor. For time-invariant blocks, the caller
/// passes the same value for both entry and exit.
#[inline]
pub(crate) fn survival_predictor_state(
    h0: f64,
    h1: f64,
    d_raw: f64,
    q0: f64,
    q1: f64,
    qdot1: f64,
    log_rate_scale: f64,
    entry_active: bool,
) -> SurvivalPredictorState {
    let g_diff = compensated_difference(d_raw, -qdot1);
    SurvivalPredictorState {
        h0,
        h1,
        g: g_diff.value,
        q0,
        q1,
        g_roundoff_slack: g_diff.roundoff_slack,
        g_operand_scale: g_diff.operand_scale,
        log_rate_scale,
        entry_active,
    }
}

/// Number of linear-predictor primary channels for the survival
/// location-scale row kernel (non-wiggle configurations).
///
/// The row likelihood `ell = w[d(log f(u1)+log g) + (1-d)log S(u1) - log S(u0)]`
/// depends on three indices: the standardized residuals
/// `u = (h − eta_t)·exp(-eta_ls)` at entry and exit, and their time derivative
/// `du1/dt = exp(-eta_ls)·g` at exit, with `g = ḣ − eta_t' − (h − eta_t)·eta_ls'`
/// the event Jacobian with the scale factored out. The scale divides the whole
/// residual, time transform included, so `log(du1/dt) = log g − eta_ls` carries
/// the `−eta_ls` Jacobian that identifies σ(x) (#2695). That term is linear in a
/// primary, so the index `g` itself never sees the scale and its log stack stays
/// representable however extreme `exp(-eta_ls)` is. We make the model's linear
/// predictors the primary space so the row Jacobian is fixed (the `RowKernel`
/// framework requires this), and fold the nonlinear scale map into the per-row
/// kernel. The nine channels are:
///
/// | idx | predictor       | design                              | feeds |
/// |-----|-----------------|-------------------------------------|-------|
/// | 0   | h0  (time entry)| `time_jac_entry`                    | u0    |
/// | 1   | h1  (time exit) | `time_jac_exit`                     | u1, g |
/// | 2   | d_raw (time dot)| `time_jac_deriv`                    | g     |
/// | 3   | eta_t_exit      | `x_threshold`                       | u1, g |
/// | 4   | eta_t_entry     | `x_threshold_entry` (or threshold)  | u0    |
/// | 5   | eta_t_deriv     | `x_threshold_deriv` (or none)       | g     |
/// | 6   | eta_ls_exit     | `x_log_sigma`                       | u1, log-scale term |
/// | 7   | eta_ls_entry    | `x_log_sigma_entry` (or log_sigma)  | u0    |
/// | 8   | eta_ls_deriv    | `x_log_sigma_deriv` (or none)       | g     |
///
/// `H[a][b] = -Σ_i (ell_ii·D_i[a]·D_i[b] + ell_i·D2_i[a][b])` is lowered by
/// [`SurvivalLocationScaleFamily::survival_ls_coefficient_hessian`] through the
/// 24 structurally live upper-triangle pairs; the linear log-scale term has no
/// curvature. Indices `i ∈ {u0,u1,g}` are functionally independent, so the
/// index-space derivative tensors are diagonal.
pub(crate) const SLS_ROW_K: usize = 9;
const SLS_U0_AXES: [usize; 3] = [0, 4, 7];
const SLS_U1_AXES: [usize; 3] = [1, 3, 6];
const SLS_G_AXES: [usize; 5] = [1, 2, 3, 5, 8];

/// `RowKernel<9>` adapter for the survival location-scale joint likelihood
/// (non-wiggle path). Holds the per-β quantities already computed by
/// [`SurvivalLocationScaleFamily::build_dynamic_geometry`]; every trait method
/// is a pure repackaging of those scalars into linear-predictor primary space,
/// so every coefficient-space target consumes the same row program by construction.
pub(crate) struct SurvivalLsRowKernel<'a> {
    pub(crate) family: &'a SurvivalLocationScaleFamily,
    pub(crate) dynamic: &'a SurvivalDynamicGeometry,
    pub(crate) deriv_log_scale: f64,
    /// Joint block offsets `[0, p_time, p_time+p_thr, p_total]` (3 blocks).
    pub(crate) offsets: Vec<usize>,
}

impl SurvivalLsRowKernel<'_> {
    /// Resolve the design for a threshold/log-sigma channel, falling back to the
    /// exit design when the entry/derivative variant is absent (time-invariant).
    #[inline]
    pub(crate) fn entry_design<'b>(
        opt: &'b Option<DesignMatrix>,
        fallback: &'b DesignMatrix,
    ) -> &'b DesignMatrix {
        opt.as_ref().unwrap_or(fallback)
    }

    /// Per-row dense design row for each channel within its coefficient block:
    /// returns `(block_index, row_vector)` for channels `0..9`. Used by the
    /// pullback / diagonal assembly. Channels with an absent derivative design
    /// (time-invariant derivative channels) return `None` and contribute
    /// nothing.
    pub(crate) fn channel_block(&self, ch: usize) -> Option<usize> {
        match ch {
            0 | 1 | 2 => Some(Self::THRESHOLD_BLOCK_TIME),
            3 | 4 | 5 => Some(Self::THRESHOLD_BLOCK_THR),
            6 | 7 | 8 => Some(Self::THRESHOLD_BLOCK_LS),
            _ => None,
        }
    }
    pub(crate) const THRESHOLD_BLOCK_TIME: usize = 0;
    pub(crate) const THRESHOLD_BLOCK_THR: usize = 1;
    pub(crate) const THRESHOLD_BLOCK_LS: usize = 2;

    /// Dense per-row design vector for `channel` (length = its block width), or
    /// `None` when the channel's design is absent (time-invariant deriv channel,
    /// which carries no coefficients of its own).
    pub(crate) fn channel_row(&self, ch: usize, row: usize) -> Option<Array1<f64>> {
        let fam = self.family;
        match ch {
            0 => Some(self.dynamic.time_jac_entry.row(row).to_owned()),
            1 => Some(self.dynamic.time_jac_exit.row(row).to_owned()),
            2 => Some(self.dynamic.time_jac_deriv.row(row).to_owned()),
            3 => Some(design_dense_row(&fam.x_threshold, row)),
            4 => Some(design_dense_row(
                Self::entry_design(&fam.x_threshold_entry, &fam.x_threshold),
                row,
            )),
            5 => fam
                .x_threshold_deriv
                .as_ref()
                .map(|d| design_dense_row(d, row)),
            6 => Some(design_dense_row(&fam.x_log_sigma, row)),
            7 => Some(design_dense_row(
                Self::entry_design(&fam.x_log_sigma_entry, &fam.x_log_sigma),
                row,
            )),
            8 => fam
                .x_log_sigma_deriv
                .as_ref()
                .map(|d| design_dense_row(d, row)),
            _ => None,
        }
    }

    /// `(coefficient offset, dense design row)` of each of the nine primary channels; `None` for a
    /// time-invariant derivative channel (5, 8), whose design is absent.
    fn cached_channel_rows(&self, row: usize) -> Vec<Option<(usize, Array1<f64>)>> {
        (0..SLS_ROW_K)
            .map(|ch| {
                let block = self.channel_block(ch)?;
                Some((self.offsets[block], self.channel_row(ch, row)?))
            })
            .collect()
    }

    /// `⟨H²dot[u, e_a], K_b⟩` for every direction `u`, axis `a` and symmetric kernel `K_b`,
    /// without forming any axis matrix: `consume(index, contractions)` receives the `p × p`
    /// matrix `contractions[[a, b]]` for `directions[index]`.
    ///
    /// Per row, `H²dot[u, e_a] = Σ_{x,y} T4[J·u, J·e_a]_{xy} r_x r_yᵀ` over the channel design
    /// rows `r_x`, so its kernel contraction is `Σ_{x,y} T4[J·u, J·e_a]_{xy} w^b_{xy}` with
    /// `w^b_{xy} = r_xᵀ K_b r_y`. The fourth contraction is linear in `J·e_a = Σ_c r_c[a]·e_c`,
    /// so each row forms the nine `T4[J·u, e_c]` once per direction and scatters
    /// `⟨T4[J·u, e_c], w^b⟩` through the channel rows `r_c`. The kernel products `w^b` do not
    /// depend on the direction and are formed once per row for the whole batch. Rows reduce in
    /// `ARROW_ROW_CHUNK` tiles combined in tile order; a row without an exact kernel
    /// (non-positive weight) contributes nothing, as in the per-axis fold.
    pub(crate) fn second_directional_axis_contractions_each(
        &self,
        directions: &[Array1<f64>],
        kernels: &[Array2<f64>],
        consume: &mut dyn FnMut(usize, Array2<f64>) -> Result<(), String>,
    ) -> Result<(), String> {
        let p = crate::row_kernel::RowKernel::<SLS_ROW_K>::n_coefficients(self);
        if kernels.len() != p || kernels.iter().any(|kernel| kernel.dim() != (p, p)) {
            return Err(format!(
                "survival location-scale axis contractions: expected {p} kernels of shape \
                 ({p}, {p}), got {}",
                kernels.len(),
            ));
        }
        let direction_slices = directions
            .iter()
            .map(|direction| {
                direction.as_slice().filter(|slice| slice.len() == p).ok_or_else(|| {
                    format!(
                        "survival location-scale axis contractions: a direction is not a \
                         contiguous vector of length {p}"
                    )
                })
            })
            .collect::<Result<Vec<&[f64]>, String>>()?;
        let n = gam_math::jet_tower::RowProgram::n_rows(self);
        let count = directions.len();
        let tiles = (0..arrow_row_chunk_count(n))
            .into_par_iter()
            .map(|chunk_idx| -> Result<Vec<Array2<f64>>, String> {
                let start = chunk_idx * ARROW_ROW_CHUNK;
                let end = (start + ARROW_ROW_CHUNK).min(n);
                let mut totals = vec![Array2::<f64>::zeros((p, p)); count];
                let mut kernel_times_row = vec![0.0_f64; p];
                for row in start..end {
                    let Some((primary, exact)) = self.row_nll_inputs_opt(row)? else {
                        continue;
                    };
                    let chans = self.cached_channel_rows(row);
                    let weights: Vec<[[f64; SLS_ROW_K]; SLS_ROW_K]> = kernels
                        .iter()
                        .map(|kernel| {
                            let mut w = [[0.0_f64; SLS_ROW_K]; SLS_ROW_K];
                            for (y, slot_y) in chans.iter().enumerate() {
                                let Some((off_y, row_y)) = slot_y.as_ref() else {
                                    continue;
                                };
                                for (i, value) in kernel_times_row.iter_mut().enumerate() {
                                    *value = row_y
                                        .iter()
                                        .enumerate()
                                        .map(|(ib, &entry)| kernel[[i, off_y + ib]] * entry)
                                        .sum();
                                }
                                for (x, slot_x) in chans.iter().enumerate() {
                                    let Some((off_x, row_x)) = slot_x.as_ref() else {
                                        continue;
                                    };
                                    w[x][y] = row_x
                                        .iter()
                                        .enumerate()
                                        .map(|(ia, &entry)| entry * kernel_times_row[off_x + ia])
                                        .sum();
                                }
                            }
                            w
                        })
                        .collect();
                    for (index, direction) in direction_slices.iter().enumerate() {
                        let direction_u = crate::row_kernel::RowKernel::<SLS_ROW_K>::jacobian_action(
                            self, row, direction,
                        );
                        let total = &mut totals[index];
                        for (c, slot_c) in chans.iter().enumerate() {
                            let Some((off_c, row_c)) = slot_c.as_ref() else {
                                continue;
                            };
                            let mut unit = [0.0_f64; SLS_ROW_K];
                            unit[c] = 1.0;
                            let fourth =
                                sls_row_fourth_generated(&primary, &exact, &direction_u, &unit);
                            for (b, w) in weights.iter().enumerate() {
                                let mut value = 0.0_f64;
                                for x in 0..SLS_ROW_K {
                                    for y in 0..SLS_ROW_K {
                                        value += fourth[x][y] * w[x][y];
                                    }
                                }
                                if value == 0.0 {
                                    continue;
                                }
                                for (ia, &entry) in row_c.iter().enumerate() {
                                    total[[off_c + ia, b]] += entry * value;
                                }
                            }
                        }
                    }
                }
                Ok(totals)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut totals = vec![Array2::<f64>::zeros((p, p)); count];
        for tile in tiles {
            for (total, part) in totals.iter_mut().zip(tile) {
                *total += &part;
            }
        }
        for (index, total) in totals.into_iter().enumerate() {
            consume(index, total)?;
        }
        Ok(())
    }

    /// `vec(sym(Uᵀ I'[e_a] U))` for every coefficient axis `a` and a Jeffreys basis `U`
    /// (`p × r`), row-major, without forming any axis matrix.
    ///
    /// Per row, `I'[e_a] = Σ_{x,y} T3[J·e_a]_{xy} r_x r_yᵀ` over the channel design rows `r_x`,
    /// and `J·e_a = Σ_c r_c[a]·e_c`, so with `g_x = Uᵀ r_x`
    ///
    /// ```text
    ///   Uᵀ I'[e_a] U = Σ_row Σ_c r_c[a] · M_c,   M_c = Σ_{x,y} T3[e_c]_{xy} g_x g_yᵀ .
    /// ```
    ///
    /// Each row forms its nine `T3[e_c]` and projects its channel rows onto
    /// `U` once. Each channel then scatters its `M_c` rows through one design product per
    /// `ARROW_ROW_CHUNK` tile, and tiles combine in tile order. That is `K·p_b·r + K²·r + K·r²`
    /// row work per channel plus one `n × r²` product, against the dense route's `p` axis
    /// pullbacks of `K²·p_b²` per row (#2668). A row without an exact kernel (non-positive
    /// weight) contributes nothing, as in the per-axis fold.
    pub(crate) fn directional_derivative_rotated_all_axes(
        &self,
        basis: ndarray::ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        let p = crate::row_kernel::RowKernel::<SLS_ROW_K>::n_coefficients(self);
        let (basis_rows, r) = basis.dim();
        if basis_rows != p {
            return Err(format!(
                "survival location-scale rotated axis rows: the basis has {basis_rows} rows for \
                 {p} coefficients"
            ));
        }
        let squared = r * r;
        let n = gam_math::jet_tower::RowProgram::n_rows(self);
        let tiles = (0..arrow_row_chunk_count(n))
            .into_par_iter()
            .map(|chunk_idx| -> Result<Array2<f64>, String> {
                let start = chunk_idx * ARROW_ROW_CHUNK;
                let end = (start + ARROW_ROW_CHUNK).min(n);
                let len = end - start;
                let stride = SLS_ROW_K * r;
                let mut chans = Vec::with_capacity(len);
                let mut thirds = vec![[[[0.0_f64; SLS_ROW_K]; SLS_ROW_K]; SLS_ROW_K]; len];
                let mut projected = vec![0.0_f64; len * stride];
                for row in start..end {
                    let local = row - start;
                    let row_chans = self.cached_channel_rows(row);
                    if let Some((primary, exact)) = self.row_nll_inputs_opt(row)? {
                        let g = &mut projected[local * stride..(local + 1) * stride];
                        for (c, slot) in row_chans.iter().enumerate() {
                            let Some((off_c, row_c)) = slot.as_ref() else {
                                continue;
                            };
                            let mut unit = [0.0_f64; SLS_ROW_K];
                            unit[c] = 1.0;
                            thirds[local][c] = sls_row_third_generated(&primary, &exact, &unit);
                            let g_c = &mut g[c * r..(c + 1) * r];
                            for (ib, &entry) in row_c.iter().enumerate() {
                                if entry == 0.0 {
                                    continue;
                                }
                                for (value, &u) in g_c.iter_mut().zip(basis.row(off_c + ib).iter())
                                {
                                    *value += entry * u;
                                }
                            }
                        }
                    }
                    chans.push(row_chans);
                }
                let mut total = Array2::<f64>::zeros((p, squared));
                let mut half_product = vec![0.0_f64; r];
                for c in 0..SLS_ROW_K {
                    let Some(block) = self.channel_block(c) else {
                        continue;
                    };
                    if chans.iter().all(|row_chans| row_chans[c].is_none()) {
                        continue;
                    }
                    let offset = self.offsets[block];
                    let width = self.offsets[block + 1] - offset;
                    let mut design = Array2::<f64>::zeros((len, width));
                    let mut weighted = Array2::<f64>::zeros((len, squared));
                    let weighted_values = weighted
                        .as_slice_mut()
                        .expect("row-weighted basis products are contiguous");
                    for (local, row_chans) in chans.iter().enumerate() {
                        let Some(row_c) = row_chans[c].as_ref().map(|slot| &slot.1) else {
                            continue;
                        };
                        if row_c.len() != width {
                            return Err(format!(
                                "survival location-scale rotated axis rows: channel {c} has a \
                                 design row of width {} in a block of width {width}",
                                row_c.len()
                            ));
                        }
                        design.row_mut(local).assign(row_c);
                        let third = &thirds[local][c];
                        let g = &projected[local * stride..(local + 1) * stride];
                        let output = &mut weighted_values[local * squared..(local + 1) * squared];
                        for x in 0..SLS_ROW_K {
                            half_product.fill(0.0);
                            for y in 0..SLS_ROW_K {
                                let entry = third[x][y];
                                if entry == 0.0 {
                                    continue;
                                }
                                for (value, &g_y) in half_product.iter_mut().zip(&g[y * r..(y + 1) * r])
                                {
                                    *value += entry * g_y;
                                }
                            }
                            for s in 0..r {
                                let g_xs = g[x * r + s];
                                if g_xs == 0.0 {
                                    continue;
                                }
                                for (value, &h_t) in
                                    output[s * r..(s + 1) * r].iter_mut().zip(&half_product)
                                {
                                    *value += g_xs * h_t;
                                }
                            }
                        }
                    }
                    let moments = fast_atb_with_parallelism(&design, &weighted, faer::Par::Seq);
                    let mut target = total.slice_mut(s![offset..offset + width, ..]);
                    target += &moments;
                }
                Ok(total)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut rows = Array2::<f64>::zeros((p, squared));
        for tile in tiles {
            rows += &tile;
        }
        if squared > 0 {
            let values = rows
                .as_slice_mut()
                .expect("rotated axis rows are contiguous");
            for axis in values.chunks_exact_mut(squared) {
                for s in 0..r {
                    for t in (s + 1)..r {
                        let average = 0.5 * (axis[s * r + t] + axis[t * r + s]);
                        axis[s * r + t] = average;
                        axis[t * r + s] = average;
                    }
                }
            }
        }
        Ok(rows)
    }

    /// `Σ_i J_iᵀ C_i(J_i e_a) J_i` for every coefficient axis `a`, with
    /// `C_i = contract(primary, kernel, fixed(i), ·)`.
    ///
    /// Only the direction depends on the axis. The row's exact kernel (exp, log and log-Φ
    /// ladders) and its channel rows are built once and serve every axis.
    ///
    /// Matrix `a` equals the sweep of [`crate::row_kernel`] along `e_a` bit for bit: the same
    /// contraction, pullback order and reduction. A row without an exact kernel
    /// (non-positive weight) adds nothing.
    fn pullback_every_axis<T: Send + Sync>(
        &self,
        fixed: impl Fn(usize) -> T + Sync,
        contract: impl Fn(
            &[f64; SLS_ROW_K],
            &SurvivalExactRowKernel,
            &T,
            &[f64; SLS_ROW_K],
        ) -> [[f64; SLS_ROW_K]; SLS_ROW_K]
        + Sync,
    ) -> Result<Vec<Array2<f64>>, String> {
        let p = crate::row_kernel::RowKernel::<SLS_ROW_K>::n_coefficients(self);
        let n = gam_math::jet_tower::RowProgram::n_rows(self);
        let inputs = (0..n)
            .into_par_iter()
            .map(|row| {
                let inputs = self.row_nll_inputs_opt(row)?;
                Ok(inputs.map(|(primary, kernel)| (primary, kernel, fixed(row))))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let channels = (0..n)
            .into_par_iter()
            .map(|row| self.cached_channel_rows(row))
            .collect::<Vec<_>>();
        Ok((0..p)
            .into_par_iter()
            .map(|a| {
                gam_problem::with_nested_parallel(|| {
                    par_reduce_rows(
                        n,
                        || Array2::<f64>::zeros((p, p)),
                        |mut acc, row| {
                            let Some((primary, kernel, fixed)) = inputs[row].as_ref() else {
                                return acc;
                            };
                            let axis = axis_direction_from_channel_cache(&channels[row], a);
                            let h = contract(primary, kernel, fixed, &axis);
                            add_channel_pullback(&channels[row], |x, y| h[x][y], &mut acc);
                            acc
                        },
                        |left, right| left + right,
                    )
                })
            })
            .collect())
    }

    pub(crate) fn row_primary_values(&self, row: usize) -> [f64; SLS_ROW_K] {
        let inv_sigma_exit = self.dynamic.inv_sigma_exit[row];
        let eta_t_exit = -self.dynamic.q_base_exit[row] / inv_sigma_exit;
        [
            self.dynamic.h_entry[row],
            self.dynamic.h_exit[row],
            self.dynamic.hdot_exit[row],
            eta_t_exit,
            -self.dynamic.q_base_entry[row] / self.dynamic.inv_sigma_entry[row],
            self.dynamic.eta_t_deriv_exit[row],
            self.dynamic.eta_ls_exit[row],
            self.dynamic.eta_ls_entry[row],
            self.dynamic.eta_ls_deriv_exit[row],
        ]
    }

    /// The row's exact f64 derivative-stack kernel and the nine primary values
    /// `p`: what every lowering of [`sls_row_program`] reads. The kernel carries the
    /// factor `exp(−deriv_log_scale)` in every part, so every derivative of the row does.
    ///
    /// Returns `Ok(None)` for rows whose observation weight is non-positive:
    /// such a row carries no likelihood term, and every consumer treats it as a
    /// structural zero. A positive-weight row whose exact derivatives cannot be
    /// represented is an error, never a zero contribution.
    pub(crate) fn row_nll_inputs_opt(
        &self,
        row: usize,
    ) -> Result<Option<([f64; SLS_ROW_K], SurvivalExactRowKernel)>, String> {
        let p = self.row_primary_values(row);
        let state = self.family.row_predictor_state_at(self.dynamic, row);
        let kernel = self.family.exact_row_kernel(row, state)?;
        Ok(kernel.map(|kernel| (p, kernel.scaled((-self.deriv_log_scale).exp()))))
    }
}

row_atom! {
    fn sls_index [generic, order2](h, eta_t, eta_ls) {
        (h - eta_t) * exp(-eta_ls)
    }
}

row_atom! {
    fn sls_event_rate [generic, order2](
        h,
        hdot,
        eta_t,
        eta_t_deriv,
        eta_ls_deriv
    ) {
        hdot - eta_t_deriv - (h - eta_t) * eta_ls_deriv
    }
}

#[inline(always)]
fn sls_program_exp_stack(value: f64) -> [f64; 5] {
    let exp = value.exp();
    [exp; 5]
}

#[inline(always)]
fn sls_program_exp_stack_fifth(value: f64) -> [f64; 6] {
    let exp = value.exp();
    [exp; 6]
}

// The survival location-scale row's negative log-likelihood, written once. Its value, its
// gradient and Hessian and its contracted third, fourth and fifth derivatives are all
// emitted from this expression.
//
// The nine primary channels are `(h_entry, h_exit, hdot_exit, eta_t_exit,
// eta_t_entry, eta_t_deriv, eta_ls_exit, eta_ls_entry, eta_ls_deriv)` — see
// [`SurvivalLsRowKernel::row_primary_values`]. From them the survival index
// quantities are
//   `u0 = (h_entry − eta_t_entry)·e^{−eta_ls_entry}`  (entry / left-truncation),
//   `u1 = (h_exit  − eta_t_exit) ·e^{−eta_ls_exit}`   (exit),
//   `g  = hdot_exit − eta_t_deriv − (h_exit − eta_t_exit)·eta_ls_deriv`,
// where the event log-density's Jacobian `du1/dt` is `e^{−eta_ls_exit}·g`. The row's part
// in each index ([`SurvivalExactRowKernel`]) is composed with it.
row_program! {
    fn sls_row_program(
        h0,
        h1,
        hdot,
        eta_t_exit,
        eta_t_entry,
        eta_t_deriv,
        eta_ls_exit,
        eta_ls_entry,
        eta_ls_deriv;
        u0_value,
        u0_first,
        u0_second,
        u0_third,
        u0_fourth,
        u0_fifth,
        u1_value,
        u1_first,
        u1_second,
        u1_third,
        u1_fourth,
        u1_fifth,
        g_value,
        g_first,
        g_second,
        g_third,
        g_fourth,
        g_fifth,
        g_log_scale
    )
    emit [generic, order2, third, fourth, fifth_contracted];
    leaves {
        exponential => sls_program_exp_stack => sls_program_exp_stack_cuda => sls_program_exp_stack_fifth,
        // Each residual-distribution stack (`logS`, `logφ`, `log g`) is
        // supplied: the kernel builder evaluated it at the point the program
        // recomputes from the same parameters (`u0 = (h0 − η_t)·e^{−η_ls}`,
        // likewise `u1`, `g`), and an inactive slot never reaches the compose. The sixth
        // entry is read only by the fifth-order surface; every lower order
        // is called with it zero (#2677).
        outer => supplied,
    }
    witnesses [];
    {
        let neg_eta_ls_entry = neg(eta_ls_entry);
        let inv_sigma_entry = compose(exponential, neg_eta_ls_entry);
        let u0 = mul(add(h0, neg(eta_t_entry)), inv_sigma_entry);

        let neg_eta_ls_exit = neg(eta_ls_exit);
        let inv_sigma_exit = compose(exponential, neg_eta_ls_exit);
        let residual_exit = add(h1, neg(eta_t_exit));
        let u1 = mul(residual_exit, inv_sigma_exit);
        // `du1/dt = e^{−η_ls}·g`: the log stack is taken at `g`, and the scale's
        // `−η_ls` enters the event log-density as the linear `g_log_scale` term.
        let g = add(add(hdot, neg(eta_t_deriv)), neg(mul(residual_exit, eta_ls_deriv)));

        let mut nll = zero();
        if (u0_value != 0.0 || u0_first != 0.0 || u0_second != 0.0 || u0_third != 0.0 || u0_fourth != 0.0 || u0_fifth != 0.0) {
            nll = compose(
                outer,
                u0,
                u0_value,
                u0_first,
                u0_second,
                u0_third,
                u0_fourth,
                u0_fifth
            );
        }
        if (u1_value != 0.0 || u1_first != 0.0 || u1_second != 0.0 || u1_third != 0.0 || u1_fourth != 0.0 || u1_fifth != 0.0) {
            nll = add(
                nll,
                compose(
                    outer,
                    u1,
                    u1_value,
                    u1_first,
                    u1_second,
                    u1_third,
                    u1_fourth,
                    u1_fifth
                )
            );
        }
        if (g_value != 0.0 || g_first != 0.0 || g_second != 0.0 || g_third != 0.0 || g_fourth != 0.0 || g_fifth != 0.0) {
            nll = add(
                nll,
                compose(
                    outer,
                    g,
                    g_value,
                    g_first,
                    g_second,
                    g_third,
                    g_fourth,
                    g_fifth
                )
            );
        }
        if (g_log_scale != 0.0) {
            nll = add(nll, scale(eta_ls_exit, g_log_scale));
        }
        return nll;
    }
}

/// Call a lowering of [`sls_row_program`] with a row's primaries, its parts through the
/// derivative that the lowering reads, and the directions it is contracted with. The parts'
/// higher entries go in as literal zeros, which the compiler folds out of the program's
/// tests for an absent part.
macro_rules! on_row {
    ($lowering:ident through 2, $($rest:tt)*) => {
        on_row!(@ $lowering, [0 1 2], [0.0 0.0 0.0], $($rest)*)
    };
    ($lowering:ident through 4, $($rest:tt)*) => {
        on_row!(@ $lowering, [0 1 2 3 4], [0.0], $($rest)*)
    };
    ($lowering:ident through 5, $($rest:tt)*) => {
        on_row!(@ $lowering, [0 1 2 3 4 5], [], $($rest)*)
    };
    (@ $lowering:ident, [$($order:tt)*], [$($unread:tt)*], $primary:expr, $kernel:expr
        $(, $direction:expr)*) => {{
        let [h0, h1, hdot, eta_t1, eta_t0, eta_td, eta_ls1, eta_ls0, eta_lsd] = $primary;
        let SurvivalExactRowKernel { u0, u1, g, log_scale, .. } = $kernel;
        $lowering(
            h0, h1, hdot, eta_t1, eta_t0, eta_td, eta_ls1, eta_ls0, eta_lsd,
            $(u0[$order],)* $($unread,)*
            $(u1[$order],)* $($unread,)*
            $(g[$order],)* $($unread,)*
            *log_scale,
            $($direction,)*
        )
    }};
}

#[inline(always)]
pub(crate) fn sls_row_nll<S: JetScalar<SLS_ROW_K>>(
    vars: &[S; SLS_ROW_K],
    kernel: &SurvivalExactRowKernel,
) -> S {
    let (nll, []) = on_row!(sls_row_program through 4, vars, kernel);
    nll
}

#[inline(always)]
pub(crate) fn sls_row_vgh_generated(
    primary: &[f64; SLS_ROW_K],
    kernel: &SurvivalExactRowKernel,
) -> (f64, [f64; SLS_ROW_K], [[f64; SLS_ROW_K]; SLS_ROW_K]) {
    let (value, gradient, hessian, []) =
        on_row!(sls_row_program_order2 through 2, *primary, kernel);
    (value, gradient, hessian)
}

/// `Σ_c ℓ_{abc} d_c`.
#[inline(always)]
pub(crate) fn sls_row_third_generated(
    primary: &[f64; SLS_ROW_K],
    kernel: &SurvivalExactRowKernel,
    direction: &[f64; SLS_ROW_K],
) -> [[f64; SLS_ROW_K]; SLS_ROW_K] {
    on_row!(sls_row_program_third_contracted through 4, *primary, kernel, direction)
}

/// `Σ_{cd} ℓ_{abcd} u_c v_d`.
#[inline(always)]
pub(crate) fn sls_row_fourth_generated(
    primary: &[f64; SLS_ROW_K],
    kernel: &SurvivalExactRowKernel,
    direction_u: &[f64; SLS_ROW_K],
    direction_v: &[f64; SLS_ROW_K],
) -> [[f64; SLS_ROW_K]; SLS_ROW_K] {
    on_row!(
        sls_row_program_fourth_contracted through 4,
        *primary, kernel, direction_u, direction_v
    )
}

/// `Σ_{cde} ℓ_{abcde} u_c v_d w_e` (#2677).
#[inline(always)]
pub(crate) fn sls_row_fifth_generated(
    primary: &[f64; SLS_ROW_K],
    kernel: &SurvivalExactRowKernel,
    direction_u: &[f64; SLS_ROW_K],
    direction_v: &[f64; SLS_ROW_K],
    direction_w: &[f64; SLS_ROW_K],
) -> [[f64; SLS_ROW_K]; SLS_ROW_K] {
    on_row!(
        sls_row_program_fifth_contracted through 5,
        *primary, kernel, direction_u, direction_v, direction_w
    )
}

/// Hessian-only lowering of the index atoms. Only the 24 structurally live upper-triangle
/// channels exist in the output; no 9×9 primary Hessian is materialized.
#[inline(always)]
fn add_composed_hessian_pairs<const N: usize, const H: usize, A: Order2AtomChannels<N>>(
    output: &mut [f64; SLS_HESSIAN_PAIRS.len()],
    atom: &A,
    axes: [usize; N],
    first: f64,
    second: f64,
    add: [bool; H],
) {
    assert!(H == N * (N + 1) / 2);
    let mut packed = 0;
    for local_row in 0..N {
        for local_column in local_row..N {
            let row = axes[local_row];
            let column = axes[local_column];
            let slot = SLS_HESSIAN_PAIR_SLOTS[row][column];
            let inner_live = A::HESSIAN_BITS & (1u128 << packed) != 0;
            let outer_live = A::GRADIENT_BITS & (1u128 << local_row) != 0
                && A::GRADIENT_BITS & (1u128 << local_column) != 0;
            let channel = if inner_live {
                let inner = first * atom.hessian_at(local_row, local_column);
                if outer_live {
                    inner + second * atom.gradient_at(local_row) * atom.gradient_at(local_column)
                } else {
                    inner
                }
            } else if outer_live {
                second * atom.gradient_at(local_row) * atom.gradient_at(local_column)
            } else {
                packed += 1;
                continue;
            };
            if add[packed] {
                output[slot] += channel;
            } else {
                output[slot] = channel;
            }
            packed += 1;
        }
    }
}

#[inline(always)]
fn sls_row_hessian_pairs_compiled(
    primary: &[f64; SLS_ROW_K],
    kernel: &SurvivalExactRowKernel,
) -> [f64; SLS_HESSIAN_PAIRS.len()] {
    let u0 = sls_index_order2(
        primary[SLS_U0_AXES[0]],
        primary[SLS_U0_AXES[1]],
        primary[SLS_U0_AXES[2]],
    );
    let u1 = sls_index_order2(
        primary[SLS_U1_AXES[0]],
        primary[SLS_U1_AXES[1]],
        primary[SLS_U1_AXES[2]],
    );
    let g = sls_event_rate_order2(
        primary[SLS_G_AXES[0]],
        primary[SLS_G_AXES[1]],
        primary[SLS_G_AXES[2]],
        primary[SLS_G_AXES[3]],
        primary[SLS_G_AXES[4]],
    );
    let mut output = [0.0; SLS_HESSIAN_PAIRS.len()];
    if !stack_is_exactly_zero(&kernel.u0) {
        let [_, first, second, ..] = kernel.u0;
        add_composed_hessian_pairs(&mut output, &u0, SLS_U0_AXES, first, second, [false; 6]);
    }
    if !stack_is_exactly_zero(&kernel.u1) {
        let [_, first, second, ..] = kernel.u1;
        add_composed_hessian_pairs(&mut output, &u1, SLS_U1_AXES, first, second, [false; 6]);
    }
    if !stack_is_exactly_zero(&kernel.g) {
        let [_, first, second, ..] = kernel.g;
        add_composed_hessian_pairs(
            &mut output,
            &g,
            SLS_G_AXES,
            first,
            second,
            // Upper triangle of the event rate's axes (h1, hdot, eta_t, eta_t',
            // eta_ls'): the pairs among (h1, eta_t) were written by `u1` and
            // accumulate; every other pair is first written here.
            [
                true, false, true, false, false, false, false, false, false, true, false, false,
                false, false, false,
            ],
        );
    }
    output
}

/// Materialize `X[row, :]` as a dense length-`ncols` vector (no sparse-aware
/// fast path — used only by the dense-Hessian / diagonal assembly, never the
/// hot matvec inner loop).
pub(crate) fn design_dense_row(d: &DesignMatrix, row: usize) -> Array1<f64> {
    let mut out = Array1::<f64>::zeros(d.ncols());
    d.axpy_row_into(row, 1.0, &mut out.view_mut())
        .expect("design_dense_row: ncols-sized buffer matches design width");
    out
}

/// Accumulate `alpha * jac[row, :]` into the coefficient slice `out` for a dense
/// time Jacobian (the survival time block is materialized densely as
/// `time_jac_*`, so it has no sparse axpy primitive).
#[inline]
pub(crate) fn axpy_dense_row_into(jac: &Array2<f64>, row: usize, alpha: f64, out: &mut [f64]) {
    if alpha == 0.0 {
        return;
    }
    let jr = jac.row(row);
    for (o, &j) in out.iter_mut().zip(jr.iter()) {
        *o += alpha * j;
    }
}

/// One saved monotone wiggle of a survival location-scale ALO row: its coefficients, and its
/// basis with three derivatives at the unwarped entry and exit index of that row.
///
/// The time wiggle bends the time transform, `h = h_base + B(h_base)·β` and
/// `ḣ = (1 + B′(h_base)·β)·ḣ_base`, the link wiggle the standardized residual. Both bend inside
/// the row program: the Jacobian after the bend alone omits the curvature that the bend has
/// itself. The factor `1 + B′·β` makes a Hessian read the third derivative at exit.
pub struct SurvivalLocationScaleAloWiggleInput<'a> {
    pub beta: &'a [f64],
    pub entry: [&'a [f64]; 4],
    pub exit: [&'a [f64]; 4],
}

impl SurvivalLocationScaleAloWiggleInput<'_> {
    /// Refuses a wiggle without coefficients, or with a basis row of another length.
    fn validate(&self, wiggle: &str) -> Result<(), String> {
        let dimension = self.beta.len();
        if dimension == 0 {
            return Err(format!("a survival location-scale ALO {wiggle} has no coefficients"));
        }
        for (end, basis) in [("entry", &self.entry), ("exit", &self.exit)] {
            for (order, basis) in basis.iter().enumerate() {
                if basis.len() != dimension {
                    return Err(format!(
                        "survival location-scale ALO {wiggle}: derivative {order} of the {end} \
                         basis has {} entries, the wiggle {dimension} coefficients",
                        basis.len()
                    ));
                }
            }
        }
        Ok(())
    }

    /// `B·β` and its first three derivatives, at entry and at exit.
    fn moves(&self) -> [[f64; 4]; 2] {
        [&self.entry, &self.exit].map(|basis| {
            basis.map(|basis| self.beta.iter().zip(basis).map(|(beta, value)| beta * value).sum())
        })
    }
}

/// Exact affine local coordinates consumed by the fitted survival
/// location-scale row likelihood.
///
/// The output coordinate order is
///
/// `[h_entry, h_exit, hdot_exit, eta_t_exit, eta_t_entry, eta_t_dot_exit,
///   eta_log_sigma_exit, eta_log_sigma_entry, eta_log_sigma_dot_exit,
///   time_wiggle_beta..., link_wiggle_beta...]`.
///
/// These are deliberately the affine predictor channels, not the post-warp
/// indices `(u_entry, u_exit, g)`: the latter have a nonlinear parameter map
/// whose second derivative contributes to observed curvature.
pub struct SurvivalLocationScaleAloRowInput<'a> {
    pub inverse_link: &'a InverseLink,
    pub prior_weight: f64,
    pub event: f64,
    pub derivative_guard: f64,
    pub h_entry: f64,
    pub h_exit: f64,
    pub hdot_exit: f64,
    pub eta_threshold_exit: f64,
    pub eta_threshold_entry: f64,
    pub eta_threshold_derivative_exit: f64,
    pub eta_log_sigma_exit: f64,
    pub eta_log_sigma_entry: f64,
    pub eta_log_sigma_derivative_exit: f64,
    /// Whether the row entered after the origin, so its likelihood conditions on
    /// surviving to its entry (`SurvivalLocationScaleFamily::entry_active`).
    pub entry_active: bool,
    pub time_wiggle: Option<SurvivalLocationScaleAloWiggleInput<'a>>,
    pub link_wiggle: Option<SurvivalLocationScaleAloWiggleInput<'a>>,
}

/// Replay one saved survival location-scale row through the exact fitting
/// program and return its NLL score and observed Hessian.
///
/// No coefficient-space numerical differentiation, Fisher substitution, or
/// simplified post-warp map is used. A zero-weight row returns exact zero
/// channels before evaluating predictors, matching the fitter's dropped-row
/// semantics.
pub fn survival_location_scale_alo_row_geometry(
    input: SurvivalLocationScaleAloRowInput<'_>,
) -> Result<AloRowGeometry, String> {
    if !input.prior_weight.is_finite() || input.prior_weight < 0.0 {
        return Err(format!(
            "survival location-scale ALO prior weight must be finite and non-negative, got {}",
            input.prior_weight
        ));
    }
    let wiggles = [
        ("time wiggle", TIME_WIGGLE, input.time_wiggle.as_ref()),
        ("link wiggle", LINK_WIGGLE, input.link_wiggle.as_ref()),
    ];
    let plain = [
        input.h_entry,
        input.h_exit,
        input.hdot_exit,
        input.eta_threshold_exit,
        input.eta_threshold_entry,
        input.eta_threshold_derivative_exit,
        input.eta_log_sigma_exit,
        input.eta_log_sigma_entry,
        input.eta_log_sigma_derivative_exit,
    ];
    let mut coordinate_values = plain.to_vec();
    for (name, _, wiggle) in &wiggles {
        if let Some(wiggle) = wiggle {
            wiggle.validate(name)?;
            coordinate_values.extend_from_slice(wiggle.beta);
        }
    }
    let coordinate_values = Array1::from_vec(coordinate_values);
    let dimension = coordinate_values.len();
    if input.prior_weight == 0.0 {
        return Ok(AloRowGeometry {
            nll_score: Array1::zeros(dimension),
            observed_hessian: Array2::zeros((dimension, dimension)),
            coordinate_values,
        });
    }
    if !input.event.is_finite() || !(0.0..=1.0).contains(&input.event) {
        return Err(format!(
            "survival location-scale ALO event target must lie in [0,1], got {}",
            input.event
        ));
    }

    let [time, link] = wiggles
        .map(|(_, _, wiggle)| wiggle.map_or([[0.0; 4]; 2], |wiggle| wiggle.moves()));
    let mut primary = plain;
    primary[0] += time[0][0];
    primary[1] += time[1][0];
    let [h_entry, h_exit, ..] = primary;
    let hdot_exit = (1.0 + time[1][1]) * input.hdot_exit;
    let inv_sigma_entry = exp_sigma_inverse_from_eta_scalar(input.eta_log_sigma_entry);
    let inv_sigma_exit = exp_sigma_inverse_from_eta_scalar(input.eta_log_sigma_exit);
    let qdot_base_exit = input.eta_threshold_exit * input.eta_log_sigma_derivative_exit
        - input.eta_threshold_derivative_exit;
    // The scale divides the time transform too (#2695): `u = h·e^{−η_ls} + q`
    // and `du1/dt = e^{−η_ls}·g` with `g = (hdot − h·η_ls') + qdot`.
    let state = survival_predictor_state(
        h_entry * inv_sigma_entry,
        h_exit * inv_sigma_exit,
        hdot_exit - h_exit * input.eta_log_sigma_derivative_exit,
        -input.eta_threshold_entry * inv_sigma_entry + link[0][0],
        -input.eta_threshold_exit * inv_sigma_exit + link[1][0],
        (1.0 + link[1][1]) * qdot_base_exit,
        -input.eta_log_sigma_exit,
        input.entry_active,
    );
    let kernel = SurvivalLocationScaleFamily::exact_row_kernel_from_parts(
        input.inverse_link,
        input.derivative_guard,
        input.prior_weight,
        input.event,
        0,
        state,
    )?
    .expect("positive-weight ALO row produces an exact kernel");

    // A Hessian reads a bend up to its third derivative.
    let bend = |[entry, exit]: [[f64; 4]; 2]| Bend {
        exit: [1.0 + exit[1], exit[2], exit[3], 0.0, 0.0],
        entry: [1.0 + entry[1], entry[2], entry[3], 0.0],
    };
    let row = SurvivalLsWiggleRow {
        likelihood: Some((primary, kernel)),
        time: bend(time),
        link: bend(link),
        tied: Tied::NONE,
    };
    let (gradient, hessian) = ChannelRow::<SLS_WIGGLE_K>::gradient_hessian(&row);

    // The channels in the coordinates: a primary is one, and a wiggle's coefficient moves the
    // Taylor coefficients by the derivatives of its basis.
    let mut jacobian = Array2::<f64>::zeros((SLS_WIGGLE_K, dimension));
    for primary in 0..SLS_ROW_K {
        let wiggles_before = if primary < TIME_WIGGLE { 0 } else { LOCATION - TIME_WIGGLE };
        jacobian[[primary + wiggles_before, primary]] = 1.0;
    }
    let mut column = SLS_ROW_K;
    for (_, first, wiggle) in wiggles {
        let Some(wiggle) = wiggle else { continue };
        let columns = column..column + wiggle.beta.len();
        for (start, basis) in [(first, wiggle.exit), (first + EXIT_ORDERS, wiggle.entry)] {
            for (order, basis) in basis.into_iter().enumerate() {
                let mut channel = jacobian.slice_mut(s![start + order, columns.clone()]);
                channel.assign(&ArrayView1::from(basis));
            }
        }
        column = columns.end;
    }
    let score = jacobian.t().dot(&ndarray::arr1(&gradient));
    let hessian = symmetrize(&jacobian.t().dot(&ndarray::arr2(&hessian).dot(&jacobian)));
    if score.iter().any(|value| !value.is_finite())
        || hessian.iter().any(|value| !value.is_finite())
        || coordinate_values.iter().any(|value| !value.is_finite())
    {
        return Err(
            "survival location-scale ALO row geometry contains a non-finite channel".to_string(),
        );
    }
    Ok(AloRowGeometry {
        nll_score: score,
        observed_hessian: hessian,
        coordinate_values,
    })
}

/// `J·e_a` for the unit vector at coefficient `a`, read from the row's channel rows: the same bits as
/// [`SurvivalLsRowKernel::jacobian_action`] on `e_a`, without its dot products.
#[inline]
fn axis_direction_from_channel_cache(
    chans: &[Option<(usize, Array1<f64>)>],
    a: usize,
) -> [f64; SLS_ROW_K] {
    let mut dir = [0.0_f64; SLS_ROW_K];
    for (c, slot) in chans.iter().enumerate() {
        if let Some((off, ra)) = slot.as_ref()
            && a >= *off
            && a - *off < ra.len()
        {
            dir[c] = ra[a - *off];
        }
    }
    dir
}

/// Adds `Jᵀ h J` of one row to `target`: `Σ_{a,b} h(a, b)·(row_a ⊗ row_b)` over the row's channels.
#[inline]
fn add_channel_pullback(
    channels: &[Option<(usize, Array1<f64>)>],
    h: impl Fn(usize, usize) -> f64,
    target: &mut Array2<f64>,
) {
    for (a, channel_a) in channels.iter().enumerate() {
        let Some((offset_a, row_a)) = channel_a.as_ref() else {
            continue;
        };
        for (b, channel_b) in channels.iter().enumerate() {
            let hab = h(a, b);
            if hab == 0.0 {
                continue;
            }
            let Some((offset_b, row_b)) = channel_b.as_ref() else {
                continue;
            };
            for (ia, &va) in row_a.iter().enumerate() {
                if va == 0.0 {
                    continue;
                }
                let scaled = hab * va;
                let mut target_row = target.row_mut(offset_a + ia);
                for (ib, &vb) in row_b.iter().enumerate() {
                    target_row[offset_b + ib] += scaled * vb;
                }
            }
        }
    }
}

/// #932: the canonical single-source seam. The row NLL is written ONCE as
/// [`sls_row_nll`]; this exposes it through [`gam_math::jet_tower::RowProgram`]
/// so the `RowKernel` contraction channels derive mechanically from `eval` (via
/// the `program_*` helpers) rather than re-seeding the packed jet per method.
/// Non-positive-weight rows carry no exact kernel and evaluate to a structural
/// zero — the `None` arm the hand contraction methods short-circuited on.
impl gam_math::jet_tower::RowProgram<SLS_ROW_K> for SurvivalLsRowKernel<'_> {
    fn n_rows(&self) -> usize {
        self.family.n
    }

    fn primaries(&self, row: usize) -> Result<[f64; SLS_ROW_K], String> {
        Ok(self.row_primary_values(row))
    }

    fn eval<S: JetScalar<SLS_ROW_K>>(&self, row: usize, p: &[S; SLS_ROW_K]) -> Result<S, String> {
        match self.row_nll_inputs_opt(row)? {
            Some((_, kernel)) => Ok(sls_row_nll(p, &kernel)),
            None => Ok(S::constant(0.0)),
        }
    }
}

impl crate::row_kernel::RowKernel<SLS_ROW_K> for SurvivalLsRowKernel<'_> {
    fn n_coefficients(&self) -> usize {
        *self.offsets.last().expect("offsets has block bounds")
    }

    fn row_kernel(
        &self,
        row: usize,
    ) -> Result<(f64, [f64; SLS_ROW_K], [[f64; SLS_ROW_K]; SLS_ROW_K]), String> {
        match self.row_nll_inputs_opt(row)? {
            Some((p, kernel)) => Ok(sls_row_vgh_generated(&p, &kernel)),
            None => Ok((0.0, [0.0; SLS_ROW_K], [[0.0; SLS_ROW_K]; SLS_ROW_K])),
        }
    }

    fn row_third_contracted(
        &self,
        row: usize,
        direction: &[f64; SLS_ROW_K],
    ) -> Result<[[f64; SLS_ROW_K]; SLS_ROW_K], String> {
        match self.row_nll_inputs_opt(row)? {
            Some((primary, kernel)) => Ok(sls_row_third_generated(&primary, &kernel, direction)),
            None => Ok([[0.0; SLS_ROW_K]; SLS_ROW_K]),
        }
    }

    fn row_fourth_contracted(
        &self,
        row: usize,
        direction_u: &[f64; SLS_ROW_K],
        direction_v: &[f64; SLS_ROW_K],
    ) -> Result<[[f64; SLS_ROW_K]; SLS_ROW_K], String> {
        match self.row_nll_inputs_opt(row)? {
            Some((primary, kernel)) => Ok(sls_row_fourth_generated(
                &primary,
                &kernel,
                direction_u,
                direction_v,
            )),
            None => Ok([[0.0; SLS_ROW_K]; SLS_ROW_K]),
        }
    }

    /// The first directional derivative closes through the packed pair plan.
    fn directional_derivative_dense_override(
        &self,
        d_beta: &[f64],
    ) -> Option<Result<Array2<f64>, String>> {
        Some(self.family.survival_ls_coefficient_hessian_directional_derivative(
            self.dynamic,
            self.deriv_log_scale,
            d_beta,
        ))
    }

    fn jacobian_action(&self, row: usize, d_beta: &[f64]) -> [f64; SLS_ROW_K] {
        let d_beta = ndarray::ArrayView1::from(d_beta);
        let d_time = d_beta.slice(s![self.offsets[0]..self.offsets[1]]);
        let d_thr = d_beta.slice(s![self.offsets[1]..self.offsets[2]]);
        let d_ls = d_beta.slice(s![self.offsets[2]..self.offsets[3]]);
        let fam = self.family;
        let t_entry = Self::entry_design(&fam.x_threshold_entry, &fam.x_threshold);
        let ls_entry = Self::entry_design(&fam.x_log_sigma_entry, &fam.x_log_sigma);
        let ch5 = fam
            .x_threshold_deriv
            .as_ref()
            .map_or(0.0, |d| d.dot_row_view(row, d_thr));
        let ch8 = fam
            .x_log_sigma_deriv
            .as_ref()
            .map_or(0.0, |d| d.dot_row_view(row, d_ls));
        [
            self.dynamic.time_jac_entry.row(row).dot(&d_time),
            self.dynamic.time_jac_exit.row(row).dot(&d_time),
            self.dynamic.time_jac_deriv.row(row).dot(&d_time),
            fam.x_threshold.dot_row_view(row, d_thr),
            t_entry.dot_row_view(row, d_thr),
            ch5,
            fam.x_log_sigma.dot_row_view(row, d_ls),
            ls_entry.dot_row_view(row, d_ls),
            ch8,
        ]
    }

    fn jacobian_transpose_action(&self, row: usize, v: &[f64; SLS_ROW_K], out: &mut [f64]) {
        let fam = self.family;
        // Time block: channels 0,1,2 via the dense time Jacobians.
        {
            let time = &mut out[self.offsets[0]..self.offsets[1]];
            axpy_dense_row_into(&self.dynamic.time_jac_entry, row, v[0], time);
            axpy_dense_row_into(&self.dynamic.time_jac_exit, row, v[1], time);
            axpy_dense_row_into(&self.dynamic.time_jac_deriv, row, v[2], time);
        }
        // Threshold block: channels 3 (exit), 4 (entry), 5 (deriv).
        {
            let mut thr = ndarray::ArrayViewMut1::from(&mut out[self.offsets[1]..self.offsets[2]]);
            fam.x_threshold
                .axpy_row_into(row, v[3], &mut thr)
                .expect("threshold exit axpy");
            Self::entry_design(&fam.x_threshold_entry, &fam.x_threshold)
                .axpy_row_into(row, v[4], &mut thr)
                .expect("threshold entry axpy");
            if let Some(d) = fam.x_threshold_deriv.as_ref() {
                d.axpy_row_into(row, v[5], &mut thr)
                    .expect("threshold deriv axpy");
            }
        }
        // Log-sigma block: channels 6 (exit), 7 (entry), 8 (deriv).
        {
            let mut ls = ndarray::ArrayViewMut1::from(&mut out[self.offsets[2]..self.offsets[3]]);
            fam.x_log_sigma
                .axpy_row_into(row, v[6], &mut ls)
                .expect("log_sigma exit axpy");
            Self::entry_design(&fam.x_log_sigma_entry, &fam.x_log_sigma)
                .axpy_row_into(row, v[7], &mut ls)
                .expect("log_sigma entry axpy");
            if let Some(d) = fam.x_log_sigma_deriv.as_ref() {
                d.axpy_row_into(row, v[8], &mut ls)
                    .expect("log_sigma deriv axpy");
            }
        }
    }

    fn add_pullback_hessian(
        &self,
        row: usize,
        h: &[[f64; SLS_ROW_K]; SLS_ROW_K],
        target: &mut Array2<f64>,
    ) {
        add_channel_pullback(&self.cached_channel_rows(row), |a, b| h[a][b], target);
    }

    fn add_diagonal_quadratic(
        &self,
        row: usize,
        h: &[[f64; SLS_ROW_K]; SLS_ROW_K],
        diag: &mut [f64],
    ) {
        // diag[c] += Σ_{a,b ∈ block(c)} h[a][b]·row_a[c]·row_b[c]: only channel
        // pairs of one block touch a coefficient's diagonal slot.
        let channels = self.cached_channel_rows(row);
        for a in 0..SLS_ROW_K {
            for b in 0..SLS_ROW_K {
                let hab = h[a][b];
                if hab == 0.0 || self.channel_block(a) != self.channel_block(b) {
                    continue;
                }
                let (Some((offset, row_a)), Some((_, row_b))) = (&channels[a], &channels[b]) else {
                    continue;
                };
                for (k, (&va, &vb)) in row_a.iter().zip(row_b.iter()).enumerate() {
                    diag[offset + k] += hab * va * vb;
                }
            }
        }
    }

    /// `{∂H/∂β[e_a]}` for every axis `a`, the generated third contraction per axis.
    fn directional_derivative_all_axes_dense_override(
        &self,
        p: usize,
    ) -> Option<Result<Vec<Array2<f64>>, String>> {
        if p != self.n_coefficients() {
            return Some(Err(format!(
                "directional_derivative_all_axes_dense_override: axis count {p} disagrees \
                 with n_coefficients() {}",
                self.n_coefficients(),
            )));
        }
        Some(self.pullback_every_axis(
            |_| (),
            |primary, kernel, (), axis| sls_row_third_generated(primary, kernel, axis),
        ))
    }

    /// `{H²dot[u, e_a]}` for every axis `a`, the generated fourth contraction per axis.
    fn second_directional_derivative_all_axes_dense_override(
        &self,
        d_beta_u: &[f64],
    ) -> Option<Result<Vec<Array2<f64>>, String>> {
        let p = self.n_coefficients();
        if d_beta_u.len() != p {
            return Some(Err(format!(
                "second_directional_derivative_all_axes_dense_override: fixed direction has \
                 {} entries, expected {p}",
                d_beta_u.len(),
            )));
        }
        Some(self.pullback_every_axis(
            |row| self.jacobian_action(row, d_beta_u),
            |primary, kernel, direction_u, axis| {
                sls_row_fourth_generated(primary, kernel, direction_u, axis)
            },
        ))
    }
}

impl crate::row_kernel::RowKernelFifth<SLS_ROW_K> for SurvivalLsRowKernel<'_> {
    fn row_fifth_contracted_all_axes(
        &self,
        row: usize,
        direction_u: &[f64; SLS_ROW_K],
        direction_v: &[f64; SLS_ROW_K],
    ) -> Result<[[[f64; SLS_ROW_K]; SLS_ROW_K]; SLS_ROW_K], String> {
        match self.row_nll_inputs_opt(row)? {
            Some((primary, kernel)) => Ok(std::array::from_fn(|axis| {
                let mut direction_w = [0.0; SLS_ROW_K];
                direction_w[axis] = 1.0;
                sls_row_fifth_generated(
                    &primary,
                    &kernel,
                    direction_u,
                    direction_v,
                    &direction_w,
                )
            })),
            None => Ok([[[0.0; SLS_ROW_K]; SLS_ROW_K]; SLS_ROW_K]),
        }
    }
}

/// The three coefficient-space views lowered from the same packed survival-LS
/// row-Hessian coefficients. `DenseFull` is the coupled exact-Newton matrix
/// and `BlockDiagonal` is the per-block inner-Newton working set. Neither
/// target re-evaluates row calculus.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SlsCoefficientHessianTarget {
    DenseFull,
    BlockDiagonal,
}

pub(crate) enum SlsCoefficientHessian {
    DenseFull(Array2<f64>),
    BlockDiagonal(Vec<Array2<f64>>),
}

impl SlsCoefficientHessian {
    /// Consume the coupled dense-full Newton matrix. The lowering is
    /// single-sourced from `survival_ls_coefficient_hessian`: the returned
    /// variant always matches the `SlsCoefficientHessianTarget` that was
    /// requested. A mismatch is therefore a solver-internal invariant break,
    /// surfaced as a real error rather than a panic.
    pub(crate) fn into_dense_full(self) -> Result<Array2<f64>, String> {
        match self {
            SlsCoefficientHessian::DenseFull(dense) => Ok(dense),
            other => Err(SlsCoefficientHessian::variant_mismatch("DenseFull", &other)),
        }
    }

    /// Consume the per-block inner-Newton working set. See `into_dense_full`
    /// for the single-source invariant that makes a mismatch an internal error.
    pub(crate) fn into_block_diagonal(self) -> Result<Vec<Array2<f64>>, String> {
        match self {
            SlsCoefficientHessian::BlockDiagonal(blocks) => Ok(blocks),
            other => Err(SlsCoefficientHessian::variant_mismatch(
                "BlockDiagonal",
                &other,
            )),
        }
    }

    fn variant_mismatch(expected: &str, got: &SlsCoefficientHessian) -> String {
        let got_name = match got {
            SlsCoefficientHessian::DenseFull(_) => "DenseFull",
            SlsCoefficientHessian::BlockDiagonal(_) => "BlockDiagonal",
        };
        SurvivalLocationScaleError::InternalInvariant {
            reason: format!(
                "survival-LS coefficient Hessian: requested {expected} view but lowered \
                 {got_name}; packed 24-pair plan target and returned shape are single-sourced"
            ),
        }
        .into()
    }
}

/// The per-row coefficients a packed pair lowering reads: the row program's
/// Hessian, or its third tensor contracted with the channel directions of a
/// coefficient direction `d`.
#[derive(Clone, Copy)]
enum SlsPairRowCoefficients<'a> {
    Hessian,
    HessianDirectional(&'a [f64]),
}

#[derive(Clone, Debug)]
struct SlsHessianPairGroup {
    left_channel: usize,
    right_channel: usize,
    left_design: usize,
    right_design: usize,
    pair_slots: Vec<usize>,
}

/// The only structurally live upper-triangle pairs of the canonical
/// nine-primary survival-LS row program. The ordering is block-major:
/// TT, TQ, TL, QQ, QL, LL. Symmetry supplies the omitted lower triangle. The
/// exit time value `h1` reaches the event rate through `−(h1 − eta_t)·eta_ls'`,
/// which is what makes `(1, 2)`, `(1, 5)` and `(1, 8)` live. The scale reaches
/// the event log-density only through its linear `−eta_ls` term, so no pair of
/// `eta_ls_exit` with a rate-only channel is live.
pub(super) const SLS_HESSIAN_PAIRS: [(usize, usize); 24] = [
    (0, 0),
    (1, 1),
    (2, 2),
    (1, 2),
    (0, 4),
    (1, 3),
    (2, 3),
    (2, 5),
    (1, 5),
    (0, 7),
    (1, 6),
    (2, 8),
    (1, 8),
    (3, 3),
    (3, 5),
    (4, 4),
    (5, 5),
    (3, 6),
    (3, 8),
    (4, 7),
    (5, 8),
    (6, 6),
    (7, 7),
    (8, 8),
];

const fn sls_hessian_pair_slots() -> [[usize; SLS_ROW_K]; SLS_ROW_K] {
    let mut slots = [[SLS_HESSIAN_PAIRS.len(); SLS_ROW_K]; SLS_ROW_K];
    let mut slot = 0;
    while slot < SLS_HESSIAN_PAIRS.len() {
        let (row, column) = SLS_HESSIAN_PAIRS[slot];
        slots[row][column] = slot;
        slots[column][row] = slot;
        slot += 1;
    }
    slots
}

const SLS_HESSIAN_PAIR_SLOTS: [[usize; SLS_ROW_K]; SLS_ROW_K] = sls_hessian_pair_slots();

impl SurvivalLocationScaleFamily {
    pub(crate) const BLOCK_TIME: usize = 0;
    pub(crate) const BLOCK_THRESHOLD: usize = 1;
    pub(crate) const BLOCK_LOG_SIGMA: usize = 2;
    pub(crate) const BLOCK_LINK_WIGGLE: usize = 3;
    pub(crate) const EVALUATE_PARALLEL_ROW_THRESHOLD: usize = 1024;

    /// Whether a wiggle bends the time transform or the location's index. The rows are then
    /// [`SurvivalLsWiggleRow`]s, else those of [`SurvivalLsRowKernel`].
    pub(crate) fn has_wiggle(&self) -> bool {
        self.x_link_wiggle.is_some() || self.time_wiggle_ncols > 0
    }

    pub(crate) fn survival_ls_row_kernel_rescaled<'a>(
        &'a self,
        dynamic: &'a SurvivalDynamicGeometry,
        deriv_log_scale: f64,
    ) -> SurvivalLsRowKernel<'a> {
        SurvivalLsRowKernel {
            family: self,
            dynamic,
            deriv_log_scale,
            offsets: self.joint_block_offsets(),
        }
    }

    /// Lower the canonical non-wiggle [`RowProgram`] Hessian into coefficient
    /// space through one packed 24-pair plan.
    ///
    /// Channels which resolve to the same physical design share a group before
    /// any cross product is run: entry falls back to exit, while absent
    /// derivative designs remove their pairs. Thus the 24 structural pairs
    /// become 12 cross products for invariant threshold/scale designs, 18 when
    /// one block is fully time-varying, and 24 when both are. Per-row coefficients
    /// live in one slot-major `groups × n` buffer.
    pub(crate) fn survival_ls_coefficient_hessian(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        deriv_log_scale: f64,
        target: SlsCoefficientHessianTarget,
    ) -> Result<SlsCoefficientHessian, String> {
        self.survival_ls_packed_pair_lowering(
            dynamic,
            deriv_log_scale,
            target,
            SlsPairRowCoefficients::Hessian,
        )
    }

    /// The first directional derivative `Σ_i Jᵢᵀ T³ᵢ[Jᵢ·d] Jᵢ` of the non-wiggle
    /// joint Hessian, lowered through the Hessian's own packed pair plan.
    ///
    /// The row program's third tensor is a sum over the index atoms `u0`, `u1`
    /// and `g`, each a function of its own axes, so its contraction is live only
    /// on pairs inside one atom's axes: the Hessian's structural pairs. Each
    /// channel's direction `X_c·d` is one design product, and each group closes
    /// with one `Xᵀ diag(w) X` in place of a per-row rank-`K` scatter. A far-tail
    /// row keeps the plain pair fold, as the per-row pullback does.
    pub(crate) fn survival_ls_coefficient_hessian_directional_derivative(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        deriv_log_scale: f64,
        d_beta: &[f64],
    ) -> Result<Array2<f64>, String> {
        self.survival_ls_packed_pair_lowering(
            dynamic,
            deriv_log_scale,
            SlsCoefficientHessianTarget::DenseFull,
            SlsPairRowCoefficients::HessianDirectional(d_beta),
        )?
        .into_dense_full()
    }

    fn survival_ls_packed_pair_lowering(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        deriv_log_scale: f64,
        target: SlsCoefficientHessianTarget,
        row_coefficients: SlsPairRowCoefficients<'_>,
    ) -> Result<SlsCoefficientHessian, String> {
        use crate::row_kernel::RowKernel;

        if self.has_wiggle() {
            return Err(SurvivalLocationScaleError::InternalInvariant {
                reason: "the packed 24-pair survival-LS plan requires fixed non-wiggle geometry"
                    .to_string(),
            }
            .into());
        }

        let threshold_exit = self.x_threshold.to_dense_arc();
        let threshold_entry = self
            .x_threshold_entry
            .as_ref()
            .map(DesignMatrix::to_dense_arc);
        let threshold_deriv = self
            .x_threshold_deriv
            .as_ref()
            .map(DesignMatrix::to_dense_arc);
        let log_sigma_exit = self.x_log_sigma.to_dense_arc();
        let log_sigma_entry = self
            .x_log_sigma_entry
            .as_ref()
            .map(DesignMatrix::to_dense_arc);
        let log_sigma_deriv = self
            .x_log_sigma_deriv
            .as_ref()
            .map(DesignMatrix::to_dense_arc);

        let designs: [Option<&Array2<f64>>; SLS_ROW_K] = [
            Some(&dynamic.time_jac_entry),
            Some(&dynamic.time_jac_exit),
            Some(&dynamic.time_jac_deriv),
            Some(threshold_exit.as_ref()),
            Some(
                threshold_entry
                    .as_deref()
                    .unwrap_or(threshold_exit.as_ref()),
            ),
            threshold_deriv.as_deref(),
            Some(log_sigma_exit.as_ref()),
            Some(
                log_sigma_entry
                    .as_deref()
                    .unwrap_or(log_sigma_exit.as_ref()),
            ),
            log_sigma_deriv.as_deref(),
        ];

        // Stable design identities. A fallback channel deliberately receives
        // its exit channel's identity, which is what merges pair coefficients
        // before the single X'WX call. Optional derivative channels have no
        // identity and their structural pairs disappear.
        let design_ids: [Option<usize>; SLS_ROW_K] = [
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            Some(if threshold_entry.is_some() { 4 } else { 3 }),
            threshold_deriv.as_ref().map(|_| 5),
            Some(6),
            Some(if log_sigma_entry.is_some() { 7 } else { 6 }),
            log_sigma_deriv.as_ref().map(|_| 8),
        ];

        let mut groups: Vec<SlsHessianPairGroup> = Vec::with_capacity(SLS_HESSIAN_PAIRS.len());
        for (pair_slot, (left_channel, right_channel)) in SLS_HESSIAN_PAIRS.into_iter().enumerate()
        {
            let (Some(left_design), Some(right_design)) =
                (design_ids[left_channel], design_ids[right_channel])
            else {
                continue;
            };
            if let Some(group) = groups.iter_mut().find(|group| {
                group.left_design == left_design && group.right_design == right_design
            }) {
                group.pair_slots.push(pair_slot);
            } else {
                groups.push(SlsHessianPairGroup {
                    left_channel,
                    right_channel,
                    left_design,
                    right_design,
                    pair_slots: vec![pair_slot],
                });
            }
        }

        // Block and diagonal consumers cannot observe cross-block groups. Drop
        // those slots before allocating or evaluating the shared row buffer.
        if target != SlsCoefficientHessianTarget::DenseFull {
            groups.retain(|group| group.left_channel / 3 == group.right_channel / 3);
        }

        let kernel = self.survival_ls_row_kernel_rescaled(dynamic, deriv_log_scale);

        let offsets = self.joint_block_offsets();
        let channel_directions = match row_coefficients {
            SlsPairRowCoefficients::Hessian => None,
            SlsPairRowCoefficients::HessianDirectional(d_beta) => {
                if offsets.last() != Some(&d_beta.len()) {
                    return Err(SurvivalLocationScaleError::DimensionMismatch {
                        reason: format!(
                            "survival-LS Hessian directional derivative: direction has {} \
                             entries for block offsets {offsets:?}",
                            d_beta.len()
                        ),
                    }
                    .into());
                }
                // Channel `c` reads block `c / 3` (time, threshold, log-σ).
                let d_beta = ndarray::ArrayView1::from(d_beta);
                Some(std::array::from_fn::<_, SLS_ROW_K, _>(|channel| {
                    let d = d_beta.slice(s![offsets[channel / 3]..offsets[channel / 3 + 1]]);
                    designs[channel].map(|x| x.dot(&d))
                }))
            }
        };

        let mut slots = Array2::<f64>::zeros((groups.len(), self.n));
        slots
            .axis_iter_mut(Axis(1))
            .into_par_iter()
            .enumerate()
            .try_for_each(|(row, mut row_slots)| -> Result<(), String> {
                let (coefficients, entry_part, far_tail) = match channel_directions.as_ref() {
                    None => match kernel.row_nll_inputs_opt(row)? {
                        Some((primary, exact)) => (
                            sls_row_hessian_pairs_compiled(&primary, &exact),
                            exact.u0,
                            self.far_tail_index_sums(dynamic, row),
                        ),
                        None => ([0.0; SLS_HESSIAN_PAIRS.len()], [0.0; 6], None),
                    },
                    Some(directions) => {
                        let direction = std::array::from_fn(|channel| {
                            directions[channel].as_ref().map_or(0.0, |d| d[row])
                        });
                        let third = kernel.row_third_contracted(row, &direction)?;
                        (SLS_HESSIAN_PAIRS.map(|(left, right)| third[left][right]), [0.0; 6], None)
                    }
                };
                for (slot, group) in groups.iter().enumerate() {
                    let mut coefficient = group
                        .pair_slots
                        .iter()
                        .fold(0.0, |sum, &pair_slot| sum + coefficients[pair_slot]);
                    // #2342: on far-tail rows, replace the cancelling merged
                    // (entry+exit) block-diagonal coefficient with the stable
                    // form −(S1·D2 + S2·D²), with S1 and S2 the row's
                    // `far_tail_index_sums`, D=∂q/∂η and D2=∂²q/∂η² (entry == exit
                    // for a time-invariant channel). The merged group's
                    // representative pair is the diagonal (6,6)/(3,3), so the
                    // block contraction adds it once (no transpose doubling); the
                    // dropped shared-axis event-rate term is ~1e-150 relative.
                    if let Some([first, second]) = far_tail
                        && group.left_design == group.right_design
                        && group.left_channel / 3 == group.right_channel / 3
                    {
                        let block = group.left_channel / 3;
                        if block == 2 && self.x_log_sigma_entry.is_none() {
                            // The scale divides the time transform too, so the entry
                            // and exit derivatives `∂u/∂η_ls = ∂q/∂η_ls − hs` differ by
                            // the scaled time gap. Anchor the stable pair sums at exit
                            // and carry the entry side's difference exactly: those
                            // terms are honestly huge, never a cancelling pair. The
                            // gaps are taken channel by channel, since `hs` rounds
                            // away inside `d1` and `d2` once `q ~ 1e150`.
                            let d1_exit = dynamic.dq_ls_exit[row] - dynamic.hs_exit[row];
                            let d1_entry = dynamic.dq_ls_entry[row] - dynamic.hs_entry[row];
                            let d2_exit = dynamic.d2q_ls_exit[row] + dynamic.hs_exit[row];
                            let hs_gap = dynamic.hs_entry[row] - dynamic.hs_exit[row];
                            let d1_gap =
                                (dynamic.dq_ls_entry[row] - dynamic.dq_ls_exit[row]) - hs_gap;
                            let d2_gap =
                                (dynamic.d2q_ls_entry[row] - dynamic.d2q_ls_exit[row]) + hs_gap;
                            coefficient = -(first * d2_exit + second * d1_exit * d1_exit)
                                + entry_part[1] * d2_gap
                                + entry_part[2] * d1_gap * (d1_entry + d1_exit);
                        } else if block == 1 && self.x_threshold_entry.is_none() {
                            // Threshold index is LINEAR in η_t (∂²u/∂η_t² = 0).
                            let d1 = dynamic.dq_t_exit[row];
                            coefficient = -(second * d1 * d1);
                        }
                    }
                    row_slots[slot] = coefficient;
                }
                Ok(())
            })?;

        let p_total = *offsets
            .last()
            .ok_or_else(|| "missing survival-LS joint block offsets".to_string())?;
        if offsets.len() != 4 {
            return Err(SurvivalLocationScaleError::InternalInvariant {
                reason: format!(
                    "packed survival-LS plan expected three coefficient blocks, got {}",
                    offsets.len().saturating_sub(1)
                ),
            }
            .into());
        }

        let products = groups
            .into_par_iter()
            .enumerate()
            .map(|(slot, group)| {
                let left =
                    designs[group.left_channel].expect("active survival-LS pair has a left design");
                let right = designs[group.right_channel]
                    .expect("active survival-LS pair has a right design");
                let weights = slots.row(slot).to_owned();
                // Each block must come back bitwise symmetric: `aft_absolute_newton_direction`
                // declares it `SymmetricAssembly::Mirrored`, whose band is exactly zero, and the
                // eigendecomposition refuses anything else (gam#1561). A general product of a
                // matrix with itself sums `(i, j)` and `(j, i)` in different orders, so one
                // channel with itself takes the mirrored product. Two channels of one block add
                // `product + productᵀ` as ONE rounded value: added one after the other into the
                // same slice, the two triangles take the same terms in different orders.
                let product = if group.left_channel == group.right_channel {
                    weighted_selfcrossprod_dense_mirrored(left, &weights, faer::Par::Seq)?
                } else {
                    weighted_crossprod_dense_with_parallelism(
                        left,
                        &weights,
                        right,
                        faer::Par::Seq,
                    )?
                };
                let within_block = group.left_channel / 3 == group.right_channel / 3;
                Ok(if within_block && group.left_channel != group.right_channel {
                    (group, &product + &product.t())
                } else {
                    (group, product)
                })
            })
            .collect::<Result<Vec<_>, String>>()?;

        match target {
            SlsCoefficientHessianTarget::DenseFull => {
                let mut dense = Array2::<f64>::zeros((p_total, p_total));
                for (group, product) in products {
                    let left_block = group.left_channel / 3;
                    let right_block = group.right_channel / 3;
                    let (left_start, left_end) = (offsets[left_block], offsets[left_block + 1]);
                    let (right_start, right_end) = (offsets[right_block], offsets[right_block + 1]);
                    dense
                        .slice_mut(s![left_start..left_end, right_start..right_end])
                        .scaled_add(1.0, &product);
                    if left_block != right_block {
                        dense
                            .slice_mut(s![right_start..right_end, left_start..left_end])
                            .scaled_add(1.0, &product.t());
                    }
                }
                Ok(SlsCoefficientHessian::DenseFull(dense))
            }
            SlsCoefficientHessianTarget::BlockDiagonal => {
                let mut blocks = (0..3)
                    .map(|block| {
                        Array2::<f64>::zeros((
                            offsets[block + 1] - offsets[block],
                            offsets[block + 1] - offsets[block],
                        ))
                    })
                    .collect::<Vec<_>>();
                for (group, product) in products {
                    blocks[group.left_channel / 3].scaled_add(1.0, &product);
                }
                Ok(SlsCoefficientHessian::BlockDiagonal(blocks))
            }
        }
    }

    #[inline]
    pub(crate) fn time_wiggle_range(&self) -> std::ops::Range<usize> {
        let p_total = self.x_time_exit.ncols();
        let p_w = self.time_wiggle_ncols.min(p_total);
        p_total - p_w..p_total
    }

    pub(crate) fn max_feasible_time_step(
        &self,
        beta: &Array1<f64>,
        delta: &Array1<f64>,
    ) -> Result<Option<f64>, String> {
        let Some(constraints) = self.time_linear_constraints.as_ref() else {
            // No time constraints. With the rank-1 unit-log-t warp pin (#892) the
            // time block has ZERO free coefficients and its monotone warp is a
            // fixed positive offset (X' z_norm = 1/t > 0), so there is no
            // derivative-guard half-space to cap against — the step is uncapped.
            // (Every constrained time block, reduced or flexible, carries ≥1
            // column and a guard, so this `None` arises only for the pinned
            // empty block.)
            return Ok(None);
        };
        crate::marginal_slope_shared::feasible_step_fraction(constraints, beta, delta)
            .map(Some)
            .map_err(|error| map_barrier_step_error("time block", error))
    }

    /// Largest feasible fraction of `delta` inside the link-wiggle block's
    /// `beta >= 0` cone.
    ///
    /// The cone is the block's DECLARED
    /// [`block_linear_constraints`](gam_problem::custom_family::CustomFamily::block_linear_constraints)
    /// — the very system the blockwise QP enforces — built from the one
    /// constructor so the barrier hook and the QP cannot disagree about which
    /// points are feasible. Until gam#2719 this was a hand-rolled coordinate
    /// loop that re-derived the cone with its own rule: it rejected the iterate
    /// at an ABSOLUTE `CONSTRAINT_NONNEGATIVITY_REL_TOL` (despite the `REL` in
    /// the name), and gave the step no tolerance at all. On the linkwiggle
    /// witness fit the seed sits at `beta ≡ 0`, exactly on every face, so a
    /// Newton drift of `-3.3e-18` produced `alpha = 0` — 379 refusals across
    /// six seeds, 314 of them of steps whose endpoint violated nothing at the
    /// solver's declared `1e-8`.
    pub(crate) fn max_feasible_link_wiggle_step(
        &self,
        beta: &Array1<f64>,
        delta: &Array1<f64>,
    ) -> Result<Option<f64>, String> {
        let Some(constraints) = crate::wiggle::monotone_wiggle_nonnegative_system(beta.len())
        else {
            // A zero-width link-wiggle block declares no constraints either, so
            // there is no cone to step inside.
            return Ok(None);
        };
        crate::marginal_slope_shared::feasible_step_fraction(&constraints, beta, delta)
            .map(Some)
            .map_err(|error| map_barrier_step_error("linkwiggle block", error))
    }

    #[inline]
    pub(crate) fn expected_blocks(&self) -> usize {
        if self.x_link_wiggle.is_some() { 4 } else { 3 }
    }

    #[inline]
    pub(crate) fn joint_block_dims(&self) -> Vec<usize> {
        let mut dims = vec![
            self.x_time_entry.ncols(),
            self.x_threshold.ncols(),
            self.x_log_sigma.ncols(),
        ];
        if let Some(xw) = self.x_link_wiggle.as_ref() {
            dims.push(xw.ncols());
        }
        dims
    }

    pub(crate) fn validate_joint_specs(
        &self,
        specs: &[ParameterBlockSpec],
        context: &str,
    ) -> Result<(), String> {
        let dims = self.joint_block_dims();
        if specs.len() != dims.len() {
            return Err(SurvivalLocationScaleError::DimensionMismatch {
                reason: format!(
                    "{context} expects {} specs, got {}",
                    dims.len(),
                    specs.len()
                ),
            }
            .into());
        }
        for (block_idx, (spec, expected_width)) in specs.iter().zip(dims.iter()).enumerate() {
            let width = spec.design.ncols();
            if width != *expected_width {
                return Err(SurvivalLocationScaleError::DimensionMismatch {
                    reason: format!(
                        "{context} spec {block_idx} width mismatch: got {width}, expected {expected_width}"
                    ),
                }
                .into());
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn joint_block_offsets(&self) -> Vec<usize> {
        let dims = self.joint_block_dims();
        let mut offsets = Vec::with_capacity(dims.len() + 1);
        offsets.push(0);
        let mut acc = 0usize;
        for dim in dims {
            acc += dim;
            offsets.push(acc);
        }
        offsets
    }

    pub(crate) fn wiggle_geometry(
        &self,
        q0: ndarray::ArrayView1<'_, f64>,
        beta_w: ndarray::ArrayView1<'_, f64>,
    ) -> Result<Option<SurvivalWiggleGeometry>, String> {
        let (Some(knots), Some(degree)) = (self.wiggle_knots.as_ref(), self.wiggle_degree) else {
            return Ok(None);
        };
        let [basis, basis_d1, basis_d2] = survival_wiggle_derivatives(q0, knots, degree)?;
        if basis.ncols() != beta_w.len() {
            return Err(SurvivalLocationScaleError::DimensionMismatch {
                reason: format!(
                    "survival linkwiggle basis/beta mismatch: B={} betaw={}",
                    basis.ncols(),
                    beta_w.len()
                ),
            }
            .into());
        }
        let dq_dq0 = fast_av(&basis_d1, &beta_w) + 1.0;
        let d2q_dq02 = fast_av(&basis_d2, &beta_w);
        Ok(Some(SurvivalWiggleGeometry { basis, basis_d1, dq_dq0, d2q_dq02 }))
    }

    pub(crate) fn time_wiggle_geometry(
        &self,
        h0: ndarray::ArrayView1<'_, f64>,
        beta_w: ndarray::ArrayView1<'_, f64>,
    ) -> Result<Option<SurvivalWiggleGeometry>, String> {
        let (Some(knots), Some(degree)) =
            (self.time_wiggle_knots.as_ref(), self.time_wiggle_degree)
        else {
            return Ok(None);
        };
        let stack = build_survival_location_scale_time_wiggle_basis_stack(
            h0,
            knots,
            degree,
            beta_w.len(),
            "fitting",
        )?;
        let dq = fast_av(&stack.d1, &beta_w) + 1.0;
        let d2 = fast_av(&stack.d2, &beta_w);
        Ok(Some(SurvivalWiggleGeometry {
            basis: stack.value,
            basis_d1: stack.d1,
            dq_dq0: dq,
            d2q_dq02: d2,
        }))
    }

    /// Returns
    /// `(h0, h1, d_raw, eta_t_exit, eta_ls_exit, eta_t_entry, eta_ls_entry,
    ///   eta_t_deriv_exit, eta_ls_deriv_exit, etaw)`.
    ///
    /// The time block eta is stored as `[exit; entry; derivative_exit]` to
    /// match the stacked design, but callers consume `(entry, exit, deriv)`.
    /// For time-invariant blocks, `eta_t_entry == eta_t_exit` and likewise for ls.
    /// For time-varying threshold/log-sigma blocks, the block eta is 3n long:
    /// `[exit; entry; derivative_exit]`.
    /// The solver's ParameterBlockSpec uses the EXIT value design first.
    pub(crate) fn validate_joint_states<'a>(
        &self,
        block_states: &'a [ParameterBlockState],
    ) -> Result<
        (
            ndarray::ArrayView1<'a, f64>,
            ndarray::ArrayView1<'a, f64>,
            ndarray::ArrayView1<'a, f64>,
            ndarray::ArrayView1<'a, f64>,
            ndarray::ArrayView1<'a, f64>,
            ndarray::ArrayView1<'a, f64>,
            ndarray::ArrayView1<'a, f64>,
            Option<ndarray::ArrayView1<'a, f64>>,
            Option<ndarray::ArrayView1<'a, f64>>,
            Option<&'a Array1<f64>>,
        ),
        String,
    > {
        crate::block_layout::block_count::validate_block_count::<SurvivalLocationScaleError>(
            "SurvivalLocationScaleFamily",
            self.expected_blocks(),
            block_states.len(),
        )?;
        let n = self.n;
        let eta_time = &block_states[Self::BLOCK_TIME].eta;
        let eta_t_raw = &block_states[Self::BLOCK_THRESHOLD].eta;
        let eta_ls_raw = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        let etaw = self
            .x_link_wiggle
            .as_ref()
            .map(|_| &block_states[Self::BLOCK_LINK_WIGGLE].eta);
        if eta_time.len() != 3 * n {
            return Err(SurvivalLocationScaleError::DimensionMismatch {
                reason: format!(
                    "survival location-scale time eta length mismatch: got {}, expected {}",
                    eta_time.len(),
                    3 * n
                ),
            }
            .into());
        }
        // For time-varying blocks the stacked design is
        // [exit_design; entry_design; derivative_exit_design], giving eta of
        // length 3n. For time-invariant blocks eta is length n.
        let (eta_t_exit, eta_t_entry, eta_t_deriv_exit) = if self.x_threshold_entry.is_some() {
            if eta_t_raw.len() != 3 * n {
                return Err(SurvivalLocationScaleError::DimensionMismatch {
                    reason: format!(
                        "time-varying threshold eta length mismatch: got {}, expected {}",
                        eta_t_raw.len(),
                        3 * n
                    ),
                }
                .into());
            }
            (
                eta_t_raw.slice(s![0..n]),
                eta_t_raw.slice(s![n..2 * n]),
                Some(eta_t_raw.slice(s![2 * n..3 * n])),
            )
        } else {
            if eta_t_raw.len() != n {
                return Err(SurvivalLocationScaleError::DimensionMismatch {
                    reason: format!(
                        "threshold eta length mismatch: got {}, expected {n}",
                        eta_t_raw.len()
                    ),
                }
                .into());
            }
            (eta_t_raw.slice(s![0..n]), eta_t_raw.slice(s![0..n]), None)
        };
        let (eta_ls_exit, eta_ls_entry, eta_ls_deriv_exit) = if self.x_log_sigma_entry.is_some() {
            if eta_ls_raw.len() != 3 * n {
                return Err(SurvivalLocationScaleError::DimensionMismatch {
                    reason: format!(
                        "time-varying log-sigma eta length mismatch: got {}, expected {}",
                        eta_ls_raw.len(),
                        3 * n
                    ),
                }
                .into());
            }
            (
                eta_ls_raw.slice(s![0..n]),
                eta_ls_raw.slice(s![n..2 * n]),
                Some(eta_ls_raw.slice(s![2 * n..3 * n])),
            )
        } else {
            if eta_ls_raw.len() != n {
                return Err(SurvivalLocationScaleError::DimensionMismatch {
                    reason: format!(
                        "log-sigma eta length mismatch: got {}, expected {n}",
                        eta_ls_raw.len()
                    ),
                }
                .into());
            }
            (eta_ls_raw.slice(s![0..n]), eta_ls_raw.slice(s![0..n]), None)
        };
        if let Some(w) = etaw
            && w.len() != n
        {
            return Err(SurvivalLocationScaleError::DimensionMismatch {
                reason: format!(
                    "survival location-scale wiggle eta length mismatch: got {}, expected {n}",
                    w.len()
                ),
            }
            .into());
        }
        // The time block's solver design stacks `[entry; exit; derivative_exit]`
        // (see `prepare.rs`'s `MultiChannelOperator::new`), so the stacked time
        // eta is laid out `[entry(0..n); exit(n..2n); deriv(2n..3n)]`. The first
        // return slot is `h_entry`, the second is `h_exit` (gam#1396): a prior
        // revision read the entry channel from `eta_time[n..2*n]` and the exit
        // channel from `eta_time[0..n]`, transposing the two so the exit-time
        // index was evaluated at the entry predictor and vice versa. That swap
        // left the *value* path self-consistent (every consumer saw the same
        // transposed pair) but mis-paired each index with its design Jacobian
        // (`time_jac_entry`/`time_jac_exit`), so the time-block gradient/Hessian
        // disagreed with a finite-difference of the likelihood whenever the
        // entry and exit designs differ — and the structural-time monotonicity
        // guard saw the wrong exit derivative.
        Ok((
            eta_time.slice(s![0..n]),
            eta_time.slice(s![n..2 * n]),
            eta_time.slice(s![2 * n..3 * n]),
            eta_t_exit,
            eta_ls_exit,
            eta_t_entry,
            eta_ls_entry,
            eta_t_deriv_exit,
            eta_ls_deriv_exit,
            etaw,
        ))
    }

    /// How many shape parameters the inverse link has, when `axis` can be a hyper axis of
    /// the joint fit; `None` when it has none.
    fn link_shape_axes(&self, axis: usize) -> Result<Option<usize>, String> {
        let axes = self.link_param_axis_count()?;
        if axes == 0 {
            return Ok(None);
        }
        if axis >= axes {
            return Err(SurvivalLocationScaleError::DimensionMismatch {
                reason: format!(
                    "inverse-link shape axis {axis} is out of range for a link with {axes} free \
                     parameters"
                ),
            }
            .into());
        }
        if self.x_link_wiggle.is_some() {
            return Err(SurvivalLocationScaleError::InvalidConfiguration {
                reason: "inverse-link shape hyper axes are not available with a link wiggle block"
                    .to_string(),
            }
            .into());
        }
        Ok(Some(axes))
    }

    /// Every row's partial along inverse-link shape axis `axis` of `axes`.
    fn link_shape_partials(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        axis: usize,
        axes: usize,
    ) -> Result<Vec<SurvivalExactRowKernel>, String> {
        let rows = (0..self.n).into_par_iter();
        rows.map(|row| Ok(self.link_shape_partial_rows(dynamic, row, axes)?[axis])).collect()
    }

    /// First-order terms of inverse-link shape axis `axis` as a family-owned
    /// hyper axis (#2904): `objective_psi = ∂(−ℓ)/∂θ`, `score_psi = ∂θ ∇_β(−ℓ)`
    /// and `hessian_psi = ∂θ ∇²_β(−ℓ)`, at fixed β: the score and the Hessian of the row's
    /// partial ([`Self::link_shape_partial_rows`]). `None` when the link has no free
    /// parameters.
    pub(crate) fn link_param_joint_psi_terms(
        &self,
        block_states: &[ParameterBlockState],
        axis: usize,
    ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        let Some(axes) = self.link_shape_axes(axis)? else {
            return Ok(None);
        };
        let dynamic = self.build_dynamic_geometry(block_states)?;
        let partials = self.link_shape_partials(&dynamic, axis, axes)?;
        let parts = |row: usize| Ok(Some(partials[row]));
        let (score_psi, hessian_psi) = if self.has_wiggle() {
            let (channels, rows) = self.wiggle_channels_of(&dynamic, parts)?;
            (
                channels.gradient::<SLS_WIGGLE_K, _>(&rows)?,
                channels.hessian::<SLS_WIGGLE_K, _>(&rows)?,
            )
        } else {
            let (channels, rows) = self.plain_channels_of(&dynamic, parts)?;
            (channels.gradient::<SLS_ROW_K, _>(&rows)?, channels.hessian::<SLS_ROW_K, _>(&rows)?)
        };
        Ok(Some(ExactNewtonJointPsiTerms {
            objective_psi: partials.iter().map(|partial| partial.u0[0] + partial.u1[0]).sum(),
            score_psi,
            hessian_psi: hessian_psi.to_dense(),
            hessian_psi_operator: None,
        }))
    }

    /// Mixed coefficient drift `D_β H_θ[u]` of the observed information along
    /// inverse-link shape axis `axis` (#2904): the β-directional
    /// derivative of `link_param_joint_psi_terms`' `hessian_psi`, which the
    /// explicit-ψ Jeffreys score correction and curvature drift read along every
    /// coefficient axis. `None` when the link has no free parameters.
    pub(crate) fn link_param_joint_psihessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        axis: usize,
        d: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let Some(axes) = self.link_shape_axes(axis)? else {
            return Ok(None);
        };
        let dynamic = self.build_dynamic_geometry(block_states)?;
        let partials = self.link_shape_partials(&dynamic, axis, axes)?;
        let parts = |row: usize| Ok(Some(partials[row]));
        let drift = if self.has_wiggle() {
            hessian_along::<SLS_WIGGLE_K, _>(&self.wiggle_channels_of(&dynamic, parts)?, d)
        } else {
            hessian_along::<SLS_ROW_K, _>(&self.plain_channels_of(&dynamic, parts)?, d)
        };
        drift.map(Some)
    }

    /// The predictor state of `row` in `dynamic`: the one construction every
    /// likelihood consumer shares, so the scaled time channels and the log
    /// rate scale cannot be paired with the wrong row or left out.
    #[inline]
    pub(crate) fn row_predictor_state_at(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        row: usize,
    ) -> SurvivalPredictorState {
        survival_predictor_state(
            dynamic.hs_entry[row],
            dynamic.hs_exit[row],
            dynamic.time_rate_exit[row],
            dynamic.q_entry[row],
            dynamic.q_exit[row],
            dynamic.qdot_exit[row],
            -dynamic.eta_ls_exit[row],
            self.entry_active[row],
        )
    }
}

/// Scalar chain-rule derivatives of
/// q(eta_t, eta_ls) = -eta_t * exp(-eta_ls).
///
/// Returns (q_t, q_ls, q_tl, q_ll, q_tl_ls, q_ll_ls) — the full set of
/// partials up to third order needed by both the survival and GAMLSS engines.
#[inline]
pub(crate) fn q_chain_derivs_scalar(eta_t: f64, eta_ls: f64) -> (f64, f64, f64, f64, f64, f64) {
    let inv_sigma = exp_sigma_inverse_from_eta_scalar(eta_ls);
    let q = -safe_product(eta_t, inv_sigma);
    (-inv_sigma, -q, inv_sigma, q, -inv_sigma, -q)
}

#[cfg(test)]
mod fifth_order_lowering_tests {
    use super::*;

    // `log S(u) = −e^{A u}`, `log φ(u) = −e^{B u} − C u²`, `log g`: every stack
    // is closed-form at any index, so a kernel rebuilt at a moved primary point
    // is exact and a difference of the fourth order isolates the fifth.
    const A: f64 = 0.7;
    const B: f64 = 0.4;
    const C: f64 = 0.15;
    const W: f64 = 1.27;

    fn kernel_at(point: &[f64; SLS_ROW_K], d: f64) -> SurvivalExactRowKernel {
        let [h0, h1, hdot, eta_t_exit, eta_t_entry, eta_t_deriv, eta_ls_exit, eta_ls_entry, eta_ls_deriv] =
            *point;
        let u0 = (h0 - eta_t_entry) * (-eta_ls_entry).exp();
        let u1 = (h1 - eta_t_exit) * (-eta_ls_exit).exp();
        let g = hdot - eta_t_deriv - (h1 - eta_t_exit) * eta_ls_deriv;
        let exponential = |rate: f64, u: f64| -> [f64; 6] {
            std::array::from_fn(|order| rate.powi(order as i32) * (rate * u).exp())
        };
        let (entry, exit, density) = (exponential(A, u0), exponential(A, u1), exponential(B, u1));
        let square = [C * u1 * u1, 2.0 * C * u1, 2.0 * C, 0.0, 0.0, 0.0];
        SurvivalExactRowKernel {
            u0: entry.map(|value| -W * value),
            u1: std::array::from_fn(|order| {
                W * (1.0 - d) * exit[order] + W * d * (density[order] + square[order])
            }),
            g: guarded_log_jet(g, f64::MIN_POSITIVE).map(|value| -W * d * value),
            log_scale: W * d,
            log_likelihood: 0.0,
        }
    }

    /// #2677: the generated fifth order is the directional derivative of the
    /// generated fourth. Along `w`, a five-point difference of
    /// `Σ ℓ_abcd u_c v_d` with the kernel rebuilt at each moved point reproduces
    /// `Σ ℓ_abcde u_c v_d w_e` on censored, event and fractional rows, and the
    /// lowering is symmetric in its three directions.
    #[test]
    fn sls_generated_fifth_is_the_directional_derivative_of_the_fourth_2677() {
        let point: [f64; SLS_ROW_K] = [-0.37, 0.41, 1.31, 0.23, -0.18, 0.12, 0.09, -0.06, 0.07];
        let dir_u: [f64; SLS_ROW_K] = [0.7, -1.3, 0.4, 0.6, -0.5, 0.9, -0.2, 0.3, -0.8];
        let dir_v: [f64; SLS_ROW_K] = [-0.4, 0.6, 1.1, -0.2, 0.8, -0.7, 0.5, -0.9, 0.1];
        let dir_w: [f64; SLS_ROW_K] = [0.3, 0.5, -0.6, -0.9, 0.2, 0.4, 0.8, -0.5, -0.3];
        for d in [0.0, 1.0, 0.37] {
            let kernel = kernel_at(&point, d);
            let exact = sls_row_fifth_generated(&point, &kernel, &dir_u, &dir_v, &dir_w);
            let fourth_at = |t: f64| {
                let moved: [f64; SLS_ROW_K] =
                    std::array::from_fn(|axis| point[axis] + t * dir_w[axis]);
                sls_row_fourth_generated(&moved, &kernel_at(&moved, d), &dir_u, &dir_v)
            };
            let h = 1.0e-3;
            let (plus2, plus, minus, minus2) =
                (fourth_at(2.0 * h), fourth_at(h), fourth_at(-h), fourth_at(-2.0 * h));
            let mut largest = 0.0_f64;
            for a in 0..SLS_ROW_K {
                for b in 0..SLS_ROW_K {
                    let difference = (-plus2[a][b] + 8.0 * plus[a][b] - 8.0 * minus[a][b]
                        + minus2[a][b])
                        / (12.0 * h);
                    largest = largest.max(exact[a][b].abs());
                    let band = 1.0e-6 * exact[a][b].abs().max(difference.abs()).max(1.0);
                    assert!(
                        (exact[a][b] - difference).abs() <= band,
                        "d={d} fifth[{a}][{b}]: generated {:+.15e}, difference {difference:+.15e}",
                        exact[a][b],
                    );
                }
            }
            assert!(
                largest > 1.0e-2,
                "d={d}: the fifth contraction is too small ({largest:.3e}) for the agreement \
                 to say anything"
            );
            let rotated = sls_row_fifth_generated(&point, &kernel, &dir_w, &dir_u, &dir_v);
            for a in 0..SLS_ROW_K {
                for b in 0..SLS_ROW_K {
                    let band = 1.0e-11 * exact[a][b].abs().max(1.0);
                    assert!(
                        (exact[a][b] - rotated[a][b]).abs() <= band,
                        "d={d} fifth[{a}][{b}] depends on the direction order: {:+.15e} vs {:+.15e}",
                        exact[a][b],
                        rotated[a][b],
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod row_lowering_tests {
    use super::*;
    use gam_math::jet_scalar::Order2;
    use gam_math::paired_timing::{SpeedGate, batched, paired_interleaved};

    type Channels = (f64, [f64; SLS_ROW_K], [[f64; SLS_ROW_K]; SLS_ROW_K]);

    /// A row of weight 1.3 with made-up parts, for the event indicator `d`.
    fn fixture(d: f64) -> ([f64; SLS_ROW_K], SurvivalExactRowKernel) {
        let survival = [-1.1, -0.9, 0.4, -0.18, 0.08, -0.03];
        let density = [-1.4, -0.6, -1.0, 0.0, 0.0, 0.0];
        let kernel = SurvivalExactRowKernel {
            u0: [-0.8, -0.7, 0.3, -0.12, 0.05, -0.02].map(|value| 1.3 * value),
            u1: std::array::from_fn(|k| -1.3 * ((1.0 - d) * survival[k] + d * density[k])),
            g: [-0.2, 1.4, -1.96, 5.488, -23.0496, 129.07776].map(|value| -1.3 * d * value),
            log_scale: 1.3 * d,
            log_likelihood: 0.0,
        };
        ([0.4, -0.7, 0.2, 0.8, -0.35, 0.11, -0.25, 0.31, -0.17], kernel)
    }

    /// The row program over the generic dense tower.
    fn dense(p: &[f64; SLS_ROW_K], kernel: &SurvivalExactRowKernel) -> Channels {
        let vars: [Order2<SLS_ROW_K>; SLS_ROW_K] =
            std::array::from_fn(|axis| Order2::variable(p[axis], axis));
        sls_row_nll(&vars, kernel).into_channels()
    }

    fn assert_close(actual: f64, expected: f64, what: &str) {
        let band = 1e-12 * actual.abs().max(expected.abs()).max(1.0);
        assert!((actual - expected).abs() <= band, "{what}: {actual:+.16e} against {expected:+.16e}");
    }

    /// The generated value, gradient and Hessian and the packed Hessian pairs at `p`
    /// against `expected`.
    fn assert_lowerings(
        p: &[f64; SLS_ROW_K],
        kernel: &SurvivalExactRowKernel,
        expected: &Channels,
        what: &str,
    ) {
        let (value, gradient, hessian) = sls_row_vgh_generated(p, kernel);
        assert_close(value, expected.0, &format!("{what}: value"));
        for i in 0..SLS_ROW_K {
            assert_close(gradient[i], expected.1[i], &format!("{what}: gradient[{i}]"));
            for j in 0..SLS_ROW_K {
                assert_close(hessian[i][j], expected.2[i][j], &format!("{what}: Hessian[{i},{j}]"));
            }
        }
        let pairs = sls_row_hessian_pairs_compiled(p, kernel);
        for (pair, (i, j)) in pairs.into_iter().zip(SLS_HESSIAN_PAIRS) {
            assert_close(pair, expected.2[i][j], &format!("{what}: pair ({i},{j})"));
        }
    }

    #[test]
    fn the_generated_row_is_the_dense_towers_932() {
        for d in [0.0, 0.37, 1.0] {
            let (p, kernel) = fixture(d);
            assert_lowerings(&p, &kernel, &dense(&p, &kernel), &format!("d={d}"));
        }
    }

    /// The value, gradient and Hessian of `sls_row_program` as one would write them by hand.
    /// The time transform and the location enter every index with opposite signs, so one
    /// product serves both. A part that the row doesn't have is skipped, as in the program.
    #[inline(always)]
    fn by_hand(p: &[f64; SLS_ROW_K], kernel: &SurvivalExactRowKernel) -> Channels {
        let mut value = 0.0;
        let mut gradient = [0.0; SLS_ROW_K];
        let mut hessian = [[0.0; SLS_ROW_K]; SLS_ROW_K];
        let mut set = |i: usize, j: usize, entry: f64| {
            hessian[i][j] = entry;
            hessian[j][i] = entry;
        };
        let [part, first, second, ..] = kernel.u0;
        if part != 0.0 || first != 0.0 || second != 0.0 {
            let inv_sigma = (-p[7]).exp();
            let index = (p[0] - p[4]) * inv_sigma;
            let (slope, bend) = (first * inv_sigma, second * index + first);
            let (square, mixed) = (second * inv_sigma * inv_sigma, bend * inv_sigma);
            value += part;
            gradient[0] = slope;
            gradient[4] = -slope;
            gradient[7] = -first * index;
            set(0, 0, square);
            set(0, 4, -square);
            set(4, 4, square);
            set(0, 7, -mixed);
            set(4, 7, mixed);
            set(7, 7, bend * index);
        }
        let residual = p[1] - p[3];
        let (mut slope, mut square) = (0.0, 0.0);
        let [part, first, second, ..] = kernel.u1;
        if part != 0.0 || first != 0.0 || second != 0.0 {
            let inv_sigma = (-p[6]).exp();
            let index = residual * inv_sigma;
            let bend = second * index + first;
            let mixed = bend * inv_sigma;
            value += part;
            slope = first * inv_sigma;
            square = second * inv_sigma * inv_sigma;
            gradient[6] = -first * index;
            set(1, 6, -mixed);
            set(3, 6, mixed);
            set(6, 6, bend * index);
        }
        let [part, first, second, ..] = kernel.g;
        if part != 0.0 || first != 0.0 || second != 0.0 {
            let rate = p[8];
            let (by_rate, by_residual) = (second * rate, second * residual);
            let mixed = by_rate * residual - first;
            value += part;
            slope -= first * rate;
            square += by_rate * rate;
            gradient[2] = first;
            gradient[5] = -first;
            gradient[8] = -first * residual;
            set(1, 2, -by_rate);
            set(2, 3, by_rate);
            set(1, 5, by_rate);
            set(3, 5, -by_rate);
            set(1, 8, mixed);
            set(3, 8, -mixed);
            set(2, 2, second);
            set(2, 5, -second);
            set(5, 5, second);
            set(2, 8, -by_residual);
            set(5, 8, by_residual);
            set(8, 8, by_residual * residual);
        }
        gradient[1] = slope;
        gradient[3] = -slope;
        set(1, 1, square);
        set(1, 3, -square);
        set(3, 3, square);
        if kernel.log_scale != 0.0 {
            value += kernel.log_scale * p[6];
            gradient[6] += kernel.log_scale;
        }
        (value, gradient, hessian)
    }

    /// SPEC.md allows generated derivatives in the product where they are at least as fast
    /// as hand-written ones: this row against [`by_hand`], timed in a release build.
    #[test]
    fn the_generated_row_is_as_fast_as_the_hand_written_one_932() {
        for d in [0.0, 0.37, 1.0] {
            let (p, kernel) = fixture(d);
            assert_lowerings(&p, &kernel, &by_hand(&p, &kernel), &format!("by hand, d={d}"));
        }
        if cfg!(debug_assertions) {
            return;
        }
        // Outlined, so that both sides are called in the same way.
        #[inline(never)]
        fn generated(p: &[f64; SLS_ROW_K], kernel: &SurvivalExactRowKernel) -> Channels {
            sls_row_vgh_generated(p, kernel)
        }
        #[inline(never)]
        fn written(p: &[f64; SLS_ROW_K], kernel: &SurvivalExactRowKernel) -> Channels {
            by_hand(p, kernel)
        }
        type Row = fn(&[f64; SLS_ROW_K], &SurvivalExactRowKernel) -> Channels;
        const ROWS_PER_CALL: usize = 64;
        let mut gate = SpeedGate::open("SLS-ROW-VGH-932");
        for (seed, d) in [(0x9320_5150, 0.0), (0x9320_5151, 1.0)] {
            let (p, kernel) = fixture(d);
            // Every row has an entry scale of its own, and the sum reads what depends on it.
            let rows = |row: Row| {
                batched(ROWS_PER_CALL, move |nudge: f64| {
                    let mut p = p;
                    p[7] += nudge;
                    let (value, gradient, hessian) = row(&p, &kernel);
                    value + gradient[4] + hessian[4][4] + hessian[4][7]
                })
            };
            let timing = paired_interleaved(15, 5_000, seed, rows(generated), rows(written));
            let what = format!("rows_per_call={ROWS_PER_CALL} event={d}");
            gate.not_slower(&what, &timing, "generated", "written by hand");
        }
        gate.finish();
    }

    /// A part that the row doesn't have must not meet its index, whose value and
    /// derivatives overflow in the far tail (#2342).
    #[test]
    fn every_inactive_sls_term_skips_overflowing_index_channels_932() {
        let (rest, whole) = fixture(1.0);
        let absent = [0.0; 6];
        let no_event = SurvivalExactRowKernel { g: absent, log_scale: 0.0, ..whole };
        let only_entry = SurvivalExactRowKernel { u1: absent, ..no_event };
        let no_entry = SurvivalExactRowKernel { u0: absent, ..whole };
        for (what, kernel, moved) in [
            ("no entry", no_entry, vec![(4, 2.0), (7, -1000.0)]),
            ("no exit", only_entry, vec![(6, -1000.0)]),
            ("no event", no_event, vec![(8, f64::INFINITY)]),
        ] {
            let mut p = rest;
            for (axis, value) in moved {
                p[axis] = value;
            }
            let expected = dense(&rest, &kernel);
            assert_lowerings(&p, &kernel, &expected, what);
            let tower = dense(&p, &kernel);
            assert_close(tower.0, expected.0, &format!("{what}: tower value"));
            for (actual, expected) in tower.1.into_iter().zip(expected.1) {
                assert_close(actual, expected, &format!("{what}: tower gradient"));
            }
        }
    }
}
