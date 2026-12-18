use super::*;

use gam_math::jet_scalar::{
    DynamicJetArena, DynamicOrder2, JetScalar, Order2AtomChannels, RuntimeJetScalar,
};
use gam_row_macros::{row_atom, row_program};
use gam_problem::row_reduction::{
    ARROW_ROW_CHUNK, arrow_row_chunk_count, par_reduce_rows, par_try_reduce_rows,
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

/// The composed warp basis and every derivative order the row program's jet
/// composes it at, at one row's entry and exit index. Each inner slice has one
/// entry per wiggle column (`pw` long); bundling the slices keeps
/// [`sls_row_nll_wiggle`] within the argument budget.
///
/// The jet is order 4, so a `compose_unary` stack has five slots, and the row
/// program reads the basis at two places whose stacks are offset by one:
///
/// ```text
///   u0w, u1w = index + Σ βw_j·I_j(index)    stack [I,  I′, I″, I‴, I⁗ ]
///   m₁       = 1 + Σ βw_j·I′_j(q1)          stack [I′, I″, I‴, I⁗, I⁗′]   <- SHIFTED BY ONE
/// ```
///
/// So the entry stack `b_u0` carries five orders (`I … I⁗`) and the exit stack
/// `b_u1` carries SIX (`I … I⁗′`): the exit index feeds both the warp `u1w` and
/// the event-Jacobian slope `m₁`. Every slot is the evaluated derivative of the
/// basis actually built — none is a literal. Slot 4 of the value stack was once
/// the literal `0.0` (exact only for degree ≤ 3), and slot 4 of `m₁`'s stack
/// was once the literal `0.0` (exact only for degree ≤ 4); the composed-warp
/// floor is `4` and is a floor, not a cap, so both literals differentiated a
/// different function than the value at a degree the path admits — the first
/// at the floor itself, the second at any requested degree above it (gam#2695).
/// The ramp evaluator returns exact zeros for orders above the degree, so the
/// evaluated table is bit-identical to the literal wherever the literal was
/// right. A slot that is short changes nothing in the order-2 Hessian and
/// leaves an O(1) error in `row_third_contracted` / `row_fourth_contracted`,
/// which the FD oracle `survival_ls_wiggle_third_and_fourth_directional_match_fd_932`
/// catches (#932).
pub(crate) struct SlsWiggleRowBasis<'b> {
    pub(crate) b_u0: [&'b [f64]; 5],
    pub(crate) b_u1: [&'b [f64]; 6],
}

/// #932 link-wiggle: the survival-LS row NLL extended with the link warp
/// `q = q0 + Σ_j βw_j·B_j(q0)` and the time-derivative coupling
/// `du1/dt = e^{−η_ls}·g`, `g = (hdot − h·η_ls') + m1·qdot0`,
/// `qdot0 = η_t·η_ls' − η_t'`, `m1 = 1 + Σ_j βw_j·B'_j(q0_exit)`, with the time
/// channel scaled like the location (`u = h·e^{−η_ls} + q`, #2695) and the
/// scale's `−η_ls` entering the event log-density linearly, written ONCE over
/// a generic jet scalar (`KW = SLS_ROW_K + pw`). `vars[0..9]` are the base
/// channels (exactly [`sls_row_nll`]); `vars[9..9+pw]` are the wiggle
/// amplitudes βw. The per-row basis stacks are evaluated at the BASE indices
/// (the warp composes the basis onto the index jet) — see
/// [`SlsWiggleRowBasis`] for which orders each stack carries. Bit-identical
/// (modulo association) to the nested witness in
/// `survival_ls_wiggle_joint_hessian_matches_assembler_932`.
pub(crate) fn sls_row_nll_wiggle<'arena, S: RuntimeJetScalar<'arena>>(
    vars: &[S],
    kernel: &SurvivalExactRowKernel,
    pw: usize,
    basis: &SlsWiggleRowBasis<'_>,
) -> S {
    assert_eq!(
        vars.len(),
        SLS_ROW_K + pw,
        "link-wiggle row primary layout mismatch"
    );
    let [b0e, b1e, b2e, b3e, b4e] = basis.b_u0;
    let [b0x, b1x, b2x, b3x, b4x, b5x] = basis.b_u1;
    let inv_sigma_entry = vars[7].neg().exp();
    let q0 = vars[4].mul(&inv_sigma_entry).neg();
    let inv_sigma_exit = vars[6].neg().exp();
    let q1 = vars[3].mul(&inv_sigma_exit).neg();
    let qdot0 = vars[3].mul(&vars[8]).sub(&vars[5]);
    let hs0 = vars[0].mul(&inv_sigma_entry);
    let hs1 = vars[1].mul(&inv_sigma_exit);
    let time_rate = vars[2].sub(&vars[1].mul(&vars[8]));
    let mut q0w = q0.clone();
    let mut q1w = q1.clone();
    let mut m1 = vars[0].constant_like(1.0);
    for j in 0..pw {
        let bw = &vars[SLS_ROW_K + j];
        // The composition stacks are the basis's OWN derivative tower at the
        // current index; `m₁` reads it shifted by one because it is built from
        // `I′` rather than `I`, so its top slot is the FIFTH derivative. That
        // slot is evaluated, not stated: the composed-warp floor of 4 is a
        // floor and not a cap, and at a requested degree ≥ 5 the fifth
        // derivative is not zero (gam#2695).
        q0w = q0w.add(&bw.mul(&q0.compose_unary([b0e[j], b1e[j], b2e[j], b3e[j], b4e[j]])));
        q1w = q1w.add(&bw.mul(&q1.compose_unary([b0x[j], b1x[j], b2x[j], b3x[j], b4x[j]])));
        m1 = m1.add(&bw.mul(&q1.compose_unary([b1x[j], b2x[j], b3x[j], b4x[j], b5x[j]])));
    }
    let u0w = hs0.add(&q0w);
    let u1w = hs1.add(&q1w);
    let g = time_rate.add(&m1.mul(&qdot0));
    // An absent part is skipped; `vars[0]` is a plain seed jet with finite channels, so
    // scaling it by zero is a safe zero of the right type.
    let through_fourth = |[value, d1, d2, d3, d4, _]: [f64; 6]| [value, d1, d2, d3, d4];
    let mut nll = vars[0].scale(0.0);
    for (index, part) in [(&u0w, kernel.u0), (&u1w, kernel.u1), (&g, kernel.g)] {
        if !stack_is_exactly_zero(&part) {
            nll = nll.add(&index.compose_unary(through_fourth(part)));
        }
    }
    if kernel.log_scale != 0.0 {
        nll = nll.add(&vars[6].scale(kernel.log_scale));
    }
    nll
}

/// One saved monotone warp of a survival location-scale ALO row: its
/// coefficients, and its basis and derivatives at the unwarped entry and exit
/// indices of that row.
///
/// The time warp composes `h = h_base + B(h_base) beta` and
/// `h_dot = (1 + B'(h_base) beta) h_dot_base`; the link warp does the same to the
/// standardized residual. The row program composes them inside its order-two
/// jet, because a post-warp Jacobian alone omits score-times-map-Hessian
/// curvature. The exit third derivative is needed at order two because the
/// event-rate multiplier contains `B'`.
pub struct SurvivalLocationScaleAloWiggleInput<'a> {
    pub beta: &'a [f64],
    pub entry_basis: &'a [f64],
    pub entry_basis_d1: &'a [f64],
    pub entry_basis_d2: &'a [f64],
    pub entry_basis_d3: &'a [f64],
    pub exit_basis: &'a [f64],
    pub exit_basis_d1: &'a [f64],
    pub exit_basis_d2: &'a [f64],
    pub exit_basis_d3: &'a [f64],
}

impl SurvivalLocationScaleAloWiggleInput<'_> {
    /// The warp's coefficient count, once every basis row has that many entries.
    fn dimension(&self, warp: &str) -> Result<usize, String> {
        let dimension = self.beta.len();
        if dimension == 0 {
            return Err(format!(
                "survival location-scale ALO {warp} metadata has zero coefficients"
            ));
        }
        for (label, values) in [
            ("entry basis", self.entry_basis),
            ("entry basis d1", self.entry_basis_d1),
            ("entry basis d2", self.entry_basis_d2),
            ("entry basis d3", self.entry_basis_d3),
            ("exit basis", self.exit_basis),
            ("exit basis d1", self.exit_basis_d1),
            ("exit basis d2", self.exit_basis_d2),
            ("exit basis d3", self.exit_basis_d3),
        ] {
            if values.len() != dimension {
                return Err(format!(
                    "survival location-scale ALO {warp} {label} has {} entries; beta has {dimension}",
                    values.len()
                ));
            }
        }
        Ok(dimension)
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
    let time_wiggle_dimension = match input.time_wiggle.as_ref() {
        Some(wiggle) => wiggle.dimension("time-wiggle")?,
        None => 0,
    };
    let link_wiggle_dimension = match input.link_wiggle.as_ref() {
        Some(wiggle) => wiggle.dimension("link-wiggle")?,
        None => 0,
    };
    let dimension = SLS_ROW_K + time_wiggle_dimension + link_wiggle_dimension;
    let mut coordinate_values = vec![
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
    if let Some(wiggle) = input.time_wiggle.as_ref() {
        coordinate_values.extend_from_slice(wiggle.beta);
    }
    if let Some(wiggle) = input.link_wiggle.as_ref() {
        coordinate_values.extend_from_slice(wiggle.beta);
    }
    let coordinate_values = Array1::from_vec(coordinate_values);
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

    let (h_entry, h_exit, hdot_exit) = match input.time_wiggle.as_ref() {
        Some(wiggle) => {
            let mut h_entry = input.h_entry;
            let mut h_exit = input.h_exit;
            let mut derivative_multiplier = 1.0;
            for coefficient in 0..time_wiggle_dimension {
                let beta = wiggle.beta[coefficient];
                h_entry += beta * wiggle.entry_basis[coefficient];
                h_exit += beta * wiggle.exit_basis[coefficient];
                derivative_multiplier += beta * wiggle.exit_basis_d1[coefficient];
            }
            (h_entry, h_exit, derivative_multiplier * input.hdot_exit)
        }
        None => (input.h_entry, input.h_exit, input.hdot_exit),
    };
    let inv_sigma_entry = exp_sigma_inverse_from_eta_scalar(input.eta_log_sigma_entry);
    let inv_sigma_exit = exp_sigma_inverse_from_eta_scalar(input.eta_log_sigma_exit);
    let q_base_entry = -input.eta_threshold_entry * inv_sigma_entry;
    let q_base_exit = -input.eta_threshold_exit * inv_sigma_exit;
    let qdot_base_exit = input.eta_threshold_exit * input.eta_log_sigma_derivative_exit
        - input.eta_threshold_derivative_exit;
    let (q_entry, q_exit, qdot_exit) = match input.link_wiggle.as_ref() {
        Some(wiggle) => {
            let mut q_entry = q_base_entry;
            let mut q_exit = q_base_exit;
            let mut derivative_multiplier = 1.0;
            for coefficient in 0..link_wiggle_dimension {
                let beta = wiggle.beta[coefficient];
                q_entry += beta * wiggle.entry_basis[coefficient];
                q_exit += beta * wiggle.exit_basis[coefficient];
                derivative_multiplier += beta * wiggle.exit_basis_d1[coefficient];
            }
            (q_entry, q_exit, derivative_multiplier * qdot_base_exit)
        }
        None => (q_base_entry, q_base_exit, qdot_base_exit),
    };
    // The scale divides the time transform too (#2695): `u = h·e^{−η_ls} + q`
    // and `du1/dt = e^{−η_ls}·g` with `g = (hdot − h·η_ls') + qdot`.
    let state = survival_predictor_state(
        h_entry * inv_sigma_entry,
        h_exit * inv_sigma_exit,
        hdot_exit - h_exit * input.eta_log_sigma_derivative_exit,
        q_entry,
        q_exit,
        qdot_exit,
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

    let (score, hessian) = match (input.time_wiggle.as_ref(), input.link_wiggle.as_ref()) {
        (None, None) => {
            let primary: [f64; SLS_ROW_K] = coordinate_values
                .as_slice()
                .expect("owned ALO coordinates are contiguous")
                .try_into()
                .expect("non-wiggle coordinate count is nine");
            let (_, score, hessian) = sls_row_vgh_generated(&primary, &kernel);
            (
                Array1::from_vec(score.to_vec()),
                Array2::from_shape_vec(
                    (SLS_ROW_K, SLS_ROW_K),
                    hessian.into_iter().flatten().collect(),
                )
                .expect("fixed survival location-scale Hessian shape"),
            )
        }
        (time_wiggle, link_wiggle) => {
            let arena = DynamicJetArena::new();
            let variables = arena.alloc_slice_fill_with(dimension, |axis| {
                DynamicOrder2::variable(coordinate_values[axis], axis, dimension, &arena)
            });
            let (time_entry, time_exit, time_derivative) = match time_wiggle {
                None => (
                    variables[0].clone(),
                    variables[1].clone(),
                    variables[2].clone(),
                ),
                Some(wiggle) => {
                    let mut entry = variables[0].clone();
                    let mut exit = variables[1].clone();
                    let mut derivative_multiplier = variables[0].constant_like(1.0);
                    for coefficient in 0..time_wiggle_dimension {
                        let beta = &variables[SLS_ROW_K + coefficient];
                        entry = entry.add(&beta.mul(&variables[0].compose_unary([
                            wiggle.entry_basis[coefficient],
                            wiggle.entry_basis_d1[coefficient],
                            wiggle.entry_basis_d2[coefficient],
                            wiggle.entry_basis_d3[coefficient],
                            0.0,
                        ])));
                        exit = exit.add(&beta.mul(&variables[1].compose_unary([
                            wiggle.exit_basis[coefficient],
                            wiggle.exit_basis_d1[coefficient],
                            wiggle.exit_basis_d2[coefficient],
                            wiggle.exit_basis_d3[coefficient],
                            0.0,
                        ])));
                        derivative_multiplier =
                            derivative_multiplier.add(&beta.mul(&variables[1].compose_unary([
                                wiggle.exit_basis_d1[coefficient],
                                wiggle.exit_basis_d2[coefficient],
                                wiggle.exit_basis_d3[coefficient],
                                0.0,
                                0.0,
                            ])));
                    }
                    (entry, exit, derivative_multiplier.mul(&variables[2]))
                }
            };
            let mut likelihood_variables = Vec::with_capacity(SLS_ROW_K + link_wiggle_dimension);
            likelihood_variables.push(time_entry);
            likelihood_variables.push(time_exit);
            likelihood_variables.push(time_derivative);
            likelihood_variables.extend(variables[3..SLS_ROW_K].iter().cloned());
            likelihood_variables.extend(
                variables[SLS_ROW_K + time_wiggle_dimension..]
                    .iter()
                    .cloned(),
            );
            let empty: &[f64] = &[];
            let basis = match link_wiggle {
                None => SlsWiggleRowBasis {
                    b_u0: [empty, empty, empty, empty, empty],
                    b_u1: [empty, empty, empty, empty, empty, empty],
                },
                // The ALO lowering is an ORDER-2 jet, so `compose_unary` reads
                // slots 0..=2 only and the top slots are inert. They are filled
                // with the third derivative the ALO input carries rather than
                // with a fresh literal, so this site states no fourth or fifth
                // derivative it does not have (gam#2695).
                Some(wiggle) => SlsWiggleRowBasis {
                    b_u0: [
                        wiggle.entry_basis,
                        wiggle.entry_basis_d1,
                        wiggle.entry_basis_d2,
                        wiggle.entry_basis_d3,
                        wiggle.entry_basis_d3,
                    ],
                    b_u1: [
                        wiggle.exit_basis,
                        wiggle.exit_basis_d1,
                        wiggle.exit_basis_d2,
                        wiggle.exit_basis_d3,
                        wiggle.exit_basis_d3,
                        wiggle.exit_basis_d3,
                    ],
                },
            };
            let result = sls_row_nll_wiggle(
                &likelihood_variables,
                &kernel,
                link_wiggle_dimension,
                &basis,
            );
            (
                Array1::from_vec(result.g().to_vec()),
                Array2::from_shape_vec((dimension, dimension), result.h().to_vec())
                    .expect("dynamic survival location-scale Hessian shape"),
            )
        }
    };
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

/// #932 link-wiggle joint-Hessian production kernel: the survival-LS joint
/// Hessian, its directional derivatives and the ψ terms for link-wiggle rows, from
/// the per-row schedule in `wiggle_row_schedule` ([`sls_wiggle_row_order2`],
/// [`sls_wiggle_row_third`], [`sls_wiggle_row_fourth`]). Those derive the §13 warp
/// row NLL [`sls_row_nll_wiggle`], whose packed jets are their test oracle and ran
/// 7–30× slower (#3319). The base 9 channels reuse the existing
/// [`SurvivalLsRowKernel`] designs; the βw amplitudes are an IDENTITY map into a
/// wiggle coefficient block appended last. `KW = SLS_ROW_K + pw`.
pub(crate) struct SurvivalLsWiggleRowKernel<'a> {
    pub(crate) base: SurvivalLsRowKernel<'a>,
    pw: usize,
    wiggle_off: usize,
    pub(crate) betaw: Vec<f64>,
    /// Derivatives of the wiggle basis from its value on, at the entry index and
    /// at the exit index ([`SlsWiggleRowBasis`]).
    pub(crate) b_u0: [Array2<f64>; 5],
    pub(crate) b_u1: [Array2<f64>; 6],
}

/// The derivatives of a row of non-positive weight. It carries no likelihood term, and every
/// consumer reads it as a structural zero, not as an error (#4278).
fn set_to_zeros(derivatives: &mut Vec<f64>, len: usize) {
    derivatives.clear();
    derivatives.resize(len, 0.0);
}

/// One parallel fold's accumulator and its reusable row-schedule buffers.
struct SurvivalLsWiggleFold<S> {
    matrix: Array2<f64>,
    scratch: S,
}

impl<'a> SurvivalLsWiggleRowKernel<'a> {
    pub(crate) fn new(
        family: &'a SurvivalLocationScaleFamily,
        dynamic: &'a SurvivalDynamicGeometry,
        deriv_log_scale: f64,
    ) -> Result<Self, String> {
        let base = SurvivalLsRowKernel {
            family,
            dynamic,
            deriv_log_scale,
            offsets: family.joint_block_offsets(),
        };
        let knots = family
            .wiggle_knots
            .as_ref()
            .ok_or("link-wiggle kernel: missing wiggle knots")?;
        let degree = family
            .wiggle_degree
            .ok_or("link-wiggle kernel: missing wiggle degree")?;
        // The link warp is defined on the unwarped AFT index
        // `q = q0 + Σ βw_j B_j(q0)`, then the scaled time transform is added:
        // `u = h·e^{−η_ls} + q`. `dynamic.q_*` already contains the warp, so
        // composing at either that value or `u` would apply βB a second time. The base
        // indices persisted by `build_dynamic_geometry` are the unique centers
        // shared by fit, prediction, and this derivative program.
        let b_u0 = survival_wiggle_derivatives(dynamic.q_base_entry.view(), knots, degree)?;
        let b_u1 = survival_wiggle_derivatives(dynamic.q_base_exit.view(), knots, degree)?;
        let pw = b_u1[0].ncols();
        let design_pw = family
            .x_link_wiggle
            .as_ref()
            .ok_or("link-wiggle kernel: missing wiggle design")?
            .ncols();
        if pw == 0 {
            return Err("link-wiggle kernel: wiggle basis has zero columns".to_string());
        }
        if pw != design_pw {
            return Err(format!(
                "link-wiggle kernel: basis width {pw} does not match design width {design_pw}"
            ));
        }
        // joint_block_offsets() appends the wiggle block last, so its start is
        // the second-to-last offset (offsets = [0, time, +thr, +ls, +wiggle]).
        let wiggle_off = base.offsets[base.offsets.len() - 2];
        // βw is carried on the dynamic geometry (populated from the wiggle block
        // in `build_dynamic_geometry`), so this kernel needs no `block_states` —
        // letting the workspace `_from_parts` directional entry points build it.
        let betaw = dynamic
            .wiggle_beta
            .as_ref()
            .map(|b| b.to_vec())
            .ok_or("link-wiggle kernel: missing wiggle_beta on dynamic geometry")?;
        if betaw.len() != pw {
            return Err(format!(
                "link-wiggle kernel: coefficient width {} does not match basis width {pw}",
                betaw.len()
            ));
        }
        Ok(Self {
            base,
            pw,
            wiggle_off,
            betaw,
            b_u0,
            b_u1,
        })
    }

    #[inline]
    fn primary_dimension(&self) -> usize {
        SLS_ROW_K + self.pw
    }

    /// The row's composed-warp basis stacks at the base entry and exit indices.
    fn row_basis(&self, row: usize) -> SlsWiggleRowBasis<'_> {
        fn slice(basis: &Array2<f64>, row: usize) -> &[f64] {
            basis.row(row).to_slice().expect("a basis row is contiguous")
        }
        SlsWiggleRowBasis {
            b_u0: self.b_u0.each_ref().map(|basis| slice(basis, row)),
            b_u1: self.b_u1.each_ref().map(|basis| slice(basis, row)),
        }
    }

    /// Per-(channel, row) coefficient-block + dense design row, length KW.
    /// Base channels delegate to [`SurvivalLsRowKernel`]; βw channels map to the
    /// wiggle block with a unit (identity) row `e_b`.
    fn jrow(&self, ch: usize, row: usize) -> Option<(usize, Array1<f64>)> {
        if ch < SLS_ROW_K {
            let blk = self.base.channel_block(ch)?;
            let r = self.base.channel_row(ch, row)?;
            Some((self.base.offsets[blk], r))
        } else {
            let b = ch - SLS_ROW_K;
            let mut e = Array1::<f64>::zeros(self.pw);
            e[b] = 1.0;
            Some((self.wiggle_off, e))
        }
    }

    fn n_rows(&self) -> usize {
        self.base.family.n
    }

    fn n_coefficients(&self) -> usize {
        self.wiggle_off + self.pw
    }

    fn jacobian_action(&self, row: usize, d_beta: &[f64]) -> Vec<f64> {
        let base = crate::row_kernel::RowKernel::jacobian_action(
            &self.base,
            row,
            &d_beta[..self.wiggle_off],
        );
        base.into_iter()
            .chain((0..self.pw).map(|b| d_beta[self.wiggle_off + b]))
            .collect()
    }

    fn add_pullback_hessian(&self, row: usize, h: &[f64], target: &mut Array2<f64>) {
        let dimension = self.primary_dimension();
        assert_eq!(h.len(), dimension * dimension);
        let channels = (0..dimension).map(|ch| self.jrow(ch, row)).collect::<Vec<_>>();
        add_channel_pullback(&channels, |a, b| h[a * dimension + b], target);
    }

    /// The row's gradient and Hessian over the `KW` primaries, into
    /// `scratch.gradient` / `scratch.hessian` ([`sls_wiggle_row_order2`]).
    pub(crate) fn row_order2(
        &self,
        row: usize,
        scratch: &mut SlsWiggleOrder2Scratch,
    ) -> Result<(), String> {
        let Some((primaries, kernel)) = self.base.row_nll_inputs_opt(row)? else {
            let kw = self.primary_dimension();
            set_to_zeros(&mut scratch.gradient, kw);
            set_to_zeros(&mut scratch.hessian, kw * kw);
            return Ok(());
        };
        let basis = self.row_basis(row);
        sls_wiggle_row_order2(&primaries, &self.betaw, &kernel, &basis, scratch);
        Ok(())
    }

    /// The row's third derivative contracted with the primary direction `dir`,
    /// into `scratch.third` ([`sls_wiggle_row_third`]).
    fn row_third_contracted(
        &self,
        row: usize,
        dir: &[f64],
        scratch: &mut SlsWiggleThirdScratch,
    ) -> Result<(), String> {
        assert_eq!(dir.len(), self.primary_dimension());
        let Some((primaries, kernel)) = self.base.row_nll_inputs_opt(row)? else {
            let kw = self.primary_dimension();
            set_to_zeros(&mut scratch.third, kw * kw);
            return Ok(());
        };
        let basis = self.row_basis(row);
        sls_wiggle_row_third(&primaries, &self.betaw, &kernel, &basis, dir, scratch);
        Ok(())
    }

    /// The row's fourth derivative contracted with the primary directions `dir_u`
    /// and `dir_v`, into `scratch.fourth` ([`sls_wiggle_row_fourth`]).
    fn row_fourth_contracted(
        &self,
        row: usize,
        dir_u: &[f64],
        dir_v: &[f64],
        scratch: &mut SlsWiggleFourthScratch,
    ) -> Result<(), String> {
        assert_eq!(dir_u.len(), self.primary_dimension());
        assert_eq!(dir_v.len(), self.primary_dimension());
        let Some((primaries, kernel)) = self.base.row_nll_inputs_opt(row)? else {
            let kw = self.primary_dimension();
            set_to_zeros(&mut scratch.fourth, kw * kw);
            return Ok(());
        };
        let basis = self.row_basis(row);
        sls_wiggle_row_fourth(
            &primaries, &self.betaw, &kernel, &basis, dir_u, dir_v, scratch,
        );
        Ok(())
    }

    /// `Σ_i J_iᵀ M_i J_i`, with `M_i` the `KW × KW` matrix that `row_matrix`
    /// leaves in the scratch buffers.
    fn pullback_sum<S: Send>(
        &self,
        scratch: impl Fn() -> S + Send + Sync,
        row_matrix: impl for<'s> Fn(usize, &'s mut S) -> Result<&'s [f64], String> + Send + Sync,
    ) -> Result<Array2<f64>, String> {
        let p = self.n_coefficients();
        let mut fold = par_try_reduce_rows(
            self.n_rows(),
            || SurvivalLsWiggleFold {
                matrix: Array2::zeros((p, p)),
                scratch: scratch(),
            },
            |mut acc, row| {
                let matrix = row_matrix(row, &mut acc.scratch)?;
                self.add_pullback_hessian(row, matrix, &mut acc.matrix);
                Ok::<_, String>(acc)
            },
            |mut a, b| {
                a.matrix += &b.matrix;
                Ok(a)
            },
        )?;
        // Each triangle has its own accumulation, so the sum is symmetric only up to rounding, and
        // the consumer that eigendecomposes it declares `Mirrored`, whose band is zero (gam#1561).
        mirror_pullback_in_place(&mut fold.matrix);
        Ok(fold.matrix)
    }

    fn hessian_dense(&self) -> Result<Array2<f64>, String> {
        self.pullback_sum(SlsWiggleOrder2Scratch::new, |row, scratch| {
            self.row_order2(row, scratch)?;
            Ok(scratch.hessian.as_slice())
        })
    }

    fn directional_derivative_dense(
        &self,
        d_beta: &[f64],
    ) -> Result<Array2<f64>, String> {
        assert_eq!(d_beta.len(), self.n_coefficients());
        self.pullback_sum(SlsWiggleThirdScratch::new, |row, scratch| {
            self.row_third_contracted(row, &self.jacobian_action(row, d_beta), scratch)?;
            Ok(scratch.third.as_slice())
        })
    }

    fn second_directional_derivative_dense(
        &self,
        d_beta_u: &[f64],
        d_beta_v: &[f64],
    ) -> Result<Array2<f64>, String> {
        assert_eq!(d_beta_u.len(), self.n_coefficients());
        assert_eq!(d_beta_v.len(), self.n_coefficients());
        self.pullback_sum(SlsWiggleFourthScratch::new, |row, scratch| {
            let direction_u = self.jacobian_action(row, d_beta_u);
            let direction_v = self.jacobian_action(row, d_beta_v);
            self.row_fourth_contracted(row, &direction_u, &direction_v, scratch)?;
            Ok(scratch.fourth.as_slice())
        })
    }
}

/// Assemble the link-wiggle joint Hessian from the runtime-width row schedule
/// ([`sls_wiggle_row_order2`]). The primary dimension is exactly `SLS_ROW_K + pw`;
/// no arity dispatch is involved.
pub(crate) fn survival_ls_wiggle_joint_hessian_dense(
    family: &SurvivalLocationScaleFamily,
    dynamic: &SurvivalDynamicGeometry,
    deriv_log_scale: f64,
) -> Result<Array2<f64>, String> {
    let kernel = SurvivalLsWiggleRowKernel::new(family, dynamic, deriv_log_scale)?;
    kernel.hessian_dense()
}

/// Assemble the single-source link-wiggle FIRST directional derivative
/// `Σ_c ℓ_{abc} dir_c =
/// (D_dir H)[a][b]` of the §13 warp row NLL ([`sls_wiggle_row_third`], held to the
/// jet oracle over [`sls_row_nll_wiggle`]), pulled back into coefficient space by
/// the SAME `JᵀHJ` the joint-Hessian path uses. The convention matches the
/// non-wiggle base path, which routes its directional through the identical
/// `row_kernel_directional_derivative` free function.
pub(crate) fn survival_ls_wiggle_directional_derivative_dense(
    family: &SurvivalLocationScaleFamily,
    dynamic: &SurvivalDynamicGeometry,
    deriv_log_scale: f64,
    d_beta: &[f64],
) -> Result<Array2<f64>, String> {
    let kernel = SurvivalLsWiggleRowKernel::new(family, dynamic, deriv_log_scale)?;
    kernel.directional_derivative_dense(d_beta)
}

/// Assemble the single-source link-wiggle SECOND directional derivative
/// `Σ_cd ℓ_{abcd} u_c
/// v_d` of the §13 warp row NLL ([`sls_wiggle_row_fourth`], held to the jet oracle
/// over [`sls_row_nll_wiggle`]), pulled back by the same `JᵀHJ`.
pub(crate) fn survival_ls_wiggle_second_directional_derivative_dense(
    family: &SurvivalLocationScaleFamily,
    dynamic: &SurvivalDynamicGeometry,
    deriv_log_scale: f64,
    d_beta_u: &[f64],
    d_beta_v: &[f64],
) -> Result<Array2<f64>, String> {
    let kernel = SurvivalLsWiggleRowKernel::new(family, dynamic, deriv_log_scale)?;
    kernel.second_directional_derivative_dense(d_beta_u, d_beta_v)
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

/// Make a pullback's two triangles ONE rounded value per off-diagonal pair, as
/// [`gam_linalg::roundoff::SymmetricAssembly::Mirrored`] requires of the matrix
/// that declares it (gam#1561, gam#3090).
///
/// `add_pullback_hessian` accumulates entry `(i, j)` and entry `(j, i)` in separate passes of its
/// channel loop: the same products, associated and ordered differently, so wherever two channels
/// share a coefficient block the two triangles differ in their last bits. Both get their average,
/// which is at least as close to the exact value as the worse of them.
pub(crate) fn mirror_pullback_in_place(matrix: &mut Array2<f64>) {
    let p = matrix.nrows();
    for i in 0..p {
        for j in (i + 1)..p {
            let averaged = (matrix[[i, j]] + matrix[[j, i]]) * 0.5;
            matrix[[i, j]] = averaged;
            matrix[[j, i]] = averaged;
        }
    }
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

    /// Whether [`SurvivalLsRowKernel`] carries this family's directional derivatives.
    #[inline]
    pub(crate) fn row_kernel_directional_supported(&self) -> bool {
        // The link wiggle's Jacobian depends on β and has a runtime width; its rows belong to
        // [`SurvivalLsWiggleRowKernel`].
        self.x_link_wiggle.is_none()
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

        if self.x_link_wiggle.is_some() {
            return Err(SurvivalLocationScaleError::InternalInvariant {
                reason: "the packed 24-pair survival-LS plan requires fixed non-wiggle geometry"
                    .to_string(),
            }
            .into());
        }

        let threshold_exit = self.x_threshold.to_dense_cow();
        let threshold_entry = self
            .x_threshold_entry
            .as_ref()
            .map(DesignMatrix::to_dense_cow);
        let threshold_deriv = self
            .x_threshold_deriv
            .as_ref()
            .map(DesignMatrix::to_dense_cow);
        let log_sigma_exit = self.x_log_sigma.to_dense_cow();
        let log_sigma_entry = self
            .x_log_sigma_entry
            .as_ref()
            .map(DesignMatrix::to_dense_cow);
        let log_sigma_deriv = self
            .x_log_sigma_deriv
            .as_ref()
            .map(DesignMatrix::to_dense_cow);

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
        let [basis, basis_d1, basis_d2, basis_d3] =
            survival_wiggle_derivatives(q0, knots, degree)?;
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
        let d3q_dq03 = fast_av(&basis_d3, &beta_w);
        Ok(Some(SurvivalWiggleGeometry {
            basis,
            basis_d1,
            basis_d2,
            dq_dq0,
            d2q_dq02,
            d3q_dq03,
        }))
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
        let d3 = fast_av(&stack.d3, &beta_w);
        Ok(Some(SurvivalWiggleGeometry {
            basis: stack.value,
            basis_d1: stack.d1,
            basis_d2: stack.d2,
            dq_dq0: dq,
            d2q_dq02: d2,
            d3q_dq03: d3,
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

    /// First-order terms of inverse-link shape axis `axis` as a family-owned
    /// hyper axis (#2904): `objective_psi = ∂(−ℓ)/∂θ`, `score_psi = ∂θ ∇_β(−ℓ)`
    /// and `hessian_psi = ∂θ ∇²_β(−ℓ)`, at fixed β: the row program on the row's partial
    /// ([`Self::link_shape_partial_rows`]), pulled back through the row Jacobian. `None` when
    /// the link has no free parameters.
    pub(crate) fn link_param_joint_psi_terms(
        &self,
        block_states: &[ParameterBlockState],
        axis: usize,
    ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        use crate::row_kernel::RowKernel;

        let Some(axes) = self.link_shape_axes(axis)? else {
            return Ok(None);
        };
        let dynamic = self.build_dynamic_geometry(block_states)?;
        let kernel = self.survival_ls_row_kernel_rescaled(&dynamic, 0.0);
        let p_total = kernel.n_coefficients();
        let mut objective_psi = 0.0;
        let mut score_psi = vec![0.0; p_total];
        let mut hessian_psi = Array2::<f64>::zeros((p_total, p_total));
        for row in 0..self.n {
            let partial = self.link_shape_partial_rows(&dynamic, row, axes)?[axis];
            let primary = kernel.row_primary_values(row);
            let (value, gradient, hessian) = sls_row_vgh_generated(&primary, &partial);
            objective_psi += value;
            kernel.jacobian_transpose_action(row, &gradient, &mut score_psi);
            kernel.add_pullback_hessian(row, &hessian, &mut hessian_psi);
        }
        Ok(Some(ExactNewtonJointPsiTerms {
            objective_psi,
            score_psi: Array1::from(score_psi),
            hessian_psi,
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
        d_beta_flat: &[f64],
    ) -> Result<Option<Array2<f64>>, String> {
        use crate::row_kernel::RowKernel;

        let Some(axes) = self.link_shape_axes(axis)? else {
            return Ok(None);
        };
        let dynamic = self.build_dynamic_geometry(block_states)?;
        let kernel = self.survival_ls_row_kernel_rescaled(&dynamic, 0.0);
        let p_total = kernel.n_coefficients();
        if d_beta_flat.len() != p_total {
            return Err(SurvivalLocationScaleError::DimensionMismatch {
                reason: format!(
                    "inverse-link shape drift direction has length {}, expected {p_total}",
                    d_beta_flat.len()
                ),
            }
            .into());
        }
        let drift = par_try_reduce_rows(
            self.n,
            || Array2::<f64>::zeros((p_total, p_total)),
            |mut acc, row| -> Result<Array2<f64>, String> {
                let partial = self.link_shape_partial_rows(&dynamic, row, axes)?[axis];
                let primary = kernel.row_primary_values(row);
                let direction = kernel.jacobian_action(row, d_beta_flat);
                let third = sls_row_third_generated(&primary, &partial, &direction);
                kernel.add_pullback_hessian(row, &third, &mut acc);
                Ok(acc)
            },
            |left, right| Ok(left + right),
        )?;
        Ok(Some(drift))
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
mod wiggle_jet_oracle_tests {
    use super::*;

    impl SurvivalLsWiggleRowKernel<'_> {
        /// The jet oracle's order-two row program over [`sls_row_nll_wiggle`] at
        /// this row's primaries and βw. Test-only: production reads the row
        /// schedule ([`sls_wiggle_row_order2`]).
        pub(crate) fn row_jet_order2<'arena>(
            &self,
            row: usize,
            arena: &'arena DynamicJetArena,
        ) -> Result<DynamicOrder2<'arena>, String> {
            // The oracle is handed a row it is meant to differentiate, so a row
            // with no exact kernel is a test-setup error here, not the
            // structural zero production returns.
            let (primaries, kernel) = self
                .base
                .row_nll_inputs_opt(row)?
                .ok_or_else(|| format!("survival location-scale row {row} has no exact kernel"))?;
            let dimension = self.primary_dimension();
            let vars = arena.alloc_slice_fill_with(dimension, |a| {
                let x = if a < SLS_ROW_K {
                    primaries[a]
                } else {
                    self.betaw[a - SLS_ROW_K]
                };
                DynamicOrder2::variable(x, a, dimension, arena)
            });
            let basis = self.row_basis(row);
            Ok(sls_row_nll_wiggle(vars, &kernel, self.pw, &basis))
        }
    }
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
    use gam_math::jet_scalar::{DynamicOneSeed, DynamicTwoSeed, Order2};
    use gam_math::nested_dual::JetField;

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

    /// Assert that a warm reused arena does no allocator work. After one warm row
    /// and a `reset`, the arena's reserved size must not change at any later
    /// `reset` or over any of 64 later rows. The arena grows only by adding a
    /// chunk, its only allocator call, and the compaction in
    /// `DynamicJetArena::reset` fires once, on the first reset.
    fn assert_warm_arena_does_no_allocator_work(
        order: usize,
        row: impl Fn(&DynamicJetArena, f64) -> f64,
    ) {
        let mut arena = DynamicJetArena::new();
        let mut checksum = row(&arena, 0.0);
        arena.reset();
        checksum += row(&arena, 1e-18);
        let warm = arena.allocated_bytes();
        assert!(warm > 0, "order {order}: the warm arena reserved nothing");
        for index in 0..64usize {
            arena.reset();
            assert_eq!(
                arena.allocated_bytes(),
                warm,
                "order {order}: allocator work at reset, the warm arena's reserved size changed \
                 before row {index}"
            );
            checksum += row(&arena, (index + 2) as f64 * 1e-18);
            assert_eq!(
                arena.allocated_bytes(),
                warm,
                "order {order}: allocator work in row {index} of a warm arena"
            );
        }
        assert!(checksum.is_finite(), "order {order}: non-finite checksum");
    }

    /// Positive control for `assert_warm_arena_does_no_allocator_work`: a row
    /// whose allocation doubles on every call must be refused, so a passing count
    /// means the warm arena really did no allocator work.
    #[test]
    #[should_panic(expected = "allocator work")]
    fn warm_arena_count_refuses_a_row_that_grows_the_arena_932() {
        let calls = std::cell::Cell::new(0u32);
        assert_warm_arena_does_no_allocator_work(0, |arena, nudge| {
            let len = 4096usize << calls.get();
            calls.set(calls.get() + 1);
            let slots = arena.alloc_slice_fill_with(len, |index| index as f64 + nudge);
            slots[len - 1]
        });
    }

    /// The wiggle row's program over the packed jets of runtime width, against the same
    /// program over towers whose width `KW = SLS_ROW_K + pw` is fixed at compile time: the
    /// Hessian, the third derivative along one direction and the fourth along two. The
    /// packed jets reuse one arena from row to row.
    #[test]
    fn the_runtime_wiggle_jets_are_the_padded_static_towers_932() {
        use gam_math::jet_scalar::{FixedRuntimeJet, OneSeed, TwoSeed};

        // Small runtime wiggle width so the padded static parity tower is a
        // clean fixed `KW`; production runs this same expression at runtime `pw`.
        const PW: usize = 3;
        const KW: usize = SLS_ROW_K + PW;

        let (p9, kernel) = fixture(1.0);
        let betaw = [0.13_f64, -0.21, 0.07];
        let mut p: [f64; KW] = [0.0; KW];
        p[..SLS_ROW_K].copy_from_slice(&p9);
        p[SLS_ROW_K..].copy_from_slice(&betaw);

        // Per-row warp basis stacks `[B, B', B'', B''', B'''']` at the base entry
        // (`b_u0`) and `[B, …, B''''']` at the exit (`b_u1`) index, one entry per
        // wiggle column. Synthetic but finite; the parity oracle certifies the
        // lowering, not these numbers.
        let b_u0_0 = [0.20_f64, -0.15, 0.09];
        let b_u0_1 = [-0.11_f64, 0.22, -0.07];
        let b_u0_2 = [0.05_f64, -0.03, 0.14];
        let b_u0_3 = [-0.08_f64, 0.06, -0.02];
        let b_u0_4 = [0.03_f64, -0.05, 0.11];
        let b_u1_0 = [0.17_f64, 0.12, -0.19];
        let b_u1_1 = [-0.09_f64, 0.04, 0.13];
        let b_u1_2 = [0.06_f64, -0.11, 0.03];
        let b_u1_3 = [-0.04_f64, 0.08, -0.05];
        // The fourth- and fifth-derivative slots carry real, DISTINCT values
        // rather than a repeat or a zero: this oracle certifies that the dynamic
        // and the padded static lowering agree on the WHOLE tower, so a slot
        // holding the same number as its neighbour could hide a lowering reading
        // the wrong one (gam#2695, which put the true fourth derivative where a
        // literal was, and then the true fifth where `m₁`'s top slot was `0.0`).
        let b_u1_4 = [0.07_f64, -0.02, 0.10];
        let b_u1_5 = [-0.06_f64, 0.09, -0.03];
        let basis = SlsWiggleRowBasis {
            b_u0: [&b_u0_0, &b_u0_1, &b_u0_2, &b_u0_3, &b_u0_4],
            b_u1: [&b_u1_0, &b_u1_1, &b_u1_2, &b_u1_3, &b_u1_4, &b_u1_5],
        };

        let dir_u: [f64; KW] = [
            0.7, -1.3, 0.4, 0.6, -0.5, 0.9, -0.2, 0.3, -0.8, 0.5, -0.6, 0.2,
        ];
        let dir_v: [f64; KW] = [
            -0.4, 0.6, 1.1, -0.2, 0.8, -0.7, 0.5, -0.9, 0.1, -0.3, 0.4, -0.5,
        ];

        let band = |a: f64, b: f64| 1e-11 * a.abs().max(b.abs()).max(1.0);

        // --- Parity oracle, order 2: runtime packed Hessian == padded static. ---
        let arena2 = DynamicJetArena::new();
        let dyn2_vars =
            arena2.alloc_slice_fill_with(KW, |a| DynamicOrder2::variable(p[a], a, KW, &arena2));
        let dyn2 = sls_row_nll_wiggle(dyn2_vars, &kernel, PW, &basis);
        let fix2_vars: Vec<FixedRuntimeJet<Order2<KW>, KW>> = (0..KW)
            .map(|a| FixedRuntimeJet::from_inner(Order2::variable(p[a], a)))
            .collect();
        let fix2 = sls_row_nll_wiggle(&fix2_vars, &kernel, PW, &basis).into_inner();
        assert!(
            (dyn2.value() - fix2.value()).abs() <= band(dyn2.value(), fix2.value()),
            "wiggle order-2 value: dynamic {:+.15e} vs padded-static {:+.15e}",
            dyn2.value(),
            fix2.value(),
        );
        for a in 0..KW {
            for b in 0..KW {
                let d = dyn2.h()[a * KW + b];
                let s = fix2.h()[a][b];
                assert!(
                    (d - s).abs() <= band(d, s),
                    "wiggle order-2 H[{a}][{b}]: dynamic {d:+.15e} vs padded-static {s:+.15e}"
                );
            }
        }

        // --- Parity oracle, order 3: directional third contraction. ---
        let arena3 = DynamicJetArena::new();
        let dyn3_vars = arena3.alloc_slice_fill_with(KW, |a| {
            DynamicOneSeed::seed_direction(p[a], a, dir_u[a], KW, &arena3)
        });
        let dyn3 = sls_row_nll_wiggle(dyn3_vars, &kernel, PW, &basis);
        let dyn3_third = dyn3.contracted_third();
        let fix3_vars: Vec<FixedRuntimeJet<OneSeed<KW>, KW>> = (0..KW)
            .map(|a| FixedRuntimeJet::from_inner(OneSeed::seed_direction(p[a], a, dir_u[a])))
            .collect();
        let fix3_third = sls_row_nll_wiggle(&fix3_vars, &kernel, PW, &basis)
            .into_inner()
            .contracted_third();
        for a in 0..KW {
            for b in 0..KW {
                let d = dyn3_third[a * KW + b];
                let s = fix3_third[a][b];
                assert!(
                    (d - s).abs() <= band(d, s),
                    "wiggle order-3 T[{a}][{b}]: dynamic {d:+.15e} vs padded-static {s:+.15e}"
                );
            }
        }

        // --- Parity oracle, order 4: second-directional fourth contraction. ---
        let arena4 = DynamicJetArena::new();
        let dyn4_vars = arena4.alloc_slice_fill_with(KW, |a| {
            DynamicTwoSeed::seed(p[a], a, dir_u[a], dir_v[a], KW, &arena4)
        });
        let dyn4 = sls_row_nll_wiggle(dyn4_vars, &kernel, PW, &basis);
        let dyn4_fourth = dyn4.contracted_fourth();
        let fix4_vars: Vec<FixedRuntimeJet<TwoSeed<KW>, KW>> = (0..KW)
            .map(|a| FixedRuntimeJet::from_inner(TwoSeed::seed(p[a], a, dir_u[a], dir_v[a])))
            .collect();
        let fix4_fourth = sls_row_nll_wiggle(&fix4_vars, &kernel, PW, &basis)
            .into_inner()
            .contracted_fourth();
        for a in 0..KW {
            for b in 0..KW {
                let d = dyn4_fourth[a * KW + b];
                let s = fix4_fourth[a][b];
                assert!(
                    (d - s).abs() <= band(d, s),
                    "wiggle order-4 F[{a}][{b}]: dynamic {d:+.15e} vs padded-static {s:+.15e}"
                );
            }
        }

        assert_warm_arena_does_no_allocator_work(3, |arena, nudge| {
            let mut pp = p;
            pp[0] += nudge;
            let vars = arena.alloc_slice_fill_with(KW, |a| {
                DynamicOneSeed::seed_direction(pp[a], a, dir_u[a], KW, arena)
            });
            let out = sls_row_nll_wiggle(vars, &kernel, PW, &basis);
            out.value() + out.contracted_third()[0]
        });
        assert_warm_arena_does_no_allocator_work(4, |arena, nudge| {
            let mut pp = p;
            pp[0] += nudge;
            let vars = arena.alloc_slice_fill_with(KW, |a| {
                DynamicTwoSeed::seed(pp[a], a, dir_u[a], dir_v[a], KW, arena)
            });
            let out = sls_row_nll_wiggle(vars, &kernel, PW, &basis);
            out.value() + out.contracted_fourth()[0]
        });
    }
}
