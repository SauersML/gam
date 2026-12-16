//! The exact-Newton joint evaluation methods on the family: dense/gradient
//! dynamic-q evaluation, time-wiggle and
//! flex-no-wiggle directional derivatives, and the blockwise exact-Newton
//! dispatchers (rigid / per-z / flexible / time-wiggle).

use super::*;

impl SurvivalMarginalSlopeFamily {
    pub(crate) fn evaluate_exact_newton_joint_dynamic_q_dense(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        let flex_active = self.effective_flex_active(block_states)?;
        if flex_active {
            self.validate_exact_monotonicity(block_states)?;
        }
        let slices = block_slices(self, block_states);
        let primary = flex_primary_slices(self);
        let p_total = slices.total;
        let identity_blocks = if flex_active {
            flex_identity_block_pairs(&primary, &slices)
        } else {
            vec![]
        };

        type Acc = (f64, Array1<f64>, Array2<f64>);
        // Per-thread accumulator carries a `SurvivalMarginalSlopeDynamicRow`
        // workspace alongside the (nll, gradient, hessian) tuple so the nine
        // Array2/Array1 buffers inside it are reused across all rows assigned
        // to a single rayon worker. At large scale this eliminates the
        // ~80 GB-per-sweep allocator traffic the fresh-allocation path used.
        type AccWithWs = (Acc, SurvivalMarginalSlopeDynamicRow);
        let make_acc = || -> AccWithWs {
            (
                (
                    0.0,
                    Array1::zeros(p_total),
                    Array2::zeros((p_total, p_total)),
                ),
                SurvivalMarginalSlopeDynamicRow::empty_workspace(),
            )
        };

        let final_acc = gam_problem::outer_subsample::RowSet::All.par_try_reduce_fold(
            self.n,
            make_acc,
            |mut acc, row, row_weight| -> Result<_, String> {
                // Full-data pass: `RowSet::All` folds with a literal weight of
                // 1, which is what licenses the unweighted sums below. A
                // Horvitz-Thompson weight from a subsampled row set would bias
                // every accumulated term instead, so refuse rather than
                // silently ignore the argument that carries the premise.
                if row_weight != 1.0 {
                    return Err(format!(
                        "survival marginal-slope joint eval: full-data pass saw row {row} with \
                         Horvitz-Thompson weight {row_weight}, expected 1"
                    ));
                }
                let (state, q_geom) = &mut acc;
                self.row_dynamic_q_geometry_into(row, block_states, q_geom)?;
                let (row_nll, f_pi, f_pipi) = if flex_active {
                    self.compute_row_flex_primary_gradient_hessian_exact(
                        row,
                        block_states,
                        q_geom,
                        &primary,
                    )?
                } else {
                    self.compute_row_primary_gradient_hessian_uncached(row, block_states)?
                };
                state.0 -= row_nll;
                self.accumulate_dynamic_q_joint_row(
                    row,
                    &slices,
                    q_geom,
                    f_pi.view(),
                    f_pipi.view(),
                    &identity_blocks,
                    &mut state.1,
                    &mut state.2,
                )?;
                Ok(acc)
            },
            |mut left, right| -> Result<_, String> {
                left.0.0 += right.0.0;
                left.0.1 += &right.0.1;
                left.0.2 += &right.0.2;
                Ok(left)
            },
        )?;
        Ok(final_acc.0)
    }

    pub(crate) fn evaluate_exact_newton_joint_dense(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        if self.effective_flex_active(block_states)? || self.flex_timewiggle_active() {
            self.evaluate_exact_newton_joint_dynamic_q_dense(block_states)
        } else {
            in_slope_frame!(self, P, Frame, {
                let kern = SurvivalMarginalSlopeRowKernel::<P, Frame>::new(
                    self.clone(),
                    block_states.to_vec(),
                );
                let rows = crate::row_kernel::RowSet::All;
                let cache = build_row_kernel_cache(&kern, &rows)?;
                Ok((
                    row_kernel_log_likelihood(&cache, &rows),
                    -row_kernel_gradient(&kern, &cache, &rows),
                    row_kernel_hessian_dense(&kern, &cache, &rows)?,
                ))
            })
        }
    }

    pub(crate) fn evaluate_exact_newton_joint_gradient_dynamic_q(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>), String> {
        let flex_active = self.effective_flex_active(block_states)?;
        let slices = block_slices(self, block_states);
        let primary = flex_primary_slices(self);
        let identity_blocks = if flex_active {
            flex_identity_block_pairs(&primary, &slices)
        } else {
            vec![]
        };
        type Acc = (f64, Array1<f64>);
        let make_acc = || -> Acc { (0.0, Array1::zeros(slices.total)) };

        gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            self.n,
            |range| -> Result<_, String> {
                let mut acc = make_acc();
                for row in range {
                    let q_geom = self.row_dynamic_q_gradient(row, block_states)?;
                    let (row_nll, f_pi) = if flex_active {
                        self.compute_row_flex_primary_gradient_exact(
                            row,
                            block_states,
                            &q_geom,
                            &primary,
                        )?
                    } else {
                        let (nll, grad, _) =
                            self.compute_row_primary_gradient_hessian_uncached(row, block_states)?;
                        (nll, grad)
                    };
                    acc.0 -= row_nll;
                    self.accumulate_dynamic_q_core_gradient_first_order(
                        row,
                        &slices,
                        &q_geom,
                        f_pi.slice(s![0..self.core_primary_dimension()]),
                        &mut acc.1,
                    )?;
                    for (primary_range, joint_range) in &identity_blocks {
                        for local in 0..primary_range.len() {
                            acc.1[joint_range.start + local] -= f_pi[primary_range.start + local];
                        }
                    }
                    // The absorbed influence offset loads its coefficients through the row of
                    // `Z̃_infl` (#461), as accumulate_dynamic_q_joint_row pulls them back.
                    if flex_active
                        && let (Some(infl_primary), Some(infl_joint), Some(z_tilde)) = (
                            primary.infl,
                            slices.influence.as_ref(),
                            self.influence_absorber.as_ref(),
                        )
                    {
                        for (local, &z) in z_tilde.row(row).iter().enumerate() {
                            acc.1[infl_joint.start + local] -= f_pi[infl_primary] * z;
                        }
                    }
                }
                Ok(acc)
            },
            |mut left, right| -> Result<_, String> {
                left.0 += right.0;
                left.1 += &right.1;
                Ok(left)
            },
        )
        .map(|opt| opt.unwrap_or_else(make_acc))
    }

    /// Exact first directional derivative for flex without timewiggle.
    /// J is constant (no wiggle), so DH[d] = J^T T[u^d] J + Σ (Hu^d)_r K_r.
    /// Scatter one row's directional-derivative primary quantities
    /// (`primary_gradient` = directional change of the primary gradient, i.e.
    /// `H_primary · u`; `primary_hessian` = directional change of the primary
    /// Hessian) through the q-geometry / identity-block pullback into the joint
    /// `acc`. This is the per-row inner body shared by both the
    /// first-directional (`t_ud`, `h_ud`) and second-directional (`q_de`,
    /// `gamma`) flex-no-wiggle paths, and by the batched all-axes Jeffreys
    /// override — so the three callers cannot drift.
    pub(crate) fn accumulate_directional_joint_hessian_row(
        &self,
        row: usize,
        slices: &BlockSlices,
        q_geom: &SurvivalMarginalSlopeDynamicRow,
        identity_blocks: &[(std::ops::Range<usize>, std::ops::Range<usize>)],
        primary_gradient: ndarray::ArrayView1<'_, f64>,
        primary_hessian: ndarray::ArrayView2<'_, f64>,
        acc: &mut Array2<f64>,
    ) -> Result<(), String> {
        // Core q-geometry pullback (Hessian only)
        self.accumulate_dynamic_q_core_hessian(
            row,
            slices,
            q_geom,
            primary_gradient,
            primary_hessian,
            acc,
        )?;
        // Identity block Hessian: cross + diagonal + cross-cross
        for (primary_range, joint_range) in identity_blocks {
            for local in 0..primary_range.len() {
                self.accumulate_identity_primary_cross_hessian(
                    row,
                    slices,
                    q_geom,
                    primary_hessian.slice(s![0..self.core_primary_dimension(), primary_range.start + local]),
                    joint_range,
                    local,
                    acc,
                )?;
            }
            self.add_dense_submatrix(
                acc,
                joint_range,
                joint_range,
                primary_hessian.slice(s![primary_range.clone(), primary_range.clone()]),
            );
        }
        for li in 0..identity_blocks.len() {
            for ri in li + 1..identity_blocks.len() {
                let (lp, lj) = &identity_blocks[li];
                let (rp, rj) = &identity_blocks[ri];
                self.add_dense_symmetric_cross_submatrix(
                    acc,
                    lj,
                    rj,
                    primary_hessian.slice(s![lp.clone(), rp.clone()]),
                );
            }
        }
        // The absorbed influence offset (#461): one primary loading its coefficients through the
        // row of `Z̃_infl`, crossed with the core blocks, with itself and with the identity blocks,
        // as accumulate_dynamic_q_joint_row assembles the joint Hessian.
        if let (Some(infl_primary), Some(infl_joint), Some(z_tilde)) = (
            flex_primary_slices(self).infl,
            slices.influence.as_ref(),
            self.influence_absorber.as_ref(),
        ) {
            let z_row = z_tilde.row(row);
            let core_col =
                primary_hessian.slice(s![0..self.core_primary_dimension(), infl_primary]);
            for (local, &z) in z_row.iter().enumerate() {
                if z != 0.0 {
                    self.accumulate_identity_primary_cross_hessian_scaled(
                        row, slices, q_geom, core_col, z, infl_joint, local, acc,
                    )?;
                }
            }
            let ii_weight = primary_hessian[[infl_primary, infl_primary]];
            if ii_weight != 0.0 {
                for i in 0..z_row.len() {
                    for j in 0..z_row.len() {
                        acc[[infl_joint.start + i, infl_joint.start + j]] +=
                            ii_weight * z_row[i] * z_row[j];
                    }
                }
            }
            for (flex_primary, flex_joint) in identity_blocks {
                for f in 0..flex_primary.len() {
                    let weight = primary_hessian[[flex_primary.start + f, infl_primary]];
                    if weight == 0.0 {
                        continue;
                    }
                    for (i, &z) in z_row.iter().enumerate() {
                        let value = weight * z;
                        acc[[flex_joint.start + f, infl_joint.start + i]] += value;
                        acc[[infl_joint.start + i, flex_joint.start + f]] += value;
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn exact_newton_joint_hessian_directional_derivative_flex_no_wiggle(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        let slices = block_slices(self, block_states);
        let primary = flex_primary_slices(self);
        let p_total = slices.total;
        let identity_blocks = flex_identity_block_pairs(&primary, &slices);
        let result = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            self.n,
            |range| -> Result<Array2<f64>, String> {
                let mut acc = Array2::<f64>::zeros((p_total, p_total));
                for row in range {
                    let q_geom = self.row_dynamic_q_geometry(row, block_states)?;
                    let h_pi = self
                        .compute_row_flex_primary_gradient_hessian_exact(
                            row,
                            block_states,
                            &q_geom,
                            &primary,
                        )?
                        .2;
                    let u_d = self.row_primary_direction_from_flat_dynamic_with_q_geometry(
                        row,
                        block_states,
                        &slices,
                        &q_geom,
                        d_beta_flat,
                    )?;
                    let t_ud =
                        self.row_flex_primary_third_contracted_exact(row, block_states, &u_d)?;
                    let h_ud = h_pi.dot(&u_d);
                    self.accumulate_directional_joint_hessian_row(
                        row,
                        &slices,
                        &q_geom,
                        &identity_blocks,
                        h_ud.view(),
                        t_ud.view(),
                        &mut acc,
                    )?;
                }
                Ok(acc)
            },
            |mut a, b| -> Result<_, String> {
                a += &b;
                Ok(a)
            },
        )?
        .unwrap_or_else(|| Array2::<f64>::zeros((p_total, p_total)));
        Ok(result)
    }

    /// Build-once all-axes variant of
    /// [`Self::exact_newton_joint_hessian_directional_derivative_flex_no_wiggle`].
    ///
    /// The Jeffreys all-axes sweep needs the directional joint-Hessian for each
    /// of the `p` coordinate axes. Calling the single-direction routine `p`
    /// times rebuilds, per row and per axis, the direction-independent flex
    /// geometry (`q`-geometry, primary Hessian, intercept solves, cached
    /// partitions, exact base timepoints) — a `p`-fold redundant cost that is
    /// the #979 flex marginal-slope hot path. This variant builds that geometry
    /// once per row (`FlexThirdRowBase` + the primary Hessian) and contracts it
    /// against each axis, so only the per-axis directional pieces are repeated.
    /// Each output matrix routes through the same per-row assemblers as the
    /// corresponding single-axis call (`row_flex_third_contract_from_base` +
    /// `accumulate_directional_joint_hessian_row`), so it equals that call up to
    /// the cross-row rayon reduction order.
    pub(crate) fn exact_newton_joint_hessian_directional_derivative_flex_no_wiggle_all_axes(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Vec<Array2<f64>>, String> {
        let slices = block_slices(self, block_states);
        let primary = flex_primary_slices(self);
        let p_total = slices.total;
        let identity_blocks = flex_identity_block_pairs(&primary, &slices);
        let zeros = || vec![Array2::<f64>::zeros((p_total, p_total)); p_total];
        let result = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            self.n,
            |range| -> Result<Vec<Array2<f64>>, String> {
                let mut acc = zeros();
                for row in range {
                    // Direction-independent per-row geometry, built once.
                    let q_geom = self.row_dynamic_q_geometry(row, block_states)?;
                    let h_pi = self
                        .compute_row_flex_primary_gradient_hessian_exact(
                            row,
                            block_states,
                            &q_geom,
                            &primary,
                        )?
                        .2;
                    let base =
                        self.build_row_flex_third_base_with_states(row, block_states, &primary)?;
                    // Per-axis: only the primary-direction pullback, the third
                    // contraction against it, and the row accumulation are repeated.
                    for axis_idx in 0..p_total {
                        let mut axis = Array1::<f64>::zeros(p_total);
                        axis[axis_idx] = 1.0;
                        let u_d = self.row_primary_direction_from_flat_dynamic_with_q_geometry(
                            row,
                            block_states,
                            &slices,
                            &q_geom,
                            &axis,
                        )?;
                        let t_ud = self.row_flex_third_contract_from_base(&base, &u_d)?;
                        let h_ud = h_pi.dot(&u_d);
                        self.accumulate_directional_joint_hessian_row(
                            row,
                            &slices,
                            &q_geom,
                            &identity_blocks,
                            h_ud.view(),
                            t_ud.view(),
                            &mut acc[axis_idx],
                        )?;
                    }
                }
                Ok(acc)
            },
            |mut a, b| -> Result<_, String> {
                for (ai, bi) in a.iter_mut().zip(b.into_iter()) {
                    *ai += &bi;
                }
                Ok(a)
            },
        )?
        .unwrap_or_else(zeros);
        Ok(result)
    }

    /// Third directional derivative `D³H[u, v, e_a]` of the joint Hessian along every
    /// coefficient axis, for flex without a time wiggle (gam#2893).
    ///
    /// Without a wiggle `q` is linear in β, so the q-map curvature vanishes and every
    /// primary Jacobian `J` is constant: `D³H[u, v, w] = Jᵀ F₅[J u, J v, J w] J`, with `F₅`
    /// the contracted fifth of the row NLL. `F₅` is linear in its third slot, so each row
    /// contracts once per primary axis, and every coefficient axis combines those matrices
    /// with its own primary image `J e_a` before one pullback.
    pub(crate) fn exact_newton_joint_hessian_third_directional_derivative_flex_no_wiggle_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        d_u: &Array1<f64>,
        d_v: &Array1<f64>,
    ) -> Result<Vec<Array2<f64>>, String> {
        let slices = block_slices(self, block_states);
        let primary = flex_primary_slices(self);
        let p_total = slices.total;
        let identity_blocks = flex_identity_block_pairs(&primary, &slices);
        let zeros = || vec![Array2::<f64>::zeros((p_total, p_total)); p_total];
        let result = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            self.n,
            |range| -> Result<Vec<Array2<f64>>, String> {
                let mut acc = zeros();
                let zero_gradient = Array1::<f64>::zeros(primary.total);
                for row in range {
                    let q_geom = self.row_dynamic_q_geometry(row, block_states)?;
                    let u_pi = self.row_primary_direction_from_flat_dynamic_with_q_geometry(
                        row,
                        block_states,
                        &slices,
                        &q_geom,
                        d_u,
                    )?;
                    let v_pi = self.row_primary_direction_from_flat_dynamic_with_q_geometry(
                        row,
                        block_states,
                        &slices,
                        &q_geom,
                        d_v,
                    )?;
                    let base = self.build_row_flex_fifth_base_with_states(row, block_states, &primary)?;
                    let fifth =
                        self.row_flex_fifth_contract_all_primary_axes_from_base(&base, &u_pi, &v_pi)?;
                    for axis_idx in 0..p_total {
                        let mut axis = Array1::<f64>::zeros(p_total);
                        axis[axis_idx] = 1.0;
                        let w_pi = self.row_primary_direction_from_flat_dynamic_with_q_geometry(
                            row,
                            block_states,
                            &slices,
                            &q_geom,
                            &axis,
                        )?;
                        if w_pi.iter().all(|weight| *weight == 0.0) {
                            continue;
                        }
                        let mut contracted = Array2::<f64>::zeros((primary.total, primary.total));
                        for (primary_axis, &weight) in w_pi.iter().enumerate() {
                            if weight != 0.0 {
                                contracted.scaled_add(weight, &fifth[primary_axis]);
                            }
                        }
                        self.accumulate_directional_joint_hessian_row(
                            row,
                            &slices,
                            &q_geom,
                            &identity_blocks,
                            zero_gradient.view(),
                            contracted.view(),
                            &mut acc[axis_idx],
                        )?;
                    }
                }
                Ok(acc)
            },
            |mut a, b| -> Result<_, String> {
                for (ai, bi) in a.iter_mut().zip(b.into_iter()) {
                    *ai += &bi;
                }
                Ok(a)
            },
        )?
        .unwrap_or_else(zeros);
        Ok(result)
    }

    /// Exact second directional derivative for flex without timewiggle.
    /// J constant ⇒ D²H[d,e] = J^T Q[u^d,u^e] J + Σ (T_d·u^e)_r K_r.
    pub(crate) fn exact_newton_joint_hessiansecond_directional_derivative_flex_no_wiggle(
        &self,
        block_states: &[ParameterBlockState],
        d_u: &Array1<f64>,
        d_v: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        let slices = block_slices(self, block_states);
        let primary = flex_primary_slices(self);
        let p_total = slices.total;
        let identity_blocks = flex_identity_block_pairs(&primary, &slices);
        let result = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            self.n,
            |range| -> Result<Array2<f64>, String> {
                let mut acc = Array2::<f64>::zeros((p_total, p_total));
                for row in range {
                    let q_geom = self.row_dynamic_q_geometry(row, block_states)?;
                    let ud = self.row_primary_direction_from_flat_dynamic_with_q_geometry(
                        row,
                        block_states,
                        &slices,
                        &q_geom,
                        d_u,
                    )?;
                    let ue = self.row_primary_direction_from_flat_dynamic_with_q_geometry(
                        row,
                        block_states,
                        &slices,
                        &q_geom,
                        d_v,
                    )?;
                    let q_de =
                        self.row_flex_primary_fourth_contracted_exact(row, block_states, &ud, &ue)?;
                    let t_d =
                        self.row_flex_primary_third_contracted_exact(row, block_states, &ud)?;
                    let gamma = t_d.dot(&ue);
                    // Hessian-only: accumulate q-core + identity block Hessian
                    self.accumulate_directional_joint_hessian_row(
                        row,
                        &slices,
                        &q_geom,
                        &identity_blocks,
                        gamma.view(),
                        q_de.view(),
                        &mut acc,
                    )?;
                }
                Ok(acc)
            },
            |mut a, b| -> Result<_, String> {
                a += &b;
                Ok(a)
            },
        )?
        .unwrap_or_else(|| Array2::<f64>::zeros((p_total, p_total)));
        Ok(result)
    }

    /// Build-once all-axes variant of
    /// [`Self::exact_newton_joint_hessiansecond_directional_derivative_flex_no_wiggle`]:
    /// `{D²H[u, e_a]}` along every coefficient axis `a` (gam#2893).
    ///
    /// Without a time wiggle `J` is constant, so
    /// `D²H[u, w] = Jᵀ ℓ⁴[Ju, Jw] J + Σ_r (ℓ³[Ju]·Jw)_r K_r`, linear in `Jw`. Each row builds
    /// its flex base once, contracts `ℓ³[Ju]` once and `ℓ⁴[Ju, e_k]` once per primary axis `k`,
    /// and every coefficient axis combines them with its own primary image `J e_a` before the
    /// single-axis assembler. Calling the single-direction routine once per axis rebuilds every
    /// row's base `p` times.
    pub(crate) fn exact_newton_joint_hessian_second_directional_derivative_flex_no_wiggle_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        d_u: &Array1<f64>,
    ) -> Result<Vec<Array2<f64>>, String> {
        let slices = block_slices(self, block_states);
        let primary = flex_primary_slices(self);
        let p_total = slices.total;
        let identity_blocks = flex_identity_block_pairs(&primary, &slices);
        let zeros = || vec![Array2::<f64>::zeros((p_total, p_total)); p_total];
        let result = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            self.n,
            |range| -> Result<Vec<Array2<f64>>, String> {
                let mut acc = zeros();
                for row in range {
                    let q_geom = self.row_dynamic_q_geometry(row, block_states)?;
                    let ud = self.row_primary_direction_from_flat_dynamic_with_q_geometry(
                        row,
                        block_states,
                        &slices,
                        &q_geom,
                        d_u,
                    )?;
                    let base =
                        self.build_row_flex_third_base_with_states(row, block_states, &primary)?;
                    let t_d = self.row_flex_third_contract_from_base(&base, &ud)?;
                    let mut fourth = Vec::with_capacity(primary.total);
                    for primary_axis in 0..primary.total {
                        let mut unit = Array1::<f64>::zeros(primary.total);
                        unit[primary_axis] = 1.0;
                        fourth.push(self.row_flex_fourth_contract_from_base(&base, &ud, &unit)?);
                    }
                    for axis_idx in 0..p_total {
                        let mut axis = Array1::<f64>::zeros(p_total);
                        axis[axis_idx] = 1.0;
                        let ue = self.row_primary_direction_from_flat_dynamic_with_q_geometry(
                            row,
                            block_states,
                            &slices,
                            &q_geom,
                            &axis,
                        )?;
                        if ue.iter().all(|weight| *weight == 0.0) {
                            continue;
                        }
                        let mut q_de = Array2::<f64>::zeros((primary.total, primary.total));
                        for (primary_axis, &weight) in ue.iter().enumerate() {
                            if weight != 0.0 {
                                q_de.scaled_add(weight, &fourth[primary_axis]);
                            }
                        }
                        let gamma = t_d.dot(&ue);
                        self.accumulate_directional_joint_hessian_row(
                            row,
                            &slices,
                            &q_geom,
                            &identity_blocks,
                            gamma.view(),
                            q_de.view(),
                            &mut acc[axis_idx],
                        )?;
                    }
                }
                Ok(acc)
            },
            |mut a, b| -> Result<_, String> {
                for (ai, bi) in a.iter_mut().zip(b.into_iter()) {
                    *ai += &bi;
                }
                Ok(a)
            },
        )?
        .unwrap_or_else(zeros);
        Ok(result)
    }

    pub(crate) fn evaluate_blockwise_exact_newton(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<FamilyEvaluation, String> {
        if self.per_z_slope_active() {
            return self.evaluate_blockwise_exact_newton_per_z(block_states);
        }
        if self.effective_flex_active(block_states)? {
            return self.evaluate_blockwise_exact_newton_flexible(block_states);
        }
        if self.flex_timewiggle_active() {
            return self.evaluate_blockwise_exact_newton_timewiggle(block_states);
        }

        // Every rigid configuration takes the row-kernel block pullback. It is one
        // route at every width, and it runs the channel pair loop a follow-up-varying
        // slope needs (gam#2765).
        self.evaluate_blockwise_exact_newton_dense(block_states)
    }

    pub(crate) fn evaluate_blockwise_exact_newton_per_z(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<FamilyEvaluation, String> {
        if self.effective_flex_active(block_states)? || self.flex_timewiggle_active() {
            return Err(
                "survival marginal-slope per-z slope surfaces currently require the rigid row kernel"
                    .to_string(),
            );
        }
        let slices = block_slices(self, block_states);
        let p_t = slices.time.len();
        let p_m = slices.marginal.len();
        let p_g = slices.slope.len();
        let k = self.score_dim();
        let beta_time = &block_states[0].beta;
        let probit_scale = self.probit_frailty_scale();
        type PerZBlockAcc = (
            f64,
            Array1<f64>,
            Array1<f64>,
            Array1<f64>,
            Array2<f64>,
            Array2<f64>,
            Array2<f64>,
        );
        let make_per_z_acc = || -> PerZBlockAcc {
            (
                0.0,
                Array1::<f64>::zeros(p_t),
                Array1::<f64>::zeros(p_m),
                Array1::<f64>::zeros(p_g),
                Array2::<f64>::zeros((p_t, p_t)),
                Array2::<f64>::zeros((p_m, p_m)),
                Array2::<f64>::zeros((p_g, p_g)),
            )
        };
        let (ll, grad_t, grad_m, grad_g, hess_t, hess_m, hess_g): PerZBlockAcc =
            gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
                self.n,
                |range| -> Result<_, String> {
                    let mut acc = make_per_z_acc();
                    let mut row_jet_arena = VectorRowWorkspace::for_family(self)?;
                    let mut slope_workspace = self.slope_row_workspace()?;
                    for row in range {
                        let q0 = self.design_entry.dot_row(row, beta_time)
                            + self.offset_entry[row]
                            + block_states[1].eta[row];
                        let q1 = self.design_exit.dot_row(row, beta_time)
                            + self.offset_exit[row]
                            + block_states[1].eta[row];
                        let qd1 = self.design_derivative_exit.dot_row(row, beta_time)
                            + self.derivative_offset_exit[row];
                        self.fill_slope_values_for_row(
                            row,
                            block_states,
                            &mut slope_workspace,
                        )?;
                        let z_row = self.z.row(row);
                        let z = z_row.as_slice().ok_or_else(|| {
                            "per-score blockwise score row must be contiguous".to_string()
                        })?;
                        let nll = row_jet_arena.evaluate_row(
                            row,
                            q0,
                            q1,
                            qd1,
                            slope_workspace.values(),
                            z,
                            self.weights[row],
                            self.entry_weight(row),
                            self.event[row],
                            self.derivative_guard,
                            probit_scale,
                        )?;
                        let (f_pi, f_pipi) = row_jet_arena.derivatives();
                        acc.0 -= nll;
                        self.design_entry
                            .axpy_row_into(row, -f_pi[0], &mut acc.1.view_mut())?;
                        self.design_exit
                            .axpy_row_into(row, -f_pi[1], &mut acc.1.view_mut())?;
                        self.design_derivative_exit.axpy_row_into(
                            row,
                            -f_pi[2],
                            &mut acc.1.view_mut(),
                        )?;
                        self.marginal_design.axpy_row_into(
                            row,
                            -(f_pi[0] + f_pi[1]),
                            &mut acc.2.view_mut(),
                        )?;
                        let channel_rows = slope_workspace.channel_rows();
                        for coord in 0..k {
                            let alpha = -f_pi[3 + coord];
                            for col in 0..p_g {
                                acc.3[col] += alpha * channel_rows[[coord, col]];
                            }
                        }
                        let time_designs = [
                            &self.design_entry,
                            &self.design_exit,
                            &self.design_derivative_exit,
                        ];
                        for a in 0..3 {
                            for b in 0..3 {
                                time_designs[a].row_outer_into(
                                    row,
                                    time_designs[b],
                                    f_pipi[[a, b]],
                                    &mut acc.4,
                                )?;
                            }
                        }
                        let alpha_mm =
                            f_pipi[[0, 0]] + f_pipi[[0, 1]] + f_pipi[[1, 0]] + f_pipi[[1, 1]];
                        self.marginal_design
                            .syr_row_into(row, alpha_mm, &mut acc.5)?;
                        for a in 0..k {
                            for b in 0..k {
                                let alpha = f_pipi[[3 + a, 3 + b]];
                                if alpha == 0.0 {
                                    continue;
                                }
                                for ca in 0..p_g {
                                    let va = channel_rows[[a, ca]] * alpha;
                                    for cb in 0..p_g {
                                        acc.6[[ca, cb]] += va * channel_rows[[b, cb]];
                                    }
                                }
                            }
                        }
                    }
                    Ok(acc)
                },
                |mut a, b| -> Result<_, String> {
                    a.0 += b.0;
                    a.1 += &b.1;
                    a.2 += &b.2;
                    a.3 += &b.3;
                    a.4 += &b.4;
                    a.5 += &b.5;
                    a.6 += &b.6;
                    Ok(a)
                },
            )?
            .unwrap_or_else(make_per_z_acc);
        Ok(FamilyEvaluation {
            log_likelihood: ll,
            blockworking_sets: vec![
                BlockWorkingSet::ExactNewton {
                    gradient: grad_t,
                    hessian: SymmetricMatrix::Dense(hess_t),
                },
                BlockWorkingSet::ExactNewton {
                    gradient: grad_m,
                    hessian: SymmetricMatrix::Dense(hess_m),
                },
                BlockWorkingSet::ExactNewton {
                    gradient: grad_g,
                    hessian: SymmetricMatrix::Dense(hess_g),
                },
            ],
        })
    }

    pub(crate) fn evaluate_exact_newton_joint_dense_per_z(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        let slices = block_slices(self, block_states);
        let total = slices.total;
        let k = self.score_dim();
        let dim = 3 + k;
        let beta_time = &block_states[0].beta;
        let probit_scale = self.probit_frailty_scale();
        type PerZJointAcc = (f64, Array1<f64>, Array2<f64>);
        let make_per_z_joint_acc = || -> PerZJointAcc {
            (
                0.0,
                Array1::<f64>::zeros(total),
                Array2::<f64>::zeros((total, total)),
            )
        };
        let (ll, grad, hess): PerZJointAcc =
            gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
                self.n,
                |range| -> Result<_, String> {
                    let mut acc = make_per_z_joint_acc();
                    let mut row_jet_arena = VectorRowWorkspace::for_family(self)?;
                    let mut slope_workspace = self.slope_row_workspace()?;
                    let mut j = Array2::<f64>::zeros((dim, total));
                    for row in range {
                        let q0 = self.design_entry.dot_row(row, beta_time)
                            + self.offset_entry[row]
                            + block_states[1].eta[row];
                        let q1 = self.design_exit.dot_row(row, beta_time)
                            + self.offset_exit[row]
                            + block_states[1].eta[row];
                        let qd1 = self.design_derivative_exit.dot_row(row, beta_time)
                            + self.derivative_offset_exit[row];
                        self.fill_slope_values_for_row(
                            row,
                            block_states,
                            &mut slope_workspace,
                        )?;
                        let z_row = self.z.row(row);
                        let z = z_row.as_slice().ok_or_else(|| {
                            "per-score dense-joint score row must be contiguous".to_string()
                        })?;
                        let nll = row_jet_arena.evaluate_row(
                            row,
                            q0,
                            q1,
                            qd1,
                            slope_workspace.values(),
                            z,
                            self.weights[row],
                            self.entry_weight(row),
                            self.event[row],
                            self.derivative_guard,
                            probit_scale,
                        )?;
                        let (f_pi, f_pipi) = row_jet_arena.derivatives();
                        acc.0 -= nll;
                        self.design_entry
                            .row_chunk_into(
                                row..row + 1,
                                j.slice_mut(s![0..1, slices.time.clone()]),
                            )
                            .map_err(|e| {
                                format!("evaluate_exact_newton_joint_dense_per_z entry row: {e}")
                            })?;
                        self.design_exit
                            .row_chunk_into(
                                row..row + 1,
                                j.slice_mut(s![1..2, slices.time.clone()]),
                            )
                            .map_err(|e| {
                                format!("evaluate_exact_newton_joint_dense_per_z exit row: {e}")
                            })?;
                        self.design_derivative_exit
                            .row_chunk_into(
                                row..row + 1,
                                j.slice_mut(s![2..3, slices.time.clone()]),
                            )
                            .map_err(|e| {
                                format!(
                                    "evaluate_exact_newton_joint_dense_per_z derivative row: {e}"
                                )
                            })?;
                        self.marginal_design
                            .row_chunk_into(
                                row..row + 1,
                                j.slice_mut(s![0..1, slices.marginal.clone()]),
                            )
                            .map_err(|e| {
                                format!("evaluate_exact_newton_joint_dense_per_z marginal row: {e}")
                            })?;
                        for col in slices.marginal.clone() {
                            j[[1, col]] = j[[0, col]];
                        }
                        let channel_rows = slope_workspace.channel_rows();
                        for coord in 0..k {
                            j.slice_mut(s![3 + coord, slices.slope.clone()])
                                .assign(&channel_rows.row(coord));
                        }
                        for a in 0..dim {
                            for col in 0..total {
                                acc.1[col] -= f_pi[a] * j[[a, col]];
                            }
                        }
                        for a in 0..dim {
                            for b in 0..dim {
                                let alpha = f_pipi[[a, b]];
                                if alpha == 0.0 {
                                    continue;
                                }
                                for ca in 0..total {
                                    let va = j[[a, ca]] * alpha;
                                    if va == 0.0 {
                                        continue;
                                    }
                                    for cb in 0..total {
                                        acc.2[[ca, cb]] += va * j[[b, cb]];
                                    }
                                }
                            }
                        }
                    }
                    Ok(acc)
                },
                |mut a, b| -> Result<_, String> {
                    a.0 += b.0;
                    a.1 += &b.1;
                    a.2 += &b.2;
                    Ok(a)
                },
            )?
            .unwrap_or_else(make_per_z_joint_acc);
        Ok((ll, grad, hess))
    }

    /// Blockwise exact-Newton for the flexible (score-warp / link-deviation)
    /// model.
    ///
    /// Accumulates exact per-block coefficient gradients and Hessians directly
    /// from the dynamic-q row jets. This preserves the exact block Newton
    /// update while avoiding dense full-joint assembly when the caller only
    /// needs block-local working sets.
    pub(crate) fn evaluate_blockwise_exact_newton_flexible(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<FamilyEvaluation, String> {
        self.validate_exact_monotonicity(block_states)?;
        let primary = flex_primary_slices(self);
        self.evaluate_blockwise_exact_newton_dynamic_q(block_states, &primary, |row, q_geom| {
            self.compute_row_flex_primary_gradient_hessian_exact(
                row,
                block_states,
                q_geom,
                &primary,
            )
        })
    }

    /// Blockwise exact-Newton for the time-wiggle model.
    ///
    /// Accumulates exact block-local Hessians directly from the 4D primary
    /// row calculus instead of materializing and slicing a dense joint Hessian.
    pub(crate) fn evaluate_blockwise_exact_newton_timewiggle(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<FamilyEvaluation, String> {
        let primary = flex_primary_slices(self);
        self.evaluate_blockwise_exact_newton_dynamic_q(block_states, &primary, |row, _| {
            self.compute_row_primary_gradient_hessian_uncached(row, block_states)
        })
    }

    // ── Rigid block-diagonal route ───────────────────────────────────

    pub(crate) fn evaluate_blockwise_exact_newton_dense(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<FamilyEvaluation, String> {
        in_slope_frame!(self, P, Frame, {
            self.evaluate_blockwise_exact_newton_dense_in_frame::<P, Frame>(block_states)
        })
    }

    fn evaluate_blockwise_exact_newton_dense_in_frame<
        const P: usize,
        Frame: SlopeRowGeometry<P>,
    >(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<FamilyEvaluation, String> {
        // Build RowKernel — the single source of truth for all exact-Newton
        // quantities.  The cache evaluates every row kernel once and stores
        // (nll_i, g_i[P], H_i[P×P]).
        let kern =
            SurvivalMarginalSlopeRowKernel::<P, Frame>::new(self.clone(), block_states.to_vec());
        let rows = crate::row_kernel::RowSet::All;
        let cache = build_row_kernel_cache(&kern, &rows)?;

        let ll = row_kernel_log_likelihood(&cache, &rows);

        // Joint gradient:  g = -Σ_i Jᵢᵀ gᵢ  (sign: gᵢ are NLL gradients,
        // we negate to get log-likelihood gradient).
        let nll_grad = row_kernel_gradient(&kern, &cache, &rows);
        let joint_gradient = -nll_grad;

        // Block-diagonal Hessians only — the inner solver consumes per-block
        // working sets, so we accumulate the principal time-time, m-m, and
        // g-g blocks directly instead of building the full joint Hessian and
        // slicing.  Cost falls from Θ(n·(p_t+p_m+p_g)²) to
        // Θ(n·(p_t²+p_m²+p_g²)).
        let slices = block_slices(self, block_states);
        let p_t = slices.time.len();
        let p_m = slices.marginal.len();
        let p_g = slices.slope.len();
        let mut hess_time = Array2::<f64>::zeros((p_t, p_t));
        let mut hess_marginal = Array2::<f64>::zeros((p_m, p_m));
        let mut hess_slope = Array2::<f64>::zeros((p_g, p_g));
        for row in 0..cache.n {
            let h = &cache.hessians[row];
            let mut h_arr = Array2::<f64>::zeros((P, P));
            for a in 0..P {
                for b in 0..P {
                    h_arr[[a, b]] = h[a][b];
                }
            }
            self.add_pullback_block_diagonals(
                row,
                &h_arr,
                &mut hess_time,
                &mut hess_marginal,
                &mut hess_slope,
            );
        }

        let mut blockworking_sets = vec![
            BlockWorkingSet::ExactNewton {
                gradient: joint_gradient.slice(s![slices.time.clone()]).to_owned(),
                hessian: SymmetricMatrix::Dense(hess_time),
            },
            BlockWorkingSet::ExactNewton {
                gradient: joint_gradient.slice(s![slices.marginal.clone()]).to_owned(),
                hessian: SymmetricMatrix::Dense(hess_marginal),
            },
            BlockWorkingSet::ExactNewton {
                gradient: joint_gradient.slice(s![slices.slope.clone()]).to_owned(),
                hessian: SymmetricMatrix::Dense(hess_slope),
            },
        ];
        if let Some(range) = slices.score_warp.as_ref() {
            // The 4-D row kernel does not span score_warp / link_dev primary
            // dimensions, so these blocks contribute zero gradient/Hessian
            // here — exactly what the joint-then-slice path produced.
            blockworking_sets.push(BlockWorkingSet::ExactNewton {
                gradient: joint_gradient.slice(s![range.clone()]).to_owned(),
                hessian: SymmetricMatrix::Dense(Array2::zeros((range.len(), range.len()))),
            });
        }
        if let Some(range) = slices.link_dev.as_ref() {
            blockworking_sets.push(BlockWorkingSet::ExactNewton {
                gradient: joint_gradient.slice(s![range.clone()]).to_owned(),
                hessian: SymmetricMatrix::Dense(Array2::zeros((range.len(), range.len()))),
            });
        }
        Ok(FamilyEvaluation {
            log_likelihood: ll,
            blockworking_sets,
        })
    }
}

// ── CustomFamily impl ─────────────────────────────────────────────────

pub(crate) fn time_wiggle_basis_ncols(knots: &Array1<f64>, degree: usize) -> Result<usize, String> {
    if knots.is_empty() {
        return Err(SurvivalMarginalSlopeError::InvalidInput {
            reason: "survival-marginal-slope timewiggle requires at least one knot".to_string(),
        }
        .into());
    }
    let probe = 0.5 * (knots[0] + knots[knots.len() - 1]);
    let h0 = Array1::from_vec(vec![probe]);
    Ok(monotone_wiggle_basis_with_derivative_order(h0.view(), knots, degree, 0)?.ncols())
}
