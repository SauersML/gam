//! Per-row primary derivatives of the rigid rows and the cache helpers that
//! assemble curvature from them.

use super::*;

impl SurvivalMarginalSlopeFamily {
    /// Evaluate one admitted rigid row's likelihood derivatives of total order
    /// `order` into `out`; read through [`rigid_row_derivative`].
    ///
    /// Out of line on purpose (gam#2967): inlined into a Rayon closure, the row
    /// program's frame would be reserved again at every split level.
    #[inline(never)]
    pub(crate) fn write_primary_tower<const P: usize, G: SlopeRowGeometry<P>>(
        order: usize,
        primaries: &[f64; P],
        inputs: &RigidRowInputs,
        out: &mut G::Derivative,
    ) -> Result<(), String> {
        let [neg_eta0, neg_eta1, rate] = rigid_row_admission_witnesses::<P, G>(primaries, inputs);
        validate_rigid_row_admission::<P, G>(
            primaries[PRIMARY_QD1],
            inputs,
            neg_eta0,
            neg_eta1,
            rate,
        )?;
        let neg_etas = [neg_eta0, neg_eta1];
        *out = match order {
            3 => G::row_derivative::<4>(primaries, inputs, neg_etas),
            4 => G::row_derivative::<5>(primaries, inputs, neg_etas),
            5 => G::row_derivative::<6>(primaries, inputs, neg_etas),
            6 => G::row_derivative::<7>(primaries, inputs, neg_etas),
            _ => Err(format!("a rigid row has no likelihood derivative list of order {order}")),
        }?;
        Ok(())
    }

    /// Compute per-row primary gradient and Hessian from the direct symbolic
    /// lowering of the single-source rigid row program. The hot inner
    /// computation uses stack arrays only; conversion to Array1/Array2 happens
    /// once at the boundary for API compatibility with outer-derivative paths.
    pub(crate) fn compute_row_primary_gradient_hessian_uncached(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        if self.per_z_slope_active() {
            // The shared-slope frames read `Σ_k z_k` against one slope; a
            // per-score family's row program is the per-score vector frame,
            // closed form or anchored on its joint latent law (gam#2929).
            return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                reason: format!(
                    "survival marginal-slope row {row}: the shared-slope primary frame does not \
                     serve a per-score slope over K={} scores",
                    self.score_dim()
                ),
            }
            .into());
        }
        in_slope_frame!(self, P, Frame, {
            self.row_primary_gradient_hessian_in_frame::<P, Frame>(row, block_states)
        })
    }

    fn row_primary_gradient_hessian_in_frame<const P: usize, G: SlopeRowGeometry<P>>(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        let inputs = rigid_row_inputs(
            self,
            block_states,
            row,
            "survival marginal-slope rigid row helper kernel",
        )?;
        let primaries = rigid_row_kernel_primaries::<P, G>(self, block_states, row)?;
        Self::rigid_gradient_hessian_at::<P, G>(&primaries, &inputs)
    }

    /// The rigid row program's value, primary gradient and Hessian at a resolved primary point.
    pub(crate) fn rigid_gradient_hessian_at<const P: usize, G: SlopeRowGeometry<P>>(
        primaries: &[f64; P],
        inputs: &RigidRowInputs,
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        let (nll, grad_arr, hess_arr) = rigid_row_order2::<P, G>(primaries, inputs)?;
        // Convert stack arrays to ndarray types at the boundary.
        let grad = Array1::from_vec(grad_arr.to_vec());
        let mut hess = Array2::zeros((P, P));
        for i in 0..P {
            for j in 0..P {
                hess[[i, j]] = hess_arr[i][j];
            }
        }
        Ok((nll, grad, hess))
    }

    pub(crate) fn build_eval_cache(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<EvalCache, String> {
        let row_bases = (0..self.n)
            .into_par_iter()
            .map(|row| {
                let (_, gradient, hessian) =
                    self.compute_row_primary_gradient_hessian_uncached(row, block_states)?;
                Ok(RowPrimaryBase { gradient, hessian })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(EvalCache { row_bases })
    }

    pub(crate) fn row_primary_gradient_hessian<'a>(
        &self,
        row: usize,
        cache: &'a EvalCache,
    ) -> (&'a Array1<f64>, &'a Array2<f64>) {
        let base = &cache.row_bases[row];
        (&base.gradient, &base.hessian)
    }

    pub(crate) fn offset_channel_geometry(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(OffsetChannelResiduals, OffsetChannelCurvatures), String> {
        if self.per_z_slope_active() {
            return self.offset_channel_geometry_per_z(block_states);
        }
        let flex_active = self.effective_flex_active(block_states)?;
        let primary = flex_active.then(|| flex_primary_slices(self));
        let rows = (0..self.n)
            .into_par_iter()
            .map(
                |row| -> Result<(usize, f64, f64, f64, [[f64; 3]; 3]), String> {
                    if self.weights[row] <= 0.0 {
                        return Ok((row, 0.0, 0.0, 0.0, [[0.0; 3]; 3]));
                    }
                    let q_geom = self.row_dynamic_q_geometry(row, block_states)?;
                    let (gradient, hessian) = if let Some(primary) = primary.as_ref() {
                        let (_, gradient, hessian) = self
                            .compute_row_flex_primary_gradient_hessian_exact(
                                row,
                                block_states,
                                &q_geom,
                                primary,
                            )?;
                        (gradient, hessian)
                    } else {
                        let (_, gradient, hessian) =
                            self.compute_row_primary_gradient_hessian_uncached(row, block_states)?;
                        (gradient, hessian)
                    };
                    let channel = [0usize, 1usize, 2usize];
                    let mut curvature = [[0.0; 3]; 3];
                    for a in 0..3 {
                        for b in 0..3 {
                            curvature[a][b] = hessian[[channel[a], channel[b]]];
                        }
                    }
                    Ok((row, gradient[1], gradient[0], gradient[2], curvature))
                },
            )
            .collect::<Result<Vec<_>, String>>()?;
        Ok(self.assemble_offset_channels(rows))
    }

    /// The offset channels of a per-score family (gam#2929): the row program's
    /// derivatives in `(q₀, q₁, q̇₁)` are the leading primaries of the per-score
    /// vector frame, closed form or anchored on the joint latent law.
    fn offset_channel_geometry_per_z(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(OffsetChannelResiduals, OffsetChannelCurvatures), String> {
        let beta_time = &block_states[0].beta;
        let probit_scale = self.probit_frailty_scale();
        let rows = (0..self.n)
            .into_par_iter()
            .map_init(
                || {
                    (
                        VectorRowWorkspace::for_family(self),
                        self.slope_row_workspace(),
                    )
                },
                |(row_workspace, slope_workspace),
                 row|
                 -> Result<(usize, f64, f64, f64, [[f64; 3]; 3]), String> {
                    if self.weights[row] <= 0.0 {
                        return Ok((row, 0.0, 0.0, 0.0, [[0.0; 3]; 3]));
                    }
                    let row_workspace = row_workspace.as_mut().map_err(|error| error.clone())?;
                    let slope_workspace =
                        slope_workspace.as_mut().map_err(|error| error.clone())?;
                    let q0 = self.design_entry.dot_row(row, beta_time)
                        + self.offset_entry[row]
                        + block_states[1].eta[row];
                    let q1 = self.design_exit.dot_row(row, beta_time)
                        + self.offset_exit[row]
                        + block_states[1].eta[row];
                    let qd1 = self.design_derivative_exit.dot_row(row, beta_time)
                        + self.derivative_offset_exit[row];
                    self.fill_slope_values_for_row(row, block_states, slope_workspace)?;
                    let z_row = self.z.row(row);
                    let z = z_row.as_slice().ok_or_else(|| {
                        "per-score offset-channel score row must be contiguous".to_string()
                    })?;
                    row_workspace.evaluate_row(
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
                    let (gradient, hessian) = row_workspace.derivatives();
                    let mut curvature = [[0.0; 3]; 3];
                    for a in 0..3 {
                        for b in 0..3 {
                            curvature[a][b] = hessian[[a, b]];
                        }
                    }
                    Ok((row, gradient[1], gradient[0], gradient[2], curvature))
                },
            )
            .collect::<Result<Vec<_>, String>>()?;
        Ok(self.assemble_offset_channels(rows))
    }

    fn assemble_offset_channels(
        &self,
        rows: Vec<(usize, f64, f64, f64, [[f64; 3]; 3])>,
    ) -> (OffsetChannelResiduals, OffsetChannelCurvatures) {
        let mut exit = Array1::<f64>::zeros(self.n);
        let mut entry = Array1::<f64>::zeros(self.n);
        let mut derivative = Array1::<f64>::zeros(self.n);
        let mut curvatures = vec![[[0.0; 3]; 3]; self.n];
        for (row, r_exit, r_entry, r_derivative, curvature) in rows {
            exit[row] = r_exit;
            entry[row] = r_entry;
            derivative[row] = r_derivative;
            curvatures[row] = curvature;
        }
        (
            OffsetChannelResiduals {
                exit,
                entry,
                derivative,
                // Marginal-slope has no interval upper-bound channel.
                right: Array1::<f64>::zeros(self.n),
            },
            OffsetChannelCurvatures { rows: curvatures },
        )
    }
}

impl SurvivalMarginalSlopeFamily {
    pub(crate) fn row_primary_third_contracted(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        dir: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        in_slope_frame!(self, P, Frame, {
            let third = self.row_derivative::<P, Frame>(row, block_states, 3)?;
            Ok(primary_matrix(third.contract(&primary_direction(dir)?).matrix()))
        })
    }
}
