use super::exact_eval_cache::*;
use super::family::*;
use super::flex_row::{CellMomentSource, FOURTH_DEGREE, HESSIAN_DEGREE, THIRD_DEGREE};
use super::gradient_paths::*;
use super::hessian_paths::*;
use super::*;
use crate::latent_anchor::{smaller_tail_log_target, solve_log_tail_root};

/// The derivative moments through `degree` of one row's cells. The rows keep them for the
/// whole coefficient point, so they don't go through the per-cell cache.
fn row_cell_moments(
    cells: impl IntoIterator<Item = exact_kernel::DenestedPartitionCell>,
    degree: usize,
) -> Result<Vec<CachedDenestedCellMoments>, String> {
    cells
        .into_iter()
        .map(|partition_cell| {
            exact_kernel::evaluate_cell_derivative_moments_uncached(partition_cell.cell, degree)
                .map(|state| CachedDenestedCellMoments { partition_cell, state })
        })
        .collect()
}

impl BernoulliMarginalSlopeFamily {
    pub(super) fn intercept_primary_point(
        q: f64,
        b: f64,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
    ) -> Vec<f64> {
        let mut point = Vec::with_capacity(
            2 + beta_h.map(|beta| beta.len()).unwrap_or(0)
                + beta_w.map(|beta| beta.len()).unwrap_or(0),
        );
        point.push(q);
        point.push(b);
        if let Some(beta) = beta_h {
            point.extend(beta.iter().copied());
        }
        if let Some(beta) = beta_w {
            point.extend(beta.iter().copied());
        }
        point
    }

    #[inline]
    pub(super) fn cache_row_intercept(
        &self,
        row: usize,
        a: f64,
        marginal_eta: f64,
        slope: f64,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
    ) {
        if let Some(cache) = self.intercept_warm_starts.as_ref() {
            let beta_tag = hash_intercept_warm_start_key_flex(marginal_eta, slope, beta_h, beta_w);
            cache.store_tagged(row, a, beta_tag);
        }
    }

    pub(super) fn cache_row_intercept_predictor(
        &self,
        row: usize,
        a: f64,
        q: f64,
        b: f64,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
        a_u: &[f64],
    ) {
        let Some(cache) = self.intercept_warm_starts.as_ref() else {
            return;
        };
        let primary_point = Self::intercept_primary_point(q, b, beta_h, beta_w);
        if primary_point.len() != a_u.len() {
            return;
        }
        cache.store_predictor(row, a, primary_point, a_u.to_vec());
    }

    #[inline]
    pub(super) fn beta_linf(beta: Option<&Array1<f64>>) -> f64 {
        beta.map(|b| b.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())))
            .unwrap_or(0.0)
    }

    /// The row's calibrated intercept `a(β)`, the root of `P(a) = Φ(q)` with
    /// `P(a) = E[Φ(η(a, Z))]` over the row's latent law, and `P′(a)` there in
    /// the row's calibration unit: `P′/N` with `N = Φ(−|q|)` on a finite-law
    /// row, whose program writes its constraint in that unit
    /// ([`CalibrationUnit`], gam#3639), and `P′` itself on the
    /// standard-normal cells route.
    ///
    /// The root is solved on the smaller marginal tail in log units,
    /// `log E[Φ(∓η)] = log Φ(∓q)` (gam#3216), by the safeguarded solve the
    /// survival anchor uses ([`solve_log_tail_root`]): accepted at the
    /// residual the arithmetic resolves and finished by a Newton step. So the
    /// root is a function of `β` to rounding whatever the seed, and every
    /// evaluator of the row — the line search's cached and cold paths, the
    /// saved model's prediction — reads one root (gam#3333). The
    /// implicit-function derivatives `a_u = −P_u/P′` hold only there.
    pub(super) fn solve_row_intercept_base(
        &self,
        row: usize,
        marginal_eta: f64,
        slope: f64,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
    ) -> Result<(f64, f64), String> {
        let marginal = self.marginal_link_map(marginal_eta)?;
        let probit_scale = self.probit_frailty_scale();
        let exact_zero_deviation = Self::beta_linf(beta_h) == 0.0 && Self::beta_linf(beta_w) == 0.0;
        if exact_zero_deviation && matches!(self.latent_measure, LatentMeasureKind::StandardNormal) {
            let rigid_a = rigid_prescale_intercept_from_marginal(marginal.q, slope, probit_scale);
            let rigid_abs_deriv =
                rigid_prescale_intercept_derivative_abs(marginal.q, slope, probit_scale);
            self.cache_row_intercept(row, rigid_a, marginal_eta, slope, beta_h, beta_w);
            return Ok((rigid_a, rigid_abs_deriv));
        }

        // The seed only decides where the solve starts; the root it returns does not
        // depend on it. β moves little between consecutive inner iterations, so the
        // predictor or the previous iterate's root sits a step or two from the new
        // one. The cached root is tagged with β_h and β_w too, since it depends on the
        // joint coefficient vector, not just `(marginal_eta, slope)`. A cold row
        // starts at the closed form.
        let index = self.flex_index(beta_h, beta_w)?;
        let warm_seed = self.intercept_warm_starts.as_ref().and_then(|cache| {
            let point = Self::intercept_primary_point(marginal_eta, slope, beta_h, beta_w);
            cache.predictor_seed(row, &point).or_else(|| {
                let tag = hash_intercept_warm_start_key_flex(marginal_eta, slope, beta_h, beta_w);
                cache.load_tagged(row, tag)
            })
        });
        let a_init = match warm_seed {
            Some(seed) => seed,
            None => self.row_intercept_closed_form_seed(marginal, slope, &index),
        };

        let survival_side = marginal.q >= 0.0;
        let log_target = smaller_tail_log_target(marginal.q);
        let grid = self.training_row_grid(row)?;
        let mut density = f64::NAN;
        let log_unit = if grid.is_some() { log_target } else { 0.0 };
        let (a, _) = solve_log_tail_root(
            a_init,
            survival_side,
            |a| {
                let tail = match grid.as_deref() {
                    None => self.evaluate_denested_calibration_tail(
                        a,
                        slope,
                        beta_h,
                        beta_w,
                        survival_side,
                    )?,
                    Some(grid) => index.grid_tail(a, slope, grid, survival_side),
                };
                let residual = tail.log_residual(survival_side, log_target)?;
                density = tail.density_in_unit(log_unit);
                Ok(residual)
            },
            "bernoulli marginal-slope intercept",
            || format!("row {row}, q={}, b={slope}", marginal.q),
        )?;
        // The residual admits a probe whose tail underflowed or whose `P′`
        // vanished (it only reads its sign), so the root's own `P′` is checked
        // here: the implicit derivatives divide by it (gam#3216).
        if !(density.is_finite() && density > 0.0) {
            return Err(format!(
                "bernoulli marginal-slope intercept has invalid F_a={density:e} at its root \
                 (row {row}, q={}, b={slope})",
                marginal.q
            ));
        }
        self.cache_row_intercept(row, a, marginal_eta, slope, beta_h, beta_w);
        Ok((a, density))
    }

    pub(super) fn build_row_exact_context(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
    ) -> Result<BernoulliMarginalSlopeRowExactContext, String> {
        let marginal_eta = block_states[0].eta[row];
        let marginal = self.marginal_link_map(marginal_eta)?;
        let slope = block_states[1].eta[row];
        let beta_h = self.score_beta(block_states)?;
        let beta_w = self.link_beta(block_states)?;
        let (intercept, m_a) = if self.effective_flex_active(block_states)? {
            self.solve_row_intercept_base(row, marginal_eta, slope, beta_h, beta_w)?
        } else {
            let intercept = match self.training_row_grid(row)? {
                None => {
                    rigid_intercept_from_marginal(marginal.q, slope, self.probit_frailty_scale())
                }
                Some(grid) => self.empirical_rigid_intercept_for_row(
                    row,
                    marginal,
                    slope,
                    &grid.nodes,
                    &grid.weights,
                )?,
            };
            (intercept, f64::NAN)
        };
        Ok(BernoulliMarginalSlopeRowExactContext { intercept, m_a })
    }

    /// Look up the pre-solved row context from the cache.
    #[inline]
    pub(super) fn row_ctx(
        cache: &BernoulliMarginalSlopeExactEvalCache,
        row: usize,
    ) -> &BernoulliMarginalSlopeRowExactContext {
        &cache.row_contexts[row]
    }

    /// The exact state of every row at `block_states`.
    pub(super) fn build_exact_eval_cache(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<BernoulliMarginalSlopeExactEvalCache, String> {
        self.validate_exact_block_state_shapes(block_states)?;
        let slices = block_slices(self);
        let primary = primary_slices(&slices);
        let n = self.y.len();
        let row_contexts = (0..n)
            .into_par_iter()
            .map(|row| self.build_row_exact_context(row, block_states))
            .collect::<Result<Vec<_>, String>>()?;
        let row_cell_moments = self.build_row_cell_moments_bundle(block_states, &row_contexts, 9)?;
        // #979 Stage C: when the dense bundle was refused (the large-n
        // regime), build the certified Chebyshev cell-moment family forest
        // instead — O(leaves × combos × m²) ladder evaluations once per β,
        // then transcendental-free per-row moment lookups with per-cell
        // ladder fallback.
        let cell_family_forest = if row_cell_moments.is_none() {
            self.build_cell_family_forest(block_states, &row_contexts)?
        } else {
            None
        };
        Ok(BernoulliMarginalSlopeExactEvalCache {
            slices,
            primary,
            row_contexts,
            row_cell_moments,
            cell_family_forest,
            row_cell_moments_d15: gam_runtime::resource::RayonSafeOnce::new(),
            row_cell_moments_d21: gam_runtime::resource::RayonSafeOnce::new(),
            row_primary_hessians: RowPrimaryEvalCache::Empty,
            surface_thirds: RowTensors::new(n),
            surface_fourths: RowTensors::new(n),
        })
    }

    /// Build the certified Chebyshev cell-moment family forest for the
    /// current β snapshot (#979 Stage C). `None` (never an error) when the
    /// FLEX path is inactive, the latent measure is non-standard-normal,
    /// there are no deviation breakpoints, or the forest partition fails —
    /// every caller falls back to direct ladder quadrature per cell, so a
    /// missing forest is a performance regression only, never a numerical
    /// one.
    pub(crate) fn build_cell_family_forest(
        &self,
        block_states: &[ParameterBlockState],
        row_contexts: &[BernoulliMarginalSlopeRowExactContext],
    ) -> Result<Option<crate::cell_moment_family::CellFamilyForest>, String> {
        use crate::cell_moment_family::{CellFamilyForest, CellMomentFamilySpec, ComboKey};
        if !self.effective_flex_active(block_states)? {
            return Ok(None);
        }
        if !matches!(self.latent_measure, LatentMeasureKind::StandardNormal) {
            return Ok(None);
        }
        let n = self.y.len();
        if row_contexts.len() != n {
            return Ok(None);
        }
        let score_breaks: Vec<f64> = self
            .score_warp
            .as_ref()
            .map(|runtime| runtime.breakpoints().to_vec())
            .unwrap_or_default();
        let link_breaks: Vec<f64> = self
            .link_dev
            .as_ref()
            .map(|runtime| runtime.breakpoints().to_vec())
            .unwrap_or_default();
        if score_breaks.is_empty() && link_breaks.is_empty() {
            return Ok(None);
        }
        let beta_h = self.score_beta(block_states)?;
        let beta_w = self.link_beta(block_states)?;
        let a_rows = row_contexts.iter().map(|context| context.intercept).collect::<Vec<_>>();
        let b_rows = block_states[1].eta.to_vec();
        let Ok(mut forest) =
            CellFamilyForest::partition(&a_rows, &b_rows, &score_breaks, &link_breaks)
        else {
            return Ok(None);
        };
        // Demand pass: every row's interior finite cells, keyed by combo.
        // Tail (semi-infinite) cells keep their closed-form affine anchors —
        // interpolating them would be slower than the closed form.
        let demands: Vec<(usize, ComboKey, CellMomentFamilySpec)> = (0..n)
            .into_par_iter()
            .map(|row| -> Result<Vec<_>, String> {
                let cells =
                    self.denested_partition_cells(a_rows[row], b_rows[row], beta_h, beta_w)?;
                Ok(cells
                    .into_iter()
                    .filter(|pc| pc.cell.left.is_finite() && pc.cell.right.is_finite())
                    .map(|pc| {
                        (
                            row,
                            ComboKey::new(pc.score_span, pc.link_span, pc.left_edge, pc.right_edge),
                            CellMomentFamilySpec {
                                score_span: pc.score_span,
                                link_span: pc.link_span,
                                left: pc.left_edge,
                                right: pc.right_edge,
                                max_degree: 9,
                            },
                        )
                    })
                    .collect())
            })
            .try_reduce(Vec::new, |mut left, right| {
                left.extend(right);
                Ok(left)
            })?;
        forest.build_families(demands);
        Ok(Some(forest))
    }

    /// The moments through `max_degree` of every row's cells, or `None` when the rows have
    /// no cells (a rigid fit, or a finite law, whose rows sum its nodes) or when they would
    /// exceed the operator cache; the rows then evaluate their own.
    pub(super) fn build_row_cell_moments_bundle(
        &self,
        block_states: &[ParameterBlockState],
        row_contexts: &[BernoulliMarginalSlopeRowExactContext],
        max_degree: usize,
    ) -> Result<Option<RowCellMomentsBundle>, String> {
        if !self.effective_flex_active(block_states)?
            || !matches!(self.latent_measure, LatentMeasureKind::StandardNormal)
        {
            return Ok(None);
        }
        let n = self.y.len();
        let max_cells = n.saturating_mul(self.max_denested_partition_cells_per_row());
        if !self.cell_moments_fit(max_cells, max_degree) {
            return Ok(None);
        }
        let beta_h = self.score_beta(block_states)?;
        let beta_w = self.link_beta(block_states)?;
        let rows = (0..n)
            .into_par_iter()
            .map(|row| {
                let cells = self.denested_partition_cells(
                    row_contexts[row].intercept,
                    block_states[1].eta[row],
                    beta_h,
                    beta_w,
                )?;
                row_cell_moments(cells, max_degree)
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Some(RowCellMomentsBundle { max_degree, rows }))
    }

    /// The cells of `base` with their moments through the higher `max_degree`, or `None` when
    /// those would exceed the operator cache.
    pub(super) fn extend_row_cell_moments_bundle(
        &self,
        base: &RowCellMomentsBundle,
        max_degree: usize,
    ) -> Result<Option<RowCellMomentsBundle>, String> {
        if !self.cell_moments_fit(base.rows.iter().map(Vec::len).sum(), max_degree) {
            return Ok(None);
        }
        let rows = base
            .rows
            .par_iter()
            .map(|cells| row_cell_moments(cells.iter().map(|cell| cell.partition_cell), max_degree))
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Some(RowCellMomentsBundle { max_degree, rows }))
    }

    /// Whether the moments through `degree` of `cells` cells stay within the operator cache.
    fn cell_moments_fit(&self, cells: usize, degree: usize) -> bool {
        let bytes = RowCellMomentsBundle::estimated_resident_bytes(self.y.len(), cells, degree);
        let limit = self.policy.max_operator_cache_bytes;
        if bytes > limit {
            log::debug!(
                "[BMS row-cell-moments] not stored: n={} cells={cells} degree={degree} bytes={bytes} limit={limit}",
                self.y.len()
            );
        }
        bytes <= limit
    }

    pub(super) fn build_row_primary_hessian_cache(
        &self,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
    ) -> Result<RowPrimaryEvalCache, String> {
        if !self.effective_flex_active(block_states)? {
            return Ok(RowPrimaryEvalCache::Empty);
        }
        let n = self.y.len();
        let r = cache.primary.total;
        // On its own, the live reading folded into the monotone capacity floor
        // keeps the per-shape single-cache budget stable across workspace
        // rebuilds while the live reading drives the global-pin OOM guard. In a
        // multistart lane both are the availability read before launch and the
        // pins are the search's own (`row_primary_cache_memory_readings`).
        let (runtime_available, stable_capacity, workspace_pinned) =
            row_primary_cache_memory_readings(self.search.as_deref().map(|member| &*member.lane));
        let plan = decide_row_primary_hessian_cache(
            n,
            r,
            stable_capacity,
            runtime_available,
            workspace_pinned,
        );
        if !plan.materialize {
            let tiled_budget_bytes = plan
                .global_pin_budget_bytes
                .saturating_sub(plan.workspace_pinned_bytes);
            if plan.bytes <= tiled_budget_bytes && n > 0 {
                let tiles = (0..n)
                    .step_by(BMS_ROW_PRIMARY_HESSIAN_TILE_ROWS)
                    .map(|row_start| {
                        let row_end = (row_start + BMS_ROW_PRIMARY_HESSIAN_TILE_ROWS).min(n);
                        let rows = row_start..row_end;
                        Ok(RowPrimaryEvalTile {
                            row_start,
                            rows: self.build_row_primary_hessian_pin(block_states, cache, rows)?,
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                return Ok(RowPrimaryEvalCache::Tiled(RowPrimaryEvalTiles {
                    tile_rows: BMS_ROW_PRIMARY_HESSIAN_TILE_ROWS,
                    tiles,
                }));
            }
            return Ok(RowPrimaryEvalCache::Empty);
        }
        let rows = self.build_row_primary_hessian_pin(block_states, cache, 0..n)?;
        Ok(RowPrimaryEvalCache::Host(rows))
    }

    pub(crate) fn build_row_primary_hessian_pin(
        &self,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        rows: std::ops::Range<usize>,
    ) -> Result<RowPrimaryEvalPin, String> {
        let r = cache.primary.total;
        let tile_len = rows.end - rows.start;
        let mut packed_neglog = Array1::<f64>::zeros(tile_len);
        let mut packed_grad = Array2::<f64>::zeros((tile_len, r));
        let mut packed_hess = Array2::<f64>::zeros((tile_len, r * r));
        {
            // #932 cold-builder allocation fix: one flex scratch per rayon
            // worker split (`try_for_each_init`), with each row's outputs
            // written straight into disjoint chunks of the preallocated packed
            // arrays. The former shape allocated a fresh scratch plus two
            // output `Vec`s per row and an intermediate per-tile `Vec` of
            // triples, all repacked serially afterwards. The row kernel's own
            // `scratch.reset(need_hessian)` makes worker-local reuse exact.
            use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator};
            use rayon::slice::ParallelSliceMut;
            let neglog_out = packed_neglog
                .as_slice_mut()
                .expect("packed_neglog is contiguous");
            let grad_out = packed_grad
                .as_slice_mut()
                .expect("packed_grad is contiguous");
            let hess_out = packed_hess
                .as_slice_mut()
                .expect("packed_hess is contiguous");
            rows.clone()
                .into_par_iter()
                .zip(neglog_out.par_iter_mut())
                .zip(grad_out.par_chunks_mut(r))
                .zip(hess_out.par_chunks_mut(r * r))
                .try_for_each_init(
                    || BernoulliMarginalSlopeFlexRowScratch::new(r),
                    |scratch, (((row, neglog_slot), grad_slot), hess_slot)| -> Result<(), String> {
                        let row_ctx = Self::row_ctx(cache, row);
                        let neglog = self.lower_flex_row(
                            row,
                            block_states,
                            row_ctx,
                            cache.cell_moments(row, HESSIAN_DEGREE),
                            true,
                            scratch,
                        )?;
                        *neglog_slot = neglog;
                        grad_slot.copy_from_slice(
                            scratch.grad.as_slice().expect("grad is contiguous"),
                        );
                        hess_slot.copy_from_slice(
                            scratch.hess.as_slice().expect("hess is contiguous"),
                        );
                        Ok(())
                    },
                )?;
        }
        Ok(RowPrimaryEvalPin::new(
            packed_neglog,
            packed_grad,
            packed_hess,
            self.search.as_ref().map(|member| Arc::clone(&member.lane)),
        ))
    }

    pub(super) fn row_primary_direction_from_flat(
        &self,
        row: usize,
        slices: &BlockSlices,
        primary: &PrimarySlices,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Array1<f64>, String> {
        if d_beta_flat.len() != slices.total {
            return Err(format!(
                "bernoulli marginal-slope d_beta length mismatch: got {}, expected {}",
                d_beta_flat.len(),
                slices.total
            ));
        }
        let mut out = Array1::<f64>::zeros(primary.total);
        self.row_primary_direction_into(row, slices, d_beta_flat.view(), &mut out);
        Ok(out)
    }

    /// The primary image at `row` of the coefficient direction `direction`, into `out`.
    pub(super) fn row_primary_direction_into(
        &self,
        row: usize,
        slices: &BlockSlices,
        direction: ArrayView1<'_, f64>,
        out: &mut Array1<f64>,
    ) {
        out[0] = self
            .marginal_design
            .dot_row_view(row, direction.slice(s![slices.marginal.clone()]));
        out[1] = self
            .slope_design
            .dot_row_view(row, direction.slice(s![slices.slope.clone()]));
        out.slice_mut(s![2..])
            .assign(&direction.slice(s![slices.deviations()]));
    }

    /// Adds the coefficient image `Jᵀ·primary_vec` of row `row` into `out`.
    pub(super) fn pullback_primary_vector_add_into(
        &self,
        row: usize,
        slices: &BlockSlices,
        primary_vec: ArrayView1<'_, f64>,
        out: &mut ArrayViewMut1<'_, f64>,
    ) -> Result<(), String> {
        self.marginal_design.axpy_row_into(
            row,
            primary_vec[0],
            &mut out.slice_mut(s![slices.marginal.clone()]),
        )?;
        self.slope_design.axpy_row_into(
            row,
            primary_vec[1],
            &mut out.slice_mut(s![slices.slope.clone()]),
        )?;
        out.slice_mut(s![slices.deviations()])
            .scaled_add(1.0, &primary_vec.slice(s![2..]));
        Ok(())
    }

    /// Returns (neg_log_lik, gradient, Hessian) in primary coordinates.
    /// Fully analytic for both flex and non-flex paths — no AD jets.
    pub(super) fn compute_row_primary_gradient_hessian(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        primary: &PrimarySlices,
        row_ctx: &BernoulliMarginalSlopeRowExactContext,
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        // Flex path: full IFT analytic kernel.
        if self.effective_flex_active(block_states)? {
            let mut scratch = BernoulliMarginalSlopeFlexRowScratch::new(primary.total);
            let moments = CellMomentSource::default();
            let neglog =
                self.lower_flex_row(row, block_states, row_ctx, moments, true, &mut scratch)?;
            return Ok((neglog, scratch.grad, scratch.hess));
        }
        // Rigid path: closed-form observed eta with probit frailty scaling.
        // primary.total == 2 (q at 0, g at 1), no h/w blocks.
        let marginal_eta = block_states[0].eta[row];
        let marginal = self.marginal_link_map(marginal_eta)?;
        let g = block_states[1].eta[row];
        let (neglog, grad_pair, h) = self.rigid_row_kernel_eval(row, marginal, g)?;
        let mut grad = Array1::<f64>::zeros(2);
        grad[0] = grad_pair[0];
        grad[1] = grad_pair[1];

        let mut hess = Array2::<f64>::zeros((2, 2));
        hess[[0, 0]] = h[0][0];
        hess[[0, 1]] = h[0][1];
        hess[[1, 0]] = h[1][0];
        hess[[1, 1]] = h[1][1];

        Ok((neglog, grad, hess))
    }

    /// Assemble the full-coefficient Murphy–Topel channel
    /// `d(score_beta,i)/d z_i` for a flex BMS fit.
    ///
    /// The row kernel produces the exact sensitivity in its compact primary
    /// coordinates `(q, slope, score_warp..., link_dev...)`. This method
    /// applies the same pullback as the joint score/Hessian assembly: q and
    /// slope scatter through their fitted design rows, while deviation
    /// primaries already are coefficient coordinates and copy directly. The
    /// returned width must exactly equal the covariance frame; a partial or
    /// padded result is an error.
    pub(super) fn flex_score_zeta_sensitivity(
        &self,
        block_states: &[ParameterBlockState],
        expected_beta_dim: usize,
    ) -> Result<Array2<f64>, String> {
        if !self.effective_flex_active(block_states)? {
            return Err(
                "BMS Murphy-Topel flex z-sensitivity requires an active score_warp or link_dev block"
                    .to_string(),
            );
        }
        let cache = self.build_or_reuse_shared_exact_cache(block_states, false)?;
        let slices = &cache.slices;
        let primary = &cache.primary;
        if slices.total != expected_beta_dim {
            return Err(format!(
                "BMS Murphy-Topel covariance/frame mismatch: active coefficient width {} != covariance width {expected_beta_dim}",
                slices.total
            ));
        }
        let marginal = self
            .marginal_design
            .try_to_dense_arc("BMS Murphy-Topel flex marginal design")?;
        let slope = self
            .slope_design
            .try_to_dense_arc("BMS Murphy-Topel flex slope design")?;
        let n = self.y.len();
        let mut out = Array2::<f64>::zeros((n, expected_beta_dim));
        let out_slice = out
            .as_slice_mut()
            .ok_or_else(|| "BMS Murphy-Topel output matrix is not contiguous".to_string())?;
        use rayon::iter::{IndexedParallelIterator, ParallelIterator};
        use rayon::slice::ParallelSliceMut;
        out_slice
            .par_chunks_mut(expected_beta_dim)
            .enumerate()
            .try_for_each(|(row, dst)| -> Result<(), String> {
                let row_primary =
                    self.with_flex_row(row, block_states, &cache, HESSIAN_DEGREE, |lowered| {
                        lowered.score_sensitivity()
                    })?;
                let q_sensitivity = row_primary[primary.q];
                for (j, &xij) in marginal.row(row).iter().enumerate() {
                    dst[slices.marginal.start + j] = q_sensitivity * xij;
                }
                let g_sensitivity = row_primary[primary.slope];
                for (j, &xij) in slope.row(row).iter().enumerate() {
                    dst[slices.slope.start + j] = g_sensitivity * xij;
                }
                if let (Some(beta_range), Some(primary_range)) =
                    (slices.h.as_ref(), primary.h.as_ref())
                {
                    for offset in 0..beta_range.len() {
                        dst[beta_range.start + offset] =
                            row_primary[primary_range.start + offset];
                    }
                }
                if let (Some(beta_range), Some(primary_range)) =
                    (slices.w.as_ref(), primary.w.as_ref())
                {
                    for offset in 0..beta_range.len() {
                        dst[beta_range.start + offset] =
                            row_primary[primary_range.start + offset];
                    }
                }
                if dst.iter().any(|value| !value.is_finite()) {
                    return Err(format!(
                        "BMS Murphy-Topel coefficient z-sensitivity produced a non-finite value at row {row}"
                    ));
                }
                Ok(())
            })?;
        Ok(out)
    }

    /// `T3[b, ·, ·]` of row `row` for the marginal (0) and the slope (1) primary `b`,
    /// kept with the cache.
    pub(super) fn surface_thirds<'a>(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        cache: &'a BernoulliMarginalSlopeExactEvalCache,
    ) -> Result<[ArrayView2<'a, f64>; 2], String> {
        let r = cache.primary.total;
        let thirds = cache.surface_thirds.row(row, || {
            if self.effective_flex_active(block_states)? {
                let thirds = self.row_thirds(row, block_states, cache, &unit_directions(r)[..2])?;
                return Ok(thirds.iter().flatten().copied().collect());
            }
            let marginal = self.marginal_link_map(block_states[0].eta[row])?;
            let third = self.rigid_row_third_full(row, marginal, block_states[1].eta[row])?;
            Ok(third.as_flattened().as_flattened().to_vec())
        })?;
        Ok(square_matrices(thirds, r))
    }

    /// `T4[b, c, ·, ·]` of row `row` at `b + c` for the marginal (0) and the slope (1)
    /// primaries `b` and `c`, kept with the cache.
    pub(super) fn surface_fourths<'a>(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        cache: &'a BernoulliMarginalSlopeExactEvalCache,
    ) -> Result<[ArrayView2<'a, f64>; 3], String> {
        let r = cache.primary.total;
        let fourths = cache.surface_fourths.row(row, || {
            if self.effective_flex_active(block_states)? {
                let units = unit_directions(r);
                let pairs = [(0, 0), (0, 1), (1, 1)].map(|(b, c)| (&units[b], &units[c]));
                let fourths = self.row_fourths(row, block_states, cache, &pairs)?;
                return Ok(fourths.iter().flatten().copied().collect());
            }
            let marginal = self.marginal_link_map(block_states[0].eta[row])?;
            let fourth = self.rigid_row_fourth_full(row, marginal, block_states[1].eta[row])?;
            let pairs = [fourth[0][0], fourth[0][1], fourth[1][1]];
            Ok(pairs.as_flattened().as_flattened().to_vec())
        })?;
        Ok(square_matrices(fourths, r))
    }

    /// `Σ_m d[m]·T3[m, ·, ·]` of row `row` for each direction `d`.
    pub(super) fn row_thirds(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        directions: &[Array1<f64>],
    ) -> Result<Vec<Array2<f64>>, String> {
        let r = cache.primary.total;
        if directions.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(direction) = directions.iter().find(|direction| direction.len() != r) {
            return Err(format!(
                "bernoulli marginal-slope row third direction length {} != {r}",
                direction.len()
            ));
        }
        if self.effective_flex_active(block_states)? {
            let directions = directions.iter().collect::<Vec<_>>();
            return self.with_flex_row(row, block_states, cache, THIRD_DEGREE, |lowered| {
                lowered.third(&directions)
            });
        }
        let [marginal, slope] = self.surface_thirds(row, block_states, cache)?;
        Ok(directions
            .iter()
            .map(|direction| direction[0] * &marginal + direction[1] * &slope)
            .collect())
    }

    /// `Σ_{m,n} u[m]·v[n]·T4[m, n, ·, ·]` of row `row` for each pair `(u, v)`.
    pub(super) fn row_fourths(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        pairs: &[(&Array1<f64>, &Array1<f64>)],
    ) -> Result<Vec<Array2<f64>>, String> {
        let r = cache.primary.total;
        if let Some((u, v)) = pairs.iter().find(|(u, v)| u.len() != r || v.len() != r) {
            return Err(format!(
                "bernoulli marginal-slope row fourth direction lengths ({},{}) != {r}",
                u.len(),
                v.len()
            ));
        }
        if self.effective_flex_active(block_states)? {
            return self.with_flex_row(row, block_states, cache, FOURTH_DEGREE, |lowered| {
                lowered.fourth(pairs)
            });
        }
        let [marginal, mixed, slope] = self.surface_fourths(row, block_states, cache)?;
        Ok(pairs
            .iter()
            .map(|(u, v)| {
                (u[0] * v[0]) * &marginal
                    + (u[0] * v[1] + u[1] * v[0]) * &mixed
                    + (u[1] * v[1]) * &slope
            })
            .collect())
    }

    /// `Σ_ab gram[a, b]·T3[a, b, ·]` of row `row`.
    pub(super) fn row_third_trace_gradient(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        gram: &[f64],
    ) -> Result<Array1<f64>, String> {
        let primary = &cache.primary;
        let r = primary.total;
        if gram.len() != r * r {
            return Err(format!(
                "bernoulli marginal-slope row trace gram length {} != {}",
                gram.len(),
                r * r
            ));
        }

        if self.effective_flex_active(block_states)? {
            return self.with_flex_row(row, block_states, cache, THIRD_DEGREE, |lowered| {
                lowered.third_trace(gram)
            });
        }
        let thirds = self.surface_thirds(row, block_states, cache)?;
        Ok(thirds
            .iter()
            .map(|third| third.iter().zip(gram).map(|(value, weight)| value * weight).sum::<f64>())
            .collect())
    }
}

/// The `r` unit directions of a row's primaries.
pub(super) fn unit_directions(r: usize) -> Vec<Array1<f64>> {
    (0..r)
        .map(|axis| {
            let mut unit = Array1::zeros(r);
            unit[axis] = 1.0;
            unit
        })
        .collect()
}

/// The `N` row-major `r×r` matrices that `values` holds one after the other.
fn square_matrices<const N: usize>(values: &[f64], r: usize) -> [ArrayView2<'_, f64>; N] {
    std::array::from_fn(|index| {
        ArrayView2::from_shape((r, r), &values[index * r * r..(index + 1) * r * r])
            .expect("a square matrix of the row's primaries")
    })
}
