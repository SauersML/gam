use super::cell_moment_assembly::{
    fill_link_basis_cell_coeff_gradient, fill_score_basis_cell_coeff_jet,
};
use super::exact_eval_cache::*;
use super::family::*;
use super::flex_row::{CellMomentSource, FOURTH_DEGREE, HESSIAN_DEGREE, THIRD_DEGREE};
use super::gradient_paths::*;
use super::hessian_paths::*;
use super::*;
use crate::latent_anchor::{smaller_tail_log_target, solve_log_tail_root};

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
        let warm_seed = self.intercept_warm_starts.as_ref().and_then(|cache| {
            let point = Self::intercept_primary_point(marginal_eta, slope, beta_h, beta_w);
            cache.predictor_seed(row, &point).or_else(|| {
                let tag = hash_intercept_warm_start_key_flex(marginal_eta, slope, beta_h, beta_w);
                cache.load_tagged(row, tag)
            })
        });
        let a_init = match warm_seed {
            Some(seed) => seed,
            None => self.row_intercept_closed_form_seed(row, marginal, slope, beta_w)?,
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
                    Some(grid) => self.evaluate_empirical_grid_calibration_tail(
                        a,
                        slope,
                        beta_h,
                        beta_w,
                        grid,
                        survival_side,
                    )?,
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
        self.build_exact_eval_cache_on_rows(block_states, None, None)
    }

    /// The exact row state at `block_states`, with the intercepts of `context_rows`
    /// (`NaN` in the other rows) and the cell moments of `moment_rows`. `None` is
    /// every row.
    pub(super) fn build_exact_eval_cache_on_rows(
        &self,
        block_states: &[ParameterBlockState],
        context_rows: Option<&[usize]>,
        moment_rows: Option<&[usize]>,
    ) -> Result<BernoulliMarginalSlopeExactEvalCache, String> {
        self.validate_exact_block_state_shapes(block_states)?;
        let slices = block_slices(self);
        let primary = primary_slices(&slices);
        let n = self.y.len();
        let process_monitor_guard = gam_runtime::process_monitor::track_scope(format!(
            "BMS exact-cache build n={n} context_rows={} p={}",
            context_rows.map_or(n, <[usize]>::len),
            slices.total
        ));
        if self.effective_flex_active(block_states)? {
            exact_kernel::reset_tail_cell_moment_cache();
        }
        let solve = |row: usize| self.build_row_exact_context(row, block_states);
        let row_contexts = match context_rows {
            None => (0..n)
                .into_par_iter()
                .map(solve)
                .collect::<Result<Vec<_>, String>>()?,
            Some(rows) => {
                let solved = rows
                    .par_iter()
                    .map(|&row| Ok((row, solve(row)?)))
                    .collect::<Result<Vec<_>, String>>()?;
                let unsolved = BernoulliMarginalSlopeRowExactContext {
                    intercept: f64::NAN,
                    m_a: f64::NAN,
                };
                let mut contexts = vec![unsolved; n];
                for (row, context) in solved {
                    contexts[row] = context;
                }
                contexts
            }
        };
        let row_cell_moments =
            self.build_row_cell_moments_bundle(block_states, &row_contexts, 9, moment_rows)?;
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
        drop(process_monitor_guard);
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
            full_data_outer_rows: gam_runtime::resource::RayonSafeOnce::new(),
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
        let mut a_rows = vec![0.0_f64; n];
        let mut b_rows = vec![0.0_f64; n];
        for row in 0..n {
            a_rows[row] = row_contexts[row].intercept;
            b_rows[row] = block_states[1].eta[row];
        }
        // Subsampled cache builds leave unselected rows at NaN intercepts;
        // the forest requires finite coordinates, so skip the forest rather
        // than poison the partition (those builds are small by design).
        if a_rows.iter().any(|v| !v.is_finite()) || b_rows.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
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

    /// Build a top-of-cycle [`RowCellMomentsBundle`] at the given
    /// `max_degree`. Returns `None` when the FLEX path is inactive, when an
    /// empirical latent grid is in effect (the row kernel takes a non-cell
    /// path), or when the estimated resident bytes exceed the active
    /// resource-policy budget. Numerical equivalence with the per-row path is
    /// unconditional: callers fall back to on-demand cell evaluation when the
    /// bundle is absent.
    pub(super) fn build_row_cell_moments_bundle(
        &self,
        block_states: &[ParameterBlockState],
        row_contexts: &[BernoulliMarginalSlopeRowExactContext],
        max_degree: usize,
        row_mask: Option<&[usize]>,
    ) -> Result<Option<RowCellMomentsBundle>, String> {
        if !self.effective_flex_active(block_states)? {
            return Ok(None);
        }
        // A finite law's rows sum its nodes and read no cell moments.
        if !matches!(self.latent_measure, LatentMeasureKind::StandardNormal) {
            return Ok(None);
        }
        let n = self.y.len();
        let beta_h = self.score_beta(block_states)?;
        let beta_w = self.link_beta(block_states)?;
        let selected_rows: Vec<usize> = match row_mask {
            Some(mask) => mask.iter().copied().filter(|&row| row < n).collect(),
            None => (0..n).collect(),
        };
        if selected_rows.is_empty() {
            return Ok(None);
        }
        let selected_row_count = selected_rows.len();
        let max_cells = self.max_denested_partition_cells_per_row();
        let max_n_cells = selected_row_count.saturating_mul(max_cells);
        let upper_bound_bytes =
            RowCellMomentsBundle::estimated_resident_bytes(n, max_n_cells, max_degree);
        let limit_bytes = self.policy.max_operator_cache_bytes;
        if upper_bound_bytes > limit_bytes {
            log::debug!(
                "[BMS row-cell-moments] skip precompute n={} selected_rows={} max_cells_per_row={} degree={} upper_bound_bytes={} limit_bytes={}",
                n,
                selected_row_count,
                max_cells,
                max_degree,
                upper_bound_bytes,
                limit_bytes
            );
            return Ok(None);
        }
        let process_monitor_guard = gam_runtime::process_monitor::track_scope(format!(
            "BMS row-cell-moments n={n} selected_rows={selected_row_count} degree={max_degree}"
        ));
        let partitions: Vec<(usize, Vec<exact_kernel::DenestedPartitionCell>)> = selected_rows
            .into_par_iter()
            .map(|row| {
                self.denested_partition_cells(
                    row_contexts[row].intercept,
                    block_states[1].eta[row],
                    beta_h,
                    beta_w,
                )
                .map(|cells| (row, cells))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let selected_n = partitions.len();
        let n_cells = partitions
            .iter()
            .map(|(_, cells)| cells.len())
            .sum::<usize>();
        let estimated_bytes =
            RowCellMomentsBundle::estimated_resident_bytes(n, n_cells, max_degree);
        if estimated_bytes > limit_bytes {
            log::debug!(
                "[BMS row-cell-moments] skip precompute n={} selected_rows={} cells={} degree={} estimated_bytes={} limit_bytes={}",
                n,
                selected_n,
                n_cells,
                max_degree,
                estimated_bytes,
                limit_bytes
            );
            return Ok(None);
        }
        let computed_rows = partitions
            .into_par_iter()
            .map(|(row, cells)| {
                let moments = cells
                    .into_iter()
                    .map(|partition_cell| {
                        // Bundle rows are already the reusable state for this
                        // beta snapshot. Under linkwiggle the bit-exact
                        // cross-row LRU key is row-specific, so probing the
                        // fit-lifetime LRU here just adds lock/eviction churn
                        // without reuse. Evaluate directly and let the bundle
                        // carry the reusable moments.
                        exact_kernel::evaluate_cell_derivative_moments_uncached(
                            partition_cell.cell,
                            max_degree,
                        )
                        .map(|state| CachedDenestedCellMoments {
                            partition_cell,
                            state,
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                Ok((row, moments))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut rows = vec![None; n];
        for (row, moments) in computed_rows {
            rows[row] = Some(moments);
        }
        drop(process_monitor_guard);
        Ok(Some(RowCellMomentsBundle {
            max_degree,
            selected_rows: selected_n,
            rows,
        }))
    }

    pub(crate) fn extend_row_cell_moments_bundle(
        &self,
        base: &RowCellMomentsBundle,
        required_degree: usize,
    ) -> Result<Option<RowCellMomentsBundle>, String> {
        if base.max_degree >= required_degree {
            return Ok(Some(base.clone()));
        }
        if !base.covers_all_rows() {
            return Ok(None);
        }
        let n = self.y.len();
        if base.rows.len() != n {
            return Err(format!(
                "BMS row-cell-moments upgrade row-count mismatch: bundle rows={} expected={n}",
                base.rows.len()
            ));
        }
        let n_cells = base
            .rows
            .iter()
            .map(|row| row.as_ref().map_or(0, Vec::len))
            .sum::<usize>();
        let estimated_bytes =
            RowCellMomentsBundle::estimated_resident_bytes(n, n_cells, required_degree);
        let limit_bytes = self.policy.max_operator_cache_bytes;
        if estimated_bytes > limit_bytes {
            log::debug!(
                "[BMS row-cell-moments] skip upgrade n={} selected_rows={} cells={} from_degree={} degree={} estimated_bytes={} limit_bytes={}",
                n,
                base.selected_rows,
                n_cells,
                base.max_degree,
                required_degree,
                estimated_bytes,
                limit_bytes
            );
            return Ok(None);
        }

        let process_monitor_guard = gam_runtime::process_monitor::track_scope(format!(
            "BMS row-cell-moments upgrade n={n} degree={}->{required_degree}",
            base.max_degree
        ));
        let rows = base
            .rows
            .par_iter()
            .map(|row| {
                row.as_ref()
                    .map(|entries| {
                        entries
                            .iter()
                            .map(|entry| {
                                exact_kernel::evaluate_cell_derivative_moments_uncached(
                                    entry.partition_cell.cell,
                                    required_degree,
                                )
                                .map(|state| {
                                    CachedDenestedCellMoments {
                                        partition_cell: entry.partition_cell,
                                        state,
                                    }
                                })
                            })
                            .collect::<Result<Vec<_>, String>>()
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>, String>>()?;
        drop(process_monitor_guard);
        Ok(Some(RowCellMomentsBundle {
            max_degree: required_degree,
            selected_rows: base.selected_rows,
            rows,
        }))
    }

    /// BMS-FLEX GPU milestone 1: pack the row-primary Hessian inputs for the
    /// Stage-2 device kernel in `crate::bms::gpu::row`. Total over the models
    /// the kernel declares (`BMS_FLEX_ROW_KERNEL_CAPABILITY`), which are the
    /// only models selection hands it: any other model, or a primary layout
    /// that disagrees with the family's blocks, is an engine defect and an
    /// `Err` (gam#3000).
    ///
    /// The per-cell coefficient families are built here on the host (cheap
    /// scalar work) so the device kernel reads only flat SoA buffers and
    /// keeps its inner loop free of cubic-cell partial-derivative math.
    pub(super) fn pack_bms_flex_row_kernel_inputs(
        &self,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
    ) -> Result<crate::bms::gpu::row::BmsFlexRowKernelInputsOwned, String> {
        use super::exact_kernel as exact;

        if let Some(missing) = crate::bms::gpu::flex::BMS_FLEX_ROW_KERNEL_CAPABILITY
            .missing_for(&self.flex_row_model())
        {
            return Err(format!(
                "bms_flex_row pack: the row kernel was handed a model it does not compute \
                 (it lacks {missing}); selection reads the same declaration, so this is an \
                 engine defect"
            ));
        }
        let primary = &cache.primary;
        let r = primary.total;
        let h_range = primary.h.clone();
        let w_range = primary.w.clone();
        let p_h = h_range.as_ref().map(|range| range.len()).unwrap_or(0);
        let p_w = w_range.as_ref().map(|range| range.len()).unwrap_or(0);
        if r != 2 + p_h + p_w
            || (p_h > 0 && self.score_warp.is_none())
            || (p_w > 0 && self.link_dev.is_none())
        {
            return Err(format!(
                "bms_flex_row pack: primary layout r={r} p_h={p_h} p_w={p_w} disagrees with the \
                 family's blocks (score-warp={}, link-deviation={})",
                self.score_warp.is_some(),
                self.link_dev.is_some()
            ));
        }
        let beta_h = self.score_beta(block_states)?;
        let beta_w = self.link_beta(block_states)?;
        let scale = self.probit_frailty_scale();
        let n = self.y.len();
        let score_runtime = self.score_warp.as_ref();
        let link_runtime = self.link_dev.as_ref();

        // ── Phase-4 device-moment plan. On Linux+CUDA we skip the host
        //    `cell_moments` fill in the per-row loop and instead build the
        //    moments on the GPU via the cubic-cell substrate, attaching the
        //    resulting `CudaSlice<f64>` directly to the owned bundle so
        //    `launch_bms_flex_row_kernel` consumes it without a host
        //    upload. Hosts without a runtime (and every non-Linux build)
        //    populate the host buffer directly.
        #[cfg(target_os = "linux")]
        let build_device_moments =
            gam_gpu::device_runtime::GpuRuntime::resolve(gam_gpu::global_policy())
                .map_err(String::from)?
                .is_some();
        #[cfg(not(target_os = "linux"))]
        let build_device_moments = false;

        // ── Each row's denested partition. The row-cell-moments bundle
        //    memoizes `denested_partition_cells` at the row's `(a, b)` with its
        //    degree-9 moments. A row the bundle does not hold (the bundle was
        //    refused on its byte budget, or built for an outer-score
        //    subsample) is partitioned here by that same function, as the CPU
        //    row lowering does for it, so the packing never depends on what the
        //    memo happens to cover.
        let moment_degree = crate::bms::gpu::row::MOMENT_STRIDE - 1;
        let memo_row = |row: usize| {
            cache
                .row_cell_moments
                .as_ref()
                .and_then(|bundle| bundle.row(row, moment_degree))
        };
        let partitions: Vec<Vec<exact::DenestedPartitionCell>> = (0..n)
            .into_par_iter()
            .map(|row| match memo_row(row) {
                Some(entries) => Ok(entries.iter().map(|entry| entry.partition_cell).collect()),
                None => self.denested_partition_cells(
                    Self::row_ctx(cache, row).intercept,
                    block_states[1].eta[row],
                    beta_h,
                    beta_w,
                ),
            })
            .collect::<Result<Vec<_>, String>>()?;

        // ── First pass: row offsets + total cell count. The Stage-2 kernel
        //    consumes a CSR `cell_offsets[n+1]` with `total_cells =
        //    cell_offsets[n]`.
        let mut cell_offsets: Vec<u32> = Vec::with_capacity(n + 1);
        cell_offsets.push(0);
        let mut total_cells: u32 = 0;
        for (row, row_cells) in partitions.iter().enumerate() {
            let len_u32 = u32::try_from(row_cells.len()).map_err(|_| {
                format!("bms_flex_row pack: row {row} cell count exceeds u32 range")
            })?;
            total_cells = total_cells
                .checked_add(len_u32)
                .ok_or_else(|| "bms_flex_row pack: total cell count overflows u32".to_string())?;
            cell_offsets.push(total_cells);
        }
        let total_cells_us = total_cells as usize;

        // ── Per-row scalars + observed-point pre-eval buffers.
        let mut row_q = Vec::<f64>::with_capacity(n);
        let mut row_b = Vec::<f64>::with_capacity(n);
        let mut row_mu1 = Vec::<f64>::with_capacity(n);
        let mut row_mu2 = Vec::<f64>::with_capacity(n);
        let mut row_zobs = Vec::<f64>::with_capacity(n);
        let mut row_y = Vec::<f64>::with_capacity(n);
        let mut row_w = Vec::<f64>::with_capacity(n);
        // #415: observed predictor VALUE η(a(θ), θ; z_obs) per row. The device
        // kernel consumes this directly as the Mills margin `s_y·e_obs`,
        // matching the CPU family's `eta_val`.
        let mut row_e_obs = Vec::<f64>::with_capacity(n);
        let mut row_chi = Vec::<f64>::with_capacity(n);
        let mut row_xi = Vec::<f64>::with_capacity(n);
        let mut row_rho = vec![0.0_f64; n * r];
        let mut row_tau = vec![0.0_f64; n * r];
        let mut row_ruv = vec![0.0_f64; n * r * r];
        let mut row_crossing = vec![0.0_f64; n * 3];

        // ── Per-cell SoA arrays sized once.
        let coeff4 = crate::bms::gpu::row::COEFF4;
        let moment_stride = crate::bms::gpu::row::MOMENT_STRIDE;
        let mut cell_c0 = vec![0.0_f64; total_cells_us];
        let mut cell_c1 = vec![0.0_f64; total_cells_us];
        let mut cell_c2 = vec![0.0_f64; total_cells_us];
        let mut cell_c3 = vec![0.0_f64; total_cells_us];
        let mut cell_a = vec![0.0_f64; total_cells_us * coeff4];
        let mut cell_aa = vec![0.0_f64; total_cells_us * coeff4];
        let r_minus_1 = r.saturating_sub(1);
        let mut cell_r_buf = vec![0.0_f64; total_cells_us * r_minus_1 * coeff4];
        let mut cell_ar = vec![0.0_f64; total_cells_us * r_minus_1 * coeff4];
        let mut cell_sbb = vec![0.0_f64; total_cells_us * coeff4];
        let mut cell_sbh = vec![0.0_f64; total_cells_us * p_h * coeff4];
        let mut cell_sbw = vec![0.0_f64; total_cells_us * p_w * coeff4];
        // When `build_device_moments` is set, the host `cell_moments` vec
        // is unused (the launcher consumes the device buffer); we leave
        // it empty so it doesn't waste RAM in large-scale jobs.
        let mut cell_moments: Vec<f64> = if build_device_moments {
            Vec::new()
        } else {
            vec![0.0_f64; total_cells_us * moment_stride]
        };
        // Per-cell SoA for the device cubic-cell substrate. The substrate owns
        // canonical branch classification; this caller supplies only cell
        // geometry, so its tolerance cannot drift from the kernel boundary.
        let mut gpu_cells: Vec<crate::gpu_kernels::cubic_cell::GpuDenestedCubicCell> =
            Vec::with_capacity(total_cells_us);

        // Reusable per-row coefficient buffers. Same layout as
        // BernoulliMarginalSlopeFlexRowScratch's owned [f64;4] slices.
        let mut coeff_u: Vec<[f64; 4]> = vec![[0.0; 4]; r];
        let mut coeff_au: Vec<[f64; 4]> = vec![[0.0; 4]; r];
        let mut coeff_bu: Vec<[f64; 4]> = vec![[0.0; 4]; r];
        // Reusable per-row observed-point coefficient families (reset to
        // zero at the top of each row, mirroring coeff_u/au/bu above).
        let mut g_u_fixed: Vec<[f64; 4]> = vec![[0.0; 4]; r];
        let mut g_au_fixed: Vec<[f64; 4]> = vec![[0.0; 4]; r];
        let mut g_bu_fixed: Vec<[f64; 4]> = vec![[0.0; 4]; r];

        for row in 0..n {
            let row_ctx = Self::row_ctx(cache, row);
            let a = row_ctx.intercept;
            let q = block_states[0].eta[row];
            let b = block_states[1].eta[row];
            let marginal = self.marginal_link_map(q)?;
            row_q.push(q);
            row_b.push(b);
            row_mu1.push(marginal.mu1);
            row_mu2.push(marginal.mu2);
            row_zobs.push(self.z[row]);
            row_y.push(self.y[row]);
            row_w.push(self.weights[row]);

            let start = cell_offsets[row] as usize;
            let row_cells = &partitions[row];
            let row_memo = memo_row(row);
            for (local_idx, partition_cell) in row_cells.iter().enumerate() {
                let cell_idx = start + local_idx;
                let cell = partition_cell.cell;
                let z_mid = exact::interval_probe_point(cell.left, cell.right)?;
                let u_mid = a + b * z_mid;

                cell_c0[cell_idx] = cell.c0;
                cell_c1[cell_idx] = cell.c1;
                cell_c2[cell_idx] = cell.c2;
                cell_c3[cell_idx] = cell.c3;

                // dc_da, dc_db (scaled)
                let (dc_da_raw, dc_db_raw) = exact::denested_cell_coefficient_partials(
                    partition_cell.score_span,
                    partition_cell.link_span,
                    a,
                    b,
                );
                let dc_da = scale_coeff4(dc_da_raw, scale);
                let dc_db = scale_coeff4(dc_db_raw, scale);
                let (dc_daa_raw, dc_dab_raw, dc_dbb_raw) = exact::denested_cell_second_partials(
                    partition_cell.score_span,
                    partition_cell.link_span,
                    a,
                    b,
                );
                let dc_daa = scale_coeff4(dc_daa_raw, scale);
                let dc_dab = scale_coeff4(dc_dab_raw, scale);
                let dc_dbb = scale_coeff4(dc_dbb_raw, scale);

                // cell_a, cell_aa.
                let a_base = cell_idx * coeff4;
                for k in 0..coeff4 {
                    cell_a[a_base + k] = dc_da[k];
                    cell_aa[a_base + k] = dc_daa[k];
                }

                // Reset per-row-cell coefficient families.
                for slot in coeff_u.iter_mut() {
                    *slot = [0.0; 4];
                }
                for slot in coeff_au.iter_mut() {
                    *slot = [0.0; 4];
                }
                for slot in coeff_bu.iter_mut() {
                    *slot = [0.0; 4];
                }
                coeff_u[1] = dc_db;
                coeff_au[1] = dc_dab;
                coeff_bu[1] = dc_dbb;

                if let (Some(h_range), Some(runtime)) = (h_range.as_ref(), score_runtime) {
                    Self::for_each_deviation_basis_cubic_at(
                        runtime,
                        h_range,
                        z_mid,
                        "score-warp",
                        |_, idx, basis_span| {
                            fill_score_basis_cell_coeff_jet(
                                idx,
                                basis_span,
                                b,
                                scale,
                                &mut coeff_u,
                                &mut coeff_bu,
                            );
                            Ok(())
                        },
                    )?;
                }
                if let (Some(w_range), Some(runtime)) = (w_range.as_ref(), link_runtime) {
                    Self::for_each_deviation_basis_cubic_at(
                        runtime,
                        w_range,
                        u_mid,
                        "link-wiggle",
                        |_, idx, basis_span| {
                            fill_link_basis_cell_coeff_gradient(
                                idx,
                                basis_span,
                                a,
                                b,
                                scale,
                                &mut coeff_u,
                                &mut coeff_au,
                                &mut coeff_bu,
                            );
                            Ok(())
                        },
                    )?;
                }

                // cell_r / cell_ar: indexed u in 1..r → slot u-1.
                let r_base = cell_idx * r_minus_1 * coeff4;
                for u in 1..r {
                    let off = r_base + (u - 1) * coeff4;
                    for k in 0..coeff4 {
                        cell_r_buf[off + k] = coeff_u[u][k];
                        cell_ar[off + k] = coeff_au[u][k];
                    }
                }
                // cell_sbb = coeff_bu[1].
                for k in 0..coeff4 {
                    cell_sbb[a_base + k] = coeff_bu[1][k];
                }
                // cell_sbh[c, j, *] = coeff_bu[h_range.start + j].
                if let Some(h_range) = h_range.as_ref() {
                    let h_base = cell_idx * p_h * coeff4;
                    for j in 0..p_h {
                        let off = h_base + j * coeff4;
                        let src = &coeff_bu[h_range.start + j];
                        for k in 0..coeff4 {
                            cell_sbh[off + k] = src[k];
                        }
                    }
                }
                // cell_sbw[c, j, *] = coeff_bu[w_range.start + j].
                if let Some(w_range) = w_range.as_ref() {
                    let w_base = cell_idx * p_w * coeff4;
                    for j in 0..p_w {
                        let off = w_base + j * coeff4;
                        let src = &coeff_bu[w_range.start + j];
                        for k in 0..coeff4 {
                            cell_sbw[off + k] = src[k];
                        }
                    }
                }
                // Always push the cell into the device-substrate SoA so
                // it's available for the Phase-4 GPU moment build below.
                // Push order is `cell_idx` (= start + local_idx) so the
                // resulting `[total_cells, MOMENT_STRIDE]` device buffer
                // is indexed identically to the host `cell_moments` vec.
                assert_eq!(gpu_cells.len(), cell_idx);
                gpu_cells.push(crate::gpu_kernels::cubic_cell::GpuDenestedCubicCell {
                    left: cell.left,
                    right: cell.right,
                    c0: cell.c0,
                    c1: cell.c1,
                    c2: cell.c2,
                    c3: cell.c3,
                });
                // cell_moments: copy state.moments, zero-pad to 10 — only
                // when host moments are selected. When the device-moment
                // build is selected, this storage is
                // skipped entirely and the substrate produces moments
                // directly on the GPU below. A row outside the memo takes the
                // bundle's own evaluator at the bundle's degree.
                if !build_device_moments {
                    let state = match row_memo {
                        Some(entries) => std::borrow::Cow::Borrowed(&entries[local_idx].state),
                        None => std::borrow::Cow::Owned(
                            exact::evaluate_cell_derivative_moments_uncached(cell, moment_degree)?,
                        ),
                    };
                    let mom_base = cell_idx * moment_stride;
                    let src_moments: &[f64] = &state.moments;
                    let copy_len = src_moments.len().min(moment_stride);
                    for k in 0..copy_len {
                        cell_moments[mom_base + k] = src_moments[k];
                    }
                }
            }

            let crossing = moving_edge_second_partials(row_cells, b, scale);
            row_crossing[row * 3..row * 3 + 3].copy_from_slice(&crossing);

            // ── Observed-point pre-evaluation (mirrors CPU lines 9265–9314).
            let z_obs = self.z[row];
            let u_obs = a + b * z_obs;
            let obs = self.observed_denested_cell_partials(row, a, b, beta_h, beta_w)?;
            let chi_obs = eval_coeff4_at(&obs.dc_da, z_obs);
            let xi_obs = eval_coeff4_at(&obs.dc_daa, z_obs);
            // #415: the observed predictor VALUE (degree-0 term), mirroring the
            // CPU family `eta_val = eval_coeff4_at(&obs.coeff, z_obs)`.
            let eta_val = eval_coeff4_at(&obs.coeff, z_obs);
            row_chi.push(chi_obs);
            row_xi.push(xi_obs);
            row_e_obs.push(eta_val);

            // g_u_fixed / g_au_fixed / g_bu_fixed at z_obs (score) / u_obs (link).
            // Reset the hoisted buffers to zero before refilling this row.
            for slot in g_u_fixed.iter_mut() {
                *slot = [0.0; 4];
            }
            for slot in g_au_fixed.iter_mut() {
                *slot = [0.0; 4];
            }
            for slot in g_bu_fixed.iter_mut() {
                *slot = [0.0; 4];
            }
            g_u_fixed[1] = obs.dc_db;
            g_au_fixed[1] = obs.dc_dab;
            g_bu_fixed[1] = obs.dc_dbb;
            if let (Some(h_range), Some(runtime)) = (h_range.as_ref(), score_runtime) {
                Self::for_each_deviation_basis_cubic_at(
                    runtime,
                    h_range,
                    z_obs,
                    "score-warp observed",
                    |_, idx, basis_span| {
                        fill_score_basis_cell_coeff_jet(
                            idx,
                            basis_span,
                            b,
                            scale,
                            &mut g_u_fixed,
                            &mut g_bu_fixed,
                        );
                        Ok(())
                    },
                )?;
            }
            if let (Some(w_range), Some(runtime)) = (w_range.as_ref(), link_runtime) {
                Self::for_each_deviation_basis_cubic_at(
                    runtime,
                    w_range,
                    u_obs,
                    "link-wiggle observed",
                    |_, idx, basis_span| {
                        fill_link_basis_cell_coeff_gradient(
                            idx,
                            basis_span,
                            a,
                            b,
                            scale,
                            &mut g_u_fixed,
                            &mut g_au_fixed,
                            &mut g_bu_fixed,
                        );
                        Ok(())
                    },
                )?;
            }

            // Build rho / tau via eval_coeff4_at, mirroring CPU :9319–:9322.
            let row_rho_base = row * r;
            let row_tau_base = row * r;
            for u in 1..r {
                row_rho[row_rho_base + u] = eval_coeff4_at(&g_u_fixed[u], z_obs);
                row_tau[row_tau_base + u] = eval_coeff4_at(&g_au_fixed[u], z_obs);
            }
            // The index's second derivatives in the primaries all pair the slope.
            let row_ruv_base = row * r * r;
            for v in 1..r {
                let val = eval_coeff4_at(&g_bu_fixed[v], z_obs);
                row_ruv[row_ruv_base + r + v] = val;
                row_ruv[row_ruv_base + v * r + 1] = val;
            }
        }

        // ── Phase-4: when device-moment build was selected, dispatch the
        //    cubic-cell substrate now (all rows' cells were collected in
        //    `gpu_cells` during the per-row loop). The
        //    returned device buffer lives on the shared CUDA context the
        //    bms_flex_row backend also uses, so the launcher consumes it
        //    without any cross-context copying.
        #[cfg(target_os = "linux")]
        let cell_moments_device: Option<cudarc::driver::CudaSlice<f64>> = if build_device_moments {
            use crate::gpu_kernels::cubic_cell::{
                CubicCellDerivativeMomentHostView, CubicCellDerivativeMomentOutput,
                try_build_cubic_cell_derivative_moments,
            };
            // Sanity: the per-row loop must have produced exactly one
            // entry per cell index.
            if gpu_cells.len() != total_cells_us {
                return Err(format!(
                    "bms_flex_row pack: gpu_cells.len()={} mismatch total_cells={}",
                    gpu_cells.len(),
                    total_cells_us
                ));
            }
            let view = CubicCellDerivativeMomentHostView {
                cells: &gpu_cells,
                max_degree: crate::bms::gpu::row::MOMENT_STRIDE - 1,
            };
            let CubicCellDerivativeMomentOutput {
                d_moments,
                status,
                stride,
                n_cells,
            } = try_build_cubic_cell_derivative_moments(view)
                .map_err(|err| format!("bms_flex_row device-moment build failed: {err}"))?
                .ok_or_else(|| "bms_flex_row device-moment build returned no output".to_string())?;
            if stride != crate::bms::gpu::row::MOMENT_STRIDE || n_cells != total_cells_us {
                return Err(format!(
                    "bms_flex_row device-moment substrate returned bad shape: \
                     stride={stride} n_cells={n_cells} expected stride={} cells={}",
                    crate::bms::gpu::row::MOMENT_STRIDE,
                    total_cells_us
                ));
            }
            let refused = status
                .iter()
                .filter(|&&s| s != crate::gpu_kernels::cubic_cell::CubicCellMomentStatus::Ok)
                .count();
            if refused > 0 {
                return Err(format!(
                    "bms_flex_row device-moment kernel refused {refused}/{} cell(s)",
                    status.len()
                ));
            }
            // The runtime path keeps the device buffer alive on the owned
            // bundle and lets the launcher feed it straight into the row kernel.
            Some(d_moments)
        } else {
            None
        };
        // Free the now-unneeded scratch.
        drop(gpu_cells);

        Ok(crate::bms::gpu::row::BmsFlexRowKernelInputsOwned {
            n_rows: n,
            r,
            p_h,
            p_w,
            s_f: scale,
            q: row_q,
            b: row_b,
            mu_1: row_mu1,
            mu_2: row_mu2,
            z_obs: row_zobs,
            y: row_y,
            w: row_w,
            e_obs: row_e_obs,
            crossing: row_crossing,
            cell_offsets,
            cell_c0,
            cell_c1,
            cell_c2,
            cell_c3,
            cell_a,
            cell_aa,
            cell_r: cell_r_buf,
            cell_ar,
            cell_sbb,
            cell_sbh,
            cell_sbw,
            cell_moments,
            #[cfg(target_os = "linux")]
            cell_moments_device,
            chi_obs: row_chi,
            xi_obs: row_xi,
            rho_u: row_rho,
            tau_u: row_tau,
            r_uv: row_ruv,
        })
    }

    /// The model this family asks a FLEX row kernel to evaluate. The law and the
    /// blocks are fixed when the family is made, so every call answers the same.
    pub(super) fn flex_row_model(&self) -> crate::bms::gpu::flex::BmsFlexRowModel {
        crate::bms::gpu::flex::BmsFlexRowModel {
            latent_integral: self.latent_measure.integral(),
            score_warp: self.score_warp.is_some(),
            link_deviation: self.link_dev.is_some(),
            residual_repair: self.residual.is_some(),
        }
    }

    /// The contiguous row-major dense views of both designs, which the
    /// device-resident executor keeps on the device; `None` when either design
    /// has none.
    fn flex_dense_designs(&self) -> Option<(&[f64], &[f64])> {
        Some((
            self.marginal_design.as_dense_ref()?.as_slice()?,
            self.slope_design.as_dense_ref()?.as_slice()?,
        ))
    }

    /// The shape this family's row-primary Hessian is raced and recorded on
    /// (gam#3024): the device executor the designs admit (resident with dense
    /// designs, a host pin otherwise), the rows, the primary, marginal, slope
    /// and total coefficient widths, and the CPU executor's threads.
    fn flex_row_kernel_shape(&self) -> gam_gpu::RowKernelShape {
        let slices = block_slices(self);
        let primary = primary_slices(&slices);
        let resident = cfg!(target_os = "linux") && self.flex_dense_designs().is_some();
        gam_gpu::RowKernelShape {
            kernel: if resident {
                gam_gpu::GpuKernel::MarginalSlopeRows
            } else {
                gam_gpu::GpuKernel::MarginalSlopeRowsHostPin
            },
            rows: self.y.len(),
            widths: [
                primary.total,
                slices.marginal.len(),
                slices.slope.len(),
                slices.total,
            ],
            threads: rayon::current_num_threads(),
        }
    }

    /// Which kernel builds this family's row-primary Hessian: the one decision,
    /// read at fit entry (where `gpu=required` for a model the device kernel
    /// does not compute is refused before any seed) and by every cache build.
    pub(super) fn flex_row_kernel_decision(&self) -> Result<gam_gpu::GpuDecision, String> {
        crate::bms::gpu::flex::require_row_primary_hessian_supported(
            &self.flex_row_model(),
            self.flex_row_kernel_shape(),
        )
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
            BMS_ROW_PRIMARY_HESSIAN_EXPECTED_REUSE_PASSES,
            stable_capacity,
            runtime_available,
            workspace_pinned,
        );
        let gpu_decision = self.flex_row_kernel_decision()?;
        let resident = gpu_decision.kernel == gam_gpu::GpuKernel::MarginalSlopeRows;
        // The host-pin device executor builds the pin the memory plan sizes, so
        // under `auto` it is raced or run only where the plan materializes one,
        // and raced only where the discarded device pin fits beside the kept
        // CPU pin. `required` runs it wherever it is selected.
        let host_pin_admitted =
            plan.materialize || matches!(gpu_decision.policy, gam_gpu::GpuPolicy::Required);
        let host_pin_race_fits = plan.materialize
            && plan
                .workspace_pinned_bytes
                .saturating_add(plan.bytes.saturating_mul(2))
                <= plan.global_pin_budget_bytes;
        let race = gpu_decision.race.filter(|_| resident || host_pin_race_fits);
        let use_gpu = gpu_decision.use_gpu && (resident || host_pin_admitted);
        let gpu_decision = if (use_gpu, race) == (gpu_decision.use_gpu, gpu_decision.race) {
            gpu_decision
        } else {
            gam_gpu::GpuDecision {
                use_gpu,
                race,
                reason: "cpu-device-host-pin-outside-memory-plan",
                ..gpu_decision
            }
        };
        // When policy selects GPU, or races it, backend readiness is part of the
        // execution contract. A failed probe is surfaced immediately; silently
        // changing algorithms after selection would make both performance and
        // failure semantics data-dependent.
        if use_gpu || race.is_some() {
            crate::bms::gpu::flex::BmsFlexGpuBackend::probe()
                .map_err(|err| format!("BMS FLEX GPU backend probe failed: {err}"))?;
        }
        // GPU selection is fail-closed: every backend error is returned to the
        // caller. The device kernel is selected only for a model it declares,
        // and the packer is total over those models, so no input it is handed
        // can send the build back to the CPU. CPU execution remains a separate
        // policy decision, never an implicit retry of a selected GPU algorithm.
        if let Some(shape) = race {
            // A race times the whole inner step each executor would run: the
            // resident device state serves every inner CG HVP, so both builds
            // and every HVP against them are timed; the host pin serves the
            // same HVPs either way, so its build is the race.
            #[cfg(target_os = "linux")]
            if resident {
                let (race, cpu, device) = gam_gpu::ReusedStateRace::build(
                    shape,
                    || {
                        self.build_row_primary_hessian_cpu_cache(
                            block_states,
                            cache,
                            &plan,
                            &gpu_decision,
                        )
                    },
                    || self.build_row_primary_hessian_device_resident(block_states, cache),
                )?;
                return Ok(RowPrimaryEvalCache::Racing(Box::new(RowPrimaryEvalRace {
                    cpu,
                    device,
                    race,
                })));
            }
            return gam_gpu::race_row_kernel(
                shape,
                || {
                    self.build_row_primary_hessian_cpu_cache(
                        block_states,
                        cache,
                        &plan,
                        &gpu_decision,
                    )
                },
                || {
                    self.build_row_primary_hessian_device_outputs(block_states, cache)
                        .map(drop)
                },
            );
        }
        if !use_gpu {
            return self.build_row_primary_hessian_cpu_cache(
                block_states,
                cache,
                &plan,
                &gpu_decision,
            );
        }
        let process_monitor_guard = gam_runtime::process_monitor::track_scope(format!(
            "BMS row-primary-hessian-device n={n} r={r} kernel={}",
            gpu_decision.kernel.as_str()
        ));
        #[cfg(target_os = "linux")]
        if resident {
            let device_state =
                self.build_row_primary_hessian_device_resident(block_states, cache)?;
            drop(process_monitor_guard);
            return Ok(RowPrimaryEvalCache::Device(device_state));
        }
        let outputs = self.build_row_primary_hessian_device_outputs(block_states, cache)?;
        let packed_neglog = Array1::<f64>::from_vec(outputs.neglog);
        let packed_grad = Array2::<f64>::from_shape_vec((n, r), outputs.grad)
            .map_err(|err| format!("bms_flex_row grad shape: {err}"))?;
        let packed_hess = Array2::<f64>::from_shape_vec((n, r * r), outputs.hess)
            .map_err(|err| format!("bms_flex_row hess shape: {err}"))?;
        drop(process_monitor_guard);
        Ok(RowPrimaryEvalCache::Host(RowPrimaryEvalPin::new(
            packed_neglog,
            packed_grad,
            packed_hess,
            self.search.as_ref().map(|member| Arc::clone(&member.lane)),
        )))
    }

    /// The device-resident executor's state: the n×r² row Hessian and both
    /// dense designs, kept on the device for every subsequent HVP, diagonal
    /// and gradient launch.
    #[cfg(target_os = "linux")]
    fn build_row_primary_hessian_device_resident(
        &self,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
    ) -> Result<crate::bms::gpu::row::DeviceResidentRowHess, String> {
        let (md_slice, gd_slice) = self
            .flex_dense_designs()
            .ok_or("BMS FLEX device-resident row kernel needs contiguous dense designs")?;
        let owned = self.pack_bms_flex_row_kernel_inputs(block_states, cache)?;
        let block_layout = crate::bms::gpu::row::BmsFlexBlockLayout {
            p_m: cache.slices.marginal.len(),
            p_g: cache.slices.slope.len(),
            h: cache.slices.h.clone(),
            w: cache.slices.w.clone(),
            p_total: cache.slices.total,
        };
        let primary_layout = crate::bms::gpu::row::BmsFlexPrimaryLayout {
            h: cache.primary.h.clone(),
            w: cache.primary.w.clone(),
            r: cache.primary.total,
        };
        crate::bms::gpu::row::launch_bms_flex_row_kernel_device_resident(
            owned.as_borrowed(),
            md_slice,
            gd_slice,
            block_layout,
            primary_layout,
        )
        .map_err(|err| format!("BMS FLEX device-resident row launch failed: {err}"))
    }

    /// The host-pin device executor's rows: the device kernel's neglog,
    /// gradient and row Hessian, copied back to the host.
    fn build_row_primary_hessian_device_outputs(
        &self,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
    ) -> Result<crate::bms::gpu::row::BmsFlexRowKernelOutputs, String> {
        let owned = self.pack_bms_flex_row_kernel_inputs(block_states, cache)?;
        crate::bms::gpu::row::launch_bms_flex_row_kernel(owned.as_borrowed())
            .map_err(|err| format!("BMS FLEX row launch failed: {err}"))
    }

    /// The CPU executor's cache under the memory plan: a pin when the plan
    /// materializes one, tiles when reuse pays for them and they fit, otherwise
    /// nothing, and the rows are streamed.
    fn build_row_primary_hessian_cpu_cache(
        &self,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        plan: &RowPrimaryHessianCachePlan,
        gpu_decision: &gam_gpu::GpuDecision,
    ) -> Result<RowPrimaryEvalCache, String> {
        let n = self.y.len();
        let r = cache.primary.total;
        if !plan.materialize {
            let tiled_budget_bytes = plan
                .global_pin_budget_bytes
                .saturating_sub(plan.workspace_pinned_bytes);
            if plan.expected_reuse_passes >= BMS_ROW_PRIMARY_HESSIAN_MIN_REUSE_PASSES
                && plan.bytes <= tiled_budget_bytes
                && n > 0
            {
                let process_monitor_guard = gam_runtime::process_monitor::track_scope(format!(
                    "BMS row-primary-hessian-tiles n={n} r={r} bytes={} tile_rows={} global_budget={}",
                    plan.bytes, BMS_ROW_PRIMARY_HESSIAN_TILE_ROWS, plan.global_pin_budget_bytes
                ));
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
                drop(process_monitor_guard);
                return Ok(RowPrimaryEvalCache::Tiled(RowPrimaryEvalTiles::new(
                    n,
                    r,
                    BMS_ROW_PRIMARY_HESSIAN_TILE_ROWS,
                    tiles,
                )));
            }
            return Ok(RowPrimaryEvalCache::Empty);
        }
        let process_monitor_guard = gam_runtime::process_monitor::track_scope(format!(
            "BMS row-primary-hessian-cache n={n} r={r} bytes={} single_budget={} global_budget={}",
            plan.bytes, plan.single_cache_budget_bytes, plan.global_pin_budget_bytes
        ));
        let rows = self.build_row_primary_hessian_pin(block_states, cache, 0..n)?;
        drop(process_monitor_guard);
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
        options: &BlockwiseFitOptions,
        expected_beta_dim: usize,
    ) -> Result<Array2<f64>, String> {
        if !self.effective_flex_active(block_states)? {
            return Err(
                "BMS Murphy-Topel flex z-sensitivity requires an active score_warp or link_dev block"
                    .to_string(),
            );
        }
        // Murphy–Topel is a full-data covariance correction. Never inherit an
        // outer-score subsample mask from an optimization probe.
        let mut full_options = options.clone();
        full_options.outer_score_subsample = None;
        full_options.auto_outer_subsample = false;
        let cache = self.build_or_reuse_shared_exact_cache(block_states, &full_options, false)?;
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

    pub(super) fn observed_denested_cell_partials(
        &self,
        row: usize,
        a: f64,
        b: f64,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
    ) -> Result<ObservedDenestedCellPartials, String> {
        shared_observed_denested_cell_partials(
            self.z[row],
            a,
            b,
            self.score_warp.as_ref(),
            beta_h,
            self.link_dev.as_ref(),
            beta_w,
            self.probit_frailty_scale(),
        )
    }

    pub(super) fn observed_denested_cell_partials_at_z(
        &self,
        z_value: f64,
        a: f64,
        b: f64,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
    ) -> Result<ObservedDenestedCellPartials, String> {
        shared_observed_denested_cell_partials(
            z_value,
            a,
            b,
            self.score_warp.as_ref(),
            beta_h,
            self.link_dev.as_ref(),
            beta_w,
            self.probit_frailty_scale(),
        )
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

/// What the moving edges of the link deviation's support add to the calibration's
/// second derivatives in `(a, a)`, `(a, b)` and `(b, b)` when it is summed cell by
/// cell. The deviation's slope drops to zero there, and the edge
/// `z = (τ − a)/b` moves with the row.
fn moving_edge_second_partials(
    cells: &[super::exact_kernel::DenestedPartitionCell],
    b: f64,
    scale: f64,
) -> [f64; 3] {
    let mut out = [0.0; 3];
    for pair in cells.windows(2) {
        let super::exact_kernel::PartitionEdge::Crossing { tau } = pair[0].right_edge else {
            continue;
        };
        let z = pair[0].cell.right;
        let kink = pair[0].link_span.first_derivative(tau) - pair[1].link_span.first_derivative(tau);
        let term = -scale * kink * (-pair[0].cell.q(z)).exp() / (std::f64::consts::TAU * b);
        for (out, power) in out.iter_mut().zip([1.0, z, z * z]) {
            *out += term * power;
        }
    }
    out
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
