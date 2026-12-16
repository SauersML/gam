//! Sums over the rows at one coefficient point: the log-likelihood, the score, the
//! joint Hessian, its derivatives, its products and its diagonal.
//!
//! A flexible row enters through its derivatives in the primaries
//! `(q, slope, score warp, link deviation)`. The first two pull back through the
//! marginal and slope design rows; the deviation primaries are the last
//! coefficients themselves. Every sum folds base blocks of a fixed number of rows
//! over the whole pool, so its value depends on neither the pool nor the machine.

use super::exact_eval_cache::*;
use super::family::*;
use super::hessian_paths::*;
use super::residual_repair_kernel::{ResidualDriveKernel, residual_hessian_dense};
use super::row_kernel::*;
use super::*;
use crate::row_kernel::{RowKernelCache, RowSet};
use gam_linalg::pairwise_reduce::par_deterministic_try_block_fold_by_work;
use ndarray::{Axis, ShapeBuilder};
use std::ops::Range;

/// A row's negative log-likelihood, gradient and Hessian in its primaries.
pub(super) struct RowOrderTwo<'a> {
    pub(super) neg_log_lik: f64,
    pub(super) gradient: ArrayView1<'a, f64>,
    pub(super) hessian: ArrayView2<'a, f64>,
}

/// The sums of a flexible fit's rows, the Hessian only when it was asked for.
struct FlexRowSums {
    neg_log_lik: f64,
    gradient: Array1<f64>,
    hessian: Option<BernoulliBlockHessianAccumulator>,
}

/// Folds `rows` rows that cost `work` base rows each into one accumulator. Each
/// leaf keeps its own matrix products on its worker.
pub(super) fn fold_rows<A: Send>(
    rows: usize,
    work: usize,
    zero: impl Fn() -> A + Sync,
    leaf: impl Fn(Range<usize>, &mut A) -> Result<(), String> + Sync,
    add: impl Fn(&mut A, A) + Sync,
) -> Result<A, String> {
    let total = par_deterministic_try_block_fold_by_work(
        rows,
        work,
        |range| {
            gam_problem::with_nested_parallel(|| {
                let mut sum = zero();
                leaf(range, &mut sum)?;
                Ok::<_, String>(sum)
            })
        },
        |mut left, right| {
            add(&mut left, right);
            Ok(left)
        },
    )?;
    Ok(total.unwrap_or_else(zero))
}

impl BernoulliMarginalSlopeFamily {
    /// Row `row`'s state as the cache holds it, in its host pin or its tile.
    fn cached_row_order_two(
        cache: &BernoulliMarginalSlopeExactEvalCache,
        row: usize,
    ) -> Option<RowOrderTwo<'_>> {
        let (pin, local) = match cache.row_primary_hessians.host_pin() {
            Some(pin) => (pin, row),
            None => {
                let (tile, local) = cache.row_primary_hessians.tiles()?.tile_for_row(row)?;
                (&tile.rows, local)
            }
        };
        let r = cache.primary.total;
        let hessian = pin.hess().row(local).to_slice()?;
        Some(RowOrderTwo {
            neg_log_lik: pin.neglog()[local],
            gradient: pin.grad().row(local),
            hessian: ArrayView2::from_shape((r, r), hessian).ok()?,
        })
    }

    /// Row `row`'s state: the cached one, or the row lowered into `scratch`. A
    /// flexible row lowered without `need_hessian` leaves `hessian` stale.
    pub(super) fn row_order_two<'a>(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        cache: &'a BernoulliMarginalSlopeExactEvalCache,
        need_hessian: bool,
        scratch: &'a mut BernoulliMarginalSlopeFlexRowScratch,
    ) -> Result<RowOrderTwo<'a>, String> {
        if let Some(state) = Self::cached_row_order_two(cache, row) {
            return Ok(state);
        }
        let neg_log_lik = if self.effective_flex_active(block_states)? {
            let degree = if need_hessian { 9 } else { 3 };
            self.lower_bms_flex_row_order2_with_moments(
                row,
                block_states,
                &cache.primary,
                Self::row_ctx(cache, row),
                cache
                    .row_cell_moments
                    .as_ref()
                    .and_then(|bundle| bundle.row(row, degree)),
                cache.cell_family_forest.as_ref(),
                need_hessian,
                scratch,
            )?
        } else {
            let marginal = self.marginal_link_map(block_states[0].eta[row])?;
            let (neg_log_lik, gradient, hessian) =
                self.rigid_row_kernel_eval(row, marginal, block_states[1].eta[row])?;
            for a in 0..2 {
                scratch.grad[a] = gradient[a];
                for b in 0..2 {
                    scratch.hess[[a, b]] = hessian[a][b];
                }
            }
            neg_log_lik
        };
        Ok(RowOrderTwo {
            neg_log_lik,
            gradient: scratch.grad.view(),
            hessian: scratch.hess.view(),
        })
    }

    fn flex_row_sums(
        &self,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        need_hessian: bool,
    ) -> Result<FlexRowSums, String> {
        let (slices, primary) = (&cache.slices, &cache.primary);
        let process_monitor_guard = gam_runtime::process_monitor::track_scope(format!(
            "BMS joint score n={} p={} hessian={need_hessian}",
            self.y.len(),
            slices.total
        ));
        let sums = fold_rows(
            self.y.len(),
            1,
            || FlexRowSums {
                neg_log_lik: 0.0,
                gradient: Array1::zeros(slices.total),
                hessian: need_hessian.then(|| BernoulliBlockHessianAccumulator::new(slices)),
            },
            |rows, sums| {
                let mut scratch = BernoulliMarginalSlopeFlexRowScratch::new(primary.total);
                let mut matrices = RowMatrices::new(rows.len(), primary);
                for (local, row) in rows.clone().enumerate() {
                    let state =
                        self.row_order_two(row, block_states, cache, need_hessian, &mut scratch)?;
                    sums.neg_log_lik += state.neg_log_lik;
                    self.pullback_primary_vector_add_into(
                        row,
                        slices,
                        state.gradient,
                        &mut sums.gradient.view_mut(),
                    )?;
                    if need_hessian {
                        matrices.set(local, 1.0, state.hessian);
                    }
                }
                if let Some(hessian) = sums.hessian.as_mut() {
                    let rows = rows.collect::<Vec<_>>();
                    hessian.add_row_matrices(
                        &design_rows(&self.marginal_design, &rows)?,
                        &design_rows(&self.slope_design, &rows)?,
                        &matrices,
                    )?;
                }
                Ok(())
            },
            |left, right| {
                left.neg_log_lik += right.neg_log_lik;
                left.gradient += &right.gradient;
                if let (Some(left), Some(right)) = (left.hessian.as_mut(), &right.hessian) {
                    left.add(right);
                }
            },
        )?;
        drop(process_monitor_guard);
        Ok(sums)
    }

    /// The log-likelihood and score the device reduced from its resident rows, or
    /// `None` when the rows live on the host. A failed launch is an error; it never
    /// falls back to host rows.
    #[cfg(target_os = "linux")]
    pub(super) fn device_joint_gradient(
        cache: &BernoulliMarginalSlopeExactEvalCache,
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        let Some(device) = cache.row_primary_hessians.device() else {
            return Ok(None);
        };
        let reduced = crate::bms::gpu::flex::require_selected_gpu_result(
            "joint gradient",
            crate::bms::gpu::row::launch_bms_flex_row_joint_gradient(device),
        )?;
        if reduced.gradient.len() != cache.slices.total {
            return Err(format!(
                "BMS joint gradient: the device returned {} coefficients for {}",
                reduced.gradient.len(),
                cache.slices.total
            ));
        }
        Ok(Some(ExactNewtonJointGradientEvaluation {
            log_likelihood: reduced.log_likelihood,
            gradient: Array1::from_vec(reduced.gradient),
        }))
    }

    /// The joint Hessian the device reduced from its resident rows, as
    /// [`Self::device_joint_gradient`] reduces the score.
    #[cfg(target_os = "linux")]
    fn device_joint_hessian(
        cache: &BernoulliMarginalSlopeExactEvalCache,
    ) -> Result<Option<Array2<f64>>, String> {
        let Some(device) = cache.row_primary_hessians.device() else {
            return Ok(None);
        };
        let total = cache.slices.total;
        let flat = crate::bms::gpu::flex::require_selected_gpu_result(
            "joint Hessian",
            crate::bms::gpu::row::launch_bms_flex_row_dense(device),
        )?;
        Array2::from_shape_vec((total, total), flat)
            .map(Some)
            .map_err(|error| format!("BMS joint Hessian: device image for {total} coefficients: {error}"))
    }

    #[cfg(target_os = "linux")]
    fn device_joint_hessian_products(
        device: &crate::bms::gpu::row::DeviceResidentRowHess,
        directions: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        let mut products = Array2::<f64>::zeros(directions.raw_dim());
        for (direction, mut product) in directions.columns().into_iter().zip(products.columns_mut()) {
            product.assign(&Array1::from_vec(
                crate::bms::gpu::flex::require_selected_gpu_result(
                    "joint-Hessian product",
                    crate::bms::gpu::row::launch_bms_flex_row_hvp(device, &direction.to_vec()),
                )?,
            ));
        }
        Ok(products)
    }

    /// A flexible fit's log-likelihood and score.
    pub(super) fn flex_joint_gradient(
        &self,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
    ) -> Result<ExactNewtonJointGradientEvaluation, String> {
        #[cfg(target_os = "linux")]
        if let Some(gradient) = Self::device_joint_gradient(cache)? {
            return Ok(gradient);
        }
        let sums = self.flex_row_sums(block_states, cache, false)?;
        Ok(ExactNewtonJointGradientEvaluation {
            log_likelihood: -sums.neg_log_lik,
            gradient: -sums.gradient,
        })
    }

    /// A flexible fit's log-likelihood, score and joint Hessian, from one row pass.
    pub(super) fn flex_joint_gradient_hessian(
        &self,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
    ) -> Result<ExactNewtonJointFusedDenseEvaluation, String> {
        #[cfg(target_os = "linux")]
        if let (Some(gradient), Some(hessian)) =
            (Self::device_joint_gradient(cache)?, Self::device_joint_hessian(cache)?)
        {
            return Ok(ExactNewtonJointFusedDenseEvaluation { gradient, hessian });
        }
        let sums = self.flex_row_sums(block_states, cache, true)?;
        Ok(ExactNewtonJointFusedDenseEvaluation {
            gradient: ExactNewtonJointGradientEvaluation {
                log_likelihood: -sums.neg_log_lik,
                gradient: -sums.gradient,
            },
            hessian: sums
                .hessian
                .ok_or("BMS joint Hessian: the row pass returned none")?
                .to_dense(&cache.slices),
        })
    }

    /// A flexible fit's log-likelihood at the row intercepts of `cache`.
    pub(super) fn flex_log_likelihood(
        &self,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
    ) -> Result<f64, String> {
        let (beta_h, beta_w) = (self.score_beta(block_states)?, self.link_beta(block_states)?);
        fold_rows(
            self.y.len(),
            1,
            || 0.0,
            |rows, log_likelihood| {
                for row in rows {
                    let observed = self.observed_denested_cell_partials(
                        row,
                        Self::row_ctx(cache, row).intercept,
                        block_states[1].eta[row],
                        beta_h,
                        beta_w,
                    )?;
                    let eta = eval_coeff4_at(&observed.coeff, self.z[row]);
                    let (log_cdf, _) =
                        signed_probit_logcdf_and_mills_ratio((2.0 * self.y[row] - 1.0) * eta);
                    *log_likelihood += self.weights[row] * log_cdf;
                }
                Ok(())
            },
            |left, right| *left += right,
        )
    }

    /// The log-likelihood and score of a row kernel's cached rows.
    pub(super) fn row_kernel_joint_gradient<const K: usize>(
        kernel: &impl RowKernel<K>,
        cache: &RowKernelCache<K>,
    ) -> ExactNewtonJointGradientEvaluation {
        ExactNewtonJointGradientEvaluation {
            log_likelihood: row_kernel_log_likelihood(cache, &RowSet::All),
            gradient: -row_kernel_gradient(kernel, cache, &RowSet::All),
        }
    }

    /// The log-likelihood, score and joint Hessian of whichever model is fitted.
    pub(super) fn joint_gradient_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<ExactNewtonJointFusedDenseEvaluation, String> {
        if self.residual_active() {
            let kernel = ResidualDriveKernel::new(self.clone(), block_states.to_vec())?;
            let cache = build_row_kernel_cache(&kernel, &RowSet::All)?;
            return Ok(ExactNewtonJointFusedDenseEvaluation {
                gradient: Self::row_kernel_joint_gradient(&kernel, &cache),
                hessian: residual_hessian_dense(&kernel, &cache)?,
            });
        }
        if !self.effective_flex_active(block_states)? {
            let kernel = BernoulliRigidRowKernel::new(self.clone(), block_states.to_vec());
            let cache = build_row_kernel_cache(&kernel, &RowSet::All)?;
            return Ok(ExactNewtonJointFusedDenseEvaluation {
                gradient: Self::row_kernel_joint_gradient(&kernel, &cache),
                hessian: row_kernel_hessian_dense(&kernel, &cache, &RowSet::All)?,
            });
        }
        let cache = self.build_exact_eval_cache_with_order(block_states)?;
        self.flex_joint_gradient_hessian(block_states, &cache)
    }

    /// The log-likelihood, and each block's score and own Hessian block.
    pub(super) fn evaluate_blockwise_exact_newton(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<FamilyEvaluation, String> {
        let ExactNewtonJointFusedDenseEvaluation {
            gradient: ExactNewtonJointGradientEvaluation { log_likelihood, gradient },
            hessian,
        } = self.joint_gradient_hessian(block_states)?;
        let slices = block_slices(self);
        let blocks = [Some(slices.marginal), Some(slices.slope), slices.residual, slices.h, slices.w];
        Ok(FamilyEvaluation {
            log_likelihood,
            blockworking_sets: blocks
                .into_iter()
                .flatten()
                .map(|block| BlockWorkingSet::ExactNewton {
                    gradient: gradient.slice(s![block.clone()]).to_owned(),
                    hessian: SymmetricMatrix::Dense(
                        hessian.slice(s![block.clone(), block]).to_owned(),
                    ),
                })
                .collect(),
        })
    }

    /// `H·V` for a flexible fit's joint Hessian, every column in one row pass.
    pub(super) fn joint_hessian_products(
        &self,
        directions: ArrayView2<'_, f64>,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
    ) -> Result<Array2<f64>, String> {
        #[cfg(target_os = "linux")]
        {
            if let Some(device) = cache.row_primary_hessians.device() {
                return Self::device_joint_hessian_products(device, directions);
            }
            // A racing inner step applies both executors' states and returns the
            // CPU executor's image; the race times each (gam#3024).
            if let Some(racing) = cache.row_primary_hessians.race() {
                return racing.race.apply(
                    || self.host_joint_hessian_products(directions, block_states, cache),
                    || Self::device_joint_hessian_products(&racing.device, directions).map(drop),
                );
            }
        }
        self.host_joint_hessian_products(directions, block_states, cache)
    }

    fn host_joint_hessian_products(
        &self,
        directions: ArrayView2<'_, f64>,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
    ) -> Result<Array2<f64>, String> {
        let (slices, r) = (&cache.slices, cache.primary.total);
        // Column-major, so a design row multiplies a contiguous column.
        let zero = || Array2::<f64>::zeros((slices.total, directions.ncols()).f());
        let mut columns = zero();
        columns.assign(&directions);
        fold_rows(
            self.y.len(),
            directions.ncols().max(1),
            zero,
            |rows, products| {
                let mut scratch = BernoulliMarginalSlopeFlexRowScratch::new(r);
                let (mut direction, mut action) = (Array1::<f64>::zeros(r), Array1::<f64>::zeros(r));
                for row in rows {
                    let state = self.row_order_two(row, block_states, cache, true, &mut scratch)?;
                    for (column, mut product) in
                        columns.columns().into_iter().zip(products.columns_mut())
                    {
                        self.row_primary_direction_into(row, slices, column, &mut direction);
                        ndarray::linalg::general_mat_vec_mul(
                            1.0,
                            &state.hessian,
                            &direction,
                            0.0,
                            &mut action,
                        );
                        self.pullback_primary_vector_add_into(
                            row,
                            slices,
                            action.view(),
                            &mut product,
                        )?;
                    }
                }
                Ok(())
            },
            |left, right| *left += &right,
        )
    }

    /// [`Self::joint_hessian_products`] for one direction.
    pub(super) fn joint_hessian_product(
        &self,
        direction: &Array1<f64>,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
    ) -> Result<Array1<f64>, String> {
        self.joint_hessian_products(direction.view().insert_axis(Axis(1)), block_states, cache)
            .map(|product| product.index_axis_move(Axis(1), 0))
    }

    /// The diagonal of a flexible fit's joint Hessian.
    pub(super) fn joint_hessian_diagonal(
        &self,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
    ) -> Result<Array1<f64>, String> {
        #[cfg(target_os = "linux")]
        if let Some(device) = cache.row_primary_hessians.device() {
            return crate::bms::gpu::flex::require_selected_gpu_result(
                "joint-Hessian diagonal",
                crate::bms::gpu::row::launch_bms_flex_row_diagonal(device),
            )
            .map(Array1::from_vec);
        }
        let slices = &cache.slices;
        fold_rows(
            self.y.len(),
            1,
            || Array1::<f64>::zeros(slices.total),
            |rows, diagonal| {
                let mut scratch = BernoulliMarginalSlopeFlexRowScratch::new(cache.primary.total);
                for row in rows {
                    let state = self.row_order_two(row, block_states, cache, true, &mut scratch)?;
                    let curvature = state.hessian.diag();
                    self.marginal_design.squared_axpy_row_into(
                        row,
                        curvature[0],
                        &mut diagonal.slice_mut(s![slices.marginal.clone()]),
                    )?;
                    self.slope_design.squared_axpy_row_into(
                        row,
                        curvature[1],
                        &mut diagonal.slice_mut(s![slices.slope.clone()]),
                    )?;
                    diagonal
                        .slice_mut(s![slices.deviations()])
                        .scaled_add(1.0, &curvature.slice(s![2..]));
                }
                Ok(())
            },
            |left, right| *left += &right,
        )
    }

    fn row_primary_directions(
        &self,
        row: usize,
        cache: &BernoulliMarginalSlopeExactEvalCache,
        directions: &[Array1<f64>],
    ) -> Result<Vec<Array1<f64>>, String> {
        directions
            .iter()
            .map(|direction| {
                self.row_primary_direction_from_flat(row, &cache.slices, &cache.primary, direction)
            })
            .collect()
    }

    /// `Σ_i w_i·Jᵢᵀ·Tᵢₖ·Jᵢ` for each output `k`, over the rows of `weighted_rows`:
    /// `row_matrices(i)` returns the row's symmetric primary matrices `Tᵢ₁, …`.
    fn pull_back_row_matrices(
        &self,
        weighted_rows: &[WeightedOuterRow],
        outputs: usize,
        cache: &BernoulliMarginalSlopeExactEvalCache,
        row_matrices: impl Fn(usize) -> Result<Vec<Array2<f64>>, String> + Sync,
    ) -> Result<Vec<BernoulliBlockHessianAccumulator>, String> {
        fold_rows(
            weighted_rows.len(),
            outputs.max(1),
            || {
                (0..outputs)
                    .map(|_| BernoulliBlockHessianAccumulator::new(&cache.slices))
                    .collect::<Vec<_>>()
            },
            |positions, accumulators| {
                let rows = &weighted_rows[positions];
                let mut matrices = (0..outputs)
                    .map(|_| RowMatrices::new(rows.len(), &cache.primary))
                    .collect::<Vec<_>>();
                for (local, weighted) in rows.iter().enumerate() {
                    for (matrices, matrix) in matrices.iter_mut().zip(row_matrices(weighted.index)?) {
                        matrices.set(local, weighted.weight, matrix.view());
                    }
                }
                let indices = rows.iter().map(|weighted| weighted.index).collect::<Vec<_>>();
                let marginal = design_rows(&self.marginal_design, &indices)?;
                let slope = design_rows(&self.slope_design, &indices)?;
                for (accumulator, matrices) in accumulators.iter_mut().zip(&matrices) {
                    accumulator.add_row_matrices(&marginal, &slope, matrices)?;
                }
                Ok(())
            },
            |left, right| {
                for (left, right) in left.iter_mut().zip(&right) {
                    left.add(right);
                }
            },
        )
    }

    /// The derivative of a flexible fit's joint Hessian along each direction, over
    /// every row, or over the rows of `options.outer_score_subsample` with their
    /// Horvitz-Thompson weights.
    pub(super) fn joint_hessian_derivatives(
        &self,
        block_states: &[ParameterBlockState],
        directions: &[Array1<f64>],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        options: &BlockwiseFitOptions,
    ) -> Result<Vec<BernoulliBlockHessianAccumulator>, String> {
        let process_monitor_guard = gam_runtime::process_monitor::track_scope(format!(
            "BMS Hessian derivatives n={} p={} directions={}",
            self.y.len(),
            cache.slices.total,
            directions.len()
        ));
        self.prewarm_flex_cell_bundle(block_states, cache, 15)?;
        let derivatives = self.pull_back_row_matrices(
            &cache.outer_weighted_rows_cached(options, self.y.len()),
            directions.len(),
            cache,
            |row| {
                self.row_primary_third_contracted_many_with_moments(
                    row,
                    block_states,
                    cache,
                    Self::row_ctx(cache, row),
                    &self.row_primary_directions(row, cache, directions)?,
                )
            },
        )?;
        drop(process_monitor_guard);
        Ok(derivatives)
    }

    /// The second derivative of a flexible fit's joint Hessian along each pair of
    /// directions, over the rows of [`Self::joint_hessian_derivatives`].
    pub(super) fn joint_hessian_second_derivatives(
        &self,
        block_states: &[ParameterBlockState],
        pairs: &[(&Array1<f64>, &Array1<f64>)],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        options: &BlockwiseFitOptions,
    ) -> Result<Vec<BernoulliBlockHessianAccumulator>, String> {
        let mut directions = Vec::<Array1<f64>>::new();
        let mut position = |direction: &Array1<f64>| {
            directions.iter().position(|known| known == direction).unwrap_or_else(|| {
                directions.push(direction.clone());
                directions.len() - 1
            })
        };
        let pair_positions = pairs
            .iter()
            .map(|&(u, v)| (position(u), position(v)))
            .collect::<Vec<_>>();
        let process_monitor_guard = gam_runtime::process_monitor::track_scope(format!(
            "BMS Hessian second derivatives n={} p={} pairs={}",
            self.y.len(),
            cache.slices.total,
            pairs.len()
        ));
        self.prewarm_flex_cell_bundle(block_states, cache, 21)?;
        let derivatives = self.pull_back_row_matrices(
            &cache.outer_weighted_rows_cached(options, self.y.len()),
            pairs.len(),
            cache,
            |row| {
                let directions = self.row_primary_directions(row, cache, &directions)?;
                let pairs = pair_positions
                    .iter()
                    .map(|&(u, v)| (&directions[u], &directions[v]))
                    .collect::<Vec<_>>();
                self.row_primary_fourth_contracted_many(
                    row,
                    block_states,
                    cache,
                    Self::row_ctx(cache, row),
                    &pairs,
                )
            },
        )?;
        drop(process_monitor_guard);
        Ok(derivatives)
    }
}
