//! The derivatives along every coefficient of a rigid fit's joint Hessian, and of that
//! Hessian's own first and second derivatives.
//!
//! A coefficient of the surface `C` (marginal 0, slope 1) moves a row along the primary
//! `C` alone, by its loading `x_c`. With designs that move too, by `∂₁x` in the surface
//! `i`, `∂₂x` in the surface `j` and `∂₁₂x` in the surface `i`, the derivative along it
//! sums, over the rows,
//!
//! ```text
//! Jᵀ·(x_c·S[C] + ∂₁x_c·F₁[C] + ∂₂x_c·F₂[C] + ∂₁₂x_c·F₁₂[C])·J
//!   + ×(∂₁x, x_c·F₁[C, i] + ∂₂x_c·F₁₂[C, i]) + ×(∂₂x, x_c·F₂[C, j] + ∂₁x_c·F₁₂[C, j])
//!   + ×(∂₁₂x, x_c·F₁₂[C, i]) + x_c·F₁₂[C, i, j]·(∂₁x·∂₂xᵀ + ∂₂x·∂₁xᵀ)
//! ```
//!
//! for symmetric third-order row tensors `S`, `F₁`, `F₂`, `F₁₂`, where
//! `×(y, v) = y·(Jᵀv)ᵀ + (Jᵀv)·yᵀ`.

use super::exact_eval_cache::*;
use super::family::*;
use super::gradient_paths::*;
use super::hessian_paths::*;
use super::psi_rows::{moves_design, psi_design_rows, row_indices};
use super::*;
use gam_custom_family::PsiDesignMap;
use gam_linalg::pairwise_reduce::BASE_CHUNK;
use rayon::prelude::*;
use std::array::from_fn;

/// A symmetric third-order tensor in the primaries.
pub(super) type RowTensor = [[[f64; 2]; 2]; 2];

/// `[S, F₁, F₂, F₁₂]`.
pub(super) type AxisTensors = [RowTensor; 4];

/// `∂₁X`, `∂₂X` and `∂₁₂X`, each with the surface it moves.
pub(super) type MovedDesigns<'a> = [Option<(usize, &'a PsiDesignMap)>; 3];

/// Rows whose designs are held at once, across all threads.
const SLAB_ROWS: usize = 32 * BASE_CHUNK;

/// `Σ_d step[d]·tensor[d]`, a derivative tensor along a step in the primaries.
pub(super) fn along(step: [f64; 2], tensor: &[RowTensor; 2]) -> RowTensor {
    from_fn(|a| {
        from_fn(|b| from_fn(|c| step[0] * tensor[0][a][b][c] + step[1] * tensor[1][a][b][c]))
    })
}

/// `[S, 0, 0, 0]`, for designs that do not move.
pub(super) fn fixed_designs(still: RowTensor) -> AxisTensors {
    let mut tensors = AxisTensors::default();
    tensors[0] = still;
    tensors
}

/// A block of rows, with its weights in the tensors.
struct AxisRows<'a> {
    surfaces: SurfaceRows<'a>,
    moved: [Option<(usize, Array2<f64>)>; 3],
    tensors: Vec<AxisTensors>,
}

impl AxisRows<'_> {
    /// Adds the block's derivative along the coefficient `column` of `surface`.
    fn add_derivative(
        &self,
        surface: usize,
        column: usize,
        sum: &mut BernoulliBlockHessianAccumulator,
    ) -> Result<(), String> {
        let rows = self.tensors.len();
        let [mut marginal, mut cross, mut slope, mut pairs] = from_fn(|_| Array1::zeros(rows));
        let mut crossed: [Array2<f64>; 3] = from_fn(|_| Array2::zeros((rows, 2)));
        for (row, tensors) in self.tensors.iter().enumerate() {
            let x = self.surfaces[surface][[row, column]];
            let moved: [f64; 3] = from_fn(|design| match &self.moved[design] {
                Some((moved, rows)) if *moved == surface => rows[[row, column]],
                _ => 0.0,
            });
            let [still, first, second, both] = tensors.each_ref().map(|tensor| &tensor[surface]);
            let entry = |a: usize, b: usize| {
                x * still[a][b] + moved[0] * first[a][b] + moved[1] * second[a][b] + moved[2] * both[a][b]
            };
            marginal[row] = entry(0, 0);
            cross[row] = entry(0, 1);
            slope[row] = entry(1, 1);
            let legs = [(first, moved[1]), (second, moved[0]), (both, 0.0)];
            for ((design, crossed), (own, other)) in self.moved.iter().zip(&mut crossed).zip(legs) {
                if let Some((block, _)) = design {
                    for b in 0..2 {
                        crossed[[row, b]] = x * own[*block][b] + other * both[*block][b];
                    }
                }
            }
            if let [Some((i, _)), Some((j, _)), _] = &self.moved {
                pairs[row] = x * both[*i][*j];
            }
        }
        sum.add_surface_grams(&self.surfaces, [&marginal, &cross, &slope]);
        for (design, crossed) in self.moved.iter().zip(&crossed) {
            if let Some((block, design)) = design {
                sum.add_moved_rows(&self.surfaces, *block, design.view(), crossed);
            }
        }
        if let [Some((i, first)), Some((j, second)), _] = &self.moved {
            sum.add_moved_pairs((*i, first.view()), (*j, second.view()), pairs.view());
        }
        Ok(())
    }
}

impl BernoulliMarginalSlopeFamily {
    /// The derivative along every coefficient, in coefficient order, for the tensors
    /// `row_tensors` returns from a row's index and its moved design rows.
    pub(super) fn rigid_axis_derivatives(
        &self,
        rows: &[WeightedOuterRow],
        designs: MovedDesigns<'_>,
        row_tensors: impl Fn(usize, [Option<ArrayView1<'_, f64>>; 3]) -> Result<AxisTensors, String> + Sync,
    ) -> Result<Vec<Array2<f64>>, String> {
        let slices = block_slices(self);
        let marginal = slices.marginal.len();
        let mut sums = (0..slices.total)
            .map(|_| BernoulliBlockHessianAccumulator::new(&slices))
            .collect::<Vec<_>>();
        for slab in rows.chunks(SLAB_ROWS) {
            let blocks = slab
                .par_chunks(BASE_CHUNK)
                .map(|rows| self.axis_rows(rows, designs, &row_tensors))
                .collect::<Result<Vec<_>, _>>()?;
            sums.par_iter_mut().enumerate().try_for_each(|(axis, sum)| {
                let (surface, column) =
                    if axis < marginal { (0, axis) } else { (1, axis - marginal) };
                gam_problem::with_nested_parallel(|| {
                    blocks.iter().try_for_each(|block| block.add_derivative(surface, column, sum))
                })
            })?;
        }
        Ok(sums.iter().map(|sum| sum.to_dense(&slices)).collect())
    }

    fn axis_rows(
        &self,
        rows: &[WeightedOuterRow],
        designs: MovedDesigns<'_>,
        row_tensors: &impl Fn(usize, [Option<ArrayView1<'_, f64>>; 3]) -> Result<AxisTensors, String>,
    ) -> Result<AxisRows<'_>, String> {
        let [first, second, both] = designs.map(|design| {
            design
                .map(|(block, map)| {
                    psi_design_rows([(map, 1.0)], rows, map.ncols()).map(|rows| (block, rows))
                })
                .transpose()
        });
        let moved = [first?, second?, both?];
        let tensors = rows
            .iter()
            .enumerate()
            .map(|(local, row)| {
                let moved =
                    moved.each_ref().map(|design| design.as_ref().map(|(_, rows)| rows.row(local)));
                let tensors = row_tensors(row.index, moved)?;
                Ok(tensors.map(|tensor| tensor.map(|t| t.map(|t| t.map(|value| row.weight * value)))))
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(AxisRows { surfaces: self.surface_rows(&row_indices(rows))?, moved, tensors })
    }

    /// The derivatives along every coefficient of the joint Hessian's derivative along
    /// ψ `psi_index`, or `None` when it moves no design.
    pub(super) fn rigid_psi_hessian_all_beta_axes(
        &self,
        states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        cache: &BernoulliMarginalSlopeExactEvalCache,
        options: &BlockwiseFitOptions,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let Some(axis) = self.psi_axis(derivative_blocks, psi_index)? else {
            return Ok(None);
        };
        let block = axis.block_idx;
        self.rigid_axis_derivatives(
            &cache.outer_weighted_rows_cached(options, self.y.len()),
            [Some((block, &axis.psi_map)), None, None],
            |row, [design, ..]| {
                let step = design.map_or(0.0, |design| design.dot(&states[block].beta));
                let thirds = self.surface_thirds(row, states, cache)?;
                let fourths = self.surface_fourths(row, states, cache)?;
                let third = from_fn(|c| from_fn(|a| from_fn(|b| thirds[c][[a, b]])));
                let along_step =
                    from_fn(|c| from_fn(|a| from_fn(|b| step * fourths[c + block][[a, b]])));
                Ok([along_step, third, RowTensor::default(), RowTensor::default()])
            },
        )
        .map(Some)
    }

    /// The derivatives along every coefficient of the joint Hessian's second derivative
    /// along ψ `psi_i` and either ψ `psi_j` or the coefficients' direction
    /// `beta_direction`, or `None` for a flexible fit.
    pub(super) fn rigid_hyper_information_third_axes(
        &self,
        states: &[ParameterBlockState],
        layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_i: usize,
        psi_j: Option<usize>,
        beta_direction: Option<&Array1<f64>>,
        options: &BlockwiseFitOptions,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        if self.effective_flex_active(states)? {
            return Ok(None);
        }
        if !moves_design(layout, psi_i) || psi_j.is_some_and(|psi_j| !moves_design(layout, psi_j)) {
            return Err(format!(
                "BMS third information requires design hyperparameters, got {psi_i} and {psi_j:?}"
            ));
        }
        let blocks = layout.design_derivative_blocks();
        let located = match psi_j {
            Some(psi_j) => self
                .psi_pair(blocks, psi_i, psi_j)?
                .map(|pair| (pair.first, Some(pair.second), pair.second_design)),
            None => self.psi_axis(blocks, psi_i)?.map(|axis| (axis, None, None)),
        };
        let (first, second, both) = located.ok_or_else(|| {
            format!("BMS third information cannot locate design axes {psi_i} and {psi_j:?}")
        })?;
        let slices = block_slices(self);
        let primary = primary_slices(&slices);
        if beta_direction.is_some_and(|direction| direction.len() != slices.total)
            || (psi_j.is_some() == beta_direction.is_some())
        {
            return Err(
                "BMS third information needs exactly one second hyperparameter or beta direction"
                    .to_string(),
            );
        }
        let i = first.block_idx;
        let designs = [
            Some((i, &first.psi_map)),
            second.as_ref().map(|second| (second.block_idx, &second.psi_map)),
            both.as_ref().map(|both| (i, both)),
        ];
        // The step a design row takes in the primary of its surface at `beta`.
        let step = |design: Option<ArrayView1<'_, f64>>, block: usize, beta: ArrayView1<'_, f64>| {
            let mut step = [0.0; 2];
            step[block] = design.map_or(0.0, |design| design.dot(&beta));
            step
        };
        self.rigid_axis_derivatives(
            &outer_weighted_rows(options, self.y.len()),
            designs,
            |row, [first, second_row, both]| {
                let u = step(first, i, states[i].beta.view());
                let (v, uv) = match (&second, beta_direction) {
                    (Some(second), _) => (
                        step(second_row, second.block_idx, states[second.block_idx].beta.view()),
                        step(both, i, states[i].beta.view()),
                    ),
                    (None, Some(direction)) => {
                        let v = self.row_primary_direction_from_flat(row, &slices, &primary, direction)?;
                        ([v[0], v[1]], step(first, i, direction.slice(s![slices.surface(i)])))
                    }
                    (None, None) => ([0.0; 2], [0.0; 2]),
                };
                let marginal = self.marginal_link_map(states[0].eta[row])?;
                let slope = states[1].eta[row];
                let t3 = self.rigid_row_third_full(row, marginal, slope)?;
                let t4 = self.rigid_row_fourth_full(row, marginal, slope)?;
                let t5 = match self.training_row_grid(row)? {
                    None => rigid_standard_normal_fifth_full(
                        marginal,
                        slope,
                        self.z[row],
                        self.y[row],
                        self.weights[row],
                        self.probit_frailty_scale(),
                    )?,
                    Some(grid) => self.empirical_rigid_row_fifth_full(
                        row,
                        marginal,
                        slope,
                        &grid.nodes,
                        &grid.weights,
                    )?,
                };
                let fifth = along(v, &t5.each_ref().map(|tensor| along(u, tensor)));
                let still = along([1.0, 1.0], &[fifth, along(uv, &t4)]);
                Ok([still, along(v, &t4), along(u, &t4), t3])
            },
        )
        .map(Some)
    }
}
