//! Sums over the rows of the derivatives along ψ, a hyperparameter that moves the
//! design of the marginal block (0) or of the slope block (1).
//!
//! At fixed coefficients `β` such a ψ moves a row along the primary of its block
//! alone, by `∂_ψx·β`. Each row derivative therefore enters through its contractions
//! with those two unit directions, which all ψ share.

use super::exact_eval_cache::*;
use super::family::*;
use super::hessian_paths::*;
use super::joint_rows::fold_rows;
use super::*;
use crate::custom_family::CustomFamilyBlockPsiDerivative;
use gam_custom_family::PsiDesignMap;
use gam_linalg::faer_ndarray::{fast_ab, fast_atb};

/// The design derivative behind one ψ.
pub(super) struct PsiAxisSpec {
    /// The block whose design moves, which is also the primary that it moves.
    pub(super) block_idx: usize,
    pub(super) local_idx: usize,
    pub(super) psi_map: PsiDesignMap,
}

/// The two designs a ψ pair moves, with `∂²X/∂ψ_i∂ψ_j` when both move one block.
pub(super) struct PsiPair {
    pub(super) first: PsiAxisSpec,
    pub(super) second: PsiAxisSpec,
    pub(super) second_design: Option<PsiDesignMap>,
}

/// A ψ derivative of the objective, of its score and of its joint Hessian.
struct PsiSums {
    objective: f64,
    score: Array1<f64>,
    hessian: BernoulliBlockHessianAccumulator,
}

impl PsiSums {
    fn zeros(slices: &BlockSlices) -> Self {
        Self {
            objective: 0.0,
            score: Array1::zeros(slices.total),
            hessian: BernoulliBlockHessianAccumulator::new(slices),
        }
    }

    fn add(&mut self, other: &Self) {
        self.objective += other.objective;
        self.score += &other.score;
        self.hessian.add(&other.hessian);
    }

    fn add_all(left: &mut Vec<Self>, right: Vec<Self>) {
        for (left, right) in left.iter_mut().zip(&right) {
            left.add(right);
        }
    }

    fn into_first_order(self, slices: &BlockSlices) -> ExactNewtonJointPsiTerms {
        ExactNewtonJointPsiTerms {
            objective_psi: self.objective,
            score_psi: self.score,
            hessian_psi: Array2::zeros((0, 0)),
            hessian_psi_operator: Some(Arc::new(self.hessian.into_operator(slices))),
        }
    }

    fn into_second_order(self, slices: &BlockSlices) -> ExactNewtonJointPsiSecondOrderTerms {
        ExactNewtonJointPsiSecondOrderTerms {
            objective_psi_psi: self.objective,
            score_psi_psi: self.score,
            hessian_psi_psi: Array2::zeros((0, 0)),
            hessian_psi_psi_operator: Some(Arc::new(self.hessian.into_operator(slices))),
        }
    }
}

/// Whether hyperparameter `psi_index` moves a design, not the likelihood itself.
pub(super) fn moves_design(
    layout: &crate::custom_family::CustomFamilyHyperLayout,
    psi_index: usize,
) -> bool {
    matches!(
        layout.axis(psi_index),
        Some(crate::custom_family::CustomFamilyHyperAxis::DesignPenalty { .. })
    )
}

/// The listed rows of `Σ weight·map`, `width` columns wide.
pub(super) fn psi_design_rows<'a>(
    maps: impl IntoIterator<Item = (&'a PsiDesignMap, f64)>,
    rows: &[WeightedOuterRow],
    width: usize,
) -> Result<Array2<f64>, String> {
    let first = rows.first().map_or(0, |row| row.index);
    let consecutive = rows
        .iter()
        .enumerate()
        .all(|(offset, row)| row.index == first + offset);
    let mut sum = Array2::<f64>::zeros((rows.len(), width));
    for (map, weight) in maps {
        if consecutive {
            let block = map
                .row_chunk(first..first + rows.len())
                .map_err(|error| format!("bernoulli marginal-slope psi design: {error}"))?;
            sum.scaled_add(weight, &block);
            continue;
        }
        for (row, mut sum) in rows.iter().zip(sum.rows_mut()) {
            let row = map
                .row_vector(row.index)
                .map_err(|error| format!("bernoulli marginal-slope psi design: {error}"))?;
            sum.scaled_add(weight, &row);
        }
    }
    Ok(sum)
}

pub(super) fn row_indices(rows: &[WeightedOuterRow]) -> Vec<usize> {
    rows.iter().map(|row| row.index).collect()
}

/// A row's derivatives as [`BernoulliMarginalSlopeFamily::psi_second_order_sums`] reads
/// them for every output: `g[b]`, `H[b, ·]`, `H[b, s]`, `T3[b, ·, ·]`, `T3[s, ·, ·]` and
/// `T4[b, s, ·, ·]` for the surfaces `b`.
struct PsiPairRow<'a> {
    gradient: Array1<f64>,
    curvature: Array2<f64>,
    curvature_leg: [f64; 2],
    thirds: [ArrayView2<'a, f64>; 2],
    third_leg: Array2<f64>,
    fourth_legs: [Array2<f64>; 2],
}

impl BernoulliMarginalSlopeFamily {
    /// The design derivative behind ψ `psi_index`, or `None` when it moves no design.
    pub(super) fn psi_axis(
        &self,
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
    ) -> Result<Option<PsiAxisSpec>, String> {
        let Some((block_idx, local_idx)) = psi_derivative_location(derivative_blocks, psi_index)
        else {
            return Ok(None);
        };
        let (width, label) = match block_idx {
            0 => (self.marginal_design.ncols(), "BernoulliMarginalSlopeFamily marginal"),
            1 => (self.slope_design.ncols(), "BernoulliMarginalSlopeFamily slope"),
            _ => {
                return Err(format!(
                    "bernoulli marginal-slope psi derivatives move the marginal or the slope design, got block {block_idx}"
                ));
            }
        };
        let psi_map = gam_custom_family::resolve_custom_family_x_psi_map(
            &derivative_blocks[block_idx][local_idx],
            self.y.len(),
            width,
            0..self.y.len(),
            label,
            &self.policy,
        )
        .map_err(|error| error.to_string())?;
        Ok(Some(PsiAxisSpec { block_idx, local_idx, psi_map }))
    }

    /// The design derivatives behind the first `count` ψ, or `None` when one of them
    /// moves no design.
    pub(super) fn psi_axes(
        &self,
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        count: usize,
    ) -> Result<Option<Vec<PsiAxisSpec>>, String> {
        (0..count)
            .map(|psi_index| self.psi_axis(derivative_blocks, psi_index))
            .collect()
    }

    /// `∂²X/∂ψ_i∂ψ_j` when both ψ move one block.
    pub(super) fn psi_second_design(
        &self,
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        first: &PsiAxisSpec,
        second: &PsiAxisSpec,
    ) -> Result<Option<PsiDesignMap>, String> {
        if first.block_idx != second.block_idx {
            return Ok(None);
        }
        let block = &derivative_blocks[first.block_idx];
        gam_custom_family::resolve_custom_family_x_psi_psi_map(
            &block[first.local_idx],
            &block[second.local_idx],
            second.local_idx,
            self.y.len(),
            first.psi_map.ncols(),
            0..self.y.len(),
            "BernoulliMarginalSlopeFamily second design",
            &self.policy,
        )
        .map(Some)
        .map_err(|error| error.to_string())
    }

    /// Both designs of a ψ pair, or `None` when one of the two moves no design.
    pub(super) fn psi_pair(
        &self,
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<PsiPair>, String> {
        let (Some(first), Some(second)) =
            (self.psi_axis(derivative_blocks, psi_i)?, self.psi_axis(derivative_blocks, psi_j)?)
        else {
            return Ok(None);
        };
        let second_design = self.psi_second_design(derivative_blocks, &first, &second)?;
        Ok(Some(PsiPair { first, second, second_design }))
    }

    /// The objective, score and Hessian operator of one ψ derivative, over every
    /// row, or over the rows of `options.outer_score_subsample` with their
    /// Horvitz-Thompson weights.
    pub(crate) fn exact_newton_joint_psi_terms_from_cache(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        cache: &BernoulliMarginalSlopeExactEvalCache,
        options: &BlockwiseFitOptions,
    ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        let Some(axis) = self.psi_axis(derivative_blocks, psi_index)? else {
            return Ok(None);
        };
        self.run_psi_row_pass_for_axes(block_states, cache, options, &[axis])
            .map(|mut terms| terms.pop())
    }

    pub(super) fn run_psi_row_pass_for_axes(
        &self,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        options: &BlockwiseFitOptions,
        axes: &[PsiAxisSpec],
    ) -> Result<Vec<ExactNewtonJointPsiTerms>, String> {
        let slices = &cache.slices;
        self.prewarm_flex_cell_bundle(block_states, cache, 15)?;
        let weighted_rows = cache.outer_weighted_rows_cached(options, self.y.len());
        let sums = fold_rows(
            weighted_rows.len(),
            1,
            || axes.iter().map(|_| PsiSums::zeros(slices)).collect::<Vec<_>>(),
            |positions, sums| {
                let rows = &weighted_rows[positions];
                let designs = axes
                    .iter()
                    .map(|axis| psi_design_rows([(&axis.psi_map, 1.0)], rows, axis.psi_map.ncols()))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut terms = axes
                    .iter()
                    .map(|_| {
                        (
                            RowMatrices::new(rows.len(), &cache.primary),
                            Array2::zeros((rows.len(), cache.primary.total)),
                        )
                    })
                    .collect::<Vec<_>>();
                let mut scratch = BernoulliMarginalSlopeFlexRowScratch::new(cache.primary.total);
                for (local, &WeightedOuterRow { index: row, weight, .. }) in rows.iter().enumerate() {
                    let thirds = self.surface_thirds(row, block_states, cache)?;
                    let state = self.row_order_two(row, block_states, cache, true, &mut scratch)?;
                    for (((axis, design), sums), (matrices, crossed)) in
                        axes.iter().zip(&designs).zip(sums.iter_mut()).zip(&mut terms)
                    {
                        let block = axis.block_idx;
                        let psi_row = design.row(local);
                        let step = weight * psi_row.dot(&block_states[block].beta);
                        let curvature = state.hessian.row(block);
                        sums.objective += step * state.gradient[block];
                        sums.score
                            .slice_mut(s![slices.surface(block)])
                            .scaled_add(weight * state.gradient[block], &psi_row);
                        self.pullback_primary_vector_add_into(
                            row,
                            slices,
                            (step * &curvature).view(),
                            &mut sums.score.view_mut(),
                        )?;
                        crossed.row_mut(local).scaled_add(weight, &curvature);
                        matrices.add(local, step, thirds[block]);
                    }
                }
                let surfaces = self.surface_rows(&row_indices(rows))?;
                for (((axis, design), sums), (matrices, crossed)) in
                    axes.iter().zip(&designs).zip(sums.iter_mut()).zip(&terms)
                {
                    sums.hessian.add_row_matrices(&surfaces, matrices);
                    sums.hessian
                        .add_moved_rows(&surfaces, axis.block_idx, design.view(), crossed);
                }
                Ok(())
            },
            PsiSums::add_all,
        )?;
        Ok(sums.into_iter().map(|sums| sums.into_first_order(slices)).collect())
    }

    /// `Σ_j weight_j·∂²/∂ψ_i∂ψ_j` of the objective, its score and its joint Hessian for
    /// each `ψ_i` in `outputs` and the `(j, weight_j)` in `legs`, in one row pass, or
    /// `None` when one of the ψ moves no design.
    ///
    /// The weighted `∂_{ψ_j}X` sum to one leg per block, `z_c`, with step `s_c = z_c·β_c`.
    /// With `y = ∂_{ψ_i}x_b`, `y₂ = Σ_j weight_j·∂²x_b/∂ψ_i∂ψ_j`, `t = y·β_b` and
    /// `t₂ = y₂·β_b`, a row adds, for its gradient `g` and derivatives `H`, `T3`, `T4`:
    ///
    /// ```text
    /// objective  t·H[b, s] + t₂·g[b]
    /// score      g[b]·y₂ + H[b, s]·y + Σ_c t·H[b, c]·z_c + Jᵀ(t₂·H[b, ·] + t·T3[b, s, ·])
    /// Hessian    ×(y₂, H[b, ·]) + ×(y, T3[b, s, ·]) + Σ_c ×(z_c, t·T3[b, c, ·])
    ///              + Σ_c H[b, c]·(y·z_cᵀ + z_c·yᵀ) + Jᵀ(t·T4[b, s, ·, ·] + t₂·T3[b, ·, ·])J
    /// ```
    ///
    /// where `×(y, v) = y·(Jᵀv)ᵀ + (Jᵀv)·yᵀ`.
    fn psi_second_order_sums(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        outputs: std::ops::Range<usize>,
        legs: &[(usize, f64)],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        options: &BlockwiseFitOptions,
    ) -> Result<Option<Vec<PsiSums>>, String> {
        let slices = &cache.slices;
        let axes = |indices: &mut dyn Iterator<Item = usize>| {
            indices
                .map(|psi_index| self.psi_axis(derivative_blocks, psi_index))
                .collect::<Result<Option<Vec<_>>, String>>()
        };
        let (Some(outputs), Some(leg_axes)) =
            (axes(&mut outputs.clone())?, axes(&mut legs.iter().map(|leg| leg.0))?)
        else {
            return Ok(None);
        };
        let second_designs = outputs
            .iter()
            .map(|output| {
                let mut maps = Vec::new();
                for (axis, &(_, weight)) in leg_axes.iter().zip(legs) {
                    if let Some(map) = self.psi_second_design(derivative_blocks, output, axis)? {
                        maps.push((map, weight));
                    }
                }
                Ok(maps)
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.prewarm_flex_cell_bundle(block_states, cache, 21)?;
        let weighted_rows = cache.outer_weighted_rows_cached(options, self.y.len());
        let r = cache.primary.total;
        fold_rows(
            weighted_rows.len(),
            1,
            || outputs.iter().map(|_| PsiSums::zeros(slices)).collect::<Vec<_>>(),
            |positions, sums| {
                let rows = &weighted_rows[positions];
                let surfaces = self.surface_rows(&row_indices(rows))?;
                let designs = outputs
                    .iter()
                    .zip(&second_designs)
                    .map(|(output, second)| {
                        let width = output.psi_map.ncols();
                        Ok((
                            psi_design_rows([(&output.psi_map, 1.0)], rows, width)?,
                            psi_design_rows(second.iter().map(|(map, weight)| (map, *weight)), rows, width)?,
                        ))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let leg_designs = [0, 1]
                    .into_iter()
                    .filter(|&block| leg_axes.iter().any(|axis| axis.block_idx == block))
                    .map(|block| {
                        let maps = leg_axes
                            .iter()
                            .zip(legs)
                            .filter(|(axis, _)| axis.block_idx == block)
                            .map(|(axis, leg)| (&axis.psi_map, leg.1));
                        Ok((block, psi_design_rows(maps, rows, slices.surface(block).len())?))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let mut scratch = BernoulliMarginalSlopeFlexRowScratch::new(r);
                let mut row_terms = Vec::with_capacity(rows.len());
                for (local, &WeightedOuterRow { index: row, .. }) in rows.iter().enumerate() {
                    let state = self.row_order_two(row, block_states, cache, true, &mut scratch)?;
                    let thirds = self.surface_thirds(row, block_states, cache)?;
                    let fourths = self.surface_fourths(row, block_states, cache)?;
                    let mut leg_step = [0.0; 2];
                    for (block, design) in &leg_designs {
                        leg_step[*block] = design.row(local).dot(&block_states[*block].beta);
                    }
                    let along_leg = |by_block: [ArrayView2<'_, f64>; 2]| {
                        leg_step[0] * &by_block[0] + leg_step[1] * &by_block[1]
                    };
                    row_terms.push(PsiPairRow {
                        gradient: state.gradient.slice(s![..2]).to_owned(),
                        curvature: state.hessian.slice(s![..2, ..]).to_owned(),
                        curvature_leg: [0, 1].map(|block| {
                            leg_step[0] * state.hessian[[block, 0]]
                                + leg_step[1] * state.hessian[[block, 1]]
                        }),
                        thirds,
                        third_leg: along_leg(thirds),
                        fourth_legs: [0, 1].map(|block| along_leg([fourths[block], fourths[block + 1]])),
                    });
                }
                for ((output, (own, second)), sums) in outputs.iter().zip(&designs).zip(sums.iter_mut())
                {
                    let block = output.block_idx;
                    let beta = &block_states[block].beta;
                    let mut matrices = RowMatrices::new(rows.len(), &cache.primary);
                    let zeros = || Array2::<f64>::zeros((rows.len(), r));
                    let (mut own_crossed, mut second_crossed) = (zeros(), zeros());
                    let mut leg_crossed = [zeros(), zeros()];
                    let mut leg_pairs = Array2::<f64>::zeros((rows.len(), 2));
                    for (local, (&WeightedOuterRow { index: row, weight, .. }, terms)) in
                        rows.iter().zip(&row_terms).enumerate()
                    {
                        let (own, second) = (own.row(local), second.row(local));
                        let step = weight * own.dot(beta);
                        let second_step = weight * second.dot(beta);
                        let curvature = terms.curvature.row(block);
                        let curvature_leg = terms.curvature_leg[block];
                        let third = &terms.thirds[block];

                        sums.objective += step * curvature_leg + second_step * terms.gradient[block];
                        let mut score = sums.score.slice_mut(s![slices.surface(block)]);
                        score.scaled_add(weight * terms.gradient[block], &second);
                        score.scaled_add(weight * curvature_leg, &own);
                        for (leg_block, design) in &leg_designs {
                            sums.score
                                .slice_mut(s![slices.surface(*leg_block)])
                                .scaled_add(step * curvature[*leg_block], &design.row(local));
                            leg_crossed[*leg_block]
                                .row_mut(local)
                                .scaled_add(step, &third.row(*leg_block));
                            leg_pairs[[local, *leg_block]] = weight * curvature[*leg_block];
                        }
                        let along_leg = terms.third_leg.row(block);
                        self.pullback_primary_vector_add_into(
                            row,
                            slices,
                            (second_step * &curvature + step * &along_leg).view(),
                            &mut sums.score.view_mut(),
                        )?;
                        second_crossed.row_mut(local).scaled_add(weight, &curvature);
                        own_crossed.row_mut(local).scaled_add(weight, &along_leg);
                        matrices.add(local, step, terms.fourth_legs[block].view());
                        matrices.add(local, second_step, third.view());
                    }
                    let hessian = &mut sums.hessian;
                    hessian.add_row_matrices(&surfaces, &matrices);
                    hessian.add_moved_rows(&surfaces, block, own.view(), &own_crossed);
                    hessian.add_moved_rows(&surfaces, block, second.view(), &second_crossed);
                    for (leg_block, leg) in &leg_designs {
                        hessian.add_moved_rows(&surfaces, *leg_block, leg.view(), &leg_crossed[*leg_block]);
                        hessian.add_moved_pairs(
                            (block, own.view()),
                            (*leg_block, leg.view()),
                            leg_pairs.column(*leg_block),
                        );
                    }
                }
                Ok(())
            },
            PsiSums::add_all,
        )
        .map(Some)
    }

    /// The second derivatives along the pair `(ψ_i, ψ_j)`, over the rows of
    /// [`Self::exact_newton_joint_psi_terms_from_cache`].
    pub(crate) fn exact_newton_joint_psisecond_order_terms_from_cache(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        psi_i: usize,
        psi_j: usize,
        cache: &BernoulliMarginalSlopeExactEvalCache,
        options: &BlockwiseFitOptions,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        let sums = self.psi_second_order_sums(
            block_states,
            derivative_blocks,
            psi_i..psi_i + 1,
            &[(psi_j, 1.0)],
            cache,
            options,
        )?;
        Ok(sums
            .and_then(|mut sums| sums.pop())
            .map(|sums| sums.into_second_order(&cache.slices)))
    }

    /// The second derivatives along `ψ_i` and `Σ_j alpha_psi[j]·ψ_j` for every `i`
    /// (#740), or `None` when some ψ moves no design.
    pub(crate) fn exact_newton_joint_psisecond_order_terms_contracted_from_cache(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        alpha_psi: &[f64],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        options: &BlockwiseFitOptions,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderContracted>, String> {
        let psi_dim = derivative_blocks.iter().map(Vec::len).sum::<usize>();
        if alpha_psi.len() != psi_dim {
            return Err(format!(
                "bernoulli marginal-slope contracted second-order: alpha_psi length {} != psi_dim {psi_dim}",
                alpha_psi.len()
            ));
        }
        let legs = alpha_psi
            .iter()
            .copied()
            .enumerate()
            .filter(|leg| leg.1 != 0.0)
            .collect::<Vec<_>>();
        let Some(sums) = self.psi_second_order_sums(
            block_states,
            derivative_blocks,
            0..psi_dim,
            &legs,
            cache,
            options,
        )?
        else {
            return Ok(None);
        };
        let mut score = Array2::<f64>::zeros((psi_dim, cache.slices.total));
        for (mut row, sums) in score.rows_mut().into_iter().zip(&sums) {
            row.assign(&sums.score);
        }
        Ok(Some(gam_problem::ExactNewtonJointPsiSecondOrderContracted {
            objective: sums.iter().map(|sums| sums.objective).collect(),
            score,
            hessian: sums
                .into_iter()
                .map(|sums| {
                    gam_problem::DriftDerivResult::Operator(Arc::new(
                        sums.hessian.into_operator(&cache.slices),
                    ))
                })
                .collect(),
        }))
    }

    /// The derivative of the joint Hessian's ψ derivative along `d_beta_flat`, over the
    /// rows of [`Self::exact_newton_joint_psi_terms_from_cache`].
    pub(super) fn joint_psi_hessian_derivative(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
        cache: &BernoulliMarginalSlopeExactEvalCache,
        options: &BlockwiseFitOptions,
    ) -> Result<Option<BernoulliBlockHessianAccumulator>, String> {
        let slices = &cache.slices;
        let Some(axis) = self.psi_axis(derivative_blocks, psi_index)? else {
            return Ok(None);
        };
        let block = axis.block_idx;
        self.prewarm_flex_cell_bundle(block_states, cache, 21)?;
        let weighted_rows = cache.outer_weighted_rows_cached(options, self.y.len());
        fold_rows(
            weighted_rows.len(),
            1,
            || BernoulliBlockHessianAccumulator::new(slices),
            |positions, derivative| {
                let rows = &weighted_rows[positions];
                let design =
                    psi_design_rows([(&axis.psi_map, 1.0)], rows, slices.surface(block).len())?;
                let mut matrices = RowMatrices::new(rows.len(), &cache.primary);
                let mut crossed = Array2::<f64>::zeros((rows.len(), cache.primary.total));
                for (local, &WeightedOuterRow { index: row, weight, .. }) in rows.iter().enumerate() {
                    let direction = self.row_primary_direction_from_flat(
                        row,
                        slices,
                        &cache.primary,
                        d_beta_flat,
                    )?;
                    let mut unit = Array1::<f64>::zeros(cache.primary.total);
                    unit[block] = 1.0;
                    let third = self
                        .row_thirds(row, block_states, cache, std::slice::from_ref(&direction))?
                        .remove(0);
                    let fourth =
                        self.row_fourths(row, block_states, cache, &[(&direction, &unit)])?.remove(0);
                    let psi_row = design.row(local);
                    let step = weight * psi_row.dot(&block_states[block].beta);
                    let step_derivative =
                        weight * psi_row.dot(&d_beta_flat.slice(s![slices.surface(block)]));
                    crossed.row_mut(local).scaled_add(weight, &third.row(block));
                    matrices.add(local, step, fourth.view());
                    matrices.add(
                        local,
                        step_derivative,
                        self.surface_thirds(row, block_states, cache)?[block],
                    );
                }
                let surfaces = self.surface_rows(&row_indices(rows))?;
                derivative.add_row_matrices(&surfaces, &matrices);
                derivative.add_moved_rows(&surfaces, block, design.view(), &crossed);
                Ok(())
            },
            |left, right| left.add(&right),
        )
        .map(Some)
    }

    /// A first or second derivative along the log frailty scale, which moves the rigid
    /// row likelihood itself, or `None` without a frailty.
    fn log_frailty_sums(
        &self,
        block_states: &[ParameterBlockState],
        options: &BlockwiseFitOptions,
        second: bool,
    ) -> Result<Option<PsiSums>, String> {
        if !self.has_log_frailty_axis(block_states)? {
            return Ok(None);
        }
        let slices = block_slices(self);
        let weighted_rows = outer_weighted_rows(options, self.y.len());
        fold_rows(
            weighted_rows.len(),
            1,
            || PsiSums::zeros(&slices),
            |positions, sums| {
                let rows = &weighted_rows[positions];
                let mut matrices = RowMatrices::new(rows.len(), &primary_slices(&slices));
                for (local, &WeightedOuterRow { index: row, weight, .. }) in rows.iter().enumerate() {
                    let (objective, gradient, hessian) =
                        self.row_sigma_primary_terms(row, block_states, second)?;
                    sums.objective += weight * objective;
                    self.pullback_primary_vector_add_into(
                        row,
                        &slices,
                        (weight * gradient).view(),
                        &mut sums.score.view_mut(),
                    )?;
                    matrices.add(local, weight, hessian.view());
                }
                sums.hessian
                    .add_row_matrices(&self.surface_rows(&row_indices(rows))?, &matrices);
                Ok(())
            },
            |left, right| left.add(&right),
        )
        .map(Some)
    }

    fn has_log_frailty_axis(&self, block_states: &[ParameterBlockState]) -> Result<bool, String> {
        if self.effective_flex_active(block_states)? {
            return Err("bernoulli marginal-slope log-sigma hyperderivatives are implemented for the rigid probit marginal-slope kernel; flexible score/link kernels require the analytic denested cell-tensor sigma path"
                .to_string());
        }
        Ok(self.gaussian_frailty_sd.is_some())
    }

    /// The objective, score and Hessian operator of the log frailty scale's derivative,
    /// over the rows of [`Self::exact_newton_joint_psi_terms_from_cache`].
    pub(crate) fn sigma_exact_joint_psi_terms(
        &self,
        block_states: &[ParameterBlockState],
        options: &BlockwiseFitOptions,
    ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        Ok(self
            .log_frailty_sums(block_states, options, false)?
            .map(|sums| sums.into_first_order(&block_slices(self))))
    }

    /// The second-order counterpart of [`Self::sigma_exact_joint_psi_terms`].
    pub(crate) fn sigma_exact_joint_psisecond_order_terms(
        &self,
        block_states: &[ParameterBlockState],
        options: &BlockwiseFitOptions,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        Ok(self
            .log_frailty_sums(block_states, options, true)?
            .map(|sums| sums.into_second_order(&block_slices(self))))
    }

    /// The log frailty scale's derivative of the Hessian along a direction, on the rows
    /// [`Self::sigma_exact_joint_psi_terms`] reads.
    pub(crate) fn sigma_exact_joint_psihessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
        options: &BlockwiseFitOptions,
    ) -> Result<Option<Array2<f64>>, String> {
        if !self.has_log_frailty_axis(block_states)? {
            return Ok(None);
        }
        let slices = block_slices(self);
        let primary = primary_slices(&slices);
        let weighted_rows = outer_weighted_rows(options, self.y.len());
        let derivatives = self.pull_back_row_matrices(&weighted_rows, 1, &slices, |row| {
            let direction =
                self.row_primary_direction_from_flat(row, &slices, &primary, d_beta_flat)?;
            let direction = [direction[0], direction[1]];
            Ok(vec![self.row_sigma_primary_directional_hessian(row, block_states, &direction)?])
        })?;
        Ok(derivatives.first().map(|derivative| derivative.to_dense(&slices)))
    }

    /// [`Self::rigid_psi_hessian_all_beta_axes`] for every ψ axis at once, contracted on
    /// the two information slots. For ψ axis `i`, with `T_i[a]` the matrix that pass
    /// returns, `⟨T_i[a], K_b⟩` in the entry `[a, b]` and `⟨T_i[a], W_i⟩` in the entry `a`,
    /// for symmetric `K_b` and `W_i`.
    ///
    /// A ψ that moves the surface `β` adds, from a row of weight `w` with the step
    /// `u = ∂x·β`, for a symmetric `M`,
    ///
    /// ```text
    /// w·x_a·(u·Σ T4[pa, β, c, d]·s[c, d] + 2·Σ_q T3[pa, β, q]·r[q]) + w·∂x_a·Σ T3[β, c, d]·s[c, d]
    /// ```
    ///
    /// where `pa` is the primary of `a`, `s[c, d] = x_cᵀ·M·x_d` and `r[q] = ∂xᵀ·M·x_q` over
    /// the row's parts `x_0` and `x_1` in the two surfaces. Every ψ shares the products
    /// `K_b·x_q`, so a block of rows costs two matrix products for each `K_b` (gam#979).
    pub(super) fn rigid_psi_hessian_all_beta_axes_contractions(
        &self,
        states: &[ParameterBlockState],
        axes: &[PsiAxisSpec],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        options: &BlockwiseFitOptions,
        kernels: &[Array2<f64>],
        mixed_weights: &[Array2<f64>],
    ) -> Result<Vec<(Array2<f64>, Array1<f64>)>, String> {
        let slices = &cache.slices;
        let p = slices.total;
        if (kernels.len(), mixed_weights.len()) != (p, axes.len())
            || kernels.iter().chain(mixed_weights).any(|matrix| matrix.dim() != (p, p))
        {
            return Err(format!(
                "rigid psi axis contractions need {p} kernels and {} mixed weights of shape ({p}, {p}), got {} and {}",
                axes.len(),
                kernels.len(),
                mixed_weights.len()
            ));
        }
        let row_dots = |left: ArrayView2<'_, f64>, right: ArrayView2<'_, f64>| {
            (&left * &right).sum_axis(ndarray::Axis(1))
        };
        let weighted_rows = cache.outer_weighted_rows_cached(options, self.y.len());
        fold_rows(
            weighted_rows.len(),
            1,
            || vec![(Array2::<f64>::zeros((p, p)), Array1::<f64>::zeros(p)); axes.len()],
            |positions, sums| {
                let rows = &weighted_rows[positions];
                let surfaces = self.surface_rows(&row_indices(rows))?;
                let moved = axes
                    .iter()
                    .map(|axis| {
                        let design =
                            psi_design_rows([(&axis.psi_map, 1.0)], rows, axis.psi_map.ncols())?;
                        let steps = design.dot(&states[axis.block_idx].beta);
                        Ok((axis.block_idx, design, steps))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let tensors = rows
                    .iter()
                    .map(|row| {
                        let thirds = self.surface_thirds(row.index, states, cache)?;
                        Ok((thirds, self.surface_fourths(row.index, states, cache)?))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                // `M·x_q` for both `q`, with `s[0, 0]`, `s[0, 1]` and `s[1, 1]`.
                let project = |matrix: &Array2<f64>| {
                    let products = [0, 1].map(|q| {
                        fast_ab(&surfaces[q], &matrix.slice(s![slices.surface(q), ..]))
                    });
                    let quadratics = [(0, 0), (1, 0), (1, 1)].map(|(q, other)| {
                        let product = products[q].slice(s![.., slices.surface(other)]);
                        row_dots(product, surfaces[other].view())
                    });
                    (products, quadratics)
                };
                // What multiplies `x_0`, `x_1` and `∂x` in every row.
                let trace = |(block, design, steps): &(usize, Array2<f64>, Array1<f64>),
                             (products, quadratics): &([Array2<f64>; 2], [Array1<f64>; 3])| {
                    let block = *block;
                    let crossed = products.each_ref().map(|product| {
                        row_dots(product.slice(s![.., slices.surface(block)]), design.view())
                    });
                    let mut loads: [Array1<f64>; 3] =
                        std::array::from_fn(|_| Array1::zeros(rows.len()));
                    for (local, (row, (thirds, fourths))) in rows.iter().zip(&tensors).enumerate() {
                        let quadratic = |entry: &dyn Fn(usize, usize) -> f64| {
                            entry(0, 0) * quadratics[0][local]
                                + 2.0 * entry(0, 1) * quadratics[1][local]
                                + entry(1, 1) * quadratics[2][local]
                        };
                        for primary in 0..2 {
                            let along_step = quadratic(&|c, d| fourths[primary + c][[d, block]]);
                            let along_design = thirds[primary][[block, 0]] * crossed[0][local]
                                + thirds[primary][[block, 1]] * crossed[1][local];
                            loads[primary][local] =
                                row.weight * (steps[local] * along_step + 2.0 * along_design);
                        }
                        loads[2][local] = row.weight * quadratic(&|c, d| thirds[block][[c, d]]);
                    }
                    loads
                };
                let mut kernel_loads =
                    vec![[(); 3].map(|()| Array2::<f64>::zeros((rows.len(), p))); axes.len()];
                for (b, kernel) in kernels.iter().enumerate() {
                    let projected = project(kernel);
                    for (moved, loads) in moved.iter().zip(&mut kernel_loads) {
                        for (loads, load) in loads.iter_mut().zip(trace(moved, &projected)) {
                            loads.column_mut(b).assign(&load);
                        }
                    }
                }
                for (((sum, moved), loads), weight) in
                    sums.iter_mut().zip(&moved).zip(&kernel_loads).zip(mixed_weights)
                {
                    let mixed_loads = trace(moved, &project(weight));
                    let designs = [
                        (0, surfaces[0].view()),
                        (1, surfaces[1].view()),
                        (moved.0, moved.1.view()),
                    ];
                    for ((block, design), (load, mixed)) in
                        designs.into_iter().zip(loads.iter().zip(&mixed_loads))
                    {
                        let range = slices.surface(block);
                        let mut kernel_sum = sum.0.slice_mut(s![range.clone(), ..]);
                        kernel_sum += &fast_atb(&design, load);
                        let mut mixed_sum = sum.1.slice_mut(s![range]);
                        mixed_sum += &design.t().dot(mixed);
                    }
                }
                Ok(())
            },
            |left, right| {
                for (left, right) in left.iter_mut().zip(right) {
                    left.0 += &right.0;
                    left.1 += &right.1;
                }
            },
        )
    }
}
