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
fn psi_design_rows<'a>(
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

fn row_indices(rows: &[WeightedOuterRow]) -> Vec<usize> {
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
                    sums.hessian.add_row_matrices(&surfaces, matrices)?;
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
                    hessian.add_row_matrices(&surfaces, &matrices)?;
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
                derivative.add_row_matrices(&surfaces, &matrices)?;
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
                    .add_row_matrices(&self.surface_rows(&row_indices(rows))?, &matrices)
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

    /// All coefficient derivatives of the spatial information drift. For a
    /// rigid row, eta = X beta has two primary coordinates. Differentiating
    /// D_psi D_beta^3 ell gives a fourth-order primary tensor contraction and
    /// three terms where psi differentiates one of the design loadings.
    /// Sharing those row tensors avoids p separate design/materialization
    /// passes. Symmetry in the three coefficient indices saves repeated work.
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
        let p = cache.slices.total;
        let pm = cache.slices.marginal.len();
        let n = self.y.len();
        let mut weights = vec![0.0; n];
        for row in cache.outer_weighted_rows_cached(options, n).iter() {
            weights[row.index] += row.weight;
        }
        let psi_map = &axis.psi_map;
        let offset = if block == 0 { 0 } else { pm };
        let psi_beta = &states[block].beta;
        // A row adds w·(T4·u·x⊗x⊗x + T3·(xu⊗x⊗x + x⊗xu⊗x + x⊗x⊗xu)) to the ordered
        // triples a ≤ b ≤ c. The tensor entry depends only on which primary each
        // index loads, so for fixed (a, b) it is constant on at most two
        // contiguous c-ranges and the innermost update is the branch-free
        // `dst[c] += α·x[c] + β·xu[c]` (gam#979: the per-triple lookup kept the
        // old scalar loop serial and unvectorized at ~1.1 s per ψ axis for
        // n=4800, p=71). Every term carries x or xu at a and at b, so indices
        // where both vanish are skipped there. Rows fold in a fixed association
        // tree, independent of the worker count. Each partial packs only the
        // ordered triples, with (a, b) owning the contiguous run c ∈ b..p, so a
        // partial is ~p³/6 values however many of them the fold holds at once.
        let mut pair_start = vec![0usize; p * p];
        let mut packed_len = 0usize;
        for a in 0..p {
            for b in a..p {
                pair_start[a * p + b] = packed_len;
                packed_len += p - b;
            }
        }
        let upper = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            n,
            |range| -> Result<Vec<f64>, String> {
                let mut acc = vec![0.0; packed_len];
                let xpsi = psi_map
                    .row_chunk(range.clone())
                    .map_err(|e| e.to_string())?;
                let xm = self
                    .marginal_design
                    .try_row_chunk(range.clone())
                    .map_err(|e| e.to_string())?;
                let xg = self
                    .slope_design
                    .try_row_chunk(range.clone())
                    .map_err(|e| e.to_string())?;
                let mut x = vec![0.0; p];
                let mut xu = vec![0.0; p];
                let mut support = Vec::with_capacity(p);
                for row in range.clone() {
                    let weight = weights[row];
                    if weight == 0.0 {
                        continue;
                    }
                    let local_row = row - range.start;
                    for (a, slot) in x.iter_mut().enumerate() {
                        *slot = if a < pm {
                            xm[[local_row, a]]
                        } else {
                            xg[[local_row, a - pm]]
                        };
                    }
                    let psi_row = xpsi.row(local_row);
                    xu.fill(0.0);
                    for (a, &value) in psi_row.iter().enumerate() {
                        xu[offset + a] = value;
                    }
                    let u = psi_row.dot(psi_beta);
                    let t3 = self.surface_thirds(row, states, cache)?;
                    let t4 = self.surface_fourths(row, states, cache)?;
                    support.clear();
                    support.extend((0..p).filter(|&a| x[a] != 0.0 || xu[a] != 0.0));
                    for (i, &a) in support.iter().enumerate() {
                        let pa = usize::from(a >= pm);
                        for &b in &support[i..] {
                            let pb = usize::from(b >= pm);
                            let xab = x[a] * x[b];
                            let mixed = xu[a] * x[b] + x[a] * xu[b];
                            let start = pair_start[a * p + b];
                            let dst = &mut acc[start..start + (p - b)];
                            for pc in pb..2 {
                                let (lo, hi) = if pc == 0 { (b, pm) } else { (b.max(pm), p) };
                                let k3 = t3[pa][[pb, pc]];
                                let along_x =
                                    weight * (t4[pa + pb][[pc, block]] * u * xab + k3 * mixed);
                                let along_xu = weight * k3 * xab;
                                for ((d, &xc), &xuc) in dst[lo - b..hi - b]
                                    .iter_mut()
                                    .zip(&x[lo..hi])
                                    .zip(&xu[lo..hi])
                                {
                                    *d += along_x * xc + along_xu * xuc;
                                }
                            }
                        }
                    }
                }
                Ok(acc)
            },
            |mut left, right| -> Result<Vec<f64>, String> {
                for (sum, value) in left.iter_mut().zip(&right) {
                    *sum += value;
                }
                Ok(left)
            },
        )?
        .unwrap_or_else(|| vec![0.0; packed_len]);
        // Expand each ordered triple to its equal permutations once, after
        // summation, rather than on every row. Each buffer becomes an Array2 by
        // ownership transfer.
        let mut out = vec![vec![0.0; p * p]; p];
        for a in 0..p {
            for b in a..p {
                let start = pair_start[a * p + b];
                for c in b..p {
                    let value = upper[start + (c - b)];
                    out[a][b * p + c] = value;
                    out[a][c * p + b] = value;
                    out[b][a * p + c] = value;
                    out[b][c * p + a] = value;
                    out[c][a * p + b] = value;
                    out[c][b * p + a] = value;
                }
            }
        }
        out.into_iter()
            .map(|data| Array2::from_shape_vec((p, p), data).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }

    /// [`Self::rigid_psi_hessian_all_beta_axes`] for every ψ axis at once, contracted on
    /// the two information slots instead of materialized. For ψ axis `i`, with `T_i[a]`
    /// the matrix the sweep builds, `kernel_contractions[[a, b]] = ⟨T_i[a], K_b⟩` and
    /// `mixed_contractions[a] = ⟨T_i[a], W_i⟩` for symmetric `K_b` and `W_i`.
    ///
    /// A row adds `w·(T4·u·x⊗x⊗x + T3·(xu⊗x⊗x + x⊗xu⊗x + x⊗x⊗xu))`, and the tensor entry
    /// of an index triple reads its sorted primaries. Splitting `x` by primary,
    /// contracting the last two slots with a symmetric `M` gives
    /// `x_a·(u·Σ T4[pa,pc,pd;β]·s[pc,pd] + 2·Σ_q T3[pa,β,q]·r[q]) + xu_a·Σ T3[β,pc,pd]·s[pc,pd]`,
    /// with `s[pc,pd] = x_pcᵀ M x_pd`, `r[q] = xuᵀ M x_q`, and `β` the primary the ψ
    /// loading enters. The kernel products `K_b·x_q` are shared by every ψ axis, so a
    /// row costs `O(p³)` once and `O(p²)` per ψ axis, where the sweep pays `O(p³)` per
    /// ψ axis (gam#979).
    pub(super) fn rigid_psi_hessian_all_beta_axes_contractions(
        &self,
        states: &[ParameterBlockState],
        axes: &[PsiAxisSpec],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        options: &BlockwiseFitOptions,
        kernels: &[Array2<f64>],
        mixed_weights: &[Array2<f64>],
    ) -> Result<Vec<(Array2<f64>, Array1<f64>)>, String> {
        let p = cache.slices.total;
        let pm = cache.slices.marginal.len();
        let n = self.y.len();
        let k = axes.len();
        if kernels.len() != p || kernels.iter().any(|kernel| kernel.dim() != (p, p)) {
            return Err(format!(
                "rigid psi axis contractions need {p} kernels of shape ({p}, {p}), got {}",
                kernels.len()
            ));
        }
        if mixed_weights.len() != k || mixed_weights.iter().any(|weight| weight.dim() != (p, p)) {
            return Err(format!(
                "rigid psi axis contractions need {k} mixed weights of shape ({p}, {p}), got {}",
                mixed_weights.len()
            ));
        }
        let mut weights = vec![0.0; n];
        for row in cache.outer_weighted_rows_cached(options, n).iter() {
            weights[row.index] += row.weight;
        }
        let kernels: Vec<ndarray::CowArray<'_, f64, ndarray::Ix2>> =
            kernels.iter().map(|kernel| kernel.as_standard_layout()).collect();
        let mixed_weights: Vec<ndarray::CowArray<'_, f64, ndarray::Ix2>> = mixed_weights
            .iter()
            .map(|weight| weight.as_standard_layout())
            .collect();
        let dot = |left: &[f64], right: &[f64]| -> f64 {
            left.iter().zip(right).map(|(&l, &r)| l * r).sum()
        };
        let stride = p * p + p;
        let totals = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            n,
            |range| -> Result<Vec<f64>, String> {
                let mut acc = vec![0.0; k * stride];
                let xm = self
                    .marginal_design
                    .try_row_chunk(range.clone())
                    .map_err(|e| e.to_string())?;
                let xg = self
                    .slope_design
                    .try_row_chunk(range.clone())
                    .map_err(|e| e.to_string())?;
                let xpsi = axes
                    .iter()
                    .map(|axis| axis.psi_map.row_chunk(range.clone()).map_err(|e| e.to_string()))
                    .collect::<Result<Vec<_>, String>>()?;
                let mut x = vec![0.0; p];
                // `kernel_x[2·b·p + q·p + c] = (K_b·x_q)[c]`.
                let mut kernel_x = vec![0.0; 2 * p * p];
                // `quadratic[j·p + b]` holds `s[0,0]`, `s[0,1]`, `s[1,1]` against `K_b`.
                let mut quadratic = vec![0.0; 3 * p];
                let mut weight_x = vec![0.0; 2 * p];
                let mut along_x = vec![0.0; 2 * p];
                let mut along_xu = vec![0.0; p];
                for row in range.clone() {
                    let weight = weights[row];
                    if weight == 0.0 {
                        continue;
                    }
                    let local_row = row - range.start;
                    for (a, slot) in x.iter_mut().enumerate() {
                        *slot = if a < pm {
                            xm[[local_row, a]]
                        } else {
                            xg[[local_row, a - pm]]
                        };
                    }
                    let t3 = self.surface_thirds(row, states, cache)?;
                    let t4 = self.surface_fourths(row, states, cache)?;
                    let k3 = |i: usize, j: usize, l: usize| t3[i][[j, l]];
                    let k4 = |i: usize, j: usize, l: usize, psi_primary: usize| {
                        t4[i + j][[l, psi_primary]]
                    };
                    for (b, kernel) in kernels.iter().enumerate() {
                        let kernel = kernel.as_slice().expect("standard-layout kernel");
                        let (kx0, kx1) = kernel_x[2 * b * p..2 * (b + 1) * p].split_at_mut(p);
                        for c in 0..p {
                            let kernel_row = &kernel[c * p..(c + 1) * p];
                            kx0[c] = dot(&kernel_row[..pm], &x[..pm]);
                            kx1[c] = dot(&kernel_row[pm..], &x[pm..]);
                        }
                        quadratic[b] = dot(&x[..pm], &kx0[..pm]);
                        quadratic[p + b] = dot(&x[..pm], &kx1[..pm]);
                        quadratic[2 * p + b] = dot(&x[pm..], &kx1[pm..]);
                    }
                    for (i, axis) in axes.iter().enumerate() {
                        let psi_primary = axis.idx_primary;
                        let offset = if psi_primary == 0 { 0 } else { pm };
                        let psi_row = xpsi[i].row(local_row);
                        let u = psi_row.dot(&states[axis.block_idx].beta);
                        let psi_row = psi_row.as_standard_layout();
                        let loadings = psi_row.as_slice().expect("standard-layout psi row");
                        let width = loadings.len();
                        let base = i * stride;
                        let (kernel_acc, mixed_acc) = acc[base..base + stride].split_at_mut(p * p);
                        // `C[a, b] += w·(x_a·along_x[pa][b] + xu_a·along_xu[b])`.
                        for b in 0..p {
                            let start = 2 * b * p;
                            let r0 = dot(loadings, &kernel_x[start + offset..start + offset + width]);
                            let r1 = dot(
                                loadings,
                                &kernel_x[start + p + offset..start + p + offset + width],
                            );
                            let (s00, s01, s11) =
                                (quadratic[b], quadratic[p + b], quadratic[2 * p + b]);
                            for pa in 0..2 {
                                along_x[pa * p + b] = u
                                    * (k4(pa, 0, 0, psi_primary) * s00
                                        + 2.0 * k4(pa, 0, 1, psi_primary) * s01
                                        + k4(pa, 1, 1, psi_primary) * s11)
                                    + 2.0
                                        * (k3(pa, psi_primary, 0) * r0
                                            + k3(pa, psi_primary, 1) * r1);
                            }
                            along_xu[b] = k3(psi_primary, 0, 0) * s00
                                + 2.0 * k3(psi_primary, 0, 1) * s01
                                + k3(psi_primary, 1, 1) * s11;
                        }
                        for a in 0..p {
                            let scale = weight * x[a];
                            if scale == 0.0 {
                                continue;
                            }
                            let pa = usize::from(a >= pm);
                            for (dst, &value) in kernel_acc[a * p..(a + 1) * p]
                                .iter_mut()
                                .zip(&along_x[pa * p..(pa + 1) * p])
                            {
                                *dst += scale * value;
                            }
                        }
                        for (local, &loading) in loadings.iter().enumerate() {
                            let scale = weight * loading;
                            if scale == 0.0 {
                                continue;
                            }
                            let a = offset + local;
                            for (dst, &value) in
                                kernel_acc[a * p..(a + 1) * p].iter_mut().zip(&along_xu)
                            {
                                *dst += scale * value;
                            }
                        }
                        // The same contraction against `W_i`.
                        let weight_matrix = mixed_weights[i]
                            .as_slice()
                            .expect("standard-layout mixed weight");
                        for c in 0..p {
                            let weight_row = &weight_matrix[c * p..(c + 1) * p];
                            weight_x[c] = dot(&weight_row[..pm], &x[..pm]);
                            weight_x[p + c] = dot(&weight_row[pm..], &x[pm..]);
                        }
                        let s00 = dot(&x[..pm], &weight_x[..pm]);
                        let s01 = dot(&x[..pm], &weight_x[p..p + pm]);
                        let s11 = dot(&x[pm..], &weight_x[p + pm..]);
                        let r0 = dot(loadings, &weight_x[offset..offset + width]);
                        let r1 = dot(loadings, &weight_x[p + offset..p + offset + width]);
                        let mixed_x = |pa: usize| {
                            u * (k4(pa, 0, 0, psi_primary) * s00
                                + 2.0 * k4(pa, 0, 1, psi_primary) * s01
                                + k4(pa, 1, 1, psi_primary) * s11)
                                + 2.0 * (k3(pa, psi_primary, 0) * r0 + k3(pa, psi_primary, 1) * r1)
                        };
                        let mixed_along_x = [mixed_x(0), mixed_x(1)];
                        let mixed_along_xu = k3(psi_primary, 0, 0) * s00
                            + 2.0 * k3(psi_primary, 0, 1) * s01
                            + k3(psi_primary, 1, 1) * s11;
                        for (a, dst) in mixed_acc.iter_mut().enumerate() {
                            *dst += weight * x[a] * mixed_along_x[usize::from(a >= pm)];
                        }
                        for (local, &loading) in loadings.iter().enumerate() {
                            mixed_acc[offset + local] += weight * loading * mixed_along_xu;
                        }
                    }
                }
                Ok(acc)
            },
            |mut left, right| -> Result<Vec<f64>, String> {
                for (sum, value) in left.iter_mut().zip(&right) {
                    *sum += value;
                }
                Ok(left)
            },
        )?
        .unwrap_or_else(|| vec![0.0; k * stride]);
        (0..k)
            .map(|i| {
                let base = i * stride;
                let kernel_contractions =
                    Array2::from_shape_vec((p, p), totals[base..base + p * p].to_vec())
                        .map_err(|e| e.to_string())?;
                let mixed_contractions =
                    Array1::from_vec(totals[base + p * p..base + stride].to_vec());
                Ok((kernel_contractions, mixed_contractions))
            })
            .collect()
    }
}
