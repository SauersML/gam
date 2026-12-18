//! gam#2922: the Bernoulli marginal-slope Jeffreys information as the expected
//! Fisher information `I(β) = Σ_i w_i·∇p_i∇p_iᵀ/(p_i(1 − p_i))`, the object
//! `family_trait.rs` requires of a non-canonical Bernoulli likelihood.
//!
//! A binary row log-likelihood `ℓ = y·ln p + (1 − y)·ln(1 − p)` has
//! `∇ℓ = (y − p)/(p(1 − p))·∇p`, so for either outcome
//! `∇p∇pᵀ/(p(1 − p)) = κ(ℓ)·∇ℓ∇ℓᵀ` with `κ(ℓ) = 1/expm1(−ℓ)`: `p/(1 − p)` at
//! `y = 1` and `(1 − p)/p` at `y = 0`. The information and its derivatives are
//! therefore read off the row kernels the likelihood already evaluates.
//!
//! A row's primaries are linear in the coefficients, `x_i = J_i·β`, and its
//! information is `J_iᵀ·M_i·J_i` with `M_i = w_i·κ(ℓ_i)·∇ℓ_i∇ℓ_iᵀ` in the primaries. A
//! derivative along a set `S` of slots splits it between the three factors,
//!
//! ```text
//! ∂_S(J_iᵀ·M_i·J_i) = Σ_{P ⊔ Q ⊔ R = S} (∂_P J_i)ᵀ·(∂_Q M_i)·(∂_R J_i)
//! ```
//!
//! where only the slots that move a design move `J_i`. A coefficient axis `e_a` moves
//! the primaries by `J_i·e_a`, and by `(∂_P J_i)·e_a` together with the slots `P`.

use super::exact_eval_cache::*;
use super::family::*;
use super::hessian_paths::*;
use super::joint_rows::fold_rows;
use super::psi_rows::{PsiAxisSpec, moves_design};
use super::*;
use crate::custom_family::{
    CustomFamilyError, CustomFamilyHyperLayout, JeffreysInformationMotion,
};
use gam_custom_family::PsiDesignMap;

/// What one derivative of the expected information moves.
#[derive(Clone, Copy)]
pub(super) enum InformationSlot<'a> {
    /// The coefficients, along a direction.
    Coefficients(&'a Array1<f64>),
    /// The marginal or the slope design, at fixed coefficients.
    Design(&'a PsiAxisSpec),
    /// `log σ` of the Gaussian frailty, which a rigid row reads directly.
    LogFrailtyScale,
}

/// `κ(ℓ) = 1/expm1(−ℓ)` at a row's per-unit-weight log-likelihood.
///
/// `None` when `expm1(−ℓ)` is not positive or `κ` overflows. The row log-likelihood
/// is `ln Φ` at the signed margin, formed from the complementary tail
/// (`gam_math::probability::normal_logcdf_derivatives`), so `expm1(−ℓ)` rounds to
/// zero only once `Φ(−m)` has underflowed. The expected weight
/// `φ(m)²/(Φ(m)Φ(−m))` is then itself below the smallest normal double, and the
/// row carries no resolved information. On the misclassified side `expm1(−ℓ)`
/// overflows instead, `κ = 0`, and the zero weight is again what rounding says.
fn expected_information_odds(log_likelihood: f64) -> Option<f64> {
    let complement_odds = (-log_likelihood).exp_m1();
    let odds = complement_odds.recip();
    (complement_odds > 0.0 && odds.is_finite()).then_some(odds)
}

/// The subsets of the bit mask `set`, in increasing order.
fn subsets(set: usize) -> impl Iterator<Item = usize> {
    (0..=set).filter(move |subset| subset & !set == 0)
}

/// `target += coefficient·½(a·bᵀ + b·aᵀ)`.
fn add_symmetric_outer(
    target: &mut Array2<f64>,
    coefficient: f64,
    first: &Array1<f64>,
    second: &Array1<f64>,
) {
    let half = 0.5 * coefficient;
    for (row, (&first_row, &second_row)) in first.iter().zip(second.iter()).enumerate() {
        for (column, (&first_column, &second_column)) in
            first.iter().zip(second.iter()).enumerate()
        {
            target[[row, column]] += half * (first_row * second_column + second_row * first_column);
        }
    }
}

/// A derivative of a row's log-likelihood per unit weight, with its gradient and Hessian
/// in the primaries. The Hessian is empty in a pass that reads none.
struct RowDerivative {
    value: f64,
    gradient: Array1<f64>,
    hessian: Array2<f64>,
}

/// The design rows that the slots of the bit mask `slots` move together, for a block of
/// rows.
struct MovedDesign {
    slots: usize,
    block: usize,
    rows: Array2<f64>,
}

/// One row's expected information `M = w·κ(ℓ)·ggᵀ` in the primaries.
///
/// On the well-classified tail `κ ≈ 1/Φ(−m)` approaches the largest double while every
/// derivative of `ℓ = ln Φ(m)` carries a factor `φ(m)`. Each term below is a power of `κ`
/// times at least as many such factors, so `κ` multiplies exactly one of them before
/// anything else: `κ·v` is `O(poly(m))`, where `2κ` or `κ²` overflows first and turns the
/// row into `∞·0` (#3164).
struct InformationRow {
    weight: f64,
    odds: f64,
    /// The log-likelihood's derivative along each set of slots, at the set's bit mask.
    along: Vec<RowDerivative>,
}

impl InformationRow {
    /// `∂_T M` along the slots `set` and, with an `axis`, that primary.
    fn derivative(&self, set: usize, axis: Option<usize>) -> Array2<f64> {
        let mut moved = subsets(set)
            .map(|part| (self.along[part].value, self.along[part].gradient.clone()))
            .collect::<Vec<_>>();
        if let Some(axis) = axis {
            moved.extend(subsets(set).map(|part| {
                let along = &self.along[part];
                (along.gradient[axis], along.hessian.column(axis).to_owned())
            }));
        }
        self.product_derivative(&moved)
    }

    /// `Σ_{A ⊔ B ⊔ C = T} w·∂_Aκ·(∂_B g)(∂_C g)ᵀ` from `(∂_Sℓ, ∂_S g)` at the bit mask of
    /// every `S ⊆ T`.
    fn product_derivative(&self, moved: &[(f64, Array1<f64>)]) -> Array2<f64> {
        let all = moved.len() - 1;
        let lifted = moved
            .iter()
            .map(|(_, gradient)| self.odds * gradient)
            .collect::<Vec<_>>();
        let mut sum = Array2::zeros((moved[0].1.len(), moved[0].1.len()));
        for set in subsets(all) {
            let scale = self.weight * self.odds_derivative(moved, set, [1.0, 0.0, 0.0, 0.0]);
            for left in subsets(all ^ set) {
                let right = all ^ set ^ left;
                if left <= right {
                    let orders = if left == right { 1.0 } else { 2.0 };
                    add_symmetric_outer(&mut sum, orders * scale, &moved[left].1, &lifted[right]);
                }
            }
        }
        sum
    }

    /// `∂_Aκ/κ` for the bit mask `set` of `A`: the sum over the partitions of `A` of
    /// `κ^{(n)}(ℓ)·Π ∂_Pℓ`, one factor for each of the `n` parts `P`. `powers[m]` holds the
    /// terms in `κ^{m+1}` of the parts taken so far.
    fn odds_derivative(&self, moved: &[(f64, Array1<f64>)], set: usize, powers: [f64; 4]) -> f64 {
        if set == 0 {
            return powers.iter().sum();
        }
        let first = set & set.wrapping_neg();
        subsets(set ^ first)
            .map(|joined| {
                let value = moved[first | joined].0;
                // `κ' = κ + κ²`, so `(κ^{m+1})' = (m + 1)·(κ^{m+1} + κ^{m+2})`.
                let mut next = [0.0; 4];
                for (power, &term) in powers.iter().enumerate().take(3) {
                    let term = (power + 1) as f64 * term;
                    next[power] += term * value;
                    next[power + 1] += term * (self.odds * value);
                }
                self.odds_derivative(moved, set ^ first ^ joined, next)
            })
            .sum()
    }

    /// `∇ tr(W·M) = κ'·c·g + 2κ·h W g` in the primaries for a symmetric `W`, with `c = gᵀW g`.
    fn trace_slope(&self, trace_weight: &Array2<f64>) -> Array1<f64> {
        let RowDerivative { gradient, hessian, .. } = &self.along[0];
        let scaled = self.odds * gradient;
        let weighted = trace_weight.dot(&scaled);
        let scaled_contraction = gradient.dot(&weighted);
        self.weight * (scaled_contraction * (gradient + &scaled) + 2.0 * hessian.dot(&weighted))
    }

    /// `∇² tr(W·M)` in the primaries for a symmetric `W`, with `third = T3[W·κg, ·, ·]` per
    /// unit weight:
    ///
    /// ```text
    /// κ''·c·ggᵀ + κ'·c·h + 2κ'·2sym(h W g gᵀ) + 2κ·T3[W g] + 2κ·h W h,  c = gᵀW g
    /// ```
    fn trace_hessian(&self, trace_weight: &Array2<f64>, third: &Array2<f64>) -> Array2<f64> {
        let RowDerivative { gradient, hessian, .. } = &self.along[0];
        let scaled = self.odds * gradient;
        let weighted_gradient = trace_weight.dot(gradient);
        let contraction = gradient.dot(&weighted_gradient);
        let scaled_contraction = scaled.dot(&weighted_gradient);
        let moved = hessian.dot(&weighted_gradient);
        let scaled_moved = hessian.dot(&trace_weight.dot(&scaled));
        let mut out = 2.0 * &(self.odds * hessian).dot(trace_weight).dot(hessian);
        add_symmetric_outer(&mut out, contraction, &scaled, gradient);
        add_symmetric_outer(
            &mut out,
            3.0 * contraction + 2.0 * scaled_contraction,
            &scaled,
            &scaled,
        );
        out.scaled_add((1.0 + self.odds) * scaled_contraction, hessian);
        add_symmetric_outer(&mut out, 4.0, &(moved + scaled_moved), &scaled);
        out.scaled_add(2.0, third);
        self.weight * out
    }

    /// The row's part in a derivative along the slots `set` and the primary `axis`.
    fn terms(&self, moves: &[MovedDesign], set: usize, axis: Option<usize>) -> RowTerms {
        RowTerms {
            matrix: self.derivative(set, axis),
            crossed: moves
                .iter()
                .map(|design| {
                    (design.slots & !set == 0).then(|| {
                        self.derivative(set ^ design.slots, axis)
                            .row(design.block)
                            .to_owned()
                    })
                })
                .collect(),
            pair: match moves {
                [first, second, ..] if first.slots | second.slots == set => {
                    self.derivative(0, axis)[[first.block, second.block]]
                }
                _ => 0.0,
            },
        }
    }
}

/// One row's part in a derivative of the information: `∂M` between two rows of `J`, the
/// primary vector each moved design row crosses with `J`, and the weight between the rows
/// of two moved designs.
struct RowTerms {
    matrix: Array2<f64>,
    crossed: Vec<Option<Array1<f64>>>,
    pair: f64,
}

/// [`RowTerms`] of a block of rows.
struct BlockTerms {
    matrices: RowMatrices,
    crossed: Vec<Array2<f64>>,
    pairs: Array1<f64>,
}

impl BlockTerms {
    fn new(rows: usize, primary: &PrimarySlices, moves: usize) -> Self {
        Self {
            matrices: RowMatrices::new(rows, primary),
            crossed: vec![Array2::zeros((rows, primary.total)); moves],
            pairs: Array1::zeros(rows),
        }
    }

    fn add(&mut self, local: usize, scale: f64, row: &RowTerms) {
        self.matrices.add(local, scale, row.matrix.view());
        for (crossed, vector) in self.crossed.iter_mut().zip(&row.crossed) {
            if let Some(vector) = vector {
                crossed.row_mut(local).scaled_add(scale, vector);
            }
        }
        self.pairs[local] += scale * row.pair;
    }
}

impl BernoulliMarginalSlopeFamily {
    /// Refuses specs whose coefficients are not the ones of the family's own blocks, which
    /// index the expected information.
    pub(super) fn expected_information_specs_match(
        &self,
        specs: &[ParameterBlockSpec],
    ) -> Result<(), String> {
        let declared = specs.iter().map(|spec| spec.design.ncols()).sum::<usize>();
        let total = block_slices(self).total;
        if declared != total {
            return Err(format!(
                "BMS expected information: the specs declare {declared} coefficients and the family's blocks {total}"
            ));
        }
        Ok(())
    }

    /// The derivative of the expected information along at most two `slots`; the information
    /// itself without any. `second_design` is the second derivative of the design that two
    /// design slots move.
    pub(super) fn expected_information(
        &self,
        block_states: &[ParameterBlockState],
        slots: &[InformationSlot<'_>],
        second_design: Option<&PsiDesignMap>,
    ) -> Result<Array2<f64>, String> {
        self.expected_information_sums(block_states, slots, second_design, false)
            .map(|mut sums| sums.remove(0))
    }

    /// [`Self::expected_information`] differentiated once more, along each coefficient.
    pub(super) fn expected_information_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        slots: &[InformationSlot<'_>],
        second_design: Option<&PsiDesignMap>,
    ) -> Result<Vec<Array2<f64>>, String> {
        self.expected_information_sums(block_states, slots, second_design, true)
    }

    fn expected_information_sums(
        &self,
        block_states: &[ParameterBlockState],
        slots: &[InformationSlot<'_>],
        second_design: Option<&PsiDesignMap>,
        all_axes: bool,
    ) -> Result<Vec<Array2<f64>>, String> {
        let cache = self.exact_eval_cache(block_states)?;
        let (slices, primary) = (&cache.slices, &cache.primary);
        let order = slots.len() + usize::from(all_axes);
        let mut maps = slots
            .iter()
            .enumerate()
            .filter_map(|(slot, kind)| match *kind {
                InformationSlot::Design(axis) => Some((1 << slot, axis.block_idx, &axis.psi_map)),
                _ => None,
            })
            .collect::<Vec<_>>();
        if let Some(map) = second_design {
            maps.push((3, maps[0].1, map));
        }
        let all = (1 << slots.len()) - 1;
        let outputs = if all_axes { slices.total } else { 1 };
        let sums = fold_rows(
            self.y.len(),
            1 << order,
            || {
                (0..outputs)
                    .map(|_| BernoulliBlockHessianAccumulator::new(slices))
                    .collect::<Vec<_>>()
            },
            |rows, sums| {
                let surfaces = self.surface_rows(rows.clone())?;
                let moves = maps
                    .iter()
                    .map(|&(slots, block, map)| {
                        let rows = map
                            .row_chunk(rows.clone())
                            .map_err(|error| format!("BMS expected information psi design: {error}"))?;
                        Ok(MovedDesign { slots, block, rows })
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let mut terms = (0..outputs)
                    .map(|_| BlockTerms::new(rows.len(), primary, moves.len()))
                    .collect::<Vec<_>>();
                let mut scratch = BernoulliMarginalSlopeFlexRowScratch::new(primary.total);
                for (local, row) in rows.enumerate() {
                    let Some(information) = self.information_row(
                        row,
                        local,
                        block_states,
                        &cache,
                        slots,
                        &moves,
                        all_axes,
                        &mut scratch,
                    )?
                    else {
                        continue;
                    };
                    if !all_axes {
                        terms[0].add(local, 1.0, &information.terms(&moves, all, None));
                        continue;
                    }
                    // Coefficient `a` moves a primary by its entry of `J`, and by its entry of
                    // a moved design row together with the slots that move that design.
                    let mut scatter = |start: usize, weights: ArrayView1<'_, f64>, row: RowTerms| {
                        for (terms, &weight) in terms[start..].iter_mut().zip(weights) {
                            if weight != 0.0 {
                                terms.add(local, weight, &row);
                            }
                        }
                    };
                    for (block, surface) in surfaces.iter().enumerate() {
                        let row = information.terms(&moves, all, Some(block));
                        scatter(slices.surface(block).start, surface.row(local), row);
                    }
                    for (deviation, coefficient) in slices.deviations().enumerate() {
                        let row = information.terms(&moves, all, Some(2 + deviation));
                        scatter(coefficient, ndarray::aview1(&[1.0]), row);
                    }
                    for design in &moves {
                        let row = information.terms(&moves, all ^ design.slots, Some(design.block));
                        scatter(slices.surface(design.block).start, design.rows.row(local), row);
                    }
                }
                for (sum, terms) in sums.iter_mut().zip(&terms) {
                    sum.add_row_matrices(&surfaces, &terms.matrices);
                    for (design, crossed) in moves.iter().zip(&terms.crossed) {
                        sum.add_moved_rows(&surfaces, design.block, design.rows.view(), crossed);
                    }
                    if let [first, second, ..] = moves.as_slice() {
                        sum.add_moved_pairs(
                            (first.block, first.rows.view()),
                            (second.block, second.rows.view()),
                            terms.pairs.view(),
                        );
                    }
                }
                Ok(())
            },
            |left, right| {
                for (left, right) in left.iter_mut().zip(&right) {
                    left.add(right);
                }
            },
        )?;
        Ok(sums.iter().map(|sum| sum.to_dense(slices)).collect())
    }

    /// Row `row`, the `local`-th of the block that `moves` covers, or `None` when it carries
    /// no resolved information: a zero weight, or an unresolved `κ`.
    fn information_row(
        &self,
        row: usize,
        local: usize,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        slots: &[InformationSlot<'_>],
        moves: &[MovedDesign],
        all_axes: bool,
        scratch: &mut BernoulliMarginalSlopeFlexRowScratch,
    ) -> Result<Option<InformationRow>, String> {
        let weight = self.weights[row];
        let state = self.row_order_two(row, block_states, cache, true, scratch)?;
        let odds = (weight > 0.0)
            .then(|| expected_information_odds(-state.neg_log_lik / weight))
            .flatten();
        let Some(odds) = odds else {
            return Ok(None);
        };
        // The row kernels differentiate the weighted negative log-likelihood.
        let per_unit = |matrix: Array2<f64>| matrix.mapv_into(|value| -value / weight);
        let derivative = |(value, gradient, hessian): (f64, Array1<f64>, Array2<f64>)| RowDerivative {
            value: -value / weight,
            gradient: gradient.mapv_into(|value| -value / weight),
            hessian: per_unit(hessian),
        };
        let base = derivative((
            state.neg_log_lik,
            state.gradient.to_owned(),
            state.hessian.to_owned(),
        ));
        let sets = 1 << slots.len();
        let mut motions = vec![None];
        for set in 1..sets {
            motions.push(self.primary_motion(row, local, block_states, cache, slots, moves, set)?);
        }
        let read = (1..sets)
            .filter(|&set| all_axes || (set == 2 && motions[1].is_some()))
            .filter_map(|set| motions[set].clone().map(|motion| (set, motion)))
            .collect::<Vec<_>>();
        let (read, directions): (Vec<_>, Vec<_>) = read.into_iter().unzip();
        let mut thirds = vec![Array2::zeros((0, 0)); sets];
        for (set, third) in read
            .into_iter()
            .zip(self.row_thirds(row, block_states, cache, &directions)?)
        {
            thirds[set] = per_unit(third);
        }
        // Along the frailty scale and a motion of the primaries.
        let along_scale = |scale: &RowDerivative, motion: &Array1<f64>| -> Result<_, String> {
            let direction = [motion[0], motion[1]];
            Ok(RowDerivative {
                value: scale.gradient.dot(motion),
                gradient: scale.hessian.dot(motion),
                hessian: per_unit(self.row_sigma_primary_directional_hessian(row, block_states, &direction)?),
            })
        };
        let mut along = vec![base];
        for set in 1..sets {
            let base = &along[0];
            let moved = match (set, &motions[1], motions.get(2).and_then(Option::as_ref)) {
                (1 | 2, _, _) => match &motions[set] {
                    Some(motion) => RowDerivative {
                        value: base.gradient.dot(motion),
                        gradient: base.hessian.dot(motion),
                        hessian: thirds[set].clone(),
                    },
                    None => derivative(self.row_sigma_primary_terms(row, block_states, false)?),
                },
                (_, Some(first), Some(second)) => RowDerivative {
                    value: first.dot(&base.hessian.dot(second)),
                    gradient: thirds[2].dot(first),
                    hessian: if all_axes {
                        let pairs = [(first, second)];
                        per_unit(self.row_fourths(row, block_states, cache, &pairs)?.remove(0))
                    } else {
                        Array2::zeros((0, 0))
                    },
                },
                (_, None, None) => derivative(self.row_sigma_primary_terms(row, block_states, true)?),
                (_, Some(motion), None) => along_scale(&along[2], motion)?,
                (_, None, Some(motion)) => along_scale(&along[1], motion)?,
            };
            along.push(moved);
        }
        // The primaries' own second derivative moves the row along itself.
        if let (Some(Some(motion)), [base, .., both]) = (motions.get(3), along.as_mut_slice()) {
            both.value += base.gradient.dot(motion);
            both.gradient += &base.hessian.dot(motion);
            both.hessian += &thirds[3];
        }
        Ok(Some(InformationRow { weight, odds, along }))
    }

    /// The primaries' derivative at fixed `J` along the set of slots of the bit mask `set`, or
    /// `None` when they have none: at the frailty scale, and at two slots that do not move one
    /// design together.
    fn primary_motion(
        &self,
        row: usize,
        local: usize,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        slots: &[InformationSlot<'_>],
        moves: &[MovedDesign],
        set: usize,
    ) -> Result<Option<Array1<f64>>, String> {
        let (slices, primary) = (&cache.slices, &cache.primary);
        let along = |design: &MovedDesign, coefficients: ArrayView1<'_, f64>| {
            let mut motion = Array1::zeros(primary.total);
            motion[design.block] = design.rows.row(local).dot(&coefficients);
            motion
        };
        if let Some(design) = moves.iter().find(|design| design.slots == set) {
            return Ok(Some(along(design, block_states[design.block].beta.view())));
        }
        if set == 3 {
            return Ok(moves.iter().find_map(|design| match slots[(set ^ design.slots) - 1] {
                InformationSlot::Coefficients(direction) => {
                    Some(along(design, direction.slice(s![slices.surface(design.block)])))
                }
                _ => None,
            }));
        }
        match slots[set - 1] {
            InformationSlot::Coefficients(direction) => self
                .row_primary_direction_from_flat(row, slices, primary, direction)
                .map(Some),
            _ => Ok(None),
        }
    }

    /// `∇²_β tr(W·I(β))` for a coefficient-space weight `W`: one contracted row third per
    /// row, along `J_i·W·J_iᵀ·κg`.
    pub(super) fn expected_information_trace_hessian(
        &self,
        block_states: &[ParameterBlockState],
        weight: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        let cache = self.exact_eval_cache(block_states)?;
        let (slices, r) = (&cache.slices, cache.primary.total);
        let symmetric = symmetric_trace_weight(weight, slices.total)?;
        let sums = self.pull_back_row_matrices(
            1,
            slices,
            |row| {
                let mut scratch = BernoulliMarginalSlopeFlexRowScratch::new(r);
                let Some(information) =
                    self.information_row(row, 0, block_states, &cache, &[], &[], false, &mut scratch)?
                else {
                    return Ok(vec![Array2::zeros((r, r))]);
                };
                let trace_weight = self.row_trace_weight(row, &cache, &symmetric)?;
                let direction = trace_weight.dot(&(information.odds * &information.along[0].gradient));
                let third = self
                    .row_thirds(row, block_states, &cache, &[direction])?
                    .remove(0)
                    .mapv_into(|value| -value / information.weight);
                Ok(vec![information.trace_hessian(&trace_weight, &third)])
            },
        )?;
        Ok(sums[0].to_dense(slices))
    }

    /// `∇_β tr(W·I(β))` for a coefficient-space weight `W`: one pass over the rows' gradients and
    /// Hessians.
    pub(super) fn expected_information_trace_slope(
        &self,
        block_states: &[ParameterBlockState],
        weight: &Array2<f64>,
    ) -> Result<Array1<f64>, String> {
        let cache = self.exact_eval_cache(block_states)?;
        let slices = &cache.slices;
        let symmetric = symmetric_trace_weight(weight, slices.total)?;
        fold_rows(
            self.y.len(),
            1,
            || Array1::zeros(slices.total),
            |rows, slope: &mut Array1<f64>| {
                let mut scratch = BernoulliMarginalSlopeFlexRowScratch::new(cache.primary.total);
                for row in rows {
                    let Some(information) = self.information_row(
                        row, 0, block_states, &cache, &[], &[], false, &mut scratch,
                    )?
                    else {
                        continue;
                    };
                    let along =
                        information.trace_slope(&self.row_trace_weight(row, &cache, &symmetric)?);
                    self.pullback_primary_vector_add_into(
                        row,
                        slices,
                        along.view(),
                        &mut slope.view_mut(),
                    )?;
                }
                Ok(())
            },
            |left, right| *left += &right,
        )
    }

    /// `J_i·W·J_iᵀ` for row `i` and a coefficient-space weight `W`.
    fn row_trace_weight(
        &self,
        row: usize,
        cache: &BernoulliMarginalSlopeExactEvalCache,
        weight: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        let (slices, primary) = (&cache.slices, &cache.primary);
        let (p, r) = (slices.total, primary.total);
        let mut projected = vec![0.0; r * p];
        self.row_factor_primary_projection(row, slices, primary, weight, &mut projected)?;
        let factor = Array2::from_shape_fn((p, r), |(coefficient, axis)| {
            projected[axis * p + coefficient]
        });
        let mut both = vec![0.0; r * r];
        self.row_factor_primary_projection(row, slices, primary, &factor, &mut both)?;
        Ok(Array2::from_shape_fn((r, r), |(a, b)| both[a * r + b]))
    }
}

/// The symmetric part of a weight between `p` coefficients.
fn symmetric_trace_weight(weight: &Array2<f64>, p: usize) -> Result<Array2<f64>, String> {
    if weight.dim() != (p, p) {
        return Err(format!(
            "BMS expected information contracted trace: weight shape {:?} != ({p}, {p})",
            weight.dim()
        ));
    }
    Ok(0.5 * (weight + &weight.t()))
}

/// The expected information's motion along the hyperparameters of a layout.
pub(super) struct ExpectedInformationMotion {
    family: BernoulliMarginalSlopeFamily,
    states: Vec<ParameterBlockState>,
    layout: CustomFamilyHyperLayout,
    /// What each hyperparameter moves: a design, or without one the log frailty scale.
    axes: Vec<Option<PsiAxisSpec>>,
}

impl ExpectedInformationMotion {
    /// Refused where a hyperparameter moves something this information has no derivative along.
    pub(super) fn new(
        family: &BernoulliMarginalSlopeFamily,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        layout: &CustomFamilyHyperLayout,
    ) -> Result<Self, CustomFamilyError> {
        let refuse = |reason: String| Err(CustomFamilyError::UnsupportedConfiguration { reason });
        family.expected_information_specs_match(specs)?;
        let mut axes = Vec::with_capacity(layout.len());
        for psi in 0..layout.len() {
            let axis = if moves_design(layout, psi) {
                family.psi_axis(layout.design_derivative_blocks(), psi)?
            } else {
                None
            };
            let frailty_scale =
                family.gaussian_frailty_sd.is_some() && layout.family_axis(psi) == Some(0);
            if axis.is_none() && !frailty_scale {
                return refuse(format!(
                    "hyper axis {psi} moves neither a marginal or slope design nor the Gaussian \
                     frailty scale of the binary marginal-slope family"
                ));
            }
            if frailty_scale && family.effective_flex_active(states)? {
                return refuse(format!(
                    "hyper axis {psi} is the log Gaussian frailty scale, and a flexible score-warp \
                     or link-deviation fit has no derivatives along it"
                ));
            }
            axes.push(axis);
        }
        Ok(Self {
            family: family.clone(),
            states: states.to_vec(),
            layout: layout.clone(),
            axes,
        })
    }

    fn slots(&self, psis: &[usize]) -> Vec<InformationSlot<'_>> {
        psis.iter()
            .map(|&psi| match &self.axes[psi] {
                Some(axis) => InformationSlot::Design(axis),
                None => InformationSlot::LogFrailtyScale,
            })
            .collect()
    }

    /// The second derivative of the design that two of `psis` move.
    fn second_design(&self, psis: &[usize]) -> Result<Option<PsiDesignMap>, String> {
        match psis {
            &[i, j] => match (&self.axes[i], &self.axes[j]) {
                (Some(first), Some(second)) => {
                    let blocks = self.layout.design_derivative_blocks();
                    self.family.psi_second_design(blocks, first, second)
                }
                _ => Ok(None),
            },
            _ => Ok(None),
        }
    }
}

impl JeffreysInformationMotion for ExpectedInformationMotion {
    fn information(&self, psis: &[usize]) -> Result<Array2<f64>, String> {
        let second_design = self.second_design(psis)?;
        self.family
            .expected_information(&self.states, &self.slots(psis), second_design.as_ref())
    }

    fn information_axes(
        &self,
        psis: &[usize],
        along: Option<&Array1<f64>>,
    ) -> Result<Vec<Array2<f64>>, String> {
        let second_design = self.second_design(psis)?;
        let mut slots = self.slots(psis);
        slots.extend(along.map(InformationSlot::Coefficients));
        self.family.expected_information_all_axes(&self.states, &slots, second_design.as_ref())
    }
}

#[cfg(test)]
mod tests;
