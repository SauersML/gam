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
use super::row_primary_hessian::unit_directions;
use super::*;
use crate::custom_family::{
    CustomFamilyHyperAxis, CustomFamilyHyperLayout, JeffreysInformationMotion,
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
        let cache = self.build_exact_eval_cache(block_states)?;
        let (slices, primary) = (&cache.slices, &cache.primary);
        cache.row_primary_hessians.reject_device_cpu_recompute("expected information")?;
        let order = slots.len() + usize::from(all_axes);
        match order {
            0 | 1 => {}
            2 => self.prewarm_flex_cell_bundle(block_states, &cache, 15)?,
            _ => self.prewarm_flex_cell_bundle(block_states, &cache, 21)?,
        }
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
                let surfaces = self.surface_rows(&rows.clone().collect::<Vec<_>>())?;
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
                    sum.add_row_matrices(&surfaces, &terms.matrices)?;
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
        let cache = self.build_exact_eval_cache(block_states)?;
        let (slices, primary) = (&cache.slices, &cache.primary);
        let (p, r) = (slices.total, primary.total);
        if weight.dim() != (p, p) {
            return Err(format!(
                "BMS expected information contracted trace: weight shape {:?} != ({p}, {p})",
                weight.dim()
            ));
        }
        let symmetric = 0.5 * (weight + &weight.t());
        self.prewarm_flex_cell_bundle(block_states, &cache, 15)?;
        let sums = self.pull_back_row_matrices(
            &cache.outer_weighted_rows_cached(&BlockwiseFitOptions::default(), self.y.len()),
            1,
            slices,
            |row| {
                let mut scratch = BernoulliMarginalSlopeFlexRowScratch::new(r);
                let Some(information) =
                    self.information_row(row, 0, block_states, &cache, &[], &[], false, &mut scratch)?
                else {
                    return Ok(vec![Array2::zeros((r, r))]);
                };
                let mut projected = vec![0.0; r * p];
                self.row_factor_primary_projection(row, slices, primary, &symmetric, &mut projected)?;
                let factor = Array2::from_shape_fn((p, r), |(coefficient, axis)| projected[axis * p + coefficient]);
                let mut trace_weight = vec![0.0; r * r];
                self.row_factor_primary_projection(row, slices, primary, &factor, &mut trace_weight)?;
                let trace_weight = Array2::from_shape_fn((r, r), |(a, b)| trace_weight[a * r + b]);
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

    /// A derivative of the expected information along the hyperparameters `psi_indices`, or
    /// the reason why the family publishes none. `derivative` gets one slot for each of them,
    /// and the second derivative of the design that two of them move.
    pub(super) fn expected_information_motion<T>(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_indices: &[usize],
        derivative: impl FnOnce(&[InformationSlot<'_>], Option<&PsiDesignMap>) -> Result<T, String>,
    ) -> Result<JeffreysInformationMotion<T>, String> {
        let declined = |reason: String| Ok(JeffreysInformationMotion::Unpublished { reason });
        if self.residual_active() {
            return declined(
                "a residual-repair fit prices its Jeffreys term from the observed joint Hessian"
                    .to_string(),
            );
        }
        self.expected_information_specs_match(specs)?;
        let blocks = hyper_layout.design_derivative_blocks();
        let mut axes = Vec::with_capacity(psi_indices.len());
        for &psi_index in psi_indices {
            let axis = if moves_design(hyper_layout, psi_index) {
                self.psi_axis(blocks, psi_index)?
            } else {
                None
            };
            let frailty_scale = self.gaussian_frailty_sd.is_some()
                && matches!(
                    hyper_layout.axis(psi_index),
                    Some(CustomFamilyHyperAxis::Family { family_axis: 0 })
                );
            if axis.is_none() && !frailty_scale {
                return declined(format!(
                    "hyper axis {psi_index} moves neither a marginal or slope design nor the \
                     Gaussian frailty scale of the binary marginal-slope family"
                ));
            }
            if frailty_scale && self.effective_flex_active(block_states)? {
                return declined(format!(
                    "hyper axis {psi_index} is the log Gaussian frailty scale, and a flexible \
                     score-warp or link-deviation fit has no derivatives along it"
                ));
            }
            axes.push(axis);
        }
        let second_design = match axes.as_slice() {
            [Some(first), Some(second)] => self.psi_second_design(blocks, first, second)?,
            _ => None,
        };
        let slots = axes
            .iter()
            .map(|axis| match axis {
                Some(axis) => InformationSlot::Design(axis),
                None => InformationSlot::LogFrailtyScale,
            })
            .collect::<Vec<_>>();
        derivative(&slots, second_design.as_ref()).map(JeffreysInformationMotion::Published)
    }
}

#[cfg(test)]
mod expected_information_2922_tests {
    use super::InformationSlot::{Coefficients, Design, LogFrailtyScale};
    use super::*;
    use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix};
    use std::sync::Arc;

    /// The odds route against the probability route at saturating margins, for both
    /// outcomes: `κ(ℓ)·(dℓ/dη)²` must equal `φ(η)²/(Φ(η)Φ(−η))`, compared in logs
    /// because the weight itself is far below one. `ln Φ` is non-positive on every
    /// branch. Past the underflow of `Φ(−η)` the row is unresolved, and on the
    /// misclassified side past the overflow of `expm1(−ℓ)` the weight is zero; in
    /// both the true weight is below the smallest normal double.
    #[test]
    fn expected_information_odds_route_matches_the_probability_route_2922() {
        let log_pdf = |margin: f64| -0.5 * margin * margin - 0.5 * std::f64::consts::TAU.ln();
        let log_cdf = |margin: f64| gam_math::probability::normal_logcdf_derivatives(margin)[0];
        for margin in [5.0_f64, 10.0, 20.0, 37.0] {
            let log_expected = 2.0 * log_pdf(margin) - log_cdf(margin) - log_cdf(-margin);
            for outcome_sign in [1.0_f64, -1.0] {
                let stack = gam_math::probability::normal_logcdf_derivatives(outcome_sign * margin);
                assert!(
                    stack[0] <= 0.0,
                    "ln Φ({}) = {:.6e} is positive on this branch",
                    outcome_sign * margin,
                    stack[0]
                );
                let slope = outcome_sign * stack[1];
                let odds = expected_information_odds(stack[0])
                    .expect("a margin inside the representable tail is resolved");
                let weight = (odds * slope) * slope;
                assert!(
                    weight > 0.0,
                    "margin {margin} outcome {outcome_sign}: expected weight {weight:.3e} is not positive"
                );
                assert!(
                    (weight.ln() - log_expected).abs() <= 1e-10,
                    "margin {margin} outcome {outcome_sign}: ln weight {:.12e} against ln φ²/(ΦΦ̄) {log_expected:.12e}",
                    weight.ln()
                );
            }
        }
        let misclassified = -40.0_f64;
        let stack = gam_math::probability::normal_logcdf_derivatives(misclassified);
        for outcome_sign in [1.0_f64, -1.0] {
            let odds = expected_information_odds(stack[0])
                .expect("an overflowing complement odds is the zero weight, not unresolved");
            let slope = outcome_sign * stack[1];
            assert!(slope.is_finite(), "the misclassified row gradient {slope:.3e} is not finite");
            let weight = (odds * slope) * slope;
            assert!(
                weight == 0.0,
                "signed margin {misclassified} outcome {outcome_sign}: weight {weight:.3e} is not the zero it rounds to"
            );
        }
        let log_misclassified =
            2.0 * log_pdf(misclassified) - log_cdf(misclassified) - log_cdf(-misclassified);
        assert!(
            log_misclassified < f64::MIN_POSITIVE.ln(),
            "the misclassified row's true weight e^{log_misclassified:.3} is representable"
        );
        let margin = 38.6_f64;
        assert!(
            expected_information_odds(log_cdf(margin)).is_none(),
            "Φ(−{margin}) has underflowed, so the row must be unresolved"
        );
        let log_expected = 2.0 * log_pdf(margin) - log_cdf(margin) - log_cdf(-margin);
        assert!(
            log_expected < f64::MIN_POSITIVE.ln(),
            "the unresolved row's true weight e^{log_expected:.3} is representable"
        );
    }

    /// The six standard-normal rows of `flex_verify_932_tests`' coefficient-surface
    /// gate, with both flexible blocks, or on the rigid kernel.
    fn six_row_fixture(
        flexible: bool,
    ) -> (
        BernoulliMarginalSlopeFamily,
        Array1<f64>,
        Box<dyn Fn(&Array1<f64>) -> Vec<ParameterBlockState>>,
    ) {
        let (mut family, one_row_states) =
            crate::bms::flex_verify_932_tests::standard_normal_flex_fixture();
        let n = 6usize;
        let covariate = Array1::linspace(-0.9, 1.1, n);
        let marginal_x =
            Array2::from_shape_fn((n, 2), |(i, j)| if j == 0 { 1.0 } else { covariate[i] });
        let slope_x = Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 { 1.0 } else { 0.5 * covariate[n - 1 - i] }
        });
        family.y = Arc::new(Array1::from_vec(vec![1.0, 0.0, 1.0, 1.0, 0.0, 0.0]));
        family.weights = Arc::new(Array1::from_vec(vec![0.9, 1.1, 0.8, 1.0, 1.2, 0.7]));
        family.z = Arc::new(Array1::linspace(-1.2, 1.4, n));
        family.marginal_design = DesignMatrix::Dense(DenseDesignMatrix::from(marginal_x.clone()));
        family.slope_design = DesignMatrix::Dense(DenseDesignMatrix::from(slope_x.clone()));
        let (score_beta, link_beta) = if flexible {
            (one_row_states[2].beta.clone(), one_row_states[3].beta.clone())
        } else {
            family.score_warp = None;
            family.link_dev = None;
            (Array1::zeros(0), Array1::zeros(0))
        };
        let score_dim = score_beta.len();
        let mut beta = Array1::<f64>::zeros(4 + score_dim + link_beta.len());
        beta[0] = 0.18;
        beta[1] = -0.12;
        beta[2] = 0.32;
        beta[3] = 0.08;
        beta.slice_mut(s![4..4 + score_dim]).assign(&score_beta);
        beta.slice_mut(s![4 + score_dim..]).assign(&link_beta);
        let states_at = move |beta: &Array1<f64>| -> Vec<ParameterBlockState> {
            let marginal_beta = beta.slice(s![0..2]).to_owned();
            let slope_beta = beta.slice(s![2..4]).to_owned();
            let mut states = vec![
                ParameterBlockState {
                    eta: marginal_x.dot(&marginal_beta),
                    beta: marginal_beta,
                },
                ParameterBlockState {
                    eta: slope_x.dot(&slope_beta),
                    beta: slope_beta,
                },
            ];
            if flexible {
                states.push(ParameterBlockState {
                    eta: Array1::zeros(n),
                    beta: beta.slice(s![4..4 + score_dim]).to_owned(),
                });
                states.push(ParameterBlockState {
                    eta: Array1::zeros(n),
                    beta: beta.slice(s![4 + score_dim..]).to_owned(),
                });
            }
            states
        };
        (family, beta, Box::new(states_at))
    }

    fn fixture_direction(p: usize, stride: usize, offset: usize, modulus: usize, shift: f64) -> Array1<f64> {
        Array1::from_shape_fn(p, |i| ((i * stride + offset) % modulus) as f64 / modulus as f64 - shift)
    }

    /// A Richardson central difference of `at` compared with `analytic`, on the bar of
    /// `flex_verify_932_tests`' coefficient-surface gate: a resolved difference, agreement
    /// to `1e-5` of the surface scale plus four difference uncertainties, and a surface
    /// with curvature to compare.
    fn difference_misses(
        what: &str,
        analytic: &Array2<f64>,
        at: &dyn Fn(f64) -> Array2<f64>,
    ) -> Vec<String> {
        let step = 1e-3;
        let coarse = (at(step) - at(-step)) / (2.0 * step);
        let fine = (at(0.5 * step) - at(-0.5 * step)) / step;
        let scale = analytic.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let mut misses = Vec::new();
        if !(scale > 1e-6) {
            misses.push(format!("{what} carries no curvature on this fixture ({scale:.3e})"));
        }
        for (((row, column), &want), (&c, &f)) in analytic
            .indexed_iter()
            .zip(coarse.iter().zip(fine.iter()))
        {
            let value = (4.0 * f - c) / 3.0;
            let uncertainty = (f - c).abs() / 3.0;
            let denominator = scale.max(want.abs()).max(value.abs());
            if !(uncertainty <= 0.05 * denominator) {
                misses.push(format!(
                    "{what}[{row}, {column}]: unresolved difference {value:.6e} ± {uncertainty:.3e}"
                ));
            }
            if !((want - value).abs() <= 1e-5 * denominator + 4.0 * uncertainty) {
                misses.push(format!(
                    "{what}[{row}, {column}]: analytic={want:.9e} difference={value:.9e} uncertainty={uncertainty:.3e}"
                ));
            }
        }
        misses
    }

    /// gam#2922 condition (d): the first, second and third coefficient derivatives are
    /// derivatives of the SAME expected information the value path returns, on the
    /// rigid kernel and with both flexible blocks, and that information is positive
    /// semidefinite to its spectrum's rounding band.
    #[test]
    fn expected_information_derivatives_differentiate_the_expected_information_2922() {
        let mut misses = Vec::new();
        for flexible in [true, false] {
            let (family, beta, states_at) = six_row_fixture(flexible);
            let states = states_at(&beta);
            assert_eq!(
                family.effective_flex_active(&states).expect("flex activity"),
                flexible
            );
            let p = beta.len();
            let first_direction = fixture_direction(p, 7, 3, 11, 0.45);
            let second_direction = fixture_direction(p, 5, 1, 13, 0.5);
            let along_both = [Coefficients(&first_direction), Coefficients(&second_direction)];
            let label = if flexible { "flexible" } else { "rigid" };
            let first = family
                .expected_information(&states, &[Coefficients(&second_direction)], None)
                .expect("D I[v]");
            misses.extend(difference_misses(
                &format!("{label} D I[v]"),
                &first,
                &|t| {
                    family
                        .expected_information(&states_at(&(&beta + &(&second_direction * t))), &[], None)
                        .expect("displaced expected information")
                },
            ));
            let second = family
                .expected_information(&states, &along_both, None)
                .expect("D2 I[u, v]");
            misses.extend(difference_misses(
                &format!("{label} D2 I[u, v]"),
                &second,
                &|t| {
                    family
                        .expected_information(&states_at(&(&beta + &(&first_direction * t))), &[Coefficients(&second_direction)], None)
                        .expect("displaced D I[v]")
                },
            ));
            let third = family
                .expected_information_all_axes(&states, &along_both, None)
                .expect("D3 I[u, v, e_a]");
            assert_eq!(third.len(), p);
            for (axis, analytic) in third.iter().enumerate() {
                let mut unit = Array1::<f64>::zeros(p);
                unit[axis] = 1.0;
                misses.extend(difference_misses(
                    &format!("{label} D3 I[u, v, e_{axis}]"),
                    analytic,
                    &|t| {
                        family
                            .expected_information(&states_at(&(&beta + &(&unit * t))), &along_both, None)
                            .expect("displaced D2 I[u, v]")
                    },
                ));
            }
            let information = family
                .expected_information(&states, &[], None)
                .expect("expected information");
            let (eigenvalues, _) =
                gam_linalg::faer_ndarray::FaerEigh::eigh(&information, faer::Side::Lower)
                    .expect("expected information spectrum");
            let values = eigenvalues.to_vec();
            let band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(&values);
            let smallest = values.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(
                smallest >= -band,
                "{label} expected information has eigenvalue {smallest:.3e} below its rounding band {band:.3e}"
            );
        }
        assert!(
            misses.is_empty(),
            "{} entries miss their bar:\n{}",
            misses.len(),
            misses.join("\n")
        );
    }

    /// The contracted trace Hessian is `tr(W·D²I[e_a, e_b])` entry by entry: the one-third
    /// form against the pairwise second directional derivative, to rounding of the
    /// entries they accumulate.
    #[test]
    fn expected_information_contracted_trace_hessian_is_the_pairwise_trace_2922() {
        for flexible in [true, false] {
            let (family, beta, states_at) = six_row_fixture(flexible);
            let states = states_at(&beta);
            let p = beta.len();
            let weight = Array2::from_shape_fn((p, p), |(a, b)| {
                ((3 * (a + b) + 5 * a * b) % 17) as f64 / 17.0 - 0.5
            });
            let contracted = family
                .expected_information_trace_hessian(&states, &weight)
                .expect("contracted trace Hessian");
            let scale = contracted.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
            assert!(
                scale > 1e-6,
                "the contracted trace Hessian carries no curvature on this fixture ({scale:.3e})"
            );
            let label = if flexible { "flexible" } else { "rigid" };
            let mut misses = Vec::new();
            for a in 0..p {
                for b in a..p {
                    let mut unit_a = Array1::<f64>::zeros(p);
                    unit_a[a] = 1.0;
                    let mut unit_b = Array1::<f64>::zeros(p);
                    unit_b[b] = 1.0;
                    let pairwise = family
                        .expected_information(&states, &[Coefficients(&unit_a), Coefficients(&unit_b)], None)
                        .expect("pairwise D2 I");
                    let trace: f64 = weight.iter().zip(pairwise.iter()).map(|(w, d)| w * d).sum();
                    let magnitude: f64 = weight
                        .iter()
                        .zip(pairwise.iter())
                        .map(|(w, d)| (w * d).abs())
                        .sum();
                    // Both routes accumulate the same row terms in different orders, so
                    // they agree to rounding of the summed magnitudes, on the same
                    // relative scale the difference gate reads its agreement.
                    let denominator = scale.max(magnitude).max(contracted[[a, b]].abs());
                    if !((contracted[[a, b]] - trace).abs() <= 1e-10 * denominator) {
                        misses.push(format!(
                            "{label} [{a}, {b}]: contracted={:.12e} pairwise={trace:.12e} magnitude={magnitude:.3e}",
                            contracted[[a, b]]
                        ));
                    }
                }
            }
            assert!(
                misses.is_empty(),
                "{} entries miss their bar:\n{}",
                misses.len(),
                misses.join("\n")
            );
        }
    }

    /// The one-cache all-axes drifts are the per-direction drifts along every coefficient
    /// axis: `D I[e_a]`, and `D²I[v, e_a]` against the per-direction second derivative with
    /// its arguments in the other order, to rounding of the entries they accumulate.
    #[test]
    fn expected_information_all_axes_drifts_are_the_per_axis_drifts_2922() {
        let mut misses = Vec::new();
        for flexible in [true, false] {
            let (family, beta, states_at) = six_row_fixture(flexible);
            let states = states_at(&beta);
            let p = beta.len();
            let direction = fixture_direction(p, 7, 3, 11, 0.45);
            let label = if flexible { "flexible" } else { "rigid" };
            let first = family
                .expected_information_all_axes(&states, &[], None)
                .expect("all-axes D I");
            let second = family
                .expected_information_all_axes(&states, &[Coefficients(&direction)], None)
                .expect("all-axes D2 I[v, ·]");
            assert_eq!((first.len(), second.len()), (p, p));
            let unit = |axis: usize| Array1::from_shape_fn(p, |i| if i == axis { 1.0 } else { 0.0 });
            let per_first: Vec<Array2<f64>> = (0..p)
                .map(|axis| {
                    family
                        .expected_information(&states, &[Coefficients(&unit(axis))], None)
                        .expect("per-axis D I")
                })
                .collect();
            let per_second: Vec<Array2<f64>> = (0..p)
                .map(|axis| {
                    family
                        .expected_information(&states, &[Coefficients(&unit(axis)), Coefficients(&direction)], None)
                        .expect("per-axis D2 I")
                })
                .collect();
            for (what, batched, per_axis) in [("D I", &first, &per_first), ("D2 I", &second, &per_second)] {
                let scale = per_axis
                    .iter()
                    .flat_map(|matrix| matrix.iter())
                    .fold(0.0_f64, |acc, value| acc.max(value.abs()));
                if !(scale > 1e-6) {
                    misses.push(format!("{label} {what} carries no curvature on this fixture ({scale:.3e})"));
                }
                for (axis, (got_axis, want_axis)) in batched.iter().zip(per_axis.iter()).enumerate() {
                    for ((row, column), &want) in want_axis.indexed_iter() {
                        let got = got_axis[[row, column]];
                        if !((got - want).abs() <= 1e-10 * scale) {
                            misses.push(format!(
                                "{label} {what}[e_{axis}][{row}, {column}]: batched={got:.12e} per-axis={want:.12e}"
                            ));
                        }
                    }
                }
            }
        }
        assert!(
            misses.is_empty(),
            "{} entries miss their bar:\n{}",
            misses.len(),
            misses.join("\n")
        );
    }

    /// Positive control for the derivative gate: the OBSERVED Hessian drift is not the
    /// derivative of the expected information on the flexible fixture, so a hook that
    /// kept the observed default would fail the pin.
    #[test]
    fn observed_hessian_drift_fails_the_expected_information_gate_2922() {
        let (family, beta, states_at) = six_row_fixture(true);
        let states = states_at(&beta);
        let direction = fixture_direction(beta.len(), 5, 1, 13, 0.5);
        let observed = family
            .exact_newton_joint_hessian_directional_derivative(&states, &direction)
            .expect("observed D H[v]")
            .expect("the flexible arm publishes D H");
        let misses = difference_misses("observed D H[v] against D I[v]", &observed, &|t| {
            family
                .expected_information(&states_at(&(&beta + &(&direction * t))), &[], None)
                .expect("displaced expected information")
        });
        assert!(
            !misses.is_empty(),
            "the observed Hessian drift matched the expected information's difference, so the drift pin has no teeth on this fixture"
        );
    }

    /// gam#2922 condition (d) at second order along ψ: `∂_{ψ_i}∂_{ψ_j} I`, its coefficient drift
    /// and the ψ drift's second coefficient derivative are derivatives of the first-order ψ
    /// producers, on the rigid kernel and with both flexible blocks. The pairs are two marginal
    /// axes with a second design map, a marginal and a slope axis, and a slope axis with itself.
    #[test]
    fn expected_information_psi_second_derivatives_differentiate_the_first_2922() {
        let n = 6usize;
        let x_a = Array2::from_shape_fn((n, 2), |(i, j)| 0.3 * ((i + 2 * j) as f64 * 0.41).sin());
        let x_b = Array2::from_shape_fn((n, 2), |(i, j)| 0.25 * ((2 * i + j) as f64 * 0.37).cos());
        let x_ab = Array2::from_shape_fn((n, 2), |(i, j)| 0.2 * ((i + j + 1) as f64 * 0.53).sin());
        let x_c = Array2::from_shape_fn((n, 2), |(i, j)| 0.35 * ((3 * i + j) as f64 * 0.29).cos());
        // Axes 0 and 1 move the marginal design, axis 0 along the second design map `x_ab`
        // as axis 1 moves; axis 2 moves the slope design. `t_ab` displaces axis 0's own map.
        let blocks_at = |t_ab: f64| {
            let mut derivative_a = design_psi_derivative(&x_a + &(&x_ab * t_ab));
            derivative_a.x_psi_psi = Some(vec![Array2::zeros((n, 2)), x_ab.clone()]);
            vec![
                vec![derivative_a, design_psi_derivative(x_b.clone())],
                vec![design_psi_derivative(x_c.clone())],
            ]
        };
        let mut misses = Vec::new();
        for flexible in [true, false] {
            let (family, beta, states_at) = six_row_fixture(flexible);
            let states = states_at(&beta);
            let p = beta.len();
            let label = if flexible { "flexible" } else { "rigid" };
            let base_blocks = blocks_at(0.0);
            for (psi_i, psi_j, block_j, x_j) in [(0usize, 1usize, 0usize, &x_b), (0, 2, 1, &x_c), (2, 2, 1, &x_c)] {
                let pair = family
                    .psi_pair(&base_blocks, psi_i, psi_j)
                    .expect("psi pair")
                    .expect("the fixture axes move designs");
                let along_pair = [Design(&pair.first), Design(&pair.second)];
                let what = format!("{label} d_psi{psi_j} d_psi{psi_i} I");
                let value = family
                    .expected_information(&states, &along_pair, pair.second_design.as_ref())
                    .expect("d2_psi I");
                misses.extend(difference_misses(&what, &value, &|t| {
                    let (displaced, moved) = displaced_design(&family, &states, block_j, x_j, t);
                    let t_ab = if (psi_i, psi_j) == (0, 1) { t } else { 0.0 };
                    displaced
                        .expected_information(&moved, &[Design(&axis_at(&family, &blocks_at(t_ab), psi_i))], None)
                        .expect("displaced d_psi I")
                }));
                let drifts = family
                    .expected_information_all_axes(&states, &along_pair, pair.second_design.as_ref())
                    .expect("d2_psi D I");
                assert_eq!(drifts.len(), p);
                for (coefficient_axis, analytic) in drifts.iter().enumerate() {
                    let mut unit = Array1::<f64>::zeros(p);
                    unit[coefficient_axis] = 1.0;
                    misses.extend(difference_misses(
                        &format!("{what} D[e_{coefficient_axis}]"),
                        analytic,
                        &|t| {
                            family
                                .expected_information(&states_at(&(&beta + &(&unit * t))), &along_pair, pair.second_design.as_ref())
                                .expect("shifted d2_psi I")
                        },
                    ));
                }
            }
            let direction = fixture_direction(p, 3, 1, 7, 0.4);
            for psi in [0usize, 2] {
                let axis = axis_at(&family, &base_blocks, psi);
                let analytic = family
                    .expected_information_all_axes(&states, &[Design(&axis), Coefficients(&direction)], None)
                    .expect("d_psi D2 I");
                assert_eq!(analytic.len(), p);
                for (coefficient_axis, analytic) in analytic.iter().enumerate() {
                    misses.extend(difference_misses(
                        &format!("{label} d_psi{psi} D2 I[v, e_{coefficient_axis}]"),
                        analytic,
                        &|t| {
                            family
                                .expected_information_all_axes(&states_at(&(&beta + &(&direction * t))), &[Design(&axis)], None)
                                .expect("shifted d_psi D I")
                                .swap_remove(coefficient_axis)
                        },
                    ));
                }
            }
        }
        assert!(
            misses.is_empty(),
            "{} entries miss their bar:\n{}",
            misses.len(),
            misses.join("\n")
        );
    }

    /// What the family answers for the motion along the listed axes of a layout without designs.
    fn frailty_scale_motion(
        family: &BernoulliMarginalSlopeFamily,
        states: &[ParameterBlockState],
        layout: &CustomFamilyHyperLayout,
        psi_indices: &[usize],
    ) -> JeffreysInformationMotion<Array2<f64>> {
        let specs = states
            .iter()
            .map(|state| {
                let design = Array2::zeros((family.y.len(), state.beta.len()));
                gam_problem::test_support::spec_from_dense("block", design)
            })
            .collect::<Vec<_>>();
        family
            .expected_information_motion(states, &specs, layout, psi_indices, |slots, second_design| {
                family.expected_information(states, slots, second_design)
            })
            .expect("frailty-scale motion request")
    }

    /// gam#2922 condition (d) along the log Gaussian frailty scale `t = log σ`: each frailty-scale
    /// derivative of the expected information, alone, twice, mixed with a design axis, and on every
    /// coefficient axis, differentiates the lower-order producer at a displaced σ or β, on the rigid
    /// kernel. A flexible fit publishes none, as the observed route publishes none.
    #[test]
    fn expected_information_log_frailty_derivatives_differentiate_along_the_scale_2922() {
        let mut misses = Vec::new();
        let (family, beta, states_at) = six_row_fixture(false);
        let states = states_at(&beta);
        let p = beta.len();
        let sigma = family
            .gaussian_frailty_sd
            .expect("the fixture carries a Gaussian frailty");
        let displaced = |t: f64| {
            let mut moved = family.clone();
            moved.gaussian_frailty_sd = Some(sigma * t.exp());
            moved
        };
        let x_psi = Array2::from_shape_fn((6, 2), |(i, j)| 0.3 * ((i + 2 * j) as f64 * 0.41).sin());
        let derivative_blocks = vec![vec![design_psi_derivative(x_psi)], Vec::new()];
        let axis = axis_at(&family, &derivative_blocks, 0);
        let published = |slots: &[InformationSlot<'_>], at: &BernoulliMarginalSlopeFamily, states: &[ParameterBlockState]| {
            at.expected_information(states, slots, None).expect("frailty-scale derivative")
        };
        let published_axes =
            |slots: &[InformationSlot<'_>], at: &BernoulliMarginalSlopeFamily, states: &[ParameterBlockState]| {
                at.expected_information_all_axes(states, slots, None).expect("frailty-scale drift")
            };
        misses.extend(difference_misses(
            "d_t I",
            &published(&[LogFrailtyScale], &family, &states),
            &|t| displaced(t).expected_information(&states, &[], None).expect("displaced I"),
        ));
        // Positive control (i979 pin 1): the observed frailty-scale Hessian motion fails the same gate.
        let slices = block_slices(&family);
        let observed = family
            .pull_back_row_matrices(
                &outer_weighted_rows(&BlockwiseFitOptions::default(), family.y.len()),
                1,
                &slices,
                |row| Ok(vec![family.row_sigma_primary_terms(row, &states, false)?.2]),
            )
            .expect("observed frailty-scale terms");
        let control = difference_misses(
            "observed d_t H against d_t I",
            &observed[0].to_dense(&slices),
            &|t| displaced(t).expected_information(&states, &[], None).expect("displaced I"),
        );
        assert!(
            !control.is_empty(),
            "the observed frailty-scale Hessian motion matched the expected information's difference, so the frailty-scale pin has no teeth on this fixture"
        );
        misses.extend(difference_misses(
            "d2_t I",
            &published(&[LogFrailtyScale, LogFrailtyScale], &family, &states),
            &|t| published(&[LogFrailtyScale], &displaced(t), &states),
        ));
        misses.extend(difference_misses(
            "d_t d_psi I",
            &published(&[LogFrailtyScale, Design(&axis)], &family, &states),
            &|t| {
                displaced(t)
                    .expected_information(&states, &[Design(&axis)], None)
                    .expect("displaced d_psi I")
            },
        ));
        let direction = fixture_direction(p, 3, 1, 7, 0.4);
        let first = published_axes(&[LogFrailtyScale], &family, &states);
        let second = published_axes(&[LogFrailtyScale, LogFrailtyScale], &family, &states);
        let mixed = published_axes(&[Design(&axis), LogFrailtyScale], &family, &states);
        let along = published_axes(&[LogFrailtyScale, Coefficients(&direction)], &family, &states);
        for (coefficient_axis, (((first, second), mixed), along)) in first
            .iter()
            .zip(&second)
            .zip(&mixed)
            .zip(&along)
            .enumerate()
        {
            let mut unit = Array1::<f64>::zeros(p);
            unit[coefficient_axis] = 1.0;
            misses.extend(difference_misses(&format!("d_t D I[e_{coefficient_axis}]"), first, &|t| {
                displaced(t)
                    .expected_information(&states, &[Coefficients(&unit)], None)
                    .expect("displaced D I")
            }));
            misses.extend(difference_misses(&format!("d2_t D I[e_{coefficient_axis}]"), second, &|t| {
                published_axes(&[LogFrailtyScale], &displaced(t), &states).swap_remove(coefficient_axis)
            }));
            misses.extend(difference_misses(&format!("d_t d_psi D I[e_{coefficient_axis}]"), mixed, &|t| {
                displaced(t)
                    .expected_information_all_axes(&states, &[Design(&axis)], None)
                    .expect("displaced d_psi D I")
                    .swap_remove(coefficient_axis)
            }));
            misses.extend(difference_misses(&format!("d_t D2 I[v, e_{coefficient_axis}]"), along, &|t| {
                published_axes(&[LogFrailtyScale], &family, &states_at(&(&beta + &(&direction * t))))
                    .swap_remove(coefficient_axis)
            }));
        }
        let rigid_layout = crate::custom_family::CustomFamilyHyperLayout::new(
            vec![Vec::new(), Vec::new()],
            vec![0],
            Array1::zeros(1),
        )
        .expect("rigid frailty-scale hyper layout");
        assert!(
            matches!(
                frailty_scale_motion(&family, &states, &rigid_layout, &[0]),
                JeffreysInformationMotion::Published(_)
            ),
            "a rigid fit with a Gaussian frailty publishes its frailty-scale derivative"
        );
        let (flexible_family, flexible_beta, flexible_states_at) = six_row_fixture(true);
        let flexible_states = flexible_states_at(&flexible_beta);
        let frailty_layout = crate::custom_family::CustomFamilyHyperLayout::new(
            vec![Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            vec![0],
            Array1::zeros(1),
        )
        .expect("flexible frailty-scale hyper layout");
        assert!(
            matches!(
                frailty_layout.axis(0),
                Some(crate::custom_family::CustomFamilyHyperAxis::Family { family_axis: 0 })
            ),
            "hyper axis 0 of the frailty layout is the family's log frailty scale"
        );
        for psi_indices in [&[0][..], &[0, 0]] {
            assert!(
                matches!(
                    frailty_scale_motion(&flexible_family, &flexible_states, &frailty_layout, psi_indices),
                    JeffreysInformationMotion::Unpublished { .. }
                ),
                "a flexible fit must refuse the frailty-scale axes {psi_indices:?}"
            );
        }
        assert!(
            misses.is_empty(),
            "{} entries miss their bar:\n{}",
            misses.len(),
            misses.join("\n")
        );
    }

    /// The rigid six-row fixture reduced to one row with latent `z`, outcome `y`, unit weight,
    /// marginal predictor `q` and slope `slope`, keeping the fixture's Gaussian frailty.
    fn one_row_rigid_family(
        q: f64,
        slope: f64,
        z: f64,
        y: f64,
    ) -> (BernoulliMarginalSlopeFamily, Vec<ParameterBlockState>) {
        let (mut family, _, _) = six_row_fixture(false);
        family.y = Arc::new(Array1::from_vec(vec![y]));
        family.weights = Arc::new(Array1::from_vec(vec![1.0]));
        family.z = Arc::new(Array1::from_vec(vec![z]));
        family.marginal_design = DesignMatrix::Dense(DenseDesignMatrix::from(Array2::from_elem((1, 1), 1.0)));
        family.slope_design = DesignMatrix::Dense(DenseDesignMatrix::from(Array2::from_elem((1, 1), 1.0)));
        let states = vec![
            ParameterBlockState {
                beta: Array1::from_vec(vec![q]),
                eta: Array1::from_vec(vec![q]),
            },
            ParameterBlockState {
                beta: Array1::from_vec(vec![slope]),
                eta: Array1::from_vec(vec![slope]),
            },
        ];
        (family, states)
    }

    /// Every frailty-scale derivative of the expected information on a rigid family, labelled.
    fn log_frailty_producers(
        family: &BernoulliMarginalSlopeFamily,
        states: &[ParameterBlockState],
    ) -> Vec<(String, Array2<f64>)> {
        let n = family.y.len();
        let derivative_blocks = vec![vec![design_psi_derivative(Array2::from_elem((n, 1), 0.3))], Vec::new()];
        let axis = axis_at(family, &derivative_blocks, 0);
        let direction = Array1::from_vec(vec![0.6, -0.8]);
        let mut out = Vec::new();
        for (label, slots) in [
            ("d_t", &[LogFrailtyScale][..]),
            ("d2_t", &[LogFrailtyScale, LogFrailtyScale][..]),
            ("d_t d_psi", &[LogFrailtyScale, Design(&axis)][..]),
            ("d_t D[v]", &[LogFrailtyScale, Coefficients(&direction)][..]),
        ] {
            let value = family.expected_information(states, slots, None).expect("frailty-scale derivative");
            out.push((format!("{label} I"), value));
            let drifts = family
                .expected_information_all_axes(states, slots, None)
                .expect("frailty-scale drift");
            out.extend(
                drifts
                    .into_iter()
                    .enumerate()
                    .map(|(axis, matrix)| (format!("{label} D I[e_{axis}]"), matrix)),
            );
        }
        out
    }

    /// gam#2922 i979 pin 3: the frailty-scale derivatives of the expected information stay finite
    /// in the probit tail for both outcomes, where `κ` grows on the well-classified side and the
    /// frailty-scale slots multiply its powers, and a row whose `expm1(−ℓ)` rounds to zero
    /// contributes exactly nothing. A centred marginal with slopes 5, 10, 20 and 37 on `z = 1` puts
    /// the signed index in the tail; a slope of 40 on the well-classified side leaves the row
    /// unresolved.
    #[test]
    fn expected_information_log_frailty_derivatives_stay_finite_in_the_tail_2922() {
        for slope in [5.0_f64, 10.0, 20.0, 37.0] {
            for y in [1.0_f64, 0.0] {
                let (family, states) = one_row_rigid_family(0.0, slope, 1.0, y);
                for (label, matrix) in log_frailty_producers(&family, &states) {
                    assert!(
                        matrix.iter().all(|value| value.is_finite()),
                        "slope {slope} y {y}: {label} is not finite: {matrix:?}"
                    );
                }
            }
        }
        let (family, states) = one_row_rigid_family(0.0, 40.0, 1.0, 1.0);
        let cache = family.build_exact_eval_cache(&states).expect("exact eval cache");
        let mut scratch = BernoulliMarginalSlopeFlexRowScratch::new(cache.primary.total);
        assert!(
            family
                .information_row(0, 0, &states, &cache, &[], &[], false, &mut scratch)
                .expect("row state")
                .is_none(),
            "the well-classified row at slope 40 must be unresolved"
        );
        for (label, matrix) in log_frailty_producers(&family, &states) {
            assert!(
                matrix.iter().all(|value| *value == 0.0),
                "the unresolved row contributes to {label}: {matrix:?}"
            );
        }
    }

    /// #3164: every coefficient derivative of the expected information stays finite across the
    /// band of the well-classified tail where `κ ≈ 1/Φ(−m)` is within a factor of two of the
    /// largest double and every derivative of `ℓ` is below `1e-300`. There `2κ` overflows, and a
    /// formula that scales `κ` by a constant, by `sᵀx`, or by a product of two derivative factors
    /// returned `∞·0 = NaN` for the whole row; the Jeffreys completion of a separated fit read it
    /// and refused the inner solve. The sweep steps the slope finely enough that the band is hit,
    /// and asserts so.
    #[test]
    fn expected_information_coefficient_derivatives_stay_finite_where_kappa_nears_overflow_3164() {
        let first = Array1::from_vec(vec![0.6, -0.8]);
        let second = Array1::from_vec(vec![-0.3, 0.9]);
        let weight = Array2::from_shape_vec((2, 2), vec![2.0e-3, 0.54, 0.54, 318.6]).expect("weight");
        let mut band_hits = 0usize;
        for step in 0..2500 {
            let slope = 36.0 + 0.002 * step as f64;
            for y in [1.0_f64, 0.0] {
                let (family, states) = one_row_rigid_family(0.0, slope, 1.0, y);
                let cache = family.build_exact_eval_cache(&states).expect("exact eval cache");
                let mut scratch = BernoulliMarginalSlopeFlexRowScratch::new(cache.primary.total);
                let Some(state) = family
                    .information_row(0, 0, &states, &cache, &[], &[], false, &mut scratch)
                    .expect("row state")
                else {
                    continue;
                };
                if state.odds > 0.5 * f64::MAX {
                    band_hits += 1;
                }
                let mut produced = vec![
                    ("I", family.expected_information(&states, &[], None).expect("I")),
                    (
                        "D I",
                        family.expected_information(&states, &[Coefficients(&first)], None).expect("D I"),
                    ),
                    (
                        "D2 I",
                        family
                            .expected_information(&states, &[Coefficients(&first), Coefficients(&second)], None)
                            .expect("D2 I"),
                    ),
                    (
                        "grad2 tr(W I)",
                        family
                            .expected_information_trace_hessian(&states, &weight)
                            .expect("contracted trace Hessian"),
                    ),
                ];
                for matrix in family.expected_information_all_axes(&states, &[], None).expect("D I[e_a]") {
                    produced.push(("D I[e_a]", matrix));
                }
                for matrix in family
                    .expected_information_all_axes(&states, &[Coefficients(&first)], None)
                    .expect("D2 I[x, e_a]")
                {
                    produced.push(("D2 I[x, e_a]", matrix));
                }
                for matrix in family
                    .expected_information_all_axes(&states, &[Coefficients(&first), Coefficients(&second)], None)
                    .expect("D3 I[x, y, e_a]")
                {
                    produced.push(("D3 I[x, y, e_a]", matrix));
                }
                for (label, matrix) in produced {
                    assert!(
                        matrix.iter().all(|value| value.is_finite()),
                        "slope {slope} y {y} odds {:e}: {label} is not finite: {matrix:?}",
                        state.odds
                    );
                }
            }
        }
        assert!(band_hits > 0, "the sweep never reached the band where 2κ overflows");
    }

    fn axis_at(
        family: &BernoulliMarginalSlopeFamily,
        blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi: usize,
    ) -> PsiAxisSpec {
        family
            .psi_axis(blocks, psi)
            .expect("psi axis")
            .expect("the fixture axis moves a design")
    }

    /// A design hyperparameter derivative that moves only the design (no penalty motion).
    fn design_psi_derivative(x_psi: Array2<f64>) -> crate::custom_family::CustomFamilyBlockPsiDerivative {
        let width = x_psi.ncols();
        crate::custom_family::CustomFamilyBlockPsiDerivative {
            penalty_index: None,
            x_psi,
            s_psi: Array2::zeros((width, width)),
            s_psi_components: None,
            s_psi_penalty_components: None,
            x_psi_psi: None,
            s_psi_psi: None,
            s_psi_psi_components: None,
            s_psi_psi_penalty_components: None,
            implicit_operator: None,
            implicit_axis: 0,
            implicit_group_id: None,
        }
    }

    /// The six-row fixture with design block `block_idx` (marginal or slope) moved to
    /// `X + t·∂_ψX` at fixed `β`.
    fn displaced_design(
        family: &BernoulliMarginalSlopeFamily,
        states: &[ParameterBlockState],
        block_idx: usize,
        x_psi: &Array2<f64>,
        t: f64,
    ) -> (BernoulliMarginalSlopeFamily, Vec<ParameterBlockState>) {
        let mut displaced = family.clone();
        let design = if block_idx == 0 {
            &family.marginal_design
        } else {
            &family.slope_design
        };
        let base = design
            .as_dense_ref()
            .expect("the fixture design is dense")
            .to_owned();
        let moved = &base + &(x_psi * t);
        let mut moved_states = states.to_vec();
        moved_states[block_idx].eta = moved.dot(&moved_states[block_idx].beta);
        let moved = DesignMatrix::Dense(DenseDesignMatrix::from(moved));
        if block_idx == 0 {
            displaced.marginal_design = moved;
        } else {
            displaced.slope_design = moved;
        }
        (displaced, moved_states)
    }

    /// gam#2922 condition (d) along ψ: the explicit ψ-derivative of the expected
    /// information, and of its coefficient drift on every axis, are derivatives of the
    /// SAME expected information along a design motion at fixed `β`, on the rigid kernel
    /// and with both flexible blocks. The observed `∂_ψH` fails the same gate.
    #[test]
    fn expected_information_psi_derivatives_differentiate_along_the_design_motion_2922() {
        let mut misses = Vec::new();
        for flexible in [true, false] {
            let (family, beta, states_at) = six_row_fixture(flexible);
            let states = states_at(&beta);
            let p = beta.len();
            let x_psi = Array2::from_shape_fn((6, 2), |(i, j)| 0.3 * ((i + 2 * j) as f64 * 0.41).sin());
            let derivative_blocks = vec![vec![design_psi_derivative(x_psi.clone())], Vec::new()];
            let axis = axis_at(&family, &derivative_blocks, 0);
            let label = if flexible { "flexible" } else { "rigid" };
            let value = family
                .expected_information(&states, &[Design(&axis)], None)
                .expect("d_psi I");
            misses.extend(difference_misses(&format!("{label} d_psi I"), &value, &|t| {
                let (displaced, moved) = displaced_design(&family, &states, 0, &x_psi, t);
                displaced
                    .expected_information(&moved, &[], None)
                    .expect("displaced expected information")
            }));
            let drifts = family
                .expected_information_all_axes(&states, &[Design(&axis)], None)
                .expect("d_psi D I[e_a]");
            assert_eq!(drifts.len(), p);
            for (coefficient_axis, analytic) in drifts.iter().enumerate() {
                let mut unit = Array1::<f64>::zeros(p);
                unit[coefficient_axis] = 1.0;
                misses.extend(difference_misses(
                    &format!("{label} d_psi D I[e_{coefficient_axis}]"),
                    analytic,
                    &|t| {
                        let (displaced, moved) = displaced_design(&family, &states, 0, &x_psi, t);
                        displaced
                            .expected_information(&moved, &[Coefficients(&unit)], None)
                            .expect("displaced D I[e_a]")
                    },
                ));
            }
            if flexible {
                let cache = family
                    .build_exact_eval_cache(&states)
                    .expect("exact eval cache");
                let observed = family
                    .exact_newton_joint_psi_terms_from_cache(
                        &states,
                        &derivative_blocks,
                        0,
                        &cache,
                        &crate::custom_family::BlockwiseFitOptions::default(),
                    )
                    .expect("observed psi terms")
                    .expect("the fixture axis publishes psi terms")
                    .hessian_psi;
                let control = difference_misses("observed d_psi H against d_psi I", &observed, &|t| {
                    let (displaced, moved) = displaced_design(&family, &states, 0, &x_psi, t);
                    displaced
                        .expected_information(&moved, &[], None)
                        .expect("displaced expected information")
                });
                assert!(
                    !control.is_empty(),
                    "the observed d_psi H matched the expected information's difference, so the psi pin has no teeth on this fixture"
                );
            }
        }
        assert!(
            misses.is_empty(),
            "{} entries miss their bar:\n{}",
            misses.len(),
            misses.join("\n")
        );
    }
}
