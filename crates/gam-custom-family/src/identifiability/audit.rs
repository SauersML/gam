//! Which coefficient directions the data and the penalties identify.
//!
//! A direction is identified when the rows of the joint effective Jacobian
//! resolve it, or a penalty does where they do not. The rows are read through
//! their QR factor and not through `JᵀJ`: the Gram squares the singular values,
//! so a calendar year beside its square would count as redundant although every
//! row tells the two apart. `Information` holds that factor and the
//! penalties, and every verdict is read off its `Relations`: the rank, the
//! columns that yield, and whether to refuse.
//!
//! For a null vector `v`, `β` and `β + t·v` give every row the same predictor
//! and every penalty the same value. Fixing any one coefficient in `v`'s support
//! at zero is therefore an exact section of the same model, and a block's
//! `gauge_priority` only decides which coefficient that is. A null vector that
//! ties two blocks of equal priority has no such decision and refuses the fit.
//!
//! The solver works on the curvature, whose rounding hides a direction that only
//! the last half of the digits of the rows tell apart: a calendar year beside its
//! square and its cube. No step would ever move it, so it yields here as well,
//! where it has a name. It never refuses a fit.

use std::ops::Range;

use faer::Side;
use gam_linalg::faer_ndarray::{FaerEigh, householder_r};
use gam_linalg::roundoff::{
    FactorRankPartition, factor_rank_partition, factor_singular_band, resolved_eigenvalue_band,
    symmetric_spectrum_rounding_band_at_dim,
};
use gam_problem::{
    CustomFamilyError, FamilyLinearizationState, JointPenaltySpec, ParameterBlockSpec,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, ShapeBuilder, concatenate, s};
use rayon::iter::{IntoParallelIterator, ParallelIterator};

pub use gam_problem::{BlockIdentity, DroppedColumn, IdentifiabilityAudit};

/// Observations assembled at a time.
const ROW_CHUNK: usize = 4096;

/// The data and the penalties of a joint model at unit scale: each column with
/// data has unit norm, and each penalty has unit size in those coordinates, so no
/// verdict depends on the units of a covariate or of a penalty.
pub(crate) struct Information {
    /// `R` of the joint effective Jacobian's QR.
    factor: Array2<f64>,
    penalty: Array2<f64>,
    /// First joint column of each block, then the joint width.
    offsets: Vec<usize>,
    observations: usize,
    /// Predictor channels per observation.
    outputs: usize,
    /// Columns that no row of the effective Jacobian reads.
    pub(crate) dead: Vec<bool>,
}

/// The directions that neither the data nor a penalty resolves.
struct Relations {
    /// An orthonormal basis of them, one per column.
    basis: Array2<f64>,
    /// The weight each column can get from resolved directions alone in a unit vector
    /// that counts as unresolved. Only a column with more belongs to a relation, and
    /// when it yields the others are resolved.
    reach: Array1<f64>,
    /// How far a neighbouring resolved direction can lean into `basis`: the
    /// rounding of the decomposition over the gap to that direction. A smaller
    /// weight in a relation says nothing.
    resolution: f64,
    /// Size of the predictor of a unit vector that no row tells from zero.
    rounding: f64,
}

/// Whose precision a direction of the rows has to exceed.
#[derive(Clone, Copy)]
pub(crate) enum Precision {
    /// The rows themselves tell it from zero.
    Rows,
    /// Their curvature does, so a step can move along it.
    Solver,
}

pub(crate) struct Verdict {
    pub(crate) audit: IdentifiabilityAudit,
    /// Joint columns that yield, ascending.
    pub(crate) yielding: Vec<usize>,
    /// Those of them that the rows tell from the others, ascending.
    pub(crate) told_apart: Vec<usize>,
}

impl Information {
    /// `joint_penalties` act on the stacked coefficients of all blocks.
    /// `state.beta` is the joint coefficient vector, or empty for callbacks that
    /// linearize at their own origin.
    pub(crate) fn assemble(
        specs: &[ParameterBlockSpec],
        joint_penalties: &[JointPenaltySpec],
        state: &FamilyLinearizationState<'_>,
    ) -> Result<Self, CustomFamilyError> {
        let mut offsets = vec![0];
        for spec in specs {
            offsets.push(offsets[offsets.len() - 1] + spec.design.ncols());
        }
        let width = offsets[specs.len()];
        if !state.beta.is_empty() && state.beta.len() != width {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "identifiability audit: {} coefficients for {width} columns",
                    state.beta.len()
                ),
            });
        }
        let outputs = specs.iter().map(output_count).max().unwrap_or(1);
        let observations = specs.iter().map(|spec| spec.design.nrows()).max().unwrap_or(0);
        let unusable = |column: usize| {
            let (block, local) = locate(&offsets, column);
            CustomFamilyError::NumericalFailure {
                reason: format!(
                    "identifiability audit: effective Jacobian column {local} of block '{}' has \
                     no finite norm",
                    specs[block].name
                ),
            }
        };
        let mut factor = Array2::<f64>::zeros((0, width));
        for start in (0..observations).step_by(ROW_CHUNK) {
            let rows = start..(start + ROW_CHUNK).min(observations);
            let blocks = (0..specs.len())
                .into_par_iter()
                .map(|block| {
                    let columns = offsets[block]..offsets[block + 1];
                    let state = FamilyLinearizationState {
                        beta: if state.beta.is_empty() { &[] } else { &state.beta[columns] },
                        family_scalars: state.family_scalars.clone(),
                        probit_frailty_scale: state.probit_frailty_scale,
                    };
                    block_rows(&specs[block], &state, rows.clone())
                })
                .collect::<Result<Vec<_>, _>>()?;
            // The triangle so far on top of the new rows; column-major, as the factorization wants.
            let known = factor.nrows();
            let mut stacked = Array2::<f64>::zeros((known + outputs * rows.len(), width).f());
            stacked.slice_mut(s![..known, ..]).assign(&factor);
            for (block, values) in blocks.iter().enumerate() {
                let channels = output_count(&specs[block]);
                let local = values.nrows() / channels;
                for channel in 0..channels {
                    let top = known + channel * rows.len();
                    stacked
                        .slice_mut(s![top..top + local, offsets[block]..offsets[block + 1]])
                        .assign(&values.slice(s![channel * local..(channel + 1) * local, ..]));
                }
            }
            if let Some(((_, column), _)) =
                stacked.indexed_iter().find(|(_, value)| !value.is_finite())
            {
                return Err(unusable(column));
            }
            factor = householder_r(stacked);
        }
        let norms = factor.map_axis(Axis(0), |column| {
            column.iter().fold(0.0_f64, |norm, value| norm.hypot(*value))
        });
        // The solver squares them.
        if let Some(column) = norms.iter().position(|norm| !(norm * norm).is_finite()) {
            return Err(unusable(column));
        }
        let dead: Vec<bool> = norms.iter().map(|&norm| norm == 0.0).collect();
        let scale = norms.mapv(|norm| if norm == 0.0 { 1.0 } else { norm });
        factor /= &scale;

        let mut penalty = Array2::<f64>::zeros((width, width));
        let mut add = |name: &str, columns: Range<usize>, matrix: ArrayView2<'_, f64>| {
            if matrix.dim() != (columns.len(), columns.len()) {
                return Err(CustomFamilyError::DimensionMismatch {
                    reason: format!(
                        "identifiability audit: {name} is {:?} on {} columns",
                        matrix.dim(),
                        columns.len()
                    ),
                });
            }
            let scaled = Array2::from_shape_fn(matrix.dim(), |(i, j)| {
                0.5 * (matrix[[i, j]] + matrix[[j, i]])
                    / (scale[columns.start + i] * scale[columns.start + j])
            });
            if scaled.iter().any(|value| !value.is_finite()) {
                return Err(CustomFamilyError::NumericalFailure {
                    reason: format!("identifiability audit: {name} is not finite"),
                });
            }
            let largest = scaled.iter().fold(0.0_f64, |size, value| size.max(value.abs()));
            if largest > 0.0 {
                let mut target = penalty.slice_mut(s![columns.clone(), columns]);
                target += &(scaled / largest);
            }
            Ok(())
        };
        for (block, spec) in specs.iter().enumerate() {
            for (index, matrix) in spec.penalties.iter().enumerate() {
                add(
                    &format!("penalty {index} of block '{}'", spec.name),
                    offsets[block]..offsets[block + 1],
                    matrix.as_dense_cow().view(),
                )?;
            }
        }
        for (index, joint) in joint_penalties.iter().enumerate() {
            add(&format!("joint penalty {index}"), 0..width, joint.matrix.view())?;
        }
        Ok(Self {
            factor,
            penalty,
            offsets,
            observations,
            outputs,
            dead,
        })
    }

    pub(crate) fn width(&self) -> usize {
        self.factor.ncols()
    }

    /// The singular values and directions of the rows on `columns`.
    fn rows_on(&self, columns: &[usize]) -> Result<FactorRankPartition, CustomFamilyError> {
        // The factor stands for every row, so it is resolved as the whole
        // Jacobian is and not as a matrix of its own size.
        let width = columns.len();
        let formation = factor_singular_band(
            self.outputs * self.observations,
            width,
            (width as f64).sqrt(),
        );
        factor_rank_partition(&self.factor.select(Axis(1), columns), formation).map_err(undecided)
    }

    fn relations(
        &self,
        columns: &[usize],
        precision: Precision,
    ) -> Result<Relations, CustomFamilyError> {
        let width = columns.len();
        let data = self.rows_on(columns)?;
        let limit = match precision {
            Precision::Rows => data.band,
            Precision::Solver => solver_limit(&data),
        };
        let rank = data.singular_values.partition_point(|&value| value > limit);
        let free = data.right_vectors.slice(s![rank.., ..]).t().to_owned();
        if free.is_empty() {
            return Ok(Relations {
                basis: free,
                reach: Array1::zeros(width),
                resolution: 0.0,
                rounding: data.band,
            });
        }
        let penalty = self.penalty.select(Axis(0), columns).select(Axis(1), columns);
        let size = penalty.iter().fold(0.0_f64, |norm, value| norm.hypot(*value));
        let (curvatures, directions) = free
            .t()
            .dot(&penalty)
            .dot(&free)
            .eigh(Side::Lower)
            .map_err(undecided)?;
        // The computed free directions lean into the data's by this much, so along a direction
        // the penalty leaves free it still shows the square of the lean.
        let weakest = data.singular_values[..rank].last().copied().unwrap_or(f64::INFINITY);
        let lean = data.band / weakest;
        let band = resolved_eigenvalue_band(
            &curvatures.to_vec(),
            symmetric_spectrum_rounding_band_at_dim(width, &[size]) + lean * lean * size,
        );
        let null: Vec<usize> =
            (0..curvatures.len()).filter(|&index| curvatures[index] <= band).collect();
        // A combination `Σ c_k·v_k` of resolved directions that the rows see at most as
        // `limit` has `Σ σ_k²·c_k² ≤ limit²`, which bounds each of its weights. The
        // curvature of a penalty stands for `σ²`.
        let mut reach = Array1::<f64>::zeros(width);
        for (value, direction) in
            data.singular_values[..rank].iter().zip(data.right_vectors.rows())
        {
            reach.scaled_add((limit / value).powi(2), &direction.mapv(|weight| weight * weight));
        }
        let mut softest = f64::INFINITY;
        for (&curvature, direction) in curvatures.iter().zip(directions.columns()) {
            if curvature > band {
                softest = softest.min(curvature);
                let direction = free.dot(&direction);
                reach.scaled_add(band / curvature, &direction.mapv(|weight| weight * weight));
            }
        }
        Ok(Relations {
            basis: free.dot(&directions.select(Axis(1), &null)),
            reach: reach.mapv(f64::sqrt),
            resolution: (band / softest).max(lean),
            rounding: data.band,
        })
    }

    /// How many directions of the columns `kept` the rows or a penalty tell apart, and
    /// how many a step could resolve that only `dropped` columns have.
    pub(crate) fn identified_by(
        &self,
        kept: &[usize],
        dropped: &[usize],
    ) -> Result<(usize, usize), CustomFamilyError> {
        let identified = kept.len() - self.relations(kept, Precision::Rows)?.basis.ncols();
        if dropped.is_empty() {
            return Ok((identified, 0));
        }
        let data = self.rows_on(kept)?;
        let rank = data.singular_values.partition_point(|&value| value > data.band);
        let mut span = self
            .factor
            .select(Axis(1), kept)
            .dot(&data.right_vectors.slice(s![..rank, ..]).t());
        for (mut direction, &size) in span.columns_mut().into_iter().zip(&data.singular_values) {
            direction /= size;
        }
        // Below the span, the triangle holds what the dropped columns have outside it.
        let both = concatenate![Axis(1), span, self.factor.select(Axis(1), dropped)];
        let triangle = householder_r(both);
        let rest = triangle.slice(s![rank.., rank..]).to_owned();
        let limit = solver_limit(&data);
        let sizes = factor_rank_partition(&rest, 0.0).map_err(undecided)?.singular_values;
        let unseen = sizes.iter().filter(|&&size| size > limit).count();
        Ok((identified, unseen))
    }

    /// Which columns yield, and whether the model decides that.
    pub(crate) fn verdict(
        &self,
        specs: &[ParameterBlockSpec],
    ) -> Result<Verdict, CustomFamilyError> {
        let width = self.width();
        let every_column: Vec<usize> = (0..width).collect();
        let Relations {
            basis: mut relations,
            reach,
            resolution,
            rounding,
        } = self.relations(&every_column, Precision::Solver)?;
        let block_of: Vec<usize> = (0..width).map(|column| locate(&self.offsets, column).0).collect();
        let priority: Vec<u8> =
            block_of.iter().map(|&block| specs[block].gauge_priority).collect();
        let solved = solve_for_lowest_priority(&mut relations, &priority, reach.view());

        let name = |column: usize| {
            let block = block_of[column];
            format!("'{}'[{}]", specs[block].name, column - self.offsets[block])
        };
        let mut dropped: Vec<(usize, DroppedColumn)> = Vec::with_capacity(solved.len());
        let mut refusals: Vec<String> = Vec::new();
        let mut near_copies: Vec<usize> = Vec::new();
        for (index, &column) in solved.iter().enumerate() {
            let relation = relations.column(index);
            let block = block_of[column];
            let predictor = self.factor.dot(&relation);
            let told_apart =
                predictor.dot(&predictor) > 4.0 * rounding * rounding * relation.dot(&relation);
            if told_apart {
                near_copies.push(column);
            }
            // An exact relation holds to the rounding, a near one only to the reach.
            let partners = partners(relation, column, |other| {
                if told_apart { reach[other].max(resolution) } else { resolution }
            });
            let reason = if partners.is_empty() {
                format!("{} moves no predictor and no penalty", name(column))
            } else {
                let mut named: Vec<String> =
                    partners.iter().take(3).map(|&partner| name(partner)).collect();
                if partners.len() > named.len() {
                    named.push(format!("{} more", partners.len() - named.len()));
                }
                let limit = if told_apart {
                    " to the precision of the solver; centre or rescale the covariate to keep it"
                } else {
                    ""
                };
                format!("{} is reproduced by {}{limit}", name(column), named.join(", "))
            };
            // Which of two columns told apart yields changes the predictor by nothing a step
            // resolves, so neither the tie nor the lone block is refused.
            let tie = partners.iter().copied().find(|&partner| {
                !told_apart && block_of[partner] != block && priority[partner] == priority[column]
            });
            if let Some(partner) = tie {
                refusals.push(format!(
                    "{reason}, and blocks '{}' and '{}' have the same gauge priority {}: absorb \
                     the shared direction into one of them, or reparameterize one with a \
                     sum-to-zero or orthogonality constraint",
                    specs[block].name, specs[block_of[partner]].name, priority[column]
                ));
            } else if !told_apart
                && self.outputs == 1
                // With fewer rows than columns, some block is redundant whatever
                // the model says (#1388).
                && self.observations >= width
                && partners.iter().all(|&other| block_of[other] == block)
            {
                refusals.push(format!(
                    "{reason}, inside block '{}' alone: remove the column or reparameterize the \
                     block",
                    specs[block].name
                ));
            }
            dropped.push((
                column,
                DroppedColumn {
                    block: specs[block].name.clone(),
                    column: column - self.offsets[block],
                    reason,
                },
            ));
        }
        dropped.sort_by_key(|&(column, _)| column);
        near_copies.sort_unstable();
        let (yielding, dropped_columns): (Vec<usize>, Vec<DroppedColumn>) =
            dropped.into_iter().unzip();
        let blocks = specs
            .iter()
            .enumerate()
            .map(|(block, spec)| {
                let original_dim = spec.design.ncols();
                let yielded = yielding.iter().filter(|&&column| block_of[column] == block).count();
                BlockIdentity {
                    block_name: spec.name.clone(),
                    original_dim,
                    effective_dim: original_dim - yielded,
                }
            })
            .collect();
        let detail = if !refusals.is_empty() {
            format!("FATAL: {}", refusals.join("; "))
        } else if yielding.is_empty() {
            "every column is identified".to_string()
        } else {
            let reasons: Vec<&str> =
                dropped_columns.iter().map(|dropped| dropped.reason.as_str()).collect();
            format!("redundant columns yield: {}", reasons.join("; "))
        };
        let summary = format!(
            "identifiability audit: {} block(s), {} output(s), rank {} of {width} columns; {detail}",
            specs.len(),
            self.outputs,
            width - yielding.len(),
        );
        Ok(Verdict {
            audit: IdentifiabilityAudit {
                blocks,
                dropped_columns,
                fatal: !refusals.is_empty(),
                summary,
            },
            yielding,
            told_apart: near_copies,
        })
    }
}

/// Audit `specs` with every callback linearized at its own origin.
pub fn audit_identifiability(
    specs: &[ParameterBlockSpec],
) -> Result<IdentifiabilityAudit, CustomFamilyError> {
    let origin = FamilyLinearizationState {
        beta: &[],
        family_scalars: None,
        probit_frailty_scale: 1.0,
    };
    Ok(Information::assemble(specs, &[], &origin)?.verdict(specs)?.audit)
}

/// The singular value below which a direction is lost in the curvature, whose
/// eigenvalues `σ²` are resolved to `√p·ε` of the largest.
fn solver_limit(data: &FactorRankPartition) -> f64 {
    let largest = data.singular_values.first().copied().unwrap_or(0.0);
    let resolved = (data.singular_values.len() as f64).sqrt() * f64::EPSILON;
    data.band.max(largest * resolved.sqrt())
}

fn undecided(error: impl std::fmt::Display) -> CustomFamilyError {
    CustomFamilyError::NumericalFailure {
        reason: format!("identifiability audit: {error}"),
    }
}

fn output_count(spec: &ParameterBlockSpec) -> usize {
    spec.jacobian_callback.as_ref().map_or(1, |callback| callback.n_outputs())
}

fn locate(offsets: &[usize], column: usize) -> (usize, usize) {
    let block = offsets.partition_point(|&start| start <= column) - 1;
    (block, column - offsets[block])
}

/// One block's effective Jacobian on `rows`, channel-major. A block with fewer
/// observations than the joint design contributes the rows it has.
fn block_rows(
    spec: &ParameterBlockSpec,
    state: &FamilyLinearizationState<'_>,
    rows: Range<usize>,
) -> Result<Array2<f64>, CustomFamilyError> {
    let observations = spec.design.nrows();
    let rows = rows.start.min(observations)..rows.end.min(observations);
    let expected = (output_count(spec) * rows.len(), spec.design.ncols());
    let values = match &spec.jacobian_callback {
        Some(callback) => callback.effective_jacobian_rows(state, rows),
        None => {
            let mut values = Array2::<f64>::zeros(expected);
            spec.design
                .row_chunk_into(rows, values.view_mut())
                .map(|()| values)
                .map_err(|error| error.to_string())
        }
    }
    .map_err(|reason| CustomFamilyError::DimensionMismatch {
        reason: format!(
            "could not evaluate the effective Jacobian of block '{}': {reason}",
            spec.name
        ),
    })?;
    if values.dim() != expected {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "the effective Jacobian of block '{}' is {:?}, expected {expected:?}",
                spec.name,
                values.dim()
            ),
        });
    }
    Ok(values)
}

/// Column-reduce the null basis `relations` until column `t` reads as "column
/// `solved[t]` is a combination of the columns that stay", and return `solved`.
///
/// Every pivot comes from the lowest priority with a weight beyond its `reach`, so
/// the columns that stay have the highest priorities any identified set can have.
/// Within a priority the largest weight yields, and the later column on a tie.
fn solve_for_lowest_priority(
    relations: &mut Array2<f64>,
    priority: &[u8],
    reach: ArrayView1<'_, f64>,
) -> Vec<usize> {
    let nullity = relations.ncols();
    let mut tiers = priority.to_vec();
    tiers.sort_unstable();
    tiers.dedup();
    let mut solved = Vec::with_capacity(nullity);
    for step in 0..nullity {
        for mut relation in relations.slice_mut(s![.., step..]).columns_mut() {
            let norm = relation.dot(&relation).sqrt();
            relation /= norm;
        }
        let mut pivot = (0.0_f64, 0, step);
        // Without a weight beyond its reach, the largest of all yields.
        for tier in tiers.iter().copied().map(Some).chain([None]) {
            for row in (0..priority.len()).rev() {
                let floor = match tier {
                    Some(tier) if tier != priority[row] => continue,
                    Some(_) => reach[row],
                    None => 0.0,
                };
                for column in step..nullity {
                    let weight = relations[[row, column]].abs();
                    if weight > floor && weight > pivot.0 * (1.0 + f64::EPSILON.sqrt()) {
                        pivot = (weight, row, column);
                    }
                }
            }
            if pivot.0 > 0.0 {
                break;
            }
        }
        let (_, row, column) = pivot;
        for other in 0..priority.len() {
            relations.swap([other, step], [other, column]);
        }
        let leading = relations[[row, step]];
        relations.column_mut(step).mapv_inplace(|weight| weight / leading);
        let relation = relations.column(step).to_owned();
        for other in (0..nullity).filter(|&other| other != step) {
            let weight = relations[[row, other]];
            relations.column_mut(other).scaled_add(-weight, &relation);
            relations[[row, other]] = 0.0;
        }
        solved.push(row);
    }
    solved
}

/// The columns that reproduce `column` in its solved `relation`, largest first.
fn partners(
    relation: ArrayView1<'_, f64>,
    column: usize,
    floor: impl Fn(usize) -> f64,
) -> Vec<usize> {
    let largest = relation.iter().fold(0.0_f64, |size, weight| size.max(weight.abs()));
    let mut partners: Vec<usize> = (0..relation.len())
        .filter(|&other| other != column && relation[other].abs() > floor(other) * largest)
        .collect();
    partners.sort_by(|&a, &b| relation[b].abs().total_cmp(&relation[a].abs()));
    partners
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_problem::test_support::{spec_from_dense, spec_from_dense_with_priority};
    use gam_problem::{AdditiveBlockJacobian, PenaltyMatrix};
    use ndarray::array;
    use std::sync::Arc;

    /// Legendre polynomials on a uniform grid: mutually near-orthogonal, so the
    /// only redundancy in a fixture is the one it seeds.
    fn legendre(rows: usize, degrees: &[usize]) -> Array2<f64> {
        let x = Array1::linspace(-1.0, 1.0, rows);
        let mut table = vec![Array1::ones(rows), x.clone()];
        for degree in 2..=degrees.iter().copied().max().unwrap_or(0) {
            let d = degree as f64;
            let next = ((2.0 * d - 1.0) * &x * &table[degree - 1]
                - (d - 1.0) * &table[degree - 2])
                / d;
            table.push(next);
        }
        Array2::from_shape_fn((rows, degrees.len()), |(row, column)| table[degrees[column]][row])
    }

    fn penalized(design: Array2<f64>, penalties: &[Array2<f64>]) -> ParameterBlockSpec {
        let mut spec = spec_from_dense("block", design);
        spec.penalties = penalties.iter().cloned().map(PenaltyMatrix::Dense).collect();
        spec
    }

    fn kept(audit: &IdentifiabilityAudit) -> usize {
        audit.blocks.iter().map(|block| block.effective_dim).sum()
    }

    fn drops(audit: &IdentifiabilityAudit) -> Vec<(&str, usize)> {
        audit
            .dropped_columns
            .iter()
            .map(|dropped| (dropped.block.as_str(), dropped.column))
            .collect()
    }

    fn assert_clean(specs: &[ParameterBlockSpec]) {
        let audit = audit_identifiability(specs).expect("audit");
        assert!(!audit.fatal && audit.dropped_columns.is_empty(), "{}", audit.summary);
    }

    #[test]
    fn independent_columns_are_all_kept() {
        assert_clean(&[
            spec_from_dense("parametric", legendre(1024, &[0, 1])),
            spec_from_dense("a", legendre(1024, &[2, 3, 4, 5, 6, 7, 8, 9])),
            spec_from_dense("b", legendre(1024, &[10, 11, 12, 13, 14, 15, 16, 17, 18, 19])),
        ]);
    }

    /// Correlation is not redundancy. At any priority, blocks whose columns are
    /// 0.99 correlated carry curvature that every factorization resolves.
    #[test]
    fn strongly_correlated_blocks_are_not_aliases() {
        let base = legendre(256, &[1, 2]);
        let near = &base.column(0) + &(0.2 * &base.column(1));
        assert_clean(&[
            spec_from_dense("x", base.slice(s![.., ..1]).to_owned()),
            spec_from_dense("near_x", near.insert_axis(Axis(1))),
        ]);
    }

    /// A calendar year and its square differ by three parts in a million of
    /// their size. Every row still tells them apart, on one output or two, and in
    /// a Gram matrix they do not differ.
    #[test]
    fn a_year_and_its_square_are_both_kept() {
        let mut state = 7_u64;
        let rows = ROW_CHUNK + 904;
        let design = Array2::from_shape_fn((rows, 40), |(row, column)| {
            let year = 2000.0 + 20.0 * row as f64 / rows as f64;
            match column {
                0 => 1.0,
                1 => year,
                2 => year * year,
                _ => gam_linalg::utils::splitmix64(&mut state) as f64 / u64::MAX as f64 - 0.5,
            }
        });
        for outputs in [1, 2] {
            let mut spec = spec_from_dense("year", design.clone());
            spec.jacobian_callback = Some(Arc::new(AdditiveBlockJacobian {
                design: Arc::new(design.clone()),
                own_output: 0,
                n_family_outputs: outputs,
            }));
            assert_clean(&[spec]);
        }
    }

    /// The rows tell the cube of a calendar year from the lower powers, and the
    /// curvature does not. One of the four columns yields under its name, and the
    /// centred covariate keeps all of them.
    #[test]
    fn a_direction_below_the_solver_s_resolution_yields_by_name() {
        let powers = |origin: f64| {
            Array2::from_shape_fn((1000, 4), |(row, power)| {
                (2000.0 + 0.02 * row as f64 - origin).powi(power as i32)
            })
        };
        let audit = audit_identifiability(&[spec_from_dense("year", powers(0.0))]).expect("audit");
        assert!(!audit.fatal, "{}", audit.summary);
        assert_eq!(kept(&audit), 3, "{}", audit.summary);
        assert!(audit.summary.contains("centre or rescale"), "{}", audit.summary);
        assert_clean(&[spec_from_dense("year", powers(2010.0))]);
    }

    /// A column and its single-precision copy differ below the solver's limit, and
    /// any other column leans into that relation by as much. One of the two yields.
    #[test]
    fn a_near_copy_does_not_cost_an_unrelated_column() {
        let x = legendre(300, &[0, 1, 5]);
        let single = x.column(1).mapv(|value| f64::from(value as f32));
        let curve = ndarray::stack![Axis(1), x.column(0), x.column(1), single];
        let audit = audit_identifiability(&[
            spec_from_dense_with_priority("curve", curve, 150),
            spec_from_dense_with_priority("other", x.slice(s![.., 2..]).to_owned(), 120),
        ])
        .expect("audit");
        assert!(!audit.fatal, "{}", audit.summary);
        assert!(matches!(drops(&audit)[..], [("curve", 1 | 2)]), "{}", audit.summary);
        assert!(!audit.summary.contains("'other'"), "{}", audit.summary);
    }

    /// Two nearly equal columns lean into the relation of an exact alias beside
    /// them. Neither is part of it, whatever their priority.
    #[test]
    fn a_nearly_redundant_column_does_not_yield_for_an_exact_alias() {
        let x = legendre(500, &[1, 2, 3]);
        for closeness in [1e-3, 1e-5, 1e-7, 6e-8] {
            let near = &x.column(1) + &(closeness * &x.column(2));
            let pair = ndarray::stack![Axis(1), x.column(1), near];
            let audit = audit_identifiability(&[
                spec_from_dense_with_priority("owner", x.slice(s![.., ..1]).to_owned(), 200),
                spec_from_dense_with_priority("copy", x.slice(s![.., ..1]).to_owned(), 150),
                spec_from_dense_with_priority("pair", pair, 60),
            ])
            .expect("audit");
            assert_eq!(drops(&audit), vec![("copy", 0)], "{closeness:e}: {}", audit.summary);
            assert!(!audit.fatal, "{closeness:e}: {}", audit.summary);
        }
    }

    /// The nearly equal columns' own weights are uncertain by about a half, and the exact alias's
    /// by nothing. So its lowest priority yields, however small its weight is.
    #[test]
    fn a_small_weight_in_an_exact_alias_counts_beside_a_near_copy() {
        let x = legendre(500, &[1, 2, 3, 4]);
        let near = &x.column(1) + &(6e-8_f64 * &x.column(2));
        let sum = &x.column(0) + &(0.02_f64 * &x.column(3));
        let audit = audit_identifiability(&[
            spec_from_dense_with_priority("owner", x.slice(s![.., ..1]).to_owned(), 200),
            spec_from_dense_with_priority("sum", sum.insert_axis(Axis(1)), 150),
            spec_from_dense_with_priority("third", x.slice(s![.., 3..]).to_owned(), 100),
            spec_from_dense_with_priority("pair", ndarray::stack![Axis(1), x.column(1), near], 60),
        ])
        .expect("audit");
        assert_eq!(drops(&audit), vec![("third", 0)], "{}", audit.summary);
        assert!(!audit.fatal, "{}", audit.summary);
    }

    #[test]
    fn an_alias_between_blocks_of_equal_priority_refuses() {
        let x = legendre(64, &[0, 1, 2, 3]);
        let combine = |weights: &[[f64; 4]]| {
            let weights = Array2::from_shape_fn((4, weights.len()), |(i, j)| weights[j][i]);
            x.dot(&weights)
        };
        let intercept = [1.0, 0.0, 0.0, 0.0];
        let linear = [0.0, 1.0, 0.0, 0.0];
        let quadratic = [0.0, 0.0, 1.0, 0.0];
        let cubic = [0.0, 0.0, 0.0, 1.0];
        for (blocks, rank) in [
            (vec![vec![intercept], vec![intercept, quadratic, cubic]], 3),
            (vec![vec![linear, quadratic], vec![linear, cubic]], 3),
            (vec![vec![intercept], vec![[1.0, 0.5, 0.0, 0.0]], vec![[1.0, -0.5, 0.0, 0.0]]], 2),
        ] {
            let specs: Vec<_> = blocks
                .iter()
                .enumerate()
                .map(|(block, columns)| spec_from_dense(&format!("block_{block}"), combine(columns)))
                .collect();
            let audit = audit_identifiability(&specs).expect("audit");
            assert!(audit.fatal, "{}", audit.summary);
            assert_eq!(kept(&audit), rank, "{}", audit.summary);
            for spec in &specs {
                assert!(audit.summary.contains(&spec.name), "{}", audit.summary);
            }
            assert!(audit.summary.contains("reparameterize"), "{}", audit.summary);
        }
    }

    /// Priorities decide a redundancy, also one that no pair of columns shows.
    #[test]
    fn the_lowest_priority_block_in_a_relation_yields() {
        let x = legendre(64, &[0, 1]);
        let (one, linear) = (x.slice(s![.., ..1]).to_owned(), x.slice(s![.., 1..]).to_owned());
        let sum = &one + &linear;
        for (priorities, expected) in [([200, 150, 100], "sum"), ([200, 100, 150], "linear")] {
            let audit = audit_identifiability(&[
                spec_from_dense_with_priority("one", one.clone(), priorities[0]),
                spec_from_dense_with_priority("linear", linear.clone(), priorities[1]),
                spec_from_dense_with_priority("sum", sum.clone(), priorities[2]),
            ])
            .expect("audit");
            assert!(!audit.fatal, "{}", audit.summary);
            assert_eq!(drops(&audit), vec![(expected, 0)], "{}", audit.summary);
        }
    }

    /// Among equals the later column yields, and only the seeded one.
    #[test]
    fn one_seeded_alias_costs_one_column() {
        let audit = audit_identifiability(&[
            spec_from_dense("parametric", legendre(1024, &[0, 1])),
            spec_from_dense("a", legendre(1024, &[2, 3, 4, 5, 6, 7, 8, 9])),
            spec_from_dense("b", legendre(1024, &[10, 11, 12, 13, 14, 15])),
            spec_from_dense("alias", legendre(1024, &[1, 16, 17, 18])),
        ])
        .expect("audit");
        assert_eq!(drops(&audit), vec![("alias", 0)], "{}", audit.summary);
        assert_eq!(kept(&audit), 19);
        assert!(audit.fatal);
    }

    /// No other block can own a duplicate inside one block, so priorities do not
    /// settle it (#2070).
    #[test]
    fn a_duplicate_inside_one_block_refuses_2070() {
        let audit = audit_identifiability(&[
            spec_from_dense_with_priority("spatial", legendre(128, &[2, 3, 2]), 200),
            spec_from_dense_with_priority("parametric", legendre(128, &[0, 1]), 80),
        ])
        .expect("audit");
        assert_eq!(drops(&audit), vec![("spatial", 2)], "{}", audit.summary);
        assert_eq!(kept(&audit), 4);
        assert!(audit.fatal, "{}", audit.summary);
    }

    /// Too few rows make any model redundant, which is no mistake in it (#1388).
    #[test]
    fn fewer_rows_than_columns_reduce_without_refusing_1388() {
        let audit = audit_identifiability(&[
            spec_from_dense_with_priority("anchor", legendre(8, &[0]), 200),
            spec_from_dense_with_priority("wide", legendre(8, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), 100),
        ])
        .expect("audit");
        assert!(!audit.fatal, "{}", audit.summary);
        assert_eq!((kept(&audit), audit.blocks[0].effective_dim), (8, 1), "{}", audit.summary);
    }

    /// Two blocks with one design are aliases on a shared predictor and
    /// independent on separate ones.
    #[test]
    fn predictor_channels_separate_equal_designs() {
        let design = legendre(64, &[0, 1, 2]);
        for (second_output, clean) in [(1, true), (0, false)] {
            let specs: Vec<_> = [0, second_output]
                .into_iter()
                .enumerate()
                .map(|(block, own_output)| {
                    let mut spec = spec_from_dense(&format!("block_{block}"), design.clone());
                    spec.jacobian_callback = Some(Arc::new(AdditiveBlockJacobian {
                        design: Arc::new(design.clone()),
                        own_output,
                        n_family_outputs: 2,
                    }));
                    spec
                })
                .collect();
            let audit = audit_identifiability(&specs).expect("audit");
            assert_eq!(!audit.fatal, clean, "{}", audit.summary);
            assert_eq!(kept(&audit), if clean { 6 } else { 3 });
        }
    }

    /// Location-scale predictors often repeat a covariate inside one block. The
    /// block keeps one copy, and the fit goes on.
    #[test]
    fn a_multi_output_block_absorbs_its_own_duplicates() {
        let wave = |scale: f64, columns: usize| {
            Array2::from_shape_fn((64, columns), |(row, _)| (scale * row as f64).cos())
        };
        let specs: Vec<_> = [wave(0.9, 1), wave(0.4, 4)]
            .into_iter()
            .enumerate()
            .map(|(own_output, design)| {
                let mut spec = spec_from_dense(&format!("block_{own_output}"), design.clone());
                spec.jacobian_callback = Some(Arc::new(AdditiveBlockJacobian {
                    design: Arc::new(design),
                    own_output,
                    n_family_outputs: 2,
                }));
                spec
            })
            .collect();
        let audit = audit_identifiability(&specs).expect("audit");
        assert!(!audit.fatal, "{}", audit.summary);
        assert_eq!(audit.blocks[1].effective_dim, 1, "{}", audit.summary);
        assert_eq!(kept(&audit), 2);
    }

    /// A null direction of the data counts as identified exactly when some
    /// penalty curves it, also when each coefficient on its own is penalized.
    #[test]
    fn penalties_identify_what_the_data_do_not() {
        let coupled = array![[1.0, 1.0], [1.0, 1.0]];
        let no_data = Array2::<f64>::zeros((4, 2));
        assert!(audit_identifiability(&[penalized(no_data.clone(), &[coupled])]).unwrap().fatal);
        assert_clean(&[penalized(no_data, &[Array2::eye(2)])]);
        for unit in [1e-6, 1.0, 1e6] {
            // One data direction in three columns: a rank-one penalty cannot
            // cover the other two.
            let design = Array2::from_shape_fn((8, 3), |(row, column)| {
                (row + 1) as f64 * if column == 0 { 2.0 * unit } else { 1.0 }
            });
            let ones = Array2::from_elem((3, 3), 1.0);
            let audit = audit_identifiability(&[penalized(design.clone(), &[ones])]).unwrap();
            assert!(audit.fatal, "unit {unit:e}: {}", audit.summary);
            assert_eq!(kept(&audit), 2, "unit {unit:e}: {}", audit.summary);
            assert_clean(&[penalized(design, &[Array2::eye(3)])]);
        }
        // `2·ramp` in the second block copies a column of the first, and only a
        // penalty that touches that direction counts.
        let ramp = Array2::from_shape_fn((32, 1), |(row, _)| (row + 1) as f64);
        let first = Array2::from_shape_fn((32, 2), |(row, column)| [1.0, ramp[[row, 0]]][column]);
        for (on_first, on_second, covered) in [
            (array![[0.0, 0.0], [0.0, 4.0]], 1.0, true),
            (array![[1.0, 0.0], [0.0, 0.0]], 0.0, false),
        ] {
            let mut second = penalized(2.0 * &ramp, &[Array2::from_elem((1, 1), on_second)]);
            second.name = "second".to_string();
            let audit = audit_identifiability(&[penalized(first.clone(), &[on_first]), second])
                .expect("audit");
            assert_eq!(!audit.fatal, covered, "{}", audit.summary);
        }
    }

    /// Re-expressing covariates in other units changes no verdict: a large
    /// column must not hide a weak but real direction (#1561).
    #[test]
    fn verdicts_do_not_depend_on_column_units() {
        let t = Array1::linspace(-1.0, 1.0, 40);
        for units in [[1.0; 3], [1e8, 1.0, 1.0], [1e-6, 1.0, 1e3], [1e-150, 1.0, 1e150]] {
            let design = |third: &dyn Fn(usize) -> f64| {
                Array2::from_shape_fn((40, 3), |(row, column)| {
                    units[column] * [t[row], 1.0, third(row)][column]
                })
            };
            let weak = design(&|row| if row % 2 == 0 { 1.05 } else { 0.95 });
            assert_clean(&[spec_from_dense("time", weak)]);
            let aliased = design(&|_| 1.0);
            let audit = audit_identifiability(&[spec_from_dense("time", aliased.clone())]).unwrap();
            assert!(audit.fatal, "{units:?}: {}", audit.summary);
            assert_eq!(kept(&audit), 2, "{units:?}: {}", audit.summary);
            let ridge = Array2::from_shape_fn((3, 3), |(i, j)| {
                if i == j { units[i] * units[j] } else { 0.0 }
            });
            assert_clean(&[penalized(aliased, &[ridge])]);
        }
    }

    /// The units of each penalty are arbitrary, and neither may erase the data
    /// direction or the smaller penalty.
    #[test]
    fn verdicts_do_not_depend_on_penalty_units() {
        let mut design = Array2::<f64>::zeros((32, 3));
        design.column_mut(0).fill(1.0);
        for (first, second) in [(1.0, 1.0), (1e30, 1e-30), (1e-30, 1e30)] {
            let first = Array2::from_diag(&array![0.0, first, 0.0]);
            let second = Array2::from_diag(&array![0.0, 0.0, second]);
            let covered = penalized(design.clone(), &[first.clone(), second]);
            assert_clean(&[covered.clone()]);
            let canonical =
                crate::identifiability::canonical::canonicalize_for_identifiability_with_operating_scalars(
                    &[covered],
                    &[gam_problem::CoefficientCoordinate::Spanning],
                    None,
                    &[],
                )
                .expect("every direction is identified");
            assert_eq!(canonical.reduced_specs[0].design.ncols(), 3);
            let audit = audit_identifiability(&[penalized(design.clone(), &[first])]).unwrap();
            assert!(audit.fatal);
            assert_eq!(drops(&audit), vec![("block", 2)], "{}", audit.summary);
        }
    }

    /// Chunks only bound memory: a design longer than one gives the verdict of
    /// its rows, with a shorter block absent from the rest.
    #[test]
    fn rows_past_the_first_chunk_count() {
        let rows = ROW_CHUNK + 17;
        let mut late = Array2::<f64>::ones((rows, 1));
        late[[rows - 1, 0]] = 2.0;
        assert_clean(&[
            spec_from_dense("one", Array2::ones((rows, 1))),
            spec_from_dense("late", late),
            spec_from_dense("short", Array2::ones((100, 1))),
        ]);
    }

    #[test]
    fn unusable_inputs_are_refused_with_their_block() {
        for value in [f64::NAN, f64::INFINITY, f64::MAX] {
            let mut design = Array2::<f64>::eye(2);
            design[[0, 0]] = value;
            let error = audit_identifiability(&[penalized(design, &[])]).expect_err("design");
            assert!(matches!(error, CustomFamilyError::NumericalFailure { .. }), "{error}");
            assert!(error.to_string().contains("'block'"), "{error}");
        }
        let mut penalty = Array2::<f64>::eye(2);
        penalty[[0, 1]] = f64::NAN;
        let error = audit_identifiability(&[penalized(Array2::eye(2), &[penalty])]);
        assert!(matches!(error, Err(CustomFamilyError::NumericalFailure { .. })), "{error:?}");
        let error = audit_identifiability(&[penalized(Array2::eye(2), &[Array2::eye(3)])]);
        assert!(matches!(error, Err(CustomFamilyError::DimensionMismatch { .. })), "{error:?}");
    }
}
