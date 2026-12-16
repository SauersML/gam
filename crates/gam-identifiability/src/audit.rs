//! Which coefficient directions the data and the penalties identify.
//!
//! The solver factors `JᵀJ`-type information plus penalties, so a direction is
//! identified exactly when that matrix, at unit scale, carries curvature there
//! that its own formation resolves. [`Information`] is that matrix, streamed
//! once from the blocks' effective Jacobians, and every verdict is read off its
//! spectrum: the rank, the columns that yield, and whether to refuse.
//!
//! For a null vector `v`, `β` and `β + t·v` give every row the same predictor
//! and every penalty the same value. Fixing any one coefficient in `v`'s support
//! at zero is therefore an exact section of the same model, and a block's
//! `gauge_priority` only decides which coefficient that is. A null vector that
//! ties two blocks of equal priority has no such decision and refuses the fit.

use std::ops::Range;

use faer::Side;
use gam_linalg::decision::equilibrate_gram;
use gam_linalg::faer_ndarray::{FaerEigh, fast_ata};
use gam_linalg::roundoff::{resolved_eigenvalue_band, weighted_gram_assembly_band};
use gam_problem::{CustomFamilyError, FamilyLinearizationState, ParameterBlockSpec};
use ndarray::{Array1, Array2, ArrayView1, Axis, s};
use rayon::iter::{IntoParallelIterator, ParallelIterator};

pub use gam_problem::{BlockIdentity, DroppedColumn, IdentifiabilityAudit};

/// Observations assembled at a time.
const ROW_CHUNK: usize = 4096;

/// Roundings behind one summand of an information entry: the product, two
/// equilibrations of two operations each, and the penalty's addition.
const FORMATION_ROUNDINGS: usize = 6;

/// The joint penalized information at unit scale, with a unit diagonal except
/// where a column has neither data nor penalty.
///
/// Each penalty is scaled to unit size in the coordinates where every live
/// Jacobian column has unit norm, so no verdict depends on the units of a
/// covariate or of a penalty.
pub(crate) struct Information {
    matrix: Array2<f64>,
    /// First joint column of each block, then the joint width.
    offsets: Vec<usize>,
    observations: usize,
    /// Predictor channels per observation.
    outputs: usize,
    /// Additions behind one entry of `matrix`.
    terms: usize,
    /// Columns that no row of the effective Jacobian reads.
    pub(crate) dead: Vec<bool>,
}

pub(crate) struct Verdict {
    pub(crate) audit: IdentifiabilityAudit,
    /// Joint columns that yield, ascending.
    pub(crate) yielding: Vec<usize>,
}

impl Information {
    /// `state.beta` is the joint coefficient vector, or empty for callbacks that
    /// linearize at their own origin.
    pub(crate) fn assemble(
        specs: &[ParameterBlockSpec],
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
        let mut gram = Array2::<f64>::zeros((width, width));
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
            let mut joint = Array2::<f64>::zeros((outputs * rows.len(), width));
            for (block, values) in blocks.iter().enumerate() {
                let channels = output_count(&specs[block]);
                let local = values.nrows() / channels;
                for channel in 0..channels {
                    let top = channel * rows.len();
                    joint
                        .slice_mut(s![top..top + local, offsets[block]..offsets[block + 1]])
                        .assign(&values.slice(s![channel * local..(channel + 1) * local, ..]));
                }
            }
            gram += &fast_ata(&joint);
        }
        if let Some(column) = gram.diag().iter().position(|energy| !energy.is_finite()) {
            let (block, local) = locate(&offsets, column);
            return Err(CustomFamilyError::NumericalFailure {
                reason: format!(
                    "identifiability audit: effective Jacobian column {local} of block '{}' has \
                     no finite norm",
                    specs[block].name
                ),
            });
        }
        let dead = gram.diag().iter().map(|&energy| energy == 0.0).collect();
        let (mut matrix, scale) = equilibrate_gram(&gram);
        for (block, spec) in specs.iter().enumerate() {
            let columns = offsets[block]..offsets[block + 1];
            for (index, penalty) in spec.penalties.iter().enumerate() {
                let dense = penalty.as_dense_cow();
                if dense.dim() != (columns.len(), columns.len()) {
                    return Err(CustomFamilyError::DimensionMismatch {
                        reason: format!(
                            "identifiability audit: penalty {index} of block '{}' is {:?}, the \
                             block has {} columns",
                            spec.name,
                            dense.dim(),
                            columns.len()
                        ),
                    });
                }
                let scaled = Array2::from_shape_fn(dense.dim(), |(i, j)| {
                    0.5 * (dense[[i, j]] + dense[[j, i]])
                        / (scale[columns.start + i] * scale[columns.start + j])
                });
                if scaled.iter().any(|value| !value.is_finite()) {
                    return Err(CustomFamilyError::NumericalFailure {
                        reason: format!(
                            "identifiability audit: penalty {index} of block '{}' is not finite",
                            spec.name
                        ),
                    });
                }
                let largest = scaled.iter().fold(0.0_f64, |size, value| size.max(value.abs()));
                if largest > 0.0 {
                    let mut target = matrix.slice_mut(s![columns.clone(), columns.clone()]);
                    target += &(scaled / largest);
                }
            }
        }
        Ok(Self {
            matrix: equilibrate_gram(&matrix).0,
            offsets,
            observations,
            outputs,
            terms: outputs * observations.min(ROW_CHUNK) + observations.div_ceil(ROW_CHUNK),
            dead,
        })
    }

    pub(crate) fn width(&self) -> usize {
        self.matrix.ncols()
    }

    /// The eigensystem of `matrix` and the band an eigenvalue must exceed to be
    /// resolved from zero.
    fn spectrum(
        &self,
        matrix: &Array2<f64>,
    ) -> Result<(Array1<f64>, Array2<f64>, f64), CustomFamilyError> {
        if matrix.is_empty() {
            return Ok((Array1::zeros(0), Array2::zeros((0, 0)), 0.0));
        }
        let (values, vectors) =
            matrix
                .eigh(Side::Lower)
                .map_err(|error| CustomFamilyError::NumericalFailure {
                    reason: format!("identifiability audit: information spectrum: {error}"),
                })?;
        let assembly =
            weighted_gram_assembly_band(self.terms, FORMATION_ROUNDINGS, matrix.diag().sum());
        let band = resolved_eigenvalue_band(&values.to_vec(), assembly);
        Ok((values, vectors, band))
    }

    /// Identified directions among `columns` alone.
    pub(crate) fn rank_of(&self, columns: &[usize]) -> Result<usize, CustomFamilyError> {
        let block = self.matrix.select(Axis(0), columns).select(Axis(1), columns);
        let (values, _, band) = self.spectrum(&block)?;
        Ok(values.iter().filter(|&&value| value > band).count())
    }

    /// Which columns yield, and whether the model decides that.
    pub(crate) fn verdict(
        &self,
        specs: &[ParameterBlockSpec],
    ) -> Result<Verdict, CustomFamilyError> {
        let width = self.width();
        let (values, vectors, band) = self.spectrum(&self.matrix)?;
        let null: Vec<usize> = (0..width).filter(|&index| values[index] <= band).collect();
        let mut relations = vectors.select(Axis(1), &null);
        let block_of: Vec<usize> = (0..width).map(|column| locate(&self.offsets, column).0).collect();
        let priority: Vec<u8> =
            block_of.iter().map(|&block| specs[block].gauge_priority).collect();
        // Without a column that enters a relation with weight `t`, the remaining
        // columns have curvature of order `t²` along it. So `t` counts exactly
        // when that curvature would be resolved.
        let resolution = band.sqrt();
        let solved = solve_for_lowest_priority(&mut relations, &priority, resolution);

        let name = |column: usize| {
            let block = block_of[column];
            format!("'{}'[{}]", specs[block].name, column - self.offsets[block])
        };
        let mut dropped: Vec<(usize, DroppedColumn)> = Vec::with_capacity(solved.len());
        let mut refusals: Vec<String> = Vec::new();
        for (index, &column) in solved.iter().enumerate() {
            let relation = relations.column(index);
            let partners = partners(relation, column, resolution);
            let block = block_of[column];
            let reason = if partners.is_empty() {
                format!("{} moves no predictor and no penalty", name(column))
            } else {
                let mut named: Vec<String> =
                    partners.iter().take(3).map(|&partner| name(partner)).collect();
                if partners.len() > named.len() {
                    named.push(format!("{} more", partners.len() - named.len()));
                }
                format!("{} is reproduced by {}", name(column), named.join(", "))
            };
            let tie = partners.iter().copied().find(|&partner| {
                block_of[partner] != block && priority[partner] == priority[column]
            });
            if let Some(partner) = tie {
                refusals.push(format!(
                    "{reason}, and blocks '{}' and '{}' have the same gauge priority {}: absorb \
                     the shared direction into one of them, or reparameterize one with a \
                     sum-to-zero or orthogonality constraint",
                    specs[block].name, specs[block_of[partner]].name, priority[column]
                ));
            } else if self.outputs == 1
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
    Ok(Information::assemble(specs, &origin)?.verdict(specs)?.audit)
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
/// Every pivot comes from the lowest priority that still enters a relation, so
/// the columns that stay have the highest priorities any identified set can have.
/// Within a priority the largest weight yields, and the later column on a tie.
fn solve_for_lowest_priority(
    relations: &mut Array2<f64>,
    priority: &[u8],
    resolution: f64,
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
        for &tier in &tiers {
            for row in (0..priority.len()).rev().filter(|&row| priority[row] == tier) {
                for column in step..nullity {
                    let weight = relations[[row, column]].abs();
                    if weight > pivot.0 * (1.0 + f64::EPSILON.sqrt()) {
                        pivot = (weight, row, column);
                    }
                }
            }
            if pivot.0 > resolution {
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
fn partners(relation: ArrayView1<'_, f64>, column: usize, resolution: f64) -> Vec<usize> {
    let largest = relation.iter().fold(0.0_f64, |size, weight| size.max(weight.abs()));
    let mut partners: Vec<usize> = (0..relation.len())
        .filter(|&other| other != column && relation[other].abs() > resolution * largest)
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
                crate::canonical::canonicalize_for_identifiability_with_operating_scalars(
                    &[covered],
                    &[gam_problem::CoefficientCoordinate::Spanning],
                    None,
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
