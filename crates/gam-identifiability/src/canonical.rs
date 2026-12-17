//! Reduce block specs to coefficients the model identifies.
//!
//! The fit runs in the reduced coordinates and one [`Gauge`] lifts its result
//! back. A reduction only ever removes columns, so penalties, warm starts and
//! family callbacks restrict exactly. It is refused where the coefficients are
//! themselves model content: then every block keeps its raw width, and the fit
//! regularizes the redundant directions.

use std::sync::Arc;

use gam_linalg::matrix::{CoefficientTransformOperator, DenseDesignMatrix, DesignMatrix};
use gam_problem::{
    BlockEffectiveJacobian, CoefficientCoordinate, CustomFamilyError, FamilyLinearizationState,
    Gauge, GaugeComposedJacobian, JointPenaltySpec, ParameterBlockSpec, PenaltyMatrix,
};
use ndarray::{Array2, Axis};

use crate::audit::{IdentifiabilityAudit, Information};

/// Specs in identified coordinates, and the map back to the raw ones.
#[derive(Debug)]
pub struct CanonicalSpecs {
    pub reduced_specs: Vec<ParameterBlockSpec>,
    pub gauge: Gauge,
    pub audit: IdentifiabilityAudit,
    /// The raw joint columns the fit runs, ascending.
    kept: Vec<usize>,
    /// The raw joint columns that yielded although the rows tell them apart.
    near_copies: Vec<usize>,
}

/// Audit `specs` at the pilot operating point and drop the columns that yield.
///
/// `coordinates[b]` says whether block `b`'s coefficients may be reduced at all
/// (#2748), and `joint_penalties` act on the stacked raw coefficients. Returns
/// [`CustomFamilyError::IdentifiabilityFailure`] when a redundancy has no owner.
pub fn canonicalize_for_identifiability_with_operating_scalars(
    specs: &[ParameterBlockSpec],
    coordinates: &[CoefficientCoordinate],
    operating_scalars: Option<Arc<dyn std::any::Any + Send + Sync>>,
    joint_penalties: &[JointPenaltySpec],
) -> Result<CanonicalSpecs, CustomFamilyError> {
    if coordinates.len() != specs.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "identifiability canonicalisation: {} coefficient-coordinate declaration(s) for \
                 {} parameter block(s)",
                coordinates.len(),
                specs.len()
            ),
        });
    }
    let information = Information::assemble(
        specs,
        joint_penalties,
        &FamilyLinearizationState {
            beta: &[],
            family_scalars: operating_scalars,
            probit_frailty_scale: 1.0,
        },
    )?;
    let verdict = information.verdict(specs)?;
    if verdict.audit.fatal {
        return Err(CustomFamilyError::IdentifiabilityFailure { audit: verdict.audit });
    }

    // A family that reads its own raw-width design cannot be handed fewer
    // coefficients. A callback column with a zero Jacobian is the undeclared
    // form of that: its geometry is not in the callback (#319, #1590).
    let owns_width = |block: usize, column: usize| {
        let spec = &specs[block];
        coordinates[block].is_structural()
            || spec.stacked_design.is_some()
            || spec.jacobian_callback.as_ref().is_some_and(|callback| {
                callback.locks_raw_width_reduction() || information.dead[column]
            })
    };
    let mut start = 0;
    let mut columns = Vec::with_capacity(specs.len());
    for spec in specs {
        columns.push(start..start + spec.design.ncols());
        start += spec.design.ncols();
    }
    let keeps_raw_width = columns.iter().enumerate().any(|(block, range)| {
        verdict
            .yielding
            .iter()
            .any(|column| range.contains(column) && owns_width(block, *column))
    });
    if keeps_raw_width {
        log::debug!(
            "[CANON] a redundant column belongs to a block that owns its width; every block keeps \
             its raw width: {}",
            verdict.audit.summary
        );
    } else if !verdict.told_apart.is_empty() {
        log::warn!("{}", verdict.audit.summary);
    } else if !verdict.yielding.is_empty() {
        log::info!("{}", verdict.audit.summary);
    }

    let mut kept = Vec::with_capacity(start);
    let mut reduced_specs = Vec::with_capacity(specs.len());
    let mut selections = Vec::with_capacity(specs.len());
    for (spec, range) in specs.iter().zip(columns) {
        let local: Vec<usize> = range
            .clone()
            .filter(|column| keeps_raw_width || verdict.yielding.binary_search(column).is_err())
            .map(|column| column - range.start)
            .collect();
        kept.extend(local.iter().map(|column| range.start + column));
        let mut selection = Array2::<f64>::zeros((range.len(), local.len()));
        for (reduced, &raw) in local.iter().enumerate() {
            selection[[raw, reduced]] = 1.0;
        }
        reduced_specs.push(reduce_block(spec, &local, &selection)?);
        selections.push(selection);
    }
    Ok(CanonicalSpecs {
        reduced_specs,
        gauge: Gauge::from_block_transforms(&selections),
        audit: verdict.audit,
        kept,
        near_copies: verdict.told_apart,
    })
}

/// Refuse a fit whose reduction no longer describes the model at its mode.
///
/// The rows must still tell apart as many directions of the columns the fit ran as
/// the pilot identified, and a column that the pilot dropped must have no part outside
/// them: that is a direction the fit never saw. A near copy was dropped for the
/// solver's precision and with a warning, so it may cross that limit at the mode.
pub fn check_converged_identifiability(
    raw_specs: &[ParameterBlockSpec],
    canonical: &CanonicalSpecs,
    joint_penalties: &[JointPenaltySpec],
    mode: &FamilyLinearizationState<'_>,
) -> Result<(), CustomFamilyError> {
    let information = Information::assemble(raw_specs, joint_penalties, mode)?;
    let pilot: usize = canonical.audit.blocks.iter().map(|block| block.effective_dim).sum();
    let dropped: Vec<usize> = (0..information.width())
        .filter(|column| {
            [&canonical.kept, &canonical.near_copies]
                .iter()
                .all(|columns| columns.binary_search(column).is_err())
        })
        .collect();
    let (run, unseen) = information.identified_by(&canonical.kept, &dropped)?;
    if run < pilot || unseen > 0 {
        return Err(CustomFamilyError::Optimization {
            context: "converged identifiability audit",
            reason: format!(
                "the identified directions changed between the pilot and the mode: the pilot \
                 identified {pilot}, and at the mode the {} columns the fit ran identify {run} \
                 and the columns it dropped identify {unseen} more",
                canonical.kept.len()
            ),
        });
    }
    Ok(())
}

fn reduce_block(
    spec: &ParameterBlockSpec,
    kept: &[usize],
    selection: &Array2<f64>,
) -> Result<ParameterBlockSpec, CustomFamilyError> {
    let width = spec.design.ncols();
    if kept.len() == width {
        return Ok(spec.clone());
    }
    if let Some(beta) = spec.initial_beta.as_ref()
        && beta.len() != width
    {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "block '{}' has {width} columns and an initial_beta of length {}",
                spec.name,
                beta.len()
            ),
        });
    }
    Ok(ParameterBlockSpec {
        design: select_columns(&spec.design, kept, selection).map_err(|reason| {
            CustomFamilyError::DimensionMismatch {
                reason: format!("reducing the design of block '{}': {reason}", spec.name),
            }
        })?,
        penalties: spec
            .penalties
            .iter()
            .map(|penalty| pull_back_penalty(penalty, kept))
            .collect(),
        nullspace_dims: pulled_back_nullspace_dims(spec, selection)?,
        initial_beta: spec.initial_beta.as_ref().map(|beta| beta.select(Axis(0), kept)),
        jacobian_callback: spec.jacobian_callback.as_ref().map(|callback| {
            Arc::new(GaugeComposedJacobian::new(
                Arc::clone(callback),
                Arc::new(selection.clone()),
            )) as Arc<dyn BlockEffectiveJacobian>
        }),
        ..spec.clone()
    })
}

fn select_columns(
    raw: &DesignMatrix,
    kept: &[usize],
    selection: &Array2<f64>,
) -> Result<DesignMatrix, String> {
    let inner = match raw {
        DesignMatrix::Dense(dense) => dense.clone(),
        DesignMatrix::Sparse(_) => {
            DenseDesignMatrix::from(raw.try_to_dense_by_chunks("identifiability reduction")?)
        }
    };
    Ok(DesignMatrix::Dense(match inner.as_dense_ref() {
        Some(dense) => DenseDesignMatrix::from(dense.select(Axis(1), kept)),
        // A lazy design stays lazy.
        None => DenseDesignMatrix::from(Arc::new(CoefficientTransformOperator::new(
            inner,
            selection.clone(),
        )?)),
    }))
}

/// `dim(ker S ∩ range T)` for each penalty whose raw nullity is declared (#3023).
fn pulled_back_nullspace_dims(
    spec: &ParameterBlockSpec,
    selection: &Array2<f64>,
) -> Result<Vec<usize>, CustomFamilyError> {
    if spec.nullspace_dims.len() != spec.penalties.len() {
        return Ok(Vec::new());
    }
    spec.penalties
        .iter()
        .zip(&spec.nullspace_dims)
        .enumerate()
        .map(|(index, (penalty, &declared))| {
            gam_problem::pulled_back_declared_nullity(penalty, declared, selection, 0.0).map_err(
                |error| CustomFamilyError::InvalidInput {
                    context: "canonicalize: declared penalty nullity pullback",
                    reason: format!("block '{}' penalty {index}: {error}", spec.name),
                },
            )
        })
        .collect()
}

fn pull_back_penalty(penalty: &PenaltyMatrix, kept: &[usize]) -> PenaltyMatrix {
    let local = penalty.as_dense_cow().select(Axis(0), kept).select(Axis(1), kept);
    let mut reduced = match penalty.full_width_factor() {
        Some(factor) => PenaltyMatrix::Blockwise {
            local,
            factor: Some(Arc::new(factor.select(Axis(1), kept))),
            col_range: 0..kept.len(),
            total_dim: kept.len(),
        },
        None => PenaltyMatrix::Dense(local),
    };
    if let Some(label) = penalty.precision_label() {
        reduced = reduced.with_precision_label(label);
    }
    if let Some(value) = penalty.fixed_log_lambda() {
        reduced = reduced.with_fixed_log_lambda(value);
    }
    reduced
}

#[cfg(test)]
mod tests {
    use super::*;
    use CoefficientCoordinate::{Spanning, Structural};
    use gam_problem::test_support::spec_from_dense_with_priority;
    use ndarray::Array1;

    /// A mean block and a residualized monotone warp that still shares the mean's
    /// first column. Each leaves its first coefficient unpenalized, so no penalty
    /// identifies the shared direction.
    fn mean_and_warp(mean_priority: u8, warp_priority: u8) -> [ParameterBlockSpec; 2] {
        let t = Array1::linspace(-1.0, 1.0, 240);
        let block = |name: &str, columns: &[fn(f64) -> f64], priority: u8| {
            let design =
                Array2::from_shape_fn((240, columns.len()), |(row, column)| columns[column](t[row]));
            let mut penalty = Array2::<f64>::eye(columns.len());
            penalty[[0, 0]] = 0.0;
            let mut spec = spec_from_dense_with_priority(name, design, priority);
            spec.penalties = vec![PenaltyMatrix::Dense(penalty)];
            spec.initial_log_lambdas = Array1::zeros(1);
            spec.nullspace_dims = vec![1];
            spec.initial_beta = Some(Array1::from_shape_fn(columns.len(), |index| index as f64));
            spec
        };
        [
            block("eta", &[|t| t, |_| 1.0, |t| (2.0 * t).sin()], mean_priority),
            block(
                "wiggle",
                &[|t| t, |t| t * t, |t| t * t * t, |t| (3.0 * t).cos()],
                warp_priority,
            ),
        ]
    }

    /// Priority decides which block yields the shared direction, and a structural
    /// coordinate declines for its own block only (#2748).
    #[test]
    fn a_shared_direction_yields_by_priority_unless_structural_2748() {
        for (mean, warp, coordinates, widths) in [
            (100, 80, [Spanning, Spanning], [3, 3]),
            (100, 80, [Spanning, Structural], [3, 4]),
            (80, 100, [Spanning, Structural], [2, 4]),
        ] {
            let canonical = canonicalize_for_identifiability_with_operating_scalars(
                &mean_and_warp(mean, warp),
                &coordinates,
                None,
                &[],
            )
            .expect("an owned redundancy canonicalizes");
            let reduced: Vec<usize> =
                canonical.reduced_specs.iter().map(|spec| spec.design.ncols()).collect();
            assert_eq!(reduced, widths, "mean {mean}, warp {warp}, {coordinates:?}");
            assert_eq!(canonical.gauge.is_identity(), widths == [3, 4]);
        }
    }

    /// Everything a block carries restricts to its kept columns, the declared
    /// nullity as `dim(ker S ∩ range T)` (#3023).
    #[test]
    fn a_reduced_block_restricts_all_it_carries_3023() {
        let specs = mean_and_warp(100, 80);
        let canonical = canonicalize_for_identifiability_with_operating_scalars(
            &specs,
            &[Spanning, Spanning],
            None,
            &[],
        )
        .expect("an owned redundancy canonicalizes");
        let (eta, wiggle) = (&canonical.reduced_specs[0], &canonical.reduced_specs[1]);
        assert_eq!((&eta.nullspace_dims, &wiggle.nullspace_dims), (&vec![1], &vec![0]));
        assert_eq!(wiggle.penalties[0].as_dense_cow().as_ref(), &Array2::<f64>::eye(3));
        assert_eq!(wiggle.initial_beta, Some(ndarray::array![1.0, 2.0, 3.0]));
        let raw = specs[1].design.try_to_dense_by_chunks("raw").unwrap();
        let reduced = wiggle.design.try_to_dense_by_chunks("reduced").unwrap();
        assert_eq!(reduced, raw.select(Axis(1), &[1, 2, 3]));
        let lifted = canonical
            .gauge
            .lift_block_betas(&[Array1::ones(3), ndarray::array![5.0, 6.0, 7.0]]);
        assert_eq!(lifted[1], ndarray::array![0.0, 5.0, 6.0, 7.0]);
    }

    #[test]
    fn a_reduced_penalty_keeps_its_factor() {
        let factor = ndarray::array![[1.0, 2.0, 0.5], [0.0, 1.0, -1.0]];
        let penalty = PenaltyMatrix::Blockwise {
            local: factor.t().dot(&factor),
            factor: Some(Arc::new(factor)),
            col_range: 1..4,
            total_dim: 4,
        }
        .with_precision_label("smooth");
        let kept = [0, 1, 3];
        let reduced = pull_back_penalty(&penalty, &kept);
        let dense = penalty.to_dense().select(Axis(0), &kept).select(Axis(1), &kept);
        assert_eq!(reduced.to_dense(), dense);
        assert_eq!(reduced.precision_label(), Some("smooth"));
        let factor = reduced.full_width_factor().expect("a factor");
        assert_eq!(factor.t().dot(&factor), dense);
    }

    /// A smooth and a grouping factor both reproduce the constant. A family may
    /// state their penalties on the stacked coefficients and none on its blocks.
    #[test]
    fn a_joint_penalty_identifies_what_the_blocks_do_not() {
        let design = Array2::from_shape_fn((60, 4), |(row, column)| match column {
            0 => 1.0,
            1 => row as f64 / 60.0 - 0.5,
            _ => f64::from(row % 2 == column % 2),
        });
        let specs = [spec_from_dense_with_priority("eta", design, 100)];
        let joint = JointPenaltySpec {
            label: None,
            matrix: Array2::from_diag(&ndarray::array![0.0, 0.0, 1.0, 1.0]),
            initial_log_lambda: 0.0,
            nullspace_dim: 2,
            group: None,
        };
        let canonicalize = |joint: &[JointPenaltySpec]| {
            canonicalize_for_identifiability_with_operating_scalars(&specs, &[Spanning], None, joint)
        };
        assert!(matches!(
            canonicalize(&[]),
            Err(CustomFamilyError::IdentifiabilityFailure { .. })
        ));
        assert_eq!(canonicalize(&[joint]).expect("identified").reduced_specs[0].design.ncols(), 4);
    }

    #[test]
    fn a_mismatched_coordinate_list_is_refused_2748() {
        for coordinates in [vec![], vec![Spanning], vec![Spanning; 3]] {
            let error = canonicalize_for_identifiability_with_operating_scalars(
                &mean_and_warp(100, 80),
                &coordinates,
                None,
                &[],
            )
            .expect_err("every block needs one declaration");
            assert!(error.to_string().contains("coefficient-coordinate declaration"), "{error}");
        }
    }
}
