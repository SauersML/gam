//! The check of a family's block specifications, and the curvature it hands to the outer criterion.

use crate::{CustomFamilyError, ParameterBlockSpec};
use ndarray::Array2;
use std::collections::BTreeMap;

/// Check that the blocks are consistent and return the number of penalties of each.
///
/// # Errors
///
/// Every refusal is structural (a duplicate name, a dimension mismatch, a penalty that isn't
/// `p × p`) and so holds at every `θ`. It must stay a typed [`CustomFamilyError`]: a `String`
/// converts to `TrialPointRefused`, and the outer search would try to step away from a block that
/// is wrong everywhere (#2667).
pub fn validate_blockspec_consistency(
    specs: &[ParameterBlockSpec],
) -> Result<Vec<usize>, CustomFamilyError> {
    let mut seen_names = BTreeMap::<String, usize>::new();
    for (b, spec) in specs.iter().enumerate() {
        if let Some(prev) = seen_names.insert(spec.name.clone(), b) {
            return Err(CustomFamilyError::ConstraintViolation {
                reason: format!(
                    "duplicate parameter block name '{}' at indices {prev} and {b}: block names must be unique so coefficient labels resolved by name are unambiguous",
                    spec.name
                ),
            });
        }
    }
    let mut penalty_counts = Vec::with_capacity(specs.len());
    for (b, spec) in specs.iter().enumerate() {
        let n = spec.design.nrows();
        if spec.offset.len() != n {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "block {b} offset length mismatch: got {}, expected {}",
                    spec.offset.len(),
                    n
                ),
            });
        }
        // `solver_design()` and `solver_offset()` must return a matched pair.
        match (&spec.stacked_design, &spec.stacked_offset) {
            (Some(sd), Some(so)) => {
                if sd.nrows() != so.len() {
                    return Err(CustomFamilyError::DimensionMismatch {
                        reason: format!(
                            "block {b} stacked_design/stacked_offset row mismatch: \
                             stacked_design.nrows()={}, stacked_offset.len()={}",
                            sd.nrows(),
                            so.len(),
                        ),
                    });
                }
                if sd.ncols() != spec.design.ncols() {
                    return Err(CustomFamilyError::DimensionMismatch {
                        reason: format!(
                            "block {b} stacked_design column count {} disagrees with \
                             design column count {}",
                            sd.ncols(),
                            spec.design.ncols(),
                        ),
                    });
                }
            }
            (None, None) => {}
            (Some(_), None) | (None, Some(_)) => {
                return Err(CustomFamilyError::ConstraintViolation {
                    reason: format!(
                        "block {b} stacked_design and stacked_offset must be Some together \
                         or both None"
                    ),
                });
            }
        }
        let p = spec.design.ncols();
        if let Some(beta0) = &spec.initial_beta
            && beta0.len() != p
        {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "block {b} initial_beta length mismatch: got {}, expected {p}",
                    beta0.len()
                ),
            });
        }
        if spec.initial_log_lambdas.len() != spec.penalties.len() {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "block {b} initial_log_lambdas length {} does not match penalties {}",
                    spec.initial_log_lambdas.len(),
                    spec.penalties.len()
                ),
            });
        }
        // With another length, the penalty-root assembly would drop the declared nullities and
        // silently detect the rank numerically.
        if !spec.nullspace_dims.is_empty() && spec.nullspace_dims.len() != spec.penalties.len() {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "block {b} nullspace_dims length {} does not match penalties {} \
                     (must be empty or one structural nullity per penalty)",
                    spec.nullspace_dims.len(),
                    spec.penalties.len()
                ),
            });
        }
        for (k, &log_lambda) in spec.initial_log_lambdas.iter().enumerate() {
            if let Err(error) = crate::validate_log_strength(log_lambda) {
                return Err(CustomFamilyError::ConstraintViolation {
                    reason: format!("block {b} initial log-precision {k}: {error}"),
                });
            }
        }
        for (k, s) in spec.penalties.iter().enumerate() {
            let (r, c) = s.shape();
            if r != p || c != p {
                return Err(CustomFamilyError::DimensionMismatch {
                    reason: format!("block {b} penalty {k} must be {p}x{p}, got {r}x{c}"),
                });
            }
            // Checked once here; every later gradient, root and pseudo-logdet relies on it.
            if let Err(reason) = s.validate(p) {
                return Err(CustomFamilyError::ConstraintViolation {
                    reason: format!("block {b} penalty {k}: {reason}"),
                });
            }
        }
        penalty_counts.push(spec.penalties.len());
    }
    Ok(penalty_counts)
}

/// The joint curvature a family supplies for the outer criterion, with its scale.
pub struct ExactNewtonOuterCurvature {
    pub hessian: Array2<f64>,
    pub rho_curvature_scale: f64,
    pub hessian_logdet_correction: f64,
}

#[cfg(test)]
mod validate_blockspec_tests {
    use crate::{CustomFamilyError, ParameterBlockSpec};
    use gam_linalg::matrix::DesignMatrix;
    use ndarray::array;

    fn block(name: &str) -> ParameterBlockSpec {
        ParameterBlockSpec {
            name: name.to_string(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
                [1.0],
                [1.0]
            ])),
            offset: array![0.0, 0.0],
            ..ParameterBlockSpec::defaults()
        }
    }

    /// gam#2667: a specification that is wrong at every theta is refused by a
    /// structural variant, never by one the outer search steps away from.
    #[test]
    fn a_wrong_block_specification_refuses_with_a_structural_variant_2667() {
        let duplicate = super::validate_blockspec_consistency(&[block("dup"), block("dup")])
            .expect_err("duplicate block names must be refused");
        assert!(matches!(duplicate, CustomFamilyError::ConstraintViolation { .. }));
        assert!(!duplicate.is_trial_point_infeasible());
        assert!(
            duplicate.to_string().contains("duplicate parameter block name"),
            "{duplicate}"
        );

        let mut long_offset = block("b0");
        long_offset.offset = array![0.0, 0.0, 0.0];
        // A nullity list that disagrees with the penalty list is refused and
        // not replaced by eigenvalue rank detection.
        let mut extra_nullity = block("b0");
        extra_nullity.nullspace_dims = vec![1];
        for (spec, words) in [(long_offset, "offset"), (extra_nullity, "nullspace_dims length 1")] {
            let error = super::validate_blockspec_consistency(&[spec])
                .expect_err("a length mismatch must be refused");
            assert!(
                matches!(error, CustomFamilyError::DimensionMismatch { .. }),
                "a length mismatch is structural, got: {error:?}"
            );
            assert!(!error.is_trial_point_infeasible(), "{error}");
            assert!(error.to_string().contains(words), "{error}");
        }
    }
}
