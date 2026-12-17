//! Inner-solver globalization, constraint, KKT, effective-dimension, and
//! numerical-robustness tests for the custom-family blockwise carrier.

use super::*;
use gam_solve::active_set::solve_quadratic_with_linear_constraints;
use ndarray::{Array1, Array2, ArrayView1, ArrayViewMut1};
use std::any::Any;
use std::ops::Range;

/// A zero `∂X/∂ψ` operator for the tests below: every action returns zeros of
/// the correct shape, and an axis outside `0..n_axes` is refused as a wiring
/// bug rather than answered with a zero block.
struct ZeroPsiDerivativeOperator {
    n: usize,
    p: usize,
    n_axes: usize,
}

impl ZeroPsiDerivativeOperator {
    /// `n_axes` is the number of ψ coordinates this operator stands in for.
    /// The derivative blocks are all zero, but the *domain* is not: an axis
    /// index outside `0..n_axes` names a hyperparameter this operator was
    /// never built for, and is a wiring bug rather than a zero block.
    fn new(n: usize, p: usize, n_axes: usize) -> Self {
        Self { n, p, n_axes }
    }

    fn validate_axis(
        &self,
        axis: usize,
        context: &str,
    ) -> Result<(), gam_terms::basis::BasisError> {
        if axis < self.n_axes {
            Ok(())
        } else {
            Err(gam_terms::basis::BasisError::Other(format!(
                "{context}: axis {axis} is outside the {}-coordinate ψ domain of this zero operator",
                self.n_axes
            )))
        }
    }
}

impl CustomFamilyPsiDerivativeOperator for ZeroPsiDerivativeOperator {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn n_data(&self) -> usize {
        self.n
    }

    fn p_out(&self) -> usize {
        self.p
    }

    fn transpose_mul(
        &self,
        axis: usize,
        v: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, gam_terms::basis::BasisError> {
        self.validate_axis(axis, "zero psi transpose_mul")?;
        assert_eq!(v.len(), self.n, "zero psi transpose_mul length mismatch");
        Ok(Array1::<f64>::zeros(self.p))
    }

    fn forward_mul(
        &self,
        axis: usize,
        u: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, gam_terms::basis::BasisError> {
        self.validate_axis(axis, "zero psi forward_mul")?;
        assert_eq!(u.len(), self.p, "zero psi forward_mul length mismatch");
        Ok(Array1::<f64>::zeros(self.n))
    }

    fn transpose_mul_second_diag(
        &self,
        axis: usize,
        v: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, gam_terms::basis::BasisError> {
        self.validate_axis(axis, "zero psi transpose_mul_second_diag")?;
        assert_eq!(
            v.len(),
            self.n,
            "zero psi transpose_mul_second_diag length mismatch"
        );
        Ok(Array1::<f64>::zeros(self.p))
    }

    fn transpose_mul_second_cross(
        &self,
        axis_d: usize,
        axis_e: usize,
        v: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, gam_terms::basis::BasisError> {
        self.validate_axis(axis_d, "zero psi transpose_mul_second_cross")?;
        self.validate_axis(axis_e, "zero psi transpose_mul_second_cross")?;
        assert_eq!(
            v.len(),
            self.n,
            "zero psi transpose_mul_second_cross length mismatch"
        );
        Ok(Array1::<f64>::zeros(self.p))
    }

    fn forward_mul_second_diag(
        &self,
        axis: usize,
        u: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, gam_terms::basis::BasisError> {
        self.validate_axis(axis, "zero psi forward_mul_second_diag")?;
        assert_eq!(
            u.len(),
            self.p,
            "zero psi forward_mul_second_diag length mismatch"
        );
        Ok(Array1::<f64>::zeros(self.n))
    }

    fn forward_mul_second_cross(
        &self,
        axis_d: usize,
        axis_e: usize,
        u: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, gam_terms::basis::BasisError> {
        self.validate_axis(axis_d, "zero psi forward_mul_second_cross")?;
        self.validate_axis(axis_e, "zero psi forward_mul_second_cross")?;
        assert_eq!(
            u.len(),
            self.p,
            "zero psi forward_mul_second_cross length mismatch"
        );
        Ok(Array1::<f64>::zeros(self.n))
    }

    fn row_chunk_first(
        &self,
        axis: usize,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, gam_terms::basis::BasisError> {
        self.validate_axis(axis, "zero psi row_chunk_first")?;
        assert!(
            rows.start <= rows.end && rows.end <= self.n,
            "zero psi row_chunk_first row range out of bounds"
        );
        Ok(Array2::<f64>::zeros((rows.end - rows.start, self.p)))
    }

    fn row_vector_first_into(
        &self,
        axis: usize,
        row: usize,
        mut out: ArrayViewMut1<'_, f64>,
    ) -> Result<(), gam_terms::basis::BasisError> {
        self.validate_axis(axis, "zero psi row_vector_first_into")?;
        assert!(
            row < self.n,
            "zero psi row_vector_first_into row out of bounds"
        );
        assert_eq!(
            out.len(),
            self.p,
            "zero psi row_vector_first_into output length mismatch"
        );
        out.fill(0.0);
        Ok(())
    }

    fn row_chunk_second_diag(
        &self,
        axis: usize,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, gam_terms::basis::BasisError> {
        self.validate_axis(axis, "zero psi row_chunk_second_diag")?;
        assert!(
            rows.start <= rows.end && rows.end <= self.n,
            "zero psi row_chunk_second_diag row range out of bounds"
        );
        Ok(Array2::<f64>::zeros((rows.end - rows.start, self.p)))
    }

    fn row_chunk_second_cross(
        &self,
        axis_d: usize,
        axis_e: usize,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, gam_terms::basis::BasisError> {
        self.validate_axis(axis_d, "zero psi row_chunk_second_cross")?;
        self.validate_axis(axis_e, "zero psi row_chunk_second_cross")?;
        assert!(
            rows.start <= rows.end && rows.end <= self.n,
            "zero psi row_chunk_second_cross row range out of bounds"
        );
        Ok(Array2::<f64>::zeros((rows.end - rows.start, self.p)))
    }
}

/// Shared precondition for the hand-written fixture families below.
///
/// Each fixture returns curvature of a hard-coded shape, so it is a valid
/// family for exactly one block layout. Checking the layout the engine actually
/// handed over turns a silent shape mismatch — a test quietly exercising a
/// different geometry than the one it is named for — into the family error the
/// solver already propagates.
fn require_layout(
    block_states: &[ParameterBlockState],
    expected_blocks: usize,
    expected_coefficients: usize,
    context: &str,
) -> Result<(), String> {
    if block_states.len() != expected_blocks {
        return Err(format!(
            "{context}: expected {expected_blocks} parameter block(s), got {}",
            block_states.len()
        ));
    }
    let coefficients: usize = block_states.iter().map(|state| state.beta.len()).sum();
    if coefficients != expected_coefficients {
        return Err(format!(
            "{context}: expected {expected_coefficients} coefficient(s), got {coefficients}"
        ));
    }
    Ok(())
}

/// Precondition for the spec-aware fixture hooks: those size their curvature
/// from the specs alone, which is only correct when the states the engine hands
/// over describe the same block geometry as the specs it hands over.
fn require_states_match_specs(
    block_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    context: &str,
) -> Result<(), String> {
    if block_states.len() != specs.len() {
        return Err(format!(
            "{context}: {} block state(s) for {} spec(s)",
            block_states.len(),
            specs.len()
        ));
    }
    for (index, (state, spec)) in block_states.iter().zip(specs).enumerate() {
        if state.beta.len() != spec.design.ncols() {
            return Err(format!(
                "{context}: block[{index}] carries {} coefficient(s) for a design with {} column(s)",
                state.beta.len(),
                spec.design.ncols()
            ));
        }
    }
    Ok(())
}

/// gam#1088 fixture. A coupled two-block family whose joint Hessian carries
/// a `NaN` curvature entry — the degenerate-curvature signature seen in the
/// link-wiggle and location-scale benchmark timeouts (a collapsed/`0÷0` row
/// weight assembling into `XᵀWX`). The penalized Hessian `H_pen = H + S(λ)`
/// and its spectrum then degrade to `NaN`, so the KKT certificate is
/// structurally unreachable. The non-finite-curvature guard must detect
/// this at the head of the cycle and exit far below the budget, instead of
/// grinding the full `inner_max_cycles`.
#[derive(Clone)]
pub(crate) struct TwoBlockNonFiniteCurvatureFamily;

impl CustomFamily for TwoBlockNonFiniteCurvatureFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta0 = block_states[0].beta[0];
        let beta1 = block_states[1].beta[0];
        Ok(FamilyEvaluation {
            log_likelihood: beta0 + beta1,
            blockworking_sets: vec![
                BlockWorkingSet::ExactNewton {
                    gradient: array![1.0],
                    hessian: SymmetricMatrix::Dense(array![[1.0]]),
                },
                BlockWorkingSet::ExactNewton {
                    gradient: array![1.0],
                    hessian: SymmetricMatrix::Dense(array![[1.0]]),
                },
            ],
        })
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        require_layout(
            block_states,
            2,
            2,
            "TwoBlockNonFiniteCurvatureFamily::exact_newton_joint_hessian",
        )?;
        // A finite, symmetric, otherwise-PD curvature with a single NaN
        // diagonal entry: exactly the degenerate `H_pen` spectrum the guard
        // exists to catch (a real collapsed-weight curvature defect).
        Ok(Some(array![[f64::NAN, 0.25], [0.25, 1.0]]))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        arr: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        require_layout(
            block_states,
            2,
            2,
            "TwoBlockNonFiniteCurvatureFamily::exact_newton_joint_hessian_directional_derivative",
        )?;
        assert!(arr.iter().all(|v| !v.is_nan()));
        Ok(Some(Array2::zeros((2, 2))))
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }
}

#[derive(Clone)]
pub(crate) struct TwoBlockJointSurrogateFamily;

impl CustomFamily for TwoBlockJointSurrogateFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let n0 = block_states
            .first()
            .ok_or_else(|| "missing block 0".to_string())?
            .eta
            .len();
        let n1 = block_states
            .get(1)
            .ok_or_else(|| "missing block 1".to_string())?
            .eta
            .len();
        Ok(FamilyEvaluation {
            log_likelihood: 0.0,
            blockworking_sets: vec![
                BlockWorkingSet::Diagonal {
                    working_response: Array1::zeros(n0),
                    working_weights: Array1::ones(n0),
                },
                BlockWorkingSet::Diagonal {
                    working_response: Array1::zeros(n1),
                    working_weights: Array1::ones(n1),
                },
            ],
        })
    }

    fn exact_newton_joint_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        require_states_match_specs(
            block_states,
            specs,
            "TwoBlockJointSurrogateFamily::exact_newton_joint_hessian_with_specs",
        )?;
        let p: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
        Ok(Some(Array2::eye(p)))
    }

    fn exact_newton_joint_hessian_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        arr: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        require_states_match_specs(
            block_states,
            specs,
            "TwoBlockJointSurrogateFamily::exact_newton_joint_hessian_directional_derivative_with_specs",
        )?;
        assert!(arr.iter().all(|v| !v.is_nan()));
        let p: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
        Ok(Some(Array2::zeros((p, p))))
    }

    fn exact_newton_joint_hessian_second_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        arr: &Array1<f64>,
        arr2: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        require_states_match_specs(
            block_states,
            specs,
            "TwoBlockJointSurrogateFamily::exact_newton_joint_hessian_second_directional_derivative_with_specs",
        )?;
        assert!(arr.iter().all(|v| !v.is_nan()));
        assert!(arr2.iter().all(|v| !v.is_nan()));
        let p: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
        Ok(Some(Array2::zeros((p, p))))
    }
}

#[derive(Clone)]
pub(crate) struct OneBlockPseudoLaplaceExactFamily {
    pub(crate) target: f64,
}

impl CustomFamily for OneBlockPseudoLaplaceExactFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = block_states
            .first()
            .ok_or_else(|| "missing block 0".to_string())?
            .beta
            .first()
            .copied()
            .ok_or_else(|| "missing coefficient".to_string())?;
        let resid = beta - self.target;
        Ok(FamilyEvaluation {
            log_likelihood: -resid * resid,
            blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                gradient: array![-2.0 * resid],
                hessian: SymmetricMatrix::Dense(array![[2.0]]),
            }],
        })
    }

    fn exact_newton_outerobjective(&self) -> ExactNewtonOuterObjective {
        ExactNewtonOuterObjective::StrictPseudoLaplace
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        require_layout(
            block_states,
            1,
            1,
            "OneBlockPseudoLaplaceExactFamily::exact_newton_joint_hessian",
        )?;
        Ok(Some(array![[2.0]]))
    }

    fn exact_newton_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block: usize,
        arr: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        require_layout(
            block_states,
            1,
            1,
            "OneBlockPseudoLaplaceExactFamily::exact_newton_hessian_directional_derivative",
        )?;
        if block != 0 {
            return Err(format!(
                "OneBlockPseudoLaplaceExactFamily::exact_newton_hessian_directional_derivative: \
                 block index {block} out of range for a one-block family"
            ));
        }
        assert!(arr.iter().all(|v| !v.is_nan()));
        Ok(Some(array![[0.0]]))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        arr: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        require_layout(
            block_states,
            1,
            1,
            "OneBlockPseudoLaplaceExactFamily::exact_newton_joint_hessian_directional_derivative",
        )?;
        assert!(arr.iter().all(|v| !v.is_nan()));
        Ok(Some(array![[0.0]]))
    }
}

#[derive(Clone)]
pub(crate) struct OneBlockExactPsiHookFamily;

impl CustomFamily for OneBlockExactPsiHookFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        require_layout(block_states, 1, 1, "OneBlockExactPsiHookFamily::evaluate")?;
        Ok(FamilyEvaluation {
            log_likelihood: 0.0,
            blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                gradient: array![0.0],
                hessian: SymmetricMatrix::Dense(array![[1.0]]),
            }],
        })
    }

    fn exact_newton_outerobjective(&self) -> ExactNewtonOuterObjective {
        ExactNewtonOuterObjective::StrictPseudoLaplace
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        require_layout(
            block_states,
            1,
            1,
            "OneBlockExactPsiHookFamily::exact_newton_joint_hessian",
        )?;
        Ok(Some(array![[1.0]]))
    }

    fn exact_newton_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block: usize,
        arr: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        require_layout(
            block_states,
            1,
            1,
            "OneBlockExactPsiHookFamily::exact_newton_hessian_directional_derivative",
        )?;
        if block != 0 {
            return Err(format!(
                "OneBlockExactPsiHookFamily::exact_newton_hessian_directional_derivative: \
                 block index {block} out of range for a one-block family"
            ));
        }
        assert!(arr.iter().all(|v| !v.is_nan()));
        Ok(Some(array![[0.0]]))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        arr: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        require_layout(
            block_states,
            1,
            1,
            "OneBlockExactPsiHookFamily::exact_newton_joint_hessian_directional_derivative",
        )?;
        assert!(arr.iter().all(|v| !v.is_nan()));
        Ok(Some(array![[0.0]]))
    }

    fn exact_newton_joint_psi_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        require_states_match_specs(
            block_states,
            specs,
            "OneBlockExactPsiHookFamily::exact_newton_joint_psi_terms",
        )?;
        require_layout(
            block_states,
            1,
            1,
            "OneBlockExactPsiHookFamily::exact_newton_joint_psi_terms",
        )?;
        // The scalar psi terms below are the same for every coordinate, but
        // they are only defined for coordinates the layout actually carries.
        if psi_index >= hyper_layout.len() {
            return Err(format!(
                "OneBlockExactPsiHookFamily::exact_newton_joint_psi_terms: psi index {psi_index} \
                 out of range for a layout with {} coordinate(s)",
                hyper_layout.len()
            ));
        }
        Ok(Some(ExactNewtonJointPsiTerms {
            objective_psi: 3.5,
            score_psi: array![0.0],
            hessian_psi: array![[0.0]],
            hessian_psi_operator: None,
        }))
    }
}

#[derive(Clone)]
pub(crate) struct OneBlockIndefinitePseudoLaplaceFamily;

impl CustomFamily for OneBlockIndefinitePseudoLaplaceFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        require_layout(
            block_states,
            1,
            1,
            "OneBlockIndefinitePseudoLaplaceFamily::evaluate",
        )?;
        Ok(FamilyEvaluation {
            log_likelihood: 0.0,
            blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                gradient: array![0.0],
                hessian: SymmetricMatrix::Dense(array![[-1.0]]),
            }],
        })
    }

    fn exact_newton_outerobjective(&self) -> ExactNewtonOuterObjective {
        ExactNewtonOuterObjective::StrictPseudoLaplace
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        require_layout(
            block_states,
            1,
            1,
            "OneBlockIndefinitePseudoLaplaceFamily::exact_newton_joint_hessian",
        )?;
        Ok(Some(array![[-1.0]]))
    }
}

#[derive(Clone)]
pub(crate) struct OneBlockNearlySymmetricPseudoLaplaceFamily;

impl CustomFamily for OneBlockNearlySymmetricPseudoLaplaceFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = block_states
            .first()
            .ok_or_else(|| "missing block 0".to_string())?
            .beta
            .clone();
        let h = array![[2.0, 0.1], [3.0, 2.0]];
        let gradient = -h.dot(&beta);
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * beta.dot(&h.dot(&beta)),
            blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                gradient,
                hessian: SymmetricMatrix::Dense(h),
            }],
        })
    }

    fn exact_newton_outerobjective(&self) -> ExactNewtonOuterObjective {
        ExactNewtonOuterObjective::StrictPseudoLaplace
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        require_layout(
            block_states,
            1,
            2,
            "OneBlockNearlySymmetricPseudoLaplaceFamily::exact_newton_joint_hessian",
        )?;
        Ok(Some(array![[2.0, 0.1], [3.0, 2.0]]))
    }
}

#[derive(Clone)]
pub(crate) struct OneBlockAlwaysErrorFamily;

impl CustomFamily for OneBlockAlwaysErrorFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let state = block_states
            .first()
            .ok_or_else(|| "synthetic outer objective failure: missing block[0]".to_string())?;
        Err(format!(
            "synthetic outer objective failure: block[0] evaluate() at beta_dim={} eta_dim={}",
            state.beta.len(),
            state.eta.len(),
        ))
    }
}

#[derive(Clone)]
pub(crate) struct OneBlockCovarianceErrorFamily;

impl CustomFamily for OneBlockCovarianceErrorFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let n = block_states[0].eta.len();
        Ok(FamilyEvaluation {
            log_likelihood: 0.0,
            blockworking_sets: vec![BlockWorkingSet::Diagonal {
                working_response: Array1::zeros(n),
                working_weights: Array1::ones(n),
            }],
        })
    }

    fn exact_newton_joint_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        let state = block_states.first().ok_or_else(|| {
            "synthetic covariance assembly failure: missing block state".to_string()
        })?;
        let spec = specs.first().ok_or_else(|| {
            "synthetic covariance assembly failure: missing block spec".to_string()
        })?;
        Err(format!(
            "synthetic covariance assembly failure for block '{}' at beta_dim={} design_dim={}",
            spec.name,
            state.beta.len(),
            spec.design.ncols(),
        ))
    }
}

/// gam#2637: a trust-region step whose MODEL prediction is far below the
/// objective's rounding, but whose REALIZED reduction is measurably above it,
/// must be taken rather than rejected — and the radius held rather than shrunk.
/// The numbers are the measured cycle-8 attempt-0 state of
/// `binomial_location_scale_engine_matches_reference_flow`, where the pre-fix
/// controller returned `rho = -inf` and shrank the radius three times in a row,
/// freezing the solve for 31 cycles.
///
/// Since gam#3240 the controller forms the Sun–Nocedal ratio
/// `(a + 8ε_f)/(p + 8ε_f)`; no floor turns a tiny prediction into a
/// rejection, so no override is needed to turn it back into an accept. The
/// step is taken on the ratio with no band at all (the classical
/// `a/p ≈ 7.1e3`) and with the resolution that fixture measured
/// (`ε_f = 4.156e-13`).
#[test]
pub(crate) fn joint_trust_region_takes_a_measured_decrease_the_model_cannot_resolve_2637() {
    // Measured decision variables, cycle 8 attempt 0.
    const OLD_RADIUS: f64 = 1.0;
    const STEP_NORM: f64 = 1.423511e-6;
    const OBJECTIVE_SCALE: f64 = 41.56290748;
    const OBJECTIVE_TOL: f64 = 1.0e-6 * (1.0 + OBJECTIVE_SCALE);
    const MEASURED_ACTUAL: f64 = 2.090494888e-9;
    const MEASURED_PREDICTED: f64 = 2.944376434e-13;
    const MEASURED_RESOLUTION: f64 = 4.156290748e-13;

    for measured_resolution in [0.0, MEASURED_RESOLUTION] {
        let update = update_joint_trust_region_radius(
            OLD_RADIUS,
            STEP_NORM,
            MEASURED_ACTUAL,
            MEASURED_PREDICTED,
            MEASURED_PREDICTED,
            OBJECTIVE_TOL,
            measured_resolution,
            0.0,
            false,
        );
        assert!(
            update.accepted,
            "a realized decrease {MEASURED_ACTUAL:.6e} against a prediction \
             {MEASURED_PREDICTED:.6e} must be taken (band {measured_resolution:.3e}): rho={:.6e}",
            update.rho
        );
        let band = measured_resolution;
        let expected_rho = (MEASURED_ACTUAL + 8.0 * band) / (MEASURED_PREDICTED + 8.0 * band);
        assert!(
            (update.rho - expected_rho).abs() <= 1.0e-12 * expected_rho,
            "rho must be the band-carrying ratio: got {:.6e}, expected {expected_rho:.6e}",
            update.rho
        );
        assert_eq!(update.decision, JointTrustRegionDecision::HoldInside);
        assert_eq!(
            update.radius, OLD_RADIUS,
            "the radius must be HELD, not shrunk: the chord is radius-scaled, so shrinking \
             makes the next prediction smaller and the rejection self-reinforcing"
        );
    }

    // Non-vacuity 1 — a model that predicts ASCENT still rejects and shrinks.
    let ascent = update_joint_trust_region_radius(
        OLD_RADIUS,
        STEP_NORM,
        MEASURED_ACTUAL,
        -1.0,
        -1.0,
        OBJECTIVE_TOL,
        MEASURED_RESOLUTION,
        0.0,
        false,
    );
    assert!(
        !ascent.accepted,
        "a negative predicted reduction far beyond the band is model disagreement and must \
         still reject"
    );
    assert!(
        ascent.radius < OLD_RADIUS,
        "model disagreement must still shrink the radius, got {:.6e}",
        ascent.radius
    );

    // Non-vacuity 2 — an unresolvable prediction with NO realized decrease
    // still rejects: the ratio keys on the measurement, not on the model.
    let no_gain = update_joint_trust_region_radius(
        OLD_RADIUS,
        STEP_NORM,
        -1.0e-3,
        MEASURED_PREDICTED,
        MEASURED_PREDICTED,
        OBJECTIVE_TOL,
        MEASURED_RESOLUTION,
        0.0,
        false,
    );
    assert!(
        !no_gain.accepted,
        "an objective that got WORSE must reject however small the prediction was"
    );

    // Non-vacuity 3 — a resolvable prediction keeps the ordinary gain ratio.
    let resolvable = update_joint_trust_region_radius(
        OLD_RADIUS,
        STEP_NORM,
        1.0e-3,
        1.0e-3,
        1.0e-3,
        OBJECTIVE_TOL,
        0.0,
        0.0,
        false,
    );
    assert!(
        resolvable.accepted,
        "a well-resolved unit gain ratio must accept"
    );
    assert!(
        (resolvable.rho - 1.0).abs() <= 1e-12,
        "the gain ratio must still be actual/predicted, got {:.6e}",
        resolvable.rho
    );
    assert_eq!(resolvable.decision, JointTrustRegionDecision::HoldInside);
}

/// gam#2977 S2 (gnomon#2370), restated for the band-carrying ratio (gam#3240).
/// Measured on gnomon's 48-row Gaussian location-scale fixture at 605dff0f92,
/// cycle 0 attempt 3: `|F| = 2.4`, `pred ≈ 2e-22`, realized `+2.330e-11`, while
/// the witness measured the evaluation's rounding at `2.644462e-11` one ladder
/// later (so the arithmetic ceiling, which admitted that measurement, is at
/// least that). Under the classical ratio every rounding-level attempt of that
/// ladder read as a model failure and shrank the radius, until an override
/// accepted one and left the noise-decided shrinks standing at
/// `r = 1.160e-10`; the solve then refused on a fully-rejected stall.
///
/// With `ε_f = ½·ceiling` in the ratio, a realized change anywhere inside the
/// `±2ε_f = ±ceiling` the comparison can carry reads `rho` within `1/4` of
/// one: it is accepted and NEVER shrinks the region. On the boundary, with the
/// prediction below the band and the residual above tolerance, the region is
/// the binding constraint on an unreadable objective and grows (gam#2612). An
/// ascent the band cannot excuse is still rejected.
#[test]
pub(crate) fn a_rounding_level_change_never_shrinks_the_region_2977() {
    const OLD_RADIUS: f64 = 4.64e-10;
    const STEP_NORM: f64 = 4.64e-10;
    const OBJECTIVE_SCALE: f64 = 2.4;
    const OBJECTIVE_TOL: f64 = 1.0e-6 * (1.0 + OBJECTIVE_SCALE);
    const REALIZED: f64 = 2.330e-11;
    const PREDICTED: f64 = 2.0e-22;
    const CEILING: f64 = 2.644462e-11;

    let band = joint_objective_evaluation_band(0.0, CEILING);
    assert_eq!(band, 0.5 * CEILING);
    assert!(
        REALIZED.abs() <= 2.0 * band && PREDICTED <= band,
        "fixture must sit inside the comparison's rounding: realized={REALIZED:.3e} \
         pred={PREDICTED:.3e} band={band:.3e}"
    );

    // The band is centred on the model's prediction: the realized change of an
    // exact model is off from `predicted` by at most `2ε_f = CEILING`, so the
    // band's closed edges are `PREDICTED ± CEILING`. (`−CEILING` alone sits
    // `PREDICTED` beyond the lower edge and reads `rho` a hair under 3/4.)
    for realized in [REALIZED, -REALIZED, PREDICTED + CEILING, PREDICTED - CEILING, 0.0] {
        let update = update_joint_trust_region_radius(
            OLD_RADIUS,
            STEP_NORM,
            realized,
            PREDICTED,
            PREDICTED,
            OBJECTIVE_TOL,
            0.0,
            CEILING,
            true,
        );
        // The band is closed: at the edge `realized = PREDICTED ± 2ε_f` the ratio is
        // `1 ± 2ε_f/(PREDICTED + 8ε_f)`, within `1/4`, which the sampled edges reach.
        assert!(
            (update.rho - 1.0).abs() <= 0.25,
            "a change {realized:.3e} within the comparison's rounding {CEILING:.3e} must read \
             rho within 1/4 of one; got {:.6e}",
            update.rho
        );
        assert!(update.accepted);
        assert_eq!(
            update.decision,
            JointTrustRegionDecision::GrowAtBoundary,
            "realized={realized:.3e}"
        );
        assert!(update.radius > OLD_RADIUS);
    }

    // Off the boundary the same rounding-level attempt holds the region.
    let interior = update_joint_trust_region_radius(
        OLD_RADIUS,
        0.5 * STEP_NORM,
        REALIZED,
        PREDICTED,
        PREDICTED,
        OBJECTIVE_TOL,
        0.0,
        CEILING,
        true,
    );
    assert!(interior.accepted);
    assert_eq!(interior.decision, JointTrustRegionDecision::HoldInside);
    assert_eq!(interior.radius, OLD_RADIUS);

    // Control: an ascent of `8ε_f = 4·ceiling` — four times what the
    // comparison can carry — reads `rho = 0` and is rejected and shrunk.
    let ascent = update_joint_trust_region_radius(
        OLD_RADIUS,
        STEP_NORM,
        -8.0 * band,
        PREDICTED,
        PREDICTED,
        OBJECTIVE_TOL,
        0.0,
        CEILING,
        true,
    );
    assert!(!ascent.accepted, "rho={:.6e}", ascent.rho);
    assert!(ascent.radius < OLD_RADIUS);

    // An evaluation the ceiling cannot size carries no band: the classical
    // ratio `a/p` decides, and a decrease against a tiny prediction is a very
    // successful step that is held (nothing reads the objective as unreadable).
    let unsizable = update_joint_trust_region_radius(
        OLD_RADIUS,
        STEP_NORM,
        4.0 * CEILING,
        PREDICTED,
        PREDICTED,
        OBJECTIVE_TOL,
        0.0,
        f64::INFINITY,
        true,
    );
    assert_eq!(joint_objective_evaluation_band(0.0, f64::INFINITY), 0.0);
    assert!(unsizable.accepted);
    assert!((unsizable.rho - 4.0 * CEILING / PREDICTED).abs() <= 1.0e-12 * unsizable.rho);
    assert_eq!(unsizable.decision, JointTrustRegionDecision::HoldInside);
}

#[test]
pub(crate) fn inner_block_accepts_penalty_improving_step_even_if_loglik_drops() {
    let family = OneBlockGaussianFamily { y: array![1.0] };
    let spec = ParameterBlockSpec {
        name: "b0".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![PenaltyMatrix::Dense(array![[1.0]])],
        nullspace_dims: vec![],
        initial_log_lambdas: array![10.0_f64.ln()],
        initial_beta: Some(array![1.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let options = BlockwiseFitOptions {
        inner_max_cycles: 20,
        inner_tol: 1e-10,
        outer_max_iter: 1,
        outer_tol: 1e-8,
        rho_lower_bound: Some(-10.0),
        ridge_floor: 0.0,
        use_remlobjective: false,
        compute_covariance: false,
        use_outer_hessian: false,
        early_exit_threshold: None,
        outer_score_subsample: None,
        auto_outer_subsample: false,
        cache_session: None,
        warm_start: None,
        persistent_warm_start_store: None,
        cache_mirror_sessions: Vec::new(),
        joint_penalties: None,
    };
    let per_block_log_lambdas = vec![array![10.0_f64.ln()]];
    let inner = inner_blockwise_fit(&family, &[spec], &per_block_log_lambdas, &options, None)
        .expect("inner blockwise fit should succeed");

    let beta = inner.block_states[0].beta[0];
    assert!(
        beta < 0.5,
        "beta should shrink toward penalized mode; got {}",
        beta
    );
    assert!(
        inner.log_likelihood < -1e-8,
        "raw log-likelihood should drop for this strongly penalized move; got {}",
        inner.log_likelihood
    );
}

#[test]
pub(crate) fn outergradient_matches_finite_difference_for_one_block() {
    let n = 8usize;
    let y = Array1::from_vec(vec![0.4, -0.2, 0.8, 1.0, -0.5, 0.3, 0.1, -0.7]);
    let spec = ParameterBlockSpec {
        name: "b0".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::from_elem((n, 1), 1.0),
        )),
        offset: Array1::zeros(n),
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(1))],
        nullspace_dims: vec![],
        initial_log_lambdas: array![0.2],
        initial_beta: None,
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let options = BlockwiseFitOptions {
        use_remlobjective: true,
        ridge_floor: 1e-10,
        ..BlockwiseFitOptions::default()
    };
    let penalty_counts = vec![1usize];
    let rho = array![0.1];
    let (f0, g0, _) = outerobjective_andgradient(
        &OneBlockGaussianFamily { y: y.clone() },
        std::slice::from_ref(&spec),
        &options,
        &penalty_counts,
        &rho,
        None,
    )
    .expect("objective/gradient");

    let h = 1e-5;
    let rho_p = array![rho[0] + h];
    let rho_m = array![rho[0] - h];
    let (fp, _, _) = outerobjective_andgradient(
        &OneBlockGaussianFamily { y: y.clone() },
        std::slice::from_ref(&spec),
        &options,
        &penalty_counts,
        &rho_p,
        None,
    )
    .expect("objective+");
    let (fm, _, _) = outerobjective_andgradient(
        &OneBlockGaussianFamily { y },
        std::slice::from_ref(&spec),
        &options,
        &penalty_counts,
        &rho_m,
        None,
    )
    .expect("objective-");
    let gfd = (fp - fm) / (2.0 * h);
    let rel = (g0[0] - gfd).abs() / gfd.abs().max(1e-8);

    assert!(f0.is_finite());
    assert_eq!(
        g0[0].signum(),
        gfd.signum(),
        "outer gradient sign mismatch: analytic={} fd={}",
        g0[0],
        gfd
    );
    assert!(
        rel < 5e-3,
        "outer gradient mismatch: analytic={} fd={} rel={}",
        g0[0],
        gfd,
        rel
    );
}

/// #2366 confirming gate: the outer gradient must match finite differences of
/// the outer objective when the inner mode sits on an ACTIVE inequality face.
///
/// Fixture geometry: 2 coefficients, quadratic likelihood with unconstrained
/// optimum at `(1.0, −0.5)`, elementwise box `β ≥ 0`, and a COUPLING penalty
/// `S = [[2,−1],[−1,2]]`. The constrained mode pins `β₂ = 0` (strict
/// multiplier) while `β₁ = 1/(1+2λ) > 0` moves with ρ — so the true mode
/// sensitivity `∂β̂/∂ρ` lives in the face `{v : v₂ = 0}`, but a full-Hessian
/// IFT solve `−H⁻¹(∂S_λ/∂ρ)β̂` has nonzero mass on the pinned coordinate
/// through the off-diagonal coupling `(Sβ̂)₂ = −λβ̂₁ ≠ 0`. Any envelope term
/// contracting the (nonzero, `= C_Aᵀμ`) inner KKT gradient against that
/// off-face mode response manufactures a fictitious gradient component that
/// finite differences of the actual objective do not contain — the exact
/// mechanism behind the #2298 transformation arm certifying `|Pg| = 0.398`
/// at a genuine cost minimum.
#[test]
pub(crate) fn outergradient_matches_finite_difference_with_active_inequality_face_2366() {
    let spec = ParameterBlockSpec {
        name: "cone".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(Array2::eye(2))),
        offset: Array1::zeros(2),
        penalties: vec![PenaltyMatrix::Dense(array![[2.0, -1.0], [-1.0, 2.0]])],
        nullspace_dims: vec![],
        initial_log_lambdas: array![0.2],
        initial_beta: None,
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let options = BlockwiseFitOptions {
        use_remlobjective: true,
        ridge_floor: 1e-10,
        ..BlockwiseFitOptions::default()
    };
    let penalty_counts = vec![1usize];
    let family = TwoCoefConstrainedExactFamily {
        target: array![1.0, -0.5],
    };
    let rho = array![0.2];

    let eval_at = |r: f64| {
        outerobjective_andgradient(
            &family,
            std::slice::from_ref(&spec),
            &options,
            &penalty_counts,
            &array![r],
            None,
        )
    };

    let (f0, g0, _) = eval_at(rho[0]).expect("objective/gradient at rho");
    assert!(f0.is_finite());

    let h = 1e-5;
    let (fp, _, _) = eval_at(rho[0] + h).expect("objective at rho+h");
    let (fm, _, _) = eval_at(rho[0] - h).expect("objective at rho-h");
    let gfd = (fp - fm) / (2.0 * h);
    let rel = (g0[0] - gfd).abs() / gfd.abs().max(1e-8);

    assert!(
        rel < 5e-3,
        "#2366: outer gradient must match FD on an active inequality face: \
         analytic={} fd={} rel={} (a fictitious component here is the \
         full-Hessian IFT leaking through the pinned coordinate)",
        g0[0],
        gfd,
        rel
    );
}

/// #2366 increment 2: the SAME active-face gradient truth on the JOINT-EXACT
/// multi-block path. Increment 1 (`..._with_active_inequality_face_2366`)
/// exonerated the per-block/ExactNewton envelope; the #2298 transformation arm
/// certifies |Pg| = 0.398 on a path that assembles the outer gradient from the
/// family's JOINT Hessian across blocks. Fixture: two 1-coefficient blocks,
/// joint likelihood curvature [[1, c], [c, 1]] (c = 0.4), target (1.0, -0.5),
/// box beta >= 0 on both blocks. The constrained mode pins block 1 at 0 with a
/// STRICT multiplier (mu = c*(beta0 - 1) + 0.5 > 0 for beta0 < 1), while
/// block 0 moves with both rho coordinates through the coupling. A full-joint
/// -H^-1 (dS/drho) beta mode response has nonzero mass on the pinned block, so
/// any envelope contraction that ignores the active face manufactures a
/// gradient component finite differences of the actual objective do not have.
#[test]
pub(crate) fn outergradient_matches_finite_difference_on_active_face_joint_exact_2366() {
    let spec_for = |name: &str, seed_log_lambda: f64| ParameterBlockSpec {
        name: name.to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(1))],
        nullspace_dims: vec![],
        initial_log_lambdas: array![seed_log_lambda],
        initial_beta: None,
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let specs = vec![spec_for("face_a", 0.2), spec_for("face_b", -0.1)];
    let options = BlockwiseFitOptions {
        use_remlobjective: true,
        ridge_floor: 1e-10,
        ..BlockwiseFitOptions::default()
    };
    let penalty_counts = vec![1usize, 1];
    let family = TwoBlockJointActiveFaceFamily {
        coupling: 0.4,
        target: array![1.0, -0.5],
    };

    let eval_at = |r0: f64, r1: f64| {
        outerobjective_andgradient(
            &family,
            &specs,
            &options,
            &penalty_counts,
            &array![r0, r1],
            None,
        )
    };

    let rho = [0.2_f64, -0.1];
    let (f0, g0, _) = eval_at(rho[0], rho[1]).expect("objective/gradient at rho");
    assert!(f0.is_finite());

    let h = 1e-5;
    for k in 0..2 {
        let mut p = rho;
        p[k] += h;
        let mut m = rho;
        m[k] -= h;
        let (fp, _, _) = eval_at(p[0], p[1]).expect("objective at rho+h");
        let (fm, _, _) = eval_at(m[0], m[1]).expect("objective at rho-h");
        let gfd = (fp - fm) / (2.0 * h);
        let rel = (g0[k] - gfd).abs() / gfd.abs().max(1e-8);
        assert!(
            rel < 5e-3,
            "#2366 joint-exact active face, coordinate {k}: analytic={} fd={} rel={} \
             (a fictitious component here is the joint-exact assembly ignoring the \
             active inequality face)",
            g0[k],
            gfd,
            rel
        );
    }
}

#[test]
pub(crate) fn outergradient_prefers_joint_exact_pathwhen_available() {
    let spec = ParameterBlockSpec {
        name: "joint_exact".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(1))],
        nullspace_dims: vec![],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let options = BlockwiseFitOptions {
        use_remlobjective: true,
        ridge_floor: 1e-10,
        ..BlockwiseFitOptions::default()
    };
    let penalty_counts = vec![1usize];
    let rho = array![0.0];

    let result = outerobjective_andgradient(
        &PreferJointExactFamily,
        std::slice::from_ref(&spec),
        &options,
        &penalty_counts,
        &rho,
        None,
    );
    assert!(
        result.is_ok(),
        "joint exact path should be preferred over blockwise fallback: {:?}",
        result.err()
    );
}

#[test]
pub(crate) fn innerfit_uses_joint_exact_path_for_multiblock_constraints() {
    let spec0 = ParameterBlockSpec {
        name: "block0".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let spec1 = ParameterBlockSpec {
        name: "block1".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let options = BlockwiseFitOptions {
        inner_max_cycles: 1,
        inner_tol: 1e-10,
        ridge_floor: 0.0,
        ..BlockwiseFitOptions::default()
    };
    let per_block = vec![Array1::zeros(0), Array1::zeros(0)];

    let result = inner_blockwise_fit(
        &TwoBlockJointConstrainedFamily { coupling: 0.25 },
        &[spec0, spec1],
        &per_block,
        &options,
        None,
    )
    .expect("joint constrained inner fit should succeed");

    assert!(
        result.converged,
        "joint constrained inner fit should converge in one cycle"
    );
    assert_eq!(result.cycles, 1);
    assert!((result.block_states[0].beta[0] - 0.8).abs() < 1e-8);
    assert!((result.block_states[1].beta[0] - 0.8).abs() < 1e-8);
    assert_eq!(result.active_sets, vec![None, None]);
}

#[test]
pub(crate) fn joint_newton_budget_exhaustion_refuses_coupled_exact_inner() {
    let spec0 = ParameterBlockSpec {
        name: "block0".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let spec1 = ParameterBlockSpec {
        name: "block1".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let options = BlockwiseFitOptions {
        inner_max_cycles: 1,
        inner_tol: 1e-12,
        ridge_floor: 0.0,
        ..BlockwiseFitOptions::default()
    };
    let per_block = vec![Array1::zeros(0), Array1::zeros(0)];

    // A coupled exact-joint family whose gradient never reaches KKT (the unit
    // persistent gradient) exhausts a one-cycle budget. Per the coupled-exact
    // budget-exhaustion contract (`inner_blockwise_fit`), that is NOT malformed input:
    // the inner solver returns a finite, NON-converged mode so the OUTER
    // optimizer can reject this rho and back off to a fit-able neighbour —
    // escaping the survival/location-scale flat-baseline valley — instead of
    // bubbling an `InvalidInput` through the custom-family string boundary and
    // aborting the whole fit on the first non-certifying startup rho. The outer
    // consumes `!inner.converged` (`assembly.rs`, `fit.rs`); an `Err` here would
    // defeat that rho-rejection contract.
    let result = inner_blockwise_fit(
        &TwoBlockPersistentGradientFamily,
        &[spec0, spec1],
        &per_block,
        &options,
        None,
    )
    .expect("coupled exact-joint budget exhaustion returns a non-converged mode, not an error");
    assert!(
        !result.converged,
        "a budget-exhausted coupled-exact inner mode must be reported non-converged"
    );
    assert_eq!(
        result.cycles, 1,
        "the one-cycle budget must be fully consumed before the non-converged exit"
    );
    assert!(
        result.kkt_residual.is_none(),
        "a non-converged inner mode carries no KKT certificate for the outer IFT correction"
    );
}

/// gam#1794 regression. The original report described a fit-level *wall-clock*
/// deadline that bounded a non-converging marginal-slope inner solve, claiming
/// it was armed only on the survival marginal-slope entry point and not on the
/// bernoulli/flex (BMS) marginal-slope path, so a stalled BMS/flex inner
/// joint-Newton spun unbounded until the harness killed it (TIMEOUT).
///
/// Since then, gam#2055 removed EVERY wall-clock time budget from the solver
/// (a wall clock is non-deterministic and machine-dependent, so it violates
/// the reproducibility SPEC). Both marginal-slope families now route their
/// coupled exact-joint inner solve through the SAME `inner_blockwise_fit`
/// loop, which is bounded DETERMINISTICALLY by the inner cycle budget
/// (`inner_loop_hard_ceiling = inner_max_cycles + 1`, the one extra head only
/// settles a pending tentative convergence, #2627) plus the
/// deterministic stall early-exit guards (gam#979 / #1040 / #1088). There is
/// no per-family wall-clock arming site left to be asymmetric about
/// (`grep -rn "OUTER_WALL_CLOCK_DEADLINE\|budget_secs\|unwrap_or(300"
/// crates/` returns no hits; `outer_wall_clock_deadline_exceeded()` is an
/// inert `false` shim).
///
/// This test pins the invariant that actually protects against #1794's
/// unbounded-spin symptom on the BMS/flex-shaped path: a coupled exact-joint
/// inner solve whose gradient never reaches KKT — the never-converging
/// marginal-slope stall — is bounded by the FULL PRODUCTION cycle ceiling
/// (`DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES`, the scale of the reported
/// overrun) and RETURNS a finite, catchable, non-converged mode for outer-ρ
/// rejection instead of spinning to a harness kill. The large budget proves
/// the bound does not depend on a small `inner_max_cycles`; if the deterministic
/// ceiling were removed this test would hang instead of returning.
#[test]
pub(crate) fn bms_flex_marginal_slope_coupled_exact_inner_stall_is_deterministically_bounded_gam1794()
 {
    let spec0 = ParameterBlockSpec {
        name: "block0".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let spec1 = ParameterBlockSpec {
        name: "block1".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    // The PRODUCTION ceiling — the scale of the reported #1794 overrun. The
    // deterministic bound must hold here regardless of how large the budget is;
    // a wall-clock arming asymmetry (the stale premise) or a removed ceiling
    // would let this stall spin without returning.
    let options = BlockwiseFitOptions {
        inner_max_cycles: DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES,
        inner_tol: 1e-12,
        ridge_floor: 0.0,
        ..BlockwiseFitOptions::default()
    };
    let per_block = vec![Array1::zeros(0), Array1::zeros(0)];

    // The same coupled exact-joint stall as the neighbouring one-cycle test,
    // but driven at the production ceiling. It MUST return (not hang) with a
    // bounded, non-converged mode so the outer optimizer can reject this ρ.
    let result = inner_blockwise_fit(
        &TwoBlockPersistentGradientFamily,
        &[spec0, spec1],
        &per_block,
        &options,
        None,
    )
    .expect(
        "a stalled coupled-exact marginal-slope inner solve must return a non-converged \
         mode, not spin to a harness kill",
    );
    assert!(
        !result.converged,
        "a never-KKT coupled-exact inner stall must be reported non-converged so the \
         outer optimizer rejects this ρ"
    );
    assert!(
        result.cycles >= 1 && result.cycles <= DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES,
        "the inner solve must be bounded by the deterministic cycle ceiling \
         (gam#1794/#2055): observed cycles={} must lie in 1..={}",
        result.cycles,
        DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES,
    );
    assert!(
        result.kkt_residual.is_none(),
        "a non-converged inner mode carries no KKT certificate for the outer IFT correction"
    );
}

/// gam#979 regression: the merit-descent veto on the flat-residual / slow-
/// geometric stall exit is BOUNDED, so a persistently-drifting Φ-merit can no
/// longer suppress the honest non-converged exit for the whole cycle budget.
///
/// `TwoBlockPersistentGradientFamily` has a constant unit gradient on both
/// blocks and a linear (unbounded) log-likelihood: the KKT residual is flat at
/// `‖[1,1]‖ = √2 > tol` every cycle (never a ≥10% drop), while the penalized
/// objective Φ = −loglik drifts DOWN by O(1) each cycle as the trust-region step
/// walks β along the gradient. That is exactly the survival marginal-slope
/// free-warp/gauge signature the #979 bound targets: `merit_still_descending_
/// over_window()` is TRUE forever, so before the bound it vetoed the flat-
/// residual and slow-geometric stall exits for the ENTIRE budget and the loop
/// ground to `inner_loop_hard_ceiling` (1200) on every outer ρ-eval — the ~900s
/// hang. With the bound the veto expires once the residual has been flat for
/// `RESIDUAL_STALL_MERIT_VETO_MAX_CYCLES = 4·RESIDUAL_STALL_NO_IMPROVE_CYCLES =
/// 120` cycles and the solve exits non-converged there.
///
/// This pins the PERF backstop the neighbouring `bms_flex_..._gam1794` test does
/// NOT: that test only bounds `cycles ≤ 1200` (the hard ceiling), so a revert of
/// the #979 veto bound — which would let this stall grind all the way to 1200 —
/// still passes it. Here the budget is the full production ceiling, but the exit
/// must land near the 120-cycle veto cap, an order of magnitude below it. A
/// revert grinds to 1200 and fails `cycles < 300`; a fixture that stopped
/// exercising the descending-merit veto (exiting at the ~40-cycle min-cycle
/// window instead) fails `cycles > RESIDUAL_STALL_MIN_CYCLES`.
#[test]
pub(crate) fn persistent_merit_descent_stall_exits_at_veto_bound_not_hard_ceiling_gam979() {
    // Mirror the #1794 fixture: two scalar blocks, no penalty, so the residual
    // is the bare constant gradient and Φ = −loglik drifts down each cycle.
    let make_spec = |name: &str| ParameterBlockSpec {
        name: name.to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    // The full PRODUCTION ceiling — the scale of the reported #979 hang. The
    // merit-veto bound must cut the stall off an order of magnitude sooner
    // REGARDLESS of how large this budget is.
    let options = BlockwiseFitOptions {
        inner_max_cycles: DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES,
        inner_tol: 1e-12,
        ridge_floor: 0.0,
        ..BlockwiseFitOptions::default()
    };
    let per_block = vec![Array1::zeros(0), Array1::zeros(0)];

    let result = inner_blockwise_fit(
        &TwoBlockPersistentGradientFamily,
        &[make_spec("block0"), make_spec("block1")],
        &per_block,
        &options,
        None,
    )
    .expect("a merit-vetoed flat-residual stall must return a non-converged mode, not error");

    // The residual never reaches KKT, so the solve is honestly non-converged.
    assert!(
        !result.converged,
        "a never-KKT flat-residual stall must be reported non-converged so the outer \
         optimizer rejects this ρ"
    );
    // `RESIDUAL_STALL_MERIT_VETO_MAX_CYCLES = 4 * RESIDUAL_STALL_NO_IMPROVE_CYCLES = 120`
    // (kept in sync with `inner_blockwise_fit`). The exit must land near that cap.
    const MERIT_VETO_MAX_CYCLES: usize = 120;
    // (a) The core #979 guard: the drifting merit does NOT hold the veto for the
    // whole budget. A revert grinds to the 1200 hard ceiling and fails this.
    assert!(
        result.cycles < MERIT_VETO_MAX_CYCLES + 60,
        "the merit-descent veto must expire near the {MERIT_VETO_MAX_CYCLES}-cycle bound; \
         observed cycles={} (a revert of the #979 bound grinds to the {}-cycle ceiling)",
        result.cycles,
        DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES,
    );
    // (b) The exit is the merit-VETOED one, not an earlier unvetoed stall exit:
    // a still-descending merit vetoes every flat-residual / slow-geometric exit
    // until the bound, so the solve must run well past the 40-cycle min window.
    // If the fixture stopped producing a descending merit this trips, flagging
    // that the veto path is no longer exercised.
    assert!(
        result.cycles > 40,
        "expected the descending-merit veto to hold the exit past the min-cycle window \
         until the {MERIT_VETO_MAX_CYCLES}-cycle bound; observed cycles={} — the fixture may \
         no longer exercise the merit-veto path",
        result.cycles,
    );
    assert!(
        result.kkt_residual.is_none(),
        "a non-converged inner mode carries no KKT certificate for the outer IFT correction"
    );
}

/// gam#1088 regression. A `NaN` in the joint Hessian curvature makes
/// `H_pen = H + S(λ)` and its spectrum degenerate, so the KKT certificate
/// can never be issued. Without the non-finite-curvature guard the coupled
/// joint-Newton loop runs to the full `inner_max_cycles` ceiling (1200 in
/// production) on every outer ρ-eval, which is the multi-hour benchmark
/// timeout. The guard must detect the degenerate curvature at the head of
/// the cycle and exit FAR below the ceiling — at cycle 0 — as a non-
/// converged, structured non-budget exit so the outer optimizer rejects
/// the ρ-evaluation cleanly.
#[test]
pub(crate) fn non_finite_curvature_exits_joint_newton_far_below_budget() {
    let spec0 = ParameterBlockSpec {
        name: "block0".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let spec1 = ParameterBlockSpec {
        name: "block1".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    // The PRODUCTION ceiling: the bug is that all 1200 cycles are burned.
    // The guard must make the solve exit immediately regardless of how
    // large the budget is, so we set the real ceiling here and prove the
    // exit does not depend on a small budget.
    let options = BlockwiseFitOptions {
        inner_max_cycles: DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES,
        inner_tol: 1e-12,
        ridge_floor: 0.0,
        ..BlockwiseFitOptions::default()
    };
    let per_block = vec![Array1::zeros(0), Array1::zeros(0)];

    let err = inner_blockwise_fit(
        &TwoBlockNonFiniteCurvatureFamily,
        &[spec0, spec1],
        &per_block,
        &options,
        None,
    )
    .expect_err("a non-finite joint Hessian must fail the coupled exact-joint inner solve");
    // gam#1088: the NaN curvature is detected and rejected at the smooth-
    // regularized logdet-Hessian boundary — BEFORE the joint-Newton loop and its
    // eigendecomposition — so the solve fails loudly essentially immediately and
    // never grinds toward the ceiling (the same fail-loudly contract pinned by
    // `exact_newton_nan_hessian_fails_loudly_before_eigendecomposition`). The
    // full production ceiling set above proves the fast exit does not depend on a
    // small budget.
    assert!(
        err.to_string().contains("smooth-regularized logdet Hessian contains non-finite entry"),
        "non-finite curvature must be rejected loudly at the logdet boundary, far \
             below the Newton budget: {err}"
    );
    assert!(
        !err.to_string().contains("exhausted the joint Newton budget"),
        "non-finite curvature must NOT consume the joint Newton budget: {err}"
    );
}

/// gam#787 binary matern centers=12 regression. Near a flat-objective
/// optimum the joint-Newton proposal shrinks to the step-tol floor while
/// `predicted_reduction = rhs·δ − ½δᵀHδ` becomes round-off-signed. The
/// `predicted_reduction ≤ 0` branch must NOT fire the preconditioned-descent
/// substitution there (it would replace the tiny KKT-polishing step with an
/// objective-descent step that catapults the residual off the near-converged
/// iterate). `joint_proposal_at_step_floor` is the suppression gate.
#[test]
pub(crate) fn joint_proposal_at_step_floor_suppresses_descent_substitution_near_optimum() {
    // The exact c12 cycle-10 operating point: proposal_inf=1.413e-5,
    // step_tol=1.355e-5 (proposal a hair = 1.04× above tol). The iterate is
    // polishing KKT, so a pred≤0 here is round-off — the gate must fire.
    assert!(
        joint_proposal_at_step_floor(1.413e-5, 1.355e-5),
        "a proposal within 4× step_tol is at the convergence floor; \
             the descent substitution must be suppressed"
    );
    // Exactly at the 4× band edge: still at the floor.
    assert!(joint_proposal_at_step_floor(4.0 * 1.355e-5, 1.355e-5));
    // A genuinely large proposal (model-invalid direction far from the
    // optimum) is NOT at the floor — the descent substitution must still run.
    assert!(
        !joint_proposal_at_step_floor(1.182e-2, 1.355e-5),
        "an O(1e-2) proposal is far above the step floor; the \
             preconditioned-descent fallback must remain active there"
    );
    // Non-finite inputs never certify the floor (so the substitution path
    // keeps its existing non-finite handling).
    assert!(!joint_proposal_at_step_floor(f64::NAN, 1.0e-5));
    assert!(!joint_proposal_at_step_floor(1.0e-6, f64::INFINITY));
}

/// Independent derivation and direct numerical proof of the
/// ρ ≈ 2 inner-PIRLS pathology pinned by the large-scale saturated-probit
/// failure trace.
///
/// # Mechanism
///
/// Inner Newton on the penalized objective `f(β) = -ℓ(β) + ½βᵀSβ`
/// uses two different ridge values:
///   * **APPLY** path (`apply_joint_penalized_hessian_into`, called
///     inside `joint_quadratic_predicted_reduction`) uses
///     `joint_solver_diagonal_ridge`, which equals
///     `joint_mode_diagonal_ridge + JOINT_TRACE_STABILITY_RIDGE +
///     stabilizing_shift`, where the stabilizing shift is whatever
///     positive quantity `stabilized_joint_solver_diagonal_ridge`
///     adds to lift a negative-eigenvalue joint Hessian above the
///     SPD floor.
///   * **TRIAL OBJECTIVE** path (`BlockPenaltyRoots::value`) uses
///     only `joint_mode_diagonal_ridge` (zero: no ridge enters the
///     objective `f`), which does NOT include the stabilizing shift.
///
/// Let `Δ = joint_solver_diagonal_ridge - joint_mode_diagonal_ridge`
/// (the gap between the SOLVE / APPLY matrix and the TRUE Hessian).
/// For a Newton step `δ = (H_NLL + S + joint_solver_diagonal_ridge·I)⁻¹·rhs`,
/// the Newton identity gives `δᵀ·H_used·δ = rhs·δ`, so:
///
///     predicted = rhs·δ − ½·δᵀ·H_used·δ = ½·rhs·δ
///     actual    = rhs·δ − ½·δᵀ·H_true·δ
///               = rhs·δ − ½·(δᵀ·H_used·δ − Δ·‖δ‖²)
///               = ½·rhs·δ + ½·Δ·‖δ‖²
///     ρ = actual / predicted = 1 + Δ·‖δ‖² / (rhs·δ)
///
/// When `δ ∈ null(H_true)` (e.g. the marginal-block cancellation
/// direction from `marginal_block_hessian_cancels_in_saturated_regime`
/// combined with an unpenalized direction in the smoothing penalty's
/// null space), `H_true·δ = 0`, so `H_used·δ = Δ·δ` and therefore
/// `rhs = Δ·δ`, giving `rhs·δ = Δ·‖δ‖²`. Substituting:
///
///     ρ = 1 + Δ·‖δ‖² / (Δ·‖δ‖²) = 2  EXACTLY.
///
/// This is independent of `Δ`, of the data size, and of `‖δ‖` — it
/// is a structural consequence of "SOLVE/APPLY add a stabilizing
/// shift that TRIAL OBJECTIVE doesn't see" combined with "Newton
/// step lies in the null space of the true Hessian".
///
/// # Test
///
/// We construct a 2D synthetic case with H_NLL indefinite (one
/// negative eigenvalue, mimicking the entry-survival concave term),
/// `S = 0`, and `joint_mode_diagonal_ridge = 0` (no ridge enters the
/// objective). The stabilizing
/// shift lifts the negative eigenvalue to the SPD floor; the Newton
/// step lies in the formerly-near-null direction; predicted and
/// actual are computed by the exact same routines the inner solver
/// uses; ρ comes out to exactly 2.0 to floating-point precision.
#[test]
pub(crate) fn ridge_stabilization_gap_produces_exact_rho_two_in_null_direction() {
    // Synthetic 3D joint Hessian with the structure of the
    // saturated-probit failure case at large scale:
    //   - dim 0: indefinite contribution (eigenvalue −1) from the
    //     concave entry-survival term `+w·log Φ(−η₀)`. This triggers
    //     the SPD stabilizer in the solver.
    //   - dim 1: positive contribution (+1) from a non-saturated
    //     coefficient direction.
    //   - dim 2: ZERO from the marginal-block Hessian cancellation
    //     proven separately in `marginal_block_hessian_cancels_in_saturated_regime`.
    //     This is the saturating direction that sits in null(H_true).
    let h_nll = array![[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
    let source = JointHessianSource::Dense(h_nll.clone());
    let ranges = vec![(0, 3)];
    // Smoothing penalty `S` is zero in the saturating direction
    // (dim 2) — mirrors the duchon-smooth polynomial null space
    // containing constants/linears.
    let s_lambdas = vec![Array2::<f64>::zeros((3, 3))];

    // Stabilized solver ridge: should add ~1.0 to lift the
    // -1 eigenvalue to the SPD floor (~ridge_floor).
    let base = JOINT_TRACE_STABILITY_RIDGE;
    let ridge_floor = 1.0e-12_f64;
    let joint_mode_diagonal_ridge = 0.0_f64; // policy: ridge NOT in objective
    // `stabilized_joint_solver_diagonal_ridge` consults the family only
    // for `use_exact_newton_strict_spd`, which defaults to false; we
    // simulate that branch by computing the live PSD-penalized shift with
    // the same source matrix.
    let mut lhs = h_nll.clone();
    add_joint_penalty_to_matrix(&mut lhs, &ranges, &s_lambdas, base, None);
    let shift = exact_newton_stabilizing_shift_psd_penalized(&lhs, &lhs, ridge_floor)
        .expect("indefinite Hessian must yield a positive stabilizing shift");
    assert!(
        shift > 0.9,
        "shift should lift the -1 eigenvalue; got {shift}"
    );
    let joint_solver_diagonal_ridge = base + shift;
    let big_delta = joint_solver_diagonal_ridge - joint_mode_diagonal_ridge;

    // True Hessian (what TRIAL OBJECTIVE sees):
    //   H_true = H_NLL + S + joint_mode_diagonal_ridge·I
    //          = diag(-1, 1, 0)
    //   ⇒ dim 2 is a null direction of H_true.
    // Used Hessian (what SOLVE / APPLY uses):
    //   H_used = H_NLL + S + joint_solver_diagonal_ridge·I
    //          = diag(-1+Δ, 1+Δ, Δ)   where Δ ≈ 1.0
    //   ⇒ dim 2 has curvature Δ (purely from the stabilizing shift,
    //     which fires because dim 0 is negative).
    // rhs aimed entirely in dim 2 puts the Newton step in null(H_true).
    let rhs = array![0.0_f64, 0.0, 1.0];
    let h_used_22 = 0.0 + joint_solver_diagonal_ridge;
    let delta = array![0.0, 0.0, rhs[2] / h_used_22];

    // Compute hpen_delta via the SAME helper the inner solver uses.
    let mut hpen_delta = Array1::<f64>::zeros(3);
    apply_joint_penalized_hessian_into(
        &source,
        &ranges,
        &s_lambdas,
        joint_solver_diagonal_ridge,
        &delta,
        &mut hpen_delta,
        None,
    )
    .expect("apply joint penalized hessian must succeed");

    // Predicted = the exact formula the inner solver uses.
    let predicted = joint_quadratic_predicted_reduction(&rhs, &hpen_delta, &delta);

    // Actual (true) reduction: f(β=0) − f(β+δ) for the true objective
    //   f(β) = ½·βᵀ·H_NLL·β + ½·βᵀ·S·β + ½·joint_mode_diagonal_ridge·‖β‖² + bᵀ·β
    // taking β_start = 0 and using the Newton identity for the truth:
    //   actual = rhs·δ − ½·δᵀ·H_true·δ
    // where H_true = H_NLL + S + joint_mode_diagonal_ridge·I.
    let mut h_true_delta = Array1::<f64>::zeros(3);
    apply_joint_penalized_hessian_into(
        &source,
        &ranges,
        &s_lambdas,
        joint_mode_diagonal_ridge,
        &delta,
        &mut h_true_delta,
        None,
    )
    .expect("apply true (un-stabilized) hessian must succeed");
    let actual = rhs.dot(&delta) - 0.5 * delta.dot(&h_true_delta);

    let rho = actual / predicted;

    // ρ must be EXACTLY 2 to floating-point precision (not just "close to 2").
    // This is the structural fingerprint of the SOLVE/APPLY-vs-OBJECTIVE
    // ridge-stabilization gap in the saturated regime.
    assert!(
        (rho - 2.0).abs() <= 1e-10,
        "ρ should be EXACTLY 2 when Newton step lies in null(H_true) with stabilizing-shift gap; got {rho}",
    );

    // Sanity: the identity rhs·δ = Δ·‖δ‖² must hold (this is the
    // mathematical core of why ρ = 2 specifically and not 1.5 or 3).
    let rhs_dot_delta = rhs.dot(&delta);
    let delta_sq_times_big_delta = big_delta * delta.dot(&delta);
    assert!(
        (rhs_dot_delta - delta_sq_times_big_delta).abs() <= 1e-10 * rhs_dot_delta.abs(),
        "Newton-identity null-space condition: rhs·δ ({rhs_dot_delta}) should equal Δ·‖δ‖² ({delta_sq_times_big_delta})",
    );

    // And ρ = 2 holds AT ALL MAGNITUDES of δ — verify by scaling rhs:
    for scale in [0.001_f64, 0.029, 1.0, 988.0] {
        let scaled_rhs = &rhs * scale;
        let scaled_delta = &delta * scale;
        let mut scaled_hpen = Array1::<f64>::zeros(3);
        apply_joint_penalized_hessian_into(
            &source,
            &ranges,
            &s_lambdas,
            joint_solver_diagonal_ridge,
            &scaled_delta,
            &mut scaled_hpen,
            None,
        )
        .expect("apply scaled");
        let scaled_predicted =
            joint_quadratic_predicted_reduction(&scaled_rhs, &scaled_hpen, &scaled_delta);
        let mut scaled_h_true_delta = Array1::<f64>::zeros(3);
        apply_joint_penalized_hessian_into(
            &source,
            &ranges,
            &s_lambdas,
            joint_mode_diagonal_ridge,
            &scaled_delta,
            &mut scaled_h_true_delta,
            None,
        )
        .expect("apply scaled true");
        let scaled_actual =
            scaled_rhs.dot(&scaled_delta) - 0.5 * scaled_delta.dot(&scaled_h_true_delta);
        let scaled_rho = scaled_actual / scaled_predicted;
        assert!(
            (scaled_rho - 2.0).abs() <= 1e-10,
            "ρ invariance under step rescaling broke at scale {scale}: got {scaled_rho}",
        );
    }
}

/// gam#979 survival marginal-slope flex non-convergence (the constrained
/// joint-Newton feasibility reroute). When a trust-region trial step crosses a
/// BINDING monotonicity row — the current iterate sits on the cone face
/// (slack≈0) and the step has negative drift on that row — the two feasibility
/// mechanisms behave very differently:
///
///   * the global fraction-to-boundary scalar `α = slack / −drift` (what
///     `apply_joint_feasibility_limit` applied to the WHOLE joint step) is ~0 on
///     a binding row, so it crushes the ENTIRE step — including its components
///     orthogonal to the binding row — to a microscopic fraction. β then crawls
///     ~α·‖δ‖ per cycle and the inner joint-Newton grinds its budget without
///     converging (the survival hang);
///   * the strict-interior cone projection keeps the step's components in the
///     unconstrained directions and only corrects the binding direction, so the
///     realized step retains O(1) magnitude.
///
/// This pins that contrast on a one-row binding cone: the projection's step is
/// orders of magnitude larger than the α-crushed step, which is the whole reason
/// the constrained path now routes feasibility through the projection.
#[test]
pub(crate) fn cone_projection_preserves_step_where_alpha_crush_collapses_it() {
    use gam_problem::LinearInequalityConstraints;
    use gam_solve::active_set::project_point_strictly_into_feasible_cone;
    // One monotonicity row `a·β ≥ 0` with a = [1, 0]; the current iterate
    // β = [0, 0] sits exactly on it (slack = 0). The Newton trial step wants to
    // move DOWN on the binding coordinate (δ_0 = −1, would violate) and freely on
    // the orthogonal coordinate (δ_1 = +5, unconstrained).
    let a = array![[1.0_f64, 0.0]];
    let b = Array1::<f64>::zeros(1);
    let constraints =
        LinearInequalityConstraints::new(a, b).expect("test constraint shape invariant");

    let beta = array![0.0_f64, 0.0];
    let trial_step = array![-1.0_f64, 5.0];
    let trial_point = &beta + &trial_step;

    // ── Old mechanism: global fraction-to-boundary α ────────────────────────
    // slack = a·β − b = 0; drift = a·δ = −1 (< 0) ⇒ α = slack/−drift = 0. The
    // whole joint step is scaled by α, so BOTH components collapse.
    let slack = constraints.a.row(0).dot(&beta) - constraints.b[0];
    let drift = constraints.a.row(0).dot(&trial_step);
    assert!(drift < 0.0, "binding-row drift must be negative");
    let alpha = (slack / -drift).clamp(0.0, 1.0);
    let alpha_step_norm = {
        let s = &trial_step * alpha;
        s.dot(&s).sqrt()
    };
    assert!(
        alpha_step_norm < 1e-6,
        "α-crush must collapse the whole step on a binding row; got |step|={alpha_step_norm:.3e}"
    );

    // ── New mechanism: strict-interior cone projection ──────────────────────
    // Projects the trial point onto `β_0 ≥ 0`; the orthogonal component
    // (β_1 = 5) is preserved, the binding component is clipped to ~0.
    let projected = project_point_strictly_into_feasible_cone(&trial_point, &constraints)
        .expect("cone projection of the trial point must succeed");
    let projected_step = &projected - &beta;
    let projected_step_norm = projected_step.dot(&projected_step).sqrt();

    // The unconstrained coordinate's full motion survives the projection.
    assert!(
        (projected[1] - 5.0).abs() < 1e-9,
        "unconstrained coordinate must keep its full motion; got {:.6}",
        projected[1]
    );
    // The realized step magnitude is O(1) — orders of magnitude above the
    // α-crushed step (which would have frozen the solve).
    assert!(
        projected_step_norm > 4.9,
        "cone projection must preserve the unconstrained step magnitude; got |step|={projected_step_norm:.3e}"
    );
    assert!(
        projected_step_norm > 1e6 * alpha_step_norm,
        "projection step ({projected_step_norm:.3e}) must dwarf the α-crushed step ({alpha_step_norm:.3e})"
    );
    // The projected point is feasible (binding coordinate ≥ 0).
    assert!(
        projected[0] >= -1e-9,
        "projected binding coordinate must be feasible; got {:.3e}",
        projected[0]
    );
}

/// gam#979 gated QP-feasibility reroute discriminator. The constrained
/// joint-Newton path only bypasses the global α-crush when the α it WOULD apply
/// falls below `JOINT_FEASIBILITY_ALPHA_CRUSH_THRESHOLD`. This test pins that
/// discriminator on `compute_joint_feasibility_alpha`:
///   * a HEALTHY step (α = 1.0, no binding constraint) is at/above the threshold
///     ⇒ the legacy truncate + α path runs UNCHANGED (byte-identical numerics —
///     the guarantee for every currently-converging arm, e.g. binary BMS), and
///   * a PATHOLOGICAL step (α far below the threshold, a binding row crushing the
///     whole step) is detected as the crush case ⇒ the magnitude-preserving cone
///     projection is used instead.
#[test]
pub(crate) fn joint_feasibility_alpha_gate_discriminates_healthy_from_crush() {
    // Minimal family supplying a controllable per-block feasibility α via
    // `max_feasible_step_size`. α is the configured value (or `None` ⇒ no limit).
    #[derive(Clone)]
    struct AlphaFamily {
        alpha: Option<f64>,
    }
    impl CustomFamily for AlphaFamily {
        fn evaluate(
            &self,
            block_states: &[ParameterBlockState],
        ) -> Result<FamilyEvaluation, String> {
            // Single-block fixture: the engine always passes exactly one block.
            assert_eq!(block_states.len(), 1);
            Ok(FamilyEvaluation {
                log_likelihood: 0.0,
                blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                    gradient: array![0.0],
                    hessian: SymmetricMatrix::Dense(array![[1.0]]),
                }],
            })
        }
        fn max_feasible_step_size(
            &self,
            block_states: &[ParameterBlockState],
            idx: usize,
            arr: &Array1<f64>,
        ) -> Result<Option<f64>, String> {
            // The configured α is returned regardless of the proposed step;
            // assert the engine hands us a well-formed single-block query.
            assert!(idx < block_states.len());
            assert!(!arr.is_empty());
            Ok(self.alpha)
        }
    }

    let states = vec![ParameterBlockState {
        beta: array![0.0],
        eta: array![0.0],
    }];
    let ranges = vec![(0usize, 1usize)];
    let step = array![1.0_f64];

    // No feasibility limit ⇒ α = 1.0 (fully feasible). At/above the threshold:
    // the legacy path runs unchanged.
    let healthy = AlphaFamily { alpha: None };
    let (alpha_healthy, _) =
        compute_joint_feasibility_alpha(&healthy, &states, &ranges, &step).unwrap();
    assert_eq!(alpha_healthy, 1.0, "no constraint ⇒ α = 1.0");
    assert!(
        alpha_healthy >= JOINT_FEASIBILITY_ALPHA_CRUSH_THRESHOLD,
        "healthy α must NOT trip the crush bypass (legacy path stays byte-identical)"
    );

    // A moderate limit just above the threshold is still NOT a crush: legacy
    // α-scaling applies, no reroute.
    let moderate = AlphaFamily {
        alpha: Some(2.0 * JOINT_FEASIBILITY_ALPHA_CRUSH_THRESHOLD),
    };
    let (alpha_moderate, _) =
        compute_joint_feasibility_alpha(&moderate, &states, &ranges, &step).unwrap();
    assert!(
        alpha_moderate >= JOINT_FEASIBILITY_ALPHA_CRUSH_THRESHOLD,
        "moderate α (2× threshold) must stay on the legacy path"
    );

    // The survival pathology: α ≈ 1e-4 on a binding monotone row. Below the
    // threshold ⇒ the bypass fires and the cone projection takes over.
    let crush = AlphaFamily { alpha: Some(1e-4) };
    let (alpha_crush, limiting) =
        compute_joint_feasibility_alpha(&crush, &states, &ranges, &step).unwrap();
    assert!(
        alpha_crush < JOINT_FEASIBILITY_ALPHA_CRUSH_THRESHOLD,
        "the survival pathology (α≈1e-4) must trip the crush bypass; got α={alpha_crush:.3e}"
    );
    assert_eq!(limiting, Some(0), "the binding block must be reported");
}

/// gam#2719. `α = 0` — a constraint row ACTIVE at the current iterate with the
/// proposed direction pointing strictly out of it — is an ANSWER about the
/// face, not a solver error.
///
/// It used to be a hard `Err`, and the caller answered it by shrinking the
/// trust radius. That cannot converge: the ratio `slack / −drift` is invariant
/// under `δ ↦ cδ` once its numerator is exactly zero, so every rung of the
/// ladder re-derives the same zero — which is why the survival location-scale
/// linkwiggle witness spends exactly `JOINT_TRUST_MAX_ATTEMPTS` feasibility
/// rejections per cycle. Worse, the two `alpha_would_crush` gates that route
/// this pathology to the magnitude-preserving cone projection read
/// `Err(_) => false`, so the most pathological case was the one DENIED the
/// rescue built for it.
#[test]
pub(crate) fn a_blocked_active_face_is_an_answer_not_a_solver_error() {
    use gam_problem::LinearInequalityConstraints;

    /// A family whose single block carries a real `β ≥ 0` cone and answers the
    /// barrier hook with the contract ratio test — so the fraction it reports
    /// responds to the direction, exactly as a production family's does.
    #[derive(Clone)]
    struct FaceFamily {
        cone: LinearInequalityConstraints,
    }
    impl CustomFamily for FaceFamily {
        fn evaluate(
            &self,
            block_states: &[ParameterBlockState],
        ) -> Result<FamilyEvaluation, String> {
            assert_eq!(block_states.len(), 1);
            Ok(FamilyEvaluation {
                log_likelihood: 0.0,
                blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                    gradient: array![0.0, 0.0],
                    hessian: SymmetricMatrix::Dense(array![[1.0, 0.0], [0.0, 1.0]]),
                }],
            })
        }
        fn max_feasible_step_size(
            &self,
            block_states: &[ParameterBlockState],
            idx: usize,
            delta: &Array1<f64>,
        ) -> Result<Option<f64>, String> {
            let limit = self
                .cone
                .max_contract_feasible_step(block_states[idx].beta.view(), delta.view())
                .map_err(|error| error.to_string())?;
            Ok(Some(limit.fraction))
        }
    }

    let family = FaceFamily {
        cone: LinearInequalityConstraints::new(
            array![[1.0_f64, 0.0], [0.0, 1.0]],
            Array1::<f64>::zeros(2),
        )
        .expect("cone fixture"),
    };
    // β sits exactly on the first face; the step leaves it, and moves freely on
    // the unconstrained coordinate.
    let states = vec![ParameterBlockState {
        beta: array![0.0, 1.0],
        eta: array![0.0],
    }];
    let ranges = vec![(0usize, 2usize)];

    // Walk the trust ladder the controller actually walks — quarter the step,
    // JOINT_TRUST_MAX_ATTEMPTS times — and watch what the rule answers.
    //
    // The ratio is INVARIANT under `δ ↦ cδ` while it is a ratio at all: the
    // drift falls geometrically, the slack stays exactly zero, and `0 / −drift`
    // is zero at every rung. Nothing the radius does can change that. The
    // ladder only ever terminates because the drift itself finally falls inside
    // the primal-feasibility contract, at which point the step stops being a
    // violation at all and is admitted whole. With `|drift| = 4^-k` that
    // happens at the first `k` with `4^-k ≤ 1e-8`, i.e. `k = 14` — ten rungs
    // AFTER the step became numerically indistinguishable from no step, and
    // before gam#2719 it never happened at all, because the ratio never
    // stopped being refused.
    let mut step = array![-1.0_f64, 5.0];
    let mut first_admitting_rung = None;
    for attempt in 0..JOINT_TRUST_MAX_ATTEMPTS_FOR_TEST {
        let (alpha, limiting) = compute_joint_feasibility_alpha(&family, &states, &ranges, &step)
            .unwrap_or_else(|e| panic!("attempt {attempt} must be answered, not refused: {e}"));
        if alpha == 0.0 {
            assert!(
                first_admitting_rung.is_none(),
                "the answer must not oscillate: rung {attempt} blocks after rung {:?} admitted",
                first_admitting_rung
            );
            assert_eq!(limiting, Some(0), "the blocking block must be reported");
            assert!(
                alpha < JOINT_FEASIBILITY_ALPHA_CRUSH_THRESHOLD,
                "a blocked face must trip the crush gate that routes it to the projection"
            );
        } else {
            assert_eq!(alpha, 1.0, "rung {attempt} must admit the step whole");
            first_admitting_rung.get_or_insert(attempt);
        }
        step.mapv_inplace(|value| value * 0.25);
    }
    assert_eq!(
        first_admitting_rung,
        Some(14),
        "the ladder must re-derive the same zero until the drift enters the \
         contract band, and cross exactly where 4^-k reaches 1e-8"
    );

    // And the limiter must NOT scale the step to zero: everything the face does
    // not block is the magnitude the cone projection exists to preserve.
    let mut trial = array![-1.0_f64, 5.0];
    let outcome = apply_joint_feasibility_limit(&family, &states, &ranges, &mut trial)
        .expect("a blocked face is an answer");
    assert_eq!(
        outcome,
        JointFeasibilityLimit::BlockedByActiveFace { block: Some(0) }
    );
    assert_eq!(
        trial,
        array![-1.0_f64, 5.0],
        "a blocked step must be handed to the projection intact, not annihilated"
    );

    // Positive control on the same fixture: a drift below the feasibility
    // contract off the SAME active face is admitted whole, and a healthy
    // interior step is still scaled by the ordinary fraction-to-boundary.
    let (in_band, _) = compute_joint_feasibility_alpha(
        &family,
        &states,
        &ranges,
        &array![-1.0e-18_f64, 5.0],
    )
    .expect("an in-band drift keeps a feasible origin");
    assert_eq!(in_band, 1.0);

    let interior = vec![ParameterBlockState {
        beta: array![0.25_f64, 1.0],
        eta: array![0.0],
    }];
    let mut healthy = array![-1.0_f64, 0.0];
    let scaled = apply_joint_feasibility_limit(&family, &interior, &ranges, &mut healthy)
        .expect("an interior iterate is answered");
    assert_eq!(
        scaled,
        JointFeasibilityLimit::Scaled {
            alpha: 0.25,
            block: Some(0)
        }
    );
    assert_eq!(healthy, array![-0.25_f64, 0.0]);
}

/// Mirror of `JOINT_TRUST_MAX_ATTEMPTS` in `exact_joint_fit`: the number of
/// rungs the trust ladder spends per cycle, and therefore the number of times
/// the witness fit re-derived the same zero.
const JOINT_TRUST_MAX_ATTEMPTS_FOR_TEST: usize = 24;

/// gam#2695. `rho -> 1` as `|d| -> 0` is a property of the MODEL being the
/// objective's model — both sides of the ratio become the same first-order
/// term. A ladder that shrinks and leaves `rho` parked away from 1 is
/// therefore reporting a first-order disagreement, which no radius repairs.
///
/// The numbers here are the measured medians per decade from the #2695
/// witness's own trust-region trace (survival location-scale linkwiggle,
/// 4,964 log lines): flat at roughly `-0.07` from `|d| = 1e-3` down to
/// `1e-8`.
#[test]
pub(crate) fn a_trust_ratio_that_ignores_refinement_is_named_a_model_fault() {
    let measured = [
        (1.0e-3_f64, -0.1003_f64),
        (1.0e-4, -0.0906),
        (1.0e-5, -0.0698),
        (1.0e-6, -0.0697),
        (1.0e-7, -0.1080),
        (1.0e-8, -0.0918),
    ];
    let mut witness = TrustRatioRefinementWitness::default();
    for (step, rho) in measured {
        witness.observe(step, rho, 1.0);
    }
    let reason = witness
        .model_inconsistency()
        .expect("a ratio flat at -0.07 over five decades must be called out");
    assert!(
        reason.contains("first-order disagreement"),
        "the verdict must name the fault, got: {reason}"
    );
    assert!(
        reason.contains("-9.180000e-2") || reason.contains("9.180000e-2"),
        "the verdict must carry the finest-step rho, got: {reason}"
    );
}

/// The converse, and the reason this cannot fire on a healthy solve: a model
/// that IS the objective's model has `rho` climb to 1 as the step shrinks, and
/// the witness stays silent no matter how ugly the coarse end was.
#[test]
pub(crate) fn a_trust_ratio_that_converges_to_one_is_not_a_model_fault() {
    let mut witness = TrustRatioRefinementWitness::default();
    for (step, rho) in [
        (1.0e-1_f64, -3.4_f64),
        (1.0e-2, 0.21),
        (1.0e-3, 0.83),
        (1.0e-4, 0.98),
        (1.0e-5, 0.999),
    ] {
        witness.observe(step, rho, 1.0);
    }
    assert_eq!(witness.model_inconsistency(), None);
}

/// Two guards against a false accusation. A ladder that never refined cannot
/// speak about a limit, and neither can one whose ratios were noise over noise
/// — `predicted_reduction <= 0` attempts are not observations of a ratio at
/// all, so they must not establish the span either.
#[test]
pub(crate) fn a_model_fault_needs_a_refinement_span_of_real_observations() {
    let mut narrow = TrustRatioRefinementWitness::default();
    narrow.observe(1.0e-3, -0.07, 1.0);
    narrow.observe(5.0e-4, -0.07, 1.0);
    assert_eq!(
        narrow.model_inconsistency(),
        None,
        "half a decade of shrinking says nothing about a limit"
    );

    let mut single = TrustRatioRefinementWitness::default();
    single.observe(1.0e-8, -0.07, 1.0);
    assert_eq!(single.model_inconsistency(), None);

    // The wide end is a real observation; the fine end is a non-positive
    // prediction, which is not a ratio. Without it the span is zero.
    let mut noise_only = TrustRatioRefinementWitness::default();
    noise_only.observe(1.0e-3, -0.07, 1.0);
    noise_only.observe(1.0e-9, -0.07, -1.0e-14);
    noise_only.observe(1.0e-9, -0.07, f64::NAN);
    assert_eq!(
        noise_only.model_inconsistency(),
        None,
        "a non-positive or non-finite predicted reduction is not an observation of rho"
    );

    // Add one genuine fine observation and the same ladder now speaks.
    noise_only.observe(1.0e-9, -0.07, 1.0);
    assert!(noise_only.model_inconsistency().is_some());
}

/// gam#979 (per-block exact-Newton arm; the bernoulli marginal-slope binary
/// path). The per-block left-hand side is `lhs = H_data + S` with `S ⪰ 0` an
/// over-smoothed block penalty. A naive Gershgorin bound on the *penalized*
/// matrix `lhs` (computed inline below) reads a spurious huge-negative `λ_min`
/// because `S`'s large off-diagonals are balanced by equally large diagonals →
/// adds a giant ridge → collapses every per-block Newton step (the survival-hang
/// fingerprint). The PSD-penalized variant
/// [`stabilize_exact_newton_penalized_lhs_in_place`] must bound the shift by the
/// DATA Hessian's curvature (`exact_newton_stabilizing_shift_psd_penalized`)
/// instead, leaving the step well-scaled.
#[test]
pub(crate) fn per_block_penalized_shift_stays_data_scaled_under_oversmoothed_penalty() {
    // Data Hessian with one NEGATIVE eigenvalue along (1,−1,0) (the concave
    // entry-survival term makes the per-block data Hessian indefinite away from
    // the optimum). Crucially that negative direction lies in `ker(S)` of the
    // over-smoothed penalty below, so the penalty does NOT lift it — the
    // penalized matrix `lhs` stays genuinely indefinite, the no-shift Cholesky
    // FAILS, and the shift branch (with its Gershgorin bound) actually runs. On
    // a PD matrix the shared fast path returns `None` before Gershgorin is ever
    // consulted, which is exactly why the bug only bites an indefinite cycle.
    //
    // `h_data = I − 1.4·(1,−1,0)(1,−1,0)ᵀ/2`: eigenvalue 1 − 1.4 = −0.4 along
    // (1,−1,0)/√2, +1.0 on the orthogonal complement (curvature scale ≈ 1).
    let h_data = array![
        [1.0 - 0.7, 0.7, 0.0],
        [0.7, 1.0 - 0.7, 0.0],
        [0.0, 0.0, 1.0],
    ];

    // Heavily over-smoothed PSD penalty: a rank-1 `λ·vvᵀ` with `v = (1,1,1)` and
    // `λ ≈ 1e7`. It is PSD (single eigenvalue 3λ along (1,1,1); zero on the
    // orthogonal complement, which CONTAINS the data's negative direction
    // (1,−1,0)). Its large off-diagonals `λ·v_i v_j` are balanced by equally
    // large diagonals `λ·v_i²`, so the matrix is exactly PSD — but the per-row
    // Gershgorin `diag − radius = λ(v_i² − v_i·Σ_{j≠i}|v_j|) = λ(1 − 2) = −λ` is
    // hugely negative. This is the exact shape that fools plain Gershgorin into
    // reading a spurious ~−λ `λ_min` even though `S` adds NO indefiniteness.
    let lam = 1.0e7_f64;
    let s = &array![[1.0_f64, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0],] * lam;

    let lhs = &h_data + &s;

    // Sanity: the penalized matrix is genuinely indefinite (Cholesky fails), so
    // the shift branch runs rather than the PD fast path.
    assert!(
        lhs.cholesky(Side::Lower).is_err(),
        "penalized lhs must stay indefinite along ker(S) ∋ (1,−1,0) so the shift branch engages"
    );

    let ridge_floor = 1.0e-12_f64;

    // ── Naive penalized-Gershgorin shift (the bug) ──────────────────────────
    // Gershgorin lower bound on the PENALIZED matrix `lhs = H_data + S`:
    //   min_i (lhs_ii − Σ_{j≠i} |lhs_ij|).
    // The over-smoothed `S` drives this hugely negative (~−2λ), so the lifting
    // shift `floor − g` is ~λ-scale — the spurious ridge that froze the survival
    // per-block Newton. We compute it directly here (rather than via the now
    // deleted plain-Gershgorin wrapper) so the contrast is explicit and the
    // test does not depend on the data-bounded fast path's Cholesky outcome.
    let p = lhs.nrows();
    let naive_gershgorin_min = (0..p)
        .map(|i| {
            let radius: f64 = (0..p).filter(|&j| j != i).map(|j| lhs[[i, j]].abs()).sum();
            lhs[[i, i]] - radius
        })
        .fold(f64::INFINITY, f64::min);
    assert!(
        naive_gershgorin_min < -1.0e6,
        "over-smoothed penalty must make the naive penalized-Gershgorin bound spuriously huge-negative; got {naive_gershgorin_min:.3e}"
    );
    let naive_shift = ridge_floor.max(1e-15) - naive_gershgorin_min;
    assert!(
        naive_shift > 1.0e6,
        "naive penalized-Gershgorin shift should read the spurious ~λ ridge; got {naive_shift:.3e}",
    );

    // ── PSD-penalized shift (the fix): Gershgorin bounded by the data Hessian.
    let psd_shift =
        exact_newton_stabilizing_shift_psd_penalized(&lhs, &h_data, ridge_floor).unwrap_or(0.0);

    // The data Hessian's most-negative eigenvalue is −0.4, so the data-bounded
    // shift stays O(data scale) (a few units), NOT the ~1e7 penalty scale.
    assert!(
        psd_shift < 10.0,
        "PSD-penalized shift must stay O(data scale), NOT the ~{lam:.0e} penalty scale; got {psd_shift:.3e}",
    );
    // And it must lift the genuine data indefiniteness (it is positive).
    assert!(
        psd_shift > 0.0,
        "PSD-penalized shift must still lift the data Hessian's negative eigenvalue; got {psd_shift:.3e}"
    );
    // Concretely: the data-bounded shift is ≥ 5 orders of magnitude smaller than
    // the spurious naive one.
    assert!(
        psd_shift * 1.0e5 < naive_shift,
        "PSD-penalized shift ({psd_shift:.3e}) must be ≥1e5× smaller than the spurious naive shift ({naive_shift:.3e})",
    );

    // And the shift restores positive (semi)definiteness: by Weyl,
    // `λ_min(lhs + δI) ≥ λ_min(H_data) + δ ≥ λ_min(H_data) − gershgorin_min(H_data) ≥ 0`,
    // because `λ_min(H_data) ≥ gershgorin_min(H_data)`. So the shift covers the
    // data Hessian's most-negative eigenvalue. Verify the data-Gershgorin bound
    // the shift is built from is at least as negative as `H_data`'s true λ_min,
    // and that `lhs + (δ + margin)·I` is PD (the floor makes the borderline
    // λ_min = 0 case strictly PD downstream; we add a tiny margin here so the
    // numerical Cholesky is unambiguous).
    let data_gershgorin_min = (0..p)
        .map(|i| {
            let radius: f64 = (0..p)
                .filter(|&j| j != i)
                .map(|j| h_data[[i, j]].abs())
                .sum();
            h_data[[i, i]] - radius
        })
        .fold(f64::INFINITY, f64::min);
    assert!(
        psd_shift >= -data_gershgorin_min - 1e-9,
        "PSD-penalized shift ({psd_shift:.3e}) must cover the data-Gershgorin bound ({data_gershgorin_min:.3e})"
    );
    let mut stabilized = lhs.clone();
    for d in 0..stabilized.nrows() {
        stabilized[[d, d]] += psd_shift + 1e-6;
    }
    assert!(
        stabilized.cholesky(Side::Lower).is_ok(),
        "stabilized penalized lhs must be PD after the PSD-penalized shift",
    );
}

/// gam#3660. The stabilizing shift is the minimal PD shift `δ* = −λ_min` to the
/// Cholesky certificate's own resolution `floor`, not to a fixed fraction of the
/// Gershgorin bracket. The fixture is barely indefinite (`λ_min = −1e-6`) with
/// dense O(1) coupling: `A = Q·diag(1, 1, −1e-6)·Qᵀ` with the Householder
/// reflector `Q = I − (2/3)·11ᵀ`. Its Gershgorin bound is `−0.111`, so a fixed 12
/// halvings of that bracket return about `2.7e-5`, 27 times `δ*`.
#[test]
pub(crate) fn stabilizing_shift_resolves_barely_indefinite_hessian_to_the_pivot_floor_3660() {
    let lambda_min = -1.0e-6_f64;
    let q = Array2::<f64>::eye(3) - Array2::<f64>::from_elem((3, 3), 2.0 / 3.0);
    let d = Array2::from_diag(&array![1.0_f64, 1.0, lambda_min]);
    let a = q.dot(&d).dot(&q.t());
    let gershgorin_min = (0..3)
        .map(|i| {
            let radius: f64 = (0..3).filter(|&j| j != i).map(|j| a[[i, j]].abs()).sum();
            a[[i, i]] - radius
        })
        .fold(f64::INFINITY, f64::min);
    assert!(
        gershgorin_min < -0.1,
        "the fixture's Gershgorin bracket must be O(1) loose; got {gershgorin_min:.3e}"
    );
    let ridge_floor = 1.0e-12_f64;
    let max_diagonal = (0..3).fold(0.0_f64, |m, i| m.max(a[[i, i]].abs()));
    let floor = ridge_floor.max(gam_linalg::roundoff::accumulation_growth(4) * max_diagonal);

    let shift = exact_newton_stabilizing_shift_psd_penalized(&a, &a, ridge_floor)
        .expect("an indefinite Hessian must get a stabilizing shift");

    let delta_star = -lambda_min;
    // The eigenvalues of the assembled `a` differ from `diag` by rounding of
    // order `ε·‖a‖`, far below `floor`.
    let rounding = 16.0 * f64::EPSILON;
    assert!(
        shift >= delta_star + floor - 2.0 * floor - rounding,
        "the shift must lift λ_min = {lambda_min:.1e}; got {shift:.6e}"
    );
    assert!(
        shift <= delta_star + 3.0 * floor + rounding,
        "the shift must be the minimal PD shift {delta_star:.1e} to within 3·floor = {:.1e}; got {shift:.6e} ({:.1}×δ*)",
        3.0 * floor,
        shift / delta_star
    );
    let mut shifted = a.clone();
    for i in 0..3 {
        shifted[[i, i]] += shift;
    }
    assert!(
        shifted.cholesky(Side::Lower).is_ok(),
        "the shifted Hessian must be Cholesky-factorable"
    );
}

#[test]
pub(crate) fn joint_solver_ridge_stabilizes_dense_indefinite_coupled_hessian() {
    let family = TwoBlockJointConstrainedFamily { coupling: 2.0 };
    let source = JointHessianSource::Dense(array![[1.0, 2.0], [2.0, 1.0]]);
    let ranges = vec![(0, 1), (1, 2)];
    let s_lambdas = vec![Array2::zeros((1, 1)), Array2::zeros((1, 1))];
    let ridge = stabilized_joint_solver_diagonal_ridge(
        &family,
        &source,
        &ranges,
        &s_lambdas,
        JOINT_TRACE_STABILITY_RIDGE,
        1e-12,
        None,
    );

    assert!(
        ridge > 1.0,
        "dense joint solver ridge should lift the negative eigenvalue; got {ridge}"
    );
    let mut stabilized = match source {
        JointHessianSource::Dense(matrix) => matrix,
        JointHessianSource::Operator { .. } => {
            panic!("dense joint solver fixture must use a dense Hessian source")
        }
    };
    add_joint_penalty_to_matrix(&mut stabilized, &ranges, &s_lambdas, ridge, None);
    let min_eval = 0.5
        * (stabilized[[0, 0]] + stabilized[[1, 1]]
            - ((stabilized[[0, 0]] - stabilized[[1, 1]]).powi(2)
                + 4.0 * stabilized[[0, 1]].powi(2))
            .sqrt());
    assert!(
        min_eval > 0.0,
        "stabilized dense joint Hessian should be SPD; min_eval={min_eval}"
    );
}

#[test]
pub(crate) fn outergradient_uses_joint_surrogate_formultiblock_diagonal_family() {
    let spec0 = ParameterBlockSpec {
        name: "block0".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
            [1.0],
            [1.0]
        ])),
        offset: array![0.0, 0.0],
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(1))],
        nullspace_dims: vec![],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let spec1 = ParameterBlockSpec {
        name: "block1".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
            [1.0],
            [1.0]
        ])),
        offset: array![0.0, 0.0],
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(1))],
        nullspace_dims: vec![],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let options = BlockwiseFitOptions {
        use_remlobjective: true,
        ridge_floor: 1e-10,
        outer_max_iter: 1,
        ..BlockwiseFitOptions::default()
    };
    let penalty_counts = vec![1usize, 1usize];
    let rho = array![0.0, 0.0];

    let result = outerobjective_andgradient(
        &TwoBlockJointSurrogateFamily,
        &[spec0, spec1],
        &options,
        &penalty_counts,
        &rho,
        None,
    );
    assert!(
        result.is_ok(),
        "default joint multi-block surrogate path should succeed without blockwise dW callbacks: {:?}",
        result.err()
    );
}

#[test]
pub(crate) fn exact_newton_pseudo_laplace_objective_uses_logdet_h_without_logdet_s() {
    let spec = ParameterBlockSpec {
        name: "pseudo_laplace".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let options = BlockwiseFitOptions {
        use_remlobjective: true,
        ridge_floor: 0.0,
        compute_covariance: false,
        ..BlockwiseFitOptions::default()
    };
    let fit = fit_custom_family(
        &OneBlockPseudoLaplaceExactFamily { target: 1.5 },
        &[spec],
        &options,
    )
    .expect("pseudo-laplace exact-newton fit");
    let expected = 0.5 * 2.0_f64.ln();
    assert!(
        (fit.penalized_objective().expect("objective present") - expected).abs() < 1e-8,
        "pseudo-Laplace objective mismatch: got {:?}, expected {}",
        fit.penalized_objective(),
        expected
    );
}

#[test]
pub(crate) fn exact_newton_joint_psi_hook_can_supply_fixed_beta_termswithout_quadratic_spsi() {
    let spec = ParameterBlockSpec {
        name: "psi_hook".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let deriv = CustomFamilyBlockPsiDerivative {
        penalty_index: None,
        x_psi: Array2::zeros((1, 1)),
        s_psi: Array2::zeros((1, 1)),
        s_psi_components: None,
        s_psi_penalty_components: None,
        x_psi_psi: None,
        s_psi_psi: None,
        s_psi_psi_components: None,
        s_psi_psi_penalty_components: None,
        implicit_operator: None,
        implicit_axis: 0,
        implicit_group_id: None,
    };
    let hyper_layout = test_design_hyper_layout(vec![vec![deriv]]);
    let result = evaluate_custom_family_joint_hyper(
        &OneBlockExactPsiHookFamily,
        &[spec],
        &BlockwiseFitOptions {
            use_remlobjective: true,
            compute_covariance: false,
            ..BlockwiseFitOptions::default()
        },
        &Array1::zeros(0),
        &hyper_layout,
        None,
        EvalMode::ValueAndGradient,
    )
    .expect("joint hyper eval with exact joint psi hook");
    assert_eq!(result.gradient.len(), 1);
    assert!(
        (result.gradient[0] - 3.5).abs() < 1e-12,
        "expected family-supplied joint psi term, got {}",
        result.gradient[0]
    );
}

#[test]
pub(crate) fn pseudo_laplace_exact_newton_rejects_indefinite_hessian() {
    // #748: an indefinite joint coefficient Hessian (here a 1×1 block with
    // H=-1) is a real defect — a mis-signed / non-convex curvature, or a β
    // that is not at the inner block optimum. The strict pseudo-Laplace
    // REML logdet must REJECT such a ρ-trial, not mask it. The earlier path
    // returned `log|H + δI|` with δ escalated to 10 (so H+δI=[[9]],
    // logdet=log 9) and let the fit "succeed" — but the analytic REML
    // gradient still used `tr((H+S_λ)⁻¹·)` on the un-ridged H, so value and
    // gradient described two different objectives. Rejecting is the honest
    // signal: the outer optimizer steps back instead of optimizing a biased,
    // δ-shifted surface. The fit therefore now ERRORS where it formerly
    // returned a masked result.
    let spec = ParameterBlockSpec {
        name: "indefinite".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let result = fit_custom_family(
        &OneBlockIndefinitePseudoLaplaceFamily,
        &[spec],
        &BlockwiseFitOptions {
            use_remlobjective: true,
            compute_covariance: false,
            ..BlockwiseFitOptions::default()
        },
    );
    let err = result
            .expect_err(
                "strict pseudo-Laplace must reject the indefinite Hessian H=[[-1]], not δ-ridge mask it",
            )
            .to_string();
    assert!(
        err.contains("indefinite") || err.contains("below -tol"),
        "rejection error should name the indefiniteness; got: {err}",
    );
}

#[test]
pub(crate) fn active_face_logdet_ignores_constraint_normal_indefiniteness() {
    // The first coefficient is fixed by the active row. Its negative curvature
    // is normal to the integration manifold and must not make the one-dimensional
    // tangent Laplace determinant fail.
    let h = array![[-4.0, 0.0], [0.0, 3.0]];
    assert!(
        stable_logdet(&h).is_err(),
        "the full-space Cholesky witness must be indefinite",
    );
    let active = ActiveLinearConstraintBlock {
        a: array![[1.0, 0.0]],
    };
    let full_correction = 2.0 * 5.0_f64.ln();
    let logdet = active_face_logdet(
        &h,
        &[],
        &[],
        Some(&active),
        false,
        10,
        full_correction,
    )
    .expect("active-face determinant should use only positive tangent curvature");
    let expected = 3.0_f64.ln() + 5.0_f64.ln();
    assert!(
        (logdet - expected).abs() < 1e-12,
        "active-face logdet={logdet}, expected={expected}",
    );

    let spec = ParameterBlockSpec {
        name: "active-face-penalty".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(Array2::eye(2))),
        offset: Array1::zeros(2),
        penalties: vec![PenaltyMatrix::Dense(array![[2.0, 0.0], [0.0, 3.0]])],
        nullspace_dims: vec![0],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(Array1::zeros(2)),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let penalty_logdet =
        active_face_penalty_logdet(&[spec], &[(0, 2)], &[array![0.0]], &active)
            .expect("active-face penalty determinant should decompose")
            .expect("the tangent is non-empty");
    assert!(
        (penalty_logdet - 3.0_f64.ln()).abs() < 1e-12,
        "active-face penalty logdet={penalty_logdet}, expected={}",
        3.0_f64.ln(),
    );
}

#[test]
pub(crate) fn active_face_logdet_indefinite_tangent_is_infeasible_not_fatal() {
    // gam#979 survival marginal-slope seed-κ saddle. Here the negative curvature
    // is in the FREE tangent direction (the second axis, curvature −4), not
    // pinned by the active row — so the constrained mode is genuinely NOT a
    // Laplace mode. The value-side convention returns +∞ (this ρ/κ is infeasible
    // for the Laplace approximation) so the outer REML/κ optimizer rejects the
    // evaluation, instead of the fatal Cholesky error that stranded the whole
    // fit at the seed. Mirror of gam#2336's indefinite ⇒ +∞ convention.
    let h = array![[3.0, 0.0], [0.0, -4.0]];
    let active = ActiveLinearConstraintBlock {
        a: array![[1.0, 0.0]],
    };
    let logdet = active_face_logdet(
        &h,
        &[],
        &[],
        Some(&active),
        false,
        10,
        0.0,
    )
    .expect("an indefinite tangent must yield a value (+inf), not a fatal error");
    assert!(
        logdet.is_infinite() && logdet > 0.0,
        "indefinite constrained mode must return +inf (infeasible), got {logdet}",
    );
}

#[test]
pub(crate) fn pseudo_laplace_exact_newton_symmetrizes_nearly_symmetrichessian() {
    let spec = ParameterBlockSpec {
        name: "nearly_symmetric".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
            [1.0, 0.0],
            [0.0, 1.0]
        ])),
        offset: array![0.0, 0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0, 0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let fit = fit_custom_family(
        &OneBlockNearlySymmetricPseudoLaplaceFamily,
        &[spec],
        &BlockwiseFitOptions {
            use_remlobjective: true,
            compute_covariance: false,
            ..BlockwiseFitOptions::default()
        },
    )
    .expect("nearly symmetric pseudo-laplace Hessian should be accepted after symmetrization");
    assert!(
        fit.penalized_objective().is_some_and(f64::is_finite),
        "expected finite pseudo-laplace objective, got {:?}",
        fit.penalized_objective()
    );
}

#[test]
pub(crate) fn block_solve_sparse_matches_dense() {
    let x_dense = array![
        [1.0, 0.0, 2.0],
        [0.0, 3.0, 0.0],
        [4.0, 0.0, 5.0],
        [0.0, 6.0, 0.0]
    ];
    let y_star = array![1.0, -1.0, 0.5, 2.0];
    let w = array![1.0, 0.5, 2.0, 1.5];
    let s_lambda = Array2::<f64>::eye(3) * 0.1;

    let mut triplets = Vec::new();
    for i in 0..x_dense.nrows() {
        for j in 0..x_dense.ncols() {
            let v = x_dense[[i, j]];
            if v != 0.0 {
                triplets.push(Triplet::new(i, j, v));
            }
        }
    }
    let x_sparse = SparseColMat::try_new_from_triplets(4, 3, &triplets)
        .expect("sparse matrix build should succeed");

    let beta_dense = solve_blockweighted_system(
        &DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x_dense.clone())),
        &y_star,
        &w,
        &s_lambda,
        1e-12,
    )
    .expect("dense solve should succeed");

    let beta_sparse = solve_blockweighted_system(
        &DesignMatrix::from(x_sparse),
        &y_star,
        &w,
        &s_lambda,
        1e-12,
    )
    .expect("sparse solve should succeed");

    for j in 0..beta_dense.len() {
        assert!(
            (beta_dense[j] - beta_sparse[j]).abs() < 1e-10,
            "dense/sparse mismatch at {}: {} vs {}",
            j,
            beta_dense[j],
            beta_sparse[j]
        );
    }
}

/// The block solver factorizes ONE assembled system with the symmetric
/// algorithm fallback `LLᵀ → LDLᵀ → LBLᵀ` (Bunch–Kaufman): when the penalized
/// normal matrix is indefinite, Cholesky is rejected and an indefinite-capable
/// factorization takes over, still returning the exact solution. The former
/// eight-step ridge-ESCALATION retry was deliberately retired — escalating the
/// ridge past `ridge_floor` changes the solved system (hence the fitted β̂ and
/// the REML/LAML estimand), a shortcut this solver no longer takes; a genuinely
/// singular system is now surfaced rather than silently biased.
///
/// Fixture: column 1 of the design is identically zero, so `XᵀWX` carries no
/// curvature there, and a negative penalty makes the assembled system
/// indefinite (one negative eigenvalue) but non-singular. Cholesky rejects it;
/// the fallback resolves `β₀ = 2` from the informative column and leaves the
/// unidentified `β₁` at zero because its right-hand side is zero.
#[test]
pub(crate) fn block_solve_falls_backwhen_llt_rejects_indefinite_system() {
    let x_dense = array![[1.0, 0.0], [0.0, 0.0]];
    let y_star = array![2.0, 0.0];
    let w = array![1.0, 1.0];
    let s_lambda = array![[0.0, 0.0], [0.0, -0.5]];

    let beta = solve_blockweighted_system(
        &DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x_dense)),
        &y_star,
        &w,
        &s_lambda,
        1e-12,
    )
    .expect("fallback solve should succeed");

    assert!(beta.iter().all(|v| v.is_finite()));
    assert!(
        (beta[0] - 2.0).abs() < 1e-10,
        "unexpected solved coefficient"
    );
    assert!(
        beta[1].abs() < 1e-8,
        "unidentified coefficient should stay near zero"
    );
}

#[test]
pub(crate) fn exact_newton_block_enforces_linear_constraints() {
    let spec = ParameterBlockSpec {
        name: "exact_block".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![1.5]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let family = OneBlockConstrainedExactFamily {
        target: 0.0,
        lower: 1.0,
    };
    let fit = fit_custom_family(&family, &[spec], &BlockwiseFitOptions::default())
        .expect("constrained exact-newton fit");

    // The reported coefficient is the TRUNCATED POSTERIOR MEAN, not the mode.
    // SPEC: "Posterior mean must always be the default (never MAP)", and
    // `fixed_constrained_fit_reports_truncated_mean_and_retains_boundary_mode`
    // is named for exactly this pair. This test used to assert the mode and
    // read the mean, so it was red on main against a fit that was right.
    //
    // Here the closed form is available and pins the value far harder than the
    // old assertion did. The likelihood is `-1/2 (beta - 0)^2` with unit exact
    // curvature and no penalty, so the unconstrained posterior is N(0, 1); the
    // constraint `beta >= 1` truncates it at one standard deviation. The mean of
    // a standard normal truncated to `z >= a` is the inverse Mills ratio
    // `phi(a) / (1 - Phi(a))`, which at `a = 1` is
    //
    //     phi(1) = 0.24197072451914337
    //     1 - Phi(1) = 0.15865525393145707
    //     phi(1) / (1 - Phi(1)) = 1.5251352761609812
    //
    // and that is the value the solver returns, to the last bit.
    const TRUNCATED_MEAN_AT_ONE_SIGMA: f64 = 1.525_135_276_160_981_2;
    let beta = fit.block_states[0].beta[0];
    assert!(
        (beta - TRUNCATED_MEAN_AT_ONE_SIGMA).abs() < 1e-9,
        "reported coefficient must be the truncated posterior mean \
         phi(1)/(1-Phi(1))={TRUNCATED_MEAN_AT_ONE_SIGMA}, got {beta}"
    );

    // What "enforces linear constraints" actually claims, kept and stated
    // against the object that carries it: the retained boundary MODE sits on
    // the bound, and the reported coefficient is the persisted posterior-mean
    // identity rather than an independently computed number that happens to
    // agree.
    let constrained = fit
        .geometry
        .as_ref()
        .and_then(|geometry| geometry.constrained_posterior.as_ref())
        .expect("a constrained fit must persist its constrained-posterior geometry");
    assert!(
        (constrained.mode[0] - 1.0).abs() < 1e-8,
        "the constrained MODE must sit on the lower bound, got {}",
        constrained.mode[0],
    );
    assert!(
        constrained
            .unconstrained_center()
            .expect("available constrained posterior centre")[0]
            .abs() < 1e-8,
        "the unconstrained centre is the target 0.0, got {}",
        constrained
            .unconstrained_center()
            .expect("available constrained posterior centre")[0],
    );
    assert_eq!(
        fit.block_states[0].beta,
        constrained
            .posterior_mean()
            .expect("available constrained posterior mean"),
        "the reported coefficient and the persisted posterior identity must agree",
    );
    assert!(
        beta > constrained.mode[0],
        "a lower-truncated posterior mean must lie strictly above its boundary mode",
    );
}

#[test]
pub(crate) fn extract_simple_lower_bounds_accepts_axis_aligned_rows() {
    let constraints = ConstraintSet::Dense(LinearInequalityConstraints {
        a: array![[1.0, 0.0], [0.0, 2.0], [3.0, 0.0]],
        b: array![0.25, 1.0, 1.5],
    });
    let bounds = extract_simple_lower_bounds(&constraints, 2)
        .expect("lower-bound extraction should succeed")
        .expect("axis-aligned rows should map to lower bounds");
    assert_relative_eq!(bounds.lower_bounds[0], 0.5, epsilon = 1e-12);
    assert_relative_eq!(bounds.lower_bounds[1], 0.5, epsilon = 1e-12);
    assert_eq!(bounds.coeff_to_row, vec![Some(2), Some(1)]);
}

#[test]
pub(crate) fn extract_simple_lower_bounds_rejects_coupled_rows() {
    let constraints = ConstraintSet::Dense(LinearInequalityConstraints {
        a: array![[1.0, 1.0]],
        b: array![0.0],
    });
    assert!(
        extract_simple_lower_bounds(&constraints, 2)
            .expect("lower-bound extraction should not error on valid shapes")
            .is_none(),
        "coupled rows must stay on the generic linear-constraint path"
    );
}

#[test]
pub(crate) fn constrained_exact_newton_indefinite_hessian_uses_stabilized_delta_solve() {
    let spec = ParameterBlockSpec {
        name: "exact_block".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![1.5]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let states = vec![ParameterBlockState {
        beta: array![1.5],
        eta: array![1.5],
    }];
    let constraints = ConstraintSet::Dense(LinearInequalityConstraints {
        a: array![[1.0]],
        b: array![1.0],
    });
    let hessian = SymmetricMatrix::Dense(array![[-1.0]]);
    let updater = ExactNewtonBlockUpdater {
        gradient: &array![-1.0],
        hessian: &hessian,
    };
    let s_lambda = Array2::zeros((1, 1));
    let update = updater
        .compute_update_step(&BlockUpdateContext {
            family: &OneBlockConstrainedIndefiniteHessianFamily,
            states: &states,
            spec: &spec,
            block_idx: 0,
            s_lambda: &s_lambda,
            options: &BlockwiseFitOptions::default(),
            linear_constraints: Some(&constraints),
            cached_active_set: None,
        })
        .expect("indefinite constrained exact-newton update should be stabilized");
    assert_relative_eq!(update.beta_new_raw[0], 1.0, epsilon = 1e-12);
    assert_eq!(update.active_set, Some(vec![0]));
}

#[test]
pub(crate) fn quadratic_linear_constraints_release_positive_kkt_systemmultiplier() {
    // max ll with exact Newton equivalent to minimizing
    // 0.5 * x^2 - rhs*x with rhs=1 under 0 <= x <= 0.1.
    // At x=0, active-set KKT solve gives lambda_sys=+1 for the lower bound,
    // which must be released (lambda_true = -lambda_sys).
    let hessian = array![[1.0]];
    let rhs = array![1.0];
    let beta_start = array![0.0];
    let constraints = LinearInequalityConstraints {
        a: array![[1.0], [-1.0]],
        b: array![0.0, -0.1],
    };

    let (beta, active) =
        solve_quadratic_with_linear_constraints(&hessian, &rhs, &beta_start, &constraints, None)
            .expect("constrained quadratic solve should succeed");

    assert!(
        (beta[0] - 0.1).abs() <= 1e-10,
        "expected constrained optimum at upper bound 0.1, got {}",
        beta[0]
    );
    assert_eq!(active.len(), 1);
}

#[test]
pub(crate) fn quadratic_linear_constraints_ignore_near_tangential_inactiverows() {
    let hessian = array![[1.0, 0.0], [0.0, 1.0]];
    let rhs = array![1.0, 0.0];
    let beta_start = array![0.0, 0.0];
    let constraints = LinearInequalityConstraints {
        a: array![[-1e-16, 1.0]],
        b: array![-1.0],
    };

    let (beta, active) =
        solve_quadratic_with_linear_constraints(&hessian, &rhs, &beta_start, &constraints, None)
            .expect("near-tangential inactive row should not block the quadratic step");

    assert!(
        (beta[0] - 1.0).abs() <= 1e-12,
        "expected unconstrained x-solution of 1.0, got {}",
        beta[0]
    );
    assert!(
        beta[1].abs() <= 1e-12,
        "expected zero y-solution, got {}",
        beta[1]
    );
    assert!(active.is_empty(), "no row should become active");
}

#[test]
pub(crate) fn quadratic_linear_constraints_projectwarm_activerows_back_to_boundary() {
    let hessian = array![[2.0]];
    let rhs = array![0.0];
    let beta_start = array![1e-9];
    let constraints = LinearInequalityConstraints {
        a: array![[1.0]],
        b: array![0.0],
    };

    let (beta, active) = solve_quadratic_with_linear_constraints(
        &hessian,
        &rhs,
        &beta_start,
        &constraints,
        Some(&[0]),
    )
    .expect("constrained quadratic solve should project back to the boundary");

    assert_relative_eq!(beta[0], 0.0, epsilon = 1e-14);
    assert_eq!(active, vec![0]);
}

#[test]
pub(crate) fn quadratic_linear_constraints_handles_near_dependent_rows() {
    // Three constraints in R^2 where the third is nearly a linear
    // combination of the first two, making the naive KKT system
    // ill-conditioned.  The rank-reducing compression should drop
    // the dependent row and the QP should converge cleanly.
    //
    //   x1 >= 0,  x2 >= 0,  x1 + x2 + eps >= 0   (eps ≈ 0)
    //
    // Minimize 0.5 * ||x - [−1, −1]||^2  =>  optimum at origin.
    let hessian = Array2::eye(2);
    let rhs = array![-1.0, -1.0]; // gradient points toward (−1,−1)
    let beta_start = array![0.0, 0.0];
    let eps = 1e-14;
    let constraints = LinearInequalityConstraints {
        a: array![[1.0, 0.0], [0.0, 1.0], [1.0 + eps, 1.0]],
        b: array![0.0, 0.0, 0.0],
    };

    let (beta, active) = solve_quadratic_with_linear_constraints(
        &hessian,
        &rhs,
        &beta_start,
        &constraints,
        Some(&[0, 1, 2]), // all three active
    )
    .expect("near-dependent constraint QP should converge");

    assert!(
        beta[0].abs() <= 1e-10 && beta[1].abs() <= 1e-10,
        "expected optimum at origin, got ({}, {})",
        beta[0],
        beta[1]
    );
    assert!(
        active.len() <= 2,
        "at most 2 independent constraints should remain active, got {}",
        active.len()
    );
}

#[test]
pub(crate) fn quadratic_linear_constraints_release_merged_constraint_group_by_id() {
    // Two redundant lower-bound rows compress into one active KKT row.
    // Releasing that merged row must drop both original constraint ids,
    // not transient positions in the active vector.
    let hessian = array![[1.0]];
    let rhs = array![1.0];
    let beta_start = array![0.0];
    let constraints = LinearInequalityConstraints {
        a: array![[1.0], [2.0], [-1.0]],
        b: array![0.0, 0.0, -0.1],
    };

    let (beta, active) = solve_quadratic_with_linear_constraints(
        &hessian,
        &rhs,
        &beta_start,
        &constraints,
        Some(&[0, 1]),
    )
    .expect("merged active constraint group should release cleanly");

    assert!(
        (beta[0] - 0.1).abs() <= 1e-10,
        "expected constrained optimum at upper bound 0.1, got {}",
        beta[0]
    );
    assert_eq!(active, vec![2]);
}

#[test]
pub(crate) fn quadratic_linear_constraints_release_merged_group_with_unsorted_active_positions() {
    let hessian = array![[1.0]];
    let rhs = array![1.0];
    let beta_start = array![0.0];
    let constraints = LinearInequalityConstraints {
        a: array![[1.0], [2.0], [-1.0]],
        b: array![0.0, 0.0, -0.1],
    };

    let (beta, active) = solve_quadratic_with_linear_constraints(
        &hessian,
        &rhs,
        &beta_start,
        &constraints,
        Some(&[2, 0, 1]),
    )
    .expect("merged active group release should handle unsorted active positions");

    assert!(
        (beta[0] - 0.1).abs() <= 1e-10,
        "expected constrained optimum at upper bound 0.1, got {}",
        beta[0]
    );
    assert_eq!(active, vec![2]);
}

#[test]
pub(crate) fn quadratic_linear_constraints_accept_boundary_kkt_after_rank_reduction() {
    let hessian = array![[2.0]];
    let rhs = array![0.0];
    let beta_start = array![1e-9];
    let constraints = LinearInequalityConstraints {
        a: array![[1.0], [1.0 + 1e-13], [2.0], [3.0]],
        b: array![0.0, 0.0, 0.0, 0.0],
    };

    let (beta, active) = solve_quadratic_with_linear_constraints(
        &hessian,
        &rhs,
        &beta_start,
        &constraints,
        Some(&[0, 1, 2, 3]),
    )
    .expect("degenerate boundary KKT point should be accepted");

    assert_relative_eq!(beta[0], 0.0, epsilon = 1e-14);
    assert!(
        active.len() <= 1,
        "rank-reduced boundary solution should keep at most one representative, got {:?}",
        active
    );
}

#[test]
pub(crate) fn quadratic_linear_constraints_refuse_a_metric_with_no_unique_minimizer() {
    // A ZERO Hessian. `½βᵀHβ − rhsᵀβ` is then identically zero on the whole
    // feasible set: every feasible point is a minimizer and none of them is
    // *the* minimizer. There is no metric to project in either, since a metric
    // projection is defined only for a positive-definite metric.
    //
    // This test used to demand a pseudoinverse fallback and assert the
    // arbitrary answer it produced (β = 0, active = [0]). #2432 replaced that
    // path with the dual metric projection, whose contract is explicit: a
    // quadratic-projection API returns the certified minimizer or an error, and
    // never substitutes a merely-feasible point for one (#979). Erroring is the
    // honest verdict here — pseudoinverting invents an answer and hands it back
    // with the same authority as a certified one — so the test now asserts the
    // refusal, and asserts that it names the actual reason rather than failing
    // somewhere downstream with a confusing symptom (#2589).
    let hessian = Array2::<f64>::zeros((2, 2));
    let rhs = array![0.0, 0.0];
    let beta_start = array![0.0, 0.0];
    let constraints = LinearInequalityConstraints {
        a: array![[1.0, 1.0]],
        b: array![0.0],
    };

    let error = solve_quadratic_with_linear_constraints(
        &hessian,
        &rhs,
        &beta_start,
        &constraints,
        Some(&[0]),
    )
    .expect_err("a semidefinite metric has no unique constrained minimizer to certify");

    let message = error.to_string();
    assert!(
        message.contains("strictly positive-definite Hessian"),
        "the refusal must name the violated premise, got: {message}"
    );

    // The premise is exactly positive definiteness, not "the Hessian is
    // small": the same geometry with a PD metric still returns the certified
    // minimizer, so this is a real boundary and not a blanket refusal.
    let positive_definite = Array2::<f64>::eye(2);
    let (beta, active) = solve_quadratic_with_linear_constraints(
        &positive_definite,
        &rhs,
        &beta_start,
        &constraints,
        Some(&[0]),
    )
    .expect("a positive-definite metric has a unique constrained minimizer");
    assert_relative_eq!(beta[0], 0.0, epsilon = 1e-14);
    assert_relative_eq!(beta[1], 0.0, epsilon = 1e-14);
    assert_eq!(
        active,
        vec![0],
        "β=0 sits exactly on x+y>=0, so the row is on the returned face"
    );
}

#[test]
pub(crate) fn rank_reduce_drops_exactly_dependent_row() {
    // Row 3 = Row 1 + Row 2 exactly. Rank reduction should drop it. It is a
    // GENERAL-POSITION dependent (cos = 1/√2 with each representative, parallel
    // to neither), so under the (A)-strict `ReducedFace` contract it is dropped
    // outright with NO group entry — it carries no phantom distributed dual and
    // re-enters via the next feasibility scan (#2378). The former loose merge
    // folded it into whichever kept row it was most positively aligned with.
    let a = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0],];
    let b = array![0.0, 0.0, 0.0];
    let member_constraint_ids = vec![vec![0], vec![1], vec![2]];
    let (a_out, b_out, member_constraint_ids_out, _) =
        gam_solve::active_set::rank_reduce_rows_pivoted_qr_with_dependence(
            a,
            b,
            member_constraint_ids,
        );
    assert_eq!(
        a_out.nrows(),
        2,
        "should keep 2 independent rows, got {}",
        a_out.nrows()
    );
    assert_eq!(b_out.len(), 2);
    // The general-position third row carries NO group entry: only the two
    // independent representatives remain.
    let total_constraint_ids: usize = member_constraint_ids_out.iter().map(|g| g.len()).sum();
    assert_eq!(
        total_constraint_ids, 2,
        "a general-position dependent must be dropped, not merged into a group"
    );
}

/// A parallel dependent (Row 3 = 2·Row 1) IS still folded into its
/// representative's group under the (A)-strict contract — it is the same
/// half-space up to positive scale, so its whole-group release is well defined.
#[test]
pub(crate) fn rank_reduce_merges_parallel_dependent_row() {
    let a = array![[1.0, 0.0], [0.0, 1.0], [2.0, 0.0],];
    let b = array![0.0, 0.0, 0.0];
    let member_constraint_ids = vec![vec![0], vec![1], vec![2]];
    let (a_out, _b_out, member_constraint_ids_out, _) =
        gam_solve::active_set::rank_reduce_rows_pivoted_qr_with_dependence(
            a,
            b,
            member_constraint_ids,
        );
    assert_eq!(a_out.nrows(), 2, "rank is 2");
    // Row 2 is parallel to row 0, so all three ids survive in the groups.
    let total_constraint_ids: usize = member_constraint_ids_out.iter().map(|g| g.len()).sum();
    assert_eq!(
        total_constraint_ids, 3,
        "an exactly-parallel dependent stays grouped with its representative"
    );
    // Its group holds both {0, 2}.
    assert!(
        member_constraint_ids_out
            .iter()
            .any(|g| g.contains(&0) && g.contains(&2)),
        "parallel rows 0 and 2 share a group: {member_constraint_ids_out:?}"
    );
}

#[test]
pub(crate) fn rank_reduce_preserves_full_rank_matrix() {
    let a = array![[1.0, 0.0], [0.0, 1.0], [1.0, 1.0],];
    let b = array![0.0, 0.0, 0.0];
    let member_constraint_ids = vec![vec![0], vec![1], vec![2]];
    let (a_out, b_out, member_constraint_ids_out, _) =
        gam_solve::active_set::rank_reduce_rows_pivoted_qr_with_dependence(
            a,
            b,
            member_constraint_ids,
        );
    // All three rows are independent in R^2 (but we only have rank 2).
    // The first two span R^2, so row 3 = row 1 + row 2 is dependent — and
    // general-position (parallel to neither rep), so it is dropped with no group.
    assert_eq!(a_out.nrows(), 2);
    assert_eq!(b_out.len(), 2);
    let total_constraint_ids: usize = member_constraint_ids_out.iter().map(|g| g.len()).sum();
    assert_eq!(total_constraint_ids, 2);
}

/// gam#1088 fail-loudly contract, constrained arm. A `NaN` in an exact-Newton
/// block Hessian is invalid math — the family's analytic second derivative
/// violated its own contract — so the constrained block solve must refuse it at
/// the same smooth-regularized logdet boundary the family-evaluation guard
/// (`validate_block_hessians_finite`) and the coupled joint-Newton initial
/// iterate enforce, NOT absorb it into a feasible no-op step. The former no-op
/// contract silently masked invalid curvature behind a zero update, which reads
/// as a converged block on poisoned math; the current contract rejects it with
/// the offending entry named, BEFORE the constrained subsystem solve turns it
/// into an opaque "non-finite direction" downstream.
#[test]
pub(crate) fn constrained_exact_newton_nan_hessian_refuses_loudly_at_logdet_boundary() {
    let spec = ParameterBlockSpec {
        name: "exact_block".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[1.0]])),
        offset: array![0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let states = vec![ParameterBlockState {
        beta: array![0.0],
        eta: array![0.0],
    }];
    let constraints = ConstraintSet::Dense(LinearInequalityConstraints {
        a: array![[1.0]],
        b: array![0.0],
    });
    let hessian = SymmetricMatrix::Dense(array![[f64::NAN]]);
    let updater = ExactNewtonBlockUpdater {
        gradient: &array![0.0],
        hessian: &hessian,
    };
    let s_lambda = Array2::zeros((1, 1));
    let err = updater
        .compute_update_step(&BlockUpdateContext {
            family: &OneBlockConstrainedNaNHessianFamily,
            states: &states,
            spec: &spec,
            block_idx: 0,
            s_lambda: &s_lambda,
            options: &BlockwiseFitOptions::default(),
            linear_constraints: Some(&constraints),
            cached_active_set: None,
        })
        .expect_err("constrained exact-newton NaN Hessian must fail loudly, not no-op");
    assert!(
        err.to_string().contains("smooth-regularized logdet Hessian contains non-finite entry"),
        "non-finite exact-Newton curvature must be rejected at the logdet boundary, \
             before the constrained subsystem solve: {err}"
    );
}

#[test]
pub(crate) fn outerobjective_failure_context_is_preserved() {
    // One penalty forces the outer rho optimizer to run, which should now preserve
    // the real evaluation error instead of returning an opaque line-search failure.
    let spec = ParameterBlockSpec {
        name: "err_block".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
            [1.0],
            [1.0]
        ])),
        offset: array![0.0, 0.0],
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(1))],
        nullspace_dims: vec![],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let options = BlockwiseFitOptions {
        outer_max_iter: 3,
        ..BlockwiseFitOptions::default()
    };
    let err = match fit_custom_family(&OneBlockAlwaysErrorFamily, &[spec], &options) {
        Ok(_) => panic!("fit should fail when family evaluate always errors"),
        Err(e) => e,
    };
    // Assert the ROOT CAUSE survives, not which wrapper carries it. This fixture
    // used to fail inside the outer objective loop, where `fit.rs` attaches
    // " last objective error: {e}"; it now fails earlier, at outer startup
    // validation, which reports every seed it rejected:
    //
    //   no candidate seeds passed outer startup validation (custom family):
    //     generated=2, screened=2, exact_validated=2, solver_started=0
    //     per-seed reasons:
    //       seed 0 (validation): outer eval failed: ... synthetic outer
    //         objective failure: block[0] evaluate()
    //
    // The context IS preserved -- through a different channel. Pinning the
    // "last objective error: " prefix pinned the channel, so the test failed
    // while the property it is named for held. The substring below is the
    // family error itself, which no channel may drop.
    assert!(
        err.to_string()
            .contains("synthetic outer objective failure: block[0] evaluate()"),
        "expected preserved root-cause context in error, got: {err}"
    );
}

#[test]
pub(crate) fn trial_point_refusal_is_not_prefixed_twice_2667() {
    // Same fixture, different property, so a regression in either is reported
    // as itself. The outer evaluator used to hand its failure back as a
    // `String`; `fit.rs` then answered the trial-point question for it with
    // `CustomFamilyError::trial_point`, which prefixed an error that had
    // ALREADY been classified `TrialPointRefused` one boundary down:
    //
    //   Custom-family fit failed: inner solve refused this trial point:
    //     inner solve refused this trial point: synthetic outer objective
    //     failure: block[0] evaluate()
    //
    // The doubling is cosmetic; what it made visible is not. Rendering to
    // `String` discards the variant, and the only reason the classification
    // survived was `From<String>` guessing `TrialPointRefused` for
    // EVERYTHING -- so a fatal error crossing the same boundary was silently
    // regraded recoverable. The assertion below is the observable that the
    // typed error, not its rendering, now crosses that boundary (gam#2667).
    let spec = ParameterBlockSpec {
        name: "err_block".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
            [1.0],
            [1.0]
        ])),
        offset: array![0.0, 0.0],
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(1))],
        nullspace_dims: vec![],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let options = BlockwiseFitOptions {
        outer_max_iter: 3,
        ..BlockwiseFitOptions::default()
    };
    let err = match fit_custom_family(&OneBlockAlwaysErrorFamily, &[spec], &options) {
        Ok(_) => panic!("fit should fail when family evaluate always errors"),
        Err(e) => e,
    };
    let rendered = err.to_string();
    // Not a count of the prefix: this report lists one line PER REJECTED SEED,
    // so several independent single-prefix refusals is the correct shape. What
    // must not occur is the prefix applied to itself.
    assert!(
        !rendered.contains(
            "inner solve refused this trial point: inner solve refused this trial point:"
        ),
        "the trial-point prefix must not be applied to an error that already carries it: \
         {rendered}"
    );
    // The root cause still arrives, i.e. the prefix was dropped, not the text.
    assert!(
        rendered.contains("synthetic outer objective failure: block[0] evaluate()"),
        "the root cause must survive the typed boundary: {rendered}"
    );
}

#[test]
pub(crate) fn fit_fails_when_requested_covariance_cannot_be_computed() {
    let spec = ParameterBlockSpec {
        name: "cov_block".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
            [1.0],
            [1.0]
        ])),
        offset: array![0.0, 0.0],
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let options = BlockwiseFitOptions {
        use_remlobjective: false,
        compute_covariance: true,
        ..BlockwiseFitOptions::default()
    };
    let err = match fit_custom_family(&OneBlockCovarianceErrorFamily, &[spec], &options) {
        Ok(_) => panic!("fit should fail when covariance computation fails"),
        Err(e) => e,
    };
    assert!(
        err.to_string()
            .contains("synthetic covariance assembly failure"),
        "expected covariance root cause in fit error, got: {err}"
    );
}

// Exact analytic Hessians must be finite. Non-finite Hessians are rejected
// loudly instead of being masked by a surrogate update.

/// A QuadraticReml family whose log_sigma block returns a Hessian containing
/// NaN, simulating what happens when exp(eta_sigma) overflows during
/// location-scale fitting.
#[derive(Clone)]
pub(crate) struct TwoBlockNaNHessianFamily;

impl CustomFamily for TwoBlockNaNHessianFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let n0 = block_states[0].eta.len();
        let p1 = block_states[1].beta.len();
        // Block 0 (mu): well-behaved diagonal working set.
        // Block 1 (log_sigma): ExactNewton with NaN in the Hessian,
        // simulating overflow from extreme coefficients.
        let mut hessian = Array2::<f64>::eye(p1);
        hessian[[0, 0]] = f64::NAN; // overflow poison
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * block_states[0].eta.iter().map(|&v| v * v).sum::<f64>(),
            blockworking_sets: vec![
                BlockWorkingSet::Diagonal {
                    working_response: Array1::zeros(n0),
                    working_weights: Array1::ones(n0),
                },
                BlockWorkingSet::ExactNewton {
                    gradient: Array1::zeros(p1),
                    hessian: SymmetricMatrix::Dense(hessian),
                },
            ],
        })
    }
}

/// Same two-block layout but with finite Hessians — the control group.
#[derive(Clone)]
pub(crate) struct TwoBlockFiniteHessianFamily;

impl CustomFamily for TwoBlockFiniteHessianFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let n0 = block_states[0].eta.len();
        let p1 = block_states[1].beta.len();
        let beta1 = &block_states[1].beta;
        let resid1: f64 = beta1.iter().map(|&b| b * b).sum();
        Ok(FamilyEvaluation {
            log_likelihood: -0.5 * block_states[0].eta.iter().map(|&v| v * v).sum::<f64>()
                - 0.5 * resid1,
            blockworking_sets: vec![
                BlockWorkingSet::Diagonal {
                    working_response: Array1::zeros(n0),
                    working_weights: Array1::ones(n0),
                },
                BlockWorkingSet::ExactNewton {
                    gradient: -beta1.clone(),
                    hessian: SymmetricMatrix::Dense(Array2::eye(p1)),
                },
            ],
        })
    }
}

/// Same NaN-Hessian family but with PseudoLaplace objective, which takes
/// the strict-SPD path and skips the eigendecomposition in compute_update_step.
#[derive(Clone)]
pub(crate) struct TwoBlockNaNHessianPseudoLaplaceFamily;

impl CustomFamily for TwoBlockNaNHessianPseudoLaplaceFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        TwoBlockNaNHessianFamily.evaluate(block_states)
    }

    fn exact_newton_outerobjective(&self) -> ExactNewtonOuterObjective {
        ExactNewtonOuterObjective::StrictPseudoLaplace
    }
}

fn make_two_block_specs(n: usize) -> Vec<ParameterBlockSpec> {
    vec![
        ParameterBlockSpec {
            name: "mu".to_string(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                Array2::from_elem((n, 1), 1.0),
            )),
            offset: Array1::zeros(n),
            penalties: vec![],
            nullspace_dims: vec![],
            initial_log_lambdas: Array1::zeros(0),
            initial_beta: Some(array![0.0]),
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        },
        ParameterBlockSpec {
            name: "log_sigma".to_string(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                Array2::from_elem((n, 2), 1.0),
            )),
            offset: Array1::zeros(n),
            penalties: vec![],
            nullspace_dims: vec![],
            initial_log_lambdas: Array1::zeros(0),
            initial_beta: Some(array![0.0, 0.0]),
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        },
    ]
}

#[test]
pub(crate) fn exact_newton_nan_hessian_fails_loudly_before_eigendecomposition() {
    // Exact Newton Hessians are part of the mathematical contract.  A
    // NaN in a block Hessian means the family derivative is invalid; we
    // should reject it at the logdet boundary instead of hiding it behind
    // a conservative eigendecomposition fallback.
    let specs = make_two_block_specs(4);
    let per_block_log_lambdas = vec![Array1::zeros(0), Array1::zeros(0)];
    let options = BlockwiseFitOptions {
        inner_max_cycles: 1,
        use_remlobjective: false,
        compute_covariance: false,
        ..BlockwiseFitOptions::default()
    };
    let result = inner_blockwise_fit(
        &TwoBlockNaNHessianFamily,
        &specs,
        &per_block_log_lambdas,
        &options,
        None,
    );
    let err = result.expect_err("NaN exact Hessian must fail loudly");
    assert!(
        err.to_string().contains("smooth-regularized logdet Hessian contains non-finite entry"),
        "expected explicit non-finite Hessian error, got: {err}"
    );
}

#[test]
pub(crate) fn exact_newton_finite_hessian_succeeds_where_nan_hessian_fails() {
    // SUFFICIENCY (control): The identical two-block structure with a
    // finite Hessian succeeds, proving that NaN in the Hessian is the
    // specific trigger — not the block layout, penalty structure, or
    // solver configuration.
    let specs = make_two_block_specs(4);
    let per_block_log_lambdas = vec![Array1::zeros(0), Array1::zeros(0)];
    let options = BlockwiseFitOptions {
        inner_max_cycles: 1,
        use_remlobjective: false,
        compute_covariance: false,
        ..BlockwiseFitOptions::default()
    };
    let result = inner_blockwise_fit(
        &TwoBlockFiniteHessianFamily,
        &specs,
        &per_block_log_lambdas,
        &options,
        None,
    );
    assert!(
        result.is_ok(),
        "inner fit should succeed with finite Hessian: {:?}",
        result.err()
    );
}

#[test]
pub(crate) fn checked_penalizedobjective_rejects_non_finite_values() {
    let err = checked_penalizedobjective(-1.0, 0.5, f64::NAN, "test objective")
        .expect_err("non-finite objective should fail loudly");
    assert!(
        err.to_string().contains("non-finite penalized objective"),
        "unexpected error: {err}"
    );
}

#[test]
pub(crate) fn exact_newton_dh_closure_rejects_non_finite_directional_derivative() {
    #[derive(Clone)]
    struct OneBlockNonFiniteJointDhFamily;

    impl CustomFamily for OneBlockNonFiniteJointDhFamily {
        fn evaluate(
            &self,
            block_states: &[ParameterBlockState],
        ) -> Result<FamilyEvaluation, String> {
            let beta = block_states
                .first()
                .ok_or_else(|| "missing block 0".to_string())?
                .beta
                .clone();
            Ok(FamilyEvaluation {
                log_likelihood: -0.5 * beta.dot(&beta),
                blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                    gradient: beta.mapv(|v| -v),
                    hessian: SymmetricMatrix::Dense(array![[1.0]]),
                }],
            })
        }

        fn exact_newton_joint_hessian(
            &self,
            block_states: &[ParameterBlockState],
        ) -> Result<Option<Array2<f64>>, String> {
            require_layout(
                block_states,
                1,
                1,
                "OneBlockNonFiniteJointDhFamily::exact_newton_joint_hessian",
            )?;
            Ok(Some(array![[1.0]]))
        }

        fn exact_newton_joint_hessian_directional_derivative(
            &self,
            block_states: &[ParameterBlockState],
            arr: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            require_layout(
                block_states,
                1,
                1,
                "OneBlockNonFiniteJointDhFamily::exact_newton_joint_hessian_directional_derivative",
            )?;
            assert!(arr.iter().all(|v| !v.is_nan()));
            Ok(Some(array![[f64::NAN]]))
        }
    }

    let family = OneBlockNonFiniteJointDhFamily;
    let specs = vec![ParameterBlockSpec {
        name: "beta".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::from_elem((2, 1), 1.0),
        )),
        offset: Array1::zeros(2),
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    }];
    let states = vec![ParameterBlockState {
        beta: array![0.0],
        eta: Array1::zeros(2),
    }];
    let synced_states = Arc::new(
        synchronized_states_from_flat_beta(&family, &specs, &states, &array![0.0])
            .expect("sync states for exact_newton_dh_closure"),
    );
    let compute_dh = exact_newton_dh_closure(&family, synced_states, &specs, 1, false, 1.0, None);
    let err = compute_dh(&array![1.0]).expect_err("non-finite dH should fail loudly");
    assert!(err.to_string().contains("non-finite"), "unexpected error: {err}");
}

/// The inner solvers take the smallest eigenvalue of a block Hessian with
/// `fold(f64::INFINITY, f64::min)` (`blockwise_solve.rs`, `fit.rs`,
/// `inner_blockwise_fit.rs`). `f64::min` silently DROPS a NaN operand, so that
/// fold is only sound because `FaerEigh::eigh` refuses a non-finite matrix
/// before any eigenvalue exists. This pins that upstream refusal from the
/// consumer's side: if `eigh` ever started returning eigenvalues for NaN input,
/// every one of those folds would report a finite minimum for a poisoned
/// Hessian.
#[test]
pub(crate) fn eigh_refuses_nonfinite_hessian_before_min_eigenvalue_folds() {
    use gam_linalg::faer_ndarray::{FaerEigh, FaerLinalgError};
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (row,col) in [(0,0), (0,1), (1,0)] {
            let mut matrix = Array2::<f64>::eye(3);
            matrix[[row,col]] = bad;
            for side in [faer::Side::Lower, faer::Side::Upper] {
                let error = FaerEigh::eigh(&matrix, side)
                    .expect_err("the eigenvalue consumer must never see nonfinite input eigenvalues");
                assert!(matches!(error, FaerLinalgError::SelfAdjointEigenNonFiniteInput { .. }),
                    "bad={bad}, position=({row},{col}): {error}");
            }
        }
    }
    let (values, _) = FaerEigh::eigh(&Array2::<f64>::eye(3), faer::Side::Lower)
        .expect("the same finite control must remain accepted");
    assert!(values.iter().all(|&value| value == 1.0));
}

#[test]
pub(crate) fn multiblock_generic_outer_fallback_returns_error_instead_of_panicking() {
    let family = TwoBlockFiniteHessianFamily;
    let specs = make_two_block_specs(4);
    let penalty_counts = vec![0usize, 0usize];
    let rho = Array1::zeros(0);
    let options = BlockwiseFitOptions {
        use_remlobjective: true,
        outer_max_iter: 1,
        ..BlockwiseFitOptions::default()
    };

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        super::test_support::outerobjectivegradienthessian(
            &family,
            &specs,
            &options,
            &penalty_counts,
            &rho,
            None,
            EvalMode::ValueGradientHessian,
        )
    }));

    let outcome = result.expect("multi-block outer fallback must return an error, not panic");
    let err = match outcome {
        Ok(_) => panic!("multi-block family without a joint path should fail loudly"),
        Err(err) => err.to_string(),
    };
    assert!(
        err.contains("multi-block families must provide a joint outer path"),
        "unexpected error: {err}"
    );
}

#[test]
pub(crate) fn pseudo_laplace_path_skips_eigendecomposition_avoiding_nan_crash() {
    // SUFFICIENCY: The PseudoLaplace path takes strict_solve_spd instead
    // of eigendecomposition-based ridging.  It will still fail (the Hessian
    // is NaN so the solve produces garbage), but the failure is NOT the
    // eigendecomposition NoConvergence error — it's a different error
    // downstream.  This proves the eigendecomposition call is the unique
    // failure point for QuadraticReml families.
    let specs = make_two_block_specs(4);
    let per_block_log_lambdas = vec![Array1::zeros(0), Array1::zeros(0)];
    let options = BlockwiseFitOptions {
        inner_max_cycles: 1,
        use_remlobjective: false,
        compute_covariance: false,
        ..BlockwiseFitOptions::default()
    };
    let result = inner_blockwise_fit(
        &TwoBlockNaNHessianPseudoLaplaceFamily,
        &specs,
        &per_block_log_lambdas,
        &options,
        None,
    );
    // The PseudoLaplace path may fail for other reasons (NaN in solve),
    // but it must NOT fail with the eigendecomposition error.
    match result {
        Ok(_) => {} // Acceptable — strict_solve_spd might produce NaN
        // betas which don't trigger a hard error.
        Err(ref msg) => {
            assert!(
                !msg.to_string().contains("exact-newton eigendecomposition failed"),
                "PseudoLaplace path should NOT hit eigendecomposition; \
                     got eigendecomposition error anyway: {msg}"
            );
        }
    }
}

/// A singular positive-semidefinite matrix that a strict Cholesky refuses takes the
/// Moore–Penrose step on its resolved positive eigenspace: the null direction
/// `(1, −1)/√2` takes no step.
#[test]
pub(crate) fn strict_block_solve_takes_the_positive_pseudoinverse_on_a_singular_psd_matrix() {
    // Eigenvalues 2 along (1, 1)/√2 and 0 along (1, −1)/√2. The right-hand side
    // projects to 2√2 on the range direction, so the step is √2·(1, 1)/√2.
    let h = array![[1.0, 1.0], [1.0, 1.0]];
    let rhs = array![3.0, 1.0];
    let x = strict_solve_spd_or_spectral_step(&h, &rhs)
        .expect("a singular positive-semidefinite system has a pseudoinverse step");
    assert!(
        (x[0] - 1.0).abs() <= 1e-12 && (x[1] - 1.0).abs() <= 1e-12,
        "the null direction must take no step: {x:?}"
    );
}

/// An indefinite matrix takes the minimally shifted step, not the projection: its
/// negative-curvature direction receives a descent step instead of none, so the
/// block update cannot stall at a saddle.
#[test]
pub(crate) fn strict_block_solve_moves_along_negative_curvature_on_an_indefinite_matrix() {
    let h = array![[3.0, 0.0], [0.0, -2.0]];
    let rhs = array![3.0, 2.0];
    let x = strict_solve_spd_or_spectral_step(&h, &rhs)
        .expect("an indefinite system has a shifted step");
    assert!(x.iter().all(|value| value.is_finite()), "{x:?}");
    assert!(
        x[1] > 0.0,
        "the negative-curvature direction must take a step: {x:?}"
    );
    assert!(
        rhs.dot(&x) > 0.0,
        "the shifted step must ascend the maximize-direction right-hand side: {x:?}"
    );
}

// ---------- eta_backup heterogeneous-shape regression tests ----------
//
// Regression note: a previous `inner_blockwise_fit` implementation
// reused a single `eta_backup` buffer across blocks during line search.
// With heterogeneous eta lengths (e.g. survival time block = 3n,
// threshold/log-sigma = n), that buffer could be left at the wrong
// shape for the next block update and trigger an ndarray broadcast
// panic:
//   "could not broadcast array from shape: [n] to: [3n]"

/// Minimal two-block family where block 0 has design nrows=3n and
/// block 1 has design nrows=n. Both use ExactNewton. Block 0's
/// gradient is nonzero so the Newton step exceeds tol and exercises
/// the line-search path that previously mishandled heterogeneous
/// eta buffer shapes.
#[derive(Clone)]
pub(crate) struct HeterogeneousEtaLengthFamily {
    pub(crate) n: usize,
}

impl CustomFamily for HeterogeneousEtaLengthFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let n = self.n;
        let eta0 = &block_states[0].eta;
        let eta1 = &block_states[1].eta;
        assert_eq!(eta0.len(), 3 * n, "block 0 eta must be 3n");
        assert_eq!(eta1.len(), n, "block 1 eta must be n");
        let p0 = block_states[0].beta.len();
        let p1 = block_states[1].beta.len();
        // Simple quadratic log-likelihood so optimum is at beta=0.
        let ll = -0.5 * eta0.dot(eta0) - 0.5 * eta1.dot(eta1);
        // Nonzero gradient drives a real step in both blocks.
        let grad0 = &(-&block_states[0].beta) + &Array1::from_elem(p0, 0.1);
        let grad1 = &(-&block_states[1].beta) + &Array1::from_elem(p1, 0.1);
        Ok(FamilyEvaluation {
            log_likelihood: ll,
            blockworking_sets: vec![
                BlockWorkingSet::ExactNewton {
                    gradient: grad0,
                    hessian: SymmetricMatrix::Dense(Array2::eye(p0)),
                },
                BlockWorkingSet::ExactNewton {
                    gradient: grad1,
                    hessian: SymmetricMatrix::Dense(Array2::eye(p1)),
                },
            ],
        })
    }
}

fn make_heterogeneous_eta_specs(n: usize) -> Vec<ParameterBlockSpec> {
    let p0 = 2;
    let p1 = 2;
    vec![
        ParameterBlockSpec {
            name: "big_block".to_string(),
            // 3n rows — mimics survival time block stacking
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                Array2::from_elem((3 * n, p0), 1.0),
            )),
            offset: Array1::zeros(3 * n),
            penalties: vec![],
            nullspace_dims: vec![],
            initial_log_lambdas: Array1::zeros(0),
            initial_beta: Some(Array1::from_elem(p0, 1.0)),
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        },
        ParameterBlockSpec {
            name: "small_block".to_string(),
            // n rows — mimics threshold/log-sigma block
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                Array2::from_elem((n, p1), 1.0),
            )),
            offset: Array1::zeros(n),
            penalties: vec![],
            nullspace_dims: vec![],
            initial_log_lambdas: Array1::zeros(0),
            initial_beta: Some(Array1::from_elem(p1, 1.0)),
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        },
    ]
}

/// Regression guard: blocks with identical eta lengths never exercised
/// the old heterogeneous-shape failure mode.
#[test]
pub(crate) fn uniform_eta_lengths_do_not_panic() {
    let n = 10;
    #[derive(Clone)]
    struct UniformEtaFamily;
    impl CustomFamily for UniformEtaFamily {
        fn evaluate(
            &self,
            block_states: &[ParameterBlockState],
        ) -> Result<FamilyEvaluation, String> {
            let p0 = block_states[0].beta.len();
            let p1 = block_states[1].beta.len();
            let eta0 = &block_states[0].eta;
            let eta1 = &block_states[1].eta;
            let ll = -0.5 * eta0.dot(eta0) - 0.5 * eta1.dot(eta1);
            Ok(FamilyEvaluation {
                log_likelihood: ll,
                blockworking_sets: vec![
                    BlockWorkingSet::ExactNewton {
                        gradient: &(-&block_states[0].beta) + &Array1::from_elem(p0, 0.1),
                        hessian: SymmetricMatrix::Dense(Array2::eye(p0)),
                    },
                    BlockWorkingSet::ExactNewton {
                        gradient: &(-&block_states[1].beta) + &Array1::from_elem(p1, 0.1),
                        hessian: SymmetricMatrix::Dense(Array2::eye(p1)),
                    },
                ],
            })
        }
    }
    // Both blocks have n rows — no shape mismatch possible.
    let specs = vec![
        ParameterBlockSpec {
            name: "block_a".to_string(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                Array2::from_elem((n, 2), 1.0),
            )),
            offset: Array1::zeros(n),
            penalties: vec![],
            nullspace_dims: vec![],
            initial_log_lambdas: Array1::zeros(0),
            initial_beta: Some(Array1::from_elem(2, 1.0)),
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        },
        ParameterBlockSpec {
            name: "block_b".to_string(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                Array2::from_elem((n, 2), 1.0),
            )),
            offset: Array1::zeros(n),
            penalties: vec![],
            nullspace_dims: vec![],
            initial_log_lambdas: Array1::zeros(0),
            initial_beta: Some(Array1::from_elem(2, 1.0)),
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        },
    ];
    let per_block = vec![Array1::zeros(0), Array1::zeros(0)];
    let options = BlockwiseFitOptions {
        inner_max_cycles: 3,
        use_remlobjective: false,
        compute_covariance: false,
        ..BlockwiseFitOptions::default()
    };
    // Must NOT panic — uniform eta lengths keep eta_backup
    // compatible with every block's eta after mem::swap.
    let result = inner_blockwise_fit(&UniformEtaFamily, &specs, &per_block, &options, None);
    assert!(
        result.is_ok(),
        "uniform eta lengths should not panic: {result:?}"
    );
}

/// Regression guard: heterogeneous eta lengths (3n vs n) must not
/// prevent the inner fit from completing. Older code could panic with
/// "could not broadcast array from shape: [n] to: [3n]" due to the
/// eta_backup swap bug.
#[test]
pub(crate) fn heterogeneous_eta_lengths_inner_fit_completes() {
    let n = 10;
    let family = HeterogeneousEtaLengthFamily { n };
    let specs = make_heterogeneous_eta_specs(n);
    let per_block = vec![Array1::zeros(0), Array1::zeros(0)];
    let options = BlockwiseFitOptions {
        inner_max_cycles: 3,
        use_remlobjective: false,
        compute_covariance: false,
        ..BlockwiseFitOptions::default()
    };
    let result = inner_blockwise_fit(&family, &specs, &per_block, &options, None);
    assert!(result.is_ok(), "inner fit should complete: {result:?}");
}

/// SUFFICIENCY (single-cycle): even one inner cycle must complete
/// without panic when blocks have heterogeneous eta lengths.
#[test]
pub(crate) fn heterogeneous_eta_single_cycle_completes() {
    let n = 10;
    let family = HeterogeneousEtaLengthFamily { n };
    let specs = make_heterogeneous_eta_specs(n);
    let per_block = vec![Array1::zeros(0), Array1::zeros(0)];
    let options = BlockwiseFitOptions {
        inner_max_cycles: 1,
        use_remlobjective: false,
        compute_covariance: false,
        ..BlockwiseFitOptions::default()
    };
    let result = inner_blockwise_fit(&family, &specs, &per_block, &options, None);
    assert!(
        result.is_ok(),
        "single-cycle inner fit should complete: {result:?}"
    );
}

/// Regression guard: when all blocks have step <= tol, the line-search
/// path is skipped for every block, so this case should remain safe
/// even with heterogeneous eta lengths.
#[test]
pub(crate) fn heterogeneous_eta_no_panic_when_all_blocks_converged() {
    let n = 10;
    #[derive(Clone)]
    struct AllConvergedFamily {
        pub(crate) n: usize,
    }
    impl CustomFamily for AllConvergedFamily {
        fn evaluate(
            &self,
            block_states: &[ParameterBlockState],
        ) -> Result<FamilyEvaluation, String> {
            let n = self.n;
            let eta0 = &block_states[0].eta;
            let eta1 = &block_states[1].eta;
            assert_eq!(eta0.len(), 3 * n);
            assert_eq!(eta1.len(), n);
            let p0 = block_states[0].beta.len();
            let p1 = block_states[1].beta.len();
            let ll = -0.5 * eta0.dot(eta0) - 0.5 * eta1.dot(eta1);
            Ok(FamilyEvaluation {
                log_likelihood: ll,
                blockworking_sets: vec![
                    BlockWorkingSet::ExactNewton {
                        gradient: Array1::zeros(p0),
                        hessian: SymmetricMatrix::Dense(Array2::eye(p0)),
                    },
                    BlockWorkingSet::ExactNewton {
                        gradient: Array1::zeros(p1),
                        hessian: SymmetricMatrix::Dense(Array2::eye(p1)),
                    },
                ],
            })
        }
    }
    let mut specs = make_heterogeneous_eta_specs(n);
    specs[0].initial_beta = Some(Array1::zeros(2));
    specs[1].initial_beta = Some(Array1::zeros(2));
    let family = AllConvergedFamily { n };
    let per_block = vec![Array1::zeros(0), Array1::zeros(0)];
    let options = BlockwiseFitOptions {
        inner_max_cycles: 1,
        use_remlobjective: false,
        compute_covariance: false,
        ..BlockwiseFitOptions::default()
    };
    // All blocks converged → step=0 → `continue` before swap →
    // eta_backup never participates → no broadcast panic.
    let result = inner_blockwise_fit(&family, &specs, &per_block, &options, None);
    assert!(
        result.is_ok(),
        "should not panic when all blocks are converged: {result:?}"
    );
}

/// Regression guard: even when only the second (smaller) block takes
/// a step, the fit must complete. Earlier code could still panic here
/// after reusing an oversized eta_backup buffer across blocks.
#[test]
pub(crate) fn heterogeneous_eta_completes_when_only_small_block_steps() {
    let n = 10;
    #[derive(Clone)]
    struct OnlySmallBlockStepsFamily {
        pub(crate) n: usize,
    }
    impl CustomFamily for OnlySmallBlockStepsFamily {
        fn evaluate(
            &self,
            block_states: &[ParameterBlockState],
        ) -> Result<FamilyEvaluation, String> {
            let n = self.n;
            let eta0 = &block_states[0].eta;
            let eta1 = &block_states[1].eta;
            assert_eq!(eta0.len(), 3 * n);
            assert_eq!(eta1.len(), n);
            let p0 = block_states[0].beta.len();
            let p1 = block_states[1].beta.len();
            let ll = -0.5 * eta0.dot(eta0) - 0.5 * eta1.dot(eta1);
            Ok(FamilyEvaluation {
                log_likelihood: ll,
                blockworking_sets: vec![
                    BlockWorkingSet::ExactNewton {
                        // Block 0: converged, step=0
                        gradient: Array1::zeros(p0),
                        hessian: SymmetricMatrix::Dense(Array2::eye(p0)),
                    },
                    BlockWorkingSet::ExactNewton {
                        // Block 1: nontrivial step
                        gradient: &(-&block_states[1].beta) + &Array1::from_elem(p1, 0.1),
                        hessian: SymmetricMatrix::Dense(Array2::eye(p1)),
                    },
                ],
            })
        }
    }
    let mut specs = make_heterogeneous_eta_specs(n);
    specs[0].initial_beta = Some(Array1::zeros(2)); // block 0 at optimum
    let family = OnlySmallBlockStepsFamily { n };
    let per_block = vec![Array1::zeros(0), Array1::zeros(0)];
    let options = BlockwiseFitOptions {
        inner_max_cycles: 1,
        use_remlobjective: false,
        compute_covariance: false,
        ..BlockwiseFitOptions::default()
    };
    let result = inner_blockwise_fit(&family, &specs, &per_block, &options, None);
    assert!(
        result.is_ok(),
        "fit should complete when only small block steps: {result:?}"
    );
}

/// Direct test of the KKT-aware projection in
/// `projected_stationarity_inf_norm`.
///
/// Contract:
///   (i)   with no constraints, returns the plain inf-norm of the residual;
///   (ii)  at an active lower bound with multiplier-signed residual
///         (`β_j == lb_j` and `residual_j > 0`) the coordinate is skipped;
///   (iii) at an active lower bound with wrong-signed residual
///         (`residual_j < 0`) the coordinate still contributes;
///   (iv)  interior coordinates always contribute regardless of
///         residual sign.
///
/// This pins the exact convergence semantics that the joint-Newton loop
/// relies on: a genuine constrained-KKT optimum must score zero, while
/// infeasibility and interior non-stationarity remain observable.
#[test]
pub(crate) fn projected_stationarity_inf_norm_respects_kkt_multipliers() {
    // Test (i): no constraints → plain inf-norm.
    let beta = array![1.0, 2.0, -0.5];
    let residual = array![0.3, -0.1, 0.2];
    let inf_nocon = projected_stationarity_inf_norm(&residual, &beta, None);
    assert_relative_eq!(inf_nocon, 0.3_f64, epsilon = 1e-12);

    // Test (ii): β_j at its lower bound with residual_j > 0 is a KKT
    // multiplier; projection drops it, so only the interior entry (-0.1)
    // contributes.
    let beta_active = array![0.0, 2.0];
    let residual_active = array![0.5, -0.1];
    let constraints_lb0 = ConstraintSet::Dense(LinearInequalityConstraints {
        a: array![[1.0, 0.0], [0.0, 1.0]],
        b: array![0.0, f64::NEG_INFINITY], // only β_0 has a finite lower bound
    });
    // Build a minimal single-row constraint first (β_0 ≥ 0) so the
    // "active lower bound + positive residual" branch of the projection
    // is exercised in isolation.  β_1 is left unconstrained relative to
    // this single-row constraint matrix (it's not pinned by any row),
    // so its contribution (|-0.1| = 0.1) stays in the inf-norm.
    let single = ConstraintSet::Dense(LinearInequalityConstraints {
        a: array![[1.0, 0.0]],
        b: array![0.0],
    });
    let inf_projected =
        projected_stationarity_inf_norm(&residual_active, &beta_active, Some(&single));
    assert_relative_eq!(inf_projected, 0.1_f64, epsilon = 1e-12);
    let vec_projected = projected_linear_constraint_stationarity_vector(
        &residual_active,
        &beta_active,
        &single,
    )
    .expect("active lower-bound projection should succeed");
    assert_relative_eq!(vec_projected[0], 0.0_f64, epsilon = 1e-10);
    assert_relative_eq!(vec_projected[1], -0.1_f64, epsilon = 1e-12);

    // Also verify the per-coord handling of an explicitly-unconstrained
    // row (b = -inf) in the two-row form: β_0 has a finite lower bound
    // of 0 (from row 0), β_1 gets lb = -inf (from row 1 via b/a), which
    // `lb.is_finite() == false` routes to the "no lower bound" branch of
    // the projection.  The active-bound drop still fires on coord 0, so
    // the result matches the single-row case: 0.1.  This documents that
    // the projection's per-coord `lb.is_finite()` gate is what makes the
    // unconstrained-coord case work — NOT rejection of the whole
    // constraint set by `extract_simple_lower_bounds`.
    let inf_with_two_row = projected_stationarity_inf_norm(
        &residual_active,
        &beta_active,
        Some(&constraints_lb0),
    );
    assert_relative_eq!(inf_with_two_row, 0.1_f64, epsilon = 1e-12);

    // Test (iii): β_j at its bound but residual points the WRONG way
    // (residual_j < 0 means the KKT dual feasibility λ_j ≥ 0 is violated
    // — i.e. the bound should release).  Keep that coordinate in the
    // norm so the optimizer does not declare convergence on an infeasible
    // multiplier.
    let beta_wrong_sign = array![0.0];
    let residual_wrong_sign = array![-0.2];
    let single1 = ConstraintSet::Dense(LinearInequalityConstraints {
        a: array![[1.0]],
        b: array![0.0],
    });
    let inf_wrong_sign = projected_stationarity_inf_norm(
        &residual_wrong_sign,
        &beta_wrong_sign,
        Some(&single1),
    );
    assert_relative_eq!(inf_wrong_sign, 0.2_f64, epsilon = 1e-12);

    // Test (iv): an interior coordinate with a valid lower bound keeps
    // contributing to the norm, whatever the residual sign.
    let beta_interior = array![1.5];
    let residual_interior = array![0.4];
    let inf_interior =
        projected_stationarity_inf_norm(&residual_interior, &beta_interior, Some(&single1));
    assert_relative_eq!(inf_interior, 0.4_f64, epsilon = 1e-12);

    // #3513: the certificate's face is the tangent face at β itself. A row
    // whose slack is resolvably positive is inactive, so KKT complementary
    // slackness gives it a zero multiplier and the full residual is genuine
    // non-stationarity. At β = 0.004 under β ≥ 0 with r = 2 the point is not
    // a constrained optimum (moving β toward 0 lowers the objective), and the
    // certificate must say so; only a row on the face may absorb r.
    let beta_off_face = array![0.004];
    let residual_multiplier = array![2.0];
    let off_face =
        projected_stationarity_inf_norm(&residual_multiplier, &beta_off_face, Some(&single1));
    assert_relative_eq!(off_face, 2.0_f64, epsilon = 1e-12);
    let vec_off_face = projected_linear_constraint_stationarity_vector(
        &residual_multiplier,
        &beta_off_face,
        &single1,
    )
    .expect("off-face projection should succeed");
    assert_relative_eq!(vec_off_face[0], 2.0_f64, epsilon = 1e-12);

    // The same residual at β on the face is a valid multiplier and scores 0.
    let beta_on_face = array![0.0];
    let on_face =
        projected_stationarity_inf_norm(&residual_multiplier, &beta_on_face, Some(&single1));
    assert_relative_eq!(on_face, 0.0_f64, epsilon = 1e-10);
}

/// Pins the constrained-stationary certificate semantics.
///
/// The certificate combines three local signals from the most recent
/// accepted Newton step:
///
///   1. `linearized_rel = ‖g + Hδ‖∞ / (1 + ‖g‖∞)` ≥ 0.5
///      — the linear solve refused to neutralise most of `g`; the
///        unreduced component lives in the constraint-active subspace
///        and IS a Lagrange multiplier, not a defect of the solve.
///
///   2. `|actual − predicted|` inside the rounding the two objective
///      evaluations carry between them
///      — the local quadratic Newton model agrees with the observed
///        objective change to roundoff, proving the Hessian+gradient
///        are correct at this β.  Rules out genuine model mismatch
///        masquerading as a multiplier.
///
///   3. `|Δobjective|` ≤ `objective_tol`
///      — the objective has ceased moving.
///
/// Reproduces the large-scale survival-marginal-slope failure numerics:
/// `old_kkt ≈ 8.6e5`, `linearized_next ≈ 8.6e5`, `actual ≈ pred ≈ 1.6e-2`.
#[test]
pub(crate) fn joint_newton_math_constrained_stationary_signature_matches_aou_failure() {
    let math = JointNewtonMathDiagnostic {
        old_kkt_inf: 8.613e5,
        linearized_next_kkt_inf: 8.580e5,
        predicted_reduction: 1.589e-2,
        actual_reduction: 1.589e-2,
        trust_ratio: 1.000,
        step_inf: 1.270e-2,
        proposal_inf: 1.270e-2,
    };
    // (1) The linearized solve neutralised <1% of g — Lagrange multiplier
    // pattern, not a defect of the solve.
    let linearized_rel = math.linearized_next_kkt_inf / (1.0 + math.old_kkt_inf);
    assert!(
        linearized_rel >= 0.5,
        "large-scale exit has linearized_rel = {:.3e}, must be >= 0.5 for the \
             constrained-stationary certificate to fire",
        linearized_rel,
    );
    // (2) Scalar Newton model is correct to roundoff — Hessian+gradient OK.
    // The realized and predicted reductions are the same number here, so the
    // model agrees with the evaluations exactly: the band it is read against is
    // zero and the arm still passes.
    let relerr = math.scalar_model_relative_error();
    assert!(
        relerr <= math.model_agreement_relative_bound(0.0),
        "large-scale exit has scalar_model_relerr = {:.3e}, must agree with the realized \
             reduction to the rounding of the evaluations \
             (model agrees with actual ⇒ residual is a real multiplier)",
        relerr,
    );
    // (3) Objective change at obj_tol scale. At |obj| ~ 3.5e5 and
    // inner_tol ~ 1e-6, obj_tol ≈ 0.348, and observed Δobj ≈ 1.6e-2.
    let objective_change = 1.589e-2_f64;
    let objective_tol = 1e-6 * (1.0 + 3.484783e5_f64);
    assert!(
        objective_change <= objective_tol,
        "large-scale exit has |Δobj| = {:.3e}, must be <= obj_tol {:.3e}",
        objective_change,
        objective_tol,
    );
}

/// Reproduces the post-diagnostic large-scale trace: the scalar Newton model
/// and objective plateau tests alone look like a constrained-stationary
/// point, but the projected KKT residual is hundreds of times above
/// tolerance and the accepted Newton step is still macroscopic. That is
/// not a terminal certificate; it is a normal in-progress Newton cycle.
#[test]
pub(crate) fn constrained_stationary_certificate_keeps_iterating_when_step_is_large() {
    let math = JointNewtonMathDiagnostic {
        old_kkt_inf: 2.708e4,
        linearized_next_kkt_inf: 2.707e4,
        predicted_reduction: 3.421e-1,
        actual_reduction: 3.421e-1,
        trust_ratio: 1.0,
        step_inf: 2.891e-2,
        proposal_inf: 2.891e-2,
    };
    let objective_change = 3.421e-1;
    let objective_tol = 3.479e-1;
    let residual = 8.102;
    let residual_tol = 2.707e-2;
    let step_tol = 1.2e-5;

    // These are the three non-step conditions that made 0.1.126 reject a
    // seed as soon as objective change touched tolerance.
    let linearized_rel = math.linearized_next_kkt_inf / (1.0 + math.old_kkt_inf);
    assert!(linearized_rel >= 0.5);
    assert!(math.scalar_model_relative_error() <= math.model_agreement_relative_bound(0.0));
    assert!(objective_change <= objective_tol);
    assert!(math.step_inf > step_tol);

    // The projected residual still rules out accepting convergence, but
    // the large step rules out terminal refusal. The loop must continue.
    assert!(residual > residual_tol);
    assert_eq!(
        constrained_stationary_certificate_decision(
            &math,
            objective_change,
            objective_tol,
            step_tol,
            0.0,
            None,
            residual,
            residual_tol,
        ),
        ConstrainedStationaryCertificate::NotCandidate,
    );
}

#[test]
pub(crate) fn residual_steady_geometric_descent_distinguishes_converging_from_plateau() {
    use std::collections::VecDeque;
    // gam#787 duchon centers≥20: the slope block converged geometrically
    // (~0.33×/cycle) but `linearized_rel ≥ 0.5` + flat objective routed it
    // into the plateau-refusal break a few cycles short of tol. The
    // steady-descent guard must keep it iterating.
    let converging: VecDeque<f64> = [6.985e-4, 2.388e-4, 7.987e-5, 2.597e-5]
        .into_iter()
        .collect();
    assert!(
        residual_in_steady_geometric_descent(&converging),
        "a steadily ~0.33x/cycle descending residual must be recognized as converging"
    );
    // A genuine multiplier/null plateau: residual flat/oscillating above tol.
    let plateau: VecDeque<f64> = [2.066e0, 2.063e0, 2.066e0, 2.063e0].into_iter().collect();
    assert!(
        !residual_in_steady_geometric_descent(&plateau),
        "a flat/oscillating residual plateau must NOT be treated as converging"
    );
    // A single lucky drop inside an otherwise flat window must not qualify.
    let noisy: VecDeque<f64> = [2.0e0, 2.0e0, 1.0e-3].into_iter().collect();
    assert!(
        !residual_in_steady_geometric_descent(&noisy),
        "a single-cycle drop must not be mistaken for steady descent"
    );
    // Too few cycles to judge steadiness.
    let short: VecDeque<f64> = [1.0e-3, 3.0e-4].into_iter().collect();
    assert!(
        !residual_in_steady_geometric_descent(&short),
        "fewer than the window of cycles must not assert steady descent"
    );
}

#[test]
pub(crate) fn constrained_stationary_certificate_refuses_only_when_step_is_exhausted() {
    let math = JointNewtonMathDiagnostic {
        old_kkt_inf: 2.708e4,
        linearized_next_kkt_inf: 2.707e4,
        predicted_reduction: 3.421e-1,
        actual_reduction: 3.421e-1,
        trust_ratio: 1.0,
        step_inf: 2.891e-7,
        proposal_inf: 2.891e-7,
    };
    let objective_change = 3.421e-1;
    let objective_tol = 3.479e-1;
    let step_tol = 1.0e-6;
    let residual_tol = 2.707e-2;

    // Inside the certification band (`residual <= 4x residual_tol`, the
    // documented gam#797 conditioning/round-off allowance) a fully
    // stationary iterate is accepted.
    assert_eq!(
        constrained_stationary_certificate_decision(
            &math,
            objective_change,
            objective_tol,
            step_tol,
            0.0,
            None,
            residual_tol,
            residual_tol,
        ),
        ConstrainedStationaryCertificate::Accept,
    );
    assert_eq!(
        constrained_stationary_certificate_decision(
            &math,
            objective_change,
            objective_tol,
            step_tol,
            0.0,
            None,
            // Still within 4x: a residual a hair above 1x must remain
            // accepted, because the active-projected residual genuinely
            // floors just above the scale-relative tolerance.
            residual_tol + 1.0e-12,
            residual_tol,
        ),
        ConstrainedStationaryCertificate::Accept,
    );
    // Beyond the 4x band the residual is too large to be a mere
    // conditioning floor: the certificate must refuse the phantom
    // multiplier rather than fake convergence.
    assert_eq!(
        constrained_stationary_certificate_decision(
            &math,
            objective_change,
            objective_tol,
            step_tol,
            0.0,
            None,
            4.0 * residual_tol + 1.0e-6,
            residual_tol,
        ),
        ConstrainedStationaryCertificate::RefusePhantomMultiplier,
    );
}

/// Negative case: a genuine non-stationary state must NOT trigger
/// the certificate. We construct numbers where the linear solve
/// successfully neutralises g (linearized_rel small) — meaning Newton
/// is making real progress on an unconstrained problem — and verify
/// the certificate does NOT fire.
#[test]
pub(crate) fn joint_newton_math_unconstrained_progress_does_not_match_certificate() {
    let math = JointNewtonMathDiagnostic {
        // Unconstrained Newton: linear solve reduces ‖g‖ by O(1e-12).
        old_kkt_inf: 1.0e3,
        linearized_next_kkt_inf: 1.0e-9,
        predicted_reduction: 5.0e-1,
        actual_reduction: 5.0e-1,
        trust_ratio: 1.0,
        step_inf: 1.0e-12,
        proposal_inf: 1.0e-12,
    };
    assert_eq!(
        constrained_stationary_certificate_decision(
            &math, 1.0e-12, 1.0e-8, 1.0e-8, 0.0, None, 1.0e-12, 1.0e-8,
        ),
        ConstrainedStationaryCertificate::NotCandidate,
        "objective and step exhaustion must not certify a Newton step whose linearized residual is genuinely falling"
    );
}

#[test]
pub(crate) fn projected_stationarity_inf_norm_projects_coupled_linear_kkt_multipliers() {
    let constraints = ConstraintSet::Dense(LinearInequalityConstraints {
        a: array![[1.0, 1.0]],
        b: array![1.0],
    });
    let beta_active = array![0.25, 0.75];

    let residual_valid_multiplier = array![3.0, 3.0];
    let inf_valid = projected_stationarity_inf_norm(
        &residual_valid_multiplier,
        &beta_active,
        Some(&constraints),
    );
    assert_relative_eq!(inf_valid, 0.0_f64, epsilon = 1e-10);
    let vec_valid = projected_linear_constraint_stationarity_vector(
        &residual_valid_multiplier,
        &beta_active,
        &constraints,
    )
    .expect("coupled active projection should succeed");
    assert_relative_eq!(vec_valid[0], 0.0_f64, epsilon = 1e-10);
    assert_relative_eq!(vec_valid[1], 0.0_f64, epsilon = 1e-10);

    let residual_wrong_sign = array![-3.0, -3.0];
    let inf_wrong = projected_stationarity_inf_norm(
        &residual_wrong_sign,
        &beta_active,
        Some(&constraints),
    );
    assert_relative_eq!(inf_wrong, 3.0_f64, epsilon = 1e-12);

    let beta_interior = array![0.75, 0.75];
    let inf_interior = projected_stationarity_inf_norm(
        &residual_valid_multiplier,
        &beta_interior,
        Some(&constraints),
    );
    assert_relative_eq!(inf_interior, 3.0_f64, epsilon = 1e-12);
}

#[test]
pub(crate) fn projected_stationarity_uses_the_tangent_face_without_expanding_tight_rows() {
    // A cone vertex can make every observation inequality tight: here 4,096
    // duplicate rows are all on the face at beta. The certificate reads ONE
    // cone geometry, the tangent face at beta itself (#3513), so the resolvable
    // +2 multiplier mass projects out through the duplicates while the free
    // coordinate's -3 stays as residual.
    let mut a = Array2::<f64>::zeros((4096, 2));
    a.column_mut(0).fill(1.0);
    let constraints = ConstraintSet::Dense(
        LinearInequalityConstraints::new(a, Array1::zeros(4096))
            .expect("repeated tight constraints"),
    );
    let beta = array![0.0_f64, 0.0];
    let residual = array![2.0_f64, -3.0];

    let projected = projected_linear_constraint_stationarity_vector(&residual, &beta, &constraints)
        .expect("tangent-face projection");
    assert_relative_eq!(projected[0], 0.0_f64, epsilon = 1e-10);
    assert_relative_eq!(projected[1], -3.0_f64, epsilon = 1e-10);
}

#[test]
pub(crate) fn scatter_preserves_an_authoritative_empty_face_for_constrained_blocks() {
    let first = ConstraintSet::Dense(
        LinearInequalityConstraints::new(Array2::eye(2), Array1::zeros(2))
            .expect("first constraint block"),
    );
    let last = ConstraintSet::Dense(
        LinearInequalityConstraints::new(array![[1.0_f64]], array![0.0_f64])
            .expect("last constraint block"),
    );
    let constraints = vec![Some(first), None, Some(last)];

    let empty = scatter_joint_active_set(&[], &constraints);
    assert_eq!(empty, vec![Some(Vec::new()), None, Some(Vec::new())]);

    let active = scatter_joint_active_set(&[1, 2], &constraints);
    assert_eq!(active, vec![Some(vec![1]), None, Some(vec![0])]);
}

#[test]
pub(crate) fn joint_stationarity_from_gradient_projects_coupled_linear_constraints() {
    let spec = ParameterBlockSpec {
        name: "coupled".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
            [1.0, 0.0],
            [0.0, 1.0]
        ])),
        offset: array![0.0, 0.0],
        penalties: Vec::new(),
        nullspace_dims: Vec::new(),
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: None,
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let state = ParameterBlockState {
        beta: array![0.25, 0.75],
        eta: array![0.25, 0.75],
    };
    let constraints = ConstraintSet::Dense(LinearInequalityConstraints {
        a: array![[1.0, 1.0]],
        b: array![1.0],
    });
    let s_lambdas = vec![Array2::<f64>::zeros((2, 2))];

    // residual = S beta - gradient = [4, 4] = A_active^T lambda,
    // lambda=4.  This is a valid constrained KKT point and must not be
    // reported as a large free-gradient residual.
    let residual_multiplier = array![4.0, 4.0];
    let gradient = -&residual_multiplier;
    let projected = exact_newton_joint_stationarity_inf_norm_from_gradient(
        &gradient,
        &[state.clone()],
        std::slice::from_ref(&spec),
        &s_lambdas,
        &[Some(constraints.clone())],
        None,
        None,
    )
    .expect("stationarity projection should succeed");
    assert_relative_eq!(projected, 0.0_f64, epsilon = 1e-10);
    let kkt_residual = exact_newton_joint_projected_kkt_residual_for_ift_from_gradient(
        &gradient,
        std::slice::from_ref(&spec),
        &[state.clone()],
        &s_lambdas,
        &[Some(constraints.clone())],
        None,
    )
    .expect("KKT residual assembly should succeed")
    .expect("exact-gradient path should produce residual");
    assert_relative_eq!(kkt_residual.as_array()[0], 0.0_f64, epsilon = 1e-10);
    assert_relative_eq!(kkt_residual.as_array()[1], 0.0_f64, epsilon = 1e-10);

    // Wrong-signed normal residual means the active constraint wants to
    // release. That is not convergence and must remain visible.
    let wrong_signed_gradient = residual_multiplier;
    let unprojected = exact_newton_joint_stationarity_inf_norm_from_gradient(
        &wrong_signed_gradient,
        &[state],
        &[spec],
        &s_lambdas,
        &[Some(constraints)],
        None,
        None,
    )
    .expect("stationarity projection should succeed");
    assert_relative_eq!(unprojected, 4.0_f64, epsilon = 1e-12);
}

/// gam#979: the stationarity certificate must project out the KKT multipliers of
/// ACTIVE SIMPLE LOWER BOUNDS (the box-bound analog of the linear-constraint
/// projection) — but ONLY when the sign is valid. A coordinate at its lower
/// bound whose objective-gradient residual pushes INTO the bound (residual ≥ 0,
/// a nonnegative multiplier) is at a valid constrained optimum and is projected
/// to zero; a coordinate at its bound whose residual is NEGATIVE (wants to LEAVE
/// the bound) is NOT optimal and MUST remain in the residual so the certificate
/// still refuses. This regresses the survival marginal-slope hang, where the
/// monotone-baseline-hazard block sat at its ≥0 bound with a large valid
/// multiplier that the (linear-only) projection left in the residual, mis-
/// refusing a genuinely-optimal constrained iterate.
#[test]
pub(crate) fn stationarity_projects_valid_lower_bound_multiplier_but_keeps_wrong_sign_979() {
    // One block, width 2, β pinned at its lower bound [0, 0].
    let spec = ParameterBlockSpec {
        name: "box-bound".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
            [1.0, 0.0],
            [0.0, 1.0]
        ])),
        offset: array![0.0, 0.0],
        penalties: Vec::new(),
        nullspace_dims: Vec::new(),
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(array![0.0, 0.0]),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let state = ParameterBlockState {
        beta: array![0.0, 0.0],
        eta: array![0.0, 0.0],
    };
    let s_lambdas = vec![Array2::<f64>::zeros((2, 2))];
    let lower_bounds = array![0.0_f64, 0.0_f64];

    // residual = Sβ − gradient = −gradient (S=0). Coord 0: residual=+626 (valid
    // nonneg lower-bound multiplier, the bound holds) → projected out. Coord 1:
    // residual=−5 (wants to LEAVE the bound) → NOT optimal, must survive.
    let gradient = array![-626.0_f64, 5.0_f64];
    let inf = exact_newton_joint_stationarity_inf_norm_from_gradient(
        &gradient,
        std::slice::from_ref(&state),
        std::slice::from_ref(&spec),
        &s_lambdas,
        &[None],
        Some(&lower_bounds),
        None,
    )
    .expect("box-bound stationarity projection should succeed");
    // The valid +626 multiplier is projected out; the wrong-signed −5 remains.
    assert_relative_eq!(inf, 5.0_f64, epsilon = 1e-12);

    // Without the bounds (None) the certificate has no box path and reads the
    // raw 626 — the pre-fix behaviour that mis-refused the constrained optimum.
    let inf_no_bounds = exact_newton_joint_stationarity_inf_norm_from_gradient(
        &gradient,
        std::slice::from_ref(&state),
        std::slice::from_ref(&spec),
        &s_lambdas,
        &[None],
        None,
        None,
    )
    .expect("stationarity projection should succeed");
    assert_relative_eq!(inf_no_bounds, 626.0_f64, epsilon = 1e-12);
}

#[test]
pub(crate) fn kkt_residual_uses_cached_joint_gradient_without_re_evaluating_family() {
    let spec = ParameterBlockSpec {
        name: "cached-gradient".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
            [1.0, 0.0],
            [0.0, 1.0]
        ])),
        offset: array![0.0, 0.0],
        penalties: Vec::new(),
        nullspace_dims: Vec::new(),
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: None,
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let state = ParameterBlockState {
        beta: array![2.0, -1.0],
        eta: array![2.0, -1.0],
    };
    let s_lambda = Array2::<f64>::eye(2);
    let expected_residual = array![0.25, -0.5];
    let cached_gradient = s_lambda.dot(&state.beta) - &expected_residual;

    let residual = exact_newton_joint_kkt_residual_for_ift_from_cached_gradient(
        &OneBlockAlwaysErrorFamily,
        std::slice::from_ref(&spec),
        std::slice::from_ref(&state),
        std::slice::from_ref(&s_lambda),
        Some(&cached_gradient),
        None,
    )
    .expect("cached gradient path should not call family.evaluate()")
    .expect("cached gradient should produce a KKT residual");

    assert_relative_eq!(
        residual.as_array()[0],
        expected_residual[0],
        epsilon = 1e-12
    );
    assert_relative_eq!(
        residual.as_array()[1],
        expected_residual[1],
        epsilon = 1e-12
    );
}

#[test]
pub(crate) fn projected_stationarity_vector_uses_penalized_residual_not_raw_score() {
    let spec = ParameterBlockSpec {
        name: "score-cancellation".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
            [1.0, 0.0],
            [0.0, 1.0]
        ])),
        offset: array![0.0, 0.0],
        penalties: Vec::new(),
        nullspace_dims: Vec::new(),
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: None,
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let state = ParameterBlockState {
        beta: array![10.0, -4.0],
        eta: array![10.0, -4.0],
    };
    let s_lambda = array![[2.0, 0.0], [0.0, 3.0]];
    let gradient = array![19.5, -12.25];

    let residual = exact_newton_joint_projected_stationarity_vector_from_gradient(
        &gradient,
        std::slice::from_ref(&state),
        std::slice::from_ref(&spec),
        std::slice::from_ref(&s_lambda),
        &[None],
        None,
    )
    .expect("projected stationarity residual should assemble");

    assert_relative_eq!(residual[0], 0.5, epsilon = 1e-12);
    assert_relative_eq!(residual[1], 0.25, epsilon = 1e-12);
}

#[test]
pub(crate) fn zero_psi_derivative_operator_acts_as_zero_map() {
    let n = 17usize;
    let p = 5usize;
    // Axes 0 and 1 are exercised below, including as a cross pair.
    let op = ZeroPsiDerivativeOperator::new(n, p, 2);

    assert_eq!(op.n_data(), n);
    assert_eq!(op.p_out(), p);

    let u = Array1::from_iter((0..p).map(|k| 1.0 + k as f64));
    let v = Array1::from_iter((0..n).map(|k| 1.0 - 0.5 * k as f64));

    let fwd = op.forward_mul(0, &u.view()).expect("forward_mul");
    assert_eq!(fwd.len(), n);
    assert!(fwd.iter().all(|x| *x == 0.0));

    let trn = op.transpose_mul(0, &v.view()).expect("transpose_mul");
    assert_eq!(trn.len(), p);
    assert!(trn.iter().all(|x| *x == 0.0));

    let fwd2 = op
        .forward_mul_second_diag(0, &u.view())
        .expect("forward_mul_second_diag");
    assert_eq!(fwd2.len(), n);
    assert!(fwd2.iter().all(|x| *x == 0.0));

    let trn2 = op
        .transpose_mul_second_diag(0, &v.view())
        .expect("transpose_mul_second_diag");
    assert_eq!(trn2.len(), p);
    assert!(trn2.iter().all(|x| *x == 0.0));

    let fwd_cross = op
        .forward_mul_second_cross(0, 1, &u.view())
        .expect("forward_mul_second_cross");
    assert_eq!(fwd_cross.len(), n);
    assert!(fwd_cross.iter().all(|x| *x == 0.0));

    let trn_cross = op
        .transpose_mul_second_cross(0, 1, &v.view())
        .expect("transpose_mul_second_cross");
    assert_eq!(trn_cross.len(), p);
    assert!(trn_cross.iter().all(|x| *x == 0.0));

    let chunk = op.row_chunk_first(0, 3..7).expect("row_chunk_first");
    assert_eq!(chunk.dim(), (4, p));
    assert!(chunk.iter().all(|x| *x == 0.0));

    let chunk_diag = op
        .row_chunk_second_diag(0, 0..n)
        .expect("row_chunk_second_diag");
    assert_eq!(chunk_diag.dim(), (n, p));
    assert!(chunk_diag.iter().all(|x| *x == 0.0));

    let chunk_cross = op
        .row_chunk_second_cross(0, 1, 1..3)
        .expect("row_chunk_second_cross");
    assert_eq!(chunk_cross.dim(), (2, p));
    assert!(chunk_cross.iter().all(|x| *x == 0.0));

    let mut row = Array1::from_elem(p, 9.5);
    op.row_vector_first_into(0, 4, row.view_mut())
        .expect("row_vector_first_into");
    assert!(row.iter().all(|x| *x == 0.0));

    // The operator must not advertise dense materialization — production
    // hot paths rely on this to avoid forming an (n, p) buffer.
    assert!(op.as_materializable().is_none());
}

/// At large scale (n=320 000, p=101) a dense `Array2::zeros((n, p))`
/// for an unused ψ-derivative slot consumes ≈ 0.24 GiB; the spatial-
/// adaptive baseline used to allocate one per ψ coordinate (≈ 1.4 GiB
/// of guaranteed-zero memory at six coords). Replacing the dense zero
/// matrix with a `(0, 0)` shape sentinel — without an implicit
/// operator — must still resolve to `PsiDesignMap::Zero` so callers
/// see exact-zero semantics with O(1) memory.
#[test]
pub(crate) fn spatial_adaptive_zero_xpsi_uses_zero_map_without_dense_allocation() {
    let n = 320_000usize;
    let p = 101usize;
    let deriv = CustomFamilyBlockPsiDerivative {
        penalty_index: None,
        x_psi: Array2::<f64>::zeros((0, 0)),
        s_psi: Array2::<f64>::zeros((0, 0)),
        s_psi_components: None,
        s_psi_penalty_components: None,
        x_psi_psi: None,
        s_psi_psi: None,
        s_psi_psi_components: None,
        s_psi_psi_penalty_components: None,
        implicit_operator: None,
        implicit_axis: 0,
        implicit_group_id: None,
    };
    let policy = gam_runtime::resource::ResourcePolicy::default_library();
    let map = resolve_custom_family_x_psi_map(
        &deriv,
        n,
        p,
        0..n,
        "spatial-adaptive zero sentinel",
        &policy,
    )
    .expect("resolve x_psi map for (0, 0)-sentinel deriv");
    match map {
        PsiDesignMap::Zero { nrows, ncols } => {
            assert_eq!(nrows, n);
            assert_eq!(ncols, p);
        }
        other => panic!(
            "(0, 0) x_psi sentinel must resolve to PsiDesignMap::Zero, got {:?}",
            std::mem::discriminant(&other)
        ),
    }
}

#[test]
pub(crate) fn zero_psi_derivative_operator_resolves_to_zero_design_map() {
    let n = 12usize;
    let p = 4usize;
    let zero_op: Arc<dyn CustomFamilyPsiDerivativeOperator> =
        Arc::new(ZeroPsiDerivativeOperator::new(n, p, 1));
    let deriv = CustomFamilyBlockPsiDerivative {
        penalty_index: None,
        x_psi: Array2::<f64>::zeros((0, 0)),
        s_psi: Array2::<f64>::zeros((0, 0)),
        s_psi_components: None,
        s_psi_penalty_components: None,
        x_psi_psi: None,
        s_psi_psi: None,
        s_psi_psi_components: None,
        s_psi_psi_penalty_components: None,
        implicit_operator: Some(Arc::clone(&zero_op)),
        implicit_axis: 0,
        implicit_group_id: None,
    };
    let policy = gam_runtime::resource::ResourcePolicy::default_library();
    let map = resolve_custom_family_x_psi_map(&deriv, n, p, 0..n, "zero", &policy)
        .expect("resolve x_psi map");
    let u = Array1::from_iter((0..p).map(|k| 1.0 + k as f64));
    let fwd = map.forward_mul(u.view()).expect("forward_mul map");
    assert_eq!(fwd.len(), n);
    assert!(fwd.iter().all(|x| *x == 0.0));

    let chunk = map.row_chunk(2..5).expect("row_chunk map");
    assert_eq!(chunk.dim(), (3, p));
    assert!(chunk.iter().all(|x| *x == 0.0));

    let map_second =
        resolve_custom_family_x_psi_psi_map(&deriv, &deriv, 0, n, p, 0..n, "zero", &policy)
            .expect("resolve x_psi_psi map");
    let fwd_second = map_second
        .forward_mul(u.view())
        .expect("forward_mul second");
    assert_eq!(fwd_second.len(), n);
    assert!(fwd_second.iter().all(|x| *x == 0.0));
}

/// A smooth with one length scale carries no group and numbers its axis 0. Two of them in one
/// block are still two coordinates: each has its own second derivative and none across the pair.
#[test]
fn two_isotropic_smooths_have_no_design_derivative_across_the_pair() {
    let (n, p) = (3, 4);
    let policy = gam_runtime::resource::ResourcePolicy::default_library();
    let empty = || Array2::<f64>::zeros((0, 0));
    let smooth = |second: &Array2<f64>, columns: std::ops::Range<usize>| {
        let mut deriv =
            CustomFamilyBlockPsiDerivative::new(None, empty(), empty(), None, None, None, None);
        deriv.implicit_operator = Some(
            build_embedded_dense_psi_operator(&(second * 2.0), second, None, columns, p, 0)
                .expect("dense operator"),
        );
        deriv
    };
    let second_a = array![[0.5, 1.0], [1.5, 2.0], [2.5, 3.0]];
    let second_b = array![[-1.0, 0.25], [-1.5, 0.5], [-2.0, 0.75]];
    let block = [smooth(&second_a, 0..2), smooth(&second_b, 2..4)];
    let second = |i: usize, j: usize| {
        resolve_custom_family_x_psi_psi_map(&block[i], &block[j], j, n, p, 0..n, "pair", &policy)
            .and_then(|map| map.row_chunk(0..n))
            .expect("second design derivative")
    };

    assert_eq!(second(0, 0).slice(ndarray::s![.., 0..2]), second_a);
    assert_eq!(second(1, 1).slice(ndarray::s![.., 2..4]), second_b);
    assert_eq!(second(0, 1), Array2::<f64>::zeros((n, p)));
    assert_eq!(second(1, 0), Array2::<f64>::zeros((n, p)));

    let narrow = resolve_custom_family_x_psi_psi_map(
        &block[0], &block[0], 0, n, p + 1, 0..n, "narrow", &policy,
    );
    assert!(narrow.is_err(), "an operator of another width is not a design that stands still");
}

#[test]
pub(crate) fn rowwise_kronecker_psi_row_chunks_are_window_consistent() {
    let first = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
    let second_diag = array![[0.5, 1.0], [1.5, 2.0], [2.5, 3.0]];
    let second_cross = array![[-1.0, 0.25], [-1.5, 0.5], [-2.0, 0.75]];
    let base = build_embedded_dense_psi_operator(
        &first,
        &second_diag,
        Some(&vec![(1, second_cross.clone())]),
        0..2,
        2,
        0,
    )
    .expect("embedded dense base");
    let time_a = Arc::new(array![[1.0, 0.0], [0.5, 1.0], [1.5, -0.5]]);
    let time_b = Arc::new(array![[0.25, 2.0], [-1.0, 0.75], [0.0, 1.25]]);
    let op = build_rowwise_kronecker_psi_operator(base, vec![time_a, time_b])
        .expect("rowwise kronecker psi operator");
    let mat = op
        .as_materializable()
        .expect("rowwise operator dense reference");
    let rows = 1..5;

    let first_dense = mat.materialize_first(0).expect("dense first");
    let first_chunk = op.row_chunk_first(0, rows.clone()).expect("chunk first");
    assert_eq!(
        first_chunk,
        first_dense.slice(ndarray::s![rows.clone(), ..]).to_owned()
    );

    let diag_full = op
        .row_chunk_second_diag(0, 0..op.n_data())
        .expect("full row-chunk diag");
    let diag_chunk = op
        .row_chunk_second_diag(0, rows.clone())
        .expect("chunk diag");
    assert_eq!(
        diag_chunk,
        diag_full.slice(ndarray::s![rows.clone(), ..]).to_owned()
    );

    let cross_full = op
        .row_chunk_second_cross(0, 1, 0..op.n_data())
        .expect("full row-chunk cross");
    let cross_chunk = op
        .row_chunk_second_cross(0, 1, rows.clone())
        .expect("chunk cross");
    assert_eq!(
        cross_chunk,
        cross_full.slice(ndarray::s![rows, ..]).to_owned()
    );
}

#[test]
pub(crate) fn joint_trust_region_radius_update_accept_reject_logic() {
    let accepted = update_joint_trust_region_radius(1.0, 1.0, 2.0, 2.0, 2.0, 1.0e-6, 0.0, 0.0, false);
    assert!(accepted.accepted);
    assert!((accepted.rho - 1.0).abs() < 1.0e-12);
    assert!((accepted.radius - 2.0).abs() < 1.0e-12);
    assert_eq!(accepted.decision.label(), "grow_at_boundary");

    let rejected = update_joint_trust_region_radius(1.0, 0.5, -0.1, 2.0, 2.0, 1.0e-6, 0.0, 0.0, false);
    assert!(!rejected.accepted);
    assert!(rejected.rho < 0.0);
    assert!((rejected.radius - 0.25).abs() < 1.0e-12);
    assert_eq!(rejected.decision.label(), "shrink_reject");

    let rejected_inside_radius =
        update_joint_trust_region_radius(1.0, 1.0e-3, -0.1, 2.0, 2.0, 1.0e-6, 0.0, 0.0, false);
    assert!(!rejected_inside_radius.accepted);
    assert!(
        rejected_inside_radius.radius < 1.0e-3,
        "a rejected in-radius step must be outside the next trust region"
    );
    assert!((rejected_inside_radius.radius - 5.0e-4).abs() < 1.0e-12);
    assert_eq!(rejected_inside_radius.decision.label(), "shrink_reject");

    // `eta_accept = 0.1 < rho < eta_shrink = 0.25`: taken, radius quartered.
    let poor = update_joint_trust_region_radius(1.0, 0.5, 0.15, 1.0, 1.0, 1.0e-6, 0.0, 0.0, false);
    assert!(poor.accepted);
    assert!((poor.rho - 0.15).abs() < 1.0e-12);
    assert!((poor.radius - 0.25).abs() < 1.0e-12);
    assert_eq!(poor.decision.label(), "shrink_marginal_accept");

    // `0 < rho <= eta_accept`: a decrease, but a tenth of what the model
    // promised or less is not sufficient decrease (Sun–Nocedal Algorithm 1).
    let insufficient =
        update_joint_trust_region_radius(1.0, 0.5, 0.05, 1.0, 1.0, 1.0e-6, 0.0, 0.0, false);
    assert!(!insufficient.accepted);
    assert!((insufficient.rho - 0.05).abs() < 1.0e-12);
    assert_eq!(insufficient.decision.label(), "shrink_reject");
}

/// gam#2600: geometric boundary contact only warrants a larger trust region
/// when the local model resolves useful decrease there. A chord whose entire
/// predicted decrease is below the objective tolerance carries no evidence
/// that the radius constrained progress, even when its gain ratio is excellent.
#[test]
pub(crate) fn joint_trust_region_growth_requires_predicted_decrease_above_objective_tol_2600() {
    const OLD_RADIUS: f64 = 1.0;
    const OBJECTIVE_TOL: f64 = 1.0e-3;

    let below_tolerance = update_joint_trust_region_radius(
        OLD_RADIUS,
        OLD_RADIUS,
        1.0e-2,
        0.5 * OBJECTIVE_TOL,
        0.5 * OBJECTIVE_TOL,
        OBJECTIVE_TOL,
        0.0,
        0.0,
        false,
    );
    assert!(below_tolerance.accepted);
    assert_eq!(below_tolerance.decision.label(), "hold_inside");
    assert_eq!(below_tolerance.radius, OLD_RADIUS);

    let above_tolerance = update_joint_trust_region_radius(
        OLD_RADIUS,
        OLD_RADIUS,
        2.0 * OBJECTIVE_TOL,
        2.0 * OBJECTIVE_TOL,
        2.0 * OBJECTIVE_TOL,
        OBJECTIVE_TOL,
        0.0,
        0.0,
        false,
    );
    assert!(above_tolerance.accepted);
    assert_eq!(above_tolerance.decision.label(), "grow_at_boundary");
    assert_eq!(above_tolerance.radius, 2.0 * OLD_RADIUS);

    let rejected_below_tolerance = update_joint_trust_region_radius(
        OLD_RADIUS,
        OLD_RADIUS,
        -0.1,
        0.5 * OBJECTIVE_TOL,
        0.5 * OBJECTIVE_TOL,
        OBJECTIVE_TOL,
        0.0,
        0.0,
        false,
    );
    assert!(!rejected_below_tolerance.accepted);
    assert_eq!(rejected_below_tolerance.decision.label(), "shrink_reject");
    assert!(rejected_below_tolerance.radius < OLD_RADIUS);

    let non_boundary = update_joint_trust_region_radius(
        OLD_RADIUS,
        0.5 * OLD_RADIUS,
        2.0 * OBJECTIVE_TOL,
        2.0 * OBJECTIVE_TOL,
        2.0 * OBJECTIVE_TOL,
        OBJECTIVE_TOL,
        0.0,
        0.0,
        false,
    );
    assert!(non_boundary.accepted);
    assert_eq!(non_boundary.decision.label(), "hold_inside");
    assert_eq!(non_boundary.radius, OLD_RADIUS);
}

/// gam#2714: the growth test's evidence is the model's decrease at its own
/// minimum along the step's ray. The minimum is scale-invariant in the step, so
/// a chord cut from a Newton step reads the unconstrained model decrease however
/// hard it was cut; a step already past that minimum, and a ray with no minimum,
/// read the decrease at the step unchanged.
#[test]
pub(crate) fn the_ray_minimum_is_the_decrease_a_truncated_newton_chord_was_cut_from_2714() {
    let hessian = ndarray::array![[4.0_f64, 1.0], [1.0, 3.0]];
    let rhs = ndarray::array![1.0_f64, 2.0];
    // H⁻¹·rhs = [1, 7]/11, so the unconstrained model decrease ½·rhs·H⁻¹·rhs is 15/22.
    let newton = ndarray::array![1.0_f64 / 11.0, 7.0 / 11.0];
    let newton_decrease = 15.0_f64 / 22.0;
    assert!(
        (hessian.dot(&newton) - &rhs).iter().all(|r| r.abs() <= 1.0e-14),
        "the fixture's Newton step must solve its own system"
    );

    // Cut to 1/38, the proposal-to-chord ratio the veteran frailty solve held at
    // cycle 49 (`|prop|∞ = 9.863e-2` served as `|δ|∞ = 2.589e-3`).
    let alpha = 1.0_f64 / 38.0;
    let chord = newton.mapv(|v| alpha * v);
    let h_chord = hessian.dot(&chord);
    let predicted = joint_quadratic_predicted_reduction(&rhs, &h_chord, &chord);
    let along_ray = joint_quadratic_reduction_along_ray(&rhs, &h_chord, &chord);
    assert!(
        (along_ray - newton_decrease).abs() <= 1.0e-12 * newton_decrease,
        "the ray minimum of a Newton chord is the unconstrained model decrease; got {along_ray:.17e}"
    );
    assert!(
        (predicted - newton_decrease * (2.0 * alpha - alpha * alpha)).abs() <= 1.0e-12 * predicted,
        "the chord's own prediction scales with the cut, which is what held the radius; got \
         {predicted:.17e}"
    );

    // Past the minimum: twice the Newton step overshoots it.
    let overshoot = newton.mapv(|v| 2.0 * v);
    let h_overshoot = hessian.dot(&overshoot);
    assert_eq!(
        joint_quadratic_reduction_along_ray(&rhs, &h_overshoot, &overshoot),
        joint_quadratic_predicted_reduction(&rhs, &h_overshoot, &overshoot),
    );

    // No minimum: negative curvature along the ray.
    let indefinite = ndarray::array![[1.0_f64, 0.0], [0.0, -2.0]];
    let descent = ndarray::array![0.0_f64, 1.0];
    let h_descent = indefinite.dot(&descent);
    assert_eq!(
        joint_quadratic_reduction_along_ray(&descent, &h_descent, &descent),
        joint_quadratic_predicted_reduction(&descent, &h_descent, &descent),
    );
}

/// gam#2714: a chord cut to the trust radius predicts a decrease that shrinks
/// with the radius, so growing only when THAT prediction clears the objective
/// tolerance holds a small radius for good. Measured on the veteran frailty
/// witness at `a51f93e39` (`sw4-logs/disc2_C.391105.log`), cycle 49: `ρ = 1.000`,
/// `pred = +3.456e-4` against `objective_tol = 5.427e-4`, `r = 1.314e-2 (held)`,
/// `|δ| = 1.451e-2`, `|prop|∞ = 9.863e-2` served as `|δ|∞ = 2.589e-3`. The
/// radius and decision were the same every cycle to 79, and the solve exited on
/// the stall guard at `best_residual_inf = 1.499e1` against `1.245e-5`.
#[test]
pub(crate) fn a_truncated_convex_chord_grows_the_region_its_own_prediction_would_hold_2714() {
    const RADIUS: f64 = 1.314e-2;
    const STEP_NORM: f64 = 1.451e-2;
    const PREDICTED: f64 = 3.456e-4;
    const OBJECTIVE: f64 = 5.417072e2;
    let objective_tol = 1.0e-6 * (1.0 + OBJECTIVE);
    // The chord is `α = |δ|∞/|prop|∞` of its proposal. On a convex model whose
    // proposal is the Newton step, the chord predicts `2α − α²` of the
    // unconstrained decrease, and that decrease is what the ray minimum reads.
    let alpha = 2.589e-3 / 9.863e-2;
    let along_ray = PREDICTED / (2.0 * alpha - alpha * alpha);
    assert!(
        PREDICTED <= objective_tol && along_ray > objective_tol,
        "the fixture must straddle the tolerance: pred={PREDICTED:.3e} ray={along_ray:.3e} \
         tol={objective_tol:.3e}"
    );

    let held = update_joint_trust_region_radius(
        RADIUS,
        STEP_NORM,
        PREDICTED,
        PREDICTED,
        PREDICTED,
        objective_tol,
        0.0,
        0.0,
        true,
    );
    assert!(held.accepted);
    assert_eq!(
        held.decision.label(),
        "hold_inside",
        "reading the chord's own prediction must reproduce the measured hold"
    );
    assert_eq!(held.radius, RADIUS);

    let grown = update_joint_trust_region_radius(
        RADIUS,
        STEP_NORM,
        PREDICTED,
        PREDICTED,
        along_ray,
        objective_tol,
        0.0,
        0.0,
        true,
    );
    assert!(grown.accepted);
    assert_eq!(grown.decision.label(), "grow_at_boundary");
    assert!(
        grown.radius > RADIUS,
        "a boundary chord whose ray minimum clears the tolerance must enlarge the region; got \
         {:.3e}",
        grown.radius
    );

    // Interior: the same ray evidence buys nothing when the region did not
    // choose the step length.
    let interior = update_joint_trust_region_radius(
        RADIUS,
        0.5 * RADIUS,
        PREDICTED,
        PREDICTED,
        along_ray,
        objective_tol,
        0.0,
        0.0,
        true,
    );
    assert_eq!(interior.decision.label(), "hold_inside");
    assert_eq!(interior.radius, RADIUS);
}

/// gam#979: the coupled marginal↔slope inner joint-Newton must NOT grind its
/// full cycle budget on a near-singular system whose trust region has collapsed
/// to the absolute `1e-12` floor with every line-search attempt rejected
/// (`phantom_multiplier_with_well_conditioned_H`). The deterministic guard fires
/// after `JOINT_COLLAPSED_FLOOR_ALL_REJECT_MAX_CYCLES` consecutive
/// all-reject-at-floor cycles — well before any realistic `inner_max_cycles`.
///
/// This replays the exact counter bookkeeping the loop runs (the same
/// `joint_trust_radius_at_absolute_floor` / `joint_collapsed_floor_all_reject_exit`
/// predicates the production loop calls) over a deterministic per-cycle reject
/// stream, and asserts (a) the guard fires before the budget, (b) it fires at the
/// threshold cycle (not earlier — so a transient reject does not abort a fit), and
/// (c) it never fires while the radius is above the floor (a progressing fit).
#[test]
pub(crate) fn joint_newton_collapsed_trust_region_all_reject_exits_before_grinding_budget() {
    // A representative inner budget. The guard must exit FAR below it.
    let inner_max_cycles = 200usize;
    assert!(
        JOINT_COLLAPSED_FLOOR_ALL_REJECT_MAX_CYCLES < inner_max_cycles / 4,
        "the collapsed-floor guard must exit well before the inner cycle budget"
    );

    // The absolute floor `update_joint_trust_region_radius` clamps to — driven
    // by repeated rejection (it ratchets the radius down by 0.25 each reject).
    let mut radius = 1.0_f64;
    for _ in 0..200 {
        let rejected =
            update_joint_trust_region_radius(radius, 0.5 * radius, -1.0, 2.0, 2.0, 1.0e-6, 0.0, 0.0, false);
        assert!(
            !rejected.accepted,
            "a genuine objective increase must reject"
        );
        radius = rejected.radius;
    }
    assert!(
        joint_trust_radius_at_absolute_floor(radius),
        "sustained rejection must collapse the radius to its absolute 1e-12 floor"
    );
    assert_eq!(
        update_joint_trust_region_radius(radius, 0.5 * radius, -1.0, 2.0, 2.0, 1.0e-6, 0.0, 0.0, false)
            .decision
            .label(),
        "reject_floor",
        "at the floor a rejected step must be classified reject_floor"
    );

    // Replay the loop's per-cycle bookkeeping: every cycle is fully rejected at
    // the collapsed floor. The guard must fire (and the loop break) at exactly
    // the threshold cycle, never grinding to `inner_max_cycles`.
    let mut consecutive = 0usize;
    let mut exit_cycle: Option<usize> = None;
    for cycle in 0..inner_max_cycles {
        let all_attempts_rejected = true;
        let at_floor = joint_trust_radius_at_absolute_floor(radius);
        let all_attempts_rejected_at_floor = all_attempts_rejected && at_floor;
        if all_attempts_rejected_at_floor {
            consecutive += 1;
        } else {
            consecutive = 0;
        }
        if joint_collapsed_floor_all_reject_exit(consecutive, all_attempts_rejected_at_floor) {
            exit_cycle = Some(cycle);
            break;
        }
    }
    let exit_cycle = exit_cycle.expect("collapsed-floor guard must exit, not grind to budget");
    assert_eq!(
        exit_cycle,
        JOINT_COLLAPSED_FLOOR_ALL_REJECT_MAX_CYCLES - 1,
        "guard must fire exactly at the threshold cycle (0-indexed)"
    );
    assert!(
        exit_cycle + 1 < inner_max_cycles,
        "guard must exit ({} cycles) well before the {} budget",
        exit_cycle + 1,
        inner_max_cycles
    );

    // Normal-path preservation: a progressing fit keeps the radius above the
    // floor, so neither the per-cycle predicate nor the streak ever trips —
    // even after far more than the threshold number of rejected (but not
    // floored) cycles.
    let progressing_radius = 1e-3_f64;
    assert!(
        !joint_trust_radius_at_absolute_floor(progressing_radius),
        "an above-floor radius must not count as the absolute floor"
    );
    let mut progressing_consecutive = 0usize;
    for _ in 0..(4 * JOINT_COLLAPSED_FLOOR_ALL_REJECT_MAX_CYCLES) {
        let all_attempts_rejected = true;
        let at_floor = joint_trust_radius_at_absolute_floor(progressing_radius);
        let all_attempts_rejected_at_floor = all_attempts_rejected && at_floor;
        if all_attempts_rejected_at_floor {
            progressing_consecutive += 1;
        } else {
            progressing_consecutive = 0;
        }
        assert!(
            !joint_collapsed_floor_all_reject_exit(
                progressing_consecutive,
                all_attempts_rejected_at_floor
            ),
            "the collapsed-floor guard must never fire while the radius is above the floor"
        );
    }

    // And: even AT the floor, a single accepted (non-reject) cycle resets the
    // streak, so the guard cannot fire on a fit that is still making progress.
    let mut streak = JOINT_COLLAPSED_FLOOR_ALL_REJECT_MAX_CYCLES - 1;
    // An accepted cycle => `all_attempts_rejected_at_floor` is false => reset.
    let accepted_cycle_all_reject_at_floor = false;
    streak = if accepted_cycle_all_reject_at_floor {
        streak + 1
    } else {
        0
    };
    assert!(
        !joint_collapsed_floor_all_reject_exit(streak, accepted_cycle_all_reject_at_floor),
        "an accepted cycle must reset the streak and suppress the guard"
    );
}

/// gam#3240: near convergence at a large objective scale both the prediction
/// and the realized change are inside one evaluation's band, and rounding can
/// flip the sign of the realized change. The Sun–Nocedal ratio
/// `(a + 8ε_f)/(p + 8ε_f)` judges the step on the band the arithmetic carries:
/// `|a − p| ≤ 2ε_f` gives `|rho − 1| < 1/4`, so the step is taken and the
/// region is not shrunk on the sign of rounding.
#[test]
pub(crate) fn joint_trust_region_band_judges_a_rounding_level_sign_flip_3240() {
    let objective_scale: f64 = 1.66e5;
    // The accumulation's bound on the rounding of `F(β) − F(β + δ)`; half of it
    // is the per-evaluation band.
    let ceiling = 2.0 * objective_scale * 1.0e-14;
    let band = joint_objective_evaluation_band(0.0, ceiling);
    assert_eq!(band, 0.5 * ceiling);
    let predicted = 0.1 * band;
    let actual = -0.5 * band;
    let objective_tol = 1.0e-6 * (1.0 + objective_scale.abs());
    let update = update_joint_trust_region_radius(
        1.0,
        0.05,
        actual,
        predicted,
        predicted,
        objective_tol,
        0.0,
        ceiling,
        false,
    );
    let expected_rho = (actual + 8.0 * band) / (predicted + 8.0 * band);
    assert!((update.rho - expected_rho).abs() <= 1.0e-12 * expected_rho.abs());
    assert!(
        (update.rho - 1.0).abs() < 0.25,
        "a realized change within 2·ε_f of the prediction must read as faithful; rho={}",
        update.rho
    );
    assert!(
        update.accepted,
        "a rounding-level sign flip must not reject as failure"
    );
    assert_eq!(update.decision.label(), "hold_inside");
    assert_eq!(update.radius, 1.0);
}

/// gam#3240: the band excuses rounding and nothing more. An objective increase
/// far beyond `2ε_f` is rejected against a rounding-level prediction, and a
/// model that predicts an ascent beyond what the band excuses
/// (`predicted ≤ −8ε_f`) forms no ratio at all.
#[test]
pub(crate) fn joint_trust_region_band_does_not_excuse_a_genuine_increase_3240() {
    let objective_scale: f64 = 1.66e5;
    let ceiling = 2.0 * objective_scale * 1.0e-14;
    let band = joint_objective_evaluation_band(0.0, ceiling);
    let predicted = 0.1 * band;
    let actual = -1.0;
    let objective_tol = 1.0e-6 * (1.0 + objective_scale.abs());
    let update = update_joint_trust_region_radius(
        1.0,
        0.5,
        actual,
        predicted,
        predicted,
        objective_tol,
        0.0,
        ceiling,
        false,
    );
    assert!(
        !update.accepted,
        "objective increase beyond the band must reject"
    );
    assert!(update.rho.is_finite() && update.rho < 0.0);
    assert_eq!(update.decision.label(), "shrink_reject");
    assert!(update.radius <= 0.25);

    let ascent = update_joint_trust_region_radius(
        1.0,
        0.5,
        actual,
        -9.0 * band,
        -9.0 * band,
        objective_tol,
        0.0,
        ceiling,
        false,
    );
    assert!(!ascent.accepted);
    assert!(ascent.rho.is_infinite() && ascent.rho < 0.0);
    assert_eq!(ascent.decision.label(), "shrink_reject");
}

/// One rung of a backtracking ladder, in the quantities the witness reads.
fn ladder_rung(step_norm: f64, actual: f64, predicted: f64) -> (f64, f64, f64) {
    (step_norm, actual, predicted)
}

/// gam#2748: an impossible resolution claim is refused, and gam#2612's real one
/// is not — the two ladders side by side, both from measured runs.
///
/// The witness concludes "one evaluation of `F` carries this much rounding" from
/// a discrepancy that failed to fall at the model remainder's rate. That
/// inference has no upper limit of its own, so a ladder whose rungs are far
/// outside the quadratic model's validity hands it model error and it reports
/// arithmetic. [`ObjectiveAccumulation`] supplies the limit: rounding in a sum of
/// `m` terms cannot exceed `m·ε·Σ|terms|`.
///
/// The two arms are the two real ladders, so this pins the SEPARATION and not a
/// threshold: gam#2612's is admitted with ~5 orders of headroom and gam#2748's is
/// refused by ~9, which is why the ceiling needs no calibration.
#[test]
pub(crate) fn an_impossible_resolution_claim_is_refused_and_a_real_one_is_kept_2748() {
    // ── gam#2612's banded witness. `|β|∞ = 74.7`, `λ = e^8.42 = 4530`, so the
    // penalty accumulates at `max|S_λ|·‖β‖₁² ≈ 2e8` while returning `O(10)`; the
    // ladder's discrepancy sits at `~2e-10` across six decades of `‖δ‖`.
    let banded = ObjectiveAccumulation {
        summed_terms: 344,
        magnitude: 2.0e8,
        logdet_roundoff: 0.0,
    };
    let mut witness = ObjectiveResolutionWitness::default();
    witness.start_ladder();
    for (step_norm, actual, predicted) in [
        ladder_rung(1.0e-1, -2.6e-10, 6.7e-11),
        ladder_rung(1.0e-4, -2.1e-10, 5.9e-13),
        ladder_rung(1.0e-7, -1.9e-10, 5.9e-16),
    ] {
        witness.observe(step_norm, actual, predicted, banded);
    }
    assert!(
        witness.measured() > 0.0,
        "gam#2612's measurement must survive the ceiling: a ladder whose discrepancy \
         is flat across six decades at a scale the penalty demonstrably accumulates IS \
         the arithmetic, and refusing it restores the ratchet #2612 removed"
    );
    assert!(
        witness.refused().is_none(),
        "nothing to refuse on the gam#2612 arm: measured={:.3e}, ceiling={:.3e}",
        witness.measured(),
        banded.roundoff_ceiling(),
    );
    assert!(
        witness.measured() <= banded.roundoff_ceiling(),
        "an admitted measurement is by construction under its own ceiling"
    );

    // ── gam#2748's `papuan_oce4_matern_k6` cycle-0 ladder, verbatim from the
    // shard log. Five rungs, `‖δ‖` from `2.144e5` down to `8.376e2`; the
    // objective at the incumbent is `2.0e3` and `‖β‖∞` reaches `1.6e5`.
    let runaway = ObjectiveAccumulation {
        summed_terms: 6000,
        // |old| + |trial| + max|S_λ|·(‖β_old‖₁² + ‖β_trial‖₁²), generously: an
        // O(1) penalty matrix at ‖β‖₁ ≈ 1e6 and an objective of 8.1e8.
        magnitude: 2.0e3 + 8.1e8 + 1.0e12,
        logdet_roundoff: 0.0,
    };
    let mut runaway_witness = ObjectiveResolutionWitness::default();
    runaway_witness.start_ladder();
    for (step_norm, actual, predicted) in [
        ladder_rung(2.144e5, -2.063e11, 2.064e10),
        ladder_rung(5.361e4, -5.153e10, 9.028e9),
        ladder_rung(1.340e4, -1.288e10, 2.499e9),
        ladder_rung(3.350e3, -3.220e9, 6.398e8),
        ladder_rung(8.376e2, -8.049e8, 1.609e8),
    ] {
        runaway_witness.observe(step_norm, actual, predicted, runaway);
    }
    assert_eq!(
        runaway_witness.measured(),
        0.0,
        "a rounding claim of ~9.7e8 for an objective of 2.0e3 must not become the trust \
         controller's noise floor: it licensed its own acceptance of an 8.0e8 INCREASE"
    );
    let (claim, ceiling) = runaway_witness
        .refused()
        .expect("the ladder DID produce a verdict; the ceiling is what rejected it");
    assert!(
        claim > 1.0e8,
        "NON-VACUITY: the fixture must reproduce the impossible claim itself, else the \
         refusal above would pass on any code (claim={claim:.6e})"
    );
    assert!(
        ceiling < claim,
        "the refusal must be a comparison, not an assumption: claim={claim:.6e}, \
         ceiling={ceiling:.6e}"
    );
    // The separation, stated as a ratio so a future change to either side has to
    // move it by orders rather than by percent.
    assert!(
        claim / ceiling > 1.0e6,
        "claim/ceiling = {:.3e}; this guard is a bound, not a tuned threshold, and a \
         margin this thin would make it one",
        claim / ceiling,
    );
}

/// The CONSEQUENCE of the refusal, on the attempt that was actually accepted
/// (gam#2748).
///
/// Attempt 5 of `papuan_oce4_matern_k6`'s cycle-0 ladder, verbatim: a realized
/// change of `-8.049e8` (an INCREASE of eight hundred million) against a
/// predicted decrease of `+1.609e8`, at an objective of `2.0e3`. Whether the
/// controller takes that step is decided entirely by which noise floor it is
/// handed, so the two arms differ in that one argument and nothing else.
#[test]
pub(crate) fn the_runaway_step_is_rejected_once_its_resolution_claim_is_refused_2748() {
    let objective_scale = 2.0e3_f64;
    let objective_tol = 1.0e-6 * (1.0 + objective_scale.abs());
    let attempt = |measured_resolution: f64| {
        update_joint_trust_region_radius(
            7.899e2,  // radius at the fifth rung
            8.376e2,  // ||delta|| there
            -8.049e8, // actual reduction: the objective got WORSE by 8.049e8
            1.609e8,  // predicted reduction
            1.609e8,  // reduction along the ray: no convexity certificate
            objective_tol,
            measured_resolution,
            0.0,
            true, // the stationarity residual is far above tolerance
        )
    };

    // NON-VACUITY: with the ladder's own claim installed as the evaluation
    // band, the noise-tolerant ratio `(a + 8ε_f)/(p + 8ε_f)` excuses the
    // increase as rounding and TAKES the step. This is the defect, asserted so
    // the fixture cannot stop exercising it: the claim licenses its own
    // acceptance whatever form the controller's noise handling takes.
    let claimed_band = 9.658287e8_f64;
    let with_claim = attempt(claimed_band);
    assert!(
        with_claim.accepted,
        "the measured-resolution band is what accepted an 8.049e8 increase; if this \
         stops being true the arm below is no longer a repair of anything"
    );
    let expected_rho = (-8.049e8 + 8.0 * claimed_band) / (1.609e8 + 8.0 * claimed_band);
    assert!(
        (with_claim.rho - expected_rho).abs() <= 1.0e-12 * expected_rho.abs(),
        "the accept is the band-carrying ratio, not a genuine gain ratio: \
         rho={:.6e}, expected {:.6e}",
        with_claim.rho,
        expected_rho,
    );

    // With the claim refused as impossible, `measured_resolution` stays 0 and,
    // with no ceiling passed, the band is 0: the classical ratio
    // `−8.049e8/1.609e8 ≈ −5` rejects it outright.
    let refused = attempt(0.0);
    assert!(
        !refused.accepted,
        "an eight-hundred-million objective INCREASE must reject once the impossible \
         floor is gone"
    );
    assert!(
        refused.rho.is_finite() && refused.rho < 0.0 || refused.rho.is_infinite(),
        "the rejection must be a model-disagreement rejection: rho={:.6e}",
        refused.rho,
    );
    assert!(
        refused.radius < 7.899e2,
        "and it must SHRINK: radius {:.6e} did not fall below the 7.899e2 it started at",
        refused.radius,
    );
}

/// The ceiling is a bound and never a suppressor: a non-finite accumulation
/// cannot be sized, so it must license everything rather than refuse everything.
#[test]
pub(crate) fn a_log_determinant_at_the_floor_admits_the_ladders_measurement_2718() {
    // `bms_covariance_declined_2718`'s terminal solve, from its own log: 160
    // rows, an objective of ~109 at both endpoints, and a backtracking ladder
    // whose `actual − predicted` held at `6.0e-8` across three decades of
    // `‖δ‖`. The summed-terms ceiling there was `9.9e-12`, and it refused the
    // claim five times while the radius ratcheted to `1e-12`.
    let summed_only = ObjectiveAccumulation {
        summed_terms: 160,
        magnitude: 2.2e2,
        logdet_roundoff: 0.0,
    };
    assert!(summed_only.roundoff_ceiling() < 1.0e-10);
    let mut refused = ObjectiveResolutionWitness::default();
    refused.start_ladder();
    refused.observe(1.0e-4, -3.0e-7, 1.0e-8, summed_only);
    refused.observe(1.0e-7, -6.0e-8, 1.0e-14, summed_only);
    assert_eq!(refused.measured(), 0.0);
    assert!(refused.refused().is_some());
    // The same ladder, with the Jeffreys value's certified rounding at both
    // endpoints (one reduced direction at the `1e-10` floor across 60 centers:
    // `½·60·ε·1e10 ≈ 6.7e-5` per evaluation), is a measurement: the
    // log-determinant CAN round by that much, so what failed to decay is
    // rounding and the shrinks the ladder took are undone.
    let with_logdet = ObjectiveAccumulation {
        logdet_roundoff: 2.0 * 6.7e-5,
        ..summed_only
    };
    assert!(with_logdet.roundoff_ceiling() > 1.0e-4);
    let mut measured = ObjectiveResolutionWitness::default();
    measured.start_ladder();
    measured.observe(1.0e-4, -3.0e-7, 1.0e-8, with_logdet);
    measured.observe(1.0e-7, -6.0e-8, 1.0e-14, with_logdet);
    let resolution = measured.measured();
    assert!(
        resolution > 5.9e-8 && resolution < 6.1e-8,
        "resolution={resolution:.3e}"
    );
    assert!(measured.refused().is_none());
    // An unsizable log-determinant bound refuses nothing, like an unsizable sum.
    let unsizable = ObjectiveAccumulation {
        logdet_roundoff: f64::NAN,
        ..summed_only
    };
    assert!(unsizable.roundoff_ceiling().is_infinite());
}

#[test]
pub(crate) fn an_unsizable_accumulation_refuses_nothing_2748() {
    let unsizable = ObjectiveAccumulation {
        summed_terms: 1,
        magnitude: f64::NAN,
        logdet_roundoff: 0.0,
    };
    assert!(unsizable.roundoff_ceiling().is_infinite());
    let mut witness = ObjectiveResolutionWitness::default();
    witness.start_ladder();
    witness.observe(1.0e-1, -2.6e-10, 6.7e-11, unsizable);
    witness.observe(1.0e-4, -2.1e-10, 5.9e-13, unsizable);
    assert!(witness.measured() > 0.0);
    assert!(witness.refused().is_none());
}

/// gam#2959: the trust loop charges the penalty what each endpoint's `½βᵀS_λβ`
/// summed, `½Σ|β_i S_ij β_j|`, and that is what separates rounding from an
/// evaluator gap on a real ladder. The crude `max|S_λ|·(‖β_old‖₁² + ‖β_trial‖₁²)`
/// it replaced admitted the gap as rounding.
///
/// Both ladders are verbatim from lane-only prints in the trust loop under this
/// charge (job 1245154).
///
/// The refused arm is `survival_marginal_slope_removes_the_conditional_latent_shift`'s
/// cycle-2 ladder. Attempt 0 reads the trial through the fused workspace
/// likelihood and agrees with the incumbent to 2.5e-10. Attempts 1–16 read it
/// through the scalar line-search likelihood and sit 3.4449e-4 above it at every
/// step from 1.0e-4 down to 1.0e-12 (the evaluator gap of gam#2952). A change the
/// step does not move is not the objective moving, and 3.4e-4 is seven times what
/// any summation at this state can round by. Under the crude scale the ceiling was
/// 1.08, and the same solve's cycle 21 accepted a 3.58e-2 objective INCREASE on
/// such a claim (job 1245153).
///
/// The admitted arm is gam#2612's banded witness, cycle 5, whose flat ~1e-10
/// discrepancy is the penalty's real rounding. It must survive the tighter
/// charge, or the #2612 ratchet comes back.
#[test]
pub(crate) fn the_penalty_is_charged_what_it_summed_so_an_evaluator_gap_is_not_rounding_2959() {
    // n = 3000 rows, 432 penalty entries. The explicit pass sums 1.352930e8 over
    // both endpoints, where `max|S_λ|·(‖β_old‖₁² + ‖β_trial‖₁²)` = 3.252230e12.
    let (incumbent, trial) = (2.837656175870e3, 2.837656520358e3);
    let summed = ObjectiveAccumulation::between_endpoints(
        3000,
        432,
        [incumbent, trial],
        [0.5 * 1.352930e8, 0.5 * 1.352930e8],
        [0.0, 0.0],
    );
    let crude = ObjectiveAccumulation {
        summed_terms: 3000,
        magnitude: incumbent + trial + 3.252230e12,
        logdet_roundoff: 0.0,
    };
    let gap_ladder = [
        ladder_rung(2.074986e-4, -2.482921e-10, 2.031140e-13),
        ladder_rung(1.037493e-4, -3.444886e-4, 1.523355e-13),
        ladder_rung(2.593732e-5, -3.444902e-4, 4.760484e-14),
        ladder_rung(6.484330e-6, -3.444884e-4, 1.249627e-14),
        ladder_rung(1.621083e-6, -3.444896e-4, 3.161259e-15),
        ladder_rung(4.052706e-7, -3.444888e-4, 7.926391e-16),
        ladder_rung(1.013177e-7, -3.444895e-4, 1.983051e-16),
        ladder_rung(2.532941e-8, -3.444878e-4, 4.958535e-17),
        ladder_rung(6.332354e-9, -3.444882e-4, 1.239690e-17),
        ladder_rung(1.583088e-9, -3.444883e-4, 3.099261e-18),
        ladder_rung(3.957721e-10, -3.444880e-4, 7.748176e-19),
        ladder_rung(9.894303e-11, -3.444892e-4, 1.937045e-19),
        ladder_rung(2.473576e-11, -3.444890e-4, 4.842614e-20),
        ladder_rung(6.183939e-12, -3.444888e-4, 1.210654e-20),
        ladder_rung(1.545985e-12, -3.444885e-4, 3.026634e-21),
        ladder_rung(1.036508e-12, -3.444889e-4, 2.029211e-21),
        ladder_rung(1.036508e-12, -3.444889e-4, 2.029211e-21),
    ];
    let read = |accumulation: ObjectiveAccumulation| {
        let mut witness = ObjectiveResolutionWitness::default();
        witness.start_ladder();
        for (step_norm, actual, predicted) in gap_ladder {
            witness.observe(step_norm, actual, predicted, accumulation);
        }
        witness
    };

    // NON-VACUITY: under the crude scale the gap IS admitted as rounding. That is
    // the defect, asserted so this fixture cannot stop exercising it.
    let admitted = read(crude);
    assert!(
        admitted.measured() > 3.4e-4,
        "the crude scale's ceiling of {:.3e} must admit the 3.44e-4 gap, else the \
         refusal below repairs nothing (measured={:.3e})",
        crude.roundoff_ceiling(),
        admitted.measured(),
    );

    let refused = read(summed);
    assert_eq!(
        refused.measured(),
        0.0,
        "an objective change no step moves is an evaluator gap, not rounding: it must \
         not become the trust controller's noise floor"
    );
    let (claim, ceiling) = refused
        .refused()
        .expect("the ladder spans two decades, so it reaches a verdict the ceiling refuses");
    assert!(
        (claim - 3.444896e-4).abs() <= 1.0e-10,
        "the refused claim is the gap itself: {claim:.6e}"
    );
    assert!(
        ceiling < claim && ceiling == summed.roundoff_ceiling(),
        "the refusal compares against what the penalty summed: claim={claim:.6e}, \
         ceiling={ceiling:.6e}, summed ceiling={:.6e}",
        summed.roundoff_ceiling(),
    );

    // gam#2612's banded witness, cycle 5: n = 180 rows, 1664 penalty entries, the
    // explicit pass summing 6.005779e6 over both endpoints.
    let banded = ObjectiveAccumulation::between_endpoints(
        180,
        1664,
        [1.612317740935e1, 1.612317740942e1],
        [0.5 * 6.005779e6, 0.5 * 6.005779e6],
        [0.0, 0.0],
    );
    let mut kept = ObjectiveResolutionWitness::default();
    kept.start_ladder();
    for (step_norm, actual, predicted) in [
        ladder_rung(1.034222e-5, -6.883027e-11, 5.176451e-16),
        ladder_rung(2.309286e-6, -1.837535e-10, 2.053588e-16),
        ladder_rung(5.773216e-7, -6.905410e-11, 5.617875e-17),
        ladder_rung(1.443304e-7, -1.110934e-10, 1.434713e-17),
        ladder_rung(3.608260e-8, -6.112799e-11, 3.605685e-18),
    ] {
        kept.observe(step_norm, actual, predicted, banded);
    }
    assert!(
        kept.refused().is_none() && kept.measured() > 6.0e-11,
        "gam#2612's real rounding must survive the summed charge: measured={:.3e}, \
         ceiling={:.3e}, refused={}",
        kept.measured(),
        banded.roundoff_ceiling(),
        kept.refused().is_some(),
    );
}

#[test]
pub(crate) fn joint_objective_roundoff_slack_accepts_large_scale_wobble() {
    let old_objective = 1.218530e5;
    let trial_objective = old_objective + 2.183e-10;
    assert!(
        trial_objective
            <= old_objective + joint_objective_roundoff_slack(old_objective, trial_objective, 0.0),
        "sub-nanounit objective wobble at large scale should not burn all trust attempts"
    );
}

#[test]
pub(crate) fn joint_objective_floor_only_accepts_unresolvable_model_steps() {
    let old_objective = 1.218942e5_f64;
    let actual_reduction = -3.783e-10;
    let predicted_reduction = 9.481e-15;
    let trial_objective = old_objective - actual_reduction;
    assert!(
        joint_objective_floor_reached(
            old_objective,
            trial_objective,
            actual_reduction,
            predicted_reduction,
            0.0,
        ),
        "the repeated large-scale roundoff wobble should terminate immediately"
    );

    assert!(
        !joint_objective_floor_reached(
            old_objective,
            old_objective + 2.0,
            -2.0,
            predicted_reduction,
            0.0,
        ),
        "real objective increases must still be rejected"
    );
    assert!(
        !joint_objective_floor_reached(
            old_objective,
            trial_objective,
            actual_reduction,
            1e-8,
            0.0,
        ),
        "predicted progress the objective resolves must not be hidden by the floor exit"
    );
    // A latent-binary fit repeated this cycle more than 800 times: the promise is
    // below the inner tolerance but above what the settlement accepts.
    assert!(
        !joint_objective_floor_reached(13.0, 13.0 + 3.304e-13, -3.304e-13, 4.838e-13, 0.0),
        "a promise above the objective's resolution is a step to take"
    );
    // A positive-but-noise-level `actual_reduction` must NOT trigger the
    // floor (asymmetric guard). At rank-deficient optima the outer-gradient
    // FD identity (`outer_lamlgradient_matches_finite_differencewhen_joint_exact_path_is_active`,
    // inner_tol=1e-12) relies on the trust-region loop running the same
    // number of attempts at neighbouring λ probes; accepting positive-noise
    // reductions exits a cycle earlier on the probe where round-off
    // happened to land positive and decorrelates the null-space drift.
    let positive_noise_actual = 3.783e-10_f64;
    let positive_noise_trial = old_objective - positive_noise_actual;
    assert!(
        !joint_objective_floor_reached(
            old_objective,
            positive_noise_trial,
            positive_noise_actual,
            predicted_reduction,
            0.0,
        ),
        "positive-noise reductions must NOT trigger the floor; symmetric exit breaks rank-deficient FD identity"
    );
}

#[test]
pub(crate) fn joint_inner_convergence_rejects_objective_flat_non_kkt_stall() {
    // Direct reproduction of the bad 0.1.79 log shape:
    //
    //   obj=4.472714e5 Δobj=5.381e-2 |δ|∞=2.794e-2
    //   residual=5.980e1 tol=4.473e-1
    //
    // The objective and step are both flat at this scale, but the KKT
    // residual is 134x tolerance. Accepting this as an inner optimum makes
    // the envelope-theorem outer gradient invalid, which is what surfaced
    // as outer BFGS objective stalls with |g|≈1e14-1e16.
    let objective = 4.472714e5_f64;
    let inner_tol = 1.0e-6_f64;
    let objective_change = 5.381e-2_f64;
    let accepted_step_inf = 2.794e-2_f64;
    let residual = 5.980e1_f64;
    let residual_tol = inner_tol * (1.0 + objective);
    let step_tol = 1.242e-3_f64;
    let objective_tol = residual_tol;
    let old_flat_step_predicate = objective_change <= objective_tol
        && accepted_step_inf <= objective_tol.sqrt().max(step_tol);

    assert!(
        old_flat_step_predicate,
        "the historical objective-flat/step-flat predicate would have accepted this stalled inner solve"
    );
    assert!(
        !joint_inner_kkt_converged(residual, residual_tol),
        "inner convergence must require KKT residual <= tolerance"
    );
    assert!(
        !joint_inner_kkt_converged(1.5 * residual_tol, residual_tol),
        "near-miss residual slack would still invalidate the outer envelope gradient"
    );
}

#[test]
pub(crate) fn joint_trust_region_block_metric_does_not_starve_unrelated_blocks() {
    const TIME_W: usize = 12;
    const MARG_W: usize = 11;
    const LOG_W: usize = 10;
    const P: usize = TIME_W + MARG_W + LOG_W;

    let mut h = Array2::<f64>::zeros((P, P));
    let mut g = Array1::<f64>::zeros(P);
    h[[0, 0]] = 2.24e8;
    g[0] = -5.6e8;
    for i in 1..TIME_W {
        h[[i, i]] = 1.0 + 0.3 * i as f64;
        g[i] = -0.3 - 0.07 * i as f64;
    }
    for j in 0..MARG_W {
        let idx = TIME_W + j;
        h[[idx, idx]] = 1.2 + 0.2 * j as f64;
        g[idx] = -0.9;
    }
    let log0 = TIME_W + MARG_W;
    h[[log0, log0]] = 1.0e-5;
    g[log0] = -2.173;
    for k in 1..LOG_W {
        let idx = log0 + k;
        h[[idx, idx]] = 1.5 + 0.1 * k as f64;
        g[idx] = -0.4;
    }

    let mut newton = Array1::<f64>::zeros(P);
    for i in 0..P {
        newton[i] = -g[i] / h[[i, i]];
    }

    let mut raw_global = newton.clone();
    let raw_norm = raw_global.iter().map(|v| v * v).sum::<f64>().sqrt();
    if raw_norm.is_finite() && raw_norm > 20.0 {
        raw_global.mapv_inplace(|v| v * (20.0 / raw_norm));
    }
    let raw_linearized = (&g + &h.dot(&raw_global))
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        / (1.0 + g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));
    assert!(
        raw_linearized > 0.99,
        "raw concatenated L2 truncation should reproduce the starvation mechanism"
    );

    let ranges = vec![(0, TIME_W), (TIME_W, TIME_W + MARG_W), (TIME_W + MARG_W, P)];
    let metric_diag = h.diag().to_owned();
    let full_block_norms = joint_trust_region_block_metric_norms(&newton, &ranges, &metric_diag);
    let mut block_metric = newton.clone();
    let block_radii = vec![full_block_norms[0], full_block_norms[1], 20.0];
    truncate_joint_step_to_block_metric_radii(
        &mut block_metric,
        &ranges,
        &metric_diag,
        &block_radii,
    );
    let block_linearized = (&g + &h.dot(&block_metric))
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        / (1.0 + g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));
    assert!(
        block_linearized < 1.0e-6,
        "block-local curvature metric must let the time block neutralize its KKT defect; got {block_linearized:.3e}"
    );
}

#[test]
pub(crate) fn shrink_active_joint_block_trust_radii_strictly_decreases_max_radius() {
    // Regression for the joint-Newton fully-rejected stall. Before the
    // fix, when a boundary block's radius was already at the 1e-12 floor
    // and an interior block held the max, `shrink_active_joint_block_trust_radii`
    // returned the same `max(block_radii)` on every call — the trust
    // region never actually shrank, the dogleg recomputed an identical
    // joint δ, and the inner solver burned `inner_loop_hard_ceiling`
    // cycles before the 8-cycle stall guard finally bailed it out. The
    // fix must guarantee that every call strictly decreases the joint
    // trust radius until the floor.
    let mut block_radii = vec![1.0, 1.0e-12];
    // Boundary block (#1) sits at the radius floor with step at boundary;
    // interior block (#0) has step well inside its radius. Before the
    // fix: only block #1 participates, its radius re-clamps to 1e-12,
    // returned max stays at 1.0 — byte-identical to the previous call.
    let block_step_norms = vec![1.0e-3, 1.0e-12];
    let old_max = block_radii.iter().copied().fold(0.0_f64, f64::max);
    let new_max = shrink_active_joint_block_trust_radii(&mut block_radii, &block_step_norms, 0.25);
    assert!(
        new_max < old_max,
        "joint trust radius must strictly decrease when a step is rejected (was {old_max:.3e}, now {new_max:.3e})"
    );
    // Interior block must have shrunk below its current step norm so the
    // next dogleg step is forced strictly smaller in that block.
    assert!(
        block_radii[0] < block_step_norms[0],
        "interior block radius must drop below its step norm to force a strictly smaller next step (radius {:.3e}, step {:.3e})",
        block_radii[0],
        block_step_norms[0]
    );
}

/// gam#2612: a boundary step whose prediction the objective cannot read must not
/// HOLD a radius that is itself the binding constraint.
///
/// "Held, not grown" (gam#2637) is right for an INTERIOR step — the region did
/// not choose the step length, so enlarging it changes nothing. On the boundary
/// it is a fixed point: the step is short because the radius is small, the
/// prediction is unreadable because the step is short, and "unreadable ⇒ do not
/// grow" then freezes the radius for every remaining cycle. What justifies
/// growing is geometric boundary contact, a very successful band-carrying ratio,
/// a positive prediction no larger than one evaluation's band `ε_f` (gam#3240),
/// and a stationarity residual still above its own tolerance.
#[test]
pub(crate) fn a_boundary_step_below_the_evaluation_band_grows_the_region_2612() {
    let objective_scale: f64 = 1.66e5;
    let ceiling = 2.0 * objective_scale * 1.0e-14;
    let band = joint_objective_evaluation_band(0.0, ceiling);
    // The model's predicted decrease is under one evaluation's band; the
    // realized decrease is an order above it.
    let predicted = 0.1 * band;
    let actual = 10.0 * band;
    let objective_tol = 1.0e-6 * (1.0 + objective_scale.abs());
    assert!(
        predicted <= objective_tol,
        "the fixture must be one objective_tol alone would hold"
    );
    let radius = 1.0_f64;
    let expected_rho = (actual + 8.0 * band) / (predicted + 8.0 * band);
    assert!(
        expected_rho > 0.75,
        "the fixture's ratio must be very successful"
    );

    let on_boundary = update_joint_trust_region_radius(
        radius,
        radius,
        actual,
        predicted,
        predicted,
        objective_tol,
        0.0,
        ceiling,
        true,
    );
    assert!(on_boundary.accepted);
    assert!((on_boundary.rho - expected_rho).abs() <= 1.0e-12 * expected_rho);
    assert_eq!(
        on_boundary.decision,
        JointTrustRegionDecision::GrowAtBoundary
    );
    assert!(
        on_boundary.radius > radius,
        "a boundary step whose prediction sits inside the evaluation band, with the residual \
         still above tolerance, must enlarge the region — holding it is the #2612 fixed point; \
         got {:.3e}",
        on_boundary.radius
    );

    // Interior: the region was not the binding constraint, so gam#2637's
    // "held, not grown" stands unchanged.
    let interior = update_joint_trust_region_radius(
        radius,
        0.1 * radius,
        actual,
        predicted,
        predicted,
        objective_tol,
        0.0,
        ceiling,
        true,
    );
    assert!(interior.accepted);
    assert_eq!(interior.decision, JointTrustRegionDecision::HoldInside);
    assert_eq!(
        interior.radius, radius,
        "an interior step is not evidence for a larger region (gam#2637)"
    );

    // Residual already inside its tolerance: the solve has nothing left to
    // reach, so a larger region is not justified by anything.
    let converged_residual = update_joint_trust_region_radius(
        radius,
        radius,
        actual,
        predicted,
        predicted,
        objective_tol,
        0.0,
        ceiling,
        false,
    );
    assert!(converged_residual.accepted);
    assert_eq!(
        converged_residual.decision,
        JointTrustRegionDecision::HoldInside
    );
    assert_eq!(
        converged_residual.radius, radius,
        "with the stationarity residual already at tolerance there is nothing to grow toward"
    );

    // An accumulation that cannot size its rounding carries no band, so nothing
    // is "unreadable" and `objective_tol` alone decides: held.
    let unsizable = update_joint_trust_region_radius(
        radius,
        radius,
        actual,
        predicted,
        predicted,
        objective_tol,
        0.0,
        f64::INFINITY,
        true,
    );
    assert!(unsizable.accepted);
    assert_eq!(unsizable.decision, JointTrustRegionDecision::HoldInside);
    assert_eq!(unsizable.radius, radius);
}

/// gam#2612: a step sitting EXACTLY on the joint trust sphere must not read as
/// interior just because its mass is split across blocks.
///
/// The joint solve carries two trust constraints — one `D`-metric ball on the
/// whole step and one box per coefficient block — and
/// `WhitenedHessianSpectrum::trust_region_step` scales the JOINT norm to the
/// radius. Because `‖δ‖² = Σ_b ‖δ_b‖²`, `K` blocks of equal mass put every
/// per-block norm at `1/√K` of that radius: `0.707` for the two coefficient
/// blocks of a three-class softmax. Asking the boundary question with a
/// per-block norm and a joint radius therefore answers `false` on a boundary
/// step for every `K ≥ 2`.
#[test]
pub(crate) fn a_joint_boundary_step_is_not_interior_in_its_own_norm_2612() {
    let metric_diag = Array1::from(vec![1.0_f64; 4]);
    let ranges = vec![(0usize, 2usize), (2usize, 4usize)];
    // ‖δ‖ = 1 exactly, split evenly between the two blocks.
    let delta = Array1::from(vec![0.5_f64, 0.5, 0.5, 0.5]);
    let radius = 1.0_f64;

    let joint_norm = joint_trust_region_metric_step_norm(&delta, &metric_diag);
    let block_norms = joint_trust_region_block_metric_norms(&delta, &ranges, &metric_diag);
    assert!(
        (joint_norm - radius).abs() <= 1.0e-15,
        "the fixture must sit on the joint sphere; got {joint_norm:.17e}"
    );
    for norm in &block_norms {
        assert!(
            (norm - std::f64::consts::FRAC_1_SQRT_2).abs() <= 1.0e-15,
            "two blocks of equal mass each carry 1/sqrt(2) of the joint norm; got {norm:.17e}"
        );
    }

    let per_block_reading = block_norms
        .iter()
        .all(|norm| !joint_block_step_hit_trust_boundary(*norm, radius));
    assert!(
        per_block_reading,
        "the mismatched reading is what this test pins: every block reads as interior"
    );
    assert!(
        joint_block_step_hit_trust_boundary(joint_norm, radius),
        "the step IS on the boundary, and the norm paired with this radius must say so"
    );
}

/// gam#2612, the same defect stated as its consequence: with the joint norm the
/// controller GROWS at a boundary step it modelled well; with the per-block
/// reading of the identical step it holds, which is the ratchet — the region
/// shrinks on rejection and can never grow back.
#[test]
pub(crate) fn the_joint_norm_is_what_lets_a_well_modelled_boundary_step_grow_2612() {
    let radius = 1.0_f64;
    let joint_norm = 1.0_f64;
    let two_equal_blocks_read = std::f64::consts::FRAC_1_SQRT_2;
    // A model that predicted the realized decrease exactly: rho = 1, and the
    // predicted reduction is far above the convergence tolerance, so nothing
    // but the boundary test decides whether the region may grow.
    let actual = 1.0_f64;
    let predicted = 1.0_f64;
    let objective_tol = 1.0e-6_f64;

    let joint = update_joint_trust_region_radius(
        radius,
        joint_norm,
        actual,
        predicted,
        predicted,
        objective_tol,
        0.0,
        0.0,
        false,
    );
    assert!(joint.accepted, "rho = 1 must accept");
    assert!(
        joint.radius > radius,
        "a boundary step with a perfect gain ratio must enlarge the region; got {:.3e}",
        joint.radius
    );

    let per_block = update_joint_trust_region_radius(
        radius,
        two_equal_blocks_read,
        actual,
        predicted,
        predicted,
        objective_tol,
        0.0,
        0.0,
        false,
    );
    assert!(per_block.accepted, "the same step is still accepted");
    assert!(
        per_block.radius <= radius,
        "the per-block reading of the SAME step must not grow — this is the ratchet, and it is \
         why a multi-block joint solve could only ever shrink (gam#2612); got {:.3e}",
        per_block.radius
    );
}

/// gam#2612 scope: with ONE block the joint norm IS the block norm, so every
/// single-block family is byte-identical under the repair. This is the claim
/// the fix's blast radius rests on, so it is asserted rather than argued.
#[test]
pub(crate) fn a_single_block_joint_step_reads_identically_in_both_norms_2612() {
    let metric_diag = Array1::from(vec![2.0_f64, 0.5, 3.0]);
    let ranges = vec![(0usize, 3usize)];
    let delta = Array1::from(vec![0.25_f64, -1.5, 0.75]);

    let joint_norm = joint_trust_region_metric_step_norm(&delta, &metric_diag);
    let block_norms = joint_trust_region_block_metric_norms(&delta, &ranges, &metric_diag);
    assert_eq!(block_norms.len(), 1);
    assert_eq!(
        joint_norm.to_bits(),
        block_norms[0].to_bits(),
        "one block: the two norms are the same accumulation in the same order, so they must agree \
         bit for bit, not merely closely"
    );
}

#[test]
pub(crate) fn shrink_active_joint_block_trust_radii_decreases_max_when_max_held_by_interior_block()
{
    // Production stall (Rust CI Test job ~2-hour hang, cycles
    // 117..305+ all logging
    // `r=1.562e-2 (held) decision=shrink_reject |δ|=1.562e-2`
    // identically): the Moré–Sorensen inner trust-region step
    // (`spectrum.trust_region_step(joint_trust_radius)`) uses the
    // SCALAR `joint_trust_radius = max(block_radii)` as its trust
    // constraint. When a boundary block hits its per-block radius
    // (and shrinks) while an interior block holds the joint MAX
    // radius — but the boundary block is NOT yet at the floor, so
    // the `all_boundary_blocks_at_floor` carve-out doesn't fire —
    // only the boundary block participates, the interior max-holder
    // keeps its radius, `max(block_radii)` is held, MS re-computes
    // the byte-identical rejected step, and the inner Newton loop
    // stalls at `inner_loop_hard_ceiling`. The fix makes the
    // max-holder participate even when it's an interior block, so
    // the scalar joint radius strictly decreases on every rejected
    // attempt until the floor (where the `FULLY_REJECTED_STALL_MAX_CYCLES`
    // guard bails cleanly).
    let mut block_radii = vec![1.562e-2, 1.562e-2];
    // Block 0: step at per-block boundary (the boundary block).
    // Block 1: interior step well below its radius.
    // Both blocks share the joint max radius 1.562e-2 — the MS step
    // is constrained by that scalar value.
    let block_step_norms = vec![1.562e-2, 1.0e-6];
    let old_max = block_radii.iter().copied().fold(0.0_f64, f64::max);
    let new_max = shrink_active_joint_block_trust_radii(&mut block_radii, &block_step_norms, 0.25);
    assert!(
        new_max < old_max,
        "joint trust radius (= scalar Moré–Sorensen constraint) must \
             strictly decrease on rejection even when the max is held by \
             an interior block (was {old_max:.3e}, now {new_max:.3e})"
    );
}

#[test]
pub(crate) fn shrink_active_joint_block_trust_radii_pulls_radius_below_step_norm() {
    // The accept-path radius update (`update_joint_trust_region_radius`)
    // pulls the new radius below `0.5 * step_norm` on rejection so the
    // next step is provably smaller; the reject-path block shrink must
    // do the same. Otherwise an interior block with `step_norm <<
    // factor * radius` re-takes the identical Newton step on the next
    // dogleg attempt and the trust-region globalization is degenerate.
    let mut block_radii = vec![1.0];
    let block_step_norms = vec![1.0e-3];
    let new_max = shrink_active_joint_block_trust_radii(&mut block_radii, &block_step_norms, 0.25);
    assert!(
        new_max <= 0.5 * block_step_norms[0],
        "shrunken radius must be ≤ 0.5 · step_norm to force a strictly smaller next step (was {new_max:.3e}, step {:.3e})",
        block_step_norms[0]
    );
}

#[test]
pub(crate) fn blockwise_trust_region_uses_penalized_metric_not_raw_coefficient_size() {
    let spec = ParameterBlockSpec {
        name: "single_block".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::<f64>::zeros((1, 3)),
        )),
        offset: Array1::zeros(1),
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: None,
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let h: Array2<f64> = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0e-10]];
    let work = BlockWorkingSet::ExactNewton {
        gradient: array![0.0, 0.0, 0.0],
        hessian: SymmetricMatrix::Dense(h.clone()),
    };
    let s_lambda = Array2::<f64>::zeros((3, 3));
    let raw_delta: Array1<f64> = array![2.0, -1.0, 2.0e5];
    let raw_inf = raw_delta.iter().fold(0.0_f64, |m, v| {
        let value: f64 = *v;
        m.max(value.abs())
    });
    let radius = 20.0_f64;

    let raw_inf_scaled = &raw_delta * (radius / raw_inf);
    assert!(
        raw_inf_scaled[0].abs() < 1.0e-3,
        "the old raw coefficient cap would starve ordinary coordinates inside the block"
    );

    let (metric_delta, metric_norm) = truncate_block_step_to_metric_radius(
        &spec,
        &work,
        &s_lambda,
        raw_delta,
        radius,
    )
    .expect("block metric truncation should succeed");
    assert!(
        metric_norm < radius,
        "the near-null coordinate is large in beta-space but small in the block's penalized-Hessian metric"
    );
    assert!(
        (metric_delta[0] - 2.0).abs() < 1.0e-12
            && (metric_delta[1] + 1.0).abs() < 1.0e-12
            && (metric_delta[2] - 2.0e5).abs() < 1.0e-6,
        "blockwise trust regions must size steps in objective curvature units, not raw coefficient units"
    );
}

#[test]
pub(crate) fn blockwise_trust_region_never_reverts_to_raw_beta_norm_on_indefinite_curvature() {
    let spec = ParameterBlockSpec {
        name: "single_block".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::<f64>::zeros((1, 3)),
        )),
        offset: Array1::zeros(1),
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: None,
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let h: Array2<f64> = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0e-8]];
    let work = BlockWorkingSet::ExactNewton {
        gradient: array![0.0, 0.0, 0.0],
        hessian: SymmetricMatrix::Dense(h),
    };
    let s_lambda = Array2::<f64>::zeros((3, 3));
    let raw_delta: Array1<f64> = array![2.0, -1.0, 2.0e5];
    let radius = 20.0_f64;

    let old_quadratic = raw_delta.dot(&array![2.0, -1.0, -2.0e-3]);
    assert!(
        old_quadratic < 0.0,
        "fixture must hit the historical non-SPD branch"
    );

    let (metric_delta, metric_norm) = truncate_block_step_to_metric_radius(
        &spec,
        &work,
        &s_lambda,
        raw_delta,
        radius,
    )
    .expect("block metric truncation should succeed");
    assert!(
        metric_norm < radius,
        "indefinite curvature must still use the positive penalized diagonal metric, not raw beta length"
    );
    assert!(
        (metric_delta[0] - 2.0).abs() < 1.0e-12
            && (metric_delta[1] + 1.0).abs() < 1.0e-12
            && (metric_delta[2] - 2.0e5).abs() < 1.0e-6,
        "non-SPD local curvature must not resurrect coefficient-space trust-region scaling"
    );
}

#[test]
pub(crate) fn joint_trust_region_rosenbrock_like_quadratic_is_armijo_safe() {
    // Local Rosenbrock-at-the-valley quadratic in variables (x, y):
    // f ≈ 0.5 * [dx, dy]' H [dx, dy], H = [[802, -400], [-400, 200]].
    // Add a tiny ridge to make the test SPD and use a gradient whose full
    // Newton step crosses the radius, exercising truncation before the
    // objective is evaluated.
    let h = array![[802.0, -400.0], [-400.0, 200.1]];
    let unconstrained = array![1.0, 1.0];
    let gradient = -h.dot(&unconstrained);
    let rhs = -&gradient;
    let mut step = unconstrained.clone();
    let unconstrained_norm = unconstrained.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(unconstrained_norm > 0.25);
    step.mapv_inplace(|v| v * (0.25 / unconstrained_norm));
    let step_norm = step.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(step_norm <= 0.25 + 1.0e-12);

    let h_step = h.dot(&step);
    let predicted = joint_quadratic_predicted_reduction(&rhs, &h_step, &step);
    let old_objective = 0.0;
    let trial_objective = gradient.dot(&step) + 0.5 * step.dot(&h_step);
    let actual = old_objective - trial_objective;
    assert!(predicted > 0.0);
    assert!((predicted - actual).abs() < 1.0e-10);

    let objective_tol = 1.0e-6 * (1.0 + old_objective.abs());
    let update = update_joint_trust_region_radius(
        0.25,
        step_norm,
        actual,
        predicted,
        predicted,
        objective_tol,
        0.0,
        0.0,
        false,
    );
    assert!(update.accepted);
    assert!(trial_objective < old_objective);
}

// Inline RED REPRO moved to tests/joint_newton_isotropic_tr_starvation.rs
// so it survives in-progress refactors of the surrounding test
// support module (this `mod tests { }` currently does not compile due
// to `gam_test_support::*` / `test_outerobjective_andgradient` WIP).

/// Synthetic 3-block fixture where the joint penalized Hessian is
/// rank-deficient inside block 2 (block-diagonal H with two
/// well-conditioned 3x3 identity blocks and a rank-1 third block; all
/// s_lambdas are zero so the penalty does not lift the deficiency).
/// The gradient is concentrated on block 2's null directions so the
/// stationarity residual is dominated by block 2. The report must
/// (a) classify the refusal as `RankDeficientHPen`, (b) record
/// nullity > 0, and (c) name block 2 as the carrying block.
#[test]
pub(crate) fn kkt_refusal_report_classifies_rank_deficient_hpen_third_block() {
    let block_widths = [3usize, 3, 3];
    let total_p: usize = block_widths.iter().sum();
    let block_count = block_widths.len();

    let mut specs: Vec<ParameterBlockSpec> = Vec::with_capacity(block_count);
    let mut states: Vec<ParameterBlockState> = Vec::with_capacity(block_count);
    let mut s_lambdas: Vec<Array2<f64>> = Vec::with_capacity(block_count);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(block_count);
    let names = ["block_a", "block_b", "block_c_rank_deficient"];
    let mut offset = 0usize;
    for (b, &width) in block_widths.iter().enumerate() {
        let start = offset;
        let end = start + width;
        offset = end;
        ranges.push((start, end));
        specs.push(ParameterBlockSpec {
            name: names[b].to_string(),
            design: DesignMatrix::from(Array2::<f64>::zeros((1, width))),
            offset: Array1::zeros(1),
            penalties: vec![],
            nullspace_dims: vec![],
            initial_log_lambdas: Array1::zeros(0),
            initial_beta: None,
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        });
        states.push(ParameterBlockState {
            beta: Array1::zeros(width),
            eta: Array1::zeros(1),
        });
        s_lambdas.push(Array2::<f64>::zeros((width, width)));
    }

    // Block-diagonal H: I(3) ⊕ I(3) ⊕ e0 e0ᵀ (third block rank 1, nullity 2).
    let mut h = Array2::<f64>::zeros((total_p, total_p));
    for i in 0..3 {
        h[[i, i]] = 1.0;
        h[[3 + i, 3 + i]] = 1.0;
    }
    h[[6, 6]] = 1.0;

    let source = JointHessianSource::Dense(h);

    // Concentrate the gradient on block 2's null directions (rows 7,8).
    // With s_lambdas all zero and β=0, the stationarity residual equals
    // -gradient, so block 2 carries the dominant residual mass.
    let mut joint_grad = Array1::<f64>::zeros(total_p);
    joint_grad[7] = 5.0;
    joint_grad[8] = 3.0;
    joint_grad[0] = 1.0e-6;

    let cached_active_sets: Vec<Option<Vec<usize>>> = vec![None; block_count];
    let block_constraints: Vec<Option<ConstraintSet>> = vec![None; block_count];

    let math = JointNewtonMathDiagnostic {
        old_kkt_inf: 5.0,
        linearized_next_kkt_inf: 4.9,
        predicted_reduction: 1.0e-4,
        actual_reduction: 1.0e-4,
        trust_ratio: 1.0,
        step_inf: 1.0e-9,
        proposal_inf: 1.0e-3,
    };

    let residual_tol = 1.0e-6;
    let projected_residual_inf = 5.0;

    let report = compute_kkt_refusal_report(
        42,
        &states,
        &specs,
        &s_lambdas,
        &ranges,
        Some(&joint_grad),
        &cached_active_sets,
        &block_constraints,
        Some(&source),
        total_p,
        1.0e-9,
        1.0e-3,
        1.0,
        residual_tol,
        1.0e-6,
        1.0e-6,
        1.0e-8,
        projected_residual_inf,
        Some(&math),
    );

    assert_eq!(
        report.diagnosis,
        KktRefusalDiagnosis::RankDeficientHPen,
        "block-2 rank-1 H_pen with zero s_lambdas must classify as RankDeficientHPen, got {:?}",
        report.diagnosis,
    );
    assert!(
        report.hpen_nullity_at_rank_tol > 0,
        "rank-1 block embedded in 9x9 block-diagonal H must register nullity > 0, got {}",
        report.hpen_nullity_at_rank_tol,
    );
    assert_eq!(
        report.block_carrying_residual,
        Some(2),
        "block 2 must carry the largest |∇L − Sβ|∞ component; got {:?}, residuals={:?}",
        report.block_carrying_residual,
        report.block_residual_inf,
    );
    assert_eq!(report.block_names.len(), block_count);
    assert_eq!(
        report.block_names[2], "block_c_rank_deficient",
        "carrying-block name should be the third block",
    );
    assert!(
        report
            .format_structured_log(residual_tol)
            .contains("rank_deficient_H_pen"),
        "structured log must surface the diagnosis label",
    );
    assert!(
        report
            .format_bubbled_error()
            .contains("block_c_rank_deficient"),
        "bubbled error must name the carrying block by spec.name",
    );
    assert!(
        report
            .format_bubbled_error()
            .contains("structural or numerical null direction"),
        "rank-deficient refusals should no longer emit the old polynomial-only guidance",
    );
}

/// Round-trip: every variant's `as_str()` output, when embedded in the
/// `diagnosis: <label>` slot of the bubbled-error format, must parse
/// back via `parse_from_error`. seed-accounting's `InnerStatus`
/// classifier reads diagnoses out of bubbled error strings via that
/// parser; if a variant's label diverges between formatter and parser
/// the classifier silently falls back to "unknown" and the early-exit
/// canary degrades to a generic non-converged result.
#[test]
pub(crate) fn kkt_refusal_diagnosis_string_round_trip_through_bubbled_error_parser() {
    for diagnosis in [
        KktRefusalDiagnosis::RankDeficientHPen,
        KktRefusalDiagnosis::PhantomMultiplierWithWellConditionedH,
        KktRefusalDiagnosis::ActiveSetIncomplete,
        KktRefusalDiagnosis::AliasingDetectedAtFit,
    ] {
        let label = diagnosis.as_str();
        // Mimic the trailing slot exactly as `format_bubbled_error`
        // emits it (label at the very end after `; diagnosis: `).
        let synthetic_error = format!(
            "coupled exact-joint inner solve exited the joint Newton path before convergence \
                 — cycle=7 cert REFUSED: residual=1.0e-2 > tol=1.0e-6; \
                 diagnosis: {label}"
        );
        let parsed = KktRefusalDiagnosis::parse_from_error(&synthetic_error);
        assert_eq!(
            parsed,
            Some(diagnosis),
            "label '{label}' must round-trip through parse_from_error; got {:?}",
            parsed,
        );
    }
}

#[test]
pub(crate) fn kkt_refusal_guidance_distinguishes_marginal_slope_coupling_from_polynomial_nullspace()
{
    let phantom = KktRefusalDiagnosis::PhantomMultiplierWithWellConditionedH.guidance();
    assert!(phantom.contains("marginal/slope coupling"));
    assert!(phantom.contains("rather than a"));
    assert!(phantom.contains("Matérn/Duchon polynomial-nullspace failure"));

    let active = KktRefusalDiagnosis::ActiveSetIncomplete.guidance();
    assert!(active.contains("active-set certification failure"));
    assert!(active.contains("not a polynomial-nullspace diagnosis"));

    let alias = KktRefusalDiagnosis::AliasingDetectedAtFit.guidance();
    assert!(alias.contains("drop or reparameterize"));
}

/// Regression canary: a synthetic 3-block fixture chosen to mimic the
/// large-scale rank-deficient-H_pen failure mode — block-diagonal H with
/// a fully degenerate third block and zero s_lambdas — must classify
/// as `RankDeficientHPen` with nullity matching the structural rank
/// deficiency. The post-absorption half,
/// `rank_deficient_hpen_canary_disappears_after_nullspace_absorption`,
/// rewrites the SAME fixture with a full-rank reparameterized basis and
/// requires that the rank-deficiency diagnosis no longer fires.
#[test]
pub(crate) fn rank_deficient_hpen_canary_fires_on_large_scale_shaped_failure() {
    let block_widths = [4usize, 4, 4];
    let total_p: usize = block_widths.iter().sum();
    let block_count = block_widths.len();

    let mut specs: Vec<ParameterBlockSpec> = Vec::with_capacity(block_count);
    let mut states: Vec<ParameterBlockState> = Vec::with_capacity(block_count);
    let mut s_lambdas: Vec<Array2<f64>> = Vec::with_capacity(block_count);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(block_count);
    let names = ["location_block", "scale_block", "marginal_slope_block"];
    let mut offset = 0usize;
    for (b, &width) in block_widths.iter().enumerate() {
        let start = offset;
        let end = start + width;
        offset = end;
        ranges.push((start, end));
        specs.push(ParameterBlockSpec {
            name: names[b].to_string(),
            design: DesignMatrix::from(Array2::<f64>::zeros((1, width))),
            offset: Array1::zeros(1),
            penalties: vec![],
            nullspace_dims: vec![],
            initial_log_lambdas: Array1::zeros(0),
            initial_beta: None,
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        });
        states.push(ParameterBlockState {
            beta: Array1::zeros(width),
            eta: Array1::zeros(1),
        });
        s_lambdas.push(Array2::<f64>::zeros((width, width)));
    }

    // H = I(4) ⊕ I(4) ⊕ 0 — the third block is the marginal-slope
    // pathology: zero Hessian curvature on a 4-D null space the
    // penalty does not constrain (s_lambdas are zero everywhere).
    let mut h = Array2::<f64>::zeros((total_p, total_p));
    for i in 0..4 {
        h[[i, i]] = 1.0;
        h[[4 + i, 4 + i]] = 1.0;
    }
    // Marginal-slope block left as the zero matrix → nullity = 4.

    let source = JointHessianSource::Dense(h);

    // Gradient mass concentrated on the marginal-slope block. With
    // β=0 and S=0, the stationarity residual on that block equals
    // −gradient there, so the carrying block is unambiguous.
    let mut joint_grad = Array1::<f64>::zeros(total_p);
    joint_grad[8] = 4.2;
    joint_grad[9] = 1.7;
    joint_grad[10] = -2.5;
    joint_grad[11] = 0.9;

    let cached_active_sets: Vec<Option<Vec<usize>>> = vec![None; block_count];
    let block_constraints: Vec<Option<ConstraintSet>> = vec![None; block_count];
    let math = JointNewtonMathDiagnostic {
        old_kkt_inf: 4.2,
        linearized_next_kkt_inf: 4.2,
        predicted_reduction: 0.0,
        actual_reduction: 0.0,
        trust_ratio: 0.0,
        step_inf: 0.0,
        proposal_inf: 1.0e-3,
    };

    let report = compute_kkt_refusal_report(
        123,
        &states,
        &specs,
        &s_lambdas,
        &ranges,
        Some(&joint_grad),
        &cached_active_sets,
        &block_constraints,
        Some(&source),
        total_p,
        0.0,
        1.0e-3,
        1.0,
        1.0e-6,
        1.0e-6,
        1.0e-6,
        0.0,
        4.2,
        Some(&math),
    );

    assert_eq!(
        report.diagnosis,
        KktRefusalDiagnosis::RankDeficientHPen,
        "large-scale-shaped marginal-slope failure must classify as RankDeficientHPen \
             (this is the canary nullspace-lead's smooth-construction rework targets)",
    );
    assert!(
        report.hpen_nullity_at_rank_tol >= 4,
        "fully degenerate marginal-slope block (4 zero eigenvalues) must contribute \
             nullity >= 4; got {}",
        report.hpen_nullity_at_rank_tol,
    );
    assert_eq!(
        report.block_carrying_residual,
        Some(2),
        "marginal_slope_block (idx 2) must carry the residual; got {:?}, residuals={:?}",
        report.block_carrying_residual,
        report.block_residual_inf,
    );
    let bubbled = report.format_bubbled_error();
    assert_eq!(
        KktRefusalDiagnosis::parse_from_error(&bubbled),
        Some(KktRefusalDiagnosis::RankDeficientHPen),
        "canary's bubbled-error string must parse back via the classifier's parser",
    );
    assert!(
        bubbled.contains("marginal-slope fits can also expose callback-owned weak directions"),
        "BMS-shaped refusal should mention the callback-owned weak-direction mechanism"
    );
}

/// Post-absorption half of the canary: the marginal-slope synthetic
/// above, rewritten to use a full-rank reparameterized basis with the
/// absorbed polynomial null columns moved into a separate identifiable
/// block, must no longer be diagnosed `RankDeficientHPen`.
#[test]
pub(crate) fn rank_deficient_hpen_canary_disappears_after_nullspace_absorption() {
    let block_widths = [4usize, 4, 4];
    let total_p: usize = block_widths.iter().sum();
    let block_count = block_widths.len();

    let mut specs: Vec<ParameterBlockSpec> = Vec::with_capacity(block_count);
    let mut states: Vec<ParameterBlockState> = Vec::with_capacity(block_count);
    let mut s_lambdas: Vec<Array2<f64>> = Vec::with_capacity(block_count);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(block_count);
    let names = ["location_block", "scale_block", "marginal_slope_block"];
    let mut offset = 0usize;
    for (b, &width) in block_widths.iter().enumerate() {
        let start = offset;
        let end = start + width;
        offset = end;
        ranges.push((start, end));
        specs.push(ParameterBlockSpec {
            name: names[b].to_string(),
            design: DesignMatrix::from(Array2::<f64>::zeros((1, width))),
            offset: Array1::zeros(1),
            penalties: vec![],
            nullspace_dims: vec![],
            initial_log_lambdas: Array1::zeros(0),
            initial_beta: None,
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        });
        states.push(ParameterBlockState {
            beta: Array1::zeros(width),
            eta: Array1::zeros(1),
        });
        s_lambdas.push(Array2::<f64>::zeros((width, width)));
    }

    // Full-rank H across all three blocks — the post-absorption
    // shape: the polynomial null space has been moved out of the
    // smooth and the remaining basis is fully identified by the
    // likelihood Hessian.
    let h = Array2::<f64>::eye(total_p);
    let source = JointHessianSource::Dense(h);
    let joint_grad = Array1::<f64>::zeros(total_p);
    let cached_active_sets: Vec<Option<Vec<usize>>> = vec![None; block_count];
    let block_constraints: Vec<Option<ConstraintSet>> = vec![None; block_count];
    let math = JointNewtonMathDiagnostic {
        old_kkt_inf: 0.0,
        linearized_next_kkt_inf: 0.0,
        predicted_reduction: 0.0,
        actual_reduction: 0.0,
        trust_ratio: 1.0,
        step_inf: 0.0,
        proposal_inf: 0.0,
    };

    let report = compute_kkt_refusal_report(
        0,
        &states,
        &specs,
        &s_lambdas,
        &ranges,
        Some(&joint_grad),
        &cached_active_sets,
        &block_constraints,
        Some(&source),
        total_p,
        0.0,
        0.0,
        1.0,
        1.0e-6,
        1.0e-6,
        1.0e-6,
        0.0,
        0.0,
        Some(&math),
    );

    assert_eq!(
        report.hpen_nullity_at_rank_tol, 0,
        "post-absorption: full-rank H_pen must register nullity 0",
    );
    assert_ne!(
        report.diagnosis,
        KktRefusalDiagnosis::RankDeficientHPen,
        "post-absorption: the rank-deficiency diagnosis must no longer fire",
    );
}

/// Pins the structural effective-df machinery to the exact trace identity
///
/// ```text
/// Σ_j γ_j/(γ_j + λ) = tr{ G (G + λ S)⁻¹ }
/// ```
///
/// on a NON-commuting Gram/penalty pair, where the historical Rayleigh-quotient
/// implementation (diagonal of B only) gave the wrong answer. With
/// `S = diag(1, 4)` and `G = [[1, 0.8], [0.8, 1]]` the true generalized
/// eigenvalues are eig(D^{-1/2} Uᵀ G U D^{-1/2}) ≈ [0.0767072, 1.1732928],
/// whereas the Rayleigh quotients are [1, 0.25]; only the former reproduce the
/// trace identity, and they disagree at λ = 1 (≈0.6111 vs the buggy 0.7000).
#[test]
pub(crate) fn structural_edf_matches_trace_identity_noncommuting_pair() {
    // Penalty S = diag(1, 4).
    let s = array![[1.0, 0.0], [0.0, 4.0]];
    // Design with Gram G = XᵀX = [[1, 0.8], [0.8, 1]]. Use the symmetric
    // square root G^{1/2} so that XᵀX = G exactly:
    //   G = 1.8·v1v1ᵀ + 0.2·v2v2ᵀ, v1=[1,1]/√2, v2=[1,-1]/√2.
    let off = 0.5 * (1.8_f64.sqrt() - 0.2_f64.sqrt());
    let diag = 0.5 * (1.8_f64.sqrt() + 0.2_f64.sqrt());
    let x = array![[diag, off], [off, diag]];
    let design = DesignMatrix::from(x);
    let penalty = PenaltyMatrix::Dense(s.clone());

    let gammas = design_penalty_range_gammas(&design, &penalty)
        .expect("2x2 full-rank p×p pair must yield generalized eigenvalues");
    assert_eq!(gammas.len(), 2, "range(S) is full rank ⇒ two γ_j");

    // Reference: G = XᵀX, and tr(G (G+λS)⁻¹) computed via the closed-form
    // 2×2 inverse of M = G + λ S (det/adjugate), independent of the helper.
    let g = array![[1.0, 0.8], [0.8, 1.0]];
    let trace_g_minv = |lambda: f64| -> f64 {
        let m00 = g[(0, 0)] + lambda * s[(0, 0)];
        let m01 = g[(0, 1)] + lambda * s[(0, 1)];
        let m10 = g[(1, 0)] + lambda * s[(1, 0)];
        let m11 = g[(1, 1)] + lambda * s[(1, 1)];
        let det = m00 * m11 - m01 * m10;
        // M⁻¹ = (1/det) [[m11, -m01], [-m10, m00]];
        // tr(G M⁻¹) = (1/det) · [ G00·m11 - G01·m10 - G10·m01 + G11·m00 ].
        (g[(0, 0)] * m11 - g[(0, 1)] * m10 - g[(1, 0)] * m01 + g[(1, 1)] * m00) / det
    };

    for &lambda in &[1.0_f64, 0.3] {
        let rho = lambda.ln();
        let edf = unit_weight_term_edf(&gammas, rho).expect("finite canonical log strength");
        let trace = trace_g_minv(lambda);
        assert!(
            (edf - trace).abs() < 1e-9,
            "structural edf {edf} must equal tr(G(G+λS)⁻¹) {trace} at λ={lambda}",
        );
    }

    // Sanity: the buggy Rayleigh quotients [1, 0.25] would give 0.7 at λ=1,
    // which the trace identity (≈0.6111) rejects — guard against regression
    // to the diagonal-only computation.
    let edf_at_one =
        unit_weight_term_edf(&gammas, 0.0_f64).expect("zero is a canonical log strength");
    assert!(
        (edf_at_one - 0.611111_f64).abs() < 1e-5,
        "edf at λ=1 must be ≈0.6111 (true), not 0.7000 (Rayleigh-quotient bug): got {edf_at_one}",
    );
}

#[test]
pub(crate) fn per_penalty_edf_uses_realized_penalty_rank_2288() {
    // Two blocks × two penalties, with distinct ranks, strengths, diagonal
    // weights, and Hessian scales. Every flattened output is intentionally
    // different: a positional permutation, a reset of the global penalty
    // cursor at a block boundary, or use of containing-block width as rank can
    // no longer pass accidentally.
    let specs = vec![
        ParameterBlockSpec {
            name: "first_two_penalty_block".to_string(),
            design: DesignMatrix::from(Array2::<f64>::zeros((2, 3))),
            offset: Array1::zeros(2),
            penalties: vec![
                PenaltyMatrix::Dense(array![[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],]),
                PenaltyMatrix::Dense(array![[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0],]),
            ],
            // Empty is deliberate: canonicalization clears pre-transform
            // nullities, so rank must come from the realized roots.
            nullspace_dims: vec![],
            initial_log_lambdas: array![1.0_f64.ln(), 0.5_f64.ln()],
            initial_beta: None,
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        },
        ParameterBlockSpec {
            name: "second_two_penalty_block".to_string(),
            design: DesignMatrix::from(Array2::<f64>::zeros((2, 3))),
            offset: Array1::zeros(2),
            penalties: vec![
                PenaltyMatrix::Dense(array![[4.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],]),
                PenaltyMatrix::Dense(array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0],]),
            ],
            nullspace_dims: vec![],
            initial_log_lambdas: array![0.25_f64.ln(), 2.0_f64.ln()],
            initial_beta: None,
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        },
    ];
    let h = Array2::from_diag(&array![4.0, 5.0, 10.0, 8.0, 10.0, 20.0]);
    let lambdas = array![1.0, 0.5, 0.25, 2.0];

    let (edf_total, edf_by_penalty, block_edf, penalty_trace, rank_bound) =
        custom_family_blockwise_edf(&h, &specs, &lambdas.view()).expect("exact composed EDF");
    // #2901: every `H − λ_k S_k` is diagonal and nonnegative here, so each penalty
    // is certified and the oracle below reads clamped, in-range traces.
    assert!(
        rank_bound
            .iter()
            .all(gam_solve::estimate::EdfRankBound::is_certified),
        "{rank_bound:?}"
    );

    // Independent diagonal oracle:
    //   λ tr(H⁻¹S) = [1/4, (1/2)(2/5+3/10), (1/4)(4/8), 2(1/10+2/20)].
    let expected_trace = [0.25, 0.35, 0.125, 0.4];
    let expected_edf = [0.75, 1.65, 0.875, 1.6];
    assert_eq!(penalty_trace.len(), expected_trace.len());
    assert_eq!(edf_by_penalty.len(), expected_edf.len());
    for (&actual, &expected) in penalty_trace.iter().zip(expected_trace.iter()) {
        assert_relative_eq!(actual, expected, epsilon = 1e-12);
    }
    for (&actual, &expected) in edf_by_penalty.iter().zip(expected_edf.iter()) {
        assert_relative_eq!(actual, expected, epsilon = 1e-12);
    }
    assert_relative_eq!(block_edf[0], 2.4, epsilon = 1e-12);
    assert_relative_eq!(block_edf[1], 2.475, epsilon = 1e-12);
    assert_relative_eq!(edf_total, 4.875, epsilon = 1e-12);
}

/// Structural edf with a penalty NULLSPACE coupled to the range through the
/// design Gram: the γ_j must come from the Schur complement
/// `A_rr − A_r0 A₀₀⁺ A₀r` on the penalty quotient, not from `A_rr` alone.
///
/// `S = diag(0, 1, 1)` and `G = [[1, 1, 0], [1, 1+ε, 0], [0, 0, 1]]`: the
/// unpenalized null coordinate absorbs the shared curvature between
/// coordinates 0 and 1 at every λ, so the quotient eigenvalues are (ε, 1) —
/// keeping `A_rr` alone would claim (1+ε, 1) and overstate the λ-resistant
/// df. Verified against the exact trace identity
/// `tr{G (G+λS)⁻¹} = rank(A₀₀) + Σ_j γ_j/(γ_j+λ)` with `rank(A₀₀) = 1`.
#[test]
pub(crate) fn structural_edf_quotients_nullspace_range_coupling() {
    let eps = 0.01_f64;
    // XᵀX = [[1,1,0],[1,1+ε,0],[0,0,1]] via the Cholesky factor
    // L = [[1,0,0],[1,√ε,0],[0,0,1]], X = Lᵀ.
    let x = array![[1.0, 1.0, 0.0], [0.0, eps.sqrt(), 0.0], [0.0, 0.0, 1.0]];
    let design = DesignMatrix::from(x);
    let s = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let penalty = PenaltyMatrix::Dense(s.clone());

    let mut gammas = design_penalty_range_gammas(&design, &penalty)
        .expect("rank-2 penalty range must yield generalized eigenvalues");
    gammas.sort_by(|a, b| a.partial_cmp(b).expect("finite γ"));
    assert_eq!(gammas.len(), 2, "range(S) has rank 2");
    assert!(
        (gammas[0] - eps).abs() < 1e-9,
        "coupled range direction must carry quotient curvature ε={eps}, got {}",
        gammas[0]
    );
    assert!(
        (gammas[1] - 1.0).abs() < 1e-9,
        "uncoupled range direction keeps curvature 1, got {}",
        gammas[1]
    );

    // Exact trace identity: tr(G (G+λS)⁻¹) = 1 + Σ_j γ_j/(γ_j+λ), the leading
    // 1 being the null-block rank (fitted unpenalized at every λ). Reference
    // computed with a dense solve independent of the helper.
    let g = array![[1.0, 1.0, 0.0], [1.0, 1.0 + eps, 0.0], [0.0, 0.0, 1.0]];
    for &lambda in &[0.25_f64, 1.0, 7.5] {
        let m = &g + &(&s * lambda);
        let m_inv = {
            use gam_linalg::faer_ndarray::FaerCholesky;
            let chol = m.cholesky(faer::Side::Lower).expect("G+λS is SPD here");
            let mut ident = Array2::<f64>::eye(3);
            chol.solve_mat_in_place(&mut ident);
            ident
        };
        let trace: f64 = g.dot(&m_inv).diag().iter().sum();
        let edf = 1.0
            + unit_weight_term_edf(&gammas, lambda.ln())
                .expect("test lambdas have canonical log strengths");
        assert!(
            (edf - trace).abs() < 1e-9,
            "quotient edf {edf} must equal tr(G(G+λS)⁻¹) {trace} at λ={lambda}",
        );
    }
}

/// Structural (unit-weight) effective degrees of freedom of one penalized term
/// at physical strength `λ`, from its design-relative penalty spectrum — the
/// closed form the resolvability domain's edges are checked against.
fn unit_weight_term_edf_at_physical_strength(gammas: &[f64], lambda: f64) -> f64 {
    gammas
        .iter()
        .map(|&gamma| {
            if gamma.is_finite() && gamma > 0.0 {
                1.0 / (1.0 + lambda / gamma)
            } else {
                0.0
            }
        })
        .sum()
}

fn unit_weight_term_edf(gammas: &[f64], rho: f64) -> Result<f64, CustomFamilyError> {
    let lambda = gam_problem::checked_exp_log_strength(rho).map_err(|error| {
        CustomFamilyError::InvalidInput {
            context: "unit-weight structural EDF",
            reason: error.to_string(),
        }
    })?;
    Ok(unit_weight_term_edf_at_physical_strength(gammas, lambda))
}

#[test]
fn unit_weight_structural_edf_rejects_noncanonical_log_strengths() {
    let gammas = [0.25, 1.0, 4.0];
    for rho in [
        gam_problem::LOG_STRENGTH_MIN - 1.0,
        gam_problem::LOG_STRENGTH_MAX + 1.0,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NAN,
    ] {
        assert!(unit_weight_term_edf(&gammas, rho).is_err());
    }
}

/// #2370: the effective-df ceiling must never emit a per-coordinate upper bound
/// below the ρ-box's real lower wall (`options.rho_lower_bound`). Before the
/// fix the bisection/guard were anchored on `-EFFECTIVE_DF_CEILING = -12`, but
/// the optimizer's lower wall is the independent default `-10`; a term whose
/// edf=1 crossing ρ* fell in `(-12, -10)` got an upper bound at ρ* < -10,
/// inverting the box and panicking in `project_to_bounds`' `f64::clamp(min, max)`
/// with `min > max` across the FFI (the binomial fit with a flexible link).
///
/// This constructs exactly that term: two range directions with generalized
/// eigenvalues γ = 2e-5, so edf(ρ) = 2·γ/(γ+e^ρ) crosses 1 at
/// ρ* = ln(γ) ≈ -10.82 ∈ (-12, -10). Anchoring on `-12` (the old proxy) still
/// tightens below the real wall; anchoring on the true `-10` wall recognizes
/// the floor is unenforceable there (edf(-10) ≈ 0.61 < 1) and keeps the uniform
/// ceiling, so the emitted upper stays ≥ the lower bound.
#[test]
fn the_domain_edges_are_where_the_term_is_unpenalized_or_switched_off_2812() {
    // Two penalized directions with equal design-relative curvature γ, so the
    // resolvability interval is `[ln(ε γ), ln(γ / ε)]` exactly and the edf at
    // its edges is readable in closed form.
    let gamma = 2.0e-5_f64;
    let x = Array2::from_diag(&array![gamma.sqrt(), gamma.sqrt()]);
    let design = DesignMatrix::from(x);
    let s = array![[1.0, 0.0], [0.0, 1.0]];
    let penalty = PenaltyMatrix::Dense(s);
    let gammas = design_penalty_range_gammas(&design, &penalty)
        .expect("full-rank 2×2 pair yields two generalized eigenvalues");
    assert_eq!(gammas.len(), 2);
    for &g in &gammas {
        assert!((g - gamma).abs() < 1e-12, "γ must be {gamma}, got {g}");
    }
    let spec = ParameterBlockSpec {
        name: "single_penalty_flex_wiggle".to_string(),
        design,
        offset: Array1::zeros(2),
        penalties: vec![penalty],
        nullspace_dims: vec![],
        initial_log_lambdas: array![0.0],
        initial_beta: None,
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let specs = vec![spec];
    let layout = crate::penalty_labels::PenaltyLabelLayout {
        penalty_counts: vec![1],
        physical_to_outer: vec![Some(0)],
        fixed_log_lambdas: vec![None],
        initial_rho: array![0.0],
        joint_specs: std::sync::Arc::new(vec![]),
        joint_roots: std::sync::Arc::new(vec![]),
        joint_to_outer: vec![],
    };
    let (lower, upper) =
        resolvability_rho_domain(&specs, &layout, 1, None).expect("domain construction succeeds");
    let expected_lower = 0.5 * f64::EPSILON.ln() + gamma.ln();
    let expected_upper = gamma.ln() - 0.5 * f64::EPSILON.ln();
    assert!(
        (lower[0] - expected_lower).abs() < 1e-9 && (upper[0] - expected_upper).abs() < 1e-9,
        "domain [{}, {}] must be [ln(√ε γ), ln(γ/√ε)] = [{expected_lower}, {expected_upper}]",
        lower[0],
        upper[0]
    );
    // At the upper edge every direction is switched off to the gradient's
    // resolution; at the lower edge every direction is unpenalized to it.
    let edf_at_upper = unit_weight_term_edf(&gammas, upper[0]).expect("canonical ρ");
    let edf_at_lower = unit_weight_term_edf(&gammas, lower[0]).expect("canonical ρ");
    // Two directions, each `√ε/(1+√ε)` up to the rounding of
    // `exp(ln γ − ln √ε)`: the count's contribution equals the round-off a
    // gradient through the penalized inverse carries there.
    let sqrt_eps = f64::EPSILON.sqrt();
    assert!(
        edf_at_upper <= gammas.len() as f64 * 2.0 * sqrt_eps,
        "edf at the domain ceiling must be at the gradient's resolution of its own count: \
         {edf_at_upper:.3e}"
    );
    assert!(
        edf_at_lower >= 2.0 / (1.0 + sqrt_eps) - 4.0 * f64::EPSILON,
        "edf at the domain floor must be the full two directions: {edf_at_lower:.16}"
    );
    // A family-declared floor raises only the lower edge.
    let (floored_lower, floored_upper) = resolvability_rho_domain(&specs, &layout, 1, Some(-10.0))
        .expect("domain construction succeeds");
    assert!(
        (floored_lower[0] - (-10.0)).abs() < 1e-12 && floored_upper[0] == upper[0],
        "a family floor of -10 must give [-10, {}], got [{}, {}]",
        upper[0],
        floored_lower[0],
        floored_upper[0]
    );
    // A floor above the ceiling is an empty domain, and is refused as one.
    assert!(
        resolvability_rho_domain(&specs, &layout, 1, Some(upper[0] + 1.0)).is_err(),
        "a family floor above the resolvability ceiling must be refused"
    );
}

/// gam#1854: the multinomial Firth/Jeffreys separation fallback assembles the outer
/// joint Hessian `H_unpen + S_λ + scale·H_Φ` and realizes its `0.5·log|H|` Laplace
/// term through `BlockCoupledOperator::from_joint_hessian_with_mode` →
/// `DenseSpectralOperator::from_symmetric_with_mode` → `eigh(Side::Lower)`. That
/// eigensolver reads ONLY the lower triangle and ASSUMES the input is symmetric.
///
/// On the near-separation Firth path the divided-difference `H_Φ` (plus its
/// second-order completion) carries an `O(1e10)` curvature scale, so reduction-order
/// floating-point noise desyncs the assembled matrix's mirror entries by an amount
/// that is *large in absolute terms*. Reading the raw lower triangle then yields a
/// materially different spectrum — and logdet — than the symmetrized matrix, which
/// is why `joint_outer_evaluate` symmetrizes the assembled joint Hessian in place
/// before constructing the `BlockCoupledOperator`.
///
/// This test pins both halves at the operator boundary: on the symmetrized input the
/// `BlockCoupledOperator` route IS the dense spectral operator (bit-identical logdet),
/// while the raw asymmetric matrix shifts the logdet by the closed-form `ln 4` of the
/// fixture below.
#[test]
fn multinomial_firth_joint_hessian_logdet_needs_symmetrization_1854() {
    let mode = PseudoLogdetMode::Smooth;

    // A 3×3 SPD joint-Hessian stand-in with an `O(1e10)` curvature scale (the
    // near-separation Firth regime) and a large lower-/upper-triangle desync on one
    // off-diagonal pair, standing in for reduction-order f.p. noise on a huge entry.
    let mut raw = Array2::<f64>::zeros((3, 3));
    raw[[0, 0]] = 1.0e10;
    raw[[1, 1]] = 5.0;
    raw[[2, 2]] = 2.0;
    raw[[0, 1]] = 0.0; // upper mirror entry
    raw[[1, 0]] = 2.0e5; // lower mirror entry — desynced from the upper one

    let mut symmetric = raw.clone();
    symmetrize_dense_in_place(&mut symmetric);
    let reference = DenseSpectralOperator::from_symmetric_with_mode(&symmetric, mode)
        .expect("reference eigendecomposition of the symmetrized joint Hessian");
    let reference_logdet = reference.logdet();
    assert!(
        reference_logdet.is_finite(),
        "reference logdet must be finite: {reference_logdet}"
    );

    // Assembly route: `BlockCoupledOperator` on the SAME symmetrized matrix.
    let assembled = BlockCoupledOperator::from_joint_hessian_with_mode(&symmetric, mode)
        .expect("assembled BlockCoupledOperator on the symmetrized joint Hessian");
    assert_eq!(
        assembled.logdet().to_bits(),
        reference_logdet.to_bits(),
        "on a symmetric input the assembly route must realize the dense spectral \
         operator's logdet exactly: assembled={:.9e} reference={reference_logdet:.9e}",
        assembled.logdet()
    );

    // Load-bearing check: the symmetrized off-diagonal pair is 1e5, so the leading
    // 2×2 determinant is `5e10 − 1e10`; the lower triangle alone reads 2e5 and gives
    // `5e10 − 4e10`. Skipping the symmetrization therefore moves the logdet by
    // `ln 4`, an O(1) shift that factorization roundoff cannot produce.
    let unsymmetrized = BlockCoupledOperator::from_joint_hessian_with_mode(&raw, mode)
        .expect("BlockCoupledOperator on the raw asymmetric joint Hessian");
    let unsymmetrized_logdet = unsymmetrized.logdet();
    let shift = reference_logdet - unsymmetrized_logdet;
    assert!(
        shift > 0.5 * 4.0_f64.ln(),
        "raw asymmetric assembly must shift the logdet by ln 4 (symmetrization is \
         load-bearing): raw={unsymmetrized_logdet:.9e} reference={reference_logdet:.9e} \
         shift={shift:.3e}"
    );
}

/// gam#3019: a refusal is `active_set_incomplete` only when the active set it
/// reads pins a row. The joint path scatters an empty row list into every
/// constrained block, so "the block has constraints" is not "rows were pinned".
/// The survival link-deviation fixture exited early 23 times under that label, each
/// with `active_set_rows_total=0` (s4b job 1332832 arm A). In each of those solves the
/// rejected trials repeated one objective increase at every trust radius: the
/// objective jumps along the step, and no constraint row owns the residual.
///
/// Both arms share a well-conditioned `H = I` and the #3019 seed-0 residual,
/// 3.772 on the unconstrained block, far above tolerance. Only the active set
/// differs. With the row `β₀ ≥ 0` slack and nothing pinned, the refusal is a
/// phantom multiplier whose guidance names the jump. With the row binding and
/// pinned, it is an incomplete active set (the positive control).
#[test]
fn kkt_refusal_names_an_incomplete_active_set_only_when_it_holds_a_row_3019() {
    use gam_problem::test_support::spec_from_dense;
    let specs = vec![
        spec_from_dense("constrained", Array2::<f64>::zeros((1, 1))),
        spec_from_dense("free", Array2::<f64>::zeros((1, 1))),
    ];
    let s_lambdas = vec![Array2::<f64>::zeros((1, 1)), Array2::<f64>::zeros((1, 1))];
    let ranges = vec![(0usize, 1usize), (1, 2)];
    let block_constraints = vec![
        Some(ConstraintSet::Dense(LinearInequalityConstraints {
            a: array![[1.0]],
            b: array![0.0],
        })),
        None,
    ];
    let source = JointHessianSource::Dense(Array2::<f64>::eye(2));
    let joint_grad = array![0.0, 3.772];
    let residual_tol = 5.932e-11;
    let refuse = |constrained_beta: f64, active: Vec<Option<Vec<usize>>>| {
        let states = vec![
            ParameterBlockState {
                beta: array![constrained_beta],
                eta: Array1::zeros(1),
            },
            ParameterBlockState {
                beta: array![0.0],
                eta: Array1::zeros(1),
            },
        ];
        compute_kkt_refusal_report(
            25,
            &states,
            &specs,
            &s_lambdas,
            &ranges,
            Some(&joint_grad),
            &active,
            &block_constraints,
            Some(&source),
            2,
            1.034e-11,
            7.596e-2,
            2.245e-10,
            residual_tol,
            1.486e-8,
            2.082e-11,
            2.069e-11,
            3.772,
            None,
        )
    };

    let unpinned = refuse(0.5, vec![Some(Vec::new()), None]);
    assert_eq!(unpinned.hpen_nullity_at_rank_tol, 0, "H = I has no null space");
    assert_eq!(unpinned.active_set_rows_total, 0);
    assert_eq!(
        unpinned.diagnosis,
        KktRefusalDiagnosis::PhantomMultiplierWithWellConditionedH,
        "an active set that pins no row cannot be missing one from a projection that captured \
         nothing; got {:?}",
        unpinned.diagnosis,
    );
    assert_eq!(unpinned.carrying_block_name().as_deref(), Some("free"));
    let bubbled = unpinned.format_bubbled_error();
    assert!(
        bubbled.contains("active_set_rows_total=0")
            && bubbled.contains("jump or kink")
            && bubbled.contains("a discontinuity, not a multiplier"),
        "a zero-row refusal must point at the objective along the step: {bubbled}",
    );

    let pinned = refuse(0.0, vec![Some(vec![0]), None]);
    assert_eq!(pinned.active_set_rows_total, 1);
    assert_eq!(
        pinned.diagnosis,
        KktRefusalDiagnosis::ActiveSetIncomplete,
        "a pinned row with the projected residual above tolerance is an incomplete active set; \
         got {:?}",
        pinned.diagnosis,
    );
}
