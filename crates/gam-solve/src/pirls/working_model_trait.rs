//! The [`WorkingModel`] trait and what a model answers at a trial point.

use super::*;

pub trait WorkingModel {
    /// The state at `beta`, its Hessian with the curvature asked for where the model has both.
    fn update(
        &mut self,
        beta: &Coefficients,
        curvature: HessianCurvatureKind,
    ) -> Result<WorkingState, EstimationError>;

    /// Evaluate a trial point. A model that can stop once the objective is known
    /// returns `CandidateEvaluation::Rows`; the step search then either drops the
    /// trial or hands it to [`Self::complete_candidate`].
    fn evaluate_candidate(
        &mut self,
        beta: &Coefficients,
        curvature: HessianCurvatureKind,
    ) -> Result<CandidateEvaluation, EstimationError> {
        self.update(beta, curvature).map(CandidateEvaluation::Full)
    }

    /// Assemble the state of the trial point `evaluate_candidate` was last called
    /// at, from the row quantities that call left in the model.
    fn complete_candidate(
        &mut self,
        beta: &Coefficients,
        curvature: HessianCurvatureKind,
    ) -> Result<WorkingState, EstimationError> {
        self.update(beta, curvature)
    }

    fn supports_observed_information_curvature(&self) -> bool {
        false
    }

    /// The damped Newton direction `(H + λD² − HΦ)·d = −g` from a square root of the model's
    /// Hessian, whose condition is not squared. `false` where the model has none for this state:
    /// the loop then solves the assembled system.
    fn solve_direction_from_root(
        &mut self,
        _: &Coefficients,
        _: &WorkingState,
        _: f64,
        _: &Array1<f64>,
        _: &mut Array1<f64>,
    ) -> Result<bool, EstimationError> {
        Ok(false)
    }

    /// Return an exact squared Newton decrement for the supplied coefficient
    /// state when the model owns a numerically stronger representation than
    /// the assembled coefficient-space gradient/Hessian.
    ///
    /// The certificate must describe `beta` and `state` themselves.  A
    /// decrement computed while solving a previous LM step cannot be reused
    /// after that step has changed the coefficients.
    fn exact_unconstrained_decrement_sq(
        &mut self,
        _: &Coefficients,
        _: &WorkingState,
    ) -> Result<Option<f64>, EstimationError> {
        Ok(None)
    }

    /// The curvature that `WorkingState::hessian` holds and the objective doesn't have, or `None`
    /// where the two agree.
    ///
    /// Firth keeps the Jeffreys term's `HΦ` beside `XᵀWX + S`, because the outer Laplace layer
    /// reads the two separately. The matrix is SUBTRACTED: the inner solve minimizes
    /// `−ℓ − Φ + ½βᵀSβ`, whose curvature is `XᵀWX + S − HΦ`. The direction and the predicted
    /// reduction both read it from here, or a step would not be Newton's for the objective that
    /// judges it (#2273).
    fn objective_hessian_matrix_correction(&self) -> Option<&Array2<f64>> {
        None
    }

    /// Dispersion factor `k` the inner working weight carries but the reported
    /// deviance (`state.deviance` / `CandidateRows::deviance`) does not, so the
    /// LM gain-ratio / stall-detection objective must be
    /// `½(k·deviance + penalty)`
    /// to stay consistent with the `k`-scaled gradient and Hessian the step is
    /// built from. `1.0` for families whose weight carries no such factor (the
    /// solver objective is already self-consistent there). See
    /// `curvature::penalized_objective_deviance_scale` and issue #2128.
    fn penalized_deviance_scale(&self) -> Result<f64, EstimationError> {
        Ok(1.0)
    }
}

/// The objective of a trial point whose gradient and Hessian are not assembled.
#[derive(Debug, Clone, Copy, Default)]
pub struct CandidateRows {
    pub deviance: f64,
    pub log_likelihood: f64,
    pub penalty_term: f64,
    pub arithmetic_finite: bool,
}

/// Outcome of [`WorkingModel::evaluate_candidate`].
pub enum CandidateEvaluation {
    Rows(CandidateRows),
    Full(WorkingState),
}

impl CandidateEvaluation {
    /// The trial's [`WorkingState::penalized_objective_at_scale`]. Rows alone come only from a
    /// model without a Jeffreys term.
    #[inline]
    pub(crate) fn penalized_objective_at_scale(&self, deviance_scale: f64) -> f64 {
        match self {
            Self::Rows(rows) => 0.5 * (deviance_scale * rows.deviance + rows.penalty_term),
            Self::Full(state) => state.penalized_objective_at_scale(deviance_scale),
        }
    }

    #[inline]
    pub(crate) fn arithmetic_finite(&self) -> bool {
        match self {
            Self::Rows(rows) => rows.arithmetic_finite,
            Self::Full(state) => state.gradient.iter().all(|g| g.is_finite()),
        }
    }
}
