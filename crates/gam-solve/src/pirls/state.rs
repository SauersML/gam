use crate::active_set::ConstraintKktDiagnostics;
use crate::estimate::EstimationError;
use crate::estimate::reml::penalized_root::PenalizedRoot;
use gam_linalg::matrix::{DesignMatrix, ReparamOperator, SignedWeightsView, SymmetricMatrix};
use gam_problem::LinearInequalityConstraints;
use gam_problem::{Coefficients, GlmLikelihoodSpec, InverseLink, LinearPredictor};
use gam_terms::construction::ReparamResult;
use ndarray::{ArcArray1, Array1, Array2, ArrayView1};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use super::{compute_observed_hessian_curvature_arrays, computeworkingweight_derivatives_from_eta};

/// Whether the solve operates in sparse-native or dense-transformed coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PirlsLinearSolvePath {
    DenseTransformed,
    SparseNative,
}

/// The basis of a P-IRLS result: the reparameterization's `Qs`, or the design's own (`Qs = I`), in
/// which a sparse solve and a Gaussian fit without constraints stay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PirlsCoordinateFrame {
    TransformedQs,
    Original,
}

/// Firth bias-reduction diagnostics at convergence.
#[derive(Debug, Clone, Default)]
pub enum FirthDiagnostics {
    #[default]
    Inactive,
    Active {
        jeffreys_logdet: f64,
        /// `∂Φ/∂η`, row by row.
        eta_score: Array1<f64>,
    },
}

impl FirthDiagnostics {
    #[inline]
    pub fn jeffreys_logdet(&self) -> Option<f64> {
        match self {
            Self::Inactive => None,
            Self::Active {
                jeffreys_logdet, ..
            } => Some(*jeffreys_logdet),
        }
    }
}

/// Which information the penalized Hessian carries.
///
/// For a canonical link (logit, log-Poisson) observed and Fisher weights are one. For any other the
/// outer `log|H|` and its traces are exact only with the observed `W_obs = W_Fisher − (y − mu)·B`;
/// Fisher weights give a PQL-like surrogate. The kind belongs to the model and never to the solve's
/// history (#3962): a model that has observed information iterates on it, and an indefinite Hessian
/// away from the mode is met by the modified factorization and the damping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HessianCurvatureKind {
    /// Expected (Fisher) information: W_Fisher = h'^2 / (phi * V(mu)).
    /// The iteration matrix of a model without observed-information support.
    Fisher,
    /// Observed information: W_obs = W_Fisher - (y - mu) * B.
    /// Required for the outer REML log|H| and trace terms (exact Laplace).
    Observed,
}

/// The exported Laplace curvature kind used for the outer REML criterion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExportedLaplaceCurvature {
    ObservedExact,
    ExpectedInformationSurrogate,
    InvalidObservedCurvature {
        min_eigenvalue: f64,
        pd_tolerance: f64,
        gradient_norm: f64,
    },
}

/// Working state at a PIRLS iterate: gradient, Hessian, deviance, etc.
#[derive(Debug, Clone)]
pub struct WorkingState {
    pub eta: LinearPredictor,
    pub gradient: Array1<f64>,
    pub hessian: gam_linalg::matrix::SymmetricMatrix,
    /// Inner data log-kernel. A profiled Gaussian stores exactly `-D/2` for
    /// conventional deviance `D`; likelihoods with a resolved physical scale
    /// store the strict eta-space log-likelihood omitting response constants.
    pub log_likelihood: f64,
    pub deviance: f64,
    /// The sum of the absolute values of the deviance's terms per row, which its rounding scales
    /// with. It is `|deviance|` where the terms share a sign, and larger where they cancel, as a
    /// survival fit's cumulative hazard does against its events (#2627).
    pub deviance_magnitude: f64,
    pub penalty_term: f64,
    pub firth: FirthDiagnostics,
    pub hessian_curvature: HessianCurvatureKind,
    // [`penalized_gradient_natural_scale`]: ||X'W eta||_2 + ||X'W z||_2 + ||S*beta||_2. The
    // convergence test divides by it, because these terms grow with `n` and an absolute bound on
    // ||g||_2 would refuse fits that are long stationary.
    pub gradient_natural_scale: f64,
}

impl WorkingState {
    /// Value minimized by PIRLS for this fully evaluated state.
    #[inline]
    pub fn penalized_objective(&self) -> f64 {
        0.5 * (self.deviance + self.penalty_term)
    }

    #[inline]
    pub fn jeffreys_logdet(&self) -> Option<f64> {
        self.firth.jeffreys_logdet()
    }

    /// Scale-invariant relative gradient residual `‖g‖ / (‖XᵀWη‖ + ‖XᵀWz‖ + ‖S·β‖)`.
    ///
    /// `g_norm` is the projected stationarity residual in the current P-IRLS basis; the denominator
    /// is the natural magnitude of the penalized gradient. The ratio carries no units: it is
    /// unchanged when the objective is rescaled and when the coefficients are. An additive constant
    /// in the denominator would give it the gradient's units, and a response recorded in small
    /// units would then certify any iterate.
    ///
    /// A zero residual is exactly stationary whatever its scale. A nonzero residual on a zero
    /// natural scale is not resolved by this ratio (it is infinite) and is left to the exact Newton
    /// decrement.
    #[inline]
    pub fn relative_gradient_norm(&self, g_norm: f64) -> f64 {
        relative_gradient_residual(g_norm, self.gradient_natural_scale)
    }

    /// Whether [`Self::relative_gradient_norm`] is below `tol`, which means the same at every
    /// sample size and in every unit of the response. An ill-conditioned state whose gradient stays
    /// large while `H⁻¹g` is below the objective's rounding is certified by the exact Newton
    /// decrement instead.
    #[inline]
    pub fn certifies_kkt(&self, g_norm: f64, tol: f64) -> bool {
        self.relative_gradient_norm(g_norm) < tol
    }

    /// Near-stationary band, 10 times the strict KKT tolerance, on the same dimensionless residual.
    /// A plateau inside it is classified as `StalledAtValidMinimum` and not as a hard
    /// non-convergence. It has no floor, so a caller who asks for `tol = 1e-12` gets a band of
    /// 1e-11.
    #[inline]
    pub(crate) fn near_stationary_kkt(&self, g_norm: f64, tol: f64) -> bool {
        self.relative_gradient_norm(g_norm) <= tol * 10.0
    }
}

/// `‖g‖ / natural_scale`, the dimensionless stationarity residual of
/// [`WorkingState::relative_gradient_norm`], with an exactly zero residual
/// reading zero on any natural scale (including zero).
#[inline]
pub fn relative_gradient_residual(g_norm: f64, natural_scale: f64) -> f64 {
    if g_norm == 0.0 {
        0.0
    } else {
        g_norm / natural_scale
    }
}

/// The size of the terms that make up the penalized gradient `g = XᵀW(η − z) + S_λβ`:
/// `‖XᵀWη‖ + ‖XᵀWz‖ + ‖S_λβ‖`.
///
/// At the optimum `g` cancels, so the scale is built from what cancels and not from any part of the
/// result. The score `XᵀW(η − z)` cancels too: for an unpenalized coefficient it is rounding, and a
/// scale `‖score‖ + ‖S_λβ‖` made the ratio 1 on a converged fit (#3339). `XᵀWη` and `XᵀWz` stay at
/// the size of the data, and follow a rescaling of the objective or the coefficients as the
/// gradient does.
///
/// All three are in the gradient's basis. `s_beta` is the penalty's gradient `S_λβ − shift`, as it
/// was added to the score.
#[inline]
pub fn penalized_gradient_natural_scale(
    xt_w_eta: &Array1<f64>,
    xt_w_z: &Array1<f64>,
    s_beta: &Array1<f64>,
) -> f64 {
    array1_l2_norm(xt_w_eta) + array1_l2_norm(xt_w_z) + array1_l2_norm(s_beta)
}

/// Euclidean norm of a vector.
#[inline]
pub fn array1_l2_norm(v: &Array1<f64>) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Per-iteration PIRLS diagnostic info reported to the callback.
#[derive(Clone, Debug)]
pub struct WorkingModelIterationInfo {
    pub iteration: usize,
    pub deviance: f64,
    pub gradient_norm: f64,
    pub step_size: f64,
    pub step_halving: usize,
}

/// Result of the inner `runworking_model_pirls` loop.
#[derive(Clone)]
pub struct WorkingModelPirlsResult {
    pub beta: Coefficients,
    pub state: WorkingState,
    pub status: PirlsStatus,
    pub iterations: usize,
    pub lastgradient_norm: f64,
    pub last_deviance_change: f64,
    pub last_step_size: f64,
    pub last_step_halving: usize,
    pub max_abs_eta: f64,
    pub constraint_kkt: Option<ConstraintKktDiagnostics>,
    /// The tolerance this solve's certificate was decided against. A refusal quotes it: only with
    /// it can a reader tell a fit that stalled from one that was asked for more than the arithmetic
    /// gives (#2705). `None` for a closed form without iterations, which has nothing to certify.
    pub final_kkt_tolerance: Option<f64>,
    /// Actual over predicted decrease at the last accepted step, near one where the quadratic model
    /// is good. `None` when no step was accepted.
    pub final_accept_rho: Option<f64>,
    /// The smallest penalized objective of all iterates, which says something even where the solver
    /// ran out of iterations. `f64::INFINITY` when none was computed.
    pub min_penalized_deviance: f64,
    pub exported_laplace_curvature: ExportedLaplaceCurvature,
}

/// The status of the P-IRLS convergence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PirlsStatus {
    /// Converged successfully within tolerance.
    Converged,
    /// Reached the iteration limit at a near-stationary checkpoint whose local
    /// gradient/Hessian diagnostics look minimum-like. This remains a
    /// non-converged checkpoint; only `Converged` may mint a fit.
    StalledAtValidMinimum,
    /// Reached maximum iterations without converging.
    MaxIterationsReached,
    /// No damping gave an acceptable step before the gradient came near its band.
    /// `MaxIterationsReached` is a fit that kept making progress. This is one that found no
    /// direction, which points at the curvature or a saturated likelihood.
    LmStepSearchExhausted,
    /// Fitting process became unstable, likely due to perfect separation.
    Unstable,
}

impl PirlsStatus {
    /// Whether the inner loop concluded without producing a usable mode.
    /// Both the iteration-cap and LM-exhausted exits should be treated the
    /// same by callers that just want to know "did we get a valid solution?".
    #[inline]
    pub(crate) const fn is_failed_max_iterations(self) -> bool {
        matches!(
            self,
            PirlsStatus::MaxIterationsReached | PirlsStatus::LmStepSearchExhausted
        )
    }

    /// Short human-readable label for reports and diagnostics. Stable text
    /// (not the `Debug` rendering) so report output does not silently change if
    /// the variant identifiers are ever renamed.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            PirlsStatus::Converged => "Converged",
            PirlsStatus::StalledAtValidMinimum => "Stalled at valid minimum",
            PirlsStatus::MaxIterationsReached => "Max iterations reached",
            PirlsStatus::LmStepSearchExhausted => "LM step search exhausted",
            PirlsStatus::Unstable => "Unstable (possible separation)",
        }
    }

    /// Whether this status represents a clean convergence to the mode. Only
    /// `Converged` qualifies; every other state carries a caveat a reader
    /// should see flagged.
    #[inline]
    pub const fn is_converged(self) -> bool {
        matches!(self, PirlsStatus::Converged)
    }
}

/// The inner fit at one ρ: the posterior mode, not the posterior mean.
///
/// `beta_transformed` and the Hessians are in the stable basis chosen for these smoothing
/// parameters. The original coefficients are `reparam_result.qs.dot(&beta_transformed)`.
///
/// The deviance is the family's own: the weighted residual sum of squares for a Gaussian fit, the
/// binomial or Poisson deviance, and for a Gamma fit the unit deviance times the fitted shape.
/// `finalweights` belong to the Hessian, `solveweights` are the Fisher weights of the score
/// `X'W(z-eta) - S beta`.
#[derive(Clone)]
pub struct PirlsResult {
    pub likelihood: GlmLikelihoodSpec,
    // Coefficients and Hessian are now in the STABLE, TRANSFORMED basis
    pub beta_transformed: Coefficients,
    pub penalized_hessian_transformed: SymmetricMatrix,
    // Single stabilized Hessian for consistent cost/gradient computation
    pub stabilizedhessian_transformed: SymmetricMatrix,

    // The unpenalized deviance, calculated from mu and y
    pub deviance: f64,

    // Effective degrees of freedom at the solution
    pub edf: f64,

    // The penalty term, calculated stably within P-IRLS.
    // This is beta_transformed' * S_transformed * beta_transformed; no
    // stabilization ridge is added (#2901 V22).
    pub stable_penalty_term: f64,

    /// Firth diagnostics in the converged PIRLS state.
    pub firth: FirthDiagnostics,

    // The weights of the Hessian that the outer criterion prices: the observed information at the
    // accepted β̂ wherever the model has it, which `exported_laplace_curvature` states together
    // with the inertia of that Hessian.
    //
    // The arrays over the rows are shared (`ArcArray1`), so evaluations of the value alone can pass
    // one set of them on (#1868).
    pub finalweights: ArcArray1<f64>,
    // Additional PIRLS state captured at the accepted step to support
    // cost/gradient consistency in the outer optimization
    pub final_offset: ArcArray1<f64>,
    pub final_eta: ArcArray1<f64>,
    pub finalmu: ArcArray1<f64>,
    /// Score-side Fisher weights used in `X'W(z-eta) - S beta`.
    pub solveweights: ArcArray1<f64>,
    pub solveworking_response: ArcArray1<f64>,
    pub solvemu: ArcArray1<f64>,
    pub solve_dmu_deta: ArcArray1<f64>,
    pub solve_d2mu_deta2: ArcArray1<f64>,
    pub solve_d3mu_deta3: ArcArray1<f64>,
    /// `c_i = dW_i/dη_i` of the Hessian's weights at the accepted β̂, for `dH/dρ`.
    pub solve_c_array: ArcArray1<f64>,
    /// Whether an entry of `solve_c_array` is not zero, so that no evaluation of the value scans
    /// the rows for it (#2435). A Gaussian identity fit knows that none is.
    pub solve_c_nontrivial: bool,
    /// `d_i = d²W_i/dη_i²` of the Hessian's weights at the accepted β̂, for `d²H/dρ²`.
    pub solve_d_array: ArcArray1<f64>,

    // Keep all other fields as they are
    pub status: PirlsStatus,
    pub iteration: usize,
    pub max_abs_eta: f64,
    pub lastgradient_norm: f64,
    /// [`WorkingState::gradient_natural_scale`] at the accepted state.
    pub gradient_natural_scale: f64,
    /// The gradient `r = ∇_β L_pen(β̂) = Sβ̂ − ∇ℓ(β̂)` at the accepted iterate, in the basis of
    /// `beta_transformed`; `lastgradient_norm` is its norm. Where the design moves with an outer
    /// coordinate the criterion is corrected by it, `Ṽ = V − ½·rᵀH⁻¹r`. See
    /// [`crate::model_types::ProjectedKktResidual`].
    pub penalized_gradient_transformed: Array1<f64>,
    pub last_deviance_change: f64,
    pub last_step_halving: usize,
    pub hessian_curvature: HessianCurvatureKind,
    pub exported_laplace_curvature: ExportedLaplaceCurvature,
    /// As in [`WorkingModelPirlsResult`].
    pub final_accept_rho: Option<f64>,
    /// Optional KKT diagnostics when inequality constraints were active.
    pub constraint_kkt: Option<ConstraintKktDiagnostics>,
    /// The KKT tolerance the inner convergence certificate was decided
    /// against, or `None` where no certificate was evaluated. Mirrors
    /// [`WorkingModelPirlsResult::final_kkt_tolerance`]; see there for why a
    /// refusal is unreadable without it (#2705 group B).
    pub final_kkt_tolerance: Option<f64>,
    /// Linear inequality system enforced in transformed PIRLS coordinates:
    /// `A * beta_transformed >= b`.
    pub linear_constraints_transformed: Option<LinearInequalityConstraints>,

    // Pass through the entire reparameterization result for use in the gradient
    pub reparam_result: ReparamResult,
    // Cached X·Qs for this PIRLS result (transformed design matrix)
    pub x_transformed: DesignMatrix,
    pub coordinate_frame: PirlsCoordinateFrame,
    /// Whether the result was compacted for the cache and has to be filled up again before it is
    /// used.
    pub cache_compacted: bool,
    /// The factorization a dense Gaussian fit without constraints was solved with, on which the
    /// outer criterion is priced.
    pub(crate) penalized_root: Option<Arc<PenalizedRoot>>,
}

impl PirlsResult {
    /// The Hessian that PIRLS and REML used, `X'W_HX + S_λ` with a ridge where one is active, as a
    /// dense matrix.
    pub fn dense_stabilizedhessian_transformed(
        &self,
        context: &str,
    ) -> Result<Array2<f64>, EstimationError> {
        self.stabilizedhessian_transformed
            .try_to_dense_exact(context)
            .map_err(EstimationError::InvalidInput)
    }

    /// How many directions of the coefficients the likelihood integrates over: those that the rows
    /// or a penalty see, where the fit was solved through their root. A column that repeats others
    /// adds none, so it takes no degree of freedom from the residuals.
    pub(crate) fn seen_dim(&self) -> usize {
        self.penalized_root.as_ref().map_or(self.beta_transformed.0.len(), |root| root.rank())
    }

    #[inline]
    pub fn jeffreys_logdet(&self) -> Option<f64> {
        self.firth.jeffreys_logdet()
    }

    /// The Hessian's weights in a type that says whether they may be negative, as observed weights
    /// `W_F - (y - μ)·B` can be for a link that isn't canonical. No product then reads them as
    /// non-negative.
    #[inline]
    pub(crate) fn final_weights_signed(&self) -> SignedWeightsView<'_> {
        SignedWeightsView::new(self.finalweights.view())
    }

    /// `∂ℓ/∂η` at the accepted step. The working response of a Firth solve also carries the
    /// Jeffreys score `∂Φ/∂η`, which is taken out here.
    pub fn likelihood_score(&self) -> Array1<f64> {
        let mut score = &self.solveweights * &(&self.solveworking_response - &self.final_eta);
        if let FirthDiagnostics::Active { eta_score, .. } = &self.firth {
            score -= eta_score;
        }
        score
    }

    /// [`WorkingState::relative_gradient_norm`] at the accepted state.
    #[inline]
    pub fn relative_gradient_norm(&self) -> f64 {
        relative_gradient_residual(self.lastgradient_norm, self.gradient_natural_scale)
    }

    /// Without what the design, the response and the final predictor give back
    /// ([`Self::rehydrate_after_reml_cache`]). The penalized gradient stays: it needs the
    /// transformed design, and the inner-KKT correction of the criterion reads it.
    pub(crate) fn compact_for_reml_cache(&self) -> Self {
        let no_rows = || ArcArray1::zeros(0);
        Self {
            finalweights: no_rows(),
            final_offset: no_rows(),
            finalmu: no_rows(),
            solve_dmu_deta: no_rows(),
            solve_d2mu_deta2: no_rows(),
            solve_d3mu_deta3: no_rows(),
            x_transformed: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                Array2::zeros((0, 0)),
            )),
            cache_compacted: true,
            ..self.clone()
        }
    }

    pub(crate) fn rehydrate_after_reml_cache(
        &self,
        x_original: &DesignMatrix,
        y: ArrayView1<'_, f64>,
        priorweights: ArrayView1<'_, f64>,
        offset: ArrayView1<'_, f64>,
        inverse_link: &InverseLink,
    ) -> Result<Self, EstimationError> {
        if !self.cache_compacted {
            return Ok(self.clone());
        }

        // The rows from the link at the final predictor, shared as before.
        let final_eta_owned = self.final_eta.to_owned();
        let (score_c_array, score_d_array, solve_dmu_deta, solve_d2mu_deta2, solve_d3mu_deta3) =
            computeworkingweight_derivatives_from_eta(
                &self.likelihood,
                inverse_link,
                y,
                &final_eta_owned,
                priorweights,
            )?;
        let (finalweights, solve_c_array, solve_d_array): (
            ArcArray1<f64>,
            ArcArray1<f64>,
            ArcArray1<f64>,
        ) = if self.hessian_curvature == HessianCurvatureKind::Observed {
            let (fw, sc, sd) = compute_observed_hessian_curvature_arrays(
                &self.likelihood,
                inverse_link,
                &final_eta_owned,
                y,
                priorweights,
            )?;
            (fw.into(), sc.into(), sd.into())
        } else {
            (
                self.solveweights.clone(),
                score_c_array.clone().into(),
                score_d_array.clone().into(),
            )
        };
        // `X·Qs` stays a lazy operator.
        let x_transformed = match self.coordinate_frame {
            PirlsCoordinateFrame::Original => x_original.clone(),
            PirlsCoordinateFrame::TransformedQs => {
                let qs = Arc::new(self.reparam_result.qs.clone());
                let product = ReparamOperator::new(x_original.clone(), qs);
                DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(product)))
            }
        };
        Ok(Self {
            finalweights,
            final_offset: offset.to_owned().into(),
            finalmu: self.solvemu.clone(),
            solve_dmu_deta: solve_dmu_deta.into(),
            solve_d2mu_deta2: solve_d2mu_deta2.into(),
            solve_d3mu_deta3: solve_d3mu_deta3.into(),
            solve_c_array,
            solve_d_array,
            x_transformed,
            cache_compacted: false,
            ..self.clone()
        })
    }
}
