//! The correction of Laplace's criterion where the posterior is skewed (#784, #2623, #2748): when a
//! fit needs it, along which directions, and its store. [`super::skewed_posterior`] has the
//! integral.

use super::skewed_posterior::{Objective, Rows};
use super::*;
use crate::estimate::outer_eval_capture::{self as capture, SkewnessAudit};
use gam_linalg::faer_ndarray::{FaerQr, fast_ab, fast_atb};
use gam_problem::estimation_error::SkewnessRefusal;
use gam_problem::{LikelihoodSpec, StandardLink};
use ndarray::{Axis, concatenate};

/// Which directions a fit's criterion integrates.
///
/// They are chosen once, as linear functionals of the coefficients, and belong to the model from
/// then on. A choice made again at each ρ would switch whole integrals on and off, and a search
/// runs into such a step (#2748).
#[derive(Clone, Debug)]
pub(crate) enum SkewedDirections {
    /// Chosen at the next evaluation, for a caller without a search.
    AtNextEvaluation,
    /// A search is running on Laplace's criterion. The choice is made at its certified optimum:
    /// made at the first point, the criterion would depend on where the search starts (#1082).
    Deferred,
    /// One functional per column, in the coefficients' own frame. No column where Laplace's
    /// criterion serves.
    Chosen(Arc<Array2<f64>>),
}

impl SkewedDirections {
    fn integrated(&self) -> Option<&Arc<Array2<f64>>> {
        match self {
            Self::Chosen(functionals) if functionals.ncols() > 0 => Some(functionals),
            _ => None,
        }
    }
}

/// Two states are equal if they price one criterion.
impl PartialEq for SkewedDirections {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::AtNextEvaluation, Self::AtNextEvaluation) => true,
            (Self::AtNextEvaluation, _) | (_, Self::AtNextEvaluation) => false,
            _ => self.integrated() == other.integrated(),
        }
    }
}

/// Laplace's error is looked at this many e-folds below the strengths of its optimum. It grows as
/// the penalties get weaker, and the strengths of a fit with few cases are uncertain by about this
/// much.
const WEAKER: f64 = 4.0;
/// A next term of Laplace's expansion up to this size there leaves the criterion as it is.
const SMALL: f64 = 0.25;
/// The size of that term over the coefficients that are not integrated.
const LEFT: f64 = 0.05;
/// Up to this size at the optimum itself, the mode at weaker penalties is not looked for.
const TINY: f64 = 0.02;

/// Coordinates in which the penalized Hessian at the mode is one: `β = β̂ + Vσ^(−1/2)y` over its
/// eigenpairs `(σ, V)`, without the directions that nothing determines.
struct Whitening {
    /// `Vσ^(−1/2)`.
    frame: Array2<f64>,
    /// `Vσ^(1/2)`: `y = dualᵀ(β − β̂)`.
    dual: Array2<f64>,
}

impl<'a> RemlState<'a> {
    /// What the criterion at `rho` has beside Laplace's, with its derivatives. They are zero over
    /// the `n_ext` external coordinates. A fit evaluates its criterion at one ρ many times, and
    /// [`CorrectionStore`] hands all of them one integral (#1082).
    ///
    /// `laplace` is the evaluation that is corrected.
    pub(crate) fn skewness_correction(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        n_ext: usize,
        want_hessian: bool,
        laplace: LaplaceValue,
    ) -> Result<CriterionCorrection, EstimationError> {
        let publish =
            |error| capture::record_certificate_quadrature(capture::QuadratureCharge { error });
        // The integral has no derivative along a coordinate that moves the design. A value without
        // its derivative would be another criterion than its gradient's (#901), so it has neither.
        let functionals = if n_ext > 0 { None } else { self.directions_at(rho, bundle)? };
        let Some(functionals) = functionals else {
            publish(0.0);
            return Ok(CriterionCorrection {
                value: 0.0,
                gradient: Some(Array1::zeros(rho.len() + n_ext)),
                hessian: None,
            });
        };
        let key = super::rho_key::sanitized_rhokey(rho);
        let problem = self.inner_problem_identity();
        let stored = key
            .as_ref()
            .and_then(|key| self.skewness_corrections.find(&problem, key, want_hessian, laplace));
        let entry = match stored {
            Some(entry) => entry,
            None => {
                let entry =
                    self.integrate_directions(rho, bundle, &functionals, want_hessian, laplace)?;
                if let Some(key) = key {
                    self.skewness_corrections.insert(problem, key, entry.clone());
                }
                entry
            }
        };
        publish(entry.audit.error);
        capture::if_audited(|audit| audit.skewness = Some(entry.audit));
        Ok(entry.terms)
    }

    pub(crate) fn skewed_directions(&self) -> SkewedDirections {
        self.skewed_directions.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    /// Another choice is another criterion: what the last one priced goes. The inner solves stay,
    /// since no direction enters them (#4595).
    pub(crate) fn set_skewed_directions(&self, to: SkewedDirections) {
        if self.skewed_directions() != to {
            self.cache_manager.forget_outer_evaluations();
            self.skewness_corrections.forget();
        }
        *self.skewed_directions.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = to;
    }

    pub(crate) fn skewed_directions_deferred(&self) -> bool {
        matches!(self.skewed_directions(), SkewedDirections::Deferred)
    }

    /// Whether this fit's criterion has an integral in it.
    pub(crate) fn integrates_directions(&self) -> bool {
        self.skewed_directions().integrated().is_some()
    }

    /// Choose the directions at the certified optimum `rho` of Laplace's criterion. If there are
    /// any, the value and the gradient of the criterion with them are returned: `rho` was certified
    /// under another one, and the caller judges it again or goes on from it.
    pub(crate) fn choose_skewed_directions(
        &self,
        rho: &Array1<f64>,
    ) -> Result<Option<(f64, Array1<f64>)>, EstimationError> {
        let functionals = match self.laplace_by_model() {
            Some(_) => Array2::zeros((self.p, 0)),
            None => {
                let bundle = self.obtain_eval_bundle(rho)?;
                self.skewed_functionals(rho, &bundle)?
            }
        };
        self.set_skewed_directions(SkewedDirections::Chosen(Arc::new(functionals)));
        if !self.integrates_directions() {
            return Ok(None);
        }
        // What is stored was priced by Laplace's criterion.
        self.reset_outer_seed_state();
        self.compute_cost_and_gradient(rho).map(Some)
    }

    /// The functionals to integrate at `rho`, chosen here if that is still to be done.
    fn directions_at(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
    ) -> Result<Option<Arc<Array2<f64>>>, EstimationError> {
        if self.skewed_directions() == SkewedDirections::AtNextEvaluation {
            let functionals = match self.laplace_by_model() {
                Some(_) => Array2::zeros((self.p, 0)),
                None => self.skewed_functionals(rho, bundle)?,
            };
            self.set_skewed_directions(SkewedDirections::Chosen(Arc::new(functionals)));
        }
        Ok(self.skewed_directions().integrated().cloned())
    }

    /// Why the criterion of this model is Laplace's at every ρ, if it is.
    fn laplace_by_model(&self) -> Option<&'static str> {
        let family = &self.config.likelihood.spec;
        let reason = if family.is_gaussian_identity() {
            Some("it is exact for a Gaussian response with the identity link")
        } else if self.canonical_penalties.is_empty() {
            Some("there is no strength to choose")
        } else if !has_convex_rows(family) {
            Some("with some coefficients held, the others can have no mode or several")
        } else if self.config.carries_jeffreys() {
            Some("the mode is that of the likelihood with Jeffreys' prior")
        } else if self.linear_constraints.is_some() {
            Some("the constraints cut the posterior off")
        } else {
            None
        };
        if let Some(reason) = reason {
            log::trace!("[#784] Laplace's criterion stays: {reason}");
        }
        reason
    }

    fn whitening(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
    ) -> Result<Whitening, EstimationError> {
        // The eigenpairs of the factorization that the criterion is priced on, where it has one of
        // the whole Hessian. Those of the assembled matrix carry an error of ε·‖H‖, which with one
        // huge strength is a visible part of the soft directions.
        let fit = bundle.pirls_result.as_ref();
        let (curvatures, vectors, left_out) = match self.criterion_rank_decision(rho, bundle)? {
            Some(decision) => {
                let raw = &decision.operator.raw_eigenvalues;
                let band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(raw);
                let active = &decision.operator.active_mask;
                let left_out: Vec<bool> = raw
                    .iter()
                    .zip(active)
                    .map(|(&value, &active)| !active && value >= -band)
                    .collect();
                // `H = Qs·H_t·Qsᵀ`.
                let vectors = match fit.coordinate_frame {
                    pirls::PirlsCoordinateFrame::TransformedQs => {
                        fast_atb(&fit.reparam_result.qs, &decision.operator.eigenvectors)
                    }
                    pirls::PirlsCoordinateFrame::Original => decision.operator.eigenvectors.clone(),
                };
                (raw.clone(), vectors, left_out)
            }
            None => {
                // A sparse bundle holds no dense Hessian, only the factor its criterion is priced on.
                let hessian = match &bundle.sparse_exact {
                    Some(sparse) => Arc::new(sparse.factor.assemble_dense()),
                    None => Arc::clone(&bundle.h_total),
                };
                let symmetric = (&*hessian + &hessian.t()) * 0.5;
                let (values, vectors) = symmetric.eigh(Side::Lower).map_err(|error| {
                    EstimationError::InvalidInput(format!("the eigenpairs of the Hessian: {error}"))
                })?;
                let none = vec![false; values.len()];
                (values.to_vec(), vectors, none)
            }
        };
        let kept: Vec<usize> = (0..curvatures.len()).filter(|&i| !left_out[i]).collect();
        let lowest = kept.iter().map(|&i| curvatures[i]).fold(f64::INFINITY, f64::min);
        if !(lowest > 0.0) {
            return Err(refused(SkewnessRefusal::NonPositivePenalizedCurvature {
                min_eigenvalue: lowest,
            }));
        }
        let mut frame = vectors.select(Axis(1), &kept);
        let mut dual = frame.clone();
        for (column, &i) in kept.iter().enumerate() {
            let root = curvatures[i].sqrt();
            frame.column_mut(column).mapv_inplace(|value| value / root);
            dual.column_mut(column).mapv_inplace(|value| value * root);
        }
        Ok(Whitening { frame, dual })
    }

    /// `with` on the penalized negative log-likelihood in the coordinates `β = β̂ + frame·y`, `β̂`
    /// the mode of `bundle`.
    fn on_objective<R>(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        frame: &Array2<f64>,
        with: impl FnOnce(Objective<'_>) -> Result<R, EstimationError>,
    ) -> Result<R, EstimationError> {
        let fit = bundle.pirls_result.as_ref();
        // The likelihood of the inner solve, whose scale may be estimated: with another one the
        // mode would not be at `y = 0`.
        let likelihood = &fit.likelihood;
        if crate::pirls::supports_observed_hessian_curvature_for_likelihood(likelihood)
            && fit.exported_laplace_curvature != crate::pirls::ExportedLaplaceCurvature::ObservedExact
        {
            return Err(refused(SkewnessRefusal::WithoutObservedCurvature));
        }
        let design = &fit.x_transformed;
        dense_design_admission(
            design.nrows(),
            design.ncols(),
            gam_runtime::resource::MemoryGovernor::global().single_materialization_cap_bytes(),
        )?;
        let dense = design
            .try_to_dense_arc("the integral over skewed directions reads the design")
            .map_err(EstimationError::InvalidInput)?;
        let phi = crate::pirls::fixed_glm_dispersion(likelihood)?;
        let rows = Rows::new(self.y.view(), self.weights.view(), likelihood, phi)?;
        let strengths = gam_problem::checked_exp_log_strengths(rho.iter().copied())?;
        with(Objective::new(
            &rows,
            fit.final_eta.to_owned(),
            fast_ab(dense.as_ref(), frame),
            frame,
            fit.beta_transformed.as_ref(),
            strengths.into_iter().zip(&fit.reparam_result.canonical_transformed),
        ))
    }

    /// The directions whose integrals the criterion needs, as functionals in the coefficients' own
    /// frame, none if the next term of Laplace's expansion is small.
    ///
    /// They are read off where the strengths are [`WEAKER`]: the error is large there if it is
    /// anywhere. The most skewed direction comes first, and they end when the others have a small
    /// error together.
    fn skewed_functionals(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
    ) -> Result<Array2<f64>, EstimationError> {
        let fit = bundle.pirls_result.as_ref();
        let whitening = self.whitening(rho, bundle)?;
        self.on_objective(rho, bundle, &whitening.frame, |mut objective| {
            let none = Array2::zeros((self.p, 0));
            let missing = || refused(SkewnessRefusal::NoConditionalMode { direction: 0 });
            let here = Array1::zeros(whitening.frame.ncols());
            if objective.whitened(&here).ok_or_else(missing)?.bound() <= TINY {
                return Ok(none);
            }
            objective.weaken((-WEAKER).exp());
            let mode = objective.mode().ok_or_else(missing)?;
            let there = objective.whitened(&mode).ok_or_else(missing)?;
            let size = there.second_order(SMALL);
            if size <= SMALL {
                return Ok(none);
            }
            let functionals = fast_ab(&whitening.dual, &there.functionals(LEFT));
            log::debug!(
                "[#784] {} of {} directions are integrated: at strengths {WEAKER} e-folds weaker \
                 the next term of Laplace's expansion is {size:.3}",
                functionals.ncols(),
                here.len(),
            );
            Ok(match fit.coordinate_frame {
                pirls::PirlsCoordinateFrame::TransformedQs => {
                    fast_ab(&fit.reparam_result.qs, &functionals)
                }
                pirls::PirlsCoordinateFrame::Original => functionals,
            })
        })
    }

    /// The integrals along `functionals` at `rho`.
    fn integrate_directions(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        functionals: &Array2<f64>,
        want_hessian: bool,
        laplace: LaplaceValue,
    ) -> Result<StoredCorrection, EstimationError> {
        let (chosen_for, count) = functionals.dim();
        if chosen_for != self.p {
            return Err(refused(SkewnessRefusal::AnotherDesign { chosen_for, coefficients: self.p }));
        }
        let fit = bundle.pirls_result.as_ref();
        let whitening = self.whitening(rho, bundle)?;
        let moved = match fit.coordinate_frame {
            pirls::PirlsCoordinateFrame::TransformedQs => {
                fast_atb(&whitening.frame, &fast_atb(&fit.reparam_result.qs, functionals))
            }
            pirls::PirlsCoordinateFrame::Original => fast_atb(&whitening.frame, functionals),
        };
        // Coordinates of which the first `k` alone move the first `k` functionals.
        let size = moved.nrows();
        let (turn, triangle) =
            concatenate![Axis(1), moved, Array2::eye(size)].qr().map_err(|error| {
                EstimationError::InvalidInput(format!("the frame of the directions: {error}"))
            })?;
        for (k, functional) in moved.columns().into_iter().enumerate() {
            let spread = if k < size { triangle[[k, k]].abs() } else { 0.0 };
            let resolution = gam_linalg::roundoff::accumulation_growth(size * (k + 1))
                * functional.dot(&functional).sqrt();
            if !(spread > resolution) {
                return Err(refused(SkewnessRefusal::DependentDirections {
                    smallest_spread: spread,
                    resolution,
                }));
            }
        }
        let frame = fast_ab(&whitening.frame, &turn);
        // A thousandth of the fall that the certificate of a search tells apart.
        let target = laplace.band.max(1e-3 / self.y.len() as f64);
        self.on_objective(rho, bundle, &frame, |objective| {
            let found = objective.correction(count, target, want_hessian).map_err(refused)?;
            Ok(StoredCorrection {
                laplace,
                audit: SkewnessAudit {
                    value: found.terms.value,
                    error: found.error,
                    directions: count,
                    positions: found.positions,
                },
                terms: CriterionCorrection {
                    value: found.terms.value,
                    gradient: Some(found.terms.gradient),
                    hessian: found.terms.hessian,
                },
            })
        })
    }
}

fn refused(reason: SkewnessRefusal) -> EstimationError {
    EstimationError::SkewnessCorrectionRefused { reason }
}

/// Whether `−ln p(y | η)` is convex where it is defined, at every `y`, and infinitely steep at an end
/// of that range. Then the posterior is log-concave, and with any coefficients held in the range the
/// others have one mode, and that inside it.
fn has_convex_rows(family: &LikelihoodSpec) -> bool {
    let InverseLink::Standard(link) = &family.link else { return false };
    match family.response {
        ResponseFamily::Binomial => matches!(
            link,
            StandardLink::Logit
                | StandardLink::Probit
                | StandardLink::CLogLog
                | StandardLink::LogLog
        ),
        ResponseFamily::Poisson
        | ResponseFamily::NegativeBinomial { .. }
        | ResponseFamily::Tweedie { .. } => matches!(link, StandardLink::Log),
        ResponseFamily::Gamma => matches!(link, StandardLink::Log | StandardLink::Inverse),
        ResponseFamily::InverseGaussian => matches!(link, StandardLink::InverseSquared),
        _ => false,
    }
}

/// Admit the dense copy of the design against the memory governor's cap for one matrix. Past it the
/// fit is refused with a typed error: a criterion that changes with the size of a problem would be
/// another one (#2900).
fn dense_design_admission(rows: usize, cols: usize, cap_bytes: usize) -> Result<(), EstimationError> {
    let requested_bytes =
        rows.saturating_mul(cols).saturating_mul(std::mem::size_of::<f64>());
    if requested_bytes > cap_bytes {
        return Err(EstimationError::DenseMaterializationRefused {
            context: "the design of the integral over skewed directions".to_string(),
            rows,
            cols,
            requested_bytes,
            cap_bytes,
        });
    }
    Ok(())
}

/// The Laplace criterion of one evaluation, before its correction.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LaplaceValue {
    value: f64,
    /// The rounding of the channels `V` is summed from, `γ_{n+p²}·(|fixed_β| +
    /// |log|H_β|| + |log|S|₊| + |kkt|)`, plus the error `|½·rᵀH_β⁻¹r|` its inner
    /// mode's residual leaves in `V`: the `channels` and `inner_residual` terms of
    /// the certificate's `ObjectiveBand` (#3004). The inner factor's forward error
    /// is not in hand here and is left out, which only tightens the band.
    band: f64,
}

impl LaplaceValue {
    pub(crate) fn of(
        result: &super::reml_outer_engine::RemlLamlResult,
        n_obs: usize,
        p_coefficients: usize,
    ) -> Self {
        let components = &result.criterion_components;
        let rounding = gam_linalg::roundoff::accumulation_growth(n_obs + p_coefficients * p_coefficients)
            * components.parts().map(f64::abs).iter().sum::<f64>();
        let inner_residual = result
            .ift_residual_energy
            .filter(|energy| energy.is_finite())
            .map_or(0.0, f64::abs);
        Self {
            value: result.cost,
            band: rounding + inner_residual,
        }
    }

    /// Whether the two were evaluated at one inner mode, as far as either resolves.
    fn agrees_with(self, other: Self) -> bool {
        (self.value - other.value).abs() <= self.band + other.band
    }
}

/// The corrections integrated so far for one problem, by ρ.
#[derive(Default)]
pub(crate) struct CorrectionStore(
    std::sync::Mutex<Option<(InnerProblemIdentity, HashMap<Vec<u64>, StoredCorrection>)>>,
);

#[derive(Clone)]
struct StoredCorrection {
    laplace: LaplaceValue,
    terms: CriterionCorrection,
    audit: SkewnessAudit,
}

impl CorrectionStore {
    fn find(
        &self,
        problem: &InnerProblemIdentity,
        rho: &[u64],
        want_hessian: bool,
        laplace: LaplaceValue,
    ) -> Option<StoredCorrection> {
        let held = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (_, entries) = held.as_ref().filter(|(held, _)| held == problem)?;
        let entry = entries.get(rho)?;
        let serves = (entry.terms.hessian.is_some() || !want_hessian)
            && entry.laplace.agrees_with(laplace);
        serves.then(|| entry.clone())
    }

    fn insert(&self, problem: InnerProblemIdentity, rho: Vec<u64>, entry: StoredCorrection) {
        let mut held = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match held.as_mut().filter(|(held, _)| *held == problem) {
            Some((_, entries)) => {
                entries.insert(rho, entry);
            }
            None => *held = Some((problem, HashMap::from([(rho, entry)]))),
        }
    }

    fn forget(&self) {
        *self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dense_design_is_admitted_up_to_the_cap() {
        let bytes = 1000 * 20 * std::mem::size_of::<f64>();
        assert!(dense_design_admission(1000, 20, bytes).is_ok());
        assert!(matches!(
            dense_design_admission(1000, 20, bytes - 1),
            Err(EstimationError::DenseMaterializationRefused { requested_bytes, .. })
                if requested_bytes == bytes
        ));
    }
}
