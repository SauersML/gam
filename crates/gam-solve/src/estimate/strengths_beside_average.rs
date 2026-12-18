//! The strengths of random effects in a model where the average of random curves is free.
//!
//! A fit of `fs(x, g)` draws every level around zero, and what the levels share is a part of those
//! draws. The score test of a term of another covariate sets the average over the levels free
//! ([`gam_terms::smooth::CurveAverage`]), and only what the levels differ by is drawn. That is another
//! model, and the strengths and the scale of the fit are not its own. A wave that all levels share
//! made the fit's curves large, and the levels don't differ at all. Waves of their own that the
//! fit smoothed away are in the fit's scale and in nothing that the test reads.
//!
//! So both are found again, by the criterion of the fit on the working linear model at its mode:
//!
//! ```text
//! D(b) = min_f ‖z − X_b b − X_f f‖²_W + fᵀKf + Σ_k e^{ρ_k} bᵀP_k b.
//! ```
//!
//! `b` are the random effects under the precisions `P_k` that the fit gave them, so the search starts
//! at `ρ = 0`. `f` is every other coefficient, among them the average. It has no prior, except the
//! bends of other smooths that keep theirs ([`KeptPrior`]). With `f` projected out
//! every step of the search costs one factorization on `b`.

use super::invert_identified_rho_hessian;
use super::reml::assembly::InnerAssembly;
use super::reml::penalty_logdet::{PenaltyPseudologdet, PenaltyUnitSpectra};
use super::reml::reml_outer_engine::{
    DenseCholeskyOperator, DispersionHandling, EvalMode, RemlLamlResult,
};
use super::rho_domain::resolvability_domain_from_gram_blocks;
use super::{EstimationError, PValueUnavailable, PenaltyCoordinate, PenaltySpec};
use crate::rho_optimizer::{
    DeclaredHessianForm, Derivative, FallbackPolicy, OuterEval, OuterProblem,
};
use gam_linalg::matrix::symmetrize_in_place;
use gam_terms::construction::{CanonicalPenalty, canonicalize_penalty_spec};
use gam_terms::inference::smooth_score_test::{
    KeptPrior, PriorPrecision, PriorStrength, PriorUncertainty, equilibrated_pseudo_inverse,
};
use gam_terms::smooth::PenaltyStructureHint;
use ndarray::{Array1, Array2, Axis};
use std::ops::Range;
use std::sync::Arc;

/// The working linear model at the mode of a fit, in the coefficients of a score test.
pub(super) struct ModelAtMode<'m> {
    pub gram: &'m Array2<f64>,
    /// `Xᵀu`, the score of the coefficients at `mode`.
    pub gradient: &'m Array1<f64>,
    pub mode: &'m Array1<f64>,
    pub rows: usize,
    pub kept: Option<&'m KeptPrior>,
    pub noise: Noise,
}

/// The scale of a working linear model.
#[derive(Clone, Copy)]
pub(super) enum Noise {
    Known(f64),
    /// Estimated, with the residual sum of squares at the mode.
    Estimated(f64),
}

/// The priors of the random effects in the model of a score test.
pub(super) struct StrengthsBesideAverage {
    uncertainty: PriorUncertainty,
    /// The share of each strength's penalty in the penalized residual that the scale is read from.
    shares: Array1<f64>,
    /// Each random effect's own prior.
    pub effects: Vec<(Range<usize>, KeptPrior)>,
    /// From the fit's mode to that of this model.
    pub step: Array1<f64>,
}

fn overlap(a: &Range<usize>, b: &Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

impl StrengthsBesideAverage {
    /// The strengths of `known` in the model at `model`, whose random effects are `effects`.
    pub fn find(
        model: &ModelAtMode<'_>,
        known: &PriorUncertainty,
        effects: &[Range<usize>],
    ) -> Result<Self, PValueUnavailable> {
        RandomEffects::of(model, &known.strengths)?.search(model, &known.strengths, effects).map_err(
            |error| {
                log::warn!("the strengths beside a free average were not found: {error}");
                PValueUnavailable::FitCurvatureUnavailable
            },
        )
    }

    /// The priors that count in the scale beside `term`: `kept`, and those of the random effects that
    /// are not `term` itself.
    pub fn charged(&self, term: &Range<usize>, kept: Option<KeptPrior>) -> Option<KeptPrior> {
        self.effects.iter().filter(|(columns, _)| !overlap(columns, term)).fold(
            kept,
            |kept, (_, own)| match kept {
                Some(kept) => Some(kept.with(own)),
                None => Some(own.clone()),
            },
        )
    }

    /// How precisely the strengths are known beside `term`, and half the variance that they give to
    /// `log φ̂` through those priors.
    pub fn uncertainty(&self, term: &Range<usize>) -> (PriorUncertainty, f64) {
        let mut shares = self.shares.clone();
        for (share, strength) in shares.iter_mut().zip(&self.uncertainty.strengths) {
            if strength.columns.iter().any(|column| term.contains(column)) {
                *share = 0.0;
            }
        }
        let with_scale = self.uncertainty.covariance.dot(&shares);
        let moved = 0.5 * shares.dot(&with_scale);
        (PriorUncertainty { with_scale, ..self.uncertainty.clone() }, moved)
    }
}

/// The random effects with everything else projected out. The response is in units of the noise, a
/// known one or that of the fit.
struct RandomEffects {
    /// Their coefficients among those of the test, ascending.
    columns: Vec<usize>,
    penalties: Arc<Vec<CanonicalPenalty>>,
    coordinates: Vec<PenaltyCoordinate>,
    spectra: PenaltyUnitSpectra,
    domain: (Array1<f64>, Array1<f64>),
    gram: Array2<f64>,
    gradient: Array1<f64>,
    mode: Array1<f64>,
    residual: f64,
    /// The rows, and the bends with a prior, less the directions projected out.
    rows: usize,
    dispersion: DispersionHandling,
    unit: f64,
    /// The other coefficients: `f = pull − reach·b` from the mode on.
    others: Vec<usize>,
    pull: Array1<f64>,
    reach: Array2<f64>,
}

impl RandomEffects {
    fn of(model: &ModelAtMode<'_>, strengths: &[PriorStrength]) -> Result<Self, PValueUnavailable> {
        const UNAVAILABLE: PValueUnavailable = PValueUnavailable::FitCurvatureUnavailable;
        let mut columns: Vec<usize> =
            strengths.iter().flat_map(|strength| strength.columns.iter().copied()).collect();
        columns.sort_unstable();
        columns.dedup();
        let size = model.gradient.len();
        let others: Vec<usize> =
            (0..size).filter(|column| columns.binary_search(column).is_err()).collect();

        let (mut penalties, mut locals) = (Vec::new(), Vec::new());
        for (index, strength) in strengths.iter().enumerate() {
            let width = strength.columns.len();
            let start = strength.columns.first().and_then(|first| columns.binary_search(first).ok());
            let start = start.ok_or(UNAVAILABLE)?;
            if columns.get(start..start + width) != Some(strength.columns.as_slice()) {
                return Err(UNAVAILABLE);
            }
            let (local, structure_hint) = match &strength.precision {
                PriorPrecision::Ridge(ridge) => {
                    let ridge = *ridge;
                    (Array2::from_diag_elem(width, ridge), Some(PenaltyStructureHint::Ridge(ridge)))
                }
                PriorPrecision::Dense(precision) => (precision.clone(), None),
            };
            let col_range = start..start + width;
            let spec = PenaltySpec::Block { local: local.clone(), col_range, structure_hint };
            let context = "random effects of a score test";
            penalties.push(
                canonicalize_penalty_spec(&spec, columns.len(), index, context)
                    .map_err(|_| UNAVAILABLE)?
                    .ok_or(UNAVAILABLE)?,
            );
            locals.push(local);
        }

        let block = |form: &Array2<f64>, rows: &[usize], columns: &[usize]| {
            form.select(Axis(0), rows).select(Axis(1), columns)
        };
        let own = block(model.gram, &columns, &columns);
        let blocks = penalties.iter().map(|penalty| penalty.col_range.clone()).zip(&locals);
        let domain = resolvability_domain_from_gram_blocks(&own, blocks, locals.len());

        let (mut free, mut pull) =
            (block(model.gram, &others, &others), model.gradient.select(Axis(0), &others));
        let (mut residual, mut bends) = match model.noise {
            Noise::Known(_) => (0.0, 0),
            Noise::Estimated(residual) => (residual, 0),
        };
        if let Some(kept) = model.kept {
            let precision = block(&kept.precision, &others, &others);
            let at = model.mode.select(Axis(0), &others);
            let charge = precision.dot(&at);
            residual += at.dot(&charge);
            pull -= &charge;
            free += &precision;
            bends = kept.bends;
        }
        let inverse = equilibrated_pseudo_inverse(&free).ok_or(UNAVAILABLE)?;
        if inverse.indefinite {
            return Err(PValueUnavailable::IndefiniteCurvature);
        }
        let cross = block(model.gram, &others, &columns);
        let reach = inverse.inverse.dot(&cross);
        let score = &model.gradient.select(Axis(0), &columns) - &reach.t().dot(&pull);
        let step = inverse.inverse.dot(&pull);
        residual -= pull.dot(&step);
        let mut gram = &own - &cross.t().dot(&reach);
        symmetrize_in_place(&mut gram);
        let rows = (model.rows + bends)
            .checked_sub(inverse.rank)
            .ok_or(PValueUnavailable::ResidualDfUnavailable)?;
        let (variance, dispersion) = match model.noise {
            Noise::Known(variance) => {
                let whole = DispersionHandling::Fixed {
                    phi: 1.0,
                    include_logdet_h: true,
                    include_logdet_s: true,
                };
                (variance, whole)
            }
            Noise::Estimated(at_mode) => {
                (at_mode / model.rows as f64, DispersionHandling::ProfiledGaussian)
            }
        };
        if !(variance > 0.0 && variance.is_finite()) {
            return Err(PValueUnavailable::ResidualDfUnavailable);
        }
        let unit = variance.sqrt();
        let penalties = Arc::new(penalties);
        Ok(Self {
            coordinates: penalties.iter().map(CanonicalPenalty::to_penalty_coordinate).collect(),
            spectra: PenaltyUnitSpectra::new(Arc::clone(&penalties)),
            penalties,
            domain,
            gram,
            gradient: score / unit,
            mode: model.mode.select(Axis(0), &columns) / unit,
            residual: residual / variance,
            rows,
            dispersion,
            unit,
            columns,
            others,
            pull: step,
            reach,
        })
    }

    /// The criterion at the log strengths `rho`, with the coefficients there.
    fn evaluate(
        &self,
        rho: &Array1<f64>,
        mode: EvalMode,
    ) -> Result<(RemlLamlResult, Array1<f64>), EstimationError> {
        let refused = |reason: String| EstimationError::TrialPointRefused { reason };
        let strengths = gam_problem::checked_exp_log_strengths(rho.iter().copied())
            .map_err(|error| refused(error.to_string()))?;
        let size = self.columns.len();
        let mut hessian = self.gram.clone();
        for (penalty, &strength) in self.penalties.iter().zip(&strengths) {
            penalty.accumulate_weighted(&mut hessian, strength);
        }
        let factor = DenseCholeskyOperator::from_positive_definite(&hessian).map_err(refused)?;
        let beta = factor.chol.solvevec(&(&self.gradient + &self.gram.dot(&self.mode)));
        let step = &beta - &self.mode;
        let residual = self.residual + step.dot(&(self.gram.dot(&step) - 2.0 * &self.gradient));
        let charges = self.penalties.iter().zip(&strengths);
        let charge: f64 =
            charges.map(|(penalty, &strength)| penalty.quadratic(&beta, strength)).sum();
        let logdet = PenaltyPseudologdet::from_penalty_spectra(&self.spectra, &strengths, size)
            .map_err(refused)?;
        let result = InnerAssembly {
            nullspace_dim: Some((size - logdet.rank()) as f64),
            ..InnerAssembly::of_mode(
                -0.5 * residual,
                charge,
                beta.clone(),
                self.rows,
                Arc::new(factor),
                self.coordinates.clone(),
                logdet.log_strength_derivatives(&self.penalties, &strengths),
                self.dispersion.clone(),
            )
        }
        .evaluate(rho.to_vec().as_slice(), mode, None)
        .map_err(|error| refused(error.to_string()))?;
        Ok((result, beta))
    }

    fn outer(&self, rho: &Array1<f64>) -> Result<(OuterEval, Array1<f64>), EstimationError> {
        let mode = EvalMode::ValueGradientHessian;
        let (mut result, beta) = self.evaluate(rho, mode)?;
        let gradient = result
            .gradient_for_mode(mode, rho.len())
            .map_err(|reason| EstimationError::TrialPointRefused { reason })?;
        let (cost, hessian) = (result.cost, result.hessian);
        Ok((OuterEval { cost, gradient, hessian, inner_beta_hint: None }, beta))
    }

    fn search(
        self,
        model: &ModelAtMode<'_>,
        known: &[PriorStrength],
        effects: &[Range<usize>],
    ) -> Result<StrengthsBesideAverage, EstimationError> {
        let count = known.len();
        let (lower, upper) = self.domain.clone();
        let start = Array1::from_shape_fn(count, |k| 0.0_f64.max(lower[k]).min(upper[k]));
        let problem = OuterProblem::new(count)
            .with_gradient(Derivative::Analytic)
            .with_hessian(DeclaredHessianForm::Dense)
            .with_disable_fixed_point(true)
            .with_fallback_policy(FallbackPolicy::Disabled)
            .with_problem_size(self.rows, self.columns.len())
            .with_bounds(lower, upper)
            .with_initial_rho(start);
        let mut objective = problem.build_objective(
            self,
            |own: &mut Self, rho: &Array1<f64>| {
                Ok(own.evaluate(rho, EvalMode::ValueOnly)?.0.cost)
            },
            |own: &mut Self, rho: &Array1<f64>| Ok(own.outer(rho)?.0),
            None::<fn(&mut Self)>,
            None::<fn(&mut Self, &Array1<f64>) -> Result<gam_problem::EfsEval, EstimationError>>,
        );
        let optimum = problem.run_certified(&mut objective, "strengths beside a free average")?;
        let rho = optimum.rho();
        let own = objective.state;
        let (at, beta) = own.outer(rho)?;
        let gam_problem::HessianValue::Dense(curvature) = &at.hessian else {
            return Err(EstimationError::InvalidInput("no curvature at the optimum".to_string()));
        };
        let railed = optimum.criterion_certificate().lambdas_railed.as_slice();
        let covariance = invert_identified_rho_hessian(curvature, 0, &at.gradient, None, railed, &[])
            .map_err(EstimationError::InvalidInput)?
            .inverse();

        let factors = rho.mapv(f64::exp);
        let mut shares = Array1::zeros(count);
        if let DispersionHandling::ProfiledGaussian = own.dispersion {
            let charges = own.penalties.iter().zip(&factors);
            let charges: Array1<f64> =
                charges.map(|(penalty, &factor)| penalty.quadratic(&beta, factor)).collect();
            let step = &beta - &own.mode;
            let residual = own.residual + step.dot(&(own.gram.dot(&step) - 2.0 * &own.gradient));
            shares = &charges / (residual + charges.sum());
        }
        let strengths: Vec<PriorStrength> = known
            .iter()
            .zip(&factors)
            .map(|(strength, &factor)| PriorStrength {
                columns: strength.columns.clone(),
                precision: match &strength.precision {
                    PriorPrecision::Ridge(ridge) => PriorPrecision::Ridge(ridge * factor),
                    PriorPrecision::Dense(precision) => PriorPrecision::Dense(precision * factor),
                },
            })
            .collect();
        let effects = effects.iter().filter_map(|range| {
            let of_it = |k: &usize| known[*k].columns.iter().all(|column| range.contains(column));
            let parts: Vec<usize> = (0..count).filter(of_it).collect();
            (!parts.is_empty()).then(|| -> Result<_, EstimationError> {
                let penalties: Vec<_> = parts.iter().map(|&k| own.penalties[k].clone()).collect();
                let ones = vec![1.0; parts.len()];
                let rank = PenaltyPseudologdet::from_penalties(&penalties, &ones, own.columns.len())
                    .map_err(EstimationError::InvalidInput)?
                    .rank();
                let mut precision = Array2::zeros(model.gram.dim());
                for PriorStrength { columns, precision: own } in parts.iter().map(|&k| &strengths[k])
                {
                    for (i, &row) in columns.iter().enumerate() {
                        match own {
                            PriorPrecision::Ridge(ridge) => precision[[row, row]] += ridge,
                            PriorPrecision::Dense(own) => {
                                for (j, &column) in columns.iter().enumerate() {
                                    precision[[row, column]] += own[[i, j]];
                                }
                            }
                        }
                    }
                }
                Ok((range.clone(), KeptPrior { precision, bends: rank }))
            })
        });
        let effects = effects.collect::<Result<Vec<_>, EstimationError>>()?;
        let moved = (&beta - &own.mode) * own.unit;
        let rest = &own.pull - &own.reach.dot(&moved);
        let mut step = Array1::zeros(model.gradient.len());
        for (column, value) in own.columns.iter().zip(&moved).chain(own.others.iter().zip(&rest)) {
            step[*column] = *value;
        }
        Ok(StrengthsBesideAverage {
            uncertainty: PriorUncertainty {
                strengths,
                with_scale: covariance.dot(&shares),
                covariance,
            },
            shares,
            effects,
            step,
        })
    }
}
