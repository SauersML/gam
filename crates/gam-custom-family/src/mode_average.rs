//! The criterion of a posterior with two solutions.
//!
//! Laplace's rule prices `∫ e^{−f} dβ` as a normal density around one minimum of `f`. Where `f`
//! has a second minimum that counts, this is only a part of the integral. The value also jumps
//! where the two minima are equally low, because the rule goes over to the other one. A search
//! whose best point lies there cannot certify it.
//!
//! So the integral is taken along the line through both. For a direction `v` and a strength `τ` let
//! `h_c(β) = ½τ(vᵀβ − c)²`. As `∫ √(τ/2π)·e^{−h_c(β)} dc = 1` for every `β`,
//!
//! `−ln ∫ e^{−f} dβ = −ln ∫ √(τ/2π)·e^{−V_c} dc` with `V_c = −ln ∫ e^{−f−h_c} dβ`.
//!
//! `f + h_c` keeps `vᵀβ` near `c`. It has one minimum, and there Laplace's rule holds. `τ` cancels.
//! Averaged with the shares of the places `c`, the gradient is `E[V′]` and the Hessian
//! `E[V″] − Cov(V′)`. A search keeps its line, so its criterion is smooth.
//!
//! # Which fits
//! Every search over an objective that may have several minima ends with one question: does the
//! posterior at its last point have a second solution that counts
//! ([`ModeLine::through_two_solutions`])? It is asked whether the search certified that point or
//! not. With a second solution the search goes on from there with the integral, and the fit
//! publishes the average's mean and covariance ([`average_of_held_modes`]). Without one, Laplace's
//! rule has priced the whole posterior. A fit with a volume along one direction is averaged along
//! that direction in the end, and is not asked.
//!
//! Of three or more solutions the line passes the two with the most mass. The others count as far
//! as the held fits meet them.
use super::*;
use gam_problem::{HeldDirection, JointPenaltyBundle};
use gam_solve::estimate::outer_eval_capture::{
    CertificateCriterion, CertificateEvidence, InnerFactorCondition, InnerResidualCharge,
    QuadratureCharge, RhoGradientParts, certificate_parts_capture_enabled,
    peek_certificate_evidence, republish_certificate_evidence,
};
use gam_solve::line_average::{
    HOLD_OVER_DATA, Line, LineError, LinePoint, average_over_line,
};

/// The line through two minima of one objective.
#[derive(Clone, Debug)]
pub struct ModeLine {
    /// `d`, from the first minimum to the second.
    way: Array1<f64>,
    /// `v`, with `vᵀd = 1`.
    direction: Array1<f64>,
    /// `τ`.
    strength: f64,
    line: Line,
    /// The largest error of the average, in log density.
    resolution: f64,
}

/// The fit held at one place, with its share of the average and what it told a listening
/// certificate.
struct HeldFit {
    share: f64,
    /// The options that hold it there.
    options: BlockwiseFitOptions,
    evaluation: OuterObjectiveEvalResult,
    evidence: Option<CertificateEvidence>,
}

impl HeldFit {
    fn at(
        options: BlockwiseFitOptions,
        fit: impl FnOnce(&BlockwiseFitOptions) -> Result<OuterObjectiveEvalResult, CustomFamilyError>,
    ) -> Result<Self, CustomFamilyError> {
        if certificate_parts_capture_enabled() {
            republish_certificate_evidence(&CertificateEvidence::default());
        }
        let mut evaluation = fit(&options)?;
        evaluation.inner.joint_workspace = None;
        evaluation.inner.cone_normalizer = None;
        Ok(Self { share: 0.0, options, evaluation, evidence: peek_certificate_evidence() })
    }
}

/// The fits held at the places of a line, and the criterion `cost` of their average.
pub(crate) struct HeldFits {
    cost: f64,
    fits: Vec<HeldFit>,
}

impl ModeLine {
    /// `None` where the two are one minimum: closer together than `resolution` posterior standard
    /// deviations.
    ///
    /// With `H` the mean of the two curvatures, `v` is proportional to `H·d`. The minima held at
    /// the places of the line then lie on the straight way where `f` is quadratic, and near it
    /// elsewhere.
    fn through(
        specs: &[ParameterBlockSpec],
        joint: Option<&JointPenaltyBundle>,
        minima: [&BlockwiseInnerResult; 2],
        resolution: f64,
    ) -> Result<Option<Self>, CustomFamilyError> {
        let [first, second] =
            minima.map(|minimum| flatten_state_betas(&minimum.block_states, specs));
        let way = &second - &first;
        let pulls = [
            curvature_along(specs, joint, minima[0], &way)?,
            curvature_along(specs, joint, minima[1], &way)?,
        ];
        let pull = (&pulls[0] + &pulls[1]) * 0.5;
        let length = way.dot(&pull);
        if !(length > resolution * resolution) {
            return Ok(None);
        }
        let direction = pull / length;
        let start = direction.dot(&first);
        let line = Line::Whole { centre: start, scale: 1.0, reach: [start, start + 1.0] };
        let mut through = Self { way, direction, strength: 0.0, line, resolution };
        through.hold_against(pulls.iter().map(|pull| through.way.dot(pull)).fold(0.0, f64::max));
        Ok(Some(through))
    }

    /// Hold against an objective that bends along the way by `steepest` at most.
    fn hold_against(&mut self, steepest: f64) {
        self.strength = HOLD_OVER_DATA * steepest;
        if let Line::Whole { scale, .. } = &mut self.line {
            *scale = steepest.sqrt().recip();
        }
    }

    /// The criterion at `point` in `eval_mode` as the average along the line. The first fit starts
    /// from `start` and every other from its neighbour's mode.
    pub(crate) fn average<P: SearchPoint>(
        &self,
        point: &P,
        start: Option<&ConstrainedWarmStart>,
        eval_mode: EvalMode,
    ) -> Result<HeldFits, CustomFamilyError> {
        let own_share = 0.5 * (self.strength / std::f64::consts::TAU).ln();
        let average = average_over_line(
            self.line,
            self.resolution,
            |place, next: Option<&LinePoint<HeldFit>>| {
                let neighbour = next.map(|next| {
                    constrained_warm_start_from_inner(point.rho(), &next.carried.evaluation.inner)
                });
                let start = neighbour.as_ref().or(start);
                let fit = HeldFit::at(self.holding(point, place)?, |options| {
                    point.price(options, point.certified_mode(options, start)?, eval_mode)
                })?;
                Ok(LinePoint {
                    cost: fit.evaluation.objective - own_share,
                    mean: Array1::zeros(0),
                    variance: Array1::zeros(0),
                    carried: fit,
                })
            },
        )
        .map_err(|error| match error {
            LineError::Point(error) => error,
            error => CustomFamilyError::trial_point(format!(
                "the average over two solutions of the coefficients: {error}"
            )),
        })?;
        log::debug!(
            "[mode average] rho={:.6e}: criterion {:.6e} over {} places",
            point.rho(),
            average.cost,
            average.nodes.len(),
        );
        let fits = average
            .nodes
            .into_iter()
            .map(|node| HeldFit { share: node.weight, ..node.point.carried })
            .collect();
        Ok(HeldFits { cost: average.cost, fits })
    }

    /// The options of `point` with the direction held at `place` beside its joint penalties.
    fn holding<P: SearchPoint>(
        &self,
        point: &P,
        place: f64,
    ) -> Result<BlockwiseFitOptions, CustomFamilyError> {
        let options = point.options();
        let bundle = match options.joint_penalties.as_deref() {
            Some(bundle) => Ok(bundle.clone()),
            None => JointPenaltyBundle::new(Arc::new(Vec::new()), Vec::new(), self.way.len()),
        };
        let hold = HeldDirection {
            direction: self.direction.clone(),
            strength: self.strength,
            place,
        };
        let bundle = bundle
            .and_then(|bundle| bundle.holding(hold))
            .map_err(CustomFamilyError::trial_point)?;
        Ok(BlockwiseFitOptions { joint_penalties: Some(Arc::new(bundle)), ..options.clone() })
    }

    /// The line with a hold that is stiff against the objective at every place that counts, and not
    /// only at the two solutions: next to a fold the objective hardly bends at them.
    fn settled<P: SearchPoint>(
        mut self,
        point: &P,
        start: &ConstrainedWarmStart,
    ) -> Result<Self, CustomFamilyError> {
        let joint = point.options().joint_penalties.as_deref();
        loop {
            let average = self.average(point, Some(start), EvalMode::ValueOnly)?;
            let mut steepest = 0.0_f64;
            for fit in average.fits.iter().filter(|fit| fit.share > self.resolution) {
                let pull =
                    curvature_along(point.specs(), joint, &fit.evaluation.inner, &self.way)?;
                steepest = steepest.max(self.way.dot(&pull));
            }
            // Half as stiff as asked for is stiff enough, so this ends.
            if HOLD_OVER_DATA * steepest <= 2.0 * self.strength {
                return Ok(self);
            }
            self.hold_against(steepest);
        }
    }

    /// The line through the solution with the most mass at `point` and the second one, with that
    /// first solution. `None` where no second one is found, or where it doesn't count: its mass
    /// changes the criterion by less than the data resolve, and its objective is not the lower one.
    /// With the lower objective it is what [`evaluate_lowest_mode`] prices once it finds it.
    ///
    /// The solutions are those that `starts` lead to, and one more past the saddle next to the
    /// first ([`InnerModeFold::saddle_crossing_displacement`]), where the density at that saddle
    /// still counts. A start that leads to no solution names none.
    pub(crate) fn through_two_solutions<P: SearchPoint>(
        point: &P,
        starts: &[Option<&ConstrainedWarmStart>],
    ) -> Result<Option<(Self, ConstrainedWarmStart)>, CustomFamilyError> {
        let joint = point.options().joint_penalties.as_deref();
        let has_a_volume = joint.is_some_and(|joint| joint.volume().is_some());
        let resolution = gam_solve::rho_optimizer::criterion_statistical_resolution(
            criterion_observation_count(point.specs()),
        );
        let Some(resolution) =
            resolution.filter(|_| point.may_have_several_modes() && !has_a_volume)
        else {
            return Ok(None);
        };
        let line = |first: &OuterObjectiveEvalResult, second: &BlockwiseInnerResult| {
            Self::through(point.specs(), joint, [&first.inner, second], resolution)
        };
        let mut solutions: Vec<OuterObjectiveEvalResult> = Vec::new();
        let solve = |start: Option<&ConstrainedWarmStart>,
                     solutions: &mut Vec<OuterObjectiveEvalResult>|
         -> Result<(), CustomFamilyError> {
            let Ok(inner) = point.certified_mode(point.options(), start) else {
                return Ok(());
            };
            for known in solutions.iter() {
                if line(known, &inner)?.is_none() {
                    return Ok(());
                }
            }
            solutions.extend(point.price(point.options(), inner, EvalMode::ValueOnly));
            solutions.sort_by(|left, right| left.objective.total_cmp(&right.objective));
            Ok(())
        };
        let mut identities = Vec::with_capacity(starts.len());
        for &start in starts {
            let identity = SeedIdentity::of(start);
            if !identities.contains(&identity) {
                identities.push(identity);
                solve(start, &mut solutions)?;
            }
        }
        // The barrier `5/(36·share)` is the cubic model's.
        let past_the_saddle = solutions.first().and_then(|first| {
            let share = first.inner_mode_fold.as_ref()?.cubic_correction?;
            ((-5.0 / (36.0 * share)).exp() > resolution)
                .then(|| start_past_the_saddle(point.rho(), first))
                .flatten()
        });
        if let Some(start) = &past_the_saddle {
            solve(Some(start), &mut solutions)?;
        }
        let [first, second, ..] = &solutions[..] else {
            return Ok(None);
        };
        log::debug!(
            "[mode average] rho={:.6e}: {} solutions, the first two at {:.6e} and {:.6e}",
            point.rho(),
            solutions.len(),
            first.objective,
            second.objective,
        );
        let has_mass = (first.objective - second.objective).exp() > resolution;
        if !has_mass && !second.inner.objective.resolvably_below(&first.inner.objective) {
            return Ok(None);
        }
        let Some(line) = line(first, &second.inner)? else {
            return Ok(None);
        };
        log::info!(
            "[OUTER] custom family: the coefficients have two solutions that count at rho={:.4}; \
             the criterion goes on as the average over both",
            point.rho(),
        );
        let start = constrained_warm_start_from_inner(point.rho(), &first.inner);
        Ok(Some((line.settled(point, &start)?, start)))
    }
}

/// Where a search ended, certified or not. `None` where it priced no point.
pub fn end_of_the_search(
    outcome: &Result<gam_solve::rho_optimizer::CertifiedOuterResult, EstimationError>,
) -> Option<Array1<f64>> {
    match outcome {
        Ok(certified) => Some(certified.rho().clone()),
        Err(EstimationError::RemlDidNotConverge { rho_checkpoint, .. }) => {
            Some(Array1::from_vec(rho_checkpoint.clone()))
        }
        Err(_) => None,
    }
}

/// `P·d` for the curvature `P` of the objective at a solved mode, without a held direction.
fn curvature_along(
    specs: &[ParameterBlockSpec],
    joint: Option<&JointPenaltyBundle>,
    mode: &BlockwiseInnerResult,
    way: &Array1<f64>,
) -> Result<Array1<f64>, CustomFamilyError> {
    let curvature = mode.certified_curvature()?;
    let mut precision = curvature.likelihood.clone();
    if let Some(jeffreys) = &curvature.jeffreys {
        precision += jeffreys;
    }
    let beta = flatten_state_betas(&mode.block_states, specs);
    let joint = joint.map(|joint| joint.at(beta.view()));
    let ranges = block_param_ranges(specs);
    let penalties = mode.penalties.s_lambdas();
    add_joint_penalty_to_matrix(&mut precision, &ranges, penalties, joint.as_deref());
    Ok(precision.dot(way))
}

/// What an average with the value `cost` tells a listening certificate. Its gradient is the sum of
/// the places' own times their shares, and so are the terms that gradient was summed from and the
/// error that the coefficient solves leave. `None` where a place told nothing.
fn evidence_of(fits: &[HeldFit], cost: f64) -> Option<CertificateEvidence> {
    let places = fits
        .iter()
        .map(|fit| Some((fit.share, fit.evidence.as_ref()?)))
        .collect::<Option<Vec<_>>>()?;
    let (_, first) = *places.first()?;
    let mean = |term: &dyn Fn(&CertificateEvidence) -> Option<f64>| -> Option<f64> {
        places.iter().map(|(share, one)| Some(share * term(one)?)).sum()
    };
    let parts = (0..first.parts.len())
        .map(|k| {
            let term = |of: fn(&RhoGradientParts) -> f64| mean(&|one| one.parts.get(k).map(of));
            Some(RhoGradientParts {
                block_quadratic: term(|part| part.block_quadratic)?,
                fixed_beta: term(|part| part.fixed_beta)?,
                logdet_h: term(|part| part.logdet_h)?,
                frozen_logdet_h: term(|part| part.frozen_logdet_h)?,
                mode_response_logdet_h: term(|part| part.mode_response_logdet_h)?,
                logdet_s: term(|part| part.logdet_s)?,
                total: term(|part| part.total)?,
                ..first.parts[k]
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let criterion = first.criterion.and_then(|_| {
        let term =
            |of: fn(&CertificateCriterion) -> f64| mean(&|one| one.criterion.as_ref().map(of));
        Some(CertificateCriterion {
            cost,
            fixed_beta: term(|value| value.fixed_beta)?,
            logdet_h: term(|value| value.logdet_h)?,
            logdet_s: term(|value| value.logdet_s)?,
            kkt: term(|value| value.kkt)?,
            inner_residual_energy: mean(&|one| one.criterion?.inner_residual_energy),
        })
    });
    let inner_factor = places.iter().map(|(_, one)| one.inner_factor).reduce(|most, own| {
        let (most, own) = (most?, own?);
        Some(InnerFactorCondition {
            logdet_forward_error: most.logdet_forward_error.max(own.logdet_forward_error),
            penalty_forward_error: most.penalty_forward_error.max(own.penalty_forward_error),
        })
    });
    let inner_residual = first.inner_residual.and_then(|charge| {
        let energy = mean(&|one| Some(one.inner_residual?.energy.abs()))?;
        Some(InnerResidualCharge { energy, ..charge })
    });
    let quadrature =
        mean(&|one| Some(one.quadrature?.error)).map(|error| QuadratureCharge { error });
    let missing_curvature = places
        .iter()
        .map(|(_, one)| &one.missing_curvature)
        .find(|record| record.get().is_some())
        .unwrap_or(&first.missing_curvature);
    Some(CertificateEvidence {
        parts,
        criterion,
        inner_factor: inner_factor.flatten(),
        inner_residual,
        quadrature,
        missing_curvature: Arc::clone(missing_curvature),
        likelier_optimum: None,
    })
}

impl HeldFits {
    /// The same average of value `cost` with every fit priced anew by `fit`, which is given the
    /// options that hold it. The shares stay.
    pub(crate) fn again(
        cost: f64,
        held: Vec<HeldMode>,
        fit: impl Fn(
            &BlockwiseFitOptions,
            CustomFamilyJointHyperOwnedResult,
        ) -> Result<OuterObjectiveEvalResult, CustomFamilyError>,
    ) -> Result<Self, CustomFamilyError> {
        let fits = held
            .into_iter()
            .map(|HeldMode { share, options, solved }| {
                let fit = HeldFit::at(options, |options| fit(options, solved))?;
                Ok(HeldFit { share, ..fit })
            })
            .collect::<Result<_, CustomFamilyError>>()?;
        Ok(Self { cost, fits })
    }

    /// The average as one evaluation. Its mode is that of the heaviest place, where a later
    /// evaluation starts.
    pub(crate) fn evaluation(&self) -> OuterObjectiveEvalResult {
        let Self { cost, ref fits } = *self;
        let heaviest = fits
            .iter()
            .max_by(|left, right| left.share.total_cmp(&right.share))
            .expect("an average has places");
        let width = heaviest.evaluation.gradient.len();
        let mut gradient = Array1::<f64>::zeros(width);
        let mut components = [0.0; 4];
        for HeldFit { share, evaluation, .. } in fits {
            gradient.scaled_add(*share, &evaluation.gradient);
            for (sum, part) in components.iter_mut().zip(evaluation.criterion_components) {
                *sum += share * part;
            }
        }
        // What the integral over the places adds is a volume, as `½log|H|` is.
        components[1] += cost - components.iter().sum::<f64>();
        let mut outer_hessian = Some(Array2::<f64>::zeros((width, width)));
        for HeldFit { share, evaluation, .. } in fits {
            let own = evaluation.outer_hessian.as_ref();
            outer_hessian = outer_hessian.zip(own).map(|(mut sum, own)| {
                sum.scaled_add(*share, own);
                let away = &evaluation.gradient - &gradient;
                for (mut row, &part) in sum.rows_mut().into_iter().zip(&away) {
                    row.scaled_add(-share * part, &away);
                }
                sum
            });
        }
        if certificate_parts_capture_enabled() {
            republish_certificate_evidence(&evidence_of(fits, cost).unwrap_or_default());
        }
        OuterObjectiveEvalResult {
            objective: cost,
            criterion_components: components,
            gradient,
            outer_hessian,
            ext_mode_response_cols: None,
            psi_scores: None,
            incumbent_mode_excess: None,
            ..heaviest.evaluation.clone()
        }
    }

    pub(crate) fn into_modes(self) -> Vec<HeldMode> {
        self.fits
            .into_iter()
            .map(|HeldFit { share, options, evaluation, .. }| HeldMode {
                share,
                options,
                solved: outer_eval_result_into_joint_hyper_owned_result(evaluation),
            })
            .collect()
    }
}

impl OuterCriterion<'_> {
    /// The posterior at `rho` averaged along `line`, as the mean and the covariance a fit is
    /// assembled from. `objective` is the criterion that the fit reports.
    pub(crate) fn posterior_along<F: CustomFamily + Clone + Send + Sync + 'static>(
        &self,
        family: &F,
        line: &ModeLine,
        rho: &Array1<f64>,
        start: &BlockwiseInnerResult,
        objective: f64,
    ) -> Result<CustomFamilyOwnedMode, CustomFamilyError> {
        let family = self.layout.family_at(family, rho)?;
        let strengths = expand_labeled_log_lambdas(rho, self.layout)?;
        let mut specs = self.specs.to_vec();
        let own_strengths = split_log_lambdas(&strengths, &self.layout.penalty_counts)?;
        for (spec, own) in specs.iter_mut().zip(own_strengths) {
            spec.initial_log_lambdas = own;
        }
        let options = labeled_options_for_rho(self.options, self.specs, self.layout, rho)?;
        let parameters = self.layout.parameters_of(rho);
        // The scores of the family's own parameters come with a gradient.
        let mode =
            if parameters.is_empty() { EvalMode::ValueOnly } else { EvalMode::ValueAndGradient };
        let parameters = CustomFamilyHyperLayout::of_the_family(specs.len(), parameters)?;
        let point = JointPoint::new(&*family, &specs, &options, &strengths, Arc::new(parameters))?;
        let start = constrained_warm_start_from_inner(&strengths, start);
        let places = line.average(&point, Some(&start), mode)?.into_modes();
        let joint = options.joint_penalties.as_deref();
        average_of_held_modes(&*family, &specs, joint, places, objective)
    }
}
