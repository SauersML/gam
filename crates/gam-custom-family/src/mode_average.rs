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
//! ([`OuterCriterion::line_through_two_solutions`])? It is asked whether the search certified that
//! point or not. With a second solution the search goes on from there with the integral, and the
//! fit publishes the average's mean and covariance ([`average_of_held_modes`]). Without one,
//! Laplace's rule has priced the whole posterior.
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
    HOLD_OVER_DATA, Line, LineAverage, LineError, LineNode, LinePoint, average_over_line,
};

/// The line through two minima of one objective.
#[derive(Clone, Debug)]
pub(crate) struct ModeLine {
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

/// The fit held at one place, with what it told a listening certificate.
struct Place {
    evaluation: OuterObjectiveEvalResult,
    evidence: Option<CertificateEvidence>,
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

    /// The fits held at the places of the line, with their shares. `fit` solves and prices one from
    /// a start; the first starts from `start` and every other from its neighbour.
    fn places(
        &self,
        rho: &Array1<f64>,
        start: Option<&ConstrainedWarmStart>,
        fit: impl Fn(
            HeldDirection,
            Option<&ConstrainedWarmStart>,
        ) -> Result<OuterObjectiveEvalResult, CustomFamilyError>,
    ) -> Result<LineAverage<Place>, CustomFamilyError> {
        let listened = certificate_parts_capture_enabled();
        let own_share = 0.5 * (self.strength / std::f64::consts::TAU).ln();
        average_over_line(self.line, self.resolution, |place, next: Option<&LinePoint<Place>>| {
            let neighbour = next
                .map(|next| constrained_warm_start_from_inner(rho, &next.carried.evaluation.inner));
            if listened {
                republish_certificate_evidence(&CertificateEvidence::default());
            }
            let hold = HeldDirection {
                direction: self.direction.clone(),
                strength: self.strength,
                place,
            };
            let mut evaluation = fit(hold, neighbour.as_ref().or(start))?;
            evaluation.inner.joint_workspace = None;
            evaluation.inner.cone_normalizer = None;
            Ok(LinePoint {
                cost: evaluation.objective - own_share,
                mean: Array1::zeros(0),
                variance: Array1::zeros(0),
                carried: Place { evaluation, evidence: peek_certificate_evidence() },
            })
        })
        .map_err(|error| match error {
            LineError::Point(error) => error,
            error => CustomFamilyError::trial_point(format!(
                "the average over two solutions of the coefficients: {error}"
            )),
        })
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
fn evidence_of(nodes: &[LineNode<Place>], cost: f64) -> Option<CertificateEvidence> {
    let places = nodes
        .iter()
        .map(|node| Some((node.weight, node.point.carried.evidence.as_ref()?)))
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

/// The average as one evaluation. Its mode is that of the heaviest place, where a later evaluation
/// starts.
fn averaged(average: LineAverage<Place>) -> OuterObjectiveEvalResult {
    let LineAverage { cost, nodes, .. } = average;
    let width = nodes[0].point.carried.evaluation.gradient.len();
    let mut gradient = Array1::<f64>::zeros(width);
    let mut components = [0.0; 4];
    for node in &nodes {
        let evaluation = &node.point.carried.evaluation;
        gradient.scaled_add(node.weight, &evaluation.gradient);
        for (sum, part) in components.iter_mut().zip(evaluation.criterion_components) {
            *sum += node.weight * part;
        }
    }
    // What the integral over the places adds is a volume, as `½log|H|` is.
    components[1] += cost - components.iter().sum::<f64>();
    let mut outer_hessian = Some(Array2::<f64>::zeros((width, width)));
    for node in &nodes {
        let evaluation = &node.point.carried.evaluation;
        outer_hessian = outer_hessian.zip(evaluation.outer_hessian.as_ref()).map(|(mut sum, own)| {
            sum.scaled_add(node.weight, own);
            let away = &evaluation.gradient - &gradient;
            for (mut row, &part) in sum.rows_mut().into_iter().zip(&away) {
                row.scaled_add(-node.weight * part, &away);
            }
            sum
        });
    }
    if certificate_parts_capture_enabled() {
        republish_certificate_evidence(&evidence_of(&nodes, cost).unwrap_or_default());
    }
    let heaviest = nodes
        .into_iter()
        .max_by(|left, right| left.weight.total_cmp(&right.weight))
        .expect("an average has places");
    OuterObjectiveEvalResult {
        objective: cost,
        criterion_components: components,
        gradient,
        outer_hessian,
        ext_mode_response_cols: None,
        psi_scores: None,
        incumbent_mode_excess: None,
        ..heaviest.point.carried.evaluation
    }
}

/// `options` with a direction held beside their joint penalties over `width` coefficients.
fn holding(
    options: &BlockwiseFitOptions,
    width: usize,
    hold: HeldDirection,
) -> Result<BlockwiseFitOptions, CustomFamilyError> {
    let bundle = match options.joint_penalties.as_deref() {
        Some(bundle) => Ok(bundle.clone()),
        None => JointPenaltyBundle::new(Arc::new(Vec::new()), Vec::new(), width),
    };
    let bundle = bundle
        .and_then(|bundle| bundle.holding(hold))
        .map_err(CustomFamilyError::trial_point)?;
    Ok(BlockwiseFitOptions { joint_penalties: Some(Arc::new(bundle)), ..options.clone() })
}

impl OuterCriterion<'_> {
    fn width(&self) -> usize {
        self.specs.iter().map(|spec| spec.design.ncols()).sum()
    }

    /// The criterion at `rho` averaged over the places of `line`.
    pub(crate) fn along<F: CustomFamily + Clone + Send + Sync + 'static>(
        &self,
        family: &F,
        line: &ModeLine,
        rho: &Array1<f64>,
        start: Option<&ConstrainedWarmStart>,
        eval_mode: EvalMode,
    ) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
        let average = self.held_along(family, line, rho, start, eval_mode)?;
        log::debug!(
            "[mode average] rho={rho:.6e}: criterion {:.6e} over {} places",
            average.cost,
            average.nodes.len(),
        );
        Ok(averaged(average))
    }

    /// `line` with a hold that is stiff against the objective at every place that counts, and not
    /// only at the two solutions: next to a fold the objective hardly bends at them.
    fn settled<F: CustomFamily + Clone + Send + Sync + 'static>(
        &self,
        family: &F,
        mut line: ModeLine,
        joint: Option<&JointPenaltyBundle>,
        rho: &Array1<f64>,
        start: &ConstrainedWarmStart,
    ) -> Result<ModeLine, CustomFamilyError> {
        loop {
            let average = self.held_along(family, &line, rho, Some(start), EvalMode::ValueOnly)?;
            let mut steepest = 0.0_f64;
            for node in average.nodes.iter().filter(|node| node.weight > line.resolution) {
                let mode = &node.point.carried.evaluation.inner;
                let pull = curvature_along(self.specs, joint, mode, &line.way)?;
                steepest = steepest.max(line.way.dot(&pull));
            }
            // Half as stiff as asked for is stiff enough, so this ends.
            if HOLD_OVER_DATA * steepest <= 2.0 * line.strength {
                return Ok(line);
            }
            line.hold_against(steepest);
        }
    }

    fn held_along<F: CustomFamily + Clone + Send + Sync + 'static>(
        &self,
        family: &F,
        line: &ModeLine,
        rho: &Array1<f64>,
        start: Option<&ConstrainedWarmStart>,
        eval_mode: EvalMode,
    ) -> Result<LineAverage<Place>, CustomFamilyError> {
        line.places(rho, start, |hold, start| {
            let options = holding(self.options, self.width(), hold)?;
            let inner =
                certified_labeled_mode(family, self.specs, &options, self.layout, rho, start)?;
            outerobjective_from_coefficient_mode_labeled(
                family,
                self.specs,
                &options,
                self.layout,
                rho,
                self.rho_prior,
                inner,
                eval_mode,
            )
        })
    }

    /// The posterior at `rho` averaged over the places of `line`, as the mean and the covariance a
    /// fit is assembled from. `objective` is the criterion that the fit reports.
    pub(crate) fn posterior_along<F: CustomFamily + Clone + Send + Sync + 'static>(
        &self,
        family: &F,
        line: &ModeLine,
        rho: &Array1<f64>,
        start: &BlockwiseInnerResult,
        objective: f64,
    ) -> Result<CustomFamilyOwnedMode, CustomFamilyError> {
        let here = self.layout.family_at(family, rho)?;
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
        let start = constrained_warm_start_from_inner(rho, start);
        let average = line.places(rho, Some(&start), |hold, start| {
            let held = holding(self.options, self.width(), hold.clone())?;
            let inner = certified_labeled_mode(family, self.specs, &held, self.layout, rho, start)?;
            evaluate_custom_family_hyper_from_coefficient_mode(
                &*here,
                &specs,
                &holding(&options, self.width(), hold)?,
                &self.layout.penalty_counts,
                &strengths,
                parameters.clone(),
                inner,
                mode,
            )
        })?;
        let places = average
            .nodes
            .into_iter()
            .map(|node| {
                let hold = HeldDirection {
                    direction: line.direction.clone(),
                    strength: line.strength,
                    place: node.place,
                };
                Ok(HeldMode {
                    share: node.weight,
                    options: holding(&options, self.width(), hold)?,
                    solved: outer_eval_result_into_joint_hyper_owned_result(
                        node.point.carried.evaluation,
                    ),
                })
            })
            .collect::<Result<Vec<_>, CustomFamilyError>>()?;
        average_of_held_modes(&*here, &specs, options.joint_penalties.as_deref(), places, objective)
    }

    /// The line through the solution with the most mass at `rho` and the second one, with that
    /// first solution. `None` where no second one is found, or where it doesn't count: its mass
    /// changes the criterion by less than the data resolve, and its objective is not the lower one.
    /// With the lower objective it is what [`evaluate_lowest_mode`] prices once it finds it.
    ///
    /// The solutions are those that `starts` lead to, and one more past the saddle next to the
    /// first ([`InnerModeFold::saddle_crossing_displacement`]), where the density at that saddle
    /// still counts. A start that leads to no solution names none.
    pub(crate) fn line_through_two_solutions<F: CustomFamily + Clone + Send + Sync + 'static>(
        &self,
        family: &F,
        rho: &Array1<f64>,
        starts: &[Option<&ConstrainedWarmStart>],
    ) -> Result<Option<(ModeLine, ConstrainedWarmStart)>, CustomFamilyError> {
        let Some(resolution) = gam_solve::rho_optimizer::criterion_statistical_resolution(
            criterion_observation_count(self.specs),
        ) else {
            return Ok(None);
        };
        let options = labeled_options_for_rho(self.options, self.specs, self.layout, rho)?;
        let line = |first: &OuterObjectiveEvalResult, second: &BlockwiseInnerResult| {
            let joint = options.joint_penalties.as_deref();
            ModeLine::through(self.specs, joint, [&first.inner, second], resolution)
        };
        let mut solutions: Vec<OuterObjectiveEvalResult> = Vec::new();
        let solve = |start: Option<&ConstrainedWarmStart>,
                         solutions: &mut Vec<OuterObjectiveEvalResult>|
         -> Result<(), CustomFamilyError> {
            let inner =
                certified_labeled_mode(family, self.specs, self.options, self.layout, rho, start);
            let Ok(inner) = inner else { return Ok(()) };
            for known in solutions.iter() {
                if line(known, &inner)?.is_none() {
                    return Ok(());
                }
            }
            let priced = outerobjective_from_coefficient_mode_labeled(
                family,
                self.specs,
                self.options,
                self.layout,
                rho,
                self.rho_prior,
                inner,
                EvalMode::ValueOnly,
            );
            solutions.extend(priced);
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
                .then(|| start_past_the_saddle(rho, first))
                .flatten()
        });
        if let Some(start) = &past_the_saddle {
            solve(Some(start), &mut solutions)?;
        }
        let [first, second, ..] = &solutions[..] else {
            return Ok(None);
        };
        log::debug!(
            "[mode average] rho={rho:.6e}: {} solutions, the first two at {:.6e} and {:.6e}",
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
        let start = constrained_warm_start_from_inner(rho, &first.inner);
        let joint = options.joint_penalties.as_deref();
        Ok(Some((self.settled(family, line, joint, rho, &start)?, start)))
    }
}
