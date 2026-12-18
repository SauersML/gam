//! The criterion of a posterior as an average along a line: one with two solutions, or one that the
//! data leave open along one direction.
//!
//! # Two solutions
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
//! # A sum that the data leave open
//! For a sum `s = vᵀβ > 0` whose density is far from normal the hold is in proportion to its place,
//! `h_c(β) = ½κ(s/c − 1)²`. Over `u = ln c`,
//!
//! `∫ e^{−h_c(β)} du = ∫ e^{−κ(z−1)²/2} dz/z = √(2π/κ)·(1 + O(1/κ))`
//!
//! whatever `β` is, so the same average holds with the weight `√(κ/2π)`. The places are even steps of
//! `x` in `c = a·ln(1 + eˣ)`: even steps of `s` where it is large and of `ln s` towards zero, where
//! the density dies out as a power of `s`. `a` is a part of the standard deviation of `s`
//! ([`JointPoint::line_over_a_sum`]).
//!
//! # Which fits
//! Every search over an objective that may have several minima ends with one question: does the
//! posterior at its last point have a second solution that counts
//! ([`ModeLine::through_two_solutions`])? It is asked whether the search certified that point or
//! not. With a second solution the search goes on from there with the integral, and the fit
//! publishes the average's mean and covariance ([`average_of_held_modes`]). Without one, Laplace's
//! rule has priced the whole posterior. A search that averages over a sum from its start is not
//! asked for a second solution in another direction.
//!
//! Of three or more solutions the line passes the two with the most mass. The others count as far
//! as the held fits meet them.
use super::*;
use gam_math::special::softplus;
use gam_problem::{HeldDirection, JointPenaltyBundle};
use gam_solve::estimate::outer_eval_capture::{
    CertificateCriterion, CertificateEvidence, InnerFactorCondition, InnerResidualCharge,
    QuadratureCharge, RhoGradientParts, certificate_parts_capture_enabled,
    republish_certificate_evidence, with_own_certificate_evidence,
};
use gam_solve::line_average::{
    HOLD_OVER_DATA, Line, LineError, LinePoint, average_over_line,
};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// The first step along a sum, in its standard deviations. Longer ones are mostly halved, and
/// shorter ones only cost fits.
const STEP: f64 = 0.7;

/// How a fit is held at a place `x` of a line.
#[derive(Clone, Copy, Debug)]
enum Hold {
    /// `½τ(vᵀβ − x)²` with this `τ`.
    Constant(f64),
    /// `½κ(vᵀβ/c − 1)²` at `c = unit·ln(1 + eˣ)`, with `κ` the `stiffness`.
    InProportion { stiffness: f64, unit: f64 },
}

impl Hold {
    /// The strength of the hold at `x`, the size it holds `vᵀβ` at, and the log of the weight that
    /// the fit there has per unit of `x`.
    fn at(self, x: f64) -> [f64; 3] {
        let half_log = |strength: f64| 0.5 * (strength / std::f64::consts::TAU).ln();
        match self {
            Self::Constant(strength) => [strength, x, half_log(strength)],
            Self::InProportion { stiffness, unit } => {
                let size = unit * softplus(x);
                // `du/dx` for `u = ln c`.
                let stretch = -softplus(-x) - softplus(x).ln();
                [stiffness / (size * size), size, half_log(stiffness) + stretch]
            }
        }
    }

    /// What the average is over.
    fn over(self) -> &'static str {
        match self {
            Self::Constant(_) => "two solutions of the coefficients",
            Self::InProportion { .. } => "a sum of coefficients that the data leave open",
        }
    }
}

/// The line that a criterion is averaged along: through two minima of one objective, or over a sum
/// of the coefficients.
#[derive(Clone, Debug)]
pub struct ModeLine {
    /// `v`. With `d` the way from the first minimum to the second, `vᵀd = 1`.
    direction: Array1<f64>,
    hold: Hold,
    line: Line,
    /// The largest error of the average, in log density.
    resolution: f64,
}

/// The fit held at one place, with its share of the average and what it told a listening
/// certificate.
struct HeldFit {
    place: f64,
    share: f64,
    /// The options that hold it there.
    options: BlockwiseFitOptions,
    evaluation: OuterObjectiveEvalResult,
    evidence: Option<CertificateEvidence>,
}

impl HeldFit {
    /// `listening` says whether a certificate waits for the average.
    fn at(
        place: f64,
        options: BlockwiseFitOptions,
        listening: bool,
        fit: impl FnOnce(&BlockwiseFitOptions) -> Result<OuterObjectiveEvalResult, CustomFamilyError>,
    ) -> Result<Self, CustomFamilyError> {
        let (evaluation, evidence) = with_own_certificate_evidence(listening, || fit(&options));
        let mut evaluation = evaluation?;
        evaluation.inner.joint_workspace = None;
        evaluation.inner.cone_normalizer = None;
        Ok(Self { place, share: 0.0, options, evaluation, evidence })
    }
}

/// `work` on each of `items`, side by side where no parallel work encloses this.
fn side_by_side<T: Send, R: Send>(items: Vec<T>, work: impl Fn(T) -> R + Send + Sync) -> Vec<R> {
    if gam_runtime::parallel::at_top_level() {
        gam_runtime::parallel::fan_out(|| items.into_par_iter().map(work).collect())
    } else {
        items.into_iter().map(work).collect()
    }
}

/// The fits held at the places of a line, and the criterion `cost` of their average.
pub(crate) struct HeldFits {
    cost: f64,
    fits: Vec<HeldFit>,
}

impl ModeLine {
    /// The line through two minima, and the way from the first to the second. `None` where the two
    /// are one minimum: closer together than `resolution` posterior standard deviations.
    ///
    /// With `H` the mean of the two curvatures, `v` is proportional to `H·d`. The minima held at
    /// the places of the line then lie on the straight way where `f` is quadratic, and near it
    /// elsewhere.
    fn through(
        specs: &[ParameterBlockSpec],
        joint: Option<&JointPenaltyBundle>,
        minima: [&BlockwiseInnerResult; 2],
        resolution: f64,
    ) -> Result<Option<(Self, Array1<f64>)>, CustomFamilyError> {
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
        let bends = pulls.each_ref().map(|pull| way.dot(pull));
        let line = Line::Between {
            places: [start, start + 1.0],
            // A solution as wide as the way to the other one, or on the face of a bound and level
            // along the way, has no width of its own.
            widths: bends.map(|bend| bend.sqrt().recip().min(1.0)),
        };
        let hold = Hold::Constant(HOLD_OVER_DATA * bends[0].max(bends[1]));
        Ok(Some((Self { direction, hold, line, resolution }, way)))
    }

    /// The criterion at `point` in `eval_mode` as the average along the line.
    ///
    /// The places that `start` comes with are fitted first, side by side and each from its own
    /// coefficients. Every other one starts from its neighbour's mode, the first from `start` itself,
    /// and so does a place whose own coefficients lead to no mode here.
    pub(crate) fn average<P: SearchPoint + Sync>(
        &self,
        point: &P,
        start: Option<&ConstrainedWarmStart>,
        eval_mode: EvalMode,
    ) -> Result<HeldFits, CustomFamilyError> {
        let listening = certificate_parts_capture_enabled();
        let fit_at = |place: f64, start: Option<&ConstrainedWarmStart>| {
            HeldFit::at(place, self.holding(point, place)?, listening, |options| {
                point.price(options, point.certified_mode(options, start)?, eval_mode)
            })
        };
        let own = start.map_or_else(Vec::new, |start| start.along.iter().collect());
        let known = side_by_side(own, |(place, block_beta)| {
            let start = ConstrainedWarmStart {
                rho: point.rho().clone(),
                block_beta: block_beta.clone(),
                agreement: None,
                along: Vec::new(),
            };
            fit_at(*place, Some(&start)).ok().map(|fit| (place.to_bits(), fit))
        });
        let mut known: BTreeMap<u64, HeldFit> = known.into_iter().flatten().collect();
        let average = average_over_line(
            self.line,
            self.resolution,
            |place, next: Option<&LinePoint<HeldFit>>| {
                let fit = match known.remove(&place.to_bits()) {
                    Some(fit) => fit,
                    None => {
                        let neighbour = next.map(|next| {
                            let mode = &next.carried.evaluation.inner;
                            constrained_warm_start_from_inner(point.rho(), mode)
                        });
                        fit_at(place, neighbour.as_ref().or(start))?
                    }
                };
                let [.., own_share] = self.hold.at(place);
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
                "the average over {}: {error}",
                self.hold.over(),
            )),
        })?;
        log::debug!(
            "[average over {}] rho={:.6e}: criterion {:.6e} over {} places",
            self.hold.over(),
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
            None => JointPenaltyBundle::new(Arc::new(Vec::new()), Vec::new(), self.direction.len()),
        };
        let [strength, place, _] = self.hold.at(place);
        let hold = HeldDirection { direction: self.direction.clone(), strength, place };
        let bundle = bundle
            .and_then(|bundle| bundle.holding(hold))
            .map_err(CustomFamilyError::trial_point)?;
        Ok(BlockwiseFitOptions { joint_penalties: Some(Arc::new(bundle)), ..options.clone() })
    }

    /// The line with a hold that is stiff against the objective at every place that counts, and not
    /// only at the two solutions: next to a fold the objective hardly bends at them. `way` leads from
    /// the first to the second.
    fn settled<P: SearchPoint + Sync>(
        mut self,
        way: &Array1<f64>,
        point: &P,
        start: &ConstrainedWarmStart,
    ) -> Result<Self, CustomFamilyError> {
        let joint = point.options().joint_penalties.as_deref();
        loop {
            let average = self.average(point, Some(start), EvalMode::ValueOnly)?;
            let mut steepest = 0.0_f64;
            for fit in average.fits.iter().filter(|fit| fit.share > self.resolution) {
                let pull =
                    curvature_along(point.specs(), joint, &fit.evaluation.inner, way)?;
                steepest = steepest.max(way.dot(&pull));
            }
            // Half as stiff as asked for is stiff enough, so this ends.
            let [strength, ..] = self.hold.at(0.0);
            if HOLD_OVER_DATA * steepest <= 2.0 * strength {
                return Ok(self);
            }
            self.hold = Hold::Constant(HOLD_OVER_DATA * steepest);
        }
    }

    /// The line over `vᵀβ > 0`, with `v` the `direction`, for a sum with the mean and the standard
    /// deviation `around`.
    fn around(
        direction: &Array1<f64>,
        stiffness: f64,
        around: [f64; 2],
        resolution: f64,
    ) -> Self {
        let [mean, spread] = around;
        let unit = STEP * spread;
        // `ln(1 + eˣ) = mean/unit`.
        let steps = mean / unit;
        let centre = steps + (-(-steps).exp_m1()).ln();
        Self {
            direction: direction.clone(),
            hold: Hold::InProportion { stiffness, unit },
            line: Line::Whole { centre, scale: 1.0, reach: [centre; 2] },
            resolution,
        }
    }

    /// See [`JointPoint::line_over_a_sum`].
    pub(crate) fn over_a_sum<P: SearchPoint + Sync>(
        point: &P,
        direction: &Array1<f64>,
        stiffness: f64,
        guess: [f64; 2],
    ) -> Result<Self, CustomFamilyError> {
        // The error is read off the sum over every second place. The sum over all of them has at most
        // about its square, which is what the data resolve.
        let resolution =
            gam_solve::rho_optimizer::criterion_statistical_resolution(point.observations())
                .ok_or_else(|| {
                    CustomFamilyError::trial_point("an average over no observations".to_string())
                })?
                .sqrt();
        let first = Self::around(direction, stiffness, guess, resolution)
            .average(point, None, EvalMode::ValueOnly)?;
        let sizes: Vec<[f64; 2]> = first
            .fits
            .iter()
            .map(|fit| {
                let beta = flatten_state_betas(&fit.evaluation.inner.block_states, point.specs());
                [fit.share, direction.dot(&beta)]
            })
            .collect();
        let mean: f64 = sizes.iter().map(|[share, size]| share * size).sum();
        let square: f64 = sizes.iter().map(|[share, size]| share * (size - mean).powi(2)).sum();
        let spread = square.sqrt();
        let line = Self::around(direction, stiffness, [mean, spread], resolution);
        log::debug!("[average over {}] it is {mean:.3e} ± {spread:.3e}", line.hold.over());
        Ok(line)
    }

    /// The line through the solution with the most mass at `point` and the second one, with that
    /// first solution. `None` where no second one is found, or where it doesn't count: its mass
    /// changes the criterion by less than the data resolve, and its objective is not the lower one.
    /// With the lower objective it is what [`evaluate_lowest_mode`] prices once it finds it.
    ///
    /// The solutions are those that `starts` lead to, and one more past the saddle next to the
    /// first ([`InnerModeFold::saddle_crossing_displacement`]), where the density at that saddle
    /// still counts. A start that leads to no solution names none.
    pub(crate) fn through_two_solutions<P: SearchPoint + Sync>(
        point: &P,
        starts: &[Option<&ConstrainedWarmStart>],
    ) -> Result<Option<(Self, ConstrainedWarmStart)>, CustomFamilyError> {
        let joint = point.options().joint_penalties.as_deref();
        let resolution = gam_solve::rho_optimizer::criterion_statistical_resolution(
            point.observations(),
        );
        let Some(resolution) = resolution.filter(|_| point.may_have_several_modes()) else {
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
        let Some((line, way)) = line(first, &second.inner)? else {
            return Ok(None);
        };
        log::info!(
            "[OUTER] custom family: the coefficients have two solutions that count at rho={:.4}; \
             the criterion goes on as the average over both",
            point.rho(),
        );
        let start = constrained_warm_start_from_inner(point.rho(), &first.inner);
        Ok(Some((line.settled(&way, point, &start)?, start)))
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
    let ranges = block_param_ranges(specs);
    let penalties = mode.penalties.s_lambdas();
    add_joint_penalty_to_matrix(&mut precision, &ranges, penalties, joint);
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
        ) -> Result<OuterObjectiveEvalResult, CustomFamilyError>
        + Send
        + Sync,
    ) -> Result<Self, CustomFamilyError> {
        let listening = certificate_parts_capture_enabled();
        let fits = side_by_side(held, |HeldMode { place, share, options, solved }| {
            let fit = HeldFit::at(place, options, listening, |options| fit(options, solved))?;
            Ok(HeldFit { share, ..fit })
        });
        let fits = fits.into_iter().collect::<Result<_, CustomFamilyError>>()?;
        Ok(Self { cost, fits })
    }

    /// The average as one evaluation. Its mode is that of the heaviest place. A later evaluation
    /// starts there, with the coefficients of every place.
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
            warm_start: ConstrainedWarmStart {
                along: fits
                    .iter()
                    .map(|fit| (fit.place, fit.evaluation.warm_start.block_beta.clone()))
                    .collect(),
                ..heaviest.evaluation.warm_start.clone()
            },
            ..heaviest.evaluation.clone()
        }
    }

    pub(crate) fn into_modes(self) -> Vec<HeldMode> {
        self.fits
            .into_iter()
            .map(|HeldFit { place, share, options, evaluation, .. }| HeldMode {
                place,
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
        let point = self.at(family, rho)?.spread;
        let mut specs = self.specs.to_vec();
        let strengths = split_log_lambdas(point.rho(), &self.layout.penalty_counts)?;
        for (spec, own) in specs.iter_mut().zip(strengths) {
            spec.initial_log_lambdas = own;
        }
        // The scores of the family's own parameters come with a gradient.
        let mode = if self.layout.family_parameters == 0 {
            EvalMode::ValueOnly
        } else {
            EvalMode::ValueAndGradient
        };
        let start = constrained_warm_start_from_inner(point.rho(), start);
        let places = line.average(&point, Some(&start), mode)?.into_modes();
        let joint = point.options().joint_penalties.as_deref();
        average_of_held_modes(&*point.family, &specs, joint, places, objective)
    }
}
