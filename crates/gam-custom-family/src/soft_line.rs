//! The criterion where one inner solution misrepresents the fit: an average over its softest
//! direction.
//!
//! The Laplace criterion `F(β̂) + ½log|H|` falls without bound where two inner solutions meet and
//! the softest curvature of `H` vanishes, and it jumps where the lower of the two changes. For any
//! direction `v` and strength `τ`,
//!
//! `e^{−F(β)} = ∫ √(τ/2π)·exp(−F(β) − ½τ(vᵀβ − c)²) dc`,
//!
//! so the marginal likelihood is an average over the places `c` of ordinary fits, each held near
//! its place by one more penalty. A held fit has a curvature of at least about `τ` along `v`, and
//! its own Laplace criterion `V(c)` is sound. The criterion is `T = −ln ∫ e^{−V} dc − ½ln(τ/2π)`,
//! in the convention of `V`.
//!
//! # Derivatives
//! With weights `w ∝ e^{−V}`, `T_i = E[V_i]` and `T_ij = E[V_ij] − Cov(V_i, V_j)`. They belong to
//! one function only while `v` and `τ` stay the same, so a search holds them from start to end
//! ([`gam_problem::SearchedLine`]).
//!
//! # Price
//! An average costs a fit at each of its places. Whether it is worth them is read from values of
//! the objective alone, along the path on which the other coefficients follow `vᵀβ`: where the
//! Laplace criterion is within the resolution of the criterion there, it stays.

use crate::*;
use gam_solve::estimate::outer_eval_capture::{
    CertificateEvidence, QuadratureCharge, peek_certificate_evidence, record_certificate_quadrature,
    republish_certificate_evidence,
};
use gam_solve::line_average::{Line, LineError, LinePoint, average_over_line};

/// The criterion at one point of the outer search, with the derivatives that were asked for.
#[derive(Clone, Debug)]
pub(crate) struct Criterion {
    pub(crate) cost: f64,
    /// The parts of `cost`, in the order of the evaluator's own.
    pub(crate) components: [f64; 4],
    pub(crate) gradient: Array1<f64>,
    pub(crate) hessian: Option<Array2<f64>>,
    /// Kept rank of the log-determinant. Fits with different ranks price different criteria.
    pub(crate) rank: Option<usize>,
}

/// A fit held at one place.
pub(crate) struct HeldFit<S> {
    pub(crate) criterion: Criterion,
    pub(crate) coefficients: Array1<f64>,
    /// What the fit at the next place starts from.
    pub(crate) start: S,
}

/// The average of the fits held along a line.
pub(crate) struct Averaged<S> {
    pub(crate) criterion: Criterion,
    /// The mean of the coefficients.
    pub(crate) coefficients: Array1<f64>,
    /// The error of the criterion that the integration leaves.
    pub(crate) error: f64,
    pub(crate) fits: usize,
    /// The start of the fit with the largest weight.
    pub(crate) heaviest: S,
}

/// The average over `line`, with an error of the criterion below `resolution`. `centre` and `scale`
/// say where along `vᵀβ` the fit has its weight, and `reach` holds the places of all inner
/// solutions known. A place without a fit, or fits that price different criteria, refuse the point.
pub(crate) fn average_along<S>(
    line: &SoftLine,
    centre: f64,
    scale: f64,
    reach: [f64; 2],
    resolution: f64,
    mut fit_at: impl FnMut(HeldDirection, Option<&S>) -> Result<HeldFit<S>, CustomFamilyError>,
) -> Result<Averaged<S>, CustomFamilyError> {
    let whole = Line::Whole { centre, scale, reach };
    let average = average_over_line(whole, resolution, |place, neighbour: Option<&LinePoint<HeldFit<S>>>| {
        let held = HeldDirection {
            direction: line.direction.clone(),
            strength: line.strength,
            place,
        };
        let fit = fit_at(held, neighbour.map(|point| &point.carried.start))?;
        Ok(LinePoint {
            cost: fit.criterion.cost,
            mean: Array1::from_elem(1, line.direction.dot(&fit.coefficients)),
            variance: Array1::from_elem(1, line.strength.recip()),
            carried: fit,
        })
    })
    .map_err(refused)?;

    let fits = || average.nodes.iter().map(|node| (node.weight, &node.point.carried));
    let (_, first) = fits().next().expect("an average has nodes");
    let rank = first.criterion.rank;
    if fits().any(|(_, fit)| fit.criterion.rank != rank) {
        return Err(CustomFamilyError::trial_point(
            "the fits held along the softest direction keep different ranks",
        ));
    }
    let mut components = [0.0; 4];
    let mut gradient = Array1::zeros(first.criterion.gradient.len());
    let mut coefficients = Array1::zeros(first.coefficients.len());
    for (weight, fit) in fits() {
        for (total, part) in components.iter_mut().zip(fit.criterion.components) {
            *total += weight * part;
        }
        gradient.scaled_add(weight, &fit.criterion.gradient);
        coefficients.scaled_add(weight, &fit.coefficients);
    }
    let hessian = fits()
        .map(|(weight, fit)| Some((weight, fit.criterion.hessian.as_ref()?, &fit.criterion.gradient)))
        .collect::<Option<Vec<_>>>()
        .map(|parts| {
            let mut total = Array2::zeros((gradient.len(), gradient.len()));
            for (weight, hessian, slope) in parts {
                total.scaled_add(weight, hessian);
                let away = slope - &gradient;
                for (mut row, &offset) in total.rows_mut().into_iter().zip(&away) {
                    row.scaled_add(-weight * offset, &away);
                }
            }
            total
        });
    let cost = average.cost - 0.5 * (line.strength / std::f64::consts::TAU).ln();
    components[0] += cost - components.iter().sum::<f64>();
    let count = average.nodes.len();
    let heaviest = average
        .nodes
        .into_iter()
        .max_by(|a, b| a.weight.total_cmp(&b.weight))
        .expect("an average has nodes");
    Ok(Averaged {
        criterion: Criterion { cost, components, gradient, hessian, rank },
        coefficients,
        error: average.cost_error,
        fits: count,
        heaviest: heaviest.point.carried.start,
    })
}

/// What a held fit hands to the next, and its evidence for the certificate.
struct Neighbour {
    warm_start: ConstrainedWarmStart,
    evidence: Option<CertificateEvidence>,
}

/// Replaces the Laplace criterion of `evaluation` by the average along the search's line where the
/// two differ. `options` are those `evaluation` was priced with and `roots` its penalties; `rivals`
/// are the coefficients of the other inner solutions found there. `fit` solves and prices the same
/// evaluation with other options from a start. The published mode stays the evaluation's own.
pub(crate) fn average_evaluation<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    roots: &BlockPenaltyRoots,
    rivals: &[Array1<f64>],
    evaluation: &mut OuterObjectiveEvalResult,
    mut fit: impl FnMut(
        &BlockwiseFitOptions,
        &ConstrainedWarmStart,
    ) -> Result<OuterObjectiveEvalResult, CustomFamilyError>,
) -> Result<(), CustomFamilyError> {
    let Some(search) = options.soft_line.as_deref() else {
        return Ok(());
    };
    let states = &evaluation.inner.block_states;
    let resolution = gam_solve::rho_optimizer::criterion_statistical_resolution(joint_observation_count(states))
        .ok_or_else(|| CustomFamilyError::trial_point("a criterion over no rows has no resolution"))?;
    let around = Surroundings {
        family,
        specs,
        options,
        roots,
        states,
        mode: flatten_state_betas(states, specs),
    };
    let own_start = ConstrainedWarmStart { cached_inner: None, ..evaluation.warm_start.clone() };
    let laplace = evaluation.objective;
    let mut average = |line: &SoftLine| -> Result<Option<Averaged<Neighbour>>, CustomFamilyError> {
        let started = std::time::Instant::now();
        let Some((scale, reach)) = around.worth_an_average(line, rivals, resolution)? else {
            log::debug!(
                "[soft line] the Laplace criterion {laplace:.9e} stays; {:.3}s",
                started.elapsed().as_secs_f64()
            );
            return Ok(None);
        };
        let looked = started.elapsed().as_secs_f64();
        let centre = line.direction.dot(&around.mode);
        let averaged = average_along(line, centre, scale, reach, resolution, |held, neighbour: Option<&Neighbour>| {
            let penalties = match options.joint_penalties.as_deref() {
                Some(bundle) => bundle.clone(),
                None => JointPenaltyBundle::new(Arc::default(), Vec::new(), around.mode.len())?,
            };
            let held_options = BlockwiseFitOptions {
                joint_penalties: Some(Arc::new(penalties.holding(held)?)),
                soft_line: None,
                ..options.clone()
            };
            let result = fit(&held_options, neighbour.map_or(&own_start, |next| &next.warm_start))?;
            if !result.inner_converged {
                return Err(CustomFamilyError::trial_point(
                    "a fit held along the softest direction did not converge",
                ));
            }
            let hessian = match &result.outer_hessian {
                gam_problem::HessianValue::Dense(hessian) => Some(hessian.clone()),
                gam_problem::HessianValue::Operator(operator) => {
                    Some(operator.materialize_dense().map_err(|error| {
                        CustomFamilyError::trial_point(format!("the Hessian of a held fit: {error}"))
                    })?)
                }
                gam_problem::HessianValue::Unavailable => None,
            };
            Ok(HeldFit {
                coefficients: flatten_state_betas(&result.inner.block_states, specs),
                criterion: Criterion {
                    cost: result.objective,
                    components: result.criterion_components,
                    gradient: result.gradient,
                    hessian,
                    rank: result.criterion_rank,
                },
                start: Neighbour {
                    warm_start: ConstrainedWarmStart { cached_inner: None, ..result.warm_start },
                    evidence: peek_certificate_evidence(),
                },
            })
        })?;
        log::debug!(
            "[soft line] the average {:.9e} replaces the Laplace criterion {laplace:.9e}; {} fits, \
             {looked:.3}s to decide, {:.3}s in all",
            averaged.criterion.cost,
            averaged.fits,
            started.elapsed().as_secs_f64()
        );
        Ok(Some(averaged))
    };

    let averaged = match search.current() {
        (Some(line), false) => average(&line)?,
        (Some(line), true) => {
            let before = average(&line)?;
            let line = around.softest_line(before.as_ref().map_or(&around.mode, |before| &before.coefficients))?;
            let averaged = average(&line)?;
            search.keep(line);
            averaged
        }
        (None, _) => {
            let line = around.softest_line(&around.mode)?;
            let averaged = average(&line)?;
            search.keep(line);
            averaged
        }
    };
    if let Some(Averaged { criterion, error, heaviest, .. }) = averaged {
        // The certificate reads the channels of a fit that carries the average, not those of the
        // last fit in its tail.
        if let Some(evidence) = &heaviest.evidence {
            republish_certificate_evidence(evidence);
        }
        record_certificate_quadrature(QuadratureCharge { error });
        evaluation.objective = criterion.cost;
        evaluation.criterion_components = criterion.components;
        evaluation.gradient = criterion.gradient;
        evaluation.outer_hessian = criterion
            .hessian
            .map_or(gam_problem::HessianValue::Unavailable, gam_problem::HessianValue::Dense);
        evaluation.criterion_rank = criterion.rank;
    }
    Ok(())
}

/// The penalized objective around one inner solution.
struct Surroundings<'a, F> {
    family: &'a F,
    specs: &'a [ParameterBlockSpec],
    options: &'a BlockwiseFitOptions,
    roots: &'a BlockPenaltyRoots,
    states: &'a [ParameterBlockState],
    /// The coefficients of the solution.
    mode: Array1<f64>,
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> Surroundings<'_, F> {
    fn states_at(&self, coefficients: &Array1<f64>) -> Result<Vec<ParameterBlockState>, CustomFamilyError> {
        synchronized_states_from_flat_beta(self.family, self.specs, self.states, coefficients)
    }

    /// `−ℓ + ½βᵀSβ − Φ`.
    fn objective(&self, coefficients: &Array1<f64>) -> Result<f64, CustomFamilyError> {
        let states = self.states_at(coefficients)?;
        let log_likelihood = self.family.log_likelihood_only_with_options(&states, self.options)?;
        checked_penalizedobjective(
            log_likelihood,
            self.roots.value_of_states(&states).value,
            -jeffreys_value_at(self.family, self.specs, &states)?.phi,
            "along the softest direction",
        )
    }

    /// The curvature of the data alone.
    fn data_curvature(&self, states: &[ParameterBlockState]) -> Result<Array2<f64>, CustomFamilyError> {
        exact_newton_joint_hessian_symmetrized(
            self.family,
            states,
            self.specs,
            self.mode.len(),
            "the curvature around an inner solution",
        )?
        .ok_or_else(|| CustomFamilyError::UnsupportedConfiguration {
            reason: "an average over the softest direction needs the exact joint Hessian".to_string(),
        })
    }

    /// The curvature of [`Self::objective`], from that of the data.
    fn curvature(
        &self,
        states: &[ParameterBlockState],
        mut data: Array2<f64>,
    ) -> Result<Array2<f64>, CustomFamilyError> {
        let ranges = block_param_ranges(self.specs);
        add_joint_penalty_to_matrix(
            &mut data,
            &ranges,
            self.roots.s_lambdas(),
            0.0,
            self.options.joint_penalties.as_deref(),
        );
        if let Some((_, jeffreys, completion)) =
            custom_family_outer_jeffreys_hphi(self.family, states, self.specs, &ranges)?
        {
            data += &jeffreys;
            if let Some(completion) = completion {
                data += &completion;
            }
        }
        Ok(data)
    }

    /// The line along the softest direction at `coefficients`. Its strength is ten times the
    /// steepest curvature of the data: a held fit is then well curved along the line whatever the
    /// data say, and its own spread there adds little to that of the average. The average is the same
    /// for every strength.
    fn softest_line(&self, coefficients: &Array1<f64>) -> Result<SoftLine, CustomFamilyError> {
        let spectrum = |matrix: &Array2<f64>| {
            matrix.eigh(Side::Lower).map_err(|error| {
                CustomFamilyError::trial_point(format!("the softest direction of a fit: {error}"))
            })
        };
        let states = self.states_at(coefficients)?;
        let data = self.data_curvature(&states)?;
        let steepest = spectrum(&data)?.0.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
        let (curvatures, directions) = spectrum(&self.curvature(&states, data)?)?;
        let softest = curvatures
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|(index, _)| index)
            .ok_or_else(|| CustomFamilyError::trial_point("a fit without coefficients has no softest direction"))?;
        log::debug!(
            "[soft line] the softest curvature is {:.6e}, the steepest of the data {steepest:.6e}",
            curvatures[softest]
        );
        Ok(SoftLine {
            direction: directions.column(softest).to_owned(),
            strength: 10.0 * steepest,
        })
    }

    /// Where along `line` the fit has its weight, as one deviation and the places of all inner
    /// solutions, if the average there differs from the Laplace criterion by more than
    /// `resolution`.
    fn worth_an_average(
        &self,
        line: &SoftLine,
        rivals: &[Array1<f64>],
        resolution: f64,
    ) -> Result<Option<(f64, [f64; 2])>, CustomFamilyError> {
        let states = self.states_at(&self.mode)?;
        let curvature = self.curvature(&states, self.data_curvature(&states)?)?;
        // The path on which the other coefficients are at their best for each `vᵀβ`, to second
        // order: `β̂ + t·along + ½t²·bend`. Without a minimum in every direction there is none.
        let path = curvature.cholesky(Side::Lower).ok().and_then(|factor| {
            let across = factor.solvevec(&line.direction);
            let stiffness = line.direction.dot(&across).recip();
            (stiffness.is_finite() && stiffness > 0.0).then(|| (factor, across * stiffness, stiffness))
        });
        let (along, bend, stiffness) = match path {
            None => (line.direction.clone(), Array1::zeros(self.mode.len()), None),
            Some((factor, along, stiffness)) => {
                let bend = self
                    .family
                    .exact_newton_joint_hessian_directional_derivative_with_specs(&states, self.specs, &along)?
                    .map_or_else(
                        || Array1::zeros(self.mode.len()),
                        |turn| {
                            let answer = factor.solvevec(&turn.dot(&along));
                            &along * line.direction.dot(&answer) - &answer
                        },
                    );
                (along, bend, Some(stiffness))
            }
        };
        let lowest = self.objective(&self.mode)?;
        let rise = |t: f64| {
            self.objective(&(&self.mode + &(&along * t) + &(&bend * (0.5 * t * t))))
                .map(|value| value - lowest)
        };
        let guess = stiffness.unwrap_or(line.strength).sqrt().recip();
        let deviation = one_deviation(guess, |t| rise(t).unwrap_or(f64::NAN)).unwrap_or(guess);

        let centre = line.direction.dot(&self.mode);
        let mut reach = [centre; 2];
        for rival in rivals {
            let place = line.direction.dot(rival);
            reach = [reach[0].min(place), reach[1].max(place)];
        }
        let alone = reach[1] - reach[0] <= resolution * deviation;
        if let Some(stiffness) = stiffness.filter(|_| alone) {
            // A path that leaves the domain of the objective decides nothing.
            match correction_along(stiffness, deviation, [0.0; 2], resolution, rise) {
                Ok(correction) => {
                    log::debug!("[soft line] the Laplace criterion is off by {correction:.3e} along the line");
                    if correction.abs() <= resolution {
                        return Ok(None);
                    }
                }
                Err(error) => log::debug!("[soft line] no verdict from the objective alone: {error}"),
            }
        }
        // A held fit is spread along the line by its own quadratic too.
        Ok(Some((deviation.hypot(line.strength.sqrt().recip()), reach)))
    }
}

/// Whether the end of a search stands where a new line moved the criterion by `change`
/// ([`gam_problem::SearchedLine::settles`]), for a criterion over `rows` rows.
pub fn end_of_search_stands(line: &gam_problem::SearchedLine, change: f64, rows: usize) -> bool {
    let tolerance = gam_solve::rho_optimizer::criterion_statistical_resolution(rows).unwrap_or(0.0);
    let stands = line.settles(change, tolerance);
    log::debug!(
        "[soft line] a new line moves the criterion at the end of the search by {change:.3e} \
         (tolerance {tolerance:.3e}); {}",
        if stands { "the end stands" } else { "searching again from there" }
    );
    if stands && change.abs() > tolerance {
        log::warn!(
            "the smoothing criterion at the selected point is known to {:.1e} only, not to its \
             resolution {tolerance:.1e}: its average depends on the direction taken",
            change.abs()
        );
    }
    stands
}

/// How far the Laplace criterion is off along one direction: `−ln ∫ e^{−r(t)} dt` less the value of
/// the Gaussian with the same `curvature` at 0, for the rise `r` of the objective above its value
/// at the inner solution. It needs values of the objective only, so it tells at the price of a few
/// steps of a line search whether the average is worth its fits.
pub(crate) fn correction_along(
    curvature: f64,
    scale: f64,
    reach: [f64; 2],
    resolution: f64,
    mut rise: impl FnMut(f64) -> Result<f64, CustomFamilyError>,
) -> Result<f64, CustomFamilyError> {
    let line = Line::Whole { centre: 0.0, scale, reach };
    let average = average_over_line(line, resolution, |t, _: Option<&LinePoint<()>>| {
        Ok(LinePoint {
            cost: rise(t)?,
            mean: Array1::zeros(0),
            variance: Array1::zeros(0),
            carried: (),
        })
    })
    .map_err(refused)?;
    Ok(average.cost - 0.5 * (curvature / std::f64::consts::TAU).ln())
}

/// The distance at which the objective has risen by ½ to both sides, to within a factor of two: one
/// standard deviation of a Gaussian. `None` where it never rises. A place without a value counts as
/// risen.
pub(crate) fn one_deviation(guess: f64, rise: impl Fn(f64) -> f64) -> Option<f64> {
    let risen = |distance: f64| !(rise(distance) < 0.5 || rise(-distance) < 0.5);
    let mut distance = guess;
    if risen(distance) {
        while distance > 0.0 && risen(0.5 * distance) {
            distance *= 0.5;
        }
    } else {
        while distance.is_finite() && !risen(distance) {
            distance *= 2.0;
        }
    }
    (distance > 0.0 && distance.is_finite()).then_some(distance)
}

fn refused(error: LineError<CustomFamilyError>) -> CustomFamilyError {
    match error {
        LineError::Point(error) => error,
        error => CustomFamilyError::trial_point(format!("the softest direction has no average: {error}")),
    }
}

#[cfg(test)]
#[path = "soft_line_tests.rs"]
mod soft_line_tests;
