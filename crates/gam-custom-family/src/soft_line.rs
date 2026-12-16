//! The criterion where one inner solution misrepresents the fit: an integral over its softest
//! direction.
//!
//! The Laplace criterion `f(β̂) + ½log|H|` falls without bound where two inner solutions meet and
//! the softest curvature of `H` vanishes, and it jumps where the deepest of them changes. So one
//! direction is integrated exactly. Along a line `c = wᵀβ`, let `f(c)` be the least objective of the
//! fits with that `c`, and `L(c)` half the log-determinant of their other directions. Then
//!
//! `T = −ln ∫ e^{−f − L + b f′} dc` with `b = E[L f′] / E[f′²]` under `e^{−f}`.
//!
//! A fit is held at its place by a stiff penalty `½τ(wᵀβ − c)²`; `τ` drops out of `T`, and
//! `f′ = τ(c − wᵀβ)`.
//!
//! # Why the shift
//! The marginal likelihood is `−ln ∫ e^{−f−L−e} dc` with the Laplace error `e` of the held fits,
//! which is not known. Within one solution `L` has a slope and moves the density `e^{−f}` aside.
//! For `m` other directions that adds a term of the size `m²` over the information, and `e` adds
//! another; they cancel in part, for counts in whole. So the one without the other would take an
//! ordinary fit farther from its marginal likelihood than Laplace. To first order `e^{b f′}` moves
//! the density back by `b`, which is the slope of `L` over the curvature of `f`. What `L` differs
//! by between two solutions stays, and decides their shares. Not all of it does, as `b` is one
//! number for both: in small models with an `L` that differed by 7, `T` was up to 0.6 off.
//!
//! # Derivatives
//! Under the density `q` of `T`, with `U = f + L − b f′`, `T_i = E[U_i]` and
//! `T_ij = E[U_ij] − Cov(U_i, U_j)`. `b` has derivatives of its own, from the averages under
//! `e^{−f}`. `f′_i` comes with each fit ([`AlongLine`]). `f′_ij` does not: it is the slope of `f_ij`
//! along the line, so an average of it is one of `f_ij` by integration by parts. That needs an
//! `f_ij` without jumps: where an inequality row becomes active within the line, the gradient is
//! still that of `T` and the Hessian isn't. All of them belong to one function only while `w` and
//! `τ` stay the same, so a search holds them from start to end.
//!
//! # When
//! Most fits have one well-curved solution, and there Laplace is as good. So a search runs on Laplace
//! first, and only its end is priced along a line. If that criterion could still fall there by more
//! than it resolves, a search goes on from there along the line ([`next_search`]).

use crate::*;
use gam_solve::estimate::outer_eval_capture::{
    CertificateEvidence, QuadratureCharge, peek_certificate_evidence, record_certificate_quadrature,
    republish_certificate_evidence,
};
use gam_solve::estimate::reml::outer_eval::without_outer_bounds;
use gam_solve::line_average::{Line, LineError, LineNode, LinePoint, average_over_line};
use gam_solve::model_types::EstimationError;

/// A value at one point of the outer search, with the derivatives that were asked for.
#[derive(Clone, Debug)]
pub(crate) struct Priced {
    pub(crate) cost: f64,
    pub(crate) gradient: Array1<f64>,
    pub(crate) hessian: Option<Array2<f64>>,
}

impl Priced {
    fn of(result: &OuterObjectiveEvalResult) -> Result<Self, CustomFamilyError> {
        let hessian = match &result.outer_hessian {
            gam_problem::HessianValue::Dense(hessian) => Some(hessian.clone()),
            gam_problem::HessianValue::Operator(operator) => {
                Some(operator.materialize_dense().map_err(|error| {
                    CustomFamilyError::trial_point(format!("the Hessian of a held fit: {error}"))
                })?)
            }
            gam_problem::HessianValue::Unavailable => None,
        };
        Ok(Self {
            cost: result.objective,
            gradient: result.gradient.clone(),
            hessian,
        })
    }
}

/// A fit held at one place.
pub(crate) struct HeldFit<S> {
    /// Its objective.
    pub(crate) objective: Priced,
    /// Its Laplace criterion: the objective and the determinants.
    pub(crate) criterion: Priced,
    /// The parts of the criterion's value, in the order of the evaluator's own.
    pub(crate) components: [f64; 4],
    /// Kept rank of the log-determinant. Fits with different ranks price different criteria.
    pub(crate) rank: Option<usize>,
    pub(crate) coefficients: Array1<f64>,
    /// How the criterion moves with the place; `None` for a value alone.
    pub(crate) along: Option<AlongLine>,
    /// What the fit at the next place starts from.
    pub(crate) start: S,
}

/// The criterion along a line.
pub(crate) struct Averaged<S> {
    pub(crate) criterion: Priced,
    pub(crate) components: [f64; 4],
    pub(crate) rank: Option<usize>,
    /// The mean of the coefficients.
    pub(crate) coefficients: Array1<f64>,
    /// The error of the criterion that the integration leaves.
    pub(crate) error: f64,
    pub(crate) fits: Vec<Place<S>>,
}

/// What stays of a fit held at one place.
pub(crate) struct Place<S> {
    pub(crate) place: f64,
    pub(crate) weight: f64,
    pub(crate) objective: f64,
    pub(crate) start: S,
}

/// A held fit with `f′` at its place.
struct Held<S> {
    slope: f64,
    fit: HeldFit<S>,
}

impl<S> Held<S> {
    fn determinants(&self) -> f64 {
        self.fit.criterion.cost - self.fit.objective.cost
    }
}

/// `b`, from fits and their shares under `e^{−f}`. `E[f′]` is zero, so `L` may be taken from its mean.
fn shift_of<'a, S: 'a>(fits: impl Iterator<Item = (f64, &'a Held<S>)> + Clone) -> f64 {
    let mean: f64 = fits.clone().map(|(weight, held)| weight * held.determinants()).sum();
    let [along, square] = fits.fold([0.0; 2], |[along, square], (weight, held)| {
        [along + weight * (held.determinants() - mean) * held.slope, square + weight * held.slope.powi(2)]
    });
    if square > 0.0 { along / square } else { 0.0 }
}

/// The criterion along `line`, with an error below about `resolution`. `centre` and `scale` say
/// where along `wᵀβ` the fit has its weight, and `reach` holds the places of all inner solutions
/// known. A place without a fit, or fits that price different criteria, refuse the point.
pub(crate) fn average_along<S>(
    line: &SoftLine,
    centre: f64,
    scale: f64,
    reach: [f64; 2],
    resolution: f64,
    mut fit_at: impl FnMut(HeldDirection, Option<&S>) -> Result<HeldFit<S>, CustomFamilyError>,
) -> Result<Averaged<S>, CustomFamilyError> {
    let whole = Line::Whole { centre, scale, reach };
    let price = |place: f64, neighbour: Option<&LinePoint<Held<S>>>| {
        let held = HeldDirection {
            direction: line.direction.clone(),
            strength: line.strength,
            place,
        };
        let fit = fit_at(held, neighbour.map(|point| &point.carried.fit.start))?;
        let at = line.direction.dot(&fit.coefficients);
        Ok(LinePoint {
            cost: fit.objective.cost,
            mean: Array1::from(vec![at]),
            variance: Array1::from(vec![line.strength.recip()]),
            carried: Held { slope: line.strength * (place - at), fit },
        })
    };
    let average = average_over_line(whole, resolution, price, |points| {
        let shift = shift_of(points.iter().map(|(weight, point)| (*weight, &point.carried)));
        points.iter().map(|(_, point)| shift * point.carried.slope - point.carried.determinants()).collect()
    })
    .map_err(refused)?;

    let fits = || average.nodes.iter().map(|node| (node.weight, &node.point.carried.fit));
    let (_, first) = fits().next().expect("an average has nodes");
    let rank = first.rank;
    if fits().any(|(_, fit)| fit.rank != rank) {
        return Err(CustomFamilyError::trial_point(
            "the fits held along the softest direction keep different ranks",
        ));
    }
    let mut components = [0.0; 4];
    let mut coefficients = Array1::zeros(first.coefficients.len());
    for (weight, fit) in fits() {
        for (total, part) in components.iter_mut().zip(fit.components) {
            *total += weight * part;
        }
        coefficients.scaled_add(weight, &fit.coefficients);
    }
    let cost = average.cost - 0.5 * (line.strength / std::f64::consts::TAU).ln();
    components[0] += cost - components.iter().sum::<f64>();
    let (gradient, hessian) = derivatives_along(&average.nodes)
        .unwrap_or_else(|| (Array1::zeros(first.criterion.gradient.len()), None));
    Ok(Averaged {
        criterion: Priced { cost, gradient, hessian },
        components,
        rank,
        coefficients,
        error: average.cost_error,
        fits: average
            .nodes
            .into_iter()
            .map(|node| Place {
                place: node.place,
                weight: node.weight,
                objective: node.point.cost,
                start: node.point.carried.fit.start,
            })
            .collect(),
    })
}

/// The gradient of `T` and, where every fit has one, its Hessian; `None` where the fits are values
/// alone. In the comments `p` is the density `e^{−f}` and `q` that of `T`.
fn derivatives_along<S>(nodes: &[LineNode<Held<S>>]) -> Option<(Array1<f64>, Option<Array2<f64>>)> {
    let held = || nodes.iter().map(|node| (node.weight_by_cost, &node.point.carried));
    let shift = shift_of(held());
    let mean_determinants: f64 = held().map(|(weight, held)| weight * held.determinants()).sum();
    let width = nodes.first()?.point.carried.fit.along.as_ref()?.slopes.len();
    let over_p = |part: &dyn Fn(&Held<S>) -> Option<Array1<f64>>| -> Option<Array1<f64>> {
        let mut total = Array1::zeros(width);
        for (weight, held) in held() {
            total.scaled_add(weight, &part(held)?);
        }
        Some(total)
    };
    let mean_objective = over_p(&|held| Some(held.fit.objective.gradient.clone()))?;
    let square: f64 = held().map(|(weight, held)| weight * held.slope.powi(2)).sum();
    // The part of `L` that `b f′` leaves, about its mean, and the parts that every formula reads.
    let rest = |held: &Held<S>| held.determinants() - mean_determinants - shift * held.slope;
    let away = |held: &Held<S>| &held.fit.objective.gradient - &mean_objective;
    // `∂/∂θ_i` of `X = f′(L − b f′)` with `b` held fixed. `E_p[X] = 0` defines `b`.
    let moved = |held: &Held<S>| -> Option<Array1<f64>> {
        let slopes = &held.fit.along.as_ref()?.slopes;
        let determinants = &held.fit.criterion.gradient - &held.fit.objective.gradient;
        Some(determinants * held.slope + slopes * (rest(held) - shift * held.slope))
    };
    let shifts = over_p(&|held| Some(moved(held)? - away(held) * (held.slope * rest(held))))? / square;

    let mean_slope: f64 = nodes.iter().map(|node| node.weight * node.point.carried.slope).sum();
    let mut gradient = &shifts * -mean_slope;
    let mut mean_slopes = Array1::zeros(width);
    for node in nodes {
        let fit = &node.point.carried.fit;
        let along = fit.along.as_ref()?;
        gradient.scaled_add(node.weight, &fit.criterion.gradient);
        gradient.scaled_add(-shift * node.weight, &along.slopes);
        mean_slopes.scaled_add(node.weight, &along.slopes);
    }

    let bend = || -> Option<Array2<f64>> {
        // Adds `weight·(a bᵀ + b aᵀ)`.
        let add_pair = |total: &mut Array2<f64>, weight: f64, a: &Array1<f64>, b: &Array1<f64>| {
            for (at, mut row) in total.rows_mut().into_iter().enumerate() {
                row.scaled_add(weight * a[at], b);
                row.scaled_add(weight * b[at], a);
            }
        };
        let squares = over_p(&|held| {
            Some(&held.fit.along.as_ref()?.slopes * (2.0 * held.slope) - away(held) * held.slope.powi(2))
        })?;
        // `D·b_ij`, and what is left of `T_ij` without it.
        let mut bends = Array2::zeros((width, width));
        let mut total = Array2::zeros((width, width));
        add_pair(&mut bends, -1.0, &shifts, &squares);
        add_pair(&mut total, -1.0, &shifts, &mean_slopes);
        for node in nodes {
            let held = &node.point.carried;
            let along = held.fit.along.as_ref()?;
            let objective = held.fit.objective.hessian.as_ref()?;
            let criterion = held.fit.criterion.hessian.as_ref()?;
            let (p, q, slope) = (node.weight_by_cost, node.weight, held.slope);
            // By parts, `E_p[(L − 2b f′) f′_ij] = E_p[(2b f″ − b f′² − L′ + X) f_ij]`, and
            // `−Cov_p(X, f_ij)` takes the last of these away.
            let bent = 2.0 * shift * along.curvature - shift * slope * slope - (along.slope - slope);
            bends.scaled_add(p * slope, criterion);
            bends.scaled_add(p * (bent - slope), objective);
            let determinants = &held.fit.criterion.gradient - &held.fit.objective.gradient;
            add_pair(&mut bends, p, &along.slopes, &(determinants - &along.slopes * shift));
            let away = away(held);
            add_pair(&mut bends, p, &away, &(&away * (0.5 * slope * rest(held)) - moved(held)?));
            // By parts, `E_q[f′_ij] = E_q[U′ f_ij]`.
            total.scaled_add(q, criterion);
            total.scaled_add(-q * shift * (along.slope - shift * along.curvature), objective);
            let turn = &held.fit.criterion.gradient - &(&along.slopes * shift) - &(&shifts * slope) - &gradient;
            add_pair(&mut total, -0.5 * q, &turn, &turn);
        }
        total.scaled_add(-mean_slope / square, &bends);
        Some(total)
    };
    let hessian = bend();
    Some((gradient, hessian))
}

/// What a held fit hands to the next, and its evidence for the certificate.
struct Neighbour {
    warm_start: ConstrainedWarmStart,
    evidence: Option<CertificateEvidence>,
}

/// Where the pricing of an evaluation begins.
pub(crate) enum PriceFrom<'a> {
    /// Solve for the coefficients from here.
    Start(&'a ConstrainedWarmStart),
    /// These coefficients are solved.
    Solved(BlockwiseInnerResult),
}

/// Replaces the Laplace criterion of `evaluation` by the criterion along the search's line, if it
/// has one or is to take one. `options` are those `evaluation` was priced with and `roots` its
/// penalties; `rivals` are the coefficients of the inner solutions found there. `price` makes the
/// same evaluation with other options. The published mode stays the evaluation's own. A solution
/// beside the line, whose share the criterion would resolve, refuses the point.
pub(crate) fn average_evaluation<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    roots: &BlockPenaltyRoots,
    rivals: &[Array1<f64>],
    evaluation: &mut OuterObjectiveEvalResult,
    eval_mode: EvalMode,
    mut price: impl FnMut(
        &BlockwiseFitOptions,
        PriceFrom<'_>,
        EvalMode,
    ) -> Result<OuterObjectiveEvalResult, CustomFamilyError>,
) -> Result<(), CustomFamilyError> {
    let Some(search) = options.soft_line.as_deref() else {
        return Ok(());
    };
    let (line, renewing) = search.current();
    if line.is_none() && !renewing {
        return Ok(());
    }
    let started = std::time::Instant::now();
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
    let others = around.other_solutions(rivals, resolution)?;
    // The options of a fit held at a place: for its objective, and for its criterion.
    let held_options = |held: HeldDirection| -> Result<[BlockwiseFitOptions; 2], CustomFamilyError> {
        let penalties = match options.joint_penalties.as_deref() {
            Some(bundle) => bundle.clone(),
            None => JointPenaltyBundle::new(Arc::default(), Vec::new(), around.mode.len())?,
        };
        let criterion = BlockwiseFitOptions {
            joint_penalties: Some(Arc::new(penalties.holding(held)?)),
            soft_line: None,
            ..options.clone()
        };
        Ok([BlockwiseFitOptions { use_remlobjective: false, ..criterion.clone() }, criterion])
    };
    let mut average = |line: &SoftLine| -> Result<Averaged<Neighbour>, CustomFamilyError> {
        let place_of = |coefficients: &Array1<f64>| line.direction.dot(coefficients);
        let centre = place_of(&around.mode);
        let mut reach = [centre; 2];
        for place in others.iter().map(place_of) {
            reach = [reach[0].min(place), reach[1].max(place)];
        }
        let scale = around.spread(line)?;
        let averaged = average_along(line, centre, scale, reach, resolution, |held, neighbour: Option<&Neighbour>| {
            let [for_objective, for_criterion] = held_options(held)?;
            let start = neighbour.map_or(&own_start, |next| &next.warm_start);
            let solved = price(&for_objective, PriceFrom::Start(start), eval_mode)?;
            if !solved.inner_converged {
                return Err(CustomFamilyError::trial_point(
                    "a fit held along the softest direction did not converge",
                ));
            }
            let objective = Priced::of(&solved)?;
            let whole = price(&for_criterion, PriceFrom::Solved(solved.inner), eval_mode)?;
            Ok(HeldFit {
                objective,
                criterion: Priced::of(&whole)?,
                components: whole.criterion_components,
                rank: whole.criterion_rank,
                coefficients: flatten_state_betas(&whole.inner.block_states, specs),
                along: whole.along,
                start: Neighbour {
                    warm_start: ConstrainedWarmStart { cached_inner: None, ..whole.warm_start },
                    evidence: peek_certificate_evidence(),
                },
            })
        })?;
        // One valley has one fit at every place. A solution that is another fit at its own place
        // lies in a valley beside the line, whose share the integral misses.
        let lowest = averaged.fits.iter().map(|fit| fit.objective).fold(f64::INFINITY, f64::min);
        for other in &others {
            let place = place_of(other);
            let held = HeldDirection { direction: line.direction.clone(), strength: line.strength, place };
            let [for_objective, _] = held_options(held)?;
            let mut objective_from = |start: &ConstrainedWarmStart| {
                price(&for_objective, PriceFrom::Start(start), EvalMode::ValueOnly).map(|result| result.objective)
            };
            let next = averaged
                .fits
                .iter()
                .min_by(|a, b| (a.place - place).abs().total_cmp(&(b.place - place).abs()))
                .map_or(&own_start, |fit| &fit.start.warm_start);
            let on_the_line = objective_from(next)?;
            let beside = objective_from(&around.start_at(&own_start, other))?;
            let share = (lowest - beside).exp();
            if (beside - on_the_line).abs() > resolution && share.ln_1p() > resolution {
                return Err(CustomFamilyError::trial_point(format!(
                    "another solution of the coefficients, with {share:.1e} of the density of the \
                     deepest one, lies beside the line of the average"
                )));
            }
        }
        Ok(averaged)
    };

    let averaged = without_outer_bounds(|| match line {
        Some(line) if !renewing => average(&line),
        line => {
            let mean = line.map(|line| average(&line)).transpose()?.map(|before| before.coefficients);
            let line = around.softest_line(mean.as_ref().unwrap_or(&around.mode))?;
            let averaged = average(&line)?;
            search.keep(line, averaged.error);
            Ok(averaged)
        }
    })?;
    log::debug!(
        "[soft line] the criterion {:.9e} along the line, {:.9e} by Laplace; {} fits, {:.3}s",
        averaged.criterion.cost,
        evaluation.objective,
        averaged.fits.len(),
        started.elapsed().as_secs_f64()
    );
    // The certificate reads the channels of the fit with the largest weight, not those of the last
    // one in a tail.
    let heaviest = averaged.fits.iter().max_by(|a, b| a.weight.total_cmp(&b.weight));
    if let Some(evidence) = heaviest.and_then(|fit| fit.start.evidence.as_ref()) {
        republish_certificate_evidence(evidence);
    }
    let charged: f64 = averaged
        .fits
        .iter()
        .filter_map(|fit| Some(fit.weight * fit.start.evidence.as_ref()?.quadrature?.error))
        .sum();
    record_certificate_quadrature(QuadratureCharge { error: averaged.error + charged });
    evaluation.objective = averaged.criterion.cost;
    evaluation.criterion_components = averaged.components;
    evaluation.gradient = averaged.criterion.gradient;
    evaluation.outer_hessian = averaged
        .criterion
        .hessian
        .map_or(gam_problem::HessianValue::Unavailable, gam_problem::HessianValue::Dense);
    evaluation.criterion_rank = averaged.rank;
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

    /// What the penalties and the Jeffreys term add to the curvature of the data.
    fn curvature_beside_data(&self, states: &[ParameterBlockState]) -> Result<Array2<f64>, CustomFamilyError> {
        let ranges = block_param_ranges(self.specs);
        let mut total = Array2::zeros((self.mode.len(), self.mode.len()));
        add_joint_penalty_to_matrix(
            &mut total,
            &ranges,
            self.roots.s_lambdas(),
            0.0,
            self.options.joint_penalties.as_deref(),
        );
        if let Some((_, jeffreys, completion)) =
            custom_family_outer_jeffreys_hphi(self.family, states, self.specs, &ranges)?
        {
            total += &jeffreys;
            if let Some(completion) = completion {
                total += &completion;
            }
        }
        Ok(total)
    }

    /// `start` with other coefficients.
    fn start_at(&self, start: &ConstrainedWarmStart, coefficients: &Array1<f64>) -> ConstrainedWarmStart {
        let block_beta: Vec<_> = block_param_ranges(self.specs)
            .into_iter()
            .map(|(first, last)| coefficients.slice(s![first..last]).to_owned())
            .collect();
        ConstrainedWarmStart {
            active_sets: vec![None; block_beta.len()],
            block_beta,
            ..start.clone()
        }
    }

    /// The solutions among `rivals` other than the mode, each once. Two are the same when a step
    /// from one to the other, at the curvature of the mode, moves the objective by less than
    /// `resolution`.
    fn other_solutions(
        &self,
        rivals: &[Array1<f64>],
        resolution: f64,
    ) -> Result<Vec<Array1<f64>>, CustomFamilyError> {
        let mut found = vec![self.mode.clone()];
        if rivals.iter().all(|rival| rival == self.mode) {
            return Ok(Vec::new());
        }
        let curvature = self.data_curvature(self.states)? + &self.curvature_beside_data(self.states)?;
        for rival in rivals {
            let known = found.iter().any(|solution| {
                let step = rival - solution;
                0.5 * step.dot(&curvature.dot(&step)).abs() <= resolution
            });
            if !known {
                found.push(rival.clone());
            }
        }
        found.remove(0);
        Ok(found)
    }

    /// The line along the softest direction at `coefficients`, whatever the units of the columns.
    ///
    /// A coefficient's unit is the root of its curvature from the data and from the penalties, taken
    /// by size. Their sum would do for most, but it vanishes where the two cancel in one
    /// coefficient, and that is a hole like any other. In these units `u` is the softest
    /// eigenvector of the curvature, and the line is `wᵀβ` with `w` the units times `u`.
    ///
    /// The strength is a hundred times the steepest curvature of the data there: a held fit is then
    /// well curved along the line whatever the data say.
    fn softest_line(&self, coefficients: &Array1<f64>) -> Result<SoftLine, CustomFamilyError> {
        let states = self.states_at(coefficients)?;
        let data = self.data_curvature(&states)?;
        let beside = self.curvature_beside_data(&states)?;
        let units = (data.diag().mapv(f64::abs) + beside.diag().mapv(f64::abs)).mapv(f64::sqrt);
        if !units.iter().all(|unit| unit.is_finite() && *unit > 0.0) {
            return Err(CustomFamilyError::trial_point(
                "neither the data nor a penalty curves the objective in one of the coefficients",
            ));
        }
        let spectrum = |matrix: &Array2<f64>| {
            let scaled = Array2::from_shape_fn(matrix.dim(), |(i, j)| matrix[[i, j]] / (units[i] * units[j]));
            scaled.eigh(Side::Lower).map_err(|error| {
                CustomFamilyError::trial_point(format!("the softest direction of a fit: {error}"))
            })
        };
        let steepest = spectrum(&data)?.0.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
        let (curvatures, directions) = spectrum(&(data + &beside))?;
        let softest = curvatures
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|(index, _)| index)
            .ok_or_else(|| CustomFamilyError::trial_point("a fit without coefficients has no softest direction"))?;
        log::debug!(
            "[soft line] the softest curvature is {:.6e} of a coefficient's own, the steepest of the data {steepest:.6e}",
            curvatures[softest]
        );
        Ok(SoftLine {
            direction: &directions.column(softest) * &units,
            strength: 100.0 * steepest,
        })
    }

    /// One deviation of `wᵀβ`, read from values of the objective.
    fn spread(&self, line: &SoftLine) -> Result<f64, CustomFamilyError> {
        let curvature = self.data_curvature(self.states)? + &self.curvature_beside_data(self.states)?;
        // The other coefficients follow `wᵀβ` as they do near the mode. Without a minimum in every
        // direction there, they stay.
        let follow = curvature.cholesky(Side::Lower).ok().and_then(|factor| {
            let across = factor.solvevec(&line.direction);
            let variance = line.direction.dot(&across);
            (variance.is_finite() && variance > 0.0).then(|| (across / variance, variance.sqrt()))
        });
        let (along, guess) = follow.unwrap_or_else(|| {
            let length = line.direction.dot(&line.direction);
            (&line.direction / length, line.strength.sqrt().recip())
        });
        let lowest = self.objective(&self.mode)?;
        let rise = |t: f64| {
            self.objective(&(&self.mode + &(&along * t)))
                .map_or(f64::NAN, |value| value - lowest)
        };
        // A held fit is spread along the line by its own penalty too.
        Ok(one_deviation(guess, rise).unwrap_or(guess).hypot(line.strength.sqrt().recip()))
    }
}

/// Where a search that ended as `found` goes on, along the line taken there; `None` where its end
/// stands ([`gam_problem::SearchedLine::settles`]). A search refused on the Laplace criterion goes
/// on from its best point: the hole it may have run into is not in the criterion along a line.
/// `evaluate` gives value, gradient and Hessian of the criterion, which is over `rows` rows, at a
/// point.
///
/// What is left to the averaged criterion is measured with its own Hessian. The Laplace criterion's
/// is no measure of it: in a hole its curvature is so large that nothing seems to be left. Without a
/// Hessian the first end is never taken for the last.
///
/// An end that stands is ranked by its average, so that all ends of a multistart are, whether a
/// search went on or not. Two ends at one point can still differ by up to ln 2, where one line
/// meets two solutions and the other only one; that decides the coefficients published, not the
/// smoothing.
pub fn next_search(
    line: &gam_problem::SearchedLine,
    found: &mut Result<gam_solve::rho_optimizer::CertifiedOuterResult, EstimationError>,
    rows: usize,
    evaluate: impl FnOnce(&Array1<f64>) -> Result<(f64, Array1<f64>, gam_problem::HessianValue), EstimationError>,
) -> Result<Option<Array1<f64>>, EstimationError> {
    let end = match &*found {
        Ok(certified) => certified.rho().clone(),
        Err(
            EstimationError::RemlDidNotConverge { rho_checkpoint: best, .. }
            | EstimationError::DominatedCertifiedPlateau { incumbent_rho: best, .. },
        ) if line.current().0.is_none() => Array1::from(best.clone()),
        Err(_) => return Ok(None),
    };
    line.renew();
    let evaluated = evaluate(&end).and_then(|evaluated| {
        if line.current().1 {
            return Err(EstimationError::CustomFamily(CustomFamilyError::trial_point(
                "the end of the search has no fit to take a line from",
            )));
        }
        Ok(evaluated)
    });
    let left = match (found, evaluated) {
        (Ok(certified), evaluated) => {
            let (value, gradient, hessian) = evaluated?;
            certified.compare_by(value, line.error());
            // An average has its Hessian as a matrix or not at all.
            match hessian {
                gam_problem::HessianValue::Dense(hessian) => certified.decrease_left(&gradient, &hessian),
                _ => f64::INFINITY,
            }
        }
        (Err(_), Ok(_)) => f64::INFINITY,
        // The refusal of the search says more than that of its best point.
        (Err(_), Err(_)) => return Ok(None),
    };
    let tolerance = gam_solve::rho_optimizer::criterion_statistical_resolution(rows).unwrap_or(0.0);
    let stands = line.settles(left, tolerance);
    log::debug!(
        "[soft line] along the line at the end of the search the criterion has {left:.3e} left \
         (tolerance {tolerance:.3e}); {}",
        if stands { "the end stands" } else { "searching on from there" }
    );
    if stands && left > tolerance && left.is_finite() {
        log::warn!(
            "the smoothing criterion could still fall by {left:.1e} at the selected point, more than \
             its resolution {tolerance:.1e}: it depends on the direction it is averaged along"
        );
    }
    Ok((!stands).then_some(end))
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
