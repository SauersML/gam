//! The log-likelihood of one latent row, written once, and every derivative of it.
//!
//! [`LatentLift::log_likelihood`] is the row's only expression. It reads the row's primaries
//! `x = (q_entry, q_exit, q̇_exit, q_right, μ, ln σ)` and the log scale `ln m` of its unloaded
//! background. [`LatentRowPoint::along`] differentiates it along up to three seeds and returns that
//! derivative with its gradient and its information over the primaries, so one function gives a
//! pass everything from the likelihood to its fifth derivative.

use super::*;

const PRIMARIES: usize = LATENT_SURVIVAL_PRIMARY_DIM;

/// `K₀`, the row's probability of staying event-free to a boundary.
const SURVIVAL: [LatentKernelPrimaryTerm; 1] = [LatentKernelPrimaryTerm {
    coeff: 1.0,
    q_exp: 0,
    qdot_power: 0,
    tau_exp: 0,
    k: 0,
}];

/// `q̇ e^q K₁`, the loaded hazard at the exit times the survival to it.
const LOADED_HAZARD: LatentKernelPrimaryTerm = LatentKernelPrimaryTerm {
    coeff: 1.0,
    q_exp: 1,
    qdot_power: 1,
    tau_exp: 0,
    k: 1,
};

/// What a row is differentiated along.
#[derive(Clone, Copy, Debug)]
pub(super) enum LatentSeed {
    /// A direction over the primaries.
    Primaries([f64; PRIMARIES]),
    /// The log scale `ln m` of the unloaded background, whose masses and hazard are linear in `m`:
    /// each is its own derivative.
    Background,
}

impl LatentSeed {
    pub(super) fn primary(index: usize) -> Self {
        Self::Primaries(primary_axis(index))
    }
}

pub(super) fn primary_axis(index: usize) -> [f64; PRIMARIES] {
    std::array::from_fn(|a| if a == index { 1.0 } else { 0.0 })
}

/// What of a row its deployment observes.
#[derive(Clone, Copy, Debug)]
pub(super) enum LatentOutcome {
    /// The row's survival event itself.
    Survival,
    /// Only that the event came before the exit: `log(1 − eˢ)` of the row's log survival `s`.
    EventByExit,
}

impl LatentOutcome {
    /// A binary deployment's row: whether the event came before the exit.
    pub(super) fn of_binary(event: u8) -> RowResult<Self> {
        match event {
            0 => Ok(Self::Survival),
            1 => Ok(Self::EventByExit),
            _ => Err(LatentSurvivalError::InvalidDataset {
                reason: format!("latent-binary requires event targets in {{0,1}}, got {event}"),
            }),
        }
    }
}

/// One latent row at one point of its primaries.
#[derive(Clone, Copy)]
pub(super) struct LatentRowPoint<'a> {
    pub(super) row_idx: usize,
    pub(super) kernels: RowKernels<'a>,
    pub(super) row: LatentSurvivalRow,
    pub(super) point: LatentSurvivalPrimaryPoint,
    /// Whether `ln σ` is a primary of this row or a constant.
    pub(super) estimates_sigma: bool,
    pub(super) outcome: LatentOutcome,
}

impl LatentRowPoint<'_> {
    /// `(∂ℓ, ∇∂ℓ, −∇²∂ℓ)` over the primaries, where `∂` differentiates the row's log-likelihood `ℓ`
    /// along each of `seeds`, at most three.
    pub(super) fn along(&self, seeds: &[LatentSeed]) -> RowResult<LatentChannels> {
        let (value, gradient, hessian) = match seeds.len() {
            0 => self.lifted::<1, 4>(seeds, 2),
            1 => self.lifted::<2, 8>(seeds, 3),
            2 => self.lifted::<4, 16>(seeds, 4),
            _ => self.lifted::<8, 32>(seeds, 5),
        }?
        .into_channels();
        Ok((
            value,
            Array1::from_iter(gradient),
            Array2::from_shape_fn((PRIMARIES, PRIMARIES), |(a, b)| -hessian[a][b]),
        ))
    }

    /// `−∇²∂ℓ` of [`Self::along`].
    pub(super) fn information_along(&self, seeds: &[LatentSeed]) -> RowResult<Array2<f64>> {
        self.along(seeds).map(|(_, _, information)| information)
    }

    /// `ℓ`, equal in every bit to the value [`Self::along`] returns without a seed (#2714). It asks
    /// for no derivative, so it is not refused where one leaves the range of `f64`.
    pub(super) fn value(&self) -> RowResult<f64> {
        self.lifted::<1, 4>(&[], 0).map(|row| row.value())
    }

    /// The derivative along all `seeds`, from one lift of the row's expression. `order` is the
    /// highest derivative the caller reads.
    fn lifted<const PARTS: usize, const SLOTS: usize>(
        &self,
        seeds: &[LatentSeed],
        order: usize,
    ) -> RowResult<Order2<PRIMARIES>> {
        assert!(PARTS == 1 << seeds.len() && SLOTS == 4 * PARTS);
        let stands_still = |seed: &LatentSeed| {
            matches!(seed, LatentSeed::Primaries(direction) if direction.iter().all(|&d| d == 0.0))
        };
        if seeds.iter().any(stands_still) {
            return Ok(Order2::constant(0.0));
        }
        let survival = LatentLift::<PARTS, SLOTS> { at: self, seeds, order }.log_likelihood()?;
        let log_likelihood = match self.outcome {
            LatentOutcome::Survival => survival,
            LatentOutcome::EventByExit => {
                survival.composed_with(&latent_unary_derivatives_log1mexp_negative(
                    survival.0[0].value(),
                    order,
                    "latent binary event",
                )?)
            }
        };
        let derivative = log_likelihood.0[PARTS - 1];
        let finite = derivative.value().is_finite()
            && derivative.g().iter().all(|value| value.is_finite())
            && derivative.h().iter().flatten().all(|value| value.is_finite());
        if finite {
            Ok(derivative)
        } else {
            Err(LatentSurvivalError::NumericalFailure {
                reason: format!(
                    "latent {:?} row derivative along {} seeds is not finite",
                    self.row.event_type,
                    seeds.len()
                ),
            })
        }
    }
}

/// A function of the primaries lifted along seeds `s`, each nilpotent (`ε_s² = 0`): part `P`, a
/// subset of the seeds as a bit mask, is the derivative along all seeds in `P`, with its gradient
/// and Hessian.
#[derive(Clone, Copy)]
pub(super) struct LatentJet<const PARTS: usize>(pub(super) [Order2<PRIMARIES>; PARTS]);

impl<const PARTS: usize> LatentJet<PARTS> {
    pub(super) fn constant(value: f64) -> Self {
        Self(std::array::from_fn(|part| {
            Order2::constant(if part == 0 { value } else { 0.0 })
        }))
    }

    fn add(&self, other: &Self) -> Self {
        Self(std::array::from_fn(|part| self.0[part].add(&other.0[part])))
    }

    fn sub(&self, other: &Self) -> Self {
        Self(std::array::from_fn(|part| self.0[part].sub(&other.0[part])))
    }

    /// `f` of this jet, from the derivatives `stack[r] = f⁽ʳ⁾` at its value.
    fn composed_with(&self, stack: &[f64; 6]) -> Self {
        Self(std::array::from_fn(|part| self.composed_part(stack, 0, part)))
    }

    /// Part `part` of `f⁽ʳ⁾` of this jet. Along its highest seed `s`, `∂_s f⁽ʳ⁾(x) = f⁽ʳ⁺¹⁾(x) ∂_s x`,
    /// and the remaining seeds split over the two factors.
    fn composed_part(&self, stack: &[f64; 6], r: usize, part: usize) -> Order2<PRIMARIES> {
        if part == 0 {
            return self.0[0].compose_unary([stack[r], stack[r + 1], stack[r + 2], 0.0, 0.0]);
        }
        let seed = 1 << part.ilog2();
        let rest = part ^ seed;
        (0..=rest)
            .filter(|outer| outer & !rest == 0)
            .map(|outer| {
                self.composed_part(stack, r + 1, outer)
                    .mul(&self.0[(rest ^ outer) | seed])
            })
            .reduce(|sum, term| sum.add(&term))
            .expect("the empty set is a subset of every part")
    }
}

/// Which of the row's primaries are the `q` and the `q̇` of one kernel sum.
#[derive(Clone, Copy)]
pub(super) struct LatentBoundary {
    q: usize,
    qdot: Option<usize>,
}

impl LatentBoundary {
    pub(super) const ENTRY: Self = Self {
        q: LATENT_SURVIVAL_PRIMARY_Q_ENTRY,
        qdot: None,
    };
    /// The censoring time, and the lower end of an interval.
    pub(super) const EXIT: Self = Self {
        q: LATENT_SURVIVAL_PRIMARY_Q_EXIT,
        qdot: None,
    };
    pub(super) const EVENT: Self = Self {
        q: LATENT_SURVIVAL_PRIMARY_Q_EXIT,
        qdot: Some(LATENT_SURVIVAL_PRIMARY_QDOT_EXIT),
    };
    /// The upper end of an interval.
    pub(super) const RIGHT: Self = Self {
        q: LATENT_SURVIVAL_PRIMARY_Q_RIGHT,
        qdot: None,
    };

    pub(super) fn state(self, point: LatentSurvivalPrimaryPoint) -> LatentKernelPrimaryState {
        LatentKernelPrimaryState {
            q: match self.q {
                LATENT_SURVIVAL_PRIMARY_Q_ENTRY => point.q_entry,
                LATENT_SURVIVAL_PRIMARY_Q_EXIT => point.q_exit,
                _ => point.q_right,
            },
            qdot: self.qdot.map_or(1.0, |_| point.qdot_exit),
            mu: point.mu,
            sigma: point.sigma,
            log_sigma_factor: point.log_sigma_factor(),
        }
    }

    /// How a direction over the primaries moves this boundary's kernel.
    pub(super) fn tangent(self, direction: &[f64; PRIMARIES]) -> LatentKernelPrimaryDirection {
        LatentKernelPrimaryDirection {
            dq: direction[self.q],
            dqd: self.qdot.map_or(0.0, |qdot| direction[qdot]),
            dmu: direction[LATENT_SURVIVAL_PRIMARY_MU],
            dtau: direction[LATENT_SURVIVAL_PRIMARY_LOG_SIGMA],
        }
    }
}

/// `log(eˡ − eʳ) = l + log(1 − e^{r − l})` for two log masses `l > r`.
///
/// Absolute mass never leaves log space, so a difference of two masses below the range of `f64`
/// keeps its digits.
pub(super) fn latent_log_difference<const PARTS: usize>(
    left: &LatentJet<PARTS>,
    right: &LatentJet<PARTS>,
    order: usize,
    context: &str,
) -> RowResult<LatentJet<PARTS>> {
    let gap = right.sub(left);
    let gap_value = gap.0[0].value();
    if !(gap_value.is_finite() && gap_value < 0.0) {
        return Err(LatentSurvivalError::NumericalFailure {
            reason: format!(
                "{context} must be a positive survival-mass difference: \
                 log(c_L*K0(M_L))={:?}, log(c_R*K0(M_R))={:?}; \
                 require M_L < M_R (i.e. L < R)",
                left.0[0].value(),
                right.0[0].value(),
            ),
        });
    }
    let stack = latent_unary_derivatives_log1mexp_negative(gap_value, order, context)?;
    Ok(left.add(&gap.composed_with(&stack)))
}

/// The row's expression at one order: `PARTS = 2^seeds` parts, whose moments fill
/// `SLOTS = 4·PARTS` slots, the parts over `{1, ∂_a, ∂_b, ∂_a∂_b}`.
struct LatentLift<'a, const PARTS: usize, const SLOTS: usize> {
    at: &'a LatentRowPoint<'a>,
    seeds: &'a [LatentSeed],
    /// The highest derivative the caller reads: 0 for the value alone, else two beyond the seeds.
    order: usize,
}

impl<const PARTS: usize, const SLOTS: usize> LatentLift<'_, PARTS, SLOTS> {
    /// `log N − log D` plus the masses of the background, where `D` is the survival to the entry and
    /// `N` the row's event: the survival to the exit, that times the hazard, or the difference of the
    /// survivals to the two ends of an interval.
    fn log_likelihood(&self) -> RowResult<LatentJet<PARTS>> {
        let row = &self.at.row;
        let event = match row.event_type {
            LatentSurvivalEventType::RightCensored => {
                self.summand(LatentBoundary::EXIT, &SURVIVAL, &[], "latent survival numerator")?
            }
            LatentSurvivalEventType::ExactEvent => {
                let background = LatentKernelPrimaryTerm {
                    coeff: row.hazard_unloaded,
                    ..SURVIVAL[0]
                };
                self.summand(
                    LatentBoundary::EVENT,
                    &[background, LOADED_HAZARD],
                    &[background],
                    "latent survival numerator",
                )?
            }
            LatentSurvivalEventType::IntervalCensored => self.interval()?,
        };
        let entry = if row.mass_entry == 0.0 {
            // Entry at time zero truncates nothing.
            LatentJet::constant(0.0)
        } else {
            self.summand(LatentBoundary::ENTRY, &SURVIVAL, &[], "latent survival denominator")?
        };
        // An interval's background masses belong to its ends.
        let background = match row.event_type {
            LatentSurvivalEventType::IntervalCensored => row.mass_unloaded_entry,
            _ => -row.mass_unloaded_exit + row.mass_unloaded_entry,
        };
        Ok(event.sub(&entry).add(&self.background(background)))
    }

    /// `log(e^{−M_U(L)} K₀(L) − e^{−M_U(R)} K₀(R))` for an interval `(L, R]`.
    fn interval(&self) -> RowResult<LatentJet<PARTS>> {
        let row = &self.at.row;
        if self.leaves_out(|seed| {
            matches!(seed, LatentSeed::Background)
                || self.moves(LatentBoundary::EXIT, &[], seed)
                || self.moves(LatentBoundary::RIGHT, &[], seed)
        }) {
            return Ok(LatentJet::constant(0.0));
        }
        let left = self
            .log_kernel_sum(
                LatentBoundary::EXIT,
                &SURVIVAL,
                &[],
                "latent survival interval left boundary",
            )?
            .sub(&self.background(row.mass_unloaded_left));
        let right = self
            .log_kernel_sum(
                LatentBoundary::RIGHT,
                &SURVIVAL,
                &[],
                "latent survival interval right boundary",
            )?
            .sub(&self.background(row.mass_unloaded_right));
        latent_log_difference(&left, &right, self.order, "latent survival interval numerator")
    }

    /// A mass of the background, linear in `m` and constant in the primaries.
    fn background(&self, mass: f64) -> LatentJet<PARTS> {
        LatentJet(std::array::from_fn(|part| {
            let follows = self.seeds.iter().enumerate().all(|(bit, seed)| {
                (part >> bit) & 1 == 0 || matches!(seed, LatentSeed::Background)
            });
            Order2::constant(if follows { mass } else { 0.0 })
        }))
    }

    fn tangent(
        &self,
        boundary: LatentBoundary,
        direction: &[f64; PRIMARIES],
    ) -> LatentKernelPrimaryDirection {
        let tangent = boundary.tangent(direction);
        LatentKernelPrimaryDirection {
            dtau: if self.at.estimates_sigma { tangent.dtau } else { 0.0 },
            ..tangent
        }
    }

    /// Whether `seed` moves a kernel sum at `boundary` whose `background` terms carry the background.
    fn moves(
        &self,
        boundary: LatentBoundary,
        background: &[LatentKernelPrimaryTerm],
        seed: &LatentSeed,
    ) -> bool {
        match seed {
            LatentSeed::Primaries(direction) => !self.tangent(boundary, direction).is_zero(),
            LatentSeed::Background => background.iter().any(|term| term.coeff != 0.0),
        }
    }

    /// Whether a summand of the log-likelihood adds nothing to its derivative along all seeds,
    /// because one of them leaves it in place. The outcome of a binary row is a function of the whole
    /// log survival, so there every summand counts.
    fn leaves_out(&self, moves: impl Fn(&LatentSeed) -> bool) -> bool {
        matches!(self.at.outcome, LatentOutcome::Survival) && !self.seeds.iter().all(moves)
    }

    /// [`Self::log_kernel_sum`] where it is a summand of the log-likelihood.
    fn summand(
        &self,
        boundary: LatentBoundary,
        terms: &[LatentKernelPrimaryTerm],
        background: &[LatentKernelPrimaryTerm],
        context: &str,
    ) -> RowResult<LatentJet<PARTS>> {
        if self.leaves_out(|seed| self.moves(boundary, background, seed)) {
            return Ok(LatentJet::constant(0.0));
        }
        self.log_kernel_sum(boundary, terms, background, context)
    }

    /// `log S` of the kernel sum `S` over `terms` at `boundary`. `background` are those of the terms
    /// that carry the background.
    ///
    /// Every derivative of `S` is again a sum over the kernels of this boundary, so the kernels are
    /// integrated once, up to the highest rung any derivative needs. The value alone asks for the same
    /// rungs as the value with its gradient and Hessian: they decide which form each sum is evaluated
    /// in, so the two agree in every bit (#2714).
    fn log_kernel_sum(
        &self,
        boundary: LatentBoundary,
        terms: &[LatentKernelPrimaryTerm],
        background: &[LatentKernelPrimaryTerm],
        context: &str,
    ) -> RowResult<LatentJet<PARTS>> {
        let state = boundary.state(self.at.point);
        let axes: [LatentKernelPrimaryDirection; PRIMARIES] =
            std::array::from_fn(|a| self.tangent(boundary, &primary_axis(a)));
        // `None` for the background.
        let seeds: SmallVec<[Option<LatentKernelPrimaryDirection>; 3]> = self
            .seeds
            .iter()
            .map(|seed| match seed {
                LatentSeed::Primaries(direction) => Some(self.tangent(boundary, direction)),
                LatentSeed::Background => None,
            })
            .collect();
        let max_k = terms.iter().map(|term| term.k).max().unwrap_or(0)
            + 2 * axes.iter().map(|axis| axis.rungs()).max().unwrap_or(0)
            + seeds.iter().flatten().map(|seed| seed.rungs()).sum::<usize>();
        let bundle = self
            .at
            .kernels
            .log_kernel_bundle(state.q.exp(), state.mu, state.sigma, max_k)
            .map_err(|error| LatentSurvivalError::NumericalFailure {
                reason: format!("{context} kernel evaluation failed: {error}"),
            })?;
        let (log_sum, sign) = latent_kernel_evaluate_terms(&bundle, state, terms, context)?;
        if !(log_sum.is_finite() && sign > 0.0) {
            return Err(LatentSurvivalError::NumericalFailure {
                reason: format!("{context} produced a non-positive signed kernel sum"),
            });
        }
        if self.order == 0 {
            return Ok(LatentJet::constant(log_sum));
        }

        let mut moments = [LatentSignedLogOrder2::ZERO; PARTS];
        for (part, moment) in moments.iter_mut().enumerate() {
            let mut carried = terms;
            let mut suffix = SmallVec::<[LatentKernelPrimaryDirection; 3]>::new();
            for (bit, seed) in seeds.iter().enumerate() {
                if (part >> bit) & 1 == 1 {
                    match seed {
                        Some(tangent) => suffix.push(*tangent),
                        None => carried = background,
                    }
                }
            }
            // The derivative of `S` along `slots` and the seeds of this part, over `S`.
            let normalized = |slots: &[LatentKernelPrimaryDirection]| -> RowResult<LatentSignedLog> {
                if carried.iter().all(|term| term.coeff == 0.0)
                    || slots.iter().chain(&suffix).any(|direction| direction.is_zero())
                {
                    return Ok(LatentSignedLog::ZERO);
                }
                let list = latent_kernel_term_sequence_inline(carried, slots, &suffix);
                // Up to four differentiations stay inside the inline buffer; the lists of a fifth can
                // outgrow it (#2677).
                assert!(
                    slots.len() + suffix.len() > 4 || !list.spilled(),
                    "latent derivative support exceeded the inline capacity: {} > {}",
                    list.len(),
                    LATENT_TERM_INLINE_CAPACITY
                );
                let (log_abs, sign) = latent_kernel_evaluate_terms(&bundle, state, &list, context)?;
                latent_signed_log_normalized(log_abs, sign, log_sum, context)
            };
            moment.v = if part == 0 {
                LatentSignedLog::ONE
            } else {
                normalized(&[])?
            };
            for a in 0..PRIMARIES {
                moment.g[a] = normalized(&[axes[a]])?;
                for b in a..PRIMARIES {
                    moment.h[a][b] = normalized(&[axes[a], axes[b]])?;
                }
            }
        }

        // The derivatives of `log S` are the cumulants of these moments over the slots
        // `(a, b, seeds…)`. A primary that leaves the sum in place has none.
        let mut jet = LatentJet::constant(log_sum);
        let live = |a: &usize| !axes[*a].is_zero();
        for a in (0..PRIMARIES).filter(live) {
            for b in (a..PRIMARIES).filter(live) {
                let slots: [LatentSignedLog; SLOTS] = std::array::from_fn(|slot| {
                    let moment = &moments[slot >> 2];
                    match slot & 0b11 {
                        0b00 => moment.v,
                        0b01 => moment.g[a],
                        0b10 => moment.g[b],
                        _ => moment.h[a][b],
                    }
                });
                let cumulants = latent_certified_cumulants(slots, SLOTS - 1, context)?;
                for (part, Order2(derivative)) in jet.0.iter_mut().enumerate() {
                    let cumulant = |slot: usize| cumulants[(part << 2) | slot].value;
                    if a == b {
                        derivative.g[a] = cumulant(0b01);
                        if part > 0 {
                            derivative.v = cumulant(0b00);
                        }
                    }
                    derivative.h[a][b] = cumulant(0b11);
                    derivative.h[b][a] = derivative.h[a][b];
                }
            }
        }
        Ok(jet)
    }
}
