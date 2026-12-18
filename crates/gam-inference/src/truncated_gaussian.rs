//! Hamiltonian Monte Carlo for a posterior on a polytope `{β : A β ≥ b}`.
//!
//! The dynamics are split around a Gaussian reference `N(c, φ·H⁻¹)`, the
//! quadratic expansion of the log posterior a fit already carries. In the
//! coordinates `β = c + W z`, `W Wᵀ = φ·H⁻¹`, the potential is
//! `½|z|² + R(z)` with `R` whatever the posterior has beyond its reference. The
//! quadratic part is integrated exactly: the particle follows the harmonic arc
//! `z cos t + v sin t` and reflects off each wall it meets (Pakman & Paninski
//! 2014, *J. Comput. Graph. Statist.*). `R` enters as velocity kicks between
//! arcs, and a Metropolis test removes the remaining energy error (Shahbaba,
//! Lan, Johnson & Neal 2014, *Stat. Comput.*).
//!
//! * A truncated Gaussian has `R = 0`: no gradient, no rejection, exact draws of
//!   the chain's stationary law.
//! * For any other posterior the energy error comes from `R` alone, so a nearly
//!   Gaussian posterior takes two gradients per nearly independent draw.
//! * Where the posterior is wider than the curvature at its mode, `R` cancels the
//!   harmonic pull and the kicks grow with the distance. Without walls, burn-in
//!   therefore refits the reference to the draws once they tell the two apart.
//!
//! Every draw satisfies the constraints: the arcs stop at a wall and never cross
//! it.
//!
//! A quarter period between velocity refreshes makes consecutive draws of the
//! reference independent (`z(π/2) = v₀`). Reflections and `R` both leave serial
//! dependence, so R-hat and ESS are always measured.
//!
//! The reference centre is where the quadratic is centred and may lie outside the
//! polytope. It is not the constrained mode: centring `N(−1, 1)·1{β ≥ 0}` at its
//! boundary mode reports the half-normal mean `0.798` where the truncated mean is
//! `0.525` (#2245).

use std::collections::HashSet;

use ndarray::linalg::general_mat_vec_mul;
use ndarray::parallel::prelude::*;
use ndarray::{Array1, Array2, Array3, ArrayViewMut3, Axis};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use gam_linalg::faer_ndarray::{FaerCholesky, fast_av_into};
use gam_linalg::triangular::{
    back_substitution_lower_transpose_matrix, forward_substitution_lower_matrix,
};
use gam_runtime::resource::MemoryGovernor;
use gam_solve::model_types::InferenceCovarianceMode;
use gam_solve::pirls::LinearInequalityConstraints;

use crate::draws::{
    CHAINS, MAX_RHAT, MIN_DRAWS_PER_CHAIN, MIN_ESS, PosteriorSampler, PosteriorSamples,
    mixing_converged,
};
use crate::mixing::{split_rhat_and_ess, worst_rhat_and_ess};

/// Quarter-period travel time between velocity refreshes.
const TRAVEL_TIME: f64 = std::f64::consts::FRAC_PI_2;

/// With a residual potential the travel time of each transition is uniform within
/// this fraction of [`TRAVEL_TIME`]. A direction whose curvature is a multiple of
/// the reference's could otherwise return to its start on every transition. The
/// mean of `cos t` over the interval is zero, so the reference's draws stay
/// uncorrelated.
const TRAVEL_JITTER: f64 = 0.2;

/// The fewest kicks per transition. With one, the proposal depends on the state only
/// through the force there, much as an independence sampler's, and where the target
/// falls off more slowly than the reference such a chain seldom enters the tail and
/// then stays in it. A burn-in that has not been there sees no rejection to choose
/// more kicks by. Two kicks on every transition gave 2.2 to 4.3 times the effective
/// draws per gradient of one kick on every transition, for the worst variance or tail
/// probability of each of four posteriors: a nearly separated logit, sparse counts, a
/// weakly identified smooth and a group without events. The effective draws are from
/// the spread of 200 runs of 8000 draws.
const FEWEST_KICKS: usize = 2;

/// One chain's `log π(β)` up to a constant. It writes the gradient and returns
/// `None` outside the support. An error ends the draws: a point that is taken for
/// one outside, although its density is only unknown, is missing from them.
pub(crate) type LogDensity<'a> =
    Box<dyn FnMut(&Array1<f64>, &mut Array1<f64>) -> Result<Option<f64>, String> + Send + 'a>;

/// The Gaussian `N(center, scale²·H⁻¹)`.
pub(crate) struct GaussianReference<'a> {
    pub(crate) center: &'a Array1<f64>,
    pub(crate) penalized_hessian: &'a Array2<f64>,
    pub(crate) sqrt_scale: f64,
}

/// Posterior draws after burn-in.
#[derive(Debug)]
pub(crate) struct HmcDraws {
    /// `(CHAINS, n_samples, p)` draws.
    pub(crate) chains: Array3<f64>,
    /// Transitions each chain ran before its first kept draw.
    pub(crate) warmup_transitions: usize,
    /// Kept transitions whose proposal was accepted.
    pub(crate) accepted: usize,
}

impl HmcDraws {
    /// The kept draws stacked chain-major as a `(CHAINS·n_samples, p)`
    /// matrix, row `chain·n_samples + draw`.
    pub(crate) fn into_stacked(self) -> Array2<f64> {
        let (chains, n_samples, p) = self.chains.dim();
        self.chains
            .into_shape_with_order((chains * n_samples, p))
            .expect("a standard-layout (chain, draw, coefficient) array stacks chain-major")
    }

    /// The draws at the fitted smoothing parameters, with diagnostics measured on
    /// their chains.
    pub(crate) fn into_result(self, sampler: PosteriorSampler) -> PosteriorSamples {
        let (rhat, ess) = worst_rhat_and_ess(self.chains.view());
        PosteriorSamples {
            rhat,
            ess,
            converged: mixing_converged(rhat, ess),
            warmup_transitions: self.warmup_transitions,
            sampler,
            ..PosteriorSamples::independent(
                self.into_stacked(),
                InferenceCovarianceMode::Conditional,
            )
        }
    }
}

/// Draw `n_samples` posterior samples per chain from [`CHAINS`] chains, in
/// the coefficient coordinates of `reference`.
///
/// * `feasible_start` satisfies the constraints to the solver's tolerance and has
///   a finite density.
/// * `log_density` makes one evaluator per chain; `None` samples the truncated
///   reference itself.
///
/// Every chain starts at `feasible_start`. A quarter period from any point ends at the
/// velocity it began with, so the first transition already proposes a draw of the
/// reference, and split R-hat sees chains as far apart as the posterior is wide. The
/// chains burn in by doubling windows until they mix, and only later draws are
/// returned (#3380).
pub(crate) fn sample_reflective_hmc<'a>(
    reference: &GaussianReference<'_>,
    feasible_start: &Array1<f64>,
    constraints: Option<&LinearInequalityConstraints>,
    log_density: Option<&dyn Fn() -> LogDensity<'a>>,
    n_samples: usize,
    seed: u64,
) -> Result<HmcDraws, String> {
    let GaussianReference {
        center,
        penalized_hessian,
        sqrt_scale,
    } = *reference;
    let p = center.len();
    if p == 0 || feasible_start.len() != p || penalized_hessian.dim() != (p, p) {
        return Err(format!(
            "reflective HMC: {p} centre coefficients against {} start coefficients and a {:?} \
             penalised Hessian",
            feasible_start.len(),
            penalized_hessian.dim(),
        ));
    }
    if !(sqrt_scale.is_finite() && sqrt_scale > 0.0) {
        return Err(format!(
            "reflective HMC: the reference scale {sqrt_scale} is not finite and positive"
        ));
    }
    if let Some(constraints) = constraints {
        if constraints.a.dim() != (constraints.b.len(), p) {
            return Err(format!(
                "reflective HMC: constraint matrix {:?} against {} bounds and {p} coefficients",
                constraints.a.dim(),
                constraints.b.len(),
            ));
        }
        check_feasible(feasible_start, constraints, "start point")?;
    }
    let lower = penalized_hessian
        .cholesky(faer::Side::Lower)
        .map_err(|err| {
            format!("reflective HMC: Cholesky of the penalised Hessian failed: {err:?}")
        })?
        .lower_triangular();
    let coloring =
        back_substitution_lower_transpose_matrix(&lower, &Array2::<f64>::eye(p)) * sqrt_scale;
    let mut kernel = Kernel {
        walls: Walls::new(constraints, center, &coloring),
        frame: Frame::new(center.clone(), &coloring, &(&lower.t() / sqrt_scale)),
    };

    let mut chains = Vec::with_capacity(CHAINS);
    for chain in 0..CHAINS {
        let rng = StdRng::seed_from_u64(
            seed ^ ((chain as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        chains.push(Chain::new(
            &kernel,
            rng,
            kernel.frame.whiten(feasible_start),
            log_density.map(|make| make()),
        )?);
    }

    let (steps, warmup_transitions) = burn_in(&mut kernel, &mut chains)?;
    let mut draws = Array3::<f64>::zeros((CHAINS, n_samples, p));
    let (_, accepted) = kernel.run(&mut chains, steps, draws.view_mut())?;
    Ok(HmcDraws {
        chains: draws,
        warmup_transitions,
        accepted,
    })
}

/// Runs the chains until they mix, and returns the kicks per transition to go on
/// with and the transitions each chain ran.
///
/// Windows double from the fewest draws split R-hat needs until one meets
/// [`MAX_RHAT`] and [`MIN_ESS`]. Each window sets the number of kicks and, without walls,
/// the reference. Behind walls the draws' covariance is that of the truncated law,
/// not of its reference. When a window that mixed moves the reference, another one
/// has to mix with the new reference.
///
/// When the chains reach the ESS target one by one but disagree in two windows in
/// a row, they sample different regions and more burn-in cannot join them. Chains
/// that never reach it stop at the first window the memory budget refuses.
fn burn_in(kernel: &mut Kernel, chains: &mut [Chain<'_>]) -> Result<(usize, usize), String> {
    let p = kernel.frame.center.len();
    let refits =
        kernel.walls.offsets.is_empty() && chains.iter().all(|chain| chain.residual.is_some());
    let laplace = kernel.frame.clone();
    let mut at_laplace = true;
    let mut mixed_before = false;
    let mut disagreeing_windows = 0;
    let mut steps = FEWEST_KICKS;
    let mut window_len = MIN_DRAWS_PER_CHAIN;
    let mut transitions = 0;
    let mut mixing = (f64::INFINITY, 0.0);
    loop {
        // The window, and the two copies a refit of the reference makes of it.
        let window_memory = MemoryGovernor::global()
            .try_reserve_dense_f64_copies(CHAINS * window_len, p, 3, "HMC burn-in window")
            .map_err(|err| {
                let (rhat, ess) = mixing;
                format!(
                    "HMC has not mixed after {transitions} burn-in transitions per chain \
                     (effective sample size {ess:.1} of {} needed, split R-hat {rhat:.3}), and a \
                     longer window does not fit: {err}",
                    MIN_ESS
                )
            })?;
        let mut window = Array3::<f64>::zeros((CHAINS, window_len, p));
        let (repeats, accepted) = kernel.run(chains, steps, window.view_mut())?;
        transitions += window_len;
        steps = cheapest_steps(steps, repeats);
        let (mut rhat, ess) = worst_rhat_and_ess(window.view());
        if accepted == 0 {
            // Chains that have not left the start they share agree, and have not mixed.
            rhat = f64::INFINITY;
        }
        mixing = (rhat, ess);
        let mixed = mixing_converged(rhat, ess);
        if mixed && mixed_before {
            return Ok((steps, transitions));
        }
        let fitted = if refits && accepted > 0 {
            fit_reference(&laplace, &window, ess)
        } else {
            None
        };
        if fitted.is_some() || !at_laplace {
            at_laplace = fitted.is_none();
            kernel.frame = fitted.unwrap_or_else(|| laplace.clone());
            for chain in chains.iter_mut() {
                chain.rebase(kernel)?;
            }
        } else if mixed {
            return Ok((steps, transitions));
        }
        mixed_before |= mixed;

        let mut own_ess = vec![0.0; p];
        for chain in window.axis_chunks_iter(Axis(0), 1) {
            for (sum, (_, ess)) in own_ess.iter_mut().zip(split_rhat_and_ess(chain)) {
                *sum += ess;
            }
        }
        if rhat >= MAX_RHAT
            && own_ess.iter().all(|&ess| ess > MIN_ESS)
        {
            disagreeing_windows += 1;
            if disagreeing_windows == 2 {
                return Err(format!(
                    "HMC chains disagree after {transitions} burn-in transitions per chain: split \
                     R-hat {rhat} stayed at or above {} in two consecutive windows whose chains \
                     each met the ESS target",
                    MAX_RHAT
                ));
            }
        } else {
            disagreeing_windows = 0;
        }
        drop(window);
        drop(window_memory);
        window_len = window_len.checked_mul(2).ok_or_else(|| {
            format!("HMC burn-in window cannot double after {transitions} transitions per chain")
        })?;
    }
}

/// The Gaussian with the mean and covariance of a window of draws, or `None` when
/// the window cannot tell it from `laplace`.
///
/// In `laplace`'s coordinates its own covariance is the identity, and the
/// covariance `S` of `ess` independent draws from it misses the identity by
/// `E‖S − I‖² = p(p + 1)/ess`. The mean of `S` and `I` with the least squared error
/// weighs `I` by the share of that noise in `‖S − I‖²` (Ledoit & Wolf 2004,
/// *J. Multivariate Anal.*). A share of a half or more leaves `laplace` as it is,
/// so a nearly Gaussian posterior keeps the reference that is nearly exact.
fn fit_reference(laplace: &Frame, window: &Array3<f64>, ess: f64) -> Option<Frame> {
    let (chains, len, p) = window.dim();
    let draws = window
        .view()
        .into_shape_with_order((chains * len, p))
        .expect("a standard-layout window stacks chain-major");
    let mut z = (&draws - &laplace.center).dot(&laplace.inverse.t());
    let mean = z.mean_axis(Axis(0))?;
    z -= &mean;
    let mut covariance = z.t().dot(&z) / (chains * len) as f64;
    let departure = covariance
        .indexed_iter()
        .map(|((i, j), value)| (value - f64::from(u8::from(i == j))).powi(2))
        .sum::<f64>();
    let noise = (p * (p + 1)) as f64 / ess;
    if !(2.0 * noise < departure) {
        return None;
    }
    let share = noise / departure;
    covariance *= 1.0 - share;
    covariance.diag_mut().mapv_inplace(|value| value + share);
    let lower = covariance.cholesky(faer::Side::Lower).ok()?.lower_triangular();
    let inverse = forward_substitution_lower_matrix(&lower, &laplace.inverse);
    Some(Frame::new(
        &laplace.center + &laplace.coloring.dot(&mean),
        &laplace.coloring.dot(&lower),
        &inverse,
    ))
}

/// The number of kicks per transition, from [`FEWEST_KICKS`], that costs the fewest
/// gradients per effective draw, given what repeated states cost at `steps`: the mean
/// of `r²` over the mean of `r` for runs of `r` equal states, the factor by which
/// repeats thin out the draws.
///
/// A chain that otherwise draws independently and rejects with probability `x` has
/// `(1 + x)/(1 − x)` repeats. Reading `x` from the runs counts a rejection where it
/// costs most, in a tail the chain cannot leave. The energy error of the splitting
/// is second order in the step, so `x = κ/s²` at `s` steps, which cost
/// `s(1 + x)/(1 − x)`, least at `x = √5 − 2`.
fn cheapest_steps(steps: usize, repeats: f64) -> usize {
    let kappa = (repeats - 1.0) / (repeats + 1.0) * (steps * steps) as f64;
    let cost = |s: f64| {
        let x = kappa / (s * s);
        if x < 1.0 {
            s * (1.0 + x) / (1.0 - x)
        } else {
            f64::INFINITY
        }
    };
    let below = (kappa / (5.0_f64.sqrt() - 2.0))
        .sqrt()
        .floor()
        .max(FEWEST_KICKS as f64);
    let best = if cost(below) <= cost(below + 1.0) {
        below
    } else {
        below + 1.0
    };
    best as usize
}

/// Coordinates `β = center + W z` in which the reference `N(center, W Wᵀ)` is
/// standard normal.
#[derive(Clone)]
struct Frame {
    center: Array1<f64>,
    /// `W`.
    coloring: Array2<f64>,
    coloring_t: Array2<f64>,
    /// `W⁻¹`.
    inverse: Array2<f64>,
}

impl Frame {
    fn new(center: Array1<f64>, coloring: &Array2<f64>, inverse: &Array2<f64>) -> Self {
        Self {
            center,
            coloring: coloring.as_standard_layout().into_owned(),
            coloring_t: coloring.t().as_standard_layout().into_owned(),
            inverse: inverse.as_standard_layout().into_owned(),
        }
    }

    fn whiten(&self, beta: &Array1<f64>) -> Array1<f64> {
        self.inverse.dot(&(beta - &self.center))
    }

    fn coefficients(&self, z: &Array1<f64>, beta: &mut Array1<f64>) {
        fast_av_into(&self.coloring, z, beta);
        *beta += &self.center;
    }
}

struct Kernel {
    frame: Frame,
    walls: Walls,
}

struct Chain<'a> {
    rng: StdRng,
    position: Array1<f64>,
    velocity: Array1<f64>,
    beta: Array1<f64>,
    /// `fᵢᵀz` and `fᵢᵀv` along the arc.
    wall_levels: Array1<f64>,
    wall_rates: Array1<f64>,
    residual: Option<Residual<'a>>,
}

/// The posterior beyond its Gaussian reference, at a chain's position.
struct Residual<'a> {
    log_density: LogDensity<'a>,
    value: f64,
    /// `−∇R(z) = ∇_z log π + z`.
    force: Array1<f64>,
    proposal: Array1<f64>,
    proposal_force: Array1<f64>,
    beta_gradient: Array1<f64>,
}

impl Residual<'_> {
    /// `log π` at whitened position `z`, with the force there left in
    /// `proposal_force`. `None` outside the support and where `f64` holds no value.
    fn evaluate(
        &mut self,
        kernel: &Kernel,
        z: &Array1<f64>,
        beta: &mut Array1<f64>,
    ) -> Result<Option<f64>, String> {
        kernel.frame.coefficients(z, beta);
        let Some(value) = (self.log_density)(beta, &mut self.beta_gradient)? else {
            return Ok(None);
        };
        fast_av_into(&kernel.frame.coloring_t, &self.beta_gradient, &mut self.proposal_force);
        self.proposal_force += z;
        let finite = value.is_finite() && self.proposal_force.iter().all(|f| f.is_finite());
        Ok(finite.then_some(value))
    }
}

impl<'a> Chain<'a> {
    fn new(
        kernel: &Kernel,
        rng: StdRng,
        start: Array1<f64>,
        log_density: Option<LogDensity<'a>>,
    ) -> Result<Self, String> {
        let p = start.len();
        let m = kernel.walls.offsets.len();
        let mut chain = Self {
            rng,
            position: start,
            velocity: Array1::zeros(p),
            beta: Array1::zeros(p),
            wall_levels: Array1::zeros(m),
            wall_rates: Array1::zeros(m),
            residual: log_density.map(|log_density| Residual {
                log_density,
                value: 0.0,
                force: Array1::zeros(p),
                proposal: Array1::zeros(p),
                proposal_force: Array1::zeros(p),
                beta_gradient: Array1::zeros(p),
            }),
        };
        if let Some(residual) = chain.residual.as_mut() {
            residual.value = residual
                .evaluate(kernel, &chain.position, &mut chain.beta)?
                .ok_or("reflective HMC: the log posterior is not finite at the fitted coefficients")?;
            residual.force.assign(&residual.proposal_force);
        }
        Ok(chain)
    }

    /// Restate the chain's current coefficients in the frame `kernel` has now.
    fn rebase(&mut self, kernel: &Kernel) -> Result<(), String> {
        self.position = kernel.frame.whiten(&self.beta);
        if let Some(residual) = self.residual.as_mut() {
            residual.value = residual
                .evaluate(kernel, &self.position, &mut self.beta)?
                .ok_or("reflective HMC: the log posterior is not finite at a chain's own state")?;
            residual.force.assign(&residual.proposal_force);
        }
        Ok(())
    }
}

impl Kernel {
    /// Fill `out` `(chain, draw, coefficient)` with successive states. Returns
    /// `Σr²/Σr` over its runs of `r` equal states, and the number of accepted
    /// proposals.
    fn run(
        &self,
        chains: &mut [Chain<'_>],
        steps: usize,
        mut out: ArrayViewMut3<'_, f64>,
    ) -> Result<(f64, usize), String> {
        let transitions = out.len_of(Axis(0)) * out.len_of(Axis(1));
        let per_chain = chains
            .par_iter_mut()
            .zip(out.axis_iter_mut(Axis(0)).into_par_iter())
            .map(|(chain, mut draws)| {
                let (mut squares, mut accepted, mut run) = (0.0, 0, 0.0_f64);
                for mut draw in draws.axis_iter_mut(Axis(0)) {
                    if self.transition(chain, steps)? {
                        accepted += 1;
                        squares += run * run;
                        run = 0.0;
                    }
                    run += 1.0;
                    self.frame.coefficients(&chain.position, &mut chain.beta);
                    draw.assign(&chain.beta);
                }
                Ok((squares + run * run, accepted))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let (squares, accepted) = per_chain
            .into_iter()
            .fold((0.0, 0), |sum, chain| (sum.0 + chain.0, sum.1 + chain.1));
        Ok((squares / transitions as f64, accepted))
    }

    /// One transition. Returns whether its proposal was accepted.
    fn transition(&self, chain: &mut Chain<'_>, steps: usize) -> Result<bool, String> {
        let Chain {
            rng,
            position,
            velocity,
            beta,
            wall_levels: levels,
            wall_rates: rates,
            residual,
        } = chain;
        velocity.mapv_inplace(|_| standard_normal(rng));
        let Some(residual) = residual else {
            self.walls.travel(position, velocity, levels, rates, TRAVEL_TIME)?;
            return Ok(true);
        };
        let jitter = TRAVEL_JITTER * (2.0 * rng.random::<f64>() - 1.0);
        let step = TRAVEL_TIME * (1.0 + jitter) / steps as f64;
        let energy = 0.5 * velocity.dot(&*velocity) - residual.value;
        residual.proposal.assign(position);
        velocity.scaled_add(0.5 * step, &residual.force);
        let mut value = residual.value;
        for kick in 1..=steps {
            self.walls
                .travel(&mut residual.proposal, velocity, levels, rates, step)?;
            let proposal = std::mem::take(&mut residual.proposal);
            let evaluated = residual.evaluate(self, &proposal, beta);
            residual.proposal = proposal;
            // A path that leaves the support is rejected whole, as is its reverse.
            let Some(evaluated) = evaluated? else {
                return Ok(false);
            };
            value = evaluated;
            let weight = if kick == steps { 0.5 } else { 1.0 };
            velocity.scaled_add(weight * step, &residual.proposal_force);
        }
        let accepted =
            rng.random::<f64>() < (energy - 0.5 * velocity.dot(&*velocity) + value).exp();
        if accepted {
            residual.value = value;
            std::mem::swap(position, &mut residual.proposal);
            std::mem::swap(&mut residual.force, &mut residual.proposal_force);
        }
        Ok(accepted)
    }
}

/// The constraints in whitened coordinates: `fᵢᵀz + gᵢ ≥ 0` with unit normals.
struct Walls {
    normals: Array2<f64>,
    offsets: Array1<f64>,
}

impl Walls {
    fn new(
        constraints: Option<&LinearInequalityConstraints>,
        center: &Array1<f64>,
        coloring: &Array2<f64>,
    ) -> Self {
        let Some(constraints) = constraints else {
            return Self {
                normals: Array2::zeros((0, center.len())),
                offsets: Array1::zeros(0),
            };
        };
        let mut normals = constraints.a.dot(coloring);
        let mut offsets = constraints.a.dot(center) - &constraints.b;
        // Equivalent positive row scalings must give the same reflections.
        // Normalize in two stages: a raw squared norm can overflow or underflow
        // when every entry and the unit normal are finite.
        for (mut normal, offset) in normals.rows_mut().into_iter().zip(&mut offsets) {
            let largest = normal.iter().fold(0.0_f64, |s, &v| s.max(v.abs()));
            if largest > 0.0 {
                normal /= largest;
                *offset /= largest;
                let norm = normal.dot(&normal).sqrt();
                normal /= norm;
                *offset /= norm;
            }
        }
        Self {
            normals: normals.as_standard_layout().into_owned(),
            offsets,
        }
    }

    /// Advance `(z, v)` along the harmonic arc for `time`, reflecting off every
    /// wall it reaches.
    ///
    /// `levels = F z` and `rates = F v` rotate with the state, so a bounce costs
    /// one product with `F`. An arc meets finitely many walls in finite time,
    /// however many that is (thousands for a cone whose mass is pressed into its
    /// apex, gam#3112). The one way the loop can fail to finish is Zeno
    /// accumulation at a wall intersection, where the clock stops advancing. Each
    /// step is then a deterministic map of the floating-point state, so the run
    /// either leaves the intersection or revisits a state exactly; the revisit is
    /// detected bit for bit and refused.
    fn travel(
        &self,
        z: &mut Array1<f64>,
        v: &mut Array1<f64>,
        levels: &mut Array1<f64>,
        rates: &mut Array1<f64>,
        time: f64,
    ) -> Result<(), String> {
        general_mat_vec_mul(1.0, &self.normals, z, 0.0, levels);
        general_mat_vec_mul(1.0, &self.normals, v, 0.0, rates);
        let mut left = time;
        let mut stalled_states: HashSet<Vec<u64>> = HashSet::new();
        while left > 0.0 {
            let mut hit: Option<(f64, usize)> = None;
            for wall in 0..self.offsets.len() {
                let horizon = hit.map_or(left, |(time, _)| time);
                if let Some(time) =
                    first_wall_hit(levels[wall], rates[wall], self.offsets[wall], horizon)
                    && hit.is_none_or(|(earliest, _)| time < earliest)
                {
                    hit = Some((time, wall));
                }
            }
            let Some((hit_time, wall)) = hit else {
                advance(z, v, left);
                return Ok(());
            };
            advance(z, v, hit_time);
            advance(levels, rates, hit_time);
            let normal = self.normals.row(wall);
            let change = -2.0 * rates[wall];
            v.scaled_add(change, &normal);
            general_mat_vec_mul(change, &self.normals, &normal, 1.0, rates);
            let before = left;
            left -= hit_time;
            if left < before {
                stalled_states.clear();
            } else if !stalled_states
                .insert(z.iter().chain(v.iter()).map(|x| x.to_bits()).collect())
            {
                return Err(format!(
                    "reflective HMC: Zeno cycle at a wall intersection; reflections returned to \
                     an earlier state without advancing the travel clock ({left:.6} of \
                     {time:.6} left)"
                ));
            }
        }
        Ok(())
    }
}

/// Refuse a point outside `A x ≥ b` beyond the solver's feasibility contract: a
/// scaled violation `(aᵢᵀx − bᵢ)/‖aᵢ‖` above `PRIMAL_FEASIBILITY_TOL`, a zero
/// row being infeasible iff `bᵢ > 0`.
fn check_feasible(
    point: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
    what: &str,
) -> Result<(), String> {
    let (a, b) = (&constraints.a, &constraints.b);
    let feasibility_tol = gam_problem::PRIMAL_FEASIBILITY_TOL;
    for i in 0..a.nrows() {
        let row_scale = a.row(i).iter().fold(0.0_f64, |s, &v| s.max(v.abs()));
        let scaled_slack = if row_scale > 0.0 {
            let unit_norm = a
                .row(i)
                .iter()
                .map(|&v| (v / row_scale) * (v / row_scale))
                .sum::<f64>()
                .sqrt();
            let unit_dot = a
                .row(i)
                .iter()
                .zip(point.iter())
                .map(|(&v, &x)| (v / row_scale) * x)
                .sum::<f64>();
            (unit_dot - b[i] / row_scale) / unit_norm
        } else if b[i] > 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        if !(scaled_slack >= -feasibility_tol) {
            return Err(format!(
                "reflective HMC: {what} violates constraint row {i} \
                 (scaled slack {scaled_slack:.3e}, contract tolerance {feasibility_tol:.3e})"
            ));
        }
    }
    Ok(())
}

/// First time `t ∈ (0, t_max]` at which the constraint value
/// `c(t) = u cos t + w sin t + g` crosses zero *downward* (feasible → wall),
/// or `None` if the arc never reaches the wall within `t_max`.
///
/// `c(0) = u + g ≥ 0` at a feasible position. The Gaussian center may be
/// infeasible (`g < 0`), and the particle may start exactly on a wall.
#[inline]
fn first_wall_hit(u: f64, w: f64, g: f64, t_max: f64) -> Option<f64> {
    // Positive rescaling of a constraint must not change its impact time.
    // Normalize before products so finite large row scales cannot overflow.
    let scale = u.abs().max(w.abs()).max(g.abs());
    if scale == 0.0 {
        return None;
    }
    let u = u / scale;
    let w = w / scale;
    let g = g / scale;
    let c0 = u + g;
    if c0 <= 0.0 && w < 0.0 {
        return Some(0.0);
    }

    // On our quarter-period arc, s = tan(t/2) is finite and nonnegative.
    // Multiplying c(t) by 1+s² gives
    //     (g-u)s² + 2ws + (u+g) = 0.
    // Select the root with negative derivative. Rationalizing it when w<0
    // avoids cancellation near t=0; adding atan2 and acos instead can erase
    // such a hit, while wrapping a small positive time skips a real impact.
    let a = g - u;
    let discriminant = w.mul_add(w, -a * c0);
    if discriminant < 0.0 {
        return None;
    }
    let root = discriminant.sqrt();
    let s = if w < 0.0 {
        c0 / (-w + root)
    } else if a < 0.0 {
        (-w - root) / a
    } else {
        return None;
    };
    let t = 2.0 * s.max(0.0).atan();
    if t <= t_max { Some(t) } else { None }
}

/// In-place harmonic advance: `z ← z cos t + v sin t`, `v ← −z sin t + v cos t`.
#[inline]
fn advance(z: &mut Array1<f64>, v: &mut Array1<f64>, t: f64) {
    if t == 0.0 {
        return;
    }
    let (st, ct) = t.sin_cos();
    for k in 0..z.len() {
        let zk = z[k];
        let vk = v[k];
        z[k] = zk * ct + vk * st;
        v[k] = -zk * st + vk * ct;
    }
}

/// Box–Muller standard-normal draw.
#[inline]
pub(crate) fn standard_normal<R: rand::Rng + ?Sized>(rng: &mut R) -> f64 {
    // `random::<f64>()` lies in [0, 1); its complement lies in (0, 1], so `ln u1` is finite.
    let u1 = 1.0 - rng.random::<f64>();
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// Draws from `N(center, φ·H⁻¹)` truncated to `{β : A β ≥ b}`.
    fn sample_truncated_gaussian_posterior(
        center: &Array1<f64>,
        feasible_start: &Array1<f64>,
        penalized_hessian: &Array2<f64>,
        sqrt_phi: f64,
        constraints: &LinearInequalityConstraints,
        n_samples: usize,
        seed: u64,
    ) -> Result<HmcDraws, String> {
        let reference = GaussianReference {
            center,
            penalized_hessian,
            sqrt_scale: sqrt_phi,
        };
        sample_reflective_hmc(
            &reference,
            feasible_start,
            Some(constraints),
            None,
            n_samples,
            seed,
        )
    }

    fn constraints(a: Array2<f64>, b: Array1<f64>) -> LinearInequalityConstraints {
        LinearInequalityConstraints::new(a, b).expect("valid constraints")
    }

    #[test]
    fn wall_hit_keeps_positive_times_below_the_old_slack_threshold() {
        let expected = (1e-6_f64 / 1e8).atan();
        let actual = first_wall_hit(1e-6, -1e8, 0.0, TRAVEL_TIME).expect("early hit");
        assert!((actual / expected - 1.0).abs() < 1e-14);
    }

    #[test]
    fn wall_hit_is_invariant_to_positive_constraint_rescaling() {
        // cos(t) - sin(t) = 0 first crosses downward at pi/4.
        for scale in [1e-200, 1.0, 1e200] {
            let t = first_wall_hit(scale, -scale, 0.0, TRAVEL_TIME).expect("hit");
            assert!((t - std::f64::consts::FRAC_PI_4).abs() < 1e-14);
        }
    }

    #[test]
    fn wall_hit_handles_an_infeasible_center_and_an_inward_launch() {
        // Starting at z=1 with wall z>=1, the next return solves
        // cos(t) + v sin(t) = 1, hence t=2 atan(v).
        for velocity in [1e-14, 0.25, 0.5] {
            let t = first_wall_hit(1.0, velocity, -1.0, TRAVEL_TIME).expect("return hit");
            assert!((t / (2.0 * velocity.atan()) - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn zeno_cycle_at_a_wall_intersection_is_refused() {
        // `z ≥ 0` and `z ≤ 0` meet in a single point: every reflection is
        // instantaneous and the velocity flips back and forth forever.
        let walls = Walls {
            normals: array![[1.0], [-1.0]],
            offsets: array![0.0, 0.0],
        };
        let error = walls
            .travel(
                &mut array![0.0],
                &mut array![-2.0],
                &mut array![0.0, 0.0],
                &mut array![0.0, 0.0],
                TRAVEL_TIME,
            )
        .expect_err("a trajectory whose clock cannot advance never completes its travel time");
        assert!(error.contains("Zeno cycle"));
    }

    #[test]
    fn apex_of_a_narrow_wedge_completes_thousands_of_reflections() {
        // gam#3112: a shape cone with its unconstrained center far outside
        // presses the mass into the apex, where a billiard in a wedge of
        // angle θ reflects O(π/θ) times per excursion. A fixed reflection
        // budget refused these trajectories; the time integration completes
        // them and every draw stays inside the wedge.
        let theta: f64 = 1e-3;
        let apex = 30.0;
        // Walls through (apex, 0): z₂ ≥ 0 and z₁ sin θ − z₂ cos θ ≥ apex sin θ.
        let a = array![[0.0, 1.0], [theta.sin(), -theta.cos()]];
        let b = array![0.0, apex * theta.sin()];
        let draws = sample_truncated_gaussian_posterior(
            &array![0.0, 0.0],
            &array![apex, 0.0],
            &Array2::eye(2),
            1.0,
            &constraints(a.clone(), b.clone()),
            50,
            7,
        )
        .expect("apex-pressed wedge draws")
        .into_stacked();
        for row in draws.rows() {
            let slack = a.dot(&row) - &b;
            assert!(
                slack.iter().all(|&s| s >= -1e-9),
                "draw {row} left the wedge (slack {slack})"
            );
        }
    }

    #[test]
    fn posterior_draws_are_invariant_to_extreme_constraint_row_scales() {
        let draw = |scale| {
            sample_truncated_gaussian_posterior(
                &array![0.0],
                &array![0.0],
                &array![[1.0]],
                1.0,
                &constraints(array![[scale]], array![0.0]),
                16,
                734,
            )
            .expect("rescaled half-normal sampler")
            .into_stacked()
        };
        let expected = draw(1.0);
        for scale in [1e-200, 1e200] {
            assert_eq!(draw(scale), expected);
        }
        assert!(expected.iter().all(|&value| value >= 0.0));
    }

    /// Every draw must satisfy `A β ≥ b` exactly (the reflective dynamics only
    /// ever advance *to* a wall, never through it).
    fn assert_all_feasible(samples: &Array2<f64>, c: &LinearInequalityConstraints) {
        for k in 0..samples.nrows() {
            let beta = samples.row(k).to_owned();
            let slack = c.a.dot(&beta) - &c.b;
            for (i, s) in slack.iter().enumerate() {
                assert!(
                    *s >= -1e-8,
                    "draw {k} violates constraint {i}: slack {s} (β = {beta})"
                );
            }
        }
    }

    /// With a *loose* (non-binding) constraint the truncated Gaussian must
    /// reproduce the un-truncated `N(mode, φ·H⁻¹)`: sample mean ≈ mode and
    /// sample covariance ≈ φ·H⁻¹.
    #[test]
    fn loose_constraint_recovers_unconstrained_gaussian() {
        // H = [[4, 1],[1, 3]], φ = 1 → Σ = H⁻¹ = 1/11 [[3,-1],[-1,4]].
        let h = array![[4.0, 1.0], [1.0, 3.0]];
        let mode = array![0.5, -0.3];
        // β₀ ≥ −1000: utterly non-binding at this mode/scale.
        let c = constraints(array![[1.0, 0.0]], array![-1000.0]);
        let n = 30_000;
        let s = sample_truncated_gaussian_posterior(&mode, &mode, &h, 1.0, &c, n, 20240613)
            .expect("sampler")
            .into_stacked();
        assert_all_feasible(&s, &c);

        let mean = s.mean_axis(ndarray::Axis(0)).unwrap();
        assert!((mean[0] - 0.5).abs() < 0.02, "mean0 {} ", mean[0]);
        assert!((mean[1] + 0.3).abs() < 0.02, "mean1 {}", mean[1]);

        // Sample covariance vs Σ = H⁻¹.
        let det = 4.0 * 3.0 - 1.0;
        let sigma = array![[3.0 / det, -1.0 / det], [-1.0 / det, 4.0 / det]];
        let rows = s.nrows();
        let mut cov = Array2::<f64>::zeros((2, 2));
        for k in 0..rows {
            let d0 = s[(k, 0)] - mean[0];
            let d1 = s[(k, 1)] - mean[1];
            cov[(0, 0)] += d0 * d0;
            cov[(0, 1)] += d0 * d1;
            cov[(1, 1)] += d1 * d1;
        }
        cov.mapv_inplace(|v| v / (rows as f64 - 1.0));
        cov[(1, 0)] = cov[(0, 1)];
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (cov[(i, j)] - sigma[(i, j)]).abs() < 0.01,
                    "cov[{i},{j}] {} vs Σ {}",
                    cov[(i, j)],
                    sigma[(i, j)]
                );
            }
        }
    }

    /// Active lower bound `β ≥ 0` with the mode pinned to the boundary: the
    /// posterior is a half-normal. Check feasibility and the analytic half-normal
    /// moments E = σ√(2/π), Var = σ²(1 − 2/π).
    #[test]
    fn active_lower_bound_is_half_normal() {
        // Σ = φ·H⁻¹ = 1/h. Pick σ = 2 → h = 0.25, φ = 1.
        let sigma = 2.0_f64;
        let h = array![[1.0 / (sigma * sigma)]];
        let mode = array![0.0]; // pinned on the boundary (active constraint)
        let c = constraints(array![[1.0]], array![0.0]); // β ≥ 0
        let n = 100_000;
        let s = sample_truncated_gaussian_posterior(&mode, &mode, &h, 1.0, &c, n, 7)
            .expect("sampler")
            .into_stacked();
        assert_all_feasible(&s, &c);

        let col = s.column(0);
        let mean = col.mean().unwrap();
        let var = col.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (col.len() as f64 - 1.0);
        let two_over_pi = 2.0 / std::f64::consts::PI;
        let expect_mean = sigma * two_over_pi.sqrt();
        let expect_var = sigma * sigma * (1.0 - two_over_pi);
        assert!(
            (mean - expect_mean).abs() < 0.02,
            "half-normal mean {mean} vs {expect_mean}"
        );
        assert!(
            (var - expect_var).abs() < 0.05,
            "half-normal var {var} vs {expect_var}"
        );
        assert!(col.iter().all(|&v| v >= 0.0), "a draw escaped β ≥ 0");
    }

    /// #2245 finding 20: an INFEASIBLE unconstrained center `N(−1, 1)`
    /// truncated to `β ≥ 0` has mean `−1 + φ(1)/(1−Φ(1)) ≈ 0.52514`, not the
    /// half-normal `√(2/π) ≈ 0.79788` produced by re-centring at the boundary
    /// KKT mode. The feasible start is the boundary mode `0`.
    #[test]
    fn infeasible_center_matches_truncated_normal_mean() {
        let h = array![[1.0]]; // σ = 1
        let center = array![-1.0];
        let start = array![0.0];
        let c = constraints(array![[1.0]], array![0.0]); // β ≥ 0
        let n = 100_000;
        let s = sample_truncated_gaussian_posterior(&center, &start, &h, 1.0, &c, n, 424242)
            .expect("sampler")
            .into_stacked();
        assert_all_feasible(&s, &c);
        let mean = s.column(0).mean().unwrap();
        let expect = 0.525_135_7; // −1 + φ(1)/(1−Φ(1))
        assert!(
            (mean - expect).abs() < 0.02,
            "truncated-normal mean {mean} vs analytic {expect}"
        );
        let half_normal = (2.0 / std::f64::consts::PI).sqrt();
        assert!(
            (mean - half_normal).abs() > 0.2,
            "mean {mean} matches the boundary-centred half-normal — center regression"
        );
    }

    /// √φ scales the posterior covariance: doubling φ (×4 covariance) widens the
    /// half-normal moments by the same factor.
    #[test]
    fn dispersion_scales_covariance() {
        let h = array![[1.0]];
        let mode = array![0.0];
        let c = constraints(array![[1.0]], array![0.0]);
        let n = 100_000;
        let sqrt_phi = 2.0; // φ = 4 → σ = sqrt(φ/h) = 2.
        let s = sample_truncated_gaussian_posterior(&mode, &mode, &h, sqrt_phi, &c, n, 99)
            .expect("sampler")
            .into_stacked();
        let mean = s.column(0).mean().unwrap();
        let expect = 2.0 * (2.0 / std::f64::consts::PI).sqrt();
        assert!(
            (mean - expect).abs() < 0.03,
            "scaled mean {mean} vs {expect}"
        );
    }

    /// A monotone-cone style polytope: several coordinate lower bounds
    /// `γ_j ≥ 0` with a correlated Hessian. Every draw must lie in the cone.
    #[test]
    fn monotone_cone_draws_stay_feasible() {
        let p = 6;
        // SPD Hessian: coord 0 (the free coord) is decoupled so its marginal is
        // a clean unconstrained check; coords 1..p are tridiagonally correlated
        // *and* truncated, stressing the reflective dynamics under correlation.
        let mut h = Array2::<f64>::eye(p);
        for i in 0..p {
            h[(i, i)] = 3.0;
            if i >= 1 && i + 1 < p {
                h[(i, i + 1)] = 0.7;
                h[(i + 1, i)] = 0.7;
            }
        }
        // Mode: first coord free, the rest pinned to the cone vertex (active).
        let mode = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        // γ_j ≥ 0 for j = 1..p (a monotone-increasing reparam cone).
        let mut a = Array2::<f64>::zeros((p - 1, p));
        for r in 0..(p - 1) {
            a[(r, r + 1)] = 1.0;
        }
        let c = constraints(a, Array1::zeros(p - 1));
        let n = 40_000;
        let s = sample_truncated_gaussian_posterior(&mode, &mode, &h, 1.0, &c, n, 31337)
            .expect("sampler")
            .into_stacked();
        assert_eq!(s.dim(), (n * CHAINS, p));
        assert_all_feasible(&s, &c);
        // The free coordinate is unconstrained → its sample mean tracks the mode.
        assert!((s.column(0).mean().unwrap() - 1.0).abs() < 0.05);
    }

    /// An interior two-sided box `min ≤ β ≤ max` with a *centred* mode: draws
    /// stay strictly inside, and by symmetry the truncated mean equals the mode.
    /// (A mode placed near a wall would pull the truncated mean off the mode —
    /// the truncation is then asymmetric — so the mode is centred here.)
    #[test]
    fn interior_box_keeps_draws_in_interval() {
        let h = array![[44.0]]; // σ ≈ 0.151 → both walls ~3.3σ away
        let mode = array![0.5];
        // β ≥ 0 and −β ≥ −1  ⟺  0 ≤ β ≤ 1.
        let c = constraints(array![[1.0], [-1.0]], array![0.0, -1.0]);
        let n = 40_000;
        let s = sample_truncated_gaussian_posterior(&mode, &mode, &h, 1.0, &c, n, 5)
            .expect("sampler")
            .into_stacked();
        assert_all_feasible(&s, &c);
        assert!(s.column(0).iter().all(|&v| v > 0.0 && v < 1.0));
        // Symmetric truncation around the centred mode ⇒ mean ≈ 0.5.
        assert!((s.column(0).mean().unwrap() - 0.5).abs() < 0.01);
    }

    /// #3380: neither the chain starts nor the burn-in may leak into the kept
    /// draws. With the mode ON the bound of a 1-D truncated normal `N(−1, 1)`,
    /// `β ≥ 0`, and the fewest kept draws, the replicate draw means over
    /// independent seeds must average to the closed-form truncated mean
    /// `−1 + φ(1)/(1−Φ(1))`. Replicates are independent, so their own spread
    /// gives the standard error with no assumed autocorrelation time, and the
    /// two-sided z level is the one a correct sampler exceeds with probability
    /// `1/R` over `R` replicates. Chains kept from the boundary mode average
    /// about `0.35` here, some 17 standard errors low.
    #[test]
    fn boundary_mode_does_not_bias_the_mean_of_few_draws() {
        use statrs::distribution::{Continuous, ContinuousCDF, Normal};
        let normal = Normal::new(0.0, 1.0).expect("standard normal");
        let expect = -1.0 + normal.pdf(1.0) / (1.0 - normal.cdf(1.0));
        let c = constraints(array![[1.0]], array![0.0]); // β ≥ 0
        let replicates = 400_u64;
        let means: Vec<f64> = (0..replicates)
            .map(|seed| {
                let draws = sample_truncated_gaussian_posterior(
                    &array![-1.0],
                    &array![0.0],
                    &array![[1.0]],
                    1.0,
                    &c,
                    4,
                    seed,
                )
                .expect("sampler");
                assert!(draws.warmup_transitions > 0, "the chains ran no burn-in");
                draws.chains.mean().expect("draws")
            })
            .collect();
        let r = replicates as f64;
        let grand = means.iter().sum::<f64>() / r;
        let spread = (means.iter().map(|m| (m - grand).powi(2)).sum::<f64>() / (r - 1.0)).sqrt();
        let z = (grand - expect) / (spread / r.sqrt());
        let level = normal.inverse_cdf(1.0 - 0.5 / r);
        assert!(
            z.abs() < level,
            "mean of {replicates} four-draw replicates {grand} vs truncated mean {expect}: \
             z = {z} beyond the {level} level"
        );
    }
    /// Two bounds that hold a mode against an indefinite curvature (gam#4638). Before the cut the
    /// Gaussian is some fifty times wider than what is left of it. The draws have the mean and the
    /// spread of the law, integrated over the quadrant in units of `1/μ`, and keep the bounds.
    #[test]
    fn draws_of_a_mode_held_by_its_bounds_follow_its_law_4638() {
        let multipliers = [2.0_f64, 3.0];
        let own = [[-0.1_f64, 0.3], [0.3, 1.0]];
        let c = constraints(Array2::eye(2), array![0.0, 0.0]);
        let gradient = array![multipliers[0], multipliers[1]];
        let precision = gam_solve::constrained_posterior::raised_precision(
            &c.a,
            &c.b,
            &array![0.0, 0.0],
            &gradient,
            &Array2::from_shape_fn((2, 2), |(i, j)| own[i][j] * multipliers[i] * multipliers[j]),
        )
        .expect("the multipliers hold both bounds")
        .expect("the curvature is indefinite")
        .precision;
        let determinant = precision[[0, 0]] * precision[[1, 1]] - precision[[0, 1]].powi(2);
        let center = array![
            -(precision[[1, 1]] * gradient[0] - precision[[0, 1]] * gradient[1]) / determinant,
            -(precision[[0, 0]] * gradient[1] - precision[[0, 1]] * gradient[0]) / determinant
        ];
        let draws = sample_truncated_gaussian_posterior(&center, &array![0.5, 0.3], &precision, 1.0, &c, 4000, 7)
            .expect("the sampler runs")
            .into_stacked();
        assert!(draws.iter().all(|&value| value >= 0.0), "a draw leaves the bounds");

        let (steps, end) = (800_usize, 40.0);
        let weight = |k: usize| if k == 0 || k == steps { 1.0 } else if k % 2 == 1 { 4.0 } else { 2.0 };
        let x = |i: usize, j: usize| precision[[i, j]] / (multipliers[i] * multipliers[j]);
        let (mut mass, mut first, mut second) = (0.0, [0.0; 2], [0.0; 2]);
        for i in 0..=steps {
            for j in 0..=steps {
                let e = [end * i as f64 / steps as f64, end * j as f64 / steps as f64];
                let quadratic = x(0, 0) * e[0] * e[0] + 2.0 * x(0, 1) * e[0] * e[1] + x(1, 1) * e[1] * e[1];
                let density = weight(i) * weight(j) * (-e[0] - e[1] - 0.5 * quadratic).exp();
                mass += density;
                for k in 0..2 {
                    first[k] += density * e[k];
                    second[k] += density * e[k] * e[k];
                }
            }
        }
        for k in 0..2 {
            let mean = first[k] / mass;
            let spread = (second[k] / mass - mean * mean).sqrt();
            let column = draws.column(k).mapv(|value| value * multipliers[k]);
            let got = (column.mean().expect("draws"), column.std(1.0));
            println!("bound {k}: draws {got:.4?}, law ({mean:.4}, {spread:.4})");
            assert!((got.0 / mean - 1.0).abs() <= 0.05, "bound {k}: mean {} against {mean}", got.0);
            assert!((got.1 / spread - 1.0).abs() <= 0.05, "bound {k}: spread {} against {spread}", got.1);
        }
    }

    /// `log G` for `G ~ Gamma(shape, 1)` has density `∝ exp(shape·u − eᵘ)`, mean
    /// `ψ(shape)` and variance `ψ′(shape)`. The coefficients are a correlated
    /// linear map of two of them, which the reference must whiten.
    const LOG_GAMMA_SHAPES: [f64; 2] = [1.5, 6.0];

    fn log_gamma_mix() -> Array2<f64> {
        array![[1.0, 0.4], [-0.5, 2.0]]
    }

    /// Draws of `u`, whose coefficients are `β = M u`.
    fn log_gamma_draws(
        constraints: Option<&LinearInequalityConstraints>,
        n_samples: usize,
        seed: u64,
    ) -> (Array2<f64>, HmcDraws) {
        let mix = log_gamma_mix();
        let det = mix[[0, 0]] * mix[[1, 1]] - mix[[0, 1]] * mix[[1, 0]];
        let unmix = array![[mix[[1, 1]], -mix[[0, 1]]], [-mix[[1, 0]], mix[[0, 0]]]] / det;
        // The mode of `shape·u − eᵘ` is `log shape`, with curvature `shape`.
        let shapes = Array1::from(LOG_GAMMA_SHAPES.to_vec());
        let center = mix.dot(&shapes.mapv(f64::ln));
        let hessian = unmix.t().dot(&Array2::from_diag(&shapes)).dot(&unmix);
        let start = match constraints {
            None => center.clone(),
            Some(_) => mix.dot(&array![1.0, 1.0]),
        };
        let evaluator = || -> LogDensity<'_> {
            let unmix = unmix.clone();
            let shapes = shapes.clone();
            Box::new(move |beta, gradient| {
                let u = unmix.dot(beta);
                let force = &shapes - &u.mapv(f64::exp);
                gradient.assign(&unmix.t().dot(&force));
                Ok(Some(shapes.dot(&u) - u.mapv(f64::exp).sum()))
            })
        };
        let draws = sample_reflective_hmc(
            &GaussianReference {
                center: &center,
                penalized_hessian: &hessian,
                sqrt_scale: 1.0,
            },
            &start,
            constraints,
            Some(&evaluator),
            n_samples,
            seed,
        )
        .expect("log-gamma sampler");
        let stacked = draws
            .chains
            .clone()
            .into_shape_with_order((CHAINS * n_samples, 2))
            .expect("stacked draws");
        (stacked.dot(&unmix.t()), draws)
    }

    /// Two-sided bound of `z` standard errors on the mean of `values`, the error
    /// taken from non-overlapping batch means.
    fn assert_mean(values: &[f64], expected: f64, z: f64, what: &str) {
        let batches = 50;
        let size = values.len() / batches;
        let means: Vec<f64> = values
            .chunks_exact(size)
            .map(|batch| batch.iter().sum::<f64>() / size as f64)
            .collect();
        let mean = means.iter().sum::<f64>() / batches as f64;
        let spread = (means.iter().map(|m| (m - mean).powi(2)).sum::<f64>()
            / (batches as f64 - 1.0))
            .sqrt();
        let error = spread / (batches as f64).sqrt();
        assert!(
            (mean - expected).abs() < z * error,
            "{what}: {mean} against {expected}, standard error {error}"
        );
    }

    #[test]
    fn a_residual_potential_is_sampled_exactly() {
        use statrs::function::gamma::digamma;
        let (u, draws) = log_gamma_draws(None, 20_000, 11);
        assert!(
            draws.accepted > CHAINS * 20_000 / 2,
            "only {} proposals were accepted",
            draws.accepted
        );
        for (j, shape) in LOG_GAMMA_SHAPES.into_iter().enumerate() {
            let column = u.column(j).to_vec();
            let mean = digamma(shape);
            assert_mean(&column, mean, 5.0, "mean of log G");
            // ψ′(a) = ψ′(a + n) + Σ_{k<n} (a + k)⁻², and ψ′(x) → 1/x + 1/(2x²) + 1/(6x³).
            let shifts = 1000;
            let far = shape + shifts as f64;
            let trigamma = (0..shifts).map(|k| (shape + k as f64).powi(-2)).sum::<f64>()
                + far.recip()
                + 0.5 * far.powi(-2)
                + far.powi(-3) / 6.0;
            let squares: Vec<f64> = column.iter().map(|v| (v - mean).powi(2)).collect();
            assert_mean(&squares, trigamma, 5.0, "variance of log G");
        }
    }

    /// `u₀ ≥ 0` truncates `G₀` to `[1, ∞)`, where
    /// `E G₀ = a Q(a + 1, 1) / Q(a, 1)` with `Q` the regularized upper incomplete
    /// gamma function. `G₁` is independent and keeps its mean.
    #[test]
    fn a_residual_potential_is_sampled_exactly_on_a_half_space() {
        use statrs::function::gamma::gamma_ur;
        let mix = log_gamma_mix();
        let det = mix[[0, 0]] * mix[[1, 1]] - mix[[0, 1]] * mix[[1, 0]];
        let wall = constraints(array![[mix[[1, 1]] / det, -mix[[0, 1]] / det]], array![0.0]);
        let (u, _) = log_gamma_draws(Some(&wall), 20_000, 12);
        assert!(u.column(0).iter().all(|&value| value >= -1e-12));
        let [truncated, free] = LOG_GAMMA_SHAPES;
        let gammas = |j: usize| u.column(j).iter().map(|v| v.exp()).collect::<Vec<_>>();
        assert_mean(
            &gammas(0),
            truncated * gamma_ur(truncated + 1.0, 1.0) / gamma_ur(truncated, 1.0),
            5.0,
            "mean of the truncated G",
        );
        assert_mean(&gammas(1), free, 5.0, "mean of the free G");
    }

    /// `Gamma(3, 1)` has its mode at 2 with curvature ½, so 8 % of the reference's
    /// draws fall below zero, where there is no density and no wall says so.
    fn gamma_draws(support: &(dyn Fn(f64) -> bool + Sync), seed: u64) -> Result<HmcDraws, String> {
        let evaluator = || -> LogDensity<'_> {
            Box::new(move |beta, gradient| {
                let x = beta[0];
                gradient[0] = 2.0 / x - 1.0;
                Ok(support(x).then(|| 2.0 * x.ln() - x))
            })
        };
        sample_reflective_hmc(
            &GaussianReference {
                center: &array![2.0],
                penalized_hessian: &array![[0.5]],
                sqrt_scale: 1.0,
            },
            &array![2.0],
            None,
            Some(&evaluator),
            20_000,
            seed,
        )
    }

    #[test]
    fn a_support_without_walls_is_sampled_exactly() {
        let draws = gamma_draws(&|x| x > 0.0, 13).expect("gamma draws");
        let values = draws.chains.iter().copied().collect::<Vec<_>>();
        assert!(values.iter().all(|&x| x > 0.0));
        assert_mean(&values, 3.0, 5.0, "mean of G");
        let squares = values.iter().map(|x| (x - 3.0).powi(2)).collect::<Vec<_>>();
        assert_mean(&squares, 3.0, 5.0, "variance of G");
    }

    /// Chains that reject every proposal all stay at the mode. Their draws agree
    /// perfectly, and are not the posterior.
    #[test]
    fn chains_that_never_move_are_refused() {
        let error = gamma_draws(&|x| (x - 2.0).abs() < 1e-9, 14).expect_err("no chain moved");
        assert!(error.contains("R-hat inf"), "{error}");
    }

    /// Draws without the points at which the density could not be computed would be those of
    /// another posterior.
    #[test]
    fn a_failed_evaluation_ends_the_draws_with_its_reason() {
        let evaluator = || -> LogDensity<'_> {
            Box::new(|beta, gradient| {
                if beta[0] > 1.0 {
                    return Err("no value above one".to_string());
                }
                gradient[0] = -beta[0];
                Ok(Some(-0.5 * beta[0].powi(2)))
            })
        };
        let reference = GaussianReference {
            center: &array![0.0],
            penalized_hessian: &array![[1.0]],
            sqrt_scale: 1.0,
        };
        let error =
            sample_reflective_hmc(&reference, &array![0.0], None, Some(&evaluator), 1000, 15)
                .expect_err("a chain got there");
        assert_eq!(error, "no value above one");
    }

    /// Every variance of a Gaussian whose scales differ by `10⁴` is recovered from a
    /// reference that has four of the five wrong by four times, so the draws come from
    /// a refitted metric far from the identity.
    #[test]
    fn every_variance_of_unequal_scales_is_recovered_from_a_wrong_reference() {
        let scales = array![0.01, 0.1, 1.0, 10.0, 100.0];
        let precision = scales.mapv(|scale: f64| scale.powi(-2));
        let center = Array1::<f64>::zeros(scales.len());
        let hessian = Array2::from_diag(&(&precision * &array![4.0, 0.25, 1.0, 0.25, 4.0]));
        let evaluator = || -> LogDensity<'_> {
            let precision = precision.clone();
            Box::new(move |beta, gradient| {
                gradient.assign(&-(beta * &precision));
                Ok(Some(0.5 * beta.dot(gradient)))
            })
        };
        let draws = sample_reflective_hmc(
            &GaussianReference {
                center: &center,
                penalized_hessian: &hessian,
                sqrt_scale: 1.0,
            },
            &center,
            None,
            Some(&evaluator),
            4000,
            20,
        )
        .expect("draws")
        .chains;
        // The mean is known to be zero, so x²/σ² has mean 1 and variance 2.
        let squares = &draws * &draws * &precision;
        for (axis, (_, ess)) in split_rhat_and_ess(squares.view()).into_iter().enumerate() {
            let ratio = squares.index_axis(Axis(2), axis).mean().expect("draws");
            let band = 5.0 * (2.0 / ess).sqrt();
            assert!(band < 0.4, "scale {}: band {band} is too wide", scales[axis]);
            assert!(
                (ratio - 1.0).abs() < band,
                "scale {}: sampled over true variance {ratio}, band {band}",
                scales[axis]
            );
        }
    }

    #[test]
    fn a_seed_reproduces_its_draws() {
        let draws = |seed| log_gamma_draws(None, 50, seed).0;
        assert_eq!(draws(3), draws(3));
        assert_ne!(draws(3), draws(4));
    }

    #[test]
    fn the_cheapest_step_count_minimizes_gradients_per_effective_draw() {
        assert_eq!(cheapest_steps(2, 1.0), 2);
        for (steps, rejection) in [(2, 0.1), (2, 0.6), (4, 0.01), (3, 0.4), (8, 0.99)] {
            let kappa = rejection * (steps * steps) as f64;
            let cost = |s: usize| {
                let x = kappa / (s * s) as f64;
                if x < 1.0 {
                    s as f64 * (1.0 + x) / (1.0 - x)
                } else {
                    f64::INFINITY
                }
            };
            let best = (FEWEST_KICKS..100).min_by(|&a, &b| cost(a).total_cmp(&cost(b)));
            let repeats = (1.0 + rejection) / (1.0 - rejection);
            assert_eq!(Some(cheapest_steps(steps, repeats)), best);
        }
    }

    /// Draws of the reference leave it alone, and draws of a wider, shifted Gaussian
    /// move it there. Independent draws of the reference move it in a ninth of all
    /// seeds, by chance and to no harm, so the seed is one where they do not.
    #[test]
    fn a_window_moves_the_reference_only_when_it_tells_them_apart() {
        let coloring = array![[2.0, 0.0], [-1.0, 0.5]];
        let inverse = array![[0.5, 0.0], [1.0, 2.0]];
        let laplace = Frame::new(array![3.0, -4.0], &coloring, &inverse);
        let mut rng = StdRng::seed_from_u64(5);
        let len = 2000;
        let mut window = |stretch: &Array2<f64>, shift: &Array1<f64>| {
            let mut draws = Array3::<f64>::zeros((CHAINS, len, 2));
            for mut draw in draws.lanes_mut(Axis(2)) {
                let normal = Array1::from_shape_fn(2, |_| standard_normal(&mut rng));
                let z = stretch.dot(&normal) + shift;
                draw.assign(&(&laplace.center + &coloring.dot(&z)));
            }
            draws
        };
        let ess = (CHAINS * len) as f64;
        let same = window(&Array2::eye(2), &Array1::zeros(2));
        assert!(fit_reference(&laplace, &same, ess).is_none());

        let (stretch, shift) = (array![[3.0, 0.0], [1.0, 0.5]], array![1.5, -0.5]);
        let fitted = fit_reference(&laplace, &window(&stretch, &shift), ess).expect("a new frame");
        let factor = coloring.dot(&stretch);
        let covariance = factor.dot(&factor.t());
        let got = fitted.coloring.dot(&fitted.coloring_t);
        for ((i, j), value) in covariance.indexed_iter() {
            let scale = (covariance[[i, i]] * covariance[[j, j]]).sqrt();
            assert!(
                (got[[i, j]] - value).abs() < 0.12 * scale,
                "{got} against {covariance}"
            );
        }
        let center = &laplace.center + &coloring.dot(&shift);
        for j in 0..2 {
            let error = (covariance[[j, j]] / ess).sqrt();
            assert!((fitted.center[j] - center[j]).abs() < 5.0 * error);
        }
        let identity = fitted.inverse.dot(&fitted.coloring);
        for ((i, j), value) in identity.indexed_iter() {
            assert!((value - f64::from(u8::from(i == j))).abs() < 1e-12);
        }
    }
}
