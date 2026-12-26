//! The latent covariance an event-history fit reports, and the covariance
//! score that grows its rank.
//!
//! The atoms have unit variance, so with loadings `A` (marks × atoms) and
//! rates `r_k` the latent part of the log-intensities has covariance
//!
//! ```text
//! C(Δ) = A diag(e^{−r_k |Δ|}) Aᵀ,        C(0) = A Aᵀ.
//! ```
//!
//! `C` is the scientific object: two atoms with equal rates can be rotated
//! into each other without changing the process, but `C` is invariant. The
//! loadings are its factor coordinates.
//!
//! Filtered residual products supply a cheap rate proposal. They are not
//! the curvature of the integrated likelihood once latent factors exist.
//! The fitting layer differentiates that likelihood for the actual loading
//! curvature, uses sampled directional profiles to propose a prior, and
//! compares jointly fitted ranks using the reported Laplace criterion.
//!
//! The quartic integrals below belong only to the proposal model. Products
//! of one-dimensional profiles omit cross-direction interactions; their
//! gain must not be reported as the joint model's evidence.

use super::cohort::EventHistoryError;
use faer::Side;
use gam_linalg::faer_ndarray::strict_symmetric_eigh;
use gam_linalg::roundoff::SymmetricAssembly;
use gam_math::probability::erfcx_nonnegative;
use gam_solve::exact_jet_objective::certified_newton_minimum;
use ndarray::{Array1, Array2};
use opt::{Bounds, DecrementBands, ObjectiveEvalError, SecondOrderSample, accumulation_growth};

/// `C(Δ) = Σ_k C_k e^{−r_k |Δ|}` for one covariance share `C_k = E[a_k a_kᵀ]`
/// per atom and rates in the data's time unit.
pub fn temporal_covariance(
    marks: usize,
    atom_covariances: &[Array2<f64>],
    rates: &[f64],
    lag: f64,
) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((marks, marks));
    for (share, rate) in atom_covariances.iter().zip(rates.iter()) {
        out += &(share * (-rate * lag.abs()).exp());
    }
    out
}

/// Eigenvalues (descending) and matching unit eigenvectors (columns) of a
/// symmetric matrix assembled as `assembly`, which fixes the symmetry band the
/// strict decomposition enforces.
pub(crate) fn eigenmodes(
    matrix: &Array2<f64>,
    assembly: SymmetricAssembly,
) -> Result<(Array1<f64>, Array2<f64>), EventHistoryError> {
    let n = matrix.nrows();
    if n == 0 {
        return Ok((Array1::zeros(0), Array2::zeros((0, 0))));
    }
    let (values, vectors) =
        strict_symmetric_eigh(matrix, assembly, Side::Lower).map_err(|error| {
            EventHistoryError::NumericalFailure {
                reason: format!("eigendecomposition of a {n} × {n} covariance failed: {error}"),
            }
        })?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    let sorted_values = Array1::from_iter(order.iter().map(|&i| values[i]));
    let mut sorted_vectors = Array2::<f64>::zeros((n, n));
    for (j, &i) in order.iter().enumerate() {
        sorted_vectors.column_mut(j).assign(&vectors.column(i));
    }
    Ok((sorted_values, sorted_vectors))
}

/// The participation ratio `(tr C)² / tr(C²)`: the number of equal
/// eigenvalues that would spread the same total variance as `C` does, a
/// continuous count of the directions the covariance actually uses. One for
/// a rank-one covariance, the dimension for an isotropic one, zero for the
/// zero matrix.
pub fn effective_rank(covariance: &Array2<f64>) -> f64 {
    // The ratio is scale invariant. Normalize before squaring so a change
    // of variance units cannot turn a nonzero rank into zero or NaN.
    let scale = covariance.iter().map(|c| c.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return 0.0;
    }
    let trace: f64 = covariance.diag().iter().map(|c| c / scale).sum();
    let frobenius: f64 = covariance.iter().map(|c| (c / scale).powi(2)).sum();
    trace * trace / frobenius
}

/// One subject's residual scores at the current fit.
pub(crate) struct SubjectResiduals {
    pub times: Vec<f64>,
    /// `s̄_{nd}`, index `n * marks + d`.
    pub scores: Vec<f64>,
    /// `c̄_{nd}`, index `n * marks + d`: the variance of the score.
    pub curvatures: Vec<f64>,
    /// The fourth cumulant of the score, same index: `c̄_{nd}` for a count, zero for a
    /// reading, which is Gaussian.
    pub fourth_cumulants: Vec<f64>,
    /// `(n, d, e, covariance)` of the scores of any two marks read together at node `n`:
    /// a factor of the fit makes them covary. The scores of two counts covary at second
    /// order in the node's exposure, which is left out.
    pub pairs: Vec<(usize, usize, usize, f64)>,
}

impl SubjectResiduals {
    /// `vᵀ S_n w` at every node, for the covariance `S_n` of its scores, as the sum of the `part` of
    /// each of its terms.
    fn forms(&self, v: &[f64], w: &[f64], part: fn(f64) -> f64) -> Vec<f64> {
        let own = |c: &[f64]| c.iter().zip(v).zip(w).map(|((c, v), w)| part(v * w * c)).sum::<f64>();
        let mut forms: Vec<f64> = self.curvatures.chunks_exact(v.len()).map(own).collect();
        for &(node, d, e, covariance) in &self.pairs {
            forms[node] += part(covariance * v[d] * w[e]) + part(covariance * v[e] * w[d]);
        }
        forms
    }

    /// `κ = vᵀSv`, `κ′ = 2 vᵀSv′` and `κ″ = 2 (v′ᵀSv′ + vᵀSv″)` at every node.
    fn direction_forms(&self, v: &[f64], [v1, v2]: [&[f64]; 2], part: fn(f64) -> f64) -> [Vec<f64>; 3] {
        let twice = |forms: Vec<f64>| forms.iter().map(|form| 2.0 * form).collect::<Vec<f64>>();
        let bent = self.forms(v1, v1, part).iter().zip(self.forms(v, v2, part)).map(|(a, b)| a + b).collect();
        [self.forms(v, v, part), twice(self.forms(v, v1, part)), twice(bent)]
    }

    /// The terms of the diagonal of `J` and of its two derivatives, each as the sum of its `part`s.
    fn direction_diagonal(&self, v: &[f64], [v1, v2]: [&[f64]; 2], part: fn(f64) -> f64) -> [f64; 3] {
        let mut diagonal = [0.0; 3];
        for cumulants in self.fourth_cumulants.chunks_exact(v.len()) {
            for (d, k) in cumulants.iter().enumerate() {
                diagonal[0] += part(0.5 * k * v[d].powi(4));
                diagonal[1] += part(2.0 * v[d].powi(3) * v1[d] * k);
                diagonal[2] += part(6.0 * (v[d] * v1[d]).powi(2) * k) + part(2.0 * v[d].powi(3) * v2[d] * k);
            }
        }
        diagonal
    }

    /// The relative rounding of a sum over the subject's nodes and marks, in a cohort added up in
    /// `halvings` steps, whose terms are of one sign: at most eight operations a node in the kernel's
    /// recursion, those over the nodes and marks, and the halvings.
    fn growth(&self, halvings: usize) -> f64 {
        accumulation_growth(8 * self.times.len() + self.scores.len() + self.pairs.len() + halvings)
    }
}

/// `Σ_m |t_n − t_m|^j e^{−r |t_n − t_m|} x_m` for `j = 0, 1, 2` at every
/// `n`, for a vector-valued sequence `x` of width `width`, by the
/// forward–backward recursion of the exponential kernel.
fn kernel_sums(times: &[f64], x: &[f64], width: usize, rate: f64) -> [Vec<f64>; 3] {
    let n = times.len();
    let mut forward = [
        vec![0.0; n * width],
        vec![0.0; n * width],
        vec![0.0; n * width],
    ];
    let mut backward = [
        vec![0.0; n * width],
        vec![0.0; n * width],
        vec![0.0; n * width],
    ];
    for i in 0..n {
        let (decay, delta) = if i == 0 {
            (0.0, 0.0)
        } else {
            let delta = times[i] - times[i - 1];
            ((-rate * delta).exp(), delta)
        };
        for c in 0..width {
            let idx = i * width + c;
            let prev = if i == 0 { 0 } else { (i - 1) * width + c };
            let (f0, f1, f2) = if i == 0 {
                (0.0, 0.0, 0.0)
            } else {
                (forward[0][prev], forward[1][prev], forward[2][prev])
            };
            forward[0][idx] = decay * f0 + x[idx];
            forward[1][idx] = decay * (f1 + delta * f0);
            forward[2][idx] = decay * (f2 + 2.0 * delta * f1 + delta * delta * f0);
        }
    }
    for i in (0..n).rev() {
        let (decay, delta) = if i + 1 == n {
            (0.0, 0.0)
        } else {
            let delta = times[i + 1] - times[i];
            ((-rate * delta).exp(), delta)
        };
        for c in 0..width {
            let idx = i * width + c;
            let next = if i + 1 == n { 0 } else { (i + 1) * width + c };
            let (b0, b1, b2) = if i + 1 == n {
                (0.0, 0.0, 0.0)
            } else {
                (backward[0][next], backward[1][next], backward[2][next])
            };
            backward[0][idx] = decay * b0 + x[idx];
            backward[1][idx] = decay * (b1 + delta * b0);
            backward[2][idx] = decay * (b2 + 2.0 * delta * b1 + delta * delta * b0);
        }
    }
    let mut out = forward;
    for c in 0..n * width {
        out[0][c] += backward[0][c] - x[c];
        out[1][c] += backward[1][c];
        out[2][c] += backward[2][c];
    }
    out
}

/// The sums over the subjects of the `width` numbers `own` returns for each, by halves, so that
/// their rounding grows with a subject's length and hardly with the size of the cohort.
fn over_subjects(
    subjects: &[SubjectResiduals],
    width: usize,
    own: &impl Fn(&SubjectResiduals) -> Vec<f64>,
) -> Vec<f64> {
    match subjects {
        [] => vec![0.0; width],
        [subject] => own(subject),
        _ => {
            let (left, right) = subjects.split_at(subjects.len() / 2);
            let mut sums = over_subjects(left, width, own);
            sums.iter_mut().zip(over_subjects(right, width, own)).for_each(|(sum, x)| *sum += x);
            sums
        }
    }
}

/// `M`, `dM/dρ`, `d²M/dρ²` at log-rate `ρ` (`rate = e^ρ / time_scale`).
pub(crate) fn covariance_score(
    subjects: &[SubjectResiduals],
    marks: usize,
    log_rate: f64,
    time_scale: f64,
) -> [Array2<f64>; 3] {
    let rate = log_rate.exp() / time_scale;
    let cells = marks * marks;
    let sums = over_subjects(subjects, 3 * cells, &|subject: &SubjectResiduals| {
        let sums = kernel_sums(&subject.times, &subject.scores, marks, rate);
        let mut own = vec![0.0; 3 * cells];
        for node in 0..subject.times.len() {
            for d in 0..marks {
                let s = subject.scores[node * marks + d];
                own[d * marks + d] -= subject.curvatures[node * marks + d];
                if s == 0.0 {
                    continue;
                }
                for e in 0..marks {
                    let (at, idx) = (d * marks + e, node * marks + e);
                    own[at] += s * sums[0][idx];
                    own[cells + at] -= s * sums[1][idx];
                    own[2 * cells + at] += s * sums[2][idx];
                }
            }
        }
        for &(_, d, e, covariance) in &subject.pairs {
            own[d * marks + e] -= covariance;
            own[e * marks + d] -= covariance;
        }
        own
    });
    let [m0, m1, m2] = [0, 1, 2].map(|k| Array2::from_shape_fn((marks, marks), |(d, e)| sums[k * cells + d * marks + e]));
    // Symmetrise the double sums, then chain to the log-rate.
    let symmetric = |m: &Array2<f64>| 0.5 * (m + &m.t());
    let m0 = symmetric(&m0);
    let d1 = symmetric(&m1) * rate;
    let d2 = &d1 + symmetric(&m2) * (rate * rate);
    [m0, d1, d2]
}

/// The Fisher information `J` of the variance component along the unit
/// direction `v` at `rate`, and its first two derivatives in the log-rate when
/// those of the direction, `v′` and `v″`, are supplied.
///
/// The score of the variance component `τ` along `v` at `τ = 0` is
/// `U = ½ vᵀ M v`, and `J` is twice its variance under the fitted null so
/// that the second-order evidence is `½ μ τ − ¼ J τ²`. With `S_n` the covariance of
/// the scores of node `n` and `k` a score's fourth cumulant,
///
/// ```text
/// J = Σ_{n,m} e^{−2r|t_n−t_m|} κ_n κ_m + ½ Σ_n Σ_d v_d⁴ k_{nd},
/// κ_n = vᵀ S_n v.
/// ```
///
/// The compensated score `s = y − wμ` of a counting mark has the Poisson cumulants
/// `k = c`; a reading's score is Gaussian, with `k = 0`.
///
/// The second term is the process's own diagonal — the variance a count
/// carries at a single instant — and it is what stops the standardised gain
/// from running away as the kernel narrows: the smooth part collapses to
/// `Σ_n κ_n²` there while the diagonal stays, so a kernel narrower than the
/// data's own structure buys nothing. Dropping it (the Gaussian-response
/// form of the same statistic) sends the proposal to white noise on any
/// cohort whose residuals are event spikes, which is every point process.
pub(crate) fn direction_information(
    subjects: &[SubjectResiduals],
    marks: usize,
    rate: f64,
    v: &[f64],
    v_slopes: Option<[&[f64]; 2]>,
) -> [f64; 3] {
    let sums = over_subjects(subjects, 3, &|subject: &SubjectResiduals| {
        let still = vec![0.0; marks];
        let slopes = v_slopes.unwrap_or([&still, &still]);
        // The diagonal is independent of the rate, so it moves only through `v`.
        let diagonal = subject.direction_diagonal(v, slopes, |term| term);
        let smooth = match v_slopes {
            None => {
                let kappa = subject.forms(v, v, |term| term);
                [dot(&kappa, &kernel_sums(&subject.times, &kappa, 1, 2.0 * rate)[0]), 0.0, 0.0]
            }
            Some(slopes) => {
                smooth_information(&subject.times, &subject.direction_forms(v, slopes, |term| term), rate, -2.0 * rate)
            }
        };
        smooth.iter().zip(diagonal).map(|(smooth, own)| smooth + own).collect()
    });
    [sums[0], sums[1], sums[2]]
}

/// `Σ_{n,m} e^{−2r|t_n−t_m|} κ_n κ_m` and its two derivatives in the log-rate, for `κ` and its own. The
/// kernel has the derivatives `−2r|Δ|` and `4r²Δ² − 2r|Δ|` times itself, and `turn` is `−2r`: with
/// `2r` in its place, and forms that are not negative, no term cancels another.
fn smooth_information(times: &[f64], [kappa, kappa1, kappa2]: &[Vec<f64>; 3], rate: f64, turn: f64) -> [f64; 3] {
    let sums = kernel_sums(times, kappa, 1, 2.0 * rate);
    let steepened = kernel_sums(times, kappa1, 1, 2.0 * rate);
    [
        dot(kappa, &sums[0]),
        2.0 * dot(kappa1, &sums[0]) + turn * dot(kappa, &sums[1]),
        2.0 * dot(kappa2, &sums[0])
            + 2.0 * dot(kappa1, &steepened[0])
            + 4.0 * turn * dot(kappa1, &sums[1])
            + turn * dot(kappa, &sums[1])
            + turn * turn * dot(kappa, &sums[2]),
    ]
}

/// The rounding of [`direction_information`] and of its two derivatives, for the direction as given.
///
/// Along a direction in which the scores of marks read together nearly cancel, `κ` is a small
/// remainder of large terms, and its rounding is relative to those. `J` is quadratic in `κ`, so that
/// rounding enters once and not squared: as the difference of `J` for the sizes of the forms with and
/// without it.
fn information_rounding(
    subjects: &[SubjectResiduals],
    rate: f64,
    v: &[f64],
    slopes: [&[f64]; 2],
) -> [f64; 3] {
    let halvings = subjects.len().next_power_of_two().ilog2() as usize;
    let mut rounding = [0.0; 3];
    for subject in subjects {
        let growth = subject.growth(halvings);
        let sizes: [Vec<f64>; 3] =
            subject.direction_forms(v, slopes, |term| term).map(|forms| forms.iter().map(|form| form.abs()).collect());
        let mut widened = sizes.clone();
        for (widened, terms) in widened.iter_mut().zip(subject.direction_forms(v, slopes, f64::abs)) {
            widened.iter_mut().zip(terms).for_each(|(form, terms)| *form += growth * terms);
        }
        let exact = smooth_information(&subject.times, &sizes, rate, 2.0 * rate);
        let moved = smooth_information(&subject.times, &widened, rate, 2.0 * rate);
        let diagonal = subject.direction_diagonal(v, slopes, f64::abs);
        for (k, sum) in rounding.iter_mut().enumerate() {
            *sum += moved[k] - exact[k] + growth * (moved[k] + diagonal[k]);
        }
    }
    rounding
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The moments of one direction's penalised integrand and the channels
/// their rounding is charged on.
///
/// Each channel is a dimensionless multiple of the unit accumulation growth
/// `γ_m` the caller fixes once it knows the longest accumulation `m`: a
/// sampled exponent `h_i` carries an absolute rounding of `γ_m · C_i`, with
/// `C_i` the sum of the magnitudes of the terms it is formed from, so its
/// weight `exp(h_i − shift)` carries a relative rounding of
/// `γ_m · (C_i + |shift| + 1)`, and a ratio of weighted sums carries the
/// weighted means of those relative roundings of its numerator and
/// denominator plus the sums' own growth.
pub(crate) struct DirectionMoments {
    pub(crate) log_integral: f64,
    pub(crate) second: f64,
    pub(crate) fourth: f64,
    /// The maximiser of the penalised integrand on `t ≥ 0`.
    mode: f64,
    /// Terms in the quadrature sums.
    terms: usize,
    /// Absolute rounding of `log_integral`, in units of `γ_m`.
    log_integral_channel: f64,
    /// Relative rounding of `E[t²]`, in units of `γ_m`.
    second_channel: f64,
    /// Relative rounding of `E[t⁴]`, in units of `γ_m`.
    fourth_channel: f64,
}

/// The part of an integral beyond a rule's last sample, formed in closed
/// form: `∫ exp(h(t) − shift) tⁿ dt` for `n = 0, 2, 4` in units of the rule's
/// spacing, and the relative rounding they carry in units of `γ_m`.
#[derive(Clone, Copy, Default)]
struct AnalyticTail {
    mass: f64,
    second: f64,
    fourth: f64,
    channel: f64,
}

/// Trapezoidal sums over `(t, h(t), C(t), weight)` samples of a penalised
/// log integrand with maximum `shift` and spacing `spacing`, where `C(t)` is
/// the magnitude channel of `h(t)` and `weight` the rule's multiplicity,
/// plus the closed-form `tail` beyond the last sample.
fn trapezoidal_moments(
    samples: impl Iterator<Item = (f64, f64, f64, f64)>,
    shift: f64,
    spacing: f64,
    mode: f64,
    tail: AnalyticTail,
) -> DirectionMoments {
    let mut terms = 1usize;
    let mut mass = tail.mass;
    let mut second = tail.second;
    let mut fourth = tail.fourth;
    let mut mass_channel = tail.mass * tail.channel;
    let mut second_channel = tail.second * tail.channel;
    let mut fourth_channel = tail.fourth * tail.channel;
    for (t, value, magnitude, multiplicity) in samples {
        let weight = (value - shift).exp() * multiplicity;
        let channel = magnitude + shift.abs() + 1.0;
        let (t2, t4) = (t * t, t * t * t * t);
        terms += 1;
        mass += weight;
        second += weight * t2;
        fourth += weight * t4;
        mass_channel += weight * channel;
        second_channel += weight * t2 * channel;
        fourth_channel += weight * t4 * channel;
    }
    let mass_relative = mass_channel / mass;
    let ratio = |sum: f64, channel: f64| if sum > 0.0 { channel / sum } else { 0.0 };
    let log_integral = shift + (mass * spacing).ln();
    DirectionMoments {
        log_integral,
        second: second / mass,
        fourth: fourth / mass,
        mode,
        terms,
        log_integral_channel: shift.abs() + log_integral.abs() + 2.0 + mass_relative,
        second_channel: 2.0 + mass_relative + ratio(second, second_channel),
        fourth_channel: 2.0 + mass_relative + ratio(fourth, fourth_channel),
    }
}

/// The exact one-dimensional marginal of the quartic evidence model along
/// one direction: `ln ∫ exp(½ a t² − ¼ J t⁴) dt` with `a = μ − λ`, and the
/// moments `E[t²]`, `E[t⁴]` of `t` under that density.
///
/// The integrand is entire and even, so the trapezoidal rule converges
/// faster than any power of its spacing. The grid resolves the narrowest
/// feature — the peak's width `1/√max(|a|, √J)` — at eight points, where
/// the rule's aliasing error on a feature of that width is `exp(−2π²·64)`,
/// far below roundoff, and it extends to where the integrand has fallen
/// sixty nats below its peak, which is `e⁻⁶⁰` of it. The sums are formed in
/// log space.
pub(crate) fn quartic_direction_moments(mu: f64, information: f64, lambda: f64) -> DirectionMoments {
    let a = mu - lambda;
    let j = information;
    let g = |t: f64| 0.5 * a * t * t - 0.25 * j * t * t * t * t;
    // `a = μ − λ` is rounded on `|μ| + λ`.
    let g_magnitude =
        |t: f64| 0.5 * (mu.abs() + lambda.abs()) * t * t + 0.25 * j.abs() * t * t * t * t;
    let (peak, g_peak) = if a > 0.0 {
        ((a / j).sqrt(), a * a / (4.0 * j))
    } else {
        (0.0, 0.0)
    };
    let width = 1.0 / a.abs().max(j.sqrt()).sqrt();
    let mut half_range = peak + 8.0 * width;
    while g(half_range) > g_peak - 60.0 {
        half_range *= 2.0;
    }
    let spacing = width / 8.0;
    let steps = (half_range / spacing).ceil() as usize;
    let mut shift = f64::NEG_INFINITY;
    let mut values: Vec<(f64, f64)> = Vec::with_capacity(2 * steps + 1);
    for i in -(steps as i64)..=(steps as i64) {
        let t = i as f64 * spacing;
        let value = g(t);
        shift = shift.max(value);
        values.push((t, value));
    }
    let mode = if a > 0.0 { peak } else { 0.0 };
    trapezoidal_moments(
        values
            .into_iter()
            .map(|(t, value)| (t, value, g_magnitude(t), 1.0)),
        shift,
        spacing,
        mode,
        AnalyticTail::default(),
    )
}

/// The Gaussian prior's normaliser `ln ∫ exp(−½λt²) dt` over the whole line
/// and its moments `E[t²] = 1/λ`, `E[t⁴] = 3/λ²`, in closed form: the
/// quartic rule resolves the prior's own width, so it integrates the prior
/// exactly to roundoff and the closed form is what that rule reads.
fn gaussian_prior_moments(lambda: f64) -> DirectionMoments {
    let log_integral = 0.5 * (2.0 * std::f64::consts::PI / lambda).ln();
    DirectionMoments {
        log_integral,
        second: 1.0 / lambda,
        fourth: 3.0 / (lambda * lambda),
        mode: 0.0,
        terms: 1,
        log_integral_channel: log_integral.abs() + 1.0,
        second_channel: 1.0,
        fourth_channel: 2.0,
    }
}

/// A sampled profile of the marginal log-likelihood along one direction of
/// the loading space, `g(t) = ℓ(t·v) − ℓ(0)` for `t ≥ 0`, sampled with its
/// slope and carried by the cubic Hermite interpolant through the samples.
/// The likelihood is even in `t` (an atom's sign is a gauge), so the
/// profile is stored on `t ≥ 0` and reflected.
#[derive(Clone, Debug)]
pub(crate) struct DirectionProfile {
    /// Sample points, `0 = t_0 < t_1 < …`.
    pub points: Vec<f64>,
    /// `g(t_i)`.
    pub values: Vec<f64>,
    /// `g'(t_i)`.
    pub slopes: Vec<f64>,
}

/// Subpoints per sample interval for numerical integration of the proposal.
/// This does not bound the sampled profile's interpolation or truncation error.
const PROFILE_SUBPOINTS: usize = 64;

impl DirectionProfile {
    /// Hermite cubic within the sampled interval, with the sum of its terms'
    /// magnitudes, the channel its rounding is charged on.
    fn evaluate(&self, t: f64) -> (f64, f64) {
        let n = self.points.len();
        assert!(n >= 2 && t >= 0.0 && t <= self.points[n - 1]);
        let i = match self.points.iter().position(|&p| t < p) {
            Some(0) => 0,
            Some(i) => i - 1,
            None => n - 2,
        };
        self.cubic(i, t)
    }

    /// The last interval's cubic, continued to `t`.
    pub(crate) fn continued(&self, t: f64) -> f64 {
        self.cubic(self.points.len() - 2, t).0
    }

    /// The Hermite cubic of interval `i` at `t`, and the sum of its terms' magnitudes.
    fn cubic(&self, i: usize, t: f64) -> (f64, f64) {
        let (t0, t1) = (self.points[i], self.points[i + 1]);
        let h = t1 - t0;
        let s = (t - t0) / h;
        let (s2, s3) = (s * s, s * s * s);
        let (h00, h10, h01, h11) = (
            2.0 * s3 - 3.0 * s2 + 1.0,
            s3 - 2.0 * s2 + s,
            -2.0 * s3 + 3.0 * s2,
            s3 - s2,
        );
        let terms = [
            h00 * self.values[i],
            h10 * h * self.slopes[i],
            h01 * self.values[i + 1],
            h11 * h * self.slopes[i + 1],
        ];
        (
            terms.iter().sum(),
            terms.iter().map(|term| term.abs()).sum(),
        )
    }

    /// The penalised log integrand `g(t) − ½λt²` sampled on the interpolant's
    /// subpoints as `(t, value, magnitude)`, with its maximum, its maximiser
    /// and the sample spacing.
    fn penalised_samples(&self, lambda: f64) -> (Vec<(f64, f64, f64)>, f64, f64, f64) {
        let last = self.points[self.points.len() - 1];
        let steps = (self.points.len() - 1) * PROFILE_SUBPOINTS;
        let spacing = last / steps as f64;
        let mut shift = f64::NEG_INFINITY;
        let mut mode = 0.0;
        let mut samples: Vec<(f64, f64, f64)> = Vec::with_capacity(steps + 1);
        for k in 0..=steps {
            // `steps · (last / steps)` can round one ulp above `last`, outside
            // the sampled interval; the upper endpoint is the last sample itself.
            let t = if k == steps { last } else { k as f64 * spacing };
            let (interpolant, magnitude) = self.evaluate(t);
            let penalty = 0.5 * lambda * t * t;
            let value = interpolant - penalty;
            if value > shift {
                shift = value;
                mode = t;
            }
            samples.push((t, value, magnitude + penalty.abs()));
        }
        (samples, shift, mode, spacing)
    }

    /// The profile before any sample: `g(0) = 0`, with no slope by symmetry.
    pub(crate) fn at_origin() -> Self {
        Self { points: vec![0.0], values: vec![0.0], slopes: vec![0.0] }
    }

    /// How far the last sample of `g(t) − ½λt²` lies under the largest one.
    pub(crate) fn tail_depth(&self, lambda: f64) -> f64 {
        let penalised = self.points.iter().zip(&self.values).map(|(t, value)| value - 0.5 * lambda * t * t);
        let (peak, last) = penalised.fold((f64::NEG_INFINITY, 0.0), |(peak, _), value| (peak.max(value), value));
        peak - last
    }

    /// The maximiser of `g`.
    pub(crate) fn peak(&self) -> f64 {
        self.penalised_samples(0.0).2
    }

    /// The profile with an error `Δ(t)` added that is known at `at > 0` only, by
    /// its `value` and `slope` there: the even quartic through both,
    /// `½[(4Δ − Δ′t)u + (Δ′t − 2Δ)u²]` in `u = (t/at)²`, and constant beyond.
    pub(crate) fn corrected(&self, at: f64, value: f64, slope: f64) -> Self {
        let mut out = self.clone();
        let (first, second) = (4.0 * value - slope * at, slope * at - 2.0 * value);
        for (i, &t) in self.points.iter().enumerate() {
            let u = (t / at).powi(2);
            if u > 1.0 {
                out.values[i] += value;
            } else if t > 0.0 {
                out.values[i] += 0.5 * (first * u + second * u * u);
                out.slopes[i] += (first * u + 2.0 * second * u * u) / t;
            }
        }
        out
    }

    /// The posterior standard deviation of the loading about the maximiser
    /// `t*` of `g(t) − ½λt²`, `√E[(|t| − t*)²]` under that density on the
    /// reflected line, by the same trapezoidal rule as [`Self::moments`]. About
    /// a maximiser at zero it is `√E[t²]`; about one away from zero it leaves
    /// out the reflection's `t*²`, which is location, not spread.
    pub(crate) fn mode_spread(&self, lambda: f64) -> f64 {
        let (samples, shift, mode, _) = self.penalised_samples(lambda);
        let steps = samples.len() - 1;
        let mut mass = 0.0;
        let mut spread = 0.0;
        for (k, &(t, value, _)) in samples.iter().enumerate() {
            let weight = (value - shift).exp() * if k == 0 || k == steps { 1.0 } else { 2.0 };
            mass += weight;
            spread += weight * (t - mode) * (t - mode);
        }
        (spread / mass).sqrt()
    }

    /// `ln ∫ exp(g(t) − ½λt²) dt` over the whole line and the moments
    /// `E[t²]`, `E[t⁴]` of `t` under that density, by the trapezoidal rule on
    /// the interpolant, plus the maximiser of `g(t) − ½λt²`.
    fn moments(&self, lambda: f64) -> DirectionMoments {
        let (samples, shift, mode, spacing) = self.penalised_samples(lambda);
        let steps = samples.len() - 1;
        // Reflect the trapezoidal rule: both endpoints have half weight
        // before reflection, including the finite upper endpoint.
        trapezoidal_moments(
            samples
                .into_iter()
                .enumerate()
                .map(|(k, (t, value, magnitude))| {
                    let multiplicity = if k == 0 || k == steps { 1.0 } else { 2.0 };
                    (t, value, magnitude, multiplicity)
                }),
            shift,
            spacing,
            mode,
            AnalyticTail::default(),
        )
    }

    /// The Gaussian prior's normaliser `ln ∫ exp(−½λt²) dt` over the whole
    /// line and its moments `E[t²]`, `E[t⁴]`, by the same reflected
    /// trapezoidal rule [`Self::moments`] integrates the likelihood with on
    /// `[0, T]`, `T` the last sample, and in closed form beyond it.
    ///
    /// The prior must be normalised by the rule that integrates the
    /// likelihood under it. Once the prior's width `λ^{−1/2}` falls below the
    /// rule's spacing both integrals collapse onto the node at zero, where
    /// `g(0) = 0`, so their ratio — the marginal likelihood — tends to one,
    /// the current rank, as it must. Against the closed-form normaliser
    /// `√(2π/λ)` the collapsed rule instead reads a marginal likelihood
    /// growing like `√λ` without bound, and the evidence runs off to `λ → ∞`.
    /// As the spacing goes to zero the two normalisers agree.
    ///
    /// Beyond `T` the tail `Iₙ = ∫_T^∞ tⁿ e^{−½λt²} dt` is
    /// `I₀ = √(π/(2λ)) erfcx(T√(λ/2)) e^{−½λT²}` and
    /// `Iₙ = T^{n−1} e^{−½λT²}/λ + (n−1)/λ · Iₙ₋₂`, a recurrence of positive
    /// terms.
    fn prior_moments(&self, lambda: f64) -> DirectionMoments {
        let last = self.points[self.points.len() - 1];
        let steps = (self.points.len() - 1) * PROFILE_SUBPOINTS;
        let spacing = last / steps as f64;
        let edge_penalty = 0.5 * lambda * last * last;
        let edge = (-edge_penalty).exp();
        let i0 = (0.5 * std::f64::consts::PI / lambda).sqrt()
            * erfcx_nonnegative((0.5 * lambda).sqrt() * last)
            * edge;
        let i2 = last * edge / lambda + i0 / lambda;
        let i4 = last * last * last * edge / lambda + 3.0 * i2 / lambda;
        // Both reflected tails, in units of the spacing. `e^{−½λT²}` is
        // rounded on its exponent, as a sample's weight is; the closed form
        // adds the rounding of its seven operations, `erfcx`'s own three
        // units (`< 5e-16`), and four per step of the recurrence.
        let reflected = 2.0 / spacing;
        let tail = AnalyticTail {
            mass: reflected * i0,
            second: reflected * i2,
            fourth: reflected * i4,
            channel: edge_penalty + 1.0 + 7.0 + 3.0 + 2.0 * 4.0,
        };
        trapezoidal_moments(
            (0..=steps).map(|k| {
                let t = if k == steps { last } else { k as f64 * spacing };
                let penalty = 0.5 * lambda * t * t;
                let multiplicity = if k == 0 || k == steps { 1.0 } else { 2.0 };
                (t, -penalty, penalty, multiplicity)
            }),
            0.0,
            spacing,
            0.0,
            tail,
        )
    }
}

/// The evidence one direction of the loading space carries, in the form the
/// marginal likelihood integral needs.
#[derive(Clone, Debug)]
pub(crate) enum DirectionEvidence {
    /// The score's quartic model `g(t) = ½μt² − ¼Jt⁴`.
    Quartic { eigenvalue: f64, information: f64 },
    /// A finite sampled profile; used for proposing a loading prior.
    Sampled(DirectionProfile),
}

impl DirectionEvidence {
    /// `ln ∫ exp(g(t) − ½λt²) dt`, `E[t²]`, `E[t⁴]`, and the mode of
    /// `g(t) − ½λt²` on `t ≥ 0`.
    fn moments(&self, lambda: f64) -> DirectionMoments {
        match self {
            Self::Quartic {
                eigenvalue,
                information,
            } => quartic_direction_moments(*eigenvalue, *information, lambda),
            Self::Sampled(profile) => profile.moments(lambda),
        }
    }

    /// The prior's normaliser `ln ∫ exp(−½λt²) dt` and its moments, by the
    /// rule [`Self::moments`] integrates the likelihood with.
    fn prior_moments(&self, lambda: f64) -> DirectionMoments {
        match self {
            Self::Quartic { .. } => gaussian_prior_moments(lambda),
            Self::Sampled(profile) => profile.prior_moments(lambda),
        }
    }

    /// The Laplace-scale prior `λ = 1/t*²` at the direction's own maximiser
    /// `t*`, the search's start; `None` when the maximiser is at zero.
    fn scale_start(&self) -> Option<f64> {
        match self {
            Self::Quartic {
                eigenvalue,
                information,
            } => (*eigenvalue > 0.0 && *information > 0.0).then(|| information / eigenvalue),
            Self::Sampled(profile) => {
                let mode = profile.moments(0.0).mode;
                (mode > 0.0).then(|| 1.0 / (mode * mode))
            }
        }
    }
}

/// The empirical-Bayes prior of a new atom's loadings and the decision it
/// carries.
#[derive(Clone, Debug)]
pub(crate) struct RidgeProfile {
    /// `ln λ̂`: the precision of the isotropic Gaussian prior that maximises
    /// the marginal likelihood under the quartic model; `+∞` when no finite
    /// prior raises it.
    pub log_lambda: f64,
    /// `ln p(y | λ̂) − ln p(y | λ = ∞)` in nats: the evidence the prior buys
    /// against the current rank (zero when nothing is bought).
    pub gain: f64,
    /// The loading magnitude at the posterior mode along the top direction,
    /// `√((μ_max − λ̂) / J_max)`; zero when the mode is at zero.
    pub mode_scale: f64,
    /// `λ̂ < μ_max`: the prior places the posterior mode of the loading away
    /// from zero. This is the acceptance of the atom.
    pub accepted: bool,
}

/// The ridge objective `c(ρ) = −Σ_i ln Z_i(e^ρ)` at `ρ` with its exact
/// derivatives in `ρ` and their rounding bands, and the posterior mode of
/// the first direction.
///
/// With `Z_i` the likelihood's integral against `exp(−½λt²)` and `P_i` the
/// prior's normaliser by the same rule, each direction contributes
/// `ln P_i − ln Z_i` to the value, `½λ(E_Z[t²] − E_P[t²])` to the slope and
/// that slope plus `¼λ² (Var_P(t²) − Var_Z(t²))` to the curvature in `ρ`.
/// Every channel is charged `γ_m` of its magnitude, with `m` the longest
/// accumulation: a direction's quadrature sums followed by the sum over
/// directions.
///
/// `resolution` is the decrease the cohort can tell from none,
/// [`gam_solve::rho_optimizer::criterion_statistical_resolution`]. A
/// certificate may leave that much less the value's own band, and never has
/// to resolve more than the band.
pub(crate) fn ridge_profile(
    directions: &[DirectionEvidence],
    rho: f64,
    resolution: f64,
) -> (SecondOrderSample, f64) {
    let lambda = rho.exp();
    let mut value = 0.0;
    let mut d_rho = 0.0;
    let mut d2_rho = 0.0;
    let mut top_mode = 0.0;
    let mut terms = 0usize;
    let mut value_channel = 0.0;
    let mut slope_channel = 0.0;
    let mut curvature_channel = 0.0;
    for (i, direction) in directions.iter().enumerate() {
        let likelihood = direction.moments(lambda);
        let prior = direction.prior_moments(lambda);
        if i == 0 {
            top_mode = likelihood.mode;
        }
        let spread =
            |moments: &DirectionMoments| moments.fourth - moments.second * moments.second;
        let slope = 0.5 * lambda * (likelihood.second - prior.second);
        value += prior.log_integral - likelihood.log_integral;
        d_rho += slope;
        d2_rho += slope + 0.25 * lambda * lambda * (spread(&prior) - spread(&likelihood));
        terms = terms.max(likelihood.terms).max(prior.terms);
        value_channel += likelihood.log_integral_channel + prior.log_integral_channel + 1.0;
        let slope_magnitude = |moments: &DirectionMoments| {
            0.5 * lambda * moments.second * (moments.second_channel + 2.0)
        };
        let spread_magnitude = |moments: &DirectionMoments| {
            0.25 * lambda
                * lambda
                * (moments.fourth * (moments.fourth_channel + 2.0)
                    + moments.second * moments.second * (2.0 * moments.second_channel + 2.0))
        };
        let slope_channel_i = slope_magnitude(&likelihood) + slope_magnitude(&prior);
        slope_channel += slope_channel_i;
        curvature_channel +=
            slope_channel_i + spread_magnitude(&likelihood) + spread_magnitude(&prior);
    }
    let growth = accumulation_growth(terms + directions.len());
    let band = growth * value_channel;
    let sample = SecondOrderSample {
        value,
        gradient: Array1::from_elem(1, d_rho),
        hessian: Some(Array2::from_elem((1, 1), d2_rho)),
        decrement_bands: Some(DecrementBands {
            objective: band,
            tolerance: (resolution - band).max(band),
            gradient: Array1::from_elem(1, growth * slope_channel),
            hessian: growth * curvature_channel,
        }),
    };
    (sample, top_mode)
}

/// The empirical-Bayes prior for a loading vector from the evidence along
/// the eigen-directions of the covariance score: the first direction's
/// integrand is the quartic or sampled profile carried by
/// [`DirectionEvidence`]. This factorisation is a proposal approximation.
///
/// The negative log marginal likelihood
/// `c(λ) = Σ_i [ln P_i(λ) − ln Z_i(λ)]`, with `P_i` the prior's normaliser
/// by the rule that forms `Z_i` (see [`DirectionProfile::prior_moments`]), is
/// `+∞` at `λ → 0` (a prior too loose to normalise) and tends to zero as
/// `λ → ∞` (the atom pinned to zero, the current rank). It is minimised over
/// `ρ = ln λ` by `opt`'s Newton trust region on its exact derivatives,
/// `dc/dλ = Σ_i ½ (E_Z[t²] − E_P[t²])` and
/// `d²c/dλ² = Σ_i ¼ (Var_P(t²) − Var_Z(t²))`, from the Laplace-scale start of
/// the first direction, and only a certified stationary point is read: the
/// decrease the Newton decrement leaves there is below `resolution`, what the
/// cohort can tell from none, or inside the rounding band of the value itself
/// where that is wider (see [`ridge_profile`]). A profile whose
/// first direction has its maximiser at zero has no finite minimiser and is
/// refused without a search, and so is one whose minimum does not lie below
/// the current rank's `c = 0`: no finite prior raises the evidence.
pub(crate) fn empirical_bayes_ridge(
    directions: &[DirectionEvidence],
    resolution: f64,
) -> Result<RidgeProfile, EventHistoryError> {
    let refused = RidgeProfile {
        log_lambda: f64::INFINITY,
        gain: 0.0,
        mode_scale: 0.0,
        accepted: false,
    };
    let Some(start) = directions.first().and_then(DirectionEvidence::scale_start) else {
        return Ok(refused);
    };
    let solution = certified_newton_minimum(
        Array1::from_elem(1, start.ln()),
        None,
        None,
        |point: &Array1<f64>| Ok(ridge_profile(directions, point[0], resolution).0),
    )
    .map_err(|error| EventHistoryError::NumericalFailure {
        reason: format!("the empirical-Bayes loading prior has no certified optimum: {error}"),
    })?;
    let rho = solution.final_point[0];
    let (sample, mode_scale) = ridge_profile(directions, rho, resolution);
    let value = sample.value;
    if !(value < 0.0) {
        return Ok(refused);
    }
    let accepted = mode_scale > 0.0;
    Ok(RidgeProfile {
        log_lambda: rho,
        gain: -value,
        mode_scale: if accepted { mode_scale } else { 0.0 },
        accepted,
    })
}

/// The atom the covariance score proposes and the evidence's verdict on it.
#[derive(Clone, Debug)]
pub(crate) struct NewAtom {
    pub log_rate: f64,
    /// The unit direction the score proposes: the top eigenvector of `M`.
    pub direction: Vec<f64>,
    /// The loading vector at the posterior mode under the empirical-Bayes
    /// prior: `mode_scale · direction`.
    pub loading: Vec<f64>,
    /// The score's top eigenvalue at the proposed rate.
    pub eigenvalue: f64,
    /// `μ_max² / (4 J_max)`: the second-order evidence gain of the top
    /// direction, the matched-filter statistic the rate maximises.
    pub standardised_gain: f64,
    /// The empirical-Bayes prior and its decision.
    pub ridge: RidgeProfile,
    /// No rate gains more than [`resolvable_rate_band`]'s lower limit. This proposes
    /// an actual static factor, whose likelihood is evaluated at rate zero.
    /// Flatness of the proposal statistic does not prove likelihood equality.
    pub at_lower_limit: bool,
    /// The residuals cannot tell the proposed rate from one twice as fast,
    /// or the proposal wanted a rate the node mesh cannot resolve and was
    /// held at [`resolvable_rate_band`]'s upper limit: the residuals carry
    /// structure faster than the quadrature mesh, and a finer mesh would
    /// see more of it.
    pub at_upper_limit: bool,
}

impl NewAtom {
    /// On either plateau the likelihood is flat in the log-rate to double
    /// precision, so the rate is held there as data rather than fitted as a
    /// coordinate whose mode no certificate could resolve.
    pub fn rate_held(&self) -> bool {
        self.at_lower_limit || self.at_upper_limit
    }
}

/// The band `(ν_min, ν_max)` of dimensionless rates `ν = rate · T̄` a set of
/// breakpoints resolves — the fit passes the cohort's own level-0 cell
/// boundaries, never quadrature nodes, so the band is a property of the
/// data and the same at every mesh refinement. `None` when no subject has
/// two distinct times.
///
/// Below `lower` the Ornstein–Uhlenbeck kernel `exp(−ν · gap / T̄)` is one
/// to double precision across the longest follow-up: the atom is a static
/// frailty, and every slower rate is the same model. That is a
/// floating-point statement, and the fit is free to sit on it — a static
/// frailty is a perfectly good latent state.
///
/// Above `upper` the atom decorrelates between consecutive breakpoints of
/// the data (`κ = rate · width ≤ 1` at the median level-0 cell): between
/// two breakpoints the data observe only the integrated exposure, so a
/// faster atom is a static offset of the intensity, not a process the data
/// can time, and a proposal that wants to sit on this limit is telling the
/// caller the residuals carry structure the design cannot resolve.
pub fn resolvable_rate_band<'a>(
    times: impl IntoIterator<Item = &'a [f64]>,
    time_scale: f64,
) -> Option<(f64, f64)> {
    let mut longest = 0.0_f64;
    let mut gaps: Vec<f64> = Vec::new();
    for times in times {
        if let (Some(first), Some(last)) = (times.first(), times.last()) {
            longest = longest.max(last - first);
        }
        gaps.extend(times.windows(2).map(|w| w[1] - w[0]).filter(|g| *g > 0.0));
    }
    if !(longest > 0.0) || gaps.is_empty() || !(time_scale.is_finite() && time_scale > 0.0) {
        return None;
    }
    gaps.sort_by(f64::total_cmp);
    let median = gaps[gaps.len() / 2];
    let lower = f64::EPSILON.sqrt() * time_scale / longest;
    let upper = time_scale / median;
    if !(lower.is_finite() && upper.is_finite() && lower > 0.0) || upper <= lower {
        return None;
    }
    Some((lower, upper))
}

/// The standardised score `z = μ / √J` of the top direction at log-rate `ρ` with its first two
/// derivatives in `ρ`, and the score's spectrum there.
pub(crate) struct GainPoint {
    rho: f64,
    /// `z`, its slope and its curvature.
    pub score: [f64; 3],
    /// The rounding of each. What the eigenvector's own rounding does to `J` is left out: it can
    /// exceed these where the two largest eigenvalues agree to about three digits or more.
    pub bands: [f64; 3],
    top: f64,
    information: f64,
    values: Array1<f64>,
    vectors: Array2<f64>,
}

impl GainPoint {
    pub(crate) fn at(
        subjects: &[SubjectResiduals],
        marks: usize,
        rho: f64,
        time_scale: f64,
    ) -> Result<Self, EventHistoryError> {
        let [m0, m1, m2] = covariance_score(subjects, marks, rho, time_scale);
        // `covariance_score` returns `(M + Mᵀ)/2`.
        let (values, vectors) = eigenmodes(&m0, SymmetricAssembly::Mirrored)?;
        let top = values[0];
        // The part of a vector the eigenvector's perturbation takes: `(μ − M)⁺ x`.
        let perturbed = |x: &Array1<f64>| {
            let mut out = Array1::<f64>::zeros(marks);
            for j in (1..marks).filter(|&j| top > values[j]) {
                let other = vectors.column(j);
                out.scaled_add(other.dot(x) / (top - values[j]), &other);
            }
            out
        };
        // Differentiating `(M − μ) v = 0` and `|v| = 1` twice.
        let v = vectors.column(0).to_owned();
        let m1v = m1.dot(&v);
        let top1 = v.dot(&m1v);
        let v1 = perturbed(&m1v);
        let m1v1 = m1.dot(&v1);
        let top2 = v.dot(&m2.dot(&v)) + 2.0 * v.dot(&m1v1);
        let v2 = perturbed(&(m2.dot(&v) + 2.0 * (m1v1 - top1 * &v1))) - v1.dot(&v1) * &v;
        let rate = rho.exp() / time_scale;
        let [information, information1, information2] =
            direction_information(subjects, marks, rate, &v.to_vec(), Some([&v1.to_vec(), &v2.to_vec()]));
        let mut point = Self { rho, score: [0.0; 3], bands: [0.0; 3], top, information, values, vectors };
        if !(information > 0.0) {
            return Ok(point);
        }
        // The logarithmic derivatives of `J`, and `μ J^{−1/2}` with its own.
        let (log1, log2) = (information1 / information, information2 / information);
        let standardised = |top: [f64; 3], [root1, root2]: [f64; 2]| {
            [top[0], top[1] + top[0] * root1, top[2] + 2.0 * top[1] * root1 + top[0] * root2]
                .map(|channel| channel / information.sqrt())
        };
        point.score = standardised([top, top1, top2], [-0.5 * log1, 0.75 * log1 * log1 - 0.5 * log2]);
        // The rounding of `M` moves an eigenvalue by at most its norm, and the derivatives of one
        // also through the eigenvector. It is far above that of the eigenvalue itself: `M` is
        // what the products of the residuals leave of their variances.
        let (rounding, growth) = score_rounding(subjects, marks, rate);
        let [turn, bend] = [&v1, &v2].map(|v| v.dot(v).sqrt());
        let error = [
            growth * top.abs() + rounding[0],
            growth * top1.abs() + rounding[1] + 2.0 * turn * rounding[0],
            growth * top2.abs() + rounding[2] + 4.0 * turn * rounding[1] + 2.0 * (bend + turn * turn) * rounding[0],
        ];
        point.bands = standardised(error, [0.5 * log1.abs(), 0.75 * log1 * log1 + 0.5 * log2.abs()]);
        // The rounding of `J`, relative to it, through its root and its logarithmic derivatives.
        let [size, first, second] =
            information_rounding(subjects, rate, &v.to_vec(), [&v1.to_vec(), &v2.to_vec()]).map(|x| x / information);
        let (log1_error, log2_error) = (first + log1.abs() * size, second + log2.abs() * size);
        let (root1, root2) = (0.5 * log1_error, 1.5 * log1.abs() * log1_error + 0.5 * log2_error);
        let turned = [0.0, top.abs() * root1, 2.0 * top1.abs() * root1 + top.abs() * root2];
        for ((band, score), turned) in point.bands.iter_mut().zip(point.score).zip(turned) {
            *band += 0.5 * size * score.abs() + turned / information.sqrt();
        }
        Ok(point)
    }

    /// The evidence gain `z|z| / 4 = μ|μ| / (4J)`.
    pub(crate) fn gain(&self) -> f64 {
        0.25 * self.score[0] * self.score[0].abs()
    }

    /// Two gains this close are the same one, for the search and for its plateaus.
    fn resolution(&self) -> f64 {
        f64::EPSILON.sqrt() * (1.0 + self.gain().abs())
    }

    /// `−z` as `opt` minimises it. The gain rises with `z` and has the same maximum, but its slope
    /// also vanishes where `μ` changes sign. A shortfall of `t` in `z` costs at most
    /// `(|z| t + t²/2) / 2` of the gain, so `z` is held to the `t` that costs the resolution.
    fn descent(&self) -> SecondOrderSample {
        let [objective, gradient, hessian] = self.bands;
        let [score, slope, curvature] = self.score;
        let resolution = self.resolution();
        let shortfall = 4.0 * resolution / (score.abs() + (score * score + 4.0 * resolution).sqrt());
        SecondOrderSample {
            value: -score,
            gradient: Array1::from_elem(1, -slope),
            hessian: Some(Array2::from_elem((1, 1), -curvature)),
            decrement_bands: Some(DecrementBands {
                objective,
                tolerance: shortfall.max(objective),
                gradient: Array1::from_elem(1, gradient),
                hessian,
            }),
        }
    }
}

/// The rounding of [`covariance_score`] at `rate` and of its two derivatives in the log-rate, and
/// the relative one of a sum over the subjects whose terms are of one sign. A subject's terms are
/// charged the operations they accumulate over ([`SubjectResiduals::growth`]).
pub(crate) fn score_rounding(subjects: &[SubjectResiduals], marks: usize, rate: f64) -> ([f64; 3], f64) {
    let halvings = subjects.len().next_power_of_two().ilog2() as usize;
    let (mut rounding, mut most) = ([0.0; 3], 0.0_f64);
    for subject in subjects {
        let scores: Vec<f64> =
            subject.scores.chunks_exact(marks).map(|s| s.iter().map(|s| s.abs()).sum()).collect();
        let sums = kernel_sums(&subject.times, &scores, 1, rate);
        let [own, first, second] = [0, 1, 2].map(|k| rate.powi(k as i32) * dot(&scores, &sums[k]));
        let variances = subject.curvatures.iter().sum::<f64>()
            + 2.0 * subject.pairs.iter().map(|(.., covariance)| covariance.abs()).sum::<f64>();
        let growth = subject.growth(halvings);
        for (sum, term) in rounding.iter_mut().zip([own + variances, first, first + second]) {
            *sum += growth * term;
        }
        most = most.max(growth);
    }
    (rounding, most)
}

/// Propose the next atom: at every log-rate the top eigenpair `(μ, v)` of
/// `M(ρ)` is the direction with the largest second-order evidence slope in
/// its variance, and the standardised gain `μ² / (4 J)` is maximised over
/// `ρ` by `opt`'s Newton trust region on the exact derivatives of `μ / √J`
/// (perturbation of the eigenpair, the kernel recursion for `J`). At the rate found,
/// the empirical-Bayes prior of the loadings is computed from the score's
/// whole spectrum and decides the atom. `None`
/// only when the cohort's mesh admits no rate at all.
///
/// Marks that no person shares do not mix in an eigenvector, so the gain can
/// jump where their eigenvalues cross. A search that climbs to such a jump
/// finds no stationary point there and is an error.
pub(crate) fn best_new_atom(
    subjects: &[SubjectResiduals],
    marks: usize,
    time_scale: f64,
    band: (f64, f64),
    evidence_resolution: f64,
) -> Result<Option<NewAtom>, EventHistoryError> {
    let evaluate = |rho: f64| GainPoint::at(subjects, marks, rho, time_scale);
    let (lower, upper) = (band.0.ln(), band.1.ln());
    if !(lower.is_finite() && upper.is_finite() && upper > lower) {
        return Ok(None);
    }
    // Maximise the gain on the resolvable band from the cohort's own time
    // scale (rate = 1 / T̄). Only a certified rate is read: what the Newton
    // decrement leaves there is below the resolution of the gain, or inside
    // the rounding band of the score where that is wider.
    let seed = 0.0_f64.clamp(lower, upper);
    let bounds = Bounds::new(
        Array1::from_elem(1, lower),
        Array1::from_elem(1, upper),
        f64::EPSILON.sqrt(),
    )
    .map_err(|error| EventHistoryError::NumericalFailure {
        reason: format!("the resolvable rate band is not a box: {error}"),
    })?;
    let solution = certified_newton_minimum(
        Array1::from_elem(1, seed),
        Some(bounds),
        None,
        |point: &Array1<f64>| {
            evaluate(point[0])
                .map(|trial| trial.descent())
                .map_err(|error| ObjectiveEvalError::fatal(error.to_string()))
        },
    )
    .map_err(|error| EventHistoryError::NumericalFailure {
        reason: format!("the covariance-score rate search did not converge: {error}"),
    })?;
    let point = evaluate(solution.final_point[0])?;
    // The kernel depends on the rate, so the gain's slope in the log-rate dies out
    // towards a static factor and the search stops wherever on that plateau it is
    // small enough. Where the band's slowest rate does as well as the point it
    // stopped at, the static factor is what it was heading for. A gain that is flat
    // to `resolution` across one halving of the rate is flat to twice that all the
    // way down.
    let resolution = point.resolution();
    let slowest = evaluate(lower)?;
    let at_lower_limit = slowest.gain() >= point.gain() - 2.0 * resolution;
    let point = if at_lower_limit { slowest } else { point };
    // Too fast to tell apart from a rate twice as fast, or held at the band's end.
    let at_upper_limit = !at_lower_limit
        && (point.rho >= upper - f64::EPSILON.sqrt() * (1.0 + upper.abs())
            || (evaluate((point.rho + std::f64::consts::LN_2).min(upper))?.gain() - point.gain()).abs() <= resolution);
    let rate = point.rho.exp() / time_scale;
    // The information along every eigen-direction of the score at the rate
    // found: the quartic model of the evidence is read on the whole spectrum,
    // because the prior is isotropic and its Occam factor charges every
    // direction the loading could take.
    let other_directions: Vec<(f64, f64)> = (1..marks)
        .map(|i| {
            let v: Vec<f64> = point.vectors.column(i).to_vec();
            let [information, ..] = direction_information(subjects, marks, rate, &v, None);
            (point.values[i], information)
        })
        .collect();
    let directions: Vec<DirectionEvidence> =
        std::iter::once(DirectionEvidence::Quartic {
            eigenvalue: point.top,
            information: point.information,
        })
        .chain(other_directions.iter().map(|&(eigenvalue, information)| {
            DirectionEvidence::Quartic {
                eigenvalue,
                information,
            }
        }))
        .collect();
    let ridge = empirical_bayes_ridge(&directions, evidence_resolution)?;
    let standardised_gain = if point.information > 0.0 {
        point.top * point.top.abs() / (4.0 * point.information)
    } else {
        0.0
    };
    let direction: Vec<f64> = point.vectors.column(0).to_vec();
    let loading: Vec<f64> = direction.iter().map(|x| ridge.mode_scale * x).collect();
    Ok(Some(NewAtom {
        log_rate: if at_lower_limit {
            f64::NEG_INFINITY
        } else {
            point.rho
        },
        direction,
        loading,
        eigenvalue: point.top,
        standardised_gain,
        ridge,
        at_lower_limit,
        at_upper_limit,
    }))
}
