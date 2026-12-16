//! The global maximum of the concentrated diffuse restricted likelihood over
//! `ρ = log λ`, in a number of filter passes that does not grow with the data.
//!
//! # The criterion
//!
//! Let `κ_j` be the generalized eigenvalues of the process covariance against
//! the observation covariance on the contrasts that annihilate the polynomial
//! null space, `s_j = λ/(λ + κ_j)` and `u_j = 1 − s_j`. Up to a constant
//!
//! ```text
//! V(ρ)  = −½ [Σ_j ln(1 + κ_j/λ) + ν ln R(ρ)],     R(ρ) = R₀ + Σ_j c_j s_j,  c_j ≥ 0
//! V′(ρ) =  ½ [Σ_j u_j − ν p],                     p = R′/R
//! ```
//!
//! with `ν` residual degrees of freedom and `R₀` the scatter within ties. The
//! filter gives `Σu_j`, `Σs_j`, `R`, `R′` and the second derivatives exactly;
//! the spectrum itself is never formed.
//!
//! # A bound on the fifth derivative
//!
//! `u(ρ)` is a logistic curve, and its fourth derivative is
//! `±us(u − s)(1 − 12us)`, at most `us` in size. The determinant part of
//! `V⁽⁵⁾` is therefore at most `½ Σ u_j s_j ≤ ½ min(Σu_j, Σs_j)`.
//!
//! For the other part, `R` is a mixture of the curves `s_j` with weights
//! `ω_j ∝ c_j s_j` (`R₀` is the curve `s ≡ 1`). Write `ℓ_k` for the `k`-th
//! derivative of `ln s`: `ℓ₁ = u`, `ℓ₂ = −us`, `ℓ₃ = −us(u − s)`,
//! `ℓ₄ = −us(1 − 6us)`, `ℓ₅ = −us(u − s)(1 − 12us)`. By the law of total
//! cumulance `(ln R)⁽⁵⁾` is the sum over set partitions of five elements of the
//! joint cumulant under `ω` of the `ℓ` of the block sizes. With `p = E u`,
//! `q = 1 − p = E s`, `σ² = Var u` and `τ = E us`:
//!
//! ```text
//!  1 · E ℓ₅              ≤ τ              |ℓ₅| ≤ us
//!  5 · κ(ℓ₄, ℓ₁)         ≤ 5 τ            |ℓ₄| ≤ us, |u − p| ≤ 1
//! 10 · κ(ℓ₃, ℓ₂)         ≤ 2.5 τ          |ℓ₃| ≤ us, |ℓ₂ − E ℓ₂| ≤ ¼
//! 15 · κ(ℓ₂, ℓ₂, ℓ₁)     ≤ 3.75 τ         Var ℓ₂ ≤ E (us)² ≤ ¼ τ
//! 10 · κ(ℓ₃, ℓ₁, ℓ₁)     ≤ 1.925 σ²       |ℓ₃ − E ℓ₃| ≤ 2/(6√3)
//! 10 · κ(ℓ₂, ℓ₁, ℓ₁, ℓ₁) ≤ 4.375 σ²       |E y x³ − 3 E yx E x²| ≤ (¼ + 3/16) σ²
//!      κ₅(ℓ₁)            ≤ 3.5 σ²         |E x⁵ − 10 E x³ E x²| ≤ (1 + 10/4) σ²
//! ```
//!
//! The total is at most `12.25 (σ² + τ)`, and `σ² + τ = p − p² = pq`. The same
//! expansion at second order gives `p′ = σ² − τ`, so `|p′| ≤ pq`: `ln(p/q)`
//! changes no faster than `ρ` does, which bounds `pq` between two points.
//!
//! # The search
//!
//! On a cell the cubic Hermite interpolant of `V′` from the endpoint values of
//! `V′` and `V″` is therefore within `B w⁴/384` of `V′`, and its derivative
//! within `B w³ √3/216` of `V″`. A cell closes when its value bound falls below
//! the best value found, when `V′` keeps its sign, when it is an outer cell on
//! which the limiting power law of `V′` already has its sign, or when `V` is
//! concave there and an endpoint is its stationary point. A concave cell whose
//! ends disagree in sign is evaluated at the interpolant's root, every other
//! cell at its midpoint. The most promising cells go first, `LANES` to a filter
//! pass. The equal cells the search opens with are only the root of that tree:
//! nothing is selected because it was sampled.
//!
//! Rounding enters through first-order bands on `V` and `V′`; values closer than
//! their bands are not told apart.

use super::filter::{self, InnovationSums, NOISE_PIVOT};
use super::{PooledData, PooledNode, SplineScanError};

/// Smoothing parameters evaluated in one pass over the data.
const LANES: usize = 8;

/// The criterion at one `ρ`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Point {
    pub(super) rho: f64,
    pub(super) value: f64,
    pub(super) slope: f64,
    pub(super) curvature: f64,
    /// `Σu_j` and `Σs_j`.
    process_share: f64,
    observation_share: f64,
    /// `R′/R` and `1 − R′/R`.
    energy_share: f64,
    energy_complement: f64,
    /// `ln(p/q)` of the two above.
    logit: f64,
    value_band: f64,
    slope_band: f64,
}

/// The selected point and the filter evaluations spent on it.
pub(super) struct Selection {
    pub(super) point: Point,
    pub(super) evaluations: usize,
}

/// The restricted likelihood of one data set.
pub(super) struct Criterion<'a, const M: usize> {
    pub(super) data: &'a PooledData,
}

impl<const M: usize> Criterion<'_, M> {
    /// Residual degrees of freedom `ν`.
    fn residual_dof(&self) -> f64 {
        (self.data.rows - M) as f64
    }

    /// The number of penalized modes.
    fn modes(&self) -> f64 {
        (self.data.nodes.len() - M) as f64
    }

    pub(super) fn evaluate(&self, rhos: &[f64]) -> Result<Vec<Point>, SplineScanError> {
        let mut points = Vec::with_capacity(rhos.len());
        for batch in rhos.chunks(LANES) {
            let lanes: [f64; LANES] = std::array::from_fn(|l| batch[l.min(batch.len() - 1)]);
            let sums =
                filter::run::<M, LANES>(&self.data.nodes, lanes.map(|rho| (-rho).exp()), None);
            for (lane, &rho) in batch.iter().enumerate() {
                points.push(self.point(&sums, lane, rho)?);
            }
        }
        Ok(points)
    }

    fn point(
        &self,
        sums: &InnovationSums<LANES>,
        lane: usize,
        rho: f64,
    ) -> Result<Point, SplineScanError> {
        let nodes = self.data.nodes.len() as f64;
        let (dof, modes) = (self.residual_dof(), self.modes());
        let energy = sums.energy.0[lane] + self.data.within_ties;
        let resolution = nodes * f64::EPSILON * f64::EPSILON * sums.response_energy.0[lane];
        if energy <= resolution {
            return Err(SplineScanError::NoResidual {
                log_lambda: rho,
                residual: energy,
                resolution,
            });
        }
        let energy_share = sums.energy_slope.0[lane] / energy;
        let energy_complement = (sums.energy_complement.0[lane] + self.data.within_ties) / energy;
        let process_share = sums.process_share.0[lane];
        let observation_share = sums.observation_share.0[lane];
        let log_scale = (energy / dof).ln();
        let value = -0.5 * (sums.log_variance[lane] + dof * log_scale);
        // Both forms are exact; the one built from the smaller share loses
        // nothing where the two halves of the score nearly cancel.
        let slope = if process_share < observation_share {
            0.5 * (process_share - dof * energy_share)
        } else {
            0.5 * ((modes - dof) + dof * energy_complement - observation_share)
        };
        let curvature = -0.5
            * (sums.log_variance_curvature.0[lane]
                + dof * (sums.energy_curvature.0[lane] / energy - energy_share * energy_share));
        if !(sums.least_variance.0[lane] > 0.0
            && value.is_finite()
            && slope.is_finite()
            && curvature.is_finite())
        {
            return Err(SplineScanError::Arithmetic {
                log_lambda: rho,
                quantity: "restricted likelihood",
            });
        }
        let unit = 0.5 * f64::EPSILON * nodes;
        let rounding = unit / (1.0 - unit);
        let cross = sums.energy_slope_size.0[lane] / energy;
        let share_band = |share: f64| rounding * (share.abs() + cross) + f64::MIN_POSITIVE;
        Ok(Point {
            rho,
            value,
            slope,
            curvature,
            process_share,
            observation_share,
            energy_share,
            energy_complement,
            logit: (energy_share.max(share_band(energy_share))
                / energy_complement.max(share_band(energy_complement)))
            .ln(),
            value_band: 0.5
                * rounding
                * (modes + sums.log_variance[lane].abs() + dof * (1.0 + log_scale.abs())),
            slope_band: 0.5
                * rounding
                * (process_share.min(observation_share)
                    + dof * (energy_share.min(energy_complement).abs() + cross)),
        })
    }

    /// Maximize the criterion over its resolvable domain.
    pub(super) fn maximize(&self) -> Result<Selection, SplineScanError> {
        let (lo, hi) = log_lambda_domain(&self.data.nodes, M)?;
        let last = (LANES - 1) as f64;
        let opening: [f64; LANES] = std::array::from_fn(|l| {
            let share = l as f64 / last;
            (1.0 - share) * lo + share * hi
        });
        let points = self.evaluate(&opening)?;
        let mut evaluations = points.len();
        let mut best = points[0];
        for &point in &points[1..] {
            if point.value > best.value {
                best = point;
            }
        }
        let mut cells: Vec<(Point, Point)> =
            points.windows(2).map(|pair| (pair[0], pair[1])).collect();
        let mut maxima: Vec<Point> = Vec::new();
        loop {
            let mut open: Vec<(f64, f64, (Point, Point))> = Vec::new();
            for cell in cells.drain(..) {
                match self.examine(cell, &best, lo, hi) {
                    Verdict::Closed => continue,
                    Verdict::Maximum(point) => maxima.push(point),
                    Verdict::Open { bound, next } => open.push((bound, next, cell)),
                }
            }
            if open.is_empty() {
                break;
            }
            open.sort_by(|left, right| right.0.total_cmp(&left.0));
            let waiting = open.split_off(open.len().min(LANES));
            let targets: Vec<f64> = open.iter().map(|entry| entry.1).collect();
            let points = self.evaluate(&targets)?;
            evaluations += points.len();
            for ((_, _, (left, right)), point) in open.into_iter().zip(points) {
                if point.value > best.value {
                    best = point;
                }
                cells.push((left, point));
                cells.push((point, right));
            }
            cells.extend(waiting.into_iter().map(|entry| entry.2));
        }
        // Rounding can put a neighbour of the maximizer a few units in the last
        // place above it; the stationary point is the one to report.
        let point = maxima
            .into_iter()
            .filter(|point| point.value + point.value_band >= best.value - best.value_band)
            .max_by(|left, right| left.value.total_cmp(&right.value))
            .unwrap_or(best);
        Ok(Selection { point, evaluations })
    }

    fn examine(&self, (left, right): (Point, Point), best: &Point, lo: f64, hi: f64) -> Verdict {
        let dof = self.residual_dof();
        let width = right.rho - left.rho;
        let fifth = 0.5
            * (left.process_share.min(right.observation_share)
                + 12.25 * dof * share_product_bound(left.logit, right.logit, width));
        let slope_error = fifth * width.powi(4) / 384.0 + left.slope_band.max(right.slope_band);
        let curvature_error = fifth * width.powi(3) * 3.0_f64.sqrt() / 216.0;

        // Bernstein coefficients on the cell of the interpolant of V′, of its
        // derivative, and of its integral from the left end.
        let slopes = [
            left.slope,
            left.slope + width * left.curvature / 3.0,
            right.slope - width * right.curvature / 3.0,
            right.slope,
        ];
        let curvature_ceiling = left
            .curvature
            .max(right.curvature)
            .max(3.0 * (slopes[2] - slopes[1]) / width)
            + curvature_error;
        let mut value = left.value;
        let mut value_ceiling = value;
        for slope in slopes {
            value += 0.25 * width * slope;
            value_ceiling = value_ceiling.max(value);
        }
        // The same integral run back from the right end.
        let bound = value_ceiling
            + (right.value - value).min(0.0)
            + slope_error * width
            + left.value_band.max(right.value_band);

        let slope_floor = slopes.into_iter().fold(f64::INFINITY, f64::min) - slope_error;
        let slope_ceiling = slopes.into_iter().fold(f64::NEG_INFINITY, f64::max) + slope_error;
        if bound < best.value - best.value_band
            || slope_floor > 0.0
            || slope_ceiling < 0.0
            || (right.rho == hi && self.settled_above(&left))
            || (left.rho == lo && self.settled_below(&right))
        {
            return Verdict::Closed;
        }

        let midpoint = 0.5 * (left.rho + right.rho);
        let higher = if left.value >= right.value {
            left
        } else {
            right
        };
        if !(left.rho < midpoint && midpoint < right.rho) {
            return Verdict::Maximum(higher);
        }
        let mut next = midpoint;
        if curvature_ceiling < 0.0 {
            // A step of √ε in ρ changes V by ε relative to its own curvature.
            let stationary = |point: &Point| {
                point.slope.abs()
                    <= point
                        .slope_band
                        .max(f64::EPSILON.sqrt() * point.curvature.abs())
            };
            match (stationary(&left), stationary(&right)) {
                (true, true) => return Verdict::Maximum(higher),
                (true, false) => return Verdict::Maximum(left),
                (false, true) => return Verdict::Maximum(right),
                (false, false) => {}
            }
            if !(left.slope > 0.0 && right.slope < 0.0) {
                return Verdict::Closed;
            }
            let root = left.rho + width * bernstein_root(slopes);
            if left.rho < root && root < right.rho {
                next = root;
            }
        } else if bound - higher.value <= 2.0 * (left.value_band + right.value_band) {
            return Verdict::Closed;
        }
        Verdict::Open { bound, next }
    }

    /// Whether `V′` keeps one sign on all of `[ρ, ∞)`.
    ///
    /// With `T = Σu_j < 1` at `ρ` and `x = e^{−t}`, every mode at `ρ + t` has
    /// `u_j x ≤ u_j(ρ + t) ≤ u_j x/(1 − T)`. Hence `Σu_j` stays within
    /// `[T x, T x/(1 − T)]` and `R′/R` within
    /// `[p x/(1 + p/(1 − T)), p x/(1 − T)²]`, and `x` factors out of the sign.
    fn settled_above(&self, point: &Point) -> bool {
        let total = point.process_share;
        if total >= 1.0 {
            return false;
        }
        let growth = (1.0 - total).recip();
        let energy = self.residual_dof() * point.energy_share;
        let margin = 2.0 * point.slope_band;
        total - energy * growth * growth > margin
            || total * growth - energy / (1.0 + point.energy_share * growth) < -margin
    }

    /// The mirror image on `(−∞, ρ]`, where `Σs_j` and `1 − R′/R` vanish. It
    /// needs `R₀ = 0`, so that `R` vanishes with them.
    fn settled_below(&self, point: &Point) -> bool {
        let total = point.observation_share;
        if total >= 1.0 || self.data.rows != self.data.nodes.len() {
            return false;
        }
        let growth = (1.0 - total).recip();
        let energy = self.residual_dof() * point.energy_complement;
        let margin = 2.0 * point.slope_band;
        energy / growth - total * growth > margin || energy * growth * growth - total < -margin
    }
}

enum Verdict {
    /// The cell cannot hold a maximum above the best value found.
    Closed,
    /// The cell's maximum is this point, to rounding.
    Maximum(Point),
    /// The criterion must be evaluated at `next`.
    Open { bound: f64, next: f64 },
}

/// The largest `pq` can be on a cell, from `ln(p/q)` at its ends and the fact
/// that `ln(p/q)` moves no faster than `ρ`.
fn share_product_bound(left: f64, right: f64, width: f64) -> f64 {
    if left * right <= 0.0 {
        return 0.25;
    }
    let nearest = (0.5 * (left.abs() + right.abs() - width)).max(0.0);
    0.25 / (0.5 * nearest).cosh().powi(2)
}

/// The root in `[0, 1]` of the cubic with these Bernstein coefficients, the
/// first positive and the last negative.
fn bernstein_root(coefficients: [f64; 4]) -> f64 {
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..f64::MANTISSA_DIGITS {
        let t = 0.5 * (lo + hi);
        let mut level = coefficients;
        for size in (1..4).rev() {
            for i in 0..size {
                level[i] += t * (level[i + 1] - level[i]);
            }
        }
        if level[0] > 0.0 {
            lo = t;
        } else {
            hi = t;
        }
    }
    lo
}

/// A sum of positive terms accumulated from their logarithms, so no term
/// overflows or underflows before the logarithm of the sum is taken.
#[derive(Clone, Copy)]
struct LogDomainSum {
    lead: f64,
    scaled: f64,
}

impl LogDomainSum {
    const EMPTY: Self = Self {
        lead: f64::NEG_INFINITY,
        scaled: 0.0,
    };

    fn add(self, ln_term: f64) -> Self {
        if ln_term > self.lead {
            Self {
                lead: ln_term,
                scaled: 1.0 + self.scaled * (self.lead - ln_term).exp(),
            }
        } else {
            Self {
                lead: self.lead,
                scaled: self.scaled + (ln_term - self.lead).exp(),
            }
        }
    }

    fn ln(self) -> f64 {
        self.lead + self.scaled.ln()
    }
}

/// The `log λ` domain the scan selects over, derived from the pencil's own
/// spectrum (#2812) rather than handed a window.
///
/// It must contain `[ln(√ε κ_min), ln(κ_max/√ε)]`, the interval
/// `estimate::rho_domain` derives for any penalized term: below it every mode is
/// unpenalized to the criterion gradient's resolution, above it every mode is
/// switched off. A selection on either edge is a structural result, not a wall.
///
/// The spectrum costs `O(n³)`, so two `O(n)` outer bounds stand in for it:
///
/// - `κ_max ≤ tr(W^{1/2} K₀ W^{1/2}) = Σ_t w_t Q̄(x_t − x_0)₀₀`, with `K₀` the
///   zero-start level covariance at unit `q`. The pencil is that matrix
///   compressed onto an orthonormal frame of whitened contrasts, so its
///   eigenvalues interlace inside the matrix's (Poincaré separation).
/// - `κ_min ≥ 1 / max_t Σ_s |(W^{−1/2} J_ff W^{−1/2})_{ts}|` (Gershgorin). The
///   node-space penalty is the level block's Schur complement in the joint state
///   precision `J`, so it is at most `J_ff`. The level `f_t` enters only the
///   level row of the two increments it joins, so `J_ff` is tridiagonal with
///   `±[Q̄(δ_t)⁻¹]₀₀`.
///
/// Both level entries carry `δ^{±(2m−1)}` over their unit values, so both bounds
/// move exactly as λ does: `x → a·x` shifts each edge by `(2m−1)·ln a` and
/// `w → c·w` by `ln c` (#1214).
pub(super) fn log_lambda_domain(
    nodes: &[PooledNode],
    order: usize,
) -> Result<(f64, f64), SplineScanError> {
    let origin = nodes[0].x;
    let span = nodes[nodes.len() - 1].x - origin;
    if !(span.is_finite() && span > 0.0) {
        return Err(SplineScanError::InvalidInput(format!(
            "spline scan: the covariate span must be finite and positive, got {span}"
        )));
    }
    let exponent = (2 * order - 1) as f64;
    let ln_unit_level_variance = filter::unit_level_variance(order).ln();
    let ln_unit_level_precision = -NOISE_PIVOT[order - 1].ln();

    let trace = nodes[1..].iter().fold(LogDomainSum::EMPTY, |trace, node| {
        trace.add(node.w.ln() + exponent * (node.x - origin).ln() + ln_unit_level_variance)
    });
    let mut ln_gershgorin = f64::NEG_INFINITY;
    let mut behind: Option<(f64, f64)> = None;
    for (t, node) in nodes.iter().enumerate() {
        let ln_weight = node.w.ln();
        let ahead = nodes.get(t + 1).map(|next| {
            let precision = ln_unit_level_precision - exponent * (next.x - node.x).ln();
            (precision, next.w.ln())
        });
        let row = [behind, ahead].into_iter().flatten().fold(
            LogDomainSum::EMPTY,
            |row, (precision, ln_neighbour)| {
                row.add(precision - ln_weight)
                    .add(precision - 0.5 * (ln_weight + ln_neighbour))
            },
        );
        ln_gershgorin = ln_gershgorin.max(row.ln());
        behind = ahead.map(|(precision, _)| (precision, ln_weight));
    }
    let resolution = crate::estimate::rho_domain::log_gradient_resolution();
    Ok(crate::estimate::rho_domain::coordinate_domain(
        Some((resolution - ln_gershgorin, trace.ln() - resolution)),
        None,
    ))
}
