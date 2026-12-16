//! The integrated likelihood-ratio test of a variance component at zero.
//!
//! In the coordinates that whiten a term's score, `u ~ N(0, φI)` when the term
//! has no effect and `u ~ N(0, φ(I + τ·diag(κ)))` when it has one, with `κ` fixed
//! by the term's penalties and `τ > 0` its unknown size. The score test at
//! `τ = 0` looks along the leading `κ` only: it finds a trend and is nearly blind
//! to any wigglier effect. The statistic here is the likelihood ratio averaged
//! over `τ`,
//!
//! ```text
//! T(u) = ∫₀¹ |V|^(−1/2) exp(½(uᵀu − uᵀV⁻¹u)/φ) ds,   V = I + τ·diag(κ),   s = 1/(1 + τκ̄),
//! ```
//!
//! which weighs every size of effect. The average shrinkage `s` is uniform, the
//! uniform-shrinkage prior of a variance component (Daniels 1999), so `τ` has no
//! scale to choose. For an estimated `φ` the likelihood ratio of `(u, D′)` with
//! `φ` integrated out replaces the exponential by
//! `((D′ + uᵀu)/(D′ + uᵀV⁻¹u))^((ν + r)/2)`.
//!
//! `T` increases along every ray, so on the direction `ω = u/|u|` the event
//! `T ≥ t` is `|u|² ≥ R²(ω)`, and `|u|²` is independent of `ω` with a `χ²_r` tail
//! (an `F_{r,ν}` tail against `D′`). Hence
//!
//! ```text
//! P(T ≥ t) = E_ω[P(χ²_r ≥ R²(ω))].
//! ```
//!
//! The directions are drawn from the alternative the statistic averages over and
//! weighted by its density `g(ω) = Σ w|V|^(−1/2)(ωᵀV⁻¹ω)^(−r/2)`. `T` is that
//! alternative's likelihood ratio, so the weights keep the relative error of the
//! p-value at a few percent however small it is. The mean of `1/g` is known to be
//! one, and regressing on it takes out most of the error of a large p-value. When
//! every `κ` is equal, `R²` and `g` are constant and the p-value is the exact `χ²`
//! or `F` tail.

use gam_linalg::utils::splitmix64;
use gam_math::probability::{chi_square_sf, fisher_snedecor_sf, standard_normal_quantile};
use gam_math::special::gauss_legendre;
use rayon::prelude::*;

/// Points of the rule over `s`. The rule defines the statistic, whose law is
/// exact for any finite mixture, so its order affects power only.
const NODES: usize = 16;
/// Directions per node. With half as many, repeated draws of the directions moved a p-value by
/// a relative standard error of 2% for ten coordinates and 7% for a hundred.
const DIRECTIONS: usize = 256;

/// What the dispersion `u` is divided by was.
#[derive(Clone, Copy)]
pub(crate) enum Dispersion {
    Known,
    /// `D′/df` for a residual `D′ ~ φ·χ²_df` independent of `u`.
    Estimated { df: f64 },
}

/// One value of `τ`: `w|V|^(−1/2)` in logs, and the diagonal of `V⁻¹`.
struct Node {
    weight: f64,
    log_mass: f64,
    precision: Vec<f64>,
}

/// `P(T ≥ T(u))` for `squares = u²/φ̂` and the positive variance ratios `kappa`.
pub(crate) fn variance_component_p_value(kappa: &[f64], squares: &[f64], dispersion: Dispersion) -> f64 {
    let r = kappa.len() as f64;
    let mean = kappa.iter().sum::<f64>() / r;
    let (points, weights) = gauss_legendre(NODES);
    let nodes: Vec<Node> = points
        .iter()
        .zip(&weights)
        .map(|(point, weight)| {
            let (s, weight) = (0.5 * (point + 1.0), 0.5 * weight);
            let tau = (1.0 - s) / (s * mean);
            let log_det: f64 = kappa.iter().map(|k| (tau * k).ln_1p()).sum();
            Node {
                weight,
                log_mass: weight.ln() - 0.5 * log_det,
                precision: kappa.iter().map(|k| 1.0 / (1.0 + tau * k)).collect(),
            }
        })
        .collect();

    let norm: f64 = squares.iter().sum();
    let observed = log_sum_exp(nodes.iter().map(|node| {
        let penalized: f64 = squares.iter().zip(&node.precision).map(|(u, v)| u * v).sum();
        node.log_mass
            + match dispersion {
                Dispersion::Known => 0.5 * (norm - penalized),
                Dispersion::Estimated { df } => {
                    0.5 * (df + r) * ((norm - penalized) / (df + penalized)).ln_1p()
                }
            }
    }));

    let directions = if kappa.len() == 1 { 1 } else { DIRECTIONS };
    // Per node: the means of `w/g` and `w·tail/g` over its directions, and their spread and
    // covariance about those means.
    let moments: Vec<[f64; 4]> = nodes
        .par_iter()
        .enumerate()
        .map(|(index, node)| {
            let mut state = index as u64;
            let mut direction = vec![0.0; kappa.len()];
            let mut lines = vec![Line { log_mass: 0.0, along: 0.0, across: 0.0 }; NODES];
            let mut samples = Vec::with_capacity(directions);
            for _ in 0..directions {
                for (slot, precision) in direction.iter_mut().zip(&node.precision) {
                    *slot = standard_normal(&mut state).powi(2) / precision;
                }
                let length: f64 = direction.iter().sum();
                for (line, node) in lines.iter_mut().zip(&nodes) {
                    let across: f64 =
                        direction.iter().zip(&node.precision).map(|(d, v)| d * v).sum::<f64>() / length;
                    let along: f64 =
                        direction.iter().zip(&node.precision).map(|(d, v)| d * (1.0 - v)).sum::<f64>() / length;
                    *line = Line { log_mass: node.log_mass, along, across };
                }
                let log_density =
                    log_sum_exp(lines.iter().map(|line| line.log_mass - 0.5 * r * line.across.ln()));
                let share = node.weight / log_density.exp();
                samples.push((share, share * ray_tail(&lines, observed, r, dispersion)));
            }
            let count = directions as f64;
            let share = samples.iter().map(|sample| sample.0).sum::<f64>() / count;
            let tail = samples.iter().map(|sample| sample.1).sum::<f64>() / count;
            let variance = samples.iter().map(|sample| (sample.0 - share).powi(2)).sum();
            let covariance = samples.iter().map(|sample| (sample.0 - share) * (sample.1 - tail)).sum();
            [share, tail, variance, covariance]
        })
        .collect();
    let [share, tail, variance, covariance] =
        [0, 1, 2, 3].map(|index| moments.iter().map(|node| node[index]).sum::<f64>());
    let slope = if variance > 0.0 { covariance / variance } else { 0.0 };
    (tail - slope * (share - 1.0)).clamp(0.0, 1.0)
}

/// One node on a ray: `along = ωᵀ(I − V⁻¹)ω` and `across = ωᵀV⁻¹ω`.
#[derive(Clone, Copy)]
struct Line {
    log_mass: f64,
    along: f64,
    across: f64,
}

/// The probability that the length of `u` on this ray takes `ln T` to `observed`.
///
/// In `y = −|u|²` (known scale) or `y = D′/(D′ + |u|²)` (estimated) every node's
/// log likelihood ratio is convex and decreasing, and so is their log-sum. At the
/// largest `y` where one node alone reaches `observed` the sum is above it, and
/// Newton's method climbs from there to the root without overshooting.
fn ray_tail(lines: &[Line], observed: f64, r: f64, dispersion: Dispersion) -> f64 {
    let half_n = match dispersion {
        Dispersion::Known => 0.0,
        Dispersion::Estimated { df } => 0.5 * (df + r),
    };
    let mut y = lines
        .iter()
        .map(|line| match dispersion {
            Dispersion::Known => -2.0 * (observed - line.log_mass) / line.along,
            Dispersion::Estimated { .. } => {
                ((-(observed - line.log_mass) / half_n).exp() - line.across) / line.along
            }
        })
        .fold(f64::NEG_INFINITY, f64::max);
    loop {
        let ratio = |line: &Line| match dispersion {
            Dispersion::Known => (line.log_mass - 0.5 * line.along * y, 0.5 * line.along),
            Dispersion::Estimated { .. } => {
                let shrunk = line.across + line.along * y;
                (line.log_mass - half_n * shrunk.ln(), half_n * line.along / shrunk)
            }
        };
        let value = log_sum_exp(lines.iter().map(|line| ratio(line).0));
        let slope: f64 = lines
            .iter()
            .map(|line| {
                let (log_ratio, slope) = ratio(line);
                (log_ratio - value).exp() * slope
            })
            .sum();
        let next = y + (value - observed) / slope;
        if !(next > y) {
            break;
        }
        y = next;
    }
    match dispersion {
        Dispersion::Known => chi_square_sf((-y).max(0.0), r),
        Dispersion::Estimated { .. } if y <= 0.0 => 0.0,
        Dispersion::Estimated { df } => fisher_snedecor_sf(((1.0 - y) / y * df / r).max(0.0), r, df),
    }
}

fn standard_normal(state: &mut u64) -> f64 {
    let uniform = ((splitmix64(state) >> 11) as f64 + 0.5) / (1_u64 << 53) as f64;
    standard_normal_quantile(uniform).expect("the draw is inside (0, 1)")
}

fn log_sum_exp(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let largest = values.clone().fold(f64::NEG_INFINITY, f64::max);
    largest + values.map(|value| (value - largest).exp()).sum::<f64>().ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPECTRUM: [f64; 6] = [1.0, 0.9, 0.06, 0.01, 0.004, 0.001];

    /// Equal variance ratios leave one test, the `χ²` or `F` test of `|u|²`.
    #[test]
    fn equal_ratios_give_the_exact_chi_square_and_f_tails() {
        for r in [1_usize, 2, 7, 30] {
            let kappa = vec![0.4; r];
            for size in [0.3, 1.5, 6.0, 20.0] {
                let mut squares = vec![0.0; r];
                squares[r - 1] = size * r as f64;
                let known = variance_component_p_value(&kappa, &squares, Dispersion::Known);
                let exact = chi_square_sf(size * r as f64, r as f64);
                assert!((known / exact - 1.0).abs() < 1e-9, "r {r}, size {size}: {known} vs {exact}");
                let estimated = Dispersion::Estimated { df: 40.0 };
                let p = variance_component_p_value(&kappa, &squares, estimated);
                let exact = fisher_snedecor_sf(size, r as f64, 40.0);
                assert!((p / exact - 1.0).abs() < 1e-9, "r {r}, size {size}: {p} vs {exact}");
            }
        }
    }

    /// The p-value is the null exceedance probability of its own statistic:
    /// ranked against null draws, each threshold is exceeded as often as it says.
    #[test]
    fn the_p_value_is_uniform_under_the_null() {
        let reps = 1000_u64;
        for estimated in [false, true] {
            let mut p_values: Vec<f64> = (0..reps)
                .into_par_iter()
                .map(|rep| {
                    let mut state = 0xa11_0000 + rep;
                    let mut square = || standard_normal(&mut state).powi(2);
                    let mut squares: Vec<f64> = SPECTRUM.iter().map(|_| square()).collect();
                    if !estimated {
                        return variance_component_p_value(&SPECTRUM, &squares, Dispersion::Known);
                    }
                    let dispersion = (0..12).map(|_| square()).sum::<f64>() / 12.0;
                    squares.iter_mut().for_each(|square| *square /= dispersion);
                    variance_component_p_value(&SPECTRUM, &squares, Dispersion::Estimated { df: 12.0 })
                })
                .collect();
            p_values.sort_by(f64::total_cmp);
            let n = reps as f64;
            let distance = p_values
                .iter()
                .enumerate()
                .map(|(i, p)| ((i + 1) as f64 / n - p).max(p - i as f64 / n))
                .fold(0.0, f64::max);
            // The Kolmogorov-Smirnov critical value at level 0.001.
            assert!(distance <= 1.95 / n.sqrt(), "estimated {estimated}: distance {distance}");
            for level in [0.05, 0.01] {
                let size = p_values.iter().filter(|p| **p <= level).count() as f64 / n;
                let error = (level * (1.0 - level) / n).sqrt();
                assert!((size - level).abs() <= 3.0 * error, "estimated {estimated}: size {size} at {level}");
            }
        }
    }

    /// An effect of four standard errors along the third coordinate, whose
    /// variance ratio is 0.06 of the largest, is found in most samples. The score
    /// statistic `Σκu²` finds it in about one of six.
    #[test]
    fn a_wiggly_effect_is_detected() {
        let reps = 300_u64;
        let rejections = (0..reps)
            .into_par_iter()
            .filter(|rep| {
                let mut state = 0xb0b_0000 + rep;
                let squares: Vec<f64> = (0..SPECTRUM.len())
                    .map(|i| (standard_normal(&mut state) + if i == 2 { 4.0 } else { 0.0 }).powi(2))
                    .collect();
                variance_component_p_value(&SPECTRUM, &squares, Dispersion::Known) <= 0.05
            })
            .count();
        assert!(rejections as f64 >= 0.6 * reps as f64, "power {rejections}/{reps}");
    }

    /// Deep tails keep their relative accuracy: with one dominant ratio the
    /// p-value lies between the `χ²₁` tail and the `χ²_r` tail of `|u|²`.
    #[test]
    fn a_strong_effect_has_a_resolved_tail() {
        let squares = [900.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let p = variance_component_p_value(&SPECTRUM, &squares, Dispersion::Known);
        assert!(p > chi_square_sf(900.0, 1.0) && p < chi_square_sf(900.0, 6.0), "p {p}");
    }
}
