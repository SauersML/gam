//! The Jeffreys prior as a function of one eigenvalue of the information.
//!
//! `Φ = ½ Σ φ(λ_i)` over the eigenvalues of the information on the prior's span, with
//!
//! ```text
//! φ(λ) = ln(1 − e^{−y/S}),   y = (λ + √(λ² + 4R²))/2,
//! ```
//!
//! `S` = [`INFORMATION_SCALE`] and `R` = [`RESOLVED_INFORMATION`], both in observations.
//!
//! * Where the data say little about a direction, `R ≪ λ ≪ S`, `φ = ln(λ/S)`: Jeffreys'
//!   `½ ln det I` up to a constant.
//! * Where they say enough, `φ → 0` like `−e^{−λ/S}`. The prior's pull relative to Jeffreys' own
//!   is `x/(eˣ − 1)` at `x = λ/S`: 0.88 at one observation, 0.07 at sixteen, below rounding from
//!   [`SILENT_INFORMATION`] on. `φ` is bounded above, so an objective `−ℓ − Φ` cannot be lowered
//!   without limit by driving observed information up (gam#979).
//! * `y > 0` for every `λ`, so an observed information that is indefinite away from the mode has a
//!   value and a slope too, and the slope points back to positive information. It never exceeds
//!   `1/(2R)`.
//!
//! `φ` is analytic on the whole line. The coefficient derivatives of `Φ` are divided differences
//! of `d = φ'` over the eigenvalues, which are defined and accurate at equal and nearly equal
//! eigenvalues, so no derivative has a stratum on which it does not exist.

use ndarray::{Array1, Array2, ArrayView1};

/// `S`: the information, in observations, on whose scale the data take over from the prior.
pub(crate) const INFORMATION_SCALE: f64 = 4.0;

/// `R`: a direction with less information than this many observations is not told apart from one
/// with none.
///
/// Where a threshold separates `n` evenly spread rows of a logit, the mode of its slope has the
/// information `39/n²`. With `R` above that the prior is level there and the slope runs up to four
/// times too far: at 1e-4 from 600 rows on, at this value from 200 000 on. A much smaller `R` is
/// below the rounding of the information of a million rows, which is 2e-10.
pub(crate) const RESOLVED_INFORMATION: f64 = 1e-9;

/// `40·S`. From here on `φ`, and `d` against the `1/λ` of Jeffreys' prior, are below the rounding
/// of a double: `40·e^{−40} < 2⁻⁵²`.
pub(crate) const SILENT_INFORMATION: f64 = 40.0 * INFORMATION_SCALE;

/// Taylor coefficients kept at each eigenvalue. A series is read only within an eighth of its
/// radius of convergence and within `S`, where the first dropped term is below rounding.
const TERMS: usize = 26;

/// `y(λ)`, formed without cancellation on both sides of zero.
fn positive_information(lambda: f64) -> f64 {
    let root = lambda.hypot(2.0 * RESOLVED_INFORMATION);
    if lambda >= 0.0 {
        0.5 * (lambda + root)
    } else {
        2.0 * RESOLVED_INFORMATION * RESOLVED_INFORMATION / (root - lambda)
    }
}

/// `φ(λ)`.
pub(super) fn value(lambda: f64) -> f64 {
    log_one_minus_exp(positive_information(lambda) / INFORMATION_SCALE)
}

/// `ln(1 − e^{−x})`.
fn log_one_minus_exp(x: f64) -> f64 {
    if x < std::f64::consts::LN_2 {
        (-(-x).exp_m1()).ln()
    } else {
        (-(-x).exp()).ln_1p()
    }
}

/// `ln(1 − e^{−λ/S})` and its derivative at `λ > 0`: `φ` and `d` for `R = 0`.
pub(super) fn unsmoothed(lambda: f64) -> (f64, f64) {
    let x = lambda / INFORMATION_SCALE;
    (log_one_minus_exp(x), (INFORMATION_SCALE * x.exp_m1()).recip())
}

/// `d(λ) = φ'(λ) > 0`.
pub(super) fn slope(lambda: f64) -> f64 {
    let y = positive_information(lambda);
    let growth = (y / INFORMATION_SCALE).exp_m1();
    y / (lambda.hypot(2.0 * RESOLVED_INFORMATION) * INFORMATION_SCALE * growth)
}

/// The Taylor series of `d` at one eigenvalue: `d(c + r·t) = Σ_k coefficients[k]·tᵏ`, with `r` the
/// distance from `c` to the nearest singularity `±2iR` of `φ`.
struct Expansion {
    centre: f64,
    radius: f64,
    coefficients: [f64; TERMS],
}

impl Expansion {
    fn at(centre: f64) -> Self {
        let radius = centre.hypot(2.0 * RESOLVED_INFORMATION);
        let cosine = centre / radius;
        // ρ = √(1 + 2(c/r)t + t²), the root over r.
        let mut root = [0.0; TERMS + 1];
        root[0] = 1.0;
        for k in 1..=TERMS {
            let square = match k {
                1 => 2.0 * cosine,
                2 => 1.0,
                _ => 0.0,
            };
            let known: f64 = (1..k).map(|j| root[j] * root[k - j]).sum();
            root[k] = 0.5 * (square - known);
        }
        // y/r, as in `positive_information`.
        let mut y = [0.0; TERMS + 1];
        if centre >= 0.0 {
            y.iter_mut().zip(&root).for_each(|(y, root)| *y = 0.5 * root);
            y[0] += 0.5 * cosine;
            y[1] += 0.5;
        } else {
            let mut divisor = root;
            divisor[0] -= cosine;
            divisor[1] -= 1.0;
            let sine = RESOLVED_INFORMATION / radius;
            y[0] = 2.0 * sine * sine / divisor[0];
            for k in 1..=TERMS {
                let known: f64 = (1..=k).map(|j| divisor[j] * y[k - j]).sum();
                y[k] = -known / divisor[0];
            }
        }
        // e^{−y/S}, 1 − e^{−y/S} and its logarithm.
        let exponent = y.map(|y| -y * radius / INFORMATION_SCALE);
        let mut exponential = [0.0; TERMS + 1];
        exponential[0] = exponent[0].exp();
        for k in 1..=TERMS {
            let sum: f64 = (1..=k).map(|j| j as f64 * exponent[j] * exponential[k - j]).sum();
            exponential[k] = sum / k as f64;
        }
        let first = -exponent[0].exp_m1();
        let mut logarithm = [0.0; TERMS + 1];
        for k in 1..=TERMS {
            let known: f64 = (1..k).map(|j| j as f64 * logarithm[j] * exponential[k - j]).sum();
            logarithm[k] = (known / k as f64 - exponential[k]) / first;
        }
        let coefficients = std::array::from_fn(|k| (k + 1) as f64 * logarithm[k + 1] / radius);
        Self { centre, radius, coefficients }
    }

    /// Whether the series at the smallest of the nodes reaches the largest.
    fn reaches(&self, largest: f64) -> bool {
        largest - self.centre <= (self.radius / 8.0).min(INFORMATION_SCALE)
    }

    /// The divided difference of `d` over two to four nodes in reach: with `n + 1` nodes,
    /// `Σ_{k≥n} c_k h_{k−n}(t)/rⁿ`, `h_k` the complete homogeneous symmetric polynomials.
    fn difference(&self, nodes: &[f64]) -> f64 {
        let order = nodes.len() - 1;
        let mut t = [0.0; 4];
        for (t, node) in t.iter_mut().zip(nodes) {
            *t = (node - self.centre) / self.radius;
        }
        let mut homogeneous = [1.0; 4];
        let mut sum = self.coefficients[order];
        for coefficient in &self.coefficients[order + 1..] {
            let mut previous = 0.0;
            for (t, value) in t.iter().zip(&mut homogeneous).take(order + 1) {
                previous += t * *value;
                *value = previous;
            }
            sum += coefficient * previous;
        }
        sum / self.radius.powi(order as i32)
    }
}

/// `d` and its divided differences over the eigenvalues of one information.
///
/// Nodes within reach of one Taylor series are read from it. The others divide by the largest gap
/// of the set, which is then at least an eighth of the smallest node's radius, or `S`.
pub(super) struct DividedDifferences {
    nodes: Vec<f64>,
    expansions: Vec<Expansion>,
    slopes: Array1<f64>,
    /// `pairs[i·m + j] = d[λ_i, λ_j]`.
    pairs: Vec<f64>,
    /// `triples[(i·m + k)·m + j] = d[λ_i, λ_k, λ_j]`, filled on first use.
    triples: std::sync::OnceLock<Vec<f64>>,
}

impl DividedDifferences {
    pub(super) fn new(eigenvalues: &Array1<f64>) -> Self {
        let nodes = eigenvalues.to_vec();
        let m = nodes.len();
        let mut table = Self {
            expansions: nodes.iter().map(|&node| Expansion::at(node)).collect(),
            slopes: eigenvalues.mapv(slope),
            pairs: vec![0.0; m * m],
            triples: std::sync::OnceLock::new(),
            nodes,
        };
        for i in 0..m {
            for j in i..m {
                let value = table.difference([i, j], |[a, b]| table.slopes[b] - table.slopes[a]);
                table.pairs[i * m + j] = value;
                table.pairs[j * m + i] = value;
            }
        }
        table
    }

    /// The divided difference over `indices`. `drop_ends` gets them in ascending order of their
    /// eigenvalues and returns the difference without the first minus the one without the last.
    fn difference<const N: usize>(
        &self,
        mut indices: [usize; N],
        drop_ends: impl FnOnce([usize; N]) -> f64,
    ) -> f64 {
        indices.sort_unstable_by(|&a, &b| self.nodes[a].total_cmp(&self.nodes[b]));
        let (first, last) = (indices[0], self.nodes[indices[N - 1]]);
        if self.expansions[first].reaches(last) {
            self.expansions[first].difference(&indices.map(|index| self.nodes[index]))
        } else {
            drop_ends(indices) / (last - self.nodes[first])
        }
    }

    /// `d(λ_i)`.
    pub(super) fn slopes(&self) -> &Array1<f64> {
        &self.slopes
    }

    /// `d[λ_i, λ_j]` in row-major order.
    pub(super) fn pairs(&self) -> &[f64] {
        &self.pairs
    }

    /// The first Fréchet derivative of `d` at every row `vec(A)`: `d[λ_i, λ_j]·A_ij`.
    pub(super) fn first_order_rows(&self, rows: &Array2<f64>) -> Array2<f64> {
        rows * &ArrayView1::from(&self.pairs[..])
    }

    /// `d[λ_i, λ_k, λ_j]` in row-major order.
    pub(super) fn triples(&self) -> &[f64] {
        self.triples.get_or_init(|| {
            let m = self.nodes.len();
            let mut table = vec![0.0; m * m * m];
            for i in 0..m {
                for k in i..m {
                    for j in k..m {
                        let value = self.difference([i, k, j], |[a, b, c]| {
                            self.pairs[b * m + c] - self.pairs[a * m + b]
                        });
                        for [a, b, c] in
                            [[i, k, j], [i, j, k], [k, i, j], [k, j, i], [j, i, k], [j, k, i]]
                        {
                            table[(a * m + b) * m + c] = value;
                        }
                    }
                }
            }
            table
        })
    }

    /// `d[λ_i, λ_k, λ_l, λ_j]`.
    pub(super) fn quadruple(&self, indices: [usize; 4]) -> f64 {
        let m = self.nodes.len();
        let triples = self.triples();
        self.difference(indices, |[a, b, c, d]| {
            triples[(b * m + c) * m + d] - triples[(a * m + b) * m + c]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `φ` is Jeffreys' logarithm where the data say little and zero where they say enough.
    #[test]
    fn the_prior_is_jeffreys_below_the_scale_and_silent_above_it() {
        for lambda in [1e-2_f64, 3e-2, 0.1] {
            let logarithm = (lambda / INFORMATION_SCALE).ln();
            let share = lambda / INFORMATION_SCALE;
            assert!((value(lambda) - logarithm).abs() < share, "φ({lambda})");
            assert!((slope(lambda) * lambda - 1.0).abs() < share, "d({lambda})");
        }
        assert!(value(SILENT_INFORMATION).abs() < f64::EPSILON);
        assert!(slope(SILENT_INFORMATION) * SILENT_INFORMATION < f64::EPSILON);
        assert_eq!(slope(1e300), 0.0);
    }

    /// The smoothing adds `R²/λ` to the information. Towards zero one form levels off and the
    /// other falls without end.
    #[test]
    fn the_smoothing_shows_only_where_a_direction_loses_its_information() {
        const R: f64 = RESOLVED_INFORMATION;
        for lambda in [300.0 * R, 5e3 * R, 0.5, 4.0, 50.0] {
            let (unsmoothed, its_slope) = unsmoothed(lambda);
            let apart = (R / lambda).powi(2) + 1e-14;
            assert!((unsmoothed - value(lambda)).abs() <= 2.0 * apart, "φ({lambda})");
            let apart = 3.0 * apart * (1.0 + lambda / INFORMATION_SCALE);
            assert!((its_slope / slope(lambda) - 1.0).abs() <= apart, "d({lambda})");
        }
        assert!(value(1e-2 * R) - value(1e-5 * R) < 0.01);
        let fall = unsmoothed(1e-2 * R).0 - unsmoothed(1e-5 * R).0;
        assert!((fall - 1000.0_f64.ln()).abs() < 1e-6, "{fall}");
    }

    /// Indefinite information has a value, and the slope points back to positive information.
    #[test]
    fn the_slope_is_positive_and_bounded_everywhere() {
        let bound = 0.5 / RESOLVED_INFORMATION;
        for lambda in [-1e8, -30.0, -1.0, -1e-3, -1e-12, 0.0, 1e-12, 1e-9, 1e-3, 1.0, 100.0] {
            let slope = slope(lambda);
            assert!(slope > 0.0 && slope <= bound * (1.0 + 1e-3), "d({lambda}) = {slope}");
            assert!(value(lambda).is_finite(), "φ({lambda})");
        }
        assert!(value(-1.0) < value(-1e-3) && value(-1e-3) < value(1e-3));
    }

    /// `d` is the derivative of `φ`, from the values alone.
    #[test]
    fn the_slope_is_the_derivative_of_the_value() {
        const R: f64 = RESOLVED_INFORMATION;
        for lambda in [-20.0, -10.0 * R, -R, 0.2 * R, R, 1e-2, 0.7, 5.0, 40.0] {
            let step = 1e-4 * f64::hypot(lambda, 2.0 * R);
            let difference = (value(lambda - 2.0 * step) - 8.0 * value(lambda - step)
                + 8.0 * value(lambda + step)
                - value(lambda + 2.0 * step))
                / (12.0 * step);
            let error = (difference / slope(lambda) - 1.0).abs();
            assert!(error < 1e-7, "d({lambda}): {difference} against {}", slope(lambda));
        }
    }

    /// The series and the quotient of differences agree where both are accurate, for two, three
    /// and four nodes, on both sides of zero.
    #[test]
    fn the_series_continues_the_quotients() {
        const R: f64 = RESOLVED_INFORMATION;
        for centre in [-3.0, -2.0 * R, -0.1 * R, 0.0, 0.3 * R, 2.0 * R, 0.3, 4.0, 25.0] {
            let expansion = Expansion::at(centre);
            let reach = (expansion.radius / 8.0).min(INFORMATION_SCALE);
            let nodes = [0.0, 0.3, 0.7, 1.0].map(|share| centre + share * reach);
            assert!((expansion.coefficients[0] / slope(centre) - 1.0).abs() < 1e-13);
            let mut quotients = nodes.map(slope).to_vec();
            for order in 1..4 {
                quotients = (0..quotients.len() - 1)
                    .map(|i| (quotients[i + 1] - quotients[i]) / (nodes[i + order] - nodes[i]))
                    .collect();
                let series = expansion.difference(&nodes[..=order]);
                let scale = slope(centre) / expansion.radius.powi(order as i32);
                let error = (series - quotients[0]).abs() / scale;
                assert!(error < 1e-11 * 40f64.powi(order as i32 - 1), "{centre}, {order}: {error}");
            }
        }
    }

    /// Equal nodes give the derivatives of `d` over factorials: for `d ≈ 1/λ`, `(−1)ⁿ/λⁿ⁺¹`.
    #[test]
    fn equal_eigenvalues_give_derivatives() {
        let lambda = 0.02_f64;
        let table = DividedDifferences::new(&Array1::from_elem(4, lambda));
        let share = 2.0 * lambda / INFORMATION_SCALE;
        assert!((table.pairs()[1] * lambda.powi(2) + 1.0).abs() < share);
        assert!((table.triples()[1] * lambda.powi(3) - 1.0).abs() < share);
        assert!((table.quadruple([0, 1, 2, 3]) * lambda.powi(4) + 1.0).abs() < share);
    }

    /// Nodes decades apart: `d ≈ 1/λ` has the divided differences `±1/Πλ`.
    #[test]
    fn eigenvalues_decades_apart_keep_their_digits() {
        let nodes = Array1::from_vec(vec![0.2, 2e-2, 2e-1 * (1.0 + 1e-9), 6e-3]);
        let table = DividedDifferences::new(&nodes);
        let product: f64 = nodes.iter().product();
        assert!((table.quadruple([0, 1, 2, 3]) * product + 1.0).abs() < 2e-2);
        let triple = table.triples()[(4 + 2) * 4 + 3];
        assert!((triple * nodes[1] * nodes[2] * nodes[3] - 1.0).abs() < 2e-2);
    }
}
