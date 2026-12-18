//! Deterministic quadrature rules.
//!
//! A Gaussian rule needs only the eigenvalues of a symmetric tridiagonal Jacobi matrix and the
//! first component of each eigenvector. The implicit-shift QL routine here carries only that
//! first row: `O(n²)` arithmetic and `O(n)` storage, where a dense eigendecomposition takes
//! `O(n³)` and `O(n²)`.

use std::fmt;

/// A failure to construct a deterministic quadrature rule.
#[derive(Clone, Debug, PartialEq)]
pub enum QuadratureError {
    /// The entry counts are not `n` diagonal and `n - 1` off-diagonal.
    InvalidTridiagonalShape {
        diagonal: usize,
        off_diagonal: usize,
    },
    /// A matrix entry was not finite.
    NonFiniteEntry {
        diagonal: bool,
        index: usize,
        value: f64,
    },
    /// The probe does not have one entry per row of the tridiagonal.
    InvalidProbeLength { dimension: usize, probe: usize },
    /// A probe entry was not finite.
    NonFiniteProbeEntry { index: usize, value: f64 },
    /// An eigenvalue or rotated probe component left the finite `f64` range in the caller's units.
    SpectrumNotRepresentable,
    /// The QL iteration ran out of its sweeps before deflating this eigenvalue.
    EigenIterationDidNotConverge {
        eigenvalue: usize,
        iterations: usize,
    },
    /// A Gauss-Hermite rule of zero nodes was asked for.
    EmptyGaussHermiteRule,
    /// Golub-Welsch produced weights that cannot represent the Hermite mass.
    InvalidGaussHermiteMass { mass: f64 },
}

impl fmt::Display for QuadratureError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTridiagonalShape {
                diagonal,
                off_diagonal,
            } => write!(
                formatter,
                "symmetric tridiagonal shape mismatch: {diagonal} diagonal entries require {}, got {off_diagonal}",
                diagonal.saturating_sub(1)
            ),
            Self::NonFiniteEntry {
                diagonal,
                index,
                value,
            } => write!(
                formatter,
                "symmetric tridiagonal {}[{index}] is non-finite: {value}",
                if *diagonal {
                    "diagonal"
                } else {
                    "off-diagonal"
                }
            ),
            Self::InvalidProbeLength { dimension, probe } => write!(
                formatter,
                "symmetric tridiagonal of dimension {dimension} cannot carry a probe of length {probe}"
            ),
            Self::NonFiniteProbeEntry { index, value } => write!(
                formatter,
                "symmetric tridiagonal probe entry {index} is not finite: {value}"
            ),
            Self::SpectrumNotRepresentable => formatter.write_str(
                "symmetric tridiagonal eigenvalue or rotated probe component is not representable as a finite f64",
            ),
            Self::EigenIterationDidNotConverge {
                eigenvalue,
                iterations,
            } => write!(
                formatter,
                "symmetric tridiagonal QL failed to converge for eigenvalue {eigenvalue} after {iterations} sweeps"
            ),
            Self::EmptyGaussHermiteRule => {
                formatter.write_str("Gauss-Hermite quadrature needs at least one node")
            }
            Self::InvalidGaussHermiteMass { mass } => write!(
                formatter,
                "Gauss-Hermite Golub-Welsch weights have invalid mass {mass}"
            ),
        }
    }
}

impl std::error::Error for QuadratureError {}

impl From<QuadratureError> for String {
    fn from(error: QuadratureError) -> Self {
        error.to_string()
    }
}

/// Sweeps the implicit-shift QL iteration may spend on an `n × n` symmetric tridiagonal, per unit
/// of dimension, before it reports non-convergence.
///
/// LAPACK `dsteqr` bounds its decomposition by the same `30·n` sweeps (`MAXIT = 30`,
/// `NMAXIT = N·MAXIT`). The Wilkinson-shifted iteration converges cubically and spends two or
/// three sweeps per eigenvalue, so exhausting this budget is a failure, never a tolerance to
/// widen.
const QL_SWEEPS_PER_DIMENSION: usize = 30;

/// First interval count of [`settled_trapezoid`].
const TRAPEZOID_FIRST_INTERVALS: usize = 32;
/// Interval count that ends the halving. Analytic integrands agree within a few
/// hundred intervals; this bounds the work on one with a kink, whose error only
/// falls with the square of the step.
const TRAPEZOID_MAX_INTERVALS: usize = 1 << 13;
/// Relative agreement of two successive trapezoid sums that ends the halving.
/// Halving the step squares the error on an analytic integrand, so the finer of
/// two sums this close is exact to rounding.
const TRAPEZOID_AGREEMENT: f64 = 1e-8;

/// `∫ f` over `[low, high]`, componentwise, for an analytic `f` that is negligible at
/// both ends. The trapezoid step is halved, reusing every node, until each component
/// agrees with its previous value relative to `∫|f|`.
pub fn settled_trapezoid<const N: usize>(
    low: f64,
    high: f64,
    f: impl Fn(f64) -> [f64; N],
) -> [f64; N] {
    let mut magnitude = [0.0; N];
    let mut nodes = |first: f64, step: f64, count: usize| {
        let mut nodes_sum = [0.0; N];
        for j in 0..count {
            let value = f(first + j as f64 * step);
            for k in 0..N {
                nodes_sum[k] += value[k];
                magnitude[k] += value[k].abs();
            }
        }
        (nodes_sum, magnitude)
    };
    let mut intervals = TRAPEZOID_FIRST_INTERVALS;
    let mut step = (high - low) / intervals as f64;
    let (mut sum, _) = nodes(low, step, intervals + 1);
    loop {
        let (midpoints, magnitude) = nodes(low + 0.5 * step, step, intervals);
        // `midpoints − sum` is the change of the doubled sum. A NaN compares
        // false, which ends the halving too.
        let unsettled = (0..N)
            .any(|k| (midpoints[k] - sum[k]).abs() > TRAPEZOID_AGREEMENT * magnitude[k]);
        for k in 0..N {
            sum[k] += midpoints[k];
        }
        intervals *= 2;
        step *= 0.5;
        if !unsettled || intervals >= TRAPEZOID_MAX_INTERVALS {
            return sum.map(|total| total * step);
        }
    }
}

/// Eigenvalues and first eigenvector components of a symmetric tridiagonal
/// `T = Q diag(lambda) Q'`: `lambda_i` and `Q[0, i]` in matching, not necessarily sorted, order.
/// It is [`symmetric_tridiagonal_eigen_with_probe`] with the probe `e₁`.
pub fn symmetric_tridiagonal_eigen_first_components(
    diagonal: &[f64],
    off_diagonal: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), QuadratureError> {
    let mut first_components = vec![0.0; diagonal.len()];
    if let Some(first) = first_components.first_mut() {
        *first = 1.0;
    }
    let eigenvalues =
        symmetric_tridiagonal_eigen_with_probe(diagonal, off_diagonal, &mut first_components)?;
    Ok((eigenvalues, first_components))
}

/// Eigenvalues of a symmetric tridiagonal `T = W diag(lambda) Wᵀ` together with `Wᵀ probe`, by
/// implicit-shift QL with Wilkinson shifts.
///
/// Every Givens rotation is applied to the vector `probe` instead of an `n × n` accumulator. With
/// `probe = e₁` this is Golub-Welsch (the first row of `W`); a general vector gives its
/// coordinates in the eigenbasis, which `gam_linalg::packed_symmetric_spectrum` needs after its
/// Householder reduction.
///
/// On return `probe[i]` is the coordinate of the entry vector along the unit eigenvector of the
/// returned `lambda[i]`, in the (unsorted) order of deflation. An eigenvector's sign is not
/// determined, so only sign-independent functionals of `probe` are reproducible.
///
/// # Errors
///
/// A shape mismatch between `diagonal`, `off_diagonal` and `probe`; a non-finite entry; an
/// eigenvalue or rotated probe component outside the finite `f64` range; non-convergence within
/// `30·n` sweeps.
pub fn symmetric_tridiagonal_eigen_with_probe(
    diagonal: &[f64],
    off_diagonal: &[f64],
    probe: &mut [f64],
) -> Result<Vec<f64>, QuadratureError> {
    let dimension = diagonal.len();
    let expected_off_diagonal = dimension.saturating_sub(1);
    if off_diagonal.len() != expected_off_diagonal {
        return Err(QuadratureError::InvalidTridiagonalShape {
            diagonal: dimension,
            off_diagonal: off_diagonal.len(),
        });
    }
    if probe.len() != dimension {
        return Err(QuadratureError::InvalidProbeLength {
            dimension,
            probe: probe.len(),
        });
    }
    if let Some((index, &value)) = diagonal
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(QuadratureError::NonFiniteEntry {
            diagonal: true,
            index,
            value,
        });
    }
    if let Some((index, &value)) = off_diagonal
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(QuadratureError::NonFiniteEntry {
            diagonal: false,
            index,
            value,
        });
    }
    if let Some((index, &value)) = probe
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(QuadratureError::NonFiniteProbeEntry { index, value });
    }
    if dimension == 0 {
        return Ok(Vec::new());
    }

    // Positive rescaling preserves the eigenvectors. At unit entry scale the sums of adjacent
    // diagonal magnitudes, the norm below and the shift arithmetic stay inside the exponent range:
    // diag=(1e308,1e308) must not deflate because two magnitudes sum to infinity.
    let entry_scale = diagonal
        .iter()
        .chain(off_diagonal.iter())
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    if entry_scale == 0.0 {
        // The identity eigenbasis is a valid choice for the zero matrix.
        return Ok(vec![0.0; dimension]);
    }
    let mut eigenvalues = diagonal
        .iter()
        .map(|value| value / entry_scale)
        .collect::<Vec<_>>();
    // The recurrence reads one zero beyond the physical off-diagonal, so the rotations need no
    // boundary branch.
    let mut off = vec![0.0; dimension];
    for (slot, value) in off.iter_mut().zip(off_diagonal) {
        *slot = value / entry_scale;
    }

    // Absolute deflation floor: `eps · ‖T‖_∞`.
    //
    // The relative test alone does not terminate on a rank-deficient Gram. For `F Fᵀ` with `F` of
    // `296 × 148` standard normals, `‖T‖ ≈ 9·10²` and the 148 null directions arrive as
    // `d ≈ 10⁻¹³`, `e ≈ 10⁻¹³`. The classical criterion asks
    // `|e_i| ⩽ ε(|d_i| + |d_{i+1}|) ≈ 4·10⁻²⁹` there, while every sweep re-injects rounding of
    // order `ε‖T‖ ≈ 2·10⁻¹³`.
    //
    // Deflating at `ε‖T‖` perturbs `T` by the amount its own factorization already carries, so the
    // eigenvalues keep the accuracy of a backward-stable dense method. It forfeits RELATIVE
    // accuracy on eigenvalues below that floor. A Gauss rule's nodes are absolute quantities, and
    // the certified packed-spectrum consumer discards every mode inside its own `ε·rank·θ_max`
    // floor, `rank` times wider than this one.
    //
    // The relative test stays beside it: where two adjacent diagonal magnitudes sum past `‖T‖_∞`
    // it is the looser of the two.
    let mut norm = 0.0_f64;
    for index in 0..dimension {
        let previous = if index > 0 { off[index - 1].abs() } else { 0.0 };
        norm = norm.max(eigenvalues[index].abs() + previous + off[index].abs());
    }
    let deflation_floor = f64::EPSILON * norm;

    let maximum_sweeps = QL_SWEEPS_PER_DIMENSION.saturating_mul(dimension);
    let mut sweeps = 0usize;
    for left in 0..dimension {
        loop {
            // Split at the first negligible off-diagonal at or after `left`.
            let mut split = left;
            while split + 1 < dimension {
                let local_scale = eigenvalues[split].abs() + eigenvalues[split + 1].abs();
                let coupling = off[split].abs();
                if coupling + local_scale == local_scale || coupling <= deflation_floor {
                    break;
                }
                split += 1;
            }
            if split == left {
                break;
            }
            if sweeps == maximum_sweeps {
                return Err(QuadratureError::EigenIterationDidNotConverge {
                    eigenvalue: left,
                    iterations: sweeps,
                });
            }
            sweeps += 1;

            // Wilkinson shift, formed from the leading 2x2 of the active block.
            let mut shift_coordinate =
                (eigenvalues[left + 1] - eigenvalues[left]) / (2.0 * off[left]);
            let mut radius = shift_coordinate.hypot(1.0);
            shift_coordinate = eigenvalues[split] - eigenvalues[left]
                + off[left] / (shift_coordinate + radius.copysign(shift_coordinate));
            let (mut sine, mut cosine) = (1.0, 1.0);
            let mut diagonal_correction = 0.0;
            let mut deflated_inside_sweep = false;

            for index in (left..split).rev() {
                let mut rotated_off = sine * off[index];
                let preserved_off = cosine * off[index];
                radius = rotated_off.hypot(shift_coordinate);
                off[index + 1] = radius;
                if radius == 0.0 {
                    // An exactly-zero rotation radius splits the block here: restore the diagonal
                    // and restart the sweep.
                    eigenvalues[index + 1] -= diagonal_correction;
                    off[split] = 0.0;
                    deflated_inside_sweep = true;
                    break;
                }
                sine = rotated_off / radius;
                cosine = shift_coordinate / radius;
                shift_coordinate = eigenvalues[index + 1] - diagonal_correction;
                radius = (eigenvalues[index] - shift_coordinate) * sine
                    + 2.0 * cosine * preserved_off;
                diagonal_correction = sine * radius;
                eigenvalues[index + 1] = shift_coordinate + diagonal_correction;
                shift_coordinate = cosine * radius - preserved_off;

                // Carry the probe through the same rotation.
                rotated_off = probe[index + 1];
                probe[index + 1] = sine * probe[index] + cosine * rotated_off;
                probe[index] = cosine * probe[index] - sine * rotated_off;
            }
            if deflated_inside_sweep {
                continue;
            }
            eigenvalues[left] -= diagonal_correction;
            off[left] = shift_coordinate;
            off[split] = 0.0;
        }
    }

    for value in eigenvalues.iter_mut() {
        *value *= entry_scale;
    }
    if eigenvalues
        .iter()
        .chain(probe.iter())
        .any(|value| !value.is_finite())
    {
        return Err(QuadratureError::SpectrumNotRepresentable);
    }
    Ok(eigenvalues)
}

/// Physicists' Gauss-Hermite rule for `integral exp(-x²) f(x) dx`.
#[derive(Clone, Debug)]
pub struct GaussHermiteRule {
    pub nodes: Vec<f64>,
    pub weights: Vec<f64>,
}

/// Construct an `n`-node physicists' Gauss-Hermite rule by Golub-Welsch.
pub fn gauss_hermite_rule(node_count: usize) -> Result<GaussHermiteRule, QuadratureError> {
    if node_count == 0 {
        return Err(QuadratureError::EmptyGaussHermiteRule);
    }
    let diagonal = vec![0.0; node_count];
    let off_diagonal = (1..node_count)
        .map(|index| ((index as f64) * 0.5).sqrt())
        .collect::<Vec<_>>();
    let (nodes, first_components) =
        symmetric_tridiagonal_eigen_first_components(&diagonal, &off_diagonal)?;
    let hermite_mass = std::f64::consts::PI.sqrt();
    let mut pairs = nodes
        .into_iter()
        .zip(first_components)
        .map(|(node, first)| (node, hermite_mass * first * first))
        .collect::<Vec<_>>();
    pairs.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mass = pairs.iter().map(|(_, weight)| weight).sum::<f64>();
    if !(mass.is_finite() && mass > 0.0) {
        return Err(QuadratureError::InvalidGaussHermiteMass { mass });
    }
    let normalization = hermite_mass / mass;
    Ok(GaussHermiteRule {
        nodes: pairs.iter().map(|(node, _)| *node).collect(),
        weights: pairs
            .into_iter()
            .map(|(_, weight)| weight * normalization)
            .collect(),
    })
}

/// Gauss-Hermite rule for the standard normal weight, as `(node, weight)` pairs: nodes `√2·x_i` and
/// weights `w_i/√π` of the physicists' rule. The weights sum to one, and the rule integrates
/// polynomials of degree `2n−1` exactly against `N(0,1)`.
pub fn standard_normal_gauss_hermite_rule(
    node_count: usize,
) -> Result<Vec<(f64, f64)>, QuadratureError> {
    let rule = gauss_hermite_rule(node_count)?;
    let sqrt_pi = std::f64::consts::PI.sqrt();
    Ok(rule
        .nodes
        .iter()
        .zip(rule.weights.iter())
        .map(|(&node, &weight)| (std::f64::consts::SQRT_2 * node, weight / sqrt_pi))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_normal_rule_integrates_normal_moments_through_degree_nine_784() {
        // E[z^k] against N(0,1): 1, 0, 1, 0, 3, 0, 15, 0, 105, 0. A five-node rule is exact
        // through degree nine, so every one of these moments must come back to roundoff.
        let rule = standard_normal_gauss_hermite_rule(5).expect("five-node standard-normal rule");
        let expected = [1.0, 0.0, 1.0, 0.0, 3.0, 0.0, 15.0, 0.0, 105.0, 0.0];
        for (degree, &moment) in expected.iter().enumerate() {
            let integrated: f64 = rule
                .iter()
                .map(|&(node, weight)| weight * node.powi(degree as i32))
                .sum();
            assert!(
                (integrated - moment).abs() <= 1e-11 * (1.0 + moment),
                "E[z^{degree}] by the five-node rule is {integrated}, expected {moment}"
            );
        }
    }

    #[test]
    fn seven_node_gauss_hermite_matches_reference_rule() {
        let expected_nodes = [
            -2.651_961_356_835_233_4,
            -1.673_551_628_767_471_4,
            -0.816_287_882_858_964_7,
            0.0,
            0.816_287_882_858_964_7,
            1.673_551_628_767_471_4,
            2.651_961_356_835_233_4,
        ];
        let expected_weights = [
            0.000_971_781_245_099_519_1,
            0.054_515_582_819_127_03,
            0.425_607_252_610_127_8,
            0.810_264_617_556_807_3,
            0.425_607_252_610_127_8,
            0.054_515_582_819_127_03,
            0.000_971_781_245_099_519_1,
        ];
        let rule = gauss_hermite_rule(7).expect("seven-node rule");
        for index in 0..7 {
            assert!((rule.nodes[index] - expected_nodes[index]).abs() <= 1.0e-12);
            assert!((rule.weights[index] - expected_weights[index]).abs() <= 1.0e-12);
        }
    }

    #[test]
    fn tridiagonal_shape_and_finiteness_are_validated() {
        assert!(matches!(
            symmetric_tridiagonal_eigen_first_components(&[0.0, 0.0], &[]),
            Err(QuadratureError::InvalidTridiagonalShape { .. })
        ));
        assert!(matches!(
            symmetric_tridiagonal_eigen_first_components(&[f64::NAN], &[]),
            Err(QuadratureError::NonFiniteEntry { diagonal: true, .. })
        ));
        assert!(matches!(
            symmetric_tridiagonal_eigen_with_probe(&[1.0, 2.0], &[0.5], &mut [1.0]),
            Err(QuadratureError::InvalidProbeLength { dimension: 2, probe: 1 })
        ));
        assert!(matches!(
            symmetric_tridiagonal_eigen_with_probe(&[1.0, 2.0], &[0.5], &mut [1.0, f64::NAN]),
            Err(QuadratureError::NonFiniteProbeEntry { index: 1, .. })
        ));
    }

    /// The path-graph Laplacian `tridiag(-1; 1, 2, …, 2, 1)` has the exact
    /// spectrum `2 − 2cos(kπ/n)`, including an exact zero, and its eigenvector
    /// rotations must preserve the probe's Euclidean mass.
    #[test]
    fn tridiagonal_probe_spectrum_matches_the_path_laplacian() {
        let n = 64usize;
        let mut diagonal = vec![2.0; n];
        diagonal[0] = 1.0;
        diagonal[n - 1] = 1.0;
        let off_diagonal = vec![-1.0; n - 1];
        let mut probe = (0..n).map(|i| (0.37 * i as f64).sin() + 0.5).collect::<Vec<_>>();
        let mass = probe.iter().map(|value| value * value).sum::<f64>();
        let mut eigenvalues =
            symmetric_tridiagonal_eigen_with_probe(&diagonal, &off_diagonal, &mut probe)
                .expect("path Laplacian spectrum");
        eigenvalues.sort_by(f64::total_cmp);
        // Backward stability: every eigenvalue within `n·ε·‖T‖_∞`, `‖T‖_∞ = 4`.
        let tolerance = n as f64 * f64::EPSILON * 4.0;
        for (k, actual) in eigenvalues.iter().enumerate() {
            let expected = 2.0 - 2.0 * (std::f64::consts::PI * k as f64 / n as f64).cos();
            assert!(
                (actual - expected).abs() <= tolerance,
                "eigenvalue {k}: {actual} vs {expected}"
            );
        }
        let rotated_mass = probe.iter().map(|value| value * value).sum::<f64>();
        // At most `n` rotations per sweep over `O(n)` sweeps, each exact to `ε`.
        assert!((rotated_mass - mass).abs() <= (n * n) as f64 * f64::EPSILON * mass);
    }
}
