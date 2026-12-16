//! Truncated spectral coefficient builders and Legendre-recurrence evaluation
//! for intrinsic S² (sphere) Wahba smooths.
//!
//! These routines are pure scalar math (no dependency on the rest of the
//! basis machinery): one builds the truncated per-degree coefficient array and
//! one evaluates the zonal kernel `Σ_ℓ c_ℓ P_ℓ(cos γ)` and its derivatives.

/// Build the truncated Sobolev coefficient array
/// `c_0 = 0`, `c_ℓ = (2ℓ+1) / (4π · [ℓ(ℓ+1)]^m)` for `ℓ = 1..=lmax`.
/// Returned vector has length `lmax + 1` with `result[ℓ] = c_ℓ`.
pub(crate) fn sobolev_s2_truncated_coefficients(lmax: usize, m: usize) -> Vec<f64> {
    let four_pi = 4.0 * std::f64::consts::PI;
    let mut coeffs = vec![0.0_f64; lmax + 1];
    let mi = m as i32;
    for ell in 1..=lmax {
        let l = ell as f64;
        let eigen = (l * (l + 1.0)).powi(mi);
        coeffs[ell] = (2.0 * l + 1.0) / (four_pi * eigen);
    }
    coeffs
}

/// `Σ_ℓ c_ℓ P_ℓ` at `cos_gamma`, differentiated `ORDER` (0, 1 or 2) times with respect to it.
///
/// ```text
///   P_ℓ(x) = ((2ℓ − 1)·x·P_{ℓ−1}(x) − (ℓ − 1)·P_{ℓ−2}(x)) / ℓ
///   P'_ℓ(x) = (2ℓ − 1)·P_{ℓ−1}(x) + P'_{ℓ−2}(x),   and the same once more for P''_ℓ
/// ```
///
/// These recurrences hold on the closed interval. The usual
/// `P'_ℓ = ℓ(P_{ℓ−1} − x·P_ℓ)/(1 − x²)` is `0/0` at the poles and loses half the digits near
/// them.
#[inline]
pub(crate) fn legendre_series<const ORDER: usize>(cos_gamma: f64, coeffs: &[f64]) -> f64 {
    let x = cos_gamma.clamp(-1.0, 1.0);
    // [P, P', P''] at degrees ℓ − 2 and ℓ − 1.
    let mut before = [1.0, 0.0, 0.0];
    let mut last = [x, 1.0, 0.0];
    let mut sum: f64 = coeffs.iter().zip([before[ORDER], last[ORDER]]).map(|(c, p)| c * p).sum();
    for (degree, coefficient) in coeffs.iter().enumerate().skip(2) {
        let l = degree as f64;
        let odd = 2.0 * l - 1.0;
        let mut next = [(odd * x * last[0] - (l - 1.0) * before[0]) / l, 0.0, 0.0];
        for k in 1..=ORDER {
            next[k] = odd * last[k - 1] + before[k];
        }
        sum += coefficient * next[ORDER];
        before = last;
        last = next;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::sphere_half_angle::{SphereTrig, half_angle_separation_scalar};
    use crate::basis::{SphereWahbaKernel, spherical_wahba_kernel_matrix_with_kind};
    use ndarray::array;

    /// The constant mode is penalty-null and the rest decay like `ℓ^{1−2m}`; at the point
    /// itself `P_ℓ(1) = 1` and at its antipode `P_ℓ(−1) = (−1)^ℓ`.
    #[test]
    fn truncated_series_has_its_exact_values_at_the_poles() {
        for m in 1..=4 {
            for lmax in [5_usize, 20, 50] {
                let coeffs = sobolev_s2_truncated_coefficients(lmax, m);
                assert_eq!((coeffs.len(), coeffs[0]), (lmax + 1, 0.0));
                assert!(coeffs[1..].windows(2).all(|pair| pair[0] > pair[1] && pair[1] > 0.0));
                let same: f64 = coeffs.iter().sum();
                let opposite: f64 = coeffs.iter().step_by(2).sum::<f64>()
                    - coeffs.iter().skip(1).step_by(2).sum::<f64>();
                for (cos_gamma, expected) in [(1.0, same), (-1.0, opposite)] {
                    let got = legendre_series::<0>(cos_gamma, &coeffs);
                    assert!(
                        (got - expected).abs() < 1e-13,
                        "m={m}, lmax={lmax}, cos γ={cos_gamma}: {got:e} against {expected:e}"
                    );
                }
            }
        }
    }

    /// The kernel matrix is the series at each pair's separation, whichever point comes first,
    /// also for a pair so close that the dot product rounds its separation away.
    #[test]
    fn truncated_kernel_matrix_is_the_series_at_every_pair() {
        let points = array![
            [12.5_f64, -34.0],
            [12.5 + 1.0e-8, -34.0],
            [40.0, 10.0],
            [-30.0, 100.0],
            [-89.0, 0.0],
            [0.0, 180.0],
            [60.0, -179.9],
        ];
        let trig: Vec<SphereTrig<f64>> = points
            .outer_iter()
            .map(|p| SphereTrig::from_radians(p[0].to_radians(), p[1].to_radians()))
            .collect();
        for (m, lmax) in [(1_usize, 10_u16), (2, 20), (4, 30)] {
            let coeffs = sobolev_s2_truncated_coefficients(usize::from(lmax), m);
            let matrix = spherical_wahba_kernel_matrix_with_kind(
                points.view(),
                points.view(),
                m,
                false,
                SphereWahbaKernel::SobolevTruncated { lmax },
            )
            .expect("kernel matrix");
            for ((i, j), &got) in matrix.indexed_iter() {
                let separation = half_angle_separation_scalar(trig[i], trig[j]);
                let expected = legendre_series::<0>(separation.cos_gamma(), &coeffs);
                assert!(
                    (got - expected).abs() < 1e-12,
                    "m={m}, lmax={lmax}, pair ({i}, {j}): {got:e} against {expected:e}"
                );
            }
        }
    }
}
