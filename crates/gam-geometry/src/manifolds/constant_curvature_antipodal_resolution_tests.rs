//! How near the antipodal fold the κ box may end (#2687, #2902).
//!
//! `gam_terms::smooth::constant_curvature_kappa_chart_fraction` stops the box at the fraction
//! `1 − ε^{1/6}` of the way to the fold `κ‖x‖‖c‖ = 1`. It derives that from the law measured here:
//! the κ-Hessian of the distance, which the outer Newton step reads, has the relative error
//! `ε/D^{3/2}`, where `D = (1 − κR²)²` for the opposite points `(±R, 0)`.

use super::constant_curvature::{ConstantCurvature, distance_kappa_jet};

/// `∂²d/∂κ²` of the distance `d(κ) = 4·arctan(R√κ)/√κ` between `(±R, 0)`. Its terms have one
/// sign, so it keeps its digits up to the fold. With `s = √κ`,
/// `∂²/∂κ² = (∂²/∂s² − (1/s)·∂/∂s)/(4s²)`.
fn kappa_hessian_reference(r: f64, kappa: f64) -> f64 {
    let s = kappa.sqrt();
    let rs = r * s;
    let den = 1.0 + rs * rs;
    // d'(s) = 4N/s² with N = Rs/(1 + R²s²) − arctan(Rs) and N' = −2R³s²/(1 + R²s²)².
    let n = rs / den - rs.atan();
    let n_s = -2.0 * r * rs * rs / (den * den);
    let d_s = 4.0 * n / (s * s);
    let d_ss = 4.0 * (n_s / (s * s) - 2.0 * n / (s * s * s));
    (d_ss - d_s / s) / (4.0 * s * s)
}

#[test]
fn the_kappa_hessian_resolution_law_is_epsilon_over_d_to_the_three_halves_2687() {
    const R: f64 = 0.6;
    let x = ndarray::array![R, 0.0];
    let y = ndarray::array![-R, 0.0];
    let eps = f64::EPSILON;
    let relative_error = |t: f64| {
        let kappa = t / (R * R);
        let reference = kappa_hessian_reference(R, kappa);
        let (_, _, got) = distance_kappa_jet(&ConstantCurvature::new(2, kappa), x.view(), y.view())
            .expect("inside the fold");
        ((got - reference) / reference).abs()
    };

    // A wrong exponent would move `c = rel·D^{3/2}/ε` by decades over this sweep.
    let constants = [1e-3, 1e-4, 1e-5, 1e-6].map(|gap: f64| {
        let t = 1.0 - gap;
        let d = (1.0 - t) * (1.0 - t);
        relative_error(t) * d.powf(1.5) / eps
    });
    let smallest = constants.iter().copied().fold(f64::MAX, f64::min);
    let largest = constants.iter().copied().fold(0.0_f64, f64::max);
    assert!(smallest >= 0.05 && largest <= 50.0, "{constants:?}");
    assert!(largest / smallest <= 20.0, "{constants:?}");

    // The end of the box has `D = ε^{1/3}`: half the mantissa is left for the Newton step.
    let at_the_end = relative_error(1.0 - eps.powf(1.0 / 6.0));
    assert!(
        at_the_end <= largest * eps.sqrt(),
        "at the end of the box the κ-Hessian is {at_the_end:.3e} off, with c = {largest:.3}"
    );
}
