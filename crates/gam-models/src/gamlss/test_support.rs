//! Shared test-only oracles for the gamlss family stack.
//!
//! Items here exist purely to pin production fast paths against a dense,
//! single-source reference. They are exercised from more than one gamlss test
//! module (the `dispersion_family` unit tests and the family-level behaviour
//! tests in `tests.rs`), so they live at the common parent.

use gam_math::jet_scalar::JetScalar;
use statrs::function::gamma::ln_gamma;

use super::channel_rows::ChannelRow;
use super::dispersion_family::{DispersionFamilyKind, DispersionRow};
use crate::custom_family::{CustomFamily, ParameterBlockSpec, ParameterBlockState};
use gam_problem::custom_family::jeffreys_rotated_axis_rows;
use ndarray::{Array1, Array2};

/// The derivatives of the Jeffreys information that `family` forms along every coefficient in one
/// walk over its rows, against its derivatives along one direction at a time.
pub(crate) fn assert_jeffreys_walks(
    family: &impl CustomFamily,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    u: &Array1<f64>,
) {
    let p = u.len();
    let basis = Array2::from_shape_fn((p, p.min(3)), |(i, j)| {
        (0.7 + 1.9 * i as f64 - 0.8 * j as f64).sin()
    });
    let axis = |a: usize| Array1::from_shape_fn(p, |b| if a == b { 1.0 } else { 0.0 });
    let axes = |along: &dyn Fn(&Array1<f64>) -> Result<Option<Array2<f64>>, String>| {
        (0..p)
            .map(|a| along(&axis(a)).expect("one direction").expect("the information moves"))
            .collect::<Vec<_>>()
    };
    let rotated =
        |axes: &[Array2<f64>]| jeffreys_rotated_axis_rows(axes, basis.view()).expect("rotation");
    let close = |got: &Array2<f64>, want: &Array2<f64>, label: &str| {
        assert_eq!(got.dim(), want.dim(), "{label}: shape");
        let largest = want.iter().fold(0.0_f64, |largest, v| largest.max(v.abs()));
        let worst = (got - want).iter().fold(0.0_f64, |worst, v| worst.max(v.abs()));
        assert!(largest > 1e-6, "{label}: the reference vanishes");
        assert!(worst <= 1e-11 * largest, "{label}: {worst:.3e} off on a scale of {largest:.3e}");
    };

    let first = axes(&|axis| {
        family.joint_jeffreys_information_directional_derivative_with_specs(states, specs, axis)
    });
    let walk = family
        .jeffreys_rotated_first_derivative()
        .expect("a first derivative in one walk")
        .first_directional_rotated_all_axes(states, specs, basis.view())
        .expect("first derivative");
    close(&walk, &rotated(&first), "first derivative");

    let second = [u.clone(), u.mapv(|entry| 0.4 - entry * entry)].map(|u| {
        let second = axes(&|axis| {
            family.joint_jeffreys_information_second_directional_derivative_with_specs(
                states, specs, &u, axis,
            )
        });
        (u, second)
    });
    let directions = second.each_ref().map(|(u, _)| u.clone());
    let mut seen = Vec::new();
    let formed = family
        .joint_jeffreys_information_second_directional_rotated_all_axes_each_with_specs(
            states,
            specs,
            &directions,
            basis.view(),
            &mut |index, walk| {
                close(&walk, &rotated(&second[index].1), "second derivative");
                seen.push(index);
                Ok(())
            },
        )
        .expect("second derivative");
    assert!(formed && seen == [0, 1], "a second derivative for each direction, got {seen:?}");

    let kernels: Vec<Array2<f64>> = (0..p)
        .map(|b| {
            Array2::from_shape_fn((p, p), |(i, j)| {
                (0.3 * b as f64 + 1.1 * (i + j) as f64).cos() + 0.2 * (i * j) as f64
            })
        })
        .collect();
    let mut seen = Vec::new();
    family
        .jeffreys_axis_contractions()
        .expect("contractions in one walk")
        .second_directional_axis_contractions_each(
            states,
            specs,
            &directions,
            &|| kernels.clone(),
            &mut |index, walk| {
                let want = Array2::from_shape_fn((p, p), |(a, b)| {
                    (&second[index].1[a] * &kernels[b]).sum()
                });
                close(&walk, &want, "contractions of the second derivative");
                seen.push(index);
                Ok(())
            },
        )
        .expect("contractions");
    assert_eq!(seen, [0, 1], "contractions for each direction");

    let Some(third) = family.jeffreys_third_information_derivative() else { return };
    let [u, v] = &directions;
    let every_axis = third
        .third_directional_all_axes(states, specs, u, v)
        .expect("third derivative")
        .expect("the family declares it");
    let walk = third
        .third_directional_rotated_all_axes(states, specs, u, v, basis.view())
        .expect("rotated third derivative")
        .expect("the family declares it");
    close(&walk, &rotated(&every_axis), "third derivative");

    // The families with a third derivative also contract the second one with a fixed matrix.
    let contracted = family
        .joint_jeffreys_information_contracted_trace_hessian_with_specs(states, specs, &kernels[0])
        .expect("contracted trace")
        .expect("the family contracts its information");
    let mut traces = Array2::<f64>::zeros((p, p));
    for a in 0..p {
        let second = axes(&|b| {
            family.joint_jeffreys_information_second_directional_derivative_with_specs(
                states, specs, &axis(a), b,
            )
        });
        for (b, second) in second.iter().enumerate() {
            traces[[a, b]] = (second * &kernels[0]).sum();
        }
    }
    close(&contracted, &traces, "contracted trace of the second derivative");
}

fn upper(matrix: [[f64; 2]; 2]) -> (f64, f64, f64) {
    (matrix[0][0], matrix[0][1], matrix[1][1])
}

/// The entries `(μμ, μd, dd)` of a dispersion row's Hessian of the loss.
pub(crate) fn dispersion_row_observed_hessian_weights(
    kind: DispersionFamilyKind,
    yi: f64,
    eta_mu: f64,
    eta_d: f64,
    prior_weight: f64,
) -> (f64, f64, f64) {
    upper(DispersionRow::at(kind, yi, eta_mu, eta_d, prior_weight, 2).gradient_hessian().1)
}

/// The derivative of [`dispersion_row_observed_hessian_weights`] along `(du_mu, du_d)`.
pub(crate) fn dispersion_row_observed_hessian_directional(
    kind: DispersionFamilyKind,
    yi: f64,
    eta_mu: f64,
    eta_d: f64,
    prior_weight: f64,
    du_mu: f64,
    du_d: f64,
) -> (f64, f64, f64) {
    upper(DispersionRow::at(kind, yi, eta_mu, eta_d, prior_weight, 3).third(&[du_mu, du_d]))
}

/// Test oracle for the Tweedie series `ln W(y, η_d)` as a jet in `η_d` (#3511).
///
/// `W = Σ_{j≥1} e^{z_j}` with `z_j = j (c₀ + η_d/(p−1)) − ln Γ(j+1) − ln Γ(jα)`,
/// `α = (2−p)/(p−1)` and `c₀ = α (ln y − ln(p−1)) − ln(2−p)`, so each term is
/// the algebra's own `exp` of an affine function of `η_d` and every derivative
/// channel comes from the jet arithmetic, not from the production cumulant
/// formulas. The walk runs upward from `j = 1` and stops once a term is `TAIL`
/// nats below the running maximum: `z_j` is concave in `j`, so every later term
/// is smaller still and falls geometrically, and `e^{−100}` is far below the
/// double-precision resolution of the sum. The terms are scaled by the maximum
/// before summation so the sum is formed at unit magnitude.
///
/// Each term's `η_d` slope is also taken relative to the largest term's index
/// `j*`: `ln W = ln Σ e^{z_j − (j*/(p−1))·η_d} + (j*/(p−1))·η_d`. The `k`-th
/// derivative of `ln W` is the `k`-th cumulant of `j/(p−1)` under `π_j ∝ e^{z_j}`,
/// which the jet algebra reaches through the raw moments of the slope. Raw moments
/// of `j/(p−1)` itself are of order `(j*/(p−1))^k` and cancel down to a cumulant of
/// order `(σ_j/(p−1))^k`: at `p = 1.1` and `j* ≈ 18` the third cumulant is formed
/// from terms near `6·10⁶` and carries a roundoff of `1e-9`, the size of the
/// production row program's disagreement with this oracle. Slopes relative to
/// `j*` leave the raw moments at the cumulants' own scale.
pub(crate) fn tweedie_log_series_jet<S: JetScalar<K>, const K: usize>(
    eta_d: &S,
    yi: f64,
    p: f64,
) -> S {
    const TAIL: f64 = 100.0;
    let alpha = (2.0 - p) / (p - 1.0);
    let rate = 1.0 / (p - 1.0);
    let c0 = alpha * (yi.ln() - (p - 1.0).ln()) - (2.0 - p).ln();
    let eta0 = eta_d.value();
    let c = c0 + rate * eta0;
    let mut z_ref = f64::NEG_INFINITY;
    let mut j_ref = 1usize;
    let mut last = 1usize;
    loop {
        let jf = last as f64;
        let z = jf * c - ln_gamma(jf + 1.0) - ln_gamma(jf * alpha);
        assert!(z.is_finite(), "Tweedie series oracle term {last} is not finite");
        if z > z_ref {
            z_ref = z;
            j_ref = last;
        } else if z < z_ref - TAIL {
            break;
        }
        last += 1;
        assert!(last < 10_000_000, "Tweedie series oracle did not reach its tail");
    }
    let slope_ref = j_ref as f64 * rate;
    let mut series: Option<S> = None;
    for j in 1..=last {
        let jf = j as f64;
        // `z_j − z_ref` at `η_d`, with the slope `j·rate` split as
        // `(j − j*)·rate` on the jet plus `j*·rate` on its value.
        let term = eta_d
            .scale((jf - j_ref as f64) * rate)
            .add_constant(
                jf * c0 - ln_gamma(jf + 1.0) - ln_gamma(jf * alpha) + slope_ref * eta0 - z_ref,
            )
            .exp();
        series = Some(match series {
            None => term,
            Some(sum) => sum.add(&term),
        });
    }
    // The returned jet adds back `j*·rate·(η_d − η₀)`, whose value is exactly zero.
    series
        .expect("the Tweedie series oracle sums at least one term")
        .ln()
        .add_constant(z_ref)
        .add(&eta_d.scale(slope_ref).add_constant(-(slope_ref * eta0)))
}

/// Tweedie compound Poisson–Gamma row NLL written ONCE over a generic
/// [`JetScalar<2>`], seeded directly on the PREDICTOR primaries `(η_μ, η_d)`
/// (#932).
///
/// Unlike the NB/Gamma/Beta oracles — which seed on the natural parameters and
/// let the caller apply the precision→η chain via the Fisher-orthogonal
/// `precision²·info` shortcut — this tower carries `μ = exp(η_μ)` and
/// `κ = 1/φ = exp(η_d)` INSIDE the program, so `tower.g[1]` / `tower.h[1][1]`
/// are the η_d-space score and OBSERVED information directly.
///
/// Both density branches are the exact Tweedie density (#3511):
/// * `y > 0` — `ℓ = w·[ −κ (μ^{2−p}/(2−p) − y μ^{1−p}/(1−p)) + ln W(y, η_d) − ln y ]`
///   with the series `ln W` from [`tweedie_log_series_jet`].
/// * `y = 0` — the compound-Poisson point mass `ℓ = w·[ −μ^{2−p}/(φ(2−p)) ]`.
///
/// Production consumes the pruned single-axis `dispersion_tweedie_disp_order2`;
/// this `K=2` generic is the dense oracle / cross-tool witness that pins it.
#[inline]
pub(crate) fn dispersion_tweedie_nll_generic<S: JetScalar<2>>(
    yi: f64,
    eta_mu: f64,
    eta_d: f64,
    p: f64,
    wi: f64,
) -> S {
    let one_minus_p = 1.0 - p;
    let two_minus_p = 2.0 - p;
    // μ = exp(η_μ) and the precision predictor η_d as jets in the predictor
    // primaries, so the whole derivative tower is in η-space.
    let mu = S::variable(eta_mu, 0).exp();
    let eta_d = S::variable(eta_d, 1);
    if yi > 0.0 {
        let kappa = eta_d.exp();
        let kernel = mu
            .powf(two_minus_p)
            .scale(1.0 / two_minus_p)
            .sub(&mu.powf(one_minus_p).scale(yi / one_minus_p));
        let loglik = kappa
            .mul(&kernel)
            .neg()
            .add(&tweedie_log_series_jet::<S, 2>(&eta_d, yi, p))
            .sub(&S::constant(yi.ln()));
        loglik.scale(-wi)
    } else {
        // Exact point mass P(Y=0) = exp(−μ^{2−p}/(φ(2−p))).
        let phi = eta_d.scale(-1.0).exp();
        let c = mu.powf(two_minus_p).scale(1.0 / two_minus_p);
        let loglik = c.mul(&phi.recip()).scale(-1.0);
        loglik.scale(-wi)
    }
}
