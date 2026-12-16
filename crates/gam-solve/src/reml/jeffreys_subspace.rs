//! Shared under-identified-subspace selector for the universal Jeffreys/Firth
//! robustness machinery.
//!
//! The Jeffreys penalty `Phi = 1/2 log|I(beta)|` is only ever applied to the
//! directions that are identified by NEITHER the data nor a proper prior — the
//! "under-identified span". Penalized smooth directions already carry a proper
//! wiggliness prior (their `S_lambda` curvature), so applying Jeffreys there
//! would double-regularize and bias the smooth fit. This module produces the
//! orthonormal basis `Z_J` of that span for one parameter block.
//!
//! Three answers to "which directions" have shipped here, and a reader needs to
//! know which one is live for which caller, because the module has carried two
//! contradictory rationales at once:
//!
//!   1. **The FULL identifiable span** (`Z_J = I_p`), justified by the penalty
//!      being self-limiting: its `O(1)` score is dominated by the data's `O(n)`
//!      Fisher information, so on a data-identified direction its only effect is
//!      the `O(1/n)` Firth bias correction. This is still the DEFAULT, and it is
//!      what reaches a near-separation on a penalized spline direction (the
//!      residual BMS-probit pathology). Its premise fails wherever the data's
//!      information is not `O(n)` in any direction — a quasi-separated softmax
//!      has `W = diag(p) − ppᵀ ≈ 0.005` per row (gam#2612).
//!   2. **`ker(S_aggregate)`** ([`jeffreys_subspace_from_penalty`]), for a family
//!      that states its aggregate: penalized directions already carry a proper
//!      wiggliness prior, so a second one there is a duplicate. True for any
//!      `λ > 0`, and false in MAGNITUDE when the selected `λ` rails at its floor
//!      (gam#2612).
//!   3. **The MEASURED span** ([`under_identified_subspace_in_metric`]): the directions
//!      whose `H + S_λ` curvature is under one observation-equivalent, at the
//!      smoothing actually selected. This is what (1) and (2) each approximate
//!      from one side, and it is what a caller with a certified mode should use.
//!
//! Everything here is pure linear algebra; the caller owns the constancy
//! contract, since `Z_J` must not move while `Φ`'s derivative tower is being
//! differentiated.
//!
//! Both tiers of the robustness machinery consume the SAME `Z_J`:
//!   * Tier A (single-eta GLM via `FirthDenseOperator`) scopes the Fisher
//!     information to `X * Z_J`.
//!   * Tier B (coupled multi-predictor custom-family joint Newton, e.g. BMS)
//!     restricts the joint-Hessian Jeffreys term `Phi_J = 1/2 log|Z_J^T H Z_J|`
//!     to the same span.
//!
//! Everything here is pure linear algebra on the block's penalty matrices.
//! Robustness is the unconditional default; the conditioning gate in
//! [`joint_jeffreys_term`] (self-limiting, returns the exact zero contribution on
//! a well-conditioned fit) is the only "apply where needed" mechanism.

use faer::Side;
mod mixed;
mod scalar_third;
use gam_linalg::faer_ndarray::{FaerCholesky, FaerEigh};
use gam_linalg::lanczos::{SymmetricLanczosOptions, symmetric_lanczos_eigenpairs};
use ndarray::{Array1, Array2, ArrayView2};

#[inline]
pub(crate) fn norm2_slice(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Replace both triangles of a dense square matrix by their arithmetic mean.
///
/// Every caller supplies an owned `Array2` created by ndarray or a dense matrix
/// product, hence standard contiguous row-major storage is part of the local
/// contract. Working on that storage directly keeps the ubiquitous spectral
/// symmetrization pass linear and lets the compiler eliminate per-entry
/// dimension/stride checks.
fn symmetrize_contiguous(matrix: &mut Array2<f64>) {
    let (rows, columns) = matrix.dim();
    assert_eq!(
        rows, columns,
        "spectral symmetrization requires a square matrix"
    );
    let values = matrix
        .as_slice_mut()
        .expect("owned dense spectral matrix is contiguous");
    for row in 0..rows {
        for column in (row + 1)..columns {
            let upper = row * columns + column;
            let lower = column * columns + row;
            let average = 0.5 * (values[upper] + values[lower]);
            values[upper] = average;
            values[lower] = average;
        }
    }
}

/// Relative floor on a reduced-information eigenvalue, as a fraction of the
/// dominant (identified) curvature `λ_max`. Negligible on data-identified
/// directions (whose curvature is `O(n) · λ_max`-scale), positive on separating
/// directions, keeping the Jeffreys log-det finite even when the observed
/// information is indefinite at an off-mode trial point.
pub(crate) const REDUCED_INFO_RELATIVE_FLOOR: f64 = 1e-10;

/// Absolute floor for the degenerate case where every reduced eigenvalue is
/// (near) zero, so `λ_max ≈ 0` cannot scale the relative floor.
pub(crate) const REDUCED_INFO_ABSOLUTE_FLOOR: f64 = 1e-12;

/// Upper saturation scale `Λ` of the Jeffreys antiderivative: once a
/// direction is identified at the conditioning gate's own "clearly
/// identified" curvature (`CONDITIONING_GATE_ABSOLUTE_CLEAR` observation-
/// equivalents), additional information carries no additional prior reward.
/// `max(·, floor)` keeps the branch order well-defined in the (extreme-scale)
/// regime where the relative floor exceeds the gate scale; the joins remain
/// C¹ automatically there because the log window simply collapses to empty.
/// In that regime the conditioning gate is zero (its floor-collapse factor,
/// [`floor_collapse_weight_derivatives`]), so these branches shape no value the
/// objective reads (gam#2765).
#[inline]
pub(crate) fn jeffreys_cap(floor: f64) -> f64 {
    CONDITIONING_GATE_ABSOLUTE_CLEAR.max(floor)
}

/// The bottom saturation's profile `w(t) = 1/(1 + t⁴)` at `t = λ/floor < 0`,
/// held as the bounded factors `e_k = tᵏ·w(t)`, `k = 0..=4` (gam#2982).
///
/// `w = 1 − t⁴ + O(t⁸)`, so the bottom branch `d = w(t)/floor` leaves the
/// plateau `d = 1/floor` with its first three `λ`-derivatives zero, and every
/// `tᵖ·w⁽ᑫ⁾` the branch's floor partials read is a sum of `c·t^{n}·w^{q+1}`
/// with `n ≤ 4(q + 1)`: a product of `q + 1` factors `e_k`, each bounded by one,
/// so no partial overflows or cancels to `∞·0` at any `|t|`.
struct BottomProfile {
    e: [f64; 5],
}

impl BottomProfile {
    fn new(lam: f64, floor: f64) -> Self {
        let t = lam / floor;
        let e = if t.abs() <= 1.0 {
            let w = (1.0 + t.powi(4)).recip();
            [w, t * w, t * t * w, t.powi(3) * w, t.powi(4) * w]
        } else {
            // tᵏ/(1 + t⁴) = s^{4−k}/(1 + s⁴) with s = 1/t.
            let s = t.recip();
            let v = (1.0 + s.powi(4)).recip();
            [s.powi(4) * v, s.powi(3) * v, s * s * v, s * v, v]
        };
        Self { e }
    }

    /// `tᵖ·w⁽ᑫ⁾(t)` for `q ≤ 3`, `p ≤ q + 4`, from `w' = −4t³w²`,
    /// `w'' = (20t⁶ − 12t²)w³` and `w''' = (−120t⁹ + 240t⁵ − 24t)w⁴`.
    fn monomial(&self, p: usize, q: usize) -> f64 {
        const TERMS: [&[(usize, f64)]; 4] = [
            &[(0, 1.0)],
            &[(3, -4.0)],
            &[(6, 20.0), (2, -12.0)],
            &[(9, -120.0), (5, 240.0), (1, -24.0)],
        ];
        TERMS[q]
            .iter()
            .map(|&(degree, coefficient)| {
                let mut remaining = p + degree;
                let mut value = coefficient;
                for _ in 0..=q {
                    let k = remaining.min(4);
                    value *= self.e[k];
                    remaining -= k;
                }
                assert_eq!(remaining, 0, "t^{p}·w^({q}) needs p ≤ q + 4");
                value
            })
            .sum()
    }
}

/// `G(t) = ∫₀ᵗ ds/(1 + s⁴)`, the antiderivative of the bottom profile: odd, with
/// `G(t) = [½·ln((t² + √2t + 1)/(t² − √2t + 1)) + atan2(√2t, 1 − t²)]/(2√2)` for
/// `t ≥ 0` and `G(±∞) = ±π/(2√2)`.
fn bottom_profile_antiderivative(t: f64) -> f64 {
    let s = t.abs();
    let root2 = std::f64::consts::SQRT_2;
    let magnitude = (0.5 * (2.0 * root2 * s / (s * s - root2 * s + 1.0)).ln_1p()
        + (root2 * s).atan2(1.0 - s * s))
        / (2.0 * root2);
    magnitude.copysign(t)
}

/// Slope `d(λ) = g'(λ)` of the Jeffreys eigenvalue antiderivative `g`, a
/// BOUNDED, MONOTONE function of the reduced eigenvalue (gam#979), with
/// `Λ = jeffreys_cap(floor)`:
///
///   * `λ ≥ Λ`:           `g = ln Λ + 1 − Λ/λ`,                `d = Λ/λ²`
///     (TOP saturation: a direction already identified at the gate's
///     clearly-identified scale earns no further prior reward; `g → ln Λ + 1`,
///     `d → 0` as `λ → ∞`);
///   * `floor ≤ λ < Λ`:   `g = ln λ`,                          `d = 1/λ`
///     (the exact Jeffreys log-volume on the under-identified window — the
///     only region where the prior is meant to act);
///   * `0 ≤ λ < floor`:   `g = λ/floor + ln(floor) − 1`,       `d = 1/floor`
///     (the #787 linear continuation — C¹ at `+floor`, preserves the
///     1/floor separation bound);
///   * `λ < 0`:           `g = ln(floor) − 1 + G(λ/floor)`,    `d = w(λ/floor)/floor`
///     with `w(t) = 1/(1 + t⁴)` and `G = ∫₀ᵗ w` (BOTTOM saturation;
///     [`BottomProfile`], [`bottom_profile_antiderivative`]). `g → ln(floor) − 1 −
///     π/(2√2)`, `d → 0` as `λ → −∞`, and `d ≤ 1/floor` keeps the separation bound.
///
/// The joins at `floor` and `Λ` are C¹. The join at `0` is C⁴: `w = 1 − t⁴ + O(t⁸)`
/// puts `g − g_plateau = O(λ⁵)`, so `g`, `d` and every mixed floor partial reading
/// at most four `λ`-derivatives of `g` agree from both sides (gam#2982). A reduced
/// eigenvalue that is structurally zero — a penalty null direction, landing at
/// `±` roundoff — therefore sits on no knot: the criterion's first four
/// derivatives there are the plateau's, whichever side roundoff puts it.
///
/// WHY BOTH ENDS SATURATE (gam#979; supersedes the gam#814 `ln|λ|` magnitude
/// branch and the unbounded top). An unbounded `g` lets the Φ-augmented inner
/// objective `−ℓ + ½βᵀSβ − Φ` be descended by harvesting `Φ` growth instead
/// of fitting data, and the exact divided-difference `H_Φ` (unlike the old
/// frozen `K²` vec-Gram phantom) lets the joint Newton actually follow that
/// reward. Both directions were measured on the constrained binomial-LS
/// wiggle fixture: the `ln|λ|` bottom rewards driving a reduced eigenvalue
/// negative; the unbounded top rewards driving OBSERVED information up —
/// for probit, observed information grows like `η²` on misclassified
/// saturated observations, so the iterate walked into likelihood saturation
/// (bare `−ℓ + pen` climbing 5.2 → 9.9 over 500 cycles with the augmented
/// Δobj negative every cycle, residual → 3e2, budget exhausted). The Jeffreys
/// term's mandate is BOUNDING under-identified directions; the bounded `g`
/// is the per-eigenvalue, smooth realisation of the same self-limitation the
/// binary conditioning gate states globally: exact `ln λ` inside the
/// under-identified window `[floor, Λ)`, flat outside it. `g` spans the
/// range `(ln floor − 1 − π/(2√2), ln Λ + 1]`. That range is bounded only while the floor
/// is: the relative floor tracks `λ_max`, which a likelihood-domain face drives
/// without limit, and past `floor = Λ` every eigenvalue's `g` is `ln floor ± 1`.
/// The conditioning gate's floor-collapse factor
/// ([`floor_collapse_weight_derivatives`]) ramps the term off as the floor crosses
/// the gate band, which is what keeps `Φ` from out-paying a data-likelihood term
/// there (gam#2765).
#[inline]
pub(crate) fn floored_inverse(lam: f64, floor: f64) -> f64 {
    let cap = jeffreys_cap(floor);
    if lam >= cap {
        cap / (lam * lam)
    } else if lam >= floor {
        1.0 / lam
    } else if lam >= 0.0 {
        1.0 / floor
    } else {
        BottomProfile::new(lam, floor).monomial(0, 0) / floor
    }
}

/// The Jeffreys eigenvalue antiderivative `g(λ; floor)` whose derivative is
/// exactly [`floored_inverse`] — i.e. `d/dλ g = floored_inverse(λ, floor)`.
///
/// The value [`gated_spectral_sum`] and its slope [`gated_spectral_rate`] both
/// read this pair, so they cannot disagree (gam#787, gam#785). The four branches
/// mirror the documentation on [`floored_inverse`] exactly:
///
///   * `λ ≥ Λ`:           `g = ln Λ + 1 − Λ/λ`        (TOP saturation);
///   * `floor ≤ λ < Λ`:   `g = ln λ`                  (exact Jeffreys log-volume);
///   * `0 ≤ λ < floor`:   `g = λ/floor + ln(floor) − 1` (#787 linear continuation);
///   * `λ < 0`:           `g = ln(floor) − 1 + G(λ/floor)` (BOTTOM saturation).
#[inline]
pub(crate) fn jeffreys_antiderivative(lam: f64, floor: f64) -> f64 {
    let cap = jeffreys_cap(floor);
    if lam >= cap {
        cap.ln() + 1.0 - cap / lam
    } else if lam >= floor {
        lam.ln()
    } else if lam >= 0.0 {
        lam / floor + floor.ln() - 1.0
    } else {
        floor.ln() - 1.0 + bottom_profile_antiderivative(lam / floor)
    }
}

/// `∂g/∂floor` with `λ` held fixed — the floor-motion term of the Jeffreys
/// VALUE, the exact antiderivative partner of [`floored_inverse_floor_sensitivity`]
/// (which is `∂g'/∂floor`). Pinned to the SAME four branches as
/// [`jeffreys_antiderivative`] so the floor-response gradient cannot drift from
/// the value the way the inline branches once did (gam#826):
///
///   * `λ ≥ Λ`:           `1/floor − 1/λ` when the cap is floor-bound
///     (`Λ = floor`, extreme-scale regime), else `0` (the gate-bound cap does
///     not move with the floor, so the value does not either);
///   * `floor ≤ λ < Λ`:   `0`            (`g = ln λ` is floor-free here);
///   * `0 ≤ λ < floor`:   `1/floor − λ/floor²` (the #787 linear continuation);
///   * `λ < 0`:           `(1 − t·w)/floor`, `t = λ/floor` (BOTTOM saturation).
///
/// On the bottom saturation every floor partial follows from `∂t/∂floor = −t/floor`:
/// `∂_floor[tᵖ·w⁽ᑫ⁾/floorᵏ] = [−(k + p)·tᵖ·w⁽ᑫ⁾ − t^{p+1}·w^{(q+1)}]/floor^{k+1}`.
#[inline]
pub(crate) fn jeffreys_antiderivative_floor_sensitivity(lam: f64, floor: f64) -> f64 {
    let cap = jeffreys_cap(floor);
    if lam >= cap {
        if cap > CONDITIONING_GATE_ABSOLUTE_CLEAR {
            // Floor-bound cap: g = ln(floor) + 1 − floor/λ ⇒ ∂g/∂floor = 1/floor − 1/λ.
            1.0 / floor - 1.0 / lam
        } else {
            0.0
        }
    } else if lam >= floor {
        0.0
    } else if lam >= 0.0 {
        1.0 / floor - lam / (floor * floor)
    } else {
        (1.0 - BottomProfile::new(lam, floor).monomial(1, 0)) / floor
    }
}

/// `∂²g/∂floor²` with `λ` held fixed, on the same smooth branch as
/// [`jeffreys_antiderivative_floor_sensitivity`].  This is the missing
/// moving-relative-floor channel in second-order Jeffreys value calculus:
/// when `floor = REDUCED_INFO_RELATIVE_FLOOR · λ_max`, differentiating the
/// first-order floor response requires both `g_{λ,floor}` (provided by
/// [`floored_inverse_floor_sensitivity`]) and this `g_{floor,floor}` term.
///
/// The antiderivative is C¹, but not C², at the branch knots `λ = floor` and
/// `λ = jeffreys_cap(floor)`; it is C⁴ at `λ = 0` (see [`floored_inverse`]).
/// Callers requesting a Hessian must remain on one side of each C¹ knot;
/// [`JointJeffreysPlan`] checks those stratum boundaries before emitting
/// second-order trace weights.
#[inline]
pub(crate) fn jeffreys_antiderivative_floor_second_sensitivity(lam: f64, floor: f64) -> f64 {
    let cap = jeffreys_cap(floor);
    if lam >= cap {
        if cap > CONDITIONING_GATE_ABSOLUTE_CLEAR {
            // Floor-bound top saturation:
            // g = ln(floor) + 1 - floor/λ.
            -1.0 / (floor * floor)
        } else {
            // Gate-bound top saturation does not move with the floor.
            0.0
        }
    } else if lam >= floor {
        0.0
    } else if lam >= 0.0 {
        // g = λ/floor + ln(floor) - 1.
        -1.0 / (floor * floor) + 2.0 * lam / (floor * floor * floor)
    } else {
        // g = ln(floor) - 1 + G(t).
        let profile = BottomProfile::new(lam, floor);
        (-1.0 + 2.0 * profile.monomial(1, 0) + profile.monomial(2, 1)) / (floor * floor)
    }
}

/// `d'(λ)` with the floor held fixed: `−2Λ/λ³` on the top saturation,
/// `−1/λ²` in the log window, `0` inside the band (the linear continuation
/// has no curvature in `λ`), `w'(t)/floor²` on the bottom saturation.
#[inline]
pub(crate) fn floored_inverse_prime(lam: f64, floor: f64) -> f64 {
    let cap = jeffreys_cap(floor);
    if lam >= cap {
        -2.0 * cap / (lam * lam * lam)
    } else if lam >= floor {
        -1.0 / (lam * lam)
    } else if lam >= 0.0 {
        0.0
    } else {
        BottomProfile::new(lam, floor).monomial(0, 1) / (floor * floor)
    }
}

/// `∂d/∂floor` with `λ` held fixed: `1/λ²` on the top saturation when the cap
/// is floor-bound (`Λ = floor`, the extreme-scale regime; `0` otherwise — the
/// gate-bound cap does not move with the floor), `0` in the log window,
/// `−1/floor²` inside the band, `−(w + t·w')/floor²` on the bottom
/// saturation. Feeds the floor-motion term of the kernel drift when the floor
/// is in its active relative regime (`floor = REL·λ_max(β)`).
#[inline]
pub(crate) fn floored_inverse_floor_sensitivity(lam: f64, floor: f64) -> f64 {
    let cap = jeffreys_cap(floor);
    if lam >= cap {
        if cap > CONDITIONING_GATE_ABSOLUTE_CLEAR {
            // Floor-bound cap: d = floor/λ².
            1.0 / (lam * lam)
        } else {
            0.0
        }
    } else if lam >= floor {
        0.0
    } else if lam >= 0.0 {
        -1.0 / (floor * floor)
    } else {
        let profile = BottomProfile::new(lam, floor);
        -(profile.monomial(0, 0) + profile.monomial(1, 1)) / (floor * floor)
    }
}

/// `∂²d/∂λ∂floor` on the branch of [`floored_inverse_floor_sensitivity`]: `−2/λ³` on
/// a floor-bound top saturation (`d = floor/λ²`), `0` in the log window and inside
/// the band (`d = 1/floor` there does not vary with `λ`), and
/// `−(2w' + t·w'')/floor³` on the bottom saturation. A third-order channel
/// of the moving relative floor in the Jeffreys motion drift (gam#1082).
#[inline]
pub(crate) fn floored_inverse_lambda_floor_sensitivity(lam: f64, floor: f64) -> f64 {
    let cap = jeffreys_cap(floor);
    if lam >= cap {
        if cap > CONDITIONING_GATE_ABSOLUTE_CLEAR {
            -2.0 / (lam * lam * lam)
        } else {
            0.0
        }
    } else if lam >= 0.0 {
        0.0
    } else {
        let profile = BottomProfile::new(lam, floor);
        -(2.0 * profile.monomial(0, 1) + profile.monomial(1, 2)) / floor.powi(3)
    }
}

/// `∂²d/∂floor²` on the branch of [`floored_inverse_floor_sensitivity`]: `0` on the
/// top saturation and in the log window, `2/floor³` inside the band, and
/// `(2w + 4t·w' + t²·w'')/floor³` on the bottom saturation (gam#1082).
#[inline]
pub(crate) fn floored_inverse_floor_second_sensitivity(lam: f64, floor: f64) -> f64 {
    let cap = jeffreys_cap(floor);
    if lam >= cap || lam >= floor {
        0.0
    } else if lam >= 0.0 {
        2.0 / (floor * floor * floor)
    } else {
        let profile = BottomProfile::new(lam, floor);
        (2.0 * profile.monomial(0, 0) + 4.0 * profile.monomial(1, 1) + profile.monomial(2, 2))
            / floor.powi(3)
    }
}

/// `∂³g/∂floor³` on the branch of [`jeffreys_antiderivative_floor_second_sensitivity`]:
/// `2/floor³` on a floor-bound top saturation (`0` on a gate-bound one), `0` in the
/// log window, `2/floor³ − 6λ/floor⁴` inside the band, and
/// `(2 − 6t·w − 6t²·w' − t³·w'')/floor³` on the bottom saturation (gam#1082).
#[inline]
pub(crate) fn jeffreys_antiderivative_floor_third_sensitivity(lam: f64, floor: f64) -> f64 {
    let cap = jeffreys_cap(floor);
    let floor_cubed = floor * floor * floor;
    if lam >= cap {
        if cap > CONDITIONING_GATE_ABSOLUTE_CLEAR {
            2.0 / floor_cubed
        } else {
            0.0
        }
    } else if lam >= floor {
        0.0
    } else if lam >= 0.0 {
        2.0 / floor_cubed - 6.0 * lam / (floor_cubed * floor)
    } else {
        let profile = BottomProfile::new(lam, floor);
        (2.0 - 6.0 * profile.monomial(1, 0)
            - 6.0 * profile.monomial(2, 1)
            - profile.monomial(3, 2))
            / floor_cubed
    }
}

/// `∂⁴g/∂floor⁴` on the branch of [`jeffreys_antiderivative_floor_third_sensitivity`]:
/// `−6/floor⁴` on a floor-bound top saturation (`0` on a gate-bound one), `0` in the log
/// window, `−6/floor⁴ + 24λ/floor⁵` inside the band, and
/// `(−6 + 24t·w + 36t²·w' + 12t³·w'' + t⁴·w''')/floor⁴` on the bottom saturation (gam#2894).
#[inline]
pub(crate) fn jeffreys_antiderivative_floor_fourth_sensitivity(lam: f64, floor: f64) -> f64 {
    let cap = jeffreys_cap(floor);
    let floor_fourth = floor.powi(4);
    if lam >= cap {
        if cap > CONDITIONING_GATE_ABSOLUTE_CLEAR {
            -6.0 / floor_fourth
        } else {
            0.0
        }
    } else if lam >= floor {
        0.0
    } else if lam >= 0.0 {
        -6.0 / floor_fourth + 24.0 * lam / (floor_fourth * floor)
    } else {
        let profile = BottomProfile::new(lam, floor);
        (-6.0 + 24.0 * profile.monomial(1, 0)
            + 36.0 * profile.monomial(2, 1)
            + 12.0 * profile.monomial(3, 2)
            + profile.monomial(4, 3))
            / floor_fourth
    }
}

/// `∂³d/∂floor³` of the floored inverse (gam#2894): `0` above the floor, `−6/floor⁴` on the
/// floor plateau, and `−(6w + 18t·w' + 9t²·w'' + t³·w''')/floor⁴` on the saturating
/// negative branch.
#[inline]
pub(crate) fn floored_inverse_floor_third_sensitivity(lam: f64, floor: f64) -> f64 {
    let cap = jeffreys_cap(floor);
    if lam >= cap || lam >= floor {
        0.0
    } else if lam >= 0.0 {
        -6.0 / floor.powi(4)
    } else {
        let profile = BottomProfile::new(lam, floor);
        -(6.0 * profile.monomial(0, 0)
            + 18.0 * profile.monomial(1, 1)
            + 9.0 * profile.monomial(2, 2)
            + profile.monomial(3, 3))
            / floor.powi(4)
    }
}

/// `G · ½ Σ_i g(λ_i; floor)`, the gate-scaled Jeffreys log-volume.
fn gated_spectral_sum(evals: &Array1<f64>, floor: f64, gate_weight: f64) -> f64 {
    let sum: f64 = evals
        .iter()
        .map(|&lam| jeffreys_antiderivative(lam, floor))
        .sum();
    gate_weight * 0.5 * sum
}

/// The derivative of [`gated_spectral_sum`] at a fixed gate, along a drift
/// `Ṽ = VᵀḢ_idV` in the eigenbasis and the floor's own rate:
/// `G · ½ [Σ_i g'(λ_i) Ṽ_ii + Σ_i ∂_floor g(λ_i) · floor_rate]`.
fn gated_spectral_rate(
    evals: &Array1<f64>,
    floor: f64,
    gate_weight: f64,
    drift: &Array2<f64>,
    floor_rate: f64,
) -> f64 {
    let mut trace: f64 = evals
        .iter()
        .zip(drift.diag())
        .map(|(&lam, &rate)| floored_inverse(lam, floor) * rate)
        .sum();
    if floor_rate != 0.0 {
        trace += floor_rate
            * evals
                .iter()
                .map(|&lam| jeffreys_antiderivative_floor_sensitivity(lam, floor))
                .sum::<f64>();
    }
    gate_weight * 0.5 * trace
}

/// `−½ G Σ_ij Ψ_ij (Ṽ_a)_ij (Ṽ_b)_ij`, the divided-difference part of `−∇²Φ`,
/// with `Ψ` = [`floored_inverse_divided_differences`] of the same spectrum.
fn divided_difference_curvature(
    psi: &Array2<f64>,
    gate_weight: f64,
    drifts: &[Array2<f64>],
) -> Array2<f64> {
    let mut rows = Array2::<f64>::zeros((drifts.len(), psi.len()));
    let mut weighted = rows.clone();
    for (axis, drift) in drifts.iter().enumerate() {
        for (col, (&entry, &psi_ij)) in drift.iter().zip(psi).enumerate() {
            rows[[axis, col]] = entry;
            weighted[[axis, col]] = psi_ij * entry;
        }
    }
    let mut curvature = gam_linalg::faer_ndarray::fast_abt(&weighted, &rows);
    curvature.mapv_inplace(|v| -0.5 * gate_weight * v);
    curvature
}

/// Daleckii–Krein divided-difference matrix of the floored signed inverse on
/// the reduced spectrum: `Ψ_ij = (d(λ_i) − d(λ_j)) / (λ_i − λ_j)` for
/// well-separated pairs, with the confluent limit `Ψ_ii = d'(λ_i)` on the
/// diagonal and on (near-)tied pairs. This is the exact eigenbasis kernel of
/// the Fréchet derivative of the floored pseudo-inverse `K = V diag(d_i) Vᵀ`:
/// `δK = V (Ψ ∘ (Vᵀ δH_id V)) Vᵀ` — and therefore also the exact curvature
/// kernel of `Φ = ½ Σ g(λ_i)`: dropping only the second-directional-Hessian
/// term `½ tr(K D_ab)` (which carries the vanishing curvature factor of a
/// separating direction, so it is O(1) exactly where the term arms),
///   `∂²Φ[a,b] = ½ Σ_ij Ψ_ij (Ṽ_a)_ij (Ṽ_b)_ij`,  `Ṽ_k = Vᵀ D_k V`.
/// With the saturating negative branch `d` is continuous everywhere, so every
/// divided difference is bounded by `max|d'| = 4·(3/5)^{3/4}/(1.6²·floor²) ≈ 1.07/floor²`,
/// the bottom branch's steepest slope (at `t⁴ = 3/5`; the log window's is `1/floor²`).
pub(crate) fn floored_inverse_divided_differences(evals: &Array1<f64>, floor: f64) -> Array2<f64> {
    let m = evals.len();
    let mut psi = Array2::<f64>::zeros((m, m));
    let eigenvalues = evals
        .as_slice()
        .expect("reduced-information eigenvalues are contiguous");
    let values = psi
        .as_slice_mut()
        .expect("divided-difference matrix is contiguous");
    for i in 0..m {
        let lambda_i = eigenvalues[i];
        for j in 0..m {
            let lambda_j = eigenvalues[j];
            values[i * m + j] = mixed::inverse_difference(&[lambda_i, lambda_j], floor, 0);
        }
    }
    psi
}

/// Conditioning gate. When the reduced information `H_id = Z_J^T H Z_J` is
/// well-conditioned — every direction's curvature is within this relative
/// factor of the dominant `λ_max` — the data identifies the WHOLE span at
/// `O(n)` strength and the self-limiting `O(1)` Jeffreys term is negligible
/// there (its only effect would be the `O(1/n)` Firth bias correction, which is
/// not what this machinery exists to supply). We therefore SKIP the term
/// entirely and return the zero contribution, so a clean/easy fit pays no cost
/// and stays byte-identical to the un-penalized inner Newton. The gate fires
/// only on the OTHER side: an ill-conditioned / near-separating reduced
/// information (`λ_min/λ_max` below this threshold), where the floored log-det
/// curvature below is exactly the `O(1)`-bounding term Firth supplies.
///
/// The threshold sits far from machine precision: at `1e-8` the worst-
/// conditioned direction is still 8 orders of magnitude from the absolute floor
/// (`REDUCED_INFO_RELATIVE_FLOOR = 1e-10`), i.e. comfortably identified rather
/// than separating, so nothing the term would actually bound is gated out.
///
/// NOTE: a relative ratio is SCALE-FREE in `n` — it cannot, on its own, tell a
/// near-separating direction (absolute curvature `O(1)`) from a well-identified
/// one (absolute curvature `O(n)`). At small `n` an absolutely-near-separating
/// direction can still clear this relative gate (if `λ_max` is also small), so it
/// is paired with the ABSOLUTE gate below; the term fires when EITHER gate
/// reports under-identification (see [`conditioning_gate_weight`]).
pub(crate) const CONDITIONING_GATE_RELATIVE: f64 = 1e-8;

/// Absolute-curvature conditioning gate (the `n`-aware half of the gate).
///
/// Separation is an ABSOLUTE statement about curvature, not a relative one: a
/// direction is near-separating when the data place `O(1)` Fisher information on
/// it — a handful of near-boundary observations — REGARDLESS of the sample size
/// `n`. A well-identified direction instead accumulates `O(n)` information (each
/// of `n` observations contributes `O(1)` curvature). The reduced information
/// `H_id = Z_Jᵀ H Z_J` here IS that observed/expected Fisher information (an
/// un-normalised sum over observations, NOT a per-observation average), so its
/// smallest eigenvalue `λ_min` is `O(n)` on an identified direction and `O(1)`
/// on a separating one — the two regimes are separated by an absolute `O(1)`
/// scale that does not move with `n`.
///
/// We therefore ALSO fire the Jeffreys term whenever `λ_min` falls below this
/// absolute scale, independent of the relative ratio. This catches the
/// small-`n` admixture-cline / near-separation regime the relative gate misses,
/// where `λ_max` is itself modest so a near-zero `λ_min` can still satisfy
/// `λ_min/λ_max ≥ 1e-8`.
///
/// THRESHOLD CHOICE. One observation contributes at most `O(1)` curvature to a
/// unit-scale direction (e.g. a binomial Fisher weight `p(1−p) ≤ 1/4`, a
/// Gaussian unit weight `1`), so a direction carrying less than a single
/// observation's worth of information is, by construction, not identified by the
/// data and is the regime Firth exists to stabilise. We set the gate at `1.0`:
/// `λ_min < 1` ⇒ the direction holds under one observation-equivalent of
/// curvature ⇒ treat as near-separating and fire the term. This is conservative
/// (it never fires on a genuinely well-conditioned large-`n` fit, whose
/// `λ_min = O(n) ≫ 1`, so the byte-identical clean-fit guarantee is preserved)
/// while catching absolute near-separation at any `n`. The design is assumed to
/// be on a standardized/O(1)-column scale, which the upstream reduction already
/// enforces; the floor below (`REDUCED_INFO_ABSOLUTE_FLOOR = 1e-12`) keeps the
/// log-det finite once the term fires.
pub(crate) const CONDITIONING_GATE_ABSOLUTE: f64 = 1.0;

/// Upper knot of the SMOOTH absolute conditioning ramp. Below
/// `CONDITIONING_GATE_ABSOLUTE` (one observation-equivalent of curvature) the
/// direction is near-separating and the Jeffreys weight is `1` (full term);
/// above this value it is comfortably identified and the weight is `0` (skip).
/// Between the two knots the weight is a C¹ cubic-smoothstep blend, so the outer
/// LAML objective `Φ(ρ)` is CONTINUOUS as `β̂(ρ)` carries the spectrum across the
/// boundary. A BINARY gate makes `Φ(ρ)` jump there, which the gradient-based
/// outer smoother (BFGS) cannot optimize across — the root cause of the #787
/// "outer smoothing did not converge" regression. `16` ≈ a handful of
/// observation-equivalents: comfortably past "identified by the data".
pub(crate) const CONDITIONING_GATE_ABSOLUTE_CLEAR: f64 = 16.0;

/// Upper knot of the SMOOTH relative conditioning ramp (ramped in `log10` space
/// since conditioning ratios span orders of magnitude). At
/// `λ_min/λ_max ≥ CONDITIONING_GATE_RELATIVE_CLEAR` the relative sub-weight is
/// `0`; at `≤ CONDITIONING_GATE_RELATIVE` it is `1`; smooth in between.
pub(crate) const CONDITIONING_GATE_RELATIVE_CLEAR: f64 = 1e-6;

/// Shared conditioning-gate predicate for the Jeffreys term, evaluated from the
/// reduced-information spectrum (`λ_min`, `λ_max`). Returns `true` when the term
/// should be SKIPPED (zero contribution) because the reduced information is
/// well-conditioned — both relatively (`λ_min/λ_max ≥ CONDITIONING_GATE_RELATIVE`)
/// AND absolutely (`λ_min ≥ CONDITIONING_GATE_ABSOLUTE`). If EITHER test reports
/// under-identification the gate does NOT skip and the floored log-det term
/// fires. Centralised so every call site (objective value, gradient/curvature,
/// and the `H_Φ` directional derivative) uses byte-identical gating — any
/// divergence would reintroduce the value/derivative mismatch the term removes.
///
/// Returns a SMOOTH (C¹) weight in `[0, 1]`: `1` when the reduced information is
/// under-identified (the term is fully active and supplies the `O(1)`-bounding
/// curvature), `0` when comfortably well-conditioned (the term is skipped,
/// preserving the clean-fit guarantee), and a cubic-smoothstep blend across each
/// transition band so `Φ(ρ)`, `∇Φ` and `H_Φ` are continuous in the smoothing
/// parameters. The term fires when EITHER criterion reports under-identification,
/// so the weight is the MAX of the absolute and relative sub-weights.
#[inline]
fn spectral_gate_weight(lambda_min: f64, lambda_max: f64) -> f64 {
    if lambda_max <= 0.0 {
        // Degenerate / non-positive spectrum: not well-conditioned, fully active.
        return 1.0;
    }
    if !lambda_min.is_finite() {
        return 1.0;
    }
    let ((w_abs, ..), (w_rel, ..)) = conditioning_sub_weight_derivatives(lambda_min, lambda_max);
    w_abs.max(w_rel)
}

/// The absolute and relative sub-weights `(w_abs, w_rel)` of the spectral gate, each
/// with its first three derivatives in its own argument (`λ_min` for `w_abs`,
/// `r = log₁₀(λ_min/λ_max)` for `w_rel`), from the one ramp
/// [`conditioning_ramp_down_derivatives`]. The gate value, its partials and the
/// max-branch stratum check all read the sub-weights here, so they select the same
/// active branch from the same numbers.
#[inline]
fn conditioning_sub_weight_derivatives(
    lambda_min: f64,
    lambda_max: f64,
) -> ((f64, f64, f64, f64), (f64, f64, f64, f64)) {
    let absolute = conditioning_ramp_down_derivatives(
        lambda_min,
        CONDITIONING_GATE_ABSOLUTE,
        CONDITIONING_GATE_ABSOLUTE_CLEAR,
    );
    let relative = conditioning_ramp_down_derivatives(
        conditioning_log10_ratio(lambda_min, lambda_max),
        CONDITIONING_GATE_RELATIVE.log10(),
        CONDITIONING_GATE_RELATIVE_CLEAR.log10(),
    );
    (absolute, relative)
}

/// Partial derivatives `(∂G/∂λ_min, ∂G/∂λ_max)` of the conditioning gate weight
/// `G = max(w_abs, w_rel)` (see [`conditioning_gate_weight`]).
///
/// The gate scales the Jeffreys curvature the LAML value folds into
/// `½ log|H + S_λ + G·H_Φ_raw|`; because `λ_min, λ_max` move with β through the
/// inner mode response, the gate's own mode-response variation is part of the
/// EXACT outer hypergradient. Dropping it (treating `G` as locally constant in the
/// drift) desyncs the analytic outer gradient from its own value precisely when
/// the gate sits in its smooth transition band — the residual tension-axis
/// mismatch in gam#854, even when no eigenvalue is floored. Returns `(0, 0)` on the
/// saturated / degenerate branches where `G` is locally constant (so the outer
/// drift is byte-unchanged on every fully-active or well-conditioned fit).
fn spectral_gate_weight_grad(lambda_min: f64, lambda_max: f64) -> (f64, f64) {
    if lambda_max <= 0.0 || !lambda_min.is_finite() {
        // Matches `spectral_gate_weight`'s constant-`1.0` early returns.
        return (0.0, 0.0);
    }
    let ((w_abs, dw_abs_dlmin, ..), (w_rel, dw_rel_dlogratio, ..)) =
        conditioning_sub_weight_derivatives(lambda_min, lambda_max);
    // `G = w_abs.max(w_rel)`: only the active branch varies the max. A tie is a
    // measure-zero kink the smooth band stays away from; resolve it to `w_abs`
    // (consistent, and the dominant branch in the small-`n` absolute regime).
    if w_abs >= w_rel {
        (dw_abs_dlmin, 0.0)
    } else {
        // `∂ log₁₀(λ_min/λ_max)/∂λ_min = 1/(λ_min ln10)`,
        // `∂ log₁₀(λ_min/λ_max)/∂λ_max = −1/(λ_max ln10)`.
        let ln10 = std::f64::consts::LN_10;
        (
            dw_rel_dlogratio / (lambda_min * ln10),
            -dw_rel_dlogratio / (lambda_max * ln10),
        )
    }
}

/// Second partials `(∂²G/∂λ_min², ∂²G/∂λ_min∂λ_max, ∂²G/∂λ_max²)` of the
/// conditioning gate weight `G = max(w_abs, w_rel)` (see [`conditioning_gate_weight`]).
///
/// Companion to [`conditioning_gate_weight_grad`]: just as the first-order gate
/// motion `G'` is part of the EXACT outer hypergradient when a ψ hyperparameter
/// reshapes the design (gam#1607), the gate *curvature* `G''` is part of the EXACT
/// outer ψψ Hessian of the value `Φ = G·U`. The cubic smoothstep is C¹ but its
/// second derivative is non-zero on the open transition band, so dropping `G''`
/// desyncs the analytic outer Hessian from its own (already gate-aware) gradient
/// exactly inside that band. Returns `(0, 0, 0)` on the saturated / degenerate
/// branches where `G` is locally affine (so the outer drift stays byte-unchanged on
/// every fully-active or well-conditioned fit, matching the `_grad` early returns).
fn spectral_gate_weight_hess(lambda_min: f64, lambda_max: f64) -> (f64, f64, f64) {
    if lambda_max <= 0.0 || !lambda_min.is_finite() {
        return (0.0, 0.0, 0.0);
    }
    // The ramp's second derivative jumps at the knots and reads `0` at and outside them.
    let ((w_abs, _, d2w_abs, _), (w_rel, dw_rel_dr, d2w_rel_dr2, _)) =
        conditioning_sub_weight_derivatives(lambda_min, lambda_max);
    // Same active-branch selection as `conditioning_gate_weight_grad` (resolve the
    // measure-zero tie to `w_abs`), so gradient and Hessian agree on which sub-weight
    // is differentiated.
    if w_abs >= w_rel {
        // Absolute branch depends on `λ_min` only.
        (d2w_abs, 0.0, 0.0)
    } else {
        // Relative branch through `r = log₁₀(λ_min/λ_max)`. With
        // `r_min = ∂r/∂λ_min = 1/(λ_min ln10)`, `r_max = ∂r/∂λ_max = −1/(λ_max ln10)`,
        // `∂²r/∂λ_min² = −1/(λ_min² ln10)`, `∂²r/∂λ_max² = 1/(λ_max² ln10)`,
        // `∂²r/∂λ_min∂λ_max = 0`, the chain rule
        // `G_ab = w'' · r_a r_b + w' · r_ab` gives:
        let ln10 = std::f64::consts::LN_10;
        let r_min = 1.0 / (lambda_min * ln10);
        let r_max = -1.0 / (lambda_max * ln10);
        let g_mm =
            d2w_rel_dr2 * r_min * r_min + dw_rel_dr * (-1.0 / (lambda_min * lambda_min * ln10));
        let g_mm_max = d2w_rel_dr2 * r_min * r_max; // ∂²r/∂λ_min∂λ_max = 0
        let g_max_max =
            d2w_rel_dr2 * r_max * r_max + dw_rel_dr * (1.0 / (lambda_max * lambda_max * ln10));
        (g_mm, g_mm_max, g_max_max)
    }
}

/// Third partials `(G₁₁₁, G₁₁₂, G₁₂₂, G₂₂₂)` of the conditioning gate weight in
/// `(λ_min, λ_max)`: the companion of [`conditioning_gate_weight_hess`] that the
/// β-drift of the gate motion inside the Jeffreys mode-response curvature needs
/// (gam#1082). Same active-branch selection; zero on the saturated and degenerate
/// branches, where `G` is locally constant.
fn spectral_gate_weight_third(
    lambda_min: f64,
    lambda_max: f64,
) -> (f64, f64, f64, f64) {
    if lambda_max <= 0.0 || !lambda_min.is_finite() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let ((w_abs, _, _, d3w_abs), (w_rel, d1w, d2w, d3w)) =
        conditioning_sub_weight_derivatives(lambda_min, lambda_max);
    if w_abs >= w_rel {
        (d3w_abs, 0.0, 0.0, 0.0)
    } else {
        // `r = log₁₀(λ_min/λ_max)` has no mixed partials, so
        // `G_ijk = w'''·r_i r_j r_k + w''·(r_ij r_k + r_ik r_j + r_jk r_i) + w'·r_ijk`.
        let ln10 = std::f64::consts::LN_10;
        let r_min = 1.0 / (lambda_min * ln10);
        let r_max = -1.0 / (lambda_max * ln10);
        let r_min_min = -1.0 / (lambda_min * lambda_min * ln10);
        let r_max_max = 1.0 / (lambda_max * lambda_max * ln10);
        let r_min_min_min = 2.0 / (lambda_min * lambda_min * lambda_min * ln10);
        let r_max_max_max = -2.0 / (lambda_max * lambda_max * lambda_max * ln10);
        (
            d3w * r_min * r_min * r_min + 3.0 * d2w * r_min * r_min_min + d1w * r_min_min_min,
            d3w * r_min * r_min * r_max + d2w * r_min_min * r_max,
            d3w * r_min * r_max * r_max + d2w * r_min * r_max_max,
            d3w * r_max * r_max * r_max + 3.0 * d2w * r_max * r_max_max + d1w * r_max_max_max,
        )
    }
}

/// Fourth partials `(G₁₁₁₁, G₁₁₁₂, G₁₁₂₂, G₁₂₂₂, G₂₂₂₂)` of the conditioning gate
/// weight in `(λ_min, λ_max)`: the companion of [`conditioning_gate_weight_third`]
/// that the second β-drift of the gate motion needs (gam#2894). Same active-branch
/// selection. The cubic ramp has no fourth derivative, so the absolute branch and
/// the saturated and degenerate branches are zero; the relative branch composes the
/// ramp with `r = log₁₀(λ_min/λ_max)`.
fn spectral_gate_weight_fourth(
    lambda_min: f64,
    lambda_max: f64,
) -> (f64, f64, f64, f64, f64) {
    if lambda_max <= 0.0 || !lambda_min.is_finite() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let ((w_abs, ..), (w_rel, d1w, d2w, d3w)) =
        conditioning_sub_weight_derivatives(lambda_min, lambda_max);
    if w_abs >= w_rel {
        (0.0, 0.0, 0.0, 0.0, 0.0)
    } else {
        // Faà di Bruno over the set partitions of four indices. `r` has no mixed
        // partials and the ramp has `w'''' = 0`, so only the `{2,1,1}`, `{2,2}`,
        // `{3,1}` and `{4}` blocks whose indices agree survive.
        let ln10 = std::f64::consts::LN_10;
        let r_min = 1.0 / (lambda_min * ln10);
        let r_max = -1.0 / (lambda_max * ln10);
        let r_min_min = -1.0 / (lambda_min * lambda_min * ln10);
        let r_max_max = 1.0 / (lambda_max * lambda_max * ln10);
        let r_min_min_min = 2.0 / (lambda_min * lambda_min * lambda_min * ln10);
        let r_max_max_max = -2.0 / (lambda_max * lambda_max * lambda_max * ln10);
        let r_min_min_min_min = -6.0 / (lambda_min.powi(4) * ln10);
        let r_max_max_max_max = 6.0 / (lambda_max.powi(4) * ln10);
        (
            6.0 * d3w * r_min_min * r_min * r_min
                + d2w * (3.0 * r_min_min * r_min_min + 4.0 * r_min_min_min * r_min)
                + d1w * r_min_min_min_min,
            3.0 * d3w * r_min_min * r_min * r_max + d2w * r_min_min_min * r_max,
            d3w * (r_min_min * r_max * r_max + r_max_max * r_min * r_min)
                + d2w * r_min_min * r_max_max,
            3.0 * d3w * r_max_max * r_max * r_min + d2w * r_max_max_max * r_min,
            6.0 * d3w * r_max_max * r_max * r_max
                + d2w * (3.0 * r_max_max * r_max_max + 4.0 * r_max_max_max * r_max)
                + d1w * r_max_max_max_max,
        )
    }
}

/// `ramp_down`'s value and first three derivatives on the open band:
/// `d/dx = −6t(1−t)/span`, `d²/dx² = −6(1−2t)/span²`, `d³/dx³ = 12/span³`. Every
/// higher derivative of the cubic is zero.
#[inline]
fn conditioning_ramp_down_derivatives(x: f64, under: f64, clear: f64) -> (f64, f64, f64, f64) {
    if x <= under || x >= clear {
        let value = if x <= under { 1.0 } else { 0.0 };
        return (value, 0.0, 0.0, 0.0);
    }
    let span = clear - under;
    let t = (x - under) / span;
    let value = 1.0 - t * t * (3.0 - 2.0 * t);
    let d1 = -6.0 * t * (1.0 - t) / span;
    let d2 = -6.0 * (1.0 - 2.0 * t) / (span * span);
    let d3 = 12.0 / (span * span * span);
    (value, d1, d2, d3)
}

/// `log10(lambda_min / lambda_max)` for the relative conditioning ramps, or `-inf`
/// when the ratio is not positive (a non-positive or underflowed `lambda_min`), which
/// every ramp reads as the fully active gate below its lower knot (#2469).
#[inline]
fn conditioning_log10_ratio(lambda_min: f64, lambda_max: f64) -> f64 {
    let ratio = lambda_min / lambda_max;
    if ratio > 0.0 {
        ratio.log10()
    } else {
        f64::NEG_INFINITY
    }
}

/// The floor-collapse factor `F` of the conditioning gate and its first three
/// derivatives in `λ_max`: `F = ramp_down(REDUCED_INFO_RELATIVE_FLOOR·λ_max,
/// CONDITIONING_GATE_ABSOLUTE, CONDITIONING_GATE_ABSOLUTE_CLEAR)`.
///
/// The Jeffreys value takes `ln λ` only on the window `[floor, Λ)` with
/// `Λ = CONDITIONING_GATE_ABSOLUTE_CLEAR`, and the relative floor tracks `λ_max`.
/// Once that floor reaches `Λ` the window is empty: every reduced eigenvalue is
/// either below the resolution floor or identified, so the term bounds nothing,
/// and what is left of its value is `½·m·ln floor`, a reward for growing `λ_max`.
/// A likelihood with a domain face drives `λ_max` without limit (an event row's
/// `−ln η′₁` curvature on the survival marginal-slope follow-up face), and that
/// reward outgrows the one barrier term, so `−ℓ + ½βᵀSβ − Φ` has no lower bound
/// there (gam#2765). `F` ramps the term off over the same one-to-sixteen
/// observation-equivalent band the absolute gate reads `λ_min` on, as the floor
/// crosses it, so `Φ` is bounded everywhere and exactly zero past the band.
/// Below the band `F = 1` and every derivative is zero, so a fit whose
/// `λ_max ≤ 1/REDUCED_INFO_RELATIVE_FLOOR` is byte-unchanged.
#[inline]
fn floor_collapse_weight_derivatives(lambda_max: f64) -> (f64, f64, f64, f64) {
    if !(lambda_max > 0.0) {
        return (1.0, 0.0, 0.0, 0.0);
    }
    let (value, d1, d2, d3) = conditioning_ramp_down_derivatives(
        REDUCED_INFO_RELATIVE_FLOOR * lambda_max,
        CONDITIONING_GATE_ABSOLUTE,
        CONDITIONING_GATE_ABSOLUTE_CLEAR,
    );
    let rate = REDUCED_INFO_RELATIVE_FLOOR;
    (value, d1 * rate, d2 * rate * rate, d3 * rate * rate * rate)
}

/// The conditioning gate weight `G = max(w_abs, w_rel)·F`: the spectral gate
/// [`spectral_gate_weight`] times the floor-collapse factor of
/// [`floor_collapse_weight_derivatives`]. Every consumer of the gate and of its
/// partials reads it through these five functions, so the value and all of its
/// derivatives carry the same factor.
#[inline]
pub(crate) fn conditioning_gate_weight(lambda_min: f64, lambda_max: f64) -> f64 {
    spectral_gate_weight(lambda_min, lambda_max) * floor_collapse_weight_derivatives(lambda_max).0
}

/// `(∂G/∂λ_min, ∂G/∂λ_max)` of [`conditioning_gate_weight`], by the product rule over
/// [`spectral_gate_weight_grad`] and the floor-collapse factor, which reads `λ_max`
/// only.
pub(crate) fn conditioning_gate_weight_grad(lambda_min: f64, lambda_max: f64) -> (f64, f64) {
    let (f, f1, _, _) = floor_collapse_weight_derivatives(lambda_max);
    let w = spectral_gate_weight(lambda_min, lambda_max);
    let (w_min, w_max) = spectral_gate_weight_grad(lambda_min, lambda_max);
    (w_min * f, w_max * f + w * f1)
}

/// `(G₁₁, G₁₂, G₂₂)` of [`conditioning_gate_weight`] in `(λ_min, λ_max)`, by the
/// product rule over [`spectral_gate_weight_hess`] and the floor-collapse factor.
pub(crate) fn conditioning_gate_weight_hess(lambda_min: f64, lambda_max: f64) -> (f64, f64, f64) {
    let (f, f1, f2, _) = floor_collapse_weight_derivatives(lambda_max);
    let w = spectral_gate_weight(lambda_min, lambda_max);
    let (w_min, w_max) = spectral_gate_weight_grad(lambda_min, lambda_max);
    let (w_mm, w_mx, w_xx) = spectral_gate_weight_hess(lambda_min, lambda_max);
    (
        w_mm * f,
        w_mx * f + w_min * f1,
        w_xx * f + 2.0 * w_max * f1 + w * f2,
    )
}

/// `(G₁₁₁, G₁₁₂, G₁₂₂, G₂₂₂)` of [`conditioning_gate_weight`], by the product rule
/// over [`spectral_gate_weight_third`] and the floor-collapse factor.
pub(crate) fn conditioning_gate_weight_third(
    lambda_min: f64,
    lambda_max: f64,
) -> (f64, f64, f64, f64) {
    let (f, f1, f2, f3) = floor_collapse_weight_derivatives(lambda_max);
    let w = spectral_gate_weight(lambda_min, lambda_max);
    let (w_min, w_max) = spectral_gate_weight_grad(lambda_min, lambda_max);
    let (w_mm, w_mx, w_xx) = spectral_gate_weight_hess(lambda_min, lambda_max);
    let (w_mmm, w_mmx, w_mxx, w_xxx) = spectral_gate_weight_third(lambda_min, lambda_max);
    (
        w_mmm * f,
        w_mmx * f + w_mm * f1,
        w_mxx * f + 2.0 * w_mx * f1 + w_min * f2,
        w_xxx * f + 3.0 * w_xx * f1 + 3.0 * w_max * f2 + w * f3,
    )
}

/// `(G₁₁₁₁, G₁₁₁₂, G₁₁₂₂, G₁₂₂₂, G₂₂₂₂)` of [`conditioning_gate_weight`], by the
/// product rule over [`spectral_gate_weight_fourth`] and the floor-collapse factor.
/// The cubic ramp has no fourth derivative, so no `W·F''''` term appears.
pub(crate) fn conditioning_gate_weight_fourth(
    lambda_min: f64,
    lambda_max: f64,
) -> (f64, f64, f64, f64, f64) {
    let (f, f1, f2, f3) = floor_collapse_weight_derivatives(lambda_max);
    let (w_min, w_max) = spectral_gate_weight_grad(lambda_min, lambda_max);
    let (w_mm, w_mx, w_xx) = spectral_gate_weight_hess(lambda_min, lambda_max);
    let (w_mmm, w_mmx, w_mxx, w_xxx) = spectral_gate_weight_third(lambda_min, lambda_max);
    let (w_mmmm, w_mmmx, w_mmxx, w_mxxx, w_xxxx) =
        spectral_gate_weight_fourth(lambda_min, lambda_max);
    (
        w_mmmm * f,
        w_mmmx * f + w_mmm * f1,
        w_mmxx * f + 2.0 * w_mmx * f1 + w_mm * f2,
        w_mxxx * f + 3.0 * w_mxx * f1 + 3.0 * w_mx * f2 + w_min * f3,
        w_xxxx * f + 4.0 * w_xxx * f1 + 6.0 * w_xx * f2 + 4.0 * w_max * f3,
    )
}

/// Safety factor by which the CONSERVATIVE spectral bounds must clear each
/// conditioning gate before the cheap pre-check is allowed to declare the term
/// skippable. The Lanczos bounds below are already one-sided-conservative
/// (`λ_min` is bounded from BELOW, `λ_max` from ABOVE — see
/// [`cheap_conditioning_bounds`]), so a clearance factor of `1` would already be
/// correct; we demand an extra `8×` margin purely as defense-in-depth against
/// round-off in the bound arithmetic and against a `k`-step subspace that has not
/// yet resolved the extreme Ritz pair. The cost of being wrong is asymmetric:
/// a false SKIP omits the curvature that prevents non-convergence (unacceptable),
/// whereas a false FALL-THROUGH merely pays the exact dense path we would have
/// paid anyway. The margin is therefore set firmly on the safe side.
pub(crate) const CHEAP_PRECHECK_SAFETY_MARGIN: f64 = 8.0;

/// Number of Lanczos steps for the cheap conditioning pre-check. A handful of
/// steps with full reorthogonalization resolves the extreme Ritz pair to far
/// better than the `8×` safety margin on the realistic spectra here (a
/// well-conditioned joint information whose `λ_min` we only need to certify is
/// `≳ 8` and whose ratio we only need to certify is `≳ 8e-8`), while keeping the
/// pre-check at `O(p·k)` matvecs — negligible against the `O(p³)`/dense-`H_id`
/// path it guards. [`jeffreys_term_skippable`] runs the bounds only when `p`
/// exceeds this count: at or below it the Krylov space is the whole space, and
/// the bounds would cost what the exact spectrum does.
pub(crate) const CHEAP_PRECHECK_LANCZOS_STEPS: usize = 12;

/// Relative residual below which an extreme Ritz pair counts as "converged" and
/// its residual-augmented eigenvalue bound may be trusted. Measured against the
/// spectral scale `θ_max` (floored at 1): once `‖H y − θ y‖ ≤ 1e-3·scale`, the
/// extreme eigenvalue is resolved to three digits, far tighter than the `8×`
/// safety margin the skip decision then applies. An unresolved residual returns
/// `None` so the caller falls through to the exact dense path.
pub(crate) const CHEAP_PRECHECK_RITZ_REL_TOL: f64 = 1e-3;

/// Conservative extreme-eigenvalue bounds `(λ_min_lower, λ_max_upper)` for the
/// reduced information `H_id = Z_Jᵀ H Z_J` on the FULL span (`Z_J = I`, so
/// `H_id = H`), computed MATRIX-FREE from a Hessian-vector product `hv` and the
/// dimension `p`, WITHOUT ever forming the dense `H_id` or its eigendecomposition.
///
/// METHOD. `k`-step Lanczos with FULL reorthogonalization builds a symmetric
/// tridiagonal `T_k` from a dense aperiodic start vector. With full reorth the
/// factorization `H Q_k = Q_k T_k + β_k q_{k+1} e_kᵀ` holds exactly, so each Ritz
/// pair `(θ_i, y_i)` has the SHARP residual `‖H(Q_k y_i) − θ_i (Q_k y_i)‖ =
/// β_k·|e_kᵀ y_i| =: res_i` (Saad, *Numerical Methods for Large Eigenvalue
/// Problems*, §6; Parlett, *The Symmetric Eigenvalue Problem*). The residual
/// eigenvalue bound then guarantees a true eigenvalue of `H` within `res_i` of
/// `θ_i`.
///
/// CONSERVATIVE one-sided bounds. The EXTREME Ritz pairs converge FIRST under
/// Lanczos (Kaniel–Paige); the TRUST GATE below requires the extreme residuals to
/// be small relative to the spectral scale `θ_max` before trusting the estimate,
/// which (with full reorth, so spurious/ghost eigenvalues cannot arise) means the
/// Krylov space has resolved BOTH ends of the spectrum — hence `θ_min`/`θ_max`
/// ARE `λ_min`/`λ_max` to within `res_min`/`res_max`. We therefore return:
///   * `λ_min(H) ≥ θ_min − res_min`  (LOWER bound on the smallest eigenvalue),
///   * `λ_max(H) ≤ θ_max + res_max`  (UPPER bound on the largest eigenvalue).
/// These bias the conditioning estimate toward "looks WORSE-conditioned than it
/// is" — the direction that makes a SKIP decision safe: if even these pessimistic
/// bounds clear the gate (with the caller's extra `8×` margin), the true spectrum
/// clears it by more.
///
/// Returns `None` — forcing the caller to fall through to the EXACT dense path —
/// whenever the estimate cannot be trusted: a non-finite/degenerate Krylov space
/// (zero-start collapse) OR an UNCONVERGED extreme Ritz pair (`res_min`/`res_max`
/// not small). The latter is the critical safety valve: if the cheap iteration
/// has not resolved the bottom of the spectrum it NEVER authorises a skip, so a
/// hidden small eigenvalue cannot be missed — the term is then formed exactly.
pub(crate) fn cheap_conditioning_bounds<HvFn>(
    mut hv: HvFn,
    p: usize,
) -> Result<Option<(f64, f64)>, String>
where
    HvFn: FnMut(&Array1<f64>) -> Result<Array1<f64>, String>,
{
    if p == 0 {
        return Ok(None);
    }
    let steps = CHEAP_PRECHECK_LANCZOS_STEPS.min(p);
    // Deterministic dense start vector with a NON-UNIFORM, aperiodic pattern. A
    // plain all-ones vector is orthogonal to any eigenvector whose entries sum to
    // zero — a symmetry an exactly-balanced Fisher information could exhibit,
    // which would hide that eigenvalue from the Krylov space. Seeding each entry
    // from an irrational-rotation sequence (`frac(i·φ) − ½`, φ the golden ratio)
    // gives a deterministic, reproducible (no RNG in the hot path) start that has
    // a non-zero component along every eigenvector for any realistic operator, so
    // the extreme Ritz pairs are resolved and the trust gate below is meaningful.
    let mut q0 = vec![0.0_f64; p];
    let golden = 0.618_033_988_749_894_8_f64; // frac(golden ratio)
    for (i, qi) in q0.iter_mut().enumerate() {
        let frac = ((i as f64 + 1.0) * golden).fract();
        *qi = frac - 0.5;
    }
    let q_norm = norm2_slice(&q0);
    if !(q_norm.is_finite() && q_norm > 0.0) {
        return Ok(None);
    }
    // Single shared matrix-free Lanczos primitive with FULL reorthogonalization,
    // so `H Q_k = Q_k T_k + β_k q_{k+1} e_kᵀ` holds exactly and the per-Ritz-pair
    // residual `β_k·|e_kᵀ y_i|` (read from `residual_norm` and the last row of the
    // Ritz vectors below) is a SHARP eigenvalue bound. A matvec/HVP failure or a
    // non-finite iterate surfaces as `None` (caller falls through to the exact
    // dense path), preserving the conservative "never authorise a skip on an
    // unconverged check" contract.
    let mut hv_failed: Option<String> = None;
    let eigen = match symmetric_lanczos_eigenpairs(
        p,
        &q0,
        SymmetricLanczosOptions {
            max_steps: steps,
            // Lucky-breakdown floor: stop (β_k reported as 0 ⇒ EXACT Ritz
            // spectrum, tight bounds) once the next Lanczos vector is at the
            // machine-precision noise floor of a unit-norm start, before any
            // divide-by-≈0 can pollute the basis. Conservative: a non-breakdown
            // small residual still propagates as a faithful (small) bound below.
            residual_tol: f64::EPSILON,
            local_reorthogonalize: false,
            full_reorthogonalize: true,
        },
        |q, out| {
            let qv = Array1::from_vec(q.to_vec());
            let w = match hv(&qv) {
                Ok(w) => w,
                Err(e) => {
                    hv_failed = Some(e);
                    return Err("cheap_conditioning_bounds: HVP failed".to_string());
                }
            };
            if w.len() != p || w.iter().any(|x| !x.is_finite()) {
                return Err(
                    "cheap_conditioning_bounds: HVP produced non-finite/ill-sized output"
                        .to_string(),
                );
            }
            out.copy_from_slice(w.as_slice().ok_or_else(|| {
                "cheap_conditioning_bounds: HVP output not contiguous".to_string()
            })?);
            Ok(())
        },
    ) {
        Ok(eigen) => eigen,
        Err(_) => {
            // Propagate a genuine HVP error to the caller; treat a Lanczos
            // numerical degeneracy (zero-start collapse, non-finite iterate) as
            // an untrusted estimate and fall through to the exact path.
            if let Some(e) = hv_failed {
                return Err(e);
            }
            return Ok(None);
        }
    };
    let ritz = eigen.eigenvalues;
    let ritz_vecs = eigen.eigenvectors;
    let last_residual_norm = eigen.residual_norm;
    let k = ritz.len();
    if k == 0 {
        return Ok(None);
    }
    // Index of the smallest / largest Ritz value and the eigenvector last
    // components, which give the SHARP per-pair residual `β_k·|e_kᵀ y_i|` ≤ β_k.
    let mut idx_min = 0usize;
    let mut idx_max = 0usize;
    for i in 1..k {
        if ritz[i] < ritz[idx_min] {
            idx_min = i;
        }
        if ritz[i] > ritz[idx_max] {
            idx_max = i;
        }
    }
    let theta_min = ritz[idx_min];
    let theta_max = ritz[idx_max];
    if !theta_min.is_finite() || !theta_max.is_finite() {
        return Ok(None);
    }
    // Sharp Ritz residuals: `‖H y_i − θ_i y_i‖ = β_k·|e_kᵀ y_i|` (β_k =
    // last_residual_norm, the norm of the unnormalised next Lanczos vector). The
    // last row of `ritz_vecs` holds `e_kᵀ y_i` for every Ritz pair.
    let last_row = k - 1;
    let res_min = last_residual_norm * ritz_vecs[[last_row, idx_min]].abs();
    let res_max = last_residual_norm * ritz_vecs[[last_row, idx_max]].abs();
    // TRUST GATE (Krylov near-invariance). With FULL reorthogonalization the
    // Lanczos factorization satisfies `H Q_k = Q_k T_k + β_k q_{k+1} e_kᵀ` exactly,
    // and the EXTREME Ritz pairs converge FIRST (Kaniel–Paige). When the extreme
    // residuals are small relative to the spectral scale θ_max, the Krylov space
    // has resolved the spectrum's ENDS, so `θ_min`/`θ_max` are faithful estimates
    // of `λ_min`/`λ_max` and the residual-augmented one-sided bounds below are
    // sound. When a residual is NOT small (the bottom of the spectrum is
    // unresolved — e.g. a start vector poorly aligned with the extreme
    // eigenspace), we return `None` so the caller CONSERVATIVELY falls through to
    // the exact dense path rather than trusting an unconverged estimate. This is
    // the safety valve: an unconverged cheap check never authorises a skip.
    let scale = theta_max.abs().max(1.0);
    let converged_tol = CHEAP_PRECHECK_RITZ_REL_TOL * scale;
    if res_min > converged_tol || res_max > converged_tol {
        return Ok(None);
    }
    // Conservative one-sided bounds. Subtract/ add the SHARP residual: there is a
    // true eigenvalue of `H` within `res_min` of `θ_min` and within `res_max` of
    // `θ_max` (residual eigenvalue bound), and with the extreme pairs converged
    // these ARE the extreme eigenvalues, so:
    //   λ_min(H) ≥ θ_min − res_min,   λ_max(H) ≤ θ_max + res_max.
    let lambda_min_lb = theta_min - res_min;
    let lambda_max_ub = theta_max + res_max;
    Ok(Some((lambda_min_lb, lambda_max_ub)))
}

/// Cheap MATRIX-FREE pre-check answering "is the Jeffreys term provably
/// SKIPPABLE here?" using only Hessian-vector products against the full-span
/// reduced information `H_id = H` — WITHOUT forming the dense `H_id` or running
/// the `O(p³)` eigendecomposition in [`joint_jeffreys_term`].
///
/// Returns `true` ONLY when the CONSERVATIVE spectral bounds from
/// `cheap_conditioning_bounds` clear BOTH conditioning gates with the
/// `CHEAP_PRECHECK_SAFETY_MARGIN` safety factor, i.e. the fit is so clearly
/// well-conditioned that the exact gate is certain to skip too. In that case the
/// caller may return the EXACT-ZERO term (byte-identical to the gated-off dense
/// path) without forming anything dense. Returns `false` (the conservative
/// default) whenever the cheap bounds are unresolved, non-positive, or merely
/// close to the gate — the caller then falls through to the exact dense
/// formation + gate, so the term is still computed exactly wherever it might be
/// needed.
///
/// CORRECTNESS. `cheap_conditioning_bounds` returns `λ_min_lb ≤ λ_min(H)` and
/// `λ_max_ub ≥ λ_max(H)`. Hence
///   `λ_min(H) ≥ λ_min_lb` and `λ_min(H)/λ_max(H) ≥ λ_min_lb/λ_max_ub`,
/// so when `λ_min_lb ≥ MARGIN·CONDITIONING_GATE_ABSOLUTE` and
/// `λ_min_lb/λ_max_ub ≥ MARGIN·CONDITIONING_GATE_RELATIVE` the TRUE spectrum
/// satisfies the exact `conditioning_gate_skips` predicate by at least `MARGIN×`
/// — the exact path would skip, so skipping cheaply is byte-identical. The
/// converse cases never skip, preserving exactness where the term bites.
///
/// AND THIS DOES NOT DEPEND ON `Z_J = I` (gam#2612). The gate is evaluated on
/// the REDUCED information `H_id = Z_Jᵀ H Z_J`, and for any `Z_J` with
/// orthonormal columns the Rayleigh quotient bounds (Cauchy interlacing) give
///   `λ_min(H_id) ≥ λ_min(H)` and `λ_max(H_id) ≤ λ_max(H)`,
/// so both the absolute and the relative conditioning of `H_id` are at least as
/// good as `H`'s:
///   `λ_min(H_id) ≥ λ_min_lb` and `λ_min(H_id)/λ_max(H_id) ≥ λ_min_lb/λ_max_ub`.
/// A skip certified from `H`'s bounds therefore certifies the reduced gate on
/// ANY span, and a family that scopes `Z_J` to the directions its penalty does
/// not reach keeps this pre-check exactly as safe as it was on the full span.
pub(crate) fn jeffreys_term_skippable_via_matvec<HvFn>(hv: HvFn, p: usize) -> Result<bool, String>
where
    HvFn: FnMut(&Array1<f64>) -> Result<Array1<f64>, String>,
{
    let (lambda_min_lb, lambda_max_ub) = match cheap_conditioning_bounds(hv, p)? {
        Some(bounds) => bounds,
        None => return Ok(false),
    };
    if !(lambda_min_lb.is_finite() && lambda_max_ub.is_finite()) {
        return Ok(false);
    }
    // The conservative lower bound must itself be positive (and large) — a
    // non-positive `λ_min_lb` cannot certify SPD/well-conditioned, so never skip.
    if lambda_min_lb <= 0.0 || lambda_max_ub <= 0.0 {
        return Ok(false);
    }
    // A full skip now requires the SMOOTH weight to be exactly 0, i.e. the
    // spectrum must clear the UPPER (`*_CLEAR`) knots of both ramps — not merely
    // the lower (firing) thresholds. The conservative bounds must clear those
    // upper knots by the safety margin.
    let absolute_clears =
        lambda_min_lb >= CHEAP_PRECHECK_SAFETY_MARGIN * CONDITIONING_GATE_ABSOLUTE_CLEAR;
    let relative_clears = lambda_min_lb / lambda_max_ub
        >= CHEAP_PRECHECK_SAFETY_MARGIN * CONDITIONING_GATE_RELATIVE_CLEAR;
    Ok(absolute_clears && relative_clears)
}

/// EXACT dense counterpart to `jeffreys_term_skippable_via_matvec`, which
/// [`jeffreys_term_skippable`] consults when the bounds do not certify. On the
/// full span (`Z_J = I`, so `H_id = H`) the conditioning gate
/// depends only on `H`'s extreme eigenvalues, so this eigendecomposes `H` EXACTLY
/// and returns whether `conditioning_gate_weight` is exactly `0` — i.e. whether
/// the term [`joint_jeffreys_term`] would form is exactly the zero term. A `true`
/// here is therefore byte-identical to forming the gated-off term, with NO
/// conservative margin needed (the eigenvalues are exact, not bounded).
///
/// On a NARROWER span (gam#2612) the answer stays sound rather than exact: by
/// Cauchy interlacing `λ_min(Z_JᵀHZ_J) ≥ λ_min(H)` and `λ_max(Z_JᵀHZ_J) ≤
/// λ_max(H)`, so the reduced information is at least as well conditioned both
/// absolutely and relatively, and a `true` from `H`'s exact spectrum still
/// certifies that the reduced gate is off. The direction that would be unsound —
/// skipping when the REDUCED spectrum is worse than the full one — cannot occur.
///
/// This is what lets a fit SKIP the always-on Jeffreys term on its
/// well-conditioned cycles instead of paying the full `O(p·n·special-fn)` all-axes
/// directional-derivative sweep (and its per-row allocations) — the per-cycle /
/// per-outer-eval cost behind the constant-scale survival location-scale #1389
/// non-termination, where a bounded `n=300` fit ran past the 600s per-test CI cap.
/// On a genuinely near-separating cycle the gate weight is non-zero and this
/// returns `false`, so the exact term still fires exactly where the curvature is
/// needed. The behaviour before #1389 — an unconditional "never skip" on small
/// systems — assumed the exact dense path was cheap, which is true for the
/// eigendecomposition but NOT for the family's all-axes directional-derivative
/// sweep that the un-skipped term forces on every cycle.
pub(crate) fn jeffreys_term_skippable_dense(h: ArrayView2<'_, f64>) -> Result<bool, String> {
    let p = h.nrows();
    if p == 0 || h.ncols() != p {
        // No system / non-square: nothing to certify, fall through to the exact path.
        return Ok(false);
    }
    // Symmetrize defensively: the joint Hessian is symmetric up to round-off, and
    // `eigh` reads one triangle — averaging the two makes the spectrum independent
    // of which triangle is trusted.
    let mut h_sym = h.to_owned();
    symmetrize_contiguous(&mut h_sym);
    let (evals, _evecs) = h_sym.eigh(Side::Lower).map_err(|e| {
        format!("jeffreys_term_skippable_dense: reduced-information eigendecomposition failed: {e}")
    })?;
    let lambda_max = evals.iter().copied().fold(0.0_f64, f64::max);
    let lambda_min = evals.iter().copied().fold(f64::INFINITY, f64::min);
    if !(lambda_min.is_finite() && lambda_max.is_finite()) {
        return Ok(false);
    }
    // Skip iff the term's OWN conditioning gate is exactly off at this spectrum —
    // the same predicate `joint_jeffreys_term` applies, so skipping is exact.
    Ok(conditioning_gate_weight(lambda_min, lambda_max) == 0.0)
}

/// Whether the Jeffreys term is provably the zero term at this Hessian.
///
/// Two certificates run cheapest first, and a `true` from either is
/// byte-identical to forming the gated-off term:
///
/// - When `p` exceeds `CHEAP_PRECHECK_LANCZOS_STEPS`,
///   `jeffreys_term_skippable_via_matvec` bounds the spectrum from that many
///   products `hv`. At or below it the Krylov space is the whole space, so the
///   bounds would cost what the exact spectrum does, and they do not run.
/// - When the bounds do not certify, `dense` forms `H` (or declines with `None`)
///   and `jeffreys_term_skippable_dense` decides from its exact spectrum. The
///   two `p × p` copies are charged on the memory ledger, and a refused charge
///   certifies nothing.
///
/// No joint dimension selects between them (#2900). A cycle neither certifies
/// forms the term, whose own gate forms and eigendecomposes the same
/// information, so the exact spectrum costs that cycle at most one more
/// formation, while a well-conditioned cycle the bounds' margin refuses skips
/// the formation and the all-axes derivatives it would build.
pub fn jeffreys_term_skippable<HvFn, DenseFn>(
    hv: HvFn,
    p: usize,
    dense: DenseFn,
) -> Result<bool, String>
where
    HvFn: FnMut(&Array1<f64>) -> Result<Array1<f64>, String>,
    DenseFn: FnOnce() -> Result<Option<Array2<f64>>, String>,
{
    if p > CHEAP_PRECHECK_LANCZOS_STEPS && jeffreys_term_skippable_via_matvec(hv, p)? {
        return Ok(true);
    }
    let reservation = match gam_runtime::resource::MemoryGovernor::global()
        .try_reserve_dense_f64_copies(p, p, 2, "Jeffreys exact conditioning pre-check")
    {
        Ok(reservation) => reservation,
        Err(refusal) => {
            log::trace!("[Jeffreys pre-check] exact spectrum not formed: {refusal}");
            return Ok(false);
        }
    };
    let skippable = match dense()? {
        Some(h) => jeffreys_term_skippable_dense(h.view())?,
        None => false,
    };
    drop(reservation);
    Ok(skippable)
}

/// Orthonormal basis of one block's Jeffreys span.
///
/// `columns` is `p x m` with orthonormal columns spanning `ker(S_aggregate)`
/// (the parametric + smooth-null directions). `m == 0` means the block is fully
/// penalized in every direction and gets no Jeffreys term.
#[derive(Debug, Clone)]
pub struct JeffreysSubspace {
    /// `p x m` orthonormal basis of the under-identified span (m <= p).
    pub columns: Array2<f64>,
}

impl JeffreysSubspace {
    /// Dimension `m` of the under-identified span (columns of the basis).
    #[inline]
    pub fn span_dim(&self) -> usize {
        self.columns.ncols()
    }
}

/// Build `Z_J` for a block: the FULL identifiable coefficient span of the
/// (post-rank-deficiency-removal) reduced block design — the entire reduced
/// coefficient space, `Z_J = I_p`.
///
/// PRINCIPLE (why this is the right span, not `ker(S)`). The Jeffreys penalty
/// `Φ = ½ log|I_r(β)|` is SELF-LIMITING: its score is `O(1)` against the data's
/// `O(n)` Fisher information. So on a data-identified direction (penalized OR
/// not) its only effect is the `O(1/n)` Firth bias-reduction correction — it
/// does not bias a genuine smooth fit. It bites ONLY where `I(β)` is
/// near-singular, i.e. a separating direction, supplying the missing
/// `O(1)`-bounding curvature there regardless of whether that direction lives in
/// `ker(S)` (an unpenalized nullspace direction) or `range(S)` (a penalized
/// spline direction). Scoping `Z_J` to `ker(S)` only — the previous behavior —
/// could not reach a near-separation on a penalized spline direction, which is
/// the residual BMS-probit pathology. Using the full identifiable span makes the
/// inner objective coercive with a finite unique minimizer on EVERY direction,
/// without any design surgery and with the optimizer untouched.
///
/// `aggregate_penalty` is `p x p` and PSD (`sum_k S_k`); it is used only to
/// validate squareness and pick up `p`. Rank-softness, if any, is absorbed by
/// the reduced-Fisher Cholesky in [`joint_jeffreys_term`] (which simply omits the
/// `Φ` value contribution for a not-yet-SPD trial point while the step machinery
/// still bounds the coefficient).
/// (gam#2612) The body computes what the type says: an orthonormal basis of
/// `ker(S_aggregate)`. Passing the ZERO operator therefore returns `I_p`, which
/// is what every current caller does and why this is behaviour-preserving —
/// `build_joint_jeffreys_subspace` hands it a zero matrix and gets the full span
/// back, bit for bit. What changes is that a caller who has a real aggregate can
/// now ask for the directions it does not reach, instead of the function
/// discarding the argument.
///
/// A PSD Gram's numerical null space is its eigenvectors at (relative) zero;
/// `100·p·ε·λ_max` is the classification, the same relative rule the penalty-rank
/// measurements use — an eigenvalue at or below it is zero at the precision the
/// aggregate's own assembly carries.
pub fn jeffreys_subspace_from_penalty(
    aggregate_penalty: ArrayView2<'_, f64>,
) -> Result<JeffreysSubspace, String> {
    let p = aggregate_penalty.nrows();
    if aggregate_penalty.ncols() != p {
        return Err(format!(
            "jeffreys_subspace: aggregate penalty must be square, got {}x{}",
            aggregate_penalty.nrows(),
            aggregate_penalty.ncols()
        ));
    }
    if p == 0 {
        return Ok(JeffreysSubspace {
            columns: Array2::zeros((0, 0)),
        });
    }
    // The zero operator is the overwhelmingly common argument and its kernel is
    // the whole space; answering it directly keeps the identity EXACT (no
    // eigensolver rotation of an arbitrary basis) so the historical callers are
    // byte-identical rather than merely equivalent.
    if aggregate_penalty.iter().all(|value| *value == 0.0) {
        return Ok(JeffreysSubspace {
            columns: Array2::eye(p),
        });
    }
    let mut symmetric = aggregate_penalty.to_owned();
    symmetrize_contiguous(&mut symmetric);
    let (eigenvalues, eigenvectors) = symmetric.eigh(Side::Lower).map_err(|e| {
        format!("jeffreys_subspace: aggregate-penalty eigendecomposition failed: {e}")
    })?;
    let max_abs = eigenvalues
        .iter()
        .fold(0.0_f64, |acc, &value| acc.max(value.abs()));
    let tolerance = 100.0 * (p as f64) * f64::EPSILON * max_abs;
    let null_columns: Vec<usize> = (0..eigenvalues.len())
        .filter(|&i| eigenvalues[i] <= tolerance)
        .collect();
    let mut columns = Array2::<f64>::zeros((p, null_columns.len()));
    for (target, &source) in null_columns.iter().enumerate() {
        for row in 0..p {
            columns[[row, target]] = eigenvectors[[row, source]];
        }
    }
    Ok(JeffreysSubspace { columns })
}

/// The same measurement, taken in a METRIC rather than in the raw coordinates:
/// the span of generalized eigenvectors of `A v = μ G v` with `μ` below one
/// observation-equivalent, returned as an orthonormal basis.
///
/// # Why a metric is not optional for a gauge-carrying family
///
/// An eigenvalue threshold is a statement about coordinates. When the model's
/// own parameterization is a GAUGE CHOICE, the same physical direction has
/// different curvature in different gauges, and a threshold on the raw spectrum
/// selects a different physical subspace in each — which is a fit that depends on
/// an arbitrary convention.
///
/// The multinomial is exactly that case. Its coefficients live in the ALR frame
/// anchored at an arbitrary reference class; relabelling classes acts on `θ` by a
/// NON-orthogonal contrast change `R`, so the likelihood information transforms
/// by congruence `H ↦ R⁻ᵀ H R⁻¹` and its eigenvalues move. `ker(S_λ)` survives
/// that (a kernel is congruence-invariant) which is why the derived span never
/// had this problem; a threshold does not. Measured on
/// `multinomial_fit_is_invariant_to_reference_class_1587`, three labelings of one
/// dataset: predicted-probability drift `4.093e-3` against a `1e-3` bar, with
/// refit noise `0.0` — structural, not numerical.
///
/// The repair is the metric gam#1587 already owns. `G` must transform the same
/// way as `A` (`G ↦ R⁻ᵀ G R⁻¹`); then `G^{-1/2} A G^{-1/2}` is orthogonally
/// similar across gauges, so its spectrum — and the subspace this selects — is a
/// property of the model rather than of the labelling. For the multinomial that
/// `G` is the centered class metric `M ⊗ I_P`, the closed-form CLR whitening
/// factor of the softmax gauge and the same `M` the reference-symmetric penalty
/// `M ⊗ S_t` is built from.
///
/// The returned basis is orthonormalized in the ORDINARY inner product, because
/// that is what `Z_JᵀHZ_J` is defined against. Orthonormalising a fixed span is a
/// within-span rotation, so it changes `log|Z_JᵀHZ_J|` only by a `β`-independent
/// constant — it moves no mode and no gradient.
pub fn under_identified_subspace_in_metric(
    a: ArrayView2<'_, f64>,
    g: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    let p = a.nrows();
    if a.ncols() != p {
        return Err(format!(
            "under_identified_subspace_in_metric: curvature must be square, got {}x{}",
            a.nrows(),
            a.ncols()
        ));
    }
    if g.nrows() != p || g.ncols() != p {
        return Err(format!(
            "under_identified_subspace_in_metric: metric is {}x{}, expected {p}x{p}",
            g.nrows(),
            g.ncols()
        ));
    }
    if p == 0 {
        return Ok(Array2::zeros((0, 0)));
    }
    let mut metric = g.to_owned();
    symmetrize_contiguous(&mut metric);
    let chol = metric.cholesky(Side::Lower).map_err(|e| {
        format!(
            "under_identified_subspace_in_metric: the metric is not positive definite ({e}); a              gauge metric that is singular does not define which directions are unit-scale"
        )
    })?;
    let lower = chol.lower_triangular();
    // `W = L⁻¹ A L⁻ᵀ`, formed by two triangular solves rather than by inverting.
    let mut symmetric = a.to_owned();
    symmetrize_contiguous(&mut symmetric);
    let half = solve_lower_triangular(&lower, &symmetric)?;
    // `.as_standard_layout()` before `.to_owned()`: a transposed view's
    // `to_owned` keeps the view's order, and `symmetrize_contiguous` below
    // requires a standard-layout buffer.
    let half_transposed = half.t().as_standard_layout().to_owned();
    let mut whitened = solve_lower_triangular(&lower, &half_transposed)?;
    symmetrize_contiguous(&mut whitened);
    let (eigenvalues, eigenvectors) = whitened.eigh(Side::Lower).map_err(|e| {
        format!("under_identified_subspace_in_metric: whitened eigendecomposition failed: {e}")
    })?;
    let selected = select_under_identified_columns(&eigenvalues, &eigenvectors);
    if selected.ncols() == 0 {
        return Ok(selected);
    }
    // Back to the model's own coordinates: `v = L⁻ᵀ w`.
    let unwhitened = solve_upper_triangular_transpose(&lower, &selected)?;
    orthonormalize_columns(&unwhitened)
}

/// Columns of `eigenvectors` whose eigenvalue is below one observation-equivalent.
///
/// Written as the NEGATION of "is bounded" rather than as `< threshold` so a
/// non-finite eigenvalue lands in the span rather than out of it. A curvature
/// this function cannot read is not a curvature that bounds anything, and the
/// safe direction for a prior's support is to include the direction it cannot
/// vouch for.
fn select_under_identified_columns(
    eigenvalues: &Array1<f64>,
    eigenvectors: &Array2<f64>,
) -> Array2<f64> {
    let p = eigenvectors.nrows();
    let columns_wanted: Vec<usize> = (0..eigenvalues.len())
        .filter(|&i| !(eigenvalues[i] >= CONDITIONING_GATE_ABSOLUTE))
        .collect();
    let mut columns = Array2::<f64>::zeros((p, columns_wanted.len()));
    for (target, &source) in columns_wanted.iter().enumerate() {
        for row in 0..p {
            columns[[row, target]] = eigenvectors[[row, source]];
        }
    }
    columns
}

/// `L⁻¹ B` for a lower-triangular `L`, by forward substitution.
fn solve_lower_triangular(lower: &Array2<f64>, b: &Array2<f64>) -> Result<Array2<f64>, String> {
    let n = lower.nrows();
    if b.nrows() != n {
        return Err(format!(
            "triangular solve: right-hand side has {} rows, expected {n}",
            b.nrows()
        ));
    }
    let mut x = b.to_owned();
    for column in 0..x.ncols() {
        for row in 0..n {
            let mut value = x[[row, column]];
            for k in 0..row {
                value -= lower[[row, k]] * x[[k, column]];
            }
            let pivot = lower[[row, row]];
            if pivot == 0.0 {
                return Err("triangular solve: zero pivot in the metric's Cholesky".to_string());
            }
            x[[row, column]] = value / pivot;
        }
    }
    Ok(x)
}

/// `L⁻ᵀ B` for a lower-triangular `L`, by back substitution.
fn solve_upper_triangular_transpose(
    lower: &Array2<f64>,
    b: &Array2<f64>,
) -> Result<Array2<f64>, String> {
    let n = lower.nrows();
    if b.nrows() != n {
        return Err(format!(
            "triangular solve: right-hand side has {} rows, expected {n}",
            b.nrows()
        ));
    }
    let mut x = b.to_owned();
    for column in 0..x.ncols() {
        for row in (0..n).rev() {
            let mut value = x[[row, column]];
            for k in (row + 1)..n {
                value -= lower[[k, row]] * x[[k, column]];
            }
            let pivot = lower[[row, row]];
            if pivot == 0.0 {
                return Err("triangular solve: zero pivot in the metric's Cholesky".to_string());
            }
            x[[row, column]] = value / pivot;
        }
    }
    Ok(x)
}

/// Modified Gram-Schmidt, twice, so the returned columns are orthonormal to
/// working precision even when the input is ill-conditioned. Columns that
/// collapse to round-off are dropped rather than kept as noise: a span is what
/// this returns, and a numerically dependent column is not part of it. The one
/// implementation is [`crate::penalty_invariance::orthonormalize_columns`],
/// whose drop tolerance is the projections' own rounding bound; an input with
/// nothing surviving returns the empty basis.
fn orthonormalize_columns(columns: &Array2<f64>) -> Result<Array2<f64>, String> {
    Ok(crate::penalty_invariance::orthonormalize_columns(columns)
        .unwrap_or_else(|| Array2::<f64>::zeros((columns.nrows(), 0))))
}

/// One authoritative reduced-information artifact for a joint Jeffreys term.
///
/// Preparing the plan performs the only `Z_J^T H Z_J` construction and spectral
/// decomposition for an evaluation.  In particular, callers can inspect
/// [`Self::is_active`] before asking a family for any beta-directional
/// derivatives.  This ordering is load-bearing: an inactive conditioning gate
/// makes the whole term exactly zero, so constructing `{Hdot[e_a]}` first would
/// spend the dominant `O(n p^3)` row sweep on an artifact that cannot be read.
#[derive(Clone)]
pub struct JointJeffreysPlan {
    z_j: Array2<f64>,
    reduced_dim: usize,
    evals: Array1<f64>,
    evecs: Array2<f64>,
    lambda_min: f64,
    lambda_max: f64,
    gate_weight: f64,
    floor: f64,
    floor_in_relative_regime: bool,
    idx_min: usize,
    idx_max: usize,
    information_rounding_band: f64,
    /// The spectral-norm bound on the rounding the information's own assembly left in
    /// `H_id`, from the family's entrywise band on `H`
    /// ([`Self::prepare_with_assembly_band`]); `0` when the family declares none. It is
    /// part of [`Self::information_rounding_band`] and of [`Self::value_roundoff_bound`].
    assembly_band: f64,
}

/// The Jeffreys term at one coefficient point: the value `Φ`, the score `∇Φ`, the
/// divided-difference curvature `H_Φ`, and the rounding band of the score per
/// coefficient (#3345).
///
/// All four come from one [`JointJeffreysPlan`] spectrum and one set of reduced axis
/// derivatives, so the band always describes the score it sits beside.
#[derive(Clone, Debug)]
pub struct JointJeffreysTerm {
    pub value: f64,
    pub gradient: Array1<f64>,
    pub curvature: Array2<f64>,
    /// `|fl(∇Φ_k) − ∇Φ_k| ≤ score_rounding_band[k]`, to first order in the rounding
    /// of the reduced information ([`JointJeffreysPlan::information_rounding_band`]).
    pub score_rounding_band: Array1<f64>,
}

impl JointJeffreysTerm {
    fn flat(value: f64, p: usize) -> Self {
        Self {
            value,
            gradient: Array1::zeros(p),
            curvature: Array2::zeros((p, p)),
            score_rounding_band: Array1::zeros(p),
        }
    }

    /// The `(Φ, ∇Φ, H_Φ)` triple, for a consumer that settles nothing on the score.
    pub fn into_triple(self) -> (f64, Array1<f64>, Array2<f64>) {
        (self.value, self.gradient, self.curvature)
    }

    /// The term of `strength · Φ`.
    pub fn scaled(mut self, strength: f64) -> Self {
        if strength == 1.0 {
            return self;
        }
        self.value *= strength;
        self.gradient *= strength;
        self.curvature *= strength;
        self.score_rounding_band *= strength.abs();
        self
    }
}

/// Prepared ambient trace weights for one explicit-parameter/inner-state mixed
/// derivative of the gated Jeffreys value.
///
/// For `P = ∂_s H_info|_β`, a coefficient-space direction `v`,
/// `D = D_β H_info[v]`, and `E = D_β(∂_s H_info)[v]`, the exact
/// fixed-stratum identity is
///
/// ```text
/// ∂²_{s,β[v]} Φ = <beta_information, D>_F + <mixed_information, E>_F.
/// ```
///
/// `mixed_information` is `∇_H Φ`; `beta_information` is its Fréchet
/// derivative along `P`.  The pair is prepared from one authoritative
/// [`JointJeffreysPlan`] spectrum and includes conditioning-gate motion and the
/// motion of the relative floor `floor = REL · λ_max`.
#[derive(Clone, Debug)]
pub struct JointJeffreysExplicitMixedTraceWeights {
    /// Weight contracted with `D_β H_info[v]`.
    pub beta_information: Array2<f64>,
    /// Weight contracted with `D_β(∂_s H_info)[v]`.
    pub mixed_information: Array2<f64>,
}

impl JointJeffreysExplicitMixedTraceWeights {
    /// Contract the prepared weights with the two family-provided information
    /// derivatives.  Both weights are symmetric, so any antisymmetric numerical
    /// residue in an input is ignored automatically by the Frobenius product.
    pub fn contract(
        &self,
        beta_information_derivative: &Array2<f64>,
        mixed_information_derivative: &Array2<f64>,
    ) -> Result<f64, String> {
        let shape = self.beta_information.dim();
        if beta_information_derivative.dim() != shape {
            return Err(format!(
                "joint Jeffreys explicit mixed contraction: beta-information derivative shape {:?} != {:?}",
                beta_information_derivative.dim(),
                shape
            ));
        }
        if mixed_information_derivative.dim() != shape {
            return Err(format!(
                "joint Jeffreys explicit mixed contraction: mixed-information derivative shape {:?} != {:?}",
                mixed_information_derivative.dim(),
                shape
            ));
        }
        let beta_term = self
            .beta_information
            .iter()
            .zip(beta_information_derivative.iter())
            .map(|(&weight, &value)| weight * value)
            .sum::<f64>();
        let mixed_term = self
            .mixed_information
            .iter()
            .zip(mixed_information_derivative.iter())
            .map(|(&weight, &value)| weight * value)
            .sum::<f64>();
        let value = beta_term + mixed_term;
        if !value.is_finite() {
            return Err(
                "joint Jeffreys explicit mixed contraction produced a non-finite value".to_string(),
            );
        }
        Ok(value)
    }
}

impl JointJeffreysPlan {
    /// Build the exact reduced-information spectrum and conditioning gate once, for a
    /// consumer that PRICES the Jeffreys term.
    ///
    /// A non-empty span on which no reduced eigenvalue is resolved from zero is refused
    /// (#979). There the reduced information is indistinguishable from the zero matrix, so
    /// the term has no information to price: every eigenvalue sits on the floor's linear
    /// branch, the value is `½·m·(ln floor − 1)` and the score is `1/floor` times the
    /// information's motion, both set by the floor constant rather than by the data. The
    /// refusal reaches a custom-family caller as a trial-point refusal, so the outer search
    /// steps away from that ρ; a seed that refuses refuses the fit.
    ///
    /// The resolution band is [`Self::information_rounding_band`].
    pub fn prepare(h_joint: ArrayView2<'_, f64>, z_j: ArrayView2<'_, f64>) -> Result<Self, String> {
        Self::prepare_with_assembly_band(h_joint, z_j, None)
    }

    /// [`Self::prepare`] for an information whose assembly the family bounds entrywise:
    /// `|fl(H) − H|_ab ≤ assembly_band_ab`, the rounding `H` carried before this plan
    /// read it (its row sums, and the weights those rows were formed from).
    ///
    /// The plan's own bands start from the `H` it is handed: the eigensolve's backward
    /// error and the formation of `Z_Jᵀ·H·Z_J`. Neither sees the error already in `H`.
    /// On a separated multinomial each saturated row's weight `p_a(1 − p_a)` is formed
    /// by cancellation, so its absolute error is `O(u·p_a)` while its value is
    /// `O(e^{−|η|})`. Six hundred such rows put `O(1e-12)` into a reduced information
    /// of `O(1e-3)`, which moves `Φ` by `O(1e-10)`: eight times the ceiling the inner
    /// solve could admit, so it rejected every step at the noise floor and refused the
    /// mode (#2668). The error maps onto the reduced information as
    /// `|Z_Jᵀ E Z_J| ≤ |Z_J|ᵀ·B·|Z_J|` entrywise, whose Frobenius norm bounds its spectral
    /// norm, and by Weyl that bounds every eigenvalue's motion.
    pub fn prepare_with_assembly_band(
        h_joint: ArrayView2<'_, f64>,
        z_j: ArrayView2<'_, f64>,
        assembly_band: Option<ArrayView2<'_, f64>>,
    ) -> Result<Self, String> {
        let mut plan = Self::diagnose(h_joint, z_j)?;
        if let Some(band) = assembly_band {
            plan.add_assembly_band(band)?;
        }
        if plan.reduced_dim == 0 {
            return Ok(plan);
        }
        let resolution_band = plan.information_rounding_band;
        if plan.evals.iter().all(|&lambda| lambda.abs() <= resolution_band) {
            return Err(format!(
                "joint_jeffreys_term: the reduced information on the {}-dimensional Jeffreys \
                 span has no eigenvalue resolved from zero (extrema [{:e}, {:e}] within the \
                 rounding band {:e} of its formation and eigensolve), so the term has no \
                 information to price",
                plan.reduced_dim, plan.lambda_min, plan.lambda_max, resolution_band,
            ));
        }
        Ok(plan)
    }

    /// The same spectrum as [`Self::prepare`] without its refusal of an unresolved
    /// reduced information, for a consumer that reads only the identification verdicts
    /// ([`Self::information_extrema`], [`Self::is_under_identified`],
    /// [`Self::reduced_information_is_singular`]) and never prices the term. The
    /// multinomial separation certificate is one: an information indistinguishable from
    /// zero is the singular, under-identified answer it exists to report.
    pub fn diagnose(h_joint: ArrayView2<'_, f64>, z_j: ArrayView2<'_, f64>) -> Result<Self, String> {
        let p = h_joint.nrows();
        if h_joint.ncols() != p {
            return Err(format!(
                "joint_jeffreys_term: H must be square, got {}x{}",
                h_joint.nrows(),
                h_joint.ncols()
            ));
        }
        if z_j.nrows() != p {
            return Err(format!(
                "joint_jeffreys_term: Z_J has {} rows, expected {} to match H",
                z_j.nrows(),
                p
            ));
        }
        let m = z_j.ncols();
        if m == 0 {
            return Ok(Self {
                z_j: z_j.to_owned(),
                reduced_dim: 0,
                evals: Array1::zeros(0),
                evecs: Array2::zeros((0, 0)),
                lambda_min: f64::INFINITY,
                lambda_max: 0.0,
                gate_weight: 0.0,
                floor: REDUCED_INFO_ABSOLUTE_FLOOR,
                floor_in_relative_regime: false,
                idx_min: 0,
                idx_max: 0,
                information_rounding_band: 0.0,
                assembly_band: 0.0,
            });
        }

        // H_id = Z_J^T H Z_J (m x m reduced information on the Jeffreys span).
        let hz = h_joint.dot(&z_j);
        let mut h_id_sym = z_j.t().dot(&hz);
        symmetrize_contiguous(&mut h_id_sym);
        let (evals, evecs) = h_id_sym.eigh(Side::Lower).map_err(|e| {
            format!("joint_jeffreys_term: reduced-information eigendecomposition failed: {e}")
        })?;
        let lambda_max = evals.iter().cloned().fold(0.0_f64, f64::max);
        let lambda_min = evals.iter().cloned().fold(f64::INFINITY, f64::min);
        let gate_weight = conditioning_gate_weight(lambda_min, lambda_max);
        let floor = (REDUCED_INFO_RELATIVE_FLOOR * lambda_max).max(REDUCED_INFO_ABSOLUTE_FLOOR);
        let floor_in_relative_regime = lambda_max > 0.0
            && REDUCED_INFO_RELATIVE_FLOOR * lambda_max >= REDUCED_INFO_ABSOLUTE_FLOOR;
        let mut idx_min = 0usize;
        let mut idx_max = 0usize;
        for i in 1..m {
            if evals[i] < evals[idx_min] {
                idx_min = i;
            }
            if evals[i] > evals[idx_max] {
                idx_max = i;
            }
        }
        let support: Vec<usize> = (0..z_j.nrows())
            .filter(|&row| z_j.row(row).iter().any(|&value| value != 0.0))
            .collect();
        let max_abs_h = support
            .iter()
            .flat_map(|&a| support.iter().map(move |&b| h_joint[[a, b]].abs()))
            .fold(0.0_f64, f64::max);
        let column_l1_squares = z_j
            .columns()
            .into_iter()
            .map(|column| column.iter().map(|value| value.abs()).sum::<f64>().powi(2))
            .sum::<f64>();
        let formation_band =
            gam_linalg::roundoff::accumulation_growth(2 * p + 1) * max_abs_h * column_l1_squares;
        let information_rounding_band =
            gam_linalg::roundoff::symmetric_spectrum_rounding_band(&evals.to_vec())
                + formation_band;
        Ok(Self {
            z_j: z_j.to_owned(),
            reduced_dim: m,
            evals,
            evecs,
            lambda_min,
            lambda_max,
            gate_weight,
            floor,
            floor_in_relative_regime,
            idx_min,
            idx_max,
            information_rounding_band,
            assembly_band: 0.0,
        })
    }

    fn add_assembly_band(&mut self, band: ArrayView2<'_, f64>) -> Result<(), String> {
        let p = self.z_j.nrows();
        if band.dim() != (p, p) {
            return Err(format!(
                "joint_jeffreys_term: the information assembly band has shape {:?}, expected \
                 ({p}, {p})",
                band.dim()
            ));
        }
        if !band.iter().all(|value| value.is_finite() && *value >= 0.0) {
            return Err(
                "joint_jeffreys_term: the information assembly band is not finite and \
                 non-negative"
                    .to_string(),
            );
        }
        if self.reduced_dim == 0 {
            return Ok(());
        }
        let z_abs = self.z_j.mapv(f64::abs);
        let reduced = z_abs.t().dot(&band.dot(&z_abs));
        let frobenius = reduced.iter().map(|value| value * value).sum::<f64>().sqrt();
        self.assembly_band = frobenius;
        self.information_rounding_band += frobenius;
        Ok(())
    }

    /// The rounding band `b` of the computed reduced spectrum: every computed eigenvalue
    /// `fl(λ_i)` lies within `b` of an eigenvalue of the exact `H_id = Z_Jᵀ·H·Z_J`.
    ///
    /// It is the family's assembly band when it declares one
    /// ([`Self::prepare_with_assembly_band`]), plus the eigensolve's own band,
    /// [`gam_linalg::roundoff::symmetric_spectrum_rounding_band`], plus the rounding the
    /// formation of `H_id = Z_Jᵀ·(H·Z_J)` left in the matrix it decomposes. Each of the
    /// two products is an inner product of length `p` and the symmetrization averages
    /// two computed entries, so every entry is rounded along `2p + 1` operations and
    /// (Higham, *ASNA* 2nd ed., §3.5)
    ///
    /// ```text
    /// |fl(H_id) − H_id|_ij  ≤  γ_{2p+1} · Σ_ab |z_ai|·|H_ab|·|z_bj|  ≤  γ_{2p+1} · M · ‖z_i‖₁·‖z_j‖₁,
    /// ```
    ///
    /// where `M` is the largest `|H_ab|` with both `a` and `b` in the support of `Z_J`
    /// (entries outside it multiply a zero `z` and never enter `H_id`). The last bound is
    /// `M` times the rank-one matrix `u uᵀ` with `u_i = ‖z_i‖₁`, whose Frobenius norm is
    /// `Σ_i ‖z_i‖₁²`, and the spectral norm of the error is at most that. By Weyl an
    /// eigenvalue within `γ_{2p+1}·M·Σ_i ‖z_i‖₁²` of zero is not resolved by the formation.
    /// It costs `O(p·m + |support|²)`, against the `O(p²·m)` of the entrywise bound.
    ///
    /// [`Self::prepare`] refuses a span with no eigenvalue outside it, and the score's
    /// rounding band ([`JointJeffreysTerm::score_rounding_band`]) propagates it.
    pub fn information_rounding_band(&self) -> f64 {
        self.information_rounding_band
    }

    /// Whether the exact conditioning gate permits a nonzero Jeffreys term.
    pub fn is_active(&self) -> bool {
        self.reduced_dim != 0 && self.gate_weight != 0.0
    }

    /// `U = Z_J V`, the reduced information's eigenbasis in coefficient space: the basis a
    /// family rotates the axis derivatives into when it forms the rows the drift reads
    /// (#1082).
    pub fn ambient_eigenbasis(&self) -> Array2<f64> {
        self.z_j.dot(&self.evecs)
    }

    /// `K = V·diag(g'(λ_i))·Vᵀ` with `g' = floored_inverse`: the floored reduced inverse,
    /// the `H_id`-gradient of the ungated `U = ½ Σ g(λ_i)` up to the ½, on the span's own
    /// basis. Both completion forms contract it, `−½·G·⟨Z_J K Z_Jᵀ, H''⟩`.
    pub fn floored_reduced_inverse(&self) -> Array2<f64> {
        let m = self.reduced_dim;
        let mut k_reduced = Array2::<f64>::zeros((m, m));
        for eig in 0..m {
            let weight = floored_inverse(self.evals[eig], self.floor);
            if weight == 0.0 {
                continue;
            }
            for row in 0..m {
                let wr = weight * self.evecs[[row, eig]];
                for col in 0..m {
                    k_reduced[[row, col]] += wr * self.evecs[[col, eig]];
                }
            }
        }
        k_reduced
    }

    /// `Z_J·K·Z_Jᵀ`, [`Self::floored_reduced_inverse`] in coefficient space: the trace
    /// weight a family's contracted completion hook reads.
    pub fn contracted_trace_weight(&self) -> Array2<f64> {
        self.z_j.dot(&self.floored_reduced_inverse()).dot(&self.z_j.t())
    }

    /// `Φ = G · ½ Σ_i g(λ_i; floor)` — the gated Jeffreys value this spectrum
    /// carries. The full term reads this same method.
    pub fn value(&self) -> f64 {
        if !self.is_active() {
            return 0.0;
        }
        gated_spectral_sum(&self.evals, self.floor, self.gate_weight)
    }

    /// The rounding ONE evaluation of [`Self::value`] carries (gam#2718).
    ///
    /// A symmetric eigensolve returns each `λ_i` exactly for some perturbed
    /// `H_id + E` with `‖E‖ ≤ m·ε·‖H_id‖`, and the family's assembly left a further
    /// `a` ([`Self::prepare_with_assembly_band`]) in the `H_id` it decomposed, so every
    /// eigenvalue is known only to `m·ε·λ_max + a`. The value maps that through `g'(λ) = floored_inverse(λ)`,
    /// which is `1/λ` on an identified direction and saturates at `1/floor`
    /// below it, and the gate moves with `λ_min`, `λ_max` carrying `U = ½Σg`
    /// with it. To first order in the perturbation
    ///
    /// ```text
    /// δΦ ≤ (m·ε·λ_max + a) · ( G·½ Σ_i |g'(λ_i)| + (|∂G/∂λ_min| + |∂G/∂λ_max|)·|U| ).
    /// ```
    ///
    /// At the relative floor `1/floor = 1/(1e-10·λ_max)`, so ONE floored
    /// direction contributes `½·m·ε·1e10 ≈ 1e-6·m`: orders above the `ε·|F|`
    /// a likelihood sum carries, and the reason a trust-region ratio test on
    /// an objective that folds `Φ` cannot read changes below it. This is what
    /// the inner solve's objective-resolution ceiling has to admit before it
    /// can believe its own backtracking ladder.
    pub fn value_roundoff_bound(&self) -> f64 {
        if !self.is_active() {
            return 0.0;
        }
        let m = self.reduced_dim as f64;
        let eigenvalue_perturbation =
            m * f64::EPSILON * self.lambda_max.abs().max(self.floor) + self.assembly_band;
        let value_sensitivity = 0.5
            * self.gate_weight.abs()
            * self
                .evals
                .iter()
                .map(|&lam| floored_inverse(lam, self.floor).abs())
                .sum::<f64>();
        let ungated = 0.5
            * self
                .evals
                .iter()
                .map(|&lam| jeffreys_antiderivative(lam, self.floor))
                .sum::<f64>();
        let (gate_grad_min, gate_grad_max) =
            conditioning_gate_weight_grad(self.lambda_min, self.lambda_max);
        let gate_sensitivity = (gate_grad_min.abs() + gate_grad_max.abs()) * ungated.abs();
        eigenvalue_perturbation * (value_sensitivity + gate_sensitivity)
    }

    /// Whether the reduced information is UNDER-IDENTIFIED at the gate's own
    /// derived knots — the yes/no question, as distinct from
    /// [`Self::is_active`]'s "would the term contribute anything".
    ///
    /// The two differ, and the difference is the whole width of the transition
    /// band. `is_active` is `gate_weight != 0`, so its boundary is the ramp's
    /// FAR knot `CONDITIONING_GATE_ABSOLUTE_CLEAR` (`16` observation-
    /// equivalents). That knot exists so `Φ(ρ)` stays C¹ as `β̂(ρ)` carries the
    /// spectrum across the boundary — a binary gate makes the outer objective
    /// jump, which is the #787 "outer smoothing did not converge" regression —
    /// and it is deliberately generous *for that reason*, not because a
    /// direction holding fifteen observations' worth of curvature is
    /// unidentified.
    ///
    /// This predicate is the gate's derived statement instead: the reduced
    /// information is under-identified exactly when it is
    /// `CONDITIONING_GATE_ABSOLUTE`-poor (below **one** observation-
    /// equivalent, the scale at which "a direction carrying less than a single
    /// observation's worth of information is, by construction, not identified
    /// by the data and is the regime Firth exists to stabilise") or
    /// `CONDITIONING_GATE_RELATIVE`-poor. It is expressed as the spectral gate
    /// `spectral_gate_weight == 1`: the ramps that decide the weight, read before the
    /// floor-collapse factor multiplies them (gam#2765). A collapsed log window turns the
    /// term's contribution off, but it says nothing about whether the data determine a
    /// direction, so it does not move this verdict. The ramp's lower branch returns exactly
    /// `1.0` by early return, so the comparison is exact rather than
    /// approximate, and the degenerate spectra (`λ_max ≤ 0`, non-finite
    /// `λ_min`) that the weight calls fully active are under-identified here
    /// too.
    ///
    /// A consumer that must choose an OBJECTIVE — the multinomial's conditional
    /// Firth/Jeffreys engagement, which re-solves the whole fit against a
    /// different estimand — needs this one. A consumer that scales a term by
    /// how much of it is warranted needs [`Self::conditioning_gate_weight`]
    /// (gam#2612).
    pub fn is_under_identified(&self) -> bool {
        self.reduced_dim != 0 && spectral_gate_weight(self.lambda_min, self.lambda_max) == 1.0
    }

    /// Whether the reduced information is SINGULAR at this plan's own numerical
    /// zero — i.e. whether the objective it summarises is non-coercive on this
    /// span, so that no finite mode exists there at all (gam#2612).
    ///
    /// This is a strictly stronger statement than [`Self::is_under_identified`],
    /// and the difference is the difference between "wide" and "unbounded". A
    /// consumer deciding whether to add a PROPER PRIOR needs this one: a prior
    /// is REQUIRED exactly when the posterior would otherwise be improper, and
    /// a direction carrying any positive curvature already has a finite mode and
    /// a normalisable posterior — whose width is then a property of the model
    /// the caller asked for, to be integrated rather than replaced. A consumer
    /// deciding how much of a term is WARRANTED still needs
    /// [`Self::conditioning_gate_weight`]; a consumer stating "the data do not
    /// determine this direction" still needs `is_under_identified`.
    ///
    /// The zero is `floor = max(REDUCED_INFO_RELATIVE_FLOOR·λ_max,
    /// REDUCED_INFO_ABSOLUTE_FLOOR)` — the same floor this plan already uses to
    /// keep the Jeffreys log-determinant finite, i.e. the scale at which it has
    /// already decided an eigenvalue is indistinguishable from zero. A
    /// degenerate spectrum (`λ_max ≤ 0`, or a non-finite `λ_min`) is singular
    /// here too.
    pub fn reduced_information_is_singular(&self) -> bool {
        if self.reduced_dim == 0 {
            return false;
        }
        if !self.lambda_min.is_finite() || self.lambda_max <= 0.0 {
            return true;
        }
        self.lambda_min <= self.floor
    }

    /// Exact extreme eigenvalues of the reduced Fisher information used by the
    /// conditioning gate.
    ///
    /// These are exposed together because a caller deciding whether a
    /// certified mode is (quasi-)separated must report the same absolute and
    /// relative evidence that drove [`Self::is_active`]. Recomputing a spectrum
    /// outside this plan would create a second numerical authority for that
    /// decision.
    pub fn information_extrema(&self) -> (f64, f64) {
        (self.lambda_min, self.lambda_max)
    }

    /// The numerical zero [`Self::reduced_information_is_singular`] compares
    /// `λ_min` against, for a consumer that reports the verdict's evidence.
    pub fn floor(&self) -> f64 {
        self.floor
    }

    /// Smooth conditioning-gate weight in `[0, 1]` evaluated from
    /// [`Self::information_extrema`].
    pub fn conditioning_gate_weight(&self) -> f64 {
        self.gate_weight
    }

    /// Whether β-motion of the conditioning gate or of the relative floor enters
    /// the exact coefficient Hessian of `Φ` at this spectrum (see
    /// [`JointJeffreysHessianMotion`]). `false` exactly where the frozen-policy
    /// curvature `H_Φ` and its second-directional completion already are the
    /// whole Hessian: an inactive or saturated gate, and a floor whose motion no
    /// eigenvalue feels.
    pub fn hessian_motion_active(&self) -> bool {
        if !self.is_active() {
            return false;
        }
        let (g1, g2) = conditioning_gate_weight_grad(self.lambda_min, self.lambda_max);
        let (g11, g12, g22) = conditioning_gate_weight_hess(self.lambda_min, self.lambda_max);
        if g1 != 0.0 || g2 != 0.0 || g11 != 0.0 || g12 != 0.0 || g22 != 0.0 {
            return true;
        }
        self.floor_in_relative_regime
            && self.evals.iter().any(|&lambda| {
                jeffreys_antiderivative_floor_sensitivity(lambda, self.floor) != 0.0
                    || jeffreys_antiderivative_floor_second_sensitivity(lambda, self.floor) != 0.0
                    || floored_inverse_floor_sensitivity(lambda, self.floor) != 0.0
            })
    }

    /// Gate and relative-floor motion part of the exact coefficient Hessian of
    /// `Φ`, from the canonical first information derivatives
    /// `hdots[a] = Hdot[e_a]` at this snapshot. The derivation is on
    /// [`JointJeffreysHessianMotion`]; an inactive motion returns zeros.
    pub fn hessian_motion(
        &self,
        hdots: &[Array2<f64>],
    ) -> Result<JointJeffreysHessianMotion, String> {
        let p = self.coefficient_dim();
        if hdots.len() != p {
            return Err(format!(
                "joint Jeffreys Hessian motion: got {} canonical information derivatives, \
                 expected {p}",
                hdots.len()
            ));
        }
        if !self.hessian_motion_active() {
            return Ok(self.inactive_hessian_motion());
        }
        let basis = self.z_j.dot(&self.evecs);
        let mut reduced = Vec::with_capacity(p);
        for (axis, hdot) in hdots.iter().enumerate() {
            if hdot.dim() != (p, p) {
                return Err(format!(
                    "joint Jeffreys Hessian motion: Hdot[{axis}] shape {:?} != ({p}, {p})",
                    hdot.dim()
                ));
            }
            reduced.push(symmetric_basis_contraction(hdot.view(), basis.view()));
        }
        Ok(self.hessian_motion_from_reduced(basis, reduced))
    }

    /// [`Self::hessian_motion`] from the axes already rotated into
    /// [`Self::ambient_eigenbasis`]: row `a` of `rows` is `vec(sym(Uᵀ Hdot[e_a] U))`, the
    /// reduced object the dense form contracts, so no `p × p` axis matrix is needed (#1082).
    pub fn hessian_motion_from_rotated_rows(
        &self,
        rows: &Array2<f64>,
    ) -> Result<JointJeffreysHessianMotion, String> {
        let p = self.coefficient_dim();
        let m = self.reduced_dim;
        if rows.dim() != (p, m * m) {
            return Err(format!(
                "joint Jeffreys Hessian motion: rotated rows have shape {:?}, expected ({p}, {})",
                rows.dim(),
                m * m
            ));
        }
        if !self.hessian_motion_active() {
            return Ok(self.inactive_hessian_motion());
        }
        let basis = self.z_j.dot(&self.evecs);
        let reduced = rows
            .outer_iter()
            .map(|row| {
                row.to_owned()
                    .into_shape_with_order((m, m))
                    .expect("each rotated axis row holds one m x m block")
            })
            .collect();
        Ok(self.hessian_motion_from_reduced(basis, reduced))
    }

    /// The zero motion of a saturated gate and a fixed floor.
    fn inactive_hessian_motion(&self) -> JointJeffreysHessianMotion {
        let p = self.coefficient_dim();
        JointJeffreysHessianMotion {
            extra_trace_weight: Array2::zeros((p, p)),
            remainder: Array2::zeros((p, p)),
            extra_reduced_weight: Array2::zeros((self.reduced_dim, self.reduced_dim)),
        }
    }

    /// The motion from `basis = Z_J V` and the reduced axis derivatives
    /// `reduced[a] = sym(Uᵀ Hdot[e_a] U)` of an active motion.
    fn hessian_motion_from_reduced(
        &self,
        basis: Array2<f64>,
        reduced: Vec<Array2<f64>>,
    ) -> JointJeffreysHessianMotion {
        let p = self.coefficient_dim();
        let m = self.reduced_dim;
        let mut motion = self.inactive_hessian_motion();
        let gate = self.gate_weight;
        let (g1, g2) = conditioning_gate_weight_grad(self.lambda_min, self.lambda_max);
        let (g11, g12, g22) = conditioning_gate_weight_hess(self.lambda_min, self.lambda_max);
        let rate = if self.floor_in_relative_regime {
            REDUCED_INFO_RELATIVE_FLOOR
        } else {
            0.0
        };
        let mut ungated = 0.0_f64;
        let mut floor_first = 0.0_f64;
        let mut floor_second = 0.0_f64;
        let mut inverse = Array1::<f64>::zeros(m);
        let mut inverse_floor = Array1::<f64>::zeros(m);
        for i in 0..m {
            let lambda = self.evals[i];
            ungated += jeffreys_antiderivative(lambda, self.floor);
            floor_first += jeffreys_antiderivative_floor_sensitivity(lambda, self.floor);
            floor_second += jeffreys_antiderivative_floor_second_sensitivity(lambda, self.floor);
            inverse[i] = floored_inverse(lambda, self.floor);
            inverse_floor[i] = floored_inverse_floor_sensitivity(lambda, self.floor);
        }
        ungated *= 0.5;
        let (imin, imax) = (self.idx_min, self.idx_max);
        let mut q_min = Array1::<f64>::zeros(p);
        let mut q_max = Array1::<f64>::zeros(p);
        let mut floor_trace = Array1::<f64>::zeros(p);
        let mut grad_u = Array1::<f64>::zeros(p);
        let mut grad_g = Array1::<f64>::zeros(p);
        for a in 0..p {
            let pa = &reduced[a];
            q_min[a] = pa[[imin, imin]];
            q_max[a] = pa[[imax, imax]];
            let mut inverse_trace = 0.0_f64;
            let mut floor_weighted = 0.0_f64;
            for i in 0..m {
                inverse_trace += inverse[i] * pa[[i, i]];
                floor_weighted += inverse_floor[i] * pa[[i, i]];
            }
            floor_trace[a] = floor_weighted;
            grad_u[a] = 0.5 * inverse_trace + 0.5 * floor_first * rate * q_max[a];
            grad_g[a] = g1 * q_min[a] + g2 * q_max[a];
        }
        let spectral_scale = self.evals.iter().fold(1.0_f64, |acc, v| acc.max(v.abs()));
        let tie_tolerance = 64.0 * f64::EPSILON * spectral_scale;
        // `2 Σ_{j≠e} P̃_a[e,j] P̃_b[e,j] / (λ_e − λ_j)`: the first-derivative part
        // of the extreme eigenvalue's second β-derivative. At a tie the extreme
        // eigenvalue is not differentiable — the value path's first-order
        // formula shares that stratum — and the tied partner contributes nothing.
        let extreme_second_order = |extreme: usize| -> Array2<f64> {
            let mut coefficient = Array1::<f64>::zeros(m);
            for j in 0..m {
                let gap = self.evals[extreme] - self.evals[j];
                if j != extreme && gap.abs() > tie_tolerance {
                    coefficient[j] = 2.0 / gap;
                }
            }
            let mut out = Array2::<f64>::zeros((p, p));
            for a in 0..p {
                for b in a..p {
                    let mut sum = 0.0_f64;
                    for j in 0..m {
                        if coefficient[j] != 0.0 {
                            sum += coefficient[j] * reduced[a][[extreme, j]] * reduced[b][[extreme, j]];
                        }
                    }
                    out[[a, b]] = sum;
                    out[[b, a]] = sum;
                }
            }
            out
        };
        for a in 0..p {
            for b in 0..p {
                let mut value = grad_g[a] * grad_u[b]
                    + grad_u[a] * grad_g[b]
                    + ungated
                        * (g11 * q_min[a] * q_min[b]
                            + g12 * (q_min[a] * q_max[b] + q_max[a] * q_min[b])
                            + g22 * q_max[a] * q_max[b]);
                if rate != 0.0 {
                    value += gate
                        * (0.5 * rate * (floor_trace[a] * q_max[b] + floor_trace[b] * q_max[a])
                            + 0.5 * floor_second * rate * rate * q_max[a] * q_max[b]);
                }
                motion.remainder[[a, b]] = value;
            }
        }
        let min_weight = ungated * g1;
        let max_weight = ungated * g2 + 0.5 * gate * floor_first * rate;
        if min_weight != 0.0 {
            motion
                .remainder
                .scaled_add(min_weight, &extreme_second_order(imin));
            let z_min = basis.column(imin);
            for i in 0..p {
                for j in 0..p {
                    motion.extra_trace_weight[[i, j]] += min_weight * z_min[i] * z_min[j];
                }
            }
            let v_min = self.evecs.column(imin);
            for i in 0..m {
                for j in 0..m {
                    motion.extra_reduced_weight[[i, j]] += min_weight * v_min[i] * v_min[j];
                }
            }
        }
        if max_weight != 0.0 {
            motion
                .remainder
                .scaled_add(max_weight, &extreme_second_order(imax));
            let z_max = basis.column(imax);
            for i in 0..p {
                for j in 0..p {
                    motion.extra_trace_weight[[i, j]] += max_weight * z_max[i] * z_max[j];
                }
            }
            let v_max = self.evecs.column(imax);
            for i in 0..m {
                for j in 0..m {
                    motion.extra_reduced_weight[[i, j]] += max_weight * v_max[i] * v_max[j];
                }
            }
        }
        motion
    }

    fn coefficient_dim(&self) -> usize {
        self.z_j.nrows()
    }

    /// Explicit-parameter derivative `∂_s Φ` of the gated Jeffreys value from
    /// THIS prepared spectrum, given `pert_info = ∂_s H_info|_β`.
    ///
    /// `Φ = G(λ)·½ Σ_i g(λ_i)`, with `λ` the reduced spectrum of `H_id = Z_Jᵀ H_info Z_J`,
    /// `g` the floored antiderivative and `G` the conditioning gate, is differentiated
    /// along an outer parameter `s` that enters `H_info` EXPLICITLY (β held fixed).
    ///
    /// This is the VALUE companion to [`joint_jeffreys_hphi_explicit_param_derivative`]
    /// (the curvature `∂_s H_Φ`). The outer LAML cost folds `−Φ`, so its `s`-gradient
    /// needs `−∂_s Φ`; for a ρ hyperparameter `H_info` has no explicit dependence
    /// (only through β̂, handled by the mode-response envelope), but for a ψ
    /// hyperparameter that reshapes the design (matern/duchon length-scale) `H_info`
    /// depends on ψ explicitly and this term is nonzero. Omitting it left the outer
    /// ψ-gradient short by the full Firth value motion (gam#1607).
    ///
    /// The arithmetic mirrors [`joint_jeffreys_term`]'s gradient projection — the
    /// SAME reduced eigendecomposition, conditioning gate, relative floor and
    /// floor-response — applied to the reduced perturbation `Ṽ = Vᵀ Z_Jᵀ pert_info Z_J V`:
    ///   `∂_s Φ = G·½[ Σ_i d_i Ṽ_ii + (Σ_i ∂g/∂floor) · ∂_s floor ] + (∂_s G)·½ Σ_i g(λ_i)`,
    /// with `d = g'` the floored inverse and `∂_s floor = REL·Ṽ_{max,max}` in the
    /// active relative regime. Unlike the per-axis β-gradient (which treats the gate
    /// as a soft switch held fixed), the explicit-`s` motion crosses the gate band as
    /// the spectrum shifts, so the gate-derivative term is retained for exactness.
    /// Returns `0.0` when the term is gated out (`G = 0`) or the span is empty.
    ///
    /// The spectrum, gate, floor and dominant-eigenvalue indices are properties
    /// of the snapshot `(H_info, Z_J)` alone, so a caller that differentiates
    /// along many parameters prepares the plan once and calls this per
    /// direction.
    pub fn explicit_param_derivative(&self, pert_info: &Array2<f64>) -> Result<f64, String> {
        let p = self.coefficient_dim();
        if pert_info.nrows() != p || pert_info.ncols() != p {
            return Err(format!(
                "JointJeffreysPlan::explicit_param_derivative: pert_info shape {}x{} != {p}x{p}",
                pert_info.nrows(),
                pert_info.ncols()
            ));
        }
        let m = self.reduced_dim;
        if m == 0 {
            return Ok(0.0);
        }
        let (gate_grad_min, gate_grad_max) =
            conditioning_gate_weight_grad(self.lambda_min, self.lambda_max);
        if self.gate_weight == 0.0 && gate_grad_min == 0.0 && gate_grad_max == 0.0 {
            return Ok(0.0);
        }
        // Reduced perturbation Ṽ = Vᵀ (Z_Jᵀ pert_info Z_J) V.
        let dz = pert_info.dot(&self.z_j);
        let d_red = self.z_j.t().dot(&dz);
        let a_pert = self.evecs.t().dot(&d_red).dot(&self.evecs);
        let floor_rate = if self.floor_in_relative_regime {
            REDUCED_INFO_RELATIVE_FLOOR * a_pert[[self.idx_max, self.idx_max]]
        } else {
            0.0
        };
        let gated_spectrum_term =
            gated_spectral_rate(&self.evals, self.floor, self.gate_weight, &a_pert, floor_rate);
        // Gate-motion term `(∂_s G)·½ Σ_i g(λ_i)`, with `∂_s G = G'_min·Ṽ_{min,min} + G'_max·Ṽ_{max,max}`.
        let phi_ungated = 0.5
            * self
                .evals
                .iter()
                .map(|&lam| jeffreys_antiderivative(lam, self.floor))
                .sum::<f64>();
        let gate_dot = gate_grad_min * a_pert[[self.idx_min, self.idx_min]]
            + gate_grad_max * a_pert[[self.idx_max, self.idx_max]];
        Ok(gated_spectrum_term + gate_dot * phi_ungated)
    }

    /// Prepare the exact ambient trace weights for
    /// `∂_β(∂_s Φ)` from one explicit information perturbation
    /// `P = ∂_s H_info|_β`.
    ///
    /// This differentiates the complete spectral scalar
    ///
    /// ```text
    /// Φ(H) = G(λ_min, λ_max) · ½ Σ_i g(λ_i, floor),
    /// floor = max(REL · λ_max, ABS),
    /// ```
    ///
    /// rather than differentiating the floored inverse while holding `floor`
    /// fixed.  It therefore contains `g_{λ,floor}`, `g_{floor,floor}`, gate
    /// gradient, and gate Hessian channels.
    ///
    /// The Hessian of this C¹ spectral function is defined only on a fixed C²
    /// stratum: the reduced spectrum must be simple, no eigenvalue may sit on an
    /// antiderivative branch knot, and the floor, cap, and gate policies must be
    /// off their ramp/max branch boundaries.  Those are real model-stratum
    /// boundaries, not numerical singularities, so this method fails closed
    /// instead of selecting an arbitrary second derivative there.
    pub fn explicit_param_mixed_trace_weights(
        &self,
        explicit_information_derivative: &Array2<f64>,
    ) -> Result<JointJeffreysExplicitMixedTraceWeights, String> {
        let p = self.coefficient_dim();
        if explicit_information_derivative.dim() != (p, p) {
            return Err(format!(
                "joint Jeffreys explicit mixed trace weights: perturbation shape {:?} != ({p}, {p})",
                explicit_information_derivative.dim()
            ));
        }
        let m = self.reduced_dim;
        if m == 0 {
            return Ok(JointJeffreysExplicitMixedTraceWeights {
                beta_information: Array2::zeros((p, p)),
                mixed_information: Array2::zeros((p, p)),
            });
        }

        let spectral_scale = self
            .evals
            .iter()
            .map(|value| value.abs())
            .fold(1.0_f64, f64::max);
        let branch_tol = 64.0 * f64::EPSILON * spectral_scale;

        // The cubic ramps are C¹ rather than C² at their endpoints, and
        // `max(w_abs, w_rel)` is not even C¹ where two moving interior branches
        // tie.  These policy strata are just as real as an eigenvalue/floor
        // branch knot, so reject them before the inactive-gate fast path.
        for knot in [CONDITIONING_GATE_ABSOLUTE, CONDITIONING_GATE_ABSOLUTE_CLEAR] {
            if (self.lambda_min - knot).abs() <= branch_tol {
                return Err(format!(
                    "joint Jeffreys explicit mixed trace weights reached an absolute-gate stratum at λ_min={:e}, knot={knot:e}, tolerance={branch_tol:e}",
                    self.lambda_min
                ));
            }
        }
        // The floor-collapse factor ramps on `REDUCED_INFO_RELATIVE_FLOOR·λ_max` over the
        // same knots, so `λ_max` at `knot / REDUCED_INFO_RELATIVE_FLOOR` is a stratum too
        // (gam#2765).
        for knot in [CONDITIONING_GATE_ABSOLUTE, CONDITIONING_GATE_ABSOLUTE_CLEAR] {
            let lambda_max_knot = knot / REDUCED_INFO_RELATIVE_FLOOR;
            if (self.lambda_max - lambda_max_knot).abs() <= branch_tol {
                return Err(format!(
                    "joint Jeffreys explicit mixed trace weights reached a floor-collapse stratum at λ_max={:e}, knot={lambda_max_knot:e}, tolerance={branch_tol:e}",
                    self.lambda_max
                ));
            }
        }
        if self.lambda_max > 0.0 && self.lambda_min.is_finite() {
            for ratio_knot in [CONDITIONING_GATE_RELATIVE, CONDITIONING_GATE_RELATIVE_CLEAR] {
                let signed_distance = self.lambda_min - ratio_knot * self.lambda_max;
                if signed_distance.abs() <= branch_tol {
                    return Err(format!(
                        "joint Jeffreys explicit mixed trace weights reached a relative-gate stratum: λ_min-({ratio_knot:e})·λ_max={signed_distance:e}, tolerance={branch_tol:e}"
                    ));
                }
            }
            let ((weight_absolute, ..), (weight_relative, ..)) =
                conditioning_sub_weight_derivatives(self.lambda_min, self.lambda_max);
            if weight_absolute > 0.0
                && weight_absolute < 1.0
                && (weight_absolute - weight_relative).abs() <= 64.0 * f64::EPSILON
            {
                return Err(format!(
                    "joint Jeffreys explicit mixed trace weights reached the max-gate branch stratum: w_abs={weight_absolute:e}, w_rel={weight_relative:e}"
                ));
            }
        }
        if self.gate_weight == 0.0 {
            // The conditioning gate is locally constant on its inactive
            // plateau, so the value, gradient, and Hessian are exactly zero.
            // Return that exact artifact before inspecting any floor/cap or
            // spectral stratum: those policies are immaterial to an absent
            // term. Gate boundaries themselves were checked above because the
            // zero plateau is not a C2 neighborhood at those points.
            return Ok(JointJeffreysExplicitMixedTraceWeights {
                beta_information: Array2::zeros((p, p)),
                mixed_information: Array2::zeros((p, p)),
            });
        }

        let cap_policy_tol =
            64.0 * f64::EPSILON * self.floor.abs().max(CONDITIONING_GATE_ABSOLUTE_CLEAR);
        if (self.floor - CONDITIONING_GATE_ABSOLUTE_CLEAR).abs() <= cap_policy_tol {
            return Err(format!(
                "joint Jeffreys explicit mixed trace weights reached the cap-policy stratum: floor={:e}, gate cap={:e}, tolerance={cap_policy_tol:e}",
                self.floor, CONDITIONING_GATE_ABSOLUTE_CLEAR
            ));
        }

        // `λ = 0` is no stratum: the bottom saturation joins the plateau C⁴ (gam#2982).
        let cap = jeffreys_cap(self.floor);
        for (index, &lambda) in self.evals.iter().enumerate() {
            if (lambda - self.floor).abs() <= branch_tol
                || (lambda - cap).abs() <= branch_tol
            {
                return Err(format!(
                    "joint Jeffreys explicit mixed trace weights reached a non-C2 antiderivative stratum at λ[{index}]={lambda:e} (floor={:e}, cap={cap:e}, tolerance={branch_tol:e})",
                    self.floor
                ));
            }
        }
        let relative_floor = REDUCED_INFO_RELATIVE_FLOOR * self.lambda_max;
        let floor_knot_tol =
            64.0 * f64::EPSILON * relative_floor.abs().max(REDUCED_INFO_ABSOLUTE_FLOOR);
        if (relative_floor - REDUCED_INFO_ABSOLUTE_FLOOR).abs() <= floor_knot_tol {
            return Err(format!(
                "joint Jeffreys explicit mixed trace weights reached the relative/absolute floor stratum: REL·λ_max={relative_floor:e}, ABS={:e}",
                REDUCED_INFO_ABSOLUTE_FLOOR
            ));
        }

        // Reduce and rotate the explicit perturbation into the authoritative
        // eigenbasis.  Symmetrization matches the information value path and
        // removes irrelevant antisymmetric round-off before spectral calculus.
        let pz = explicit_information_derivative.dot(&self.z_j);
        let p_reduced_raw = self.z_j.t().dot(&pz);
        let mut p_reduced = p_reduced_raw;
        symmetrize_contiguous(&mut p_reduced);
        let p_eigen = self.evecs.t().dot(&p_reduced).dot(&self.evecs);

        let floor_rate = if self.floor_in_relative_regime {
            REDUCED_INFO_RELATIVE_FLOOR
        } else {
            0.0
        };
        let mut value_ungated = 0.0_f64;
        let mut floor_first_sum = 0.0_f64;
        let mut floor_second_sum = 0.0_f64;
        let mut d = Array1::<f64>::zeros(m);
        let mut d_lambda = Array1::<f64>::zeros(m);
        let mut d_floor = Array1::<f64>::zeros(m);
        for i in 0..m {
            let lambda = self.evals[i];
            value_ungated += jeffreys_antiderivative(lambda, self.floor);
            floor_first_sum += jeffreys_antiderivative_floor_sensitivity(lambda, self.floor);
            floor_second_sum +=
                jeffreys_antiderivative_floor_second_sensitivity(lambda, self.floor);
            d[i] = floored_inverse(lambda, self.floor);
            d_lambda[i] = floored_inverse_prime(lambda, self.floor);
            d_floor[i] = floored_inverse_floor_sensitivity(lambda, self.floor);
        }
        value_ungated *= 0.5;

        // `u = ∇_λ U` and `u_hessian = ∇²_λ U`, including the motion of
        // `floor = REL·λ_max` on the relative-floor branch.
        let mut u = d.mapv(|value| 0.5 * value);
        u.as_slice_mut()
            .expect("Jeffreys eigenvalue gradient is contiguous")[self.idx_max] +=
            0.5 * floor_rate * floor_first_sum;
        let mut u_hessian = Array2::<f64>::zeros((m, m));
        let d_lambda_values = d_lambda
            .as_slice()
            .expect("inverse eigenvalue derivatives are contiguous");
        let d_floor_values = d_floor
            .as_slice()
            .expect("inverse floor derivatives are contiguous");
        let u_hessian_values = u_hessian
            .as_slice_mut()
            .expect("Jeffreys eigenvalue Hessian is contiguous");
        for i in 0..m {
            for j in 0..m {
                let mut value = if i == j { d_lambda_values[i] } else { 0.0 };
                if j == self.idx_max {
                    value += floor_rate * d_floor_values[i];
                }
                if i == self.idx_max {
                    value += floor_rate * d_floor_values[j];
                }
                if i == self.idx_max && j == self.idx_max {
                    value += floor_rate * floor_rate * floor_second_sum;
                }
                u_hessian_values[i * m + j] = 0.5 * value;
            }
        }

        let (gate_grad_min, gate_grad_max) =
            conditioning_gate_weight_grad(self.lambda_min, self.lambda_max);
        let (gate_hess_min_min, gate_hess_min_max, gate_hess_max_max) =
            conditioning_gate_weight_hess(self.lambda_min, self.lambda_max);
        let mut gate_gradient = Array1::<f64>::zeros(m);
        {
            let gate_gradient_values = gate_gradient
                .as_slice_mut()
                .expect("gate gradient is contiguous");
            gate_gradient_values[self.idx_min] += gate_grad_min;
            gate_gradient_values[self.idx_max] += gate_grad_max;
        }
        let mut gate_hessian = Array2::<f64>::zeros((m, m));
        {
            let gate_hessian_values = gate_hessian
                .as_slice_mut()
                .expect("gate Hessian is contiguous");
            gate_hessian_values[self.idx_min * m + self.idx_min] += gate_hess_min_min;
            gate_hessian_values[self.idx_min * m + self.idx_max] += gate_hess_min_max;
            gate_hessian_values[self.idx_max * m + self.idx_min] += gate_hess_min_max;
            gate_hessian_values[self.idx_max * m + self.idx_max] += gate_hess_max_max;
        }

        // Eigenvalue gradient `b` and Hessian `L` of the complete scalar
        // `Φ = G·U`.
        let mut b = Array1::<f64>::zeros(m);
        let mut l = Array2::<f64>::zeros((m, m));
        let u_values = u
            .as_slice()
            .expect("Jeffreys eigenvalue gradient is contiguous");
        let u_hessian_values = u_hessian
            .as_slice()
            .expect("Jeffreys eigenvalue Hessian is contiguous");
        let gate_gradient_values = gate_gradient
            .as_slice()
            .expect("gate gradient is contiguous");
        let gate_hessian_values = gate_hessian.as_slice().expect("gate Hessian is contiguous");
        let b_values = b
            .as_slice_mut()
            .expect("gated Jeffreys eigenvalue gradient is contiguous");
        let l_values = l
            .as_slice_mut()
            .expect("gated Jeffreys eigenvalue Hessian is contiguous");
        for i in 0..m {
            b_values[i] = self.gate_weight * u_values[i] + value_ungated * gate_gradient_values[i];
            for j in 0..m {
                let index = i * m + j;
                l_values[index] = self.gate_weight * u_hessian_values[index]
                    + gate_gradient_values[i] * u_values[j]
                    + u_values[i] * gate_gradient_values[j]
                    + value_ungated * gate_hessian_values[index];
            }
        }

        // Fréchet derivative of the spectral gradient along P.  Diagonal
        // entries use the eigenvalue Hessian; off-diagonal entries are the
        // exact divided differences of the complete eigen-gradient `b`, which
        // also carries eigenvector motion of the λ_max floor projector and the
        // min/max gate projectors.
        let mut a_eigen = Array2::<f64>::zeros((m, m));
        let l_values = l
            .as_slice()
            .expect("gated Jeffreys eigenvalue Hessian is contiguous");
        let p_eigen_values = p_eigen
            .as_slice()
            .expect("rotated explicit perturbation is contiguous");
        let a_eigen_values = a_eigen
            .as_slice_mut()
            .expect("Jeffreys Fréchet derivative is contiguous");
        let extreme_active = |i| {
            (i == self.idx_min && (gate_grad_min != 0.0 || gate_hess_min_min != 0.0 || gate_hess_min_max != 0.0))
                || (i == self.idx_max && (gate_grad_max != 0.0 || gate_hess_max_max != 0.0 || gate_hess_min_max != 0.0
                    || (floor_rate != 0.0 && (floor_first_sum != 0.0 || floor_second_sum != 0.0))))
        };
        let extra_gradient = |i| {
            value_ungated * gate_gradient_values[i]
                + if i == self.idx_max { 0.5 * self.gate_weight * floor_rate * floor_first_sum } else { 0.0 }
        };
        for i in 0..m {
            a_eigen_values[i * m + i] = (0..m)
                .map(|j| l_values[i * m + j] * p_eigen_values[j * m + j])
                .sum();
            for j in (i + 1)..m {
                let gap = self.evals[i] - self.evals[j];
                let active = extreme_active(i) || extreme_active(j);
                if active && gap.abs() <= 16.0 * f64::EPSILON * self.evals[i].abs().max(self.evals[j].abs()) {
                    return Err("joint Jeffreys explicit mixed trace weights require a simple active extreme eigenvalue".into());
                }
                // The ordinary spectral part has an exact rational divided
                // difference, including at repeated interior eigenvalues.
                // Only active gate/floor projectors require an eigengap.
                let mut ratio = 0.5 * self.gate_weight
                    * mixed::inverse_difference(&[self.evals[i], self.evals[j]], self.floor, 0);
                if active { ratio += (extra_gradient(i) - extra_gradient(j)) / gap; }
                let value = ratio * p_eigen_values[i * m + j];
                a_eigen_values[i * m + j] = value;
                a_eigen_values[j * m + i] = value;
            }
        }
        let b_eigen = Array2::from_diag(&b);
        let ambient_basis = self.z_j.dot(&self.evecs);
        let mut beta_information = ambient_basis.dot(&a_eigen).dot(&ambient_basis.t());
        let mut mixed_information = ambient_basis.dot(&b_eigen).dot(&ambient_basis.t());
        symmetrize_contiguous(&mut beta_information);
        symmetrize_contiguous(&mut mixed_information);
        if beta_information.iter().any(|value| !value.is_finite())
            || mixed_information.iter().any(|value| !value.is_finite())
        {
            return Err(
                "joint Jeffreys explicit mixed trace weights produced non-finite ambient weights"
                    .to_string(),
            );
        }
        Ok(JointJeffreysExplicitMixedTraceWeights {
            beta_information,
            mixed_information,
        })
    }
}

/// Tier-B Jeffreys term on the joint under-identified span, computed directly
/// from the coupled joint Hessian `H` (NOT from a single-eta
/// `FirthDenseOperator`). This is the path BMS / survival-marginal-slope /
/// location-scale GAMLSS take: their working curvature block IS the Fisher
/// information at the working point, so the Jeffreys penalty is
/// `Phi_J = 1/2 log|Z_J^T H Z_J|` on the under-identified span `Z_J`.
///
/// Returns `(phi, grad, hphi)`:
///   * `phi`   = `1/2 log|H_id|`, the objective contribution (`H_id = Z_J^T H Z_J`).
///   * `grad`  = the `p`-vector `dPhi/dbeta`, with `grad[k] = 1/2 tr(H_id^{-1} Z_J^T Hdot[e_k] Z_J)`.
///   * `hphi`  = the `p x p` symmetric curvature contribution to the penalized
///               Hessian, the leading Gauss-Newton term
///               `1/2 sum over reduced pairs`. We use the positive-semidefinite
///               Gauss-Newton surrogate `H_Phi = 1/2 * J^T H_id^{-1} J` built
///               from the reduced gradient sensitivities, which supplies the
///               correct O(n) automatic curvature that bounds a near-separating
///               direction to O(1) while keeping `H_pen + H_Phi` SPD.
///
/// `hessian_dir` is a closure returning `Hdot[d] = d/d eps H(beta + eps d)|_0`
/// for a full coefficient-space direction `d` (the exact joint-Hessian
/// directional derivative the inner Newton already exposes). `Z_J` is the
/// `p x m` joint under-identified basis (block-diagonal stack of per-block
/// `Z_J`). When `m == 0` this returns a zero term.
pub fn joint_jeffreys_term<DirFn>(
    h_joint: ArrayView2<'_, f64>,
    z_j: ArrayView2<'_, f64>,
    hessian_dir: DirFn,
) -> Result<(f64, Array1<f64>, Array2<f64>), String>
where
    DirFn: Fn(&Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
{
    let p = h_joint.nrows();
    joint_jeffreys_term_batched(h_joint, z_j, None, || {
        use rayon::iter::{IntoParallelIterator, ParallelIterator};
        let results: Vec<Result<Option<Array2<f64>>, String>> = (0..p)
            .into_par_iter()
            .map(|k| {
                let mut axis = Array1::<f64>::zeros(p);
                axis[k] = 1.0;
                gam_problem::with_nested_parallel(|| hessian_dir(&axis))
            })
            .collect();
        let mut hdots = Vec::with_capacity(p);
        for hdot in results {
            match hdot? {
                Some(hdot) => hdots.push(hdot),
                None => return Ok(None),
            }
        }
        Ok(Some(hdots))
    })
    .map(JointJeffreysTerm::into_triple)
}

/// Batched joint-Jeffreys evaluation with a lazy all-axes derivative provider.
///
/// `hessian_axes` is invoked exactly once when the prepared conditioning gate is
/// active and never when it is inactive.  The same [`JointJeffreysPlan`] supplies
/// the value, gradient, curvature and score rounding band, so the optimization cannot
/// accidentally gate one information matrix and differentiate another. `assembly_band`
/// is the family's entrywise bound on the rounding `h_joint` carries
/// ([`JointJeffreysPlan::prepare_with_assembly_band`]).
pub fn joint_jeffreys_term_batched<AxesFn>(
    h_joint: ArrayView2<'_, f64>,
    z_j: ArrayView2<'_, f64>,
    assembly_band: Option<ArrayView2<'_, f64>>,
    hessian_axes: AxesFn,
) -> Result<JointJeffreysTerm, String>
where
    AxesFn: FnOnce() -> Result<Option<Vec<Array2<f64>>>, String>,
{
    let plan = JointJeffreysPlan::prepare_with_assembly_band(h_joint, z_j, assembly_band)?;
    joint_jeffreys_term_from_plan(plan, hessian_axes)
}

fn joint_jeffreys_term_from_plan<AxesFn>(
    plan: JointJeffreysPlan,
    hessian_axes: AxesFn,
) -> Result<JointJeffreysTerm, String>
where
    AxesFn: FnOnce() -> Result<Option<Vec<Array2<f64>>>, String>,
{
    joint_jeffreys_term_from_reduced_axes(plan, |z_j, evecs| {
        reduce_dense_jeffreys_axes(z_j, evecs, hessian_axes)
    })
}

/// [`joint_jeffreys_term_batched`] from a provider of the axes already rotated into the
/// plan's eigenbasis `U = Z_J V`: row `k` of `rotated_axes(U)` is `vec(sym(Uᵀ Hdot[e_k] U))`,
/// so no `p × p` axis matrix is formed (#1082). When the provider declines, `hessian_axes`
/// supplies the dense batch and the term is exactly [`joint_jeffreys_term_batched`]'s.
pub fn joint_jeffreys_term_batched_rotated<RotatedFn, AxesFn>(
    h_joint: ArrayView2<'_, f64>,
    z_j: ArrayView2<'_, f64>,
    assembly_band: Option<ArrayView2<'_, f64>>,
    rotated_axes: RotatedFn,
    hessian_axes: AxesFn,
) -> Result<JointJeffreysTerm, String>
where
    RotatedFn: FnOnce(ArrayView2<'_, f64>) -> Result<Option<Array2<f64>>, String>,
    AxesFn: FnOnce() -> Result<Option<Vec<Array2<f64>>>, String>,
{
    let plan = JointJeffreysPlan::prepare_with_assembly_band(h_joint, z_j, assembly_band)?;
    joint_jeffreys_term_from_reduced_axes(plan, |z_j, evecs| {
        let p = z_j.nrows();
        let m = evecs.ncols();
        let basis = z_j.dot(evecs);
        let Some(rows) = rotated_axes(basis.view())? else {
            return reduce_dense_jeffreys_axes(z_j, evecs, hessian_axes);
        };
        if rows.dim() != (p, m * m) {
            return Err(format!(
                "joint_jeffreys_term: rotated axis rows have shape {:?}, expected ({p}, {})",
                rows.dim(),
                m * m
            ));
        }
        Ok(Some(
            rows.outer_iter()
                .map(|row| {
                    row.to_owned()
                        .into_shape_with_order((m, m))
                        .expect("each rotated axis row holds one m x m block")
                })
                .collect(),
        ))
    })
}

/// `Ṽ_k = Vᵀ (Z_Jᵀ Hdot[e_k] Z_J) V` for every canonical axis from the dense batch, or
/// `None` when the family does not expose the exact derivative.
fn reduce_dense_jeffreys_axes<AxesFn>(
    z_j: &Array2<f64>,
    evecs: &Array2<f64>,
    hessian_axes: AxesFn,
) -> Result<Option<Vec<Array2<f64>>>, String>
where
    AxesFn: FnOnce() -> Result<Option<Vec<Array2<f64>>>, String>,
{
    let p = z_j.nrows();
    let hdots = match hessian_axes()? {
        Some(hdots) => hdots,
        None => return Ok(None),
    };
    if hdots.len() != p {
        return Err(format!(
            "joint_jeffreys_term: got {} canonical Hdot matrices, expected {p}",
            hdots.len()
        ));
    }
    for hdot in &hdots {
        if hdot.nrows() != p || hdot.ncols() != p {
            return Err(format!(
                "joint_jeffreys_term: Hdot shape {}x{} != {p}x{p}",
                hdot.nrows(),
                hdot.ncols()
            ));
        }
    }
    // Reduced derivative D_k = Z_J^T Hdot Z_J (m x m), rotated into the
    // eigenbasis: Ṽ_k = Vᵀ D_k V.
    Ok(Some(
        hdots
            .into_iter()
            .map(|hdot| {
                let hdz = hdot.dot(z_j);
                let d_k = z_j.t().dot(&hdz);
                evecs.t().dot(&d_k).dot(evecs)
            })
            .collect(),
    ))
}

/// The Jeffreys term from the plan and the reduced axis derivatives `Ṽ_k` that
/// `reduced_axes(Z_J, V)` supplies. `None` degenerates to `(phi, 0, 0)` with a zero band.
///
/// SCORE ROUNDING BAND (#3345). With `Ψ` the divided differences of the floored inverse
/// `d = g'` on the spectrum, the gate-frozen score is `∇Φ_k = ½·G·tr(K·D_k)` and the
/// Fréchet derivative of `K = V·diag(d)·Vᵀ` along a perturbation `E` of `H_id` is
/// `V·(Ψ ∘ VᵀEV)·Vᵀ`, so to first order
///
/// ```text
/// δ∇Φ_k = ½·G · Σ_ij Ψ_ij · (VᵀEV)_ij · (Ṽ_k)_ij.
/// ```
///
/// The computed spectrum is exact for some `H_id + E` with `‖E‖₂ ≤ b`
/// ([`JointJeffreysPlan::information_rounding_band`]), and every entry of `VᵀEV` is at
/// most `‖E‖₂`, so
///
/// ```text
/// |δ∇Φ_k| ≤ ½·|G|·b · Σ_ij |Ψ_ij|·|(Ṽ_k)_ij|.
/// ```
///
/// That is the score's rounding the certificates charge beside the likelihood and penalty
/// bands. The gate and floor motion terms are `O(b)` multiples of the ungated value's
/// rounding and are not charged; the axis derivatives' own formation `D_k` is not either.
fn joint_jeffreys_term_from_reduced_axes<ReducedFn>(
    plan: JointJeffreysPlan,
    reduced_axes: ReducedFn,
) -> Result<JointJeffreysTerm, String>
where
    ReducedFn: FnOnce(&Array2<f64>, &Array2<f64>) -> Result<Option<Vec<Array2<f64>>>, String>,
{
    let p = plan.coefficient_dim();
    if !plan.is_active() {
        return Ok(JointJeffreysTerm::flat(0.0, p));
    }
    let phi = plan.value();
    let m = plan.reduced_dim;
    let z_j = plan.z_j;
    let evals = plan.evals;
    let evecs = plan.evecs;
    let lambda_min = plan.lambda_min;
    let lambda_max = plan.lambda_max;
    let gate_weight = plan.gate_weight;
    let floor = plan.floor;
    let floor_in_relative_regime = plan.floor_in_relative_regime;
    let idx_min_gate = plan.idx_min;
    let idx_max_gate = plan.idx_max;
    let information_rounding_band = plan.information_rounding_band;

    // FULL-SPAN ROBUSTNESS. With the Jeffreys span equal to the FULL identifiable
    // coefficient space, `H_id` is the (reduced) observed information over every
    // direction. For non-canonical links (e.g. probit) the observed information
    // need NOT be PSD away from the mode, so a plain Cholesky would fail at
    // off-mode trial points and reject every outer seed. The Jeffreys prior is
    // `Φ = ½ log det I(β)` with `I` the EXPECTED (PSD) Fisher information; we
    // realise that here through the symmetric eigendecomposition, flooring each
    // eigenvalue at a tiny absolute ridge so `Φ` is the log-volume of the
    // POSITIVE curvature and the reduced inverse is the floored (pseudo-)inverse.
    // On an identified direction the data's O(n) curvature dwarfs the floor, so
    // the value, gradient and curvature are the exact Jeffreys quantities there;
    // a genuinely separating direction has near-zero curvature, where the floor
    // simply keeps `Φ` finite while the `H_Φ` curvature below grows to bound it.
    // CONDITIONING GATE ("no cost on easy fits"). The eigendecomposition we just
    // computed gives the full reduced spectrum; the worst-conditioned direction
    // is `λ_min`. We skip the term (zero value, gradient and curvature) only when
    // the reduced information is well-conditioned BOTH relatively
    // (`λ_min/λ_max ≥ CONDITIONING_GATE_RELATIVE`) AND absolutely
    // (`λ_min ≥ CONDITIONING_GATE_ABSOLUTE`, the `n`-aware criterion): every
    // direction is then identified by the data at `O(n)` strength, the
    // self-limiting Jeffreys term is negligible, and a clean/well-conditioned fit
    // stays byte-identical to the un-penalized inner Newton. If EITHER gate
    // reports under-identification — including an absolutely-near-separating
    // direction at small `n` that the scale-free relative ratio alone would miss
    // — we fall through to the floored log-det term below, the `O(1)`-bounding
    // curvature this machinery exists to supply.
    // Conditioning-gate mode motion (gam#1821). `Φ = G·U` with `G =
    // conditioning_gate_weight(λ_min(β), λ_max(β))`. Because `λ_min, λ_max` move
    // with β through the inner mode, the β-gradient of `Φ` is
    //   ∂Φ/∂β_k = G·∂U/∂β_k + (∂G/∂β_k)·U,
    // with `∂G/∂β_k = G'_min·(Ṽ_k)_{min,min} + G'_max·(Ṽ_k)_{max,max}`.
    // `gated_spectral_rate` supplies the first (gate-frozen) term; the gate-motion term
    // `(∂G/∂β_k)·U` is added below. Dropping it left the inner joint-Newton
    // certifying stationarity of a DIFFERENT objective than the gate-aware value
    // the outer LAML folds, so β̂ settled off the gated-Φ mode whenever the gate
    // sat in its smooth transition band — breaking the outer envelope identity
    // and biasing smoothing selection (the residual over-smoothing on Firth
    // custom-family fits, e.g. multinomial smooth-by-factor). This mirrors the
    // gate-aware explicit-parameter derivative `JointJeffreysPlan::explicit_param_derivative`
    // and the floor-response fix already applied to the eigenvalue drift.
    let (gate_grad_min, gate_grad_max) = conditioning_gate_weight_grad(lambda_min, lambda_max);
    let gate_motion_active = gate_grad_min != 0.0 || gate_grad_max != 0.0;
    // Absolute floor relative to the dominant identified curvature: negligible on
    // identified directions (O(n)), positive on separating ones.
    // FLOOR β-DEPENDENCE (root cause of gam#826 / the below-floor value↔gradient
    // mismatch). The regularization floor is `max(REL·λ_max, ABS)`; in the active
    // RELATIVE regime it scales with `λ_max(β)`, which is itself a function of β.
    // The below-floor antiderivative is `g(λ; floor) = λ/floor + ln(floor) − 1`, so
    // for a below-floor eigenvalue the TOTAL derivative `dΦ/dβ_k` carries, beyond
    // the eigenvalue term `(1/floor) ∂λ/∂β_k`, the floor-response term
    //   `∂g/∂floor · ∂floor/∂β_k = (1/floor − λ/floor²) · ∂floor/∂β_k`.
    // The earlier gradient differentiated only the eigenvalue and treated the floor
    // as constant, so on any fit with an eigenvalue parked below the floor the
    // analytic gradient did not equal `d/dβ Φ` — the inner joint-Newton KKT residual
    // could not reach zero (a contributor to the coupled location-scale
    // non-convergence). We restore the exact pair below by adding the floor-response
    // term, using `∂λ_max/∂β_k = v_maxᵀ D_k v_max` (first-order eigenvalue
    // perturbation; `D_k = Z_Jᵀ Hdot[e_k] Z_J` is already formed in the gradient
    // loop). When the floor is in the ABSOLUTE regime (`REL·λ_max ≤ ABS`, including
    // a non-positive `λ_max`) the floor is β-independent, so the term is exactly
    // zero and nothing is added — preserving the PSD-fit and indefinite fast paths
    // byte-for-byte. The eigenvalue-perturbation formula is exact only at a SIMPLE
    // dominant eigenvalue; a tied `λ_max` is a measure-zero kink the smooth-gate
    // band keeps away from (and the floor-response term is itself O(λ/floor)-tiny
    // there), so no special-casing is warranted.
    // Index of the dominant eigenvalue `λ_max` (the one the relative floor
    // tracks), needed for `∂λ_max/∂β_k = v_maxᵀ D_k v_max = (Ṽ_k)_mm`. Only
    // consulted in the relative regime.
    let lambda_max_idx: Option<usize> = if floor_in_relative_regime {
        Some(idx_max_gate)
    } else {
        None
    };
    // Gradient: grad[k] = ½ tr(K · Z_Jᵀ Hdot[e_k] Z_J) = ½ Σ_i d_i (Ṽ_k)_ii with
    // Ṽ_k = Vᵀ D_k V the reduced derivative rotated into the eigenbasis. For the
    // inner-Newton dense path the Hessian is beta-dependent through the working
    // weights only along coefficient directions; we evaluate Hdot per canonical
    // coefficient axis.
    let mut grad = Array1::<f64>::zeros(p);
    // PARALLEL DIRECTIONAL DERIVATIVES. Each canonical axis `e_k` requires one
    // FULL-DATA directional-derivative pass `Hdot[e_k]` (the n-row inner-Newton
    // exact derivative) — the dominant cost (e.g. ~1.5 s × p=35 ≈ 55 s serial on
    // a biobank fit, deterministic on the cycle where the conditioning gate
    // arms). The p passes are fully independent pure evaluations of
    // `(family, states, e_k)`, so we fan them across the Rayon pool here. The
    // `Sync` bound on `DirFn` makes the evaluator safe to call concurrently;
    // combined with the nested-BLAS guard each pass runs single-threaded faer,
    // so the directions fan across cores with no rayon×BLAS oversubscription.
    //
    // The cheap per-k reduction (D_k = ZᵀHdotZ rotation and atom input writes)
    // stays SERIAL below over the index-ordered results, so the outputs are
    // bit-identical to the original `for k in 0..p` loop. Early-return
    // semantics are preserved exactly: if ANY axis yields `Ok(None)` the family
    // does not expose the exact derivative and the whole term degenerates to
    // `(gate_weight·phi, 0, 0)` (matching the serial first-None behaviour); any
    // `Err` propagates.
    let reduced = match reduced_axes(&z_j, &evecs)? {
        Some(reduced) => reduced,
        None => return Ok(JointJeffreysTerm::flat(phi, p)),
    };
    if reduced.len() != p || reduced.iter().any(|a_k| a_k.dim() != (m, m)) {
        return Err(format!(
            "joint_jeffreys_term: got {} reduced axis derivatives, expected {p} of shape {m}x{m}",
            reduced.len()
        ));
    }
    // Score rounding band (see the doc above): `½·|G|·b · Σ_ij |Ψ_ij|·|(Ṽ_k)_ij|`.
    let psi = floored_inverse_divided_differences(&evals, floor);
    let band_scale = 0.5 * gate_weight.abs() * information_rounding_band;
    let mut score_rounding_band = Array1::<f64>::zeros(p);
    // Ungated Jeffreys log-volume `U = ½ Σ_i g(λ_i; floor)` (the value without the
    // gate factor), the multiplier on the gate-motion term `(∂G/∂β_k)·U`.
    let phi_ungated = gated_spectral_sum(&evals, floor, 1.0);
    for (k, a_k) in reduced.iter().enumerate() {
        score_rounding_band[k] = band_scale
            * psi
                .iter()
                .zip(a_k.iter())
                .map(|(&psi, &axis)| (psi * axis).abs())
                .sum::<f64>();
        // FLOOR-RESPONSE term (see the `floor` block above): `v_maxᵀ D_k v_max`
        // moves the relative floor.
        let floor_rate = lambda_max_idx.map_or(0.0, |idx_max| {
            REDUCED_INFO_RELATIVE_FLOOR * a_k[[idx_max, idx_max]]
        });
        grad[k] = gated_spectral_rate(&evals, floor, gate_weight, a_k, floor_rate);
        if gate_motion_active {
            // ∂G/∂β_k = G'_min·(Ṽ_k)_{min,min} + G'_max·(Ṽ_k)_{max,max}, the
            // first-order eigenvalue-perturbation motion of the gate arguments.
            grad[k] += (gate_grad_min * a_k[[idx_min_gate, idx_min_gate]]
                + gate_grad_max * a_k[[idx_max_gate, idx_max_gate]])
                * phi_ungated;
        }
    }
    // EXACT Jeffreys curvature on the floored spectrum (gam#979). The penalized
    // objective is `−ℓ + ½βᵀSβ − Φ`, so the Newton system needs `−∇²Φ`. By the
    // Daleckii–Krein formula (first-order eigen-perturbation), with
    // `Ṽ_k = Vᵀ D_k V` and `Ψ` the divided differences of `d = g'`:
    //   ∇²Φ[a,b] = ½ Σ_ij Ψ_ij (Ṽ_a)_ij (Ṽ_b)_ij + ½ tr(K D_ab),
    // and `divided_difference_curvature` keeps everything except
    // the second-directional-Hessian term `½ tr(K D_ab)` (a genuinely
    // separating direction's `D_ab` carries its vanishing curvature factor, so
    // that remainder is O(1) exactly where the term arms — the trust region owns
    // it). So
    //   H_Φ[a,b] = −½ Σ_ij Ψ_ij (Ṽ_a)_ij (Ṽ_b)_ij,
    // assembled as one BLAS-3 GEMM over the drifts' rows. On an unfloored
    // PSD spectrum `Ψ_ij = −1/(λ_i λ_j)` and this is the classic PSD log-det
    // Gauss-Newton curvature `½ tr(K D_a K D_b)`.
    //
    // WHY NOT THE vec-GRAM `½⟨vec(K D_a), vec(K D_b)⟩` (the previous surrogate):
    // that object is `½ tr(D_a K² D_b)` — a `K²`-weighted Gram that puts
    // `1/floor² ≈ 1e20` PHANTOM curvature on every floored↔floored eigenpair,
    // whose true curvature (divided difference of two equal `1/floor` slopes)
    // is ZERO. The inner joint-Newton step along any Firth-active direction was
    // shrunk by up to twenty orders of magnitude while the rhs carried the
    // exact `∇Φ`, degrading Newton to a frozen/linear crawl — the gam#979
    // `phantom_multiplier_with_well_conditioned_H` grind (binary marginal-slope
    // slowdown, survival marginal-slope hang) and the spurious model-stationary
    // accepts the outer evaluator then rejects as unresolved KKT mass. The
    // divided-difference curvature is the exact β-derivative of the implemented
    // `∇Φ` (same `g`, same floor, same spectrum — modulo the floor-response and
    // `D_ab` remainders documented above), so the trust-region model matches
    // the objective and Newton recovers its quadratic rate. It is indefinite
    // exactly where `Φ` is (mixed-sign spectrum); the exact Moré–Sorensen
    // trust-region subproblem handles that rigorously.
    let hphi = divided_difference_curvature(&psi, gate_weight, &reduced);
    Ok(JointJeffreysTerm {
        value: phi,
        gradient: grad,
        curvature: hphi,
        score_rounding_band,
    })
}

/// Exact second-directional-Hessian completion for the Tier-B joint Jeffreys
/// curvature. [`joint_jeffreys_term`] builds the Daleckii-Krein
/// divided-difference part of `-∇²Φ`; this adds the omitted
/// `-1/2 tr(K · D_ab)` term, where `K` is the same floored reduced inverse and
/// `D_ab = Z_J^T H''[e_a,e_b] Z_J`.
pub fn joint_jeffreys_second_order_completion<Dir2Fn>(
    h_joint: ArrayView2<'_, f64>,
    z_j: ArrayView2<'_, f64>,
    hessian_second_dir: Dir2Fn,
) -> Result<Option<Array2<f64>>, String>
where
    Dir2Fn: Fn(&Array1<f64>, &Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
{
    joint_jeffreys_pairwise_completion(h_joint, z_j, hessian_second_dir, None)
}

/// [`joint_jeffreys_second_order_completion`] completed with the conditioning-gate
/// and relative-floor motion of [`JointJeffreysHessianMotion`] (gam#1082): the
/// motion's H''-linear part rides in the same pairwise pass as the reduced weight
/// `K + (2/G)·extra_reduced_weight`, and its first-derivative remainder is
/// subtracted, so the result plus `H_Φ` is the exact coefficient Hessian of `−Φ`.
pub fn joint_jeffreys_second_order_completion_with_motion<Dir2Fn>(
    h_joint: ArrayView2<'_, f64>,
    z_j: ArrayView2<'_, f64>,
    hessian_second_dir: Dir2Fn,
    motion: &JointJeffreysHessianMotion,
) -> Result<Option<Array2<f64>>, String>
where
    Dir2Fn: Fn(&Array1<f64>, &Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
{
    joint_jeffreys_pairwise_completion(h_joint, z_j, hessian_second_dir, Some(motion))
}

/// [`joint_jeffreys_second_order_completion_with_motion`] for a Jeffreys information that is
/// the observed Hessian of one scalar objective, from one second-directional pass per span
/// direction instead of one per coefficient pair (gam#2893).
///
/// With `H = ∇²f`, `H''[u, v]_ab = ∂⁴f[a, b, u, v]` is symmetric in all four slots. Writing the
/// symmetric reduced weight `W = K + (2/G)·extra_reduced_weight` as `U·diag(s)·Uᵀ` and
/// `w_k = Z_J·U·e_k`,
///
/// ```text
/// ⟨Z_J W Z_Jᵀ, H''[e_a, e_b]⟩ = Σ_cd (Z_J W Z_Jᵀ)_cd ∂⁴f[c, d, a, b] = Σ_k s_k·H''[w_k, w_k]_ab,
/// ```
///
/// so the `p(p+1)/2` full-data passes of the pairwise form become `Z_J.ncols() ≤ p`. An
/// expected (Fisher) information is not the Hessian of a scalar, has no such symmetry, and
/// keeps the pairwise form.
pub fn joint_jeffreys_observed_hessian_completion<Dir2Fn>(
    h_joint: ArrayView2<'_, f64>,
    z_j: ArrayView2<'_, f64>,
    hessian_second_dir: Dir2Fn,
    motion: Option<&JointJeffreysHessianMotion>,
) -> Result<Option<Array2<f64>>, String>
where
    Dir2Fn: Fn(&Array1<f64>, &Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
{
    let p = h_joint.nrows();
    let Some((gate_weight, mut reduced_weight)) =
        joint_jeffreys_completion_reduced_weight(h_joint, z_j, motion)?
    else {
        return Ok(Some(Array2::zeros((p, p))));
    };
    symmetrize_contiguous(&mut reduced_weight);
    let (weights, basis) = reduced_weight.eigh(Side::Lower).map_err(|e| {
        format!(
            "joint_jeffreys_observed_hessian_completion: reduced-weight eigendecomposition failed: {e}"
        )
    })?;
    let directions = z_j.dot(&basis);
    // One full-data pass per span direction, fanned across the Rayon pool with nested faer
    // pinned to `Par::Seq` as in the pairwise form. Results resolve in direction order, so the
    // first anomaly wins deterministically.
    let passes: Vec<Result<Option<Array2<f64>>, String>> = {
        use rayon::iter::{IntoParallelIterator, ParallelIterator};
        (0..directions.ncols())
            .into_par_iter()
            .map(|k| {
                let direction = directions.column(k).to_owned();
                gam_problem::with_nested_parallel(|| hessian_second_dir(&direction, &direction))
            })
            .collect()
    };
    let mut completion = Array2::<f64>::zeros((p, p));
    for (k, pass) in passes.into_iter().enumerate() {
        let Some(h2) = pass? else {
            return Ok(None);
        };
        if h2.dim() != (p, p) {
            return Err(format!(
                "joint_jeffreys_observed_hessian_completion: H''[w_{k}, w_{k}] shape {:?} != ({p}, {p})",
                h2.dim()
            ));
        }
        completion.scaled_add(-0.5 * gate_weight * weights[k], &h2);
    }
    symmetrize_contiguous(&mut completion);
    if let Some(motion) = motion {
        completion -= &motion.remainder;
    }
    Ok(Some(completion))
}

/// The conditioning-gate weight `G` and the floored reduced trace weight
/// `K + (2/G)·extra_reduced_weight` that both completion forms contract, read off the one
/// [`JointJeffreysPlan`] spectrum. `None` when the completion vanishes: an empty span or a
/// closed gate.
fn joint_jeffreys_completion_reduced_weight(
    h_joint: ArrayView2<'_, f64>,
    z_j: ArrayView2<'_, f64>,
    motion: Option<&JointJeffreysHessianMotion>,
) -> Result<Option<(f64, Array2<f64>)>, String> {
    let p = h_joint.nrows();
    let plan = JointJeffreysPlan::prepare(h_joint, z_j)?;
    if !plan.is_active() {
        return Ok(None);
    }
    let m = plan.reduced_dim;
    let gate_weight = plan.gate_weight;
    let k_reduced = plan.floored_reduced_inverse();

    let reduced_weight = match motion {
        Some(motion) => {
            if motion.extra_reduced_weight.dim() != (m, m) || motion.remainder.dim() != (p, p) {
                return Err(format!(
                    "joint_jeffreys_second_order_completion: motion shapes {:?}/{:?} do not match \
                     span {m} and coefficients {p}",
                    motion.extra_reduced_weight.dim(),
                    motion.remainder.dim()
                ));
            }
            &k_reduced + &(&motion.extra_reduced_weight * (2.0 / gate_weight))
        }
        None => k_reduced,
    };
    Ok(Some((gate_weight, reduced_weight)))
}

fn joint_jeffreys_pairwise_completion<Dir2Fn>(
    h_joint: ArrayView2<'_, f64>,
    z_j: ArrayView2<'_, f64>,
    hessian_second_dir: Dir2Fn,
    motion: Option<&JointJeffreysHessianMotion>,
) -> Result<Option<Array2<f64>>, String>
where
    Dir2Fn: Fn(&Array1<f64>, &Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
{
    let p = h_joint.nrows();
    let Some((gate_weight, reduced_weight)) =
        joint_jeffreys_completion_reduced_weight(h_joint, z_j, motion)?
    else {
        return Ok(Some(Array2::zeros((p, p))));
    };
    let m = z_j.ncols();
    let mut out = Array2::<f64>::zeros((p, p));
    // PARALLEL SECOND-DIRECTIONAL DERIVATIVES. Each upper-triangle pair `(a, b)`
    // needs one FULL-DATA mixed second-directional pass `H''[e_a, e_b]` — the
    // dominant cost (p(p+1)/2 independent passes). They are pure evaluations of
    // `(family, states, e_a, e_b)`, so we fan the pairs across the Rayon pool;
    // the `Sync` bound on `Dir2Fn` plus the nested-BLAS guard keep each pass
    // single-threaded in faer, so the pairs spread across cores without
    // rayon×BLAS oversubscription.
    //
    // The cheap per-pair reduction (D_ab rotation + K-trace) stays serial over
    // the index-ordered results, so the output is bit-identical to the original
    // double `for` loop. Early-return semantics preserved exactly: if ANY pair
    // yields `Ok(None)` the whole completion returns `Ok(None)` (the family does
    // not expose the exact second derivative); any `Err` propagates.
    let pairs: Vec<(usize, usize)> = (0..p).flat_map(|a| (a..p).map(move |b| (a, b))).collect();
    let h2s: Vec<Array2<f64>> = {
        use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
        let results: Vec<Result<Option<Array2<f64>>, String>> = pairs
            .par_iter()
            .map(|&(a, b)| {
                let mut axis_a = Array1::<f64>::zeros(p);
                axis_a[a] = 1.0;
                let mut axis_b = Array1::<f64>::zeros(p);
                axis_b[b] = 1.0;
                // Pin nested faer GEMM to `Par::Seq` (see the value-path note).
                gam_problem::with_nested_parallel(|| hessian_second_dir(&axis_a, &axis_b))
            })
            .collect();
        // Resolve in pair order so the first anomaly (Err, then None, then a
        // shape mismatch) wins exactly as the original serial double loop did.
        let mut h2s = Vec::with_capacity(pairs.len());
        for (&(a, b), result) in pairs.iter().zip(results.into_iter()) {
            let h2 = match result? {
                Some(h2) => h2,
                None => return Ok(None),
            };
            if h2.dim() != (p, p) {
                return Err(format!(
                    "joint_jeffreys_second_order_completion: H''[{a},{b}] shape {:?} != ({p}, {p})",
                    h2.dim()
                ));
            }
            h2s.push(h2);
        }
        h2s
    };
    for (&(a, b), h2) in pairs.iter().zip(h2s.into_iter()) {
        let h2z = h2.dot(&z_j);
        let d_ab = z_j.t().dot(&h2z);
        let mut trace = 0.0_f64;
        for i in 0..m {
            for j in 0..m {
                trace += reduced_weight[[i, j]] * d_ab[[j, i]];
            }
        }
        let value = match motion {
            Some(motion) => -0.5 * gate_weight * trace - motion.remainder[[a, b]],
            None => -0.5 * gate_weight * trace,
        };
        out[[a, b]] = value;
        out[[b, a]] = value;
    }
    Ok(Some(out))
}

/// Conditioning-gate and relative-floor motion part of the exact coefficient
/// Hessian of the gated Jeffreys value (gam#1082), prepared by
/// [`JointJeffreysPlan::hessian_motion`].
///
/// With `Φ = G·U`, `U = ½ Σ_i g(λ_i; floor)`, `floor = REL·λ_max` on the relative
/// branch and `P̃_a = Vᵀ Z_Jᵀ Hdot[e_a] Z_J V`, the exact Hessian is
///
/// ```text
/// ∇²Φ[a,b] = G·U_ab + G_a·U_b + G_b·U_a + U·G_ab .
/// ```
///
/// [`joint_jeffreys_term`]'s `H_Φ` and [`joint_jeffreys_second_order_completion`]
/// carry `−G·(½ Σ_ij Ψ_ij P̃_a,ij P̃_b,ij + ½ Σ_i d_i H̃''_ab,ii)` with the gate and
/// the floor held fixed. What they omit is linear in the second information
/// derivative through `extra_trace_weight`, plus a first-derivative remainder:
///
/// ```text
/// ∇²Φ − (frozen part) = ⟨extra_trace_weight, H''[e_a, e_b]⟩ + remainder[a,b]
///
/// extra_trace_weight = U·G₁·z_min z_minᵀ + (U·G₂ + ½·G·S_f·r)·z_max z_maxᵀ
/// remainder = ∇G⊗∇U + ∇U⊗∇G
///           + U·[G₁₁ q_min⊗q_min + G₁₂(q_min⊗q_max + q_max⊗q_min) + G₂₂ q_max⊗q_max]
///           + U·G₁·E_min + (U·G₂ + ½·G·S_f·r)·E_max
///           + G·[½·r·(w⊗q_max + q_max⊗w) + ½·S_ff·r²·q_max⊗q_max]
/// ```
///
/// where `z_e = Z_J V e_e`, `q_e[a] = P̃_a[e,e]`, `w[a] = Σ_i ∂d_i/∂floor·P̃_a,ii`,
/// `∇U[a] = ½ Σ_i d_i P̃_a,ii + ½·S_f·r·q_max[a]`, `∇G[a] = G₁·q_min[a] + G₂·q_max[a]`,
/// `(G₁, G₂)` and `(G₁₁, G₁₂, G₂₂)` the gate's first and second partials in
/// `(λ_min, λ_max)`, `S_f` and `S_ff` the first and second floor sensitivities of
/// `Σ_i g`, `r = REL` on the relative floor branch (`0` otherwise), and
/// `E_e[a,b] = 2 Σ_{j≠e} P̃_a[e,j]·P̃_b[e,j] / (λ_e − λ_j)` the first-derivative part
/// of the extreme eigenvalue's second β-derivative.
///
/// The coefficient objective carries `−Φ`, so its exact Hessian contribution is
/// `H_Φ + completion − ⟨extra_trace_weight, H''⟩ − remainder`. Both fields are
/// exactly zero where [`JointJeffreysPlan::hessian_motion_active`] is `false`.
#[derive(Clone, Debug)]
pub struct JointJeffreysHessianMotion {
    /// Ambient weight whose contraction with every `H''[e_a, e_b]` is the
    /// motion's second-derivative-linear part.
    pub extra_trace_weight: Array2<f64>,
    /// The motion's first-derivative remainder, `p × p` and symmetric.
    pub remainder: Array2<f64>,
    /// The same H''-linear weight in the span coordinates of `Z_J` (`m × m`), for
    /// a pairwise completion that contracts `Z_Jᵀ H''[e_a, e_b] Z_J` directly.
    pub extra_reduced_weight: Array2<f64>,
}


/// Explicit (β-frozen) derivative `∂_ρ H_Φ|_β` of the gated joint-Jeffreys
/// curvature along an OUTER hyperparameter `ρ` (e.g. a log-penalty `log λ_m` or a
/// family log-scale `log ε_m`), for the augmented-LAML hypergradient.
///
/// THE GAP THIS CLOSES (gam#854). `H_Φ` is built from the JOINT Hessian
/// `H_joint(β, ρ) = H_data + Σ_m λ_m H_m^pen(β; ε_m)` (value path
/// [`joint_jeffreys_term`]), so it depends on ρ BOTH through β̂ — the mode response,
/// supplied by `joint_jeffreys_hphi_directional_derivative` — AND EXPLICITLY
/// through the `λ_m`/`ε_m` that scale and shape the penalty blocks INSIDE
/// `H_joint`. The outer score
///   `½ tr[(H+S_λ+H_Φ)⁻¹ ∂_ρ(H+S_λ+H_Φ)]`
/// therefore needs the explicit term `½ tr[(·)⁻¹ ∂_ρ H_Φ|_β]`; omitting it leaves
/// the analytic hypergradient short on exactly the most-active penalty axis (the
/// residual spatial-adaptive tension-axis miss).
///
/// The arithmetic is IDENTICAL to the mode-response drift, with the perturbation
/// sourced from the explicit ρ-derivatives instead of `Hdot[δ]`/`H²dot[δ,e_a]`:
///   * `pert_h = ∂_ρ H_joint|_β`              perturbs `H_id` and hence `K`,
///   * `pert_hessian_dir(e_a) = ∂_ρ Hdot[e_a]|_β`  perturbs each axis derivative `D_a`,
/// while the BASE `M_a = K D_a` uses `base_hessian_dir` (= the real `Hdot[e_a]` at
/// the current point). Returns the zero matrix when the family lacks the exact
/// derivatives or the conditioning gate skips the term, so a clean fit is
/// byte-unchanged.
pub fn joint_jeffreys_hphi_explicit_param_derivative<BaseFn, PertFn>(
    h_joint: ArrayView2<'_, f64>,
    z_j: ArrayView2<'_, f64>,
    pert_h: &Array2<f64>,
    base_hessian_dir: BaseFn,
    pert_hessian_dir: PertFn,
) -> Result<Array2<f64>, String>
where
    BaseFn: Fn(&Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
    PertFn: Fn(&Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
{
    joint_jeffreys_hphi_perturbation_derivative(
        h_joint,
        z_j,
        base_hessian_dir,
        pert_h,
        pert_hessian_dir,
    )
}

/// Explicit-parameter SECOND derivative of the joint-Jeffreys VALUE `Φ` with
/// respect to two outer parameters `(s_i, s_j)` that enter `H_info` explicitly
/// (β held fixed). Companion to [`JointJeffreysPlan::explicit_param_derivative`],
/// supplying the `∂²(−Φ)` contribution the outer-Hessian ψψ block needs once the
/// first-order `−∂_ψΦ` is folded into the gradient (gam#1607).
///
/// Inputs are the snapshot `H_info`, span `Z_J`, first information derivatives
/// `pert_i = ∂_{s_i}H_info|_β` and `pert_j = ∂_{s_j}H_info|_β`, and the mixed
/// derivative `pert_ij = ∂²_{s_i s_j}H_info|_β`.  The implementation prepares
/// [`JointJeffreysExplicitMixedTraceWeights`] from `pert_i`, then contracts its
/// `(A, B)` weights with `(pert_j, pert_ij)`.  This includes the full gate
/// Hessian and the first and second motion of the relative floor
/// `floor = REDUCED_INFO_RELATIVE_FLOOR · λ_max`; it does not freeze either
/// moving spectral policy.  Non-C² spectral-stratum boundaries fail closed.
pub fn joint_jeffreys_phi_explicit_param_second_derivative(
    h_joint: ArrayView2<'_, f64>,
    z_j: ArrayView2<'_, f64>,
    pert_i: &Array2<f64>,
    pert_j: &Array2<f64>,
    pert_ij: &Array2<f64>,
) -> Result<f64, String> {
    let plan = JointJeffreysPlan::prepare(h_joint, z_j)?;
    let weights = plan.explicit_param_mixed_trace_weights(pert_i)?;
    weights.contract(pert_j, pert_ij)
}

/// β-FIXED PREPARED BASE for the joint-Jeffreys curvature perturbation derivative.
///
/// PERF (the biobank #979 outer-gradient black hole). Every mode-response drift
/// `D_β H_Φ[v_k]` shares the SAME β̂-dependent base: the reduced-information
/// eigendecomposition (`evals`, `evecs`), the floor/gate, the divided-difference
/// kernel `Ψ`, AND — the dominant cost — the `p` per-axis first directional
/// derivatives `Hdot[e_a]` (each an `O(n)` row-stream over n≈348k biobank rows)
/// that form the base `M_a = K D_a` (stored as `a_rows = vec(Ṽ_a)`,
/// `aw_rows = vec(Ψ∘Ṽ_a)`). NONE of these depend on the perturbation direction;
/// the released code recomputed all `p` axis row-streams INSIDE every one of the
/// `k` drift calls, i.e. `k·p` redundant full-data passes per outer gradient
/// eval. Preparing the base ONCE and reusing it across all `k` directions
/// collapses that to a single `p`-axis sweep; each direction then pays only its
/// own genuinely-`δ`-dependent perturbation work (`Hdot[δ]` and the `p` second
/// directional derivatives `H²dot[δ,e_a]`). The arithmetic per direction is
/// algebraically identical to [`joint_jeffreys_hphi_perturbation_derivative`].
pub struct JeffreysHphiDriftBase {
    p: usize,
    m: usize,
    /// Ambient coefficient representation `U = Z_J V` of the reduced Fisher
    /// eigenbasis. Every drift contraction needs `Vᵀ Z_Jᵀ A Z_J V`; retaining
    /// `U` makes that one exact `Uᵀ A U` congruence instead of two consecutive
    /// basis changes for every canonical axis.
    ambient_eigenbasis: Array2<f64>,
    evals: Array1<f64>,
    floor: f64,
    gate_weight: f64,
    floor_in_relative_regime: bool,
    idx_min: usize,
    idx_max: usize,
    /// The source plan's [`JointJeffreysPlan::information_rounding_band`], kept so
    /// a plan rebuilt from this spectrum states the same information resolution.
    information_rounding_band: f64,
    /// The source plan's assembly share of that band
    /// ([`JointJeffreysPlan::prepare_with_assembly_band`]), kept for the same reason.
    assembly_band: f64,
    /// Per-axis rotated base derivative rows `vec(Ṽ_a)` (`p × m·m`).
    a_rows: Array2<f64>,
    /// `vec(Ψ ∘ Ṽ_a)` (`p × m·m`).
    aw_rows: Array2<f64>,
    /// Capped-inverse divided differences on `evals`, tabulated on first use by the
    /// Fréchet rows of the drift derivatives.
    divided_differences: std::sync::OnceLock<mixed::InverseDividedDifferences>,
    /// `aw_rows · a_rowsᵀ`, formed on first use: every drift whose conditioning gate
    /// moves reads it, and an outer Hessian closes `k(k+1)/2` pairs from one base.
    weighted_gram: std::sync::OnceLock<Array2<f64>>,
}

/// Coefficient-axis information derivatives `{H²[d, e_a]}` rotated once into a
/// drift base's eigenbasis, so every pair of an outer Hessian that reads the same
/// mode response shares the rotation (#979, #1082).
pub struct JeffreysRotatedAxes {
    rows: Array2<f64>,
}

impl JeffreysHphiDriftBase {
    /// Whether the conditioning gate or the relative floor moves with β at this
    /// snapshot — the rule of [`JointJeffreysPlan::hessian_motion_active`] on the same
    /// spectrum, so the mode-response curvature and its drift arm together.
    pub fn hessian_motion_active(&self) -> bool {
        if self.m == 0 || self.gate_weight == 0.0 {
            return false;
        }
        let (lambda_min, lambda_max) = (self.evals[self.idx_min], self.evals[self.idx_max]);
        let (g1, g2) = conditioning_gate_weight_grad(lambda_min, lambda_max);
        let (g11, g12, g22) = conditioning_gate_weight_hess(lambda_min, lambda_max);
        if g1 != 0.0 || g2 != 0.0 || g11 != 0.0 || g12 != 0.0 || g22 != 0.0 {
            return true;
        }
        self.floor_in_relative_regime
            && self.evals.iter().any(|&lambda| {
                jeffreys_antiderivative_floor_sensitivity(lambda, self.floor) != 0.0
                    || jeffreys_antiderivative_floor_second_sensitivity(lambda, self.floor) != 0.0
                    || floored_inverse_floor_sensitivity(lambda, self.floor) != 0.0
            })
    }

    /// Rotate `{H²[d, e_a]}` into this base's eigenbasis once; see
    /// [`Self::completion_drift_action_from_rotated`].
    pub fn rotate_axes(&self, axes: &[Array2<f64>]) -> Result<JeffreysRotatedAxes, String> {
        Ok(JeffreysRotatedAxes {
            rows: self.rotate_axis_rows(axes)?,
        })
    }

    /// The drift basis `U = Z_J V` that axis derivatives are rotated into; a family
    /// that forms the rotation itself receives it (see
    /// `JeffreysThirdInformationDerivative::third_directional_rotated_all_axes`).
    pub fn ambient_eigenbasis(&self) -> ArrayView2<'_, f64> {
        self.ambient_eigenbasis.view()
    }

    /// Wrap coefficient-axis rows already rotated into this base's eigenbasis
    /// (`p × m·m`, row `a` = `vec(sym(Uᵀ A_a U))`).
    pub fn rotated_axes_from_rows(&self, rows: Array2<f64>) -> Result<JeffreysRotatedAxes, String> {
        if rows.dim() != (self.p, self.m * self.m) {
            return Err("Jeffreys rotated axis rows dimension mismatch".into());
        }
        Ok(JeffreysRotatedAxes { rows })
    }

    /// β-drift along `u` of the motion-completed Jeffreys completion, applied to `v`
    /// (gam#1082).
    ///
    /// [`JointJeffreysPlan::hessian_motion`] completes `−∇²Φ` with
    /// `−M = −(⟨extra_trace_weight, H''⟩ + remainder)`, where with `Φ = G·U`
    ///
    /// ```text
    /// M[a,b] = G_a U_b + U_a G_b + U·Q[a,b] + G·F[a,b] + c_min·λ_min,ab + c_max·λ_max,ab,
    /// c_min = U·G₁,  c_max = U·G₂ + ½·G·S_f·r,
    /// Q[a,b] = G₁₁ λ_min,a λ_min,b + G₁₂(λ_min,a λ_max,b + λ_max,a λ_min,b) + G₂₂ λ_max,a λ_max,b,
    /// F[a,b] = ½·r·(w_a λ_max,b + w_b λ_max,a) + ½·S_ff·r²·λ_max,a λ_max,b .
    /// ```
    ///
    /// The outer Hessian's second-order mode response reads `D_β(completion)[u]·v`.
    /// This is the frozen-policy drift (`completion_drift_from_rows` on the rotated objects) minus
    /// `D_u M[·, v]`, which the product rule gives over every factor above, with the
    /// extreme eigenvalues differentiated to third order:
    ///
    /// ```text
    /// λ_e,avu = T̃_a[e,e] + D²λ_e[B̃_av, P̃_u] + D²λ_e[B̃_au, P̃_v] + D²λ_e[B̃_uv, P̃_a] + D³λ_e[P̃_a, P̃_v, P̃_u],
    /// D²λ_e[X, Y] = 2 Σ_{j≠e} X[e,j]·Y[e,j] / (λ_e − λ_j),
    /// D³λ_e[X, Y, Z] = Σ_{σ∈S₃} ( x̂_σ₁ᵀ Y_σ₂ x̂_σ₃ − X_σ₁[e,e]·(x̂_σ₂·x̂_σ₃) ),  x̂[j] = X[e,j]/(λ_e − λ_j),
    /// ```
    ///
    /// where `P̃`, `B̃` and `T̃` are the first, second and third information derivatives
    /// in the reduced eigenbasis. Inputs: `pert_h = H[u]`; `axes_v = {H²[v, e_a]}` and
    /// `axes_u = {H²[u, e_a]}` and `moving_axes = {H³[u, v, e_a]}`, all rotated by
    /// [`Self::rotate_axes`]. `axes_u` is read only where the motion is active, and is
    /// required there.
    pub fn completion_drift_action_from_rotated(
        &self,
        v: &Array1<f64>,
        pert_h: &Array2<f64>,
        axes_v: &JeffreysRotatedAxes,
        axes_u: Option<&JeffreysRotatedAxes>,
        moving_axes: &JeffreysRotatedAxes,
    ) -> Result<Array1<f64>, String> {
        if v.len() != self.p || pert_h.dim() != (self.p, self.p) {
            return Err("Jeffreys completion drift direction dimension mismatch".into());
        }
        let p_u = symmetric_basis_contraction(pert_h.view(), self.ambient_eigenbasis.view());
        let third_rows = &moving_axes.rows;
        let mut action = self.completion_drift_from_rows(&p_u, &axes_v.rows, third_rows)?;
        if self.hessian_motion_active() {
            let axes_u = axes_u.ok_or_else(|| {
                "Jeffreys completion drift requires H²[u,·] where the gate or the floor moves"
                    .to_string()
            })?;
            action -= &self.motion_drift_from_rows(v, &p_u, &axes_v.rows, &axes_u.rows, third_rows)?;
        }
        Ok(action)
    }

    /// `D_u M[·, v]` on rotated objects; see
    /// [`Self::completion_drift_action_from_rotated`].
    fn motion_drift_from_rows(
        &self,
        v: &Array1<f64>,
        p_u: &Array2<f64>,
        second_v_rows: &Array2<f64>,
        second_u_rows: &Array2<f64>,
        third_rows: &Array2<f64>,
    ) -> Result<Array1<f64>, String> {
        let (p, m) = (self.p, self.m);
        let row_shape = (p, m * m);
        if v.len() != p
            || p_u.dim() != (m, m)
            || second_v_rows.dim() != row_shape
            || second_u_rows.dim() != row_shape
            || third_rows.dim() != row_shape
        {
            return Err("Jeffreys motion drift dimension mismatch".into());
        }
        let (imin, imax) = (self.idx_min, self.idx_max);
        let evals = &self.evals;
        let floor = self.floor;
        let gate = self.gate_weight;
        let (lambda_min, lambda_max) = (evals[imin], evals[imax]);
        let (g1, g2) = conditioning_gate_weight_grad(lambda_min, lambda_max);
        let (g11, g12, g22) = conditioning_gate_weight_hess(lambda_min, lambda_max);
        let (g111, g112, g122, g222) = conditioning_gate_weight_third(lambda_min, lambda_max);
        let rate = if self.floor_in_relative_regime {
            REDUCED_INFO_RELATIVE_FLOOR
        } else {
            0.0
        };
        let floor_moves = rate != 0.0;
        let mut ungated = 0.0_f64;
        let (mut s_f, mut s_ff, mut s_fff) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut inverse = Array1::<f64>::zeros(m);
        let mut inverse_floor = Array1::<f64>::zeros(m);
        let mut inverse_lambda_floor = Array1::<f64>::zeros(m);
        let mut inverse_floor_floor = Array1::<f64>::zeros(m);
        for i in 0..m {
            let lambda = evals[i];
            ungated += jeffreys_antiderivative(lambda, floor);
            s_f += jeffreys_antiderivative_floor_sensitivity(lambda, floor);
            s_ff += jeffreys_antiderivative_floor_second_sensitivity(lambda, floor);
            s_fff += jeffreys_antiderivative_floor_third_sensitivity(lambda, floor);
            inverse[i] = floored_inverse(lambda, floor);
            inverse_floor[i] = floored_inverse_floor_sensitivity(lambda, floor);
            inverse_lambda_floor[i] = floored_inverse_lambda_floor_sensitivity(lambda, floor);
            inverse_floor_floor[i] = floored_inverse_floor_second_sensitivity(lambda, floor);
        }
        ungated *= 0.5;
        let spectral_scale = evals.iter().fold(1.0_f64, |acc, value| acc.max(value.abs()));
        let tie_tolerance = 64.0 * f64::EPSILON * spectral_scale;
        let square = |rows: &Array2<f64>, axis: usize| {
            Array2::from_shape_fn((m, m), |(i, j)| rows[[axis, i * m + j]])
        };
        // `Σ_ij Ψ_ij P̃_a[i,j] P̃_u[i,j]` for every axis, read off the base's `Ψ ∘ P̃_a`
        // rows instead of rebuilding `Ψ` per pair.
        let divided_u = self.aw_rows.dot(&Array1::from_iter(p_u.iter().copied()));
        let mut p_v = Array2::<f64>::zeros((m, m));
        let mut b_uv = Array2::<f64>::zeros((m, m));
        for axis in 0..p {
            if v[axis] != 0.0 {
                p_v.scaled_add(v[axis], &square(&self.a_rows, axis));
                b_uv.scaled_add(v[axis], &square(second_u_rows, axis));
            }
        }
        struct FirstOrder {
            lambda_min: f64,
            lambda_max: f64,
            value: f64,
            gate: f64,
            floor_trace: f64,
        }
        let first = |x: &Array2<f64>| -> FirstOrder {
            let mut inverse_trace = 0.0_f64;
            let mut floor_trace = 0.0_f64;
            for i in 0..m {
                inverse_trace += inverse[i] * x[[i, i]];
                floor_trace += inverse_floor[i] * x[[i, i]];
            }
            let (lmin, lmax) = (x[[imin, imin]], x[[imax, imax]]);
            FirstOrder {
                lambda_min: lmin,
                lambda_max: lmax,
                value: 0.5 * inverse_trace + 0.5 * s_f * rate * lmax,
                gate: g1 * lmin + g2 * lmax,
                floor_trace,
            }
        };
        let d2_extreme = |e: usize, x: &Array2<f64>, y: &Array2<f64>| -> f64 {
            simple_eigenvalue_second_form(evals, tie_tolerance, e, x, y)
        };
        let second_extreme = |e: usize, x: &Array2<f64>, y: &Array2<f64>, b: &Array2<f64>| {
            b[[e, e]] + d2_extreme(e, x, y)
        };
        let d3_extreme = |e: usize, factors: [&Array2<f64>; 3]| -> f64 {
            simple_eigenvalue_third_form(evals, tie_tolerance, e, factors)
        };
        let value_second = |x: &Array2<f64>,
                            y: &Array2<f64>,
                            b: &Array2<f64>,
                            fx: &FirstOrder,
                            fy: &FirstOrder,
                            lambda_max_xy: f64,
                            divided: f64|
         -> f64 {
            let mut kernel = 0.0_f64;
            let mut floor_cross = 0.0_f64;
            for i in 0..m {
                kernel += inverse[i] * b[[i, i]];
                floor_cross += inverse_floor[i] * (x[[i, i]] * fy.lambda_max + y[[i, i]] * fx.lambda_max);
            }
            0.5 * divided
                + 0.5 * kernel
                + 0.5 * rate * floor_cross
                + 0.5 * s_ff * rate * rate * fx.lambda_max * fy.lambda_max
                + 0.5 * s_f * rate * lambda_max_xy
        };
        let gate_second = |fx: &FirstOrder, fy: &FirstOrder, lambda_min_xy: f64, lambda_max_xy: f64| -> f64 {
            g11 * fx.lambda_min * fy.lambda_min
                + g12 * (fx.lambda_min * fy.lambda_max + fx.lambda_max * fy.lambda_min)
                + g22 * fx.lambda_max * fy.lambda_max
                + g1 * lambda_min_xy
                + g2 * lambda_max_xy
        };
        let fu = first(p_u);
        let fv = first(&p_v);
        // `D_u w_x = Σ_i (∂²d/∂λ∂f·λ_i,u + ∂²d/∂f²·f_u)·λ_i,x + Σ_i ∂d/∂f·λ_i,xu`.
        let floor_trace_drift = |x: &Array2<f64>, b_xu: &Array2<f64>| -> f64 {
            let mut sum = 0.0_f64;
            for i in 0..m {
                let lambda_xu = b_xu[[i, i]] + d2_extreme(i, x, p_u);
                sum += (inverse_lambda_floor[i] * p_u[[i, i]] + inverse_floor_floor[i] * rate * fu.lambda_max)
                    * x[[i, i]]
                    + inverse_floor[i] * lambda_xu;
            }
            sum
        };
        let lambda_min_vu = second_extreme(imin, &p_v, p_u, &b_uv);
        let lambda_max_vu = second_extreme(imax, &p_v, p_u, &b_uv);
        let value_vu = value_second(&p_v, p_u, &b_uv, &fv, &fu, lambda_max_vu, v.dot(&divided_u));
        let gate_vu = gate_second(&fv, &fu, lambda_min_vu, lambda_max_vu);
        let floor_trace_vu = if floor_moves {
            floor_trace_drift(&p_v, &b_uv)
        } else {
            0.0
        };
        let s_f_drift = fu.floor_trace + s_ff * rate * fu.lambda_max;
        let mut s_ff_drift = s_fff * rate * fu.lambda_max;
        for i in 0..m {
            s_ff_drift += inverse_floor_floor[i] * p_u[[i, i]];
        }
        let c_min = ungated * g1;
        let c_max = ungated * g2 + 0.5 * gate * s_f * rate;
        let c_min_drift = fu.value * g1 + ungated * (g11 * fu.lambda_min + g12 * fu.lambda_max);
        let c_max_drift = fu.value * g2
            + ungated * (g12 * fu.lambda_min + g22 * fu.lambda_max)
            + 0.5 * fu.gate * s_f * rate
            + 0.5 * gate * s_f_drift * rate;
        let mut result = Array1::<f64>::zeros(p);
        for axis in 0..p {
            let p_a = square(&self.a_rows, axis);
            let b_av = square(second_v_rows, axis);
            let b_au = square(second_u_rows, axis);
            let t_a = square(third_rows, axis);
            let fa = first(&p_a);
            let lambda_min_av = second_extreme(imin, &p_a, &p_v, &b_av);
            let lambda_max_av = second_extreme(imax, &p_a, &p_v, &b_av);
            let lambda_min_au = second_extreme(imin, &p_a, p_u, &b_au);
            let lambda_max_au = second_extreme(imax, &p_a, p_u, &b_au);
            let value_au = value_second(&p_a, p_u, &b_au, &fa, &fu, lambda_max_au, divided_u[axis]);
            let gate_au = gate_second(&fa, &fu, lambda_min_au, lambda_max_au);
            let third_extreme = |e: usize| {
                t_a[[e, e]]
                    + d2_extreme(e, &b_av, p_u)
                    + d2_extreme(e, &b_au, &p_v)
                    + d2_extreme(e, &b_uv, &p_a)
                    + d3_extreme(e, [&p_a, &p_v, p_u])
            };
            let lambda_min_avu = third_extreme(imin);
            let lambda_max_avu = third_extreme(imax);
            let q = g11 * fa.lambda_min * fv.lambda_min
                + g12 * (fa.lambda_min * fv.lambda_max + fa.lambda_max * fv.lambda_min)
                + g22 * fa.lambda_max * fv.lambda_max;
            let q_drift = (g111 * fu.lambda_min + g112 * fu.lambda_max) * fa.lambda_min * fv.lambda_min
                + g11 * (lambda_min_au * fv.lambda_min + fa.lambda_min * lambda_min_vu)
                + (g112 * fu.lambda_min + g122 * fu.lambda_max)
                    * (fa.lambda_min * fv.lambda_max + fa.lambda_max * fv.lambda_min)
                + g12
                    * (lambda_min_au * fv.lambda_max
                        + fa.lambda_min * lambda_max_vu
                        + lambda_max_au * fv.lambda_min
                        + fa.lambda_max * lambda_min_vu)
                + (g122 * fu.lambda_min + g222 * fu.lambda_max) * fa.lambda_max * fv.lambda_max
                + g22 * (lambda_max_au * fv.lambda_max + fa.lambda_max * lambda_max_vu);
            let (floor_part, floor_drift) = if floor_moves {
                let floor_trace_au = floor_trace_drift(&p_a, &b_au);
                (
                    0.5 * rate * (fa.floor_trace * fv.lambda_max + fv.floor_trace * fa.lambda_max)
                        + 0.5 * s_ff * rate * rate * fa.lambda_max * fv.lambda_max,
                    0.5 * rate
                        * (floor_trace_au * fv.lambda_max
                            + fa.floor_trace * lambda_max_vu
                            + floor_trace_vu * fa.lambda_max
                            + fv.floor_trace * lambda_max_au)
                        + 0.5 * s_ff_drift * rate * rate * fa.lambda_max * fv.lambda_max
                        + 0.5 * s_ff * rate * rate * (lambda_max_au * fv.lambda_max + fa.lambda_max * lambda_max_vu),
                )
            } else {
                (0.0, 0.0)
            };
            result[axis] = c_min_drift * lambda_min_av
                + c_min * lambda_min_avu
                + c_max_drift * lambda_max_av
                + c_max * lambda_max_avu
                + gate_au * fv.value
                + fa.gate * value_vu
                + value_au * fv.gate
                + fa.value * gate_vu
                + fu.value * q
                + ungated * q_drift
                + fu.gate * floor_part
                + gate * floor_drift;
        }
        if result.iter().any(|value| !value.is_finite()) {
            return Err("Jeffreys motion drift produced a nonfinite response".into());
        }
        Ok(result)
    }
}

/// `1/(λ_e − λ_j)` on the reduced resolvent of a simple eigenvalue: zero on the
/// eigenvalue itself and within `tie_tolerance` of a tie, where the perturbation
/// series has no term.
#[inline]
fn simple_eigenvalue_gap_inverse(evals: &Array1<f64>, tie_tolerance: f64, e: usize, j: usize) -> f64 {
    let gap = evals[e] - evals[j];
    if j == e || gap.abs() <= tie_tolerance {
        0.0
    } else {
        1.0 / gap
    }
}

/// Second symmetric form `D²λ_e[X, Y] = 2 Σ_{j≠e} X[e,j]·Y[e,j] / (λ_e − λ_j)` of a
/// simple eigenvalue, with the factors written in its eigenbasis.
fn simple_eigenvalue_second_form(
    evals: &Array1<f64>,
    tie_tolerance: f64,
    e: usize,
    x: &Array2<f64>,
    y: &Array2<f64>,
) -> f64 {
    let mut sum = 0.0_f64;
    for j in 0..evals.len() {
        let inv = simple_eigenvalue_gap_inverse(evals, tie_tolerance, e, j);
        if inv != 0.0 {
            sum += x[[e, j]] * y[[e, j]] * inv;
        }
    }
    2.0 * sum
}

/// Third symmetric form of a simple eigenvalue,
/// `D³λ_e[X, Y, Z] = Σ_{σ∈S₃} ( x̂_σ₁ᵀ Y_σ₂ x̂_σ₃ − X_σ₁[e,e]·(x̂_σ₂·x̂_σ₃) )`,
/// `x̂[j] = X[e,j]/(λ_e − λ_j)`.
fn simple_eigenvalue_third_form(
    evals: &Array1<f64>,
    tie_tolerance: f64,
    e: usize,
    factors: [&Array2<f64>; 3],
) -> f64 {
    let m = evals.len();
    let hats: Vec<Array1<f64>> = factors
        .iter()
        .map(|x| {
            Array1::from_shape_fn(m, |j| {
                x[[e, j]] * simple_eigenvalue_gap_inverse(evals, tie_tolerance, e, j)
            })
        })
        .collect();
    let mut sum = 0.0_f64;
    for (outer, middle, last) in
        [(0usize, 1usize, 2usize), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    {
        sum += hats[outer].dot(&factors[middle].dot(&hats[last]))
            - factors[outer][[e, e]] * hats[middle].dot(&hats[last]);
    }
    sum
}

/// Every ordering of four factors.
const S4_PERMUTATIONS: [[usize; 4]; 24] = [
    [0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 1, 3], [0, 2, 3, 1], [0, 3, 1, 2], [0, 3, 2, 1],
    [1, 0, 2, 3], [1, 0, 3, 2], [1, 2, 0, 3], [1, 2, 3, 0], [1, 3, 0, 2], [1, 3, 2, 0],
    [2, 0, 1, 3], [2, 0, 3, 1], [2, 1, 0, 3], [2, 1, 3, 0], [2, 3, 0, 1], [2, 3, 1, 0],
    [3, 0, 1, 2], [3, 0, 2, 1], [3, 1, 0, 2], [3, 1, 2, 0], [3, 2, 0, 1], [3, 2, 1, 0],
];

/// Fourth symmetric form of a simple eigenvalue (gam#2894): the symmetrization over
/// `S₄` of the fourth-order Rayleigh–Schrödinger term
///
/// ```text
/// τ(A,B,C,D) = â·B·R·C·d̂ − (Σ_j A[e,j] b̂_j)(Σ_j C[e,j] ď_j)
///              − A[e,e]·(b̌·C·d̂ + b̂·C·ď) + A[e,e]·B[e,e]·Σ_j C[e,j] d̃_j,
/// ```
///
/// `R = diag(1/(λ_e − λ_j))` on `j ≠ e`, `x̂[j] = X[e,j]·R_j`, `x̌[j] = X[e,j]·R_j²`,
/// `x̃[j] = X[e,j]·R_j³`. For four equal factors it is `24·E⁽⁴⁾`, the standard
/// fourth-order energy.
fn simple_eigenvalue_fourth_form(
    evals: &Array1<f64>,
    tie_tolerance: f64,
    e: usize,
    factors: [&Array2<f64>; 4],
) -> f64 {
    let m = evals.len();
    let resolvent =
        Array1::from_shape_fn(m, |j| simple_eigenvalue_gap_inverse(evals, tie_tolerance, e, j));
    let row = |x: &Array2<f64>, power: i32| {
        Array1::from_shape_fn(m, |j| x[[e, j]] * resolvent[j].powi(power))
    };
    let hat: Vec<Array1<f64>> = factors.iter().map(|x| row(x, 1)).collect();
    let check: Vec<Array1<f64>> = factors.iter().map(|x| row(x, 2)).collect();
    let tilde: Vec<Array1<f64>> = factors.iter().map(|x| row(x, 3)).collect();
    let mut sum = 0.0_f64;
    for [a, b, c, d] in S4_PERMUTATIONS {
        let c_d_hat = factors[c].dot(&hat[d]);
        let resolvent_chain = hat[a].dot(&factors[b].dot(&(&resolvent * &c_d_hat)));
        let second_pair = factors[a].row(e).dot(&hat[b]) * factors[c].row(e).dot(&check[d]);
        let diagonal_chain = factors[a][[e, e]]
            * (check[b].dot(&c_d_hat) + hat[b].dot(&factors[c].dot(&check[d])));
        let double_diagonal =
            factors[a][[e, e]] * factors[b][[e, e]] * factors[c].row(e).dot(&tilde[d]);
        sum += resolvent_chain - second_pair - diagonal_chain + double_diagonal;
    }
    sum
}

/// Mixed second derivative `∂²v_e/∂u∂w` of a simple unit eigenvector, in the base eigenbasis
/// (gam#2894). With `E_u`, `E_w`, `E_uw` the first and mixed second information derivatives
/// written in that basis, `ẑ_x[k] = E_x[k,e]/(λ_e − λ_k)` for `k ≠ e`, and
///
/// ```text
/// v̈[j] = ( E_uw[j,e] + Σ_{k≠e} (E_u[j,k]·ẑ_w[k] + E_w[j,k]·ẑ_u[k])
///          − E_u[e,e]·ẑ_w[j] − E_w[e,e]·ẑ_u[j] ) / (λ_e − λ_j),   j ≠ e,
/// v̈[e] = −Σ_{k≠e} ẑ_u[k]·ẑ_w[k],
/// ```
///
/// the `e` component keeping the unit norm. Ties within `tie_tolerance` contribute nothing.
fn simple_eigenvector_second_drift(
    evals: &Array1<f64>,
    tie_tolerance: f64,
    e: usize,
    e_u: &Array2<f64>,
    e_w: &Array2<f64>,
    e_uw: &Array2<f64>,
) -> Array1<f64> {
    let m = evals.len();
    let resolvent =
        Array1::from_shape_fn(m, |j| simple_eigenvalue_gap_inverse(evals, tie_tolerance, e, j));
    let first = |x: &Array2<f64>| Array1::from_shape_fn(m, |k| x[[k, e]] * resolvent[k]);
    let z_u = first(e_u);
    let z_w = first(e_w);
    let mut out = Array1::<f64>::zeros(m);
    for j in 0..m {
        if resolvent[j] == 0.0 {
            continue;
        }
        let mut numerator = e_uw[[j, e]] - e_u[[e, e]] * z_w[j] - e_w[[e, e]] * z_u[j];
        for k in 0..m {
            numerator += e_u[[j, k]] * z_w[k] + e_w[[j, k]] * z_u[k];
        }
        out[j] = numerator * resolvent[j];
    }
    out[e] = -z_u.dot(&z_w);
    out
}

/// Symmetric congruence `sym(Uᵀ A U)`.
///
/// Jeffreys information derivatives are mathematically symmetric, but their
/// dense row reductions can differ by round-off across triangles. The previous
/// implementation first formed `sym(Zᵀ A Z)` and then rotated it by `V`.
/// Linearity and orthogonality give the identical object
/// `sym((ZV)ᵀ A (ZV))`; fusing `U = ZV` once removes one pair of dense basis
/// transforms from every canonical-axis reduction.
fn symmetric_basis_contraction(
    matrix: ArrayView2<'_, f64>,
    basis: ArrayView2<'_, f64>,
) -> Array2<f64> {
    gam_model_api::jeffreys_symmetric_basis_contraction(matrix, basis)
}

impl JeffreysHphiDriftBase {
    /// Prepare the β-fixed base ONCE. Runs the `p` first-directional-derivative
    /// row-streams via `base_hessian_dir`. Returns `Ok(None)` when the term is
    /// gated out (`H_Φ ≡ 0` in a neighborhood ⇒ every drift vanishes) or the
    /// family does not expose the exact first derivative on some axis (the
    /// released per-direction code returned the zero matrix there; preparing
    /// returns `None`, and the caller emits the same zero drift for every
    /// direction).
    pub fn prepare<BaseFn>(
        h_joint: ArrayView2<'_, f64>,
        z_j: ArrayView2<'_, f64>,
        base_hessian_dir: BaseFn,
    ) -> Result<Option<JeffreysHphiDriftBase>, String>
    where
        BaseFn: Fn(&Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
    {
        let plan = JointJeffreysPlan::prepare(h_joint, z_j)?;
        Self::prepare_from_plan(plan, base_hessian_dir)
    }

    /// Prepare from an already-authoritative reduced-information plan.  The
    /// derivative provider is never touched when the plan's gate is inactive.
    pub(crate) fn prepare_from_plan<BaseFn>(
        plan: JointJeffreysPlan,
        base_hessian_dir: BaseFn,
    ) -> Result<Option<JeffreysHphiDriftBase>, String>
    where
        BaseFn: Fn(&Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
    {
        if !plan.is_active() {
            return Ok(None);
        }
        let p = plan.coefficient_dim();
        // The β-FIXED per-axis base needs the `p` first directional derivatives
        // `Hdot[e_a]` (the dominant `O(n·p)` cost). PARALLEL AXIS SWEEP: each axis
        // is an independent pure evaluation of `(family, β̂, e_a)`, fanned across
        // the Rayon pool exactly as the value-path `joint_jeffreys_term` does; the
        // `Sync` bound makes the evaluator safe to call concurrently and the
        // nested-BLAS guard pins each pass's faer GEMM to `Par::Seq`. First-anomaly
        // semantics: any `Err` propagates and the first `None` collapses to `None`.
        //
        // NOTE for families that serve every canonical axis from ONE shared
        // softmax/Gram pass (multinomial `cached_axis_directional_derivative`):
        // prefer [`prepare_with_axes`], which takes the precomputed all-axes batch
        // and avoids the `p` concurrent cache-miss sweeps this fan-out triggers on
        // a fresh β. This per-axis-closure path stays for families without a
        // batched hook (the trait default already serves bit-identically).
        let hdots: Vec<Array2<f64>> = {
            use rayon::iter::{IntoParallelIterator, ParallelIterator};
            let results: Vec<Result<Option<Array2<f64>>, String>> = (0..p)
                .into_par_iter()
                .map(|a| {
                    let mut axis = Array1::<f64>::zeros(p);
                    axis[a] = 1.0;
                    gam_problem::with_nested_parallel(|| base_hessian_dir(&axis))
                })
                .collect();
            let mut hdots = Vec::with_capacity(p);
            for result in results {
                let hdot = match result? {
                    Some(hd) => hd,
                    None => return Ok(None),
                };
                hdots.push(hdot);
            }
            hdots
        };
        Self::from_plan_axis_derivatives(plan, hdots)
    }

    /// Same prepared base as `prepare`, but consuming the PRECOMPUTED all-axes
    /// first-directional derivatives `{Hdot[e_a]}` (one entry per canonical axis,
    /// `a = 0..p`) instead of re-deriving them axis-by-axis. Families that assemble
    /// the whole canonical axis set in a single shared softmax/Gram pass (e.g.
    /// multinomial) build that batch once and pass it here, collapsing the `p`
    /// redundant full-data sweeps the per-axis closure would otherwise trigger
    /// (each parallel cache-miss reruns the entire assembly — #1082/#979). The
    /// reduction is identical to `prepare`, so the prepared base is bit-faithful.
    pub fn prepare_with_axes(
        h_joint: ArrayView2<'_, f64>,
        z_j: ArrayView2<'_, f64>,
        hdots: Vec<Array2<f64>>,
    ) -> Result<Option<JeffreysHphiDriftBase>, String> {
        let plan = JointJeffreysPlan::prepare(h_joint, z_j)?;
        Self::prepare_with_plan_axes(plan, hdots)
    }

    /// Consume a precomputed canonical derivative batch using the exact same
    /// plan that authorized it.  This is the batched outer-drift entry point.
    pub fn prepare_with_plan_axes(
        plan: JointJeffreysPlan,
        hdots: Vec<Array2<f64>>,
    ) -> Result<Option<JeffreysHphiDriftBase>, String> {
        if !plan.is_active() {
            return Ok(None);
        }
        let p = plan.coefficient_dim();
        if hdots.len() != p {
            return Err(format!(
                "JeffreysHphiDriftBase::prepare_with_axes: got {} axis derivatives, expected {p}",
                hdots.len()
            ));
        }
        Self::from_plan_axis_derivatives(plan, hdots)
    }

    /// [`Self::prepare_with_plan_axes`] from the axes already rotated into the plan's
    /// eigenbasis: row `a` of `rows` is `vec(sym(Uᵀ Hdot[e_a] U))` with
    /// `U = JointJeffreysPlan::ambient_eigenbasis()`, the rows the dense path contracts, so
    /// no `p × p` axis matrix is needed (#1082).
    pub fn prepare_with_plan_rotated_rows(
        plan: JointJeffreysPlan,
        rows: Array2<f64>,
    ) -> Result<Option<JeffreysHphiDriftBase>, String> {
        if !plan.is_active() {
            return Ok(None);
        }
        let p = plan.coefficient_dim();
        let m = plan.reduced_dim;
        if rows.dim() != (p, m * m) {
            return Err(format!(
                "JeffreysHphiDriftBase::prepare_with_plan_rotated_rows: rows have shape {:?}, expected ({p}, {})",
                rows.dim(),
                m * m
            ));
        }
        let ambient_eigenbasis = plan.ambient_eigenbasis();
        let psi = floored_inverse_divided_differences(&plan.evals, plan.floor);
        let psi_values = psi.as_slice().expect("Jeffreys kernel is contiguous");
        let mut aw_rows = rows.clone();
        for mut aw_row in aw_rows.axis_iter_mut(ndarray::Axis(0)) {
            for (aw_out, &psi_value) in aw_row.iter_mut().zip(psi_values) {
                *aw_out = psi_value * *aw_out;
            }
        }
        Ok(Some(JeffreysHphiDriftBase {
            p,
            m,
            ambient_eigenbasis,
            evals: plan.evals,
            floor: plan.floor,
            gate_weight: plan.gate_weight,
            floor_in_relative_regime: plan.floor_in_relative_regime,
            idx_min: plan.idx_min,
            idx_max: plan.idx_max,
            information_rounding_band: plan.information_rounding_band,
            assembly_band: plan.assembly_band,
            a_rows: rows,
            aw_rows,
            divided_differences: std::sync::OnceLock::new(),
            weighted_gram: std::sync::OnceLock::new(),
        }))
    }

    /// Shared reduction: from the `p` first-directional derivatives `{Hdot[e_a]}`
    /// (however they were obtained) and the fixed `(H, Z_J)`, build the prepared
    /// β-fixed drift base. Reproduces EXACTLY the value-path reduced information,
    /// conditioning gate, and floored pseudo-inverse so the derivative stays
    /// consistent with the `H_Φ` the objective uses.
    fn from_plan_axis_derivatives(
        plan: JointJeffreysPlan,
        hdots: Vec<Array2<f64>>,
    ) -> Result<Option<JeffreysHphiDriftBase>, String> {
        let p = plan.coefficient_dim();
        let m = plan.reduced_dim;
        for hdot in &hdots {
            if hdot.nrows() != p || hdot.ncols() != p {
                return Err(format!(
                    "JeffreysHphiDriftBase: Hdot[e_a] shape {}x{} != {p}x{p}",
                    hdot.nrows(),
                    hdot.ncols()
                ));
            }
        }
        let z_owned = plan.z_j;
        let evals = plan.evals;
        let evecs = plan.evecs;
        let floor = plan.floor;
        let gate_weight = plan.gate_weight;
        let floor_in_relative_regime = plan.floor_in_relative_regime;
        let idx_min = plan.idx_min;
        let idx_max = plan.idx_max;
        let information_rounding_band = plan.information_rounding_band;
        let assembly_band = plan.assembly_band;
        let psi = floored_inverse_divided_differences(&evals, floor);
        let ambient_eigenbasis = z_owned.dot(&evecs);
        // The β-FIXED per-axis base: `Ṽ_a = Vᵀ D_a V` and `Ψ ∘ Ṽ_a`, formed from
        // the `p` supplied first directional derivatives `Hdot[e_a]`. The per-axis
        // reduction (`Ṽ_a = sym((Z_J V)ᵀ Hdot[e_a] (Z_J V))` + row writes) is
        // INDEPENDENT across axes and writes into the DISJOINT row `a` of
        // `a_rows`/`aw_rows`, so fanning it over rayon is deterministic (there is
        // no cross-axis reduction). The fused ambient eigenbasis makes the
        // dominant congruence two dense GEMMs per axis instead of separately
        // reducing through `Z_J` and rotating through `V`.
        let mut a_rows = Array2::<f64>::zeros((p, m * m));
        let mut aw_rows = Array2::<f64>::zeros((p, m * m));
        {
            use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
            let hdots: Vec<Array2<f64>> = hdots;
            a_rows
                .axis_iter_mut(ndarray::Axis(0))
                .into_par_iter()
                .zip(aw_rows.axis_iter_mut(ndarray::Axis(0)).into_par_iter())
                .zip(hdots.into_par_iter())
                .for_each(|((mut a_row, mut aw_row), hdot_a)| {
                    gam_problem::with_nested_parallel(|| {
                        let a_a =
                            symmetric_basis_contraction(hdot_a.view(), ambient_eigenbasis.view());
                        let a_values = a_a
                            .as_slice()
                            .expect("reduced axis derivative is contiguous");
                        let psi_values = psi.as_slice().expect("Jeffreys kernel is contiguous");
                        for (((a_out, aw_out), &a_value), &psi_value) in a_row
                            .iter_mut()
                            .zip(aw_row.iter_mut())
                            .zip(a_values)
                            .zip(psi_values)
                        {
                            *a_out = a_value;
                            *aw_out = psi_value * a_value;
                        }
                    });
                });
        }
        Ok(Some(JeffreysHphiDriftBase {
            p,
            m,
            ambient_eigenbasis,
            evals,
            floor,
            gate_weight,
            floor_in_relative_regime,
            idx_min,
            idx_max,
            information_rounding_band,
            assembly_band,
            a_rows,
            aw_rows,
            divided_differences: std::sync::OnceLock::new(),
            weighted_gram: std::sync::OnceLock::new(),
        }))
    }

    /// Per-direction drift `D[gate·H_Φ_raw]` reusing the prepared base. Only the
    /// `δ`-dependent perturbation is evaluated here: the reduced perturbation
    /// `Ḋ = Z_Jᵀ pert_h Z_J` and, per axis, `∂D_a = Z_Jᵀ pert_hessian_dir(e_a) Z_J`
    /// (the genuinely `δ`-dependent second directional derivatives). Returns an
    /// error when the family does not expose the exact second
    /// derivative on some axis.  An active Jeffreys term cannot silently replace
    /// a missing curvature drift by zero: doing so manufactures an inexact outer
    /// Hessian while still advertising an analytic one.
    pub(crate) fn perturbation_derivative<PertFn>(
        &self,
        pert_h: &Array2<f64>,
        pert_hessian_dir: PertFn,
    ) -> Result<Array2<f64>, String>
    where
        PertFn: Fn(&Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
    {
        let p = self.p;
        // Acquire the `p` second-directional axis matrices `{H²dot[δ,e_a]}` via the
        // per-axis closure (the parallel sweep preserved from before the batched
        // hook). The first `None` ⇒ the family lacks the exact second derivative
        // on some axis is a derivative-contract error, not a zero derivative.
        let pert_hdots: Vec<Array2<f64>> = {
            use rayon::iter::{IntoParallelIterator, ParallelIterator};
            let results: Vec<Result<Option<Array2<f64>>, String>> = (0..p)
                .into_par_iter()
                .map(|a| {
                    let mut axis = Array1::<f64>::zeros(p);
                    axis[a] = 1.0;
                    gam_problem::with_nested_parallel(|| pert_hessian_dir(&axis))
                })
                .collect();
            let mut pert_hdots = Vec::with_capacity(p);
            for result in results {
                match result? {
                    Some(h2) => pert_hdots.push(h2),
                    None => {
                        return Err(
                            "JeffreysHphiDriftBase::perturbation_derivative: active Jeffreys \
                             curvature requires a second directional information derivative for \
                             every coefficient axis"
                                .to_string(),
                        );
                    }
                }
            }
            pert_hdots
        };
        self.perturbation_derivative_from_axis_matrices(pert_h, &pert_hdots)
    }

    /// Batched-axes variant of `Self::perturbation_derivative`: the caller
    /// supplies the full all-axes object `{H²dot[δ,e_a]}_{a=0..p}` in ONE shot
    /// (e.g. via the row-kernel BLAS-3
    /// `second_directional_derivative_all_axes_dense_override`), avoiding the `p`
    /// independent full-data second-directional sweeps the per-axis closure runs.
    /// `None` is a derivative-contract error: the active term's drift is unknown,
    /// not zero. The reduction from the axis
    /// matrices onward is shared with (and bit-identical to) the per-axis path.
    pub fn perturbation_derivative_batched_axes(
        &self,
        pert_h: &Array2<f64>,
        pert_axis_matrices: Option<Vec<Array2<f64>>>,
    ) -> Result<Array2<f64>, String> {
        let p = self.p;
        let Some(pert_hdots) = pert_axis_matrices else {
            return Err(
                "JeffreysHphiDriftBase::perturbation_derivative_batched_axes: active Jeffreys \
                 curvature requires second directional information derivatives"
                    .to_string(),
            );
        };
        if pert_hdots.len() != p {
            return Err(format!(
                "JeffreysHphiDriftBase::perturbation_derivative_batched_axes: got {} axis \
                 matrices, expected {p}",
                pert_hdots.len()
            ));
        }
        self.perturbation_derivative_from_axis_matrices(pert_h, &pert_hdots)
    }

}

/// Shared core for the joint-Jeffreys curvature perturbation derivative
/// `D[gate·H_Φ_raw]`, given a perturbation that acts on `H_joint` through `pert_h`
/// (a `p×p` matrix `∂H_joint`) and on each axis derivative `D_a` through
/// `pert_hessian_dir(e_a)` (a `p×p` matrix `∂Hdot[e_a]`). `base_hessian_dir(e_a)`
/// supplies the unperturbed `Hdot[e_a]` that forms the base `M_a = K D_a`.
///
/// Both the mode-response drift (perturbation `Hdot[δ]`, `H²dot[δ,e_a]`) and the
/// explicit ρ-derivative (perturbation `∂_ρ H_joint`, `∂_ρ Hdot[e_a]`) are
/// instances. It reproduces the value path's reduced information, smooth
/// conditioning gate, and floored pseudo-inverse, and differentiates the gate
/// (`(D gate)·H_Φ_raw`) so the result is consistent with the gated `H_Φ` the
/// objective folds into `½ log|H+S_λ+H_Φ|`. With `K = H_id⁻¹` the floored
/// pseudo-inverse, `M_a = K D_a`, `H_Φ_raw[a,b] = ½⟨vec M_a, vec M_b⟩`:
///   * `δK = −K Ḋ K`, `Ḋ = Z_Jᵀ (∂H_joint) Z_J` (exact on the unfloored spectrum,
///     matching the value path; the floored-spectrum divided-difference correction
///     is the same residual the value/gradient pair already carries),
///   * `δM_a = −K Ḋ M_a + K (Z_Jᵀ ∂Hdot[e_a] Z_J)`,
///   * `δH_Φ_raw[a,b] = ½(⟨δM_a, M_b⟩ + ⟨M_a, δM_b⟩)`.
///
/// This is the single-perturbation entry point used by the explicit-ρ-derivative
/// path; it prepares a [`JeffreysHphiDriftBase`] and applies one perturbation.
/// The batched mode-response drift instead prepares the base ONCE and applies it
/// across every direction (see `custom_family_outer_jeffreys_hphi_drift_batched`).
pub fn joint_jeffreys_hphi_perturbation_derivative<BaseFn, PertFn>(
    h_joint: ArrayView2<'_, f64>,
    z_j: ArrayView2<'_, f64>,
    base_hessian_dir: BaseFn,
    pert_h: &Array2<f64>,
    pert_hessian_dir: PertFn,
) -> Result<Array2<f64>, String>
where
    BaseFn: Fn(&Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
    PertFn: Fn(&Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
{
    let p = h_joint.nrows();
    match JeffreysHphiDriftBase::prepare(h_joint, z_j, base_hessian_dir)? {
        // Gated out / no exact first derivative ⇒ H_Φ ≡ 0 in a neighborhood ⇒
        // its derivative vanishes (byte-identical to the released zero return).
        None => Ok(Array2::zeros((p, p))),
        Some(base) => base.perturbation_derivative(pert_h, pert_hessian_dir),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// The value's slope is `floored_inverse` on every branch, and the value, its
    /// rate along a drift, the floor channel and the curvature match hand values.
    #[test]
    fn gated_spectral_sum_and_its_derivatives_match_closed_forms() {
        let floor = 1e-3_f64;
        // One point inside each C¹ branch, away from the knots.
        let cap = jeffreys_cap(floor);
        for lam in [cap * 4.0, (floor + cap) * 0.5, floor * 0.5, -0.7_f64] {
            let h = 1e-7 * lam.abs().max(1e-3);
            let fd = (jeffreys_antiderivative(lam + h, floor)
                - jeffreys_antiderivative(lam - h, floor))
                / (2.0 * h);
            let slope = floored_inverse(lam, floor);
            assert!(
                (fd - slope).abs() <= 1e-4 * slope.abs().max(1.0),
                "slope at {lam}: difference {fd}, analytic {slope}"
            );
        }
        // λ = (4, ½), G = ¾: Φ = ⅜(ln 4 + ln ½), and d = (¼, 2) against the
        // diagonal (1, 3) gives ⅜ · 6.25.
        let evals = array![4.0_f64, 0.5];
        let gate = 0.75;
        let drifts = [
            array![[1.0, 0.2], [0.2, 3.0]],
            array![[2.0, 0.5], [0.5, 1.0]],
        ];
        let value = gated_spectral_sum(&evals, floor, gate);
        assert!((value - 0.375 * 2.0_f64.ln()).abs() < 1e-12);
        let rate = gated_spectral_rate(&evals, floor, gate, &drifts[0], 0.0);
        assert!((rate - 2.34375).abs() < 1e-12);
        let psi = floored_inverse_divided_differences(&evals, floor);
        let curvature = divided_difference_curvature(&psi, gate, &drifts);
        for (index, want) in [
            ((0, 0), 13.5384375),
            ((0, 1), 4.584375),
            ((1, 0), 4.584375),
            ((1, 1), 1.6875),
        ] {
            assert!((curvature[index] - want).abs() < 1e-12, "{index:?}");
        }
        // Below the floor, ∂_floor g at λ = (½, ¼)·floor is (500, 750).
        let below = array![0.5 * floor, 0.25 * floor];
        let rate = gated_spectral_rate(&below, floor, gate, &Array2::zeros((2, 2)), 2.0e-4);
        assert!((rate - 0.375 * 1250.0 * 2.0e-4).abs() < 1e-12);
    }

    // gam#2894: the λ–floor partials of the capped inverse, read only by their finite-difference pin.

    /// `∂³d/∂λ∂floor²` of the floored inverse (gam#2894): nonzero only on the saturating negative
    /// branch, `(6w' + 6t·w'' + t²·w''')/floor⁴`.
    #[inline]
    pub(crate) fn floored_inverse_lambda_floor_second_sensitivity(lam: f64, floor: f64) -> f64 {
        if lam >= 0.0 {
            0.0
        } else {
            let profile = BottomProfile::new(lam, floor);
            (6.0 * profile.monomial(0, 1) + 6.0 * profile.monomial(1, 2) + profile.monomial(2, 3))
                / floor.powi(4)
        }
    }

    /// `∂³d/∂λ²∂floor` of the floored inverse (gam#2894): `6/λ⁴` on a floor-bound top saturation
    /// (`0` on a gate-bound one), `0` in the log window and on the plateau, and
    /// `−(3w'' + t·w''')/floor⁴` on the saturating negative branch.
    #[inline]
    pub(crate) fn floored_inverse_lambda_lambda_floor_sensitivity(lam: f64, floor: f64) -> f64 {
        let cap = jeffreys_cap(floor);
        if lam >= cap {
            if cap > CONDITIONING_GATE_ABSOLUTE_CLEAR {
                6.0 / lam.powi(4)
            } else {
                0.0
            }
        } else if lam >= 0.0 {
            0.0
        } else {
            let profile = BottomProfile::new(lam, floor);
            -(3.0 * profile.monomial(0, 2) + profile.monomial(1, 3)) / floor.powi(4)
        }
    }

    /// Relative disagreement of the frozen-policy Jeffreys Hessian
    /// (`H_Φ + completion`) and of the motion-completed one with central
    /// differences of the value-path gradient, for an information `H(β)` with
    /// closed-form first and second β-derivatives (gam#1082).
    fn jeffreys_hessian_errors_1082<I, F, S>(
        beta: &Array1<f64>,
        information: I,
        first: F,
        second: S,
    ) -> (bool, f64, f64)
    where
        I: Fn(&Array1<f64>) -> Array2<f64> + Sync,
        F: Fn(&Array1<f64>, &Array1<f64>) -> Array2<f64> + Sync,
        S: Fn(&Array1<f64>, &Array1<f64>, &Array1<f64>) -> Array2<f64> + Sync,
    {
        let p = beta.len();
        let z = Array2::<f64>::eye(p);
        let term = |b: &Array1<f64>| {
            let h = information(b);
            joint_jeffreys_term(h.view(), z.view(), |d: &Array1<f64>| Ok(Some(first(b, d))))
                .expect("Jeffreys term")
        };
        let h = information(beta);
        let plan = JointJeffreysPlan::prepare(h.view(), z.view()).expect("Jeffreys plan");
        let (_, _, hphi) = term(beta);
        let completion = joint_jeffreys_second_order_completion(
            h.view(),
            z.view(),
            |u: &Array1<f64>, v: &Array1<f64>| Ok(Some(second(beta, u, v))),
        )
        .expect("completion")
        .expect("completion present");
        let hdots: Vec<Array2<f64>> = (0..p)
            .map(|a| {
                let mut axis = Array1::<f64>::zeros(p);
                axis[a] = 1.0;
                first(beta, &axis)
            })
            .collect();
        let motion = plan.hessian_motion(&hdots).expect("Hessian motion");
        let completed = joint_jeffreys_second_order_completion_with_motion(
            h.view(),
            z.view(),
            |u: &Array1<f64>, v: &Array1<f64>| Ok(Some(second(beta, u, v))),
            &motion,
        )
        .expect("motion-completed completion")
        .expect("motion-completed completion present");
        // The contracted-hook route carries the same motion as an ambient weight;
        // it must be the span weight lifted through `Z_J`.
        let lifted = z.dot(&motion.extra_reduced_weight).dot(&z.t());
        let max_abs = |m: &Array2<f64>| m.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        assert!(
            max_abs(&(&lifted - &motion.extra_trace_weight))
                <= 1e-12 * max_abs(&motion.extra_trace_weight).max(1.0),
            "ambient and span motion weights disagree"
        );
        let frozen = &hphi + &completion;
        let exact = &hphi + &completed;
        let step = 1e-5;
        let mut negative_hessian = Array2::<f64>::zeros((p, p));
        for a in 0..p {
            let mut offset = Array1::<f64>::zeros(p);
            offset[a] = step;
            let (_, plus, _) = term(&(beta + &offset));
            let (_, minus, _) = term(&(beta - &offset));
            negative_hessian
                .column_mut(a)
                .assign(&((&plus - &minus) / (-2.0 * step)));
        }
        let scale = max_abs(&negative_hessian).max(1e-12);
        (
            plan.hessian_motion_active(),
            max_abs(&(&frozen - &negative_hessian)) / scale,
            max_abs(&(&exact - &negative_hessian)) / scale,
        )
    }

    /// Relative disagreement of the mode-response curvature drift — without and with
    /// the motion drift — against central differences of the motion-completed
    /// curvature `H_Φ + completion` along `u`, applied to `v` (gam#1082). `first`,
    /// `second` and `third` are the closed-form first, second and third β-derivatives
    /// of the information.
    fn jeffreys_curvature_drift_errors_1082<I, F, S, T>(
        beta: &Array1<f64>,
        information: I,
        first: F,
        second: S,
        third: T,
    ) -> (bool, f64, f64)
    where
        I: Fn(&Array1<f64>) -> Array2<f64> + Sync,
        F: Fn(&Array1<f64>, &Array1<f64>) -> Array2<f64> + Sync,
        S: Fn(&Array1<f64>, &Array1<f64>, &Array1<f64>) -> Array2<f64> + Sync,
        T: Fn(&Array1<f64>, &Array1<f64>, &Array1<f64>, &Array1<f64>) -> Array2<f64> + Sync,
    {
        let p = beta.len();
        let z = Array2::<f64>::eye(p);
        let axis = |a: usize| {
            let mut e = Array1::<f64>::zeros(p);
            e[a] = 1.0;
            e
        };
        let curvature = |b: &Array1<f64>| -> Array2<f64> {
            let h = information(b);
            let (_, _, hphi) =
                joint_jeffreys_term(h.view(), z.view(), |d: &Array1<f64>| Ok(Some(first(b, d))))
                    .expect("Jeffreys term");
            let plan = JointJeffreysPlan::prepare(h.view(), z.view()).expect("Jeffreys plan");
            let hdots: Vec<Array2<f64>> = (0..p).map(|a| first(b, &axis(a))).collect();
            let motion = plan.hessian_motion(&hdots).expect("Hessian motion");
            let completion = joint_jeffreys_second_order_completion_with_motion(
                h.view(),
                z.view(),
                |x: &Array1<f64>, y: &Array1<f64>| Ok(Some(second(b, x, y))),
                &motion,
            )
            .expect("completion")
            .expect("completion present");
            &hphi + &completion
        };
        let u = Array1::from_shape_fn(p, |i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.45);
        let v = Array1::from_shape_fn(p, |i| ((i * 5 + 1) % 13) as f64 / 13.0 - 0.5);
        let h = information(beta);
        let hdots: Vec<Array2<f64>> = (0..p).map(|a| first(beta, &axis(a))).collect();
        let base = JeffreysHphiDriftBase::prepare_with_axes(h.view(), z.view(), hdots)
            .expect("drift base")
            .expect("active drift base");
        let pert_h = first(beta, &u);
        let axes_u: Vec<Array2<f64>> = (0..p).map(|a| second(beta, &u, &axis(a))).collect();
        let axes_v: Vec<Array2<f64>> = (0..p).map(|a| second(beta, &v, &axis(a))).collect();
        let moving: Vec<Array2<f64>> = (0..p).map(|a| third(beta, &u, &v, &axis(a))).collect();
        let hphi_drift = base
            .perturbation_derivative_batched_axes(&pert_h, Some(axes_u.clone()))
            .expect("H_Φ drift");
        let frozen = hphi_drift.dot(&v)
            + base
                .completion_drift_from_rows(
                    &symmetric_basis_contraction(pert_h.view(), base.ambient_eigenbasis.view()),
                    &base.rotate_axis_rows(&axes_v).expect("rotated H²[v,·] rows"),
                    &base.rotate_axis_rows(&moving).expect("rotated H³[u,v,·] rows"),
                )
                .expect("frozen completion drift");
        let exact = hphi_drift.dot(&v)
            + base
                .completion_drift_action_from_rotated(
                    &v,
                    &pert_h,
                    &base.rotate_axes(&axes_v).expect("rotated H²[v,·]"),
                    Some(&base.rotate_axes(&axes_u).expect("rotated H²[u,·]")),
                    &base.rotate_axes(&moving).expect("rotated H³[u,v,·]"),
                )
                .expect("motion-completed drift");
        let step = 1e-5;
        let fd = (curvature(&(beta + &(&u * step))).dot(&v) - curvature(&(beta - &(&u * step))).dot(&v))
            / (2.0 * step);
        let max_abs = |x: &Array1<f64>| x.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let scale = max_abs(&fd).max(1e-12);
        (
            base.hessian_motion_active(),
            max_abs(&(&frozen - &fd)) / scale,
            max_abs(&(&exact - &fd)) / scale,
        )
    }

    /// gam#1082: inside the gate's transition band the outer Hessian's mode response
    /// reads the drift of the motion-completed curvature. The frozen-policy drift must
    /// miss it; with the motion drift it matches central differences.
    #[test]
    fn jeffreys_motion_drift_completes_the_gate_band_curvature_drift_1082() {
        let rows = array![
            [1.0, 0.2, -0.3],
            [1.0, -0.5, 0.4],
            [1.0, 0.9, 0.1],
            [1.0, -0.1, -0.8],
            [1.0, 0.6, 0.7],
            [1.0, -0.7, -0.2],
        ];
        let beta = array![0.1, -0.2, 0.3];
        let raw = |b: &Array1<f64>, directions: &[&Array1<f64>]| {
            let mut h = Array2::<f64>::zeros((3, 3));
            for x in rows.rows() {
                let mut weight = x.dot(b).exp();
                for direction in directions {
                    weight *= x.dot(*direction);
                }
                for i in 0..3 {
                    for j in 0..3 {
                        h[[i, j]] += weight * x[i] * x[j];
                    }
                }
            }
            h
        };
        let (evals, _) = raw(&beta, &[]).eigh(Side::Lower).expect("fixture spectrum");
        let lambda_min = evals.iter().copied().fold(f64::INFINITY, f64::min);
        let scale = 4.0 / lambda_min;
        let (active, frozen_error, exact_error) = jeffreys_curvature_drift_errors_1082(
            &beta,
            |b| raw(b, &[]).mapv(|value| scale * value),
            |b, d| raw(b, &[d]).mapv(|value| scale * value),
            |b, x, y| raw(b, &[x, y]).mapv(|value| scale * value),
            |b, x, y, w| raw(b, &[x, y, w]).mapv(|value| scale * value),
        );
        assert!(active, "the fixture must sit inside the gate's transition band");
        assert!(
            frozen_error > 1e-6 && frozen_error > 10.0 * exact_error,
            "positive control: the frozen-policy drift must miss the motion drift \
             (frozen rel {frozen_error:e}, motion-completed rel {exact_error:e})"
        );
        assert!(
            exact_error < 1e-5,
            "motion-completed curvature drift vs finite differences: rel {exact_error:e} \
             (frozen rel {frozen_error:e})"
        );
    }

    /// gam#1082: under a moving relative floor the drift of the completed curvature
    /// carries the floor's third-order channels.
    #[test]
    fn jeffreys_motion_drift_completes_the_moving_floor_curvature_drift_1082() {
        let rows = array![[1.0, 0.3], [1.0, -0.6], [1.0, 0.8], [1.0, -0.2], [1.0, 0.5]];
        let beta = array![0.2, -0.1, 0.4];
        let ghost = 1e-13;
        let raw = |b: &Array1<f64>, directions: &[&Array1<f64>]| {
            let mut h = Array2::<f64>::zeros((3, 3));
            for x in rows.rows() {
                let mut weight = (x[0] * b[0] + x[1] * b[1]).exp();
                for direction in directions {
                    weight *= x[0] * direction[0] + x[1] * direction[1];
                }
                for i in 0..2 {
                    for j in 0..2 {
                        h[[i, j]] += weight * x[i] * x[j];
                    }
                }
            }
            let mut tail = ghost * b[2].exp();
            for direction in directions {
                tail *= direction[2];
            }
            h[[2, 2]] += tail;
            h
        };
        let (active, frozen_error, exact_error) = jeffreys_curvature_drift_errors_1082(
            &beta,
            |b| raw(b, &[]),
            |b, d| raw(b, &[d]),
            |b, x, y| raw(b, &[x, y]),
            |b, x, y, w| raw(b, &[x, y, w]),
        );
        assert!(active, "a below-floor eigenvalue must activate the floor motion");
        assert!(
            frozen_error > 1e-6 && frozen_error > 10.0 * exact_error,
            "positive control: the frozen-policy drift must miss the floor motion drift \
             (frozen rel {frozen_error:e}, motion-completed rel {exact_error:e})"
        );
        assert!(
            exact_error < 1e-4,
            "motion-completed curvature drift vs finite differences: rel {exact_error:e} \
             (frozen rel {frozen_error:e})"
        );
    }

    /// gam#2894: every column of the completion drift matrix equals the motion-completed
    /// completion drift action along that axis. Both sides are exact algebra on the same
    /// information derivatives, so they agree to roundoff. Returns
    /// `(motion active, max |matrix|, relative error)`.
    fn jeffreys_completion_drift_matrix_errors_2894<I, F, S, T>(
        beta: &Array1<f64>,
        information: I,
        first: F,
        second: S,
        third: T,
    ) -> (bool, f64, f64)
    where
        I: Fn(&Array1<f64>) -> Array2<f64>,
        F: Fn(&Array1<f64>, &Array1<f64>) -> Array2<f64>,
        S: Fn(&Array1<f64>, &Array1<f64>, &Array1<f64>) -> Array2<f64>,
        T: Fn(&Array1<f64>, &Array1<f64>, &Array1<f64>, &Array1<f64>) -> Array2<f64>,
    {
        let p = beta.len();
        let z = Array2::<f64>::eye(p);
        let axis = |a: usize| {
            let mut e = Array1::<f64>::zeros(p);
            e[a] = 1.0;
            e
        };
        let u = Array1::from_shape_fn(p, |i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.45);
        let hdots: Vec<Array2<f64>> = (0..p).map(|a| first(beta, &axis(a))).collect();
        let base = JeffreysHphiDriftBase::prepare_with_axes(information(beta).view(), z.view(), hdots)
            .expect("drift base")
            .expect("active drift base");
        let pert_u = first(beta, &u);
        let second_u = base
            .rotate_axes(&(0..p).map(|a| second(beta, &u, &axis(a))).collect::<Vec<_>>())
            .expect("rotated H²[u,·]");
        let contract = |weight: &Array2<f64>, derivative: &dyn Fn(usize, usize) -> Array2<f64>| {
            let mut out = Array2::<f64>::zeros((p, p));
            for a in 0..p {
                for b in 0..p {
                    out[[a, b]] = (weight * &derivative(a, b)).sum();
                }
            }
            Ok::<Array2<f64>, String>(out)
        };
        let contracted =
            |weight: &Array2<f64>| contract(weight, &|a, b| second(beta, &axis(a), &axis(b)));
        let contracted_along_u =
            |weight: &Array2<f64>| contract(weight, &|a, b| third(beta, &u, &axis(a), &axis(b)));
        let matrix = base
            .completion_drift_matrix(&pert_u, Some(&second_u), &contracted, &contracted_along_u)
            .expect("completion drift matrix");
        let mut largest = 0.0_f64;
        let mut worst = 0.0_f64;
        for b in 0..p {
            let v = axis(b);
            let axes_v = base
                .rotate_axes(&(0..p).map(|a| second(beta, &v, &axis(a))).collect::<Vec<_>>())
                .expect("rotated H²[v,·]");
            let moving = base
                .rotate_axes(&(0..p).map(|a| third(beta, &u, &v, &axis(a))).collect::<Vec<_>>())
                .expect("rotated H³[u,v,·]");
            let column = base
                .completion_drift_action_from_rotated(&v, &pert_u, &axes_v, Some(&second_u), &moving)
                .expect("motion-completed completion drift");
            for a in 0..p {
                largest = largest.max(column[a].abs());
                worst = worst.max((matrix[[a, b]] - column[a]).abs());
            }
        }
        (base.hessian_motion_active(), largest, worst / largest.max(1e-300))
    }

    /// gam#2894: inside the gate's transition band the completion drift matrix carries the
    /// gate motion's weights and remainder drift, column for column.
    #[test]
    fn jeffreys_completion_drift_matrix_matches_the_drift_action_in_the_gate_band_2894() {
        let rows = array![
            [1.0, 0.2, -0.3],
            [1.0, -0.5, 0.4],
            [1.0, 0.9, 0.1],
            [1.0, -0.1, -0.8],
            [1.0, 0.6, 0.7],
            [1.0, -0.7, -0.2],
        ];
        let beta = array![0.1, -0.2, 0.3];
        let raw = |b: &Array1<f64>, directions: &[&Array1<f64>]| {
            let mut h = Array2::<f64>::zeros((3, 3));
            for x in rows.rows() {
                let mut weight = x.dot(b).exp();
                for direction in directions {
                    weight *= x.dot(*direction);
                }
                for i in 0..3 {
                    for j in 0..3 {
                        h[[i, j]] += weight * x[i] * x[j];
                    }
                }
            }
            h
        };
        let (evals, _) = raw(&beta, &[]).eigh(Side::Lower).expect("fixture spectrum");
        let lambda_min = evals.iter().copied().fold(f64::INFINITY, f64::min);
        let scale = 4.0 / lambda_min;
        let (active, magnitude, error) = jeffreys_completion_drift_matrix_errors_2894(
            &beta,
            |b| raw(b, &[]).mapv(|value| scale * value),
            |b, d| raw(b, &[d]).mapv(|value| scale * value),
            |b, x, y| raw(b, &[x, y]).mapv(|value| scale * value),
            |b, x, y, w| raw(b, &[x, y, w]).mapv(|value| scale * value),
        );
        assert!(active, "the fixture must sit inside the gate's transition band");
        assert!(magnitude > 1e-8, "the fixture must exercise a nonzero completion drift");
        assert!(error < 1e-8, "completion drift matrix vs drift action: rel {error:e}");
    }

    /// gam#2894: under a moving relative floor the completion drift matrix carries the floor
    /// motion's channels, column for column.
    #[test]
    fn jeffreys_completion_drift_matrix_matches_the_drift_action_under_a_moving_floor_2894() {
        let rows = array![[1.0, 0.3], [1.0, -0.6], [1.0, 0.8], [1.0, -0.2], [1.0, 0.5]];
        let beta = array![0.2, -0.1, 0.4];
        let ghost = 1e-13;
        let raw = |b: &Array1<f64>, directions: &[&Array1<f64>]| {
            let mut h = Array2::<f64>::zeros((3, 3));
            for x in rows.rows() {
                let mut weight = (x[0] * b[0] + x[1] * b[1]).exp();
                for direction in directions {
                    weight *= x[0] * direction[0] + x[1] * direction[1];
                }
                for i in 0..2 {
                    for j in 0..2 {
                        h[[i, j]] += weight * x[i] * x[j];
                    }
                }
            }
            let mut tail = ghost * b[2].exp();
            for direction in directions {
                tail *= direction[2];
            }
            h[[2, 2]] += tail;
            h
        };
        let (active, magnitude, error) = jeffreys_completion_drift_matrix_errors_2894(
            &beta,
            |b| raw(b, &[]),
            |b, d| raw(b, &[d]),
            |b, x, y| raw(b, &[x, y]),
            |b, x, y, w| raw(b, &[x, y, w]),
        );
        assert!(active, "a below-floor eigenvalue must activate the floor motion");
        assert!(magnitude > 1e-8, "the fixture must exercise a nonzero completion drift");
        assert!(error < 1e-8, "completion drift matrix vs drift action: rel {error:e}");
    }

    /// gam#2905: the complete second completion drift matrix, frozen policy and gate/floor
    /// motion, against central differences of the first completion drift matrix along `w`, with
    /// the drift base re-prepared at every perturbed β. The reference is the Richardson
    /// extrapolation of central differences at `h` and `2h`. Its measured error bar is four times
    /// its disagreement with the same extrapolation one octave coarser (`2h`, `4h`), plus `1e-9`
    /// of the reference for a coincidentally small disagreement. Returns `(motion active,
    /// max |matrix|, max |matrix − reference|, measured bar, max |reference|,
    /// max |zeroed-motion control − reference|)`.
    fn jeffreys_complete_second_drift_matrix_errors_2905<I, F, S, T, Q>(
        beta: &Array1<f64>,
        information: I,
        first: F,
        second: S,
        third: T,
        fourth: Q,
    ) -> (bool, f64, f64, f64, f64, f64)
    where
        I: Fn(&Array1<f64>) -> Array2<f64>,
        F: Fn(&Array1<f64>, &Array1<f64>) -> Array2<f64>,
        S: Fn(&Array1<f64>, &Array1<f64>, &Array1<f64>) -> Array2<f64>,
        T: Fn(&Array1<f64>, &Array1<f64>, &Array1<f64>, &Array1<f64>) -> Array2<f64>,
        Q: Fn(&Array1<f64>, &Array1<f64>, &Array1<f64>, &Array1<f64>, &Array1<f64>) -> Array2<f64>,
    {
        let p = beta.len();
        let z = Array2::<f64>::eye(p);
        let axis = |a: usize| {
            let mut e = Array1::<f64>::zeros(p);
            e[a] = 1.0;
            e
        };
        let u = Array1::from_shape_fn(p, |i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.45);
        let w = Array1::from_shape_fn(p, |i| ((i * 3 + 2) % 7) as f64 / 7.0 - 0.4);
        let base_at = |b: &Array1<f64>| {
            let hdots: Vec<Array2<f64>> = (0..p).map(|a| first(b, &axis(a))).collect();
            JeffreysHphiDriftBase::prepare_with_axes(information(b).view(), z.view(), hdots)
                .expect("drift base")
                .expect("active drift base")
        };
        let contract = |weight: &Array2<f64>, derivative: &dyn Fn(usize, usize) -> Array2<f64>| {
            let mut out = Array2::<f64>::zeros((p, p));
            for a in 0..p {
                for c in 0..p {
                    out[[a, c]] = (weight * &derivative(a, c)).sum();
                }
            }
            Ok::<Array2<f64>, String>(out)
        };
        let drift_matrix_at = |b: &Array1<f64>| {
            let base = base_at(b);
            let second_u = base
                .rotate_axes(&(0..p).map(|a| second(b, &u, &axis(a))).collect::<Vec<_>>())
                .expect("rotated H²[u,·]");
            base.completion_drift_matrix(
                &first(b, &u),
                Some(&second_u),
                &|weight: &Array2<f64>| contract(weight, &|a, c| second(b, &axis(a), &axis(c))),
                &|weight: &Array2<f64>| contract(weight, &|a, c| third(b, &u, &axis(a), &axis(c))),
            )
            .expect("completion drift matrix")
        };
        let base = base_at(beta);
        let rotated = |derivative: &dyn Fn(usize) -> Array2<f64>| {
            base.rotate_axes(&(0..p).map(|a| derivative(a)).collect::<Vec<_>>())
                .expect("rotated axis derivatives")
        };
        let second_u = rotated(&|a| second(beta, &u, &axis(a)));
        let second_w = rotated(&|a| second(beta, &w, &axis(a)));
        let third_uw = rotated(&|a| third(beta, &u, &w, &axis(a)));
        let contracted =
            |weight: &Array2<f64>| contract(weight, &|a, c| second(beta, &axis(a), &axis(c)));
        let along_u =
            |weight: &Array2<f64>| contract(weight, &|a, c| third(beta, &u, &axis(a), &axis(c)));
        let along_w =
            |weight: &Array2<f64>| contract(weight, &|a, c| third(beta, &w, &axis(a), &axis(c)));
        let along_uw = |weight: &Array2<f64>| {
            contract(weight, &|a, c| fourth(beta, &u, &w, &axis(a), &axis(c)))
        };
        let assemble = |second_u: &JeffreysRotatedAxes,
                        second_w: &JeffreysRotatedAxes,
                        third_uw: &JeffreysRotatedAxes| {
            base.completion_second_drift_matrix(
                &first(beta, &u),
                &first(beta, &w),
                &second(beta, &u, &w),
                Some(second_u),
                Some(second_w),
                Some(third_uw),
                &contracted,
                &along_u,
                &along_w,
                &along_uw,
            )
        };
        let matrix =
            assemble(&second_u, &second_w, &third_uw).expect("complete second completion drift matrix");
        // Control: the same assembly with the motion's axis inputs H²[u,·], H²[w,·] and
        // H³[u,w,·] zeroed. Where the motion is active they are load-bearing, so the control
        // must miss the reference by more than the measured bar.
        let zero_axes = rotated(&|_| Array2::<f64>::zeros((p, p)));
        let control =
            assemble(&zero_axes, &zero_axes, &zero_axes).expect("zeroed-motion control matrix");
        let central = |step: f64| {
            (drift_matrix_at(&(beta + &(&w * step))) - drift_matrix_at(&(beta - &(&w * step))))
                / (2.0 * step)
        };
        let step = 1e-5;
        let (fine, middle, wide) = (central(step), central(2.0 * step), central(4.0 * step));
        let reference = (&fine * 4.0 - &middle) / 3.0;
        let coarse = (&middle * 4.0 - &wide) / 3.0;
        let max_abs = |x: &Array2<f64>| x.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let reference_scale = max_abs(&reference);
        let bar = 4.0 * max_abs(&(&reference - &coarse)) + 1e-9 * reference_scale;
        (
            base.hessian_motion_active(),
            max_abs(&matrix),
            max_abs(&(&matrix - &reference)),
            bar,
            reference_scale,
            max_abs(&(&control - &reference)),
        )
    }

    /// gam#2905: inside the gate's transition band the complete second completion drift carries
    /// the gate's fourth partials, the extreme eigenvectors' second drift and the remainder's
    /// second drift, and matches central differences of the first drift matrix.
    #[test]
    fn jeffreys_complete_second_drift_matrix_matches_fd_in_the_gate_band_2905() {
        let rows = array![
            [1.0, 0.2, -0.3],
            [1.0, -0.5, 0.4],
            [1.0, 0.9, 0.1],
            [1.0, -0.1, -0.8],
            [1.0, 0.6, 0.7],
            [1.0, -0.7, -0.2],
        ];
        let beta = array![0.1, -0.2, 0.3];
        let raw = |b: &Array1<f64>, directions: &[&Array1<f64>]| {
            let mut h = Array2::<f64>::zeros((3, 3));
            for x in rows.rows() {
                let mut weight = x.dot(b).exp();
                for direction in directions {
                    weight *= x.dot(*direction);
                }
                for i in 0..3 {
                    for j in 0..3 {
                        h[[i, j]] += weight * x[i] * x[j];
                    }
                }
            }
            h
        };
        let (evals, _) = raw(&beta, &[]).eigh(Side::Lower).expect("fixture spectrum");
        let lambda_min = evals.iter().copied().fold(f64::INFINITY, f64::min);
        let scale = 4.0 / lambda_min;
        let (active, magnitude, gap, bar, reference_scale, control_gap) =
            jeffreys_complete_second_drift_matrix_errors_2905(
            &beta,
            |b| raw(b, &[]).mapv(|value| scale * value),
            |b, d| raw(b, &[d]).mapv(|value| scale * value),
            |b, x, y| raw(b, &[x, y]).mapv(|value| scale * value),
            |b, x, y, t| raw(b, &[x, y, t]).mapv(|value| scale * value),
            |b, x, y, t, s| raw(b, &[x, y, t, s]).mapv(|value| scale * value),
        );
        eprintln!(
            "[#2905 gate-band] motion_active={active} max|D2 completion|={magnitude:e} \
             gap_to_richardson_reference={gap:e} measured_bar={bar:e} rel_error={:e} \
             named_bar=1e-6 zeroed_motion_control_gap={control_gap:e}",
            gap / reference_scale.max(1e-12)
        );
        assert!(active, "the fixture must sit inside the gate's transition band");
        assert!(magnitude > 1e-8, "the fixture must exercise a nonzero second drift");
        assert!(
            bar < 1e-6 * reference_scale,
            "the differences do not resolve #2905's named relative bar 1e-6 (measured bar {bar:e} \
             against max |reference| {reference_scale:e}), so they cannot decide it"
        );
        assert!(
            gap <= bar,
            "complete second completion drift differs from the Richardson reference by {gap:e}, \
             above the differences' measured error {bar:e}"
        );
        assert!(
            control_gap > bar,
            "zeroing H²[u,·], H²[w,·] and H³[u,w,·] leaves the drift within the measured bar \
             ({control_gap:e} <= {bar:e}), so the pin does not exercise the motion's axis inputs"
        );
    }

    /// gam#2905: under a moving relative floor the complete second completion drift carries the
    /// floor's channels to fourth order and matches central differences of the first drift
    /// matrix.
    #[test]
    fn jeffreys_complete_second_drift_matrix_matches_fd_under_a_moving_floor_2905() {
        let rows = array![[1.0, 0.3], [1.0, -0.6], [1.0, 0.8], [1.0, -0.2], [1.0, 0.5]];
        let beta = array![0.2, -0.1, 0.4];
        let ghost = 1e-13;
        let raw = |b: &Array1<f64>, directions: &[&Array1<f64>]| {
            let mut h = Array2::<f64>::zeros((3, 3));
            for x in rows.rows() {
                let mut weight = (x[0] * b[0] + x[1] * b[1]).exp();
                for direction in directions {
                    weight *= x[0] * direction[0] + x[1] * direction[1];
                }
                for i in 0..2 {
                    for j in 0..2 {
                        h[[i, j]] += weight * x[i] * x[j];
                    }
                }
            }
            let mut tail = ghost * b[2].exp();
            for direction in directions {
                tail *= direction[2];
            }
            h[[2, 2]] += tail;
            h
        };
        let (active, magnitude, gap, bar, reference_scale, control_gap) =
            jeffreys_complete_second_drift_matrix_errors_2905(
            &beta,
            |b| raw(b, &[]),
            |b, d| raw(b, &[d]),
            |b, x, y| raw(b, &[x, y]),
            |b, x, y, t| raw(b, &[x, y, t]),
            |b, x, y, t, s| raw(b, &[x, y, t, s]),
        );
        eprintln!(
            "[#2905 moving-floor] motion_active={active} max|D2 completion|={magnitude:e} \
             gap_to_richardson_reference={gap:e} measured_bar={bar:e} rel_error={:e} \
             named_bar=1e-6 zeroed_motion_control_gap={control_gap:e}",
            gap / reference_scale.max(1e-12)
        );
        assert!(active, "a below-floor eigenvalue must activate the floor motion");
        assert!(magnitude > 1e-8, "the fixture must exercise a nonzero second drift");
        assert!(
            bar < 1e-6 * reference_scale,
            "the differences do not resolve #2905's named relative bar 1e-6 (measured bar {bar:e} \
             against max |reference| {reference_scale:e}), so they cannot decide it"
        );
        assert!(
            gap <= bar,
            "complete second completion drift differs from the Richardson reference by {gap:e}, \
             above the differences' measured error {bar:e}"
        );
        assert!(
            control_gap > bar,
            "zeroing H²[u,·], H²[w,·] and H³[u,w,·] leaves the drift within the measured bar \
             ({control_gap:e} <= {bar:e}), so the pin does not exercise the motion's axis inputs"
        );
    }

    /// gam#1082 negative control: a saturated gate (`λ_min` below the absolute knot,
    /// the ratio clear of the relative band) over a spectrum no eigenvalue of which
    /// sits below the relative floor or at the cap has no motion. The completion is
    /// then exactly the frozen-policy one, which is what keeps families without an
    /// all-axes information hook on today's path.
    #[test]
    fn jeffreys_hessian_motion_is_inactive_on_a_saturated_gate_above_the_floor_1082() {
        let h = array![[1.0e-4, 0.0], [0.0, 1.0]];
        let z = Array2::<f64>::eye(2);
        let plan = JointJeffreysPlan::prepare(h.view(), z.view()).expect("Jeffreys plan");
        assert!(plan.is_active(), "the saturated fixture must keep the term armed");
        assert_eq!(plan.conditioning_gate_weight(), 1.0);
        assert!(
            !plan.hessian_motion_active(),
            "a saturated gate above the floor must not activate the Hessian motion"
        );
    }

    /// gam#1082: inside the conditioning gate's transition band `Φ = G·U` carries
    /// `∇G⊗∇U + ∇U⊗∇G + U·∇²G`, which the frozen-policy curvature omits. A
    /// Poisson-type information `c·Σ_k exp(x_kᵀβ) x_k x_kᵀ` with `c` placing
    /// `λ_min` at 4 (inside the absolute band `[1, 16]`) must miss the
    /// finite-difference Hessian without the motion and match it with it.
    #[test]
    fn jeffreys_hessian_motion_completes_the_gate_band_hessian_1082() {
        let rows = array![
            [1.0, 0.2, -0.3],
            [1.0, -0.5, 0.4],
            [1.0, 0.9, 0.1],
            [1.0, -0.1, -0.8],
            [1.0, 0.6, 0.7],
            [1.0, -0.7, -0.2],
        ];
        let beta = array![0.1, -0.2, 0.3];
        let raw = |b: &Array1<f64>, u: Option<&Array1<f64>>, v: Option<&Array1<f64>>| {
            let mut h = Array2::<f64>::zeros((3, 3));
            for x in rows.rows() {
                let mut weight = x.dot(b).exp();
                if let Some(u) = u {
                    weight *= x.dot(u);
                }
                if let Some(v) = v {
                    weight *= x.dot(v);
                }
                for i in 0..3 {
                    for j in 0..3 {
                        h[[i, j]] += weight * x[i] * x[j];
                    }
                }
            }
            h
        };
        let (evals, _) = raw(&beta, None, None)
            .eigh(Side::Lower)
            .expect("fixture spectrum");
        let lambda_min = evals.iter().copied().fold(f64::INFINITY, f64::min);
        let scale = 4.0 / lambda_min;
        let (active, frozen_error, exact_error) = jeffreys_hessian_errors_1082(
            &beta,
            |b| raw(b, None, None).mapv(|v| scale * v),
            |b, d| raw(b, Some(d), None).mapv(|v| scale * v),
            |b, u, v| raw(b, Some(u), Some(v)).mapv(|v| scale * v),
        );
        assert!(active, "the fixture must sit inside the gate's transition band");
        assert!(
            frozen_error > 1e-3,
            "positive control: the frozen-policy Hessian must miss the gate motion (rel {frozen_error:e})"
        );
        assert!(
            exact_error < 1e-5,
            "motion-completed Jeffreys Hessian vs finite differences: rel {exact_error:e} \
             (frozen-policy rel {frozen_error:e})"
        );
    }

    /// gam#1082: an eigenvalue below the relative floor `REL·λ_max` feels the
    /// floor move with `λ_max(β)`. A third direction the data barely reach, with
    /// its own β-dependence, sits far below that floor while the gate is
    /// saturated, so only the floor's motion separates the frozen-policy Hessian
    /// from the finite-difference one.
    #[test]
    fn jeffreys_hessian_motion_completes_the_moving_floor_hessian_1082() {
        let rows = array![[1.0, 0.3], [1.0, -0.6], [1.0, 0.8], [1.0, -0.2], [1.0, 0.5]];
        let beta = array![0.2, -0.1, 0.4];
        let ghost = 1e-13;
        let raw = |b: &Array1<f64>, u: Option<&Array1<f64>>, v: Option<&Array1<f64>>| {
            let mut h = Array2::<f64>::zeros((3, 3));
            for x in rows.rows() {
                let mut weight = (x[0] * b[0] + x[1] * b[1]).exp();
                if let Some(u) = u {
                    weight *= x[0] * u[0] + x[1] * u[1];
                }
                if let Some(v) = v {
                    weight *= x[0] * v[0] + x[1] * v[1];
                }
                for i in 0..2 {
                    for j in 0..2 {
                        h[[i, j]] += weight * x[i] * x[j];
                    }
                }
            }
            let mut tail = ghost * b[2].exp();
            if let Some(u) = u {
                tail *= u[2];
            }
            if let Some(v) = v {
                tail *= v[2];
            }
            h[[2, 2]] += tail;
            h
        };
        let (active, frozen_error, exact_error) = jeffreys_hessian_errors_1082(
            &beta,
            |b| raw(b, None, None),
            |b, d| raw(b, Some(d), None),
            |b, u, v| raw(b, Some(u), Some(v)),
        );
        assert!(
            active,
            "an eigenvalue below a relative floor must activate the floor motion"
        );
        assert!(
            frozen_error > 1e-3,
            "positive control: the frozen-policy Hessian must miss the floor motion (rel {frozen_error:e})"
        );
        assert!(
            exact_error < 1e-4,
            "motion-completed Jeffreys Hessian vs finite differences: rel {exact_error:e} \
             (frozen-policy rel {frozen_error:e})"
        );
    }

    /// gam#2893: when the information is the Hessian of a scalar, contracting `H''` along the
    /// reduced weight's eigenvectors reproduces the pairwise completion, through the full span
    /// with the gate-band motion active and through a rectangular span.
    #[test]
    fn observed_hessian_completion_matches_the_pairwise_completion_2893() {
        let rows: Array2<f64> = array![
            [1.0, 0.2, -0.3],
            [1.0, -0.5, 0.4],
            [1.0, 0.9, 0.1],
            [1.0, -0.1, -0.8],
            [1.0, 0.6, 0.7],
            [1.0, -0.7, -0.2],
        ];
        let beta: Array1<f64> = array![0.1, -0.2, 0.3];
        // `Σ_k exp(x_kᵀβ) x_k x_kᵀ` and its directional derivatives: the Hessian of `Σ_k exp(x_kᵀβ)`.
        let raw = |u: Option<&Array1<f64>>, v: Option<&Array1<f64>>| {
            let mut h = Array2::<f64>::zeros((3, 3));
            for x in rows.rows() {
                let mut weight = f64::exp(x.dot(&beta));
                if let Some(u) = u {
                    let along_u: f64 = x.dot(u);
                    weight *= along_u;
                }
                if let Some(v) = v {
                    let along_v: f64 = x.dot(v);
                    weight *= along_v;
                }
                for i in 0..3 {
                    for j in 0..3 {
                        h[[i, j]] += weight * x[i] * x[j];
                    }
                }
            }
            h
        };
        let (evals, _) = raw(None, None).eigh(Side::Lower).expect("fixture spectrum");
        let scale = 4.0 / evals.iter().copied().fold(f64::INFINITY, f64::min);
        let h = raw(None, None).mapv(|value| scale * value);
        let second = |u: &Array1<f64>, v: &Array1<f64>| -> Result<Option<Array2<f64>>, String> {
            Ok(Some(raw(Some(u), Some(v)).mapv(|value| scale * value)))
        };
        let max_abs = |m: &Array2<f64>| m.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));

        let z = Array2::<f64>::eye(3);
        let plan = JointJeffreysPlan::prepare(h.view(), z.view()).expect("Jeffreys plan");
        assert!(
            plan.hessian_motion_active(),
            "the fixture must sit inside the gate's transition band"
        );
        let hdots: Vec<Array2<f64>> = (0..3)
            .map(|a| {
                let mut axis = Array1::<f64>::zeros(3);
                axis[a] = 1.0;
                raw(Some(&axis), None).mapv(|value| scale * value)
            })
            .collect();
        let motion = plan.hessian_motion(&hdots).expect("Hessian motion");
        let pairwise =
            joint_jeffreys_second_order_completion_with_motion(h.view(), z.view(), &second, &motion)
                .expect("pairwise completion")
                .expect("pairwise completion present");
        let spanned =
            joint_jeffreys_observed_hessian_completion(h.view(), z.view(), &second, Some(&motion))
                .expect("span-direction completion")
                .expect("span-direction completion present");
        let gap = max_abs(&(&spanned - &pairwise));
        assert!(max_abs(&pairwise) > 0.0, "the gate-band completion must be nonzero");
        assert!(
            gap <= 1e-10 * max_abs(&pairwise),
            "full span with motion: gap {gap:e} against {:e}",
            max_abs(&pairwise)
        );

        let z_rect = array![[1.0, 0.0], [0.5, 1.0], [0.0, 0.25]];
        let pairwise = joint_jeffreys_second_order_completion(h.view(), z_rect.view(), &second)
            .expect("rectangular pairwise completion")
            .expect("rectangular pairwise completion present");
        let spanned =
            joint_jeffreys_observed_hessian_completion(h.view(), z_rect.view(), &second, None)
                .expect("rectangular span-direction completion")
                .expect("rectangular span-direction completion present");
        let gap = max_abs(&(&spanned - &pairwise));
        assert!(max_abs(&pairwise) > 0.0, "the rectangular completion must be nonzero");
        assert!(
            gap <= 1e-10 * max_abs(&pairwise),
            "rectangular span: gap {gap:e} against {:e}",
            max_abs(&pairwise)
        );
    }

    #[test]
    fn fused_ambient_eigenbasis_congruence_matches_two_stage_definition_2612() {
        let matrix = array![
            [2.0, -0.3, 0.7, 0.1],
            [0.2, 1.4, -0.5, 0.9],
            [0.6, -0.8, 3.1, -0.4],
            [0.0, 1.1, -0.2, 2.7],
        ];
        let z = array![
            [1.0, 0.0, 0.0],
            [0.0, 0.8, -0.6],
            [0.0, 0.6, 0.8],
            [0.0, 0.0, 0.0],
        ];
        let v = array![[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0],];

        let reduced_raw = z.t().dot(&matrix.dot(&z));
        let sequential = v
            .t()
            .dot(&((&reduced_raw + &reduced_raw.t()).mapv(|value| 0.5 * value)))
            .dot(&v);
        let ambient_eigenbasis = z.dot(&v);
        let fused = symmetric_basis_contraction(matrix.view(), ambient_eigenbasis.view());

        for (entry, (&actual, &expected)) in fused.iter().zip(sequential.iter()).enumerate() {
            assert!(
                (actual - expected).abs() <= 2.0e-14 * (1.0 + expected.abs()),
                "fused congruence entry {entry}: {actual:.16e} != sequential \
                 definition {expected:.16e}"
            );
        }
    }

    #[test]
    fn inactive_reduced_gate_performs_zero_all_axis_builds() {
        use std::cell::Cell;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // The ambient H has a weak middle axis, but Z_J excludes it.  The exact
        // reduced information is diag(32, 64), which clears both gate ramps.
        // This also pins that laziness is decided from Z_J^T H Z_J, never from
        // an accidental full-span/Z_J=I assumption.
        let h = array![[32.0, 0.0, 0.0], [0.0, 1e-12, 0.0], [0.0, 0.0, 64.0]];
        let z = array![[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]];
        let all_axis_builds = Cell::new(0usize);

        let term = joint_jeffreys_term_batched(h.view(), z.view(), None, || {
            all_axis_builds.set(all_axis_builds.get() + 1);
            Ok(Some(vec![Array2::zeros((3, 3)); 3]))
        })
        .expect("inactive reduced Jeffreys plan");

        assert_eq!(all_axis_builds.get(), 0);
        assert_eq!(term.value, 0.0);
        assert_eq!(term.gradient, Array1::<f64>::zeros(3));
        assert_eq!(term.curvature, Array2::<f64>::zeros((3, 3)));
        // An inactive term forms no score, so it carries no score rounding (#3345).
        assert_eq!(term.score_rounding_band, Array1::<f64>::zeros(3));

        let outer_axis_builds = AtomicUsize::new(0);
        let outer_base = JeffreysHphiDriftBase::prepare(h.view(), z.view(), |_| {
            outer_axis_builds.fetch_add(1, Ordering::Relaxed);
            Ok(Some(Array2::zeros((3, 3))))
        })
        .expect("inactive outer Jeffreys plan");
        assert!(outer_base.is_none());
        assert_eq!(outer_axis_builds.load(Ordering::Relaxed), 0);
    }

    /// On a one-direction span at `λ = 1/2` the absolute gate is saturated (`G = 1`, no
    /// gate motion) and `λ` sits in the log window above the relative floor, so the
    /// score is `∇Φ_k = ½·a_k/λ` with `a_k = zᵀ·Hdot[e_k]·z`, and the kernel is the
    /// confluent `Ψ = d'(λ) = −1/λ²`. The score band `½·|G|·b·|Ψ|·|a_k|` is then exactly
    /// `b·|∇Φ_k|/λ`: the information's rounding `b`, amplified by the inverse curvature
    /// the score divides by (#3345).
    #[test]
    fn score_rounding_band_is_the_closed_form_on_a_one_direction_span_3345() {
        let lambda = 0.5;
        let h = array![[lambda, 0.2], [0.2, 40.0]];
        let z = array![[1.0], [0.0]];
        let hdots = vec![
            array![[0.3, 0.1], [0.1, -2.0]],
            array![[-0.7, 0.4], [0.4, 5.0]],
        ];
        let plan = JointJeffreysPlan::prepare(h.view(), z.view()).expect("Jeffreys plan");
        assert!(plan.is_active(), "a sub-one-observation direction arms the term");
        assert_eq!(plan.conditioning_gate_weight(), 1.0, "the absolute gate is saturated");
        let band = plan.information_rounding_band();
        assert!(
            band > 0.0 && band < 1e3 * f64::EPSILON * lambda,
            "the information band is a positive rounding-scale quantity (band {band:e})"
        );
        let term = joint_jeffreys_term_batched(h.view(), z.view(), None, || Ok(Some(hdots.clone())))
            .expect("active Jeffreys term");
        for (k, hdot) in hdots.iter().enumerate() {
            let expected_gradient = 0.5 * hdot[[0, 0]] / lambda;
            assert!(
                (term.gradient[k] - expected_gradient).abs() <= 4.0 * f64::EPSILON * expected_gradient.abs(),
                "axis {k}: score {} against the closed form {expected_gradient}",
                term.gradient[k]
            );
            let expected_band = band * term.gradient[k].abs() / lambda;
            assert!(
                expected_band > 0.0
                    && (term.score_rounding_band[k] - expected_band).abs() <= 4.0 * f64::EPSILON * expected_band,
                "axis {k}: score band {:e} against the closed form {expected_band:e}",
                term.score_rounding_band[k]
            );
        }
        let scaled = term.clone().scaled(-2.0);
        assert_eq!(
            scaled.score_rounding_band,
            term.score_rounding_band.mapv(|b| 2.0 * b),
            "a strength scales the band by its magnitude"
        );
    }

    /// #2668: a family's entrywise band `B` on the information it hands over enters the
    /// plan as `‖|Z_J|ᵀ·B·|Z_J|‖_F`, once in the information band the score reads and
    /// once in the eigenvalue motion the value's rounding reads. On a one-direction span
    /// the reduced band is the scalar `|z|ᵀB|z|`, and the value bound grows by it in
    /// proportion to its eigensolve share `m·ε·max(λ_max, floor)`.
    #[test]
    fn assembly_band_enters_the_information_and_value_bands_2668() {
        let h = array![[0.5, 0.2], [0.2, 0.9]];
        let z = array![[0.6], [-0.8]];
        let band = array![[1.0e-12, 2.0e-12], [2.0e-12, 3.0e-12]];
        let bare = JointJeffreysPlan::prepare(h.view(), z.view()).expect("bare plan");
        let banded =
            JointJeffreysPlan::prepare_with_assembly_band(h.view(), z.view(), Some(band.view()))
                .expect("banded plan");
        assert!(bare.is_active(), "a sub-one-observation direction arms the term");
        assert_eq!(bare.evals, banded.evals, "the band never moves the spectrum");
        let reduced_band = 0.36 * 1.0e-12 + 2.0 * 0.48 * 2.0e-12 + 0.64 * 3.0e-12;
        let information_growth =
            banded.information_rounding_band() - bare.information_rounding_band();
        assert!(
            (information_growth - reduced_band).abs() <= 8.0 * f64::EPSILON * reduced_band,
            "information band grew by {information_growth:e}, expected {reduced_band:e}"
        );
        let eigensolve_share = f64::EPSILON * bare.lambda_max.abs().max(bare.floor);
        let expected_value_ratio = 1.0 + reduced_band / eigensolve_share;
        let value_ratio = banded.value_roundoff_bound() / bare.value_roundoff_bound();
        assert!(
            (value_ratio - expected_value_ratio).abs() <= 8.0 * f64::EPSILON * expected_value_ratio,
            "value bound grew by {value_ratio}, expected {expected_value_ratio}"
        );
        let refused = JointJeffreysPlan::prepare_with_assembly_band(
            h.view(),
            z.view(),
            Some(array![[1.0, f64::NAN], [0.0, 1.0]].view()),
        );
        assert!(refused.is_err(), "a non-finite band is refused");
    }

    /// Test-only analytic oracle: the per-direction mode-response drift
    /// `D_β H_Φ[δ]` of the Tier-B Jeffreys curvature surrogate. Production now
    /// computes this via the batched H_Φ drift path; this standalone reference
    /// (one `Hdot[δ]` then the perturbation core) backs the FD-vs-analytic check
    /// below. Lives inside `mod tests` because it has no production caller.
    fn joint_jeffreys_hphi_directional_derivative<DirFn, Dir2Fn>(
        h_joint: ArrayView2<'_, f64>,
        z_j: ArrayView2<'_, f64>,
        delta: &Array1<f64>,
        hessian_dir: DirFn,
        hessian_second_dir: Dir2Fn,
    ) -> Result<Array2<f64>, String>
    where
        DirFn: Fn(&Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
        Dir2Fn: Fn(&Array1<f64>, &Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
    {
        let p = h_joint.nrows();
        if delta.len() != p {
            return Err(format!(
                "joint_jeffreys_hphi_directional_derivative: delta has {} entries, expected {p}",
                delta.len()
            ));
        }
        let pert_h = match hessian_dir(delta)? {
            Some(hd) => hd,
            None => return Ok(Array2::zeros((p, p))),
        };
        if pert_h.nrows() != p || pert_h.ncols() != p {
            return Err(format!(
                "joint_jeffreys_hphi_directional_derivative: Hdot[δ] shape {}x{} != {p}x{p}",
                pert_h.nrows(),
                pert_h.ncols()
            ));
        }
        joint_jeffreys_hphi_perturbation_derivative(
            h_joint,
            z_j,
            |axis| hessian_dir(axis),
            &pert_h,
            |axis| hessian_second_dir(delta, axis),
        )
    }

    /// `joint_jeffreys_hphi_explicit_param_derivative` must equal the central
    /// finite difference of the value-path gated curvature `H_Φ` w.r.t. a scalar
    /// outer parameter `s`, on a synthetic β-frozen family where
    /// `H_joint(s) = H0 + s·P` and `Hdot[e_a](s) = G_a + s·Q_a` (so `∂_s H_joint = P`,
    /// `∂_s Hdot[e_a] = Q_a`). H0's smallest reduced eigenvalue sits in the ABSOLUTE
    /// gate transition band (exercising the gate derivative) with no floored
    /// eigenvalue, the regime of the gam#854 tension-axis miss.
    #[test]
    pub(crate) fn explicit_param_derivative_matches_finite_difference() {
        let p = 4usize;
        let z = Array2::<f64>::eye(p);
        let h0 = array![
            [30.0, 1.0, 0.5, 0.2],
            [1.0, 12.0, 0.3, 0.1],
            [0.5, 0.3, 5.0, 0.4],
            [0.2, 0.1, 0.4, 1.5],
        ];
        let pmat = array![
            [2.0, 0.3, 0.1, 0.05],
            [0.3, 1.5, 0.2, 0.1],
            [0.1, 0.2, 1.0, 0.15],
            [0.05, 0.1, 0.15, 0.7],
        ];
        let make_sym = |seed: f64| -> Array2<f64> {
            let mut a = Array2::<f64>::zeros((p, p));
            for i in 0..p {
                for j in 0..p {
                    a[[i, j]] = (seed + 0.37 * (i as f64) - 0.19 * (j as f64)).sin()
                        + 0.5 * ((i + j) as f64 * seed).cos();
                }
            }
            let at = a.t().to_owned();
            (&a + &at).mapv(|v| 0.5 * v)
        };
        let g: Vec<Array2<f64>> = (0..p).map(|a| make_sym(1.0 + a as f64)).collect();
        let q: Vec<Array2<f64>> = (0..p).map(|a| make_sym(7.0 + 2.0 * a as f64)).collect();
        let axis_index = |axis: &Array1<f64>| -> usize {
            axis.iter().position(|&x| x != 0.0).expect("one-hot axis")
        };

        let hphi_at = |s: f64| -> Array2<f64> {
            let h = &h0 + &pmat.mapv(|v| s * v);
            joint_jeffreys_term(h.view(), z.view(), |axis: &Array1<f64>| {
                let a = axis_index(axis);
                Ok(Some(&g[a] + &q[a].mapv(|v| s * v)))
            })
            .expect("value-path H_Φ")
            .2
        };

        let s0 = 0.0_f64;
        let hh = 1e-5;
        let fd = (&hphi_at(s0 + hh) - &hphi_at(s0 - hh)).mapv(|v| v / (2.0 * hh));

        let h_s0 = &h0 + &pmat.mapv(|v| s0 * v);
        let analytic = joint_jeffreys_hphi_explicit_param_derivative(
            h_s0.view(),
            z.view(),
            &pmat,
            |axis: &Array1<f64>| {
                let a = axis_index(axis);
                Ok(Some(&g[a] + &q[a].mapv(|v| s0 * v)))
            },
            |axis: &Array1<f64>| {
                let a = axis_index(axis);
                Ok(Some(q[a].clone()))
            },
        )
        .expect("explicit ∂_s H_Φ");

        let mut max_err = 0.0_f64;
        for i in 0..p {
            for j in 0..p {
                max_err = max_err.max((analytic[[i, j]] - fd[[i, j]]).abs());
            }
        }
        assert!(
            max_err < 1e-5,
            "explicit ∂_s H_Φ mismatch vs FD: max_err={max_err}"
        );
    }

    /// `joint_jeffreys_hphi_directional_derivative` (the mode-response drift
    /// `D_β H_Φ[δ]`) must equal the central finite difference of the value-path gated
    /// curvature `H_Φ` along the coefficient direction `δ`, INCLUDING the below-floor
    /// regime — the regime the earlier `δK = −K Ḋ K` got wrong and that produced the
    /// gam#808 frozen-|g| survival-marginal-slope outer stall.
    ///
    /// Setup: a β-linear joint Hessian `H(β) = H0 + Σ_a β_a A_a` (so `Hdot[e_a] = A_a`
    /// constant and the joint second directional derivative is identically zero). We
    /// FD `H_Φ(t)` along `β = t·δ` with `δ = e_0`, so `pert_h = Hdot[δ] = A_0` and
    /// `pert_hessian_dir(δ, e_a) = 0`. `H0` is engineered with one reduced eigenvalue
    /// BELOW the relative floor (a near-separating direction), exactly where the
    /// floored pseudo-inverse and its moving floor matter.
    /// The PRODUCTION drift path, on an information that is genuinely NONLINEAR
    /// in β (#2765).
    ///
    /// Two coverage holes met here. `perturbation_derivative_matches_finite_
    /// difference_below_floor` grades the test-only per-direction oracle, not
    /// `JeffreysHphiDriftBase::perturbation_derivative_batched_axes` — the object
    /// the outer LAML gradient actually folds through
    /// `JeffreysHphiAwareJointDerivatives`. And it plants `H(β) = H₀ + β₀A₀`, for
    /// which `H²dot[δ, e_a] ≡ 0`: the entire second-directional half of the drift
    /// is multiplied by zero, so a defect there passes. Every real family has a
    /// non-zero `H²dot` — a row-streamed information is quadratic in β at least.
    ///
    /// Here `H(β) = H₀ + Σ_a β_a A_a + Σ_a β_a² B_a`, so `H²dot[u, v] = 2Σ_a u_a
    /// v_a B_a` is non-zero and the drift is differenced against the value path's
    /// own `H_Φ` on the same plan.
    #[test]
    pub(crate) fn batched_perturbation_derivative_matches_finite_difference_nonlinear_2765() {
        let p = 3usize;
        let z = Array2::<f64>::eye(p);
        let make_sym = |seed: f64| -> Array2<f64> {
            let mut a = Array2::<f64>::zeros((p, p));
            for i in 0..p {
                for j in 0..p {
                    a[[i, j]] = (seed + 0.41 * (i as f64) - 0.23 * (j as f64)).sin()
                        + 0.6 * ((i + j) as f64 * seed).cos();
                }
            }
            let at = a.t().to_owned();
            (&a + &at).mapv(|v| 0.5 * v)
        };
        // A well-separated spectrum with one direction three orders below the
        // rest: the conditioning gate is fully open there, so the drift is the
        // un-gated object and a defect cannot hide behind a zero weight.
        let h0 = array![
            [4.0e2, 3.0e0, 1.0e0],
            [3.0e0, 2.5e2, 2.0e0],
            [1.0e0, 2.0e0, 7.0e-1],
        ];
        let a_mats: Vec<Array2<f64>> = (0..p)
            .map(|a| make_sym(2.3 + 1.7 * a as f64).mapv(|v| 3.0 * v))
            .collect();
        let b_mats: Vec<Array2<f64>> = (0..p)
            .map(|a| make_sym(0.9 - 0.6 * a as f64).mapv(|v| 1.5 * v))
            .collect();
        let beta0 = array![0.31, -0.22, 0.17];
        let mut delta: Array1<f64> = array![0.6, -0.45, 0.28];
        let delta_norm = delta.dot(&delta).sqrt();
        delta.mapv_inplace(|value| value / delta_norm);

        let information_at = |beta: &Array1<f64>| -> Array2<f64> {
            let mut h = h0.clone();
            for a in 0..p {
                h.scaled_add(beta[a], &a_mats[a]);
                h.scaled_add(beta[a] * beta[a], &b_mats[a]);
            }
            h
        };
        // Hdot[d] = Σ_a d_a (A_a + 2β_a B_a).
        let hdot_at = |beta: &Array1<f64>, d: &Array1<f64>| -> Array2<f64> {
            let mut acc = Array2::<f64>::zeros((p, p));
            for a in 0..p {
                if d[a] == 0.0 {
                    continue;
                }
                acc.scaled_add(d[a], &a_mats[a]);
                acc.scaled_add(2.0 * d[a] * beta[a], &b_mats[a]);
            }
            acc
        };
        // H²dot[u, v] = 2 Σ_a u_a v_a B_a — the half the linear planting erases.
        let h2dot = |u: &Array1<f64>, v: &Array1<f64>| -> Array2<f64> {
            let mut acc = Array2::<f64>::zeros((p, p));
            for a in 0..p {
                acc.scaled_add(2.0 * u[a] * v[a], &b_mats[a]);
            }
            acc
        };

        let hphi_at = |t: f64| -> Array2<f64> {
            let beta = &beta0 + &delta.mapv(|value| t * value);
            let h = information_at(&beta);
            joint_jeffreys_term(h.view(), z.view(), |axis: &Array1<f64>| {
                Ok(Some(hdot_at(&beta, axis)))
            })
            .expect("value-path H_Φ")
            .2
        };
        // Richardson-extrapolated central difference, so the oracle's own
        // truncation sits far below the tolerance asserted.
        let central = |h: f64| (&hphi_at(h) - &hphi_at(-h)).mapv(|v| v / (2.0 * h));
        let coarse = central(1.0e-4);
        let fine = central(0.5e-4);
        let fd = (&fine.mapv(|v| 4.0 * v) - &coarse).mapv(|v| v / 3.0);

        let base_axes: Vec<Array2<f64>> = (0..p)
            .map(|a| {
                let mut axis = Array1::<f64>::zeros(p);
                axis[a] = 1.0;
                hdot_at(&beta0, &axis)
            })
            .collect();
        let base = JeffreysHphiDriftBase::prepare_with_axes(
            information_at(&beta0).view(),
            z.view(),
            base_axes,
        )
        .expect("prepared drift base")
        .expect("the conditioning gate is open on this spectrum");
        let pert_axes: Vec<Array2<f64>> = (0..p)
            .map(|a| {
                let mut axis = Array1::<f64>::zeros(p);
                axis[a] = 1.0;
                h2dot(&delta, &axis)
            })
            .collect();
        let analytic = base
            .perturbation_derivative_batched_axes(&hdot_at(&beta0, &delta), Some(pert_axes))
            .expect("batched H_Φ drift");

        let scale = fd
            .iter()
            .chain(analytic.iter())
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        assert!(
            scale > 1.0e-6,
            "the planted H_Φ drift must not be a trivial zero (scale={scale:.3e})"
        );
        let mut max_abs = 0.0_f64;
        for i in 0..p {
            for j in 0..p {
                max_abs = max_abs.max((analytic[[i, j]] - fd[[i, j]]).abs());
            }
        }
        assert!(
            max_abs <= 1.0e-6 * scale,
            "batched D_β H_Φ[δ] disagrees with a finite difference of the value path's own H_Φ \
             on a β-nonlinear information: max_abs={max_abs:.6e} scale={scale:.6e}\nanalytic=\
             {analytic:?}\nfd={fd:?}"
        );
    }

    #[test]
    fn active_jeffreys_drift_refuses_missing_second_information_derivatives_979() {
        let h = array![[2.0, 0.1], [0.1, 1.0]];
        let z = Array2::<f64>::eye(2);
        let axes = vec![
            array![[0.2, 0.0], [0.0, -0.1]],
            array![[0.0, 0.05], [0.05, 0.1]],
        ];
        let base = JeffreysHphiDriftBase::prepare_with_axes(h.view(), z.view(), axes)
            .expect("valid Jeffreys drift base")
            .expect("conditioning gate open");
        let perturbation = array![[0.1, 0.0], [0.0, -0.05]];

        let batched_error = base
            .perturbation_derivative_batched_axes(&perturbation, None)
            .expect_err("a missing batched second derivative must not become zero curvature");
        assert!(
            batched_error.contains("requires second directional information derivatives"),
            "unexpected batched derivative-contract error: {batched_error}"
        );

        let per_axis_error = base
            .perturbation_derivative(&perturbation, |_| Ok(None))
            .expect_err("a missing per-axis second derivative must not become zero curvature");
        assert!(
            per_axis_error.contains("requires a second directional information derivative"),
            "unexpected per-axis derivative-contract error: {per_axis_error}"
        );
    }

    /// #1082: the gate and floor motion from rotated axis rows equals the dense form bitwise on
    /// rows formed with the same congruence, over the full span and a narrower Jeffreys span.
    #[test]
    fn hessian_motion_from_rotated_rows_matches_the_dense_axes_bitwise_1082() {
        let p = 4usize;
        let h0 = array![
            [30.0, 1.0, 0.5, 0.2],
            [1.0, 12.0, 0.3, 0.1],
            [0.5, 0.3, 5.0, 0.4],
            [0.2, 0.1, 0.4, 1.5],
        ];
        let make_sym = |seed: f64| -> Array2<f64> {
            let a = Array2::from_shape_fn((p, p), |(i, j)| {
                (seed + 0.37 * i as f64 - 0.19 * j as f64).sin()
                    + 0.5 * ((i + j) as f64 * seed).cos()
            });
            (&a + &a.t()).mapv(|v| 0.5 * v)
        };
        let hdots: Vec<Array2<f64>> = (0..p).map(|a| make_sym(1.0 + a as f64)).collect();
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let narrow = array![
            [1.0, 0.0, 0.0],
            [0.0, half, 0.0],
            [0.0, half, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let bitwise = |left: &Array2<f64>, right: &Array2<f64>| {
            left.dim() == right.dim()
                && left.iter().zip(right.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
        };
        for z in [Array2::<f64>::eye(p), narrow] {
            let width = z.ncols();
            let plan = JointJeffreysPlan::prepare(h0.view(), z.view()).expect("Jeffreys plan");
            assert!(
                plan.hessian_motion_active(),
                "positive control: span width {width}: the gate-band spectrum must move the gate"
            );
            let dense = plan.hessian_motion(&hdots).expect("dense motion");
            let rows = gam_model_api::jeffreys_rotated_axis_rows(&hdots, plan.ambient_eigenbasis().view())
                .expect("rotated dense axes");
            let rotated = plan
                .hessian_motion_from_rotated_rows(&rows)
                .expect("motion from rotated rows");
            let magnitude = dense.remainder.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
            assert!(
                magnitude > 0.0,
                "positive control: span width {width}: the motion remainder must not vanish"
            );
            for (label, dense_values, rows_values) in [
                ("remainder", &dense.remainder, &rotated.remainder),
                ("extra_trace_weight", &dense.extra_trace_weight, &rotated.extra_trace_weight),
                ("extra_reduced_weight", &dense.extra_reduced_weight, &rotated.extra_reduced_weight),
            ] {
                assert!(
                    bitwise(dense_values, rows_values),
                    "span width {width}: {label} from rows must equal the dense motion bitwise"
                );
            }
        }
    }

    /// #1082: the Jeffreys term and the drift base from rotated axis rows, over the full span
    /// and over a Jeffreys span narrower than the coefficient space. A declining provider
    /// leaves the term bitwise equal to the dense entry; rows that are the dense axes rotated
    /// into the plan's eigenbasis reproduce the dense term to rounding and the dense drift
    /// base bitwise.
    #[test]
    fn jeffreys_term_and_drift_base_from_rotated_rows_match_the_dense_axes_1082() {
        let p = 4usize;
        let h0 = array![
            [30.0, 1.0, 0.5, 0.2],
            [1.0, 12.0, 0.3, 0.1],
            [0.5, 0.3, 5.0, 0.4],
            [0.2, 0.1, 0.4, 1.5],
        ];
        let make_sym = |seed: f64| -> Array2<f64> {
            let a = Array2::from_shape_fn((p, p), |(i, j)| {
                (seed + 0.37 * i as f64 - 0.19 * j as f64).sin()
                    + 0.5 * ((i + j) as f64 * seed).cos()
            });
            (&a + &a.t()).mapv(|v| 0.5 * v)
        };
        let hdots: Vec<Array2<f64>> = (0..p).map(|a| make_sym(1.0 + a as f64)).collect();
        let other: Vec<Array2<f64>> = (0..p).map(|a| make_sym(11.0 + a as f64)).collect();
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let narrow = array![
            [1.0, 0.0, 0.0],
            [0.0, half, 0.0],
            [0.0, half, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let max_abs = |values: &[f64]| values.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let max_gap = |left: &[f64], right: &[f64]| {
            left.iter()
                .zip(right.iter())
                .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()))
        };
        let bitwise = |left: &[f64], right: &[f64]| {
            left.len() == right.len()
                && left.iter().zip(right.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
        };
        for z in [Array2::<f64>::eye(p), narrow] {
            let width = z.ncols();
            let dense = joint_jeffreys_term_batched(h0.view(), z.view(), None, || Ok(Some(hdots.clone())))
                .map(JointJeffreysTerm::into_triple)
                .expect("dense Jeffreys term");
            let declined = joint_jeffreys_term_batched_rotated(
                h0.view(),
                z.view(),
                None,
                |_| Ok(None),
                || Ok(Some(hdots.clone())),
            )
            .map(JointJeffreysTerm::into_triple)
            .expect("declined rotated Jeffreys term");
            assert_eq!(dense.0.to_bits(), declined.0.to_bits(), "span width {width}: declined value");
            assert!(
                bitwise(dense.1.as_slice().expect("gradient"), declined.1.as_slice().expect("gradient")),
                "span width {width}: a declining provider must leave the gradient bitwise unchanged"
            );
            assert!(
                bitwise(dense.2.as_slice().expect("curvature"), declined.2.as_slice().expect("curvature")),
                "span width {width}: a declining provider must leave the curvature bitwise unchanged"
            );

            let rotated = joint_jeffreys_term_batched_rotated(
                h0.view(),
                z.view(),
                None,
                |basis| gam_model_api::jeffreys_rotated_axis_rows(&hdots, basis).map(Some),
                || Err("the dense provider must not run when rows are supplied".to_string()),
            )
            .map(JointJeffreysTerm::into_triple)
            .expect("rotated Jeffreys term");
            let gradient = dense.1.as_slice().expect("gradient");
            let curvature = dense.2.as_slice().expect("curvature");
            let scale = max_abs(gradient).max(max_abs(curvature));
            let tolerance = 1e-10 * (1.0 + scale);
            assert!(
                scale > 1e3 * tolerance,
                "positive control: span width {width}: the term must exceed the agreement bar by three \
                 orders (scale {scale:e}, bar {tolerance:e})"
            );
            assert_eq!(dense.0.to_bits(), rotated.0.to_bits(), "span width {width}: rotated value");
            let gradient_gap = max_gap(gradient, rotated.1.as_slice().expect("gradient"));
            let curvature_gap = max_gap(curvature, rotated.2.as_slice().expect("curvature"));
            assert!(
                gradient_gap <= tolerance && curvature_gap <= tolerance,
                "span width {width}: rotated rows differ from the dense axes (gradient {gradient_gap:e}, \
                 curvature {curvature_gap:e}, bar {tolerance:e})"
            );
            let wrong = joint_jeffreys_term_batched_rotated(
                h0.view(),
                z.view(),
                None,
                |basis| gam_model_api::jeffreys_rotated_axis_rows(&other, basis).map(Some),
                || Ok(None),
            )
            .map(JointJeffreysTerm::into_triple)
            .expect("rotated Jeffreys term of other axes");
            let wrong_gap = max_gap(curvature, wrong.2.as_slice().expect("curvature"));
            assert!(
                wrong_gap > 1e3 * tolerance,
                "negative control: span width {width}: other axes must break agreement (gap {wrong_gap:e}, \
                 bar {tolerance:e})"
            );

            let plan = JointJeffreysPlan::prepare(h0.view(), z.view()).expect("Jeffreys plan");
            let rows = gam_model_api::jeffreys_rotated_axis_rows(&hdots, plan.ambient_eigenbasis().view())
                .expect("rotated dense axes");
            let dense_base = JeffreysHphiDriftBase::prepare_with_plan_axes(plan.clone(), hdots.clone())
                .expect("dense drift base")
                .expect("the gate-band spectrum keeps the term active");
            let rows_base = JeffreysHphiDriftBase::prepare_with_plan_rotated_rows(plan, rows)
                .expect("rows drift base")
                .expect("the gate-band spectrum keeps the term active");
            assert!(
                max_abs(dense_base.a_rows.as_slice().expect("a_rows")) > 0.0,
                "positive control: span width {width}: the drift base rows must not vanish"
            );
            for (label, dense_values, rows_values) in [
                ("a_rows", &dense_base.a_rows, &rows_base.a_rows),
                ("aw_rows", &dense_base.aw_rows, &rows_base.aw_rows),
                ("ambient_eigenbasis", &dense_base.ambient_eigenbasis, &rows_base.ambient_eigenbasis),
            ] {
                assert_eq!(dense_values.dim(), rows_values.dim(), "span width {width}: {label} shape");
                assert!(
                    bitwise(
                        dense_values.as_slice().expect("owned base arrays are contiguous"),
                        rows_values.as_slice().expect("owned base arrays are contiguous"),
                    ),
                    "span width {width}: {label} from rows must equal the dense base bitwise"
                );
            }
        }
    }

    /// The drift read from contractions against the ambient axis kernels equals the
    /// drift read from the perturbed axis matrices, on a gate-band spectrum, over the
    /// full span and over a Jeffreys span narrower than the coefficient space (#979).
    #[test]
    fn axis_contraction_drift_matches_axis_matrix_drift_979() {
        let p = 4usize;
        let h0 = array![
            [30.0, 1.0, 0.5, 0.2],
            [1.0, 12.0, 0.3, 0.1],
            [0.5, 0.3, 5.0, 0.4],
            [0.2, 0.1, 0.4, 1.5],
        ];
        let pert_h = array![
            [2.0, 0.3, 0.1, 0.05],
            [0.3, 1.5, 0.2, 0.1],
            [0.1, 0.2, 1.0, 0.15],
            [0.05, 0.1, 0.15, 0.7],
        ];
        let make_sym = |seed: f64| -> Array2<f64> {
            let a = Array2::from_shape_fn((p, p), |(i, j)| {
                (seed + 0.37 * i as f64 - 0.19 * j as f64).sin()
                    + 0.5 * ((i + j) as f64 * seed).cos()
            });
            (&a + &a.t()).mapv(|v| 0.5 * v)
        };
        let hdots: Vec<Array2<f64>> = (0..p).map(|a| make_sym(1.0 + a as f64)).collect();
        let pert_axes: Vec<Array2<f64>> =
            (0..p).map(|a| make_sym(7.0 + 2.0 * a as f64)).collect();
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let narrow = array![
            [1.0, 0.0, 0.0],
            [0.0, half, 0.0],
            [0.0, half, 0.0],
            [0.0, 0.0, 1.0],
        ];
        for z in [Array2::<f64>::eye(p), narrow] {
            let base =
                JeffreysHphiDriftBase::prepare_with_axes(h0.view(), z.view(), hdots.clone())
                    .expect("valid Jeffreys drift base")
                    .expect("the gate-band spectrum keeps the term active");
            let from_matrices = base
                .perturbation_derivative_batched_axes(&pert_h, Some(pert_axes.clone()))
                .expect("drift from the axis matrices");
            let kernels = base.ambient_axis_kernels();
            let contractions = Array2::from_shape_fn((p, p), |(a, b)| {
                pert_axes[a]
                    .iter()
                    .zip(kernels[b].iter())
                    .map(|(&value, &kernel)| value * kernel)
                    .sum::<f64>()
            });
            let from_contractions = base
                .perturbation_derivative_from_axis_contractions(&pert_h, &contractions)
                .expect("drift from the axis contractions");
            let max_abs =
                |matrix: &Array2<f64>| matrix.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
            let scale = max_abs(&from_matrices);
            let magnitude = scale.max(max_abs(&contractions));
            let gap = max_abs(&(&from_matrices - &from_contractions));
            assert!(scale > 1e-6, "the drift is not exercised: max |drift| = {scale:e}");
            assert!(
                gap <= 1e-10 * magnitude,
                "span width {}: contracted drift differs from the axis-matrix drift by {gap:e} \
                 (max |drift| {scale:e}, max |contraction| {:e})",
                z.ncols(),
                max_abs(&contractions)
            );
        }
    }

    #[test]
    pub(crate) fn perturbation_derivative_matches_finite_difference_below_floor() {
        let p = 3usize;
        let z = Array2::<f64>::eye(p);
        // H0: large dominant curvature (λ_max ≈ 5e8 ⇒ relative floor = 1e-10·λ_max
        // ≈ 5e-2) and one tiny eigenvalue (≈1e-4) comfortably BELOW that floor — the
        // separating direction. The margin (floor ≈ 5e-2 vs λ ≈ 1e-4) keeps the small
        // eigenvalue below the floor across the whole FD window, so the floored branch
        // is exercised cleanly without crossing the floor knot.
        let h0 = array![
            [5.0e8, 2.0e3, 1.0e2],
            [2.0e3, 4.0e8, 5.0e1],
            [1.0e2, 5.0e1, 1.0e-4],
        ];
        let make_sym = |seed: f64| -> Array2<f64> {
            let mut a = Array2::<f64>::zeros((p, p));
            for i in 0..p {
                for j in 0..p {
                    a[[i, j]] = (seed + 0.41 * (i as f64) - 0.23 * (j as f64)).sin()
                        + 0.6 * ((i + j) as f64 * seed).cos();
                }
            }
            let at = a.t().to_owned();
            (&a + &at).mapv(|v| 0.5 * v)
        };
        // A_a = ∂H/∂β_a, the per-axis first directional derivative (constant in β).
        let a_mats: Vec<Array2<f64>> = (0..p).map(|a| make_sym(2.3 + 1.7 * a as f64)).collect();
        let axis_index = |axis: &Array1<f64>| -> usize {
            axis.iter().position(|&x| x != 0.0).expect("one-hot axis")
        };
        // β = t·δ with δ = e_0 ⇒ H(t) = H0 + t·A_0, Hdot[e_a] ≡ A_a.
        let hphi_at = |t: f64| -> Array2<f64> {
            let h = &h0 + &a_mats[0].mapv(|v| t * v);
            joint_jeffreys_term(h.view(), z.view(), |axis: &Array1<f64>| {
                Ok(Some(a_mats[axis_index(axis)].clone()))
            })
            .expect("value-path H_Φ")
            .2
        };

        let hh = 1e-5;
        let fd = (&hphi_at(hh) - &hphi_at(-hh)).mapv(|v| v / (2.0 * hh));

        let mut delta = Array1::<f64>::zeros(p);
        delta[0] = 1.0;
        let analytic = joint_jeffreys_hphi_directional_derivative(
            h0.view(),
            z.view(),
            &delta,
            // Hdot[d] = Σ_a d_a A_a (linear in the direction).
            |d: &Array1<f64>| {
                let mut acc = Array2::<f64>::zeros((p, p));
                for a in 0..p {
                    if d[a] != 0.0 {
                        acc.scaled_add(d[a], &a_mats[a]);
                    }
                }
                Ok(Some(acc))
            },
            // H²dot[u, v] = 0 (H is β-linear).
            |_: &Array1<f64>, _: &Array1<f64>| Ok(Some(Array2::<f64>::zeros((p, p)))),
        )
        .expect("mode-response drift D_β H_Φ[δ]");

        // Relative tolerance against the FD magnitude: the below-floor entries carry
        // O(1/floor)≈1e10-scale curvature, so an absolute bound is meaningless.
        let mut max_rel = 0.0_f64;
        for i in 0..p {
            for j in 0..p {
                let scale = fd[[i, j]].abs().max(analytic[[i, j]].abs()).max(1.0);
                max_rel = max_rel.max((analytic[[i, j]] - fd[[i, j]]).abs() / scale);
            }
        }
        assert!(
            max_rel < 1e-4,
            "mode-response drift D_β H_Φ[δ] mismatch vs FD (below-floor): max_rel={max_rel}"
        );
    }

    /// Test-only convenience predicate: `true` when the smooth gate weight is exactly
    /// `0` (the term is fully skippable). Non-test code uses `conditioning_gate_weight`
    /// directly so the transition band stays continuous; the cheap matrix-free
    /// pre-check certifies a full skip by clearing the UPPER (`*_CLEAR`) knots.
    pub(crate) fn conditioning_gate_skips(lambda_min: f64, lambda_max: f64) -> bool {
        conditioning_gate_weight(lambda_min, lambda_max) == 0.0
    }

    /// gam#2612: the DECISION predicate and the CONTRIBUTION predicate are not
    /// the same question, and the band on which they disagree is the whole
    /// transition band `[1, 16]`.
    ///
    /// `is_active` is `weight != 0`, so it stays true across the entire ramp —
    /// which is correct for a term that is scaled by that weight, and wrong for
    /// a consumer choosing an objective. `is_under_identified` is the gate's own
    /// derived statement at one observation-equivalent. A repair that collapsed
    /// them into one predicate would fail here from one side or the other.
    #[test]
    pub(crate) fn under_identified_is_the_derived_knot_not_the_ramp_support_2612() {
        let plan_at = |lambda_min: f64, lambda_max: f64| {
            let mut h = Array2::<f64>::zeros((2, 2));
            h[[0, 0]] = lambda_min;
            h[[1, 1]] = lambda_max;
            JointJeffreysPlan::diagnose(h.view(), Array2::<f64>::eye(2).view())
                .expect("diagonal reduced information")
        };

        // Below the derived knot: under-identified, and the term is fully on.
        let poor = plan_at(0.4, 200.0);
        assert!(poor.is_under_identified() && poor.is_active());
        assert_eq!(poor.conditioning_gate_weight(), 1.0);

        // INSIDE the transition band, at the measured #2612 synthetic value.
        // Five and a half observations' worth of curvature in the worst
        // direction is identified by the constant's own derivation, but the ramp
        // has not finished tapering, so `is_active` still says yes.
        let banded = plan_at(5.508, 883.6);
        assert!(
            !banded.is_under_identified(),
            "5.5 observation-equivalents is past the derived knot of 1"
        );
        assert!(
            banded.is_active(),
            "...and the ramp has not reached zero, which is exactly the disagreement \
             this test exists to pin"
        );
        let weight = banded.conditioning_gate_weight();
        assert!(
            weight > 0.0 && weight < 1.0,
            "the band must be a genuine partial weight, got {weight}"
        );

        // Past the far knot: neither.
        let identified = plan_at(40.0, 200.0);
        assert!(!identified.is_under_identified() && !identified.is_active());

        // The RELATIVE arm still decides on its own: a spectrum whose ratio is
        // below the relative knot is under-identified however large `λ_min` is.
        let ill_conditioned = plan_at(1.0e3, 1.0e3 / (CONDITIONING_GATE_RELATIVE * 0.1));
        assert!(
            ill_conditioned.is_under_identified(),
            "the absolute arm must not be able to clear a relatively singular spectrum"
        );

        // A degenerate spectrum is under-identified, not silently identified, and it is
        // singular. It has no information to price, so the priced plan refuses it (#979).
        let degenerate = plan_at(0.0, 0.0);
        assert!(degenerate.is_under_identified() && degenerate.is_active());
        assert!(degenerate.reduced_information_is_singular());
        let priced = JointJeffreysPlan::prepare(
            Array2::<f64>::zeros((2, 2)).view(),
            Array2::<f64>::eye(2).view(),
        );
        assert!(
            priced.is_err_and(|reason| reason.contains("no eigenvalue resolved from zero")),
            "an all-zero reduced information must refuse the priced plan"
        );
    }

    /// #979: the priced plan refuses a reduced information that no eigenvalue resolves from
    /// zero, measured against its own formation band, and prices every resolved one however
    /// small its scale.
    ///
    /// - Exact zero on the span, whatever the information off it: refused.
    /// - A span along which `H` cancels to zero in exact arithmetic, with `|H|` of order
    ///   `1e8`: the formation band `γ_5·max|H|·‖z‖₁²` is about `1e-7`, and whatever the
    ///   rounding leaves inside it is refused. The positive control scales the same
    ///   direction's information to `1e-3`, far outside that band, and it is priced.
    /// - The resolved-but-tiny census rows (the `_2894` fixture's spectrum sits near
    ///   `5e-179`, job 1219871) are priced: their band scales with their own entries.
    #[test]
    pub(crate) fn an_unresolved_reduced_information_refuses_the_priced_plan_979() {
        let refused = |h: Array2<f64>, z: Array2<f64>| {
            let reason = JointJeffreysPlan::prepare(h.view(), z.view())
                .err()
                .expect("an unresolved reduced information must refuse the priced plan");
            assert!(reason.contains("no eigenvalue resolved from zero"), "{reason}");
            let diagnosed = JointJeffreysPlan::diagnose(h.view(), z.view())
                .expect("the diagnostic plan never refuses on resolution");
            assert!(diagnosed.reduced_information_is_singular());
        };
        refused(array![[0.0, 0.0], [0.0, 1.0e6]], array![[1.0], [0.0]]);

        let half = std::f64::consts::FRAC_1_SQRT_2;
        let cancelling = array![[1.0e8, -1.0e8], [-1.0e8, 1.0e8]];
        refused(cancelling.clone(), array![[half], [half]]);
        let mut informative = cancelling;
        informative[[0, 0]] += 2.0e-3;
        let priced = JointJeffreysPlan::prepare(informative.view(), array![[half], [half]].view())
            .expect("an information of 1e-3 far outside a 1e-7 band is priced");
        let (lambda_min, lambda_max) = priced.information_extrema();
        assert!(lambda_min > 0.0 && lambda_max < 2.0e-3, "extrema [{lambda_min:e}, {lambda_max:e}]");

        let tiny = array![[5.0e-179, 0.0], [0.0, 2.4e-179]];
        let priced_tiny = JointJeffreysPlan::prepare(tiny.view(), Array2::<f64>::eye(2).view())
            .expect("a resolved spectrum is priced at any scale");
        assert!(priced_tiny.is_active());

        // The band reads only the entries the span's support reaches: a small information
        // on one coordinate is priced beside a data-rich coordinate the span never touches,
        // whose `1e8` would put a whole-matrix band near `5e-8`, above the `1e-9` priced.
        let block = JointJeffreysPlan::prepare(
            array![[1.0e-9, 0.0], [0.0, 1.0e8]].view(),
            array![[1.0], [0.0]].view(),
        )
        .expect("a resolved span beside an unread data-rich coordinate is priced");
        assert_eq!(block.information_extrema(), (1.0e-9, 1.0e-9));
    }

    /// `jeffreys_subspace_from_penalty` returns `ker(S)`, and its three regimes
    /// are pinned here because the middle one is the whole reason the function
    /// takes an argument.
    ///
    /// This test previously asserted the OPPOSITE — that the span is the full
    /// identity "regardless of penalty" — which was true when the aggregate was
    /// consulted only to pick up the block dimension. gam#2612 gave the argument
    /// meaning and left this assertion behind; it has been red on `main` ever
    /// since (`MASTER_FAILURES.md`, `gam-solve ::
    /// jeffreys_subspace::tests::full_span_is_identity_regardless_of_penalty`).
    /// A test asserting a retired contract is worse than no test: it reads as
    /// coverage of the live one.
    ///
    /// The zero-penalty row is not a degenerate case to tolerate — it is the
    /// reason an unpenalised quasi-separated design still arms. `S = 0` reaches
    /// nothing, so every direction is fair game, and the identity is returned
    /// EXACTLY (no eigensolver rotation) so that historical callers are
    /// byte-identical rather than merely equivalent.
    #[test]
    pub(crate) fn the_penalty_kernel_span_is_the_directions_no_lambda_reaches() {
        let rank_deficient = {
            let mut s = Array2::<f64>::zeros((3, 3));
            s[[2, 2]] = 5.0;
            s
        };
        for (s, expected_dim, why) in [
            (
                Array2::<f64>::zeros((3, 3)),
                3usize,
                "S = 0 reaches nothing, so the span is the whole block",
            ),
            (
                rank_deficient,
                2usize,
                "a rank-1 penalty on a 3-block leaves a 2-dimensional kernel",
            ),
            (
                Array2::<f64>::eye(4) * 2.0,
                0usize,
                "a full-rank penalty reaches every direction, so nothing is left                  for the term to bound",
            ),
        ] {
            let p = s.nrows();
            let z = jeffreys_subspace_from_penalty(s.view()).unwrap();
            assert_eq!(z.span_dim(), expected_dim, "{why}");
            assert_eq!(z.columns.nrows(), p);
            // Orthonormal columns, whichever regime produced them.
            let gram = z.columns.t().dot(&z.columns);
            for i in 0..z.span_dim() {
                for j in 0..z.span_dim() {
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (gram[[i, j]] - expected).abs() < 1e-12,
                        "the span basis must be orthonormal ({why})"
                    );
                }
            }
        }
    }

    #[test]
    pub(crate) fn empty_block_yields_empty_span() {
        let s = Array2::<f64>::zeros((0, 0));
        let z = jeffreys_subspace_from_penalty(s.view()).unwrap();
        assert_eq!(z.span_dim(), 0);
    }

    #[test]
    pub(crate) fn joint_jeffreys_term_matches_finite_difference_gradient() {
        // A 2x2 quadratic-form Hessian whose log-determinant has a known
        // gradient. The SECOND direction is scaled by `ill` so the reduced
        // information is ILL-conditioned (`λ_min/λ_max ≈ 8.6e-10`, below the
        // conditioning gate) — this exercises the active Jeffreys path rather
        // than the gate, while both eigenvalues stay comfortably above the
        // floored ridge so `Φ` and `grad` are the exact log-det quantities.
        // H(beta) = diag(exp(beta0), ill*(1+beta1^2)), Z_J = I.
        let p = 2usize;
        let ill = 1e-9_f64;
        let z = Array2::<f64>::eye(p);
        let h_at = |b: &Array1<f64>| -> Array2<f64> {
            let mut h = Array2::<f64>::zeros((p, p));
            h[[0, 0]] = b[0].exp();
            h[[1, 1]] = ill * (1.0 + b[1] * b[1]);
            h
        };
        // Hdot[d] = d/d eps H(beta + eps d): diag(exp(b0) d0, ill*2 b1 d1).
        let beta: Array1<f64> = array![0.3, -0.4];
        let hdir = |d: &Array1<f64>| -> Result<Option<Array2<f64>>, String> {
            let mut hd = Array2::<f64>::zeros((p, p));
            hd[[0, 0]] = beta[0].exp() * d[0];
            hd[[1, 1]] = ill * 2.0 * beta[1] * d[1];
            Ok(Some(hd))
        };
        let h = h_at(&beta);
        let (phi, grad, hphi) = joint_jeffreys_term(h.view(), z.view(), hdir).unwrap();
        // Phi = 1/2 log(exp(b0) * ill*(1 + b1^2)). The reduced-information
        // eigendecomposition resolves a spectrum spanning ~9 orders of magnitude
        // (λ_max ≈ 1.35, λ_min ≈ 1.16e-9), so the small eigenvalue — and hence Φ
        // — carries the eigensolver's relative round-off (~1e-7 abs on a Φ ≈ -10
        // log-volume). That is expected on a deliberately ill-conditioned design
        // exercising the active (un-gated) path; the load-bearing correctness
        // check is the gradient FD below, which is insensitive to the constant
        // `ill` scale.
        let expected_phi = 0.5 * (beta[0].exp() * ill * (1.0 + beta[1] * beta[1])).ln();
        assert!(
            (phi - expected_phi).abs() < 1e-6,
            "phi {phi} vs {expected_phi}"
        );
        // Finite-difference the gradient. Note ∂/∂β of log|H| is scale-free in
        // the constant `ill` factor (it differentiates the log), so the gradient
        // matches the un-scaled form exactly.
        let eps = 1e-6;
        for k in 0..p {
            let mut bp = beta.clone();
            let mut bm = beta.clone();
            bp[k] += eps;
            bm[k] -= eps;
            let hp = h_at(&bp);
            let hm = h_at(&bm);
            let phi_p = 0.5 * (hp[[0, 0]] * hp[[1, 1]]).ln();
            let phi_m = 0.5 * (hm[[0, 0]] * hm[[1, 1]]).ln();
            let fd = (phi_p - phi_m) / (2.0 * eps);
            assert!(
                (grad[k] - fd).abs() < 1e-5,
                "grad[{k}] {} vs fd {fd}",
                grad[k]
            );
        }
        // H_Phi is symmetric PSD.
        for a in 0..p {
            for b in 0..p {
                assert!((hphi[[a, b]] - hphi[[b, a]]).abs() < 1e-12);
            }
        }
        let (evals, _) = hphi.eigh(Side::Lower).unwrap();
        for e in evals.iter() {
            assert!(*e >= -1e-10, "H_Phi must be PSD, got eigenvalue {e}");
        }
    }

    #[test]
    pub(crate) fn joint_jeffreys_phi_explicit_param_derivatives_match_finite_difference() {
        // EXPLICIT-parameter (β-fixed) first AND second derivatives of the gated
        // Jeffreys VALUE Φ w.r.t. a scalar `s` entering H_info as H_info(s)=H0+s·P+½s²·Q.
        // References are central FD / second-difference of `joint_jeffreys_term(...).0`.
        // H0's spectrum places λ_min in the conditioning-gate band ([1,16]) so the gate
        // motion is exercised; P, Q are non-diagonal so the eigenbasis rotation matters.
        let p = 3usize;
        let z = Array2::<f64>::eye(p);
        let q = {
            let a = array![[1.0, 0.3, -0.2], [0.3, 1.0, 0.4], [-0.2, 0.4, 1.0]];
            let (_e, v) = a.eigh(Side::Lower).unwrap();
            v
        };
        let h0 = {
            let d = Array2::from_diag(&array![2.0, 8.0, 30.0]);
            q.dot(&d).dot(&q.t())
        };
        let pert = array![[0.7, -0.25, 0.1], [-0.25, 1.3, 0.35], [0.1, 0.35, -0.6]];
        let pert2 = array![[0.2, 0.05, -0.15], [0.05, -0.3, 0.1], [-0.15, 0.1, 0.45]];
        let phi_at = |s: f64| -> f64 {
            let h = &h0 + &(s * &pert) + &(0.5 * s * s * &pert2);
            joint_jeffreys_term(h.view(), z.view(), |_: &Array1<f64>| {
                Ok(Some(Array2::<f64>::zeros((p, p))))
            })
            .unwrap()
            .0
        };
        let eps = 1e-5_f64;
        let fd1 = (phi_at(eps) - phi_at(-eps)) / (2.0 * eps);
        let fd2 = (phi_at(eps) - 2.0 * phi_at(0.0) + phi_at(-eps)) / (eps * eps);
        let an1 = JointJeffreysPlan::prepare(h0.view(), z.view())
            .unwrap()
            .explicit_param_derivative(&pert)
            .unwrap();
        let an2 = joint_jeffreys_phi_explicit_param_second_derivative(
            h0.view(),
            z.view(),
            &pert,
            &pert,
            &pert2,
        )
        .unwrap();
        assert!(
            (an1 - fd1).abs() < 1e-5,
            "explicit Φ first derivative {an1} vs FD {fd1}"
        );
        assert!(
            (an2 - fd2).abs() < 1e-3,
            "explicit Φ second derivative {an2} vs FD {fd2}"
        );
    }

    #[test]
    pub(crate) fn joint_jeffreys_explicit_mixed_weights_include_relative_floor_motion() {
        // Smallest witness for the moving-floor channel.  The first eigenvalue
        // is below `floor = REL · λ_max`, while the second eigenvalue moves.
        // Holding the floor fixed makes <A,D> spuriously zero; differentiating
        // the value actually gives -1/4.  A nonzero mixed information derivative
        // additionally exercises the independent <B,E> contraction.
        let z = Array2::<f64>::eye(2);
        let h0 = array![[5.0e-11, 0.0], [0.0, 1.0]];
        let explicit = array![[5.0e-11, 0.0], [0.0, 0.0]];
        let beta_derivative = array![[0.0, 0.0], [0.0, 1.0]];
        let mixed_derivative = array![[0.0, 0.0], [0.0, 0.4]];

        let plan = JointJeffreysPlan::prepare(h0.view(), z.view()).unwrap();
        let weights = plan.explicit_param_mixed_trace_weights(&explicit).unwrap();
        let frobenius = |left: &Array2<f64>, right: &Array2<f64>| -> f64 {
            left.iter().zip(right.iter()).map(|(&a, &b)| a * b).sum()
        };
        let a_dot_d = frobenius(&weights.beta_information, &beta_derivative);
        let b_dot_e = frobenius(&weights.mixed_information, &mixed_derivative);
        assert!(
            (a_dot_d + 0.25).abs() < 1.0e-10,
            "moving-floor <A,D> {a_dot_d} vs -0.25"
        );
        // <B,E> depends on λ_min through the moving-floor sum's λ/floor² term,
        // so its conditioning against the eigensolver's backward-stable
        // eigenvalue error |δλ| ≤ p·ε·λ_max is
        //   |∂<B,E>/∂λ_min| · p·ε·λ_max = (0.4·½·REL/floor²) · p·ε·λ_max,
        // ≈ 2e9·p·ε here — asserting tighter than that tests the eigensolver,
        // not the weight calculus (measured: eigh on this diagonal fixture
        // returns λ_min off by 4.1e-18, landing <B,E> at 0.2999999917). The
        // moving-floor regression this assertion owns is a 0.1-sized loss of
        // the entire floor-motion channel, far above this bound. <A,D> keeps
        // its tight bound: its λ_min dependence enters only through the
        // perturbation projection, not the eigenvalue.
        let eigh_backward_bound = 8.0 * (plan.reduced_dim as f64) * f64::EPSILON * plan.lambda_max;
        let b_dot_e_conditioning =
            0.4 * 0.5 * REDUCED_INFO_RELATIVE_FLOOR / (plan.floor * plan.floor);
        assert!(
            (b_dot_e - 0.3).abs() <= b_dot_e_conditioning * eigh_backward_bound,
            "mixed-information <B,E> {b_dot_e} vs 0.3 (allowed {:.3e})",
            b_dot_e_conditioning * eigh_backward_bound
        );

        let contracted = weights
            .contract(&beta_derivative, &mixed_derivative)
            .unwrap();
        let scalar = joint_jeffreys_phi_explicit_param_second_derivative(
            h0.view(),
            z.view(),
            &explicit,
            &beta_derivative,
            &mixed_derivative,
        )
        .unwrap();
        assert!(
            (contracted - (a_dot_d + b_dot_e)).abs() < 1.0e-14,
            "prepared A/B contraction {contracted} vs explicit sum {}",
            a_dot_d + b_dot_e
        );
        assert!(
            (scalar - contracted).abs() < 1.0e-14,
            "scalar mixed derivative {scalar} vs prepared contraction {contracted}"
        );

        let phi_at = |s: f64, t: f64| -> f64 {
            let h = &h0 + &(s * &explicit) + &(t * &beta_derivative) + &(s * t * &mixed_derivative);
            joint_jeffreys_term(h.view(), z.view(), |_: &Array1<f64>| {
                Ok(Some(Array2::<f64>::zeros((2, 2))))
            })
            .unwrap()
            .0
        };
        let eps = 1.0e-3;
        let fd = (phi_at(eps, eps) - phi_at(eps, -eps) - phi_at(-eps, eps) + phi_at(-eps, -eps))
            / (4.0 * eps * eps);
        // The FD is noise-limited, not truncation-limited, on this fixture: φ
        // depends on the floored eigenvalue with sensitivity ∂φ/∂λ_min =
        // ½/floor (= 5e9 here), so the eigensolver's backward-bounded λ error
        // (|δλ| ≤ p·ε_mach·λ_max) contaminates each of the four evaluations by
        // up to ½/floor·|δλ|, and the ±/∓ stencil divides that by 4ε² without
        // any guaranteed cancellation. The honest FD tolerance is therefore
        //   4·(½/floor)·p·ε_mach·λ_max / (4ε²)  +  ε²·M₄
        // (worst-case coherent noise plus quartic truncation, M₄ = O(1) from
        // the ln-window branch). The regressions these anchors own — losing
        // the −0.25 floor-motion or +0.3 mixed channel outright — are two
        // orders above this bound. Measured drift at HEAD: fd ≈ 0.05020.
        let fd_noise = (0.5 / plan.floor) * eigh_backward_bound / (eps * eps);
        let fd_truncation = eps * eps;
        let fd_tol = fd_noise + fd_truncation;
        assert!(
            (fd - 0.05).abs() <= fd_tol,
            "mixed value FD {fd} vs closed-form 0.05 (allowed {fd_tol:.3e})"
        );
        assert!(
            (scalar - fd).abs() <= fd_tol,
            "analytic mixed derivative {scalar} vs value FD {fd} (allowed {fd_tol:.3e})"
        );
    }

    /// gam#2982: a reduced eigenvalue that is structurally zero sits on no stratum. The
    /// bottom saturation joins the floor plateau C⁴, so the mixed trace weights exist at
    /// `λ = 0`, at a roundoff-negative `λ`, and on the bottom branch, and they are the
    /// derivative of the explicit first derivative along the coefficient direction.
    ///
    /// The zero direction's perturbations are block-diagonal and floor-sized: an
    /// eigenvector off by `ε` then moves `Ṽ₀₀` only at `O(ε²)`, where a coupling would move
    /// it at `O(ε)` and the `1/floor` weight would carry that into the difference quotient.
    #[test]
    fn joint_jeffreys_mixed_weights_exist_at_a_structural_zero_eigenvalue_2982() {
        let z = Array2::<f64>::eye(3);
        let with_first = |lambda: f64| array![[lambda, 0.0, 0.0], [0.0, 1.0, 0.3], [0.0, 0.3, 2.0]];
        let floor = JointJeffreysPlan::prepare(with_first(0.0).view(), z.view())
            .unwrap()
            .floor;
        let explicit = array![[0.3 * floor, 0.0, 0.0], [0.0, 0.2, 0.05], [0.0, 0.05, -0.1]];
        let beta_derivative = array![[0.4 * floor, 0.0, 0.0], [0.0, -0.1, 0.07], [0.0, 0.07, 0.25]];
        let mixed_derivative = array![[-0.2 * floor, 0.0, 0.0], [0.0, 0.3, -0.02], [0.0, -0.02, 0.15]];
        for (label, lambda) in [
            ("zero", 0.0),
            ("roundoff-negative", -3e-17),
            ("bottom saturation", -0.7 * floor),
        ] {
            let h0 = with_first(lambda);
            let plan = JointJeffreysPlan::prepare(h0.view(), z.view()).unwrap();
            assert!(plan.floor_in_relative_regime, "{label}: the floor tracks λ_max");
            assert_eq!(plan.gate_weight, 1.0, "{label}: the Jeffreys term is armed");
            let weights = plan
                .explicit_param_mixed_trace_weights(&explicit)
                .unwrap_or_else(|error| panic!("{label}: λ = {lambda:e} is no stratum: {error}"));
            let analytic = weights.contract(&beta_derivative, &mixed_derivative).unwrap();
            let scalar = joint_jeffreys_phi_explicit_param_second_derivative(
                h0.view(),
                z.view(),
                &explicit,
                &beta_derivative,
                &mixed_derivative,
            )
            .unwrap();
            assert!(
                (scalar - analytic).abs() <= 1e-14 * analytic.abs().max(1.0),
                "{label}: scalar {scalar} vs prepared contraction {analytic}"
            );
            let first_at = |t: f64| {
                let h = &h0 + &(t * &beta_derivative);
                JointJeffreysPlan::prepare(h.view(), z.view())
                    .unwrap()
                    .explicit_param_derivative(&(&explicit + &(t * &mixed_derivative)))
                    .unwrap()
            };
            let step = 1e-4;
            let fd = (first_at(step) - first_at(-step)) / (2.0 * step);
            let error = (analytic - fd).abs() / analytic.abs().max(1.0);
            eprintln!("[2982] {label}: analytic {analytic:.12e}, FD {fd:.12e}, relative {error:.2e}");
            assert!(error < 1e-6, "{label}: analytic {analytic} vs FD {fd} (relative {error:e})");
        }
    }

    /// gam#979: preparing the snapshot spectrum ONCE and differentiating along
    /// many directions from it must agree, to the bit, with re-preparing it for
    /// every direction.
    ///
    /// This is the invariant the ψ-hyper build relies on when it hoists
    /// [`JointJeffreysPlan::prepare`] out of its axis loops. It is not vacuous:
    /// the free functions and the plan methods are separate code paths now, and
    /// a future edit that made `prepare` depend on the perturbation — or that
    /// reordered the arithmetic in one path only — would land here rather than
    /// as a silent change in a fitted ψ gradient. Bit equality is the right bar
    /// because both sides are literally the same operations on the same inputs.
    #[test]
    pub(crate) fn prepared_spectrum_derivatives_match_per_direction_preparation_979() {
        let p = 3usize;
        let z = Array2::<f64>::eye(p);
        let mut h = Array2::<f64>::zeros((p, p));
        h[[0, 0]] = 2.5;
        h[[1, 1]] = 1.0e-9;
        h[[2, 2]] = 0.75;
        h[[0, 2]] = 0.2;
        h[[2, 0]] = 0.2;

        // Several genuinely different explicit perturbations, and for the mixed
        // second derivative a second leg and a mixed leg per first leg.
        let perturbations: Vec<Array2<f64>> = (0..4)
            .map(|k| {
                let s = 0.1 + 0.37 * f64::from(k);
                let mut pert = Array2::<f64>::zeros((p, p));
                pert[[0, 0]] = s;
                pert[[1, 1]] = -0.5 * s;
                pert[[2, 2]] = 0.25 * s;
                pert[[0, 1]] = 0.125 * s;
                pert[[1, 0]] = 0.125 * s;
                pert
            })
            .collect();

        let plan = JointJeffreysPlan::prepare(h.view(), z.view()).unwrap();
        let mut compared_first = 0usize;
        let mut compared_second = 0usize;
        for first in &perturbations {
            let hoisted = plan.explicit_param_derivative(first).unwrap();
            let per_direction = JointJeffreysPlan::prepare(h.view(), z.view())
                .unwrap()
                .explicit_param_derivative(first)
                .unwrap();
            assert_eq!(
                hoisted.to_bits(),
                per_direction.to_bits(),
                "hoisted first derivative {hoisted} vs per-direction {per_direction}"
            );
            compared_first += 1;

            let weights = plan.explicit_param_mixed_trace_weights(first).unwrap();
            for second in &perturbations {
                for mixed in &perturbations {
                    let hoisted = weights.contract(second, mixed).unwrap();
                    let per_direction = joint_jeffreys_phi_explicit_param_second_derivative(
                        h.view(),
                        z.view(),
                        first,
                        second,
                        mixed,
                    )
                    .unwrap();
                    assert_eq!(
                        hoisted.to_bits(),
                        per_direction.to_bits(),
                        "hoisted mixed derivative {hoisted} vs per-direction {per_direction}"
                    );
                    compared_second += 1;
                }
            }
        }
        // Non-vacuity: the fixture must actually reach the gated, floored branch
        // and produce nonzero derivatives, or bit equality would only be pinning
        // two early returns against each other.
        assert!(plan.is_active(), "fixture must arm the conditioning gate");
        assert_eq!(compared_first, perturbations.len());
        assert_eq!(
            compared_second,
            perturbations.len() * perturbations.len() * perturbations.len()
        );
        assert!(
            plan.explicit_param_derivative(&perturbations[1])
                .unwrap()
                .abs()
                > 0.0,
            "fixture must produce a nonzero explicit derivative"
        );
    }

    #[test]
    pub(crate) fn joint_jeffreys_term_value_gradient_consistent_below_floor() {
        // Regression for the bernoulli-MS outer-non-convergence stall
        // (gam#787/#785): a separating direction whose reduced-information
        // eigenvalue sits BELOW the floored ridge. The released code computed the
        // value as the CONSTANT `½ ln(floor)` there (derivative 0) while the
        // gradient used the floored inverse `½ (1/floor) ∂λ/∂β` (derivative
        // nonzero), so ∇Φ ≠ d/dβ Φ exactly where Firth arms. The inner KKT
        // residual then floored at that mismatch and the joint-Newton could never
        // certify. The existing above-floor FD test could not catch this (its
        // λ_min stays above the floor). Here the second eigenvalue is genuinely
        // below the floor, so the FD MUST match the analytic gradient only with
        // the C¹ linear continuation of the value below the floor.
        let p = 2usize;
        // λ_max ≈ exp(0.3) ≈ 1.35 ⇒ floor = 1e-10·λ_max ≈ 1.35e-10. With
        // ill = 1e-12 the second eigenvalue λ_min ≈ 1.16e-12 < floor.
        let ill = 1e-12_f64;
        let z = Array2::<f64>::eye(p);
        let h_at = |b: &Array1<f64>| -> Array2<f64> {
            let mut h = Array2::<f64>::zeros((p, p));
            h[[0, 0]] = b[0].exp();
            h[[1, 1]] = ill * (1.0 + b[1] * b[1]);
            h
        };
        let beta: Array1<f64> = array![0.3, -0.4];
        let hdir = |d: &Array1<f64>| -> Result<Option<Array2<f64>>, String> {
            let mut hd = Array2::<f64>::zeros((p, p));
            hd[[0, 0]] = beta[0].exp() * d[0];
            hd[[1, 1]] = ill * 2.0 * beta[1] * d[1];
            Ok(Some(hd))
        };
        let h = h_at(&beta);
        let (_phi, grad, _hphi) = joint_jeffreys_term(h.view(), z.view(), hdir).unwrap();
        // Re-derive the floor exactly as the term does, and finite-difference the
        // value the term ACTUALLY accumulates (C¹ floored-inverse antiderivative):
        //   g(λ) = ln(λ)                    for λ ≥ floor,
        //   g(λ) = λ/floor + ln(floor) − 1  for λ < floor.
        let value_at = |b: &Array1<f64>| -> f64 {
            let hh = h_at(b);
            let lam0 = hh[[0, 0]];
            let lam1 = hh[[1, 1]];
            let lambda_max = lam0.max(lam1);
            let floor = (1e-10_f64 * lambda_max).max(1e-12_f64);
            let g = |lam: f64| -> f64 {
                if lam >= floor {
                    lam.ln()
                } else {
                    lam / floor + floor.ln() - 1.0
                }
            };
            0.5 * (g(lam0) + g(lam1))
        };
        let eps = 1e-7;
        for k in 0..p {
            let mut bp = beta.clone();
            let mut bm = beta.clone();
            bp[k] += eps;
            bm[k] -= eps;
            let fd = (value_at(&bp) - value_at(&bm)) / (2.0 * eps);
            assert!(
                (grad[k] - fd).abs() <= 1e-5 * (1.0 + fd.abs()),
                "below-floor grad[{k}] {} vs fd {fd}; the Jeffreys value must be the \
                 exact antiderivative of the floored-inverse gradient",
                grad[k]
            );
        }
    }

    #[test]
    pub(crate) fn joint_jeffreys_term_indefinite_value_gradient_consistent() {
        // Regression for the survival clustered-PC marginal-slope inner-solve
        // crawl (gam#814). The reduced OBSERVED information `H_id = Z_Jᵀ H Z_J` is
        // NOT PSD away from the mode for a non-canonical link, so it carries a
        // MODERATE NEGATIVE eigenvalue (|λ| ≫ floor). The released code floored on
        // the SIGNED eigenvalue (`1/max(λ, floor)`), pinning that moderate negative
        // to `+1/floor ≈ 1.7e6` — a phantom Firth score that no Newton step could
        // satisfy. The fix floors on `|λ|` and keeps the sign of the inverse
        // (`1/λ`), with the value `½ ln|λ|`. This test exercises that branch: the
        // second eigenvalue is genuinely NEGATIVE and well above the floor in
        // magnitude, so the FD gradient must match the analytic gradient ONLY with
        // the signed `1/λ` inverse and the `½ ln|λ|` value. The existing PSD-only
        // FD test cannot catch a sign error here.
        //
        // H(beta) = diag(exp(beta0), -(1 + beta1^2)), Z_J = I. λ_min < 0 < 1 so the
        // conditioning gate fires fully (weight 1) and the active path runs.
        let p = 2usize;
        let z = Array2::<f64>::eye(p);
        let h_at = |b: &Array1<f64>| -> Array2<f64> {
            let mut h = Array2::<f64>::zeros((p, p));
            h[[0, 0]] = b[0].exp();
            h[[1, 1]] = -(1.0 + b[1] * b[1]);
            h
        };
        let beta: Array1<f64> = array![0.3, -0.4];
        // Hdot[d] = diag(exp(b0) d0, -2 b1 d1).
        let hdir = |d: &Array1<f64>| -> Result<Option<Array2<f64>>, String> {
            let mut hd = Array2::<f64>::zeros((p, p));
            hd[[0, 0]] = beta[0].exp() * d[0];
            hd[[1, 1]] = -2.0 * beta[1] * d[1];
            Ok(Some(hd))
        };
        let h = h_at(&beta);
        let (phi, grad, hphi) = joint_jeffreys_term(h.view(), z.view(), hdir).unwrap();
        // Sanity (the gam#814 guarantee, preserved by the gam#979 saturating
        // branch): the moderate negative direction must NOT carry a phantom
        // 1/floor-scale Firth score. With the original signed floor, |grad|
        // would be ~1/floor ≈ 1.7e9 here; with the saturating branch the
        // negative direction's slope is `w(λ/floor)/floor ≈ floor³/λ⁴ ≈ 0`.
        assert!(
            grad.iter().all(|g| g.abs() < 1e3),
            "indefinite direction must carry no phantom Firth score; grad={grad:?}"
        );
        // The saturating branch must also not REWARD deeper indefiniteness
        // (the gam#979 runaway): the gradient along the negative-curvature
        // coordinate is essentially zero, not the gam#814 signed `1/λ` that
        // pulled λ further negative.
        assert!(
            grad[1].abs() < 1e-6,
            "saturating branch must be flat on a moderate negative eigenvalue; grad[1]={}",
            grad[1]
        );
        // Φ = ½(ln λ0 + g_sat(λ1)) with the saturating continuation on λ1 < 0:
        // g_sat(λ) = ln(floor) − 1 + G(λ/floor), G = ∫₀ᵗ ds/(1 + s⁴) in its
        // textbook closed form. λ_max = e^{b0}, so floor = REL · λ_max here
        // (relative regime).
        let lam0 = beta[0].exp();
        let lam1 = -(1.0 + beta[1] * beta[1]);
        let floor = 1e-10_f64 * lam0;
        let g_sat = |lam: f64, floor: f64| -> f64 {
            if lam >= floor {
                lam.ln()
            } else if lam >= 0.0 {
                lam / floor + floor.ln() - 1.0
            } else {
                let t = lam / floor;
                let r = std::f64::consts::SQRT_2;
                let antiderivative = ((t * t + r * t + 1.0) / (t * t - r * t + 1.0)).ln()
                    / (4.0 * r)
                    + ((r * t + 1.0).atan() + (r * t - 1.0).atan()) / (2.0 * r);
                floor.ln() - 1.0 + antiderivative
            }
        };
        let expected_phi = 0.5 * (lam0.ln() + g_sat(lam1, floor));
        assert!(
            (phi - expected_phi).abs() < 1e-9,
            "phi {phi} vs {expected_phi}"
        );
        // Finite-difference the value the term accumulates (the same three-branch
        // antiderivative, floor moving with λ_max) and compare to the analytic
        // gradient — value/gradient consistency on the mixed-sign spectrum.
        let value_at = |b: &Array1<f64>| -> f64 {
            let hh = h_at(b);
            let lam_max = hh[[0, 0]].max(0.0);
            let fl = (1e-10 * lam_max).max(1e-12);
            0.5 * (g_sat(hh[[0, 0]], fl) + g_sat(hh[[1, 1]], fl))
        };
        let eps = 1e-7;
        for k in 0..p {
            let mut bp = beta.clone();
            let mut bm = beta.clone();
            bp[k] += eps;
            bm[k] -= eps;
            let fd = (value_at(&bp) - value_at(&bm)) / (2.0 * eps);
            assert!(
                (grad[k] - fd).abs() <= 1e-5 * (1.0 + fd.abs()),
                "indefinite grad[{k}] {} vs fd {fd}; value/gradient must share the saturating g",
                grad[k]
            );
        }
        // The exact divided-difference H_Φ is symmetric; on a mixed-sign
        // spectrum it may be indefinite (that is the honest curvature of Φ —
        // the Moré–Sorensen step owns it), so only symmetry is asserted here.
        for a in 0..p {
            for b in 0..p {
                assert!((hphi[[a, b]] - hphi[[b, a]]).abs() < 1e-12);
            }
        }
    }

    #[test]
    pub(crate) fn conditioning_gate_skips_well_conditioned_information() {
        // A WELL-conditioned reduced information (`λ_min/λ_max = 0.5`, far above
        // the gate) must skip the Jeffreys term entirely: zero value, gradient
        // and curvature, so an easy fit pays no cost. The directional-derivative
        // closure here is deliberately NONZERO; the gate must short-circuit
        // before it would otherwise produce a nonzero gradient.
        let p = 2usize;
        let z = Array2::<f64>::eye(p);
        let mut h = Array2::<f64>::zeros((p, p));
        h[[0, 0]] = 200.0;
        h[[1, 1]] = 100.0; // λ_min=100 ≫ 16 (upper knot), ratio 0.5 ⇒ fully skipped
        let hdir = |d: &Array1<f64>| -> Result<Option<Array2<f64>>, String> {
            // Nonzero derivative; would yield a nonzero gradient if not gated.
            let mut hd = Array2::<f64>::zeros((p, p));
            hd[[0, 0]] = 3.0 * d[0];
            hd[[1, 1]] = 5.0 * d[1];
            Ok(Some(hd))
        };
        let (phi, grad, hphi) = joint_jeffreys_term(h.view(), z.view(), hdir).unwrap();
        assert_eq!(phi, 0.0, "well-conditioned ⇒ no Jeffreys value");
        assert!(
            grad.iter().all(|v| *v == 0.0),
            "well-conditioned ⇒ zero grad"
        );
        assert!(
            hphi.iter().all(|v| *v == 0.0),
            "well-conditioned ⇒ zero curvature"
        );
    }

    #[test]
    pub(crate) fn conditioning_gate_fires_only_below_threshold() {
        // Bracket the COMBINED relative+absolute gate. To be SKIPPED a fit must be
        // well-conditioned both relatively (ratio ≥ 1e-8) AND absolutely
        // (λ_min ≥ 1); if EITHER fails the term fires. This pins the "no cost on a
        // genuinely well-conditioned large-n fit, full term on a (relatively OR
        // absolutely) near-separating one" boundary.
        let p = 2usize;
        let z = Array2::<f64>::eye(p);
        let hdir = |d: &Array1<f64>| -> Result<Option<Array2<f64>>, String> {
            let mut hd = Array2::<f64>::zeros((p, p));
            hd[[0, 0]] = d[0];
            hd[[1, 1]] = d[1];
            Ok(Some(hd))
        };
        // λ_max = 1.0 (h[[0,0]]); λ_min = the closure argument (h[[1,1]]).
        let mk = |lmin: f64| {
            let mut h = Array2::<f64>::zeros((p, p));
            h[[0, 0]] = 1.0;
            h[[1, 1]] = lmin;
            h
        };
        // Genuinely well-conditioned (large-n): ratio 0.5 ≥ 1e-8 AND λ_min = 50 ≫ 1
        // ⇒ gated. NOTE the second arg of `mk` is λ_min while `h[[0,0]]` is fixed
        // at 1.0 in the closure above; we override it here to a large λ_max.
        let mut above = mk(50.0);
        above[[0, 0]] = 100.0;
        let (phi_a, grad_a, _) = joint_jeffreys_term(above.view(), z.view(), hdir).unwrap();
        assert_eq!(phi_a, 0.0);
        assert!(grad_a.iter().all(|v| *v == 0.0));
        // Relatively near-separating (ratio < 1e-8, λ_max = 1.0) ⇒ fires.
        let below_rel = mk(CONDITIONING_GATE_RELATIVE * 0.1);
        let (phi_r, _g, hphi_r) = joint_jeffreys_term(below_rel.view(), z.view(), hdir).unwrap();
        assert!(phi_r != 0.0, "relatively near-separating must fire");
        assert!(hphi_r.iter().any(|v| v.abs() > 0.0));
        // ABSOLUTELY near-separating at SMALL n: λ_max = 1.0, λ_min = 0.05 ⇒ ratio
        // 0.05 ≥ 1e-8 (the relative gate alone would WRONGLY skip), but λ_min < 1
        // ⇒ the n-aware ABSOLUTE gate fires the stabilising term. This is exactly
        // the FIX-C small-n admixture-cline regime the relative-only gate missed.
        let below_abs = mk(0.05);
        let (phi_b, _grad_b, hphi_b) =
            joint_jeffreys_term(below_abs.view(), z.view(), hdir).unwrap();
        assert!(
            phi_b != 0.0,
            "absolutely near-separating (small-n) must fire even though the relative ratio clears the gate",
        );
        assert!(
            hphi_b.iter().any(|v| v.abs() > 0.0),
            "absolute-gate firing must produce nonzero bounding curvature",
        );
    }

    #[test]
    pub(crate) fn conditioning_gate_predicate_relative_and_absolute() {
        // Unit coverage of the shared predicate's two-sided logic.
        // Well-conditioned (both gates pass) ⇒ skip.
        assert!(conditioning_gate_skips(50.0, 100.0));
        // Relatively ill-conditioned ⇒ do not skip.
        assert!(!conditioning_gate_skips(
            CONDITIONING_GATE_RELATIVE * 0.1,
            1.0
        ));
        // Absolutely near-separating at small n (ratio fine, λ_min < 1) ⇒ do not skip.
        assert!(!conditioning_gate_skips(0.05, 1.0));
        // SMOOTH boundary: λ_min at the lower (firing) knot is still fully active,
        // and anywhere inside the ramp band is only partially tapered — NOT a full
        // skip. A full skip requires clearing the UPPER (`*_CLEAR`) knot.
        assert!(!conditioning_gate_skips(
            CONDITIONING_GATE_ABSOLUTE,
            CONDITIONING_GATE_ABSOLUTE
        ));
        assert!(!conditioning_gate_skips(4.0, 100.0));
        // Comfortably identified (λ_min past the upper knot, fine ratio) ⇒ skip.
        assert!(conditioning_gate_skips(
            CONDITIONING_GATE_ABSOLUTE_CLEAR,
            CONDITIONING_GATE_ABSOLUTE_CLEAR
        ));
        // Non-positive / non-finite spectra ⇒ never skip (fully active).
        assert!(!conditioning_gate_skips(0.0, 0.0));
        assert!(!conditioning_gate_skips(f64::NAN, 100.0));
    }

    #[test]
    pub(crate) fn conditioning_gate_weight_is_continuous_and_monotone() {
        // The whole point of the smooth gate (#787): the weight is C⁰/C¹ across the
        // absolute transition band [1, 16], so the outer LAML objective does not
        // jump as β̂(ρ) carries λ_min across the boundary. Sweep λ_min upward with a
        // fixed large λ_max (relative sub-weight pinned to 0 throughout) and assert
        // the weight is 1 at/below the lower knot, 0 at/above the upper knot,
        // strictly decreasing inside, and never jumps by more than a small step.
        let lambda_max = 1.0e6; // ratio ≪ knots, so the absolute ramp dominates
        let w = |lmin: f64| conditioning_gate_weight(lmin, lambda_max);
        assert_eq!(w(CONDITIONING_GATE_ABSOLUTE), 1.0);
        assert_eq!(w(0.1), 1.0);
        assert_eq!(w(CONDITIONING_GATE_ABSOLUTE_CLEAR), 0.0);
        assert_eq!(w(100.0), 0.0);
        let mut prev = 1.0;
        let n = 200usize;
        for k in 0..=n {
            let lmin = CONDITIONING_GATE_ABSOLUTE
                + (CONDITIONING_GATE_ABSOLUTE_CLEAR - CONDITIONING_GATE_ABSOLUTE)
                    * (k as f64 / n as f64);
            let cur = w(lmin);
            assert!((0.0..=1.0).contains(&cur));
            assert!(cur <= prev + 1e-12, "weight must be non-increasing");
            assert!(
                (prev - cur).abs() < 0.1,
                "no large jumps across the smooth band (continuity)"
            );
            prev = cur;
        }
    }

    /// Desync-guard (gam#931) for the conditioning-gate value↔gradient pair.
    ///
    /// `conditioning_gate_weight` (value `G`) and `conditioning_gate_weight_grad`
    /// (its analytic partials `(∂G/∂λ_min, ∂G/∂λ_max)`) are written as two
    /// SEPARATE functions, each independently re-spelling the cubic `ramp_down`
    /// smoothstep and the `max(w_abs, w_rel)` branch selection. That is precisely
    /// the split value/derivative code path #931 exists to make non-drifting:
    /// the gradient is consumed live in the Jeffreys outer hypergradient
    /// (`gate_weight` mode-response term, gam#854), so a drift between these two
    /// would silently bias the analytic outer gradient against its own value
    /// exactly where the gate sits in its transition band.
    ///
    /// Central-difference `G` in both arguments and assert the analytic grad
    /// matches, sampling the absolute-active band, the relative-active band, and
    /// the saturated (locally-constant `G`) regimes — staying inside each branch
    /// to avoid the C¹ knots (the `max`-tie and ramp endpoints) where FD straddles
    /// a kink.
    #[test]
    pub(crate) fn a_floored_direction_dominates_the_value_roundoff_bound_2718() {
        let z = Array2::<f64>::eye(2);
        let plan_of = |lam_min: f64, lam_max: f64| {
            let h = Array2::from_diag(&Array1::from(vec![lam_max, lam_min]));
            JointJeffreysPlan::prepare(h.view(), z.view()).unwrap()
        };
        // Both directions identified above the absolute gate's clear point and
        // within a factor of two of each other: the term is off, so is its
        // rounding.
        let off = plan_of(32.0, 64.0);
        assert!(!off.is_active());
        assert_eq!(off.value_roundoff_bound(), 0.0);
        // A direction parked below the relative floor (`4e-12 < 1e-10 · 4`):
        // `g'` saturates at `1/floor = 2.5e9`, so one evaluation of the value
        // can round by `2·ε·4 · ½·(1/4 + 2.5e9) ≈ 2.2e-6`.
        let floored = plan_of(4.0e-12, 4.0).value_roundoff_bound();
        assert!(floored > 1.0e-6 && floored < 1.0e-5, "{floored:.3e}");
        // Four decades above the floor the same direction is read through
        // `1/λ`, and the bound falls by those four decades — it tracks the
        // conditioning of the log-determinant, not `ε·|Φ|`.
        let identified = plan_of(4.0e-6, 4.0).value_roundoff_bound();
        let ratio = floored / identified;
        assert!(
            ratio > 5.0e3 && ratio < 2.0e4,
            "ratio={ratio:.3e} floored={floored:.3e} identified={identified:.3e}"
        );
        // The value the bound describes is the one the full term emits.
        let h = Array2::from_diag(&Array1::from(vec![4.0, 4.0e-6]));
        let (phi, _grad, _hphi) =
            joint_jeffreys_term(h.view(), z.view(), |_: &Array1<f64>| Ok(None)).unwrap();
        assert_eq!(plan_of(4.0e-6, 4.0).value(), phi);
        assert!(phi.is_finite() && phi != 0.0);
    }

    #[test]
    pub(crate) fn conditioning_gate_weight_grad_matches_finite_difference() {
        // Each config picks (λ_min, λ_max) comfortably inside one branch:
        //  - absolute-active: λ_min in (1, 16), λ_max huge so log10(ratio) ≤ -6
        //    (w_rel = 0) ⇒ w_abs dominates and varies, ∂/∂λ_max = 0;
        //  - relative-active: λ_min above the absolute-clear knot (w_abs = 0) with
        //    log10(λ_min/λ_max) inside (-8, -6) ⇒ w_rel dominates and varies in
        //    BOTH arguments;
        //  - saturated: well inside a flat region ⇒ both partials are 0.
        let configs: [(f64, f64); 6] = [
            (8.0, 1.0e9),            // absolute band mid (w_rel = 0)
            (4.0, 1.0e9),            // absolute band lower-mid
            (12.0, 1.0e9),           // absolute band upper-mid
            (100.0, 100.0 / 1.0e-7), // relative band mid (w_abs = 0, ratio = 1e-7)
            (0.05, 1.0e9),           // saturated: w_abs = 1 (λ_min < 1), w_rel = 0
            (1.0e3, 1.0e3 / 1.0e-9), // saturated: ratio = 1e-9 < relative-clear ⇒ w_rel = 1
        ];
        for &(lmin, lmax) in &configs {
            let (g_dlmin, g_dlmax) = conditioning_gate_weight_grad(lmin, lmax);

            // Central difference in λ_min (λ_max fixed), relative step away from knots.
            let hmin = 1e-7 * lmin.abs().max(1e-3);
            let fd_dlmin = (conditioning_gate_weight(lmin + hmin, lmax)
                - conditioning_gate_weight(lmin - hmin, lmax))
                / (2.0 * hmin);
            assert!(
                (fd_dlmin - g_dlmin).abs() <= 1e-4 * g_dlmin.abs().max(1.0),
                "∂G/∂λ_min desync at (λ_min={lmin}, λ_max={lmax}): fd={fd_dlmin} analytic={g_dlmin}"
            );

            // Central difference in λ_max (λ_min fixed).
            let hmax = 1e-7 * lmax.abs().max(1e-3);
            let fd_dlmax = (conditioning_gate_weight(lmin, lmax + hmax)
                - conditioning_gate_weight(lmin, lmax - hmax))
                / (2.0 * hmax);
            assert!(
                (fd_dlmax - g_dlmax).abs() <= 1e-4 * g_dlmax.abs().max(1.0),
                "∂G/∂λ_max desync at (λ_min={lmin}, λ_max={lmax}): fd={fd_dlmax} analytic={g_dlmax}"
            );
        }
    }

    #[test]
    pub(crate) fn conditioning_gate_weight_hess_matches_finite_difference() {
        // Same branch coverage as the gradient FD test: the Hessian's three second
        // partials are checked against central differences of `conditioning_gate_weight_grad`
        // (which is itself FD-validated against the value above).
        //  - absolute-active: only ∂²/∂λ_min² is non-zero (G depends on λ_min alone);
        //  - relative-active: all three partials vary (G through log10(λ_min/λ_max));
        //  - saturated: every partial is 0.
        let configs: [(f64, f64); 6] = [
            (8.0, 1.0e9),            // absolute band mid (w_rel = 0)
            (4.0, 1.0e9),            // absolute band lower-mid
            (12.0, 1.0e9),           // absolute band upper-mid
            (100.0, 100.0 / 1.0e-7), // relative band mid (w_abs = 0, ratio = 1e-7)
            (0.05, 1.0e9),           // saturated: w_abs = 1 (λ_min < 1), w_rel = 0
            (1.0e3, 1.0e3 / 1.0e-9), // saturated: ratio = 1e-9 < relative-clear ⇒ w_rel = 1
        ];
        for &(lmin, lmax) in &configs {
            let (h_mm, h_mx, h_xx) = conditioning_gate_weight_hess(lmin, lmax);

            // ∂²G/∂λ_min² via central difference of ∂G/∂λ_min.
            let hmin = 1e-6 * lmin.abs().max(1e-3);
            let fd_mm = (conditioning_gate_weight_grad(lmin + hmin, lmax).0
                - conditioning_gate_weight_grad(lmin - hmin, lmax).0)
                / (2.0 * hmin);
            assert!(
                (fd_mm - h_mm).abs() <= 1e-3 * h_mm.abs().max(1.0),
                "∂²G/∂λ_min² desync at (λ_min={lmin}, λ_max={lmax}): fd={fd_mm} analytic={h_mm}"
            );

            // ∂²G/∂λ_max² via central difference of ∂G/∂λ_max.
            let hmax = 1e-6 * lmax.abs().max(1e-3);
            let fd_xx = (conditioning_gate_weight_grad(lmin, lmax + hmax).1
                - conditioning_gate_weight_grad(lmin, lmax - hmax).1)
                / (2.0 * hmax);
            assert!(
                (fd_xx - h_xx).abs() <= 1e-3 * h_xx.abs().max(1.0),
                "∂²G/∂λ_max² desync at (λ_min={lmin}, λ_max={lmax}): fd={fd_xx} analytic={h_xx}"
            );

            // ∂²G/∂λ_min∂λ_max via central difference of ∂G/∂λ_min in λ_max.
            let fd_mx = (conditioning_gate_weight_grad(lmin, lmax + hmax).0
                - conditioning_gate_weight_grad(lmin, lmax - hmax).0)
                / (2.0 * hmax);
            assert!(
                (fd_mx - h_mx).abs() <= 1e-3 * h_mx.abs().max(1.0),
                "∂²G/∂λ_min∂λ_max desync at (λ_min={lmin}, λ_max={lmax}): fd={fd_mx} analytic={h_mx}"
            );
        }
    }

    #[test]
    pub(crate) fn conditioning_gate_weight_third_matches_finite_difference_1082() {
        // The four third partials against central differences of the (FD-validated)
        // second partials, over the same absolute, relative and saturated configs.
        let configs: [(f64, f64); 8] = [
            (8.0, 1.0e9),
            (4.0, 1.0e9),
            (12.0, 1.0e9),
            (100.0, 100.0 / 1.0e-7),
            (0.05, 1.0e9),
            (1.0e3, 1.0e3 / 1.0e-9),
            // Absolute branch inside its band (the relative ramp is clear).
            (8.0, 1.0e3),
            (3.0, 50.0),
        ];
        let mut nonzero_configs = 0usize;
        for &(lmin, lmax) in &configs {
            let (t_mmm, t_mmx, t_mxx, t_xxx) = conditioning_gate_weight_third(lmin, lmax);
            if t_mmm != 0.0 || t_mmx != 0.0 || t_mxx != 0.0 || t_xxx != 0.0 {
                nonzero_configs += 1;
            }
            let hmin = 1e-6 * lmin.abs().max(1e-3);
            let hmax = 1e-6 * lmax.abs().max(1e-3);
            let checks = [
                (
                    "G111",
                    t_mmm,
                    (conditioning_gate_weight_hess(lmin + hmin, lmax).0
                        - conditioning_gate_weight_hess(lmin - hmin, lmax).0)
                        / (2.0 * hmin),
                ),
                (
                    "G112",
                    t_mmx,
                    (conditioning_gate_weight_hess(lmin, lmax + hmax).0
                        - conditioning_gate_weight_hess(lmin, lmax - hmax).0)
                        / (2.0 * hmax),
                ),
                (
                    "G122",
                    t_mxx,
                    (conditioning_gate_weight_hess(lmin, lmax + hmax).1
                        - conditioning_gate_weight_hess(lmin, lmax - hmax).1)
                        / (2.0 * hmax),
                ),
                (
                    "G222",
                    t_xxx,
                    (conditioning_gate_weight_hess(lmin, lmax + hmax).2
                        - conditioning_gate_weight_hess(lmin, lmax - hmax).2)
                        / (2.0 * hmax),
                ),
            ];
            for (label, analytic, fd) in checks {
                assert!(
                    (fd - analytic).abs() <= 1e-3 * analytic.abs().max(1.0),
                    "{label} desync at (λ_min={lmin}, λ_max={lmax}): fd={fd} analytic={analytic}"
                );
            }
        }
        // The relative band (two configs) and the absolute band (two configs) must
        // both be exercised with nonzero third partials; saturated ones are zero.
        assert!(
            nonzero_configs >= 4,
            "only {nonzero_configs} configs reach a transition band"
        );
    }

    #[test]
    pub(crate) fn conditioning_gate_weight_fourth_matches_finite_difference_2894() {
        // The five fourth partials against central differences of the (FD-validated)
        // third partials, over the configs of the third-partial check.
        let configs: [(f64, f64); 8] = [
            (8.0, 1.0e9),
            (4.0, 1.0e9),
            (12.0, 1.0e9),
            (100.0, 100.0 / 1.0e-7),
            (0.05, 1.0e9),
            (1.0e3, 1.0e3 / 1.0e-9),
            (8.0, 1.0e3),
            (3.0, 50.0),
        ];
        let mut nonzero_configs = 0usize;
        for &(lmin, lmax) in &configs {
            let (q_mmmm, q_mmmx, q_mmxx, q_mxxx, q_xxxx) =
                conditioning_gate_weight_fourth(lmin, lmax);
            if [q_mmmm, q_mmmx, q_mmxx, q_mxxx, q_xxxx].iter().any(|v| *v != 0.0) {
                nonzero_configs += 1;
            }
            let hmin = 1e-6 * lmin.abs().max(1e-3);
            let hmax = 1e-6 * lmax.abs().max(1e-3);
            let d_min = |pick: fn((f64, f64, f64, f64)) -> f64| {
                (pick(conditioning_gate_weight_third(lmin + hmin, lmax))
                    - pick(conditioning_gate_weight_third(lmin - hmin, lmax)))
                    / (2.0 * hmin)
            };
            let d_max = |pick: fn((f64, f64, f64, f64)) -> f64| {
                (pick(conditioning_gate_weight_third(lmin, lmax + hmax))
                    - pick(conditioning_gate_weight_third(lmin, lmax - hmax)))
                    / (2.0 * hmax)
            };
            let checks = [
                ("G1111", q_mmmm, d_min(|t| t.0)),
                ("G1112", q_mmmx, d_max(|t| t.0)),
                ("G1122", q_mmxx, d_max(|t| t.1)),
                ("G1222", q_mxxx, d_max(|t| t.2)),
                ("G2222", q_xxxx, d_max(|t| t.3)),
            ];
            for (label, analytic, fd) in checks {
                assert!(
                    (fd - analytic).abs() <= 1e-3 * analytic.abs().max(1.0),
                    "{label} desync at (λ_min={lmin}, λ_max={lmax}): fd={fd} analytic={analytic}"
                );
            }
        }
        // Only the relative band carries a fourth partial: the absolute ramp is cubic.
        assert!(
            nonzero_configs >= 2,
            "only {nonzero_configs} configs reach the relative transition band"
        );
    }

    /// gam#2765: the floor-collapse factor reads `λ_max`, so inside
    /// `REDUCED_INFO_RELATIVE_FLOOR·λ_max ∈ (1, 16)` every partial of the gate gains a
    /// `λ_max` motion. Each order is graded against a central difference of the order
    /// below, in the dimensionless coordinates `λ_min^a·λ_max^b·∂^{a+b}G`: at
    /// `λ_max ≈ 1e10` a `λ_max` partial is about `1e-11`, so an absolute bar would pass
    /// on any value. The spectral gate is held saturated on, inside its relative band,
    /// and off.
    #[test]
    pub(crate) fn conditioning_gate_partials_match_finite_difference_on_the_floor_collapse_band_2765()
    {
        let configs: [(f64, f64); 4] = [
            (0.05, 5.0e10),  // spectral gate saturated on; only the floor factor moves
            (8.0, 3.0e10),   // absolute band under a saturated relative ramp: G's max is 1
            (5.0e3, 5.0e10), // relative band mid (ratio 1e-7) inside the floor band
            (1.0e6, 5.0e10), // spectral gate off: every partial is zero
        ];
        let mut moving_configs = 0usize;
        for &(lmin, lmax) in &configs {
            let (hmin, hmax) = (1e-6 * lmin, 1e-6 * lmax);
            let grade = |label: &str, scale: f64, analytic: f64, fd: f64| {
                let (scaled_analytic, scaled_fd) = (scale * analytic, scale * fd);
                assert!(
                    (scaled_analytic - scaled_fd).abs()
                        <= 1e-5 * scaled_analytic.abs().max(scaled_fd.abs()).max(1e-6),
                    "{label} desync at (λ_min={lmin:e}, λ_max={lmax:e}): \
                     scaled analytic={scaled_analytic:e} scaled fd={scaled_fd:e}"
                );
            };
            let d_min = |f: &dyn Fn(f64, f64) -> f64| {
                (f(lmin + hmin, lmax) - f(lmin - hmin, lmax)) / (2.0 * hmin)
            };
            let d_max = |f: &dyn Fn(f64, f64) -> f64| {
                (f(lmin, lmax + hmax) - f(lmin, lmax - hmax)) / (2.0 * hmax)
            };

            let (g_min, g_max) = conditioning_gate_weight_grad(lmin, lmax);
            grade("G_min", lmin, g_min, d_min(&|a, b| conditioning_gate_weight(a, b)));
            grade("G_max", lmax, g_max, d_max(&|a, b| conditioning_gate_weight(a, b)));

            let (g_mm, g_mx, g_xx) = conditioning_gate_weight_hess(lmin, lmax);
            grade("G_mm", lmin * lmin, g_mm, d_min(&|a, b| conditioning_gate_weight_grad(a, b).0));
            grade("G_mx", lmin * lmax, g_mx, d_max(&|a, b| conditioning_gate_weight_grad(a, b).0));
            grade("G_xx", lmax * lmax, g_xx, d_max(&|a, b| conditioning_gate_weight_grad(a, b).1));

            let (g_mmm, g_mmx, g_mxx, g_xxx) = conditioning_gate_weight_third(lmin, lmax);
            grade("G_mmm", lmin.powi(3), g_mmm, d_min(&|a, b| conditioning_gate_weight_hess(a, b).0));
            grade(
                "G_mmx",
                lmin * lmin * lmax,
                g_mmx,
                d_max(&|a, b| conditioning_gate_weight_hess(a, b).0),
            );
            grade(
                "G_mxx",
                lmin * lmax * lmax,
                g_mxx,
                d_max(&|a, b| conditioning_gate_weight_hess(a, b).1),
            );
            grade("G_xxx", lmax.powi(3), g_xxx, d_max(&|a, b| conditioning_gate_weight_hess(a, b).2));

            let (q_mmmm, q_mmmx, q_mmxx, q_mxxx, q_xxxx) =
                conditioning_gate_weight_fourth(lmin, lmax);
            grade(
                "G_mmmm",
                lmin.powi(4),
                q_mmmm,
                d_min(&|a, b| conditioning_gate_weight_third(a, b).0),
            );
            grade(
                "G_mmmx",
                lmin.powi(3) * lmax,
                q_mmmx,
                d_max(&|a, b| conditioning_gate_weight_third(a, b).0),
            );
            grade(
                "G_mmxx",
                lmin * lmin * lmax * lmax,
                q_mmxx,
                d_max(&|a, b| conditioning_gate_weight_third(a, b).1),
            );
            grade(
                "G_mxxx",
                lmin * lmax.powi(3),
                q_mxxx,
                d_max(&|a, b| conditioning_gate_weight_third(a, b).2),
            );
            grade(
                "G_xxxx",
                lmax.powi(4),
                q_xxxx,
                d_max(&|a, b| conditioning_gate_weight_third(a, b).3),
            );

            if (lmax * g_max).abs() > 1e-2 {
                moving_configs += 1;
            }
        }
        // Without the floor factor the two saturated configs have no λ_max motion at all.
        assert!(
            moving_configs >= 3,
            "only {moving_configs} configs carry a λ_max motion on the floor band"
        );
    }

    /// gam#2765: an event row approaching the survival marginal-slope follow-up face sends
    /// `λ_max` without limit through its `−ln η′₁` curvature, and the relative floor tracks
    /// it. Without the floor-collapse factor every eigenvalue's `g` became `ln floor ± 1`,
    /// so `Φ ≈ ½·m·ln(1e-10·λ_max)`. Lane sw4 job 406719 (log
    /// `sw4-logs/margin1.406719.log`) measured Φ rising 286.76 over the step that put
    /// min η′₁ at 1.1e-16, against a 20.90 rise in the plain objective. The value must
    /// stay below `½·m·(ln Λ + 1)` at every `λ_max` and be exactly zero once the floor
    /// has crossed the gate band.
    #[test]
    pub(crate) fn jeffreys_value_is_bounded_as_the_largest_reduced_eigenvalue_diverges_2765() {
        let z = Array2::<f64>::eye(3);
        let ceiling = 0.5 * 3.0 * (CONDITIONING_GATE_ABSOLUTE_CLEAR.ln() + 1.0);
        let collapsed_from = CONDITIONING_GATE_ABSOLUTE_CLEAR / REDUCED_INFO_RELATIVE_FLOOR;
        let mut active_values = 0usize;
        for lambda_max in [1.0e6, 1.0e9, 3.0e10, 1.0e12, 1.0e16, 1.0e32] {
            let h = Array2::from_diag(&Array1::from(vec![0.5, 3.0, lambda_max]));
            let plan = JointJeffreysPlan::prepare(h.view(), z.view()).expect("diagonal plan");
            let value = plan.value();
            assert!(value.is_finite(), "Φ at λ_max={lambda_max:e} is {value}");
            assert!(
                value <= ceiling,
                "Φ={value:e} at λ_max={lambda_max:e} out-pays the ceiling {ceiling:e}"
            );
            if lambda_max >= collapsed_from {
                assert!(
                    !plan.is_active() && value == 0.0 && plan.value_roundoff_bound() == 0.0,
                    "the floor has crossed the gate band at λ_max={lambda_max:e}, so the term \
                     must be off: value={value:e} weight={:e}",
                    plan.conditioning_gate_weight()
                );
            } else if value != 0.0 {
                active_values += 1;
            }
        }
        // Below the band the under-identified direction keeps the term on, so the bound is
        // not met by switching the term off everywhere.
        assert!(active_values >= 3, "only {active_values} spectra kept the term on");
    }

    #[test]
    pub(crate) fn simple_eigenvalue_fourth_form_matches_fd_of_third_2894() {
        // `A(t) = A0 + t·X4` is linear, so the derivative of the third form along X4 is
        // exactly the pure fourth form: no higher information derivative enters. The
        // third form is taken in the perturbed eigenbasis, for the smallest and the
        // largest eigenvalue.
        fn argmin(values: &Array1<f64>) -> usize {
            (0..values.len())
                .min_by(|&i, &j| values[i].total_cmp(&values[j]))
                .expect("non-empty spectrum")
        }
        fn argmax(values: &Array1<f64>) -> usize {
            (0..values.len())
                .max_by(|&i, &j| values[i].total_cmp(&values[j]))
                .expect("non-empty spectrum")
        }
        let symmetric = |raw: Array2<f64>| (&raw + &raw.t()) * 0.5;
        let a0 = array![
            [2.0, 0.3, -0.1, 0.05],
            [0.3, 3.5, 0.2, -0.15],
            [-0.1, 0.2, 5.0, 0.25],
            [0.05, -0.15, 0.25, 8.0]
        ];
        let x1 = symmetric(array![
            [0.4, -0.2, 0.1, 0.3],
            [0.1, 0.25, -0.3, 0.05],
            [0.2, -0.1, -0.35, 0.15],
            [-0.05, 0.2, 0.1, 0.5]
        ]);
        let x2 = symmetric(array![
            [-0.3, 0.15, 0.2, -0.1],
            [0.25, 0.4, 0.05, 0.2],
            [-0.15, 0.3, 0.1, -0.25],
            [0.1, -0.05, 0.35, -0.2]
        ]);
        let x3 = symmetric(array![
            [0.2, 0.35, -0.25, 0.1],
            [-0.1, -0.15, 0.3, 0.2],
            [0.3, 0.05, 0.45, -0.1],
            [0.15, 0.25, -0.2, 0.3]
        ]);
        let x4 = symmetric(array![
            [0.1, -0.3, 0.2, 0.25],
            [0.2, -0.25, 0.15, -0.1],
            [0.05, 0.35, -0.2, 0.3],
            [-0.2, 0.1, 0.25, 0.15]
        ]);
        let spectral_frame = |matrix: &Array2<f64>, pick: fn(&Array1<f64>) -> usize| {
            let (evals, evecs) = matrix.eigh(Side::Lower).expect("symmetric spectrum");
            let e = pick(&evals);
            let scale = evals.iter().fold(1.0_f64, |acc, value| acc.max(value.abs()));
            let tie_tolerance = 64.0 * f64::EPSILON * scale;
            let rotate = |x: &Array2<f64>| evecs.t().dot(x).dot(&evecs);
            (evals, e, tie_tolerance, [rotate(&x1), rotate(&x2), rotate(&x3), rotate(&x4)])
        };
        for (label, pick) in [("min", argmin as fn(&Array1<f64>) -> usize), ("max", argmax)] {
            let (evals, e, tie_tolerance, rotated) = spectral_frame(&a0, pick);
            let fourth = simple_eigenvalue_fourth_form(
                &evals,
                tie_tolerance,
                e,
                [&rotated[0], &rotated[1], &rotated[2], &rotated[3]],
            );
            let step = 1.0e-5;
            let third_at = |sign: f64| {
                let (evals, e, tie_tolerance, rotated) =
                    spectral_frame(&(&a0 + &(&x4 * (sign * step))), pick);
                simple_eigenvalue_third_form(
                    &evals,
                    tie_tolerance,
                    e,
                    [&rotated[0], &rotated[1], &rotated[2]],
                )
            };
            let fd = (third_at(1.0) - third_at(-1.0)) / (2.0 * step);
            assert!(
                (fourth - fd).abs() <= 1.0e-6 * (1.0 + fd.abs()),
                "{label}: fourth form={fourth:e} fd of third={fd:e}"
            );
            assert!(
                fourth.abs() > 1.0e-4,
                "{label}: the fixture must exercise a nonzero fourth form, got {fourth:e}"
            );
        }
    }

    #[test]
    pub(crate) fn floor_sensitivities_match_finite_difference_2894() {
        // The four floor channels the second completion drift reads, against central
        // differences of the (FD-validated) lower orders on every branch of the capped
        // inverse: a floor-bound cap, a gate-bound cap, the log window, the floor plateau
        // and the saturating negative branch.
        let points: [(f64, f64); 5] = [(30.0, 20.0), (30.0, 2.0), (5.0, 2.0), (0.7, 2.0), (-0.6, 2.0)];
        let mut nonzero_points = 0usize;
        for &(lam, floor) in &points {
            let h_floor = 1e-6 * floor.abs().max(1.0);
            let h_lam = 1e-6 * lam.abs().max(1.0);
            let d_floor = |f: fn(f64, f64) -> f64| {
                (f(lam, floor + h_floor) - f(lam, floor - h_floor)) / (2.0 * h_floor)
            };
            let d_lam = |f: fn(f64, f64) -> f64| {
                (f(lam + h_lam, floor) - f(lam - h_lam, floor)) / (2.0 * h_lam)
            };
            let checks = [
                (
                    "antiderivative floor fourth",
                    jeffreys_antiderivative_floor_fourth_sensitivity(lam, floor),
                    d_floor(jeffreys_antiderivative_floor_third_sensitivity),
                ),
                (
                    "inverse floor third",
                    floored_inverse_floor_third_sensitivity(lam, floor),
                    d_floor(floored_inverse_floor_second_sensitivity),
                ),
                (
                    "inverse lambda floor second",
                    floored_inverse_lambda_floor_second_sensitivity(lam, floor),
                    d_lam(floored_inverse_floor_second_sensitivity),
                ),
                (
                    "inverse lambda lambda floor",
                    floored_inverse_lambda_lambda_floor_sensitivity(lam, floor),
                    d_lam(floored_inverse_lambda_floor_sensitivity),
                ),
            ];
            if checks.iter().any(|(_, analytic, _)| *analytic != 0.0) {
                nonzero_points += 1;
            }
            for (label, analytic, fd) in checks {
                assert!(
                    (fd - analytic).abs() <= 1e-6 * analytic.abs().max(1.0),
                    "{label} desync at (λ={lam}, floor={floor}): fd={fd:e} analytic={analytic:e}"
                );
            }
        }
        // The floor-bound cap, the plateau and the negative branch carry nonzero channels.
        assert!(nonzero_points >= 3, "only {nonzero_points} points reach a floor-sensitive branch");
    }

    /// gam#2982: on the bottom saturation `g = ln(floor) − 1 + G(λ/floor)`, every published
    /// partial is the central difference of the one it differentiates, from `t = λ/floor` near
    /// zero through the steepest slope (`t⁴ = 3/5`) to deep saturation; and every partial is
    /// continuous across `λ = 0`, so a structurally null eigenvalue that roundoff lands on
    /// either side of zero sees one criterion.
    #[test]
    fn bottom_saturation_partials_match_finite_difference_and_join_the_plateau_2982() {
        let floor = 2.0;
        type Channel = fn(f64, f64) -> f64;
        // (label, analytic, differentiated function, true to difference in λ, false in floor).
        let channels: [(&str, Channel, Channel, bool); 14] = [
            ("d = ∂λ g", floored_inverse, jeffreys_antiderivative, true),
            ("g_f = ∂f g", jeffreys_antiderivative_floor_sensitivity, jeffreys_antiderivative, false),
            (
                "g_ff = ∂f g_f",
                jeffreys_antiderivative_floor_second_sensitivity,
                jeffreys_antiderivative_floor_sensitivity,
                false,
            ),
            (
                "g_fff = ∂f g_ff",
                jeffreys_antiderivative_floor_third_sensitivity,
                jeffreys_antiderivative_floor_second_sensitivity,
                false,
            ),
            (
                "g_ffff = ∂f g_fff",
                jeffreys_antiderivative_floor_fourth_sensitivity,
                jeffreys_antiderivative_floor_third_sensitivity,
                false,
            ),
            ("d_λ = ∂λ d", floored_inverse_prime, floored_inverse, true),
            ("d_f = ∂f d", floored_inverse_floor_sensitivity, floored_inverse, false),
            (
                "d_f = ∂λ g_f",
                floored_inverse_floor_sensitivity,
                jeffreys_antiderivative_floor_sensitivity,
                true,
            ),
            (
                "d_λf = ∂λ d_f",
                floored_inverse_lambda_floor_sensitivity,
                floored_inverse_floor_sensitivity,
                true,
            ),
            ("d_λf = ∂f d_λ", floored_inverse_lambda_floor_sensitivity, floored_inverse_prime, false),
            (
                "d_ff = ∂f d_f",
                floored_inverse_floor_second_sensitivity,
                floored_inverse_floor_sensitivity,
                false,
            ),
            (
                "d_fff = ∂f d_ff",
                floored_inverse_floor_third_sensitivity,
                floored_inverse_floor_second_sensitivity,
                false,
            ),
            (
                "d_λff = ∂λ d_ff",
                floored_inverse_lambda_floor_second_sensitivity,
                floored_inverse_floor_second_sensitivity,
                true,
            ),
            (
                "d_λλf = ∂λ d_λf",
                floored_inverse_lambda_lambda_floor_sensitivity,
                floored_inverse_lambda_floor_sensitivity,
                true,
            ),
        ];
        let steepest = -(0.6_f64).powf(0.25) * floor;
        for lam in [-0.01, -0.6, steepest, -3.0, -80.0] {
            let step = 1e-6 * lam.abs().max(1.0);
            for &(label, analytic, antiderivative, in_lambda) in &channels {
                let fd = if in_lambda {
                    (antiderivative(lam + step, floor) - antiderivative(lam - step, floor)) / (2.0 * step)
                } else {
                    (antiderivative(lam, floor + 1e-6) - antiderivative(lam, floor - 1e-6)) / 2e-6
                };
                let value = analytic(lam, floor);
                assert!(
                    (fd - value).abs() <= 1e-6 * value.abs().max(fd.abs()) + 1e-9,
                    "{label} at λ = {lam}, floor = {floor}: analytic {value:e} vs central difference {fd:e}"
                );
            }
        }
        // The steepest slope is the divided-difference bound the kernel documents.
        let slope = floored_inverse_prime(steepest, floor).abs() * floor * floor;
        assert!(
            (slope - 4.0 * 0.6_f64.powf(0.75) / 2.56).abs() <= 1e-14,
            "steepest bottom slope {slope} · floor²"
        );
        // G against its textbook closed form, and its limit.
        let r = std::f64::consts::SQRT_2;
        for t in [-1e-4, -0.3, -1.0, -2.5, -1e3] {
            let textbook = ((t * t + r * t + 1.0) / (t * t - r * t + 1.0)).ln() / (4.0 * r)
                + ((r * t + 1.0).atan() + (r * t - 1.0).atan()) / (2.0 * r);
            let value = bottom_profile_antiderivative(t);
            assert!((value - textbook).abs() <= 1e-15 * (1.0 + textbook.abs()), "G({t}) = {value} vs {textbook}");
        }
        let floor_limit = floor.ln() - 1.0 - std::f64::consts::PI / (2.0 * r);
        assert!((jeffreys_antiderivative(-1e12 * floor, floor) - floor_limit).abs() <= 1e-15 * floor_limit.abs());
        // Across zero: a partial reading at most four λ-derivatives of g joins the plateau, so
        // `λ = −δ` and `λ = 0` agree to O(δ) on every channel. The old `floor/(floor − λ)²`
        // branch put `d_λ(0⁻) = 2/floor²` against the plateau's 0.
        let delta = 1e-9 * floor;
        for &(label, analytic, _, _) in &channels {
            let (below, at) = (analytic(-delta, floor), analytic(0.0, floor));
            assert!(
                (below - at).abs() <= 1e-8 * (1.0 + at.abs()),
                "{label} jumps across λ = 0: {below:e} below vs {at:e} on the plateau"
            );
        }
    }

    #[test]
    pub(crate) fn simple_eigenvector_second_drift_matches_fd_of_the_first_2894() {
        // `A(t, s) = A0 + t·X + s·Y + t·s·Z`: along s the first eigenvector derivative in t reads
        // the moving direction `X + s·Z`, so its central difference in s is the mixed second
        // derivative with `E_uw = Z`. Compared in ambient coordinates, with the eigenvector's
        // sign aligned to the base.
        fn argmin(values: &Array1<f64>) -> usize {
            (0..values.len())
                .min_by(|&i, &j| values[i].total_cmp(&values[j]))
                .expect("non-empty spectrum")
        }
        fn argmax(values: &Array1<f64>) -> usize {
            (0..values.len())
                .max_by(|&i, &j| values[i].total_cmp(&values[j]))
                .expect("non-empty spectrum")
        }
        let symmetric = |raw: Array2<f64>| (&raw + &raw.t()) * 0.5;
        let a0 = array![
            [2.0, 0.3, -0.1, 0.05],
            [0.3, 3.5, 0.2, -0.15],
            [-0.1, 0.2, 5.0, 0.25],
            [0.05, -0.15, 0.25, 8.0]
        ];
        let x = symmetric(array![
            [0.4, -0.2, 0.1, 0.3],
            [0.1, 0.25, -0.3, 0.05],
            [0.2, -0.1, -0.35, 0.15],
            [-0.05, 0.2, 0.1, 0.5]
        ]);
        let y = symmetric(array![
            [-0.3, 0.15, 0.2, -0.1],
            [0.25, 0.4, 0.05, 0.2],
            [-0.15, 0.3, 0.1, -0.25],
            [0.1, -0.05, 0.35, -0.2]
        ]);
        let zmat = symmetric(array![
            [0.2, 0.35, -0.25, 0.1],
            [-0.1, -0.15, 0.3, 0.2],
            [0.3, 0.05, 0.45, -0.1],
            [0.15, 0.25, -0.2, 0.3]
        ]);
        let (base_evals, base_evecs) = a0.eigh(Side::Lower).expect("symmetric spectrum");
        let tie_of = |values: &Array1<f64>| {
            64.0 * f64::EPSILON * values.iter().fold(1.0_f64, |acc, value| acc.max(value.abs()))
        };
        for (label, pick) in [("min", argmin as fn(&Array1<f64>) -> usize), ("max", argmax)] {
            let e = pick(&base_evals);
            let rotate = |matrix: &Array2<f64>, basis: &Array2<f64>| basis.t().dot(matrix).dot(basis);
            let reduced = simple_eigenvector_second_drift(
                &base_evals,
                tie_of(&base_evals),
                e,
                &rotate(&x, &base_evecs),
                &rotate(&y, &base_evecs),
                &rotate(&zmat, &base_evecs),
            );
            let analytic = base_evecs.dot(&reduced);
            let first_at = |s: f64| {
                let (evals, mut evecs) =
                    (&a0 + &(&y * s)).eigh(Side::Lower).expect("perturbed spectrum");
                let e_s = pick(&evals);
                if evecs.column(e_s).dot(&base_evecs.column(e)) < 0.0 {
                    evecs.column_mut(e_s).mapv_inplace(|value| -value);
                }
                let direction = rotate(&(&x + &(&zmat * s)), &evecs);
                let tie = tie_of(&evals);
                let reduced_first = Array1::from_shape_fn(evals.len(), |k| {
                    direction[[k, e_s]] * simple_eigenvalue_gap_inverse(&evals, tie, e_s, k)
                });
                evecs.dot(&reduced_first)
            };
            let step = 1.0e-5;
            let fd = (first_at(step) - first_at(-step)) / (2.0 * step);
            let scale = fd.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
            assert!(scale > 1.0e-4, "{label}: the fixture must exercise a nonzero second drift");
            let error = (&analytic - &fd).iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
            assert!(
                error <= 1.0e-6 * scale.max(1.0),
                "{label}: analytic={analytic:?} fd={fd:?} error={error:e}"
            );
        }
    }

    #[test]
    pub(crate) fn empty_span_yields_zero_term() {
        let h = Array2::<f64>::eye(3);
        let z = Array2::<f64>::zeros((3, 0));
        let hdir = |_: &Array1<f64>| -> Result<Option<Array2<f64>>, String> {
            Ok(Some(Array2::<f64>::zeros((3, 3))))
        };
        let (phi, grad, hphi) = joint_jeffreys_term(h.view(), z.view(), hdir).unwrap();
        assert_eq!(phi, 0.0);
        assert!(grad.iter().all(|v| *v == 0.0));
        assert!(hphi.iter().all(|v| *v == 0.0));
    }

    // ---- cheap matrix-free conditioning pre-check ----

    /// Build a diagonal-matvec closure for a synthetic spectrum (the joint
    /// information on the full span is `H` itself, so a diagonal `H` exercises the
    /// Lanczos bound against a known `[λ_min, λ_max]`).
    pub(crate) fn diag_hv(
        diag: Vec<f64>,
    ) -> impl FnMut(&Array1<f64>) -> Result<Array1<f64>, String> {
        move |v: &Array1<f64>| {
            let mut out = Array1::<f64>::zeros(v.len());
            for (i, &d) in diag.iter().enumerate() {
                out[i] = d * v[i];
            }
            Ok(out)
        }
    }

    #[test]
    pub(crate) fn cheap_precheck_skips_clearly_well_conditioned_large_p() {
        // A wide well-conditioned spectrum: every eigenvalue in
        // [200, 250], so λ_min = 200 clears the 8x margin on the smooth absolute
        // clear knot (16) and the ratio 0.8 clears the relative margin. The
        // conservative Lanczos bounds must still clear both gates ⇒ skippable.
        // This is the common large-p fast path the pre-check exists to make
        // matrix-free-free of any dense formation.
        let p = 200usize;
        let mut diag = vec![220.0; p];
        diag[0] = 200.0; // λ_min
        diag[1] = 250.0; // λ_max
        let skippable = jeffreys_term_skippable_via_matvec(diag_hv(diag), p).unwrap();
        assert!(
            skippable,
            "clearly well-conditioned wide fit must be skippable"
        );
    }

    #[test]
    pub(crate) fn cheap_precheck_does_not_skip_near_separating() {
        // One near-zero eigenvalue (λ_min = 1e-3) below the absolute gate (1.0):
        // the term is genuinely needed here. The conservative bounds must NOT
        // certify skippable, so the caller falls through to the exact formation.
        let p = 200usize;
        let mut diag = vec![50.0; p];
        diag[7] = 1e-3; // near-separating direction
        let skippable = jeffreys_term_skippable_via_matvec(diag_hv(diag), p).unwrap();
        assert!(
            !skippable,
            "a near-separating direction must NOT be skipped (term is needed)"
        );
    }

    #[test]
    pub(crate) fn skippable_runs_the_bounds_only_above_the_lanczos_steps() {
        // At p ≤ CHEAP_PRECHECK_LANCZOS_STEPS the Krylov space is the whole space,
        // so the bounds would cost what the exact spectrum does: no product runs
        // and the exact spectrum decides.
        let p = CHEAP_PRECHECK_LANCZOS_STEPS;
        let products = std::cell::Cell::new(0usize);
        let counting_hv = |v: &Array1<f64>| -> Result<Array1<f64>, String> {
            products.set(products.get() + 1);
            Ok(v * 100.0)
        };
        let h = Array2::<f64>::eye(p) * 100.0;
        assert!(jeffreys_term_skippable(counting_hv, p, move || Ok(Some(h))).unwrap());
        assert_eq!(products.get(), 0, "the bounds must not run at p = {p}");

        // One coordinate wider, the bounds run and certify a clearly
        // well-conditioned spectrum without forming H.
        let wide = p + 1;
        let mut wide_diag = vec![220.0; wide];
        wide_diag[0] = 200.0; // λ_min
        wide_diag[1] = 250.0; // λ_max
        let wide_products = std::cell::Cell::new(0usize);
        let mut wide_spectrum = diag_hv(wide_diag.clone());
        let wide_hv = |v: &Array1<f64>| -> Result<Array1<f64>, String> {
            wide_products.set(wide_products.get() + 1);
            wide_spectrum(v)
        };
        let formations = std::cell::Cell::new(0usize);
        let wide_dense = || -> Result<Option<Array2<f64>>, String> {
            formations.set(formations.get() + 1);
            Ok(Some(Array2::from_diag(&Array1::from_vec(wide_diag.clone()))))
        };
        assert!(jeffreys_term_skippable(wide_hv, wide, wide_dense).unwrap());
        assert!(wide_products.get() > 0, "the bounds must run at p = {wide}");
        assert_eq!(formations.get(), 0, "certified bounds must not form H");
    }

    #[test]
    pub(crate) fn skippable_certifies_a_margin_refused_spectrum_through_the_exact_spectrum() {
        // λ_min = 20 clears the absolute knot (16) but not the bounds' 8× margin
        // on it (128), at a width where the bounds run. The bounds refuse, the
        // exact spectrum certifies, and a declined formation certifies nothing.
        let p = 200usize;
        let mut diag = vec![50.0; p];
        diag[3] = 20.0;
        assert!(!jeffreys_term_skippable_via_matvec(diag_hv(diag.clone()), p).unwrap());
        let h = Array2::from_diag(&Array1::from_vec(diag.clone()));
        assert!(jeffreys_term_skippable(diag_hv(diag.clone()), p, move || Ok(Some(h))).unwrap());
        let declined = || -> Result<Option<Array2<f64>>, String> { Ok(None) };
        assert!(!jeffreys_term_skippable(diag_hv(diag), p, declined).unwrap());
    }

    #[test]
    pub(crate) fn cheap_precheck_does_not_skip_marginal_absolute() {
        // Absolutely marginal: λ_min = 2.0 clears the bare absolute gate (1.0) but
        // NOT the 8× safety margin (needs ≥ 8). The conservative pre-check must
        // refuse to skip even though the EXACT gate would skip — the asymmetric
        // safety bias (false fall-through is cheap, false skip is fatal).
        let p = 200usize;
        let mut diag = vec![50.0; p];
        diag[3] = 2.0;
        let skippable = jeffreys_term_skippable_via_matvec(diag_hv(diag), p).unwrap();
        assert!(
            !skippable,
            "λ_min within the 8× absolute margin must conservatively fall through"
        );
    }

    #[test]
    pub(crate) fn cheap_precheck_skip_implies_exact_gate_skips() {
        // CONSISTENCY: wherever the cheap pre-check declares skippable, the EXACT
        // conditioning gate on the same spectrum must also skip (return the zero
        // term). This is the byte-identical-on-skip guarantee. Sweep a range of
        // well-conditioned spectra and assert the implication.
        let p = 150usize;
        let z = Array2::<f64>::eye(p);
        let hdir = |_: &Array1<f64>| -> Result<Option<Array2<f64>>, String> {
            Ok(Some(Array2::<f64>::zeros((p, p))))
        };
        for &lmin in &[10.0_f64, 25.0, 80.0, 200.0] {
            let mut diag = vec![lmin * 4.0; p];
            diag[0] = lmin;
            let cheap_skip = jeffreys_term_skippable_via_matvec(diag_hv(diag.clone()), p).unwrap();
            if cheap_skip {
                // The exact path on the same dense H must produce the zero term.
                let mut h = Array2::<f64>::zeros((p, p));
                for (i, &d) in diag.iter().enumerate() {
                    h[[i, i]] = d;
                }
                let (phi, grad, hphi) = joint_jeffreys_term(h.view(), z.view(), hdir).unwrap();
                assert_eq!(
                    phi, 0.0,
                    "cheap-skip ⇒ exact phi must be zero (byte-identical)"
                );
                assert!(grad.iter().all(|v| *v == 0.0));
                assert!(hphi.iter().all(|v| *v == 0.0));
            }
        }
    }

    #[test]
    pub(crate) fn dense_skip_matches_exact_gate() {
        // #1389: the EXACT dense gate replaces the old unconditional "never skip"
        // on small systems. A well-conditioned SMALL spectrum must be
        // declared skippable AND be byte-identical to forming the gated-off term —
        // the per-cycle / per-outer-eval Jeffreys all-axes sweep the constant-scale
        // survival location-scale fit was paying on a system this size — while a
        // near-separating small spectrum must NOT skip so the exact term still fires
        // where the curvature is needed.
        let p = 51; // a small joint system (the BMS-probit width)
        let z = Array2::<f64>::eye(p);
        let hdir = |_: &Array1<f64>| -> Result<Option<Array2<f64>>, String> {
            Ok(Some(Array2::<f64>::zeros((p, p))))
        };

        // Well-conditioned: λ_min = 100 clears both gate knots. The exact
        // eigenvalues need NO safety margin (unlike the conservative matvec bound),
        // so this small system — which the old floor refused to ever skip — is now
        // skippable, and the exact term on the same H is the zero term.
        let mut h_ok = Array2::<f64>::zeros((p, p));
        for i in 0..p {
            h_ok[[i, i]] = 100.0;
        }
        assert!(
            jeffreys_term_skippable_dense(h_ok.view()).unwrap(),
            "a well-conditioned small system must be skippable"
        );
        let (phi, grad, hphi) = joint_jeffreys_term(h_ok.view(), z.view(), hdir).unwrap();
        assert_eq!(
            phi, 0.0,
            "dense-skip ⇒ exact phi must be zero (byte-identical)"
        );
        assert!(grad.iter().all(|v| *v == 0.0));
        assert!(hphi.iter().all(|v| *v == 0.0));

        // Near-separating: one near-zero eigenvalue (λ_min = 1e-3) below the
        // absolute gate (1.0). The Firth term is genuinely needed ⇒ must NOT skip.
        let mut h_bad = Array2::<f64>::zeros((p, p));
        for i in 0..p {
            h_bad[[i, i]] = 50.0;
        }
        h_bad[[7, 7]] = 1e-3;
        assert!(
            !jeffreys_term_skippable_dense(h_bad.view()).unwrap(),
            "a near-separating small system must NOT be skipped (term is needed)"
        );
    }

    #[test]
    pub(crate) fn cheap_precheck_bails_on_nonfinite_matvec() {
        // A matvec that returns non-finite values cannot certify conditioning ⇒
        // the pre-check must return false (never skip on an unresolved estimate).
        let p = 200usize;
        let hv = |v: &Array1<f64>| -> Result<Array1<f64>, String> {
            Ok(Array1::from_elem(v.len(), f64::NAN))
        };
        assert!(!jeffreys_term_skippable_via_matvec(hv, p).unwrap());
    }

    /// Single-emission pin (gam#931) for the Jeffreys eigenvalue function
    /// `g(λ; floor)`: the three canonical functions `joint_jeffreys_term` now
    /// reads from — the value `g = jeffreys_antiderivative`, its λ-slope
    /// `g' = floored_inverse`, and its floor-motion
    /// `∂g/∂floor = jeffreys_antiderivative_floor_sensitivity` — are a
    /// consistent `(g, ∂g/∂λ, ∂g/∂floor)` triple. Because the production loop
    /// now PROJECTS its value, gradient and floor-response off exactly these
    /// functions (no inline copy), an FD agreement here is a structural
    /// guarantee the value and its derivatives cannot drift. We sample one
    /// point from each of the four branches and central-difference both `λ`
    /// (floor fixed) and `floor` (λ fixed), avoiding the C¹ knots.
    #[test]
    pub(crate) fn jeffreys_antiderivative_is_consistent_value_slope_floor_triple() {
        let floor = 1e-3_f64;
        let cap = jeffreys_cap(floor);
        // One sample comfortably inside each branch (away from cap/floor/0 knots).
        // The top branch here is GATE-bound (cap = CLEAR ≫ floor), so its
        // ∂g/∂floor is exactly 0 — exercised below alongside a separate
        // floor-bound-cap point.
        for &lam in &[cap * 4.0, (floor + cap) * 0.5, floor * 0.5, -0.7_f64] {
            // ∂g/∂λ = floored_inverse.
            let hl = 1e-7 * lam.abs().max(1e-3);
            let fd_lam = (jeffreys_antiderivative(lam + hl, floor)
                - jeffreys_antiderivative(lam - hl, floor))
                / (2.0 * hl);
            let dl = floored_inverse(lam, floor);
            assert!(
                (fd_lam - dl).abs() <= 1e-4 * dl.abs().max(1.0),
                "∂g/∂λ desync at λ={lam}: fd={fd_lam} analytic={dl}"
            );
            // ∂g/∂floor = jeffreys_antiderivative_floor_sensitivity.
            let hf = 1e-7 * floor;
            let fd_floor = (jeffreys_antiderivative(lam, floor + hf)
                - jeffreys_antiderivative(lam, floor - hf))
                / (2.0 * hf);
            let df = jeffreys_antiderivative_floor_sensitivity(lam, floor);
            assert!(
                (fd_floor - df).abs() <= 1e-4 * df.abs().max(1.0),
                "∂g/∂floor desync at λ={lam}: fd={fd_floor} analytic={df}"
            );
        }
        // Floor-bound-cap regime (`Λ = floor`, the extreme-scale branch): pick a
        // floor above the gate-clear scale so `jeffreys_cap(floor) = floor` and a
        // λ in the now-active top branch carries a nonzero ∂g/∂floor.
        let big_floor = CONDITIONING_GATE_ABSOLUTE_CLEAR * 10.0;
        assert!((jeffreys_cap(big_floor) - big_floor).abs() < 1e-12);
        let lam_top = big_floor * 3.0;
        let hf = 1e-7 * big_floor;
        let fd_floor = (jeffreys_antiderivative(lam_top, big_floor + hf)
            - jeffreys_antiderivative(lam_top, big_floor - hf))
            / (2.0 * hf);
        let df = jeffreys_antiderivative_floor_sensitivity(lam_top, big_floor);
        assert!(
            df != 0.0 && (fd_floor - df).abs() <= 1e-4 * df.abs().max(1.0),
            "floor-bound-cap ∂g/∂floor desync: fd={fd_floor} analytic={df}"
        );
    }

    // ─── #2612 measured-span gates, restored (#2818) ────────────────────────
    //
    // `c0a21b554` deleted these four gates because `d484a091a` had deleted the
    // `pub fn under_identified_subspace` they called — a gam-solve LIBRARY entry
    // point whose only callers were tests, so no symbol for it appears in the
    // CLI or pyffi binary and the sweep's criterion held vacuously. This module's
    // doc header names `under_identified_subspace_in_metric` instead, and the
    // `pub(crate)` function of the same name in `gam-models/src/multinomial_reml.rs`
    // is an unrelated homonym.
    //
    // The rebuild calls the surviving `under_identified_subspace_in_metric` with
    // the IDENTITY metric, which is the same measurement: with `G = I` the
    // Cholesky is `I`, both triangular solves are identities, the whitened
    // matrix is the symmetrised curvature, and the selection is the same
    // `select_under_identified_columns`. The trailing `orthonormalize_columns`
    // re-orthonormalises columns that are already orthonormal eigenvectors, so
    // it can only change the basis WITHIN the span — and every assertion below
    // is basis-invariant (a column count, per-axis mass sums, and one
    // sign-free `.abs()`).

    /// The measured span is what the gate's own threshold says, on the nose:
    /// strictly below one observation-equivalent is in, at or above is out.
    #[test]
    fn the_measured_span_is_the_directions_under_one_observation_equivalent_2612() {
        // Diagonal, so the eigenvectors ARE the axes and the answer is readable.
        let curvature = array![
            [5.0e-5, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, CONDITIONING_GATE_ABSOLUTE, 0.0],
            [0.0, 0.0, 0.0, 2298.0],
        ];
        let span = under_identified_subspace_in_metric(curvature.view(), Array2::eye(4).view())
            .expect("diagonal curvature");
        assert_eq!(
            span.ncols(),
            2,
            "exactly the two axes under one observation-equivalent belong in the span; the axis \
             AT the threshold and the 2298 one do not"
        );
        // Which two, checked by the mass each column puts on each axis.
        let mut mass = [0.0_f64; 4];
        for column in 0..span.ncols() {
            for axis in 0..4 {
                mass[axis] += span[[axis, column]] * span[[axis, column]];
            }
        }
        assert!(
            mass[0] > 0.99 && mass[1] > 0.99,
            "the span must be the 5e-5 and 0.5 axes, got axis masses {mass:?}"
        );
        assert!(
            mass[2] < 1e-12 && mass[3] < 1e-12,
            "a direction the model bounds must not be in the span, got axis masses {mass:?}"
        );
    }

    /// The metric-aware measurement is GAUGE-INVARIANT: the same physical
    /// subspace comes back after a non-orthogonal change of coordinates, which
    /// is exactly what the raw-spectrum version cannot promise and what
    /// `multinomial_fit_is_invariant_to_reference_class_1587` measured it
    /// failing.
    #[test]
    fn the_metric_aware_span_survives_a_non_orthogonal_change_of_gauge_2612() {
        // Two under-identified directions (0.90, 0.95) and one the model bounds.
        let curvature = array![[0.90, 0.0, 0.0], [0.0, 0.95, 0.0], [0.0, 0.0, 5.0]];
        let metric = Array2::<f64>::eye(3);
        let span = under_identified_subspace_in_metric(curvature.view(), metric.view())
            .expect("identity metric");
        assert_eq!(span.ncols(), 2);

        // A non-orthogonal gauge change, under which BOTH the curvature and the
        // metric transform by congruence — which is the multinomial's situation
        // exactly: relabelling classes is a contrast change, and `H + S_λ` and
        // `M ⊗ I_P` both follow it.
        let r = array![[1.0, 0.0, 0.0], [-3.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let r_inv = array![[1.0, 0.0, 0.0], [3.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let curvature_gauged = r_inv.t().dot(&curvature.dot(&r_inv));
        let metric_gauged = r_inv.t().dot(&metric.dot(&r_inv));
        let span_gauged =
            under_identified_subspace_in_metric(curvature_gauged.view(), metric_gauged.view())
                .expect("gauged metric");
        assert_eq!(span_gauged.ncols(), 2, "the DIMENSION must survive the gauge");

        // And it is the same PHYSICAL subspace: `R` maps the original span onto
        // the gauged one. Compared as projectors, so the comparison does not
        // depend on which orthonormal basis either call happened to return.
        let mapped = orthonormalize_columns(&r.dot(&span)).expect("mapped span");
        let projector_a = mapped.dot(&mapped.t());
        let projector_b = span_gauged.dot(&span_gauged.t());
        let worst = projector_a
            .iter()
            .zip(projector_b.iter())
            .fold(0.0_f64, |acc, (x, y)| acc.max((x - y).abs()));
        assert!(
            worst < 1e-10,
            "the metric-aware span must map to itself under the gauge change; worst projector \
             entry differs by {worst:.3e}"
        );

        // The CONTROL that makes the assertion above mean something: taken in the
        // RAW spectrum — i.e. in the IDENTITY metric, which is what the deleted
        // `under_identified_subspace` computed — the same gauge change selects a
        // different subspace. Here it does not even keep the dimension, because
        // congruence preserves inertia but not the count below a positive
        // threshold. Without this the test could pass on a fixture where the
        // metric does nothing.
        let identity = Array2::<f64>::eye(3);
        let raw = under_identified_subspace_in_metric(curvature.view(), identity.view())
            .expect("raw");
        let raw_gauged =
            under_identified_subspace_in_metric(curvature_gauged.view(), identity.view())
                .expect("raw gauged");
        assert_eq!(
            raw.ncols(),
            2,
            "the raw measurement agrees with the metric-aware one BEFORE the gauge change"
        );
        assert_eq!(
            raw_gauged.ncols(),
            1,
            "and disagrees after it — that disagreement is the defect the metric removes"
        );
    }

    /// A model that bounds every direction gets no span, which is the caller's
    /// signal to leave the prior disarmed.
    #[test]
    fn a_bounded_curvature_has_an_empty_measured_span_2612() {
        let curvature = array![[3.0, 0.4], [0.4, 7.0]];
        let span = under_identified_subspace_in_metric(curvature.view(), Array2::eye(2).view())
            .expect("bounded curvature");
        assert_eq!(span.ncols(), 0);
        // Non-vacuity: an EMPTY span is what a broken measurement also returns,
        // so the same call must produce a non-empty one on a curvature that is
        // genuinely under-identified.
        let soft = array![[3.0e-3, 0.0], [0.0, 7.0]];
        let soft_span = under_identified_subspace_in_metric(soft.view(), Array2::eye(2).view())
            .expect("soft curvature");
        assert_eq!(
            soft_span.ncols(),
            1,
            "the measurement must be able to RETURN a direction, or an empty span means nothing"
        );
    }

    /// The measured span and `ker(S_λ)` are DIFFERENT sets, and this is the
    /// fixture that says so in both directions at once — which is the whole
    /// content of #2612's span repair.
    ///
    /// Axis 0 is unpenalized and well determined by the data (an intercept the
    /// rows pin): in `ker(S_λ)`, NOT under-identified. Axis 1 is penalized but
    /// its `λ` railed at the floor, so the model bounds it with `2e-4`
    /// pseudo-observations: NOT in `ker(S_λ)`, and under-identified.
    #[test]
    fn the_measured_span_and_the_penalty_kernel_disagree_in_both_directions_2612() {
        let penalty = array![[0.0, 0.0], [0.0, 2.0e-4]];
        let information = array![[40.0, 0.0], [0.0, 1.0e-6]];
        let penalized = &information + &penalty;

        let kernel = jeffreys_subspace_from_penalty(penalty.view()).expect("kernel");
        assert_eq!(kernel.span_dim(), 1, "ker(S_lambda) is the unpenalized axis");
        assert!(
            kernel.columns[[0, 0]].abs() > 0.99,
            "and that axis is axis 0, the one the DATA determines"
        );

        let measured = under_identified_subspace_in_metric(penalized.view(), Array2::eye(2).view())
            .expect("measured");
        assert_eq!(measured.ncols(), 1, "one direction is under-identified");
        assert!(
            measured[[1, 0]].abs() > 0.99,
            "and it is axis 1 — penalized, railed, and bounded by 2e-4: the direction the kernel \
             route cannot reach and the full-span route reaches only by also arming axis 0"
        );
    }
}
