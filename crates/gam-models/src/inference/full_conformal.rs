//! Full-conformal prediction for penalized GAMs — including the
//! smoothing-parameter response (#942).
//!
//! # What this is
//!
//! Split conformal (src/inference/conformal.rs) buys finite-sample coverage
//! by sacrificing data to a calibration fold. FULL conformal uses every
//! observation for both fitting and calibration: for a candidate response
//! value `z` at the test covariates `x_*`, fit the model to the AUGMENTED
//! data `{(x_i, y_i)}_{i=1..n} ∪ {(x_*, z)}`, score every point with the
//! refit, and keep `z` in the prediction set iff the test point's
//! nonconformity score is not extreme among all n+1:
//!
//! ```text
//!   e_i(z) = |y_i − μ̂^z(x_i)| ,  e_*(z) = |z − μ̂^z(x_*)|
//!   C_α = { z : #{i : e_i(z) > e_*(z)} + U (1 + #{i : e_i(z) = e_*(z)}) > α (n+1) }
//! ```
//!
//! Validity needs ONLY exchangeability of the n+1 points and SYMMETRY of
//! the fitting map (it must treat the augmented row like any other row).
//! No model correctness, no asymptotics, no held-out fold. One independent
//! `U ~ Uniform[0,1)` is shared across the entire inversion. For a symmetric
//! fitting map on exchangeable supplied rows, ideal smoothed ranks give exact
//! marginal coverage. This is not conditional-on-features coverage. Numerical
//! enclosures in Layers 2 and 3 can over-cover, and learned training-only
//! bases/penalties do not automatically satisfy augmented-row symmetry.
//!
//! The field treats this as computationally infeasible because it seems to
//! require refitting at a continuum of `z` — solved exactly only for ridge
//! (Nouretdinov et al. 2001) and approximately for lasso paths. Nobody runs
//! it for smoothing-selected GAMs, and every "efficient full conformal"
//! proposal FREEZES the smoothing parameters at their original-data values,
//! which silently breaks the symmetry requirement (the frozen ρ̂ was chosen
//! looking at y but not at z — the augmented row is treated differently)
//! with unquantified effect on coverage. This module closes both gaps:
//!
//! - **Layer 1 (implemented below):** Gaussian identity at fixed ρ.
//!   The augmented fit is affine in `z`; one factorization gives the stored
//!   affine coefficients. The event sweep certifies membership for finite
//!   representable f64 candidates using exact dyadic comparisons of those
//!   coefficients. Returned coordinates encode that discrete candidate set;
//!   they are not exact real-valued roots or an exact-real fitting guarantee.
//! - **Layer 2 — GLM families (implemented in
//!   [`super::full_conformal_glm`], certified):** Binomial, Poisson,
//!   negative binomial and Gamma at the frozen penalty. Discrete supports
//!   are searched with certified tails for count families, and the Gamma
//!   continuum is walked with certified Newton refits. Discrete ties use
//!   independent smoothed-rank randomization. Unresolved comparisons are
//!   retained as a conservative numerical enclosure: its coverage need not
//!   equal `1 − α`. Marginal coverage assumes exchangeable supplied rows and
//!   a fixed symmetric basis/penalty construction, not arbitrary learned bases.
//! - **Layer 3 (implemented in [`honest`], conservative numerical enclosure):** the Gaussian-identity map that RE-SELECTS the smoothing
//!   strength by REML on every augmented data set — the first
//!   full-conformal procedure whose fitting map treats the test row like a
//!   training row all the way up to ρ̂. A proven bound on where the global
//!   REML minimizer can lie, plus cold local refits at the set's endpoints.
//!   Every row carries a [`ConformalCertificate`]: `exact_frozen`,
//!   `conservative_frozen`,
//!   `honest_refit`, or `refused:<reason>` with the frozen set.
//!
//! # Layer 1 math (what the code below implements)
//!
//! Unit prior weights (REQUIRED for exchangeability — a non-unit weight on
//! a training row makes the rows non-exchangeable with the test row; the
//! constructor rejects that input rather than emit an invalid guarantee).
//! Augmented penalized least squares with fixed Sλ:
//!
//! ```text
//!   M       = XᵀX + x_* x_*ᵀ + Sλ                  (one factorization)
//!   β̂(z)    = M⁻¹ (Xᵀy + x_* z) = a + b z ,   a = M⁻¹Xᵀy , b = M⁻¹x_*
//! ```
//!
//! Every residual is AFFINE in z:
//!
//! ```text
//!   r_i(z)  = y_i − x_iᵀa − (x_iᵀb) z              i = 1..n
//!   r_*(z)  = −x_*ᵀa + (1 − x_*ᵀb) z
//! ```
//!
//! with `1 − x_*ᵀb = 1/(1 + h_*) > 0` for `h_* = x_*ᵀ(XᵀX+Sλ)⁻¹x_*` by
//! Sherman–Morrison when the training normal is SPD — the test residual's
//! slope is positive, so e_*(z)
//! is genuinely V-shaped and the rank function is well-defined everywhere.
//!
//! The comparison `e_i(z) ≥ e_*(z)` ⟺ `(r_i−r_*)(r_i+r_*) ≥ 0` flips only
//! at roots of two LINEAR equations per i. Collect ≤ 2n roots, sort, and
//! the rank of e_* is constant on each open interval between consecutive
//! roots: a root-event sweep tracks strict and tied comparisons on each open
//! gap and at each root. Endpoint-inclusion flags preserve excluded roots and
//! isolated member points; taking the closure would change the randomized set
//! for atomic response laws. The sweep costs O(n log n), without refits.
//!
//! Unboundedness is honest, not an error: if `|slope(r_*)| ≤ |slope(r_i)|`
//! for enough i, far-out candidates are never extreme and the set is a
//! half-line or ℝ (low-information / high-leverage regimes). We return the
//! interval list as-is, with ±∞ as open bounds — same honesty convention as
//! the split module's `+∞` multiplier.
//!
//! # Layer 2: GLM families (see [`super::full_conformal_glm`])
//!
//! `β̂(z)` solves the augmented penalized score equation of the family at
//! the frozen Sλ. Discrete families (Binomial, Poisson, negative binomial)
//! have finite support or use a certified tail when one is available. The
//! numerical engine encloses unresolved candidates conservatively, including
//! the full support if a tail cannot be certified. Gamma is continuous and
//! is walked with certified refits and conservative bounds.
//!
//! # Layer 3: the honest map (see [`honest`])
//!
//! Freezing ρ̂ at the training-data optimum breaks symmetry: ρ̂ saw `y` but
//! not `z`. The honest map fits the augmented rows at the global minimizer
//! `ρ̂(z)` of the profiled Gaussian REML criterion. With one penalty and one
//! Cholesky of the augmented normal matrix, the criterion, its
//! ρ-derivative and every residual are closed-form in `(ρ, z)`: quadratics
//! in `z` whose coefficients are monotone or unimodal in ρ. A branch and
//! bound over the extended `z` line keeps, per cell, a tube of ρ-boxes
//! that provably holds `ρ̂(z)` and decides membership over the whole tube;
//! the cells it splits are exactly the ones the data leave undecided. Cold
//! REML refits through the shared outer engine run at the set's finite
//! endpoints and are checked against the bound.
//!
//! Several penalties are refused (their ratios were selected without the
//! test row), as is a payload that does not record its penalty count: the
//! row gets the frozen-ρ set and a typed refusal, never a silent one.
//!
//! # Wiring
//!
//! No flags. The predict path requests full conformal exactly like split
//! conformal (`conformal_level`), and the dispatcher picks: Gaussian-identity
//! fits get Layer 3 with its certificate per row; Binomial, Poisson, negative
//! binomial and Gamma log/logit fits get the enumeration / certified-walk arm
//! of [`super::full_conformal_glm`] at the frozen penalty. Prior weights and
//! unsupported regimes are refused with a typed error naming split conformal,
//! never silently — an invalid guarantee is worse than a wider valid one.

use faer::Side;
use ndarray::{Array1, Array2};

use gam_linalg::faer_ndarray::{FaerCholesky, fast_av};

pub mod honest;
pub use honest::{
    ConformalCertificate, ConformalRefusal, HonestConformalCost, HonestFullConformal,
};

#[cfg(test)]
mod test_support;

/// One maximal interval encoding candidate values retained in the prediction set.
/// For Layer 1, membership is certified only for finite representable f64
/// candidates and the stored affine coefficients, not exact real-valued roots.
/// Endpoints may be infinite (honest unboundedness in low-information /
/// high-leverage regimes).
#[derive(Clone, Debug, PartialEq)]
pub struct ConformalInterval {
    pub lo: f64,
    pub hi: f64,
    pub lo_closed: bool,
    pub hi_closed: bool,
}

impl ConformalInterval {
    /// Closed finite endpoints; infinities are bounds, never members.
    pub fn closed(lo: f64, hi: f64) -> Self {
        Self {
            lo,
            hi,
            lo_closed: lo.is_finite(),
            hi_closed: hi.is_finite(),
        }
    }

    pub fn contains(&self, value: f64) -> bool {
        value.is_finite()
            && (value > self.lo || (self.lo_closed && value == self.lo))
            && (value < self.hi || (self.hi_closed && value == self.hi))
    }
}

/// The rank threshold `τ = α(n + 1)` a conformal p-value is compared with
/// (membership compares strict-plus-randomized-tie rank mass with τ).
///
/// `α` arrives as `1 − level` from a decimal level, and neither the level nor
/// the subtraction is exact in binary: at the nominal `level = 0.9` the product
/// is `5.999…` rather than `6`, which would let one more rank in and over-cover
/// by exactly `1/(n + 1)`. The two roundings put `α` within `ε` of the decimal
/// it stands for, and the product adds `ε·τ/2`; a `τ` that close to an integer
/// is that integer.
pub fn conformal_rank_threshold(alpha: f64, n_augmented: usize) -> f64 {
    let n1 = n_augmented as f64;
    let tau = alpha * n1;
    let nearest = tau.round();
    if (tau - nearest).abs() <= f64::EPSILON * (n1 + tau) {
        nearest
    } else {
        tau
    }
}

/// A full-conformal prediction set with explicit finite-endpoint membership.
/// Layer-1 coordinates encode the representable-f64 candidate set; other
/// certificates can denote conservative numerical enclosures.
#[derive(Clone, Debug)]
pub struct FullConformalSet {
    /// Maximal intervals, sorted, disjoint.
    pub intervals: Vec<ConformalInterval>,
    /// Miscoverage level the set was built for.
    pub alpha: f64,
    /// `n + 1` (augmented count) — the denominator of the conformal rank.
    pub n_augmented: usize,
}

/// Shapes and unit prior weights, shared by every Gaussian full-conformal
/// constructor.
fn validate_inputs(
    x: &Array2<f64>,
    y: &Array1<f64>,
    prior_weights: &Array1<f64>,
    s_lambda: &Array2<f64>,
    x_star: &Array1<f64>,
) -> Result<(), String> {
    let n = x.nrows();
    let p = x.ncols();
    if y.len() != n || prior_weights.len() != n {
        return Err("full conformal: row-count mismatch".to_string());
    }
    if s_lambda.nrows() != p || s_lambda.ncols() != p || x_star.len() != p {
        return Err("full conformal: column-count mismatch".to_string());
    }
    if prior_weights.iter().any(|&w| w != 1.0) {
        return Err(
            "full conformal requires unit prior weights: a reweighted training row is \
             not exchangeable with the test row, so the finite-sample coverage proof \
             does not apply; use the split/ALO conformal calibrator instead"
                .to_string(),
        );
    }
    Ok(())
}

pub(crate) fn validate_tie_uniform(value: f64) -> Result<(), String> {
    if value.is_finite() && (0.0..1.0).contains(&value) {
        Ok(())
    } else {
        Err(format!(
            "full conformal: tie uniform must be in [0, 1), got {value}"
        ))
    }
}

/// The smoothed conformal p-value's uniform `U` for the test row at position
/// `row_index` of a prediction request: output `row_index` of SplitMix64 seeded
/// at zero (Steele, Lea & Flood 2014; output 0 is `0xE220A8397B1DCDAF`), mapped
/// to `[0, 1)` by its top 53 bits.
///
/// Every production inversion takes its `U` here, so the same model, data and
/// request give bit-identical sets on every run. `U` is a function of the
/// row's position alone, never of a covariate, response or fitted value, so it
/// is independent of the data. What that buys, stated exactly: with `R` the
/// number of the `n + 1` augmented scores strictly above the test score and no
/// ties, a row with fixed `U = u` is covered when `R + u > α(n + 1)`, which has
/// probability `1 − (⌊α(n + 1) − u⌋ + 1)/(n + 1)`. That is within `1/(n + 1)`
/// of `1 − α`, between the plain p-value's two roundings, for every `u`. Averaged
/// over `u ~ Uniform[0, 1)` it is exactly `1 − α`, and consecutive positions
/// give SplitMix64's equidistributed outputs, so coverage averaged over the
/// rows of a request is `1 − α` up to that equidistribution. A caller that needs
/// a fresh independent `U` per inversion passes one to the `_with_uniform`
/// entry points.
pub fn conformal_tie_uniform(row_index: u64) -> f64 {
    let mut z = row_index
        .wrapping_add(1)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// The smallest strict-dominating count k with k+U > α(n+1), or n+1.
/// Counting uncertain ties as possible strict dominators gives a conservative
/// upper bound for the honest numerical enclosure.
fn required_dominating_count(n: usize, alpha: f64, tie_uniform: f64) -> usize {
    let threshold = conformal_rank_threshold(alpha, n + 1);
    (0..=n)
        .find(|&count| tie_uniform + count as f64 > threshold)
        .unwrap_or(n + 1)
}

/// Gaussian-identity full-conformal engine at fixed Sλ (Layer 1).
///
/// One factorization of the SPD training normal `A = XᵀX + Sλ`; every
/// candidate-z quantity is affine thereafter. Exact inversion refers to
/// representable f64 candidates and the stored dyadic affine coefficients.
/// Rounded interval coordinates do not claim exact real-valued boundaries.
pub struct ExactGaussianFullConformal {
    /// Affine residual coefficients: `r_i(z) = u[i] + w[i]·z` for the n
    /// training rows, and the test residual in the LAST slot.
    u: Array1<f64>,
    w: Array1<f64>,
    n: usize,
    tie_uniform: f64,
}

impl ExactGaussianFullConformal {
    /// Build from raw fit ingredients. `x` is the n×p design at the
    /// TRAINING rows, `s_lambda` the p×p penalty at the fitted ρ̂ (frozen
    /// here by construction — Layer 3 owns the honest ρ-response),
    /// `x_star` the p-row at the test covariates.
    ///
    /// Rejects non-unit prior weights: exchangeability of the augmented
    /// row with the training rows is the entire coverage proof, and a
    /// reweighted row is not exchangeable with the test row. (Weighted
    /// conformal — Tibshirani et al. 2019 — is a different estimand with
    /// likelihood-ratio weights; it can be added as its own constructor,
    /// not silently conflated with this one.)
    ///
    /// `tie_uniform` is the smoothed p-value's `U` for this row; a prediction
    /// takes it from [`conformal_tie_uniform`] of the row's request position.
    pub fn new_with_uniform(
        x: &Array2<f64>,
        y: &Array1<f64>,
        prior_weights: &Array1<f64>,
        s_lambda: &Array2<f64>,
        x_star: &Array1<f64>,
        tie_uniform: f64,
    ) -> Result<Self, String> {
        validate_tie_uniform(tie_uniform)?;
        validate_inputs(x, y, prior_weights, s_lambda, x_star)?;
        let n = x.nrows();

        // Positive exact test-residual slope requires the training normal A
        // to be SPD (augmented SPD alone is insufficient). Sherman–Morrison
        // avoids subtracting nearly equal leverage values in 1-x'M_aug^-1 x.
        let normal = x.t().dot(x) + s_lambda;
        let chol = normal
            .cholesky(Side::Lower)
            .map_err(|e| format!("full conformal: training normal matrix not SPD: {e:?}"))?;
        let beta = chol.solvevec(&x.t().dot(y));
        let direction = chol.solvevec(x_star);
        let leverage = x_star.dot(&direction);
        let denominator = 1.0 + leverage;
        if !(leverage.is_finite() && leverage >= 0.0 && denominator.is_finite()) {
            return Err("full conformal: test leverage or 1+leverage is not representable".into());
        }
        let mut u = Array1::<f64>::zeros(n + 1);
        let mut w = Array1::<f64>::zeros(n + 1);
        u[n] = -x_star.dot(&beta) / denominator;
        w[n] = denominator.recip();
        let fitted = fast_av(x, &beta);
        let influence = fast_av(x, &direction);
        for i in 0..n {
            u[i] = y[i] - fitted[i] - influence[i] * u[n];
            w[i] = -influence[i] / denominator;
        }
        if w[n] <= 0.0 || u.iter().chain(w.iter()).any(|v| !v.is_finite()) {
            return Err(
                "full conformal: reciprocal 1/(1+training leverage) must be positive; \
                 residual coefficients and reciprocal must be representable"
                    .to_string(),
            );
        }
        Ok(Self {
            u,
            w,
            n,
            tie_uniform,
        })
    }

    /// The frozen plug-in mean `x_*ᵀ(XᵀX + Sλ)⁻¹Xᵀy`: the candidate at which
    /// the test residual vanishes.
    pub fn plug_in_mean(&self) -> f64 {
        -self.u[self.n] / self.w[self.n]
    }

    /// Error-free product of two finite dyadic values. A product requiring
    /// bits below the subnormal quantum cannot be represented by an expansion
    /// of f64 values, so the endpoint certificate refuses it explicitly.
    fn endpoint_product(a: f64, b: f64) -> Result<(f64, f64), String> {
        if a == 0.0 || b == 0.0 {
            return Ok((0.0, 0.0));
        }
        let lowest_exponent = |value: f64| {
            let bits = value.to_bits() & 0x7fff_ffff_ffff_ffff;
            let encoded = (bits >> 52) as i32;
            let significand =
                (bits & 0x000f_ffff_ffff_ffff) | if encoded == 0 { 0 } else { 1u64 << 52 };
            let exponent = if encoded == 0 {
                -1074
            } else {
                encoded - 1023 - 52
            };
            exponent + significand.trailing_zeros() as i32
        };
        if lowest_exponent(a) + lowest_exponent(b) < -1074 {
            return Err("full conformal: endpoint product underflow cannot be certified".into());
        }
        let high = a * b;
        if !high.is_finite() {
            return Err("full conformal: endpoint product overflow cannot be certified".into());
        }
        Ok((a.mul_add(b, -high), high))
    }

    /// Exact sign of r_i(z)−r_*(z), or r_i(z)+r_*(z), for the stored dyadic
    /// coefficients. Six-term error-free expansion avoids calling a rounded
    /// rational coordinate an exact score tie.
    fn endpoint_factor_leading(&self, i: usize, z: f64, subtract: bool) -> Result<f64, String> {
        let (il, ih) = Self::endpoint_product(self.w[i], z)?;
        let (sl, sh) = Self::endpoint_product(self.w[self.n], z)?;
        let direction = if subtract { -1.0 } else { 1.0 };
        let mut expansion = [0.0; 6];
        let mut length = 0;
        for scalar in [
            il,
            ih,
            direction * sl,
            direction * sh,
            self.u[i],
            direction * self.u[self.n],
        ] {
            let mut q = scalar;
            let mut next = 0;
            for j in 0..length {
                let term = expansion[j];
                let sum = q + term;
                if !sum.is_finite() {
                    return Err(
                        "full conformal: endpoint expansion overflow cannot be certified".into(),
                    );
                }
                let virtual_term = sum - q;
                let error = (q - (sum - virtual_term)) + (term - virtual_term);
                if error != 0.0 {
                    expansion[next] = error;
                    next += 1;
                }
                q = sum;
            }
            if q != 0.0 || next == 0 {
                expansion[next] = q;
                next += 1;
            }
            length = next;
        }
        Ok(expansion[length - 1])
    }

    fn endpoint_factor_sign(&self, i: usize, z: f64, subtract: bool) -> Result<i8, String> {
        let leading = self.endpoint_factor_leading(i, z, subtract)?;
        Ok(if leading > 0.0 {
            1
        } else if leading < 0.0 {
            -1
        } else {
            0
        })
    }

    /// The rounded root `-b/a`, refined by the exact expansion residual.
    fn corrected_score_root(
        &self,
        i: usize,
        subtract: bool,
        a: f64,
        b: f64,
    ) -> Result<f64, String> {
        let mut root = -b / a;
        if !root.is_finite() || (root == 0.0 && b != 0.0) {
            return Err("full conformal: score breakpoint is not representable".into());
        }
        // Rounded coefficient subtraction can displace -b/a by several ulps.
        // Correct it with the exact expansion residual before certifying the
        // adjacent representable candidates. Every accepted root is still
        // checked by the caller; this refinement grants no tolerance band.
        for _ in 0..4 {
            let residual = self.endpoint_factor_leading(i, root, subtract)?;
            if residual == 0.0 {
                return Ok(root);
            }
            let corrected = root - residual / a;
            if !corrected.is_finite() {
                return Err("full conformal: root correction overflow".into());
            }
            if corrected == root {
                break;
            }
            root = corrected;
        }
        Ok(root)
    }

    /// Isolate the true linear root between adjacent representable candidates.
    /// A rounded endpoint itself is ranked separately; it is not presumed tied.
    ///
    /// The factor is affine in `z` with exact slope `w_i ∓ w_*`, whose sign is
    /// the sign of the rounded `a`, so its exact sign is monotone over the
    /// f64 lattice. When the corrected root's two neighbours do not bracket
    /// the sign change (#3338), the change is located by walking outward on
    /// the lattice with doubling strides and bisecting the last stride: at
    /// most one pass per bit of the lattice key, every step an exact sign.
    fn isolated_score_root(&self, i: usize, subtract: bool, a: f64, b: f64) -> Result<f64, String> {
        let root = self.corrected_score_root(i, subtract, a, b)?;
        let at_root = self.endpoint_factor_sign(i, root, subtract)?;
        if at_root == 0 {
            return Ok(root);
        }
        let lower = root.next_down();
        let upper = root.next_up();
        if !lower.is_finite() || !upper.is_finite() {
            return Err("full conformal: score breakpoint neighbors are not representable".into());
        }
        let left = self.endpoint_factor_sign(i, lower, subtract)?;
        let right = self.endpoint_factor_sign(i, upper, subtract)?;
        if left == 0 {
            return Ok(lower);
        }
        if right == 0 {
            return Ok(upper);
        }
        let slope: i8 = if a > 0.0 { 1 } else { -1 };
        if left == -slope && right == slope {
            return Ok(root);
        }
        if left != right || left != at_root {
            return Err("full conformal: score breakpoint isolation cannot be certified".into());
        }
        // Past the crossing already (sign = slope): the change lies below.
        // Keys are widened so a stride between opposite signs cannot overflow.
        let stride_sign: i128 = if at_root == slope { -1 } else { 1 };
        let bound = i128::from(lattice_key(f64::MAX));
        let mut near = i128::from(lattice_key(root));
        let mut far;
        let mut stride: i128 = 1;
        loop {
            let limit = bound - stride_sign * near;
            if limit == 0 {
                return Err("full conformal: score breakpoint is not representable".into());
            }
            let candidate = near + stride_sign * stride.min(limit);
            let sign = self.endpoint_factor_sign(i, lattice_value(candidate), subtract)?;
            if sign == 0 {
                return Ok(lattice_value(candidate));
            }
            if sign != at_root {
                far = candidate;
                break;
            }
            near = candidate;
            stride *= 2;
        }
        while (far - near).abs() > 1 {
            let middle = near + (far - near) / 2;
            let sign = self.endpoint_factor_sign(i, lattice_value(middle), subtract)?;
            if sign == 0 {
                return Ok(lattice_value(middle));
            }
            if sign == at_root {
                near = middle;
            } else {
                far = middle;
            }
        }
        // Adjacent candidates on either side of the change: every candidate
        // above the lower one carries the flipped sign, every one below it
        // the unflipped sign, and the lower one is ranked at its own sign.
        Ok(lattice_value(near.min(far)))
    }

    /// Invert the affine score comparisons for representable f64 candidates.
    /// Endpoint membership uses exact dyadic signs, including at rounded roots.
    /// Uncertifiable arithmetic is refused. One U is shared by all candidates.
    pub fn prediction_set(&self, alpha: f64) -> Result<FullConformalSet, String> {
        if !(alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
            return Err(format!(
                "full conformal: alpha must be in (0, 1), got {alpha}"
            ));
        }
        let n = self.n;
        let mut relations = Vec::<i8>::with_capacity(n);
        let mut events = Vec::<(f64, usize)>::with_capacity(2 * n);
        let sign = |v: f64| {
            if v > 0.0 {
                1i8
            } else if v < 0.0 {
                -1
            } else {
                0
            }
        };
        for i in 0..n {
            // e_i²-e_*² is the product of these two linear factors.
            let factors = [
                (self.w[i] - self.w[n], self.u[i] - self.u[n]),
                (self.w[i] + self.w[n], self.u[i] + self.u[n]),
            ];
            if factors
                .iter()
                .any(|&(a, b)| !a.is_finite() || !b.is_finite())
            {
                return Err("full conformal: affine score comparison overflow".into());
            }
            if factors.iter().any(|&(a, b)| a == 0.0 && b == 0.0) {
                relations.push(0); // identical absolute scores, for every z
                continue;
            }
            let mut relation = 1;
            for (factor, (a, b)) in factors.into_iter().enumerate() {
                relation *= if a != 0.0 { -sign(a) } else { sign(b) };
                if a != 0.0 {
                    let z = self.isolated_score_root(i, factor == 0, a, b)?;
                    events.push((z, i));
                }
            }
            relations.push(relation);
        }
        events.sort_by(|a, b| a.0.total_cmp(&b.0));
        let threshold = conformal_rank_threshold(alpha, n + 1);
        let member = |greater: usize, tied: usize| {
            greater as f64 + self.tie_uniform * (1 + tied) as f64 > threshold
        };
        let mut greater = relations.iter().filter(|&&r| r > 0).count();
        let tied = relations.iter().filter(|&&r| r == 0).count();
        let mut last_root = vec![usize::MAX; n];
        let mut intervals = Vec::<ConformalInterval>::new();
        let append = |intervals: &mut Vec<ConformalInterval>, piece: ConformalInterval| {
            if let Some(last) = intervals.last_mut()
                && last.hi == piece.lo
                && (last.hi_closed || piece.lo_closed)
            {
                last.hi = piece.hi;
                last.hi_closed = piece.hi_closed;
            } else {
                intervals.push(piece);
            }
        };
        let mut left = f64::NEG_INFINITY;
        let mut cursor = 0;
        while cursor < events.len() {
            let z = events[cursor].0;
            if left < z && member(greater, tied) {
                append(
                    &mut intervals,
                    ConformalInterval {
                        lo: left,
                        hi: z,
                        lo_closed: false,
                        hi_closed: false,
                    },
                );
            }
            let mut end = cursor + 1;
            while end < events.len() && events[end].0 == z {
                end += 1;
            }
            let (mut root_greater, mut root_tied) = (greater, tied);
            for &(_, i) in &events[cursor..end] {
                if last_root[i] != cursor {
                    root_greater -= usize::from(relations[i] > 0);
                    let relation = self.endpoint_factor_sign(i, z, true)?
                        * self.endpoint_factor_sign(i, z, false)?;
                    root_greater += usize::from(relation > 0);
                    root_tied += usize::from(relation == 0);
                    last_root[i] = cursor;
                }
            }
            if member(root_greater, root_tied) {
                append(&mut intervals, ConformalInterval::closed(z, z));
            }
            for &(_, i) in &events[cursor..end] {
                if relations[i] > 0 {
                    greater -= 1;
                } else {
                    greater += 1;
                }
                relations[i] = -relations[i];
            }
            left = z;
            cursor = end;
        }
        if member(greater, tied) {
            append(
                &mut intervals,
                ConformalInterval {
                    lo: left,
                    hi: f64::INFINITY,
                    lo_closed: false,
                    hi_closed: false,
                },
            );
        }
        Ok(FullConformalSet {
            intervals,
            alpha,
            n_augmented: n + 1,
        })
    }
}

/// Order-preserving integer key of a finite f64: consecutive keys are
/// adjacent representable values, and `-0.0` shares `0.0`'s key.
fn lattice_key(value: f64) -> i64 {
    let magnitude = (value.to_bits() & 0x7fff_ffff_ffff_ffff) as i64;
    if value.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    }
}

/// Inverse of [`lattice_key`].
fn lattice_value(key: i128) -> f64 {
    let magnitude = f64::from_bits(key.unsigned_abs() as u64);
    if key < 0 { -magnitude } else { magnitude }
}

/// Wilkinson growth for the Gaussian REML response's arithmetic: the factor
/// [`honest`] charges against every magnitude sum.
///
/// The `p`-terms count the Cholesky of `A(λ)`, its solves and its traces. The
/// `n`-terms count the residual sums the penalized RSS is formed from (#2280):
/// two passes of `X·β` over the rows, with their subtractions, squares and sums.
fn response_solve_growth(n: usize, p: usize) -> f64 {
    gam_linalg::roundoff::accumulation_growth(2 * p * p * p + 8 * p * p + 8 * p + 4 * n * p + 8 * n)
}

/// Persisted frozen penalty for the Gaussian-identity full-conformal set
/// (#942 Layers 1 and 3).
///
/// The exact full-conformal set has no test-point-independent
/// factorization: every test covariate `x_*` enters the augmented normal matrix
/// `M = XᵀX + x_*x_*ᵀ + Sλ`, and every conformity score is a residual of one
/// labeled row, so the set needs the labeled rows `(X, y)` themselves. A saved
/// model therefore persists only the p × p frozen penalty `Sλ`; the labeled
/// rows are supplied again at prediction time and joined to it in
/// [`ExactFullConformalPenalty::with_labeled_rows`]. The saved model stays
/// O(p²) whatever the training size.
///
/// `Sλ` is recovered once at fit time from the converged penalized Hessian
/// `M₀ = XᵀX + Sλ` (the Gaussian-identity, unit-weight, dispersion-unscaled
/// normal matrix stored in `FitGeometry`) as `Sλ = M₀ − XᵀX`, so no penalty
/// re-derivation is needed.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ExactFullConformalPenalty {
    /// Frozen penalty `Sλ = M₀ − XᵀX` at the fitted smoothing parameters (p × p).
    s_lambda: Array2<f64>,
    /// Number of smoothing parameters the fit selected, which decides whether
    /// the REML re-selecting map is computable
    /// ([`honest::honest_full_conformal_with_uniform`]).
    penalty_count: usize,
    /// One `p × p` block `S_k` per smoothing parameter in the fit's own basis
    /// (gam#4103), for the families whose set re-selects several strengths. Its
    /// criterion carries `log|Σ_k e^{ρ_k}S_k|₊`, which the sum `s_lambda` has
    /// lost (#2644). Empty for a Gaussian fit.
    components: Vec<Array2<f64>>,
}

impl ExactFullConformalPenalty {
    /// Recover the frozen penalty `Sλ = M₀ − XᵀX` from the unit-weight training
    /// Gram matrix `XᵀX` and the converged penalized normal matrix `M₀`, with the
    /// fit's smoothing-parameter count.
    pub fn from_gram_and_normal_matrix(
        gram: &Array2<f64>,
        m: &Array2<f64>,
        penalty_count: usize,
    ) -> Result<Self, String> {
        let p = gram.nrows();
        if gram.ncols() != p || m.nrows() != p || m.ncols() != p {
            return Err("exact full conformal penalty: normal-matrix shape mismatch".to_string());
        }
        Ok(Self {
            s_lambda: m - gram,
            penalty_count,
            components: Vec::new(),
        })
    }

    /// A frozen penalty recovered from the observed-information Gram with
    /// [`super::full_conformal_glm::penalty_from_normal_and_gram`], and its
    /// component blocks.
    ///
    /// The blocks are not checked against `s_lambda`: that is recovered by
    /// cancellation, so its error is on the scale of the normal matrix, and the
    /// re-selecting map reads the blocks alone.
    pub fn from_components(
        s_lambda: Array2<f64>,
        components: Vec<Array2<f64>>,
    ) -> Result<Self, String> {
        let p = s_lambda.nrows();
        if s_lambda.ncols() != p {
            return Err("exact full conformal penalty: Sλ is not square".to_string());
        }
        for (index, block) in components.iter().enumerate() {
            if block.dim() != (p, p) {
                return Err(format!(
                    "exact full conformal penalty: component {index} is {}x{} on a {p}-column \
                     penalty",
                    block.nrows(),
                    block.ncols()
                ));
            }
            if block.iter().any(|value| !value.is_finite()) {
                return Err(format!(
                    "exact full conformal penalty: component {index} is not finite"
                ));
            }
        }
        Ok(Self {
            s_lambda,
            penalty_count: components.len(),
            components,
        })
    }

    /// The frozen penalty `Sλ` (p × p).
    pub fn s_lambda(&self) -> &Array2<f64> {
        &self.s_lambda
    }

    /// Coefficient dimension `p`.
    pub fn p(&self) -> usize {
        self.s_lambda.nrows()
    }

    /// Number of smoothing parameters the fit selected.
    pub fn penalty_count(&self) -> usize {
        self.penalty_count
    }

    /// The penalty's component blocks, empty for a Gaussian fit.
    pub fn components(&self) -> &[Array2<f64>] {
        &self.components
    }

    /// Join the frozen penalty to labeled rows `(X, y)` for the per-test-row
    /// rank set or its certified numerical enclosure. Every row carries unit
    /// weight: only models trained without
    /// prior weights persist this penalty.
    ///
    /// The rows need not be the training rows. Marginal coverage requires
    /// exchangeable supplied rows and a fitting map symmetric in all augmented
    /// rows, including the basis and penalty construction. A basis or penalty
    /// learned on independent data can be held fixed; a training-only learned
    /// construction does not automatically satisfy that assumption.
    pub fn with_labeled_rows(
        &self,
        x: Array2<f64>,
        y: Array1<f64>,
    ) -> Result<ExactFullConformalSubstrate, String> {
        if x.nrows() != y.len() {
            return Err("exact full conformal substrate: row-count mismatch".to_string());
        }
        if x.ncols() != self.p() {
            return Err(format!(
                "exact full conformal substrate: labeled design has {} columns but the frozen \
                 penalty has p={}",
                x.ncols(),
                self.p()
            ));
        }
        Ok(ExactFullConformalSubstrate {
            x,
            y,
            s_lambda: self.s_lambda.clone(),
            penalty_count: self.penalty_count,
        })
    }
}

/// Runtime substrate for the Gaussian-identity full-conformal set: the labeled
/// design `X`, response `y`, the frozen penalty `Sλ` and the fit's
/// smoothing-parameter count. Each test row gets
/// [`honest::honest_full_conformal_with_uniform`]: the
/// set of the map that re-selects the smoothing strength by REML on the
/// augmented rows, or the frozen-ρ set with a typed refusal. It is never
/// persisted (see [`ExactFullConformalPenalty`]).
///
/// Unit prior weights are required, as everywhere in this module: a reweighted
/// training row is not exchangeable with the test row.
#[derive(Clone, Debug)]
pub struct ExactFullConformalSubstrate {
    /// Labeled design `X` (n × p).
    x: Array2<f64>,
    /// Labeled response `y` (n).
    y: Array1<f64>,
    /// Frozen penalty `Sλ` at the fitted smoothing parameters (p × p).
    s_lambda: Array2<f64>,
    /// Smoothing parameters the fit selected.
    penalty_count: usize,
}

/// One test row's full-conformal verdict: the outer `[lower, upper]` envelope
/// of the set, the set itself, what it guarantees and what it cost.
#[derive(Clone, Debug)]
pub struct ExactFullConformalInterval {
    /// Outer envelope `[min lo, max hi]` of the (possibly multi-interval) set,
    /// inheriting its coverage (it is a superset). Endpoints may be infinite
    /// (honest unboundedness in low-information / high-leverage regimes).
    pub lo: f64,
    pub hi: f64,
    /// The set itself (a union of intervals).
    pub set: FullConformalSet,
    /// `exact_frozen`, `honest_refit`, or `refused:<reason>` (the frozen-ρ set,
    /// with no finite-sample guarantee).
    pub certificate: ConformalCertificate,
    /// Factorizations, eigendecompositions, cold refits and cells the row cost.
    pub cost: HonestConformalCost,
}

impl ExactFullConformalSubstrate {
    /// Coefficient dimension `p`.
    pub fn p(&self) -> usize {
        self.x.ncols()
    }

    /// Training-row count `n`.
    pub fn n(&self) -> usize {
        self.x.nrows()
    }

    /// The full-conformal verdict at one test row `x_*` and miscoverage `alpha`,
    /// where `row_index` is the row's position in the prediction request and
    /// selects its [`conformal_tie_uniform`].
    pub fn interval(
        &self,
        x_star: &Array1<f64>,
        alpha: f64,
        row_index: u64,
    ) -> Result<ExactFullConformalInterval, String> {
        self.interval_with_uniform(x_star, alpha, conformal_tie_uniform(row_index))
    }

    /// The same outer envelope with an explicitly supplied independent U.
    pub fn interval_with_uniform(
        &self,
        x_star: &Array1<f64>,
        alpha: f64,
        tie_uniform: f64,
    ) -> Result<ExactFullConformalInterval, String> {
        if x_star.len() != self.p() {
            return Err(format!(
                "exact full conformal: x_* has {} entries but the fit has {} coefficients",
                x_star.len(),
                self.p()
            ));
        }
        let weights = Array1::<f64>::ones(self.n());
        let row = honest::honest_full_conformal_with_uniform(
            &self.x,
            &self.y,
            &weights,
            &self.s_lambda,
            self.penalty_count,
            x_star,
            alpha,
            tie_uniform,
        )?;
        let (lo, hi) = match (row.set.intervals.first(), row.set.intervals.last()) {
            (Some(first), Some(last)) => (first.lo, last.hi),
            // An empty randomized set has no envelope. Never substitute a
            // point that the rank rule excluded.
            _ => (f64::NAN, f64::NAN),
        };
        Ok(ExactFullConformalInterval {
            lo,
            hi,
            set: row.set,
            certificate: row.certificate,
            cost: row.cost,
        })
    }
}

#[cfg(test)]
mod tests;
