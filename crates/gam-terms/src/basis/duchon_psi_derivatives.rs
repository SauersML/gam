use super::*;

pub(crate) fn duchon_coeff_exponents(p_order: usize, s_order: usize, m_or_n: usize) -> f64 {
    // In the partial fractions
    //   1 / (z^p (z + kappa^2)^s)
    // = Σ a_m(kappa) / z^m + Σ b_n(kappa) / (z + kappa^2)^n,
    // both a_m and b_n are pure powers of kappa:
    //   c(kappa) = C * kappa^{-2(p+s-index)}.
    // With psi = log(kappa), that gives c_psi = alpha c and
    // c_psipsi = alpha^2 c with alpha below. This is the exact coefficient
    // derivative rule from the Duchon spectral factorization.
    -2.0 * (p_order + s_order - m_or_n) as f64
}

#[inline(always)]
pub(crate) fn duchon_scaling_exponent(p_order: usize, s_order: usize, k_dim: usize) -> f64 {
    k_dim as f64 - 2.0 * (p_order + s_order) as f64
}

#[derive(Clone, Copy)]
pub(crate) struct DuchonMaternDerivativeTerm {
    pub(crate) coeff: f64,
    pub(crate) kappa_power: usize,
    pub(crate) r_power: f64,
    pub(crate) bessel_order: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DuchonRadialJets {
    pub(crate) phi: f64,
    pub(crate) phi_r: f64,
    pub(crate) phi_rr: f64,
    pub(crate) q: f64,
    pub(crate) q_r: f64,
    pub(crate) q_rr: f64,
    pub(crate) lap: f64,
    pub(crate) lap_r: f64,
    pub(crate) lap_rr: f64,
    /// R-operator radial scalar: t = R²φ = (φ'' - q) / r² = q' / r.
    /// At collision (r = 0): t = φ''''(0) / 3, computed via assembled
    /// fourth-derivative collision limits of the partial-fraction blocks.
    pub(crate) t: f64,
    /// First radial derivative of t:
    ///   t_r = dt/dr = (q_rr - t) / r  for r > 0.
    /// At collision, the exact radial limit is t_r(0) = 0.
    pub(crate) t_r: f64,
    /// Second radial derivative of t:
    ///   t_rr = d²t/dr² = [lap_rr + 2 t - (d + 4) q_rr] / r²  for r > 0,
    /// using Delta phi = d q + r² t.
    ///
    /// At collision, the exact radial limit is
    ///   t_rr(0) = φ⁽⁶⁾(0) / 15.
    pub(crate) t_rr: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DuchonRegularizedOperatorCore {
    pub(crate) q: f64,
    pub(crate) t: f64,
    pub(crate) t_r: f64,
    pub(crate) t_rr: f64,
}

#[inline(always)]
pub(crate) fn duchon_operator_jets_from_primary_core(
    core: DuchonRegularizedOperatorCore,
    r: f64,
    d: f64,
) -> DuchonRadialJets {
    let r2 = r * r;
    let mut out = DuchonRadialJets {
        q: core.q,
        t: core.t,
        t_r: core.t_r,
        t_rr: core.t_rr,
        ..DuchonRadialJets::default()
    };
    out.q_r = r * out.t;
    out.q_rr = out.t + r * out.t_r;
    out.lap = d * out.q + r2 * out.t;
    out.lap_r = (d + 2.0) * r * out.t + r2 * out.t_r;
    out.lap_rr = (d + 2.0) * out.t + (d + 4.0) * r * out.t_r + r2 * out.t_rr;
    out.phi_r = r * out.q;
    out.phi_rr = out.q + r2 * out.t;

    out
}

#[inline(always)]
pub(crate) fn scaled_log_kappa_derivatives(
    value: f64,
    radial_first: f64,
    radialsecond: f64,
    exponent: f64,
    r: f64,
) -> (f64, f64) {
    // Scaling-law differentiation template
    // For any radial quantity of the form
    //   F(r; kappa) = kappa^a G(kappa r),
    // with psi = log(kappa), one has d/dpsi = kappa d/dkappa.
    //
    // Writing t = kappa r,
    //   F_psi
    //   = kappa d/dkappa [kappa^a G(t)]
    //   = a kappa^a G(t) + kappa^a (kappa r) G'(t)
    //   = a F + r F_r.
    //
    // Differentiating again,
    //   F_psipsi
    //   = d/dpsi [a F + r F_r]
    //   = a F_psi + r (F_r)_psi
    //   = a (a F + r F_r) + r d/dr(F_psi)
    //   = a^2 F + (2a + 1) r F_r + r^2 F_rr.
    let first = exponent * value + r * radial_first;
    let second = exponent * exponent * value
        + (2.0 * exponent + 1.0) * r * radial_first
        + r * r * radialsecond;
    (first, second)
}

/// Exact `psi = log(kappa)` value jet of the low-dimensional hybrid Duchon
/// representative that [`duchon_matern_kernel_general_from_distance`] ships.
///
/// The usual scaling identity
///
/// `K_psi = delta K + r K_r`, `delta = d - 2(p+s)`,
///
/// is exact for the cancellation-free integral representation (`2p < d`).
/// On the complementary partial-fraction route, however, the Riesz blocks in
/// even dimension contain `r^(2m-d) log(r)`.  Rescaling such a block adds a
/// polynomial in `r`; the conditionally-positive-definite kernel is equivalent
/// as a function space, but its *shipped coefficient representative* is not
/// strictly homogeneous.  Differentiating the scaling identity there therefore
/// differentiates a different design (gam#979's 2-D identity-chart control).
///
/// This routine differentiates the actual partial-fraction sum instead.  Riesz
/// blocks move only through their coefficient powers.  For a Matérn block
/// `M_n = F^-1[(kappa^2 + |omega|^2)^-n]`, differentiation under the spectrum
/// gives the exact recurrence
///
/// `M_n,psi = -2 n kappa^2 M_(n+1)`.
///
/// The second derivative follows by applying the same identity again.  Near a
/// center, where the terms cancel, the expansion of the forward value is used.
pub(crate) fn duchon_partial_fraction_kernel_psi_triplet(
    r: f64,
    length_scale: f64,
    p_order: usize,
    s_order: usize,
    k_dim: usize,
    coeffs: &DuchonPartialFractionCoeffs,
) -> Result<(f64, f64, f64), BasisError> {
    assert!(
        !duchon_hybrid_stable_integral_applies(p_order, s_order, k_dim),
        "partial-fraction psi jet called for the stable-integral Duchon route"
    );
    let smoothness_order = 2 * (p_order + s_order);
    let kappa = duchon_inverse_length_scale(length_scale, "Duchon partial-fraction ψ-triplet")?;
    // `φ` is `κ^{−2b} F(κr) − ln κ · Σ a_m c_m r^{2m−d}`, a sum over the blocks
    // `c_m r^{2m−d} ln r`, so `φ_ψ = (r∂_r − 2b) φ − Σ a_m c_m r^{2m−d}`.
    if kappa * r <= 1.0 && smoothness_order > k_dim {
        let mut orders = [0.0; 3];
        duchon_center_expansion(r, kappa, p_order, s_order, k_dim, &mut orders);
        let [value, q, t] = orders;
        let r2 = r * r;
        // `r∂_r φ` and `(r∂_r)² φ` are 0 at the center, where `q` and `t` may be infinite.
        let (once, twice) = if r2 * r2 == 0.0 {
            (0.0, 0.0)
        } else {
            (r2 * q, r2 * (2.0 * q + r2 * t))
        };
        let degree = duchon_scaling_exponent(p_order, s_order, k_dim);
        let mut first = degree * value + once;
        let mut second = degree * (degree * value + 2.0 * once) + twice;
        for (m, &a_m) in coeffs.a.iter().enumerate().skip(1) {
            if let (c_m, true) = polyharmonic_constant(m as f64, k_dim) {
                let term = -a_m * c_m * r.powi((2 * m - k_dim) as i32);
                first += term;
                second += 2.0 * duchon_coeff_exponents(p_order, s_order, m) * term;
            }
        }
        return Ok((value, first, second));
    }

    let kappa2 = kappa * kappa;
    let mut value = CompensatedSum::default();
    let mut first = CompensatedSum::default();
    let mut second = CompensatedSum::default();
    for (m, &coefficient) in coeffs.a.iter().enumerate().skip(1) {
        if coefficient == 0.0 {
            continue;
        }
        let block = polyharmonic_kernel(r, m as f64, k_dim);
        let exponent = duchon_coeff_exponents(p_order, s_order, m);
        value.add(coefficient * block);
        first.add(exponent * coefficient * block);
        second.add(exponent * exponent * coefficient * block);
    }
    for (n, &coefficient) in coeffs.b.iter().enumerate().skip(1) {
        if coefficient == 0.0 {
            continue;
        }
        let block = duchon_matern_block(r, kappa, n, k_dim)?;
        let next = duchon_matern_block(r, kappa, n + 1, k_dim)?;
        let next_next = duchon_matern_block(r, kappa, n + 2, k_dim)?;
        let block_first = -2.0 * n as f64 * kappa2 * next;
        let block_second = -4.0 * n as f64 * kappa2 * next
            + 4.0 * n as f64 * (n + 1) as f64 * kappa2 * kappa2 * next_next;
        let exponent = duchon_coeff_exponents(p_order, s_order, n);
        value.add(coefficient * block);
        first.add(coefficient * (exponent * block + block_first));
        second.add(
            coefficient
                * (exponent * exponent * block + 2.0 * exponent * block_first + block_second),
        );
    }
    let triplet = (value.value(), first.value(), second.value());
    if !(triplet.0.is_finite() && triplet.1.is_finite() && triplet.2.is_finite()) {
        crate::bail_invalid_basis!(
            "non-finite Duchon partial-fraction psi jet at r={r}, length_scale={length_scale}, p={p_order}, s={s_order}, dim={k_dim}"
        );
    }
    Ok(triplet)
}

/// The outer coordinate a Duchon ψ-derivative differentiates (gam#2735).
///
/// The anisotropic Duchon metric is `u² = Σ_a exp(2 ψ_a) h_a²`, and the ψ
/// coordinates the outer REML solve owns are the **raw** `ψ_a`: each one
/// decodes simultaneously into the global scale `κ = exp(mean ψ)` and the
/// centered contrast `η_a = ψ_a − mean ψ`, so
///
/// ```text
///     ∂ log κ / ∂ψ_a = 1/d           ∂η_b / ∂ψ_a = δ_ab − 1/d
/// ```
///
/// `Global` is the all-ones direction of that frame — moving every `ψ_a` by the
/// same amount leaves every contrast fixed and multiplies `κ`. That is not a
/// convention, it is an identity, and it is what
/// `duchon_axis_log_kappa_derivatives` reproduces by construction:
/// summing its first derivative over `a`, and its second over `(a, b)`, gives
/// `scaled_log_kappa_derivatives` exactly. The isotropic route is therefore a
/// contraction of the anisotropic one rather than a parallel derivation that
/// could drift from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DuchonPsiDirection {
    /// `ψ = log κ`. Every contrast is constant along this direction.
    Global,
    /// The raw per-axis coordinate `ψ_a`.
    Axis(usize),
}

/// Per-axis ψ derivatives of a radial scalar `F(r; κ) = κ^E G(κ r)`.
///
/// `axis_share[a] = s_a / r²` where `s_a = exp(2 η_a) h_a²` is the per-axis
/// weighted squared displacement; the shares are non-negative and sum to one. Writing
///
/// ```text
///     A = r F_r                 B = r² F_rr − r F_r                 c = E/d
/// ```
///
/// the exact chain rule through `(κ, η)` collapses to
///
/// ```text
///     ∂F/∂ψ_a        = c F + A σ_a
///     ∂²F/∂ψ_a∂ψ_b   = B σ_a σ_b + c A (σ_a + σ_b) + 2 A σ_a δ_ab + c² F
/// ```
///
/// `A` and `B` are exactly the two combinations `scaled_log_kappa_derivatives`
/// already forms, so the per-axis jet needs no radial quantity the isotropic
/// jet does not, and — crucially — it is finite at collision: `σ` is bounded by
/// 1 and both `A` and `B` vanish with `r`, so no `1/r` ever appears.
///
/// Contracting over the all-ones direction returns the isotropic jet:
/// `Σ_a first = E F + r F_r` and `Σ_{a,b} second = E² F + (2E+1) r F_r + r² F_rr`.
#[inline(always)]
pub(crate) fn duchon_axis_log_kappa_derivatives(
    value: f64,
    radial_first: f64,
    radialsecond: f64,
    exponent: f64,
    r: f64,
    dim: usize,
    axis_share: f64,
    second_axis_share: f64,
    same_axis: bool,
) -> (f64, f64) {
    let a_term = r * radial_first;
    let b_term = r * r * radialsecond - a_term;
    let c = exponent / dim.max(1) as f64;
    let first = c * value + a_term * axis_share;
    let second = b_term * axis_share * second_axis_share
        + c * a_term * (axis_share + second_axis_share)
        + if same_axis {
            2.0 * a_term * axis_share
        } else {
            0.0
        }
        + c * c * value;
    (first, second)
}

/// First and second ψ derivatives of a radial scalar along `direction`.
///
/// The single dispatch point between the isotropic and per-axis routes: every
/// Duchon penalty assembly consumes this and nothing else, so a route can only
/// differ from another by its `direction`.
#[inline(always)]
pub(crate) fn duchon_direction_derivatives(
    direction: DuchonPsiDirection,
    value: f64,
    radial_first: f64,
    radialsecond: f64,
    exponent: f64,
    r: f64,
    dim: usize,
    axis_shares: &[f64],
) -> (f64, f64) {
    match direction {
        DuchonPsiDirection::Global => {
            scaled_log_kappa_derivatives(value, radial_first, radialsecond, exponent, r)
        }
        DuchonPsiDirection::Axis(a) => {
            let share = axis_shares.get(a).copied().unwrap_or(0.0);
            duchon_axis_log_kappa_derivatives(
                value,
                radial_first,
                radialsecond,
                exponent,
                r,
                dim,
                share,
                share,
                true,
            )
        }
    }
}

/// Normalized per-axis shares `σ_a = s_a / r²` of the anisotropic squared
/// distance, with the symmetric convention `σ_a = 1/d` at collision.
///
/// At `r = 0` both `A = r F_r` and `B = r² F_rr − r F_r` vanish for every
/// radial scalar the Duchon jets produce, so the share is multiplied by zero
/// and the convention only has to keep `Σ_a σ_a = 1` — which is what makes the
/// isotropic contraction identity hold at collision too.
#[inline(always)]
pub(crate) fn duchon_axis_shares(components: &[f64], r: f64) -> Vec<f64> {
    let d = components.len().max(1);
    let r2 = r * r;
    if !(r2 > 0.0) || !r2.is_finite() {
        return vec![1.0 / d as f64; components.len()];
    }
    components.iter().map(|&s| s / r2).collect()
}

pub(crate) fn duchon_regularized_operator_core(
    r_eval: f64,
    kappa: f64,
    k_dim: usize,
    coeffs: &DuchonPartialFractionCoeffs,
) -> Result<DuchonRegularizedOperatorCore, BasisError> {
    // Assemble the operator scalars with compensated summation because the
    // partial-fraction coefficients can alternate in sign and span many orders
    // of magnitude in higher dimensions.
    let mut q_sum = CompensatedSum::default();
    let mut t_sum = CompensatedSum::default();
    let mut t_r_sum = CompensatedSum::default();
    let mut t_rr_sum = CompensatedSum::default();

    for (m, coeff) in coeffs.a.iter().enumerate().skip(1) {
        if *coeff == 0.0 {
            continue;
        }
        let (q, t, t_r, t_rr) = duchon_polyharmonic_operator_block_jets(r_eval, m, k_dim)?;
        q_sum.add(coeff * q);
        t_sum.add(coeff * t);
        t_r_sum.add(coeff * t_r);
        t_rr_sum.add(coeff * t_rr);
    }
    // One Bessel-K ladder at z = κ·r serves every Matérn block and every
    // term of their derivative lattices (see [`BesselKLadder`]); the old
    // per-term Bessel calls restarted the seed+recurrence hundreds of times
    // per evaluation point.
    let max_ladder_steps = coeffs
        .b
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, coeff)| **coeff != 0.0)
        .map(|(n, _)| duchon_matern_block_max_ladder_steps(n, k_dim))
        .max();
    if let Some(max_ladder_steps) = max_ladder_steps {
        let ladder =
            BesselKLadder::build(kappa * r_eval, !k_dim.is_multiple_of(2), max_ladder_steps);
        for (n, coeff) in coeffs.b.iter().enumerate().skip(1) {
            if *coeff == 0.0 {
                continue;
            }
            let (q, t, t_r, t_rr) =
                duchon_matern_operator_block_jets_with_ladder(r_eval, kappa, n, k_dim, &ladder)?;
            q_sum.add(coeff * q);
            t_sum.add(coeff * t);
            t_r_sum.add(coeff * t_r);
            t_rr_sum.add(coeff * t_rr);
        }
    }
    Ok(DuchonRegularizedOperatorCore {
        q: q_sum.value(),
        t: t_sum.value(),
        t_r: t_r_sum.value(),
        t_rr: t_rr_sum.value(),
    })
}

pub(crate) fn duchon_radial_jets(
    r: f64,
    length_scale: f64,
    p_order: usize,
    s_order: usize,
    k_dim: usize,
    coeffs: &DuchonPartialFractionCoeffs,
) -> Result<DuchonRadialJets, BasisError> {
    let kappa = duchon_inverse_length_scale(length_scale, "Duchon radial jets")?;
    // `length_scale` is finite and positive (the owner above refused otherwise),
    // so the floor is a fraction of the real scale, not of a floored one that
    // would have substituted `1e-8` for a genuinely small length scale.
    let r_floor = DUCHON_DERIVATIVE_R_FLOOR_REL * length_scale;
    let r_eval = r.max(r_floor);
    let d = k_dim as f64;

    // The value and the operator read the same shape at the same κ, so the
    // certified profile and the κ-fixed prefactor are bound once for both
    // rather than resolved twice at every pair of every ψ sweep.
    let hybrid = duchon_hybrid_evaluator(Some(length_scale), p_order, s_order, k_dim)?;
    // Value path keeps the intrinsic diagonal convention used by the actual basis.
    let phi = match hybrid.as_ref() {
        Some(hybrid) => hybrid.value(r)?,
        None => duchon_matern_kernel_general_from_distance(
            r,
            Some(length_scale),
            p_order,
            s_order,
            k_dim,
            Some(coeffs),
        )?,
    };
    if !phi.is_finite() {
        crate::bail_invalid_basis!(
            "non-finite Duchon radial kernel value at r={r}, length_scale={length_scale}, p={p_order}, s={s_order}, dim={k_dim}"
        );
    }

    // Within one length scale of a center both forms below lose digits, the more the
    // higher the derivative: at a hundredth of it `t` can have none left. The derivatives of
    // the first `finite` orders have a limit at the center. The others are taken no closer
    // than `r_floor`.
    let finite = (2 * (p_order + s_order)).saturating_sub(k_dim).div_ceil(2).min(5);
    let (operator_core, radius) = if kappa * r <= 1.0 && finite > 0 {
        let mut orders = [0.0; 5];
        duchon_center_expansion(r_eval, kappa, p_order, s_order, k_dim, &mut orders);
        if r < r_floor {
            let limits = &mut orders[..finite];
            duchon_center_expansion(r, kappa, p_order, s_order, k_dim, limits);
        }
        let [_, q, t, third, fourth] = orders;
        let (t_r, t_rr) = (r * third, third + r * r * fourth);
        (DuchonRegularizedOperatorCore { q, t, t_r, t_rr }, r)
    } else {
        let core = match hybrid.as_ref() {
            Some(hybrid) => hybrid.operator_core(r_eval)?,
            None => duchon_regularized_operator_core(r_eval, kappa, k_dim, coeffs)?,
        };
        (core, r_eval)
    };
    let out = DuchonRadialJets {
        phi,
        ..duchon_operator_jets_from_primary_core(operator_core, radius, d)
    };
    if !out.phi_r.is_finite()
        || !out.phi_rr.is_finite()
        || !out.q.is_finite()
        || !out.q_r.is_finite()
        || !out.q_rr.is_finite()
        || !out.lap.is_finite()
        || !out.lap_r.is_finite()
        || !out.lap_rr.is_finite()
        || !out.t.is_finite()
        || !out.t_r.is_finite()
        || !out.t_rr.is_finite()
    {
        crate::bail_invalid_basis!(
            "non-finite Duchon radial jets at r={r}, length_scale={length_scale}, p={p_order}, s={s_order}, dim={k_dim}"
        );
    }
    Ok(out)
}

/// The scalar core's radial jet, before any ψ direction has been chosen.
///
/// **Duchon spectral derivation.** Start from the isotropic spectrum
/// `K^(ω; κ) ∝ 1 / (|ω|^{2p} (κ² + |ω|²)^s)`, with fixed integer orders `p, s`
/// and continuous scale `ψ = log κ`, `κ = 1/length_scale`. Rescaling frequency
/// by `ω = κ ξ` gives the full spatial kernel scaling law
///
/// ```text
///     φ(r; κ) = κ^δ H(κ r),      δ = d − 2p − 2s
/// ```
///
/// so every radial scalar this file forms is `κ^E G(κ r)` for some exponent
/// `E`: `φ` at `δ`, `q = φ_r/r` and `Δφ` at `δ + 2`, `t = q_r/r` at `δ + 4`.
/// `scaled_log_kappa_derivatives` contracts that along the isotropic
/// direction; `duchon_axis_log_kappa_derivatives` contracts it per axis, and
/// summing the latter reproduces the former exactly. Splitting the value jet
/// from the contraction makes the DIRECTION the only thing that differs
/// between the two routes, so a global and a per-axis derivative can never be
/// taken of two different kernels.
///
/// **Representation note.** When `p > 0` the Duchon kernel is only
/// conditionally positive definite, so the spatial kernel is canonical only up
/// to polynomial additions. These formulas are tied to the specific
/// representative encoded by the partial-fraction construction and the
/// collision rules, and the design, the penalty and their ψ derivatives all have
/// to use that same representative.
pub(crate) struct DuchonRadialCoreValueJet {
    pub(crate) value: f64,
    pub(crate) first: f64,
    pub(crate) second: f64,
    pub(crate) exponent: f64,
}

pub(crate) fn duchon_radial_core_value_jet(
    r: f64,
    length_scale: f64,
    p_order: usize,
    s_order: usize,
    k_dim: usize,
    coeffs: &DuchonPartialFractionCoeffs,
) -> Result<DuchonRadialCoreValueJet, BasisError> {
    let jets = duchon_radial_jets(r, length_scale, p_order, s_order, k_dim, coeffs)?;
    Ok(DuchonRadialCoreValueJet {
        value: jets.phi,
        first: jets.phi_r,
        second: jets.phi_rr,
        exponent: duchon_scaling_exponent(p_order, s_order, k_dim),
    })
}

/// Euler-Mascheroni constant γ ≈ 0.5772.
pub(crate) const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;

/// Digamma function ψ(n) for positive integer n.
///
/// ψ(1) = −γ, ψ(n+1) = −γ + H_n where H_n = Σ_{j=1}^{n} 1/j.
#[inline(always)]
pub(crate) fn digamma_pos_int(n: usize) -> f64 {
    assert!(n >= 1, "digamma_pos_int requires n >= 1: n={n}");
    let mut h = 0.0_f64;
    for j in 1..n {
        h += 1.0 / j as f64;
    }
    -EULER_MASCHERONI + h
}

/// Extract the coefficient of r^{2j} (pure and log-r parts) from a single
/// Matérn partial-fraction block g_n(r) = c · r^ν · K_{|ν|}(κr), where
/// ν = n − d/2.
///
/// Returns `(pure_coeff, log_coeff)` such that the r^{2j} piece of g_n is
///   pure_coeff · r^{2j}  +  log_coeff · r^{2j} · ln(r).
///
/// For even d (integer ν) the expansion uses the DLMF 10.31.1 series for
/// K_n(z) at the origin, which involves digamma / harmonic-number terms.
///
/// For odd d (half-integer ν) the Bessel function is elementary; the Taylor
/// coefficients come from convolving a finite polynomial in 1/r with e^{−κr},
/// and there is no log-r contribution.
pub(crate) fn duchon_matern_block_taylor_r2j(
    kappa: f64,
    n_order: usize,
    k_dim: usize,
    j: usize,
) -> (f64, f64) {
    let c = duchon_matern_block_normalization(kappa, n_order, k_dim);
    let nu = n_order as f64 - 0.5 * k_dim as f64;

    if k_dim.is_multiple_of(2) {
        // Integer ν.
        let nu_int = n_order as i64 - (k_dim as i64) / 2;
        duchon_matern_block_taylor_r2j_integer_nu(kappa, c, nu_int, j)
    } else {
        // Half-integer ν.
        duchon_matern_block_taylor_r2j_half_integer_nu(kappa, c, nu, j)
    }
}

/// The normalization constant `c` of one Matérn partial-fraction block
/// `g_n(r) = c · r^ν K_{|ν|}(κ r)`, `ν = n − d/2`.
#[inline(always)]
fn duchon_matern_block_normalization(kappa: f64, n_order: usize, k_dim: usize) -> f64 {
    let n = n_order as f64;
    let k_half = 0.5 * k_dim as f64;
    kappa.powf(k_half - n)
        / ((2.0 * std::f64::consts::PI).powf(k_half)
            * 2.0_f64.powf(n - 1.0)
            * factorial_f64(n_order - 1))
}

/// The `r^k` Taylor coefficient (pure and `ln r` parts) of one Matérn
/// partial-fraction block, for ANY integer power `k` — not only the even ones
/// [`duchon_matern_block_taylor_r2j`] exposes.
///
/// A collision derivative reads only even powers, because the odd powers of an
/// isotropic kernel carry no even-order radial derivative at the origin. The
/// null-space-reduced kernel (gam#4558) reads both: in odd `d` the hybrid
/// kernel's NON-analytic sector is exactly its odd powers, and that sector is
/// what survives the constraint projection once the polynomial head is gone.
///
/// In even `d` (integer ν) the expansion is a series in `r²`, so an odd `k` is
/// absent rather than small.
pub(crate) fn duchon_matern_block_taylor_rk(
    kappa: f64,
    n_order: usize,
    k_dim: usize,
    k: usize,
) -> (f64, f64) {
    if k.is_multiple_of(2) {
        return duchon_matern_block_taylor_r2j(kappa, n_order, k_dim, k / 2);
    }
    if k_dim.is_multiple_of(2) {
        return (0.0, 0.0);
    }
    let c = duchon_matern_block_normalization(kappa, n_order, k_dim);
    let nu = n_order as f64 - 0.5 * k_dim as f64;
    duchon_matern_block_taylor_rk_half_integer_nu(kappa, c, nu, k)
}

/// Taylor r^{2j} coefficients for integer-ν Matérn block.
///
/// Uses the K_μ(z) expansion for integer μ = |ν| ≥ 0 (A&S 9.6.11 / DLMF 10.31.1):
///
///   K_μ(z) = (−1)^{μ+1} I_μ(z) ln(z/2)
///          + ½ Σ_{k=0}^{μ−1} (−1)^k (μ−k−1)!/k! · (z/2)^{2k−μ}   [singular]
///          + (−1)^μ · ½ Σ_{k≥0} (z/2)^{μ+2k}/(k!(μ+k)!)
///                              · [ψ(k+1)+ψ(μ+k+1)]                  [regular]
///
/// Multiplied by r^ν, the r^{2j} coefficient is assembled from the singular
/// and/or regular+log series depending on the sign and magnitude of ν.
pub(crate) fn duchon_matern_block_taylor_r2j_integer_nu(
    kappa: f64,
    c: f64,
    nu_int: i64,
    j: usize,
) -> (f64, f64) {
    let mu = nu_int.unsigned_abs() as usize; // |ν|

    // Helper: compute (κ/2)^p for integer p.
    let kappa_half = 0.5 * kappa;

    if nu_int >= 0 {
        let nu = nu_int as usize;
        // Two potential sources for the r^{2j} coefficient:
        //
        // 1) Singular sum:  contributes when j ≤ ν−1 (the k=j term gives r^{2j}).
        // 2) Regular+log sum: contributes when 2ν+2k = 2j, i.e. k = j−ν ≥ 0.
        let mut pure = 0.0;
        let mut log_part = 0.0;

        // Source 1: singular sum at k = j.
        if j < nu {
            // (1/2) · (−1)^j · (ν−j−1)!/j! · (κ/2)^{2j−ν}
            let sign = if j.is_multiple_of(2) { 1.0 } else { -1.0 };
            let coeff = sign * factorial_f64(nu - j - 1) / factorial_f64(j)
                * kappa_half.powi(2 * j as i32 - nu as i32)
                * 0.5;
            pure += coeff;
        }

        // Source 2: regular+log sum at k = j − ν.
        if j >= nu {
            let k = j - nu;
            let inv_fac = 1.0 / (factorial_f64(k) * factorial_f64(nu + k));
            let kp = kappa_half.powi(2 * k as i32 + nu as i32);
            let sign_mu = if mu.is_multiple_of(2) { 1.0 } else { -1.0 }; // (−1)^μ

            // Log coefficient: (−1)^{μ+1} · (κ/2)^{ν+2k} / (k!(ν+k)!)
            log_part += -sign_mu * kp * inv_fac;

            // Pure coefficient from the log series (ln(κ/2) piece):
            //   (−1)^{μ+1} · (κ/2)^{ν+2k} / (k!(ν+k)!) · ln(κ/2)
            // Plus the digamma series:
            //   (−1)^μ · ½ · (κ/2)^{ν+2k} / (k!(ν+k)!) · [ψ(k+1)+ψ(ν+k+1)]
            let psi_sum = digamma_pos_int(k + 1) + digamma_pos_int(nu + k + 1);
            pure += -sign_mu * kp * inv_fac * kappa_half.ln();
            pure += sign_mu * 0.5 * kp * inv_fac * psi_sum;
        }

        (c * pure, c * log_part)
    } else {
        // ν < 0: mu = |ν| > 0.
        // Singular sum gives powers r^{2ν}, ..., r^{−2} (all negative).
        // Regular+log sum gives r^0, r^2, r^4, ... at k = j.
        let k = j;
        let inv_fac = 1.0 / (factorial_f64(k) * factorial_f64(mu + k));
        let kp = kappa_half.powi(mu as i32 + 2 * k as i32);
        let sign_mu = if mu.is_multiple_of(2) { 1.0 } else { -1.0 };

        // Log coefficient: (−1)^{μ+1} · (κ/2)^{μ+2k} / (k!(μ+k)!)
        let log_part = -sign_mu * kp * inv_fac;

        // Pure coefficient: log-series ln(κ/2) piece + digamma piece.
        let psi_sum = digamma_pos_int(k + 1) + digamma_pos_int(mu + k + 1);
        let pure =
            -sign_mu * kp * inv_fac * kappa_half.ln() + sign_mu * 0.5 * kp * inv_fac * psi_sum;

        (c * pure, c * log_part)
    }
}

/// Taylor r^{2j} coefficients for half-integer-ν Matérn block.
///
/// For half-integer |ν| = l + ½, K_{l+½}(z) is elementary:
///   K_{l+½}(z) = √(π/(2z)) · e^{−z} · Σ_{i=0}^{l} C_i · (2z)^{−i}
/// where C_i = (l+i)! / (i! · (l−i)!).
///
/// The product r^ν · K_{|ν|}(κr) expands as an explicit polynomial in r
/// (including possible negative powers) times e^{−κr}.  The r^{2j} Taylor
/// coefficient is obtained by convolving with the exponential series
/// e^{−κr} = Σ_q (−κ)^q r^q / q!.  There is never a log-r contribution.
pub(crate) fn duchon_matern_block_taylor_r2j_half_integer_nu(
    kappa: f64,
    c: f64,
    nu: f64,
    j: usize,
) -> (f64, f64) {
    duchon_matern_block_taylor_rk_half_integer_nu(kappa, c, nu, 2 * j)
}

/// [`duchon_matern_block_taylor_r2j_half_integer_nu`] at an arbitrary integer
/// power `k`. For half-integer ν every power of `r` in the expansion is an
/// integer, odd as well as even, so the even-only entry point above is this
/// one at `k = 2j`.
pub(crate) fn duchon_matern_block_taylor_rk_half_integer_nu(
    kappa: f64,
    c: f64,
    nu: f64,
    k: usize,
) -> (f64, f64) {
    let nu_abs = nu.abs();
    // |ν| = l + ½ ⇒ l = |ν| − ½. With `2|ν| − 1` the r⁰ term of the ν = 3/2 block was 0
    // and the diagonal of the penalty wrong for d = 1 and power ≥ 2 (gam#1604).
    let l = (nu_abs - 0.5).round().max(0.0) as usize;
    // Compute the polynomial coefficients C_i / (2κ)^i for each r-power.
    //
    // r^ν · K_{l+½}(κr) = √(π/(2κ)) · e^{−κr} · Σ_{i=0}^{l} C_i (2κ)^{−i} r^{ν−½−i}
    //
    // (since K_{l+½}(z) = √(π/(2z)) e^{−z} Σ C_i (2z)^{−i}, multiplying by
    // r^ν gives r^{ν−½} from the √(π/(2κr)) factor, then each (2κr)^{−i}
    // contributes r^{−i}.)
    let prefactor = (std::f64::consts::PI / (2.0 * kappa)).sqrt();

    // Polynomial term i has r-power = ν − 0.5 − i.  We need to convolve
    // each monomial with e^{−κr} = Σ_q (−κ)^q r^q / q! and extract the
    // r^{2j} coefficient.
    //
    // For monomial r^p (p = ν−½−i) times e^{−κr}: the r^k coefficient is
    //   (−κ)^{k−p} / (k−p)!   when k−p is a non-negative integer.
    let target = k;
    let mut pure = 0.0;

    for i in 0..=l {
        let c_i = gamma_lanczos((l + i + 1) as f64)
            / (gamma_lanczos((i + 1) as f64) * gamma_lanczos((l - i + 1) as f64));
        let inv_2kappa_i = (2.0 * kappa).powi(-(i as i32));

        // r-power of this polynomial term.
        let p_f64 = nu - 0.5 - i as f64;
        let p_round = p_f64.round() as i64;
        if p_f64 != p_round as f64 {
            // Not integer/half-integer aligned — should not happen for half-integer ν.
            continue;
        }
        let q_needed = target as i64 - p_round;
        if q_needed < 0 {
            continue;
        }
        let q = q_needed as usize;
        let exp_coeff = (-kappa).powi(q as i32) / gamma_lanczos((q + 1) as f64);
        pure += c_i * inv_2kappa_i * exp_coeff;
    }

    (c * prefactor * pure, 0.0) // No log contribution for half-integer ν.
}

/// Extract the r^{2j} Taylor coefficient from a polyharmonic block Φ_m(r).
///
/// Non-log case: Φ_m = c · r^α with α = 2m − d.
///   Only contributes when α = 2j exactly: pure_coeff = c, log_coeff = 0.
///
/// Log case (α a non-negative even integer): Φ_m = c · r^α · ln(r).
///   Only contributes when α = 2j: pure_coeff = 0, log_coeff = c.
pub(crate) fn duchon_polyharmonic_block_taylor_r2j(m: usize, k_dim: usize, j: usize) -> (f64, f64) {
    duchon_polyharmonic_block_taylor_rk(m, k_dim, 2 * j)
}

/// [`duchon_polyharmonic_block_taylor_r2j`] at an arbitrary integer power `k`.
///
/// A polyharmonic block is the single monomial `c · r^{2m−d}` (times `ln r` in
/// the log case), so it contributes to exactly one power. In odd `d` that
/// power is odd, which is why the even-only entry point above always reports
/// zero there and the null-space-reduced kernel (gam#4558) must ask for the
/// odd powers by name.
pub(crate) fn duchon_polyharmonic_block_taylor_rk(m: usize, k_dim: usize, k: usize) -> (f64, f64) {
    if 2 * m != k_dim + k {
        return (0.0, 0.0);
    }
    match polyharmonic_constant(m as f64, k_dim) {
        (c, true) => (0.0, c),
        (c, false) => (c, 0.0),
    }
}

/// Resolve the FROZEN radial chart that every Duchon ψ-derivative is taken in.
///
/// `build_duchon_basis` ADOPTS a data-metric radial reparameterization `V`
/// whenever the constrained kernel block has columns and the spec carries no
/// frozen one (#1355), then freezes it into
/// `BasisMetadata::Duchon::radial_reparam`. The design and the penalties are
/// assembled in `Z·V`, and every
/// ψ-derivative on this path is a FROZEN-chart derivative: `V` is held at the
/// cold build and replayed onto the spec at each trial κ, which is exactly what
/// the κ-optimizer does before asking for one.
///
/// A spec that reaches a derivative builder WITHOUT a frozen `V` therefore does
/// not describe the penalty its own forward build would ship — that build would
/// compute a fresh `V(ψ)` — so differentiating in the raw `Z` chart returns the
/// exact derivative of a DIFFERENT matrix. Nothing downstream can notice: the
/// shapes agree and the numbers are finite. That is how three finite-difference
/// gates came to report the chart mismatch as a 10×–290× error in the analytic
/// derivative itself, when the derivative is exact to 1.1e-7 against a
/// same-chart difference (#2638). Refuse instead of returning it.
///
/// This is the ONE place the three fold sites decide the chart, so a missing
/// `V` cannot be absorbed silently at any of them.
pub(crate) fn duchon_frozen_radial_chart(
    z_kernel: Array2<f64>,
    spec: &DuchonBasisSpec,
    site: &str,
) -> Result<Array2<f64>, BasisError> {
    let Some(v) = spec.radial_reparam.as_ref() else {
        if z_kernel.ncols() == 0 {
            // No constrained radial columns ⇒ the forward build has nothing to
            // rotate and adopts no `V` either, so the raw chart IS its chart.
            return Ok(z_kernel);
        }
        crate::bail_invalid_basis!(
            "Duchon {site} ψ-derivative requires the frozen data-metric radial reparam V, but the spec carries none while the constrained kernel block has {} columns. The forward build adopts a fresh V(ψ) for this spec, so a derivative taken in the raw Z chart is the exact derivative of a different penalty (#2638). Replay BasisMetadata::Duchon::radial_reparam onto the spec first, as the κ-optimizer does.",
            z_kernel.ncols()
        );
    };
    if v.nrows() != z_kernel.ncols() {
        crate::bail_dim_basis!(
            "Duchon frozen radial reparam shape {:?} does not match constrained kernel dimension {}",
            v.dim(),
            z_kernel.ncols()
        );
    }
    Ok(fast_ab(&z_kernel, v))
}

pub(crate) fn build_duchon_design_psi_derivativeswithworkspace(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
    identifiability_transform: Option<&Array2<f64>>,
    workspace: &mut BasisWorkspace,
) -> Result<ImplicitDesignPsiDerivative, BasisError> {
    let length_scale = spec.hybrid_length_scale()?.ok_or_else(|| {
        BasisError::InvalidInput(
            "exact Duchon log-kappa derivatives require hybrid Duchon with length_scale"
                .to_string(),
        )
    })?;
    // Exact Duchon design derivatives:
    // 1. evaluate phi_psi and phi_psipsi at each data/center distance
    // 2. project the kernel block with the same nullspace constraint used by the basis
    // 3. append polynomial columns; their psi derivatives are zero because p and s are fixed
    // 4. apply any frozen identifiability transform
    let p_order = duchon_p_from_nullspace_order(spec.nullspace_order);
    let s_order = spec.hybrid_s_order()?;
    let kappa = 1.0 / length_scale;
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, kappa);
    // #1355/#2638: the design ψ-derivatives assemble in the SAME frozen radial
    // chart `Z·V` as the forward design and penalty.
    let z_kernel = duchon_frozen_radial_chart(
        kernel_constraint_nullspace(centers, spec.nullspace_order, &mut workspace.cache)?,
        spec,
        "design",
    )?;
    let poly_cols = polynomial_block_from_order(data, spec.nullspace_order).ncols();
    let p_padded = z_kernel.ncols() + poly_cols;
    if let Some(zf) = identifiability_transform
        && p_padded != zf.nrows()
    {
        crate::bail_dim_basis!(
            "Duchon identifiability transform mismatch in design derivatives: local cols={}, transform rows={}",
            p_padded,
            zf.nrows()
        );
    }
    // gam#979: the forward design ships `α·K` (see `duchon_kernel_chart`), so
    // the design ψ-derivative is formed under that same chart.
    let chart = duchon_kernel_chart(
        centers,
        Some(length_scale),
        p_order,
        s_order,
        data.ncols(),
        spec.aniso_log_scales.as_deref(),
        Some(&coeffs),
        None,
    )
    .design_chart();
    build_design_psi_derivatives(
        data,
        centers,
        spec.aniso_log_scales.as_deref(),
        false,
        Some(z_kernel),
        identifiability_transform.cloned(),
        poly_cols,
        &RadialScalarKind::Duchon {
            length_scale,
            p_order,
            s_order,
            dim: data.ncols(),
            coeffs,
        },
        chart,
    )
}

/// Per-axis ψ derivatives of a hybrid Duchon basis — the anisotropic sibling of
/// [`build_duchon_basis_log_kappa_derivatives`] (gam#2735).
///
/// The design half is the family-agnostic
/// `build_aniso_design_psi_derivatives`, which already handles
/// `RadialScalarKind::Duchon` including its `δ/d` prefactor share; the penalty
/// half is the `_in_directions` entries, called once with `[Axis(0) … Axis(d−1)]`
/// so the whole per-axis surface costs one pass over the pairs.
///
/// Callers must have cleared `crate::basis::duchon_spec_supports_axis_psi`
/// first: this refuses rather than silently degrading, because a per-axis
/// coordinate whose derivative came from the isotropic route would be a
/// value/gradient desync rather than an approximation.
pub fn build_duchon_basis_log_kappa_aniso_derivatives(
    data: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
    centers: ArrayView2<'_, f64>,
    identifiability_transform: Option<&Array2<f64>>,
    workspace: &mut BasisWorkspace,
) -> Result<AnisoBasisPsiDerivatives, BasisError> {
    let dim = data.ncols();
    if !crate::basis::duchon_spec_supports_axis_psi(spec, dim) {
        crate::bail_invalid_basis!(
            "Duchon per-axis ψ derivatives requested for a spec whose per-axis surface is not \
             derived (dim={dim}, length_scale={:?}, periodic={}, power={})",
            spec.length_scale,
            spec.periodic.is_some(),
            spec.power
        );
    }
    let length_scale = spec
        .hybrid_length_scale()?
        .expect("capability check requires a hybrid scale");
    let eta = spec
        .aniso_log_scales
        .clone()
        .expect("capability check requires resolved anisotropy");
    let p_order = duchon_p_from_nullspace_order(spec.nullspace_order);
    let s_order = spec.hybrid_s_order()?;
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, 1.0 / length_scale);
    let z_kernel = duchon_frozen_radial_chart(
        kernel_constraint_nullspace(centers, spec.nullspace_order, &mut workspace.cache)?,
        spec,
        "aniso design",
    )?;
    let poly_cols = polynomial_block_from_order(data, spec.nullspace_order).ncols();
    let p_padded = z_kernel.ncols() + poly_cols;
    if let Some(zf) = identifiability_transform
        && p_padded != zf.nrows()
    {
        crate::bail_dim_basis!(
            "Duchon identifiability transform mismatch in aniso design derivatives: local cols={}, transform rows={}",
            p_padded,
            zf.nrows()
        );
    }
    // gam#979: same chart as the isotropic sibling — the forward design is
    // `α·K` in the anisotropic metric too.
    let chart = duchon_kernel_chart(
        centers,
        Some(length_scale),
        p_order,
        s_order,
        dim,
        Some(eta.as_slice()),
        Some(&coeffs),
        None,
    )
    .design_chart();
    let mut result = build_aniso_design_psi_derivatives(
        data,
        centers,
        &eta,
        Some(z_kernel),
        identifiability_transform.cloned(),
        poly_cols,
        &RadialScalarKind::Duchon {
            length_scale,
            p_order,
            s_order,
            dim,
            coeffs,
        },
        chart,
    )?;

    let directions: Vec<DuchonPsiDirection> = (0..dim).map(DuchonPsiDirection::Axis).collect();
    let native = crate::basis::build_duchon_native_penalty_psi_derivatives_in_directions(
        centers,
        spec,
        identifiability_transform,
        workspace,
        &directions,
    )?;
    let as_derivatives = |penalties: Vec<Array2<f64>>| -> Vec<PenaltyPsiDerivative> {
        penalties.into_iter().map(PenaltyPsiDerivative::from).collect()
    };
    (result.penalties_first, result.penalties_second_diag) = native
        .into_iter()
        .map(|axis| (as_derivatives(axis.1), as_derivatives(axis.2)))
        .unzip();
    // Cross-axis PENALTY seconds are not provided: the outer solve consumes the
    // per-axis diagonal seconds plus the operator's exact cross-axis DESIGN
    // seconds, and an absent provider is the shape the anisotropic Matérn's
    // operator-triplet path already ships.
    result.penalties_cross_pairs = Vec::new();
    result.penalties_cross_provider = None;
    Ok(result)
}

pub fn build_duchon_basis_log_kappa_derivatives(
    data: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
    centers: ArrayView2<'_, f64>,
    identifiability_transform: Option<&Array2<f64>>,
    workspace: &mut BasisWorkspace,
) -> Result<BasisPsiDerivativeBundle, BasisError> {
    let design_operator = build_duchon_design_psi_derivativeswithworkspace(
        data,
        centers,
        spec,
        identifiability_transform,
        workspace,
    )?;
    let penalties = build_duchon_native_penalty_psi_derivatives_in_directions(
        centers,
        spec,
        identifiability_transform,
        workspace,
        &[DuchonPsiDirection::Global],
    )?
    .remove(0);
    Ok(BasisPsiDerivativeBundle::operator_backed(
        design_operator,
        penalties.1.into_iter().map(PenaltyPsiDerivative::from).collect(),
        penalties.2.into_iter().map(PenaltyPsiDerivative::from).collect(),
    ))
}

/// The amplitude `α` the forward Duchon basis multiplies into every kernel
/// value: [`duchon_kernel_chart`]'s `1/|φ̃(r*)|` at the frozen reference pair.
///
/// **Why**: the kernel's own scale is not representable across the length
/// scales a fit visits. In high `d` at a large spectral power the prefactor is
/// `~1e-14`, so `BᵀB` sits near `1e-32` and the spectral frame truncates the
/// basis as noise. At long length scales the surviving kernel grows like
/// `ℓ^{2(b−p)}`, so the kernel block dwarfs the polynomial columns.
///
/// Rescaling the basis by a positive `α` produces the same predictions (β
/// rescales by `α`, REML's λ adapts). `α` is a pure function of the centers and
/// the kernel parameters stored verbatim in `BasisMetadata::Duchon`, so
/// prediction recomputes an identical `α`, and fit-time and predict-time bases
/// share one coefficient frame.
pub(crate) fn duchon_kernel_amplification(
    centers: ArrayView2<'_, f64>,
    length_scale: Option<f64>,
    p_order: usize,
    s_order: usize,
    d: usize,
    aniso_log_scales: Option<&[f64]>,
    coeffs: Option<&DuchonPartialFractionCoeffs>,
    pure_poly_coeff: Option<&PolyharmonicBlockCoeff>,
) -> f64 {
    duchon_kernel_chart(
        centers,
        length_scale,
        p_order,
        s_order,
        d,
        aniso_log_scales,
        coeffs,
        pure_poly_coeff,
    )
    .amplification
}

/// The numerical chart of one realized Duchon kernel block (gam#979, gam#2735).
///
/// [`duchon_kernel_amplification`] is the amplitude `α` the forward basis
/// multiplies into every kernel value: `α = 1/|φ̃(r*(η); κ)|`, where `(i*, j*)`
/// is the frozen reference pair [`duchon_kernel_chart`] selects and `r*(η)` is
/// its distance in the current metric. The reference pair depends on the
/// centers alone, so `α` has no branch and no argmax: it is smooth in ψ. The
/// design the criterion is built on is `α(ψ)·K(ψ)`, and a ψ-derivative of the
/// design that differentiates `K` alone is a derivative of something the fit
/// never evaluates. The derivative builders read the reference pair from here
/// and form the exact ψ-jets of `ln α` from the SAME radial jets they use for
/// every other pair, so the charted derivative is the derivative of the charted
/// kernel.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DuchonKernelChart {
    /// `α = 1/|φ̃(r*)|`, or `1.0` for a block with fewer than two distinct centers.
    pub(crate) amplification: f64,
    /// The frozen `(i*, j*)` reference pair; `None` only for the identity chart.
    pub(crate) reference_pair: Option<(usize, usize)>,
}

impl DuchonKernelChart {
    pub(crate) const IDENTITY: Self = Self {
        amplification: 1.0,
        reference_pair: None,
    };

    pub(crate) fn design_chart(&self) -> crate::basis::DesignKernelChart {
        crate::basis::DesignKernelChart {
            scale: self.amplification,
            reference_pair: self.reference_pair,
        }
    }
}

/// Select the frozen reference pair and form `α = 1/|φ̃(r*(η); κ)|`.
///
/// The reference pair is the farthest pair of the frozen standardized centers in
/// the isotropic metric, the lowest `(i, j)` on ties. It is recomputed at every
/// build from the centers alone and never persisted, so it has one source of
/// truth and no dependence on ψ. The previous chart amplified only below a
/// literal `max|K| = 1e-10`, over an argmax the origin constant pinned to the
/// diagonal. That branch switched the realized columns at a length-scale
/// threshold (#979 CTN, gam#2735); this chart has no threshold to cross.
///
/// **Magnitude bound.** For the stable hybrid orders (`2p < d`, `b > 0`) the
/// profile `G(ρ)` decreases, because `d/dz [z^b K_b(z)] = −z^b K_{b−1}(z) < 0`
/// on every slice of the reference integral. So `|φ̃(r)| = pref·κ^{−2b}·(G(0) −
/// G(κr))` increases with `r`, and every center pair satisfies
/// `|α·K_CC| ≤ |φ̃(r_max(η))| / |φ̃(r*(η))|`, where `r_max(η)` is the farthest
/// center distance in the current metric. That ratio is exactly 1 in the
/// isotropic metric. A data row `x` outside the centers' hull can exceed it by
/// `|φ̃(r_x)| / |φ̃(r*)|`. No such proof is claimed for pure log-case kernels,
/// partial-fraction orders or null-space-reduced kernels; their bound is
/// measured on the ψ ladder instead.
pub(crate) fn duchon_kernel_chart(
    centers: ArrayView2<'_, f64>,
    length_scale: Option<f64>,
    p_order: usize,
    s_order: usize,
    d: usize,
    aniso_log_scales: Option<&[f64]>,
    coeffs: Option<&DuchonPartialFractionCoeffs>,
    pure_poly_coeff: Option<&PolyharmonicBlockCoeff>,
) -> DuchonKernelChart {
    let k = centers.nrows();
    let mut reference_pair = None;
    let mut farthest = 0.0_f64;
    for i in 0..k {
        for j in (i + 1)..k {
            let r = euclidean_distance_rows(centers, i, centers, j);
            if r > farthest {
                farthest = r;
                reference_pair = Some((i, j));
            }
        }
    }
    let Some((i, j)) = reference_pair else {
        return DuchonKernelChart::IDENTITY;
    };
    let axis_scales = aniso_log_scales.map(aniso_axis_scales);
    let r = match axis_scales.as_deref() {
        Some(scales) => aniso_distance_rows_with_scales(centers, i, centers, j, scales),
        None => farthest,
    };
    let value = if let Some(ppc) = pure_poly_coeff {
        Ok(ppc.eval(r))
    } else {
        match duchon_hybrid_evaluator(length_scale, p_order, s_order, d) {
            Ok(Some(hybrid)) => hybrid.value(r),
            Ok(None) => duchon_matern_kernel_general_from_distance(
                r,
                length_scale,
                p_order,
                s_order,
                d,
                coeffs,
            ),
            Err(error) => Err(error),
        }
    };
    match value {
        Ok(magnitude) if magnitude.is_finite() && magnitude != 0.0 => DuchonKernelChart {
            amplification: 1.0 / magnitude.abs(),
            reference_pair: Some((i, j)),
        },
        // A kernel that cannot be evaluated at the reference pair has no chart; the
        // forward build evaluates the same kernel and owns that refusal.
        _ => DuchonKernelChart::IDENTITY,
    }
}

pub(crate) fn build_duchon_basis_designwithworkspace(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    length_scale: Option<f64>,
    power: f64,
    nullspace_order: DuchonNullspaceOrder,
    aniso_log_scales: Option<&[f64]>,
    radial_reparam: Option<&Array2<f64>>,
    spectral_kernel_transform: Option<&Array2<f64>>,
    workspace: &mut BasisWorkspace,
) -> Result<DuchonBasisDesign, BasisError> {
    let n = data.nrows();
    let d = data.ncols();
    let k = centers.nrows();

    if d == 0 {
        crate::bail_invalid_basis!("Duchon basis requires at least one covariate dimension");
    }
    if k == 0 {
        crate::bail_invalid_basis!("Duchon basis requires at least one center");
    }
    if centers.ncols() != d {
        crate::bail_dim_basis!(
            "Duchon basis dimension mismatch: data has {d} columns, centers have {}",
            centers.ncols()
        );
    }
    if data.iter().any(|v| !v.is_finite()) || centers.iter().any(|v| !v.is_finite()) {
        crate::bail_invalid_basis!("Duchon basis requires finite data and center values");
    }
    let p_order = duchon_p_from_nullspace_order(nullspace_order);
    let s_order: f64 = power;
    // Validate the requested power itself: the hybrid kernel refuses a
    // fractional `power` (#3541), the scale-free one evaluates it literally.
    validate_duchon_kernel_orders(length_scale, p_order, s_order, d)?;

    // Translation-invariant polynomial frame (#1375, mirroring the #1269 tp fix).
    // The Duchon kernel reads only coordinate *differences* `data − centers`, so
    // the `K·Z` block is already invariant to a covariate translation `x → x + b`.
    // The polynomial null-space block `P = {1, x, x², …}` (appended as explicit
    // unpenalized design columns) and the side-condition `P(centers)ᵀα = 0` that
    // defines `Z`, however, are assembled at the *absolute* coordinate. With a
    // large covariate mean the `{1, x}` columns become near-collinear, the design
    // ill-conditions, and REML λ-selection lands in a slightly different basin —
    // moving the fit even though `{1, x − x̄}` spans the same model space. Subtract
    // the CENTER-CLOUD per-axis mean from both `data` and `centers` before every
    // polynomial / side-condition assembly so the polynomial frame is
    // location-standardized. The mean is a fixed property of the frozen
    // (`UserProvided`) centers — recomputed identically at predict — and under
    // `x → x + b` the centers (selected from the data) shift by the same `b`, so
    // the centred coordinate, hence the whole basis, is invariant.
    let center_mean: Vec<f64> = (0..d)
        .map(|c| centers.column(c).sum() / (k.max(1) as f64))
        .collect();
    let mut data_centered = data.to_owned();
    for c in 0..d {
        let mu = center_mean[c];
        data_centered.column_mut(c).mapv_inplace(|v| v - mu);
    }

    let poly_block = polynomial_block_from_order(data_centered.view(), nullspace_order);
    // Z spans null(Q^T), where Q contains polynomial side conditions at centers.
    // Reparameterizing alpha = Z gamma enforces conditional-PD constraints once
    // and yields free-parameter penalty gamma^T (Z^T K_CC Z) gamma.
    // `kernel_constraint_nullspace` centers `centers` by the same center-cloud
    // mean internally (#1375), so the side-condition factorisation matches the
    // centered polynomial design columns above and is translation-stable; this is
    // the SAME `Z` the penalty path assembles, keeping design and penalty
    // consistent.
    if radial_reparam.is_some() && spectral_kernel_transform.is_some() {
        crate::bail_invalid_basis!(
            "Duchon design cannot combine landmark radial reparameterization with a direct \
             spectral kernel transform"
        );
    }
    let z_raw = if let Some(spectral) = spectral_kernel_transform {
        if spectral.nrows() != centers.nrows() {
            crate::bail_dim_basis!(
                "Duchon spectral kernel transform shape {:?} does not match {} centers",
                spectral.dim(),
                centers.nrows()
            );
        }
        spectral.clone()
    } else {
        kernel_constraint_nullspace(centers, nullspace_order, &mut workspace.cache)?
    };
    // #1355: the frozen data-metric radial reparameterization `V` rotates the
    // constrained kernel columns into the `G_c`-orthonormal generalized eigenbasis,
    // `K·Z·V`. The kernel pass forms `K·Z`, and `V` rotates the assembled block
    // afterwards (below), because that is the product order the cold build takes
    // when it adopts `V` (`duchon_resolve_radial_chart`: `(K·Z)·V` off its one
    // kernel pass). Folding `V` into the transform first gives `K·(Z·V)`: the same
    // matrix in exact arithmetic, not in floating point. The polynomial-orthogonal
    // combinations in `K·Z` cancel large kernel entries, so a frozen replay drifted
    // from its fit-time design while every replayed matrix was bit-identical.
    if let Some(v) = radial_reparam {
        if v.nrows() != z_raw.ncols() {
            crate::bail_dim_basis!(
                "Duchon radial reparam shape {:?} does not match constrained kernel dimension {}",
                v.dim(),
                z_raw.ncols()
            );
        }
    }
    let z = z_raw;

    let coeffs = length_scale
        .map(|ls| {
            duchon_inverse_length_scale(ls, "Duchon basis design").map(|kappa| {
                duchon_partial_fraction_coeffs(p_order, duchon_power_to_usize(s_order), kappa)
            })
        })
        .transpose()?;

    let kernel_cols = z.ncols();
    let poly_cols = poly_block.ncols();
    let total_cols = kernel_cols + poly_cols;

    // Pre-compute polyharmonic coefficient for the pure Duchon case (no length_scale).
    // This avoids 2 gamma_lanczos calls per kernel evaluation (n × k total).
    let pure_poly_coeff = if length_scale.is_none() {
        Some(PolyharmonicBlockCoeff::new(
            (pure_duchon_block_order(p_order, s_order)) as f64,
            d,
        ))
    } else {
        None
    };

    let axis_scales = aniso_log_scales.map(aniso_axis_scales);
    let kernel_amp = duchon_kernel_amplification(
        centers,
        length_scale,
        p_order,
        duchon_power_to_usize(s_order),
        d,
        aniso_log_scales,
        coeffs.as_ref(),
        pure_poly_coeff.as_ref(),
    );
    // Certified radial value profile for the hybrid path (#979): one exact
    // hybrid-Duchon kernel value costs microseconds across its
    // partial-fraction blocks, and this n·k materialization loop runs on
    // every design rebuild of every κ-trial. For large sweeps, profile φ
    // once over the observed radius range (distance-only pre-pass) and
    // answer per-pair queries by Clenshaw; out-of-range radii and
    // uncertified builds fall back to the exact evaluator (the profile's
    // exact fallback IS `duchon_radial_jets`, whose value channel is the
    // same `duchon_matern_kernel_general_from_distance` evaluated below).
    // The hybrid orders are answered from the shape's certified universal
    // profile, bound here for the whole n·k sweep.
    let hybrid_eval = if pure_poly_coeff.is_some() {
        None
    } else {
        duchon_hybrid_evaluator(length_scale, p_order, duchon_power_to_usize(s_order), d)?
    };
    let hybrid_kind = match (length_scale, coeffs.as_ref()) {
        (Some(ls), Some(c)) if pure_poly_coeff.is_none() => Some(RadialScalarKind::Duchon {
            length_scale: ls,
            p_order,
            s_order: duchon_power_to_usize(s_order),
            dim: d,
            coeffs: c.clone(),
        }),
        _ => None,
    };
    // A bound evaluator already answers those orders exactly; the per-build
    // Chebyshev profile below would approximate the same universal G a second
    // time, and the n·k distance pre-pass that sizes it would walk every pair
    // before the loop that walks them again.
    let value_profile = hybrid_kind
        .as_ref()
        .filter(|_| hybrid_eval.is_none())
        .and_then(|kind| {
            radial_profile::RadialProfile::for_sweep(kind, n.saturating_mul(k), || {
                radial_profile::par_radius_range(n, k, |i, j| match axis_scales.as_deref() {
                    Some(scales) => aniso_distance_rows_with_scales(data, i, centers, j, scales),
                    None => euclidean_distance_rows(data, i, centers, j),
                })
            })
        });
    let mut basis = Array2::<f64>::zeros((n, total_cols));
    // Process rows in chunks to amortize thread-local allocation across many rows.
    // Use larger chunks (1024) for better cache utilization at large scale.
    let chunk_size = 1024.min(n);
    let basis_result: Result<(), BasisError> = basis
        .axis_chunks_iter_mut(Axis(0), chunk_size)
        .into_par_iter()
        .enumerate()
        .try_for_each(|(ci, mut chunk)| {
            let rows = chunk.nrows();
            let chunk_start = ci * chunk_size;
            // The chunk's kernel block `K` (rows × k), filled row by row and
            // then multiplied by `Z` in ONE call.
            let mut kernel_block = Array2::<f64>::zeros((rows, k));
            for local_i in 0..rows {
                let i = chunk_start + local_i;
                let mut kernel_row = kernel_block.row_mut(local_i);
                // gam#4588: the hybrid row's representative, origin-reduced or
                // with the origin constant, whichever carries the smaller entries
                // over this row's distances; the constraint annihilates either
                // row constant on its own.
                let hybrid_row_keeps_origin = match hybrid_eval.as_ref() {
                    Some(hybrid) if pure_poly_coeff.is_none() => {
                        let (mut r_min, mut r_max) = (f64::INFINITY, 0.0_f64);
                        for j in 0..k {
                            let r = if let Some(scales) = axis_scales.as_deref() {
                                aniso_distance_rows_with_scales(data, i, centers, j, scales)
                            } else {
                                euclidean_distance_rows(data, i, centers, j)
                            };
                            r_min = r_min.min(r);
                            r_max = r_max.max(r);
                        }
                        hybrid.row_keeps_origin(r_min, r_max)?
                    }
                    _ => false,
                };
                for j in 0..k {
                    let r = if let Some(scales) = axis_scales.as_deref() {
                        aniso_distance_rows_with_scales(data, i, centers, j, scales)
                    } else {
                        euclidean_distance_rows(data, i, centers, j)
                    };
                    let raw = if let Some(ref ppc) = pure_poly_coeff {
                        // Pure Duchon: use precomputed coefficient, skip gamma calls.
                        ppc.eval(r)
                    } else if let Some(hybrid) = hybrid_eval.as_ref() {
                        if hybrid_row_keeps_origin {
                            hybrid.value_with_origin(r)?
                        } else {
                            hybrid.value(r)?
                        }
                    } else if let (Some(profile), Some(kind)) =
                        (value_profile.as_ref(), hybrid_kind.as_ref())
                    {
                        profile.eval_or_exact(kind, r)?.0
                    } else {
                        duchon_matern_kernel_general_from_distance(
                            r,
                            length_scale,
                            p_order,
                            duchon_power_to_usize(s_order),
                            d,
                            coeffs.as_ref(),
                        )?
                    };
                    kernel_row[j] = raw * kernel_amp;
                }
            }
            // The kernel block times the identifiability transform,
            // `basis[chunk] = K · Z`, is a matrix product: one GEMM per chunk
            // instead of a scatter-accumulate over `rows · k` rows of `Z`.
            //
            // Written out by hand this is the dominant cost of a wide design:
            // `n · k · kernel_cols` scalar updates through bounds-checked
            // indexing measured ≈ 1 GFLOP/s across the pool on the 6-D
            // isotropic Duchon fit (n = 50 000, k = 100, 8 threads: 19 % of
            // the whole fit's samples sat in this closure's own frame, and the
            // per-κ-trial rebuild grows with `k²`). faer's kernel does the
            // same arithmetic blocked and vectorised. It runs sequentially
            // here because the chunk loop is already the parallel region — the
            // pool is saturated by chunks, not by one product (#2735).
            let mut product = Array2::<f64>::zeros((rows, kernel_cols));
            gam_linalg::faer_ndarray::with_nested_parallel(|| {
                gam_linalg::faer_ndarray::fast_ab_into(&kernel_block, &z, &mut product)
            });
            chunk.slice_mut(s![.., ..kernel_cols]).assign(&product);
            Ok(())
        });
    basis_result?;
    if poly_cols > 0 {
        basis.slice_mut(s![.., kernel_cols..]).assign(&poly_block);
    }
    // Rotate the assembled `K·Z` block by the frozen `V` exactly as
    // `duchon_resolve_radial_chart` rotates its raw basis, so a replay reproduces the
    // cold build's design bit for bit.
    if let Some(v) = radial_reparam {
        basis = transform_leading_columns(basis, v)?;
    }

    Ok(DuchonBasisDesign { basis })
}

/// Generic Duchon builder returning design + penalty list.
pub fn build_duchon_basis(
    data: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
) -> Result<BasisBuildResult, BasisError> {
    let mut workspace = BasisWorkspace::default();
    build_duchon_basiswithworkspace(data, spec, &mut workspace)
}

#[cfg(test)]
mod taylor_degree_tests {
    use super::*;

    /// gam#1604 — the half-integer-ν Matérn block Taylor coefficients. For
    /// |ν| = l + ½ the block has the elementary closed form
    /// `c · r^ν K_ν(κr) = c · √(π/2κ) · e^{−κr} · P(κ,r)` with P a finite
    /// Laurent polynomial, so the exact `r^{2j}` coefficients are clean rationals
    /// (no log term). At κ = 1, d = 1:
    ///   • n = 2 (ν = 3/2): block = ¼ (r + 1) e^{−r}        → [0.25, −0.125, −0.03125]
    ///   • n = 3 (ν = 5/2): block = 1/16 (r² + 3r + 3) e^{−r} → [0.1875, −0.03125, 0.0078125]
    /// The earlier `l = round(2|ν| − 1)` miscount used the K_{5/2} / K_{9/2}
    /// polynomials for these (degree 2|ν|−½, not |ν|), collapsing the j = 0 term
    /// to exactly 0. These references would all fail under that bug.
    #[test]
    fn half_integer_matern_taylor_coeffs_1604() {
        let want_nu_3_2 = [0.25_f64, -0.125, -0.03125];
        let want_nu_5_2 = [0.1875_f64, -0.03125, 0.0078125];
        for (j, &want) in want_nu_3_2.iter().enumerate() {
            let (pure, log) = duchon_matern_block_taylor_r2j(1.0, 2, 1, j);
            assert!(log == 0.0, "no log term for half-integer ν (j={j}): {log}");
            assert!(
                (pure - want).abs() < 1e-13,
                "ν=3/2 r^{{{}}} coeff: got {pure:.15}, want {want}",
                2 * j
            );
        }
        for (j, &want) in want_nu_5_2.iter().enumerate() {
            let (pure, log) = duchon_matern_block_taylor_r2j(1.0, 3, 1, j);
            assert!(log == 0.0, "no log term for half-integer ν (j={j}): {log}");
            assert!(
                (pure - want).abs() < 1e-13,
                "ν=5/2 r^{{{}}} coeff: got {pure:.15}, want {want}",
                2 * j
            );
        }
    }

    /// gam#1604 — the j = 0 Taylor coefficient must equal the r → 0⁺ limit of the
    /// block computed independently via the real Bessel-K value path
    /// (`r^ν K_ν(κr) → 2^{ν−1} Γ(ν) κ^{−ν}` for ν > 0). Sweeps half-integer ν up
    /// to 7/2 and several κ; the regressed code returned 0 for ν ≥ 3/2.
    #[test]
    fn half_integer_matern_taylor_j0_matches_value_limit_1604() {
        let d = 1usize;
        for n in 1..=4usize {
            let nu = n as f64 - 0.5 * d as f64; // ν = n − ½ ∈ {0.5, 1.5, 2.5, 3.5}
            for &kappa in &[0.3_f64, 1.0, 2.0, 7.5] {
                let (pure, _log) = duchon_matern_block_taylor_r2j(kappa, n, d, 0);
                // Independent r→0⁺ limit through the value path.
                let want = duchon_matern_block(0.0, kappa, n, d).expect("r→0 limit");
                let rel = (pure - want).abs() / want.abs().max(1e-300);
                assert!(
                    rel < 1e-12,
                    "ν={nu} κ={kappa}: Taylor j=0 {pure:.15e} vs value limit {want:.15e} (rel {rel:.2e})"
                );
            }
        }
    }
}

#[cfg(test)]
mod end_to_end_1604_tests {
    use super::*;
    use gam_linalg::faer_ndarray::FaerEigh;

    /// gam#1604 — end-to-end: a 1-D hybrid Duchon smooth with power ≥ 2 must
    /// build successfully through the public `build_duchon_basis` path and emit
    /// numerically-PSD penalties. Before the half-integer-ν Taylor-degree fix the
    /// corrupted collision diagonal made the constrained native penalty
    /// indefinite, so the build's PSD guard rejected it outright — the issue's
    /// "any d=1 Duchon smooth with power ≥ 2 currently cannot be fitted".
    #[test]
    fn d1_hybrid_duchon_power_ge_2_builds_psd() {
        // A clustered + spread 1-D sample so center spacing is non-trivial.
        let n = 40usize;
        let mut data = Array2::<f64>::zeros((n, 1));
        for i in 0..n {
            data[[i, 0]] = -1.0 + 2.0 * (i as f64) / (n as f64 - 1.0);
        }
        for &power in &[2.0f64, 3.0] {
            let spec = DuchonBasisSpec {
                center_strategy: CenterStrategy::FarthestPoint { num_centers: 12 },
                periodic: None,
                length_scale: Some(crate::basis::MaternLengthScale::fixed(0.5)),
                power,
                nullspace_order: DuchonNullspaceOrder::Linear,
                identifiability: SpatialIdentifiability::None,
                aniso_log_scales: None,
                operator_penalties: DuchonOperatorPenaltySpec::all_disabled(),
                boundary: OneDimensionalBoundary::Open,
                radial_reparam: None,
            };
            let result = build_duchon_basis(data.view(), &spec).unwrap_or_else(|e| {
                panic!("d=1 hybrid Duchon power={power} build rejected (gam#1604): {e}")
            });
            assert!(
                !result.active_penalties.is_empty(),
                "d=1 hybrid Duchon power={power} produced no penalty"
            );
            for (k, penalty) in result.active_penalties.iter().enumerate() {
                let sym = symmetrize_penalty(&penalty.matrix);
                let (evals, _) =
                    FaerEigh::eigh(&sym, faer::Side::Lower).expect("symmetric eigendecomposition");
                let lam_min = evals.iter().copied().fold(f64::INFINITY, f64::min);
                let lam_max = evals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let tol = 1e-9 * lam_max.abs().max(1.0);
                assert!(
                    lam_min >= -tol,
                    "d=1 hybrid Duchon power={power} penalty[{k}] not PSD: λ_min={lam_min:.6e} (tol={tol:.3e})"
                );
            }
        }
    }
}
