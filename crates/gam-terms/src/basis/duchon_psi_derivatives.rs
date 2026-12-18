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

impl DuchonRadialJets {
    pub(crate) fn is_finite(&self) -> bool {
        let Self { phi, phi_r, phi_rr, q, q_r, q_rr, lap, lap_r, lap_rr, t, t_r, t_rr } = *self;
        [phi, phi_r, phi_rr, q, q_r, q_rr, lap, lap_r, lap_rr, t, t_r, t_rr]
            .iter()
            .all(|value| value.is_finite())
    }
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

/// Generic Duchon builder returning design + penalty list.
pub fn build_duchon_basis(
    data: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
) -> Result<BasisBuildResult, BasisError> {
    let mut workspace = BasisWorkspace::default();
    build_duchon_basiswithworkspace(data, spec, &mut workspace)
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

/// The derivatives of a Duchon design by its length scale, or with `per_axis` by the scale of every
/// axis. The polynomials and the frames of the columns do not move with either.
fn duchon_design_psi_derivatives(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
    per_axis: bool,
    identifiability_transform: Option<&Array2<f64>>,
    workspace: &mut BasisWorkspace,
) -> Result<ImplicitDesignPsiDerivative, BasisError> {
    let (kernel, blended) = DuchonKernel::in_search(centers, spec)?;
    let z = duchon_frozen_radial_chart(
        kernel_constraint_nullspace(centers, spec.nullspace_order, &mut workspace.cache)?,
        spec,
        "design",
    )?;
    let polynomials = spec.nullspace_order.polynomials(data.ncols());
    let columns = z.ncols() + polynomials;
    if let Some(transform) = identifiability_transform
        && columns != transform.nrows()
    {
        crate::bail_dim_basis!(
            "Duchon identifiability transform mismatch in design derivatives: local \
             cols={columns}, transform rows={}",
            transform.nrows()
        );
    }
    build_design_psi_derivatives(
        data,
        centers,
        spec.aniso_log_scales.as_deref(),
        per_axis,
        Some(z),
        identifiability_transform.cloned(),
        polynomials,
        &RadialScalarKind::Duchon(blended),
        kernel.chart,
    )
}

/// The derivatives of a Duchon spline with a length scale by the scale of every axis (gam#2735).
///
/// The penalties have no mixed derivatives here: the search takes those of the design alone, as for
/// a Matérn smooth. A spec without these derivatives (`duchon_spec_supports_axis_psi`) is refused.
pub fn build_duchon_basis_log_kappa_aniso_derivatives(
    data: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
    centers: ArrayView2<'_, f64>,
    identifiability_transform: Option<&Array2<f64>>,
    workspace: &mut BasisWorkspace,
) -> Result<AnisoBasisPsiDerivatives, BasisError> {
    let dim = data.ncols();
    if !duchon_spec_supports_axis_psi(spec, dim) {
        crate::bail_invalid_basis!(
            "Duchon per-axis ψ derivatives requested for a spec whose per-axis surface is not \
             derived (dim={dim}, length_scale={:?}, periodic={}, power={})",
            spec.length_scale,
            spec.periodic.is_some(),
            spec.power
        );
    }
    let design = duchon_design_psi_derivatives(
        data,
        centers,
        spec,
        true,
        identifiability_transform,
        workspace,
    )?;
    let directions: Vec<DuchonPsiDirection> = (0..dim).map(DuchonPsiDirection::Axis).collect();
    let penalties = build_duchon_native_penalty_psi_derivatives_in_directions(
        centers,
        spec,
        identifiability_transform,
        workspace,
        &directions,
    )?;
    let as_derivatives = |penalties: Vec<Array2<f64>>| -> Vec<PenaltyPsiDerivative> {
        penalties.into_iter().map(PenaltyPsiDerivative::from).collect()
    };
    let (penalties_first, penalties_second_diag) = penalties
        .into_iter()
        .map(|axis| (as_derivatives(axis.1), as_derivatives(axis.2)))
        .unzip();
    Ok(AnisoBasisPsiDerivatives {
        design_first: Vec::new(),
        design_second_diag: Vec::new(),
        penalties_first,
        penalties_second_diag,
        penalties_cross_pairs: Vec::new(),
        penalties_cross_provider: None,
        implicit_operator: Some(design),
    })
}

/// The derivatives of a Duchon spline by the logarithm of its inverse length scale.
pub fn build_duchon_basis_log_kappa_derivatives(
    data: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
    centers: ArrayView2<'_, f64>,
    identifiability_transform: Option<&Array2<f64>>,
    workspace: &mut BasisWorkspace,
) -> Result<BasisPsiDerivativeBundle, BasisError> {
    let design = duchon_design_psi_derivatives(
        data,
        centers,
        spec,
        false,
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
        design,
        penalties.1.into_iter().map(PenaltyPsiDerivative::from).collect(),
        penalties.2.into_iter().map(PenaltyPsiDerivative::from).collect(),
    ))
}
