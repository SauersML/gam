use super::*;

/// `α` of a coefficient of the partial fractions of index `m_or_n`, which is a constant times
/// `κ^α`: its derivatives by `ln κ` are `α` and `α²` times itself.
pub(crate) fn duchon_coeff_exponents(p_order: usize, s_order: usize, m_or_n: usize) -> f64 {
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
    /// `q'/r`, and `φ''''(0)/3` at the center.
    pub(crate) t: f64,
    /// `t'`, which is 0 at the center.
    pub(crate) t_r: f64,
    /// `t''`, and `φ⁽⁶⁾(0)/15` at the center.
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

/// The first and second derivative by `ln κ` of `F(r) = κ^a G(κr)`, for the exponent `a`:
/// `aF + rF'` and `a²F + (2a + 1)rF' + r²F''`.
#[inline(always)]
pub(crate) fn scaled_log_kappa_derivatives(
    value: f64,
    radial_first: f64,
    radialsecond: f64,
    exponent: f64,
    r: f64,
) -> (f64, f64) {
    let first = exponent * value + r * radial_first;
    let second = exponent * exponent * value
        + (2.0 * exponent + 1.0) * r * radial_first
        + r * r * radialsecond;
    (first, second)
}

/// The direction of a derivative by the logarithms of the scales.
///
/// The squared distance with scales is `Σ_a exp(2ψ_a) h_a²`. The search moves the `ψ_a` themselves:
/// each one changes the inverse length scale `κ = exp(mean ψ)` and all contrasts
/// `η_a = ψ_a − mean ψ`, by `1/d` and by `δ_ab − 1/d`. All `ψ_a` together, `Global`, change `κ`
/// alone (gam#2735).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DuchonPsiDirection {
    /// `ψ = log κ`. Every contrast is constant along this direction.
    Global,
    /// The raw per-axis coordinate `ψ_a`.
    Axis(usize),
}

/// The first derivative by `ψ_a` and the second by `ψ_a` twice of `F(r) = κ^E G(κr)`.
///
/// With the share `σ_a` of the axis in the squared distance ([`duchon_axis_shares`]), `A = rF'`,
/// `B = r²F'' − rF'` and `c = E/d`:
///
/// ```text
/// ∂F/∂ψ_a       = cF + Aσ_a
/// ∂²F/∂ψ_a∂ψ_b  = Bσ_aσ_b + cA(σ_a + σ_b) + 2Aσ_a δ_ab + c²F
/// ```
///
/// Nothing is divided by `r`, so both are finite at a center. The sums over all axes are the
/// derivatives of [`scaled_log_kappa_derivatives`], because the `σ_a` sum to 1.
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

/// The first and second derivative of a function of the distance along `direction`.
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

/// The share `σ_a` of each axis in the squared distance, from its parts. At distance 0, where the
/// derivatives have no use for it, every axis has `1/d`, so that the shares still sum to 1.
#[inline(always)]
pub(crate) fn duchon_axis_shares(components: &[f64], r: f64) -> Vec<f64> {
    let d = components.len().max(1);
    let r2 = r * r;
    if !(r2 > 0.0) || !r2.is_finite() {
        return vec![1.0 / d as f64; components.len()];
    }
    components.iter().map(|&s| s / r2).collect()
}

/// The frame `Z·V` of the kernel columns in which every derivative by the scales is taken.
///
/// A fit works out the rotation `V` ([`DuchonKernel::rotation`]) once and then moves the scales
/// with `V` held. A spec without `V` would get another one at every scale, and derivatives in the
/// frame `Z` belong to none of those matrices: their shapes fit, their numbers are finite, and they
/// were wrong by factors from 10 to 290 (#2638). So such a spec is refused.
pub(crate) fn duchon_frozen_radial_chart(
    z_kernel: Array2<f64>,
    spec: &DuchonBasisSpec,
    site: &str,
) -> Result<Array2<f64>, BasisError> {
    let Some(v) = spec.radial_reparam.as_ref() else {
        if z_kernel.ncols() == 0 {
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

    /// A smooth of one covariate with a length scale and a power of 2 or more can be fitted, and
    /// its penalties are not negative. The kernel's value at its center was once wrong for these,
    /// and the build refused every one of them (gam#1604).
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
