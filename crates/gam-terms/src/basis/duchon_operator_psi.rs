//! The derivatives of the mass, tension and stiffness penalties of a Duchon spline in its length
//! scale.

use super::*;

pub(crate) struct DuchonRawPenaltyPsiDerivativeBlocks {
    pub(crate) d0: Array2<f64>,
    pub(crate) d1: Array2<f64>,
    pub(crate) d2: Array2<f64>,
    pub(crate) d0_psi: Array2<f64>,
    pub(crate) d1_psi: Array2<f64>,
    pub(crate) d2_psi: Array2<f64>,
    pub(crate) d0_psi_psi: Array2<f64>,
    pub(crate) d1_psi_psi: Array2<f64>,
    pub(crate) d2_psi_psi: Array2<f64>,
}

impl DuchonRawPenaltyPsiDerivativeBlocks {
    pub(crate) fn zeros(p: usize, d: usize, cols: usize) -> Self {
        Self {
            d0: Array2::<f64>::zeros((p, cols)),
            d1: Array2::<f64>::zeros((p * d, cols)),
            d2: Array2::<f64>::zeros((p * d * d, cols)),
            d0_psi: Array2::<f64>::zeros((p, cols)),
            d1_psi: Array2::<f64>::zeros((p * d, cols)),
            d2_psi: Array2::<f64>::zeros((p * d * d, cols)),
            d0_psi_psi: Array2::<f64>::zeros((p, cols)),
            d1_psi_psi: Array2::<f64>::zeros((p * d, cols)),
            d2_psi_psi: Array2::<f64>::zeros((p * d * d, cols)),
        }
    }

    pub(crate) fn add_assign(&mut self, rhs: &Self) {
        self.d0 += &rhs.d0;
        self.d1 += &rhs.d1;
        self.d2 += &rhs.d2;
        self.d0_psi += &rhs.d0_psi;
        self.d1_psi += &rhs.d1_psi;
        self.d2_psi += &rhs.d2_psi;
        self.d0_psi_psi += &rhs.d0_psi_psi;
        self.d1_psi_psi += &rhs.d1_psi_psi;
        self.d2_psi_psi += &rhs.d2_psi_psi;
    }
}

pub fn build_duchon_operator_penalty_psi_derivatives(
    collocation_points: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
    identifiability_transform: Option<&Array2<f64>>,
    workspace: &mut BasisWorkspace,
) -> Result<(Vec<PenaltySource>, Vec<Array2<f64>>, Vec<Array2<f64>>), BasisError> {
    let mut per_direction = build_duchon_operator_penalty_psi_derivatives_in_directions(
        collocation_points,
        centers,
        spec,
        identifiability_transform,
        workspace,
        &[DuchonPsiDirection::Global],
    )?;
    Ok(per_direction.remove(0))
}

/// The operator-collocation penalty ψ-derivatives, one bundle per requested
/// [`DuchonPsiDirection`] — and the per-axis bundles are the isotropic one
/// scaled, because the operator penalties DO NOT DEPEND ON η (gam#2735).
///
/// That is a property of the value side, stated in
/// `duchon_operator_penalty_candidates`' own doc: *"The operators use the
/// ISOTROPIC metric (`aniso = None`) … Keeping these low-order stabilizers
/// isotropic makes their `η`-gradient identically zero, so the REML anisotropy
/// optimization stays consistent without per-axis operator derivatives."* The
/// anisotropy lives entirely in the curvature (`Primary`) RKHS Gram, which is
/// the native half.
///
/// So with `κ = exp(mean ψ)` and `∂η_b/∂ψ_a` contributing nothing,
///
/// ```text
///     ∂S/∂ψ_a = (1/d) ∂S/∂log κ          ∂²S/∂ψ_a² = (1/d²) ∂²S/∂log κ²
/// ```
///
/// and `Σ_a ∂S/∂ψ_a = ∂S/∂log κ` still holds. Normalization does not disturb
/// this: the normalized first derivative is linear in the raw first and the
/// normalized second is (first-order linear in the raw second, quadratic in the
/// raw first), so the same `(1/d, 1/d²)` scaling passes through it exactly.
pub(crate) fn build_duchon_operator_penalty_psi_derivatives_in_directions(
    collocation_points: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
    identifiability_transform: Option<&Array2<f64>>,
    workspace: &mut BasisWorkspace,
    directions: &[DuchonPsiDirection],
) -> Result<Vec<(Vec<PenaltySource>, Vec<Array2<f64>>, Vec<Array2<f64>>)>, BasisError> {
    let length_scale = spec.hybrid_length_scale()?.ok_or_else(|| {
        BasisError::InvalidInput(
            "exact Duchon log-kappa derivatives require hybrid Duchon with length_scale"
                .to_string(),
        )
    })?;
    let p_order = duchon_p_from_nullspace_order(spec.nullspace_order);
    let s_order = spec.hybrid_s_order()?;
    let dim = centers.ncols();
    let two_pps = 2.0 * (p_order as f64 + spec.power);
    let mut effective_operator_penalties = spec.operator_penalties.clone();
    if two_pps <= dim as f64 + 1.0 {
        effective_operator_penalties.tension = OperatorPenaltySpec::Disabled;
    }
    if two_pps <= dim as f64 + 2.0 {
        effective_operator_penalties.stiffness = OperatorPenaltySpec::Disabled;
    }
    let max_derivative_order =
        duchon_max_active_operator_derivative_order(&effective_operator_penalties);
    if max_derivative_order == 0
        && !matches!(
            effective_operator_penalties.mass,
            OperatorPenaltySpec::Active { .. }
        )
    {
        return Ok(directions
            .iter()
            .map(|_| (Vec::new(), Vec::new(), Vec::new()))
            .collect());
    }
    validate_duchon_collocation_orders(
        Some(length_scale),
        p_order,
        s_order as f64,
        dim,
        max_derivative_order,
    )?;
    // Hybrid Matérn partial-fraction expansion requires integer s; the
    // assertion fires here rather than at the spec layer so the
    // scale-free path stays fractional-clean.
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, 1.0 / length_scale);
    // gam#979: the forward operator quadratures carry the kernel chart
    // amplitude `α` (`build_duchon_collocation_operator_matriceswithworkspace`),
    // computed with the same isotropic metric the operators use. A normalized
    // penalty is invariant under any positive scalar function of ψ, so `α`
    // enters these jets as a CONSTANT: it sets the scale the normalization
    // sees, not the derivative. Without it the raw Grams of the benchmark's
    // 16-D power-9 kernel sat near 1e-30, the normalization's absolute floor
    // returned zero ψ-jets, and the analytic κ-gradient silently dropped the
    // mass and tension penalties — measured as `|∂S̃/∂ψ| = 0` against central
    // differences of 0.73 and 0.87 (`duchon_hybrid_psi_components_*_16d`).
    let kernel_chart = duchon_kernel_chart(
        centers,
        Some(length_scale),
        p_order,
        s_order,
        dim,
        None,
        Some(&coeffs),
        None,
    );
    let kernel_amplification = kernel_chart.amplification;
    let amp2 = kernel_amplification * kernel_amplification;
    // The amplitude multiplies the KERNEL block only. With a polynomial block
    // whose centered columns are non-zero (`Linear` and above) the quadrature
    // Gram `[α·K·Z | P]ᵀ[α·K·Z | P]` is not a uniform multiple of a
    // ψ-independent matrix, so normalization does not remove `α(ψ)`'s own
    // motion and the kernel block's jets must carry the chart's log-jets
    // `L = ∂ln α/∂ψ`, `Λ = ∂²ln α/∂ψ²` exactly as the design operator does:
    // `(αK)_ψ = α(K_ψ + L K)`, `(αK)_ψψ = α(K_ψψ + 2L K_ψ + (Λ + L²) K)`.
    // (Constant-only null space: the centered constant column is zero, the
    // Gram IS a uniform multiple, and `L`, `Λ` drop out — measured at 16-D
    // order 0 as a 1e-6 match with and without them; at 16-D `Linear` the
    // mass jet was 7× off without them.)
    let (chart_first, chart_second) = design_chart_jets(
        kernel_chart.design_chart(),
        centers,
        None,
        &RadialScalarKind::Duchon {
            length_scale,
            p_order,
            s_order,
            dim,
            coeffs: coeffs.clone(),
        },
        false,
        duchon_scaling_exponent(p_order, s_order, dim),
    )?;
    let (chart_first, chart_second) = (chart_first[0], chart_second[[0, 0]]);
    // #1355: assemble the operator-penalty ψ-derivatives in the SAME rotated
    // radial basis (`K·Z·V`) the forward build's operator collocation matrices
    // use (`duchon_operator_penalty_candidates` threads `radial_reparam` into
    // `build_duchon_collocation_operator_matriceswithworkspace`). Differentiating the
    // operator Gram in the raw `Z` frame while the REML cost is built in the
    // `Z·V` frame is a design↔penalty desync that puts the analytic
    // mass/tension log-κ gradient orders of magnitude off a central difference
    // of the rebuilt penalty.
    let z_kernel = duchon_frozen_radial_chart(
        kernel_constraint_nullspace(centers, spec.nullspace_order, &mut workspace.cache)?,
        spec,
        "operator penalty",
    )?;
    let n_basis = centers.nrows();
    if collocation_points.ncols() != dim {
        crate::bail_dim_basis!(
            "Duchon psi-derivative collocation dim {} != centers dim {dim}",
            collocation_points.ncols()
        );
    }
    let p_colloc = collocation_points.nrows();
    let d = dim;
    let kernel_cols = z_kernel.ncols();

    // gam#2735 — the METRIC here is isotropic, because the value is.
    //
    // `duchon_operator_penalty_candidates` builds its collocation operators with
    // `aniso = None` on purpose: the anisotropy lives entirely in the curvature
    // (`Primary`) RKHS Gram, and keeping these low-order stabilizers isotropic
    // is what makes their η-gradient identically zero. This routine used to read
    // `spec.aniso_log_scales` and differentiate an anisotropic operator penalty
    // the design never ships — a value/derivative desync on every `scale_dims`
    // Duchon, which is exactly the configuration whose geometry the outer loop
    // is supposed to be learning.
    let per_axis_relevance = match spec.aniso_log_scales.as_deref() {
        Some(eta) if eta.len() != d => {
            crate::bail_dim_basis!(
                "Duchon anisotropy dimension mismatch: got {}, expected {d}",
                eta.len()
            );
        }
        Some(_) => true,
        None => false,
    };
    let aniso: Option<&[f64]> = None;
    let metric_weights: Option<Vec<f64>> = None;
    // Only assemble derivative-order blocks that the *enabled* operator
    // penalties actually consume. `max_derivative_order` is computed from
    // `effective_operator_penalties`, which has tension/stiffness already
    // disabled when the kernel is too rough to admit them (the
    // `two_pps <= dim + k` guards above). Computing higher-order blocks
    // anyway is not just wasted work — the d2 collision branch calls
    // `duchonphi_rr_collision_psi_triplet`, which requires
    // `2(p+s) > dim + 2` and aborts the whole fit when the upstream
    // auto-disable has correctly recognized the boundary case. Gating the
    // accumulators here keeps the contract between the operator-spec
    // validator and the per-pair worker consistent.
    let need_d1 = max_derivative_order >= 1;
    let need_d2 = max_derivative_order >= 2;
    let chunk_count = rayon::current_num_threads().max(1);
    let chunk_size = p_colloc.div_ceil(chunk_count).max(1);
    let chunks: Vec<(usize, usize)> = (0..p_colloc)
        .step_by(chunk_size)
        .map(|start| (start, (start + chunk_size).min(p_colloc)))
        .collect();
    let partial_blocks = chunks
        .into_par_iter()
        .map(
            |(start, end)| -> Result<DuchonRawPenaltyPsiDerivativeBlocks, BasisError> {
                let mut local =
                    DuchonRawPenaltyPsiDerivativeBlocks::zeros(p_colloc, d, kernel_cols);
                for i in start..end {
                    for j in 0..n_basis {
                        let r = if let Some(eta) = aniso {
                            let row_i: Vec<f64> =
                                (0..d).map(|a| collocation_points[[i, a]]).collect();
                            let row_j: Vec<f64> = (0..d).map(|a| centers[[j, a]]).collect();
                            let (r, _) = aniso_distance_and_components(&row_i, &row_j, eta);
                            r
                        } else {
                            stable_euclidean_norm(
                                (0..d)
                                    .map(|axis| collocation_points[[i, axis]] - centers[[j, axis]]),
                            )
                        };
                        let core = duchon_radial_core_value_jet(
                            r,
                            length_scale,
                            p_order,
                            s_order,
                            d,
                            &coeffs,
                        )?;
                        let (phi_psi, phi_psi_psi) = scaled_log_kappa_derivatives(
                            core.value,
                            core.first,
                            core.second,
                            core.exponent,
                            r,
                        );
                        for col in 0..kernel_cols {
                            let z_jc = z_kernel[[j, col]];
                            local.d0[[i, col]] += core.value * z_jc;
                            local.d0_psi[[i, col]] += phi_psi * z_jc;
                            local.d0_psi_psi[[i, col]] += phi_psi_psi * z_jc;
                        }
                        if !need_d1 && !need_d2 {
                            continue;
                        }
                        // The pointwise radial chain here and the collision
                        // limit in the `else` arm are the two branches of ONE
                        // function: the chain is the kernel at a separation, the
                        // limit is its exact value at no separation. A pair is at
                        // the collision exactly when the collocation point IS the
                        // centre, which is `r == 0` — `r` is a norm of coordinate
                        // differences and vanishes only when every difference
                        // does. Any positive `r` is a real separation with a
                        // nonzero first derivative, so routing it to the
                        // zero-separation limit drops a contribution that exists.
                        if r > 0.0 {
                            let jets =
                                duchon_radial_jets(r, length_scale, p_order, s_order, d, &coeffs)?;
                            let q = jets.q;
                            let (q_psi, q_psi_psi) =
                                duchon_q_psi_triplet_from_jets(&jets, p_order, s_order, d, r);
                            let t_exponent = duchon_scaling_exponent(p_order, s_order, d) + 4.0;
                            let (t_psi, t_psi_psi) = scaled_log_kappa_derivatives(
                                jets.t, jets.t_r, jets.t_rr, t_exponent, r,
                            );
                            if need_d1 {
                                for axis in 0..d {
                                    let delta = collocation_points[[i, axis]] - centers[[j, axis]];
                                    let axis_scale = metric_weights
                                        .as_ref()
                                        .map(|weights| weights[axis])
                                        .unwrap_or(1.0);
                                    let row = i * d + axis;
                                    for col in 0..kernel_cols {
                                        let z_jc = z_kernel[[j, col]];
                                        local.d1[[row, col]] += q * axis_scale * delta * z_jc;
                                        local.d1_psi[[row, col]] +=
                                            q_psi * axis_scale * delta * z_jc;
                                        local.d1_psi_psi[[row, col]] +=
                                            q_psi_psi * axis_scale * delta * z_jc;
                                    }
                                }
                            }
                            if need_d2 {
                                for col in 0..kernel_cols {
                                    let z_jc = z_kernel[[j, col]];
                                    for axis_b in 0..d {
                                        let h_b =
                                            collocation_points[[i, axis_b]] - centers[[j, axis_b]];
                                        let w_b = metric_weights
                                            .as_ref()
                                            .map(|weights| weights[axis_b])
                                            .unwrap_or(1.0);
                                        for axis_c in 0..d {
                                            let h_c = collocation_points[[i, axis_c]]
                                                - centers[[j, axis_c]];
                                            let w_c = metric_weights
                                                .as_ref()
                                                .map(|weights| weights[axis_c])
                                                .unwrap_or(1.0);
                                            let row = (i * d + axis_b) * d + axis_c;
                                            local.d2[[row, col]] += hessian_operator_entry(
                                                q, jets.t, h_b, h_c, w_b, w_c, axis_b, axis_c,
                                            ) * z_jc;
                                            local.d2_psi[[row, col]] += hessian_operator_entry(
                                                q_psi, t_psi, h_b, h_c, w_b, w_c, axis_b, axis_c,
                                            ) * z_jc;
                                            local.d2_psi_psi[[row, col]] += hessian_operator_entry(
                                                q_psi_psi, t_psi_psi, h_b, h_c, w_b, w_c, axis_b,
                                                axis_c,
                                            ) * z_jc;
                                        }
                                    }
                                }
                            }
                        } else if need_d2 {
                            let (phi_rr, phi_rr_psi, phi_rr_psi_psi) =
                                duchonphi_rr_collision_psi_triplet(
                                    length_scale,
                                    p_order,
                                    s_order,
                                    d,
                                    &coeffs,
                                )?;
                            for col in 0..kernel_cols {
                                let z_jc = z_kernel[[j, col]];
                                for axis in 0..d {
                                    let w_axis = metric_weights
                                        .as_ref()
                                        .map(|weights| weights[axis])
                                        .unwrap_or(1.0);
                                    let row = (i * d + axis) * d + axis;
                                    local.d2[[row, col]] += w_axis * phi_rr * z_jc;
                                    local.d2_psi[[row, col]] += w_axis * phi_rr_psi * z_jc;
                                    local.d2_psi_psi[[row, col]] += w_axis * phi_rr_psi_psi * z_jc;
                                }
                            }
                        }
                    }
                }
                Ok(local)
            },
        )
        .collect::<Result<Vec<_>, BasisError>>()?;
    let mut raw = DuchonRawPenaltyPsiDerivativeBlocks::zeros(p_colloc, d, kernel_cols);
    for partial in &partial_blocks {
        raw.add_assign(partial);
    }
    // Chart the kernel-only raw blocks (second jet first: it reads the
    // un-charted first jet and value; then the first jet reads the value).
    for (value, first, second) in [
        (&mut raw.d0, &mut raw.d0_psi, &mut raw.d0_psi_psi),
        (&mut raw.d1, &mut raw.d1_psi, &mut raw.d1_psi_psi),
        (&mut raw.d2, &mut raw.d2_psi, &mut raw.d2_psi_psi),
    ] {
        let curvature = chart_second + chart_first * chart_first;
        ndarray::Zip::from(second.view_mut())
            .and(first.view())
            .and(value.view())
            .for_each(|s2, &s1, &s0| {
                *s2 = kernel_amplification * (*s2 + 2.0 * chart_first * s1 + curvature * s0);
            });
        ndarray::Zip::from(first.view_mut())
            .and(value.view())
            .for_each(|s1, &s0| *s1 = kernel_amplification * (*s1 + chart_first * s0));
        value.mapv_inplace(|v| v * kernel_amplification);
    }
    let d0_raw = raw.d0;
    let d1_raw = raw.d1;
    let d2_raw = raw.d2;
    let d0_raw_psi = raw.d0_psi;
    let d1_raw_psi = raw.d1_psi;
    let d2_raw_psi = raw.d2_psi;
    let d0_raw_psi_psi = raw.d0_psi_psi;
    let d1_raw_psi_psi = raw.d1_psi_psi;
    let d2_raw_psi_psi = raw.d2_psi_psi;

    let poly = polynomial_block_from_order(centers, spec.nullspace_order);
    let kernel_cols = d0_raw.ncols();
    let poly_cols = poly.ncols();
    let total_cols = kernel_cols + poly_cols;
    let mut d0 = Array2::<f64>::zeros((p_colloc, total_cols));
    let mut d1 = Array2::<f64>::zeros((p_colloc * d, total_cols));
    let mut d2 = Array2::<f64>::zeros((p_colloc * d * d, total_cols));
    let mut d0_psi = Array2::<f64>::zeros((p_colloc, total_cols));
    let mut d1_psi = Array2::<f64>::zeros((p_colloc * d, total_cols));
    let mut d2_psi = Array2::<f64>::zeros((p_colloc * d * d, total_cols));
    let mut d0_psi_psi = Array2::<f64>::zeros((p_colloc, total_cols));
    let mut d1_psi_psi = Array2::<f64>::zeros((p_colloc * d, total_cols));
    let mut d2_psi_psi = Array2::<f64>::zeros((p_colloc * d * d, total_cols));
    d0.slice_mut(s![.., 0..kernel_cols]).assign(&d0_raw);
    d1.slice_mut(s![.., 0..kernel_cols]).assign(&d1_raw);
    d2.slice_mut(s![.., 0..kernel_cols]).assign(&d2_raw);
    // Fill the polynomial null-space columns of the operator design exactly as the
    // value-side `build_duchon_collocation_operator_matriceswithworkspace` does: the monomial
    // value (D0), gradient (D1), and Hessian (D2) evaluated at the collocation
    // sites. The operator penalties (mass `Σ(f−f̄)²`, tension `Σ‖∇f‖²`, stiffness
    // `Σ‖∇²f‖²`) penalize the WHOLE function, whose polynomial trend block is part
    // of the collocation Gram `S = DᵀD` — leaving these columns at zero silently
    // dropped the trend block from the derivative-side penalty. The polynomial
    // block is κ-independent, so its ψ-derivative columns stay zero; but its
    // presence in `D` (not `D_ψ`) is precisely the kernel↔trend cross term
    // `D_ψᵀ P + Pᵀ D_ψ` that the analytic `S_ψ = D_ψᵀ D + Dᵀ D_ψ` was missing.
    // Without it the analytic operator-penalty log-κ gradient disagreed with a
    // central finite difference of the rebuilt penalty (the native Primary Gram
    // was correct because it genuinely leaves the polynomial null space
    // unpenalized).
    if poly_cols > 0 {
        d0.slice_mut(s![.., kernel_cols..total_cols])
            .assign(&polynomial_block_from_order(
                collocation_points,
                spec.nullspace_order,
            ));
        if need_d1 {
            d1.slice_mut(s![.., kernel_cols..total_cols])
                .assign(&polynomial_derivative_block(
                    collocation_points,
                    spec.nullspace_order,
                    1,
                ));
        }
        if need_d2 {
            d2.slice_mut(s![.., kernel_cols..total_cols])
                .assign(&polynomial_derivative_block(
                    collocation_points,
                    spec.nullspace_order,
                    2,
                ));
        }
    }
    d0_psi.slice_mut(s![.., 0..kernel_cols]).assign(&d0_raw_psi);
    d1_psi.slice_mut(s![.., 0..kernel_cols]).assign(&d1_raw_psi);
    d2_psi.slice_mut(s![.., 0..kernel_cols]).assign(&d2_raw_psi);
    d0_psi_psi
        .slice_mut(s![.., 0..kernel_cols])
        .assign(&d0_raw_psi_psi);
    d1_psi_psi
        .slice_mut(s![.., 0..kernel_cols])
        .assign(&d1_raw_psi_psi);
    d2_psi_psi
        .slice_mut(s![.., 0..kernel_cols])
        .assign(&d2_raw_psi_psi);
    // The polynomial block is the Duchon nullspace. Keep it in the total
    // coordinate system so identifiability transforms line up, but leave its
    // operator columns and psi-derivatives at zero so it remains unpenalized.

    let coefficient_gauge =
        identifiability_transform.map(|z| gam_problem::Gauge::from_block_transforms(&[z.clone()]));
    let project = |mat: Array2<f64>| {
        if let Some(gauge) = coefficient_gauge.as_ref() {
            gauge.restrict_design(&mat)
        } else {
            mat
        }
    };
    let d0 = project(d0);
    let d1 = project(d1);
    let d2 = project(d2);
    let d0_psi = project(d0_psi);
    let d1_psi = project(d1_psi);
    let d2_psi = project(d2_psi);
    let d0_psi_psi = project(d0_psi_psi);
    let d1_psi_psi = project(d1_psi_psi);
    let d2_psi_psi = project(d2_psi_psi);

    // gam#2735 — build, normalize and PSD-check ONLY the operator blocks the
    // effective spec keeps, as the value's closed-form candidates do: each block
    // is assembled inside its own `OperatorPenaltySpec::Active` arm there. This
    // builder used to assemble mass, tension and stiffness unconditionally and
    // discard the disabled ones only after `try_from_dense_psd` had judged them,
    // so a refusal raised by a block the design never carries refused the whole
    // ψ rebuild. At `2(p+s) = d+2` stiffness is disabled while its closed-form
    // q=2 predicate still converges; on the `large_scale_reml_stress` κ phase
    // that block was materially indefinite at a trial ψ the value realized
    // cleanly (minimum eigenvalue −3.219e-3 against tolerance
    // 1.779e-8), and every such refusal halved the outer line search. Pushing
    // each survivor together with its derivatives also makes `original_index`
    // the derivative map by construction, not by the disabled block sitting last.
    let mass_active = matches!(
        effective_operator_penalties.mass,
        OperatorPenaltySpec::Active { .. }
    );
    let tension_active = matches!(
        effective_operator_penalties.tension,
        OperatorPenaltySpec::Active { .. }
    );
    let stiffness_active = matches!(
        effective_operator_penalties.stiffness,
        OperatorPenaltySpec::Active { .. }
    );

    // Match the value-side Duchon penalty exactly. q=0 mass remains the
    // collocation Gram; q∈{1,2} uses the continuous closed-form Lebesgue
    // penalty wherever `DuchonPairKernel` admits the order. Polynomial columns
    // are zero-padded in the closed-form block because they are the unpenalized
    // Duchon nullspace. That block takes the same isotropic metric `aniso` as
    // the collocation operators above, because the value does: `DuchonPairKernel`
    // knows no other. Differentiating it at the spec's η instead
    // differentiated a block the design never carries (gam#2735).
    let kappa = duchon_inverse_length_scale(length_scale, "sphere Duchon operator penalty")?;

    // gam#2735 — MIRROR THE VALUE'S TENSION SPLIT.
    //
    // When `scale_dims` is on and tension is a collocation-valid active order,
    // `duchon_operator_penalty_candidates` REPLACES the single isotropic
    // gradient penalty `Σ‖∇f‖²` with `dim` per-axis penalties `Σ(∂f/∂x_a)²`,
    // one `PenaltySource::OperatorRelevance { axis }` each. This builder emitted
    // a single `OperatorTension` block regardless, so on every `scale_dims`
    // Duchon the realized design carried `2 + dim` operator penalties while the
    // derivative carried 3 — and the consumer zips them POSITIONALLY, so the
    // tension ψ-derivative was being attributed to `OperatorRelevance { 0 }` and
    // the remaining `dim − 1` relevance blocks were left with no ψ-derivative at
    // all. Splitting here is what makes that zip mean what it says.
    //
    // `D1` rows are indexed `collocation_i · dim + axis`, so axis `a` owns the
    // strided row set `a, a+dim, a+2·dim, …` — the same slice the value uses.
    let split_tension = per_axis_relevance && tension_active;
    let mut candidates = Vec::new();
    let mut first_derivs = Vec::new();
    let mut second_derivs = Vec::new();
    if mass_active {
        let (s0, s0_psi, s0_psi_psi) =
            centered_operator_gram_and_psi_derivatives(&d0, &d0_psi, &d0_psi_psi);
        let (s0_norm, s0_norm_psi, s0_norm_psi_psi, c0) =
            normalize_penaltywith_psi_derivatives(&s0, &s0_psi, &s0_psi_psi);
        candidates.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                s0_norm,
                "spherical operator mass penalty",
            )?,
            source: PenaltySource::OperatorMass,
            normalization_scale: c0,
        });
        first_derivs.push(s0_norm_psi);
        second_derivs.push(s0_norm_psi_psi);
    }
    if split_tension {
        for axis in 0..d {
            let stride = ndarray::s![axis..; d, ..];
            let (relevance, relevance_psi, relevance_psi_psi) =
                gram_and_psi_derivatives_from_operator(
                    &d1.slice(stride).to_owned(),
                    &d1_psi.slice(stride).to_owned(),
                    &d1_psi_psi.slice(stride).to_owned(),
                );
            let (norm, norm_psi, norm_psi_psi, scale) = normalize_penaltywith_psi_derivatives(
                &relevance,
                &relevance_psi,
                &relevance_psi_psi,
            );
            candidates.push(PenaltyCandidate {
                matrix: ConstructiveQuadratic::try_from_dense_psd(
                    norm,
                    "Duchon operator per-axis relevance penalty",
                )?,
                source: PenaltySource::OperatorRelevance { axis },
                normalization_scale: scale,
            });
            first_derivs.push(norm_psi);
            second_derivs.push(norm_psi_psi);
        }
    } else if tension_active {
        let (s1, s1_psi, s1_psi_psi) =
            match DuchonPairKernel::new(1, d, p_order, s_order, kappa) {
                Some(kernel) => kernel
                    .penalties::<3>(centers, &z_kernel, poly_cols, identifiability_transform)
                    .map(|block| amp2 * block)
                    .into(),
                None => gram_and_psi_derivatives_from_operator(&d1, &d1_psi, &d1_psi_psi),
            };
        let (s1_norm, s1_norm_psi, s1_norm_psi_psi, c1) =
            normalize_penaltywith_psi_derivatives(&s1, &s1_psi, &s1_psi_psi);
        candidates.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                s1_norm,
                "spherical operator tension penalty",
            )?,
            source: PenaltySource::OperatorTension,
            normalization_scale: c1,
        });
        first_derivs.push(s1_norm_psi);
        second_derivs.push(s1_norm_psi_psi);
    }
    if stiffness_active {
        let (s2, s2_psi, s2_psi_psi) =
            match DuchonPairKernel::new(2, d, p_order, s_order, kappa) {
                Some(kernel) => kernel
                    .penalties::<3>(centers, &z_kernel, poly_cols, identifiability_transform)
                    .map(|block| amp2 * block)
                    .into(),
                None => gram_and_psi_derivatives_from_operator(&d2, &d2_psi, &d2_psi_psi),
            };
        let (s2_norm, s2_norm_psi, s2_norm_psi_psi, c2) =
            normalize_penaltywith_psi_derivatives(&s2, &s2_psi, &s2_psi_psi);
        candidates.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                s2_norm,
                "spherical operator stiffness penalty",
            )?,
            source: PenaltySource::OperatorStiffness,
            normalization_scale: c2,
        });
        first_derivs.push(s2_norm_psi);
        second_derivs.push(s2_norm_psi_psi);
    }

    let candidates = operator_penalty_candidates_from_derivative_candidates(
        candidates,
        &effective_operator_penalties,
    );

    let filtered = filter_penalty_candidates(candidates)?;
    let active_sources = filtered
        .active
        .iter()
        .map(|penalty| penalty.info.source.clone())
        .collect::<Vec<_>>();
    // Select by `original_index`, not by SOURCE. `active_operator_penalty_derivatives`
    // maps mass/tension/stiffness onto three fixed slots, which cannot express the
    // per-axis relevance split — and a source-keyed lookup would have to invent an
    // ordering for `dim` blocks that share a discriminant. The filter already
    // records where each survivor came from in the list this function just built,
    // in the same order as `first_derivs` / `second_derivs`, so the index IS the map.
    let select = |blocks: &[Array2<f64>]| -> Result<Vec<Array2<f64>>, BasisError> {
        filtered
            .active
            .iter()
            .map(|penalty| {
                blocks
                    .get(penalty.info.original_index)
                    .cloned()
                    .ok_or_else(|| {
                        BasisError::InvalidInput(format!(
                            "Duchon operator penalty derivative index {} out of range for {} \
                             emitted block(s) ({:?})",
                            penalty.info.original_index,
                            blocks.len(),
                            penalty.info.source
                        ))
                    })
            })
            .collect()
    };
    let penalties_derivative = select(&first_derivs)?;
    let penaltiessecond_derivative = select(&second_derivs)?;

    // Per-axis bundles are the isotropic one scaled — see this function's doc.
    let inv_d = 1.0 / d.max(1) as f64;
    Ok(directions
        .iter()
        .map(|direction| {
            let (first_scale, second_scale) = match direction {
                DuchonPsiDirection::Global => (1.0, 1.0),
                DuchonPsiDirection::Axis(_) => (inv_d, inv_d * inv_d),
            };
            (
                active_sources.clone(),
                penalties_derivative
                    .iter()
                    .map(|block| block.mapv(|value| value * first_scale))
                    .collect(),
                penaltiessecond_derivative
                    .iter()
                    .map(|block| block.mapv(|value| value * second_scale))
                    .collect(),
            )
        })
        .collect())
}

pub(crate) fn operator_penalty_candidates_from_derivative_candidates(
    candidates: Vec<PenaltyCandidate>,
    spec: &DuchonOperatorPenaltySpec,
) -> Vec<PenaltyCandidate> {
    candidates
        .into_iter()
        .filter(|candidate| match candidate.source {
            PenaltySource::OperatorMass => matches!(spec.mass, OperatorPenaltySpec::Active { .. }),
            PenaltySource::OperatorTension => {
                matches!(spec.tension, OperatorPenaltySpec::Active { .. })
            }
            PenaltySource::OperatorStiffness => {
                matches!(spec.stiffness, OperatorPenaltySpec::Active { .. })
            }
            _ => true,
        })
        .collect()
}

#[inline(always)]
fn hessian_operator_entry(
    q: f64,
    t: f64,
    h_b: f64,
    h_c: f64,
    w_b: f64,
    w_c: f64,
    axis_b: usize,
    axis_c: usize,
) -> f64 {
    let diagonal = if axis_b == axis_c { w_b * q } else { 0.0 };
    diagonal + (w_b * h_b) * (w_c * h_c) * t
}
