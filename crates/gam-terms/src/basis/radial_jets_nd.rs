use super::*;
use ndarray::Array5;

/// Effective length scale used by [`duchon_radial_jets`]'s near-origin guards
/// (`r_floor`, collision-Taylor radius) when the caller selects the scale-free
/// pure-Duchon spectrum via `length_scale = None`. This only sets the
/// numerical guards near `r = 0` and does not change the analytic kernel; we
/// pick the typical inter-center distance (or `1.0` as a last resort).
pub(crate) fn duchon_effective_length_scale(
    length_scale: Option<f64>,
    centers: ArrayView2<'_, f64>,
) -> f64 {
    length_scale.unwrap_or_else(|| {
        let n_centers = centers.nrows();
        let dim = centers.ncols();
        let mut acc = 0.0_f64;
        let mut cnt = 0usize;
        for i in 0..n_centers.min(8) {
            for j in (i + 1)..n_centers.min(8) {
                let mut r2 = 0.0_f64;
                for a in 0..dim {
                    let dv = centers[[i, a]] - centers[[j, a]];
                    r2 += dv * dv;
                }
                acc += r2.sqrt();
                cnt += 1;
            }
        }
        if cnt == 0 || acc <= 0.0 {
            1.0
        } else {
            acc / cnt as f64
        }
    })
}

/// The Duchon kernel and its radial derivatives as a function of the distance
/// from a center.
///
/// The kernel is the one `build_duchon_basis` evaluates (issue #440). With a
/// length scale its spectrum is `‖w‖^{2p}(κ²+‖w‖²)^s`, where `κ` is the inverse
/// length scale and `s = power`. Without one it is the polyharmonic kernel of
/// order `p + s`, so `s` is folded into the polyharmonic order.
fn duchon_kernel_jets(
    centers: ArrayView2<'_, f64>,
    length_scale: Option<f64>,
    nullspace_order: DuchonNullspaceOrder,
    power: usize,
) -> Result<impl Fn(f64) -> Result<DuchonRadialJets, BasisError>, BasisError> {
    let dim = centers.ncols();
    let p_order =
        duchon_p_from_nullspace_order(duchon_effective_nullspace_order(centers, nullspace_order));
    let (p_order, s_order, kappa) = match length_scale {
        Some(scale) => (
            p_order,
            power,
            duchon_inverse_length_scale(scale, "Duchon derivative")?,
        ),
        None => (p_order + power, 0, 0.0),
    };
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, kappa);
    let guard_scale = duchon_effective_length_scale(length_scale, centers);
    Ok(move |r: f64| duchon_radial_jets(r, guard_scale, p_order, s_order, dim, &coeffs))
}

/// First radial derivative `φ'(r)` of the Duchon kernel for every
/// `(row, center)` pair, with `r_{nk} = ‖t_n − c_k‖_2`.
///
/// A design is differentiated with respect to its latent row coordinates by
/// `∂Φ_{n,k}/∂t_n = φ'(r_{nk}) · (t_n − c_k) / r_{nk}`.
pub fn duchon_radial_first_derivative_nd(
    t: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    length_scale: Option<f64>,
    nullspace_order: DuchonNullspaceOrder,
    power: usize,
) -> Result<Array2<f64>, BasisError> {
    let dim = centers.ncols();
    if dim == 0 {
        crate::bail_invalid_basis!("Duchon derivative: centers must have at least one column");
    }
    if t.ncols() != dim {
        crate::bail_invalid_basis!(
            "Duchon derivative: t has {} columns but centers have {dim}",
            t.ncols()
        );
    }
    let jets = duchon_kernel_jets(centers, length_scale, nullspace_order, power)?;
    let mut phi_r = Array2::<f64>::zeros((t.nrows(), centers.nrows()));
    for ((n, k), out) in phi_r.indexed_iter_mut() {
        *out = jets(euclidean_distance_rows(t, n, centers, k))?.phi_r;
    }
    Ok(phi_r)
}

/// N-D Duchon polynomial-nullspace first derivative `∂P/∂t` per row.
///
/// For the monomial
/// `m_α(t) = ∏_a t_a^{α_a}`, the partial derivative w.r.t. `t_axis` is
///
/// ```text
///     ∂ m_α / ∂ t_axis = α_axis · t_axis^{α_axis − 1} · ∏_{a ≠ axis} t_a^{α_a}
/// ```
///
/// (and is zero if `α_axis == 0`).
///
/// Returned tensor shape: `(n_rows, n_poly_cols, d)`, ordered with the same
/// `monomial_exponents(d, max_total_degree)` enumeration that
/// `monomial_basis_block` uses to build the polynomial-tail columns of the
/// Duchon design, so the column index `k` aligns directly with the design.
pub fn duchon_polynomial_first_derivative_nd(
    t: ArrayView2<'_, f64>,
    nullspace_order: DuchonNullspaceOrder,
) -> Array3<f64> {
    let n_rows = t.nrows();
    let dim = t.ncols();
    let max_degree = match nullspace_order {
        DuchonNullspaceOrder::Zero => 0usize,
        DuchonNullspaceOrder::Linear => 1usize,
        DuchonNullspaceOrder::Degree(k) => k,
    };
    let exponents = monomial_exponents(dim, max_degree);
    let n_poly = exponents.len();
    let mut out = Array3::<f64>::zeros((n_rows, n_poly, dim));
    if dim == 0 || n_poly == 0 {
        return out;
    }
    for (col, alpha) in exponents.iter().enumerate() {
        for axis in 0..dim {
            let a_axis = alpha[axis];
            if a_axis == 0 {
                continue;
            }
            for row in 0..n_rows {
                let mut value = a_axis as f64;
                for a in 0..dim {
                    let exp_a = if a == axis { a_axis - 1 } else { alpha[a] };
                    if exp_a != 0 {
                        value *= t[[row, a]].powi(exp_a as i32);
                    }
                }
                out[[row, col, axis]] = value;
            }
        }
    }
    out
}

/// Per-`(row, center)` input-location jet of a radial kernel from its scalar
/// first derivative `φ'(r)`.
///
/// `phi_r[n, k] = φ'(r_{nk})`. The full gradient w.r.t. the latent input is
///
/// ```text
/// ∂Φ_{n,k}/∂t_{n,a} = φ'(r_{nk}) · (t_{n,a} − c_{k,a}) / r_{nk}.
/// ```
///
/// At a collision (`r ≤ 1e-12`) the gradient is the zero vector — the radial
/// kernel has a stationary point at the center, so every axis derivative
/// vanishes there. Output shape `(n_rows, n_centers, dim)`.
pub(crate) fn radial_input_location_jet_nd(
    t: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    phi_r: ArrayView2<'_, f64>,
) -> Result<Array3<f64>, BasisError> {
    let n_rows = t.nrows();
    let n_centers = centers.nrows();
    let dim = t.ncols();
    if phi_r.dim() != (n_rows, n_centers) {
        crate::bail_dim_basis!(
            "radial_input_location_jet_nd: phi_r shape {:?} != ({n_rows}, {n_centers})",
            phi_r.dim()
        );
    }
    if centers.ncols() != dim {
        crate::bail_dim_basis!(
            "radial_input_location_jet_nd: t has {dim} cols but centers have {}",
            centers.ncols()
        );
    }
    let mut out = Array3::<f64>::zeros((n_rows, n_centers, dim));
    for n in 0..n_rows {
        for k in 0..n_centers {
            let mut r2 = 0.0_f64;
            for a in 0..dim {
                let delta = t[[n, a]] - centers[[k, a]];
                r2 += delta * delta;
            }
            let r = r2.sqrt();
            if r == 0.0 {
                continue;
            }
            let scale = phi_r[[n, k]] / r;
            for a in 0..dim {
                out[[n, k, a]] = scale * (t[[n, a]] - centers[[k, a]]);
            }
        }
    }
    Ok(out)
}

/// What the value, the jets and the penalty of one scale-free Duchon atom
/// (`length_scale = None`, `power = 0`) share. Its columns are the kernel block
/// `α·Φ_radial·Z` followed by the polynomial block `P`.
struct DuchonAtom<'a> {
    centers: ArrayView2<'a, f64>,
    /// The order the centers support, at most the one asked for.
    order: DuchonNullspaceOrder,
    /// `Z = null(P_centersᵀ)`, the null space of the polynomial constraints.
    z: Array2<f64>,
    kernel: PolyharmonicBlockCoeff,
    /// The amplification `α` that [`build_duchon_basis`] applies.
    amplification: f64,
}

impl<'a> DuchonAtom<'a> {
    fn new(
        centers: ArrayView2<'a, f64>,
        nullspace_order: DuchonNullspaceOrder,
    ) -> Result<Self, BasisError> {
        let dim = centers.ncols();
        if dim == 0 {
            crate::bail_invalid_basis!("Duchon atom: centers must have at least one column");
        }
        let order = duchon_effective_nullspace_order(centers, nullspace_order);
        let p_order = duchon_p_from_nullspace_order(order);
        let z = kernel_constraint_nullspace_from_matrix(
            polynomial_block_from_order(centers, order).view(),
        )?;
        let kernel = PolyharmonicBlockCoeff::new(pure_duchon_block_order(p_order, 0.0), dim);
        let amplification =
            duchon_kernel_amplification(centers, None, p_order, 0, dim, None, None, Some(&kernel));
        Ok(Self {
            centers,
            order,
            z,
            kernel,
            amplification,
        })
    }

    fn check_points(&self, t: ArrayView2<'_, f64>) -> Result<(), BasisError> {
        if t.ncols() != self.centers.ncols() {
            crate::bail_dim_basis!(
                "Duchon atom: t has {} columns but centers have {}",
                t.ncols(),
                self.centers.ncols()
            );
        }
        Ok(())
    }

    /// Exponents of the polynomial columns, in their order in the design.
    fn monomials(&self) -> Vec<Vec<usize>> {
        monomial_exponents(
            self.centers.ncols(),
            duchon_p_from_nullspace_order(self.order) - 1,
        )
    }

    /// Distance of `t[row]` from a center and the unit vector towards it from
    /// the center, which is zero when the two coincide.
    fn direction(&self, t: ArrayView2<'_, f64>, row: usize, center: usize) -> (f64, Vec<f64>) {
        let r = euclidean_distance_rows(t, row, self.centers, center);
        let inverse = if r > 0.0 { 1.0 / r } else { 0.0 };
        let unit = (0..t.ncols())
            .map(|axis| (t[[row, axis]] - self.centers[[center, axis]]) * inverse)
            .collect();
        (r, unit)
    }
}

/// The factor and the exponents of the monomial `t^powers` after one derivative
/// by each of `axes`, or `None` when that derivative is zero.
fn differentiated_monomial(powers: &[usize], axes: &[usize]) -> Option<(f64, Vec<usize>)> {
    let mut factor = 1.0;
    let mut left = powers.to_vec();
    for &axis in axes {
        factor *= left[axis] as f64;
        left[axis] = left[axis].checked_sub(1)?;
    }
    Some((factor, left))
}

fn monomial_value(point: ArrayView1<'_, f64>, powers: &[usize]) -> f64 {
    point
        .iter()
        .zip(powers)
        .map(|(x, &power)| x.powi(power as i32))
        .product()
}

/// Forward design and input-location first jet of the scale-free Duchon atom
/// used by the SAE-manifold path, recomputed self-consistently at arbitrary
/// latent coordinates `t`.
///
/// The column layout matches [`build_duchon_basis`] under the SAE atom's spec
/// (`length_scale = None`, `power = 0`, no identifiability transform): the
/// kernel block `Φ_radial(t) · Z` (where `Z = null(P_centersᵀ)` is the
/// polynomial-constraint null space) followed by the polynomial block
/// `P(t)`. Both blocks of `Φ` **and** the matching blocks of the jet carry
/// the identical scalar kernel amplification `α` that
/// [`build_duchon_basis`] applies, so the returned `(Φ, ∂Φ/∂t)` pair is a
/// true jet — i.e. the kernel block of the jet is exactly the `t`-derivative
/// of the kernel block of `Φ`, with no stray `α` mismatch (the precise
/// failure mode of issue #247: a forward design and derivative jet built from
/// inconsistent scalings/column counts).
///
/// `t` is `(n_rows, dim)`, `centers` is `(n_centers, dim)`. Returns
/// `(Φ, jet)` with `Φ` shape `(n_rows, n_kernel + n_poly)` and `jet` shape
/// `(n_rows, n_kernel + n_poly, dim)`.
pub fn duchon_sae_atom_basis_with_jet(
    t: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    nullspace_order: DuchonNullspaceOrder,
) -> Result<(Array2<f64>, Array3<f64>), BasisError> {
    let atom = DuchonAtom::new(centers, nullspace_order)?;
    atom.check_points(t)?;
    let dim = centers.ncols();
    let n_kernel = atom.z.ncols();

    // Forward radial kernel block `(Φ_radial · α) · Z`.
    let n_rows = t.nrows();
    let n_centers = centers.nrows();
    let mut radial_value = Array2::<f64>::zeros((n_rows, n_centers));
    for n in 0..n_rows {
        for k in 0..n_centers {
            let r = euclidean_distance_rows(t, n, centers, k);
            radial_value[[n, k]] = atom.kernel.eval(r) * atom.amplification;
        }
    }
    let kernel_design = fast_ab(&radial_value, &atom.z);

    // Polynomial forward block `P(t)`.
    let poly_design = polynomial_block_from_order(t, atom.order);
    let n_poly = poly_design.ncols();

    let mut phi = Array2::<f64>::zeros((n_rows, n_kernel + n_poly));
    phi.slice_mut(s![.., ..n_kernel]).assign(&kernel_design);
    if n_poly > 0 {
        phi.slice_mut(s![.., n_kernel..]).assign(&poly_design);
    }

    // Input-location first jet, scaled by the *same* `α` on the kernel block.
    let radial_first = duchon_radial_first_derivative_nd(t, centers, None, atom.order, 0)?;
    let radial_jet = radial_input_location_jet_nd(t, centers, radial_first.view())?;
    let poly_jet = duchon_polynomial_first_derivative_nd(t, atom.order);
    if poly_jet.shape()[1] != n_poly {
        crate::bail_dim_basis!(
            "duchon_sae_atom_basis_with_jet: polynomial jet has {} columns but design has {n_poly}",
            poly_jet.shape()[1]
        );
    }
    let mut jet = Array3::<f64>::zeros((n_rows, n_kernel + n_poly, dim));
    for axis in 0..dim {
        let projected = radial_jet.index_axis(Axis(2), axis).dot(&atom.z);
        let mut block = jet.slice_mut(s![.., ..n_kernel, axis]);
        block.assign(&projected);
        block *= atom.amplification;
    }
    jet.slice_mut(s![.., n_kernel.., ..]).assign(&poly_jet);

    Ok((phi, jet))
}

/// Penalty of the scale-free Duchon atom: the native (bending-energy) norm
/// `α²·Zᵀ K_CC Z` on the kernel columns and zero on the polynomial ones.
///
/// Unlike [`build_duchon_basis`] it keeps every column of
/// [`duchon_sae_atom_basis_with_jet`]: coincident centers give directions
/// without a penalty, not a narrower basis.
pub fn duchon_sae_atom_penalty(
    centers: ArrayView2<'_, f64>,
    nullspace_order: DuchonNullspaceOrder,
) -> Result<Array2<f64>, BasisError> {
    let atom = DuchonAtom::new(centers, nullspace_order)?;
    let n_kernel = atom.z.ncols();
    let gram = Array2::from_shape_fn((centers.nrows(), centers.nrows()), |(i, j)| {
        atom.kernel
            .eval(euclidean_distance_rows(centers, i, centers, j))
    });
    let energy = fast_atb(&atom.z, &fast_ab(&gram, &atom.z));
    let width = n_kernel + atom.monomials().len();
    let mut penalty = Array2::<f64>::zeros((width, width));
    penalty
        .slice_mut(s![..n_kernel, ..n_kernel])
        .assign(&(symmetrize_penalty(&energy) * atom.amplification.powi(2)));
    Ok(penalty)
}

/// Second input-location jet `∂²Φ/∂t_a∂t_c` of the scale-free Duchon atom, with
/// the columns and the amplification of [`duchon_sae_atom_basis_with_jet`].
///
/// With `u = (t − c)/r` and `q = φ'(r)/r` the kernel's part is
/// `q δ_ac + (φ''(r) − q) u_a u_c`, and `φ''(0) δ_ac` at a center. The shape is
/// `(n_rows, n_kernel + n_poly, dim, dim)`.
pub fn duchon_sae_atom_second_jet(
    t: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    nullspace_order: DuchonNullspaceOrder,
) -> Result<Array4<f64>, BasisError> {
    let atom = DuchonAtom::new(centers, nullspace_order)?;
    atom.check_points(t)?;
    let dim = centers.ncols();
    let n_kernel = atom.z.ncols();
    let monomials = atom.monomials();
    let jets = duchon_kernel_jets(centers, None, atom.order, 0)?;
    let mut out = Array4::<f64>::zeros((t.nrows(), n_kernel + monomials.len(), dim, dim));
    for n in 0..t.nrows() {
        for k in 0..centers.nrows() {
            let (r, u) = atom.direction(t, n, k);
            let jet = jets(r)?;
            let q = if r > 0.0 { jet.phi_r / r } else { jet.phi_rr };
            for a in 0..dim {
                for c in 0..dim {
                    let value = q * f64::from(a == c) + (jet.phi_rr - q) * u[a] * u[c];
                    for i in 0..n_kernel {
                        out[[n, i, a, c]] += atom.amplification * atom.z[[k, i]] * value;
                    }
                }
            }
        }
    }
    for (column, powers) in monomials.iter().enumerate() {
        for a in 0..dim {
            for c in 0..dim {
                if let Some((factor, left)) = differentiated_monomial(powers, &[a, c]) {
                    for n in 0..t.nrows() {
                        out[[n, n_kernel + column, a, c]] =
                            factor * monomial_value(t.row(n), &left);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Third input-location jet `∂³Φ/∂t_a∂t_c∂t_e` of the scale-free Duchon atom,
/// with the columns and the amplification of [`duchon_sae_atom_basis_with_jet`].
///
/// With `u = (t − c)/r` and `b = (φ''(r) − φ'(r)/r)/r` the kernel's part is
/// `(φ'''(r) − 3b) u_a u_c u_e + b (δ_ac u_e + δ_ae u_c + δ_ce u_a)`, and zero at
/// a center. The shape is `(n_rows, n_kernel + n_poly, dim, dim, dim)`.
pub fn duchon_sae_atom_third_jet(
    t: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    nullspace_order: DuchonNullspaceOrder,
) -> Result<Array5<f64>, BasisError> {
    let atom = DuchonAtom::new(centers, nullspace_order)?;
    atom.check_points(t)?;
    let dim = centers.ncols();
    let n_kernel = atom.z.ncols();
    let monomials = atom.monomials();
    let jets = duchon_kernel_jets(centers, None, atom.order, 0)?;
    let mut out = Array5::<f64>::zeros((t.nrows(), n_kernel + monomials.len(), dim, dim, dim));
    let axes = || {
        (0..dim).flat_map(move |a| {
            (0..dim).flat_map(move |c| (0..dim).map(move |e| [a, c, e]))
        })
    };
    for n in 0..t.nrows() {
        for k in 0..centers.nrows() {
            let (r, u) = atom.direction(t, n, k);
            if r == 0.0 {
                continue;
            }
            let jet = jets(r)?;
            let b = (jet.phi_rr - jet.phi_r / r) / r;
            for [a, c, e] in axes() {
                let value = (jet.phi_rrr - 3.0 * b) * u[a] * u[c] * u[e]
                    + b * (f64::from(a == c) * u[e]
                        + f64::from(a == e) * u[c]
                        + f64::from(c == e) * u[a]);
                for i in 0..n_kernel {
                    out[[n, i, a, c, e]] += atom.amplification * atom.z[[k, i]] * value;
                }
            }
        }
    }
    for (column, powers) in monomials.iter().enumerate() {
        for [a, c, e] in axes() {
            if let Some((factor, left)) = differentiated_monomial(powers, &[a, c, e]) {
                for n in 0..t.nrows() {
                    out[[n, n_kernel + column, a, c, e]] =
                        factor * monomial_value(t.row(n), &left);
                }
            }
        }
    }
    Ok(out)
}

/// Resolve the per-axis metric weights `w_a = exp(2·ψ_a)` that the Matérn
/// forward design (`build_matern_basis` → `StreamingMaternEvaluator` /
/// `ChunkedKernelDesignOperator`) applies, **bit-for-bit**.
///
/// The forward path centres the supplied anisotropy log-scales through
/// [`centered_aniso_contrasts`] (subtract the mean, zero tiny residuals) and
/// then squares `exp(ψ_a)`. Replicating that exact transform here is what lets
/// the input-location jet/Hessian differentiate the *same* function the forward
/// evaluates under anisotropy. Like the forward design, this is a pure function
/// of the supplied `η`: an explicit all-zero vector yields the isotropic
/// all-ones metric, matching the closed-form isotropic Matérn (#437, #1042).
///
/// `None` (or a 1-D problem, where the centred contrast is a no-op) yields the
/// isotropic all-ones metric.
pub(crate) fn matern_metric_weights(dim: usize, aniso: Option<&[f64]>) -> Vec<f64> {
    match centered_aniso_contrasts(aniso) {
        Some(psi) => psi.iter().map(|&v| (2.0 * v).exp()).collect(),
        None => vec![1.0; dim],
    }
}

/// The metric weights for the Matérn kernel between `t` and `centers`, once their shapes agree.
fn matern_checked_weights(
    t: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    aniso_log_scales: Option<&[f64]>,
) -> Result<Vec<f64>, BasisError> {
    let dim = centers.ncols();
    if dim == 0 || t.ncols() != dim {
        crate::bail_invalid_basis!(
            "Matérn points have {} coordinates but centers have {dim}",
            t.ncols()
        );
    }
    if let Some(eta) = aniso_log_scales
        && eta.len() != dim
    {
        crate::bail_invalid_basis!(
            "Matérn aniso_log_scales has {} entries for {dim} coordinates",
            eta.len()
        );
    }
    Ok(matern_metric_weights(dim, aniso_log_scales))
}

/// The Matérn kernel `Φ_{n,k} = φ(r_A)` between every point and every center, under the metric
/// of [`matern_input_location_jet_nd`].
///
/// The basis of a fit drops centers that its data cannot tell apart. This matrix has a column for
/// every center, so a row never depends on the other points.
pub fn matern_design_nd(
    t: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    nu: MaternNu,
    aniso_log_scales: Option<&[f64]>,
) -> Result<Array2<f64>, BasisError> {
    let weights = matern_checked_weights(t, centers, aniso_log_scales)?;
    let mut out = Array2::<f64>::zeros((t.nrows(), centers.nrows()));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(t.axis_iter(Axis(0)))
        .try_for_each(|(mut row, point)| {
            for (value, center) in row.iter_mut().zip(centers.rows()) {
                let r2: f64 = weights
                    .iter()
                    .zip(point.iter().zip(center))
                    .map(|(w, (x, c))| w * (x - c) * (x - c))
                    .sum();
                *value = matern_kernel_from_distance(r2.sqrt(), length_scale, nu)?;
            }
            Ok::<(), BasisError>(())
        })?;
    Ok(out)
}

/// N-D Matérn input-location **jet** `∂Φ/∂t` under the anisotropic metric.
///
/// Returns an `(n_rows, n_centers, dim)` tensor whose `(n, k, a)` entry is the
/// exact partial derivative of the (un-projected) kernel value
/// `Φ_{n,k} = φ(r_A)` w.r.t. the input coordinate `t_{n,a}`, where the
/// anisotropic radius is `r_A = √(Σ_b w_b (t_b − c_b)²)` with the forward
/// metric weights `w_b` from `matern_metric_weights`:
///
/// ```text
/// ∂Φ_{n,k}/∂t_{n,a} = φ'(r_A) · w_a (t_{n,a} − c_{k,a}) / r_A.
/// ```
///
/// At `r_A = 0` the kernel is at a smooth maximum and the jet is exactly `0`.
/// This is the metric-aware analogue of pairing
/// [`matern_radial_first_derivative_nd`] with `(t − c)/r`; combining the two
/// isotropic helpers ignores `w_a` and therefore differentiates a *different*
/// function whenever anisotropy is active (issue #437).
pub fn matern_input_location_jet_nd(
    t: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    nu: MaternNu,
    aniso_log_scales: Option<&[f64]>,
) -> Result<Array3<f64>, BasisError> {
    let n_rows = t.nrows();
    let (n_centers, dim) = centers.dim();
    let weights = matern_checked_weights(t, centers, aniso_log_scales)?;
    let mut out = Array3::<f64>::zeros((n_rows, n_centers, dim));
    for n in 0..n_rows {
        for k in 0..n_centers {
            let mut r2 = 0.0_f64;
            for a in 0..dim {
                let h = t[[n, a]] - centers[[k, a]];
                r2 += weights[a] * h * h;
            }
            let r = r2.sqrt();
            if r <= 0.0 {
                continue;
            }
            let (_phi, phi_r, _phi_rr, _ratio) =
                matern_kernel_radial_tripletwith_safe_ratio(r, length_scale, nu)?;
            let scale = phi_r / r;
            for a in 0..dim {
                let h = t[[n, a]] - centers[[k, a]];
                out[[n, k, a]] = scale * weights[a] * h;
            }
        }
    }
    Ok(out)
}

/// N-D Matérn input-location **Hessian** `∂²Φ/∂t∂tᵀ` under the anisotropic
/// metric.
///
/// Returns an `(n_rows, n_centers, dim, dim)` tensor whose `(n, k, a, c)`
/// entry is the exact second partial of `Φ_{n,k} = φ(r_A)` (same `r_A` and
/// forward metric weights `w` as [`matern_input_location_jet_nd`]):
///
/// ```text
/// H_{ac} = φ''(r_A) · (w_a h_a / r_A)(w_c h_c / r_A)
///        + (φ'(r_A)/r_A) · (w_a δ_{ac} − w_a h_a w_c h_c / r_A²),
/// ```
/// with `h = t − c`. At `r_A = 0` the limit for ν ≥ 3/2 collapses to the
/// diagonal `(φ'/r)|_0 · w_a δ_{ac}`, with `(φ'/r)|_0 = φ''(0)`. For ν = 1/2 the
/// kernel has a cusp at `r = 0`, `φ'/r` diverges, and no Hessian exists at a
/// center: the call refuses with [`BasisError::DegenerateAtCollision`].
pub fn matern_input_location_hessian_nd(
    t: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    nu: MaternNu,
    aniso_log_scales: Option<&[f64]>,
) -> Result<Array4<f64>, BasisError> {
    let n_rows = t.nrows();
    let (n_centers, dim) = centers.dim();
    let weights = matern_checked_weights(t, centers, aniso_log_scales)?;
    let mut out = Array4::<f64>::zeros((n_rows, n_centers, dim, dim));
    for n in 0..n_rows {
        for k in 0..n_centers {
            let mut r2 = 0.0_f64;
            for a in 0..dim {
                let h = t[[n, a]] - centers[[k, a]];
                r2 += weights[a] * h * h;
            }
            let r = r2.sqrt();
            if r <= 0.0 && matches!(nu, MaternNu::Half) {
                return Err(BasisError::DegenerateAtCollision {
                    kernel: "Matérn nu=1/2 (exponential)",
                    dim,
                    m: 0.0,
                    message: "phi(r) = exp(-r/length_scale) has a cusp at r = 0, so phi'(r)/r \
                              diverges and the input-location Hessian has no value at a center",
                });
            }
            let (_phi, phi_r, phi_rr, phi_r_over_r) =
                matern_kernel_radial_tripletwith_safe_ratio(r, length_scale, nu)?;
            if r <= 0.0 {
                // Smooth collision limit: gradient component `w_a h_a / r` → 0,
                // so only the diagonal `(φ'/r)·w_a` term survives.
                for a in 0..dim {
                    out[[n, k, a, a]] = phi_r_over_r * weights[a];
                }
                continue;
            }
            let q = phi_r / r; // = φ'(r)/r at this r > 0.
            let inv_r2 = 1.0 / r2;
            for a in 0..dim {
                let ga = weights[a] * (t[[n, a]] - centers[[k, a]]); // W h, component a
                for c in 0..dim {
                    let gc = weights[c] * (t[[n, c]] - centers[[k, c]]);
                    // φ''(r)·(W h/r)_a (W h/r)_c
                    let mut value = phi_rr * (ga / r) * (gc / r);
                    // (φ'/r)·(−w_a h_a w_c h_c / r²)
                    value -= q * ga * gc * inv_r2;
                    if a == c {
                        // (φ'/r)·w_a δ_ac
                        value += q * weights[a];
                    }
                    out[[n, k, a, c]] = value;
                }
            }
        }
    }
    Ok(out)
}

/// Raw (pre-identifiability) Wahba sphere DESIGN jet `∂Φ_raw/∂(lat, lon)`.
///
/// `data` is `(N, 2)` lat/lon, `centers` is `(K, 2)` lat/lon, both in the same
/// angular convention selected by `radians`. Returns `(N, K, 2)` where the
/// last axis is `(∂col/∂lat, ∂col/∂lon)` in the SAME angular units as the
/// input — i.e. the radian-space derivative scaled by `deg = radians ? 1 :
/// π/180`.
///
/// The chain is taken against `u = sin²(γ/2)`, not against `cos γ`:
/// `∂Φ/∂φ = dK/du · ∂u/∂φ`, with both factors from
/// [`super::sphere_half_angle`]. The `cos γ` form of the same product is
/// `dK/d(cos γ) · ∂(cos γ)/∂φ`, which is analytically identical but numerically
/// an `∞ · 0` at a cusp — the pseudo-spline `m = 1` jet came out `−99 %` low at
/// `1e-10°` from a center and exactly zero *at* one (#2489). Centers are chosen
/// from the data rows by farthest-point selection, so "at a center" is a state
/// every fit reaches.
pub(crate) fn spherical_wahba_kernel_jet_with_kind(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    penalty_order: usize,
    radians: bool,
    kernel: SphereWahbaKernel,
) -> Result<Array3<f64>, BasisError> {
    validate_lat_lon_matrix(data, "spherical spline jet data", radians)?;
    validate_lat_lon_matrix(centers, "spherical spline jet centers", radians)?;
    if !(1..=4).contains(&penalty_order) {
        crate::bail_invalid_basis!(
            "spherical spline jet penalty_order must be one of 1, 2, 3, 4; got {penalty_order}"
        );
    }
    let n = data.nrows();
    let k = centers.nrows();
    let deg = if radians {
        1.0
    } else {
        std::f64::consts::PI / 180.0
    };
    let mut sin_lat_c = Vec::<f64>::with_capacity(k);
    let mut cos_lat_c = Vec::<f64>::with_capacity(k);
    let mut sin_lon_c = Vec::<f64>::with_capacity(k);
    let mut cos_lon_c = Vec::<f64>::with_capacity(k);
    for c in centers.outer_iter() {
        let trig = SphereTrig::from_radians(c[0] * deg, c[1] * deg);
        sin_lat_c.push(trig.sin_lat);
        cos_lat_c.push(trig.cos_lat);
        sin_lon_c.push(trig.sin_lon);
        cos_lon_c.push(trig.cos_lon);
    }
    let mut out = Array3::<f64>::zeros((n, k, 2));
    let err_flag = std::sync::atomic::AtomicBool::new(false);
    out.axis_chunks_iter_mut(ndarray::Axis(0), 256)
        .into_par_iter()
        .enumerate()
        .for_each(|(chunk_idx, mut block)| {
            let row_offset = chunk_idx * 256;
            for (local_i, mut out_row) in block.outer_iter_mut().enumerate() {
                let i = row_offset + local_i;
                let row = SphereTrig::from_radians(data[(i, 0)] * deg, data[(i, 1)] * deg);
                for j in 0..k {
                    let center = SphereTrig {
                        sin_lat: sin_lat_c[j],
                        cos_lat: cos_lat_c[j],
                        sin_lon: sin_lon_c[j],
                        cos_lon: cos_lon_c[j],
                    };
                    let sep = half_angle_separation_scalar(row, center);
                    // Exact coincidence. `∂u/∂φ` and `∂u/∂ψ` are both exactly
                    // zero here (the chord form makes that a theorem, not a
                    // rounding accident), while `dK/du` is `−∞` for the kernels
                    // with a `|γ|` cusp — so the product is the indeterminate
                    // `∞ · 0`, and the true one-sided derivatives differ only in
                    // SIGN. No single value is the derivative. Zero is the
                    // midpoint of the Clarke subdifferential and the only
                    // rotation-invariant choice, since every direction of
                    // approach is equivalent by symmetry; it is also the exact
                    // derivative for the kernels that are smooth at `γ = 0`.
                    if sep.u <= 0.0 {
                        out_row[[j, 0]] = 0.0;
                        out_row[[j, 1]] = 0.0;
                        continue;
                    }
                    let dk_du =
                        wahba_sphere_kernel_derivative_dhav_kind(sep, penalty_order, kernel);
                    let (du_dphi, du_dpsi) = half_angle_partials(row, center);
                    let dphi = dk_du * du_dphi * deg;
                    let dpsi = dk_du * du_dpsi * deg;
                    if !dphi.is_finite() || !dpsi.is_finite() {
                        err_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    out_row[[j, 0]] = dphi;
                    out_row[[j, 1]] = dpsi;
                }
            }
        });
    if err_flag.load(std::sync::atomic::Ordering::Relaxed) {
        crate::bail_invalid_basis!("spherical spline kernel jet produced a non-finite value");
    }
    Ok(out)
}

/// Raw Wahba kernel HESSIAN `∂²K(x, c)/∂(lat, lon)²`, shape `(N, K, 2, 2)`, in
/// the units of the raw input.
///
/// With `u = sin²(γ/2)`, `∂²K/∂a∂b = K''(u)·∂u/∂a·∂u/∂b + K'(u)·∂²u/∂a∂b`, every
/// factor from [`super::sphere_half_angle`] and [`super::sphere_kernels`]. At a
/// point that coincides with a center `∂u = 0` exactly and the Hessian is
/// `K'(0)·∂²u` when `K'(0)` is finite. The kernels whose `K'` diverges there
/// (Sobolev `m ≤ 2`) have no Hessian at a center, and the build is
/// refused rather than handed a value.
pub(crate) fn spherical_wahba_kernel_hessian_with_kind(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    penalty_order: usize,
    radians: bool,
    kernel: SphereWahbaKernel,
) -> Result<ndarray::Array4<f64>, BasisError> {
    validate_lat_lon_matrix(data, "spherical spline hessian data", radians)?;
    validate_lat_lon_matrix(centers, "spherical spline hessian centers", radians)?;
    if !(1..=4).contains(&penalty_order) {
        crate::bail_invalid_basis!(
            "spherical spline hessian penalty_order must be one of 1, 2, 3, 4; got {penalty_order}"
        );
    }
    let n = data.nrows();
    let k = centers.nrows();
    let deg = if radians {
        1.0
    } else {
        std::f64::consts::PI / 180.0
    };
    let deg2 = deg * deg;
    let smooth_at_coincidence =
        wahba_sphere_kernel_hessian_exists_at_coincidence(penalty_order, kernel);
    let center_trig: Vec<SphereTrig<f64>> = centers
        .outer_iter()
        .map(|c| SphereTrig::from_radians(c[0] * deg, c[1] * deg))
        .collect();
    let mut out = ndarray::Array4::<f64>::zeros((n, k, 2, 2));
    let singular_coincidence = std::sync::atomic::AtomicBool::new(false);
    let non_finite = std::sync::atomic::AtomicBool::new(false);
    out.axis_chunks_iter_mut(ndarray::Axis(0), 256)
        .into_par_iter()
        .enumerate()
        .for_each(|(chunk_idx, mut block)| {
            let row_offset = chunk_idx * 256;
            for (local_i, mut out_row) in block.outer_iter_mut().enumerate() {
                let i = row_offset + local_i;
                let row = SphereTrig::from_radians(data[(i, 0)] * deg, data[(i, 1)] * deg);
                for (j, &center) in center_trig.iter().enumerate() {
                    let sep = half_angle_separation_scalar(row, center);
                    let dk_du = wahba_sphere_kernel_derivative_dhav_kind(sep, penalty_order, kernel);
                    let (d2u_aa, d2u_ab, d2u_bb) = half_angle_second_partials(row, center);
                    let (h_aa, h_ab, h_bb) = if sep.u <= 0.0 {
                        if !smooth_at_coincidence {
                            singular_coincidence.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                        (dk_du * d2u_aa, dk_du * d2u_ab, dk_du * d2u_bb)
                    } else {
                        let d2k_du2 =
                            wahba_sphere_kernel_second_derivative_dhav_kind(sep, penalty_order, kernel);
                        let (du_a, du_b) = half_angle_partials(row, center);
                        (
                            d2k_du2 * du_a * du_a + dk_du * d2u_aa,
                            d2k_du2 * du_a * du_b + dk_du * d2u_ab,
                            d2k_du2 * du_b * du_b + dk_du * d2u_bb,
                        )
                    };
                    let (h_aa, h_ab, h_bb) = (h_aa * deg2, h_ab * deg2, h_bb * deg2);
                    if !(h_aa.is_finite() && h_ab.is_finite() && h_bb.is_finite()) {
                        non_finite.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    write_symmetric_hessian_entry(&mut out_row, j, h_aa, h_ab, h_bb);
                }
            }
        });
    if singular_coincidence.load(std::sync::atomic::Ordering::Relaxed) {
        crate::bail_invalid_basis!(
            "spherical spline kernel hessian does not exist where an evaluation point coincides \
             with a center of the penalty_order={penalty_order} {kernel:?} kernel, whose dK/du \
             diverges there; evaluate away from the centers or use penalty_order >= 3"
        );
    }
    if non_finite.load(std::sync::atomic::Ordering::Relaxed) {
        crate::bail_invalid_basis!("spherical spline kernel hessian produced a non-finite value");
    }
    Ok(out)
}

/// Write one column's symmetric `2 × 2` input-location Hessian.
#[inline]
fn write_symmetric_hessian_entry(
    out_row: &mut ndarray::ArrayViewMut3<'_, f64>,
    col: usize,
    aa: f64,
    ab: f64,
    bb: f64,
) {
    out_row[[col, 0, 0]] = aa;
    out_row[[col, 0, 1]] = ab;
    out_row[[col, 1, 0]] = ab;
    out_row[[col, 1, 1]] = bb;
}

/// Apply the `(K × K')` identifiability transform `z` to a raw Wahba jet
/// `(N, K, 2)`, producing the realized-design jet `(N, K', 2)` whose column
/// `c` aligns with column `c` of `raw_design.dot(z)`. The transform is linear
/// in the kernel columns, so `∂(Φ_raw z)/∂t = (∂Φ_raw/∂t) z` axis-by-axis.
pub(crate) fn apply_identifiability_to_jet(raw_jet: &Array3<f64>, z: &Array2<f64>) -> Array3<f64> {
    let n = raw_jet.shape()[0];
    let k = raw_jet.shape()[1];
    let kp = z.ncols();
    assert_eq!(
        z.nrows(),
        k,
        "apply_identifiability_to_jet: identifiability transform rows ({}) must match raw jet basis dim ({})",
        z.nrows(),
        k
    );
    let mut out = Array3::<f64>::zeros((n, kp, 2));
    for axis in 0..2 {
        // raw_axis: (N, K); out_axis = raw_axis · z → (N, K').
        let raw_axis: ndarray::ArrayView2<'_, f64> = raw_jet.index_axis(ndarray::Axis(2), axis);
        let projected = raw_axis.dot(z);
        out.slice_mut(ndarray::s![.., .., axis]).assign(&projected);
    }
    out
}

/// Hessian companion of [`apply_identifiability_to_jet`]: each `(a, b)` slice of
/// the raw `(N, K, 2, 2)` Hessian is contracted with `z`, aligned with
/// `raw_design · z`.
pub(crate) fn apply_identifiability_to_hessian(
    raw_hessian: &ndarray::Array4<f64>,
    z: &Array2<f64>,
) -> ndarray::Array4<f64> {
    let n = raw_hessian.shape()[0];
    let k = raw_hessian.shape()[1];
    assert_eq!(
        z.nrows(),
        k,
        "apply_identifiability_to_hessian: identifiability transform rows ({}) must match raw hessian basis dim ({})",
        z.nrows(),
        k
    );
    let mut out = ndarray::Array4::<f64>::zeros((n, z.ncols(), 2, 2));
    for a in 0..2usize {
        for b in 0..2usize {
            let slice: ndarray::ArrayView2<'_, f64> = raw_hessian.slice(ndarray::s![.., .., a, b]);
            let projected = slice.dot(z);
            out.slice_mut(ndarray::s![.., .., a, b]).assign(&projected);
        }
    }
    out
}

/// Real-spherical-harmonic DESIGN jet `∂Φ/∂(lat, lon)`, shape `(N, p, 2)` with
/// `p = L(L+2)` and column order matching [`fill_real_spherical_harmonics_row`].
///
/// With `x = sinφ`, column `= N_{lm}·T_m(ψ)·P_{lm}(x)` where `T_m` is
/// `sin(mψ)`, `1`, or `cos(mψ)`:
///   ∂col/∂φ = N_{lm}·T_m(ψ)·P'_{lm}(x)·cosφ   (dx/dφ = cosφ),
///   ∂col/∂ψ = N_{lm}·T'_m(ψ)·P_{lm}(x)         (T' = m cos(mψ), 0, −m sin(mψ)).
/// `P'_{lm}(x)` from `(1 − x²) P'_{lm}(x) = −l x P_{lm}(x) + (l+m) P_{l−1,m}(x)`,
/// with the forward's latitude clamp reused, and no pole floor: the
/// latitude derivative is taken in the colatitude form, which has none.
/// The radian-space derivatives are scaled by `deg` to per-raw-unit values.
pub(crate) fn spherical_harmonic_jet(
    data: ArrayView2<'_, f64>,
    max_degree: usize,
    radians: bool,
) -> Result<Array3<f64>, BasisError> {
    validate_lat_lon_matrix(data, "spherical-harmonic jet", radians)?;
    if max_degree < 1 {
        crate::bail_invalid_basis!("spherical-harmonic jet max_degree must be >= 1");
    }
    if max_degree > 32 {
        crate::bail_invalid_basis!(
            "spherical-harmonic jet max_degree {max_degree} too large; cap is 32"
        );
    }
    let n = data.nrows();
    let p = max_degree * (max_degree + 2);
    let deg = if radians {
        1.0
    } else {
        std::f64::consts::PI / 180.0
    };
    let norms = precompute_harmonic_norms(max_degree);
    let l_cap = max_degree + 1;
    let mut out = Array3::<f64>::zeros((n, p, 2));
    let idx = |l: usize, m: usize| l * l_cap + m;
    {
        let mut row_blocks = out
            .axis_chunks_iter_mut(ndarray::Axis(0), 1024)
            .collect::<Vec<_>>();
        let chunk_size = 1024usize;
        row_blocks
            .par_iter_mut()
            .enumerate()
            .for_each(|(chunk_idx, block)| {
                let mut p_buf = vec![0.0_f64; l_cap * l_cap];
                let row_offset = chunk_idx * chunk_size;
                for (local_i, mut out_row) in block.outer_iter_mut().enumerate() {
                    let i = row_offset + local_i;
                    let lat_raw = data[(i, 0)] * deg;
                    let lat =
                        lat_raw.clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
                    let lon = data[(i, 1)] * deg;
                    // `√(1 - sin² lat)` IS `cos(lat)` on `[-π/2, π/2]`; taking it
                    // as a radicand costs `ε/cos²(lat)` relative accuracy near the
                    // poles for nothing. One `sin_cos` serves the Legendre
                    // recurrence and the chain rule both.
                    let (x, cos_lat) = lat.sin_cos();
                    // Associated Legendre P_{l,m}(x) — identical recurrence to
                    // `fill_real_spherical_harmonics_row`.
                    for slot in p_buf.iter_mut() {
                        *slot = 0.0;
                    }
                    p_buf[idx(0, 0)] = 1.0;
                    for m in 1..=max_degree {
                        p_buf[idx(m, m)] =
                            -((2 * m - 1) as f64) * cos_lat * p_buf[idx(m - 1, m - 1)];
                    }
                    for m in 0..max_degree {
                        p_buf[idx(m + 1, m)] = ((2 * m + 1) as f64) * x * p_buf[idx(m, m)];
                    }
                    for m in 0..=max_degree {
                        for l in (m + 2)..=max_degree {
                            p_buf[idx(l, m)] = (((2 * l - 1) as f64) * x * p_buf[idx(l - 1, m)]
                                - ((l + m - 1) as f64) * p_buf[idx(l - 2, m)])
                                / ((l - m) as f64);
                        }
                    }
                    // `∂P_{l,m}(sin lat)/∂lat` DIRECTLY, with no `1/(1 - x²)`
                    // anywhere. The route this replaces went through
                    // `P'_{l,m}(x) = [−l x P_{l,m} + (l+m) P_{l−1,m}] / (1 - x²)`
                    // and then multiplied by `dx/dlat = cos(lat)`. That identity
                    // is correct, but both of its sides vanish at a pole: the
                    // numerator is `O(cos² lat)` assembled by subtracting two
                    // `O(1)` terms, so its relative error grows like
                    // `ε/cos²(lat)` — `1.4e-8` at `lat = 89.99°`, about 1.1 km out,
                    // against the `1e-11`-class finite-difference agreement this
                    // crate asserts elsewhere — and closer in it collapses
                    // entirely. The removable `0/0` was papered over with a
                    // `.max(f64::EPSILON)` floor on the denominator, which does
                    // not restore the limit: at the pole the numerator is
                    // exactly zero, so every entry came out `0.0` regardless of
                    // the true value. For `(l, m) = (3, 1)` that true value is
                    // `6.0`.
                    //
                    // The colatitude form has no pole at all. With `x = cos θ`,
                    //
                    //     dP_{l,m}/dθ = ½ [ P_{l,m+1} − (l+m)(l−m+1) P_{l,m−1} ]
                    //
                    // and here `x = sin(lat) = cos(π/2 - lat)`, so `θ` is the
                    // colatitude and `d/dlat = -d/dθ`, flipping the bracket. At
                    // `m = 0` the identity needs `P_{l,-1}`, which under the
                    // Condon-Shortley convention this recurrence carries is
                    // `-P_{l,1}/(l(l+1))`; substituting collapses the bracket to
                    // `dP_{l,0}/dlat = -P_{l,1}`, so that arm is written out
                    // rather than reached through a negative index. `P_{l,m} = 0`
                    // for `m > l` supplies the upper term at `m = l`.
                    //
                    // Every term is a Legendre value the loop above already has:
                    // one multiply-add instead of a division, and exact at the
                    // poles rather than merely finite there.
                    let dp_dlat = |l: usize, m: usize| -> f64 {
                        if m == 0 {
                            return -p_buf[idx(l, 1)];
                        }
                        let p_up = if m + 1 <= l {
                            p_buf[idx(l, m + 1)]
                        } else {
                            0.0
                        };
                        0.5 * (((l + m) * (l - m + 1)) as f64 * p_buf[idx(l, m - 1)] - p_up)
                    };
                    // sin(mψ), cos(mψ) via Chebyshev recurrence (mirror forward).
                    let (sin1, cos1) = lon.sin_cos();
                    let mut sin_buf = [0.0_f64; 33];
                    let mut cos_buf = [0.0_f64; 33];
                    sin_buf[0] = 0.0;
                    cos_buf[0] = 1.0;
                    if max_degree >= 1 {
                        sin_buf[1] = sin1;
                        cos_buf[1] = cos1;
                    }
                    let two_cos1 = 2.0 * cos1;
                    for m in 2..=max_degree {
                        sin_buf[m] = two_cos1 * sin_buf[m - 1] - sin_buf[m - 2];
                        cos_buf[m] = two_cos1 * cos_buf[m - 1] - cos_buf[m - 2];
                    }
                    let mut col = 0usize;
                    for l in 1..=max_degree {
                        // sin(mψ) columns for m = l, l-1, ..., 1.
                        for m_pos in (1..=l).rev() {
                            let nlm = norms[idx(l, m_pos)];
                            let mf = m_pos as f64;
                            // ∂/∂φ = N·sin(mψ)·P'·cosφ ; ∂/∂ψ = N·m cos(mψ)·P.
                            out_row[[col, 0]] = nlm * sin_buf[m_pos] * dp_dlat(l, m_pos) * deg;
                            out_row[[col, 1]] =
                                nlm * mf * cos_buf[m_pos] * p_buf[idx(l, m_pos)] * deg;
                            col += 1;
                        }
                        // m = 0: no trig factor → ∂/∂ψ = 0.
                        let nl0 = norms[idx(l, 0)];
                        out_row[[col, 0]] = nl0 * dp_dlat(l, 0) * deg;
                        out_row[[col, 1]] = 0.0;
                        col += 1;
                        // cos(mψ) columns for m = 1, ..., l.
                        for m in 1..=l {
                            let nlm = norms[idx(l, m)];
                            let mf = m as f64;
                            // ∂/∂φ = N·cos(mψ)·P'·cosφ ; ∂/∂ψ = −N·m sin(mψ)·P.
                            out_row[[col, 0]] = nlm * cos_buf[m] * dp_dlat(l, m) * deg;
                            out_row[[col, 1]] = -nlm * mf * sin_buf[m] * p_buf[idx(l, m)] * deg;
                            col += 1;
                        }
                    }
                }
            });
    }
    if out.iter().any(|v| !v.is_finite()) {
        crate::bail_invalid_basis!("spherical-harmonic jet produced a non-finite value");
    }
    Ok(out)
}

/// Real-spherical-harmonic DESIGN hessian `∂²Φ/∂(lat, lon)²`, shape
/// `(N, p, 2, 2)`, with the column order of [`spherical_harmonic_jet`].
///
/// The latitude part applies that jet's pole-free colatitude identity twice:
/// `d²P_{l,0}/dlat² = −dP_{l,1}/dlat`, and for `m ≥ 1`
/// `d²P_{l,m}/dlat² = ½[(l+m)(l−m+1)·dP_{l,m−1}/dlat − dP_{l,m+1}/dlat]`, so every
/// entry is a combination of Legendre values the recurrence already holds. The
/// longitude factor `T_m ∈ {sin mψ, 1, cos mψ}` contributes `T'_m` and
/// `T''_m = −m²·T_m`. Radian-space entries are scaled by `deg²`.
pub(crate) fn spherical_harmonic_hessian(
    data: ArrayView2<'_, f64>,
    max_degree: usize,
    radians: bool,
) -> Result<ndarray::Array4<f64>, BasisError> {
    validate_lat_lon_matrix(data, "spherical-harmonic hessian", radians)?;
    if max_degree < 1 {
        crate::bail_invalid_basis!("spherical-harmonic hessian max_degree must be >= 1");
    }
    if max_degree > 32 {
        crate::bail_invalid_basis!(
            "spherical-harmonic hessian max_degree {max_degree} too large; cap is 32"
        );
    }
    let n = data.nrows();
    let p = max_degree * (max_degree + 2);
    let deg = if radians {
        1.0
    } else {
        std::f64::consts::PI / 180.0
    };
    let deg2 = deg * deg;
    let norms = precompute_harmonic_norms(max_degree);
    let l_cap = max_degree + 1;
    let idx = |l: usize, m: usize| l * l_cap + m;
    let mut out = ndarray::Array4::<f64>::zeros((n, p, 2, 2));
    out.axis_chunks_iter_mut(ndarray::Axis(0), 1024)
        .into_par_iter()
        .enumerate()
        .for_each(|(chunk_idx, mut block)| {
            let mut p_buf = vec![0.0_f64; l_cap * l_cap];
            let row_offset = chunk_idx * 1024;
            for (local_i, mut out_row) in block.outer_iter_mut().enumerate() {
                let i = row_offset + local_i;
                let lat = (data[(i, 0)] * deg)
                    .clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
                let lon = data[(i, 1)] * deg;
                let (x, cos_lat) = lat.sin_cos();
                // Associated Legendre P_{l,m}(x) — identical recurrence to
                // `fill_real_spherical_harmonics_row`.
                for slot in p_buf.iter_mut() {
                    *slot = 0.0;
                }
                p_buf[idx(0, 0)] = 1.0;
                for m in 1..=max_degree {
                    p_buf[idx(m, m)] = -((2 * m - 1) as f64) * cos_lat * p_buf[idx(m - 1, m - 1)];
                }
                for m in 0..max_degree {
                    p_buf[idx(m + 1, m)] = ((2 * m + 1) as f64) * x * p_buf[idx(m, m)];
                }
                for m in 0..=max_degree {
                    for l in (m + 2)..=max_degree {
                        p_buf[idx(l, m)] = (((2 * l - 1) as f64) * x * p_buf[idx(l - 1, m)]
                            - ((l + m - 1) as f64) * p_buf[idx(l - 2, m)])
                            / ((l - m) as f64);
                    }
                }
                let p_at = |l: usize, m: usize| -> f64 {
                    if m <= l {
                        p_buf[idx(l, m)]
                    } else {
                        0.0
                    }
                };
                let dp_dlat = |l: usize, m: usize| -> f64 {
                    if m == 0 {
                        return -p_at(l, 1);
                    }
                    0.5 * (((l + m) * (l - m + 1)) as f64 * p_at(l, m - 1) - p_at(l, m + 1))
                };
                let d2p_dlat2 = |l: usize, m: usize| -> f64 {
                    if m == 0 {
                        return -dp_dlat(l, 1);
                    }
                    let upper = if m + 1 <= l { dp_dlat(l, m + 1) } else { 0.0 };
                    0.5 * (((l + m) * (l - m + 1)) as f64 * dp_dlat(l, m - 1) - upper)
                };
                let (sin1, cos1) = lon.sin_cos();
                let mut sin_buf = [0.0_f64; 33];
                let mut cos_buf = [0.0_f64; 33];
                cos_buf[0] = 1.0;
                sin_buf[1] = sin1;
                cos_buf[1] = cos1;
                let two_cos1 = 2.0 * cos1;
                for m in 2..=max_degree {
                    sin_buf[m] = two_cos1 * sin_buf[m - 1] - sin_buf[m - 2];
                    cos_buf[m] = two_cos1 * cos_buf[m - 1] - cos_buf[m - 2];
                }
                let mut col = 0usize;
                for l in 1..=max_degree {
                    // sin(mψ) columns for m = l, l-1, ..., 1.
                    for m in (1..=l).rev() {
                        let nlm = norms[idx(l, m)];
                        let mf = m as f64;
                        write_symmetric_hessian_entry(
                            &mut out_row,
                            col,
                            nlm * sin_buf[m] * d2p_dlat2(l, m) * deg2,
                            nlm * mf * cos_buf[m] * dp_dlat(l, m) * deg2,
                            -nlm * mf * mf * sin_buf[m] * p_at(l, m) * deg2,
                        );
                        col += 1;
                    }
                    // m = 0: no longitude factor.
                    let nl0 = norms[idx(l, 0)];
                    write_symmetric_hessian_entry(
                        &mut out_row,
                        col,
                        nl0 * d2p_dlat2(l, 0) * deg2,
                        0.0,
                        0.0,
                    );
                    col += 1;
                    // cos(mψ) columns for m = 1, ..., l.
                    for m in 1..=l {
                        let nlm = norms[idx(l, m)];
                        let mf = m as f64;
                        write_symmetric_hessian_entry(
                            &mut out_row,
                            col,
                            nlm * cos_buf[m] * d2p_dlat2(l, m) * deg2,
                            -nlm * mf * sin_buf[m] * dp_dlat(l, m) * deg2,
                            -nlm * mf * mf * cos_buf[m] * p_at(l, m) * deg2,
                        );
                        col += 1;
                    }
                }
            }
        });
    if out.iter().any(|v| !v.is_finite()) {
        crate::bail_invalid_basis!("spherical-harmonic hessian produced a non-finite value");
    }
    Ok(out)
}

/// How the spherical-spline forward design is built, which its input-location
/// derivatives mirror column for column: harmonic columns through `max_degree`
/// (the harmonic method), or the Wahba decomposed design over realized centers.
enum SphericalDesignRoute {
    Harmonic {
        max_degree: usize,
    },
    Wahba {
        centers: Array2<f64>,
        decomposition: WahbaLowDegreeDecomposition,
    },
}

fn spherical_design_route(
    data: ArrayView2<'_, f64>,
    spec: &SphericalSplineBasisSpec,
    context: &str,
) -> Result<SphericalDesignRoute, BasisError> {
    if matches!(spec.method, SphereMethod::Harmonic) {
        let max_degree = spec
            .max_degree
            .unwrap_or_else(|| default_spherical_harmonic_degree(data.nrows(), spec.penalty_order));
        if !(1..=4).contains(&spec.penalty_order) {
            crate::bail_invalid_basis!(
                "spherical-harmonic {context} penalty_order must be one of 1, 2, 3, 4; got {}",
                spec.penalty_order
            );
        }
        return Ok(SphericalDesignRoute::Harmonic { max_degree });
    }
    validate_lat_lon_matrix(data, &format!("spherical spline {context}"), spec.radians)?;
    let centers = match realized_center_strategy(&spec.center_strategy) {
        CenterStrategy::FarthestPoint { num_centers } => {
            select_spherical_farthest_point_centers(data, *num_centers, spec.radians)?
        }
        _ => select_centers_by_strategy(data, &spec.center_strategy)?,
    };
    validate_lat_lon_matrix(
        centers.view(),
        &format!("spherical spline {context} centers"),
        spec.radians,
    )?;
    if centers.nrows() < 2 {
        return Err(BasisError::InsufficientColumnsForConstraint {
            found: centers.nrows(),
        });
    }
    // The Wahba (Sobolev) forward design is the low-degree *decomposed* design,
    // not the raw kernel design: `[ raw_kernel·kernel_basis −
    // low·kernel_low_projection | low ]` (see `build_wahba_decomposed_design`).
    // Derivatives are built against the same decomposition so they align column
    // for column with the forward design (width = decomposed width, not
    // centers.nrows()).
    let center_kernel = spherical_wahba_kernel_matrix_with_kind(
        centers.view(),
        centers.view(),
        spec.penalty_order,
        spec.radians,
        spec.wahba_kernel,
    )?;
    let decomposition =
        wahba_low_degree_decomposition(centers.view(), spec.radians, center_kernel.view())?;
    Ok(SphericalDesignRoute::Wahba {
        centers,
        decomposition,
    })
}

/// The identity-or-frozen transform `z` a derivative of width `raw_width` is
/// contracted with, as the forward design is.
fn spherical_design_identifiability(
    spec: &SphericalSplineBasisSpec,
    raw_width: usize,
) -> Result<Array2<f64>, BasisError> {
    match &spec.identifiability {
        SphericalSplineIdentifiability::FrozenTransform { transform } => {
            if transform.nrows() != raw_width {
                crate::bail_dim_basis!(
                    "frozen spherical identifiability transform mismatch: {} raw basis columns but transform has {} rows",
                    raw_width,
                    transform.nrows()
                );
            }
            Ok(transform.clone())
        }
        SphericalSplineIdentifiability::CenterSumToZero => Ok(Array2::<f64>::eye(raw_width)),
    }
}

/// Realized-design DESIGN jet `∂Φ/∂(lat, lon)` for the spherical-spline basis,
/// matching the column layout of [`build_spherical_spline_basis`] with the
/// given `spec`. Returns `(N, K, 2)` where `K` equals the forward design's
/// column count and the last axis is `(∂col/∂lat, ∂col/∂lon)` in the same
/// angular units as the raw input.
///
/// - **Harmonic** (`spec.method == Harmonic`): `K = L(L+2)`, no transform.
/// - **Wahba** (Sobolev/truncated): centers are resolved exactly as the
///   forward does, the raw `(N, K_c, 2)` kernel jet is built, then contracted
///   with the same identity-or-frozen transform `z` so the result aligns
///   column-for-column with `raw_design · z`.
pub fn spherical_spline_design_jet(
    data: ArrayView2<'_, f64>,
    spec: &SphericalSplineBasisSpec,
) -> Result<Array3<f64>, BasisError> {
    let (centers, decomposition) = match spherical_design_route(data, spec, "jet")? {
        SphericalDesignRoute::Harmonic { max_degree } => {
            return spherical_harmonic_jet(data, max_degree, spec.radians);
        }
        SphericalDesignRoute::Wahba {
            centers,
            decomposition,
        } => (centers, decomposition),
    };
    let raw_kernel_jet = spherical_wahba_kernel_jet_with_kind(
        data,
        centers.view(),
        spec.penalty_order,
        spec.radians,
        spec.wahba_kernel,
    )?;
    let low_jet = if decomposition.low_degree_centers.is_some() {
        Some(spherical_harmonic_jet(
            data,
            SPHERE_UNPENALIZED_LOW_DEGREE,
            spec.radians,
        )?)
    } else {
        None
    };
    let decomposed_jet =
        build_wahba_decomposed_jet(&raw_kernel_jet, low_jet.as_ref(), &decomposition);
    let z = spherical_design_identifiability(spec, decomposed_jet.shape()[1])?;
    Ok(apply_identifiability_to_jet(&decomposed_jet, &z))
}

/// Realized-design DESIGN hessian `∂²Φ/∂(lat, lon)²` of the spherical-spline
/// basis, shape `(N, K, 2, 2)` in the same angular units as the raw input. It is
/// routed exactly as [`spherical_spline_design_jet`] is and aligns with it column
/// for column. A Wahba basis refuses an evaluation point that coincides with a
/// center of a kernel that has no Hessian there.
pub fn spherical_spline_design_hessian(
    data: ArrayView2<'_, f64>,
    spec: &SphericalSplineBasisSpec,
) -> Result<ndarray::Array4<f64>, BasisError> {
    let (centers, decomposition) = match spherical_design_route(data, spec, "hessian")? {
        SphericalDesignRoute::Harmonic { max_degree } => {
            return spherical_harmonic_hessian(data, max_degree, spec.radians);
        }
        SphericalDesignRoute::Wahba {
            centers,
            decomposition,
        } => (centers, decomposition),
    };
    let raw_kernel_hessian = spherical_wahba_kernel_hessian_with_kind(
        data,
        centers.view(),
        spec.penalty_order,
        spec.radians,
        spec.wahba_kernel,
    )?;
    let low_hessian = if decomposition.low_degree_centers.is_some() {
        Some(spherical_harmonic_hessian(
            data,
            SPHERE_UNPENALIZED_LOW_DEGREE,
            spec.radians,
        )?)
    } else {
        None
    };
    let decomposed_hessian =
        build_wahba_decomposed_hessian(&raw_kernel_hessian, low_hessian.as_ref(), &decomposition);
    let z = spherical_design_identifiability(spec, decomposed_hessian.shape()[1])?;
    Ok(apply_identifiability_to_hessian(&decomposed_hessian, &z))
}

#[cfg(test)]
mod spherical_design_hessian_tests {
    use super::*;

    fn points() -> Array2<f64> {
        ndarray::array![
            [0.17_f64, 0.35],
            [-0.61, 2.44],
            [0.96, -1.05],
            [0.09, -2.97],
            [-1.22, 0.79]
        ]
    }

    fn centers() -> Array2<f64> {
        ndarray::array![
            [0.52_f64, 0.12],
            [-0.33, -0.71],
            [1.31, 2.05],
            [-1.05, 1.62],
            [0.02, -2.21],
            [-0.47, 2.93]
        ]
    }

    fn spec(
        method: SphereMethod,
        wahba_kernel: SphereWahbaKernel,
        penalty_order: usize,
    ) -> SphericalSplineBasisSpec {
        let max_degree = matches!(method, SphereMethod::Harmonic).then_some(4);
        SphericalSplineBasisSpec {
            center_strategy: CenterStrategy::UserProvided(centers()),
            penalty_order,
            double_penalty: false,
            radians: true,
            method,
            max_degree,
            wahba_kernel,
            identifiability: SphericalSplineIdentifiability::CenterSumToZero,
            adaptive_degree: false,
        }
    }

    /// The analytic design hessian equals central differences of the analytic
    /// design jet and is symmetric. The centers are user-provided and off the
    /// points, so every perturbed evaluation shares one basis and no kernel is
    /// evaluated at its singularity.
    fn assert_hessian_matches_jet(spec: &SphericalSplineBasisSpec) {
        let data = points();
        let hessian = spherical_spline_design_hessian(data.view(), spec).expect("design hessian");
        let jet = spherical_spline_design_jet(data.view(), spec).expect("design jet");
        assert_eq!(hessian.shape()[..2], jet.shape()[..2], "hessian and jet widths differ");
        let h = 1.0e-6;
        for axis in 0..2 {
            let mut plus = data.clone();
            let mut minus = data.clone();
            plus.column_mut(axis).mapv_inplace(|v| v + h);
            minus.column_mut(axis).mapv_inplace(|v| v - h);
            let jet_plus = spherical_spline_design_jet(plus.view(), spec).expect("jet at +h");
            let jet_minus = spherical_spline_design_jet(minus.view(), spec).expect("jet at -h");
            let fd = (&jet_plus - &jet_minus) / (2.0 * h);
            let analytic = hessian.index_axis(ndarray::Axis(3), axis);
            let scale = fd.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
            let err = fd
                .iter()
                .zip(analytic.iter())
                .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
            assert!(
                scale > 0.0 && err <= 1.0e-6 * scale,
                "hessian axis {axis} disagrees with central differences of the jet: \
                 max|diff|={err:.3e}, scale={scale:.3e} ({:?}, {:?}, m={})",
                spec.method,
                spec.wahba_kernel,
                spec.penalty_order
            );
        }
        for row in hessian.axis_iter(ndarray::Axis(0)) {
            for col in row.axis_iter(ndarray::Axis(0)) {
                assert_eq!(col[[0, 1]], col[[1, 0]], "hessian must be symmetric");
            }
        }
    }

    #[test]
    fn sobolev_design_hessian_matches_central_differences_of_the_jet() {
        for m in [2_usize, 3, 4] {
            assert_hessian_matches_jet(&spec(SphereMethod::Wahba, SphereWahbaKernel::Sobolev, m));
        }
    }

    #[test]
    fn truncated_and_harmonic_design_hessians_match_central_differences_of_the_jet() {
        assert_hessian_matches_jet(&spec(
            SphereMethod::Wahba,
            SphereWahbaKernel::SobolevTruncated { lmax: 16 },
            2,
        ));
        assert_hessian_matches_jet(&spec(SphereMethod::Harmonic, SphereWahbaKernel::Sobolev, 2));
    }

    /// At a center the m=2 Sobolev kernel's dK/du diverges, so its Hessian does
    /// not exist there and the build refuses; the m=3 kernel has one, `K'(0)·∂²u`.
    #[test]
    fn design_hessian_at_a_center_refuses_only_kernels_without_one() {
        let on_centers = centers().slice(ndarray::s![0..2, ..]).to_owned();
        let singular = spec(SphereMethod::Wahba, SphereWahbaKernel::Sobolev, 2);
        let error = spherical_spline_design_hessian(on_centers.view(), &singular)
            .expect_err("the m=2 Sobolev hessian does not exist at a center");
        assert!(error.to_string().contains("coincides"), "unexpected refusal: {error}");
        let smooth = spec(SphereMethod::Wahba, SphereWahbaKernel::Sobolev, 3);
        let hessian = spherical_spline_design_hessian(on_centers.view(), &smooth)
            .expect("the m=3 Sobolev hessian exists at a center");
        assert!(hessian.iter().all(|v| v.is_finite()));
    }
}
