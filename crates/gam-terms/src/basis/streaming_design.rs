use super::*;

/// Which radial kernel family is being used. Stored in the streaming operator
/// so that (q, t) scalars can be recomputed on the fly without a closure.
#[derive(Debug, Clone)]
pub enum RadialScalarKind {
    /// Matern kernel: (length_scale, nu).
    Matern { length_scale: f64, nu: MaternNu },
    /// Hybrid Duchon kernel: parameters needed for `duchon_radial_jets`.
    Duchon {
        length_scale: f64,
        p_order: usize,
        s_order: usize,
        dim: usize,
        coeffs: DuchonPartialFractionCoeffs,
    },
    /// Pure Duchon kernel: a single intrinsic polyharmonic block, held as the
    /// coefficients the design evaluates, whose order may be fractional.
    PureDuchon {
        block: PolyharmonicBlockCoeff,
        dim: usize,
    },
    /// Thin-Plate Spline kernel: isotropic with a scalar length-scale, used
    /// only with `n_axes = 1` (`ScalarTotal` streaming mode). The chain rule
    /// for ψ = log κ = -log(length_scale) and r̃ = ‖x − c‖ gives
    /// ∂φ/∂ψ   = φ'(z)·z
    /// ∂²φ/∂ψ² = φ''(z)·z² + φ'(z)·z
    /// where z = r̃ / length_scale. With the operator's c=0, s_0 = r̃²,
    /// `shape_0 = q·s_0` and `shape_00 = t·s_0² + 2 q s_0` reproduce both
    /// derivatives exactly when q = φ'(r̃)/r̃ and t = (φ''(r̃) − q)/r̃².
    ThinPlate { length_scale: f64, kernel: ThinPlateKernel },
}

impl RadialScalarKind {
    /// Evaluate the `(phi, q, t)` radial scalars for a given distance `r`.
    ///
    /// `q = φ'(r)/r` and `t = (φ''(r) - q)/r²` (with the appropriate
    /// finite limits at `r → 0`). This is exactly the scalar pair needed
    /// to assemble the first and second derivatives of `Φ(t) = φ(‖t − c‖)`
    /// with respect to the input location `t`:
    ///
    /// ```text
    /// ∂Φ/∂t_a       = q · (t − c)_a
    /// ∂²Φ/∂t_a∂t_b  = q · δ_ab + t · (t − c)_a (t − c)_b
    /// ```
    ///
    /// Returns `true` iff both `q = φ'(r)/r` and `t = (φ''(r) − q)/r²` have
    /// finite limits as `r → 0+` for this kernel. When this returns `false`
    /// the design-row gradient/Hessian at a center collision (`r = 0`) is not
    /// defined by a single finite value; callers must either move off the
    /// collision or surface a `BasisError::DegenerateAtCollision`.
    ///
    /// Smoothness criteria used here (matching the analytic limits derived
    /// in this file and the comments on `eval_design_triplet`):
    ///   - Matérn ν = 1/2: `q = -s·E/r → -∞`, not smooth.
    ///   - Matérn ν = 3/2: `q` finite but `t = s³E/r → ∞`, not smooth.
    ///   - Matérn ν = 5/2, 7/2, 9/2: both finite, smooth.
    ///   - Duchon hybrid (`Duchon`): finite via the hybrid PFD identity;
    ///     the radial-jets routine produces a finite limit, so smooth.
    ///   - PureDuchon (raw polyharmonic block, exponent α = 2m − d):
    ///       non-log case and α ≥ 4 ⇒ both `q` and `t` vanish (smooth);
    ///       log case at any α, or α < 4 ⇒ at least one derivative diverges.
    ///   - ThinPlate dim = 1: φ = r³, `q = 3r → 0`, but `t = 3/r → ∞`. The
    ///     1-D Hessian formula `q·δ + t·s·s` at r = 0 has the only diagonal
    ///     entry contracted by `s_a = 0`, but the bare scalar limit is still
    ///     not finite, so we report it as non-smooth and let callers in 1-D
    ///     (where `s_a` literally vanishes) opt in by handling the error.
    ///     Dim 2 (log r), Dim 3 (-r) both diverge.
    #[inline]
    pub(crate) fn is_smooth_at_collision(&self) -> bool {
        match self {
            RadialScalarKind::Matern { nu, .. } => matches!(
                nu,
                MaternNu::FiveHalves | MaternNu::SevenHalves | MaternNu::NineHalves
            ),
            RadialScalarKind::Duchon { .. } => true,
            // The block evaluates `φ(r) = c·r^α (log r)` with its own exponent
            // `α = 2m − d`. It is not the ψ-scaling exponent `d − 2(p + s)` of
            // `duchon_scaling_exponent`, which has the opposite sign and describes
            // how the kernel moves with `κ`, not how it behaves at `r = 0`.
            RadialScalarKind::PureDuchon { block, .. } => !block.is_log_case && block.power >= 4.0,
            RadialScalarKind::ThinPlate { .. } => false,
        }
    }

    pub fn eval_design_triplet(&self, r: f64) -> Result<(f64, f64, f64), BasisError> {
        match self {
            RadialScalarKind::Matern { length_scale, nu } => {
                let ladder = MaternLadder::new(r, *length_scale, *nu, 0.0)?;
                // A ratio without a limit at a center is only ever multiplied by a displacement,
                // which is zero there.
                let ratio = |k: usize| {
                    let ratio = ladder.rung(k, 2 * k);
                    if r == 0.0 && ratio.is_infinite() { 0.0 } else { ratio }
                };
                Ok((ladder.rung(0, 0), ratio(1), ratio(2)))
            }
            RadialScalarKind::Duchon {
                length_scale,
                p_order,
                s_order,
                dim,
                coeffs,
            } => {
                let jets = duchon_radial_jets(r, *length_scale, *p_order, *s_order, *dim, coeffs)?;
                Ok((jets.phi, jets.q, jets.t))
            }
            RadialScalarKind::PureDuchon { block, dim } => {
                if !r.is_finite() || r < 0.0 {
                    crate::bail_invalid_basis!(
                        "polyharmonic distance must be finite and non-negative"
                    );
                }
                if r == 0.0 {
                    // Collision: q = φ'/r and t = (φ'' − q)/r² generally
                    // diverge here. Only the non-log, α = 2m − d ≥ 4 case
                    // gives finite limits (both 0). Otherwise the design
                    // gradient/Hessian at r = 0 is undefined: surface a
                    // `DegenerateAtCollision` so callers can detect it.
                    if !self.is_smooth_at_collision() {
                        return Err(BasisError::DegenerateAtCollision {
                            kernel: "PureDuchon (polyharmonic)",
                            dim: *dim,
                            m: 0.5 * (block.power + *dim as f64),
                            message: "raw polyharmonic block φ(r) = c r^α (log r) is \
                                      not C² at r = 0 for α = 2m − d < 4 or for log \
                                      cases; first/second radial derivatives diverge",
                        });
                    }
                    return Ok((block.origin_limit(), 0.0, 0.0));
                }
                Ok(block.operator_scalars(r))
            }
            RadialScalarKind::ThinPlate { length_scale, kernel } => {
                // (q, t) individually diverge at r = 0 for ThinPlate
                // (q = 2 log r + 1 → −∞ in dim 2, q = −1/r → −∞ in dim 3,
                // t = 3/r → ∞ in dim 1, …) but the chain-rule coefficient
                // The kernel has no factor `κ^δ`, so every
                // consumer multiplies q by a squared displacement s_a and t
                // by s_a · s_b before use (design row uses φ alone, and
                // φ(0) = 0). The products
                //   q · s_a = (φ'(r) · r) · (s_a / r²),
                //   t · s_a · s_b = (φ''(r) · r² − φ'(r) · r) · (s_a/r²)·(s_b/r²)
                // both vanish as r → 0+, since r · φ'(r) → 0 and r² · φ''(r) → 0
                // for every standard TPS kernel (φ = r³ in dim 1, r² log r in
                // dim 2, −r in dim 3, and the general polyharmonic case for
                // d ≥ 4) and the ratios s_a/r², s_b/r² are bounded. The
                // closed-form ψ-derivative limit at the collision is
                // therefore (0, 0, 0).
                if r == 0.0 {
                    return Ok((0.0, 0.0, 0.0));
                }
                let scaled_r = r / *length_scale;
                let (phi, phi_kernel_first, phi_kernel_second) = kernel.triplet(scaled_r)?;
                // The implicit operator uses derivatives w.r.t. the unscaled r
                // (the operator's chain rule will rescale them to ψ-derivatives
                // via s_0 = r²). Convert φ'(z), φ''(z) → φ'(r), φ''(r) by the
                // length-scale chain rule:
                //   φ'(r)  = φ'(z) / length_scale
                //   φ''(r) = φ''(z) / length_scale²
                let phi_r = phi_kernel_first / *length_scale;
                let phi_rr = phi_kernel_second / (*length_scale * *length_scale);
                let q = phi_r / r;
                let t = (phi_rr - q) / (r * r);
                Ok((phi, q, t))
            }
        }
    }

    /// Return radial carriers `(phi, q_psi, t_psi, s_psi)` for a scalar-total
    /// `psi = log(kappa)` design derivative.
    ///
    /// The generic implicit operator realizes
    ///
    /// ```text
    /// K_psi     = q_psi s_psi + delta K
    /// K_psi_psi = t_psi s_psi^2 + 2(1 + delta) q_psi s_psi + delta^2 K.
    /// ```
    ///
    /// For kernels whose chosen representative is homogeneous, the ordinary
    /// radial `(q, t)` and geometric component `s_psi = r^2` are already those
    /// carriers. Low-dimensional hybrid Duchon uses a partial-fraction
    /// representative with logarithmic Riesz blocks; it is homogeneous only
    /// modulo polynomials, so its carriers must be derived from the exact psi
    /// value jet actually shipped.
    ///
    /// That distinction is essential at a data/center collision. There the
    /// finite-part representative can have `K_psi(0) != delta K(0)`, so no
    /// finite `q_psi` multiplied by the geometric `r^2 = 0` can represent the
    /// derivative. Scalar-total derivatives have no per-axis geometry to
    /// preserve, so the partial-fraction route uses the exact algebraic carrier
    /// `s_psi = 1` and solves for `(q_psi, t_psi)` from `(K, K_psi,
    /// K_psipsi)`. This represents the direct jet without a singular division,
    /// at collisions and away from them. The per-axis sibling below retains
    /// genuine geometric components away from a collision and uses one marked
    /// algebraic carrier at the collision itself, where every geometric
    /// component is identically zero.
    pub(crate) fn eval_scalar_total_psi_carriers(
        &self,
        r: f64,
    ) -> Result<(f64, f64, f64, f64), BasisError> {
        let ordinary = self.eval_design_triplet(r)?;
        let RadialScalarKind::Duchon {
            length_scale,
            p_order,
            s_order,
            dim,
            coeffs,
        } = self
        else {
            return Ok((ordinary.0, ordinary.1, ordinary.2, r * r));
        };
        if duchon_hybrid_stable_integral_applies(*p_order, *s_order, *dim) {
            return Ok((ordinary.0, ordinary.1, ordinary.2, r * r));
        }
        let (value, first, second) = duchon_partial_fraction_kernel_psi_triplet(
            r,
            *length_scale,
            *p_order,
            *s_order,
            *dim,
            coeffs,
        )?;
        let scale = ordinary.0.abs().max(value.abs()).max(1.0);
        if (ordinary.0 - value).abs() > 256.0 * f64::EPSILON * scale {
            crate::bail_invalid_basis!(
                "Duchon scalar psi authority disagrees with its value path at r={r}: radial value={}, exact value={value}",
                ordinary.0
            );
        }
        let delta = duchon_scaling_exponent(*p_order, *s_order, *dim);
        let carrier = 1.0;
        let q_psi = first - delta * value;
        let t_psi = (second
            - 2.0 * (1.0 + delta) * q_psi * carrier
            - delta * delta * value)
            / (carrier * carrier);
        if !(q_psi.is_finite() && t_psi.is_finite()) {
            crate::bail_invalid_basis!(
                "non-finite Duchon scalar psi carriers at r={r}: q_psi={q_psi}, t_psi={t_psi}"
            );
        }
        Ok((value, q_psi, t_psi, carrier))
    }

    /// The raw per-axis ψ carrier at an exact center collision.
    ///
    /// For the low-dimensional partial-fraction Duchon representative,
    /// `K_ψ(0) != δ K(0)` in general. A raw axis owns `1/d` of the global
    /// log-κ direction and its centered anisotropy direction does not move an
    /// exact collision, hence
    ///
    /// ```text
    /// K_a(0)  = K_ψ(0) / d,       K_ab(0) = K_ψψ(0) / d².
    /// ```
    ///
    /// The ordinary `(q,t,s_a)` representation cannot express these values:
    /// every genuine `s_a` is zero. Return an algebraic `(q,t)` pair together
    /// with `marked=true`; [`ALGEBRAIC_PER_AXIS_COMPONENT`] then stands
    /// for every component. Away from the
    /// collision the usual geometric carrier remains authoritative.
    pub(crate) fn eval_per_axis_psi_carriers(
        &self,
        r: f64,
    ) -> Result<(f64, f64, f64, bool), BasisError> {
        let ordinary = self.eval_design_triplet(r)?;
        let RadialScalarKind::Duchon {
            length_scale,
            p_order,
            s_order,
            dim,
            coeffs,
        } = self
        else {
            return Ok((ordinary.0, ordinary.1, ordinary.2, false));
        };
        if r != 0.0 || duchon_hybrid_stable_integral_applies(*p_order, *s_order, *dim) {
            return Ok((ordinary.0, ordinary.1, ordinary.2, false));
        }
        let (value, first, second) = duchon_partial_fraction_kernel_psi_triplet(
            r,
            *length_scale,
            *p_order,
            *s_order,
            *dim,
            coeffs,
        )?;
        let scale = ordinary.0.abs().max(value.abs()).max(1.0);
        if (ordinary.0 - value).abs() > 256.0 * f64::EPSILON * scale {
            crate::bail_invalid_basis!(
                "Duchon per-axis psi authority disagrees with its value path at the collision: radial value={}, exact value={value}",
                ordinary.0
            );
        }
        let inv_d = 1.0 / *dim as f64;
        let c = duchon_scaling_exponent(*p_order, *s_order, *dim) * inv_d;
        // The marked evaluator computes
        //   K_a  = q + g_a K,
        //   K_ab = t + (g_a+g_b)q + (g_a g_b + Lambda_ab)K.
        // Store the uncharted remainder after removing the homogeneous share
        // `c`; chart log-jets can then enter through `g_a = c + L_a` exactly.
        let q = first * inv_d - c * value;
        let t = second * inv_d * inv_d - 2.0 * c * q - c * c * value;
        if !(q.is_finite() && t.is_finite()) {
            crate::bail_invalid_basis!(
                "non-finite Duchon per-axis collision carriers: q={q}, t={t}"
            );
        }
        Ok((value, q, t, true))
    }

    #[inline]
    pub(crate) fn uses_algebraic_per_axis_collision_carrier(&self) -> bool {
        matches!(
            self,
            RadialScalarKind::Duchon {
                p_order,
                s_order,
                dim,
                ..
            } if !duchon_hybrid_stable_integral_applies(*p_order, *s_order, *dim)
        )
    }

    /// `δ` of a kernel `κ^δ H(κr)`.
    pub(crate) fn scaling_exponent(&self) -> f64 {
        match self {
            RadialScalarKind::Matern { .. } | RadialScalarKind::ThinPlate { .. } => 0.0,
            RadialScalarKind::Duchon { p_order, s_order, dim, .. } => {
                duchon_scaling_exponent(*p_order, *s_order, *dim)
            }
            RadialScalarKind::PureDuchon { block, .. } => -block.power,
        }
    }

    #[inline]
    pub(crate) fn is_duchon_family(&self) -> bool {
        matches!(
            self,
            RadialScalarKind::Duchon { .. } | RadialScalarKind::PureDuchon { .. }
        )
    }

    /// Whether an exact `(φ, q, t)` is one exponential or logarithm and a short
    /// polynomial, and so costs less than the three Clenshaw sums of a
    /// [`radial_profile::RadialProfile`].
    #[inline]
    pub(crate) fn has_elementary_triplet(&self) -> bool {
        matches!(
            self,
            RadialScalarKind::Matern { .. } | RadialScalarKind::ThinPlate { .. }
        )
    }
}

/// `X·T` for a sparse `X`.
fn sparse_product(x: &SparseColMat<usize, f64>, transform: &Array2<f64>) -> Array2<f64> {
    let mut product = Array2::<f64>::zeros((x.nrows(), transform.ncols()));
    let (symbolic, values) = x.parts();
    // Entries in row order, so that each task owns the rows it writes.
    let mut row_starts = vec![0usize; x.nrows() + 1];
    for &row in symbolic.row_idx() {
        row_starts[row + 1] += 1;
    }
    for row in 0..x.nrows() {
        row_starts[row + 1] += row_starts[row];
    }
    let mut next = row_starts.clone();
    let mut entries = vec![(0usize, 0.0_f64); values.len()];
    for column in 0..x.ncols() {
        for entry in symbolic.col_ptr()[column]..symbolic.col_ptr()[column + 1] {
            let slot = &mut next[symbolic.row_idx()[entry]];
            entries[*slot] = (column, values[entry]);
            *slot += 1;
        }
    }
    product
        .axis_chunks_iter_mut(Axis(0), ROWS_PER_TASK)
        .into_par_iter()
        .zip(row_starts[..x.nrows()].par_chunks(ROWS_PER_TASK))
        .enumerate()
        .for_each(|(task, (mut block, starts))| {
            for (offset, mut out) in block.rows_mut().into_iter().enumerate() {
                let end = row_starts[task * ROWS_PER_TASK + offset + 1];
                for &(column, value) in &entries[starts[offset]..end] {
                    out.scaled_add(value, &transform.row(column));
                }
            }
        });
    product
}

/// `X·T` as a dense matrix that keeps `X` and `T` beside it, so that a solver
/// that works through them never pays for the fill.
fn sparse_product_design(
    x: &gam_linalg::matrix::SparseDesignMatrix,
    transform: &Array2<f64>,
) -> gam_linalg::matrix::DenseDesignMatrix {
    let product = sparse_product(x, transform);
    gam_linalg::matrix::DenseDesignMatrix::from_sparse_product(product, x, transform)
}

/// The design `X·T`: a matrix while `n × p` numbers fit the memory ceiling, an
/// operator over `X` above it.
pub(crate) fn charted_design(
    design: DesignMatrix,
    transform: &Array2<f64>,
) -> Result<DesignMatrix, BasisError> {
    if auto_streaming_chunk_size_for_dense(design.nrows(), transform.ncols()).is_some() {
        return lazy_charted_design(design, transform);
    }
    Ok(DesignMatrix::Dense(match &design {
        DesignMatrix::Sparse(sparse) => sparse_product_design(sparse, transform),
        DesignMatrix::Dense(dense) => {
            gam_linalg::matrix::DenseDesignMatrix::from(fast_ab(&dense.to_dense(), transform))
        }
    }))
}

/// The design `X·T` as an operator over `X`.
pub(crate) fn lazy_charted_design(
    design: DesignMatrix,
    transform: &Array2<f64>,
) -> Result<DesignMatrix, BasisError> {
    let inner = match design {
        DesignMatrix::Dense(inner) => inner,
        sparse => gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(sparse)),
    };
    let operator = CoefficientTransformOperator::new(inner, transform.clone())
        .map_err(|reason| BasisError::InvalidInput(reason.to_string()))?;
    Ok(DesignMatrix::Dense(
        gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(operator)),
    ))
}

/// The design `B(x)·T` of a one-dimensional B-spline smooth, evaluated from its
/// points whenever it is used.
///
/// Every product works on the `support` nonzero entries of a row of `B` and
/// applies `T` once, to a coefficient vector or to the Gram of `B`, so it costs
/// `O(n·support²)` and stores one number per observation.
#[derive(Debug, Clone)]
pub(crate) struct BandedRowsDesign {
    data: Arc<Array1<f64>>,
    rows: Arc<dyn BandedRows>,
    transform: Option<Arc<Array2<f64>>>,
}

impl BandedRowsDesign {
    pub(crate) fn new(data: ArrayView1<'_, f64>, rows: Arc<dyn BandedRows>) -> Self {
        Self {
            data: Arc::new(Array1::from_iter(data.iter().copied())),
            rows,
            transform: None,
        }
    }

    /// The same smooth in the coefficients `θ` of `β = T·θ`, with `β` its current
    /// coefficients.
    pub(crate) fn in_chart(&self, chart: Option<&Array2<f64>>) -> Result<Self, BasisError> {
        let mut out = self.clone();
        if let Some(chart) = chart {
            if chart.nrows() != self.ncols() {
                crate::bail_dim_basis!(
                    "B-spline coefficient transform mismatch: the design has {} columns but the \
                     transform has {} rows",
                    self.ncols(),
                    chart.nrows()
                );
            }
            out.transform = Some(Arc::new(match &self.transform {
                Some(transform) => fast_ab(transform.as_ref(), chart),
                None => chart.clone(),
            }));
        }
        Ok(out)
    }

    /// `T`, the coefficients of the functions `B` in terms of the smooth's own.
    pub(crate) fn chart(&self) -> Option<&Array2<f64>> {
        self.transform.as_deref()
    }

    /// The design as it is stored: the sparse `B`, the dense `B·T`, or this
    /// operator when an `n × p` matrix would pass the memory ceiling.
    pub(crate) fn into_design_matrix(self) -> DesignMatrix {
        if auto_streaming_chunk_size_for_dense(self.nrows(), self.ncols()).is_some() {
            return DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(self)));
        }
        let sparse = gam_linalg::matrix::SparseDesignMatrix::new(
            self.rows.sparse(self.data.view()),
        );
        match &self.transform {
            None => DesignMatrix::Sparse(sparse),
            Some(transform) => DesignMatrix::Dense(sparse_product_design(&sparse, transform)),
        }
    }

    fn points(&self) -> &[f64] {
        self.data.as_slice().expect("points are stored contiguously")
    }

    /// Sum `add(observation, first column, row, total)` over the observations.
    /// The association order depends only on their number.
    fn accumulate(
        &self,
        shape: (usize, usize),
        add: impl Fn(usize, usize, &[f64], &mut Array2<f64>) + Sync,
    ) -> Array2<f64> {
        let points = self.points();
        gam_linalg::pairwise_reduce::par_deterministic_block_fold(
            points.len(),
            |observations: Range<usize>| {
                let mut total = Array2::<f64>::zeros(shape);
                let mut row = vec![0.0; self.rows.support()];
                for index in observations {
                    let first = self.rows.row(points[index], &mut row);
                    add(index, first, &row, &mut total);
                }
                total
            },
            |mut left: Array2<f64>, right: Array2<f64>| {
                left += &right;
                left
            },
        )
        .unwrap_or_else(|| Array2::zeros(shape))
    }

    /// `Xᵀ·columns`.
    pub(crate) fn cross(&self, columns: ArrayView2<'_, f64>) -> Array2<f64> {
        let raw = self.accumulate(
            (self.rows.ncols(), columns.ncols()),
            |index, first, row, total| {
                for (offset, &value) in row.iter().enumerate() {
                    total
                        .row_mut(self.rows.column(first, offset))
                        .scaled_add(value, &columns.row(index));
                }
            },
        );
        match &self.transform {
            Some(transform) => fast_atb(transform.as_ref(), &raw),
            None => raw,
        }
    }

    /// `Xᵀ·diag(weights)·X`, with unit weights when none are given.
    pub(crate) fn gram(&self, weights: Option<ArrayView1<'_, f64>>) -> Array2<f64> {
        // Entry `(c, o)` collects the products of function `c` with the one `o`
        // columns after it.
        let bands = self.accumulate(
            (self.rows.ncols(), self.rows.support()),
            |index, first, row, total| {
                let weight = weights.map_or(1.0, |weights| weights[index]);
                for (offset, &value) in row.iter().enumerate() {
                    let mut band = total.row_mut(self.rows.column(first, offset));
                    for (entry, &later) in band.iter_mut().zip(&row[offset..]) {
                        *entry += weight * value * later;
                    }
                }
            },
        );
        let mut gram = Array2::<f64>::zeros((self.rows.ncols(), self.rows.ncols()));
        for ((column, distance), &value) in bands.indexed_iter() {
            let later = self.rows.column(column, distance);
            if distance == 0 {
                gram[[column, column]] += value;
            } else if value != 0.0 {
                gram[[column, later]] += value;
                gram[[later, column]] += value;
            }
        }
        match &self.transform {
            Some(transform) => {
                let mut restricted =
                    fast_atb(transform.as_ref(), &fast_ab(&gram, transform.as_ref()));
                gam_linalg::matrix::symmetrize_in_place(&mut restricted);
                restricted
            }
            None => gram,
        }
    }

    /// Write the design rows of `observations` into `out`.
    fn fill(&self, observations: Range<usize>, mut out: ArrayViewMut2<'_, f64>) {
        out.axis_chunks_iter_mut(Axis(0), ROWS_PER_TASK)
            .into_par_iter()
            .zip(self.points()[observations].par_chunks(ROWS_PER_TASK))
            .for_each(|(mut block, points)| {
                let mut row = vec![0.0; self.rows.support()];
                for (mut entries, &x) in block.rows_mut().into_iter().zip(points) {
                    let first = self.rows.row(x, &mut row);
                    entries.fill(0.0);
                    for (offset, &value) in row.iter().enumerate() {
                        let column = self.rows.column(first, offset);
                        match &self.transform {
                            Some(transform) => entries.scaled_add(value, &transform.row(column)),
                            None => entries[column] = value,
                        }
                    }
                }
            });
    }
}

impl LinearOperator for BandedRowsDesign {
    fn nrows(&self) -> usize {
        self.data.len()
    }

    fn ncols(&self) -> usize {
        self.transform
            .as_ref()
            .map_or_else(|| self.rows.ncols(), |transform| transform.ncols())
    }

    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        let coefficients = match &self.transform {
            Some(transform) => transform.dot(vector),
            None => vector.clone(),
        };
        assert_eq!(
            coefficients.len(),
            self.rows.ncols(),
            "one coefficient per function"
        );
        let mut out = vec![0.0; self.data.len()];
        out.par_chunks_mut(ROWS_PER_TASK)
            .zip(self.points().par_chunks(ROWS_PER_TASK))
            .for_each(|(out, points)| {
                let mut row = vec![0.0; self.rows.support()];
                for (out, &x) in out.iter_mut().zip(points) {
                    let first = self.rows.row(x, &mut row);
                    *out = row
                        .iter()
                        .enumerate()
                        .map(|(offset, value)| {
                            value * coefficients[self.rows.column(first, offset)]
                        })
                        .sum();
                }
            });
        Array1::from_vec(out)
    }

    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        assert_eq!(vector.len(), self.data.len(), "one entry per observation");
        self.cross(vector.view().insert_axis(Axis(1)))
            .index_axis_move(Axis(1), 0)
    }

    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        if weights.len() != self.data.len() {
            return Err(format!(
                "BandedRowsDesign diag_xtw_x weight length mismatch: weights={}, nrows={}",
                weights.len(),
                self.data.len()
            ));
        }
        gam_linalg::matrix::FiniteSignedWeightsView::try_from_array(weights)
            .map_err(|reason| format!("BandedRowsDesign diag_xtw_x: {reason}"))?;
        Ok(self.gram(Some(weights.view())))
    }
}

impl DenseDesignOperator for BandedRowsDesign {
    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        if rows.start > rows.end || rows.end > self.data.len() {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "BandedRowsDesign row range out of bounds",
            });
        }
        if out.dim() != (rows.len(), self.ncols()) {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "BandedRowsDesign row_chunk_into shape mismatch",
            });
        }
        self.fill(rows, out);
        Ok(())
    }

    fn to_dense(&self) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros((self.data.len(), self.ncols()));
        self.fill(0..self.data.len(), out.view_mut());
        out
    }
}

#[cfg(test)]
mod banded_rows_design_tests {
    use super::*;

    /// Every product of the operator is the product with the dense `B·T` it
    /// stands for. The cyclic basis has as many functions as a row has entries,
    /// so its bands wrap; the operator once had the columns of a cyclic smooth
    /// rotated against its in-memory design.
    #[test]
    fn operator_products_are_those_of_the_dense_design() {
        let knots = internal::generate_full_knot_vector((0.0, 1.0), 3, 3).unwrap();
        let bases: [Arc<dyn BandedRows>; 2] = [
            Arc::new(BsplineRows::new(knots.view(), 3, 0).unwrap().into_owned()),
            Arc::new(PeriodicBsplineRows::new(0.1, 0.8, 3, 4, 0).unwrap()),
        ];
        let n = 2 * ROWS_PER_TASK + 77;
        let data = Array1::from_shape_fn(n, |i| -0.3 + 1.6 * ((i * 37) % 101) as f64 / 100.0);
        let weights = Array1::from_shape_fn(n, |i| ((i % 7) as f64) - 1.5);
        for rows in bases {
            let k = rows.ncols();
            let transform = Array2::from_shape_fn((k, k - 1), |(i, j)| {
                ((i * 5 + j * 3) % 7) as f64 / 7.0 - 0.4
            });
            let values = rows.dense(data.view());
            let raw = BandedRowsDesign::new(data.view(), rows);
            for (design, dense) in [
                (raw.clone(), values.clone()),
                (raw.in_chart(Some(&transform)).unwrap(), values.dot(&transform)),
            ] {
                let close = |got: &Array2<f64>, want: &Array2<f64>| {
                    assert_eq!(got.dim(), want.dim());
                    for (got, want) in got.iter().zip(want) {
                        assert!((got - want).abs() <= 1e-9, "{got} against {want}");
                    }
                };
                let column = |values: Array1<f64>| values.insert_axis(Axis(1));
                let theta = Array1::from_shape_fn(dense.ncols(), |j| 0.3 * j as f64 - 0.5);
                close(&design.to_dense(), &dense);
                close(&column(design.apply(&theta)), &column(dense.dot(&theta)));
                close(
                    &column(design.apply_transpose(&weights)),
                    &column(dense.t().dot(&weights)),
                );
                let weighted = &dense * &weights.view().insert_axis(Axis(1));
                close(
                    &design.diag_xtw_x(&weights).unwrap(),
                    &dense.t().dot(&weighted),
                );
                let window = 1000..1500;
                close(
                    &design.try_row_chunk(window.clone()).unwrap(),
                    &dense.slice(s![window, ..]).to_owned(),
                );
                close(&design.into_design_matrix().to_dense(), &dense);
            }
        }
    }
}
