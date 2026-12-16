use super::*;

/// Tagged component used only for an algebraic raw-axis ψ jet at an exact
/// direct-PFD Duchon collision. Genuine metric components are non-negative, so
/// this value is outside their domain and adds no parallel mask allocation to
/// the O(n·k·d) radial cache.
pub(crate) const ALGEBRAIC_PER_AXIS_COMPONENT: f64 = -1.0;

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
    /// Pure Duchon kernel: a single intrinsic polyharmonic block.
    PureDuchon {
        block_order: usize,
        p_order: usize,
        s_order: usize,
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
    ThinPlate { length_scale: f64, dim: usize },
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
    /// Re-pointing the existing ψ-derivative machinery at the first kernel
    /// argument t (see `crate::basis::input_loc_derivatives`).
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
            RadialScalarKind::PureDuchon { .. } => {
                let (alpha, is_log) = self.polyharmonic_exponent_and_log();
                !is_log && alpha >= 4.0
            }
            RadialScalarKind::ThinPlate { .. } => false,
        }
    }

    /// The raw polyharmonic block's own exponent `α = 2m − d` and whether it is
    /// the logarithmic case (`d` even and `α` a non-negative even integer), as
    /// `PolyharmonicBlockCoeff` evaluates `φ(r) = c·r^α (log r)`. It is not the
    /// ψ-scaling exponent `d − 2(p + s)` of `duchon_scaling_exponent`, which has
    /// the opposite sign and describes how the kernel moves with `κ`, not how it
    /// behaves at `r = 0`.
    fn polyharmonic_exponent_and_log(&self) -> (f64, bool) {
        let (order, dim) = match self {
            RadialScalarKind::PureDuchon {
                block_order, dim, ..
            } => (*block_order as f64, *dim),
            RadialScalarKind::ThinPlate { dim, .. } => (thin_plate_penalty_order(*dim) as f64, *dim),
            RadialScalarKind::Matern { .. } | RadialScalarKind::Duchon { .. } => return (f64::NAN, false),
        };
        let alpha = 2.0 * order - dim as f64;
        let is_log = dim % 2 == 0 && {
            let half = (alpha / 2.0).round();
            half >= 0.0 && half * 2.0 == alpha
        };
        (alpha, is_log)
    }

    /// Whether the design row's gradient `∂φ(‖t − c‖)/∂t = φ'(r)·(t − c)/r` has
    /// the limit 0 at a center collision `t = c`.
    ///
    /// Its norm is `|φ'(r)|`, so the limit is 0 exactly when `φ'(0⁺) = 0`. When
    /// `φ'(0⁺) ≠ 0` the kernel has a cone point at the center: every direction
    /// has a different one-sided derivative and the gradient does not exist.
    /// This is a weaker requirement than [`Self::is_smooth_at_collision`], which
    /// also needs the Hessian scalar `t` to converge, and a first-derivative
    /// consumer must not borrow that stronger rule. For example `r² log r` has
    /// `φ'(r) = r(2 log r + 1) → 0` while `q = 2 log r + 1` diverges.
    ///   - Matérn ν = 1/2: `φ'(0⁺) = −κ ≠ 0`; ν ≥ 3/2: `φ'(0⁺) = 0`.
    ///   - Duchon hybrid: `q` has a finite limit, so `φ'(r) = q·r → 0`.
    ///   - PureDuchon and ThinPlate `c·r^α (log r)`: `φ'(0⁺) = 0` iff `α > 1`
    ///     (`r³` and `r² log r` yes, `−r` in three dimensions no).
    #[inline]
    pub(crate) fn design_gradient_vanishes_at_collision(&self) -> bool {
        match self {
            RadialScalarKind::Matern { nu, .. } => !matches!(nu, MaternNu::Half),
            RadialScalarKind::Duchon { .. } => true,
            RadialScalarKind::PureDuchon { .. } | RadialScalarKind::ThinPlate { .. } => {
                self.polyharmonic_exponent_and_log().0 > 1.0
            }
        }
    }

    pub fn eval_design_triplet(&self, r: f64) -> Result<(f64, f64, f64), BasisError> {
        match self {
            RadialScalarKind::Matern { length_scale, nu } => {
                let (phi, q, t, _, _) =
                    matern_aniso_extended_radial_scalars(r, *length_scale, *nu)?;
                Ok((phi, q, t))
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
            RadialScalarKind::PureDuchon {
                block_order, dim, ..
            } => {
                let phi = polyharmonic_kernel(r, (*block_order) as f64, *dim);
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
                            m: *block_order as f64,
                            message: "raw polyharmonic block φ(r) = c r^α (log r) is \
                                      not C² at r = 0 for α = 2m − d < 4 or for log \
                                      cases; first/second radial derivatives diverge",
                        });
                    }
                    return Ok((phi, 0.0, 0.0));
                }
                let (q, t, _, _) = duchon_polyharmonic_operator_block_jets(r, *block_order, *dim)?;
                Ok((phi, q, t))
            }
            RadialScalarKind::ThinPlate { length_scale, dim } => {
                // (q, t) individually diverge at r = 0 for ThinPlate
                // (q = 2 log r + 1 → −∞ in dim 2, q = −1/r → −∞ in dim 3,
                // t = 3/r → ∞ in dim 1, …) but the chain-rule coefficient
                // `c = raw_psi_isotropic_share` is 0 for ThinPlate, so every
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
                let (phi, phi_kernel_first, phi_kernel_second) =
                    thin_plate_kernel_triplet_from_scaled_distance(scaled_r, *dim)?;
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
    /// with `marked=true`; `ImplicitDesignPsiDerivative` recognizes the
    /// negative component marker and evaluates the direct jet. Away from the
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

    #[inline]
    pub(crate) fn scalar_total_psi_component(&self, r_squared: f64) -> f64 {
        match self {
            RadialScalarKind::Duchon {
                p_order,
                s_order,
                dim,
                ..
            } if !duchon_hybrid_stable_integral_applies(*p_order, *s_order, *dim) => 1.0,
            _ => r_squared,
        }
    }

    #[inline]
    pub(crate) fn raw_psi_isotropic_share(&self) -> f64 {
        match self {
            RadialScalarKind::Matern { .. } => 0.0,
            RadialScalarKind::Duchon {
                p_order,
                s_order,
                dim,
                ..
            } => duchon_scaling_exponent(*p_order, *s_order, *dim) / *dim as f64,
            RadialScalarKind::PureDuchon {
                p_order,
                s_order,
                dim,
                ..
            } => duchon_scaling_exponent(*p_order, *s_order, *dim) / *dim as f64,
            // ThinPlate is a pure radial kernel φ(z) with no κ^δ prefactor;
            // the chain rule has no isotropic share term.
            RadialScalarKind::ThinPlate { .. } => 0.0,
        }
    }

    #[inline]
    pub(crate) fn is_duchon_family(&self) -> bool {
        matches!(
            self,
            RadialScalarKind::Duchon { .. } | RadialScalarKind::PureDuchon { .. }
        )
    }

    /// Whether the radial-kind enforces a hard guard against accidental
    /// dense `(n × p)` ψ-derivative materialization. Duchon-family terms
    /// always do (they are streaming-only at any scale). ThinPlate joins
    /// the guard list because the new scalar-streaming routing makes it
    /// genuine to rely on the implicit operator at large scale, and a
    /// downstream consumer that sneaks in a `materialize_dense()` call
    /// would silently re-introduce the same `n × p` allocation we wired
    /// streaming to avoid. The guard panics only when the resource
    /// policy says the materialization would exceed budget — small `n`
    /// problems still get the dense fast path.
    #[inline]
    pub(crate) fn enforces_dense_materialization_budget(&self) -> bool {
        matches!(
            self,
            RadialScalarKind::Duchon { .. }
                | RadialScalarKind::PureDuchon { .. }
                | RadialScalarKind::ThinPlate { .. }
        )
    }
}

/// Shared chunked-operator machinery for the streaming basis evaluators.
///
/// An evaluator supplies how a single row chunk of the design is materialized
/// (`for_row_chunk`) and the chunk size policy (`chunk_rows`); the chunked
/// matvec, transpose-matvec, weighted Gram and dense materialization are
/// defaults over that one primitive. The `NAME` const bakes the struct
/// name into the panic/error strings so diagnostics stay per-evaluator.
trait ChunkedDesign {
    /// Struct name used in assertion / error messages.
    const NAME: &'static str;

    /// Number of design rows (observations).
    fn op_nrows(&self) -> usize;

    /// Number of design columns (basis functions after any transform).
    fn op_ncols(&self) -> usize;

    /// Row-block size used to bound the per-chunk working set.
    fn chunk_rows(&self) -> usize;

    /// Materialize the dense design rows `[start, end)` — the only genuinely
    /// per-evaluator computation.
    fn for_row_chunk(&self, start: usize, end: usize) -> Array2<f64>;

    /// Chunked matvec `output = X · theta`.
    fn chunked_gradient_into(&self, theta: ArrayView1<'_, f64>, output: &mut Array1<f64>) {
        assert_eq!(
            theta.len(),
            self.op_ncols(),
            "{} theta width mismatch",
            Self::NAME
        );
        assert_eq!(
            output.len(),
            self.op_nrows(),
            "{} output length mismatch",
            Self::NAME
        );
        output.fill(0.0);
        let nrows = self.op_nrows();
        for start in (0..nrows).step_by(self.chunk_rows()) {
            let end = (start + self.chunk_rows()).min(nrows);
            let chunk = self.for_row_chunk(start, end);
            let values = chunk.dot(&theta);
            output.slice_mut(s![start..end]).assign(&values);
        }
    }

    /// Chunked matvec returning a fresh vector (`LinearOperator::apply`).
    fn chunked_apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.op_nrows());
        self.chunked_gradient_into(vector.view(), &mut out);
        out
    }

    /// Chunked transpose-matvec `out = Xᵀ · vector`
    /// (`LinearOperator::apply_transpose`).
    fn chunked_apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        assert_eq!(
            vector.len(),
            self.op_nrows(),
            "{} transpose vector length mismatch",
            Self::NAME
        );
        let nrows = self.op_nrows();
        let mut out = Array1::<f64>::zeros(self.op_ncols());
        for start in (0..nrows).step_by(self.chunk_rows()) {
            let end = (start + self.chunk_rows()).min(nrows);
            let chunk = self.for_row_chunk(start, end);
            let partial = chunk.t().dot(&vector.slice(s![start..end]));
            out += &partial;
        }
        out
    }

    /// Chunked weighted Gram `XᵀWX` (`LinearOperator::diag_xtw_x`).
    fn chunked_diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String>
    where
        Self: Sync,
    {
        let nrows = self.op_nrows();
        if weights.len() != nrows {
            return Err(format!(
                "{} diag_xtw_x weight length mismatch: weights={}, nrows={}",
                Self::NAME,
                weights.len(),
                nrows
            ));
        }
        gam_linalg::matrix::FiniteSignedWeightsView::try_from_array(weights)
            .map_err(|reason| format!("{} diag_xtw_x: {reason}", Self::NAME))?;
        let p = self.op_ncols();
        let chunk_rows = self.chunk_rows();
        let starts = (0..nrows).step_by(chunk_rows).collect::<Vec<_>>();
        // #2228 reduction doctrine: `into_par_iter().fold(..).reduce(..)` groups
        // its per-worker partials by rayon's demand-driven work-stealing, so the
        // `p×p` float accumulation reassociates run-to-run with the thread
        // schedule. Reduce the fixed row-chunk Grams through the pairwise tree
        // instead, whose association is a pure function of the chunk count and
        // the rows each chunk declares — bit-reproducible across thread count and
        // scheduling, and split on those rows, so a few large chunks still run on
        // several workers (#979).
        let n_chunks = starts.len();
        Ok(gam_linalg::pairwise_reduce::par_deterministic_block_fold_by_work(
            n_chunks,
            chunk_rows,
            |range: core::ops::Range<usize>| {
                let mut acc = Array2::<f64>::zeros((p, p));
                for ci in range {
                    let start = starts[ci];
                    let end = (start + chunk_rows).min(nrows);
                    let chunk = self.for_row_chunk(start, end);
                    let mut weighted = chunk.clone();
                    for local in 0..(end - start) {
                        let w = weights[start + local];
                        weighted.row_mut(local).mapv_inplace(|v| v * w);
                    }
                    acc += &chunk.t().dot(&weighted);
                }
                acc
            },
            |mut a: Array2<f64>, b: Array2<f64>| {
                a += &b;
                a
            },
        )
        .unwrap_or_else(|| Array2::<f64>::zeros((p, p))))
    }

    /// Chunked dense row fill (`DenseDesignOperator::row_chunk_into`).
    fn chunked_row_chunk_into(
        &self,
        rows: Range<usize>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        if rows.end > self.op_nrows() || rows.start > rows.end {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: Self::ROW_RANGE_OOB,
            });
        }
        if out.nrows() != rows.end - rows.start || out.ncols() != self.op_ncols() {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: Self::ROW_CHUNK_SHAPE_MISMATCH,
            });
        }
        out.assign(&self.for_row_chunk(rows.start, rows.end));
        Ok(())
    }

    /// Full dense materialization (`DenseDesignOperator::to_dense`).
    fn chunked_to_dense(&self) -> Array2<f64> {
        self.for_row_chunk(0, self.op_nrows())
    }

    /// Static `&str` context strings for the row-chunk errors — kept as
    /// associated consts because `MatrixMaterializationError::MissingRowChunk`
    /// stores `&'static str`, so a runtime-formatted name cannot be used.
    const ROW_RANGE_OOB: &'static str;
    const ROW_CHUNK_SHAPE_MISMATCH: &'static str;
}

#[derive(Debug, Clone)]
pub(crate) struct StreamingMaternEvaluator {
    pub(crate) data: Arc<Array2<f64>>,
    pub(crate) centers: Arc<Array2<f64>>,
    pub(crate) length_scale: f64,
    pub(crate) nu: MaternNu,
    pub(crate) metric_weights: Arc<[f64]>,
    pub(crate) ident_transform: Option<Arc<Array2<f64>>>,
    pub(crate) include_intercept: bool,
    pub(crate) chunk_size: usize,
    pub(crate) total_cols: usize,
}

impl StreamingMaternEvaluator {
    pub(crate) fn new(
        data: Arc<Array2<f64>>,
        centers: Arc<Array2<f64>>,
        length_scale: f64,
        nu: MaternNu,
        aniso_log_scales: Option<Vec<f64>>,
        ident_transform: Option<Arc<Array2<f64>>>,
        include_intercept: bool,
        chunk_size: Option<usize>,
    ) -> Result<Self, String> {
        if data.ncols() != centers.ncols() {
            return Err(format!(
                "StreamingMaternEvaluator: data dim {} != centers dim {}",
                data.ncols(),
                centers.ncols()
            ));
        }
        let metric_weights = match aniso_log_scales {
            Some(eta) => {
                if eta.len() != data.ncols() {
                    return Err(format!(
                        "StreamingMaternEvaluator: aniso_log_scales len {} != data dim {}",
                        eta.len(),
                        data.ncols()
                    ));
                }
                eta.into_iter().map(|v| (2.0 * v).exp()).collect::<Vec<_>>()
            }
            None => vec![1.0; data.ncols()],
        };
        if let Some(z) = ident_transform.as_ref()
            && z.nrows() != centers.nrows()
        {
            return Err(format!(
                "StreamingMaternEvaluator: identifiability transform rows {} != centers {}",
                z.nrows(),
                centers.nrows()
            ));
        }
        let kernel_cols = ident_transform
            .as_ref()
            .map_or(centers.nrows(), |z| z.ncols());
        Ok(Self {
            data: Arc::new(data.as_standard_layout().to_owned()),
            centers: Arc::new(centers.as_standard_layout().to_owned()),
            length_scale,
            nu,
            metric_weights: Arc::from(metric_weights),
            ident_transform,
            include_intercept,
            chunk_size: chunk_size.unwrap_or(DEFAULT_STREAMING_CHUNK_ROWS).max(1),
            total_cols: kernel_cols + usize::from(include_intercept),
        })
    }

    pub(crate) fn raw_kernel_chunk(&self, rows: Range<usize>) -> Array2<f64> {
        let chunk_n = rows.end - rows.start;
        let k_raw = self.centers.nrows();
        let dim = self.data.ncols();
        let data = self
            .data
            .as_slice()
            .expect("StreamingMaternEvaluator stores standard-layout data");
        let centers = self
            .centers
            .as_slice()
            .expect("StreamingMaternEvaluator stores standard-layout centers");
        let mut values = vec![0.0_f64; chunk_n * k_raw];
        values
            .par_chunks_mut(k_raw)
            .enumerate()
            .for_each(|(local, out_row)| {
                let global = rows.start + local;
                let x = &data[global * dim..(global + 1) * dim];
                for j in 0..k_raw {
                    let c = &centers[j * dim..(j + 1) * dim];
                    let mut r2 = 0.0_f64;
                    for axis in 0..dim {
                        let h = x[axis] - c[axis];
                        r2 += self.metric_weights[axis] * h * h;
                    }
                    out_row[j] = matern_kernel_from_distance(r2.sqrt(), self.length_scale, self.nu)
                        .expect("validated Matérn inputs should not fail");
                }
            });
        Array2::from_shape_vec((chunk_n, k_raw), values)
            .expect("StreamingMaternEvaluator chunk shape should match generated values")
    }

    pub(crate) fn for_row_chunk_impl(&self, start: usize, end: usize) -> Array2<f64> {
        let raw = self.raw_kernel_chunk(start..end);
        let kernel = match self.ident_transform.as_ref() {
            Some(z) => fast_ab(&raw, z),
            None => raw,
        };
        if !self.include_intercept {
            return kernel;
        }
        let mut out = Array2::<f64>::ones((end - start, kernel.ncols() + 1));
        out.slice_mut(s![.., ..kernel.ncols()]).assign(&kernel);
        out
    }
}

impl ChunkedDesign for StreamingMaternEvaluator {
    const NAME: &'static str = "StreamingMaternEvaluator";
    const ROW_RANGE_OOB: &'static str = "StreamingMaternEvaluator row range out of bounds";
    const ROW_CHUNK_SHAPE_MISMATCH: &'static str =
        "StreamingMaternEvaluator row_chunk_into shape mismatch";

    fn op_nrows(&self) -> usize {
        self.data.nrows()
    }

    fn op_ncols(&self) -> usize {
        self.total_cols
    }

    fn chunk_rows(&self) -> usize {
        self.chunk_size.min(self.data.nrows().max(1))
    }

    fn for_row_chunk(&self, start: usize, end: usize) -> Array2<f64> {
        assert!(
            start <= end && end <= self.data.nrows(),
            "StreamingMaternEvaluator row chunk out of bounds"
        );
        self.for_row_chunk_impl(start, end)
    }
}

impl LinearOperator for StreamingMaternEvaluator {
    fn nrows(&self) -> usize {
        self.op_nrows()
    }

    fn ncols(&self) -> usize {
        self.op_ncols()
    }

    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        self.chunked_apply(vector)
    }

    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        self.chunked_apply_transpose(vector)
    }

    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        self.chunked_diag_xtw_x(weights)
    }
}

impl DenseDesignOperator for StreamingMaternEvaluator {
    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        self.chunked_row_chunk_into(rows, out)
    }

    fn to_dense(&self) -> Array2<f64> {
        self.chunked_to_dense()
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

/// The design `X·T`: a matrix while `n × p` numbers fit the memory ceiling, an
/// operator over `X` above it.
pub(crate) fn charted_design(
    design: DesignMatrix,
    transform: &Array2<f64>,
) -> Result<DesignMatrix, BasisError> {
    if auto_streaming_chunk_size_for_dense(design.nrows(), transform.ncols()).is_some() {
        return lazy_charted_design(design, transform);
    }
    let product = match &design {
        DesignMatrix::Sparse(sparse) => sparse_product(sparse, transform),
        DesignMatrix::Dense(dense) => fast_ab(&dense.to_dense(), transform),
    };
    Ok(DesignMatrix::Dense(
        gam_linalg::matrix::DenseDesignMatrix::from(product),
    ))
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
        let sparse = self.rows.sparse(self.data.view());
        match &self.transform {
            None => DesignMatrix::Sparse(gam_linalg::matrix::SparseDesignMatrix::new(sparse)),
            Some(transform) => DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                sparse_product(&sparse, transform),
            )),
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

/// Data stored for streaming (on-the-fly) recomputation of radial jet scalars.
/// Instead of persisting O(n*k*(d+2)) arrays, the operator stores the original
/// data/centers/eta and recomputes q/t/s per chunk during matvec operations.
#[derive(Debug, Clone)]
pub(crate) enum StreamingAxisMode {
    /// Per-axis anisotropic ψ_a derivatives: expose one `s_a` component per axis.
    PerAxis { metric_weights: Arc<[f64]> },
    /// Scalar ψ derivative: expose a single component equal to the total
    /// scaled squared radius r² = Σ_a exp(2η_a) h_a².
    ScalarTotal { metric_weights: Arc<[f64]> },
}

#[derive(Debug, Clone)]
pub(crate) struct StreamingRadialState {
    /// Data matrix, shape (n, d).
    pub(crate) data: Arc<Array2<f64>>,
    /// Center matrix, shape (k, d).
    pub(crate) centers: Arc<Array2<f64>>,
    /// How per-pair axis components are exposed to the derivative operator.
    pub(crate) axis_mode: StreamingAxisMode,
    /// Which radial kernel family to use for recomputation.
    pub(crate) radial_kind: RadialScalarKind,
    /// Lazily materialized radial-scalar cache. (phi, q, t) per (i, j) pair
    /// — independent of axis, identical across every per-axis chunk loop —
    /// so collapses (axes × calls × chunks × n × n_knots) streaming radial
    /// evaluations into a single O(n × n_knots) sweep per operator. The
    /// inner `Option` is `None` when the parallel fill encountered a radial
    /// evaluation error (e.g. a non-finite r); callers fall back to the
    /// streaming path which propagates the error through `compute_pair`.
    pub(crate) triplet_cache: Arc<std::sync::OnceLock<Option<StreamingTripletCache>>>,
}

#[derive(Debug)]
pub(crate) struct StreamingTripletCache {
    pub(crate) phi: Vec<f64>,
    pub(crate) q: Vec<f64>,
    pub(crate) t: Vec<f64>,
}

/// Memory cap (bytes) above which we keep streaming the radial scalars
/// instead of materializing the (phi, q, t) triplet cache. Three `Vec<f64>`
/// arrays of length `n × n_knots` consume `24 × n × n_knots` bytes; the cap
/// keeps the resident footprint bounded for designs that would blow past a
/// few hundred MiB.
pub(crate) const STREAMING_TRIPLET_CACHE_BYTE_BUDGET: usize = 1 << 30;

impl StreamingRadialState {
    pub(crate) fn cache_fits_budget(&self) -> bool {
        let total = self
            .data
            .nrows()
            .saturating_mul(self.centers.nrows())
            .saturating_mul(std::mem::size_of::<f64>())
            .saturating_mul(3);
        total <= STREAMING_TRIPLET_CACHE_BYTE_BUDGET
    }

    pub(crate) fn ensure_triplet_cache(&self) -> Option<&StreamingTripletCache> {
        if !self.cache_fits_budget() {
            return None;
        }
        let n = self.data.nrows();
        let n_knots = self.centers.nrows();
        if n == 0 || n_knots == 0 {
            return None;
        }
        // The OnceLock holds `Option<StreamingTripletCache>` so a fill that
        // hits an invalid `eval_design_triplet` (e.g. a non-finite r) does
        // not poison the cache silently — consumers see `None` and fall back
        // to the streaming `compute_pair` path that propagates the error
        // through `Result<…, BasisError>`.
        self.triplet_cache
            .get_or_init(|| self.materialize_triplet_cache())
            .as_ref()
    }

    pub(crate) fn materialize_triplet_cache(&self) -> Option<StreamingTripletCache> {
        let n = self.data.nrows();
        let n_knots = self.centers.nrows();
        let total = n * n_knots;
        let mut phi = vec![0.0_f64; total];
        let mut q = vec![0.0_f64; total];
        let mut t = vec![0.0_f64; total];

        let metric_weights: &[f64] = match &self.axis_mode {
            StreamingAxisMode::PerAxis { metric_weights }
            | StreamingAxisMode::ScalarTotal { metric_weights } => metric_weights,
        };
        let dim = metric_weights.len();
        assert_eq!(dim, self.data.ncols());
        assert_eq!(dim, self.centers.ncols());

        // SERIAL fill: `ensure_triplet_cache` is called from inside outer
        // `into_par_iter` workers (e.g. the per-axis cross-trace sweep at
        // `projected_operator_terms_batched`). A nested `par_chunks_mut`
        // inside this `OnceLock::get_or_init` closure would deadlock the
        // global rayon pool — every outer worker blocks on the OnceLock
        // while the one that won the race tries to schedule child tasks no
        // worker is free to pick up (see `feedback_oncelock_rayon_deadlock`).
        //
        // The serial sweep is only affordable when the per-pair radial
        // evaluation is cheap. For the 16-D power-9 hybrid Duchon kernel a
        // single exact `eval_design_triplet` costs tens of microseconds
        // across its partial-fraction blocks, and at the large-scale
        // conditional-PGS shape (n·k ≈ 480k pairs) this loop was ~15–20 s
        // of single-threaded work per κ-trial — the dominant cost of the
        // whole CTN stage-1 fit (#979; the cost model in the previous
        // version of this comment assumed a cheap kernel). For large sweeps
        // we therefore build a certified 1-D Chebyshev radial profile once
        // (a few hundred exact evaluations, see `radial_profile`) from a
        // distance-only pre-pass over the radius range, and answer per-pair
        // queries with a Clenshaw contraction; out-of-range or uncertified
        // cases fall back to the exact evaluator per pair.
        let pair_radius = |i: usize, j: usize| -> f64 {
            let mut r2 = 0.0_f64;
            for a in 0..dim {
                // Streaming constructors set n=data.nrows(), n_knots=centers.nrows(),
                // and require dim=data.ncols()=centers.ncols(); the loop ranges
                // therefore keep both uget reads in-bounds.
                let h = unsafe { self.data.uget((i, a)) - self.centers.uget((j, a)) }; // SAFETY: bounds per the comment immediately above
                r2 += metric_weights[a] * h * h;
            }
            r2.sqrt()
        };
        let profile = if total >= RADIAL_PROFILE_MIN_PAIRS {
            let mut r_lo = f64::INFINITY;
            let mut r_hi = 0.0_f64;
            for i in 0..n {
                for j in 0..n_knots {
                    let r = pair_radius(i, j);
                    if r > 0.0 {
                        r_lo = r_lo.min(r);
                        r_hi = r_hi.max(r);
                    }
                }
            }
            if r_lo.is_finite() && r_hi > r_lo {
                radial_profile::RadialProfile::build(&self.radial_kind, r_lo, r_hi)
            } else {
                None
            }
        } else {
            None
        };
        for i in 0..n {
            let row_off = i * n_knots;
            for j in 0..n_knots {
                let r = pair_radius(i, j);
                let exact_scalar_carrier = matches!(self.axis_mode, StreamingAxisMode::ScalarTotal { .. })
                    && matches!(
                        self.radial_kind,
                        RadialScalarKind::Duchon {
                            p_order,
                            s_order,
                            dim,
                            ..
                        } if !duchon_hybrid_stable_integral_applies(p_order, s_order, dim)
                );
                let exact_axis_collision = matches!(
                    self.axis_mode,
                    StreamingAxisMode::PerAxis { .. }
                ) && r == 0.0
                    && self
                        .radial_kind
                        .uses_algebraic_per_axis_collision_carrier();
                let triplet = if exact_scalar_carrier {
                    self.radial_kind
                        .eval_scalar_total_psi_carriers(r)
                        .map(|(phi, q, t, _)| (phi, q, t))
                } else if exact_axis_collision {
                    self.radial_kind
                        .eval_per_axis_psi_carriers(r)
                        .map(|(phi, q, t, _)| (phi, q, t))
                } else {
                    match profile.as_ref() {
                        Some(profile) => profile.eval_or_exact(&self.radial_kind, r),
                        None => self.radial_kind.eval_design_triplet(r),
                    }
                };
                match triplet {
                    Ok((pv, qv, tv)) => {
                        phi[row_off + j] = pv;
                        q[row_off + j] = qv;
                        t[row_off + j] = tv;
                    }
                    Err(_) => return None,
                }
            }
        }
        Some(StreamingTripletCache { phi, q, t })
    }

    #[inline]
    pub(crate) fn fill_s_buf(&self, i: usize, j: usize, s_buf: &mut [f64]) -> f64 {
        match &self.axis_mode {
            StreamingAxisMode::PerAxis { metric_weights } => {
                let dim = metric_weights.len();
                assert_eq!(s_buf.len(), dim);
                for a in 0..dim {
                    // SAFETY: compute_pair/ensure_triplet_cache callers pass i <
                    // data.nrows() and j < centers.nrows(); streaming constructors
                    // require dim=data.ncols()=centers.ncols(), and this loop has a < dim.
                    let h = unsafe { self.data.uget((i, a)) - self.centers.uget((j, a)) };
                    s_buf[a] = metric_weights[a] * h * h;
                }
                let r2 = s_buf.iter().sum();
                if r2 == 0.0
                    && self
                        .radial_kind
                        .uses_algebraic_per_axis_collision_carrier()
                {
                    s_buf.fill(ALGEBRAIC_PER_AXIS_COMPONENT);
                }
                r2
            }
            StreamingAxisMode::ScalarTotal { metric_weights } => {
                assert_eq!(s_buf.len(), 1);
                let dim = metric_weights.len();
                let mut r2 = 0.0;
                for a in 0..dim {
                    // SAFETY: compute_pair/ensure_triplet_cache callers pass i <
                    // data.nrows() and j < centers.nrows(); streaming constructors
                    // require dim=data.ncols()=centers.ncols(), and this loop has a < dim.
                    let h = unsafe { self.data.uget((i, a)) - self.centers.uget((j, a)) };
                    r2 += metric_weights[a] * h * h;
                }
                s_buf[0] = self.radial_kind.scalar_total_psi_component(r2);
                r2
            }
        }
    }

    /// Compute `(phi, q, t, s_a[0..d])` for a single `(data_row i, center j)` pair.
    ///
    /// Returns `(phi, q, t)` and writes per-axis components into `s_buf` (length d).
    #[inline]
    pub(crate) fn compute_pair(
        &self,
        i: usize,
        j: usize,
        s_buf: &mut [f64],
    ) -> Result<(f64, f64, f64), BasisError> {
        assert!(i < self.data.nrows() && j < self.centers.nrows());
        let r2 = self.fill_s_buf(i, j, s_buf);
        match &self.axis_mode {
            StreamingAxisMode::PerAxis { .. } => self
                .radial_kind
                .eval_per_axis_psi_carriers(r2.sqrt())
                .map(|(phi, q, t, marked)| {
                    if marked {
                        s_buf.fill(ALGEBRAIC_PER_AXIS_COMPONENT);
                    }
                    (phi, q, t)
                }),
            StreamingAxisMode::ScalarTotal { .. } => {
                self.radial_kind
                    .eval_scalar_total_psi_carriers(r2.sqrt())
                    .map(|(phi, q, t, carrier)| {
                        s_buf[0] = carrier;
                        (phi, q, t)
                    })
            }
        }
    }
}
