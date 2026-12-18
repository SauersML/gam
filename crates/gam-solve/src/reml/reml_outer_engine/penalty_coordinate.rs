use super::*;
pub use gam_problem::PenaltyCoordinate;

/// `log|S|₊` and its derivatives in ρ, for `S(ρ) = Σ_k A_k` with `A_k = exp(ρ_k)·S_k` and
/// `S_k ⪰ 0`.
///
/// The null space of `S` is the intersection of those of the `S_k` and doesn't depend on ρ. So no
/// eigenvalue crosses zero, and the sum of the logarithms of the positive ones is smooth. With the
/// pseudo-inverse `S⁺`:
///
///   ∂_k L   = tr(S⁺ A_k)
///   ∂²_kl L = δ_kl ∂_k L − tr(S⁺ A_l S⁺ A_k)
#[derive(Clone, Debug)]
pub struct PenaltyLogdetDerivs {
    /// `L = log|S|₊`.
    pub value: f64,
    /// How far rounding can have moved `value`, to first order.
    pub value_error: f64,
    /// `∂L/∂ρ_k`.
    pub first: Array1<f64>,
    /// `∂²L/∂ρ_k∂ρ_l`.
    pub second: Option<Array2<f64>>,
}



/// The kernel `K = U·diag(1/σ)·Uᵀ` that differentiates `log|H|₊`: `u_s` holds the eigenvectors of
/// the penalized Hessian that are kept, `h_proj_inverse` the inverse of their eigenvalues.
///
/// `K` is `H⁺`, so `tr(K·Ḣ)` is the derivative along every direction, also one that the penalties
/// don't span, such as the movement of the weights or of a basis: as long as the rank stays, the
/// turning of the eigenvectors cancels to first order. The inverse on the penalties' range alone,
/// `(UᵀHU)⁻¹`, would be the kernel of another determinant. It lacks the curvature of the
/// coefficients that only the likelihood identifies, and gave gradients of the wrong sign (#901).
#[derive(Clone, Debug)]
pub struct PenaltySubspaceTrace {
    pub u_s: Array2<f64>,
    pub h_proj_inverse: Array2<f64>,
    /// The eigenpairs of the priced precision this kernel drops, from the same
    /// eigendecomposition as `u_s`: an orthonormal `p × d` basis and its `d`
    /// eigenvalues. `K = M⁺` is a spectral function of `M`, so its derivative
    /// couples every kept eigenpair to every dropped one (see
    /// [`Self::pseudo_logdet_cross`]); a kernel that keeps every eigenpair
    /// carries `d = 0`.
    pub dropped_basis: Array2<f64>,
    pub dropped_eigenvalues: Array1<f64>,
    /// The scalar that, added to the operator's own `logdet()`, gives the pseudo-log-determinant
    /// this kernel differentiates (#2765).
    ///
    /// Both come from one decomposition, and whoever drops the kernel has to drop this too: a value
    /// that keeps a term which varies with θ, without its derivative, has a wrong gradient.
    pub logdet_correction: f64,
}

impl PenaltySubspaceTrace {
    /// The forward error of the `log|H|` a criterion built on `operator_bound`'s
    /// factor and this kernel carries (#2954). Where the kernel replaces the
    /// operator's determinant (`logdet_correction ≠ 0`) the criterion's `log|H|`
    /// is the kernel's, and none is stated for it: the operator's bound prices a
    /// determinant the criterion does not read, and a certificate takes no
    /// Newton-decrement verdict. Otherwise the operator's bound stands.
    pub fn determinant_forward_error(&self, operator_bound: Option<f64>) -> Option<f64> {
        operator_bound.filter(|_| self.logdet_correction == 0.0)
    }

    /// `F_ij = 1/(σ_i(σ_i − σ_j))` for kept `i` and dropped `j`: the divided difference of
    /// `f(σ) = 1/σ` on the kept side and `0` on the dropped side, `r × d`.
    fn kept_dropped_divided_differences(&self) -> Result<Array2<f64>, String> {
        let (p, r) = self.u_s.dim();
        let d = self.dropped_eigenvalues.len();
        if self.dropped_basis.dim() != (p, d) || self.h_proj_inverse.dim() != (r, r) {
            return Err(format!(
                "kept-dropped divided differences: dropped basis {:?} and reduced kernel {:?} \
                 against p = {p}, r = {r}, d = {d}",
                self.dropped_basis.dim(),
                self.h_proj_inverse.dim()
            ));
        }
        if d > 0
            && (0..r).any(|i| (0..r).any(|j| i != j && self.h_proj_inverse[[i, j]] != 0.0))
        {
            return Err("kept-dropped divided differences need the spectral kernel diag(1/σ)".to_string());
        }
        Ok(Array2::from_shape_fn((r, d), |(i, j)| {
            let kept = 1.0 / self.h_proj_inverse[[i, i]];
            1.0 / (kept * (kept - self.dropped_eigenvalues[j]))
        }))
    }

    /// The cross term of the exact second derivative of `log|M|₊` along two drifts, from their
    /// kept blocks `R = U_KᵀḢU_K` and kept–dropped blocks `B = U_KᵀḢU_D`:
    /// `−tr(K Ḣ_i K Ḣ_j) + 2 Σ F_ab B_i,ab B_j,ab`.
    ///
    /// `∂_j log|M|₊ = tr(K Ḣ_j)` is exact on a stratum. `K = M⁺` is the spectral function that is
    /// `1/σ` on the kept eigenpairs and `0` on the dropped ones, so its derivative along `i` is
    /// the Daleckii–Krein form `−K Ḣ_i K + L U_Dᵀ + U_D Lᵀ`, `L = U_K (F ∘ B_i)`. The rotation
    /// of kept into dropped directions contributes `2 Σ F ∘ B_i ∘ B_j`, which a kernel that drops
    /// a nonzero eigenvalue cannot leave out (gam#2952).
    pub(crate) fn pseudo_logdet_cross(
        &self,
        reduced_i: &Array2<f64>,
        reduced_j: &Array2<f64>,
        coupled_i: &Array2<f64>,
        coupled_j: &Array2<f64>,
    ) -> Result<f64, String> {
        let divided = self.kept_dropped_divided_differences()?;
        if coupled_i.dim() != divided.dim() || coupled_j.dim() != divided.dim() {
            return Err(format!(
                "pseudo-logdet cross: kept-dropped blocks {:?} and {:?} against {:?}",
                coupled_i.dim(),
                coupled_j.dim(),
                divided.dim()
            ));
        }
        let kept = -self.trace_projected_logdet_cross_reduced(reduced_i, reduced_j);
        if divided.is_empty() {
            return Ok(kept);
        }
        let rotation: f64 = divided
            .iter()
            .zip(coupled_i.iter().zip(coupled_j.iter()))
            .map(|(f, (bi, bj))| f * bi * bj)
            .sum();
        Ok(kept + 2.0 * rotation)
    }

    /// `U_Kᵀ · A · U_D` for a dense `A`: the kept–dropped block `Self::pseudo_logdet_cross` reads.
    pub fn couple_dropped(&self, a: &Array2<f64>) -> Array2<f64> {
        gam_linalg::faer_ndarray::fast_atb(&self.u_s, &gam_linalg::faer_ndarray::fast_ab(a, &self.dropped_basis))
    }

    /// `U_Kᵀ · A · U_D` for `A` exposed only as a `HyperOperator`.
    pub(crate) fn couple_dropped_operator<O>(&self, a: &O) -> Array2<f64>
    where
        O: HyperOperator + ?Sized,
    {
        gam_linalg::faer_ndarray::fast_atb(&self.u_s, &a.mul_mat(&self.dropped_basis))
    }
}

impl PenaltySubspaceTrace {
    /// Compute `tr(K · A)` where `K = U_S · h_proj_inverse · U_Sᵀ` — the
    /// pseudo-logdet trace kernel (see the struct doc for the two producer
    /// forms and their exactness domains).
    ///
    /// Uses the identity `tr(K · A) = tr(h_proj_inverse · U_Sᵀ A U_S)` so the
    /// reduction runs on the r × r subspace rather than materializing K.
    pub fn trace_projected_logdet(&self, a: &Array2<f64>) -> f64 {
        gam_terms::construction::trace_penalty_covariance_in_orthogonal_basis(
            a,
            &self.u_s,
            &self.h_proj_inverse,
        )
    }

    /// `UᵀAU`, which serves both `tr(K·A)` and `tr(K·A·K·B)`.
    pub fn reduce(&self, a: &Array2<f64>) -> Array2<f64> {
        let u_s_t_a = gam_linalg::faer_ndarray::fast_atb(&self.u_s, a);
        gam_linalg::faer_ndarray::fast_ab(&u_s_t_a, &self.u_s)
    }

    /// Compute `tr(H_proj⁻¹ · R)` given an already-reduced `R = U_Sᵀ A U_S`.
    pub(crate) fn trace_projected_logdet_reduced(&self, r_mat: &Array2<f64>) -> f64 {
        gam_terms::construction::trace_reduced_penalty_covariance(r_mat, &self.h_proj_inverse)
    }

    /// Cross-trace given pre-reduced blocks `R_A = U_Sᵀ A U_S`, `R_B = U_Sᵀ B U_S`.
    pub(crate) fn trace_projected_logdet_cross_reduced(&self, ra: &Array2<f64>, rb: &Array2<f64>) -> f64 {
        // left = H_proj⁻¹ · R_A ;  right = H_proj⁻¹ · R_B ;  tr(left · right).
        let left = self.h_proj_inverse.dot(ra);
        let right = self.h_proj_inverse.dot(rb);
        dense::trace_product(&left, &right)
    }

    /// `UᵀAU` of an operator, from its products with `U`.
    pub(crate) fn reduce_operator<O>(&self, a: &O) -> Array2<f64>
    where
        O: HyperOperator + ?Sized,
    {
        a.projected_matrix(&self.u_s)
    }

    /// `tr(K·A)` of an operator.
    pub(crate) fn trace_operator<O>(&self, a: &O) -> f64
    where
        O: HyperOperator + ?Sized,
    {
        self.trace_projected_logdet_reduced(&self.reduce_operator(a))
    }

    /// `xᵢᵀ·K·xᵢ` for every row of `x`, read in chunks, so that a design that is an operator is
    /// never formed as a whole.
    pub(crate) fn xt_projected_kernel_x_diagonal(&self, x: &DesignMatrix) -> Array1<f64> {
        let p = x.ncols();
        let r = self.u_s.ncols();
        assert_eq!(self.u_s.nrows(), p);
        assert_eq!(self.h_proj_inverse.nrows(), r);
        assert_eq!(self.h_proj_inverse.ncols(), r);

        let mut h = Array1::<f64>::zeros(x.nrows());
        for_each_row_chunk(x, p, |rows, start| {
            // Z_chunk = rows · U_S  ((end-start) × r).
            let z_chunk = gam_linalg::faer_ndarray::fast_ab(&rows, &self.u_s);
            // h_i = Σ_{a,b} Z_{ia} (H_proj⁻¹)_{ab} Z_{ib}.
            for (i, row_z) in z_chunk.outer_iter().enumerate() {
                let mut acc = 0.0;
                for (z_a, h_row) in row_z.iter().zip(self.h_proj_inverse.rows()) {
                    let mut inner = 0.0;
                    for (h_value, z_b) in h_row.iter().zip(row_z) {
                        inner += h_value * z_b;
                    }
                    acc += z_a * inner;
                }
                h[start + i] = acc;
            }
        });
        h
    }

    /// Euclidean projection onto the retained penalty/Hessian range used by
    /// this projected kernel: `P_S a = U_S U_Sᵀ a`.
    pub(crate) fn project_onto_subspace(&self, a: &Array1<f64>) -> Array1<f64> {
        let proj_a = gam_linalg::faer_ndarray::fast_atv(&self.u_s, a);
        gam_linalg::faer_ndarray::fast_av(&self.u_s, &proj_a)
    }
}

/// An orthonormal `p × r` basis `B` and the eigenvalues `σ` a mode-response kernel divides by on
/// it, `K = B · diag(1/σ) · Bᵀ` (gam#2765).
#[derive(Clone)]
pub struct InvertedSpan {
    pub(crate) basis: Array2<f64>,
    pub(crate) eigenvalues: Vec<f64>,
    /// An eigenvalue at or below this is not resolved from zero by the
    /// decomposition it came from.
    pub(crate) rounding_band: f64,
}

impl InvertedSpan {
    /// A span whose eigenvalues an eigensolver read off a formed matrix.
    pub(crate) fn from_eigenpairs(basis: Array2<f64>, eigenvalues: Vec<f64>) -> Self {
        let rounding_band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(&eigenvalues);
        Self {
            basis,
            eigenvalues,
            rounding_band,
        }
    }

    /// The active eigenpairs of an exact dense spectral operator, with the regularized eigenvalues
    /// its `solve` divides by. One read off a root resolves the softest to the root's own relative
    /// error, as [`InverseRoot::span`] does. Where an LLT proved a floor under
    /// `H`'s smallest eigenvalue, the computed one is at most its distance to that floor too high.
    /// A computed one below the floor is off by its own size, and the kernels were built from it:
    /// it keeps the eigensolver's band.
    pub(crate) fn from_dense_spectral(op: &DenseSpectralOperator) -> Option<Self> {
        let active: Vec<usize> = (0..op.n_dim).filter(|&j| op.active_mask[j]).collect();
        if active.is_empty() {
            return None;
        }
        let mut span = Self::from_eigenpairs(
            op.eigenvectors.select(ndarray::Axis(1), &active),
            active.iter().map(|&j| op.reg_eigenvalues[j]).collect(),
        );
        let softest = active
            .iter()
            .map(|&j| op.raw_eigenvalues[j])
            .fold(f64::INFINITY, f64::min);
        if let Some(root) = &op.root {
            span.rounding_band = softest * root.logdet_error;
        }
        if let Some(floor) = op.softest_floor.filter(|floor| softest > *floor) {
            span.rounding_band = span.rounding_band.min(softest - floor);
        }
        Some(span)
    }
}

/// `t₃ = vᵀ D_β M[v] v` along a unit `v`, at the provider's curvature scale, where `M` is the complete
/// operator the mode response inverts (gam#2765). A provider that declares no corrections has a
/// curvature that does not move with `β`, so its drift is zero and is not requested. Otherwise
/// the provider's first-order drift `−D_β M_logdet[v]` is applied along `v` without materializing
/// it, and [`ModeResponseMotion`] adds the motion `D_β C[−v]·v` of the stationarity
/// operator's difference `C` from the log-determinant operator, with the same sign and scale; with
/// no outer coordinate named it carries no explicit partial. When that difference moves but the
/// provider declares its motion not supplied, `t₃` is the log-determinant operator's share alone
/// and says so ([`CompletionShare::NotSupplied`]).
pub fn inner_mode_third_derivative(
    provider: &dyn HessianDerivativeProvider,
    direction: &Array1<f64>,
) -> Result<(f64, CompletionShare), String> {
    let mut image = Array1::<f64>::zeros(direction.len());
    if provider.has_corrections()
        && let Some(correction) = provider.first_along(direction)?
    {
        image += &correction.apply(direction);
    }
    let completion = match provider.mode_response_motion() {
        ModeResponseMotion::Constant => CompletionShare::Priced,
        ModeResponseMotion::NotSupplied => CompletionShare::NotSupplied,
        ModeResponseMotion::Supplied(motion) => {
            image += &motion(None, None, direction, direction)?;
            CompletionShare::Priced
        }
    };
    Ok((-direction.dot(&image), completion))
}

/// Whether Laplace's formula holds at the inner mode along its softest direction
/// ([`InnerModeFold`], #2765, #979). `span` is what the mode's response inverts, `curvature_scale`
/// the scale that it and `third_along` carry (`InnerSolution::rho_curvature_scale`), and
/// `third_along(v)` is `vᵀ D_β M[v] v` at that scale for a unit `v`. The softest eigenpair has the
/// smallest signed eigenvalue, so a span that isn't positive definite is refused by its rounding
/// band.
///
/// The verdict reads `σ` against that band alone. The third derivative `t₃` is only computed above
/// it, and only if `third_along` is given. It places the saddle, beyond which another start is
/// tried ([`InnerModeFold::saddle_crossing_displacement`], #3173).
pub(crate) fn grade_inner_mode_fold(
    span: &InvertedSpan,
    curvature_scale: f64,
    third_along: Option<&dyn Fn(&Array1<f64>) -> Result<(f64, CompletionShare), String>>,
) -> Result<InnerModeFold, String> {
    let softest = span
        .eigenvalues
        .iter()
        .enumerate()
        .min_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index)
        .ok_or_else(|| "the span the mode response inverts is empty".to_string())?;
    let sigma = span.eigenvalues[softest] / curvature_scale;
    let rounding_band = span.rounding_band / curvature_scale;
    let softest_direction = span.basis.column(softest).to_owned();
    let third_along = match third_along {
        Some(third_along) if sigma > rounding_band => third_along,
        _ => {
            return Ok(InnerModeFold {
                sigma,
                rounding_band,
                softest_direction,
                third_derivative: None,
                cubic_correction: None,
                completion: None,
            });
        }
    };
    let (third, completion) = third_along(&softest_direction)?;
    let third = third / curvature_scale;
    Ok(InnerModeFold {
        sigma,
        rounding_band,
        softest_direction,
        third_derivative: Some(third),
        cubic_correction: Some(5.0 * third * third / (24.0 * sigma.powi(3))),
        completion: Some(completion),
    })
}

impl ProjectedKktResidual {
    pub(crate) fn projected_into_reduced_range(
        &self,
        kernel: &PenaltySubspaceTrace,
    ) -> Result<Self, String> {
        match self.subspace {
            KktResidualSubspace::ReducedRange => Ok(self.clone()),
            KktResidualSubspace::ActiveProjected => {
                let reduced_residual = kernel.project_onto_subspace(&self.residual);
                let dropped = &self.residual - &reduced_residual;
                // When `r_A` may be reduced to `r_R = U_S U_Sᵀ r_A` before the correction
                // `−½ rᵀ K r`, `K = U_S H_proj⁻¹ U_Sᵀ`.
                //
                // `U_S` is the orthonormal eigenbasis of the full LAML Hessian `M` over its
                // identified range, the set kept in the cost's `½ log|M|₊` (#901). The dropped part
                // `(I − U_S U_Sᵀ) r_A` lies in `ker(M)` and `K` annihilates it, so a residual of
                // any size there may be dropped.
                //
                // Its size is not bounded by the KKT tolerance: in those directions a Newton step
                // is `r/σ`, far outside the trust region, and the inner solve leaves them unmoved
                // (gam#1040). Comparing it with `residual_tol` would refuse oversmoothed fits for
                // nothing.
                //
                // What must hold is that the dropped part is invisible to the kernel:
                // `U_Sᵀ(r_A − r_R)` is zero for an orthonormal `U_S`. A nonzero value means that
                // the kernel and the residual don't belong together, and then the reduction would
                // change the correction.
                let retained_leak = gam_linalg::faer_ndarray::fast_atv(&kernel.u_s, &dropped);
                let leak_inf = retained_leak
                    .iter()
                    .map(|value| value.abs())
                    .fold(0.0_f64, f64::max);
                let residual_inf = self
                    .residual
                    .iter()
                    .map(|value| value.abs())
                    .fold(0.0_f64, f64::max);
                // Orthonormal-projection round-off floor: `U_Sᵀ(I − U_S U_Sᵀ) r`
                // accumulates only `O(r_cols · ε · ‖r‖)` numerical noise, so a
                // relative floor of `1e-8·(1 + ‖r‖∞)` clears every well-formed
                // kernel by orders of magnitude while a genuinely non-orthonormal
                // `U_S` leaks `O(‖r‖)` and trips it.
                let leak_floor = 1e-8 * (1.0 + residual_inf);
                if leak_inf > leak_floor {
                    return Err(format!(
                        "projected KKT residual reduction leaks retained-range mass: \
                         |U_Sᵀ(r_A − r_R)|∞={leak_inf:.3e} > floor={leak_floor:.3e}; the \
                         reduced-range kernel U_S is not orthonormal or is desynced from the \
                         residual, so projecting r_A onto range(U_S) would change the IFT \
                         correction −½ rᵀ U_S H_proj⁻¹ U_Sᵀ r instead of leaving it invariant"
                    ));
                }
                let mut reduced = Self::from_reduced_range(reduced_residual);
                reduced.residual_tol = self.residual_tol;
                reduced.free_rank = self.free_rank;
                Ok(reduced)
            }
        }
    }

    /// The KKT-stationarity tolerance the inner solver applied at the
    /// producing iterate. Returns `None` when the residual was built
    /// from a legacy site that hasn't been threaded yet; downstream
    /// consumers should substitute `f64::NAN` in that case.
    pub fn residual_tol(&self) -> Option<f64> {
        self.residual_tol
    }

}

/// The fixed-β penalty terms of the ρ coordinates, each measured from the
/// coordinate's root-space anchor `c_k` (zero for an ordinary penalty, the
/// off-face component for one projected onto an active face, gam#4170).
pub(crate) struct PenaltyEnergies {
    /// `½ λ_k ‖R_k β − c_k‖²`, which is also its own derivative by `ρ_k = ln λ_k`.
    pub(crate) rho_rates: Vec<f64>,
    /// `λ_k R_kᵀ (R_k β − c_k)`, the β-score of each energy.
    pub(crate) scores: Vec<Array1<f64>>,
}

impl PenaltyEnergies {
    pub(crate) fn new(
        lambdas: &[f64],
        coords: &[PenaltyCoordinate],
        beta: &Array1<f64>,
    ) -> Result<Self, String> {
        if lambdas.len() != coords.len() {
            return Err(format!(
                "{} smoothing weights for {} penalty coordinates",
                lambdas.len(),
                coords.len()
            ));
        }
        let mut rho_rates = Vec::with_capacity(coords.len());
        let mut scores = Vec::with_capacity(coords.len());
        for (idx, (coord, &lambda)) in coords.iter().zip(lambdas).enumerate() {
            let rate = 0.5 * lambda * coord.quadratic(beta, 1.0);
            let score = coord.apply_penalty(beta, lambda);
            if !rate.is_finite() || score.iter().any(|value| !value.is_finite()) {
                return Err(format!(
                    "penalty coordinate {idx} at lambda {lambda} has a non-finite energy or score"
                ));
            }
            rho_rates.push(rate);
            scores.push(score);
        }
        Ok(Self { rho_rates, scores })
    }
}
