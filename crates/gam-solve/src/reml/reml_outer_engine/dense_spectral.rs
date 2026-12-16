use super::*;

// ═══════════════════════════════════════════════════════════════════════════
//  Dense spectral HessianFactorization implementation
// ═══════════════════════════════════════════════════════════════════════════

/// Dense spectral Hessian operator using eigendecomposition.
///
/// Computes logdet, trace, and solve from a single eigendecomposition,
/// guaranteeing spectral consistency. Indefinite or near-singular eigenvalues
/// are handled via smooth spectral regularization `r_ε(σ)` rather than hard
/// clamping, ensuring that logdet and inverse use the same smooth mapping.
pub struct DenseSpectralOperator {
    /// Regularized eigenvalues: `r_ε(σ_i)` for each raw eigenvalue `σ_i`.
    pub(crate) reg_eigenvalues: Vec<f64>,
    /// Per-eigenvalue mask: `true` if the eigenpair participates in all
    /// traces, solves, and logdet contributions.  Under
    /// [`PseudoLogdetMode::Smooth`] every entry is `true`.  Under
    /// [`PseudoLogdetMode::HardPseudo`] entries with
    /// `σ_j ≤ max(ε, p·ε_mach·‖H‖₂)` (`gam_linalg::roundoff::symmetric_spectrum_rounding_band`) are `false`,
    /// so the numerical null space is excluded consistently from
    /// `log|H|_+`, its gradient, its cross-traces, AND `H⁻¹` solves
    /// (`H⁺` on the active subspace).
    pub(crate) active_mask: Vec<bool>,
    /// Eigenvectors of H (columns).
    pub(crate) eigenvectors: Array2<f64>,
    /// Precomputed: W = U diag(1/√r_ε(σ)) for efficient traces.
    /// trace(H⁻¹ A) = Σ (AW ⊙ W)
    pub(crate) w_factor: Array2<f64>,
    /// Precomputed kernel K_ab = 1 / (r_a r_b) for exact H⁻¹ cross traces in
    /// the eigenbasis.
    pub(crate) hinv_cross_kernel: Array2<f64>,
    /// Precomputed: G = U diag(1/√(√(σ² + 4ε²))) for logdet gradient traces.
    /// trace(G_ε(H) A) = Σ (AG ⊙ G) where G_ε uses φ'(σ) = 1/√(σ² + 4ε²).
    pub(crate) g_factor: Array2<f64>,
    /// Precomputed divided-difference kernel Γ for exact logdet Hessian cross traces
    /// in the eigenbasis.
    pub(crate) logdet_hessian_kernel: Array2<f64>,
    /// Precomputed log-determinant: Σ ln(r_ε(σ_i)).
    pub(crate) cached_logdet: f64,
    pub(crate) projected_factor_cache: ProjectedFactorCache,
    /// Full dimension.
    pub(crate) n_dim: usize,
    /// Raw (unregularized) eigenvalues σ_i of H, in eigenpair order. These can
    /// come from the assembled matrix or its root SVD. The fused
    /// second-order reductions need `σ` itself (not `r_ε(σ)`) to reassociate
    /// the logdet-Hessian diagonal cancellation-free.
    pub(crate) raw_eigenvalues: Vec<f64>,
    /// The spectral regularization scale ε used to build every kernel.
    pub(crate) epsilon: f64,
    /// The root this operator was priced from (#2959 D2). `None` for one from an
    /// eigendecomposition, whose eigenvalues carry the band `p·ε·‖H‖₂` instead.
    pub(crate) root: Option<HessianRoot>,
    /// `log|H|` and its componentwise forward-error bound from an LLT of the
    /// same matrix, installed by [`Self::with_cholesky_logdet`] only when that
    /// bound is tighter than the eigensolver's Weyl bound (#1561). `None` for
    /// every other operator.
    pub(crate) factored_logdet: Option<(f64, f64)>,
    /// A proved lower bound on `H`'s smallest eigenvalue, positive, from the same LLT.
    /// `None` where no LLT proved one.
    pub(crate) softest_floor: Option<f64>,
}

/// What an operator priced from a root `B = UΣVᵀ` of `H = BᵀB` keeps of that root
/// beside `Σ²` and `V`.
pub(crate) struct HessianRoot {
    /// The rounding band of the singular values, every one of which exceeds it.
    pub(crate) band: f64,
    /// `U`, one row per row of `B` and one column per mode, in eigenpair order.
    pub(crate) left: Array2<f64>,
    /// Per penalty, the rows of `B` that are its `√λ·R` and that `λ`; `None` for a
    /// penalty at `λ = 0`, which has none.
    pub(crate) penalties: Vec<Option<(std::ops::Range<usize>, f64)>>,
}

impl DenseSpectralOperator {
    /// Create from a symmetric matrix (may be indefinite or singular).
    ///
    /// The eigendecomposition is computed once. Eigenvalues are smoothly
    /// regularized via `r_ε(σ)`. All subsequent operations (logdet, trace,
    /// solve) use the regularized spectrum, ensuring mathematical consistency.
    pub fn from_symmetric(h: &Array2<f64>) -> Result<Self, String> {
        Self::from_symmetric_with_mode(h, PseudoLogdetMode::Smooth)
    }

    /// Variant of [`from_symmetric`](Self::from_symmetric) that selects the
    /// log-determinant convention.
    ///
    /// See [`PseudoLogdetMode`] for the derivation and the exact set of
    /// kernels that differ between the modes. At a high level: `Smooth` keeps
    /// every eigenpair in play with a soft floor; `HardPseudo` masks a
    /// numerical null space; and `PositiveDefinite` rejects any non-positive
    /// eigenvalue and uses the exact, unregularized positive spectrum.
    pub fn from_symmetric_with_mode(
        h: &Array2<f64>,
        mode: PseudoLogdetMode,
    ) -> Result<Self, String> {
        Self::from_symmetric_with_rank_policy(h, mode, None)
    }

    /// Exact pseudodeterminant on a structurally identified coefficient span.
    /// Rank is supplied by the unscaled design and penalty roots, never by
    /// comparing unrelated smoothing strengths in the penalized Hessian.
    pub(crate) fn from_symmetric_with_structural_rank(
        h: &Array2<f64>,
        rank: usize,
    ) -> Result<Self, String> {
        Self::from_symmetric_with_rank_policy(h, PseudoLogdetMode::PositiveDefinite, Some(rank))
    }

    /// Rank of `H`'s numerically identified subspace (#2901 V22).
    ///
    /// An eigenvalue is resolved when it exceeds `H`'s rounding band
    /// `p·ε·‖H‖₂`, the band the PIRLS minimum-norm solve identifies
    /// coefficients at. `H = XᵀWX + S_λ` with both terms PSD has
    /// `null(H) ⊆ null(S_λ)`, so the rank never falls below `rank(S_λ)`: where
    /// the band claims more nullity than the penalty has, the largest positive
    /// eigenvalues count too (#2748).
    pub fn identified_rank(eigenvalues: &[f64], penalty_rank: usize) -> usize {
        let rounding_band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(eigenvalues);
        let resolved = eigenvalues
            .iter()
            .filter(|&&sigma| sigma > rounding_band)
            .count();
        let positive = eigenvalues.iter().filter(|&&sigma| sigma > 0.0).count();
        resolved.max(penalty_rank.min(positive))
    }

    /// Exact pseudodeterminant on `H`'s numerically identified subspace: the
    /// top [`identified_rank`](Self::identified_rank) eigenpairs, with exact
    /// kernels and no spectral floor, so `log|H|₊`, its traces and `H⁺` solves
    /// are one object (#2901 V22). Every discarded eigenvalue lies inside the
    /// rounding band, so only material indefiniteness is refused.
    pub(crate) fn from_symmetric_on_identified_subspace(
        h: &Array2<f64>,
        penalty_rank: usize,
    ) -> Result<Self, String> {
        use faer::Side;

        let n = h.nrows();
        if n != h.ncols() {
            return Err(RemlError::DimensionMismatch {
                reason: format!(
                    "HessianFactorization: expected square matrix, got {}×{}",
                    n,
                    h.ncols()
                ),
            }
            .into());
        }
        let (eigenvalues, eigenvectors) = h
            .eigh(Side::Lower)
            .map_err(|e| format!("Eigendecomposition failed: {e}"))?;
        let rank = Self::identified_rank(
            eigenvalues.as_slice().ok_or_else(|| {
                "dense spectral pseudo-logdet: the eigenvalue array is not contiguous".to_string()
            })?,
            penalty_rank,
        );
        Self::from_eigenpairs(
            eigenvalues,
            eigenvectors,
            PseudoLogdetMode::PositiveDefinite,
            Some(rank),
        )
    }

    fn from_symmetric_with_rank_policy(
        h: &Array2<f64>,
        mode: PseudoLogdetMode,
        structural_rank: Option<usize>,
    ) -> Result<Self, String> {
        use faer::Side;

        let n = h.nrows();
        if n != h.ncols() {
            return Err(RemlError::DimensionMismatch {
                reason: format!(
                    "HessianFactorization: expected square matrix, got {}×{}",
                    n,
                    h.ncols()
                ),
            }
            .into());
        }

        let (eigenvalues, eigenvectors) = h
            .eigh(Side::Lower)
            .map_err(|e| format!("Eigendecomposition failed: {e}"))?;

        Self::from_eigenpairs(eigenvalues, eigenvectors, mode, structural_rank)
    }

    pub(crate) fn from_eigenpairs(
        eigenvalues: Array1<f64>,
        eigenvectors: Array2<f64>,
        mode: PseudoLogdetMode,
        structural_rank: Option<usize>,
    ) -> Result<Self, String> {
        let n = eigenvalues.len();
        if eigenvectors.dim() != (n, n) {
            return Err("spectral Hessian eigenpair dimensions disagree".to_string());
        }

        let structural_mask = if let Some(rank) = structural_rank {
            if rank > n {
                return Err(format!(
                    "Hessian structural rank {rank} exceeds dimension {n}"
                ));
            }
            let mut indices: Vec<usize> = (0..n).collect();
            indices.sort_by(|&a, &b| eigenvalues[b].total_cmp(&eigenvalues[a]));
            let mut mask = vec![false; n];
            for index in indices.into_iter().take(rank) {
                mask[index] = true;
            }
            // Structural aliases account only for roundoff-sized eigenvalues: an
            // excluded eigenvalue outside `H`'s rounding band is curvature
            // `identified_rank` would keep, so it is refused rather than dropped.
            // A negative saddle direction must not be discarded in favor of a
            // tiny positive numerical alias when selecting the retained rank.
            let rounding_band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(eigenvalues.as_slice().ok_or_else(|| {
                "dense spectral pseudo-logdet: the eigenvalue array is not contiguous".to_string()
            })?);
            for (index, &value) in eigenvalues.iter().enumerate() {
                if !mask[index] && value.abs() > rounding_band {
                    return Err(format!(
                        "Hessian excluded structural alias has resolved curvature {value:.6e} (outside H's rounding band p*eps*||H||_2 = {rounding_band:.6e})"
                    ));
                }
            }
            Some(mask)
        } else {
            None
        };

        // A Laplace approximation is defined at a local mode, whose observed
        // penalized Hessian is positive definite on the fitted coefficient
        // space. Do not turn a saddle into a different objective by discarding
        // its negative directions, and do not floor an identifiable positive
        // direction out of the implicit mode response.
        if mode == PseudoLogdetMode::PositiveDefinite {
            for (index, &sigma) in eigenvalues.iter().enumerate() {
                if structural_mask.as_ref().is_some_and(|mask| !mask[index]) {
                    continue;
                }
                if !sigma.is_finite() || sigma <= 0.0 {
                    return Err(format!(
                        "positive-definite Hessian required for Laplace evaluation: \
                         eigenvalue {index} is {sigma:.6e}"
                    ));
                }
            }
        }
        // epsilon=0 makes every existing spectral formula exact on a strictly
        // positive spectrum: r_0(sigma)=sigma, phi'(sigma)=1/sigma, and the
        // divided-difference kernel is -1/(sigma_a sigma_b).
        let epsilon = if mode == PseudoLogdetMode::PositiveDefinite {
            0.0
        } else {
            spectral_epsilon(eigenvalues.as_slice().ok_or_else(|| {
                "dense spectral pseudo-logdet: the eigenvalue array is not contiguous".to_string()
            })?)
        };

        // `active[j]` selects which eigenpairs participate in every trace
        // and in the cached logdet.
        //
        // `Smooth` is the regularized full-spectrum mode: every eigenpair stays
        // active and singular directions are handled only through
        // `r_ε(σ)`. The standard dense REML/LAML assemblies do not use it: they
        // price H on its identified subspace
        // (`from_symmetric_on_identified_subspace`, #2901 V22).
        //
        // `HardPseudo` is the identified-subspace mode: numerically singular
        // eigenpairs are excluded consistently from logdet, traces, and solves.
        // Families that need exact pseudo-determinant behaviour opt into this
        // mode explicitly through `pseudo_logdet_mode()`.
        //
        // The exclusion floor is `max(ε, p·ε_mach·‖H‖₂)`: the smooth
        // regularization scale or `H`'s rounding band (`gam_linalg::roundoff::symmetric_spectrum_rounding_band`, the band
        // `identified_rank` resolves eigenvalues at), whichever is larger. An
        // eigenvalue at or below it is not resolved from zero by the decomposition
        // that produced it, so it is excluded from the logdet, the traces and `H⁺`
        // alike; an eigenvalue above it is curvature and stays.
        let rounding_band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(eigenvalues.as_slice().ok_or_else(|| {
            "dense spectral pseudo-logdet: the eigenvalue array is not contiguous".to_string()
        })?);
        let active: Vec<bool> = structural_mask.unwrap_or_else(|| match mode {
            PseudoLogdetMode::Smooth | PseudoLogdetMode::PositiveDefinite => {
                vec![true; n]
            }
            PseudoLogdetMode::HardPseudo => {
                let floor = epsilon.max(rounding_band);
                eigenvalues.iter().map(|&s| s > floor).collect()
            }
        });

        // Apply smooth regularization to all eigenvalues (even inactive ones:
        // `reg_eigenvalues[j]` is still consulted by `trace_hinv_product`
        // when using `w_factor[:, j]`, but we zero-out `w_factor[:, j]` for
        // inactive eigenpairs so those entries never enter any sum).
        let reg_eigenvalues: Vec<f64> = eigenvalues
            .iter()
            .map(|&sigma| spectral_regularize(sigma, epsilon))
            .collect();

        // Build W factor for traces: W[:, j] = u_j / sqrt(r_ε(σ_j)) on
        // active eigenpairs, 0 otherwise.
        let mut w_factor = Array2::zeros((n, n));
        for j in 0..n {
            if !active[j] {
                continue;
            }
            let scale = 1.0 / reg_eigenvalues[j].sqrt();
            for row in 0..n {
                w_factor[[row, j]] = eigenvectors[[row, j]] * scale;
            }
        }

        let mut hinv_cross_kernel = Array2::zeros((n, n));
        for a in 0..n {
            if !active[a] {
                continue;
            }
            let inv_ra = 1.0 / reg_eigenvalues[a];
            for b in 0..n {
                if !active[b] {
                    continue;
                }
                hinv_cross_kernel[[a, b]] = inv_ra / reg_eigenvalues[b];
            }
        }

        // Build G factor for logdet gradient traces: G[:, j] = u_j / sqrt(√(σ_j² + 4ε²))
        // φ'(σ) = 1/√(σ² + 4ε²), so we need 1/√(φ'(σ)) = (σ² + 4ε²)^{1/4}
        // Actually: tr(G_ε A) = Σ_j φ'(σ_j) u_jᵀ A u_j = Σ (AG ⊙ G)
        // where G[:, j] = u_j · √(φ'(σ_j)) = u_j / (σ_j² + 4ε²)^{1/4}
        let four_eps_sq = 4.0 * epsilon * epsilon;
        let mut g_factor = Array2::zeros((n, n));
        for j in 0..n {
            if !active[j] {
                continue;
            }
            let sigma = eigenvalues[j];
            let phi_prime = 1.0 / (sigma * sigma + four_eps_sq).sqrt();
            let scale = phi_prime.sqrt();
            for row in 0..n {
                g_factor[[row, j]] = eigenvectors[[row, j]] * scale;
            }
        }

        let mut logdet_hessian_kernel = Array2::zeros((n, n));
        let sqrt_disc: Vec<f64> = eigenvalues
            .iter()
            .map(|&s| (s * s + four_eps_sq).sqrt())
            .collect();
        for a in 0..n {
            if !active[a] {
                continue;
            }
            let sigma_a = eigenvalues[a];
            let sqrt_a = sqrt_disc[a];
            for b in 0..n {
                if !active[b] {
                    // A kept eigenvalue moves at second order through every other
                    // eigenvector, the discarded ones included:
                    // `σ̈_a ∋ 2 Σ_b (u_aᵀḢu_b)²/(σ_a − σ_b)`. Between two kept pairs
                    // the two shares combine into the divided difference below; a
                    // discarded `b` prices no share of its own, so the kept one
                    // stands alone. A discarded eigenvalue inside the rounding band
                    // is an exact zero of `H`.
                    let sigma_b = if eigenvalues[b].abs() <= rounding_band {
                        0.0
                    } else {
                        eigenvalues[b]
                    };
                    let coupling = 1.0 / (sqrt_a * (sigma_a - sigma_b));
                    logdet_hessian_kernel[[a, b]] = coupling;
                    logdet_hessian_kernel[[b, a]] = coupling;
                    continue;
                }
                logdet_hessian_kernel[[a, b]] = if a == b {
                    -sigma_a / (sqrt_a * sqrt_a * sqrt_a)
                } else {
                    let sigma_b = eigenvalues[b];
                    let sqrt_b = sqrt_disc[b];
                    -(sigma_a + sigma_b) / (sqrt_a * sqrt_b * (sqrt_a + sqrt_b))
                };
            }
        }

        // Precompute logdet: Σ_{active} ln(r_ε(σ_i)).
        let cached_logdet: f64 = reg_eigenvalues
            .iter()
            .zip(active.iter())
            .filter_map(|(&v, &act)| if act { Some(v.ln()) } else { None })
            .sum();

        Ok(Self {
            reg_eigenvalues,
            active_mask: active,
            eigenvectors,
            w_factor,
            hinv_cross_kernel,
            g_factor,
            logdet_hessian_kernel,
            cached_logdet,
            projected_factor_cache: ProjectedFactorCache::default(),
            n_dim: n,
            raw_eigenvalues: eigenvalues.to_vec(),
            epsilon,
            root: None,
            factored_logdet: None,
            softest_floor: None,
        })
    }

    /// This operator with `log|H|` priced by an LLT of `h`, the matrix it
    /// decomposes, wherever the LLT's forward-error bound is the tighter one
    /// (#1561).
    ///
    /// A backward-stable eigensolver perturbs `H` normwise, `‖E‖₂ ≤ p·ε·‖H‖₂`, so
    /// on a graded Hessian (a smoothing strength of `10¹⁰` beside unit data
    /// curvature) every small eigenvalue carries an absolute error of order
    /// `ε·‖H‖₂` and `Σ ln σ_i` moves by `p·ε·‖H‖₂·Σ 1/σ_i`: measured at `1.3·10⁻⁷`
    /// on the survival Weibull AFT curved arm, where the LLT of the same matrix
    /// reproduces warm- and cold-started modes to `5·10⁻¹³`. The LLT's error is
    /// componentwise, `|δH| ≤ γ_(p+1)·|L||Lᵀ|` (Higham, Thm 10.3), so diagonal
    /// grading costs it nothing (`DenseCholeskyOperator`'s bound).
    ///
    /// Only the value changes. Traces, solves and the logdet derivatives stay on
    /// the eigenpairs, whose cancellation-free rail forms need them; both price
    /// the one `Σ ln r_ε(σ_i)`. Admitted only for a fully active spectrum on a
    /// positive-definite `H`; any other operator is returned unchanged, as is one
    /// whose LLT fails or whose bound is not the tighter.
    ///
    /// A smooth spectrum (`ε > 0`) prices `ln r_ε(σ) = ln σ + δ(σ)`, with
    /// `δ(σ) = ln(r_ε(σ)/σ) ≈ ε²/σ²` for `σ ≫ ε`. Its value is then the LLT's
    /// `ln|H|` plus `Σ δ(σ_i)` from the eigenvalues, and its bound adds what the
    /// eigenvalues' own rounding band moves `Σ δ` by, `Σ |δ'(σ_i)|·band`, so the
    /// smooth criterion stays exactly the one its traces differentiate. Without
    /// it the smooth mode published only the normwise Weyl bound, which a
    /// diagonal rescaling of one coefficient moves while the criterion does not:
    /// a binomial location-scale noise covariate recorded in units 1000× smaller
    /// grew it from 5.3e-11 to 6.1e-2 and the outer search stopped on a coarser
    /// rung at a different point (gam#3879).
    ///
    /// The LLT also bounds the softest eigenvalue from below. It is exact for
    /// `LLᵀ = H + δH` with `‖L⁻¹ δH L⁻ᵀ‖₂` at most its log-determinant error `δ`, so
    /// `H ⪰ (1 − δ)·LLᵀ`, whose smallest eigenvalue is at least
    /// `(1 − δ)/‖L⁻¹‖_F²`. With `δ < 1` that proves `H` positive definite where the
    /// eigensolver's band `p·ε·‖H‖₂` is above its smallest eigenvalue.
    pub fn with_cholesky_logdet(mut self, h: &Array2<f64>) -> Self {
        if !self.active_mask.iter().all(|&active| active) || h.nrows() != self.n_dim {
            return self;
        }
        let Ok(factor) = DenseCholeskyOperator::from_positive_definite(h) else {
            return self;
        };
        let (Some(cholesky_error), Some(spectral_error)) =
            (factor.logdet_forward_error(), self.logdet_forward_error())
        else {
            return self;
        };
        let inverse_trace: f64 = factor.inverse_root.iter().map(|entry| entry * entry).sum();
        self.softest_floor = Some((1.0 - cholesky_error) / inverse_trace)
            .filter(|floor| floor.is_finite() && *floor > 0.0);
        let (smoothing, smoothing_error) = if self.epsilon == 0.0 {
            (0.0, 0.0)
        } else {
            if self.raw_eigenvalues.iter().any(|&sigma| !(sigma > 0.0)) {
                return self;
            }
            let band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(&self.raw_eigenvalues);
            let epsilon = self.epsilon;
            let mut smoothing = 0.0_f64;
            let mut smoothing_error = 0.0_f64;
            for &sigma in &self.raw_eigenvalues {
                let regularized = spectral_regularize(sigma, epsilon);
                smoothing += (regularized / sigma).ln();
                // δ'(σ) = r'(σ)/r(σ) − 1/σ with r'(σ) = ½(1 + σ/√(σ² + 4ε²)).
                let slope = 0.5 * (1.0 + sigma / sigma.hypot(2.0 * epsilon));
                smoothing_error += (slope / regularized - sigma.recip()).abs() * band;
            }
            (smoothing, smoothing_error)
        };
        let bound = cholesky_error + smoothing_error;
        let value = factor.cached_logdet + smoothing;
        if bound < spectral_error && value.is_finite() && bound.is_finite() {
            self.factored_logdet = Some((value, bound));
        }
        self
    }

    /// This operator as priced from `root`.
    pub(crate) fn with_root(mut self, root: HessianRoot) -> Self {
        self.root = Some(root);
        self
    }

    /// Penalty `penalty`'s rows `U_k` of the root's left factor, or `None` unless this
    /// operator was priced from a root that carried it at exactly `λ = scale`.
    pub(crate) fn root_penalty_rows(
        &self,
        penalty: usize,
        scale: f64,
    ) -> Option<ndarray::ArrayView2<'_, f64>> {
        let root = self.root.as_ref()?;
        let (rows, lambda) = root.penalties.get(penalty)?.as_ref()?;
        (*lambda == scale).then(|| root.left.slice(ndarray::s![rows.clone(), ..]))
    }

    /// Penalty `penalty`'s per-mode terms of `tr(H⁻¹·λ S)` at `λ = scale`, read off
    /// the root's left singular vectors: `λ·v_jᵀ S v_j / σ_j = ‖U_k[:, j]‖²`.
    ///
    /// The same terms formed from the eigenvectors, `λ·g_jᵀ S g_j`, carry `v_j`'s
    /// error through `√λ·R` and divide it by `σ_j`. On #2959 M4's fixture that put
    /// the analytic `½log|H|` gradient 2.595e-3 from its central difference at
    /// ρ₁ = 17.2 (lane probe job 1220428), with a penalty railed at λ = 2.95e7
    /// beside a mode at σ ≈ 3e-7.
    pub(crate) fn root_penalty_mode_terms(&self, penalty: usize, scale: f64) -> Option<Array1<f64>> {
        let rows = self.root_penalty_rows(penalty, scale)?;
        Some(rows.mapv(|value| value * value).sum_axis(ndarray::Axis(0)))
    }

    /// Per-mode terms `λ·g_jᵀ S g_j` of `tr(G_ε·λ S)` for a block-local penalty,
    /// from the root's left singular vectors when this operator was priced from
    /// the root at this `λ`, else from the eigenvectors.
    fn penalty_mode_terms(
        &self,
        penalty: usize,
        s_block: &Array2<f64>,
        start: usize,
        end: usize,
        scale: f64,
    ) -> Array1<f64> {
        if let Some(terms) = self.root_penalty_mode_terms(penalty, scale) {
            return terms;
        }
        let g_block = self.g_factor.slice(ndarray::s![start..end, ..]);
        let sg = s_block.dot(&g_block);
        Array1::from_shape_fn(self.n_dim, |mode| {
            scale
                * sg.column(mode)
                    .iter()
                    .zip(g_block.column(mode).iter())
                    .map(|(&a, &b)| a * b)
                    .sum::<f64>()
        })
    }

    #[inline]
    pub(crate) fn rotate_to_eigenbasis(&self, matrix: &Array2<f64>) -> Array2<f64> {
        let left = gam_linalg::faer_ndarray::fast_atb(&self.eigenvectors, matrix);
        gam_linalg::faer_ndarray::fast_ab(&left, &self.eigenvectors)
    }

    /// Factor `F` satisfying `trace(G_epsilon(H) A) = trace(F^T A F)`.
    ///
    /// Structured row-local operators use this to contract the logdet-gradient
    /// trace directly in row space without forming `A F` in coefficient space.
    pub fn logdet_gradient_factor(&self) -> &Array2<f64> {
        &self.g_factor
    }

    /// Cancellation-free logdet-gradient reduction for a SQUARE FULL-RANK block
    /// penalty: computes `tr(G_ε(H)·λ_k S_k) − rank(S_k)` with the `−rank`
    /// subtraction distributed across eigenpairs.
    ///
    /// The ρ_k-gradient of the LAML `½·log|H|` cost carries the term
    /// `½·(tr(G_ε(H)·λ_k S_k) − ∂_{ρ_k} log|S(λ)|₊)`.  For a penalty coordinate
    /// whose block is the SOLE penalty of its span the det derivative is the
    /// exact integer `rank(S_k)`, and at the over-smoothing rail (λ_k → ∞,
    /// H ≈ λ_k S_k) the trace `tr(G_ε(H)·λ_k S_k) → rank(S_k)` so the difference
    /// of the two aggregate quantities catastrophically cancels — the surviving
    /// O(1/λ_k) gradient is then set by the last few bits of a `rank`-sized sum,
    /// which drift with the host's FMA/SIMD summation order.  Reforming the
    /// subtraction eigenpair-by-eigenpair keeps every intermediate at the true
    /// O(1/λ_k) scale, so the result is host-arithmetic-independent.
    ///
    /// Uses the identity, valid ONLY when the block is square and full rank
    /// (`end − start == rank(S_k)`), so the range projection `P_k` of `S_k` is
    /// the block-coordinate identity:
    ///
    /// ```text
    ///   tr(G_ε λ_k S_k) − rank = Σ_j [ λ_k · (g_jᵀ S_k g_j) − Σ_{i∈block} u_j[i]² ]
    /// ```
    ///
    /// where `g_j = g_factor[:, j] = √φ'(σ_j)·u_j` and `u_j = eigenvectors[:, j]`.
    /// The aggregate `Σ_j Σ_{i∈block} u_j[i]² = Σ_{i∈block} ‖U[i,:]‖² = width =
    /// rank` holds for ANY eigenbasis (the rows of the full orthogonal `U` are
    /// unit-norm, mask or no mask), so this is valid under a masked numerical
    /// null space too (`active_rank() < dim()`, `HardPseudo`): the `−rank`
    /// distribution runs over the complete (unmasked) `eigenvectors`, while the
    /// `+` trace reads `g_factor`, which is zeroed on the masked eigenpairs, so
    /// the fused value is `trace_active − rank` — exactly the active-subspace
    /// trace minus the integer rank the masked naive path pairs, and still
    /// cancellation-free (the masked pairs add only the non-negative lump
    /// `0 − Σ_{i∈block} u_j[i]²`). The `first ≈ rank` gate at the call site is
    /// what certifies the block is a proportional singleton whose det derivative
    /// is the integer rank.
    pub(crate) fn fused_logdet_gradient_minus_rank_full_block(
        &self,
        penalty: usize,
        s_block: &Array2<f64>,
        start: usize,
        end: usize,
        scale: f64,
    ) -> f64 {
        let u_block = self.eigenvectors.slice(ndarray::s![start..end, ..]);
        let trace_terms = self.penalty_mode_terms(penalty, s_block, start, end, scale);
        let mut fused = 0.0;
        for j in 0..self.n_dim {
            let p_term: f64 = u_block.column(j).iter().map(|&u| u * u).sum();
            fused += trace_terms[j] - p_term;
        }
        fused
    }

    /// Cancellation-free logdet-gradient reduction for a RANK-DEFICIENT singleton
    /// penalty block: computes `tr(G_ε(H)·λ_k S_k) − rank(S_k)` for a block whose
    /// penalty `S_k` has a structural null space (`rank(S_k) < end − start`, e.g.
    /// a spline curvature / difference penalty).
    ///
    /// [`fused_logdet_gradient_minus_rank_full_block`] distributes the `−rank`
    /// subtraction over the block-coordinate identity `P_block`, whose trace is
    /// the block WIDTH.  That equals the det derivative `∂_{ρ_k} log|λ_k S_k|₊ =
    /// rank(S_k)` ONLY when the block is full rank (`width = rank`).  For a
    /// rank-deficient block the det derivative is still the integer `rank(S_k)`
    /// (a proportional singleton `log|λ_k S_k|₊ = rank·ρ_k + const`) but
    /// `tr(P_block) = width > rank`, so the full-block fusion over-subtracts.
    ///
    /// The correct per-eigenpair `−rank` distribution is the ORTHOGONAL
    /// PROJECTOR `P_{S_k} = Q Qᵀ` onto `range(S_k)` (with `Q` the orthonormal
    /// range basis, `QᵀQ = I_r`), because
    /// `Σ_j (u_j^{blk})ᵀ P_{S_k} (u_j^{blk}) = tr(P_{S_k}·I_block) = rank(S_k)`
    /// over the complete eigenbasis.  So per eigenpair
    ///
    /// ```text
    ///   fused += λ_k·(g_jᵀ S_k g_j) − ‖Qᵀ u_j^{blk}‖²
    /// ```
    ///
    /// is `tr(G_ε λ_k S_k) − rank(S_k)` reassociated with the subtraction matched
    /// eigenpair-by-eigenpair.  At the over-smoothing rail the `+` term (mass of
    /// `G_ε λ_k S_k` on eigendirection `j`) and the `−` term (mass of `u_j` in
    /// `range(S_k)`) each approach the same per-pair value, so their difference
    /// stays at the true O(1/λ_k) scale and never emerges from the last bits of a
    /// rank-sized aggregate — exactly as in the full-rank fusion, of which this
    /// is the strict generalization (`P_{S_k} = P_block` when `width = rank`).
    ///
    /// The `Σ_j ‖Qᵀ u_j^blk‖² = tr(P_{S_k}) = rank` identity holds for ANY
    /// eigenbasis (`Σ_j u_j u_jᵀ = I` over the complete, unmasked `eigenvectors`),
    /// so this is valid under a masked numerical null space too
    /// (`active_rank() < dim()`, `HardPseudo`): the `+` trace reads the masked
    /// `g_factor`, so the fused value is the active-subspace trace minus the
    /// integer rank, matching the masked naive pairing and cancellation-free.
    /// Callers gate only on the det derivative being the integer rank
    /// (proportional singleton, so `−rank` is the exact det pairing).
    pub(crate) fn fused_logdet_gradient_minus_rank_from_root_chart(
        &self,
        penalty: usize,
        s_block: &Array2<f64>,
        range_root: &Array2<f64>,
        start: usize,
        end: usize,
        scale: f64,
    ) -> f64 {
        use gam_linalg::faer_ndarray::FaerQr;
        let width = end - start;
        assert_eq!(
            range_root.ncols(),
            width,
            "penalty range root width must match its block chart"
        );
        let structural_rank = range_root.nrows();
        let (range_q, _) = range_root
            .t()
            .to_owned()
            .qr()
            .expect("canonical penalty root QR");
        assert_eq!(
            range_q.ncols(),
            structural_rank,
            "canonical penalty root rows must be structurally independent"
        );

        let u_block = self.eigenvectors.slice(ndarray::s![start..end, ..]);
        let trace_terms = self.penalty_mode_terms(penalty, s_block, start, end, scale);
        // Range coordinates of every eigenvector's block restriction:
        // `qt_u[:, j] = Qᵀ u_j^{blk}` (r × n), so `‖qt_u[:, j]‖²` is the mass of
        // `u_j^{blk}` inside `range(S_k)` — the per-eigenpair `−rank` share.
        let mut qt_u = Array2::<f64>::zeros((structural_rank, self.n_dim));
        for out_row in 0..structural_rank {
            for j in 0..self.n_dim {
                let mut acc = 0.0;
                for local in 0..width {
                    acc += range_q[[local, out_row]] * u_block[[local, j]];
                }
                qt_u[[out_row, j]] = acc;
            }
        }

        let mut fused = 0.0;
        for j in 0..self.n_dim {
            let p_term: f64 = qt_u.column(j).iter().map(|&v| v * v).sum();
            fused += trace_terms[j] - p_term;
        }
        fused
    }

    /// General cancellation-free logdet-gradient reduction for a SINGLETON penalty
    /// coordinate whose det derivative `det1[k] = λ_k·tr(S_λ⁺ S_k)` is FRACTIONAL —
    /// the joint-normalizer case (`log|Σ_l λ_l S_l|₊`) that arises when penalty
    /// blocks overlap (a full-span stabilization ridge, coalesced same-span pairs,
    /// or any post-reparam coupling). Neither the block-indicator fusion
    /// ([`fused_logdet_gradient_minus_rank_full_block`]) nor the range-projector
    /// fusion ([`fused_logdet_gradient_minus_rank_from_root_chart`]) applies there,
    /// because both distribute an INTEGER `−rank`, whereas the joint det derivative
    /// is not the integer rank of `S_k`.
    ///
    /// The correct per-H-eigenpair `−det1[k]` distribution uses the range chart of
    /// the JOINT penalty `S_λ = Σ_l λ_l S_l`, supplied as its whitening factor
    /// `W_S` (p × rank(S_λ), with `W_S W_Sᵀ = S_λ⁺`):
    ///
    /// ```text
    ///   w_jk = λ_k · u_jᵀ S_λ⁺ S_k u_j = λ_k · (W_Sᵀ u_j)·(W_Sᵀ S_k u_j)
    ///   fused_k = Σ_j [ φ'(σ_j)·(u_jᵀ λ_k S_k u_j) − w_jk ]
    /// ```
    ///
    /// `Σ_j w_jk = λ_k·tr(S_λ⁺ S_k) = det1[k]` identically over the complete
    /// eigenbasis, so `fused_k = tr(G_ε λ_k S_k) − det1[k]` — the same quantity the
    /// naive `trace − det1` path forms, reassociated with the subtraction matched
    /// eigenpair-by-eigenpair. At the over-smoothing rail `H → S_λ`, so
    /// `u_jᵀ[φ'(σ_j)I − S_λ⁺] → 0` per direction and each term stays at the true
    /// O(1/λ_k) scale — cancellation-free, exactly as the two special-case fusions
    /// (of which this is the strict generalization: `W_S W_Sᵀ = P_{S_k}/λ_k` when
    /// `S_λ = λ_k S_k`).
    ///
    /// `S_k = R_kᵀR_k` enters through its root, `w_jk = λ_k·(R_k W_S W_Sᵀ u_j)·(R_k u_j)`,
    /// so the sum is `λ_k·‖R_k W_S‖_F²` with an error of the order of `W_S`'s own.
    /// `W_S` covers the coefficients from `whitening_start` on.
    ///
    /// Returns `(fused_k, Σ_j w_jk)`. The caller compares the returned weight sum
    /// against the cost's own `det1[k]` and only trusts the fused value when they
    /// agree — the runtime self-consistency gate that keeps this off any lane
    /// whose `det1` is not this exact joint quantity.
    ///
    /// Valid under a masked numerical null space too (`active_rank() < dim()`,
    /// `HardPseudo`): the weight sum runs over the complete (unmasked)
    /// `eigenvectors`, so `Σ_j w_jk = det1[k]` still holds (and the
    /// self-consistency gate still passes), while the `+` trace reads the masked
    /// `g_factor`, giving `trace_active − det1[k]` — the masked naive pairing,
    /// cancellation-free.
    pub(crate) fn fused_logdet_gradient_weighted_block(
        &self,
        penalty: usize,
        s_block: &Array2<f64>,
        root: &Array2<f64>,
        start: usize,
        end: usize,
        scale: f64,
        whitening: &Array2<f64>,
        whitening_start: usize,
    ) -> (f64, f64) {
        let trace_terms = self.penalty_mode_terms(penalty, s_block, start, end, scale);
        let rows = |from: usize, to: usize| self.eigenvectors.slice(ndarray::s![from..to, ..]);
        let whitened = whitening
            .t()
            .dot(&rows(whitening_start, whitening_start + whitening.nrows()));
        let local = start - whitening_start..end - whitening_start;
        let through = root.dot(&whitening.slice(ndarray::s![local, ..])).dot(&whitened);
        let direct = root.dot(&rows(start, end));
        let mut fused = 0.0;
        let mut weight_sum = 0.0;
        for (j, trace_term) in trace_terms.iter().enumerate() {
            let w_jk = scale * through.column(j).dot(&direct.column(j));
            fused += trace_term - w_jk;
            weight_sum += w_jk;
        }
        (fused, weight_sum)
    }

    /// Cancellation-free logdet-HESSIAN diagonal reduction for a block-local
    /// penalty coordinate: computes `tr(G_ε Ḧ_kk) + Γ-cross(Ḣ_k, Ḣ_k)` — the
    /// full `2·L_kk` logdet contribution of `∂²_{ρ_k} ½log|H|` — with the
    /// second-order trace pair reassociated eigenpair-by-eigenpair.
    ///
    /// For a pure penalty coordinate (`Ḣ_k = Ḧ_kk = A = λ_k S_k`, no family
    /// curvature correction) the naive assembly forms
    ///
    /// ```text
    ///   base  =  tr(G_ε A)          = Σ_a φ'_a Ã_aa            → rank  (rail)
    ///   cross =  Σ_{ab} Γ_ab Ã_ab²                              → −rank (rail)
    /// ```
    ///
    /// (`Ã = Uᵀ A U`, `φ'(σ) = 1/√(σ²+4ε²)`, `Γ` the divided-difference kernel
    /// with `Γ_aa = −σ_a/(σ_a²+4ε²)^{3/2}`).  At the over-smoothing rail
    /// (`H ≈ λ_k S_k`) each aggregate approaches `rank(S_k)` and their sum's
    /// true value is the O(1/λ_k) tail curvature `+c·e^{−ρ}` — which the naive
    /// difference of two rank-sized sums surrenders to summation-order noise.
    /// This is the SECOND-ORDER instance of the #2298 rail trace−rank
    /// cancellation (first order fixed by the fused gradient reductions above);
    /// it is why deep-λ outer Hessian diagonals came back `≈ g` with the
    /// gradient's own sign (`hessian_psd=NO` at every deep-λ point, #2348).
    ///
    /// The reassociation pairs each diagonal eigenterm with its own cross
    /// share.  Exactly, per active eigenpair `a`:
    ///
    /// ```text
    ///   φ'_a Ã_aa + Γ_aa Ã_aa²  =  φ'_a · Ã_aa · (σ_a·b_a + 4ε²) / (σ_a²+4ε²),
    ///   b_a = σ_a − Ã_aa
    /// ```
    ///
    /// (algebraic identity: substitute `Γ_aa = −σ_a φ'_a/(σ_a²+4ε²)`).  The
    /// residual `b_a` is the mass of `H − A` on eigendirection `a` — O(1) at
    /// the rail while `σ_a, Ã_aa` are O(λ_k) — so every term stays at the true
    /// O(1/λ_k) scale.  Off-diagonal cross terms `Γ_ab Ã_ab²` (a ≠ b) are kept
    /// as-is: for in-block pairs `Ã_ab = −u_aᵀ(H−A)u_b` is already O(1) and
    /// `Γ_ab = O(1/λ²)`, so they are single products with no cancellation.
    ///
    /// Value-identical to `trace_logdet_block_local(S_k, λ_k, ..) +
    /// trace_logdet_hessian_cross(A, A)`, masked eigenpairs included: both read the
    /// active ones alone.
    ///
    /// `Ã` reads `S_k` as a squared block, whose rounding is linear in `ε·λ_k‖S_k‖`
    /// and which a soft mode then divides by its `σ²`: at `λ = 1.2e15` this returned
    /// `-5.96e4` for a curvature of zero. An operator priced from a root that carries
    /// this penalty reads the same number off the root's left factor as a sum of
    /// squares, so it can neither cancel nor change sign.
    pub(crate) fn fused_logdet_hessian_diagonal_block(
        &self,
        penalty: usize,
        s_block: &Array2<f64>,
        start: usize,
        end: usize,
        scale: f64,
    ) -> f64 {
        if let (Some(root), Some(rows)) = (&self.root, self.root_penalty_rows(penalty, scale)) {
            // `tr L − tr L² = tr L(I − L)` with `L = U_kᵀU_k`, and `I − L` is the Gram
            // of every other row of `U`.
            let own = &root.penalties[penalty].as_ref().expect("its rows were read").0;
            return rows
                .dot(&root.left.t())
                .indexed_iter()
                .filter(|((_, row), _)| !own.contains(row))
                .map(|(_, value)| value * value)
                .sum();
        }
        let u_block = self.eigenvectors.slice(ndarray::s![start..end, ..]);
        // Ã = scale · u_blkᵀ (S · u_blk): n × n, symmetric.
        let su = s_block.dot(&u_block);
        let mut a_tilde = u_block.t().dot(&su);
        a_tilde.mapv_inplace(|v| v * scale);

        let four_eps_sq = 4.0 * self.epsilon * self.epsilon;
        let mut fused = 0.0;
        for a in 0..self.n_dim {
            if !self.active_mask[a] {
                continue;
            }
            let sigma = self.raw_eigenvalues[a];
            let disc = sigma * sigma + four_eps_sq;
            let phi_prime = 1.0 / disc.sqrt();
            let t = a_tilde[[a, a]];
            let residual = sigma - t;
            fused += phi_prime * t * (sigma * residual + four_eps_sq) / disc;
            for b in 0..self.n_dim {
                if b == a || !self.active_mask[b] {
                    continue;
                }
                let cross = a_tilde[[a, b]];
                fused += self.logdet_hessian_kernel[[a, b]] * cross * cross;
            }
        }
        fused
    }

    #[inline]
    pub(crate) fn trace_hinv_product_cross_rotated(
        &self,
        a_rot: &Array2<f64>,
        b_rot: &Array2<f64>,
    ) -> f64 {
        let mut result = 0.0;
        for ((kernel_row, a_row), b_col) in self
            .hinv_cross_kernel
            .rows()
            .into_iter()
            .zip(a_rot.rows().into_iter())
            .zip(b_rot.columns().into_iter())
        {
            for ((kernel, a_value), b_value) in kernel_row
                .iter()
                .copied()
                .zip(a_row.iter().copied())
                .zip(b_col.iter().copied())
            {
                result += kernel * a_value * b_value;
            }
        }
        result
    }

    #[inline]
    pub(crate) fn trace_hinv_product_cross_dense(&self, a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        let a_rot = self.rotate_to_eigenbasis(a);
        if std::ptr::eq(a, b) {
            return self.trace_hinv_product_cross_rotated(&a_rot, &a_rot);
        }
        let b_rot = self.rotate_to_eigenbasis(b);
        self.trace_hinv_product_cross_rotated(&a_rot, &b_rot)
    }

    #[inline]
    pub(crate) fn projected_matrix(&self, matrix: &Array2<f64>) -> Array2<f64> {
        let left = gam_linalg::faer_ndarray::fast_atb(&self.w_factor, matrix);
        gam_linalg::faer_ndarray::fast_ab(&left, &self.w_factor)
    }

    #[inline]
    pub(crate) fn projected_operator(
        &self,
        factor: &Array2<f64>,
        op: &dyn HyperOperator,
    ) -> Array2<f64> {
        if log::log_enabled!(log::Level::Debug) {
            let start = std::time::Instant::now();
            let result = op.projected_matrix_cached(factor, &self.projected_factor_cache);
            let signature = format!(
                "DenseSpectralOperator::projected_operator dim={} rank={} implicit={}",
                self.n_dim,
                factor.ncols(),
                op.is_implicit(),
            );
            dense_spectral_stage_log(&signature, start.elapsed().as_secs_f64());
            result
        } else {
            op.projected_matrix_cached(factor, &self.projected_factor_cache)
        }
    }

    #[inline]
    pub(crate) fn trace_projected_cross(&self, left: &Array2<f64>, right: &Array2<f64>) -> f64 {
        let mut result = 0.0;
        for (left_row, right_col) in left.rows().into_iter().zip(right.columns().into_iter()) {
            for (left_value, right_value) in left_row.iter().copied().zip(right_col.iter().copied())
            {
                result += left_value * right_value;
            }
        }
        result
    }

    #[inline]
    pub(crate) fn trace_logdet_hessian_cross_rotated(
        &self,
        h_i_rot: &Array2<f64>,
        h_j_rot: &Array2<f64>,
    ) -> f64 {
        let mut result = 0.0;
        for ((kernel_row, h_i_row), h_j_col) in self
            .logdet_hessian_kernel
            .rows()
            .into_iter()
            .zip(h_i_rot.rows().into_iter())
            .zip(h_j_rot.columns().into_iter())
        {
            for ((kernel, h_i_value), h_j_value) in kernel_row
                .iter()
                .copied()
                .zip(h_i_row.iter().copied())
                .zip(h_j_col.iter().copied())
            {
                result += kernel * h_i_value * h_j_value;
            }
        }
        result
    }

    /// Every pairwise [`Self::trace_logdet_hessian_cross_rotated`] over the
    /// rotated drifts `R_0 … R_{m−1}`, as the symmetric `m × m` matrix whose
    /// `(i, j)` entry (`i ≤ j`, mirrored below the diagonal) is
    /// `Σ_{a,b} K[a,b] · R_i[a,b] · R_j[b,a]`.
    ///
    /// Pair by pair that is `m(m+1)/2` sweeps over `p²` entries, each reading
    /// `R_j` down its columns. Slicing the double sum by the row index `a`
    /// instead gives, for every pair at once,
    ///
    /// ```text
    ///   T += W_a · C_aᵀ,   W_a[i, b] = K[a,b] · R_i[a,b],   C_a[j, b] = R_j[b,a],
    /// ```
    ///
    /// one `m × p × m` GEMM per row: the same `m² p²` products, contracted
    /// on contiguous operands, with `O(m p)` scratch.
    pub(crate) fn trace_logdet_hessian_crosses_rotated(
        &self,
        rotated: &[Array2<f64>],
    ) -> Array2<f64> {
        let m = rotated.len();
        let p = self.n_dim;
        let mut out = Array2::<f64>::zeros((m, m));
        if m == 0 || p == 0 {
            return out;
        }
        let mut weighted = Array2::<f64>::zeros((m, p));
        let mut columns = Array2::<f64>::zeros((m, p));
        for (a, kernel_row) in self.logdet_hessian_kernel.rows().into_iter().enumerate() {
            for (i, r) in rotated.iter().enumerate() {
                ndarray::Zip::from(weighted.row_mut(i))
                    .and(&kernel_row)
                    .and(r.row(a))
                    .for_each(|w, &k, &h| *w = k * h);
                columns.row_mut(i).assign(&r.column(a));
            }
            ndarray::linalg::general_mat_mul(1.0, &weighted, &columns.t(), 1.0, &mut out);
        }
        for i in 0..m {
            for j in 0..i {
                out[[i, j]] = out[[j, i]];
            }
        }
        out
    }

    /// `Γ = −k kᵀ` with `k_a = 1/σ_a` on the pairs of active eigenvectors when
    /// the spectrum is exact and positive: at `ε = 0` the divided difference
    /// `−(σ_a + σ_b) / (σ_a σ_b (σ_a + σ_b))` is `−1/(σ_a σ_b)`, and
    /// `W = U·diag(√k)` is [`Self::w_factor`], so `H⁺ = W Wᵀ` and the active
    /// share of every logdet cross trace is `−tr(Wᵀ Ḣ_i W · Wᵀ Ḣ_j W)`. The
    /// active–discarded share is [`Self::discarded_coupling`]'s. `None` under a
    /// smoothed or indefinite spectrum, whose `Γ` has no such factor.
    pub(crate) fn logdet_hessian_kernel_factor(&self) -> Option<&Array2<f64>> {
        let exact_positive = self.epsilon == 0.0
            && self
                .raw_eigenvalues
                .iter()
                .zip(self.active_mask.iter())
                .all(|(&sigma, &active)| !active || sigma > 0.0);
        exact_positive.then_some(&self.w_factor)
    }

    /// `√Γ_ab · u_aᵀ Ḣ u_b` over active `a` (rows) and discarded `b` (columns), so
    /// the active–discarded share of a logdet cross trace is `2⟨C_i, C_j⟩_F`.
    fn discarded_coupling(&self, discarded: &[usize], drift: &EigenbasisDrift<'_>) -> Array2<f64> {
        let mut coupling = match drift {
            EigenbasisDrift::Rotated(rotated) => rotated.select(ndarray::Axis(1), discarded),
            EigenbasisDrift::Root(root) => {
                let b = Self::block_root_through(&self.eigenvectors, root);
                let mut coupled = gam_linalg::faer_ndarray::fast_atb(
                    &b,
                    &b.select(ndarray::Axis(1), discarded),
                );
                coupled *= root.scale;
                coupled
            }
        };
        for (a, mut row) in coupling.rows_mut().into_iter().enumerate() {
            for (value, &b) in row.iter_mut().zip(discarded) {
                *value *= if self.active_mask[a] {
                    self.logdet_hessian_kernel[[a, b]].sqrt()
                } else {
                    0.0
                };
            }
        }
        coupling
    }

    /// `B = root · F[start..end, :]` for a block-local drift `scale · rootᵀroot`
    /// and a coefficient-space factor `F`, so `Fᵀ Ḣ F = scale · BᵀB` costs
    /// `rank · width · p` instead of the two `p³` products of a dense rotation.
    fn block_root_through(factor: &Array2<f64>, drift: &BlockRootDrift<'_>) -> Array2<f64> {
        gam_linalg::faer_ndarray::fast_ab(
            &drift.root,
            &factor.slice(ndarray::s![drift.start..drift.end, ..]),
        )
    }

    /// Every pairwise logdet cross trace `Σ_{a,b} Γ[a,b] · R_i[a,b] · R_j[b,a]`
    /// over drifts given either rotated (`R_i = Uᵀ Ḣ_i U`) or as block-local
    /// penalty roots, as the symmetric `m × m` matrix
    /// [`Self::trace_logdet_hessian_crosses_rotated`] returns for their rotations.
    ///
    /// A root drift is never rotated densely. Under the exact positive spectrum
    /// (see [`Self::logdet_hessian_kernel_factor`]) it enters through
    /// `B_i = root_i · W_block`, with `Wᵀ Ḣ_i W = s_i B_iᵀ B_i`:
    ///
    /// ```text
    ///   root–root:     −s_i s_j ‖B_i B_jᵀ‖_F²              (one stacked Gram)
    ///   root–rotated:  −s_i ⟨B_i M_j, B_i⟩_F,   M_j = diag(√k) R_j diag(√k)
    /// ```
    ///
    /// sums of squares of an `r_i × r_j` block instead of `p²`-term kernel
    /// sweeps. A rank-deficient `H` adds `2⟨C_i, C_j⟩_F` to both
    /// ([`Self::discarded_coupling`]). Otherwise it is rotated through its root, `R_i = s_i (root_i
    /// U_block)ᵀ(root_i U_block)`, and every pair takes the general kernel.
    pub(crate) fn trace_logdet_hessian_crosses(
        &self,
        drifts: Vec<EigenbasisDrift<'_>>,
    ) -> Array2<f64> {
        let m = drifts.len();
        let p = self.n_dim;
        let Some(w) = self.logdet_hessian_kernel_factor() else {
            let rotated: Vec<Array2<f64>> = drifts
                .into_iter()
                .map(|drift| match drift {
                    EigenbasisDrift::Rotated(rotated) => rotated,
                    EigenbasisDrift::Root { root, .. } => {
                        let b = Self::block_root_through(&self.eigenvectors, &root);
                        let mut rotated = gam_linalg::faer_ndarray::fast_ata(&b);
                        rotated *= root.scale;
                        rotated
                    }
                })
                .collect();
            return self.trace_logdet_hessian_crosses_rotated(&rotated);
        };

        let discarded: Vec<usize> = (0..p).filter(|&b| !self.active_mask[b]).collect();
        let couplings: Vec<Array2<f64>> = if discarded.is_empty() {
            Vec::new()
        } else {
            drifts
                .iter()
                .map(|drift| self.discarded_coupling(&discarded, drift))
                .collect()
        };

        let mut out = Array2::<f64>::zeros((m, m));
        let mut rotated_at = Vec::new();
        let mut rotated = Vec::new();
        let mut root_at = Vec::new();
        let mut root_rows = Vec::new();
        let mut roots = Vec::new();
        for (idx, drift) in drifts.into_iter().enumerate() {
            match drift {
                EigenbasisDrift::Rotated(r) => {
                    rotated_at.push(idx);
                    rotated.push(r);
                }
                EigenbasisDrift::Root { penalty, root } => {
                    let carried = penalty.and_then(|k| self.root_penalty_rows(k, root.scale));
                    let (b, scale) = match carried {
                        Some(rows) => (rows.to_owned(), 1.0),
                        None => (Self::block_root_through(w, &root), root.scale),
                    };
                    let first = root_rows.last().map_or(0, |&(_, end)| end);
                    root_rows.push((first, first + b.nrows()));
                    root_at.push((idx, scale));
                    roots.push(b);
                }
            }
        }

        if !rotated.is_empty() {
            let crosses = self.trace_logdet_hessian_crosses_rotated(&rotated);
            for (a, &i) in rotated_at.iter().enumerate() {
                for (b, &j) in rotated_at.iter().enumerate() {
                    out[[i, j]] = crosses[[a, b]];
                }
            }
        }
        if roots.is_empty() {
            return out;
        }

        let total_rows = root_rows.last().map_or(0, |&(_, end)| end);
        let mut stacked = Array2::<f64>::zeros((total_rows, p));
        for (b, &(first, end)) in roots.iter().zip(root_rows.iter()) {
            stacked.slice_mut(ndarray::s![first..end, ..]).assign(b);
        }
        let gram = gam_linalg::faer_ndarray::fast_abt(&stacked, &stacked);
        for (a, (&(i, scale_i), &(first_i, end_i))) in
            root_at.iter().zip(root_rows.iter()).enumerate()
        {
            for (&(j, scale_j), &(first_j, end_j)) in root_at.iter().zip(root_rows.iter()).skip(a) {
                let squares: f64 = gram
                    .slice(ndarray::s![first_i..end_i, first_j..end_j])
                    .iter()
                    .map(|&v| v * v)
                    .sum();
                let value = -scale_i * scale_j * squares;
                out[[i, j]] = value;
                out[[j, i]] = value;
            }
        }

        let root_k: Vec<f64> = self
            .raw_eigenvalues
            .iter()
            .zip(self.active_mask.iter())
            .map(|(&sigma, &active)| if active { sigma.sqrt().recip() } else { 0.0 })
            .collect();
        for (&j, r_j) in rotated_at.iter().zip(rotated.iter()) {
            let m_j = Array2::from_shape_fn((p, p), |(a, b)| root_k[a] * r_j[[a, b]] * root_k[b]);
            let through = gam_linalg::faer_ndarray::fast_ab(&stacked, &m_j);
            for (&(i, scale_i), &(first, end)) in root_at.iter().zip(root_rows.iter()) {
                let inner: f64 = through
                    .slice(ndarray::s![first..end, ..])
                    .iter()
                    .zip(stacked.slice(ndarray::s![first..end, ..]).iter())
                    .map(|(&x, &y)| x * y)
                    .sum();
                let value = -scale_i * inner;
                out[[i, j]] = value;
                out[[j, i]] = value;
            }
        }
        // The rotated–rotated block read the whole kernel already.
        if !couplings.is_empty() {
            for &(i, _) in &root_at {
                for j in 0..m {
                    let root_j = root_at.iter().any(|&(at, _)| at == j);
                    if root_j && j < i {
                        continue;
                    }
                    let share = 2.0 * (&couplings[i] * &couplings[j]).sum();
                    out[[i, j]] += share;
                    if i != j {
                        out[[j, i]] += share;
                    }
                }
            }
        }
        out
    }
}

/// A Hessian drift for [`DenseSpectralOperator::trace_logdet_hessian_crosses`]:
/// already rotated into the eigenbasis, or a block-local penalty by its root.
pub(crate) enum EigenbasisDrift<'a> {
    Rotated(Array2<f64>),
    /// The penalty this root belongs to, when it is one the operator's own root may
    /// carry.
    Root {
        penalty: Option<usize>,
        root: BlockRootDrift<'a>,
    },
}

/// Coalesce repeated identical `[STAGE]` log lines from `DenseSpectralOperator`
/// methods. First occurrence of a (method, dims, implicit-flags) signature
/// logs immediately; identical consecutive repeats are silenced and accrue
/// into a counter, emitting heartbeat summaries at doubling cadence
/// (2, 4, 8, 16, …) and a final summary when the signature changes.
pub(crate) fn dense_spectral_stage_log(signature: &str, elapsed_s: f64) {
    use std::sync::Mutex;
    struct Repeat {
        pub(crate) signature: String,
        pub(crate) count: u64,
        pub(crate) total: f64,
        pub(crate) min: f64,
        pub(crate) max: f64,
        pub(crate) next_heartbeat: u64,
    }
    static REPEAT: Mutex<Option<Repeat>> = Mutex::new(None);

    let mut guard = match REPEAT.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };

    if let Some(state) = guard.as_mut() {
        if state.signature == signature {
            state.count += 1;
            state.total += elapsed_s;
            if elapsed_s < state.min {
                state.min = elapsed_s;
            }
            if elapsed_s > state.max {
                state.max = elapsed_s;
            }
            if state.count >= state.next_heartbeat {
                log::debug!(
                    "[STAGE] {} (×{} so far, total={:.3}s min={:.3}s max={:.3}s avg={:.3}s)",
                    state.signature,
                    state.count,
                    state.total,
                    state.min,
                    state.max,
                    state.total / state.count as f64,
                );
                state.next_heartbeat = state.next_heartbeat.saturating_mul(2);
            }
            return;
        }
        // Signature changed — flush a final summary for the previous one
        // when it ran more than once (the first occurrence already logged
        // its own line, so a count of 1 needs no follow-up).
        if state.count > 1 {
            log::debug!(
                "[STAGE] {} final ×{} total={:.3}s min={:.3}s max={:.3}s avg={:.3}s",
                state.signature,
                state.count,
                state.total,
                state.min,
                state.max,
                state.total / state.count as f64,
            );
        }
    }

    log::debug!("[STAGE] {} elapsed={:.3}s", signature, elapsed_s);
    *guard = Some(Repeat {
        signature: signature.to_string(),
        count: 1,
        total: elapsed_s,
        min: elapsed_s,
        max: elapsed_s,
        next_heartbeat: 2,
    });
}

impl DenseSpectralOperator {
    /// Raw eigenvalues in eigenpair order. The assembled-operator caller uses
    /// them to bound its error before requesting a root-scale operator.
    pub(crate) fn raw_spectrum(&self) -> &[f64] {
        &self.raw_eigenvalues
    }
}

impl HessianFactorization for DenseSpectralOperator {
    fn logdet(&self) -> f64 {
        match self.factored_logdet {
            Some((value, _)) => value,
            None => self.cached_logdet,
        }
    }

    fn as_exact_dense_spectral(&self) -> Option<&DenseSpectralOperator> {
        Some(self)
    }

    fn assemble_h_dense_for_tangent_projection(&self) -> Result<Array2<f64>, String> {
        Ok(assemble_h_raw_dense(self))
    }

    fn trace_hinv_product(&self, a: &Array2<f64>) -> f64 {
        // tr(H_reg⁻¹ A) = Σ_j (1/r_ε(σ_j)) uⱼᵀAuⱼ
        // Computed as Σ (AW ⊙ W) where W = U diag(1/√r_ε(σ)).
        let aw = a.dot(&self.w_factor);
        aw.iter()
            .zip(self.w_factor.iter())
            .map(|(&a, &w)| a * w)
            .sum()
    }

    fn solve(&self, rhs: &Array1<f64>) -> Array1<f64> {
        // H_reg⁻¹ v = Σ_j (1/r_ε(σ_j)) (uⱼᵀv) uⱼ.  Inactive eigenpairs
        // (σ_j ≤ ε under `HardPseudo`) are skipped so the returned vector
        // lives entirely in the active subspace — otherwise v_k picks up a
        // huge spurious component along the numerical null space direction
        // (coefficient ~ 1/r_ε(σ_j) for σ_j ≈ 0) that is not part of the
        // IFT mode response `dβ̂/dρ` and would leak into the REML gradient.
        let mut result = Array1::zeros(self.n_dim);
        for j in 0..self.n_dim {
            if !self.active_mask[j] {
                continue;
            }
            let u = self.eigenvectors.column(j);
            let coeff = u.dot(rhs) / self.reg_eigenvalues[j];
            for row in 0..self.n_dim {
                result[row] += coeff * u[row];
            }
        }
        result
    }

    fn solve_multi(&self, rhs: &Array2<f64>) -> Array2<f64> {
        let mut projected = self.eigenvectors.t().dot(rhs);
        for j in 0..self.n_dim {
            if self.active_mask[j] {
                let scale = 1.0 / self.reg_eigenvalues[j];
                projected.row_mut(j).mapv_inplace(|value| value * scale);
            } else {
                // Zero out inactive eigendirections so `H⁺` acts on the
                // active subspace only (mirroring the single-vector `solve`).
                projected.row_mut(j).fill(0.0);
            }
        }
        self.eigenvectors.dot(&projected)
    }

    fn trace_hinv_product_cross(&self, a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        self.trace_hinv_product_cross_dense(a, b)
    }

    fn trace_hinv_operator(&self, op: &dyn HyperOperator) -> f64 {
        if log::log_enabled!(log::Level::Debug) {
            let start = std::time::Instant::now();
            let result =
                op.trace_projected_factor_cached(&self.w_factor, &self.projected_factor_cache);
            let signature = format!(
                "DenseSpectralOperator::trace_hinv_operator dim={} rank={} implicit={}",
                self.n_dim,
                self.w_factor.ncols(),
                op.is_implicit(),
            );
            dense_spectral_stage_log(&signature, start.elapsed().as_secs_f64());
            result
        } else {
            op.trace_projected_factor_cached(&self.w_factor, &self.projected_factor_cache)
        }
    }

    fn trace_hinv_matrix_operator_cross(
        &self,
        matrix: &Array2<f64>,
        op: &dyn HyperOperator,
    ) -> f64 {
        let left = self.w_factor.t().dot(matrix).dot(&self.w_factor);
        let right = self.projected_operator(&self.w_factor, op);
        self.trace_projected_cross(&left, &right)
    }

    fn trace_hinv_operator_cross(
        &self,
        left: &dyn HyperOperator,
        right: &dyn HyperOperator,
    ) -> f64 {
        if log::log_enabled!(log::Level::Debug) {
            let start = std::time::Instant::now();
            let left_proj = self.projected_operator(&self.w_factor, left);
            let result = if std::ptr::addr_eq(left, right) {
                self.trace_projected_cross(&left_proj, &left_proj)
            } else {
                let right_proj = self.projected_operator(&self.w_factor, right);
                self.trace_projected_cross(&left_proj, &right_proj)
            };
            let signature = format!(
                "DenseSpectralOperator::trace_hinv_operator_cross dim={} rank={} left_implicit={} right_implicit={}",
                self.n_dim,
                self.w_factor.ncols(),
                left.is_implicit(),
                right.is_implicit(),
            );
            dense_spectral_stage_log(&signature, start.elapsed().as_secs_f64());
            result
        } else {
            let left_proj = self.projected_operator(&self.w_factor, left);
            if std::ptr::addr_eq(left, right) {
                self.trace_projected_cross(&left_proj, &left_proj)
            } else {
                let right_proj = self.projected_operator(&self.w_factor, right);
                self.trace_projected_cross(&left_proj, &right_proj)
            }
        }
    }

    fn trace_logdet_gradient(&self, a: &Array2<f64>) -> f64 {
        // tr(G_ε(H) A) = Σ_j φ'(σ_j) uⱼᵀAuⱼ
        // where φ'(σ) = 1/√(σ² + 4ε²).
        // Computed as Σ (AG ⊙ G) where G = U diag(√φ'(σ)).
        let ag = a.dot(&self.g_factor);
        ag.iter()
            .zip(self.g_factor.iter())
            .map(|(&a, &g)| a * g)
            .sum()
    }

    fn xt_logdet_kernel_x_diagonal(&self, x: &DesignMatrix) -> Array1<f64> {
        // h^G_i = ‖(X G)_{i,:}‖² where G_ε = G Gᵀ and G = self.g_factor.
        // The dominant cost at large scale is the (n × p)·(p × rank) matmul
        // — for matern60 with n=320K, p=101 that's ~3.3 GFLOPs and the
        // ndarray default `.dot()` runs single-threaded (no BLAS feature
        // enabled in this crate's build), so we route through faer's parallel
        // SIMD GEMM. For operator-backed (Lazy) designs we additionally
        // stream by row chunk so we never materialize the full (n×p) block
        // at large scale.
        let n = x.nrows();
        let p = x.ncols();
        let rank = self.g_factor.ncols();
        let mut h = Array1::<f64>::zeros(n);
        if n == 0 || p == 0 || rank == 0 {
            return h;
        }
        // Issue #922: offload this n-dependent pass to the device pool when a
        // GPU was probed and n·p² clears the dispatch floor. The result is the
        // same f64 arithmetic (X·G then row-wise ‖·‖²), just relocated across
        // every device via `scatter_batched`; any failure falls through to the
        // faer CPU stream below so the REML criterion is byte-for-byte
        // unchanged on machines without a GPU.
        if let Some(gpu) =
            gam_gpu::linalg_dispatch::try_fast_spectral_leverage_diagonal(x, self.g_factor.view())
        {
            return gpu;
        }
        let chunk_rows = byte_balanced_row_chunk(p + rank, n);
        let mut start = 0usize;
        while start < n {
            let end = (start + chunk_rows).min(n);
            let rows = x.try_row_chunk(start..end).unwrap_or_else(|err| {
                // SAFETY: `try_row_chunk` only fails on operator implementation
                // bugs — the `start..end` range is constructed from
                // `0..n = 0..x.nrows()` with `end = (start+block).min(n)`,
                // so it is always a valid sub-range of `x`. A failure here
                // means the operator violated its row-chunk contract.
                // SAFETY: row range built from 0..x.nrows(); failure means operator broke its contract.
                reml_contract_panic(format!(
                    "xt_logdet_kernel_x_diagonal: row chunk failed: {err}"
                ))
            });
            let xg = gam_linalg::faer_ndarray::fast_ab(&rows, &self.g_factor);
            for (local, row) in xg.outer_iter().enumerate() {
                h[start + local] = row.iter().map(|v| v * v).sum();
            }
            start = end;
        }
        h
    }

    fn trace_logdet_block_root(
        &self,
        root: ndarray::ArrayView2<'_, f64>,
        start: usize,
        end: usize,
    ) -> f64 {
        // tr(G_ε RᵀR) = ‖R · G[start..end, :]‖_F². One Gram, no squared block:
        // see the trait doc for why the squared form is `O(ε·κ(H))` here.
        let g_block = self.g_factor.slice(ndarray::s![start..end, ..]);
        let rg = root.dot(&g_block);
        rg.iter().map(|&v| v * v).sum()
    }

    fn trace_logdet_block_local(
        &self,
        block: &Array2<f64>,
        scale: f64,
        start: usize,
        end: usize,
    ) -> f64 {
        // tr(G_ε A) = Σ (A·G ⊙ G) for block-local A.
        // Only needs G[start..end, :] — O(block² × rank) instead of O(p² × rank).
        let g_block = self.g_factor.slice(ndarray::s![start..end, ..]);
        let ag = block.dot(&g_block);
        scale
            * ag.iter()
                .zip(g_block.iter())
                .map(|(&a, &g)| a * g)
                .sum::<f64>()
    }

    fn trace_logdet_operator(&self, op: &dyn HyperOperator) -> f64 {
        if log::log_enabled!(log::Level::Debug) {
            let start = std::time::Instant::now();
            let result =
                op.trace_projected_factor_cached(&self.g_factor, &self.projected_factor_cache);
            let signature = format!(
                "DenseSpectralOperator::trace_logdet_operator dim={} rank={} implicit={}",
                self.n_dim,
                self.g_factor.ncols(),
                op.is_implicit(),
            );
            dense_spectral_stage_log(&signature, start.elapsed().as_secs_f64());
            result
        } else {
            op.trace_projected_factor_cached(&self.g_factor, &self.projected_factor_cache)
        }
    }

    fn trace_logdet_hessian_cross(&self, h_i: &Array2<f64>, h_j: &Array2<f64>) -> f64 {
        let hp_i = self.rotate_to_eigenbasis(h_i);
        if std::ptr::eq(h_i, h_j) {
            return self.trace_logdet_hessian_cross_rotated(&hp_i, &hp_i);
        }
        let hp_j = self.rotate_to_eigenbasis(h_j);
        self.trace_logdet_hessian_cross_rotated(&hp_i, &hp_j)
    }

    fn contracts_block_root_drifts(&self) -> bool {
        true
    }

    fn trace_logdet_hessian_cross_block_roots(
        &self,
        a: BlockRootDrift<'_>,
        b: BlockRootDrift<'_>,
    ) -> f64 {
        // `BlockRootDrift` is invariant in its lifetime; reborrow both roots
        // at the common shorter one.
        fn reborrow<'s>(d: &'s BlockRootDrift<'_>) -> BlockRootDrift<'s> {
            BlockRootDrift {
                root: d.root.view(),
                start: d.start,
                end: d.end,
                scale: d.scale,
            }
        }
        self.trace_logdet_hessian_crosses(vec![
            EigenbasisDrift::Root {
                penalty: None,
                root: reborrow(&a),
            },
            EigenbasisDrift::Root {
                penalty: None,
                root: reborrow(&b),
            },
        ])[[0, 1]]
    }

    fn trace_logdet_hessian_cross_matrix_operator(
        &self,
        h_i: &Array2<f64>,
        h_j: &dyn HyperOperator,
    ) -> f64 {
        let hp_i = self.rotate_to_eigenbasis(h_i);
        let hp_j = self.projected_operator(&self.eigenvectors, h_j);
        self.trace_logdet_hessian_cross_rotated(&hp_i, &hp_j)
    }

    fn trace_logdet_hessian_cross_operator(
        &self,
        h_i: &dyn HyperOperator,
        h_j: &dyn HyperOperator,
    ) -> f64 {
        let hp_i = self.projected_operator(&self.eigenvectors, h_i);
        if std::ptr::addr_eq(h_i, h_j) {
            return self.trace_logdet_hessian_cross_rotated(&hp_i, &hp_i);
        }
        let hp_j = self.projected_operator(&self.eigenvectors, h_j);
        self.trace_logdet_hessian_cross_rotated(&hp_i, &hp_j)
    }

    fn active_rank(&self) -> usize {
        self.active_mask.iter().filter(|&&active| active).count()
    }

    fn dim(&self) -> usize {
        self.n_dim
    }

    /// Weyl (#2954): a backward-stable symmetric eigensolver returns the exact
    /// spectrum of `H + E` with `‖E‖₂ ≤ p·ε·‖H‖₂`
    /// ([`gam_linalg::roundoff::symmetric_spectrum_rounding_band`]), so each
    /// eigenvalue moves by at most that much and `log|H|₊ = Σ_active ln σ_i` by at
    /// most `p·ε·‖H‖₂·Σ_active 1/σ_i` to first order. The error is normwise, so
    /// no diagonal equilibration tightens it; where an LLT's componentwise bound
    /// is tighter, [`DenseSpectralOperator::with_cholesky_logdet`] prices the
    /// value and this reports that bound. An operator priced from a root carries
    /// that root's error instead: each `√σ_i` moves by at most its band, so
    /// `log|H|` moves by at most `2·band·Σ 1/√σ_i`.
    fn logdet_forward_error(&self) -> Option<f64> {
        if let Some((_, bound)) = self.factored_logdet {
            return Some(bound);
        }
        let active = self
            .reg_eigenvalues
            .iter()
            .zip(self.active_mask.iter())
            .filter(|(_, active)| **active);
        let bound = match &self.root {
            Some(root) => 2.0 * root.band * active.map(|(value, _)| value.sqrt().recip()).sum::<f64>(),
            None => {
                gam_linalg::roundoff::symmetric_spectrum_rounding_band(&self.raw_eigenvalues)
                    * active.map(|(value, _)| value.abs().recip()).sum::<f64>()
            }
        };
        bound.is_finite().then_some(bound)
    }

    fn logdet_traces_match_hinv_kernel(&self) -> bool {
        false
    }
}
