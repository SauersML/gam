use super::*;
use gam_linalg::matrix::DenseDesignOperator;

// ════ The Hessian as its eigenpairs

/// A dense symmetric Hessian as its eigenpairs. Log-determinant, traces and solves read one
/// spectrum, smoothed by `r_ε(σ)` where the mode allows it, so they are parts of one function.
pub struct DenseSpectralOperator {
    /// The symmetric matrix `H` this operator decomposed. `V·diag(σ)·Vᵀ` reproduces it only to
    /// `p·ε·‖H‖₂`, which on a graded `H` is far above the rounding of its small entries.
    pub(crate) matrix: Array2<f64>,
    /// Regularized eigenvalues: `r_ε(σ_i)` for each raw eigenvalue `σ_i`.
    pub(crate) reg_eigenvalues: Vec<f64>,
    /// Whether an eigenpair takes part in log-determinant, traces and solves: all of them under
    /// [`PseudoLogdetMode::Smooth`]. Under [`PseudoLogdetMode::HardPseudo`] those with
    /// `σ_j ≤ max(ε, p·ε_mach·‖H‖₂)` do not, so `log|H|_+`, its derivatives and `H⁺` share one null
    /// space.
    pub(crate) active_mask: Vec<bool>,
    /// Eigenvectors of H (columns).
    pub(crate) eigenvectors: Array2<f64>,
    /// Precomputed: W = U diag(1/√r_ε(σ)) for efficient traces.
    /// trace(H⁻¹ A) = Σ (AW ⊙ W)
    pub(crate) w_factor: Array2<f64>,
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
    /// The eigenvalues σ_i of H themselves, from the matrix or from the SVD of its root. The fused
    /// second derivatives need them and not `r_ε(σ)`.
    pub(crate) raw_eigenvalues: Vec<f64>,
    /// The spectral regularization scale ε used to build every kernel.
    pub(crate) epsilon: f64,
    /// The root this operator was priced from (#2959 D2). `None` for one of a formed matrix, whose
    /// eigenvalues carry the band `p·ε·‖H‖₂` instead.
    pub(crate) root: Option<HessianRoot>,
    /// The parts `H` was summed from, where it was.
    pub(crate) parts: Option<Arc<PenalizedCurvature>>,
    /// `log|H|` and its forward-error bound from a factor: that of [`Self::root`], the Cholesky
    /// factor of [`Self::parts`], or that of the matrix where its bound is tighter than the
    /// eigensolver's Weyl bound (#1561). `None` for every other operator.
    pub(crate) factored_logdet: Option<(f64, f64)>,
    /// A proved lower bound on `H`'s smallest eigenvalue, positive, from the same factor.
    /// `None` where no factor proved one.
    pub(crate) softest_floor: Option<f64>,
}

/// What the eigenpairs of `H = BᵀB − CᵀC` keep of the root they were read off.
pub(crate) struct HessianRoot {
    /// `B·V·Σ^{−1/2}`, one row per row of `B` and one column per mode, in eigenpair order.
    pub(crate) left: Array2<f64>,
    /// The same for `C`.
    pub(crate) against: Array2<f64>,
    /// Per penalty, the rows of `B` that are its `√λ·R` and that `λ`.
    pub(crate) penalties: Vec<Option<(std::ops::Range<usize>, f64)>>,
    /// `log|H|₊` and how far the root's rounding can move it.
    pub(crate) logdet: f64,
    pub(crate) logdet_error: f64,
}

/// `‖column‖²` of each column.
fn column_energies(matrix: ndarray::ArrayView2<'_, f64>) -> Array1<f64> {
    matrix.mapv(|value| value * value).sum_axis(ndarray::Axis(0))
}

impl DenseSpectralOperator {
    /// Of a symmetric matrix, also an indefinite or singular one, with the smoothed spectrum
    /// `r_ε(σ)`.
    pub fn from_symmetric(h: &Array2<f64>) -> Result<Self, String> {
        Self::from_symmetric_with_mode(h, PseudoLogdetMode::Smooth)
    }

    /// [`from_symmetric`](Self::from_symmetric) under a chosen [`PseudoLogdetMode`]: `Smooth` keeps
    /// every eigenpair, `HardPseudo` leaves out a numerical null space, and `PositiveDefinite`
    /// refuses an eigenvalue that is not positive and uses the spectrum as it is.
    pub fn from_symmetric_with_mode(
        h: &Array2<f64>,
        mode: PseudoLogdetMode,
    ) -> Result<Self, String> {
        Self::from_symmetric_with_rank_policy(h, mode, None)
    }

    /// Exact pseudodeterminant on the top `rank` eigenpairs, for a caller that
    /// has the rank from another matrix of the same span.
    pub(crate) fn from_symmetric_with_structural_rank(
        h: &Array2<f64>,
        rank: usize,
    ) -> Result<Self, String> {
        Self::from_symmetric_with_rank_policy(h, PseudoLogdetMode::PositiveDefinite, Some(rank))
    }

    /// Rank of `H`'s numerically identified subspace (#2901 V22).
    ///
    /// An eigenvalue is resolved when it exceeds `H`'s rounding band
    /// `p·ε·‖H‖₂`. `H = XᵀWX + S_λ` with both terms PSD has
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

        Self::from_eigenpairs(h, eigenvalues, eigenvectors, mode, structural_rank)
    }

    pub(crate) fn from_eigenpairs(
        h: &Array2<f64>,
        eigenvalues: Array1<f64>,
        eigenvectors: Array2<f64>,
        mode: PseudoLogdetMode,
        structural_rank: Option<usize>,
    ) -> Result<Self, String> {
        let n = eigenvalues.len();
        if eigenvectors.dim() != (n, n) || h.dim() != (n, n) {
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

        // A Laplace approximation belongs to a local mode, where the Hessian is positive definite.
        // Dropping the negative directions of a saddle would price another objective, and a floor
        // under a small positive one would take it out of the mode's response.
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
        // At ε = 0 every formula is exact on a positive spectrum: `r_0(σ) = σ`, `φ'(σ) = 1/σ`, and
        // the divided difference is `-1/(σ_a σ_b)`.
        let epsilon = if mode == PseudoLogdetMode::PositiveDefinite {
            0.0
        } else {
            spectral_epsilon(eigenvalues.as_slice().ok_or_else(|| {
                "dense spectral pseudo-logdet: the eigenvalue array is not contiguous".to_string()
            })?)
        };

        // Which eigenpairs count in the log-determinant, every trace and every solve.
        //
        // `Smooth` keeps all; `r_ε(σ)` alone takes care of singular directions. The standard dense
        // assemblies don't use it: they price H on the directions its rows see (`PenalizedRoot`).
        // `HardPseudo`, which a family asks for through `pseudo_logdet_mode()`, leaves out what the
        // decomposition does not resolve from zero: at or below the larger of ε and the rounding
        // band `p·ε_mach·‖H‖₂` of `H`, the band of `identified_rank`.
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

        // Smoothed for the inactive ones too: `trace_hinv_product` reads `reg_eigenvalues[j]`, and
        // their columns of `w_factor` are zero.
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

        // `tr(G_ε A) = Σ_j φ'(σ_j) u_jᵀ A u_j = Σ (AG ⊙ G)` with `φ'(σ) = 1/√(σ² + 4ε²)` and
        // `G[:, j] = u_j·√φ'(σ_j) = u_j / (σ_j² + 4ε²)^{1/4}`.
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
            matrix: h.clone(),
            reg_eigenvalues,
            active_mask: active,
            eigenvectors,
            w_factor,
            g_factor,
            logdet_hessian_kernel,
            cached_logdet,
            projected_factor_cache: ProjectedFactorCache::default(),
            n_dim: n,
            raw_eigenvalues: eigenvalues.to_vec(),
            epsilon,
            root: None,
            parts: None,
            factored_logdet: None,
            softest_floor: None,
        })
    }

    /// This operator with `log|H|` from an LLT of `h`, the matrix it decomposes, where the LLT's
    /// error bound is the tighter one (#1561).
    ///
    /// An eigensolver perturbs `H` by its norm, `‖E‖₂ ≤ p·ε·‖H‖₂`. Beside a smoothing strength of
    /// `10¹⁰` every small eigenvalue then has an error of order `ε·‖H‖₂`, and `Σ ln σ_i` moves by
    /// `p·ε·‖H‖₂·Σ 1/σ_i`: `1.3·10⁻⁷` on a survival Weibull fit whose LLT repeats to `5·10⁻¹³`. The
    /// LLT's error is componentwise, `|δH| ≤ γ_(p+1)·|L||Lᵀ|` (Higham, Thm 10.3), so a graded
    /// diagonal costs it nothing.
    ///
    /// Only the value changes. Traces, solves and derivatives stay on the eigenpairs, whose forms
    /// without cancellation need them. Only for a positive definite `H` with a fully active
    /// spectrum; any other operator stays as it is.
    ///
    /// A smooth spectrum (`ε > 0`) prices `ln r_ε(σ) = ln σ + δ(σ)` with
    /// `δ(σ) = ln(r_ε(σ)/σ) ≈ ε²/σ²`. Its value is the LLT's `ln|H|` plus `Σ δ(σ_i)`, and its bound
    /// adds `Σ |δ'(σ_i)|·band`, so it stays the criterion its traces differentiate. The
    /// eigensolver's bound moves when a covariate changes its unit although the criterion doesn't,
    /// and the search then stopped elsewhere (gam#3879).
    ///
    /// The LLT also bounds the softest eigenvalue from below. It is exact for `LLᵀ = H + δH` with
    /// `‖L⁻¹ δH L⁻ᵀ‖₂` at most its log-determinant error `δ`, so `H ⪰ (1 − δ)·LLᵀ`, whose smallest
    /// eigenvalue is at least `(1 − δ)/‖L⁻¹‖_F²`. With `δ < 1` that proves `H` positive definite
    /// where the band `p·ε·‖H‖₂` is above its smallest eigenvalue.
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
        let inverse_trace: f64 = factor.inverse_root.factor.iter().map(|entry| entry * entry).sum();
        self.softest_floor = Some((1.0 - cholesky_error) / inverse_trace)
            .filter(|floor| floor.is_finite() && *floor > 0.0);
        let Some((smoothing, smoothing_error)) = self.smoothing_share() else {
            return self;
        };
        let bound = cholesky_error + smoothing_error;
        let value = factor.cached_logdet + smoothing;
        if bound < spectral_error && value.is_finite() && bound.is_finite() {
            self.factored_logdet = Some((value, bound));
        }
        self
    }

    /// `Σ ln(r_ε(σ_i)/σ_i)`, what a smooth spectrum prices beside `ln|H|`, and what the rounding of
    /// the eigenvalues moves it by. `None` where an eigenvalue is not positive.
    fn smoothing_share(&self) -> Option<(f64, f64)> {
        let epsilon = self.epsilon;
        if epsilon == 0.0 {
            return Some((0.0, 0.0));
        }
        if self.raw_eigenvalues.iter().any(|&sigma| !(sigma > 0.0)) {
            return None;
        }
        let band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(&self.raw_eigenvalues);
        let mut share = 0.0_f64;
        let mut error = 0.0_f64;
        for &sigma in &self.raw_eigenvalues {
            let regularized = spectral_regularize(sigma, epsilon);
            share += (regularized / sigma).ln();
            // δ'(σ) = r'(σ)/r(σ) − 1/σ with r'(σ) = ½(1 + σ/√(σ² + 4ε²)).
            let slope = 0.5 * (1.0 + sigma / sigma.hypot(2.0 * epsilon));
            error += (slope / regularized - sigma.recip()).abs() * band;
        }
        Some((share, error))
    }

    /// This operator of the sum of `parts`, with `log|H|` from `factor`, their Cholesky factor.
    ///
    /// The eigenvalues of the sum are off by its rounding, `ε·‖H‖`, which a strong penalty lifts
    /// above the softest of them. Where all are active and the parts are positive definite, their
    /// factor is therefore the only source of the value.
    pub(crate) fn with_parts(
        mut self,
        parts: Arc<PenalizedCurvature>,
        factor: Option<&PenalizedCholeskyOperator>,
    ) -> Self {
        self.parts = Some(parts);
        let Some(factor) = factor.filter(|_| self.active_mask.iter().all(|&active| active)) else {
            return self;
        };
        self.softest_floor = factor.softest_floor();
        if let (Some(error), Some((smoothing, smoothing_error))) =
            (factor.logdet_forward_error(), self.smoothing_share())
        {
            self.factored_logdet = Some((factor.logdet() + smoothing, error + smoothing_error));
        }
        self
    }

    /// This operator as read off `root`, whose `log|H|₊` it takes.
    pub(crate) fn with_root(mut self, root: HessianRoot) -> Self {
        self.factored_logdet = Some((root.logdet, root.logdet_error));
        self.root = Some(root);
        self
    }

    /// The terms of `tr(H⁻¹·λ S)` for this penalty at `λ = scale`, one for each mode, from the
    /// root's left singular vectors: `λ·v_jᵀ S v_j / σ_j = ‖U_k[:, j]‖²`.
    ///
    /// From the eigenvectors, `λ·g_jᵀ S g_j` carries `v_j`'s error through `√λ·R` and divides it by
    /// `σ_j`. That moved a gradient by 2.6e-3 with a penalty at λ = 2.95e7 beside a mode at σ ≈
    /// 3e-7 (#2959).
    pub(crate) fn root_penalty_mode_terms(&self, penalty: usize, scale: f64) -> Option<Array1<f64>> {
        Some(column_energies(self.penalty_range(penalty, scale)?.rows()))
    }

    /// Per-mode terms `λ·g_jᵀSg_j = λ‖Rg_j‖²` of `tr(G_ε·λS)`, from the root's left singular
    /// vectors when this operator was priced from the root at this `λ`, else from the
    /// eigenvectors.
    ///
    /// The squared block `S = RᵀR` rounds at `ε‖S‖`, which a soft mode divides by its `σ_j`: with
    /// `λ = 10⁶` beside a mode at `σ = 2` that put 1e-10 into a gradient of 1e-6.
    fn penalty_mode_terms(&self, penalty: usize, drift: &BlockRootDrift<'_>) -> Array1<f64> {
        self.root_penalty_mode_terms(penalty, drift.scale).unwrap_or_else(|| {
            column_energies(Self::block_root_through(&self.g_factor, drift).view()) * drift.scale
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

    /// `tr(G_ε(H)·λS) − rank(S)` for a penalty that is alone on its span, so that
    /// `∂_ρ log|S_λ|₊` is its rank, reduced eigenpair by eigenpair.
    ///
    /// On an over-smoothed rail `H ≈ λS` the trace approaches the rank, and the difference of the
    /// two sums keeps the rounding of either. With `P` the orthogonal projector onto `range(S)`,
    /// `Σ_j u_jᵀPu_j = rank(S)` over the complete eigenbasis, so
    ///
    /// ```text
    ///   Σ_j (λ‖Rg_j‖² − ‖Pu_j‖²)
    /// ```
    ///
    /// is the same number with every term on the gradient's own `O(1/λ)` scale. It holds for a
    /// spectrum with dropped modes: the trace reads the masked `g_j`, the projector every `u_j`.
    pub(crate) fn fused_logdet_gradient_minus_rank(
        &self,
        penalty: usize,
        drift: &BlockRootDrift<'_>,
    ) -> f64 {
        use gam_linalg::faer_ndarray::FaerQr;
        let u_block = self.eigenvectors.slice(ndarray::s![drift.start..drift.end, ..]);
        let within = if drift.root.nrows() == drift.root.ncols() {
            u_block.to_owned()
        } else {
            let (range, _) =
                drift.root.t().to_owned().qr().expect("canonical penalty root QR");
            assert_eq!(
                range.ncols(),
                drift.root.nrows(),
                "canonical penalty root rows must be structurally independent"
            );
            gam_linalg::faer_ndarray::fast_atb(&range, &u_block)
        };
        (self.penalty_mode_terms(penalty, drift) - column_energies(within.view())).sum()
    }

    /// [`Self::fused_logdet_gradient_minus_rank`] for a penalty that overlaps others, whose
    /// `det1[k] = λ_k·tr(S_λ⁺ S_k)` is no whole number.
    ///
    /// The share of `det1[k]` that belongs to an eigenpair is read in the range of the joint
    /// penalty `S_λ = Σ_l λ_l S_l`, through its whitening factor `W_S` with `W_S W_Sᵀ = S_λ⁺`:
    ///
    /// ```text
    ///   w_jk = λ_k · u_jᵀ S_λ⁺ S_k u_j = λ_k · (R_k W_S W_Sᵀ u_j)·(R_k u_j),   S_k = R_kᵀR_k
    ///   fused_k = Σ_j [ φ'(σ_j)·(u_jᵀ λ_k S_k u_j) − w_jk ]
    /// ```
    ///
    /// Over the complete eigenbasis `Σ_j w_jk = det1[k]`, so this is `tr(G_ε λ_k S_k) − det1[k]`,
    /// subtracted eigenpair by eigenpair. Where a strong penalty makes `H → S_λ`,
    /// `u_jᵀ[φ'(σ_j)I − S_λ⁺] → 0` in every direction and each term stays at the true O(1/λ_k). The
    /// root keeps the error at the order of `W_S`'s own. `W_S` covers the coefficients from
    /// `whitening_start` on.
    ///
    /// Under a masked null space the weights still run over all eigenvectors and the trace over the
    /// active ones, which gives `trace_active − det1[k]`.
    ///
    /// Returns `(fused_k, Σ_j w_jk)`. The caller uses the first only where the second agrees with
    /// the cost's own `det1[k]`: elsewhere `det1` is not this joint quantity.
    pub(crate) fn fused_logdet_gradient_weighted_block(
        &self,
        penalty: usize,
        drift: &BlockRootDrift<'_>,
        whitening: &Array2<f64>,
        whitening_start: usize,
    ) -> (f64, f64) {
        let covered = whitening_start..whitening_start + whitening.nrows();
        let whitened = whitening.t().dot(&self.eigenvectors.slice(ndarray::s![covered, ..]));
        let local = drift.start - whitening_start..drift.end - whitening_start;
        let through =
            drift.root.dot(&whitening.slice(ndarray::s![local, ..])).dot(&whitened);
        let direct = Self::block_root_through(&self.eigenvectors, drift);
        let weights = (through * direct).sum_axis(ndarray::Axis(0)) * drift.scale;
        ((self.penalty_mode_terms(penalty, drift) - &weights).sum(), weights.sum())
    }

    /// `tr(G_ε Ḧ_kk) + Γ-cross(Ḣ_k, Ḣ_k)`, twice the share of `½log|H|` in the second derivative
    /// along one `ρ_k`, without cancellation.
    ///
    /// For a pure penalty coordinate `Ḣ_k = Ḧ_kk = A = λ_k S_k`, and with `Ã = Uᵀ A U`,
    /// `φ'(σ) = 1/√(σ²+4ε²)` and the divided differences `Γ`, `Γ_aa = −σ_a/(σ_a²+4ε²)^{3/2}`, the
    /// two sums
    ///
    /// ```text
    ///   Σ_a φ'_a Ã_aa  → rank(S_k)        Σ_{ab} Γ_ab Ã_ab²  → −rank(S_k)
    /// ```
    ///
    /// nearly cancel where `H ≈ λ_k S_k`. The truth there is the tail `+c·e^{−ρ}`, of order 1/λ_k,
    /// and the plain difference is rounding: outer Hessian diagonals came back with the gradient's
    /// sign (#2348). So each diagonal term is paired with its own cross term,
    ///
    /// ```text
    ///   φ'_a Ã_aa + Γ_aa Ã_aa²  =  φ'_a · Ã_aa · (σ_a·b_a + 4ε²) / (σ_a²+4ε²),   b_a = σ_a − Ã_aa
    /// ```
    ///
    /// where `b_a`, the share of `H − A`, is O(1) while `σ_a` and `Ã_aa` are O(λ_k). The terms
    /// `a ≠ b` are single products without cancellation: `Ã_ab = −u_aᵀ(H−A)u_b` within the block.
    /// The result is that of `trace_logdet_block_local(S_k, λ_k, ..) +
    /// trace_logdet_hessian_cross(A, A)`, the share between kept and dropped eigenpairs included.
    ///
    /// `Ã` is read through the penalty's root. The rounding of the squared block is linear in
    /// `ε·λ_k‖S_k‖`, which a soft mode divides by its `σ²`: at `λ = 1.2e15` that gave `-5.96e4` for
    /// a curvature of zero. An operator priced from a root that carries this penalty reads the
    /// number off the root's left factor as a sum of squares, which can neither cancel nor change
    /// sign.
    pub(crate) fn fused_logdet_hessian_diagonal_block(
        &self,
        penalty: usize,
        drift: &BlockRootDrift<'_>,
    ) -> f64 {
        if let Some(range) = self.penalty_range(penalty, drift.scale) {
            return range.curvature();
        }
        let mut a_tilde =
            gam_linalg::faer_ndarray::fast_ata(&Self::block_root_through(&self.eigenvectors, drift));
        a_tilde *= drift.scale;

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
                if b == a {
                    continue;
                }
                // A pair of two active modes is met once from each side.
                let sides = if self.active_mask[b] { 1.0 } else { 2.0 };
                let cross = a_tilde[[a, b]];
                fused += sides * self.logdet_hessian_kernel[[a, b]] * cross * cross;
            }
        }
        fused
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

    /// Every pairwise [`Self::trace_logdet_hessian_cross_rotated`] of the rotated drifts
    /// `R_0 … R_{m−1}`: the symmetric matrix of `Σ_{a,b} K[a,b] · R_i[a,b] · R_j[b,a]`.
    ///
    /// Pair by pair that is `m(m+1)/2` sweeps over `p²` entries. Row by row `a` it is one product
    /// for all pairs,
    ///
    /// ```text
    ///   T += W_a · C_aᵀ,   W_a[i, b] = K[a,b] · R_i[a,b],   C_a[j, b] = R_j[b,a],
    /// ```
    ///
    /// the same `m² p²` multiplications on contiguous operands with `O(m p)` scratch.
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
            EigenbasisDrift::Root { root, .. } => {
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
    pub(crate) fn block_root_through(factor: &Array2<f64>, drift: &BlockRootDrift<'_>) -> Array2<f64> {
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
                    let carried = penalty.and_then(|k| self.penalty_range(k, root.scale));
                    let (b, scale) = match carried {
                        Some(range) => (range.rows().to_owned(), 1.0),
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

    fn with_added(
        &self,
        scale: f64,
        added: &SignedRows,
    ) -> Result<Arc<dyn HessianFactorization>, String> {
        let added = added.curvature();
        let mode = PseudoLogdetMode::PositiveDefinite;
        match self.parts.as_deref() {
            Some(parts) => factor_penalized_curvature(parts.with_added(scale, &added), mode),
            None => factor_joint_hessian(&(&self.matrix + &(added * scale)), mode),
        }
    }

    fn root_range(&self) -> Option<RootRange<'_>> {
        self.root.as_ref().map(|root| RootRange {
            basis: &root.left,
            against: &root.against,
            penalties: &root.penalties,
        })
    }

    fn assemble_h_dense_for_tangent_projection(&self) -> Result<Array2<f64>, String> {
        Ok(self.matrix.clone())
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
        // `H_reg⁻¹ v = Σ_j (1/r_ε(σ_j)) (uⱼᵀv) uⱼ` over the active eigenpairs. An inactive one
        // would add a huge component along the numerical null space, which is no part of the mode's
        // response `dβ̂/dρ`.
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

    fn trace_hinv_operator(&self, op: &dyn HyperOperator) -> f64 {
        op.trace_projected_factor_cached(&self.w_factor, &self.projected_factor_cache)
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
        // `h^G_i = ‖(X G)_{i,:}‖²` with `G_ε = G Gᵀ`, `G = self.g_factor`. The product `X G` is the
        // largest cost at many rows, so it goes through faer's parallel kernel, in chunks of rows:
        // an operator-backed design is never written out.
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
        if let Some(energy) = x.structured_row_energy(self.g_factor.view()) {
            return energy;
        }
        for_each_projected_row_chunk(x, &self.g_factor, |_, xg, start| {
            for (local, row) in xg.outer_iter().enumerate() {
                h[start + local] = row.iter().map(|v| v * v).sum();
            }
        });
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
        op.trace_projected_factor_cached(&self.g_factor, &self.projected_factor_cache)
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

    fn active_rank(&self) -> usize {
        self.active_mask.iter().filter(|&&active| active).count()
    }

    fn dim(&self) -> usize {
        self.n_dim
    }

    /// Weyl (#2954): the eigensolver returns the exact spectrum of `H + E` with `‖E‖₂ ≤ p·ε·‖H‖₂`,
    /// so each eigenvalue moves by at most that and `log|H|₊ = Σ_active ln σ_i` by at most
    /// `p·ε·‖H‖₂·Σ_active 1/σ_i` to first order. No scaling of the diagonal tightens it. An
    /// operator whose value comes from an LLT ([`DenseSpectralOperator::with_cholesky_logdet`]) or
    /// from a root reports that bound instead.
    fn logdet_forward_error(&self) -> Option<f64> {
        let bound = match self.factored_logdet {
            Some((_, bound)) => bound,
            None => {
                let active = self.reg_eigenvalues.iter().zip(&self.active_mask);
                gam_linalg::roundoff::symmetric_spectrum_rounding_band(&self.raw_eigenvalues)
                    * active
                        .filter(|(_, active)| **active)
                        .map(|(value, _)| value.abs().recip())
                        .sum::<f64>()
            }
        };
        bound.is_finite().then_some(bound)
    }

    fn logdet_traces_match_hinv_kernel(&self) -> bool {
        false
    }
}
