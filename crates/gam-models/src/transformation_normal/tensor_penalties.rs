use super::*;

pub(crate) fn ctn_penalty_scale_log_lambdas(
    penalties: &[PenaltyMatrix],
    likelihood_diagonal_mean: f64,
) -> Result<Array1<f64>, String> {
    if penalties.is_empty() {
        return Ok(Array1::zeros(0));
    }
    if !likelihood_diagonal_mean.is_finite() || likelihood_diagonal_mean <= 0.0 {
        return Err("CTN smoothing seed requires a finite positive likelihood scale".to_string());
    }
    let mut seed = Array1::zeros(penalties.len());
    for (index, penalty) in penalties.iter().enumerate() {
        let scale = penalty_diag_scale(penalty);
        if !scale.is_finite() || scale <= 0.0 {
            return Err(format!("CTN smoothing penalty {index} has no finite positive scale"));
        }
        // Match the initial effective penalty scale to the likelihood scale.
        // Clamping log(lambda) at zero makes the starting model depend on the
        // arbitrary units of S: a small lambda can multiply a very large
        // response-derivative penalty into appropriate regularization. Compute
        // in log space so the ratio itself need not be representable.
        seed[index] = likelihood_diagonal_mean.ln() - scale.ln();
    }
    Ok(seed)
}

pub(crate) fn penalty_diag_scale(penalty: &PenaltyMatrix) -> f64 {
    match penalty {
        PenaltyMatrix::Dense(matrix) => {
            matrix_diag_mean_abs(matrix).max(matrix_frobenius_rms(matrix))
        }
        PenaltyMatrix::Diagonal(diagonal) => {
            if diagonal.is_empty() {
                0.0
            } else {
                let mean_abs = diagonal.iter().map(|value| value.abs()).sum::<f64>()
                    / diagonal.len() as f64;
                let root_mean_square = (diagonal.iter().map(|value| value * value).sum::<f64>()
                    / diagonal.len() as f64)
                    .sqrt();
                mean_abs.max(root_mean_square)
            }
        }
        PenaltyMatrix::KroneckerFactored { left, right } => {
            let diag_scale = matrix_diag_mean_abs(left) * matrix_diag_mean_abs(right);
            let frob_scale = matrix_frobenius_rms(left) * matrix_frobenius_rms(right);
            diag_scale.max(frob_scale)
        }
        PenaltyMatrix::Blockwise { local, .. } => {
            matrix_diag_mean_abs(local).max(matrix_frobenius_rms(local))
        }
        PenaltyMatrix::Labeled { inner, .. } => penalty_diag_scale(inner),
        PenaltyMatrix::Fixed { inner, .. } => penalty_diag_scale(inner),
    }
}

pub(crate) fn matrix_diag_mean_abs(matrix: &Array2<f64>) -> f64 {
    let d = matrix.nrows().min(matrix.ncols());
    if d == 0 {
        return 0.0;
    }
    matrix.diag().iter().map(|v| v.abs()).sum::<f64>() / d as f64
}

pub(crate) fn matrix_frobenius_rms(matrix: &Array2<f64>) -> f64 {
    let d = matrix.nrows().max(1).min(matrix.ncols().max(1));
    (matrix.iter().map(|v| v * v).sum::<f64>() / d as f64).sqrt()
}

/// Build the direct-α (gam#2306) tensor product penalties in Kronecker-separable
/// form.
///
/// In the direct-α chart the transformation `h(y, x) = Σ_k α_k(x) v_k(y)` is
/// linear in the tensor coefficients `A ∈ R^{p_resp × p_cov}` (`β = vec(A)`,
/// row-major so `β[k·p_cov + a] = A[k, a]`), so the SPEC-5 function-space
/// roughness of `h` is exactly quadratic in `β`.
///
/// - Covariate roughness `∫∫ (L_x h)² dμ_y(y) dx = ½ βᵀ (G_y ⊗ S_{x,j}) β` with
///   `S_{x,j}` the covariate roughness Gram and `G_y = Vᵀ W V` the response
///   value-basis mass Gram under the empirical (weighted) data measure — never
///   an identity coefficient matrix, which equals the function integral only for
///   an orthonormal response basis. The location row `v_0 ≡ 1` participates:
///   this is the main-effect-of-`x` smoothing of the conditional centering
///   field, and a constant centering field lies in `null(S_{x,j})`, so the free
///   intercept is left unpenalized exactly. `G_y` is independent of the covariate
///   spatial hyper `κ` (the response basis is reused across `κ` iterations), so
///   the existing `dS_{x,j}/dκ` psi-derivative path — lifted through the same
///   `G_y` — keeps the outer criterion and its gradient in sync.
/// - Response roughness `½ βᵀ (S_{y,m} ⊗ G_x) β` with `G_x = Ψ(κ)ᵀ W Ψ(κ)` the
///   covariate value-basis mass Gram. `G_x` MOVES with the covariate spatial
///   hyper `κ`, so the response and double penalties carry a matching
///   `dG_x/dκ` / `d²G_x/dκ²` psi-derivative channel (emitted in
///   [`build_tensor_psi_derivatives`]) to keep the outer criterion and its
///   κ-gradient/Hessian in sync.
///
/// The returned [`CtnTensorPenaltyLayout`] pins the assembled order
/// `[covariate.., response.., double?]`, which the psi-derivative channel relies
/// on to address the `G_x`-bearing penalties by index.
pub(crate) fn build_tensor_penalties_kronecker(
    response_penalties: &[Array2<f64>],
    covariate_penalties: Vec<PenaltyMatrix>,
    response_val: ArrayView2<'_, f64>,
    covariate_dense: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    p_resp: usize,
    p_cov: usize,
    affine_shape: ArrayView1<'_, f64>,
    config: &TransformationNormalConfig,
) -> Result<(Vec<PenaltyMatrix>, CtnTensorPenaltyLayout), String> {
    // Function-space mass Grams under the empirical (weighted) data measure.
    // `G_y` (response) is κ-independent; `G_x` (covariate) moves with κ.
    let g_resp = weighted_function_gram(response_val, weights, p_resp, "response")?;
    let g_cov = weighted_function_gram(covariate_dense, weights, p_cov, "covariate")?;
    // Full-rank coefficient-space ridge for the double (null-shrinkage) penalty.
    let eye_cov = Array2::<f64>::eye(p_cov);

    // Shape-only response ridge (double-penalty null shrinkage). The location
    // row is the conditional centering field, identified by the likelihood; keep
    // it outside every SCOP shrinkage penalty so population shifts stay freely
    // calibrated in the selected covariate span.
    //
    // The AFFINE direction is excluded for exactly the same reason, and gam#2600
    // is what happens when it is not: a ridge that reaches every shape direction
    // has its unique minimiser at `α = 0`, i.e. `h' ≡ 0`, so it cancels the
    // order-2 roughness's affine null and there is a λ at which the penalized
    // objective prefers a CONSTANT transformation to the data. The scale of the
    // transformation is identified by the likelihood — `log h'` is the barrier
    // that keeps `h'` positive — so it belongs outside the shrinkage exactly as
    // the location does. Subtracting the rank-one orthogonal projector onto that
    // direction keeps this an idempotent coefficient-space projector (PSD, and
    // still full rank on every remaining weakly-identified shape×covariate
    // direction, which is what the ridge is for).
    if affine_shape.len() + 1 != p_resp {
        return Err(format!(
            "CTN double-penalty null shrinkage: affine shape direction has length {}, expected \
             {} for a {p_resp}-column response block",
            affine_shape.len(),
            p_resp.saturating_sub(1),
        ));
    }
    let mut shape_resp = Array2::<f64>::eye(p_resp);
    shape_resp[[0, 0]] = 0.0;
    let affine_norm_sq = affine_shape.dot(&affine_shape);
    if !(affine_norm_sq > 0.0) || !affine_norm_sq.is_finite() {
        return Err(format!(
            "CTN double-penalty null shrinkage: affine shape direction has squared norm \
             {affine_norm_sq}, which cannot define a projector"
        ));
    }
    for row in 0..affine_shape.len() {
        for col in 0..affine_shape.len() {
            shape_resp[[row + 1, col + 1]] -=
                affine_shape[row] * affine_shape[col] / affine_norm_sq;
        }
    }

    let mut penalties = Vec::new();

    // Covariate roughness: G_y ⊗ S_{x,j}.
    let n_covariate = covariate_penalties.len();
    for s_cov in covariate_penalties {
        let fixed_log_lambda = s_cov.fixed_log_lambda();
        let right = match s_cov {
            PenaltyMatrix::Dense(right) => right,
            penalty @ (PenaltyMatrix::Diagonal(_) | PenaltyMatrix::Blockwise { .. }) => {
                penalty.to_dense()
            }
            PenaltyMatrix::Labeled { inner, .. } => inner.to_dense(),
            PenaltyMatrix::Fixed { inner, .. } => inner.to_dense(),
            PenaltyMatrix::KroneckerFactored { .. } => {
                return Err(
                    "transformation covariate penalties must be single-block, not already Kronecker-factored"
                        .to_string(),
                )
            }
        };
        let penalty = PenaltyMatrix::KroneckerFactored {
            left: g_resp.clone(),
            right,
        };
        penalties.push(match fixed_log_lambda {
            Some(value) => penalty.with_fixed_log_lambda(value),
            None => penalty,
        });
    }

    // Response roughness: S_{y,m} ⊗ G_x.
    let n_response = response_penalties.len();
    for s_resp in response_penalties {
        penalties.push(PenaltyMatrix::KroneckerFactored {
            left: s_resp.clone(),
            right: g_cov.clone(),
        });
    }

    // Double penalty: full-rank shape-row ridge `shape_resp ⊗ I_cov`. This is
    // the null-shrinkage that makes the penalized Hessian positive-definite on
    // weakly-identified shape×covariate directions, so its covariate factor MUST
    // be full rank — NOT the function-measure Gram `G_x = Ψᵀ W Ψ`, which is
    // itself rank-deficient at ill-conditioned covariate designs and would leave
    // exactly those directions unpinned (`rank_deficient_H_pen`). The primary
    // roughness penalties above carry the function measure; the null-shrinkage
    // ridge is a coefficient-space operation and stays κ-independent.
    if config.double_penalty {
        penalties.push(PenaltyMatrix::KroneckerFactored {
            left: shape_resp,
            right: eye_cov,
        });
    }

    let layout = CtnTensorPenaltyLayout {
        n_covariate,
        n_response,
        has_double: config.double_penalty,
    };
    // The psi-derivative channel addresses the G_x-bearing penalties by the
    // index arithmetic this layout defines; an inconsistent assembly order would
    // silently desync the κ-derivatives.
    if penalties.len() != layout.total() {
        return Err(format!(
            "CTN tensor penalty count {} disagrees with layout total {}",
            penalties.len(),
            layout.total()
        ));
    }
    Ok((penalties, layout))
}

/// Assembled order and counts of the CTN tensor penalty list. The list is laid
/// out as `[covariate.., response.., double?]`; the response and double
/// penalties carry the κ-moving `G_x` factor, so [`build_tensor_psi_derivatives`]
/// uses these ranges to emit their `dG_x/dκ` derivative components at the right
/// indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CtnTensorPenaltyLayout {
    pub n_covariate: usize,
    pub n_response: usize,
    pub has_double: bool,
}

impl CtnTensorPenaltyLayout {
    pub fn total(&self) -> usize {
        self.n_covariate + self.n_response + usize::from(self.has_double)
    }

    /// Indices of the response-roughness penalties (`S_{y,m} ⊗ G_x`) — the only
    /// penalties carrying the κ-moving covariate mass Gram.
    pub(crate) fn response_indices(&self) -> std::ops::Range<usize> {
        self.n_covariate..self.n_covariate + self.n_response
    }
}

/// Weighted function-space mass Gram `Bᵀ diag(w) B` of a value basis `B`
/// (`n × p`) under the empirical measure `w`.
pub(crate) fn weighted_function_gram(
    basis: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    p: usize,
    label: &str,
) -> Result<Array2<f64>, String> {
    if basis.ncols() != p {
        return Err(format!(
            "{label} value basis has {} columns, expected {p}",
            basis.ncols()
        ));
    }
    if basis.nrows() != weights.len() {
        return Err(format!(
            "{label} value basis has {} rows but {} weights",
            basis.nrows(),
            weights.len()
        ));
    }
    let weighted = weight_rows(&basis.to_owned(), &weights.to_owned());
    let gram = basis.t().dot(&weighted);
    // Symmetrize against round-off so the factor is exactly symmetric PSD.
    let mut sym = &gram + &gram.t();
    sym.mapv_inplace(|v| 0.5 * v);
    Ok(sym)
}

/// Weighted cross Gram `Aᵀ diag(w) B` of two row-aligned bases `A` (`n × p`) and
/// `B` (`n × q`) under the empirical measure `w`. Used to differentiate the
/// covariate mass Gram `G_x = Ψᵀ W Ψ`: `dG_x/dκ_a = M + Mᵀ` with
/// `M = (∂Ψ/∂κ_a)ᵀ W Ψ`, and the second derivative adds the analogous
/// `(∂²Ψ/∂κ_a∂κ_b)ᵀ W Ψ` and `(∂Ψ/∂κ_a)ᵀ W (∂Ψ/∂κ_b)` cross terms.
pub(crate) fn weighted_cross_gram(
    a: ArrayView2<'_, f64>,
    b: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<Array2<f64>, String> {
    if a.nrows() != weights.len() || b.nrows() != weights.len() {
        return Err(format!(
            "weighted_cross_gram row/weight mismatch: left {}x{}, right {}x{}, {} weights \
             (both factors must have one row per observation; an unconformable factor here is \
             usually an unmaterialized 0x0 x_psi placeholder — materialize it from the implicit \
             operator before contracting)",
            a.nrows(),
            a.ncols(),
            b.nrows(),
            b.ncols(),
            weights.len()
        ));
    }
    let weighted = weight_rows(&b.to_owned(), &weights.to_owned());
    Ok(a.t().dot(&weighted))
}

/// Symmetrize a cross-Gram contribution: `M + Mᵀ`. Used to assemble the exact
/// symmetric derivative matrices `dG_x/dκ` and `d²G_x/dκ²`.
pub(crate) fn symmetrize_sum(m: &Array2<f64>) -> Array2<f64> {
    m + &m.t()
}

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------

/// Multiply each row of a matrix by the corresponding weight.
pub(crate) fn weight_rows(x: &Array2<f64>, w: &Array1<f64>) -> Array2<f64> {
    let n = x.nrows();
    let p = x.ncols();
    assert_eq!(n, w.len());
    let mut out = Array2::zeros((n, p));
    ndarray::Zip::from(out.rows_mut())
        .and(x.rows())
        .and(w)
        .par_for_each(|mut o_row, x_row, &wi| {
            for j in 0..p {
                o_row[j] = x_row[j] * wi;
            }
        });
    out
}
