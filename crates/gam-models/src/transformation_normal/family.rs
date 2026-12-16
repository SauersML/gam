use super::*;

pub(crate) fn beta_bits_match(cached: &Array1<f64>, candidate: &Array1<f64>) -> bool {
    cached.len() == candidate.len()
        && cached
            .iter()
            .zip(candidate.iter())
            .all(|(&left, &right)| left.to_bits() == right.to_bits())
}

/// Declared null dimension of one CTN tensor penalty (#3023).
///
/// Every CTN penalty is `A ⊗ B` for symmetric PSD factors (covariate roughness
/// `G_y ⊗ S_x`, response roughness `S_y ⊗ G_x`, the shape ridge
/// `P_shape ⊗ I`), whose spectrum is the products of the factors' spectra, so
/// `nullity(A ⊗ B) = p_a·p_b − rank(A)·rank(B)`. Resolving each small factor
/// separately keeps the declaration exact where the assembled product's
/// spectrum would multiply two resolution errors together.
fn tensor_penalty_nullity(penalty: &PenaltyMatrix, index: usize) -> Result<usize, String> {
    match penalty {
        PenaltyMatrix::KroneckerFactored { left, right } => {
            crate::survival::time_margin_metric::kronecker_nullspace_dimension(left, right)
        }
        PenaltyMatrix::Fixed { inner, .. } | PenaltyMatrix::Labeled { inner, .. } => {
            tensor_penalty_nullity(inner, index)
        }
        PenaltyMatrix::Dense(_) | PenaltyMatrix::Diagonal(_) | PenaltyMatrix::Blockwise { .. } => {
            Err(format!(
                "transformation tensor penalty {index} is not Kronecker-factored, so its null \
                 dimension cannot be declared from its factors"
            ))
        }
    }
}

/// Per-observation location and scale that seed the transformation model's affine
/// coefficients (see `estimate_default_warm_start`).
#[derive(Clone, Debug)]
pub(crate) struct TransformationWarmStart {
    /// μ(x_i): conditional mean of the response at each observation's covariates.
    pub location: Array1<f64>,
    /// τ(x_i): conditional standard deviation at each observation's covariates.
    pub scale: Array1<f64>,
}

// ---------------------------------------------------------------------------
// The family
// ---------------------------------------------------------------------------

/// Conditional transformation model mapping Y|x to N(0,1).
///
/// Single-block `CustomFamily` over the coefficient matrix `A`
/// (`p_resp × p_cov`, stored row-major): the rows of its two designs are
/// `[1, I_k(y_i)] ⊗ ψ(x_i)` for `h` and `[0, M_k(y_i)] ⊗ ψ(x_i)` for `h'`.
/// Every field is shared, so a clone costs a few reference counts.
#[derive(Clone)]
pub struct TransformationNormalFamily {
    /// The response side, fixed for the whole fit.
    pub(crate) basis: Arc<ResponseBasis>,
    /// The covariate rows `ψ(x_i)` (`n × p_cov`), rebuilt when κ moves.
    pub(crate) covariate_rows: Arc<Array2<f64>>,
    /// The value design `[1, I_k(y_i)] ⊗ ψ(x_i)` in factored form.
    pub(crate) design: DesignMatrix,
    /// Non-negative row weights.
    pub(crate) weights: Arc<Array1<f64>>,
    /// Additive offset of the transformation, without the monotonicity floor.
    pub(crate) offset: Arc<Array1<f64>>,
    pub(crate) tensor_penalties: Vec<PenaltyMatrix>,
    /// Which of `tensor_penalties` carry the κ-moving covariate Gram.
    pub(crate) tensor_penalty_layout: CtnTensorPenaltyLayout,
    pub(crate) initial_beta: Array1<f64>,
    /// The row quantities of the last β asked for. A line search and the
    /// workspaces built at the point it accepts ask for the same β.
    pub(crate) row_quantity_cache: Arc<Mutex<Option<RowQuantities>>>,
    /// The part of the coefficient Hessian that does not depend on β.
    pub(crate) value_gram: Arc<gam_runtime::resource::RayonSafeOnce<Array2<f64>>>,
}

/// `h`, `h'` and what the likelihood needs of them at one β.
#[derive(Clone)]
pub(crate) struct RowQuantities {
    pub(crate) beta: Arc<Array1<f64>>,
    pub(crate) h: Arc<Array1<f64>>,
    pub(crate) h_prime: Arc<Array1<f64>>,
    /// Derivatives of `−w ln h'` in `h'`, orders one to four.
    pub(crate) barrier: Arc<[Array1<f64>; 4]>,
    /// The most-likely-transformation log-likelihood
    /// `Σ w (−½h² − ½ln 2π + ln h')`. The normal density is not renormalized by
    /// the mass between the support endpoints (gam#2600); its constant is kept
    /// so that the value is comparable with other implementations.
    pub(crate) log_likelihood: f64,
}

impl RowQuantities {
    /// A row with a derivative outside the `f64` range is refused, so that the
    /// outer solver retreats instead of using a clamped one.
    pub(crate) fn new(
        beta: &Array1<f64>,
        h: Array1<f64>,
        h_prime: Array1<f64>,
        weights: &Array1<f64>,
    ) -> Result<Self, String> {
        let barrier = [
            weights / &h_prime * -1.0,
            weights / &h_prime.mapv(|q| q.powi(2)),
            weights / &h_prime.mapv(|q| q.powi(3)) * -2.0,
            weights / &h_prime.mapv(|q| q.powi(4)) * 6.0,
        ];
        for (order, derivative) in (1..).zip(&barrier) {
            if let Some((i, value)) = derivative
                .iter()
                .enumerate()
                .find(|(_, value)| !value.is_finite())
            {
                return Err(TransformationNormalError::NonFinite {
                    reason: format!(
                        "CTN row {i}: w/h'^{order} gives {value} at h' = {}, outside the finite \
                         exact-derivative range",
                        h_prime[i]
                    ),
                }
                .into());
            }
        }
        let normal_constant = 0.5 * (2.0 * std::f64::consts::PI).ln();
        let log_likelihood = h
            .iter()
            .zip(&h_prime)
            .zip(weights)
            .map(|((&h, &q), &w)| w * (-0.5 * h * h - normal_constant + q.ln()))
            .sum::<f64>();
        if !log_likelihood.is_finite() {
            return Err(TransformationNormalError::NonFinite {
                reason: format!("CTN log-likelihood is not finite ({log_likelihood})"),
            }
            .into());
        }
        Ok(Self {
            beta: Arc::new(beta.clone()),
            h: Arc::new(h),
            h_prime: Arc::new(h_prime),
            barrier: Arc::new(barrier),
            log_likelihood,
        })
    }

    pub(crate) fn matches_beta(&self, beta: &Array1<f64>) -> bool {
        beta_bits_match(&self.beta, beta)
    }
}

impl TransformationNormalFamily {
    /// The family over a response basis at one covariate geometry.
    pub(crate) fn new(
        basis: Arc<ResponseBasis>,
        weights: &Array1<f64>,
        offset: &Array1<f64>,
        covariate_design: &DesignMatrix,
        covariate_penalties: Vec<PenaltyMatrix>,
        config: &TransformationNormalConfig,
    ) -> Result<Self, String> {
        let n = basis.response.len();
        for (what, rows) in [
            ("covariate design rows", covariate_design.nrows()),
            ("weights length", weights.len()),
            ("offset length", offset.len()),
        ] {
            if rows != n {
                return Err(TransformationNormalError::InvalidInput {
                    reason: format!("response length {n} != {what} {rows}"),
                }
                .into());
            }
        }
        let p_cov = covariate_design.ncols();
        if p_cov == 0 {
            return Err(TransformationNormalError::DesignDegenerate {
                reason: "covariate design has zero columns".to_string(),
            }
            .into());
        }
        for (what, values) in [("weights", weights), ("offset", offset)] {
            if let Some((i, value)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(TransformationNormalError::NonFinite {
                    reason: format!("{what}[{i}] is not finite: {value}"),
                }
                .into());
            }
        }
        if let Some((i, weight)) = weights.iter().enumerate().find(|(_, w)| **w < 0.0) {
            return Err(TransformationNormalError::InvalidInput {
                reason: format!("weights[{i}] must be non-negative: {weight}"),
            }
            .into());
        }
        for (i, penalty) in covariate_penalties.iter().enumerate() {
            let (rows, columns) = penalty.shape();
            if rows != p_cov || columns != p_cov {
                return Err(TransformationNormalError::InvalidInput {
                    reason: format!(
                        "covariate penalty {i} has shape ({rows}, {columns}), expected \
                         ({p_cov}, {p_cov})"
                    ),
                }
                .into());
            }
        }

        let initial_beta = compute_warm_start(
            &basis,
            weights,
            offset,
            covariate_design,
            &covariate_penalties,
        )?;
        let covariate_rows = Arc::new(
            covariate_design
                .try_row_chunk(0..n)
                .map_err(|e| format!("CTN covariate design materialization failed: {e}"))?,
        );
        let p_resp = basis.p_resp();
        let affine_shape = affine_shape_direction(
            basis.knots.view(),
            basis.degree,
            p_resp - CTN_LOCATION_COLUMNS,
        )?;
        let (tensor_penalties, tensor_penalty_layout) = build_tensor_penalties_kronecker(
            &basis.penalties,
            covariate_penalties,
            basis.value.view(),
            covariate_rows.view(),
            weights.view(),
            p_resp,
            p_cov,
            affine_shape.view(),
            config,
        )?;
        let design = tensor_design(&basis.value, &covariate_rows)?;
        Ok(Self {
            basis,
            covariate_rows,
            design: DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(design))),
            weights: Arc::new(weights.clone()),
            offset: Arc::new(offset.clone()),
            tensor_penalties,
            tensor_penalty_layout,
            initial_beta,
            row_quantity_cache: Arc::new(Mutex::new(None)),
            value_gram: Arc::new(gam_runtime::resource::RayonSafeOnce::new()),
        })
    }

    /// Response basis metadata for serialization/prediction.
    pub fn response_knots(&self) -> &Array1<f64> {
        &self.basis.knots
    }
    /// The shape coefficients are the I-spline coordinates themselves.
    pub fn response_transform(&self) -> Array2<f64> {
        Array2::eye(self.p_resp() - CTN_LOCATION_COLUMNS)
    }
    pub fn response_degree(&self) -> usize {
        self.basis.degree
    }
    pub fn response_median(&self) -> f64 {
        self.basis.median
    }

    /// Derive the one cold-start smoothing vector from the likelihood/penalty
    /// scale ratio.
    ///
    /// The likelihood scale is the mean diagonal of `Xᵀ W X`; a row of `X` is a
    /// Kronecker product, so its squared norm is the product of the two squared
    /// norms and no Gram is formed.
    pub(crate) fn penalty_scale_log_lambdas(&self) -> Result<Array1<f64>, String> {
        let trace = self
            .weights
            .iter()
            .zip(self.basis.value.rows())
            .zip(self.covariate_rows.rows())
            .map(|((&w, value), covariate)| w * value.dot(&value) * covariate.dot(&covariate))
            .sum::<f64>();
        ctn_penalty_scale_log_lambdas(&self.tensor_penalties, trace / self.p_total() as f64)
    }

    /// Return the single coefficient block under one explicit smoothing state.
    /// Family geometry owns penalties and coefficients; rho belongs to the
    /// optimizer/block state and has exactly one caller-supplied authority.
    pub(crate) fn block_spec(
        &self,
        initial_log_lambdas: &Array1<f64>,
    ) -> Result<ParameterBlockSpec, String> {
        if initial_log_lambdas.len() != self.tensor_penalties.len() {
            return Err(TransformationNormalError::InvalidInput {
                reason: format!(
                    "transformation smoothing vector has length {}, expected {}",
                    initial_log_lambdas.len(),
                    self.tensor_penalties.len(),
                ),
            }
            .into());
        }
        gam_problem::validate_log_strengths(initial_log_lambdas.iter().copied())
            .map_err(|error| format!("invalid transformation smoothing strength: {error}"))?;
        let offset = self.offset.as_ref() + &self.basis.floor_offset;
        let nullspace_dims = self
            .tensor_penalties
            .iter()
            .enumerate()
            .map(|(index, penalty)| tensor_penalty_nullity(penalty, index))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(ParameterBlockSpec {
            name: "transformation".to_string(),
            design: self.design.clone(),
            offset,
            penalties: self.tensor_penalties.clone(),
            nullspace_dims,
            initial_log_lambdas: initial_log_lambdas.clone(),
            initial_beta: Some(self.initial_beta.clone()),
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        })
    }

    /// Total number of coefficients.
    pub fn p_total(&self) -> usize {
        self.p_resp() * self.p_cov()
    }

    /// Number of observations.
    pub fn n_obs(&self) -> usize {
        self.covariate_rows.nrows()
    }

    /// Number of response-direction basis columns `p_resp` (`[1, I_1, …, I_K]`).
    pub(crate) fn p_resp(&self) -> usize {
        self.basis.p_resp()
    }

    /// Number of covariate-side design columns `p_cov`.
    pub(crate) fn p_cov(&self) -> usize {
        self.covariate_rows.ncols()
    }

    /// Evaluate the response value / derivative bases `[1, I_k(y)]` and
    /// `[0, M_k(y)]` (both n × p_resp) at arbitrary response values using the
    /// *fitted* clamped knots and degree.
    ///
    /// This is the out-of-sample analogue of the in-sample [`ResponseBasis`], and it goes through the same
    /// [`ctn_response_bases_at`] the fit's own basis build uses, so the location
    /// column is prepended identically and `I_k(y)` on held-out rows is the same
    /// function `h` was assembled from during the fit (gam#2680). Knots are taken
    /// from the family, never re-derived from `response`.
    pub(crate) fn evaluate_response_bases(
        &self,
        response: ArrayView1<'_, f64>,
    ) -> Result<(Array2<f64>, Array2<f64>), String> {
        for (i, &v) in response.iter().enumerate() {
            if !v.is_finite() {
                return Err(TransformationNormalError::NonFinite {
                    reason: format!("evaluate_response_bases: response[{i}] is not finite: {v}"),
                }
                .into());
            }
        }
        let (value, derivative) = ctn_response_bases_at(
            response,
            self.basis.knots.view(),
            self.basis.degree,
            None,
        )?;
        let p_resp = self.p_resp();
        if value.ncols() != p_resp {
            return Err(TransformationNormalError::InvalidInput {
                reason: format!(
                    "evaluate_response_bases: rebuilt basis has {} columns but the fitted basis \
                     has {p_resp}",
                    value.ncols()
                ),
            }
            .into());
        }
        Ok((value, derivative))
    }

    /// `h`, `h'` and the log-likelihood at `beta`, refusing any β outside the
    /// likelihood's domain: `h` must be finite and within the standard-normal
    /// runaway bound, and `h'` must be positive at every row.
    pub(crate) fn row_quantities(&self, beta: &Array1<f64>) -> Result<RowQuantities, String> {
        {
            let cache = self
                .row_quantity_cache
                .lock()
                .expect("CTN row quantity cache mutex poisoned");
            if let Some(cached) = cache.as_ref().filter(|cached| cached.matches_beta(beta)) {
                return Ok(cached.clone());
            }
        }
        let fields = self.fields(&self.covariate_rows, beta)?;
        let n = self.n_obs();
        let h = Array1::from_shape_fn(n, |i| {
            ctn_chart_component(
                fields.row(i),
                self.basis.value.row(i),
                self.offset[i] + self.basis.floor_offset[i],
            )
        });
        let h_prime = Array1::from_shape_fn(n, |i| {
            ctn_chart_component(
                fields.row(i),
                self.basis.slope.row(i),
                TRANSFORMATION_MONOTONICITY_EPS,
            )
        });
        if let Some((i, value)) = h
            .iter()
            .chain(&h_prime)
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            let (name, row) = if i < n { ("h", i) } else { ("h'", i - n) };
            return Err(TransformationNormalError::NonFinite {
                reason: format!("CTN {name}[{row}] = {value} is not finite"),
            }
            .into());
        }
        if let Some((i, value)) = h
            .iter()
            .enumerate()
            .find(|(_, value)| value.abs() > TRANSFORMATION_NORMAL_H_ABS_MAX)
        {
            return Err(TransformationNormalError::InvalidInput {
                reason: format!(
                    "CTN h[{i}] = {value:.6e} exceeds the standard-normal domain bound \
                     ±{TRANSFORMATION_NORMAL_H_ABS_MAX}"
                ),
            }
            .into());
        }
        let min_h_prime = h_prime.iter().copied().fold(f64::INFINITY, f64::min);
        if min_h_prime <= 0.0 {
            return Err(TransformationNormalError::MonotonicityViolated {
                reason: format!("CTN h' has non-positive values (min = {min_h_prime:.6e})"),
            }
            .into());
        }
        let row = RowQuantities::new(beta, h, h_prime, &self.weights)?;
        *self
            .row_quantity_cache
            .lock()
            .expect("CTN row quantity cache mutex poisoned") = Some(row.clone());
        Ok(row)
    }
}

/// The rowwise tensor design `response_i ⊗ covariate_i` in factored form, with
/// coefficients ordered as `A[k, a] = β[k · p_cov + a]`.
pub(crate) fn tensor_design(
    response_rows: &Arc<Array2<f64>>,
    covariate_rows: &Arc<Array2<f64>>,
) -> Result<RowwiseKroneckerOperator, String> {
    RowwiseKroneckerOperator::new(
        DesignMatrix::Dense(DenseDesignMatrix::from(Arc::clone(response_rows))),
        Arc::clone(covariate_rows),
    )
}
