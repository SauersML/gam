use super::*;
use gam_problem::{LOG_STRENGTH_MAX, LOG_STRENGTH_MIN, checked_exp_log_strength};

/// The Gaussian prior `P(T) = ½ w Σ_n t_nᵀ Λ_n t_n − ½ · len · log w` on the rows of the
/// target, with one stated positive definite precision matrix per row.
///
/// The prior mean is zero. For a mean that auxiliary columns predict, use
/// [`IvaeRidgeMeanGauge`] or `LatentIdMode::AuxPrior`.
#[derive(Debug, Clone)]
pub struct RowPrecisionPriorPenalty {
    pub lambda_per_row: Array3<f64>,
    /// The strength, times `exp(rho[0])` when `learnable_weight` is set.
    pub weight: f64,
    pub n_eff: usize,
    pub learnable_weight: bool,
    pub target: PsiSlice,
}

impl RowPrecisionPriorPenalty {
    #[must_use = "build error must be handled"]
    pub fn new(
        target: PsiSlice,
        lambda_per_row: Array3<f64>,
        weight: f64,
        n_eff: usize,
        learnable_weight: bool,
    ) -> Result<Self, String> {
        let name = "RowPrecisionPriorPenalty";
        let axes = block_axes(name, &target, n_eff, weight)?;
        if lambda_per_row.dim() != (n_eff, axes, axes) {
            return Err(format!(
                "{name}: lambda_per_row must have shape ({n_eff}, {axes}, {axes}), got {:?}",
                lambda_per_row.dim()
            ));
        }
        // The energy ½ tᵀΛt and its derivatives read only (Λ + Λᵀ)/2. Storing that part keeps
        // the eigendecomposition, which reads one triangle, on the same matrix.
        let lambda_per_row = Array3::from_shape_fn(lambda_per_row.dim(), |(n, i, j)| {
            0.5 * (lambda_per_row[[n, i, j]] + lambda_per_row[[n, j, i]])
        });
        for (n, matrix) in lambda_per_row.outer_iter().enumerate() {
            if matrix.iter().any(|value| !value.is_finite()) {
                return Err(format!("{name}: lambda_per_row[{n}] must be finite"));
            }
            let (eigenvalues, _) = matrix
                .eigh(Side::Lower)
                .map_err(|err| format!("{name}: lambda_per_row[{n}]: {err}"))?;
            let least = eigenvalues.iter().fold(f64::INFINITY, |acc, &v| acc.min(v));
            if !(least > 0.0) {
                return Err(format!(
                    "{name}: lambda_per_row[{n}] must be positive definite; its smallest \
                     eigenvalue is {least:.3e}"
                ));
            }
        }
        Ok(Self {
            lambda_per_row,
            weight,
            n_eff,
            learnable_weight,
            target,
        })
    }

    /// `Λ_n x_n` for every row.
    fn times_precision(&self, x: ArrayView1<'_, f64>) -> Array1<f64> {
        let x = as_rows(x, self.n_eff);
        let mut out = Array2::<f64>::zeros(x.dim());
        for (n, lambda) in self.lambda_per_row.outer_iter().enumerate() {
            out.row_mut(n).assign(&lambda.dot(&x.row(n)));
        }
        flatten_matrix(&out)
    }
}

impl AnalyticPenalty for RowPrecisionPriorPenalty {
    fn value(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> f64 {
        let weight = strength(self.weight, self.learnable_weight, rho);
        0.5 * weight * target.dot(&self.times_precision(target))
            - 0.5 * target.len() as f64 * weight.ln()
    }

    fn grad_target(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        self.times_precision(target) * strength(self.weight, self.learnable_weight, rho)
    }

    fn hvp(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        assert_eq!(target.len(), v.len(), "hvp dimension mismatch");
        self.grad_target(v, rho)
    }

    fn grad_rho(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        if !self.learnable_weight {
            return Array1::zeros(0);
        }
        let energy = target.dot(&self.grad_target(target, rho));
        Array1::from_elem(1, 0.5 * (energy - target.len() as f64))
    }

    impl_one_learnable_weight!();

    fn name(&self) -> &str {
        "row_precision_prior"
    }
}

/// Favours axes that a ridge fit on the auxiliary columns `U` explains, which fixes the gauge
/// of an iVAE (Khemakhem et al. 2020): for every axis `t`
///
/// ```text
///   ½ w · tᵀ(I − P)t = ½ w · min_b (‖t − Ub‖² + ε‖b‖²),    P = U(UᵀU + εI)⁻¹Uᵀ
/// ```
///
/// This is not `½ w ‖t − Pt‖²`: `P` is not idempotent when `ε > 0`. As
/// `I − P = (I + UUᵀ/ε)⁻¹` has no zero eigenvalue, the penalty is the negative log density of
/// a proper Gaussian, whose normalizer `−½ · len · log w` it carries when `w` is learned.
#[derive(Debug, Clone)]
pub struct IvaeRidgeMeanGauge {
    pub aux: Array2<f64>,
    pub ridge_inv: Array2<f64>,
    pub ridge_eps: f64,
    /// The strength, times `exp(rho[0])` when `learnable_weight` is set.
    pub weight: f64,
    pub n_eff: usize,
    pub learnable_weight: bool,
    pub target: PsiSlice,
}

impl IvaeRidgeMeanGauge {
    #[must_use = "build error must be handled"]
    pub fn new(
        target: PsiSlice,
        aux: Array2<f64>,
        ridge_eps: f64,
        weight: f64,
        n_eff: usize,
        learnable_weight: bool,
    ) -> Result<Self, String> {
        let name = "IvaeRidgeMeanGauge";
        block_axes(name, &target, n_eff, weight)?;
        require_positive(name, "ridge_eps", ridge_eps)?;
        require_auxiliary(name, &aux, n_eff)?;
        let gram = aux.t().dot(&aux) + Array2::<f64>::eye(aux.ncols()) * ridge_eps;
        let (eigenvalues, vectors) = gram
            .eigh(Side::Lower)
            .map_err(|err| format!("{name}: ridge Gram: {err}"))?;
        if eigenvalues.iter().any(|&value| !(value.is_finite() && value > 0.0)) {
            return Err(format!(
                "{name}: ridge_eps = {ridge_eps} does not make the Gram matrix of aux positive \
                 definite"
            ));
        }
        let ridge_inv = (&vectors / &eigenvalues).dot(&vectors.t());
        Ok(Self {
            aux,
            ridge_inv,
            ridge_eps,
            weight,
            n_eff,
            learnable_weight,
            target,
        })
    }

    /// `(I − P)x` for every axis.
    fn residual(&self, x: ArrayView1<'_, f64>) -> Array1<f64> {
        let x = as_rows(x, self.n_eff);
        let coefficients = self.ridge_inv.dot(&self.aux.t().dot(&x));
        flatten_matrix(&(&x - &self.aux.dot(&coefficients)))
    }
}

/// Refuse auxiliary columns that are not `rows` rows of finite numbers.
fn require_auxiliary(penalty: &str, aux: &Array2<f64>, rows: usize) -> Result<(), String> {
    if aux.nrows() != rows || aux.ncols() == 0 {
        return Err(format!(
            "{penalty}: aux must have {rows} rows and at least one column, got {:?}",
            aux.dim()
        ));
    }
    if aux.iter().any(|value| !value.is_finite()) {
        return Err(format!("{penalty}: aux must be finite"));
    }
    Ok(())
}

impl AnalyticPenalty for IvaeRidgeMeanGauge {
    fn value(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> f64 {
        let weight = strength(self.weight, self.learnable_weight, rho);
        let energy = 0.5 * weight * target.dot(&self.residual(target));
        if self.learnable_weight {
            energy - 0.5 * target.len() as f64 * weight.ln()
        } else {
            energy
        }
    }

    fn grad_target(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        self.residual(target) * strength(self.weight, self.learnable_weight, rho)
    }

    fn hvp(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        assert_eq!(target.len(), v.len(), "hvp dimension mismatch");
        self.grad_target(v, rho)
    }

    fn grad_rho(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        if !self.learnable_weight {
            return Array1::zeros(0);
        }
        let energy = target.dot(&self.grad_target(target, rho));
        Array1::from_elem(1, 0.5 * (energy - target.len() as f64))
    }

    impl_one_learnable_weight!();

    fn name(&self) -> &str {
        "ivae_ridge_mean_gauge"
    }
}

/// A zero-mean Gaussian prior on the rows whose diagonal precision depends on the auxiliary
/// columns `u`: `λ_k(u_n) = exp(log_alpha_k) + softplus(raw_beta_k) · ‖u_n − μ_k‖²`.
///
/// `rho` holds offsets on `log_alpha`, `raw_beta` and `mu`, then the log strength when the
/// weight is learned.
#[derive(Debug, Clone)]
pub struct ParametricRowPrecisionPriorPenalty {
    pub aux: Array2<f64>,
    pub log_alpha: Array1<f64>,
    pub raw_beta: Array1<f64>,
    pub mu: Array2<f64>,
    /// The strength, times the exponential of the last coordinate when `learnable_weight` is
    /// set.
    pub weight: f64,
    pub n_eff: usize,
    pub learnable_weight: bool,
    pub target: PsiSlice,
}

impl ParametricRowPrecisionPriorPenalty {
    #[must_use = "build error must be handled"]
    pub fn new(
        target: PsiSlice,
        aux: Array2<f64>,
        log_alpha: Array1<f64>,
        raw_beta: Array1<f64>,
        mu: Array2<f64>,
        weight: f64,
        n_eff: usize,
        learnable_weight: bool,
    ) -> Result<Self, String> {
        let name = "ParametricRowPrecisionPriorPenalty";
        let axes = block_axes(name, &target, n_eff, weight)?;
        require_auxiliary(name, &aux, n_eff)?;
        if log_alpha.len() != axes || raw_beta.len() != axes || mu.dim() != (axes, aux.ncols()) {
            return Err(format!(
                "{name}: with {axes} latent axes and {} auxiliary columns, log_alpha and \
                 raw_beta need length {axes} and mu shape ({axes}, {}); got {}, {} and {:?}",
                aux.ncols(),
                aux.ncols(),
                log_alpha.len(),
                raw_beta.len(),
                mu.dim()
            ));
        }
        for &value in &log_alpha {
            checked_exp_log_strength(value).map_err(|error| format!("{name}: log_alpha: {error}"))?;
        }
        if raw_beta.iter().chain(&mu).any(|value| !value.is_finite()) {
            return Err(format!("{name}: raw_beta and mu must be finite"));
        }
        Ok(Self {
            aux,
            log_alpha,
            raw_beta,
            mu,
            weight,
            n_eff,
            learnable_weight,
            target,
        })
    }

    fn log_alpha_offset(&self) -> usize {
        0
    }

    fn raw_beta_offset(&self) -> usize {
        self.log_alpha.len()
    }

    fn mu_offset(&self) -> usize {
        self.log_alpha.len() + self.raw_beta.len()
    }

    fn weight_offset(&self) -> usize {
        self.mu_offset() + self.mu.len()
    }

    fn active_log_alpha(&self, k: usize, rho: ArrayView1<'_, f64>) -> f64 {
        self.log_alpha[k] + rho[self.log_alpha_offset() + k]
    }

    fn active_raw_beta(&self, k: usize, rho: ArrayView1<'_, f64>) -> f64 {
        self.raw_beta[k] + rho[self.raw_beta_offset() + k]
    }

    fn active_mu(&self, k: usize, a: usize, rho: ArrayView1<'_, f64>) -> f64 {
        self.mu[[k, a]] + rho[self.mu_offset() + k * self.aux.ncols() + a]
    }

    fn resolved_weight(&self, rho: ArrayView1<'_, f64>) -> f64 {
        if self.learnable_weight {
            validated_learnable_weight(self.weight, rho[self.weight_offset()])
        } else {
            self.weight
        }
    }

    fn lambda_at(&self, n: usize, k: usize, rho: ArrayView1<'_, f64>) -> f64 {
        // `α = exp(ρ)` on the log-strength domain is positive and `β·r² ≥ 0`, so
        // the conditional precision is positive with nothing added to it.
        let alpha = validated_exp_log_strength(self.active_log_alpha(k, rho));
        let beta = gam_math::special::softplus(self.active_raw_beta(k, rho));
        alpha + beta * self.dist2(n, k, rho)
    }

    /// `w · λ_k(u_n)` for every coordinate of the target.
    fn precisions(&self, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        let weight = self.resolved_weight(rho);
        let axes = self.log_alpha.len();
        Array1::from_shape_fn(self.n_eff * axes, |i| {
            weight * self.lambda_at(i / axes, i % axes, rho)
        })
    }

    /// The largest `d²(n, k)` the DECLARED map forms, i.e. at ρ = 0. It is the
    /// factor the slope `softplus(b_k)` is multiplied by inside λ, so it is
    /// what carries λ's strength face back onto the slope coordinate (#4266).
    fn max_declared_dist2(&self) -> f64 {
        let mut worst = 0.0_f64;
        for n in 0..self.aux.nrows() {
            for k in 0..self.mu.nrows() {
                let mut r2 = 0.0;
                for a in 0..self.aux.ncols() {
                    let delta = self.aux[[n, a]] - self.mu[[k, a]];
                    r2 += delta * delta;
                }
                worst = worst.max(r2);
            }
        }
        worst
    }

    fn dist2(&self, n: usize, k: usize, rho: ArrayView1<'_, f64>) -> f64 {
        let mut r2 = 0.0;
        for a in 0..self.aux.ncols() {
            let delta = self.aux[[n, a]] - self.active_mu(k, a, rho);
            r2 += delta * delta;
        }
        r2
    }
}

impl AnalyticPenalty for ParametricRowPrecisionPriorPenalty {
    fn validate_rho(&self, rho: ArrayView1<'_, f64>) -> Result<(), String> {
        if rho.len() != self.rho_count() {
            return Err(format!(
                "parametric row-precision rho length {} != declared {}",
                rho.len(),
                self.rho_count()
            ));
        }
        for k in 0..self.log_alpha.len() {
            checked_exp_log_strength(self.active_log_alpha(k, rho))
                .map_err(|error| error.to_string())?;
            if !self.active_raw_beta(k, rho).is_finite() {
                return Err(format!(
                    "parametric row-precision raw-beta coordinate {k} is non-finite"
                ));
            }
            for axis in 0..self.aux.ncols() {
                if !self.active_mu(k, axis, rho).is_finite() {
                    return Err(format!(
                        "parametric row-precision mean coordinate ({k}, {axis}) is non-finite"
                    ));
                }
            }
        }
        if self.learnable_weight {
            resolve_learnable_weight(self.weight, rho[self.weight_offset()])?;
        }
        Ok(())
    }

    /// Every coordinate's face, derived from the one quantity all four of them
    /// feed: `λ(n, k) = α_k + softplus(b_k)·d²(n, k)` is a precision, so it is a
    /// strength and must stay inside `[exp(LOG_STRENGTH_MIN),
    /// exp(LOG_STRENGTH_MAX)]`. Each coordinate's face is that requirement
    /// carried back through the map it enters by (#4266). raw_beta and mu are
    /// not logarithms, so their faces are wide — that is the honest statement
    /// that nothing but representability bounds them, and it is the statement
    /// a caller needs instead of a box of its own.
    fn rho_coordinate_domains(&self) -> Result<Vec<(f64, f64)>, String> {
        let strength_ceiling =
            checked_exp_log_strength(LOG_STRENGTH_MAX).map_err(|error| error.to_string())?;
        let mut domains = vec![(LOG_STRENGTH_MIN, LOG_STRENGTH_MAX); self.rho_count()];

        // α_k = exp(log_alpha_k + ρ): an e-fold offset on a strength.
        for (k, &base_log_alpha) in self.log_alpha.iter().enumerate() {
            domains[self.log_alpha_offset() + k] = (
                LOG_STRENGTH_MIN - base_log_alpha,
                LOG_STRENGTH_MAX - base_log_alpha,
            );
        }

        // The slope softplus(b_k) reaches λ multiplied by d², so its own face
        // is λ's face divided by the largest d² the declared map forms, then
        // intersected with the strength face it must satisfy on its own. Both
        // ends are taken in log space so neither quotient overflows. softplus
        // is strictly increasing, so its inverse carries the face to b_k
        // exactly; a d² so large that the two ends meet leaves the slope no
        // interval at all and is refused rather than saturated.
        let log_dist2 = {
            let max_dist2 = self.max_declared_dist2();
            if max_dist2 > 0.0 { max_dist2.ln() } else { 0.0 }
        };
        let log_slope_lower = (LOG_STRENGTH_MIN - log_dist2).max(LOG_STRENGTH_MIN);
        let log_slope_upper = (LOG_STRENGTH_MAX - log_dist2).min(LOG_STRENGTH_MAX);
        if !(log_slope_lower < log_slope_upper) {
            return Err(format!(
                "parametric row-precision auxiliary rows reach a squared distance of exp({log_dist2}), which leaves its slope coordinate no strength interval"
            ));
        }
        let slope_lower = gam_math::special::softplus_inverse(
            checked_exp_log_strength(log_slope_lower).map_err(|error| error.to_string())?,
        );
        let slope_upper = gam_math::special::softplus_inverse(
            checked_exp_log_strength(log_slope_upper).map_err(|error| error.to_string())?,
        );
        for (k, &base_raw_beta) in self.raw_beta.iter().enumerate() {
            if !base_raw_beta.is_finite() {
                return Err(format!(
                    "parametric row-precision raw-beta base {k} must be finite, got {base_raw_beta}"
                ));
            }
            domains[self.raw_beta_offset() + k] =
                (slope_lower - base_raw_beta, slope_upper - base_raw_beta);
        }

        // μ_k is a location in the auxiliary rows' own units. Every squared
        // deviation is a term of d², so each one is bounded by λ's ceiling:
        // |aux[n, a] − μ| ≤ √(exp(LOG_STRENGTH_MAX)) for every row n, which is the
        // interval [max_n aux − reach, min_n aux + reach].
        let reach = strength_ceiling.sqrt();
        for a in 0..self.aux.ncols() {
            let mut column_min = f64::INFINITY;
            let mut column_max = f64::NEG_INFINITY;
            for n in 0..self.aux.nrows() {
                let value = self.aux[[n, a]];
                if !value.is_finite() {
                    return Err(format!(
                        "parametric row-precision auxiliary row {n} axis {a} must be finite, got {value}"
                    ));
                }
                column_min = column_min.min(value);
                column_max = column_max.max(value);
            }
            if column_min > column_max {
                // No auxiliary rows: d² is empty and μ never reaches λ.
                column_min = 0.0;
                column_max = 0.0;
            }
            let (mu_lower, mu_upper) = (column_max - reach, column_min + reach);
            if !(mu_lower < mu_upper) {
                return Err(format!(
                    "parametric row-precision auxiliary axis {a} spans more than the representable squared distance, leaving its mean coordinate no interval"
                ));
            }
            for k in 0..self.mu.nrows() {
                let base_mu = self.mu[[k, a]];
                if !base_mu.is_finite() {
                    return Err(format!(
                        "parametric row-precision mean base ({k}, {a}) must be finite, got {base_mu}"
                    ));
                }
                domains[self.mu_offset() + k * self.aux.ncols() + a] =
                    (mu_lower - base_mu, mu_upper - base_mu);
            }
        }

        if self.learnable_weight {
            domains[self.weight_offset()] = learnable_weight_coordinate_domain(self.weight)?
                .ok_or_else(|| {
                    "parametric row-precision cannot learn a zero base weight".to_string()
                })?;
        }
        Ok(domains)
    }

    /// `α` and the base weight are e-fold offsets on strengths; the slope's
    /// coordinate is a softplus argument and `μ` is a location in the auxiliary
    /// rows' units, so neither is a logarithm and a log-space face says nothing
    /// about them (#4266).
    fn rho_coordinate_kinds(&self) -> Vec<RhoCoordinateKind> {
        let mut kinds = vec![RhoCoordinateKind::Location; self.rho_count()];
        for k in 0..self.log_alpha.len() {
            kinds[self.log_alpha_offset() + k] = RhoCoordinateKind::LogStrength;
        }
        if self.learnable_weight {
            kinds[self.weight_offset()] = RhoCoordinateKind::LogStrength;
        }
        kinds
    }

    fn value(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> f64 {
        let precisions = self.precisions(rho);
        0.5 * ((&precisions * &target * target).sum() - precisions.mapv(f64::ln).sum())
    }

    fn grad_target(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        self.precisions(rho) * target
    }

    fn hvp(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        assert_eq!(target.len(), v.len(), "hvp dimension mismatch");
        self.precisions(rho) * v
    }

    fn grad_rho(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        let t = as_rows(target, self.n_eff);
        let weight = self.resolved_weight(rho);
        let mut out = Array1::<f64>::zeros(self.rho_count());
        let d = t.ncols();
        let du = self.aux.ncols();
        let mut grad_weight_direct = 0.0;
        for k in 0..d {
            let log_alpha = self.active_log_alpha(k, rho);
            let alpha = validated_exp_log_strength(log_alpha);
            let raw_beta = self.active_raw_beta(k, rho);
            let beta = gam_math::special::softplus(raw_beta);
            let beta_jac = gam_math::special::logistic(raw_beta);
            let mut grad_alpha_direct = 0.0;
            let mut grad_beta_direct = 0.0;
            let mut grad_mu_direct = vec![0.0_f64; du];
            for n in 0..t.nrows() {
                let tk = t[[n, k]];
                let sq = tk * tk;
                let r2 = self.dist2(n, k, rho);
                // Same λ as `lambda_at`/`value`, so this gradient is the exact
                // derivative of the evaluated energy (no value↔grad drift).
                let lambda = alpha + beta * r2;
                let precision_score = 0.5 * weight * sq - 0.5 / lambda;
                grad_weight_direct += 0.5 * weight * lambda * sq;
                grad_alpha_direct += precision_score;
                grad_beta_direct += precision_score * r2;
                for a in 0..du {
                    let delta = self.aux[[n, a]] - self.active_mu(k, a, rho);
                    grad_mu_direct[a] += -2.0 * precision_score * beta * delta;
                }
            }
            out[self.log_alpha_offset() + k] = grad_alpha_direct * alpha;
            out[self.raw_beta_offset() + k] = grad_beta_direct * beta_jac;
            for a in 0..du {
                out[self.mu_offset() + k * du + a] = grad_mu_direct[a];
            }
        }
        if self.learnable_weight {
            out[self.weight_offset()] = grad_weight_direct - 0.5 * target.len() as f64;
        }
        out
    }

    fn rho_count(&self) -> usize {
        self.log_alpha.len()
            + self.raw_beta.len()
            + self.mu.len()
            + usize::from(self.learnable_weight)
    }

    fn name(&self) -> &str {
        "parametric_row_precision_prior"
    }
}
