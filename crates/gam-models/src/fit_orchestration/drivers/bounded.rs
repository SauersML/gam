// Coefficients held between two bounds.
//
// `bounded(x, min, max)` is fitted as `β = min + (max − min)·σ(θ)`, with a free logit `θ`. The
// posterior is close to normal in `θ` and not in `β`, so the fit, its curvature and the draws from
// it live in `θ`, and only what is reported goes to `β`.

/// A bounded coefficient: its column in the conditioned design and its bounds on that scale.
#[derive(Clone)]
struct BoundedLinearTermMeta {
    col_idx: usize,
    min: f64,
    max: f64,
    prior: BoundedCoefficientPriorSpec,
    /// The logit is `θ = t + latent_center` for the fitted coordinate `t`. The ridge `λt²` of a
    /// shrinkage prior pulls to `t = 0`. That has to be `β = 0` if zero lies between the bounds,
    /// and it is their middle otherwise.
    latent_center: f64,
}

impl BoundedLinearTermMeta {
    fn new(col_idx: usize, min: f64, max: f64, prior: BoundedCoefficientPriorSpec) -> Self {
        let latent_center = match prior {
            BoundedCoefficientPriorSpec::Shrinkage if min < 0.0 && max > 0.0 => {
                (-min).ln() - max.ln()
            }
            _ => 0.0,
        };
        Self { col_idx, min, max, prior, latent_center }
    }

    /// The logit at the fitted coordinate `latent`.
    fn logit(&self, latent: f64) -> f64 {
        latent + self.latent_center
    }
}

#[derive(Clone)]
struct BoundedLinearFamily {
    likelihood: gam_problem::GlmLikelihoodSpec,
    y: Array1<f64>,
    weights: Array1<f64>,
    design: Arc<Array2<f64>>,
    /// The design with zeros in the bounded columns. The solver takes it for the linear part, and
    /// the bounded coefficients reach the predictor through the offset of the block.
    free_design: DesignMatrix,
    offset: Array1<f64>,
    bounded_terms: Vec<BoundedLinearTermMeta>,
    /// Whether this member's Jeffreys/Firth prior is armed. A fit arms it only
    /// on the unarmed fit's own evidence, through
    /// `fit_custom_family_arming_on_evidence` (#979).
    jeffreys_armed: bool,
    /// Where `ln φ` is searched, for a Gaussian whose dispersion is not given.
    log_dispersion: Option<gam_problem::custom_family::OuterParameterDomain>,
}

impl BoundedLinearFamily {
    fn new(
        likelihood: gam_problem::GlmLikelihoodSpec,
        y: Array1<f64>,
        weights: Array1<f64>,
        design: Array2<f64>,
        offset: Array1<f64>,
        bounded_terms: Vec<BoundedLinearTermMeta>,
        log_dispersion: Option<gam_problem::custom_family::OuterParameterDomain>,
    ) -> Self {
        let mut free_design = design.clone();
        for term in &bounded_terms {
            free_design.column_mut(term.col_idx).fill(0.0);
        }
        Self {
            likelihood,
            y,
            weights,
            design: Arc::new(design),
            free_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                free_design,
            )),
            offset,
            bounded_terms,
            jeffreys_armed: true,
            log_dispersion,
        }
    }
}

/// The block has zeros in the place of its bounded columns. The identifiability audit would take
/// them for a missing rank and refuse every bounded model, so it gets the true `∂η/∂θ`: a bounded
/// column times `dβ/dθ > 0`, which has full rank wherever the column itself has.
impl BlockEffectiveJacobian for BoundedLinearFamily {
    fn effective_jacobian_rows(
        &self,
        state: &FamilyLinearizationState<'_>,
        rows: std::ops::Range<usize>,
    ) -> Result<Array2<f64>, String> {
        let (n, p) = self.design.dim();
        let latent = match state.beta {
            [] => Array1::zeros(p),
            beta => Array1::from(beta.to_vec()),
        };
        let maps = self.maps(&latent)?;
        let rows = rows.start.min(n)..rows.end.min(n);
        let mut jacobian = self.design.slice(s![rows, ..]).to_owned();
        for term in &self.bounded_terms {
            let slope = maps[term.col_idx][1];
            if slope <= 0.0 {
                return Err(format!(
                    "the slope of bounded column {} is not representable at theta={}",
                    term.col_idx, latent[term.col_idx]
                ));
            }
            jacobian.column_mut(term.col_idx).mapv_inplace(|value| value * slope);
        }
        Ok(jacobian)
    }
}

/// `[b, b′, …, b⁽⁵⁾]` at `theta` of the interval map `b = min + (max − min)·σ`.
fn bounded_map(theta: f64, min: f64, max: f64) -> [f64; 6] {
    let jet = logit_inverse_link_jet5(theta);
    let width = max - min;
    let [mean, slopes @ ..] = [jet.mu, jet.d1, jet.d2, jet.d3, jet.d4, jet.d5].map(|d| width * d);
    let [d1, d2, d3, d4, d5] = slopes;
    [min + mean, d1, d2, d3, d4, d5]
}

/// The logit at which the interval map gives `beta`, for `beta` between the bounds. The difference
/// of two logarithms avoids a position in the interval that underflows or rounds to one.
fn bounded_user_to_latent(beta: f64, min: f64, max: f64) -> f64 {
    (beta - min).ln() - (max - beta).ln()
}

/// `matrix` with row and column `i` both combined with `diagonal[i]` by `apply`. The two triangles
/// round in the same order, so a symmetric matrix stays symmetric to the last digit.
fn on_both_sides(
    matrix: &Array2<f64>,
    diagonal: &Array1<f64>,
    apply: fn(f64, f64) -> f64,
) -> Array2<f64> {
    let mut out = matrix.clone();
    for ((i, j), value) in out.indexed_iter_mut() {
        *value = apply(apply(*value, diagonal[i.min(j)]), diagonal[i.max(j)]);
    }
    out
}

/// One bounded coefficient for posterior sampling: its place among the coefficients and its bounds
/// on their scale.
#[derive(Debug, Clone, Copy)]
pub struct BoundedSampleColumn {
    pub col_idx: usize,
    pub min: f64,
    pub max: f64,
}

impl BoundedSampleColumn {
    /// The map from the tangent of the interval at the posterior `mode` to the interval. The
    /// tangent has the coefficient's unit and touches the interval at the reported `mean`. There
    /// the posterior is normal, or a normal cut off at constraints of other coefficients.
    pub fn interval_map(
        &self,
        mode: &Array1<f64>,
        mean: &Array1<f64>,
    ) -> Result<impl Fn(f64) -> f64 + use<>, EstimationError> {
        let &Self { col_idx, min, max } = self;
        let (Some(&mode), Some(&mean)) = (mode.get(col_idx), mean.get(col_idx)) else {
            crate::bail_invalid_estim!("the fit has no coefficient for bounded column {col_idx}");
        };
        let centre = bounded_user_to_latent(mean, min, max);
        let [_, slope, ..] = bounded_map(bounded_user_to_latent(mode, min, max), min, max);
        if !(centre.is_finite() && slope.is_finite() && slope > 0.0) {
            crate::bail_invalid_estim!(
                "the coefficient {mean} of column {col_idx} has no logit between the bounds \
                 ({min}, {max})"
            );
        }
        Ok(move |at: f64| bounded_map(centre + (at - mean) / slope, min, max)[0])
    }
}

/// Posterior draws for a model with `bounded()` coefficients, one row per draw.
///
/// The approximation is normal in the logits `θ`, as in the fit. A normal draw of `β` itself could
/// leave the bounds, and would lose the skew they cause. So this draws
/// `θ ~ N(θ̂, sqrt_cov_scale²·H_θ⁻¹)` and maps every draw to `β`. The caller has the mode and the
/// penalized Hessian in `β`, and with `J = diag(dβ/dθ)` that is `H_θ = J·H_β·J`. Coefficients
/// without bounds have `J = 1` and are drawn along, with their correlations.
///
/// `user_hessian` has unit dispersion. `sqrt_cov_scale²` is the scale of the reported covariance:
/// `σ̂²` for a profiled Gaussian, 1 where the working weights already hold the dispersion (#1514).
pub fn sample_bounded_latent_posterior_internal(
    beta_user: &Array1<f64>,
    user_hessian: &Array2<f64>,
    bounded_columns: &[BoundedSampleColumn],
    n_draws: usize,
    sqrt_cov_scale: f64,
    base_seed: u64,
) -> Result<Array2<f64>, EstimationError> {
    use gam_linalg::faer_ndarray::FaerCholesky as _;
    use rand::SeedableRng as _;
    let p = beta_user.len();
    if user_hessian.dim() != (p, p) {
        crate::bail_invalid_estim!(
            "bounded posterior sampling: {p} coefficients with a Hessian of {}x{}",
            user_hessian.nrows(),
            user_hessian.ncols()
        );
    }
    if beta_user.iter().chain(user_hessian).any(|value| !value.is_finite()) {
        crate::bail_invalid_estim!("bounded posterior sampling requires a finite mode and Hessian");
    }
    if !(sqrt_cov_scale.is_finite() && sqrt_cov_scale >= 0.0) {
        crate::bail_invalid_estim!(
            "bounded posterior sampling covariance scale must be finite and non-negative, got {sqrt_cov_scale}"
        );
    }

    let mut theta_mode = beta_user.clone();
    let mut slopes = Array1::<f64>::ones(p);
    for &BoundedSampleColumn { col_idx, min, max } in bounded_columns {
        let Some(&beta) = beta_user.get(col_idx) else {
            crate::bail_invalid_estim!(
                "bounded posterior sampling: bounded column {col_idx} of {p} coefficients"
            );
        };
        let theta = bounded_user_to_latent(beta, min, max);
        let [_, slope, ..] = bounded_map(theta, min, max);
        if !((max - min).is_finite() && min < beta && beta < max && theta.is_finite() && slope > 0.0) {
            crate::bail_invalid_estim!(
                "bounded posterior sampling: the coefficient {beta} of column {col_idx} has no \
                 logit between the bounds ({min}, {max})"
            );
        }
        theta_mode[col_idx] = theta;
        slopes[col_idx] = slope;
    }
    let h_latent = on_both_sides(user_hessian, &slopes, |value, slope| value * slope);
    let lower = h_latent
        .cholesky(faer::Side::Lower)
        .map_err(|error| {
            EstimationError::InvalidInput(format!(
                "bounded posterior sampling: Cholesky of the latent penalized Hessian failed: {error:?}"
            ))
        })?
        .lower_triangular();

    let mut draws = Array2::<f64>::zeros((n_draws, p));
    let mut rng = rand::rngs::StdRng::seed_from_u64(base_seed);
    for mut draw in draws.rows_mut() {
        for value in draw.iter_mut() {
            *value = standard_normal_draw(&mut rng);
        }
        // `Lᵀδ = ε`, from the last row up. The covariance of `δ` is `(LLᵀ)⁻¹ = H_θ⁻¹`.
        for i in (0..p).rev() {
            let mut rest = draw[i];
            for j in (i + 1)..p {
                rest -= lower[[j, i]] * draw[j];
            }
            draw[i] = rest / lower[[i, i]];
        }
        if draw.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_estim!("bounded posterior sampling: a draw is not representable");
        }
        for (value, mode) in draw.iter_mut().zip(&theta_mode) {
            *value = mode + sqrt_cov_scale * *value;
        }
        for column in bounded_columns {
            draw[column.col_idx] = bounded_map(draw[column.col_idx], column.min, column.max)[0];
        }
    }
    Ok(draws)
}

/// A standard normal number, by Box and Muller.
#[inline]
fn standard_normal_draw<R: rand::Rng + ?Sized>(rng: &mut R) -> f64 {
    use rand::RngExt as _;
    let u1 = loop {
        let candidate = rng.random::<f64>();
        if candidate > 0.0 {
            break candidate;
        }
    };
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// `logit` where the interval map is injective in binary64, and the end of that range beyond it.
///
/// `σ(θ)` rounds to 1 for `θ > ln(2/ε)`, and to 0 on the other side. There `β`, the predictor and
/// the likelihood stand still, while `dβ/dθ` stays positive up to `|θ| ≈ 745`: the solver reads
/// slopes along a direction that does not move the model. So this chooses among logits that the
/// model cannot tell apart, and bounds nothing.
fn bounded_latent_representative(logit: f64) -> f64 {
    let limit = (2.0 / f64::EPSILON).ln();
    logit.clamp(-limit, limit)
}

/// The Beta shapes `(a, b)` of a bounded coefficient's prior on the normalized
/// user-scale coefficient, or `None` when the coefficient carries no prior term.
fn bounded_prior_shapes(prior: &BoundedCoefficientPriorSpec) -> Result<Option<(f64, f64)>, String> {
    let (a, b) = match prior {
        // The shrinkage prior is Gaussian on the latent coordinate; the fit
        // carries it as a REML-weighted penalty block, not as a prior term.
        BoundedCoefficientPriorSpec::Shrinkage => return Ok(None),
        BoundedCoefficientPriorSpec::Beta { a, b } => (*a, *b),
    };
    if !(a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0) {
        return Err(format!(
            "bounded coefficient Beta prior requires finite positive shapes, got ({a}, {b})"
        ));
    }
    Ok(Some((a, b)))
}

/// `[log p, …, (log p)⁽⁵⁾]` at the logit coordinate `theta` of a bounded coefficient's prior.
fn bounded_log_prior(theta: f64, prior: &BoundedCoefficientPriorSpec) -> Result<[f64; 6], String> {
    let Some((a, b)) = bounded_prior_shapes(prior)? else {
        return Ok([0.0; 6]);
    };
    let jet = logit_inverse_link_jet5(theta);
    // log σ(θ) = −softplus(−θ) and log(1 − σ(θ)) = −softplus(θ) keep the value and its
    // derivatives on one surface after `σ` itself rounds to an endpoint.
    let value = -a * gam_math::special::softplus(-theta) - b * gam_math::special::softplus(theta);
    let [d1, d2, d3, d4] = [jet.d1, jet.d2, jet.d3, jet.d4].map(|slope| -(a + b) * slope);
    let terms = [value, a - (a + b) * jet.mu, d1, d2, d3, d4];
    if terms.iter().any(|term| !term.is_finite()) {
        return Err(format!(
            "bounded coefficient prior geometry is not representable at theta={theta}: {terms:?}"
        ));
    }
    Ok(terms)
}

/// The sets of directions inside `set`. A set is a bit mask.
fn subsets(set: usize) -> impl Iterator<Item = usize> {
    (0..=set).filter(move |part| part & !set == 0)
}

/// A bounded fit at one point `θ` of its latent coefficients.
///
/// Its log-likelihood and prior are `Σ_i ℓ_i(η_i) + Σ_j log p_j(θ_j)` with
/// `η = offset + Σ_j x_j b_j(θ_j)`: `b_j` is the interval map of a bounded coefficient and the
/// identity of a free one.
struct BoundedPoint<'a> {
    design: &'a Array2<f64>,
    eta: Array1<f64>,
    rows: gam_solve::pirls::LikelihoodRows,
    /// `[b_j, …, b_j⁽⁵⁾]` of every coefficient.
    maps: Vec<[f64; 6]>,
    /// `[log p_j, …, (log p_j)⁽⁵⁾]` of every coefficient.
    priors: Vec<[f64; 6]>,
}

impl BoundedPoint<'_> {
    fn log_prior(&self) -> f64 {
        self.priors.iter().map(|prior| prior[0]).sum()
    }

    fn gradient(&self) -> Array1<f64> {
        let mut gradient = fast_atv(self.design, &self.rows.score);
        for ((slope, map), prior) in gradient.iter_mut().zip(&self.maps).zip(&self.priors) {
            *slope = *slope * map[1] + prior[1];
        }
        gradient
    }

    /// The rows' score, differentiated `order` times in `η` and then along the directions of `set`:
    /// the chain rule, summed over the partitions of the set. `eta` holds the derivative of `η`
    /// along every set.
    fn score_along(&self, eta: &[Array1<f64>], order: usize, set: usize) -> Array1<f64> {
        if set == 0 {
            return match order {
                0 => self.rows.score.clone(),
                _ => -&self.rows.observed[order - 1],
            };
        }
        let first = set & set.wrapping_neg();
        let rest = set ^ first;
        let mut sum = Array1::zeros(self.eta.len());
        for part in subsets(rest) {
            sum += &(&eta[first | part] * &self.score_along(eta, order + 1, rest ^ part));
        }
        sum
    }

    /// The derivative of the negative Hessian `H` along up to three directions `d_t` at once
    /// (#2903), and `H` itself without any.
    ///
    /// It is the coefficient of `ε_1 ε_2 ⋯` in `H(θ + Σ_t ε_t d_t)` when every `ε_t² = 0`. With
    /// `B = diag(b′)`, the score `s` and its curvature `W`,
    ///
    /// ```text
    /// H = B Xᵀdiag(W)X B − diag(Xᵀs · b″) − diag((log p)″).
    /// ```
    ///
    /// Each factor has one coefficient for every set of directions, and a product of factors sums
    /// over the ways to share a set out among them. So only `Xᵀdiag(W_S)X` for every set `S` goes
    /// over the rows. `products` keeps them: those without the last direction come first, and a
    /// caller that changes only this one computes them once.
    fn hessian_along(
        &self,
        directions: &[&Array1<f64>],
        products: &mut Vec<Array2<f64>>,
    ) -> Array2<f64> {
        let sets = 1_usize << directions.len();
        let all = sets - 1;
        // A function of the own coefficient of every column, differentiated `order` times and then
        // along the directions of `set`.
        let along = |derivatives: &[[f64; 6]], order: usize, set: usize| {
            let order = order + set.count_ones() as usize;
            let mut values: Array1<f64> = derivatives.iter().map(|column| column[order]).collect();
            for (t, direction) in directions.iter().enumerate() {
                if set >> t & 1 == 1 {
                    values *= *direction;
                }
            }
            values
        };
        let eta: Vec<Array1<f64>> =
            (0..sets).map(|set| self.design.dot(&along(&self.maps, 0, set))).collect();
        for set in products.len()..sets {
            let curvature = -self.score_along(&eta, 1, set);
            products.push(gam_linalg::faer_ndarray::fast_xt_diag_x(self.design, &curvature));
        }

        let slopes: Vec<Array1<f64>> = (0..sets).map(|set| along(&self.maps, 1, set)).collect();
        let mut hessian = Array2::<f64>::zeros(products[0].raw_dim());
        for left in 0..sets {
            for right in subsets(all ^ left) {
                let product = &products[all ^ left ^ right];
                for (a, slope) in slopes[left].iter().enumerate().filter(|(_, slope)| **slope != 0.0) {
                    for b in 0..=a {
                        hessian[[a, b]] += slope * slopes[right][b] * product[[a, b]];
                    }
                }
            }
        }
        let mut diagonal = -along(&self.priors, 2, all);
        for set in 0..sets {
            let score = fast_atv(self.design, &self.score_along(&eta, 0, set));
            diagonal -= &(score * along(&self.maps, 2, all ^ set));
        }
        for a in 0..diagonal.len() {
            hessian[[a, a]] += diagonal[a];
            for b in 0..a {
                hessian[[b, a]] = hessian[[a, b]];
            }
        }
        hessian
    }

    /// The derivative of the negative Hessian along `u`, `v` and every coefficient axis.
    fn hessian_along_axes(&self, u: &Array1<f64>, v: &Array1<f64>) -> Vec<Array2<f64>> {
        let mut products = Vec::new();
        let axes = (0..u.len()).map(|axis| {
            let mut direction = Array1::<f64>::zeros(u.len());
            direction[axis] = 1.0;
            // The first four products are those of `u` and `v` alone.
            products.truncate(4);
            self.hessian_along(&[u, v, &direction], &mut products)
        });
        axes.collect()
    }
}

/// The latent coefficients: the family has one block.
fn bounded_latent(block_states: &[ParameterBlockState]) -> Result<&Array1<f64>, String> {
    crate::block_layout::block_count::validate_block_count::<SmoothError>(
        "bounded linear family",
        1,
        block_states.len(),
    )?;
    Ok(&block_states[0].beta)
}

impl BoundedLinearFamily {
    /// `[b_j, …, b_j⁽⁵⁾]` of every coefficient at the latent coefficients.
    fn maps(&self, latent: &Array1<f64>) -> Result<Vec<[f64; 6]>, String> {
        let p = self.design.ncols();
        if latent.len() != p || latent.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "bounded coefficient geometry requires {p} finite latent coefficients, got {}",
                latent.len()
            ));
        }
        let mut maps: Vec<_> = latent.iter().map(|&free| [free, 1.0, 0.0, 0.0, 0.0, 0.0]).collect();
        for term in &self.bounded_terms {
            let (column, min, max) = (term.col_idx, term.min, term.max);
            if column >= p || !(min.is_finite() && max.is_finite() && min < max) {
                return Err(format!(
                    "bounded coefficient geometry has invalid column/bounds: col={column}, p={p}, bounds=({min}, {max})"
                ));
            }
            maps[column] = bounded_map(term.logit(latent[column]), min, max);
            if maps[column].iter().any(|value| !value.is_finite()) {
                return Err(format!(
                    "bounded coefficient transform is not representable at column {column} and theta={}",
                    latent[column]
                ));
            }
        }
        Ok(maps)
    }

    fn point(&self, latent: &Array1<f64>) -> Result<BoundedPoint<'_>, String> {
        let maps = self.maps(latent)?;
        let mut priors = vec![[0.0; 6]; maps.len()];
        for term in &self.bounded_terms {
            priors[term.col_idx] = bounded_log_prior(term.logit(latent[term.col_idx]), &term.prior)?;
        }
        let beta: Array1<f64> = maps.iter().map(|map| map[0]).collect();
        let eta = self.design.dot(&beta) + &self.offset;
        let (y, weights) = (self.y.view(), self.weights.view());
        let rows = gam_solve::pirls::likelihood_rows(y, &eta, weights, &self.likelihood)
            .map_err(|error| error.to_string())?;
        Ok(BoundedPoint { design: &self.design, eta, rows, maps, priors })
    }

    /// The point at the coefficients of `block_states`, if `directions` have their length.
    fn point_with(
        &self,
        block_states: &[ParameterBlockState],
        directions: &[&Array1<f64>],
    ) -> Result<BoundedPoint<'_>, String> {
        let latent = bounded_latent(block_states)?;
        if let Some(direction) = directions.iter().find(|along| along.len() != latent.len()) {
            return Err(SmoothError::dimension_mismatch(format!(
                "a direction of {} entries does not fit the {} coefficients of the bounded linear family",
                direction.len(),
                latent.len()
            ))
            .into());
        }
        self.point(latent)
    }

    fn joint_hessian_along(
        &self,
        block_states: &[ParameterBlockState],
        directions: &[&Array1<f64>],
    ) -> Result<Array2<f64>, String> {
        let point = self.point_with(block_states, directions)?;
        Ok(point.hessian_along(directions, &mut Vec::new()))
    }
}

impl crate::custom_family::JeffreysThirdInformationDerivative for BoundedLinearFamily {
    fn third_directional_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        expect_single_spec(specs)?;
        let point = self.point_with(block_states, &[d_beta_u_flat, d_beta_v_flat])?;
        Ok(Some(point.hessian_along_axes(d_beta_u_flat, d_beta_v_flat)))
    }
}

impl JeffreysArming for BoundedLinearFamily {
    fn with_jeffreys_armed(
        &self,
        evidence: Option<&gam_problem::jeffreys_arming::JeffreysArmingEvidence>,
    ) -> Self {
        Self {
            jeffreys_armed: evidence.is_some(),
            ..self.clone()
        }
    }
}

fn expect_single_spec(specs: &[ParameterBlockSpec]) -> Result<(), String> {
    match specs {
        [_] => Ok(()),
        _ => Err(format!("the bounded linear family has one block, not {}", specs.len())),
    }
}

/// The dispersion `φ` of a Gaussian bounded fit, searched as `ln φ`.
impl gam_problem::custom_family::OuterParameters<BoundedLinearFamily> for BoundedLinearFamily {
    fn domain(&self) -> gam_problem::custom_family::OuterParameterDomain {
        self.log_dispersion.clone().expect("only a family that searches its dispersion is asked")
    }

    fn at(&self, values: ArrayView1<'_, f64>) -> Result<Self, String> {
        let likelihood = gam_problem::GlmLikelihoodSpec::try_new(
            self.likelihood.spec.clone(),
            gam_problem::LikelihoodScaleMetadata::FixedDispersion { phi: values[0].exp() },
        )
        .map_err(|error| error.to_string())?;
        Ok(Self { likelihood, ..self.clone() })
    }
}

impl BoundedLinearFamily {
    /// This family without the prior of its bounded coefficients.
    fn without_prior(&self) -> Self {
        let mut rows = self.clone();
        for term in &mut rows.bounded_terms {
            term.prior = BoundedCoefficientPriorSpec::Shrinkage;
        }
        rows
    }

    /// `f` along every latent coefficient axis.
    fn along_latent_axes(
        latent: &Array1<f64>,
        f: impl Fn(&Array1<f64>) -> Result<Option<Array2<f64>>, String>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        (0..latent.len())
            .map(|axis| {
                let mut direction = Array1::<f64>::zeros(latent.len());
                direction[axis] = 1.0;
                f(&direction)
            })
            .collect()
    }

    /// The rows' misfit `RSS/2φ`, and how many rows carry weight.
    fn gaussian_misfit(rows: &gam_solve::pirls::LikelihoodRows) -> (f64, f64) {
        rows.score
            .iter()
            .zip(&rows.expected)
            .filter(|(_, weight)| **weight > 0.0)
            .fold((0.0, 0.0), |(misfit, rows), (score, weight)| {
                (misfit + 0.5 * score * score / weight, rows + 1.0)
            })
    }
}

impl CustomFamily for BoundedLinearFamily {
    // The interval map bends every bounded column, whatever the likelihood.
    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn outer_parameters(
        &self,
    ) -> Option<&(dyn gam_problem::custom_family::OuterParameters<Self> + Sync)> {
        match self.log_dispersion {
            Some(_) => Some(self),
            None => None,
        }
    }

    fn exact_newton_joint_psi_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
    ) -> Result<Option<Arc<dyn gam_problem::ExactNewtonJointPsiWorkspace>>, String> {
        expect_single_spec(specs)?;
        bounded_latent(block_states)?;
        if (0..hyper_layout.len()).all(|psi| hyper_layout.family_axis(psi) != Some(0)) {
            return Ok(None);
        }
        Ok(Some(Arc::new(AlongDispersion {
            rows: self.without_prior(),
            states: block_states.to_vec(),
            layout: hyper_layout.clone(),
        })))
    }

    // A bounded coefficient can run to its bound on separated data. The
    // self-limiting Jeffreys/Firth curvature bounds it there, but it is armed
    // only when the unarmed fit proves it is needed (#979).
    fn joint_jeffreys_term_required(&self) -> bool {
        self.jeffreys_armed
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let point = self.point(bounded_latent(block_states)?)?;
        // The rows leave out what the coefficients do not enter. The search over `φ` needs its
        // part of the density.
        let log_phi_part = match self.likelihood.resolved_scale().map_err(|e| e.to_string())? {
            gam_problem::ResolvedLikelihoodScale::FixedGaussian { phi } => {
                let rows = gam_solve::model_types::weighted_row_count(self.weights.view());
                -0.5 * rows as f64 * phi.value().ln()
            }
            _ => 0.0,
        };
        Ok(FamilyEvaluation {
            log_likelihood: point.rows.log_likelihood + log_phi_part + point.log_prior(),
            blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                gradient: point.gradient(),
                hessian: SymmetricMatrix::Dense(point.hessian_along(&[], &mut Vec::new())),
            }],
        })
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        self.joint_hessian_along(block_states, &[]).map(Some)
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.joint_hessian_along(block_states, &[d_beta_flat]).map(Some)
    }

    /// The family keeps the β-independent default objective, so the trait's block default would
    /// return zeros for a Hessian that moves through both the bounded transform and the likelihood
    /// curvature `W(η)` (#2903).
    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_u_flat: &Array1<f64>,
        d_betav_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.joint_hessian_along(block_states, &[d_beta_u_flat, d_betav_flat]).map(Some)
    }

    /// Every likelihood's rows carry the third derivative of their curvature (#2903).
    fn jeffreys_third_information_derivative(
        &self,
    ) -> Option<&dyn crate::custom_family::JeffreysThirdInformationDerivative> {
        Some(self)
    }

    fn block_geometry(
        &self,
        block_states: &[ParameterBlockState],
        spec: &ParameterBlockSpec,
    ) -> Result<(DesignMatrix, Array1<f64>), String> {
        let mut offset = self.offset.clone();
        if !block_states.is_empty() {
            if spec.design.ncols() != self.design.ncols() {
                return Err(SmoothError::dimension_mismatch(
                    "bounded linear family design column mismatch",
                )
                .into());
            }
            let maps = self.maps(bounded_latent(block_states)?)?;
            for term in &self.bounded_terms {
                offset.scaled_add(maps[term.col_idx][0], &self.design.column(term.col_idx));
            }
        }
        Ok((self.free_design.clone(), offset))
    }

    fn block_geometry_is_dynamic(&self) -> bool {
        true
    }

    /// `post_update_block_beta` keeps every single logit in its range, and `block_geometry` needs
    /// every column. A rotation of the coefficients would mix a bounded one with free ones, so the
    /// coordinates are the model's own (#2748).
    fn block_coefficient_coordinate(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        block_spec: &ParameterBlockSpec,
    ) -> gam_problem::CoefficientCoordinate {
        log::trace!(
            "bounded linear family: block {block_index} of {} with {} columns keeps its coordinates",
            block_states.len(),
            block_spec.design.ncols(),
        );
        gam_problem::CoefficientCoordinate::Structural
    }

    /// Keeps every logit where the interval map is injective ([`bounded_latent_representative`]).
    ///
    /// No fitted quantity changes. But where the optimum is a bound, the solver would go on moving
    /// `θ` by about one per step with a predictor and an objective that stand still, and its test,
    /// which measures the step in `θ`, would never pass (#2705). Here the next step ends at the
    /// same logit, so the step is zero and the fit ends at the bound.
    fn post_update_block_beta(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        block_spec: &ParameterBlockSpec,
        beta: Array1<f64>,
    ) -> Result<Array1<f64>, String> {
        let width = bounded_latent(block_states)?.len();
        if block_index != 0 || beta.len() != width || block_spec.design.ncols() != width {
            return Err(SmoothError::dimension_mismatch(format!(
                "bounded linear family: {} coefficients for block {block_index} with {} columns, \
                 the family has one block of {width}",
                beta.len(),
                block_spec.design.ncols(),
            ))
            .into());
        }
        let mut clamped = beta;
        for term in &self.bounded_terms {
            // A logit inside the range stays as it is: `(t + c) − c` rounds twice, and that would
            // be a step nobody proposed.
            let logit = term.logit(clamped[term.col_idx]);
            let representative = bounded_latent_representative(logit);
            if representative != logit {
                clamped[term.col_idx] = representative - term.latent_center;
            }
        }
        Ok(clamped)
    }
}

/// A bounded linear model along `ln φ`. The rows without the coefficients' prior scale with `1/φ`,
/// so the first derivative of all their parts is minus the part and the second is the part itself.
struct AlongDispersion {
    rows: BoundedLinearFamily,
    states: Vec<ParameterBlockState>,
    layout: crate::custom_family::CustomFamilyHyperLayout,
}

impl AlongDispersion {
    /// Whether all of `axes` are the dispersion.
    fn moves(&self, axes: &[usize]) -> bool {
        axes.iter().all(|&psi| self.layout.family_axis(psi) == Some(0))
    }
}

impl gam_problem::ExactNewtonJointPsiWorkspace for AlongDispersion {
    fn first_order_terms(
        &self,
        psi: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        if !self.moves(&[psi]) {
            return Ok(None);
        }
        let point = self.rows.point(&self.states[0].beta)?;
        let (misfit, rows) = BoundedLinearFamily::gaussian_misfit(&point.rows);
        Ok(Some(gam_problem::ExactNewtonJointPsiTerms {
            objective_psi: 0.5 * rows - misfit,
            score_psi: point.gradient(),
            hessian_psi: -point.hessian_along(&[], &mut Vec::new()),
            hessian_psi_operator: None,
        }))
    }

    fn second_order_terms(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String> {
        if !self.moves(&[psi_i, psi_j]) {
            return Ok(None);
        }
        let point = self.rows.point(&self.states[0].beta)?;
        Ok(Some(gam_problem::ExactNewtonJointPsiSecondOrderTerms {
            objective_psi_psi: BoundedLinearFamily::gaussian_misfit(&point.rows).0,
            score_psi_psi: -point.gradient(),
            hessian_psi_psi: point.hessian_along(&[], &mut Vec::new()),
            hessian_psi_psi_operator: None,
        }))
    }

    fn hessian_directional_derivative(
        &self,
        psi: usize,
        direction: &Array1<f64>,
    ) -> Result<Option<gam_problem::DriftDerivResult>, String> {
        if !self.moves(&[psi]) {
            return Ok(None);
        }
        let drift = self
            .rows
            .exact_newton_joint_hessian_directional_derivative(&self.states, direction)?;
        Ok(drift.map(|drift| gam_problem::DriftDerivResult::Dense(-drift)))
    }

    fn hessian_second_directional_derivative_all_beta_axes(
        &self,
        psi: usize,
        direction: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        if !self.moves(&[psi]) {
            return Ok(None);
        }
        BoundedLinearFamily::along_latent_axes(direction, |axis| {
            let second = self.rows.exact_newton_joint_hessiansecond_directional_derivative(
                &self.states,
                direction,
                axis,
            )?;
            Ok(second.map(|second| -second))
        })
    }

    fn second_order_hessian_directional_derivative_all_beta_axes(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        if !self.moves(&[psi_i, psi_j]) {
            return Ok(None);
        }
        BoundedLinearFamily::along_latent_axes(&self.states[0].beta, |axis| {
            self.rows.exact_newton_joint_hessian_directional_derivative(&self.states, axis)
        })
    }
}

/// Where the `ln φ` of a bounded Gaussian fit is searched. `None` when the response is constant up
/// to rounding, so that there is no dispersion to choose.
///
/// The model at its priors' centres, with the best intercept, pays for no prior and no penalty. So
/// whatever `φ` is, the chosen coefficients leave at most the residual `rss` of that model. Its
/// `free` coefficients are zero, or the nearest point to zero that the constraints allow, where a
/// ridge charges no less for any other allowed one. The criterion is stationary near
/// `φ = RSS/(n − edf)`, which is at most `rss/(n − p)`. The lower bound is the rounding of the
/// response, where the fit is exact.
///
/// No coefficients, bounded or not, leave less than the least squares on all columns do. So a
/// search ends at no smaller dispersion than that residual over `n`, and with the upper bound this
/// is the range in which a penalty has to reach both of its limit models. With wide bounds the
/// centres lie far from the data, and measured there a penalty could not switch a smooth off.
fn bounded_log_dispersion_domain(
    y: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    design: &Array2<f64>,
    intercept: std::ops::Range<usize>,
    terms: &[BoundedLinearTermMeta],
    free: &Array1<f64>,
) -> Result<Option<gam_problem::custom_family::OuterParameterDomain>, String> {
    let mut residual = &y - &offset - &design.dot(free);
    for term in terms {
        let centre = match bounded_prior_shapes(&term.prior)? {
            Some((a, b)) => (a / b).ln(),
            None => term.logit(0.0),
        };
        let [beta, ..] = bounded_map(centre, term.min, term.max);
        residual.scaled_add(-beta, &design.column(term.col_idx));
    }
    let rows = gam_solve::model_types::weighted_row_count(weights) as f64;
    if !intercept.is_empty() {
        let mean = weights.dot(&residual) / weights.sum();
        residual -= mean;
    }
    let squares = |values: &mut dyn Iterator<Item = f64>| -> f64 {
        values.zip(weights).map(|(value, weight)| weight * value * value).sum()
    };
    let rss = squares(&mut residual.iter().copied());
    let rounding = squares(&mut y.iter().zip(offset).map(|(y, offset)| {
        gam_linalg::roundoff::accumulation_band(design.ncols() + 2, 2.0 * y.abs() + offset.abs())
    }));
    if rss.partial_cmp(&rounding) != Some(std::cmp::Ordering::Greater) {
        return Ok(None);
    }
    let start = (rss / rows).ln();
    // A fit keeps at least one residual degree of freedom.
    let free = (rows - design.ncols() as f64).max(1.0);
    let upper = (rss / free).ln();
    let roots = weights.mapv(f64::sqrt);
    let mut unexplained = &residual * &roots;
    let columns = design * &roots.insert_axis(ndarray::Axis(1));
    if let Some(basis) = gam_solve::penalty_invariance::orthonormalize_columns(&columns) {
        // The second pass removes what rounding leaves of the first.
        for _ in 0..2 {
            unexplained -= &basis.dot(&basis.t().dot(&unexplained));
        }
    }
    let least = unexplained.dot(&unexplained).max(rounding);
    Ok(Some(gam_problem::custom_family::OuterParameterDomain {
        start: ndarray::array![start],
        lower: ndarray::array![(rounding / rows).ln()],
        upper: ndarray::array![upper],
        lower_is_limit: vec![true],
        log_curvature: (-upper, -(least / rows).ln()),
    }))
}

/// The effective degrees of freedom of a bounded fit, from its latent `precision`
/// `H = H_data + Σ_k λ_k S_k` at unit dispersion.
///
/// With `S_k = RᵀR` the penalty trace of a block is `λ_k·tr(H⁻¹S_k) = λ_k·Σ_c r_cᵀH⁻¹r_c`,
/// solved for the rows `r_c` of `R` against the factor of `H`. A finished inverse can't give
/// it. Where a penalty has shrunk its block away, `H⁻¹` has eigenvalues near `1/λ_k` beside
/// the large ones of the directions no penalty holds. They are rounded on the scale of the
/// largest, and `λ_k` multiplies that rounding: a block of rank 12 traced `12 + 2.6e-6`.
///
/// The curvature of a bounded coefficient includes the score of its transform and can be
/// negative, so `H ⪰ λ_k S_k` is certified for each block and not assumed.
fn exact_bounded_edf(
    penalties: &[BlockwisePenalty],
    lambdas: &[f64],
    precision: &Array2<f64>,
) -> Result<gam_solve::estimate::EdfBundle, EstimationError> {
    use gam_solve::estimate::reml::reml_outer_engine::penalty_matrix_root;
    let invalid = |error: String| EstimationError::InvalidInput(format!("bounded EDF: {error}"));
    let p = precision.nrows();
    let factor = gam_linalg::utils::certified_spd_factorize(
        precision,
        gam_linalg::roundoff::SymmetricAssembly::Mirrored,
        "bounded latent posterior precision",
    )
    .map_err(|error| invalid(error.to_string()))?;
    let solve = |values: &mut [f64]| -> Result<(), EstimationError> {
        let solved = factor
            .solve(&Array1::from_vec(values.to_vec()))
            .map_err(|error| invalid(error.to_string()))?;
        for (slot, value) in values.iter_mut().zip(&solved) {
            *slot = *value;
        }
        Ok(())
    };
    let inverse_one_norm = gam_linalg::condition::estimate_inverse_one_norm(p, solve, solve)?;
    let mut traces = Vec::with_capacity(penalties.len());
    let mut bands = Vec::with_capacity(penalties.len());
    let mut ranks = Vec::with_capacity(penalties.len());
    let mut rank_bounds = Vec::with_capacity(penalties.len());
    for (penalty, &lambda) in penalties.iter().zip(lambdas) {
        let root = penalty_matrix_root(&penalty.local).map_err(invalid)?;
        let (trace, band) = if root.nrows() == 0 {
            (0.0, 0.0)
        } else {
            let mut rhs = Array2::<f64>::zeros((p, root.nrows()));
            rhs.slice_mut(s![penalty.col_range.clone(), ..]).assign(&root.t());
            let solution = factor
                .solve_matrix(&rhs)
                .map_err(|error| invalid(error.to_string()))?;
            gam_linalg::roundoff::solved_penalty_trace(
                lambda,
                rhs.view(),
                solution.view(),
                precision.view(),
                inverse_one_norm,
            )
            .map_err(invalid)?
        };
        traces.push(trace);
        bands.push(band);
        ranks.push(root.nrows());
        rank_bounds.push(gam_solve::estimate::numerical_rank_bound(
            precision.view(),
            (&penalty.local * lambda).view(),
            penalty.col_range.start,
            gam_runtime::resource::MemoryGovernor::global(),
        )?);
    }
    // The directions no penalty holds are a property of the penalties, whatever their strengths.
    let joint = weighted_blockwise_penalty_sum(penalties, &vec![1.0; penalties.len()], p);
    let joint_rank = penalty_matrix_root(&joint).map_err(invalid)?.nrows();
    gam_solve::estimate::penalized_edf_bundle_within_bands(
        &traces,
        &bands,
        &rank_bounds,
        &ranks,
        p,
        (p - joint_rank) as f64,
    )
}

/// `σ̂ = √(deviance/(n − edf))` of a profiled Gaussian.
///
/// A fit that spends all its rows leaves nothing to estimate a scale from, and is refused. A floor
/// under the denominator would only make `σ̂` smaller, and standard errors that are too small are
/// what nobody downstream can notice.
fn certified_profiled_gaussian_scale(
    deviance: f64,
    residual_dof: f64,
) -> Result<f64, EstimationError> {
    let variance = deviance / residual_dof;
    if !(residual_dof > 0.0 && deviance >= 0.0 && variance.is_finite()) {
        crate::bail_invalid_estim!(
            "a bounded Gaussian fit has no scale: deviance {deviance} on {residual_dof} residual \
             degrees of freedom"
        );
    }
    Ok(variance.sqrt())
}

/// The inverse of a posterior precision. It exists only at a strict maximum, so a singular or
/// indefinite precision is refused: a pseudo-inverse would report no uncertainty along a direction
/// that nothing identifies.
fn certified_bounded_posterior_covariance(
    precision: &Array2<f64>,
) -> Result<Array2<f64>, EstimationError> {
    // The parts of the precision are symmetric to the last digit, and `on_both_sides` and the
    // conditioning, which is mirrored where it is applied, keep it so (#4350).
    gam_linalg::utils::certified_spd_inverse(
        precision,
        gam_linalg::roundoff::SymmetricAssembly::Mirrored,
        "bounded user-scale posterior precision",
    )
    .map_err(|error| {
        EstimationError::InvalidInput(format!(
            "bounded posterior covariance requires an exact SPD precision: {error}"
        ))
    })
}

fn fit_bounded_term_collection_with_design(
    y: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    spec: &TermCollectionSpec,
    design: &TermCollectionDesign,
    heuristic_log_lambdas: Option<&[f64]>,
    family: LikelihoodSpec,
    options: &FitOptions,
) -> Result<FittedTermCollection, EstimationError> {
    if !options.rho_prior.is_unset() {
        crate::bail_invalid_estim!(
            "precision_hyperpriors is not supported with bounded() terms, whose fit does not read them"
        );
    }
    if matches!(
        family.response,
        ResponseFamily::Beta { .. } | ResponseFamily::StudentT { .. } | ResponseFamily::RoystonParmar
    ) {
        crate::bail_invalid_estim!(
            "bounded() terms are not supported for {} fits",
            family.response.name()
        );
    }

    // The intercept takes up the means of the centred columns. Without one, a bounded column of
    // ones would be taken for it, and its bounds hold for its own coefficient only.
    let has_intercept = !design.intercept_range.is_empty();
    let linear = spec.linear_terms.iter().zip(design.intercept_range.end..);
    let unpenalized = linear.clone().filter(|(term, _)| {
        let bounded =
            matches!(term.coefficient_geometry, LinearCoefficientGeometry::Bounded { .. });
        !term.double_penalty && (has_intercept || !bounded)
    });
    let conditioning = gam_solve::estimate::ParametricColumnConditioning::from_column_indices(
        &design.design,
        &design.intercept_range.clone().chain(unpenalized.map(|(_, column)| column)).collect::<Vec<_>>(),
    );
    let mut bounded_terms = Vec::new();
    for (term, column) in linear {
        let LinearCoefficientGeometry::Bounded { min, max, prior } = &term.coefficient_geometry
        else {
            continue;
        };
        if term.double_penalty {
            crate::bail_invalid_estim!(
                "bounded linear term '{}' cannot also use double_penalty",
                term.name
            );
        }
        let scale = conditioning.scale_of(column);
        let prior = prior.clone();
        bounded_terms.push(BoundedLinearTermMeta::new(column, min * scale, max * scale, prior));
    }
    let fit_design = conditioning.transform_matrix_columnswith_a(&design.design.to_dense_arc());
    let constraints = design.linear_constraints.as_ref().map(|rows| {
        gam_solve::pirls::LinearInequalityConstraints {
            a: conditioning.transform_matrix_columnswith_a(&rows.a),
            b: rows.b.clone(),
        }
    });
    // The only penalty on one of the conditioned columns is the ridge of a bounded coefficient,
    // which acts on its logit. So no penalty changes with the columns.
    let penalties = &design.penalties;
    let p = fit_design.ncols();

    // A start that is not finite is not known, and the search places it as in a first fit.
    let placed = |&start: &f64| if start.is_finite() { start } else { 0.0 };
    let initial_log_lambdas = heuristic_log_lambdas
        .map(|starts| starts.iter().map(placed).collect())
        .unwrap_or_else(|| Array1::zeros(penalties.len()));
    if initial_log_lambdas.len() != penalties.len() {
        crate::bail_invalid_estim!(
            "heuristic log-lambda length mismatch for bounded model: got {}, expected {}",
            initial_log_lambdas.len(),
            penalties.len()
        );
    }

    let likelihood = gam_problem::GlmLikelihoodSpec::canonical(
        gam_solve::estimate::with_link_state(family, options)?,
    );
    let scale = likelihood
        .resolved_scale()
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    let profiled = matches!(scale, gam_problem::ResolvedLikelihoodScale::ProfiledGaussian);
    // The interval of the dispersion is measured on the residuals of an identity link.
    if profiled
        && !matches!(likelihood.spec.link, InverseLink::Standard(StandardLink::Identity))
    {
        crate::bail_invalid_estim!(
            "a Gaussian fit with bounded() terms needs the identity link, got {}",
            likelihood.spec.link.link_function().name()
        );
    }
    // The dispersion weighs the data against the priors and the penalties, so it is chosen with
    // the strengths, on one criterion. At a dispersion of 1 the choice of λ would change with the
    // units of y.
    let intercept = design.intercept_range.clone();
    let log_dispersion = if profiled {
        let zeros = Array1::zeros(p);
        let free = match &constraints {
            Some(rows) => gam_solve::active_set::nearest_feasible_point(&zeros, rows)?,
            None => zeros,
        };
        let terms = &bounded_terms;
        bounded_log_dispersion_domain(y, weights, offset, &fit_design, intercept, terms, &free)
            .map_err(EstimationError::InvalidInput)?
    } else {
        None
    };
    // The heuristic strengths are those of a unit dispersion.
    let initial_log_lambdas = match &log_dispersion {
        Some(domain) => initial_log_lambdas - domain.start[0],
        None => initial_log_lambdas,
    };
    let family = BoundedLinearFamily::new(
        likelihood.clone(),
        y.to_owned(),
        weights.to_owned(),
        fit_design,
        offset.to_owned(),
        bounded_terms,
        log_dispersion,
    );
    let block = ParameterBlockSpec {
        name: "eta".to_string(),
        design: family.free_design.clone(),
        offset: offset.to_owned(),
        penalties: penalties.iter().map(|penalty| penalty.to_penalty_matrix(p)).collect(),
        nullspace_dims: design.nullspace_dims.clone(),
        initial_log_lambdas,
        initial_beta: Some(Array1::zeros(p)),
        jacobian_callback: Some(Arc::new(family.clone())),
        linear_constraints: constraints,
        ..ParameterBlockSpec::defaults()
    };
    let fit_options = BlockwiseFitOptions {
        inner_tol: options.tol,
        outer_max_iter: options.max_iter,
        outer_tol: options.tol,
        // The covariance below is the inverse of the reported precision, with penalties or without
        // (#854). The latent one is asked for because `fit_custom_family` makes the correction for
        // the chosen strengths through it (#2903), and not for a size that is only compared by its
        // evidence.
        compute_covariance: options.compute_inference
            && !options.evidence_only
            && !penalties.is_empty(),
        ..BlockwiseFitOptions::default()
    };
    let fit = fit_custom_family_arming_on_evidence(&family, &[block], &fit_options)
        .map_err(EstimationError::CustomFamily)?;

    // The dispersion is the last coordinate of the certified point. The strengths there weigh the
    // penalty against a likelihood scaled by `1/φ`, so those of a unit dispersion, on which all
    // below is reported, are `φλ`. The shift is taken on `ln λ`, of which the reported strengths
    // are exactly the exponential.
    let certified = fit.artifacts.outer_warm_start.as_ref();
    let (phi, fitted_family) = match (&family.log_dispersion, certified) {
        (Some(_), Some(point)) => {
            let log_phi = point.theta[point.theta.len() - 1];
            let fitted = gam_problem::custom_family::OuterParameters::at(
                &family,
                ndarray::aview1(&[log_phi]),
            )
            .map_err(EstimationError::InvalidInput)?;
            (log_phi.exp(), fitted)
        }
        (Some(_), None) => {
            crate::bail_invalid_estim!("the bounded fit searched its dispersion and kept no point")
        }
        (None, _) => (1.0, family.clone()),
    };
    let log_lambdas = fit.log_lambdas.mapv(|rho| rho + phi.ln());
    let lambdas = gam_problem::checked_exp_log_strengths(log_lambdas.iter().copied()).map_err(
        |error| {
            EstimationError::InvalidInput(format!(
                "bounded unit-dispersion lambda coordinate {} is outside the solver domain: {}",
                error.coordinate, error.value
            ))
        },
    )?;

    // Constraints cut the posterior off. The fit then reports its mean, and its curvature is that
    // at the mode. A response without noise has no dispersion, and its posterior is the mode alone.
    let law = fit.geometry.as_ref().and_then(|geometry| geometry.constrained_posterior.clone());
    let mut law = match law {
        Some(law) if profiled && family.log_dispersion.is_none() => {
            let (rows, center) = (law.constraints, law.mode.clone());
            Some(ConstrainedPosteriorGeometry::with_moments(rows, law.mode, center, None))
        }
        law => law,
    };
    let mean = match &law {
        Some(law) => law.posterior_mean().map_err(EstimationError::InvalidInput)?,
        None => fit.block_states[0].beta.clone(),
    };
    let mode = law.as_ref().map_or(&mean, |law| &law.mode);
    let point = family.point(mode).map_err(EstimationError::InvalidInput)?;
    let penalty = weighted_blockwise_penalty_sum(penalties, &lambdas, p);
    // The precision is the curvature at the fitted dispersion times that dispersion, so the prior
    // of a bounded coefficient keeps the weight the fit gave it.
    let latent_precision = match (&law, &fit.geometry) {
        // This one leaves out a negative curvature across a constraint that holds the mode.
        (Some(_), Some(geometry)) => geometry.penalized_hessian.as_array() * phi,
        _ => {
            let curvature = fitted_family
                .point(mode)
                .map_err(EstimationError::InvalidInput)?
                .hessian_along(&[], &mut Vec::new());
            curvature * phi + &penalty
        }
    };
    let gam_solve::estimate::EdfBundle {
        edf_total,
        edf_by_block,
        penalty_block_trace,
        rank_bound: edf_rank_bound,
    } = match (&law, &fit.inference) {
        // Counted along the directions that the active constraints leave free, as in every other
        // fit. `λ` and `H` were both divided by `φ` there, which leaves the traces as they are.
        (Some(_), Some(counted)) => gam_solve::estimate::EdfBundle {
            edf_total: counted.edf_total,
            edf_by_block: counted.edf_by_block.clone(),
            penalty_block_trace: counted.penalty_block_trace.clone(),
            rank_bound: counted.edf_rank_bound.clone(),
        },
        _ => exact_bounded_edf(penalties, &lambdas, &latent_precision)?,
    };

    // To the user's scale: `J⁻¹·H·J⁻¹` for the bounds with `J = diag(dβ/dθ)`, then the
    // conditioning. That one adds the intercept's row and column in different orders on the two
    // triangles, so it is mirrored here (#4350).
    let slopes: Array1<f64> = point.maps.iter().map(|map| map[1]).collect();
    let values =
        |at: &BoundedPoint<'_>| -> Array1<f64> { at.maps.iter().map(|map| map[0]).collect() };
    let at_mean = law
        .as_ref()
        .map(|_| family.point(&mean))
        .transpose()
        .map_err(EstimationError::InvalidInput)?;
    let reported = at_mean.as_ref().unwrap_or(&point);
    let mut beta = conditioning.backtransform_beta(&values(reported));
    law = law
        .map(|law| law.along_tangent(&slopes, values(&point), &values(reported)))
        .transpose()
        .map_err(EstimationError::InvalidInput)?;
    if let Some(law) = &mut law {
        law.rebase(&conditioning);
        gam_solve::constrained_posterior::CoefficientBounds::of(&law.constraints).hold(&mut beta);
    }
    let mut penalized_hessian = conditioning.backtransform_penalized_hessian(&on_both_sides(
        &latent_precision,
        &slopes,
        |value, slope| value / slope,
    ));
    gam_linalg::matrix::symmetrize_in_place(&mut penalized_hessian);

    let deviance = gam_solve::pirls::calculate_deviance_from_eta(
        y,
        &reported.eta,
        &likelihood,
        &likelihood.spec.link,
        weights,
    )?;
    let training_sample_size = gam_solve::model_types::weighted_row_count(weights);
    let profiled_standard_deviation = if family.log_dispersion.is_some() {
        Some(phi.sqrt())
    } else if profiled {
        let residual_dof = training_sample_size as f64 - edf_total;
        Some(certified_profiled_gaussian_scale(deviance, residual_dof)?)
    } else {
        None
    };
    let dispersion = gam_solve::estimate::dispersion_from_likelihood(
        &likelihood,
        profiled_standard_deviation,
    )?;
    let standard_deviation = dispersion.phi().sqrt();
    let (log_likelihood, log_likelihood_normalization) = gam_solve::pirls::fitted_log_likelihood(
        y,
        reported.eta.view(),
        &likelihood,
        standard_deviation,
        weights,
    )?;

    // The precision has unit dispersion, so the covariance is its inverse times the family's
    // scale: `σ̂²` for a profiled Gaussian, 1 where the working weights hold the dispersion (#1514).
    let covariance_scale = likelihood
        .coefficient_covariance_scale(dispersion.phi())
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    let gaussian = if options.compute_inference {
        Some(certified_bounded_posterior_covariance(&penalized_hessian)? * covariance_scale)
    } else {
        None
    };
    let covariance_conditional = match (&law, &gaussian) {
        (Some(law), Some(gaussian)) => {
            Some(law.covariance(gaussian).map_err(EstimationError::InvalidInput)?)
        }
        _ => gaussian.clone(),
    };
    // `fit_custom_family` made the corrections for the chosen strengths on the latent
    // coefficients. They take the covariance's own way, `M·J·C·J·Mᵀ`, and no dispersion, at which
    // the latent fit already ran (#2903). Without a strength to choose the corrected covariance is
    // the conditional one. A correction that was refused leaves its reason (#2677).
    let to_user = |latent: &Array2<f64>| {
        conditioning.backtransform_covariance(&on_both_sides(latent, &slopes, |v, slope| v * slope))
    };
    let smoothing_correction = fit.smoothing_correction().map(to_user);
    let smoothing_correction_first_order = fit
        .inference
        .as_ref()
        .and_then(|inference| inference.smoothing_correction_first_order.as_ref())
        .map(to_user);
    let covariance_corrected = match (&smoothing_correction, &gaussian) {
        // The correction widens the Gaussian, and the constraints cut that one off.
        (Some(correction), Some(gaussian)) => Some(match &law {
            Some(law) => law
                .slope_at_mode(&penalized_hessian, covariance_scale)
                .and_then(|slope| law.smoothing_corrected(gaussian, correction, &slope))
                .and_then(|(widened, law)| law.covariance(&widened))
                .map_err(EstimationError::InvalidInput)?,
            None => gaussian + correction,
        }),
        (None, Some(_)) if penalties.is_empty() => covariance_conditional.clone(),
        _ => None,
    };
    let smoothing_correction_absence = match covariance_corrected {
        Some(_) => None,
        None => fit.smoothing_correction_absence().cloned(),
    };

    let lambdas = Array1::from(lambdas);
    let criterion = fit.penalized_objective();
    let fit = UnifiedFitResult::try_from_parts(UnifiedFitResultParts {
        blocks: vec![gam_solve::estimate::FittedBlock {
            beta: beta.clone(),
            role: gam_problem::BlockRole::Mean,
            edf: edf_total,
            lambdas: lambdas.clone(),
        }],
        training_sample_size,
        training_response_fingerprint: Some(gam_solve::model_types::training_response_fingerprint(
            &[y, weights],
        )),
        log_lambdas,
        lambdas,
        log_likelihood_normalization,
        log_likelihood,
        deviance,
        reml_score: criterion,
        stable_penalty_term: mean.dot(&penalty.dot(&mean)),
        penalized_objective: criterion,
        outer_iterations: fit.outer_iterations,
        // `fit_custom_family` returns only a fit whose searches both ended with a certificate.
        outer_converged: true,
        pirls_status: gam_solve::pirls::PirlsStatus::Converged,
        outer_gradient_norm: fit.outer_gradient_norm,
        standard_deviation,
        covariance_conditional,
        covariance_corrected,
        inference: Some(FitInference {
            edf_by_block,
            penalty_block_trace,
            edf_rank_bound,
            edf_total,
            smoothing_correction,
            smoothing_correction_method: fit.smoothing_correction_method(),
            smoothing_correction_first_order,
            smoothing_correction_absence,
            penalized_hessian: penalized_hessian.clone().into(),
            dispersion,
            factorized_standard_errors: None,
            smoothing_correction_factorized: None,
            beta_covariance_frequentist: None,
            coefficient_influence: None,
            weighted_gram: None,
            identified_subspace: None,
        }),
        fitted_link: gam_solve::estimate::FittedLinkState::from(likelihood.spec.link.clone()),
        likelihood_scale: likelihood.scale,
        likelihood_family: Some(likelihood.spec),
        max_abs_eta: reported.eta.iter().fold(0.0_f64, |largest, eta| largest.max(eta.abs())),
        geometry: Some(gam_solve::estimate::FitGeometry {
            coefficient_gauge: gam_problem::gauge::Gauge::identity(&[beta.len()]),
            penalized_hessian: penalized_hessian.into(),
            constrained_posterior: law,
            working: Some(gam_solve::estimate::WorkingGeometry {
                weights: point.rows.expected,
                response: point.rows.response,
            }),
        }),
        block_states: Vec::new(),
        constraint_kkt: None,
        artifacts: gam_solve::estimate::FitArtifacts {
            pirls: None,
            criterion_certificate: fit.artifacts.criterion_certificate.clone(),
            coefficient_mode_selection: fit.artifacts.coefficient_mode_selection.clone(),
            ..Default::default()
        },
        inner_cycles: 0,
    })?;
    Ok(FittedTermCollection { fit, design: design.clone() })
}

#[cfg(test)]
mod bounded_covariance_tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn bounded_covariance_requires_a_certified_strict_spd_precision() {
        let covariance = certified_bounded_posterior_covariance(&array![[4.0, 1.0], [1.0, 3.0]])
            .expect("strict SPD precision");
        assert!((covariance[[0, 0]] - 3.0 / 11.0).abs() < 1e-14);
        assert!((covariance[[0, 1]] + 1.0 / 11.0).abs() < 1e-14);
        assert!((covariance[[1, 1]] - 4.0 / 11.0).abs() < 1e-14);

        for invalid in [
            array![[1.0, 1.0], [1.0, 1.0]],
            array![[1.0, 2.0], [2.0, 1.0]],
        ] {
            assert!(
                certified_bounded_posterior_covariance(&invalid).is_err(),
                "singular/indefinite precision must not become a pseudo-covariance"
            );
        }
    }
}
