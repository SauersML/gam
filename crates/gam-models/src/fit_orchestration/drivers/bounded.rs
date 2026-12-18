#[derive(Clone)]
struct BoundedLinearTermMeta {
    col_idx: usize,
    min: f64,
    max: f64,
    prior: BoundedCoefficientPriorSpec,
    /// Offset `c` between the fitted latent coordinate `t` and the logit
    /// coordinate `theta = t + c` of `beta = min + width*sigma(theta)`. It is
    /// nonzero only under the shrinkage prior, whose latent ridge `lambda*t^2`
    /// must be centred at the null: `t = 0` maps to `beta = 0` when zero lies
    /// strictly inside the box, and to the box midpoint (`c = 0`) otherwise.
    latent_center: f64,
}

impl BoundedLinearTermMeta {
    /// Logit coordinate of the interval map at fitted latent coordinate `t`.
    fn logit(&self, latent: f64) -> f64 {
        latent + self.latent_center
    }
}

/// Logit-coordinate centre of a shrinkage-prior `bounded()` coefficient on the
/// box `(min, max)`: the `theta` with `min + width*sigma(theta) = 0` when zero
/// is interior, `ln(-min) - ln(max)`, and the box midpoint `theta = 0` when
/// zero is not an admissible value.
fn bounded_shrinkage_latent_center(min: f64, max: f64) -> f64 {
    if min < 0.0 && max > 0.0 {
        (-min).ln() - max.ln()
    } else {
        0.0
    }
}

/// β-dependent effective Jacobian for the bounded-linear fit block.
///
/// Each bounded coefficient enters the linear predictor non-linearly, as
/// `β = min + width·σ(θ)`, and is supplied to the solver through the family
/// adapter's offset rather than the linear design. To keep that contribution
/// out of the *linear* design the fit places a deliberately **zeroed**
/// placeholder column for every bounded term in the block design
/// (see `fit_bounded_term_collection_with_design`). The pre-fit
/// identifiability audit, however, assesses block rank by reading each block's
/// effective Jacobian — and a zeroed column reads as a structural rank
/// deficiency, so without this callback the audit refuses *every* bounded
/// model before fitting begins.
///
/// This callback reports the model's true Jacobian column for each bounded
/// term, `∂η_i/∂θ = (dβ/dθ)·x_i`, so the audit inspects the same geometry the
/// solver actually fits. Because `dβ/dθ = width·σ(θ)(1−σ(θ))` is strictly
/// positive for finite θ and `width > 0`, a bounded column is rank-deficient
/// in the audit exactly when its underlying covariate is genuinely collinear
/// with the rest of the design — never merely because the placeholder was
/// zeroed. The callback is consumed only by the identifiability audit /
/// canonicalisation; the inner PIRLS solve drives η through the
/// [`BoundedLinearFamily`] adapter, so reporting the non-zeroed Jacobian here
/// does not double-count the bounded contribution.
struct BoundedEffectiveJacobian {
    design: Array2<f64>,
    bounded_terms: Vec<BoundedLinearTermMeta>,
}

impl BlockEffectiveJacobian for BoundedEffectiveJacobian {
    fn effective_jacobian_rows(
        &self,
        state: &FamilyLinearizationState<'_>,
        rows: std::ops::Range<usize>,
    ) -> Result<Array2<f64>, String> {
        let p = self.design.ncols();
        let n = self.design.nrows();
        let rows = rows.start.min(n)..rows.end.min(n);
        if !state.beta.is_empty() {
            if state.beta.len() != p {
                return Err(format!(
                    "BoundedEffectiveJacobian::effective_jacobian_at: beta length {} != design \
                     ncols {p}",
                    state.beta.len(),
                ));
            }
            if state.beta.iter().any(|v| !v.is_finite()) {
                return Err(
                    "BoundedEffectiveJacobian::effective_jacobian_at: beta contains a non-finite value"
                        .to_string(),
                );
            }
        }
        let mut jac = self
            .design
            .slice(ndarray::s![rows.start..rows.end, ..])
            .to_owned();
        for term in &self.bounded_terms {
            if term.col_idx >= p {
                return Err(format!(
                    "BoundedEffectiveJacobian::effective_jacobian_at: bounded column {} is outside {p} columns",
                    term.col_idx
                ));
            }
            let theta = if state.beta.is_empty() {
                0.0
            } else {
                state.beta[term.col_idx]
            };
            let [_, db_dtheta, ..] = bounded_map(term.logit(theta), term.min, term.max);
            if !(db_dtheta.is_finite() && db_dtheta > 0.0) {
                return Err(format!(
                    "BoundedEffectiveJacobian::effective_jacobian_at: bounded column {} has unrepresentable derivative {db_dtheta} at theta={theta}",
                    term.col_idx
                ));
            }
            jac.column_mut(term.col_idx).mapv_inplace(|v| v * db_dtheta);
        }
        Ok(jac)
    }
}

#[derive(Clone)]
struct BoundedLinearFamily {
    likelihood: gam_problem::GlmLikelihoodSpec,
    y: Array1<f64>,
    weights: Array1<f64>,
    design: Array2<f64>,
    designzeroed: Array2<f64>,
    offset: Array1<f64>,
    bounded_terms: Vec<BoundedLinearTermMeta>,
    /// Whether this member's Jeffreys/Firth prior is armed. A fit arms it only
    /// on the unarmed fit's own evidence, through
    /// `fit_custom_family_arming_on_evidence` (#979).
    jeffreys_armed: bool,
    /// Where `ln φ` is searched, for a Gaussian whose dispersion is not given.
    log_dispersion: Option<gam_problem::custom_family::OuterParameterDomain>,
}

/// `[b, b′, …, b⁽⁵⁾]` at `theta` of the interval map `b = min + (max − min)·σ`.
fn bounded_map(theta: f64, min: f64, max: f64) -> [f64; 6] {
    let jet = logit_inverse_link_jet5(theta);
    let width = max - min;
    let [mean, slopes @ ..] = [jet.mu, jet.d1, jet.d2, jet.d3, jet.d4, jet.d5].map(|d| width * d);
    let [d1, d2, d3, d4, d5] = slopes;
    [min + mean, d1, d2, d3, d4, d5]
}

/// Invert the bounded interval transform: given a user-scale coefficient
/// `beta` in the open interval `(min, max)`, return the latent coordinate
/// `theta` with `bounded_map(theta, min, max)[0] == beta`.
///
/// This is the exact inverse of the logistic interval map used by the bounded
/// custom family.  The log-gap identity avoids first forming a normalized
/// position that can underflow or round to one:
/// `theta = log(beta - min) - log(max - beta)`.
fn bounded_user_to_latent(beta: f64, min: f64, max: f64) -> f64 {
    (beta - min).ln() - (max - beta).ln()
}

/// One bounded coefficient column for posterior sampling: its position in the
/// (internal, conditioned) coefficient vector and the interval bounds expressed
/// on that same internal scale.
#[derive(Debug, Clone, Copy)]
pub struct BoundedSampleColumn {
    /// Column index into the internal (conditioned) coefficient vector.
    pub col_idx: usize,
    /// Lower interval bound on the internal scale.
    pub min: f64,
    /// Upper interval bound on the internal scale.
    pub max: f64,
}

/// Exact posterior draws for a model with `bounded()` coefficients.
///
/// The bounded custom family fits each bounded coefficient as a smooth interval
/// transform `beta = min + (max - min)·sigmoid(theta)` of an unconstrained
/// latent `theta`. The Laplace approximation is *Gaussian on the latent scale*
/// — that is precisely the scale on which the fit treats the coefficient as an
/// unconstrained, locally-quadratic parameter. Sampling a Gaussian directly on
/// the user (bounded) scale is wrong twice over: it can place mass outside
/// `[min, max]`, and it discards the boundary-induced skew that the nonlinear
/// map produces. This routine instead draws `theta ~ N(theta_mode, H_latent^{-1})`
/// and pushes every draw through the *exact* interval map, so user-scale draws
/// always lie strictly inside the interval and carry the correct skew.
///
/// Coordinate bookkeeping. The caller supplies the user-scale mode `beta_user`
/// and the user-scale penalized Hessian `user_hessian` (both in *internal /
/// conditioned* coordinates — i.e. before `backtransform_*` to the original
/// data scale) together with the internal-scale bounds for each bounded column.
/// The user-scale Hessian relates to the latent-scale Hessian by the diagonal
/// delta-method Jacobian `J = diag(db/dtheta)`:
///   `H_user = J^{-1} H_latent J^{-1}`  ⇒  `H_latent = J H_user J`,
/// which is exactly the inverse of `transform_bounded_latent_precision_to_user_internal`.
/// Non-bounded columns have `J_ii = 1`, so they are sampled as the ordinary
/// Gaussian Laplace draw and returned unchanged.
///
/// Dispersion. `user_hessian` is the UNSCALED penalized Hessian `H_user`
/// (unit implicit dispersion). For a free-dispersion family the latent
/// posterior covariance is `φ̂·H_latent⁻¹`, so the caller passes
/// `sqrt_cov_scale = √φ̂` (the coefficient-covariance scale `√σ̂²` for a
/// profiled Gaussian, `1` for fixed-scale families like Binomial) and every
/// latent perturbation is multiplied by it. This makes the draw covariance
/// `sqrt_cov_scale² · H_latent⁻¹`, matching the fit's reported
/// `Vb = cov_scale·H_user⁻¹` exactly (gam#1514) — without it a Gaussian
/// bounded slope's draws were ~`1/σ̂` too wide.
///
/// Returns the draws as a `(n_draws, p)` matrix on the *internal* user scale
/// (still conditioned); the caller back-transforms to the original data scale
/// with the same conditioning it used for the point estimate.
pub fn sample_bounded_latent_posterior_internal(
    beta_user: &Array1<f64>,
    user_hessian: &Array2<f64>,
    bounded_columns: &[BoundedSampleColumn],
    n_draws: usize,
    sqrt_cov_scale: f64,
    base_seed: u64,
) -> Result<Array2<f64>, EstimationError> {
    let p = beta_user.len();
    if user_hessian.nrows() != p || user_hessian.ncols() != p {
        crate::bail_invalid_estim!(
            "bounded posterior sampling dimension mismatch: mode has {p} entries, user Hessian is {}x{}",
            user_hessian.nrows(),
            user_hessian.ncols()
        );
    }
    if beta_user.iter().any(|value| !value.is_finite()) {
        crate::bail_invalid_estim!("bounded posterior sampling requires a finite mode");
    }
    if user_hessian.iter().any(|value| !value.is_finite()) {
        crate::bail_invalid_estim!("bounded posterior sampling requires a finite Hessian");
    }
    if !(sqrt_cov_scale.is_finite() && sqrt_cov_scale >= 0.0) {
        crate::bail_invalid_estim!(
            "bounded posterior sampling covariance scale must be finite and non-negative, got {sqrt_cov_scale}"
        );
    }

    // Latent mode and delta-method Jacobian, column by column.
    let mut theta_mode = beta_user.clone();
    let mut jac_diag = Array1::<f64>::ones(p);
    for bc in bounded_columns {
        if bc.col_idx >= p {
            crate::bail_invalid_estim!(
                "bounded posterior sampling: bounded column index {} out of range for {p} coefficients",
                bc.col_idx
            );
        }
        if !(bc.min.is_finite()
            && bc.max.is_finite()
            && (bc.max - bc.min).is_finite()
            && bc.min < beta_user[bc.col_idx]
            && beta_user[bc.col_idx] < bc.max)
        {
            crate::bail_invalid_estim!(
                "bounded posterior sampling column {} requires finite bounds with a finite width and a mode strictly inside ({}, {}); got {}",
                bc.col_idx,
                bc.min,
                bc.max,
                beta_user[bc.col_idx]
            );
        }
        let theta_i = bounded_user_to_latent(beta_user[bc.col_idx], bc.min, bc.max);
        let [_, db_dtheta, ..] = bounded_map(theta_i, bc.min, bc.max);
        if !(theta_i.is_finite() && db_dtheta.is_finite() && db_dtheta > 0.0) {
            crate::bail_invalid_estim!(
                "bounded posterior sampling column {} has unrepresentable latent geometry: theta={theta_i}, d_beta/d_theta={db_dtheta}",
                bc.col_idx
            );
        }
        theta_mode[bc.col_idx] = theta_i;
        jac_diag[bc.col_idx] = db_dtheta;
    }

    // H_latent = J H_user J  (J diagonal). This is the exact inverse of the
    // user-scale precision transform applied at fit time.
    let mut h_latent = user_hessian.clone();
    for i in 0..p {
        let ji = jac_diag[i];
        if ji != 1.0 {
            h_latent.row_mut(i).mapv_inplace(|v| v * ji);
            h_latent.column_mut(i).mapv_inplace(|v| v * ji);
        }
    }

    // Draw theta ~ N(theta_mode, H_latent^{-1}) via the Cholesky of H_latent:
    // L Lᵀ = H_latent, solve Lᵀ δ = ε so Var(δ) = H_latent^{-1}.
    use gam_linalg::faer_ndarray::FaerCholesky as _;
    use rand::SeedableRng as _;
    let chol = h_latent.cholesky(faer::Side::Lower).map_err(|err| {
        EstimationError::InvalidInput(format!(
            "bounded posterior sampling: Cholesky of the latent penalized Hessian failed: {err:?}"
        ))
    })?;
    let l = chol.lower_triangular();

    let mut draws = Array2::<f64>::zeros((n_draws, p));
    let mut eps = Array1::<f64>::zeros(p);
    let mut delta = Array1::<f64>::zeros(p);
    let mut rng = rand::rngs::StdRng::seed_from_u64(base_seed);
    for k in 0..n_draws {
        for e in eps.iter_mut() {
            *e = standard_normal_draw(&mut rng);
        }
        solve_lower_transpose_into(&l, &eps, &mut delta)?;
        for i in 0..p {
            // δ has covariance `H_latent⁻¹`; scaling by √cov_scale lifts it to
            // the dispersion-correct posterior covariance `cov_scale·H_latent⁻¹`.
            draws[(k, i)] = theta_mode[i] + sqrt_cov_scale * delta[i];
        }
        // Push bounded columns through the exact interval map; leave
        // unconstrained columns untouched. In a far IEEE tail the closest
        // representable image can equal an endpoint even though the latent
        // coordinate and its derivative remain finite.
        for bc in bounded_columns {
            draws[(k, bc.col_idx)] = bounded_map(draws[(k, bc.col_idx)], bc.min, bc.max)[0];
        }
    }

    Ok(draws)
}

/// Box-Muller standard-normal draw (kept local so the bounded sampler does not
/// depend on the HMC module's RNG plumbing).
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

/// Solve `Lᵀ x = b` for a lower-triangular `L` (back substitution), writing the
/// result into `out`. Used to turn a standard-normal `b` into a draw with
/// covariance `(L Lᵀ)^{-1}`.
fn solve_lower_transpose_into(
    l: &Array2<f64>,
    b: &Array1<f64>,
    out: &mut Array1<f64>,
) -> Result<(), EstimationError> {
    let p = l.nrows();
    if l.ncols() != p || b.len() != p || out.len() != p {
        crate::bail_invalid_estim!(
            "bounded triangular solve dimension mismatch: L={}x{}, b={}, out={}",
            l.nrows(),
            l.ncols(),
            b.len(),
            out.len()
        );
    }
    for i in (0..p).rev() {
        let mut acc = b[i];
        for j in (i + 1)..p {
            acc -= l[(j, i)] * out[j];
        }
        let diag = l[(i, i)];
        if !(diag.is_finite() && diag > 0.0 && acc.is_finite()) {
            crate::bail_invalid_estim!(
                "bounded triangular solve has invalid row {i}: diagonal={diag}, residual={acc}"
            );
        }
        let value = acc / diag;
        if !value.is_finite() {
            crate::bail_invalid_estim!(
                "bounded triangular solve produced a non-finite value at row {i}: {acc}/{diag}"
            );
        }
        out[i] = value;
    }
    Ok(())
}

/// Largest latent magnitude at which `bounded()`'s interval map is still
/// injective in binary64.
///
/// `bounded()` fits `beta = min + width*sigma(theta)`, and `sigma(theta)`
/// rounds to exactly `1.0` as soon as `exp(-theta) < EPSILON/2` — that is, for
/// `theta > ln(2/EPSILON)` (and symmetrically to `0.0` below `-ln(2/EPSILON)`).
/// Past that point `beta` is frozen bit for bit while
/// `dbeta/dtheta = width*sigma*(1-sigma)` stays strictly positive all the way
/// out to the exponential's underflow near `|theta| = 745`, so the solver reads
/// live first and second derivatives along a direction that cannot move the
/// model at all. The bound is derived from the representation, not chosen.
fn bounded_latent_injective_limit() -> f64 {
    (2.0 / f64::EPSILON).ln()
}

/// The representative of `logit`'s fibre under `bounded()`'s interval map: the
/// coordinate itself inside the injective domain, and the domain's endpoint
/// outside it, where every coordinate shares one `beta`.
///
/// This is a projection onto the coordinates the model can tell apart, not a
/// bound chosen for the search. [`bounded_latent_injective_limit`] is read off
/// binary64's representation of `sigma`, and `beta`, the linear predictor, the
/// log-likelihood and every derivative the solver reads are bit-identical at
/// `logit` and at its representative.
fn bounded_latent_representative(logit: f64) -> f64 {
    let domain = bounded_latent_injective_limit();
    logit.clamp(-domain, domain)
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

fn expect_single_block_state<'a>(
    block_states: &'a [ParameterBlockState],
    family_name: &str,
) -> Result<&'a ParameterBlockState, String> {
    crate::block_layout::block_count::validate_block_count::<SmoothError>(
        family_name,
        1,
        block_states.len(),
    )?;
    Ok(&block_states[0])
}

fn expect_block_idx_zero(block_idx: usize, family_name: &str, context: &str) -> Result<(), String> {
    if block_idx != 0 {
        return Err(SmoothError::invalid_index(format!(
            "{family_name} expects block_idx 0{context}, got {block_idx}"
        ))
        .into());
    }
    Ok::<(), _>(())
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

    fn joint_hessian_along(
        &self,
        block_states: &[ParameterBlockState],
        directions: &[&Array1<f64>],
    ) -> Result<Array2<f64>, String> {
        let latent = &expect_single_block_state(block_states, "bounded linear family")?.beta;
        if let Some(direction) = directions.iter().find(|along| along.len() != latent.len()) {
            return Err(SmoothError::dimension_mismatch(format!(
                "a direction of {} entries does not fit the {} coefficients of the bounded linear family",
                direction.len(),
                latent.len()
            ))
            .into());
        }
        Ok(self.point(latent)?.hessian_along(directions, &mut Vec::new()))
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
        let latent_beta = &expect_single_block_state(block_states, "bounded linear family")?.beta;
        if specs.len() != 1
            || [specs[0].design.ncols(), d_beta_u_flat.len(), d_beta_v_flat.len()]
                .iter()
                .any(|&width| width != latent_beta.len())
        {
            return Err(SmoothError::dimension_mismatch(format!(
                "bounded linear family third information derivative expects one block spec of width {}, got {} spec(s)",
                latent_beta.len(),
                specs.len()
            ))
            .into());
        }
        Ok(Some(self.point(latent_beta)?.hessian_along_axes(d_beta_u_flat, d_beta_v_flat)))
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
    /// This family without the prior of its bounded coefficients, if all of `axes` are the
    /// dispersion. What is left scales with `1/φ`, so in `ln φ` the first derivative of all its
    /// parts is minus the part and the second is the part itself.
    fn rows_along_dispersion(
        &self,
        layout: &crate::custom_family::CustomFamilyHyperLayout,
        axes: &[usize],
    ) -> Option<Self> {
        if axes.iter().any(|&psi| layout.family_axis(psi) != Some(0)) {
            return None;
        }
        let mut rows = self.clone();
        for term in &mut rows.bounded_terms {
            term.prior = BoundedCoefficientPriorSpec::Shrinkage;
        }
        Some(rows)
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

    fn exact_newton_joint_psi_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        expect_single_spec(specs)?;
        let Some(rows) = self.rows_along_dispersion(hyper_layout, &[psi_index]) else {
            return Ok(None);
        };
        let latent = &expect_single_block_state(block_states, "bounded linear family")?.beta;
        let point = rows.point(latent)?;
        let (misfit, rows) = Self::gaussian_misfit(&point.rows);
        Ok(Some(gam_problem::ExactNewtonJointPsiTerms {
            objective_psi: 0.5 * rows - misfit,
            score_psi: point.gradient(),
            hessian_psi: -point.hessian_along(&[], &mut Vec::new()),
            hessian_psi_operator: None,
        }))
    }

    fn exact_newton_joint_psisecond_order_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index_i: usize,
        psi_index_j: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String> {
        expect_single_spec(specs)?;
        let axes = [psi_index_i, psi_index_j];
        let Some(rows) = self.rows_along_dispersion(hyper_layout, &axes) else {
            return Ok(None);
        };
        let latent = &expect_single_block_state(block_states, "bounded linear family")?.beta;
        let point = rows.point(latent)?;
        Ok(Some(gam_problem::ExactNewtonJointPsiSecondOrderTerms {
            objective_psi_psi: Self::gaussian_misfit(&point.rows).0,
            score_psi_psi: -point.gradient(),
            hessian_psi_psi: point.hessian_along(&[], &mut Vec::new()),
            hessian_psi_psi_operator: None,
        }))
    }

    fn exact_newton_joint_psihessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        expect_single_spec(specs)?;
        let Some(rows) = self.rows_along_dispersion(hyper_layout, &[psi_index]) else {
            return Ok(None);
        };
        let drift =
            rows.exact_newton_joint_hessian_directional_derivative(block_states, d_beta_flat)?;
        Ok(drift.map(|drift| -drift))
    }

    fn exact_newton_joint_psihessian_second_directional_derivative_all_beta_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        expect_single_spec(specs)?;
        let Some(rows) = self.rows_along_dispersion(hyper_layout, &[psi_index]) else {
            return Ok(None);
        };
        Self::along_latent_axes(d_beta_flat, |axis| {
            let second = rows.exact_newton_joint_hessiansecond_directional_derivative(
                block_states,
                d_beta_flat,
                axis,
            )?;
            Ok(second.map(|second| -second))
        })
    }

    fn exact_newton_joint_psisecond_order_hessian_directional_derivative_all_beta_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        expect_single_spec(specs)?;
        let Some(rows) = self.rows_along_dispersion(hyper_layout, &[psi_i, psi_j]) else {
            return Ok(None);
        };
        let latent = &expect_single_block_state(block_states, "bounded linear family")?.beta;
        Self::along_latent_axes(latent, |axis| {
            rows.exact_newton_joint_hessian_directional_derivative(block_states, axis)
        })
    }

    // A bounded coefficient can run to its bound on separated data. The
    // self-limiting Jeffreys/Firth curvature bounds it there, but it is armed
    // only when the unarmed fit proves it is needed (#979).
    fn joint_jeffreys_term_required(&self) -> bool {
        self.jeffreys_armed
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let latent_beta = &expect_single_block_state(block_states, "bounded linear family")?.beta;
        let point = self.point(latent_beta)?;
        // The rows leave out what the coefficients do not enter. The search over `φ` needs its
        // part of the density.
        let log_phi_part = match self.likelihood.resolved_scale().map_err(|e| e.to_string())? {
            gam_problem::ResolvedLikelihoodScale::FixedGaussian { phi } => {
                let rows = self.weights.iter().filter(|weight| **weight > 0.0).count();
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
        if block_states.is_empty() {
            return Ok((
                DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                    self.designzeroed.clone(),
                )),
                self.offset.clone(),
            ));
        }
        let maps = self.maps(&expect_single_block_state(block_states, "bounded linear family")?.beta)?;
        let mut offset = self.offset.clone();
        for term in &self.bounded_terms {
            offset.scaled_add(maps[term.col_idx][0], &self.design.column(term.col_idx));
        }
        let x = if spec.design.ncols() == self.designzeroed.ncols() {
            self.designzeroed.clone()
        } else {
            return Err(SmoothError::dimension_mismatch(
                "bounded linear family design column mismatch",
            )
            .into());
        };
        Ok((
            DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x)),
            offset,
        ))
    }

    fn block_geometry_is_dynamic(&self) -> bool {
        true
    }

    /// The latent chart is not a basis (#2748).
    ///
    /// `post_update_block_beta` below clamps `theta[term.col_idx]` PER
    /// COORDINATE, and `block_geometry` above refuses any spec whose width is
    /// not `designzeroed.ncols()`. Both statements are about these exact
    /// coordinates, and neither survives `beta -> V' beta`: a rotation mixes a
    /// bounded latent coordinate with an unbounded one, so the clamp would
    /// confine the wrong thing, and it narrows the width the rebuild demands.
    /// The derived default cannot see either hook — this family states its
    /// feasible set through the clamp rather than through
    /// `block_linear_constraints` — so the declaration is explicit here.
    fn block_coefficient_coordinate(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        block_spec: &ParameterBlockSpec,
    ) -> gam_problem::CoefficientCoordinate {
        // This family carries exactly ONE block and both hooks that make its
        // coordinate structural are indexed against that block, so the answer is
        // the same for every question it can be asked. Say so when the question
        // does not describe the block this family holds, rather than answering
        // silently about a coordinate that is not its own: a mismatched index or
        // width IS the desynchronisation this declaration exists to prevent, and
        // `Structural` is the safe answer to it too.
        if block_index != 0 || block_spec.design.ncols() != self.designzeroed.ncols() {
            log::trace!(
                "bounded linear family: coefficient coordinate asked for block {block_index} \
                 at spec width {} ({} block state(s) supplied) while this family carries one \
                 block of width {}; the coordinate is structural either way",
                block_spec.design.ncols(),
                block_states.len(),
                self.designzeroed.ncols(),
            );
        }
        gam_problem::CoefficientCoordinate::Structural
    }

    /// Confine every bounded coefficient's latent coordinate to the range
    /// where [`bounded_latent_injective_limit`] says the interval map is still
    /// invertible.
    ///
    /// Without this the inner solve cannot certify a fit whose constrained
    /// optimum sits ON a box bound. Once `theta` crosses the saturation point
    /// the proposal keeps moving `theta` by order one while `beta`, the
    /// linear predictor, the log-likelihood and the objective are all frozen —
    /// the line search accepts the step (it does not increase the objective),
    /// and the blockwise convergence certificate, which measures the step on
    /// `theta` against `inner_tol*(1 + |theta|_inf)`, never fires. The loop
    /// then spends its whole `inner_max_cycles` budget and the no-smoothing
    /// path returns `InnerSolveNotConverged` with that exit as its terminal
    /// reason (gam#2705 group C: three `bounded()` anchors whose optimum is a
    /// bound — `bounded(x,0,1)` on `y = 2 + 5x`, and two `bounded(x,0,·)`
    /// anchors whose slope binds at the lower bound).
    ///
    /// Clamping changes no fitted quantity: every clipped `theta` maps to the
    /// same `beta` the clamp maps to. What it changes is reachability of the
    /// fixed point — the next proposal is clipped to the same coordinate, the
    /// accepted step is exactly zero, and the loop certifies at the boundary
    /// optimum instead of grinding.
    fn post_update_block_beta(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        block_spec: &ParameterBlockSpec,
        beta: Array1<f64>,
    ) -> Result<Array1<f64>, String> {
        expect_block_idx_zero(
            block_index,
            "bounded linear family",
            " for post-update beta",
        )?;
        // A clamp is only meaningful on coefficients that really are this
        // block's, under this block's spec — so the proposal has to agree with
        // both the spec's width and the width of the state it is replacing.
        let current = expect_single_block_state(block_states, "bounded linear family")?;
        if beta.len() != block_spec.design.ncols() || beta.len() != current.beta.len() {
            return Err(SmoothError::dimension_mismatch(format!(
                "bounded linear family post-update beta width mismatch: got {}, expected {} \
                 (spec) / {} (current state)",
                beta.len(),
                block_spec.design.ncols(),
                current.beta.len()
            ))
            .into());
        }
        let mut clamped = beta;
        for term in &self.bounded_terms {
            // The domain bounds the logit coordinate `t + c`, not `t` itself, so
            // the centre is added before the projection and removed after it.
            // A coordinate already inside the domain is left ALONE: forming
            // `(t + c) − c` rounds twice, so the former unconditional round trip
            // displaced every unsaturated coefficient by up to `2u·|t + c|` on
            // every post-update, a move no step had proposed.
            let logit = clamped[term.col_idx] + term.latent_center;
            let representative = bounded_latent_representative(logit);
            if representative != logit {
                clamped[term.col_idx] = representative - term.latent_center;
            }
        }
        Ok(clamped)
    }
}

/// Where the `ln φ` of a bounded Gaussian fit is searched. `None` when the response is constant up
/// to rounding, so that there is no dispersion to choose.
///
/// The model at its priors' centres, with the best intercept, pays for no prior and no penalty. So
/// whatever `φ` is, the chosen coefficients leave at most the residual `rss` of that model. The
/// criterion is stationary near `φ = RSS/(n − edf)`, which is at most `rss/(n − p)`. The lower
/// bound is the rounding of the response, where the fit is exact.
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
) -> Result<Option<gam_problem::custom_family::OuterParameterDomain>, String> {
    let mut residual = &y - &offset;
    for term in terms {
        let centre = match bounded_prior_shapes(&term.prior)? {
            Some((a, b)) => (a / b).ln(),
            None => term.logit(0.0),
        };
        let [beta, ..] = bounded_map(centre, term.min, term.max);
        residual.scaled_add(-beta, &design.column(term.col_idx));
    }
    let rows = weights.iter().filter(|weight| **weight > 0.0).count() as f64;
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

/// `S_lambda = sum_k lambda_k S_k` over the bounded fit's penalties, as a dense
/// `p x p` matrix.
fn bounded_penalty_sum(penalties: &[PenaltySpec], lambdas: &Array1<f64>, p: usize) -> Array2<f64> {
    let mut s_lambda = Array2::<f64>::zeros((p, p));
    for (penalty, &lambda) in penalties.iter().zip(lambdas.iter()) {
        match penalty {
            PenaltySpec::Block {
                local, col_range, ..
            } => {
                s_lambda
                    .slice_mut(ndarray::s![col_range.clone(), col_range.clone()])
                    .scaled_add(lambda, local);
            }
            PenaltySpec::Dense(m) => {
                s_lambda.scaled_add(lambda, m);
            }
        }
    }
    s_lambda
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
    penalties: &[PenaltySpec],
    lambdas: &Array1<f64>,
    precision: &Array2<f64>,
) -> Result<gam_solve::estimate::EdfBundle, EstimationError> {
    use gam_solve::estimate::reml::reml_outer_engine::penalty_matrix_root;
    if penalties.len() != lambdas.len() {
        crate::bail_invalid_estim!(
            "bounded EDF penalty/lambda mismatch: {} penalties vs {} lambdas",
            penalties.len(),
            lambdas.len()
        );
    }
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
    for (k, (penalty, &lambda)) in penalties.iter().zip(lambdas).enumerate() {
        if !(lambda.is_finite() && lambda >= 0.0) {
            crate::bail_invalid_estim!(
                "bounded EDF smoothing strength at block {k} must be finite and non-negative, got {lambda}"
            );
        }
        let (start, matrix) = match penalty {
            PenaltySpec::Block {
                local, col_range, ..
            } => (col_range.start, local),
            PenaltySpec::Dense(matrix) => (0, matrix),
        };
        let root = penalty_matrix_root(matrix).map_err(invalid)?;
        let (trace, band) = if root.nrows() == 0 {
            (0.0, 0.0)
        } else {
            let mut rhs = Array2::<f64>::zeros((p, root.nrows()));
            rhs.slice_mut(ndarray::s![start..start + root.ncols(), ..])
                .assign(&root.t());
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
            (matrix * lambda).view(),
            start,
            gam_runtime::resource::MemoryGovernor::global(),
        )?);
    }
    // The directions no penalty holds are a property of the penalties, whatever their strengths.
    let joint = bounded_penalty_sum(penalties, &Array1::ones(penalties.len()), p);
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

/// Certified, unperturbed posterior-precision inverse for a bounded fit.
/// A reported covariance exists only at a strict posterior maximum, hence the
/// precision must be SPD. Singular and indefinite modes are refused; projecting
/// them into a pseudo-covariance would silently report zero uncertainty in an
/// unidentified direction.
/// `σ̂ = sqrt(deviance / residual_dof)` for a profiled-Gaussian scale, with the
/// residual degrees of freedom certified rather than floored.
///
/// `residual_dof = n − edf` is the information left over once the fit has spent
/// its effective parameters. At `n − edf ≤ 0` the fit has at least as many
/// effective parameters as observations and there is no residual information to
/// estimate a scale from: the quantity does not exist, and saying so is the only
/// honest answer.
///
/// Flooring the denominator returns a number anyway — and because a floor only
/// ever *raises* the denominator, that number is biased **low**. Every standard
/// error, Wald statistic and interval width computed from it is then too narrow,
/// which is the direction nothing downstream can detect: a too-wide interval is
/// visibly useless, a too-narrow one just looks confident.
fn certified_profiled_gaussian_scale(
    deviance: f64,
    residual_dof: f64,
    label: &str,
) -> Result<f64, EstimationError> {
    if !(residual_dof.is_finite() && residual_dof > 0.0) {
        crate::bail_invalid_estim!(
            "{label} residual degrees of freedom must be finite and positive, got {residual_dof}; \
             a fit with no residual information cannot report a scale"
        );
    }
    if !(deviance.is_finite() && deviance >= 0.0) {
        crate::bail_invalid_estim!(
            "{label} deviance must be finite and non-negative, got {deviance}"
        );
    }
    let variance = deviance / residual_dof;
    if !variance.is_finite() {
        crate::bail_invalid_estim!(
            "{label} residual variance is not representable: {deviance}/{residual_dof}"
        );
    }
    Ok(variance.sqrt())
}

fn certified_bounded_posterior_covariance(
    precision: &Array2<f64>,
    label: &'static str,
) -> Result<Array2<f64>, EstimationError> {
    // Every bounded precision is `hessian_along` (mirrored) plus diagonal
    // prior and bounded-curvature terms, scaled by φ, plus declared penalties
    // (exact-symmetry contract), and pushed through diagonal Jacobian scalings
    // that divide row `i` and column `i` in the same step, so both triangles
    // see the same rounding sequence. The user-scale precision additionally
    // passes the conditioning congruence, which is symmetrized where it is
    // formed. Each is mirrored (#4350).
    gam_linalg::utils::certified_spd_inverse(
        precision,
        gam_linalg::roundoff::SymmetricAssembly::Mirrored,
        label,
    )
    .map_err(|error| {
        EstimationError::InvalidInput(format!(
            "bounded posterior covariance requires an exact SPD precision: {error}"
        ))
    })
}

fn transform_bounded_latent_precision_to_user_internal(
    latent_precision: &Array2<f64>,
    jac_diag: &Array1<f64>,
) -> Result<Array2<f64>, EstimationError> {
    let p = latent_precision.nrows();
    if latent_precision.ncols() != p || jac_diag.len() != p {
        crate::bail_invalid_estim!(
            "bounded precision transform dimension mismatch: precision is {}x{}, jacobian has {} entries",
            latent_precision.nrows(),
            latent_precision.ncols(),
            jac_diag.len()
        );
    }
    let mut out = latent_precision.clone();
    for i in 0..p {
        let scale = jac_diag[i];
        if !scale.is_finite() || scale <= 0.0 {
            crate::bail_invalid_estim!(
                "bounded precision transform requires a positive finite coefficient jacobian; column {i} has {scale}"
            );
        }
        if scale != 1.0 {
            out.row_mut(i).mapv_inplace(|v| v / scale);
            out.column_mut(i).mapv_inplace(|v| v / scale);
        }
    }
    Ok(out)
}

/// `M·J·C·J·Mᵀ` of a latent coefficient-space bilinear form, with `J = diag(dβ/dθ)`
/// the bounded transform's Jacobian and `M` the conditioning back-transform: the
/// congruence that takes the latent conditional covariance to user scale (#2903).
fn bounded_latent_bilinear_to_user(
    latent: &Array2<f64>,
    jac_diag: &Array1<f64>,
    conditioning: &gam_solve::estimate::ParametricColumnConditioning,
) -> Result<Array2<f64>, EstimationError> {
    let p = latent.nrows();
    if latent.ncols() != p || jac_diag.len() != p {
        crate::bail_invalid_estim!(
            "bounded bilinear transform dimension mismatch: form is {}x{}, jacobian has {} entries",
            latent.nrows(),
            latent.ncols(),
            jac_diag.len()
        );
    }
    let mut scaled = latent.clone();
    for i in 0..p {
        let scale = jac_diag[i];
        scaled.row_mut(i).mapv_inplace(|value| value * scale);
        scaled.column_mut(i).mapv_inplace(|value| value * scale);
    }
    Ok(conditioning.backtransform_covariance(&scaled))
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
    let is_bounded = |linear: &LinearTermSpec| {
        matches!(linear.coefficient_geometry, LinearCoefficientGeometry::Bounded { .. })
    };
    // The intercept takes up the means of the centred columns. Without one, a bounded column of
    // ones would be taken for it, and its bounds hold for its own coefficient only.
    let has_intercept = !design.intercept_range.is_empty();
    let linear_columns = spec
        .linear_terms
        .iter()
        .zip(design.intercept_range.end..)
        .filter(|(linear, _)| !linear.double_penalty && (has_intercept || !is_bounded(linear)))
        .map(|(_, column)| column);
    let unpenalized: Vec<usize> = design.intercept_range.clone().chain(linear_columns).collect();
    let conditioning = gam_solve::estimate::ParametricColumnConditioning::from_column_indices(
        &design.design,
        &unpenalized,
    );
    let fit_design = conditioning.transform_matrix_columnswith_a(&design.design.to_dense_arc());
    // The only penalty on one of these columns is the ridge of a bounded coefficient, which acts
    // on its logit. So no penalty changes with the columns.
    let fit_penalties: Vec<PenaltySpec> =
        design.penalties.iter().cloned().map(PenaltySpec::from_blockwise).collect();
    if design.linear_constraints.is_some() {
        crate::bail_invalid_estim!(
            "bounded() terms are not yet compatible with explicit linear constraints"
        );
    }
    let mut bounded_terms = Vec::<BoundedLinearTermMeta>::new();
    for (j, term) in spec.linear_terms.iter().enumerate() {
        if term.double_penalty && is_bounded(term) {
            crate::bail_invalid_estim!(
                "bounded linear term '{}' cannot also use double_penalty",
                term.name
            );
        }
        if let LinearCoefficientGeometry::Bounded { min, max, prior } =
            term.coefficient_geometry.clone()
        {
            let col_idx = design.intercept_range.end + j;
            let scale = conditioning.scale_of(col_idx);
            let (min_internal, max_internal) = (min * scale, max * scale);
            let latent_center = match prior {
                BoundedCoefficientPriorSpec::Shrinkage => {
                    bounded_shrinkage_latent_center(min_internal, max_internal)
                }
                BoundedCoefficientPriorSpec::Beta { .. } => 0.0,
            };
            bounded_terms.push(BoundedLinearTermMeta {
                col_idx,
                min: min_internal,
                max: max_internal,
                prior,
                latent_center,
            });
        }
    }
    if bounded_terms.is_empty() {
        crate::bail_invalid_estim!("internal bounded fit path called with no bounded terms");
    }

    let mut designzeroed = fit_design.clone();
    let mut initial_beta = Array1::<f64>::zeros(fit_design.ncols());
    for term in &bounded_terms {
        designzeroed.column_mut(term.col_idx).fill(0.0);
        initial_beta[term.col_idx] = 0.0;
    }

    // A start that is not finite is not known, and the search places it as in a first fit.
    let placed = |&start: &f64| if start.is_finite() { start } else { 0.0 };
    let initial_log_lambdas = heuristic_log_lambdas
        .map(|starts| starts.iter().map(placed).collect())
        .unwrap_or_else(|| Array1::zeros(fit_penalties.len()));
    if initial_log_lambdas.len() != fit_penalties.len() {
        crate::bail_invalid_estim!(
            "heuristic log-lambda length mismatch for bounded model: got {}, expected {}",
            initial_log_lambdas.len(),
            fit_penalties.len()
        );
    }

    let family = gam_solve::estimate::with_link_state(family, options)?;
    let glm_likelihood = gam_problem::GlmLikelihoodSpec::canonical(family);
    let resolved_likelihood_scale = glm_likelihood
        .resolved_scale()
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    // The dispersion weighs the data against the priors and the penalties, so it is chosen with
    // the strengths, on one criterion. At a dispersion of 1 the choice of λ would change with the
    // units of y.
    let log_dispersion = match resolved_likelihood_scale {
        // The interval of the dispersion is measured on the residuals of an identity link.
        gam_problem::ResolvedLikelihoodScale::ProfiledGaussian
            if !matches!(
                glm_likelihood.spec.link,
                InverseLink::Standard(StandardLink::Identity)
            ) =>
        {
            crate::bail_invalid_estim!(
                "a Gaussian fit with bounded() terms needs the identity link, got {}",
                glm_likelihood.spec.link.link_function().name()
            );
        }
        gam_problem::ResolvedLikelihoodScale::ProfiledGaussian => bounded_log_dispersion_domain(
            y,
            weights,
            offset,
            &fit_design,
            design.intercept_range.clone(),
            &bounded_terms,
        )
        .map_err(EstimationError::InvalidInput)?,
        _ => None,
    };
    // The heuristic strengths are those of a unit dispersion.
    let initial_log_lambdas = match &log_dispersion {
        Some(domain) => initial_log_lambdas - domain.start[0],
        None => initial_log_lambdas,
    };
    let family_adapter = BoundedLinearFamily {
        likelihood: glm_likelihood.clone(),
        y: y.to_owned(),
        weights: weights.to_owned(),
        design: fit_design.clone(),
        designzeroed: designzeroed.clone(),
        offset: offset.to_owned(),
        bounded_terms: bounded_terms.clone(),
        jeffreys_armed: true,
        log_dispersion,
    };
    let blockspec =
        |initial_log_lambdas: Array1<f64>, initial_beta: Array1<f64>| ParameterBlockSpec {
            name: "eta".to_string(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                designzeroed.clone(),
            )),
            offset: offset.to_owned(),
            penalties: fit_penalties
                .iter()
                .map(|spec| spec.to_penalty_matrix(design.design.ncols()))
                .collect(),
            nullspace_dims: design.nullspace_dims.clone(),
            initial_log_lambdas,
            initial_beta: Some(initial_beta),
            gauge_priority: 100,
            // Report the true β-dependent Jacobian (bounded columns scaled by
            // dβ/dθ) to the identifiability audit so it does not mistake the
            // deliberately-zeroed placeholder columns for a structural rank
            // deficiency. The inner solve still drives η through the family
            // adapter, so this does not affect the fit geometry.
            jacobian_callback: Some(Arc::new(BoundedEffectiveJacobian {
                design: fit_design.clone(),
                bounded_terms: bounded_terms.clone(),
            })),
            ..ParameterBlockSpec::defaults()
        };
    let fit_options = BlockwiseFitOptions {
        inner_tol: options.tol,
        outer_max_iter: options.max_iter,
        outer_tol: options.tol,
        // The bounded path builds its own user-scale covariance below by
        // inverting the user-scale penalised Hessian (delta-method through
        // the bounded transform's Jacobian + the conditioning map), so it
        // does not consume the inner solver's optional canonical-space
        // `covariance_conditional`. Inverting the reported precision
        // directly guarantees `inv(penalized_hessian) == covariance` and
        // works on every bounded fit — including the common no-smoothing
        // path where the inner solve surfaces no covariance at all (the
        // gam#854 "bounded fit emits no user-scale covariance" symptom).
        // A penalized fit with inference on still requests the latent
        // conditional covariance: it is the `V_cond` through which
        // `fit_custom_family` mints the first-order smoothing correction from
        // the certified outer rho-Hessian, pushed to user scale below (#2903).
        // Nobody reads it of a size that is only compared by its evidence.
        compute_covariance: options.compute_inference
            && !options.evidence_only
            && !fit_penalties.is_empty(),
        ..BlockwiseFitOptions::default()
    };
    let fit = fit_custom_family_arming_on_evidence(
        &family_adapter,
        &[blockspec(initial_log_lambdas, initial_beta)],
        &fit_options,
    )
    .map_err(EstimationError::CustomFamily)?;
    // The last coordinate of the certified point is the dispersion the fit ran at. Its lambdas
    // weigh the penalty against a likelihood scaled by `1/phi`, so `phi * lambda` is the
    // unit-dispersion lambda every quantity below is reported on.
    let p_fit = fit_design.ncols();
    let certified = fit.artifacts.outer_warm_start.as_ref();
    let (fit_phi, fit_adapter) = match (&family_adapter.log_dispersion, certified) {
        (Some(_), Some(point)) => {
            let log_phi = point.theta[point.theta.len() - 1];
            let adapter = gam_problem::custom_family::OuterParameters::at(
                &family_adapter,
                ndarray::aview1(&[log_phi]),
            )
            .map_err(EstimationError::InvalidInput)?;
            (log_phi.exp(), adapter)
        }
        (Some(_), None) => {
            crate::bail_invalid_estim!("the bounded fit searched its dispersion and kept no point")
        }
        (None, _) => (1.0, family_adapter.clone()),
    };
    // The reported strengths are exactly `exp(log_lambdas)`, so the unit-dispersion
    // shift is taken on the log coordinate.
    let log_lambdas = fit.log_lambdas.mapv(|rho| rho + fit_phi.ln());
    let lambdas = Array1::from_vec(
        gam_problem::checked_exp_log_strengths(log_lambdas.iter().copied()).map_err(|error| {
            EstimationError::InvalidInput(format!(
                "bounded unit-dispersion lambda coordinate {} is outside the solver domain: {}",
                error.coordinate, error.value
            ))
        })?,
    );

    let latent_beta = fit.block_states[0].beta.clone();
    // `point` is read at unit dispersion (working weights on the unscaled
    // contract); the precision is the fitted curvature lifted back
    // to unit dispersion, so a bounded prior's log-density keeps the weight the
    // fit gave it.
    let point = family_adapter.point(&latent_beta).map_err(EstimationError::InvalidInput)?;
    let h_fit = fit_adapter
        .point(&latent_beta)
        .map_err(EstimationError::InvalidInput)?
        .hessian_along(&[], &mut Vec::new());
    let beta_user_internal: Array1<f64> = point.maps.iter().map(|map| map[0]).collect();
    let jac_diag: Array1<f64> = point.maps.iter().map(|map| map[1]).collect();
    let beta_user = conditioning.backtransform_beta(&beta_user_internal);
    let s_lambda_internal = bounded_penalty_sum(&fit_penalties, &lambdas, p_fit);
    let mut latent_precision = h_fit * fit_phi;
    latent_precision += &s_lambda_internal;
    let user_precision_internal =
        transform_bounded_latent_precision_to_user_internal(&latent_precision, &jac_diag)?;
    // The conditioning congruence `M⁻ᵀ·H·M⁻¹` folds the intercept row and
    // column in along different orders on the two triangles; it is symmetric
    // in exact arithmetic, so it is mirrored where formed (#4350).
    let mut penalized_hessian =
        conditioning.backtransform_penalized_hessian(&user_precision_internal);
    gam_linalg::matrix::symmetrize_in_place(&mut penalized_hessian);

    // User-scale posterior covariance via the delta method. The reported
    // geometry precision `penalized_hessian` is the user-scale penalized
    // Hessian `H_user = C⁻ᵀ J⁻¹ (H_latent + S_λ) J⁻¹ C⁻¹` (latent precision
    // pushed through the bounded transform's Jacobian `J = diag(dβ_user/dθ)`
    // and the conditioning map `C`). Its exact inverse `H_user⁻¹` is the
    // delta-method pushforward of the latent posterior precision-inverse
    // `(H_latent + S_λ)⁻¹` — but on the UNSCALED (unit-dispersion) scale. For a
    // free-dispersion family (profiled Gaussian) the reported coefficient
    // covariance is `Vb = φ̂ · H_user⁻¹` with `φ̂ = σ̂²`, so the unscaled inverse
    // below is multiplied by the dispersion scale `cov_scale` once `σ̂²` is
    // known (after the EDF, which sets the residual d.f.). For fixed-scale
    // families (Binomial, `φ ≡ 1`) `cov_scale == 1` and `Vb = H_user⁻¹`
    // unchanged. Skipping this scale was gam#1514: an interior, well-identified
    // Gaussian bounded slope reported an SE ≈ 1/√Σ(xᵢ−x̄)² instead of
    // σ̂/√Σ(xᵢ−x̄)², i.e. ~`1/σ̂` (≈20×) too wide.
    //
    // Inverting the same matrix the geometry reports keeps
    // `inv(penalized_hessian) == cov_scale⁻¹ · covariance` and removes the
    // dependency on the inner solver's optional, canonical-space
    // `covariance_conditional` (which is `None` whenever the bounded blockspec
    // carries no smoothing parameters — the no-rho fit path — leaving a bounded
    // fit with a populated precision but no user-scale covariance, the gam#854
    // symptom). The latent precision is SPD at a strict posterior maximum; on a
    // singular or indefinite boundary Hessian no finite posterior covariance
    // exists, so inference is refused rather than projected onto a
    // pseudo-covariance.
    let beta_covariance_unscaled = if options.compute_inference {
        Some(certified_bounded_posterior_covariance(
            &penalized_hessian,
            "bounded user-scale posterior precision",
        )?)
    } else {
        None
    };
    // EDF `p − Σ_k λ_k tr(H_latent⁻¹ S_k)` is computed in the *latent*
    // (untransformed) coordinate system the penalties `fit_penalties` live in,
    // so it reads the latent precision `H_latent + S_λ` that produced the
    // reported user precision. The EDF sets the residual variance of a fit that
    // searched no dispersion, so it is formed whether or not the covariance is
    // asked for.
    let gam_solve::estimate::EdfBundle {
        edf_total,
        edf_by_block,
        penalty_block_trace,
        rank_bound: edf_rank_bound,
    } = exact_bounded_edf(&fit_penalties, &lambdas, &latent_precision)?;
    // The penalty the fit minimised, in the coordinates it acts on: user-scale
    // penalties are conditioned into `s_lambda_internal`, which leaves their
    // quadratic form unchanged, and a latent shrinkage ridge reads the latent
    // coordinate it is centred on.
    let penalty_term = latent_beta.dot(&s_lambda_internal.dot(&latent_beta));
    let deviance = gam_solve::pirls::calculate_deviance_from_eta(
        y,
        &point.eta,
        &glm_likelihood,
        &glm_likelihood.spec.link,
        weights,
    )?;

    // Dispersion. The bounded fit's working weight is scale-free for a profiled
    // Gaussian (`W = priorweights`), so the unscaled penalized Hessian carries
    // unit implicit dispersion and the reported coefficient covariance must be
    // restored to `Vb = σ̂²·H_user⁻¹` with the REML residual variance
    // `σ̂² = RSS/(n − edf_total)` — identical to the ordinary GAM path
    // (`solver/estimate/optimizer.rs`). Fixed-scale families (Binomial here,
    // `φ ≡ 1`) keep their full Fisher information in `W`, so `cov_scale == 1`
    // and the covariance is `H_user⁻¹` unscaled. The single source of truth for
    // the per-family scale is `GlmLikelihoodSpec::coefficient_covariance_scale`
    // / `dispersion_from_likelihood`, reused verbatim so the bounded path can
    // never drift from the standard contract (gam#1514).
    let profiled_gaussian_standard_deviation = if fit_adapter.log_dispersion.is_some() {
        Some(fit_phi.sqrt())
    } else if matches!(
        resolved_likelihood_scale,
        gam_problem::ResolvedLikelihoodScale::ProfiledGaussian
    ) {
        // A row of weight zero says nothing about the scale, so it doesn't count.
        let rows = weights.iter().filter(|weight| **weight > 0.0).count() as f64;
        Some(certified_profiled_gaussian_scale(
            deviance,
            rows - edf_total,
            "bounded Gaussian",
        )?)
    } else {
        None
    };
    let dispersion = gam_solve::estimate::dispersion_from_likelihood(
        &glm_likelihood,
        profiled_gaussian_standard_deviation,
    )?;
    let standard_deviation = dispersion.phi().sqrt();
    let (log_likelihood, log_likelihood_normalization) = gam_solve::pirls::fitted_log_likelihood(
        y,
        point.eta.view(),
        &glm_likelihood,
        standard_deviation,
        weights,
    )?;
    let fitted_link = gam_solve::estimate::FittedLinkState::from(glm_likelihood.spec.link.clone());
    let cov_scale = glm_likelihood
        .coefficient_covariance_scale(dispersion.phi())
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    // Apply the dispersion scale to the unscaled inverse, producing the reported
    // `Vb = cov_scale · H_user⁻¹` and its diagonal standard errors. The stored
    // `penalized_hessian` stays UNSCALED (`H_user`) per the dispersion-ownership
    // contract in `inference::dispersion_cov`; the sampler re-applies `√cov_scale`
    // when it reconstructs the latent posterior (see `sample_standard_bounded`).
    let beta_covariance = beta_covariance_unscaled.map(|mut cov| {
        if cov_scale != 1.0 {
            cov.mapv_inplace(|v| v * cov_scale);
        }
        cov
    });
    if let Some(covariance) = beta_covariance.as_ref()
        && covariance.iter().any(|value| !value.is_finite())
    {
        return Err(EstimationError::InvalidInput(
            "bounded coefficient covariance scaling produced a non-finite value".to_string(),
        ));
    }
    // The published standard errors derive from this matrix (#2955); judging its
    // diagonal here names this lane in the refusal.
    beta_covariance
        .as_ref()
        .map(gam_problem::se_from_covariance)
        .transpose()
        .map_err(|err| {
            EstimationError::InvalidInput(format!(
                "bounded coefficient covariance cannot produce standard errors: {err}"
            ))
        })?;
    // #2903: with lambda selected, `fit_custom_family` minted the correction `C` on the
    // latent coefficients from the certified outer rho-Hessian, and the first-order one
    // beside it. The user coefficients are `M·b(θ)`, so both reach user scale through the
    // conditional covariance's own congruence. They carry no dispersion factor: the latent
    // fit ran at the dispersion. A fit that selects no lambda has `Vp = Vb` exactly; a
    // penalized fit whose correction was refused keeps the typed absence.
    let to_user = |latent: Option<&Array2<f64>>| {
        latent
            .map(|latent| bounded_latent_bilinear_to_user(latent, &jac_diag, &conditioning))
            .transpose()
    };
    let smoothing_correction = to_user(fit.smoothing_correction())?;
    let smoothing_correction_first_order = to_user(
        fit.inference
            .as_ref()
            .and_then(|inference| inference.smoothing_correction_first_order.as_ref()),
    )?;
    let covariance_corrected = match (smoothing_correction.as_ref(), beta_covariance.as_ref()) {
        (Some(correction), Some(v_cond)) => Some(v_cond + correction),
        (None, Some(v_cond)) if fit_penalties.is_empty() => Some(v_cond.clone()),
        _ => None,
    };
    // The latent fit's typed reason carries through the user-scale lift unchanged (#2677).
    let smoothing_correction_absence = if covariance_corrected.is_none() {
        fit.smoothing_correction_absence().cloned()
    } else {
        None
    };
    covariance_corrected
        .as_ref()
        .map(gam_problem::se_from_covariance)
        .transpose()
        .map_err(|err| {
            EstimationError::InvalidInput(format!(
                "bounded corrected coefficient covariance cannot produce standard errors: {err}"
            ))
        })?;

    let geometry = Some(gam_solve::estimate::FitGeometry {
        coefficient_gauge: gam_problem::gauge::Gauge::identity(&[beta_user.len()]),
        penalized_hessian: penalized_hessian.clone().into(),
        constrained_posterior: None,
        working: Some(gam_solve::estimate::WorkingGeometry {
            weights: point.rows.expected,
            response: point.rows.response,
        }),
    });
    let max_abs_eta = point.eta.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    Ok(FittedTermCollection {
        fit: {
            let inf = FitInference {
                edf_by_block,
                penalty_block_trace,
                edf_rank_bound,
                edf_total,
                smoothing_correction,
                smoothing_correction_method: fit.smoothing_correction_method(),
                smoothing_correction_first_order,
                smoothing_correction_absence,
                // Boundary adapter: `penalized_hessian` storage is now
                // `UnscaledPrecision`.
                penalized_hessian: penalized_hessian.clone().into(),
                dispersion,
                factorized_standard_errors: None,
                smoothing_correction_factorized: None,
                beta_covariance_frequentist: None,
                coefficient_influence: None,
                weighted_gram: None,
                identified_subspace: None,
            };
            let covariance_conditional = beta_covariance;
            // Sealed `UnifiedFitResult`: existence certifies inner+outer
            // convergence (see `try_from_parts`), so the status is Converged.
            let pirls_status_val = gam_solve::pirls::PirlsStatus::Converged;
            let fit_objective = fit.penalized_objective();
            UnifiedFitResult::try_from_parts(UnifiedFitResultParts {
                blocks: vec![gam_solve::estimate::FittedBlock {
                    beta: beta_user.clone(),
                    role: gam_problem::BlockRole::Mean,
                    edf: edf_total,
                    lambdas: lambdas.clone(),
                }],
                training_sample_size: gam_solve::model_types::weighted_row_count(weights),
                training_response_fingerprint: Some(
                    gam_solve::model_types::training_response_fingerprint(&[y, weights]),
                ),
                log_lambdas,
                lambdas,
                likelihood_scale: glm_likelihood.scale,
                likelihood_family: Some(glm_likelihood.spec),
                log_likelihood_normalization,
                log_likelihood,
                deviance,
                reml_score: fit_objective,
                stable_penalty_term: penalty_term,
                penalized_objective: fit_objective,
                outer_iterations: fit.outer_iterations,
                // Sealed result ⇒ outer convergence was certified at assembly.
                outer_converged: true,
                outer_gradient_norm: fit.outer_gradient_norm,
                standard_deviation,
                covariance_conditional,
                covariance_corrected,
                inference: Some(inf),
                fitted_link,
                geometry,
                block_states: Vec::new(),
                pirls_status: pirls_status_val,
                max_abs_eta,
                constraint_kkt: None,
                artifacts: gam_solve::estimate::FitArtifacts {
                    pirls: None,
                    // Assembly accepts selected smoothing only with the outer
                    // search's stationarity certificate, which the custom-family
                    // fit already carries; it is threaded through, not dropped.
                    criterion_certificate: fit.artifacts.criterion_certificate.clone(),
                    coefficient_mode_selection: fit.artifacts.coefficient_mode_selection.clone(),
                    ..Default::default()
                },
                inner_cycles: 0,
            })?
        },
        design: design.clone(),
    })
}

#[cfg(test)]
mod bounded_covariance_tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn bounded_covariance_requires_a_certified_strict_spd_precision() {
        let covariance = certified_bounded_posterior_covariance(
            &array![[4.0, 1.0], [1.0, 3.0]],
            "bounded covariance regression",
        )
        .expect("strict SPD precision");
        assert!((covariance[[0, 0]] - 3.0 / 11.0).abs() < 1e-14);
        assert!((covariance[[0, 1]] + 1.0 / 11.0).abs() < 1e-14);
        assert!((covariance[[1, 1]] - 4.0 / 11.0).abs() < 1e-14);

        for invalid in [
            array![[1.0, 1.0], [1.0, 1.0]],
            array![[1.0, 2.0], [2.0, 1.0]],
        ] {
            assert!(
                certified_bounded_posterior_covariance(
                    &invalid,
                    "invalid bounded covariance regression"
                )
                .is_err(),
                "singular/indefinite precision must not become a pseudo-covariance"
            );
        }
    }
}
