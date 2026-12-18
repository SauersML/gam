//! The posterior of a fit whose coefficients carry an inequality cone, as a rule over coefficient
//! vectors.
//!
//! The ambient Gaussian `N(β_unc, Σ)` truncated to the cone `Aβ ≥ b` factorizes exactly. Write
//! `u = Aβ − b` for the retained constraint-normal coordinates and `G = ΣAᵀW⁻¹` for the lift the
//! fit's correction stores. Then
//!
//! ```text
//! β = β_unc + G(u − E_untrunc[u]) + ε,   ε ~ N(0, Σ_res),  Σ_res = Σ − GWGᵀ,
//! ```
//!
//! with `ε` Gaussian and independent of `u`: conditioning a Gaussian on `Aβ` leaves a Gaussian
//! whatever the truncation then does to `Aβ`. `AΣ_resAᵀ = W − W = 0`, so the tangent moves no
//! constraint normal and every node lies in the cone.
//!
//! The normal that carries the truncated law's first two moments is no substitute. It puts mass on
//! coefficient vectors the fit excluded, and a functional's law under it has the wrong shape, which
//! no node count repairs (gam#2679). [`crate::coefficient_law::CoefficientLaw`] integrates the rule
//! and certifies it on the spread of its replicate lattices.

use super::*;
use crate::coefficient_law::CutGaussian;
use gam_solve::constrained_posterior::{
    CoefficientBounds, ConstrainedPosteriorCorrection, ConstrainedPosteriorGeometry,
    ConstrainedPosteriorJointRule,
};

/// Slack allowed when checking the stored removed variance against the
/// constraint-normal variance reconstructed here.
///
/// The removed variance comes from the `1e-3`-relative orthant cubature and the
/// other is rebuilt from the ambient covariance, so they can disagree
/// by that much without anything being wrong. This is a frame/scale guard, not
/// a precision claim: a covariance that arrived on the wrong scale misses by a
/// FACTOR, not by a part in a thousand.
const ORTHANT_REMOVED_VARIANCE_SLACK: f64 = 1e-2;

/// The truncated law in the raw (reported) coefficient frame, as a rule over whole coefficient
/// vectors: every node maps to `β = β_unc + TG(u − E_untrunc[u]) + L_res z`, with `L_res` a factor
/// of `Σ_res` and `z` the node's tangent coordinates.
pub(crate) struct TruncatedCoefficientDraws {
    /// `β_unc`, the centre of the ambient Gaussian. The reported coefficient vector is `E_π[β]`.
    center: Array1<f64>,
    /// `Σ`, the covariance of the ambient Gaussian.
    ambient: Array2<f64>,
    /// `T G`, the raw displacement per unit of `u − E_untrunc[u]`.
    lift: Array2<f64>,
    /// `E_untrunc[u] = Aβ_unc − b` on the retained rows.
    normal_center: Array1<f64>,
    /// Joint rule over `(u, z)`.
    rule: ConstrainedPosteriorJointRule,
    /// `L_res` with `L_res L_resᵀ = Σ_res`, raw × rank.
    residual_factor: Array2<f64>,
    cone: FitCone,
}

/// The fit's WHOLE cone in raw coordinates, `rows·β ≥ bounds`: every
/// constraint row, in a rule or not (gam#3575).
pub(crate) struct FitCone {
    rows: LinearInequalityConstraints,
    bounds: CoefficientBounds,
}

impl FitCone {
    pub(crate) fn new(rows: LinearInequalityConstraints) -> Self {
        Self { bounds: CoefficientBounds::of(&rows), rows }
    }

    pub(crate) fn of(fit: &UnifiedFitResult) -> Result<Self, String> {
        raw_cone(fit).map(Self::new)
    }

    pub(crate) fn rows(&self) -> &LinearInequalityConstraints {
        &self.rows
    }

    /// `coefficients` if they lie in the cone, with those on their bound exactly there.
    pub(crate) fn admit(&self, mut coefficients: Array1<f64>) -> Option<Array1<f64>> {
        self.contains(&coefficients).then(|| {
            self.bounds.hold(&mut coefficients);
            coefficients
        })
    }

    /// Whether a raw coefficient vector is on the right side of every constraint row. Formed as
    /// `a·β − b`, a slack carries the rounding of that dot product, `γ_(p+1)·(Σ|a_j β_j| + |b|)`,
    /// so one inside that band is a vector on the wall, which the cone contains.
    fn contains(&self, coefficients: &Array1<f64>) -> bool {
        let growth = gam_linalg::roundoff::accumulation_growth(coefficients.len() + 1);
        self.rows.a.outer_iter().zip(&self.rows.b).all(|(row, &bound)| {
            let sizes = row.iter().zip(coefficients).map(|(a, beta)| (a * beta).abs());
            let magnitude = sizes.sum::<f64>() + bound.abs();
            row.dot(coefficients) - bound >= -growth * magnitude
        })
    }
}

impl TruncatedCoefficientDraws {
    /// The ambient Gaussian and the cone that cuts it, in raw coordinates.
    pub(crate) fn cut_gaussian(&self) -> CutGaussian<'_> {
        CutGaussian {
            center: &self.center,
            covariance: &self.ambient,
            constraints: self.cone.rows(),
        }
    }

    /// The joint rule the draws are served on.
    pub(crate) fn rule(&self) -> &ConstrainedPosteriorJointRule {
        &self.rule
    }

    /// Whether a raw coefficient vector lies in the fit's cone, on every
    /// constraint row (gam#3575).
    ///
    /// The rule's nodes are feasible on the retained rows and their walls by
    /// construction. A row out of the law's reach constrains nothing in the rule,
    /// and neither does the spread that a nearly dependent row keeps beside the
    /// retained ones, so a node can cross them. The law is `N(β_unc, Σ)` restricted to the whole
    /// cone: its density at such a node is zero. The rule's nodes are a rule
    /// for the law restricted to the rows it has, a superset of the cone, so
    /// weighting each node by this indicator and normalizing by the kept weight
    /// is exactly the restriction to the whole cone.
    pub(crate) fn inside_cone(&self, coefficients: &Array1<f64>) -> bool {
        self.cone.contains(coefficients)
    }

    /// The raw coefficient vector at one node of [`Self::rule`].
    pub(crate) fn coefficients(
        &self,
        normal_coordinates: &Array1<f64>,
        tangent: &[f64],
    ) -> Result<Array1<f64>, String> {
        if normal_coordinates.len() != self.normal_center.len()
            || tangent.len() != self.residual_factor.ncols()
        {
            return Err(format!(
                "truncated coefficient draw: node has {} constraint-normal and {} tangent \
                 coordinates, the law has {} and {}",
                normal_coordinates.len(),
                tangent.len(),
                self.normal_center.len(),
                self.residual_factor.ncols()
            ));
        }
        let displacement = normal_coordinates - &self.normal_center;
        let mut coefficients = &self.center
            + &self.lift.dot(&displacement)
            + &self
                .residual_factor
                .dot(&ArrayView1::from(tangent));
        // A wall that this node may be across stays with [`Self::inside_cone`].
        if self.inside_cone(&coefficients) {
            self.cone.bounds.hold(&mut coefficients);
        }
        Ok(coefficients)
    }
}

/// [`TruncatedCoefficientDraws`] of a law of `fit` that is given by its ambient covariance and its
/// constrained posterior, both in the active frame
/// ([`UnifiedFitResult::constrained_law`]). `None` when it retains no constraint row, so that the
/// ambient Gaussian is the law.
pub(crate) fn build_law_coefficient_draws(
    fit: &UnifiedFitResult,
    ambient: &Array2<f64>,
    law: &ConstrainedPosteriorGeometry,
) -> Result<Option<TruncatedCoefficientDraws>, String> {
    let Some(correction) = law.correction()? else {
        return Ok(None);
    };
    let geometry = fit
        .geometry
        .as_ref()
        .ok_or_else(|| "truncated coefficient law: the fit carries no geometry".to_string())?;
    let transform = &geometry.coefficient_gauge.t_full;
    let frame = ConeFrame::new(geometry, law, transform.nrows())?;
    let lift = frame.lift(correction)?;
    let raw_ambient = transform.dot(ambient).dot(&transform.t());
    frame
        .pieces(law, correction, lift, raw_ambient)?
        .into_draws(fit)
        .map(Some)
}

/// A covariance factor's columns, which [`factorize_psd_covariance`] returns in
/// ascending variance, in descending variance. A lattice rule is most uniform in
/// its first coordinates, so the directions that carry the most variance take them.
pub(crate) fn leading_first(factor: Array2<f64>) -> Array2<f64> {
    factor.slice(ndarray::s![.., ..;-1]).to_owned()
}

/// The fit's cone `Aβ_a ≥ b` on the active coefficients, carried into the raw
/// coordinates the draws live in. With `β = Tβ_a + s` and `T` of full column
/// rank, `β_a = T⁺(β − s)`, `T⁺ = (TᵀT)⁻¹Tᵀ`, so the raw system is
/// `(AT⁺)β ≥ b + AT⁺s`. A raw vector off the gauge's range has no active
/// preimage, but every draw is `Tβ_a + s` by construction, on which `T⁺` is
/// exact.
fn raw_cone(fit: &UnifiedFitResult) -> Result<LinearInequalityConstraints, String> {
    let geometry = fit
        .geometry
        .as_ref()
        .ok_or_else(|| "truncated coefficient law: the fit carries no geometry".to_string())?;
    let constrained = geometry.constrained_posterior.as_ref().ok_or_else(|| {
        "truncated coefficient law: the fit carries no constrained posterior".to_string()
    })?;
    let gauge = &geometry.coefficient_gauge;
    let frame = ConeFrame::new(geometry, constrained, gauge.t_full.nrows())?;
    let pseudo_inverse = frame.gram_inverse.dot(&gauge.t_full.t());
    let a = constrained.constraints.a.dot(&pseudo_inverse);
    let b = &constrained.constraints.b + &a.dot(&gauge.affine_shift);
    Ok(LinearInequalityConstraints { a, b })
}

/// The truncated law before its residual covariance is factored.
struct TruncatedLawPieces<'a> {
    center: Array1<f64>,
    ambient: Array2<f64>,
    lift: Array2<f64>,
    normal_center: Array1<f64>,
    normal_covariance: Array2<f64>,
    residual_covariance: Array2<f64>,
    correction: &'a ConstrainedPosteriorCorrection,
}

impl TruncatedLawPieces<'_> {
    /// The law as a rule over whole coefficient vectors of `fit`'s cone.
    fn into_draws(self, fit: &UnifiedFitResult) -> Result<TruncatedCoefficientDraws, String> {
        let residual_factor = leading_first(factorize_psd_covariance(
            &self.residual_covariance,
            "truncated residual covariance",
        )?);
        let rule = ConstrainedPosteriorJointRule::of(
            self.correction,
            &self.normal_center,
            &self.normal_covariance,
            residual_factor.ncols(),
        )?;
        // The nodes of the nearest curves have the shape by construction. Many of their rows are
        // exactly zero, where the rounding of a whole coefficient vector must not count as outside.
        let cone = if self.correction.nearest.is_some() {
            let width = self.center.len();
            FitCone::new(LinearInequalityConstraints {
                a: Array2::zeros((0, width)),
                b: Array1::zeros(0),
            })
        } else {
            FitCone::of(fit)?
        };
        Ok(TruncatedCoefficientDraws {
            center: self.center,
            ambient: self.ambient,
            lift: self.lift,
            normal_center: self.normal_center,
            rule,
            residual_factor,
            cone,
        })
    }
}

/// The map between the ACTIVE frame the cone lives in and the RAW frame the
/// reported covariances live in.
struct ConeFrame<'a> {
    transform: &'a Array2<f64>,
    /// `(TᵀT)⁻¹`, exact because the gauge has full column rank.
    gram_inverse: Array2<f64>,
    /// `β_unc` in raw coordinates.
    center: Array1<f64>,
}

impl<'a> ConeFrame<'a> {
    fn new(
        geometry: &'a FitGeometry,
        constrained: &ConstrainedPosteriorGeometry,
        raw_dimension: usize,
    ) -> Result<Self, String> {
        let transform = &geometry.coefficient_gauge.t_full;
        if transform.nrows() != raw_dimension {
            return Err(format!(
                "truncated coefficient law: the coefficient gauge lifts \
                 into {} raw coordinates but the reported covariance is \
                 {raw_dimension}x{raw_dimension}",
                transform.nrows()
            ));
        }
        let active_dimension = transform.ncols();
        let unconstrained_center = constrained.unconstrained_center()?;
        if unconstrained_center.len() != active_dimension {
            return Err(format!(
                "truncated coefficient law: the ambient centre has {} \
                 coordinates but the gauge reduces to {active_dimension}",
                unconstrained_center.len()
            ));
        }
        let center =
            transform.dot(unconstrained_center) + &geometry.coefficient_gauge.affine_shift;

        let gram = transform.t().dot(transform);
        let (eigenvalues, eigenvectors) = gram.eigh(faer::Side::Lower).map_err(|e| {
            format!("survival location-scale gauge Gram eigendecomposition failed: {e}")
        })?;
        let max_eigenvalue = eigenvalues
            .iter()
            .fold(0.0_f64, |acc, &value| acc.max(value.abs()));
        // A Gram eigenvalue inside the eigensolver's rounding band `γ_p·max|λ|`
        // is a rank-deficient gauge direction.
        let floor = gam_linalg::roundoff::accumulation_growth(eigenvalues.len()) * max_eigenvalue;
        if eigenvalues.iter().any(|&value| value <= floor) {
            return Err(format!(
                "truncated coefficient law: the coefficient gauge is \
                 rank deficient (smallest Gram eigenvalue {:.3e} against floor {floor:.3e}), so \
                 the constraint rows have no raw representative",
                eigenvalues
                    .iter()
                    .fold(f64::INFINITY, |acc, &value| acc.min(value))
            ));
        }
        let mut gram_inverse = Array2::<f64>::zeros((active_dimension, active_dimension));
        for (column, &eigenvalue) in eigenvalues.iter().enumerate() {
            let vector = eigenvectors.column(column);
            for i in 0..active_dimension {
                for j in 0..active_dimension {
                    gram_inverse[[i, j]] += vector[i] * vector[j] / eigenvalue;
                }
            }
        }
        Ok(Self {
            transform,
            gram_inverse,
            center,
        })
    }

    /// `TG`, the raw displacement per unit of constraint-normal displacement.
    fn lift(&self, correction: &ConstrainedPosteriorCorrection) -> Result<Array2<f64>, String> {
        if correction.lift.nrows() != self.transform.ncols() {
            return Err(format!(
                "truncated coefficient law: the correction lift has {} \
                 rows but the gauge reduces to {}",
                correction.lift.nrows(),
                self.transform.ncols()
            ));
        }
        Ok(self.transform.dot(&correction.lift))
    }

    /// The law's pieces from its truncation `correction`, the correction's raw
    /// `lift` and the law's raw AMBIENT covariance.
    fn pieces<'c>(
        &self,
        constrained: &ConstrainedPosteriorGeometry,
        correction: &'c ConstrainedPosteriorCorrection,
        lift: Array2<f64>,
        ambient: Array2<f64>,
    ) -> Result<TruncatedLawPieces<'c>, String> {
        let (constraint_rows, bounds) = correction.coordinates(&constrained.constraints)?;
        let normal_center = constraint_rows.dot(constrained.unconstrained_center()?) - bounds;

        // `W = AΣAᵀ` lives in the ACTIVE frame while the covariance we hold is
        // the raw lift of it. `Tᵀ` is surjective onto the active frame (the
        // gauge has full column rank), so every active row `a` has an exact raw
        // representative `c = T(TᵀT)⁻¹a` with `Tᵀc = a`, and then
        // `aᵀΣ_active a = cᵀ(TΣ_activeTᵀ)c`. This is a change of representative,
        // not an approximation.
        let pulled_rows = constraint_rows
            .dot(&self.gram_inverse)
            .dot(&self.transform.t());
        let normal_covariance = pulled_rows.dot(&ambient).dot(&pulled_rows.t());

        // `Σ_res = Σ − GWGᵀ`: the constraint-normal block is removed exactly, so
        // the tangent moves no constraint normal and every point of the rule below
        // is feasible. With `C` the raw rows, `G = ΣCᵀW⁻¹` makes it the congruence
        // `(I − GC)Σ(I − GC)ᵀ`, so with `Σ = FFᵀ` it is the Gram of `F − G(CF)`, and
        // that is how it is formed. The subtraction rounds at the size of `Σ`; where
        // the constraint rows carry nearly all of the variance that is far above
        // `Σ_res` itself, and the block came out indefinite.
        let ambient_factor = factorize_psd_covariance(&ambient, "ambient covariance")?;
        let residual_root = &ambient_factor - &lift.dot(&pulled_rows.dot(&ambient_factor));
        let residual_covariance = symmetrize(&residual_root.dot(&residual_root.t()));

        // `Δ = W − Cov[u]` with both PSD, so `0 ≤ Δ_kk ≤ W_kk`: cutting off takes variance away. The
        // nearest curves can have more than `W_kk`. `Δ` is READ from
        // the correction while `W` is RECONSTRUCTED here from the raw ambient
        // covariance, so this compares two independently-produced numbers. A
        // covariance that reached us on a different scale than the one the
        // correction was built on breaks it immediately, where a ratio-shaped
        // check would cancel the scale and read clean.
        for k in 0..normal_center.len() {
            let removed = correction.removed_normal_variance[[k, k]];
            let total = normal_covariance[[k, k]];
            let slack = ORTHANT_REMOVED_VARIANCE_SLACK * total.abs().max(removed.abs());
            let taken_away = removed >= -slack || correction.nearest.is_some();
            if !(taken_away && removed <= total + slack) {
                return Err(format!(
                    "truncated coefficient law: the removed variance \
                     {removed:.6e} on retained row {k} is not within [0, {total:.6e}], the \
                     constraint-normal variance reconstructed from the reported covariance; the \
                     covariance reaching this rule is not the one the cone correction was built \
                     against"
                ));
            }
        }

        Ok(TruncatedLawPieces {
            center: self.center.clone(),
            ambient,
            lift,
            normal_center,
            normal_covariance,
            residual_covariance,
            correction,
        })
    }
}

/// Standard error of the mean of independent replicate estimates of one quantity.
pub(crate) fn replicate_standard_error(estimates: &[f64]) -> f64 {
    let replicates = estimates.len() as f64;
    let mean = estimates.iter().sum::<f64>() / replicates;
    let spread = estimates
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / (replicates - 1.0);
    (spread / replicates).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coefficient_law::{
        CoefficientLaw, FunctionalScale, Functionals, RELATIVE_ACCURACY,
    };
    use crate::survival::predict::PosteriorMoment;
    use gam_linalg::faer_ndarray::FaerCholesky;
    use gam_problem::gauge::Gauge;
    use gam_solve::constrained_posterior::constrained_posterior_correction_from_covariance;
    use gam_solve::model_types::InferenceCovarianceMode;
    use ndarray::array;

    /// gam#2679: the posterior mean and spread of a response are integrated against the
    /// CONE-TRUNCATED law, not against the normal that carries its first two moments.
    ///
    /// The index is `η = s·(aᵀβ_h + o) + q0 + bᵀβ_w` with a two-coefficient `β_w ≥ 0` whose ambient
    /// centre straddles both walls, so both constraint rows are retained and the pushforward is
    /// genuinely non-normal. The reference integrates the exact truncated density: tensor Simpson
    /// over the cone for `β_w` and, inside it, Gauss-Legendre for the Gaussian law of `h | β_w`. The
    /// comparison arm is the same coefficients and covariance in a fit without the cone. Rows 1-3
    /// move the index into the survival tail, where `1 − S` varies over orders of magnitude across
    /// the posterior (gam#2917).
    #[test]
    fn truncated_response_moments_beat_the_moment_matched_normal_2679() {
        // Blocks: time(0..2), threshold(2..4), log_sigma(4..6), wiggle(6..8). The `(time, wiggle)`
        // sub-block is `F Fᵀ`; the index doesn't read the threshold and the log-sigma.
        let f = array![
            [0.30, 0.00, 0.00, 0.00],
            [0.10, 0.25, 0.00, 0.00],
            [0.22, 0.12, 0.26, 0.00],
            [0.18, 0.14, 0.10, 0.24],
        ];
        let block = f.dot(&f.t());
        let place = |i: usize| if i < 2 { i } else { i + 4 };
        let mut ambient = Array2::<f64>::eye(8);
        for ((i, j), &value) in block.indexed_iter() {
            ambient[[place(i), place(j)]] = value;
        }
        let precision = ambient
            .cholesky(faer::Side::Lower)
            .expect("a positive definite covariance")
            .solve_mat(&Array2::eye(8));
        let center = array![0.40, -0.10, 0.20, 0.30, -0.50, 0.10, 0.04, -0.09];
        let constraints = gam_problem::LinearInequalityConstraints::new(
            array![
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
            ],
            array![0.0, 0.0],
        )
        .expect("two-row non-negativity cone");
        let correction =
            constrained_posterior_correction_from_covariance(&ambient, &center, &constraints)
                .expect("the correction is computable on this face")
                .expect("a centre straddling both walls must retain the face");
        assert_eq!(correction.rows.len(), 2, "the fixture must retain both rows");
        let sigma_pi = correction.apply_to_covariance(&ambient);
        let beta_pi = correction.posterior_mean(&center);

        let make_fit = |geometry: Option<FitGeometry>| -> UnifiedFitResult {
            let mut fit = survival_fit_from_parts(SurvivalLocationScaleFitResultParts {
                training_sample_size: 32,
                log_lambdas: Array1::zeros(0),
                beta_time: beta_pi.slice(s![0..2]).to_owned(),
                beta_threshold: beta_pi.slice(s![2..4]).to_owned(),
                beta_log_sigma: beta_pi.slice(s![4..6]).to_owned(),
                beta_link_wiggle: Some(beta_pi.slice(s![6..8]).to_owned()),
                link_wiggle_knots: Some(array![-2.0, -2.0, 0.0, 2.0, 2.0]),
                link_wiggle_degree: Some(2),
                lambdas_time: Array1::zeros(0),
                lambdas_threshold: Array1::zeros(0),
                lambdas_log_sigma: Array1::zeros(0),
                lambdas_linkwiggle: Some(Array1::zeros(0)),
                log_likelihood: 0.0,
                reml_score: Some(0.0),
                stable_penalty_term: 0.0,
                penalized_objective: Some(0.0),
                outer_iterations: 0,
                outer_gradient_norm: None,
                criterion_certificate: None,
                outer_converged: true,
                covariance_conditional: Some(sigma_pi.clone()),
                covariance_corrected: None,
                smoothing_correction: None,
                smoothing_correction_first_order: None,
                smoothing_correction_absence: None,
                geometry,
                block_edf: vec![2.0; 4],
                penalty_block_trace: Vec::new(),
                edf_by_block: Vec::new(),
                edf_rank_bound: Vec::new(),
                coefficient_mode_selection: Default::default(),
                weighted_gram: None,
            })
            .expect("valid survival test fit");
            fit.covariance_conditional = Some(sigma_pi.clone());
            fit
        };
        let truncated_fit = make_fit(Some(FitGeometry {
            coefficient_gauge: Gauge::identity(&[2, 2, 2, 2]),
            penalized_hessian: precision.into(),
            constrained_posterior: Some(ConstrainedPosteriorGeometry::with_moments(
                constraints,
                beta_pi.clone(),
                center.clone(),
                Some(correction.clone()),
            )),
            working: None,
        }));

        let a_h = array![1.0, 0.5];
        let offsets = [0.2, -2.5, -4.5, -6.5];
        let (scale, q0, b) = (1.2, -0.7, array![0.35, 0.60]);
        let survival = |eta: f64| gam_math::probability::normal_cdf(-eta);

        // Reference. `h | β_w` is Gaussian with the affine conditional mean of the AMBIENT joint.
        let sigma_ww = ambient.slice(s![6..8, 6..8]).to_owned();
        let sigma_hw = a_h.dot(&ambient.slice(s![0..2, 6..8]));
        let det = sigma_ww[[0, 0]] * sigma_ww[[1, 1]] - sigma_ww[[0, 1]] * sigma_ww[[1, 0]];
        let inverse_ww = array![
            [sigma_ww[[1, 1]] / det, -sigma_ww[[0, 1]] / det],
            [-sigma_ww[[1, 0]] / det, sigma_ww[[0, 0]] / det]
        ];
        let regression = inverse_ww.dot(&sigma_hw);
        let conditional_sd = (a_h.dot(&ambient.slice(s![0..2, 0..2]).dot(&a_h))
            - sigma_hw.dot(&regression))
        .sqrt();
        let mu_h = a_h.dot(&center.slice(s![0..2]));
        let center_w = center.slice(s![6..8]).to_owned();
        let (nodes, weights) = gam_math::special::gauss_legendre(32);
        let inner = |eta_center: f64| -> [f64; 3] {
            let mut sums = [0.0; 3];
            for (node, weight) in nodes.iter().zip(&weights) {
                let z = 10.0 * node;
                let mass = weight * (-0.5 * z * z).exp();
                let value = survival(eta_center + scale * conditional_sd * z);
                sums[0] += mass;
                sums[1] += mass * value;
                sums[2] += mass * value * value;
            }
            sums
        };
        let grid = 401;
        let step = |k: usize| {
            (center_w[k].max(0.0) + 12.0 * sigma_ww[[k, k]].sqrt()) / (grid - 1) as f64
        };
        let simpson = |i: usize| match i {
            0 => 1.0,
            i if i == grid - 1 => 1.0,
            i if i % 2 == 1 => 4.0,
            _ => 2.0,
        };
        let mut sums = [0.0; 3];
        for i in 0..grid {
            for j in 0..grid {
                let w = array![step(0) * i as f64, step(1) * j as f64];
                let d = &w - &center_w;
                let density = simpson(i) * simpson(j) * (-0.5 * d.dot(&inverse_ww.dot(&d))).exp();
                let eta = scale * (mu_h + offsets[0] + regression.dot(&d)) + q0 + b.dot(&w);
                for (sum, part) in sums.iter_mut().zip(inner(eta)) {
                    *sum += density * part;
                }
            }
        }
        let reference_mean = sums[1] / sums[0];
        let reference_sd = (sums[2] / sums[0] - reference_mean * reference_mean).sqrt();

        // The survival at each offset, then the two bounded coefficients themselves.
        let moments = |fit: &UnifiedFitResult| {
            CoefficientLaw::of_fit(fit, InferenceCovarianceMode::Conditional)
                .expect("coefficient law")
                .integrate(
                    1,
                    &Functionals {
                        scales: vec![FunctionalScale::Bounded; 6],
                        banded: Vec::new(),
                        level: 0.5,
                        sums: Vec::new(),
                    },
                    &|nodes| Ok(nodes.to_owned()),
                    &|nodes, node, _, values| {
                        let h = a_h.dot(&nodes.slice(s![node, 0..2]));
                        let warp = b.dot(&nodes.slice(s![node, 6..8]));
                        for (value, offset) in values.iter_mut().zip(offsets) {
                            *value = survival(scale * (h + offset) + q0 + warp);
                        }
                        values[4] = nodes[[node, 6]];
                        values[5] = nodes[[node, 7]];
                    },
                )
                .expect("certified moments")
                .remove(0)
                .moments
        };
        let normal = moments(&make_fit(None));
        let truncated = moments(&truncated_fit);
        let mean_error = |law: &[PosteriorMoment]| (law[0].mean() - reference_mean).abs();
        let sd_error = |law: &[PosteriorMoment]| (law[0].variance().sqrt() - reference_sd).abs();
        eprintln!(
            "[2679] reference mean {reference_mean:.9e} sd {reference_sd:.9e}; normal errors \
             {:.3e}/{:.3e}, truncated errors {:.3e}/{:.3e}",
            mean_error(&normal),
            sd_error(&normal),
            mean_error(&truncated),
            sd_error(&truncated)
        );
        // The rule certifies a moment to this much. The spread of the moment-matched normal is off
        // by more than three times as much, its mean by less.
        let certified = RELATIVE_ACCURACY * reference_sd;
        assert!(mean_error(&truncated) <= certified, "mean off by {:.3e}", mean_error(&truncated));
        assert!(sd_error(&truncated) <= certified, "sd off by {:.3e}", sd_error(&truncated));
        assert!(sd_error(&normal) > 3.0 * certified, "the normal is only {:.3e} off", sd_error(&normal));
        for (k, moment) in truncated[4..].iter().enumerate() {
            let sd = sigma_pi[[6 + k, 6 + k]].sqrt();
            assert!((moment.mean() - beta_pi[6 + k]).abs() <= 0.04 * sd);
            assert!((moment.variance().sqrt() - sd).abs() <= 0.04 * sd);
        }
        // The tail rows certify, and each is at least as sure to survive as the row before it.
        for pair in truncated[..4].windows(2) {
            assert!(pair[0].mean() < pair[1].mean() && pair[1].mean() <= 1.0);
        }
    }

    /// A bound ten deviations away at the fitted strengths comes within reach once the strengths' own
    /// uncertainty widens the law. The conditional law is then the plain normal one. The corrected
    /// one is cut: the bounded coefficient is `N(1, 1)` on `[0, ∞)`, whose mean and variance are
    /// closed forms, and a coefficient correlated with it moves along.
    #[test]
    fn a_bound_that_only_the_smoothing_uncertainty_reaches_cuts_the_corrected_law() {
        let center = array![1.0, -0.4, 0.2];
        let conditional = Array2::from_diag(&array![0.01, 0.04, 0.09]);
        let smoothing = array![[0.99, 0.3, 0.0], [0.3, 0.16, 0.0], [0.0, 0.0, 0.0]];
        let constraints =
            gam_problem::LinearInequalityConstraints::new(array![[1.0, 0.0, 0.0]], array![0.0])
                .expect("one bound");
        let posterior = ConstrainedPosteriorGeometry::with_moments(
            constraints,
            center.clone(),
            center.clone(),
            None,
        );
        let (ambient, law) = posterior
            .smoothing_corrected(&conditional, &smoothing, &Array1::zeros(3))
            .expect("the corrected law");
        let fit = survival_fit_from_parts(SurvivalLocationScaleFitResultParts {
            training_sample_size: 32,
            log_lambdas: array![0.0],
            beta_time: center.slice(s![0..1]).to_owned(),
            beta_threshold: center.slice(s![1..2]).to_owned(),
            beta_log_sigma: center.slice(s![2..3]).to_owned(),
            beta_link_wiggle: None,
            link_wiggle_knots: None,
            link_wiggle_degree: None,
            lambdas_time: array![1.0],
            lambdas_threshold: Array1::zeros(0),
            lambdas_log_sigma: Array1::zeros(0),
            lambdas_linkwiggle: None,
            log_likelihood: 0.0,
            reml_score: Some(0.0),
            stable_penalty_term: 0.0,
            penalized_objective: Some(0.0),
            outer_iterations: 0,
            outer_gradient_norm: None,
            criterion_certificate: None,
            outer_converged: true,
            covariance_conditional: Some(conditional.clone()),
            covariance_corrected: Some(law.covariance(&ambient).expect("its covariance")),
            smoothing_correction: Some((
                smoothing.clone(),
                gam_solve::model_types::SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace {
                    active_rank: 1,
                    rho_dimension: 1,
                },
            )),
            smoothing_correction_first_order: None,
            smoothing_correction_absence: None,
            geometry: Some(FitGeometry {
                coefficient_gauge: Gauge::identity(&[1, 1, 1]),
                penalized_hessian: Array2::from_diag(&conditional.diag().mapv(f64::recip)).into(),
                constrained_posterior: Some(posterior),
                working: None,
            }),
            block_edf: vec![1.0; 3],
            penalty_block_trace: vec![0.0],
            edf_by_block: vec![1.0],
            edf_rank_bound: vec![gam_solve::estimate::EdfRankBound::Certified(
                gam_solve::estimate::EdfRankCertificate::Structural,
            )],
            coefficient_mode_selection: Default::default(),
            weighted_gram: None,
        })
        .expect("valid survival test fit");
        let fitted = CoefficientLaw::of_fit(&fit, InferenceCovarianceMode::Conditional)
            .expect("the conditional law");
        assert!(fitted.is_normal());
        assert!(
            fitted
                .far_constraints()
                .expect("a normal law keeps the bounds it doesn't reach")
                .stay_out_of_reach(|_| 0.0)
        );
        let widened = CoefficientLaw::of_fit(&fit, InferenceCovarianceMode::SmoothingCorrected)
            .expect("the corrected law");
        assert!(!widened.is_normal(), "the widened law reaches the bound");
        let moments = widened
            .integrate(
                1,
                &Functionals {
                    scales: vec![FunctionalScale::Bounded; 3],
                    banded: Vec::new(),
                    level: 0.5,
                    sums: Vec::new(),
                },
                &|nodes| Ok(nodes.to_owned()),
                &|nodes, node, _, values| {
                    values[0] = nodes[[node, 0]];
                    values[1] = nodes[[node, 1]];
                    values[2] = f64::from(nodes[[node, 0]] < 0.0);
                },
            )
            .expect("certified moments")
            .remove(0)
            .moments;
        // `N(1, 1)` cut at zero moves by `h = φ(1)/Φ(1)` and loses the variance `h + h²`.
        let hazard = (-0.5_f64).exp()
            / (2.0 * std::f64::consts::PI).sqrt()
            / gam_math::probability::normal_cdf(1.0);
        let removed = hazard + hazard * hazard;
        let covariance = smoothing[[0, 1]];
        for (at, mean, variance) in [
            (0, center[0] + hazard, 1.0 - removed),
            (1, center[1] + covariance * hazard, 0.2 - covariance.powi(2) * removed),
        ] {
            let deviation = variance.sqrt();
            let slack = 4.0 * RELATIVE_ACCURACY * deviation;
            let found = &moments[at];
            assert!((found.mean() - mean).abs() <= slack, "{at}: {} for {mean}", found.mean());
            assert!(
                (found.variance().sqrt() - deviation).abs() <= slack,
                "{at}: deviation {} for {deviation}",
                found.variance().sqrt()
            );
            assert!((widened.mean()[at] - mean).abs() <= slack, "{at}: {}", widened.mean()[at]);
        }
        assert_eq!(moments[2].mean(), 0.0, "every node keeps to the bound");
    }

    /// Two constraint rows that carry all but `1e-8` of a rank-three law's
    /// variance. `Σ − GWGᵀ` rounds at `1e-16`, far above the residual's own
    /// rounding band, so formed by subtraction the residual had an eigenvalue of
    /// `−1.6e-16` and every prediction from such a fit was refused as indefinite.
    #[test]
    fn the_residual_covariance_stays_psd_where_the_cone_carries_the_variance() {
        let root = array![
            [0.83, 0.31, 0.0],
            [-0.42, 0.77, 0.0],
            [0.57, -0.26, 1.3e-4],
            [0.19, 0.64, -0.7e-4]
        ];
        let ambient = root.dot(&root.t());
        let center = array![0.1, -0.2, 0.3, 0.4];
        let mut rows = Array2::<f64>::zeros((2, 4));
        rows[[0, 0]] = 1.0;
        rows[[1, 1]] = 1.0;
        let constraints = LinearInequalityConstraints {
            a: rows,
            b: Array1::zeros(2),
        };
        let correction =
            constrained_posterior_correction_from_covariance(&ambient, &center, &constraints)
                .expect("both rows are liftable")
                .expect("both rows truncate the law");
        let constrained = ConstrainedPosteriorGeometry::with_moments(
            constraints,
            center.clone(),
            center,
            Some(correction.clone()),
        );
        let geometry = FitGeometry {
            coefficient_gauge: Gauge::identity(&[4]),
            penalized_hessian: Array2::<f64>::eye(4).into(),
            constrained_posterior: None,
            working: None,
        };
        let frame = ConeFrame::new(&geometry, &constrained, 4).expect("an identity frame");
        let lift = frame.lift(&correction).expect("the raw lift");
        let pieces = frame
            .pieces(&constrained, &correction, lift, ambient)
            .expect("the law's pieces");
        let factor = factorize_psd_covariance(&pieces.residual_covariance, "residual")
            .expect("a covariance's Gram form is positive semidefinite");
        assert_eq!(factor.ncols(), 1, "the residual law has one direction left");
        let tangent = root.column(2);
        for i in 0..4 {
            for j in 0..4 {
                let exact = tangent[i] * tangent[j];
                assert!(
                    (pieces.residual_covariance[[i, j]] - exact).abs() <= 1e-6 * 1.69e-8,
                    "residual[{i}][{j}] = {:e} against {exact:e}",
                    pieces.residual_covariance[[i, j]]
                );
            }
        }
    }
}
