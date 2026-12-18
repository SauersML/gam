use super::closed_rows::ClosedRows;
use super::*;
use gam_math::branch_free::{Row, RowKernel, sweep_rows};
use crate::estimate::reml::block_quadrature_contract::BlockNodeEvaluation;
use ndarray::ShapeBuilder;
use rayon::iter::{IntoParallelIterator, ParallelIterator};

/// Ratio between the outer REML tolerance and the inner P-IRLS KKT tolerance
/// every inner solve is certified at (#3536). The outer gradient is the
/// envelope derivative at the inner mode, so an inner residual of size `r`
/// perturbs it at first order in `r`; resolving the inner mode two orders
/// below the outer tolerance keeps that perturbation out of the outer
/// stationarity decision.
pub(crate) const INNER_KKT_REML_DIVISOR: f64 = 100.0;

// KKT residual acceptance tolerances for the active-set inner solver.
// Primal/dual/complementarity are checked at 1e-7 (matches the inner
// barrier-stopping tolerance used in PIRLS); stationarity uses a looser
// 5e-6 because the gradient is scaled by penalised Hessian curvature
// that can carry an extra ~order of magnitude of roundoff at convergence.
// The gradient-unit channels (dual, complementarity, stationarity) are judged
// relative to the gradient's natural (operand) scale and only relative to it,
// through `active_set::exceeds_at_gradient_scale`, so the verdict does not
// depend on the response's units or on any rescaling of the objective.
pub(crate) const KKT_TOL_PRIMAL: f64 = 1e-7;

pub(crate) const KKT_TOL_DUAL: f64 = 1e-7;

pub(crate) const KKT_TOL_COMP: f64 = 1e-7;

pub(crate) const KKT_TOL_STAT: f64 = 5e-6;

/// Roundings a row oracle ([`crate::pirls::deviance_eta_row_on_measure`])
/// commits forming one half-deviance row on its direct route, counted per
/// branch: binomial logit at `y ∈ {0, 1}` through the `bd0` series is the
/// deepest (the logistic pair 4–5, the series about 12, the two-term sum, the
/// prior weight). A rounding in the logistic pair moves the row through
/// `∂bd0/∂μ = (μ − y)/μ`, so it lands within the count times
/// `|row| + |ψ'_i|` (the η-score `w(μ − y)`), not `|row|` alone, which the
/// interior-`y` rows need. Gaussian (3), cauchit (about 10) and Student-t
/// (about 11) are shallower.
pub(crate) const ROW_ORACLE_FORMATION_ROUNDINGS: usize = 23;

pub(crate) fn transformed_penalty_matvec(
    penalty: &gam_terms::construction::CanonicalPenalty,
    beta: &Array1<f64>,
) -> Array1<f64> {
    let mut out = Array1::<f64>::zeros(beta.len());
    let beta_block = beta.slice(ndarray::s![penalty.col_range.clone()]);
    let local = penalty.local.dot(&beta_block);
    out.slice_mut(ndarray::s![penalty.col_range.clone()])
        .assign(&local);
    out
}

impl EvalShared {
    /// Canonical penalty scores `S_k β̂` at this bundle's inner mode
    /// `β̂ = pirls_result.beta_transformed`, computed once per inner solution
    /// and shared by every assemble call on the same bundle (exact hoist —
    /// see the field doc on `penalty_scores_at_mode`).
    ///
    /// `canonical_penalties` must be the penalty slice in the SAME coordinate
    /// frame as `beta_transformed` — i.e. the reparameterized set
    /// `pirls_result.reparam_result.canonical_transformed`, not the owning
    /// `RemlState`'s original-frame `canonical_penalties` (gam#2623: the
    /// original-frame contraction sign-inverted the spliced ρ-gradient).
    /// On a cache hit the stored length is checked against it so a count
    /// mismatch fails loudly instead of silently feeding stale scores.
    pub(crate) fn canonical_penalty_scores_at_mode(
        &self,
        canonical_penalties: &[gam_terms::construction::CanonicalPenalty],
    ) -> Result<Arc<Vec<Array1<f64>>>, EstimationError> {
        if let Some(scores) = self.penalty_scores_at_mode.get() {
            if scores.len() != canonical_penalties.len() {
                return Err(EstimationError::LayoutError(format!(
                    "shared penalty-score cache mismatch: cached {} score vectors, \
                     requested {} canonical penalties",
                    scores.len(),
                    canonical_penalties.len()
                )));
            }
            return Ok(Arc::clone(scores));
        }
        let beta_hat = self.pirls_result.beta_transformed.as_ref();
        let scores = Arc::new(
            canonical_penalties
                .iter()
                .map(|pen| transformed_penalty_matvec(pen, beta_hat))
                .collect::<Vec<_>>(),
        );
        match self.penalty_scores_at_mode.set(Arc::clone(&scores)) {
            Ok(()) => Ok(scores),
            // A concurrent caller initialized the cell first; both vectors
            // were built from identical inputs (same β̂, same penalties) —
            // return the canonical winner so every consumer holds literally
            // the same allocation.
            Err(_) => Ok(Arc::clone(
                self.penalty_scores_at_mode
                    .get()
                    .expect("OnceLock set raced, so it is initialized"),
            )),
        }
    }
}

pub(crate) struct PenaltySubspace {
    pub(crate) evals: Array1<f64>,
    pub(crate) rank: usize,
}

/// A term of the outer criterion computed beside the unified evaluator, over its (ρ, ext)
/// coordinates.
#[derive(Clone)]
pub(crate) struct CriterionCorrection {
    pub(crate) value: f64,
    pub(crate) gradient: Option<Array1<f64>>,
    pub(crate) hessian: Option<Array2<f64>>,
}

/// Family-dependent derivative context shared by all assembly builders.
pub(crate) struct DerivativeContext {
    pub(crate) deriv_provider: Arc<dyn super::reml_outer_engine::HessianDerivativeProvider>,
    pub(crate) dispersion: super::reml_outer_engine::DispersionHandling,
    pub(crate) log_likelihood: f64,
}

/// Project a `GlmLikelihoodSpec` onto a `LikelihoodSpec` for pattern matching
/// on the `(response, link)` form used elsewhere in the codebase.
#[inline]
pub(crate) fn reml_spec(likelihood: &GlmLikelihoodSpec) -> LikelihoodSpec {
    likelihood.spec.clone()
}

#[inline]
pub(crate) fn reml_is_gaussian_identity(likelihood: &GlmLikelihoodSpec) -> bool {
    reml_spec(likelihood).is_gaussian_identity()
}

/// Inverse link of a Binomial family for which a Fisher-weight jet exists, i.e.
/// the links the link-general Jeffreys term can regularize. This includes
/// standard `{Logit, Probit, CLogLog}` and stateful links whose fourth/fifth
/// inverse-link derivatives are available, including mixture LogLog/Cauchit
/// components. Returns `None` for any other response or link.
#[inline]
pub(crate) fn reml_jeffreys_supported_link(likelihood: &GlmLikelihoodSpec) -> Option<InverseLink> {
    let spec = reml_spec(likelihood);
    if !matches!(spec.response, ResponseFamily::Binomial) {
        return None;
    }
    if spec.link.has_fisher_weight_jet() {
        Some(spec.link.clone())
    } else {
        None
    }
}

/// Resolve whether the Jeffreys/Firth term should be assembled on the REML path
/// and, if so, the inverse link to evaluate the Fisher weight with.
///
/// The Jeffreys term is assembled iff the caller requested Firth bias reduction
/// (`firth_bias_reduction`) on a Binomial inverse link that exposes a
/// Fisher-weight jet. This MUST agree with the inner P-IRLS Firth activation in
/// `loop_driver.rs`: the outer analytic derivatives (`H`, `u`, IFT) and the
/// converged inner mode have to be derivatives of the SAME penalized objective.
/// Arming the outer term while the inner mode is non-Firth (or vice-versa)
/// desyncs the two by exactly the Jeffreys score/curvature contribution and
/// breaks the τ-τ Hessian-vs-FD and stationarity-cancellation identities
/// (#825). Unsupported links return `None` instead of pretending they are Logit.
#[inline]
pub(crate) fn reml_robust_jeffreys_link(config: &RemlConfig) -> Option<InverseLink> {
    if !config.firth_bias_reduction {
        return None;
    }
    reml_jeffreys_supported_link(&config.likelihood)
}

#[inline]
pub(crate) fn reml_fixed_glm_dispersion(
    likelihood: &GlmLikelihoodSpec,
) -> Result<f64, EstimationError> {
    use gam_problem::ResolvedLikelihoodScale as Scale;
    let resolved = likelihood
        .resolved_scale()
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    let phi = match resolved {
        // These likelihoods carry their complete scale in the family geometry:
        // NB through theta, Beta through its precision-dependent likelihood and
        // Hessian. Beta precision is no EDM dispersion on top of it.
        Scale::Unit | Scale::NegativeBinomial { .. } | Scale::BetaPrecision { .. } => 1.0,
        Scale::FixedGaussian { phi } | Scale::Tweedie { phi, .. } => phi.value(),
        Scale::Dispersion { phi, .. } => phi.value(),
        Scale::Gamma { .. } => resolved
            .gamma_phi()
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?,
        Scale::ProfiledGaussian => {
            return Err(EstimationError::InvalidInput(
                "profiled Gaussian has no fixed REML dispersion".to_string(),
            ));
        }
        Scale::Unspecified => {
            return Err(EstimationError::InvalidInput(
                "family has no scalar GLM dispersion".to_string(),
            ));
        }
    };
    if phi.is_finite() && phi > 0.0 {
        Ok(phi)
    } else {
        Err(EstimationError::InvalidInput(format!(
            "{} REML dispersion must be finite and positive; got {phi}",
            likelihood.spec.response.name()
        )))
    }
}

/// The non-Gaussian remainder of the inner objective over one block, the target of the block-local
/// correction to the Laplace approximation (issue #784).
///
/// For a whitened block displacement `t`, in coordinates of the curvature-heavy eigenvector
/// subspace `V_b` of `H`, it is
///
///   ΔF(t) = F(β̂ + δ) − F(β̂) − ½ δᵀ H δ,   δ = V_b t,  s = X δ,
///   F(β)  = Σ_i ψ_i(x_iᵀβ) + ½ βᵀ S(ρ) β,   ψ_i = D_i/(2φ),
///
/// with `H = Xᵀ W X + S(ρ)` and `W_i = ψ_i''(η̂_i)`. The penalty is exactly quadratic, so only its
/// linear term `(S β̂)·δ` survives, and at the mode `S β̂ = −Xᵀ ψ'(η̂)`. What is left is the Taylor
/// remainder of the likelihood beyond second order, row by row:
///
///   ΔF(t) = Σ_i [ψ_i(η̂_i + s_i) − ψ_i(η̂_i) − ψ_i'(η̂_i) s_i − ½ W_i s_i²].
///
/// At the exact mode this equals the form that keeps `(S β̂)·δ`, and so do its total ρ-derivatives.
/// The row form is used because of rounding: `λ_k (S_k β̂)` multiplies a rounding residue by a λ
/// the search drives to `e^{27}` and beyond, which moves `Δ_b` between two evaluations at one ρ by
/// more than a line search can descend through. The row form has no λ in it.
///
/// Firth: the Jeffreys term `J = −½ log|I(β)|` is part of `F`, so its linear and quadratic Taylor
/// terms cancel in `ΔF` as the penalty's do. Left out is its remainder beyond second order,
/// `O(n^{-3/2})` next to the likelihood remainder's `O(n^{-1/2})`.
///
/// The rows of a canonical one-parameter family and of a probit are read in closed form
/// ([`ClosedRows`]). Every other family's `D/2` and η-score come from one fallible row oracle, as
/// do the rows of a node that leaves the closed form's range. `φ = 1` for families whose reported
/// deviance already carries the likelihood scale (including fixed-scale Gaussian and Beta), and is
/// the dispersion for unscaled Gamma and Tweedie deviances. With δ fixed in coefficient space ρ
/// enters `ΔF` only through the mode `β̂(ρ)`, which the mode-motion channel differentiates.
pub(crate) struct Gam784BlockTarget<'t> {
    /// `X_t` (transformed-basis dense design, matching `h_total`/`solve_c_array`).
    pub(crate) x_transformed: &'t Array2<f64>,
    /// The block's axes `V_b` (columns), shape `p × m`.
    pub(crate) block_vecs: Array2<f64>,
    /// `X_t·V_b` (n × m) and `|X_t|·|V_b|`, formed once per target from the two
    /// fields above. A node `t` moves the rows by `s = X_t V_b t`, so every node
    /// reads the product (`n·m` per node) instead of re-forming `X_t·(V_b t)`
    /// (`n·p` per node), and so do the moment channels and the axis truncation;
    /// the magnitude is the design term of the excess's rounding band.
    pub(crate) block_design: Gam784BlockDesign,
    /// The curvature `v_rᵀHv_r` along each axis, length `m`: one, for axes of the criterion.
    pub(crate) block_lambdas: Array1<f64>,
    /// Mode linear predictor η̂ = X_t β̂.
    pub(crate) eta_hat: Array1<f64>,
    /// Per-row observed weights `W_i` (the likelihood Hessian diagonal).
    pub(crate) weights_obs: Array1<f64>,
    /// `ln|W_i|` (`-inf` for exact zero), certified once at target creation.
    pub(crate) weights_obs_log_abs: Array1<f64>,
    /// Response y and prior weights for the deviance.
    pub(crate) y: Array1<f64>,
    pub(crate) prior_weights: Array1<f64>,
    /// The prior weights on the likelihood scale `-ln φ`, formed once for the
    /// node sweeps that evaluate every row at every quadrature node.
    pub(crate) row_measures: Vec<crate::pirls::DevianceRowMeasure>,
    pub(crate) closed_rows: Option<Arc<ClosedRows>>,
    /// Family/link spec for the deviance and the inverse link.
    pub(crate) likelihood: GlmLikelihoodSpec,
    pub(crate) inverse_link: InverseLink,
    /// Divisor converting reported half-deviance to negative log-likelihood.
    pub(crate) phi: f64,
    /// Penalty scores `S_k β̂` per canonical penalty (unscaled by λ_k).
    /// Shared from the eval bundle's once-per-inner-solution cache
    /// (`EvalShared::canonical_penalty_scores_at_mode`). `ΔF` does not read
    /// them; the evaluator's mode response `dβ̂/dρ_k = −H⁻¹ λ_k S_k β̂` does.
    pub(crate) penalty_scores: Arc<Vec<Array1<f64>>>,
    /// TRANSFORMED-frame canonical penalties — the same coordinate frame as
    /// `x_transformed`, `block_vecs` and the mode β̂ they are contracted
    /// against. These are `pirls_result.reparam_result.canonical_transformed`,
    /// the documented single source of truth for penalty roots in the
    /// transformed frame. Contracting the ORIGINAL-frame penalties here made
    /// the spliced ρ-gradient wrong by 4.6e-2 to 1.0 relative — sign-inverted
    /// with nine orders of error on the worst cells — whenever the stable
    /// reparameterization was far from identity (gam#2623).
    pub(crate) penalties: &'t [gam_terms::construction::CanonicalPenalty],
    /// `λ_k = e^{ρ_k}` per canonical penalty, aligned with `penalty_scores`.
    pub(crate) lambdas: Vec<f64>,
    /// Certified `D(eta_hat)/(2 phi)` on the exact row surface.
    pub(crate) base_scaled_half_deviance: f64,
    /// Its per-row eta gradient `ψ'(η̂)`: the linear Taylor term of `ΔF`, and
    /// the base the sampler moment channels are measured against.
    pub(crate) base_neg_score_at_mode: Array1<f64>,
    /// `Σ_i |D_i(eta_hat)/(2 phi)|`, the absolute sum the base half-deviance
    /// accumulated, for [`BlockExcessTarget::excess_rounding_band`].
    pub(crate) base_absolute_half_deviance: f64,
}

/// The block's design, `X_t·V_b` (n × m), and its magnitude `|X_t|·|V_b|`.
///
/// Every node of a block quadrature moves the rows by `s = X_t·V_b·t`, so the
/// `n × m` product is formed once and each node costs `O(n·m)` rather than the
/// `O(n·p)` of `X_t·(V_b t)`. The computed `s` rounds within
/// `(γ_p + γ_m(1 + γ_p))·(|X_t|·|V_b|·|t|)_i ≤ γ_{p+m}·(|X_t|·|V_b|·|t|)_i` (Higham,
/// *ASNA* 2nd ed., §3.5, for the two products in turn), the same bound the other
/// association carries, so the excess's rounding band reads the magnitude here.
///
/// Both are column-major: most nodes move few axes, and an unmoved axis's
/// column is not read.
#[derive(Clone)]
pub(crate) struct Gam784BlockDesign {
    pub(crate) product: Array2<f64>,
    pub(crate) absolute: Array2<f64>,
}

/// `s = A t` for a column-major `A`, the moved axes in order. Every path (one
/// node, the node batch, the rounding band, the second-order pass) forms `s`
/// here, so the same `t` gives the bit-identical `s` on each, over any `rows`.
fn displacement_into(
    design: &Array2<f64>,
    rows: std::ops::Range<usize>,
    t: ArrayView1<'_, f64>,
    s: &mut [f64],
) {
    assert_eq!(
        t.len(),
        design.ncols(),
        "#784 block displacement length must match the block dimension"
    );
    s.fill(0.0);
    for (column, &step) in design.columns().into_iter().zip(t) {
        if step != 0.0 {
            let column = column.to_slice().expect("the block design is column-major");
            sweep_rows::<AddScaled, 1, 1, 1, 0>([step], [&column[rows.clone()]], [&mut *s]);
        }
    }
}

struct AddScaled;
impl RowKernel<1, 1, 1, 0> for AddScaled {
    #[inline(always)]
    fn at(row: Row<1, 1, 1>) -> ([f64; 1], [f64; 0]) {
        ([row.parameters[0].mul_add(row.inputs[0], row.outputs[0])], [])
    }
}

impl Gam784BlockDesign {
    pub(crate) fn new(x_transformed: &Array2<f64>, block_vecs: &Array2<f64>) -> Self {
        let shape = (x_transformed.nrows(), block_vecs.ncols()).f();
        let mut design = Self {
            product: Array2::zeros(shape),
            absolute: Array2::zeros(shape),
        };
        gam_linalg::faer_ndarray::fast_ab_into(x_transformed, block_vecs, &mut design.product);
        gam_linalg::faer_ndarray::fast_ab_into(
            &x_transformed.mapv(f64::abs),
            &block_vecs.mapv(f64::abs),
            &mut design.absolute,
        );
        design
    }

    /// The design of the block's axis `r` alone.
    pub(crate) fn column(&self, r: usize) -> Self {
        let column = |matrix: &Array2<f64>| {
            matrix
                .column(r)
                .to_owned()
                .insert_axis(ndarray::Axis(1))
        };
        Self {
            product: column(&self.product),
            absolute: column(&self.absolute),
        }
    }
}

fn contiguous(rows: &Array1<f64>) -> &[f64] {
    rows.as_slice().expect("the block target owns its rows")
}

/// One worker's row buffers for [`Gam784BlockTarget::node`].
struct NodeScratch {
    displacement: Vec<f64>,
    score: Vec<f64>,
    /// The half-deviances of an oracle node; `|X_t|·|V_b|·|t|` for the band of a
    /// closed-form one.
    rows: Vec<f64>,
}

impl NodeScratch {
    fn new(n: usize) -> Self {
        Self {
            displacement: vec![0.0; n],
            score: vec![0.0; n],
            rows: vec![0.0; n],
        }
    }
}

impl Gam784BlockTarget<'_> {
    /// The displacement `s = X_t V_b t = A t` of the rows `rows` under a whitened
    /// block displacement `t`.
    pub(crate) fn displacement(
        &self,
        rows: std::ops::Range<usize>,
        t: ArrayView1<'_, f64>,
        s: &mut [f64],
    ) {
        displacement_into(&self.block_design.product, rows, t, s);
    }

    /// The excess, the displaced score and the rounding band at `t`. A row that
    /// does not evaluate makes the whole node infeasible.
    fn node(
        &self,
        t: ArrayView1<'_, f64>,
        scratch: &mut NodeScratch,
        keep_score: bool,
        with_band: bool,
    ) -> BlockNodeEvaluation {
        let rows = 0..scratch.displacement.len();
        self.displacement(rows, t, &mut scratch.displacement);
        let evaluated = self
            .closed_node(t, scratch, with_band)
            .or_else(|| self.oracle_node(t, scratch, with_band).ok())
            .filter(|(excess, _)| excess.is_finite());
        match evaluated {
            Some((excess, rounding_band)) => BlockNodeEvaluation {
                excess,
                rounding_band,
                displaced_neg_score: keep_score.then(|| Array1::from_vec(scratch.score.clone())),
            },
            None => BlockNodeEvaluation {
                excess: f64::INFINITY,
                rounding_band: 0.0,
                displaced_neg_score: None,
            },
        }
    }

    /// [`Self::node`]'s excess and band from the closed form, with the displaced
    /// score left in the scratch.
    fn closed_node(
        &self,
        t: ArrayView1<'_, f64>,
        scratch: &mut NodeScratch,
        with_band: bool,
    ) -> Option<(f64, f64)> {
        let rows = self.closed_rows.as_ref()?;
        let NodeScratch { displacement: s, score, rows: moved } = scratch;
        let weights = contiguous(&self.weights_obs);
        let excess = rows.excess(s, weights, contiguous(&self.base_neg_score_at_mode), score);
        if !excess.is_finite() {
            return None;
        }
        if !with_band {
            return Some((excess, 0.0));
        }
        let t = t.mapv(f64::abs);
        displacement_into(&self.block_design.absolute, 0..moved.len(), t.view(), moved);
        Some((excess, rows.excess_band(s, weights, moved, self.displacement_growth())))
    }

    /// The relative rounding of `s` against `|X_t|·|V_b|·|t|`.
    fn displacement_growth(&self) -> f64 {
        gam_linalg::roundoff::accumulation_growth(self.block_vecs.nrows() + self.block_vecs.ncols())
    }

    /// [`Self::closed_node`] from the family's row oracle.
    fn oracle_node(
        &self,
        t: ArrayView1<'_, f64>,
        scratch: &mut NodeScratch,
        with_band: bool,
    ) -> Result<(f64, f64), EstimationError> {
        let NodeScratch { displacement, score, rows: half } = scratch;
        let s = ArrayView1::from(displacement.as_slice());
        crate::pirls::deviance_eta_rows_on_measures_into(
            self.y.view(),
            self.eta_hat.view(),
            s,
            &self.likelihood,
            &self.inverse_link,
            &self.row_measures,
            half,
            Some(score.as_mut_slice()),
        )?;
        let scaled_half_deviance =
            crate::pirls::stable_finite_signed_sum(half, "#784 scaled half-deviance")?;
        if let Some(i) = score.iter().position(|value| !value.is_finite()) {
            return Err(EstimationError::PirlsRowGeometryUnrepresentable {
                row: i,
                quantity: "scaled deviance eta score",
                eta: self.eta_hat[i] + s[i],
                value: score[i],
            });
        }
        let excess = self.remainder_at(scaled_half_deviance, s)?;
        let band = if with_band { self.oracle_band(t, s, half, score) } else { 0.0 };
        Ok((excess, band))
    }

    /// Every column of `draws` as a node. The nodes run in parallel and each
    /// sweeps its rows serially: a row sweep is arithmetic, and splitting it
    /// costs the same order as doing it (measured on 960 binomial rows, a serial
    /// node loop over parallel row sweeps took 205 s on 1 core and 556 s on 32).
    fn node_batch(
        &self,
        draws: &Array2<f64>,
        keep_score: bool,
        with_band: bool,
    ) -> Vec<BlockNodeEvaluation> {
        (0..draws.ncols())
            .into_par_iter()
            .map_init(
                || NodeScratch::new(self.eta_hat.len()),
                |scratch, node| self.node(draws.column(node), scratch, keep_score, with_band),
            )
            .collect()
    }

    fn single_node(&self, t: &Array1<f64>, keep_score: bool, with_band: bool) -> BlockNodeEvaluation {
        self.node(t.view(), &mut NodeScratch::new(self.eta_hat.len()), keep_score, with_band)
    }

    /// The rounding band of an oracle node, from what its sums accumulate:
    /// - the displaced and base scaled half-deviances. Each is a compensated
    ///   sum ([`crate::pirls::stable_finite_signed_sum`]: one division per
    ///   term, a Neumaier pass, one rescaling product), within
    ///   `compensated_band(2, Σ|row|)` at any row count, plus the rounding each
    ///   row oracle commits forming its row: within
    ///   `γ_{ROW_ORACLE_FORMATION_ROUNDINGS}·(|row| + |ψ'_i|)` (see that count).
    /// - the displaced rows' argument `η̂_i + s_i`, one rounding, which moves
    ///   row `i` by at most `u·|η_i|·|ψ'(η_i)|`.
    /// - the linear Taylor term `ψ'(η̂)·s` and the observed quadratic
    ///   `Σ_i W_i s_i²`, compensated sums of terms formed in one and two
    ///   roundings.
    /// - the three subtractions that combine those four sums.
    /// - the displacement ([`BlockExcessTarget::excess_rounding_band`]).
    fn oracle_band(
        &self,
        t: ArrayView1<'_, f64>,
        s: ArrayView1<'_, f64>,
        half: &[f64],
        score: &[f64],
    ) -> f64 {
        use gam_linalg::roundoff::{accumulation_growth, compensated_band, UNIT_ROUNDOFF};
        let absolute_t: Vec<f64> = t.iter().map(|value| value.abs()).collect();
        let design_growth = self.displacement_growth();
        let sensitivity_growth = accumulation_growth(ROW_ORACLE_FORMATION_ROUNDINGS + 3);
        let (mut displaced_absolute, mut absolute_row_score) = (0.0_f64, 0.0_f64);
        let (mut argument_absolute, mut linear_absolute) = (0.0_f64, 0.0_f64);
        let (mut curvature_absolute, mut design_band) = (0.0_f64, 0.0_f64);
        for (i, design_row) in self.block_design.absolute.rows().into_iter().enumerate() {
            let (value, row_score, base_score) = (s[i], score[i], self.base_neg_score_at_mode[i]);
            let weight = self.weights_obs[i];
            displaced_absolute += half[i].abs();
            absolute_row_score += row_score.abs() + base_score.abs();
            argument_absolute += row_score.abs() * (self.eta_hat[i] + value).abs();
            linear_absolute += (base_score * value).abs();
            curvature_absolute += weight.abs() * value * value;
            let entry_band = design_growth
                * design_row
                    .iter()
                    .zip(&absolute_t)
                    .map(|(entry, t)| entry * t)
                    .sum::<f64>();
            let curvature_move = weight * value;
            let sensitivity = (row_score - base_score - curvature_move).abs()
                + sensitivity_growth
                    * (row_score.abs() + base_score.abs() + curvature_move.abs());
            design_band += sensitivity * entry_band;
        }
        let absolute_half_deviance = displaced_absolute + self.base_absolute_half_deviance;
        let deviance_band = compensated_band(2, absolute_half_deviance)
            + accumulation_growth(ROW_ORACLE_FORMATION_ROUNDINGS)
                * (absolute_half_deviance + absolute_row_score);
        let argument_band = argument_absolute * UNIT_ROUNDOFF;
        let linear_band = compensated_band(1, linear_absolute);
        let curvature_band = compensated_band(2, curvature_absolute);
        let combination_band = accumulation_growth(3)
            * (absolute_half_deviance + linear_absolute + 0.5 * curvature_absolute);
        deviance_band + argument_band + linear_band + 0.5 * curvature_band + combination_band
            + design_band
    }

    /// `ΔF` from the displaced scaled half-deviance at `η̂ + s`: the row
    /// Taylor remainder `ψ(η̂ + s) − ψ(η̂) − ψ'(η̂)·s − ½ Σ_i W_i s_i²`.
    fn remainder_at(
        &self,
        displaced_scaled_half_deviance: f64,
        s: ndarray::ArrayView1<'_, f64>,
    ) -> Result<f64, EstimationError> {
        let curv = self.observed_quadratic(s)?;
        let value_diff = displaced_scaled_half_deviance - self.base_scaled_half_deviance;
        Ok(value_diff - self.linear_taylor_term(s) - 0.5 * curv)
    }

    /// `ψ'(η̂)·s`, one deterministic Neumaier pass.
    ///
    /// Near the mode the products are `O(1)` per row while the excess they cancel
    /// against is small, so a plain inner product's `γ_n·Σ|ψ'_i s_i|` rounding
    /// grows with the row count and, at tens of thousands of rows, sits above the
    /// resolution the #784 correction is asked for. The compensated pass rounds
    /// within `compensated_band(1, Σ|ψ'_i s_i|)` at any `n`.
    fn linear_taylor_term(&self, s: ndarray::ArrayView1<'_, f64>) -> f64 {
        assert_eq!(
            s.len(),
            self.base_neg_score_at_mode.len(),
            "#784 displacement score length must match the mode score"
        );
        let mut sum = 0.0_f64;
        let mut compensation = 0.0_f64;
        for (&score, &value) in self.base_neg_score_at_mode.iter().zip(s.iter()) {
            let term = score * value;
            let next = sum + term;
            compensation += if sum.abs() >= term.abs() {
                (sum - next) + term
            } else {
                (term - next) + sum
            };
            sum = next;
        }
        sum + compensation
    }

    /// `sum_i W_i s_i^2`, one deterministic Neumaier pass that preserves signed
    /// observed-curvature cancellation.
    ///
    /// Each term is formed as `(W_i s_i) s_i`, so a tiny `W_i` never meets a
    /// squared `s_i` that overflows on its own. When a factor or term leaves the
    /// normal range, or the sum does, the terms are instead summed on an
    /// exponent-scaled signed surface: scaled by the largest log magnitude, which
    /// refuses only a sum outside f64. That route costs three transcendentals a
    /// row, so it is kept for the draws that need it.
    pub(crate) fn observed_quadratic(
        &self,
        s: ndarray::ArrayView1<'_, f64>,
    ) -> Result<f64, EstimationError> {
        if s.len() != self.weights_obs.len() {
            return Err(EstimationError::InvalidInput(format!(
                "#784 observed quadratic length mismatch: scores={}, weights={}",
                s.len(),
                self.weights_obs.len()
            )));
        }
        let mut sum = 0.0_f64;
        let mut compensation = 0.0_f64;
        let mut direct = true;
        for (&weight, &value) in self.weights_obs.iter().zip(s.iter()) {
            if weight == 0.0 || value == 0.0 {
                continue;
            }
            let weighted = weight * value;
            let term = weighted * value;
            if !(term.is_normal() && weighted.is_normal()) {
                direct = false;
                break;
            }
            let next = sum + term;
            compensation += if sum.abs() >= term.abs() {
                (sum - next) + term
            } else {
                (term - next) + sum
            };
            sum = next;
        }
        let value = sum + compensation;
        if direct && value.is_finite() {
            return Ok(value);
        }
        self.observed_quadratic_scaled(s)
    }

    /// [`Self::observed_quadratic`] on the exponent-scaled signed surface.
    fn observed_quadratic_scaled(
        &self,
        s: ndarray::ArrayView1<'_, f64>,
    ) -> Result<f64, EstimationError> {
        let mut max_log = f64::NEG_INFINITY;
        for i in 0..s.len() {
            if !s[i].is_finite() {
                return Err(EstimationError::PirlsRowGeometryUnrepresentable {
                    row: i,
                    quantity: "#784 displacement score",
                    eta: self.eta_hat[i],
                    value: s[i],
                });
            }
            let log_term = if self.weights_obs[i] == 0.0 || s[i] == 0.0 {
                f64::NEG_INFINITY
            } else {
                self.weights_obs_log_abs[i] + 2.0 * s[i].abs().ln()
            };
            max_log = max_log.max(log_term);
        }
        if max_log == f64::NEG_INFINITY {
            return Ok(0.0);
        }
        let mut sum = 0.0_f64;
        let mut compensation = 0.0_f64;
        for i in 0..s.len() {
            if self.weights_obs[i] == 0.0 || s[i] == 0.0 {
                continue;
            }
            let log_term = self.weights_obs_log_abs[i] + 2.0 * s[i].abs().ln();
            let term = self.weights_obs[i].signum() * (log_term - max_log).exp();
            let next = sum + term;
            compensation += if sum.abs() >= term.abs() {
                (sum - next) + term
            } else {
                (term - next) + sum
            };
            sum = next;
        }
        let normalized = sum + compensation;
        if normalized == 0.0 {
            return Ok(0.0);
        }
        let value = normalized.signum() * (max_log + normalized.abs().ln()).exp();
        if value.is_finite() {
            Ok(value)
        } else {
            Err(EstimationError::InvalidInput(
                "#784 signed observed quadratic is outside f64 range".to_string(),
            ))
        }
    }
}

impl BlockExcessTarget for Gam784BlockTarget<'_> {
    fn block_dim(&self) -> usize {
        self.block_lambdas.len()
    }

    fn rho_dim(&self) -> usize {
        self.lambdas.len()
    }

    fn block_curvatures(&self) -> &Array1<f64> {
        &self.block_lambdas
    }

    fn excess(&self, t: &Array1<f64>) -> f64 {
        self.single_node(t, false, false).excess
    }

    /// What the row surface rounds ([`ClosedRows::excess_band`],
    /// `Gam784BlockTarget::oracle_band`), and what the displacement
    /// `s = (X_t V_b) t` does: its entries round within `γ_{p+m}·(|X_t|·|V_b|·|t|)_i`
    /// (Higham, *ASNA* 2nd ed., §3.5, for the two products in turn). The same
    /// computed `s` enters every term, so a move `ε_i` in `s_i` moves the excess by
    /// `∂ΔF/∂s_i = ψ'(η̂_i + s_i) − ψ'(η̂_i) − W_i s_i` times it, to first order in
    /// `ε_i`. The three pieces cancel to `O(s_i²)` near the mode; the computed
    /// sensitivity carries their own rounding. Bounding the three moves apart, at
    /// `|ψ'(η̂_i + s_i)| + |ψ'(η̂_i)| + |W_i s_i|` against
    /// `γ_{p(m+1)}·Σ_j |x_ij|·‖δ‖∞`, made this term 99.7% of the composite rule's
    /// rounding floor on the log-capital-gain axis of the adult census fit
    /// (p = 96), and the rule refused.
    ///
    /// A row surface that does not evaluate returns `+∞`, which no bar passes.
    fn excess_rounding_band(&self, t: &Array1<f64>) -> f64 {
        let node = self.single_node(t, false, true);
        if node.excess.is_finite() { node.rounding_band } else { f64::INFINITY }
    }

    /// Zero: with `δ` held fixed in coefficient space, ρ reaches `ΔF` only
    /// through the mode `β̂(ρ)` (see the type's derivation), and that motion is
    /// the evaluator's mode channel, not an explicit one.
    fn excess_rho_gradient(&self, t: &Array1<f64>) -> Array1<f64> {
        assert_eq!(
            t.len(),
            self.block_dim(),
            "#784 block displacement length must match the block dimension"
        );
        Array1::<f64>::zeros(self.lambdas.len())
    }

    fn displaced_neg_score(&self, t: &Array1<f64>) -> Result<Array1<f64>, String> {
        self.single_node(t, true, false)
            .displaced_neg_score
            .ok_or_else(|| format!("#784 displaced score: a row does not evaluate at t = {t}"))
    }

    fn base_neg_score(&self) -> Result<Array1<f64>, String> {
        Ok(self.base_neg_score_at_mode.clone())
    }

    /// A node's result entry and displaced score, and a whole [`NodeScratch`]:
    /// the scratches are one per worker, but charging each node its own bounds
    /// any split of the batch.
    fn node_working_bytes(&self) -> Option<usize> {
        let n = self.eta_hat.len();
        n.checked_mul(4)?
            .checked_add(1)?
            .checked_mul(std::mem::size_of::<f64>())?
            .checked_add(std::mem::size_of::<BlockNodeEvaluation>())
    }

    fn excess_with_displaced_neg_score(&self, t: &Array1<f64>) -> (f64, Option<Array1<f64>>) {
        let node = self.single_node(t, true, false);
        (node.excess, node.displaced_neg_score)
    }

    fn excess_with_displaced_neg_score_batch(
        &self,
        draws: &Array2<f64>,
    ) -> Vec<(f64, Option<Array1<f64>>)> {
        self.node_batch(draws, true, false)
            .into_iter()
            .map(|node| (node.excess, node.displaced_neg_score))
            .collect()
    }

    fn excess_batch(&self, nodes: &Array2<f64>) -> Vec<f64> {
        self.node_batch(nodes, false, false)
            .into_iter()
            .map(|node| node.excess)
            .collect()
    }

    fn excess_band_and_displaced_neg_score_batch(
        &self,
        draws: &Array2<f64>,
    ) -> Vec<BlockNodeEvaluation> {
        self.node_batch(draws, true, true)
    }

    /// A one-axis block of a link whose row surface is defined only on `η > 0` (the
    /// reciprocal powers) or only on `η < 0` (a binomial's log link):
    /// [`crate::pirls::linear_predictor_domain`]. Along the axis
    /// `η_i(t) = η̂_i + xv_i·t` with `xv = A = X_t·v`, so each row with
    /// likelihood mass and `xv_i ≠ 0` ends the domain at `t_i = −η̂_i/xv_i`. The
    /// feasible interval is the intersection of those half-lines, which contains
    /// `t = 0` because the mode is feasible.
    fn axis_truncation(
        &self,
    ) -> Option<Box<dyn crate::estimate::reml::block_quadrature_contract::BlockAxisTruncation + '_>> {
        use gam_problem::EtaFeasibility;
        use crate::estimate::reml::block_quadrature_contract::BlockAxisCut;
        let domain = crate::pirls::linear_predictor_domain(&self.likelihood, &self.inverse_link);
        if self.block_dim() != 1 || domain == EtaFeasibility::Unrestricted {
            return None;
        }
        // The same `A` column the nodes displace the rows by, so each cut is
        // where the evaluated surface `η̂ + A t` itself leaves the domain.
        let xv = self.block_design.product.column(0).to_owned();
        let mut lower: Option<BlockAxisCut> = None;
        let mut upper: Option<BlockAxisCut> = None;
        let mut curvature = 0.0_f64;
        for (row, ((&slope, &eta), (&prior_weight, &weight))) in xv
            .iter()
            .zip(self.eta_hat.iter())
            .zip(self.prior_weights.iter().zip(self.weights_obs.iter()))
            .enumerate()
        {
            curvature += weight * slope * slope;
            if !(prior_weight > 0.0) || slope == 0.0 {
                continue;
            }
            let cut = BlockAxisCut {
                t: -eta / slope,
                row,
                row_slope: slope,
            };
            // A row that rises along `t` enters `η > 0` at its cut and leaves `η < 0` there.
            if (slope > 0.0) == (domain == EtaFeasibility::Positive) {
                if lower.is_none_or(|bound| cut.t > bound.t) {
                    lower = Some(cut);
                }
            } else if upper.is_none_or(|bound| cut.t < bound.t) {
                upper = Some(cut);
            }
        }
        Some(Box::new(BoundedDomainAxis {
            xv,
            curvature,
            base_neg_score: &self.base_neg_score_at_mode,
            lower,
            upper,
        }))
    }
}

/// The feasible interval of a one-axis [`Gam784BlockTarget`] on one side of `η = 0`.
struct BoundedDomainAxis<'a> {
    /// `X_t·v`, the per-row displacement per unit `t`.
    xv: Array1<f64>,
    /// `Σ_i W_i xv_i²`, the curvature the Taylor remainder subtracts.
    curvature: f64,
    base_neg_score: &'a Array1<f64>,
    lower: Option<crate::estimate::reml::block_quadrature_contract::BlockAxisCut>,
    upper: Option<crate::estimate::reml::block_quadrature_contract::BlockAxisCut>,
}

impl crate::estimate::reml::block_quadrature_contract::BlockAxisTruncation for BoundedDomainAxis<'_> {
    fn lower(&self) -> Option<crate::estimate::reml::block_quadrature_contract::BlockAxisCut> {
        self.lower
    }

    fn upper(&self) -> Option<crate::estimate::reml::block_quadrature_contract::BlockAxisCut> {
        self.upper
    }

    /// `∂ΔF/∂t = xvᵀ(ψ'(η̂ + xv·t) − ψ'(η̂)) − (Σ_i W_i xv_i²)·t`, the derivative of
    /// the row Taylor remainder along the axis.
    fn excess_slope(&self, t: f64, displaced_neg_score: &Array1<f64>) -> f64 {
        let score_change: f64 = self
            .xv
            .iter()
            .zip(displaced_neg_score.iter().zip(self.base_neg_score.iter()))
            .map(|(slope, (displaced, base))| slope * (displaced - base))
            .sum();
        score_change - self.curvature * t
    }
}

#[cfg(test)]
mod block_target_tests {
    use super::*;
    use ndarray::{Array2, Axis, array, concatenate};

    fn target(
        x: &Array2<f64>,
        block_vecs: Array2<f64>,
        eta_hat: Array1<f64>,
        weights_obs: Array1<f64>,
        y: Array1<f64>,
        response: ResponseFamily,
        link: StandardLink,
    ) -> Gam784BlockTarget<'_> {
        let inverse_link = InverseLink::Standard(link);
        let likelihood =
            GlmLikelihoodSpec::canonical(LikelihoodSpec::new(response, inverse_link.clone()));
        let prior_weights = Array1::<f64>::ones(eta_hat.len());
        let base_rows = crate::pirls::deviance_eta_rows_with_log_measure_scale(
            y.view(),
            &eta_hat,
            &likelihood,
            &inverse_link,
            prior_weights.view(),
            0.0,
        )
        .expect("base rows");
        let base_half: Vec<f64> = base_rows.iter().map(|row| row.half_deviance).collect();
        let closed_rows = ClosedRows::new(
            &likelihood,
            &inverse_link,
            eta_hat.view(),
            y.view(),
            prior_weights.view(),
            1.0,
        );
        Gam784BlockTarget {
            x_transformed: x,
            block_lambdas: Array1::ones(block_vecs.ncols()),
            block_design: Gam784BlockDesign::new(x, &block_vecs),
            block_vecs,
            weights_obs_log_abs: weights_obs.mapv(|weight| weight.abs().ln()),
            weights_obs,
            closed_rows: closed_rows.map(Arc::new),
            row_measures: crate::pirls::DevianceRowMeasure::rows(prior_weights.view(), 0.0),
            y,
            prior_weights,
            likelihood,
            inverse_link,
            phi: 1.0,
            penalty_scores: Arc::new(Vec::new()),
            penalties: &[],
            lambdas: Vec::new(),
            base_scaled_half_deviance: crate::pirls::stable_finite_signed_sum(&base_half, "base")
                .expect("base half-deviance"),
            base_absolute_half_deviance: base_half.iter().map(|value| value.abs()).sum(),
            base_neg_score_at_mode: base_rows.iter().map(|row| row.eta_score).collect(),
            eta_hat,
        }
    }

    /// `(x, η̂, w, y)` of 64 yes/no rows, each of them `copies` times.
    fn yes_no_rows(copies: usize) -> (Array2<f64>, Array1<f64>, Array1<f64>, Array1<f64>) {
        let x = Array2::from_shape_fn((64 * copies, 3), |(i, j)| {
            let u = ((i % 64) as f64 + 0.5) / 64.0;
            [1.0, 2.0 * u - 1.0, (3.0 * u).sin()][j]
        });
        let eta_hat = x.dot(&array![-0.3, 1.2, 0.7]);
        let weights = eta_hat.mapv(|eta: f64| 1.0 / ((1.0 + eta.exp()) * (1.0 + (-eta).exp())));
        let y = Array1::from_shape_fn(64 * copies, |i| if (i % 64) * 7 % 5 < 2 { 1.0 } else { 0.0 });
        (x, eta_hat, weights, y)
    }

    fn two_directions() -> Array2<f64> {
        array![[0.6, 0.0], [0.8, 0.0], [0.0, 1.0]]
    }

    /// `s²` overflows in the first case. In the second a term is subnormal and summed on a scale.
    #[test]
    fn the_observed_quadratic_leaves_no_range() {
        let x = Array2::<f64>::zeros((2, 1));
        let of = |weights: Array1<f64>, s: Array1<f64>| {
            let (block, zeros) = (Array2::zeros((1, 1)), Array1::zeros(2));
            let (response, link) = (ResponseFamily::Poisson, StandardLink::Log);
            target(&x, block, zeros.clone(), weights, zeros, response, link)
                .observed_quadratic(s.view())
        };
        let tiny = 1.0e-320_f64;
        let exact = (tiny * 1.0e200) * 1.0e200 - (tiny * 5.0e199) * 5.0e199;
        for (weights, s, exact) in [
            (array![tiny, -tiny], array![1.0e200, 5.0e199], exact),
            (array![1.0e-300, -0.5], array![1.0e-5, 3.0], -4.5),
        ] {
            let found = of(weights, s).expect("a finite sum");
            assert!((found / exact - 1.0).abs() <= 8.0 * f64::EPSILON, "{found:e}, not {exact:e}");
        }
        assert!(of(array![1.0e-300, -0.5], array![f64::INFINITY, 3.0]).is_err());
    }

    /// Three families have rows in closed form. Every other goes through the row deviances, and
    /// both have to give the same within their stated rounding.
    #[test]
    fn closed_form_rows_match_the_row_deviances() {
        let nodes = array![[0.0, 0.4, -1.1, 2.0, 1e-4], [0.0, -0.7, 0.3, 1.5, -3e-4]];
        for (response, link) in [
            (ResponseFamily::Binomial, StandardLink::Logit),
            (ResponseFamily::Binomial, StandardLink::Probit),
            (ResponseFamily::Poisson, StandardLink::Log),
        ] {
            let (x, eta_hat, mut weights, y) = yes_no_rows(3);
            if matches!(response, ResponseFamily::Poisson) {
                weights = eta_hat.mapv(f64::exp);
            }
            let mut target = target(&x, two_directions(), eta_hat, weights, y, response, link);
            let closed = target.excess_band_and_displaced_neg_score_batch(&nodes);
            assert!(target.closed_rows.take().is_some());
            let summed = target.excess_band_and_displaced_neg_score_batch(&nodes);
            for (closed, summed) in closed.iter().zip(&summed) {
                assert!(
                    (closed.excess - summed.excess).abs()
                        <= closed.rounding_band + summed.rounding_band,
                    "{link:?}: {:e} against {:e} ± {:e}",
                    closed.excess,
                    summed.excess,
                    summed.rounding_band
                );
                // A canonical row cancels less, a probit row as much.
                let probit = matches!(link, StandardLink::Probit);
                assert!(probit || closed.rounding_band <= summed.rounding_band, "{link:?}");
                let [ours, theirs] = [closed, summed]
                    .map(|node| node.displaced_neg_score.as_ref().expect("a score"));
                for (ours, theirs) in ours.iter().zip(theirs) {
                    let allowed = 1e-13 * theirs.abs().max(1.0);
                    assert!((ours - theirs).abs() <= allowed, "{link:?}: {ours:e}, {theirs:e}");
                }
            }
        }
    }

    /// The sums behind `ΔF` are compensated, so its band grows with their size, not with the number
    /// of rows. A column that the block does not move adds exact zeros. On 39,000 rows and 96
    /// columns either mistake put a floor of 2.5e-7 under an axis that has to resolve to 1.5e-9
    /// (#784).
    #[test]
    fn the_rounding_band_grows_only_with_the_sums() {
        let (copies, unmoved) = (512, 5);
        let (x, eta_hat, weights, y) = yes_no_rows(1);
        let (x_many, eta_many, weights_many, y_many) = yes_no_rows(copies);
        let large = Array2::from_shape_fn((64, unmoved), |(i, j)| 1e4 * ((i * (j + 4)) as f64).sin());
        let x_wide = concatenate![Axis(1), x, large];
        let wide_directions = concatenate![Axis(0), two_directions(), Array2::zeros((unmoved, 2))];
        let (binomial, logit) = (|| ResponseFamily::Binomial, StandardLink::Logit);
        let many = target(
            &x_many, two_directions(), eta_many, weights_many, y_many, binomial(), logit,
        );
        let wide = target(
            &x_wide, wide_directions, eta_hat.clone(), weights.clone(), y.clone(), binomial(), logit,
        );
        let one = target(&x, two_directions(), eta_hat, weights, y, binomial(), logit);

        let r = copies as f64;
        let longer_sum = 1.0 + gam_linalg::roundoff::accumulation_growth(x_many.nrows());
        let longer_product = (3 + unmoved + 2) as f64 / (3 + 2) as f64;
        for t in [array![0.4, -0.7], array![-1.1, 0.3], array![2.0, 1.5]] {
            let [band, band_many, band_wide] =
                [&one, &many, &wide].map(|target| target.excess_rounding_band(&t));
            assert!(band.is_finite() && band > 0.0, "{band:e} at {t}");
            assert!(band_many <= r * band * longer_sum, "{band_many:e} from {band:e} at {t}");
            assert!(band_wide <= longer_product * band, "{band_wide:e} from {band:e} at {t}");
            let gap = (many.excess(&t) - r * one.excess(&t)).abs();
            assert!(gap <= band_many + r * band, "{gap:e} at {t}");
        }
    }

    /// `ΔF = F(β̂+δ) − F(β̂) − ½δᵀHδ` at an exact mode: for the score `g` the penalty
    /// `S = ggᵀ/(−g·β̂)` gives `Sβ̂ = −g`. The penalty scores that the target is given are `1e12`
    /// times a residue of `3e-15`, as a strength at its bound leaves them. Read into `ΔF` they
    /// would add `3e-3·δ`, which once stopped the search of a nearly separated fit.
    #[test]
    fn the_excess_is_its_definition_and_reads_no_penalty_score() {
        let x = array![[1.0, 0.2], [1.0, -0.7], [1.0, 1.3], [1.0, 0.4], [1.0, -1.1], [1.0, 0.9]];
        let y = array![3.0, 0.0, 6.0, 2.0, 1.0, 4.0];
        let beta_hat = array![0.3, 0.1];
        let eta_hat = x.dot(&beta_hat);
        let mu = eta_hat.mapv(f64::exp);
        let g = x.t().dot(&(&mu - &y));
        let along = -g.dot(&beta_hat);
        assert!(along > 0.0, "the penalty is not positive");
        let penalty = Array2::from_shape_fn((2, 2), |(a, b)| g[a] * g[b] / along);
        let half_deviance = |beta: &Array1<f64>| -> f64 {
            let rows = x.dot(beta).into_iter().zip(&y).map(|(eta, &y): (f64, &f64)| {
                let own = if y > 0.0 { y * (y.ln() - eta) } else { 0.0 };
                own - y + eta.exp()
            });
            rows.sum()
        };
        let objective =
            |beta: &Array1<f64>| half_deviance(beta) + 0.5 * beta.dot(&penalty.dot(beta));
        let h = x.t().dot(&Array2::from_diag(&mu).dot(&x)) + &penalty;

        let (poisson, log) = (ResponseFamily::Poisson, StandardLink::Log);
        let mut target =
            target(&x, Array2::eye(2), eta_hat, mu.clone(), y.clone(), poisson, log);
        target.penalty_scores = Arc::new(vec![array![3.0e-15, -3.0e-15]]);
        target.lambdas = vec![1.0e12];
        let draws = array![[0.4, -0.25, 0.05], [-0.3, 0.6, 0.02]];
        let nodes = target.excess_band_and_displaced_neg_score_batch(&draws);
        for (t, node) in draws.columns().into_iter().zip(nodes) {
            let t = t.to_owned();
            let moved = objective(&(&beta_hat + &t)) - objective(&beta_hat);
            let definition = moved - 0.5 * t.dot(&h.dot(&t));
            let allowed = 1.0e-12 * definition.abs().max(1.0) + node.rounding_band;
            let gap = (node.excess - definition).abs();
            assert!(gap <= allowed, "{:e}, not {definition:e} at {t}", node.excess);
            assert!(target.excess_rho_gradient(&t).iter().all(|&slope| slope == 0.0));
        }
    }
}
