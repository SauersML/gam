use super::*;

// ---------------------------------------------------------------------------
// Isometry penalty
// ---------------------------------------------------------------------------

/// Per-observation behavioral-metric field `W_n ∈ ℝ^{p × p}`, stored in
/// **low-rank factored form** `W_n = U_n U_n^T` with `U_n ∈ ℝ^{p × r_n}`.
///
/// The canonical coordinate is the one where one unit of motion in `t` is one
/// unit of behavioral change in the output space, so the `W_n` weighting is
/// load-bearing: the pullback metric is `g_n = J_n^T W_n J_n`. Storing as
/// `U_n` lets every contraction in this module run in
/// `(J^T U_n)(U_n^T J)` order, which is `O(p · r · d + r · d²)` per row — we
/// **never** materialize the `p × p` `W_n`, which is essential when `p`
/// (number of observation channels) is large but rank is small (e.g. one or
/// two behavioral dimensions per latent observation).
///
/// `Identity` is the gauge-fix default and corresponds to `U_n = I_p` so the
/// pullback reduces to the standard `J_n^T J_n`. `Factored` stores the
/// per-row `U_n` blocks contiguously: every row's factor is `p × rank`, and
/// rows may share the same rank (uniform-rank case) or vary if the field is
/// data-driven. For the uniform-rank case the storage is
/// `(n_obs, p * rank)` row-major.
#[derive(Clone)]
pub enum WeightField {
    /// `W_n = I_p` for every `n`. Reduces to the bare pullback `J^T J`.
    Identity,
    /// Per-row low-rank factor `U_n ∈ ℝ^{p × rank}`. Storage layout: a
    /// `(n_obs, p * rank)` row-major matrix where row `n` packs `U_n` in
    /// column-major-within-row order `U_n[i, k] = u[n, i * rank + k]`.
    Factored {
        u: Arc<Array2<f64>>,
        rank: usize,
        p_out: usize,
    },
}

impl std::fmt::Debug for WeightField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WeightField::Identity => f.write_str("Identity"),
            WeightField::Factored { u, rank, p_out } => f
                .debug_struct("Factored")
                .field("shape", &format_args!("{}×{}", u.nrows(), u.ncols()))
                .field("rank", rank)
                .field("p_out", p_out)
                .finish(),
        }
    }
}

impl WeightField {
    /// Apply `U_n^T J_n` for a specific row, given both the row's `J_n` flat
    /// `(p * d)` slice and the row's `U_n` flat `(p * rank)` slice. Returns
    /// the `(rank × d)` matrix and its row count.
    pub fn project_jac_row_with_u(
        u_row: &[f64],
        jac_row: &[f64],
        p: usize,
        rank: usize,
        d: usize,
    ) -> Array2<f64> {
        // M[k, a] = Σ_i U[i, k] · J[i, a].
        let mut m = Array2::<f64>::zeros((rank, d));
        for k in 0..rank {
            for a in 0..d {
                let mut s = 0.0;
                for i in 0..p {
                    s += u_row[i * rank + k] * jac_row[i * d + a];
                }
                m[[k, a]] = s;
            }
        }
        m
    }
}

/// Choice of reference Riemannian metric `g^ref(t)` on the latent manifold.
///
/// `Euclidean` is the natural default: the reference metric is `I_d`, so the
/// penalty pulls the decoder toward locally-isometric (length-preserving)
/// behavior. `UserSupplied` lets the caller hand in a `(n_obs, d, d)` jet of
/// per-row reference metrics (useful for warm-starting from a chart of a
/// pre-fit GP-LVM).
#[derive(Clone)]
pub enum IsometryReference {
    Euclidean,
    UserSupplied(Arc<Array2<f64>>), // (n_obs, d*d) row-major flattened
}

impl std::fmt::Debug for IsometryReference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IsometryReference::Euclidean => f.write_str("Euclidean"),
            IsometryReference::UserSupplied(a) => f
                .debug_tuple("UserSupplied")
                .field(&format_args!("{}×{}", a.nrows(), a.ncols()))
                .finish(),
        }
    }
}

/// Isometry-to-reference penalty (canonical-coordinate gauge term).
///
/// Lives on ext-coords: the target slice is a row of the `LatentCoordValues` flat
/// vector (row-major `n_obs × d`). Owns one ρ-axis (`log μ_iso`).
///
/// Penalizes `½ μ Σ_n ‖g_n(t) − g^ref(t_n)‖²_F`, where the pullback metric
/// at row `n` is
///
/// ```text
///   g_n = J_n^T W_n J_n,    J_n ∈ ℝ^{p × d}
/// ```
///
/// and `W_n` is a per-row low-rank PSD behavioral metric stored as
/// `W_n = U_n U_n^T` with `U_n ∈ ℝ^{p × r}`. The canonical-coordinate
/// statement is "one unit of motion in `t` ↦ one unit of behavioral change",
/// so the `W_n` weighting is load-bearing.
///
/// In the SAE objective this is the extension-coordinate gauge fix: it prevents
/// the latent chart from absorbing arbitrary smooth reparameterizations of the
/// decoder manifold. ARD, sparsity, or rank penalties can then select axes or
/// structure in a chart whose metric scale is pinned.
///
/// **Contraction order invariant.** Every place this struct touches `W_n`,
/// the contraction is `(J^T U_n)(U_n^T J)` — never `J^T W_n J` with `W_n`
/// materialized as `p × p`. Concretely we form `M_n = U_n^T J_n ∈ ℝ^{r × d}`
/// once and then `g_n = M_n^T M_n` (`d × d`). Cost per row:
/// `O(p · r · d + r · d²)`, independent of `p²`.
///
/// **When to use.** Whenever a `LatentCoord` block is in play without an
/// auxiliary variable (`AuxPrior`) to break the diffeomorphism gauge. Fixes
/// the audit finding that ARD is not a standalone gauge fix. With a Euclidean
/// reference, the penalty pulls the decoder toward a local isometry, which is
/// enough to make the inner Hessian on `t` full-rank and the IFT well-defined.
///
/// **Math.** Let `J_n ∈ ℝ^{p × d}` be the local decoder Jacobian. Then
/// `g_n = J_n^T W_n J_n` and the penalty is
/// `½ μ Σ_n ‖J_n^T W_n J_n − g^ref_n‖²_F`. Analytic gradient w.r.t. `t_n`:
///
/// ```text
///   ∂P/∂t_{n,c}
///     = μ Σ_{a,b} (g_n − g^ref_n)_{ab}
///         [ H_{n,:,a,c}^T W_n J_{n,:,b}
///           + J_{n,:,a}^T W_n H_{n,:,b,c} ],
///   H_{n,i,a,c} = ∂J_{n,i,a}/∂t_{n,c}.
/// ```
///
/// Gotchas:
///
/// * The penalty is a function of the decoder jets its owner installs, never of
///   the target directly: `value` reads `J`, `grad_target` and the Gauss-Newton
///   majorizer also `H = ∂J/∂t`, and the exact `hvp` also `K = ∂H/∂t`.
///   [`Self::evaluation_state_precondition`] names a missing or misshapen jet,
///   and every evaluation route installs the jets or checks it first. An
///   evaluation without the jets it reads is an owner bug and panics; it never
///   returns a zero penalty.
/// * The exact Hessian includes a residual-curvature term requiring the third
///   decoder jet. REML/PIRLS curvature should prefer the Gauss-Newton PSD
///   majorizer when a positive curvature block is required.
/// * `W_n` is a metric weight, not a scalar confidence. Changing it changes the
///   canonical units of latent motion.
///
/// The per-row Jacobian `J_n` is exactly the radial-derivative jet
/// `design_gradient_wrt_t` already computes for `LatentCoordValues`; its
/// motion `H = ∂J/∂t` and the third jet `K = ∂H/∂t` are decoder jets the owner
/// installs ([`Self::refresh_caches`] / [`Self::set_third_decoder_derivative`]).
/// A finite-difference oracle for the docstring is
/// to central-difference `value(t ± h e_j)` against `grad_target(t)[j]`;
/// the analytic value follows the oracle until finite-difference
/// cancellation dominates. No autograd needed.
///
/// `μ = exp(ρ_iso)` is REML-selectable as one extra ρ axis.
///
/// `jacobian_cache_slot` and `jacobian_second_cache_slot` are interior-mutable
/// (`RwLock<Option<Arc<…>>>`) so the SAE outer loop can refresh them in place
/// each step without needing `&mut self` on the registry-held penalty (see
/// `refresh_caches` and `crate::terms::sae::manifold::refresh_isometry_caches_from_atom`).
/// Readers go through the [`Self::jacobian_cache`] / [`Self::jacobian_second_cache`]
/// accessors, which take the read lock briefly and clone the inner `Arc`
/// (refcount bump — no payload copy). Writers go through [`Self::refresh_caches`].
#[derive(Debug)]
pub struct IsometryPenalty {
    pub target: PsiSlice,
    pub reference: IsometryReference,
    /// Index of this penalty's strength `log μ_iso` inside the *local* rho
    /// view this penalty receives. Always `0` for now (single owned axis).
    pub rho_index: usize,
    /// Cached Jacobian `J ∈ ℝ^{n_obs × p × d}`, flattened row-major
    /// `(n_obs, p*d)`. The owning driver refreshes this each IFT outer step
    /// before invoking `value` / `grad_target`; in operator-only call sites
    /// (Hessian-vector products) the cache must be live. Access through
    /// [`Self::jacobian_cache`] / [`Self::refresh_caches`].
    pub jacobian_cache_slot: RwLock<Option<Arc<Array2<f64>>>>,
    /// Optional cached per-row Jacobian *second derivative*
    /// `H_n ∈ ℝ^{p × d × d}`, flattened row-major as `(n_obs, p*d*d)`.
    /// `H_n[i, a, c] = ∂J_n[i, a] / ∂t_{n, c}`. It must be installed for
    /// exact isometry gradient/HVP calls. Access through [`Self::jacobian_second_cache`] /
    /// [`Self::set_jacobian_second_cache`].
    pub jacobian_second_cache_slot: RwLock<Option<Arc<Array2<f64>>>>,
    /// Optional cached per-row Jacobian *third derivative*
    /// `K_n ∈ ℝ^{p × d × d × d}`, stored as an `Array3` with shape
    /// `(n_obs, p, d * d * d)` where the third axis packs `(a, c, d)` in
    /// row-major order `((a * d) + c) * d + dd`. `hvp` uses the full
    /// residual-curvature Hessian (proposal §4(b)):
    ///   B_{ab,cd} = K_{a,cd}^T W J_b + H_{a,c}^T W H_{b,d}
    ///             + H_{a,d}^T W H_{b,c} + J_a^T W K_{b,cd}.
    /// It must be installed for analytic `hvp` calls. Interior-mutable (mirrors
    /// `jacobian_second_cache_slot`) so the SAE outer loop can refresh `K` in
    /// place each step. Access through [`Self::third_decoder_derivative`] /
    /// [`Self::set_third_decoder_derivative`].
    pub third_decoder_derivative_slot: RwLock<Option<Arc<ndarray::Array3<f64>>>>,
    /// Output dimensionality `p` (column count of each per-row Jacobian).
    pub p_out: usize,
    /// Per-row behavioral metric in low-rank factored form. Defaults to
    /// `Identity` (the unweighted `J^T J` pullback). When `Factored`, all
    /// `g_n` contractions are done via `M_n = U_n^T J_n` (`r × d`), keeping
    /// memory and FLOPs scaling at `O(p · r · d)` per row instead of
    /// `O(p²)` per row.
    pub weight: WeightField,
    pub scalar_weight: f64,
    /// Whether the log-strength is an outer coordinate (#4291). Always `false`:
    /// [`Self::with_learnable_weight`] refuses. `∂P/∂ρ_iso = P ≥ 0` for every
    /// target, so without a prior normalizer the outer minimizer has no
    /// interior optimum in `ρ_iso` and can only walk it to the lower face,
    /// where the gauge this penalty exists to fix is effectively absent while
    /// the fit still reports convergence. The isometry energy's normalizer is
    /// an integral in METRIC space (over the pullback `JᵀWJ`), not over the
    /// latent coordinates this penalty's `value` integrates, so it is not a
    /// term this module can form.
    learnable_weight: bool,
}

struct IsometryHvpState {
    d: usize,
    n_obs: usize,
    p: usize,
    jac2: Arc<Array2<f64>>,
    jac3: Arc<ndarray::Array3<f64>>,
    metric: IsometryMetricState,
    wj_rows: Vec<Array2<f64>>,
}

#[derive(Debug, Clone)]
struct IsometryMetricState {
    g: Array2<f64>,
    residual: Array2<f64>,
    metric_grad: Array2<f64>,
    normalizer: f64,
    trace_denominator: f64,
    residual_dot_g: f64,
}

impl IsometryMetricState {
    fn residual_direction(&self, delta_g: ArrayView2<'_, f64>, d: usize) -> (Array2<f64>, f64) {
        let n_obs = self.g.nrows();
        let dd = d * d;
        let mut delta_trace_sum = 0.0;
        for n in 0..n_obs {
            for a in 0..d {
                delta_trace_sum += delta_g[[n, a * d + a]];
            }
        }
        let delta_normalizer = delta_trace_sum / self.trace_denominator;
        let inv_norm = 1.0 / self.normalizer;
        let inv_norm_sq = inv_norm * inv_norm;
        let mut delta_residual = Array2::<f64>::zeros((n_obs, dd));
        for n in 0..n_obs {
            for k in 0..dd {
                delta_residual[[n, k]] =
                    delta_g[[n, k]] * inv_norm - self.g[[n, k]] * delta_normalizer * inv_norm_sq;
            }
        }
        (delta_residual, delta_normalizer)
    }

    fn metric_grad_direction(&self, delta_g: ArrayView2<'_, f64>, d: usize) -> Array2<f64> {
        let n_obs = self.g.nrows();
        let dd = d * d;
        let (delta_residual, delta_normalizer) = self.residual_direction(delta_g, d);
        let mut delta_residual_dot_g = 0.0;
        for n in 0..n_obs {
            for k in 0..dd {
                delta_residual_dot_g += delta_residual[[n, k]] * self.g[[n, k]];
                delta_residual_dot_g += self.residual[[n, k]] * delta_g[[n, k]];
            }
        }
        let inv_norm = 1.0 / self.normalizer;
        let inv_norm_sq = inv_norm * inv_norm;
        let delta_trace_coeff = delta_residual_dot_g * inv_norm_sq / self.trace_denominator
            - 2.0 * self.residual_dot_g * delta_normalizer * inv_norm_sq * inv_norm
                / self.trace_denominator;
        let mut out = Array2::<f64>::zeros((n_obs, dd));
        for n in 0..n_obs {
            for a in 0..d {
                for b in 0..d {
                    let k = a * d + b;
                    let mut value = delta_residual[[n, k]] * inv_norm
                        - self.residual[[n, k]] * delta_normalizer * inv_norm_sq;
                    if a == b {
                        value -= delta_trace_coeff;
                    }
                    out[[n, k]] = value;
                }
            }
        }
        out
    }
}

/// Average trace per latent dimension `(1 / (N d)) Σ_n tr(m_n)` of a flattened
/// `(n_obs, d*d)` row-major metric field. Shared by the decoder normalizer
/// `gbar` and the reference normalizer `gref_bar`, so a decoder metric that is
/// exactly proportional to a reference of arbitrary scale gives a zero residual.
fn average_trace_per_dim(m: ArrayView2<'_, f64>, n_obs: usize, d: usize) -> f64 {
    let denom = (n_obs * d) as f64;
    let mut trace_sum = 0.0;
    for n in 0..n_obs {
        for a in 0..d {
            trace_sum += m[[n, a * d + a]];
        }
    }
    trace_sum / denom
}

fn isometry_dg_entry(
    jac2: ArrayView2<'_, f64>,
    wj: ArrayView2<'_, f64>,
    n: usize,
    d: usize,
    p: usize,
    a: usize,
    b: usize,
    c: usize,
) -> f64 {
    let mut s = 0.0;
    for i in 0..p {
        s += jac2[[n, (i * d + a) * d + c]] * wj[[i, b]];
        s += wj[[i, a]] * jac2[[n, (i * d + b) * d + c]];
    }
    s
}

fn isometry_row_delta_g(
    jac2: ArrayView2<'_, f64>,
    wj: ArrayView2<'_, f64>,
    v: ArrayView1<'_, f64>,
    n: usize,
    d: usize,
    p: usize,
) -> Array2<f64> {
    let mut delta_g = Array2::<f64>::zeros((d, d));
    for a in 0..d {
        for b in 0..d {
            let mut s = 0.0;
            for c in 0..d {
                s += isometry_dg_entry(jac2, wj, n, d, p, a, b, c) * v[n * d + c];
            }
            delta_g[[a, b]] = s;
        }
    }
    delta_g
}

/// How far an isometry evaluation differentiates, which fixes the decoder jets
/// it reads: the value reads `J`, the target gradient and the Gauss-Newton
/// majorizer also `H = ∂J/∂t`, and the exact Hessian also `K = ∂H/∂t`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsometryEvaluationOrder {
    Value,
    Gradient,
    Hessian,
}

/// The decoder Jacobian read after `IsometryPenalty::require_evaluation_state`
/// has established that it is installed and dimensioned.
const INSTALLED_JACOBIAN: &str =
    "the isometry evaluation precondition established an installed, dimensioned decoder Jacobian";

/// The decoder jets `H`/`K` read after `IsometryPenalty::require_evaluation_state`
/// has established that the order being evaluated has them installed and dimensioned.
const INSTALLED_JETS: &str =
    "the isometry evaluation precondition established installed, dimensioned decoder jets H/K";

impl IsometryPenalty {
    #[must_use]
    pub fn new_euclidean(target: PsiSlice, p_out: usize) -> Self {
        Self {
            target,
            reference: IsometryReference::Euclidean,
            rho_index: 0,
            jacobian_cache_slot: RwLock::new(None),
            jacobian_second_cache_slot: RwLock::new(None),
            third_decoder_derivative_slot: RwLock::new(None),
            p_out,
            weight: WeightField::Identity,
            scalar_weight: 1.0,
            learnable_weight: false,
        }
    }

    /// Refuse a learnable isometry strength: the energy's normalizer lives in
    /// metric space, not in the latent coordinates it is integrated over
    /// (#4291).
    #[must_use = "invalid learnable-weight requests must be handled"]
    pub fn with_learnable_weight(self) -> Result<Self, String> {
        Err(format!(
            "isometry cannot own a learnable strength: ∂P/∂ρ_iso = P ≥ 0 at every target,              and the prior mass that would make the optimum interior is an integral over              the pullback metric JᵀWJ rather than over the latent coordinates this value              is a function of. Selecting μ_iso against the unnormalized energy sends it to              the lower face, removing the gauge fix the penalty exists for while the fit              still certifies (p_out = {}, scalar_weight = {})",
            self.p_out, self.scalar_weight
        ))
    }

    /// Whether the isometry strength is an outer coordinate. Structurally
    /// `false`.
    #[must_use]
    pub fn learns_weight(&self) -> bool {
        self.learnable_weight
    }

    /// Effective isometry strength: the `scalar_weight` field, or
    /// `scalar_weight · exp(ρ_iso)` if a strength coordinate is ever admitted.
    fn strength(&self, rho: ArrayView1<'_, f64>) -> f64 {
        if self.learnable_weight {
            validated_learnable_weight(self.scalar_weight, rho[self.rho_index])
        } else {
            self.scalar_weight
        }
    }

    /// Read-side accessor: takes the read lock briefly and clones the inner
    /// `Arc` (refcount bump only; no payload copy). Returns `None` when the
    /// cache has not been refreshed yet. Internally panics on poisoned lock
    /// — the lock only wraps an `Option<Arc<…>>`, so the write side cannot
    /// leave it in an invariant-violating state.
    #[must_use]
    pub fn jacobian_cache(&self) -> Option<Arc<Array2<f64>>> {
        self.jacobian_cache_slot
            .read()
            .expect("IsometryPenalty::jacobian_cache_slot poisoned")
            .clone()
    }

    /// Read the Jacobian cache under the *dimensional identity*
    /// `(latent_dim, p_out)` of the atom currently being evaluated.
    ///
    /// The cache is interior-mutable and refreshed **per atom** (see
    /// [`Self::refresh_caches`] and
    /// `sae::manifold::refresh_isometry_caches_from_atom`). In a heterogeneous
    /// SAE whose atoms have *mixed* latent dimensions (e.g. the standard zoo
    /// `dims = [1,1,2,2,2,2,2,1]`) the slot can transiently hold a Jacobian
    /// built for a **different** atom's `latent_dim` — its column count is
    /// `p_out · d'` for that atom's `d'`, not this atom's `d`. Reshaping such a
    /// cache at the wrong `d` would silently corrupt every downstream `J`
    /// contraction (`projected_jacobian_row` / `weighted_jacobian_row`) or trip
    /// the [`Self::pullback_metric`] shape invariant (`assert_eq!(jac.ncols(),
    /// p·d)`) with a hard panic (issue #2294).
    ///
    /// The cache's built-for `latent_dim` is recoverable from its own shape:
    /// with `p_out` fixed on the penalty, `ncols() == p_out · d_cache`. We
    /// Per-atom SAE evaluation clones the registry descriptor, retargets it,
    /// and refreshes that clone before any read, so a mismatched live cache is
    /// an ownership/refresh invariant violation, not missing optional data.
    /// Silently converting it to `None` would disable the isometry penalty and
    /// change the fitted objective. Keep the mismatch hard: every caller sees
    /// either no cache at all or a cache with the exact requested identity.
    fn dimensioned_jacobian_cache(
        &self,
        method: &str,
        latent_dim: usize,
    ) -> Option<Arc<Array2<f64>>> {
        let jac = self.jacobian_cache()?;
        let expected = self
            .p_out
            .checked_mul(latent_dim)
            .expect("IsometryPenalty Jacobian dimensional identity overflow");
        assert_eq!(
            jac.ncols(),
            expected,
            "IsometryPenalty::{method} stale cross-atom Jacobian cache: cache has {} columns, \
             but this per-atom evaluation requires p_out {} × latent_dim {} = {}; the owner \
             must clone, retarget, and refresh the penalty before evaluation",
            jac.ncols(),
            self.p_out,
            latent_dim,
            expected,
        );
        Some(jac)
    }

    /// Read-side accessor for the per-row Jacobian second derivative.
    /// Mirrors [`Self::jacobian_cache`].
    #[must_use]
    pub fn jacobian_second_cache(&self) -> Option<Arc<Array2<f64>>> {
        self.jacobian_second_cache_slot
            .read()
            .expect("IsometryPenalty::jacobian_second_cache_slot poisoned")
            .clone()
    }

    /// Per-step refresh entry point. Takes `&self` (no `&mut`) so the SAE
    /// outer loop can install fresh caches on an `Arc<IsometryPenalty>` held
    /// in the analytic-penalty registry without disturbing the surrounding
    /// dispatcher. Pass `None` for either argument to clear that cache (an
    /// evaluation that reads it is then refused by name, see
    /// [`Self::evaluation_state_precondition`]).
    pub fn refresh_caches(&self, jac: Option<Arc<Array2<f64>>>, jac2: Option<Arc<Array2<f64>>>) {
        *self
            .jacobian_cache_slot
            .write()
            .expect("IsometryPenalty::jacobian_cache_slot poisoned") = jac;
        *self
            .jacobian_second_cache_slot
            .write()
            .expect("IsometryPenalty::jacobian_second_cache_slot poisoned") = jac2;
    }

    /// In-place writer for just the Jacobian second-derivative cache.
    pub fn set_jacobian_second_cache(&self, jac2: Option<Arc<Array2<f64>>>) {
        *self
            .jacobian_second_cache_slot
            .write()
            .expect("IsometryPenalty::jacobian_second_cache_slot poisoned") = jac2;
    }

    /// Read-side accessor for the per-row Jacobian third derivative `K`.
    /// Mirrors [`Self::jacobian_second_cache`].
    #[must_use]
    pub fn third_decoder_derivative(&self) -> Option<Arc<ndarray::Array3<f64>>> {
        self.third_decoder_derivative_slot
            .read()
            .expect("IsometryPenalty::third_decoder_derivative_slot poisoned")
            .clone()
    }

    /// In-place writer for just the Jacobian third-derivative cache `K`.
    pub fn set_third_decoder_derivative(&self, jac3: Option<Arc<ndarray::Array3<f64>>>) {
        *self
            .third_decoder_derivative_slot
            .write()
            .expect("IsometryPenalty::third_decoder_derivative_slot poisoned") = jac3;
    }
}

impl Clone for IsometryPenalty {
    fn clone(&self) -> Self {
        Self {
            target: self.target.clone(),
            reference: self.reference.clone(),
            rho_index: self.rho_index,
            jacobian_cache_slot: RwLock::new(self.jacobian_cache()),
            jacobian_second_cache_slot: RwLock::new(self.jacobian_second_cache()),
            third_decoder_derivative_slot: RwLock::new(self.third_decoder_derivative()),
            p_out: self.p_out,
            weight: self.weight.clone(),
            scalar_weight: self.scalar_weight,
            learnable_weight: self.learnable_weight,
        }
    }
}

impl IsometryPenalty {
    /// Check that the decoder jets an evaluation of `order` reads are installed
    /// and shaped for a target of `target_len` latent coordinates, and that the
    /// scale-invariant gauge is defined at them.
    ///
    /// The penalty is a function of the decoder Jacobian `J = ∂f/∂t`, never of
    /// the target directly: without `J` it has no value, and without `H = ∂J/∂t`
    /// no target derivative. The residual `R_n = g_n/ḡ − g^ref_n/ḡ^ref` divides
    /// by the average trace per dimension `ḡ = (1/(N d)) Σ_n tr(g_n)` of the
    /// pullback metric, which is zero exactly when `U_nᵀ J_n = 0` on every row.
    /// There the gauge has no value (along `J = εJ₀` it tends to the nonzero
    /// residual of `J₀`, not to zero), so a metric whose average trace per
    /// dimension is not a finite value of at least `f64::MIN_POSITIVE` (the
    /// smallest normal value, whose reciprocal is finite), for the pullback or
    /// for the reference, is refused here rather than evaluated as a zero
    /// penalty. Every evaluation route installs the jets it reads (the SAE
    /// atom refresh), or checks this first
    /// and refuses by the returned text (the pyffi `analytic_penalty_*` entry
    /// points and the latent-coordinate fit routes, through
    /// [`AnalyticPenaltyRegistry::isometry_evaluation_precondition`]).
    pub fn evaluation_state_precondition(
        &self,
        order: IsometryEvaluationOrder,
        target_len: usize,
    ) -> Result<(), String> {
        let d = self
            .target
            .latent_dim
            .ok_or_else(|| "IsometryPenalty requires latent_dim on its PsiSlice".to_string())?;
        if d == 0 || target_len % d != 0 {
            return Err(format!(
                "IsometryPenalty target length {target_len} is not a positive multiple of \
                 latent_dim {d}"
            ));
        }
        let n_obs = target_len / d;
        let p = self.p_out;
        match self.jacobian_cache() {
            None => {
                return Err(format!(
                    "IsometryPenalty is a function of the decoder Jacobian J = ∂f/∂t, shaped \
                     (n_obs, p_out·latent_dim) = ({n_obs}, {}), and none is installed",
                    p * d
                ));
            }
            Some(jac) if jac.dim() != (n_obs, p * d) => {
                return Err(format!(
                    "IsometryPenalty decoder Jacobian J has shape {:?}, but this target needs \
                     (n_obs, p_out·latent_dim) = ({n_obs}, {})",
                    jac.dim(),
                    p * d
                ));
            }
            Some(_) => {}
        }
        self.metric_normalizer(d)?;
        self.reference_normalizer(n_obs, d)?;
        if order == IsometryEvaluationOrder::Value {
            return Ok(());
        }
        match self.jacobian_second_cache() {
            None => {
                return Err(format!(
                    "IsometryPenalty target derivatives read the decoder Jacobian's motion \
                     H = ∂J/∂t, shaped (n_obs, p_out·latent_dim²) = ({n_obs}, {}), and none \
                     is installed",
                    p * d * d
                ));
            }
            Some(jac2) if jac2.dim() != (n_obs, p * d * d) => {
                return Err(format!(
                    "IsometryPenalty decoder Jacobian motion H has shape {:?}, but this target \
                     needs (n_obs, p_out·latent_dim²) = ({n_obs}, {})",
                    jac2.dim(),
                    p * d * d
                ));
            }
            Some(_) => {}
        }
        if order == IsometryEvaluationOrder::Gradient {
            return Ok(());
        }
        match self.third_decoder_derivative() {
            None => {
                return Err(format!(
                    "IsometryPenalty exact Hessian reads the third decoder jet K = ∂H/∂t, shaped \
                     (n_obs, p_out, latent_dim³) = ({n_obs}, {p}, {}), and none is installed",
                    d * d * d
                ));
            }
            Some(jac3) if jac3.dim() != (n_obs, p, d * d * d) => {
                return Err(format!(
                    "IsometryPenalty third decoder jet K has shape {:?}, but this target needs \
                     (n_obs, p_out, latent_dim³) = ({n_obs}, {p}, {})",
                    jac3.dim(),
                    d * d * d
                ));
            }
            Some(_) => {}
        }
        Ok(())
    }

    /// Stop an evaluation that lacks the decoder jets `order` reads, or whose
    /// gauge is undefined at them. That is an owner bug, never a zero penalty.
    fn require_evaluation_state(
        &self,
        method: &str,
        order: IsometryEvaluationOrder,
        target_len: usize,
    ) {
        if let Err(reason) = self.evaluation_state_precondition(order, target_len) {
            // SAFETY: every evaluation route installs the decoder jets it reads (the
            // SAE atom refresh), or checks `evaluation_state_precondition` and refuses
            // by name before evaluating (the pyffi `analytic_penalty_*` entry points
            // and the latent-coordinate fit routes). A zero penalty here would
            // silently drop the gauge from the objective.
            panic!("IsometryPenalty::{method}: {reason}");
        }
    }

    /// Build `M_n = U_n^T J_n ∈ ℝ^{r_n × d}` for row `n`. For
    /// `WeightField::Identity`, `r_n = p` and `M_n = J_n`.
    ///
    /// This is the single contraction site where `W_n` (or its `U_n` factor)
    /// is consumed. Every value/grad/hvp path funnels through here, so the
    /// `(J^T U)(U^T J)` ordering invariant cannot be violated by accident.
    fn projected_jacobian_row(&self, n: usize, d: usize) -> Option<Array2<f64>> {
        let jac = self.dimensioned_jacobian_cache("projected_jacobian_row", d)?;
        let jac_row = jac.row(n);
        let jac_slice = jac_row
            .as_slice()
            .expect("jacobian cache must be in standard row-major layout");
        match &self.weight {
            WeightField::Identity => {
                let p = self.p_out;
                let mut m = Array2::<f64>::zeros((p, d));
                for i in 0..p {
                    for a in 0..d {
                        m[[i, a]] = jac_slice[i * d + a];
                    }
                }
                Some(m)
            }
            WeightField::Factored { u, rank, p_out } => {
                let u_row = u.row(n);
                let u_slice = u_row
                    .as_slice()
                    .expect("weight factor U must be in standard row-major layout");
                Some(WeightField::project_jac_row_with_u(
                    u_slice, jac_slice, *p_out, *rank, d,
                ))
            }
        }
    }

    /// Form `W_n J_n` without materializing `W_n`.
    fn weighted_jacobian_row(&self, n: usize, d: usize) -> Option<Array2<f64>> {
        let jac = self.dimensioned_jacobian_cache("weighted_jacobian_row", d)?;
        let p = self.p_out;
        match &self.weight {
            WeightField::Identity => {
                let mut out = Array2::<f64>::zeros((p, d));
                for i in 0..p {
                    for a in 0..d {
                        out[[i, a]] = jac[[n, i * d + a]];
                    }
                }
                Some(out)
            }
            WeightField::Factored { u, rank, p_out } => {
                assert_eq!(p, *p_out);
                let r = *rank;
                let m_n = self.projected_jacobian_row(n, d)?;
                let mut out = Array2::<f64>::zeros((p, d));
                for i in 0..p {
                    for a in 0..d {
                        let mut s = 0.0;
                        for k in 0..r {
                            s += u[[n, i * r + k]] * m_n[[k, a]];
                        }
                        out[[i, a]] = s;
                    }
                }
                Some(out)
            }
        }
    }

    fn weighted_dot_decoder_vectors<F, G>(&self, n: usize, p: usize, x: F, y: G) -> f64
    where
        F: Fn(usize) -> f64,
        G: Fn(usize) -> f64,
    {
        match &self.weight {
            WeightField::Identity => {
                let mut s = 0.0;
                for i in 0..p {
                    s += x(i) * y(i);
                }
                s
            }
            WeightField::Factored { u, rank, p_out } => {
                assert_eq!(p, *p_out);
                let r = *rank;
                let mut s = 0.0;
                for k in 0..r {
                    let mut ux = 0.0;
                    let mut uy = 0.0;
                    for i in 0..p {
                        let uik = u[[n, i * r + k]];
                        ux += uik * x(i);
                        uy += uik * y(i);
                    }
                    s += ux * uy;
                }
                s
            }
        }
    }

    fn hvp_state(&self, target: ArrayView1<'_, f64>) -> IsometryHvpState {
        let d = self
            .target
            .latent_dim
            .expect("IsometryPenalty requires latent_dim on its PsiSlice");
        let n_obs = target.len() / d;
        self.require_evaluation_state("hvp", IsometryEvaluationOrder::Hessian, target.len());
        let p = self.p_out;
        let jac2 = self.jacobian_second_cache().expect(INSTALLED_JETS);
        let jac3 = self.third_decoder_derivative().expect(INSTALLED_JETS);
        let g = self.pullback_metric(d).expect(INSTALLED_JACOBIAN);
        let metric = self.normalized_metric_state(g, n_obs, d);
        let mut wj_rows = Vec::with_capacity(n_obs);
        for n in 0..n_obs {
            wj_rows.push(self.weighted_jacobian_row(n, d).expect(INSTALLED_JACOBIAN));
        }
        IsometryHvpState {
            d,
            n_obs,
            p,
            jac2,
            jac3,
            metric,
            wj_rows,
        }
    }

    fn hvp_with_precomputed_state(
        &self,
        state: &IsometryHvpState,
        rho: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        let mu = self.strength(rho);
        let d = state.d;
        let n_obs = state.n_obs;
        let p = state.p;
        let jac2 = &state.jac2;
        let jac3 = &state.jac3;
        let metric = &state.metric;
        let mut out = Array1::<f64>::zeros(v.len());
        let mut delta_g = Array2::<f64>::zeros((n_obs, d * d));
        for n in 0..n_obs {
            let wj = &state.wj_rows[n];
            let row_delta = isometry_row_delta_g(jac2.view(), wj.view(), v, n, d, p);
            for a in 0..d {
                for b in 0..d {
                    delta_g[[n, a * d + b]] = row_delta[[a, b]];
                }
            }
        }
        let delta_metric_grad = metric.metric_grad_direction(delta_g.view(), d);

        for n in 0..n_obs {
            let wj = &state.wj_rows[n];
            for c in 0..d {
                let mut acc = 0.0;
                for a in 0..d {
                    for b in 0..d {
                        let dg = isometry_dg_entry(jac2.view(), wj.view(), n, d, p, a, b, c);
                        acc += dg * delta_metric_grad[[n, a * d + b]];
                    }
                }
                out[n * d + c] = mu * acc;
            }

            for c in 0..d {
                let mut acc_res = 0.0;
                for a in 0..d {
                    for b in 0..d {
                        let metric_grad = metric.metric_grad[[n, a * d + b]];
                        if metric_grad == 0.0 {
                            continue;
                        }
                        let mut bv = 0.0;
                        for dd in 0..d {
                            let vd = v[n * d + dd];
                            if vd == 0.0 {
                                continue;
                            }
                            let mut k_a_cd_w_j_b = 0.0;
                            for i in 0..p {
                                k_a_cd_w_j_b += jac3[[n, i, ((a * d) + c) * d + dd]] * wj[[i, b]];
                            }
                            let h_a_c_w_h_b_d = self.weighted_dot_decoder_vectors(
                                n,
                                p,
                                |i| jac2[[n, (i * d + a) * d + c]],
                                |i| jac2[[n, (i * d + b) * d + dd]],
                            );
                            let h_a_d_w_h_b_c = self.weighted_dot_decoder_vectors(
                                n,
                                p,
                                |i| jac2[[n, (i * d + a) * d + dd]],
                                |i| jac2[[n, (i * d + b) * d + c]],
                            );
                            let mut j_a_w_k_b_cd = 0.0;
                            for i in 0..p {
                                j_a_w_k_b_cd += wj[[i, a]] * jac3[[n, i, ((b * d) + c) * d + dd]];
                            }
                            bv +=
                                (k_a_cd_w_j_b + h_a_c_w_h_b_d + h_a_d_w_h_b_c + j_a_w_k_b_cd) * vd;
                        }
                        acc_res += metric_grad * bv;
                    }
                }
                out[n * d + c] += mu * acc_res;
            }
        }
        out
    }

    /// Per-row pullback metric `g_n = J_n^T W_n J_n = M_n^T M_n` with
    /// `M_n = U_n^T J_n ∈ ℝ^{r_n × d}`. Returns `(n_obs, d, d)` flattened
    /// row-major as `(n_obs, d*d)`.
    ///
    /// Cost per row: `O(p · r · d)` for the `M_n` build (single pass over
    /// `U_n` and `J_n`) plus `O(r · d²)` for `M_n^T M_n`. The `p × p` weight
    /// `W_n` is never materialized.
    pub fn pullback_metric(&self, latent_dim: usize) -> Option<Array2<f64>> {
        let jac = self.dimensioned_jacobian_cache("pullback_metric", latent_dim)?;
        let n_obs = jac.nrows();
        // `dimensioned_jacobian_cache` enforces the load-bearing `(n, p·d)`
        // shape contract before the reshape loop below. A stale cross-atom
        // cache is a hard owner/refresh invariant failure; it is never converted
        // into a zero isometry contribution (#2294).
        let mut g_all = Array2::<f64>::zeros((n_obs, latent_dim * latent_dim));
        for n in 0..n_obs {
            // M_n = U_n^T J_n  (or J_n itself when W = I).
            let m = self.projected_jacobian_row(n, latent_dim)?;
            let r = m.nrows();
            // g_n = M_n^T M_n: (d × d) result, contracting r.
            for a in 0..latent_dim {
                for b in 0..latent_dim {
                    let mut s = 0.0;
                    for k in 0..r {
                        s += m[[k, a]] * m[[k, b]];
                    }
                    g_all[[n, a * latent_dim + b]] = s;
                }
            }
        }
        Some(g_all)
    }

    /// The scale normalizer `gbar = (1 / (N d)) Σ_n tr(g_n)` of the cached
    /// pullback metric — the single shared denominator the scale-invariant
    /// gauge divides every per-row metric by.
    ///
    /// `value` / `grad_*` / `hvp` consume this implicitly through
    /// `Self::normalized_metric_state`; the SAE arrow-Schur assembly cannot
    /// (it builds explicit per-row `htt` / `htbeta` / `hbb` curvature blocks
    /// from the raw pullback `g_n`, not through the trait operators), so it
    /// reads `gbar` here and folds `1/gbar²` into its Gauss-Newton curvature.
    /// That `1/gbar²` factor is exactly the frozen-normalizer Gauss-Newton
    /// block of the normalized residual `R_n = g_n/gbar − g^ref_n`: the raw
    /// block (the GN block of the *un-normalized* `½μ‖g_n − g^ref‖²`) scales
    /// ∝‖B‖⁴ in the decoder magnitude while the normalized gradient is
    /// scale-free, so without the factor the joint Newton step collapses and
    /// the proximal ridge saturates at 1e15 (#795). It stays PSD (a positive
    /// scalar on an already-PSD Gram block), so the Schur complement is
    /// unaffected. Refused, with the reason, when no dimensioned Jacobian is
    /// installed or the metric has no positive finite average trace, where the
    /// gauge is undefined ([`Self::evaluation_state_precondition`]).
    pub fn metric_normalizer(&self, latent_dim: usize) -> Result<f64, String> {
        let g = self.pullback_metric(latent_dim).ok_or_else(|| {
            format!(
                "IsometryPenalty pullback metric needs a decoder Jacobian shaped (n_obs, \
                 p_out·latent_dim) with p_out·latent_dim = {}, and none is installed",
                self.p_out * latent_dim
            )
        })?;
        let n_obs = g.nrows();
        let normalizer = average_trace_per_dim(g.view(), n_obs, latent_dim);
        if normalizer.is_finite() && normalizer > f64::MIN_POSITIVE {
            Ok(normalizer)
        } else {
            Err(format!(
                "IsometryPenalty scale-invariant gauge g_n/ḡ − g^ref_n/ḡ^ref is undefined: the \
                 decoder pullback metric has average trace per dimension ḡ = {normalizer} \
                 (the weighted decoder Jacobian vanishes on every row or is non-finite)"
            ))
        }
    }

    /// Average trace per dimension `ḡ^ref` of the reference metric on `n_obs`
    /// rows, the reference side's normalizer (exactly `1` for `Euclidean`).
    /// Refused when a user-supplied reference is misshapen or has no positive
    /// finite average trace.
    fn reference_normalizer(&self, n_obs: usize, d: usize) -> Result<f64, String> {
        if let IsometryReference::UserSupplied(a) = &self.reference
            && a.dim() != (n_obs, d * d)
        {
            return Err(format!(
                "IsometryPenalty user-supplied reference metric has shape {:?}, but this target \
                 needs (n_obs, latent_dim²) = ({n_obs}, {})",
                a.dim(),
                d * d
            ));
        }
        let g_ref = self.reference_metric(n_obs, d);
        let normalizer = average_trace_per_dim(g_ref.view(), n_obs, d);
        if normalizer.is_finite() && normalizer > f64::MIN_POSITIVE {
            Ok(normalizer)
        } else {
            Err(format!(
                "IsometryPenalty reference metric has average trace per dimension \
                 ḡ^ref = {normalizer}, so the scale-invariant gauge is undefined"
            ))
        }
    }

    /// Reference metric per row for the normalized pullback metric, `(n_obs, d*d)`.
    fn reference_metric(&self, n_obs: usize, d: usize) -> CowArray<'_, f64, Ix2> {
        match &self.reference {
            IsometryReference::Euclidean => {
                let mut out = Array2::<f64>::zeros((n_obs, d * d));
                for n in 0..n_obs {
                    for a in 0..d {
                        out[[n, a * d + a]] = 1.0;
                    }
                }
                CowArray::from(out)
            }
            IsometryReference::UserSupplied(a) => {
                assert_eq!(a.nrows(), n_obs);
                assert_eq!(a.ncols(), d * d);
                CowArray::from(a.view())
            }
        }
    }

    /// Shared normalized metric state for the scale-invariant isometry gauge.
    ///
    /// The residual is `R_n = g_n / gbar - g_ref,n / gref_bar`, with
    /// `gbar = (1 / (N d)) Σ_n tr(g_n)` and `gref_bar = (1 / (N d)) Σ_n tr(g_ref,n)`
    /// (`gref_bar == 1` for the `Euclidean` reference). `g_ref / gref_bar` is
    /// constant w.r.t. the decoder coordinates, so the metric gradient/Hessian
    /// form below is unchanged. The metric-gradient is the exact
    /// derivative of `0.5 Σ ||R_n||²` with respect to the raw pullback metrics:
    ///
    /// `A_n = R_n / gbar - (Σ_l R_l:g_l) I / (gbar² N d)`.
    ///
    /// All value, gradient, and HVP paths consume this state so the global
    /// normalizer's derivative is never detached.
    ///
    /// Both normalizers are positive and finite here: every caller runs after
    /// [`Self::require_evaluation_state`], whose precondition refuses a
    /// degenerate pullback or reference metric.
    fn normalized_metric_state(
        &self,
        g: Array2<f64>,
        n_obs: usize,
        d: usize,
    ) -> IsometryMetricState {
        let dd = d * d;
        let trace_denominator = (n_obs * d) as f64;
        let normalizer = average_trace_per_dim(g.view(), n_obs, d);
        let g_ref = self.reference_metric(n_obs, d);
        // Normalize the reference by its own average trace per dim so the gauge
        // is scale-invariant on both sides: a decoder metric proportional to the
        // reference (up to an arbitrary global scale, common for external chart
        // metrics / GP-LVM warm starts) gives a zero residual. For `Euclidean`,
        // `ref_normalizer == 1.0` exactly.
        let ref_normalizer = average_trace_per_dim(g_ref.view(), n_obs, d);
        // `evaluation_state_precondition` refuses a pullback or reference metric
        // without a positive finite average trace, and every caller has passed
        // `require_evaluation_state` on the same installed jets.
        assert!(
            normalizer.is_finite()
                && normalizer > f64::MIN_POSITIVE
                && ref_normalizer.is_finite()
                && ref_normalizer > f64::MIN_POSITIVE,
            "IsometryPenalty::normalized_metric_state: gauge normalizers ḡ = {normalizer}, \
             ḡ^ref = {ref_normalizer} passed the evaluation precondition"
        );
        let mut residual = Array2::<f64>::zeros((n_obs, dd));
        let inv_norm = 1.0 / normalizer;
        let inv_ref_norm = 1.0 / ref_normalizer;
        for n in 0..n_obs {
            for k in 0..dd {
                residual[[n, k]] = g[[n, k]] * inv_norm - g_ref[[n, k]] * inv_ref_norm;
            }
        }
        let mut residual_dot_g = 0.0;
        for n in 0..n_obs {
            for k in 0..dd {
                residual_dot_g += residual[[n, k]] * g[[n, k]];
            }
        }
        let trace_coeff = residual_dot_g / (normalizer * normalizer * trace_denominator);
        let mut metric_grad = Array2::<f64>::zeros((n_obs, dd));
        for n in 0..n_obs {
            for a in 0..d {
                for b in 0..d {
                    let k = a * d + b;
                    let mut value = residual[[n, k]] * inv_norm;
                    if a == b {
                        value -= trace_coeff;
                    }
                    metric_grad[[n, k]] = value;
                }
            }
        }
        IsometryMetricState {
            g,
            residual,
            metric_grad,
            normalizer,
            trace_denominator,
            residual_dot_g,
        }
    }

    /// Exact closed-form gradient of the isometry penalty with respect to the
    /// cached decoder Jacobian `J ∈ ℝ^{n_obs × p × d}` (the autograd input that
    /// torch's `_IsometryPenaltyFn` differentiates). Returns the flattened
    /// `(n_obs, p*d)` layout that matches the Jacobian cache.
    ///
    /// Derivation (W-aware, reference-aware, weight-aware):
    ///
    ///   P        = ½ μ Σ_n ‖R_n‖²_F,
    ///   R_n      = g_n / gbar − g^ref_n,
    ///   gbar     = (1 / (N d)) Σ_n tr(g_n)
    ///   A_n      = ∂(P/μ)/∂g_n
    ///   ∂g_{ab}/∂J_{i,c}
    ///            = δ_{ca}(W J)_{i,b} + δ_{cb}(W J)_{i,a}   (W symmetric)
    ///   ∂P/∂J_{i,c}
    ///            = μ Σ_{a,b} A_{ab} ∂g_{ab}/∂J_{i,c}
    ///            = 2 μ Σ_b A_{cb} (W J)_{i,b}
    ///            = 2 μ ((W J) A)_{i,c}
    ///
    /// where `A` includes the exact derivative of the shared `gbar` normalizer.
    pub fn grad_jacobian(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
    ) -> Array2<f64> {
        let d = self
            .target
            .latent_dim
            .expect("IsometryPenalty requires latent_dim on its PsiSlice");
        let n_obs = target.len() / d;
        let p = self.p_out;
        let mut grad = Array2::<f64>::zeros((n_obs, p * d));
        self.require_evaluation_state(
            "grad_jacobian",
            IsometryEvaluationOrder::Value,
            target.len(),
        );
        let g = self.pullback_metric(d).expect(INSTALLED_JACOBIAN);
        let metric = self.normalized_metric_state(g, n_obs, d);
        let mu = self.strength(rho);
        for n in 0..n_obs {
            let wj = self.weighted_jacobian_row(n, d).expect(INSTALLED_JACOBIAN);
            for i in 0..p {
                for c in 0..d {
                    let mut acc = 0.0;
                    for b in 0..d {
                        acc += metric.metric_grad[[n, c * d + b]] * wj[[i, b]];
                    }
                    grad[[n, i * d + c]] = 2.0 * mu * acc;
                }
            }
        }
        grad
    }
}

impl AnalyticPenalty for IsometryPenalty {
    fn tier(&self) -> PenaltyTier {
        PenaltyTier::Psi
    }

    fn validate_rho(&self, rho: ArrayView1<'_, f64>) -> Result<(), String> {
        if rho.len() != self.rho_count() {
            return Err(format!(
                "isometry rho length {} != declared {}",
                rho.len(),
                self.rho_count()
            ));
        }
        if self.learnable_weight {
            resolve_learnable_weight(self.scalar_weight, rho[self.rho_index])?;
        }
        Ok(())
    }

    fn rho_coordinate_domains(&self) -> Result<Vec<(f64, f64)>, String> {
        if !self.learnable_weight {
            return Ok(Vec::new());
        }
        Ok(vec![
            learnable_weight_coordinate_domain(self.scalar_weight)?
                .ok_or_else(|| "isometry scalar weight must be positive".to_string())?,
        ])
    }

    fn value(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> f64 {
        let d = self
            .target
            .latent_dim
            .expect("IsometryPenalty requires latent_dim on its PsiSlice");
        let n_obs = target.len() / d;
        self.require_evaluation_state("value", IsometryEvaluationOrder::Value, target.len());
        let g = self.pullback_metric(d).expect(INSTALLED_JACOBIAN);
        let metric = self.normalized_metric_state(g, n_obs, d);
        let mu = self.strength(rho);
        let mut acc = 0.0;
        for n in 0..n_obs {
            for k in 0..(d * d) {
                let diff = metric.residual[[n, k]];
                acc += diff * diff;
            }
        }
        0.5 * mu * acc
    }

    fn grad_target(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        // Exact closed-form gradient, W-aware:
        //
        //   P     = ½ μ Σ_n ‖R_n‖²_F,   R_n = g_n / gbar − g^ref_n
        //   g_n   = J_n^T W_n J_n,      W_n = U_n U_n^T
        //   A_n   = ∂(P/μ)/∂g_n, including the exact derivative of
        //           gbar = (1 / (N d)) Σ_n tr(g_n)
        //   ∂g_{ab}/∂t_c
        //         = (H_{:,a,c})^T (W J)_{:,b}  +  (J_{:,a})^T W H_{:,b,c}
        //   ∂P/∂t_c
        //         = μ Σ_{a,b} A_{a,b} · ∂g_{ab}/∂t_c
        //
        // `H = ∂J/∂t` is the installed decoder jet.
        let d = self
            .target
            .latent_dim
            .expect("IsometryPenalty requires latent_dim on its PsiSlice");
        let n_obs = target.len() / d;
        self.require_evaluation_state(
            "grad_target",
            IsometryEvaluationOrder::Gradient,
            target.len(),
        );
        let g = self.pullback_metric(d).expect(INSTALLED_JACOBIAN);
        let metric = self.normalized_metric_state(g, n_obs, d);
        let p = self.p_out;
        let mu = self.strength(rho);
        let mut grad = Array1::<f64>::zeros(target.len());
        let jac2 = self.jacobian_second_cache().expect(INSTALLED_JETS);
        assert_eq!(jac2.ncols(), p * d * d);

        for n in 0..n_obs {
            let wj = self.weighted_jacobian_row(n, d).expect(INSTALLED_JACOBIAN);
            for c in 0..d {
                let mut acc = 0.0;
                for a in 0..d {
                    for b in 0..d {
                        let mut dg = 0.0;
                        for i in 0..p {
                            dg += jac2[[n, (i * d + a) * d + c]] * wj[[i, b]];
                            dg += wj[[i, a]] * jac2[[n, (i * d + b) * d + c]];
                        }
                        acc += metric.metric_grad[[n, a * d + b]] * dg;
                    }
                }
                grad[n * d + c] = mu * acc;
            }
        }
        grad
    }

    /// Fully analytic, reading the installed decoder jets `H` and `K`.
    fn hvp(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        // Fully analytic isometry Hessian-vector product.
        //
        // The full Hessian of P_iso = (μ/2) Σ_n ||J^T W J / gbar - G_ref||²_F
        // (per proposal §4(b)) is
        //   μ [Dgᵀ · ∂²(0.5||R||²)/∂g² · Dg + A · ∂²g],
        // where R = g/gbar - G_ref and A = ∂(0.5||R||²)/∂g includes the global
        // gbar derivative.
        //   B_{ab,cd} = K_{a,cd}^T W J_b + H_{a,c}^T W H_{b,d}
        //             + H_{a,d}^T W H_{b,c} + J_a^T W K_{b,cd},
        // where K is the third decoder derivative and H is the second.
        let state = self.hvp_state(target);
        self.hvp_with_precomputed_state(&state, rho, v)
    }

    /// PSD majorizer-vector product `B_GN(target; ρ) v` for the **nonconvex**
    /// isometry penalty.
    ///
    /// The Gauss-Newton block differentiates the normalized residual
    /// `R = g/gbar - G_ref` itself and returns `μ DRᵀ DR v`. This is PSD by
    /// construction and includes the shared-normalizer derivative exactly;
    /// using only `∂g` would reintroduce scale coupling and would not be the
    /// Gauss-Newton operator of the objective being minimized.
    fn psd_majorizer_hvp(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        let d = self
            .target
            .latent_dim
            .expect("IsometryPenalty requires latent_dim on its PsiSlice");
        let n_obs = target.len() / d;
        self.require_evaluation_state(
            "psd_majorizer_hvp",
            IsometryEvaluationOrder::Gradient,
            target.len(),
        );
        let jac2 = self.jacobian_second_cache().expect(INSTALLED_JETS);
        let g = self.pullback_metric(d).expect(INSTALLED_JACOBIAN);
        let metric = self.normalized_metric_state(g, n_obs, d);
        let p = self.p_out;
        let mu = self.strength(rho);
        let mut out = Array1::<f64>::zeros(v.len());
        let mut wj_rows = Vec::with_capacity(n_obs);
        for n in 0..n_obs {
            wj_rows.push(self.weighted_jacobian_row(n, d).expect(INSTALLED_JACOBIAN));
        }
        let mut delta_g = Array2::<f64>::zeros((n_obs, d * d));
        for n in 0..n_obs {
            let row_delta = isometry_row_delta_g(jac2.view(), wj_rows[n].view(), v, n, d, p);
            for a in 0..d {
                for b in 0..d {
                    delta_g[[n, a * d + b]] = row_delta[[a, b]];
                }
            }
        }
        let (delta_residual, _delta_normalizer) = metric.residual_direction(delta_g.view(), d);
        let mut g_dot_delta_residual = 0.0;
        for n in 0..n_obs {
            for k in 0..(d * d) {
                g_dot_delta_residual += metric.g[[n, k]] * delta_residual[[n, k]];
            }
        }
        let inv_norm = 1.0 / metric.normalizer;
        let inv_norm_sq = inv_norm * inv_norm;
        for n in 0..n_obs {
            let wj = &wj_rows[n];
            for c in 0..d {
                let mut trace_dg = 0.0;
                for a in 0..d {
                    trace_dg += isometry_dg_entry(jac2.view(), wj.view(), n, d, p, a, a, c);
                }
                let delta_normalizer_c = trace_dg / metric.trace_denominator;
                let mut acc = -delta_normalizer_c * inv_norm_sq * g_dot_delta_residual;
                for a in 0..d {
                    for b in 0..d {
                        let dg = isometry_dg_entry(jac2.view(), wj.view(), n, d, p, a, b, c);
                        acc += dg * inv_norm * delta_residual[[n, a * d + b]];
                    }
                }
                out[n * d + c] = mu * acc;
            }
        }
        out
    }

    fn grad_rho(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        // P(ρ) = ½ μ · S, where S is the (ρ-independent) Frobenius sum and
        // μ = exp(ρ_iso). So ∂P/∂ρ_iso = P.
        let mut out = Array1::<f64>::zeros(self.rho_count());
        if !self.learnable_weight {
            return out;
        }
        out[self.rho_index] = self.value(target, rho);
        out
    }

    fn rho_count(&self) -> usize {
        usize::from(self.learnable_weight)
    }

    fn name(&self) -> &str {
        "isometry"
    }
}

#[cfg(test)]
mod tests {
    use super::WeightField;

    #[test]
    fn project_jac_with_identity_returns_jac() {
        // p=2, rank=2, d=2; U=I_2, J=[[1,2],[3,4]] → M = U^T J = J
        let u_row = [1.0_f64, 0.0, 0.0, 1.0]; // U[i,k]=u[i*rank+k], I_2
        let j_row = [1.0_f64, 2.0, 3.0, 4.0]; // J[i,a]=j[i*d+a]
        let m = WeightField::project_jac_row_with_u(&u_row, &j_row, 2, 2, 2);
        assert!((m[[0, 0]] - 1.0).abs() < 1e-14);
        assert!((m[[0, 1]] - 2.0).abs() < 1e-14);
        assert!((m[[1, 0]] - 3.0).abs() < 1e-14);
        assert!((m[[1, 1]] - 4.0).abs() < 1e-14);
    }

    #[test]
    fn project_jac_with_zeros_returns_zero_matrix() {
        let u_row = [0.0_f64, 0.0];
        let j_row = [1.0_f64, 2.0];
        let m = WeightField::project_jac_row_with_u(&u_row, &j_row, 2, 1, 1);
        assert_eq!(m[[0, 0]], 0.0);
    }
}
