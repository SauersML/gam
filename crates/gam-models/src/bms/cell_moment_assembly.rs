use super::exact_eval_cache::*;

use super::family::*;
use super::flex_index::{FlexIndex, ScoreLaw};

use super::gradient_paths::*;

use super::row_kernel::*;

use super::*;

use crate::fnv1a::Fnv1a;
use crate::latent_anchor::{
    AnchorGridOwned, AnchorTaylor, anchor_taylor_in_slot, solve_anchor, solve_anchor_in_slot,
};

/// Bounded same-β reuse store for the BMS per-row cell-moment exact-cache.
///
/// The exact-cache (`BernoulliMarginalSlopeExactEvalCache`) — per-row solved
/// intercept contexts plus the batched per-row cell-moment partition/moments
/// — is a *pure* function of the family/data identity and the current coefficient
/// state (`block_states` betas + etas).
/// The outer BFGS issues a `Value` eval immediately followed by a
/// `ValueAndGradient` eval at the SAME ρ (hence the same converged β̂), and the
/// line search re-probes ρ values that map back to an already-evaluated β̂; each
/// such revisit reconstructs a fresh Hessian workspace which rebuilds this
/// exact-cache from scratch (`build_exact_eval_cache` →
/// `Arc::new`). Together with the joint-Hessian build this O(n·cells) rebuild is
/// the bulk of biobank-fit wall-clock.
///
/// It is a module-level `OnceLock<Mutex<..>>` with FIFO capacity 2, here keyed by a
/// content fingerprint over EXACTLY the build inputs. Reuse is gated on exact
/// byte-equality of that fingerprint, so a hit returns an `Arc` to a cache that
/// is bit-identical to a fresh rebuild — identical row contexts, cell moments,
/// gradient, Hessian, and LAML cost. A miss builds, stores (evicting the older
/// of the two retained entries), and returns. Memory is bounded to the last two
/// distinct β̂ exact-caches (each O(n·cells); at biobank scale ≈ a few hundred
/// MB, well within the box's headroom, and the FIFO-2 cap is the same bound the
/// assembled-operator cache uses one layer up).
pub(super) struct SharedExactCacheStore {
    /// `(fingerprint, exact-cache)` for at most the last two distinct β̂ builds.
    entries: Vec<(u64, Arc<BernoulliMarginalSlopeExactEvalCache>)>,
}

impl SharedExactCacheStore {
    pub(super) const CAPACITY: usize = 2;

    pub(super) fn empty() -> Self {
        Self {
            entries: Vec::with_capacity(Self::CAPACITY),
        }
    }

    fn get(&self, fingerprint: u64) -> Option<Arc<BernoulliMarginalSlopeExactEvalCache>> {
        self.entries
            .iter()
            .find(|(key, _)| *key == fingerprint)
            .map(|(_, cache)| Arc::clone(cache))
    }

    fn insert(&mut self, fingerprint: u64, cache: Arc<BernoulliMarginalSlopeExactEvalCache>) {
        if self.entries.iter().any(|(key, _)| *key == fingerprint) {
            return;
        }
        if self.entries.len() >= Self::CAPACITY {
            // Evict the oldest entry (front); the newest builds stay resident so
            // the immediate Value→ValueAndGradient pair at one β̂ always hits.
            self.entries.remove(0);
        }
        self.entries.push((fingerprint, cache));
    }
}

fn shared_exact_cache_store() -> &'static Mutex<SharedExactCacheStore> {
    static STORE: OnceLock<Mutex<SharedExactCacheStore>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(SharedExactCacheStore::empty()))
}

/// The exact-cache store `family` reuses from: its own search's in a parallel
/// multistart, else the process-wide one.
fn exact_cache_store(family: &BernoulliMarginalSlopeFamily) -> &Mutex<SharedExactCacheStore> {
    match family.search.as_deref() {
        Some(member) => &member.exact_caches,
        None => shared_exact_cache_store(),
    }
}

/// An ordinary row's primaries, marginal index and slope, as the variables of a jet.
fn rigid_variables<S: gam_math::jet_scalar::JetScalar<2>>(
    marginal: BernoulliMarginalLinkMap,
    slope: f64,
) -> [S; 2] {
    [S::variable(marginal.eta, 0), S::variable(slope, 1)]
}

impl BernoulliMarginalSlopeFamily {
    #[inline]
    pub(super) fn probit_frailty_scale(&self) -> f64 {
        probit_frailty_scale(self.gaussian_frailty_sd)
    }

    pub(super) fn empirical_rigid_intercept_for_row(
        &self,
        row: usize,
        marginal: BernoulliMarginalLinkMap,
        slope: f64,
        nodes: &[f64],
        measure_weights: &[f64],
    ) -> Result<f64, String> {
        // The intercept is the anchoring equation's root at the OBSERVED slope
        // (gam#2926), on the fit's law read from the row's root slot.
        let observed_slope = rigid_observed_slope(slope, self.probit_frailty_scale());
        match self
            .intercept_warm_starts
            .as_ref()
            .and_then(|cache| cache.anchor_law.as_ref())
        {
            Some(law) => solve_anchor_in_slot(
                marginal.q,
                observed_slope,
                law.row_context(row, nodes)?,
                row,
                0,
            )
            .map(|root| root.alpha),
            None => {
                let grid = AnchorGridOwned::new(nodes.to_vec(), measure_weights.to_vec());
                solve_anchor(marginal.q, observed_slope, grid.view())
            }
        }
    }

    /// Objective-only fast path for the empirical-grid rigid kernel: returns
    /// `-w · log Φ(s · (intercept + s_f·g·z))` at the converged scalar
    /// intercept (the anchoring root from `latent_anchor::solve_anchor`).
    /// Shares the `intercept_warm_starts` cache with the closed-form
    /// gradient/Hessian path, so successive line-search trials at nearby
    /// intercepts converge in `O(1)` Newton iterations per row.
    pub(super) fn empirical_rigid_neglog_only(
        &self,
        row: usize,
        marginal: BernoulliMarginalLinkMap,
        slope: f64,
        nodes: &[f64],
        measure_weights: &[f64],
    ) -> Result<f64, String> {
        let intercept =
            self.empirical_rigid_intercept_for_row(row, marginal, slope, nodes, measure_weights)?;
        let observed_slope = slope * self.probit_frailty_scale();
        let observed_eta = intercept + observed_slope * self.z[row];
        let signed = (2.0 * self.y[row] - 1.0) * observed_eta;
        let (logcdf, _) = signed_probit_logcdf_and_mills_ratio(signed);
        if !logcdf.is_finite() {
            return Err(format!(
                "empirical rigid neglog_only: non-finite log Φ at row {row}"
            ));
        }
        Ok(-self.weights[row] * logcdf)
    }

    /// Unified scalar-objective dispatcher for the rigid Bernoulli kernel.
    /// Routes to [`rigid_standard_normal_neglog_only`] for the standard-normal
    /// latent measure and [`Self::empirical_rigid_neglog_only`] for any
    /// empirical-grid measure. Replaces `rigid_row_kernel_eval(...)`'s
    /// `(neglog, _, _)` return when only the scalar is needed.
    pub(super) fn rigid_row_neglog_only(
        &self,
        row: usize,
        marginal: BernoulliMarginalLinkMap,
        slope: f64,
    ) -> Result<f64, String> {
        match self.training_row_grid(row)? {
            None => rigid_standard_normal_neglog_only(
                marginal.q,
                slope,
                self.z[row],
                self.y[row],
                self.weights[row],
                self.probit_frailty_scale(),
            ),
            Some(grid) => {
                self.empirical_rigid_neglog_only(row, marginal, slope, &grid.nodes, &grid.weights)
            }
        }
    }

    /// The intercept `a(q, s·g)` of an ordinary row on a finite law as a jet at the primaries `p`,
    /// marginal index and slope, and the anchor's Taylor table it is lifted from, for a caller
    /// that needs the fifth order.
    ///
    /// The anchoring equation `Σ_k π_k Φ(a + s·g·x_k) = Φ(q)` is solved and differentiated on its
    /// smaller tail in log space, in units of the law's density. No probability is formed, so the
    /// table stays finite where every node's density underflows, and the lift keeps the exact
    /// gradient (gam#2978).
    fn empirical_rigid_intercept_jet<S: gam_math::jet_scalar::JetScalar<2>>(
        &self,
        row: usize,
        marginal: BernoulliMarginalLinkMap,
        p: &[S; 2],
        grid: &EmpiricalZGrid,
    ) -> Result<(S, AnchorTaylor), String> {
        let observed_slope = p[1].scale(self.probit_frailty_scale());
        let observed_slope_value = gam_math::nested_dual::JetField::value(&observed_slope);
        let taylor = match self
            .intercept_warm_starts
            .as_ref()
            .and_then(|cache| cache.anchor_law.as_ref())
        {
            Some(law) => anchor_taylor_in_slot(
                marginal.q,
                observed_slope_value,
                law.row_context(row, &grid.nodes)?,
                row,
                0,
            )?,
            None => {
                let grid = AnchorGridOwned::new(grid.nodes.clone(), grid.weights.clone());
                AnchorTaylor::solve(marginal.q, observed_slope_value, grid.view())?
            }
        };
        let q_jet = p[0]
            .compose_unary([marginal.q, marginal.q1, marginal.q2, marginal.q3, marginal.q4]);
        Ok((taylor.lift(&q_jet, &observed_slope.with_value(0.0)), taylor))
    }

    /// The negative log-likelihood of an ordinary row on a finite law as a jet at the primaries
    /// `p`: the signed probit kernel at `η = a(q, s·g) + s·g·z` (gam#932).
    fn empirical_rigid_row_nll_jet<S: gam_math::jet_scalar::JetScalar<2>>(
        &self,
        row: usize,
        marginal: BernoulliMarginalLinkMap,
        p: &[S; 2],
        grid: &EmpiricalZGrid,
    ) -> Result<S, String> {
        let (a_jet, _) = self.empirical_rigid_intercept_jet(row, marginal, p, grid)?;
        let observed_slope = p[1].scale(self.probit_frailty_scale());
        let eta = a_jet.add(&observed_slope.scale(self.z[row]));
        let signed = eta.scale(2.0 * self.y[row] - 1.0);
        let m_signed = gam_math::nested_dual::JetField::value(&signed);
        if !(m_signed.is_finite() || m_signed == f64::INFINITY) {
            return Err(format!(
                "empirical rigid jet: non-finite signed margin {m_signed} at row {row}"
            ));
        }
        let stack = signed_probit_neglog_unary_stack(m_signed, self.weights[row]);
        if !stack[0].is_finite() {
            return Err(format!(
                "empirical rigid jet: non-finite log Φ at row {row}"
            ));
        }
        Ok(signed.compose_unary(stack))
    }

    /// The negative log-likelihood of an ordinary row at the primaries `p`, its marginal index and
    /// its slope, on its own latent law. Every order of the row's derivatives is read off this one
    /// expression.
    pub(super) fn rigid_row_jet<S: gam_math::jet_scalar::JetScalar<2>>(
        &self,
        row: usize,
        marginal: BernoulliMarginalLinkMap,
        p: &[S; 2],
    ) -> Result<S, String> {
        match self.training_row_grid(row)? {
            None => rigid_standard_normal_row_nll_generic(
                p,
                marginal,
                self.z[row],
                self.y[row],
                self.weights[row],
                self.probit_frailty_scale(),
            ),
            Some(grid) => self.empirical_rigid_row_nll_jet(row, marginal, p, &grid),
        }
    }

    /// The fifth derivative of an ordinary row on a finite law, read from the anchor's
    /// Taylor table. The probit marginal index is `q = m` exactly
    /// ([`bernoulli_marginal_link_map`]), so the anchored intercept
    /// `a(m, g) = α(m, s·g)` has fifth partials
    /// `∂_m^{5−k} ∂_g^k a = s^k·∂_q^{5−k} ∂_b^k α`, which the table holds in
    /// density-normalized units. A row whose every node density underflows
    /// (|q| ≳ 37.5) therefore keeps an exact fifth order. The row NLL's fifth
    /// derivative is its composition through the intercept's order-four jet
    /// plus the single term that reads the intercept's fifth order,
    /// `ℓ′·∂⁵a`; no linear-probability Jacobian `Σ w φ(η)` is formed
    /// (gam#3639).
    fn empirical_rigid_row_fifth_full(
        &self,
        row: usize,
        marginal: BernoulliMarginalLinkMap,
        slope: f64,
        grid: &EmpiricalZGrid,
    ) -> Result<[[[[[f64; 2]; 2]; 2]; 2]; 2], String> {
        if self.weights[row] == 0.0 {
            return Ok([[[[[0.0; 2]; 2]; 2]; 2]; 2]);
        }
        // The probit marginal map is the identity `q = η` by construction
        // (`bernoulli_marginal_link_map`, the one producer of this type, which
        // writes `q = η`, `q1 = 1` and `q2..q4 = 0` literally), so the table's
        // `q` axis is the marginal primary itself. Every fifth partial below is
        // read off the anchor's table in that axis, so a map that is not the
        // identity would return a wrong derivative rather than a wrong-looking
        // one. The invariant is therefore refused in every build: a
        // release-inert check would let exactly the state it names through the
        // one build that ships.
        if !(marginal.q == marginal.eta
            && marginal.q1 == 1.0
            && marginal.q2 == 0.0
            && marginal.q3 == 0.0
            && marginal.q4 == 0.0)
        {
            return Err(format!(
                "empirical fifth derivative at row {row}: the probit marginal map must be the \
                 identity `q = η` with unit first jet and zero higher jets \
                 (`bernoulli_marginal_link_map`), got q={}, η={}, q1={}, q2={}, q3={}, q4={}",
                marginal.q, marginal.eta, marginal.q1, marginal.q2, marginal.q3, marginal.q4
            ));
        }
        let p: [gam_math::jet_tower::Tower4<2>; 2] = rigid_variables(marginal, slope);
        let (a, taylor) = self.empirical_rigid_intercept_jet(row, marginal, &p, grid)?;
        let s = self.probit_frailty_scale();
        // ∂⁵a with k slope axes among the five: s^k·∂_q^{5−k} ∂_b^k α.
        let intercept_fifth: [f64; 6] =
            std::array::from_fn(|k| s.powi(k as i32) * taylor.partial(5 - k, k));
        let sign = 2.0 * self.y[row] - 1.0;
        let margin = sign * (a.v + s * slope * self.z[row]);
        let mut stack = signed_probit_neglog_unary_stack_fifth(margin, self.weights[row]);
        if !stack.iter().all(|x| x.is_finite()) {
            return Err(format!(
                "empirical fifth derivative has non-finite likelihood stack at row {row}"
            ));
        }
        for order in [1, 3, 5] {
            stack[order] *= sign;
        }
        let mut fifth = implicit_intercept_fifth_composition(&a, s * self.z[row], stack);
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    for l in 0..2 {
                        for m in 0..2 {
                            let slope_axes = i + j + k + l + m;
                            fifth[i][j][k][l][m] += stack[1] * intercept_fifth[slope_axes];
                        }
                    }
                }
            }
        }
        if !fifth.iter().flatten().flatten().flatten().flatten().all(|x| x.is_finite()) {
            return Err(format!(
                "empirical fifth derivative is non-finite at row {row}"
            ));
        }
        Ok(fifth)
    }

    /// The value, gradient and Hessian of an ordinary row in its marginal index and its slope.
    pub(super) fn rigid_row_kernel_eval(
        &self,
        row: usize,
        marginal: BernoulliMarginalLinkMap,
        slope: f64,
    ) -> Result<(f64, [f64; 2], [[f64; 2]; 2]), String> {
        match self.training_row_grid(row)? {
            None => rigid_standard_normal_row_kernel(
                marginal,
                slope,
                self.z[row],
                self.y[row],
                self.weights[row],
                self.probit_frailty_scale(),
            ),
            Some(grid) => {
                let p: [gam_math::jet_scalar::Order2<2>; 2] = rigid_variables(marginal, slope);
                Ok(self.empirical_rigid_row_nll_jet(row, marginal, &p, &grid)?.into_channels())
            }
        }
    }

    /// Content fingerprint of every input that determines the per-row
    /// cell-moment exact-cache, for same-β reuse via [`shared_exact_cache_store`].
    ///
    /// The exact-cache is `cache(family/data, β-state, want_primary_hessians)`.
    /// Reuse is gated on exact equality of this
    /// fingerprint, so a hit means a bit-identical cache. The canonicalization
    /// reuses the shared [`Fnv1a`] hasher (`mix_f64` maps `-0.0 → +0.0` so
    /// numerically equal coefficients hash equal; `mix_opt_beta` is unused here
    /// because we hash every block's β and η directly).
    ///
    /// Family/data identity is the content [`Self::mix_data_and_law`] folds: the
    /// `y`/`z`/`weights` values, the probit-frailty SD, the base link and the
    /// latent law's own nodes and weights. The β-state is pinned by hashing, for every block, the full β
    /// coefficient vector AND the linear-predictor η (the moments consume η, and
    /// the flex deviation bases consume the score-warp / link-deviation β slices;
    /// hashing all blocks' β and η covers both without per-block special-casing).
    /// `want_primary_hessians` is in the key because the build optionally
    /// materializes `row_primary_hessians`, which a consumer expecting it must
    /// observe.
    /// Mixes the content of everything a row kernel reads besides the β-state:
    /// the `y`/`z`/`weights` values, the probit-frailty SD, the base link, and
    /// the latent law itself — an empirical law's nodes and weights, and a local
    /// law's centres, scales and per-row mixtures. Content, not the buffers'
    /// allocation addresses: the process-wide stores outlive a fit, and an
    /// address freed by one fit can be handed to the next.
    pub(super) fn mix_data_and_law(&self, hash: &mut Fnv1a) {
        hash.mix_byte(0xd0);
        for values in [&self.y, &self.z, &self.weights] {
            hash.mix_f64s(values.iter());
        }
        hash.mix_byte(0xd1);
        match self.gaussian_frailty_sd {
            Some(sd) => {
                hash.mix_byte(0x01);
                hash.mix_f64(sd);
            }
            None => hash.mix_byte(0x00),
        }
        hash.mix_byte(0xd2);
        for b in format!("{:?}", self.base_link).bytes() {
            hash.mix_byte(b);
        }
        hash.mix_byte(0xd3);
        let mix_grid = |hash: &mut Fnv1a, grid: &EmpiricalZGrid| {
            hash.mix_f64s(grid.nodes.iter());
            hash.mix_f64s(grid.weights.iter());
        };
        match &self.latent_measure {
            LatentMeasureKind::StandardNormal => hash.mix_byte(0x10),
            LatentMeasureKind::GlobalEmpirical { grid } => {
                hash.mix_byte(0x11);
                mix_grid(hash, grid);
            }
            LatentMeasureKind::LocalEmpirical {
                feature_cols,
                input_scales,
                centers,
                grids,
                top_k,
                bandwidth,
                floor,
                train_row_mixtures,
            } => {
                hash.mix_byte(0x12);
                hash.mix_usize(feature_cols.len());
                for &col in feature_cols {
                    hash.mix_usize(col);
                }
                hash.mix_f64s(input_scales.iter());
                hash.mix_usize(centers.len());
                for center in centers {
                    hash.mix_f64s(center.iter());
                }
                hash.mix_usize(grids.len());
                for grid in grids {
                    mix_grid(hash, grid);
                }
                hash.mix_usize(*top_k);
                hash.mix_f64(*bandwidth);
                hash.mix_f64(*floor);
                hash.mix_usize(train_row_mixtures.len());
                for row in train_row_mixtures.iter() {
                    hash.mix_usize(row.len());
                    for &(center, weight) in row {
                        hash.mix_usize(center);
                        hash.mix_f64(weight);
                    }
                }
            }
        }
    }

    fn shared_exact_cache_fingerprint(
        &self,
        block_states: &[ParameterBlockState],
        want_primary_hessians: bool,
    ) -> u64 {
        let mut hash = Fnv1a::new();
        // Domain separator for the exact-cache fingerprint stream.
        hash.mix_byte(0xe0);
        self.mix_data_and_law(&mut hash);
        // Deviation-runtime presence flags; their coefficients are in the
        // β-state below.
        hash.mix_byte(0xe2);
        hash.mix_byte(u8::from(self.score_warp.is_some()));
        hash.mix_byte(u8::from(self.link_dev.is_some()));
        // β-state: every block's β coefficients and linear predictor η.
        hash.mix_byte(0xe3);
        for b in (block_states.len() as u64).to_le_bytes() {
            hash.mix_byte(b);
        }
        for state in block_states {
            for b in (state.beta.len() as u64).to_le_bytes() {
                hash.mix_byte(b);
            }
            for &v in state.beta.iter() {
                hash.mix_f64(v);
            }
            for b in (state.eta.len() as u64).to_le_bytes() {
                hash.mix_byte(b);
            }
            for &v in state.eta.iter() {
                hash.mix_f64(v);
            }
        }
        // Whether the build materializes `row_primary_hessians`.
        hash.mix_byte(0xe5);
        hash.mix_byte(u8::from(want_primary_hessians));
        hash.finish_nonzero()
    }

    /// Build the per-row cell-moment exact-cache for the current β-state, or
    /// reuse a bit-identical one already built at the same β (same ρ → same
    /// converged β̂ across the BFGS `Value`/`ValueAndGradient` pair, or a
    /// line-search ρ that maps back to a seen β̂).
    ///
    /// On a fingerprint hit the stored `Arc<...>` is returned directly; on a
    /// miss the full cache is built (optionally materializing
    /// `row_primary_hessians`), stored in the FIFO-2 [`shared_exact_cache_store`],
    /// and returned. Because reuse is gated on exact byte-equality of every
    /// build input (see [`Self::shared_exact_cache_fingerprint`]), a hit is
    /// bit-identical to a fresh build, so the downstream gradient, Hessian, and
    /// LAML cost are unchanged. The lazily built `surface_*` tables fill each row once, so
    /// sharing one `Arc` across the paired evals is safe and yields the same values.
    pub(super) fn build_or_reuse_shared_exact_cache(
        &self,
        block_states: &[ParameterBlockState],
        want_primary_hessians: bool,
    ) -> Result<Arc<BernoulliMarginalSlopeExactEvalCache>, String> {
        let fingerprint = self.shared_exact_cache_fingerprint(block_states, want_primary_hessians);
        if let Some(cache) = exact_cache_store(self)
            .lock()
            .map_err(|e| format!("BMS exact-cache store mutex poisoned on read: {e}"))?
            .get(fingerprint)
        {
            return Ok(cache);
        }
        let mut cache = self.build_exact_eval_cache(block_states)?;
        if want_primary_hessians {
            cache.row_primary_hessians =
                self.build_row_primary_hessian_cache(block_states, &cache)?;
        }
        let cache = Arc::new(cache);
        exact_cache_store(self)
            .lock()
            .map_err(|e| format!("BMS exact-cache store mutex poisoned on write: {e}"))?
            .insert(fingerprint, Arc::clone(&cache));
        Ok(cache)
    }

    /// The third derivatives of an ordinary row.
    pub(super) fn rigid_row_third_full(
        &self,
        row: usize,
        marginal: BernoulliMarginalLinkMap,
        slope: f64,
    ) -> Result<[[[f64; 2]; 2]; 2], String> {
        match self.training_row_grid(row)? {
            None => rigid_standard_normal_third_full(
                marginal,
                slope,
                self.z[row],
                self.y[row],
                self.weights[row],
                self.probit_frailty_scale(),
            ),
            Some(grid) => {
                let p: [gam_math::jet_tower::Tower3<2>; 2] = rigid_variables(marginal, slope);
                Ok(self.empirical_rigid_row_nll_jet(row, marginal, &p, &grid)?.t3)
            }
        }
    }

    /// The fourth derivatives of an ordinary row.
    pub(super) fn rigid_row_fourth_full(
        &self,
        row: usize,
        marginal: BernoulliMarginalLinkMap,
        slope: f64,
    ) -> Result<[[[[f64; 2]; 2]; 2]; 2], String> {
        match self.training_row_grid(row)? {
            None => rigid_standard_normal_fourth_full(
                marginal,
                slope,
                self.z[row],
                self.y[row],
                self.weights[row],
                self.probit_frailty_scale(),
            ),
            Some(grid) => {
                let p: [gam_math::jet_tower::Tower4<2>; 2] = rigid_variables(marginal, slope);
                Ok(self.empirical_rigid_row_nll_jet(row, marginal, &p, &grid)?.t4)
            }
        }
    }

    /// The fifth derivatives of an ordinary row.
    pub(super) fn rigid_row_fifth_full(
        &self,
        row: usize,
        marginal: BernoulliMarginalLinkMap,
        slope: f64,
    ) -> Result<[[[[[f64; 2]; 2]; 2]; 2]; 2], String> {
        match self.training_row_grid(row)? {
            None => rigid_standard_normal_fifth_full(
                marginal,
                slope,
                self.z[row],
                self.y[row],
                self.weights[row],
                self.probit_frailty_scale(),
            ),
            Some(grid) => self.empirical_rigid_row_fifth_full(row, marginal, slope, &grid),
        }
    }

    /// The log-likelihood. With `early_exit_threshold` it is an error as soon as the negated
    /// sum of the first rows exceeds that threshold, see [`sum_row_log_likelihoods`]. No
    /// branch computes a derivative.
    pub(crate) fn log_likelihood(
        &self,
        block_states: &[ParameterBlockState],
        early_exit_threshold: Option<f64>,
    ) -> Result<f64, String> {
        self.validate_exact_monotonicity(block_states)?;
        let (n, slope) = (self.y.len(), &block_states[1].eta);
        if let Some(runtime) = self.residual.as_ref() {
            return sum_row_log_likelihoods(n, early_exit_threshold, |row| {
                super::residual_repair::residual_row_neglog_only(self, runtime, block_states, row)
                    .map(|neglog| -neglog)
            });
        }
        if !self.effective_flex_active(block_states)? {
            return sum_row_log_likelihoods(n, early_exit_threshold, |row| {
                let marginal = self.marginal_link_map(block_states[0].eta[row])?;
                self.rigid_row_neglog_only(row, marginal, slope[row])
                    .map(|neglog| -neglog)
            });
        }
        let (beta_h, beta_w) = (self.score_beta(block_states)?, self.link_beta(block_states)?);
        let index = self.flex_index(beta_h, beta_w)?;
        sum_row_log_likelihoods(n, early_exit_threshold, |row| {
            let intercept = self
                .solve_row_intercept_base(
                    row,
                    block_states[0].eta[row],
                    slope[row],
                    beta_h,
                    beta_w,
                )?
                .0;
            let [eta, ..] = index.at(intercept, slope[row], self.z[row]);
            let (log_cdf, _) =
                signed_probit_logcdf_and_mills_ratio((2.0 * self.y[row] - 1.0) * eta);
            Ok(self.weights[row] * log_cdf)
        })
    }

    /// The ordinary row's value and its derivatives through the fourth, at its block states.
    fn rigid_row_tower(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
    ) -> Result<gam_math::jet_tower::Tower4<2>, String> {
        let marginal = self.marginal_link_map(block_states[0].eta[row])?;
        self.rigid_row_jet(row, marginal, &rigid_variables(marginal, block_states[1].eta[row]))
    }

    /// The first derivative in the log frailty scale of the row's value, gradient and Hessian, or
    /// with `second` the second. The slope is the second primary, so an index counts the
    /// derivatives in it.
    pub(super) fn row_sigma_primary_terms(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        second: bool,
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        let along = LogFrailtyDerivative::new(self.gaussian_frailty_sd, second)?;
        let g = block_states[1].eta[row];
        let gam_math::jet_tower::Tower4 { v, g: d1, h: d2, t3: d3, t4: d4 } =
            self.rigid_row_tower(row, block_states)?;
        Ok((
            along.of(0, v, g * d1[1], g * g * d2[1][1]),
            Array1::from_shape_fn(2, |a| {
                along.of(a, d1[a], g * d2[a][1], g * g * d3[a][1][1])
            }),
            Array2::from_shape_fn((2, 2), |(a, b)| {
                along.of(a + b, d2[a][b], g * d3[a][b][1], g * g * d4[a][b][1][1])
            }),
        ))
    }

    /// The first derivative in the log frailty scale of the row's Hessian, differentiated along
    /// `direction`, which moves the slope that the scale multiplies too.
    pub(super) fn row_sigma_primary_directional_hessian(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        direction: &[f64; 2],
    ) -> Result<Array2<f64>, String> {
        let along = LogFrailtyDerivative::new(self.gaussian_frailty_sd, false)?;
        let g = block_states[1].eta[row];
        let jet = self.rigid_row_tower(row, block_states)?;
        let moved = |by: &[f64; 2]| by[0] * direction[0] + by[1] * direction[1];
        Ok(Array2::from_shape_fn((2, 2), |(a, b)| {
            let (third, fourth) = (&jet.t3[a][b], &jet.t4[a][b][1]);
            along.of(a + b, moved(third), direction[1] * third[1] + g * moved(fourth), 0.0)
        }))
    }

    #[inline]
    pub(super) fn marginal_link_map(&self, eta: f64) -> Result<BernoulliMarginalLinkMap, String> {
        bernoulli_marginal_link_map(&self.base_link, eta)
    }

    #[inline]
    pub(super) fn score_block_index(&self) -> Option<usize> {
        self.score_warp
            .as_ref()
            .map(|_| 2 + usize::from(self.residual.is_some()))
    }

    #[inline]
    pub(super) fn link_block_index(&self) -> Option<usize> {
        self.link_dev.as_ref().map(|_| {
            2 + usize::from(self.residual.is_some()) + usize::from(self.score_warp.is_some())
        })
    }

    pub(super) fn optional_exact_block_state<'a>(
        &self,
        block_states: &'a [ParameterBlockState],
        block_idx: Option<usize>,
        label: &str,
    ) -> Result<Option<&'a ParameterBlockState>, String> {
        match block_idx {
            Some(idx) => block_states
                .get(idx)
                .map(Some)
                .ok_or_else(|| format!("missing {label} block state")),
            None => Ok(None),
        }
    }

    pub(super) fn score_block_state<'a>(
        &self,
        block_states: &'a [ParameterBlockState],
    ) -> Result<Option<&'a ParameterBlockState>, String> {
        self.optional_exact_block_state(block_states, self.score_block_index(), "score-warp")
    }

    pub(super) fn link_block_state<'a>(
        &self,
        block_states: &'a [ParameterBlockState],
    ) -> Result<Option<&'a ParameterBlockState>, String> {
        self.optional_exact_block_state(block_states, self.link_block_index(), "link deviation")
    }

    pub(super) fn score_beta<'a>(
        &self,
        block_states: &'a [ParameterBlockState],
    ) -> Result<Option<&'a Array1<f64>>, String> {
        Ok(self
            .score_block_state(block_states)?
            .map(|state| &state.beta))
    }

    pub(super) fn link_beta<'a>(
        &self,
        block_states: &'a [ParameterBlockState],
    ) -> Result<Option<&'a Array1<f64>>, String> {
        Ok(self
            .link_block_state(block_states)?
            .map(|state| &state.beta))
    }

    pub(super) fn validate_exact_block_state_shapes(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(), String> {
        let expected_blocks = 2usize
            + usize::from(self.residual.is_some())
            + usize::from(self.score_warp.is_some())
            + usize::from(self.link_dev.is_some());
        crate::block_layout::block_count::validate_block_count::<String>(
            "BernoulliMarginalSlopeFamily",
            expected_blocks,
            block_states.len(),
        )?;
        if let (Some(runtime), Some(idx)) = (self.residual.as_ref(), self.residual_block_index()) {
            let residual = &block_states[idx];
            if residual.beta.len() != runtime.width() {
                return Err(format!(
                    "bernoulli marginal-slope residual beta length mismatch: got {}, expected {}",
                    residual.beta.len(),
                    runtime.width()
                ));
            }
        }

        let n_rows = self.y.len();
        let marginal = &block_states[0];
        let marginal_ncols = self.marginal_design.ncols();
        if marginal_ncols > 0 && marginal.beta.len() != marginal_ncols {
            return Err(format!(
                "bernoulli marginal-slope marginal beta length mismatch: got {}, expected {}",
                marginal.beta.len(),
                marginal_ncols
            ));
        }
        if marginal.eta.len() != n_rows {
            return Err(format!(
                "bernoulli marginal-slope marginal eta length mismatch: got {}, expected {}",
                marginal.eta.len(),
                n_rows
            ));
        }

        let slope = &block_states[1];
        let slope_ncols = self.slope_design.ncols();
        if slope_ncols > 0 && slope.beta.len() != slope_ncols {
            return Err(format!(
                "bernoulli marginal-slope slope beta length mismatch: got {}, expected {}",
                slope.beta.len(),
                slope_ncols
            ));
        }
        if slope.eta.len() != n_rows {
            return Err(format!(
                "bernoulli marginal-slope slope eta length mismatch: got {}, expected {}",
                slope.eta.len(),
                n_rows
            ));
        }

        if let Some(runtime) = &self.score_warp {
            let score = self
                .score_block_state(block_states)?
                .expect("score-warp block should exist when runtime is present");
            if score.beta.len() != runtime.basis_dim() {
                return Err(format!(
                    "bernoulli marginal-slope score-warp beta length mismatch: got {}, expected {}",
                    score.beta.len(),
                    runtime.basis_dim()
                ));
            }
            if score.eta.len() != n_rows {
                return Err(format!(
                    "bernoulli marginal-slope score-warp eta length mismatch: got {}, expected {}",
                    score.eta.len(),
                    n_rows
                ));
            }
        }

        if let Some(runtime) = &self.link_dev {
            let link = self
                .link_block_state(block_states)?
                .expect("link-deviation block should exist when runtime is present");
            if link.beta.len() != runtime.basis_dim() {
                return Err(format!(
                    "bernoulli marginal-slope link-deviation beta length mismatch: got {}, expected {}",
                    link.beta.len(),
                    runtime.basis_dim()
                ));
            }
            if link.eta.len() != n_rows {
                return Err(format!(
                    "bernoulli marginal-slope link-deviation eta length mismatch: got {}, expected {}",
                    link.eta.len(),
                    n_rows
                ));
            }
        }

        Ok(())
    }

    /// The moving-law certificate's `(ln P, ln(1 − P))` of the row's anchor at
    /// intercept `a` under one arm's law of the score (gam#2926, gam#4028):
    /// `P = E[Φ(η(U))]` for `η` the row's index.
    pub(super) fn moving_law_anchor_log_probabilities(
        &self,
        a: f64,
        slope: f64,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
        law: &super::moving_law_rule::MovingLawRowLaw,
    ) -> Result<(f64, f64), super::moving_law_rule::MovingLawError> {
        use super::moving_law_rule::{MovingLawError, MovingLawRowLaw};
        let law = match *law {
            MovingLawRowLaw::Finite(ref grid) => ScoreLaw::Finite(grid),
            MovingLawRowLaw::Gaussian { mean, sd } => ScoreLaw::Gaussian { mean, sd },
        };
        self.flex_index(beta_h, beta_w)
            .and_then(|index| index.log_probabilities(a, slope, law))
            .map_err(|reason| MovingLawError::AnchorProgram { reason })
    }

    /// The anchoring residual `Σ_k w_k Φ(η_k) − μ` at intercept `a` under the
    /// finite law `grid`, the standard deviation of `Φ(η(U))` under that law, `μ`,
    /// and the probabilities `Φ(η_k)` at the law's nodes (gam#2926: the closed-form
    /// certificate reads all four).
    pub(super) fn evaluate_empirical_grid_anchoring_residual(
        &self,
        a: f64,
        marginal_eta: f64,
        slope: f64,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
        grid: &EmpiricalZGrid,
    ) -> Result<(f64, f64, f64, Vec<f64>), String> {
        let marginal = self.marginal_link_map(marginal_eta)?;
        let index = self.flex_index(beta_h, beta_w)?;
        let mut probabilities = Vec::with_capacity(grid.nodes.len());
        let mut mean = 0.0;
        for (node, weight) in grid.pairs() {
            let probability = normal_cdf(index.at(a, slope, node)[0]);
            mean += weight * probability;
            probabilities.push(probability);
        }
        let variance = grid
            .weights
            .iter()
            .zip(probabilities.iter())
            .map(|(&weight, &probability)| weight * (probability - mean) * (probability - mean))
            .sum::<f64>();
        if !(mean.is_finite() && variance.is_finite()) {
            return Err(format!(
                "empirical latent anchoring residual is not finite: mean={mean}, variance={variance} \
                 at intercept={a}"
            ));
        }
        Ok((mean - marginal.mu, variance.sqrt(), marginal.mu, probabilities))
    }

    pub(super) fn flex_active(&self) -> bool {
        self.score_warp.is_some() || self.link_dev.is_some()
    }

    /// The flexible row is active whenever either deviation runtime is
    /// configured. Zero coefficient vectors still keep the flexible geometry
    /// live so derivatives with respect to those coefficients remain available.
    pub(super) fn effective_flex_active(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<bool, String> {
        if self.score_warp.is_some() && self.score_beta(block_states)?.is_none() {
            return Err("missing bernoulli score-warp block state".to_string());
        }
        if self.link_dev.is_some() && self.link_beta(block_states)?.is_none() {
            return Err("missing bernoulli link-deviation block state".to_string());
        }
        Ok(self.flex_active())
    }

    pub(super) fn validate_exact_monotonicity(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(), String> {
        self.validate_exact_block_state_shapes(block_states)?;
        if let (Some(runtime), Some(score)) =
            (&self.score_warp, self.score_block_state(block_states)?)
        {
            runtime.monotonicity_feasible(
                &score.beta,
                "bernoulli marginal-slope score-warp deviation",
            )?;
        }
        if let (Some(runtime), Some(beta_w)) = (&self.link_dev, self.link_beta(block_states)?) {
            runtime.monotonicity_feasible(beta_w, "bernoulli marginal-slope link deviation")?;
        }
        Ok(())
    }

    /// Where a cold row's intercept solve starts: the rigid root, corrected along the
    /// link's tangent there.
    pub(super) fn row_intercept_closed_form_seed(
        &self,
        marginal: BernoulliMarginalLinkMap,
        slope: f64,
        index: &FlexIndex<'_>,
    ) -> f64 {
        let probit_scale = self.probit_frailty_scale();
        let rigid = rigid_intercept_from_marginal(marginal.q, slope, probit_scale) / probit_scale;
        let [value, first, _] = index.link(rigid);
        // The affine inversion divides by `1 + w′`, which the deviation's structural
        // monotonicity constraints keep positive. Where it is not positive, or the
        // quotient is not representable, the rigid seed stands.
        let link_slope = 1.0 + first;
        if link_slope > 0.0 {
            let offset = value - first * rigid;
            let observed_slope = probit_scale * link_slope * slope;
            let seed = (marginal.q * observed_slope.hypot(1.0) / probit_scale - offset) / link_slope;
            if seed.is_finite() {
                return seed;
            }
        }
        rigid
    }
}

#[cfg(test)]
mod empirical_rigid_jet_oracle_tests {
    //! The ordinary row on a finite law against references that share no code with it: a
    //! polynomial solution of the anchoring equation for every order through the fifth, high
    //! precision values deep in the tail, and the differences of the row itself.

    use super::*;

    // The witness's normal law, exact to a unit in the last place.
    fn wnorm_cdf(x: f64) -> f64 {
        0.5 * libm::erfc(-x / std::f64::consts::SQRT_2)
    }
    fn wnorm_pdf(x: f64) -> f64 {
        (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
    }

    /// The unique `a` with `Σ_k π_k Φ(a + s·g·x_k) = μ`, by Newton steps from zero. Shares no code
    /// with `latent_anchor::solve_anchor`.
    fn witness_intercept(mu: f64, slope: f64, s: f64, nodes: &[f64], weights: &[f64]) -> f64 {
        let observed_slope = s * slope;
        let calib = |a: f64| -> (f64, f64) {
            // (Σ π Φ(η) − μ, Σ π φ(η)) at η = a + s·g·x.
            let mut f = -mu;
            let mut df = 0.0;
            for (&x, &w) in nodes.iter().zip(weights.iter()) {
                let eta = a + observed_slope * x;
                f += w * wnorm_cdf(eta);
                df += w * wnorm_pdf(eta);
            }
            (f, df)
        };
        let mut a = 0.0_f64;
        for _ in 0..200 {
            let (f, df) = calib(a);
            if df <= 0.0 || !df.is_finite() {
                break;
            }
            let step = f / df;
            a -= step;
            if step.abs() <= 1e-14 {
                break;
            }
        }
        a
    }

    /// Rows on one finite law. The designs are placeholders: the rows are read at primaries that
    /// the tests give.
    fn empirical_family(
        y: Vec<f64>,
        z: Vec<f64>,
        weights: Vec<f64>,
        frailty_sd: Option<f64>,
        grid: EmpiricalZGrid,
    ) -> BernoulliMarginalSlopeFamily {
        let n = y.len();
        let policy = gam_runtime::resource::ResourcePolicy::default_library();
        let dummy = || {
            DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(Array2::zeros(
                (n, 1),
            )))
        };
        BernoulliMarginalSlopeFamily {
            jeffreys_armed: true,
            residual: None,
            search: None,
            y: Arc::new(Array1::from_vec(y)),
            weights: Arc::new(Array1::from_vec(weights)),
            z: Arc::new(Array1::from_vec(z)),
            latent_measure: LatentMeasureKind::GlobalEmpirical { grid },
            gaussian_frailty_sd: frailty_sd,
            base_link: InverseLink::Standard(gam_problem::StandardLink::Probit),
            marginal_design: dummy(),
            slope_design: dummy(),
            score_warp: None,
            link_dev: None,
            policy: policy.clone(),
            intercept_warm_starts: None,
            outer_start_levels: None,
        }
    }

    /// Symmetric quadrature-style grid for the latent measure: an odd number of
    /// nodes with strictly-positive weights summing to one (the
    /// `validate_empirical_z_grid` contract).
    fn test_grid() -> EmpiricalZGrid {
        let nodes = vec![-1.6, -0.8, 0.0, 0.7, 1.5];
        let raw = [0.12_f64, 0.23, 0.30, 0.21, 0.14];
        let total: f64 = raw.iter().sum();
        let weights: Vec<f64> = raw.iter().map(|w| w / total).collect();
        EmpiricalZGrid::new(nodes, weights, "empirical rigid jet oracle").expect("valid grid")
    }

    /// gam#3059: the derivatives in `t = log σ` of an ordinary row's value, gradient and Hessian, and
    /// the first one of its Hessian along a direction, are the central differences of the row's own
    /// kernel, whose intercept is solved again for every `σ`. Under the normal law and a finite one.
    #[test]
    fn log_sigma_terms_match_the_differences_of_the_row_3059() {
        let sigma = 0.6_f64;
        let finite = empirical_family(
            vec![1.0, 0.0],
            vec![0.9, -0.4],
            vec![1.0, 0.8],
            Some(sigma),
            test_grid(),
        );
        let normal = BernoulliMarginalSlopeFamily {
            latent_measure: LatentMeasureKind::StandardNormal,
            ..finite.clone()
        };
        let etas = [[0.3, -0.5], [0.7, 1.1]];
        let states = |etas: [[f64; 2]; 2]| {
            etas.map(|eta| ParameterBlockState {
                beta: Array1::zeros(1),
                eta: Array1::from_vec(eta.to_vec()),
            })
        };
        let flat = |(value, gradient, hessian): (f64, Array1<f64>, Array2<f64>)| {
            let mut all = vec![value];
            all.extend(gradient);
            all.extend(hessian);
            all
        };
        let (h, direction) = (3e-4, [0.4, -0.7]);
        for (law, family) in [("finite", &finite), ("normal", &normal)] {
            for row in 0..2 {
                let at = |t: f64| {
                    let mut shifted = family.clone();
                    shifted.gaussian_frailty_sd = Some(sigma * t.exp());
                    let marginal = shifted.marginal_link_map(etas[0][row]).expect("a link map");
                    let (value, gradient, hessian) = shifted
                        .rigid_row_kernel_eval(row, marginal, etas[1][row])
                        .expect("the row");
                    flat((value, Array1::from_vec(gradient.to_vec()), ndarray::arr2(&hessian)))
                };
                let along = |by: f64| {
                    let mut etas = etas;
                    etas[0][row] += by * direction[0];
                    etas[1][row] += by * direction[1];
                    let (.., hessian) = family
                        .row_sigma_primary_terms(row, &states(etas), false)
                        .expect("the first derivative");
                    hessian.into_iter().collect::<Vec<_>>()
                };
                let (plus, centre, minus) = (at(h), at(0.0), at(-h));
                let terms = |second: bool| {
                    flat(family.row_sigma_primary_terms(row, &states(etas), second).expect("terms"))
                };
                let drift = family
                    .row_sigma_primary_directional_hessian(row, &states(etas), &direction)
                    .expect("the drift");
                let once = |plus: &[f64], minus: &[f64]| -> Vec<f64> {
                    plus.iter().zip(minus).map(|(plus, minus)| (plus - minus) / (2.0 * h)).collect()
                };
                let twice = (0..centre.len())
                    .map(|k| (plus[k] - 2.0 * centre[k] + minus[k]) / (h * h))
                    .collect();
                for (what, exact, difference, share) in [
                    ("first", terms(false), once(&plus, &minus), 1e-6),
                    ("second", terms(true), twice, 1e-4),
                    ("drift", drift.into_iter().collect(), once(&along(h), &along(-h)), 1e-5),
                ] {
                    assert_eq!(exact.len(), difference.len());
                    for (k, (exact, difference)) in exact.iter().zip(&difference).enumerate() {
                        assert!(
                            (exact - difference).abs() <= share * (1.0 + difference.abs()),
                            "{law} law, row {row}, {what} derivative, entry {k}: {exact} against {difference}"
                        );
                    }
                }
            }
        }
    }

    /// gam#2978: the marginal pull of a row never vanishes in either tail. At the
    /// indices the refusing seeds stalled at (`η = 32.84, −7.66, −12.31`) the
    /// retired probability clamp pinned `q` and zeroed `q1`, so `∂NLL/∂η` read
    /// exactly zero (`0e0` against a ridge pull `w·c·|m| = 9.407e0` at
    /// `η = −7.66, y = 1`) and the outer search saw a false stationary point. On
    /// both the standard-normal and the finite-law route the gradient must be
    /// nonzero, pull toward the observed outcome, and be the derivative of the
    /// row objective the same kernel reports: against the closed form
    /// `−w·σ·φ(q)/Φ(σq)` at `g = 0`, where both routes anchor `a = q`, and
    /// against a central difference of the reported value at `g ≠ 0`.
    #[test]
    fn marginal_pull_is_exact_and_nonzero_in_both_probit_tails_2978() {
        let w = 1.3_f64;
        let z = 0.9_f64;
        for &route_is_empirical in &[false, true] {
            for &y in &[1.0_f64, 0.0] {
                let mut family =
                    empirical_family(vec![y], vec![z], vec![w], None, test_grid());
                if !route_is_empirical {
                    family.latent_measure = LatentMeasureKind::StandardNormal;
                }
                let sign = 2.0 * y - 1.0;
                for &m in &[32.84_f64, 12.31, 7.66, -7.66, -12.31, -32.84] {
                    let kernel = |m: f64, g: f64| {
                        let marginal = family.marginal_link_map(m).expect("exact link map");
                        family
                            .rigid_row_kernel_eval(0, marginal, g)
                            .unwrap_or_else(|e| panic!("m={m}, g={g}, y={y}: {e}"))
                    };
                    // g = 0: the anchored intercept is q itself on either route.
                    let (_, grad, _) = kernel(m, 0.0);
                    let log_ratio = -0.5 * m * m
                        - 0.5 * (2.0 * std::f64::consts::PI).ln()
                        - crate::probability::normal_logcdf(sign * m);
                    let closed_form = -w * sign * log_ratio.exp();
                    let pull = -sign * grad[0];
                    assert!(
                        pull > 0.0 && pull.is_finite(),
                        "empirical={route_is_empirical} m={m} y={y}: pull −sign·∂NLL/∂η = \
                         {pull:e} must be positive"
                    );
                    assert!(
                        (grad[0] - closed_form).abs() <= 1e-9 * closed_form.abs(),
                        "empirical={route_is_empirical} m={m} y={y} g=0: ∂NLL/∂η = {:e} vs \
                         closed form {closed_form:e}",
                        grad[0]
                    );
                    // g ≠ 0: the gradient is the derivative of the reported value.
                    // A row whose objective itself is below the smallest double
                    // (`m = 32.84, y = 1` puts the Gaussian row index near 40.7,
                    // `−log Φ(40.7) ≈ 1e-362`) carries no representable pull; every
                    // row the kernel resolves must pull toward its outcome.
                    let g = 0.7;
                    let (value, grad, _) = kernel(m, g);
                    let h = 1e-5;
                    let fd = (kernel(m + h, g).0 - kernel(m - h, g).0) / (2.0 * h);
                    assert!(
                        value == 0.0 || -sign * grad[0] > 0.0,
                        "empirical={route_is_empirical} m={m} y={y} g={g}: ∂NLL/∂η = {:e} \
                         pulls away from the outcome",
                        grad[0]
                    );
                    assert!(
                        (grad[0] - fd).abs() <= 1e-5 * fd.abs(),
                        "empirical={route_is_empirical} m={m} y={y} g={g}: ∂NLL/∂η = {:e} vs \
                         central difference {fd:e}",
                        grad[0]
                    );
                }
            }
        }
    }

    #[test]
    fn empirical_fifth_tensor_matches_derivative_of_fourth_979() {
        let grid = test_grid();
        for frailty_sd in [None, Some(0.3)] {
            let family =
                empirical_family(vec![1.0], vec![0.5], vec![0.8], frailty_sd, grid.clone());
            let map = |eta| {
                bernoulli_marginal_link_map(
                    &InverseLink::Standard(gam_problem::StandardLink::Probit),
                    eta,
                )
                .unwrap()
            };
            let point = [0.4, -0.35];
            let fifth = family
                .rigid_row_fifth_full(0, map(point[0]), point[1])
                .unwrap();
            for axis in 0..2 {
                let h = 2.0e-5;
                let mut plus = point;
                let mut minus = point;
                plus[axis] += h;
                minus[axis] -= h;
                let eval = |x: [f64; 2]| {
                    family.rigid_row_fourth_full(0, map(x[0]), x[1]).unwrap()
                };
                let fp = eval(plus);
                let fm = eval(minus);
                for a in 0..2 {
                    for b in 0..2 {
                        for c in 0..2 {
                            for d in 0..2 {
                                let fd = (fp[a][b][c][d] - fm[a][b][c][d]) / (2.0 * h);
                                let exact = fifth[a][b][c][d][axis];
                                assert!(
                                    (fd - exact).abs() < 2.0e-7 * (1.0 + fd.abs()),
                                    "frailty={frailty_sd:?} axes={a}{b}{c}{d}{axis} fifth={exact} fd={fd}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// gam#3639: the anchor table's `q`-partials at a tail index, against the
    /// anchored intercept `α(q, b)` of `Σ_k π_k Φ(α + b·x_k) = Φ(q)` solved and
    /// differentiated in 90-digit arithmetic (mpmath, survival form) on this
    /// grid at `q = 39`, `b = 0.3`. The row NLL's fifth derivative there is
    /// `1.22e-7`; composing it from these partials by Faà di Bruno reproduces
    /// that, its largest term being `5ℓ″a′a⁽⁴⁾ ≈ −2.2e-6`.
    #[test]
    fn anchor_table_q_partials_at_a_tail_index_3639() {
        const EXACT: [f64; 6] = [
            39.425_636_238_329_493,
            1.001_393_060_023_777_2,
            -7.120_863_541_675_143_5e-5,
            5.421_029_021_371_700_9e-6,
            -5.423_019_952_174_688_2e-7,
            6.621_891_940_926_901_5e-8,
        ];
        let grid = test_grid();
        let family = empirical_family(vec![0.0], vec![0.5], vec![0.8], None, grid.clone());
        let map = bernoulli_marginal_link_map(
            &InverseLink::Standard(gam_problem::StandardLink::Probit),
            39.0,
        )
        .unwrap();
        let p: [gam_math::jet_tower::Tower4<2>; 2] = rigid_variables(map, 0.3);
        let (_, taylor) = family.empirical_rigid_intercept_jet(0, map, &p, &grid).unwrap();
        // Deep in the tail `(log F)″ = −(λ² − qλ)` with `λ ≈ q + 1/q`: two terms
        // of size `q²` cancel to `O(1)`, so every order at or above two carries a
        // relative rounding of `ε·q²` from that one subtraction (four rounded
        // operations: `λ²`, `qλ`, their difference and the solve's quotient by
        // `Ψ_α`).
        let q = 39.0_f64;
        for (k, &exact) in EXACT.iter().enumerate() {
            let table = taylor.partial(k, 0);
            let bar = 4.0 * f64::EPSILON * (1.0 + q * q) * exact.abs();
            assert!(
                (table - exact).abs() <= bar,
                "d^{k}alpha/dq^{k}: table {table:.17e} against the 90-digit {exact:.17e} \
                 (relative {:.3e}, bar {bar:.3e})",
                (table - exact).abs() / exact.abs()
            );
        }
    }

    /// gam#3639: past |q| ≈ 37.5 every node density `φ(a + s·g·x_k)` of the
    /// rigid calibration underflows to zero, so a fifth order assembled from
    /// linear densities divides a zero remainder by a zero Jacobian and
    /// refuses. The anchor's Taylor table is density-normalized, and the fifth
    /// tensor read from it is still the derivative of the fourth there.
    #[test]
    fn empirical_fifth_tensor_stays_exact_where_node_densities_underflow_3639() {
        let grid = test_grid();
        let map = |eta| {
            bernoulli_marginal_link_map(
                &InverseLink::Standard(gam_problem::StandardLink::Probit),
                eta,
            )
            .unwrap()
        };
        for frailty_sd in [None, Some(0.3)] {
            for y in [0.0, 1.0] {
                let family =
                    empirical_family(vec![y], vec![0.5], vec![0.8], frailty_sd, grid.clone());
                for point in [[-39.0, -0.35], [39.0, 0.3]] {
                    let p: [gam_math::jet_tower::Tower4<2>; 2] =
                        rigid_variables(map(point[0]), point[1]);
                    let (intercept, _) = family
                        .empirical_rigid_intercept_jet(0, map(point[0]), &p, &grid)
                        .unwrap();
                    let s = family.probit_frailty_scale();
                    let linear_jacobian: f64 = grid
                        .nodes
                        .iter()
                        .zip(&grid.weights)
                        .map(|(&x, &w)| {
                            w * gam_math::probability::normal_pdf(intercept.v + s * point[1] * x)
                        })
                        .sum();
                    assert_eq!(
                        linear_jacobian, 0.0,
                        "fixture must sit where the linear calibration Jacobian underflows"
                    );
                    let fifth = family
                        .rigid_row_fifth_full(0, map(point[0]), point[1])
                        .unwrap();
                    for axis in 0..2 {
                        let h = 2.0e-5;
                        let mut plus = point;
                        let mut minus = point;
                        plus[axis] += h;
                        minus[axis] -= h;
                        let eval = |x: [f64; 2]| {
                            family.rigid_row_fourth_full(0, map(x[0]), x[1]).unwrap()
                        };
                        let fp = eval(plus);
                        let fm = eval(minus);
                        for a in 0..2 {
                            for b in 0..2 {
                                for c in 0..2 {
                                    for d in 0..2 {
                                        let fd = (fp[a][b][c][d] - fm[a][b][c][d]) / (2.0 * h);
                                        let exact = fifth[a][b][c][d][axis];
                                        assert!(
                                            exact.is_finite()
                                                && (fd - exact).abs() < 2.0e-7 * (1.0 + fd.abs()),
                                            "frailty={frailty_sd:?} y={y} point={point:?} axes={a}{b}{c}{d}{axis} fifth={exact} fd={fd}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Independent normalized Taylor-polynomial oracle. Production stores dense
    // derivative tensors and lifts its root with a filtered jet iteration.
    // This witness stores the 21 monomial coefficients of total degree <= 5,
    // multiplies by ordinary polynomial convolution, and solves the calibration
    // identity one homogeneous degree at a time. It shares neither production
    // tensor algebra, implicit lifting, nor the signed-log-CDF derivative stack,
    // and its fifth degree pins the analytic fifth-order implicit differentiation
    // (`rigid_row_fifth_full`) exactly (#932).
    #[derive(Clone, Copy)]
    struct OraclePolynomial([f64; 21]);

    impl OraclePolynomial {
        fn slot(m: usize, g: usize) -> usize {
            let degree = m + g;
            degree * (degree + 1) / 2 + g
        }

        fn constant(value: f64) -> Self {
            let mut out = Self([0.0; 21]);
            out.0[0] = value;
            out
        }

        fn variable(value: f64, axis: usize) -> Self {
            let mut out = Self::constant(value);
            out.0[Self::slot(usize::from(axis == 0), usize::from(axis == 1))] = 1.0;
            out
        }

        fn add_scaled(mut self, other: Self, scale: f64) -> Self {
            for (out, coefficient) in self.0.iter_mut().zip(other.0) {
                *out += scale * coefficient;
            }
            self
        }

        fn product(self, other: Self) -> Self {
            let mut out = Self::constant(0.0);
            for degree in 0..=5 {
                for g in 0..=degree {
                    let m = degree - g;
                    let mut coefficient = 0.0;
                    for i in 0..=m {
                        for j in 0..=g {
                            coefficient += self.0[Self::slot(i, j)]
                                * other.0[Self::slot(m - i, g - j)];
                        }
                    }
                    out.0[Self::slot(m, g)] = coefficient;
                }
            }
            out
        }

        fn compose(self, coefficients: [f64; 6]) -> Self {
            let mut delta = self;
            delta.0[0] = 0.0;
            let mut power = Self::constant(1.0);
            let mut out = Self::constant(0.0);
            for (degree, coefficient) in coefficients.into_iter().enumerate() {
                out = out.add_scaled(power, coefficient);
                if degree < 5 {
                    power = power.product(delta);
                }
            }
            out
        }

        fn normal_cdf(self) -> Self {
            let x = self.0[0];
            let pdf = wnorm_pdf(x);
            self.compose([
                wnorm_cdf(x),
                pdf,
                -x * pdf / 2.0,
                (x * x - 1.0) * pdf / 6.0,
                (3.0 * x - x * x * x) * pdf / 24.0,
                (x.powi(4) - 6.0 * x * x + 3.0) * pdf / 120.0,
            ])
        }

        fn log(self) -> Self {
            let value = self.0[0];
            assert!(value > 0.0 && value.is_finite());
            let inverse = 1.0 / value;
            self.compose([
                value.ln(),
                inverse,
                -inverse.powi(2) / 2.0,
                inverse.powi(3) / 3.0,
                -inverse.powi(4) / 4.0,
                inverse.powi(5) / 5.0,
            ])
        }

        fn derivative(self, axes: &[usize]) -> f64 {
            let g = axes.iter().filter(|&&axis| axis == 1).count();
            let m = axes.len() - g;
            let factorial = [1.0, 1.0, 2.0, 6.0, 24.0, 120.0];
            self.0[Self::slot(m, g)] * factorial[m] * factorial[g]
        }
    }

    fn independent_rigid_polynomial(
        m: f64,
        slope: f64,
        z: f64,
        y: f64,
        weight: f64,
        scale: f64,
        grid: &EmpiricalZGrid,
    ) -> OraclePolynomial {
        let marginal = OraclePolynomial::variable(m, 0).normal_cdf();
        let slope = OraclePolynomial::variable(slope, 1);
        let root = witness_intercept(
            marginal.0[0], slope.0[0], scale, &grid.nodes, &grid.weights,
        );
        let jacobian: f64 = grid.nodes.iter().zip(&grid.weights)
            .map(|(&node, &mass)| mass * wnorm_pdf(root + scale * slope.0[0] * node))
            .sum();
        assert!(jacobian.is_finite() && jacobian > 0.0);
        let residual = |intercept: OraclePolynomial| {
            grid.nodes.iter().zip(&grid.weights).fold(
                OraclePolynomial::constant(0.0).add_scaled(marginal, -1.0),
                |sum, (&node, &mass)| {
                    sum.add_scaled(intercept.add_scaled(slope, scale * node).normal_cdf(), mass)
                },
            )
        };
        let mut intercept = OraclePolynomial::constant(root);
        assert!(residual(intercept).0[0].abs() <= 2e-14, "independent scalar root");
        for degree in 1..=5 {
            let known = residual(intercept);
            for g in 0..=degree {
                let slot = OraclePolynomial::slot(degree - g, g);
                intercept.0[slot] = -known.0[slot] / jacobian;
            }
        }
        let constraint = residual(intercept);
        assert!(constraint.0.iter().all(|x| x.is_finite() && x.abs() <= 2e-12),
            "polynomial calibration identity: {:?}", constraint.0);
        let signed = OraclePolynomial::constant(0.0)
            .add_scaled(intercept.add_scaled(slope, scale * z), 2.0 * y - 1.0);
        OraclePolynomial::constant(0.0).add_scaled(signed.normal_cdf().log(), -weight)
    }

    fn exact_oracle_scaled_error(actual: f64, expected: f64) -> f64 {
        if !actual.is_finite() || !expected.is_finite() {
            return f64::INFINITY;
        }
        (actual - expected).abs() / actual.abs().max(expected.abs()).max(1.0)
    }

    #[test]
    fn empirical_rigid_all_channels_match_independent_polynomial_932() {
        let grid = test_grid();
        let rows = [
            (0.25, 0.30, 0.4, 1.0, 1.0),
            (-0.6, -0.45, -1.0, 0.0, 0.8),
            (0.05, 0.0, 0.1, 1.0, 1.3),
            (0.85, -0.15, 0.6, 0.0, 0.9),
            (-1.1, 0.55, -0.5, 1.0, 1.1),
            (2.1, 0.45, 1.6, 0.0, 0.7),
            (-2.4, -0.55, -1.4, 1.0, 1.4),
        ];
        let mut worst = [0.0_f64; 6];
        let mut checked = [0usize; 6];
        for frailty_sd in [None, Some(0.6)] {
            for (row, &(m, g, z, y, w)) in rows.iter().enumerate() {
                let family = empirical_family(vec![y], vec![z], vec![w], frailty_sd, grid.clone());
                let marginal = bernoulli_marginal_link_map(
                    &InverseLink::Standard(gam_problem::StandardLink::Probit), m,
                ).expect("marginal link");
                let (value, gradient, hessian) =
                    family.rigid_row_kernel_eval(0, marginal, g).expect("value, gradient, Hessian");
                let third = family.rigid_row_third_full(0, marginal, g).expect("third order");
                let fourth = family.rigid_row_fourth_full(0, marginal, g).expect("fourth order");
                let fifth = family.rigid_row_fifth_full(0, marginal, g).expect("fifth order");
                let oracle = independent_rigid_polynomial(
                    m, g, z, y, w, family.probit_frailty_scale(), &grid,
                );
                let mut check = |actual: f64, axes: &[usize]| {
                    let expected = oracle.derivative(axes);
                    let error = exact_oracle_scaled_error(actual, expected);
                    assert!(error <= 1e-9,
                        "frailty={frailty_sd:?} row={row} axes={axes:?}: actual={actual:.16e} expected={expected:.16e} scaled_error={error:.3e}");
                    worst[axes.len()] = worst[axes.len()].max(error);
                    checked[axes.len()] += 1;
                };
                check(value, &[]);
                for a in 0..2 {
                    check(gradient[a], &[a]);
                    for b in 0..2 {
                        check(hessian[a][b], &[a, b]);
                        for c in 0..2 {
                            check(third[a][b][c], &[a, b, c]);
                            for d in 0..2 {
                                check(fourth[a][b][c][d], &[a, b, c, d]);
                                for e in 0..2 {
                                    check(fifth[a][b][c][d][e], &[a, b, c, d, e]);
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(checked, [14, 28, 56, 112, 224, 448]);
        eprintln!("EMPIRICAL-RIGID-POLYNOMIAL-932 checked={checked:?} worst_scaled_error={worst:?}");
    }
}
