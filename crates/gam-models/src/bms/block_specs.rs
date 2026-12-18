use super::*;
use crate::survival::lognormal_kernel::{FrailtyIdentification, frailty_identification};
use faer::Side;
use gam_linalg::faer_ndarray::{FaerEigh, fast_ab, fast_atb};
use gam_linalg::roundoff::{accumulation_growth, factor_singular_band};

/// Sup-norm of the FITTED marginal linear predictor `η = X·β` at which the
/// probit model becomes numerically degenerate. This is the decisive
/// separation quantity — raw coefficient magnitude is NOT, because the
/// thin-plate / Duchon marginal bases are non-orthonormal and ill-conditioned,
/// so a smooth, bounded fitted surface can carry large-and-cancelling
/// coefficients (e.g. `β=[60,-60]` on two collinear columns yields a bounded
/// `Xβ`). The probit information `φ(η)²/[Φ(η)(1−Φ(η))]` only collapses once
/// `|η|` is enormous: `Φ(−35) ≈ 1e−268` is still representable, but by `|η|≈38`
/// the tail probability underflows to exactly 0 in `f64` and the per-row
/// Fisher weight vanishes. We trip the guard at 35 — comfortably inside the
/// representable range yet far beyond any legitimately fitted predictor (a
/// converged penalized probit surface keeps `|η|` at single/low-double digits),
/// so a true separating direction (whose `|η|→∞`) still trips it while a
/// well-fitted ill-conditioned surface does not.
pub(crate) const BMS_PROBIT_SEPARATION_ETA_INF: f64 = 35.0;

// ── Canonical-gauge priority ladder (issue #322) ─────────────────────────────
//
// `canonicalize_for_identifiability_with_operating_scalars` drops a direction two
// blocks share from the block of lower priority. One ordered ladder fixes who
// yields (parametric surfaces > flex deviations, marginal > slope, score_warp >
// link_dev), as in the survival marginal-slope entry.

/// Marginal surface: strictly above the slope surface so a shared affine
/// direction is demoted out of slope, never out of marginal.
pub(super) const GAUGE_PRIORITY_MARGINAL: u8 = 150;
/// Slope surface: one rung below the marginal surface.
pub(super) const GAUGE_PRIORITY_SLOPE: u8 = 120;
/// `score_warp_dev`: above `link_dev` because in mixed-flex configurations
/// link_dev is the residualised block and should yield first.
pub(super) const GAUGE_PRIORITY_SCORE_WARP_DEV: u8 = 80;
/// Default for any deviation auxiliary block not otherwise named; below the
/// parametric default so shared affine directions never demote a parametric
/// block.
pub(super) const GAUGE_PRIORITY_DEVIATION_DEFAULT: u8 = 70;
/// `link_dev`: lowest rung, yields first among the flex deviation blocks.
pub(super) const GAUGE_PRIORITY_LINK_DEV: u8 = 60;

// ── BlockEffectiveJacobian impls for BMS ─────────────────────────────────────
//
// BMS has a single Bernoulli output per row (n_outputs = 1). The observed η is
//
//   η_i = q_i · c_i + s·g_i · z_i
//
// where
//   q_i   = marginal_design[i,:] · β_m + offset_m[i]      (marginal η)
//   g_i   = slope_design[i,:] · β_s + offset_s[i]      (slope η)
//   s     = probit_frailty_scale(gaussian_frailty_sd)
//   c_i   = sqrt(1 + (s·g_i)²)
//
// Per-block Jacobians ∂η_i / ∂β_block:
//
//   Marginal block  → ∂η_i/∂β_m = c_i · M_i
//     (M_i = marginal_design row i; c_i is β-dependent but does not involve β_m)
//
//   Slope block  → ∂η_i/∂β_s = (q_i · s²·g_i / c_i + s·z_i) · G_i
//     (G_i = slope_design row i)
//
// score_warp_dev and link_dev use IFT-corrected η, but the correction adds only a
// direction already in the anchor span, so the identifiability audit reads their
// raw design columns (`jacobian_callback = None`).

/// β-dependent Jacobian for the BMS marginal block.
///
/// ∂η_i/∂β_m = c_i · M\[i,:\]
/// where c_i = sqrt(1 + (s · g_i)²),
///       g_i = G\[i,:\] · β_s + offset_s\[i\],
///       s   = state.probit_frailty_scale.
///
/// `probit_frailty_scale` is read from the evaluation state at call time (not
/// captured at construction) so the callback remains correct across outer-loop
/// σ updates without rebuilding the block spec.
///
/// Designs are pre-densified at construction to avoid repeated materialisation.
pub struct BmsMarginalJacobian {
    /// Dense marginal design: n × p_m.
    pub marginal_dense: Arc<Array2<f64>>,
    /// Dense slope design: n × p_s.
    pub slope_dense: Arc<Array2<f64>>,
    pub offset_m: Array1<f64>,
    pub offset_s: Array1<f64>,
    /// Number of marginal columns (= size of β_m slice in the full β vector).
    pub p_marginal: usize,
}

impl BmsMarginalJacobian {
    pub fn new(
        marginal_dense: Arc<Array2<f64>>,
        slope_dense: Arc<Array2<f64>>,
        offset_m: Array1<f64>,
        offset_s: Array1<f64>,
        p_marginal: usize,
    ) -> Self {
        Self {
            marginal_dense,
            slope_dense,
            offset_m,
            offset_s,
            p_marginal,
        }
    }
}

impl BlockEffectiveJacobian for BmsMarginalJacobian {
    fn effective_jacobian_rows(
        &self,
        state: &FamilyLinearizationState<'_>,
        rows: std::ops::Range<usize>,
    ) -> Result<Array2<f64>, String> {
        let beta = state.beta;
        let s = state.probit_frailty_scale;
        let p_m = self.p_marginal;
        let p_s_block = self.slope_dense.ncols();
        let beta_s_raw = if beta.len() > p_m {
            &beta[p_m..]
        } else {
            &[][..]
        };
        let p_s_use = p_s_block.min(beta_s_raw.len());
        let beta_s = &beta_s_raw[..p_s_use];
        let n = self.marginal_dense.nrows();
        let rows = rows.start.min(n)..rows.end.min(n);
        let p_block = self.marginal_dense.ncols();

        // ∂η_i/∂β_m = c_i · M[i,:], with c_i = sqrt(1 + (s·g_i)²) and
        //   g_i = G[i, :p_s_use] · β_s + offset_s[i].
        //
        // This block owns the slope design and offset, so g_i — and hence
        // c_i — is fully self-computable at the current β for every row,
        // including β = 0 (where g_i = offset_s[i], which carries the fitted
        // slope baseline and is generically nonzero).  There is no external
        // scalar this block cannot reconstruct, so the Jacobian is evaluated
        // directly from owned data with no caller-supplied contract.
        let mut out = Array2::<f64>::zeros((rows.end - rows.start, p_block));
        for i in rows.clone() {
            let g_i = self.offset_s[i]
                + self
                    .slope_dense
                    .row(i)
                    .slice(ndarray::s![..p_s_use])
                    .dot(&ArrayView1::from(beta_s));
            let sg = s * g_i;
            let c_i = (1.0 + sg * sg).sqrt();
            // J[i,:] = c_i · M[i,:]
            let m_row = self.marginal_dense.row(i);
            out.row_mut(i - rows.start).assign(&m_row.mapv(|x| c_i * x));
        }
        Ok(out)
    }

    fn n_outputs(&self) -> usize {
        1
    }

    fn locks_raw_width_reduction(&self) -> bool {
        // The BMS family reads its raw-width internal `marginal_design` and
        // `validate_exact_block_state_shapes` asserts `beta.len() ==
        // marginal_design.ncols()`. The block's spec carries the real (non
        // zero-placeholder) marginal design, so the `#933` gauge-composed
        // reduction cannot silently absorb a dropped column into the callback —
        // a reduced β would desynchronise the raw-width layout the family reads.
        // Keep it at raw width and let the robust Jeffreys curvature regularise
        // any weak cross-block direction (mirrors the survival marginal-slope
        // time-wiggle block).
        true
    }
}

/// β-dependent Jacobian for the BMS slope block.
///
/// ∂η_i/∂β_s = (q_i · s²·g_i / c_i + s·z_i) · G\[i,:\]
/// where q_i = M\[i,:\] · β_m + offset_m\[i\],
///       g_i = G\[i,:\] · β_s + offset_s\[i\],
///       c_i = sqrt(1 + (s·g_i)²),
///       s   = state.probit_frailty_scale.
///
/// `probit_frailty_scale` is read from the evaluation state at call time.
///
/// Designs are pre-densified at construction to avoid repeated materialisation.
pub struct BmsSlopeJacobian {
    /// Dense marginal design: n × p_m.
    pub marginal_dense: Arc<Array2<f64>>,
    /// Dense slope design: n × p_s.
    pub slope_dense: Arc<Array2<f64>>,
    pub offset_m: Array1<f64>,
    pub offset_s: Array1<f64>,
    pub z: Arc<Array1<f64>>,
    /// Number of marginal columns (= start of β_s in the full β vector).
    pub p_marginal: usize,
}

impl BmsSlopeJacobian {
    pub fn new(
        marginal_dense: Arc<Array2<f64>>,
        slope_dense: Arc<Array2<f64>>,
        offset_m: Array1<f64>,
        offset_s: Array1<f64>,
        z: Arc<Array1<f64>>,
        p_marginal: usize,
    ) -> Self {
        Self {
            marginal_dense,
            slope_dense,
            offset_m,
            offset_s,
            z,
            p_marginal,
        }
    }
}

impl BlockEffectiveJacobian for BmsSlopeJacobian {
    fn effective_jacobian_rows(
        &self,
        state: &FamilyLinearizationState<'_>,
        rows: std::ops::Range<usize>,
    ) -> Result<Array2<f64>, String> {
        let beta = state.beta;
        let s = state.probit_frailty_scale;
        let p_m = self.p_marginal;
        let p_m_use = p_m.min(beta.len());
        let beta_m = &beta[..p_m_use];
        let beta_s_raw = if beta.len() > p_m {
            &beta[p_m..]
        } else {
            &[][..]
        };
        let p_s_block = self.slope_dense.ncols();
        let p_s_use = p_s_block.min(beta_s_raw.len());
        let beta_s = &beta_s_raw[..p_s_use];
        let n = self.slope_dense.nrows();
        let rows = rows.start.min(n)..rows.end.min(n);

        // ∂η_i/∂β_s = (q_i · s²·g_i / c_i + s·z_i) · G[i,:] where
        //   q_i = M[i,:] · β_m + offset_m[i],
        //   g_i = G[i,:] · β_s + offset_s[i],
        //   c_i = sqrt(1 + (s·g_i)²),
        //   z_i = self.z[i].
        //
        // This block owns the marginal design, slope design, both offsets,
        // and z, so q_i, g_i, c_i, z_i are all closed-form functions of the
        // current β and owned data — for every row at every β, including β = 0
        // (where g_i = offset_s[i] carries the nonzero fitted slope
        // baseline).  The Jacobian is therefore evaluated directly from owned
        // data with no caller-supplied scalar contract.
        let mut out = Array2::<f64>::zeros((rows.end - rows.start, p_s_block));
        for i in rows.clone() {
            let q_i = self.offset_m[i]
                + self
                    .marginal_dense
                    .row(i)
                    .slice(ndarray::s![..p_m_use])
                    .dot(&ArrayView1::from(beta_m));
            let g_i = self.offset_s[i]
                + self
                    .slope_dense
                    .row(i)
                    .slice(ndarray::s![..p_s_use])
                    .dot(&ArrayView1::from(beta_s));
            let sg = s * g_i;
            let c_i = (1.0 + sg * sg).sqrt();
            let z_i = self.z[i];
            // per-row scalar factor: q_i · s²·g_i / c_i + s·z_i
            let factor = q_i * s * s * g_i / c_i + s * z_i;
            // J[i,:] = factor · G[i,:]
            let g_row = self.slope_dense.row(i);
            out.row_mut(i - rows.start)
                .assign(&g_row.mapv(|x| factor * x));
        }
        Ok(out)
    }

    fn n_outputs(&self) -> usize {
        1
    }

    fn locks_raw_width_reduction(&self) -> bool {
        // The BMS family reads its raw-width internal `slope_design` and
        // `validate_exact_block_state_shapes` asserts `beta.len() ==
        // slope_design.ncols()`. An intercept-only slope (`slope_formula
        // = "1"`) is a constant column perfectly aliased with the marginal
        // intercept; the effective reduced-reparam leaves a width-1 block at raw
        // width (a zero-width reduction would delete the score-effect surface), so
        // the canonicaliser would otherwise column-reduce this block to width 0
        // and hand the family a length-0 β against a width-1 design. Lock it to
        // raw width — the robust Jeffreys curvature regularises the weak aliased
        // direction (mirrors the survival marginal-slope time-wiggle block).
        true
    }
}

/// An exact reduced-basis reparameterization of the BMS slope design through
/// the family's OWN internal `slope_design` geometry, expressed as a single
/// linear map `T` (`p_slope × r`, `r ≤ p_slope`).
///
/// # Why a reduced basis (not a dense design swap)
///
/// The structural confound is that the score-weighted slope channel
/// `diag(factor)·G·β_s` overlaps the effective marginal channel `diag(c)·M·β_m`
/// in the PIRLS row metric `W`, leaving the joint penalised Hessian rank-soft
/// along the shared direction. The shared-solver primitive
/// [`OrthogonalReparam`](gam_solve::orthogonal_reparam::OrthogonalReparam)
/// forms `C̃ = C − M·B`, exactly W-orthogonal to `span(M)` — but `C̃` is a dense
/// design the BMS family's row kernel does NOT consume: the family reads
/// `η_slope = G·β_s` from its own `slope_design` and reconstructs the
/// per-row Jacobian `factor_i · G_i` from that same matrix. A block-level design
/// swap is therefore ignored by the family, and feeding a rank-deficient `C̃` at
/// full width desynchronises the inner identifiable-subspace reduction from the
/// stored design width.
///
/// This builds instead a TRUE reparameterization the family consumes: a
/// full-rank reduced slope design `G_reduced = G·T` (width `r`) plus the
/// penalty projection `S_reduced = Tᵀ S T`. The map is constructed so that the
/// directions of raw slope coefficient space whose effective weighted image
/// is W-explained by the marginal span are removed (they carry ~zero curvature
/// in the W-orthogonalised effective Gram), and the surviving `r` directions are
/// full-rank.
///
/// # The math
///
/// At the rigid pilot, the effective Jacobians are
///
/// ```text
///     M_eff = diag(c) · M        (n × p_m),   c_i = sqrt(1 + (s·g_i)²)
///     G_eff = diag(f) · G        (n × p_g),   f_i = q_i·s²·g_i/c_i + s·z_i
/// ```
///
/// In the row metric `W` the component of the effective slope design that is
/// W-orthogonal to `span(M_eff)` has the raw-coordinate Gram
///
/// ```text
///     Gtt = G_effᵀ W G_eff − (G_effᵀ W M_eff)(M_effᵀ W M_eff)⁺(M_effᵀ W G_eff)
/// ```
///
/// (a `p_g × p_g` PSD matrix in the raw slope coefficient coordinates). A
/// direction is confounded when the generalized eigenvalue of
/// `Gtt v = μ C v`, `C = G_effᵀ W G_eff`, is zero: none of its effective energy
/// survives the marginal span. The reduced transform `T` is an orthonormal
/// basis of the directions with `μ` outside the rounding band of 0, decided
/// scale-free through principal angles (see
/// [`reduced_slope_transform_effective`]). The new design `G_reduced = G·T`, the
/// reparameterized penalty `S_reduced = Tᵀ S T`, and the round-trip
/// `β_slope = T·β'` make the family's geometry consistent at width `r` and
/// recover the original-basis slope coefficients for prediction/reporting.
#[derive(Debug, Clone)]
pub(super) struct ReducedSlopeReparam {
    /// Reduced transform `T` (`p_slope × r`). `G_reduced = G·T`,
    /// `β_slope = T·β'`, `S_reduced = Tᵀ S T`.
    pub(super) transform: Array2<f64>,
}

impl ReducedSlopeReparam {
    /// Original (full) slope width `p_slope`.
    #[inline]
    pub(super) fn original_cols(&self) -> usize {
        self.transform.nrows()
    }

    /// Reduced width `r`.
    #[inline]
    pub(super) fn reduced_cols(&self) -> usize {
        self.transform.ncols()
    }

}

/// The fit's saved-frame lift `J = blockdiag(I, T, I, …)` over its fitted
/// blocks: the slope block (block 1) returns to the original basis
/// `β_slope = T·β'`, and every other block (the marginal and any flex or residual
/// block) is carried as is.
pub(super) fn reduced_slope_saved_frame(
    reparam: &ReducedSlopeReparam,
    blocks: &[gam_solve::model_types::FittedBlock],
) -> Result<gam_problem::Gauge, String> {
    let slope_width = blocks.get(1).map(|block| block.beta.len());
    if slope_width != Some(reparam.reduced_cols()) {
        return Err(format!(
            "reduced slope reparam: the fitted slope block has width {slope_width:?}, the \
             reduced basis has {}",
            reparam.reduced_cols()
        ));
    }
    let transforms: Vec<Array2<f64>> = blocks
        .iter()
        .enumerate()
        .map(|(index, block)| {
            if index == 1 {
                reparam.transform.clone()
            } else {
                Array2::eye(block.beta.len())
            }
        })
        .collect();
    Ok(gam_problem::Gauge::from_block_transforms(&transforms))
}

/// Build the reduced-basis slope reparameterization (see
/// [`ReducedSlopeReparam`]) from the rigid-pilot EFFECTIVE Jacobian geometry,
/// in the PIRLS row metric `W`. Extracts the dense pilot designs and delegates
/// the geometry to [`reduced_slope_transform_effective`]. Returns `Ok(None)`
/// when there is no slope/marginal span or no effective-confounded direction
/// to remove (`r == p_g`); the caller then keeps the raw design. A fully
/// confounded block (`r == 0`: the entire effective slope image is
/// W-explained by the effective marginal span) is an error: the data identify
/// only the sum of the marginal and score-slope surfaces, so any fitted
/// decomposition would be an arbitrary penalty artifact.
pub(super) fn build_reduced_slope_reparam(
    marginal_design: &TermCollectionDesign,
    slope_design: &TermCollectionDesign,
    z: &Array1<f64>,
    row_metric: &Array1<f64>,
    marginal_offset: &Array1<f64>,
    slope_offset: &Array1<f64>,
    marginal_baseline: f64,
    baseline_slope: f64,
    probit_scale: f64,
) -> Result<Option<ReducedSlopeReparam>, String> {
    let marginal = marginal_design
        .design
        .try_to_dense_arc("build_reduced_slope_reparam::marginal")?;
    let slope = slope_design
        .design
        .try_to_dense_arc("build_reduced_slope_reparam::slope")?;
    let n = marginal.nrows();
    if slope.nrows() != n
        || z.len() != n
        || row_metric.len() != n
        || marginal_offset.len() != n
        || slope_offset.len() != n
    {
        return Err(format!(
            "reduced slope reparam row mismatch: marginal={}, slope={}, z={}, row_metric={}, marginal_offset={}, slope_offset={}",
            marginal.nrows(),
            slope.nrows(),
            z.len(),
            row_metric.len(),
            marginal_offset.len(),
            slope_offset.len(),
        ));
    }
    let p_m = marginal.ncols();
    let p_g = slope.ncols();
    if p_m == 0 || p_g == 0 {
        return Ok(None);
    }
    if !marginal_baseline.is_finite()
        || !baseline_slope.is_finite()
        || !probit_scale.is_finite()
        || probit_scale <= 0.0
        || z.iter().any(|v| !v.is_finite())
        || row_metric.iter().any(|v| !v.is_finite() || *v < 0.0)
        || marginal_offset.iter().any(|v| !v.is_finite())
        || slope_offset.iter().any(|v| !v.is_finite())
    {
        return Err(
            "reduced slope reparam requires finite pilot geometry and finite non-negative row metric"
                .to_string(),
        );
    }

    // The joint Hessian the inner solve factorises is built from the EFFECTIVE
    // BMS Jacobians, not the raw design. At the rigid pilot,
    //   ∂η_i/∂β_m = c_i · M_i,   c_i = sqrt(1 + (s·g_i)²)
    //   ∂η_i/∂β_s = f_i · G_i,   f_i = q_i·s²·g_i/c_i + s·z_i
    // so a raw slope direction `v` is rank-soft in the joint Hessian iff its
    // EFFECTIVE image `diag(f)·G·v` is W-explained by `span(diag(c)·M)` — NOT iff
    // raw `G·v` is W-explained by `span(M)`. Auditing the raw design removes the
    // wrong directions; the reduced basis is built from the effective Schur Gram.
    // The pure-array geometry lives in `reduced_slope_transform_effective` so
    // it can be unit-tested directly against the raw-vs-effective counterexample.
    match reduced_slope_transform_effective(
        marginal.view(),
        slope.view(),
        z,
        row_metric,
        marginal_offset,
        slope_offset,
        marginal_baseline,
        baseline_slope,
        probit_scale,
    )? {
        ReducedSlopeOutcome::Reduced(transform) => {
            Ok(Some(ReducedSlopeReparam { transform }))
        }
        ReducedSlopeOutcome::FullRank => Ok(None),
        ReducedSlopeOutcome::FullyConfounded => Err(
            "BMS score-slope block is fully confounded with the marginal index: every \
             effective slope direction diag(f)·G·v is W-explained by the effective \
             marginal span at the rigid pilot, so the data identify only the sum of the \
             marginal and score-slope surfaces and the smoothing penalty would select an \
             arbitrary decomposition between them. Refusing to fit; remove the score-slope \
             terms or supply covariates that separate them from the marginal index."
                .to_string(),
        ),
        ReducedSlopeOutcome::VanishingMetric => Err(
            "BMS score-slope confound audit has no geometry: the rigid pilot's probit row \
             metric vanishes on every row where the marginal or score-slope design is \
             supported, so neither surface is measured at the pilot and no confound between \
             them can be decided."
                .to_string(),
        ),
    }
}

/// Whether the Bernoulli marginal-slope likelihood identifies a learned
/// Gaussian-shift frailty scale (gam#3059, gam#2938).
///
/// The probit row likelihood reads the frailty only through the observed slope
/// `s(σ)·g(x)`, `s = 1/√(1+σ²)`, on every route: the anchor solves
/// `Σ_m w_m Φ(a + s·g·u_m) = Φ(q)` and the row evaluates `Φ(a + s·g·z)`. The
/// slope is `g = o + G·β` with the fixed part `o_i = baseline + slope_offset_i`,
/// the one slope surface that part is added to. So this is exactly the survival
/// marginal-slope question, and it is answered by the same span test,
/// [`frailty_identification`], on `G` and `o`. There is no second band.
///
/// This function owns the formation of `o` and nothing else. A slope offset
/// that does not describe the same rows as the slope design is refused by
/// [`frailty_identification`] itself, which already compares the two and names
/// the surface; checking it a second time here would be a second rule for one
/// invariant.
pub(crate) fn learned_frailty_identification(
    slope: ArrayView2<'_, f64>,
    slope_offset: &Array1<f64>,
    baseline_slope: f64,
) -> Result<FrailtyIdentification, String> {
    let fixed = slope_offset.mapv(|offset| offset + baseline_slope);
    frailty_identification(&[slope], fixed.view())
}

/// Distinct outcomes of the effective slope confound audit. `FullRank`
/// (nothing to reduce, `r == p_g`) and `FullyConfounded` (`r == 0`) must not
/// share a signal: keeping the raw design is correct for the former, while for
/// the latter the data identify only a combination of the marginal and
/// score-slope surfaces, and silently retaining the raw columns would let the
/// penalty pick an arbitrary decomposition and report it as an estimate.
#[derive(Debug)]
pub(crate) enum ReducedSlopeOutcome {
    /// Every effective slope direction carries its own curvature; keep the
    /// raw design.
    FullRank,
    /// `0 < r < p_g`: the reduced basis `T` (`p_g × r`) spanning the
    /// identifiable directions.
    Reduced(Array2<f64>),
    /// `r == 0`: the entire effective slope image is W-explained by the
    /// effective marginal span — the block is unidentified.
    FullyConfounded,
    /// Neither effective image has a nonzero column: the row metric vanishes
    /// wherever either design is supported, so the audit has no geometry to
    /// compare the two spans in. Not a confound: nothing is measured (#3217).
    VanishingMetric,
}

/// Build the reduced slope basis `T` (p_g × r) from the EFFECTIVE BMS pilot
/// geometry, in the PIRLS row metric `W`. `T`'s columns span the raw slope
/// coefficient directions whose effective image `diag(f)·G·v` is NOT W-explained
/// by `span(diag(c)·M)` — i.e. the directions the joint Hessian retains real
/// curvature along. Returns [`ReducedSlopeOutcome::FullRank`] when there is
/// nothing to reduce (`r == p_g`, raw design kept) and
/// [`ReducedSlopeOutcome::FullyConfounded`] when the entire effective
/// slope image collapses into the effective marginal span (`r == 0`), so the
/// caller can refuse the unidentified block instead of conflating the two
/// cases. When the row metric leaves both effective images empty it returns
/// [`ReducedSlopeOutcome::VanishingMetric`]: that is the metric's degeneracy,
/// not a confound.
///
/// At the rigid pilot the effective Jacobians are
///     M_eff = diag(c) · M,   c_i = sqrt(1 + (s·g_i)²)
///     G_eff = diag(f) · G,   f_i = q_i·s²·g_i/c_i + s·z_i
/// and the decision is the generalized eigenproblem `Gtt v = μ C v` (gam#3045),
/// with `C = G_effᵀ W G_eff` and `Gtt` the Gram of the part of `√W·G_eff·v`
/// W-orthogonal to `span(M_eff)`. `μ ∈ [0, 1]` is the fraction of direction
/// `v`'s effective energy the marginal span does not explain: `μ = sin²θ` for
/// the principal angles `θ` between the two spans. It is computed as those
/// angles directly, never through the squared Grams:
///
/// 1. each span gets an orthonormal basis from the thin SVD of its
///    column-equilibrated weighted design, so the basis is a property of the
///    span, not of the units a column is recorded in (`G → G·D` leaves every
///    `μ` and every kept image unchanged);
/// 2. an effective slope direction with `C v = 0` carries no curvature at all,
///    is unidentified, and drops first;
/// 3. the singular values of the slope basis's residual off the marginal
///    basis are the sines `sin θ_k`, and direction `k` drops when its curvature
///    is inside the band the joint Hessian forms it within.
///
/// The span bases are resolved at the SVD's backward error
/// ([`factor_singular_band`]: a factorization of an `n × k` matrix with unit
/// columns is exact for a perturbation of relative size `max(n, k)·ε`). The
/// drop decision is not an angle test against that band. What the fit reads is
/// direction `k`'s data curvature in the joint Hessian, `sin²θ_k` along the
/// joint direction `u_k = [a_k; v_k]` whose effective image is the `k`-th
/// residual (`v_k` reaches the slope image, `a_k` profiles out its marginal
/// part), and the Hessian's entries are `n`-row sums, so it forms that curvature
/// within `γ_n·‖|J|·|u_k|‖²` of exact (gam#3045). A direction whose `sin²θ_k` lies
/// inside that band plus twice the sine's own SVD rounding is one the joint
/// Hessian cannot tell from a null direction, however far its sine sits above
/// `max(n, k)·ε`; one above it carries curvature the inner solve can use.
/// `|J|·|u_k|` does not move when a column is rescaled, so neither does the
/// decision. Nothing is tuned.
///
/// `T` is an orthonormal basis of the kept generalized eigendirections, which
/// are `C`-orthogonal to the dropped ones (the complement is coordinate-free).
pub(crate) fn reduced_slope_transform_effective(
    marginal: ArrayView2<'_, f64>,
    slope: ArrayView2<'_, f64>,
    z: &Array1<f64>,
    row_metric: &Array1<f64>,
    marginal_offset: &Array1<f64>,
    slope_offset: &Array1<f64>,
    marginal_baseline: f64,
    baseline_slope: f64,
    probit_scale: f64,
) -> Result<ReducedSlopeOutcome, String> {
    use gam_linalg::faer_ndarray::FaerSvd;

    let n = marginal.nrows();
    let p_m = marginal.ncols();
    let p_g = slope.ncols();
    if p_m == 0 || p_g == 0 {
        return Ok(ReducedSlopeOutcome::FullRank);
    }
    if row_metric.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err(
            "reduced slope reparam requires a finite non-negative row metric".to_string(),
        );
    }

    // Row-metric-weighted effective pilot Jacobians √W·M_eff and √W·G_eff.
    let mut m_eff = Array2::<f64>::zeros((n, p_m));
    let mut g_eff = Array2::<f64>::zeros((n, p_g));
    for i in 0..n {
        let root_w = row_metric[i].sqrt();
        let q_i = marginal_offset[i] + marginal_baseline;
        let g_i = slope_offset[i] + baseline_slope;
        let sg = probit_scale * g_i;
        let c_i = (1.0 + sg * sg).sqrt();
        let f_i = q_i * probit_scale * probit_scale * g_i / c_i + probit_scale * z[i];
        for j in 0..p_m {
            m_eff[[i, j]] = root_w * c_i * marginal[[i, j]];
        }
        for j in 0..p_g {
            g_eff[[i, j]] = root_w * f_i * slope[[i, j]];
        }
    }
    if m_eff.iter().chain(g_eff.iter()).any(|v| !v.is_finite()) {
        return Err(
            "reduced slope reparam: the effective pilot Jacobians are non-finite".to_string(),
        );
    }
    let (marginal_basis, marginal_coefficients) =
        equilibrated_range_basis(&m_eff, factor_singular_band(n, p_m, 1.0))?;
    let (slope_basis, slope_coefficients) =
        equilibrated_range_basis(&g_eff, factor_singular_band(n, p_g, 1.0))?;
    if slope_basis.ncols() == 0 {
        // With the marginal image empty too, the metric measured neither
        // surface: an empty span is not a confound between two (#3217).
        if marginal_basis.ncols() == 0 {
            return Ok(ReducedSlopeOutcome::VanishingMetric);
        }
        // Every effective slope direction has `C v = 0`: no curvature at all.
        return Ok(ReducedSlopeOutcome::FullyConfounded);
    }
    let cosines = (marginal_basis.ncols() > 0).then(|| fast_atb(&marginal_basis, &slope_basis));
    let residual = match cosines.as_ref() {
        Some(cosines) => &slope_basis - &marginal_basis.dot(cosines),
        None => slope_basis.clone(),
    };
    let (_, sines, angle_vt) = residual
        .svd(false, true)
        .map_err(|e| format!("reduced slope reparam: principal-angle SVD failed: {e:?}"))?;
    let angle_vt = angle_vt.ok_or_else(|| {
        "reduced slope reparam: principal-angle SVD returned no right vectors".to_string()
    })?;
    // The joint direction behind sine k, u_k = [a_k; v_k]: v_k = V_Y·q_k reaches the
    // unit slope image U_Y·q_k, and a_k = −V_X·(U_Xᵀ·U_Y)·q_k profiles out its
    // marginal part, so J·u_k is the residual image and its data curvature is
    // exactly sin²θ_k.
    let rotation = angle_vt.t().to_owned();
    let slope_directions = fast_ab(&slope_coefficients, &rotation);
    let marginal_directions = match cosines.as_ref() {
        Some(cosines) => -fast_ab(&marginal_coefficients, &fast_ab(cosines, &rotation)),
        None => Array2::<f64>::zeros((p_m, rotation.ncols())),
    };
    // The joint Hessian forms that curvature as an n-row sum, within
    // γ_n·‖|J|·|u_k|‖² of exact; the product |J|·|u_k| does not move when a column
    // is rescaled (J → J·D, u → D⁻¹·u).
    let mut absolute_curvature = vec![0.0_f64; rotation.ncols()];
    for row in 0..n {
        for (k, total) in absolute_curvature.iter_mut().enumerate() {
            let mut image = 0.0;
            for j in 0..p_m {
                image += m_eff[[row, j]].abs() * marginal_directions[[j, k]].abs();
            }
            for j in 0..p_g {
                image += g_eff[[row, j]].abs() * slope_directions[[j, k]].abs();
            }
            *total += image * image;
        }
    }
    // The SVD of the residual returns each sine within its backward error on
    // ‖R‖ ≤ 1, so a computed sin²θ_k is within twice that of the curvature.
    let sine_rounding = factor_singular_band(n, slope_basis.ncols(), 1.0);
    let kept: Vec<usize> = (0..sines.len())
        .filter(|&k| {
            let formation = accumulation_growth(n) * absolute_curvature[k];
            sines[k] * sines[k] > formation + 2.0 * sine_rounding
        })
        .collect();
    let r = kept.len();
    // r == p_g: no effective-confounded direction to remove — keep the raw
    // design. r == 0: the whole effective slope image is in the effective
    // marginal span — a distinct outcome the caller must refuse, never a
    // keep-the-raw-design signal (the raw columns would be an arbitrary
    // penalty-selected decomposition of an unidentified sum).
    if r == p_g {
        return Ok(ReducedSlopeOutcome::FullRank);
    }
    if r == 0 {
        return Ok(ReducedSlopeOutcome::FullyConfounded);
    }
    // Raw coefficients of the kept generalized eigendirections, then an
    // orthonormal basis of their span.
    let mut kept_angles = Array2::<f64>::zeros((slope_basis.ncols(), r));
    for (out_col, &k) in kept.iter().enumerate() {
        kept_angles.column_mut(out_col).assign(&angle_vt.row(k));
    }
    let directions = fast_ab(&slope_coefficients, &kept_angles);
    let (transform, _, _) = directions
        .svd(true, false)
        .map_err(|e| format!("reduced slope reparam: reduced-basis SVD failed: {e:?}"))?;
    let transform = transform.ok_or_else(|| {
        "reduced slope reparam: reduced-basis SVD returned no left vectors".to_string()
    })?;
    if transform.dim() != (p_g, r) || transform.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "reduced slope reparam: reduced transform is {:?}, expected finite {p_g}x{r}",
            transform.dim()
        ));
    }
    Ok(ReducedSlopeOutcome::Reduced(transform))
}

/// Orthonormal basis `U` (`n × r`) of `range(A)` and the coefficient map `V`
/// (`p × r`) with `A·V = U`, decided on the column-equilibrated `A·D⁻¹`
/// (`D = diag‖A_j‖`) so the rank is a property of the span, not the column
/// units. A zero column is an exact null direction; a singular value at or
/// below `band·σ_max` of the unit-column matrix is inside its rounding band
/// (see [`reduced_slope_transform_effective`]).
fn equilibrated_range_basis(
    a: &Array2<f64>,
    band: f64,
) -> Result<(Array2<f64>, Array2<f64>), String> {
    use gam_linalg::faer_ndarray::FaerSvd;

    let (n, p) = a.dim();
    let live: Vec<(usize, f64)> = (0..p)
        .map(|j| (j, a.column(j).dot(&a.column(j)).sqrt()))
        .filter(|&(_, norm)| norm > 0.0)
        .collect();
    if live.is_empty() {
        return Ok((Array2::zeros((n, 0)), Array2::zeros((p, 0))));
    }
    let mut unit = Array2::<f64>::zeros((n, live.len()));
    for (col, &(j, norm)) in live.iter().enumerate() {
        unit.column_mut(col).assign(&(&a.column(j) / norm));
    }
    let (u, sigma, vt) = unit
        .svd(true, true)
        .map_err(|e| format!("reduced slope reparam: range-basis SVD failed: {e:?}"))?;
    let (u, vt) = u.zip(vt).ok_or_else(|| {
        "reduced slope reparam: range-basis SVD returned no singular vectors".to_string()
    })?;
    let sigma_max = sigma.iter().copied().fold(0.0_f64, f64::max);
    let rank = sigma.iter().filter(|&&s| s > band * sigma_max).count();
    let order: Vec<usize> = {
        let mut order: Vec<usize> = (0..sigma.len()).collect();
        order.sort_by(|&x, &y| sigma[y].total_cmp(&sigma[x]));
        order.truncate(rank);
        order
    };
    let mut basis = Array2::<f64>::zeros((n, rank));
    let mut coefficients = Array2::<f64>::zeros((p, rank));
    for (out_col, &k) in order.iter().enumerate() {
        basis.column_mut(out_col).assign(&u.column(k));
        for (col, &(j, norm)) in live.iter().enumerate() {
            coefficients[[j, out_col]] = vt[[k, col]] / (norm * sigma[k]);
        }
    }
    Ok((basis, coefficients))
}

/// Apply a [`ReducedSlopeReparam`] to a slope `TermCollectionDesign`,
/// producing a new design at the reduced width `r`: the design becomes
/// `G_reduced = G·T`, and every blockwise penalty `S` is reparameterized to
/// `S_reduced = Tᵀ S T` over the full reduced column range `0..r`. The reduced
/// penalty's null space is recomputed from its numerical rank so the REML
/// log-determinant accounting stays consistent at the reduced width.
pub(super) fn reparameterize_slope_design_reduced(
    slope_design: &TermCollectionDesign,
    reparam: &ReducedSlopeReparam,
) -> Result<TermCollectionDesign, String> {
    let g = slope_design
        .design
        .try_to_dense_arc("reparameterize_slope_design_reduced::slope")?;
    let p_g = g.ncols();
    if p_g != reparam.original_cols() {
        return Err(format!(
            "reduced slope reparam width mismatch: design has {p_g} cols, transform expects {}",
            reparam.original_cols()
        ));
    }
    let t = &reparam.transform;
    let r = reparam.reduced_cols();
    // G_reduced = G·T   (n × r).
    let g_reduced = fast_ab(&g, t);

    // Reparameterize each penalty: embed its local block at full width p_g, then
    // form S_reduced = Tᵀ S T (r × r) over the whole reduced column range.
    let mut new_penalties: Vec<gam_terms::smooth::BlockwisePenalty> =
        Vec::with_capacity(slope_design.penalties.len());
    let mut new_nullspace_dims: Vec<usize> = Vec::with_capacity(slope_design.penalties.len());
    for bp in &slope_design.penalties {
        let mut full = Array2::<f64>::zeros((p_g, p_g));
        full.slice_mut(s![bp.col_range.clone(), bp.col_range.clone()])
            .assign(&bp.local);
        // S_reduced = Tᵀ (S) T.
        let st = fast_ab(&full, t); // p_g × r
        let mut s_reduced = fast_atb(t, &st); // r × r
        s_reduced = (&s_reduced + &s_reduced.t()) * 0.5;
        // Null-space dimension of the reduced penalty = r − rank(S_reduced), with
        // the rank counted on the REML engine's positive eigenspace, so the
        // declared nullspace is the one the penalty pseudo-logdet resolves.
        let (evals, _) = s_reduced
            .eigh(Side::Lower)
            .map_err(|e| format!("reduced slope penalty eigendecomposition failed: {e:?}"))?;
        let threshold = gam_solve::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold(
            evals
                .as_slice()
                .ok_or_else(|| "reduced slope penalty eigenvalues are not contiguous".to_string())?,
        );
        let rank = evals.iter().filter(|&&v| v > threshold).count();
        let nullspace_dim = r.saturating_sub(rank);
        new_penalties.push(gam_terms::smooth::BlockwisePenalty::new(0..r, s_reduced));
        new_nullspace_dims.push(nullspace_dim);
    }

    let new_design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(g_reduced));
    // The reduced slope block is a single dense smooth-like surface over the
    // reparameterized coordinates; it carries no parametric/random-effect/
    // intercept structure of its own (those live in the marginal block), so the
    // structural ranges collapse to empty and the smooth metadata is cleared.
    // The penalties + nullspace_dims above are what the joint REML consumes.
    Ok(TermCollectionDesign {
        design: new_design,
        // Reparameterization changes only the coefficient chart G -> G T.
        // The known affine row function is coefficient-independent and must
        // therefore pass through unchanged.
        affine_offset: slope_design.affine_offset.clone(),
        penalties: new_penalties,
        nullspace_dims: new_nullspace_dims,
        penaltyinfo: Vec::new(),
        linear_constraints: None,
        intercept_range: 0..0,
        linear_ranges: Vec::new(),
        linear_function_masses: Vec::new(),
        random_effect_ranges: Vec::new(),
        exchangeable_ranges: Vec::new(),
        curve_averages: Vec::new(),
        random_effect_cells: Vec::new(),
        smooth: gam_terms::smooth::SmoothDesign {
            term_designs: Vec::new(),
            terms: Vec::new(),
        },
    })
}

/// Sup-norm of the fitted marginal linear predictor `η = X·β` restricted to a
/// subset of the marginal design's columns. The mask selects which columns of
/// `design.design` (length `design.design.ncols()`) contribute.
/// Returns `0.0` for an empty design. This is the decisive separation quantity: the probit Fisher weight
/// collapses with `|η|`, not with `‖β‖` (an ill-conditioned non-orthonormal
/// Duchon/thin-plate basis carries large cancelling coefficients on a smooth,
/// bounded surface).
fn marginal_fitted_eta_sup_norm(design: &TermCollectionDesign, masked_beta: &Array1<f64>) -> f64 {
    let x = &design.design;
    let n = x.nrows();
    if n == 0 || x.ncols() == 0 {
        return 0.0;
    }
    let mut sup = 0.0_f64;
    for row in 0..n {
        let eta = x.dot_row_view(row, masked_beta.view());
        if eta.is_finite() {
            sup = sup.max(eta.abs());
        }
    }
    sup
}

/// Zero every entry of `beta` outside the parametric (penalty-nullspace)
/// marginal columns — the intercept and the single-penalty linear terms. These
/// are the directions an unpenalized fit can genuinely separate along (no
/// smoothness penalty bounds them), so their fitted contribution is tested on
/// the same η scale.
fn mask_parametric_columns(
    design: &TermCollectionDesign,
    spec: &TermCollectionSpec,
    full: &Array1<f64>,
) -> Array1<f64> {
    let ncols = design.design.ncols();
    let mut masked = Array1::<f64>::zeros(ncols);
    if design.intercept_range.len() == 1 {
        let idx = design.intercept_range.start;
        if idx < ncols {
            masked[idx] = full[idx];
        }
    }
    for (linear, (_, range)) in spec.linear_terms.iter().zip(design.linear_ranges.iter()) {
        if linear.double_penalty {
            continue;
        }
        for col in range.clone() {
            if col < ncols {
                masked[col] = full[col];
            }
        }
    }
    masked
}

/// Decide whether the converged marginal fit has genuinely separated, using the
/// FITTED predictor sup-norm `|η|∞` (not raw `|β|∞`). Two arms share the
/// numerical-degeneracy threshold [`BMS_PROBIT_SEPARATION_ETA_INF`]:
///   - parametric arm: the penalty-nullspace columns' fitted contribution
///     (an unpenalized direction can run to infinity);
///   - full arm: the whole marginal surface's fitted predictor.
/// The raw `|β|∞` (and its term label) is reported only as diagnostic context;
/// it never gates the abort. When `|η|∞` is below threshold the converged
/// penalized fit is numerically trustworthy and this returns `None` — no error,
/// even if individual coefficients are large.
pub(crate) fn bernoulli_marginal_slope_runaway_error_from_beta(
    block_beta: ArrayView1<'_, f64>,
    design: &TermCollectionDesign,
    spec: &TermCollectionSpec,
    inner_converged: bool,
    eval_label: &str,
) -> Option<String> {
    let full_beta = block_beta.to_owned();
    let parametric_beta = mask_parametric_columns(design, spec, &full_beta);

    let eta_parametric = marginal_fitted_eta_sup_norm(design, &parametric_beta);
    let eta_full = marginal_fitted_eta_sup_norm(design, &full_beta);

    let (eta_inf, explanation) = if eta_parametric >= BMS_PROBIT_SEPARATION_ETA_INF {
        (
            eta_parametric,
            "an unpenalized parametric marginal direction has no stable finite probit optimum and its fitted predictor has run to the probit underflow scale",
        )
    } else if eta_full >= BMS_PROBIT_SEPARATION_ETA_INF {
        (
            eta_full,
            "a marginal direction is trading off against the slope surface; this is the under-constrained marginal/slope coupling that appears when the score is correlated with the shared surface covariates",
        )
    } else {
        // |η|∞ is bounded: even if raw coefficients are large (ill-conditioned
        // non-orthonormal basis with cancellation), the converged penalized
        // probit fit is numerically trustworthy. Do NOT abort.
        return None;
    };

    let inner_status = if inner_converged {
        "the inner solve reached a KKT certificate at this separation-scale predictor"
    } else {
        "the inner solve failed while already carrying a separation-scale predictor"
    };
    // Raw |β|∞ context (decisive quantity is |η|∞ above).
    let beta_abs = full_beta
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));

    Some(format!(
        "bernoulli marginal-slope probit marginal/slope runaway detected in block \
         'marginal_surface' during {eval_label}: the fitted marginal predictor has \
         |η|∞={eta_inf:.3e} (numerical-degeneracy threshold \
         {BMS_PROBIT_SEPARATION_ETA_INF:.1}; raw |β|∞={beta_abs:.3e} is reported for \
         context only and does not gate this diagnostic). The joint design is \
         identifiable; {explanation}. {inner_status}. The robust Jeffreys curvature \
         path is already installed for this fit, so this diagnostic means the current \
         coupled surface still drives the linear predictor to the probit underflow \
         scale rather than a request for an external bias-reduction prior. Reduce or \
         reparameterize the coupled marginal/slope surface, or use a \
         lower-dimensional slope interaction. This is not a \
         Matérn/Duchon polynomial-nullspace or cross-block gauge-priority \
         failure."
    ))
}

pub(crate) fn bernoulli_marginal_slope_runaway_error(
    warm_start: &CustomFamilyWarmStart,
    design: &TermCollectionDesign,
    spec: &TermCollectionSpec,
    inner_converged: bool,
    eval_label: &str,
) -> Option<String> {
    let block_beta = warm_start.block_beta_view(0)?;
    bernoulli_marginal_slope_runaway_error_from_beta(
        block_beta,
        design,
        spec,
        inner_converged,
        eval_label,
    )
}

pub(crate) fn build_marginal_blockspec_bms(
    design: &TermCollectionDesign,
    baseline: f64,
    offset: &Array1<f64>,
    rho: Array1<f64>,
    beta_hint: Option<Array1<f64>>,
    slope_design: &TermCollectionDesign,
    slope_offset: &Array1<f64>,
    baseline_slope: f64,
) -> Result<ParameterBlockSpec, String> {
    let offset_m = offset + baseline;
    let offset_s = slope_offset + baseline_slope;
    let marginal_dense = design
        .design
        .try_to_dense_arc("build_marginal_blockspec_bms::marginal")?;
    let slope_dense = slope_design
        .design
        .try_to_dense_arc("build_marginal_blockspec_bms::slope")?;
    let callback: Arc<dyn BlockEffectiveJacobian> = Arc::new(BmsMarginalJacobian {
        marginal_dense: Arc::clone(&marginal_dense),
        slope_dense,
        offset_m: offset_m.clone(),
        offset_s,
        p_marginal: marginal_dense.ncols(),
    });
    Ok(ParameterBlockSpec {
        name: "marginal_surface".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            (*marginal_dense).clone(),
        )),
        offset: offset_m,
        penalties: design.penalties_as_penalty_matrix(),
        nullspace_dims: design.nullspace_dims.clone(),
        initial_log_lambdas: rho,
        initial_beta: beta_hint,
        // A high-dimensional smooth here can span a direction of the slope basis;
        // the slope block yields it (#322).
        gauge_priority: GAUGE_PRIORITY_MARGINAL,
        jacobian_callback: Some(callback),
        ..ParameterBlockSpec::defaults()
    })
}

pub(crate) fn build_slope_blockspec_bms(
    design: &TermCollectionDesign,
    baseline: f64,
    offset: &Array1<f64>,
    rho: Array1<f64>,
    beta_hint: Option<Array1<f64>>,
    marginal_design: &TermCollectionDesign,
    marginal_offset: &Array1<f64>,
    marginal_baseline: f64,
    z: Arc<Array1<f64>>,
) -> Result<ParameterBlockSpec, String> {
    let offset_s = offset + baseline;
    let offset_m = marginal_offset + marginal_baseline;
    let marginal_dense = marginal_design
        .design
        .try_to_dense_arc("build_slope_blockspec_bms::marginal")?;
    let slope_dense = design
        .design
        .try_to_dense_arc("build_slope_blockspec_bms::slope")?;
    let callback: Arc<dyn BlockEffectiveJacobian> = Arc::new(BmsSlopeJacobian {
        p_marginal: marginal_dense.ncols(),
        marginal_dense,
        slope_dense: Arc::clone(&slope_dense),
        offset_m,
        offset_s: offset_s.clone(),
        z,
    });
    Ok(ParameterBlockSpec {
        name: "slope_surface".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            (*slope_dense).clone(),
        )),
        offset: offset_s,
        penalties: design.penalties_as_penalty_matrix(),
        nullspace_dims: design.nullspace_dims.clone(),
        initial_log_lambdas: rho,
        initial_beta: beta_hint,
        gauge_priority: GAUGE_PRIORITY_SLOPE,
        jacobian_callback: Some(callback),
        ..ParameterBlockSpec::defaults()
    })
}

pub(crate) fn build_deviation_aux_blockspec(
    name: &str,
    prepared: &DeviationPrepared,
    rho: Array1<f64>,
    beta_hint: Option<Array1<f64>>,
) -> Result<ParameterBlockSpec, String> {
    let mut block = prepared.block.clone();
    block.initial_log_lambdas = Some(rho);
    let candidate_beta = beta_hint.or_else(|| Some(Array1::<f64>::zeros(block.design.ncols())));
    block.initial_beta = candidate_beta
        .map(|beta| {
            let zero = Array1::<f64>::zeros(beta.len());
            project_monotone_feasible_beta(&prepared.runtime, &zero, &beta, name)
        })
        .transpose()?;
    let mut spec = block.intospec(name)?;
    // Deviation blocks model pure shape modifications on top of the parametric
    // blocks, so they yield every direction they share with one.
    spec.gauge_priority = match name {
        "link_dev" => GAUGE_PRIORITY_LINK_DEV,
        // score_warp_dev gets a slightly higher priority than link_dev
        // because in mixed-flex configurations (both blocks present)
        // link_dev is the residualised one (orthogonalised against the
        // parametric anchors PLUS the already-prepared score_warp
        // basis at construction time); link_dev should therefore yield
        // first when an alias still survives into the joint design.
        "score_warp_dev" => GAUGE_PRIORITY_SCORE_WARP_DEV,
        _ => GAUGE_PRIORITY_DEVIATION_DEFAULT,
    };
    Ok(spec)
}

pub(crate) fn push_deviation_aux_blockspecs(
    blocks: &mut Vec<ParameterBlockSpec>,
    rho: &Array1<f64>,
    cursor: &mut usize,
    score_warp_prepared: Option<&DeviationPrepared>,
    link_dev_prepared: Option<&DeviationPrepared>,
    score_warp_beta_hint: Option<Array1<f64>>,
    link_dev_beta_hint: Option<Array1<f64>>,
) -> Result<(), String> {
    fn take_rho_slice(
        rho: &Array1<f64>,
        cursor: &mut usize,
        count: usize,
        block_name: &str,
    ) -> Result<Array1<f64>, String> {
        let start = *cursor;
        let end = start.checked_add(count).ok_or_else(|| {
            format!("{block_name} penalty-rho range overflow: start={start}, count={count}")
        })?;
        if end > rho.len() {
            return Err(format!(
                "{block_name} penalty-rho range {start}..{end} exceeds rho length {}",
                rho.len()
            ));
        }
        let slice = rho.slice(s![start..end]).to_owned();
        *cursor = end;
        Ok(slice)
    }

    if let Some(prepared) = score_warp_prepared {
        let rho_h = take_rho_slice(
            rho,
            cursor,
            prepared.block.penalties.len(),
            "score_warp_dev",
        )?;
        blocks.push(build_deviation_aux_blockspec(
            "score_warp_dev",
            prepared,
            rho_h,
            score_warp_beta_hint,
        )?);
    }
    if let Some(prepared) = link_dev_prepared {
        let rho_w = take_rho_slice(rho, cursor, prepared.block.penalties.len(), "link_dev")?;
        blocks.push(build_deviation_aux_blockspec(
            "link_dev",
            prepared,
            rho_w,
            link_dev_beta_hint,
        )?);
    }
    Ok(())
}

#[cfg(test)]
mod deviation_penalty_layout_tests {
    use super::*;

    fn prepared_with_penalty_orders(orders: Vec<usize>) -> DeviationPrepared {
        let seed = Array1::linspace(-1.0, 1.0, 48);
        let config = DeviationBlockConfig {
            degree: 3,
            num_internal_knots: 6,
            penalty_order: *orders.first().expect("test requires a penalty order"),
            penalty_orders: orders,
            double_penalty: false,
            monotonicity_eps: 0.0,
        };
        build_score_warp_deviation_block_from_seed(&seed, &config)
            .expect("test deviation block must build")
    }

    #[test]
    fn composed_score_link_rho_layout_advances_by_emitted_counts_2315() {
        // Unequal component counts and disjoint sentinels: a length-only assertion cannot detect a
        // cursor that link_dev fails to advance, after which the next consumer reuses link_dev's
        // first rho coordinate.
        let score_warp = prepared_with_penalty_orders(vec![1, 2]);
        let link_dev = prepared_with_penalty_orders(vec![1, 2, 3]);
        assert_eq!(score_warp.block.penalties.len(), 2);
        assert_eq!(link_dev.block.penalties.len(), 3);

        // Coordinate zero stands for an already-consumed core penalty. The final
        // coordinate belongs to whoever reads after the deviation blocks.
        let rho = Array1::from_vec(vec![-101.0, 11.0, 12.0, 21.0, 22.0, 23.0, 31.0]);
        let mut cursor = 1usize;
        let mut blocks = Vec::new();
        push_deviation_aux_blockspecs(
            &mut blocks,
            &rho,
            &mut cursor,
            Some(&score_warp),
            Some(&link_dev),
            None,
            None,
        )
        .expect("composed deviation layout must be realized");

        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].name, "score_warp_dev");
        assert_eq!(
            blocks[0].initial_log_lambdas.as_slice(),
            Some(&[11.0, 12.0][..])
        );
        assert_eq!(blocks[1].name, "link_dev");
        assert_eq!(
            blocks[1].initial_log_lambdas.as_slice(),
            Some(&[21.0, 22.0, 23.0][..])
        );
        assert_eq!(
            cursor, 6,
            "the next consumer must start after every emitted deviation penalty"
        );

    }
}

#[cfg(test)]
mod tests;
