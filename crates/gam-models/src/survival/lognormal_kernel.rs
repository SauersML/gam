//! Shared analytic kernel for latent-variable families with lognormal structure.
//!
//! The kernel object `K_{k,m}(μ, σ) := E[exp(k·U − m·exp(U))]`, where
//! `U ~ N(μ, σ²)`, is the only special function required by all latent families.
//!
//! It satisfies exact μ-recurrences and the corresponding heat-equation
//! σ-identities, so every derivative of a row is a signed sum over kernel
//! bundles at the row's own arguments; the latent survival row program forms
//! those sums from the bundles this module evaluates.

use crate::model_types::EstimationError;
use crate::quadrature::{
    LogSurvivalJet, LogSurvivalSignedValue, QuadratureContext, log_survival_jet,
    lognormal_laplace_unit_log_term_shared,
};
use serde::{Deserialize, Serialize};
use std::fmt;

// ─── Typed errors ────────────────────────────────────────────────────────────

/// Errors produced by the lognormal-kernel frailty/marginal-slope validators.
///
/// Public boundaries that historically returned `Result<_, String>` continue to
/// do so via `.map_err(|e| e.to_string())`; the `Display` impl reproduces the
/// original error strings byte-for-byte.
#[derive(Debug, Clone)]
pub enum LognormalKernelError {
    /// The chosen frailty modifier is not finite-state exact with the
    /// requested marginal-slope family.
    InvalidSpec { reason: String },
}

gam_linalg::impl_reason_error_boilerplate! {
    LognormalKernelError {
        InvalidSpec,
    }
}

// ─── Frailty specification ───────────────────────────────────────────────────

/// How the hazard multiplier frailty loads onto the hazard components.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HazardLoading {
    /// Frailty multiplies the entire hazard: h(t|U) = exp(U) · h_0(t).
    Full,
    /// Frailty multiplies only the disease-like component; an exogenous
    /// background ("Makeham") component is unloaded:
    ///   h(t|U) = exp(U) · h_loaded(t) + h_unloaded(t).
    /// This is the faithful model for Gompertz-Makeham.
    LoadedVsUnloaded,
}

/// Frailty modifier specification at the family level.
///
/// Two structurally different exact modifiers exist:
///
/// 1. **GaussianShift**: additive Gaussian on the final transformation index.
///    Exact for probit families — the existing sextic microcell kernel survives
///    unchanged (just scale denested cell coefficients by 1/√(1+σ²)).
///
/// 2. **HazardMultiplier**: lognormal multiplier on the loaded cumulative hazard.
///    Exact for PH/cloglog families — row likelihoods are finite sums of
///    K_{k,m}(μ, σ) kernel terms.
///
/// These are mathematically distinct families.  Do not mix them.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "scale_kind", rename_all = "kebab-case")]
pub enum FrailtyScale {
    Fixed { sigma: f64 },
    Learned { initial_sigma: f64 },
}

impl FrailtyScale {
    fn validate(self, kind: &str) -> Result<(), LognormalKernelError> {
        match self {
            Self::Fixed { sigma } if sigma.is_finite() && sigma >= 0.0 => Ok(()),
            Self::Fixed { sigma } => Err(LognormalKernelError::InvalidSpec {
                reason: format!(
                    "{kind} frailty Fixed scale requires finite sigma >= 0, got {sigma}"
                ),
            }),
            Self::Learned { initial_sigma }
                if initial_sigma.is_finite() && initial_sigma > 0.0 =>
            {
                Ok(())
            }
            Self::Learned { initial_sigma } => Err(LognormalKernelError::InvalidSpec {
                reason: format!(
                    "{kind} frailty Learned scale requires finite initial_sigma > 0, got {initial_sigma}"
                ),
            }),
        }
    }

    /// Exact log-sigma coordinate and its derived finite domain for a learned
    /// scale. Fixed scales have no optimizer coordinate.
    ///
    /// The domain is `ln(1/√ε)` e-folds either side of the seed, the gradient
    /// resolution every derived ρ-domain edge sits at
    /// (`gam_problem::log_gradient_resolution`, #2812). It replaces a
    /// hand-supplied `[-12, 6]` box that was not centred on the seed
    /// (SPEC rule 20).
    pub(crate) fn learned_log_sigma_coordinate(self) -> Option<(f64, f64, f64)> {
        match self {
            Self::Fixed { .. } => None,
            Self::Learned { initial_sigma } => {
                let seed = initial_sigma.ln();
                let e_folds = -gam_problem::log_gradient_resolution();
                Some((seed, seed - e_folds, seed + e_folds))
            }
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "frailty_kind", rename_all = "kebab-case")]
pub enum FrailtySpec {
    /// No frailty modifier.
    #[default]
    None,
    /// Gaussian shift on the final scalar index: U ~ N(0, σ²) added to η.
    /// Exact for probit: E[Φ(η + U)] = Φ(η / √(1+σ²)).
    /// The existing sextic microcell kernel is preserved.
    GaussianShift {
        scale: FrailtyScale,
    },
    /// Lognormal hazard multiplier: conditional hazard h(t|U) involves exp(U).
    /// Exact for PH/cloglog/survival via K_{k,m} kernel.
    HazardMultiplier {
        scale: FrailtyScale,
        /// How the multiplier loads onto hazard components.
        loading: HazardLoading,
    },
}

impl FrailtySpec {
    /// Whether this spec requests an actual frailty modifier.
    ///
    /// [`FrailtySpec::None`] is the sole "no frailty" value. Family/mode guards
    /// that only support the no-frailty case must reject on this predicate, or they
    /// misclassify every ordinary CLI fit as a frailty request.
    #[inline]
    pub fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// The fixed standard deviation of a Gaussian shift, the only frailty a fitted marginal-slope
    /// model carries; `None` without one.
    pub fn fixed_gaussian_shift_sd(&self) -> Result<Option<f64>, String> {
        match self {
            Self::None => Ok(None),
            Self::GaussianShift { scale: FrailtyScale::Fixed { sigma } } => Ok(Some(*sigma)),
            other => Err(format!(
                "a fitted marginal-slope model takes a Gaussian-shift frailty of fixed scale, not \
                 {other:?}"
            )),
        }
    }

    /// Validate the frailty scale domain independently of a model family.
    pub fn validate(&self) -> Result<(), LognormalKernelError> {
        let (kind, scale) = match self {
            Self::None => return Ok(()),
            Self::GaussianShift { scale } => ("GaussianShift", *scale),
            Self::HazardMultiplier { scale, .. } => ("HazardMultiplier", *scale),
        };
        scale.validate(kind)
    }

    /// Validate that this frailty spec is compatible with score_warp/linkwiggle
    /// cubic marginal-slope families.
    ///
    /// - `GaussianShift` is exact: the sextic microcell kernel is preserved
    ///   (probit scaling by 1/τ, τ = √(1+σ²)).
    /// - `HazardMultiplier` is exact only for PH/cloglog rowwise families.
    ///   It is NOT finite-state exact with score_warp/linkwiggle cubic
    ///   marginal-slope, because the multiplicative frailty breaks the
    ///   polynomial kernel closure that the cubic cell derivatives require.
    ///
    /// Returns an error if the combination is not exactly integrable.
    pub fn validate_for_marginal_slope(&self) -> Result<(), String> {
        self.validate_for_marginal_slope_typed()
            .map_err(|e| e.to_string())
    }

    /// Typed variant of [`Self::validate_for_marginal_slope`] used internally;
    /// the `String`-returning entry point above is preserved as a one-line
    /// shim for external callers.
    pub fn validate_for_marginal_slope_typed(&self) -> Result<(), LognormalKernelError> {
        self.validate()?;
        match self {
            Self::None | Self::GaussianShift { .. } => Ok(()),
            Self::HazardMultiplier { .. } => Err(LognormalKernelError::InvalidSpec {
                reason:
                    "HazardMultiplier frailty is not finite-state exact with score_warp/linkwiggle \
                     cubic marginal-slope families. Use GaussianShift frailty (exact probit scaling) \
                     or use the standalone latent-cloglog/latent-survival families instead."
                        .to_string(),
            }),
        }
    }
}

// ─── Probit frailty scaling ──────────────────────────────────────────────────

#[inline]
fn probit_frailty_scale_components(sigma: f64) -> (f64, f64) {
    let abs_sigma = sigma.abs();
    if abs_sigma > 1.0 {
        let inv = 1.0 / abs_sigma;
        let denom = 1.0 + inv * inv;
        (inv / denom.sqrt(), 1.0 / denom)
    } else {
        let sigma2 = sigma * sigma;
        let denom = 1.0 + sigma2;
        (1.0 / denom.sqrt(), sigma2 / denom)
    }
}

/// Probit frailty scaling factor **with** t-derivatives (t = log σ).
///
/// Provides exact closed-form derivatives of s = 1/√(1+σ²) with respect to
/// t = log(σ) for learnable Gaussian-shift frailty in the marginal-slope
/// families.  For Gaussian frailty on the final probit index
/// E[Φ(η + U)] = Φ(η · s) with s = 1/√(1+σ²); writing α = σ²/(1+σ²) the
/// derivatives are ∂_t s = −α·s and ∂_{tt} s = α(3α−2)·s.
#[derive(Clone, Copy, Debug)]
pub struct ProbitFrailtyScaleJet {
    /// s = 1/√(1+σ²)
    pub s: f64,
    /// ∂_t s = -α·s
    pub ds: f64,
    /// ∂_{tt} s = α(3α−2)·s
    pub d2s: f64,
}

impl ProbitFrailtyScaleJet {
    /// Build the jet from σ (not from t = log σ).
    ///
    /// At σ = 0 the jet degenerates to (s=1, α=0, ds=0, d2s=0), which is
    /// correct: zero frailty means s ≡ 1 independent of t.
    pub fn new(sigma: f64) -> Self {
        let (s, alpha) = probit_frailty_scale_components(sigma);
        Self {
            s,
            ds: -alpha * s,
            d2s: alpha * (3.0 * alpha - 2.0) * s,
        }
    }

    /// Build the jet from t = log(σ) directly.
    pub fn from_log_sigma(log_sigma: f64) -> Self {
        Self::new(log_sigma.exp())
    }
}

// ─── Frailty identification ──────────────────────────────────────────────────

/// Whether a marginal-slope fit's likelihood identifies a Gaussian-shift frailty σ
/// (gam#2938, gam#3059); see [`frailty_identification`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum FrailtyIdentification {
    /// The slope's fixed offset lies in the span of every slope surface it feeds,
    /// within `band`, so any change of σ is absorbed by the slope and the
    /// likelihood does not identify σ. `distance` is the largest relative distance
    /// of the offset from a surface's span.
    NotIdentified { distance: f64, band: f64 },
    /// The offset lies outside surface `surface`'s span by more than `band`, so it
    /// pins the scale of the observed slope and identifies σ.
    IdentifiedByOffset {
        surface: usize,
        distance: f64,
        band: f64,
    },
    /// Surface `surface`'s column space is not separated from rounding at its rank
    /// boundary, so whether the offset leaves it cannot be decided.
    Undecided { surface: usize },
}

/// The resolved rank of a column-equilibrated `rows × cols` design from its
/// singular values in descending order, with the error bar of the computed
/// projector onto its column space; `None` where the rank boundary is not
/// separated from the decomposition's backward error.
///
/// The rank counts the singular values above
/// [`gam_linalg::roundoff::factor_singular_band`], and the projector's error is
/// [`gam_linalg::decision::projector_error_bar`] at the gap between the last kept
/// and the first dropped singular value, with that band as the backward error.
pub(crate) fn resolved_span_error_bar(
    singular_values: &[f64],
    rows: usize,
    cols: usize,
) -> Option<(usize, f64)> {
    let sigma_max = singular_values.first().copied().unwrap_or(0.0);
    let backward_error = gam_linalg::roundoff::factor_singular_band(rows, cols, sigma_max);
    let rank = singular_values
        .iter()
        .take_while(|&&sigma| sigma > backward_error)
        .count();
    let dropped = singular_values.get(rank).copied().unwrap_or(0.0);
    let kept = singular_values.get(rank.checked_sub(1)?).copied()?;
    let bar = gam_linalg::decision::projector_error_bar(kept - dropped, backward_error);
    bar.is_finite().then_some((rank, bar))
}

/// Decide whether the slope's fixed offset identifies a Gaussian-shift frailty σ
/// (gam#2938, gam#3059).
///
/// Every marginal-slope row program reads σ only as the observed slope `s(σ)·g`:
/// the Gaussian-decoupling identity `E_U Φ(η + U) = Φ(s(σ)·η)`,
/// `s(σ) = 1/√(1+σ²)`, rescales the slope while the marginal index enters
/// unscaled. On a slope surface `g = o + Xβ`, with `o` the fixed offset (the
/// caller's offset, the design's affine offset and the pilot's constant), a move
/// `σ ↦ σ′` is undone by any `β′` with `o + Xβ′ = c·(o + Xβ)`, `c = s(σ)/s(σ′)`,
/// and one exists exactly when `o` lies in the span of `X`; the slope penalty
/// follows under `λ ↦ λ/c²`. So σ is identified exactly when `o` leaves the span of
/// some surface it feeds (`surfaces`, one design per surface the offset is added
/// to).
///
/// Each surface's span is taken on its column-equilibrated design, so the decision
/// does not depend on its columns' units, through its thin SVD
/// ([`resolved_span_error_bar`]). With `õ = o/‖o‖` and `U_r` the resolved left
/// singular vectors, the distance `d = ‖õ − U_r U_rᵀ õ‖` is compared with a band
/// that adds the projector's error bar to the rounding of forming `d`:
/// `(√r + 1)·γ_n + √r·γ_r + 2u`. A distance within the band cannot certify that `o`
/// leaves the span, so σ is not identified there.
pub(crate) fn frailty_identification(
    surfaces: &[ndarray::ArrayView2<'_, f64>],
    offset: ndarray::ArrayView1<'_, f64>,
) -> Result<FrailtyIdentification, String> {
    use gam_linalg::faer_ndarray::FaerSvd;
    use gam_linalg::roundoff::{UNIT_ROUNDOFF, accumulation_growth};

    let rows = offset.len();
    if surfaces.is_empty() {
        return Err("frailty identification: no slope surface was given".to_string());
    }
    if offset.iter().any(|value| !value.is_finite()) {
        return Err("frailty identification: the slope offset is not finite".to_string());
    }
    let norm = offset.dot(&offset).sqrt();
    if norm == 0.0 {
        return Ok(FrailtyIdentification::NotIdentified {
            distance: 0.0,
            band: 0.0,
        });
    }
    let unit = offset.mapv(|value| value / norm);
    let mut widest: Option<(f64, f64)> = None;
    for (surface, design) in surfaces.iter().enumerate() {
        if design.nrows() != rows {
            return Err(format!(
                "frailty identification: slope surface {surface} has {} rows for an offset of \
                 {rows}",
                design.nrows()
            ));
        }
        // Equilibrate: each column to unit norm. A zero column spans nothing.
        let columns: Vec<ndarray::Array1<f64>> = design
            .columns()
            .into_iter()
            .filter_map(|column| {
                let length = column.dot(&column).sqrt();
                (length > 0.0).then(|| column.mapv(|value| value / length))
            })
            .collect();
        if columns.is_empty() {
            return Ok(FrailtyIdentification::IdentifiedByOffset {
                surface,
                distance: 1.0,
                band: 0.0,
            });
        }
        let cols = columns.len();
        let mut equilibrated = ndarray::Array2::<f64>::zeros((rows, cols));
        for (index, column) in columns.iter().enumerate() {
            equilibrated.column_mut(index).assign(column);
        }
        let (left, sigma, _) = equilibrated
            .svd(true, false)
            .map_err(|error| format!("frailty identification: surface {surface} SVD: {error}"))?;
        let left = left.ok_or_else(|| {
            format!("frailty identification: surface {surface} SVD returned no left vectors")
        })?;
        let mut order: Vec<usize> = (0..sigma.len()).collect();
        order.sort_by(|&i, &j| sigma[j].total_cmp(&sigma[i]));
        let descending: Vec<f64> = order.iter().map(|&i| sigma[i]).collect();
        let Some((rank, projector)) = resolved_span_error_bar(&descending, rows, cols) else {
            return Ok(FrailtyIdentification::Undecided { surface });
        };
        let mut projected = ndarray::Array1::<f64>::zeros(rows);
        for &index in &order[..rank] {
            let direction = left.column(index);
            projected.scaled_add(direction.dot(&unit), &direction);
        }
        let residual = &unit - &projected;
        let distance = residual.dot(&residual).sqrt();
        let root_rank = (rank as f64).sqrt();
        let band = projector
            + (root_rank + 1.0) * accumulation_growth(rows)
            + root_rank * accumulation_growth(rank)
            + 2.0 * UNIT_ROUNDOFF;
        if distance > band {
            return Ok(FrailtyIdentification::IdentifiedByOffset {
                surface,
                distance,
                band,
            });
        }
        if widest.is_none_or(|(farthest, _)| distance > farthest) {
            widest = Some((distance, band));
        }
    }
    let (distance, band) = widest.unwrap_or((0.0, 0.0));
    Ok(FrailtyIdentification::NotIdentified { distance, band })
}

// ─── Log-space kernel infrastructure ──────────────────────────────────────────
//
// The runtime kernel path stays in log-space until the final ratios are formed,
// avoiding the overflow/underflow and cancellation problems that come from
// exponentiating individual terms too early.

/// Returns `log K_{k,m}(μ,σ)` directly, without exponentiation.
///
/// The value is always finite (or `NEG_INFINITY` when the kernel is zero), so
/// it cannot overflow or underflow.
#[inline]
fn validate_kernel_inputs(m: f64, mu: f64, sigma: f64) -> Result<(), EstimationError> {
    if !m.is_finite() || m < 0.0 {
        crate::bail_invalid_estim!("lognormal kernel requires finite m >= 0, got {m}");
    }
    if !mu.is_finite() || !sigma.is_finite() || sigma < 0.0 {
        crate::bail_invalid_estim!(
            "lognormal kernel requires finite mu and sigma >= 0, got mu={mu}, sigma={sigma}"
        );
    }
    Ok::<(), _>(())
}

/// Kernel bundle storing `log K_{k,m}` values instead of `K_{k,m}`.
#[derive(Clone, Debug)]
pub struct LogLognormalKernelBundle {
    pub log_values: Vec<f64>,
    /// `σ^j · ∂_a^j K_0` for `j = 0..=max_k`, where `a = μ + ln m` is the single
    /// location the `k = 0` kernel depends on (#2610), or `None` at `m = 0`,
    /// where the rungs are closed forms.
    ///
    /// `K_0(m,μ,σ) = S(μ + ln m, σ)` because `m` and `μ` enter only through the
    /// product `m·e^U`. That makes `∂_a` the one derivative the rungs are built
    /// out of:
    ///
    /// ```text
    /// m^k K_k = (−1)^k · ∂_a(∂_a − 1)···(∂_a − k + 1) K_0,
    /// ```
    ///
    /// so a term list over the `K_k` and one over the `∂_a^j K_0` carry the same
    /// information, but not the same conditioning. Reaching `∂_a^4 K_0` through
    /// the rungs means evaluating `−mK_1 + 7m²K_2 − 6m³K_3 + m⁴K_4`, whose
    /// summands are `O(1/σ)` while the sum is `O(1/σ^5)`; here it is one integral.
    /// The scaling by `σ^j` keeps every entry inside the representable range:
    /// `∂_a^4 K_0` itself is `~1e-17` at `log σ = 7`.
    ///
    /// Entry `j = 0` is `log_values[0]` verbatim, so a term list that only
    /// reaches `k = 0` evaluates bit-identically either way.
    pub a_derivatives: Option<LogSurvivalJet>,
}

impl LogLognormalKernelBundle {
    #[inline]
    pub fn get(&self, k: usize) -> f64 {
        self.log_values[k]
    }
}

/// Builds a log-space kernel bundle for `k = 0, 1, …, max_k` at fixed
/// `(m, μ, σ)`.
pub fn log_kernel_bundle(
    quadctx: &QuadratureContext,
    m: f64,
    mu: f64,
    sigma: f64,
    max_k: usize,
) -> Result<LogLognormalKernelBundle, EstimationError> {
    validate_kernel_inputs(m, mu, sigma)?;
    let mut log_values = Vec::with_capacity(max_k + 1);
    let sigma2 = sigma * sigma;
    if !sigma2.is_finite() {
        crate::bail_invalid_estim!(
            "lognormal kernel sigma is outside the finite exact-derivative range: sigma={sigma}"
        );
    }
    let max_kf = max_k as f64;
    let prefix_bound = max_kf * mu.abs() + 0.5 * max_kf * max_kf * sigma2;
    if !prefix_bound.is_finite() {
        crate::bail_invalid_estim!(
            "lognormal kernel bundle prefix is outside the finite exact-derivative range: max_k={max_k}, mu={mu}, sigma={sigma}"
        );
    }
    if m == 0.0 {
        let mut prefix = 0.0;
        for k in 0..=max_k {
            log_values.push(prefix);
            prefix += mu + (k as f64 + 0.5) * sigma2;
        }
        return Ok(LogLognormalKernelBundle {
            log_values,
            a_derivatives: None,
        });
    }

    let log_m = m.ln();
    let shifted_bound = mu.abs() + max_kf * sigma2 + log_m.abs();
    if !shifted_bound.is_finite() {
        crate::bail_invalid_estim!(
            "lognormal kernel bundle shifted location is outside the finite exact-derivative range: max_k={max_k}, m={m}, mu={mu}, sigma={sigma}"
        );
    }
    let mut shifted_mu = mu + log_m;
    let mut prefix = 0.0;
    for k in 0..=max_k {
        let (log_laplace, _) = lognormal_laplace_unit_log_term_shared(quadctx, shifted_mu, sigma);
        log_values.push(if log_laplace.is_finite() {
            prefix + log_laplace
        } else {
            f64::NEG_INFINITY
        });
        prefix += mu + (k as f64 + 0.5) * sigma2;
        shifted_mu += sigma2;
    }
    let log_k0 = log_values[0];
    let a_derivatives = log_k0.is_finite().then(|| {
        let mut jet = log_survival_jet(quadctx, mu + log_m, sigma, max_k);
        jet.scaled_mu_derivatives[0] = LogSurvivalSignedValue {
            log_abs: log_k0,
            sign: 1.0,
            log_cancellation: 0.0,
        };
        jet
    });
    Ok(LogLognormalKernelBundle {
        log_values,
        a_derivatives,
    })
}

// `LatentCLogLogJet5` + `latent_cloglog_jet5` / `latent_cloglog_inverse_link_jet`
// moved DOWN to `crate::quadrature` (#1135), co-located with their analytic
// backend, so the `solver` link layer names them without importing up into
// `families::survival`. Re-exported here so the in-family callers (e.g.
// `family_runtime`) keep resolving.
pub use crate::quadrature::{
    LatentCLogLogJet5, latent_cloglog_inverse_link_jet, latent_cloglog_jet5,
};

// ─── Latent survival sufficient statistics ───────────────────────────────────

/// Event type for compiled survival sufficient statistics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatentSurvivalEventType {
    /// Right-censored: observed alive in the observation window.
    RightCensored,
    /// Exact event: event observed at a known time.
    ExactEvent,
    /// Interval-censored: event known to occur in (t_left, t_right].
    IntervalCensored,
}

impl fmt::Display for LatentSurvivalEventType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RightCensored => write!(f, "right_censored"),
            Self::ExactEvent => write!(f, "exact_event"),
            Self::IntervalCensored => write!(f, "interval_censored"),
        }
    }
}

/// Row-level sufficient statistics for one latent survival observation.
///
/// This is the canonical row representation used by both fitted-family
/// evaluation and saved-model prediction.
///
/// For the full-loading model (frailty multiplies entire hazard):
///   mass_loaded = total cumulative hazard mass
///   mass_unloaded = 0
///
/// For the loaded-vs-unloaded model (Gompertz-Makeham):
///   mass_loaded = integrated disease hazard component
///   mass_unloaded = integrated background hazard component (not frailty-modified)
///
/// The unloaded mass contributes a simple exp(-M_U) prefactor.
#[derive(Clone, Copy, Debug)]
pub struct LatentSurvivalRow {
    pub event_type: LatentSurvivalEventType,
    /// Cumulative nuisance mass at entry: B(a_in).
    /// Zero if there is no left truncation.
    pub mass_entry: f64,
    /// Cumulative nuisance mass at exit/event: B(a_out) or B(a_event).
    pub mass_exit: f64,
    /// For interval censoring: mass at left boundary B(a_L).
    pub mass_left: f64,
    /// For interval censoring: mass at right boundary B(a_R).
    pub mass_right: f64,
    /// For interval censoring: unloaded mass at left boundary.
    pub mass_unloaded_left: f64,
    /// For interval censoring: unloaded mass at right boundary.
    pub mass_unloaded_right: f64,
    /// Unloaded (background) cumulative mass at entry (0 for full loading).
    pub mass_unloaded_entry: f64,
    /// Unloaded (background) cumulative mass at exit.
    pub mass_unloaded_exit: f64,
    /// Loaded instantaneous hazard at event time (for exact events).
    pub hazard_loaded: f64,
    /// Unloaded instantaneous hazard at event time (for exact events).
    pub hazard_unloaded: f64,
}

impl LatentSurvivalRow {
    /// Delayed-entry right-censored row with explicit loaded/unloaded masses.
    ///
    /// `mass_entry` and `mass_exit` are cumulative loaded masses `B_L(a_in)`
    /// and `B_L(a_out)` for this row object. They are not an increment over
    /// `(a_in, a_out]`.
    pub fn right_censored(
        mass_entry: f64,
        mass_exit: f64,
        mass_unloaded_entry: f64,
        mass_unloaded_exit: f64,
    ) -> Self {
        Self {
            event_type: LatentSurvivalEventType::RightCensored,
            mass_entry,
            mass_exit,
            mass_left: 0.0,
            mass_right: 0.0,
            mass_unloaded_left: 0.0,
            mass_unloaded_right: 0.0,
            mass_unloaded_entry,
            mass_unloaded_exit,
            hazard_loaded: 0.0,
            hazard_unloaded: 0.0,
        }
    }

    /// Delayed-entry exact-event row with explicit loaded/unloaded hazard parts.
    pub fn exact_event(
        mass_entry: f64,
        mass_exit: f64,
        mass_unloaded_entry: f64,
        mass_unloaded_exit: f64,
        hazard_loaded: f64,
        hazard_unloaded: f64,
    ) -> Self {
        Self {
            event_type: LatentSurvivalEventType::ExactEvent,
            mass_entry,
            mass_exit,
            mass_left: 0.0,
            mass_right: 0.0,
            mass_unloaded_left: 0.0,
            mass_unloaded_right: 0.0,
            mass_unloaded_entry,
            mass_unloaded_exit,
            hazard_loaded,
            hazard_unloaded,
        }
    }

    /// Delayed-entry interval-censored row with explicit loaded/unloaded masses.
    pub fn interval_censored(
        mass_entry: f64,
        mass_left: f64,
        mass_right: f64,
        mass_unloaded_entry: f64,
        mass_unloaded_left: f64,
        mass_unloaded_right: f64,
    ) -> Self {
        Self {
            event_type: LatentSurvivalEventType::IntervalCensored,
            mass_entry,
            mass_exit: 0.0,
            mass_left,
            mass_right,
            mass_unloaded_left,
            mass_unloaded_right,
            mass_unloaded_entry,
            mass_unloaded_exit: 0.0,
            hazard_loaded: 0.0,
            hazard_unloaded: 0.0,
        }
    }

    pub fn validate(&self) -> Result<(), EstimationError> {
        let fields = [
            ("mass_entry", self.mass_entry),
            ("mass_exit", self.mass_exit),
            ("mass_left", self.mass_left),
            ("mass_right", self.mass_right),
            ("mass_unloaded_left", self.mass_unloaded_left),
            ("mass_unloaded_right", self.mass_unloaded_right),
            ("mass_unloaded_entry", self.mass_unloaded_entry),
            ("mass_unloaded_exit", self.mass_unloaded_exit),
            ("hazard_loaded", self.hazard_loaded),
            ("hazard_unloaded", self.hazard_unloaded),
        ];
        for (name, value) in fields {
            if !value.is_finite() || value < 0.0 {
                crate::bail_invalid_estim!(
                    "latent survival row has invalid {name}={value}; expected a finite non-negative value"
                );
            }
        }

        match self.event_type {
            LatentSurvivalEventType::RightCensored => {
                if self.mass_exit < self.mass_entry {
                    crate::bail_invalid_estim!(
                        "latent survival right-censored row requires mass_exit >= mass_entry, got {} < {}",
                        self.mass_exit,
                        self.mass_entry
                    );
                }
                if self.mass_unloaded_exit < self.mass_unloaded_entry {
                    crate::bail_invalid_estim!(
                        "latent survival right-censored row requires unloaded exit mass >= unloaded entry mass, got {} < {}",
                        self.mass_unloaded_exit,
                        self.mass_unloaded_entry
                    );
                }
                if self.mass_left > 0.0
                    || self.mass_right > 0.0
                    || self.mass_unloaded_left > 0.0
                    || self.mass_unloaded_right > 0.0
                    || self.hazard_loaded > 0.0
                    || self.hazard_unloaded > 0.0
                {
                    crate::bail_invalid_estim!("latent survival right-censored row cannot carry interval masses or event hazards"
                            .to_string(),);
                }
            }
            LatentSurvivalEventType::ExactEvent => {
                if self.mass_exit < self.mass_entry {
                    crate::bail_invalid_estim!(
                        "latent survival exact-event row requires mass_exit >= mass_entry, got {} < {}",
                        self.mass_exit,
                        self.mass_entry
                    );
                }
                if self.mass_unloaded_exit < self.mass_unloaded_entry {
                    crate::bail_invalid_estim!(
                        "latent survival exact-event row requires unloaded exit mass >= unloaded entry mass, got {} < {}",
                        self.mass_unloaded_exit,
                        self.mass_unloaded_entry
                    );
                }
                if self.mass_left > 0.0
                    || self.mass_right > 0.0
                    || self.mass_unloaded_left > 0.0
                    || self.mass_unloaded_right > 0.0
                {
                    crate::bail_invalid_estim!(
                        "latent survival exact-event row cannot carry interval masses"
                    );
                }
                if self.hazard_loaded == 0.0 && self.hazard_unloaded == 0.0 {
                    crate::bail_invalid_estim!("latent survival exact-event row requires a positive loaded or unloaded hazard"
                            .to_string(),);
                }
            }
            LatentSurvivalEventType::IntervalCensored => {
                if self.mass_left < self.mass_entry || self.mass_right < self.mass_left {
                    crate::bail_invalid_estim!(
                        "latent survival interval row requires mass_entry <= mass_left <= mass_right, got entry={}, left={}, right={}",
                        self.mass_entry,
                        self.mass_left,
                        self.mass_right
                    );
                }
                if self.mass_unloaded_left < self.mass_unloaded_entry
                    || self.mass_unloaded_right < self.mass_unloaded_left
                {
                    crate::bail_invalid_estim!(
                        "latent survival interval row requires unloaded_entry <= unloaded_left <= unloaded_right, got entry={}, left={}, right={}",
                        self.mass_unloaded_entry,
                        self.mass_unloaded_left,
                        self.mass_unloaded_right
                    );
                }
                if self.mass_exit > 0.0
                    || self.mass_unloaded_exit > 0.0
                    || self.hazard_loaded > 0.0
                    || self.hazard_unloaded > 0.0
                {
                    crate::bail_invalid_estim!(
                        "latent survival interval row cannot carry exit masses or event hazards"
                            .to_string(),
                    );
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n` points of a covariate on `[-1, 1]` and the slope designs built from it.
    fn covariate(n: usize) -> ndarray::Array1<f64> {
        ndarray::Array1::from_iter((0..n).map(|i| -1.0 + 2.0 * (i as f64 + 0.5) / n as f64))
    }

    fn design(columns: &[ndarray::Array1<f64>]) -> ndarray::Array2<f64> {
        let mut design = ndarray::Array2::<f64>::zeros((columns[0].len(), columns.len()));
        for (index, column) in columns.iter().enumerate() {
            design.column_mut(index).assign(column);
        }
        design
    }

    fn identify(
        surfaces: &[&ndarray::Array2<f64>],
        offset: &ndarray::Array1<f64>,
    ) -> FrailtyIdentification {
        let views: Vec<_> = surfaces.iter().map(|surface| surface.view()).collect();
        frailty_identification(&views, offset.view()).expect("a decision")
    }

    /// gam#2938, gam#3059: the slope's fixed offset identifies a Gaussian-shift frailty
    /// only from outside the slope design's span. Inside it — a constant beside an
    /// intercept, or any combination of the design's columns — a change of σ is absorbed by
    /// the slope; outside it — a curvature the design lacks, or a constant without an
    /// intercept — the offset pins the observed slope's scale.
    #[test]
    fn a_slope_offset_identifies_a_frailty_only_from_outside_the_slope_designs_span_2938() {
        let x = covariate(200);
        let ones = ndarray::Array1::<f64>::ones(x.len());
        let linear = design(&[ones.clone(), x.clone()]);
        let not_identified = |offset: &ndarray::Array1<f64>, what: &str| {
            let verdict = identify(&[&linear], offset);
            assert!(
                matches!(verdict, FrailtyIdentification::NotIdentified { .. }),
                "{what} lies in span(1, x): {verdict:?}"
            );
        };
        not_identified(&ndarray::Array1::zeros(x.len()), "a zero offset");
        not_identified(&ones.mapv(|_| 0.37), "a constant offset beside an intercept");
        not_identified(&x.mapv(|v| 0.5 * v - 0.2), "an offset linear in x");
        let curved = x.mapv(|v| v * v);
        let verdict = identify(&[&linear], &curved);
        assert!(
            matches!(verdict, FrailtyIdentification::IdentifiedByOffset { surface: 0, .. }),
            "x² leaves span(1, x): {verdict:?}"
        );
        let no_intercept = design(&[x.clone()]);
        let verdict = identify(&[&no_intercept], &ones.mapv(|_| 0.37));
        assert!(
            matches!(verdict, FrailtyIdentification::IdentifiedByOffset { .. }),
            "a constant leaves span(x) without an intercept: {verdict:?}"
        );
    }

    /// A rank-deficient design's span is its resolved column space, not the span of a
    /// factor's full column count, and the decision does not move with the columns' units.
    #[test]
    fn frailty_identification_reads_the_resolved_span_of_a_rank_deficient_design_2938() {
        let x = covariate(150);
        let ones = ndarray::Array1::<f64>::ones(x.len());
        let aliased = design(&[ones.clone(), x.clone(), x.mapv(|v| 2.0 * v + 1.0)]);
        let verdict = identify(&[&aliased], &x.mapv(|v| 3.0 * v - 1.0));
        assert!(
            matches!(verdict, FrailtyIdentification::NotIdentified { .. }),
            "3x − 1 lies in the rank-2 span: {verdict:?}"
        );
        let verdict = identify(&[&aliased], &x.mapv(|v| v * v));
        assert!(
            matches!(verdict, FrailtyIdentification::IdentifiedByOffset { .. }),
            "x² leaves the rank-2 span however many columns carry it: {verdict:?}"
        );
        let rescaled = design(&[ones.mapv(|v| 1e-9 * v), x.mapv(|v| 1e8 * v)]);
        let verdict = identify(&[&rescaled], &x.mapv(|v| 0.5 * v - 0.2));
        assert!(
            matches!(verdict, FrailtyIdentification::NotIdentified { .. }),
            "the span does not depend on the columns' units: {verdict:?}"
        );
    }

    /// With one slope surface per score the offset feeds every surface, so it identifies
    /// σ as soon as it leaves any one of their spans, and the verdict names that surface.
    #[test]
    fn a_per_score_offset_identifies_a_frailty_where_it_leaves_any_surface_2938() {
        let x = covariate(120);
        let ones = ndarray::Array1::<f64>::ones(x.len());
        let quadratic = design(&[ones.clone(), x.clone(), x.mapv(|v| v * v)]);
        let linear = design(&[ones.clone(), x.clone()]);
        let offset = x.mapv(|v| v * v - 0.1);
        let verdict = identify(&[&quadratic, &quadratic], &offset);
        assert!(
            matches!(verdict, FrailtyIdentification::NotIdentified { .. }),
            "x² − 0.1 lies in both quadratic surfaces: {verdict:?}"
        );
        let verdict = identify(&[&quadratic, &linear], &offset);
        assert!(
            matches!(verdict, FrailtyIdentification::IdentifiedByOffset { surface: 1, .. }),
            "x² − 0.1 leaves the linear second surface: {verdict:?}"
        );
    }

    /// The rank boundary decides the span only where the kept and dropped singular values
    /// are separated beyond the decomposition's backward error.
    #[test]
    fn an_unseparated_rank_boundary_leaves_the_frailty_undecided_2938() {
        let (rows, cols) = (1000, 3);
        let band = gam_linalg::roundoff::factor_singular_band(rows, cols, 1.5);
        let decided = resolved_span_error_bar(&[1.5, 0.8, 0.0], rows, cols);
        assert!(
            matches!(decided, Some((2, bar)) if bar < 1e-10),
            "a wide gap decides the rank-2 span: {decided:?}"
        );
        let unseparated = resolved_span_error_bar(&[1.5, 1.6 * band, 0.8 * band], rows, cols);
        assert_eq!(
            unseparated, None,
            "kept {} and dropped {} singular values within the band {band} of each other",
            1.6 * band,
            0.8 * band
        );
    }

    /// A learned frailty scale's optimizer domain is derived from the gradient
    /// resolution around its seed (SPEC rule 20), and a fixed scale owns no
    /// coordinate.
    #[test]
    fn a_learned_frailty_scale_derives_its_log_sigma_domain_from_the_gradient_resolution() {
        let e_folds = -gam_problem::log_gradient_resolution();
        for initial_sigma in [0.25_f64, 1.0, 3.0] {
            let (seed, lower, upper) = FrailtyScale::Learned { initial_sigma }
                .learned_log_sigma_coordinate()
                .expect("a learned scale owns a log-sigma coordinate");
            assert_eq!(seed, initial_sigma.ln());
            assert_eq!(lower, seed - e_folds);
            assert_eq!(upper, seed + e_folds);
        }
        assert!(
            FrailtyScale::Fixed { sigma: 1.0 }
                .learned_log_sigma_coordinate()
                .is_none()
        );
    }

    #[test]
    fn frailty_scale_validation_distinguishes_fixed_and_learned_domains() {
        assert!(FrailtySpec::None.validate().is_ok());
        assert!(
            FrailtySpec::GaussianShift {
                scale: FrailtyScale::Fixed { sigma: 0.75 },
            }
            .validate()
            .is_ok()
        );
        assert!(
            FrailtySpec::HazardMultiplier {
                scale: FrailtyScale::Learned { initial_sigma: 0.5 },
                loading: HazardLoading::Full,
            }
            .validate()
            .is_ok()
        );
        assert!(
            FrailtySpec::GaussianShift {
                scale: FrailtyScale::Fixed { sigma: -0.1 },
            }
            .validate()
            .is_err()
        );
        assert!(
            FrailtySpec::GaussianShift {
                scale: FrailtyScale::Fixed { sigma: f64::NAN },
            }
            .validate()
            .is_err()
        );
        assert!(
            FrailtySpec::GaussianShift {
                scale: FrailtyScale::Learned { initial_sigma: 0.0 },
            }
            .validate()
            .is_err()
        );
        assert!(
            FrailtySpec::GaussianShift {
                scale: FrailtyScale::Learned {
                    initial_sigma: f64::INFINITY,
                },
            }
            .validate()
            .is_err()
        );
    }

    fn latent_binomial_row_log_lik(
        ctx: &QuadratureContext,
        eta: f64,
        sigma: f64,
        y: f64,
        weight: f64,
    ) -> f64 {
        let mu = latent_cloglog_jet5(ctx, eta, sigma)
            .expect("latent jet")
            .mean;
        let mu = mu.clamp(1e-12, 1.0 - 1e-12);
        weight * (y * mu.ln() + (1.0 - y) * (1.0 - mu).ln())
    }

    #[test]
    fn latent_cloglog_jet_matches_point_limit_at_zero_sigma() {
        let ctx = QuadratureContext::new();
        let eta = -0.4;
        let jet = latent_cloglog_jet5(&ctx, eta, 0.0).expect("latent jet");
        let t = eta.exp();
        let d1 = (eta - t).exp();
        let d2 = (1.0 - t) * d1;
        let d3 = (t * t - 3.0 * t + 1.0) * d1;
        let d4 = (-t * t * t + 6.0 * t * t - 7.0 * t + 1.0) * d1;
        let d5 = (t.powi(4) - 10.0 * t.powi(3) + 25.0 * t * t - 15.0 * t + 1.0) * d1;
        assert!((jet.mean - (1.0 - (-t).exp())).abs() < 1e-12);
        assert!((jet.d1 - d1).abs() < 1e-12);
        assert!((jet.d2 - d2).abs() < 1e-12);
        assert!((jet.d3 - d3).abs() < 1e-12);
        assert!((jet.d4 - d4).abs() < 1e-12);
        assert!((jet.d5 - d5).abs() < 1e-12);
    }

    #[test]
    fn latent_cloglog_jet_matches_exact_kernel_recurrence() {
        let ctx = QuadratureContext::new();
        let cases = [(-4.0, 0.15), (-1.2, 0.35), (0.4, 0.6), (1.3, 0.9)];

        for (eta, sigma) in cases {
            let jet = latent_cloglog_jet5(&ctx, eta, sigma).expect("latent jet");
            let bundle = log_kernel_bundle(&ctx, 1.0, eta, sigma, 5).expect("kernel bundle");
            let k0 = bundle.get(0);
            let k1 = bundle.get(1).exp();
            let k2 = bundle.get(2).exp();
            let k3 = bundle.get(3).exp();
            let k4 = bundle.get(4).exp();
            let k5 = bundle.get(5).exp();

            let mean = if k0.is_finite() { -k0.exp_m1() } else { 1.0 };
            let d1 = k1;
            let d2 = k1 - k2;
            let d3 = k1 - 3.0 * k2 + k3;
            let d4 = k1 - 7.0 * k2 + 6.0 * k3 - k4;
            let d5 = k1 - 15.0 * k2 + 25.0 * k3 - 10.0 * k4 + k5;

            assert!((jet.mean - mean).abs() < 1e-12);
            assert!((jet.d1 - d1).abs() < 1e-12);
            assert!((jet.d2 - d2).abs() < 1e-12);
            assert!((jet.d3 - d3).abs() < 1e-12);
            assert!((jet.d4 - d4).abs() < 1e-12);
            assert!((jet.d5 - d5).abs() < 1e-12);
        }
    }

    #[test]
    fn latent_cloglog_binomial_row_neg_hessian_matches_fd() {
        let ctx = QuadratureContext::new();
        let eta = 0.4;
        let sigma = 0.6;
        let y = 0.35;
        let weight = 2.0;
        let h = 1e-4;

        let jet = latent_cloglog_jet5(&ctx, eta, sigma).expect("latent jet");
        let mu = jet.mean.clamp(1e-12, 1.0 - 1e-12);
        let ellmu = y / mu - (1.0 - y) / (1.0 - mu);
        let ellmumu = -y / (mu * mu) - (1.0 - y) / ((1.0 - mu) * (1.0 - mu));
        let neg_hessian = -weight * (ellmumu * jet.d1 * jet.d1 + ellmu * jet.d2);

        let ll_minus = latent_binomial_row_log_lik(&ctx, eta - h, sigma, y, weight);
        let ll0 = latent_binomial_row_log_lik(&ctx, eta, sigma, y, weight);
        let ll_plus = latent_binomial_row_log_lik(&ctx, eta + h, sigma, y, weight);
        let neg_hessian_fd = -(ll_plus - 2.0 * ll0 + ll_minus) / (h * h);

        let err = (neg_hessian - neg_hessian_fd).abs();
        let tol = 2e-5_f64.max(3e-3 * neg_hessian_fd.abs());
        assert!(
            err <= tol,
            "latent cloglog Bernoulli row curvature mismatch: analytic={} fd={}",
            neg_hessian,
            neg_hessian_fd
        );
    }
}
