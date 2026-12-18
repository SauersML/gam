//! Survival model construction helpers.
//!
//! Types and functions for building survival model components:
//! - Baseline hazard targets (Weibull, Gompertz, Gompertz-Makeham)
//! - Time basis construction (I-spline on log-time)
//! - Baseline offset computation
//! - Time wiggle construction
//!
//! These are the building blocks a library consumer needs to construct
//! a `FitRequest::SurvivalLocationScale` without going through the CLI.

use crate::probability::{
    signed_probit_logcdf_and_mills_ratio, standard_normal_quantile,
    standard_normal_quantile_from_log_cdf,
};
use crate::survival::location_scale::{
    DEFAULT_SURVIVAL_LOCATION_SCALE_DERIVATIVE_GUARD, ResidualDistribution,
    SurvivalCovariateTermBlockTemplate, SurvivalCovariateTimeBasis,
    residual_distribution_inverse_link,
};
use crate::survival::lognormal_kernel::HazardLoading;
use crate::survival::marginal_slope::DEFAULT_SURVIVAL_MARGINAL_SLOPE_DERIVATIVE_GUARD;
use crate::wiggle::{monotone_wiggle_basis_with_derivative_order, split_wiggle_penalty_orders};
use gam_linalg::matrix::{
    DenseDesignMatrix, DesignMatrix, SparseDesignMatrix, symmetrize_in_place,
};
use gam_problem::types::{BetaLogisticState, LinkComponent, LinkFunction, MixtureLinkSpec};
use gam_problem::{InverseLink, StandardLink};
use gam_solve::mixture_link::state_fromspec;
use gam_terms::basis::{
    BSplineBasisSpec, BSplineBoundaryConditions, BSplineIdentifiability, BSplineKnotSpec,
    BasisMetadata, BasisOptions, CurveFunctions, Dense, KnotSource, OneDimensionalBoundary,
    bspline_derivative_penalty_matrix, build_bspline_basis_1d, create_basis,
    generate_full_knot_vector_quantile, ispline_columns_varying_on, ispline_modelling_interval,
    ispline_value_and_first_derivative, quantile_knot_support,
};
use gam_terms::inference::formula_dsl::{LinkWiggleFormulaSpec, parse_link_choice};
use ndarray::{Array1, Array2, Array3, array, s};
use rayon::prelude::*;

// ---------------------------------------------------------------------------
// Typed error
// ---------------------------------------------------------------------------

/// Why a survival model could not be set up. `Display` gives the `reason` alone.
#[derive(Clone, Debug)]
pub enum SurvivalConstructionError {
    /// User-supplied configuration is malformed or out of range (knot
    /// counts, anchor offsets, derivative guards, ranks).
    InvalidConfig { reason: String },
    /// A required column or block of metadata is absent (e.g. saved
    /// survival ispline keep_cols, baseline target on a saved fit).
    MissingColumn { reason: String },
    /// Per-row / per-column shape disagreement (entry/exit lengths,
    /// penalty rank vs basis width, basis vs coefficient counts).
    IncompatibleDimensions { reason: String },
    /// Numeric / domain rejection: non-finite ratios, non-positive
    /// survival times, monotonicity violations, ispline-derivative
    /// underflow.
    DataValidationFailed { reason: String },
    /// Underlying basis / penalty builder rejected the construction
    /// request (invalid spline order, ispline keep_cols out of range,
    /// internal empty ispline time basis).
    BasisConstructionFailed { reason: String },
    /// User-named distribution / likelihood-mode / baseline target /
    /// time-basis kind is not one we recognise.
    UnsupportedDistribution { reason: String },
}

gam_linalg::impl_reason_error_boilerplate! {
    SurvivalConstructionError {
        InvalidConfig,
        MissingColumn,
        IncompatibleDimensions,
        DataValidationFailed,
        BasisConstructionFailed,
        UnsupportedDistribution,
    }
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurvivalBaselineTarget {
    /// No parametric baseline: the time basis carries the whole log cumulative hazard.
    Linear,
    /// `H(t) = (t/scale)^shape`.
    Weibull,
    /// `h(t) = rate·e^{shape·t}`.
    Gompertz,
    /// `h(t) = makeham + rate·e^{shape·t}`.
    GompertzMakeham,
}

#[derive(Clone, Debug)]
pub struct SurvivalBaselineConfig {
    pub target: SurvivalBaselineTarget,
    pub scale: Option<f64>,
    pub shape: Option<f64>,
    pub rate: Option<f64>,
    pub makeham: Option<f64>,
}

/// Recover the fitted Weibull baseline from the single-column `log(t)`
/// time-basis coefficient.
///
/// The redundant constant column was dropped at design build (#2301 — it was the
/// intercept-confounded `−shape·log_scale` location, now carried by the mean
/// intercept), so the identified shape is the sole time coefficient `beta[0]` and
/// the identified scale is the anchor itself. The fitted baseline is
/// `shape * (log(t) - log(anchor))`.
pub(crate) fn fitted_weibull_baseline_from_linear_time_beta(
    beta: &Array1<f64>,
    anchor: f64,
) -> Option<SurvivalBaselineConfig> {
    if beta.is_empty() {
        return None;
    }
    let shape = beta[0];
    if !shape.is_finite() || shape <= 0.0 || !anchor.is_finite() || anchor <= 0.0 {
        return None;
    }
    Some(SurvivalBaselineConfig {
        target: SurvivalBaselineTarget::Weibull,
        scale: Some(anchor),
        shape: Some(shape),
        rate: None,
        makeham: None,
    })
}

#[derive(Clone, Debug)]
pub enum SurvivalTimeBasisConfig {
    None,
    Linear,
    /// `q(t) = Σ_k γ_k·I_k(log t)` with I-splines and `γ ≥ 0`, so that `q` never decreases. Every
    /// family takes `γ ≥ 0` as its derivative guard; a strictly positive slope comes from the
    /// offset of [`add_survival_time_derivative_guard_offset`]. The penalty is `∫(q″)²` in
    /// `log t`, on the columns in `keep_cols` that vary on the data.
    ISpline {
        degree: usize,
        knots: Array1<f64>,
        keep_cols: Vec<usize>,
    },
}

/// Persistable snapshot of the time-basis state used by a survival fit.
///
/// Every survival family routes through [`SurvivalTimeBuildOutput`] during
/// the fit, but the FFI save path needs only the metadata — not the full
/// design matrices. This struct is the single source of truth that flows
/// from the workflow-level basis construction, through the family-specific
/// fit result, into the saved-model payload via
/// [`crate::inference::model::FittedModelPayload::apply_survival_time_basis`].
///
/// Threading this snapshot end-to-end eliminates the prior bug pattern
/// where each FFI builder had to reconstruct the metadata from
/// `fit_config` + the formula (silent drift risk; one builder forgetting
/// to do so caused the marginal-slope save→load break).
#[derive(Clone, Debug, PartialEq)]
pub struct SavedSurvivalTimeBasis {
    pub basisname: String,
    pub degree: Option<usize>,
    pub knots: Option<Vec<f64>>,
    pub keep_cols: Option<Vec<usize>>,
    pub anchor: f64,
}

impl SavedSurvivalTimeBasis {
    /// Build a snapshot from the realised time-basis state and the entry
    /// anchor that was used during the fit.
    pub fn from_build(build: &SurvivalTimeBuildOutput, anchor: f64) -> Self {
        Self {
            basisname: build.basisname.clone(),
            degree: build.degree,
            knots: build.knots.clone(),
            keep_cols: build.keep_cols.clone(),
            anchor,
        }
    }
}

#[derive(Clone)]
pub struct SurvivalTimeBuildOutput {
    pub x_entry_time: DesignMatrix,
    pub x_exit_time: DesignMatrix,
    pub x_derivative_time: DesignMatrix,
    pub penalties: Vec<Array2<f64>>,
    /// Structural nullspace dimension of each penalty matrix.
    pub nullspace_dims: Vec<usize>,
    pub basisname: String,
    pub degree: Option<usize>,
    pub knots: Option<Vec<f64>>,
    pub keep_cols: Option<Vec<usize>>,
}

pub const SURVIVAL_TIME_FLOOR: f64 = 1e-9;

/// Default initial Gompertz / Gompertz-Makeham shape parameter when the user
/// does not supply `--baseline-shape`. The Gompertz hazard is
/// `h(t) = rate · exp(shape · t)`; a near-zero shape seeds the baseline at an
/// almost-flat (exponential-like) hazard, letting the fit grow the
/// age-acceleration term from the data rather than committing to a strong
/// curvature up front. Shared by the parse and fit-seed paths so both start
/// from the same neutral shape.
const GOMPERTZ_DEFAULT_SHAPE_SEED: f64 = 0.01;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurvivalLikelihoodMode {
    Transformation,
    Weibull,
    LocationScale,
    MarginalSlope,
    Latent,
    LatentBinary,
}

pub struct SurvivalTimeWiggleBuild {
    pub penalties: Vec<Array2<f64>>,
    pub nullspace_dims: Vec<usize>,
    pub knots: Array1<f64>,
    pub degree: usize,
    pub ncols: usize,
}

// ---------------------------------------------------------------------------
// Time normalization
// ---------------------------------------------------------------------------

pub fn normalize_survival_time_pair(
    entry_raw: f64,
    exit_raw: f64,
    row_index: usize,
) -> Result<(f64, f64), String> {
    if !entry_raw.is_finite() || !exit_raw.is_finite() {
        return Err(SurvivalConstructionError::DataValidationFailed {
            reason: format!("non-finite survival times at row {}", row_index + 1),
        }
        .into());
    }
    if entry_raw < 0.0 || exit_raw < 0.0 {
        return Err(SurvivalConstructionError::DataValidationFailed {
            reason: format!("negative survival times at row {}", row_index + 1),
        }
        .into());
    }
    // An exit before its own entry is not a survival interval. Each consumer's
    // `age_exit < age_entry` refusal reads the normalized pair, so the raw
    // ordering has to be checked here. Otherwise the floor below would rewrite
    // the row to `(entry, entry + SURVIVAL_TIME_FLOOR)`, a near-zero-length
    // interval the data never contained, and the model would fit on it.
    if exit_raw < entry_raw {
        return Err(SurvivalConstructionError::DataValidationFailed {
            reason: format!(
                "exit time {exit_raw} precedes entry time {entry_raw} at row {}",
                row_index + 1
            ),
        }
        .into());
    }

    let entry = entry_raw.max(SURVIVAL_TIME_FLOOR);
    let exit = exit_raw.max(entry + SURVIVAL_TIME_FLOOR);
    Ok((entry, exit))
}

// ---------------------------------------------------------------------------
// Basis monotonicity helpers
// ---------------------------------------------------------------------------

pub fn survival_basis_supports_structural_monotonicity(basisname: &str) -> bool {
    basisname.eq_ignore_ascii_case("ispline")
}

pub fn require_structural_survival_time_basis(
    basisname: &str,
    context: &str,
) -> Result<(), String> {
    if survival_basis_supports_structural_monotonicity(basisname) {
        return Ok(());
    }
    Err(SurvivalConstructionError::UnsupportedDistribution {
        reason: format!(
            "{context} requires a structural monotone survival time basis, but got '{basisname}'. \
Only `ispline` is accepted here because its basis functions enforce a monotone cumulative time effect by construction. \
`{basisname}` can fit non-monotone shapes, which can break survival semantics. \
Re-run with `--time-basis ispline`."
        ),
    }
    .into())
}

// ---------------------------------------------------------------------------
// Baseline config parsing
// ---------------------------------------------------------------------------

pub fn parse_survival_baseline_config(
    target_raw: &str,
    scale: Option<f64>,
    shape: Option<f64>,
    rate: Option<f64>,
    makeham: Option<f64>,
) -> Result<SurvivalBaselineConfig, String> {
    let target = match target_raw.to_ascii_lowercase().as_str() {
        "linear" => SurvivalBaselineTarget::Linear,
        "weibull" => SurvivalBaselineTarget::Weibull,
        "gompertz" => SurvivalBaselineTarget::Gompertz,
        "gompertz-makeham" => SurvivalBaselineTarget::GompertzMakeham,
        other => {
            return Err(SurvivalConstructionError::UnsupportedDistribution {
                reason: format!(
                    "unsupported --baseline-target '{other}'; use linear|weibull|gompertz|gompertz-makeham"
                ),
            }
            .into());
        }
    };

    let (scale, shape, rate, makeham) = match target {
        SurvivalBaselineTarget::Linear => (None, None, None, None),
        SurvivalBaselineTarget::Weibull => (scale, shape, None, None),
        SurvivalBaselineTarget::Gompertz => (
            None,
            shape.or(Some(GOMPERTZ_DEFAULT_SHAPE_SEED)),
            rate.or(Some(1.0)),
            None,
        ),
        SurvivalBaselineTarget::GompertzMakeham => (
            None,
            shape.or(Some(GOMPERTZ_DEFAULT_SHAPE_SEED)),
            rate.or(Some(0.5)),
            makeham.or(Some(0.5)),
        ),
    };
    SurvivalBaselineConfig {
        target,
        scale,
        shape,
        rate,
        makeham,
    }
    .checked()
}

impl SurvivalBaselineConfig {
    /// This baseline, if it has the parameters its target needs, each in its domain.
    fn checked(self) -> Result<Self, String> {
        BaselineHazard::of(&self)?;
        Ok(self)
    }
}

// ---------------------------------------------------------------------------
// Likelihood mode / distribution parsing
// ---------------------------------------------------------------------------

pub fn parse_survival_likelihood_mode(raw: &str) -> Result<SurvivalLikelihoodMode, String> {
    match raw.to_ascii_lowercase().as_str() {
        "transformation" => Ok(SurvivalLikelihoodMode::Transformation),
        "weibull" => Ok(SurvivalLikelihoodMode::Weibull),
        "location-scale" => Ok(SurvivalLikelihoodMode::LocationScale),
        "marginal-slope" => Ok(SurvivalLikelihoodMode::MarginalSlope),
        "latent" => Ok(SurvivalLikelihoodMode::Latent),
        "latent-binary" => Ok(SurvivalLikelihoodMode::LatentBinary),
        other => Err(SurvivalConstructionError::UnsupportedDistribution {
            reason: format!(
                "unknown survival likelihood '{other}'; use transformation|weibull|location-scale|marginal-slope|latent|latent-binary"
            ),
        }
        .into()),
    }
}

pub const fn survival_likelihood_modename(mode: SurvivalLikelihoodMode) -> &'static str {
    match mode {
        SurvivalLikelihoodMode::Transformation => "transformation",
        SurvivalLikelihoodMode::Weibull => "weibull",
        SurvivalLikelihoodMode::LocationScale => "location-scale",
        SurvivalLikelihoodMode::MarginalSlope => "marginal-slope",
        SurvivalLikelihoodMode::Latent => "latent",
        SurvivalLikelihoodMode::LatentBinary => "latent-binary",
    }
}

pub fn parse_survival_distribution(raw: &str) -> Result<ResidualDistribution, String> {
    match raw.to_ascii_lowercase().as_str() {
        "gaussian" | "probit" => Ok(ResidualDistribution::Gaussian),
        "gumbel" | "cloglog" => Ok(ResidualDistribution::Gumbel),
        "logistic" | "logit" => Ok(ResidualDistribution::Logistic),
        other => Err(SurvivalConstructionError::UnsupportedDistribution {
            reason: format!(
                "unsupported survmodel(distribution='{other}'); accepted: gaussian / probit, gumbel / cloglog, logistic / logit"
            ),
        }
        .into()),
    }
}

/// The inverse-link settings of a survival location-scale fit: the link name
/// with its initialization options, and the residual distribution a fit without
/// a link takes its inverse link from.
pub struct SurvivalInverseLinkInput<'a> {
    pub link: Option<&'a str>,
    pub mixture_rho: Option<&'a str>,
    pub beta_logistic_init: Option<&'a str>,
    pub survival_distribution: &'a str,
}

pub fn parse_comma_f64(v: &str, label: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for part in v.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        let parsed = t
            .parse::<f64>()
            .map_err(|err| format!("{label} contains non-numeric value '{t}': {err}"))?;
        if !parsed.is_finite() {
            return Err(format!("{label} contains non-finite value '{t}'"));
        }
        out.push(parsed);
    }
    Ok(out)
}

pub fn effective_link_to_standard(
    link: LinkFunction,
    context: &str,
) -> Result<StandardLink, String> {
    StandardLink::try_from(link).map_err(|_| {
        format!(
            "{context}: state-bearing link `{}` must be routed through `InverseLink::BetaLogistic`, not `Standard(_)`",
            link.name()
        )
    })
}

pub fn parse_survival_inverse_link(
    input: SurvivalInverseLinkInput<'_>,
) -> Result<InverseLink, String> {
    let SurvivalInverseLinkInput {
        link,
        mixture_rho,
        beta_logistic_init,
        survival_distribution,
    } = input;
    // Each option starts one kind of link and is refused beside any other.
    let refuse = |option: &str, given: Option<&str>, link: &str| match given {
        Some(_) => Err(format!("{option} requires survival --link {link}")),
        None => Ok(()),
    };
    let refuse_mixture = || refuse("--mixture-rho", mixture_rho, "blended(...)/mixture(...)");
    let refuse_beta_logistic =
        || refuse("--beta-logistic-init", beta_logistic_init, "beta-logistic");
    let mixture = |components: Vec<LinkComponent>, initial_rho: Array1<f64>, name: &str| {
        state_fromspec(&MixtureLinkSpec {
            components,
            initial_rho,
        })
        .map(InverseLink::Mixture)
        .map_err(|e| format!("invalid survival {name} link state: {e}"))
    };
    let name = link.map(|raw| raw.trim().to_ascii_lowercase());

    // `loglog` and `cauchit` exist as components of a blended link only. A mixture of one component
    // has weight one and no free logit, so it is exactly that link.
    let single = match name.as_deref() {
        Some("loglog") => Some(LinkComponent::LogLog),
        Some("cauchit") => Some(LinkComponent::Cauchit),
        _ => None,
    };
    if let (Some(component), Some(name)) = (single, &name) {
        refuse_beta_logistic()?;
        refuse_mixture()?;
        return mixture(vec![component], Array1::zeros(0), name);
    }

    let choice = parse_link_choice(link).map_err(|err| {
        let err = err.to_string();
        match &name {
            Some(name)
                if err.starts_with("unsupported --link ")
                    || err.starts_with("unsupported link type ") =>
            {
                format!("unsupported survival --link '{name}'; {}", survival_link_usage())
            }
            _ => err,
        }
    })?;
    let Some(choice) = choice else {
        refuse_mixture()?;
        refuse_beta_logistic()?;
        return parse_survival_distribution(survival_distribution)
            .map(residual_distribution_inverse_link);
    };
    if let Some(components) = choice.mixture_components {
        refuse_beta_logistic()?;
        let expected = components.len().saturating_sub(1);
        let initial_rho = match mixture_rho {
            Some(raw) => parse_comma_f64(raw, "--mixture-rho")?,
            None => vec![0.0; expected],
        };
        if initial_rho.len() != expected {
            let names: Vec<_> = components.iter().map(|component| component.name()).collect();
            return Err(format!(
                "--mixture-rho expects {expected} values for blended({})",
                names.join(",")
            ));
        }
        return mixture(components, Array1::from_vec(initial_rho), "blended");
    }
    refuse_mixture()?;

    match choice.link {
        LinkFunction::BetaLogistic => {
            let (epsilon, log_delta) = match beta_logistic_init {
                None => (0.0, 0.0),
                Some(raw) => match parse_comma_f64(raw, "--beta-logistic-init")?[..] {
                    [epsilon, log_delta] => (epsilon, log_delta),
                    ref values => {
                        return Err(format!(
                            "--beta-logistic-init expects two values: epsilon,log_delta (got {})",
                            values.len()
                        ));
                    }
                },
            };
            BetaLogisticState::new(epsilon, log_delta).map(InverseLink::BetaLogistic)
        }
        LinkFunction::Log => Err(format!(
            "unsupported survival --link 'log'; {}",
            survival_link_usage()
        )),
        other => {
            refuse_beta_logistic()?;
            effective_link_to_standard(other, "survival inverse link").map(InverseLink::Standard)
        }
    }
}

fn survival_link_usage() -> &'static str {
    "use identity|logit|probit|cloglog|loglog|cauchit|beta-logistic|blended(...)/mixture(...) or flexible(...)"
}

pub(crate) const fn survival_baseline_targetname(target: SurvivalBaselineTarget) -> &'static str {
    match target {
        SurvivalBaselineTarget::Linear => "linear",
        SurvivalBaselineTarget::Weibull => "weibull",
        SurvivalBaselineTarget::Gompertz => "gompertz",
        SurvivalBaselineTarget::GompertzMakeham => "gompertz-makeham",
    }
}

pub(crate) fn positive_survival_time_seed(age_exit: &Array1<f64>) -> f64 {
    let sum = age_exit
        .iter()
        .copied()
        .filter(|value| value.is_finite() && *value > 0.0)
        .sum::<f64>();
    let count = age_exit
        .iter()
        .filter(|value| value.is_finite() && **value > 0.0)
        .count()
        .max(1);
    (sum / count as f64).max(SURVIVAL_TIME_FLOOR)
}

pub fn initial_survival_baseline_config_for_fit(
    target_raw: &str,
    scale: Option<f64>,
    shape: Option<f64>,
    rate: Option<f64>,
    makeham: Option<f64>,
    age_exit: &Array1<f64>,
) -> Result<SurvivalBaselineConfig, String> {
    let target = match target_raw.trim().to_ascii_lowercase().as_str() {
        "linear" => SurvivalBaselineTarget::Linear,
        "weibull" => SurvivalBaselineTarget::Weibull,
        "gompertz" => SurvivalBaselineTarget::Gompertz,
        "gompertz-makeham" => SurvivalBaselineTarget::GompertzMakeham,
        other => {
            return Err(SurvivalConstructionError::UnsupportedDistribution {
                reason: format!(
                    "unsupported --baseline-target '{other}'; use linear|weibull|gompertz|gompertz-makeham"
                ),
            }
            .into());
        }
    };
    let time_scale_seed = positive_survival_time_seed(age_exit);
    let cfg = match target {
        SurvivalBaselineTarget::Linear => SurvivalBaselineConfig {
            target,
            scale: None,
            shape: None,
            rate: None,
            makeham: None,
        },
        SurvivalBaselineTarget::Weibull => SurvivalBaselineConfig {
            target,
            scale: Some(scale.unwrap_or(time_scale_seed)),
            shape: Some(shape.unwrap_or(1.0)),
            rate: None,
            makeham: None,
        },
        SurvivalBaselineTarget::Gompertz => SurvivalBaselineConfig {
            target,
            scale: None,
            shape: Some(shape.unwrap_or(GOMPERTZ_DEFAULT_SHAPE_SEED)),
            rate: Some(rate.unwrap_or(1.0 / time_scale_seed)),
            makeham: None,
        },
        SurvivalBaselineTarget::GompertzMakeham => SurvivalBaselineConfig {
            target,
            scale: None,
            shape: Some(shape.unwrap_or(GOMPERTZ_DEFAULT_SHAPE_SEED)),
            rate: Some(rate.unwrap_or(0.5 / time_scale_seed)),
            makeham: Some(makeham.unwrap_or(0.5 / time_scale_seed)),
        },
    };
    cfg.checked()
}

/// The range each baseline θ coordinate can move while the criterion still
/// resolves it, centred on the seed.
///
/// Every coordinate gets the same number of e-folds either side of its seed:
/// `ln(1/√ε)`, the gradient resolution every derived ρ-domain edge sits at
/// (`gam_problem::log_gradient_resolution`, #2812). A log-scale coordinate
/// (Weibull scale and shape, Gompertz rate, the Makeham term) moves its
/// quantity by one e-fold per unit, so its interval is `seed ± ln(1/√ε)`.
/// The Gompertz shape enters the hazard as `exp(shape·t)`, so the same
/// number of e-folds at the oldest observed exit age is `ln(1/√ε) / max t`.
/// It is the one baseline θ domain: the frozen offset charts of the marginal-slope
/// and the latent families own it for their joint solvers, and the standalone
/// baseline optimizer searches it.
/// It replaces a hand-supplied `seed ± 6` box and, in the standalone optimizer,
/// the outer engine's ±30 fallback (SPEC rule 20, #2902 row 8).
fn survival_baseline_theta_domain(
    target: SurvivalBaselineTarget,
    seed: &Array1<f64>,
    age_exit: ndarray::ArrayView1<'_, f64>,
) -> Result<(Array1<f64>, Array1<f64>), String> {
    let e_folds = -gam_problem::log_gradient_resolution();
    let oldest_exit = age_exit.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let shape_radius = || {
        if oldest_exit.is_finite() && oldest_exit > 0.0 {
            Ok(e_folds / oldest_exit)
        } else {
            Err(format!(
                "survival baseline Gompertz θ domain needs a positive finite exit age, got {oldest_exit}"
            ))
        }
    };
    let radius = match target {
        SurvivalBaselineTarget::Linear => {
            return Err("survival linear baseline has no θ coordinates".to_string());
        }
        SurvivalBaselineTarget::Weibull => Array1::from_vec(vec![e_folds, e_folds]),
        SurvivalBaselineTarget::Gompertz => Array1::from_vec(vec![e_folds, shape_radius()?]),
        SurvivalBaselineTarget::GompertzMakeham => {
            Array1::from_vec(vec![e_folds, shape_radius()?, e_folds])
        }
    };
    if radius.len() != seed.len() {
        return Err(format!(
            "survival baseline θ domain has {} radii for a {}-coordinate seed",
            radius.len(),
            seed.len()
        ));
    }
    let mut lower = seed - &radius;
    let upper = seed + &radius;
    if target == SurvivalBaselineTarget::Weibull {
        // #2969: the chart's log-normal limit is `l → −∞` at fixed slope, and
        // the interval above ends where the published scale leaves the normal
        // f64 range, not where the criterion stops resolving `l`. Raising the
        // face to the representability crossing is what lets the search REACH
        // it — inside the old interval every trial past the crossing published
        // an unrepresentable scale and was refused, so the coordinate could
        // never rail and the limit could never be certified.
        if let Some(floor) = weibull_chart_shape_floor(upper[0], lower[1])? {
            // The seed is a chart member, so it publishes a normal scale and
            // sits at or above the crossing; keeping the face at or below the
            // seed leaves the search its own starting point.
            lower[1] = floor.min(seed[1]);
        }
    }
    Ok((lower, upper))
}

/// The Weibull baseline chart's coordinates `θ = (b, l)` (#2969).
///
/// The chart realizes the probit index `q(t) = −Φ⁻¹(exp(−H))`, `H = (t/λ)^k`.
/// Where `H` is large — the region a baseline nearer log-normal than Weibull
/// drives the search into — `q ≈ √(2H) = C·t^{k/2}` with `C = √2·λ^{−k/2}`, so
/// `q ≈ C·(1 + (k/2)·ln t)` and the chart tends to a baseline LINEAR in `ln t`
/// as `k → 0` and `λ → 0` with the log-`t` slope `C·k/2` held fixed. In
/// `(ln λ, ln k)` that limit is a curve through the interior of θ: the criterion
/// falls along it, no interior optimum exists, and the outer search exhausts its
/// iterations without a certificate, which is this issue.
///
/// The chart is therefore read in the limit's own invariant and the log shape:
///
/// ```text
///   b = ln(C·k/2) = ln k − ½ln 2 − (k/2)·ln λ,     l = ln k.
/// ```
///
/// `b` is the log of the limiting log-`t` slope — the quantity the limit holds
/// fixed, taken from the expansion above, not chosen — so the limit becomes
/// `l → −∞` at FIXED `b`: one coordinate axis, not a curve. Its floor is where
/// the published scale leaves the normal f64 range
/// ([`weibull_chart_shape_floor`]), so the box-face treatment every outer
/// coordinate already gets (`certificate_railed_coordinates`: the projected
/// gradient of a coordinate pinned against its own bound is zero, and the
/// second-order condition is taken on the feasible tangent subspace) mints the
/// limit with no new certification rule.
///
/// The inverse is [`weibull_chart_scale_shape`], and the chart's whole algebra
/// is `ln H = k·ln t + 2u`, `u = b − l + ½ln 2`, in which `λ` never appears.
fn weibull_chart_theta(scale: f64, shape: f64) -> [f64; 2] {
    let l = shape.ln();
    [
        l - 0.5 * std::f64::consts::LN_2 - 0.5 * shape * scale.ln(),
        l,
    ]
}

/// The published `(λ, k)` of the chart coordinates `(b, l)`: the inverse of
/// [`weibull_chart_theta`], `k = e^l` and `ln λ = −2u·e^{−l}`.
///
/// A pair whose published scale is not a NORMAL f64 is refused rather than
/// rounded to zero: the saved model carries `λ` itself, so a chart member the
/// payload cannot hold is not a member. [`weibull_chart_shape_floor`] puts the
/// search box's face exactly there, so the search reaches the face instead of
/// meeting this refusal inside the box.
fn weibull_chart_scale_shape(b: f64, l: f64) -> Result<(f64, f64), String> {
    let shape = l.exp();
    let log_scale = weibull_chart_log_scale(b, l);
    let scale = log_scale.exp();
    if !(shape.is_finite() && shape > 0.0)
        || !log_scale.is_finite()
        || !(scale.is_finite() && scale >= f64::MIN_POSITIVE)
    {
        return Err(format!(
            "weibull baseline chart coordinates (slope {b}, log shape {l}) publish scale \
             exp({log_scale}) and shape {shape}, which leave the normal f64 range; a chart member \
             is a pair whose published scale the saved model can hold"
        ));
    }
    Ok((scale, shape))
}

/// `ln λ = −2·(b − l + ½ln 2)·e^{−l}` — the chart's published log scale.
#[inline]
fn weibull_chart_log_scale(b: f64, l: f64) -> f64 {
    -2.0 * (b - l + 0.5 * std::f64::consts::LN_2) * (-l).exp()
}

/// The Weibull chart's log-shape floor: the smallest `l` at which EVERY slope
/// coordinate the box admits still publishes a normal f64 scale (#2969).
///
/// `ln λ(l) = −2u·e^{−l}` with `u = b − l + ½ln 2` falls without bound as
/// `l → −∞` once `u > 0`, and reaches the smallest normal f64 at
/// `2u·e^{−l} = L`, `L = −ln(f64::MIN_POSITIVE)`. Taking `b` at the box's upper
/// slope edge makes the whole rectangle publishable, since `ln λ` decreases in
/// `b`. The crossing is the fixed point of `l ↦ ln(2u) − ln L`, whose
/// derivative is `−1/u`, and `u ≥ L·e^{l}/2 > 1` at every point below the
/// crossing, so the iteration contracts; it stops when the update no longer
/// moves the value. `None` when the requested floor already publishes a normal
/// scale, i.e. the representability face is outside the box and does not bind.
fn weibull_chart_shape_floor(b_upper: f64, l_floor: f64) -> Result<Option<f64>, String> {
    let ln_min_positive = f64::MIN_POSITIVE.ln();
    if weibull_chart_log_scale(b_upper, l_floor) >= ln_min_positive {
        return Ok(None);
    }
    let ln_l = (-ln_min_positive).ln();
    let half_ln_2 = 0.5 * std::f64::consts::LN_2;
    let mut l = l_floor;
    // The contraction reaches f64 in far fewer steps than this; the bound is
    // structural (it cannot spin), and the loop leaves as soon as the update
    // stops moving the value.
    for _ in 0..64 {
        let room = b_upper - l + half_ln_2;
        if !(room.is_finite() && room > 0.0) {
            return Err(format!(
                "weibull baseline chart shape floor: the box's upper slope {b_upper} leaves no \
                 room above log shape {l} to place the representability face"
            ));
        }
        let next = (2.0 * room).ln() - ln_l;
        if next == l {
            break;
        }
        l = next;
    }
    // The fixed point is the crossing itself, so the converged value can sit a
    // rounding step on the unpublishable side of it. One ulp of `l` moves
    // `ln λ` by `2e^{−l}(1 + u)·ulp(l)`, orders above that residual, so stepping
    // up until the face publishes a normal scale settles immediately; the bound
    // is structural.
    for _ in 0..64 {
        if !l.is_finite() || weibull_chart_log_scale(b_upper, l) >= ln_min_positive {
            break;
        }
        l = l.next_up();
    }
    if !l.is_finite() || weibull_chart_log_scale(b_upper, l) < ln_min_positive {
        return Err(format!(
            "weibull baseline chart shape floor {l} does not publish a normal scale at the box's \
             upper slope {b_upper}"
        ));
    }
    Ok(Some(l))
}

pub fn survival_baseline_theta_from_config(
    cfg: &SurvivalBaselineConfig,
) -> Result<Option<Array1<f64>>, String> {
    let theta = match cfg.target {
        SurvivalBaselineTarget::Linear => None,
        SurvivalBaselineTarget::Weibull => {
            let chart = weibull_chart_theta(
                cfg.scale
                    .ok_or_else(|| "missing weibull baseline scale".to_string())?,
                cfg.shape
                    .ok_or_else(|| "missing weibull baseline shape".to_string())?,
            );
            Some(array![chart[0], chart[1]])
        }
        SurvivalBaselineTarget::Gompertz => Some(array![
            cfg.rate
                .ok_or_else(|| "missing gompertz baseline rate".to_string())?
                .ln(),
            cfg.shape
                .ok_or_else(|| "missing gompertz baseline shape".to_string())?,
        ]),
        SurvivalBaselineTarget::GompertzMakeham => Some(array![
            cfg.rate
                .ok_or_else(|| "missing gompertz-makeham baseline rate".to_string())?
                .ln(),
            cfg.shape
                .ok_or_else(|| "missing gompertz-makeham baseline shape".to_string())?,
            cfg.makeham
                .ok_or_else(|| "missing gompertz-makeham baseline makeham".to_string())?
                .ln(),
        ]),
    };
    if let Some(theta) = theta.as_ref() {
        if theta.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "{} baseline theta coordinates must be finite",
                survival_baseline_targetname(cfg.target)
            ));
        }
        // The inverse chart is also the target-specific domain validator. This
        // keeps the public encoder from emitting coordinates for an invalid
        // config (including when a caller has no data rows to evaluate).
        survival_baseline_config_from_theta(cfg.target, theta)?;
    }
    Ok(theta)
}

pub fn survival_baseline_config_from_theta(
    target: SurvivalBaselineTarget,
    theta: &Array1<f64>,
) -> Result<SurvivalBaselineConfig, String> {
    let cfg = match target {
        SurvivalBaselineTarget::Linear => SurvivalBaselineConfig {
            target,
            scale: None,
            shape: None,
            rate: None,
            makeham: None,
        },
        SurvivalBaselineTarget::Weibull => {
            if theta.len() != 2 {
                return Err(SurvivalConstructionError::IncompatibleDimensions {
                    reason: format!(
                        "weibull baseline parameter dimension mismatch: expected 2, got {}",
                        theta.len()
                    ),
                }
                .into());
            }
            // #2969: θ is the chart's `(b, l)`, not `(ln λ, ln k)`.
            let (scale, shape) = weibull_chart_scale_shape(theta[0], theta[1])?;
            SurvivalBaselineConfig {
                target,
                scale: Some(scale),
                shape: Some(shape),
                rate: None,
                makeham: None,
            }
        }
        SurvivalBaselineTarget::Gompertz => {
            if theta.len() != 2 {
                return Err(SurvivalConstructionError::IncompatibleDimensions {
                    reason: format!(
                        "gompertz baseline parameter dimension mismatch: expected 2, got {}",
                        theta.len()
                    ),
                }
                .into());
            }
            SurvivalBaselineConfig {
                target,
                scale: None,
                shape: Some(theta[1]),
                rate: Some(theta[0].exp()),
                makeham: None,
            }
        }
        SurvivalBaselineTarget::GompertzMakeham => {
            if theta.len() != 3 {
                return Err(SurvivalConstructionError::IncompatibleDimensions {
                    reason: format!(
                        "gompertz-makeham baseline parameter dimension mismatch: expected 3, got {}",
                        theta.len()
                    ),
                }
                .into());
            }
            SurvivalBaselineConfig {
                target,
                scale: None,
                shape: Some(theta[1]),
                rate: Some(theta[0].exp()),
                makeham: Some(theta[2].exp()),
            }
        }
    };
    cfg.checked()
}

/// The Weibull scaffold as a direct summand of the monotone I-spline time
/// block (gam#1561).
///
/// The Weibull target enters the log-cumulative-hazard channel as the offset
/// `o_θ(t) = k·(log t − log λ)`, with `o_D = k/t`. Both θ tangents,
/// `∂o/∂log λ = −k` and `∂o/∂log k = o_θ`, lie in span{1, log t}:
///
/// * The constant is the location's unpenalized constant (`ModelLevel::Intercept`:
///   the intercept column, or a term that spans it).
/// * `log t` is the time block's own affine direction. The I-spline time basis
///   is the right-cumulative sum `I_j = Σ_{i≥j} B_i` of a clamped B-spline of
///   degree ≥ 1 on the `log t` axis, with linear tails, so it reproduces
///   `u = log t` exactly: `u = Σ_i ξ*_i B_i` (Greville abscissae) gives
///   `u = ξ*_0 + Σ_{j≥1} a_j I_j` with `a_j = ξ*_j − ξ*_{j−1} > 0`. The anchor
///   centering moves only the constant. The time penalty is a curvature Gram,
///   so `a` lies in its null space, and the derivative design maps `a` to
///   `1/t = o_D/k` row by row.
/// * The build keeps the columns that vary on the data (`keep_cols`), and its
///   penalty is the principal submatrix of the full congruence on them. The
///   full congruence has the one-dimensional null space span{a}, so a null
///   vector `v` of the kept block extends by zeros to a multiple of `a`. The
///   kept block therefore has a null direction (`nullspace_dims == [1]`)
///   exactly when every dropped column has `a_j = 0`, i.e. when the kept
///   columns alone carry `log t`. That recorded nullity is the certificate
///   read here.
///
/// So `γ' = γ + k·a` turns the Weibull(k) model into the Linear-target model
/// with the same likelihood and the same penalty. The monotone guard
/// `X'γ + k/t ≥ g` becomes `X'γ' ≥ g`, and the coordinate cone `γ ≥ 0` becomes
/// `γ' ≥ k·a ⊂ {γ' ≥ 0}`. The union of these sets over `k > 0` is dense in
/// the Linear-target domain, so `inf_{θ,γ}` of the Weibull-target criterion is
/// the Linear-target optimum. A θ search over that criterion moves along an
/// exact flat direction whenever the Linear optimum clears `γ' ≥ k·a`, and
/// otherwise it walks `k → 0`, a boundary with no minimizer. The fit therefore
/// runs the Linear target, with no θ.
///
/// It returns the Linear configuration exactly when that argument holds:
/// * the target is Weibull;
/// * the offset is the log-cumulative-hazard channel (not the probit channel
///   `−Φ⁻¹(exp(−H₀))`, which is nonlinear in `log t`);
/// * the time basis is the structural I-spline, and its single penalty keeps
///   the affine null direction;
/// * the location carries an unpenalized constant.
///
/// Otherwise it returns `None` and the target keeps its parameters. The
/// Gompertz shape enters as `exp(shape·t)`, which is not in the span, so it is
/// never collapsed here.
pub fn weibull_scaffold_direct_sum(
    cfg: &SurvivalBaselineConfig,
    time_build: &SurvivalTimeBuildOutput,
    log_cumulative_hazard_channel: bool,
    location_level: gam_terms::smooth::ModelLevel,
) -> Option<SurvivalBaselineConfig> {
    let aliased = cfg.target == SurvivalBaselineTarget::Weibull
        && log_cumulative_hazard_channel
        && survival_basis_supports_structural_monotonicity(&time_build.basisname)
        && time_build.nullspace_dims == [1]
        && location_level == gam_terms::smooth::ModelLevel::Intercept;
    aliased.then_some(SurvivalBaselineConfig {
        target: SurvivalBaselineTarget::Linear,
        scale: None,
        shape: None,
        rate: None,
        makeham: None,
    })
}

/// The baseline that minimizes a profile criterion over the chart coordinates `θ` of `initial`; a
/// linear baseline has none and is returned as it is.
///
/// `objective` gives the criterion's exact value, θ-gradient and θ-Hessian at a config. The search
/// runs on `survival_baseline_theta_domain`, the range the criterion resolves around the seed.
pub fn optimize_survival_baseline_config<F>(
    initial: &SurvivalBaselineConfig,
    age_exit: ndarray::ArrayView1<'_, f64>,
    context: &str,
    objective: F,
) -> Result<SurvivalBaselineConfig, crate::fit_orchestration::WorkflowError>
where
    F: FnMut(&SurvivalBaselineConfig) -> Result<(f64, Array1<f64>, Array2<f64>), String>,
{
    use crate::fit_orchestration::{FitFailure, WorkflowError};
    use crate::model_types::EstimationError;
    use gam_problem::OuterEval;
    use std::cell::RefCell;
    // The initial config and its search domain are configuration; what the search itself reaches is
    // a fit's failure (#2937).
    let config = |reason: String| WorkflowError::InvalidConfig { reason };
    let Some(seed) = survival_baseline_theta_from_config(initial).map_err(config)? else {
        return Ok(initial.clone());
    };
    let target = initial.target;
    let (lower, upper) = survival_baseline_theta_domain(target, &seed, age_exit).map_err(config)?;

    // The engine asks for the value and then for the derivatives at one point, and may ask again.
    // An evaluation is a complete fit, so the last one is kept.
    let objective = RefCell::new(objective);
    let last = RefCell::new(None::<(Array1<f64>, OuterEval)>);
    let evaluate = |theta: &Array1<f64>| -> Result<OuterEval, EstimationError> {
        if let Some((at, eval)) = last.borrow().as_ref()
            && at == theta
        {
            return Ok(eval.clone());
        }
        let (cost, gradient, hessian) = survival_baseline_config_from_theta(target, theta)
            .and_then(|cfg| objective.borrow_mut()(&cfg))
            .map_err(EstimationError::InvalidInput)?;
        let dim = theta.len();
        if gradient.len() != dim || hessian.dim() != (dim, dim) {
            return Err(EstimationError::InvalidInput(format!(
                "{context}: a baseline of {dim} coordinates has a gradient of length {} and a \
                 Hessian of shape {:?}",
                gradient.len(),
                hessian.dim()
            )));
        }
        let eval = OuterEval {
            cost,
            gradient,
            hessian: Some(hessian),
            inner_beta_hint: None,
        };
        *last.borrow_mut() = Some((theta.clone(), eval.clone()));
        Ok(eval)
    };
    let dim = seed.len();
    let problem = gam_solve::rho_optimizer::OuterProblem::new(dim)
        .with_problem_size(age_exit.len(), dim)
        .with_gradient(gam_problem::Derivative::Analytic)
        .with_hessian(gam_problem::Derivative::Analytic)
        .with_bounds(lower, upper)
        .with_initial_rho(seed);
    let mut outer = problem.build_objective(
        (),
        |_: &mut (), theta: &Array1<f64>| evaluate(theta).map(|eval| eval.cost),
        |_: &mut (), theta: &Array1<f64>| evaluate(theta),
        None::<fn(&mut ())>,
    );
    let result = problem
        .run(&mut outer, context)
        .map_err(|e| WorkflowError::from(FitFailure::from(e).context(format!("{context} failed"))))?;
    if !result.converged() {
        return Err(WorkflowError::from(FitFailure::raised(
            gam_problem::FailureCategory::Convergence,
            format!(
                "{context} did not converge after {} iterations (final_objective={:.6e}, final_grad_norm={})",
                result.iterations,
                result.final_value,
                result.final_grad_norm_report(),
            ),
        )));
    }
    survival_baseline_config_from_theta(target, &result.rho)
        .map_err(|reason| WorkflowError::from(FitFailure::invariant(reason)))
}

// ---------------------------------------------------------------------------
// Time basis config (library-friendly: takes primitives, not CLI args)
// ---------------------------------------------------------------------------

pub fn parse_survival_time_basis_config(
    time_basis: &str,
    time_degree: usize,
    time_num_internal_knots: usize,
) -> Result<SurvivalTimeBasisConfig, String> {
    match time_basis.to_ascii_lowercase().as_str() {
        "none" => Ok(SurvivalTimeBasisConfig::None),
        "ispline" => {
            if time_degree < 1 {
                return Err(
                    "time-basis degree must be >= 1 for ispline time basis (request config: time_degree)"
                        .to_string(),
                );
            }
            if time_num_internal_knots == 0 {
                return Err(
                    "time-basis must have > 0 internal knots for ispline time basis (request config: time_num_internal_knots)"
                        .to_string(),
                );
            }
            Ok(SurvivalTimeBasisConfig::ISpline {
                degree: time_degree,
                knots: Array1::zeros(0),
                keep_cols: Vec::new(),
            })
        }
        "linear" => {
            // Forward to the shared structural-basis check so error text
            // stays consistent with every other call site. `linear` is
            // not structural, so this always returns Err;
            // we map a (currently impossible) `Ok` to an explicit error
            // string instead of `unreachable!`, keeping the match total
            // without relying on a never-executes claim.
            match require_structural_survival_time_basis(time_basis, "survival model configuration")
            {
                Err(e) => Err(e),
                Ok(()) => Err(format!(
                    "internal: structural-basis check accepted non-structural \
                     survival time basis '{time_basis}'"
                )),
            }
        }
        other => Err(format!(
            "unsupported --time-basis '{other}'; accepted values: ispline, none"
        )),
    }
}

// ---------------------------------------------------------------------------
// Time basis construction
// ---------------------------------------------------------------------------

/// The logarithms of non-negative times, floored at [`SURVIVAL_TIME_FLOOR`].
fn checked_log_survival_times(times: &Array1<f64>, label: &str) -> Result<Array1<f64>, String> {
    if let Some(row) = times.iter().position(|t| !t.is_finite()) {
        return Err(SurvivalConstructionError::DataValidationFailed {
            reason: format!(
                "survival time basis requires finite {label} times (row {})",
                row + 1
            ),
        }
        .into());
    }
    if let Some(row) = times.iter().position(|t| *t < 0.0) {
        return Err(SurvivalConstructionError::DataValidationFailed {
            reason: format!(
                "survival time basis requires non-negative {label} times (row {})",
                row + 1
            ),
        }
        .into());
    }
    Ok(times.mapv(|t| t.max(SURVIVAL_TIME_FLOOR).ln()))
}

/// The log times the knots are placed on: entry and exit times, or the exit times alone when all
/// rows enter at one instant and the entry times say nothing about the spread.
fn survival_time_knot_input(log_entry: &Array1<f64>, log_exit: &Array1<f64>) -> Array1<f64> {
    if log_entry.iter().all(|&t| t == log_entry[0]) {
        log_exit.clone()
    } else {
        log_entry.iter().chain(log_exit).copied().collect()
    }
}

/// Knots for an I-spline baseline of `degree`: the clamped knots of the B-splines of degree
/// `degree + 1`, with no more interior knots than the observed times can inform.
///
/// Only the distinct interior times inform the baseline's smoothing parameter. With more knots than
/// such times, or a dimension near their number, the criterion is flat in that parameter and the
/// outer search does not end. The dimension therefore stays below a quarter of the distinct times.
/// A predictor that rebuilds the basis from the same data gets the same knots.
fn infer_survival_time_knots(
    log_times: &Array1<f64>,
    degree: usize,
    requested_internal_knots: usize,
) -> Result<Array1<f64>, String> {
    let mut sorted = log_times.to_vec();
    sorted.sort_by(f64::total_cmp);
    // The distinct times strictly between the two extremes.
    let support = quantile_knot_support(&sorted).len();
    let dimension_cap = ((support + 2) / 4).saturating_sub(degree).max(1);
    let internal = requested_internal_knots.min(support).min(dimension_cap);
    generate_full_knot_vector_quantile(log_times.view(), internal, degree + 1)
        .map_err(|e| format!("failed to infer survival time knots: {e}"))
}

/// `d(log Λ)/dt = d(log Λ)/d(log t)·(1/t)` on the kept columns of `d(log Λ)/d(log t)`.
fn ispline_time_derivative_design(
    age_exit: &Array1<f64>,
    log_time_derivative: &Array2<f64>,
    keep_cols: &[usize],
) -> Result<DesignMatrix, String> {
    let n = age_exit.len();
    let mut triplets = Vec::with_capacity(n * keep_cols.len().min(16));
    for i in 0..n {
        let chain = 1.0 / age_exit[i].max(SURVIVAL_TIME_FLOOR);
        for (column, &full_column) in keep_cols.iter().enumerate() {
            // A Cox–de Boor value times positive factors: anything negative is a broken
            // invariant, not rounding (#3288).
            let value = log_time_derivative[[i, full_column]] * chain;
            if !(value.is_finite() && value >= 0.0) {
                return Err(format!(
                    "survival ispline derivative basis must be finite and non-negative at row {}, \
                     column {}; found {value:.3e}",
                    i + 1,
                    column + 1
                ));
            }
            if value != 0.0 {
                triplets.push(faer::sparse::Triplet::new(i, column, value));
            }
        }
    }
    faer::sparse::SparseColMat::try_new_from_triplets(n, keep_cols.len(), &triplets)
        .map(|design| DesignMatrix::Sparse(SparseDesignMatrix::new(design)))
        .map_err(|e| format!("failed to assemble the time derivative design: {e:?}"))
}

/// The curvature penalty of an I-spline baseline on the kept columns of its coefficients `γ`.
///
/// `γ` are the increments of the B-spline value coefficients: `c_0 = 0`, `c[1:] = L·γ` with the
/// lower triangular all-ones `L`. The curvature of the baseline is `cᵀ S_B c` with the Gram
/// `S_B = ∫ B″B″ᵀ`, so the penalty on `γ` is `S = Lᵀ·S_B[1:,1:]·L`. It vanishes on the increments
/// of an affine baseline, `γ_k ∝ ξ_{k+1} − ξ_k` with `ξ` the Greville abscissae: level and slope of
/// `log Λ` against `log t` are left to the data (#1076).
///
/// The kept columns are a principal submatrix of the full `S`. `L` couples all increments, so to
/// drop columns before the congruence gives another, indefinite matrix, on which the penalized
/// likelihood has no maximum (#979).
fn ispline_time_penalties(
    log_exit: &Array1<f64>,
    knots: &Array1<f64>,
    bspline_degree: usize,
    keep_cols: &[usize],
) -> Result<Vec<Array2<f64>>, String> {
    /// `M·L`: entry `(i, j)` is `Σ_{k≥j} M[i, k]`.
    fn suffix_sums(matrix: ndarray::ArrayView2<'_, f64>) -> Array2<f64> {
        Array2::from_shape_fn(matrix.dim(), |(i, j)| {
            matrix.slice(s![i, j..]).iter().fold(0.0, |sum, value| sum + value)
        })
    }

    let basis = build_bspline_basis_1d(
        log_exit.view(),
        &BSplineBasisSpec {
            degree: bspline_degree,
            penalty_order: 2,
            knotspec: BSplineKnotSpec::Provided(knots.clone()),
            double_penalty: false,
            identifiability: BSplineIdentifiability::None,
            boundary: OneDimensionalBoundary::Open,
            boundary_conditions: BSplineBoundaryConditions::default(),
        },
    )
    .map_err(|e| format!("failed to build ispline smoothing penalty: {e}"))?;
    let kept = keep_cols.len();
    Ok(basis
        .active_penalties
        .iter()
        .map(|penalty| {
            let mut on_values = penalty.matrix.slice(s![1.., 1..]).to_owned();
            symmetrize_in_place(&mut on_values);
            let full = suffix_sums(suffix_sums(on_values.view()).t());
            Array2::from_shape_fn((kept, kept), |(a, b)| {
                let (i, j) = (keep_cols[a], keep_cols[b]);
                0.5 * (full[[i, j]] + full[[j, i]])
            })
        })
        .collect())
}

/// The time transform's designs at entry and exit, its time derivative at exit, and its penalties.
pub fn build_survival_time_basis(
    age_entry: &Array1<f64>,
    age_exit: &Array1<f64>,
    cfg: SurvivalTimeBasisConfig,
    infer_knots_if_needed: Option<usize>,
) -> Result<SurvivalTimeBuildOutput, String> {
    let n = age_entry.len();
    if n != age_exit.len() {
        return Err(SurvivalConstructionError::IncompatibleDimensions {
            reason: "survival time basis requires matching entry/exit lengths".to_string(),
        }
        .into());
    }
    if let Some(row) = (0..n).find(|&i| age_exit[i] < age_entry[i]) {
        return Err(format!(
            "survival time basis requires exit times >= entry times (row {})",
            row + 1
        ));
    }
    let log_entry = checked_log_survival_times(age_entry, "entry")?;
    let log_exit = checked_log_survival_times(age_exit, "exit")?;
    let dense = |design: Array2<f64>| DesignMatrix::Dense(DenseDesignMatrix::from(design));

    match cfg {
        SurvivalTimeBasisConfig::None => Ok(SurvivalTimeBuildOutput {
            x_entry_time: dense(Array2::zeros((n, 0))),
            x_exit_time: dense(Array2::zeros((n, 0))),
            x_derivative_time: dense(Array2::zeros((n, 0))),
            penalties: Vec::new(),
            nullspace_dims: Vec::new(),
            basisname: "none".to_string(),
            degree: None,
            knots: None,
            keep_cols: None,
        }),
        // `log t` alone: its coefficient is the Weibull shape. A constant column would be the
        // location `−shape·log_scale`, which the intercept carries already; with both, the penalized
        // Hessian is singular (#2301). This rests on the formula parser refusing `~ x - 1`: a model
        // without intercept would need the constant back.
        SurvivalTimeBasisConfig::Linear => Ok(SurvivalTimeBuildOutput {
            x_entry_time: dense(Array2::from_shape_fn((n, 1), |(i, _)| log_entry[i])),
            x_exit_time: dense(Array2::from_shape_fn((n, 1), |(i, _)| log_exit[i])),
            x_derivative_time: dense(Array2::from_shape_fn((n, 1), |(i, _)| {
                1.0 / age_exit[i].max(SURVIVAL_TIME_FLOOR)
            })),
            penalties: Vec::new(),
            nullspace_dims: Vec::new(),
            basisname: "linear".to_string(),
            degree: None,
            knots: None,
            keep_cols: None,
        }),
        SurvivalTimeBasisConfig::ISpline {
            degree,
            knots,
            keep_cols,
        } => {
            let bspline_degree = degree
                .checked_add(1)
                .ok_or_else(|| "ispline degree overflow while building knot basis".to_string())?;
            let knots = if knots.is_empty() {
                let requested = infer_knots_if_needed.ok_or_else(|| {
                    "internal error: ispline time basis requested without knot source".to_string()
                })?;
                let log_times = survival_time_knot_input(&log_entry, &log_exit);
                infer_survival_time_knots(&log_times, degree, requested)?
            } else {
                knots
            };

            // `log Λ(t) = Σ_k γ_k·I_k(log t)` is linear in `log t` beyond the boundary knots, as in
            // the restricted spline of Royston and Parmar (2002): `Λ(t) ∝ t^c`. Constant tails
            // would say that the hazard is zero after the last exit, and that `Λ(t)` stays positive
            // as `t → 0`. Value and derivative come from one evaluator, so that `h = dΛ/dt` holds
            // out there too (#2705).
            let (x_exit_full, log_time_derivative) =
                ispline_value_and_first_derivative(log_exit.view(), knots.view(), degree)
                    .map_err(|e| {
                        format!("failed to build ispline exit basis and derivative: {e}")
                    })?;

            // A row that enters at the origin has no left truncation, and the likelihood never reads
            // its entry design. Its log time is that of the numerical floor, whose linear tail would
            // put a large arbitrary number into the design and into the column scales taken from it.
            // At the first knot every column is zero.
            let mut log_entry_for_basis = log_entry;
            let interval = ispline_modelling_interval(knots.view(), degree)
                .map_err(|e| format!("failed to resolve ispline modelling interval: {e}"))?;
            if let Some((left, _)) = interval {
                for (log_time, &age) in log_entry_for_basis.iter_mut().zip(age_entry) {
                    if age <= crate::survival::base::ENTRY_AT_ORIGIN_THRESHOLD {
                        *log_time = left;
                    }
                }
            }

            // A column is kept if it takes more than one value on these times. The knots and the
            // range of the times decide that; the spread of the evaluated values is subject to
            // rounding (#3288).
            let p_full = x_exit_full.ncols();
            let keep_cols = if keep_cols.is_empty() {
                let (lo, hi) = log_entry_for_basis
                    .iter()
                    .chain(&log_exit)
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| {
                        (lo.min(x), hi.max(x))
                    });
                let varies = ispline_columns_varying_on(knots.view(), degree, lo, hi)
                    .map_err(|e| format!("failed to resolve varying ispline time columns: {e}"))?;
                (0..p_full).filter(|&column| varies[column]).collect()
            } else {
                keep_cols
            };
            if keep_cols.is_empty() {
                return Err(
                    "internal error: ispline basis has no shape-varying time columns".to_string(),
                );
            }
            if keep_cols.iter().any(|&column| column >= p_full) {
                return Err(SurvivalConstructionError::MissingColumn {
                    reason: "saved survival ispline keep_cols exceed basis width".to_string(),
                }
                .into());
            }

            let x_exit_time = dense(x_exit_full.select(ndarray::Axis(1), &keep_cols));
            drop(x_exit_full);
            let (x_entry_full, _) =
                ispline_value_and_first_derivative(log_entry_for_basis.view(), knots.view(), degree)
                    .map_err(|e| format!("failed to build ispline entry basis: {e}"))?;
            let x_entry_time = dense(x_entry_full.select(ndarray::Axis(1), &keep_cols));
            drop(x_entry_full);
            let x_derivative_time =
                ispline_time_derivative_design(age_exit, &log_time_derivative, &keep_cols)?;
            let penalties = ispline_time_penalties(&log_exit, &knots, bspline_degree, &keep_cols)?;
            // An affine baseline moves every column, so it is in the penalty's null space only if
            // none is dropped. The nullity is declared: rounding in the penalty's running sums can
            // lift the structural zero above the eigensolver's band (#2954).
            let nullity = usize::from(keep_cols.len() == p_full);
            Ok(SurvivalTimeBuildOutput {
                x_entry_time,
                x_exit_time,
                x_derivative_time,
                nullspace_dims: vec![nullity; penalties.len()],
                penalties,
                basisname: "ispline".to_string(),
                degree: Some(degree),
                knots: Some(knots.to_vec()),
                keep_cols: Some(keep_cols),
            })
        }
    }
}

pub fn resolved_survival_time_basis_config_from_build(
    basisname: &str,
    degree: Option<usize>,
    knots: Option<&Vec<f64>>,
    keep_cols: Option<&Vec<usize>>,
) -> Result<SurvivalTimeBasisConfig, String> {
    match basisname {
        "none" => Ok(SurvivalTimeBasisConfig::None),
        "linear" => Ok(SurvivalTimeBasisConfig::Linear),
        "ispline" => Ok(SurvivalTimeBasisConfig::ISpline {
            degree: degree.ok_or_else(|| "survival ispline basis is missing degree".to_string())?,
            knots: Array1::from_vec(
                knots
                    .cloned()
                    .ok_or_else(|| "survival ispline basis is missing knots".to_string())?,
            ),
            keep_cols: keep_cols
                .cloned()
                .ok_or_else(|| "survival ispline basis is missing keep_cols".to_string())?,
        }),
        other => Err(format!("unsupported survival time basis '{other}'")),
    }
}

// ---------------------------------------------------------------------------
// Survival time-basis anchor: ONE rule, three primitives
// ---------------------------------------------------------------------------
//
// `center_survival_time_designs_at_anchor` subtracts the time-basis row at the
// anchor from every entry/exit design row, so the anchor sets the origin of the
// baseline-hazard reparameterization. WHICH time to anchor at is a function of
// the likelihood mode and the entry/exit data, decided in one place,
// [`resolve_survival_time_anchor_for_mode`], which every front end calls.

/// Earliest-entry anchor — the default for data that is NOT left-truncated.
///
/// With every row entering at the time origin this is `≈ 0`, so for the
/// monotone I-spline time basis the anchor row is `≈ 0` and centering is a
/// near-no-op: the historical (pre-#751) behavior is preserved bit-for-bit on
/// ordinary right-censored data.
pub fn survival_earliest_entry_time_anchor(age_entry: &Array1<f64>) -> Result<f64, String> {
    let min_entry = age_entry
        .iter()
        .copied()
        .min_by(f64::total_cmp)
        .ok_or_else(|| "survival time anchor requires non-empty entry times".to_string())?;
    Ok(min_entry.max(SURVIVAL_TIME_FLOOR))
}

/// Robust interior anchor — the median exit age, a time on the **exit** scale
/// where the at-risk mass concentrates.
///
/// Under left truncation the earliest entry age is a genuine positive
/// *left-tail* point, and centering the time basis there leaves the centered
/// linear-trend column `X(exit) − X(anchor)` large and one-signed across all
/// rows (every exit sits far to the right of the earliest entry). That column is
/// the unpenalized polynomial null space of the 2nd-difference time penalty, so
/// the inflated one-signed column multiplies the time-block score at the
/// smoothing seed up by hundreds: the marginal-slope constrained joint Newton
/// cannot certify KKT on it and REML rejects every seed (#751), and the
/// transformation (Royston-Parmar) smoothing selection rails a penalty
/// direction and collapses the baseline to a covariate-independent surface with
/// `H` inflated ~10³× and `S(t) ≡ 0` (#1790).
///
/// Centering at the median exit keeps that column small and two-signed (some
/// exits below the median, some above) so the exit-event likelihood pins the
/// linear trend and the seed score stays bounded. The median is chosen over the
/// mean for robustness to the heavy right tail of survival times.
pub(crate) fn survival_robust_interior_time_anchor(age_exit: &Array1<f64>) -> Result<f64, String> {
    if age_exit.is_empty() {
        return Err(
            "survival robust interior time anchor requires non-empty exit times".to_string(),
        );
    }
    let mut sorted: Vec<f64> = age_exit.iter().copied().collect();
    sorted.sort_by(f64::total_cmp);
    let m = sorted.len();
    let median = if m % 2 == 1 {
        sorted[m / 2]
    } else {
        0.5 * (sorted[m / 2 - 1] + sorted[m / 2])
    };
    Ok(median.max(SURVIVAL_TIME_FLOOR))
}

/// The single definition of "this dataset is genuinely left-truncated".
///
/// **Any** row entering above `ENTRY_AT_ORIGIN_THRESHOLD` makes the data
/// left-truncated, not just the earliest one. Staggered entry — part of the
/// cohort observed from the time origin, the rest joining at positive delayed
/// entry times — is the ordinary shape of a real registry cohort, and it
/// exhibits the #751/#1790 inflation just as fully-delayed entry does: the
/// earliest-entry anchor is then `≈ 0`, the anchor row of a `log t` basis is
/// evaluated at `SURVIVAL_TIME_FLOOR`, and every centered exit column is
/// one-signed and large. Testing `min(entry) > threshold` instead would
/// under-trigger on exactly that shape, which is why the two former copies of
/// this predicate (`any` in the materializer, `min` inside the transformation
/// resolver) had to be collapsed to one.
///
/// The threshold is the likelihood engines' own origin convention, so "this row
/// has a delayed-entry interval" and "this dataset is left-truncated" cannot
/// drift apart.
pub(crate) fn survival_data_is_left_truncated(age_entry: &Array1<f64>) -> bool {
    age_entry
        .iter()
        .any(|&entry| entry > crate::survival::base::ENTRY_AT_ORIGIN_THRESHOLD)
}

/// **The** survival time-basis anchor rule. Every front end calls this and
/// nothing else.
///
/// * Marginal-slope always takes the robust interior anchor: its `γ = 0`
///   monotone-cone seed is where #751 was measured, and the fix was applied
///   there unconditionally.
/// * Every other time-basis-carrying likelihood takes the robust interior
///   anchor **iff the data is genuinely left-truncated**. Ordinary
///   right-censored data keeps the earliest-entry anchor, which is `≈` the time
///   origin, so centering stays a near-no-op and pre-#751 behavior is preserved
///   bit-for-bit.
///
/// Re-centering is an exact affine reparameterization of the baseline offset, so
/// this choice does not change the model being fitted — only the frame the
/// smoothing selection sees it in, and the frame the saved
/// `survival_time_anchor` must replay in.
pub fn resolve_survival_time_anchor_for_mode(
    survival_mode: SurvivalLikelihoodMode,
    age_entry: &Array1<f64>,
    age_exit: &Array1<f64>,
) -> Result<f64, String> {
    if survival_mode == SurvivalLikelihoodMode::MarginalSlope
        || survival_data_is_left_truncated(age_entry)
    {
        survival_robust_interior_time_anchor(age_exit)
    } else {
        survival_earliest_entry_time_anchor(age_entry)
    }
}

pub fn evaluate_survival_time_basis_row(
    age: f64,
    cfg: &SurvivalTimeBasisConfig,
) -> Result<Array1<f64>, String> {
    if !age.is_finite() || age < 0.0 {
        return Err(format!(
            "survival time basis row requires finite non-negative age, got {age}"
        ));
    }
    let age = age.max(SURVIVAL_TIME_FLOOR);
    let log_age = array![age.ln()];
    match cfg {
        SurvivalTimeBasisConfig::None => Ok(Array1::zeros(0)),
        // Single `log t` column (#2301): the confounded constant column is gone,
        // its location absorbed by the mean intercept. See the Linear arm of
        // `build_survival_time_basis`.
        SurvivalTimeBasisConfig::Linear => Ok(array![age.ln()]),
        SurvivalTimeBasisConfig::ISpline {
            degree,
            knots,
            keep_cols,
            ..
        } => {
            if knots.is_empty() {
                return Err(
                    "survival ISpline anchor evaluation requires resolved knot metadata"
                        .to_string(),
                );
            }
            // The anchor is the ORIGIN of the baseline reparameterization, not
            // a prediction: `center_survival_time_designs_at_anchor` subtracts
            // this row from every entry and exit design row, and the fit is
            // invariant to it up to the baseline offset. So it has to be a time
            // the baseline is IDENTIFIED at.
            //
            // The default anchor for ordinary right-censored data is the
            // earliest entry, which is the time origin, which
            // `evaluate_survival_time_basis_row` floors to
            // `SURVIVAL_TIME_FLOOR = 1e-9` so `ln` stays finite — i.e. `−20.7`
            // in the basis's own coordinate, far below the first knot and a
            // readout of the floor rather than of the data. Under the saturating
            // convention that was invisible, because every time at or below the
            // first knot maps to the anchored ZERO row. Under the linear tails
            // the baseline now carries (gam#2705) it would instead re-center
            // every design column by a large constant — which is exactly the
            // #751 inflation the anchor rule exists to avoid.
            //
            // Clamping the anchor into the modelling interval says the thing
            // that is actually meant, and is numerically identical to what
            // shipped for every anchor at or below the first knot.
            let interval = ispline_modelling_interval(knots.view(), *degree)
                .map_err(|e| format!("failed to resolve ispline modelling interval: {e}"))?;
            let anchor_log_age = match interval {
                Some((left, right)) => array![log_age[0].clamp(left, right)],
                None => log_age.clone(),
            };
            let (basis_arc, _) = create_basis::<Dense>(
                anchor_log_age.view(),
                KnotSource::Provided(knots.view()),
                *degree,
                BasisOptions::i_spline(),
            )
            .map_err(|e| format!("failed to evaluate survival ispline anchor row: {e}"))?;
            let basis = basis_arc.as_ref();
            let row = basis.row(0);
            if keep_cols.is_empty() {
                return Ok(row.to_owned());
            }
            if keep_cols.iter().any(|&j| j >= row.len()) {
                return Err(SurvivalConstructionError::MissingColumn {
                    reason: "survival ISpline anchor keep_cols exceed basis width".to_string(),
                }
                .into());
            }
            Ok(Array1::from_iter(keep_cols.iter().map(|&j| row[j])))
        }
    }
}

pub fn center_survival_time_designs_at_anchor(
    design_entry: &mut DesignMatrix,
    design_exit: &mut DesignMatrix,
    anchor_row: &Array1<f64>,
) -> Result<(), String> {
    if design_entry.ncols() != anchor_row.len() || design_exit.ncols() != anchor_row.len() {
        return Err(format!(
            "survival time anchoring column mismatch: entry={}, exit={}, anchor={}",
            design_entry.ncols(),
            design_exit.ncols(),
            anchor_row.len()
        ));
    }
    // Centering destroys sparsity (every row gets a dense offset), so
    // materialize to dense.  This only runs once at construction time.
    fn center_dense(dm: &mut DesignMatrix, anchor: &Array1<f64>) {
        let mut dense = dm.to_dense();
        for mut row in dense.rows_mut() {
            row -= &anchor.view();
        }
        *dm = DesignMatrix::Dense(DenseDesignMatrix::from(dense));
    }
    center_dense(design_entry, anchor_row);
    center_dense(design_exit, anchor_row);
    Ok(())
}

// ---------------------------------------------------------------------------
// Baseline evaluation (Gompertz, Weibull, Gompertz-Makeham)
// ---------------------------------------------------------------------------

/// A quantity of age and its time derivative, `(f, ∂f/∂t)`, with their first and second partials in
/// the coordinates of [`survival_baseline_theta_from_config`].
#[derive(Clone, Debug)]
pub(crate) struct BaselineJet {
    pub value: (f64, f64),
    pub first: Vec<(f64, f64)>,
    pub second: Vec<Vec<(f64, f64)>>,
}

impl BaselineJet {
    fn zero(dim: usize) -> Self {
        Self {
            value: (0.0, 0.0),
            first: vec![(0.0, 0.0); dim],
            second: vec![vec![(0.0, 0.0); dim]; dim],
        }
    }

    fn is_finite(&self) -> bool {
        std::iter::once(&self.value)
            .chain(&self.first)
            .chain(self.second.iter().flatten())
            .all(|(value, slope)| value.is_finite() && slope.is_finite())
    }
}

/// The hazard of a parametric baseline, with its parameters in their domain.
#[derive(Clone, Copy, Debug)]
enum BaselineHazard {
    /// `H = (t/scale)^shape`.
    Weibull { scale: f64, shape: f64 },
    /// `h = rate·e^{shape·t}`, plus the constant `makeham` of a Gompertz–Makeham baseline.
    Gompertz {
        rate: f64,
        shape: f64,
        makeham: Option<f64>,
    },
}

impl BaselineHazard {
    /// The hazard of `cfg` for use at `age`; `None` for the linear baseline, which has none.
    fn new(age: f64, cfg: &SurvivalBaselineConfig) -> Result<Option<Self>, String> {
        if !age.is_finite() || age <= 0.0 {
            return Err(format!(
                "survival ages must be finite and positive for a parametric baseline, got {age}"
            ));
        }
        Self::of(cfg)
    }

    /// The hazard of `cfg`; `None` for the linear baseline.
    fn of(cfg: &SurvivalBaselineConfig) -> Result<Option<Self>, String> {
        let name = survival_baseline_targetname(cfg.target);
        let required = |value: Option<f64>, parameter: &str| {
            value.ok_or_else(|| format!("{name} baseline requires --baseline-{parameter}"))
        };
        let positive = |value: f64| value.is_finite() && value > 0.0;
        match cfg.target {
            SurvivalBaselineTarget::Linear => Ok(None),
            SurvivalBaselineTarget::Weibull => {
                let scale = required(cfg.scale, "scale")?;
                let shape = required(cfg.shape, "shape")?;
                if !(positive(scale) && positive(shape)) {
                    return Err(SurvivalConstructionError::InvalidConfig {
                        reason: "weibull baseline requires finite positive scale and shape"
                            .to_string(),
                    }
                    .into());
                }
                Ok(Some(Self::Weibull { scale, shape }))
            }
            SurvivalBaselineTarget::Gompertz | SurvivalBaselineTarget::GompertzMakeham => {
                let rate = required(cfg.rate, "rate")?;
                let shape = required(cfg.shape, "shape")?;
                let makeham = if cfg.target == SurvivalBaselineTarget::GompertzMakeham {
                    Some(required(cfg.makeham, "makeham")?)
                } else {
                    None
                };
                if !(positive(rate) && shape.is_finite() && makeham.is_none_or(positive)) {
                    return Err(format!(
                        "{name} baseline requires finite positive rates and a finite shape"
                    ));
                }
                Ok(Some(Self::Gompertz {
                    rate,
                    shape,
                    makeham,
                }))
            }
        }
    }

    /// `(H(t), h(t))`.
    fn at(self, age: f64) -> (f64, f64) {
        match self {
            Self::Weibull { scale, shape } => weibull_hazard_components(age, scale, shape),
            Self::Gompertz {
                rate,
                shape,
                makeham,
            } => {
                let (cumulative, instant) = gompertz_hazard_components(age, rate, shape);
                match makeham {
                    Some(makeham) => (makeham * age + cumulative, makeham + instant),
                    None => (cumulative, instant),
                }
            }
        }
    }

    /// `(∂H/∂θ_k, ∂h/∂θ_k)`.
    fn first(self, age: f64) -> Vec<(f64, f64)> {
        match self {
            // In `θ = (b, l)` of [`weibull_chart_theta`], `ln H = κ + 2(b − l) + ln 2` and
            // `ln h = ln H + l − ln t`, with `κ = shape·ln t` and `∂κ/∂l = κ`. The scale, which can
            // lie far below the range of f64 while `H` is of order one, does not appear (#2969).
            Self::Weibull { scale, shape } => {
                let (cumulative, instant) = weibull_hazard_components(age, scale, shape);
                let kappa = shape * age.ln();
                vec![
                    (2.0 * cumulative, 2.0 * instant),
                    ((kappa - 2.0) * cumulative, (kappa - 1.0) * instant),
                ]
            }
            // `θ = (log rate, shape, log makeham)`: each part of the hazard is linear in its rate.
            Self::Gompertz {
                rate,
                shape,
                makeham,
            } => {
                let mut first = vec![
                    gompertz_hazard_components(age, rate, shape),
                    gompertz_cumulative_shape_derivative(age, rate, shape),
                ];
                first.extend(makeham.map(|makeham| (makeham * age, makeham)));
                first
            }
        }
    }

    /// `H` and `h` with their first and second partials.
    fn jet(self, age: f64) -> BaselineJet {
        let first = self.first(age);
        let second = match self {
            Self::Weibull { scale, shape } => {
                let (cumulative, instant) = weibull_hazard_components(age, scale, shape);
                let kappa = shape * age.ln();
                let (cumulative_l, instant_l) = (kappa - 2.0, kappa - 1.0);
                let mixed = (
                    2.0 * cumulative_l * cumulative,
                    2.0 * instant_l * instant,
                );
                let shape_twice = (
                    (cumulative_l * cumulative_l + kappa) * cumulative,
                    (instant_l * instant_l + kappa) * instant,
                );
                vec![
                    vec![(4.0 * cumulative, 4.0 * instant), mixed],
                    vec![mixed, shape_twice],
                ]
            }
            Self::Gompertz { rate, shape, .. } => {
                let mut second = BaselineJet::zero(first.len()).second;
                second[0][0] = first[0];
                second[0][1] = first[1];
                second[1][0] = first[1];
                second[1][1] = gompertz_cumulative_shape_second_derivative(age, rate, shape);
                if let Some(&makeham) = first.get(2) {
                    second[2][2] = makeham;
                }
                second
            }
        };
        BaselineJet {
            value: self.at(age),
            first,
            second,
        }
    }

    /// The probit index whose marginal survival is `S(t) = exp(−H(t))`.
    fn probit_point(self, age: f64) -> Result<ProbitBaselinePoint, String> {
        let (cumulative, instant) = self.at(age);
        if !(cumulative.is_finite() && cumulative > 0.0 && instant.is_finite() && instant > 0.0) {
            return Err(format!(
                "marginal-slope baseline {self:?} has cumulative hazard {cumulative:e} and hazard \
                 {instant:e} at age {age:e}; both must be finite and positive"
            ));
        }
        // q = −Φ⁻¹(S), read where it loses nothing. For S > ½ from the event probability
        // F = −expm1(−H): S itself rounds to 1 once H < 2⁻⁵⁴, which a row without delayed entry
        // reaches at SURVIVAL_TIME_FLOOR (#2930). Otherwise from ln S = −H: S underflows once
        // H > 745, where q ≈ √(2H) is still finite, and the Weibull chart goes there (#2969).
        let q = if cumulative < std::f64::consts::LN_2 {
            standard_normal_quantile(-(-cumulative).exp_m1())
        } else {
            standard_normal_quantile_from_log_cdf(-cumulative).map(|x| -x)
        }
        .map_err(|e| {
            format!(
                "marginal-slope baseline {self:?} has no probit index at cumulative hazard \
                 {cumulative}: {e}"
            )
        })?;
        // S/φ(q) = Φ(−q)/φ(q) is the reciprocal of the Mills ratio, whose erfcx form stays accurate
        // where S and φ(q) both underflow.
        let (_, mills_ratio) = signed_probit_logcdf_and_mills_ratio(-q);
        let survival_over_density = mills_ratio.recip();
        if !(survival_over_density.is_finite() && survival_over_density > 0.0) {
            return Err(format!(
                "marginal-slope baseline {self:?} has survival-to-density ratio \
                 {survival_over_density} at q={q}"
            ));
        }
        Ok(ProbitBaselinePoint {
            instant,
            q,
            survival_over_density,
        })
    }

    /// `(q, ∂q/∂t)` with first and second partials.
    fn probit_jet(self, age: f64) -> Result<BaselineJet, String> {
        let point = self.probit_point(age)?;
        let BaselineJet {
            first: hazard_first,
            second: hazard_second,
            ..
        } = self.jet(age);
        let a = point.survival_over_density;
        // `∂a/∂H = a·b` and `∂b/∂H = a·(a + q·b)`.
        let b = point.q * a - 1.0;
        let b_factor = a + point.q * b;
        let dim = hazard_first.len();
        let mut second = BaselineJet::zero(dim).second;
        for i in 0..dim {
            for j in i..dim {
                let (h_i, inst_i) = hazard_first[i];
                let (h_j, inst_j) = hazard_first[j];
                let (h_ij, inst_ij) = hazard_second[i][j];
                let a_j = a * b * h_j;
                let b_j = a * h_j * b_factor;
                let q_ij = a * h_ij + a * b * h_i * h_j;
                let slope_ij = a_j * (inst_i + point.instant * b * h_i)
                    + a * (inst_ij + inst_j * b * h_i + point.instant * (b_j * h_i + b * h_ij));
                second[i][j] = (q_ij, slope_ij);
                second[j][i] = (q_ij, slope_ij);
            }
        }
        Ok(BaselineJet {
            value: point.value(),
            first: point.first(&hazard_first),
            second,
        })
    }
}

/// The probit index `q(t)` of a baseline at one age: `Φ(−q) = exp(−H)`.
#[derive(Clone, Copy, Debug)]
struct ProbitBaselinePoint {
    instant: f64,
    q: f64,
    /// `A = S/φ(q)`, the factor `∂q/∂H`.
    survival_over_density: f64,
}

impl ProbitBaselinePoint {
    /// `(q, ∂q/∂t)`.
    fn value(self) -> (f64, f64) {
        (self.q, self.instant * self.survival_over_density)
    }

    /// `∂q/∂θ = A·∂H/∂θ` and `∂q′/∂θ = A·(∂h/∂θ + h·(q·A − 1)·∂H/∂θ)`.
    fn first(self, hazard_first: &[(f64, f64)]) -> Vec<(f64, f64)> {
        let a = self.survival_over_density;
        let b = self.q * a - 1.0;
        hazard_first
            .iter()
            .map(|&(cumulative, instant)| {
                (
                    a * cumulative,
                    a * (instant + self.instant * b * cumulative),
                )
            })
            .collect()
    }
}

/// `(H(t), h(t))` of a Weibull baseline.
///
/// `H = (t/scale)^shape` where the ratio is a normal f64. It rounds once in the ratio and once in
/// the power; `exp(shape·(ln t − ln scale))` turns the exponent's absolute error into a relative one
/// of `H` and is about 13 times worse at the entry floor, where the probit chart's partials cancel
/// 15 to 26 fold. The log form serves the members whose ratio overflows or is subnormal while `H`
/// is of order one (#2969).
#[inline]
fn weibull_hazard_components(age: f64, scale: f64, shape: f64) -> (f64, f64) {
    let ratio = age / scale;
    let cumulative_hazard = if ratio.is_finite() && ratio >= f64::MIN_POSITIVE {
        ratio.powf(shape)
    } else {
        (shape * (age.ln() - scale.ln())).exp()
    };
    (cumulative_hazard, shape * cumulative_hazard / age)
}

/// Shared Gompertz hazard components `(H_G(t), h_G(t))`, with
/// `H_G = (rate/shape)·(e^{shape·t} − 1)` and `h_G = rate·e^{shape·t}`.
///
/// `H_G` is evaluated as `rate·t·expm1(x)/x` with `x = shape·t`: a quotient of two
/// values each correct to rounding, so it carries no cancellation at any `x ≠ 0`
/// and needs no small-shape series. Its removable singularity at `x = 0` takes the
/// limit `rate·t`.
#[inline]
fn gompertz_hazard_components(age: f64, rate: f64, shape: f64) -> (f64, f64) {
    let x = shape * age;
    let expm1_ratio = if x == 0.0 { 1.0 } else { x.exp_m1() / x };
    (rate * age * expm1_ratio, rate * x.exp())
}

/// `|x|` below which the three-term series of `(x·eˣ − expm1(x))/x²` is the more
/// accurate route to `∂H_G/∂shape = rate·t²·(x·eˣ − expm1(x))/x²`.
///
/// The closed form `age·eˣ·shape − expm1(x)` subtracts two terms of size `|x|` from
/// a result `≈ x²/2`. They carry five roundings of `u` between them: `exp`, the two
/// products, `expm1`, and the rounding of `x = shape·age`, which `expm1` sees but the
/// unrounded product `age·shape` does not. That is a relative error of
/// `10u/|x| = 5ε/|x|`. The series `1/2 + x/3 + x²/8` drops `x³/30` of `1/2`, a
/// relative `x³/15`. The two cross at `x⁴ = 75ε`, about `3.6e-4`, where both err by
/// about `3e-12`.
fn gompertz_first_shape_series_switch() -> f64 {
    // Derived (#2469): the error crossing `(75ε)^{1/4}` stated above.
    (75.0 * f64::EPSILON).sqrt().sqrt()
}

/// `|x|` below which the series of `gompertz_shape_derivatives` is the more
/// accurate route.
///
/// Its worst output is `∂η/∂shape = −1/shape + t·eˣ/expm1(x) = t·(1/2 + x/12 −
/// x³/720 + …)`. The closed form subtracts two terms of size `t/|x|` from a result
/// `≈ t/2`. They carry six roundings of `u` between them: `1/shape`, `exp`, `expm1`,
/// the product and the quotient, and the rounding of `x`, which the second term sees
/// through `1/x` and the first does not. That is a relative error of
/// `12u/|x| = 6ε/|x|`. The series `1/2 + x/12` drops `x³/720` of `1/2`, a relative
/// `x³/360`. The two cross at `x⁴ = 2160ε`, about `8.3e-4`, where both err by about
/// `1.6e-12`. There the other outputs err by no more. `∂log(o_D)/∂shape` carries four
/// roundings, `4ε/|x|` against the same `x³/360`, and `o_D` carries no cancellation.
fn gompertz_offset_shape_series_switch() -> f64 {
    // Derived (#2469): the error crossing `(2160ε)^{1/4}` stated above.
    (2160.0 * f64::EPSILON).sqrt().sqrt()
}

/// `|x|` below which the three-term series of `∂²H_G/∂shape² = rate·t³·φ(x)`,
/// `φ(x) = 1/3 + x/4 + x²/10 + x³/36 + …`, is the more accurate route.
///
/// The closed form `t²·eˣ/shape − 2·(x·eˣ − expm1(x))/shape³` subtracts two terms of
/// size `t³/|x|`. The second carries the first derivative's numerator, whose rounding
/// of about `3u·|x|` is divided by `x³`, so the difference `≈ t³/3` errs by a relative
/// `18u/x² = 9ε/x²`. The series drops `x³/36` of `1/3`, a relative `x³/12`. The two
/// cross at `x⁵ = 108ε`, about `1.9e-3`, where both err by about `6e-10`.
fn gompertz_second_shape_series_switch() -> f64 {
    // Derived (#2469): the error crossing `(108ε)^{1/5}` stated above.
    (108.0 * f64::EPSILON).powf(0.2)
}

/// `(∂H_G/∂shape, ∂h_G/∂shape)`:
/// `∂H_G/∂shape = rate·(t·E·shape − (E − 1))/shape²` with `E = e^{shape·t}`, and
/// `∂h_G/∂shape = rate·t·E`.
///
/// The first is a difference whose leading terms cancel for small `x = shape·t`; there it takes its
/// series `rate·t²·(1/2 + x/3 + x²/8 + …)`.
#[inline]
fn gompertz_cumulative_shape_derivative(age: f64, rate: f64, shape: f64) -> (f64, f64) {
    let x = shape * age;
    let e = x.exp();
    let cumulative = if x.abs() < gompertz_first_shape_series_switch() {
        rate * age * age * (0.5 + x / 3.0 + x * x / 8.0)
    } else {
        let numerator = age * e * shape - x.exp_m1();
        rate * numerator / (shape * shape)
    };
    (cumulative, rate * age * e)
}

/// `(∂²H_G/∂shape², ∂²h_G/∂shape²)`:
/// `∂²H_G/∂shape² = rate·(t²·E/shape − 2·(shape·t·E − (E − 1))/shape³)`, which cancels for small
/// `x = shape·t` more strongly than the first derivative and has the series
/// `rate·t³·(1/3 + x/4 + x²/10 + …)`; and `∂²h_G/∂shape² = rate·t²·E`.
#[inline]
fn gompertz_cumulative_shape_second_derivative(age: f64, rate: f64, shape: f64) -> (f64, f64) {
    let x = shape * age;
    let e = x.exp();
    let cumulative = if x.abs() < gompertz_second_shape_series_switch() {
        rate * age * age * age * (1.0 / 3.0 + x / 4.0 + x * x / 10.0)
    } else {
        let numerator = shape * age * e - x.exp_m1();
        rate * (age * age * e / shape - 2.0 * numerator / (shape * shape * shape))
    };
    (cumulative, rate * age * age * e)
}

/// `(∂η/∂shape, ∂η′/∂shape)` of the pure Gompertz `η = ln H_G`, in which the rate cancels from
/// `η′ = h_G/H_G = shape·E/(E − 1)`:
/// `∂η/∂shape = t·E/(E − 1) − 1/shape` and `∂ln η′/∂shape = 1/shape − t/(E − 1)`.
///
/// Both cancel for small `x = shape·t`. There they take their series, from
/// `x·E/(E − 1) = 1 + x/2 + x²/12 + …`.
#[inline]
fn gompertz_shape_derivatives(age: f64, shape: f64) -> (f64, f64) {
    let x = shape * age;
    let (eta, log_slope, slope) = if x.abs() < gompertz_offset_shape_series_switch() {
        (
            0.5 * age + shape * age * age / 12.0,
            0.5 * age - shape * age * age / 12.0,
            1.0 / age + 0.5 * shape + shape * shape * age / 12.0,
        )
    } else {
        let e = x.exp();
        let em1 = x.exp_m1();
        (
            -1.0 / shape + age * e / em1,
            1.0 / shape - age / em1,
            shape * e / em1,
        )
    };
    (eta, slope * log_slope)
}

/// `(η, η′)` of the parametric baseline at `age`, `η = ln H`, or zeros for the linear one.
pub fn evaluate_survival_baseline(
    age: f64,
    cfg: &SurvivalBaselineConfig,
) -> Result<(f64, f64), String> {
    // `H(0) = 0` for every parametric baseline. The slope is reported as zero, and callers that add
    // the offset to a predictor handle rows at the origin themselves.
    if age == 0.0 {
        return Ok(match cfg.target {
            SurvivalBaselineTarget::Linear => (0.0, 0.0),
            _ => (f64::NEG_INFINITY, 0.0),
        });
    }
    let Some(hazard) = BaselineHazard::new(age, cfg)? else {
        return Ok((0.0, 0.0));
    };
    if let BaselineHazard::Weibull { scale, shape } = hazard {
        return Ok((shape * (age.ln() - scale.ln()), shape / age));
    }
    let (cumulative, instant) = hazard.at(age);
    if !(cumulative.is_finite() && cumulative > 0.0) {
        return Err(format!(
            "survival baseline {hazard:?} has cumulative hazard {cumulative:e} at age {age:e}; it \
             must be finite and positive"
        ));
    }
    Ok((cumulative.ln(), instant / cumulative))
}

/// The partials `(∂η/∂θ_k, ∂η′/∂θ_k)` of [`evaluate_survival_baseline`] in the coordinates of
/// [`survival_baseline_theta_from_config`]; `None` for the linear baseline.
pub fn baseline_offset_theta_partials(
    age: f64,
    cfg: &SurvivalBaselineConfig,
) -> Result<Option<Vec<(f64, f64)>>, String> {
    let Some(hazard) = BaselineHazard::new(age, cfg)? else {
        return Ok(None);
    };
    Ok(Some(match hazard {
        // `η = shape·ln t + 2(b − l) + ln 2` and `η′ = shape/t`, with `shape = e^l`.
        BaselineHazard::Weibull { shape, .. } => {
            vec![(2.0, 0.0), (shape * age.ln() - 2.0, shape / age)]
        }
        BaselineHazard::Gompertz {
            shape,
            makeham: None,
            ..
        } => vec![(1.0, 0.0), gompertz_shape_derivatives(age, shape)],
        BaselineHazard::Gompertz { .. } => {
            let (cumulative, instant) = hazard.at(age);
            if !(cumulative.is_finite() && cumulative > 0.0) {
                return Err(SurvivalConstructionError::DataValidationFailed {
                    reason: format!(
                        "survival baseline {hazard:?} has cumulative hazard {cumulative:e} at age \
                         {age:e}; it must be finite and positive"
                    ),
                }
                .into());
            }
            let slope = instant / cumulative;
            let inverse = 1.0 / cumulative;
            hazard
                .first(age)
                .into_iter()
                .map(|(cumulative_k, instant_k)| {
                    (
                        cumulative_k * inverse,
                        (instant_k - slope * cumulative_k) * inverse,
                    )
                })
                .collect()
        }
    }))
}

/// The θ-gradient of the unpenalized NLL at converged `β`, or `None` for the linear baseline.
///
/// By the envelope theorem θ acts through the offsets alone:
///
/// ```text
///   dNLL/dθ_k = Σᵢ r_X·∂η(t_exit)/∂θ_k + r_D·∂η′(t_exit)/∂θ_k
///                + r_E·∂η(t_entry)/∂θ_k + r_R·∂η(t_right)/∂θ_k
/// ```
///
/// with the residuals `∂NLL/∂offset` of `OffsetChannelResiduals`. The entry residual of a row
/// without delayed entry and the right residual of a row without an interval are exactly zero; their
/// ages are placeholders and are not evaluated.
pub fn baseline_chain_rule_gradient(
    age_entry: ndarray::ArrayView1<'_, f64>,
    age_exit: ndarray::ArrayView1<'_, f64>,
    age_right: ndarray::ArrayView1<'_, f64>,
    cfg: &SurvivalBaselineConfig,
    residuals: &crate::survival::OffsetChannelResiduals,
) -> Result<Option<Array1<f64>>, String> {
    let n = age_exit.len();
    let lengths = [
        age_entry.len(),
        age_right.len(),
        residuals.exit.len(),
        residuals.entry.len(),
        residuals.derivative.len(),
        residuals.right.len(),
    ];
    if lengths.iter().any(|&length| length != n) {
        return Err(format!(
            "baseline_chain_rule_gradient: length mismatch: {n} exit ages, and {lengths:?} entry \
             ages, right ages and exit, entry, derivative and right residuals"
        ));
    }
    let dim = match cfg.target {
        SurvivalBaselineTarget::Linear => return Ok(None),
        SurvivalBaselineTarget::Weibull | SurvivalBaselineTarget::Gompertz => 2,
        SurvivalBaselineTarget::GompertzMakeham => 3,
    };
    let partials = |age: f64| {
        baseline_offset_theta_partials(age, cfg)?
            .ok_or_else(|| "a parametric baseline has θ-partials".to_string())
    };
    let mut gradient = Array1::<f64>::zeros(dim);
    for i in 0..n {
        for (total, (eta, slope)) in gradient.iter_mut().zip(partials(age_exit[i])?) {
            *total += residuals.exit[i] * eta + residuals.derivative[i] * slope;
        }
        for (residual, age) in [
            (residuals.entry[i], age_entry[i]),
            (residuals.right[i], age_right[i]),
        ] {
            if residual != 0.0 {
                for (total, (eta, _)) in gradient.iter_mut().zip(partials(age)?) {
                    *total += residual * eta;
                }
            }
        }
    }
    Ok(Some(gradient))
}

/// `(q, q′)` of the probit index with `Φ(−q(t)) = exp(−H(t))`, or zeros for the linear baseline.
///
/// At the origin `q = −∞`. The survival surfaces set `S(0) = 1` themselves, so the offset is zero
/// there and a prediction grid may begin at the origin (#1024).
pub(crate) fn evaluate_survival_marginal_slope_baseline(
    age: f64,
    cfg: &SurvivalBaselineConfig,
) -> Result<(f64, f64), String> {
    if age == 0.0 {
        return Ok((0.0, 0.0));
    }
    match BaselineHazard::new(age, cfg)? {
        Some(hazard) => Ok(hazard.probit_point(age)?.value()),
        None => Ok((0.0, 0.0)),
    }
}

// ---------------------------------------------------------------------------
// Baseline offsets
// ---------------------------------------------------------------------------

/// How a family reads the baseline hazard as an additive time offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaselineOffsetScale {
    /// `ln H(t)` of the part of the hazard that the frailty multiplies. The rest, a Makeham
    /// background, enters the likelihood as unloaded components.
    LogCumulativeHazard(HazardLoading),
    /// The probit index `q(t)` with `Φ(−q) = exp(−H)`.
    Probit,
}

impl From<HazardLoading> for BaselineOffsetScale {
    fn from(loading: HazardLoading) -> Self {
        Self::LogCumulativeHazard(loading)
    }
}

/// The additive offset `evaluate` gives at each row's entry and exit, and its time derivative at
/// exit.
fn build_survival_offsets(
    age_entry: &Array1<f64>,
    age_exit: &Array1<f64>,
    evaluate: impl Fn(f64) -> Result<(f64, f64), String> + Sync,
) -> Result<(Array1<f64>, Array1<f64>, Array1<f64>), String> {
    if age_entry.len() != age_exit.len() {
        return Err(SurvivalConstructionError::IncompatibleDimensions {
            reason: "survival baseline offsets require matching entry/exit lengths".to_string(),
        }
        .into());
    }
    let rows = (0..age_exit.len())
        .into_par_iter()
        .map(|i| -> Result<[f64; 3], String> {
            let (entry_age, exit_age) = (age_entry[i], age_exit[i]);
            if !entry_age.is_finite() {
                return Err(SurvivalConstructionError::DataValidationFailed {
                    reason: format!("non-finite entry age at row {i}"),
                }
                .into());
            }
            // The likelihoods do not read the entry of a row that enters at the origin.
            let entry = if entry_age <= 0.0 {
                0.0
            } else {
                evaluate(entry_age)?.0
            };
            let (exit, derivative) = evaluate(exit_age)?;
            let exit_at_origin = exit_age == 0.0 && exit == f64::NEG_INFINITY;
            if !(entry.is_finite() && (exit.is_finite() || exit_at_origin) && derivative.is_finite())
            {
                return Err(SurvivalConstructionError::DataValidationFailed {
                    reason: format!("non-finite survival baseline offsets computed at row {i}"),
                }
                .into());
            }
            Ok([entry, exit, derivative])
        })
        .collect::<Result<Vec<_>, String>>()?;
    let column = |k: usize| rows.iter().map(|row| row[k]).collect::<Array1<f64>>();
    Ok((column(0), column(1), column(2)))
}

/// The offsets `(ln H(entry), ln H(exit), d ln H/dt(exit))` of the baseline `cfg`.
pub fn build_survival_baseline_offsets(
    age_entry: &Array1<f64>,
    age_exit: &Array1<f64>,
    cfg: &SurvivalBaselineConfig,
) -> Result<(Array1<f64>, Array1<f64>, Array1<f64>), String> {
    build_survival_offsets(age_entry, age_exit, |age| {
        evaluate_survival_baseline(age, cfg)
    })
}

/// The offsets `(q(entry), q(exit), dq/dt(exit))` of the baseline `cfg`, with `Φ(−q) = exp(−H)`.
pub(crate) fn build_survival_marginal_slope_baseline_offsets(
    age_entry: &Array1<f64>,
    age_exit: &Array1<f64>,
    cfg: &SurvivalBaselineConfig,
) -> Result<(Array1<f64>, Array1<f64>, Array1<f64>), String> {
    build_survival_offsets(age_entry, age_exit, |age| {
        evaluate_survival_marginal_slope_baseline(age, cfg)
    })
}

/// The additive time offsets at one point `θ` of a baseline chart, with their first (`n × d`) and
/// second (`n × d × d`) partials in `θ`.
///
/// `theta` is the caller's, bit for bit: `θ → config → θ` is not the identity in f64, and a family
/// compares the coordinates it was realized at with the outer point's bits (#2765).
#[derive(Clone, Debug)]
pub struct SurvivalBaselineOffsetGeometry {
    pub baseline_config: SurvivalBaselineConfig,
    pub theta: Array1<f64>,
    pub offset_entry: Array1<f64>,
    pub offset_exit: Array1<f64>,
    pub derivative_offset_exit: Array1<f64>,
    /// The offset at an interval's upper bound.
    pub offset_right: Array1<f64>,
    pub offset_entry_theta_first: Array2<f64>,
    pub offset_exit_theta_first: Array2<f64>,
    pub derivative_offset_exit_theta_first: Array2<f64>,
    pub offset_right_theta_first: Array2<f64>,
    pub offset_entry_theta_second: Array3<f64>,
    pub offset_exit_theta_second: Array3<f64>,
    pub derivative_offset_exit_theta_second: Array3<f64>,
    pub offset_right_theta_second: Array3<f64>,
    /// The background of a hazard the frailty loads in part.
    pub(crate) unloaded: Option<LatentSurvivalUnloadedGeometry>,
}

/// The unloaded (background, not frailty-modified) components of a
/// loaded/unloaded split at one chart point (#2714).
///
/// Every component is linear in the Makeham rate `m`: `M_U(t) = m·t` and
/// `h_U = m`. So along the chart axis `ln m` each component's partial is the
/// component itself, and no other axis moves them.
#[derive(Clone, Debug)]
pub(crate) struct LatentSurvivalUnloadedGeometry {
    /// The chart axis the components scale along (`ln m`).
    pub(crate) axis: usize,
    pub(crate) mass_entry: Array1<f64>,
    pub(crate) mass_exit: Array1<f64>,
    pub(crate) hazard_exit: Array1<f64>,
    /// Background mass at the interval upper bounds; zero when the fit reads no
    /// interval row.
    pub(crate) mass_right: Array1<f64>,
}

/// One offset channel over the rows: its values and its first and second partials. A coordinate the
/// jets do not have, the log of an unloaded background, moves no offset.
fn offset_channel(
    jets: &[BaselineJet],
    dim: usize,
    read: fn((f64, f64)) -> f64,
) -> (Array1<f64>, Array2<f64>, Array3<f64>) {
    let n = jets.len();
    let partial = |pair: Option<&(f64, f64)>| pair.map_or(0.0, |&pair| read(pair));
    (
        jets.iter().map(|jet| read(jet.value)).collect(),
        Array2::from_shape_fn((n, dim), |(row, k)| partial(jets[row].first.get(k))),
        Array3::from_shape_fn((n, dim, dim), |(row, k, l)| {
            partial(jets[row].second.get(k).and_then(|second| second.get(l)))
        }),
    )
}

/// A nonlinear baseline whose coordinates `θ` the outer optimizer selects together with `ρ`
/// (#2714, #3413).
///
/// Time designs, penalties, wiggle knots and constraints are prepared once, at the seed baseline.
/// Construction subtracts that baseline from the prepared offsets, and a candidate `θ` adds its own
/// to the frozen rest (the derivative guard, an offset of the user's). Only the offsets move with
/// `θ`, and the background of a hazard the frailty loads in part.
#[derive(Clone, Debug)]
pub struct SurvivalBaselineOffsetChart {
    age_entry: Array1<f64>,
    age_exit: Array1<f64>,
    age_right: Option<Array1<f64>>,
    target: SurvivalBaselineTarget,
    scale: BaselineOffsetScale,
    initial_theta: Array1<f64>,
    lower_theta: Array1<f64>,
    upper_theta: Array1<f64>,
    /// The rest of the entry, exit, exit-derivative and right offsets.
    fixed: [Array1<f64>; 4],
}

impl SurvivalBaselineOffsetChart {
    /// The chart of `initial_config` over offsets prepared at it, or `None` for the linear
    /// baseline, which has no coordinates. Without `age_right` the fit reads no interval, and
    /// `offset_right` does not move.
    pub fn new(
        age_entry: &Array1<f64>,
        age_exit: &Array1<f64>,
        age_right: Option<&Array1<f64>>,
        initial_config: &SurvivalBaselineConfig,
        scale: impl Into<BaselineOffsetScale>,
        offset_entry: &Array1<f64>,
        offset_exit: &Array1<f64>,
        derivative_offset_exit: &Array1<f64>,
        offset_right: &Array1<f64>,
    ) -> Result<Option<Self>, String> {
        let Some(initial_theta) = survival_baseline_theta_from_config(initial_config)? else {
            return Ok(None);
        };
        let n = age_exit.len();
        let lengths = [
            age_entry.len(),
            age_right.map_or(n, |ages| ages.len()),
            offset_entry.len(),
            offset_exit.len(),
            derivative_offset_exit.len(),
            offset_right.len(),
        ];
        if lengths.iter().any(|&length| length != n) {
            return Err(format!(
                "survival baseline chart length mismatch: {n} exit ages, and {lengths:?} entry \
                 ages, right ages and entry, exit, derivative and right offsets"
            ));
        }
        let fixed = [offset_entry, offset_exit, derivative_offset_exit, offset_right]
            .map(|offset| offset.clone());
        if fixed.iter().flatten().any(|value| !value.is_finite()) {
            return Err("survival baseline chart needs finite prepared offsets".to_string());
        }
        let (lower_theta, upper_theta) = survival_baseline_theta_domain(
            initial_config.target,
            &initial_theta,
            age_exit.view(),
        )?;
        let mut chart = Self {
            age_entry: age_entry.clone(),
            age_exit: age_exit.clone(),
            age_right: age_right.cloned(),
            target: initial_config.target,
            scale: scale.into(),
            initial_theta: initial_theta.clone(),
            lower_theta,
            upper_theta,
            fixed,
        };
        let seed = chart.baseline_geometry(initial_config, initial_theta)?;
        let [entry, exit, derivative, right] = &mut chart.fixed;
        *entry -= &seed.offset_entry;
        *exit -= &seed.offset_exit;
        *derivative -= &seed.derivative_offset_exit;
        *right -= &seed.offset_right;
        Ok(Some(chart))
    }

    pub(crate) fn initial_theta(&self) -> &Array1<f64> {
        &self.initial_theta
    }

    /// The finite domain of `θ`, from `survival_baseline_theta_domain`.
    pub(crate) fn theta_bounds(&self) -> (&Array1<f64>, &Array1<f64>) {
        (&self.lower_theta, &self.upper_theta)
    }

    /// The prepared offsets moved to the baseline at `theta`.
    pub fn evaluate(&self, theta: &Array1<f64>) -> Result<SurvivalBaselineOffsetGeometry, String> {
        let config = survival_baseline_config_from_theta(self.target, theta)?;
        let mut geometry = self.baseline_geometry(&config, theta.clone())?;
        let [entry, exit, derivative, right] = &self.fixed;
        geometry.offset_entry += entry;
        geometry.offset_exit += exit;
        geometry.derivative_offset_exit += derivative;
        geometry.offset_right += right;
        Ok(geometry)
    }

    /// The offsets of the baseline `config` alone, whose coordinates are `theta`.
    fn baseline_geometry(
        &self,
        config: &SurvivalBaselineConfig,
        theta: Array1<f64>,
    ) -> Result<SurvivalBaselineOffsetGeometry, String> {
        let (n, dim) = (self.age_exit.len(), theta.len());
        let mut loaded_config = config.clone();
        let mut background = None;
        if self.scale == BaselineOffsetScale::LogCumulativeHazard(HazardLoading::LoadedVsUnloaded) {
            if config.target != SurvivalBaselineTarget::GompertzMakeham {
                return Err(format!(
                    "HazardLoading::LoadedVsUnloaded requires --baseline-target gompertz-makeham, got {}",
                    survival_baseline_targetname(config.target)
                ));
            }
            loaded_config.target = SurvivalBaselineTarget::Gompertz;
            background = loaded_config.makeham.take();
        }
        let jets = |ages: &Array1<f64>, zero_at_origin: bool| {
            (0..n)
                .into_par_iter()
                .map(|row| -> Result<BaselineJet, String> {
                    let age = ages[row];
                    if age == 0.0 && zero_at_origin {
                        return Ok(BaselineJet::zero(dim));
                    }
                    let jet = match self.scale {
                        BaselineOffsetScale::LogCumulativeHazard(_) => {
                            log_cumulative_hazard_jet(age, &loaded_config)?
                        }
                        BaselineOffsetScale::Probit => BaselineHazard::new(age, &loaded_config)?
                            .ok_or_else(|| {
                                "a linear survival baseline has no θ geometry".to_string()
                            })?
                            .probit_jet(age)?,
                    };
                    if !jet.is_finite() {
                        return Err(format!(
                            "survival baseline {config:?} has a non-finite offset or θ-partial at \
                             age {age} (row {row})"
                        ));
                    }
                    Ok(jet)
                })
                .collect::<Result<Vec<_>, String>>()
        };
        // No likelihood reads the entry of a row that enters at the origin, and the probit families
        // anchor `S(0) = 1` themselves.
        let entry = jets(&self.age_entry, true)?;
        let exit = jets(&self.age_exit, self.scale == BaselineOffsetScale::Probit)?;
        let (offset_entry, offset_entry_theta_first, offset_entry_theta_second) =
            offset_channel(&entry, dim, |(offset, _)| offset);
        let (offset_exit, offset_exit_theta_first, offset_exit_theta_second) =
            offset_channel(&exit, dim, |(offset, _)| offset);
        let (
            derivative_offset_exit,
            derivative_offset_exit_theta_first,
            derivative_offset_exit_theta_second,
        ) = offset_channel(&exit, dim, |(_, derivative)| derivative);
        let (offset_right, offset_right_theta_first, offset_right_theta_second) =
            match &self.age_right {
                Some(ages) => offset_channel(&jets(ages, false)?, dim, |(offset, _)| offset),
                None => (
                    Array1::zeros(n),
                    Array2::zeros((n, dim)),
                    Array3::zeros((n, dim, dim)),
                ),
            };
        let unloaded = background.map(|makeham| LatentSurvivalUnloadedGeometry {
            axis: dim - 1,
            mass_entry: self.age_entry.mapv(|age| makeham * age),
            mass_exit: self.age_exit.mapv(|age| makeham * age),
            hazard_exit: Array1::from_elem(n, makeham),
            mass_right: self
                .age_right
                .as_ref()
                .map_or_else(|| Array1::zeros(n), |ages| ages.mapv(|age| makeham * age)),
        });
        Ok(SurvivalBaselineOffsetGeometry {
            baseline_config: config.clone(),
            theta,
            offset_entry,
            offset_exit,
            derivative_offset_exit,
            offset_right,
            offset_entry_theta_first,
            offset_exit_theta_first,
            derivative_offset_exit_theta_first,
            offset_right_theta_first,
            offset_entry_theta_second,
            offset_exit_theta_second,
            derivative_offset_exit_theta_second,
            offset_right_theta_second,
            unloaded,
        })
    }
}

/// The probit offsets of the baseline `cfg` with nothing frozen beside them, or `None` for the
/// linear baseline.
#[cfg(test)]
pub(crate) fn build_survival_marginal_slope_baseline_geometry(
    age_entry: &Array1<f64>,
    age_exit: &Array1<f64>,
    cfg: &SurvivalBaselineConfig,
) -> Result<Option<SurvivalBaselineOffsetGeometry>, String> {
    let zeros = Array1::zeros(age_exit.len());
    SurvivalBaselineOffsetChart::new(
        age_entry,
        age_exit,
        None,
        cfg,
        BaselineOffsetScale::Probit,
        &zeros,
        &zeros,
        &zeros,
        &zeros,
    )?
    .map(|chart| chart.baseline_geometry(cfg, chart.initial_theta.clone()))
    .transpose()
}

/// `(ln H, d ln H/dt)` with first and second partials.
fn log_cumulative_hazard_jet(
    age: f64,
    cfg: &SurvivalBaselineConfig,
) -> Result<BaselineJet, String> {
    let (first, second) = baseline_offset_theta_jets(age, cfg)?;
    Ok(BaselineJet {
        value: evaluate_survival_baseline(age, cfg)?,
        first,
        second,
    })
}

/// The first and second θ-partials of the log-cumulative-hazard baseline
/// offsets `(η = log H, o_D = h/H)` at one age, in the coordinates of
/// [`survival_baseline_theta_from_config`]: [`baseline_offset_theta_partials`]
/// and `log_cumulative_hazard_offset_theta_second_partials`, the jets the
/// transformation path's profile θ-Hessian contracts (#3201).
pub fn baseline_offset_theta_jets(
    age: f64,
    cfg: &SurvivalBaselineConfig,
) -> Result<(Vec<(f64, f64)>, Vec<Vec<(f64, f64)>>), String> {
    let first = baseline_offset_theta_partials(age, cfg)?
        .ok_or_else(|| "a baseline with no θ-parameters has no θ-jets".to_string())?;
    Ok((first, log_cumulative_hazard_offset_theta_second_partials(age, cfg)?))
}

/// Second partials `(∂²η/∂θ_k∂θ_l, ∂²o_D/∂θ_k∂θ_l)` of the log-cumulative-hazard
/// offsets `η = log H(t)` and `o_D = h(t)/H(t)` at one age, in the coordinates of
/// [`survival_baseline_theta_from_config`] (#2677). From the hazard's own first and
/// second partials, `η = log H` and `H·o_D = h` give
///
/// ```text
///   η_kl   = H_kl/H − H_k·H_l/H²,
///   o_D,kl = (h_kl − o_D·H_kl − o_D,l·H_k − o_D,k·H_l)/H,   o_D,k = (h_k − o_D·H_k)/H.
/// ```
fn log_cumulative_hazard_offset_theta_second_partials(
    age: f64,
    cfg: &SurvivalBaselineConfig,
) -> Result<Vec<Vec<(f64, f64)>>, String> {
    let BaselineJet {
        value: (cumulative, instant),
        first,
        second,
    } = BaselineHazard::new(age, cfg)?
        .ok_or_else(|| "a linear survival baseline has no θ geometry".to_string())?
        .jet(age);
    let rate = instant / cumulative;
    let rate_first: Vec<f64> = first
        .iter()
        .map(|&(cumulative_k, instant_k)| (instant_k - rate * cumulative_k) / cumulative)
        .collect();
    let dim = first.len();
    Ok((0..dim)
        .map(|k| {
            (0..dim)
                .map(|l| {
                    let (cumulative_k, _) = first[k];
                    let (cumulative_l, _) = first[l];
                    let (cumulative_kl, instant_kl) = second[k][l];
                    (
                        cumulative_kl / cumulative
                            - cumulative_k * cumulative_l / (cumulative * cumulative),
                        (instant_kl
                            - rate * cumulative_kl
                            - rate_first[l] * cumulative_k
                            - rate_first[k] * cumulative_l)
                            / cumulative,
                    )
                })
                .collect()
        })
        .collect())
}

pub fn location_scale_uses_probit_survival_baseline(inverse_link: Option<&InverseLink>) -> bool {
    matches!(
        inverse_link,
        Some(
            InverseLink::Standard(StandardLink::Probit)
                | InverseLink::LatentCLogLog(_)
                | InverseLink::BetaLogistic(_)
                | InverseLink::Mixture(_)
        )
    )
}

pub fn survival_derivative_guard_for_likelihood(likelihood_mode: SurvivalLikelihoodMode) -> f64 {
    match likelihood_mode {
        SurvivalLikelihoodMode::LocationScale
        | SurvivalLikelihoodMode::Latent
        | SurvivalLikelihoodMode::LatentBinary => DEFAULT_SURVIVAL_LOCATION_SCALE_DERIVATIVE_GUARD,
        SurvivalLikelihoodMode::MarginalSlope => DEFAULT_SURVIVAL_MARGINAL_SLOPE_DERIVATIVE_GUARD,
        SurvivalLikelihoodMode::Transformation | SurvivalLikelihoodMode::Weibull => 0.0,
    }
}

pub fn build_survival_time_offsets_for_likelihood(
    age_entry: &Array1<f64>,
    age_exit: &Array1<f64>,
    baseline_cfg: &SurvivalBaselineConfig,
    likelihood_mode: SurvivalLikelihoodMode,
    inverse_link: Option<&InverseLink>,
) -> Result<(Array1<f64>, Array1<f64>, Array1<f64>), String> {
    if likelihood_mode == SurvivalLikelihoodMode::MarginalSlope
        || (likelihood_mode == SurvivalLikelihoodMode::LocationScale
            && location_scale_uses_probit_survival_baseline(inverse_link))
    {
        build_survival_marginal_slope_baseline_offsets(age_entry, age_exit, baseline_cfg)
    } else {
        build_survival_baseline_offsets(age_entry, age_exit, baseline_cfg)
    }
}

pub fn add_survival_time_derivative_guard_offset(
    age_entry: &Array1<f64>,
    age_exit: &Array1<f64>,
    anchor_time: f64,
    derivative_guard: f64,
    eta_offset_entry: &mut Array1<f64>,
    eta_offset_exit: &mut Array1<f64>,
    derivative_offset_exit: &mut Array1<f64>,
) -> Result<(), String> {
    if derivative_guard <= 0.0 {
        return Ok(());
    }
    let n = age_entry.len();
    if age_exit.len() != n
        || eta_offset_entry.len() != n
        || eta_offset_exit.len() != n
        || derivative_offset_exit.len() != n
    {
        return Err(SurvivalConstructionError::IncompatibleDimensions {
            reason: "survival derivative-guard offset lengths must match".to_string(),
        }
        .into());
    }
    for i in 0..n {
        eta_offset_entry[i] += derivative_guard * (age_entry[i] - anchor_time);
        eta_offset_exit[i] += derivative_guard * (age_exit[i] - anchor_time);
        derivative_offset_exit[i] += derivative_guard;
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub(crate) struct LatentSurvivalBaselineOffsets {
    pub loaded_eta_entry: Array1<f64>,
    pub loaded_eta_exit: Array1<f64>,
    pub loaded_derivative_exit: Array1<f64>,
    pub unloaded_mass_entry: Array1<f64>,
    pub unloaded_mass_exit: Array1<f64>,
    pub unloaded_hazard_exit: Array1<f64>,
}

pub(crate) fn build_latent_survival_baseline_offsets(
    age_entry: &Array1<f64>,
    age_exit: &Array1<f64>,
    cfg: &SurvivalBaselineConfig,
    loading: HazardLoading,
) -> Result<LatentSurvivalBaselineOffsets, String> {
    if age_entry.len() != age_exit.len() {
        return Err(
            "latent survival baseline offsets require matching entry/exit lengths".to_string(),
        );
    }

    let n = age_entry.len();

    // Per-row 6-tuple is independent. Evaluate in parallel into a Vec and then
    // unpack into the six Array1 outputs in original order.
    let rows: Vec<[f64; 6]> = (0..n)
        .into_par_iter()
        .map(|i| -> Result<[f64; 6], String> {
            let entry = age_entry[i];
            let exit = age_exit[i];
            if !entry.is_finite()
                || !exit.is_finite()
                || entry <= 0.0
                || exit <= 0.0
                || exit < entry
            {
                return Err(format!(
                    "latent survival baseline offsets require finite positive entry/exit ages with exit >= entry (row {})",
                    i + 1
                ));
            }
            match loading {
                HazardLoading::Full => {
                    let (eta_entry, _) = evaluate_survival_baseline(entry, cfg)?;
                    let (eta_exit, derivative_exit) = evaluate_survival_baseline(exit, cfg)?;
                    Ok([eta_entry, eta_exit, derivative_exit, 0.0, 0.0, 0.0])
                }
                HazardLoading::LoadedVsUnloaded => {
                    if cfg.target != SurvivalBaselineTarget::GompertzMakeham {
                        return Err(format!(
                            "HazardLoading::LoadedVsUnloaded requires --baseline-target gompertz-makeham, got {}",
                            survival_baseline_targetname(cfg.target)
                        ));
                    }
                    let rate = cfg.rate.ok_or_else(|| {
                        "gompertz-makeham latent survival is missing baseline rate".to_string()
                    })?;
                    let shape = cfg.shape.ok_or_else(|| {
                        "gompertz-makeham latent survival is missing baseline shape".to_string()
                    })?;
                    let makeham = cfg.makeham.ok_or_else(|| {
                        "gompertz-makeham latent survival is missing baseline makeham".to_string()
                    })?;
                    let (loaded_entry, _) = gompertz_hazard_components(entry, rate, shape);
                    let (loaded_exit, loaded_hazard) = gompertz_hazard_components(exit, rate, shape);
                    if !(loaded_entry.is_finite()
                        && loaded_entry > 0.0
                        && loaded_exit.is_finite()
                        && loaded_exit > 0.0
                        && loaded_hazard.is_finite()
                        && loaded_hazard > 0.0)
                    {
                        return Err(format!(
                            "gompertz-makeham latent loaded component produced a non-positive or non-finite hazard decomposition at row {}",
                            i + 1
                        ));
                    }
                    Ok([
                        loaded_entry.ln(),
                        loaded_exit.ln(),
                        loaded_hazard / loaded_exit,
                        makeham * entry,
                        makeham * exit,
                        makeham,
                    ])
                }
            }
        })
        .collect::<Result<Vec<_>, String>>()?;

    let mut loaded_eta_entry = Array1::<f64>::zeros(n);
    let mut loaded_eta_exit = Array1::<f64>::zeros(n);
    let mut loaded_derivative_exit = Array1::<f64>::zeros(n);
    let mut unloaded_mass_entry = Array1::<f64>::zeros(n);
    let mut unloaded_mass_exit = Array1::<f64>::zeros(n);
    let mut unloaded_hazard_exit = Array1::<f64>::zeros(n);
    for (i, row) in rows.into_iter().enumerate() {
        loaded_eta_entry[i] = row[0];
        loaded_eta_exit[i] = row[1];
        loaded_derivative_exit[i] = row[2];
        unloaded_mass_entry[i] = row[3];
        unloaded_mass_exit[i] = row[4];
        unloaded_hazard_exit[i] = row[5];
    }

    Ok(LatentSurvivalBaselineOffsets {
        loaded_eta_entry,
        loaded_eta_exit,
        loaded_derivative_exit,
        unloaded_mass_entry,
        unloaded_mass_exit,
        unloaded_hazard_exit,
    })
}

// ---------------------------------------------------------------------------
// Time wiggle construction
// ---------------------------------------------------------------------------

pub fn build_survival_timewiggle_derivative_design(
    eta_exit: &Array1<f64>,
    derivative_exit: &Array1<f64>,
    knots: &Array1<f64>,
    degree: usize,
) -> Result<Array2<f64>, String> {
    let mut design_derivative_exit =
        monotone_wiggle_basis_with_derivative_order(eta_exit.view(), knots, degree, 1)?;
    for i in 0..design_derivative_exit.nrows() {
        let chain = derivative_exit[i];
        for j in 0..design_derivative_exit.ncols() {
            design_derivative_exit[[i, j]] *= chain;
        }
    }
    Ok(design_derivative_exit)
}

/// Build the dynamic "baseline as prior" timewiggle runtime.
///
/// The baseline offsets are used only to initialize the wiggle knot placement
/// on a stable scalar scale.  The exact survival family evaluates the resulting
/// monotone wiggle dynamically on the current time predictor h0(t):
///
///   h(t) = g(h0(t)),   g(z) = z + w(z).
///
/// No fixed `B(eta_baseline)` design is constructed here.
pub fn build_survival_timewiggle_from_baseline(
    eta_entry: &Array1<f64>,
    eta_exit: &Array1<f64>,
    derivative_exit: &Array1<f64>,
    cfg: &LinkWiggleFormulaSpec,
) -> Result<SurvivalTimeWiggleBuild, String> {
    if eta_entry.len() != eta_exit.len() || eta_exit.len() != derivative_exit.len() {
        return Err(
            "baseline-timewiggle requires matching entry/exit/derivative lengths".to_string(),
        );
    }
    // Guard: if baseline offsets are all zero (linear baseline), the timewiggle
    // construction is degenerate — it adds only a constant, not time-varying structure.
    // "All zero" is the LINEAR baseline, whose offsets are exact zeros: that
    // baseline contributes `η = 0` and `∂η/∂t = 0` at every row by construction,
    // not by cancellation. An offset that is nonzero at all is time-varying
    // structure the warp can index, so the test is exact.
    let all_zero = eta_entry
        .iter()
        .chain(eta_exit.iter())
        .chain(derivative_exit.iter())
        .all(|&v| v == 0.0);
    if all_zero {
        return Err(
            "timewiggle requires a non-linear scalar survival baseline target; \
             the provided baseline offsets are all zero (linear baseline)"
                .to_string(),
        );
    }
    let n = eta_exit.len();
    let mut seed = Array1::<f64>::zeros(2 * n);
    for i in 0..n {
        seed[i] = eta_entry[i];
        seed[n + i] = eta_exit[i];
    }
    // Use the smallest requested derivative order as the primary exact
    // function-space roughness so the fitted penalty system matches the public
    // formula exactly, including the slope (`order = 1`) case.
    let (primary_order, extra_orders) = split_wiggle_penalty_orders(2, &cfg.penalty_orders)?;
    let mut derivative_orders = Vec::with_capacity(1 + extra_orders.len());
    derivative_orders.push(primary_order);
    derivative_orders.extend(extra_orders);
    // A FIXED-index warp: `h = h_base + B(h_base)·β_w` composes onto the
    // BASELINE offsets, which are computed from time and do not move with β. So
    // the evaluation point never crosses a knot during a solve and the boundary
    // knot's multiplicity is invisible — this block keeps the clamped generator
    // rather than the simple-ended warp one (gam#2695).
    let knots = gam_terms::basis::initializewiggle_knots_from_seed(
        seed.view(),
        cfg.degree,
        cfg.num_internal_knots,
    )?;
    // One assembly for the WHOLE order list (gam#2647). The gauge-closure
    // coordinate is a property of the assembled set, so building the primary
    // order and appending the rest would decide it on a partial set.
    let combined_block = crate::wiggle::buildwiggle_block_input_from_orders(
        seed.view(),
        &knots,
        cfg.degree,
        &derivative_orders,
        cfg.double_penalty,
    )?;
    let ncols = combined_block.design.ncols();
    Ok(SurvivalTimeWiggleBuild {
        nullspace_dims: combined_block.nullspace_dims.clone(),
        penalties: {
            combined_block
                .penalties
                .into_iter()
                .map(|ps| ps.to_global(ncols))
                .collect()
        },
        knots,
        degree: cfg.degree,
        ncols,
    })
}

pub(crate) fn append_zero_tail_columns(
    x_entry: &mut DesignMatrix,
    x_exit: &mut DesignMatrix,
    x_derivative: &mut DesignMatrix,
    tail_cols: usize,
) {
    if tail_cols == 0 {
        return;
    }
    // Wiggle tail columns are dense, so materialize everything to dense.
    // This only runs once at construction time when time-wiggles are active.
    fn append_dense(dm: &mut DesignMatrix, tail: usize) {
        let old = dm.to_dense();
        let n = old.nrows();
        let p_base = old.ncols();
        let mut out = Array2::<f64>::zeros((n, p_base + tail));
        out.slice_mut(s![.., 0..p_base]).assign(&old);
        *dm = DesignMatrix::Dense(DenseDesignMatrix::from(out));
    }
    append_dense(x_entry, tail_cols);
    append_dense(x_exit, tail_cols);
    append_dense(x_derivative, tail_cols);
}

// ---------------------------------------------------------------------------
// Time-varying covariate template
// ---------------------------------------------------------------------------

/// Which follow-up time a time-margin basis is evaluated at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TimeMarginAbscissa {
    /// An entry time. A row entering at the origin
    /// (`age ≤ ENTRY_AT_ORIGIN_THRESHOLD`) carries no entry term in the
    /// likelihood (`entry_active = false` in `survival::base`), so it has no
    /// log-time either: its basis rows are zero.
    Entry,
    /// An exit or prediction time, which the likelihood always evaluates: it
    /// must be finite and positive, and anything else is a domain error.
    Exit,
}

/// `ln t` for every exit or prediction time, refusing a time the log has no
/// value for.
fn exit_log_times(
    times: ndarray::ArrayView1<'_, f64>,
    context: &str,
) -> Result<Array1<f64>, String> {
    let mut out = Array1::<f64>::zeros(times.len());
    for (row, &t) in times.iter().enumerate() {
        if !t.is_finite() || t <= 0.0 {
            return Err(format!(
                "{context}: survival times must be finite and positive, but row {row} has {t}"
            ));
        }
        out[row] = t.ln();
    }
    Ok(out)
}

/// `ln t` for every entry time that has one; an origin entry (the same rule
/// `survival::base` uses to switch the entry term off) has none.
fn entry_log_times(times: ndarray::ArrayView1<'_, f64>) -> Vec<Option<f64>> {
    times
        .iter()
        .map(|&t| (t > crate::survival::base::ENTRY_AT_ORIGIN_THRESHOLD).then(|| t.ln()))
        .collect()
}

fn time_margin_log_times(
    times: ndarray::ArrayView1<'_, f64>,
    abscissa: TimeMarginAbscissa,
    context: &str,
) -> Result<Vec<Option<f64>>, String> {
    match abscissa {
        TimeMarginAbscissa::Entry => Ok(entry_log_times(times)),
        TimeMarginAbscissa::Exit => {
            Ok(exit_log_times(times, context)?.iter().map(|&t| Some(t)).collect())
        }
    }
}

/// The log-time B-splines on `knots`, or a derivative of them, at the rows that
/// have a log-time; the rows without one (origin entries) are zero.
fn time_margin_rows(
    log_times: &[Option<f64>],
    knots: ndarray::ArrayView1<'_, f64>,
    degree: usize,
    options: BasisOptions,
    context: &str,
) -> Result<Array2<f64>, String> {
    let present: Array1<f64> = log_times.iter().copied().flatten().collect();
    let (rows, _) =
        create_basis::<Dense>(present.view(), KnotSource::Provided(knots), degree, options)
            .map_err(|e| format!("{context}: {e}"))?;
    let mut out = Array2::zeros((log_times.len(), rows.ncols()));
    let targets = out.outer_iter_mut().zip(log_times);
    for ((mut target, _), row) in targets.filter(|(_, t)| t.is_some()).zip(rows.outer_iter()) {
        target.assign(&row);
    }
    Ok(out)
}

/// `d/dt` of [`time_margin_rows`]: the derivative in `log t` over `t`. An
/// origin entry keeps its zero row, where `1/t` is not finite.
fn time_margin_tangent_rows(
    log_times: &[Option<f64>],
    times: ndarray::ArrayView1<'_, f64>,
    knots: ndarray::ArrayView1<'_, f64>,
    degree: usize,
    context: &str,
) -> Result<Array2<f64>, String> {
    let order = BasisOptions::first_derivative();
    let mut out = time_margin_rows(log_times, knots, degree, order, context)?;
    for ((mut row, log_time), &time) in out.outer_iter_mut().zip(log_times).zip(times) {
        if log_time.is_some() {
            row *= 1.0 / time;
        }
    }
    Ok(out)
}

/// Build a time-varying covariate block by tensoring the covariate design
/// with a 1D B-spline basis on log(time).
pub fn build_time_varying_survival_covariate_template(
    age_entry: &Array1<f64>,
    age_exit: &Array1<f64>,
    time_k: usize,
    time_degree: usize,
    block_name: &str,
) -> Result<SurvivalCovariateTermBlockTemplate, String> {
    if time_k < time_degree + 1 {
        return Err(format!(
            "--{block_name}-time-k must be >= degree + 1 = {}, got {time_k}",
            time_degree + 1
        ));
    }
    let knots = BSplineKnotSpec::Automatic {
        num_internal_knots: time_k - (time_degree + 1),
        placement: gam_terms::basis::BSplineKnotPlacement::Quantile,
        adaptive: false,
    };
    time_margin_template(age_entry, age_exit, time_degree, knots, block_name)
}

/// Replay a fit-time threshold/log-scale time margin from its resolved knots.
/// Prediction and saved ALO use this path so the prediction sample can never
/// move the spline basis by re-estimating quantile knots.
pub(crate) fn replay_time_varying_survival_covariate_template(
    age_entry: &Array1<f64>,
    age_exit: &Array1<f64>,
    time_basis: &SurvivalCovariateTimeBasis,
    block_name: &str,
) -> Result<SurvivalCovariateTermBlockTemplate, String> {
    let knots = BSplineKnotSpec::Provided(Array1::from_vec(time_basis.knots.clone()));
    time_margin_template(age_entry, age_exit, time_basis.degree, knots, block_name)
}

/// The slope block's follow-up margin evaluated at arbitrary times
/// (gam#2765, gam#2767).
///
/// The margin is a B-spline in `log t` on the fit's own knots. At fit time the
/// knots are placed by quantile and the design is a by-product of that build; at
/// prediction time the knots are read back from the saved model and the SAME
/// spec is re-evaluated, so a prediction sample can never move the basis. This
/// is the only B-spline evaluation on the slope time axis, so the batch
/// replay below and the per-`(row, t)` survival-curve replay cannot disagree
/// about which basis they are asking for.
pub(crate) struct SlopeTimeMarginRows {
    pub value: Array2<f64>,
    pub derivative: Array2<f64>,
}

pub(crate) fn slope_time_margin_rows(
    time_basis: &SurvivalCovariateTimeBasis,
    times: ndarray::ArrayView1<'_, f64>,
    abscissa: TimeMarginAbscissa,
) -> Result<SlopeTimeMarginRows, String> {
    let log_times = time_margin_log_times(times, abscissa, "slope time margin")?;
    let knots = ndarray::ArrayView1::from(&time_basis.knots);
    let (degree, context) = (time_basis.degree, "failed to replay the slope time margin");
    let value = time_margin_rows(&log_times, knots, degree, BasisOptions::value(), context)?;
    let derivative = time_margin_tangent_rows(&log_times, times, knots, degree, context)?;
    Ok(SlopeTimeMarginRows { value, derivative })
}

/// All three follow-up channels of a slope block, replayed from the saved
/// margin (gam#2765, gam#2767).
///
/// The row program reads the slope at three places — the row's entry time, its
/// exit time, and the exit-time rate — because the likelihood is
/// `log S(t₁) − log S(t₀)` and an event row also carries `log η′(t₁)`. Any
/// consumer that re-evaluates that program off a saved model (the leave-one-out
/// replay, above all) needs all three; handing it the exit design alone would
/// silently evaluate a time-CONSTANT slope, which is a different model.
pub struct SlopeFollowUpReplayDesigns {
    pub entry: DesignMatrix,
    pub exit: DesignMatrix,
    pub derivative_exit: DesignMatrix,
}

/// Replay every follow-up channel of a slope block from its saved margin.
pub fn replay_slope_follow_up_designs(
    age_entry: &Array1<f64>,
    age_exit: &Array1<f64>,
    time_basis: &SurvivalCovariateTimeBasis,
    covariate_design: &DesignMatrix,
) -> Result<SlopeFollowUpReplayDesigns, String> {
    if age_entry.len() != age_exit.len() {
        return Err(format!(
            "slope follow-up replay has {} entry rows against {} exit rows",
            age_entry.len(),
            age_exit.len(),
        ));
    }
    let entry_rows =
        slope_time_margin_rows(time_basis, age_entry.view(), TimeMarginAbscissa::Entry)?;
    let exit_rows = slope_time_margin_rows(time_basis, age_exit.view(), TimeMarginAbscissa::Exit)?;
    if covariate_design.nrows() != exit_rows.value.nrows() {
        return Err(format!(
            "slope follow-up replay has {} covariate rows against {} time rows",
            covariate_design.nrows(),
            exit_rows.value.nrows(),
        ));
    }
    if covariate_design.ncols() == 0 || exit_rows.value.ncols() == 0 {
        return Err(format!(
            "a follow-up-varying slope needs a non-empty tensor product, got {}x{}",
            covariate_design.ncols(),
            exit_rows.value.ncols(),
        ));
    }
    let kron = |basis: &Array2<f64>| {
        crate::survival::location_scale::rowwise_kronecker(covariate_design, basis)
    };
    Ok(SlopeFollowUpReplayDesigns {
        entry: kron(&entry_rows.value),
        exit: kron(&exit_rows.value),
        derivative_exit: kron(&exit_rows.derivative),
    })
}

/// The follow-up margin of the block `block_name`: the B-splines in `log t` on `knots` at entry and
/// exit, their time derivative at exit, and their penalties.
fn time_margin_template(
    age_entry: &Array1<f64>,
    age_exit: &Array1<f64>,
    time_degree: usize,
    knots: BSplineKnotSpec,
    block_name: &str,
) -> Result<SurvivalCovariateTermBlockTemplate, String> {
    if age_entry.len() != age_exit.len() {
        return Err(format!(
            "{block_name} time-margin entry/exit row mismatch: {} versus {}",
            age_entry.len(),
            age_exit.len()
        ));
    }
    let margin = build_bspline_basis_1d(
        exit_log_times(age_exit.view(), block_name)?.view(),
        &BSplineBasisSpec {
            degree: time_degree,
            penalty_order: 2,
            knotspec: knots,
            double_penalty: false,
            identifiability: BSplineIdentifiability::None,
            boundary: OneDimensionalBoundary::Open,
            boundary_conditions: BSplineBoundaryConditions::default(),
        },
    )
    .map_err(|e| format!("failed to build {block_name} time-margin B-spline basis: {e}"))?;
    let BasisMetadata::Curve { functions: CurveFunctions::Open { knots, .. }, .. } =
        margin.metadata
    else {
        return Err(format!(
            "{block_name} time-margin basis returned unexpected metadata type"
        ));
    };
    let time_design_exit = margin.design.to_dense();
    let mut time_penalties: Vec<_> = margin
        .active_penalties
        .into_iter()
        .map(|penalty| penalty.matrix)
        .collect();
    let log_entry = entry_log_times(age_entry.view());
    let log_exit = time_margin_log_times(age_exit.view(), TimeMarginAbscissa::Exit, block_name)?;
    let time_design_entry = time_margin_rows(
        &log_entry,
        knots.view(),
        time_degree,
        BasisOptions::value(),
        &format!("failed to evaluate {block_name} time-margin basis at entry"),
    )?;
    let time_design_derivative_exit = time_margin_tangent_rows(
        &log_exit,
        age_exit.view(),
        knots.view(),
        time_degree,
        &format!("failed to evaluate {block_name} time-margin derivative at exit"),
    )?;
    // The roughness `∫ f″(u)² du` the basis builder ships leaves `{1, u}`
    // unpenalized (`u = log t`), so a linear drift of the block along follow-up
    // is never shrunk and no smoothing parameter can take the block back to one
    // that does not move along follow-up (SPEC rules 12, 14). `∫ f′(u)² du` over
    // the same modeling interval is the functional whose null space is exactly
    // the constants: beside the roughness, the joint null is the time-constant
    // block, and its constant stays unpenalized. Frobenius-normalized, as the
    // builder normalizes the roughness (#1365).
    let mut drift = bspline_derivative_penalty_matrix(knots.view(), time_degree, 1)
        .map_err(|e| format!("failed to build {block_name} time-margin drift penalty: {e}"))?;
    let drift_norm = drift.iter().map(|value| value * value).sum::<f64>().sqrt();
    if !(drift_norm.is_finite() && drift_norm > 0.0) {
        return Err(format!(
            "{block_name} time-margin drift penalty has Frobenius norm {drift_norm}"
        ));
    }
    drift.mapv_inplace(|value| value / drift_norm);
    time_penalties.push(drift);
    let time_gram =
        crate::survival::time_margin_metric::time_margin_mean_gram(&knots, time_degree, block_name)?;

    Ok(SurvivalCovariateTermBlockTemplate::TimeVarying {
        time_basis: SurvivalCovariateTimeBasis {
            degree: time_degree,
            knots: knots.to_vec(),
        },
        time_basis_entry: time_design_entry,
        time_basis_exit: time_design_exit,
        time_basis_derivative_exit: time_design_derivative_exit,
        time_penalties,
        time_gram,
    })
}

#[cfg(test)]
mod baseline_tests;
#[cfg(test)]
mod time_basis_tests;
