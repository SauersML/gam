//! Matrix-level effect and contrast inference.
//!
//! This module owns the statistical kernel shared by difference-smooth,
//! partial-dependence, and other linear-contrast reports.  Callers supply a
//! coefficient vector, its covariance, a contrast design, and the fit's
//! [`IntervalReference`] (the law of the standardized pivot).  Presentation
//! layers only marshal the resulting typed report.

use faer::Side;
use gam_linalg::faer_ndarray::FaerEigh;
use crate::interval_reference::IntervalReference;
use gam_math::quantile::quantile_from_sorted;
use gam_models::fit_orchestration::{FitFailure, WorkflowError};
use gam_solve::estimate::UnifiedFitResult;
use gam_solve::model_types::InferenceCovarianceMode;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use statrs::function::gamma::gamma_lr;
use std::error::Error;
use std::fmt;

/// Default confidence level for effect bands.
pub(crate) const DEFAULT_BAND_LEVEL: f64 = 0.95;
/// Default deterministic random seed for simultaneous bands.
pub const DEFAULT_SIMULATION_SEED: u64 = 12_345;

/// Target Monte Carlo error of a simultaneous band's attained miss rate,
/// relative to the nominal miss rate `alpha = 1 - level`.
///
/// A simulated band's critical value is the `ceil(level * N)`-th order statistic
/// of `N` simulated suprema, so its attained coverage `F(c_hat)` is exactly
/// `Beta(k, N + 1 - k)` for the supremum's continuous CDF `F`, whatever the grid
/// or covariance: mean `level` and standard deviation `sqrt(level * alpha / N)`
/// to first order. Asking that standard deviation to be this fraction of
/// `alpha` fixes `N` (see [`simultaneous_band_simulations`]); at 5%, two Monte
/// Carlo standard deviations keep the attained miss rate within a tenth of
/// nominal.
pub const SIMULTANEOUS_BAND_RELATIVE_MC_ERROR: f64 = 0.05;

/// Monte Carlo draw count whose attained-coverage standard deviation is
/// [`SIMULTANEOUS_BAND_RELATIVE_MC_ERROR`] times the nominal miss rate:
/// `N = ceil(level / (alpha * delta^2))`, which is 7,600 draws at 95% and
/// 39,600 at 99%.
pub fn simultaneous_band_simulations(level: f64) -> Result<usize, EffectError> {
    validate_level(level)?;
    let miss_rate = 1.0 - level;
    let delta = SIMULTANEOUS_BAND_RELATIVE_MC_ERROR;
    let draws = (level / (miss_rate * delta * delta)).ceil();
    if !draws.is_finite() || draws > usize::MAX as f64 {
        return Err(EffectError::InvalidLevel { level });
    }
    Ok(draws as usize)
}

fn validate_level(level: f64) -> Result<(), EffectError> {
    if !level.is_finite() || !(0.0..1.0).contains(&level) || level == 0.0 {
        return Err(EffectError::InvalidLevel { level });
    }
    Ok(())
}

/// The coefficient covariance definition used by an effect report.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CovarianceSource {
    /// Conditional Bayesian covariance with smoothing parameters fixed (`Vb`).
    Conditional,
    /// Bayesian covariance including smoothing-parameter uncertainty (`Vp`).
    SmoothingCorrected,
}

impl fmt::Display for CovarianceSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Conditional => "conditional",
            Self::SmoothingCorrected => "smoothing-corrected",
        })
    }
}

/// A covariance borrowed from a fit together with its exact provenance.
#[derive(Clone, Copy, Debug)]
pub struct SelectedCovariance<'a> {
    pub source: CovarianceSource,
    pub matrix: ArrayView2<'a, f64>,
}

/// Select a coefficient covariance from a unified fit under an explicit policy.
///
/// The requested source is exact: absence is an error and no other covariance
/// definition is substituted. [`SelectedCovariance::source`] records the
/// resolved provenance.
pub fn select_covariance<'a>(
    fit: &'a UnifiedFitResult,
    source: CovarianceSource,
) -> Result<SelectedCovariance<'a>, EffectError> {
    let matrix =
        covariance_by_source(fit, source).ok_or(EffectError::MissingCovariance { source })?;

    Ok(SelectedCovariance {
        source,
        matrix: matrix.view(),
    })
}

/// Select the covariance the fit PUBLISHES (gam#2779): smoothing-corrected
/// whenever the fit carries it, conditional when the correction is typed
/// unavailable (e.g. a smoothing parameter certified at its infinite rail).
/// This is the default for every band surface, so one fitted object prices
/// its `summary()` standard errors and its effect bands from the same matrix;
/// [`SelectedCovariance::source`] names which one was used.
pub fn select_published_covariance(
    fit: &UnifiedFitResult,
) -> Result<SelectedCovariance<'_>, EffectError> {
    let source = match fit.published_covariance_mode() {
        InferenceCovarianceMode::SmoothingCorrected => CovarianceSource::SmoothingCorrected,
        InferenceCovarianceMode::Conditional => CovarianceSource::Conditional,
    };
    select_covariance(fit, source)
}

fn covariance_by_source(fit: &UnifiedFitResult, source: CovarianceSource) -> Option<&Array2<f64>> {
    match source {
        CovarianceSource::Conditional => fit.beta_covariance(),
        CovarianceSource::SmoothingCorrected => fit.beta_covariance_corrected(),
    }
}

/// Configuration for a pointwise confidence band.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PointwiseBandOptions {
    pub level: f64,
}

impl Default for PointwiseBandOptions {
    fn default() -> Self {
        Self {
            level: DEFAULT_BAND_LEVEL,
        }
    }
}

/// Configuration for a simulated simultaneous confidence band.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SimultaneousBandOptions {
    pub level: f64,
    pub simulations: usize,
    pub seed: u64,
}

impl SimultaneousBandOptions {
    /// A band at `level` with the Monte Carlo size its target error implies.
    pub fn at_level(level: f64) -> Result<Self, EffectError> {
        Ok(Self {
            level,
            simulations: simultaneous_band_simulations(level)?,
            seed: DEFAULT_SIMULATION_SEED,
        })
    }
}

/// Confidence-band procedure for a linear effect curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum BandOptions {
    /// Independent marginal intervals at each contrast row, priced off the
    /// fit's [`IntervalReference`].
    Pointwise(PointwiseBandOptions),
    /// A common critical value calibrated from the supremum of the standardized
    /// effect curve: Gaussian for a known scale, multivariate-t for an
    /// estimated one.
    Simultaneous(SimultaneousBandOptions),
}

impl Default for BandOptions {
    fn default() -> Self {
        Self::Pointwise(PointwiseBandOptions::default())
    }
}

/// A matrix-level effect report, with one entry per contrast-design row.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct EffectReport {
    pub center: Array1<f64>,
    pub se: Array1<f64>,
    pub lower: Array1<f64>,
    pub upper: Array1<f64>,
    pub critical: f64,
}

/// Typed failures from covariance selection or effect-band construction.
#[derive(Clone, Debug, PartialEq)]
pub enum EffectError {
    MissingCovariance {
        source: CovarianceSource,
    },
    EmptyCoefficients,
    EmptyContrastDesign,
    InvalidLevel {
        level: f64,
    },
    InvalidSimulationCount,
    InvalidDegreesOfFreedom {
        degrees_of_freedom: f64,
    },
    CovarianceShape {
        rows: usize,
        columns: usize,
        expected: usize,
    },
    ContrastShape {
        columns: usize,
        expected: usize,
    },
    NonFiniteInput {
        input: &'static str,
    },
    NonSymmetricCovariance {
        row: usize,
        column: usize,
        difference: f64,
        tolerance: f64,
    },
    IndefiniteCovariance {
        matrix: &'static str,
        minimum_eigenvalue: f64,
        tolerance: f64,
    },
    Eigendecomposition {
        matrix: &'static str,
        detail: String,
    },
    ReferenceQuantile {
        detail: String,
    },
}

impl fmt::Display for EffectError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingCovariance { source } => {
                write!(formatter, "fit has no {source} coefficient covariance")
            }
            Self::EmptyCoefficients => {
                formatter.write_str("beta must contain at least one coefficient")
            }
            Self::EmptyContrastDesign => {
                formatter.write_str("contrast design must contain at least one row")
            }
            Self::InvalidLevel { level } => {
                write!(
                    formatter,
                    "confidence level must be finite and in (0, 1), got {level}"
                )
            }
            Self::InvalidSimulationCount => {
                formatter.write_str("simultaneous-band simulation count must be positive")
            }
            Self::InvalidDegreesOfFreedom { degrees_of_freedom } => write!(
                formatter,
                "Student-t band reference needs finite positive degrees of freedom, got {degrees_of_freedom}"
            ),
            Self::CovarianceShape {
                rows,
                columns,
                expected,
            } => write!(
                formatter,
                "covariance must have shape {expected}x{expected}, got {rows}x{columns}"
            ),
            Self::ContrastShape { columns, expected } => write!(
                formatter,
                "contrast design must have {expected} columns, got {columns}"
            ),
            Self::NonFiniteInput { input } => {
                write!(formatter, "{input} contains a non-finite value")
            }
            Self::NonSymmetricCovariance {
                row,
                column,
                difference,
                tolerance,
            } => write!(
                formatter,
                "covariance is not symmetric at ({row}, {column}): absolute difference {difference:e} exceeds tolerance {tolerance:e}"
            ),
            Self::IndefiniteCovariance {
                matrix,
                minimum_eigenvalue,
                tolerance,
            } => write!(
                formatter,
                "{matrix} is materially indefinite: minimum eigenvalue {minimum_eigenvalue:e} is below -{tolerance:e}"
            ),
            Self::Eigendecomposition { matrix, detail } => {
                write!(formatter, "{matrix} eigendecomposition failed: {detail}")
            }
            Self::ReferenceQuantile { detail } => {
                write!(formatter, "band critical-value calculation failed: {detail}")
            }
        }
    }
}

impl Error for EffectError {}

/// A level or a number of draws that gives no band is a wrong call. The rest is about the saved
/// fit, about two parts of the engine that disagree, or a computation that failed.
impl From<EffectError> for WorkflowError {
    fn from(error: EffectError) -> Self {
        let reason = error.to_string();
        match error {
            EffectError::InvalidLevel { .. } | EffectError::InvalidSimulationCount => reason.into(),
            EffectError::MissingCovariance { .. }
            | EffectError::InvalidDegreesOfFreedom { .. }
            | EffectError::NonFiniteInput { .. }
            | EffectError::NonSymmetricCovariance { .. }
            | EffectError::IndefiniteCovariance { .. } => FitFailure::input(reason).into(),
            EffectError::EmptyCoefficients
            | EffectError::EmptyContrastDesign
            | EffectError::CovarianceShape { .. }
            | EffectError::ContrastShape { .. } => FitFailure::invariant(reason).into(),
            EffectError::Eigendecomposition { .. } | EffectError::ReferenceQuantile { .. } => {
                FitFailure::numerical(reason).into()
            }
        }
    }
}


/// Compute centers, standard errors, bounds, and the common critical value for
/// a linear effect curve.
///
/// For `m x p` contrast design `C`, coefficient vector `beta`, and covariance
/// `V`, the report center is `C beta` and its covariance is `C V C'`.
/// Pointwise bands compute only the diagonal of that covariance, with O(p)
/// working memory. Simultaneous bands calibrate `max_i |T_i|` for the
/// standardized curve and factor whichever covariance space is smaller:
/// coefficient space when `p <= m`, projected curve space otherwise.
/// Positive-semidefinite singular matrices are supported without a ridge.
///
/// `reference` is the law of the standardized pivot, owned by the fit
/// ([`IntervalReference::of_fit`]). When `V` carries a dispersion `φ̂`
/// estimated from the same data, every standardized row is `Z_i / S` with one
/// shared `S = √(φ̂/φ)`, `ν S² ~ χ²_ν`: the pointwise pivot is Student-t on
/// `ν` and the curve is a multivariate-t process. A Gaussian critical value
/// there ignores the sampling variability of `φ̂` and under-covers.
pub(crate) fn effect_report(
    beta: ArrayView1<'_, f64>,
    covariance: ArrayView2<'_, f64>,
    contrast_design: ArrayView2<'_, f64>,
    options: BandOptions,
    reference: IntervalReference,
) -> Result<EffectReport, EffectError> {
    validate_inputs(beta, covariance, contrast_design, options, reference)?;

    let covariance = validated_symmetric_matrix(covariance)?;
    let center = contrast_design.dot(&beta);
    let (se, critical) = match options {
        BandOptions::Pointwise(pointwise) => {
            let se = pointwise_standard_errors(contrast_design, covariance.view())?;
            let critical = reference.central_multiplier(pointwise.level).map_err(|error| {
                EffectError::ReferenceQuantile {
                    detail: error.to_string(),
                }
            })?;
            (se, critical)
        }
        BandOptions::Simultaneous(simultaneous) => {
            let curve_factor = simultaneous_curve_factor(contrast_design, covariance.view())?;
            let se = factor_standard_errors(&curve_factor);
            let critical = simultaneous_critical(
                &curve_factor,
                se.view(),
                simultaneous.level,
                simultaneous.simulations,
                simultaneous.seed,
                reference,
            );
            (se, critical)
        }
    };

    let half_width = se.mapv(|value| critical * value);
    let lower = &center - &half_width;
    let upper = &center + &half_width;
    Ok(EffectReport {
        center,
        se,
        lower,
        upper,
        critical,
    })
}

/// Pointwise and simultaneous bands for one linear effect curve at one level.
///
/// Both bands share the center `C beta` and the standard errors of `C V C'`;
/// they differ only in the critical value, and both read it off the fit's
/// [`IntervalReference`]. The pointwise one is that reference's two-sided
/// quantile (normal, or Student-t on `n − edf` for an estimated dispersion).
/// The simultaneous one is the `level` quantile of the supremum of the
/// standardized curve — `max_i |Z_i|` for a known scale, the multivariate-t
/// `max_i |Z_i| / S` for an estimated one — calibrated from
/// [`simultaneous_band_simulations`] Gaussian draws, so the band covers the
/// whole curve over the rows of `C` jointly.
#[derive(Clone, Debug, PartialEq)]
pub struct EffectBands {
    pub fit: Array1<f64>,
    pub se: Array1<f64>,
    pub lower: Array1<f64>,
    pub upper: Array1<f64>,
    pub simultaneous_lower: Array1<f64>,
    pub simultaneous_upper: Array1<f64>,
    pub level: f64,
    pub pointwise_critical: f64,
    pub simultaneous_critical: f64,
    /// The Monte Carlo draws behind `simultaneous_critical`.
    pub simulations: usize,
    /// The random seed behind `simultaneous_critical`.
    pub seed: u64,
}

/// Compute [`EffectBands`] for contrast design `C`, coefficients `beta`, and
/// covariance `V` at `level`, with `reference` the law of the standardized
/// pivot owned by the fit ([`IntervalReference::of_fit`]).
pub fn effect_bands(
    beta: ArrayView1<'_, f64>,
    covariance: ArrayView2<'_, f64>,
    contrast_design: ArrayView2<'_, f64>,
    level: f64,
    reference: IntervalReference,
) -> Result<EffectBands, EffectError> {
    let options = SimultaneousBandOptions::at_level(level)?;
    validate_inputs(
        beta,
        covariance,
        contrast_design,
        BandOptions::Simultaneous(options),
        reference,
    )?;
    let covariance = validated_symmetric_matrix(covariance)?;
    let fit = contrast_design.dot(&beta);
    let curve_factor = simultaneous_curve_factor(contrast_design, covariance.view())?;
    let se = factor_standard_errors(&curve_factor);
    let pointwise_critical =
        reference
            .central_multiplier(level)
            .map_err(|error| EffectError::ReferenceQuantile {
                detail: error.to_string(),
            })?;
    let simultaneous_critical = simultaneous_critical(
        &curve_factor,
        se.view(),
        level,
        options.simulations,
        options.seed,
        reference,
    );
    let band = |critical: f64| {
        let half_width = se.mapv(|value| critical * value);
        (&fit - &half_width, &fit + &half_width)
    };
    let (lower, upper) = band(pointwise_critical);
    let (simultaneous_lower, simultaneous_upper) = band(simultaneous_critical);
    Ok(EffectBands {
        fit,
        se,
        lower,
        upper,
        simultaneous_lower,
        simultaneous_upper,
        level,
        pointwise_critical,
        simultaneous_critical,
        simulations: options.simulations,
        seed: options.seed,
    })
}

fn pointwise_standard_errors(
    contrast_design: ArrayView2<'_, f64>,
    covariance: ArrayView2<'_, f64>,
) -> Result<Array1<f64>, EffectError> {
    let mut se = Array1::<f64>::zeros(contrast_design.nrows());
    for (row, se) in contrast_design.rows().into_iter().zip(&mut se) {
        let variance = row.dot(&covariance.dot(&row));
        if variance < 0.0 {
            // The products cancel from `|c| |V| |c|'`, whatever is left of them.
            let loading = row.mapv(f64::abs);
            let scale = loading.dot(&covariance.mapv(f64::abs).dot(&loading));
            let tolerance = roundoff_tolerance(scale, covariance.nrows());
            if variance < -tolerance {
                return Err(EffectError::IndefiniteCovariance {
                    matrix: "projected curve covariance",
                    minimum_eigenvalue: variance,
                    tolerance,
                });
            }
        }
        *se = variance.max(0.0).sqrt();
    }
    Ok(se)
}

/// `C F` with `V = F F'`, a factor of `C V C'`. Forming `C V C'` and factoring that
/// would leave the rounding of `|C| |V| |C|'` in its spectrum, which for a
/// contrast of nearly equal rows is far above the spectrum itself.
fn simultaneous_curve_factor(
    contrast_design: ArrayView2<'_, f64>,
    covariance: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, EffectError> {
    let eigen = psd_eigendecomposition(covariance, "coefficient covariance")?;
    let factor = contrast_design.dot(&covariance_factor(&eigen));
    if factor.iter().any(|value| !value.is_finite()) {
        return Err(EffectError::NonFiniteInput {
            input: "projected curve factor",
        });
    }
    Ok(factor)
}

fn validate_inputs(
    beta: ArrayView1<'_, f64>,
    covariance: ArrayView2<'_, f64>,
    contrast_design: ArrayView2<'_, f64>,
    options: BandOptions,
    reference: IntervalReference,
) -> Result<(), EffectError> {
    if beta.is_empty() {
        return Err(EffectError::EmptyCoefficients);
    }
    if contrast_design.nrows() == 0 {
        return Err(EffectError::EmptyContrastDesign);
    }
    let p = beta.len();
    if covariance.dim() != (p, p) {
        return Err(EffectError::CovarianceShape {
            rows: covariance.nrows(),
            columns: covariance.ncols(),
            expected: p,
        });
    }
    if contrast_design.ncols() != p {
        return Err(EffectError::ContrastShape {
            columns: contrast_design.ncols(),
            expected: p,
        });
    }
    if beta.iter().any(|value| !value.is_finite()) {
        return Err(EffectError::NonFiniteInput { input: "beta" });
    }
    if covariance.iter().any(|value| !value.is_finite()) {
        return Err(EffectError::NonFiniteInput {
            input: "covariance",
        });
    }
    if contrast_design.iter().any(|value| !value.is_finite()) {
        return Err(EffectError::NonFiniteInput {
            input: "contrast design",
        });
    }

    let (level, simulations) = match options {
        BandOptions::Pointwise(pointwise) => (pointwise.level, None),
        BandOptions::Simultaneous(simultaneous) => {
            (simultaneous.level, Some(simultaneous.simulations))
        }
    };
    validate_level(level)?;
    if simulations == Some(0) {
        return Err(EffectError::InvalidSimulationCount);
    }
    if let IntervalReference::StudentT { degrees_of_freedom } = reference
        && !(degrees_of_freedom.is_finite() && degrees_of_freedom > 0.0)
    {
        return Err(EffectError::InvalidDegreesOfFreedom { degrees_of_freedom });
    }
    Ok(())
}

struct PsdEigen {
    vectors: Array2<f64>,
    active: Vec<(usize, f64)>,
}

fn validated_symmetric_matrix(matrix: ArrayView2<'_, f64>) -> Result<Array2<f64>, EffectError> {
    let n = matrix.nrows();
    let scale = matrix
        .iter()
        .fold(0.0_f64, |maximum, value| maximum.max(value.abs()));
    let symmetry_tolerance = roundoff_tolerance(scale, n);
    let mut symmetric = matrix.to_owned();
    for row in 0..n {
        for column in 0..row {
            let difference = (matrix[[row, column]] - matrix[[column, row]]).abs();
            if difference > symmetry_tolerance {
                return Err(EffectError::NonSymmetricCovariance {
                    row,
                    column,
                    difference,
                    tolerance: symmetry_tolerance,
                });
            }
            let average = 0.5 * (matrix[[row, column]] + matrix[[column, row]]);
            symmetric[[row, column]] = average;
            symmetric[[column, row]] = average;
        }
    }
    Ok(symmetric)
}

fn psd_eigendecomposition(
    matrix: ArrayView2<'_, f64>,
    label: &'static str,
) -> Result<PsdEigen, EffectError> {
    let n = matrix.nrows();
    let symmetric = validated_symmetric_matrix(matrix)?;

    let (values, vectors) =
        symmetric
            .eigh(Side::Lower)
            .map_err(|error| EffectError::Eigendecomposition {
                matrix: label,
                detail: error.to_string(),
            })?;
    let spectral_scale = values
        .iter()
        .fold(0.0_f64, |maximum, value| maximum.max(value.abs()));
    let tolerance = roundoff_tolerance(spectral_scale, n);
    let minimum_eigenvalue = values.iter().copied().fold(f64::INFINITY, f64::min);
    if minimum_eigenvalue < -tolerance {
        return Err(EffectError::IndefiniteCovariance {
            matrix: label,
            minimum_eigenvalue,
            tolerance,
        });
    }
    let active = values
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(column, value)| (value > tolerance).then(|| (column, value.sqrt())))
        .collect();
    Ok(PsdEigen { vectors, active })
}

fn roundoff_tolerance(scale: f64, dimension: usize) -> f64 {
    scale * f64::EPSILON * dimension.max(1) as f64
}

fn covariance_factor(eigen: &PsdEigen) -> Array2<f64> {
    let mut factor = Array2::zeros((eigen.vectors.nrows(), eigen.active.len()));
    for (active_column, &(eigen_column, eigenvalue_sqrt)) in eigen.active.iter().enumerate() {
        for row in 0..eigen.vectors.nrows() {
            factor[[row, active_column]] = eigen.vectors[[row, eigen_column]] * eigenvalue_sqrt;
        }
    }
    factor
}

fn factor_standard_errors(curve_factor: &Array2<f64>) -> Array1<f64> {
    // Each row is a covariance factor, so its variance is a sum of squares
    // and has no negative roundoff to clip. A threshold derived from OTHER
    // rows incorrectly turns a small, uncertain contrast into an exact one.
    // Hypot also keeps representable standard errors whose squares would
    // underflow or overflow.
    Array1::from_iter(
        curve_factor
            .rows()
            .into_iter()
            .map(|row| row.iter().fold(0.0_f64, |norm, &value| norm.hypot(value))),
    )
}

fn simultaneous_critical(
    curve_factor: &Array2<f64>,
    se: ArrayView1<'_, f64>,
    level: f64,
    simulations: usize,
    seed: u64,
    reference: IntervalReference,
) -> f64 {
    if curve_factor.ncols() == 0 {
        return 0.0;
    }

    let mut standardized_factor = curve_factor.clone();
    for row in 0..standardized_factor.nrows() {
        if se[row] == 0.0 {
            standardized_factor.row_mut(row).fill(0.0);
        } else {
            standardized_factor
                .row_mut(row)
                .mapv_inplace(|value| value / se[row]);
        }
    }

    // Draws are generated one at a time, so the stream (and hence the result)
    // does not depend on the block size; each block of draws is pushed through
    // the factor as one matrix product.
    let rank = curve_factor.ncols();
    let block = gam_runtime::resource::byte_balanced_row_chunk(
        standardized_factor.nrows(),
        simulations,
    );
    let mut rng = StdRng::seed_from_u64(seed);
    let mut draws = Array2::<f64>::zeros((block, rank));
    let mut maxima = Vec::with_capacity(simulations);
    while maxima.len() < simulations {
        let rows = block.min(simulations - maxima.len());
        for mut draw in draws.rows_mut().into_iter().take(rows) {
            let coordinates = draw
                .as_slice_mut()
                .expect("a row of a standard-layout array is contiguous");
            fill_standard_normals(&mut rng, coordinates);
        }
        let curves = draws
            .slice(ndarray::s![..rows, ..])
            .dot(&standardized_factor.t());
        maxima.extend(
            curves
                .rows()
                .into_iter()
                .map(|curve| curve.iter().fold(0.0_f64, |maximum, value| maximum.max(value.abs()))),
        );
    }
    maxima.sort_by(f64::total_cmp);
    match reference {
        IntervalReference::Normal => quantile_from_sorted(&maxima, level),
        IntervalReference::StudentT { degrees_of_freedom } => {
            studentized_sup_critical(&maxima, level, degrees_of_freedom)
        }
    }
}

/// The `level` quantile of `sup_i |Z_i| / S` from sorted Gaussian sup draws
/// `M_j = sup_i |Z_i|`, where `ν S² ~ χ²_ν` is independent of `Z`.
///
/// Conditioning on each draw gives the exceedance exactly in `S`:
/// `P(M/S > c | M) = P(χ²_ν < ν M²/c²) = P(ν/2, ν M²/(2c²))` (regularized lower
/// incomplete gamma), so the multivariate-t sup exceedance is the average
/// `E(c) = (1/N) Σ_j P(ν/2, ν M_j²/(2c²))` over the same Gaussian draws, with no
/// second random stream. `E` is continuous and strictly decreasing from the
/// fraction of positive draws (one, almost surely) at `c → 0` to zero at
/// `c → ∞`, so `E(c) = 1 − level` has one root. It is bracketed by halving /
/// doubling from the Gaussian critical value (which the root exceeds in
/// expectation, the t sup having the heavier tail) and bisected until the
/// bracket is two adjacent floats.
fn studentized_sup_critical(sorted_maxima: &[f64], level: f64, degrees_of_freedom: f64) -> f64 {
    let target = 1.0 - level;
    // `E(c → 0⁺)` is the fraction of strictly positive draws; when that does
    // not exceed `1 − level` the `level` quantile of `M/S` is zero, exactly as
    // the Gaussian order statistic reads it.
    let positive = sorted_maxima.iter().filter(|&&maximum| maximum > 0.0).count();
    if positive as f64 <= target * sorted_maxima.len() as f64 {
        return 0.0;
    }
    let largest = sorted_maxima[sorted_maxima.len() - 1];
    let half_df = 0.5 * degrees_of_freedom;
    let exceedance = |critical: f64| -> f64 {
        let argument_scale = half_df / (critical * critical);
        let total = sorted_maxima
            .iter()
            .map(|&maximum| {
                let argument = argument_scale * maximum * maximum;
                if argument == 0.0 {
                    0.0
                } else if argument == f64::INFINITY {
                    1.0
                } else {
                    gamma_lr(half_df, argument)
                }
            })
            .sum::<f64>();
        total / sorted_maxima.len() as f64
    };

    let gaussian = quantile_from_sorted(sorted_maxima, level);
    let start = if gaussian > 0.0 { gaussian } else { largest };
    let mut lower = start;
    while exceedance(lower) < target {
        lower *= 0.5;
    }
    let mut upper = start;
    while exceedance(upper) > target {
        upper *= 2.0;
    }
    loop {
        let midpoint = 0.5 * (lower + upper);
        if midpoint <= lower || midpoint >= upper {
            return upper;
        }
        if exceedance(midpoint) > target {
            lower = midpoint;
        } else {
            upper = midpoint;
        }
    }
}

fn fill_standard_normals(rng: &mut StdRng, output: &mut [f64]) {
    for pair in output.chunks_mut(2) {
        // The complement of a [0, 1) draw lies in (0, 1], so `ln` is finite.
        let uniform_radius = 1.0 - rng.random::<f64>();
        let uniform_angle = rng.random::<f64>();
        let radius = (-2.0 * uniform_radius.ln()).sqrt();
        let angle = std::f64::consts::TAU * uniform_angle;
        pair[0] = radius * angle.cos();
        if pair.len() == 2 {
            pair[1] = radius * angle.sin();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn closed_form_centers_and_standard_errors() {
        let beta = array![2.0, -1.0];
        let covariance = array![[4.0, 1.0], [1.0, 9.0]];
        let contrast = array![[1.0, 0.0], [1.0, 2.0]];

        let report = effect_report(
            beta.view(),
            covariance.view(),
            contrast.view(),
            BandOptions::default(),
            IntervalReference::Normal,
        )
        .unwrap();

        assert_abs_diff_eq!(report.center[0], 2.0, epsilon = 1e-14);
        assert_abs_diff_eq!(report.center[1], 0.0, epsilon = 1e-14);
        assert_abs_diff_eq!(report.se[0], 2.0, epsilon = 1e-14);
        assert_abs_diff_eq!(report.se[1], 44.0_f64.sqrt(), epsilon = 1e-13);
    }

    #[test]
    fn singular_psd_simulation_is_reproducible() {
        let beta = array![0.5, -0.5];
        let covariance = array![[1.0, 1.0], [1.0, 1.0]];
        let contrast = array![[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]];
        let options = BandOptions::Simultaneous(SimultaneousBandOptions {
            simulations: 2_000,
            ..SimultaneousBandOptions::at_level(DEFAULT_BAND_LEVEL).unwrap()
        });

        let first = effect_report(
            beta.view(),
            covariance.view(),
            contrast.view(),
            options,
            IntervalReference::Normal,
        )
        .unwrap();
        let second = effect_report(
            beta.view(),
            covariance.view(),
            contrast.view(),
            options,
            IntervalReference::Normal,
        )
        .unwrap();

        assert_eq!(first, second);
        assert_abs_diff_eq!(first.se[0], 1.0, epsilon = 1e-14);
        assert_abs_diff_eq!(first.se[1], 1.0, epsilon = 1e-14);
        assert_eq!(first.se[2], 0.0);
        assert!(first.critical.is_finite());
    }

    /// Five contrasts in a plane that removes a shared variance of `10¹²`. The
    /// rounding of `C V C'` leaves an eigenvalue of `−4·10⁻⁹` where the largest is
    /// about six, so factoring that matrix refused the band as indefinite.
    #[test]
    fn a_contrast_that_cancels_a_large_shared_variance_keeps_its_spread() {
        let covariance =
            Array2::from_shape_fn((6, 6), |(i, j)| 1.0e12 + f64::from(u8::from(i == j)));
        let loadings = [(0.1, 0.3), (0.7, -0.2), (-0.4, 0.9), (0.6, 0.35), (1.1, -0.8)];
        let contrast = Array2::from_shape_fn((loadings.len(), 6), |(row, column)| {
            let (a, b) = loadings[row];
            [a, -a, b, -b, 0.0, 0.0][column]
        });
        let factor = simultaneous_curve_factor(contrast.view(), covariance.view()).unwrap();
        let se = factor_standard_errors(&factor);
        for (row, &se) in contrast.rows().into_iter().zip(&se) {
            // The unit eigenvalues carry the rounding of `6·10¹²`, about `10⁻³`.
            assert_abs_diff_eq!(se, row.dot(&row).sqrt(), epsilon = 1.0e-2);
        }
    }

    #[test]
    fn materially_indefinite_covariance_is_rejected() {
        let error = effect_report(
            array![0.0, 0.0].view(),
            array![[1.0, 0.0], [0.0, -0.1]].view(),
            array![[0.0, 1.0]].view(),
            BandOptions::default(),
            IntervalReference::Normal,
        )
        .unwrap_err();

        assert!(matches!(
            error,
            EffectError::IndefiniteCovariance {
                matrix: "projected curve covariance",
                ..
            }
        ));
    }

    #[test]
    fn pointwise_band_uses_two_sided_normal_critical_value() {
        let report = effect_report(
            array![0.0].view(),
            array![[1.0]].view(),
            array![[1.0]].view(),
            BandOptions::default(),
            IntervalReference::Normal,
        )
        .unwrap();

        // True two-sided 95% normal critical value z_{0.975} = 1.9599639845400545.
        assert_abs_diff_eq!(report.critical, 1.959_963_984_540_054, epsilon = 1e-9);
    }

    #[test]
    fn simultaneous_critical_is_beta_and_contrast_sign_invariant() {
        let covariance = array![[2.0, 0.25], [0.25, 1.0]];
        let contrast = array![[1.0, 0.5], [-0.25, 1.0]];
        let options = BandOptions::Simultaneous(SimultaneousBandOptions {
            simulations: 1_000,
            ..SimultaneousBandOptions::at_level(DEFAULT_BAND_LEVEL).unwrap()
        });
        let first = effect_report(
            array![1.0, -2.0].view(),
            covariance.view(),
            contrast.view(),
            options,
            IntervalReference::Normal,
        )
        .unwrap();
        let shifted = effect_report(
            array![8.0, 3.0].view(),
            covariance.view(),
            contrast.view(),
            options,
            IntervalReference::Normal,
        )
        .unwrap();
        let signed = effect_report(
            array![1.0, -2.0].view(),
            covariance.view(),
            (-&contrast).view(),
            options,
            IntervalReference::Normal,
        )
        .unwrap();

        assert_eq!(first.critical, shifted.critical);
        assert_eq!(first.critical, signed.critical);
        assert_eq!(first.se, shifted.se);
        assert_eq!(first.se, signed.se);
        for row in 0..contrast.nrows() {
            assert_abs_diff_eq!(signed.center[row], -first.center[row], epsilon = 1e-14);
            assert_abs_diff_eq!(signed.lower[row], -first.upper[row], epsilon = 1e-14);
            assert_abs_diff_eq!(signed.upper[row], -first.lower[row], epsilon = 1e-14);
        }
    }

    #[test]
    fn simultaneous_bands_preserve_small_nonzero_contrast_scales() {
        let report = effect_report(
            array![0.0].view(),
            array![[1.0]].view(),
            array![[1.0], [1e-9]].view(),
            BandOptions::Simultaneous(SimultaneousBandOptions {
                simulations: 64,
                ..SimultaneousBandOptions::at_level(DEFAULT_BAND_LEVEL).unwrap()
            }),
            IntervalReference::Normal,
        )
        .expect("scaled contrasts of the same Gaussian coefficient");
        assert_eq!(report.se[0], 1.0);
        assert_eq!(report.se[1], 1e-9);
        assert!(report.upper[1] > 0.0);
        assert_abs_diff_eq!(report.upper[1] / report.upper[0], 1e-9, epsilon = 1e-24);
    }

    /// A smooth-curve contrast: cosine basis on a 50-point grid with an
    /// AR(1) coefficient covariance, so neighbouring rows are strongly but
    /// not perfectly correlated, as for a fitted spline difference.
    fn correlated_curve_fixture() -> (Array2<f64>, Array2<f64>) {
        let rows = 50;
        let columns = 8;
        let contrast = Array2::from_shape_fn((rows, columns), |(row, column)| {
            let x = row as f64 / (rows - 1) as f64;
            (std::f64::consts::PI * column as f64 * x).cos()
        });
        let covariance = Array2::from_shape_fn((columns, columns), |(i, j)| {
            0.04 * 0.6_f64.powi((i as i32 - j as i32).abs())
        });
        (contrast, covariance)
    }

    /// Independent standardized curve deviations `C (beta_hat - beta) / se`
    /// drawn from the fixture's exact Gaussian law, from a stream seeded apart
    /// from the band's calibration draws.
    fn independent_standardized_maxima(
        contrast: &Array2<f64>,
        covariance: &Array2<f64>,
        se: &Array1<f64>,
        replicates: usize,
        seed: u64,
    ) -> Vec<f64> {
        let eigen = psd_eigendecomposition(covariance.view(), "fixture covariance").unwrap();
        let curve_factor = contrast.dot(&covariance_factor(&eigen));
        let mut rng = StdRng::seed_from_u64(seed);
        let mut coordinates = vec![0.0; curve_factor.ncols()];
        (0..replicates)
            .map(|_| {
                fill_standard_normals(&mut rng, &mut coordinates);
                let deviation = curve_factor.dot(&Array1::from_vec(coordinates.clone()));
                deviation
                    .iter()
                    .zip(se)
                    .map(|(&value, &scale)| value.abs() / scale)
                    .fold(0.0_f64, f64::max)
            })
            .collect()
    }

    #[test]
    fn simultaneous_band_covers_the_whole_curve_at_its_nominal_rate() {
        let (contrast, covariance) = correlated_curve_fixture();
        let beta = Array1::zeros(covariance.nrows());
        let level = 0.95;
        let options = SimultaneousBandOptions::at_level(level).unwrap();
        let simultaneous = effect_report(
            beta.view(),
            covariance.view(),
            contrast.view(),
            BandOptions::Simultaneous(options),
            IntervalReference::Normal,
        )
        .unwrap();
        let pointwise = effect_report(
            beta.view(),
            covariance.view(),
            contrast.view(),
            BandOptions::Pointwise(PointwiseBandOptions { level }),
            IntervalReference::Normal,
        )
        .unwrap();
        for (&factor_se, &quadratic_se) in simultaneous.se.iter().zip(&pointwise.se) {
            assert_abs_diff_eq!(factor_se, quadratic_se, epsilon = 1e-12);
        }

        let replicates = 20_000;
        let maxima = independent_standardized_maxima(
            &contrast,
            &covariance,
            &simultaneous.se,
            replicates,
            20_260_919,
        );
        let coverage = |critical: f64| {
            maxima.iter().filter(|&&maximum| maximum <= critical).count() as f64
                / replicates as f64
        };
        // Coverage error from the replicate count and from the calibration's
        // own quantile estimate at the level's derived simulation count.
        let mcse = (level * (1.0 - level) / replicates as f64
            + level * (1.0 - level) / options.simulations as f64)
            .sqrt();
        let whole_curve = coverage(simultaneous.critical);
        assert!(
            (whole_curve - level).abs() <= 2.0 * mcse,
            "simultaneous whole-curve coverage {whole_curve} vs {level} (2 MCSE = {})",
            2.0 * mcse
        );
        // The pointwise critical value under-covers the whole curve, which is
        // what the simultaneous calibration exists to fix.
        let pointwise_curve = coverage(pointwise.critical);
        assert!(
            pointwise_curve < level - 10.0 * mcse,
            "pointwise whole-curve coverage {pointwise_curve} should fall well short of {level}"
        );
        assert!(simultaneous.critical > pointwise.critical);
    }

    #[test]
    fn pointwise_band_with_estimated_scale_uses_student_t_critical_value() {
        let report = effect_report(
            array![0.0].view(),
            array![[1.0]].view(),
            array![[1.0]].view(),
            BandOptions::default(),
            IntervalReference::StudentT {
                degrees_of_freedom: 10.0,
            },
        )
        .unwrap();
        // t_{0.975, 10} = 2.228138851986274 (not z_{0.975} = 1.959963984540054).
        assert_abs_diff_eq!(report.critical, 2.228_138_851_986_274, epsilon = 1e-9);
    }

    #[test]
    fn student_t_reference_without_positive_degrees_of_freedom_is_rejected() {
        for degrees_of_freedom in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let error = effect_report(
                array![0.0].view(),
                array![[1.0]].view(),
                array![[1.0]].view(),
                BandOptions::Simultaneous(
                    SimultaneousBandOptions::at_level(DEFAULT_BAND_LEVEL).unwrap(),
                ),
                IntervalReference::StudentT { degrees_of_freedom },
            )
            .unwrap_err();
            assert!(matches!(error, EffectError::InvalidDegreesOfFreedom { .. }));
        }
    }

    #[test]
    fn simulation_count_meets_the_relative_mc_error_target() {
        assert_eq!(simultaneous_band_simulations(0.95).unwrap(), 7_600);
        assert_eq!(simultaneous_band_simulations(0.99).unwrap(), 39_600);
        for level in [0.8, 0.9, 0.95, 0.99, 0.999] {
            let n = simultaneous_band_simulations(level).unwrap() as f64;
            // Attained coverage is Beta(k, N + 1 - k) with k ~ level * N, so
            // its standard deviation relative to the miss rate is at most the target.
            let relative = (level * (1.0 - level) / n).sqrt() / (1.0 - level);
            assert!(relative <= SIMULTANEOUS_BAND_RELATIVE_MC_ERROR + 1e-12);
        }
        for level in [0.0, 1.0, -0.5, f64::NAN] {
            assert!(simultaneous_band_simulations(level).is_err());
        }
    }

    #[test]
    fn estimated_scale_simultaneous_band_covers_the_multivariate_t_curve() {
        // With an estimated dispersion the standardized curve is `Z / S`, one
        // `S` shared by every row with `ν S² ~ χ²_ν`: the band must cover the
        // multivariate-t sup at the nominal rate, which the Gaussian critical
        // value does not.
        let (contrast, covariance) = correlated_curve_fixture();
        let beta = Array1::zeros(covariance.nrows());
        let level = 0.95;
        let degrees_of_freedom = 6_usize;
        let simultaneous = SimultaneousBandOptions::at_level(level).unwrap();
        let options = BandOptions::Simultaneous(simultaneous);
        let studentized = effect_report(
            beta.view(),
            covariance.view(),
            contrast.view(),
            options,
            IntervalReference::StudentT {
                degrees_of_freedom: degrees_of_freedom as f64,
            },
        )
        .unwrap();
        let gaussian = effect_report(
            beta.view(),
            covariance.view(),
            contrast.view(),
            options,
            IntervalReference::Normal,
        )
        .unwrap();
        assert_eq!(studentized.se, gaussian.se);
        assert!(studentized.critical > gaussian.critical);

        let replicates = 20_000;
        let maxima = independent_standardized_maxima(
            &contrast,
            &covariance,
            &studentized.se,
            replicates,
            20_260_920,
        );
        let mut rng = StdRng::seed_from_u64(20_260_921);
        let mut normals = vec![0.0; degrees_of_freedom];
        let studentized_maxima: Vec<f64> = maxima
            .iter()
            .map(|&maximum| {
                fill_standard_normals(&mut rng, &mut normals);
                let chi_square = normals.iter().map(|value| value * value).sum::<f64>();
                maximum / (chi_square / degrees_of_freedom as f64).sqrt()
            })
            .collect();
        let coverage = |critical: f64| {
            studentized_maxima
                .iter()
                .filter(|&&maximum| maximum <= critical)
                .count() as f64
                / replicates as f64
        };
        // Coverage error from the replicate count and from the calibration's
        // own estimate at the level's derived simulation count; three standard
        // errors bound a two-sided normal deviation with probability 0.997.
        let mcse = (level * (1.0 - level) / replicates as f64
            + level * (1.0 - level) / simultaneous.simulations as f64)
            .sqrt();
        let whole_curve = coverage(studentized.critical);
        assert!(
            (whole_curve - level).abs() <= 3.0 * mcse,
            "multivariate-t whole-curve coverage {whole_curve} vs {level} (3 MCSE = {})",
            3.0 * mcse
        );
        let gaussian_curve = coverage(gaussian.critical);
        assert!(
            gaussian_curve < level - 10.0 * mcse,
            "Gaussian critical value coverage {gaussian_curve} should fall well short of {level} \
             under an estimated scale"
        );
    }

    #[test]
    fn simultaneous_band_attains_its_exact_coverage_on_independent_rows() {
        // For m independent standard normal rows, P(max |Z_i| <= c) = (2 Phi(c) - 1)^m
        // exactly, so the attained coverage of the simulated critical value is
        // checkable against the level within the Monte Carlo error the draw count targets.
        let m = 12;
        let level = 0.95;
        let bands = effect_bands(
            Array1::zeros(m).view(),
            Array2::eye(m).view(),
            Array2::eye(m).view(),
            level,
            IntervalReference::Normal,
        )
        .unwrap();
        let attained =
            (2.0 * gam_math::probability::normal_cdf(bands.simultaneous_critical) - 1.0)
                .powi(m as i32);
        let mc_sd = (level * (1.0 - level) / bands.simulations as f64).sqrt();
        assert!(
            (attained - level).abs() <= 4.0 * mc_sd,
            "attained {attained} at critical {}",
            bands.simultaneous_critical
        );
        assert_eq!(bands.simulations, simultaneous_band_simulations(level).unwrap());
        assert_abs_diff_eq!(bands.pointwise_critical, 1.959_963_984_540_054, epsilon = 1e-9);
        assert!(bands.simultaneous_critical > bands.pointwise_critical);
        for row in 0..m {
            assert!(bands.simultaneous_lower[row] < bands.lower[row]);
            assert!(bands.simultaneous_upper[row] > bands.upper[row]);
        }
    }

    #[test]
    fn a_perfectly_correlated_curve_needs_only_the_pointwise_critical_value() {
        // Every row is a positive multiple of one coefficient, so the maximum
        // of the standardized curve is a single |Z| and the simultaneous and
        // pointwise critical values agree up to Monte Carlo error.
        let level = 0.95;
        let bands = effect_bands(
            array![0.3].view(),
            array![[2.0]].view(),
            array![[1.0], [2.0], [0.5]].view(),
            level,
            IntervalReference::Normal,
        )
        .unwrap();
        let attained = 2.0 * gam_math::probability::normal_cdf(bands.simultaneous_critical) - 1.0;
        let mc_sd = (level * (1.0 - level) / bands.simulations as f64).sqrt();
        assert!((attained - level).abs() <= 4.0 * mc_sd);
        let again = effect_bands(
            array![0.3].view(),
            array![[2.0]].view(),
            array![[1.0], [2.0], [0.5]].view(),
            level,
            IntervalReference::Normal,
        )
        .unwrap();
        assert_eq!(bands, again);
    }

    #[test]
    fn estimated_scale_bands_read_the_student_t_reference() {
        // A perfectly correlated curve has sup |T_i| = |T| for one Student-t
        // pivot, so both critical values target t_{nu, (1 + level) / 2}: the
        // pointwise one exactly, the simultaneous one up to Monte Carlo error.
        let level = 0.95;
        let degrees_of_freedom = 10.0;
        let bands = effect_bands(
            array![0.3].view(),
            array![[2.0]].view(),
            array![[1.0], [2.0], [0.5]].view(),
            level,
            IntervalReference::StudentT { degrees_of_freedom },
        )
        .unwrap();
        // t_{0.975, 10} = 2.228138851986274 (not z_{0.975} = 1.959963984540054).
        assert_abs_diff_eq!(bands.pointwise_critical, 2.228_138_851_986_274, epsilon = 1e-9);
        let attained = 1.0
            - gam_math::probability::student_t_two_sided_probability(
                bands.simultaneous_critical,
                degrees_of_freedom,
            );
        let mc_sd = (level * (1.0 - level) / bands.simulations as f64).sqrt();
        assert!(
            (attained - level).abs() <= 4.0 * mc_sd,
            "attained {attained} at critical {}",
            bands.simultaneous_critical
        );
    }

    #[test]
    fn factor_standard_errors_do_not_square_outside_the_float_range() {
        let se = factor_standard_errors(&array![[3e200, 4e200], [3e-200, 4e-200]]);
        assert_abs_diff_eq!(se[0] / 5e200, 1.0, epsilon = 1e-14);
        assert_abs_diff_eq!(se[1] / 5e-200, 1.0, epsilon = 1e-14);
    }
}
