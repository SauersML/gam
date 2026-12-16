use std::{collections::HashMap, ops::Range, sync::Arc};

use gam_data::EncodedDataset;
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix, ReparamOperator};
use gam_models::fit_orchestration::resolve_weight_column;
use gam_models::gamlss::{
    BinomialLocationScaleAloRowInput, DispersionFamilyKind, GaussianLocationScaleAloRowInput,
    binomial_location_scale_alo_row_geometry, dispersion_alo_row_geometry,
    gaussian_location_scale_alo_row_geometry,
};
use gam_models::inference::model::{
    FittedModel, PredictModelClass, binomial_location_scale_threshold_beta,
    gaussian_location_scale_mean_beta, location_scale_noise_beta,
};
use gam_models::survival::predict::{
    FittedSurvivalRows, SurvivalPredictEstimand, SurvivalPredictRequest, fitted_survival_rows,
    resolve_termspec_for_prediction,
};
use gam_models::transformation_normal::{
    CTN_LOCATION_COLUMNS, TRANSFORMATION_MONOTONICITY_EPS, TransformationNormalAloRowInput,
    ctn_endpoint_bases, ctn_response_bases_at, transformation_normal_alo_row_geometry,
};
use gam_problem::{EstimationError, Gauge, ResponseFamily};
use gam_solve::inference::alo::{
    AloInput, MultiBlockAloDiagnostics, MultiBlockAloInput, compute_alo_from_input,
    compute_multiblock_alo,
};
use gam_spec::GlmLikelihoodSpec;
use gam_terms::basis::BasisOptions;
use gam_terms::inference::formula_dsl::parse_formula;
use gam_terms::smooth::{TermCollectionSpec, build_term_collection_design};
use gam_terms::term_builder::resolve_role_col;
use ndarray::{Array1, Array2, ArrayView2, s};

use crate::{FittedModelPredictExt, PredictInput, PredictOptions};

mod survival;

/// The observed side of the rows a saved likelihood is replayed on.
pub struct SavedAloObservations {
    /// The model's response; the event codes of a survival model.
    pub response: Array1<f64>,
    pub prior_weights: Array1<f64>,
}

impl SavedAloObservations {
    pub fn read(model: &FittedModel, table: &EncodedDataset) -> Result<Self, String> {
        let col_map = table.column_map();
        let response = if model.predict_model_class() == PredictModelClass::Survival {
            let event = model.survival_event.as_deref();
            let event = event.ok_or("the saved survival model names no event column")?;
            resolve_role_col(&col_map, event, "survival event")?
        } else {
            let parsed = parse_formula(&model.formula).map_err(|error| error.to_string())?;
            resolve_role_col(&col_map, &parsed.response, "response")?
        };
        Ok(Self {
            response: table.values.column(response).to_owned(),
            prior_weights: resolve_weight_column(table, &col_map, model.weight_column.as_deref())?,
        })
    }
}

/// The rows of a saved likelihood on a table: what each row's local coordinates read.
pub enum SavedModelAloInput {
    /// For a transformation-normal model the covariate design, not the response-scale carrier its
    /// predictions read.
    Affine(PredictInput),
    Survival(FittedSurvivalRows),
}

impl SavedModelAloInput {
    pub fn require_affine(&self, class: PredictModelClass) -> Result<&PredictInput, String> {
        match self {
            Self::Affine(input) => Ok(input),
            Self::Survival(_) => Err(format!(
                "saved {} ALO requires an affine predictor carrier, not survival row geometry",
                class.name()
            )),
        }
    }
}

/// Rebuild the rows `model`'s likelihood has on `table`.
pub fn saved_alo_input(
    model: &FittedModel,
    table: &EncodedDataset,
) -> Result<SavedModelAloInput, String> {
    if model.spline_scan.is_some() || model.residual_cascade.is_some() {
        return Err(
            "the saved state of an exact smoother has no coefficient-space penalized Hessian to \
             replay"
                .to_string(),
        );
    }
    let col_map = &table.column_map();
    let (offset, noise_offset) = &PredictOptions::default().offsets(model, table, col_map)?;
    let data = table.values.view();
    let training_headers = model.training_headers.as_ref();
    match model.predict_model_class() {
        PredictModelClass::Survival => fitted_survival_rows(&SurvivalPredictRequest {
            model,
            data,
            col_map,
            training_headers,
            primary_offset: offset,
            noise_offset,
            time_grid: None,
            with_uncertainty: false,
            estimand: SurvivalPredictEstimand::Plugin,
        })
        .map(SavedModelAloInput::Survival)
        .map_err(|error| error.to_string()),
        PredictModelClass::TransformationNormal => {
            let spec = resolve_termspec_for_prediction(
                &model.resolved_termspec,
                training_headers,
                col_map,
                "resolved_termspec",
            )?;
            let design = build_term_collection_design(data, &spec).map_err(|error| {
                format!("failed to build saved transformation-normal ALO design: {error}")
            })?;
            let offset = design
                .compose_offset(offset.view(), "saved transformation-normal ALO design")
                .map_err(|error| error.to_string())?;
            Ok(SavedModelAloInput::Affine(PredictInput {
                design: design.design,
                offset,
                design_noise: None,
                offset_noise: None,
                auxiliary_scalar: None,
                auxiliary_matrix: None,
            }))
        }
        _ => crate::input::build_predict_input_for_model(
            model,
            data,
            col_map,
            training_headers,
            offset,
            noise_offset,
            model.noise_offset_column.is_some(),
        )
        .map(SavedModelAloInput::Affine),
    }
}

/// Class-neutral diagnostics returned by saved-model multi-coordinate ALO.
#[derive(Debug, Clone)]
pub struct SavedModelAloDiagnostics {
    pub model_class: PredictModelClass,
    /// Names of the affine local coordinates represented by each entry of
    /// `diagnostics.eta_tilde` / `diagnostics.alo_variance`.
    pub coordinate_names: Vec<String>,
    pub diagnostics: MultiBlockAloDiagnostics,
}

fn invalid(reason: impl Into<String>) -> EstimationError {
    EstimationError::InvalidInput(reason.into())
}

fn require_location_scale_inputs<'a>(
    class: PredictModelClass,
    input: &'a PredictInput,
    observations: &SavedAloObservations,
) -> Result<&'a DesignMatrix, EstimationError> {
    let n = observations.response.len();
    if n == 0 {
        return Err(invalid(format!(
            "saved {} ALO requires at least one observation",
            class.name()
        )));
    }
    if observations.prior_weights.len() != n || input.design.nrows() != n || input.offset.len() != n
    {
        return Err(invalid(format!(
            "saved {} ALO row mismatch: response={n}, weights={}, primary_design={}, primary_offset={}",
            class.name(),
            observations.prior_weights.len(),
            input.design.nrows(),
            input.offset.len(),
        )));
    }
    if let Some((row, weight)) = observations
        .prior_weights
        .iter()
        .copied()
        .enumerate()
        .find(|(_, weight)| !weight.is_finite() || *weight < 0.0)
    {
        return Err(invalid(format!(
            "saved {} ALO prior weight[{row}] must be finite and non-negative, got {weight}",
            class.name()
        )));
    }
    let noise_design = input.design_noise.as_ref().ok_or_else(|| {
        invalid(format!(
            "saved {} ALO requires the persisted secondary design",
            class.name()
        ))
    })?;
    if noise_design.nrows() != n {
        return Err(invalid(format!(
            "saved {} ALO secondary design has {} rows; expected {n}",
            class.name(),
            noise_design.nrows()
        )));
    }
    if let Some(offset) = input.offset_noise.as_ref()
        && offset.len() != n
    {
        return Err(invalid(format!(
            "saved {} ALO secondary offset has {} rows; expected {n}",
            class.name(),
            offset.len()
        )));
    }
    Ok(noise_design)
}

fn secondary_eta(input: &PredictInput, design: &DesignMatrix, beta: &Array1<f64>) -> Array1<f64> {
    let mut eta = design.dot(beta);
    if let Some(offset) = input.offset_noise.as_ref() {
        eta += offset;
    }
    eta
}

fn score_outer_product(score: &Array1<f64>) -> Array2<f64> {
    Array2::from_shape_fn((score.len(), score.len()), |(row, column)| {
        score[row] * score[column]
    })
}

fn constant_scalar_design(n: usize) -> DesignMatrix {
    DesignMatrix::Dense(DenseDesignMatrix::from(Array2::ones((n, 1))))
}

fn location_scale_coordinate_layout(
    primary_design: &DesignMatrix,
    secondary_design: &DesignMatrix,
    primary_dimension: usize,
    secondary_dimension: usize,
    wiggle_dimension: usize,
    primary_name: &str,
    secondary_name: &str,
) -> (Vec<DesignMatrix>, Vec<Range<usize>>, Vec<String>) {
    let n = primary_design.nrows();
    let mut designs = Vec::with_capacity(2 + wiggle_dimension);
    let mut ranges = Vec::with_capacity(2 + wiggle_dimension);
    let mut names = Vec::with_capacity(2 + wiggle_dimension);
    designs.push(primary_design.clone());
    ranges.push(0..primary_dimension);
    names.push(primary_name.to_string());
    designs.push(secondary_design.clone());
    ranges.push(primary_dimension..primary_dimension + secondary_dimension);
    names.push(secondary_name.to_string());
    for coordinate in 0..wiggle_dimension {
        let coefficient = primary_dimension + secondary_dimension + coordinate;
        designs.push(constant_scalar_design(n));
        ranges.push(coefficient..coefficient + 1);
        names.push(format!("link-wiggle[{coordinate}]"));
    }
    (designs, ranges, names)
}

struct SavedAloGeometry<'a> {
    gauge: &'a Gauge,
    penalized_hessian: &'a Array2<f64>,
}

/// Require the exact active-coordinate geometry persisted by the fit.
///
/// A saved beta vector is a reporting coordinate, not necessarily the frame
/// in which the optimizer's precision lives.  The mandatory gauge is the
/// authority connecting them: `beta_saved = T theta_active + a`.  Guessing an
/// identity map or treating a pushed-forward covariance as a precision would
/// be mathematically invalid whenever `T` is rectangular.
fn require_saved_geometry<'a>(
    model: &'a FittedModel,
    class: PredictModelClass,
    raw_parameter_dimension: usize,
) -> Result<SavedAloGeometry<'a>, EstimationError> {
    let fit = model.payload().fit_result.as_ref().ok_or_else(|| {
        invalid(format!(
            "saved {} ALO requires a canonical fitted coefficient state",
            class.name()
        ))
    })?;
    let geometry = fit.geometry.as_ref().ok_or_else(|| {
        invalid(format!(
            "saved {} ALO requires exact fitted working geometry",
            class.name()
        ))
    })?;
    geometry.coefficient_gauge.validate().map_err(|reason| {
        invalid(format!(
            "saved {} ALO coefficient gauge is invalid: {reason}",
            class.name()
        ))
    })?;
    if geometry.coefficient_gauge.raw_total() != raw_parameter_dimension {
        return Err(invalid(format!(
            "saved {} ALO gauge maps {} raw coefficients; fitted row layout requires {raw_parameter_dimension}",
            class.name(),
            geometry.coefficient_gauge.raw_total(),
        )));
    }
    let active_dimension = geometry.coefficient_gauge.reduced_total();
    let hessian = geometry.penalized_hessian.as_array();
    if hessian.dim() != (active_dimension, active_dimension) || active_dimension == 0 {
        return Err(invalid(format!(
            "saved {} ALO active precision is {}x{}; coefficient gauge requires {active_dimension}x{active_dimension}",
            class.name(),
            hessian.nrows(),
            hessian.ncols(),
        )));
    }
    Ok(SavedAloGeometry {
        gauge: &geometry.coefficient_gauge,
        penalized_hessian: hessian,
    })
}

fn exact_identity(matrix: &Array2<f64>) -> bool {
    matrix.nrows() == matrix.ncols()
        && matrix
            .indexed_iter()
            .all(|((row, column), &value)| value == if row == column { 1.0 } else { 0.0 })
}

/// Pull local raw-coordinate row Jacobians into the saved Hessian's active
/// frame.  Each raw local design `X_b` covers `raw_range_b`, so its exact
/// active Jacobian is
///
/// `X_b * T[raw_range_b, active_support_b]`.
///
/// The support is trimmed only at columns that are *exactly* zero.  This keeps
/// identity/block gauges cheap while preserving arbitrary dense or triangular
/// cross-block maps.  A coordinate fixed by the gauge receives a one-column
/// exact-zero design, which represents zero influence without inventing a
/// parameter or requiring an empty range that the ALO kernel forbids.
fn pullback_saved_coordinate_designs(
    class: PredictModelClass,
    gauge: &Gauge,
    coordinate_designs: Vec<DesignMatrix>,
    raw_coordinate_ranges: Vec<Range<usize>>,
) -> Result<(Vec<DesignMatrix>, Vec<Range<usize>>), EstimationError> {
    if coordinate_designs.len() != raw_coordinate_ranges.len() {
        return Err(invalid(format!(
            "saved {} ALO has {} coordinate designs but {} raw coefficient ranges",
            class.name(),
            coordinate_designs.len(),
            raw_coordinate_ranges.len(),
        )));
    }
    let active_dimension = gauge.reduced_total();
    if active_dimension == 0 {
        return Err(invalid(format!(
            "saved {} ALO coefficient gauge has no active coordinates",
            class.name()
        )));
    }

    let mut active_designs = Vec::with_capacity(coordinate_designs.len());
    let mut active_ranges = Vec::with_capacity(raw_coordinate_ranges.len());
    for (coordinate, (design, raw_range)) in coordinate_designs
        .into_iter()
        .zip(raw_coordinate_ranges)
        .enumerate()
    {
        if raw_range.start > raw_range.end
            || raw_range.end > gauge.raw_total()
            || design.ncols() != raw_range.len()
            || raw_range.is_empty()
        {
            return Err(invalid(format!(
                "saved {} ALO coordinate {coordinate} design width {} is not aligned to raw range {:?} in a {}-coefficient gauge",
                class.name(),
                design.ncols(),
                raw_range,
                gauge.raw_total(),
            )));
        }

        let raw_to_active = gauge.t_full.slice(s![raw_range, ..]);
        let first_active = (0..active_dimension).find(|&column| {
            raw_to_active
                .column(column)
                .iter()
                .any(|&value| value != 0.0)
        });
        let active_range = match first_active {
            Some(start) => {
                let end = (start..active_dimension)
                    .rev()
                    .find(|&column| {
                        raw_to_active
                            .column(column)
                            .iter()
                            .any(|&value| value != 0.0)
                    })
                    .expect("first active gauge column proves a last column")
                    + 1;
                start..end
            }
            None => 0..1,
        };
        let transform = raw_to_active.slice(s![.., active_range.clone()]).to_owned();
        if exact_identity(&transform) {
            active_designs.push(design);
        } else {
            active_designs.push(DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(
                ReparamOperator::new(design, Arc::new(transform)),
            ))));
        }
        active_ranges.push(active_range);
    }
    Ok((active_designs, active_ranges))
}

/// Coefficient-covariance scale for the saved single-block ALO replay.
///
/// The saved penalized Hessian is `H = XᵀWX + S_λ` with the replayed IRLS
/// working weights `W`, so the only dispersion that `H⁻¹` does not already
/// carry is the one `GlmLikelihoodSpec::coefficient_covariance_scale` restores:
/// `σ̂²` for the scale-free profiled Gaussian and `1.0` for every family whose
/// working weight already folds in `1/φ` (Gamma, inverse-Gaussian, fixed-φ
/// Gaussian, Tweedie, …; see #679). `fit.standard_deviation` is `√φ` for every
/// scalar-scale family, and the covariance-scale rule consults it only for the
/// profiled Gaussian.
fn standard_alo_covariance_scale(
    likelihood: &GlmLikelihoodSpec,
    standard_deviation: f64,
) -> Result<f64, EstimationError> {
    let scale = likelihood
        .coefficient_covariance_scale(standard_deviation * standard_deviation)
        .map_err(|error| invalid(format!("saved standard ALO covariance scale: {error}")))?;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(invalid(format!(
            "saved standard ALO requires a positive finite coefficient-covariance scale, got {scale} (fitted sigma={standard_deviation})"
        )));
    }
    Ok(scale)
}

fn compute_saved_standard_alo(
    model: &FittedModel,
    input: &PredictInput,
    observations: &SavedAloObservations,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    let class = PredictModelClass::Standard;
    let n = observations.response.len();
    if n == 0
        || observations.prior_weights.len() != n
        || input.design.nrows() != n
        || input.offset.len() != n
    {
        return Err(invalid(format!(
            "saved standard ALO row mismatch: response={n}, weights={}, design={}, offset={}",
            observations.prior_weights.len(),
            input.design.nrows(),
            input.offset.len(),
        )));
    }
    if input.design_noise.is_some()
        || input.offset_noise.is_some()
        || input.auxiliary_scalar.is_some()
        || input.auxiliary_matrix.is_some()
    {
        return Err(invalid(
            "saved standard ALO received non-standard secondary or auxiliary coordinates",
        ));
    }
    // `require_saved_hessian` below is the saved *unconstrained* penalized
    // Hessian: `compute_alo_from_input` feeds it straight into the classical
    // one-step leave-one-out formula, which assumes a single quadratic
    // neighborhood around beta. A `bounded()` term's active box constraint
    // breaks that assumption — the true leave-one-out geometry at an active
    // bound is piecewise, not a single quadratic — so replaying the saved
    // Hessian would silently ignore the constraint. Surface that gap
    // explicitly (this dispatcher never refits, so there is no constrained
    // alternative to fall back to) instead of reporting a leverage that
    // quietly assumes the bound away.
    if model
        .resolved_termspec
        .as_ref()
        .is_some_and(TermCollectionSpec::has_bounded_linear_terms)
    {
        return Err(invalid(
            "saved standard ALO does not yet support bounded() coefficients: leave-one-out \
             geometry for a box-constrained coefficient is not a single unconstrained \
             quadratic, so replaying the saved penalized Hessian would silently ignore the \
             constraint",
        ));
    }
    if let Some((row, weight)) = observations
        .prior_weights
        .iter()
        .copied()
        .enumerate()
        .find(|(_, weight)| !weight.is_finite() || *weight < 0.0)
    {
        return Err(invalid(format!(
            "saved standard ALO prior weight[{row}] must be finite and non-negative, got {weight}"
        )));
    }

    let fit = model.payload().fit_result.as_ref().ok_or_else(|| {
        invalid("saved standard ALO requires a canonical fitted coefficient state")
    })?;
    if fit.blocks.len() != 1 {
        return Err(invalid(format!(
            "saved standard ALO requires exactly one affine coefficient block; got {}",
            fit.blocks.len()
        )));
    }
    let beta = &fit.blocks[0].beta;
    if input.design.ncols() != beta.len() {
        return Err(invalid(format!(
            "saved standard ALO design has {} columns; fitted affine block has {} coefficients",
            input.design.ncols(),
            beta.len()
        )));
    }
    let geometry = require_saved_geometry(model, class, beta.len())?;
    let eta = input.design.dot(beta) + &input.offset;
    let likelihood =
        GlmLikelihoodSpec::try_new(model.likelihood(), fit.likelihood_scale.clone())
            .map_err(|error| invalid(format!("saved standard ALO likelihood scale: {error}")))?;
    let mut mean = Array1::<f64>::zeros(n);
    let mut working_weights = Array1::<f64>::zeros(n);
    let mut working_response = Array1::<f64>::zeros(n);
    gam_solve::pirls::update_glmvectors_by_family(
        observations.response.view(),
        &eta,
        &likelihood,
        observations.prior_weights.view(),
        &mut mean,
        &mut working_weights,
        &mut working_response,
    )?;
    let cov_scale = standard_alo_covariance_scale(&likelihood, fit.standard_deviation)?;
    let (mut active_designs, active_ranges) = pullback_saved_coordinate_designs(
        class,
        geometry.gauge,
        vec![input.design.clone()],
        vec![0..beta.len()],
    )?;
    if active_ranges.len() != 1 || active_ranges[0] != (0..geometry.gauge.reduced_total()) {
        return Err(invalid(
            "saved standard ALO gauge does not expose every active coordinate to its sole fitted block",
        ));
    }
    let dense_design = active_designs
        .pop()
        .expect("one standard ALO design was constructed")
        .to_dense();
    let scalar = compute_alo_from_input(&AloInput::from_penalized_hessian_with_working_state(
        geometry.penalized_hessian,
        &dense_design,
        &eta,
        &input.offset,
        cov_scale,
        &working_weights,
        &working_response,
    ))?;

    let eta_tilde = scalar
        .eta_tilde
        .iter()
        .copied()
        .map(|value| Array1::from_vec(vec![value]))
        .collect::<Vec<_>>();
    let alo_variance = scalar
        .se_sandwich
        .iter()
        .copied()
        .map(|standard_error| Array1::from_vec(vec![standard_error * standard_error]))
        .collect::<Vec<_>>();
    // Model-based posterior predictive variance: the scalar path's Bayesian
    // SE squared (cov_scale·x_iᵀH⁻¹x_i), the same quantity the multi-block core
    // surfaces as diag(A_i) (#2301).
    let predictive_variance = scalar
        .se_bayes
        .iter()
        .copied()
        .map(|standard_error| Array1::from_vec(vec![standard_error * standard_error]))
        .collect::<Vec<_>>();
    let mut cook_distance = Array1::<f64>::zeros(n);
    for row in 0..n {
        let deletion = scalar.eta_tilde[row] - eta[row];
        // Cook-type influence Δηᵀ C_i Δη with C_i the row score covariance
        // (Fisher information), matching the multi-block convention. The
        // replayed working weight is that Fisher information up to the same
        // covariance scale the Hessian omits: w_i/σ̂² for the scale-free
        // profiled Gaussian, w_i itself when W already carries 1/φ.
        let cook = working_weights[row] / cov_scale * deletion * deletion;
        if !cook.is_finite() || cook < 0.0 {
            return Err(invalid(format!(
                "saved standard ALO Cook distance is invalid at row {row}: {cook}"
            )));
        }
        cook_distance[row] = cook;
    }
    Ok(SavedModelAloDiagnostics {
        model_class: class,
        coordinate_names: vec!["eta".to_string()],
        diagnostics: MultiBlockAloDiagnostics {
            eta_tilde,
            leverage: scalar.leverage,
            alo_variance,
            predictive_variance,
            cook_distance,
        },
    })
}

fn compute_saved_multicoordinate_core(
    class: PredictModelClass,
    coordinate_names: Vec<String>,
    coordinate_designs: Vec<DesignMatrix>,
    coordinate_ranges: Vec<Range<usize>>,
    geometry: SavedAloGeometry<'_>,
    observed_hessians: Vec<Array2<f64>>,
    scores: Vec<Array1<f64>>,
    coordinate_values: Vec<Array1<f64>>,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    let (active_designs, active_ranges) = pullback_saved_coordinate_designs(
        class,
        geometry.gauge,
        coordinate_designs,
        coordinate_ranges,
    )?;
    let score_covariances = scores.iter().map(score_outer_product).collect::<Vec<_>>();
    let diagnostics = compute_multiblock_alo(&MultiBlockAloInput {
        n_obs: scores.len(),
        n_coordinates: coordinate_names.len(),
        coordinate_designs: &active_designs,
        coordinate_coefficient_ranges: &active_ranges,
        penalized_hessian: geometry.penalized_hessian,
        observed_hessians: &observed_hessians,
        score_covariances: &score_covariances,
        scores: &scores,
        coordinate_values: &coordinate_values,
    })?;
    Ok(SavedModelAloDiagnostics {
        model_class: class,
        coordinate_names,
        diagnostics,
    })
}

fn compute_gaussian_location_scale_alo(
    model: &FittedModel,
    input: &PredictInput,
    observations: &SavedAloObservations,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    let class = PredictModelClass::GaussianLocationScale;
    let secondary_design = require_location_scale_inputs(class, input, observations)?;
    let fit = model.payload().fit_result.as_ref().ok_or_else(|| {
        invalid("saved Gaussian location-scale ALO requires a canonical fit result")
    })?;
    let beta_mean = gaussian_location_scale_mean_beta(fit)
        .ok_or_else(|| invalid("saved Gaussian location-scale ALO is missing the mean block"))?;
    let beta_scale = location_scale_noise_beta(fit).ok_or_else(|| {
        invalid("saved Gaussian location-scale ALO is missing the log-scale block")
    })?;
    let runtime = model.saved_prediction_runtime().map_err(|error| {
        invalid(format!(
            "saved Gaussian location-scale ALO runtime: {error}"
        ))
    })?;
    let wiggle = runtime.link_wiggle;
    let wiggle_beta = wiggle
        .as_ref()
        .map_or(&[][..], |runtime| runtime.beta.as_slice());
    let parameter_dimension = beta_mean.len() + beta_scale.len() + wiggle_beta.len();
    let geometry = require_saved_geometry(model, class, parameter_dimension)?;
    let base_mean = input.design.dot(&beta_mean) + &input.offset;
    let eta_scale = secondary_eta(input, secondary_design, &beta_scale);
    let n = observations.response.len();
    let (basis, basis_d1, basis_d2) = match wiggle.as_ref() {
        Some(runtime) => {
            runtime.derivative_q0(&base_mean).map_err(|error| {
                invalid(format!("saved Gaussian location-scale ALO warp: {error}"))
            })?;
            (
                runtime.constrained_basis(&base_mean, BasisOptions::value()),
                runtime.constrained_basis(&base_mean, BasisOptions::first_derivative()),
                runtime.constrained_basis(&base_mean, BasisOptions::second_derivative()),
            )
        }
        None => (
            Ok(Array2::zeros((n, 0))),
            Ok(Array2::zeros((n, 0))),
            Ok(Array2::zeros((n, 0))),
        ),
    };
    let basis =
        basis.map_err(|error| invalid(format!("saved Gaussian ALO warp basis: {error}")))?;
    let basis_d1 =
        basis_d1.map_err(|error| invalid(format!("saved Gaussian ALO warp d1: {error}")))?;
    let basis_d2 =
        basis_d2.map_err(|error| invalid(format!("saved Gaussian ALO warp d2: {error}")))?;
    let response_scale =
        gam_models::inference::model::gaussian_location_scale_saved_response_scale(model.payload())
            .map_err(|error| invalid(format!("saved Gaussian location-scale ALO: {error}")))?;
    let sigma_floor =
        gam_models::inference::model::gaussian_location_scale_saved_sigma_floor(model.payload())
            .map_err(|error| invalid(format!("saved Gaussian location-scale ALO: {error}")))?;

    let mut observed_hessians = Vec::with_capacity(n);
    let mut scores = Vec::with_capacity(n);
    let mut coordinate_values = Vec::with_capacity(n);
    for row in 0..n {
        let basis_row = basis.row(row);
        let basis_d1_row = basis_d1.row(row);
        let basis_d2_row = basis_d2.row(row);
        let geometry = gaussian_location_scale_alo_row_geometry(GaussianLocationScaleAloRowInput {
            row,
            y: observations.response[row],
            base_mean: base_mean[row],
            eta_log_sigma: eta_scale[row],
            prior_weight: observations.prior_weights[row],
            response_scale,
            sigma_floor,
            wiggle_basis: basis_row.as_slice().expect("basis row contiguous"),
            wiggle_basis_d1: basis_d1_row
                .as_slice()
                .expect("basis derivative row contiguous"),
            wiggle_basis_d2: basis_d2_row
                .as_slice()
                .expect("basis second derivative row contiguous"),
            wiggle_beta,
        })
        .map_err(|reason| invalid(format!("saved Gaussian ALO row {row}: {reason}")))?;
        observed_hessians.push(geometry.observed_hessian);
        scores.push(geometry.nll_score);
        let mut values = Array1::<f64>::zeros(2 + wiggle_beta.len());
        values[0] = base_mean[row];
        values[1] = eta_scale[row];
        for (coordinate, &value) in wiggle_beta.iter().enumerate() {
            values[2 + coordinate] = value;
        }
        coordinate_values.push(values);
    }
    let (designs, ranges, names) = location_scale_coordinate_layout(
        &input.design,
        secondary_design,
        beta_mean.len(),
        beta_scale.len(),
        wiggle_beta.len(),
        "mean-base",
        "log-sigma",
    );
    compute_saved_multicoordinate_core(
        class,
        names,
        designs,
        ranges,
        geometry,
        observed_hessians,
        scores,
        coordinate_values,
    )
}

fn compute_binomial_location_scale_alo(
    model: &FittedModel,
    input: &PredictInput,
    observations: &SavedAloObservations,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    let class = PredictModelClass::BinomialLocationScale;
    let secondary_design = require_location_scale_inputs(class, input, observations)?;
    let fit = model.payload().fit_result.as_ref().ok_or_else(|| {
        invalid("saved binomial location-scale ALO requires a canonical fit result")
    })?;
    let beta_threshold = binomial_location_scale_threshold_beta(fit).ok_or_else(|| {
        invalid("saved binomial location-scale ALO is missing the threshold block")
    })?;
    let beta_scale = location_scale_noise_beta(fit).ok_or_else(|| {
        invalid("saved binomial location-scale ALO is missing the log-scale block")
    })?;
    let runtime = model.saved_prediction_runtime().map_err(|error| {
        invalid(format!(
            "saved binomial location-scale ALO runtime: {error}"
        ))
    })?;
    let inverse_link = runtime.inverse_link.ok_or_else(|| {
        invalid("saved binomial location-scale ALO is missing its resolved inverse link")
    })?;
    let wiggle = runtime.link_wiggle;
    let wiggle_beta = wiggle
        .as_ref()
        .map_or(&[][..], |runtime| runtime.beta.as_slice());
    let parameter_dimension = beta_threshold.len() + beta_scale.len() + wiggle_beta.len();
    let geometry = require_saved_geometry(model, class, parameter_dimension)?;
    let threshold_eta = input.design.dot(&beta_threshold) + &input.offset;
    let eta_scale = secondary_eta(input, secondary_design, &beta_scale);
    // Replay the fitted binomial map exactly. This deliberately does not use
    // the survival prediction saturation helper: a non-representable q0 is a
    // factual saved-row geometry failure here, not a value to replace before
    // evaluating the fitted warp basis.
    let q0 = Array1::from_shape_fn(threshold_eta.len(), |row| {
        -threshold_eta[row] * (-eta_scale[row]).exp()
    });
    let n = observations.response.len();
    let (basis, basis_d1, basis_d2) = match wiggle.as_ref() {
        Some(runtime) => {
            runtime.derivative_q0(&q0).map_err(|error| {
                invalid(format!("saved binomial location-scale ALO warp: {error}"))
            })?;
            (
                runtime.constrained_basis(&q0, BasisOptions::value()),
                runtime.constrained_basis(&q0, BasisOptions::first_derivative()),
                runtime.constrained_basis(&q0, BasisOptions::second_derivative()),
            )
        }
        None => (
            Ok(Array2::zeros((n, 0))),
            Ok(Array2::zeros((n, 0))),
            Ok(Array2::zeros((n, 0))),
        ),
    };
    let basis =
        basis.map_err(|error| invalid(format!("saved binomial ALO warp basis: {error}")))?;
    let basis_d1 =
        basis_d1.map_err(|error| invalid(format!("saved binomial ALO warp d1: {error}")))?;
    let basis_d2 =
        basis_d2.map_err(|error| invalid(format!("saved binomial ALO warp d2: {error}")))?;

    let mut observed_hessians = Vec::with_capacity(n);
    let mut scores = Vec::with_capacity(n);
    let mut coordinate_values = Vec::with_capacity(n);
    for row in 0..n {
        let basis_row = basis.row(row);
        let basis_d1_row = basis_d1.row(row);
        let basis_d2_row = basis_d2.row(row);
        let geometry = binomial_location_scale_alo_row_geometry(BinomialLocationScaleAloRowInput {
            y: observations.response[row],
            threshold_eta: threshold_eta[row],
            eta_log_sigma: eta_scale[row],
            prior_weight: observations.prior_weights[row],
            inverse_link: &inverse_link,
            wiggle_basis: basis_row.as_slice().expect("basis row contiguous"),
            wiggle_basis_d1: basis_d1_row
                .as_slice()
                .expect("basis derivative row contiguous"),
            wiggle_basis_d2: basis_d2_row
                .as_slice()
                .expect("basis second derivative row contiguous"),
            wiggle_beta,
        })
        .map_err(|reason| invalid(format!("saved binomial ALO row {row}: {reason}")))?;
        observed_hessians.push(geometry.observed_hessian);
        scores.push(geometry.nll_score);
        let mut values = Array1::<f64>::zeros(2 + wiggle_beta.len());
        values[0] = threshold_eta[row];
        values[1] = eta_scale[row];
        for (coordinate, &value) in wiggle_beta.iter().enumerate() {
            values[2 + coordinate] = value;
        }
        coordinate_values.push(values);
    }
    let (designs, ranges, names) = location_scale_coordinate_layout(
        &input.design,
        secondary_design,
        beta_threshold.len(),
        beta_scale.len(),
        wiggle_beta.len(),
        "threshold",
        "log-sigma",
    );
    compute_saved_multicoordinate_core(
        class,
        names,
        designs,
        ranges,
        geometry,
        observed_hessians,
        scores,
        coordinate_values,
    )
}

fn dispersion_kind(response: &ResponseFamily) -> Result<DispersionFamilyKind, EstimationError> {
    match response {
        ResponseFamily::NegativeBinomial { .. } => Ok(DispersionFamilyKind::NegativeBinomial),
        ResponseFamily::Gamma => Ok(DispersionFamilyKind::Gamma),
        ResponseFamily::Beta { .. } => Ok(DispersionFamilyKind::Beta),
        ResponseFamily::Tweedie { p } => Ok(DispersionFamilyKind::Tweedie { p: *p }),
        response => Err(invalid(format!(
            "saved dispersion location-scale ALO cannot replay response family {response:?}"
        ))),
    }
}

fn compute_dispersion_location_scale_alo(
    model: &FittedModel,
    input: &PredictInput,
    observations: &SavedAloObservations,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    let class = PredictModelClass::DispersionLocationScale;
    let secondary_design = require_location_scale_inputs(class, input, observations)?;
    let fit = model.payload().fit_result.as_ref().ok_or_else(|| {
        invalid("saved dispersion location-scale ALO requires a canonical fit result")
    })?;
    let beta_mean = gaussian_location_scale_mean_beta(fit)
        .ok_or_else(|| invalid("saved dispersion location-scale ALO is missing the mean block"))?;
    let beta_dispersion = location_scale_noise_beta(fit).ok_or_else(|| {
        invalid("saved dispersion location-scale ALO is missing the precision block")
    })?;
    let parameter_dimension = beta_mean.len() + beta_dispersion.len();
    let geometry = require_saved_geometry(model, class, parameter_dimension)?;
    let eta_mean = input.design.dot(&beta_mean) + &input.offset;
    let eta_dispersion = secondary_eta(input, secondary_design, &beta_dispersion);
    let kind = dispersion_kind(&model.payload().family_state.likelihood().response)?;
    let n = observations.response.len();
    let mut observed_hessians = Vec::with_capacity(n);
    let mut scores = Vec::with_capacity(n);
    let mut coordinate_values = Vec::with_capacity(n);
    for row in 0..n {
        let geometry = dispersion_alo_row_geometry(
            kind,
            row,
            observations.response[row],
            eta_mean[row],
            eta_dispersion[row],
            observations.prior_weights[row],
        )
        .map_err(|reason| invalid(format!("saved dispersion ALO row {row}: {reason}")))?;
        let score = Array1::from_vec(geometry.nll_score.to_vec());
        let hessian = Array2::from_shape_vec(
            (2, 2),
            geometry.observed_hessian.into_iter().flatten().collect(),
        )
        .expect("fixed 2x2 dispersion geometry");
        observed_hessians.push(hessian);
        scores.push(score);
        coordinate_values.push(Array1::from_vec(vec![eta_mean[row], eta_dispersion[row]]));
    }
    let (designs, ranges, names) = location_scale_coordinate_layout(
        &input.design,
        secondary_design,
        beta_mean.len(),
        beta_dispersion.len(),
        0,
        "mean",
        "log-precision",
    );
    compute_saved_multicoordinate_core(
        class,
        names,
        designs,
        ranges,
        geometry,
        observed_hessians,
        scores,
        coordinate_values,
    )
}

/// Dispatch exact saved-H ALO for every location-scale model class.
///
/// This path never refits and never substitutes another model. The saved
/// penalized Hessian, row likelihood and coefficient topology must all be
/// present and dimensionally aligned or the request fails factually.
fn compute_saved_location_scale_alo(
    model: &FittedModel,
    input: &PredictInput,
    observations: &SavedAloObservations,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    match model.predict_model_class() {
        PredictModelClass::GaussianLocationScale => {
            compute_gaussian_location_scale_alo(model, input, observations)
        }
        PredictModelClass::BinomialLocationScale => {
            compute_binomial_location_scale_alo(model, input, observations)
        }
        PredictModelClass::DispersionLocationScale => {
            compute_dispersion_location_scale_alo(model, input, observations)
        }
        class => Err(invalid(format!(
            "saved location-scale ALO dispatcher received model class {}",
            class.name()
        ))),
    }
}

/// Replay exact saved-H ALO for every fitted Bernoulli marginal-slope mode.
fn compute_saved_bernoulli_marginal_slope_alo(
    model: &FittedModel,
    input: &PredictInput,
    observations: &SavedAloObservations,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    let class = PredictModelClass::BernoulliMarginalSlope;
    if model.predict_model_class() != class {
        return Err(invalid(format!(
            "saved marginal-slope ALO dispatcher received model class {}",
            model.predict_model_class().name()
        )));
    }
    let n = observations.response.len();
    if n == 0
        || observations.prior_weights.len() != n
        || input.design.nrows() != n
        || input
            .design_noise
            .as_ref()
            .is_none_or(|design| design.nrows() != n)
    {
        return Err(invalid(format!(
            "saved marginal-slope ALO row mismatch: response={n}, weights={}, marginal_design={}, slope_design={}",
            observations.prior_weights.len(),
            input.design.nrows(),
            input.design_noise.as_ref().map_or(0, DesignMatrix::nrows),
        )));
    }
    if let Some((row, weight)) = observations
        .prior_weights
        .iter()
        .copied()
        .enumerate()
        .find(|(_, weight)| !weight.is_finite() || *weight < 0.0)
    {
        return Err(invalid(format!(
            "saved marginal-slope ALO prior weight[{row}] must be finite and non-negative, got {weight}"
        )));
    }
    let predictor = model
        .bernoulli_marginal_slope_predictor()
        .map_err(|reason| invalid(format!("saved marginal-slope ALO predictor: {reason}")))?;
    let replay =
        predictor.saved_alo_replay(input, &observations.response, &observations.prior_weights)?;
    let marginal_dimension = predictor.beta_marginal.len();
    let slope_dimension = predictor.beta_slope.len();
    let parameter_dimension = marginal_dimension
        + slope_dimension
        + replay.residual_dimension
        + replay.score_warp_dimension
        + replay.link_deviation_dimension;
    let geometry = require_saved_geometry(model, class, parameter_dimension)?;
    let mut observed_hessians = Vec::with_capacity(n);
    let mut scores = Vec::with_capacity(n);
    let mut coordinate_values = Vec::with_capacity(n);
    if replay.rows.len() != n {
        return Err(invalid(format!(
            "saved marginal-slope ALO replay returned {} rows; expected {n}",
            replay.rows.len(),
        )));
    }
    for geometry in replay.rows {
        scores.push(geometry.nll_score);
        observed_hessians.push(geometry.observed_hessian);
        coordinate_values.push(geometry.coordinate_values);
    }
    let secondary_design = input
        .design_noise
        .as_ref()
        .expect("validated marginal-slope design");
    let mut coordinate_designs = Vec::with_capacity(
        2 + replay.residual_dimension
            + replay.score_warp_dimension
            + replay.link_deviation_dimension,
    );
    let mut coordinate_ranges = Vec::with_capacity(coordinate_designs.capacity());
    let mut coordinate_names = Vec::with_capacity(coordinate_designs.capacity());
    coordinate_designs.push(input.design.clone());
    coordinate_ranges.push(0..marginal_dimension);
    coordinate_names.push("marginal-eta".to_string());
    coordinate_designs.push(secondary_design.clone());
    coordinate_ranges.push(marginal_dimension..marginal_dimension + slope_dimension);
    coordinate_names.push("slope".to_string());
    let mut coefficient = marginal_dimension + slope_dimension;
    for coordinate in 0..replay.residual_dimension {
        // gam#2924: each residual coefficient is its own row primary with a
        // unit design, exactly like the flex coordinates below.
        coordinate_designs.push(constant_scalar_design(n));
        coordinate_ranges.push(coefficient..coefficient + 1);
        coordinate_names.push(format!("residual-repair[{coordinate}]"));
        coefficient += 1;
    }
    for coordinate in 0..replay.score_warp_dimension {
        coordinate_designs.push(constant_scalar_design(n));
        coordinate_ranges.push(coefficient..coefficient + 1);
        coordinate_names.push(format!("score-warp[{coordinate}]"));
        coefficient += 1;
    }
    for coordinate in 0..replay.link_deviation_dimension {
        coordinate_designs.push(constant_scalar_design(n));
        coordinate_ranges.push(coefficient..coefficient + 1);
        coordinate_names.push(format!("link-deviation[{coordinate}]"));
        coefficient += 1;
    }
    if coefficient != parameter_dimension {
        return Err(invalid(format!(
            "saved marginal-slope ALO coordinate layout ends at {coefficient}; fitted parameter dimension is {parameter_dimension}"
        )));
    }
    compute_saved_multicoordinate_core(
        class,
        coordinate_names,
        coordinate_designs,
        coordinate_ranges,
        geometry,
        observed_hessians,
        scores,
        coordinate_values,
    )
}

/// Replay exact saved-H ALO for a finite-support transformation-normal fit.
fn compute_saved_transformation_normal_alo(
    model: &FittedModel,
    covariate_design: &DesignMatrix,
    additive_offset: &Array1<f64>,
    observations: &SavedAloObservations,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    let class = PredictModelClass::TransformationNormal;
    if model.predict_model_class() != class {
        return Err(invalid(format!(
            "saved transformation-normal ALO dispatcher received model class {}",
            model.predict_model_class().name()
        )));
    }
    let n = observations.response.len();
    if n == 0
        || observations.prior_weights.len() != n
        || covariate_design.nrows() != n
        || additive_offset.len() != n
    {
        return Err(invalid(format!(
            "saved transformation-normal ALO row mismatch: response={n}, weights={}, design={}, offset={}",
            observations.prior_weights.len(),
            covariate_design.nrows(),
            additive_offset.len(),
        )));
    }
    let payload = model.payload();
    let knots = payload
        .transformation_response_knots
        .as_ref()
        .ok_or_else(|| invalid("saved transformation-normal ALO is missing response knots"))?;
    let transform_rows = payload
        .transformation_response_transform
        .as_ref()
        .ok_or_else(|| {
            invalid("saved transformation-normal ALO is missing its response transform")
        })?;
    let degree = payload
        .transformation_response_degree
        .ok_or_else(|| invalid("saved transformation-normal ALO is missing its response degree"))?;
    let response_median = payload
        .transformation_response_median
        .ok_or_else(|| invalid("saved transformation-normal ALO is missing its response median"))?;
    if knots.is_empty() || transform_rows.is_empty() {
        return Err(invalid(
            "saved transformation-normal ALO response basis metadata is empty",
        ));
    }
    let transform_columns = transform_rows[0].len();
    if transform_columns == 0
        || transform_rows
            .iter()
            .any(|row| row.len() != transform_columns)
    {
        return Err(invalid(
            "saved transformation-normal ALO response transform is empty or ragged",
        ));
    }
    let mut transform = Array2::<f64>::zeros((transform_rows.len(), transform_columns));
    for (row_index, row) in transform_rows.iter().enumerate() {
        for (column_index, &value) in row.iter().enumerate() {
            transform[[row_index, column_index]] = value;
        }
    }
    let knots = Array1::from_vec(knots.clone());
    // Response bases and endpoint bases come from the shared chart helpers, so
    // the ALO replay assembles the transform the way the fit did rather than
    // re-transcribing it: same location column, and endpoint bases stated
    // STRUCTURALLY (`I_k(y_lo) = 0`, `I_k(y_hi) = 1` for an anchored I-spline)
    // instead of re-evaluated at the boundary knots (gam#2680).
    let (response_value_basis, response_derivative_basis) = ctn_response_bases_at(
        observations.response.view(),
        knots.view(),
        degree,
        Some(&transform),
    )
    .map_err(|error| {
        invalid(format!(
            "saved transformation-normal ALO response basis: {error}"
        ))
    })?;
    let response_dimension = transform_columns + CTN_LOCATION_COLUMNS;
    if response_value_basis.ncols() != response_dimension || response_value_basis.nrows() != n {
        return Err(invalid(format!(
            "saved transformation-normal ALO response basis is {}x{}; the saved layout requires {n}x{response_dimension}",
            response_value_basis.nrows(),
            response_value_basis.ncols(),
        )));
    }

    let lower_response = knots[0];
    let upper_response = knots[knots.len() - 1];
    if !(upper_response > lower_response) {
        return Err(invalid(format!(
            "saved transformation-normal ALO support is degenerate: lower={lower_response}, upper={upper_response}"
        )));
    }
    let (lower_basis, upper_basis) = ctn_endpoint_bases(&transform);

    let fit = payload.fit_result.as_ref().ok_or_else(|| {
        invalid("saved transformation-normal ALO requires a canonical fit result")
    })?;
    if fit.blocks.len() != 1 {
        return Err(invalid(format!(
            "saved transformation-normal ALO requires one coefficient block, got {}",
            fit.blocks.len()
        )));
    }
    let beta = &fit.blocks[0].beta;
    let covariate_dimension = covariate_design.ncols();
    let parameter_dimension = response_dimension * covariate_dimension;
    if beta.len() != parameter_dimension {
        return Err(invalid(format!(
            "saved transformation-normal ALO beta has {} entries; response/covariate layout requires {parameter_dimension}",
            beta.len()
        )));
    }
    let geometry = require_saved_geometry(model, class, parameter_dimension)?;
    let mut alpha = Array2::<f64>::zeros((n, response_dimension));
    for component in 0..response_dimension {
        let start = component * covariate_dimension;
        let beta_component = beta
            .slice(s![start..start + covariate_dimension])
            .to_owned();
        alpha
            .column_mut(component)
            .assign(&covariate_design.dot(&beta_component));
    }

    let lower_floor = TRANSFORMATION_MONOTONICITY_EPS * (lower_response - response_median);
    let upper_floor = TRANSFORMATION_MONOTONICITY_EPS * (upper_response - response_median);
    let lower_basis_slice = lower_basis
        .as_slice()
        .expect("owned lower basis contiguous");
    let upper_basis_slice = upper_basis
        .as_slice()
        .expect("owned upper basis contiguous");
    let mut observed_hessians = Vec::with_capacity(n);
    let mut scores = Vec::with_capacity(n);
    let mut coordinate_values = Vec::with_capacity(n);
    for row in 0..n {
        let response_value_row = response_value_basis.row(row);
        let response_derivative_row = response_derivative_basis.row(row);
        let alpha_row = alpha.row(row);
        let geometry = transformation_normal_alo_row_geometry(TransformationNormalAloRowInput {
            response_value_basis: response_value_row
                .as_slice()
                .expect("response value row contiguous"),
            response_derivative_basis: response_derivative_row
                .as_slice()
                .expect("response derivative row contiguous"),
            response_lower_basis: lower_basis_slice,
            response_upper_basis: upper_basis_slice,
            alpha: alpha_row.as_slice().expect("alpha row contiguous"),
            additive_offset: additive_offset[row],
            response_floor_offset: TRANSFORMATION_MONOTONICITY_EPS
                * (observations.response[row] - response_median),
            response_lower_floor_offset: lower_floor,
            response_upper_floor_offset: upper_floor,
            prior_weight: observations.prior_weights[row],
        })
        .map_err(|reason| {
            invalid(format!(
                "saved transformation-normal ALO row {row}: {reason}"
            ))
        })?;
        observed_hessians.push(geometry.observed_hessian);
        scores.push(geometry.nll_score);
        coordinate_values.push(alpha_row.to_owned());
    }
    let coordinate_designs = (0..response_dimension)
        .map(|_| covariate_design.clone())
        .collect::<Vec<_>>();
    let coordinate_ranges = (0..response_dimension)
        .map(|component| {
            let start = component * covariate_dimension;
            start..start + covariate_dimension
        })
        .collect::<Vec<_>>();
    let coordinate_names = (0..response_dimension)
        .map(|component| {
            if component == 0 {
                "location-gamma".to_string()
            } else {
                format!("shape-gamma[{component}]")
            }
        })
        .collect::<Vec<_>>();
    compute_saved_multicoordinate_core(
        class,
        coordinate_names,
        coordinate_designs,
        coordinate_ranges,
        geometry,
        observed_hessians,
        scores,
        coordinate_values,
    )
}

/// Replay exact ALO from one saved-model authority for every fitted class.
///
/// The dispatcher never refits, substitutes a simpler model, or reconstructs
/// a penalized Hessian from covariance. `input` must contain the affine row
/// designs consumed by the fitted likelihood. For transformation-normal fits,
/// that means the persisted covariate design rather than the response-scale
/// prediction quadrature carrier.
pub fn compute_saved_model_alo(
    model: &FittedModel,
    input: &SavedModelAloInput,
    observations: &SavedAloObservations,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    match model.predict_model_class() {
        PredictModelClass::Standard => compute_saved_standard_alo(
            model,
            input
                .require_affine(PredictModelClass::Standard)
                .map_err(invalid)?,
            observations,
        ),
        PredictModelClass::GaussianLocationScale
        | PredictModelClass::BinomialLocationScale
        | PredictModelClass::DispersionLocationScale => {
            let class = model.predict_model_class();
            compute_saved_location_scale_alo(
                model,
                input.require_affine(class).map_err(invalid)?,
                observations,
            )
        }
        PredictModelClass::BernoulliMarginalSlope => compute_saved_bernoulli_marginal_slope_alo(
            model,
            input
                .require_affine(PredictModelClass::BernoulliMarginalSlope)
                .map_err(invalid)?,
            observations,
        ),
        PredictModelClass::TransformationNormal => compute_saved_transformation_normal_alo(
            model,
            &input
                .require_affine(PredictModelClass::TransformationNormal)
                .map_err(invalid)?
                .design,
            &input
                .require_affine(PredictModelClass::TransformationNormal)
                .map_err(invalid)?
                .offset,
            observations,
        ),
        PredictModelClass::Survival => match input {
            SavedModelAloInput::Survival(rows) => {
                survival::compute_saved_survival_alo(model, rows, observations)
            }
            SavedModelAloInput::Affine(_) => Err(invalid(
                "saved survival ALO requires typed entry/exit/derivative row geometry",
            )),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_alo_pulls_raw_rows_through_rectangular_gauge() {
        // beta_raw = T theta_active + a with three reported coefficients but
        // only two fitted directions.  The local coordinate touches raw rows
        // 1..3, so its active Jacobian must be X_local * T[1..3, :].
        let gauge = Gauge {
            t_full: Array2::from_shape_vec((3, 2), vec![1.0, 0.0, 0.5, 2.0, -1.0, 3.0])
                .expect("3x2 gauge"),
            affine_shift: Array1::from_vec(vec![4.0, -2.0, 1.0]),
            block_starts_raw: vec![0, 3],
            block_starts_reduced: vec![0, 2],
        };
        gauge.validate().expect("rectangular gauge is valid");
        let raw_design =
            Array2::from_shape_vec((2, 2), vec![2.0, 4.0, -1.0, 3.0]).expect("2x2 raw row design");
        let expected = raw_design.dot(&gauge.t_full.slice(s![1..3, ..]));

        let (active_designs, active_ranges) = pullback_saved_coordinate_designs(
            PredictModelClass::Standard,
            &gauge,
            vec![DesignMatrix::from(raw_design)],
            vec![1..3],
        )
        .expect("exact active-row pullback");

        assert_eq!(active_ranges, vec![0..2]);
        assert_eq!(active_designs[0].to_dense(), expected);
    }

    #[test]
    fn standard_alo_covariance_scale_restores_only_the_profiled_gaussian_scale() {
        // The saved covariance is the unscaled inverse penalized Hessian; only
        // a profiled Gaussian carries sigma^2 outside it. A fixed-shape Gamma
        // folds its dispersion into the working weights, so its scale is 1.
        let gaussian = GlmLikelihoodSpec::try_new(
            gam_spec::LikelihoodSpec::gaussian_identity(),
            gam_spec::LikelihoodScaleMetadata::ProfiledGaussian,
        )
        .expect("profiled Gaussian");
        assert_eq!(
            standard_alo_covariance_scale(&gaussian, 1.5).expect("scale"),
            2.25
        );
        let gamma = GlmLikelihoodSpec::try_new(
            gam_spec::LikelihoodSpec::gamma_log(),
            gam_spec::LikelihoodScaleMetadata::FixedGammaShape { shape: 4.0 },
        )
        .expect("fixed-shape Gamma");
        assert_eq!(
            standard_alo_covariance_scale(&gamma, 1.5).expect("scale"),
            1.0
        );
        assert!(standard_alo_covariance_scale(&gaussian, 0.0).is_err());
    }
}
