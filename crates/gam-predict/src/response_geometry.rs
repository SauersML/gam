//! GAMs whose response lies on a manifold: a direction, a composition, a covariance matrix.
//!
//! The responses are taken to the tangent space at a base point, in an orthonormal basis of
//! it, and their coordinates are fitted together as one Gaussian GAM with one smoothing
//! parameter per penalty for all of them
//! ([`gam_models::response_geometry::fit_shared_tangent_reml`]). Predictions go back through
//! the exponential map. The fit does not depend on the basis, so it does not depend on the
//! axes of the response either. In a `constant_curvature` geometry the curvature is estimated
//! first, from the responses, and the chart is built at the estimate.

use faer::Side;
use gam_data::{ColumnKindTag, EncodedDataset, SchemaColumn};
use gam_geometry::response_geometry::{
    ResponseCurvatureFit, ResponseGeometry, ResponseManifold, fit_response_curvature,
};
use gam_linalg::faer_ndarray::FaerEigh;
use gam_model_api::saved_model::{SavedModelError, read_saved_model_bytes, saved_model_text};
use gam_models::fit_orchestration::{FitConfig, WorkflowError, drop_zero_weight_rows};
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::fit_provisioned_standard_formula;
use gam_models::response_geometry::{
    SharedTangentPenalty, SharedTangentRemlRequest, fit_shared_tangent_reml,
};
use gam_solve::estimate::EstimationError;
use gam_terms::inference::formula_dsl::parse_formula;
use ndarray::{Array1, Array2, ArrayD, Axis};
use serde::{Deserialize, Serialize};

/// The kind of a saved response-geometry model.
pub const SAVED_RESPONSE_GEOMETRY_KIND: &str = "response-geometry";
const SAVED_RESPONSE_GEOMETRY_VERSION: u64 = 1;

/// The column the scalar template model is fitted on.
const TEMPLATE_RESPONSE_COLUMN: &str = "__gamfit_response_geometry_shared";

/// Coverage of the profile-likelihood interval of an estimated curvature.
const CURVATURE_INTERVAL_LEVEL: f64 = 0.95;

/// Why a response-geometry fit, load or prediction returned no result.
#[derive(Debug)]
pub enum ResponseGeometryError {
    /// The request, the data or a saved container is not usable.
    Invalid(String),
    /// The scalar template fit failed.
    Fit(WorkflowError),
    /// The joint tangent REML failed; its typed error carries resume evidence.
    Engine(EstimationError),
    /// The fitted model cannot be saved.
    Saved(SavedModelError),
}

impl std::fmt::Display for ResponseGeometryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::Fit(error) => write!(f, "{error}"),
            Self::Engine(error) => write!(f, "{error}"),
            Self::Saved(error) => write!(f, "{error}"),
        }
    }
}

impl From<String> for ResponseGeometryError {
    fn from(message: String) -> Self {
        Self::Invalid(message)
    }
}

/// What a response-geometry fit takes beyond the formula, the table and the scalar fit
/// configuration.
#[derive(Clone, Debug)]
pub struct ResponseGeometryRequest {
    /// A label [`ResponseGeometry::parse`] reads, or `constant_curvature` for one whose
    /// curvature is estimated.
    pub geometry: String,
    /// The columns of the response, in the order of its coordinates.
    pub response_columns: Vec<String>,
    /// The precision of the residuals, a quadratic form on tangents in the columns of the
    /// response: one `(D, D)` matrix, or one per row in `(N, D, D)`.
    pub fisher_rao_w: Option<ArrayD<f64>>,
}

/// The estimated curvature of a constant-curvature fit (#944, #1104).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CurvatureEstimate {
    pub kappa_hat: f64,
    pub ci_level: f64,
    pub ci_lo: f64,
    pub ci_hi: f64,
    pub ci_lo_at_bound: bool,
    pub ci_hi_at_bound: bool,
    pub verdict: String,
    pub flatness_lr: f64,
    pub flatness_pvalue: f64,
    pub railed_at_resolution_limit: bool,
    pub railed_at_hyperbolic_resolution_limit: bool,
    pub kappa_r2: f64,
    pub characteristic_radius: f64,
}

impl From<&ResponseCurvatureFit> for CurvatureEstimate {
    fn from(fit: &ResponseCurvatureFit) -> Self {
        Self {
            kappa_hat: fit.kappa_hat,
            ci_level: CURVATURE_INTERVAL_LEVEL,
            ci_lo: fit.profile_ci.ci_lo,
            ci_hi: fit.profile_ci.ci_hi,
            ci_lo_at_bound: fit.profile_ci.lo_at_bound,
            ci_hi_at_bound: fit.profile_ci.hi_at_bound,
            verdict: match fit.profile_ci.verdict {
                gam_geometry::CurvatureVerdict::Spherical => "spherical",
                gam_geometry::CurvatureVerdict::Hyperbolic => "hyperbolic",
                gam_geometry::CurvatureVerdict::Flat => "flat",
            }
            .to_string(),
            flatness_lr: fit.flatness.lr_stat,
            flatness_pvalue: fit.flatness.p_value,
            railed_at_resolution_limit: fit.railed_at_resolution_limit,
            railed_at_hyperbolic_resolution_limit: fit.railed_at_hyperbolic_resolution_limit,
            kappa_r2: fit.kappa_r2,
            characteristic_radius: fit.characteristic_radius,
        }
    }
}

/// One penalty of the joint fit, which every tangent coordinate shares.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SharedPenalty {
    /// The term it belongs to.
    pub term: Option<String>,
    pub lambda: f64,
    /// The effective degrees of freedom it leaves its range, over all coordinates.
    pub edf: f64,
}

/// A fitted GAM with a response on a manifold.
#[derive(Clone, Serialize, Deserialize)]
pub struct ResponseGeometryModel {
    pub formula: String,
    /// The label of the geometry; the one of an estimated curvature carries the estimate.
    pub response_geometry: String,
    pub response_columns: Vec<String>,
    /// Where the tangent chart sits.
    pub base_point: Array1<f64>,
    pub curvature: Option<CurvatureEstimate>,
    pub reml_score: f64,
    /// The variance of the residuals in each direction of the tangent space, in squared
    /// geodesic distance.
    pub sigma2: f64,
    pub penalties: Vec<SharedPenalty>,
    /// A scalar model of one tangent coordinate. Predictions use its design.
    template: FittedModel,
    /// What each column of that design adds to the tangent: `K × D`, in the columns of the
    /// response.
    coefficients: Array2<f64>,
}

fn column(dataset: &EncodedDataset, name: &str) -> Result<Array1<f64>, String> {
    let index = dataset
        .headers
        .iter()
        .position(|header| header == name)
        .ok_or_else(|| format!("response geometry column missing from data: {name:?}"))?;
    Ok(dataset.values.column(index).to_owned())
}

/// `dataset` with one more continuous column.
fn with_column(dataset: &EncodedDataset, name: &str, values: &Array1<f64>) -> Result<EncodedDataset, String> {
    if dataset.headers.iter().any(|header| header == name) {
        return Err(format!("response geometry reserved column already exists: {name}"));
    }
    let (rows, cols) = dataset.values.dim();
    let mut augmented = Array2::<f64>::zeros((rows, cols + 1));
    augmented.slice_mut(ndarray::s![.., ..cols]).assign(&dataset.values);
    augmented.column_mut(cols).assign(values);
    let mut schema = dataset.schema.clone();
    schema.columns.push(SchemaColumn {
        name: name.to_string(),
        kind: ColumnKindTag::Continuous,
        levels: Vec::new(),
    });
    let mut headers = dataset.headers.clone();
    headers.push(name.to_string());
    let mut column_kinds = dataset.column_kinds.clone();
    column_kinds.push(ColumnKindTag::Continuous);
    Ok(EncodedDataset {
        headers,
        values: augmented,
        schema,
        column_kinds,
    })
}

/// The right-hand side of `response ~ terms`.
fn formula_rhs(formula: &str) -> Result<&str, String> {
    match formula.split_once('~') {
        Some((_, rhs)) if !rhs.trim().is_empty() => Ok(rhs.trim()),
        _ => Err("response-geometry formula must have the form 'response ~ terms'".to_string()),
    }
}

fn gaussian_identity(fit_config: &FitConfig) -> FitConfig {
    let mut config = fit_config.clone();
    config.family = Some("gaussian".to_string());
    config.link = Some("identity".to_string());
    config
}

/// The request-document fields a response-geometry fit cannot honour, with the name each
/// carries at the front doors. The joint tangent REML materializes the formula and the
/// weights alone, so any other model field would reach the template the predictions are
/// designed from but not the fit its coefficients come from; it is refused instead of
/// fitting a different model than the one requested.
const UNSUPPORTED_REQUEST_FIELDS: &[(&str, &str)] = &[
    ("link", "link"),
    ("flexible_link", "flexible_link"),
    ("offset", "offset"),
    ("noise_offset", "noise_offset"),
    ("noise_formula", "noise_formula"),
    ("slope_formula", "slope_formula"),
    ("z_column", "z_column"),
    ("residual_columns", "residual_columns"),
    ("survival_likelihood", "survival_likelihood"),
    ("survival_time_anchor", "survival_time_anchor"),
    ("baseline_target", "baseline_target"),
    ("baseline_scale", "baseline_scale"),
    ("baseline_shape", "baseline_shape"),
    ("baseline_rate", "baseline_rate"),
    ("baseline_makeham", "baseline_makeham"),
    ("frailty_kind", "frailty_kind"),
    ("frailty_sd", "frailty_sd"),
    ("hazard_loading", "hazard_loading"),
    ("transformation_normal", "transformation_normal"),
    ("ctn_stage1", "transformation_normal_stage1"),
    ("frozen_ctn", "transformation_normal_stage1"),
    ("expectile_tau", "expectile_tau"),
    ("scale_dimensions", "scale_dimensions"),
    ("firth", "firth"),
    ("latent_coordinates", "latents"),
    ("analytic_penalties", "penalties"),
    ("smooths", "smooths"),
    ("precision_hyperpriors", "precision_hyperpriors"),
];

/// The front-door names of the unsupported fields `document` sets. A field is set when it
/// holds anything but `null` or `false`; `family` is set when it names anything but
/// `auto`, since the tangent coordinates are Gaussian identity by construction.
fn unsupported_request_fields(document: &serde_json::Map<String, serde_json::Value>) -> Vec<&'static str> {
    let is_set = |value: &serde_json::Value| {
        !matches!(value, serde_json::Value::Null | serde_json::Value::Bool(false))
    };
    let mut names: Vec<&'static str> = Vec::new();
    if document
        .get("family")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|family| !family.eq_ignore_ascii_case("auto"))
    {
        names.push("family");
    }
    for &(key, name) in UNSUPPORTED_REQUEST_FIELDS {
        if document.get(key).is_some_and(is_set) && !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

/// Fit a response-geometry GAM.
///
/// `config` is the scalar fit request document. The tangent coordinates are Gaussian with an
/// identity link, so it carries the weights and nothing that names another model
/// (`UNSUPPORTED_REQUEST_FIELDS`).
pub fn fit_response_geometry(
    dataset: &EncodedDataset,
    formula: &str,
    request: &ResponseGeometryRequest,
    config: &str,
) -> Result<ResponseGeometryModel, ResponseGeometryError> {
    let document: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(config).map_err(|err| format!("invalid fit config object: {err}"))?;
    let unsupported = unsupported_request_fields(&document);
    if !unsupported.is_empty() {
        return Err(ResponseGeometryError::Invalid(format!(
            "{} {} not supported with response_geometry",
            unsupported.join(", "),
            if unsupported.len() == 1 { "is" } else { "are" }
        )));
    }
    let fit_config = gam_config::parse_fit_config_json(Some(config))?;
    let weights_of = |dataset: &EncodedDataset| -> Result<Option<Array1<f64>>, String> {
        let name = fit_config.weight_column.as_deref().map(str::trim);
        name.map(|name| column(dataset, name)).transpose()
    };
    // A row of weight zero is a deleted row.
    let all_weights = weights_of(dataset)?;
    let kept: Vec<usize> = (0..dataset.values.nrows())
        .filter(|&row| all_weights.as_ref().is_none_or(|weights| weights[row] != 0.0))
        .collect();
    let dataset = drop_zero_weight_rows(dataset, &fit_config).map_err(ResponseGeometryError::Fit)?;
    let weights = weights_of(&dataset)?;

    let columns = request.response_columns.len();
    let mut values = Array2::<f64>::zeros((kept.len(), columns));
    for (name, mut values) in request.response_columns.iter().zip(values.columns_mut()) {
        values.assign(&column(&dataset, name)?);
    }
    let (geometry, curvature) = if request.geometry.trim().eq_ignore_ascii_case("constant_curvature") {
        // The criterion scores the responses as noise around one point. A curve they follow
        // counts as noise too, and moves the estimate far from the truth.
        let parsed = parse_formula(formula).map_err(|error| error.to_string())?;
        if !parsed.terms.is_empty() {
            return Err(ResponseGeometryError::Invalid(
                "the curvature of the response space cannot be estimated beside predictors; name \
                 it, as in constant_curvature(curvature=-1), or estimate it with a formula \
                 without terms (y ~ 1)"
                    .to_string(),
            ));
        }
        let fit = fit_response_curvature(
            values.view(),
            weights.as_ref().map(|w| w.view()),
            CURVATURE_INTERVAL_LEVEL,
        )
        .map_err(|error| error.to_string())?;
        let manifold = ResponseManifold::ConstantCurvature {
            dim: columns,
            kappa: fit.kappa_hat,
        };
        (ResponseGeometry::Curved(manifold), Some(CurvatureEstimate::from(&fit)))
    } else {
        (ResponseGeometry::parse(&request.geometry, columns)?, None)
    };
    let base_point = geometry.base_point(values.view(), weights.as_ref().map(|w| w.view()))?;
    let frame = geometry.tangent_frame(base_point.view())?;
    if frame.dimension() == 0 {
        return Err(ResponseGeometryError::Invalid(format!(
            "{geometry} with {columns} columns has only isolated points, so there is nothing to fit"
        )));
    }
    let tangents = geometry.log_map(values.view(), base_point.view())?;
    let coordinates = frame.coordinates(tangents.view());
    let precision = match &request.fisher_rao_w {
        None => None,
        Some(form) => {
            if form.ndim() == 1 {
                return Err(ResponseGeometryError::Invalid(
                    "fisher_rao_w is a matrix, or one matrix per row; a number per row is what \
                     weights are"
                        .to_string(),
                ));
            }
            let rows = all_weights.map_or(kept.len(), |weights| weights.len());
            let forms = gam_problem::fisher_rao::normalize_fisher_rao_blocks(form.view(), rows, columns)?;
            let mut on_coordinates =
                ndarray::Array3::zeros((kept.len(), frame.dimension(), frame.dimension()));
            for (&row, mut block) in kept.iter().zip(on_coordinates.outer_iter_mut()) {
                block.assign(&frame.quadratic_form(forms.index_axis(Axis(0), row)));
            }
            Some(on_coordinates)
        }
    };

    let weights = weights.unwrap_or_else(|| Array1::ones(kept.len()));
    let template_response = coordinates.dot(&principal_axis(&coordinates, &weights)?);
    // The joint coefficients act on the design of the template, so they are fitted on the one
    // it realized. Its bases are the provisioned ones: a resolution grown for one coordinate
    // would be the wrong one for the others.
    let (design, payload) = fit_provisioned_standard_formula(
        format!("{TEMPLATE_RESPONSE_COLUMN} ~ {}", formula_rhs(formula)?),
        &with_column(&dataset, TEMPLATE_RESPONSE_COLUMN, &template_response)?,
        &gaussian_identity(&fit_config),
    )
    .map_err(ResponseGeometryError::Fit)?;
    if design.affine_offset.iter().any(|value| *value != 0.0) {
        return Err(ResponseGeometryError::Invalid(
            "a smooth with a non-zero anchor is not supported with response_geometry: the anchor \
             is one number, and the tangent has several coordinates"
                .to_string(),
        ));
    }
    let penalties = design
        .penalties
        .iter()
        .map(|penalty| SharedTangentPenalty::new(penalty.col_range.start, penalty.local.clone()))
        .collect();
    let fit = fit_shared_tangent_reml(SharedTangentRemlRequest::new(
        design.design,
        coordinates,
        weights,
        precision,
        penalties,
    ))
    .map_err(ResponseGeometryError::Engine)?;
    Ok(ResponseGeometryModel {
        formula: formula.to_string(),
        response_geometry: geometry.to_string(),
        response_columns: request.response_columns.clone(),
        base_point,
        curvature,
        reml_score: fit.reml_score,
        sigma2: fit.sigma2,
        penalties: design
            .penaltyinfo
            .into_iter()
            .zip(fit.lambdas.iter().zip(&fit.edf_by_penalty))
            .map(|(info, (&lambda, &edf))| SharedPenalty {
                term: info.termname,
                lambda,
                edf,
            })
            .collect(),
        template: FittedModel::from_payload(payload),
        coefficients: frame.tangents(fit.coefficients.view()),
    })
}

/// The unit vector along which `coordinates` vary most. The template is fitted on this
/// direction, since the first coordinate may not vary at all, and the basis is arbitrary.
fn principal_axis(coordinates: &Array2<f64>, weights: &Array1<f64>) -> Result<Array1<f64>, String> {
    let weighted = coordinates * &weights.view().insert_axis(Axis(1));
    let (variances, axes) = coordinates
        .t()
        .dot(&weighted)
        .eigh(Side::Lower)
        .map_err(|error| format!("the principal direction of the responses: {error}"))?;
    let largest = (0..variances.len())
        .max_by(|&a, &b| variances[a].total_cmp(&variances[b]))
        .ok_or_else(|| "the tangent space has no direction".to_string())?;
    Ok(axes.column(largest).to_owned())
}

impl ResponseGeometryModel {
    /// The scalar template whose design the joint coefficients act on; a prediction
    /// table is projected onto its schema.
    pub fn template(&self) -> &FittedModel {
        &self.template
    }

    /// `(response, tangent)` at the rows of `dataset`, which is in the template's schema.
    pub fn predict(&self, dataset: EncodedDataset) -> Result<(Array2<f64>, Array2<f64>), String> {
        let design = crate::partial_effect::standard_mean_design(&self.template, dataset)?;
        if design.ncols() != self.coefficients.nrows() {
            return Err(format!(
                "response-geometry design has {} columns but the joint fit has {} coefficient rows",
                design.ncols(),
                self.coefficients.nrows()
            ));
        }
        let tangent = design.dot(&self.coefficients);
        let geometry = ResponseGeometry::parse(&self.response_geometry, self.response_columns.len())?;
        Ok((geometry.exp_map(tangent.view(), self.base_point.view())?, tangent))
    }

    /// Everything the model reports: the fields of the fit without its coefficients.
    pub fn summary(&self) -> serde_json::Value {
        serde_json::json!({
            "model_class": SAVED_RESPONSE_GEOMETRY_KIND,
            "formula": self.formula,
            "response_geometry": self.response_geometry,
            "response_columns": self.response_columns,
            "base_point": self.base_point.to_vec(),
            "curvature": self.curvature,
            "reml_score": self.reml_score,
            "sigma2": self.sigma2,
            "penalties": self.penalties,
        })
    }

    pub fn to_saved_bytes(&self) -> Result<Vec<u8>, SavedModelError> {
        saved_model_text(SAVED_RESPONSE_GEOMETRY_KIND, SAVED_RESPONSE_GEOMETRY_VERSION, self)
            .map(String::into_bytes)
    }

    pub fn from_saved_bytes(bytes: &[u8]) -> Result<Self, SavedModelError> {
        let model: Self = read_saved_model_bytes(
            bytes,
            SAVED_RESPONSE_GEOMETRY_KIND,
            SAVED_RESPONSE_GEOMETRY_VERSION,
        )?;
        model
            .check()
            .map_err(|reason| SavedModelError::Inconsistent {
                reason: reason.into(),
            })?;
        Ok(model)
    }

    /// Whether the parts fit each other.
    fn check(&self) -> Result<(), String> {
        let columns = self.response_columns.len();
        ResponseGeometry::parse(&self.response_geometry, columns)?;
        if self.base_point.len() != columns || self.coefficients.ncols() != columns {
            return Err(format!(
                "{columns} response columns, a base point of {}, coefficients for {}",
                self.base_point.len(),
                self.coefficients.ncols()
            ));
        }
        self.template.validate_for_persistence().map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_geometry::manifold::RiemannianManifold;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use rand_distr::{Distribution, StandardNormal};

    fn normal(rng: &mut StdRng) -> f64 {
        StandardNormal.sample(rng)
    }

    fn table(names: &[&str], columns: &Array2<f64>) -> EncodedDataset {
        let records = columns
            .outer_iter()
            .map(|row| csv::StringRecord::from_iter(row.iter().map(|value| format!("{value:.17e}"))))
            .collect();
        let headers = names.iter().map(|name| name.to_string()).collect();
        gam_data::encode_recordswith_inferred_schema(headers, records).expect("encode")
    }

    fn request(geometry: &str, columns: &[&str]) -> ResponseGeometryRequest {
        ResponseGeometryRequest {
            geometry: geometry.to_string(),
            response_columns: columns.iter().map(|name| name.to_string()).collect(),
            fisher_rao_w: None,
        }
    }

    const SPHERE: [&str; 3] = ["y0", "y1", "y2"];

    /// Directions that turn with `x`, each moved by Gaussian noise of scale `sigma` in the
    /// tangent plane.
    fn directions(rows: usize, sigma: f64) -> EncodedDataset {
        let sphere = gam_geometry::SphereManifold::new(2);
        let mut rng = StdRng::seed_from_u64(20261216);
        let mut columns = Array2::zeros((rows, 4));
        for (row, mut out) in columns.outer_iter_mut().enumerate() {
            let x = -1.0 + 2.0 * (row as f64 + 0.5) / rows as f64;
            let height = 0.2_f64;
            let radius = (1.0 - height * height).sqrt();
            let mean = ndarray::array![radius * (0.8 * x).cos(), radius * (0.8 * x).sin(), height];
            let basis = sphere.tangent_basis(mean.view()).expect("basis");
            let noise = Array1::from_shape_fn(2, |_| sigma * normal(&mut rng));
            let point = sphere
                .exp_map(mean.view(), basis.dot(&noise).view())
                .expect("noisy direction");
            out[0] = x;
            out.slice_mut(ndarray::s![1..]).assign(&point);
        }
        table(&["x", "y0", "y1", "y2"], &columns)
    }

    /// Predictions lie on the sphere and near the responses, and a saved model predicts the
    /// same bits.
    #[test]
    fn a_sphere_fit_predicts_on_the_sphere_and_survives_saving() {
        let dataset = directions(80, 0.02);
        let model = fit_response_geometry(&dataset, "y0 ~ s(x)", &request("sphere", &SPHERE), "{}")
            .expect("fit");
        let (response, tangent) = model.predict(dataset.clone()).expect("predict");
        assert_eq!(tangent.dim(), (80, 3));
        for (row, predicted) in response.outer_iter().enumerate() {
            assert!((predicted.dot(&predicted).sqrt() - 1.0).abs() <= 1.0e-12);
            for (column, value) in predicted.iter().enumerate() {
                assert!((value - dataset.values[[row, column + 1]]).abs() <= 0.1);
            }
        }
        let bytes = model.to_saved_bytes().expect("save");
        let loaded = ResponseGeometryModel::from_saved_bytes(&bytes).expect("load");
        assert_eq!(loaded.predict(dataset).expect("predict after load").0, response);
        assert_eq!(loaded.summary(), model.summary());
    }

    /// The noise of a direction has two dimensions, not the three of its columns, so the
    /// residual variance per direction is the one planted.
    #[test]
    fn the_residual_variance_counts_the_dimensions_of_the_space() {
        let sigma = 0.05;
        let model = fit_response_geometry(
            &directions(600, sigma),
            "y0 ~ s(x)",
            &request("sphere", &SPHERE),
            "{}",
        )
        .expect("fit");
        // The relative standard error of a variance on 1200 degrees of freedom is 0.041.
        // Counting three columns gives 2/3.
        let ratio = model.sigma2 / (sigma * sigma);
        assert!((ratio - 1.0).abs() < 0.17, "sigma2 is {ratio} of the planted variance");
    }

    const SPD: [&str; 4] = ["a", "b", "c", "d"];

    fn covariances() -> Array2<f64> {
        let mut rng = StdRng::seed_from_u64(7);
        let mut columns = Array2::zeros((60, 5));
        for (row, mut out) in columns.outer_iter_mut().enumerate() {
            let x = -1.0 + 2.0 * (row as f64 + 0.5) / 60.0;
            let mut noise = || 0.1 * normal(&mut rng);
            let (p, q, r) = (0.6 * x + noise(), 0.4 * x * x + noise(), 0.5 * x + noise());
            // A lower Cholesky factor.
            let (l11, l21, l22) = (p.exp(), q, r.exp());
            out.assign(&ndarray::array![
                x,
                l11 * l11,
                l11 * l21,
                l11 * l21,
                l21 * l21 + l22 * l22
            ]);
        }
        columns
    }

    /// Covariance matrices of the same data in other units: `Y` becomes `A Y Aᵀ`, and so does
    /// every prediction, while the residual variance stays. The flat product of matrices in
    /// place of the metric breaks this.
    #[test]
    fn a_change_of_units_changes_the_predictions_of_covariances_the_same_way() {
        let units = ndarray::array![[3.0, 0.5], [-0.2, 0.4]];
        let congruent = |matrices: &Array2<f64>| {
            let mut out = matrices.clone();
            for mut row in out.outer_iter_mut() {
                let matrix = row.to_shape((2, 2)).expect("2 × 2").to_owned();
                let moved = units.dot(&matrix).dot(&units.t());
                row.assign(&Array1::from_iter([
                    moved[[0, 0]],
                    0.5 * (moved[[0, 1]] + moved[[1, 0]]),
                    0.5 * (moved[[0, 1]] + moved[[1, 0]]),
                    moved[[1, 1]],
                ]));
            }
            out
        };
        let columns = covariances();
        let mut moved = columns.clone();
        moved
            .slice_mut(ndarray::s![.., 1..])
            .assign(&congruent(&columns.slice(ndarray::s![.., 1..]).to_owned()));
        let names = ["x", "a", "b", "c", "d"];
        let fit = |columns: &Array2<f64>| {
            let dataset = table(&names, columns);
            let model = fit_response_geometry(&dataset, "a ~ s(x)", &request("spd", &SPD), "{}")
                .expect("fit");
            let response = model.predict(dataset).expect("predict").0;
            (model, response)
        };
        let (model, response) = fit(&columns);
        let (model_moved, response_moved) = fit(&moved);
        let gap = (&congruent(&response) - &response_moved)
            .fold(0.0_f64, |worst, gap| worst.max(gap.abs()));
        let size = response_moved.fold(0.0_f64, |worst, value| worst.max(value.abs()));
        assert!(gap < 1.0e-5 * size, "predictions differ by {gap:.1e} of {size}");
        let ratio = model_moved.sigma2 / model.sigma2;
        assert!((ratio - 1.0).abs() < 1.0e-5, "sigma2 changes by a factor {ratio}");
    }

    /// Without terms the model is one point, and that is the mean of the responses (#2103).
    #[test]
    fn an_intercept_alone_predicts_the_mean() {
        let columns = covariances();
        let dataset = table(&["x", "a", "b", "c", "d"], &columns);
        let model = fit_response_geometry(&dataset, "a ~ 1", &request("spd", &SPD), "{}")
            .expect("fit");
        assert!(model.penalties.is_empty());
        let mean = ResponseGeometry::parse("spd", 4)
            .and_then(|spd| spd.base_point(columns.slice(ndarray::s![.., 1..]), None))
            .expect("mean");
        for predicted in model.predict(dataset).expect("predict").0.outer_iter() {
            let gap = (&predicted - &mean).fold(0.0_f64, |worst, gap| worst.max(gap.abs()));
            assert!(gap < 1.0e-8, "the prediction is {gap:.1e} from the mean");
        }
    }

    /// A row of weight zero is a deleted row, for the base point and for a precision with one
    /// matrix per row too.
    #[test]
    fn a_row_of_weight_zero_is_a_deleted_row() {
        let columns = directions(60, 0.05).values;
        let keep: Vec<usize> = (0..60).filter(|row| row % 5 != 0).collect();
        let weighted = {
            let weights = Array1::from_shape_fn(60, |row| f64::from(row % 5 != 0));
            let mut out = Array2::zeros((60, 5));
            out.slice_mut(ndarray::s![.., ..4]).assign(&columns);
            out.column_mut(4).assign(&weights);
            // What the row holds does not matter.
            out.row_mut(5).slice_mut(ndarray::s![1..4]).assign(&ndarray::array![0.0, 0.0, -1.0]);
            table(&["x", "y0", "y1", "y2", "w"], &out)
        };
        let deleted = table(&["x", "y0", "y1", "y2"], &columns.select(Axis(0), &keep));
        let precision = |rows: &[usize]| {
            let mut forms = ndarray::Array3::zeros((rows.len(), 3, 3));
            for (&row, mut form) in rows.iter().zip(forms.outer_iter_mut()) {
                form.assign(&Array2::eye(3));
                form[[0, 0]] = 1.0 + (row % 3) as f64;
            }
            Some(forms.into_dyn())
        };
        let fit = |dataset: &EncodedDataset, rows: &[usize], config: &str| {
            let mut request = request("sphere", &SPHERE);
            request.fisher_rao_w = precision(rows);
            fit_response_geometry(dataset, "y0 ~ s(x)", &request, config).expect("fit")
        };
        let all: Vec<usize> = (0..60).collect();
        let zeroed = fit(&weighted, &all, r#"{"weights": "w"}"#);
        let without = fit(&deleted, &keep, "{}");
        assert_eq!(zeroed.base_point, without.base_point);
        assert_eq!(zeroed.sigma2, without.sigma2);
        assert_eq!(
            zeroed.predict(deleted.clone()).expect("predict").0,
            without.predict(deleted).expect("predict").0
        );
    }

    /// A curvature that is named is held, and the bare name has it estimated.
    #[test]
    fn a_named_curvature_is_held() {
        let columns = directions(60, 0.05).values;
        let dataset = table(&["x", "u", "v"], &columns.select(Axis(1), &[0, 2, 3]));
        let fit = |formula: &str, geometry: &str| {
            fit_response_geometry(&dataset, formula, &request(geometry, &["u", "v"]), "{}")
                .expect("fit")
        };
        let held = fit("u ~ s(x)", "constant_curvature(curvature=0.25)");
        assert!(held.curvature.is_none());
        assert_eq!(held.response_geometry, "constant_curvature(curvature=0.25)");
        let estimated = fit("u ~ 1", "constant_curvature");
        let curvature = estimated.curvature.expect("an estimate").kappa_hat;
        assert_eq!(
            estimated.response_geometry,
            format!("constant_curvature(curvature={curvature})")
        );
    }

    /// A request field the joint tangent fit cannot see is refused by its front-door name.
    #[test]
    fn a_request_field_the_joint_fit_cannot_honour_is_refused() {
        let dataset = directions(20, 0.02);
        let fit = |document: &str| {
            fit_response_geometry(&dataset, "y0 ~ s(x)", &request("sphere", &SPHERE), document)
        };
        for (document, name) in [
            (r#"{"offset": "x"}"#, "offset"),
            (r#"{"family": "poisson"}"#, "family"),
            (
                r#"{"smooths": [{"columns": ["x"], "smooth": {"BSpline": {}}}]}"#,
                "smooths",
            ),
            (r#"{"firth": true}"#, "firth"),
        ] {
            assert_eq!(
                fit(document).err().map(|error| error.to_string()),
                Some(format!("{name} is not supported with response_geometry")),
                "{document}"
            );
        }
        // `family = "auto"` names no family, and a `false` flag sets nothing.
        assert!(fit(r#"{"family": "auto", "firth": false}"#).is_ok());
    }

    #[test]
    fn formula_rhs_refuses_a_formula_without_terms() {
        assert_eq!(formula_rhs("y ~ s(x) + z").expect("rhs"), "s(x) + z");
        assert!(formula_rhs("y ~ ").is_err());
        assert!(formula_rhs("s(x)").is_err());
    }
}
