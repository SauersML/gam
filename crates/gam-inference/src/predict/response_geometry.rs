//! GAMs whose response lies on a manifold: a direction, a composition, a covariance matrix.
//!
//! The responses are taken to the tangent space at a base point, in an orthonormal basis of
//! it, and their coordinates are fitted together as one Gaussian GAM with one smoothing
//! parameter per penalty for all of them
//! ([`gam_models::response_geometry::fit_tangent_coordinates`]). Predictions go back through
//! the exponential map. The fit does not depend on the basis, so it does not depend on the
//! axes of the response either.

use faer::Side;
use gam_data::{ColumnKindTag, EncodedDataset, SchemaColumn};
use gam_geometry::response_geometry::ResponseGeometry;
use gam_linalg::faer_ndarray::FaerEigh;
use gam_problem::saved_model::{SavedModelError, read_saved_model_bytes, saved_model_text};
use gam_models::fit_orchestration::{
    FitConfig, FitFailure, WorkflowError, drop_zero_weight_rows, expand_automatic_fit_formula,
};
use gam_models::inference::model::FittedModel;
use gam_models::fit_orchestration::fit_provisioned_standard_formula;
use gam_models::response_geometry::fit_tangent_coordinates;
use gam_terms::inference::formula_dsl::{formula_response_column, formula_with_response};
use ndarray::{Array1, Array2, ArrayD, Axis};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// The kind of a saved response-geometry model.
pub const SAVED_RESPONSE_GEOMETRY_KIND: &str = "response-geometry";
const SAVED_RESPONSE_GEOMETRY_VERSION: u64 = 1;

/// The column the scalar template model is fitted on.
const TEMPLATE_RESPONSE_COLUMN: &str = "__gamfit_response_geometry_shared";

/// What a response-geometry fit takes beyond the formula, the table and the scalar fit
/// configuration.
#[derive(Clone, Debug)]
pub struct ResponseGeometryRequest {
    /// A label [`ResponseGeometry::parse`] reads.
    pub geometry: String,
    /// The columns of the response, in the order of its coordinates.
    pub response_columns: Vec<String>,
    /// The precision of the residuals, a quadratic form on tangents in the columns of the
    /// response: one `(D, D)` matrix, or one per row in `(N, D, D)`.
    pub fisher_rao_w: Option<ArrayD<f64>>,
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
    /// The label of the geometry.
    pub response_geometry: String,
    pub response_columns: Vec<String>,
    /// Where the tangent chart sits.
    pub base_point: Array1<f64>,
    pub reml_score: f64,
    /// How far the arithmetic of the smoothing criterion may have moved it at the strengths
    /// ([`gam_models::response_geometry::TangentFit::criterion_error`]). `None` in a model saved
    /// before this was kept.
    #[serde(default)]
    pub criterion_error: Option<f64>,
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
    let mut columns = dataset.schema.columns.clone();
    columns.push(SchemaColumn {
        name: name.to_string(),
        kind: ColumnKindTag::Continuous,
        levels: Vec::new(),
    });
    Ok(EncodedDataset::new(columns, augmented))
}

/// The columns of `dataset` that are not in `names`.
fn without_columns(dataset: &EncodedDataset, names: &[String]) -> EncodedDataset {
    let kept: Vec<usize> =
        (0..dataset.headers.len()).filter(|&index| !names.contains(&dataset.headers[index])).collect();
    let columns = kept.iter().map(|&index| dataset.schema.columns[index].clone()).collect();
    EncodedDataset::new(columns, dataset.values.select(Axis(1), &kept))
}

fn gaussian_identity(fit_config: &FitConfig) -> FitConfig {
    let mut config = fit_config.clone();
    config.family = Some("gaussian".to_string());
    config.link = Some("identity".to_string());
    config
}

/// What `document` asks for that a response-geometry fit has no use for, by the names of the front
/// doors. The joint tangent REML reads the formula and the weights alone. Anything else would
/// shape the template that predictions take their design from, but not the fit that their
/// coefficients come from. `null`, `false` and the family `auto` ask for nothing.
fn unsupported_request_fields(
    document: &serde_json::Map<String, serde_json::Value>,
) -> BTreeSet<&str> {
    use serde_json::Value;
    document
        .iter()
        .filter(|(field, value)| match (field.as_str(), value) {
            (_, Value::Null | Value::Bool(false)) => false,
            ("family", Value::String(family)) => !family.eq_ignore_ascii_case("auto"),
            (field, _) => !["weights", "gpu", "training_table_kind"].contains(&field),
        })
        .map(|(field, _)| match field.as_str() {
            "ctn_stage1" | "frozen_ctn" => "transformation_normal_stage1",
            field => field,
        })
        .collect()
}

/// Fit a response-geometry GAM.
///
/// `config` is the scalar fit request document. The tangent coordinates are Gaussian with an
/// identity link, so it carries the weights and nothing that names another model.
pub fn fit_response_geometry(
    dataset: &EncodedDataset,
    formula: &str,
    request: &ResponseGeometryRequest,
    config: &str,
) -> Result<ResponseGeometryModel, WorkflowError> {
    let document: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(config).map_err(|err| format!("invalid fit config object: {err}"))?;
    let unsupported = unsupported_request_fields(&document);
    if !unsupported.is_empty() {
        return Err(format!(
            "{} {} not supported with response_geometry",
            unsupported.iter().copied().collect::<Vec<_>>().join(", "),
            if unsupported.len() == 1 { "is" } else { "are" }
        )
        .into());
    }
    let fit_config = gam_models::fit_request::parse_fit_config_json(Some(config))?;
    let weights_of = |dataset: &EncodedDataset| -> Result<Option<Array1<f64>>, String> {
        let name = fit_config.weight_column.as_deref().map(str::trim);
        name.map(|name| column(dataset, name)).transpose()
    };
    // A row of weight zero is a deleted row.
    let all_weights = weights_of(dataset)?;
    let kept: Vec<usize> = (0..dataset.values.nrows())
        .filter(|&row| all_weights.as_ref().is_none_or(|weights| weights[row] != 0.0))
        .collect();
    let dataset = drop_zero_weight_rows(dataset, &fit_config)?;
    let weights = weights_of(&dataset)?;

    // The left side is only a label, and a formula may leave it out. A column of the response
    // stands in for it, since none of them is a covariate.
    let labelled = match (formula_response_column(formula), request.response_columns.first()) {
        (None, Some(first)) => formula_with_response(formula, first)?,
        (Some(_), _) | (None, None) => formula.to_string(),
    };
    let automatic = expand_automatic_fit_formula(
        &labelled,
        &without_columns(&dataset, &request.response_columns),
        &fit_config,
    )?;

    let columns = request.response_columns.len();
    let mut values = Array2::<f64>::zeros((kept.len(), columns));
    for (name, mut values) in request.response_columns.iter().zip(values.columns_mut()) {
        values.assign(&column(&dataset, name)?);
    }
    let geometry = ResponseGeometry::parse(&request.geometry, columns)?;
    let base_point = geometry
        .base_point(values.view(), weights.as_ref().map(|w| w.view()))
        .map_err(FitFailure::input)?;
    let frame = geometry.tangent_frame(base_point.view()).map_err(FitFailure::numerical)?;
    if frame.dimension() == 0 {
        return Err(format!(
            "{geometry} with {columns} columns has only isolated points, so there is nothing to fit"
        )
        .into());
    }
    let tangents =
        geometry.log_map(values.view(), base_point.view()).map_err(FitFailure::input)?;
    let coordinates = frame.coordinates(tangents.view());
    let precision = match &request.fisher_rao_w {
        None => None,
        Some(form) => {
            if form.ndim() == 1 {
                return Err(
                    "fisher_rao_w is a matrix, or one matrix per row; a number per row is what \
                     weights are"
                        .into(),
                );
            }
            let rows = all_weights.map_or(kept.len(), |weights| weights.len());
            let forms = gam_geometry::fisher_rao::residual_forms(form.view(), rows, columns)?;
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
    let (design, mut payload) = fit_provisioned_standard_formula(
        formula_with_response(&automatic.formula, TEMPLATE_RESPONSE_COLUMN)?,
        &with_column(&dataset, TEMPLATE_RESPONSE_COLUMN, &template_response)?,
        &gaussian_identity(&fit_config),
    )?;
    let mut notes = automatic.notes;
    notes.append(&mut payload.inference_notes);
    payload.inference_notes = notes;
    if design.affine_offset.iter().any(|value| *value != 0.0) {
        return Err(
            "a smooth with a non-zero anchor is not supported with response_geometry: the anchor \
             is one number, and the tangent has several coordinates"
                .into(),
        );
    }
    let penalties: Vec<(usize, Array2<f64>)> = design
        .penalties
        .iter()
        .map(|penalty| (penalty.col_range.start, penalty.local.clone()))
        .collect();
    let fit = fit_tangent_coordinates(
        &design.design,
        coordinates.view(),
        weights.view(),
        precision.as_ref().map(|precision| precision.view()),
        &penalties,
    )?;
    Ok(ResponseGeometryModel {
        formula: automatic.formula,
        response_geometry: geometry.to_string(),
        response_columns: request.response_columns.clone(),
        base_point,
        reml_score: fit.reml_score,
        criterion_error: Some(fit.criterion_error),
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
fn principal_axis(
    coordinates: &Array2<f64>,
    weights: &Array1<f64>,
) -> Result<Array1<f64>, FitFailure> {
    let weighted = coordinates * &weights.view().insert_axis(Axis(1));
    let (variances, axes) = coordinates
        .t()
        .dot(&weighted)
        .eigh(Side::Lower)
        .map_err(|error| {
            FitFailure::numerical(format!("the principal direction of the responses: {error}"))
        })?;
    let largest = (0..variances.len())
        .max_by(|&a, &b| variances[a].total_cmp(&variances[b]))
        .ok_or_else(|| FitFailure::invariant("the tangent space has no direction"))?;
    Ok(axes.column(largest).to_owned())
}

impl ResponseGeometryModel {
    /// The scalar template whose design the joint coefficients act on; a prediction
    /// table is projected onto its schema.
    pub fn template(&self) -> &FittedModel {
        &self.template
    }

    /// The response at the rows of `dataset`, which is in the template's schema.
    pub fn predict(&self, dataset: EncodedDataset) -> Result<Array2<f64>, WorkflowError> {
        let design = crate::predict::partial_effect::standard_mean_design(&self.template, dataset)?;
        if design.ncols() != self.coefficients.nrows() {
            return Err(FitFailure::input(format!(
                "response-geometry design has {} columns but the joint fit has {} coefficient rows",
                design.ncols(),
                self.coefficients.nrows()
            )).into());
        }
        let tangent = design.dot(&self.coefficients);
        let columns = self.response_columns.len();
        let geometry = ResponseGeometry::parse(&self.response_geometry, columns)
            .map_err(FitFailure::input)?;
        let response = geometry.exp_map(tangent.view(), self.base_point.view());
        Ok(response.map_err(FitFailure::numerical)?)
    }

    /// Everything the model reports: the fields of the fit without its coefficients.
    pub fn summary(&self) -> serde_json::Value {
        let notes = self.template.payload();
        let notes = [notes.inference_notes.as_slice(), &notes.informational_notes].concat();
        serde_json::json!({
            "model_class": SAVED_RESPONSE_GEOMETRY_KIND,
            "formula": self.formula,
            "response_geometry": self.response_geometry,
            "response_columns": self.response_columns,
            "base_point": self.base_point.to_vec(),
            "reml_score": self.reml_score,
            "criterion_error": self.criterion_error,
            "sigma2": self.sigma2,
            "penalties": self.penalties,
            "notes": notes,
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
        let response = model.predict(dataset.clone()).expect("predict");
        assert_eq!(response.dim(), (80, 3));
        for (row, predicted) in response.outer_iter().enumerate() {
            assert!((predicted.dot(&predicted).sqrt() - 1.0).abs() <= 1.0e-12);
            for (column, value) in predicted.iter().enumerate() {
                assert!((value - dataset.values[[row, column + 1]]).abs() <= 0.1);
            }
        }
        let bytes = model.to_saved_bytes().expect("save");
        let loaded = ResponseGeometryModel::from_saved_bytes(&bytes).expect("load");
        assert_eq!(loaded.predict(dataset).expect("predict after load"), response);
        assert_eq!(loaded.summary(), model.summary());
    }

    /// The summary of a fit states the error of its smoothing criterion, which is more than one digit
    /// in the last place of the value (#4640). A model saved before the error was kept loads and
    /// states none.
    #[test]
    fn a_fit_states_the_error_of_its_criterion() {
        let dataset = directions(80, 0.02);
        let model = fit_response_geometry(&dataset, "y0 ~ s(x)", &request("sphere", &SPHERE), "{}")
            .expect("fit");
        let stated = model.summary()["criterion_error"].as_f64().expect("a stated error");
        let digit = f64::EPSILON * model.reml_score.abs();
        assert!(digit < stated && stated < 0.5, "{stated:e} beside a digit of {digit:e}");

        let mut fields = serde_json::to_value(&model).expect("the fields");
        let kept = fields.as_object_mut().and_then(|fields| fields.remove("criterion_error"));
        assert_eq!(kept.and_then(|kept| kept.as_f64()), Some(stated));
        let (kind, version) = (SAVED_RESPONSE_GEOMETRY_KIND, SAVED_RESPONSE_GEOMETRY_VERSION);
        let older = saved_model_text(kind, version, &fields).expect("an older model");
        let loaded = ResponseGeometryModel::from_saved_bytes(older.as_bytes()).expect("load");
        assert!(loaded.summary()["criterion_error"].is_null());
        assert_eq!(
            loaded.predict(dataset.clone()).expect("predict after load"),
            model.predict(dataset).expect("predict")
        );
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
            let response = model.predict(dataset).expect("predict");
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

    /// Compositions on a line in many rows: the strength of the bend grows without end, and with it
    /// every bound that adds up the largest roundings. The search goes on to the line all the same,
    /// and the stated error stays small (#4640).
    #[test]
    fn a_line_in_many_rows_is_found_and_its_error_is_small() {
        let mut rng = StdRng::seed_from_u64(4640);
        let mut columns = Array2::zeros((5000, 4));
        for (row, mut out) in columns.outer_iter_mut().enumerate() {
            let x = (row as f64 + 0.5) / 5000.0;
            let parts = [x, -0.5 * x, 0.0].map(|line| (line + 0.05 * normal(&mut rng)).exp());
            out[0] = x;
            for (part, out) in parts.iter().zip(out.iter_mut().skip(1)) {
                *out = part / parts.iter().sum::<f64>();
            }
        }
        let dataset = table(&["x", "a", "b", "c"], &columns);
        let request = request("simplex", &["a", "b", "c"]);
        let model = fit_response_geometry(&dataset, "a ~ s(x, k=40)", &request, "{}").expect("fit");
        let edf: f64 = model.penalties.iter().map(|penalty| penalty.edf).sum();
        assert!(edf < 10.0, "a line takes {edf} degrees of freedom");
        let stated = model.criterion_error.expect("a stated error");
        assert!(stated < 1.0e-6, "{stated:e} is stated");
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
        for predicted in model.predict(dataset).expect("predict").outer_iter() {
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
            zeroed.predict(deleted.clone()).expect("predict"),
            without.predict(deleted).expect("predict")
        );
    }

    /// The curvature of a `constant_curvature` response has to be named, and it is held.
    #[test]
    fn a_named_curvature_is_held() {
        let columns = directions(60, 0.05).values;
        let dataset = table(&["x", "u", "v"], &columns.select(Axis(1), &[0, 2, 3]));
        let fit = |geometry: &str| {
            fit_response_geometry(&dataset, "u ~ s(x)", &request(geometry, &["u", "v"]), "{}")
        };
        let model = fit("constant_curvature(curvature=0.25)").expect("fit");
        assert_eq!(model.response_geometry, "constant_curvature(curvature=0.25)");
        let error = fit("constant_curvature").err().expect("a curvature is missing").to_string();
        assert!(error.contains("estimate_curvature"), "{error}");
    }

    /// The joint tangent fit solves without inequalities.
    #[test]
    fn a_constrained_term_is_refused() {
        let (dataset, request) = (directions(20, 0.02), request("sphere", &SPHERE));
        for term in ["s(x, shape=monotone_increasing)", "linear(x, min=0)"] {
            let refusal = fit_response_geometry(&dataset, &format!("y0 ~ {term}"), &request, "{}")
                .err()
                .expect("the constraint would not be held")
                .to_string();
            assert!(
                refusal.contains("a response-geometry fit does not support constrained terms"),
                "{term}: {refusal}"
            );
        }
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
            (r#"{"negative_binomial_theta": 2.0}"#, "negative_binomial_theta"),
            (r#"{"time_basis": "ispline"}"#, "time_basis"),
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
}
