//! A prediction frame projected onto a fitted model's input contract, and the
//! model's affine predictor design at that frame.
//!
//! Every front door that predicts from an encoded table reads the model's columns
//! the same way: select what the model can consume, project it onto the training
//! schema, refuse unseen numeric factor levels, then build the design. The Python
//! bindings and the response-geometry model both read it here (#2899 P1).

use std::collections::BTreeSet;

use gam_data::{CellProblem, DataError, EncodedDataset, UnseenCategoryPolicy};
use gam_models::fit_orchestration::resolve_offset_column;
use gam_models::inference::ctn::observed_scores;
use gam_models::inference::model::{FittedModel, PredictModelClass};
use gam_terms::inference::formula_dsl::formula_response_column;
use ndarray::{Array1, Axis};

use crate::input::build_predict_input_for_model;
use crate::{AffineDesign, affine_design_unavailable_reason};

/// Why a frame cannot be projected onto a model's input contract.
#[derive(Debug)]
pub enum ModelFrameError {
    /// The frame lacks a column the model needs, or a column's kind disagrees with
    /// the saved schema.
    SchemaMismatch(String),
    /// A cell cannot be predicted from: a non-finite covariate, a missing categorical
    /// label, or an unseen fixed-factor level.
    Input(DataError),
    Other(String),
}

impl std::fmt::Display for ModelFrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SchemaMismatch(message) | Self::Other(message) => f.write_str(message),
            Self::Input(error) => write!(f, "{error}"),
        }
    }
}

fn needed_columns(model: &FittedModel) -> Result<BTreeSet<String>, ModelFrameError> {
    model.prediction_required_columns().map_err(ModelFrameError::Other)
}

/// The columns that a prediction reads: those it needs, and the prior weight, which the spread of
/// a new response depends on. The response is not among them, so it may be unknown, and any other
/// column (a row ID, a label) may hold what the training data never had (#840).
fn read_columns(model: &FittedModel) -> Result<BTreeSet<String>, ModelFrameError> {
    let mut columns = needed_columns(model)?;
    columns.extend(model.weight_column.clone());
    Ok(columns)
}

/// The columns of `source` that a prediction reads, projected onto the model's
/// training schema ([`gam_data::project_encoded_to_schema`]): labels map onto
/// training levels, a random-effect group's unseen or missing label takes the
/// unknown-level code, and a missing or non-finite numeric cell is refused naming its
/// column. A numeric-coded fixed `factor(g)` has no categorical schema, so its unseen
/// levels are refused by [`FittedModel::unseen_numeric_factor_levels`].
pub fn project_to_model_schema(
    model: &FittedModel,
    source: &EncodedDataset,
) -> Result<EncodedDataset, ModelFrameError> {
    project_columns(model, source, &needed_columns(model)?, &read_columns(model)?)
}

/// As [`project_to_model_schema`], for rows whose likelihood is read: with the response or the
/// event, and the prior weights.
pub fn project_observed_to_model_schema(
    model: &FittedModel,
    source: &EncodedDataset,
) -> Result<EncodedDataset, ModelFrameError> {
    let mut columns = needed_columns(model)?;
    columns.extend(model.diagnostic_extra_columns().map_err(ModelFrameError::Other)?);
    project_columns_to_model_schema(model, source, &columns)
}

/// As [`project_to_model_schema`], for rows with the response, whose weights nothing reads.
pub fn project_labelled_to_model_schema(
    model: &FittedModel,
    source: &EncodedDataset,
) -> Result<EncodedDataset, ModelFrameError> {
    let mut columns = needed_columns(model)?;
    columns.extend(formula_response_column(&model.formula));
    project_columns_to_model_schema(model, source, &columns)
}

/// One reason why a model cannot predict from a frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameIssue {
    pub kind: &'static str,
    pub message: String,
    pub column: String,
}

/// What [`project_to_model_schema`] refuses in each column of `source`.
pub fn frame_issues(
    model: &FittedModel,
    source: &EncodedDataset,
) -> Result<Vec<FrameIssue>, ModelFrameError> {
    let needed = needed_columns(model)?;
    let mut issues = Vec::new();
    for column in read_columns(model)? {
        let missing = !source.headers.contains(&column);
        if missing && !needed.contains(&column) {
            continue;
        }
        let only = BTreeSet::from([column.clone()]);
        let Err(error) = project_columns_to_model_schema(model, source, &only) else {
            continue;
        };
        let kind = match &error {
            ModelFrameError::Input(DataError::InvalidCell { problem, .. }) => match problem {
                CellProblem::NonFinite => "non_finite",
                CellProblem::MissingLevel => "missing_level",
                CellProblem::UnseenLevel { .. } => "unseen_level",
            },
            ModelFrameError::SchemaMismatch(_) if missing => "missing_column",
            ModelFrameError::SchemaMismatch(_) | ModelFrameError::Input(_) => "schema_mismatch",
            ModelFrameError::Other(_) => return Err(error),
        };
        issues.push(FrameIssue {
            kind,
            message: error.to_string(),
            column,
        });
    }
    Ok(issues)
}

/// The names that the `width` columns of a table without names take. A model fitted from an
/// array or a list of rows reads `x0, x1, ...`. One fitted from a named table takes the columns
/// as its predictors, the ones of `training_headers` in `required`, in that order and exactly
/// that many, whatever they are called.
pub fn positional_headers(
    training_table_kind: &str,
    training_headers: &[String],
    required: &BTreeSet<String>,
    width: usize,
) -> Result<Vec<String>, ModelFrameError> {
    if matches!(training_table_kind, "numpy" | "rows") {
        return Ok((0..width).map(|index| format!("x{index}")).collect());
    }
    let predictors: Vec<String> =
        training_headers.iter().filter(|name| required.contains(*name)).cloned().collect();
    if predictors.len() == width {
        return Ok(predictors);
    }
    Err(ModelFrameError::SchemaMismatch(format!(
        "a table without column names binds to the model's {} predictor column(s) {predictors:?} \
         in training-table order, but it has {width} column(s); pass a table with named columns \
         or one of matching width",
        predictors.len(),
    )))
}

/// [`positional_headers`] of a model with one response.
pub fn model_positional_headers(
    model: &FittedModel,
    width: usize,
) -> Result<Vec<String>, ModelFrameError> {
    let headers = model.training_headers.as_deref().unwrap_or_default();
    positional_headers(&model.training_table_kind, headers, &needed_columns(model)?, width)
}

/// The score `Phi^-1(F(y | x))` of each labelled row under a transformation-normal model, or
/// under the one whose score a marginal-slope model takes.
pub fn transformation_scores(
    model: &FittedModel,
    source: &EncodedDataset,
) -> Result<Array1<f64>, ModelFrameError> {
    let attached = model
        .score_transform
        .as_ref()
        .map(|payload| FittedModel::from_payload((**payload).clone()));
    let model = attached.as_ref().unwrap_or(model);
    let class = model.predict_model_class();
    if class != PredictModelClass::TransformationNormal {
        return Err(ModelFrameError::Other(format!(
            "a transformation score needs a transformation-normal model, and this one is {}",
            class.name()
        )));
    }
    let table = project_labelled_to_model_schema(model, source)?;
    observed_scores(model, table.values.view(), &table.column_map()).map_err(ModelFrameError::Other)
}

/// As [`project_to_model_schema`], for a command that reads exactly `columns`
/// and not the model's prediction set.
pub fn project_columns_to_model_schema(
    model: &FittedModel,
    source: &EncodedDataset,
    columns: &BTreeSet<String>,
) -> Result<EncodedDataset, ModelFrameError> {
    project_columns(model, source, columns, columns)
}

fn project_columns(
    model: &FittedModel,
    source: &EncodedDataset,
    required: &BTreeSet<String>,
    consumable: &BTreeSet<String>,
) -> Result<EncodedDataset, ModelFrameError> {
    let present = source.headers.iter().cloned().collect::<BTreeSet<_>>();
    let missing = required
        .difference(&present)
        .map(|name| format!("missing required column '{name}'"))
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(ModelFrameError::SchemaMismatch(missing.join(" ")));
    }
    let keep = source
        .headers
        .iter()
        .enumerate()
        .filter(|(_, name)| consumable.contains(name.as_str()))
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    let selected = EncodedDataset::new(
        keep.iter().map(|&index| source.schema.columns[index].clone()).collect(),
        source.values.select(Axis(1), &keep),
    );
    let policy =
        UnseenCategoryPolicy::encode_unknown_for_columns(model.random_effect_group_columns());
    let schema = model
        .require_data_schema()
        .map_err(|error| ModelFrameError::Other(error.to_string()))?;
    let dataset = gam_data::project_encoded_to_schema(selected, schema, &policy).map_err(
        |error| match error {
            DataError::InvalidCell { .. } => ModelFrameError::Input(error),
            DataError::SchemaMismatch { reason } => ModelFrameError::SchemaMismatch(reason),
            other => ModelFrameError::Other(other.to_string()),
        },
    )?;
    if let Some(unseen) = model
        .unseen_numeric_factor_levels(&dataset.headers, dataset.values.view())
        .into_iter()
        .next()
    {
        return Err(ModelFrameError::Input(unseen));
    }
    Ok(dataset)
}

/// The model's affine predictor design at the rows of a frame already projected onto
/// its schema ([`project_to_model_schema`]). Which fitted models have no affine
/// coefficient frame, and the wording of that refusal, is decided before any row is
/// built ([`affine_design_unavailable_reason`]).
pub fn affine_design_for_model_frame(
    model: &FittedModel,
    dataset: &EncodedDataset,
) -> Result<AffineDesign, String> {
    if let Some(reason) = affine_design_unavailable_reason(model)? {
        return Err(reason);
    }
    let col_map = dataset.column_map();
    let offset = resolve_offset_column(dataset, &col_map, model.offset_column.as_deref())
        .map_err(|error| error.to_string())?;
    let offset_noise = Array1::zeros(dataset.values.nrows());
    let input = build_predict_input_for_model(
        model,
        dataset.values.view(),
        &col_map,
        model.training_headers.as_ref(),
        &offset,
        &offset_noise,
        false,
    )?;
    crate::fitted_standard_affine_design(model, &input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_data::{ColumnKindTag, DataSchema, SchemaColumn};
    use gam_models::inference::model::{FittedFamily, FittedModelPayload, ModelKind};
    use gam_problem::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
    use ndarray::array;

    fn numeric(name: &str) -> SchemaColumn {
        SchemaColumn {
            name: name.to_string(),
            kind: ColumnKindTag::Continuous,
            levels: Vec::new(),
        }
    }

    /// #2033: the spread of a replicate depends on the row's prior weight, so the weight comes
    /// through the projection. The response does not, and may be unknown.
    #[test]
    fn a_prediction_reads_the_weight_and_not_the_response() {
        let mut payload = FittedModelPayload::new(
            "y ~ x".to_string(),
            ModelKind::Standard,
            FittedFamily::Standard {
                likelihood: LikelihoodSpec::new(
                    ResponseFamily::Gaussian,
                    InverseLink::Standard(StandardLink::Identity),
                ),
                link: Some(StandardLink::Identity),
                latent_cloglog_state: None,
                mixture_state: None,
                sas_state: None,
            },
            "gaussian".to_string(),
        );
        payload.weight_column = Some("w".to_string());
        payload.data_schema = Some(DataSchema {
            columns: ["y", "x", "w"].map(numeric).to_vec(),
        });
        let model = FittedModel::from_payload(payload);
        let table = EncodedDataset::new(
            ["w", "id", "y", "x"].map(numeric).to_vec(),
            array![[2.0, f64::NAN, f64::NAN, 0.5], [1.0, 7.0, 3.0, 0.25]],
        );

        let read = project_to_model_schema(&model, &table).expect("a row to predict");
        assert_eq!(read.headers, ["w", "x"]);
        assert_eq!(read.values, array![[2.0, 0.5], [1.0, 0.25]]);
        assert!(frame_issues(&model, &table).expect("a check").is_empty());
        assert!(matches!(
            project_observed_to_model_schema(&model, &table),
            Err(ModelFrameError::Input(DataError::InvalidCell { column, .. })) if column == "y"
        ));

        let without = EncodedDataset::new(vec![numeric("w")], array![[f64::INFINITY]]);
        let found: Vec<_> = frame_issues(&model, &without)
            .expect("a check")
            .into_iter()
            .map(|issue| (issue.kind, issue.column))
            .collect();
        assert_eq!(
            found,
            [("non_finite", "w".to_string()), ("missing_column", "x".to_string())]
        );
    }
}
