use super::*;

/// A table without rows is refused by every command: there is nothing to fit, and the result for
/// it would be an empty file.
fn refuse_empty(path: &Path, dataset: Dataset) -> CliResult<Dataset> {
    if dataset.values.nrows() == 0 {
        return Err(CliError::data(format!("'{}' has no rows", path.display())));
    }
    Ok(dataset)
}

/// Load the `columns` of a file, or all of them if none is named, and read those in `factors` as
/// labels although they may hold numbers.
pub(crate) fn load_dataset_with_factors(
    path: &Path,
    columns: &[String],
    factors: &BTreeSet<String>,
) -> CliResult<Dataset> {
    let factors = factors.iter().map(String::as_str).collect();
    refuse_empty(
        path,
        gam::data::load_dataset_projected_with_categorical_roles(path, columns, &factors)?,
    )
}

/// Load the `columns` of new rows for a model that was fitted on `schema` and matches the levels by
/// label itself.
pub(crate) fn load_new_rows_by_label(
    path: &Path,
    schema: &DataSchema,
    columns: &[String],
) -> CliResult<Dataset> {
    let factors = schema_factor_columns(schema);
    let factors = factors.iter().map(String::as_str).collect();
    let rows = gam::data::load_dataset_projected_with_categorical_roles(path, columns, &factors)
        .map_err(|error| error.for_fitted(schema))?;
    refuse_empty(path, rows)
}

/// Load a dataset for a *post-fit diagnostic* command (diagnose / sample /
/// report) against a fitted model's schema.
///
/// Unlike prediction, diagnostics need the observed response column: residuals,
/// R², posterior likelihoods, and leave-one-out are all statements *about* it.
/// The prediction loader deliberately drops a standard GAM's bare response
/// (#840 / #864), so this variant folds the model's diagnostic-required
/// response back in via [`SavedModel::diagnostic_extra_columns`]. Routing every
/// diagnostic command through here makes it structurally impossible to silently
/// drop the response — the #864 / #882 / #883 failure mode — rather than relying
/// on each command to remember an `extra_required` argument.
pub(crate) fn load_datasetwith_model_schema_for_diagnostics(
    path: &Path,
    model: &SavedModel,
) -> CliResult<Dataset> {
    let extras = model.diagnostic_extra_columns()?;
    load_datasetwith_model_schema_extra(path, model, &extras)
}

/// Load a new-data file against a fitted model's schema, keeping only the
/// columns the model references (plus any `extra_required` ones a caller knows
/// it will resolve by name, e.g. a `--offset-column` override that differs from
/// the model's saved offset).
///
/// A prediction file commonly carries extra ID / label / grouping columns the
/// formula never names; encoding those against the training schema would
/// strict-validate an unrelated categorical and abort on a held-out level
/// (#840). The projected loader selects just the model's input columns (and the
/// extras), erroring only when a genuinely required one is absent and ignoring
/// the rest — matching mgcv / glm semantics and the PyFFI predict path.
pub(crate) fn load_datasetwith_model_schema_extra(
    path: &Path,
    model: &SavedModel,
    extra_required: &[String],
) -> CliResult<Dataset> {
    let mut requested: Vec<String> = model
        .prediction_required_columns()?
        .into_iter()
        .collect::<Vec<_>>();
    requested.extend(extra_required.iter().cloned());
    load_datasetwith_model_schema_columns(path, model, &requested)
}

/// Load a data file against a fitted model's schema, keeping exactly
/// `columns`, for a command that reads a set of columns the model names other
/// than its prediction set (`latent-residual` reads no survival time columns).
pub(crate) fn load_datasetwith_model_schema_columns(
    path: &Path,
    model: &SavedModel,
    columns: &[String],
) -> CliResult<Dataset> {
    let schema = model.require_data_schema()?;
    let policy =
        UnseenCategoryPolicy::encode_unknown_for_columns(model.random_effect_group_columns());
    // The typed `DataError` keeps its advice through `?`: a NaN cell or an
    // unseen level names its column, row and remedy on the `help:` line.
    let dataset = load_dataset_auto_with_schema_projected(path, schema, policy, columns)?;
    let dataset = refuse_empty(path, dataset)?;
    if let Some(unseen) = model
        .unseen_numeric_factor_levels(&dataset.headers, dataset.values.view())
        .into_iter()
        .next()
    {
        return Err(unseen.into());
    }
    Ok(dataset)
}
