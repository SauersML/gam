use super::*;
use gam_data::{DataSchema, SchemaColumn};
use std::collections::BTreeSet;

/// The response, or the entry, exit and event columns of a survival response.
fn response_columns(parsed: &ParsedFormula) -> Result<BTreeSet<String>, WorkflowError> {
    if let Some((entry, exit, event)) = parse_surv_response(&parsed.response)? {
        return Ok(entry.into_iter().chain([exit, event]).collect());
    }
    if let Some((left, right, event)) = parse_surv_interval_response(&parsed.response)? {
        return Ok(BTreeSet::from([left, right, event]));
    }
    Ok(BTreeSet::from([parsed.response.clone()]))
}

/// The columns a parsed formula reads: [`response_columns`], each term's
/// variables and `by=` column, and each slope surface's z column and terms.
pub fn formula_columns(parsed: &ParsedFormula) -> Result<BTreeSet<String>, WorkflowError> {
    let mut out = response_columns(parsed)?;
    gam_terms::inference::formula_dsl::parsed_term_column_names(&parsed.terms, &mut out);
    for surface in &parsed.slope_surfaces {
        out.insert(surface.z_column.clone());
        gam_terms::inference::formula_dsl::parsed_term_column_names(&surface.terms, &mut out);
    }
    Ok(out)
}

/// Every column a formula fit reads: [`formula_columns`] of the main, noise and
/// slope formulas and of a CTN stage-1 recipe, the z, weight, offset and
/// noise-offset columns, the recipe's weight, offset, fold and group columns,
/// and a frozen CTN's inputs and response.
///
/// This is the fit's input contract. `gam fit` loads exactly these columns and
/// the fit boundary validates exactly these, so a column the model never reads
/// cannot refuse, change or block a fit on any front door.
pub fn fit_required_columns(
    parsed: &ParsedFormula,
    config: &FitConfig,
) -> Result<BTreeSet<String>, WorkflowError> {
    use gam_terms::inference::formula_dsl::{formula_text, parse_formula};
    let mut required = formula_columns(parsed)?;
    for formula in secondary_formulas(parsed, config)? {
        required.extend(formula_columns(&formula)?);
    }
    required.extend(config.z_column.iter().cloned());
    required.extend(config.residual_columns.iter().cloned());
    required.extend(config.weight_column.iter().cloned());
    required.extend(config.offset_column.iter().cloned());
    required.extend(config.noise_offset_column.iter().cloned());
    if let Some(stage1) = config.ctn_stage1.as_ref() {
        let stage1_formula = formula_text(&stage1.response_column, &stage1.covariate_formula_rhs)?;
        let parsed_stage1 = parse_formula(&stage1_formula)?;
        required.extend(formula_columns(&parsed_stage1)?);
        required.extend(stage1.weight_column.iter().cloned());
        required.extend(stage1.offset_column.iter().cloned());
        // The cross-fitting folds are read from these labels.
        required.extend(stage1.fold_column.iter().cloned());
        required.extend(stage1.group_column.iter().cloned());
    }
    // A frozen CTN's score is evaluated from its own inputs: its covariates,
    // offset and the stage-1 response it transforms.
    if let Some(frozen) = config.frozen_ctn.as_ref() {
        let transform = crate::inference::model::FittedModel::from_payload((*frozen.0).clone());
        required.extend(
            transform
                .prediction_required_columns()
                .map_err(|reason| WorkflowError::InvalidConfig { reason })?,
        );
        required.insert(parse_formula(&transform.formula)?.response);
    }
    Ok(required)
}

/// The columns that a fit reads as factors although their cells may be numbers:
/// those a formula of the fit writes in `group()` or `factor()`, the classes of a
/// `multinomial` response, and the factors of a frozen CTN. A CSV file and a NumPy
/// array cannot say that their numbers are names, so every front door asks here
/// before it encodes a table. The automatic `.` term reads each column as it is.
///
/// A column has one kind in the whole fit. So it stays numeric if anything needs
/// its numbers, as in `s(year) + group(year)`, and `group(year)` then has one level
/// for each number.
pub fn fit_factor_columns(
    formula: &str,
    config: &FitConfig,
) -> Result<BTreeSet<String>, WorkflowError> {
    use gam_terms::inference::automatic_formula::{
        formula_has_automatic_term, formula_without_automatic_term,
    };
    use gam_terms::inference::formula_dsl::{formula_text, parsed_term_column_roles};
    let config = resolved(config)?;
    let main = if formula_has_automatic_term(formula)? {
        parse_formula(&formula_without_automatic_term(formula)?)?
    } else {
        parse_formula(formula)?
    };
    let (mut factors, mut numbers) = (BTreeSet::new(), BTreeSet::new());
    if config.family.as_deref().is_some_and(is_multinomial_family_name) {
        factors.insert(main.response.clone());
    } else {
        numbers.extend(response_columns(&main)?);
    }
    numbers.extend(config.z_column.iter().cloned());
    numbers.extend(config.residual_columns.iter().cloned());
    numbers.extend(config.weight_column.iter().cloned());
    numbers.extend(config.offset_column.iter().cloned());
    numbers.extend(config.noise_offset_column.iter().cloned());
    let mut formulas = secondary_formulas(&main, &config)?;
    formulas.push(main);
    if let Some(stage1) = config.ctn_stage1.as_ref() {
        numbers.insert(stage1.response_column.clone());
        numbers.extend(stage1.weight_column.iter().cloned());
        numbers.extend(stage1.offset_column.iter().cloned());
        let text = formula_text(&stage1.response_column, &stage1.covariate_formula_rhs)?;
        formulas.push(parse_formula(&text)?);
    }
    for formula in &formulas {
        numbers.extend(formula.slope_surfaces.iter().map(|surface| surface.z_column.clone()));
        for terms in term_lists(formula) {
            parsed_term_column_roles(terms, &mut factors, &mut numbers);
        }
    }
    if let Some(frozen) = config.frozen_ctn.as_ref() {
        let transform = crate::inference::model::FittedModel::from_payload((*frozen.0).clone());
        let schema = transform
            .require_data_schema()
            .map_err(|error| WorkflowError::InvalidConfig { reason: error.to_string() })?;
        factors.extend(schema_factor_columns(schema));
        let numeric = |column: &&SchemaColumn| column.kind != ColumnKindTag::Categorical;
        numbers.extend(schema.columns.iter().filter(numeric).map(|column| column.name.clone()));
    }
    Ok(factors.difference(&numbers).cloned().collect())
}

/// The factors of a fitted model that a table may hold as numbers: those with a
/// level that is one. Numbers in any other factor are a mistake, and the check
/// against the training table says so.
pub fn schema_factor_columns(schema: &DataSchema) -> BTreeSet<String> {
    let is_number = |level: &String| level.parse::<f64>().is_ok_and(f64::is_finite);
    let factors = schema.columns.iter().filter(|column| column.levels.iter().any(is_number));
    factors.map(|column| column.name.clone()).collect()
}

/// The terms of a formula, and those of each of its slope surfaces.
fn term_lists(formula: &ParsedFormula) -> impl Iterator<Item = &[ParsedTerm]> {
    let surfaces = formula.slope_surfaces.iter().map(|surface| surface.terms.as_slice());
    std::iter::once(formula.terms.as_slice()).chain(surfaces)
}

/// The noise and the slope formula of a fit whose main formula is `parsed`.
fn secondary_formulas(
    parsed: &ParsedFormula,
    config: &FitConfig,
) -> Result<Vec<ParsedFormula>, WorkflowError> {
    use gam_terms::inference::formula_dsl::parse_matching_auxiliary_formula;
    let formulas = [
        ("noise_formula", config.noise_formula.as_deref()),
        ("slope_formula", config.slope_formula.as_deref()),
    ];
    formulas
        .into_iter()
        .filter_map(|(name, formula)| Some((name, formula?)))
        .map(|(name, formula)| {
            Ok(parse_matching_auxiliary_formula(formula, &parsed.response, name)?.1)
        })
        .collect()
}

/// Refuses settings for a smooth that none of the fit's formulas has.
pub(crate) fn check_smooths(
    parsed: &ParsedFormula,
    config: &FitConfig,
) -> Result<(), WorkflowError> {
    if config.smooths.is_empty() {
        return Ok(());
    }
    let secondary = secondary_formulas(parsed, config)?;
    let terms: Vec<_> = std::iter::once(parsed).chain(&secondary).flat_map(term_lists).collect();
    gam_terms::smooth_descriptor::check_columns(&config.smooths, &terms)
        .map_err(|reason| WorkflowError::InvalidConfig { reason })
}

/// The columns of a table with these `headers` that a fit of `formula` reads, in
/// table order, so a front door encodes no other. The automatic `.` term reads
/// the whole table.
pub fn fit_table_columns(
    formula: &str,
    config: &FitConfig,
    headers: Vec<String>,
) -> Result<Vec<String>, WorkflowError> {
    if gam_terms::inference::automatic_formula::formula_has_automatic_term(formula)? {
        return Ok(headers);
    }
    let parsed = gam_terms::inference::formula_dsl::parse_formula(formula)?;
    let config = resolved(config)?;
    let required = fit_required_columns(&parsed, &config)?;
    // A slope formula may write `z` for the score column, whatever its name.
    let score_alias = config.z_column.is_some() || !parsed.slope_surfaces.is_empty();
    let positions: HashMap<String, usize> = headers.iter().cloned().zip(0..).collect();
    if let Some(missing) = required
        .iter()
        .find(|name| !positions.contains_key(*name) && !(score_alias && *name == "z"))
    {
        let role = (*missing == parsed.response).then_some("response");
        return Err(gam_data::DataError::column_not_found(&positions, missing, role).into());
    }
    Ok(headers
        .into_iter()
        .filter(|name| required.contains(name))
        .collect())
}

/// Expand the automatic `.` term of `formula` against `data`.
///
/// The columns `.` stands for are those no other part of the fit reads:
/// [`fit_required_columns`] of the formula without `.`, under `config`, are
/// reserved. The per-column rule is
/// [`gam_terms::inference::automatic_formula::expand_automatic_formula`], the
/// one implementation behind every front door. A formula without `.` comes
/// back unchanged with no notes.
pub fn expand_automatic_fit_formula(
    formula: &str,
    data: &Dataset,
    config: &FitConfig,
) -> Result<gam_terms::inference::automatic_formula::AutomaticFormula, WorkflowError> {
    use gam_terms::inference::automatic_formula::{
        AutomaticFormula, expand_automatic_formula, formula_has_automatic_term,
        formula_without_automatic_term,
    };
    let invalid = |reason: String| WorkflowError::InvalidConfig { reason };
    if !formula_has_automatic_term(formula)? {
        return Ok(AutomaticFormula {
            formula: formula.to_string(),
            notes: Vec::new(),
        });
    }
    let explicit = gam_terms::inference::formula_dsl::parse_formula(
        &formula_without_automatic_term(formula)?,
    )?;
    let reserved = fit_required_columns(&explicit, config)?;
    expand_automatic_formula(formula, data, &reserved).map_err(invalid)
}

pub(crate) fn resolve_continuous_column(
    data: &Dataset,
    col_map: &HashMap<String, usize>,
    column_name: &str,
    role: &str,
) -> Result<Array1<f64>, WorkflowError> {
    let col_idx = resolve_role_col(col_map, column_name, role)?;
    let values = data.values.column(col_idx).to_owned();
    for (row_idx, value) in values.iter().enumerate() {
        if !value.is_finite() {
            // Row index is reported 1-based to match the rest of gam's data
            // validators (gam-data ingestion, gamfit `_tables.py`).
            let row = row_idx + 1;
            return Err(WorkflowError::InvalidData {
                column: column_name.to_string(),
                problem: format!("is the {role} column and has non-finite value {value} at row {row}"),
            });
        }
    }
    Ok(values)
}

#[cfg(test)]
mod factor_columns_tests {
    use super::*;

    fn factors(formula: &str, config: FitConfig) -> Vec<String> {
        let factors = fit_factor_columns(formula, &config);
        factors.unwrap_or_else(|error| panic!("`{formula}`: {error}")).into_iter().collect()
    }

    /// A number is a name where `group()` or `factor()` says so and nothing needs its value.
    #[test]
    fn a_column_is_a_factor_if_the_formula_says_so_and_nothing_needs_its_numbers() {
        for (formula, expected) in [
            ("y ~ x + site", &[] as &[&str]),
            ("y ~ x + group(site)", &["site"]),
            ("y ~ x + factor(site)", &["site"]),
            ("y ~ s(site, bs=re) + group(year)", &["site", "year"]),
            ("y ~ s(x, by=site)", &[]),
            ("y ~ s(x, by=site) + group(site)", &["site"]),
            ("y ~ factor(site) + x + site:x", &["site"]),
            ("y ~ . + group(site)", &["site"]),
            // The group of a curve or a line per level is no coordinate, and its axis is one.
            ("y ~ fs(x, site) + group(site)", &["site"]),
            ("y ~ s(x, site, bs=re) + group(site)", &["site"]),
            ("y ~ s(x) + sz(site, x) + group(site)", &["site"]),
            ("y ~ s(x) + s(x, site, bs=sz) + group(site)", &["site"]),
            ("y ~ fs(year, site) + group(year)", &[]),
            ("y ~ year + group(year)", &[]),
            ("y ~ linear(year) + group(year)", &[]),
            ("y ~ bounded(year, min=0, max=1) + group(year)", &[]),
            ("y ~ s(year) + group(year)", &[]),
            ("y ~ te(x, year) + group(year)", &[]),
            ("Surv(entry, exit, event) ~ x + group(site) + group(exit)", &["site"]),
        ] {
            assert_eq!(factors(formula, FitConfig::default()), expected, "`{formula}`");
        }
    }

    /// A column has one kind in the whole fit, whichever formula or role speaks of it.
    #[test]
    fn every_formula_and_every_role_of_the_fit_has_a_say() {
        let noise = |formula: &str| FitConfig {
            noise_formula: Some(formula.to_string()),
            ..FitConfig::default()
        };
        assert_eq!(factors("y ~ s(x)", noise("y ~ group(site)")), ["site"]);
        assert_eq!(factors("y ~ group(year)", noise("y ~ s(year)")), [] as [&str; 0]);
        let weighted = FitConfig { weight_column: Some("n".into()), ..FitConfig::default() };
        assert_eq!(factors("y ~ group(n) + group(site)", weighted), ["site"]);
        let classes = FitConfig { family: Some(" Multinomial ".into()), ..FitConfig::default() };
        assert_eq!(factors("y ~ x + group(site)", classes), ["site", "y"]);
    }

    /// Numbers can only name levels that are numbers. Where the model has none, a column of
    /// numbers stays one, and the fit's own check refuses it.
    #[test]
    fn numbers_name_the_levels_of_a_model_that_has_numbers_for_levels() {
        let column = |name: &str, kind, levels: &[&str]| SchemaColumn {
            name: name.to_string(),
            kind,
            levels: levels.iter().map(|level| level.to_string()).collect(),
        };
        let schema = DataSchema {
            columns: vec![
                column("site", ColumnKindTag::Categorical, &["1", "2"]),
                column("batch", ColumnKindTag::Categorical, &["7", "control"]),
                column("species", ColumnKindTag::Categorical, &["inf", "nan", "setosa"]),
                column("x", ColumnKindTag::Continuous, &[]),
            ],
        };
        let found: Vec<_> = schema_factor_columns(&schema).into_iter().collect();
        assert_eq!(found, ["batch", "site"]);
    }
}

#[cfg(test)]
mod weight_row_index_tests {
    use super::*;
    use gam_data::{ColumnKindTag, DataSchema, SchemaColumn};
    use ndarray::Array2;

    /// Build a single-column dataset named `w` whose only column carries the
    /// supplied weight values, so the weight validators can be exercised in
    /// isolation.
    fn weight_dataset(weights: &[f64]) -> Dataset {
        let nrows = weights.len();
        let values =
            Array2::from_shape_vec((nrows, 1), weights.to_vec()).expect("rectangular weight data");
        Dataset {
            headers: vec!["w".to_string()],
            values,
            schema: DataSchema {
                columns: vec![SchemaColumn {
                    name: "w".to_string(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                }],
            },
            column_kinds: vec![ColumnKindTag::Continuous],
        }
    }

    /// Parse the integer following the `at row ` token in a validator message.
    fn parsed_row(message: &str) -> usize {
        let tail = message
            .split("at row ")
            .nth(1)
            .unwrap_or_else(|| panic!("message has no `at row` token: {message}"));
        let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
        digits
            .parse()
            .unwrap_or_else(|err| panic!("no row number after `at row` ({err}): {message}"))
    }

    /// Regression for #1597: a negative weight and a NaN weight at the SAME
    /// physical array row must report the SAME 1-based row number. Before the
    /// fix the non-negative (Rust) check reported a 0-based row while the
    /// non-finite path reported a 1-based row, so the same row 2 was named
    /// "row 2" and "row 3".
    #[test]
    fn negative_and_nonfinite_weight_report_same_one_based_row() {
        // Bad value sits at array index 2, i.e. the 3rd row (1-based).
        let neg = weight_dataset(&[1.0, 1.0, -1.0, 1.0, 1.0]);
        let nan = weight_dataset(&[1.0, 1.0, f64::NAN, 1.0, 1.0]);

        let neg_msg = match resolve_weight_column(&neg, &neg.column_map(), Some("w")) {
            Err(WorkflowError::InvalidData { column, problem }) if column == "w" => problem,
            other => panic!("expected InvalidData for negative weight, got {other:?}"),
        };
        let nan_msg = match resolve_weight_column(&nan, &nan.column_map(), Some("w")) {
            Err(WorkflowError::InvalidData { column, problem }) if column == "w" => problem,
            other => panic!("expected InvalidData for non-finite weight, got {other:?}"),
        };

        let neg_row = parsed_row(&neg_msg);
        let nan_row = parsed_row(&nan_msg);

        // Both messages must name the SAME row, and that row must be the
        // 1-based index (3) used by every other gam validator.
        assert_eq!(
            neg_row, 3,
            "negative-weight message must report 1-based row 3: {neg_msg}"
        );
        assert_eq!(
            nan_row, 3,
            "non-finite-weight message must report 1-based row 3: {nan_msg}"
        );
        assert_eq!(
            neg_row, nan_row,
            "negative and non-finite weight checks must agree on the row number: \
             {neg_msg} vs {nan_msg}"
        );
    }

    /// Every row carrying zero weight leaves nothing in the likelihood; that
    /// is a data error at the weight column, not a deep solver failure. A
    /// single positive weight is a valid (if tiny) fit and passes.
    #[test]
    fn all_zero_weights_are_rejected_as_invalid_data() {
        let zeros = weight_dataset(&[0.0, 0.0, 0.0, 0.0]);
        match resolve_fit_weight_column(&zeros, &zeros.column_map(), Some("w")) {
            Err(WorkflowError::InvalidData { column, problem }) => {
                assert_eq!(column, "w");
                assert!(problem.contains("no positive weight"), "{problem}");
            }
            other => panic!("expected InvalidData for all-zero weights, got {other:?}"),
        }

        let one_positive = weight_dataset(&[0.0, 0.0, 2.5, 0.0]);
        let weights = resolve_fit_weight_column(&one_positive, &one_positive.column_map(), Some("w"))
            .expect("zero weights alongside a positive weight are valid exclusions");
        assert_eq!(weights.to_vec(), vec![0.0, 0.0, 2.5, 0.0]);
    }
}

#[cfg(test)]
mod ctn_reserved_columns_tests {
    use super::*;
    use crate::fit_orchestration::CtnStage1Recipe;
    use crate::transformation_normal::TransformationNormalConfig;
    use gam_data::{ColumnKindTag, DataSchema, SchemaColumn};
    use ndarray::Array2;

    #[test]
    fn a_topology_race_reads_the_columns_of_its_open_term() {
        let headers = ["y", "note", "u", "t", "w"].map(String::from).to_vec();
        let formula = "y ~ s(t, u, k=8, bs=auto) + w";
        let columns = fit_table_columns(formula, &FitConfig::default(), headers);
        assert_eq!(columns.expect("the table has every column"), ["y", "u", "t", "w"]);
    }

    fn ctn_config() -> FitConfig {
        let mut recipe =
            CtnStage1Recipe::new("pgs", "x", TransformationNormalConfig::default(), None, None)
                .expect("valid stage-1 recipe");
        recipe.fold_column = Some("fold".to_string());
        recipe.group_column = Some("site".to_string());
        FitConfig {
            family: Some("bernoulli-marginal-slope".to_string()),
            ctn_stage1: Some(recipe),
            ..FitConfig::default()
        }
    }

    /// The cross-fitting fold and group labels are inputs of a CTN chain: the
    /// fit reads them to assign its folds.
    #[test]
    fn ctn_fold_and_group_columns_are_fit_inputs() {
        let parsed = gam_terms::inference::formula_dsl::parse_formula("event ~ age")
            .expect("formula parses");
        let required = fit_required_columns(&parsed, &ctn_config()).expect("required columns");
        for name in ["event", "age", "pgs", "x", "fold", "site"] {
            assert!(required.contains(name), "'{name}' missing from {required:?}");
        }
    }

    /// `.` stands for the columns no other part of the fit reads, so it must
    /// not turn the CTN's fold or group labels into outcome covariates.
    #[test]
    fn automatic_term_leaves_ctn_fold_and_group_columns_out() {
        let headers: Vec<String> = ["event", "age", "pgs", "x", "fold", "site"]
            .iter()
            .map(|name| name.to_string())
            .collect();
        let n = 40;
        let values = Array2::from_shape_fn((n, headers.len()), |(row, column)| match column {
            0 => (row % 2) as f64,
            1 => 20.0 + row as f64 * 1.37,
            2 => (row as f64 * 0.61).sin(),
            3 => row as f64 / n as f64,
            4 => (row % 5) as f64,
            _ => (row % 8) as f64 * 1.5,
        });
        let data = Dataset {
            headers: headers.clone(),
            values,
            schema: DataSchema {
                columns: headers
                    .iter()
                    .map(|name| SchemaColumn {
                        name: name.clone(),
                        kind: ColumnKindTag::Continuous,
                        levels: vec![],
                    })
                    .collect(),
            },
            column_kinds: vec![ColumnKindTag::Continuous; headers.len()],
        };
        let expanded = expand_automatic_fit_formula("event ~ .", &data, &ctn_config())
            .expect("automatic formula expands")
            .formula;
        assert!(expanded.contains("age"), "{expanded}");
        assert!(!expanded.contains("fold"), "fold labels became a covariate: {expanded}");
        assert!(!expanded.contains("site"), "group labels became a covariate: {expanded}");
    }
}

pub fn resolve_offset_column(
    data: &Dataset,
    col_map: &HashMap<String, usize>,
    column_name: Option<&str>,
) -> Result<Array1<f64>, WorkflowError> {
    let Some(column_name) = column_name else {
        return Ok(Array1::zeros(data.values.nrows()));
    };
    resolve_continuous_column(data, col_map, column_name, "offset")
}

pub fn resolve_weight_column(
    data: &Dataset,
    col_map: &HashMap<String, usize>,
    column_name: Option<&str>,
) -> Result<Array1<f64>, WorkflowError> {
    let Some(column_name) = column_name else {
        return Ok(Array1::ones(data.values.nrows()));
    };
    let values = resolve_continuous_column(data, col_map, column_name, "weights")?;
    // A prior weight scales its row's log-likelihood contribution, so it must
    // be non-negative; a zero weight excludes the row. Non-finite weights are
    // rejected by `resolve_continuous_column` / the gam-data fit boundary.
    // Row indices are 1-based to match the rest of gam's data validators.
    if let Some((row_idx, value)) = values.iter().enumerate().find(|(_, v)| **v < 0.0) {
        return Err(WorkflowError::InvalidData {
            column: column_name.to_string(),
            problem: format!(
                "is a prior-weight column and must be non-negative; found {value} at row {}",
                row_idx + 1
            ),
        });
    }
    Ok(values)
}

/// Fit-time weight column: [`resolve_weight_column`] plus the requirement that
/// the weights leave a data term to fit.
pub fn resolve_fit_weight_column(
    data: &Dataset,
    col_map: &HashMap<String, usize>,
    column_name: Option<&str>,
) -> Result<Array1<f64>, WorkflowError> {
    let values = resolve_weight_column(data, col_map, column_name)?;
    let Some(column_name) = column_name else {
        return Ok(values);
    };
    // Every row's likelihood contribution is scaled by its prior weight, so an
    // all-zero weight vector leaves no data term at all: the fit would be the
    // prior alone. Reject it here rather than let the REML outer search fail
    // on an objective with no data in it.
    if !values.iter().any(|value| *value > 0.0) {
        return Err(no_positive_weight_error(column_name, values.len()));
    }
    Ok(values)
}

/// The data error for a prior-weight column that excludes every one of its
/// `nrows` rows; shared by the fit-time weight resolver and the zero-weight
/// row seam so both report the same typed error.
pub(crate) fn no_positive_weight_error(column_name: &str, nrows: usize) -> WorkflowError {
    WorkflowError::InvalidData {
        column: column_name.to_string(),
        problem: format!(
            "is a prior-weight column with no positive weight; a zero weight \
             excludes its row, so all {nrows} rows would be excluded from the likelihood"
        ),
    }
}
