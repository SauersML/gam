//! Data files: the format follows from the file's extension.

use crate::arrow_table::{load_parquet, load_parquet_with_schema, parquet_column_text};
use crate::blocks::Reads;
use crate::delimited::{delimited_column_text, load_delimited};
use crate::error::DataError;
use crate::table::{DataSchema, EncodedDataset, UnseenCategoryPolicy};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DataFormat {
    Delimited(u8),
    Parquet,
}

pub(crate) fn detect_format(path: &Path) -> Result<DataFormat, DataError> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match ext.as_str() {
        "csv" => Ok(DataFormat::Delimited(b',')),
        "tsv" | "txt" | "tab" => Ok(DataFormat::Delimited(b'\t')),
        "parquet" | "pq" | "pqt" => Ok(DataFormat::Parquet),
        other => Err(DataError::ParseError {
            reason: format!(
                "unsupported data file extension '.{other}'; expected csv, tsv, txt, tab, parquet, pq, or pqt: '{}'",
                path.display()
            ),
        }),
    }
}

/// Read `path` on the process pool; an error names the file.
fn load<T: Send>(
    path: &Path,
    read: impl FnOnce() -> Result<T, DataError> + Send,
) -> Result<T, DataError> {
    let start = Instant::now();
    let loaded = gam_runtime::parallel::install(read);
    log::debug!("[DATA-LOAD] {} | {:.1?}", path.display(), start.elapsed());
    loaded.map_err(|error| error.with_source_path(path))
}

/// Load the requested columns of a data file, or all without any, inferring each column's kind
/// from its cells.
pub fn load_dataset_projected(
    path: &Path,
    requested_columns: &[String],
) -> Result<EncodedDataset, DataError> {
    load_dataset_projected_with_categorical_roles(path, requested_columns, &HashSet::new())
}

/// Load like [`load_dataset_projected`], but read the columns in `categorical_roles` as
/// [`ColumnKindTag::Categorical`](crate::ColumnKindTag::Categorical) even if their labels are
/// numbers.
///
/// A CSV or TSV file has no column types, so the values alone would make a factor coded in
/// numbers (`group(region)` with `0,1,2,3`) one numeric ramp instead of one level per code,
/// and `gam` would fit another model than `gamfit.fit` does from a typed data frame.
///
/// A role comes from the *formula*, not from the values: the column of `group(g)` or `factor(g)`,
/// or a categorical response. A linear term `+ x` and a smooth `s(x)` are not such roles, so an
/// integer covariate like `s(age)` stays continuous.
pub fn load_dataset_projected_with_categorical_roles(
    path: &Path,
    requested_columns: &[String],
    categorical_roles: &HashSet<&str>,
) -> Result<EncodedDataset, DataError> {
    load(path, || match detect_format(path)? {
        DataFormat::Delimited(delimiter) => {
            load_delimited(path, delimiter, requested_columns, |name| {
                if categorical_roles.contains(name) {
                    Reads::Labels
                } else {
                    Reads::Numbers
                }
            })
        }
        DataFormat::Parquet => load_parquet(path, requested_columns, categorical_roles),
    })
}

/// Load the requested columns of a data file against a fitted model's schema.
/// A column the schema does not name is inferred from its cells.
pub fn load_datasetwith_schema_projected(
    path: &Path,
    schema: &DataSchema,
    unseen_policy: UnseenCategoryPolicy,
    requested_columns: &[String],
) -> Result<EncodedDataset, DataError> {
    load(path, || match detect_format(path)? {
        DataFormat::Delimited(delimiter) => {
            let by_name = schema.by_name();
            load_delimited(path, delimiter, requested_columns, |name| {
                match by_name.get(name) {
                    Some(column) => Reads::schema(column, &unseen_policy),
                    None => Reads::Numbers,
                }
            })
        }
        DataFormat::Parquet => {
            load_parquet_with_schema(path, schema, &unseen_policy, requested_columns)
        }
    })
    .map_err(|error| error.for_fitted(schema))
}

/// Read one column as text, one string per data row, with no kind inference.
///
/// It is for columns that are carried through, such as a row identifier echoed into prediction
/// output. A numeric encoder would print the ID `00123` as `123`, collapse int64 IDs above 2^53
/// onto their neighbours, and refuse `NA`.
///
/// * CSV/TSV: each cell is trimmed, as every loader here sees it.
/// * Parquet: integers are exact, floats use the shortest text that round-trips, and every other
///   type uses Arrow's display. A null is the empty string, as CSV writes an absent field.
pub fn load_column_text(path: &Path, column: &str) -> Result<Vec<String>, DataError> {
    load(path, || match detect_format(path)? {
        DataFormat::Delimited(delimiter) => delimited_column_text(path, delimiter, column),
        DataFormat::Parquet => parquet_column_text(path, column),
    })
}

/// Load a comma-separated file, whatever its extension, inferring each column's
/// kind from its cells.
pub fn load_csvwith_inferred_schema(path: &Path) -> Result<EncodedDataset, DataError> {
    load(path, || load_delimited(path, b',', &[], |_| Reads::Numbers))
}

pub(crate) fn resolve_requested_columns(
    all_headers: &[String],
    requested_columns: &[String],
) -> Result<Vec<usize>, DataError> {
    if requested_columns.is_empty() {
        return Ok((0..all_headers.len()).collect());
    }

    let requested_set: HashSet<&str> = requested_columns.iter().map(String::as_str).collect();
    let mut selected = Vec::with_capacity(requested_set.len());
    let mut selected_names: HashSet<&str> = HashSet::with_capacity(requested_set.len());
    for (idx, name) in all_headers.iter().enumerate() {
        if requested_set.contains(name.as_str()) {
            // One name the file has twice cannot be projected onto one column.
            if !selected_names.insert(name.as_str()) {
                return Err(DataError::DegenerateColumn {
                    column: name.clone(),
                    problem: "has a duplicate name".to_string(),
                });
            }
            selected.push(idx);
        }
    }

    // The first missing name in request order is reported, as formula resolution does.
    let available_map: HashMap<String, usize> = all_headers
        .iter()
        .enumerate()
        .map(|(index, header)| (header.clone(), index))
        .collect();
    if let Some(missing) = requested_columns
        .iter()
        .find(|name| !available_map.contains_key(name.as_str()))
    {
        return Err(DataError::column_not_found(
            &available_map,
            missing,
            Some("requested"),
        ));
    }

    Ok(selected)
}

pub(crate) fn projected_headers(all_headers: &[String], selected_indices: &[usize]) -> Vec<String> {
    selected_indices
        .iter()
        .map(|&idx| all_headers[idx].clone())
        .collect()
}
