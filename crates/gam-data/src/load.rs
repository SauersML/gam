//! Data files: the format follows from the file's extension.

use crate::arrow_table::{
    load_parquet, load_parquet_with_schema, parquet_column_text, visit_parquet,
};
use crate::blocks::Reads;
use crate::delimited::{delimited_column_text, load_delimited, visit_delimited};
use crate::error::DataError;
use crate::table::{DataSchema, EncodedDataset, UnseenCategoryPolicy};
use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;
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
                "unsupported data file extension '.{other}'; expected csv, tsv, txt, parquet, or pq: '{}'",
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

/// Load the requested columns of a data file, or all of them when none are
/// named, inferring each column's kind from its cells.
pub fn load_dataset_projected(
    path: &Path,
    requested_columns: &[String],
) -> Result<EncodedDataset, DataError> {
    load_dataset_projected_with_categorical_roles(path, requested_columns, &HashSet::new())
}

/// Schema-inferring projected loader that forces a set of columns to
/// [`ColumnKindTag::Categorical`](crate::ColumnKindTag::Categorical) regardless of whether their labels parse as
/// numbers.
///
/// An untyped CSV/TSV/parquet-numeric frame cannot carry the dtype the typed
/// Python frame stamps via [`CATEGORICAL_CELL_SENTINEL`](crate::CATEGORICAL_CELL_SENTINEL), so the value-based
/// inferer would otherwise demote an integer/numeric-coded factor (e.g. a
/// `group(region)` grouping coded `0,1,2,3`) to `Continuous` and fit a single
/// numeric ramp instead of one centred factor level per code. That makes the
/// CLI's design strictly lower-capacity than the Python `gamfit.fit` design for
/// the same data, which generalizes worse on every seed.
///
/// `categorical_roles` is keyed on the *formula role*, not on a value
/// heuristic: a column is forced categorical only when the formula uses it in a
/// role that is a factor by construction (`group(g)` / `factor(g)`
/// random-effect terms, or a categorical/multinomial response). A bare `+ x`
/// linear term and a smooth argument `s(x)` are deliberately NOT included — they
/// stay value-inferred, so a genuinely continuous integer covariate like
/// `s(age)` or `+ age` remains `Continuous`. This mirrors the Python sentinel
/// outcome (`force_categorical`, the column-major inferer) while keying it on
/// the role the user actually declared.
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
}

/// Read the requested columns of a data file against a fitted model's schema and give them to
/// `visit` some rows at a time, in file order, so that memory does not grow with the file.
///
/// Every table is encoded as [`load_datasetwith_schema_projected`] encodes the whole file, and an
/// error names the row of the file. `schema` has to name every requested column: a kind that is
/// inferred is known only after the last row. With no requested columns the tables have rows and no
/// columns. The second argument of `visit` holds the cells of `text_column` as [`load_column_text`]
/// returns them, and is empty when there is no such column. An error of `visit` ends the reading.
pub fn visit_table_blocks<E: From<DataError> + Send>(
    path: &Path,
    schema: &DataSchema,
    unseen_policy: UnseenCategoryPolicy,
    requested_columns: &[String],
    text_column: Option<&str>,
    mut visit: impl FnMut(EncodedDataset, Vec<String>) -> Result<(), E> + Send,
) -> Result<(), E> {
    let by_name = schema.by_name();
    let column = |name: &str| {
        by_name.get(name).copied().ok_or_else(|| DataError::SchemaMismatch {
            reason: format!("the model's schema has no column '{name}'"),
        })
    };
    for name in requested_columns {
        column(name)?;
    }
    let mut stopped = None;
    let visit = |table: EncodedDataset, cells: Vec<String>| match visit(table, cells) {
        Ok(()) => ControlFlow::Continue(()),
        Err(error) => {
            stopped = Some(error);
            ControlFlow::Break(())
        }
    };
    gam_runtime::parallel::install(|| -> Result<(), DataError> {
        match detect_format(path)? {
            DataFormat::Delimited(delimiter) => {
                let reads = |name: &str| {
                    column(name).map(|column| Reads::schema(column, &unseen_policy))
                };
                visit_delimited(path, delimiter, requested_columns, text_column, reads, visit)
            }
            DataFormat::Parquet => {
                visit_parquet(path, requested_columns, text_column, schema, &unseen_policy, visit)
            }
        }
    })
    .map_err(|error| error.with_source_path(path))?;
    stopped.map_or(Ok(()), Err)
}

/// Read one column as text, one string per data row, with no kind inference.
///
/// This is for columns that are carried through rather than modelled, such as
/// a row identifier echoed into prediction output. It must return the text the
/// user wrote, not a re-rendering of a number. A numeric encoder would print
/// the ID `00123` as `123`, collapse int64 IDs above 2^53 onto their neighbours,
/// and refuse `NA`.
///
/// * CSV/TSV: each cell is returned trimmed, which is the text every loader
///   here sees. Headers, duplicate or missing column names, and row widths are
///   checked exactly as the inferred loader checks them.
/// * Parquet: integers are exact; floats use the shortest text that
///   round-trips the stored value; strings, dictionaries and every other Arrow
///   type use Arrow's display formatting. A null is the empty string, which is
///   how CSV writes an absent field.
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
            // A requested column the file names twice cannot be projected onto
            // one column. Without this the count check below mistook the extra
            // match for a missing column and reported an empty list of names.
            if !selected_names.insert(name.as_str()) {
                return Err(DataError::DegenerateColumn {
                    column: name.clone(),
                    problem: "has a duplicate name".to_string(),
                });
            }
            selected.push(idx);
        }
    }

    // With duplicates refused above, a short selection means a requested name
    // the file does not have. The first one in request order is reported,
    // typed, exactly as formula resolution reports a missing column: the
    // request named a column the table lacks, the request's defect.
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

/// Where a file has the requested columns, none when none are named, and its text column.
pub(crate) fn visited_columns(
    all_headers: &[String],
    requested_columns: &[String],
    text_column: Option<&str>,
) -> Result<(Vec<usize>, Option<usize>), DataError> {
    let selected = if requested_columns.is_empty() {
        Vec::new()
    } else {
        resolve_requested_columns(all_headers, requested_columns)?
    };
    let text = text_column
        .map(|name| resolve_requested_columns(all_headers, &[name.to_string()]))
        .transpose()?;
    Ok((selected, text.map(|index| index[0])))
}

pub(crate) fn projected_headers(all_headers: &[String], selected_indices: &[usize]) -> Vec<String> {
    selected_indices
        .iter()
        .map(|&idx| all_headers[idx].clone())
        .collect()
}
