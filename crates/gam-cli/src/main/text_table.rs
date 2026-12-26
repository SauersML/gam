//! CSV tables read as text, and the JSON documents the event commands write.

use crate::cli_errors::{CliError, CliResult};
use gam::event_history::MarkKind;
use std::path::Path;

/// A CSV file's header and cells.
pub(crate) struct TextTable<'a> {
    path: &'a Path,
    pub(crate) headers: Vec<String>,
    pub(crate) rows: Vec<Vec<String>>,
}

impl<'a> TextTable<'a> {
    pub(crate) fn read(path: &'a Path) -> CliResult<Self> {
        let failed = |error: csv::Error| {
            CliError::data(format!("failed to read '{}': {error}", path.display()))
        };
        let mut reader = csv::Reader::from_path(path).map_err(failed)?;
        let headers = reader.headers().map_err(failed)?;
        let headers = headers.iter().map(|name| name.trim().to_string()).collect();
        let rows = reader
            .records()
            .map(|record| record.map(|record| record.iter().map(str::to_string).collect()))
            .collect::<csv::Result<_>>()
            .map_err(failed)?;
        Ok(Self {
            path,
            headers,
            rows,
        })
    }

    pub(crate) fn column(&self, name: &str) -> CliResult<Vec<&str>> {
        let index = self.headers.iter().position(|header| header == name).ok_or_else(|| {
            CliError::data(format!("{} has no column {name:?}", self.path.display()))
        })?;
        Ok(self.rows.iter().map(|row| row[index].trim()).collect())
    }

    pub(crate) fn numbers(&self, name: &str) -> CliResult<Vec<f64>> {
        let number = |cell: &str| {
            cell.parse::<f64>().map_err(|_| {
                let file = self.path.display();
                CliError::data(format!("{file}: {name} {cell:?} is not a number"))
            })
        };
        self.column(name)?.into_iter().map(number).collect()
    }

    /// A column of numbers that the table may leave out, or leave empty or `nan` in any row.
    pub(crate) fn optional_numbers(&self, name: &str) -> CliResult<Vec<Option<f64>>> {
        if !self.headers.iter().any(|header| header == name) {
            return Ok(vec![None; self.rows.len()]);
        }
        let number = |cell: &str| match cell {
            "" => Ok(None),
            cell => cell.parse::<f64>().map(|value| Some(value).filter(|value| !value.is_nan())).map_err(|_| {
                let file = self.path.display();
                CliError::data(format!("{file}: {name} {cell:?} is not a number"))
            }),
        };
        self.column(name)?.into_iter().map(number).collect()
    }
}

/// The mark vocabulary `--marks name:kind,...` declares; `None` when it is absent.
pub(crate) fn declared_marks(specs: &[String]) -> CliResult<Option<Vec<(String, MarkKind)>>> {
    let mark = |spec: &String| -> CliResult<(String, MarkKind)> {
        let (name, kind) = spec
            .split_once(':')
            .ok_or_else(|| format!("--marks entry {spec:?} is not name:kind"))?;
        Ok((name.trim().to_string(), MarkKind::parse(kind)?))
    };
    let marks = specs.iter().map(mark).collect::<CliResult<Vec<_>>>()?;
    Ok((!marks.is_empty()).then_some(marks))
}

/// Writes `document` to `out`, or to stdout without one.
pub(crate) fn write_json(out: Option<&Path>, document: &serde_json::Value) -> CliResult<()> {
    let text = format!("{document:#}\n");
    match out {
        Some(path) => std::fs::write(path, text)
            .map_err(|error| format!("failed to write '{}': {error}", path.display()).into()),
        None => std::io::Write::write_all(&mut std::io::stdout(), text.as_bytes())
            .map_err(|error| format!("failed to write to stdout: {error}").into()),
    }
}
