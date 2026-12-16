//! CSV tables read as text, and the JSON documents the event commands write.

use gam::event_history::MarkKind;
use std::path::Path;

/// A CSV file's header and cells.
pub(crate) struct TextTable<'a> {
    path: &'a Path,
    pub(crate) headers: Vec<String>,
    pub(crate) rows: Vec<Vec<String>>,
}

impl<'a> TextTable<'a> {
    pub(crate) fn read(path: &'a Path) -> Result<Self, String> {
        let failed = |error: csv::Error| format!("failed to read '{}': {error}", path.display());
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

    pub(crate) fn column(&self, name: &str) -> Result<Vec<&str>, String> {
        let index = self
            .headers
            .iter()
            .position(|header| header == name)
            .ok_or_else(|| format!("{} has no column {name:?}", self.path.display()))?;
        Ok(self.rows.iter().map(|row| row[index].trim()).collect())
    }

    pub(crate) fn numbers(&self, name: &str) -> Result<Vec<f64>, String> {
        let number = |cell: &str| {
            cell.parse::<f64>()
                .map_err(|_| format!("{}: {name} {cell:?} is not a number", self.path.display()))
        };
        self.column(name)?.into_iter().map(number).collect()
    }
}

/// The mark vocabulary `--marks name:kind,...` declares; `None` when it is absent.
pub(crate) fn declared_marks(specs: &[String]) -> Result<Option<Vec<(String, MarkKind)>>, String> {
    let mark = |spec: &String| -> Result<(String, MarkKind), String> {
        let (name, kind) = spec
            .split_once(':')
            .ok_or_else(|| format!("--marks entry {spec:?} is not name:kind"))?;
        let kind = MarkKind::parse(kind).map_err(|error| error.to_string())?;
        Ok((name.trim().to_string(), kind))
    };
    let marks = specs.iter().map(mark).collect::<Result<Vec<_>, _>>()?;
    Ok((!marks.is_empty()).then_some(marks))
}

/// Writes `document` to `out`, or to stdout without one.
pub(crate) fn write_json(out: Option<&Path>, document: &serde_json::Value) -> Result<(), String> {
    let text = format!("{document:#}\n");
    match out {
        Some(path) => std::fs::write(path, text)
            .map_err(|error| format!("failed to write '{}': {error}", path.display())),
        None => std::io::Write::write_all(&mut std::io::stdout(), text.as_bytes())
            .map_err(|error| format!("failed to write to stdout: {error}")),
    }
}
