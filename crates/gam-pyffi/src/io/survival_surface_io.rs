//! The curves of a survival prediction, read at any time or streamed to CSV.
//! The interpolation law and the tile geometry live in `gam-models`.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use gam::families::survival::{SurvivalSurface, SurvivalSurfaceChunkPolicy, SurvivalSurfaceKind};
use ndarray::ArrayView1;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::{DetachOnPool, py_value_error};

/// Every real time has a survival value, `t < 0` and `t = +inf` included (gam#965); NaN has none.
fn require_query_times(times: ArrayView1<'_, f64>) -> PyResult<()> {
    if times.is_empty() {
        return Err(py_value_error(
            "survival prediction requires at least one time".to_string(),
        ));
    }
    match times.iter().position(|time| time.is_nan()) {
        Some(index) => Err(py_value_error(format!(
            "survival prediction times must not be NaN (index {index})"
        ))),
        None => Ok(()),
    }
}

/// The `kind` curve of every row at `times`.
#[pyfunction]
pub(crate) fn survival_curve_at<'py>(
    py: Python<'py>,
    kind: &str,
    grid: PyReadonlyArray1<'py, f64>,
    curve: PyReadonlyArray2<'py, f64>,
    times: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let kind = SurvivalSurfaceKind::parse(kind).map_err(py_value_error)?;
    let (grid, curve, times) = (grid.as_array(), curve.as_array(), times.as_array());
    require_query_times(times)?;
    let out = py
        .detach_on_pool(move || SurvivalSurface::new(kind, grid, curve)?.interpolate(times))
        .map_err(py_value_error)?;
    Ok(out.into_pyarray(py))
}

/// Half-open `(row_start, row_stop, time_start, time_stop)` tiles. A side left out follows from the
/// memory budget.
#[pyfunction]
#[pyo3(signature = (n_rows, n_times, people_chunk = None, time_grid_chunk = None))]
pub(crate) fn survival_chunk_ranges(
    n_rows: usize,
    n_times: usize,
    people_chunk: Option<usize>,
    time_grid_chunk: Option<usize>,
) -> PyResult<Vec<(usize, usize, usize, usize)>> {
    let chunks = SurvivalSurfaceChunkPolicy::default()
        .chunks(n_rows, n_times, people_chunk, time_grid_chunk)
        .map_err(py_value_error)?;
    Ok(chunks
        .into_iter()
        .map(|chunk| (chunk.row_start, chunk.row_end, chunk.time_start, chunk.time_end))
        .collect())
}

fn write_csv_field(writer: &mut BufWriter<File>, value: &str) -> std::io::Result<()> {
    let needs_quotes = value
        .bytes()
        .any(|byte| matches!(byte, b',' | b'"' | b'\n' | b'\r'));
    if !needs_quotes {
        writer.write_all(value.as_bytes())?;
        return Ok(());
    }
    writer.write_all(b"\"")?;
    for byte in value.bytes() {
        if byte == b'"' {
            writer.write_all(b"\"\"")?;
        } else {
            writer.write_all(&[byte])?;
        }
    }
    writer.write_all(b"\"")
}

/// Stream survival at `times` to `path`, one line per row and time, without holding the matrix.
#[pyfunction]
pub(crate) fn write_survival_csv(
    py: Python<'_>,
    path: PathBuf,
    grid: PyReadonlyArray1<'_, f64>,
    survival: PyReadonlyArray2<'_, f64>,
    times: PyReadonlyArray1<'_, f64>,
    ids: Option<(String, Vec<String>)>,
) -> PyResult<()> {
    let (grid, survival, times) = (grid.as_array(), survival.as_array(), times.as_array());
    require_query_times(times)?;
    py.detach_on_pool(move || -> Result<(), String> {
        let surface = SurvivalSurface::new(SurvivalSurfaceKind::Survival, grid, survival)?;
        if let Some((column, ids)) = &ids
            && ids.len() != surface.nrows()
        {
            return Err(format!(
                "id column '{column}' has {} ids for {} survival curves",
                ids.len(),
                surface.nrows()
            ));
        }
        let failed =
            |error: std::io::Error| format!("failed to write survival CSV '{}': {error}", path.display());
        let mut writer = BufWriter::new(File::create(&path).map_err(failed)?);
        writer.write_all(b"row,").map_err(failed)?;
        if let Some((column, _)) = &ids {
            write_csv_field(&mut writer, column).map_err(failed)?;
            writer.write_all(b",").map_err(failed)?;
        }
        writer.write_all(b"time,survival\n").map_err(failed)?;
        for row in 0..surface.nrows() {
            for &time in times {
                write!(writer, "{row},").map_err(failed)?;
                if let Some((_, ids)) = &ids {
                    write_csv_field(&mut writer, &ids[row]).map_err(failed)?;
                    writer.write_all(b",").map_err(failed)?;
                }
                writeln!(writer, "{time},{}", surface.value_at(row, time)?).map_err(failed)?;
            }
        }
        writer.flush().map_err(failed)
    })
    .map_err(py_value_error)
}
