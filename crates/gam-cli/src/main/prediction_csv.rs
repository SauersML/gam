use super::*;
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use std::io::Write;

/// The `--id-column` values a prediction table echoes as its first column.
pub(crate) struct IdColumn {
    pub(crate) name: String,
    pub(crate) values: Vec<String>,
}

impl IdColumn {
    /// Reads the column as text ([`gam::data::load_column_text`]): the numeric encoder would turn
    /// `00123` into `123` and round int64 keys above 2^53 onto their neighbours.
    pub(crate) fn read(path: &Path, name: Option<&str>, rows: usize) -> Result<Option<Self>, String> {
        let Some(name) = name else {
            return Ok(None);
        };
        if name.trim().is_empty() {
            return Err("--id-column must be a non-empty column name".to_string());
        }
        let values = gam::data::load_column_text(path, name).map_err(|e| e.to_string())?;
        if values.len() != rows {
            return Err(format!(
                "id column '{name}' row count {} does not match prediction row count {rows}",
                values.len()
            ));
        }
        Ok(Some(Self {
            name: name.to_string(),
            values,
        }))
    }
}

/// The shortest decimal that parses back to exactly `value` (#4575). A fixed
/// number of decimal places is an absolute rounding: it prints any value
/// below half its last place as 0 and drops the relative digits of every
/// small one, so a probability, a tail bound or a posterior draw would not
/// survive the round trip through the file.
pub(crate) fn csv_float(value: f64) -> String {
    ryu::Buffer::new().format(value).to_string()
}

/// Rows one thread formats at a time.
const ROW_BLOCK: usize = 1 << 14;

/// Writes `header` and `rows` rows, led by the id column when there is one. `row(index, record)`
/// appends the fields of one row.
pub(crate) fn write_csv_table(
    path: &Path,
    ids: Option<&IdColumn>,
    header: &[&str],
    rows: usize,
    row: impl Fn(usize, &mut csv::ByteRecord) + Sync,
) -> CliResult<()> {
    if let Some(ids) = ids
        && header.contains(&ids.name.as_str())
    {
        return Err(format!("prediction output already contains id column '{}'", ids.name).into());
    }
    let failed = |error: csv::Error| CliError::FileWriteFailed {
        reason: format!("failed to write csv '{}': {error}", path.display()),
    };
    let text = |records: &mut dyn Iterator<Item = csv::ByteRecord>| -> csv::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        let mut writer = csv::Writer::from_writer(&mut bytes);
        for record in records {
            writer.write_byte_record(&record)?;
        }
        writer.flush()?;
        drop(writer);
        Ok(bytes)
    };
    let names: csv::ByteRecord = ids
        .map(|ids| ids.name.as_str())
        .iter()
        .chain(header)
        .copied()
        .collect();
    let block = |&start: &usize| {
        text(&mut (start..(start + ROW_BLOCK).min(rows)).map(|index| {
            let mut record = csv::ByteRecord::new();
            if let Some(ids) = ids {
                record.push_field(ids.values[index].as_bytes());
            }
            row(index, &mut record);
            record
        }))
    };
    let mut file = std::fs::File::create(path).map_err(|error| failed(error.into()))?;
    let head = text(&mut std::iter::once(names)).map_err(failed)?;
    file.write_all(&head).map_err(|error| failed(error.into()))?;
    let starts: Vec<usize> = (0..rows).step_by(ROW_BLOCK).collect();
    for wave in starts.chunks(rayon::current_num_threads()) {
        let blocks: Vec<Vec<u8>> = wave
            .par_iter()
            .map(block)
            .collect::<csv::Result<_>>()
            .map_err(failed)?;
        for bytes in blocks {
            file.write_all(&bytes).map_err(|error| failed(error.into()))?;
        }
    }
    Ok(())
}

/// Writes named columns of one length, each value as its shortest round-trip decimal.
pub(crate) fn write_columns_csv<N: AsRef<str> + Sync>(
    path: &Path,
    ids: Option<&IdColumn>,
    columns: &[(N, Vec<f64>)],
) -> CliResult<()> {
    let header: Vec<&str> = columns.iter().map(|(name, _)| name.as_ref()).collect();
    let rows = columns.first().map_or(0, |(_, values)| values.len());
    if let Some((name, values)) = columns.iter().find(|(_, values)| values.len() != rows) {
        return Err(CliError::Internal {
            reason: format!(
                "internal error: column '{}' has length {} but expected {rows}",
                name.as_ref(),
                values.len()
            ),
        });
    }
    write_csv_table(path, ids, &header, rows, |row, record| {
        let mut text = ryu::Buffer::new();
        for (_, values) in columns {
            record.push_field(text.format(values[row]).as_bytes());
        }
    })
}

/// [`write_columns_csv`] for predictions that are finite by definition: anything else is refused
/// before a file exists.
pub(crate) fn write_prediction_csv<N: AsRef<str> + Sync>(
    path: &Path,
    ids: Option<&IdColumn>,
    columns: &[(N, Vec<f64>)],
) -> CliResult<()> {
    for (name, values) in columns {
        if let Some((row, value)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(CliError::Internal {
                reason: format!(
                    "non-finite prediction value in column '{}' at row {row}: {value}",
                    name.as_ref()
                ),
            });
        }
    }
    write_columns_csv(path, ids, columns)
}

/// A posterior band on the published response-scale mean: its posterior
/// standard deviation and its credible bounds, which always travel together.
#[derive(Clone, Copy)]
pub(crate) struct ResponseBand<'a> {
    pub(crate) std_error: ArrayView1<'a, f64>,
    pub(crate) lower: ArrayView1<'a, f64>,
    pub(crate) upper: ArrayView1<'a, f64>,
}

impl<'a> ResponseBand<'a> {
    /// Pairs the three band columns an uncertainty evaluator returns. A partial
    /// band is an internal contract violation, never a smaller table.
    pub(crate) fn from_parts(
        std_error: Option<ArrayView1<'a, f64>>,
        lower: Option<ArrayView1<'a, f64>>,
        upper: Option<ArrayView1<'a, f64>>,
    ) -> CliResult<Option<Self>> {
        match (std_error, lower, upper) {
            (Some(std_error), Some(lower), Some(upper)) => Ok(Some(Self {
                std_error,
                lower,
                upper,
            })),
            (None, None, None) => Ok(None),
            (std_error, lower, upper) => Err(CliError::Internal {
                reason: format!(
                    "internal error: a prediction band needs its standard error and both bounds \
                     together (std_error present: {}, lower present: {}, upper present: {})",
                    std_error.is_some(),
                    lower.is_some(),
                    upper.is_some()
                ),
            }),
        }
    }

    fn append_to(self, columns: &mut Vec<(&'static str, Vec<f64>)>) {
        columns.push(("std_error", self.std_error.to_vec()));
        columns.push(("mean_lower", self.lower.to_vec()));
        columns.push(("mean_upper", self.upper.to_vec()));
    }
}

fn probabilities(values: ArrayView1<'_, f64>) -> Vec<f64> {
    values.iter().map(|&value| value.clamp(0.0, 1.0)).collect()
}

fn complements(values: &[f64]) -> Vec<f64> {
    values.iter().map(|&value| 1.0 - value).collect()
}

/// Survival predictions: the plug-in `S(η̂)` beside the posterior mean `E[S(η)]` and its complement
/// `failure_prob`. The band's `std_error` is the posterior SD of `survival_prob`; `eta_std_error` is
/// that of `eta`.
pub(crate) fn write_survival_prediction_csv(
    path: &Path,
    ids: Option<&IdColumn>,
    eta: ArrayView1<'_, f64>,
    survival_prob_plugin: ArrayView1<'_, f64>,
    survival_prob: ArrayView1<'_, f64>,
    eta_std_error: Option<ArrayView1<'_, f64>>,
    band: Option<ResponseBand<'_>>,
) -> CliResult<()> {
    let survival = probabilities(survival_prob);
    let failure = complements(&survival);
    let mut columns = vec![
        ("eta", eta.to_vec()),
        ("survival_prob_plugin", probabilities(survival_prob_plugin)),
        ("survival_prob", survival),
        ("failure_prob", failure),
        ("risk_score", eta.to_vec()),
    ];
    if let Some(values) = eta_std_error {
        columns.push(("eta_std_error", values.to_vec()));
    }
    if let Some(band) = band {
        band.append_to(&mut columns);
    }
    write_prediction_csv(path, ids, &columns)
}

/// Event probabilities of a survival hazard window. The band's `std_error` is the posterior SD of
/// the event probability `mean`.
pub(crate) fn write_survival_binary_prediction_csv(
    path: &Path,
    ids: Option<&IdColumn>,
    eta: ArrayView1<'_, f64>,
    event_prob_plugin: ArrayView1<'_, f64>,
    event_prob: ArrayView1<'_, f64>,
    band: Option<ResponseBand<'_>>,
) -> CliResult<()> {
    let event = probabilities(event_prob);
    let survival = complements(&event);
    let mut columns = vec![
        ("eta", eta.to_vec()),
        ("mean_plugin", probabilities(event_prob_plugin)),
        ("mean", event.clone()),
        ("event_prob", event.clone()),
        ("failure_prob", event),
        ("survival_prob", survival),
        ("risk_score", eta.to_vec()),
    ];
    if let Some(band) = band {
        band.append_to(&mut columns);
    }
    write_prediction_csv(path, ids, &columns)
}
