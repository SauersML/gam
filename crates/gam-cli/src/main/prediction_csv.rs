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
    pub(crate) fn read(path: &Path, name: Option<&str>, rows: usize) -> CliResult<Option<Self>> {
        let Some(name) = name else {
            return Ok(None);
        };
        if name.trim().is_empty() {
            return Err("--id-column must be a non-empty column name".into());
        }
        let values = gam::data::load_column_text(path, name)?;
        if values.len() != rows {
            return Err(format!(
                "id column '{name}' row count {} does not match prediction row count {rows}",
                values.len()
            )
            .into());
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

/// A CSV file under construction, its rows formatted in parallel.
pub(crate) struct CsvTable<'a> {
    path: &'a Path,
    file: std::fs::File,
}

impl<'a> CsvTable<'a> {
    pub(crate) fn create(path: &'a Path, header: &[&str]) -> CliResult<Self> {
        let file = std::fs::File::create(path).map_err(|error| failed(path, error.into()))?;
        let mut table = Self { path, file };
        table.append(1, |_, record| record.extend(header))?;
        Ok(table)
    }

    /// Appends `rows` rows; `row(index, record)` adds the fields of one.
    pub(crate) fn append(
        &mut self,
        rows: usize,
        row: impl Fn(usize, &mut csv::ByteRecord) + Sync,
    ) -> CliResult<()> {
        let block = |&start: &usize| -> csv::Result<Vec<u8>> {
            let mut bytes = Vec::new();
            let mut writer = csv::Writer::from_writer(&mut bytes);
            let mut record = csv::ByteRecord::new();
            for index in start..(start + ROW_BLOCK).min(rows) {
                record.clear();
                row(index, &mut record);
                writer.write_byte_record(&record)?;
            }
            writer.flush()?;
            drop(writer);
            Ok(bytes)
        };
        let starts: Vec<usize> = (0..rows).step_by(ROW_BLOCK).collect();
        for wave in starts.chunks(rayon::current_num_threads()) {
            let blocks: csv::Result<Vec<_>> = wave.par_iter().map(block).collect();
            for bytes in blocks.map_err(|error| failed(self.path, error))? {
                self.file.write_all(&bytes).map_err(|error| failed(self.path, error.into()))?;
            }
        }
        Ok(())
    }
}

fn failed(path: &Path, error: csv::Error) -> CliError {
    format!("failed to write csv '{}': {error}", path.display()).into()
}

/// Writes `header` and `rows` rows, led by the id column when there is one. `row(index, record)`
/// appends the fields of one row.
pub(crate) fn write_csv_table(
    path: &Path,
    ids: Option<&IdColumn>,
    header: &[&str],
    rows: usize,
    row: impl Fn(usize, &mut csv::ByteRecord) + Sync,
) -> CliResult<()> {
    let Some(ids) = ids else {
        return CsvTable::create(path, header)?.append(rows, row);
    };
    if header.contains(&ids.name.as_str()) {
        return Err(format!("prediction output already contains id column '{}'", ids.name).into());
    }
    let header: Vec<&str> = std::iter::once(ids.name.as_str()).chain(header.iter().copied()).collect();
    CsvTable::create(path, &header)?.append(rows, |index, record| {
        record.push_field(ids.values[index].as_bytes());
        row(index, record);
    })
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
        return Err(CliError::internal(format!(
            "internal error: column '{}' has length {} but expected {rows}",
            name.as_ref(),
            values.len()
        )));
    }
    write_csv_table(path, ids, &header, rows, |row, record| {
        let mut text = ryu::Buffer::new();
        for (_, values) in columns {
            record.push_field(text.format(values[row]).as_bytes());
        }
    })
}

/// [`write_columns_csv`] for predictions, which are numbers: anything else is refused before a file
/// exists.
pub(crate) fn write_prediction_csv<N: AsRef<str> + Sync>(
    path: &Path,
    ids: Option<&IdColumn>,
    columns: &[(N, Vec<f64>)],
) -> CliResult<()> {
    check_predictions(columns)?;
    write_columns_csv(path, ids, columns)
}

/// Refuses a value that is not finite, except an infinite limit of an interval. Under a link like
/// `1/mu` or `1/mu^2` the mean has no upper limit where the band of the predictor reaches zero.
fn check_predictions<N: AsRef<str>>(columns: &[(N, Vec<f64>)]) -> CliResult<()> {
    for (name, values) in columns {
        let name = name.as_ref();
        let limit = name.ends_with("_lower") || name.ends_with("_upper");
        let refused = |value: f64| value.is_nan() || (value.is_infinite() && !limit);
        if let Some((row, value)) = values.iter().enumerate().find(|(_, value)| refused(**value)) {
            return Err(CliError::internal(format!(
                "non-finite prediction value in column '{name}' at row {row}: {value}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_limit_may_be_infinite_and_nothing_may_be_nan() {
        for (name, value, accepted) in [
            ("posterior_mean", 1.5, true),
            ("posterior_mean", f64::INFINITY, false),
            ("posterior_mean_standard_error", f64::INFINITY, false),
            ("posterior_mean_upper", f64::INFINITY, true),
            ("observation_lower", f64::NEG_INFINITY, true),
            ("posterior_mean_upper", f64::NAN, false),
        ] {
            let checked = check_predictions(&[(name, vec![0.5, value])]);
            assert_eq!(checked.is_ok(), accepted, "{name}: {value}");
        }
    }
}
