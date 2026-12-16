//! Categorical levels: their canonical order, their codes, and columns that arrive as labels.

use crate::error::DataError;
use crate::table::{ColumnKindTag, SchemaColumn, infer_numeric_column_kind};
use std::cmp::Ordering;
use std::collections::HashMap;

/// The canonical order of categorical level labels: byte order, except that
/// runs of ASCII digits compare by numeric value (`"x2" < "x10"`). Every
/// surface that sorts levels (canonical codes, two-level response coding)
/// uses this one comparator.
pub fn natural_level_cmp(a: &str, b: &str) -> Ordering {
    let mut ia = 0;
    let mut ib = 0;
    let ba = a.as_bytes();
    let bb = b.as_bytes();
    while ia < ba.len() && ib < bb.len() {
        if ba[ia].is_ascii_digit() && bb[ib].is_ascii_digit() {
            let sa = ia;
            let sb = ib;
            while ia < ba.len() && ba[ia].is_ascii_digit() {
                ia += 1;
            }
            while ib < bb.len() && bb[ib].is_ascii_digit() {
                ib += 1;
            }
            let da = &a[sa..ia];
            let db = &b[sb..ib];
            let ta = da.trim_start_matches('0');
            let tb = db.trim_start_matches('0');
            let ta = if ta.is_empty() { "0" } else { ta };
            let tb = if tb.is_empty() { "0" } else { tb };
            match ta.len().cmp(&tb.len()).then_with(|| ta.cmp(tb)) {
                Ordering::Equal if da.len() != db.len() => return da.len().cmp(&db.len()),
                Ordering::Equal => {}
                ord => return ord,
            }
        } else {
            match ba[ia].cmp(&bb[ib]) {
                Ordering::Equal => {
                    ia += 1;
                    ib += 1;
                }
                ord => return ord,
            }
        }
    }
    ba.len().cmp(&bb.len())
}

/// Assigns codes to a column's distinct labels as they turn up, and owns each
/// label once.
#[derive(Default)]
pub(crate) struct LevelInterner {
    codes: HashMap<String, usize>,
}

impl LevelInterner {
    pub(crate) fn code(&self, label: &str) -> Option<usize> {
        self.codes.get(label).copied()
    }

    pub(crate) fn intern(&mut self, label: &str) -> usize {
        match self.code(label) {
            Some(code) => code,
            None => self.intern_owned(label.to_string()),
        }
    }

    pub(crate) fn intern_owned(&mut self, label: String) -> usize {
        let next = self.codes.len();
        *self.codes.entry(label).or_insert(next)
    }

    /// Encode one cell of a column declared categorical; `row` is 1-based.
    ///
    /// Table ingestion happens before a formula or fitted-model schema is
    /// available, so it cannot decide whether a missing cell belongs to a
    /// column the model will consume. A missing label therefore travels in the
    /// same representation as a missing number (`NaN`) and is refused only at
    /// the model's actual input contract. An empty label is the same absence;
    /// a label of only whitespace is refused here.
    pub(crate) fn encode(
        &mut self,
        name: &str,
        row: usize,
        label: Option<&str>,
    ) -> Result<f64, DataError> {
        match label {
            None | Some("") => Ok(f64::NAN),
            Some(label) => match label.trim() {
                "" => Err(DataError::empty_cell(name, row)),
                label => Ok(self.intern(label) as f64),
            },
        }
    }

    /// The labels, by code.
    pub(crate) fn into_labels(self) -> Vec<String> {
        let mut labels = vec![String::new(); self.codes.len()];
        for (label, code) in self.codes {
            labels[code] = label;
        }
        labels
    }

    /// The labels in canonical order, and the place in it of each code.
    pub(crate) fn into_canonical(self) -> (Vec<String>, Vec<f64>) {
        let mut labels: Vec<(String, usize)> = self.codes.into_iter().collect();
        labels.sort_unstable_by(|(a, _), (b, _)| natural_level_cmp(a, b));
        let mut ranks = vec![0.0; labels.len()];
        for (rank, (_, code)) in labels.iter().enumerate() {
            ranks[*code] = rank as f64;
        }
        (labels.into_iter().map(|(label, _)| label).collect(), ranks)
    }

    /// The finished column, given its cells as this interner encoded them.
    fn finish(self, name: &str, mut values: Vec<f64>) -> (SchemaColumn, Vec<f64>) {
        let (levels, ranks) = self.into_canonical();
        for value in values.iter_mut().filter(|value| !value.is_nan()) {
            *value = ranks[*value as usize];
        }
        let column = SchemaColumn {
            name: name.to_string(),
            kind: ColumnKindTag::Categorical,
            levels,
        };
        (column, values)
    }
}

fn no_cells() -> DataError {
    DataError::EmptyInput {
        reason: "table data cannot be empty".to_string(),
    }
}

/// Encode a dtype-declared categorical column. A missing or empty label is NaN,
/// and the levels that occur take the canonical order.
pub fn encode_optional_categorical_column(
    name: &str,
    column: &[Option<&str>],
) -> Result<(SchemaColumn, Vec<f64>), DataError> {
    if column.is_empty() {
        return Err(no_cells());
    }
    let mut levels = LevelInterner::default();
    let values = column
        .iter()
        .enumerate()
        .map(|(row, label)| levels.encode(name, row + 1, *label))
        .collect::<Result<_, _>>()?;
    Ok(levels.finish(name, values))
}

/// One cell of a column that arrives without a declared type — a Python list,
/// an object array, a row of records — as the front end classified it.
///
/// A front end decides only what a single value *is*; what the column is
/// follows from all of its cells through [`encode_untyped_column`], so every
/// untyped source (dict, records, rows, object arrays, object-dtype frames)
/// gets one column rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UntypedCell<'a> {
    /// No value (`None`, or a numeric NaN).
    Missing,
    /// A value that converts to a number.
    Number(f64),
    /// A text value.
    Text(&'a str),
    /// A value that is neither text nor a number; the payload names its type.
    Unsupported(&'a str),
}

/// Infer and encode one untyped column.
///
/// The column is categorical iff any cell is text — a single string makes the
/// column a factor, as it does for an object column in a data-frame library —
/// and otherwise numeric, with [`infer_numeric_column_kind`] choosing between
/// `Binary` and `Continuous`. A numeric cell of a categorical column is a level
/// labelled by `label_number(row)`; the front end owns that spelling because the
/// label is the value's own display text in the source language. Missing cells
/// stay missing (`NaN`) in either kind, and a non-finite number in a categorical
/// column is missing because no level can name it.
pub fn encode_untyped_column<F>(
    name: &str,
    cells: &[UntypedCell<'_>],
    mut label_number: F,
) -> Result<(SchemaColumn, Vec<f64>), DataError>
where
    F: FnMut(usize) -> Result<String, DataError>,
{
    if cells.is_empty() {
        return Err(no_cells());
    }
    if let Some((row, type_name)) = cells.iter().enumerate().find_map(|(row, cell)| match cell {
        UntypedCell::Unsupported(type_name) => Some((row, *type_name)),
        _ => None,
    }) {
        return Err(DataError::InvalidValue {
            reason: format!(
                "unsupported value of type '{type_name}' at row {}, column '{name}'; \
                 cells must be numbers, strings or missing",
                row + 1
            ),
        });
    }
    if !cells.iter().any(|cell| matches!(cell, UntypedCell::Text(_))) {
        let values = cells
            .iter()
            .map(|cell| match cell {
                UntypedCell::Number(value) => *value,
                _ => f64::NAN,
            })
            .collect::<Vec<_>>();
        let kind = infer_numeric_column_kind(values.iter().copied());
        return Ok((
            SchemaColumn {
                name: name.to_string(),
                kind,
                levels: Vec::new(),
            },
            values,
        ));
    }
    let number_labels = cells
        .iter()
        .enumerate()
        .map(|(row, cell)| match cell {
            UntypedCell::Number(value) if value.is_finite() => label_number(row).map(Some),
            _ => Ok(None),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let labels = cells
        .iter()
        .zip(&number_labels)
        .map(|(cell, number_label)| match cell {
            UntypedCell::Text(text) => Some(*text),
            _ => number_label.as_deref(),
        })
        .collect::<Vec<_>>();
    encode_optional_categorical_column(name, &labels)
}

/// Encode a categorical column supplied as integer codes into its declared
/// `levels`, with `-1` marking a missing cell (the pandas `Categorical`
/// layout).
///
/// The declared categorical type is the caller's intent, so the column stays a
/// factor even when its labels look numeric. Only the levels that occur are
/// kept, and they take the canonical natural order and label rules of
/// [`encode_optional_categorical_column`], so a column encodes the same whether
/// it arrives as codes, as strings, or as an Arrow dictionary.
pub fn encode_categorical_codes(
    name: &str,
    codes: &[i64],
    levels: &[String],
) -> Result<(SchemaColumn, Vec<f64>), DataError> {
    if codes.is_empty() {
        return Err(no_cells());
    }
    let mut interner = LevelInterner::default();
    // What each declared level encodes as, once a cell has used it.
    let mut encoded: Vec<Option<f64>> = vec![None; levels.len()];
    let values = codes
        .iter()
        .enumerate()
        .map(|(row, &code)| {
            if code == -1 {
                return Ok(f64::NAN);
            }
            let slot = usize::try_from(code).ok().and_then(|code| encoded.get_mut(code));
            let Some(slot) = slot else {
                return Err(DataError::InvalidValue {
                    reason: format!(
                        "categorical code {code} at row {}, column '{name}' is outside \
                         its {} declared levels",
                        row + 1,
                        levels.len()
                    ),
                });
            };
            if let Some(value) = *slot {
                return Ok(value);
            }
            let value = interner.encode(name, row + 1, Some(&levels[code as usize]))?;
            *slot = Some(value);
            Ok(value)
        })
        .collect::<Result<_, _>>()?;
    Ok(interner.finish(name, values))
}

/// Canonical bit key for a floating-point categorical / grouping level.
///
/// Factor dummies, random-effect groups, `by=` gates and factor-smooth blocks
/// all identify a level by the raw bits of its numeric code — they intern the
/// observed codes with `f64::to_bits()` and, at fit/predict time, gate each row
/// by `data_bits == level_bits`. Raw `to_bits()` is a **bit** identity, not the
/// **numeric** equality IEEE-754 defines, and the two disagree in exactly two
/// places:
///
/// * **Signed zero.** `+0.0` is `0x0000_0000_0000_0000` and `-0.0` is
///   `0x8000_0000_0000_0000`, yet IEEE-754 guarantees `+0.0 == -0.0`. Keying on
///   raw bits splits one physical group into two: a row whose code is `-0.0`
///   matches no `+0.0` dummy, so its factor / random effect silently drops and
///   the prediction collapses onto the intercept / population mean. Signed zero
///   arises routinely from ordinary float arithmetic on a computed group column
///   (`-1.0 * 0.0`, a centred/differenced column landing on `-0.0`, `np.round`
///   emitting `-0.0`), and the miss is silent — no schema error, `check()` still
///   reports `ok=True`. See #2145 (random effect) and #2146 (factor dummy).
/// * **NaN.** Every quiet/signalling NaN payload and sign bit denotes "not a
///   number", so `2^53`-ish distinct bit patterns would otherwise intern as
///   distinct levels. (NaN group codes are rejected upstream on most paths, but
///   canonicalising here keeps the key numerically honest regardless.)
///
/// This maps both encodings to a single canonical key while leaving every
/// ordinary finite value bit-stable, so that
/// `canonical_level_bits(a) == canonical_level_bits(b)` iff `a` and `b` name the
/// same real-valued level. Interning and lookup must **both** route through this
/// function; because it is idempotent, applying it to an already-canonical
/// frozen level set is a no-op.
#[inline]
pub fn canonical_level_bits(v: f64) -> u64 {
    if v == 0.0 {
        // Matches both +0.0 and -0.0 (IEEE-754: -0.0 == 0.0); collapse to +0.0.
        0.0_f64.to_bits()
    } else if v.is_nan() {
        // Collapse every NaN payload/sign to one canonical quiet-NaN key.
        f64::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

/// Prefix a typed Python frame stamps onto a cell that originates from a
/// genuinely-categorical source column (string / object / categorical dtype).
/// Schema inference and the schema-guided predict ingest
/// (`gam-pyffi::string_records_from_rows`) both strip this prefix before
/// recording or matching a level; its presence forces
/// the column to `Categorical` even when every label parses as a number, so a
/// string column labeled "0","1","2" is one centred factor level per label
/// rather than a numeric ramp (#1317 / #1318). A leading NUL never appears in a
/// numeric literal, so an untyped CSV/array frame (no prefix) is unaffected.
pub const CATEGORICAL_CELL_SENTINEL: char = '\u{0}';

/// Strip the leading [`CATEGORICAL_CELL_SENTINEL`] from a cell if present,
/// returning the clean text and whether the marker was found.
pub fn strip_categorical_sentinel(cell: &str) -> (&str, bool) {
    match cell.strip_prefix(CATEGORICAL_CELL_SENTINEL) {
        Some(rest) => (rest, true),
        None => (cell, false),
    }
}
