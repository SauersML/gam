//! Categorical levels: their canonical order, their codes, and columns that arrive as labels.

use crate::error::DataError;
use crate::table::{ColumnKindTag, SchemaColumn, infer_numeric_column_kind};
use std::cmp::Ordering;
use std::collections::HashMap;

/// The order of categorical levels wherever they are sorted: byte order, except that runs of
/// ASCII digits compare by value (`"x2" < "x10"`).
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

/// Assigns codes to a column's distinct labels as they turn up.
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
    /// A missing or empty label is NaN, like a missing number. A table is read before the formula
    /// or the fitted schema is known, so the model's own input check refuses it if the model reads
    /// the column. A label of only whitespace is refused here.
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

/// One cell of a column without a declared type (a Python list, an object array, records), as the
/// front end classified it.
///
/// A front end decides only what a single value *is*. What the column is follows from all of its
/// cells in [`encode_untyped_column`], so every untyped source has one column rule.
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
/// The column is categorical iff any cell is text: a single string makes it a factor, as in a
/// data-frame library. Otherwise it is numeric, with the kind of [`infer_numeric_column_kind`]. A
/// number in a categorical column is a level labelled by `label_number(row)`, which the front end
/// supplies because the label is the value's display text in the source language. Missing cells are
/// NaN in either kind, and so is a non-finite number in a categorical column, which no level can
/// name.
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

/// Encode a categorical column supplied as integer codes into its declared `levels`, with `-1` for
/// a missing cell (the layout of a pandas `Categorical`).
///
/// The column stays a factor even when its labels look numeric. Only the levels that occur are
/// kept, in canonical order, so it encodes the same as codes, as strings, or as an Arrow
/// dictionary.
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

/// Bit key of a floating-point grouping level: equal keys iff two codes name the same level.
///
/// Factor dummies, random-effect groups, `by=` gates and factor-smooth blocks identify a level by
/// the bits of its code. Raw `to_bits()` differs from numeric equality in two places:
///
/// * **Signed zero.** `-0.0 == 0.0`, but the bits differ, and arithmetic on a group column makes
///   `-0.0` easily (`-1.0 * 0.0`, `np.round`). Such a row would match no dummy, and its effect
///   would drop out of the prediction without an error (#2145, #2146).
/// * **NaN.** Every payload and sign would be a level of its own.
///
/// Interning and lookup must **both** use this key. It is idempotent.
#[inline]
pub fn canonical_level_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else if v.is_nan() {
        f64::NAN.to_bits()
    } else {
        v.to_bits()
    }
}
