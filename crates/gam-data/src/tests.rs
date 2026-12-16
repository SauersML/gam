#![cfg(test)]

use super::*;
use crate::error::shared_prefix;
use crate::load::{DataFormat, detect_format, projected_headers, resolve_requested_columns};
use arrow::array::ArrayRef;
use arrow::datatypes::{Field, Schema};
use arrow::error::ArrowError;
use arrow::record_batch::{RecordBatch, RecordBatchIterator};
use csv::StringRecord;
use gam_problem::ErrorCategory;
use ndarray::Array2;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

fn rows(cells: &[&[&str]]) -> Vec<StringRecord> {
    cells
        .iter()
        .map(|r| StringRecord::from(r.to_vec()))
        .collect()
}

#[test]
fn dtype_categorical_missing_cell_is_not_promoted_to_a_level() {
    let column = [Some("g10"), None, Some("g2"), Some("g10")];
    let (schema, values) = encode_optional_categorical_column("group", &column)
        .expect("encode typed categorical values with a missing cell");

    assert_eq!(schema.kind, ColumnKindTag::Categorical);
    assert_eq!(schema.levels, vec!["g2", "g10"]);
    assert_eq!(values[0], 1.0);
    assert!(values[1].is_nan());
    assert_eq!(values[2], 0.0);
    assert_eq!(values[3], 1.0);
}

/// The #2495 defect, pinned. `parker` in `bench/datasets/wine.csv` is 29
/// Parker scores spanning 65.0–94.4 plus 18 `NA`s. Before the fix the single
/// non-parsing token re-typed the whole column CATEGORICAL, every distinct
/// score became a factor level, and `encode(raw) as f64` handed back the
/// level INDEX — so a 65–94 measurement arrived downstream as 0…29 and
/// `is_finite()` stopped being an NA test.
#[test]
fn a_numeric_column_containing_na_can_never_infer_categorical() {
    let ds = encode_recordswith_inferred_schema(
        vec!["parker".to_string()],
        rows(&[&["94.4"], &["NA"], &["65.0"], &["88.0"], &["NA"]]),
    )
    .expect("encode a numeric column carrying NA");

    assert_eq!(
        ds.schema.columns[0].kind,
        ColumnKindTag::Continuous,
        "a column whose present cells are all numeric is numeric-with-missing, \
         never a factor over its own measurements"
    );
    assert!(
        ds.schema.columns[0].levels.is_empty(),
        "measurements must not be recorded as factor levels"
    );

    // The values survive as themselves, and the missing cells are NaN — the
    // representation callers already assume when they filter on is_finite().
    let col: Vec<f64> = ds.values.column(0).to_vec();
    assert_eq!(col[0], 94.4);
    assert_eq!(col[2], 65.0);
    assert_eq!(col[3], 88.0);
    assert!(col[1].is_nan() && col[4].is_nan(), "NA must encode as NaN");
    assert_eq!(
        col.iter().filter(|v| v.is_finite()).count(),
        3,
        "is_finite() must count exactly the present cells"
    );
}

/// The other half, and the reason the rule is about the COLUMN and not the
/// cell: `NA` is a real category label in the wild (Namibia's ISO code). In a
/// genuinely categorical column it must stay an ordinary level, not silently
/// become missing data.
#[test]
fn na_stays_a_level_in_a_genuinely_categorical_column() {
    let ds = encode_recordswith_inferred_schema(
        vec!["country".to_string()],
        rows(&[&["NA"], &["ZA"], &["BW"], &["NA"]]),
    )
    .expect("encode a categorical column whose labels include NA");

    assert_eq!(ds.schema.columns[0].kind, ColumnKindTag::Categorical);
    assert!(
        ds.schema.columns[0].levels.iter().any(|l| l == "NA"),
        "NA is a country here, not missingness: levels were {:?}",
        ds.schema.columns[0].levels
    );
    assert!(
        ds.values.column(0).iter().all(|v| v.is_finite()),
        "a categorical column carries level codes, never NaN"
    );
}

/// Binary columns take the same rule: 0/1 with holes stays binary, and the
/// hole is not a 0/1 violation.
#[test]
fn a_binary_column_containing_na_stays_binary_with_nan_holes() {
    let ds = encode_recordswith_inferred_schema(
        vec!["event".to_string()],
        rows(&[&["1"], &["NA"], &["0"], &["1"]]),
    )
    .expect("encode a binary column carrying NA");

    assert_eq!(ds.schema.columns[0].kind, ColumnKindTag::Binary);
    let col: Vec<f64> = ds.values.column(0).to_vec();
    assert_eq!((col[0], col[2], col[3]), (1.0, 0.0, 1.0));
    assert!(col[1].is_nan());
}

/// `NaN` and `inf` DO parse via `f64::from_str`, so they are not missing
/// markers — they hit the existing non-finite guard and fail loudly. That
/// distinction is the whole point: the silent class is the tokens that
/// neither parse as a number nor name a category.
#[test]
fn a_parsed_non_finite_literal_still_fails_loudly() {
    let err = encode_recordswith_inferred_schema(
        vec!["x".to_string()],
        rows(&[&["1.0"], &["inf"], &["2.0"]]),
    )
    .expect_err("a literal infinity is a data error, not a missing value");
    assert!(
        err.contains("non-finite"),
        "expected the non-finite guard, got: {err}"
    );
}

/// Selecting rows of an encoded table is the same as encoding just those
/// rows: kinds are re-inferred, and factor levels only the dropped rows
/// carried disappear with the codes renumbered in canonical order.
#[test]
fn select_rows_matches_encoding_the_kept_rows_alone() {
    let headers = || vec!["x".to_string(), "b".to_string(), "g".to_string(), "w".to_string()];
    let all = [
        ["0.5", "0", "g2", "1"],
        ["1.5", "2", "g10", "0"],
        ["2.5", "1", "g1", "1"],
        ["3.5", "NA", "g10", "0"],
        ["4.5", "1", "g10", "1"],
    ];
    let record = |r: &[&str; 4]| StringRecord::from(r.to_vec());
    let full = encode_recordswith_inferred_schema(headers(), all.iter().map(record).collect())
        .expect("encode full table");
    let keep = [0usize, 2, 4];
    let subset = encode_recordswith_inferred_schema(
        headers(),
        keep.iter().map(|&i| record(&all[i])).collect(),
    )
    .expect("encode kept rows");
    assert_eq!(full.column_kinds[1], ColumnKindTag::Continuous);
    assert_eq!(full.schema.columns[2].levels, vec!["g1", "g2", "g10"]);
    let selected = full.select_rows(&keep).expect("select rows");
    assert_eq!(selected.headers, subset.headers);
    assert_eq!(format!("{:?}", selected.schema), format!("{:?}", subset.schema));
    assert_eq!(selected.column_kinds, subset.column_kinds);
    assert_eq!(selected.values, subset.values);
    assert_eq!(selected.column_kinds[1], ColumnKindTag::Binary);
    assert_eq!(selected.schema.columns[2].levels, vec!["g1", "g2", "g10"]);
    let without_g1 = full.select_rows(&[0, 1, 4]).expect("select rows");
    assert_eq!(without_g1.schema.columns[2].levels, vec!["g2", "g10"]);
    assert_eq!(without_g1.values.column(2).to_vec(), vec![0.0, 1.0, 1.0]);
    assert!(full.select_rows(&[5]).is_err());
}

fn encode_single_arrow_array(array: ArrayRef) -> Result<EncodedDataset, DataError> {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "source",
        array.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![array]).expect("record batch");
    let batches: Vec<Result<RecordBatch, ArrowError>> = vec![Ok(batch)];
    let mut reader = RecordBatchIterator::new(batches, schema);
    encode_arrow_record_batch_reader_with_inferred_schema(
        &mut reader,
        vec!["normalized".to_string()],
    )
}

/// A missing categorical cell is NaN in the encoded table. It used to be
/// cast `NaN as usize == 0` by the row-id path, silently naming the row
/// after the column's first level; it must be refused, naming the row.
#[test]
fn present_cell_label_refuses_a_missing_or_invalid_cell() {
    let categorical = SchemaColumn {
        name: "id".to_string(),
        kind: ColumnKindTag::Categorical,
        levels: vec!["alice".to_string(), "bob".to_string()],
    };
    assert_eq!(categorical.present_cell_label(1.0, 0).expect("bob"), "bob");
    let err = categorical
        .present_cell_label(f64::NAN, 2)
        .expect_err("a missing id cell names no level");
    assert!(err.contains("column 'id'") && err.contains("row 3"), "{err}");
    for code in [-0.5, 0.5, 2.0] {
        let err = categorical
            .present_cell_label(code, 0)
            .expect_err("a fractional, negative or unseen code names no level");
        assert!(err.contains("invalid category code"), "{err}");
    }

    let binary = SchemaColumn {
        name: "flag".to_string(),
        kind: ColumnKindTag::Binary,
        levels: Vec::new(),
    };
    assert_eq!(binary.present_cell_label(0.0, 0).expect("zero"), "0");
    assert_eq!(binary.present_cell_label(1.0, 0).expect("one"), "1");
    // A missing binary cell used to render as "1".
    assert!(binary.present_cell_label(f64::NAN, 0).is_err());
    assert!(binary.present_cell_label(0.5, 0).is_err());

    let continuous = SchemaColumn {
        name: "x".to_string(),
        kind: ColumnKindTag::Continuous,
        levels: Vec::new(),
    };
    assert_eq!(continuous.present_cell_label(3.0, 0).expect("value"), "3.0");
    assert!(continuous.present_cell_label(f64::INFINITY, 0).is_err());
}

/// End to end: an Arrow categorical column with a null cell keeps that
/// cell as NaN, and its label is refused instead of becoming level 0.
#[test]
fn a_null_arrow_categorical_cell_has_no_label() {
    let array: ArrayRef = Arc::new(arrow::array::StringArray::from(vec![
        Some("alice"),
        None,
        Some("bob"),
    ]));
    let dataset = encode_single_arrow_array(array).expect("encode");
    let column = &dataset.schema.columns[0];
    assert_eq!(column.kind, ColumnKindTag::Categorical);
    assert!(dataset.values[[1, 0]].is_nan());
    let first = column
        .present_cell_label(dataset.values[[0, 0]], 0)
        .expect("present cell");
    assert_eq!(first, "alice");
    let err = column
        .present_cell_label(dataset.values[[1, 0]], 1)
        .expect_err("the null cell has no label");
    assert!(err.contains("row 2"), "{err}");
}

#[test]
fn a_requested_column_the_file_lacks_is_a_typed_formula_error() {
    // A projected load (the CLI's `gam fit data.csv "y ~ absent"`) folded
    // a missing name into `SchemaMismatch`, a data failure, while the same
    // name missing from a Python frame raised `ColumnNotFoundError`.
    let headers = vec!["y".to_string(), "x".to_string()];
    let requested = vec!["y".to_string(), "absent".to_string(), "gone".to_string()];
    let error = resolve_requested_columns(&headers, &requested).expect_err("missing column");
    match &error {
        DataError::ColumnNotFound { name, available, .. } => {
            assert_eq!(name, "absent");
            assert_eq!(available, &["x".to_string(), "y".to_string()]);
        }
        other => panic!("expected ColumnNotFound, got {other:?}"),
    }
    assert_eq!(error.error_category(), ErrorCategory::Formula);
}

#[test]
fn a_numeric_column_is_binary_only_when_every_cell_is_exactly_zero_or_one() {
    // gam-pyffi typed a NumPy column Binary within 1e-12 of {0, 1} while the
    // text and Arrow encoders required the codes exactly, so these numbers
    // trained a Binary column through gamfit and a Continuous one through `gam fit`.
    let near_codes = [0.0, 1.0e-13, 1.0];
    let codes = [0.0, 1.0, 1.0];
    assert!(is_binary_value(0.0) && is_binary_value(1.0));
    assert!(!is_binary_value(1.0 + 1.0e-13) && !is_binary_value(f64::NAN));
    assert_eq!(infer_numeric_column_kind(near_codes), ColumnKindTag::Continuous);
    assert_eq!(infer_numeric_column_kind(codes), ColumnKindTag::Binary);
    let as_text = |cells: &[f64]| -> Vec<StringRecord> {
        cells
            .iter()
            .map(|cell| StringRecord::from(vec![cell.to_string()]))
            .collect()
    };
    let text = encode_recordswith_inferred_schema(vec!["b".to_string()], as_text(&near_codes))
        .expect("text table with near codes");
    assert_eq!(text.column_kinds[0], ColumnKindTag::Continuous);
    let text = encode_recordswith_inferred_schema(vec!["b".to_string()], as_text(&codes))
        .expect("text table with codes");
    assert_eq!(text.column_kinds[0], ColumnKindTag::Binary);
}

#[test]
fn missing_cells_do_not_decide_whether_a_numeric_column_is_binary() {
    // A NumPy/pandas column crosses with NaN for missing cells; the text and
    // Arrow encoders skip missing cells, so the vector rule must too.
    assert_eq!(
        infer_numeric_column_kind([0.0, f64::NAN, 1.0]),
        ColumnKindTag::Binary
    );
    assert_eq!(
        infer_numeric_column_kind([f64::NAN, f64::NAN]),
        ColumnKindTag::Continuous
    );
    assert_eq!(
        infer_numeric_column_kind([0.0, f64::NAN, 2.0]),
        ColumnKindTag::Continuous
    );
}

#[test]
fn an_untyped_column_is_categorical_iff_it_holds_text() {
    let label = |row: usize| Ok(["1", "", "2.5", ""][row].to_string());
    let (schema, values) = encode_untyped_column(
        "g",
        &[
            UntypedCell::Number(1.0),
            UntypedCell::Text("a"),
            UntypedCell::Number(2.5),
            UntypedCell::Missing,
        ],
        label,
    )
    .expect("mixed text and numbers");
    assert_eq!(schema.kind, ColumnKindTag::Categorical);
    assert_eq!(schema.levels, vec!["1", "2.5", "a"]);
    assert_eq!(&values[..3], &[0.0, 2.0, 1.0]);
    assert!(values[3].is_nan());

    let (schema, values) = encode_untyped_column(
        "b",
        &[
            UntypedCell::Number(1.0),
            UntypedCell::Missing,
            UntypedCell::Number(0.0),
        ],
        |_| unreachable!("a numeric column labels nothing"),
    )
    .expect("numbers with a missing cell");
    assert_eq!(schema.kind, ColumnKindTag::Binary);
    assert_eq!(values[0], 1.0);
    assert!(values[1].is_nan());
}

#[test]
fn an_untyped_column_names_the_row_and_column_of_an_unsupported_value() {
    let error = encode_untyped_column(
        "when",
        &[
            UntypedCell::Number(1.0),
            UntypedCell::Unsupported("datetime.datetime"),
        ],
        |_| Ok(String::new()),
    )
    .expect_err("a datetime is neither a number nor text");
    assert!(matches!(error, DataError::InvalidValue { .. }));
    assert_eq!(
        error.to_string(),
        "unsupported value of type 'datetime.datetime' at row 2, column 'when'; \
         cells must be numbers, strings or missing"
    );

    let error = encode_untyped_column("g", &[UntypedCell::Text("a"), UntypedCell::Text("  ")], |_| {
        Ok(String::new())
    })
    .expect_err("a whitespace-only label is not a level");
    assert!(error.to_string().contains("row 2, column 'g'"), "{error}");
}

#[test]
fn categorical_codes_keep_used_levels_in_canonical_order() {
    let levels = ["10", "2", "unused", "b"].map(str::to_string);
    let (schema, values) =
        encode_categorical_codes("g", &[3, 0, -1, 1, 0], &levels).expect("valid codes");
    assert_eq!(
        schema.kind,
        ColumnKindTag::Categorical,
        "numeric-looking declared levels stay categorical"
    );
    assert_eq!(schema.levels, vec!["2", "10", "b"]);
    assert_eq!(values[0], 2.0);
    assert_eq!(values[1], 1.0);
    assert!(values[2].is_nan());
    assert_eq!(values[3], 0.0);

    let error = encode_categorical_codes("g", &[0, 4], &levels)
        .expect_err("a code past the declared levels");
    assert!(matches!(error, DataError::InvalidValue { .. }));
    assert!(error.to_string().contains("row 2, column 'g'"), "{error}");
}

#[test]
fn arrow_reader_decodes_string_view_columns() {
    // Polars exports its String dtype as Utf8View, plain and as dictionary values.
    use arrow::array::{DictionaryArray, StringViewArray, UInt32Array};
    use arrow::datatypes::UInt32Type;

    let plain = encode_single_arrow_array(Arc::new(StringViewArray::from(vec![
        Some("b"),
        None,
        Some("a"),
    ])))
    .expect("Utf8View column");
    assert_eq!(plain.schema.columns[0].kind, ColumnKindTag::Categorical);
    assert_eq!(plain.schema.columns[0].levels, vec!["a", "b"]);
    assert_eq!(plain.values[[0, 0]], 1.0);
    assert!(plain.values[[1, 0]].is_nan());

    let dictionary = DictionaryArray::<UInt32Type>::new(
        UInt32Array::from(vec![1, 0, 1]),
        Arc::new(StringViewArray::from(vec!["x", "y"])),
    );
    let dictionary =
        encode_single_arrow_array(Arc::new(dictionary)).expect("dictionary of Utf8View");
    assert_eq!(dictionary.schema.columns[0].levels, vec!["x", "y"]);
    assert_eq!(dictionary.values.column(0).to_vec(), vec![1.0, 0.0, 1.0]);
}

#[test]
fn arrow_reader_streams_typed_columns_in_supplied_order() {
    use arrow::array::{
        Array, BooleanArray, DictionaryArray, Float32Array, Int8Array, Int32Array, Int64Array,
        LargeStringArray, StringArray,
    };
    use arrow::datatypes::Int8Type;

    let string_dictionary_1: DictionaryArray<Int8Type> =
        vec!["beta", "alpha"].into_iter().collect();
    let string_dictionary_2: DictionaryArray<Int8Type> = vec!["beta"].into_iter().collect();
    let numeric_dictionary_1 = DictionaryArray::<Int8Type>::new(
        Int8Array::from(vec![0, 1]),
        Arc::new(Int64Array::from(vec![5, 7])),
    );
    let numeric_dictionary_2 = DictionaryArray::<Int8Type>::new(
        Int8Array::from(vec![0]),
        Arc::new(Int64Array::from(vec![5])),
    );

    let schema = Arc::new(Schema::new(vec![
        Field::new("source_float", arrow::datatypes::DataType::Float32, false),
        Field::new("source_integer", arrow::datatypes::DataType::Int32, false),
        Field::new("source_flag", arrow::datatypes::DataType::Boolean, false),
        Field::new("source_utf8", arrow::datatypes::DataType::Utf8, false),
        Field::new(
            "source_large_utf8",
            arrow::datatypes::DataType::LargeUtf8,
            false,
        ),
        Field::new(
            "source_dictionary_string",
            string_dictionary_1.data_type().clone(),
            false,
        ),
        Field::new(
            "source_dictionary_number",
            numeric_dictionary_1.data_type().clone(),
            false,
        ),
    ]));
    let batch_1 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Float32Array::from(vec![1.5, 2.5])) as ArrayRef,
            Arc::new(Int32Array::from(vec![0, 1])),
            Arc::new(BooleanArray::from(vec![true, false])),
            Arc::new(StringArray::from(vec!["item10", "item2"])),
            Arc::new(LargeStringArray::from(vec!["z", "a"])),
            Arc::new(string_dictionary_1),
            Arc::new(numeric_dictionary_1),
        ],
    )
    .expect("first record batch");
    let batch_2 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Float32Array::from(vec![-4.0])) as ArrayRef,
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(BooleanArray::from(vec![true])),
            Arc::new(StringArray::from(vec!["item1"])),
            Arc::new(LargeStringArray::from(vec!["z"])),
            Arc::new(string_dictionary_2),
            Arc::new(numeric_dictionary_2),
        ],
    )
    .expect("second record batch");
    let batches: Vec<Result<RecordBatch, ArrowError>> = vec![Ok(batch_1), Ok(batch_2)];
    let mut reader = RecordBatchIterator::new(batches, schema);
    let headers = [
        "float",
        "integer",
        "flag",
        "utf8",
        "large_utf8",
        "dictionary_string",
        "dictionary_number",
    ]
    .map(str::to_string)
    .to_vec();

    let dataset =
        encode_arrow_record_batch_reader_with_inferred_schema(&mut reader, headers.clone())
            .expect("Arrow stream should encode");

    assert_eq!(dataset.headers, headers);
    assert_eq!(
        dataset.column_kinds,
        vec![
            ColumnKindTag::Continuous,
            ColumnKindTag::Binary,
            ColumnKindTag::Binary,
            ColumnKindTag::Categorical,
            ColumnKindTag::Categorical,
            ColumnKindTag::Categorical,
            ColumnKindTag::Continuous,
        ]
    );
    assert_eq!(
        dataset.values,
        ndarray::arr2(&[
            [1.5, 0.0, 1.0, 2.0, 1.0, 1.0, 5.0],
            [2.5, 1.0, 0.0, 1.0, 0.0, 0.0, 7.0],
            [-4.0, 1.0, 1.0, 0.0, 1.0, 1.0, 5.0],
        ])
    );
    assert_eq!(
        dataset.schema.columns[3].levels,
        vec!["item1", "item2", "item10"]
    );
    assert_eq!(dataset.schema.columns[4].levels, vec!["a", "z"]);
    assert_eq!(dataset.schema.columns[5].levels, vec!["alpha", "beta"]);
    assert!(
        dataset
            .schema
            .columns
            .iter()
            .zip(dataset.headers.iter())
            .all(|(column, header)| column.name == *header)
    );
}

#[test]
fn arrow_reader_rejects_empty_duplicate_and_mismatched_headers() {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "source",
        arrow::datatypes::DataType::Int32,
        false,
    )]));

    let mut empty_name_reader = RecordBatchIterator::new(
        Vec::<Result<RecordBatch, ArrowError>>::new(),
        schema.clone(),
    );
    let empty_name = encode_arrow_record_batch_reader_with_inferred_schema(
        &mut empty_name_reader,
        vec!["  ".to_string()],
    )
    .expect_err("blank header should fail");
    assert!(matches!(empty_name, DataError::EmptyInput { .. }));

    let mut duplicate_reader = RecordBatchIterator::new(
        Vec::<Result<RecordBatch, ArrowError>>::new(),
        Arc::new(Schema::new(vec![
            Field::new("a", arrow::datatypes::DataType::Int32, false),
            Field::new("b", arrow::datatypes::DataType::Int32, false),
        ])),
    );
    let duplicate = encode_arrow_record_batch_reader_with_inferred_schema(
        &mut duplicate_reader,
        vec!["x".to_string(), "x".to_string()],
    )
    .expect_err("duplicate header should fail");
    assert!(matches!(duplicate, DataError::SchemaMismatch { .. }));

    let mut mismatch_reader =
        RecordBatchIterator::new(Vec::<Result<RecordBatch, ArrowError>>::new(), schema);
    let mismatch = encode_arrow_record_batch_reader_with_inferred_schema(
        &mut mismatch_reader,
        vec!["x".to_string(), "y".to_string()],
    )
    .expect_err("header count mismatch should fail");
    assert!(matches!(mismatch, DataError::SchemaMismatch { .. }));
}

#[test]
fn arrow_reader_preserves_missing_cells_and_rejects_unsupported_types() {
    use arrow::array::{Date32Array, DictionaryArray, Float64Array, Int8Array, StringArray};
    use arrow::datatypes::Int8Type;

    let null_numeric =
        encode_single_arrow_array(Arc::new(Float64Array::from(vec![Some(1.0), None])))
            .expect("numeric null should remain representable until model projection");
    assert_eq!(null_numeric.values[[0, 0]], 1.0);
    assert!(null_numeric.values[[1, 0]].is_nan());

    let null_dictionary = DictionaryArray::<Int8Type>::new(
        Int8Array::from(vec![0, 1, 2]),
        Arc::new(StringArray::from(vec![Some("present"), Some(""), None])),
    );
    let logical_null = encode_single_arrow_array(Arc::new(null_dictionary))
        .expect("empty and null dictionary values should remain representable");
    assert_eq!(logical_null.schema.columns[0].levels, vec!["present"]);
    assert_eq!(logical_null.values[[0, 0]], 0.0);
    assert!(logical_null.values[[1, 0]].is_nan());
    assert!(logical_null.values[[2, 0]].is_nan());

    let nonfinite = encode_single_arrow_array(Arc::new(Float64Array::from(vec![
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ])))
    .expect("non-finite values should remain representable until model projection");
    let nonfinite_column = nonfinite.values.column(0);
    assert!(nonfinite_column[0].is_nan());
    assert_eq!(nonfinite_column[1], f64::INFINITY);
    assert_eq!(nonfinite_column[2], f64::NEG_INFINITY);
    assert_eq!(
        nonfinite.column_kinds,
        vec![ColumnKindTag::Continuous],
        "an all-missing typed numeric column is not vacuously binary"
    );

    let unsupported = encode_single_arrow_array(Arc::new(Date32Array::from(vec![1])))
        .expect_err("date column should fail");
    assert!(matches!(&unsupported, DataError::InvalidValue { .. }));
    assert!(
        unsupported
            .to_string()
            .contains("unsupported Arrow column type")
    );
}

#[test]
fn encode_records_rejects_empty_input() {
    let headers = vec!["x".to_string()];
    let schema = DataSchema {
        columns: vec![SchemaColumn {
            name: "x".to_string(),
            kind: ColumnKindTag::Continuous,
            levels: Vec::new(),
        }],
    };

    let err = encode_recordswith_inferred_schema(headers.clone(), Vec::new())
        .expect_err("empty inferred records should error");
    assert_eq!(err, "table data cannot be empty");

    let err =
        encode_recordswith_schema(headers, Vec::new(), &schema, UnseenCategoryPolicy::Error)
            .expect_err("empty schema-guided records should error");
    assert_eq!(err, "table data cannot be empty");
}

#[test]
fn encode_records_can_encode_unseen_named_categorical_column() {
    let schema = DataSchema {
        columns: vec![
            SchemaColumn {
                name: "g".to_string(),
                kind: ColumnKindTag::Categorical,
                levels: vec!["a".to_string(), "b".to_string()],
            },
            SchemaColumn {
                name: "x".to_string(),
                kind: ColumnKindTag::Categorical,
                levels: vec!["low".to_string(), "high".to_string()],
            },
        ],
    };
    let headers = vec!["g".to_string(), "x".to_string()];
    let records = vec![StringRecord::from(vec!["new-group", "low"])];
    let policy =
        UnseenCategoryPolicy::encode_unknown_for_columns(HashSet::from(["g".to_string()]));

    let ds =
        encode_recordswith_schema(headers, records, &schema, policy).expect("encoded dataset");

    assert_eq!(ds.values[[0, 0]], 2.0);
    assert_eq!(ds.values[[0, 1]], 0.0);
}

#[test]
fn interned_labels_take_canonical_order() {
    let mut interner = levels::LevelInterner::default();
    let codes: Vec<usize> =
        ["item10", "item2", "item1", "item2"].map(|label| interner.intern(label)).to_vec();
    assert_eq!(codes, vec![0, 1, 2, 1]);

    let (levels, ranks) = interner.into_canonical();

    assert_eq!(levels, vec!["item1", "item2", "item10"]);
    assert_eq!(ranks, vec![2.0, 1.0, 0.0]);
}

#[test]
fn complete_delimited_schema_encodes_projected_rows_directly() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("schema_direct.csv");
    std::fs::write(
        &path,
        "y,group,flag,unused\n1.5,b,0,first\n2.5,a,1,second\n",
    )
    .expect("write csv");
    let schema = DataSchema {
        columns: vec![
            SchemaColumn {
                name: "group".to_string(),
                kind: ColumnKindTag::Categorical,
                levels: vec!["a".to_string(), "b".to_string()],
            },
            SchemaColumn {
                name: "flag".to_string(),
                kind: ColumnKindTag::Binary,
                levels: Vec::new(),
            },
            SchemaColumn {
                name: "y".to_string(),
                kind: ColumnKindTag::Continuous,
                levels: Vec::new(),
            },
        ],
    };

    let loaded = load_datasetwith_schema_projected(
        &path,
        &schema,
        UnseenCategoryPolicy::Error,
        &["y".to_string(), "group".to_string(), "flag".to_string()],
    )
    .expect("schema-guided projected load");

    assert_eq!(loaded.headers, vec!["y", "group", "flag"]);
    assert_eq!(loaded.values.row(0).to_vec(), vec![1.5, 1.0, 0.0]);
    assert_eq!(loaded.values.row(1).to_vec(), vec![2.5, 0.0, 1.0]);
    assert_eq!(
        loaded.column_kinds,
        vec![
            ColumnKindTag::Continuous,
            ColumnKindTag::Categorical,
            ColumnKindTag::Binary,
        ]
    );
}

/// A prediction file's `NA` in a numeric column the model reads used to encode
/// as NaN and reach the design, whose refusal counted rows from 0 and named no
/// column. The typed-table projection refuses the same cell naming the row and
/// the column, and the delimited reader now gives that text.
#[test]
fn delimited_schema_load_refuses_a_missing_marker_in_a_read_numeric_column() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("schema_missing.csv");
    let schema = DataSchema {
        columns: vec![
            SchemaColumn {
                name: "x".to_string(),
                kind: ColumnKindTag::Continuous,
                levels: Vec::new(),
            },
            SchemaColumn {
                name: "flag".to_string(),
                kind: ColumnKindTag::Binary,
                levels: Vec::new(),
            },
        ],
    };
    let read = ["x".to_string(), "flag".to_string()];

    std::fs::write(&path, "x,flag,note\n0.5,1,first\nNA,0,second\n").expect("write csv");
    let continuous = String::from(
        load_datasetwith_schema_projected(&path, &schema, UnseenCategoryPolicy::Error, &read)
            .expect_err("a missing marker in a read continuous column is refused"),
    );
    assert!(
        continuous.contains("non-finite value at row 2, column 'x'"),
        "got: {continuous}"
    );

    std::fs::write(&path, "x,flag,note\n0.5,1,first\n1.5,NA,second\n").expect("write csv");
    let binary = String::from(
        load_datasetwith_schema_projected(&path, &schema, UnseenCategoryPolicy::Error, &read)
            .expect_err("a missing marker in a read binary column is refused"),
    );
    assert!(
        binary.contains("non-finite value at row 2, column 'flag'"),
        "got: {binary}"
    );

    std::fs::write(&path, "x,flag,note\n0.5,1,first\n1.5,0,NA\n").expect("write csv");
    let loaded =
        load_datasetwith_schema_projected(&path, &schema, UnseenCategoryPolicy::Error, &read)
            .expect("a marker in a column the model does not read is never parsed");
    assert_eq!(loaded.values.row(1).to_vec(), vec![1.5, 0.0]);
}

/// A factor has the same levels, in the same order, whichever format its rows
/// came in: a Parquet file used to keep the order its labels occurred in.
#[test]
fn a_parquet_factor_has_the_levels_of_the_same_csv_factor() {
    use arrow::array::{DictionaryArray, StringArray};
    use arrow::datatypes::Int8Type;
    use parquet::arrow::ArrowWriter;

    let labels = ["g10", "g2", "g1", "g2", "g10"];
    let dictionary: DictionaryArray<Int8Type> = labels.into_iter().collect();
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("plain", Arc::new(StringArray::from(labels.to_vec()))),
        ("dictionary", Arc::new(dictionary)),
    ];
    let batch = RecordBatch::try_from_iter(columns).expect("record batch");
    let dir = tempfile::tempdir().expect("tempdir");
    let parquet = dir.path().join("factor.parquet");
    let file = std::fs::File::create(&parquet).expect("create parquet");
    let mut writer =
        ArrowWriter::try_new(file, batch.schema(), None).expect("parquet writer");
    // Two row groups: the levels come together from both.
    writer.write(&batch.slice(0, 2)).expect("write batch");
    writer.flush().expect("end the first row group");
    writer.write(&batch.slice(2, 3)).expect("write batch");
    writer.close().expect("close writer");
    let csv = dir.path().join("factor.csv");
    let rows: String = labels.iter().map(|label| format!("{label},{label}\n")).collect();
    std::fs::write(&csv, format!("plain,dictionary\n{rows}")).expect("write csv");

    let parquet = load_dataset_projected(&parquet, &[]).expect("parquet");
    let csv = load_dataset_projected(&csv, &[]).expect("csv");

    for column in 0..2 {
        assert_eq!(parquet.schema.columns[column].levels, vec!["g1", "g2", "g10"]);
        assert_eq!(csv.schema.columns[column].levels, vec!["g1", "g2", "g10"]);
    }
    assert_eq!(parquet.values, csv.values);
    assert_eq!(parquet.values.column(0).to_vec(), vec![2.0, 1.0, 0.0, 1.0, 2.0]);
}

#[test]
fn numeric_valued_dictionary_column_classifies_and_decodes_as_numeric() {
    // Regression for #1162: pyarrow dictionary-encodes low-cardinality
    // *numeric* columns by default (e.g. `Dictionary(Int8, Int64)`).
    // Dictionary encoding is a storage detail, not a semantic type, so such
    // a column must stay numeric. Previously the loader matched ALL
    // `Dictionary(_, _)` as string/categorical, silently flipping numeric
    // features to categorical and rejecting valid numeric prediction files
    // with SchemaMismatch.
    use arrow::array::{Array, ArrayRef, DictionaryArray, Int8Array, Int64Array};
    use arrow::datatypes::Int8Type;
    use std::sync::Arc;

    // Logical column values: 5, 7, 5, 7, 5 (low-cardinality integers).
    let keys = Int8Array::from(vec![0i8, 1, 0, 1, 0]);
    let dict_values: ArrayRef = Arc::new(Int64Array::from(vec![5i64, 7]));
    let dict: DictionaryArray<Int8Type> = DictionaryArray::new(keys, dict_values);

    // End-to-end: write a real parquet file whose only column is the
    // dictionary-encoded numeric one, then load it both ways. This is the
    // exact repro from #1162 (pyarrow's default dictionary encoding of a
    // low-cardinality numeric column).
    use arrow::datatypes::{Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;

    let arrow_schema = Arc::new(Schema::new(vec![Field::new(
        "x",
        dict.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(dict.clone())])
        .expect("record batch with a dictionary numeric column");

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("dict_numeric.parquet");
    {
        let file = std::fs::File::create(&path).expect("create parquet");
        let mut writer =
            ArrowWriter::try_new(file, arrow_schema, None).expect("arrow parquet writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");
    }

    // Inferred load: the column must be Continuous (5 and 7 are not 0/1),
    // never Categorical.
    let inferred =
        load_dataset_projected(&path, &[]).expect("inferred parquet load");
    assert_eq!(inferred.column_kinds, vec![ColumnKindTag::Continuous]);
    assert_eq!(
        inferred.values.column(0).to_vec(),
        vec![5.0, 7.0, 5.0, 7.0, 5.0]
    );

    // Schema-driven load with the column declared Continuous (as it would be
    // after training on CSV / non-dictionary parquet) must NOT raise the
    // SchemaMismatch that #1162 reported on valid numeric data.
    let schema = DataSchema {
        columns: vec![SchemaColumn {
            name: "x".to_string(),
            kind: ColumnKindTag::Continuous,
            levels: Vec::new(),
        }],
    };
    let schema_loaded =
        load_datasetwith_schema_projected(&path, &schema, UnseenCategoryPolicy::Error, &[])
            .expect("dictionary-encoded numeric parquet must load against a Continuous schema");
    assert_eq!(schema_loaded.column_kinds, vec![ColumnKindTag::Continuous]);
    assert_eq!(
        schema_loaded.values.column(0).to_vec(),
        vec![5.0, 7.0, 5.0, 7.0, 5.0]
    );
}

#[test]
fn a_missing_categorical_parquet_cell_takes_the_unseen_code_or_is_refused() {
    use arrow::array::{Float64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;

    // Row 2's label is null. The inferred Parquet encoder stores it as NaN,
    // and the schema pass used to cast that NaN to code 0, so the row
    // silently took a training level instead of being refused.
    let arrow_schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Utf8, true),
        Field::new("x", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        arrow_schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![Some("b"), None, Some("a")])),
            Arc::new(Float64Array::from(vec![0.5, 1.5, 2.5])),
        ],
    )
    .expect("record batch with a null categorical cell");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("null_label.parquet");
    {
        let file = std::fs::File::create(&path).expect("create parquet");
        let mut writer =
            ArrowWriter::try_new(file, arrow_schema, None).expect("arrow parquet writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");
    }
    let schema = DataSchema {
        columns: vec![
            SchemaColumn {
                name: "g".to_string(),
                kind: ColumnKindTag::Categorical,
                levels: vec!["a".to_string(), "b".to_string()],
            },
            SchemaColumn {
                name: "x".to_string(),
                kind: ColumnKindTag::Continuous,
                levels: Vec::new(),
            },
        ],
    };

    let err = load_datasetwith_schema_projected(&path, &schema, UnseenCategoryPolicy::Error, &[])
        .expect_err("a missing label must not take a training level");
    let message = err.to_string();
    assert!(message.contains("row 2") && message.contains("'g'"), "{message}");

    let policy =
        UnseenCategoryPolicy::encode_unknown_for_columns(HashSet::from(["g".to_string()]));
    let loaded = load_datasetwith_schema_projected(&path, &schema, policy, &[])
        .expect("the random-effect policy gives the missing label the unknown-level code");
    assert_eq!(loaded.values.column(0).to_vec(), vec![1.0, 2.0, 0.0]);
    assert_eq!(loaded.values.column(1).to_vec(), vec![0.5, 1.5, 2.5]);
}

#[test]
fn projection_re_codes_labels_and_refuses_what_the_schema_cannot_hold() {
    let schema = DataSchema {
        columns: vec![
            SchemaColumn {
                name: "g".to_string(),
                kind: ColumnKindTag::Categorical,
                levels: vec!["a".to_string(), "b".to_string(), "c".to_string()],
            },
            SchemaColumn {
                name: "b".to_string(),
                kind: ColumnKindTag::Binary,
                levels: Vec::new(),
            },
        ],
    };
    let table = |g_levels: &[&str], g: &[f64], b: &[f64]| EncodedDataset {
        headers: vec!["g".to_string(), "b".to_string()],
        values: Array2::from_shape_fn((g.len(), 2), |(i, j)| {
            if j == 0 { g[i] } else { b[i] }
        }),
        schema: DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "g".to_string(),
                    kind: ColumnKindTag::Categorical,
                    levels: g_levels.iter().map(|level| level.to_string()).collect(),
                },
                SchemaColumn {
                    name: "b".to_string(),
                    kind: ColumnKindTag::Binary,
                    levels: Vec::new(),
                },
            ],
        },
        column_kinds: vec![ColumnKindTag::Categorical, ColumnKindTag::Binary],
    };
    let strict = UnseenCategoryPolicy::Error;

    let projected = project_encoded_to_schema(
        table(&["b", "c"], &[0.0, 1.0], &[1.0, 0.0]),
        &schema,
        &strict,
    )
    .expect("b and c are training levels");
    assert_eq!(projected.values.column(0).to_vec(), vec![1.0, 2.0]);
    assert_eq!(projected.values.column(1).to_vec(), vec![1.0, 0.0]);

    let missing = project_encoded_to_schema(
        table(&["b", "c"], &[0.0, 1.0], &[1.0, f64::NAN]),
        &schema,
        &strict,
    )
    .expect_err("the model consumes b, so its missing cell is refused");
    assert!(
        missing.to_string().contains("non-finite value at row 2, column 'b'"),
        "{missing}"
    );

    let unseen =
        project_encoded_to_schema(table(&["z"], &[0.0, 0.0], &[0.0, 1.0]), &schema, &strict)
            .expect_err("z is not a training level");
    assert!(unseen.to_string().contains("unseen level 'z'"), "{unseen}");
    let near_code = project_encoded_to_schema(
        table(&["a"], &[0.0, 0.0], &[0.0, 1.0e-13]),
        &schema,
        &strict,
    )
    .expect_err("1e-13 is not a binary code");
    assert!(
        near_code.to_string().contains("expected 0 or 1"),
        "{near_code}"
    );
    let invalid_code =
        project_encoded_to_schema(table(&["a"], &[0.0, 3.0], &[0.0, 1.0]), &schema, &strict)
            .expect_err("code 3 names no inferred level");
    assert!(
        invalid_code.to_string().contains("invalid encoded value 3"),
        "{invalid_code}"
    );
}

#[test]
fn projection_names_the_cell_it_refuses_with_a_typed_error_and_advice() {
    let schema = DataSchema {
        columns: vec![
            SchemaColumn {
                name: "g".to_string(),
                kind: ColumnKindTag::Categorical,
                levels: vec!["a".to_string(), "b".to_string()],
            },
            SchemaColumn {
                name: "x".to_string(),
                kind: ColumnKindTag::Continuous,
                levels: Vec::new(),
            },
        ],
    };
    let table = |g_levels: &[&str], g: &[f64], x: &[f64]| EncodedDataset {
        headers: vec!["g".to_string(), "x".to_string()],
        values: Array2::from_shape_fn((g.len(), 2), |(i, j)| {
            if j == 0 { g[i] } else { x[i] }
        }),
        schema: DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "g".to_string(),
                    kind: ColumnKindTag::Categorical,
                    levels: g_levels.iter().map(|level| level.to_string()).collect(),
                },
                SchemaColumn {
                    name: "x".to_string(),
                    kind: ColumnKindTag::Continuous,
                    levels: Vec::new(),
                },
            ],
        },
        column_kinds: vec![ColumnKindTag::Categorical, ColumnKindTag::Continuous],
    };
    let strict = UnseenCategoryPolicy::Error;

    let non_finite =
        project_encoded_to_schema(table(&["a"], &[0.0, 0.0], &[0.5, f64::NAN]), &schema, &strict)
            .expect_err("a NaN covariate is refused");
    assert!(
        matches!(
            &non_finite,
            DataError::InvalidCell { column, row: 2, problem: CellProblem::NonFinite, .. }
                if column == "x"
        ),
        "{non_finite:?}"
    );
    let advice = non_finite.advice().expect("a refused cell carries advice");
    assert!(advice.contains("'x'"), "{advice}");

    let unseen =
        project_encoded_to_schema(table(&["a", "z"], &[0.0, 1.0], &[0.5, 1.5]), &schema, &strict)
            .expect_err("z is not a training level");
    assert!(
        matches!(
            &unseen,
            DataError::InvalidCell {
                column,
                row: 2,
                problem: CellProblem::UnseenLevel { level, known_levels },
                ..
            } if column == "g" && level == "z" && known_levels == &["a", "b"]
        ),
        "{unseen:?}"
    );
    let message = unseen.to_string();
    assert!(
        message.contains("unseen level 'z'") && message.contains("'g'"),
        "{message}"
    );
    let advice = unseen.advice().expect("an unseen level carries advice");
    assert!(advice.contains("group(g)"), "{advice}");

    let missing =
        project_encoded_to_schema(table(&["a"], &[0.0, f64::NAN], &[0.5, 1.5]), &schema, &strict)
            .expect_err("a missing label is refused under the strict policy");
    assert!(
        matches!(
            &missing,
            DataError::InvalidCell { column, row: 2, problem: CellProblem::MissingLevel, .. }
                if column == "g"
        ),
        "{missing:?}"
    );
    assert!(missing.advice().is_some_and(|advice| advice.contains("'g'")));
}

#[test]
fn encode_records_keeps_unlisted_categorical_columns_strict() {
    let schema = DataSchema {
        columns: vec![
            SchemaColumn {
                name: "g".to_string(),
                kind: ColumnKindTag::Categorical,
                levels: vec!["a".to_string(), "b".to_string()],
            },
            SchemaColumn {
                name: "x".to_string(),
                kind: ColumnKindTag::Categorical,
                levels: vec!["low".to_string(), "high".to_string()],
            },
        ],
    };
    let headers = vec!["g".to_string(), "x".to_string()];
    let records = vec![StringRecord::from(vec!["a", "new-level"])];
    let policy =
        UnseenCategoryPolicy::encode_unknown_for_columns(HashSet::from(["g".to_string()]));

    let err = encode_recordswith_schema(headers, records, &schema, policy)
        .expect_err("ordinary categorical column should stay strict");

    assert!(err.contains("unseen level 'new-level' in categorical column 'x'"));
}

// -----------------------------------------------------------------------
// strip_categorical_sentinel
// -----------------------------------------------------------------------

#[test]
fn sentinel_strip_present_returns_rest_and_true() {
    let marked = format!("{}{}", CATEGORICAL_CELL_SENTINEL, "hello");
    let (rest, found) = strip_categorical_sentinel(&marked);
    assert_eq!(rest, "hello");
    assert!(found);
}

#[test]
fn sentinel_strip_absent_returns_original_and_false() {
    let (rest, found) = strip_categorical_sentinel("hello");
    assert_eq!(rest, "hello");
    assert!(!found);
}

#[test]
fn sentinel_strip_empty_string_returns_empty_and_false() {
    let (rest, found) = strip_categorical_sentinel("");
    assert_eq!(rest, "");
    assert!(!found);
}

#[test]
fn sentinel_strip_only_sentinel_returns_empty_and_true() {
    let marked = CATEGORICAL_CELL_SENTINEL.to_string();
    let (rest, found) = strip_categorical_sentinel(&marked);
    assert_eq!(rest, "");
    assert!(found);
}

// -----------------------------------------------------------------------
// EncodedDataset::feature_ranges
// -----------------------------------------------------------------------

#[test]
fn feature_ranges_two_columns() {
    let values = ndarray::arr2(&[[1.0_f64, 10.0], [3.0, 20.0], [2.0, 15.0]]);
    let ds = EncodedDataset {
        headers: vec!["a".to_string(), "b".to_string()],
        values,
        schema: DataSchema { columns: vec![] },
        column_kinds: vec![ColumnKindTag::Continuous, ColumnKindTag::Continuous],
    };
    let ranges = ds.feature_ranges();
    assert_eq!(ranges.len(), 2);
    assert_eq!(ranges[0], (1.0, 3.0));
    assert_eq!(ranges[1], (10.0, 20.0));
}

#[test]
fn feature_ranges_single_row_min_equals_max() {
    let values = ndarray::arr2(&[[5.0_f64, -3.0]]);
    let ds = EncodedDataset {
        headers: vec!["x".to_string(), "y".to_string()],
        values,
        schema: DataSchema { columns: vec![] },
        column_kinds: vec![ColumnKindTag::Continuous, ColumnKindTag::Continuous],
    };
    let ranges = ds.feature_ranges();
    assert_eq!(ranges[0], (5.0, 5.0));
    assert_eq!(ranges[1], (-3.0, -3.0));
}

#[test]
fn feature_ranges_all_nan_defaults_to_zero() {
    let values = ndarray::arr2(&[[f64::NAN], [f64::NAN]]);
    let ds = EncodedDataset {
        headers: vec!["x".to_string()],
        values,
        schema: DataSchema { columns: vec![] },
        column_kinds: vec![ColumnKindTag::Continuous],
    };
    let ranges = ds.feature_ranges();
    assert_eq!(ranges[0], (0.0, 0.0));
}

// -----------------------------------------------------------------------
// EncodedDataset::column_map
// -----------------------------------------------------------------------

#[test]
fn column_map_indexes_by_name() {
    let values = ndarray::arr2(&[[0.0_f64, 1.0], [2.0, 3.0]]);
    let ds = EncodedDataset {
        headers: vec!["alpha".to_string(), "beta".to_string()],
        values,
        schema: DataSchema { columns: vec![] },
        column_kinds: vec![ColumnKindTag::Continuous, ColumnKindTag::Continuous],
    };
    let map = ds.column_map();
    assert_eq!(map["alpha"], 0);
    assert_eq!(map["beta"], 1);
    assert_eq!(map.len(), 2);
}

// ── shared_prefix ─────────────────────────────────────────────────────────

#[test]
fn shared_prefix_identical_strings() {
    assert_eq!(shared_prefix("hello", "hello"), 5);
}

#[test]
fn shared_prefix_no_common_prefix() {
    assert_eq!(shared_prefix("abc", "xyz"), 0);
}

#[test]
fn shared_prefix_partial_match() {
    assert_eq!(shared_prefix("foobar", "foobaz"), 5);
}

#[test]
fn shared_prefix_one_empty() {
    assert_eq!(shared_prefix("", "hello"), 0);
    assert_eq!(shared_prefix("hello", ""), 0);
}

#[test]
fn shared_prefix_both_empty() {
    assert_eq!(shared_prefix("", ""), 0);
}

#[test]
fn shared_prefix_shorter_string_is_prefix() {
    assert_eq!(shared_prefix("foo", "foobar"), 3);
}

// ── detect_format ─────────────────────────────────────────────────────────

#[test]
fn detect_format_csv() {
    let path = Path::new("data.csv");
    assert_eq!(detect_format(path).unwrap(), DataFormat::Delimited(b','));
}

#[test]
fn detect_format_tsv() {
    assert_eq!(
        detect_format(Path::new("data.tsv")).unwrap(),
        DataFormat::Delimited(b'\t')
    );
    assert_eq!(
        detect_format(Path::new("data.txt")).unwrap(),
        DataFormat::Delimited(b'\t')
    );
    assert_eq!(
        detect_format(Path::new("data.tab")).unwrap(),
        DataFormat::Delimited(b'\t')
    );
}

#[test]
fn detect_format_parquet() {
    assert_eq!(
        detect_format(Path::new("data.parquet")).unwrap(),
        DataFormat::Parquet
    );
    assert_eq!(
        detect_format(Path::new("data.pq")).unwrap(),
        DataFormat::Parquet
    );
    assert_eq!(
        detect_format(Path::new("data.pqt")).unwrap(),
        DataFormat::Parquet
    );
}

#[test]
fn detect_format_uppercase_extension() {
    assert_eq!(
        detect_format(Path::new("data.CSV")).unwrap(),
        DataFormat::Delimited(b',')
    );
}

#[test]
fn detect_format_unknown_extension_is_error() {
    let err = detect_format(Path::new("data.json")).unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        msg.contains("json") || msg.contains("unsupported"),
        "error should mention extension, got: {msg}"
    );
}

// ── strip_categorical_sentinel ────────────────────────────────────────────

#[test]
fn strip_categorical_sentinel_marked_cell() {
    // Sentinel is a single NUL character prefix
    let marked = "\u{0}hello";
    let (text, found) = strip_categorical_sentinel(marked);
    assert!(found);
    assert_eq!(text, "hello");
}

#[test]
fn strip_categorical_sentinel_unmarked_cell() {
    let (text, found) = strip_categorical_sentinel("plain");
    assert!(!found);
    assert_eq!(text, "plain");
}

#[test]
fn strip_categorical_sentinel_empty_string() {
    let (text, found) = strip_categorical_sentinel("");
    assert!(!found);
    assert_eq!(text, "");
}

#[test]
fn strip_categorical_sentinel_only_sentinel() {
    let s = "\u{0}";
    let (text, found) = strip_categorical_sentinel(s);
    assert!(found);
    assert_eq!(text, "");
}

// ── projected_headers ─────────────────────────────────────────────────────

#[test]
fn projected_headers_selects_by_index() {
    let all = vec![
        "a".to_string(),
        "b".to_string(),
        "c".to_string(),
        "d".to_string(),
    ];
    let selected = projected_headers(&all, &[1, 3]);
    assert_eq!(selected, vec!["b".to_string(), "d".to_string()]);
}

#[test]
fn projected_headers_empty_selection() {
    let all = vec!["x".to_string(), "y".to_string()];
    let selected = projected_headers(&all, &[]);
    assert!(selected.is_empty());
}

#[test]
fn projected_headers_all_indices() {
    let all = vec!["p".to_string(), "q".to_string()];
    let selected = projected_headers(&all, &[0, 1]);
    assert_eq!(selected, all);
}

#[test]
fn canonical_level_bits_collapses_signed_zero() {
    // The whole point of the helper: +0.0 and -0.0 name the same real
    // number (IEEE-754: 0.0 == -0.0) and MUST map to the same key, even
    // though their raw bit patterns differ (#2145 / #2146).
    let pos = 0.0_f64;
    let neg = -0.0_f64;
    assert_ne!(
        pos.to_bits(),
        neg.to_bits(),
        "precondition: raw bits differ"
    );
    assert_eq!(pos, neg, "precondition: numerically equal");
    assert_eq!(canonical_level_bits(pos), canonical_level_bits(neg));
    assert_eq!(canonical_level_bits(neg), 0.0_f64.to_bits());
    // -0.0 reached via ordinary arithmetic is handled the same way.
    assert_eq!(canonical_level_bits(-1.0 * 0.0), 0.0_f64.to_bits());
    assert_eq!(canonical_level_bits(0.0 - 0.0), 0.0_f64.to_bits());
}

#[test]
fn canonical_level_bits_is_bit_stable_on_ordinary_values() {
    // Every ordinary finite value keeps its raw key — the helper must not
    // perturb the identity of any genuine level.
    for &v in &[
        1.0_f64,
        -1.0,
        2.5,
        -3.75,
        1e300,
        -1e-300,
        f64::MIN,
        f64::MAX,
    ] {
        assert_eq!(canonical_level_bits(v), v.to_bits(), "value {v}");
    }
    // Distinct real values keep distinct keys.
    assert_ne!(canonical_level_bits(1.0), canonical_level_bits(2.0));
    assert_ne!(canonical_level_bits(0.0), canonical_level_bits(1.0));
    // Signed infinities are distinct (they are distinct real limits).
    assert_ne!(
        canonical_level_bits(f64::INFINITY),
        canonical_level_bits(f64::NEG_INFINITY)
    );
}

#[test]
fn canonical_level_bits_collapses_nan_payloads() {
    // Every NaN encoding denotes "not a number"; they collapse to one key.
    let a = f64::NAN;
    let b = f64::from_bits(0x7ff8_0000_0000_0001); // a different NaN payload
    let c = -f64::NAN; // sign-bit-set NaN
    assert!(a.is_nan() && b.is_nan() && c.is_nan());
    assert_eq!(canonical_level_bits(a), canonical_level_bits(b));
    assert_eq!(canonical_level_bits(a), canonical_level_bits(c));
}

#[test]
fn canonical_level_bits_is_idempotent() {
    // Re-canonicalizing an already-canonical key is a no-op — the property
    // the frozen-level resolution paths rely on.
    for &v in &[0.0_f64, -0.0, 1.0, -2.0, f64::NAN] {
        let once = canonical_level_bits(v);
        let twice = canonical_level_bits(f64::from_bits(once));
        assert_eq!(once, twice, "value {v}");
    }
}
#[test]
fn fit_boundary_reports_each_degenerate_column_by_name() {
    let cases = [
        (
            vec![0.0, f64::NAN, 1.0],
            "has non-finite value NaN at row 2",
        ),
        (
            vec![0.0, f64::INFINITY, 1.0],
            "has non-finite value inf at row 2",
        ),
        (
            vec![0.0, f64::NEG_INFINITY, 1.0],
            "has non-finite value -inf at row 2",
        ),
        (
            vec![f64::NAN, 2.0, f64::NAN],
            "has only one non-missing value",
        ),
        (
            vec![f64::NAN, f64::INFINITY, f64::NAN],
            "has no finite values (every value is NaN or infinite)",
        ),
    ];
    for (values, expected) in cases {
        let dataset = EncodedDataset {
            headers: vec!["temperature".to_string()],
            values: Array2::from_shape_vec((3, 1), values).unwrap(),
            schema: DataSchema {
                columns: vec![SchemaColumn {
                    name: "temperature".to_string(),
                    kind: ColumnKindTag::Continuous,
                    levels: Vec::new(),
                }],
            },
            column_kinds: vec![ColumnKindTag::Continuous],
        };
        let consumed = std::collections::BTreeSet::from(["temperature".to_string()]);
        let error = dataset.validate_fit_boundary(&consumed).unwrap_err();
        assert!(matches!(error, DataError::DegenerateColumn { .. }));
        assert_eq!(
            error.to_string(),
            format!("column 'temperature' {expected}")
        );
    }
}

#[test]
fn fit_boundary_rejects_empty_duplicate_and_one_level_factor() {
    let cases = [
        EncodedDataset {
            headers: vec!["x".into()],
            values: Array2::zeros((0, 1)),
            schema: DataSchema {
                columns: vec![SchemaColumn {
                    name: "x".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                }],
            },
            column_kinds: vec![ColumnKindTag::Continuous],
        },
        EncodedDataset {
            headers: vec!["x".into(), "x".into()],
            values: Array2::from_shape_vec((2, 2), vec![0.0, 1.0, 1.0, 0.0]).unwrap(),
            schema: DataSchema { columns: vec![] },
            column_kinds: vec![ColumnKindTag::Continuous; 2],
        },
        EncodedDataset {
            headers: vec!["group".into()],
            values: Array2::zeros((2, 1)),
            schema: DataSchema {
                columns: vec![SchemaColumn {
                    name: "group".into(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["only".into()],
                }],
            },
            column_kinds: vec![ColumnKindTag::Categorical],
        },
    ];
    let expected = [
        "column '<table>' has no observations",
        "column 'x' has a duplicate name",
        "column 'group' is a factor with fewer than two levels",
    ];
    let consumed = std::collections::BTreeSet::from(["x".to_string(), "group".to_string()]);
    for (dataset, expected) in cases.into_iter().zip(expected) {
        assert_eq!(
            dataset.validate_fit_boundary(&consumed).unwrap_err().to_string(),
            expected
        );
    }
}

#[test]
fn fit_boundary_checks_only_the_columns_the_fit_reads() {
    // `unused` is all missing and `label` is a one-level factor, but no term
    // reads either, so they cannot block the fit. A NaN in the consumed `x`
    // is still refused by name.
    let dataset = |x: [f64; 3]| EncodedDataset {
        headers: vec!["x".into(), "unused".into(), "label".into()],
        values: Array2::from_shape_vec(
            (3, 3),
            vec![x[0], f64::NAN, 0.0, x[1], f64::NAN, 0.0, x[2], f64::NAN, 0.0],
        )
        .unwrap(),
        schema: DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "x".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "unused".into(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                },
                SchemaColumn {
                    name: "label".into(),
                    kind: ColumnKindTag::Categorical,
                    levels: vec!["only".into()],
                },
            ],
        },
        column_kinds: vec![
            ColumnKindTag::Continuous,
            ColumnKindTag::Continuous,
            ColumnKindTag::Categorical,
        ],
    };
    let consumed = std::collections::BTreeSet::from(["x".to_string()]);
    assert!(dataset([0.5, 1.0, 1.5]).validate_fit_boundary(&consumed).is_ok());
    assert_eq!(
        dataset([0.5, f64::NAN, 1.5])
            .validate_fit_boundary(&consumed)
            .unwrap_err()
            .to_string(),
        "column 'x' has non-finite value NaN at row 2"
    );
}

#[test]
fn load_column_text_returns_the_written_id_not_a_numeric_rerendering() {
    // A pass-through ID column must come back as the text the user wrote:
    // the numeric loader turns `00123` into 123, rounds an int64 key above
    // 2^53 onto its neighbour, and has no value for `NA`.
    let dir = tempfile::tempdir().expect("tempdir");
    let csv_path = dir.path().join("ids.csv");
    std::fs::write(
        &csv_path,
        "id,x\n00123,1\n 9007199254740993 ,2\nNA,3\n1.10,4\n",
    )
    .expect("write csv");
    assert_eq!(
        load_column_text(&csv_path, "id").expect("csv id column"),
        vec!["00123", "9007199254740993", "NA", "1.10"]
    );
    assert!(load_column_text(&csv_path, "absent").is_err());

    let tsv_path = dir.path().join("ids.tsv");
    std::fs::write(&tsv_path, "x\tid\n1\t007\n2\tb\n").expect("write tsv");
    assert_eq!(
        load_column_text(&tsv_path, "id").expect("tsv id column"),
        vec!["007", "b"]
    );

    use arrow::array::{Float64Array, Int64Array, StringArray};
    use arrow::datatypes::DataType;
    use parquet::arrow::ArrowWriter;
    let arrow_schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, true),
        Field::new("score", DataType::Float64, true),
        Field::new("label", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        arrow_schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![
                Some(9_007_199_254_740_993),
                Some(-7),
                None,
            ])),
            Arc::new(Float64Array::from(vec![Some(17.0), Some(0.1), None])),
            Arc::new(StringArray::from(vec![Some("007"), None, Some("b")])),
        ],
    )
    .expect("record batch of id columns");
    let parquet_path = dir.path().join("ids.parquet");
    {
        let file = std::fs::File::create(&parquet_path).expect("create parquet");
        let mut writer =
            ArrowWriter::try_new(file, arrow_schema, None).expect("arrow parquet writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");
    }
    assert_eq!(
        load_column_text(&parquet_path, "key").expect("int64 id column"),
        vec!["9007199254740993", "-7", ""]
    );
    assert_eq!(
        load_column_text(&parquet_path, "score").expect("float64 id column"),
        vec!["17", "0.1", ""]
    );
    assert_eq!(
        load_column_text(&parquet_path, "label").expect("utf8 id column"),
        vec!["007", "", "b"]
    );
}

/// Runs `read` with one worker, so that a file of a few megabytes spans blocks.
fn on_one_worker<R: Send>(read: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("one-worker pool")
        .install(read)
}

/// The kind of a column does not depend on which cells the first block holds:
/// text in the last row makes a factor of every cell, as it was written, and
/// numbers after a block of missing markers make a numeric column.
#[test]
fn a_column_kind_follows_from_every_row_of_a_long_file() {
    let rows = 400_000;
    let mut text = String::from("late,sparse,x\n");
    for row in 0..rows {
        let late = if row + 1 == rows { "b" } else { "01" };
        let sparse = if row + 1 == rows { "2.5" } else { "NA" };
        text.push_str(&format!("{late},{sparse},{row}\n"));
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("long.csv");
    std::fs::write(&path, text).expect("write csv");

    let table = on_one_worker(|| load_dataset_projected(&path, &[])).expect("load");

    assert_eq!(table.values.nrows(), rows);
    assert_eq!(table.schema.columns[0].levels, vec!["01", "b"]);
    assert_eq!(table.values[[0, 0]], 0.0);
    assert_eq!(table.values[[rows - 1, 0]], 1.0);
    assert_eq!(table.column_kinds[1], ColumnKindTag::Continuous);
    assert!(table.values[[0, 1]].is_nan());
    assert_eq!(table.values[[rows - 1, 1]], 2.5);
    assert!(table.values.column(2).iter().enumerate().all(|(row, &x)| x == row as f64));

    let threaded = load_dataset_projected(&path, &[]).expect("load on the process pool");
    assert_eq!(threaded.values.column(0), table.values.column(0));
    assert_eq!(threaded.values.column(2), table.values.column(2));
}

/// A refused cell is named by its row in the file, however far in it is.
#[test]
fn a_refused_cell_is_named_by_its_row_in_a_long_file() {
    let rows = 300_000;
    let mut text = String::from("x,y\n");
    for row in 0..rows {
        text.push_str(&format!("{row},0.5\n"));
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("bad.csv");
    for (last, problem) in [
        ("7,inf\n", format!("non-finite value at row {}, column 'y'", rows + 1)),
        ("7,\n", format!("empty field at row {}, column 'y'", rows + 1)),
        ("7\n", format!("row width mismatch at row {}: got 1 fields, expected 2", rows + 1)),
    ] {
        std::fs::write(&path, format!("{text}{last}")).expect("write csv");
        let error = load_dataset_projected(&path, &[]).expect_err("the last row is refused");
        assert!(error.to_string().contains(&problem), "{error}");
    }
}

/// A number among labels is a label, from records as from a file.
#[test]
fn a_number_in_a_factor_is_a_level() {
    let table = encode_recordswith_inferred_schema(
        vec!["g".to_string()],
        rows(&[&["b"], &["10"], &["NA"], &["b"]]),
    )
    .expect("encode");
    assert_eq!(table.schema.columns[0].levels, vec!["10", "NA", "b"]);
    assert_eq!(table.values.column(0).to_vec(), vec![2.0, 0.0, 1.0, 2.0]);
}

/// `rows` rows of an identifier, a factor and a number, as text and as Parquet. The factor is `b`,
/// except for `a` in the fourth row and `last` in the last one.
fn long_files(dir: &Path, rows: usize, last: &str) -> [std::path::PathBuf; 2] {
    use arrow::array::{Float64Array, StringArray};
    use arrow::datatypes::DataType;
    use parquet::arrow::ArrowWriter;
    let id = (0..rows).map(|row| format!("{row:07}")).collect::<Vec<_>>();
    let level = (0..rows)
        .map(|row| if row == 3 { "a" } else if row + 1 == rows { last } else { "b" })
        .collect::<Vec<_>>();
    let x = (0..rows).map(|row| 0.5 * row as f64).collect::<Vec<_>>();

    let mut text = String::from("id,g,x\n");
    for row in 0..rows {
        text.push_str(&format!("{},{},{}\n", id[row], level[row], x[row]));
    }
    let paths = [dir.join(format!("{last}.csv")), dir.join(format!("{last}.parquet"))];
    std::fs::write(&paths[0], text).expect("write csv");

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("g", DataType::Utf8, false),
        Field::new("x", DataType::Float64, false),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(id)),
        Arc::new(StringArray::from(level)),
        Arc::new(Float64Array::from(x)),
    ];
    let batch = RecordBatch::try_new(schema.clone(), columns).expect("record batch");
    let file = std::fs::File::create(&paths[1]).expect("create parquet");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("parquet writer");
    writer.write(&batch).expect("write batch");
    writer.close().expect("close writer");
    paths
}

/// A file visited in blocks gives the rows, the codes and the identifiers of the whole file. A level
/// that only the first block holds keeps the schema's codes in every other block, a refused cell in a
/// later block is named by its row in the file, and an error of the visitor ends the reading.
#[test]
fn a_file_visited_in_blocks_is_the_whole_file() {
    let rows = 200_000;
    let dir = tempfile::tempdir().expect("tempdir");
    let schema = DataSchema {
        columns: vec![
            SchemaColumn {
                name: "g".to_string(),
                kind: ColumnKindTag::Categorical,
                levels: ["a", "b", "c"].map(str::to_string).to_vec(),
            },
            SchemaColumn {
                name: "x".to_string(),
                kind: ColumnKindTag::Continuous,
                levels: Vec::new(),
            },
        ],
    };
    let columns = ["x", "g"].map(str::to_string);
    let policy = || UnseenCategoryPolicy::Error;
    for path in long_files(dir.path(), rows, "c") {
        let mut sizes = Vec::new();
        let mut values = Vec::new();
        let mut ids = Vec::new();
        on_one_worker(|| {
            visit_table_blocks(&path, &schema, policy(), &columns, Some("id"), |table, cells| {
                assert_eq!(table.headers, ["g", "x"]);
                assert_eq!(table.schema.columns[0].levels, schema.columns[0].levels);
                sizes.push(table.values.nrows());
                values.extend(table.values);
                ids.extend(cells);
                Ok::<(), DataError>(())
            })
        })
        .expect("visit every row");
        assert!(sizes.len() > 1, "{} is one block", path.display());
        let whole = load_datasetwith_schema_projected(&path, &schema, policy(), &columns)
            .expect("load the whole file");
        assert_eq!(whole.values.nrows(), rows);
        assert!(values.iter().eq(whole.values.iter()), "{}", path.display());
        assert_eq!(ids, load_column_text(&path, "id").expect("identifiers"));

        // A model without covariates reads no column, and still one prediction per row.
        let mut counted = 0;
        visit_table_blocks(&path, &schema, policy(), &[], None, |table, cells| {
            assert_eq!((table.values.ncols(), cells.len()), (0, 0));
            counted += table.values.nrows();
            Ok::<(), DataError>(())
        })
        .expect("visit without columns");
        assert_eq!(counted, rows);

        let mut visits = 0;
        let stopped = on_one_worker(|| {
            visit_table_blocks(&path, &schema, policy(), &columns, None, |_, _| {
                visits += 1;
                Err(DataError::EmptyInput {
                    reason: "enough".to_string(),
                })
            })
        })
        .expect_err("the visitor's error");
        assert!(stopped.to_string().contains("enough"), "{stopped}");
        assert_eq!(visits, 1);

        let absent = ["id".to_string()];
        let error = visit_table_blocks(&path, &schema, policy(), &absent, None, |_, _| {
            Ok::<(), DataError>(())
        })
        .expect_err("a column without a kind");
        assert!(error.to_string().contains("no column 'id'"), "{error}");
    }
    for path in long_files(dir.path(), rows, "z") {
        let mut seen = 0;
        let error = on_one_worker(|| {
            visit_table_blocks(&path, &schema, policy(), &columns, None, |table, _| {
                seen += table.values.nrows();
                Ok::<(), DataError>(())
            })
        })
        .expect_err("a level the model never saw");
        assert!(seen > 0, "the refused row has to be in a later block");
        assert!(error.to_string().contains(&format!("row {rows}")), "{error}");
    }
}
