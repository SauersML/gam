#![cfg(test)]

use super::*;
use crate::load::{DataFormat, detect_format, resolve_requested_columns};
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

fn column(name: &str, kind: ColumnKindTag, levels: &[&str]) -> SchemaColumn {
    SchemaColumn {
        name: name.to_string(),
        kind,
        levels: levels.iter().map(|level| level.to_string()).collect(),
    }
}

/// The encoded table of `columns`, `values` row by row.
fn table(columns: Vec<SchemaColumn>, values: &[f64]) -> EncodedDataset {
    let width = columns.len();
    EncodedDataset {
        headers: columns.iter().map(|column| column.name.clone()).collect(),
        values: Array2::from_shape_vec((values.len() / width, width), values.to_vec())
            .expect("whole rows"),
        column_kinds: columns.iter().map(|column| column.kind).collect(),
        schema: DataSchema { columns },
    }
}

fn write_parquet(path: &Path, batch: &RecordBatch) {
    let file = std::fs::File::create(path).expect("create parquet");
    let mut writer = parquet::arrow::ArrowWriter::try_new(file, batch.schema(), None)
        .expect("arrow parquet writer");
    writer.write(batch).expect("write batch");
    writer.close().expect("close writer");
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

/// One `NA` among measurements must not make a factor of them, or a score of 94.4 reaches the
/// fit as its level's index (#2495).
#[test]
fn a_numeric_column_containing_na_can_never_infer_categorical() {
    let ds = encode_recordswith_inferred_schema(
        vec!["parker".to_string()],
        rows(&[&["94.4"], &["NA"], &["65.0"], &["88.0"], &["NA"]]),
    )
    .expect("encode a numeric column carrying NA");

    assert_eq!(ds.schema.columns[0].kind, ColumnKindTag::Continuous);
    assert!(ds.schema.columns[0].levels.is_empty());
    let col: Vec<f64> = ds.values.column(0).to_vec();
    assert_eq!(col[0], 94.4);
    assert_eq!(col[2], 65.0);
    assert_eq!(col[3], 88.0);
    assert!(col[1].is_nan() && col[4].is_nan(), "NA must encode as NaN");
}

/// In a column of labels `NA` is a label: Namibia, for one.
#[test]
fn na_stays_a_level_in_a_genuinely_categorical_column() {
    let ds = encode_recordswith_inferred_schema(
        vec!["country".to_string()],
        rows(&[&["NA"], &["ZA"], &["BW"], &["NA"]]),
    )
    .expect("encode a categorical column whose labels include NA");

    assert_eq!(ds.schema.columns[0].kind, ColumnKindTag::Categorical);
    assert_eq!(ds.schema.columns[0].levels, vec!["BW", "NA", "ZA"]);
    assert_eq!(ds.values.column(0).to_vec(), vec![1.0, 2.0, 0.0, 1.0]);
}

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

/// `inf` is a number and so no marker of a missing cell.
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

/// Kinds are inferred again from the kept rows, and levels that only dropped rows had go.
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
    encode_arrow_table(&mut reader, vec!["normalized".to_string()], &HashSet::new())
}

/// A missing or impossible code names no level; the refusal names the row and the column.
#[test]
fn present_cell_label_refuses_a_missing_or_invalid_cell() {
    let categorical = column("id", ColumnKindTag::Categorical, &["alice", "bob"]);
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

    let binary = column("flag", ColumnKindTag::Binary, &[]);
    assert_eq!(binary.present_cell_label(0.0, 0).expect("zero"), "0");
    assert_eq!(binary.present_cell_label(1.0, 0).expect("one"), "1");
    assert!(binary.present_cell_label(f64::NAN, 0).is_err());
    assert!(binary.present_cell_label(0.5, 0).is_err());

    let continuous = column("x", ColumnKindTag::Continuous, &[]);
    assert_eq!(continuous.present_cell_label(3.0, 0).expect("value"), "3.0");
    assert!(continuous.present_cell_label(f64::INFINITY, 0).is_err());
}

#[test]
fn a_requested_column_the_file_lacks_is_a_typed_formula_error() {
    let headers = vec!["y".to_string(), "x".to_string()];
    let requested = vec!["y".to_string(), "absent".to_string(), "gone".to_string()];
    let error = resolve_requested_columns(&headers, &requested).expect_err("missing column");
    match &error {
        DataError::ColumnNotFound { name, available, .. } => {
            assert_eq!(name, "absent");
            assert_eq!(available, &headers);
        }
        other => panic!("expected ColumnNotFound, got {other:?}"),
    }
    assert_eq!(error.error_category(), ErrorCategory::Formula);
}

#[test]
fn a_numeric_column_is_binary_only_when_every_cell_is_exactly_zero_or_one() {
    // Frames, text and Arrow must agree, or the same numbers train two different models.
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
fn a_table_of_numbers_is_the_table_its_text_makes() {
    let headers = ["x", "code", "gap"];
    let numbers = [[0.1, 0.0, 1.0], [-2.5e-300, 1.0, f64::NAN], [1.0 / 3.0, 1.0, 0.0]];
    let table = EncodedDataset::from_rows(headers, numbers);
    let text = encode_recordswith_inferred_schema(
        headers.map(String::from).to_vec(),
        numbers
            .iter()
            .map(|row| row.map(|cell| if cell.is_nan() { "NA".to_string() } else { cell.to_string() }))
            .map(|row| StringRecord::from(row.to_vec()))
            .collect(),
    )
    .expect("a table of numbers");
    assert_eq!(table.headers, text.headers);
    assert_eq!(table.column_kinds, text.column_kinds);
    assert_eq!(table.values.mapv(f64::to_bits), text.values.mapv(f64::to_bits));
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
    use arrow::datatypes::{DataType, Int8Type};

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
        Field::new("a", DataType::Float32, false),
        Field::new("b", DataType::Int32, false),
        Field::new("c", DataType::Boolean, false),
        Field::new("d", DataType::Utf8, false),
        Field::new("e", DataType::LargeUtf8, false),
        Field::new("f", string_dictionary_1.data_type().clone(), false),
        Field::new("g", numeric_dictionary_1.data_type().clone(), false),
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

    let dataset = encode_arrow_table(&mut reader, headers.clone(), &HashSet::new())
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
    assert!(dataset.schema.columns.iter().map(|column| &column.name).eq(&headers));
}

#[test]
fn arrow_reader_rejects_duplicate_and_mismatched_headers() {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "source",
        arrow::datatypes::DataType::Int32,
        false,
    )]));

    let mut duplicate_reader = RecordBatchIterator::new(
        Vec::<Result<RecordBatch, ArrowError>>::new(),
        Arc::new(Schema::new(vec![
            Field::new("a", arrow::datatypes::DataType::Int32, false),
            Field::new("b", arrow::datatypes::DataType::Int32, false),
        ])),
    );
    let duplicate = encode_arrow_table(
        &mut duplicate_reader,
        vec!["x".to_string(), "x".to_string()],
        &HashSet::new(),
    )
    .expect_err("duplicate header should fail");
    assert_eq!(String::from(duplicate), "column 'x' has a duplicate name");

    let mut mismatch_reader =
        RecordBatchIterator::new(Vec::<Result<RecordBatch, ArrowError>>::new(), schema);
    let mismatch = encode_arrow_table(
        &mut mismatch_reader,
        vec!["x".to_string(), "y".to_string()],
        &HashSet::new(),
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
        columns: vec![column("x", ColumnKindTag::Continuous, &[])],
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
fn a_new_level_gets_the_unknown_code_only_in_the_columns_the_policy_names() {
    let schema = DataSchema {
        columns: vec![
            column("g", ColumnKindTag::Categorical, &["a", "b"]),
            column("x", ColumnKindTag::Categorical, &["low", "high"]),
        ],
    };
    let encode = |cells: [&str; 2]| {
        encode_recordswith_schema(
            vec!["g".to_string(), "x".to_string()],
            rows(&[&cells]),
            &schema,
            UnseenCategoryPolicy::encode_unknown_for_columns(HashSet::from(["g".to_string()])),
        )
    };
    let known = encode(["new-group", "low"]).expect("g may have a new level");
    assert_eq!(known.values.row(0).to_vec(), vec![2.0, 0.0]);
    let error = encode(["a", "new-level"]).expect_err("x may not");
    assert!(error.contains("unseen level 'new-level' in categorical column 'x'"), "{error}");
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
            column("group", ColumnKindTag::Categorical, &["a", "b"]),
            column("flag", ColumnKindTag::Binary, &[]),
            column("y", ColumnKindTag::Continuous, &[]),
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

/// New rows have to bring the columns of the fitted schema; a column that only an option names is a
/// mistake of the call.
#[test]
fn a_missing_column_is_the_fault_of_the_rows_when_the_model_was_fitted_on_it() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("lacking.csv");
    std::fs::write(&path, "z\n0.5\n").expect("write csv");
    let schema = DataSchema { columns: vec![column("x", ColumnKindTag::Continuous, &[])] };
    for (name, category) in [("x", ErrorCategory::Data), ("offset", ErrorCategory::Formula)] {
        let read = [name.to_string()];
        let error =
            load_datasetwith_schema_projected(&path, &schema, UnseenCategoryPolicy::Error, &read)
                .expect_err("the file has only z");
        assert_eq!(error.error_category(), category, "{error}");
        assert!(error.to_string().contains(&format!("column '{name}' not found")), "{error}");
    }
}

/// The refusal names the row and the column, and a column the model does not read may hold
/// anything.
#[test]
fn delimited_schema_load_refuses_a_missing_marker_in_a_read_numeric_column() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("schema_missing.csv");
    let schema = DataSchema {
        columns: vec![
            column("x", ColumnKindTag::Continuous, &[]),
            column("flag", ColumnKindTag::Binary, &[]),
        ],
    };
    let read = ["x".to_string(), "flag".to_string()];

    std::fs::write(&path, "x,flag,note\n0.5,1,first\nNA,0,second\n").expect("write csv");
    let load =
        || load_datasetwith_schema_projected(&path, &schema, UnseenCategoryPolicy::Error, &read);
    let error = load().expect_err("x is missing in row 2").to_string();
    assert!(error.contains("non-finite value at row 2, column 'x'"), "{error}");

    std::fs::write(&path, "x,flag,note\n0.5,1,first\n1.5,NA,second\n").expect("write csv");
    let error = load().expect_err("flag is missing in row 2").to_string();
    assert!(error.contains("non-finite value at row 2, column 'flag'"), "{error}");

    std::fs::write(&path, "x,flag,note\n0.5,1,first\n1.5,0,NA\n").expect("write csv");
    let loaded = load().expect("the model does not read the note");
    assert_eq!(loaded.values.row(1).to_vec(), vec![1.5, 0.0]);
}

/// A factor has the same levels, in the same order, whichever format its rows came in.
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

/// pyarrow stores a column of few different numbers as a dictionary; it is still numeric, to a
/// fit and to a prediction (#1162).
#[test]
fn numeric_valued_dictionary_column_classifies_and_decodes_as_numeric() {
    use arrow::array::{DictionaryArray, Int8Array, Int64Array};
    use arrow::datatypes::Int8Type;

    let numbers: ArrayRef = Arc::new(DictionaryArray::<Int8Type>::new(
        Int8Array::from(vec![0, 1, 0, 1, 0]),
        Arc::new(Int64Array::from(vec![5, 7])),
    ));
    let batch = RecordBatch::try_from_iter([("x", numbers)]).expect("record batch");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("dict_numeric.parquet");
    write_parquet(&path, &batch);

    let schema = DataSchema {
        columns: vec![column("x", ColumnKindTag::Continuous, &[])],
    };
    for loaded in [
        load_dataset_projected(&path, &[]),
        load_datasetwith_schema_projected(&path, &schema, UnseenCategoryPolicy::Error, &[]),
    ] {
        let loaded = loaded.expect("load");
        assert_eq!(loaded.column_kinds, vec![ColumnKindTag::Continuous]);
        assert_eq!(loaded.values.column(0).to_vec(), vec![5.0, 7.0, 5.0, 7.0, 5.0]);
    }
}

/// Two IDs that are one number in `f64` are two people, in a Parquet file, in an Arrow stream and in
/// the same table written as CSV. Equal numbers are one level, also `-0.0` and `0.0`.
#[test]
fn a_typed_factor_keeps_whole_numbers_apart_that_f64_would_merge() {
    use arrow::array::{Float64Array, Int64Array};

    let ids = [9_007_199_254_740_993_i64, 9_007_199_254_740_992, 7, 9_007_199_254_740_993];
    let id: ArrayRef = Arc::new(Int64Array::from(ids.to_vec()));
    let sign: ArrayRef = Arc::new(Float64Array::from(vec![-0.0, 0.0, 1.5, -0.0]));
    let batch = RecordBatch::try_from_iter([("id", id), ("sign", sign)]).expect("record batch");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("ids.parquet");
    write_parquet(&path, &batch);
    let roles = HashSet::from(["id", "sign"]);
    let read = load_dataset_projected_with_categorical_roles(&path, &[], &roles).expect("parquet");
    assert_eq!(read.schema.columns[0].levels, ["7", "9007199254740992", "9007199254740993"]);
    assert_eq!(read.values.column(0).to_vec(), vec![2.0, 1.0, 0.0, 2.0]);
    assert_eq!(read.schema.columns[1].levels, ["0", "1.5"]);
    assert_eq!(read.values.column(1).to_vec(), vec![0.0, 0.0, 1.0, 0.0]);

    let schema = batch.schema();
    let mut stream = RecordBatchIterator::new([Ok::<_, ArrowError>(batch)], schema);
    let headers = vec!["id".to_string(), "sign".to_string()];
    let streamed = encode_arrow_table(&mut stream, headers, &roles).expect("Arrow stream");
    assert_eq!(streamed.values, read.values);
    assert_eq!(streamed.schema.columns[0].levels, read.schema.columns[0].levels);

    let csv = dir.path().join("ids.csv");
    let rows: String = ids.iter().map(|id| format!("{id}\n")).collect();
    std::fs::write(&csv, format!("id\n{rows}")).expect("write csv");
    let roles = HashSet::from(["id"]);
    let text = load_dataset_projected_with_categorical_roles(&csv, &[], &roles).expect("csv");
    assert_eq!(text.schema.columns[0].levels, read.schema.columns[0].levels);
}

/// Integers are a factor to the fit because of the column's role in the
/// formula, and to a prediction because the model's schema says so.
#[test]
fn a_parquet_factor_stored_as_numbers_loads_against_the_schema_of_its_fit() {
    use arrow::array::Int64Array;

    let region: ArrayRef = Arc::new(Int64Array::from(vec![10, 2, 0, 2]));
    let batch = RecordBatch::try_from_iter([("region", region)]).expect("record batch");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("region.parquet");
    write_parquet(&path, &batch);

    let roles = HashSet::from(["region"]);
    let fit = load_dataset_projected_with_categorical_roles(&path, &[], &roles).expect("fit");
    let predict = |schema: &DataSchema| {
        load_datasetwith_schema_projected(&path, schema, UnseenCategoryPolicy::Error, &[])
    };
    assert_eq!(fit.schema.columns[0].levels, vec!["0", "2", "10"]);
    assert_eq!(predict(&fit.schema).expect("the rows of the fit").values, fit.values);

    let mut smaller = fit.schema.clone();
    smaller.columns[0].levels.pop();
    let refusal = predict(&smaller).expect_err("10 is not a level of this model").to_string();
    assert!(refusal.contains("'region'") && refusal.contains("10"), "{refusal}");
}

#[test]
fn a_missing_categorical_parquet_cell_takes_the_unseen_code_or_is_refused() {
    use arrow::array::{Float64Array, StringArray};

    let g: ArrayRef = Arc::new(StringArray::from(vec![Some("b"), None, Some("a")]));
    let x: ArrayRef = Arc::new(Float64Array::from(vec![0.5, 1.5, 2.5]));
    let batch = RecordBatch::try_from_iter([("g", g), ("x", x)]).expect("record batch");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("null_label.parquet");
    write_parquet(&path, &batch);
    let schema = DataSchema {
        columns: vec![
            column("g", ColumnKindTag::Categorical, &["a", "b"]),
            column("x", ColumnKindTag::Continuous, &[]),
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

/// A model fitted on typed whole numbers reads a CSV file that spells them `1.0`, and the other way
/// round. As a new group it would be refused, or silently given the population's mean.
#[test]
fn a_whole_number_names_its_level_in_either_spelling() {
    let fitted = |levels: &[&str]| DataSchema {
        columns: vec![column("g", ColumnKindTag::Categorical, levels)],
    };
    let policy = UnseenCategoryPolicy::encode_unknown_for_columns(HashSet::from(["g".to_string()]));
    let text = |levels: &[&str], cells: &[&str]| {
        let cells: Vec<_> = cells.iter().map(|cell| StringRecord::from(vec![*cell])).collect();
        encode_recordswith_schema(vec!["g".to_string()], cells, &fitted(levels), policy.clone())
            .expect("a new level has a code")
            .values
            .column(0)
            .to_vec()
    };
    assert_eq!(text(&["-1", "2", "10"], &["2.0", "-1.0", "10", "3.0"]), [1.0, 0.0, 2.0, 3.0]);
    assert_eq!(text(&["1.0", "2.0"], &["2", "1.0", "1"]), [1.0, 0.0, 0.0]);
    // Both spellings are levels, and the others are text of their own.
    assert_eq!(text(&["1", "1.0"], &["1", "1.0"]), [0.0, 1.0]);
    assert_eq!(text(&["1", "a"], &["01", "1.00", "a.0", ".0"]), [2.0; 4]);

    let typed = table(vec![column("g", ColumnKindTag::Categorical, &["1", "2"])], &[1.0, 0.0]);
    let projected =
        project_encoded_to_schema(typed, &fitted(&["1.0", "2.0"]), &UnseenCategoryPolicy::Error)
            .expect("the levels of the fit");
    assert_eq!(projected.values.column(0).to_vec(), [1.0, 0.0]);
}

#[test]
fn projection_re_codes_labels_and_refuses_what_the_schema_cannot_hold() {
    let flag = || column("b", ColumnKindTag::Binary, &[]);
    let schema = DataSchema {
        columns: vec![column("g", ColumnKindTag::Categorical, &["a", "b", "c"]), flag()],
    };
    let project = |levels: &[&str], values: &[f64]| {
        let columns = vec![column("g", ColumnKindTag::Categorical, levels), flag()];
        project_encoded_to_schema(table(columns, values), &schema, &UnseenCategoryPolicy::Error)
    };

    let projected = project(&["b", "c"], &[0.0, 1.0, 1.0, 0.0]).expect("levels of the fit");
    assert_eq!(projected.values, ndarray::arr2(&[[1.0, 1.0], [2.0, 0.0]]));
    for (values, reason) in [
        ([0.0, 0.0, 0.0, 1.0e-13], "column 'b' holds only 0 and 1"),
        ([0.0, 0.0, 3.0, 1.0], "invalid encoded value 3"),
    ] {
        let error = project(&["a"], &values).expect_err(reason).to_string();
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
fn projection_names_the_cell_it_refuses_with_a_typed_error_and_advice() {
    let x = || column("x", ColumnKindTag::Continuous, &[]);
    let schema = DataSchema {
        columns: vec![column("g", ColumnKindTag::Categorical, &["a", "b"]), x()],
    };
    let refused = |levels: &[&str], values: &[f64]| {
        let columns = vec![column("g", ColumnKindTag::Categorical, levels), x()];
        project_encoded_to_schema(table(columns, values), &schema, &UnseenCategoryPolicy::Error)
            .expect_err("a cell of row 2 is refused")
    };

    let non_finite = refused(&["a"], &[0.0, 0.5, 0.0, f64::NAN]);
    assert!(
        matches!(
            &non_finite,
            DataError::InvalidCell { column, row: 2, problem: CellProblem::NonFinite, .. }
                if column == "x"
        ),
        "{non_finite:?}"
    );
    assert!(non_finite.advice().is_some_and(|advice| advice.contains("'x'")));

    let unseen = refused(&["a", "z"], &[0.0, 0.5, 1.0, 1.5]);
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
    assert!(message.contains("unseen level 'z'") && message.contains("'g'"), "{message}");
    assert!(unseen.advice().is_some_and(|advice| advice.contains("group(g)")));

    let missing = refused(&["a"], &[0.0, 0.5, f64::NAN, 1.5]);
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
fn feature_ranges_skip_missing_cells() {
    let columns = ["a", "b", "empty"].map(|name| column(name, ColumnKindTag::Continuous, &[]));
    let nan = f64::NAN;
    let values = [1.0, 10.0, nan, 3.0, nan, nan, 2.0, 15.0, nan];
    let ranges = table(columns.to_vec(), &values).feature_ranges();
    assert_eq!(ranges, vec![(1.0, 3.0), (10.0, 15.0), (0.0, 0.0)]);
}

/// What a mistyped name is answered with: the columns like it, all columns, or the separator.
#[test]
fn a_missing_column_is_answered_with_the_columns_like_it() {
    let message = |headers: &[&str], name: &str| {
        let columns: std::collections::HashMap<String, usize> =
            headers.iter().enumerate().map(|(at, header)| (header.to_string(), at)).collect();
        DataError::column_not_found(&columns, name, None).to_string()
    };
    let headers = ["y", "speed", "body_mass"];
    assert_eq!(
        message(&headers, "Spede"),
        "column 'Spede' not found in data. Did you mean one of [speed]? \
         Full list: [y, speed, body_mass]"
    );
    assert_eq!(
        message(&headers, "zz"),
        "column 'zz' not found in data. Available columns: [y, speed, body_mass]"
    );
    assert!(message(&["y;speed"], "speed").contains("tabs or semicolons"));
}

#[test]
fn the_extension_of_a_file_names_its_format() {
    for (name, format) in [
        ("data.csv", DataFormat::Delimited(b',')),
        ("data.CSV", DataFormat::Delimited(b',')),
        ("data.tsv", DataFormat::Delimited(b'\t')),
        ("data.txt", DataFormat::Delimited(b'\t')),
        ("data.tab", DataFormat::Delimited(b'\t')),
        ("data.parquet", DataFormat::Parquet),
        ("data.pq", DataFormat::Parquet),
        ("data.pqt", DataFormat::Parquet),
    ] {
        assert_eq!(detect_format(Path::new(name)).expect(name), format);
    }
    let error = detect_format(Path::new("data.json")).expect_err("not a table").to_string();
    assert!(error.contains("unsupported data file extension '.json'"), "{error}");
}

/// Equal numbers are one level: both zeros (#2145, #2146) and every NaN.
#[test]
fn canonical_level_bits_are_equal_for_equal_numbers_alone() {
    assert_eq!(canonical_level_bits(-0.0), 0.0_f64.to_bits());
    for nan in [f64::from_bits(0x7ff8_0000_0000_0001), -f64::NAN] {
        assert_eq!(canonical_level_bits(nan), canonical_level_bits(f64::NAN));
    }
    for v in [0.0, 1.0, -1.0, 1e300, -1e-300, f64::MAX, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(canonical_level_bits(v), v.to_bits(), "{v}");
    }
}

#[test]
fn fit_boundary_reports_each_degenerate_column_by_name() {
    let cases = [
        (
            vec![0.0, f64::NAN, 1.0],
            "has non-finite value NaN at row 2; fill in the value or drop the row",
        ),
        (
            vec![0.0, f64::INFINITY, 1.0],
            "has non-finite value inf at row 2; fill in the value or drop the row",
        ),
        (
            vec![0.0, f64::NEG_INFINITY, 1.0],
            "has non-finite value -inf at row 2; fill in the value or drop the row",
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
        let columns = vec![column("temperature", ColumnKindTag::Continuous, &[])];
        let dataset = table(columns, &values);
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
    let x = || column("x", ColumnKindTag::Continuous, &[]);
    let group = column("group", ColumnKindTag::Categorical, &["only"]);
    let consumed = std::collections::BTreeSet::from(["x".to_string(), "group".to_string()]);
    for (dataset, expected) in [
        (table(vec![x()], &[]), "the table has no rows"),
        (table(vec![x(), x()], &[0.0, 1.0, 1.0, 0.0]), "column 'x' has a duplicate name"),
        (
            table(vec![group], &[0.0, 0.0]),
            "column 'group' is a factor with fewer than two levels",
        ),
    ] {
        let error = dataset.validate_fit_boundary(&consumed).unwrap_err();
        assert_eq!(error.to_string(), expected);
    }
}

/// A column that no term reads may be empty or have one level; a missing value in one that a
/// term reads is refused.
#[test]
fn fit_boundary_checks_only_the_columns_the_fit_reads() {
    let consumed = std::collections::BTreeSet::from(["x".to_string()]);
    let check = |second: f64| {
        let columns = vec![
            column("x", ColumnKindTag::Continuous, &[]),
            column("unused", ColumnKindTag::Continuous, &[]),
            column("label", ColumnKindTag::Categorical, &["only"]),
        ];
        let nan = f64::NAN;
        table(columns, &[0.5, nan, 0.0, second, nan, 0.0, 1.5, nan, 0.0])
            .validate_fit_boundary(&consumed)
    };
    assert!(check(1.0).is_ok());
    assert_eq!(
        check(f64::NAN).unwrap_err().to_string(),
        "column 'x' has non-finite value NaN at row 2; fill in the value or drop the row"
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
    let keys = vec![Some(9_007_199_254_740_993), Some(-7), None];
    let scores = vec![Some(17.0), Some(0.1), None];
    let labels = vec![Some("007"), None, Some("b")];
    let columns: [(&str, ArrayRef); 3] = [
        ("key", Arc::new(Int64Array::from(keys))),
        ("score", Arc::new(Float64Array::from(scores))),
        ("label", Arc::new(StringArray::from(labels))),
    ];
    let batch = RecordBatch::try_from_iter(columns).expect("record batch of id columns");
    let parquet_path = dir.path().join("ids.parquet");
    write_parquet(&parquet_path, &batch);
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
        ("7,\n", format!("no value at row {}, column 'y'", rows + 1)),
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
