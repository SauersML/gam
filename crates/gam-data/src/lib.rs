//! Tables for gam: reading data files, typing their columns, and encoding their
//! cells into the one numeric matrix a fit or a prediction reads.

mod arrow_table;
mod blocks;
mod delimited;
mod error;
mod levels;
mod load;
mod table;
#[cfg(test)]
mod tests;
mod text;

pub use arrow_table::encode_arrow_record_batch_reader_with_inferred_schema;
pub use error::{CellProblem, DataError};
pub use levels::{
    CATEGORICAL_CELL_SENTINEL, UntypedCell, canonical_level_bits, encode_categorical_codes,
    encode_optional_categorical_column, encode_untyped_column, natural_level_cmp,
    strip_categorical_sentinel,
};
pub use load::{
    load_column_text, load_csvwith_inferred_schema, load_dataset_projected,
    load_dataset_projected_with_categorical_roles, load_datasetwith_schema_projected,
    visit_table_blocks,
};
pub use table::{
    ColumnKindTag, DataSchema, EncodedDataset, SchemaColumn, UnseenCategoryPolicy,
    infer_numeric_column_kind, is_binary_value, project_encoded_to_schema,
};
pub use text::{encode_recordswith_inferred_schema, encode_recordswith_schema};
