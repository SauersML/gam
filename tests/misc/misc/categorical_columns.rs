use crate::common::write_csv;
use gam::data::EncodedDataset;
use gam::inference::data::load_dataset_projected_with_categorical_roles;
use gam::inference::model::{ColumnKindTag, SchemaColumn};
use std::collections::HashSet;

fn column<'a>(data: &'a EncodedDataset, name: &str) -> &'a SchemaColumn {
    data.schema.columns.iter().find(|column| column.name == name).expect("a column of the file")
}

/// A CSV file cannot say that a column of numbers holds labels, but `group(region)` can. The
/// program once read such a column as one slope, while Python fitted the groups.
#[test]
fn a_column_of_numbers_is_a_factor_when_the_formula_groups_by_it() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("rows.csv");
    write_csv(&path, &[
        ("y", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ("age", &[40.0, 55.0, 33.0, 61.0, 47.0, 29.0]),
        ("region", &[2.0, 0.0, 1.0, 3.0, 2.0, 0.0]),
    ]);
    let names = ["y", "age", "region"].map(String::from);
    let load = |factors: &[&str]| {
        let factors: HashSet<&str> = factors.iter().copied().collect();
        load_dataset_projected_with_categorical_roles(&path, &names, &factors).expect("load")
    };
    let grouped = load(&["region"]);
    assert_eq!(column(&grouped, "region").kind, ColumnKindTag::Categorical);
    assert_eq!(column(&grouped, "region").levels, ["0", "1", "2", "3"]);
    assert_eq!(column(&grouped, "age").kind, ColumnKindTag::Continuous);
    assert_eq!(column(&load(&[]), "region").kind, ColumnKindTag::Continuous);
}
