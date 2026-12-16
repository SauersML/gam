//! A fitted smooth's prediction at a row is a function of that row alone.
//!
//! A frozen spec that still derives something from the rows it is built over
//! (a centring, a rank decision, a residualization correction) predicts each
//! row differently according to which rows are predicted with it. That is what a
//! moved length scale did to every spatial smooth before its spec was frozen
//! from the fitted design. Each smooth here is frozen the way a fit ships it,
//! after its length scale has moved where it has one, and then read on new rows
//! together, one at a time, and mixed with training rows.

use gam_data::{ColumnKindTag, DataSchema, EncodedDataset, SchemaColumn};
use gam_terms::inference::formula_dsl::parse_formula;
use gam_terms::smooth::{
    TermCollectionSpec, build_term_collection_design, build_term_collection_prediction_design,
    freeze_term_collection_from_design, set_spatial_length_scale,
};
use gam_terms::term_builder::build_termspec;
use ndarray::{Array2, ArrayView2, Axis, concatenate, s};

const TRAINING_ROWS: usize = 80;

fn training_data() -> EncodedDataset {
    let names = ["y", "x1", "x2"];
    let values = Array2::from_shape_fn((TRAINING_ROWS, names.len()), |(i, column)| {
        let t = i as f64 / TRAINING_ROWS as f64;
        match column {
            0 => (6.0 * t).sin(),
            1 => (0.618_033_988_75 * i as f64).fract(),
            _ => t,
        }
    });
    EncodedDataset {
        headers: names.iter().map(|name| name.to_string()).collect(),
        values,
        schema: DataSchema {
            columns: names
                .iter()
                .map(|name| SchemaColumn {
                    name: name.to_string(),
                    kind: ColumnKindTag::Continuous,
                    levels: vec![],
                })
                .collect(),
        },
        column_kinds: vec![ColumnKindTag::Continuous; names.len()],
    }
}

fn rows(data: ArrayView2<'_, f64>, spec: &TermCollectionSpec) -> Array2<f64> {
    let prediction =
        build_term_collection_prediction_design(data, spec).expect("prediction design");
    let offset = prediction.affine_offset.insert_axis(Axis(1));
    concatenate![Axis(1), prediction.design.to_dense(), offset]
}

fn assert_same_rows(label: &str, got: ArrayView2<'_, f64>, want: ArrayView2<'_, f64>) {
    assert_eq!(got.dim(), want.dim(), "{label}: shape");
    let scale = want.iter().fold(1.0_f64, |scale, value| scale.max(value.abs()));
    let gap = got
        .iter()
        .zip(want.iter())
        .fold(0.0_f64, |gap, (a, b)| gap.max((a - b).abs()));
    assert!(
        gap <= 1e-10 * scale,
        "{label}: the same rows moved by {gap:.3e} on a design of scale {scale:.3e}"
    );
}

#[test]
fn spatial_and_tensor_predictions_are_functions_of_the_row() {
    let data = training_data();
    let training = data.values.view();
    // New rows off the training points, three of them outside the training box.
    let new_rows = Array2::from_shape_fn((23, training.ncols()), |(i, column)| {
        let t = (i as f64 + 0.37) / 20.0;
        match column {
            1 => t,
            2 => (0.754_877_666_25 * (i + 1) as f64).fract(),
            _ => 0.0,
        }
    });
    for (body, moved_length_scale) in [
        ("matern(x1, x2, centers=15, length_scale=0.4)", Some(0.7)),
        ("duchon(x1, x2, centers=15)", None),
        ("duchon(x1, x2, centers=15, length_scale=0.4)", Some(0.7)),
        ("thinplate(x1, x2, centers=15)", Some(0.7)),
        ("te(x1, x2, k=5)", None),
        ("duchon(x1, centers=12, periodic=true, period=1)", None),
        ("duchon(x1, x2, centers=15, order=1, power=0, period=[1, None])", None),
    ] {
        let parsed = parse_formula(&format!("y ~ {body}")).expect("parse the formula");
        let mut spec = build_termspec(&parsed.terms, &data, &data.column_map(), &mut Vec::new())
            .expect("build the term spec");
        let mut design = build_term_collection_design(training, &spec).expect("fit design");
        let mut frozen =
            freeze_term_collection_from_design(&spec, &design).expect("freeze the fit design");
        if let Some(length_scale) = moved_length_scale {
            spec = frozen;
            set_spatial_length_scale(&mut spec, 0, length_scale).expect("move the length scale");
            design = build_term_collection_design(training, &spec).expect("moved design");
            frozen =
                freeze_term_collection_from_design(&spec, &design).expect("freeze the moved design");
        }

        let fitted = design.design.to_dense();
        let columns = fitted.ncols();
        assert_same_rows(
            &format!("{body}: half of the training rows"),
            rows(training.slice(s![..TRAINING_ROWS / 2, ..]), &frozen).slice(s![.., ..columns]),
            fitted.slice(s![..TRAINING_ROWS / 2, ..]),
        );

        let together = rows(new_rows.view(), &frozen);
        for (index, row) in new_rows.axis_chunks_iter(Axis(0), 1).enumerate() {
            assert_same_rows(
                &format!("{body}: new row {index} alone"),
                rows(row, &frozen).view(),
                together.slice(s![index..index + 1, ..]),
            );
        }
        let mixed = concatenate![Axis(0), training, new_rows];
        assert_same_rows(
            &format!("{body}: new rows after the training rows"),
            rows(mixed.view(), &frozen).slice(s![TRAINING_ROWS.., ..]),
            together.view(),
        );
    }
}

/// Wrapping is a separate property from replaying the fitted kernel: a replay
/// with the wrong spline order still wraps, so the test above has to compare the
/// frozen design with the fitted one, and this one compares it with itself a
/// whole period away.
#[test]
fn a_periodic_duchon_repeats_after_one_period() {
    let data = training_data();
    let here = Array2::from_shape_fn((11, data.values.ncols()), |(i, column)| match column {
        1 => i as f64 / 10.0,
        2 => (0.754_877_666_25 * (i + 1) as f64).fract(),
        _ => 0.0,
    });
    let mut one_period_on = here.clone();
    one_period_on.column_mut(1).mapv_inplace(|x| x + 1.0);
    for body in [
        "duchon(x1, centers=12, periodic=true, period=1)",
        "duchon(x1, x2, centers=15, order=1, power=0, period=[1, None])",
    ] {
        let parsed = parse_formula(&format!("y ~ {body}")).expect("parse the formula");
        let spec = build_termspec(&parsed.terms, &data, &data.column_map(), &mut Vec::new())
            .expect("build the term spec");
        let design = build_term_collection_design(data.values.view(), &spec).expect("fit design");
        let frozen =
            freeze_term_collection_from_design(&spec, &design).expect("freeze the fit design");
        assert_same_rows(
            &format!("{body}: one period on"),
            rows(one_period_on.view(), &frozen).view(),
            rows(here.view(), &frozen).view(),
        );
    }
}
