//! #2747: a smooth is orthogonal to the terms it shares functions with, at no cost.
//!
//! These are the constant, the linear terms of its variables and the smooths it contains. The step
//! that places the smooth once deleted one of its coefficients for each of their columns. That is
//! free only where the smooth has the column in its span, and a kernel smooth does not have the
//! constant. Without the deletion it overlapped with the others by 0.16 to 0.49. So their
//! projection is subtracted from its rows, and the coefficients of that are saved with the model.
//! Made again from the rows of a prediction, they would be those of another model, whose design
//! looks as good as the right one (#978).

use crate::models::{cubic, curve, design, largest_gap, model, smooth};
use gam_terms::basis::{
    CenterStrategy, ConstantCurvatureBasisSpec, ConstantCurvatureIdentifiability, MaternBasisSpec,
    MaternIdentifiability, MaternLengthScale, MaternNu,
};
use gam_terms::smooth::{
    SmoothBasisSpec, SmoothTermSpec, TermCollectionDesign, TermCollectionSpec,
    freeze_term_collection_from_design, set_constant_curvature_kappa,
};
use ndarray::{Array2, Axis, s};

const ROWS: usize = 300;
const CENTERS: usize = 18;

/// The bound of the step itself, `ORTHOGONALITY_REL_RESIDUAL_TOL`. A looser one there shows here.
const BAR: f64 = 1e-8;

/// Points of the unit disk.
fn disk() -> Array2<f64> {
    let mut state = 0x2747_0000_0000_0003_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        2.0 * ((state >> 11) as f64 / (1u64 << 53) as f64) - 1.0
    };
    let mut points = Vec::with_capacity(2 * ROWS);
    while points.len() < 2 * ROWS {
        let (a, b) = (next(), next());
        if a * a + b * b <= 1.0 {
            points.extend([a, b]);
        }
    }
    Array2::from_shape_vec((ROWS, 2), points).expect("two columns")
}

fn curved() -> SmoothTermSpec {
    let spec = ConstantCurvatureBasisSpec {
        center_strategy: CenterStrategy::FarthestPoint { num_centers: CENTERS },
        kappa: 0.5,
        kappa_fixed: true,
        length_scale: 1.0,
        length_scale_fixed: true,
        identifiability: ConstantCurvatureIdentifiability::CenterSumToZero,
    };
    smooth("curved", SmoothBasisSpec::ConstantCurvature { feature_cols: vec![0, 1], spec })
}

fn matern() -> SmoothTermSpec {
    let spec = MaternBasisSpec {
        center_strategy: CenterStrategy::FarthestPoint { num_centers: CENTERS },
        periodic: None,
        length_scale: MaternLengthScale::fixed(1.0),
        nu: MaternNu::ThreeHalves,
        include_intercept: false,
        identifiability: MaternIdentifiability::CenterSumToZero,
        aniso_log_scales: None,
    };
    let feature_cols = vec![0, 1];
    smooth("matern", SmoothBasisSpec::Matern { feature_cols, spec, input_scale: None })
}

fn line() -> SmoothTermSpec {
    curve("s(x)", cubic((-1.0, 1.0), 5))
}

/// The columns of the smooth at `index` in the design of the whole model.
fn columns(design: &TermCollectionDesign, index: usize) -> Array2<f64> {
    let (_, range) = design.column_layout().smooth_ranges.swap_remove(index);
    design.design.to_dense().slice(s![.., range]).to_owned()
}

/// `‖AᵀB‖ / (‖A‖‖B‖)`.
fn overlap(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    let size = |matrix: &Array2<f64>| matrix.iter().map(|v| v * v).sum::<f64>().sqrt();
    size(&a.t().dot(b)) / (size(a) * size(b))
}

/// Each kernel smooth has one column less than centers, because its coefficients sum to zero, and
/// keeps them all. A Matérn smooth once overlapped with the intercept by 0.415.
#[test]
fn a_smooth_is_orthogonal_to_the_terms_beside_it_and_keeps_its_width_2747() {
    let data = disk();
    let cases: [(&str, &[&[usize]], Vec<SmoothTermSpec>); 4] = [
        ("curved", &[], vec![curved()]),
        ("matern", &[], vec![matern()]),
        ("x + curved", &[&[0]], vec![curved()]),
        ("s(x) + curved", &[], vec![line(), curved()]),
    ];
    for (case, products, smooths) in cases {
        let last = smooths.len() - 1;
        let built = design(data.view(), &model(products, smooths));
        let placed = columns(&built, last);
        assert_eq!(placed.ncols(), CENTERS - 1, "{case}");
        let mut beside = vec![Array2::<f64>::ones((ROWS, 1))];
        beside.extend(products.iter().map(|_| data.slice(s![.., ..1]).to_owned()));
        beside.extend((0..last).map(|owner| columns(&built, owner)));
        for (index, other) in beside.iter().enumerate() {
            let shared = overlap(&placed, other);
            assert!(shared <= BAR, "{case}: an overlap of {shared:e} with block {index}");
        }
    }
}

/// On some of its own rows the saved model has the rows of the fit. Without the record it has
/// others.
#[test]
fn a_saved_smooth_subtracts_what_the_fit_subtracted_2747() {
    let data = disk();
    let spec = model(&[&[0]], [line(), curved()]);
    let fitted = design(data.view(), &spec);
    let mut saved = freeze_term_collection_from_design(&spec, &fitted).expect("a frozen spec");
    let record = &saved.smooth_terms[1].frozen_parametric_residualization;
    let chart = record.as_ref().expect("the smooth shares functions with both terms");
    assert!(chart.has_parametric_block);
    assert_eq!(chart.owner_terms, [0]);

    let some: Vec<usize> = (0..ROWS).step_by(7).collect();
    let rows = data.select(Axis(0), &some);
    let expected = columns(&fitted, 1).select(Axis(0), &some);
    let replayed = columns(&design(rows.view(), &saved), 1);
    let gap = largest_gap(replayed.view(), expected.view());
    assert!(gap <= 1e-12, "the saved smooth is off by {gap:e}");

    saved.smooth_terms[1].frozen_parametric_residualization = None;
    let without = columns(&design(rows.view(), &saved), 1);
    let width = without.ncols().min(expected.ncols());
    let gap = largest_gap(without.slice(s![.., ..width]), expected.slice(s![.., ..width]));
    assert!(gap > 1e-6, "without the record the smooth is off by {gap:e} only");
}

/// A search moves the curvature of a frozen smooth, and with it the columns that the subtraction
/// was made for. The setter has to say so. The old one leaves an overlap that can be told apart.
#[test]
fn a_moved_curvature_re_derives_the_frozen_correction() {
    let data = disk();
    let spec = model(&[&[0]], [curved()]);
    let fitted = design(data.view(), &spec);
    let mut moved = freeze_term_collection_from_design(&spec, &fitted).expect("a frozen spec");
    let changed = set_constant_curvature_kappa(&mut moved, 0, &[-0.5]);
    assert!(changed.expect("the curvature is in range"));

    let mut beside = Array2::<f64>::ones((ROWS, 2));
    beside.column_mut(1).assign(&data.column(0));
    let shared = |spec: &TermCollectionSpec| {
        overlap(&columns(&design(data.view(), spec), 0), &beside)
    };
    let after = shared(&moved);
    assert!(after <= BAR, "the moved smooth overlaps with [1 | x] by {after:e}");
    let record = &mut moved.smooth_terms[0].frozen_parametric_residualization;
    record.as_mut().expect("the smooth shares functions with x").correction_is_stale = false;
    let old = shared(&moved);
    assert!(old > 1e3 * BAR, "the old correction still fits: {old:e}");
}
