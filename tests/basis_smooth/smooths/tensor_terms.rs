//! The columns and the penalties of `te`, `ti` and `t2`.

use crate::common::{dataset, term_spec};
use gam::basis::{BasisMetadata, PenaltySource, build_bspline_basis_1d};
use gam::data::EncodedDataset;
use gam::linalg::matrix::{DesignMatrix, LinearOperator};
use gam::smooth::{SmoothBasisSpec, TermCollectionDesign, build_term_collection_design};
use gam::test_support::rng::TestRng;
use ndarray::{Array1, Array2};

/// The rows form a lattice, `z` running fastest.
const SIDE: usize = 18;

fn lattice() -> EncodedDataset {
    let at = |i: usize| i as f64 / (SIDE - 1) as f64;
    let x: Vec<f64> = (0..SIDE * SIDE).map(|i| at(i / SIDE)).collect();
    let z: Vec<f64> = (0..SIDE * SIDE).map(|i| at(i % SIDE)).collect();
    dataset(&[("x", &x), ("z", &z), ("y", &x)])
}

fn build(term: &str) -> Result<TermCollectionDesign, String> {
    let data = lattice();
    let spec = term_spec(&format!("y ~ {term}"), &data)?;
    build_term_collection_design(data.values.view(), &spec).map_err(|error| error.to_string())
}

/// The covariates with a roughness penalty, the penalized sets of covariates of `t2`, and
/// the number of ridges.
fn penalties(design: &TermCollectionDesign) -> (Vec<usize>, Vec<Vec<usize>>, usize) {
    let (mut roughness, mut sets, mut ridges) = (Vec::new(), Vec::new(), 0);
    for penalty in &design.smooth.terms[0].active_penalties {
        let columns = design.smooth.terms[0].coeff_range.len();
        assert_eq!(penalty.matrix.dim(), (columns, columns));
        match &penalty.info.source {
            PenaltySource::TensorMarginal { dim, .. } => roughness.push(*dim),
            PenaltySource::TensorSeparable { penalized_margins } => {
                sets.push(penalized_margins.clone());
            }
            PenaltySource::TensorGlobalRidge => ridges += 1,
            other => panic!("a tensor product has the penalty {other:?}"),
        }
    }
    roughness.sort_unstable();
    sets.sort();
    (roughness, sets, ridges)
}

/// `t2` was once another name for `te` (#1185). `te` splits the roughness along each
/// covariate in two (#3951); `t2` has one penalty for each set of covariates in which a
/// function is rough. Both hold the slopes along x, along z and their product with a ridge
/// each (#1561).
#[test]
fn te_and_t2_have_their_own_penalties() {
    let [te, t2] = ["te(x, z, k=5)", "t2(x, z, k=5)"].map(|term| build(term).expect(term));
    assert_eq!(penalties(&te), (vec![0, 0, 1, 1], vec![], 3));
    assert_eq!(penalties(&t2), (vec![], vec![vec![0], vec![0, 1], vec![1]], 3));
}

/// `te` loses one column to the intercept. `ti` loses the functions of one covariate, so
/// the mean of each column along x and along z is zero (#361).
#[test]
fn ti_holds_no_function_of_one_covariate() {
    let [te, ti] = ["te(x, z, k=5)", "ti(x, z, k=5)"].map(|term| build(term).expect(term));
    assert_eq!(te.smooth.terms[0].coeff_range.len(), 5 * 5 - 1);
    assert_eq!(ti.smooth.terms[0].coeff_range.len(), 4 * 4);
    let columns = ti.smooth.term_designs[0].to_dense();
    for column in columns.columns() {
        let lattice = column.to_shape((SIDE, SIDE)).expect("a lattice");
        for axis in [0, 1] {
            let sums = lattice.sum_axis(ndarray::Axis(axis));
            assert!(sums.iter().all(|sum| sum.abs() < 1e-9), "the sums along {axis} are {sums}");
        }
    }
}

/// The margins of a tensor product have no fixed ends, and the option may not be dropped.
#[test]
fn a_tensor_product_refuses_fixed_ends() {
    for ends in ["'anchored', 'natural'", "'clamped', 'anchored'"] {
        let error = build(&format!("te(x, z, bc=[{ends}], k=5)")).err().expect(ends);
        assert!(error.contains("bc"), "bc=[{ends}]: {error}");
    }
}

/// Each row of a tensor product has few entries. Without a constraint the design stays sparse,
/// and a change of coordinates is applied after it.
#[test]
fn a_tensor_product_without_a_constraint_stays_sparse() {
    let data = lattice();
    let term = "y ~ te(x, z, k=[10, 9], identifiability=none, double_penalty=false)";
    let spec = term_spec(term, &data).expect("a term");
    let built = build_term_collection_design(data.values.view(), &spec).expect("the design");
    let design = &built.smooth.term_designs[0];
    let assert_sparse = || match design {
        DesignMatrix::Sparse(_) => {}
        DesignMatrix::Dense(dense) => {
            assert!(!dense.is_materialized_dense() && dense.as_dense_ref().is_none(), "dense");
        }
    };
    assert_sparse();

    let SmoothBasisSpec::TensorBSpline { spec, .. } = &spec.smooth_terms[0].basis else {
        panic!("no tensor product");
    };
    let [x, z] = [0, 1].map(|k| {
        let margin = build_bspline_basis_1d(data.values.column(k), &spec.marginalspecs[k]);
        margin.expect("a margin").design.to_dense()
    });
    let mut expected = Array2::from_shape_fn((SIDE * SIDE, x.ncols() * z.ncols()), |(i, j)| {
        x[[i, j / z.ncols()]] * z[[i, j % z.ncols()]]
    });
    let BasisMetadata::TensorBSpline { identifiability_transform, .. } =
        &built.smooth.terms[0].metadata
    else {
        panic!("no tensor product");
    };
    if let Some(transform) = identifiability_transform {
        expected = expected.dot(transform);
    }
    let mut rng = TestRng::new(3);
    let mut draw = |n: usize| -> Array1<f64> { (0..n).map(|_| 0.1 + rng.unit()).collect() };
    let (coefficients, rows) = (draw(expected.ncols()), draw(expected.nrows()));
    let near = |found: &[f64], expected: &[f64]| {
        assert_eq!(found.len(), expected.len());
        for (found, expected) in found.iter().zip(expected) {
            assert!((found - expected).abs() < 1e-11, "{found}, not {expected}");
        }
    };
    near(&design.apply(&coefficients).to_vec(), &expected.dot(&coefficients).to_vec());
    near(&design.apply_transpose(&rows).to_vec(), &expected.t().dot(&rows).to_vec());
    let weighted = &expected * &rows.view().insert_axis(ndarray::Axis(1));
    let gram: Vec<f64> = design.diag_xtw_x(&rows).expect("XᵀWX").into_iter().collect();
    near(&gram, &expected.t().dot(&weighted).into_iter().collect::<Vec<_>>());
    assert_sparse();
    let dense: Vec<f64> = design.to_dense().into_iter().collect();
    near(&dense, &expected.into_iter().collect::<Vec<_>>());
}
