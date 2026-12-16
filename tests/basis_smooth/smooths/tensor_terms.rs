//! The columns and the penalties of `te`, `ti` and `t2`.

use crate::common::{dataset, term_spec};
use gam::basis::PenaltySource;
use gam::smooth::{TermCollectionDesign, build_term_collection_design};

/// The rows form a lattice, `z` running fastest.
const SIDE: usize = 18;

fn build(term: &str) -> Result<TermCollectionDesign, String> {
    let at = |i: usize| i as f64 / (SIDE - 1) as f64;
    let x: Vec<f64> = (0..SIDE * SIDE).map(|i| at(i / SIDE)).collect();
    let z: Vec<f64> = (0..SIDE * SIDE).map(|i| at(i % SIDE)).collect();
    let data = dataset(&[("x", &x), ("z", &z), ("y", &x)]);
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

/// These words name an open end, as in `te(bs=c("cyclic", "ps"))`. A fixed end has no
/// meaning here and may not be dropped.
#[test]
fn tensor_margins_can_be_open_but_not_fixed() {
    for ends in ["'clamped', 'natural'", "'natural', 'clamped'", "'clamped', 'open'"] {
        let term = format!("te(x, z, bc=[{ends}], k=5)");
        assert_eq!(build(&term).expect(&term).smooth.terms[0].coeff_range.len(), 24, "{term}");
    }
    for ends in ["'anchored', 'natural'", "'clamped', 'anchored'"] {
        let error = build(&format!("te(x, z, bc=[{ends}], k=5)")).err().expect(ends);
        let error = error.to_lowercase();
        let told = ["tensor", "bc", "not supported"].iter().all(|word| error.contains(word));
        assert!(told, "bc=[{ends}]: {error}");
    }
}
