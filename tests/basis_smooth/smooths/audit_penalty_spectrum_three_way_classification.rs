//! A direction with a negative eigenvalue once counted as unpenalized (#1425).

use gam::terms::basis::analyze_penalty_block;
use ndarray::{Array2, arr1};

#[test]
fn the_eigenvalues_of_a_penalty_are_positive_zero_or_negative() {
    for (eigenvalues, expected) in [
        ([5.0, 3.0, 0.0, -5.0], (2, 1, 1)),
        ([4.0, 2.0, 1.0, 0.0], (3, 1, 0)),
        ([4.0, 3.0, 2.0, 1.0], (4, 0, 0)),
    ] {
        let penalty = Array2::from_diag(&arr1(&eigenvalues));
        let block = analyze_penalty_block(&penalty).expect("a block");
        assert_eq!((block.rank, block.nullity, block.negative_dim), expected, "{eigenvalues:?}");
        assert!(!block.iszero);
    }
}
