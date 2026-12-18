#![cfg(test)]
//! The products of the operators that hold a matrix.

use super::*;

#[test]
fn a_matrix_of_columns_is_multiplied_as_each_column_is() {
    let entry = |(i, j): (usize, usize)| ((3 * i + 7 * j + 1) as f64).sin();
    let operators: [Box<dyn HyperOperator>; 2] = [
        Box::new(DenseMatrixHyperOperator { matrix: Array2::from_shape_fn((9, 9), entry) }),
        Box::new(BlockLocalDrift {
            local: Array2::from_shape_fn((4, 4), entry),
            start: 3,
            end: 7,
            total_dim: 9,
        }),
    ];
    let columns = Array2::from_shape_fn((9, 5), |(i, j)| ((i * i + 5 * j) as f64).cos());
    for operator in operators {
        let product = operator.mul_mat(&columns);
        assert_eq!(product.dim(), columns.dim());
        for (found, column) in product.columns().into_iter().zip(columns.columns()) {
            let expected = operator.mul_vec(&column.to_owned());
            for (found, expected) in found.iter().zip(&expected) {
                assert!((found - expected).abs() < 1e-14, "{found} for {expected}");
            }
        }
    }
}
