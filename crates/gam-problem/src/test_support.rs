//! Parameter blocks for tests of this and other crates. They live beside [`ParameterBlockSpec`],
//! which `gam-test-support` below this crate does not know. The module is always compiled: a
//! `#[cfg(test)]` module would be invisible to the test builds of downstream crates.

use crate::block_spec::ParameterBlockSpec;
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix};
use ndarray::{Array1, Array2};

/// An unpenalized block with a dense design and the default gauge priority.
pub fn spec_from_dense(name: &str, design: Array2<f64>) -> ParameterBlockSpec {
    let n = design.nrows();
    ParameterBlockSpec {
        name: name.to_string(),
        design: DesignMatrix::Dense(DenseDesignMatrix::from(design)),
        offset: Array1::<f64>::zeros(n),
        ..ParameterBlockSpec::defaults()
    }
}

/// [`spec_from_dense`] with a gauge priority, for tests of which block keeps a shared direction.
pub fn spec_from_dense_with_priority(
    name: &str,
    design: Array2<f64>,
    priority: u8,
) -> ParameterBlockSpec {
    let mut s = spec_from_dense(name, design);
    s.gauge_priority = priority;
    s
}
