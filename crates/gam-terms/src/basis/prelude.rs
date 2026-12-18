pub(crate) use gam_linalg::faer_ndarray::FaerEigh;
use gam_linalg::faer_ndarray::{
    fast_ab, fast_abt, fast_ata, fast_atb, householder_r, rrqr_nullspace_basis,
    rrqr_nullspace_basis_with_cutoff, rrqr_with_permutation,
};

use gam_math::sparse_grid::CompensatedSum;

use crate::chunked_kernel_design::ChunkedKernelDesignOperator;
use gam_linalg::matrix::{
    CoefficientTransformOperator, DenseDesignOperator, DesignMatrix, LinearOperator,
};

use gam_math::special::{
    binomial_coefficient_f64 as binomial_f64,
    stable_polynomial_times_exp_neg as stable_nonnegative_poly_times_exp_neg,
};

use gam_runtime::resource::MatrixMaterializationError;

use gam_problem::RhoPrior;

use faer::Side;

use faer::sparse::SparseColMat;

use ndarray::parallel::prelude::*;

use ndarray::{
    Array, Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2, Axis,
    ShapeBuilder, s,
};

use rayon::prelude::*;

use serde::{Deserialize, Serialize};

use smallvec::{SmallVec, smallvec};

use std::collections::HashMap;

use std::collections::hash_map::DefaultHasher;

use std::hash::{Hash, Hasher};

use std::ops::Range;

use std::sync::Arc;
