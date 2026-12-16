//! Design matrices and the products a penalized fit needs from them.
//!
//! [`DesignMatrix`] is dense or sparse; a dense design may be a lazy operator
//! ([`DenseDesignOperator`]) that streams its rows. [`SymmetricMatrix`] holds
//! the Gram matrices they produce.

mod block_design;
mod coefficient_transform;
mod conditioned;
mod dense_design;
mod design;
mod embedded;
mod fingerprint;
mod gram;
mod kronecker;
mod materialize;
mod multi_channel;
mod operator;
mod random_effect;
mod reparam;
mod sparse_design;
mod sparse_factor;
mod sparse_hessian;
mod symmetric;
mod weights;
#[cfg(test)]
mod tests;

pub use crate::utils::PcgSolveInfo;
pub use block_design::{BlockDesignOperator, DesignBlock};
pub use coefficient_transform::CoefficientTransformOperator;
pub use conditioned::ConditionedDesign;
pub use dense_design::{DenseDesignMatrix, LazyDense, MaterializedDense};
pub use design::DesignMatrix;
pub use embedded::{DenseRightProductView, EmbeddedColumnBlock, EmbeddedSquareBlock};
pub use fingerprint::array2_bits_fingerprint;
pub use kronecker::{
    RowwiseKroneckerOperator, TensorProductDesignOperator, dense_rowwise_kronecker,
    upper_triangle_pair_from_index,
};
pub use multi_channel::MultiChannelOperator;
pub use operator::{DenseDesignOperator, FactorizedSystem, LinearOperator};
pub use random_effect::RandomEffectOperator;
pub use reparam::ReparamOperator;
pub use sparse_design::SparseDesignMatrix;
pub use sparse_factor::{SparseFactor, SparseFactorDesign};
pub use symmetric::{
    SymmetricMatrix, symmetrization_defect_2norm, symmetrize, symmetrize_in_place, xt_diag_x_signed,
};
pub use weights::{FiniteSignedWeightsView, PsdWeightsView, SignedWeightsArc, SignedWeightsView};

/// Typed error for the operations in this module.  All error sites in this
/// module construct a `MatrixError` variant; trait method bodies that still
/// return `Result<_, String>` convert via `From<MatrixError> for String` (which
/// is byte-equivalent to the prior `format!` / `to_string` payloads).
#[derive(Debug, Clone)]
pub enum MatrixError {
    /// Operand shapes (rows, columns, lengths) do not satisfy the operation's
    /// dimension contract.  Also covers integer-overflow in dimension products.
    DimensionMismatch { reason: String },
    /// Refused to materialize an operator-backed or sparse design to a dense
    /// `Array2<f64>` because the active `ResourcePolicy` (size cap or strict
    /// operator-only mode) forbids it.
    DensificationRefused { reason: String },
}

crate::impl_reason_error_boilerplate! {
    MatrixError {
        DimensionMismatch,
        DensificationRefused,
    }
}
