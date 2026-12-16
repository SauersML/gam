//! Everything a family needs to implement and fit a [`CustomFamily`]: the trait
//! and its contract types from `gam-problem`, and the solvers from
//! `gam-custom-family`.

pub use gam_custom_family::validate_blockspecs;
pub use gam_custom_family::*;
pub use gam_problem::custom_family::*;
pub use gam_problem::{
    AdditiveBlockJacobian, BlockEffectiveJacobian, BlockWorkingSet, CustomFamilyError, EvalMode,
    FamilyChannelHessian, FamilyLinearizationState, ParameterBlockSpec, ParameterBlockState,
    PenaltyMatrix, PseudoLogdetMode,
};
