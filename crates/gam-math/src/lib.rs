pub mod bivariate_normal;
pub mod categorical;
mod double_double;
/// The row kernel of the generic exponential-dispersion family: any variance
/// function with any inverse link.
pub mod edm_row;
pub mod fast_channel;
pub mod fractional_rank;
pub mod gaussian_reciprocal;
mod jet_algebra;
pub mod jet_partitions;
pub mod jet_scalar;
pub mod jet_tower;
pub mod nested_dual;
/// The speed-gate harness (#932): paired, interleaved, order-randomised timing,
/// so that a gate can tell a regression from a busy machine. It ships in this
/// library because the integration tests of other crates measure with it, and
/// a `#[cfg(test)]` item cannot cross a crate boundary.
pub mod paired_timing;
mod polygamma;
pub mod probability;
pub mod quadrature;
pub mod quantile;
pub mod roundoff;
pub mod score_opt;
pub mod sparse_grid;
pub mod special;

#[cfg(test)]
mod edm_row_oracle_tests;
#[cfg(test)]
mod jet_gamma_oracle_tests;
#[cfg(test)]
mod jet_poisson_oracle_tests;
