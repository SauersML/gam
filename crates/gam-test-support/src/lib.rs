//! What the tests of several crates share: derivative checks, designs and penalties with a
//! known property, coverage verdicts, seeded draws, the captured log, and the `gam` program.
//!
//! The crate stands above gam-problem and below the solver and the models, so their unit tests
//! can use it without compiling their own crate a second time.
//!
//! The unit tests of gam-linalg and gam-problem cannot use it. They compile their crate
//! separately, and what is built here has the types of the normal build.

pub mod calibration;
pub mod cli_harness;
mod linear_algebra;
pub mod log_capture;
pub mod numeric_derivative;
pub mod reference;
pub mod rng;
pub mod synthetic;

pub use gam_problem::test_support::binomial_location_scale_base_fixture;
pub use gam_runtime::test_support::install_diagnostic_logger;
pub use linear_algebra::{coefficient_difference_penalty, dense_to_upper_csc, no_densify_design};
pub use log_capture::{LogCapture, capture_logs};
pub use numeric_derivative::assert_matrix_derivativefd;
