//! Integration-test harness for gam-terms: every module here was a
//! standalone tests/*.rs crate and therefore its own link of gam-terms and
//! its dependency tree. One binary, same tests, same names.

mod average_derivative_design;
mod basis_scale_recovery;
mod basis_storage_recovery;
mod duchon_axis_scales;
mod factor_by_level_null_ridge_replays_the_fit;
mod matern_aniso_structural_ridge_derivative_fd;
mod measure_jet_geometry;
mod new_row_predictions_do_not_depend_on_the_batch;
mod parametric_orthogonality_costs_no_dimension_2747;
mod pca_term_freezes_for_persistence_2627;
mod spatial_hybrid_recovery_2827;
