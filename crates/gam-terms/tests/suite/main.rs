//! Integration-test harness for gam-terms: every module here was a
//! standalone tests/*.rs crate and therefore its own link of gam-terms and
//! its dependency tree. One binary, same tests, same names.

// `#[cfg(test)]` tells clippy that helpers in these modules are test code.
#[cfg(test)]
mod average_derivative_design;
#[cfg(test)]
mod basis_scale_recovery;
#[cfg(test)]
mod basis_storage_recovery;
#[cfg(test)]
mod duchon_axis_scales;
#[cfg(test)]
mod factor_by_level_null_ridge_replays_the_fit;
#[cfg(test)]
mod matern_aniso_structural_ridge_derivative_fd;
#[cfg(test)]
mod measure_jet_geometry;
#[cfg(test)]
mod new_row_predictions_do_not_depend_on_the_batch;
#[cfg(test)]
mod parametric_orthogonality_costs_no_dimension_2747;
#[cfg(test)]
mod pca_term_freezes_for_persistence_2627;
#[cfg(test)]
mod spatial_hybrid_recovery_2827;
