//! Integration-test harness for gam-solve: every module here was a
//! standalone tests/*.rs crate and therefore its own link of gam-solve and
//! its dependency tree. One binary, same tests, same names.

mod bug_hunt_psis_light_tail_nan_khat;
mod constrained_terminal_decrement_2668;
mod firth_nonuniform_prior_weights;
mod inner_fit_core_scaling;
mod issue_1017_resident_frame;
mod measured_span_2612;
mod penalty_logdet_fixed_geometry_2612;
mod penalty_pseudoinverse_range_classification_2730;
mod probe_2714_log_survival_accuracy;
mod public_library_surface_2829;
mod random_effect_sparse_matches_dense;
mod shared_dispersion_deviance_roundoff_2730_tests;
mod weighted_gaussian_measure;
