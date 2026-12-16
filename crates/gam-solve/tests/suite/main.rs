//! Integration-test harness for gam-solve: every module here was a
//! standalone tests/*.rs crate and therefore its own link of gam-solve and
//! its dependency tree. One binary, same tests, same names.

// `#[cfg(test)]` tells clippy that helpers in these modules are test code.
// `#[cfg(test)]` tells clippy that helpers in these modules are test code.
// `#[cfg(test)]` tells clippy that helpers in these modules are test code.
#[cfg(test)]
mod constrained_terminal_decrement_2668;
#[cfg(test)]
mod firth_nonuniform_prior_weights;
#[cfg(test)]
mod measured_span_2612;
#[cfg(test)]
mod penalty_logdet_fixed_geometry_2612;
#[cfg(test)]
mod penalty_pseudoinverse_range_classification_2730;
#[cfg(test)]
mod probe_2714_log_survival_accuracy;
#[cfg(test)]
mod public_library_surface_2829;
#[cfg(test)]
mod random_effect_sparse_matches_dense;
#[cfg(test)]
mod weighted_gaussian_measure;
