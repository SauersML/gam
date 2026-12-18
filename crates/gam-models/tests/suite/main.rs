//! Integration-test harness for gam-models: every module here was a
//! standalone tests/*.rs crate and therefore its own link of gam-models and
//! its dependency tree. One binary, same tests, same names.

// `#[cfg(test)]` tells clippy that helpers in these modules are test code.
#[cfg(test)]
mod adaptive_basis_resolution_3078;
#[cfg(test)]
mod adaptive_growth_certificate_3331;
#[cfg(test)]
mod bms_latent_conditional_residual_3016;
#[cfg(test)]
mod bms_learned_sigma_finite_law_3059;
#[cfg(test)]
mod bms_per_smooth_summary_2997;
#[cfg(test)]
mod bms_dropped_block_advisory;
#[cfg(test)]
mod bms_rigid_fit_keeps_its_surface;
#[cfg(test)]
mod bms_pooled_pilot_separation_3217;
#[cfg(test)]
mod bms_route_arming_3164;
#[cfg(test)]
mod bspline_nonzero_anchor_affine_2297;
#[cfg(test)]
mod comparable_criterion_units;
#[cfg(test)]
mod constrained_terms_are_enforced_or_refused;
#[cfg(test)]
mod default_basis_by_route_3149;
#[cfg(test)]
mod delayed_entry_smoothing_start_4589;
#[cfg(test)]
mod explicit_length_scale_pinned_every_family_3020;
#[cfg(test)]
mod firth_learned_length_scale;
#[cfg(test)]
mod fit_data_boundary;
#[cfg(test)]
mod frequency_weights_and_adaptive_tensors;
#[cfg(test)]
mod learned_link_likelihood;
#[cfg(test)]
mod multinomial_contracted_jeffreys_2612;
#[cfg(test)]
mod multinomial_dominated_face_2627;
#[cfg(test)]
mod multinomial_outer_derivatives_1082;
#[cfg(test)]
mod multinomial_predict_factor_levels;
#[cfg(test)]
mod multinomial_predictive_ratio_2612;
#[cfg(test)]
mod multinomial_row_weights_equal_repeated_rows;
#[cfg(test)]
mod multinomial_saved_model;
#[cfg(test)]
mod multinomial_separation_arming_2612;
#[cfg(test)]
mod penguin_species_2612;
#[cfg(test)]
mod negbin_theta_joint_certificate_3349;
#[cfg(test)]
mod noiseless_fits;
#[cfg(test)]
mod null_rail_outer_certify;
#[cfg(test)]
mod offset_shift;
#[cfg(test)]
mod poisson_chicago_like_refinement_3425;
#[cfg(test)]
mod production_row_program_policy;
#[cfg(test)]
mod solver_called_directly;
#[cfg(test)]
mod survival_reml_score;
#[cfg(test)]
mod survival_summary_block_offsets_3568;
#[cfg(test)]
mod warm_start_from;
#[cfg(test)]
mod weibull_survival_summary_3297;
#[cfg(test)]
mod basis_check_reads_each_curve;
#[cfg(test)]
mod saved_model_is_the_library_fit;
