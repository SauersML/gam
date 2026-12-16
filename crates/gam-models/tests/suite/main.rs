//! Integration-test harness for gam-models: every module here was a
//! standalone tests/*.rs crate and therefore its own link of gam-models and
//! its dependency tree. One binary, same tests, same names.

mod adaptive_basis_resolution_3078;
mod adaptive_growth_certificate_3331;
mod bms_finite_law_score_units_3231;
mod bms_generated_regressor_covariance_2943;
mod bms_latent_conditional_residual_3016;
mod bms_learned_sigma_finite_law_3059;
mod bms_per_smooth_summary_2997;
mod bms_rigid_fit_keeps_its_surface;
mod bms_route_arming_3164;
mod bms_pooled_pilot_separation_3217;
mod bspline_nonzero_anchor_affine_2297;
mod constrained_terms_are_enforced_or_refused;
mod default_basis_by_route_3149;
mod delayed_entry_smoothing_start_4589;
mod duchon_grid_fit_and_rotation_2319;
mod exact_gaussian_boundary_2663;
mod explicit_length_scale_pinned_every_family_3020;
mod fit_data_boundary;
mod frequency_weights_and_adaptive_tensors;
mod learned_link_likelihood;
mod multinomial_contracted_jeffreys_2612;
mod multinomial_covariance_mode_2612;
mod multinomial_dominated_face_2627;
mod multinomial_lambda_selection_561;
mod multinomial_parametric_penalty_2612;
mod multinomial_payload_matches_the_fit_2612;
mod multinomial_predict_factor_levels;
mod multinomial_predictive_ratio_2612;
mod multinomial_separation_arming_2612;
mod negbin_theta_joint_certificate_3349;
mod noiseless_fits;
mod null_rail_outer_certify;
mod offset_shift;
mod poisson_chicago_like_refinement_3425;
mod production_row_program_policy;
mod saved_model_is_the_library_fit;
mod standard_reml_outer_search_2817;
mod survival_reml_score;
mod survival_summary_block_offsets_3568;
mod two_level_label_response_and_row_floor;
mod warm_start_from;
mod weibull_survival_summary_3297;
mod binomial_outer_certificate_3305;
mod matern_gamma_surface_3236;
