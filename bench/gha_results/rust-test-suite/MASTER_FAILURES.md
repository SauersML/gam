# MASTER_FAILURES

- Compile failures: **0**
- Workspace tests run: **9583** (every one of the 9583 runnable in the archive listing)
- Runtime test failures (FAIL/TIMEOUT/TERMINATING/LEAK): **63**
- Python test failures: **12**
- Forbidden runtime signatures seen: **1**
- Slow/timeout notices (#1393): **60**

Coverage:
- workspace shards: **MEASURED** (build `success`, matrix `failure`, 9583 tests, all 9583 the archive listing says are runnable)
- gam-pyffi unit tests: **MEASURED** (job `success`)
- Python parity and CLI checks: **MEASURED** (job `failure`)
- Python slow tests: **MEASURED** (job `failure`)

## Compile failures

_None._

## Runtime test failures

- **TERMINATING** `(─────────)` :: `gam::event_history_scaling the_fit_reports_its_cost_against_the_mark_count`
- **TIMEOUT** `gam::event_history_scaling` :: `the_fit_reports_its_cost_against_the_mark_count`
- **FAIL** `gam::fork_safety` :: `a_forked_child_fits_exactly_like_its_parent`
- **TERMINATING** `(─────────)` :: `gam::measure_jet_ctn_range_screen_2754 transformation_normal_entry_reaches_the_measure_jet_range_screen_2754`
- **TIMEOUT** `gam::measure_jet_ctn_range_screen_2754` :: `transformation_normal_entry_reaches_the_measure_jet_range_screen_2754`
- **FAIL** `gam::perf_scale` :: `misc::large_scale_perf_benchmark::large_scale_perf_mixed_three_smooths_n100k`
- **FAIL** `gam::pyffi` :: `optimization::warm_start_invariance_contract::fits_are_invariant_to_warm_start_cache_state_across_families`
- **FAIL** `gam-models::suite` :: `frequency_weights_and_adaptive_tensors::a_default_tensor_resolves_a_ridge_across_both_covariates`
- **FAIL** `gam-predict::flexible_binomial_response_scale_2748` :: `flexible_logit_saved_model_predicts_probabilities_2748`
- **FAIL** `gam::survival` :: `survival::sbc_survival_probability_band_coverage::survival_probability_band_covers_truth_at_nominal`
- **FAIL** `gam::survival` :: `survival::survival_marginal_slope_stall::survival_marginal_slope_pc_duchon_production_shape_fit_converges`
- **FAIL** `gam-models::suite` :: `frequency_weights_and_adaptive_tensors::a_default_tensor_grows_past_a_penalty_at_its_limit`
- **TERMINATING** `(───────)` :: `gam::inference misc::margslope_smallcondition_smoke::margslope_flex_small_good_condition_completes_quickly`
- **TIMEOUT** `gam::inference` :: `misc::margslope_smallcondition_smoke::margslope_flex_small_good_condition_completes_quickly`
- **FAIL** `gam::regressions` :: `smooths::smooth_extrapolation_axes_whole_class::radial_matern_reverts_to_mean_instead_of_freezing_at_the_boundary`
- **FAIL** `gam::survival` :: `survival::survival_marginal_slope_conditional_latent_2768::survival_marginal_slope_removes_the_conditional_latent_shift`
- **FAIL** `gam-linalg::spd_properties` :: `rank_deficient_inputs_are_rejected`
- **FAIL** `gam-models::quality_multinomial_penguins_2612` :: `gam_multinomial_classifies_penguin_species_at_least_as_well_as_nnet_on_real_data`
- **FAIL** `gam-predict::flexible_binomial_response_scale_2748` :: `flexible_probit_saved_model_predicts_probabilities_2748`
- **FAIL** `gam::identifiability` :: `misc::binary_outcome_bms_identifiability::binary_outcome_shape_bms_matern_fit_is_not_refused_by_identifiability_audit`
- **FAIL** `gam-cli::bin/gam` :: `cli_tests::cli_bernoulli_marginal_slope_fit_saves_covariance_so_default_predict_succeeds`
- **FAIL** `gam-models` :: `survival::latent::survival::tests_rho_domain_2902::latent_rho_domain_is_its_realized_blocks_domain_and_rails_at_switch_off_2902`
- **FAIL** `gam-predict` :: `topology_selection_tests::a_model_without_a_comparable_score_does_not_rank`
- **FAIL** `gam::inference` :: `misc::sbc_ridged_linear_term_score_size_curve::gaussian_null_ridged_linear_term_size_is_within_monte_carlo_error`
- **FAIL** `gam::regressions` :: `misc::owed_1376::aniso_matern_full_outer_loop_recovers_planted_signal_r2`
- **TERMINATING** `(───────)` :: `gam-models::survival_acceptance flex_blocks_predict_the_fit::flexible_blocks_predict_the_training_log_likelihood`
- **TIMEOUT** `gam-models::survival_acceptance` :: `flex_blocks_predict_the_fit::flexible_blocks_predict_the_training_log_likelihood`
- **TERMINATING** `(───────)` :: `gam::basis_smooth misc::aniso_population_calibration::aniso_demo_population_z_scores_are_equalized_for_iso_and_aniso`
- **TIMEOUT** `gam::basis_smooth` :: `misc::aniso_population_calibration::aniso_demo_population_z_scores_are_equalized_for_iso_and_aniso`
- **TERMINATING** `(───────)` :: `gam::basis_smooth smooths::smooth_term_lr_size_calibration::null_simulation_size_is_calibrated_small_n`
- **TIMEOUT** `gam::basis_smooth` :: `smooths::smooth_term_lr_size_calibration::null_simulation_size_is_calibrated_small_n`
- **FAIL** `gam::quality` :: `engine::custom_families::dirichlet_on_lavas_beats_a_constant_composition`
- **FAIL** `gam::regressions` :: `misc::owed_1376::aniso_matern_recovery_ablation_eta_direction_robust_across_penalty`
- **FAIL** `gam-models::survival_acceptance` :: `covariate_constant_slope_2930::separated_global_empirical_fit_certifies_its_finite_mode_3467`
- **FAIL** `gam-models::survival_acceptance` :: `margslope_face_criterion_fd_2894::survival_marginal_slope_face_criterion_derivatives_match_central_differences_2894`
- **TERMINATING** `(───────)` :: `gam-predict large_scale_reml_stress_tests::large_scale_reml_stress_main`
- **TIMEOUT** `gam-predict` :: `large_scale_reml_stress_tests::large_scale_reml_stress_main`
- **FAIL** `gam::manifolds` :: `manifolds::sphere_overresourced_small_n::sphere_harmonic_over_resourced_recovers_truth`
- **FAIL** `gam-models::survival_acceptance` :: `follow_up_varying_slope_2765::survival_marginal_slope_recovers_a_follow_up_varying_slope_2765`
- **TERMINATING** `(───────)` :: `gam::misc misc::bug_hunt_2301_diagnose_alo_multiclass_test::diagnose_alo_transformation_normal_matches_brute_force_loo_2301`
- **TIMEOUT** `gam::misc` :: `misc::bug_hunt_2301_diagnose_alo_multiclass_test::diagnose_alo_transformation_normal_matches_brute_force_loo_2301`
- **FAIL** `gam::perf_scale` :: `smooths::sparse_data_smooth_fit::sparse_30_points_sin2_recovers_oscillations`
- **TERMINATING** `(───────)` :: `gam-models transformation_normal::kappa_exact_joint_fd_tests::ctn_exact_joint_gradient_matches_fd_duchon_linear_power2`
- **TIMEOUT** `gam-models` :: `transformation_normal::kappa_exact_joint_fd_tests::ctn_exact_joint_gradient_matches_fd_duchon_linear_power2`
- **FAIL** `gam::basis_smooth` :: `smooths::factor_smooths_formula::a_sum_to_zero_smooth_beside_a_line_ignores_the_names_of_the_levels`
- **FAIL** `gam::basis_smooth` :: `smooths::matern_all_nu_sweep_diagnose::matern_all_nu_values_fit_reasonably`
- **TERMINATING** `(───────)` :: `gam::survival survival::survival_marginal_slope_shared_smooth::shared_smooth_with_link_wiggles_fits_at_full_width`
- **TIMEOUT** `gam::survival` :: `survival::survival_marginal_slope_shared_smooth::shared_smooth_with_link_wiggles_fits_at_full_width`
- **FAIL** `gam-cli::bin/gam` :: `cli_tests::survival_integration_small_dataset_converges`
- **FAIL** `gam-models` :: `inference::model_payload_builders::standard_payload_penalty_topology_tests::flexible_fit_payload_uses_the_full_six_plus_eleven_penalty_topology_2748`
- **FAIL** `gam::basis_smooth` :: `smooths::matern_high_frequency_init::matern_default_does_not_collapse_on_sin8`
- **TERMINATING** `(───────)` :: `gam::inference misc::margslope_flex_large_scale_repro::flex_full_outer_completes_under_budget_683`
- **TIMEOUT** `gam::inference` :: `misc::margslope_flex_large_scale_repro::flex_full_outer_completes_under_budget_683`
- **TERMINATING** `(───────)` :: `gam::regressions misc::bms_residual_repair_2924::residual_block_recovers_beta_and_approaches_the_oracle_repair_value`
- **TIMEOUT** `gam::regressions` :: `misc::bms_residual_repair_2924::residual_block_recovers_beta_and_approaches_the_oracle_repair_value`
- **FAIL** `gam::regressions` :: `survival::survival_surface_independent_of_predict_exit::survival_surface_is_independent_of_prediction_exit_placeholder`
- **FAIL** `gam::survival` :: `survival::sbc_survival_prediction_se_coverage::survival_posterior_mean_se_covers_true_survival_probability_at_nominal`
- **TERMINATING** `(───────)` :: `gam::survival survival::survival_marginal_slope_shared_smooth::shared_smooth_with_link_wiggles_needs_few_inner_cycles_979`
- **TIMEOUT** `gam::survival` :: `survival::survival_marginal_slope_shared_smooth::shared_smooth_with_link_wiggles_needs_few_inner_cycles_979`
- **FAIL** `gam-cli::bin/gam` :: `cli_tests::survival_location_scale_linear_location_linkwiggle_saves_and_predicts_3006`
- **FAIL** `gam-models` :: `inference::model_payload_builders::standard_payload_penalty_topology_tests::flexible_probit_payload_preserves_its_binomial_response_scale_2748`
- **TERMINATING** `(───────)` :: `gam-models transformation_normal::kappa_exact_joint_fd_tests::ctn_exact_joint_gradient_matches_fd_duchon_order0_power9`
- **TIMEOUT** `gam-models` :: `transformation_normal::kappa_exact_joint_fd_tests::ctn_exact_joint_gradient_matches_fd_duchon_order0_power9`

## Python test failures

- **FAIL** `gam::pyffi` :: `families::python_rust_ffi_parity_gaussian_linear::python_rust_ffi_parity_gaussian_exact_fit_has_no_criterion`
- **FAIL** `gam::pyffi` :: `families::python_rust_ffi_parity_gaussian_linear::python_rust_ffi_parity_gaussian_linear_case`
- **ABORT** `python::tests/test_smooth_lr_pvalue_calibration` :: `test_smooth_lr_is_sized_and_keeps_its_power[binomial_n400]`
- **FAIL** `python::tests/test_basis_check_pvalue_calibration` :: `test_basis_check_is_uniform_under_an_adequate_basis[binomial-low-rate]`
- **FAIL** `python::tests/test_basis_check_pvalue_calibration` :: `test_basis_check_is_uniform_under_an_adequate_basis[poisson-low-count]`
- **FAIL** `python::tests/test_smooth_lr_pvalue_calibration` :: `test_smooth_lr_is_sized_and_keeps_its_power[gaussian_n60]`
- **ABORT** `python::tests/test_smooth_lr_pvalue_calibration` :: `test_smooth_lr_is_sized_and_keeps_its_power[poisson_n200]`
- **FAIL** `python::tests/test_survival_marginal_slope_large_scale_hard` :: `test_survival_marginal_slope_large_scale_startup_seeds_do_not_all_reject`
- **ABORT** `python::tests/test_smooth_lr_pvalue_calibration` :: `test_smooth_lr_is_sized_and_keeps_its_power[gaussian_n200]`
- **FAIL** `python::tests/test_python_api` :: `test_sklearn_classifier_roundtrip`
- **FAIL** `python::tests/test_python_api` :: `test_transformation_normal_returns_its_observation_interval`
- **FAIL** `python::tests/test_python_api` :: `test_survival_marginal_slope_weibull_n3000_returns_under_60s`

## Forbidden runtime-error signatures

- no candidate seeds passed outer startup validation

## Slow / timeout attribution (#1393)

- SLOW `(─────────)` :: `gam::event_history_scaling the_fit_reports_its_cost_against_the_mark_count`
- TERMINATING `(─────────)` :: `gam::event_history_scaling the_fit_reports_its_cost_against_the_mark_count`
- TIMEOUT `gam::event_history_scaling` :: `the_fit_reports_its_cost_against_the_mark_count`
- SLOW `(─────────)` :: `gam::measure_jet_ctn_range_screen_2754 transformation_normal_entry_reaches_the_measure_jet_range_screen_2754`
- TERMINATING `(─────────)` :: `gam::measure_jet_ctn_range_screen_2754 transformation_normal_entry_reaches_the_measure_jet_range_screen_2754`
- TIMEOUT `gam::measure_jet_ctn_range_screen_2754` :: `transformation_normal_entry_reaches_the_measure_jet_range_screen_2754`
- SLOW `(─────────)` :: `gam-cli::bin/gam cli_tests::survival_location_scale_linear_pc_log_scale_large_frame_predicts_bands_3038`
- SLOW `(─────────)` :: `gam-models bms::residual_repair_kernel::row_covariance_cache_tests::row_covariance_cache_is_the_fresh_recompute_after_an_escalated_fit`
- SLOW `gam-cli::bin/gam` :: `cli_tests::survival_location_scale_linear_pc_log_scale_large_frame_predicts_bands_3038`
- SLOW `gam-models` :: `bms::residual_repair_kernel::row_covariance_cache_tests::row_covariance_cache_is_the_fresh_recompute_after_an_escalated_fit`
- SLOW `(───────)` :: `gam::survival survival::survival_marginal_slope_stall::survival_marginal_slope_pc_duchon_production_shape_fit_converges`
- SLOW `(───────)` :: `gam::inference misc::margslope_smallcondition_smoke::margslope_flex_small_good_condition_completes_quickly`
- TERMINATING `(───────)` :: `gam::inference misc::margslope_smallcondition_smoke::margslope_flex_small_good_condition_completes_quickly`
- TIMEOUT `gam::inference` :: `misc::margslope_smallcondition_smoke::margslope_flex_small_good_condition_completes_quickly`
- SLOW `(───────)` :: `gam-models::quality_multinomial_penguins_2612 gam_multinomial_classifies_penguin_species_at_least_as_well_as_nnet_on_real_data`
- SLOW `(───────)` :: `gam::basis_smooth smooths::smooth_term_lr_size_calibration::exhaustive_null_simulation_size_grid`
- SLOW `gam::basis_smooth` :: `smooths::smooth_term_lr_size_calibration::exhaustive_null_simulation_size_grid`
- SLOW `(───────)` :: `gam::basis_smooth smooths::smooth_term_lr_size_calibration::gaussian_null_size_is_calibrated_where_the_expansion_is_exact_2672`
- SLOW `(───────)` :: `gam-models::survival_acceptance flex_blocks_predict_the_fit::flexible_blocks_predict_the_training_log_likelihood`
- TERMINATING `(───────)` :: `gam-models::survival_acceptance flex_blocks_predict_the_fit::flexible_blocks_predict_the_training_log_likelihood`
- TIMEOUT `gam-models::survival_acceptance` :: `flex_blocks_predict_the_fit::flexible_blocks_predict_the_training_log_likelihood`
- SLOW `gam::basis_smooth` :: `smooths::smooth_term_lr_size_calibration::gaussian_null_size_is_calibrated_where_the_expansion_is_exact_2672`
- SLOW `(───────)` :: `gam::basis_smooth misc::aniso_population_calibration::aniso_demo_population_z_scores_are_equalized_for_iso_and_aniso`
- TERMINATING `(───────)` :: `gam::basis_smooth misc::aniso_population_calibration::aniso_demo_population_z_scores_are_equalized_for_iso_and_aniso`
- TIMEOUT `gam::basis_smooth` :: `misc::aniso_population_calibration::aniso_demo_population_z_scores_are_equalized_for_iso_and_aniso`
- SLOW `(───────)` :: `gam::basis_smooth smooths::smooth_term_lr_size_calibration::null_simulation_size_is_calibrated_small_n`
- TERMINATING `(───────)` :: `gam::basis_smooth smooths::smooth_term_lr_size_calibration::null_simulation_size_is_calibrated_small_n`
- TIMEOUT `gam::basis_smooth` :: `smooths::smooth_term_lr_size_calibration::null_simulation_size_is_calibrated_small_n`
- SLOW `(───────)` :: `gam-models::suite bspline_nonzero_anchor_affine_2297::a_competing_risks_fit_carries_the_fixed_part_of_an_anchored_smooth`
- SLOW `(───────)` :: `gam-predict large_scale_reml_stress_tests::large_scale_reml_stress_main`
- TERMINATING `(───────)` :: `gam-predict large_scale_reml_stress_tests::large_scale_reml_stress_main`
- TIMEOUT `gam-predict` :: `large_scale_reml_stress_tests::large_scale_reml_stress_main`
- SLOW `gam-models::suite` :: `bspline_nonzero_anchor_affine_2297::a_competing_risks_fit_carries_the_fixed_part_of_an_anchored_smooth`
- SLOW `(───────)` :: `gam-event-history tests::a_risk_set_centred_fit_reads_its_baseline_as_the_marginal_incidence`
- SLOW `gam-event-history` :: `tests::a_risk_set_centred_fit_reads_its_baseline_as_the_marginal_incidence`
- SLOW `(───────)` :: `gam::misc misc::bug_hunt_2301_diagnose_alo_multiclass_test::diagnose_alo_transformation_normal_matches_brute_force_loo_2301`
- TERMINATING `(───────)` :: `gam::misc misc::bug_hunt_2301_diagnose_alo_multiclass_test::diagnose_alo_transformation_normal_matches_brute_force_loo_2301`
- TIMEOUT `gam::misc` :: `misc::bug_hunt_2301_diagnose_alo_multiclass_test::diagnose_alo_transformation_normal_matches_brute_force_loo_2301`
- SLOW `(───────)` :: `gam-models transformation_normal::kappa_exact_joint_fd_tests::ctn_exact_joint_gradient_matches_fd_duchon_linear_power2`
- TERMINATING `(───────)` :: `gam-models transformation_normal::kappa_exact_joint_fd_tests::ctn_exact_joint_gradient_matches_fd_duchon_linear_power2`
- TIMEOUT `gam-models` :: `transformation_normal::kappa_exact_joint_fd_tests::ctn_exact_joint_gradient_matches_fd_duchon_linear_power2`
- SLOW `(───────)` :: `gam::misc misc::residual_cascade_auto_route_quality::past_cliff_fit_from_formula_propagates_refinement_proof_capacity`
- SLOW `(───────)` :: `gam::regressions misc::bms_residual_repair_2924::residual_block_anchors_on_a_declared_skewed_score_law`
- SLOW `(───────)` :: `gam::survival survival::survival_marginal_slope_shared_smooth::shared_smooth_with_link_wiggles_fits_at_full_width`
- TERMINATING `(───────)` :: `gam::survival survival::survival_marginal_slope_shared_smooth::shared_smooth_with_link_wiggles_fits_at_full_width`
- TIMEOUT `gam::survival` :: `survival::survival_marginal_slope_shared_smooth::shared_smooth_with_link_wiggles_fits_at_full_width`
- SLOW `gam::misc` :: `misc::residual_cascade_auto_route_quality::past_cliff_fit_from_formula_propagates_refinement_proof_capacity`
- SLOW `gam::regressions` :: `misc::bms_residual_repair_2924::residual_block_anchors_on_a_declared_skewed_score_law`
- SLOW `(───────)` :: `gam::inference misc::margslope_flex_large_scale_repro::flex_full_outer_completes_under_budget_683`
- TERMINATING `(───────)` :: `gam::inference misc::margslope_flex_large_scale_repro::flex_full_outer_completes_under_budget_683`
- TIMEOUT `gam::inference` :: `misc::margslope_flex_large_scale_repro::flex_full_outer_completes_under_budget_683`
- SLOW `(───────)` :: `gam::regressions misc::bms_residual_repair_2924::residual_block_recovers_beta_and_approaches_the_oracle_repair_value`
- TERMINATING `(───────)` :: `gam::regressions misc::bms_residual_repair_2924::residual_block_recovers_beta_and_approaches_the_oracle_repair_value`
- TIMEOUT `gam::regressions` :: `misc::bms_residual_repair_2924::residual_block_recovers_beta_and_approaches_the_oracle_repair_value`
- SLOW `(───────)` :: `gam::survival survival::survival_marginal_slope_shared_smooth::shared_smooth_with_link_wiggles_needs_few_inner_cycles_979`
- TERMINATING `(───────)` :: `gam::survival survival::survival_marginal_slope_shared_smooth::shared_smooth_with_link_wiggles_needs_few_inner_cycles_979`
- TIMEOUT `gam::survival` :: `survival::survival_marginal_slope_shared_smooth::shared_smooth_with_link_wiggles_needs_few_inner_cycles_979`
- SLOW `(───────)` :: `gam-models transformation_normal::kappa_exact_joint_fd_tests::ctn_exact_joint_gradient_matches_fd_duchon_order0_power9`
- TERMINATING `(───────)` :: `gam-models transformation_normal::kappa_exact_joint_fd_tests::ctn_exact_joint_gradient_matches_fd_duchon_order0_power9`
- TIMEOUT `gam-models` :: `transformation_normal::kappa_exact_joint_fd_tests::ctn_exact_joint_gradient_matches_fd_duchon_order0_power9`

