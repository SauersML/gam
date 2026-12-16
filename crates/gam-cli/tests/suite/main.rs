//! Integration-test harness for gam-cli: every module here was a
//! standalone tests/*.rs crate and therefore its own link of gam-cli and
//! its dependency tree. One binary, same tests, same names.

// `#[cfg(test)]` tells clippy that helpers in these modules are test code.
#[cfg(test)]
mod bug_hunt_all_zero_count_response_2255;
#[cfg(test)]
mod bug_hunt_compact_fit_result_drops_outer_certificate;
#[cfg(test)]
mod bug_hunt_expectile_cli_fit_aborts_on_frailty_guard;
#[cfg(test)]
mod bug_hunt_explicit_family_emits_wrong_inferred_family_note;
#[cfg(test)]
mod latent_measure_request_document_2956;
#[cfg(test)]
mod latent_residual_cli_3016;
#[cfg(test)]
mod bms_noise_offset_cli;
#[cfg(test)]
mod observation_interval_prior_weights_4479;
#[cfg(test)]
mod bug_hunt_predict_uncertainty_shifts_point_mean_for_curved_link;
#[cfg(test)]
mod bug_hunt_sas_link_finalize_inner_cap_leak;
#[cfg(test)]
mod build_identity_version_3007;
#[cfg(test)]
mod cli_bad_input_contract;
#[cfg(test)]
mod criterion_absence_words_on_fit_lines_2627;
#[cfg(test)]
mod fit_data_boundary;
mod fit_notes_on_request;
#[cfg(test)]
mod formula_dsl_surface;
#[cfg(test)]
mod frontend_payload_parity_2470;
#[cfg(test)]
mod joint_events_reload_2961;
#[cfg(test)]
mod regression_bspline_nonzero_anchor_pin_2297;
#[cfg(test)]
mod regression_predict_cli_surfaces_covariance_provenance;
#[cfg(test)]
mod regression_predict_uncertainty_point_mean_linear_link;
#[cfg(test)]
mod regression_separated_binomial_predict_round_trips_2273;
#[cfg(test)]
mod report_smooth_curve;
#[cfg(test)]
mod transformation_normal_prediction;
#[cfg(test)]
mod royston_parmar_survival_band_3560;
#[cfg(test)]
mod survival_predict_std_error_is_response_scale;
