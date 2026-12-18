//! Integration-test harness for gam-cli: every module here was a
//! standalone tests/*.rs crate and therefore its own link of gam-cli and
//! its dependency tree. One binary, same tests, same names.

// `#[cfg(test)]` tells clippy that helpers in these modules are test code.
#[cfg(test)]
mod latent_measure_request_document_2956;
#[cfg(test)]
mod latent_residual_cli_3016;
#[cfg(test)]
mod build_identity_version_3007;
#[cfg(test)]
mod cli_bad_input_contract;
#[cfg(test)]
mod criterion_absence_words_on_fit_lines_2627;
#[cfg(test)]
mod fit_data_boundary;
#[cfg(test)]
mod fit;
#[cfg(test)]
mod flattened_curve;
#[cfg(test)]
mod formula_dsl_surface;
#[cfg(test)]
mod frontend_payload_parity_2470;
#[cfg(test)]
mod partial_effect;
#[cfg(test)]
mod predict;
#[cfg(test)]
mod report_smooth_curve;
#[cfg(test)]
mod support;
#[cfg(test)]
mod saved_event_history;
#[cfg(test)]
mod survival;
