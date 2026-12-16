//! The one formula fit: parse, materialize, fit, certify, save.
//!
//! [`fit_from_formula_with_notes`] returns the fit and [`fit_formula_to_payload`]
//! returns the model that fit saves. Both run the same steps on the same rows
//! under the same resolved configuration, so what a caller saves is what the
//! library fitted. A family supplies its materializer, its fit and its payload
//! adapter; everything between them is here.

use super::*;
use crate::inference::model::FittedModelPayload;
use crate::inference::model_payload_builders::{
    StandardPayloadInputs, apply_request_metadata, assemble_residual_cascade_payload,
    assemble_spline_scan_payload, assemble_standard_payload, payload_for_bernoulli_marginal_slope,
    payload_for_binomial_location_scale, payload_for_dispersion_location_scale,
    payload_for_gaussian_location_scale, payload_for_joint_expectile, payload_for_latent_binary,
    payload_for_latent_survival, payload_for_survival_location_scale,
    payload_for_survival_marginal_slope, payload_for_survival_transformation,
    payload_for_transformation_normal,
};
use crate::survival::construction::SavedSurvivalTimeBasis;
use gam_problem::custom_family::WarmStartOutcome;
use gam_problem::FailureCategory;

/// A fitted formula, with what the fit reported on the way.
pub struct FormulaFitResult {
    /// The formula that was fitted: the caller's, with an automatic `.` term
    /// expanded.
    pub formula: String,
    pub result: FitResult,
    pub inference_notes: FitNotes,
    /// Scalar terms the training rows could not identify, removed before the fit.
    pub unidentified_scalar_terms: Vec<UnidentifiedScalarTerm>,
    saved: RequestFacts,
}

/// What a saved model records about the request it fitted and the fitted result
/// does not carry.
#[derive(Default)]
struct RequestFacts {
    link: Option<InverseLink>,
    frailty: Option<FrailtySpec>,
    /// The time basis the fit was materialized on, so the saved model names that
    /// basis and anchor instead of deriving them a second time (#2470).
    survival_time_basis: Option<SavedSurvivalTimeBasis>,
    /// The columns of the first smooth: the whole model of an exact fast path.
    smooth_columns: Vec<usize>,
}

impl RequestFacts {
    fn of(request: &FitRequest<'_>, survival_time_basis: Option<SavedSurvivalTimeBasis>) -> Self {
        let mut facts = Self {
            survival_time_basis,
            ..Self::default()
        };
        match request {
            FitRequest::Standard(request) => {
                if let Some(smooth) = request.spec.smooth_terms.first() {
                    facts.smooth_columns = smooth.basis.structural_feature_cols();
                }
            }
            FitRequest::BinomialLocationScale(request) => {
                facts.link = Some(request.spec.link_kind.clone());
            }
            FitRequest::BernoulliMarginalSlope(request) => {
                facts.link = Some(request.spec.base_link.clone());
                facts.frailty = Some(request.spec.frailty.clone());
            }
            FitRequest::SurvivalMarginalSlope(request) => {
                facts.frailty = Some(request.spec.frailty.clone());
            }
            FitRequest::LatentSurvival(request) => facts.frailty = Some(request.frailty.clone()),
            FitRequest::LatentBinary(request) => facts.frailty = Some(request.frailty.clone()),
            FitRequest::GaussianLocationScale(_)
            | FitRequest::DispersionLocationScale(_)
            | FitRequest::SurvivalLocationScale(_)
            | FitRequest::SurvivalTransformation(_)
            | FitRequest::TransformationNormal(_) => {}
        }
        facts
    }
}

pub fn fit_from_formula(
    formula: &str,
    data: &Dataset,
    config: &FitConfig,
) -> Result<FitResult, WorkflowError> {
    fit_from_formula_with_notes(formula, data, config).map(|fitted| fitted.result)
}

/// Fit a formula and return the result with its advisories. An automatic `.`
/// term is expanded against `data` first; its notes lead the returned ones.
pub fn fit_from_formula_with_notes(
    formula: &str,
    data: &Dataset,
    config: &FitConfig,
) -> Result<FormulaFitResult, WorkflowError> {
    on_training_rows(data, config, |rows, config| fit_formula(formula, rows, config))
}

/// Fit a formula and return the model it saves.
pub fn fit_formula_to_payload(
    formula: String,
    data: &Dataset,
    config: &FitConfig,
) -> Result<FittedModelPayload, WorkflowError> {
    on_training_rows(data, config, |rows, config| {
        fit_formula(&formula, rows, config)?.into_payload(rows, config)
    })
}

/// Fit a standard formula on its provisioned default bases, with the realized design its
/// saved model predicts through.
///
/// For a caller that fits its own coefficients on a scalar model's design. No resolution
/// loop grows a basis from this fit's response, and no scan or cascade route replaces the
/// finite design. The rows of `dataset` are fitted as given
/// ([`drop_zero_weight_rows`] is the caller's).
pub fn fit_provisioned_standard_formula(
    formula: String,
    dataset: &Dataset,
    fit_config: &FitConfig,
) -> Result<(TermCollectionDesign, FittedModelPayload), WorkflowError> {
    let not_standard = || WorkflowError::SchemaMismatch {
        reason: "expected a standard formula model".to_string(),
    };
    gam_runtime::parallel::install(|| {
        let materialized = materialize(&formula, dataset, fit_config)?;
        let FitRequest::Standard(request) = materialized.request else {
            return Err(not_standard());
        };
        // This fit would hold the constraint, the caller's own would not.
        TermCollectionSpec::refuse_constrained_terms("a response-geometry fit", [&request.spec])
            .map_err(|reason| WorkflowError::InvalidConfig { reason })?;
        let FitResult::Standard(result) = fit_model(FitRequest::Standard(request))? else {
            return Err(not_standard());
        };
        let design = result.design.clone();
        let mut payload = assemble_standard_payload(StandardPayloadInputs {
            formula,
            dataset,
            fit_config,
            result,
        })?;
        payload.unidentified_scalar_terms = materialized.unidentified_scalar_terms;
        apply_request_metadata(&mut payload, fit_config, materialized.inference_notes);
        Ok((design, payload))
    })
}

/// Run a fit on a worker of the process pool, on the rows that carry weight and
/// under the resolved configuration.
fn on_training_rows<T: Send>(
    data: &Dataset,
    config: &FitConfig,
    fit: impl FnOnce(&Dataset, &FitConfig) -> Result<T, WorkflowError> + Send,
) -> Result<T, WorkflowError> {
    let config = resolved(config)?;
    let rows = drop_zero_weight_rows(data, &config)?;
    gam_runtime::parallel::install(|| fit(&rows, &config))
}

fn fit_formula(
    formula: &str,
    data: &Dataset,
    config: &FitConfig,
) -> Result<FormulaFitResult, WorkflowError> {
    let automatic = expand_automatic_fit_formula(formula, data, config)?;
    let mut fitted = if config.ctn_stage1.is_some() || config.frozen_ctn.is_some() {
        fit_ctn(automatic.formula, data, config)?
    } else {
        fit_to_certified_resolution(automatic.formula, data, config)?
    };
    // The expansion is an advisory: the fitted formula is not the literal one.
    fitted.inference_notes.advisories.splice(0..0, automatic.notes);
    Ok(fitted)
}

/// A CTN chain saves its outcome model with the score transform inside it. The
/// outcome fit takes the warm start through its configuration and says what its
/// searches did with it; the stage-1 fits never receive it.
fn fit_ctn(
    formula: String,
    data: &Dataset,
    config: &FitConfig,
) -> Result<FormulaFitResult, WorkflowError> {
    let payload = crate::inference::ctn::fit_chain(formula.clone(), data, config)?;
    Ok(FormulaFitResult {
        formula,
        inference_notes: FitNotes {
            advisories: payload.inference_notes.clone(),
            informational: payload.informational_notes.clone(),
        },
        unidentified_scalar_terms: payload.unidentified_scalar_terms.clone(),
        saved: RequestFacts::default(),
        result: FitResult::Ctn(Box::new(payload)),
    })
}

/// Fit at the adaptive structural start and grow the basis while the evidence
/// certifies a larger one. This is the one owner of that loop; a raw
/// [`materialize`] caller gets the ordinary fully provisioned basis.
fn fit_to_certified_resolution(
    formula: String,
    data: &Dataset,
    config: &FitConfig,
) -> Result<FormulaFitResult, WorkflowError> {
    if config.warm_start.is_some() && expectile_levels_for_config(config)?.is_some() {
        return Err(warm_start_refused("an expectile fit"));
    }
    let start = FitConfig {
        adaptive_resolution: Some(Vec::new()),
        ..config.clone()
    };
    let first = fit_once(&formula, data, &start)?;
    let mut fitted = finish_adaptive_spatial_fit(&formula, data, start, first)?;
    report_warm_start(config, &mut fitted.inference_notes)?;
    Ok(fitted)
}

fn warm_start_refused(route: &'static str) -> WorkflowError {
    WorkflowError::WarmStartRefused {
        refusal: WarmStartRefusal::NoSearchTakesIt { route },
    }
}

/// Say what the fit did with the caller's warm start. A route whose outer driver
/// never received the point fitted cold, which is not what the caller asked for.
fn report_warm_start(config: &FitConfig, notes: &mut FitNotes) -> Result<(), WorkflowError> {
    let Some(warm_start) = config.warm_start.as_ref() else {
        return Ok(());
    };
    match warm_start.recorded() {
        None => return Err(warm_start_refused("this fit's route")),
        Some(WarmStartOutcome::Resumed) => notes.inform(
            "warm_start_from: resumed from the model's certified point (same inputs)".to_string(),
        ),
        Some(WarmStartOutcome::JoinedMultistart) => notes.inform(
            "warm_start_from: the model's certified point joined the multistart as one more seed \
             (other inputs)"
                .to_string(),
        ),
        Some(WarmStartOutcome::NotUsed(reason)) => notes.advise(format!(
            "warm_start_from: the model's certified point was not used: {reason}"
        )),
    }
    Ok(())
}

/// Materialize and fit a formula at the basis resolution `config` names.
pub(super) fn fit_once(
    formula: &str,
    data: &Dataset,
    config: &FitConfig,
) -> Result<FormulaFitResult, WorkflowError> {
    if let Some(levels) = expectile_levels_for_config(config)? {
        return fit_expectile(formula, data, config, levels);
    }
    let MaterializedModel {
        request,
        mut inference_notes,
        unidentified_scalar_terms,
        survival_time_basis,
    } = materialize_resolved(formula, data, config, false)?;
    let saved = RequestFacts::of(&request, survival_time_basis);
    let result = match request {
        FitRequest::Standard(request) => fit_standard(request, &mut inference_notes)?,
        request => fit_model(request)?,
    };
    Ok(FormulaFitResult {
        formula: formula.to_string(),
        result,
        inference_notes,
        unidentified_scalar_terms,
        saved,
    })
}

/// Expectile regression (Newey–Powell asymmetric least squares) is an outer
/// driver around the Gaussian fit the same formula materializes: one level is a
/// LAWS fit, several are one joint non-crossing location-scale fit.
fn fit_expectile(
    formula: &str,
    data: &Dataset,
    config: &FitConfig,
    levels: Vec<f64>,
) -> Result<FormulaFitResult, WorkflowError> {
    // The materializer below sees the inner Gaussian family, so the family the
    // caller named is checked here.
    let response = parse_formula(formula)?.response;
    let survival = parse_surv_response(&response)?.is_some()
        || parse_surv_interval_response(&response)?.is_some();
    refuse_family_of_the_other_response(config, survival)?;
    if config.frailty.is_active() {
        return Err(WorkflowError::InvalidConfig {
            reason: "expectile regression does not support frailty; use a survival/frailty-aware family instead"
                .to_string(),
        });
    }
    let noise_formula = match levels.as_slice() {
        [_] => config.noise_formula.clone(),
        _ => Some(expectile_noise_formula(formula, config)?),
    };
    let gaussian = FitConfig {
        family: Some("gaussian".to_string()),
        link: Some("identity".to_string()),
        expectile_tau: None,
        frailty: FrailtySpec::None,
        noise_formula,
        ..config.clone()
    };
    let mat = materialize_resolved(formula, data, &gaussian, false)?;
    let result = match levels.as_slice() {
        [tau] => FitResult::Standard(fit_expectile_laws(mat.request, *tau)?),
        _ => FitResult::ExpectileLocationScale(fit_expectile_location_scale(mat.request, levels)?),
    };
    Ok(FormulaFitResult {
        formula: formula.to_string(),
        result,
        inference_notes: mat.inference_notes,
        unidentified_scalar_terms: mat.unidentified_scalar_terms,
        saved: RequestFacts::default(),
    })
}

/// Fit a standard request by the first exact route its shape admits, else by
/// REML/LAML, and measure the fitted bases (#2774).
fn fit_standard(
    request: StandardFitRequest<'_>,
    notes: &mut FitNotes,
) -> Result<FitResult, WorkflowError> {
    // The residual cascade (#1032) is a different estimator from the dense
    // model, so whether the dense model reproduces `y` exactly is not its
    // question, and asking would build the n×p design the cascade exists to
    // avoid (#3472). Only a constant response, whose exactness needs no design,
    // is decided ahead of it.
    let cascade = residual_cascade_fast_path(&request);
    let mut realized_design = None;
    let mut exact = None;
    if cascade.is_none() || gaussian_response_is_constant(&request) {
        match try_deterministic_gaussian_standard_fit(&request)? {
            GaussianStandardRoute::Exact(fit) => exact = Some(fit),
            GaussianStandardRoute::Iterative(design) => realized_design = design,
        }
    }
    if exact.is_none() {
        // The scan is the dense model's own posterior at O(n) per λ-trial
        // (#1030). A refusal of either selected route is the fit's error: the
        // dense estimator never stands in for it silently.
        if let Some(inputs) = spline_scan_fast_path(&request) {
            return gam_solve::spline_scan::fit_spline_scan(
                &inputs.x,
                &inputs.y,
                &inputs.w,
                inputs.order,
            )
            .map(FitResult::SplineScan)
            .map_err(spline_scan_failure);
        }
        if let Some(inputs) = cascade {
            notes.advise(format!(
                "fitted by the multiresolution residual cascade, a different basis from the \
                 radial smooth in the formula: the dense design of {} rows does not fit the \
                 memory budget. Set centers= to fit the radial smooth",
                inputs.y.len()
            ));
            let coords: Vec<&[f64]> = inputs.coords.iter().map(Vec::as_slice).collect();
            return gam_solve::residual_cascade::fit_residual_cascade(
                &coords,
                &inputs.y,
                &inputs.w,
                &inputs.metric,
                inputs.sobolev_s,
            )
            .map(FitResult::ResidualCascade)
            .map_err(residual_cascade_failure);
        }
    }

    // The basis measurement reads the covariates, response and weights the fit
    // consumed. All three are handles, so this copies no data.
    let frame = request.data.clone();
    let y = Arc::clone(&request.y);
    let prior_weights = Arc::clone(&request.weights);
    let canonical_family = drivers::basis_adequacy_canonical_family(
        &request.family,
        request.wiggle.is_some(),
        request.latent_coord.is_some(),
    );
    let mut fit = match exact {
        Some(fit) => fit,
        None => fit_standard_past_exact_gaussian_boundary(request, realized_design)?,
    };
    let tests = drivers::variance_component_test_records(&fit.design, &fit.fit);
    fit.fit.artifacts.random_effect_tests = tests.random_effect;
    fit.fit.artifacts.linear_term_tests = tests.linear_term;
    fit.basis_adequacy = drivers::basis_adequacy_report(
        frame.view(),
        &fit.design,
        &fit.resolvedspec,
        &fit.fit,
        &drivers::BasisAdequacyResponse {
            y: y.view(),
            prior_weights: prior_weights.view(),
            canonical_family,
        },
    );
    notes
        .advisories
        .extend(drivers::basis_adequacy_notes(&fit.basis_adequacy));
    Ok(FitResult::Standard(fit))
}

impl FormulaFitResult {
    /// The saved model of this fit. `data` and `config` are the training rows and
    /// the resolved configuration it was fitted on.
    fn into_payload(
        self,
        data: &Dataset,
        config: &FitConfig,
    ) -> Result<FittedModelPayload, WorkflowError> {
        let Self {
            formula,
            result,
            inference_notes,
            unidentified_scalar_terms,
            saved,
        } = self;
        let input_fingerprint = fit_input_fingerprint(&formula, data, config);
        let mut payload = match result {
            FitResult::Ctn(payload) => *payload,
            FitResult::Standard(result) => assemble_standard_payload(StandardPayloadInputs {
                formula,
                dataset: data,
                fit_config: config,
                result,
            })?,
            FitResult::SplineScan(scan) => {
                let mut columns = smooth_column_names(&saved, data)?;
                let mut payload = assemble_spline_scan_payload(
                    formula,
                    columns.swap_remove(0),
                    &scan,
                    data.schema.clone(),
                    data.headers.clone(),
                    data.feature_ranges(),
                );
                payload.weight_column = config.weight_column.clone();
                payload
            }
            FitResult::ResidualCascade(cascade) => assemble_residual_cascade_payload(
                formula,
                smooth_column_names(&saved, data)?,
                &cascade,
                data.schema.clone(),
                data.headers.clone(),
                data.feature_ranges(),
            )
            .map_err(|reason| raised_fit_failure(FailureCategory::Invariant, reason))?,
            FitResult::ExpectileLocationScale(result) => {
                payload_for_joint_expectile(formula, data, config, result)?
            }
            FitResult::GaussianLocationScale(result) => {
                payload_for_gaussian_location_scale(formula, data, config, result)?
            }
            FitResult::BinomialLocationScale(result) => {
                let link = recorded(saved.link, "link")?;
                payload_for_binomial_location_scale(formula, data, config, link, result)?
            }
            FitResult::DispersionLocationScale(result) => {
                payload_for_dispersion_location_scale(formula, data, config, result)?
            }
            FitResult::BernoulliMarginalSlope(result) => payload_for_bernoulli_marginal_slope(
                formula,
                data,
                config,
                recorded(saved.link, "link")?,
                recorded(saved.frailty, "frailty")?,
                result,
            )?,
            FitResult::TransformationNormal(result) => {
                payload_for_transformation_normal(formula, data, config, result)?
            }
            FitResult::SurvivalTransformation(result) => {
                payload_for_survival_transformation(formula, data, config, result)?
            }
            FitResult::SurvivalLocationScale(result) => payload_for_survival_location_scale(
                formula,
                data,
                config,
                result,
                saved.survival_time_basis,
            )?,
            FitResult::SurvivalMarginalSlope(result) => payload_for_survival_marginal_slope(
                formula,
                data,
                config,
                recorded(saved.frailty, "frailty")?,
                result,
                recorded(saved.survival_time_basis, "survival time basis")?,
            )?,
            FitResult::LatentSurvival(result) => payload_for_latent_survival(
                formula,
                data,
                config,
                recorded(saved.frailty, "frailty")?,
                result,
                saved.survival_time_basis,
            )?,
            FitResult::LatentBinary(result) => payload_for_latent_binary(
                formula,
                data,
                config,
                recorded(saved.frailty, "frailty")?,
                result,
                saved.survival_time_basis,
            )?,
        };
        // A later warm start tells a resume from a new fit by the inputs the
        // certified point was recorded for (#3002).
        if let Some(point) = payload
            .fit_result
            .as_mut()
            .and_then(|fit| fit.artifacts.outer_warm_start.as_mut())
        {
            point.input_fingerprint = input_fingerprint;
        }
        payload.unidentified_scalar_terms = unidentified_scalar_terms;
        apply_request_metadata(&mut payload, config, inference_notes);
        Ok(payload)
    }
}

fn recorded<T>(fact: Option<T>, name: &str) -> Result<T, WorkflowError> {
    fact.ok_or_else(|| {
        raised_fit_failure(
            FailureCategory::Invariant,
            format!("the fitted request recorded no {name} for its saved model"),
        )
    })
}

/// The header names of an exact fast path's one smooth.
fn smooth_column_names(
    saved: &RequestFacts,
    data: &Dataset,
) -> Result<Vec<String>, WorkflowError> {
    let names: Option<Vec<String>> = saved
        .smooth_columns
        .iter()
        .map(|&column| data.headers.get(column).cloned())
        .collect();
    recorded(names.filter(|names| !names.is_empty()), "smooth column")
}
