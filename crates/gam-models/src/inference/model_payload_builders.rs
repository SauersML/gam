//! The saved-model payload of each fitted family.
//!
//! One function per family decides what is stored of its fit. [`fit_formula_to_payload`] calls them
//! for every front end.

use crate::bms::{BernoulliMarginalSlopeFitResult, LatentZConditionalCalibration};
use crate::fit_orchestration::drivers::freeze_term_collection_from_design;
pub use crate::fit_orchestration::fit_formula_to_payload;
use crate::fit_orchestration::{
    DispersionLocationScaleFitResult, ExpectileLocationScaleFitResult, FitConfig, FitNotes,
    StandardFitResult, expectile_levels_for_config,
};
use crate::gamlss::{
    BinomialLocationScaleFitResult, BlockwiseTermFitResult, GaussianLocationScaleFitResult,
};
use crate::inference::model::{
    FittedEstimator, FittedFamily, FittedModelPayload, JOINT_EXPECTILE_FAMILY_TAG,
    SavedLatentZNormalization,
    SavedResidualCascade, SavedSurvivalLocationScaleStructure,
};
use crate::survival::construction::{
    SavedSurvivalTimeBasis, SurvivalBaselineConfig, SurvivalLikelihoodMode,
    parse_survival_baseline_config, survival_baseline_targetname, survival_likelihood_modename,
};
use crate::survival::lognormal_kernel::{FrailtyScale, FrailtySpec};
use crate::survival::marginal_slope::SurvivalMarginalSlopeFitResult;
use crate::survival::predict::apply_inverse_link_state_to_fit_result;
use crate::survival::location_scale::{ResidualDistribution, residual_distribution_from_inverse_link};
use crate::transformation_normal::TransformationNormalFitResult;
use crate::wiggle::{CentredWarp, WigglePenaltyMetadata};
use gam_data::{DataSchema, EncodedDataset};
use gam_linalg::matrix::LinearOperator;
use gam_problem::types::{
    InverseLink, LikelihoodSpec, ResponseFamily, StandardLink, inverse_link_to_binomial_spec,
};
use gam_solve::estimate::{
    FittedLinkState, UnifiedFitResult, saved_latent_cloglog_state_from_fit,
    saved_mixture_state_from_fit, saved_sas_state_from_fit,
};
use gam_terms::inference::formula_dsl::{
    parse_formula, parse_surv_interval_response, parse_surv_response,
};
use gam_terms::smooth::{BlockwisePenalty, TermCollectionDesign, TermCollectionSpec};
use ndarray::{Array1, Array2};

/// What every saved model holds: the fit, and the columns it was made on.
fn new_payload(
    formula: String,
    family: FittedFamily,
    label: &str,
    fit: UnifiedFitResult,
    dataset: &EncodedDataset,
    fit_config: &FitConfig,
) -> FittedModelPayload {
    let mut payload = FittedModelPayload::new(formula, family, label.to_string());
    payload.fit_result = Some(fit);
    payload.data_schema = Some(dataset.schema.clone());
    payload.set_training_feature_metadata(dataset.headers.clone(), dataset.feature_ranges());
    payload.offset_column = fit_config.offset_column.clone();
    payload.noise_offset_column = fit_config.noise_offset_column.clone();
    payload
}

/// What every saved survival model holds: beside [`new_payload`] the columns of its response, its
/// baseline and the basis of its time axis.
///
/// The baseline and the basis are those of the fit, never read again from the configuration. That
/// holds only where the search of the baseline started (#2714), and the anchor of the basis depends
/// on the data: with late entries it is an interior exit time, and a model saved with another
/// anchor would predict in a frame its coefficients were not fitted in (#2470).
///
/// A fit whose constrained posterior has no moments is saved with its mode and the reason. Plug-in
/// predictions read the mode, and whoever needs a moment is refused with that reason (#979).
fn new_survival_payload(
    formula: String,
    family: FittedFamily,
    label: &str,
    fit: UnifiedFitResult,
    dataset: &EncodedDataset,
    fit_config: &FitConfig,
    baseline: &SurvivalBaselineConfig,
    time_basis: &SavedSurvivalTimeBasis,
) -> Result<FittedModelPayload, String> {
    if let Some(decline) = fit.posterior_moment_decline() {
        log::debug!(
            "saving the mode of a survival fit without posterior moments: {}",
            decline.summary()
        );
    }
    let response = parse_formula(&formula)
        .map_err(|err| format!("failed to parse the survival formula again: {err}"))?
        .response;
    let (entry, exit, event) = match parse_surv_response(&response)? {
        Some(columns) => columns,
        // `SurvInterval(L, R, event)` is fitted with `L` as its exit, without an entry.
        None => parse_surv_interval_response(&response)?
            .map(|(left, _, event)| (None, left, event))
            .ok_or_else(|| {
                format!("a survival model needs a Surv(...) or SurvInterval(...) response, got {response}")
            })?,
    };
    let mut payload = new_payload(formula, family, label, fit, dataset, fit_config);
    payload.survival_entry = entry;
    payload.survival_exit = Some(exit);
    payload.survival_event = Some(event);
    payload.survivalspec = Some("net".to_string());
    payload.survival_baseline_target =
        Some(survival_baseline_targetname(baseline.target).to_string());
    payload.survival_baseline_scale = baseline.scale;
    payload.survival_baseline_shape = baseline.shape;
    payload.survival_baseline_rate = baseline.rate;
    payload.survival_baseline_makeham = baseline.makeham;
    payload.apply_survival_time_basis(time_basis);
    Ok(payload)
}

fn royston_parmar(
    mode: SurvivalLikelihoodMode,
    survival_distribution: Option<ResidualDistribution>,
    frailty: FrailtySpec,
) -> FittedFamily {
    FittedFamily::Survival {
        likelihood: LikelihoodSpec::royston_parmar(),
        survival_likelihood: Some(survival_likelihood_modename(mode).to_string()),
        survival_distribution,
        frailty,
    }
}

/// The terms of `design` as prediction builds them again.
fn frozen(
    spec: &TermCollectionSpec,
    design: &TermCollectionDesign,
    part: &str,
) -> Result<TermCollectionSpec, String> {
    freeze_term_collection_from_design(spec, design)
        .map_err(|err| format!("failed to freeze the {part} terms: {err}"))
}

/// A setting that this family cannot be fitted without.
fn setting(value: &Option<String>, name: &str) -> Result<String, String> {
    value.clone().ok_or_else(|| format!("this model cannot be saved without its {name}"))
}

/// Complete semantic input for persisting a standard formula fit.
///
/// The workflow result is consumed as one value so callers cannot accidentally
/// mix a design, resolved term specification, fitted link, or wiggle state from
/// different fits.  Formula front ends should fit through `fit_from_formula`
/// and hand its `Standard` result directly to this assembler.
pub struct StandardPayloadInputs<'a> {
    pub formula: String,
    pub dataset: &'a EncodedDataset,
    pub fit_config: &'a FitConfig,
    pub result: StandardFitResult,
}

fn fitted_inverse_link(state: &FittedLinkState) -> Option<InverseLink> {
    match state {
        FittedLinkState::Standard(Some(link)) => Some(InverseLink::Standard(*link)),
        FittedLinkState::Standard(None) => None,
        FittedLinkState::LatentCLogLog { state } => Some(InverseLink::LatentCLogLog(*state)),
        FittedLinkState::Sas { state, .. } => Some(InverseLink::Sas(*state)),
        FittedLinkState::BetaLogistic { state, .. } => Some(InverseLink::BetaLogistic(*state)),
        FittedLinkState::Mixture { state, .. } => Some(InverseLink::Mixture(state.clone())),
    }
}

/// The complete penalty topology in the fit geometry's raw coefficient frame.
///
/// `TermCollectionDesign` describes the formula's mean block only. A standard
/// learnable-link fit appends a `LinkWiggle` block, so treating that base design
/// as the fitted model's complete raw topology compares different coordinate
/// systems: the former has `p_mean` columns while the latter's gauge and
/// Hessian have `p_mean + p_wiggle`. Keep the join here, at the one persistence
/// boundary that owns both the realized term design and the canonical saved
/// wiggle semantics, and hand null-space analysis one indivisible topology.
pub struct RealizedRawPenaltyTopology {
    pub coefficient_dim: usize,
    pub penalties: Vec<BlockwisePenalty>,
}

impl RealizedRawPenaltyTopology {
    pub fn from_standard_fit(
        design: &TermCollectionDesign,
        wiggle_knots: Option<&Array1<f64>>,
        wiggle_degree: Option<usize>,
        wiggle_penalty_metadata: Option<&WigglePenaltyMetadata>,
    ) -> Result<Self, String> {
        let mean_dim = design.design.ncols();
        let mut topology = Self {
            coefficient_dim: mean_dim,
            penalties: design.penalties.clone(),
        };

        let (knots, degree, metadata) = match (
            wiggle_knots,
            wiggle_degree,
            wiggle_penalty_metadata,
        ) {
            (None, None, None) => return Ok(topology),
            (Some(knots), Some(degree), Some(metadata)) => (knots, degree, metadata),
            _ => {
                return Err(
                    "standard fit has partial link-wiggle penalty topology; knots, degree, and canonical penalty metadata must be present together"
                        .to_string(),
                );
            }
        };

        // Rebuild through the same canonical function-penalty factory used by
        // fitting and saved-model replay. This is not a guessed coefficient
        // ridge: these are the exact final-function penalties named by the
        // fitted topology, in the fitted LinkWiggle raw coefficient frame.
        let canonical = CentredWarp::new(knots, degree)
            .and_then(|warp| warp.penalties(&metadata.derivative_orders, metadata.double_penalty))
            .map_err(|reason| {
                format!("failed to realize standard link-wiggle penalty topology: {reason}")
            })?;
        if canonical.metadata != *metadata {
            return Err(format!(
                "standard link-wiggle penalty topology {:?} disagrees with the canonical topology {:?} rebuilt from the fitted knots and derivative orders",
                metadata.blocks, canonical.metadata.blocks,
            ));
        }
        let wiggle_dim = canonical
            .matrices
            .first()
            .map(|matrix| matrix.nrows())
            .ok_or_else(|| "standard link-wiggle topology has no penalty blocks".to_string())?;
        if wiggle_dim == 0 {
            return Err("standard link-wiggle topology has zero raw coefficients".to_string());
        }
        let wiggle_range = mean_dim..mean_dim + wiggle_dim;
        for (index, matrix) in canonical.matrices.into_iter().enumerate() {
            if matrix.dim() != (wiggle_dim, wiggle_dim) {
                return Err(format!(
                    "standard link-wiggle penalty {index} is {}x{} but the realized raw block has width {wiggle_dim}",
                    matrix.nrows(),
                    matrix.ncols(),
                ));
            }
            topology
                .penalties
                .push(BlockwisePenalty::new(wiggle_range.clone(), matrix));
        }
        topology.coefficient_dim = wiggle_range.end;
        Ok(topology)
    }
}

/// The frozen penalty the full-conformal set of an eligible standard fit needs.
/// For Gaussian identity it is recovered as `Sλ = M₀ − XᵀX` from the unit-weight
/// training Gram; for the GLM families of
/// [`crate::inference::full_conformal_glm`] as `φ·(H − XᵀW_H X)` from the
/// observed-information weights `W_H` the converged P-IRLS Hessian was built
/// from, which puts it on the unit-dispersion likelihood the conformal refits
/// minimize. Offsets are allowed: they enter only the linear predictor. Only the
/// p × p penalty is persisted: the labeled rows the set is built on are
/// supplied again at prediction time, so the saved model never grows with `n`.
fn standard_conformal_penalty(
    fit_config: &FitConfig,
    family: &LikelihoodSpec,
    fit: &UnifiedFitResult,
    design: &TermCollectionDesign,
) -> Option<crate::inference::full_conformal::ExactFullConformalPenalty> {
    let expectile = fit_config.family.as_deref().is_some_and(|family| {
        let family = family.trim().to_ascii_lowercase();
        family == "expectile" || family.starts_with("expectile(")
    });
    // The conformal refits minimize the plain penalized likelihood: an
    // inequality-constrained coefficient space is a different fitting map.
    if expectile || fit_config.weight_column.is_some() || design.linear_constraints.is_some() {
        return None;
    }
    let normal_matrix = fit.penalized_hessian()?;
    // The penalty may legitimately be unavailable (the Gram cannot be formed
    // for this design). `None` is the contract, but the reason is what explains
    // a fit that ships without exact full-conformal intervals.
    let penalty = if family.is_gaussian_identity() {
        let unit_weights = Array1::<f64>::ones(design.design.nrows());
        design.design.diag_xtw_x(&unit_weights).and_then(|gram| {
            crate::inference::full_conformal::ExactFullConformalPenalty::from_gram_and_normal_matrix(
                &gram,
                normal_matrix,
                fit.lambdas.len(),
            )
        })
    } else if let Some(glm) =
        crate::inference::full_conformal_glm::ConformalGlmFamily::from_likelihood(family)
    {
        glm_conformal_penalty(glm, fit, design, normal_matrix)
    } else {
        return None;
    };
    match penalty {
        Ok(penalty) => Some(penalty),
        Err(reason) => {
            log::trace!("exact full-conformal penalty unavailable: {reason}");
            None
        }
    }
}

fn glm_conformal_penalty(
    glm: crate::inference::full_conformal_glm::ConformalGlmFamily,
    fit: &UnifiedFitResult,
    design: &TermCollectionDesign,
    normal_matrix: &Array2<f64>,
) -> Result<crate::inference::full_conformal::ExactFullConformalPenalty, String> {
    let pirls = fit
        .artifacts
        .pirls
        .as_ref()
        .ok_or_else(|| "the fit retains no P-IRLS observed-information weights".to_string())?;
    let n = design.design.nrows();
    if pirls.finalweights.len() != n {
        return Err(format!(
            "P-IRLS observed-information weights have {} rows but the design has {n}",
            pirls.finalweights.len()
        ));
    }
    if normal_matrix.nrows() != design.design.ncols() {
        return Err(format!(
            "penalized Hessian is {0}×{0} but the design has {1} columns",
            normal_matrix.nrows(),
            design.design.ncols()
        ));
    }
    let weights = pirls.finalweights.to_owned();
    let gram = design.design.diag_xtw_x(&weights)?;
    // The P-IRLS weights carry the Gamma dispersion as `w/φ`; the other
    // supported families have unit dispersion.
    let scale = match glm {
        crate::inference::full_conformal_glm::ConformalGlmFamily::GammaLog => pirls
            .likelihood
            .resolved_scale()
            .and_then(|scale| scale.gamma_phi())
            .map_err(|err| err.to_string())?,
        _ => 1.0,
    };
    let penalized: Vec<std::ops::Range<usize>> = design
        .penalties
        .iter()
        .map(|penalty| penalty.col_range.clone())
        .collect();
    let s_lambda = crate::inference::full_conformal_glm::penalty_from_normal_and_gram(
        normal_matrix,
        &gram,
        &penalized,
        scale,
    )?;
    // The blocks are the design's own penalties. The Gamma dispersion `scale`
    // belongs to the P-IRLS weights the Gram was formed with, not to them.
    let p = design.design.ncols();
    let mut components = Vec::with_capacity(design.penalties.len());
    for (index, penalty) in design.penalties.iter().enumerate() {
        let range = penalty.col_range.clone();
        if range.end > p || penalty.local.nrows() != range.len() {
            return Err(format!(
                "full conformal penalty: component {index} is {}x{} on columns {range:?} of a \
                 {p}-column design",
                penalty.local.nrows(),
                penalty.local.ncols()
            ));
        }
        let mut block = Array2::<f64>::zeros((p, p));
        block
            .slice_mut(ndarray::s![range.clone(), range])
            .assign(&penalty.local);
        components.push(block);
    }
    if fit.lambdas.len() != components.len() {
        return Err(format!(
            "full conformal penalty: {} fitted smoothing parameter(s) against {} penalty \
             component(s)",
            fit.lambdas.len(),
            components.len()
        ));
    }
    crate::inference::full_conformal::ExactFullConformalPenalty::from_components(
        s_lambda, components,
    )
}

/// The comparable REML/LAML criterion of a standard fit: its raw criterion
/// plus the normalizer over its realized penalty null space,
/// formed exactly as the saved payload forms it, so two fits of the same data
/// at different basis resolutions are ranked on one scale (lower is better).
/// Under constraints both criteria are those of the fits without them, and both
/// fits have the same constraints, so they still rank each other.
/// `Ok(None)` when the fit has no finite criterion.
pub(crate) fn standard_fit_comparable_reml_score(
    result: &StandardFitResult,
) -> Result<Option<f64>, String> {
    if result.fit.reml_score().is_none() {
        return Ok(None);
    }
    let topology = RealizedRawPenaltyTopology::from_standard_fit(
        &result.design,
        result.wiggle_knots.as_ref(),
        result.wiggle_degree,
        result.wiggle_penalty_metadata.as_ref(),
    )?;
    let (null_space_dim, null_space_logdet) = gam_solve::estimate::null_space_normalizer_metadata(
        topology.coefficient_dim,
        &topology.penalties,
        &result.fit,
    )?;
    result
        .fit
        .comparable_reml_score_over(null_space_dim, null_space_logdet)
}

/// Assemble the one canonical saved payload for a standard formula fit.
pub fn assemble_standard_payload(
    inputs: StandardPayloadInputs<'_>,
) -> Result<FittedModelPayload, String> {
    let StandardPayloadInputs {
        formula,
        dataset,
        fit_config,
        result,
    } = inputs;
    let StandardFitResult {
        mut fit,
        design,
        resolvedspec,
        basis_adequacy,
        saved_link_state,
        wiggle_knots,
        wiggle_degree,
        wiggle_penalty_metadata,
        ..
    } = result;
    fit.fitted_link = saved_link_state;
    let resolved_termspec = freeze_term_collection_from_design(&resolvedspec, &design)
        .map_err(|err| format!("failed to freeze standard term specification: {err}"))?;
    let raw_penalty_topology = RealizedRawPenaltyTopology::from_standard_fit(
        &design,
        wiggle_knots.as_ref(),
        wiggle_degree,
        wiggle_penalty_metadata.as_ref(),
    )?;
    let (null_space_dim, null_space_logdet) =
        gam_solve::estimate::null_space_normalizer_metadata(
            raw_penalty_topology.coefficient_dim,
            &raw_penalty_topology.penalties,
            &fit,
        )?;
    fit.artifacts.null_space_dim = Some(null_space_dim);
    fit.artifacts.null_space_logdet = Some(null_space_logdet);
    let family = fit
        .likelihood_family
        .clone()
        .ok_or_else(|| {
            "standard fit reached payload assembly without its resolved likelihood family"
                .to_string()
        })?;
    let estimator = match expectile_levels_for_config(fit_config)
        .map_err(|error| format!("failed to persist estimator metadata: {error}"))?
        .as_deref()
    {
        None => FittedEstimator::Likelihood,
        Some([tau]) => FittedEstimator::Expectile { tau: *tau },
        Some(levels) => {
            return Err(format!(
                "a standard fit cannot persist the joint expectile levels {levels:?}; they are \
                 fitted as one location-scale model"
            ));
        }
    };
    let family_label = match &estimator {
        FittedEstimator::Expectile { tau } => format!("expectile({tau})"),
        _ => family.name().to_string(),
    };
    // The conformal refits hold the link fixed, so a fit that estimated its link has no set.
    let full_conformal = if wiggle_knots.is_none() {
        standard_conformal_penalty(fit_config, &family, &fit, &design)
    } else {
        None
    };
    let latent_cloglog_state = if family.is_latent_cloglog() {
        Some(saved_latent_cloglog_state_from_fit(&fit).ok_or_else(|| {
            "latent-cloglog-binomial fit did not produce a fitted latent-cloglog state".to_string()
        })?)
    } else {
        saved_latent_cloglog_state_from_fit(&fit)
    };
    let mut payload = FittedModelPayload::new(
        formula,
        FittedFamily::Standard {
            likelihood: family.clone(),
            link: StandardLink::try_from(family.link_function()).ok(),
            latent_cloglog_state,
            mixture_state: saved_mixture_state_from_fit(&fit),
            sas_state: saved_sas_state_from_fit(&fit),
        },
        family_label,
    );
    payload.estimator = estimator;
    payload.fit_result = Some(fit.clone());
    payload.data_schema = Some(dataset.schema.clone());
    payload.link = fitted_inverse_link(&fit.fitted_link).or_else(|| Some(family.link.clone()));
    payload.linkwiggle_knots = wiggle_knots.map(|knots| knots.to_vec());
    payload.linkwiggle_degree = wiggle_degree;
    payload.linkwiggle_penalty_metadata = wiggle_penalty_metadata;
    payload.set_training_feature_metadata(dataset.headers.clone(), dataset.feature_ranges());
    payload.resolved_termspec = Some(resolved_termspec);
    payload.basis_adequacy = basis_adequacy;
    payload.offset_column = fit_config.offset_column.clone();
    payload.noise_offset_column = fit_config.noise_offset_column.clone();
    payload.full_conformal = full_conformal;
    Ok(payload)
}

/// The saved model of a residual cascade (#1032): its state is the multilevel Wendland frame over
/// two or three scattered coordinates.
pub fn assemble_residual_cascade_payload(
    formula: String,
    feature_columns: Vec<String>,
    fit: &gam_solve::residual_cascade::ResidualCascadeFit,
    data_schema: DataSchema,
    training_headers: Vec<String>,
    training_feature_ranges: Vec<(f64, f64)>,
) -> FittedModelPayload {
    let mut payload = FittedModelPayload::new(
        formula,
        FittedFamily::Standard {
            likelihood: gam_problem::types::LikelihoodSpec::gaussian_identity(),
            link: None,
            latent_cloglog_state: None,
            mixture_state: None,
            sas_state: None,
        },
        "gaussian".to_string(),
    );
    payload.residual_cascade = Some(SavedResidualCascade {
        feature_columns,
        state: fit.to_state(),
    });
    payload.data_schema = Some(data_schema);
    payload.set_training_feature_metadata(training_headers, training_feature_ranges);
    payload
}

/// Copy the frontend-neutral request metadata onto a freshly assembled payload.
///
/// Nothing in the fitted result can reconstruct these fields, so every save
/// route of every family copies them here and nowhere else (#2470).
///
/// A covariance the fit declined to publish joins the advisories, so the user
/// hears of it with the fit and not at the first interval they ask for.
pub fn apply_request_metadata(
    payload: &mut FittedModelPayload,
    fit_config: &FitConfig,
    notes: FitNotes,
) {
    payload.group_metadata = fit_config.group_metadata.clone();
    payload.weight_column = fit_config.weight_column.clone();
    payload.training_table_kind = fit_config.training_table_kind.clone();
    payload.inference_notes = notes.advisories;
    payload.informational_notes = notes.informational;
    let fit = payload.fit_result.as_ref();
    if let Some(declined) = fit.and_then(|fit| fit.artifacts.covariance_declined.as_ref()) {
        payload.inference_notes.push(declined.explain());
    }
}

/// The saved model of a transformation-normal fit.
pub(crate) fn payload_for_transformation_normal(
    formula: String,
    dataset: &EncodedDataset,
    fit_config: &FitConfig,
    result: TransformationNormalFitResult,
) -> Result<FittedModelPayload, String> {
    result
        .fit
        .require_posterior_mean("saving a transformation-normal model")
        .map_err(|error| error.to_string())?;
    let covariates =
        frozen(&result.covariate_spec_resolved, &result.covariate_design, "covariate")?;
    let family =
        FittedFamily::TransformationNormal { likelihood: LikelihoodSpec::gaussian_identity() };
    let label = "transformation-normal";
    let mut payload = new_payload(formula, family, label, result.fit, dataset, fit_config);
    // This model has one surface.
    payload.noise_offset_column = None;
    payload.resolved_termspec = Some(covariates);
    payload.transformation_chart = Some(result.family.response_chart().clone());
    Ok(payload)
}

/// The saved model of a Bernoulli marginal-slope fit. A residual genetic repair (#2924) stores its
/// geometry; its coefficients are block 2 of the fit.
pub(crate) fn payload_for_bernoulli_marginal_slope(
    formula: String,
    dataset: &EncodedDataset,
    fit_config: &FitConfig,
    base_link: InverseLink,
    frailty: FrailtySpec,
    result: BernoulliMarginalSlopeFitResult,
) -> Result<FittedModelPayload, String> {
    let marginal = frozen(&result.marginalspec_resolved, &result.marginal_design, "marginal")?;
    let slope = frozen(&result.slopespec_resolved, &result.slope_design, "slope")?;
    let slope_formula = setting(&fit_config.slope_formula, "slope_formula")?;
    let z_column = setting(&fit_config.z_column, "z_column")?;
    result.latent_law_consumed.require_recorded("bernoulli marginal-slope payload")?;
    let family = FittedFamily::MarginalSlope {
        likelihood: inverse_link_to_binomial_spec(&base_link).map_err(|e| e.to_string())?,
        base_link: base_link.clone(),
        frailty,
    };
    let label = "bernoulli-marginal-slope";
    let mut payload = new_payload(formula, family, label, result.fit, dataset, fit_config);
    payload.slope_formula = Some(slope_formula);
    payload.z_columns = vec![z_column];
    payload.latent_z_normalization = Some(SavedLatentZNormalization {
        mean: result.z_normalization.mean,
        sd: result.z_normalization.sd,
    });
    payload.latent_measure = Some(result.latent_measure);
    payload.latent_law_consumed = Some(result.latent_law_consumed);
    payload.latent_z_conditional_calibration = result.latent_z_conditional_calibration;
    payload.marginal_baseline = Some(result.baseline_marginal);
    payload.baseline_slope = Some(result.baseline_slope);
    payload.link = Some(base_link);
    payload.resolved_termspec = Some(marginal);
    payload.resolved_slopespecs = vec![slope];
    payload.score_warp_runtime = result.score_warp_runtime;
    payload.link_deviation_runtime = result.link_dev_runtime;
    payload.residual_repair = result.residual_repair;
    Ok(payload)
}

/// The saved model of a location-scale fit. A family without `base_link` has the identity link.
///
/// A link wiggle is saved with its knots, in the units of the response, and the record of its
/// penalties. They are there together or not at all; its coefficients are the fit's `LinkWiggle`
/// block and are not stored twice.
fn location_scale_payload(
    formula: String,
    dataset: &EncodedDataset,
    fit_config: &FitConfig,
    label: &str,
    likelihood: LikelihoodSpec,
    base_link: Option<InverseLink>,
    result: BlockwiseTermFitResult,
    wiggle: (Option<Array1<f64>>, Option<usize>, Option<WigglePenaltyMetadata>),
) -> Result<FittedModelPayload, String> {
    result
        .fit
        .require_posterior_mean("saving a location-scale model")
        .map_err(|error| error.to_string())?;
    let mean = frozen(&result.meanspec_resolved, &result.mean_design, "location")?;
    let noise = frozen(&result.noisespec_resolved, &result.noise_design, "noise")?;
    let noise_formula = setting(&fit_config.noise_formula, "noise_formula")?;
    let link = base_link.clone().unwrap_or(InverseLink::Standard(StandardLink::Identity));
    let family = FittedFamily::LocationScale { likelihood, base_link };
    let mut payload = new_payload(formula, family, label, result.fit, dataset, fit_config);
    payload.link = Some(link);
    payload.formula_noise = Some(noise_formula);
    payload.resolved_termspec = Some(mean);
    payload.resolved_termspec_noise = Some(noise);
    if let (Some(knots), Some(degree), Some(penalties)) = wiggle {
        payload.linkwiggle_knots = Some(knots.to_vec());
        payload.linkwiggle_degree = Some(degree);
        payload.linkwiggle_penalty_metadata = Some(penalties);
    }
    Ok(payload)
}

/// The saved model of a Gaussian location-scale fit, with the scale its response was standardized
/// by and the σ floor in those units.
///
/// Public for callers that keep the fit result and save it by the same way (#3001).
pub fn payload_for_gaussian_location_scale(
    formula: String,
    dataset: &EncodedDataset,
    fit_config: &FitConfig,
    result: GaussianLocationScaleFitResult,
) -> Result<FittedModelPayload, String> {
    let mut payload = location_scale_payload(
        formula,
        dataset,
        fit_config,
        "gaussian-location-scale",
        LikelihoodSpec::gaussian_identity(),
        None,
        result.fit,
        (result.wiggle_knots, result.wiggle_degree, result.wiggle_penalty_metadata),
    )?;
    payload.gaussian_response_scale = Some(result.response_scale);
    payload.gaussian_sigma_floor = Some(result.sigma_floor);
    Ok(payload)
}

/// The saved model of a joint fit of several expectiles: the Gaussian location-scale model of its
/// `μ` and `σ` surfaces, with the estimator that makes one curve per level of them, none crossing
/// another.
pub(crate) fn payload_for_joint_expectile(
    formula: String,
    dataset: &EncodedDataset,
    fit_config: &FitConfig,
    joint: ExpectileLocationScaleFitResult,
) -> Result<FittedModelPayload, String> {
    let noise_formula = crate::fit_orchestration::expectile_noise_formula(&formula, fit_config)
        .map_err(|error| error.to_string())?;
    let config = FitConfig { noise_formula: Some(noise_formula), ..fit_config.clone() };
    let mut payload =
        payload_for_gaussian_location_scale(formula, dataset, &config, joint.location_scale)?;
    payload.family = JOINT_EXPECTILE_FAMILY_TAG.to_string();
    payload.estimator = FittedEstimator::ExpectileLocationScale {
        levels: joint.levels,
        standardized_expectiles: joint.standardized_expectiles,
    };
    Ok(payload)
}

/// The saved model of a binomial location-scale fit under `link`.
pub(crate) fn payload_for_binomial_location_scale(
    formula: String,
    dataset: &EncodedDataset,
    fit_config: &FitConfig,
    link: InverseLink,
    result: BinomialLocationScaleFitResult,
) -> Result<FittedModelPayload, String> {
    let likelihood = inverse_link_to_binomial_spec(&link)
        .map_err(|err| format!("no binomial likelihood has the link {link:?}: {err}"))?;
    location_scale_payload(
        formula,
        dataset,
        fit_config,
        "binomial-location-scale",
        likelihood,
        Some(link),
        result.fit,
        (result.wiggle_knots, result.wiggle_degree, result.wiggle_penalty_metadata),
    )
}

/// The saved model of a negative binomial, gamma, beta or Tweedie fit whose log-precision has terms
/// of its own (#913).
pub(crate) fn payload_for_dispersion_location_scale(
    formula: String,
    dataset: &EncodedDataset,
    fit_config: &FitConfig,
    result: DispersionLocationScaleFitResult,
) -> Result<FittedModelPayload, String> {
    let kind = result.kind;
    location_scale_payload(
        formula,
        dataset,
        fit_config,
        kind.family_tag(),
        kind.likelihood_spec(),
        Some(kind.base_link()),
        result.fit,
        (None, None, None),
    )
}

/// The saved model of a survival marginal-slope fit.
///
/// `resolved_slopespecs` names the covariates of the slope only. With a slope that changes in
/// follow-up its coefficients stand on `X ⊗ᵣ B(log t)`, and `slope_time_basis` is the other factor
/// (#2765, #2767).
pub(crate) fn payload_for_survival_marginal_slope(
    formula: String,
    dataset: &EncodedDataset,
    fit_config: &FitConfig,
    frailty: FrailtySpec,
    result: SurvivalMarginalSlopeFitResult,
    time_basis: SavedSurvivalTimeBasis,
) -> Result<FittedModelPayload, String> {
    let marginal = frozen(&result.marginalspec_resolved, &result.marginal_design, "marginal")?;
    let slope = frozen(&result.slopespec_resolved, &result.slope_design, "slope")?;
    let slope_formula =
        fit_config.slope_formula.clone().unwrap_or_else(|| "same-as-main".to_string());
    let z_column = setting(&fit_config.z_column, "z_column")?;
    result.latent_law_consumed.require_recorded("survival marginal-slope payload")?;
    let conditional = result.persisted_latent_z_calibrations()?;
    let score_covariance = result.persistable_score_covariance()?;
    let score_covariance = score_covariance.rows().into_iter().map(|row| row.to_vec()).collect();
    let mut payload = new_survival_payload(
        formula,
        royston_parmar(
            SurvivalLikelihoodMode::MarginalSlope,
            Some(ResidualDistribution::Gaussian),
            frailty,
        ),
        ResponseFamily::RoystonParmar.name(),
        result.fit.clone(),
        dataset,
        fit_config,
        &result.baseline_config,
        &time_basis,
    )?;
    let parsed = parse_formula(&payload.formula)
        .map_err(|err| format!("failed to parse the survival formula again: {err}"))?;
    match (&result.time_wiggle_knots, result.time_wiggle_degree, result.time_wiggle_ncols) {
        (None, None, 0) => {}
        (Some(knots), Some(degree), ncols) if ncols > 0 => {
            // A timewiggle replaces the base time basis, so it is the whole block.
            let time = result
                .fit
                .blocks
                .first()
                .map(|block| &block.beta)
                .filter(|beta| beta.len() == ncols)
                .ok_or_else(|| {
                    format!("the time block does not hold the {ncols} coefficients of its timewiggle")
                })?;
            payload.baseline_timewiggle_degree = Some(degree);
            payload.baseline_timewiggle_knots = Some(knots.to_vec());
            payload.beta_baseline_timewiggle = Some(time.to_vec());
            if let Some(config) = parsed.timewiggle.as_ref() {
                payload.baseline_timewiggle_penalty_orders = Some(config.penalty_orders.clone());
                payload.baseline_timewiggle_double_penalty = Some(config.double_penalty);
            }
        }
        _ => {
            return Err("survival marginal-slope fit has incomplete timewiggle authority".to_string());
        }
    }
    payload.link = Some(InverseLink::Standard(StandardLink::Probit));
    payload.resolved_termspec = Some(marginal);
    if let Some(law) = result.joint_latent_law.as_ref() {
        let (z_columns, surfaces) = joint_latent_law_surfaces(
            &result,
            law,
            conditional.as_ref(),
            &slope_formula,
            &parsed.response,
            &z_column,
        )?;
        payload.z_columns = z_columns;
        payload.resolved_slopespecs = surfaces;
        payload.survival_marginal_slope_joint_latent_law = Some(law.clone());
    } else {
        payload.z_columns = vec![z_column];
        payload.resolved_slopespecs = vec![slope];
    }
    payload.slope_time_basis = result.slope_time_basis;
    payload.slope_formula = Some(slope_formula);
    payload.latent_z_normalization = Some(SavedLatentZNormalization {
        mean: result.z_normalization.mean,
        sd: result.z_normalization.sd,
    });
    // The law the rows were integrated against (gam#2923): the standard normal of the closed form,
    // or the declared finite law, with the atoms it was compressed from (gam#2928). The two maps of
    // the score are applied before either.
    payload.latent_measure = Some(result.latent_measure);
    payload.declared_latent_law = result.declared_latent_law;
    payload.declared_latent_law_compression = result
        .latent_law_compression
        .as_ref()
        .map(crate::inference::model::SavedDeclaredLawCompression::from);
    payload.latent_law_consumed = Some(result.latent_law_consumed);
    payload.latent_z_conditional_calibration = conditional;
    payload.baseline_slope = Some(result.baseline_slope);
    payload.score_warp_runtime = result.score_warp_runtime;
    payload.link_deviation_runtime = result.link_dev_runtime;
    payload.survival_marginal_slope_score_covariance = Some(score_covariance);
    Ok(payload)
}

/// The score columns and slope surfaces of a fit anchored on the joint law of its `K ≥ 2` scores,
/// one of each per coordinate (gam#2929). The law carries each coordinate's unit map (gam#4331).
/// What such a saved model could not predict with is refused here.
fn joint_latent_law_surfaces(
    result: &SurvivalMarginalSlopeFitResult,
    law: &crate::survival::marginal_slope::SurvivalJointLatentLaw,
    conditional: Option<&LatentZConditionalCalibration>,
    slope_formula: &str,
    response: &str,
    z_column: &str,
) -> Result<(Vec<String>, Vec<TermCollectionSpec>), String> {
    use gam_terms::inference::formula_dsl::{
        marginal_slope_surfaces, parse_matching_auxiliary_formula,
    };
    let k = law.score_dim;
    let specs = result.slope_surface_specs.as_ref().filter(|specs| specs.len() == k).ok_or_else(
        || {
            format!(
                "survival marginal-slope joint latent law is K={k} but the fit carries no \
                 per-score slope surface specs to rebuild its surfaces"
            )
        },
    )?;
    if let Some(reason) =
        joint_latent_law_calibration_save_refusal(conditional, &result.latent_z_calibrations, law)
    {
        return Err(reason);
    }
    if law.conditional.is_some() && !result.latent_conditioning_reproducible {
        return Err("survival marginal-slope joint latent law transports its law by a conditional \
                    covariance fitted on the marginal design frozen before the spatial \
                    length-scale search, and that search then moved the design: prediction \
                    would rebuild a different span. Pin the marginal formula's spatial \
                    length_scale= if this model must be saved"
            .to_string());
    }
    let (_, parsed_slope) =
        parse_matching_auxiliary_formula(slope_formula, response, "slope_formula")
            .map_err(|err| format!("failed to parse the slope formula again: {err}"))?;
    let surfaces = marginal_slope_surfaces(&parsed_slope, z_column)?;
    if surfaces.len() != k {
        return Err(format!(
            "survival marginal-slope joint latent law is K={k} but the slope formula declares {} \
             surfaces",
            surfaces.len()
        ));
    }
    let columns = surfaces.into_iter().map(|surface| surface.z_column).collect();
    Ok((columns, specs.clone()))
}

/// Why a fit anchored on the joint latent law of `K ≥ 2` scores cannot be saved
/// with the latent-score calibrations it persisted, or `None` when it can
/// (gam#2929). The saved joint-law contract replays the anchor on the raw score
/// columns, so a model whose scores were calibrated before the fit would predict
/// on scores other than the ones it was fitted on.
/// The one place a `K ≥ 2` model's score maps can be lost, checked where it
/// would happen (gam#2929, gam#2949).
///
/// The fit reads each coordinate on the axis its own latent-law gate chose, so
/// a coordinate the gate calibrated reaches the row program as
/// `ζ = (z − m(a))/√v(a)`. Prediction must read a new score on that same axis,
/// and the object it reads every coordinate against is the joint latent law —
/// so the law carries one map per coordinate and the single-surface payload
/// field stays empty. Two ways that can go wrong, both refused here rather than
/// written:
///
/// * the fit calibrated a coordinate and the law does not carry the maps, which
///   would give prediction an uncalibrated axis for it;
/// * the payload ALSO carries a scalar map beside the law's, which would map a
///   coordinate twice.
fn joint_latent_law_calibration_save_refusal(
    conditional: Option<&crate::bms::LatentZConditionalCalibration>,
    fitted: &[crate::bms::LatentMeasureCalibration],
    law: &crate::survival::marginal_slope::SurvivalJointLatentLaw,
) -> Option<String> {
    let calibrated: Vec<usize> = fitted
        .iter()
        .enumerate()
        .filter(|(_, calibration)| {
            !matches!(calibration, crate::bms::LatentMeasureCalibration::None)
        })
        .map(|(column, _)| column)
        .collect();
    if conditional.is_some() {
        return Some(
            "survival marginal-slope K ≥ 2 model carries a scalar latent-z conditional \
             calibration beside its joint latent law's per-coordinate maps: prediction reads \
             every coordinate against the law, so a second copy of one coordinate's map would \
             apply it twice. Saving is refused rather than writing a model whose prediction \
             evaluates different scores"
                .to_string(),
        );
    }
    if !calibrated.is_empty() && law.score_calibrations.is_empty() {
        return Some(format!(
            "survival marginal-slope K ≥ 2 fit calibrated latent-score column(s) {calibrated:?} \
             before the row program read them, and its joint latent law carries no per-coordinate \
             map: prediction would read those columns on an uncalibrated axis. Saving is refused \
             rather than writing a model whose prediction evaluates different scores"
        ));
    }
    None
}

/// The saved model of a transformation or Weibull survival fit. A fit with one block per cause is a
/// cause-specific model.
pub(crate) fn payload_for_survival_transformation(
    formula: String,
    dataset: &EncodedDataset,
    fit_config: &FitConfig,
    result: crate::fit_orchestration::SurvivalTransformationFitResult,
) -> Result<FittedModelPayload, String> {
    let causes = result.fit.blocks.len();
    let mut payload = new_survival_payload(
        formula,
        royston_parmar(result.likelihood_mode, None, FrailtySpec::None),
        ResponseFamily::RoystonParmar.name(),
        result.fit,
        dataset,
        fit_config,
        &result.baseline_cfg,
        &result.time_basis,
    )?;
    if causes > 1 {
        payload.survivalspec = Some("cause-specific".to_string());
        payload.survival_cause_count = Some(causes);
        payload.survival_endpoint_names =
            Some((1..=causes).map(|cause| format!("cause_{cause}")).collect());
    }
    payload.resolved_termspec = Some(result.resolvedspec);
    Ok(payload)
}

/// The saved model of a survival location-scale fit. It is one whatever likelihood the configuration
/// named: a noise formula or `linkwiggle(...)` selects it under the default `transformation`.
pub(crate) fn payload_for_survival_location_scale(
    formula: String,
    dataset: &EncodedDataset,
    fit_config: &FitConfig,
    result: crate::fit_orchestration::SurvivalLocationScaleFitResult,
    time_basis: SavedSurvivalTimeBasis,
) -> Result<FittedModelPayload, String> {
    let link = result.inverse_link;
    let term_fit = result.fit;
    let threshold =
        frozen(&term_fit.resolved_thresholdspec, &term_fit.threshold_design, "threshold")?;
    let log_sigma =
        frozen(&term_fit.resolved_log_sigmaspec, &term_fit.log_sigma_design, "log-sigma")?;
    // A linear baseline has no parameters that a fit could move (#3413).
    let baseline = match term_fit.baseline_config {
        Some(fitted) => fitted,
        None => parse_survival_baseline_config(
            &fit_config.baseline_target,
            fit_config.baseline_scale,
            fit_config.baseline_shape,
            fit_config.baseline_rate,
            fit_config.baseline_makeham,
        )?,
    };
    // Prediction reads the fitted parameters of the link from the fit.
    let mut fit = term_fit.fit;
    apply_inverse_link_state_to_fit_result(&mut fit, &link);
    fit.artifacts.survival_link_wiggle_knots = result.wiggle_knots.clone();
    fit.artifacts.survival_link_wiggle_degree = result.wiggle_degree;
    let mut payload = new_survival_payload(
        formula,
        royston_parmar(
            SurvivalLikelihoodMode::LocationScale,
            residual_distribution_from_inverse_link(&link),
            FrailtySpec::None,
        ),
        ResponseFamily::RoystonParmar.name(),
        fit,
        dataset,
        fit_config,
        &baseline,
        &time_basis,
    )?;
    payload.link = Some(link);
    payload.linkwiggle_degree = result.wiggle_degree;
    payload.linkwiggle_knots = result.wiggle_knots.map(|knots| knots.to_vec());
    payload.survival_location_scale_structure = Some(SavedSurvivalLocationScaleStructure {
        time_parameterization: term_fit.time_parameterization,
        threshold_time_basis: term_fit.threshold_time_basis,
        log_sigma_time_basis: term_fit.log_sigma_time_basis,
    });
    payload.formula_noise = fit_config.noise_formula.clone();
    payload.resolved_termspec = Some(threshold);
    payload.resolved_termspec_noise = Some(log_sigma);
    Ok(payload)
}

/// The saved model of a latent survival fit. A frailty whose scale was learned is saved with the
/// scale it learned.
pub(crate) fn payload_for_latent_survival(
    formula: String,
    dataset: &EncodedDataset,
    fit_config: &FitConfig,
    frailty: FrailtySpec,
    result: crate::survival::latent::LatentSurvivalTermFitResult,
    time_basis: SavedSurvivalTimeBasis,
) -> Result<FittedModelPayload, String> {
    let frailty = match frailty {
        FrailtySpec::HazardMultiplier { scale: FrailtyScale::Learned { .. }, loading } => {
            let scale = FrailtyScale::Fixed { sigma: result.latent_sd };
            FrailtySpec::HazardMultiplier { scale, loading }
        }
        known => known,
    };
    let terms = frozen(&result.resolvedspec, &result.design, "covariate")?;
    let mut payload = new_survival_payload(
        formula,
        FittedFamily::LatentSurvival { frailty },
        "latent-survival",
        result.fit,
        dataset,
        fit_config,
        &result.baseline_config,
        &time_basis,
    )?;
    payload.resolved_termspec = Some(terms);
    Ok(payload)
}

/// The saved model of a latent binary fit.
pub(crate) fn payload_for_latent_binary(
    formula: String,
    dataset: &EncodedDataset,
    fit_config: &FitConfig,
    frailty: FrailtySpec,
    result: crate::survival::latent::LatentBinaryTermFitResult,
    time_basis: SavedSurvivalTimeBasis,
) -> Result<FittedModelPayload, String> {
    let terms = frozen(&result.resolvedspec, &result.design, "covariate")?;
    let mut payload = new_survival_payload(
        formula,
        FittedFamily::LatentBinary { frailty },
        "latent-binary",
        result.fit,
        dataset,
        fit_config,
        &result.baseline_config,
        &time_basis,
    )?;
    payload.resolved_termspec = Some(terms);
    Ok(payload)
}

#[cfg(test)]
mod joint_latent_law_save_tests {
    use super::*;

    /// The two ways a `K ≥ 2` model could lose or double a score's map, refused
    /// by name, and the two states that save (gam#2929, gam#2949).
    #[test]
    fn joint_law_model_refuses_to_save_a_map_it_would_lose_or_double_2949() {
        use crate::bms::{LatentMeasureCalibration, LatentZConditionalCalibration};

        let conditional = LatentZConditionalCalibration {
            mean_coeffs: vec![0.1, 0.4],
            log_var_coeffs: Vec::new(),
            basis_ncols: 1,
            homoskedastic_var: 1.0,
            post_mean: 0.0,
            post_sd: 1.0,
            theta1_cov: ndarray::Array2::zeros((0, 0)),
        };
        let law = |maps: Vec<Option<LatentZConditionalCalibration>>| {
            crate::survival::marginal_slope::SurvivalJointLatentLaw {
                score_dim: 2,
                residual_nodes: vec![vec![-1.0, 0.0], vec![0.0, 1.0], vec![1.0, -1.0]],
                weights: vec![0.25, 0.5, 0.25],
                score_mean: vec![0.0, 0.0],
                pooled_factor: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
                conditional: None,
                score_location: vec![0.0, 0.0],
                score_scale: vec![1.0, 1.0],
                score_calibrations: maps,
            }
        };
        let uncalibrated = vec![LatentMeasureCalibration::None; 2];
        let calibrated = vec![
            LatentMeasureCalibration::None,
            LatentMeasureCalibration::ConditionalLocationScale(conditional.clone()),
        ];

        // Nothing calibrated, nothing carried: the model saves.
        assert!(
            joint_latent_law_calibration_save_refusal(None, &uncalibrated, &law(Vec::new()))
                .is_none(),
            "an uncalibrated joint-law model must save"
        );
        // Calibrated and carried by the law: the model saves, and this is the
        // state gam#2949 adds.
        assert!(
            joint_latent_law_calibration_save_refusal(
                None,
                &calibrated,
                &law(vec![None, Some(conditional.clone())])
            )
            .is_none(),
            "a joint-law model whose law carries the calibrated column's map must save"
        );
        // Calibrated and NOT carried: prediction would read that column on an
        // uncalibrated axis.
        let lost = joint_latent_law_calibration_save_refusal(None, &calibrated, &law(Vec::new()))
            .expect("a map the law does not carry must refuse the save");
        assert!(
            lost.contains("column(s) [1]") && lost.contains("uncalibrated axis"),
            "unexpected refusal {lost}"
        );
        // Carried by the law AND by the payload: prediction would map twice.
        let doubled = joint_latent_law_calibration_save_refusal(
            Some(&conditional),
            &calibrated,
            &law(vec![None, Some(conditional.clone())]),
        )
        .expect("a second copy of a map must refuse the save");
        assert!(
            doubled.contains("apply it twice") && doubled.contains("refused"),
            "unexpected refusal {doubled}"
        );
    }
}

#[cfg(test)]
mod standard_payload_penalty_topology_tests {
    use super::*;
    use crate::fit_orchestration::{FitResult, fit_from_formula};
    use csv::StringRecord;
    use gam_data::encode_recordswith_inferred_schema;

    /// A deterministic, well-conditioned binomial fixture with five linearly
    /// independent covariates. Including the intercept makes the formula's raw
    /// mean width exactly six; the canonical eight-knot cubic LinkWiggle block
    /// has eleven raw columns, reproducing #2748's `6 -> 17` payload mismatch
    /// without a benchmark dataset or a spatial outer search.
    fn six_column_flexible_binomial_fixture() -> EncodedDataset {
        const N: usize = 256;
        let headers = ["y", "x0", "x1", "x2", "x3", "x4"]
            .into_iter()
            .map(String::from)
            .collect();
        let rows = (0..N)
            .map(|row| {
                let t = -2.75 + 5.5 * row as f64 / (N - 1) as f64;
                let x0 = t;
                let x1 = (1.3 * t).sin();
                let x2 = (0.7 * t).cos();
                let x3 = t * t - 2.5;
                let x4 = (2.1 * t + 0.2).sin();
                let eta = 0.15 + 0.65 * x0 - 0.45 * x1 + 0.30 * x2 - 0.08 * x3 + 0.22 * x4;
                // A monotone non-logit response map gives the learned warp a
                // genuine, numerically mild signal. The irrational rotation is
                // a deterministic low-discrepancy Bernoulli draw, avoiding both
                // RNG state and accidental separation.
                let warped_eta = eta + 0.35 * eta.tanh();
                let probability = 1.0 / (1.0 + (-warped_eta).exp());
                let uniform = ((row + 1) as f64 * 0.618_033_988_749_894_9).fract();
                let y = usize::from(uniform < probability);
                StringRecord::from(vec![
                    y.to_string(),
                    x0.to_string(),
                    x1.to_string(),
                    x2.to_string(),
                    x3.to_string(),
                    x4.to_string(),
                ])
            })
            .collect();
        encode_recordswith_inferred_schema(headers, rows).expect("encode #2748 fixture")
    }

    fn check_flexible_binomial_payload(link: StandardLink, link_name: &str) {
        let dataset = six_column_flexible_binomial_fixture();
        let formula = format!("y ~ x0 + x1 + x2 + x3 + x4 + link(type=flexible({link_name}))");
        let config = FitConfig {
            family: Some("binomial".to_string()),
            ..FitConfig::default()
        };
        let FitResult::Standard(result) = fit_from_formula(&formula, &dataset, &config)
            .expect("the small identifiable flexible-link fixture must fit")
        else {
            panic!("flexible-link formula did not produce a standard fit");
        };
        let mean_dim = result.design.design.ncols();
        let raw_dim = result
            .fit
            .geometry
            .as_ref()
            .expect("joint flexible fit must retain coefficient geometry")
            .coefficient_gauge
            .raw_total();
        assert_eq!(mean_dim, 6, "fixture must reproduce the base width");
        assert_eq!(raw_dim, 17, "fixture must reproduce #2748's 6 -> 17 join");
        let expected_family =
            LikelihoodSpec::new(ResponseFamily::Binomial, InverseLink::Standard(link));
        assert_eq!(
            result.fit.likelihood_family.as_ref(),
            Some(&expected_family),
            "the custom link-wiggle solve must retain the response likelihood",
        );

        let payload = assemble_standard_payload(StandardPayloadInputs {
            formula: formula.to_string(),
            dataset: &dataset,
            fit_config: &config,
            result,
        })
        .expect("payload assembly must use the full realized raw penalty topology");
        let encoded = serde_json::to_vec(&payload).expect("serialize flexible binomial payload");
        let payload: FittedModelPayload =
            serde_json::from_slice(&encoded).expect("reload flexible binomial payload");
        assert_eq!(payload.family, expected_family.name());
        match &payload.family_state {
            FittedFamily::Standard { likelihood, link: saved_link, .. } => {
                assert_eq!(likelihood, &expected_family);
                assert_eq!(*saved_link, Some(link));
            }
            other => panic!("flexible binomial payload has wrong family state: {other:?}"),
        }
        let fit = payload
            .fit_result
            .expect("standard payload must retain its canonical fit result");
        assert_eq!(fit.likelihood_family.as_ref(), Some(&expected_family));
        // x0..x4 each carry the default null-recovery ridge (b7b874a2a), so beside the
        // full-rank LinkWiggle penalty only the intercept stays unpenalized.
        assert_eq!(
            fit.artifacts.null_space_dim,
            Some(1),
            "the five linear ridges and the full-rank LinkWiggle penalty leave only the intercept unpenalized",
        );
        assert!(
            fit.artifacts
                .null_space_logdet
                .is_some_and(f64::is_finite),
            "the null-space Hessian log-determinant must be finite",
        );

        // The corrected degrees of freedom take the curvature the criterion reads. The saved
        // `H − S(λ)` also has the bending of the link in it, which can turn their sign.
        let trace = fit
            .artifacts
            .criterion_correction_trace
            .expect("a learned link records the trace of its criterion's curvature");
        assert!(trace > 0.0, "a log-concave link has no negative curvature there: {trace}");
        let gram = fit.saved_frame_weighted_gram().expect("the gauge of a learned link is square");
        let observed = (gram.expect("the likelihood's curvature").as_ref()
            * fit.smoothing_correction_first_order().expect("the smoothing correction"))
        .sum();
        assert!(
            (observed - trace).abs() > 1e-6 * trace,
            "the fixture's link bends, so the two curvatures differ: {observed} and {trace}",
        );
        let edf = gam_solve::inference::information_criteria::information_criteria(&fit, -1.0)
            .expect("the criteria of a learned link")
            .edf;
        assert_eq!(edf.corrected, Some(edf.conditional + trace));
    }

    #[test]
    fn flexible_fit_payload_uses_the_full_six_plus_eleven_penalty_topology_2748() {
        check_flexible_binomial_payload(StandardLink::Logit, "logit");
    }

    #[test]
    fn flexible_probit_payload_preserves_its_binomial_response_scale_2748() {
        check_flexible_binomial_payload(StandardLink::Probit, "probit");
    }

    /// A link much steeper in its middle than the probit: `Φ⁻¹(p) = −1.5 + 3/(1 + e^{−8η})`. The
    /// fitted link presses on its monotonicity bounds with negative curvature across them (gam#4638).
    fn steep_link_fixture(seed: u64) -> EncodedDataset {
        const N: usize = 2000;
        let mut state = seed;
        let mut uniform = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let headers = ["y", "x1", "x2"].into_iter().map(String::from).collect();
        let rows = (0..N)
            .map(|_| {
                let x1 = 3.0 * uniform() - 1.5;
                let x2 = 3.0 * uniform() - 1.5;
                let eta = 0.9 * x1 - 0.6 * x2;
                let q = -1.5 + 3.0 / (1.0 + (-8.0 * eta).exp());
                let y = usize::from(uniform() < gam_math::probability::normal_cdf(q));
                StringRecord::from(vec![y.to_string(), x1.to_string(), x2.to_string()])
            })
            .collect();
        encode_recordswith_inferred_schema(headers, rows).expect("encode the steep link")
    }

    /// The mode of a learned link may be held by its monotonicity bounds alone, with negative
    /// curvature across them. The fit has a posterior there: a mean inside the bounds, a covariance
    /// and a saved precision that is positive definite, and it says that curvature was added. Its
    /// degrees of freedom are at least the intercept's one and at most one for each coefficient.
    #[test]
    fn a_link_held_by_its_monotonicity_bounds_has_a_posterior_4638() {
        let formula = "y ~ x1 + x2 + link(type=flexible(probit))";
        let config = FitConfig { family: Some("binomial".to_string()), ..FitConfig::default() };
        // Not every table of this kind leaves the curvature negative.
        let (dataset, result) = (1..=8)
            .find_map(|seed| {
                let dataset = steep_link_fixture(seed);
                let FitResult::Standard(result) = fit_from_formula(formula, &dataset, &config)
                    .unwrap_or_else(|error| panic!("the steep link must fit, seed {seed}: {error}"))
                else {
                    panic!("a learned link is a standard fit");
                };
                let edf = result.fit.edf_total().expect("the fit has degrees of freedom");
                let coefficients = result.fit.beta_flat().len() as f64;
                assert!((1.0..=coefficients).contains(&edf), "seed {seed}: {edf} of {coefficients}");
                let posterior = result.fit.geometry.as_ref()?.constrained_posterior.as_ref()?;
                posterior.added_curvature.is_some().then_some((dataset, result))
            })
            .expect("one of eight steep links is held by its bounds and not by its curvature");
        let geometry = result.fit.geometry.as_ref().expect("the joint fit keeps its geometry");
        let posterior = geometry.constrained_posterior.as_ref().expect("the link is constrained");
        let added = posterior.added_curvature.as_ref().expect("the bounds hold this mode, not its curvature");
        println!("lowest curvature {:.4e} of the squared multipliers: {}", added.lowest, added.evidence.summary());
        assert!(added.lowest < 0.0);
        let added_lowest = added.lowest;
        let mean = posterior.posterior_mean().expect("the posterior has a mean");
        let slack = posterior.constraints.a.dot(&mean) - &posterior.constraints.b;
        assert!(slack.iter().all(|&s| s > 0.0), "the mean lies inside the bounds: {slack:?}");
        let covariance = result.fit.beta_covariance().expect("the fit has a covariance");
        assert!(covariance.diag().iter().all(|&v| v > 0.0 && v.is_finite()), "{:?}", covariance.diag());
        gam_linalg::utils::certified_spd_factorize(
            geometry.penalized_hessian.as_array(),
            gam_linalg::roundoff::SymmetricAssembly::Mirrored,
            "saved precision",
        )
        .expect("the saved precision is that of the law the moments come from");
        let payload = assemble_standard_payload(StandardPayloadInputs {
            formula: formula.to_string(),
            dataset: &dataset,
            fit_config: &config,
            result,
        })
        .expect("the fit can be saved");
        let bytes = serde_json::to_vec(&payload).expect("serialize the payload");
        let payload: FittedModelPayload = serde_json::from_slice(&bytes).expect("reload the payload");
        let model = crate::inference::model::FittedModel::from_payload(payload.clone());
        let summary = crate::inference::saved_summary::saved_model_summary(&model).expect("the model has a summary");
        assert!(summary.notes.iter().any(|note| note.starts_with("Constraints hold this fit")), "{:?}", summary.notes);
        let saved = payload.fit_result.expect("the payload keeps its fit");
        let saved = saved.geometry.and_then(|g| g.constrained_posterior).expect("the posterior is saved");
        assert_eq!(saved.added_curvature.map(|a| a.lowest), Some(added_lowest));
    }

    /// A deterministic Gaussian fixture: `n = 300`, `y = sin(1.5 x)` plus an
    /// irrational-rotation perturbation, so no RNG state is involved.
    fn gaussian_sine_fixture() -> EncodedDataset {
        const N: usize = 300;
        let headers = ["y", "x"].into_iter().map(String::from).collect();
        let rows = (0..N)
            .map(|row| {
                let x = -3.0 + 6.0 * row as f64 / (N - 1) as f64;
                let perturbation = ((row + 1) as f64 * 0.618_033_988_749_894_9).fract() - 0.5;
                let y = (1.5 * x).sin() + perturbation;
                StringRecord::from(vec![y.to_string(), x.to_string()])
            })
            .collect();
        encode_recordswith_inferred_schema(headers, rows).expect("encode gaussian sine fixture")
    }

    /// `y ~ 1` has no penalty block, so its one coefficient is unpenalized and the
    /// null-space normalizer must run over it exactly as it runs over the
    /// intercept direction of `y ~ x`, whose slope carries the default ridge. Both
    /// report `q = 1` and, with unit weights, `log|H_null| = log n`. The empty-
    /// penalty branch used to report `q = 0` and switch the normalizer off.
    #[test]
    fn empty_penalty_fit_normalizes_over_its_unpenalized_intercept_2627() {
        let dataset = gaussian_sine_fixture();
        let config = FitConfig::default();
        let n = dataset.values.nrows() as f64;
        for formula in ["y ~ 1", "y ~ x"] {
            let FitResult::Standard(result) = fit_from_formula(formula, &dataset, &config)
                .unwrap_or_else(|error| panic!("{formula} must fit: {error}"))
            else {
                panic!("{formula} did not produce a standard fit");
            };
            let raw_dim = result.design.design.ncols();
            let payload = assemble_standard_payload(StandardPayloadInputs {
                formula: formula.to_string(),
                dataset: &dataset,
                fit_config: &config,
                result,
            })
            .unwrap_or_else(|error| panic!("{formula} payload must assemble: {error}"));
            let fit = payload
                .fit_result
                .expect("standard payload must retain its canonical fit result");
            assert_eq!(
                fit.artifacts.null_space_dim,
                Some(1),
                "{formula}: only the intercept is unpenalized"
            );
            let logdet = fit
                .artifacts
                .null_space_logdet
                .expect("null-space Hessian log-determinant must be published");
            // The restriction is accepted up to the pullback's own backward-error
            // limit, sqrt(eps) per raw column, so that is the resolution of the value.
            let resolution = f64::EPSILON.sqrt() * raw_dim as f64 * n.ln();
            assert!(
                (logdet - n.ln()).abs() <= resolution,
                "{formula}: null-space log-determinant {logdet} is not log n = {} \
                 (resolution {resolution:e})",
                n.ln()
            );
        }
    }
}

#[cfg(test)]
mod latent_saved_baseline_tests {
    use super::*;
    use crate::fit_orchestration::{FitRequest, FitResult, fit_model, materialize};
    use crate::inference::model::FittedModel;
    use crate::survival::lognormal_kernel::{
        FrailtyScale, FrailtySpec, HazardLoading,
    };
    use crate::survival::predict::{
        SurvivalPredictEstimand, SurvivalPredictRequest, predict_latent_window_survival,
    };
    use csv::StringRecord;
    use ndarray::Array1;

    /// Deterministic Weibull survival rows with a covariate effect and
    /// administrative censoring, encoded through the ordinary schema inference.
    fn weibull_survival_dataset(n: usize) -> EncodedDataset {
        let headers = vec!["time".to_string(), "status".to_string(), "x".to_string()];
        let records = (0..n)
            .map(|i| {
                let x = ((i * 37) % n) as f64 / n as f64;
                let u = (((i * 53 + 11) % 97) as f64 + 0.5) / 97.0;
                let event_time = 60.0 * (-u.ln() / (0.8 * x).exp()).powf(1.0 / 1.4);
                let censor_time = 20.0 + 100.0 * ((((i * 29 + 7) % 83) as f64 + 0.5) / 83.0);
                let (time, status) = if event_time <= censor_time {
                    (event_time, 1.0)
                } else {
                    (censor_time, 0.0)
                };
                StringRecord::from(vec![time.to_string(), status.to_string(), x.to_string()])
            })
            .collect();
        gam_data::encode_recordswith_inferred_schema(headers, records)
            .expect("encode synthetic latent survival rows")
    }

    fn saved_window_log_survival(model: &FittedModel, data: &EncodedDataset) -> Array1<f64> {
        let col_map = data.column_map();
        let zeros = Array1::<f64>::zeros(data.values.nrows());
        predict_latent_window_survival(SurvivalPredictRequest {
            model,
            data: data.values.view(),
            col_map: &col_map,
            training_headers: Some(&data.headers),
            primary_offset: &zeros,
            noise_offset: &zeros,
            time_grid: None,
            with_uncertainty: false,
            estimand: SurvivalPredictEstimand::Plugin,
        })
        .expect("saved latent survival model must predict at the training rows")
        .window_survival
        .mapv(f64::ln)
    }

    fn max_abs_gap(left: &Array1<f64>, right: &Array1<f64>) -> f64 {
        left.iter()
            .zip(right.iter())
            .fold(0.0_f64, |acc, (l, r)| acc.max((l - r).abs()))
    }

    /// #2714: a saved latent survival model predicts with the baseline its time
    /// coefficients were fitted against. The payload used to re-parse the user's
    /// `FitConfig`, which persisted the seed baseline instead of the fitted one,
    /// and failed outright when scale and shape were unset.
    ///
    /// The in-memory side is evaluated from the fit's own coefficients and the
    /// request's realized time designs and offsets; nothing there is rebuilt from
    /// saved fields. The positive control persists a different shape and must
    /// move the predictions far past the agreement bar, so a payload that saved
    /// the wrong baseline cannot pass.
    #[test]
    fn saved_latent_survival_model_predicts_at_its_fitted_baseline_2714() {
        let n = 80;
        let data = weibull_survival_dataset(n);
        let formula = "Surv(time, status) ~ x";
        let sigma = 0.5;
        let config = FitConfig {
            survival_likelihood: Some("latent".to_string()),
            baseline_target: "weibull".to_string(),
            time_basis: "ispline".to_string(),
            frailty: FrailtySpec::HazardMultiplier {
                scale: FrailtyScale::Fixed { sigma },
                loading: HazardLoading::Full,
            },
            ..FitConfig::default()
        };
        assert!(
            config.baseline_scale.is_none() && config.baseline_shape.is_none(),
            "precondition: the pin covers the unset scale/shape configuration"
        );

        let materialized =
            materialize(formula, &data, &config).expect("latent survival formula must materialize");
        let survival_time_basis = materialized
            .survival_time_basis
            .clone()
            .expect("a materialized survival fit has its time basis");
        let FitRequest::LatentSurvival(request) = materialized.request else {
            panic!("survival_likelihood=latent must materialize a latent survival request");
        };
        let time_design_exit = request.spec.time_block.design_exit.clone();
        // The fit selects its baseline together with ρ (#2714), so the request's
        // prepared offsets belong to the seed baseline. The in-memory side realizes
        // them at the fitted chart point through the chart the fit itself uses;
        // nothing there is rebuilt from saved fields.
        let chart = crate::survival::construction::SurvivalBaselineOffsetChart::new(
            &request.spec.age_entry,
            &request.spec.age_exit,
            None,
            &request.spec.baseline_config,
            HazardLoading::Full,
            &request.spec.time_block.offset_entry,
            &request.spec.time_block.offset_exit,
            &request.spec.time_block.derivative_offset_exit,
            &Array1::zeros(n),
        )
        .expect("latent survival baseline chart")
        .expect("a Weibull baseline has chart coordinates");
        let unloaded_entry = request.spec.unloaded_mass_entry.clone();
        let unloaded_exit = request.spec.unloaded_mass_exit.clone();
        let mean_offset = request.spec.mean_offset.clone();
        let frailty = request.frailty.clone();

        let result = match fit_model(FitRequest::LatentSurvival(request)) {
            Ok(FitResult::LatentSurvival(result)) => result,
            Ok(_) => panic!("latent survival request returned another result variant"),
            Err(error) => panic!("latent survival fit failed: {error}"),
        };
        let fitted_baseline = result.baseline_config.clone();
        assert!(
            fitted_baseline.shape.is_some_and(|shape| shape != 1.0),
            "precondition: the fitted baseline shape must differ from the unset-shape seed 1.0, \
             otherwise persisting the seed and persisting the fit are indistinguishable here \
             (got {:?})",
            fitted_baseline.shape
        );
        let fitted_theta =
            crate::survival::construction::survival_baseline_theta_from_config(&fitted_baseline)
                .expect("fitted baseline chart coordinates")
                .expect("a Weibull baseline has chart coordinates");
        let fitted_offsets = chart
            .evaluate(&fitted_theta)
            .expect("the chart realizes the fitted baseline");

        let mean_beta = result
            .fit
            .block_by_role(gam_problem::BlockRole::Mean)
            .expect("latent survival fit carries a mean block")
            .beta
            .clone();
        let time_beta = result
            .fit
            .block_by_role(gam_problem::BlockRole::Time)
            .expect("latent survival fit carries a time block")
            .beta
            .clone();
        let eta = result.design.design.dot(&mean_beta) + &mean_offset;
        let q_exit = time_design_exit.dot(&time_beta) + &fitted_offsets.offset_exit;
        let quadrature = gam_solve::quadrature::QuadratureContext::new();
        let in_memory_log_survival = Array1::from_shape_fn(n, |row| {
            crate::survival::latent::latent_window_log_survival(
                &quadrature,
                // Every row enters at time zero.
                (f64::NEG_INFINITY, q_exit[row]),
                (unloaded_entry[row], unloaded_exit[row]),
                eta[row],
                sigma,
            )
            .expect("in-memory latent survival row evaluation")
        });

        let payload = payload_for_latent_survival(
            formula.to_string(),
            &data,
            &config,
            frailty,
            result,
            survival_time_basis,
        )
        .expect("a latent survival fit with baseline scale/shape unset must build its payload");
        assert_eq!(payload.survival_baseline_scale, fitted_baseline.scale);
        assert_eq!(payload.survival_baseline_shape, fitted_baseline.shape);

        let saved_log_survival =
            saved_window_log_survival(&FittedModel::from_payload(payload.clone()), &data);
        let agreement_gap = max_abs_gap(&saved_log_survival, &in_memory_log_survival);

        // The same saved law over a time grid: a grid time equal to a row's own exit
        // closes that row's window exactly where its own window closes, and no row's
        // fitted survival rises along the sorted grid.
        let saved_model = FittedModel::from_payload(payload.clone());
        let columns = data.column_map();
        let rows = data.values.nrows();
        let zeros = Array1::<f64>::zeros(rows);
        let mut grid: Vec<f64> = (0..4).map(|row| data.values[[row, columns["time"]]]).collect();
        grid.sort_by(f64::total_cmp);
        let grid_prediction = predict_latent_window_survival(SurvivalPredictRequest {
            model: &saved_model,
            data: data.values.view(),
            col_map: &columns,
            training_headers: Some(&data.headers),
            primary_offset: &zeros,
            noise_offset: &zeros,
            time_grid: Some(&grid),
            with_uncertainty: false,
            estimand: SurvivalPredictEstimand::Plugin,
        })
        .expect("a saved latent survival model must predict over a time grid");
        let grid_survival = grid_prediction
            .grid_survival
            .expect("a time-grid request must return the grid survival surface");
        assert_eq!(grid_survival.dim(), (rows, grid.len()));
        let mut matched_windows = 0usize;
        for (column, &time) in grid.iter().enumerate() {
            for row in 0..rows {
                if data.values[[row, columns["time"]]].to_bits() == time.to_bits() {
                    matched_windows += 1;
                    let own = grid_prediction.window_survival[row];
                    assert!(
                        (grid_survival[[row, column]] - own).abs() <= 1e-12,
                        "row {row}: the grid survival at its own exit {time} is {} but its window survival is {own}",
                        grid_survival[[row, column]]
                    );
                }
            }
        }
        assert!(
            matched_windows >= grid.len(),
            "precondition: every grid time is some row's own exit, matched {matched_windows} windows for {} times",
            grid.len()
        );
        for row in 0..rows {
            for column in 1..grid.len() {
                assert!(
                    grid_survival[[row, column]] <= grid_survival[[row, column - 1]],
                    "row {row}: fitted survival rises from {} at t={} to {} at t={}",
                    grid_survival[[row, column - 1]],
                    grid[column - 1],
                    grid_survival[[row, column]],
                    grid[column]
                );
            }
        }

        let mut seed_payload = payload;
        seed_payload.survival_baseline_shape = Some(1.0);
        let seed_log_survival =
            saved_window_log_survival(&FittedModel::from_payload(seed_payload), &data);
        let seed_gap = max_abs_gap(&seed_log_survival, &in_memory_log_survival);

        eprintln!(
            "[2714] saved latent baseline pin: fitted shape={:?} scale={:?} \
             agreement_gap={agreement_gap:.3e} seed_gap={seed_gap:.3e}",
            fitted_baseline.shape, fitted_baseline.scale
        );
        let bar = 1e-10;
        assert!(
            agreement_gap <= bar,
            "saved latent survival predictions disagree with the fit at its baseline: \
             max |log S_saved - log S_fit| = {agreement_gap:.3e} > {bar:.1e}"
        );
        assert!(
            seed_gap > 1e3 * bar,
            "positive control: persisting the seed shape must move the predictions past the \
             agreement bar, got max gap {seed_gap:.3e}"
        );
    }
}

#[cfg(test)]
mod survival_payload_decline_tests {
    use super::*;
    use crate::fit_orchestration::SurvivalTransformationFitResult;
    use csv::StringRecord;
    use gam_problem::BlockRole;
    use gam_problem::LinearInequalityConstraints;
    use gam_problem::types::{LikelihoodScaleMetadata, LogLikelihoodNormalization};
    use gam_solve::constrained_posterior::{
        ConePosteriorMomentDecline, ConePropernessEvidence, ConstrainedPosteriorGeometry,
    };
    use gam_solve::estimate::{FitArtifacts, FitGeometry, FittedBlock};
    use gam_solve::pirls::PirlsStatus;
    use ndarray::{Array1, Array2, array};

    /// A two-coefficient Royston-Parmar fit. Declined, it stores the mode `(0, 0.5)`
    /// on the bound `β₀ ≥ 0` under a typed moment decline and has no covariance;
    /// otherwise it carries a covariance and no constrained geometry.
    fn survival_fit(declined: bool) -> UnifiedFitResult {
        let geometry = declined.then(|| FitGeometry {
            coefficient_gauge: gam_problem::gauge::Gauge::identity(&[2]),
            penalized_hessian: array![[1.0, 0.0], [0.0, -2.0]].into(),
            constrained_posterior: Some(ConstrainedPosteriorGeometry::with_decline(
                LinearInequalityConstraints::new(array![[1.0, 0.0]], array![0.0])
                    .expect("a 1x2 inequality system with a matching bound is well formed"),
                array![0.0, 0.5],
                ConePosteriorMomentDecline {
                    ambient_precision_failure: "fixture: the ambient precision is indefinite"
                        .to_string(),
                    properness: ConePropernessEvidence::CertificationFailed {
                        reason: "fixture: properness was not certified".to_string(),
                    },
                    active_rows: vec![0],
                },
            )),
            working: None,
        });
        UnifiedFitResult::try_from_parts(gam_solve::estimate::UnifiedFitResultParts {
            blocks: vec![FittedBlock {
                beta: array![0.0, 0.5],
                role: BlockRole::Threshold,
                edf: 0.0,
                lambdas: Array1::zeros(0),
            }],
            training_sample_size: 16,
            training_response_fingerprint: None,
            log_lambdas: Array1::zeros(0),
            lambdas: Array1::zeros(0),
            likelihood_family: Some(LikelihoodSpec::royston_parmar()),
            likelihood_scale: LikelihoodScaleMetadata::Unspecified,
            log_likelihood_normalization: LogLikelihoodNormalization::Full,
            log_likelihood: 0.0,
            deviance: 0.0,
            reml_score: Some(0.0),
            stable_penalty_term: 0.0,
            penalized_objective: Some(0.0),
            outer_iterations: 0,
            outer_converged: true,
            outer_gradient_norm: None,
            standard_deviation: 1.0,
            covariance_conditional: (!declined).then(|| Array2::eye(2)),
            covariance_corrected: None,
            inference: None,
            fitted_link: FittedLinkState::Standard(None),
            geometry,
            block_states: Vec::new(),
            pirls_status: PirlsStatus::Converged,
            max_abs_eta: 0.0,
            constraint_kkt: None,
            artifacts: FitArtifacts {
                pirls: None,
                ..Default::default()
            },
            inner_cycles: 0,
        })
        .expect("the survival fixture fit must assemble")
    }

    /// #979 ruling (c), gnomon#2336: a fit that keeps its optimizer mode under a
    /// moment decline is saved with that mode, and the saved fit keeps the typed
    /// decline, so every consumer of posterior moments still refuses it, naming the
    /// operation, the missing estimand and the decline's own reason. The control is
    /// the same fit with reportable moments, which must still assemble.
    #[test]
    fn a_declined_survival_fit_is_saved_with_its_mode_and_its_decline_979() {
        let data = gam_data::encode_recordswith_inferred_schema(
            ["time", "status", "x"].map(String::from).to_vec(),
            [["1.0", "1", "0.5"], ["2.0", "0", "-0.5"]].map(|row| StringRecord::from(row.to_vec())).to_vec(),
        )
        .expect("two survival rows must encode");
        let save = |declined: bool| {
            payload_for_survival_transformation(
                "Surv(time, status) ~ x".to_string(),
                &data,
                &FitConfig::default(),
                SurvivalTransformationFitResult {
                    fit: survival_fit(declined),
                    resolvedspec: TermCollectionSpec {
                        linear_terms: Vec::new(),
                        random_effect_terms: Vec::new(),
                        smooth_terms: Vec::new(),
                        level: Default::default(),
                    },
                    baseline_cfg: parse_survival_baseline_config("linear", None, None, None, None)
                        .expect("a linear baseline has no parameters"),
                    likelihood_mode: SurvivalLikelihoodMode::Transformation,
                    time_basis: SavedSurvivalTimeBasis {
                        basisname: "linear".to_string(),
                        degree: None,
                        knots: None,
                        keep_cols: None,
                        anchor: 0.0,
                    },
                    time_base_ncols: 2,
                },
            )
        };
        let payload = save(true).expect("a declined fit saves its converged mode");
        let saved = payload
            .fit_result
            .as_ref()
            .expect("the declined payload must carry its fit");
        assert!(
            saved.posterior_moment_decline().is_some(),
            "the saved fit must keep its typed moment decline"
        );
        let refusal = saved
            .require_posterior_mean("saved-model covariance summary")
            .expect_err("a saved declined fit has no posterior mean")
            .to_string();
        for needle in [
            "saved-model covariance summary",
            "posterior-mean",
            "the ambient precision is indefinite",
        ] {
            assert!(
                refusal.contains(needle),
                "the refusal must name {needle:?}, got: {refusal}"
            );
        }
        let payload =
            save(false).expect("a fit with reportable posterior moments must assemble");
        assert!(payload.fit_result.is_some(), "the control payload must carry its fit");
    }
}
