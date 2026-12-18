//! The Bernoulli marginal-slope fit: the law of its score, its blocks and its family, the outer
//! search, the certificate of that law at the converged fit, and the covariance with the score's own
//! estimation in it.

use super::block_specs::{
    BmsSurfaces, GAUGE_PRIORITY_MARGINAL, GAUGE_PRIORITY_SLOPE, ReducedSlopeReparam,
    bernoulli_marginal_slope_runaway_error, build_reduced_slope_reparam,
    learned_frailty_identification, push_deviation_aux_blockspecs, reduced_slope_saved_frame,
    reparameterize_slope_design_reduced,
};
use super::empirical_measure_sensitivity::{
    EmpiricalGeneratedRegressorChannel, EmpiricalZGridBuild, ScoreZetaChannels,
    classify_empirical_generated_regressor_channel, rigid_empirical_score_zeta_channels,
};
use super::family::*;
use super::gradient_paths::*;
use super::install_flex::validate_spec;
use super::pilot_total_jacobian::{BmsCalibratedPilot, BmsPilotInputs};
use super::*;
use crate::custom_family::{
    CustomFamilyHyperLayout, SharedCustomFamilyHyperLayout, custom_family_outer_hessian_absence,
    evaluate_custom_family_joint_hyper_best_mode_shared,
    fit_custom_family_fixed_log_lambdas_from_mode_selection,
    joint_hyper_options_for_outer_tolerance, upgrade_custom_family_joint_hyper_mode_shared,
};
use crate::exact_mode_branch::{ExactCoefficientModeBranch, OuterWalkSignals};
use crate::fit_orchestration::FitFailure;
use crate::fit_orchestration::drivers::{
    ExactJointEvaluation, ExactJointRefusal, SpatialFitProvenance,
    build_term_collection_designs_and_freeze_joint, optimize_spatial_length_scale_exact_joint_typed,
    realized_blocks_rho_domain, spatial_length_scale_term_indices,
};
use crate::location_scale_engine::build_location_scale_exact_joint_setup;
use crate::spatial_psi_bridge::{
    CoefficientSpatialPsiBlockTransform, build_block_spatial_psi_derivatives,
    build_block_spatial_psi_derivatives_with_transform,
};
use crate::survival::lognormal_kernel::{FrailtyIdentification, FrailtyScale};
use gam_problem::EstimationError;
use gam_problem::jeffreys_arming::JeffreysArmingEvidence;
use gam_solve::estimate::CovarianceDeclined;
use gam_terms::smooth::SpatialLengthScaleOptimizationOptions;
use std::cell::RefCell;

const CONTEXT: &str = "bernoulli marginal-slope";

pub(crate) fn fit_bernoulli_marginal_slope_terms(
    data: ArrayView2<'_, f64>,
    spec: BernoulliMarginalSlopeTermSpec,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<BernoulliMarginalSlopeFitResult, FitFailure> {
    // #3164: the Jeffreys/Firth arming lifecycle runs over the whole route, so every inner solve,
    // outer evaluation and final fit of a run is on one member: unarmed first, then armed once on
    // that run's typed evidence (#979). A search that failed contributes its last evaluation's
    // refusal, which `search_refusal` holds, since the joint driver renders evaluation refusals as
    // text.
    let search_refusal = RefCell::new(None);
    let route = |armed| {
        fit_on_a_certified_law(data, &spec, options, kappa_options, armed, &search_refusal)
    };
    crate::custom_family::arm_on_evidence(
        route(false),
        |result| &mut result.fit,
        |failure: &FitFailure| {
            failure
                .jeffreys_arming_evidence()
                .or_else(|| search_refusal.take())
        },
        |_, _| route(true),
    )
}

/// gam#2926: a closed form the adequacy screen chose, and the arm a moving law was fitted on, are
/// certified at the converged fit. When the certificate prefers another law, the same spec is solved
/// again on it from the converged coefficients; that solve carries the certificate and takes no
/// other.
fn fit_on_a_certified_law(
    data: ArrayView2<'_, f64>,
    spec: &BernoulliMarginalSlopeTermSpec,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
    armed: bool,
    search_refusal: &RefCell<Option<JeffreysArmingEvidence>>,
) -> Result<BernoulliMarginalSlopeFitResult, FitFailure> {
    let fit = |preferred| {
        fit_on_one_law(data, spec.clone(), options, kappa_options, preferred, armed, search_refusal)
    };
    let preferred = match fit(None)? {
        CertifiedFit::Fitted(result) => return Ok(*result),
        CertifiedFit::ReSolve(preferred) => preferred,
    };
    match fit(Some(preferred))? {
        CertifiedFit::Fitted(result) => Ok(*result),
        CertifiedFit::ReSolve(_) => Err(FitFailure::invariant(
            "bernoulli marginal-slope: a re-solve on the law its certificate chose asked to be \
             re-solved again, but it carries that certificate",
        )),
    }
}

/// One fit's outcome under its latent-law certificate.
enum CertifiedFit {
    Fitted(Box<BernoulliMarginalSlopeFitResult>),
    ReSolve(PreferredLaw),
}

/// What a converged fit whose certificate prefers another law hands the re-solve on that law
/// (gam#2926): the law and the label the re-solved fit records, which carries the certificate that
/// chose it, and the coefficients it starts from.
struct PreferredLaw {
    decision: LatentMeasureDecision,
    hints: ThetaHints,
}

fn fit_on_one_law(
    data: ArrayView2<'_, f64>,
    spec: BernoulliMarginalSlopeTermSpec,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
    preferred: Option<PreferredLaw>,
    armed: bool,
    search_refusal: &RefCell<Option<JeffreysArmingEvidence>>,
) -> Result<CertifiedFit, FitFailure> {
    search_refusal.replace(None);
    let (decision, start) = match preferred {
        Some(PreferredLaw { decision, hints }) => (Some(decision), hints),
        None => (None, ThetaHints::default()),
    };
    let (problem, cross_block_warnings) = FitProblem::new(data, spec, options, decision, armed)?;
    let mut converged = problem.search(kappa_options, &start, search_refusal)?;
    if let Some(law) = problem.intercept_warm_starts.anchor_law.as_ref() {
        log::debug!(
            "[bernoulli marginal-slope anchor] root slots over the fit: {} (gam#2943 part 3(iii))",
            law.counts()
        );
    }
    let mut consumed = problem.law.consumed.clone();
    if let Some(preferred) = problem.certify_closed_form(&converged, &mut consumed)? {
        return Ok(CertifiedFit::ReSolve(preferred));
    }
    if let Some(preferred) = problem.certify_moving_law(&converged, &mut consumed)? {
        return Ok(CertifiedFit::ReSolve(preferred));
    }
    problem.add_score_estimation_to_covariance(&mut converged)?;
    // Only after the correction does the fit leave the fitted `G·T` coordinates for the full-width
    // `G` frame of prediction and reporting, and it leaves as a whole (gam#3021): lifting the slope
    // block alone left the flat β, both covariances and the coefficient gauge at the reduced width,
    // a payload the loader refuses.
    if let Some(reduced) = problem.reduced_slope.as_ref() {
        let frame = reduced_slope_saved_frame(reduced, &converged.fit.blocks)
            .map_err(FitFailure::invariant)?;
        converged
            .fit
            .lift_to_saved_frame(&frame)
            .map_err(|err| FitFailure::from(err).context("bms reduced-slope saved frame"))?;
    }
    let Converged { mut specs, mut designs, fit, sigma } = converged;
    let conditional = conditional_calibration(&problem.law).is_some()
        || problem.residual.as_ref().is_some_and(|runtime| runtime.field.is_conditional());
    Ok(CertifiedFit::Fitted(Box::new(BernoulliMarginalSlopeFitResult {
        fit,
        marginalspec_resolved: specs.remove(0),
        slopespec_resolved: specs.remove(0),
        marginal_design: designs.remove(0),
        slope_design: designs.remove(0),
        baseline_marginal: problem.baseline.0,
        baseline_slope: problem.baseline.1,
        z_normalization: problem.normalization,
        latent_measure: problem.law.kind,
        score_warp_runtime: problem.score_warp.map(|prepared| prepared.runtime),
        link_dev_runtime: problem.link_dev.map(|prepared| prepared.runtime),
        gaussian_frailty_sd: sigma,
        cross_block_warnings,
        latent_law_consumed: consumed,
        latent_z_conditional_calibration: match problem.law.calibration {
            LatentMeasureCalibration::None => None,
            LatentMeasureCalibration::ConditionalLocationScale(calibration) => Some(calibration),
        },
        latent_conditioning_spec: conditional.then_some(problem.conditioning_spec),
        latent_score: problem.z.as_ref().clone(),
        residual_repair: problem.residual.map(|runtime| runtime.geometry.clone()),
    })))
}

/// Everything of one fit that its outer search does not move. Specs and designs stand in the order
/// marginal, slope.
struct FitProblem<'a> {
    data: ArrayView2<'a, f64>,
    options: &'a BlockwiseFitOptions,
    /// The caller's spec, its offsets composed with those of the designs, and the slope's in the
    /// units of `z`.
    spec: BernoulliMarginalSlopeTermSpec,
    /// Whether the fit carries the Jeffreys term (#3164).
    armed: bool,
    specs: Vec<TermCollectionSpec>,
    designs: Vec<TermCollectionDesign>,
    /// What rebuilds the marginal design of `designs`, the span the score's law is conditioned on.
    conditioning_spec: TermCollectionSpec,
    y: Arc<Array1<f64>>,
    weights: Arc<Array1<f64>>,
    /// The score as the row kernel reads it.
    z: Arc<Array1<f64>>,
    /// The law the rows are anchored on, on the axis of `z`.
    law: LatentMeasureDecision,
    /// The weighted mean and SD of the score as given.
    standard_units: (f64, f64),
    normalization: SavedLatentZNormalization,
    /// Intercept and slope of the pooled probit, the slope before the frailty shrinks it.
    baseline: (f64, f64),
    /// The frailty's SD: fixed, or where a learned one starts.
    sigma: Option<f64>,
    /// Seed and bounds of `ln σ`, for a frailty whose SD is learned.
    learned_log_sigma: Option<(f64, f64, f64)>,
    residual: Option<Arc<ResidualBlockRuntime>>,
    score_warp: Option<DeviationPrepared>,
    link_dev: Option<DeviationPrepared>,
    reduced_slope: Option<ReducedSlopeReparam>,
    intercept_warm_starts: Arc<BernoulliInterceptWarmStartCache>,
}

/// What the outer search found, the slope block in the coordinates it was fitted in.
struct Converged {
    specs: Vec<TermCollectionSpec>,
    designs: Vec<TermCollectionDesign>,
    fit: UnifiedFitResult,
    sigma: Option<f64>,
}

impl<'a> FitProblem<'a> {
    /// The helpers called here still return text, so each call raises it under the category of that
    /// helper's contract (#2937): input for the spec, the score and the bases and for a dense
    /// footprint the resource policy refuses; numerical for the pilot solves, link inversions,
    /// projections and the identifiability compile; invariant for the fit's own calibrations.
    fn new(
        data: ArrayView2<'a, f64>,
        mut spec: BernoulliMarginalSlopeTermSpec,
        options: &'a BlockwiseFitOptions,
        decision: Option<LatentMeasureDecision>,
        armed: bool,
    ) -> Result<(Self, Vec<CrossBlockIdentifiabilityWarning>), FitFailure> {
        validate_spec(data, &spec).map_err(FitFailure::input)?;
        // gam#3231: the axis a fit on an uncalibrated finite law solves in. A score without spread,
        // or on fewer than two effective rows, has none and is refused.
        let standard_units =
            weighted_location_scale(&spec.z, &spec.weights, "bernoulli-marginal-slope")
                .map_err(FitFailure::input)?;
        let (sigma, learned_log_sigma) = match &spec.frailty {
            FrailtySpec::None => (None, None),
            FrailtySpec::GaussianShift { scale } => {
                let (FrailtyScale::Fixed { sigma }
                | FrailtyScale::Learned { initial_sigma: sigma }) = *scale;
                (Some(sigma), scale.learned_log_sigma_coordinate())
            }
            FrailtySpec::HazardMultiplier { .. } => {
                return Err(FitFailure::invariant(
                    "internal: validate_spec should have rejected unsupported marginal-slope frailty",
                ));
            }
        };
        let probit_scale = probit_frailty_scale(sigma);
        let (_, specs) = build_term_collection_designs_and_freeze_joint(
            data,
            &[spec.marginalspec.clone(), spec.slopespec.clone()],
        )?;
        // The designs are built once more, from the frozen specs, as every build of the search is.
        // The captured identifiability transform changes the coefficient chart of the penalties, and
        // with it how many there are: counted on the raw designs, the outer coordinates did not fit
        // the evaluator's.
        let (designs, mut frozen) = build_term_collection_designs_and_freeze_joint(data, &specs)
            .map_err(|e| FitFailure::from(e).context("failed to rebuild frozen probe BMS joint designs"))?;
        let conditioning_spec = frozen.swap_remove(0);
        let (marginal_design, slope_design) = (&designs[0], &designs[1]);
        spec.marginal_offset =
            marginal_design.compose_offset(spec.marginal_offset.view(), "BMS marginal block")?;
        spec.slope_offset =
            slope_design.compose_offset(spec.slope_offset.view(), "BMS slope block")?;

        // #905/gam#2926: the conditional-law test conditions on the marginal-index span a(C), which
        // is exactly where the `b(C)·m(C)` leakage lives, and a local law is estimated by context
        // over the covariates that span is built from.
        let conditioning = marginal_design
            .design
            .try_to_dense_arc("bernoulli marginal-slope conditional latent-z gate")
            .map_err(FitFailure::input)?;
        let mut law = match decision {
            Some(decision) => decision,
            None => latent_law_of(data, &spec, &specs[0], conditioning.view())?,
        };
        if let Some(candidates) = law.moving_law.as_mut() {
            candidates.set_standard_units(standard_units.0, standard_units.1);
        }
        let (kind, (mean, sd)) =
            finite_law_in_standard_units(law.kind, &law.calibration, standard_units)
                .map_err(FitFailure::invariant)?;
        law.kind = kind;
        let normalization = SavedLatentZNormalization { mean, sd };
        // The slope offset is a slope on the score as given; on the fit's score `(z − mean)/sd` the
        // same slope is `sd` times it. Prediction applies the identical factor.
        spec.slope_offset *= sd;
        // gam#3016: the training score is the raw score through the one fitted score map, the saved
        // normalisation and then, under the declared conditional location-scale law only,
        // ζ = (z − m(C))/√v(C) on the marginal-index span. Prediction and
        // `FittedModel::latent_conditional_residual` apply the same map to their rows.
        let z = FittedLatentScoreMap {
            normalization: &normalization,
            conditional: conditional_calibration(&law),
        }
        .apply(
            &spec.z,
            Some(conditioning.view()),
            "bernoulli marginal-slope training rows",
        )
        .map_err(|error| FitFailure::invariant(error.to_string()))?;

        // gam#2924: the residual repair block, gated and bound to the calibrated score on the
        // marginal-index span. Every unsupported combination is a typed refusal.
        let residual = match spec.residual.as_ref() {
            None => None,
            Some(_) if spec.score_warp.is_some() || spec.link_dev.is_some() => {
                return Err(ResidualRepairRefusal::FlexBlocksUnsupported.into());
            }
            Some(_) if learned_log_sigma.is_some() => {
                return Err(ResidualRepairRefusal::LearnedFrailtyUnsupported.into());
            }
            Some(residual) => {
                let runtime = ResidualBlockRuntime::fit(
                    residual,
                    z.view(),
                    spec.weights.view(),
                    conditioning.view(),
                )?;
                log::debug!(
                    "[BMS residual repair] {} centred column(s) admitted; joint (z, r) covariance \
                     is {}",
                    runtime.width(),
                    if runtime.field.is_conditional() { "conditional Σ(a)" } else { "pooled" }
                );
                Some(Arc::new(runtime))
            }
        };

        // Unarmed, a latent score that separates the outcomes gives the pooled probit no finite
        // mode: its certificate is typed arming evidence, so the route solves again armed, where the
        // pilot is the Jeffreys-penalized mode (#3217). Every other refusal is Unclassified by name
        // (#2937): the pilot refuses the data and reports its own Newton solve's failure in the same
        // text.
        let pilot = pooled_probit_baseline(&spec.y, &z, &spec.weights, armed).map_err(
            |refusal| match refusal {
                PooledPilotRefusal::Separated(separation) => {
                    FitFailure::from(EstimationError::PrefitLatentScoreSeparationDetected {
                        threshold: separation.threshold,
                        positive_above_threshold: separation.positive_above_threshold,
                    })
                }
                PooledPilotRefusal::Refused(reason) => FitFailure::unclassified(reason),
            },
        )?;
        // The marginal index is the pilot's own probit intercept: `q = η` exactly (gam#2978), with no
        // probability formed and inverted.
        require_probit_marginal_slope_link(&spec.base_link, "bernoulli marginal-slope baseline")
            .map_err(FitFailure::numerical)?;
        let baseline = (pilot.0, pilot.1 / probit_scale);
        if learned_log_sigma.is_some() {
            require_identified_frailty(slope_design, &spec.slope_offset, baseline.1)?;
        }

        let mut warnings = Vec::new();
        let [score_warp, link_dev] = deviation_blocks(
            &spec,
            &z,
            &law.kind,
            [marginal_design, slope_design],
            baseline,
            probit_scale,
            &mut warnings,
        )?;
        // The slope is always fitted in a full-rank basis `T` whose effective weighted columns are
        // orthogonal to the marginal span, which removes the direction the two surfaces share. The
        // inner product is that of the probit row metric `w·φ(η)²/(μ(1−μ))` at the rigid pilot, the
        // one of the joint Hessian: a Euclidean orthogonality would leave an alias that Hessian sees
        // as a near-null direction. `T` depends on neither β nor ρ.
        let rigid_eta = rigid_pooled_probit_pilot_eta(
            &spec.base_link,
            &z,
            &spec.marginal_offset,
            &spec.slope_offset,
            baseline.0,
            baseline.1,
            probit_scale,
        )
        .map_err(FitFailure::numerical)?;
        let z = Arc::new(z);
        let reduced_slope = BmsSurfaces::new(
            [marginal_design, slope_design],
            [&spec.marginal_offset, &spec.slope_offset],
            baseline,
            Arc::clone(&z),
        )
        .and_then(|surfaces| {
            let row_metric = pilot_irls_hessian_row_metric_at_eta(&rigid_eta, &spec.weights);
            build_reduced_slope_reparam(&surfaces, &row_metric, probit_scale)
        })
        .map_err(FitFailure::numerical)?;
        let intercept_warm_starts =
            new_intercept_warm_start_cache_on_law(&law.kind, spec.y.len())
                .map_err(FitFailure::invariant)?;
        let problem = Self {
            data,
            options,
            armed,
            y: Arc::new(spec.y.clone()),
            weights: Arc::new(spec.weights.clone()),
            z,
            spec,
            specs,
            designs,
            conditioning_spec,
            law,
            standard_units,
            normalization,
            baseline,
            sigma,
            learned_log_sigma,
            residual,
            score_warp,
            link_dev,
            reduced_slope,
            intercept_warm_starts,
        };
        Ok((problem, warnings))
    }

    /// A slope design in the coordinates the slope is fitted in. The family rebuilds `η_slope = G·β`
    /// and the slope Jacobian from its own design, so the family and the blocks both take this one:
    /// a β of the reduced width against the full design would be read wrongly.
    fn fitted_slope_design(
        &self,
        design: &TermCollectionDesign,
    ) -> Result<TermCollectionDesign, String> {
        match self.reduced_slope.as_ref() {
            Some(reduced) => reparameterize_slope_design_reduced(design, reduced),
            None => Ok(design.clone()),
        }
    }

    /// The smoothing coordinates, a penalty each: marginal, slope, the residual ridge on the
    /// standardised score, score warp, link deviation.
    fn rho_dim(&self) -> usize {
        self.designs.iter().map(|design| design.penalties.len()).sum::<usize>()
            + usize::from(self.residual.is_some())
            + [&self.score_warp, &self.link_dev]
                .into_iter()
                .flatten()
                .map(|prepared| prepared.block.penalties.len())
                .sum::<usize>()
    }

    /// The blocks at `rho` on `marginal` and a `slope` in its fitted coordinates.
    fn blocks(
        &self,
        rho: &Array1<f64>,
        [marginal, slope]: [&TermCollectionDesign; 2],
        start: &ThetaHints,
    ) -> Result<Vec<ParameterBlockSpec>, String> {
        let mut cursor = 0usize;
        let mut take = |count: usize| {
            cursor += count;
            rho.slice(s![cursor - count..cursor]).to_owned()
        };
        let [marginal_jacobian, slope_jacobian] = BmsSurfaces::new(
            [marginal, slope],
            [&self.spec.marginal_offset, &self.spec.slope_offset],
            self.baseline,
            Arc::clone(&self.z),
        )?
        .jacobians();
        // A smooth of the marginal surface can span a direction of the slope's basis. The slope
        // yields it (#322).
        let mut blocks = vec![
            marginal_jacobian.block_spec(
                "marginal_surface",
                GAUGE_PRIORITY_MARGINAL,
                marginal,
                take(marginal.penalties.len()),
                start.marginal_beta.clone(),
            ),
            slope_jacobian.block_spec(
                "slope_surface",
                GAUGE_PRIORITY_SLOPE,
                slope,
                take(slope.penalties.len()),
                start.slope_beta.clone(),
            ),
        ];
        if let Some(runtime) = self.residual.as_ref() {
            blocks.push(runtime.block_spec(take(1), start.residual_beta.clone())?);
        }
        push_deviation_aux_blockspecs(
            &mut blocks,
            rho,
            &mut cursor,
            self.score_warp.as_ref(),
            self.link_dev.as_ref(),
            start.score_warp_beta.clone(),
            start.link_dev_beta.clone(),
        )?;
        Ok(blocks)
    }

    /// The family on `marginal` and a `slope` in its fitted coordinates.
    fn family(
        &self,
        [marginal, slope]: [&TermCollectionDesign; 2],
        sigma: Option<f64>,
    ) -> BernoulliMarginalSlopeFamily {
        BernoulliMarginalSlopeFamily {
            jeffreys_armed: self.armed,
            residual: self.residual.clone(),
            search: None,
            y: Arc::clone(&self.y),
            weights: Arc::clone(&self.weights),
            z: Arc::clone(&self.z),
            latent_measure: self.law.kind.clone(),
            gaussian_frailty_sd: sigma,
            base_link: self.spec.base_link.clone(),
            marginal_design: marginal.design.clone(),
            slope_design: slope.design.clone(),
            score_warp: self.score_warp.as_ref().map(|prepared| prepared.runtime.clone()),
            link_dev: self.link_dev.as_ref().map(|prepared| prepared.runtime.clone()),
            intercept_warm_starts: Some(Arc::clone(&self.intercept_warm_starts)),
            outer_start_levels: self.spec.outer_start_levels.clone(),
        }
    }

    fn blocks_and_family(
        &self,
        rho: &Array1<f64>,
        designs: &[TermCollectionDesign],
        start: &ThetaHints,
        sigma: Option<f64>,
    ) -> Result<(Vec<ParameterBlockSpec>, BernoulliMarginalSlopeFamily), String> {
        let slope = self.fitted_slope_design(&designs[1])?;
        let designs = [&designs[0], &slope];
        Ok((self.blocks(rho, designs, start)?, self.family(designs, sigma)))
    }

    fn converged_family(
        &self,
        converged: &Converged,
    ) -> Result<BernoulliMarginalSlopeFamily, FitFailure> {
        let slope = self
            .fitted_slope_design(&converged.designs[1])
            .map_err(FitFailure::invariant)?;
        Ok(self.family([&converged.designs[0], &slope], converged.sigma))
    }

    /// The coefficients of a fit by the block each belongs to.
    fn coefficients(&self, states: &[ParameterBlockState]) -> ThetaHints {
        let mut next = states.iter().map(|state| state.beta.clone());
        ThetaHints {
            marginal_beta: next.next(),
            slope_beta: next.next(),
            residual_beta: self.residual.as_ref().and_then(|_| next.next()),
            score_warp_beta: self.score_warp.as_ref().and_then(|_| next.next()),
            link_dev_beta: self.link_dev.as_ref().and_then(|_| next.next()),
        }
    }

    /// The outer coordinates after the `rho_dim` strengths: the length scales, which move the first
    /// two blocks only, and `ln σ`, which is the family's.
    fn hyper_layout(
        &self,
        theta: &Array1<f64>,
        rho_dim: usize,
        specs: &[TermCollectionSpec],
        designs: &[TermCollectionDesign],
    ) -> Result<SharedCustomFamilyHyperLayout, String> {
        let missing = |block: &str| {
            format!("bernoulli marginal-slope: spatial psi derivatives are unavailable for the {block} block")
        };
        let marginal = build_block_spatial_psi_derivatives(self.data, &specs[0], &designs[0])?
            .ok_or_else(|| missing("marginal"))?;
        let slope = match self.reduced_slope.as_ref() {
            Some(reduced) => build_block_spatial_psi_derivatives_with_transform(
                self.data,
                &specs[1],
                &designs[1],
                &CoefficientSpatialPsiBlockTransform::new(&reduced.transform)?,
            )?,
            None => build_block_spatial_psi_derivatives(self.data, &specs[1], &designs[1])?,
        }
        .ok_or_else(|| missing("slope"))?;
        let mut blocks = vec![marginal, slope];
        for present in
            [self.residual.is_some(), self.score_warp.is_some(), self.link_dev.is_some()]
        {
            if present {
                blocks.push(Vec::new());
            }
        }
        let family_axes = self.learned_log_sigma.map(|_| 0).into_iter().collect();
        Ok(Arc::new(CustomFamilyHyperLayout::new(
            blocks,
            family_axes,
            theta.slice(s![rho_dim..]).to_owned(),
        )?))
    }

    /// Searches the strengths, the length scales and `ln σ`, every coefficient solve from `start` or
    /// the branch of modes the search follows.
    fn search(
        &self,
        kappa_options: &SpatialLengthScaleOptimizationOptions,
        start: &ThetaHints,
        search_refusal: &RefCell<Option<JeffreysArmingEvidence>>,
    ) -> Result<Converged, FitFailure> {
        let mut kappa_options = kappa_options.clone();
        if kappa_options.enabled && self.residual.is_some() {
            // gam#2924: the residual row kernel differentiates the smoothing coordinates only; a
            // length scale stays at its data-seeded value, as an explicit `length_scale=` would pin
            // it.
            log::debug!(
                "[BMS spatial] residual_columns present: spatial length scales are held at their \
                 seeded values (pass length_scale= to choose them)"
            );
            kappa_options.enabled = false;
        }
        // Every penalty starts at unit strength. The blocks realized there, every one that owns a ρ
        // coordinate, tell the family's capability and give the search its ρ domain, by the #2812
        // law `fit_custom_family` applies to the same blocks (#2902 item 15).
        let rho = Array1::zeros(self.rho_dim());
        let (blocks, family) = self
            .blocks_and_family(&rho, &self.designs, start, self.sigma)
            .map_err(FitFailure::invariant)?;
        let (lower, upper) = realized_blocks_rho_domain(&blocks, self.options, rho.len())?;
        let setup = build_location_scale_exact_joint_setup(
            self.data,
            &[&self.specs[0], &self.specs[1]],
            rho,
            lower,
            upper,
        )?;
        // A learned frailty scale owns one outer coordinate, ln σ, on the domain it derives for
        // itself (#2902, SPEC rule 20), as in the survival marginal-slope family.
        let setup = match self.learned_log_sigma {
            Some((seed, lower, upper)) => {
                let [seed, lower, upper] =
                    [seed, lower, upper].map(|value| Array1::from_elem(1, value));
                setup.with_auxiliary(seed, lower, upper)
            }
            None => setup,
        };
        let sigma_at = |theta: &Array1<f64>| match self.learned_log_sigma {
            Some(_) => Some(theta[setup.rho_dim() + setup.log_kappa_dim()].exp()),
            None => self.sigma,
        };
        // `warm_start_from` resumes the outer search that `fit_custom_family` owns on the driver's
        // fast path; a fit that also searches length-scale or auxiliary coordinates runs the
        // driver's own search, which the point does not describe.
        if self.options.warm_start.is_some() && setup.is_searched(kappa_options.enabled) {
            return Err(FitFailure::input(format!(
                "warm_start_from resumes a fit whose only outer coordinates are smoothing \
                 parameters; this fit also searches {} length-scale and {} auxiliary coordinates",
                setup.log_kappa_dim(),
                setup.auxiliary_dim(),
            )));
        }
        // The size of the problem doesn't take the outer Hessian away: the row terms are block-local
        // operators, and the search applies them.
        let outer_hessian_available =
            custom_family_outer_hessian_absence(&family, self.options).is_none();
        let walk_signals = OuterWalkSignals::default();
        let mut mode_branch = ExactCoefficientModeBranch::new(walk_signals.clone());
        let mut last_layout = None::<(Array1<f64>, SharedCustomFamilyHyperLayout)>;
        // A separation-scale runaway: the data leave the marginal/slope coupling without a finite
        // optimum, at every later point too.
        let runaway = RefCell::new(None::<String>);
        let spatial_terms =
            [&self.specs[0], &self.specs[1]].map(spatial_length_scale_term_indices);
        let solved = optimize_spatial_length_scale_exact_joint_typed(
            self.data,
            &self.specs,
            &spatial_terms,
            &kappa_options,
            &setup,
            outer_hessian_available,
            Some(walk_signals),
            |theta, specs: &[TermCollectionSpec], designs: &[TermCollectionDesign], provenance| {
                if let Some(reason) = runaway.borrow().clone() {
                    return Err(FitFailure::input(reason));
                }
                let rho = theta.slice(s![..setup.rho_dim()]).to_owned();
                let sigma = sigma_at(theta);
                let (blocks, family) = self
                    .blocks_and_family(&rho, designs, start, sigma)
                    .map_err(FitFailure::invariant)?;
                // The search is over: a refusal it stepped away from proves nothing about the
                // objective this fit is taken on (#2943).
                search_refusal.replace(None);
                let fit = match provenance {
                    // The exact outer Hessian stays declared. The search runs on the gradient alone
                    // (#2898), so that Hessian is priced at the mint only, which needs it: its
                    // curvature decides whether a stop is a strict saddle (#2357, #2939), and the
                    // Newton-decrement verdict (#2954) is taken only where curvature is in hand.
                    // Without it gnomon#2359's ρ = −2 seed certified a saddle at 128.32 with descent
                    // left.
                    SpatialFitProvenance::NoOuterOptimization => {
                        crate::custom_family::fit_custom_family(&family, &blocks, self.options)?
                    }
                    SpatialFitProvenance::Certified { outer, mode } => {
                        let mut options = self.options.clone();
                        options.use_outer_hessian = false;
                        fit_custom_family_fixed_log_lambdas_from_mode_selection(
                            &family, &blocks, &options, mode, theta, outer,
                        )?
                    }
                };
                if let Some(block) = fit.block_states.first()
                    && let Some(reason) = bernoulli_marginal_slope_runaway_error(
                        block.beta.view(),
                        &designs[0],
                        &specs[0],
                        true,
                        "final fit",
                    )
                {
                    return Err(FitFailure::input(reason));
                }
                Ok((fit, sigma))
            },
            |theta,
             specs: &[TermCollectionSpec],
             designs: &[TermCollectionDesign],
             eval_mode,
             value_mode| {
                // Each evaluation replaces the search's last refusal: the search steps away from
                // every earlier one (#2943).
                search_refusal.replace(None);
                if let Some(reason) = runaway.borrow().clone() {
                    return Err(reason.into());
                }
                let rho = theta.slice(s![..setup.rho_dim()]).to_owned();
                let (blocks, family) =
                    self.blocks_and_family(&rho, designs, start, sigma_at(theta))?;
                let bits = |theta: &Array1<f64>| {
                    theta.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
                };
                let known = last_layout
                    .as_ref()
                    .filter(|(at, _)| bits(at) == bits(theta))
                    .map(|(_, layout)| Arc::clone(layout));
                let layout = match known {
                    Some(layout) => layout,
                    None => {
                        let layout = self.hyper_layout(theta, setup.rho_dim(), specs, designs)?;
                        last_layout = Some((theta.clone(), Arc::clone(&layout)));
                        layout
                    }
                };
                let options =
                    joint_hyper_options_for_outer_tolerance(self.options, kappa_options.rel_tol);
                // At the θ of a value-only evaluation (a line search's accepted step) the driver
                // hands over that evaluation's converged mode, and the derivatives are assembled on
                // it: solving again from the anchor repeated the identical coefficient solve inside
                // every evaluation with a gradient (#979).
                let selection = match value_mode {
                    Some(value_mode) => upgrade_custom_family_joint_hyper_mode_shared(
                        &family, &blocks, &options, &rho, layout, value_mode, eval_mode,
                    ),
                    None => {
                        let (_, starts) = mode_branch.candidates(eval_mode, theta, &rho);
                        evaluate_custom_family_joint_hyper_best_mode_shared(
                            &family, &blocks, &options, &rho, layout, &starts, eval_mode,
                        )
                    }
                }
                .map_err(|error| {
                    search_refusal.replace(error.jeffreys_arming_evidence());
                    ExactJointRefusal::from(error)
                })?;
                if let Some(beta) = selection.result.warm_start.block_beta_view(0)
                    && let Some(reason) = bernoulli_marginal_slope_runaway_error(
                        beta,
                        &designs[0],
                        &specs[0],
                        selection.result.inner_converged,
                        "exact outer evaluation",
                    )
                {
                    runaway.replace(Some(reason.clone()));
                    return Err(reason.into());
                }
                mode_branch.record_value(
                    eval_mode,
                    theta,
                    selection.result.warm_start.clone(),
                    selection.result.inner_converged,
                );
                if !selection.result.inner_converged {
                    return Err("exact bernoulli marginal-slope inner solve did not converge"
                        .to_string()
                        .into());
                }
                if matches!(eval_mode, EvalMode::ValueGradientHessian)
                    && selection.result.outer_hessian.is_none()
                {
                    return Err("exact bernoulli marginal-slope joint [rho, psi] objective did not \
                                return an outer Hessian"
                        .to_string()
                        .into());
                }
                Ok(ExactJointEvaluation {
                    objective: selection.result.objective,
                    gradient: selection.result.gradient.clone(),
                    hessian: selection.result.outer_hessian.clone(),
                    mode: selection,
                })
            },
        )?;
        let (fit, sigma) = solved.fit;
        Ok(Converged { specs: solved.resolved_specs, designs: solved.designs, fit, sigma })
    }

    /// gam#2926: certifies a closed form the adequacy screen chose, by the error it controls. One
    /// pass over the rows of the converged fit measures each row's intercept under the closed form,
    /// its anchoring residual `Σ_k w_k Φ(η_k) − π` under the estimated law, and its sampling error.
    /// Where their excess-KL estimate prefers that law, the fit is solved again on it from these
    /// coefficients. A declared Gaussian law whose score failed the screen is measured the same way:
    /// refused when its excess anchoring loss is beyond that measurement's sampling noise at its
    /// least-favourable null law (gam#2968), and kept otherwise.
    fn certify_closed_form(
        &self,
        converged: &Converged,
        consumed: &mut LatentLawConsumed,
    ) -> Result<Option<PreferredLaw>, FitFailure> {
        let pending = matches!(
            &*consumed,
            LatentLawConsumed::EstimatedGaussianAdequate { residual: None, .. }
                | LatentLawConsumed::DeclaredGaussian {
                    adequacy: Some(_),
                    residual: None,
                    uncertified: None,
                    ..
                }
        );
        if !pending {
            return Ok(None);
        }
        let law = self.law.certificate_law.as_ref().ok_or_else(|| {
            FitFailure::invariant(
                "bernoulli marginal-slope: a provisional closed form carried no estimated law to \
                 certify it against",
            )
        })?;
        let family = self.converged_family(converged)?;
        let states = &converged.fit.block_states;
        let beta_h = family.score_beta(states).map_err(FitFailure::invariant)?;
        let beta_w = family.link_beta(states).map_err(FitFailure::invariant)?;
        let row_weights = self.weights.as_slice().ok_or_else(|| {
            FitFailure::invariant("bernoulli marginal-slope: the row weights are not contiguous")
        })?;
        // The estimated law was compressed from these weighted scores, so its sampling error scales
        // with their Kish effective size.
        let root_effective_n = row_weights.iter().sum::<f64>()
            / row_weights.iter().map(|w| w * w).sum::<f64>().sqrt();
        let effective_n = root_effective_n * root_effective_n;
        let residual = self.residual.as_deref();
        let (rows, noise) = closed_form_certificate_pass(
            row_weights.len(),
            row_weights,
            &law.weights,
            effective_n,
            || Ok(()),
            |_, row| -> Result<[(f64, f64, f64, Vec<f64>); 1], String> {
                // gam#2985: with a residual block the row anchors on the joint (z, r) law; under the
                // estimated law of the score it is the score-only anchor at the row's (ã, B).
                let (anchoring_residual, law_sd, mu, probabilities) = match residual {
                    Some(runtime) => {
                        let joint = residual_repair::residual_certificate_row(
                            &family,
                            runtime,
                            states,
                            row,
                            family.z[row],
                        )?;
                        joint.anchor.anchoring_residual(joint.alpha, joint.mu, law)?
                    }
                    None => {
                        let (marginal, slope) = (states[0].eta[row], states[1].eta[row]);
                        let (intercept, _) =
                            family.solve_row_intercept_base(row, marginal, slope, beta_h, beta_w)?;
                        family.evaluate_empirical_grid_anchoring_residual(
                            intercept, marginal, slope, beta_h, beta_w, law,
                        )?
                    }
                };
                Ok([(anchoring_residual, law_sd, mu * (1.0 - mu), probabilities)])
            },
        )
        .map_err(FitFailure::numerical)?;
        let certificate =
            ClosedFormAnchorResidual::from_rows(&rows, &noise, law.nodes.len(), effective_n)
                .map_err(FitFailure::numerical)?;
        match consumed {
            LatentLawConsumed::DeclaredGaussian { adequacy: Some(adequacy), residual, .. } => {
                let test = noise
                    .declared_gaussian_loss_test(certificate.residual_energy)
                    .map_err(FitFailure::numerical)?;
                if test.refused {
                    return Err(FitFailure::input(
                        LatentLawRefusal::DeclaredGaussianAnchoringLoss {
                            context: CONTEXT.to_string(),
                            certificate,
                            test,
                            adequacy: adequacy.ledger(),
                        }
                        .to_string(),
                    ));
                }
                log::debug!(
                    "[{CONTEXT} latent-z] the declared Gaussian law is fitted although the score \
                     fails the standard-normal adequacy screen (adequacy ledger, x = statistic / \
                     bound, x<=1 passed: {}); the declaration's estimated excess anchoring loss at \
                     the converged fit: {}; {} (gam#2926, gam#2968)",
                    adequacy.ledger(),
                    certificate.summary(),
                    test.summary()
                );
                *residual = Some(certificate);
                Ok(None)
            }
            LatentLawConsumed::EstimatedGaussianAdequate { residual, .. }
                if certificate.closed_form_chosen =>
            {
                log::debug!(
                    "[{CONTEXT} latent-z] the closed form is certified at the converged fit: {} \
                     (gam#2926)",
                    certificate.summary()
                );
                *residual = Some(certificate);
                Ok(None)
            }
            LatentLawConsumed::EstimatedGaussianAdequate { evidence, adequacy, .. } => {
                log::debug!(
                    "[{CONTEXT} latent-z] at the converged closed-form fit the estimated law is \
                     expected to be the more accurate anchor ({}); re-solving on it from the \
                     closed-form coefficients (gam#2926)",
                    certificate.summary()
                );
                Ok(Some(PreferredLaw {
                    decision: LatentMeasureDecision::uncalibrated(
                        LatentMeasureKind::GlobalEmpirical { grid: law.clone() },
                        LatentLawConsumed::EstimatedGlobalByResidual {
                            evidence: evidence.clone(),
                            adequacy: adequacy.clone(),
                            residual: certificate,
                        },
                    ),
                    // The closed form reads the score as given; the finite law is solved in its
                    // standard units.
                    hints: across_score_axes(
                        self.coefficients(states),
                        Some((0.0, 1.0)),
                        Some(self.standard_units),
                    ),
                }))
            }
            _ => Ok(None),
        }
    }

    /// gam#2926: certifies the arm a moving law was fitted on against the other arms, by their
    /// cross-fitted cross-entropy at the converged fit. Each row is anchored at its fitted
    /// intercept; each arm's held-out law and the row's own score give the anchor's event
    /// probabilities. Where the rule prefers another arm, the fit is solved again on it from these
    /// coefficients.
    fn certify_moving_law(
        &self,
        converged: &Converged,
        consumed: &mut LatentLawConsumed,
    ) -> Result<Option<PreferredLaw>, FitFailure> {
        use moving_law_rule::{MovingLawAnchor, MovingLawError, MovingLawRowLaw};

        let Some(candidates) = self.law.moving_law.as_ref() else {
            return Ok(None);
        };
        let family = self.converged_family(converged)?;
        let states = &converged.fit.block_states;
        let beta_h = family.score_beta(states).map_err(FitFailure::invariant)?;
        let beta_w = family.link_beta(states).map_err(FitFailure::invariant)?;
        let (weights, residual) = (self.weights.as_ref(), self.residual.as_deref());
        let unanchored = |reason| MovingLawError::AnchorProgram { reason };
        let losses = (0..weights.len())
            .into_par_iter()
            .map(|row| -> Result<Option<Vec<f64>>, MovingLawError> {
                if !(weights[row] > 0.0) {
                    return Ok(None);
                }
                let laws = candidates.row_laws(row)?;
                // The row's own score as a one-point law: the observed row's event probability,
                // which each arm's is scored against.
                let own_point =
                    EmpiricalZGrid { nodes: vec![candidates.own_score(row)], weights: vec![1.0] };
                let anchor = match residual {
                    // gam#2985: the joint (z, r) anchor read on the score. Each arm's event
                    // probability is E[Φ(ã + B U)] on its held-out law, a finite sum or the Gaussian
                    // closed form (gam#4028), and the row's own is Φ at its observed index, residual
                    // included.
                    Some(runtime) => {
                        let joint = residual_repair::residual_certificate_row(
                            &family,
                            runtime,
                            states,
                            row,
                            candidates.own_score(row),
                        )
                        .map_err(unanchored)?;
                        let intercept = joint.anchor.score_intercept(joint.alpha);
                        let arms = laws.iter().map(|law| {
                            law.affine_anchor_log_probabilities::<MovingLawError>(
                                intercept,
                                joint.anchor.slope,
                            )
                        });
                        MovingLawAnchor {
                            arms: arms.collect::<Result<_, _>>()?,
                            own: moving_law_rule::log_grid_anchor_probabilities(&own_point, |_| {
                                Ok::<f64, MovingLawError>(joint.observed_index)
                            })?,
                        }
                    }
                    None => {
                        let (marginal, slope) = (states[0].eta[row], states[1].eta[row]);
                        let (intercept, _) = family
                            .solve_row_intercept_base(row, marginal, slope, beta_h, beta_w)
                            .map_err(unanchored)?;
                        let anchor = |law: &MovingLawRowLaw| {
                            family.moving_law_anchor_log_probabilities(
                                intercept, slope, beta_h, beta_w, law,
                            )
                        };
                        MovingLawAnchor {
                            own: anchor(&MovingLawRowLaw::Finite(own_point))?,
                            arms: laws.iter().map(anchor).collect::<Result<_, _>>()?,
                        }
                    }
                };
                moving_law_rule::moving_law_row_losses(&[anchor])
            })
            .collect::<Result<Vec<_>, _>>()?;
        let certificate = candidates.certify(weights, &losses)?;
        let (fitted, chosen) = (certificate.fitted, certificate.chosen);
        if chosen == fitted {
            log::debug!(
                "[{CONTEXT} latent-z] the {} law is certified at the converged fit: {} (gam#2926)",
                fitted.label(),
                certificate.summary()
            );
            if let LatentLawConsumed::EstimatedMovingLaw { certificate: slot, .. } = consumed {
                *slot = Some(certificate);
            }
            return Ok(None);
        }
        log::debug!(
            "[{CONTEXT} latent-z] at the converged {} fit the moving-law certificate chooses the {} \
             law ({}); re-solving on it from these coefficients (gam#2926)",
            fitted.label(),
            chosen.label(),
            certificate.summary()
        );
        Ok(Some(PreferredLaw {
            hints: across_score_axes(
                self.coefficients(states),
                candidates.score_axis(fitted),
                candidates.score_axis(chosen),
            ),
            decision: candidates.decision_for(chosen, Some(certificate))?,
        }))
    }

    /// Adds the first stage of a generated regressor (Murphy and Topel) to the coefficient
    /// covariance.
    ///
    /// Under the declared conditional location-scale law the fit treats the calibrated score
    /// `ζ = (z − m̂(C))/√v̂(C)` as known, so its covariance `V_β = H_β⁻¹` leaves out the error of
    /// `θ₁ = (mean_coeffs, log_var_coeffs)`. The two-stage covariance is
    ///
    /// ```text
    /// V_β + (V_β G) V₁ (V_β G)ᵀ ,   G = Σ_i s_i ⊗ ∂ζ_i/∂θ₁ ,   s_i = ∂score_β,i/∂ζ_i
    /// ```
    ///
    /// The calibration holds `V₁` and `∂ζ/∂θ₁` and forms the congruence
    /// ([`LatentZConditionalCalibration::generated_regressor_correction`]); this gives it `s_i`, in
    /// the reduced frame `V_β` is still in, for every active block: the rigid kernel from its row
    /// tower, the flexible one from the observed-score derivative of the same span-local cubic
    /// calculus its score and Hessian come from (#2303).
    ///
    /// A calibration whose residual sent the fit to a global empirical law (gam#2718, gam#2484)
    /// moves the nodes as well. They are a deterministic function of ζ, equal-mass bins cut by
    /// cumulative weight, so given the data the whole θ₁-dependence is ζ and the grid built from it:
    /// `d score_β/dζ_j = s_j + Σ_b u_b·D_{bj}`.
    ///
    /// Where a law or a block has no such channel the covariance is withheld with the reason.
    /// Publishing it uncorrected would give intervals that are too narrow and look like corrected
    /// ones.
    fn add_score_estimation_to_covariance(
        &self,
        converged: &mut Converged,
    ) -> Result<(), FitFailure> {
        let Some(calibration) = conditional_calibration(&self.law) else {
            return Ok(());
        };
        // Without a covariance none is withheld either: a caller who declined inference had none.
        let Some(covariance) = converged.fit.covariance_conditional.clone() else {
            return Ok(());
        };
        // gam#2985: a residual block under the conditional Σ(a) has no channel under any law of the
        // score, so it is asked first; under the pooled one its own channel joins the law's below.
        if self.residual.as_ref().is_some_and(|runtime| runtime.field.is_conditional()) {
            let unavailable_channel =
                residual_repair::RESIDUAL_REPAIR_GENERATED_REGRESSOR_CHANNEL.to_string();
            withhold_covariance(
                &mut converged.fit,
                CovarianceDeclined::BmsGeneratedRegressorResidualRepairChannelUnavailable {
                    unavailable_channel,
                },
            );
            return Ok(());
        }
        // The record of the estimated law, whose nodes move with the scores it was built from.
        let build = match classify_empirical_generated_regressor_channel(
            &self.law.kind,
            self.law.empirical_build.as_ref(),
        ) {
            EmpiricalGeneratedRegressorChannel::ClosedForm => None,
            EmpiricalGeneratedRegressorChannel::Empirical(build) => Some(build),
            EmpiricalGeneratedRegressorChannel::Unavailable { latent_measure, unavailable_channel } => {
                withhold_covariance(
                    &mut converged.fit,
                    CovarianceDeclined::BmsGeneratedRegressorLatentMeasureNotStandardNormal {
                        latent_measure,
                        unavailable_channel,
                    },
                );
                return Ok(());
            }
        };
        // `grid_influence` is the empirical grid's own sampling error pushed to the outcome score
        // (gam#3452); only an empirical law has one.
        let (sensitivity, grid_influence) =
            self.score_sensitivity_to_zeta(converged, build, covariance.nrows())?;
        let conditioning = self.designs[0]
            .design
            .try_to_dense_arc("bms generated-regressor marginal design")
            .map_err(FitFailure::input)?;
        // The first stage reads the score as given; the sensitivity above is at the calibrated one.
        let correction = match grid_influence.as_ref() {
            Some(influence) => calibration.generated_regressor_correction_with_measure_influence(
                sensitivity.view(),
                self.spec.z.view(),
                conditioning.view(),
                self.spec.weights.view(),
                covariance.view(),
                influence.view(),
            ),
            None => calibration.generated_regressor_correction(
                sensitivity.view(),
                self.spec.z.view(),
                conditioning.view(),
                covariance.view(),
            ),
        }
        .map_err(FitFailure::numerical)?;
        // gam#2943/#2955: the correction forms both corrected matrices of the one covariance store,
        // judges them, and only then assigns them.
        converged
            .fit
            .add_coefficient_covariance_correction(&correction)
            .map_err(|err| FitFailure::from(err).context("bms generated-regressor"))?;
        log::debug!(
            "[BMS latent-z] Murphy–Topel generated-regressor SE correction applied: p_beta={} \
             nodes={:?} theta1_dim={} max_diag_inflation={:.3e}",
            covariance.nrows(),
            build.map(|build| build.grid.nodes.len()),
            calibration.theta1_dim(),
            correction.diag().iter().copied().fold(0.0_f64, f64::max),
        );
        Ok(())
    }

    /// Each row's `∂score_β/∂ζ` at the converged fit, a column per coefficient of its covariance,
    /// and an estimated law's own sampling error in the score.
    fn score_sensitivity_to_zeta(
        &self,
        converged: &Converged,
        build: Option<&EmpiricalZGridBuild>,
        width: usize,
    ) -> Result<(Array2<f64>, Option<Array2<f64>>), FitFailure> {
        let states = &converged.fit.block_states;
        // On the designs the search ended on: the covariance is theirs. Only the first stage reads
        // the span the score was standardised on, which the search can have left.
        let family = self.converged_family(converged)?;
        if self.score_warp.is_some() || self.link_dev.is_some() {
            let channels =
                family.flex_score_zeta_channels(states, width).map_err(FitFailure::numerical)?;
            return match build {
                Some(build) => {
                    through_estimated_law(channels, build).map_err(FitFailure::numerical)
                }
                None => Ok((channels.direct, None)),
            };
        }
        if self.residual.is_some() {
            let sensitivity =
                residual_repair_kernel::ResidualDriveKernel::new(family, states.clone())
                    .and_then(|kernel| kernel.score_zeta_sensitivity(build))
                    .map_err(FitFailure::numerical)?;
            // gam#3452: the residual kernel folds the grid's node channel into the sensitivity, but
            // derives no separate sampling influence of the nodes, so this arm carries none.
            return Ok((sensitivity, None));
        }
        let dense = |design: &DesignMatrix| {
            design
                .try_to_dense_arc("bms generated-regressor fitted design")
                .map_err(FitFailure::input)
        };
        let (marginal, slope) = (dense(&family.marginal_design)?, dense(&family.slope_design)?);
        if width != marginal.ncols() + slope.ncols() {
            return Err(FitFailure::invariant(format!(
                "bms generated-regressor rigid covariance/frame mismatch: covariance width {width} \
                 != marginal({}) + slope({})",
                marginal.ncols(),
                slope.ncols()
            )));
        }
        let probit_scale = probit_frailty_scale(converged.sigma);
        match (build, &self.law.kind) {
            // gam#2484: the empirical kernel's row is `-w·logΦ(σ·(a(m,g) + s·g·ζ_i))` around an
            // implicitly solved intercept, so neither channel is the closed-form kernel's.
            (Some(build), LatentMeasureKind::GlobalEmpirical { grid }) => {
                rigid_empirical_score_zeta_channels(
                    &self.spec.base_link,
                    &states[0].eta,
                    &states[1].eta,
                    &self.z,
                    &self.y,
                    &self.weights,
                    probit_scale,
                    grid,
                    marginal.view(),
                    slope.view(),
                    width,
                )
                .and_then(|channels| through_estimated_law(channels, build))
                .map_err(FitFailure::numerical)
            }
            (Some(_), _) => Err(FitFailure::invariant(
                "bms generated-regressor: an empirical build record without a global-empirical \
                 measure",
            )),
            (None, _) => rigid_standard_normal_score_zeta_sensitivity(
                &self.spec.base_link,
                &states[0].eta,
                &states[1].eta,
                &self.z,
                &self.y,
                &self.weights,
                probit_scale,
                marginal.view(),
                slope.view(),
                width,
            )
            .map(|sensitivity| (sensitivity, None))
            .map_err(FitFailure::numerical),
        }
    }
}

/// The law of the score a first fit is anchored on: the caller's, or the gate's.
fn latent_law_of(
    data: ArrayView2<'_, f64>,
    spec: &BernoulliMarginalSlopeTermSpec,
    marginal_spec: &TermCollectionSpec,
    conditioning: ArrayView2<'_, f64>,
) -> Result<LatentMeasureDecision, FitFailure> {
    if let Some(grid) = spec.declared_latent_law.as_ref() {
        // A declared law is the caller's statement about the score AS GIVEN: nothing is estimated or
        // checked, and the law is what the fit anchors on and persists.
        let kind = LatentMeasureKind::GlobalEmpirical { grid: grid.clone() };
        kind.validate("bernoulli marginal-slope declared latent law").map_err(FitFailure::input)?;
        let consumed = LatentLawConsumed::DeclaredFiniteLaw { nodes: grid.nodes.len() };
        return Ok(LatentMeasureDecision::uncalibrated(kind, consumed));
    }
    let context_cols =
        estimated_latent_law::marginal_formula_context_columns(marginal_spec, data.ncols())
            .map_err(FitFailure::input)?;
    let features = data.select(ndarray::Axis(1), &context_cols);
    let local_context = (!context_cols.is_empty()).then(|| estimated_latent_law::LocalLawContext {
        features: features.view(),
        feature_cols: context_cols.clone(),
    });
    // The rigid kernel differentiates a learnable frailty sigma on whichever law the row anchors on
    // (gam#3059), so every latent law is available.
    build_latent_measure_decision(
        &spec.z,
        &spec.weights,
        spec.latent_measure,
        Some(conditioning),
        local_context.as_ref(),
        EmpiricalLatentMeasureSupport::Available,
        CONTEXT,
    )
    .map_err(FitFailure::input)
}

fn conditional_calibration(law: &LatentMeasureDecision) -> Option<&LatentZConditionalCalibration> {
    match &law.calibration {
        LatentMeasureCalibration::None => None,
        LatentMeasureCalibration::ConditionalLocationScale(calibration) => Some(calibration),
    }
}

/// Refuses a learned frailty scale the likelihood does not identify.
fn require_identified_frailty(
    slope_design: &TermCollectionDesign,
    slope_offset: &Array1<f64>,
    baseline_slope: f64,
) -> Result<(), FitFailure> {
    let slope = slope_design
        .design
        .try_to_dense_arc("bernoulli marginal-slope learned frailty identifiability")
        .map_err(FitFailure::input)?;
    match learned_frailty_identification(slope.view(), slope_offset, baseline_slope)
        .map_err(FitFailure::input)?
    {
        FrailtyIdentification::IdentifiedByOffset { .. } => Ok(()),
        FrailtyIdentification::NotIdentified { .. } => Err(FitFailure::input(
            "bernoulli marginal-slope: a learned GaussianShift frailty scale is not identified: the \
             probit likelihood reads σ only through the observed slope s(σ)·g(x), s = 1/√(1+σ²), and \
             the fixed part of g (pilot baseline + slope offset) lies in the slope design's span, so \
             any σ is matched exactly by rescaling the slope coefficients; fix σ (frailty_sd / \
             FrailtyScale::Fixed { sigma }) or give the slope a fixed part outside its span \
             (gam#3059)",
        )),
        FrailtyIdentification::Undecided { .. } => Err(FitFailure::input(
            "bernoulli marginal-slope: a learned GaussianShift frailty scale is refused: the slope \
             design's column space is not separated from rounding at its rank boundary, so whether \
             the fixed part of the slope (pilot baseline + slope offset) leaves it, and so \
             identifies σ, cannot be decided; fix σ (frailty_sd / FrailtyScale::Fixed { sigma }) or \
             remove the slope design's near-aliased columns (gam#2938, gam#3059)",
        )),
    }
}

/// The score warp and the link deviation, each kept to what it adds to the blocks before it
/// (gam#3320).
///
/// A coefficient of either moves the row predictor twice: directly at the row's own argument, and
/// through the calibrated intercept, which averages the same basis over the latent measure. The
/// Fisher information is `JᵀWJ` with `J` that total η-Jacobian, so each block is audited on `J` at a
/// calibrated pilot, the rigid baseline moved by one Fisher step on the marginal block, in that
/// pilot's Fisher row metric `W`, against the total Jacobian of every block installed before it.
/// Judging the raw basis at the training rows instead drops ramps that are flat over the training
/// arguments but live over the latent measure.
///
/// A block with nothing to add stays as it was built, so that the unified audit sees it and demotes
/// its columns by gauge priority, and is named in `warnings`.
fn deviation_blocks(
    spec: &BernoulliMarginalSlopeTermSpec,
    z: &Array1<f64>,
    law: &LatentMeasureKind,
    [marginal, slope]: [&TermCollectionDesign; 2],
    baseline: (f64, f64),
    probit_scale: f64,
    warnings: &mut Vec<CrossBlockIdentifiabilityWarning>,
) -> Result<[Option<DeviationPrepared>; 2], FitFailure> {
    if spec.score_warp.is_none() && spec.link_dev.is_none() {
        return Ok([None, None]);
    }
    let pilot = BmsCalibratedPilot::build(BmsPilotInputs {
        latent_measure: law,
        base_link: &spec.base_link,
        y: &spec.y,
        z,
        weights: &spec.weights,
        marginal_design: &marginal.design,
        marginal_offset: &spec.marginal_offset,
        slope_offset: &spec.slope_offset,
        baseline_marginal: baseline.0,
        baseline_slope: baseline.1,
        probit_scale,
    })
    .map_err(FitFailure::numerical)?;
    let fisher_row_metric = pilot.fisher_row_metric(&spec.weights);
    let mut installed = vec![
        pilot.marginal_jacobian(&marginal.design).map_err(FitFailure::numerical)?,
        pilot.slope_jacobian(&slope.design).map_err(FitFailure::numerical)?,
    ];
    let mut install = |prepared: &mut DeviationPrepared,
                       config: &DeviationBlockConfig,
                       jacobian: &Array2<f64>,
                       installed: &[Array2<f64>],
                       argument: &Array1<f64>,
                       [candidate_label, anchor_summary]: [&'static str; 2]|
     -> Result<(), FitFailure> {
        let outcome = install_bms_flex_block_on_total_jacobian(
            prepared,
            config,
            jacobian,
            installed,
            &fisher_row_metric,
            argument,
        )
        .map_err(FitFailure::numerical)?;
        if let FlexCompileOutcome::FullyAliased { reason } = outcome {
            warnings.push(CrossBlockIdentifiabilityWarning {
                candidate_label,
                anchor_summary: anchor_summary.to_string(),
                reason,
            });
        }
        Ok(())
    };
    let mut score_warp = None;
    if let Some(config) = spec.score_warp.as_ref() {
        let mut prepared =
            build_score_warp_deviation_block_from_seed(z, config).map_err(FitFailure::input)?;
        let jacobian =
            pilot.score_warp_jacobian(&prepared.runtime).map_err(FitFailure::numerical)?;
        let names = ["score_warp", "marginal+slope"];
        install(&mut prepared, config, &jacobian, &installed, z, names)?;
        score_warp = Some(prepared);
    }
    // The link deviation lives at the pre-scale link argument `t = η/s`; at PIRLS time it is
    // evaluated again at the current β-dependent argument, so the argument here only places the
    // knots and evaluates the training design. The calibrated pilot's varies with the marginal
    // covariates: the rigid pilot's is affine in z, which would make this basis a cubic spline of z
    // like the score warp.
    let mut link_dev = None;
    if let Some(config) = spec.link_dev.as_ref() {
        if let Some(score_warp) = score_warp.as_ref() {
            installed.push(
                pilot.score_warp_jacobian(&score_warp.runtime).map_err(FitFailure::invariant)?,
            );
        }
        let argument = pilot.link_argument();
        let mut prepared = build_link_deviation_block_from_knots_design_seed_and_weights(
            &padded_deviation_seed(argument, 1.0, 0.5),
            argument,
            config,
        )
        .map_err(FitFailure::input)?;
        let jacobian =
            pilot.link_deviation_jacobian(&prepared.runtime).map_err(FitFailure::numerical)?;
        let names = ["link_deviation", "marginal+slope+score_warp"];
        install(&mut prepared, config, &jacobian, &installed, argument, names)?;
        link_dev = Some(prepared);
    }
    Ok([score_warp, link_dev])
}

/// The whole sensitivity of the score in every row's `ζ` under an estimated law, its nodes' move
/// included (gam#2484), and the law's own sampling error in the score, row by row: at the true
/// first stage the nodes are still built from `n` draws, and their error is a function of the same
/// `ζ_i` the first stage's influence is (gam#3452).
fn through_estimated_law(
    channels: ScoreZetaChannels,
    build: &EmpiricalZGridBuild,
) -> Result<(Array2<f64>, Option<Array2<f64>>), String> {
    let ScoreZetaChannels { direct, node } = channels;
    let cross_row = build.node_zeta_vjp(node.view())?;
    if cross_row.dim() != direct.dim() {
        return Err(format!(
            "bms generated-regressor: the empirical cross-row channel is {:?} against the fit's {:?}",
            cross_row.dim(),
            direct.dim()
        ));
    }
    let influence = build.node_sampling_influence(node.view())?;
    Ok((direct + cross_row, Some(influence)))
}

/// Takes the covariance of a fit away and says why.
fn withhold_covariance(fit: &mut UnifiedFitResult, declined: CovarianceDeclined) {
    fit.covariance_conditional = None;
    fit.covariance_corrected = None;
    if let Some(inference) = fit.inference.as_mut() {
        inference.factorized_standard_errors = None;
        inference.smoothing_correction_factorized = None;
    }
    log::debug!("[BMS latent-z] {}", declined.explain());
    fit.artifacts.covariance_declined = Some(declined);
}

/// A finite latent law in the score's standard units `(m, s)` (gam#3231).
///
/// On a finite law `{u_k, w_k}` the anchor `Σ_k w_k Φ(a + b·u_k) = Φ(q)` with
/// `η = a + b·z` is unchanged under `z → (z − m)/s`, `u_k → (u_k − m)/s`,
/// `b → b·s`, `a → a + b·m`, so the score's units are a coordinate choice there,
/// and the fit solves in the coordinates where the score has weighted mean 0 and
/// SD 1, whatever units it was recorded in. Returns the law on that axis and the
/// `(m, s)` of the map. The standard-normal law states that the score is
/// `N(0, 1)` as given, and a calibrated law reads the scale-free `ζ` axis, so
/// both keep the score's own axis, `(0, 1)`.
pub(crate) fn finite_law_in_standard_units(
    mut kind: LatentMeasureKind,
    calibration: &LatentMeasureCalibration,
    (mean, sd): (f64, f64),
) -> Result<(LatentMeasureKind, (f64, f64)), String> {
    if !matches!(calibration, LatentMeasureCalibration::None) {
        return Ok((kind, (0.0, 1.0)));
    }
    let standardize = |grid: &mut EmpiricalZGrid| -> Result<(), String> {
        *grid = EmpiricalZGrid::new(
            grid.nodes.iter().map(|&u| (u - mean) / sd).collect(),
            std::mem::take(&mut grid.weights),
            "finite latent law in standard units",
        )?;
        Ok(())
    };
    match &mut kind {
        LatentMeasureKind::StandardNormal => return Ok((kind, (0.0, 1.0))),
        LatentMeasureKind::GlobalEmpirical { grid } => standardize(grid)?,
        LatentMeasureKind::LocalEmpirical { grids, .. } => {
            grids.iter_mut().try_for_each(standardize)?;
        }
    }
    Ok((kind, (mean, sd)))
}

/// The converged coefficients a re-solve starts from when it reads the score on the axis `to` and
/// the converged fit read it on `from`, each `(m, s)` with the score `(z − m)/s`, or `None` for the
/// row-varying calibrated `ζ` axis. The marginal and residual blocks read no score axis and always
/// carry over. The slope is `s` times the slope on the score as given, so it carries over scaled by
/// `s_to/s_from` between two fixed axes (a shift is absorbed by the row intercept) and not at all to
/// or from `ζ`. The flex deviations are functions on the axis itself and carry over only onto the
/// same axis.
fn across_score_axes(
    converged: ThetaHints,
    from: Option<(f64, f64)>,
    to: Option<(f64, f64)>,
) -> ThetaHints {
    if from == to {
        return converged;
    }
    ThetaHints {
        slope_beta: from.zip(to).and_then(|((_, sd_from), (_, sd_to))| {
            converged.slope_beta.map(|beta| beta * (sd_to / sd_from))
        }),
        score_warp_beta: None,
        link_dev_beta: None,
        ..converged
    }
}

#[cfg(test)]
mod score_units_tests {
    use super::*;
    use gam_math::probability::normal_cdf;

    /// The law moves onto the score's standard units node by node, keeping its
    /// masses, and the anchor on it is the raw-unit anchor under
    /// `b → b·s`, `a → a + b·m` (gam#3231).
    #[test]
    fn a_global_finite_law_moves_onto_the_standard_units_and_keeps_its_anchor() {
        let raw = EmpiricalZGrid::new(vec![1.0, 2.0, 4.0], vec![0.2, 0.5, 0.3], "test law")
            .expect("a valid law");
        let (mean, sd) = (2.0, 0.5);
        let (kind, units) = finite_law_in_standard_units(
            LatentMeasureKind::GlobalEmpirical { grid: raw.clone() },
            &LatentMeasureCalibration::None,
            (mean, sd),
        )
        .expect("the law in standard units");
        assert_eq!(units, (mean, sd));
        let LatentMeasureKind::GlobalEmpirical { grid } = kind else {
            panic!("a global law stays global");
        };
        assert_eq!(grid.nodes, vec![-2.0, 0.0, 4.0]);
        assert_eq!(grid.weights, raw.weights);

        let (a, b) = (-0.3, 0.7);
        let anchor = |a: f64, b: f64, law: &EmpiricalZGrid| {
            law.pairs().map(|(u, w)| w * normal_cdf(a + b * u)).sum::<f64>()
        };
        let raw_anchor = anchor(a, b, &raw);
        let standard_anchor = anchor(a + b * mean, b * sd, &grid);
        // Each argument is a few roundings of `|a| + |b|·max|u|` apart, passed
        // through `φ ≤ 1`, plus the rounding of the three-term sum.
        let band = f64::EPSILON * (3.0 + 4.0 * (a.abs() + b.abs() * 4.0));
        assert!(
            (raw_anchor - standard_anchor).abs() <= band,
            "the anchor must not depend on the units: {raw_anchor} vs {standard_anchor}"
        );
    }

    #[test]
    fn the_standard_normal_law_keeps_the_score_as_given() {
        let (kind, units) = finite_law_in_standard_units(
            LatentMeasureKind::StandardNormal,
            &LatentMeasureCalibration::None,
            (2.0, 0.5),
        )
        .expect("the standard-normal law");
        assert_eq!(kind, LatentMeasureKind::StandardNormal);
        assert_eq!(units, (0.0, 1.0));
    }

    /// Between two fixed axes the slope carries over as `s` times the slope on
    /// the score as given; the flex deviations are functions on the axis and
    /// carry over only onto the same one, and nothing on the axis crosses to ζ.
    #[test]
    fn coefficients_carry_the_slope_across_score_axes() {
        let converged = ThetaHints {
            marginal_beta: Some(Array1::from(vec![0.1, 0.2])),
            slope_beta: Some(Array1::from(vec![3.0])),
            residual_beta: None,
            score_warp_beta: Some(Array1::from(vec![0.4])),
            link_dev_beta: Some(Array1::from(vec![0.4])),
        };
        let on = |from, to| across_score_axes(converged.clone(), from, to);
        let rescaled = on(Some((0.0, 1.0)), Some((5.0, 0.25)));
        assert_eq!(rescaled.marginal_beta, converged.marginal_beta);
        assert_eq!(rescaled.slope_beta, Some(Array1::from(vec![0.75])));
        assert_eq!(rescaled.score_warp_beta, None);
        assert_eq!(rescaled.link_dev_beta, None);
        assert_eq!(rescaled.residual_beta, None);

        let same = on(Some((5.0, 0.25)), Some((5.0, 0.25)));
        assert_eq!(same.slope_beta, converged.slope_beta);
        assert_eq!(same.score_warp_beta, converged.score_warp_beta);
        assert_eq!(same.link_dev_beta, converged.link_dev_beta);

        let to_zeta = on(Some((5.0, 0.25)), None);
        assert_eq!(to_zeta.slope_beta, None);
        assert_eq!(to_zeta.score_warp_beta, None);
        assert_eq!(to_zeta.marginal_beta, converged.marginal_beta);
    }
}

#[cfg(test)]
mod converged_design_tests {
    use super::*;
    use gam_terms::basis::{
        CenterStrategy, MaternBasisSpec, MaternIdentifiability, MaternLengthScale, MaternNu,
    };
    use gam_terms::smooth::{ShapeConstraint, SmoothBasisSpec, SmoothTermSpec};
    use gam_test_support::rng::TestRng;

    /// A length-scale search moves the marginal design after the score was standardised on it. The
    /// covariance is the one at the design the search ended on, so a row's sensitivity in the
    /// marginal block has to be a multiple of its row of that design.
    #[test]
    fn a_score_is_corrected_on_the_design_the_search_ended_on() {
        const ROWS: usize = 400;
        let mut rng = TestRng::new(0x0905_0001);
        let mut x = Array2::<f64>::zeros((ROWS, 1));
        let [mut y, mut z] = [(); 2].map(|()| Array1::<f64>::zeros(ROWS));
        for i in 0..ROWS {
            let at = 2.0 * rng.unit() - 1.0;
            let e = rng.normal();
            x[[i, 0]] = at;
            z[i] = 0.8 * at + e;
            let index = -0.3 + (4.0 * at).sin() + 0.8 * e;
            y[i] = f64::from(rng.unit() < gam_math::probability::normal_cdf(index));
        }
        let level = TermCollectionSpec {
            linear_terms: vec![],
            random_effect_terms: vec![],
            smooth_terms: vec![],
            level: Default::default(),
        };
        let mut surface = level.clone();
        surface.smooth_terms.push(SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "surface".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: vec![0],
                spec: MaternBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::EqualMass { num_centers: 10 },
                    length_scale: MaternLengthScale::auto_resolved(2.0),
                    nu: MaternNu::FiveHalves,
                    include_intercept: false,
                    identifiability: MaternIdentifiability::CenterSumToZero,
                    aniso_log_scales: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        });
        let spec = BernoulliMarginalSlopeTermSpec {
            y,
            weights: Array1::ones(ROWS),
            z,
            base_link: InverseLink::Standard(StandardLink::Probit),
            marginalspec: surface,
            slopespec: level,
            marginal_offset: Array1::zeros(ROWS),
            slope_offset: Array1::zeros(ROWS),
            frailty: FrailtySpec::None,
            score_warp: None,
            link_dev: None,
            latent_measure: LatentMeasureSpec::StandardNormal,
            residual: None,
            outer_start_levels: None,
            declared_latent_law: None,
        };
        let options = BlockwiseFitOptions { compute_covariance: true, ..Default::default() };
        // The closed form on a standardised score: its sensitivity is a row's own, with no part
        // through the nodes of an estimated law.
        let closed_form = || {
            LatentMeasureDecision::uncalibrated(
                LatentMeasureKind::StandardNormal,
                LatentLawConsumed::DeclaredFiniteLaw { nodes: 1 },
            )
        };
        let new = |decision| {
            FitProblem::new(x.view(), spec.clone(), &options, Some(decision), false)
                .expect("the problem is well posed")
                .0
        };
        let span = new(closed_form()).designs[0].design.to_dense();
        let calibration =
            fit_conditional_latent_calibration(&spec.z, &spec.weights, span.view(), false)
                .expect("the score's mean moves with x");
        let problem = new(LatentMeasureDecision {
            calibration: LatentMeasureCalibration::ConditionalLocationScale(calibration),
            ..closed_form()
        });
        let converged = problem
            .search(
                &SpatialLengthScaleOptimizationOptions::default(),
                &ThetaHints::default(),
                &RefCell::new(None),
            )
            .expect("the search converges");

        let end = converged.designs[0].design.to_dense();
        let largest = |m: &Array2<f64>| m.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        assert!(
            largest(&(&end - &span)) > 1.0e-2 * largest(&end),
            "the search has to move the design for this test to say anything"
        );
        let (sensitivity, _) = problem
            .score_sensitivity_to_zeta(&converged, None, converged.fit.beta.len())
            .expect("the closed form has a sensitivity");
        for (i, row) in end.rows().into_iter().enumerate() {
            let by_design = sensitivity.slice(s![i, ..end.ncols()]);
            let norm = row.dot(&row);
            let factor = by_design.dot(&row) / norm;
            for (&got, &column) in by_design.iter().zip(row) {
                assert!(
                    (got - factor * column).abs() <= 1.0e-10 * factor.abs() * norm.sqrt(),
                    "row {i}: {got} against {factor} times {column}"
                );
            }
        }
    }
}
