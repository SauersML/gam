//! What a survival marginal-slope fit fixes before its first solve (designs,
//! offsets, latent law, extra blocks, ρ domain), and the family and block specs
//! every solve of it is built from.

use super::*;
use crate::bms::{
    DeviationPrepared, EmpiricalZGrid, LatentLawConsumed, LatentMeasureCalibration,
    LatentMeasureKind, empirical_measure_sensitivity::EmpiricalZGridBuild,
};
use crate::fit_orchestration::FitFailure;
use crate::fit_orchestration::drivers::{
    joint_rho_resolvability_domain, penalized_block_rho_domain,
};
use crate::inference::predict_io::FittedLatentScoreMap;
use crate::latent_law_compression::{CompressedLaw, DesignPoint};
use crate::survival::lognormal_kernel::{FrailtyIdentification, frailty_identification};

/// The latent law a certificate chose for a re-solve (gam#2926): each score's
/// calibration and law, and the label the re-solved fit records.
pub(super) struct ChosenLatentLaw {
    pub(super) calibrations: Vec<LatentMeasureCalibration>,
    pub(super) measures: Vec<LatentMeasureKind>,
    /// [`SurvivalLatentScoreCalibration::primary_build`] of the chosen law.
    pub(super) primary_build: Option<EmpiricalZGridBuild>,
    pub(super) consumed: LatentLawConsumed,
}

/// The scores' axis in the fit and the law the kernel reads them on.
pub(super) struct FitLatentLaw {
    pub(super) calibration: SurvivalLatentScoreCalibration,
    /// `(m_j, s_j)`, the weighted location and scale of score `j` as given.
    pub(super) score_units: Vec<(f64, f64)>,
    /// `(m_j, s_j)` of the units score `j` is fitted in; `(0, 1)` keeps its axis.
    pub(super) fit_units: Vec<(f64, f64)>,
    /// Score `j`'s map from the units it was recorded in to the fit's.
    pub(super) score_maps: Vec<LatentZNormalization>,
    pub(super) covariance: ScoreCovarianceField,
    /// The persisted joint law of `K ≥ 2` scores (gam#2929).
    pub(super) joint: Option<SurvivalJointLatentLaw>,
    /// The law the anchored frame solves on; `None` is the Gaussian closed form.
    pub(super) law: Option<Arc<SurvivalLatentLaw>>,
}

impl FitLatentLaw {
    /// Settles the law and puts `spec.z` on the axis the fit reads.
    ///
    /// This runs once the frozen marginal design exists, because its span is what
    /// the conditional gates condition on, and before anything reads the scores
    /// (gam#2768).
    fn resolve(
        data: ArrayView2<'_, f64>,
        spec: &mut SurvivalMarginalSlopeTermSpec,
        policy_normalizations: &[LatentZNormalization],
        marginal_design: &TermCollectionDesign,
        chosen: Option<ChosenLatentLaw>,
    ) -> Result<Self, FitFailure> {
        let mut calibration = match chosen {
            Some(chosen) => chosen_calibration(spec, marginal_design, chosen)?,
            None => resolve_survival_latent_score_calibration(spec, marginal_design, data)
                .map_err(FitFailure::input)?,
        };
        // On a finite law `Σ_k w_k Φ(a + b·u_k) = Φ(q)` is unchanged under
        // `z → (z − m)/s`, `u_k → (u_k − m)/s`, `g → g·s`, so an uncalibrated score
        // is fitted in its weighted standard units (gam#3477). With `K ≥ 2` scores
        // the anchor reads the drive `Σ_j g_j z_j` on the scores' joint law, so each
        // coordinate's units are its own choice, also for one whose own gate kept
        // the Gaussian label (gam#4331). The Gaussian closed form states the score
        // is `N(0, 1)` as given, and a calibrated law reads the scale-free ζ axis:
        // both keep the score's axis.
        let score_count = spec.z.ncols();
        let score_units = (0..score_count)
            .map(|col| {
                crate::bms::weighted_location_scale(
                    &spec.z.column(col).to_owned(),
                    &spec.weights,
                    "survival marginal-slope",
                )
                .map(|units| (units.mean, units.sd))
            })
            .collect::<Result<Vec<(f64, f64)>, String>>()
            .map_err(FitFailure::input)?;
        let anchors_on_joint_law = score_count >= 2
            && calibration
                .per_score_measure
                .iter()
                .any(|measure| !matches!(measure, LatentMeasureKind::StandardNormal));
        let mut fit_units = vec![(0.0, 1.0); score_count];
        if score_count == 1 || anchors_on_joint_law {
            if score_count == 1
                && let Some(candidates) = calibration.moving_law.as_mut()
            {
                candidates.set_standard_units(score_units[0].0, score_units[0].1);
            }
            for col in 0..score_count {
                let measure = std::mem::replace(
                    &mut calibration.per_score_measure[col],
                    LatentMeasureKind::StandardNormal,
                );
                let (measure, law_units) = crate::bms::finite_law_in_standard_units(
                    measure,
                    &calibration.per_score[col],
                    score_units[col],
                )
                .map_err(FitFailure::invariant)?;
                calibration.per_score_measure[col] = measure;
                let uncalibrated =
                    matches!(calibration.per_score[col], LatentMeasureCalibration::None);
                fit_units[col] = if anchors_on_joint_law && uncalibrated {
                    score_units[col]
                } else {
                    law_units
                };
            }
        }
        for (col, &(mean, sd)) in fit_units.iter().enumerate() {
            if (mean, sd) != (0.0, 1.0) {
                spec.z
                    .column_mut(col)
                    .mapv_inplace(|score| (score - mean) / sd);
            }
        }
        let score_maps: Vec<LatentZNormalization> = policy_normalizations
            .iter()
            .zip(&fit_units)
            .map(|(policy, &(mean, sd))| LatentZNormalization {
                mean: policy.mean + policy.sd * mean,
                sd: policy.sd * sd,
            })
            .collect();
        // `Σ` in the family's identity is `Var(z | a)`: a score test per pair, on the
        // span the gate conditioned on, decides whether it moves with the row (gam#2766).
        let covariance = resolve_score_covariance_field(
            spec.z.view(),
            spec.weights.view(),
            calibration.conditioning.as_ref().map(|span| span.view()),
        )
        .map_err(FitFailure::unclassified)?;
        let mut resolved = Self {
            calibration,
            score_units,
            fit_units,
            score_maps,
            covariance,
            joint: None,
            law: None,
        };
        if anchors_on_joint_law {
            let calibration = &resolved.calibration;
            if let Some(reason) =
                joint_latent_law_measure_refusal(score_count, &calibration.per_score_measure)
            {
                return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration { reason }.into());
            }
            let (persisted, runtime) = resolved.joint_law(spec)?;
            resolved.law = Some(Arc::new(SurvivalLatentLaw::from_joint(
                resolved.calibration.primary_measure().clone(),
                runtime,
            )));
            resolved.joint = Some(persisted);
        } else if score_count == 1 {
            resolved.law =
                SurvivalLatentLaw::from_kind(resolved.calibration.primary_measure(), spec.z.nrows())
                    .map_err(FitFailure::invariant)?
                    .map(Arc::new);
        }
        if let Some(law) = resolved.law.as_ref()
            && let Some(reason) = anchored_kernel_unavailable_reason(spec)
        {
            let label = match &law.kind {
                _ if law.joint().is_some() => "joint",
                LatentMeasureKind::GlobalEmpirical { .. } => "global-empirical",
                LatentMeasureKind::LocalEmpirical { .. } => "local-empirical",
                LatentMeasureKind::StandardNormal => "standard-normal",
            };
            return Err(FitFailure::input(format!(
                "survival marginal-slope latent-measure gate produced a {label} latent law, but {reason}"
            )));
        }
        Ok(resolved)
    }

    /// The joint law of the scores, transported to each row's context by the
    /// covariance field (gam#2929).
    pub(super) fn joint_law(
        &self,
        spec: &SurvivalMarginalSlopeTermSpec,
    ) -> Result<(SurvivalJointLatentLaw, JointLatentLawRuntime), FitFailure> {
        build_joint_latent_law(
            spec.z.view(),
            spec.weights.view(),
            &self.covariance,
            self.calibration.conditioning.as_ref().map(|span| span.view()),
            &self.score_maps,
            &self.calibration.per_score,
            DEFAULT_JOINT_LATENT_NODES,
        )
        .map_err(FitFailure::unclassified)
    }
}

/// The gate's record for a re-solve on the law its certificate chose, with a
/// location-scale law's scores calibrated as the gate would have (gam#2926).
fn chosen_calibration(
    spec: &mut SurvivalMarginalSlopeTermSpec,
    marginal_design: &TermCollectionDesign,
    chosen: ChosenLatentLaw,
) -> Result<SurvivalLatentScoreCalibration, FitFailure> {
    let absorber_active = spec
        .score_influence_jacobian
        .as_ref()
        .is_some_and(|jacobian| jacobian.ncols() > 0);
    let conditioning = (!absorber_active)
        .then(|| {
            marginal_design
                .design
                .try_to_dense_arc("survival marginal-slope re-solve conditioning span")
        })
        .transpose()
        .map_err(FitFailure::input)?;
    let raw_scores = spec.z.clone();
    for (col, calibration) in chosen.calibrations.iter().enumerate() {
        if let LatentMeasureCalibration::ConditionalLocationScale(calibration) = calibration {
            let span = conditioning.as_ref().ok_or_else(|| {
                FitFailure::invariant(
                    "survival marginal-slope re-solve on a location-scale law requires the \
                     marginal conditioning block",
                )
            })?;
            let calibrated = FittedLatentScoreMap::conditional_only(calibration)
                .calibrate(raw_scores.column(col), Some(span.view()))
                .map_err(FitFailure::invariant)?;
            spec.z.column_mut(col).assign(&calibrated);
        }
    }
    Ok(SurvivalLatentScoreCalibration {
        certificate_laws: vec![None; chosen.calibrations.len()],
        per_score: chosen.calibrations,
        per_score_measure: chosen.measures,
        consumed: chosen.consumed,
        moving_law: None,
        primary_build: chosen.primary_build,
        raw_scores,
        conditioning,
    })
}

/// The blocks beyond `[time, marginal, slope]`, in block order.
#[derive(Default)]
pub(super) struct ExtraBlocks {
    pub(super) score_warp: Option<PerZScoreWarpPrepared>,
    pub(super) link_dev: Option<DeviationPrepared>,
    /// The Stage-1 influence columns `Z̃ = residualize(diag(s_f·β̂₀)·J, marginal, W)`,
    /// whose coefficient shifts `η₁` by `Z̃·γ` (gam#461).
    pub(super) influence: Option<Array2<f64>>,
}

/// The one-step pilot's reading of the training rows, which the extra blocks are
/// orthogonalised at.
struct PilotGeometry<'a> {
    /// `[time_exit | marginal]`.
    location_anchor: &'a DesignMatrix,
    slope_design: &'a DesignMatrix,
    z_primary: &'a Array1<f64>,
    eta: &'a Array1<f64>,
    /// The row curvature in `η₁` at `eta`. Orthogonality has to hold in the metric
    /// the joint Hessian has; in the plain sample-weight metric the blocks keep a
    /// near-null alias direction that a small λ lets run away.
    row_metric: Array1<f64>,
}

impl ExtraBlocks {
    fn prepare(
        spec: &SurvivalMarginalSlopeTermSpec,
        marginal_design: &TermCollectionDesign,
        pilot: &PilotGeometry<'_>,
        baseline_slope: f64,
        probit_scale: f64,
    ) -> Result<Self, FitFailure> {
        let influence = spec
            .score_influence_jacobian
            .as_ref()
            .filter(|jacobian| jacobian.ncols() > 0)
            .map(|jacobian| -> Result<Array2<f64>, FitFailure> {
                let marginal = marginal_design
                    .design
                    .try_to_dense_by_chunks("survival marginal-slope influence-absorber marginal span")
                    .map_err(FitFailure::input)?;
                crate::marginal_slope_orthogonal::residualized_influence_block(
                    jacobian,
                    &(&spec.slope_offset + baseline_slope),
                    probit_scale,
                    marginal.view(),
                    &pilot.row_metric,
                )
                .map_err(|reason| SurvivalMarginalSlopeError::NumericalFailure { reason }.into())
            })
            .transpose()?;
        // The scalar warp is orthogonalised before it is striped over the scores, so
        // every stripe carries the same residual basis.
        let score_warp = spec
            .score_warp
            .as_ref()
            .map(|config| -> Result<PerZScoreWarpPrepared, FitFailure> {
                let mut base = build_score_warp_deviation_block_from_seed(pilot.z_primary, config)
                    .map_err(crate::gamlss::wiggle_basis_failure)?;
                pilot.orthogonalize("score warp", &mut base, pilot.z_primary, config, &[])?;
                stripe_score_warp_across_z_coords(base.block, base.runtime, &spec.z)
                    .map_err(FitFailure::invariant)
            })
            .transpose()?;
        let link_dev = spec
            .link_dev
            .as_ref()
            .map(|config| -> Result<DeviationPrepared, FitFailure> {
                let mut prepared = build_link_deviation_block_from_knots_design_seed_and_weights(
                    &padded_deviation_seed(pilot.eta, 1.0, 0.5),
                    pilot.eta,
                    config,
                )
                .map_err(crate::gamlss::wiggle_basis_failure)?;
                let warp_basis = score_warp
                    .as_ref()
                    .map(|warp| warp.runtime.design(pilot.z_primary))
                    .transpose()
                    .map_err(FitFailure::invariant)?;
                pilot.orthogonalize(
                    "link deviation",
                    &mut prepared,
                    pilot.eta,
                    config,
                    warp_basis.as_slice(),
                )?;
                Ok(prepared)
            })
            .transpose()?;
        Ok(Self {
            score_warp,
            link_dev,
            influence,
        })
    }

    /// Each block's design and dense penalties, in block order.
    fn penalized_designs(&self) -> Vec<(DesignMatrix, Vec<Array2<f64>>)> {
        let flex = self
            .score_warp
            .iter()
            .map(|warp| &warp.block)
            .chain(self.link_dev.iter().map(|deviation| &deviation.block))
            .map(|block| {
                let penalties = block.penalties.iter().map(|penalty| penalty.to_dense());
                (block.design.clone(), penalties.collect::<Vec<_>>())
            });
        let influence = self.influence.iter().map(|columns| {
            let ridge = Array2::<f64>::eye(columns.ncols());
            (DesignMatrix::from(columns.clone()), vec![ridge])
        });
        flex.chain(influence).collect()
    }

    /// The coefficients of a converged solve, read off its block states in the
    /// order `SurvivalFitProblem::blocks` pushes the blocks.
    pub(super) fn converged_hints(&self, block_states: &[ParameterBlockState]) -> ThetaHints {
        let beta = |block: usize| Some(block_states[block].beta.clone());
        let link_dev_block = 3 + usize::from(self.score_warp.is_some());
        ThetaHints {
            time_beta: beta(0),
            marginal_beta: beta(1),
            slope_beta: beta(2),
            score_warp_beta: self.score_warp.as_ref().and_then(|_| beta(3)),
            link_dev_beta: self.link_dev.as_ref().and_then(|_| beta(link_dev_block)),
        }
    }
}

impl PilotGeometry<'_> {
    /// Reparameterises a flex block onto the directions its anchors do not span. A
    /// fully aliased block keeps its columns: the identifiability audit of the
    /// joint design attributes and drops them.
    fn orthogonalize(
        &self,
        label: &str,
        block: &mut DeviationPrepared,
        argument: &Array1<f64>,
        config: &DeviationBlockConfig,
        flex_anchors: &[Array2<f64>],
    ) -> Result<(), FitFailure> {
        let mut anchors = Vec::with_capacity(2 + flex_anchors.len());
        for design in [self.location_anchor, self.slope_design] {
            let dense = design
                .try_to_dense_arc("survival marginal-slope flex anchor")
                .map_err(FitFailure::input)?;
            anchors.push(dense.as_ref().clone());
        }
        anchors.extend_from_slice(flex_anchors);
        let basis = block.runtime.design(argument).map_err(FitFailure::unclassified)?;
        let outcome = install_bms_flex_block_on_total_jacobian(
            block,
            config,
            &basis,
            &anchors,
            &self.row_metric,
            argument,
        )
        .map_err(FitFailure::unclassified)?;
        if let FlexCompileOutcome::FullyAliased { reason } = outcome {
            log::debug!("[survival-marginal-slope] the {label} block is fully aliased: {reason}");
        }
        Ok(())
    }
}

pub(super) struct SurvivalFitProblem {
    /// The caller's spec with the scores on the fit's axis and every offset composed.
    pub(super) spec: SurvivalMarginalSlopeTermSpec,
    pub(super) marginal_spec: TermCollectionSpec,
    pub(super) marginal_design: TermCollectionDesign,
    pub(super) slope_spec: TermCollectionSpec,
    /// The covariate factor of the slope block; `slope_layout` applies the
    /// follow-up margin.
    pub(super) slope_design: TermCollectionDesign,
    /// One frozen spec per surface of a per-score slope.
    pub(super) slope_surface_specs: Option<Vec<TermCollectionSpec>>,
    pub(super) slope_topology: SlopeTopology,
    /// `s_j·o + b₀` per channel of a per-score slope (gam#4331).
    per_score_slope_offsets: Option<Array2<f64>>,
    common_slope_offset: Array1<f64>,
    pub(super) baseline_slope: f64,
    pub(super) latent: FitLatentLaw,
    /// The certified compression of a declared law with many atoms, and the
    /// declared atoms it stands for (gam#2928).
    pub(super) compression: Option<CompressedLaw>,
    pub(super) declared_latent_law: Option<EmpiricalZGrid>,
    pub(super) extra: ExtraBlocks,
    pub(super) setup: ExactJointHyperSetup,
    /// Smoothing parameters of the `[time, marginal, slope]` blocks.
    pub(super) core_rho_dim: usize,
    baseline_axis_count: usize,
    pub(super) sigma_is_learned: bool,
    initial_sigma: Option<f64>,
    pub(super) time_wiggle_ncols: usize,
    time_linear_constraints: Option<LinearInequalityConstraints>,
    entry_at_origin: Arc<Array1<bool>>,
    event: Arc<Array1<f64>>,
    weights: Arc<Array1<f64>>,
    z: Arc<Array2<f64>>,
    offset_entry: Arc<Array1<f64>>,
    offset_exit: Arc<Array1<f64>>,
    derivative_offset_exit: Arc<Array1<f64>>,
    intercept_warm_starts: Arc<SurvivalInterceptWarmStartCache>,
    taylor_layout: SharedTaylorLayout,
}

impl SurvivalFitProblem {
    /// The problem, and the one-step pilot's `[time, marginal, slope]` coefficients.
    pub(super) fn new(
        data: ArrayView2<'_, f64>,
        mut spec: SurvivalMarginalSlopeTermSpec,
        kappa_options: &SpatialLengthScaleOptimizationOptions,
        compression_design: &[DesignPoint],
        chosen_law: Option<ChosenLatentLaw>,
    ) -> Result<(Self, [Array1<f64>; 3]), FitFailure> {
        validate_spec(&spec).map_err(FitFailure::input)?;
        if spec.base_link != InverseLink::Standard(StandardLink::Probit) {
            return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                reason: format!(
                    "survival-marginal-slope currently supports only probit base_link, got {:?}",
                    spec.base_link
                ),
            }
            .into());
        }
        let (z, policy_normalizations) = standardize_latent_z_matrix_with_policy(
            &spec.z,
            &spec.weights,
            "survival-marginal-slope",
            &spec.latent_z_policy,
        )
        .map_err(FitFailure::input)?;
        spec.z = z;
        let n = spec.age_entry.len();
        let entry_at_origin = Arc::new(
            spec.age_entry
                .mapv(|entry| entry <= crate::survival::base::ENTRY_AT_ORIGIN_THRESHOLD),
        );
        let (initial_sigma, log_sigma_coordinate) = match &spec.frailty {
            FrailtySpec::GaussianShift {
                scale:
                    scale @ (FrailtyScale::Fixed { sigma }
                    | FrailtyScale::Learned {
                        initial_sigma: sigma,
                    }),
            } => (Some(*sigma), scale.learned_log_sigma_coordinate()),
            FrailtySpec::None => (None, None),
            FrailtySpec::HazardMultiplier { .. } => {
                return Err(FitFailure::invariant(
                    "validate_spec accepted a hazard-multiplier frailty",
                ));
            }
        };
        let probit_scale = probit_frailty_scale(initial_sigma);

        // ── Surfaces ──
        let slope_specs = spec
            .slopespecs
            .clone()
            .unwrap_or_else(|| vec![spec.slopespec.clone()]);
        if slope_specs.len() != spec.z.ncols() && slope_specs.len() != 1 {
            return Err(SurvivalMarginalSlopeError::IncompatibleDimensions {
                reason: format!(
                    "survival marginal-slope expected either one shared slope spec or one spec per z coordinate (K={}); got {}",
                    spec.z.ncols(),
                    slope_specs.len()
                ),
            }
            .into());
        }
        let mut surface_specs = vec![spec.marginalspec.clone()];
        surface_specs.extend(slope_specs);
        for surface in &mut surface_specs {
            enable_surface_identifiability_double_penalty(surface);
        }
        // Built twice: every later rebuild starts from the frozen specs, whose
        // captured transforms can drop a penalty the first build carries.
        let (_, mut surface_specs) =
            build_term_collection_designs_and_freeze_joint(data, &surface_specs)?;
        let (mut surface_designs, _) =
            build_term_collection_designs_and_freeze_joint(data, &surface_specs).map_err(|e| {
                FitFailure::from(e).context("failed to rebuild frozen probe SMGS joint designs")
            })?;
        let marginal_design = surface_designs.remove(0);
        let marginal_spec = surface_specs.remove(0);
        let frailty_surfaces: Vec<Array2<f64>> = if log_sigma_coordinate.is_some() {
            surface_designs
                .iter()
                .map(|surface| surface.design.to_dense())
                .collect()
        } else {
            Vec::new()
        };
        let (slope_design, slope_spec, slope_topology) =
            combine_slope_surface_designs(surface_designs, &surface_specs)
                .map_err(FitFailure::invariant)?;
        let per_score = slope_topology.is_per_score();
        if per_score {
            refuse_terms_beside_per_score_slope(&spec, &marginal_spec, &slope_spec)?;
        }
        let (tensored_slope, slope_follow_up) =
            tensorize_slope_design_over_time(slope_design.clone(), &spec.slope_template)
                .map_err(FitFailure::invariant)?;
        if slope_follow_up.is_some()
            && let Some(reason) = follow_up_slope_refusal(&spec)
        {
            return Err(SurvivalMarginalSlopeError::InvalidInput {
                reason: reason.to_string(),
            }
            .into());
        }
        spec.marginal_offset = marginal_design.compose_offset(
            spec.marginal_offset.view(),
            "survival marginal-slope marginal block",
        )?;
        spec.slope_offset = tensored_slope.compose_offset(
            spec.slope_offset.view(),
            "survival marginal-slope slope block",
        )?;

        // ── Latent law ──
        let compression = match spec.declared_latent_law.as_ref() {
            Some(law) => CompressedLaw::compress(&law.nodes, &law.weights, compression_design)
                .map_err(FitFailure::input)?,
            None => None,
        };
        let declared_latent_law = match compression.as_ref() {
            Some(compressed) => {
                let grid = compressed.grid();
                log::debug!(
                    "[survival-marginal-slope latent-z] declared latent law of {} atoms compressed \
                     to {} nodes in {} bins for the anchor (gam#2928)",
                    compressed.atoms(),
                    grid.nodes.len(),
                    compressed.bins(),
                );
                let grid = EmpiricalZGrid::new(
                    grid.nodes.clone(),
                    grid.weights.clone(),
                    "survival marginal-slope compressed declared latent law",
                )
                .map_err(FitFailure::invariant)?;
                spec.declared_latent_law.replace(grid)
            }
            None => None,
        };
        let latent = FitLatentLaw::resolve(
            data,
            &mut spec,
            &policy_normalizations,
            &marginal_design,
            chosen_law,
        )?;

        // ── Offsets and the pooled baseline slope ──
        // A slope offset is a slope on each score as given; on the fit's score
        // `(z_j − m_j)/s_j` it is `s_j` times that.
        let raw_slope_offset = spec.slope_offset.clone();
        spec.slope_offset *= latent.score_maps[0].sd;
        let z_primary = spec.z.column(0).to_owned();
        let z_primary_variance =
            Array1::from_shape_fn(n, |row| latent.covariance.at_row(row).to_dense()[[0, 0]]);
        let baseline_slope = pooled_survival_baseline(
            &spec.event_target,
            &spec.weights,
            &entry_at_origin,
            &z_primary,
            &z_primary_variance,
            &spec.time_block.offset_entry,
            &spec.time_block.offset_exit,
            &spec.time_block.derivative_offset_exit,
            probit_scale,
        )?;
        let common_slope_offset = &spec.slope_offset + baseline_slope;
        let per_score_slope_offsets = per_score.then(|| {
            Array2::from_shape_fn((n, latent.score_maps.len()), |(row, col)| {
                latent.score_maps[col].sd * raw_slope_offset[row] + baseline_slope
            })
        });
        if log_sigma_coordinate.is_some() {
            require_identified_frailty(
                &frailty_surfaces,
                &common_slope_offset,
                per_score,
                spec.z.ncols(),
            )?;
        }

        // ── One-step pilot and the blocks orthogonalised at it ──
        let location_anchor = DesignMatrix::hstack(vec![
            spec.time_block.design_exit.clone(),
            marginal_design.design.clone(),
        ])
        .map_err(|e| {
            FitFailure::invariant(format!(
                "survival marginal-slope cross-block anchor stack failed to concatenate time + marginal design at training rows: {e}"
            ))
        })?;
        let pilot = survival_nonrigid_pilot_eta(
            n,
            &location_anchor,
            &tensored_slope.design,
            &z_primary,
            &spec.time_block.offset_exit,
            &spec.marginal_offset,
            &spec.slope_offset,
            baseline_slope,
            &spec.weights,
            &spec.event_target,
            probit_scale,
        )
        .map_err(FitFailure::numerical)?;
        let row_metric = survival_pilot_irls_row_metric_at_eta(
            &pilot.eta1,
            &spec.weights,
            &spec.event_target,
        )
        .map_err(|e| {
            FitFailure::numerical(format!("survival cross-block W metric construction: {e}"))
        })?;
        let extra = ExtraBlocks::prepare(
            &spec,
            &marginal_design,
            &PilotGeometry {
                location_anchor: &location_anchor,
                slope_design: &tensored_slope.design,
                z_primary: &z_primary,
                eta: &pilot.eta1,
                row_metric,
            },
            baseline_slope,
            probit_scale,
        )?;
        let time_width = spec.time_block.design_exit.ncols();
        let pilot_coefficients = [
            pilot.location_beta.slice(s![..time_width]).to_owned(),
            pilot.location_beta.slice(s![time_width..]).to_owned(),
            pilot.slope_beta,
        ];

        // ── Outer coordinates: [ρ | log κ | baseline chart | log σ] ──
        let [rho0, rho_lower, rho_upper] =
            rho_seed_and_domain(&spec, &marginal_design, &tensored_slope, &extra)?;
        let [mut family0, mut family_lower, mut family_upper] = match &spec.baseline_hyper {
            SurvivalMarginalSlopeBaselineHyperSpec::Linear { .. } => Default::default(),
            SurvivalMarginalSlopeBaselineHyperSpec::Nonlinear { chart } => {
                let (lower, upper) = chart.theta_bounds();
                [chart.initial_theta().to_vec(), lower.to_vec(), upper.to_vec()]
            }
        };
        let baseline_axis_count = family0.len();
        if let Some((seed, lower, upper)) = log_sigma_coordinate {
            family0.push(seed);
            family_lower.push(lower);
            family_upper.push(upper);
        }
        let surfaces = [&marginal_spec, &slope_spec];
        let setup = crate::location_scale_engine::build_location_scale_exact_joint_setup(
            data,
            if kappa_options.enabled { &surfaces[..] } else { &[] },
            rho0,
            rho_lower,
            rho_upper,
        )?
        .with_auxiliary(
            Array1::from_vec(family0),
            Array1::from_vec(family_lower),
            Array1::from_vec(family_upper),
        );
        let time_wiggle_ncols = spec
            .timewiggle_block
            .as_ref()
            .map(|wiggle| time_wiggle_basis_ncols(&wiggle.knots, wiggle.degree))
            .transpose()
            .map_err(FitFailure::input)?
            .unwrap_or(0);
        let problem = Self {
            core_rho_dim: spec.time_block.penalties.len()
                + marginal_design.penalties.len()
                + tensored_slope.penalties.len(),
            slope_surface_specs: per_score.then_some(surface_specs),
            // Validation proved D ≥ 0 and offsets ≥ guard, so β ≥ 0 implies
            // `Dβ + o ≥ guard` on every row.
            time_linear_constraints: LinearInequalityConstraints::from_per_coordinate_lower_bounds(
                &Array1::zeros(time_width),
            ),
            event: Arc::new(spec.event_target.clone()),
            weights: Arc::new(spec.weights.clone()),
            z: Arc::new(spec.z.clone()),
            offset_entry: Arc::new(spec.time_block.offset_entry.clone()),
            offset_exit: Arc::new(spec.time_block.offset_exit.clone()),
            derivative_offset_exit: Arc::new(spec.time_block.derivative_offset_exit.clone()),
            intercept_warm_starts: new_intercept_warm_start_cache(n),
            taylor_layout: SharedTaylorLayout::default(),
            sigma_is_learned: log_sigma_coordinate.is_some(),
            spec,
            marginal_spec,
            marginal_design,
            slope_spec,
            slope_design,
            slope_topology,
            per_score_slope_offsets,
            common_slope_offset,
            baseline_slope,
            latent,
            compression,
            declared_latent_law,
            extra,
            setup,
            baseline_axis_count,
            initial_sigma,
            time_wiggle_ncols,
            entry_at_origin,
        };
        Ok((problem, pilot_coefficients))
    }

    /// The slope block's design, its covariate design tensored against the
    /// follow-up margin, and the layout that reads it. Per-score surfaces own one
    /// intercept each, which the single spec `rebuilt` comes from does not build,
    /// so they keep the design they were combined into (gam#2929).
    pub(super) fn slope_layout(
        &self,
        rebuilt: &TermCollectionDesign,
    ) -> Result<(TermCollectionDesign, SlopeLayout), String> {
        let covariate = if self.slope_topology.is_per_score() {
            &self.slope_design
        } else {
            rebuilt
        };
        let (design, follow_up) =
            tensorize_slope_design_over_time(covariate.clone(), &self.spec.slope_template)?;
        let layout = match self.per_score_slope_offsets.as_ref() {
            Some(offsets) => self
                .slope_topology
                .materialize_identity_with_channel_offsets(design.design.clone(), offsets.clone())?,
            None => self
                .slope_topology
                .materialize_identity(design.design.clone(), &self.common_slope_offset)?,
        };
        let layout = attach_slope_follow_up(layout, follow_up.as_ref())?;
        layout.validate_for(self.spec.z.ncols())?;
        Ok((design, layout))
    }

    /// The family at `theta`. The rigid pilot carries none of the extra blocks, so
    /// it never enters the flex joint-Newton path.
    pub(super) fn family(
        &self,
        marginal_design: &TermCollectionDesign,
        slope_design: &TermCollectionDesign,
        theta: &Array1<f64>,
        flex: FlexActivation,
        jeffreys_armed: bool,
    ) -> Result<SurvivalMarginalSlopeFamily, String> {
        let family_theta = theta.slice(s![self.setup.rho_dim() + self.setup.log_kappa_dim()..]);
        let baseline_geometry = match &self.spec.baseline_hyper {
            SurvivalMarginalSlopeBaselineHyperSpec::Linear { .. } => None,
            SurvivalMarginalSlopeBaselineHyperSpec::Nonlinear { chart } => {
                let baseline = family_theta.slice(s![..self.baseline_axis_count]).to_owned();
                Some(Arc::new(chart.evaluate(&baseline)?))
            }
        };
        let log_sigma = self
            .sigma_is_learned
            .then(|| family_theta[self.baseline_axis_count]);
        let family_hyper = SurvivalMarginalSlopeFamilyHyperState::new(baseline_geometry, log_sigma)?;
        let (offset_entry, offset_exit, derivative_offset_exit) =
            match family_hyper.baseline_geometry.as_ref() {
                Some(geometry) => (
                    Arc::new(geometry.offset_entry.clone()),
                    Arc::new(geometry.offset_exit.clone()),
                    Arc::new(geometry.derivative_offset_exit.clone()),
                ),
                None => (
                    Arc::clone(&self.offset_entry),
                    Arc::clone(&self.offset_exit),
                    Arc::clone(&self.derivative_offset_exit),
                ),
            };
        let extra = match flex {
            FlexActivation::On => Some(&self.extra),
            FlexActivation::OffForRigidPilot => None,
        };
        let time_block = &self.spec.time_block;
        let timewiggle = self.spec.timewiggle_block.as_ref();
        let family = SurvivalMarginalSlopeFamily {
            jeffreys_armed,
            latent_law: self.latent.law.clone(),
            n: self.spec.age_entry.len(),
            event: Arc::clone(&self.event),
            weights: Arc::clone(&self.weights),
            z: Arc::clone(&self.z),
            score_covariance: self.latent.covariance.clone(),
            gaussian_frailty_sd: log_sigma.map(f64::exp).or(self.initial_sigma),
            family_hyper,
            derivative_guard: self.spec.derivative_guard,
            design_entry: time_block.design_entry.clone(),
            design_exit: time_block.design_exit.clone(),
            design_derivative_exit: time_block.design_derivative_exit.clone(),
            offset_entry,
            offset_exit,
            derivative_offset_exit,
            entry_at_origin: Arc::clone(&self.entry_at_origin),
            marginal_design: marginal_design.design.clone(),
            slope_layout: self.slope_layout(slope_design)?.1,
            score_warp: extra
                .and_then(|extra| extra.score_warp.as_ref())
                .map(|warp| warp.runtime.clone()),
            link_dev: extra
                .and_then(|extra| extra.link_dev.as_ref())
                .map(|deviation| deviation.runtime.clone()),
            influence_absorber: extra.and_then(|extra| extra.influence.clone()),
            time_linear_constraints: self.time_linear_constraints.clone(),
            time_wiggle_knots: timewiggle.map(|wiggle| wiggle.knots.clone()),
            time_wiggle_degree: timewiggle.map(|wiggle| wiggle.degree),
            time_wiggle_ncols: self.time_wiggle_ncols,
            intercept_warm_starts: Some(Arc::clone(&self.intercept_warm_starts)),
            taylor_layout: Arc::clone(&self.taylor_layout),
        };
        if family.flex_active() {
            // The outer Hessian reads the fourth order, so rows it does not fit in are refused here.
            family.taylor_layout.through(4, flex_primary_slices(&family).total)?;
        }
        family.memoize_operator_backed_designs();
        Ok(family)
    }

    /// The block specs at `rho`, started from `hints`. A hint whose width is not its
    /// block's current design is not used: a pilot's identifiability reduction or a
    /// κ probe can change the width (gam#374).
    pub(super) fn blocks(
        &self,
        hints: &ThetaHints,
        rho: &Array1<f64>,
        marginal_design: &TermCollectionDesign,
        slope_design: &TermCollectionDesign,
        flex: FlexActivation,
    ) -> Result<Vec<ParameterBlockSpec>, String> {
        fn take(rho: &Array1<f64>, cursor: &mut usize, width: usize) -> Array1<f64> {
            let part = rho.slice(s![*cursor..*cursor + width]).to_owned();
            *cursor += width;
            part
        }
        let (slope_design, slope_layout) = self.slope_layout(slope_design)?;
        let time_block = &self.spec.time_block;
        let mut cursor = 0usize;
        let rho_time = take(rho, &mut cursor, time_block.penalties.len());
        let rho_marginal = take(rho, &mut cursor, marginal_design.penalties.len());
        let rho_slope = take(rho, &mut cursor, slope_design.penalties.len());
        let time_dim = time_block.design_exit.ncols();
        let time_seed = [hints.time_beta.as_ref(), time_block.initial_beta.as_ref()]
            .into_iter()
            .flatten()
            .find(|beta| beta.len() == time_dim);
        let time_beta = match self.time_linear_constraints.as_ref() {
            Some(constraints) => Some(project_onto_linear_constraints(
                time_dim,
                constraints,
                time_seed,
            )?),
            None => time_seed.cloned(),
        };
        let of_width = |hint: &Option<Array1<f64>>, width: usize| {
            hint.as_ref().filter(|beta| beta.len() == width).cloned()
        };
        let mut blocks = vec![
            build_time_blockspec(time_block, &time_block.design_exit, rho_time, time_beta),
            build_marginal_blockspec(
                marginal_design,
                &self.spec.marginal_offset,
                rho_marginal,
                of_width(&hints.marginal_beta, marginal_design.design.ncols()),
            ),
            build_slope_blockspec(
                &slope_design,
                &slope_layout,
                self.baseline_slope,
                &self.spec.slope_offset,
                rho_slope,
                of_width(&hints.slope_beta, slope_layout.coefficient_design().ncols()),
                Arc::clone(&self.z),
                self.latent.covariance.clone(),
            )?,
        ];
        if let FlexActivation::On = flex {
            if let Some(warp) = self.extra.score_warp.as_ref() {
                blocks.push(build_per_z_score_warp_aux_blockspec(
                    warp,
                    take(rho, &mut cursor, warp.block.penalties.len()),
                    hints.score_warp_beta.clone(),
                )?);
            }
            push_deviation_aux_blockspecs(
                &mut blocks,
                rho,
                &mut cursor,
                None,
                self.extra.link_dev.as_ref(),
                None,
                hints.link_dev_beta.clone(),
            )?;
            if let Some(columns) = self.extra.influence.as_ref() {
                let width = columns.ncols();
                blocks.push(ParameterBlockSpec {
                    name: "influence_absorber".to_string(),
                    design: DesignMatrix::from(columns.clone()),
                    offset: Array1::zeros(columns.nrows()),
                    penalties: vec![PenaltyMatrix::Dense(Array2::<f64>::eye(width))],
                    nullspace_dims: vec![0],
                    initial_log_lambdas: take(rho, &mut cursor, 1),
                    initial_beta: Some(Array1::zeros(width)),
                    // Between marginal (150) and slope (120): on a shared leakage axis
                    // the canonical gauge demotes the slope direction (gam#461).
                    gauge_priority: 130,
                    jacobian_callback: None,
                    stacked_design: None,
                    stacked_offset: None,
                });
            }
        }
        if let Some(wiggle) = self.spec.timewiggle_block.as_ref()
            && self.time_wiggle_ncols > 0
        {
            blocks[0].jacobian_callback = Some(Arc::new(TimeBlockJacobian::new(
                &time_block.design_entry,
                &time_block.design_exit,
                &time_block.design_derivative_exit,
                Some(TimeWiggleOrigin {
                    knots: wiggle.knots.clone(),
                    degree: wiggle.degree,
                    entry: &*self.offset_entry + &self.spec.marginal_offset,
                    exit: &*self.offset_exit + &self.spec.marginal_offset,
                    exit_rate: self.derivative_offset_exit.to_vec().into(),
                }),
            )));
        }
        Ok(blocks)
    }

    /// The ψ derivatives and family axes of the outer coordinates at `theta`.
    pub(super) fn hyper_layout(
        &self,
        data: ArrayView2<'_, f64>,
        theta: &Array1<f64>,
        specs: &[TermCollectionSpec],
        designs: &[TermCollectionDesign],
    ) -> Result<crate::custom_family::SharedCustomFamilyHyperLayout, String> {
        let searched = |spec: &TermCollectionSpec| {
            self.setup.log_kappa_dim() > 0 && !spatial_length_scale_term_indices(spec).is_empty()
        };
        let unavailable = |block: &str| {
            format!(
                "survival marginal-slope: {block} block has spatial terms but spatial psi derivatives are unavailable"
            )
        };
        let marginal = if searched(&self.marginal_spec) {
            build_block_spatial_psi_derivatives(data, &specs[0], &designs[0])?
                .ok_or_else(|| unavailable("marginal"))?
        } else {
            Vec::new()
        };
        let slope = if searched(&self.slope_spec) {
            // The penalties of a slope tensored over follow-up carry the margin's metric.
            match crate::survival::time_margin_metric::TimeMarginPenaltyMetric::from_template(
                &self.spec.slope_template,
                &designs[1].design,
                designs[1].penalties.len(),
                "slope",
            )? {
                Some(metric) => {
                    crate::spatial_psi_bridge::build_block_spatial_psi_derivatives_with_transform(
                        data,
                        &specs[1],
                        &designs[1],
                        &metric,
                    )?
                }
                None => build_block_spatial_psi_derivatives(data, &specs[1], &designs[1])?,
            }
            .ok_or_else(|| unavailable("slope"))?
        } else {
            Vec::new()
        };
        let mut derivative_blocks = vec![Vec::new(), marginal, slope];
        derivative_blocks.extend(self.extra.score_warp.iter().map(|_| Vec::new()));
        derivative_blocks.extend(self.extra.link_dev.iter().map(|_| Vec::new()));
        Ok(Arc::new(crate::custom_family::CustomFamilyHyperLayout::new(
            derivative_blocks,
            (0..self.setup.auxiliary_dim()).collect(),
            theta.slice(s![self.setup.rho_dim()..]).to_owned(),
        )?))
    }
}

/// The per-score row terms read the location indices as linear in the time
/// coefficients. The ψ terms of a spatial length scale are formed on the
/// shared-slope row program, and the length-scale search rebuilds the slope
/// block from one spec.
fn refuse_terms_beside_per_score_slope(
    spec: &SurvivalMarginalSlopeTermSpec,
    marginal_spec: &TermCollectionSpec,
    slope_spec: &TermCollectionSpec,
) -> Result<(), SurvivalMarginalSlopeError> {
    let score_count = spec.z.ncols();
    let reason = if spec.timewiggle_block.is_some() {
        format!(
            "a time wiggle beside a per-score slope over K={score_count} scores is refused: the \
             per-score likelihood reads the baseline as linear in its coefficients, so the wiggle \
             would be left out of its derivatives"
        )
    } else if !spatial_length_scale_term_indices(marginal_spec).is_empty() {
        format!(
            "a spatial length-scale term in the marginal formula of a per-score slope over \
             K={score_count} scores is refused: its length-scale derivatives are formed on the \
             shared-slope row program, not on the per-score likelihood this fit optimises \
             (gam#2938)"
        )
    } else if !spatial_length_scale_term_indices(slope_spec).is_empty() {
        "a spatial length-scale term on a per-score slope surface is refused: the length-scale \
         search rebuilds the slope block from one concatenated spec, which cannot rebuild one \
         surface per score"
            .to_string()
    } else {
        return Ok(());
    };
    Err(SurvivalMarginalSlopeError::UnsupportedConfiguration { reason })
}

/// Why a follow-up-varying slope cannot be combined with this spec: each case adds
/// primaries, or a hyperparameter calculus, that reads the time-constant frame.
fn follow_up_slope_refusal(spec: &SurvivalMarginalSlopeTermSpec) -> Option<&'static str> {
    if spec.score_warp.is_some() || spec.link_dev.is_some() {
        Some(
            "a follow-up-varying slope is not yet supported together with a score-warp or \
             link-deviation flex block: those surfaces add their own primaries on top of the \
             time-constant frame",
        )
    } else if spec.score_influence_jacobian.is_some() {
        Some(
            "a follow-up-varying slope is not yet supported together with a CTN Stage-1 influence \
             absorber: the absorber adds a trailing primary that the time-constant frame's \
             cross-block assembly indexes by position",
        )
    } else if spec.timewiggle_block.is_some()
        && matches!(
            spec.baseline_hyper,
            SurvivalMarginalSlopeBaselineHyperSpec::Nonlinear { .. }
        )
    {
        Some(
            "a follow-up-varying slope is not yet supported together with a time-wiggle baseline \
             whose baseline chart is learned: that chart's hyperparameter calculus runs the FLEX \
             family program, which carries the time-constant slope frame",
        )
    } else {
        None
    }
}

/// A learned frailty σ is identified only where the slope's fixed offset leaves a
/// slope surface's span (gam#2938). A follow-up margin is a partition of unity, so
/// a covariate design's span sits inside its channels' span at every time.
fn require_identified_frailty(
    surfaces: &[Array2<f64>],
    slope_offset: &Array1<f64>,
    per_score: bool,
    score_count: usize,
) -> Result<(), FitFailure> {
    let views: Vec<_> = surfaces.iter().map(|surface| surface.view()).collect();
    let reason = match frailty_identification(&views, slope_offset.view())
        .map_err(FitFailure::invariant)?
    {
        FrailtyIdentification::NotIdentified { .. } => LEARNED_FRAILTY_NOT_IDENTIFIED.to_string(),
        FrailtyIdentification::Undecided { surface } => format!(
            "a learned Gaussian-shift frailty σ is refused: slope surface {surface}'s column space \
             is not separated from rounding at its rank boundary, so whether the slope offset \
             identifies σ cannot be decided (gam#2938)"
        ),
        FrailtyIdentification::IdentifiedByOffset { .. } if per_score => format!(
            "a learned Gaussian frailty on a per-score slope over K={score_count} scores, \
             identified only by the slope's fixed offset, is refused: its log-σ derivatives are \
             formed on the shared-slope row program, not on the per-score likelihood this fit \
             optimises (gam#2938)"
        ),
        FrailtyIdentification::IdentifiedByOffset { .. } => return Ok(()),
    };
    Err(SurvivalMarginalSlopeError::UnsupportedConfiguration { reason }.into())
}

/// The seed, lower and upper bound of every smoothing parameter, in block order.
///
/// The time penalties act on the design's base columns and, with a time wiggle, on
/// the warp's Jacobian at the baseline predictor, not on the zero placeholder tail,
/// so both are read against that acting design (gam#3061).
fn rho_seed_and_domain(
    spec: &SurvivalMarginalSlopeTermSpec,
    marginal_design: &TermCollectionDesign,
    slope_design: &TermCollectionDesign,
    extra: &ExtraBlocks,
) -> Result<[Array1<f64>; 3], FitFailure> {
    let acting_exit = time_block_acting_exit_design(
        &spec.time_block.design_exit,
        spec.time_block.offset_exit.view(),
        spec.timewiggle_block.as_ref(),
    )
    .map_err(FitFailure::input)?;
    let mut seed = time_block_log_lambda_seeds(
        &acting_exit,
        &spec.time_block.penalties,
        spec.timewiggle_block.as_ref().map_or(0, |wiggle| wiggle.ncols),
    )
    .map_err(FitFailure::input)?;
    let (mut lower, mut upper) =
        penalized_block_rho_domain(&acting_exit, spec.time_block.penalties.iter());
    for surface in [marginal_design, slope_design] {
        seed.extend(
            block_log_lambda_seeds(
                &surface.design,
                surface.penalties.iter().map(|penalty| &penalty.local),
            )
            .map_err(FitFailure::input)?,
        );
        let (lo, hi) = joint_rho_resolvability_domain(
            &surface.design,
            &surface.penalties,
            surface.penalties.len(),
        );
        lower.extend(lo.iter().copied());
        upper.extend(hi.iter().copied());
    }
    for (design, penalties) in &extra.penalized_designs() {
        let (lo, hi) = penalized_block_rho_domain(design, penalties.iter());
        lower.extend(lo);
        upper.extend(hi);
        seed.extend(penalties.iter().map(|_| 0.0));
    }
    // The absorber's ridge, the trailing coordinate, starts at the leakage scale.
    if extra.influence.is_some()
        && let Some(absorber) = seed.last_mut()
    {
        *absorber = crate::marginal_slope_orthogonal::influence_absorber_log_lambda(
            spec.age_entry.len(),
        );
    }
    Ok([seed, lower, upper].map(Array1::from_vec))
}
