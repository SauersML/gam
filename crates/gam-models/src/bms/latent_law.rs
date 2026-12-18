//! The law of the latent score that an anchor integrates over: what a request declares, what the
//! conditional tests found, which law the fit consumed, and the finite laws themselves.

use super::*;

pub(crate) const DEFAULT_EMPIRICAL_LATENT_GRID_SIZE: usize = 65;

/// Which law of the latent score a marginal-slope fit anchors on (gam#2926).
///
/// The anchoring equation `E_p[Φ(α + b·z) | a] = π(a)` has a unique solution on
/// every finite law, and the closed-form Gaussian lowering is its `N(0, 1)`
/// case, so the default is the law the score HAS and the Gaussian form is a
/// declaration a caller makes about the score, never the target of a transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatentMeasureSpec {
    /// The default: estimate the conditional law of the score on the
    /// marginal-index span and anchor on it, the score on its own axis — the
    /// closed-form Gaussian law when the span shows no structure in that law and
    /// the score passes the standard-normal adequacy check, one global finite law
    /// when it fails the check, and when the law moves the simplest of the
    /// Gaussian, location-scale and local laws its cross-fitted certificate admits.
    Auto { grid_size: usize },
    /// A declared Gaussian law: the closed-form lowering, refused when the score's
    /// conditional moments move on the span, and warned about with its estimated
    /// excess anchoring loss when the pooled score fails the adequacy screen.
    StandardNormal,
    /// Always anchor on the pooled empirical law of the score, whatever the span
    /// shows.
    GlobalEmpirical { grid_size: usize },
    /// Declare the conditional law a location-scale family on the span: fit
    /// `m(a)`, `v(a)`, and anchor `ζ = (z − m)/√v` on the empirical law of the
    /// standardised residual. The slope then lives on the `ζ` axis.
    ConditionalLocationScale { grid_size: usize },
}

impl LatentMeasureSpec {
    pub fn auto_default() -> Self {
        Self::Auto {
            grid_size: DEFAULT_EMPIRICAL_LATENT_GRID_SIZE,
        }
    }
}

impl Default for LatentMeasureSpec {
    fn default() -> Self {
        Self::auto_default()
    }
}

/// What the conditional-law structure test measured on the marginal-index span
/// (gam#2926): robust Rao score tests of `E[z|a]`, `Var(z|a)` and the third
/// standardised moment against the span's non-constant directions, each at
/// level `AUTO_Z_CONDITIONAL_RAO_ALPHA`.
///
/// A `None` p-value means the test could not be formed — no span was supplied,
/// or the span has no usable direction — which is not evidence of structure.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConditionalLawEvidence {
    pub mean_p_value: Option<f64>,
    pub variance_p_value: Option<f64>,
    pub skewness_p_value: Option<f64>,
    pub alpha: f64,
}

impl ConditionalLawEvidence {
    pub(super) fn fires(p_value: Option<f64>, alpha: f64) -> bool {
        p_value.is_some_and(|p| p < alpha)
    }

    /// The conditional mean or variance of the score moves on the span: a
    /// declared `N(0, 1)` law is then false in context.
    pub fn mean_or_variance_moves(&self) -> bool {
        Self::fires(self.mean_p_value, self.alpha) || Self::fires(self.variance_p_value, self.alpha)
    }

    /// The third standardised moment of the score moves on the span.
    pub fn shape_moves(&self) -> bool {
        Self::fires(self.skewness_p_value, self.alpha)
    }

    /// Any tested moment of the conditional law moves on the span: one pooled
    /// law then misstates the law in context.
    pub fn law_moves(&self) -> bool {
        self.mean_or_variance_moves() || self.shape_moves()
    }

    pub(crate) fn summary(&self) -> String {
        fn p(value: Option<f64>) -> String {
            value.map_or_else(|| "untestable".to_string(), |p| format!("{p:.3e}"))
        }
        format!(
            "p(E[z|a])={} p(Var(z|a))={} p(skew(z|a))={} at level {:.1e}",
            p(self.mean_p_value),
            p(self.variance_p_value),
            p(self.skewness_p_value),
            self.alpha
        )
    }
}

/// The law of the latent score a marginal-slope fit consumed, and how it came
/// to consume it (gam#2926). Persisted with the model beside
/// `latent_measure`, which carries the law itself; this records what the law
/// IS — an estimate, a declaration, or the Gaussian closed form — so a reader
/// of a saved model never has to infer it from the shape of the grid.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "law", rename_all = "kebab-case")]
pub enum LatentLawConsumed {
    /// Default, span without structure, a score the standard-normal adequacy
    /// screen cannot tell from `N(0, 1)`, and a converged closed-form fit whose
    /// excess-KL certificate ([`ClosedFormAnchorResidual`]) keeps the closed form:
    /// the closed-form Gaussian lowering, chosen by that evidence and never by
    /// transforming the score. `evidence` is the span test, `adequacy` every
    /// pooled statistic beside its bound, `residual` the certificate.
    EstimatedGaussianAdequate {
        evidence: ConditionalLawEvidence,
        adequacy: LatentNormalAdequacy,
        /// `None` only between the gate and the family's certificate pass; a
        /// model is never persisted without it.
        residual: Option<ClosedFormAnchorResidual>,
    },
    /// Default, span without structure, and a score that passes the adequacy
    /// screen, but a converged closed-form fit whose excess-KL certificate
    /// ([`ClosedFormAnchorResidual`]) says the estimated law is the more accurate
    /// anchor: the fit is re-solved on that estimated law, warm-started from the
    /// closed form.
    EstimatedGlobalByResidual {
        evidence: ConditionalLawEvidence,
        adequacy: LatentNormalAdequacy,
        residual: ClosedFormAnchorResidual,
    },
    /// Default on a configuration whose kernel evaluates only the closed form, where
    /// no certified choice exists yet: the score's law departs or moves and the
    /// kernel cannot anchor on a finite law, the anchoring residual cannot yet be
    /// evaluated on the configuration, or the estimated law is the more accurate
    /// anchor and nothing can re-solve on it. The closed-form lowering on the score as
    /// given, recorded with what is missing and warned about, never as a certified
    /// closed form.
    GaussianUncertified {
        evidence: ConditionalLawEvidence,
        adequacy: Option<LatentNormalAdequacy>,
        certificate: Option<ClosedFormAnchorResidual>,
        missing: String,
    },
    /// Default, span without structure, and a score that fails the adequacy
    /// check: one finite law estimated from the training score on its own axis.
    EstimatedGlobal { evidence: ConditionalLawEvidence },
    /// Default, span with structure: the arm the moving-law certificate
    /// ([`MovingLawCertificate`]) chose at the converged fit, the simplest of the
    /// Gaussian, location-scale and local laws whose cross-fitted excess anchoring
    /// loss is within one paired standard error of the lowest. `contexts` is the
    /// local arm's context count, whichever arm was chosen.
    EstimatedMovingLaw {
        evidence: ConditionalLawEvidence,
        arm: MovingLawArm,
        contexts: usize,
        /// `None` between the gate and the family's certificate pass, and where no
        /// certificate can be taken, which `uncertified` then names; a model is
        /// never persisted with neither.
        certificate: Option<MovingLawCertificate>,
        /// What no certificate covers. Without one, the anchor is one the
        /// certificate does not evaluate, and `arm` is the arm the default fits
        /// first; beside one, a score still moves in a way no arm follows.
        uncertified: Option<String>,
    },
    /// `latent_measure = "global-empirical"`: the pooled law of the score,
    /// requested whatever the span shows.
    RequestedGlobalEmpirical,
    /// `declared_latent_law`: exactly the caller's finite law.
    DeclaredFiniteLaw { nodes: usize },
    /// `latent_measure = "conditional-location-scale"`: `m(a)`, `v(a)` fitted
    /// on the span and the standardised residual's empirical law.
    /// `calibrated = false` when neither moment moves, so the score reached the
    /// kernel unchanged on the pooled law.
    ConditionalLocationScale {
        calibrated: bool,
        evidence: ConditionalLawEvidence,
    },
    /// `latent_measure = "gaussian"`, `frozen_score`, or the CTN chain: the
    /// closed-form `N(0, 1)` lowering, admitted because the score's conditional
    /// moments do not move on the span. When the pooled score fails the adequacy
    /// screen, `adequacy` is the failing ledger and `residual` the declaration's
    /// estimated excess anchoring loss at the converged fit, both warned about. A
    /// failed screen alone does not refuse the declaration; a loss beyond its
    /// sampling noise does (`declared_gaussian_loss_test`,
    /// [`LatentLawRefusal::DeclaredGaussianAnchoringLoss`], gam#2968), so a
    /// persisted declaration's loss is within it.
    DeclaredGaussian {
        evidence: ConditionalLawEvidence,
        adequacy: Option<LatentNormalAdequacy>,
        /// `None` when the screen passed, or between the gate and the family's
        /// certificate pass, or where the measurement cannot be taken, which
        /// `uncertified` then names; a model whose screen failed is never persisted
        /// with neither.
        residual: Option<ClosedFormAnchorResidual>,
        /// Why the excess anchoring loss of a failing declaration was not measured.
        uncertified: Option<String>,
    },
}

impl LatentLawConsumed {
    /// The stable spelling a report or log names this law by.
    pub fn label(&self) -> &'static str {
        match self {
            Self::EstimatedGaussianAdequate { .. } => "estimated-gaussian-adequate",
            Self::EstimatedGlobalByResidual { .. } => "estimated-global-by-residual",
            Self::GaussianUncertified { .. } => "gaussian-uncertified",
            Self::EstimatedGlobal { .. } => "estimated-global",
            Self::EstimatedMovingLaw { arm, .. } => match arm {
                MovingLawArm::Gaussian => "estimated-gaussian",
                MovingLawArm::PooledEmpirical => "estimated-pooled-empirical",
                MovingLawArm::LocationScaleGaussian => "estimated-location-scale-gaussian",
                MovingLawArm::LocationScaleEmpirical => "estimated-location-scale-empirical",
                MovingLawArm::Local => "estimated-local",
            },
            Self::RequestedGlobalEmpirical => "requested-global-empirical",
            Self::DeclaredFiniteLaw { .. } => "declared-finite-law",
            Self::ConditionalLocationScale { .. } => "conditional-location-scale",
            Self::DeclaredGaussian { .. } => "declared-gaussian",
        }
    }

    /// Why the law is not certified, when the fit recorded a reason: a default whose
    /// anchor the certificate cannot evaluate, or a moving shape no arm follows.
    /// `None` for every certified or declared law, and for a provisional record.
    pub fn uncertified_reason(&self) -> Option<&str> {
        match self {
            Self::GaussianUncertified { missing, .. } => Some(missing),
            Self::EstimatedMovingLaw { uncertified, .. }
            | Self::DeclaredGaussian { uncertified, .. } => uncertified.as_deref(),
            Self::EstimatedGaussianAdequate { .. }
            | Self::EstimatedGlobalByResidual { .. }
            | Self::EstimatedGlobal { .. }
            | Self::RequestedGlobalEmpirical
            | Self::DeclaredFiniteLaw { .. }
            | Self::ConditionalLocationScale { .. } => None,
        }
    }

    /// Refuse a fit whose law carries no certificate where one is due (gam#2926):
    /// a provisional closed form, a failing Gaussian declaration never measured, a
    /// moving law never certified, or a default recorded uncertified. A recorded
    /// reason is named in the refusal, never taken in place of the certificate.
    pub fn require_certified(&self, context: &str) -> Result<(), String> {
        self.require_recorded(context)?;
        match self.uncertified_reason() {
            Some(reason) => Err(format!(
                "{context}: the {} law is not certified: {reason}",
                self.label()
            )),
            None => Ok(()),
        }
    }

    /// Refuse a provisional record, whose certificate was due and never taken and
    /// which states no reason: the gate a saved model passes (gam#2926). A default
    /// the certificate cannot evaluate records why and is saved, uncertified.
    pub(crate) fn require_recorded(&self, context: &str) -> Result<(), String> {
        if let Self::EstimatedGaussianAdequate { residual: None, .. } = self {
            return Err(format!(
                "{context}: the closed form was chosen by the adequacy screen, and its anchoring \
                 residual was never certified at the converged fit"
            ));
        }
        if let Self::DeclaredGaussian {
            adequacy: Some(_),
            residual: None,
            uncertified: None,
            ..
        } = self
        {
            return Err(format!(
                "{context}: the declared Gaussian law failed the adequacy screen, and its excess \
                 anchoring loss was never measured at the converged fit"
            ));
        }
        if let Self::EstimatedMovingLaw {
            certificate: None,
            uncertified: None,
            arm,
            ..
        } = self
        {
            return Err(format!(
                "{context}: the {} law was fitted for a score whose law moves on the span, and \
                 the moving-law certificate was never taken at the converged fit",
                arm.label()
            ));
        }
        Ok(())
    }
}

/// Why a marginal-slope fit refused the latent law it was asked for, or could
/// not reach the default one (gam#2926). Rendered into the fit's error; the
/// variants are what a caller can act on.
#[derive(Clone, Debug, PartialEq)]
pub enum LatentLawRefusal {
    /// A Gaussian law was declared, but the score's conditional mean or
    /// variance moves on the marginal-index span.
    GaussianConditionalMomentsMove {
        context: String,
        evidence: ConditionalLawEvidence,
    },
    /// The requested law needs the empirical anchoring kernel, and this
    /// configuration's kernel is the closed-form Gaussian lowering only.
    EmpiricalKernelUnavailable { context: String, requested: String },
    /// The conditional law moves on the span, so the default law is local by
    /// context, and this caller supplied no context to estimate it on.
    LocalLawContextUnavailable {
        context: String,
        evidence: ConditionalLawEvidence,
    },
    /// `conditional-location-scale` needs the marginal-index span, and none was
    /// available.
    LocationScaleSpanUnavailable { context: String },
    /// The moving-law certificate could not build an arm's law without one fold's
    /// rows at the full-data law's configuration, so it cannot score that arm.
    MovingLawFoldUnfittable {
        context: String,
        fold: usize,
        arm: MovingLawArm,
        reason: String,
    },
    /// A Gaussian law was declared on a score that fails the standard-normal
    /// adequacy screen, and at the converged declared fit the declaration's excess
    /// anchoring loss is beyond its sampling noise (`declared_gaussian_loss_test`,
    /// gam#2968).
    DeclaredGaussianAnchoringLoss {
        context: String,
        certificate: ClosedFormAnchorResidual,
        test: DeclaredGaussianLossTest,
        adequacy: String,
    },
}

impl std::fmt::Display for LatentLawRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::GaussianConditionalMomentsMove { context, evidence } => write!(
                f,
                "{context}: the Gaussian latent law was declared (latent_measure=\"gaussian\", \
                 frozen_score, or the CTN chain), but the score's conditional mean or variance \
                 moves on the marginal-index span ({}), so z | a is not N(0, 1) and the \
                 closed-form lowering would put b(a)·E[z|a] into the marginal index. Refused. \
                 Drop the declaration to anchor on the estimated conditional law (the default), \
                 or supply a score that is conditionally standard normal",
                evidence.summary()
            ),
            Self::EmpiricalKernelUnavailable { context, requested } => write!(
                f,
                "{context}: the latent law requested ({requested}) is a finite law, and this \
                 configuration's row kernel evaluates only the closed-form Gaussian lowering. \
                 Declare latent_measure=\"gaussian\" to fit the Gaussian law (the score must pass \
                 the adequacy check), or remove what confines the kernel to the closed form"
            ),
            Self::LocalLawContextUnavailable { context, evidence } => write!(
                f,
                "{context}: the score's conditional law moves on the marginal-index span ({}), so \
                 the default law is local by context, and no context columns were available to \
                 estimate it on. Declare latent_measure=\"conditional-location-scale\" to anchor \
                 on a location-scale law on the span, or latent_measure=\"global-empirical\" to \
                 anchor on the pooled law (miscalibrated where the law moves)",
                evidence.summary()
            ),
            Self::LocationScaleSpanUnavailable { context } => write!(
                f,
                "{context}: latent_measure=\"conditional-location-scale\" fits m(a) and v(a) on \
                 the marginal-index span, and no span is available here. Use the default latent \
                 measure"
            ),
            Self::MovingLawFoldUnfittable {
                context,
                fold,
                arm,
                reason,
            } => write!(
                f,
                "{context}: the score's conditional law moves on the marginal-index span, and the \
                 moving-law certificate cannot build the {} law without fold {fold}'s rows at the \
                 full-data law's configuration ({reason}), so it cannot choose among the laws. \
                 Declare latent_measure=\"conditional-location-scale\" or \
                 latent_measure=\"global-empirical\"",
                arm.label()
            ),
            Self::DeclaredGaussianAnchoringLoss {
                context,
                certificate,
                test,
                adequacy,
            } => write!(
                f,
                "{context}: the Gaussian latent law was declared (latent_measure=\"gaussian\", \
                 frozen_score, or the CTN chain) on a score that fails the standard-normal \
                 adequacy screen (ledger, x = statistic / bound, x<=1 passed: {adequacy}), and at \
                 the converged declared fit the closed form's estimated excess anchoring loss \
                 is beyond its sampling noise: D-hat = {:.4e}, {} ({}). The declared anchor \
                 misstates the probabilities it anchors. Refused. Drop the declaration to anchor \
                 on the estimated law (the default), or supply a score that is standard normal",
                certificate.excess_kl,
                test.summary(),
                certificate.summary()
            ),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EmpiricalZGrid {
    pub nodes: Vec<f64>,
    pub weights: Vec<f64>,
}

impl EmpiricalZGrid {
    /// Construct a grid whose node/weight invariants (equal length ≥ 2, finite
    /// ascending nodes, finite positive weights, weights summing to 1 within
    /// `empirical_weight_sum_band`) are enforced up-front. Sorted order is part of the input contract
    /// so row kernels can walk its cells in order without a
    /// constructor-side reorder or allocation. Prefer this over building the
    /// struct literally; every code path that goes through `new` satisfies the
    /// same contract that `validate_empirical_z_grid` checks on read.
    pub fn new(nodes: Vec<f64>, weights: Vec<f64>, context: &str) -> Result<Self, String> {
        validate_empirical_z_grid(&nodes, &weights, context)?;
        Ok(Self { nodes, weights })
    }

    /// Iterate over co-indexed `(node, weight)` pairs. Use this instead of
    /// reading `.nodes`/`.weights` separately whenever a loop wants both
    /// arrays in lockstep — eliminates the chance of mismatched indexing.
    #[inline]
    pub fn pairs(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.nodes.iter().copied().zip(self.weights.iter().copied())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
#[derive(Default)]
pub enum LatentMeasureKind {
    #[default]
    StandardNormal,
    GlobalEmpirical {
        grid: EmpiricalZGrid,
    },
    LocalEmpirical {
        feature_cols: Vec<usize>,
        input_scales: Vec<f64>,
        centers: Vec<Vec<f64>>,
        /// One law per centre, then the pooled law.
        grids: Vec<EmpiricalZGrid>,
        top_k: usize,
        /// The kernel width and the pooled law's weight of
        /// `estimated_latent_law::LocalLawResolution`.
        bandwidth: f64,
        floor: f64,
        #[serde(skip)]
        train_row_mixtures: Arc<Vec<Vec<(usize, f64)>>>,
    },
}

impl LatentMeasureKind {

    pub fn validate(&self, context: &str) -> Result<(), String> {
        match self {
            Self::StandardNormal => Ok(()),
            Self::GlobalEmpirical { grid } => {
                validate_empirical_z_grid(&grid.nodes, &grid.weights, context)
            }
            Self::LocalEmpirical {
                feature_cols,
                input_scales,
                centers,
                grids,
                top_k,
                bandwidth,
                floor,
                ..
            } => {
                if feature_cols.is_empty() {
                    return Err(format!(
                        "{context} local empirical latent measure needs feature columns"
                    ));
                }
                if centers.is_empty() {
                    return Err(format!(
                        "{context} local empirical latent measure needs centers"
                    ));
                }
                if grids.len() != centers.len() + 1 {
                    return Err(format!(
                        "{context} local empirical latent measure needs one grid per center and \
                         the pooled grid after them: centers={}, grids={}",
                        centers.len(),
                        grids.len()
                    ));
                }
                if !(floor.is_finite() && *floor > 0.0) {
                    return Err(format!(
                        "{context} local empirical latent measure pooled floor must be finite \
                         and positive, got {floor}"
                    ));
                }
                if *top_k == 0 || *top_k > centers.len() {
                    return Err(format!(
                        "{context} local empirical latent measure top_k must be in 1..={}, got {top_k}",
                        centers.len()
                    ));
                }
                if !(*bandwidth).is_finite() || *bandwidth <= 0.0 {
                    return Err(format!(
                        "{context} local empirical latent measure bandwidth must be finite and positive, got {bandwidth}"
                    ));
                }
                if input_scales.len() != feature_cols.len() {
                    return Err(format!(
                        "{context} local empirical latent measure input scale dimension mismatch: scales={}, features={}",
                        input_scales.len(),
                        feature_cols.len()
                    ));
                }
                for (scale_idx, scale) in input_scales.iter().enumerate() {
                    if !(scale.is_finite() && *scale > 0.0) {
                        return Err(format!(
                            "{context} local empirical latent measure input scale {scale_idx} must be finite and positive, got {scale}"
                        ));
                    }
                }
                for (center_idx, center) in centers.iter().enumerate() {
                    if center.len() != feature_cols.len() {
                        return Err(format!(
                            "{context} local empirical latent center {center_idx} dimension mismatch: got {}, expected {}",
                            center.len(),
                            feature_cols.len()
                        ));
                    }
                    if center.iter().any(|value| !value.is_finite()) {
                        return Err(format!(
                            "{context} local empirical latent center {center_idx} has non-finite coordinates"
                        ));
                    }
                }
                for (grid_idx, grid) in grids.iter().enumerate() {
                    validate_empirical_z_grid(
                        &grid.nodes,
                        &grid.weights,
                        &format!("{context} local empirical grid {grid_idx}"),
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Per-row empirical latent grid, borrowed where possible. This sits in
    /// the innermost per-row loops of every criterion/gradient/Hessian
    /// evaluation, so the global grid MUST come back as a borrow — the old
    /// `grid.clone()` here allocated two `grid_size`-length vectors per row
    /// per evaluation across the whole fit. Only the local-mixture path,
    /// which genuinely synthesizes a new grid per row, returns an owned
    /// value.
    pub(crate) fn empirical_grid_for_training_row(
        &self,
        row: usize,
    ) -> Result<Option<std::borrow::Cow<'_, EmpiricalZGrid>>, String> {
        match self {
            Self::StandardNormal => Ok(None),
            Self::GlobalEmpirical { grid } => Ok(Some(std::borrow::Cow::Borrowed(grid))),
            Self::LocalEmpirical {
                grids,
                train_row_mixtures,
                ..
            } => {
                let mixture = train_row_mixtures.get(row).ok_or_else(|| {
                    format!(
                        "local empirical latent measure is missing training mixture for row {row}"
                    )
                })?;
                Ok(Some(std::borrow::Cow::Owned(combine_empirical_grids(
                    grids, mixture,
                )?)))
            }
        }
    }

    /// The same law with every training row's mixture rebuilt from the scaled
    /// conditioning covariates `conditioning`, one row per training row
    /// (gam#2929).
    ///
    /// A local law's `train_row_mixtures` is `#[serde(skip)]`, and that is not
    /// an omission: a row's mixture is a function of its own covariates and the
    /// saved centres, so the saved law carries the function and the values are
    /// rebuilt wherever the fitted rows are replayed. This is the one rule that
    /// rebuilds them, and it composes each row's weights with
    /// `estimated_latent_law::local_empirical_mixture_for_point` — the same
    /// composer the fit used for its training rows (gam#2926) and prediction
    /// uses for a prediction row — so the law a row was fitted under and the law
    /// it is replayed under are one object.
    ///
    /// A law with no per-row mixtures (the standard-normal closed form, one
    /// global grid) has nothing to rebuild and is returned unchanged, so a
    /// caller does not have to know which kind it holds.
    pub fn with_rebuilt_training_mixtures(
        &self,
        conditioning: ndarray::ArrayView2<'_, f64>,
    ) -> Result<Self, String> {
        let Self::LocalEmpirical {
            feature_cols,
            input_scales,
            centers,
            grids,
            top_k,
            bandwidth,
            floor,
            ..
        } = self
        else {
            return Ok(self.clone());
        };
        let width = centers.first().map_or(0, Vec::len);
        if conditioning.ncols() != width {
            return Err(format!(
                "local empirical latent law conditioning is {} columns wide, but its centres are \
                 {width}-dimensional; a row's mixture reads the centres' own coordinates",
                conditioning.ncols()
            ));
        }
        let resolution = estimated_latent_law::LocalLawResolution {
            bandwidth: *bandwidth,
            floor: *floor,
        };
        let train_row_mixtures = conditioning
            .rows()
            .into_iter()
            .map(|row| {
                let point = row.to_vec();
                estimated_latent_law::local_empirical_mixture_for_point(
                    &point, centers, *top_k, resolution,
                )
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self::LocalEmpirical {
            feature_cols: feature_cols.clone(),
            input_scales: input_scales.clone(),
            centers: centers.clone(),
            grids: grids.clone(),
            top_k: *top_k,
            bandwidth: *bandwidth,
            floor: *floor,
            train_row_mixtures: Arc::new(train_row_mixtures),
        })
    }
}

/// Allocation-free heapsort of parallel empirical node/weight storage.
/// Used by the local-mixture constructor, whose concatenated sorted component
/// grids are not globally ordered. Moving pairs in place avoids the third
/// temporary allocation that a `Vec<(node, weight)>` canonicalization would
/// add to that per-row path.
fn sort_empirical_node_weight_pairs(nodes: &mut [f64], weights: &mut [f64]) {
    assert_eq!(
        nodes.len(),
        weights.len(),
        "empirical grid nodes and weights must remain parallel"
    );
    fn sift_down(nodes: &mut [f64], weights: &mut [f64], mut root: usize, end: usize) {
        loop {
            let mut child = 2 * root + 1;
            if child >= end {
                return;
            }
            if child + 1 < end && nodes[child].total_cmp(&nodes[child + 1]).is_lt() {
                child += 1;
            }
            if !nodes[root].total_cmp(&nodes[child]).is_lt() {
                return;
            }
            nodes.swap(root, child);
            weights.swap(root, child);
            root = child;
        }
    }

    let len = nodes.len();
    for root in (0..len / 2).rev() {
        sift_down(nodes, weights, root, len);
    }
    for end in (1..len).rev() {
        nodes.swap(0, end);
        weights.swap(0, end);
        sift_down(nodes, weights, 0, end);
    }
}

/// The band within which the stored weights of an `n`-node empirical latent
/// measure may miss summing to one.
///
/// A grid's weights are produced by normalizing raw masses,
/// `wᵢ = fl(rᵢ / fl(Σ r_j))`: that is what [`combine_empirical_grids`] does
/// below, and what
/// `empirical_measure_sensitivity::build_empirical_z_grid_with_alpha` does
/// before handing a grid to [`EmpiricalZGrid::new`]. The divisor is an `n`-term
/// sum carrying `γ_{n−1}`, each quotient rounds once, and re-summing the stored
/// weights here costs another `n − 1` additions. With Higham's
/// `γ_a + γ_b + γ_aγ_b ≤ γ_{a+b}` (*ASNA* 2nd ed., Lemma 3.3) the three stages
/// compose to
///
/// ```text
///   |fl(Σ wᵢ) − 1|  ≤  (γ_n + γ_{n−1}) / (1 − γ_{n−1})  ≤  γ_{2n} / (1 − γ_{n−1}),
/// ```
///
/// which is what this returns, and it is infinite once the re-summation's own
/// growth reaches one, where no bound holds. The band moves with the node
/// count, which a fixed allowance does not: a three-node law that misses by
/// `1e-9` is not a probability measure, while a ten-thousand-node one that
/// misses by `1e-12` is exactly what binary64 normalization leaves.
fn empirical_weight_sum_band(nodes: usize) -> f64 {
    let resummation = gam_linalg::roundoff::accumulation_growth(nodes.saturating_sub(1));
    if !(resummation < 1.0) {
        return f64::INFINITY;
    }
    gam_linalg::roundoff::accumulation_growth(nodes.saturating_mul(2)) / (1.0 - resummation)
}

pub(crate) fn validate_empirical_z_grid(
    nodes: &[f64],
    weights: &[f64],
    context: &str,
) -> Result<(), String> {
    if nodes.len() != weights.len() {
        return Err(format!(
            "{context} empirical latent measure node/weight length mismatch: nodes={}, weights={}",
            nodes.len(),
            weights.len()
        ));
    }
    if nodes.len() < 2 {
        return Err(format!(
            "{context} empirical latent measure requires at least two nodes"
        ));
    }
    let mut total = 0.0;
    let mut previous_node = f64::NEG_INFINITY;
    for (idx, (&node, &weight)) in nodes.iter().zip(weights.iter()).enumerate() {
        if !node.is_finite() {
            return Err(format!(
                "{context} empirical latent measure node {idx} is non-finite ({node})"
            ));
        }
        if !(weight.is_finite() && weight > 0.0) {
            return Err(format!(
                "{context} empirical latent measure weight {idx} must be finite and positive, got {weight}"
            ));
        }
        if node < previous_node {
            return Err(format!(
                "{context} empirical latent measure nodes must be sorted ascending, but node {idx} ({node}) is below node {} ({previous_node})",
                idx - 1
            ));
        }
        previous_node = node;
        total += weight;
    }
    let band = empirical_weight_sum_band(nodes.len());
    if !(total.is_finite() && (total - 1.0).abs() <= band) {
        return Err(format!(
            "{context} empirical latent measure weights must sum to 1 within the \
             normalization's rounding band {band:e}, got {total}"
        ));
    }
    Ok(())
}

pub(crate) fn combine_empirical_grids(
    grids: &[EmpiricalZGrid],
    mixture: &[(usize, f64)],
) -> Result<EmpiricalZGrid, String> {
    if mixture.is_empty() {
        return Err("local empirical latent measure row mixture is empty".to_string());
    }
    let mut nodes = Vec::new();
    let mut weights = Vec::new();
    for &(grid_idx, grid_weight) in mixture {
        if !(grid_weight.is_finite() && grid_weight >= 0.0) {
            return Err(format!(
                "local empirical latent mixture weight must be finite and non-negative, got {grid_weight}"
            ));
        }
        let grid = grids.get(grid_idx).ok_or_else(|| {
            format!("local empirical latent mixture references missing grid {grid_idx}")
        })?;
        // A centre whose kernel weight underflowed to zero carries no mass, and
        // neither does a node whose share of it underflows: a product of two
        // positive weights below the smallest subnormal rounds to zero.
        if grid_weight > 0.0 {
            for (node, weight) in grid.pairs() {
                let mass = grid_weight * weight;
                if mass > 0.0 {
                    nodes.push(node);
                    weights.push(mass);
                }
            }
        }
    }
    // Sort once, then coalesce equal nodes by summing their weights: the grids
    // of a mixture share nodes (every context grid and the pooled law are
    // compressions of one score), and the combined law carries each node once.
    sort_empirical_node_weight_pairs(&mut nodes, &mut weights);
    let mut merged = 0usize;
    for idx in 0..nodes.len() {
        if merged > 0 && nodes[idx].total_cmp(&nodes[merged - 1]).is_eq() {
            weights[merged - 1] += weights[idx];
        } else {
            nodes[merged] = nodes[idx];
            weights[merged] = weights[idx];
            merged += 1;
        }
    }
    nodes.truncate(merged);
    weights.truncate(merged);
    let total = weights.iter().copied().sum::<f64>();
    if !(total.is_finite() && total > 0.0) {
        return Err(
            "local empirical latent combined grid has non-positive total weight".to_string(),
        );
    }
    for weight in &mut weights {
        *weight /= total;
    }
    // Normalizing can underflow a node's mass the same way; it carries none.
    let mut kept = 0usize;
    for idx in 0..nodes.len() {
        if weights[idx] > 0.0 {
            nodes[kept] = nodes[idx];
            weights[kept] = weights[idx];
            kept += 1;
        }
    }
    nodes.truncate(kept);
    weights.truncate(kept);
    validate_empirical_z_grid(&nodes, &weights, "local empirical latent combined grid")?;
    Ok(EmpiricalZGrid { nodes, weights })
}

#[cfg(test)]
mod tests;
