//! The moving-law certificate on the survival anchors (gam#2926, gam#2949): which
//! law a default fit anchors on when the conditional law of a score moves on the
//! marginal-index span.
//!
//! An anchor of a fit on `K ≥ 2` scores reads them only through the drive
//! `s·rᵀz`. Each arm, a joint law of the score vector, is therefore one law of the
//! drive per row, and the folds, the row loss and the rule are those of one
//! score ([`crate::bms::moving_law_rule`]). The joint arms, simplest first:
//!
//! 1. the closed form, `N(0, Σ(a))` on the scores as given;
//! 2. the closed form on the calibrated scores `ζ_j = (z_j − m_j(a))/√v_j(a)`, where
//!    some score's mean or variance moves;
//! 3. the finite joint law of the calibrated scores, transported by their `Σ(a)`
//!    ([`JointLatentLawRuntime`]);
//! 4. where the shape of some calibrated score moves on the span, the same nodes at
//!    weights that move with it ([`JointLawShape`]).
//!
//! The arms share one calibration, linear in the marginal formula's terms, so their
//! comparison is silent about a mean or variance those terms do not follow. Such a fit
//! is recorded uncertified, with the scores that still move
//! ([`movement_beyond_the_terms`]).

use super::*;
use super::joint_law_shape::dot;
use crate::bms::moving_law_rule::{
    MovingLawAnchor, MovingLawArm, MovingLawCandidates, MovingLawCertificate, MovingLawError,
    MovingLawFolds, MovingLawRowLaw, location_at, moving_law_row_losses,
};
use crate::bms::estimated_latent_law::{
    build_empirical_law_on_own_axis, conditional_law_evidence, context_indicators,
};
use crate::bms::{
    ConditionalLawEvidence, ConditionalScoreCovariance, EmpiricalZGrid, LatentLawConsumed, LatentLawRefusal,
    LatentMeasureCalibration, LatentMeasureKind, LatentNormalAdequacy,
    LatentZConditionalCalibration, LatentZPolicy,
    empirical_measure_sensitivity::EmpiricalZGridBuild, fit_conditional_latent_calibration,
    latent_z_normal_adequacy,
};
use crate::inference::predict_io::FittedLatentScoreMap;

/// The law a fit consumes: each score's calibration and law, and the record of the
/// choice.
pub(crate) struct LatentLawChoice {
    pub(crate) calibrations: Vec<LatentMeasureCalibration>,
    pub(crate) measures: Vec<LatentMeasureKind>,
    /// [`SurvivalLatentScoreCalibration::primary_build`] of this law.
    pub(crate) primary_build: Option<EmpiricalZGridBuild>,
    pub(crate) consumed: LatentLawConsumed,
}

/// The arms of a fit's certificate.
pub(crate) enum MovingLawArms {
    One(Box<MovingLawCandidates>),
    Joint(Box<JointMovingLawCandidates>),
}

impl MovingLawArms {
    /// The standard units `(m_j, s_j)` a fit on an uncalibrated finite law solves in.
    pub(crate) fn set_standard_units(&mut self, units: &[(f64, f64)]) {
        match self {
            Self::One(candidates) => candidates.set_standard_units(units[0].0, units[0].1),
            Self::Joint(candidates) => candidates.standard_units = units.to_vec(),
        }
    }

    /// Row `row`'s loss under each arm at the converged fit, over its exit and
    /// entry anchors. Both are read at its partner's times, because the row's own
    /// times are an outcome of its score. An entry anchor whose survival is one to
    /// rounding weighs its arms' tails by the row's own vanishing event
    /// probability, so it costs nothing it does not observe.
    pub(crate) fn row_losses(
        &self,
        family: &SurvivalMarginalSlopeFamily,
        block_states: &[ParameterBlockState],
        row: usize,
    ) -> Result<Option<Vec<f64>>, MovingLawError> {
        let candidates = match self {
            Self::One(candidates) => candidates,
            Self::Joint(candidates) => return candidates.row_losses(family, block_states, row),
        };
        let partner = candidates.partner(row);
        let anchors = |law: &MovingLawRowLaw| {
            family.moving_law_certificate_anchors(row, partner, block_states, law)
        };
        let own = anchors(&one_point(candidates.own_score(row)))?;
        let arms = candidates.row_laws(row)?.iter().map(anchors).collect::<Result<Vec<_>, _>>()?;
        moving_law_row_losses(&[0, 1].map(|anchor| MovingLawAnchor {
            arms: arms.iter().map(|arm| arm[anchor]).collect(),
            own: own[anchor],
        }))
    }

    /// Apply the rule to every row's losses, taken at the fitted arm.
    pub(crate) fn certify(
        &self,
        weights: &Array1<f64>,
        losses: &[Option<Vec<f64>>],
    ) -> Result<MovingLawCertificate, MovingLawError> {
        match self {
            Self::One(candidates) => candidates.certify(weights, losses),
            Self::Joint(candidates) => {
                let (arms, screens): (Vec<_>, Vec<_>) = candidates.arms.iter().cloned().unzip();
                MovingLawCertificate::from_row_losses(
                    &arms,
                    &screens,
                    candidates.fitted,
                    &candidates.folds,
                    weights,
                    losses,
                )
            }
        }
    }

    /// The axis `(m_j, s_j)` a fit on `arm` reads each score on, `(z_j − m_j)/s_j`,
    /// or `None` for a score it reads calibrated, on the row-varying `ζ_j`.
    pub(crate) fn score_axes(&self, arm: MovingLawArm) -> Vec<Option<(f64, f64)>> {
        match self {
            Self::One(candidates) => vec![candidates.score_axis(arm)],
            Self::Joint(candidates) => candidates.score_axes(arm),
        }
    }

    /// The law the certificate chose, recorded with it.
    pub(crate) fn choice(
        &self,
        certificate: MovingLawCertificate,
    ) -> Result<LatentLawChoice, MovingLawError> {
        match self {
            Self::One(candidates) => candidates
                .decision_for(certificate.chosen, Some(certificate))
                .map(|decision| LatentLawChoice {
                    calibrations: vec![decision.calibration],
                    measures: vec![decision.kind],
                    primary_build: decision.empirical_build,
                    consumed: decision.consumed,
                }),
            Self::Joint(candidates) => {
                Ok(candidates.choice(certificate.chosen, Some(certificate)))
            }
        }
    }
}

/// The law of a score or drive known to be `at`.
fn one_point(at: f64) -> MovingLawRowLaw {
    MovingLawRowLaw::Finite(EmpiricalZGrid { nodes: vec![at], weights: vec![1.0] })
}

/// The calibrated scores whose mean or variance still differs between groups of rows
/// with like covariates, in words; `None` where none does. The groups are the contexts
/// of one score's local law, and the level is shared by the two moments of every score.
fn movement_beyond_the_terms(
    calibrated: &Array2<f64>,
    weights: &Array1<f64>,
    features: ArrayView2<'_, f64>,
    grid_size: usize,
) -> Result<Option<String>, String> {
    let contexts = match context_indicators(weights, features, grid_size) {
        Ok(contexts) => contexts,
        Err(reason) => {
            return Ok(Some(format!(
                "whether the calibrated scores still move with the covariates was not tested: {reason}"
            )));
        }
    };
    let mut moving = Vec::new();
    for (index, score) in calibrated.columns().into_iter().enumerate() {
        let evidence = conditional_law_evidence(&score.to_owned(), weights, Some(contexts.view()))?;
        let level = evidence.alpha / (2 * calibrated.ncols()) as f64;
        for (moment, p_value) in [("mean", evidence.mean_p_value), ("variance", evidence.variance_p_value)] {
            if let Some(p_value) = p_value.filter(|&p_value| p_value < level) {
                moving.push(format!("the {moment} of score {} (p = {p_value:.1e})", index + 1));
            }
        }
    }
    Ok((!moving.is_empty()).then(|| {
        format!(
            "calibrated linearly in the marginal formula's terms, the scores still move with the \
             covariates: {}; give the marginal formula the terms they follow, such as a smooth",
            moving.join(", ")
        )
    }))
}

/// `Σ̄` of a score vector, and the model of `Σ(a)` where it moves.
type ScoreCovarianceFit = (MarginalSlopeCovariance, Option<ConditionalScoreCovariance>);

/// The joint arms built without one fold's rows. They hold no row's `Σ(a)`: it is
/// formed when the row's loss is taken, because `K × K` numbers for every row, arm
/// and fold outgrow the data they are fitted to.
struct HeldOutJointLaws {
    /// `Σ(a)` of the scores as given; `None` where no score is calibrated, and
    /// [`Self::calibrated`] is that covariance.
    given: Option<ScoreCovarianceFit>,
    /// `Σ(a)` of the calibrated scores.
    calibrated: ScoreCovarianceFit,
    /// The finite joint law of the calibrated scores, with its moving shape where an arm
    /// follows one.
    finite: SurvivalJointLatentLaw,
}

/// The arms of a `K ≥ 2` score vector (gam#2949). Fit-time only; the certificate is
/// what persists.
pub(crate) struct JointMovingLawCandidates {
    evidence: ConditionalLawEvidence,
    /// The arms, simplest first, each with the adequacy screen of its Gaussian
    /// residual: the first score that fails it, or the first score.
    arms: Vec<(MovingLawArm, Option<LatentNormalAdequacy>)>,
    fitted: MovingLawArm,
    /// What every arm leaves unfollowed ([`movement_beyond_the_terms`]).
    unfollowed: Option<String>,
    calibrations: Vec<LatentMeasureCalibration>,
    /// Each calibrated score's own finite law, which the finite arm's fit records.
    grids: Vec<EmpiricalZGrid>,
    standard_units: Vec<(f64, f64)>,
    /// `(m_j, √v_j)` at every row and score, row-major; `(0, 1)` for a score that
    /// is not calibrated.
    location: Vec<(f64, f64)>,
    /// The same under the calibration built without the row's fold.
    fold_location: Vec<(f64, f64)>,
    folds: MovingLawFolds,
    fold_laws: Vec<HeldOutJointLaws>,
    /// The span the calibrations and covariances are read on.
    conditioning: Arc<Array2<f64>>,
}

impl JointMovingLawCandidates {
    /// Build the arms on the full data and on every fold. `scores` are the scores as
    /// given and `calibrated` the scores the gate settled on, under
    /// `calibrations`. `finite` says that the fit starts on the finite joint law,
    /// because some score's residual fails the Gaussian screen.
    pub(crate) fn build(
        scores: &Array2<f64>,
        calibrated: &Array2<f64>,
        calibrations: &[LatentMeasureCalibration],
        finite: bool,
        weights: &Array1<f64>,
        span: &Arc<Array2<f64>>,
        features: ArrayView2<'_, f64>,
        grid_size: usize,
        policy: &LatentZPolicy,
        evidence: ConditionalLawEvidence,
    ) -> Result<Self, MovingLawError> {
        let (n, k) = scores.dim();
        let conditioning = span.view();
        let law = |what: &'static str| move |reason: String| MovingLawError::Law { what, reason };
        let maps: Vec<Option<&LatentZConditionalCalibration>> = calibrations
            .iter()
            .map(|calibration| match calibration {
                LatentMeasureCalibration::None => None,
                LatentMeasureCalibration::ConditionalLocationScale(map) => Some(map),
            })
            .collect();
        let screen = |scores: &Array2<f64>| -> Result<Option<LatentNormalAdequacy>, MovingLawError> {
            let mut screens = scores
                .columns()
                .into_iter()
                .map(|score| latent_z_normal_adequacy(&score.to_owned(), weights, policy))
                .collect::<Result<Vec<_>, _>>()
                .map_err(law("score adequacy screen"))?;
            let failing = screens.iter().position(|screen| !screen.passes()).unwrap_or(0);
            Ok(Some(screens.swap_remove(failing)))
        };
        let mut arms = vec![(MovingLawArm::Gaussian, screen(scores)?)];
        if maps.iter().any(Option::is_some) {
            arms.push((MovingLawArm::LocationScaleGaussian, screen(calibrated)?));
            arms.push((MovingLawArm::LocationScaleEmpirical, None));
        } else {
            arms.push((MovingLawArm::PooledEmpirical, None));
        }
        let [.., (gaussian_arm, _), (finite_arm, _)] = arms[..] else {
            return Err(law("joint arms")("fewer than two arms".to_string()));
        };
        let fitted = if finite { finite_arm } else { gaussian_arm };
        let grids = calibrated
            .columns()
            .into_iter()
            .map(|score| {
                build_empirical_law_on_own_axis(
                    score,
                    weights.view(),
                    grid_size,
                    "moving-law residual latent law",
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(law("residual law"))?;
        let mut shape_moves = false;
        for score in calibrated.columns() {
            shape_moves |= conditional_law_evidence(&score.to_owned(), weights, Some(conditioning))
                .map_err(law("calibrated score's structure test"))?
                .shape_moves();
        }
        if shape_moves {
            arms.push((MovingLawArm::Local, None));
        }
        let unfollowed = movement_beyond_the_terms(calibrated, weights, features, grid_size)
            .map_err(law("calibrated scores' test against the covariates"))?;
        let mut location = vec![(0.0, 1.0); n * k];
        for (col, map) in maps.iter().enumerate() {
            if let Some(map) = map {
                for row in 0..n {
                    location[row * k + col] = location_at(map, conditioning, row);
                }
            }
        }

        let folds = MovingLawFolds::from_data(scores.view(), weights, features)?;
        // A fold's laws, and its own rows' locations on the calibrations made without them.
        let without = |held_out: usize| -> Result<_, MovingLawError> {
            let refused = |arm: MovingLawArm| {
                move |reason: String| {
                    MovingLawError::Refused(LatentLawRefusal::MovingLawFoldUnfittable {
                        context: "survival-marginal-slope".to_string(),
                        fold: held_out,
                        arm,
                        reason,
                    })
                }
            };
            let training = folds.training_weights(held_out, weights);
            let mut calibrated = scores.clone();
            let mut located = Vec::new();
            for (col, full) in maps.iter().enumerate() {
                let Some(full) = full else { continue };
                let raw = scores.column(col).to_owned();
                // The full fit's structure, with no gate: the mean always, the
                // variance exactly when the full fit has one.
                let map = fit_conditional_latent_calibration(
                    &raw,
                    &training,
                    conditioning,
                    !full.log_var_coeffs.is_empty(),
                )
                .map_err(refused(MovingLawArm::LocationScaleGaussian))?;
                let own = (0..n).filter(|&row| folds.fold_of(row) == held_out);
                located.extend(own.map(|row| (row * k + col, location_at(&map, conditioning, row))));
                let score = FittedLatentScoreMap::conditional_only(&map)
                    .calibrate(raw.view(), Some(conditioning))
                    .map_err(refused(MovingLawArm::LocationScaleGaussian))?;
                calibrated.column_mut(col).assign(&score);
            }
            let covariance = |scores: &Array2<f64>, arm: MovingLawArm| {
                fit_score_covariance(scores.view(), training.view(), Some(conditioning))
                    .map_err(refused(arm))
            };
            let given = if maps.iter().any(Option::is_some) {
                Some(covariance(scores, MovingLawArm::Gaussian)?)
            } else {
                None
            };
            let calibrated_covariance = covariance(&calibrated, gaussian_arm)?;
            let finite = build_joint_latent_law(
                calibrated.view(),
                training.view(),
                &calibrated_covariance.0,
                calibrated_covariance.1.as_ref(),
                Some(conditioning),
                &vec![LatentZNormalization { mean: 0.0, sd: 1.0 }; k],
                &vec![LatentMeasureCalibration::None; k],
                DEFAULT_JOINT_LATENT_NODES,
                shape_moves,
            )
            .map_err(refused(finite_arm))?;
            Ok((located, HeldOutJointLaws { given, calibrated: calibrated_covariance, finite }))
        };
        let built =
            (0..folds.count()).into_par_iter().map(without).collect::<Result<Vec<_>, MovingLawError>>()?;
        let mut fold_location = vec![(0.0, 1.0); n * k];
        let mut fold_laws = Vec::with_capacity(built.len());
        for (located, laws) in built {
            for (cell, location) in located {
                fold_location[cell] = location;
            }
            fold_laws.push(laws);
        }
        Ok(Self {
            evidence,
            arms,
            fitted,
            unfollowed,
            calibrations: calibrations.to_vec(),
            grids,
            standard_units: vec![(0.0, 1.0); k],
            location,
            fold_location,
            folds,
            fold_laws,
            conditioning: span.clone(),
        })
    }

    /// The arm the fit starts on.
    pub(crate) fn fitted_arm(&self) -> MovingLawArm {
        self.fitted
    }

    fn score_axes(&self, arm: MovingLawArm) -> Vec<Option<(f64, f64)>> {
        let finite = !matches!(arm, MovingLawArm::Gaussian | MovingLawArm::LocationScaleGaussian);
        self.calibrations
            .iter()
            .zip(&self.standard_units)
            .map(|(calibration, &units)| match calibration {
                LatentMeasureCalibration::ConditionalLocationScale(_)
                    if arm != MovingLawArm::Gaussian =>
                {
                    None
                }
                _ => Some(if finite { units } else { (0.0, 1.0) }),
            })
            .collect()
    }

    /// The law a fit on `arm` anchors on, recorded with `certificate` (`None` for
    /// the provisional fit it is taken at).
    pub(crate) fn choice(
        &self,
        arm: MovingLawArm,
        certificate: Option<MovingLawCertificate>,
    ) -> LatentLawChoice {
        let k = self.grids.len();
        let (calibrations, measures) = match arm {
            MovingLawArm::Gaussian => {
                (vec![LatentMeasureCalibration::None; k], vec![LatentMeasureKind::StandardNormal; k])
            }
            MovingLawArm::LocationScaleGaussian => {
                (self.calibrations.clone(), vec![LatentMeasureKind::StandardNormal; k])
            }
            MovingLawArm::PooledEmpirical
            | MovingLawArm::LocationScaleEmpirical
            | MovingLawArm::Local => (
                self.calibrations.clone(),
                self.grids
                    .iter()
                    .map(|grid| LatentMeasureKind::GlobalEmpirical { grid: grid.clone() })
                    .collect(),
            ),
        };
        LatentLawChoice {
            calibrations,
            measures,
            primary_build: None,
            consumed: LatentLawConsumed::EstimatedMovingLaw {
                evidence: self.evidence.clone(),
                arm,
                contexts: 0,
                uncertified: certificate.is_some().then(|| self.unfollowed.clone()).flatten(),
                certificate,
            },
        }
    }

    /// Each arm's law of the drive `Σ_j c_j x_j` at a scored row, built without the
    /// row's fold, for `x` the scores on the fitted axes. On the scores as given the
    /// drive is `Σ_j (c_j/s_j)·z_j − Σ_j c_j m_j/s_j`.
    fn drive_laws(&self, row: usize, slopes: &[f64]) -> Result<Vec<MovingLawRowLaw>, MovingLawError> {
        let k = slopes.len();
        let cells = row * k..(row + 1) * k;
        let laws = &self.fold_laws[self.folds.fold_of(row)];
        let (mut given, mut given_shift) = (vec![0.0; k], 0.0);
        let (mut calibrated, mut calibrated_shift) = (vec![0.0; k], 0.0);
        let axes = self.score_axes(self.fitted);
        for (j, cell) in cells.enumerate() {
            let (m, s) = axes[j].unwrap_or(self.location[cell]);
            let (fold_m, fold_s) = self.fold_location[cell];
            given[j] = slopes[j] / s;
            given_shift -= given[j] * m;
            calibrated[j] = given[j] * fold_s;
            calibrated_shift += given[j] * (fold_m - m);
        }
        let span = self.conditioning.slice(s![row..=row, ..]);
        let gaussian = |(pooled, model): &ScoreCovarianceFit, slopes: &[f64], mean: f64| -> Result<_, String> {
            let variance = match model {
                Some(model) => model.row_covariances(span)?[0].quadratic_form_unchecked(slopes),
                None => pooled.quadratic_form_unchecked(slopes),
            };
            Ok(MovingLawRowLaw::Gaussian { mean, sd: variance.max(0.0).sqrt() })
        };
        let drives = || -> Result<Vec<_>, String> {
            let mut drives = Vec::with_capacity(self.arms.len());
            if let Some(covariance) = &laws.given {
                drives.push(gaussian(covariance, &given, given_shift)?);
            }
            drives.push(gaussian(&laws.calibrated, &calibrated, calibrated_shift)?);
            let law = laws.finite.runtime(Some(span), 1)?;
            let moving = law.drive_law(0, &calibrated, calibrated_shift)?;
            // The finite arm is the same nodes at their pooled weights.
            let pooled = EmpiricalZGrid { nodes: moving.nodes.clone(), weights: law.weights().to_vec() };
            drives.push(MovingLawRowLaw::Finite(pooled));
            if drives.len() < self.arms.len() {
                drives.push(MovingLawRowLaw::Finite(moving));
            }
            Ok(drives)
        };
        drives().map_err(|reason| MovingLawError::Law { what: "held-out joint law", reason })
    }

    fn row_losses(
        &self,
        family: &SurvivalMarginalSlopeFamily,
        block_states: &[ParameterBlockState],
        row: usize,
    ) -> Result<Option<Vec<f64>>, MovingLawError> {
        let anchors = family.joint_drive_anchors(row, self.folds.partner(row), block_states)?;
        self.anchor_losses(row, &family.z.row(row).to_vec(), &anchors)
    }

    /// The losses at `anchors`, each an intercept `α` and the drive's slopes, of a row
    /// with `scores` on the fitted axes.
    fn anchor_losses(
        &self,
        row: usize,
        scores: &[f64],
        anchors: &[(f64, Vec<f64>)],
    ) -> Result<Option<Vec<f64>>, MovingLawError> {
        let anchors = anchors
            .iter()
            .map(|(alpha, slopes)| {
                // S = E[Φ(−(α + D))] for the drive D.
                let survival = |law: &MovingLawRowLaw| {
                    law.affine_anchor_log_probabilities::<MovingLawError>(-alpha, -1.0)
                };
                Ok(MovingLawAnchor {
                    arms: self
                        .drive_laws(row, slopes)?
                        .iter()
                        .map(survival)
                        .collect::<Result<Vec<_>, _>>()?,
                    own: survival(&one_point(dot(slopes, scores)))?,
                })
            })
            .collect::<Result<Vec<_>, MovingLawError>>()?;
        moving_law_row_losses(&anchors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic standard normals (Box–Muller over splitmix64).
    fn gaussians(n: usize, mut state: u64) -> Vec<f64> {
        let mut unit = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| (-2.0 * unit().ln()).sqrt() * (std::f64::consts::TAU * unit()).cos())
            .collect()
    }

    /// Two scores on a span `(1, x)`, `z_0 = 0.8x + 0.6ε_0` and
    /// `z_1 = 0.5ε_0 + √0.75·ε_1`, with `ε` a Gaussian through `residual` at its row's
    /// `x`: the first score's mean moves. Returns the candidates, the scores on the fitted axes and `x`.
    fn two_scores(
        n: usize,
        residual: impl Fn(f64, f64) -> f64,
        finite: bool,
    ) -> (JointMovingLawCandidates, Array2<f64>, Vec<f64>) {
        let x = gaussians(n, 0x2949_01);
        let draws = |seed| -> Vec<f64> {
            gaussians(n, seed).into_iter().zip(&x).map(|(g, &x)| residual(g, x)).collect()
        };
        let (first, second) = (draws(0x2949_02), draws(0x2949_03));
        let scores = Array2::from_shape_fn((n, 2), |(row, col)| match col {
            0 => 0.8 * x[row] + 0.6 * first[row],
            _ => 0.5 * first[row] + 0.75_f64.sqrt() * second[row],
        });
        let weights = Array1::<f64>::ones(n);
        let span =
            Arc::new(Array2::from_shape_fn((n, 2), |(row, col)| if col == 0 { 1.0 } else { x[row] }));
        let features = span.slice(ndarray::s![.., 1..]).to_owned();
        let raw = scores.column(0).to_owned();
        let map = fit_conditional_latent_calibration(&raw, &weights, span.view(), false)
            .expect("a moving mean");
        let mut fitted = scores.clone();
        fitted.column_mut(0).assign(
            &FittedLatentScoreMap::conditional_only(&map)
                .calibrate(raw.view(), Some(span.view()))
                .expect("calibrated score"),
        );
        let candidates = JointMovingLawCandidates::build(
            &scores,
            &fitted,
            &[
                LatentMeasureCalibration::ConditionalLocationScale(map),
                LatentMeasureCalibration::None,
            ],
            finite,
            &weights,
            &span,
            features.view(),
            crate::bms::DEFAULT_EMPIRICAL_LATENT_GRID_SIZE,
            &LatentZPolicy::frozen_transformation_normal(),
            ConditionalLawEvidence {
                mean_p_value: Some(0.0),
                variance_p_value: None,
                skewness_p_value: None,
                alpha: 0.05,
            },
        )
        .expect("joint arms");
        (candidates, fitted, x)
    }

    /// Every arm's law of the drive is that arm's law of the score vector read along
    /// the slopes. The slopes `c` are on the fitted axes, so on the scores as given
    /// they are `(c_0/0.6, c_1)` with the shift `−c_0·0.8x/0.6`: given `x` the drive is
    /// `c_0ε_0 + c_1(0.5ε_0 + √0.75·ε_1)`, centred, while the uncalibrated arm keeps
    /// the mean `−c_0·0.8x/0.6` it does not divide out.
    #[test]
    fn each_joint_arm_reads_its_law_of_the_scores_along_the_drive_2949() {
        let (candidates, _, x) = two_scores(6000, |g, _| g, false);
        assert_eq!(candidates.fitted_arm(), MovingLawArm::LocationScaleGaussian);
        let slopes = [0.9_f64, -0.4];
        let sd = ((slopes[0] + 0.5 * slopes[1]).powi(2) + 0.75 * slopes[1] * slopes[1]).sqrt();
        let moments = |law: &MovingLawRowLaw| match law {
            MovingLawRowLaw::Gaussian { mean, sd } => (*mean, *sd),
            MovingLawRowLaw::Finite(grid) => {
                let mean: f64 = grid.pairs().map(|(node, weight)| weight * node).sum();
                let var: f64 = grid.pairs().map(|(node, weight)| weight * (node - mean).powi(2)).sum();
                (mean, var.sqrt())
            }
        };
        for row in (0..6000).step_by(500) {
            let laws = candidates.drive_laws(row, &slopes).expect("drive laws");
            assert_eq!(laws.len(), 3);
            let (given_mean, _) = moments(&laws[0]);
            let moved = -slopes[0] * 0.8 * x[row] / 0.6;
            assert!(
                (given_mean - moved).abs() < 0.05 * (1.0 + moved.abs()),
                "row {row}: the uncalibrated arm's mean {given_mean} against {moved}"
            );
            for law in &laws[1..] {
                let (mean, spread) = moments(law);
                assert!(
                    mean.abs() < 0.15 && (spread - sd).abs() < 0.08,
                    "row {row}: a calibrated arm reads N({mean}, {spread}²) against N(0, {sd}²)"
                );
            }
        }
    }

    /// The record of the arm the certificate chooses.
    fn recorded(residual: impl Fn(f64, f64) -> f64, finite: bool) -> Result<LatentLawConsumed, MovingLawError> {
        let n = 6000;
        let (candidates, fitted, x) = two_scores(n, residual, finite);
        let losses = (0..n)
            .map(|row| {
                let anchor = |alpha: f64| (alpha + 0.3 * x[row], vec![1.2, 0.8]);
                candidates.anchor_losses(row, &fitted.row(row).to_vec(), &[anchor(1.0), anchor(2.0)])
            })
            .collect::<Result<Vec<_>, _>>()?;
        let arms = MovingLawArms::Joint(Box::new(candidates));
        let record = arms.choice(arms.certify(&Array1::ones(n), &losses)?)?.consumed;
        record.require_recorded("save").expect("a certified fit is saved");
        Ok(record)
    }

    /// The certified arm.
    fn certified(residual: impl Fn(f64, f64) -> f64, finite: bool) -> Result<MovingLawArm, MovingLawError> {
        let record = recorded(residual, finite)?;
        record.require_certified("use").expect("every joint arm has its certificate");
        match record {
            LatentLawConsumed::EstimatedMovingLaw { arm, .. } => Ok(arm),
            other => panic!("a joint arm is recorded as a moving law; got {other:?}"),
        }
    }

    /// Means that jump at `x = 0` beside a term linear in `x`: every arm misses them, so
    /// the arms' comparison is quiet and the record says which score still moves.
    #[test]
    fn a_mean_the_terms_do_not_follow_is_not_certified_2949() {
        let record = recorded(|g, x| g + 0.5 * x.signum(), false).expect("certificate");
        let reason = record.uncertified_reason().expect("the scores' means still move");
        assert!(reason.contains("the mean of score 1 (") && !reason.contains("variance"), "{reason}");
        let refusal = record.require_certified("use").expect_err("not certified");
        assert!(refusal.contains(reason), "{refusal}");
    }

    /// An exponential residual in standard units.
    fn skewed(g: f64) -> f64 {
        -gam_math::probability::normal_cdf(-g).ln() - 1.0
    }

    /// Where the skewness turns with the sign of `x`, a fit on the pooled finite law is
    /// certified on the law whose weights turn with it.
    #[test]
    fn the_certificate_follows_a_moving_shape_2949() {
        let turning = |g: f64, x: f64| if x > 0.0 { skewed(g) } else { -skewed(g) };
        assert_eq!(certified(turning, true).expect("certificate"), MovingLawArm::Local);
    }

    /// The certificate follows the residual's shape: where the moving mean leaves a
    /// Gaussian residual it keeps the closed form on the calibrated scores, and
    /// where the residual is skewed it chooses the finite joint law. A fit that
    /// started on the closed form over a skewed residual has no certificate: its
    /// own screen rejects the arm it was fitted on.
    #[test]
    fn the_joint_certificate_chooses_the_law_the_scores_follow_2949() {
        for finite in [false, true] {
            assert_eq!(
                certified(|g, _| g, finite).expect("certificate"),
                MovingLawArm::LocationScaleGaussian
            );
        }
        assert_eq!(
            certified(|g, _| skewed(g), true).expect("certificate"),
            MovingLawArm::LocationScaleEmpirical
        );
        let refused = certified(|g, _| skewed(g), false);
        assert!(
            matches!(
                refused,
                Err(MovingLawError::FittedArmInadmissible(MovingLawArm::LocationScaleGaussian))
            ),
            "{refused:?}"
        );
    }
}
