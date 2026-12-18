//! The fitted family of a saved survival marginal-slope model, and its rows for leave-one-out.
//!
//! The nonlinear baseline time-wiggle means `(q0, q1, qd1, g, ...)` is not an
//! affine chart in the fitted coefficients.  Saved ALO therefore works in the
//! raw reported coefficient chart itself.  This module rehydrates the frozen
//! flex runtimes, invokes the same row program and nonlinear pullback as the
//! optimizer, and returns one exact coefficient score/Hessian per row.

use super::*;
use crate::inference::model::{FittedModel, FittedModelPayload};
use crate::survival::construction::{
    SurvivalLikelihoodMode, survival_derivative_guard_for_likelihood,
};
use crate::survival::predict::{MarginalSlopeRows, ScoreRows};
use gam_solve::inference::alo::{AloRowGeometry, AloRowProgram};

pub struct SurvivalMarginalSlopeSavedAloReplay {
    /// A row's likelihood, every raw coefficient of which is its own coordinate.
    pub row: AloRowProgram,
    /// Name and width of each coefficient block.
    pub blocks: Vec<(&'static str, usize)>,
}

/// The law one score's index is anchored on. A local law's mixture at a row is a function of the
/// row's covariates and the saved centres, and is formed from them as for a prediction (gam#2929).
fn law_of_one_score(
    kind: Option<&crate::bms::LatentMeasureKind>,
    conditioning: Option<&Array2<f64>>,
    n: usize,
) -> Result<Option<SurvivalLatentLaw>, String> {
    let Some(kind) = kind else { return Ok(None) };
    if !matches!(kind, crate::bms::LatentMeasureKind::LocalEmpirical { .. }) {
        return SurvivalLatentLaw::from_kind(kind, n);
    }
    let conditioning = conditioning.ok_or(
        "a saved survival marginal-slope model on a local empirical latent law needs that law's \
         conditioning covariates: each row's mixture is rebuilt from them, as prediction rebuilds \
         a prediction row's",
    )?;
    if conditioning.nrows() != n {
        return Err(format!(
            "saved survival marginal-slope local latent-law conditioning has {} rows; the replay \
             has {n}",
            conditioning.nrows(),
        ));
    }
    SurvivalLatentLaw::from_kind(&kind.with_rebuilt_training_mixtures(conditioning.view())?, n)
}

/// The slope of every score on its own coefficients.
fn slope_layout_of_rows(rows: &MarginalSlopeRows) -> Result<SlopeLayout, String> {
    let layout = match rows.slopes.as_slice() {
        [(design, offset)] => {
            SlopeTopology::shared().materialize_identity(design.clone(), offset)?
        }
        slopes => {
            let mut width = 0;
            let mut ranges = Vec::with_capacity(slopes.len());
            let mut offsets = Array2::<f64>::zeros((rows.marginal.nrows(), slopes.len()));
            for ((design, offset), mut column) in slopes.iter().zip(offsets.columns_mut()) {
                ranges.push(width..width + design.ncols());
                width += design.ncols();
                column.assign(offset);
            }
            let designs = slopes.iter().map(|(design, _)| design.clone()).collect();
            let design = DesignMatrix::hstack(designs)
                .map_err(|error| format!("the slopes of a saved survival model: {error}"))?;
            SlopeTopology::per_score(ranges, width)?
                .materialize_identity_with_channel_offsets(design, offsets)?
        }
    };
    match &rows.slope_follow_up {
        None => Ok(layout),
        Some((entry, rate)) => layout.with_follow_up(entry.clone(), rate.clone()),
    }
}

/// The covariance of the scores over all rows of the fit.
pub(crate) fn saved_score_covariance(
    payload: &FittedModelPayload,
) -> Result<MarginalSlopeCovariance, String> {
    match payload.survival_marginal_slope_score_covariance.as_deref() {
        Some([row]) if row.len() == 1 => {
            MarginalSlopeCovariance::diagonal(Array1::from_elem(1, row[0]))
        }
        Some(rows) if rows.iter().all(|row| row.len() == rows.len()) => {
            let covariance = Array2::from_shape_fn((rows.len(), rows.len()), |(i, j)| rows[i][j]);
            MarginalSlopeCovariance::full(covariance)
        }
        _ => {
            Err("a saved survival marginal-slope model has no covariance of its scores".to_string())
        }
    }
}

/// The family of the saved fit of a model on its rebuilt rows, and its blocks at the fitted
/// coefficients.
pub(super) fn saved_family_of_model(
    model: &FittedModel,
    rows: &MarginalSlopeRows,
    entry_at_origin: &Array1<bool>,
    event: &Array1<f64>,
    prior_weights: &Array1<f64>,
) -> Result<(SurvivalMarginalSlopeFamily, Vec<ParameterBlockState>), String> {
    let payload = model.payload();
    let fit = model.unified().ok_or("a saved survival marginal-slope model has no fit")?;
    // It has the number of blocks the model needs, and those of the deviations have their widths.
    let runtime = model.saved_prediction_runtime().map_err(|error| error.to_string())?;
    let n = rows.marginal.nrows();
    let (scores, latent_law, score_covariance) = match &rows.scores {
        // The fitted coefficients are defined on the calibrated latent axis (gam#2768). The fit
        // regressed the score on the marginal design.
        ScoreRows::One { score, local_law_conditioning } => {
            let score = model
                .fitted_latent_score(score, &rows.marginal, "saved survival marginal-slope model")
                .map_err(|error| error.to_string())?;
            let kind = payload.latent_measure.as_ref();
            let law = law_of_one_score(kind, local_law_conditioning.as_ref(), n)?;
            (score.insert_axis(Axis(1)), law, saved_score_covariance(payload)?.into())
        }
        ScoreRows::Joint { scores, law: JointLawAtRows::Normal(covariance) } => {
            (scores.clone(), None, covariance.clone())
        }
        ScoreRows::Joint { scores, law: JointLawAtRows::Finite(law) } => {
            let kind = payload.latent_measure.clone();
            let kind = kind.unwrap_or(crate::bms::LatentMeasureKind::StandardNormal);
            let law = SurvivalLatentLaw::from_joint(kind, (**law).clone());
            (scores.clone(), Some(law), saved_score_covariance(payload)?.into())
        }
    };
    if n == 0 || [event.len(), prior_weights.len(), scores.nrows()] != [n; 3] {
        return Err(format!(
            "a saved survival marginal-slope model on {n} rows got {} events, {} prior weights \
             and {} scores",
            event.len(),
            prior_weights.len(),
            scores.nrows(),
        ));
    }
    for (row, score) in scores.rows().into_iter().enumerate() {
        let (event, weight) = (event[row], prior_weights[row]);
        if (event != 0.0 && event != 1.0)
            || !(weight.is_finite() && weight >= 0.0)
            || score.iter().any(|z| !z.is_finite())
        {
            return Err(format!(
                "saved survival marginal-slope invalid event/weight/z at row {row}: \
                 event={event}, weight={weight}, z={score}"
            ));
        }
    }
    let gaussian_frailty_sd = payload
        .family_state
        .frailty()
        .ok_or("a saved survival marginal-slope model has no fitted frailty state")?
        .fixed_gaussian_shift_sd()?;
    let (time_wiggle_knots, time_wiggle_degree, time_wiggle_ncols) =
        match runtime.baseline_time_wiggle {
            None => (None, None, 0),
            Some(wiggle) => {
                let knots = Array1::from_vec(wiggle.knots);
                let columns = time_wiggle_basis_ncols(&knots, wiggle.degree)?;
                if columns != wiggle.beta.len() {
                    return Err(format!(
                        "the time wiggle of a saved survival marginal-slope model has {columns} \
                         columns and {} coefficients",
                        wiggle.beta.len(),
                    ));
                }
                (Some(knots), Some(wiggle.degree), columns)
            }
        };
    let slope_layout = slope_layout_of_rows(rows)?;
    slope_layout.validate_for(scores.ncols())?;
    let slope_offset = match rows.slopes.as_slice() {
        [(_, offset)] => offset.clone(),
        // The rows of several scores read their slopes from the coefficients.
        _ => Array1::zeros(n),
    };
    let indices = [
        (&rows.time.exit, &rows.time.exit_offset),
        (&rows.marginal, &rows.marginal_offset),
        (slope_layout.coefficient_design(), &slope_offset),
    ];
    let mut block_states = Vec::with_capacity(fit.blocks.len());
    for (at, block) in fit.blocks.iter().enumerate() {
        let eta = match indices.get(at) {
            Some((design, _)) if design.ncols() != block.beta.len() => {
                return Err(format!(
                    "block {at} of a saved survival marginal-slope model has {} coefficients for \
                     {} columns",
                    block.beta.len(),
                    design.ncols(),
                ));
            }
            Some((design, offset)) => design.dot(&block.beta) + *offset,
            // A row reads the coefficients of a deviation themselves; its eta is only a shape.
            None => Array1::zeros(n),
        };
        block_states.push(ParameterBlockState { beta: block.beta.clone(), eta });
    }
    let width: usize = block_states.iter().map(|state| state.beta.len()).sum();
    if width != fit.beta.len() {
        return Err(format!(
            "the blocks of a saved survival marginal-slope model hold {width} coefficients, its \
             fit {}",
            fit.beta.len(),
        ));
    }
    let family = SurvivalMarginalSlopeFamily {
        jeffreys_armed: false,
        latent_law: latent_law.map(Arc::new),
        n,
        event: Arc::new(event.clone()),
        weights: Arc::new(prior_weights.clone()),
        z: Arc::new(scores),
        score_covariance,
        gaussian_frailty_sd,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: survival_derivative_guard_for_likelihood(
            SurvivalLikelihoodMode::MarginalSlope,
        ),
        design_entry: rows.time.entry.clone(),
        design_exit: rows.time.exit.clone(),
        design_derivative_exit: rows.time.exit_rate.clone(),
        offset_entry: Arc::new(rows.time.entry_offset.clone()),
        offset_exit: Arc::new(rows.time.exit_offset.clone()),
        derivative_offset_exit: Arc::new(rows.time.exit_rate_offset.clone()),
        // A row entering at the time origin has no entry survival factor in the fit
        // (gnomon#2336), and has none here.
        entry_at_origin: Arc::new(entry_at_origin.clone()),
        marginal_design: rows.marginal.clone(),
        slope_layout,
        score_warp: runtime.score_warp,
        link_dev: runtime.link_deviation,
        time_linear_constraints: None,
        time_wiggle_knots,
        time_wiggle_degree,
        time_wiggle_ncols,
        intercept_warm_starts: None,
    };
    Ok((family, block_states))
}

/// The fitted row program of a saved model and its full raw-coefficient geometry.
pub fn replay_saved_survival_marginal_slope_alo(
    model: &FittedModel,
    rows: &MarginalSlopeRows,
    entry_at_origin: &Array1<bool>,
    event: &Array1<f64>,
    prior_weights: &Array1<f64>,
) -> Result<SurvivalMarginalSlopeSavedAloReplay, String> {
    let (family, block_states) =
        saved_family_of_model(model, rows, entry_at_origin, event, prior_weights)?;
    Ok(row_program(family, block_states))
}

pub(super) fn row_program(
    family: SurvivalMarginalSlopeFamily,
    block_states: Vec<ParameterBlockState>,
) -> SurvivalMarginalSlopeSavedAloReplay {
    let coordinate_values =
        Array1::from_iter(block_states.iter().flat_map(|state| state.beta.iter().copied()));
    let width = coordinate_values.len();
    let blocks = ["time", "marginal", "slope"]
        .into_iter()
        .chain(family.score_warp.is_some().then_some("score-warp"))
        .chain(family.link_dev.is_some().then_some("link-deviation"))
        .zip(block_states.iter().map(|state| state.beta.len()))
        .collect();
    let row = move |row: usize| -> Result<AloRowGeometry, String> {
        let (nll_score, observed_hessian) = if family.weights[row] == 0.0 {
            (Array1::zeros(width), Array2::zeros((width, width)))
        } else {
            family.row_score_hessian(row, &block_states)?
        };
        Ok(AloRowGeometry {
            nll_score,
            observed_hessian,
            coordinate_values: coordinate_values.clone(),
        })
    };
    SurvivalMarginalSlopeSavedAloReplay { row: Box::new(row), blocks }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::survival::marginal_slope::test_support::rigid_family;
    use gam_math::probability::{normal_cdf, normal_pdf};
    use ndarray::array;

    #[test]
    fn rigid_saved_replay_matches_independent_probit_survival_oracle() {
        let q0 = -0.35_f64;
        let q1 = 0.55_f64;
        let qd = 0.8_f64;
        let weight = 1.4_f64;
        let event = 1.0_f64;
        let n = 3;
        // The entry, the exit and the rate of the time index each have a column of their own.
        let own = |at: usize| {
            DesignMatrix::from(Array2::from_shape_fn((n, 3), |(_, column)| {
                f64::from(u8::from(column == at))
            }))
        };
        let scores = array![-1.5_f64.sqrt(), 0.0, 1.5_f64.sqrt()];
        let family = SurvivalMarginalSlopeFamily {
            event: Arc::new(Array1::from_elem(n, event)),
            weights: Arc::new(Array1::from_elem(n, weight)),
            z: Arc::new(scores.insert_axis(Axis(1))),
            design_entry: own(0),
            design_exit: own(1),
            design_derivative_exit: own(2),
            derivative_offset_exit: Arc::new(Array1::zeros(n)),
            marginal_design: DesignMatrix::from(Array2::zeros((n, 1))),
            slope_layout: DesignMatrix::from(Array2::ones((n, 1))).into(),
            ..rigid_family(n)
        };
        let block_states = [(array![q0, q1, qd], q1), (array![0.0], 0.0), (array![0.0], 0.0)]
            .map(|(beta, eta)| ParameterBlockState { beta, eta: Array1::from_elem(n, eta) });
        let replay = row_program(family, block_states.to_vec());
        let row = (replay.row)(1).expect("row 1");
        let mills0 = normal_pdf(-q0) / normal_cdf(-q0);
        let mills1 = normal_pdf(-q1) / normal_cdf(-q1);
        let score0 = -weight * mills0;
        let score1 = weight * ((1.0 - event) * mills1 + event * q1);
        let score_d = -weight * event / qd;
        let h00 = weight * mills0 * (q0 - mills0);
        let h11 = weight * ((1.0 - event) * mills1 * (mills1 - q1) + event);
        let hdd = weight * event / (qd * qd);
        let expected_gg = score0 * q0 + score1 * q1 + score_d * qd;
        for (index, expected) in [score0, score1, score_d, 0.0, 0.0].into_iter().enumerate() {
            assert!((row.nll_score[index] - expected).abs() < 2.0e-12);
        }
        for (index, expected) in [(0, h00), (1, h11), (2, hdd), (4, expected_gg)] {
            assert!((row.observed_hessian[[index, index]] - expected).abs() < 3.0e-12);
        }
        assert!(
            (row.observed_hessian[[0, 0]] - row.nll_score[0].powi(2)).abs() > 1.0e-3,
            "observed W and score-outer-product C are distinct authorities"
        );
    }
}
