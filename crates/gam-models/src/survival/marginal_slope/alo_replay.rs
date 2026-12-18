//! The fitted family of a saved survival marginal-slope model, and its rows for leave-one-out.
//!
//! The nonlinear baseline time-wiggle means `(q0, q1, qd1, g, ...)` is not an
//! affine chart in the fitted coefficients.  Saved ALO therefore works in the
//! raw reported coefficient chart itself.  This module rehydrates the frozen
//! flex runtimes, invokes the same row program and nonlinear pullback as the
//! optimizer, and returns one exact coefficient score/Hessian per row.

use super::*;
use crate::inference::model::FittedModel;
use crate::survival::construction::{
    SurvivalLikelihoodMode, survival_derivative_guard_for_likelihood,
};
use crate::survival::predict::MarginalSlopeRows;
use gam_solve::inference::alo::{AloRowGeometry, AloRowProgram};

pub(super) struct SurvivalMarginalSlopeSavedRows<'a> {
    pub design_entry: &'a DesignMatrix,
    pub design_exit: &'a DesignMatrix,
    pub design_derivative_exit: &'a DesignMatrix,
    pub offset_entry: &'a Array1<f64>,
    pub offset_exit: &'a Array1<f64>,
    pub derivative_offset_exit: &'a Array1<f64>,
    /// Rows entering at the time origin, whose likelihood carries no entry
    /// survival factor (gnomon#2336). The replay must use the fit's mask or it
    /// replays a different likelihood.
    pub entry_at_origin: &'a Array1<bool>,
    pub marginal_design: &'a DesignMatrix,
    pub marginal_offset: &'a Array1<f64>,
    pub slope_design: &'a DesignMatrix,
    /// The other two follow-up channels of a slope that varies along follow-up
    /// (gam#2765, gam#2767): the same coefficients read against the time margin
    /// at the row's ENTRY time, and against the exit-time derivative of that
    /// margin. `None` is the time-constant slope, where `g₀ = g₁` and `ġ₁ = 0`
    /// identically.
    ///
    /// Passing `None` for a fit that HAS a margin does not merely lose
    /// precision — it replays a different model, so the caller must supply these
    /// whenever the saved model carries a slope time basis.
    pub slope_follow_up: Option<(&'a DesignMatrix, &'a DesignMatrix)>,
    pub slope_offset: &'a Array1<f64>,
    pub latent_z: &'a Array1<f64>,
    pub event: &'a Array1<f64>,
    pub prior_weights: &'a Array1<f64>,
    pub score_variance: f64,
    pub derivative_guard: f64,
    pub time_wiggle_knots: Option<&'a Array1<f64>>,
    pub time_wiggle_degree: Option<usize>,
    pub time_wiggle_ncols: usize,
    pub time_beta: &'a Array1<f64>,
    pub marginal_beta: &'a Array1<f64>,
    pub slope_beta: &'a Array1<f64>,
    pub score_warp_beta: Option<&'a Array1<f64>>,
    pub link_deviation_beta: Option<&'a Array1<f64>>,
    pub score_warp_runtime: Option<&'a DeviationRuntime>,
    pub link_deviation_runtime: Option<&'a DeviationRuntime>,
    pub gaussian_frailty_sd: Option<f64>,
    /// The latent measure the saved fit integrated against (gam#2923). A
    /// declared empirical law is replayed by the anchored frame, exactly as the
    /// fit ran it; `None` or `StandardNormal` is the Gaussian closed form.
    pub latent_measure: Option<&'a crate::bms::LatentMeasureKind>,
    /// The scaled conditioning covariates a LOCAL latent law reads, one row per
    /// replayed row, in the law's own feature order (gam#2929).
    ///
    /// A saved local law carries its centres, grids, bandwidth and mixture rule
    /// but not its training rows' mixtures, which are a function of exactly
    /// these covariates
    /// ([`crate::bms::LatentMeasureKind::with_rebuilt_training_mixtures`]), so
    /// the replay rebuilds them here the way prediction rebuilds a prediction
    /// row's. `None` for every other law; a local law without them names no
    /// per-row grid and is refused rather than replayed on the pooled one.
    pub local_law_conditioning: Option<&'a Array2<f64>>,
}

pub struct SurvivalMarginalSlopeSavedAloReplay {
    /// A row's likelihood, every raw coefficient of which is its own coordinate.
    pub row: AloRowProgram,
    /// Name and width of each coefficient block.
    pub blocks: Vec<(&'static str, usize)>,
}

fn validate_replay_input(
    input: &SurvivalMarginalSlopeSavedRows<'_>,
) -> Result<(), String> {
    let n = input.event.len();
    if n == 0
        || input.prior_weights.len() != n
        || input.latent_z.len() != n
        || input.offset_entry.len() != n
        || input.offset_exit.len() != n
        || input.derivative_offset_exit.len() != n
        || input.marginal_offset.len() != n
        || input.slope_offset.len() != n
        || input.design_entry.nrows() != n
        || input.design_exit.nrows() != n
        || input.design_derivative_exit.nrows() != n
        || input.marginal_design.nrows() != n
        || input.slope_design.nrows() != n
    {
        return Err("saved survival marginal-slope row channels are not aligned".to_string());
    }
    for (label, design, beta) in [
        ("entry time", input.design_entry, input.time_beta),
        ("exit time", input.design_exit, input.time_beta),
        (
            "derivative time",
            input.design_derivative_exit,
            input.time_beta,
        ),
        ("marginal", input.marginal_design, input.marginal_beta),
        ("slope", input.slope_design, input.slope_beta),
    ] {
        if design.ncols() != beta.len() {
            return Err(format!(
                "saved survival marginal-slope {label} design/beta mismatch: {}/{}",
                design.ncols(),
                beta.len(),
            ));
        }
    }
    if !input.derivative_guard.is_finite() || input.derivative_guard <= 0.0 {
        return Err(format!(
            "saved survival marginal-slope derivative guard must be positive and finite, got {}",
            input.derivative_guard,
        ));
    }
    if !input.score_variance.is_finite() || input.score_variance < 0.0 {
        return Err(format!(
            "saved survival marginal-slope score variance must be finite and non-negative, got {}",
            input.score_variance,
        ));
    }
    for (row, ((event, weight), z)) in input
        .event
        .iter()
        .zip(input.prior_weights)
        .zip(input.latent_z)
        .enumerate()
    {
        if (*event != 0.0 && *event != 1.0)
            || !weight.is_finite()
            || *weight < 0.0
            || !z.is_finite()
        {
            return Err(format!(
                "saved survival marginal-slope invalid event/weight/z at row {row}: event={event}, weight={weight}, z={z}"
            ));
        }
    }
    let expected_time_wiggle = match (
        input.time_wiggle_knots,
        input.time_wiggle_degree,
        input.time_wiggle_ncols,
    ) {
        (None, None, 0) => 0,
        (Some(knots), Some(degree), ncols) if ncols > 0 => {
            let expected = time_wiggle_basis_ncols(knots, degree)?;
            if expected != ncols {
                return Err(format!(
                    "saved survival marginal-slope timewiggle basis has {expected} columns; fitted tail has {ncols}"
                ));
            }
            ncols
        }
        _ => {
            return Err(
                "saved survival marginal-slope has incomplete timewiggle authority".to_string(),
            );
        }
    };
    if expected_time_wiggle > input.time_beta.len() {
        return Err(
            "saved survival marginal-slope timewiggle tail exceeds time beta".to_string(),
        );
    }
    for (label, runtime, beta) in [
        (
            "score-warp",
            input.score_warp_runtime,
            input.score_warp_beta,
        ),
        (
            "link-deviation",
            input.link_deviation_runtime,
            input.link_deviation_beta,
        ),
    ] {
        match (runtime, beta) {
            (None, None) => {}
            (Some(runtime), Some(beta)) if runtime.basis_dim() == beta.len() => {}
            (Some(runtime), Some(beta)) => {
                return Err(format!(
                    "saved survival marginal-slope {label} runtime width is {}; beta has {} entries",
                    runtime.basis_dim(),
                    beta.len(),
                ));
            }
            _ => {
                return Err(format!(
                    "saved survival marginal-slope {label} runtime and coefficient block must be present together"
                ));
            }
        }
    }
    Ok(())
}

/// The family of the saved fit of a model with one score, on its rebuilt rows, and its blocks at
/// the fitted coefficients.
pub(super) fn saved_family_of_model(
    model: &FittedModel,
    rows: &MarginalSlopeRows,
    entry_at_origin: &Array1<bool>,
    event: &Array1<f64>,
    prior_weights: &Array1<f64>,
) -> Result<(SurvivalMarginalSlopeFamily, Vec<ParameterBlockState>), String> {
    let payload = model.payload();
    let fit = model.unified().ok_or("a saved survival marginal-slope model has no fit")?;
    let runtime = model.saved_prediction_runtime().map_err(|error| error.to_string())?;
    let expected_blocks = 3
        + usize::from(runtime.score_warp.is_some())
        + usize::from(runtime.link_deviation.is_some());
    if fit.blocks.len() != expected_blocks {
        return Err(format!(
            "a saved survival marginal-slope model has {expected_blocks} coefficient blocks, its \
             fit {}",
            fit.blocks.len(),
        ));
    }
    let beta = |block: usize| &fit.blocks[block].beta;
    // The fitted coefficients are defined on the calibrated latent axis (gam#2768). The fit
    // regressed the score on the marginal design.
    let latent_z = model
        .fitted_latent_score(&rows.score, &rows.marginal, "saved survival marginal-slope model")
        .map_err(|error| error.to_string())?;
    let score_variance = match payload.survival_marginal_slope_score_covariance.as_deref() {
        Some([row]) if row.len() == 1 => row[0],
        _ => {
            return Err(
                "a saved survival marginal-slope model has no variance of its one score".to_string(),
            );
        }
    };
    let gaussian_frailty_sd = payload
        .family_state
        .frailty()
        .ok_or("a saved survival marginal-slope model has no fitted frailty state")?
        .fixed_gaussian_shift_sd()?;
    let time_wiggle_knots = payload.baseline_timewiggle_knots.clone().map(Array1::from_vec);
    let (family, block_states) = saved_family_at_fit(SurvivalMarginalSlopeSavedRows {
        design_entry: &rows.time.entry,
        design_exit: &rows.time.exit,
        design_derivative_exit: &rows.time.exit_rate,
        offset_entry: &rows.time.entry_offset,
        offset_exit: &rows.time.exit_offset,
        derivative_offset_exit: &rows.time.exit_rate_offset,
        entry_at_origin,
        marginal_design: &rows.marginal,
        marginal_offset: &rows.marginal_offset,
        slope_design: &rows.slope,
        slope_follow_up: rows.slope_follow_up.as_ref().map(|(entry, rate)| (entry, rate)),
        slope_offset: &rows.slope_offset,
        latent_z: &latent_z,
        event,
        prior_weights,
        score_variance,
        derivative_guard: survival_derivative_guard_for_likelihood(
            SurvivalLikelihoodMode::MarginalSlope,
        ),
        time_wiggle_knots: time_wiggle_knots.as_ref(),
        time_wiggle_degree: payload.baseline_timewiggle_degree,
        time_wiggle_ncols: payload.beta_baseline_timewiggle.as_ref().map_or(0, Vec::len),
        time_beta: beta(0),
        marginal_beta: beta(1),
        slope_beta: beta(2),
        score_warp_beta: runtime.score_warp.as_ref().map(|_| beta(3)),
        link_deviation_beta: runtime.link_deviation.as_ref().map(|_| beta(expected_blocks - 1)),
        score_warp_runtime: runtime.score_warp.as_ref(),
        link_deviation_runtime: runtime.link_deviation.as_ref(),
        gaussian_frailty_sd,
        latent_measure: payload.latent_measure.as_ref(),
        local_law_conditioning: rows.local_law_conditioning.as_ref(),
    })?;
    let width: usize = block_states.iter().map(|state| state.beta.len()).sum();
    if width != fit.beta.len() {
        return Err(format!(
            "the blocks of a saved survival marginal-slope model hold {width} coefficients, its \
             fit {}",
            fit.beta.len(),
        ));
    }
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
    row_program(family, block_states)
}

/// The likelihood the fit used on these rows, and its blocks at the saved coefficients.
fn saved_family_at_fit(
    input: SurvivalMarginalSlopeSavedRows<'_>,
) -> Result<(SurvivalMarginalSlopeFamily, Vec<ParameterBlockState>), String> {
    validate_replay_input(&input)?;
    let n = input.event.len();
    let score_warp = input.score_warp_runtime.cloned();
    let link_dev = input.link_deviation_runtime.cloned();

    let z_matrix = input.latent_z.clone().insert_axis(Axis(1));
    let score_covariance =
        MarginalSlopeCovariance::diagonal(Array1::from_vec(vec![input.score_variance]))?;
    let slope_layout = {
        let shared = SlopeTopology::shared()
            .materialize_identity(input.slope_design.clone(), input.slope_offset)?;
        match input.slope_follow_up {
            None => shared,
            Some((entry, derivative_exit)) => {
                shared.with_follow_up(entry.clone(), derivative_exit.clone())?
            }
        }
    };
    // gam#2923: the coefficients of a fit on a declared latent law are defined
    // against that law's anchor, so the replay runs the same anchored frame.
    // gam#2929: a local law's per-row mixtures are a function of the row's own
    // conditioning covariates and the saved centres, so the replay rebuilds
    // them from the covariates rather than reading persisted values — the same
    // rule, and the same composer, prediction replays a prediction row with.
    let latent_law = match input.latent_measure {
        None | Some(crate::bms::LatentMeasureKind::StandardNormal) => None,
        Some(kind @ crate::bms::LatentMeasureKind::GlobalEmpirical { .. }) => {
            SurvivalLatentLaw::from_kind(kind, n)?.map(Arc::new)
        }
        Some(kind @ crate::bms::LatentMeasureKind::LocalEmpirical { .. }) => {
            let conditioning = input.local_law_conditioning.ok_or_else(|| {
                "a saved survival marginal-slope model on a local empirical latent law needs that \
                 law's conditioning covariates: each row's mixture is rebuilt from them, as \
                 prediction rebuilds a prediction row's"
                    .to_string()
            })?;
            if conditioning.nrows() != n {
                return Err(format!(
                    "saved survival marginal-slope local latent-law conditioning has {} rows; \
                     the replay has {n}",
                    conditioning.nrows(),
                ));
            }
            let rebuilt = kind.with_rebuilt_training_mixtures(conditioning.view())?;
            SurvivalLatentLaw::from_kind(&rebuilt, n)?.map(Arc::new)
        }
    };
    let family = SurvivalMarginalSlopeFamily {
        jeffreys_armed: false,
        latent_law,
        n,
        event: Arc::new(input.event.clone()),
        weights: Arc::new(input.prior_weights.clone()),
        z: Arc::new(z_matrix),
        score_covariance: score_covariance.into(),
        gaussian_frailty_sd: input.gaussian_frailty_sd,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: input.derivative_guard,
        design_entry: input.design_entry.clone(),
        design_exit: input.design_exit.clone(),
        design_derivative_exit: input.design_derivative_exit.clone(),
        offset_entry: Arc::new(input.offset_entry.clone()),
        offset_exit: Arc::new(input.offset_exit.clone()),
        derivative_offset_exit: Arc::new(input.derivative_offset_exit.clone()),
        entry_at_origin: Arc::new(input.entry_at_origin.clone()),
        marginal_design: input.marginal_design.clone(),
        slope_layout,
        score_warp,
        link_dev,
        time_linear_constraints: None,
        time_wiggle_knots: input.time_wiggle_knots.cloned(),
        time_wiggle_degree: input.time_wiggle_degree,
        time_wiggle_ncols: input.time_wiggle_ncols,
        intercept_warm_starts: None,
    };
    let mut block_states = vec![
        ParameterBlockState {
            beta: input.time_beta.clone(),
            eta: input.design_exit.dot(input.time_beta) + input.offset_exit,
        },
        ParameterBlockState {
            beta: input.marginal_beta.clone(),
            eta: input.marginal_design.dot(input.marginal_beta) + input.marginal_offset,
        },
        ParameterBlockState {
            beta: input.slope_beta.clone(),
            eta: input.slope_design.dot(input.slope_beta) + input.slope_offset,
        },
    ];
    for beta in [input.score_warp_beta, input.link_deviation_beta]
        .into_iter()
        .flatten()
    {
        block_states.push(ParameterBlockState {
            beta: beta.clone(),
            eta: Array1::zeros(n),
        });
    }

    Ok((family, block_states))
}

fn row_program(
    family: SurvivalMarginalSlopeFamily,
    block_states: Vec<ParameterBlockState>,
) -> Result<SurvivalMarginalSlopeSavedAloReplay, String> {
    let slices = block_slices(&family, &block_states);
    let coordinate_values = Array1::from_iter(
        block_states
            .iter()
            .flat_map(|state| state.beta.iter().copied()),
    );
    if coordinate_values.len() != slices.total {
        return Err(format!(
            "saved survival marginal-slope raw coefficient layout has {} entries; family row layout has {}",
            coordinate_values.len(),
            slices.total,
        ));
    }
    let blocks = ["time", "marginal", "slope"]
        .into_iter()
        .chain(family.score_warp.is_some().then_some("score-warp"))
        .chain(family.link_dev.is_some().then_some("link-deviation"))
        .zip(block_states.iter().map(|state| state.beta.len()))
        .collect();
    let row = move |row: usize| -> Result<AloRowGeometry, String> {
        let (nll_score, observed_hessian) = if family.weights[row] == 0.0 {
            (Array1::zeros(slices.total), Array2::zeros((slices.total, slices.total)))
        } else {
            family.row_composition(&block_states)?.row_score_hessian(row)?
        };
        Ok(AloRowGeometry {
            nll_score,
            observed_hessian,
            coordinate_values: coordinate_values.clone(),
        })
    };
    Ok(SurvivalMarginalSlopeSavedAloReplay {
        row: Box::new(row),
        blocks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_linalg::matrix::DenseDesignMatrix;
    use gam_math::probability::{normal_cdf, normal_pdf};

    fn dense(values: Array2<f64>) -> DesignMatrix {
        DesignMatrix::Dense(DenseDesignMatrix::from(values))
    }

    #[test]
    fn rigid_saved_replay_matches_independent_probit_survival_oracle() {
        let q0 = -0.35_f64;
        let q1 = 0.55_f64;
        let qd = 0.8_f64;
        let g = 0.0_f64;
        let weight = 1.4_f64;
        let event = 1.0_f64;
        let time_beta = Array1::from_vec(vec![q0, q1, qd]);
        let marginal_beta = Array1::zeros(1);
        let slope_beta = Array1::from_vec(vec![g]);
        let n = 3;
        let time_entry = dense(Array2::from_shape_fn((n, 3), |(_, column)| {
            if column == 0 { 1.0 } else { 0.0 }
        }));
        let time_exit = dense(Array2::from_shape_fn((n, 3), |(_, column)| {
            if column == 1 { 1.0 } else { 0.0 }
        }));
        let time_derivative = dense(Array2::from_shape_fn((n, 3), |(_, column)| {
            if column == 2 { 1.0 } else { 0.0 }
        }));
        let marginal_design = dense(Array2::zeros((n, 1)));
        let slope_design = dense(Array2::ones((n, 1)));
        let zero = Array1::zeros(n);
        let latent_z = Array1::from_vec(vec![-1.5_f64.sqrt(), 0.0, 1.5_f64.sqrt()]);
        let events = Array1::from_elem(n, event);
        let weights = Array1::from_elem(n, weight);
        let (family, block_states) =
            saved_family_at_fit(SurvivalMarginalSlopeSavedRows {
                design_entry: &time_entry,
                design_exit: &time_exit,
                design_derivative_exit: &time_derivative,
                offset_entry: &zero,
                offset_exit: &zero,
                derivative_offset_exit: &zero,
                entry_at_origin: &Array1::from_elem(n, false),
                marginal_design: &marginal_design,
                marginal_offset: &zero,
                slope_design: &slope_design,
                slope_follow_up: None,
                slope_offset: &zero,
                latent_z: &latent_z,
                event: &events,
                prior_weights: &weights,
                score_variance: 1.0,
                derivative_guard: 1.0e-6,
                time_wiggle_knots: None,
                time_wiggle_degree: None,
                time_wiggle_ncols: 0,
                time_beta: &time_beta,
                marginal_beta: &marginal_beta,
                slope_beta: &slope_beta,
                score_warp_beta: None,
                link_deviation_beta: None,
                score_warp_runtime: None,
                link_deviation_runtime: None,
                gaussian_frailty_sd: None,
                latent_measure: None,
                local_law_conditioning: None,
            })
            .expect("rigid saved survival rows");
        let replay = row_program(family, block_states).expect("a row program");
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
