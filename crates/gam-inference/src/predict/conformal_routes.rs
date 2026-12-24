//! The conformal bands of a saved standard GAM: the full-conformal set, which refits on labeled rows
//! plus the candidate, and the split-conformal band calibrated on a held-out labeled fold. Both
//! publish the point [`predict_table`] publishes and replace its posterior band.

use crate::predict::conformal::ConformalCalibrator;
use crate::predict::observation::{MeanMoments, fresh_response_variance};
use crate::predict::table::{
    PredictOptions, Prediction, chunk_rows, predict_table, saved_weights,
};
use gam_data::EncodedDataset;
use gam_models::fit_orchestration::{FitFailure, WorkflowError, resolve_offset_column};
use gam_models::inference::full_conformal::ConformalInterval;
use gam_models::inference::full_conformal_glm::{ConformalGlmFamily, GlmFullConformalSubstrate};
use gam_models::inference::model::{FittedModel, PredictModelClass};
use gam_models::survival::predict::{
    resolve_termspec_for_prediction, saved_fit_result,
};
use gam_problem::FamilySpecKind;
use gam_terms::inference::formula_dsl::formula_response_column;
use gam_terms::smooth::{TermCollectionSpec, build_term_collection_design};
use ndarray::{Array1, Array2, s};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::ops::Range;

/// A table's rows in the design and offset of a standard fit.
struct DesignRows<'a> {
    table: &'a EncodedDataset,
    clipped: Option<Array2<f64>>,
    termspec: TermCollectionSpec,
    offset: Array1<f64>,
}

impl<'a> DesignRows<'a> {
    fn new(
        model: &FittedModel,
        table: &'a EncodedDataset,
        offset_column: Option<&str>,
    ) -> Result<Self, WorkflowError> {
        let col_map = table.column_map();
        Ok(Self {
            table,
            clipped: model.axis_clip_to_training_ranges(table.values.view(), &col_map),
            termspec: resolve_termspec_for_prediction(
                &model.resolved_termspec,
                model.training_headers.as_ref(),
                &col_map,
                "resolved_termspec",
            )?,
            offset: resolve_offset_column(table, &col_map, offset_column)?,
        })
    }

    fn build(&self, rows: Range<usize>) -> Result<(Array2<f64>, Array1<f64>), WorkflowError> {
        let values = self.clipped.as_ref().unwrap_or(&self.table.values);
        let design =
            build_term_collection_design(values.slice(s![rows.clone(), ..]), &self.termspec)
                .map_err(|error| {
                    FitFailure::from(error).context("failed to build the full-conformal design")
                })?;
        let offset = design
            .compose_offset(self.offset.slice(s![rows]), "full-conformal offset")
            .map_err(FitFailure::from)?;
        let dense = design
            .design
            .try_to_dense_by_chunks("full-conformal design")
            .map_err(FitFailure::input)?;
        Ok((dense, offset))
    }
}

fn conformal_level(options: &PredictOptions<'_>) -> Result<f64, String> {
    options
        .level
        .filter(|level| *level > 0.0 && *level < 1.0)
        .ok_or_else(|| {
            format!(
                "a conformal band needs its coverage level in (0, 1), got {:?}",
                options.level
            )
        })
}

/// The observed responses of a labeled table.
fn labeled_response(
    model: &FittedModel,
    table: &EncodedDataset,
) -> Result<Array1<f64>, WorkflowError> {
    let name = formula_response_column(&model.payload().formula).ok_or_else(|| {
        FitFailure::input("could not resolve the response column from the saved formula")
    })?;
    let column = table.column_map().get(&name).copied().ok_or_else(|| {
        let reason =
            format!("the labeled rows of a conformal band must contain the response column '{name}'");
        WorkflowError::SchemaMismatch { reason }
    })?;
    Ok(table.values.column(column).to_owned())
}

/// The full-conformal set at coverage `options.level`, built per row of `table` from the `labeled`
/// rows and the frozen penalty the fit persisted.
///
/// * Gaussian identity: the set of
///   [`gam_models::inference::full_conformal`] on `y − o`, shifted back by the
///   test offset. It is the set of the fitting map that re-selects the
///   smoothing strength by REML on the augmented rows, so the finite-sample
///   coverage theorem holds for it, or the frozen-ρ set with a typed refusal.
/// * Bernoulli logit with one selected strength: conservative enclosure of the
///   augmented LAML re-selecting map, with a fixed symmetric basis and penalty
///   shape. A selection failure propagates as an error.
/// * Other Bernoulli logit models, Poisson log, negative binomial log (θ frozen at its
///   fitted value, like λ) and Gamma log: the certified augmented-refit set of
///   [`gam_models::inference::full_conformal_glm`] at the frozen penalty, with
///   the score `|∂ℓ/∂η|` (the Pearson residual for Gamma). Discrete candidates
///   are enumerated up to a data-derived tail beyond which no candidate can
///   enter; ties are broken by a seeded uniform so the set is exact rather than
///   conservative.
///
/// The `conformal_certificate` column says what each row carries: `0`
/// exact_frozen (Gaussian, no strength to re-select), `1` honest_refit,
/// `2` conservative_frozen (GLM numerical enclosure), and a negative
/// code for a typed refusal (`-1` multi_penalty, `-2`
/// unknown_penalty_structure, `-3` augmented_gram_singular, `-4`
/// reml_undefined, `-5` refit_outside_tube, `-7`
/// glm_frozen_penalty), where the row gets the frozen-penalty set with no
/// finite-sample guarantee for the selection step. The set is a union of
/// `conformal_set_components` intervals; `posterior_mean_lower` /
/// `posterior_mean_upper` are its outer envelope.
///
/// The set has marginal coverage of at least the level, with no factor of two.
pub fn full_conformal_prediction(
    model: &FittedModel,
    table: &EncodedDataset,
    labeled: &EncodedDataset,
    options: &PredictOptions<'_>,
) -> Result<Prediction, WorkflowError> {
    let level = conformal_level(options)?;
    if let Some(weight_column) = model.weight_column.as_ref() {
        return Err(format!(
            "exact full-conformal prediction is undefined for a model fit with prior weights \
             (weight column '{weight_column}'): the augmented refit has no weight for the \
             candidate point, so the n+1 points are not exchangeable. Use split conformal on a \
             held-out labeled fold instead: predict(interval=\"conformal\", \
             calibration=<held-out rows>) in Python, or \
             `gam predict --conformal --calibration <held-out.csv>` on the CLI."
        )
        .into());
    }
    if !matches!(model.predict_model_class(), PredictModelClass::Standard) {
        return Err("exact full-conformal prediction supports only standard GAM models".into());
    }
    let likelihood = model.likelihood();
    let gaussian = matches!(likelihood.kind(), FamilySpecKind::GaussianIdentity);
    let glm = ConformalGlmFamily::from_likelihood(&likelihood);
    if !gaussian && glm.is_none() {
        return Err(format!(
            "exact full-conformal prediction supports the Gaussian-identity, Bernoulli-logit, \
             Poisson-log, negative-binomial-log and Gamma-log families; this model's family \
             is {likelihood:?}. Calibrate split-conformal intervals on a held-out labeled fold \
             (predict(interval=\"conformal\", calibration=...)) for other families."
        )
        .into());
    }
    let penalty = model.full_conformal.as_ref().ok_or(
        "this model carries no frozen full-conformal penalty: it was fit with a link wiggle, an \
         expectile or flexible link, a non-zero coefficient prior mean, or coefficient \
         constraints, where the fitted β is not the minimiser of the augmented penalized \
         likelihood the set refits. Calibrate split-conformal intervals on a held-out labeled \
         fold (predict(interval=\"conformal\", calibration=...)) instead.",
    )?;
    let offset_column = options.offset_column.or(model.offset_column.as_deref());
    let y_labeled = labeled_response(model, labeled)?;
    let (x_labeled, offset_labeled) =
        DesignRows::new(model, labeled, offset_column)?.build(0..labeled.values.nrows())?;
    let fit = saved_fit_result(model)?;
    let width = penalty.p();
    if x_labeled.ncols() != width || fit.beta.len() != width {
        return Err(FitFailure::input(format!(
            "full conformal: the labeled design has {} columns and the fit {} coefficients, but \
             the stored penalty has p={width}; the model may need to be refit",
            x_labeled.ncols(),
            fit.beta.len()
        ))
        .into());
    }

    // One row's set: its disjoint pieces on the response scale and its certificate.
    type RowSet = (Vec<ConformalInterval>, f64);
    let alpha = 1.0 - level;
    let set_at: Box<dyn Fn(usize, Array1<f64>, f64) -> Result<RowSet, String> + Sync> = match glm {
        // Under the identity link the offset is a known shift of the response.
        None => {
            let substrate = penalty
                .with_labeled_rows(x_labeled, &y_labeled - &offset_labeled)
                .map_err(FitFailure::input)?;
            Box::new(move |row, x, offset| {
                let found = substrate.interval(&x, alpha, row as u64)?;
                let mut pieces = found.set.intervals;
                for piece in &mut pieces {
                    piece.lo += offset;
                    piece.hi += offset;
                }
                Ok((pieces, f64::from(found.certificate.code())))
            })
        }
        Some(family) => {
            let substrate = GlmFullConformalSubstrate::new(
                family,
                x_labeled,
                y_labeled,
                offset_labeled,
                penalty.s_lambda().clone(),
                Some(penalty.penalty_count()),
                fit.beta.clone(),
            )
            .and_then(|substrate| substrate.with_components(penalty.components().to_vec()))
            .map_err(FitFailure::input)?;
            Box::new(move |row, x, offset| {
                let found = substrate.prediction_set(&x, offset, alpha, row as u64)?;
                Ok((found.intervals, f64::from(found.certificate.code())))
            })
        }
    };
    let query = DesignRows::new(model, table, offset_column)?;
    let rows = table.values.nrows();
    let chunk = chunk_rows(width);
    let mut sets = Vec::<RowSet>::with_capacity(rows);
    for start in (0..rows).step_by(chunk) {
        let (x, offset) = query.build(start..(start + chunk).min(rows))?;
        let part = (0..x.nrows())
            .into_par_iter()
            .map(|i| {
                set_at(start + i, x.row(i).to_owned(), offset[i]).map_err(|reason| {
                    FitFailure::numerical(format!("full conformal at row {}: {reason}", start + i))
                })
            })
            .collect::<Result<Vec<_>, FitFailure>>()?;
        sets.extend(part);
    }

    let mut prediction = predict_table(
        model,
        table,
        &PredictOptions {
            offset_column: options.offset_column,
            ..PredictOptions::default()
        },
    )?;
    // A randomized set may be empty: no candidate conforms, so its envelope is undefined.
    let of_sets = |value: &dyn Fn(&RowSet) -> f64| sets.iter().map(value).collect::<Vec<f64>>();
    for (name, values) in [
        (
            "posterior_mean_lower",
            of_sets(&|(pieces, _)| pieces.first().map_or(f64::NAN, |piece| piece.lo)),
        ),
        (
            "posterior_mean_upper",
            of_sets(&|(pieces, _)| pieces.last().map_or(f64::NAN, |piece| piece.hi)),
        ),
        (
            "conformal_set_components",
            of_sets(&|(pieces, _)| pieces.len() as f64),
        ),
        ("conformal_certificate", of_sets(&|(_, code)| *code)),
        (
            "conformal_lower_closed",
            of_sets(&|(pieces, _)| f64::from(pieces.first().is_some_and(|piece| piece.lo_closed))),
        ),
        (
            "conformal_upper_closed",
            of_sets(&|(pieces, _)| f64::from(pieces.last().is_some_and(|piece| piece.hi_closed))),
        ),
    ] {
        prediction.columns.push((name.to_string(), values));
    }
    let percent = level * 100.0;
    prediction.interval_method = Some(if gaussian {
        format!(
            "full-conformal with REML re-selection of the smoothing strength on the \
             augmented rows (finite-sample ≥{percent:.0}% coverage wherever \
             conformal_certificate ≥ 0 under exchangeable supplied rows and a symmetric \
             fitting map; numerical enclosures can over-cover; a negative code refuses \
             that guarantee. Empty sets retain NaN bounds and zero components; finite \
             endpoint membership is conformal_lower_closed/conformal_upper_closed)"
        )
    } else {
        format!(
            "full-conformal by certified augmented refits, with LAML re-selection of the \
             smoothing strengths for Bernoulli and Poisson models \
             (conservative numerical enclosure at nominal {percent:.0}% marginal coverage under \
             exchangeable supplied rows and a fixed symmetric fitting map; independent tie \
             randomization; conformal_certificate 1 where the strengths are re-selected, 2 for a \
             frozen map with no selected strength, and a negative code for a refused \
             guarantee; endpoint membership is reported by \
             conformal_lower_closed/conformal_upper_closed)"
        )
    });
    Ok(prediction)
}

/// The split-conformal band at coverage `options.level`: `predict_table`'s columns with the
/// posterior band replaced by `μ̂(x) ± q̂·s(x)`, clamped to the response's support, where `μ̂` is the
/// posterior mean that `options` ask for, `s` the standard deviation of a fresh response and `q̂` the exact order
/// statistic of `|y − μ̂|/s` over the held-out labeled `calibration` rows.
pub fn split_conformal_prediction(
    model: &FittedModel,
    table: &EncodedDataset,
    calibration: &EncodedDataset,
    options: &PredictOptions<'_>,
) -> Result<Prediction, WorkflowError> {
    let level = conformal_level(options)?;
    if !matches!(model.predict_model_class(), PredictModelClass::Standard) {
        return Err("conformal prediction currently supports only standard GAM models".into());
    }
    let response = labeled_response(model, calibration)?;
    let held_out = predict_table(
        model,
        calibration,
        &PredictOptions {
            observation_interval: false,
            ..options.clone()
        },
    )?;
    let (held_out_mean, held_out_scale) = fresh_response_law(model, calibration, &held_out)?;
    let calibrator = ConformalCalibrator::from_held_out_fold(
        response.view(),
        held_out_mean.view(),
        held_out_scale.view(),
        1.0 - level,
    )?;

    let mut prediction = predict_table(model, table, options)?;
    let (mean, scale) = fresh_response_law(model, table, &prediction)?;
    let support = model.likelihood().response.mean_clamp_bounds();
    let (lower, upper) = calibrator.calibrated_interval(&mean, &scale, support)?;
    for (name, values) in &mut prediction.columns {
        let end = match name.as_str() {
            "posterior_mean_lower" => &lower,
            "posterior_mean_upper" => &upper,
            _ => continue,
        };
        *values = end.to_vec();
    }
    prediction.interval_method = Some(
        "split-conformal (distribution-free, finite-sample marginal coverage)".to_string(),
    );
    Ok(prediction)
}

/// The mean and standard deviation `√(SE(μ̂)² + Var(Y | μ))` of a fresh response at each predicted
/// row. Scoring residuals in the mean's own standard error instead would leave out the noise, and the
/// band would be narrow exactly where the data are dense (gam#1054).
fn fresh_response_law(
    model: &FittedModel,
    table: &EncodedDataset,
    prediction: &Prediction,
) -> Result<(Array1<f64>, Array1<f64>), WorkflowError> {
    let published = |name: &str| {
        prediction
            .column(name)
            .map(|values| Array1::from(values.to_vec()))
            .ok_or_else(|| FitFailure::invariant(format!("the prediction carries no {name}")))
    };
    let mean = published("posterior_mean")?;
    let standard_error = published("posterior_mean_standard_error")?;
    let weights = saved_weights(model, table, &table.column_map())?;
    let scale = match model.saved_residual_cascade()? {
        Some((_, cascade)) => Array1::from_shape_fn(mean.len(), |row| {
            let noise = cascade.sigma2 / weights.as_ref().map_or(1.0, |weights| weights[row]);
            (standard_error[row].powi(2) + noise).sqrt()
        }),
        None => {
            let response = model.likelihood().response;
            let moments = MeanMoments {
                complement: Array1::from(prediction.mean_complement.clone()),
                variance: standard_error.mapv(|error| error * error),
                mean: mean.clone(),
            };
            let weights = weights.as_ref().map(|weights| weights.view());
            fresh_response_variance(&response, &moments, saved_fit_result(model)?, weights)?
                .ok_or_else(|| {
                    format!(
                        "a conformal band scores residuals in the standard deviation of a fresh \
                         response, and this {} fit has no dispersion to form it from",
                        response.name()
                    )
                })?
                .mapv(f64::sqrt)
        }
    };
    Ok((mean, scale))
}
