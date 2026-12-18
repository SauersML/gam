//! Posterior draws of a saved model's prediction. Each draw takes the place of the fitted
//! coefficients in the model's own predictor, so a draw at the fitted coefficients is the plug-in
//! prediction. A survival model predicts surfaces instead, whose bands come with them.

use std::collections::HashMap;
use std::ops::Range;

use gam_data::EncodedDataset;
use gam_math::quantile::quantile_from_sorted;
use gam_models::fit_orchestration::{FitFailure, WorkflowError};
use gam_models::inference::model::{FittedModel, PredictModelClass};
use gam_models::survival::predict::saved_fit_result;
use gam_problem::{BlockRole, Gauge};
use gam_runtime::resource::{LIBRARY_ROW_CHUNK_TARGET_BYTES, rows_for_target_bytes};
use gam_solve::model_types::{FitGeometry, UnifiedFitResult};
use gam_solve::pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL;
use ndarray::{Array2, ArrayView1, ArrayView2, Axis, s};
use rayon::iter::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefMutIterator, ParallelIterator,
};

use crate::predict::FittedModelPredictExt;
use crate::predict::table::{PredictOptions, Prediction, RowInputs};

/// One row per posterior draw and one column per table row: the model class's linear predictor and
/// its response mean. A transformation-normal model has only the response-scale mean, in both.
#[derive(Clone, Debug)]
pub struct PosteriorDrawMatrices {
    pub eta: Array2<f64>,
    pub mean: Array2<f64>,
}

/// Predicts every row of `table`, encoded against the model's schema, at every coefficient draw.
///
/// `draws` holds one draw per row in the fit's coefficient order, the order the sampler returns.
pub fn predict_posterior_draws(
    model: &FittedModel,
    table: &EncodedDataset,
    draws: ArrayView2<'_, f64>,
) -> Result<PosteriorDrawMatrices, WorkflowError> {
    DrawReplay::new(model, table, &table.column_map(), draws)?.rows(0..table.values.nrows())
}

/// [`draw_bands`] of [`predict_posterior_draws`], in memory that does not grow with the rows of
/// `table`.
pub fn predict_posterior_draw_bands(
    model: &FittedModel,
    table: &EncodedDataset,
    draws: ArrayView2<'_, f64>,
    level: f64,
) -> Result<Prediction, WorkflowError> {
    let col_map = table.column_map();
    let mut replay = DrawReplay::new(model, table, &col_map, draws)?;
    let (count, width) = draws.dim();
    let block = rayon::current_num_threads()
        * rows_for_target_bytes(LIBRARY_ROW_CHUNK_TARGET_BYTES, 2 * count + width);
    let rows = table.values.nrows();
    let mut bands = |start: usize| {
        let draws = replay.rows(start..(start + block).min(rows))?;
        draw_bands(draws.eta.view(), draws.mean.view(), level)
    };
    let mut whole = bands(0)?;
    for start in (block..rows).step_by(block) {
        whole.extend(bands(start)?)?;
    }
    Ok(whole)
}

/// The posterior mean and equal-tailed credible band of every column of two draw matrices, under
/// the names `Model.predict` gives them (gam#2785).
pub fn draw_bands(
    eta: ArrayView2<'_, f64>,
    mean: ArrayView2<'_, f64>,
    level: f64,
) -> Result<Prediction, WorkflowError> {
    if !(level > 0.0 && level < 1.0) {
        return Err(format!("interval level must lie in (0, 1); got {level}").into());
    }
    if eta.nrows() == 0 {
        return Err(FitFailure::input("posterior bands unavailable: zero draws").into());
    }
    if eta.dim() != mean.dim() {
        return Err(FitFailure::input(format!(
            "posterior draw matrix shape mismatch: eta is {:?}, mean is {:?}",
            eta.dim(),
            mean.dim()
        ))
        .into());
    }
    let [linear, linear_lower, linear_upper] =
        column_bands(eta, level, "linear-predictor", f64::is_finite)?;
    // An exponential response may overflow to +∞, which still orders with the finite draws.
    let [mean, lower, upper] =
        column_bands(mean, level, "response", |value| value > f64::NEG_INFINITY)?;
    Ok(Prediction {
        columns: [
            ("linear_predictor", linear),
            ("linear_predictor_lower", linear_lower),
            ("linear_predictor_upper", linear_upper),
            ("posterior_mean", mean),
            ("posterior_mean_lower", lower),
            ("posterior_mean_upper", upper),
        ]
        .into_iter()
        .map(|(name, values)| (name.to_string(), values))
        .collect(),
        ..Prediction::default()
    })
}

/// Mean, lower and upper end of every column of `draws`.
fn column_bands(
    draws: ArrayView2<'_, f64>,
    level: f64,
    scale: &str,
    ordered: impl Fn(f64) -> bool + Sync,
) -> Result<[Vec<f64>; 3], FitFailure> {
    let tail = (1.0 - level) / 2.0;
    let bands = (0..draws.ncols())
        .into_par_iter()
        .map(|row| {
            let mut column = draws.column(row).to_vec();
            if let Some(draw) = column.iter().position(|&value| !ordered(value)) {
                return Err(FitFailure::numerical(format!(
                    "posterior {scale} draw is invalid at draw {draw}, row {row}: {}",
                    column[draw]
                )));
            }
            let mean = column.iter().sum::<f64>() / column.len() as f64;
            column.sort_unstable_by(f64::total_cmp);
            Ok([
                mean,
                quantile_from_sorted(&column, tail),
                quantile_from_sorted(&column, 1.0 - tail),
            ])
        })
        .collect::<Result<Vec<_>, FitFailure>>()?;
    Ok([0, 1, 2].map(|end| bands.iter().map(|band| band[end]).collect()))
}

/// A model whose coefficients are replaced by one draw after another.
struct DrawReplay<'a> {
    inputs: RowInputs<'a>,
    draws: ArrayView2<'a, f64>,
    /// One copy of the model per worker.
    replicas: Vec<FittedModel>,
}

impl<'a> DrawReplay<'a> {
    fn new(
        model: &'a FittedModel,
        table: &'a EncodedDataset,
        col_map: &'a HashMap<String, usize>,
        draws: ArrayView2<'a, f64>,
    ) -> Result<Self, WorkflowError> {
        let fit = saved_fit_result(model)?;
        if draws.nrows() == 0 {
            return Err(FitFailure::input("posterior prediction needs at least one draw").into());
        }
        if draws.ncols() != fit.beta.len() {
            return Err(FitFailure::input(format!(
                "a draw of this {} model has {} coefficients, got {}; draws must come from the \
                 fitted model",
                model.predict_model_class().name(),
                fit.beta.len(),
                draws.ncols()
            ))
            .into());
        }
        if let Some(((draw, coefficient), value)) =
            draws.indexed_iter().find(|(_, value)| !value.is_finite())
        {
            return Err(FitFailure::input(format!(
                "posterior draw {draw} coefficient {coefficient} is non-finite: {value}"
            ))
            .into());
        }
        require_feasible(model, fit, draws)?;
        let inputs = RowInputs::new(model, table, col_map, &PredictOptions::default())?;
        // The predictor is rebuilt for every draw from the coefficient blocks alone, so a replica
        // drops the matrices of the fit, and the penalty record that `model` is checked against here.
        if model.predict_model_class() != PredictModelClass::TransformationNormal {
            model.predictor().map_err(FitFailure::input)?;
        }
        let mut replica = model.clone();
        replica.linkwiggle_penalty_metadata = None;
        if let Some(fit) = replica.fit_result.as_mut() {
            fit.covariance_conditional = None;
            fit.covariance_corrected = None;
            fit.inference = None;
            fit.geometry = None;
        }
        Ok(Self {
            inputs,
            draws,
            replicas: vec![replica; rayon::current_num_threads().min(draws.nrows())],
        })
    }

    /// The draws of the table's rows `rows`.
    fn rows(&mut self, rows: Range<usize>) -> Result<PosteriorDrawMatrices, WorkflowError> {
        let failed =
            |error: WorkflowError| FitFailure::from(error).context("posterior prediction failed");
        let shape = (self.draws.nrows(), rows.len());
        let mut mean = Array2::<f64>::zeros(shape);
        // The input of a transformation-normal prediction is the predicted law itself. The draws
        // share the covariate rows it is computed from.
        if self.replicas[0].predict_model_class() == PredictModelClass::TransformationNormal {
            let law = self.inputs.transformation_normal_mean(rows)?;
            mean.axis_iter_mut(Axis(0))
                .into_par_iter()
                .zip(self.draws.axis_iter(Axis(0)))
                .try_for_each(|(mut mean, draw)| {
                    mean.assign(&law.at(&draw.to_owned())?);
                    Ok::<(), WorkflowError>(())
                })
                .map_err(failed)?;
            return Ok(PosteriorDrawMatrices { eta: mean.clone(), mean });
        }
        let mut eta = Array2::<f64>::zeros(shape);
        let input = self.inputs.of(rows)?;
        let share = self.draws.nrows().div_ceil(self.replicas.len());
        self.replicas
            .par_iter_mut()
            .zip(self.draws.axis_chunks_iter(Axis(0), share).into_par_iter())
            .zip(eta.axis_chunks_iter_mut(Axis(0), share).into_par_iter())
            .zip(mean.axis_chunks_iter_mut(Axis(0), share).into_par_iter())
            .try_for_each(|(((replica, draws), mut eta), mut mean)| {
                for ((draw, mut eta), mut mean) in draws
                    .outer_iter()
                    .zip(eta.outer_iter_mut())
                    .zip(mean.outer_iter_mut())
                {
                    if let Some(fit) = replica.fit_result.as_mut() {
                        set_coefficients(fit, draw);
                    }
                    let prediction = replica
                        .predictor()
                        .map_err(FitFailure::input)?
                        .predict_plugin_response(&input)?;
                    eta.assign(&prediction.eta);
                    mean.assign(&prediction.mean);
                }
                Ok::<(), WorkflowError>(())
            })
            .map_err(failed)?;
        Ok(PosteriorDrawMatrices { eta, mean })
    }
}

fn set_coefficients(fit: &mut UnifiedFitResult, draw: ArrayView1<'_, f64>) {
    fit.beta.assign(&draw);
    let mut start = 0;
    for block in &mut fit.blocks {
        let end = start + block.beta.len();
        block.beta.assign(&draw.slice(s![start..end]));
        start = end;
    }
}

/// Refuses a draw outside the fitted cone, whose curve the model cannot produce. That a learned link
/// never falls is part of the model, so it holds for a fit that kept no constrained posterior too
/// (gam#2536).
fn require_feasible(
    model: &FittedModel,
    fit: &UnifiedFitResult,
    draws: ArrayView2<'_, f64>,
) -> Result<(), WorkflowError> {
    let mut start = 0;
    for block in &fit.blocks {
        let end = start + block.beta.len();
        if block.role == BlockRole::LinkWiggle {
            let link = model
                .saved_link_wiggle()?
                .ok_or_else(|| {
                    FitFailure::input("the fit has a link block, but the model saved no link")
                })?;
            let cone = link.never_falling()?.canonicalized().map_err(FitFailure::input)?;
            let slack = draws.slice(s![.., start..end]).dot(&cone.a.t()) - &cone.b;
            require_nonnegative(slack.view(), ACTIVE_SET_PRIMAL_FEASIBILITY_TOL)?;
        }
        start = end;
    }
    fit.geometry
        .as_ref()
        .map_or(Ok(()), |geometry| require_inside_fitted_cone(geometry, draws))
}

fn require_inside_fitted_cone(
    geometry: &FitGeometry,
    draws: ArrayView2<'_, f64>,
) -> Result<(), WorkflowError> {
    let Some(posterior) = geometry.constrained_posterior.as_ref() else {
        return Ok(());
    };
    let constraints = posterior.constraints.canonicalized().map_err(FitFailure::input)?;
    let active = active_coordinates(&geometry.coefficient_gauge, draws)?;
    let slack = active.dot(&constraints.a.t()) - &constraints.b;
    Ok(require_nonnegative(slack.view(), posterior.feasibility_tolerance())?)
}

/// Refuses a constraint slack below the fit's own feasibility tolerance.
fn require_nonnegative(slack: ArrayView2<'_, f64>, tolerance: f64) -> Result<(), FitFailure> {
    match slack
        .indexed_iter()
        .find(|(_, slack)| **slack < -tolerance)
    {
        Some(((draw, constraint), slack)) => Err(FitFailure::input(format!(
            "posterior draw {draw} violates fitted inequality row {constraint} by {:.3e}, more \
             than the fit's tolerance {tolerance:.3e}",
            -slack
        ))),
        None => Ok(()),
    }
}

/// The active coordinates `θ` of draws `β = Tθ + a`, which must lie in that affine section.
fn active_coordinates(
    gauge: &Gauge,
    draws: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, FitFailure> {
    if gauge.is_identity() {
        return Ok(draws.to_owned());
    }
    let gram = gauge.t_full.t().dot(&gauge.t_full);
    let active = gam_linalg::utils::certified_spd_factorize(
        &gram,
        gam_linalg::roundoff::SymmetricAssembly::PsdAccumulation {
            depth: gauge.t_full.nrows(),
        },
        "posterior prediction coefficient-gauge inverse",
    )
    .and_then(|factor| {
        factor.solve_matrix(&gauge.t_full.t().dot(&(&draws - &gauge.affine_shift).t()))
    })
    .map_err(|error| FitFailure::numerical(error.to_string()))?;
    let active = active.reversed_axes();
    let lifted = active.dot(&gauge.t_full.t()) + &gauge.affine_shift;
    // Lifting back costs `raw + reduced` operations per entry.
    let roundoff = 64.0 * (gauge.raw_total() + gauge.reduced_total() + 1) as f64 * f64::EPSILON;
    for ((draw, coefficient), &value) in draws.indexed_iter() {
        let back = lifted[[draw, coefficient]];
        let size = value.abs().max(back.abs()).max(gauge.affine_shift[coefficient].abs());
        if (back - value).abs() > roundoff * size.max(1.0) {
            return Err(FitFailure::input(format!(
                "posterior draw {draw} is outside the fitted coefficient gauge at coefficient \
                 {coefficient}: {value} against {back}"
            )));
        }
    }
    Ok(active)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predict::table::predict_table;
    use crate::predict::test_support::init_parallelism;
    use gam_data::encode_recordswith_inferred_schema;
    use gam_models::fit_orchestration::FitConfig;
    use gam_models::inference::model_payload_builders::fit_formula_to_payload;
    use gam_problem::LinearInequalityConstraints;
    use gam_solve::constrained_posterior::ConstrainedPosteriorGeometry;
    use gam_terms::basis::BasisOptions;
    use ndarray::{Array1, array};

    fn table(rows: usize, response: impl Fn(f64, usize) -> f64) -> EncodedDataset {
        let records = (0..rows)
            .map(|row| {
                let x = row as f64 / (rows - 1) as f64;
                csv::StringRecord::from(vec![
                    format!("{}", response(x, row)),
                    format!("{x}"),
                    format!("{}", 0.3 * x),
                ])
            })
            .collect();
        let headers = ["y", "x", "o"].map(str::to_string).to_vec();
        encode_recordswith_inferred_schema(headers, records).expect("table")
    }

    fn fitted(table: &EncodedDataset, config: &FitConfig) -> FittedModel {
        let payload = fit_formula_to_payload("y ~ s(x, k=6)".to_string(), table, config)
            .expect("fit");
        FittedModel::from_payload(payload)
    }

    /// The draws' own prediction must be the point prediction's, offset included, and the bands of
    /// a table read in blocks must be the bands of its whole draw matrices.
    #[test]
    fn a_draw_is_predicted_as_the_fit_is_and_bands_do_not_depend_on_the_blocks() {
        init_parallelism();
        let noisy = table(80, |x, row| (4.0 * x).sin() + 0.2 * (1.7 * row as f64).cos());
        let counts = table(80, |x, row| (3.0 * x).exp().floor() + (row % 3) as f64);
        let cases = [
            (&counts, FitConfig {
                family: Some("poisson".to_string()),
                offset_column: Some("o".to_string()),
                ..FitConfig::default()
            }),
            (&noisy, FitConfig {
                family: Some("gaussian".to_string()),
                noise_formula: Some("s(x, k=4)".to_string()),
                ..FitConfig::default()
            }),
            (&noisy, FitConfig {
                family: Some("transformation-normal".to_string()),
                ..FitConfig::default()
            }),
        ];
        for (table, config) in cases {
            let model = fitted(table, &config);
            let class = model.predict_model_class().name();
            let mode = saved_fit_result(&model).expect("fit").beta.clone();
            let draws = Array2::from_shape_fn((3, mode.len()), |(draw, coefficient)| {
                mode[coefficient] * (1.0 + 1.0e-3 * draw as f64)
            });
            let replayed = predict_posterior_draws(&model, table, draws.view()).expect("draws");
            let point = predict_table(&model, table, &PredictOptions::default()).expect("point");
            let plugin = point.column("mean_plugin").expect("plug-in mean");
            for (row, (&draw, &point)) in replayed.mean.row(0).iter().zip(plugin).enumerate() {
                assert!((draw - point).abs() <= 1.0e-12 * point.abs().max(1.0), "{class} {row}");
            }
            assert!(replayed.mean.row(1) != replayed.mean.row(0), "{class}: the draw is not read");

            let whole = draw_bands(replayed.eta.view(), replayed.mean.view(), 0.9).expect("bands");
            let col_map = table.column_map();
            let mut replay =
                DrawReplay::new(&model, table, &col_map, draws.view()).expect("replay");
            let mut parts = Prediction::default();
            for (start, end) in [(0, 33), (33, 34), (34, 80)] {
                let part = replay.rows(start..end).expect("block");
                let part = draw_bands(part.eta.view(), part.mean.view(), 0.9).expect("bands");
                match start {
                    0 => parts = part,
                    _ => parts.extend(part).expect("same columns"),
                }
            }
            for ((name, whole), (_, parts)) in whole.columns.iter().zip(&parts.columns) {
                for (row, (whole, part)) in whole.iter().zip(parts).enumerate() {
                    assert!((whole - part).abs() <= 1.0e-12 * whole.abs().max(1.0),
                        "{class} {name} row {row}: {whole} against {part}");
                }
            }
            assert_eq!(
                predict_posterior_draw_bands(&model, table, draws.view(), 0.9).expect("bands"),
                whole,
                "{class}"
            );

            let short = draws.slice(s![.., 1..]);
            let error = predict_posterior_draws(&model, table, short).expect_err("short draws");
            assert!(error.to_string().contains("draws must come from the fitted model"), "{error}");
        }
    }

    /// gam#4630: a learned link may have negative coefficients, and every draw reads it at its own
    /// index. Only a draw whose link would fall is refused.
    #[test]
    fn a_learned_link_is_read_at_each_draws_own_index() {
        init_parallelism();
        let table = table(120, |x, row| {
            f64::from(4.0 * x - 2.0 + 1.5 * (2.3 * row as f64).sin() > 0.0)
        });
        let config = FitConfig {
            family: Some("binomial".to_string()),
            link: Some("flexible(logit)".to_string()),
            ..FitConfig::default()
        };
        let payload =
            fit_formula_to_payload("y ~ x".to_string(), &table, &config).expect("flexible fit");
        let model = FittedModel::from_payload(payload);
        let fit = saved_fit_result(&model).expect("fit");
        let link = model.saved_link_wiggle().expect("a saved link").expect("a learned link");
        let cone = link.never_falling().expect("rows").canonicalized().expect("unit rows");
        let room = cone.b.iter().fold(f64::INFINITY, |room, &bound| room.min(-bound));
        assert!(room > 0.0, "the uncorrected link is not inside its own cone");
        let (index_width, width) = (fit.blocks[0].beta.len(), link.beta.len());
        // Half as long as the way to the nearest wall, with both signs.
        let bend = Array1::from_shape_fn(width, |column| {
            [-0.5, 0.5][column % 2] * room / (width as f64).sqrt()
        });
        let mut draws = Array2::<f64>::zeros((4, fit.beta.len()));
        for (draw, mut row) in draws.outer_iter_mut().enumerate() {
            let stretch = [1.0, 1.4][draw / 2];
            row.slice_mut(s![..index_width]).assign(&(&fit.blocks[0].beta * stretch));
            if draw % 2 == 1 {
                row.slice_mut(s![index_width..]).assign(&bend);
            }
        }
        let eta = predict_posterior_draws(&model, &table, draws.view()).expect("draws").eta;
        for draw in [0, 2] {
            let index = eta.row(draw).to_owned();
            let basis = link.constrained_basis(&index, BasisOptions::value()).expect("a basis");
            let wanted = &index + &basis.dot(&bend);
            assert!(wanted != index, "the correction changes nothing, so the test shows nothing");
            for (row, (found, wanted)) in eta.row(draw + 1).iter().zip(&wanted).enumerate() {
                let error = (found - wanted).abs();
                assert!(error <= 1.0e-12 * wanted.abs().max(1.0), "draw {draw} row {row}: {error:.3e}");
            }
        }
        let falling = &cone.a.row(0) * (4.0 * cone.b[0]);
        draws.slice_mut(s![3, index_width..]).assign(&falling);
        let error = predict_posterior_draws(&model, &table, draws.view()).expect_err("a falling link");
        assert!(error.to_string().contains("violates fitted inequality row 0"), "{error}");
    }

    #[test]
    fn a_draw_outside_the_fitted_cone_or_gauge_is_refused() {
        let geometry = FitGeometry {
            coefficient_gauge: Gauge::from_block_transforms_with_shift(
                &[array![[1.0, 0.0], [0.0, 2.0], [1.0, -1.0]]],
                array![0.5, -1.0, 3.0],
            ),
            penalized_hessian: Array2::<f64>::eye(2).into(),
            constrained_posterior: Some(ConstrainedPosteriorGeometry::with_moments(
                LinearInequalityConstraints {
                    a: Array2::<f64>::eye(2),
                    b: Array1::<f64>::zeros(2),
                },
                array![0.0, 0.0],
                array![-1.0, -1.0],
                None,
            )),
            working: None,
        };
        let refusal = |draw: Array2<f64>| {
            let refused = require_inside_fitted_cone(&geometry, draw.view());
            refused.expect_err("refused draw").to_string()
        };
        require_inside_fitted_cone(&geometry, array![[1.5, 3.0, 2.0]].view())
            .expect("θ = (1, 2) is in the gauge and the cone");
        let outside_cone = refusal(array![[0.25, 3.0, 0.75]]);
        assert!(outside_cone.contains("inequality row 0"), "{outside_cone}");
        let outside_gauge = refusal(array![[1.5, 3.0, 2.01]]);
        assert!(outside_gauge.contains("coefficient gauge"), "{outside_gauge}");
    }

    /// gam#2536: a coordinate at its wall within the fit's own tolerance is a converged active
    /// coordinate, and one beyond it is a warp that is not monotone.
    #[test]
    fn a_negative_monotone_coefficient_is_refused_beyond_the_fits_tolerance() {
        let check = |last: f64| require_nonnegative(array![[0.0, 2.0], [0.75, last]].view(), 1e-8);
        check(-0.5e-8).expect("feasible draws");
        let error = check(-0.25).expect_err("a negative warp coefficient").to_string();
        assert!(error.contains("draw 1") && error.contains("row 1"), "{error}");
    }

    #[test]
    fn bands_summarize_both_matrices_without_relating_them() {
        let eta = array![[-2.0, 4.0], [0.0, 2.0], [3.0, -1.0]];
        // Not a transform of `eta`, as for a location-scale model.
        let mean = array![[10.0, 1.0], [14.0, 8.0], [30.0, 3.0]];
        let bands = draw_bands(eta.view(), mean.view(), 0.5).expect("bands");
        assert_eq!(bands.column("linear_predictor"), Some(&[1.0 / 3.0, 5.0 / 3.0][..]));
        assert_eq!(bands.column("posterior_mean"), Some(&[18.0, 4.0][..]));
        assert_eq!(bands.column("posterior_mean_lower"), Some(&[12.0, 2.0][..]));
        assert_eq!(bands.column("posterior_mean_upper"), Some(&[22.0, 5.5][..]));
        assert!(draw_bands(eta.view(), mean.slice(s![.., ..1]), 0.5).is_err());
    }

    #[test]
    fn an_overflowed_response_draw_is_kept_and_an_unordered_one_refused() {
        let finite = array![[0.0], [1.0]];
        let overflowed = array![[1.0], [f64::INFINITY]];
        let bands = draw_bands(finite.view(), overflowed.view(), 0.5).expect("bands");
        for name in ["posterior_mean", "posterior_mean_lower", "posterior_mean_upper"] {
            assert_eq!(bands.column(name), Some(&[f64::INFINITY][..]), "{name}");
        }
        assert!(draw_bands(overflowed.view(), finite.view(), 0.5).is_err());
        for invalid in [f64::NEG_INFINITY, f64::NAN] {
            let response = array![[1.0], [invalid]];
            assert!(draw_bands(finite.view(), response.view(), 0.5).is_err());
        }
    }
}
