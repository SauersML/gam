//! Response-scale prediction from a saved transformation-normal model.
//!
//! `h(Y | x) ~ N(0, 1)` with `h(· | x)` increasing, so every prediction is a
//! question about `h` at the given covariate rows. [`CtnRows`] reads the saved
//! model once for those rows and answers all of them.

use super::{PredictInputError, prediction_design};
use crate::inference::model::{FittedModel, PredictModelClass};
use crate::inference::predict_io::PredictInput;
use crate::transformation_normal::{
    CTN_LOCATION_COLUMNS, CtnPredictiveQuadrature, CtnResponseChart, CtnRowGeometry, CtnTransformTable,
    ctn_row_geometry, ctn_scores,
};
use gam_linalg::faer_ndarray::{fast_ab, fast_abt};
use gam_linalg::matrix::DesignMatrix;
use gam_problem::PRIMAL_FEASIBILITY_TOL;
use gam_runtime::resource::{LIBRARY_ROW_CHUNK_TARGET_BYTES, rows_for_target_bytes};
use gam_terms::smooth::TermCollectionPredictionDesign;
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, Axis, s};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use std::collections::HashMap;
use std::ops::Range;

fn invalid(reason: impl std::fmt::Display) -> PredictInputError {
    PredictInputError::InvalidInput {
        reason: format!("transformation-normal prediction: {reason}"),
    }
}

fn missing(what: &str) -> PredictInputError {
    PredictInputError::MissingMetadata {
        reason: format!("saved transformation-normal model has no {what}; refit"),
    }
}

fn mismatch(reason: impl std::fmt::Display) -> PredictInputError {
    PredictInputError::DimensionMismatch {
        reason: format!("transformation-normal prediction: {reason}"),
    }
}

fn response_chart(model: &FittedModel) -> Result<&CtnResponseChart, PredictInputError> {
    model
        .transformation_chart
        .as_ref()
        .ok_or_else(|| missing("response chart"))
}

/// `α_k(x_i) = ψ_iᵀA[k, :]` (`n × p_resp`).
///
/// The fit holds a shape coordinate at zero to the solver's tolerance, relative to
/// `‖ψ_i‖`. A coordinate inside that band is zero here: the monotonicity floor would
/// not outweigh it between two close knots.
fn coordinates(covariate_rows: &Array2<f64>, coefficients: &ArrayView2<'_, f64>) -> Array2<f64> {
    let mut alpha = fast_abt(covariate_rows, coefficients);
    for (mut row, psi) in alpha.rows_mut().into_iter().zip(covariate_rows.rows()) {
        let band = PRIMAL_FEASIBILITY_TOL * psi.dot(&psi).sqrt();
        for value in row.iter_mut().skip(CTN_LOCATION_COLUMNS) {
            if *value < 0.0 && *value >= -band {
                *value = 0.0;
            }
        }
    }
    alpha
}

/// The matrix `A` (`p_resp × p_cov`) in a model's coefficient vector.
fn coefficient_matrix(
    beta: &Array1<f64>,
    p_resp: usize,
    p_cov: usize,
) -> Result<ArrayView2<'_, f64>, PredictInputError> {
    beta.view().into_shape_with_order((p_resp, p_cov)).map_err(|_| {
        mismatch(format!(
            "{} coefficients for {p_resp} response and {p_cov} covariate columns",
            beta.len()
        ))
    })
}

/// The response bases at a set of responses.
struct ResponseRows {
    y: Array1<f64>,
    value: Array2<f64>,
    slope: Array2<f64>,
}

/// A saved transformation at a range of covariate rows.
struct CtnRows<'a> {
    chart: &'a CtnResponseChart,
    covariate_rows: Array2<f64>,
    /// `α_k(x_i)` (`n × p_resp`).
    alpha: Array2<f64>,
    offset: ArrayView1<'a, f64>,
}

impl<'a> CtnRows<'a> {
    /// `offset` is the composed offset of every row of `design`.
    fn new(
        model: &'a FittedModel,
        design: &TermCollectionPredictionDesign,
        offset: &'a Array1<f64>,
        rows: Range<usize>,
    ) -> Result<Self, PredictInputError> {
        let chart = response_chart(model)?;
        let fit = model.unified().ok_or_else(|| missing("fit"))?;
        fit.require_posterior_mean("transformation-normal prediction")
            .map_err(invalid)?;
        let coefficients =
            coefficient_matrix(&fit.blocks[0].beta, chart.p_resp(), design.design.ncols())?;
        let offset = offset.slice(s![rows.clone()]);
        let covariate_rows = design.design.try_row_chunk(rows).map_err(invalid)?;
        Ok(Self {
            chart,
            alpha: coordinates(&covariate_rows, &coefficients),
            covariate_rows,
            offset,
        })
    }

    fn n(&self) -> usize {
        self.alpha.nrows()
    }

    fn bases_at(&self, y: Array1<f64>) -> Result<ResponseRows, PredictInputError> {
        let (value, slope) = self.chart.bases_at(y.view()).map_err(invalid)?;
        Ok(ResponseRows { y, value, slope })
    }

    /// `h` and `h'` of row `i` at the `k`-th of the given responses.
    fn geometry(&self, i: usize, at: &ResponseRows, k: usize) -> CtnRowGeometry {
        ctn_row_geometry(
            self.alpha.row(i),
            at.value.row(k),
            at.slope.row(k),
            self.offset[i],
            self.chart.floor(at.y[k]),
        )
    }

    /// Each row's transformation. The table holds `h`, not the clipped score: a clipped
    /// curve has no inverse.
    fn transform_table(&self) -> Result<CtnTransformTable, PredictInputError> {
        CtnTransformTable::new(self.chart, &self.alpha, self.offset).map_err(invalid)
    }

    /// The latent score of one observed response per row, clipped as the fit
    /// clips its own.
    fn scores(&self, response: &Array1<f64>) -> Result<Array1<f64>, PredictInputError> {
        let observed = self.bases_at(response.clone())?;
        let h = Array1::from_shape_fn(self.n(), |i| self.geometry(i, &observed, i).h);
        ctn_scores(&h).map_err(invalid)
    }

    /// What depends on the coefficient covariance, for every row: the posterior-mean
    /// correction ([`Self::mean_correction`]) and the predictive quantiles at the
    /// latent `levels` ([`Self::quantiles`]).
    fn posterior(
        &self,
        covariance: &Array2<f64>,
        quadrature: &CtnPredictiveQuadrature<'_>,
        levels: &[f64],
    ) -> Result<(Array1<f64>, Array2<f64>), PredictInputError> {
        let nodes = self.bases_at(quadrature.nodes().to_owned())?;
        let (lower, upper) = self.chart.support().map_err(invalid)?;
        let ends = self.bases_at(Array1::from_vec(vec![lower, upper]))?;
        let alpha_covariances =
            alpha_covariances(covariance, &self.covariate_rows, self.chart.p_resp());
        let mut correction = Array1::<f64>::zeros(self.n());
        let mut quantiles = Array2::<f64>::zeros((self.n(), levels.len()));
        quantiles
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(correction.axis_iter_mut(Axis(0)))
            .enumerate()
            .try_for_each(|(i, (quantiles, mut correction_row))| {
                let alpha_covariance = alpha_covariances.index_axis(Axis(0), i).to_owned();
                correction_row.fill(self.mean_correction(
                    i,
                    &alpha_covariance,
                    quadrature,
                    &nodes,
                    &ends,
                ));
                self.quantiles(i, &alpha_covariance, quadrature.table(), levels, quantiles)
            })?;
        if let Some((i, value)) = correction.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(invalid(format!(
                "the posterior-mean correction of row {i} is not finite ({value})"
            )));
        }
        Ok((correction, quantiles))
    }

    /// The Laplace-order posterior-mean correction to the plug-in CTM mean `E[Y|x]`
    /// (SPEC rule 3: the default prediction is the posterior mean, never the plug-in).
    ///
    /// The CTM transform is affine in the covariate-side coordinates,
    /// `h(y|x; α) = a(y)ᵀα + offset + ε·(y − median)` with `α = ψ(x)ᵀA`, so the
    /// coefficient posterior `vec(A) ~ N(Â, V)` induces `α ~ N(α̂, Σ_α)` with
    /// `Σ_α[k, l] = ψᵀ V[(k, ·), (l, ·)] ψ`. The response-scale posterior mean is
    /// `E_Z E_α[h⁻¹(Z|x; α)]`. To the order of the Laplace approximation itself it differs
    /// from the plug-in mean by [`CtnPredictiveQuadrature::mean_correction`] with the
    /// variance `v(y) = a(y)ᵀΣ_α a(y)` of `h(y|x; α)`. On a tail the value basis continues
    /// linearly, `a(y) = a_b + (y − y_b)·a′_b`, so `v` is quadratic there.
    ///
    /// The exact expectation under that Gaussian does not exist. Its predictive CDF
    /// has the closed form `F(t|x) = Φ(ĥ(t)/√(1 + s²(t)))`, `s²(t) = a(t)ᵀΣ_α a(t)`,
    /// but in the affine tails both `ĥ` and `s` grow linearly in `t`, so `1 − F(t)`
    /// tends to a positive constant and `∫(1 − F)` diverges. The Gaussian puts mass on
    /// tail slopes `γ ≤ 0` that the monotone likelihood forbids, and `E[1/γ]`
    /// diverges near `γ = 0` however small that mass is. The true posterior carries
    /// the `log h′` Jacobian, so its density vanishes as `γ → 0` and its mean is
    /// finite. The consistent posterior mean is therefore this same-order Laplace
    /// (Tierney–Kadane) correction, not a Gaussian integral taken past the region
    /// where the approximation is valid.
    fn mean_correction(
        &self,
        i: usize,
        alpha_covariance: &Array2<f64>,
        quadrature: &CtnPredictiveQuadrature<'_>,
        nodes: &ResponseRows,
        ends: &ResponseRows,
    ) -> f64 {
        let spread = nodes.value.dot(alpha_covariance);
        let variance = (&spread * &nodes.value).sum_axis(Axis(1));
        let end = |k: usize| {
            let (a, a_prime) = (ends.value.row(k), ends.slope.row(k));
            let (spread, spread_slope) = (alpha_covariance.dot(&a), alpha_covariance.dot(&a_prime));
            [a.dot(&spread), a.dot(&spread_slope), a_prime.dot(&spread_slope)]
        };
        quadrature.mean_correction(i, variance.view(), [end(0), end(1)])
    }

    /// The posterior-predictive quantiles of a fresh response at the latent `levels`
    /// (SPEC rule 3).
    ///
    /// A fresh response has the distribution function `F(t|x) = E_α Φ(h(t; α))`. To
    /// the order of the Laplace approximation, the order [`Self::mean_correction`]
    /// works to, `h(t; α)` enters through its mean `ĥ(t)` and variance
    /// `s²(t) = a(t)ᵀΣ_α a(t)`, and the quantile at latent level `z` is the plug-in
    /// quantile at the wider level of [`predictive_level`].
    ///
    /// The Gaussian posterior also has the closed form `F = Φ(ĥ/√(1 + s²))`, equal
    /// to this one to the same order. It has no quantile at a level past `γ/√v`,
    /// `v` the variance of the tail slope `γ`, and it need not increase, because the
    /// Gaussian puts mass on slopes the likelihood forbids.
    ///
    /// The coefficients can be so uncertain that the level of [`predictive_level`]
    /// falls while `z` rises. There is no quantile there, and the value is NaN.
    fn quantiles(
        &self,
        i: usize,
        alpha_covariance: &Array2<f64>,
        table: &CtnTransformTable,
        levels: &[f64],
        mut quantiles: ndarray::ArrayViewMut1<'_, f64>,
    ) -> Result<(), PredictInputError> {
        let mut wider: Vec<(f64, f64)> = levels.iter().map(|&z| (z, 1.0)).collect();
        for _ in 0..2 {
            let inverse: Vec<(f64, f64)> = wider
                .iter()
                .map(|&(level, _)| table.invert_with_slope(i, level))
                .collect();
            let at = self.bases_at(inverse.iter().map(|&(y, _)| y).collect())?;
            let sigma_value = at.value.dot(alpha_covariance);
            for (j, (level, &z)) in wider.iter_mut().zip(levels).enumerate() {
                let variance = at.value.row(j).dot(&sigma_value.row(j));
                let cross = at.slope.row(j).dot(&sigma_value.row(j));
                *level = predictive_level(z, variance, cross * inverse[j].1 * level.1);
            }
        }
        for (quantile, (level, rate)) in quantiles.iter_mut().zip(wider) {
            *quantile = if rate > 0.0 { table.invert(i, level) } else { f64::NAN };
        }
        Ok(())
    }
}

/// The plug-in latent level whose quantile is the posterior-predictive quantile at
/// level `z`, and its derivative in `z`.
///
/// With `h(t) = ĥ(t) + δ`, `δ` of mean zero and variance `s²(t)`,
/// `E Φ(h) = Φ(ĥ) − ½s²ĥφ(ĥ) + …`, so the level is `z(1 + ½s²)` to that order, `s²`
/// read at the plug-in quantile of `z`. The form `z√(1 + s²)` is exact where `s²` is
/// constant, it is never inside `z`, and it is finite at every level. `s²` is then
/// read once more, at the quantile of that level, and so agrees with the closed
/// form `z = ĥ/√(1 + s²)` to second order in the covariance.
///
/// `half_rate` is half the derivative of `s²` along `z`.
fn predictive_level(z: f64, variance: f64, half_rate: f64) -> (f64, f64) {
    let scale = (1.0 + variance).sqrt();
    (z * scale, (1.0 + variance + z * half_rate) / scale)
}

/// `Σ_α = (I ⊗ ψᵀ) V (I ⊗ ψ)` for every row `ψ` of `covariate_rows`: the posterior
/// covariance of the row's covariate-side coordinates `α = ψᵀA` under
/// `vec(A) ~ N(Â, V)`, in the row-major layout of `vec(A)` (`n × p_resp × p_resp`).
fn alpha_covariances(
    covariance: &Array2<f64>,
    covariate_rows: &Array2<f64>,
    p_resp: usize,
) -> Array3<f64> {
    let (n, p_cov) = covariate_rows.dim();
    let mut out = Array3::<f64>::zeros((n, p_resp, p_resp));
    for k in 0..p_resp {
        // The covariances of coordinate `k` with the coefficients from its own on.
        let block = covariance.slice(s![k * p_cov..(k + 1) * p_cov, k * p_cov..]);
        let part = fast_ab(covariate_rows, &block);
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(part.axis_iter(Axis(0)))
            .zip(covariate_rows.axis_iter(Axis(0)))
            .for_each(|((mut out, part), psi)| {
                for l in k..p_resp {
                    let value = part.slice(s![(l - k) * p_cov..(l - k + 1) * p_cov]).dot(&psi);
                    out[[k, l]] = value;
                    out[[l, k]] = value;
                }
            });
    }
    out
}

/// The plug-in conditional mean `E[Y|x] = ∫ y dΦ(h(y|x))` of each row.
fn conditional_mean(
    quadrature: &CtnPredictiveQuadrature<'_>,
) -> Result<Array1<f64>, PredictInputError> {
    let mean: Vec<f64> = (0..quadrature.table().nrows())
        .into_par_iter()
        .map(|i| quadrature.mean(i))
        .collect();
    match mean.iter().position(|value| !value.is_finite()) {
        Some(i) => Err(invalid(format!(
            "the conditional mean of row {i} is not finite"
        ))),
        None => Ok(Array1::from_vec(mean)),
    }
}

/// The prediction of a transformation-normal model.
pub struct TransformationNormalPrediction {
    /// `E[Y | x]` of each row at the fitted coefficients.
    pub mean_plugin: Array1<f64>,
    /// What their posterior adds to it (gam#1612).
    pub correction: Array1<f64>,
    /// The quantiles of a fresh response, a column for each latent level asked for. NaN
    /// where the coefficients are so uncertain that a row has none at that level.
    pub quantiles: Array2<f64>,
}

/// The prediction at new rows, with the quantiles of a fresh response at the latent
/// `levels`: `Φ⁻¹(p)` for the probability `p`.
pub fn predict_transformation_normal(
    model: &FittedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    offset: &Array1<f64>,
    levels: &[f64],
) -> Result<TransformationNormalPrediction, PredictInputError> {
    require_transformation_normal(model)?;
    let design = prediction_design(model, data, col_map, training_headers)?;
    predict(model, &design, offset, levels)
}

/// Rows are read in chunks, so that memory does not grow with the table of each row's
/// transformation.
fn predict(
    model: &FittedModel,
    design: &TermCollectionPredictionDesign,
    offset: &Array1<f64>,
    levels: &[f64],
) -> Result<TransformationNormalPrediction, PredictInputError> {
    let offset = design
        .compose_offset(offset.view(), "transformation-normal prediction")
        .map_err(invalid)?;
    let covariance = model
        .unified()
        .and_then(|fit| fit.beta_covariance())
        .ok_or_else(|| missing("coefficient posterior covariance"))?;
    let n = offset.len();
    let mut prediction = TransformationNormalPrediction {
        mean_plugin: Array1::zeros(n),
        correction: Array1::zeros(n),
        quantiles: Array2::zeros((n, levels.len())),
    };
    let chart = response_chart(model)?;
    // Per response column: covariances with a row of coefficients and with the other
    // columns, and at most `degree + 1` control steps.
    let per_row = chart.p_resp() * (design.design.ncols() + chart.p_resp() + chart.degree() + 1);
    let chunk = rows_for_target_bytes(LIBRARY_ROW_CHUNK_TARGET_BYTES, per_row);
    for start in (0..n).step_by(chunk) {
        let range = start..(start + chunk).min(n);
        let rows = CtnRows::new(model, design, &offset, range.clone())?;
        let p_total = rows.chart.p_resp() * rows.covariate_rows.ncols();
        if covariance.dim() != (p_total, p_total) {
            return Err(mismatch(format!(
                "the coefficient covariance is {:?} for {p_total} coefficients",
                covariance.dim()
            )));
        }
        let table = rows.transform_table()?;
        let quadrature = table.predictive_quadrature();
        let (correction, quantiles) = rows.posterior(covariance, &quadrature, levels)?;
        prediction
            .mean_plugin
            .slice_mut(s![range.clone()])
            .assign(&conditional_mean(&quadrature)?);
        prediction.correction.slice_mut(s![range.clone()]).assign(&correction);
        prediction.quantiles.slice_mut(s![range, ..]).assign(&quantiles);
    }
    Ok(prediction)
}

/// The default prediction in the form all model classes share: `offset` carries the
/// plug-in mean `E[Y|x]` and `auxiliary_scalar` its posterior-mean correction.
pub(super) fn predict_input(
    model: &FittedModel,
    design: &TermCollectionPredictionDesign,
    offset: &Array1<f64>,
) -> Result<PredictInput, PredictInputError> {
    let prediction = predict(model, design, offset, &[])?;
    Ok(PredictInput {
        design: DesignMatrix::from(Array2::ones((offset.len(), 1))),
        offset: prediction.mean_plugin,
        design_noise: None,
        offset_noise: None,
        auxiliary_scalar: Some(prediction.correction),
        auxiliary_matrix: None,
    })
}

fn require_transformation_normal(model: &FittedModel) -> Result<(), PredictInputError> {
    match model.predict_model_class() {
        PredictModelClass::TransformationNormal => Ok(()),
        class => Err(invalid(format!("the model is {}", class.name()))),
    }
}

/// The fitted transformation at given covariates, for sampling and for the mean
/// of one posterior draw.
pub struct TransformationNormalQuantileGrid {
    pub table: CtnTransformTable,
    /// Plug-in conditional mean `E[Y|x_i]` at the model's coefficients.
    pub conditional_mean: Array1<f64>,
}

/// The fitted transformation at the supplied covariates.
pub fn build_transformation_normal_quantile_grid(
    model: &FittedModel,
    data: ndarray::ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    offset: &Array1<f64>,
) -> Result<TransformationNormalQuantileGrid, PredictInputError> {
    require_transformation_normal(model)?;
    let design = prediction_design(model, data, col_map, training_headers)?;
    let offset = design
        .compose_offset(offset.view(), "transformation-normal generation")
        .map_err(invalid)?;
    let table = CtnRows::new(model, &design, &offset, 0..offset.len())?.transform_table()?;
    let conditional_mean = conditional_mean(&table.predictive_quadrature())?;
    Ok(TransformationNormalQuantileGrid {
        table,
        conditional_mean,
    })
}

/// The plug-in conditional mean `E[Y|x_i]` of fixed rows as a function of the model's
/// coefficients, for one posterior draw after another.
pub struct TransformationNormalMean<'a> {
    chart: &'a CtnResponseChart,
    covariate_rows: Array2<f64>,
    offset: Array1<f64>,
}

impl<'a> TransformationNormalMean<'a> {
    pub fn new(
        model: &'a FittedModel,
        data: ArrayView2<'_, f64>,
        col_map: &HashMap<String, usize>,
        training_headers: Option<&Vec<String>>,
        offset: &Array1<f64>,
    ) -> Result<Self, PredictInputError> {
        require_transformation_normal(model)?;
        let design = prediction_design(model, data, col_map, training_headers)?;
        let offset = design
            .compose_offset(offset.view(), "transformation-normal posterior draws")
            .map_err(invalid)?;
        Ok(Self {
            chart: response_chart(model)?,
            covariate_rows: design.design.try_row_chunk(0..offset.len()).map_err(invalid)?,
            offset,
        })
    }

    pub fn at(&self, coefficients: &Array1<f64>) -> Result<Array1<f64>, PredictInputError> {
        let matrix =
            coefficient_matrix(coefficients, self.chart.p_resp(), self.covariate_rows.ncols())?;
        let alpha = coordinates(&self.covariate_rows, &matrix);
        let table = CtnTransformTable::new(self.chart, &alpha, self.offset.view())?;
        conditional_mean(&table.predictive_quadrature())
    }
}

/// The latent score `Φ⁻¹(F(y_i | x_i))` of labelled rows, which a marginal-slope
/// stage uses as its regressor. Ordinary prediction returns `E[Y|x]` instead.
pub fn build_transformation_normal_observed_scores(
    model: &FittedModel,
    data: ndarray::ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    response: &Array1<f64>,
    offset: &Array1<f64>,
) -> Result<Array1<f64>, PredictInputError> {
    require_transformation_normal(model)?;
    let design = prediction_design(model, data, col_map, training_headers)?;
    let offset = design
        .compose_offset(offset.view(), "transformation-normal observed scores")
        .map_err(invalid)?;
    if response.len() != offset.len() {
        return Err(mismatch(format!(
            "{} responses for {} rows",
            response.len(),
            offset.len()
        )));
    }
    CtnRows::new(model, &design, &offset, 0..offset.len())?.scores(response)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn a_shape_coordinate_on_the_cone_to_the_solvers_tolerance_is_zero() {
        // `‖ψ‖ = 5`, so the band is 5e-8.
        let psi = array![[3.0, 4.0]];
        let coefficients = array![[-1.0e-8, 0.0], [-1.0e-8, 0.0], [-2.0e-8, 0.0], [0.1, 0.0]];
        let alpha = coordinates(&psi, &coefficients.view());
        // The location is free, the third coordinate is outside the band.
        assert_eq!((alpha[[0, 1]], alpha[[0, 3]]), (0.0, 3.0 * 0.1));
        assert!((alpha[[0, 0]] + 3.0e-8).abs() < 1e-20 && (alpha[[0, 2]] + 6.0e-8).abs() < 1e-20);
    }

    #[test]
    fn the_covariance_of_the_coordinates_is_that_of_their_combinations() {
        let (p_resp, p_cov) = (3, 2);
        let root = Array2::from_shape_fn((6, 6), |(i, j)| ((3 * i + 5 * j) as f64).sin());
        let covariance = root.dot(&root.t());
        let rows = array![[1.0, -0.4], [0.3, 2.0]];
        let found = alpha_covariances(&covariance, &rows, p_resp);
        for ((i, k, l), &value) in found.indexed_iter() {
            // `α_k = Σ_c ψ_c A[k, c]`.
            let combination = |k: usize| {
                let mut weights = Array1::<f64>::zeros(p_resp * p_cov);
                weights.slice_mut(s![k * p_cov..(k + 1) * p_cov]).assign(&rows.row(i));
                weights
            };
            let expected = combination(k).dot(&covariance.dot(&combination(l)));
            assert!((value - expected).abs() < 1e-13, "row {i}, ({k}, {l}): {value} for {expected}");
        }
    }

    /// On an affine transformation `ĥ(t) = b + γt` with `s²(t) = ε(v₀ + 2ct + vt²)`.
    #[test]
    fn predictive_levels_follow_the_closed_form_to_second_order() {
        let (b, gamma, v0, c, v) = (0.4, 1.5, 0.6, -0.2, 0.9);
        let level = |z: f64, eps: f64| {
            (0..2).fold((z, 1.0), |(level, rate), _| {
                let t = (level - b) / gamma;
                predictive_level(
                    z,
                    eps * (v0 + 2.0 * c * t + v * t * t),
                    eps * (c + v * t) / gamma * rate,
                )
            })
        };
        // The level `ĥ` at which `ĥ/√(1 + s²) = z`, by bisection.
        let closed_form = |z: f64, eps: f64| {
            let excess = |hat: f64| {
                let t = (hat - b) / gamma;
                hat / (1.0 + eps * (v0 + 2.0 * c * t + v * t * t)).sqrt() - z
            };
            let (mut low, mut high) = (z - 1.0, z + 1.0);
            assert!(excess(low) < 0.0 && excess(high) > 0.0);
            for _ in 0..60 {
                let middle = 0.5 * (low + high);
                if excess(middle) < 0.0 {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            0.5 * (low + high)
        };
        for z in [-3.0, -1.0, 0.5, 2.0, 4.0] {
            let error = |eps: f64| (level(z, eps).0 - closed_form(z, eps)).abs();
            assert!(
                error(5e-4) <= 0.15 * error(1e-3),
                "z={z}: the difference must be of third order in the covariance: {} at 1e-3, \
                 {} at 5e-4",
                error(1e-3),
                error(5e-4)
            );
            // Far past the validity of the closed form the level still exists and widens.
            assert!(level(z, 10.0).0.abs() > z.abs() && level(z, 10.0).0.is_finite());
            let step = 1e-5;
            let central = (level(z + step, 0.3).0 - level(z - step, 0.3).0) / (2.0 * step);
            assert!((level(z, 0.3).1 - central).abs() <= 1e-8 * central.abs());
        }
    }

    /// `h(y) = y` with the variance `10(y − 2)²`. Between the levels 1 and 2 the predictive level
    /// falls while the level rises, so there is no quantile. Every other level is still answered.
    #[test]
    fn a_level_without_a_quantile_leaves_the_others_as_they_are() {
        let mut knots = vec![-1.0; 5];
        knots.extend([-0.4, 0.1, 0.3]);
        knots.resize(13, 2.0);
        let chart = CtnResponseChart::new(Array1::from_vec(knots), 3, 0.0).expect("response chart");
        // The coordinates of `y − from`.
        let straight = |from: f64| {
            let (knots, order) = (chart.knots(), chart.degree() + 1);
            Array1::from_shape_fn(chart.p_resp(), |k| match k {
                0 => knots[0] - from,
                _ => (knots[k + order] - knots[k]) / order as f64,
            })
        };
        let offset = Array1::zeros(1);
        let rows = CtnRows {
            chart: &chart,
            covariate_rows: Array2::ones((1, 1)),
            alpha: straight(0.0).insert_axis(Axis(0)),
            offset: offset.view(),
        };
        let away = straight(2.0).insert_axis(Axis(1));
        let covariance = away.dot(&away.t()) * 10.0;
        let levels = [-1.0, 0.0, 0.123, 1.5, 2.0, 3.77];
        let mut found = Array1::<f64>::zeros(levels.len());
        let table = rows.transform_table().expect("table");
        rows.quantiles(0, &covariance, &table, &levels, found.view_mut()).expect("quantiles");
        assert!(found[3].is_nan(), "{found}");
        for (&z, &quantile) in levels.iter().zip(&found).filter(|&(&z, _)| z != 1.5) {
            let wider = |at: f64| z * (1.0 + 10.0 * (at - 2.0).powi(2)).sqrt();
            let expected = wider(wider(z));
            assert!((quantile - expected).abs() <= 1e-5 * (1.0 + expected.abs()), "{z}: {quantile}, {expected}");
        }
    }
}
