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
    ctn_laplace_quantile_correction, ctn_row_geometry, ctn_scores,
};
use gam_linalg::faer_ndarray::fast_abt;
use gam_linalg::matrix::DesignMatrix;
use gam_problem::PRIMAL_FEASIBILITY_TOL;
use gam_runtime::resource::{LIBRARY_ROW_CHUNK_TARGET_BYTES, rows_for_target_bytes};
use gam_terms::smooth::TermCollectionPredictionDesign;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use std::collections::HashMap;
use std::ops::Range;

/// Number of latent-z nodes on which the CTM predict input tabulates the
/// response-scale predictive quantile ladder `h⁻¹(z_j | x_i)`. Each ladder row
/// holds the node values and then their exact latent slopes, `2·m = 66`
/// entries, the same per-row budget the 65-node value-only ladder spent. At the
/// resulting step `0.25` the exact-slope cubic Hermite carries
/// `O(Δz⁴·y⁽⁴⁾/384) ≈ 1e-5` relative error for a lognormal response.
pub const TRANSFORMATION_NORMAL_BAND_Z_NODES: usize = 33;

/// Half-width of the latent-z ladder. `Φ(4) ≈ 0.999968`, so every two-sided
/// observation level up to ≈ 0.99993 interpolates strictly inside the ladder;
/// beyond it the band continues affinely at the end node's exact slope (#2600).
pub const TRANSFORMATION_NORMAL_BAND_Z_MAX: f64 = 4.0;

/// The fixed, evenly spaced latent-z ladder shared by the CTM input builder
/// (which tabulates `h⁻¹` on it) and the transformation-normal predictor
/// (which interpolates it to build response-scale observation bands). The CTM
/// predictive is `Y | x = h⁻¹(Z | x)` with `Z ~ N(0,1)`, so the response-scale
/// `p`-quantile is exactly `h⁻¹(Φ⁻¹(p) | x)` — quantiles map through the
/// monotone inverse transform; they are NOT `E[Y|x] ± z·σ` in latent-normal
/// units.
pub(crate) fn transformation_normal_band_z_nodes() -> Array1<f64> {
    Array1::from_shape_fn(TRANSFORMATION_NORMAL_BAND_Z_NODES, |j| {
        -TRANSFORMATION_NORMAL_BAND_Z_MAX
            + 2.0 * TRANSFORMATION_NORMAL_BAND_Z_MAX * (j as f64)
                / ((TRANSFORMATION_NORMAL_BAND_Z_NODES - 1) as f64)
    })
}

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
        let beta = &fit.blocks[0].beta;
        let (p_resp, p_cov) = (chart.p_resp(), design.design.ncols());
        let coefficients = beta
            .view()
            .into_shape_with_order((p_resp, p_cov))
            .map_err(|_| {
                mismatch(format!(
                    "{} coefficients for {p_resp} response and {p_cov} covariate columns",
                    beta.len()
                ))
            })?;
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

    /// Each row's transformation on one grid over the response support. The end
    /// nodes are the support's own ends, where the affine tails start. The table
    /// holds `h`, not the clipped score: a clipped curve has no inverse.
    fn transform_table(&self) -> Result<CtnTransformTable, PredictInputError> {
        let grid = self.bases_at(self.chart.grid().map_err(invalid)?)?;
        let mut h = Array2::<f64>::zeros((self.n(), grid.y.len()));
        let mut h_prime = Array2::<f64>::zeros(h.dim());
        h.axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(h_prime.axis_iter_mut(Axis(0)))
            .enumerate()
            .for_each(|(i, (mut h_row, mut slope_row))| {
                for k in 0..grid.y.len() {
                    let row = self.geometry(i, &grid, k);
                    h_row[k] = row.h;
                    slope_row[k] = row.h_prime;
                }
            });
        CtnTransformTable::new(grid.y, h, h_prime).map_err(invalid)
    }

    /// The latent score of one observed response per row, clipped as the fit
    /// clips its own.
    fn scores(&self, response: &Array1<f64>) -> Result<Array1<f64>, PredictInputError> {
        let observed = self.bases_at(response.clone())?;
        let h = Array1::from_shape_fn(self.n(), |i| self.geometry(i, &observed, i).h);
        ctn_scores(&h).map_err(invalid)
    }

    /// The two quantities that depend on the coefficient covariance: the
    /// posterior-mean correction ([`Self::mean_correction`]) and the predictive
    /// quantile ladder ([`Self::quantile_ladder`]) of every row.
    fn posterior(
        &self,
        covariance: &Array2<f64>,
        quadrature: &CtnPredictiveQuadrature<'_>,
    ) -> Result<(Array1<f64>, Array2<f64>), PredictInputError> {
        let grid = self.bases_at(quadrature.table().grid_y().to_owned())?;
        let nodes = self.bases_at(quadrature.nodes().to_owned())?;
        let curvature = self
            .chart
            .curvature_basis_at(nodes.y.view())
            .map_err(invalid)?;
        let z_nodes = transformation_normal_band_z_nodes();
        let mut correction = Array1::<f64>::zeros(self.n());
        let mut ladder = Array2::<f64>::zeros((self.n(), 2 * z_nodes.len()));
        ladder
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(correction.axis_iter_mut(Axis(0)))
            .enumerate()
            .try_for_each(|(i, (ladder_row, mut correction_row))| {
                let alpha_covariance = ctn_alpha_covariance(
                    covariance,
                    self.covariate_rows.row(i),
                    self.chart.p_resp(),
                );
                correction_row.fill(self.mean_correction(
                    i,
                    &alpha_covariance,
                    quadrature,
                    &nodes,
                    &curvature,
                    &grid,
                ));
                self.quantile_ladder(
                    i,
                    &alpha_covariance,
                    quadrature.table(),
                    &z_nodes,
                    ladder_row,
                )
            })?;
        if let Some((i, value)) = correction.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(invalid(format!(
                "the posterior-mean correction of row {i} is not finite ({value})"
            )));
        }
        Ok((correction, ladder))
    }

    /// The Laplace-order posterior-mean correction to the plug-in CTM mean `E[Y|x]`
    /// (SPEC rule 3: the default prediction is the posterior mean, never the plug-in).
    ///
    /// The CTM transform is affine in the covariate-side coordinates,
    /// `h(y|x; α) = a(y)ᵀα + offset + ε·(y − median)` with `α = ψ(x)ᵀA`, so the
    /// coefficient posterior `vec(A) ~ N(Â, V)` induces `α ~ N(α̂, Σ_α)` with
    /// `Σ_α[k, l] = ψᵀ V[(k, ·), (l, ·)] ψ`. The response-scale posterior mean is
    /// `E_Z E_α[h⁻¹(Z|x; α)]`. To the order of the Laplace approximation itself each
    /// quantile moves by `½tr(Σ_α∇²y)` (see [`ctn_laplace_quantile_correction`]),
    /// and `E_Z[c(h⁻¹(Z))] = ∫ c dF`, so the correction `c(y)` is integrated against
    /// the same predictive measure as the plug-in mean: the quadrature's interior
    /// nodes, plus the two affine tails in closed form. On a tail `h″ = 0` and the
    /// value basis continues linearly, `a(y) = a_b + (y − y_b)·a′_b`, so
    /// `c(y) = a′_bᵀΣ_α a(y)/γ_b²` is affine in `y − y_b` with level `a′_bᵀΣ_α a_b/γ_b²`
    /// and slope `a′_bᵀΣ_α a′_b/γ_b²`, `γ_b` the tail slope.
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
        curvature: &Array2<f64>,
        grid: &ResponseRows,
    ) -> f64 {
        let alpha = self.alpha.row(i);
        let measure = quadrature.row_measure(i);
        let interior: f64 = measure
            .interior
            .iter()
            .enumerate()
            .filter(|(_, weight)| **weight != 0.0)
            .map(|(j, weight)| {
                weight
                    * ctn_laplace_quantile_correction(
                        nodes.value.row(j),
                        nodes.slope.row(j),
                        curvature.row(j),
                        alpha,
                        alpha_covariance.view(),
                        self.geometry(i, nodes, j).h_prime,
                    )
            })
            .sum();
        let tail = |k: usize| {
            let (a, a_prime) = (grid.value.row(k), grid.slope.row(k));
            let sigma_slope = alpha_covariance.dot(&a_prime);
            let gamma_squared = self.geometry(i, grid, k).h_prime.powi(2);
            (
                a.dot(&sigma_slope) / gamma_squared,
                a_prime.dot(&sigma_slope) / gamma_squared,
            )
        };
        let (lower, upper) = (tail(0), tail(grid.y.len() - 1));
        interior
            + measure.lower.expectation(lower.0, lower.1)
            + measure.upper.expectation(upper.0, upper.1)
    }

    /// The response-scale posterior-predictive quantile ladder (SPEC rule 3).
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
    /// Each row holds the quantiles on the fixed latent ladder followed by their
    /// exact latent slopes. A row whose quantiles do not increase is stored as NaN,
    /// and the predictor refuses its bands.
    fn quantile_ladder(
        &self,
        i: usize,
        alpha_covariance: &Array2<f64>,
        table: &CtnTransformTable,
        z_nodes: &Array1<f64>,
        mut ladder: ndarray::ArrayViewMut1<'_, f64>,
    ) -> Result<(), PredictInputError> {
        let mut levels: Vec<(f64, f64)> = z_nodes.iter().map(|&z| (z, 1.0)).collect();
        for _ in 0..2 {
            let inverse: Vec<(f64, f64)> = levels
                .iter()
                .map(|&(level, _)| table.invert_with_slope(i, level))
                .collect();
            let at = self.bases_at(inverse.iter().map(|&(y, _)| y).collect())?;
            let sigma_value = at.value.dot(alpha_covariance);
            for (j, (level, &z)) in levels.iter_mut().zip(z_nodes).enumerate() {
                let variance = at.value.row(j).dot(&sigma_value.row(j));
                let cross = at.slope.row(j).dot(&sigma_value.row(j));
                *level = predictive_level(z, variance, cross * inverse[j].1 * level.1);
            }
        }
        let mut previous = f64::NEG_INFINITY;
        for (j, (level, rate)) in levels.into_iter().enumerate() {
            let (value, slope) = table.invert_with_slope(i, level);
            if !(rate > 0.0 && value > previous) {
                ladder.fill(f64::NAN);
                return Ok(());
            }
            previous = value;
            ladder[j] = value;
            ladder[z_nodes.len() + j] = slope * rate;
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
/// constant, it is never inside `z`, and it is finite at every level. The ladder then
/// reads `s²` once more, at the quantile of that level, and so agrees with the closed
/// form `z = ĥ/√(1 + s²)` to second order in the covariance.
///
/// `half_rate` is half the derivative of `s²` along `z`.
fn predictive_level(z: f64, variance: f64, half_rate: f64) -> (f64, f64) {
    let scale = (1.0 + variance).sqrt();
    (z * scale, (1.0 + variance + z * half_rate) / scale)
}

/// `Σ_α = (I ⊗ ψᵀ) V (I ⊗ ψ)`: the posterior covariance of one row's
/// covariate-side coordinates `α = ψ(x)ᵀA` under `vec(A) ~ N(Â, V)`, in the
/// row-major layout of `vec(A)`.
fn ctn_alpha_covariance(
    covariance: &Array2<f64>,
    covariate_row: ndarray::ArrayView1<'_, f64>,
    p_resp: usize,
) -> Array2<f64> {
    let p_cov = covariate_row.len();
    let mut alpha_covariance = Array2::<f64>::zeros((p_resp, p_resp));
    for k in 0..p_resp {
        for l in k..p_resp {
            let mut acc = 0.0_f64;
            for c in 0..p_cov {
                let psi_c = covariate_row[c];
                if psi_c == 0.0 {
                    continue;
                }
                let row_index = k * p_cov + c;
                for d in 0..p_cov {
                    acc += psi_c * covariance[[row_index, l * p_cov + d]] * covariate_row[d];
                }
            }
            alpha_covariance[[k, l]] = acc;
            alpha_covariance[[l, k]] = acc;
        }
    }
    alpha_covariance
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

/// The default prediction: `offset` carries the plug-in mean `E[Y|x]`,
/// `auxiliary_scalar` its posterior-mean correction, and `auxiliary_matrix` the
/// predictive quantile ladder the observation bands are read from.
///
/// Rows are read in chunks, so that memory does not grow with the table of each
/// row's transformation.
pub(super) fn predict_input(
    model: &FittedModel,
    design: &TermCollectionPredictionDesign,
    offset: &Array1<f64>,
) -> Result<PredictInput, PredictInputError> {
    let offset = design
        .compose_offset(offset.view(), "transformation-normal prediction")
        .map_err(invalid)?;
    let covariance = model
        .unified()
        .and_then(|fit| fit.beta_covariance())
        .ok_or_else(|| missing("coefficient posterior covariance"))?;
    let n = offset.len();
    let mut mean = Array1::<f64>::zeros(n);
    let mut correction = Array1::<f64>::zeros(n);
    let mut ladder = Array2::<f64>::zeros((n, 2 * TRANSFORMATION_NORMAL_BAND_Z_NODES));
    let grid = response_chart(model)?.grid().map_err(invalid)?;
    let chunk = rows_for_target_bytes(LIBRARY_ROW_CHUNK_TARGET_BYTES, 2 * grid.len());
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
        let quadrature = table.predictive_quadrature().map_err(invalid)?;
        let (chunk_correction, chunk_ladder) = rows.posterior(covariance, &quadrature)?;
        mean.slice_mut(s![range.clone()])
            .assign(&conditional_mean(&quadrature)?);
        correction
            .slice_mut(s![range.clone()])
            .assign(&chunk_correction);
        ladder.slice_mut(s![range, ..]).assign(&chunk_ladder);
    }
    Ok(PredictInput {
        design: DesignMatrix::from(Array2::ones((n, 1))),
        offset: mean,
        design_noise: None,
        offset_noise: None,
        auxiliary_scalar: Some(correction),
        auxiliary_matrix: Some(ladder),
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

/// Tabulate the fitted transformation at the supplied covariates.
pub fn build_transformation_normal_quantile_grid(
    model: &FittedModel,
    data: ndarray::ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    offset: &Array1<f64>,
) -> Result<TransformationNormalQuantileGrid, String> {
    require_transformation_normal(model)?;
    let design = prediction_design(model, data, col_map, training_headers)?;
    let offset = design
        .compose_offset(offset.view(), "transformation-normal generation")
        .map_err(invalid)?;
    let table = CtnRows::new(model, &design, &offset, 0..offset.len())?.transform_table()?;
    let conditional_mean = conditional_mean(&table.predictive_quadrature()?)?;
    Ok(TransformationNormalQuantileGrid {
        table,
        conditional_mean,
    })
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
) -> Result<Array1<f64>, String> {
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
        ))
        .into());
    }
    let rows = CtnRows::new(model, &design, &offset, 0..offset.len())?;
    Ok(rows.scores(response)?)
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
}
