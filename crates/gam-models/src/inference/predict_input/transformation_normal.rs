//! Response-scale prediction from a saved transformation-normal model.
//!
//! `h(Y | x) ~ N(0, 1)` with `h(· | x)` increasing, so every prediction is a
//! question about `h` at the given covariate rows. [`CtnRows`] reads the saved
//! model once for those rows and answers all of them.

use super::{PredictInputError, prediction_design};
use crate::inference::model::{FittedModel, PredictModelClass};
use crate::inference::predict_io::PredictInput;
use crate::transformation_normal::{
    CtnPredictiveQuadrature, CtnResponseChart, CtnRowGeometry, CtnTransformTable,
    ctn_laplace_quantile_correction, ctn_row_geometry, ctn_scores,
};
use gam_linalg::faer_ndarray::fast_abt;
use gam_linalg::matrix::DesignMatrix;
use gam_runtime::resource::{LIBRARY_ROW_CHUNK_TARGET_BYTES, rows_for_target_bytes};
use gam_terms::smooth::TermCollectionPredictionDesign;
use ndarray::{Array1, Array2, ArrayView1, Axis, s};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use std::collections::HashMap;
use std::ops::Range;

/// Nodes of the response grid a transformation is tabulated on.
const GRID: usize = 257;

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
        let chart = model
            .transformation_chart
            .as_ref()
            .ok_or_else(|| missing("response chart"))?;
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
            alpha: fast_abt(&covariate_rows, &coefficients),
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
            self.offset[i] + self.chart.floor(at.y[k]),
        )
    }

    /// Each row's transformation on one grid over the response support. The end
    /// nodes are the support's own ends, where the affine tails start. The table
    /// holds `h`, not the clipped score: a clipped curve has no inverse.
    fn transform_table(&self) -> Result<CtnTransformTable, PredictInputError> {
        let (y_lo, y_hi) = self.chart.support().map_err(invalid)?;
        let grid = self.bases_at(Array1::from_shape_fn(GRID, |k| {
            if k == GRID - 1 {
                y_hi
            } else {
                y_lo + (y_hi - y_lo) * (k as f64) / ((GRID - 1) as f64)
            }
        }))?;
        let mut h = Array2::<f64>::zeros((self.n(), GRID));
        let mut h_prime = Array2::<f64>::zeros((self.n(), GRID));
        h.axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(h_prime.axis_iter_mut(Axis(0)))
            .enumerate()
            .for_each(|(i, (mut h_row, mut slope_row))| {
                for k in 0..GRID {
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
            .for_each(|(i, (ladder_row, mut correction_row))| {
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
                self.quantile_ladder(i, &alpha_covariance, &grid, &z_nodes, ladder_row);
            });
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
    /// Under the coefficient posterior `α ~ N(α̂, Σ_α)` the transform at a fixed
    /// response is Gaussian, `h(t; α) ~ N(ĥ(t), s²(t))`, so the predictive CDF of
    /// `Y | x` has the closed form `F(t|x) = E_α Φ(h(t; α)) = Φ(g(t))` with
    /// `g(t) = ĥ(t)/√(1 + s²(t))`. Its `p`-quantile is `g⁻¹(Φ⁻¹(p)|x)`; at `s² = 0` it
    /// is the plug-in quantile, and coefficient uncertainty only widens a band.
    ///
    /// Each row holds `g⁻¹(z_j|x)` on the fixed latent ladder followed by the exact
    /// latent slopes `1/g′`. Inside the fitted support `g` is tabulated on the
    /// transform table's grid and inverted on its Hermite interpolant; past each
    /// boundary knot the exterior is closed form ([`CtnPredictiveTail`]).
    ///
    /// The Gaussian puts mass on transform slopes the monotone likelihood forbids, so
    /// two things can fail to exist, and each is published in the row rather than
    /// papered over:
    /// * `g` saturates at `±γ/√v` in each exterior, so a latent level at or past that
    ///   limit is never reached. Its quantile is `±∞`, stored as such.
    /// * If `g` is not strictly increasing, `Φ(g)` is not a distribution function and
    ///   the row has no quantiles. The whole row is stored as NaN.
    ///
    /// The predictor refuses a band that reads either, naming which.
    fn quantile_ladder(
        &self,
        i: usize,
        alpha_covariance: &Array2<f64>,
        grid: &ResponseRows,
        z_nodes: &Array1<f64>,
        mut ladder: ndarray::ArrayViewMut1<'_, f64>,
    ) {
        ladder.fill(f64::NAN);
        let last = grid.y.len() - 1;
        let sigma_value = grid.value.dot(alpha_covariance);
        let tail = |k: usize| {
            let row = self.geometry(i, grid, k);
            let slope = grid.slope.row(k);
            CtnPredictiveTail {
                level: row.h,
                slope: row.h_prime,
                variance: grid.value.row(k).dot(&sigma_value.row(k)),
                cross: slope.dot(&sigma_value.row(k)),
                slope_variance: slope.dot(&alpha_covariance.dot(&slope)),
            }
        };
        let (lower, upper) = (tail(0), tail(last));
        if !(lower.increases_towards(-1.0) && upper.increases_towards(1.0)) {
            return;
        }
        let mut latent = Array2::<f64>::zeros((1, last + 1));
        let mut latent_slope = Array2::<f64>::zeros((1, last + 1));
        for k in 0..=last {
            let row = self.geometry(i, grid, k);
            let scale = 1.0 + grid.value.row(k).dot(&sigma_value.row(k));
            let cross = grid.slope.row(k).dot(&sigma_value.row(k));
            latent[[0, k]] = row.h / scale.sqrt();
            latent_slope[[0, k]] =
                row.h_prime / scale.sqrt() - row.h * cross / (scale * scale.sqrt());
        }
        let (g_lo, g_hi) = (latent[[0, 0]], latent[[0, last]]);
        let Ok(interior) = CtnTransformTable::new(grid.y.clone(), latent, latent_slope) else {
            return;
        };
        for (j, &z) in z_nodes.iter().enumerate() {
            let (value, slope) = if z < g_lo {
                match lower.root(z, -1.0) {
                    Some(d) if z > lower.limit(-1.0) => {
                        (grid.y[0] + d, 1.0 / lower.latent_slope(d))
                    }
                    _ => (f64::NEG_INFINITY, f64::INFINITY),
                }
            } else if z > g_hi {
                match upper.root(z, 1.0) {
                    Some(d) if z < upper.limit(1.0) => {
                        (grid.y[last] + d, 1.0 / upper.latent_slope(d))
                    }
                    _ => (f64::INFINITY, f64::INFINITY),
                }
            } else {
                interior.invert_with_slope(0, z)
            };
            ladder[j] = value;
            ladder[z_nodes.len() + j] = slope;
        }
    }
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

/// One affine exterior of the posterior-predictive latent
/// `g(t) = ĥ(t)/√(1 + s²(t))`, `s²(t) = a(t)ᵀΣ_α a(t)`.
///
/// Past a boundary knot `y_b` the response basis continues affinely, so with
/// `d = t − y_b` the plug-in transform is `ĥ_b + γ·d` and the transform's
/// posterior variance is the exact quadratic `s_b² + 2c·d + v·d²`, with
/// `γ = h′(y_b)`, `c = a′ᵀΣ_α a` and `v = a′ᵀΣ_α a′` read at the knot.
#[derive(Debug)]
struct CtnPredictiveTail {
    level: f64,
    slope: f64,
    variance: f64,
    cross: f64,
    slope_variance: f64,
}

impl CtnPredictiveTail {
    fn scale(&self, d: f64) -> f64 {
        1.0 + self.variance + d * (2.0 * self.cross + d * self.slope_variance)
    }

    /// `g′(d) = N(d)/(1 + s²(d))^{3/2}`, whose numerator is linear:
    /// `N(d) = γ(1 + s_b²) − ĥ_b·c + d·(γ·c − ĥ_b·v)`.
    fn latent_slope(&self, d: f64) -> f64 {
        let scale = self.scale(d);
        self.numerator(d) / (scale * scale.sqrt())
    }

    fn numerator(&self, d: f64) -> f64 {
        self.slope * (1.0 + self.variance) - self.level * self.cross
            + d * (self.slope * self.cross - self.level * self.slope_variance)
    }

    /// Whether `g` increases strictly on the half-line `d·direction ≥ 0`. The
    /// numerator is linear, so it stays positive there exactly when it is
    /// positive at the knot and does not decrease towards the far end.
    fn increases_towards(&self, direction: f64) -> bool {
        let rate = self.slope * self.cross - self.level * self.slope_variance;
        self.numerator(0.0) > 0.0 && rate * direction >= 0.0
    }

    /// `lim g(d)` as `d → direction·∞`: `direction·γ/√v`, and unbounded when the
    /// tail slope carries no posterior variance (then `c = 0` as well, by
    /// Cauchy–Schwarz, and `g` is affine).
    fn limit(&self, direction: f64) -> f64 {
        if self.slope_variance > 0.0 {
            direction * self.slope / self.slope_variance.sqrt()
        } else {
            direction * f64::INFINITY
        }
    }

    /// The `d` on the half-line `d·direction ≥ 0` with `g(d) = z`, on a tail where
    /// `g` is strictly increasing. Squaring `ĥ_b + γd = z·√(1 + s²(d))` gives
    /// `A·d² + 2B·d + C = 0` with `A = γ² − z²v`, `B = ĥ_b·γ − z²c` and
    /// `C = ĥ_b² − z²(1 + s_b²)`; of its real roots, the crossing is the one on the
    /// half-line whose transform has the sign of `z`.
    fn root(&self, z: f64, direction: f64) -> Option<f64> {
        let z2 = z * z;
        let a = self.slope * self.slope - z2 * self.slope_variance;
        let b = self.level * self.slope - z2 * self.cross;
        let c = self.level * self.level - z2 * (1.0 + self.variance);
        let candidates = if a == 0.0 {
            if b == 0.0 {
                Vec::new()
            } else {
                vec![-c / (2.0 * b)]
            }
        } else {
            let discriminant = b * b - a * c;
            if discriminant < 0.0 {
                Vec::new()
            } else {
                // Stable pair: q = −(B + sign(B)·√D), roots q/A and C/q.
                let q = -(b + b.signum() * discriminant.sqrt());
                if q == 0.0 {
                    vec![-b / a]
                } else {
                    vec![q / a, c / q]
                }
            }
        };
        candidates
            .into_iter()
            .find(|&d| d * direction >= 0.0 && (self.level + self.slope * d) * z >= 0.0)
    }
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
    let chunk = rows_for_target_bytes(LIBRARY_ROW_CHUNK_TARGET_BYTES, 2 * GRID);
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

    /// `g(d) = (ĥ_b + γd)/√(1 + s²(d))`, the latent the tail's root and slope
    /// describe.
    fn latent(tail: &CtnPredictiveTail, d: f64) -> f64 {
        (tail.level + tail.slope * d) / tail.scale(d).sqrt()
    }

    /// A tail whose `g` increases towards `+∞` and saturates at `γ/√v = 5.657`,
    /// while its numerator turns negative towards `−∞`.
    fn saturating_tail() -> CtnPredictiveTail {
        CtnPredictiveTail {
            level: 1.2,
            slope: 0.8,
            variance: 0.3,
            cross: 0.05,
            slope_variance: 0.02,
        }
    }

    #[test]
    fn predictive_tail_root_solves_the_closed_form_latent() {
        let tail = saturating_tail();
        assert!(tail.increases_towards(1.0));
        assert!(!tail.increases_towards(-1.0));
        let limit = tail.limit(1.0);
        assert!((limit - 0.8 / 0.02_f64.sqrt()).abs() < 1e-12);
        for &z in &[1.5_f64, 3.0, 5.0] {
            let d = tail.root(z, 1.0).expect("a level below the limit is attained");
            assert!(d >= 0.0, "z={z}: root {d} left the half-line");
            assert!(
                (latent(&tail, d) - z).abs() <= 1e-12 * (1.0 + z),
                "z={z}: g({d}) = {} is not the level",
                latent(&tail, d)
            );
            let h = 1e-5;
            let central = (latent(&tail, d + h) - latent(&tail, d - h)) / (2.0 * h);
            assert!(
                (tail.latent_slope(d) - central).abs() <= 1e-6 * central.abs().max(1.0),
                "z={z}: g' = {} against the central difference {central}",
                tail.latent_slope(d)
            );
        }
        assert!(
            tail.root(6.0, 1.0).is_none(),
            "a level past the saturation limit has no crossing"
        );
    }

    #[test]
    fn predictive_tail_without_slope_variance_is_affine_and_unbounded() {
        let tail = CtnPredictiveTail {
            level: -0.4,
            slope: 1.5,
            variance: 0.25,
            cross: 0.0,
            slope_variance: 0.0,
        };
        assert!(tail.limit(1.0).is_infinite() && tail.limit(-1.0).is_infinite());
        for &(z, direction) in &[(2.0_f64, 1.0_f64), (-3.0, -1.0)] {
            let d = tail.root(z, direction).expect("an affine latent reaches every level");
            let expected = (z * 1.25_f64.sqrt() + 0.4) / 1.5;
            assert!(
                (d - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                "z={z}: root {d} against {expected}"
            );
        }
    }
}
