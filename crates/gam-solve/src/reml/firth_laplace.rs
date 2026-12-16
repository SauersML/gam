//! The Laplace criterion of a Jeffreys-penalized fit, relative to the unpenalized curvature.
//!
//! The inner mode minimizes `F = −ℓ + ½βᵀSβ − Φ`, whose curvature is `H_F = H₀ − H_φ` with
//! `H₀ = XᵀWX + S`. The next order of the Laplace expansion about the mode completes `½log|H_F|`
//! to `½log|H₀|` and a remainder that no longer reads `H_F`:
//!
//! ```text
//!   V = F(β̂) + ½log|H₀| − ½log|S|₊ + R
//!   R = −¼Σ w''m a + ¼Σ w'z_R + ⅛Σ d a² − 1/12 Σ c z_P − ⅛|q|²
//! ```
//!
//! `yᵢ` whitens row `i` by `H₀` and `uᵢ` whitens it by the Fisher information, `a = |y|²`,
//! `m = |u|²`, `q = Σ c a y`, `σ_P = ((YYᵀ)∘(YYᵀ))(c∘Y)`, `σ_R = ((UUᵀ)∘(UUᵀ))(w'∘Y)`,
//! `z_P = σ_P·y` and `z_R = σ_R·y`. `c, d, e, f` are the `η`-derivatives of the observed weight
//! `W`, and primes are those of the Fisher weight `w`.
//!
//! `R` is a function of `(X, η, S)` alone. Its derivatives read it through the slopes `∂R/∂Y` and
//! `∂R/∂U`: the gradient pulls them back once for every direction, and the Hessian moves them
//! once along each direction.

use super::firth::{
    FirthDenseOperator, JeffreysMotion, RowMotion, WhitenedRows, hadamard_gram_apply, inner,
    row_dot, scaled_rows,
};
use super::hyper::TauGeometry;
use super::reml_outer_engine::{DenseSpectralOperator, PenaltyCoordinate};
use super::*;
use gam_linalg::faer_ndarray::{fast_ab, fast_abt, fast_atb, fast_atv, fast_av};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::sync::OnceLock;

/// `W` and its `η`-derivatives at the mode. `f = ∂⁴W/∂η⁴` enters the outer Hessian alone.
pub(crate) struct ObservedWeightJets {
    pub(crate) w: Array1<f64>,
    pub(crate) c: Array1<f64>,
    pub(crate) d: Array1<f64>,
    pub(crate) e: Array1<f64>,
    pub(crate) f: Option<Array1<f64>>,
}

pub(crate) struct FirthLaplace {
    jeffreys: Arc<FirthDenseOperator>,
    /// `Y`, with the weights `W, c, d`.
    observed: WhitenedRows,
    e: Array1<f64>,
    f: Option<Array1<f64>>,
    a: Array1<f64>,
    q: Array1<f64>,
    /// `y·q`.
    yq: Array1<f64>,
    sigma_p: Array2<f64>,
    sigma_r: Array2<f64>,
    value: f64,
    /// The design-moving coordinates that follow the smoothing parameters in `θ`.
    moving: OnceLock<Arc<TauGeometry>>,
}

/// The derivatives of `R(β̂(θ), θ)` over `θ = (ρ, ψ)`.
pub(crate) struct FirthLaplaceDerivatives {
    pub(crate) gradient: Array1<f64>,
    /// `∂R/∂β`.
    pub(crate) beta_slope: Array1<f64>,
    /// Every second derivative except `∂R/∂β·β̈`; present on a second-order request.
    pub(crate) pairs: Option<Array2<f64>>,
}

/// The total motion `(Ẋ, η̇, Ṡ)` of one outer coordinate, `η̇ = Ẋβ̂ − Xv`.
struct Direction<'a> {
    x: Option<&'a Arc<Array2<f64>>>,
    eta: Array1<f64>,
    penalty: &'a Array2<f64>,
}

/// `∂R/∂Y` of one set of whitened rows, with what pulling it back to `(X, η, S)` reads.
struct RowSlope<'a> {
    of: &'a WhitenedRows,
    slope: Array2<f64>,
    /// `P = Yᵀ∂R/∂Y`, symmetric because no rotation of the whitened rows moves `R`.
    moment: Array2<f64>,
    /// `YP`.
    rotated: Array2<f64>,
    /// `−½diag(YPYᵀ)`, the slope in the weight.
    weight: Array1<f64>,
}

impl<'a> RowSlope<'a> {
    fn new(of: &'a WhitenedRows, slope: Array2<f64>) -> Self {
        let moment = fast_atb(&of.rows, &slope);
        let rotated = fast_ab(&of.rows, &moment);
        let weight = row_dot(&rotated, &of.rows) * -0.5;
        Self { of, slope, moment, rotated, weight }
    }

    /// The slope in the design, `diag(r)(∂R/∂Y − diag(w)YP)Fᵀ`.
    fn design(&self) -> Array2<f64> {
        let rows = &self.slope - &scaled_rows(&self.rotated, &self.of.weight[0]);
        let pulled = fast_abt(&rows, &self.of.factor);
        match &self.of.scale {
            Some(scale) => scaled_rows(&pulled, scale),
            None => pulled,
        }
    }

    /// The second derivative along `a` and `b` at a fixed slope, without what `Ẍ`, `η̈` and `S̈`
    /// contribute.
    fn curvature(&self, a: &RowMotion, b: &RowMotion) -> f64 {
        let [w, w1, w2] = &self.of.weight;
        let mut sum = 0.75 * inner(&self.moment, &fast_ab(&a.gram, &b.gram))
            + (w2 * &a.eta * &b.eta).dot(&self.weight);
        for (moving, other) in [(a, b), (b, a)] {
            if let Some(design) = &moving.design {
                sum -= 0.5 * inner(&self.slope, &fast_ab(design, &other.gram));
                sum -= row_dot(&self.rotated, design).dot(&(w1 * &other.eta));
            }
        }
        if let (Some(design_a), Some(design_b)) = (&a.design, &b.design) {
            sum -= row_dot(&fast_ab(design_a, &self.moment), design_b).dot(w);
        }
        sum
    }
}

/// `R`'s slopes in what it reads directly: the whitened rows, and `η` through the weights.
struct Slopes {
    rows: Array2<f64>,
    fisher_rows: Array2<f64>,
    eta: Array1<f64>,
}

impl FirthLaplace {
    /// `h0` is the operator the criterion prices `log|H₀|` with, so `R` is read on the span that
    /// determinant ranges over.
    pub(crate) fn new(
        jeffreys: Arc<FirthDenseOperator>,
        h0: &DenseSpectralOperator,
        jets: ObservedWeightJets,
    ) -> Result<Self, EstimationError> {
        let ObservedWeightJets { w, c, d, e, f } = jets;
        let active: Vec<usize> = (0..h0.active_mask.len()).filter(|&j| h0.active_mask[j]).collect();
        let factor = h0.w_factor.select(Axis(1), &active);
        let rows = fast_ab(jeffreys.x(), &factor);
        let a = row_dot(&rows, &rows);
        let q = fast_atv(&rows, &(&c * &a));
        let yq = fast_av(&rows, &q);
        let sigma_p = hadamard_gram_apply(&rows, &rows, &scaled_rows(&rows, &c), None);
        let sigma_r = fast_ab(jeffreys.score_design(), &factor);

        let [_, w1, w2] = &jeffreys.fisher.weight;
        let value = 0.25 * (w1.dot(&row_dot(&sigma_r, &rows)) - (w2 * &jeffreys.leverage).dot(&a))
            + 0.125 * ((&d * &a).dot(&a) - q.dot(&q))
            - c.dot(&row_dot(&sigma_p, &rows)) / 12.0;
        if !value.is_finite() {
            crate::bail_invalid_estim!("the Firth Laplace remainder is not finite ({value})");
        }
        Ok(Self {
            observed: WhitenedRows { rows, factor, scale: None, weight: [w, c, d] },
            jeffreys,
            e,
            f,
            a,
            q,
            yq,
            sigma_p,
            sigma_r,
            value,
            moving: OnceLock::new(),
        })
    }

    /// `R`.
    pub(crate) fn value(&self) -> f64 {
        self.value
    }

    pub(crate) fn jeffreys_logdet(&self) -> f64 {
        self.jeffreys.jeffreys_logdet()
    }

    /// Declare the design-moving coordinates of this evaluation.
    pub(super) fn move_design(&self, geometry: Arc<TauGeometry>) -> Result<(), EstimationError> {
        self.moving.set(geometry).map_err(|_| {
            EstimationError::LayoutError(
                "one evaluation declared its design-moving coordinates twice".to_string(),
            )
        })
    }

    fn slopes(&self, tau: &Array2<f64>) -> Slopes {
        let (y, u) = (&self.observed.rows, &self.jeffreys.fisher.rows);
        let [_, c, d] = &self.observed.weight;
        let [_, w1, w2] = &self.jeffreys.fisher.weight;
        let (a, m, w3) = (&self.a, &self.jeffreys.leverage, &self.jeffreys.w3);

        let mut rows = scaled_rows(y, &(self.row_weight() * 0.5));
        rows += &scaled_rows(&self.sigma_r, &(w1 * 0.5));
        rows -= &scaled_rows(&self.sigma_p, &(c * 0.5));
        subtract_outer(&mut rows, &(c * a * 0.25), &self.q);
        let fisher_rows = scaled_rows(tau, w1) - scaled_rows(u, &(w2 * a * 0.5));

        let z_p = row_dot(&self.sigma_p, y);
        let z_r = row_dot(&self.sigma_r, y);
        let eta = (z_r * w2 - m * a * w3 * 0.5) * 0.5 + a * a * &self.e * 0.125
            - (z_p / 6.0 + a * &self.yq * 0.25) * d;
        Slopes { rows, fisher_rows, eta }
    }

    /// `d a − c(y·q) − w''m`.
    fn row_weight(&self) -> Array1<f64> {
        let [_, c, d] = &self.observed.weight;
        d * &self.a - c * &self.yq - &self.jeffreys.fisher.weight[2] * &self.jeffreys.leverage
    }

    /// The derivative of [`Self::slopes`] along one direction.
    fn slope_motion(
        &self,
        tau: &Array2<f64>,
        observed: &RowMotion,
        fisher: &RowMotion,
        f: &Array1<f64>,
    ) -> Slopes {
        let (y, u) = (&self.observed.rows, &self.jeffreys.fisher.rows);
        let (y_dot, u_dot, eta) = (&observed.rows, &fisher.rows, &observed.eta);
        let [_, c, d] = &self.observed.weight;
        let [_, w1, w2] = &self.jeffreys.fisher.weight;
        let (a, m, q, yq, e) = (&self.a, &self.jeffreys.leverage, &self.q, &self.yq, &self.e);
        let (w3, w4) = (&self.jeffreys.w3, &self.jeffreys.w4);
        let (c_dot, d_dot, w1_dot, w2_dot) = (d * eta, e * eta, w2 * eta, w3 * eta);

        let a_dot = row_dot(y, y_dot) * 2.0;
        let m_dot = row_dot(u, u_dot) * 2.0;
        let ca = c * a;
        let ca_dot = &c_dot * a + c * &a_dot;
        let q_dot = fast_atv(y_dot, &ca) + fast_atv(y, &ca_dot);
        let yq_dot = fast_av(y_dot, q) + fast_av(y, &q_dot);
        let moved = |scale: &Array1<f64>,
                     scale_dot: &Array1<f64>,
                     rows: &Array2<f64>,
                     rows_dot: &Array2<f64>| {
            scaled_rows(rows, scale_dot) + scaled_rows(rows_dot, scale)
        };
        let sigma_p_dot = hadamard_gram_apply(
            y,
            y,
            &scaled_rows(y, c),
            Some([y_dot, y_dot, &moved(c, &c_dot, y, y_dot)]),
        );
        let sigma_r_dot = hadamard_gram_apply(
            u,
            u,
            &scaled_rows(y, w1),
            Some([u_dot, u_dot, &moved(w1, &w1_dot, y, y_dot)]),
        );
        let tau_dot = hadamard_gram_apply(
            u,
            y,
            &scaled_rows(u, w1),
            Some([u_dot, y_dot, &moved(w1, &w1_dot, u, u_dot)]),
        );

        let row_weight = self.row_weight();
        let row_weight_dot =
            &d_dot * a + d * &a_dot - &c_dot * yq - c * &yq_dot - &w2_dot * m - w2 * &m_dot;
        let mut rows = moved(&row_weight, &row_weight_dot, y, y_dot);
        rows += &moved(w1, &w1_dot, &self.sigma_r, &sigma_r_dot);
        rows -= &moved(c, &c_dot, &self.sigma_p, &sigma_p_dot);
        rows *= 0.5;
        subtract_outer(&mut rows, &(&ca_dot * 0.25), q);
        subtract_outer(&mut rows, &(&ca * 0.25), &q_dot);
        let fisher_rows = moved(w1, &w1_dot, tau, &tau_dot)
            - moved(&(w2 * a * 0.5), &((&w2_dot * a + w2 * &a_dot) * 0.5), u, u_dot);

        let z_p = row_dot(&self.sigma_p, y);
        let z_r = row_dot(&self.sigma_r, y);
        let z_p_dot = row_dot(&sigma_p_dot, y) + row_dot(&self.sigma_p, y_dot);
        let z_r_dot = row_dot(&sigma_r_dot, y) + row_dot(&self.sigma_r, y_dot);
        let eta = ((z_r_dot * w2 + z_r * &w2_dot)
            - ((&m_dot * a + m * &a_dot) * w3 + m * a * w4 * eta) * 0.5)
            * 0.5
            + (a * &a_dot * e * 2.0 + a * a * f * eta) * 0.125
            - (z_p_dot / 6.0 + (&a_dot * yq + a * &yq_dot) * 0.25) * d
            - (z_p / 6.0 + a * yq * 0.25) * &d_dot;
        Slopes { rows, fisher_rows, eta }
    }

    /// The derivatives along the smoothing parameters of `penalties` and the declared
    /// design-moving coordinates, for the mode responses `v = −β̇` over both.
    pub(crate) fn derivatives(
        &self,
        penalties: &[PenaltyCoordinate],
        lambdas: &[f64],
        modes: &[&Array1<f64>],
        second_order: bool,
    ) -> Result<FirthLaplaceDerivatives, String> {
        let x = self.jeffreys.x();
        let p = x.ncols();
        let k = penalties.len();
        let geometry = self.moving.get();
        let moving: &[_] = match geometry {
            Some(geometry) => &geometry.directions,
            None => &[],
        };
        if lambdas.len() != k || modes.len() != k + moving.len() {
            return Err(format!(
                "the Firth Laplace remainder moves along {k} smoothing and {} design-moving \
                 coordinates, but got {} smoothing strengths and {} mode responses",
                moving.len(),
                lambdas.len(),
                modes.len()
            ));
        }
        let penalty_drifts: Vec<Array2<f64>> = penalties
            .iter()
            .zip(lambdas)
            .map(|(penalty, &lambda)| {
                let (block, start, end) = penalty.scaled_block_local(lambda);
                let mut drift = Array2::zeros((p, p));
                drift.slice_mut(s![start..end, start..end]).assign(&block);
                drift
            })
            .collect();
        let directions: Vec<Direction<'_>> = penalty_drifts
            .iter()
            .map(|penalty| (None, None, penalty))
            .chain(moving.iter().map(|tau| (tau.rows.as_ref(), Some(&tau.eta_tau), &tau.s_tau)))
            .zip(modes)
            .map(|((rows, eta_fixed, penalty), mode)| {
                let mut eta = fast_av(x, *mode) * -1.0;
                if let Some(fixed) = eta_fixed {
                    eta += fixed;
                }
                Direction { x: rows, eta, penalty }
            })
            .collect();

        let (y, u) = (&self.observed.rows, &self.jeffreys.fisher.rows);
        let [_, w1, _] = &self.jeffreys.fisher.weight;
        let tau = hadamard_gram_apply(u, y, &scaled_rows(u, w1), None);
        let slopes = self.slopes(&tau);
        let observed = RowSlope::new(&self.observed, slopes.rows);
        let fisher = RowSlope::new(&self.jeffreys.fisher, slopes.fisher_rows);
        let eta_slope =
            slopes.eta + &self.observed.weight[1] * &observed.weight + w1 * &fisher.weight;
        let factor = &self.observed.factor;
        let penalty_slope = fast_abt(&fast_ab(factor, &observed.moment), factor) * -0.5;
        let design_slope = (!moving.is_empty()).then(|| observed.design() + fisher.design());
        let along = |x: Option<&Array2<f64>>,
                     eta: Option<&Array1<f64>>,
                     penalty: Option<&Array2<f64>>| {
            eta.map_or(0.0, |eta| eta_slope.dot(eta))
                + penalty.map_or(0.0, |penalty| inner(&penalty_slope, penalty))
                + x.zip(design_slope.as_ref()).map_or(0.0, |(x, slope)| inner(slope, x))
        };

        let gradient = directions
            .iter()
            .map(|to| along(to.x.map(|x| &**x), Some(&to.eta), Some(to.penalty)))
            .collect();
        let pairs = second_order
            .then(|| -> Result<Array2<f64>, String> {
                let f = self
                    .f
                    .as_ref()
                    .ok_or("the Firth Laplace remainder was built without its fourth weight jet")?;
                let motions: Vec<(RowMotion, RowMotion)> = directions
                    .iter()
                    .map(|to| {
                        let x = to.x.map(|x| &**x);
                        (
                            self.observed.motion(x, to.eta.clone(), Some(to.penalty)),
                            self.jeffreys.fisher.motion(x, to.eta.clone(), None),
                        )
                    })
                    .collect();
                let columns: Vec<Vec<f64>> = (0..motions.len())
                    .into_par_iter()
                    .map(|j| {
                        gam_problem::with_nested_parallel(|| {
                            let (observed_j, fisher_j) = &motions[j];
                            let moved = self.slope_motion(&tau, observed_j, fisher_j, f);
                            motions[..=j]
                                .iter()
                                .map(|(observed_i, fisher_i)| {
                                    inner(&moved.rows, &observed_i.rows)
                                        + inner(&moved.fisher_rows, &fisher_i.rows)
                                        + moved.eta.dot(&observed_i.eta)
                                        + observed.curvature(observed_i, observed_j)
                                        + fisher.curvature(fisher_i, fisher_j)
                                })
                                .collect()
                        })
                    })
                    .collect();
                let mut pairs = Array2::<f64>::zeros((motions.len(), motions.len()));
                for (j, column) in columns.iter().enumerate() {
                    for (i, &moved) in column.iter().enumerate() {
                        let fixed = match (i.checked_sub(k), j.checked_sub(k), geometry) {
                            (Some(row), Some(col), Some(geometry)) => {
                                let second = geometry.second(row, col);
                                let second_x = second.x.as_ref().map(|x| x.materialize());
                                let mut eta = second_x
                                    .as_ref()
                                    .map_or_else(|| Array1::zeros(x.nrows()), |x| {
                                        fast_av(x, &geometry.beta)
                                    });
                                eta -= &geometry.forward(row, modes[j])?;
                                eta -= &geometry.forward(col, modes[i])?;
                                along(second_x.as_ref(), Some(&eta), second.s.as_ref())
                            }
                            (None, Some(col), Some(geometry)) => {
                                let eta = geometry.forward(col, modes[i])? * -1.0;
                                let penalty = geometry.penalty_partials[col][i].as_ref();
                                along(None, Some(&eta), None)
                                    + lambdas[i] * along(None, None, penalty)
                            }
                            _ if i == j => along(None, None, Some(&penalty_drifts[i])),
                            _ => 0.0,
                        };
                        pairs[[i, j]] = moved + fixed;
                        pairs[[j, i]] = moved + fixed;
                    }
                }
                Ok(pairs)
            })
            .transpose()?;
        Ok(FirthLaplaceDerivatives {
            gradient,
            beta_slope: fast_atv(x, &eta_slope),
            pairs,
        })
    }

    /// What the inner curvature `H_F = H₀ − H_φ` adds to the right-hand side of the second mode
    /// response beside `H₀`'s own motion: `−(D_jH_φ)v_i − (∂_iH_φ)v_j`, with `D_j` along the total
    /// motion of coordinate `j` and `∂_i` at a fixed mode.
    pub(crate) fn mode_response_rhs(
        &self,
        ext_i: Option<usize>,
        ext_j: Option<usize>,
        v_i: &Array1<f64>,
        v_j: &Array1<f64>,
    ) -> Result<Array1<f64>, String> {
        let geometry = match (ext_i.or(ext_j), self.moving.get()) {
            (Some(index), None) => {
                return Err(format!("design-moving coordinate {index} was not declared"));
            }
            (_, geometry) => geometry,
        };
        let jeffreys = &self.jeffreys;
        let x_j = fast_av(jeffreys.x(), v_j);
        // `H_φ·v` is the score's derivative along `η̇ = Xv`.
        let image = |v: &Array1<f64>, x_v: Array1<f64>, along: &JeffreysMotion, ext: Option<usize>| {
            let eta = ext
                .zip(geometry)
                .map(|(ext, geometry)| geometry.forward(ext, v))
                .transpose()?;
            let probe = jeffreys.motion(None, x_v);
            Ok::<_, String>(jeffreys.curvature(&probe, along, None, eta.as_ref()).1)
        };
        let direction = |ext: Option<usize>| {
            ext.zip(geometry).map(|(ext, geometry)| &geometry.directions[ext])
        };
        let total = match direction(ext_j) {
            Some(tau) => jeffreys.motion(tau.rows.as_ref(), &tau.eta_tau - &x_j),
            None => jeffreys.motion(None, &x_j * -1.0),
        };
        let mut rhs = image(v_i, fast_av(jeffreys.x(), v_i), &total, ext_j)? * -1.0;
        if let Some(fixed) = direction(ext_i).and_then(|tau| tau.jeffreys.as_ref()) {
            rhs -= &image(v_j, x_j, fixed, ext_i)?;
        }
        Ok(rhs)
    }
}

/// `M ← M − u vᵀ`.
fn subtract_outer(matrix: &mut Array2<f64>, u: &Array1<f64>, v: &Array1<f64>) {
    for (mut row, &scale) in matrix.rows_mut().into_iter().zip(u) {
        row.scaled_add(-scale, v);
    }
}
