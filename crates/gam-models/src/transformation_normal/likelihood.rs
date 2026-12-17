//! Every derivative of the CTN log-likelihood.
//!
//! A row's negative log-likelihood is `w (½h² − ln q)` with `q = h'`. Both `h`
//! and `q` are linear in the coefficient matrix `A`:
//!
//! ```text
//! h = r·Aψ + const,     q = m·Aψ + ε,
//! ```
//!
//! with `r` the response value row, `m` the response slope row and `ψ` the
//! covariate row. A derivative in `A` therefore appends a factor `r ⊗ ψ` or
//! `m ⊗ ψ`, and a derivative in a covariate hyperparameter replaces `ψ` by its
//! own derivative. What is left of each derivative is a scalar per row, and two
//! contractions turn those scalars into arrays:
//!
//! * [`TransformationNormalFamily::contract`] for vectors, `Σ (a r + b m) ⊗ x`;
//! * [`ResponseWindows::gram`] for matrices, `Σ b bᵀ ⊗ X`.
//!
//! Below, `d_k` is the k-th derivative of `−w ln q` ([`RowQuantities::barrier`]),
//! and subscripts are directions: `h_i = r·A ∂_iψ`, `q_u = m·Uψ`, and so on.

use super::*;
use gam_problem::EvalMode;
use gam_runtime::resource::RayonSafeOnce;

/// Rates of `h` and of `h'` at every row along one direction.
pub(crate) struct RowRates {
    pub(crate) h: Array1<f64>,
    pub(crate) h_prime: Array1<f64>,
}

/// `Σ_t diag(c_t) X_t`.
fn combine_rows(terms: &[(&Array1<f64>, &Array2<f64>)]) -> Array2<f64> {
    use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
    let dim = terms.first().map_or((0, 0), |(_, rows)| rows.dim());
    assert!(
        terms
            .iter()
            .all(|(scale, rows)| rows.dim() == dim && scale.len() == dim.0),
        "row combination of mismatched shapes"
    );
    let mut out = Array2::<f64>::zeros(dim);
    out.axis_iter_mut(ndarray::Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each(|(i, mut row)| {
            for (scale, rows) in terms {
                row.scaled_add(scale[i], &rows.row(i));
            }
        });
    out
}

/// Derivatives of `−w ln q` in `q`, orders one to four. One outside the `f64`
/// range is refused, so that a solver retreats instead of using a clamped one.
pub(crate) fn slope_barrier_derivatives(w: f64, q: f64) -> Result<[f64; 4], String> {
    let derivatives = [
        w / q * -1.0,
        w / q.powi(2),
        w / q.powi(3) * -2.0,
        w / q.powi(4) * 6.0,
    ];
    if derivatives.iter().all(|value| value.is_finite()) {
        Ok(derivatives)
    } else {
        Err(format!(
            "the derivatives of -w ln h' at w = {w}, h' = {q} are outside the finite range"
        ))
    }
}

/// Gradient and Hessian of one row's negative log-likelihood in its coordinates
/// `α`: `w h r − (w/q) m` and `w r rᵀ + (w/q²) m mᵀ`.
pub fn ctn_row_nll_derivatives(
    alpha: ArrayView1<'_, f64>,
    value: ArrayView1<'_, f64>,
    slope: ArrayView1<'_, f64>,
    offset: f64,
    floor: [f64; 2],
    weight: f64,
) -> Result<(Array1<f64>, Array2<f64>), String> {
    let row = ctn_row_geometry(alpha, value, slope, offset, floor);
    if !(row.h.is_finite() && row.h_prime > 0.0) {
        return Err(format!(
            "the transformation is not finite and increasing: h = {}, h' = {}",
            row.h, row.h_prime
        ));
    }
    let [d1, d2, ..] = slope_barrier_derivatives(weight, row.h_prime)?;
    let score = &value * (weight * row.h) + &slope * d1;
    let hessian = Array2::from_shape_fn((alpha.len(), alpha.len()), |(k, l)| {
        weight * value[k] * value[l] + d2 * slope[k] * slope[l]
    });
    Ok((score, hessian))
}

impl TransformationNormalFamily {
    /// The coefficient vector as `A`, one row per response column.
    fn coefficient_matrix<'a>(&self, beta: &'a Array1<f64>) -> Result<ArrayView2<'a, f64>, String> {
        beta.view()
            .into_shape_with_order((self.p_resp(), self.p_cov()))
            .map_err(|_| {
                TransformationNormalError::InvalidInput {
                    reason: format!(
                        "CTN coefficient vector has length {}, expected p_resp({}) * p_cov({})",
                        beta.len(),
                        self.p_resp(),
                        self.p_cov()
                    ),
                }
                .into()
            })
    }

    /// The covariate fields `α_k(x_i) = ψ_iᵀ A[k, :]` on `design` (`n × p_resp`).
    pub(crate) fn fields(
        &self,
        design: &Array2<f64>,
        beta: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        Ok(fast_abt(design, &self.coefficient_matrix(beta)?))
    }

    /// `r_i·Uψ_i` and `m_i·Uψ_i` for the coefficient matrix `U` and the rows of `design`.
    pub(crate) fn row_rates(
        &self,
        design: &Array2<f64>,
        coefficients: &Array1<f64>,
    ) -> Result<RowRates, String> {
        let fields = self.fields(design, coefficients)?;
        let along = |basis: &Array2<f64>| {
            Array1::from_iter(
                basis
                    .rows()
                    .into_iter()
                    .zip(fields.rows())
                    .map(|(basis_row, field_row)| basis_row.dot(&field_row)),
            )
        };
        Ok(RowRates {
            h: along(&self.basis.value),
            h_prime: along(&self.basis.slope),
        })
    }

    /// `Σ_i (value_i r_i + slope_i m_i) ⊗ x_i`.
    fn contract(
        &self,
        design: &Array2<f64>,
        value: &Array1<f64>,
        slope: &Array1<f64>,
    ) -> Array1<f64> {
        let response = combine_rows(&[(value, &self.basis.value), (slope, &self.basis.slope)]);
        let blocks = fast_atb(&response, design);
        Array1::from_iter(blocks.iter().copied())
    }

    /// `Σ_i c_i m_i m_iᵀ ⊗ ψ_i ψ_iᵀ`.
    fn slope_gram(&self, weights: &Array1<f64>) -> Array2<f64> {
        self.basis.windows.gram(
            ResponseChannel::Slope,
            CovariateTerm::Square {
                weights,
                rows: &self.covariate_rows,
            },
        )
    }

    /// `Σ_i w_i r_i r_iᵀ ⊗ ψ_i ψ_iᵀ`, the part of the Hessian that does not move with `A`.
    fn value_gram(&self) -> &Array2<f64> {
        self.value_gram.get_or_compute(|| {
            self.basis.windows.gram(
                ResponseChannel::Value,
                CovariateTerm::Square {
                    weights: &self.weights,
                    rows: &self.covariate_rows,
                },
            )
        })
    }

    /// Gradient of the log-likelihood: `−Σ (w h r + d₁ m) ⊗ ψ`.
    pub(crate) fn log_likelihood_gradient(&self, row: &RowQuantities) -> Array1<f64> {
        let [d1, ..] = &*row.barrier;
        -self.contract(&self.covariate_rows, &(self.weights.as_ref() * &*row.h), d1)
    }

    /// Hessian of the negative log-likelihood: `Σ (w r rᵀ + d₂ m mᵀ) ⊗ ψψᵀ`.
    pub(crate) fn hessian(&self, row: &RowQuantities) -> Array2<f64> {
        let [_, d2, ..] = &*row.barrier;
        self.slope_gram(d2) + self.value_gram()
    }

    /// `D H[u] = Σ d₃ q_u m mᵀ ⊗ ψψᵀ`.
    pub(crate) fn hessian_derivative(
        &self,
        row: &RowQuantities,
        u: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        let [_, _, d3, _] = &*row.barrier;
        let along_u = self.row_rates(&self.covariate_rows, u)?.h_prime;
        Ok(self.slope_gram(&(along_u * d3)))
    }

    /// `D² H[u, v] = Σ d₄ q_u q_v m mᵀ ⊗ ψψᵀ`.
    pub(crate) fn hessian_second_derivative(
        &self,
        row: &RowQuantities,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        let [_, _, _, d4] = &*row.barrier;
        let along_u = self.row_rates(&self.covariate_rows, u)?.h_prime;
        let along_v = self.row_rates(&self.covariate_rows, v)?.h_prime;
        Ok(self.slope_gram(&(along_u * along_v * d4)))
    }
}

/// The coefficient Hessian and its β derivatives at one accepted β.
///
/// The Hessian is one local Gram, so it is formed once and every product and
/// diagonal is read from it. The outer engine mostly wants traces against a
/// fixed factor `F`; since each derivative is a slope Gram whose row weight is
/// multilinear in the directions' rates, those need the row leverages
/// `‖Fᵀ(m_i ⊗ ψ_i)‖²` once and then `O(n)` per trace.
pub(crate) struct CtnHessianWorkspace {
    family: TransformationNormalFamily,
    row: RowQuantities,
    hessian: RayonSafeOnce<Array2<f64>>,
}

impl CtnHessianWorkspace {
    pub(crate) fn new(family: TransformationNormalFamily, row: RowQuantities) -> Self {
        Self {
            family,
            row,
            hessian: RayonSafeOnce::new(),
        }
    }

    fn hessian(&self) -> &Array2<f64> {
        self.hessian
            .get_or_compute(|| self.family.hessian(&self.row))
    }

    /// `‖Fᵀ(m_i ⊗ ψ_i)‖²` at every row.
    fn leverages(&self, factor: &Array2<f64>) -> Result<Array1<f64>, String> {
        self.check_width("trace factor", factor.nrows())?;
        let windows = &self.family.basis.windows;
        Ok(windows.slope_leverages(&self.family.covariate_rows, factor))
    }

    /// `q_u` at every row, one column per direction.
    fn slope_rates(&self, directions: &Array2<f64>) -> Result<Array2<f64>, String> {
        self.check_width("trace direction", directions.nrows())?;
        let windows = &self.family.basis.windows;
        Ok(windows.slope_rate_table(&self.family.covariate_rows, directions))
    }

    /// `tr(Fᵀ D H[u] F)` for every column `u` of `directions`.
    fn third_order_traces(
        &self,
        leverages: &Array1<f64>,
        directions: &Array2<f64>,
    ) -> Result<Array1<f64>, String> {
        let [_, _, d3, _] = &*self.row.barrier;
        let weights = leverages * d3;
        Ok(gam_linalg::faer_ndarray::fast_atv(
            &self.slope_rates(directions)?,
            &weights,
        ))
    }

    fn check_width(&self, what: &str, width: usize) -> Result<(), String> {
        if width == self.family.p_total() {
            return Ok(());
        }
        Err(TransformationNormalError::InvalidInput {
            reason: format!(
                "CTN {what} has {width} coefficients, expected {}",
                self.family.p_total()
            ),
        }
        .into())
    }
}

impl ExactNewtonJointHessianWorkspace for CtnHessianWorkspace {
    /// Nothing to prime: no β derivative here is built from a per-row cache.
    fn warm_up_outer_caches_for_mode(&self, eval_mode: EvalMode) -> Result<(), String> {
        match eval_mode {
            EvalMode::ValueOnly | EvalMode::ValueAndGradient | EvalMode::ValueGradientHessian => {
                Ok(())
            }
        }
    }

    fn hessian_dense(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(self.hessian().clone()))
    }

    fn joint_log_likelihood_evaluation(&self) -> Result<Option<f64>, String> {
        Ok(Some(self.row.log_likelihood))
    }

    fn hessian_matvec_available(&self) -> bool {
        true
    }

    fn hessian_matvec(&self, v: &Array1<f64>) -> Result<Option<Array1<f64>>, String> {
        self.check_width("Hessian product input", v.len())?;
        Ok(Some(gam_linalg::faer_ndarray::fast_av(self.hessian(), v)))
    }

    fn hessian_diagonal(&self) -> Result<Option<Array1<f64>>, String> {
        Ok(Some(self.hessian().diag().to_owned()))
    }

    fn directional_derivative(&self, u: &Array1<f64>) -> Result<Option<Array2<f64>>, String> {
        self.family.hessian_derivative(&self.row, u).map(Some)
    }

    fn second_directional_derivative(
        &self,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.family
            .hessian_second_derivative(&self.row, u, v)
            .map(Some)
    }

    fn projected_directional_derivative_traces(
        &self,
        factor: &Array2<f64>,
        directions: &Array2<f64>,
    ) -> Result<Option<Array1<f64>>, String> {
        let leverages = self.leverages(factor)?;
        self.third_order_traces(&leverages, directions).map(Some)
    }

    fn projected_second_correction_traces(
        &self,
        factor: &Array2<f64>,
        second_modes: &Array2<f64>,
        directions: &Array2<f64>,
        pairs: &[(usize, usize)],
    ) -> Result<Option<Array1<f64>>, String> {
        if second_modes.ncols() != pairs.len()
            || pairs
                .iter()
                .any(|&(a, b)| a.max(b) >= directions.ncols())
        {
            return Err(format!(
                "CTN second correction traces: {} modes and {} directions do not match {} pairs",
                second_modes.ncols(),
                directions.ncols(),
                pairs.len()
            ));
        }
        let leverages = self.leverages(factor)?;
        let mut traces = self.third_order_traces(&leverages, second_modes)?;
        let rates = self.slope_rates(directions)?;
        let [_, _, _, d4] = &*self.row.barrier;
        let weights = leverages * d4;
        // `(directions × directions)`: entry `(a, b)` is `tr(Fᵀ D²H[d_a, d_b] F)`.
        let second = fast_atb(&combine_rows(&[(&weights, &rates)]), &rates);
        for (trace, &(a, b)) in traces.iter_mut().zip(pairs) {
            *trace += second[[a, b]];
        }
        Ok(Some(traces))
    }
}

/// The derivatives in the covariate hyperparameters ψ at one accepted β.
pub(crate) struct CtnPsiWorkspace {
    family: TransformationNormalFamily,
    row: RowQuantities,
    /// The tensor operator and the covariate axis behind each ψ coordinate.
    axes: Vec<(Arc<dyn CustomFamilyPsiDerivativeOperator>, usize)>,
    /// `h_i` and `q_i` of each axis at this β.
    rates: Vec<RayonSafeOnce<Result<RowRates, String>>>,
}

impl CtnPsiWorkspace {
    pub(crate) fn new(
        family: TransformationNormalFamily,
        row: RowQuantities,
        hyper_layout: &CustomFamilyHyperLayout,
    ) -> Result<Self, String> {
        if hyper_layout.family_axis_count() != 0 {
            return Err(
                "TransformationNormalFamily does not declare family-owned hyper axes".to_string(),
            );
        }
        let derivatives = hyper_layout
            .design_derivative_blocks()
            .first()
            .map_or(&[][..], |block| &block[..]);
        let axes = derivatives
            .iter()
            .map(|derivative| {
                TensorKroneckerPsiOperator::of(derivative)?;
                let operator = derivative
                    .implicit_operator
                    .clone()
                    .ok_or_else(|| "CTN psi derivative lost its tensor operator".to_string())?;
                Ok((operator, derivative.implicit_axis))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let rates = axes.iter().map(|_| RayonSafeOnce::new()).collect();
        Ok(Self {
            family,
            row,
            axes,
            rates,
        })
    }

    fn axis(&self, psi: usize) -> Result<(&TensorKroneckerPsiOperator, usize), String> {
        let (operator, axis) = &self.axes[psi];
        Ok((TensorKroneckerPsiOperator::downcast(operator)?, *axis))
    }

    /// `∂_iΨ`.
    fn design(&self, psi: usize) -> Result<Arc<Array2<f64>>, String> {
        let (operator, axis) = self.axis(psi)?;
        operator.covariate_first(axis).map_err(|e| e.to_string())
    }

    fn rates(&self, psi: usize) -> Result<&RowRates, String> {
        self.rates[psi]
            .get_or_compute(|| {
                self.family
                    .row_rates(self.design(psi)?.as_ref(), &self.row.beta)
            })
            .as_ref()
            .map_err(String::clone)
    }

    /// `Σ b bᵀ ⊗ (l rᵀ + r lᵀ)` on one response channel.
    fn symmetrized(
        &self,
        channel: ResponseChannel,
        left: &Array2<f64>,
        right: &Array2<f64>,
    ) -> Array2<f64> {
        self.family
            .basis
            .windows
            .gram(channel, CovariateTerm::Symmetrized { left, right })
    }

    /// First-order terms of the negative log-likelihood along ψ_i:
    ///
    /// ```text
    /// V_i = Σ w h h_i + d₁ q_i
    /// g_i = Σ (w h_i r + d₂ q_i m) ⊗ ψ + (w h r + d₁ m) ⊗ ψ_i
    /// H_i = Σ (w r rᵀ + d₂ m mᵀ) ⊗ (ψ_iψᵀ + ψψ_iᵀ) + d₃ q_i m mᵀ ⊗ ψψᵀ
    /// ```
    fn first_order(&self, psi: usize) -> Result<ExactNewtonJointPsiTerms, String> {
        let family = &self.family;
        let [d1, d2, d3, _] = &*self.row.barrier;
        let (w, base) = (family.weights.as_ref(), family.covariate_rows.as_ref());
        let weighted_h = w * &*self.row.h;
        let moved = self.design(psi)?;
        let RowRates { h: h_i, h_prime: q_i } = self.rates(psi)?;

        let objective_psi = weighted_h.dot(h_i) + d1.dot(q_i);
        let score_psi = family.contract(base, &(w * h_i), &(d2 * q_i))
            + family.contract(&moved, &weighted_h, d1);
        let hessian_psi = self.symmetrized(
            ResponseChannel::Value,
            &combine_rows(&[(w, &*moved)]),
            base,
        ) + self.symmetrized(
            ResponseChannel::Slope,
            &combine_rows(&[(d2, &*moved), (&(d3 * q_i * 0.5), base)]),
            base,
        );
        require_finite("psi", objective_psi, &score_psi, &hessian_psi)?;
        Ok(ExactNewtonJointPsiTerms {
            objective_psi,
            score_psi,
            hessian_psi,
            hessian_psi_operator: None,
        })
    }

    /// Second-order terms of the negative log-likelihood along ψ_i and ψ_j:
    ///
    /// ```text
    /// V_ij = Σ w (h_i h_j + h h_ij) + d₁ q_ij + d₂ q_i q_j
    /// g_ij = Σ (w h_ij r + (d₂ q_ij + d₃ q_i q_j) m) ⊗ ψ + (w h r + d₁ m) ⊗ ψ_ij
    ///          + (w h_i r + d₂ q_i m) ⊗ ψ_j + (w h_j r + d₂ q_j m) ⊗ ψ_i
    /// H_ij = Σ (w r rᵀ + d₂ m mᵀ) ⊗ (ψ_ijψᵀ + ψ_iψ_jᵀ + ᵀ)
    ///          + d₃ m mᵀ ⊗ ((q_jψ_i + q_iψ_j)ψᵀ + ᵀ)
    ///          + (d₄ q_i q_j + d₃ q_ij) m mᵀ ⊗ ψψᵀ
    /// ```
    fn second_order(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<ExactNewtonJointPsiSecondOrderTerms, String> {
        let family = &self.family;
        let [d1, d2, d3, d4] = &*self.row.barrier;
        let (w, base) = (family.weights.as_ref(), family.covariate_rows.as_ref());
        let weighted_h = w * &*self.row.h;
        let (moved_i, moved_j) = (self.design(psi_i)?, self.design(psi_j)?);
        let RowRates { h: h_i, h_prime: q_i } = self.rates(psi_i)?;
        let RowRates { h: h_j, h_prime: q_j } = self.rates(psi_j)?;
        let q_iq_j = q_i * q_j;

        let mut objective_psi_psi = (w * h_i).dot(h_j) + d2.dot(&q_iq_j);
        let mut score_psi_psi = family.contract(&moved_j, &(w * h_i), &(d2 * q_i))
            + family.contract(&moved_i, &(w * h_j), &(d2 * q_j));
        let mut hessian_psi_psi = self.symmetrized(
            ResponseChannel::Value,
            &combine_rows(&[(w, &*moved_i)]),
            &moved_j,
        ) + self.symmetrized(
            ResponseChannel::Slope,
            &combine_rows(&[(d2, &*moved_i)]),
            &moved_j,
        );
        // What multiplies `m ⊗ ψ` in the score and `m mᵀ ⊗ ψψᵀ` in the Hessian.
        let mut base_score = d3 * &q_iq_j;
        let mut base_curvature = d4 * &q_iq_j;
        let mut base_value = Array1::<f64>::zeros(family.n_obs());

        let (operator, axis_i) = self.axis(psi_i)?;
        let (_, axis_j) = self.axis(psi_j)?;
        let mixed = operator
            .covariate_second(axis_i, axis_j)
            .map_err(|e| e.to_string())?;
        if let Some(mixed) = &mixed {
            let RowRates { h: h_ij, h_prime: q_ij } = family.row_rates(mixed, &self.row.beta)?;
            objective_psi_psi += weighted_h.dot(&h_ij) + d1.dot(&q_ij);
            score_psi_psi += &family.contract(mixed, &weighted_h, d1);
            hessian_psi_psi += &self.symmetrized(
                ResponseChannel::Value,
                &combine_rows(&[(w, mixed)]),
                base,
            );
            base_score += &(d2 * &q_ij);
            base_curvature += &(d3 * &q_ij);
            base_value = h_ij * w;
        }
        score_psi_psi += &family.contract(base, &base_value, &base_score);
        let (on_i, on_j) = (d3 * q_j, d3 * q_i);
        base_curvature *= 0.5;
        let mut slope_left = vec![(&on_i, &*moved_i), (&on_j, &*moved_j), (&base_curvature, base)];
        slope_left.extend(mixed.as_ref().map(|mixed| (d2, mixed)));
        hessian_psi_psi +=
            &self.symmetrized(ResponseChannel::Slope, &combine_rows(&slope_left), base);
        require_finite("psi-psi", objective_psi_psi, &score_psi_psi, &hessian_psi_psi)?;
        Ok(ExactNewtonJointPsiSecondOrderTerms {
            objective_psi_psi,
            score_psi_psi,
            hessian_psi_psi,
            hessian_psi_psi_operator: None,
        })
    }

    /// `∂_i D H[u] = Σ m mᵀ ⊗ [d₃ q_u (ψ_iψᵀ + ψψ_iᵀ) + (d₄ q_i q_u + d₃ q_ui) ψψᵀ]`.
    pub(crate) fn hessian_drift(
        &self,
        psi: usize,
        u: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        if psi >= self.axes.len() {
            return Ok(None);
        }
        let [_, _, d3, d4] = &*self.row.barrier;
        let base = self.family.covariate_rows.as_ref();
        let moved = self.design(psi)?;
        let q_i = &self.rates(psi)?.h_prime;
        let q_u = self.family.row_rates(base, u)?.h_prime;
        let q_ui = self.family.row_rates(&moved, u)?.h_prime;
        let on_base = (d4 * q_i * &q_u + d3 * &q_ui) * 0.5;
        let left = combine_rows(&[(&(d3 * &q_u), &*moved), (&on_base, base)]);
        Ok(Some(self.symmetrized(ResponseChannel::Slope, &left, base)))
    }
}

impl ExactNewtonJointPsiWorkspace for CtnPsiWorkspace {
    fn first_order_terms(&self, psi: usize) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        if psi >= self.axes.len() {
            return Ok(None);
        }
        self.first_order(psi).map(Some)
    }

    fn second_order_terms(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        if psi_i.max(psi_j) >= self.axes.len() {
            return Ok(None);
        }
        self.second_order(psi_i, psi_j).map(Some)
    }

    fn hessian_directional_derivative(
        &self,
        psi: usize,
        u: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String> {
        Ok(self.hessian_drift(psi, u)?.map(DriftDerivResult::Dense))
    }
}

/// A trial ψ can push the covariate basis derivatives out of range. That is an
/// infeasible trial for the outer search to retreat from, not a value to use.
fn require_finite(
    what: &str,
    objective: f64,
    score: &Array1<f64>,
    hessian: &Array2<f64>,
) -> Result<(), String> {
    let part = if !objective.is_finite() {
        "objective"
    } else if score.iter().any(|value| !value.is_finite()) {
        "score"
    } else if hessian.iter().any(|value| !value.is_finite()) {
        "Hessian"
    } else {
        return Ok(());
    };
    Err(TransformationNormalError::NonFinite {
        reason: format!("CTN {what} terms: the {part} is not finite at this trial point"),
    }
    .into())
}
