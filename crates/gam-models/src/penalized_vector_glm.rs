//! Penalized vector-response GLM at fixed smoothing parameters, by damped Newton.
//!
//! The solver behind [`crate::multinomial::fit_penalized_multinomial`] and
//! [`crate::binomial_multi::fit_penalized_binomial_multi`]. With a design `X ∈ ℝ^{N×P}`, a
//! penalty `S ∈ ℝ^{P×P}` shared by the `M` outputs and one coefficient column per output,
//! `β = [β_0 … β_{M−1}]`, it minimizes
//!
//! ```text
//!   F(β) = −log L(Xβ + O) + ½ Σ_ab A[a,b]·β_aᵀ S β_b.
//! ```
//!
//! The two families differ in their [`VectorLikelihood`] and in the class metric `A`: `diag(λ)`
//! for independent binomial columns, [`equivariant_class_metric`] for the classes of a softmax.
//!
//! Flat coefficient vectors, the Hessian and the covariance are output-major,
//! `flat[a·P + i] = β[i, a]`, the order of [`gam_solve::pirls::dense_block_xtwx`].

use crate::model_types::EstimationError;
use crate::vector_response::VectorLikelihood;
use faer::Side;
use gam_linalg::faer_ndarray::{FaerCholesky, FaerCholeskyFactor, FaerEigh};
use gam_problem::{
    FixedLambdaCheckpoint, FixedLambdaResidualKind, FixedLambdaSolverStage, FixedLambdaStallReason,
    FixedLambdaStationarityEvidence,
};
use gam_solve::pirls::dense_block_xtwx;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayView3, s};
use opt::{BacktrackConfig, backtracking_line_search};

/// The class metric of a penalty `Σ_c λ_c·γ_cᵀSγ_c` on the centered class functions
/// `γ_c = β_c − β̄` of all `K = M + 1` classes, where the reference has `β_c ≡ 0` (#2344):
///
/// ```text
///   A[a,b] = λ_a δ_ab − (λ_a + λ_b)/K + (Σ_c λ_c)/K².
/// ```
///
/// Relabeling the classes permutes the pairs `(γ_c, λ_c)` and leaves the fit alone. A diagonal
/// metric would penalize the contrasts to whichever class happens to be the reference (#1587).
pub(crate) fn equivariant_class_metric(lambdas: ArrayView1<'_, f64>, m: usize) -> Array2<f64> {
    let k = (m + 1) as f64;
    let total = lambdas.sum();
    Array2::from_shape_fn((m, m), |(a, b)| {
        let own = if a == b { lambdas[a] } else { 0.0 };
        own - (lambdas[a] + lambdas[b]) / k + total / (k * k)
    })
}

/// `½ Σ_ab A[a,b]·β_aᵀSβ_b` and its gradient `S β A`.
pub(crate) fn class_penalty(
    beta: &Array2<f64>,
    penalty: ArrayView2<'_, f64>,
    class_metric: ArrayView2<'_, f64>,
) -> (f64, Array2<f64>) {
    let gradient = penalty.dot(beta).dot(&class_metric);
    (0.5 * (beta * &gradient).sum(), gradient)
}

/// Add the penalty's Hessian `A ⊗ S`.
pub(crate) fn add_class_penalty_hessian(
    hessian: &mut Array2<f64>,
    penalty: ArrayView2<'_, f64>,
    class_metric: ArrayView2<'_, f64>,
) {
    let p = penalty.nrows();
    for ((a, b), &weight) in class_metric.indexed_iter() {
        hessian
            .slice_mut(s![a * p..(a + 1) * p, b * p..(b + 1) * p])
            .scaled_add(weight, &penalty);
    }
}

/// Inputs to [`fit_penalized_vector_glm`].
pub struct PenalizedVectorGlmInputs<'a> {
    /// Design `X`, one row per observation.
    pub design: ArrayView2<'a, f64>,
    /// Response with `N` rows. The [`VectorLikelihood`] owns its column count: `M` for binomial
    /// columns, `M + 1` for one-hot classes.
    pub y: ArrayView2<'a, f64>,
    /// Known additive predictor offset `O ∈ ℝ^{N×M}`; `None` is zero.
    pub offset: Option<ArrayView2<'a, f64>>,
    /// Symmetric positive semidefinite penalty `S`.
    pub penalty: ArrayView2<'a, f64>,
    /// Symmetric positive semidefinite class metric `A ∈ ℝ^{M×M}`; its size sets `M`.
    pub class_metric: ArrayView2<'a, f64>,
    /// Curvature blocks `(N, M, M)` that replace the likelihood's in the Newton model; the score
    /// stays the likelihood's (#349).
    pub fisher_w_override: Option<ArrayView3<'a, f64>>,
    /// Newton iterations before the solve gives up.
    pub max_iter: usize,
    /// Relative step `‖Δβ‖ / (1 + ‖β‖)` at which the solve asks for its certificate.
    pub tol: f64,
    /// The solve a non-convergence error names.
    pub stage: FixedLambdaSolverStage,
}

/// A certified stationary point of the penalized objective.
pub struct PenalizedVectorGlmOutputs {
    /// Coefficients `(P, M)`, one column per output.
    pub coefficients: Array2<f64>,
    /// Linear predictor `Xβ̂ + O`.
    pub eta: Array2<f64>,
    /// Newton iterations, the last one included.
    pub iterations: usize,
    /// `log L(β̂)` without the penalty.
    pub log_likelihood: f64,
    /// `½ Σ_ab A[a,b]·β̂_aᵀSβ̂_b`.
    pub penalty_term: f64,
    /// Joint Laplace covariance `H⁺` at the mode (#1101), `(P·M)×(P·M)`.
    pub coefficient_covariance: Array2<f64>,
}

/// A coefficient matrix and the parts of the objective there.
struct Iterate {
    beta: Array2<f64>,
    eta: Array2<f64>,
    log_likelihood: f64,
    penalty_term: f64,
}

impl Iterate {
    fn objective(&self) -> f64 {
        self.penalty_term - self.log_likelihood
    }
}

/// A factored penalized Hessian `H`.
enum PenalizedCurvature {
    Definite(FaerCholeskyFactor),
    /// `H` is not positive definite: collinear or quasi-separated columns under a small `λ`
    /// leave directions that neither data nor penalty identify (#557, #856).
    Spectral {
        values: Array1<f64>,
        vectors: Array2<f64>,
        floor: f64,
    },
}

impl PenalizedCurvature {
    fn factor(hessian: &Array2<f64>, context: &str) -> Result<Self, EstimationError> {
        if let Ok(factor) = hessian.cholesky(Side::Lower) {
            return Ok(Self::Definite(factor));
        }
        let (values, vectors) = hessian.eigh(Side::Lower).map_err(|error| {
            EstimationError::InvalidInput(format!(
                "{context}: penalized Hessian eigendecomposition failed: {error}"
            ))
        })?;
        let floor = gam_solve::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold(
            &values.to_vec(),
        );
        Ok(Self::Spectral {
            values,
            vectors,
            floor,
        })
    }

    /// `H⁺·rhs`: a direction whose eigenvalue is not resolved as positive gets no component.
    fn solve(&self, rhs: &Array2<f64>) -> Array2<f64> {
        match self {
            Self::Definite(factor) => factor.solve_mat(rhs),
            Self::Spectral {
                values,
                vectors,
                floor,
            } => {
                let mut coordinates = vectors.t().dot(rhs);
                for (mut row, &value) in coordinates.rows_mut().into_iter().zip(values) {
                    row.mapv_inplace(|entry| if value > *floor { entry / value } else { 0.0 });
                }
                vectors.dot(&coordinates)
            }
        }
    }

    /// The Laplace covariance `H⁺`. An unidentified direction carries no variance, so the
    /// variance of every estimable function is exact. A negative eigenvalue beyond the rounding
    /// band means `H` is no precision at all, and there is no covariance.
    fn covariance(&self, dim: usize, context: &str) -> Result<Array2<f64>, EstimationError> {
        if let Self::Spectral { values, floor, .. } = self {
            let negative = values.iter().filter(|&&value| value < -floor).count();
            if negative > 0 {
                let positive = values.iter().filter(|&&value| value > *floor).count();
                return Err(EstimationError::LaplacePrecisionIndefinite {
                    context: context.to_string(),
                    inertia: gam_problem::Inertia::new(
                        positive,
                        dim - positive - negative,
                        negative,
                    )?,
                    min_eigenvalue: values.iter().copied().fold(f64::INFINITY, f64::min),
                    band: *floor,
                });
            }
        }
        let inverse = self.solve(&Array2::eye(dim));
        if !inverse.iter().all(|value| value.is_finite()) {
            crate::bail_invalid_estim!("{context}: the coefficient covariance is not finite");
        }
        Ok((&inverse + &inverse.t()) * 0.5)
    }
}

/// Fit a penalized vector-response GLM at fixed `λ`; see the module docs. `context` starts every
/// message.
///
/// The solve ends when an accepted step is small and the gradient at the new iterate promises no
/// decrease of the objective beyond its rounding. Every other end is
/// [`EstimationError::FixedLambdaNewtonDidNotConverge`] with the last accepted iterate: a
/// covariance away from a stationary point would be no posterior.
pub fn fit_penalized_vector_glm<L: VectorLikelihood>(
    inputs: PenalizedVectorGlmInputs<'_>,
    likelihood: &L,
    context: &str,
) -> Result<PenalizedVectorGlmOutputs, EstimationError> {
    let PenalizedVectorGlmInputs {
        design,
        y,
        offset,
        penalty,
        class_metric,
        fisher_w_override,
        max_iter,
        tol,
        stage,
    } = inputs;
    let (n_obs, p) = design.dim();
    let m = class_metric.nrows();
    if n_obs == 0 || p == 0 || m == 0 {
        crate::bail_invalid_estim!(
            "{context}: need observations, columns and outputs (got N={n_obs}, P={p}, M={m})"
        );
    }
    let check_shape = |name: &str, got: &[usize], want: &[usize]| {
        if got == want {
            return Ok(());
        }
        Err(EstimationError::InvalidInput(format!(
            "{context}: {name} shape {got:?} ≠ {want:?}"
        )))
    };
    check_shape("y", &[y.nrows()], &[n_obs])?;
    check_shape("penalty", penalty.shape(), &[p, p])?;
    check_shape("class metric", class_metric.shape(), &[m, m])?;
    if let Some(offset) = &offset {
        check_shape("offset", offset.shape(), &[n_obs, m])?;
    }
    if let Some(blocks) = &fisher_w_override {
        check_shape("fisher_w_override", blocks.shape(), &[n_obs, m, m])?;
    }
    for (name, values) in [("design", Some(design)), ("offset", offset)] {
        let bad = values.and_then(|values| {
            let found = values.indexed_iter().find(|(_, value)| !value.is_finite());
            found.map(|(place, value)| (place, *value))
        });
        if let Some(((row, column), value)) = bad {
            crate::bail_invalid_estim!(
                "{context}: {name}[{row},{column}] must be finite (got {value})"
            );
        }
    }
    // A curvature block enters the Newton model through its quadratic form, which reads its
    // symmetric part and nothing else (#2469).
    let fisher_w_override =
        fisher_w_override.map(|blocks| (&blocks + &blocks.view().permuted_axes([0, 2, 1])) * 0.5);

    let evaluate = |beta: Array2<f64>| -> Result<Iterate, EstimationError> {
        let mut eta = design.dot(&beta);
        if let Some(offset) = &offset {
            eta += offset;
        }
        Ok(Iterate {
            log_likelihood: likelihood.log_lik(eta.view(), y)?,
            penalty_term: class_penalty(&beta, penalty, class_metric).0,
            beta,
            eta,
        })
    };
    // A bound on the error of a computed objective, from the size of its terms: they can cancel.
    let (penalty_size, metric_size) = (penalty.mapv(f64::abs), class_metric.mapv(f64::abs));
    let rounding = |at: &Iterate| -> Result<f64, EstimationError> {
        let beta_size = at.beta.mapv(f64::abs);
        let penalty_terms = class_penalty(&beta_size, penalty_size.view(), metric_size.view()).0;
        let growth = gam_linalg::roundoff::accumulation_growth(m * p * (m + p));
        Ok(likelihood.log_lik_rounding(at.eta.view(), y)? + growth * penalty_terms)
    };
    // The Newton step `−H⁺∇F`, the decrease `½∇FᵀH⁺∇F` that the quadratic model promises for it,
    // and `H`. The promise is in objective units, does not change with the scale of a column, and
    // is zero along a direction that `H⁺` does not resolve.
    let newton = |at: &Iterate| -> Result<(Array2<f64>, f64, PenalizedCurvature), EstimationError> {
        let (_, score, blocks) = likelihood.value_gradient_hessian(at.eta.view(), y)?;
        let blocks = fisher_w_override.as_ref().unwrap_or(&blocks);
        let mut hessian = dense_block_xtwx(design, blocks.view(), None)?;
        add_class_penalty_hessian(&mut hessian, penalty, class_metric);
        let descent =
            design.t().dot(&score) - class_penalty(&at.beta, penalty, class_metric).1;
        let mut flat = Array2::<f64>::zeros((p * m, 1));
        for ((i, a), &value) in descent.indexed_iter() {
            flat[[a * p + i, 0]] = value;
        }
        let curvature = PenalizedCurvature::factor(&hessian, context)?;
        let step = curvature.solve(&flat);
        if !step.iter().all(|value| value.is_finite()) {
            crate::bail_invalid_estim!("{context}: the Newton step is not finite");
        }
        let promise = 0.5 * (&flat * &step).sum();
        let step = Array2::from_shape_fn((p, m), |(i, a)| step[[a * p + i, 0]]);
        Ok((step, promise, curvature))
    };
    let norm = |matrix: &Array2<f64>| matrix.iter().map(|value| value * value).sum::<f64>().sqrt();

    let mut current = evaluate(Array2::zeros((p, m)))?;
    if !current.objective().is_finite() {
        crate::bail_invalid_estim!("{context}: non-finite objective at β = 0");
    }
    let mut iterations = 0;
    // What the error says unless the certificate after the loop passes.
    let mut reason = FixedLambdaStallReason::IterationBudgetExhausted;
    while iterations < max_iter {
        iterations += 1;
        let (step, promise, _) = newton(&current)?;
        let band = rounding(&current)?;
        let ceiling = current.objective() + band;
        let accepted = backtracking_line_search::<_, EstimationError>(
            BacktrackConfig::default(),
            |alpha| {
                let candidate = evaluate(&current.beta + &(&step * alpha))?;
                Ok(Some((candidate.objective(), candidate)))
            },
            // A rise inside the rounding band is arithmetic, not an increase.
            |_, objective| objective.is_finite() && objective <= ceiling,
        )?;
        let Some(accepted) = accepted else {
            reason = FixedLambdaStallReason::LineSearchExhausted;
            break;
        };
        let moved = norm(&(&accepted.payload.beta - &current.beta));
        current = accepted.payload;
        // A heavily shortened step is small without being near a stationary point (#856).
        if moved <= tol * (1.0 + norm(&current.beta)) && promise <= band {
            reason = FixedLambdaStallReason::StationarityCertificateFailed;
            break;
        }
    }

    // The loop judged the iterate before its last step; the certificate is about this one.
    let (_, promise, curvature) = newton(&current)?;
    let bound = rounding(&current)?;
    let certified =
        reason == FixedLambdaStallReason::StationarityCertificateFailed && promise <= bound;
    if !certified {
        return Err(EstimationError::FixedLambdaNewtonDidNotConverge {
            context: context.to_string(),
            reason,
            objective_value: current.objective(),
            stationarity: FixedLambdaStationarityEvidence {
                kind: FixedLambdaResidualKind::NewtonDecrement,
                residual: promise,
                bound,
            },
            checkpoint: FixedLambdaCheckpoint::new(
                stage,
                current.beta.iter().copied().collect(),
                p,
                m,
                iterations,
            )
            .map_err(|error| EstimationError::InvalidInput(format!("{context}: {error}")))?,
        });
    }
    Ok(PenalizedVectorGlmOutputs {
        coefficient_covariance: curvature.covariance(p * m, context)?,
        coefficients: current.beta,
        eta: current.eta,
        iterations,
        log_likelihood: current.log_likelihood,
        penalty_term: current.penalty_term,
    })
}

#[cfg(test)]
mod parity_tests {
    //! Parity tests for the shared scaffold across both Fisher-block families
    //! (issue #409). The engine is exercised through the two public adapters —
    //! [`crate::binomial_multi::fit_penalized_binomial_multi`]
    //! (row-diagonal block) and
    //! [`crate::multinomial::fit_penalized_multinomial`] (dense
    //! softmax block) — and we assert, with un-weakened bounds, that:
    //!
    //!   1. each fit hits the first-order optimality condition `∇F(β̂) = 0`,
    //!      verified by a central finite difference of the penalized objective
    //!      (the engine never sees this gradient, so this is an independent
    //!      check that the shared Newton scaffold converged correctly);
    //!   2. the reported fitted probabilities are consistent with `β̂` and the
    //!      reported deviance equals `−2 · log L(β̂)`;
    //!   3. for the binomial family, the `K`-column joint solve reproduces a
    //!      from-scratch single-column penalized logistic Newton solve column
    //!      for column (the row-diagonal block must decouple exactly).

    use super::{class_penalty, equivariant_class_metric};
    use crate::binomial_multi::{BinomialMultiFitInputs, fit_penalized_binomial_multi};
    use crate::multinomial::{MultinomialFitInputs, fit_penalized_multinomial};
    use gam_math::special::logistic;
    use gam_problem::{InverseLink, StandardLink};
    use gam_test_support::fd_checker::numerical_gradient_central_diff;
    use ndarray::{Array1, Array2};

    fn logit_link() -> InverseLink {
        InverseLink::Standard(StandardLink::Logit)
    }

    /// #1587: at equal `λ` the class metric gives the symmetric penalty `Σ_k β̃_kᵀSβ̃_k` of the
    /// centered classes, whichever of the `K` classes is the reference. A diagonal metric on the
    /// same contrasts does not.
    #[test]
    fn class_penalty_does_not_depend_on_the_reference_class_1587() {
        // K = 3 classes, p = 2 coefficients; symmetric PSD penalty S.
        let s = ndarray::array![[2.0_f64, 0.5], [0.5, 1.0]];
        // A CLR (sum-to-zero) coefficient set: β̃_0 + β̃_1 + β̃_2 = 0.
        let bt = [[1.0_f64, 0.5], [-0.3, 0.2], [-0.7, -0.7]];
        for j in 0..2 {
            let colsum: f64 = (0..3).map(|k| bt[k][j]).sum();
            assert!(colsum.abs() < 1e-12, "test CLR set must sum to zero");
        }
        // Direct symmetric penalty Σ_k β̃_kᵀ S β̃_k.
        let mut symmetric = 0.0_f64;
        for k in 0..3 {
            for i in 0..2 {
                for j in 0..2 {
                    symmetric += bt[k][i] * s[[i, j]] * bt[k][j];
                }
            }
        }
        let equivariant = equivariant_class_metric(Array1::ones(3).view(), 2);
        let diagonal = Array2::<f64>::eye(2);
        let mut centered_vals = Vec::new();
        let mut diagonal_vals = Vec::new();
        // For each reference class r, the two ALR contrasts are β̃_a − β̃_r (a≠r).
        for r in 0..3 {
            let others: Vec<usize> = (0..3).filter(|&k| k != r).collect();
            let mut beta = Array2::<f64>::zeros((2, 2));
            for (a, &o) in others.iter().enumerate() {
                for i in 0..2 {
                    beta[[i, a]] = bt[o][i] - bt[r][i];
                }
            }
            let (c, _) = class_penalty(&beta, s.view(), equivariant.view());
            let (d, _) = class_penalty(&beta, s.view(), diagonal.view());
            assert!(
                (c - 0.5 * symmetric).abs() < 1e-12,
                "ref {r}: the penalty {c} must equal ½·symmetric {}",
                0.5 * symmetric
            );
            centered_vals.push(c);
            diagonal_vals.push(d);
        }
        let cspread = centered_vals.iter().cloned().fold(f64::MIN, f64::max)
            - centered_vals.iter().cloned().fold(f64::MAX, f64::min);
        assert!(
            cspread < 1e-12,
            "the penalty must not depend on the reference; got {centered_vals:?}"
        );
        let dspread = diagonal_vals.iter().cloned().fold(f64::MIN, f64::max)
            - diagonal_vals.iter().cloned().fold(f64::MAX, f64::min);
        assert!(
            dspread > 1e-6,
            "the diagonal metric depends on the reference; references must disagree, got {diagonal_vals:?}"
        );
    }

    /// Softmax with implicit reference column (η_ref = 0) over `M` active η.
    fn softmax_ref(eta_active: &[f64]) -> Vec<f64> {
        let m = eta_active.len();
        let mut out = vec![0.0_f64; m + 1];
        let mut max_eta = 0.0_f64;
        for &v in eta_active {
            if v > max_eta {
                max_eta = v;
            }
        }
        let baseline = (-max_eta).exp();
        let mut denom = baseline;
        for (idx, &v) in eta_active.iter().enumerate() {
            let e = (v - max_eta).exp();
            out[idx] = e;
            denom += e;
        }
        for v in out.iter_mut().take(m) {
            *v /= denom;
        }
        out[m] = baseline / denom;
        out
    }

    /// Penalized negative log-likelihood for the independent-binomial family at
    /// a candidate coefficient matrix `β ∈ ℝ^{P×K}`, computed directly from the
    /// definition (no engine internals).
    fn binomial_objective(
        design: &Array2<f64>,
        y: &Array2<f64>,
        penalty: &Array2<f64>,
        lambdas: &Array1<f64>,
        beta: &Array2<f64>,
    ) -> f64 {
        let (n, p) = design.dim();
        let k = y.ncols();
        let mut ll = 0.0_f64;
        for row in 0..n {
            for a in 0..k {
                let mut eta = 0.0_f64;
                for i in 0..p {
                    eta += design[[row, i]] * beta[[i, a]];
                }
                let mu = logistic(eta).clamp(1.0e-12, 1.0 - 1.0e-12);
                let yv = y[[row, a]];
                ll += yv * mu.ln() + (1.0 - yv) * (1.0 - mu).ln();
            }
        }
        let mut pen = 0.0_f64;
        for a in 0..k {
            let la = lambdas[a];
            for i in 0..p {
                let mut sbi = 0.0_f64;
                for j in 0..p {
                    sbi += penalty[[i, j]] * beta[[j, a]];
                }
                pen += 0.5 * la * beta[[i, a]] * sbi;
            }
        }
        -ll + pen
    }

    /// Penalized negative log-likelihood for the multinomial family at a
    /// candidate active-class coefficient matrix `β ∈ ℝ^{P×(K-1)}`.
    fn multinomial_objective(
        design: &Array2<f64>,
        y_one_hot: &Array2<f64>,
        penalty: &Array2<f64>,
        lambdas: &Array1<f64>,
        beta: &Array2<f64>,
    ) -> f64 {
        let (n, p) = design.dim();
        let k = y_one_hot.ncols();
        let m = k - 1;
        let mut ll = 0.0_f64;
        let mut eta_active = vec![0.0_f64; m];
        for row in 0..n {
            for a in 0..m {
                let mut eta = 0.0_f64;
                for i in 0..p {
                    eta += design[[row, i]] * beta[[i, a]];
                }
                eta_active[a] = eta;
            }
            let probs = softmax_ref(&eta_active);
            for c in 0..k {
                let yc = y_one_hot[[row, c]];
                if yc != 0.0 {
                    ll += yc * probs[c].ln();
                }
            }
        }
        // #2344 equivariant per-class penalty, RE-DERIVED independently of the
        // engine's metric assembly (Σ_c λ_c·γ_cᵀSγ_c on the centered class
        // functions, γ_c = β_c − β̄ with β_ref ≡ 0) so the FD parity witness
        // still checks the production algebra against a second formulation.
        let kf = k as f64;
        let mut pen = 0.0_f64;
        let mut beta_bar = vec![0.0_f64; p];
        for a in 0..m {
            for i in 0..p {
                beta_bar[i] += beta[[i, a]] / kf;
            }
        }
        for c in 0..k {
            let lc = lambdas[c];
            if lc == 0.0 {
                continue;
            }
            // γ_c[i] = β_c[i] − β̄[i]; the reference class has β_ref ≡ 0.
            let gamma_i = |i: usize| -> f64 {
                if c < m {
                    beta[[i, c]] - beta_bar[i]
                } else {
                    -beta_bar[i]
                }
            };
            for i in 0..p {
                let mut s_gamma_i = 0.0_f64;
                for j in 0..p {
                    s_gamma_i += penalty[[i, j]] * gamma_i(j);
                }
                pen += 0.5 * lc * gamma_i(i) * s_gamma_i;
            }
        }
        -ll + pen
    }

    /// Max-norm of the central finite-difference gradient of an objective over
    /// every entry of a `(P, C)` coefficient matrix. The optimum must drive every
    /// component to ~0; we assert the max |component| against an un-weakened
    /// bound. This is a thin matrix reshape over the canonical scalar-objective
    /// FD helper — the finite-difference math itself lives in
    /// [`gam_test_support::fd_checker::numerical_gradient_central_diff`].
    fn fd_grad<F: Fn(&Array2<f64>) -> f64>(beta: &Array2<f64>, f: F) -> f64 {
        let (p, c) = beta.dim();
        let flat = Array1::from_iter(beta.iter().copied());
        let grad = numerical_gradient_central_diff(
            |x: &Array1<f64>| {
                let m = Array2::from_shape_vec((p, c), x.to_vec())
                    .expect("row-major reshape of coefficient vector");
                f(&m)
            },
            &flat,
            1.0e-6,
        );
        grad.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()))
    }

    fn binomial_fixture() -> (Array2<f64>, Array2<f64>, Array2<f64>, Array1<f64>) {
        let n = 40;
        let p = 3;
        let k = 3;
        let design = Array2::<f64>::from_shape_fn((n, p), |(i, j)| match j {
            0 => 1.0,
            1 => ((i + 1) as f64 * 0.37).sin(),
            _ => ((i + 1) as f64 * 0.11).cos(),
        });
        let y = Array2::<f64>::from_shape_fn((n, k), |(i, a)| {
            // Deterministic but non-degenerate {0,1} labels per column.
            if ((i * 7 + a * 13 + 3) % 5) < 3 {
                1.0
            } else {
                0.0
            }
        });
        let penalty = Array2::<f64>::eye(p);
        let lambdas = Array1::from(vec![0.3_f64, 1.2, 2.5]);
        (design, y, penalty, lambdas)
    }

    fn multinomial_fixture() -> (Array2<f64>, Array2<f64>, Array2<f64>, Array1<f64>) {
        let n = 45;
        let p = 3;
        let k = 4;
        let design = Array2::<f64>::from_shape_fn((n, p), |(i, j)| match j {
            0 => 1.0,
            1 => ((i + 2) as f64 * 0.29).sin(),
            _ => ((i + 2) as f64 * 0.17).cos(),
        });
        let mut y = Array2::<f64>::zeros((n, k));
        for i in 0..n {
            y[[i, (i * 3 + 1) % k]] = 1.0;
        }
        let penalty = Array2::<f64>::eye(p);
        // #2344: K per-class lambdas (reference class included), heterogeneous
        // so the equivariant metric's off-diagonal coupling is exercised.
        let lambdas = Array1::from(vec![0.5_f64, 1.0, 2.0, 0.8]);
        (design, y, penalty, lambdas)
    }

    #[test]
    fn binomial_engine_hits_optimum_and_is_self_consistent() {
        let (design, y, penalty, lambdas) = binomial_fixture();
        let fit = fit_penalized_binomial_multi(BinomialMultiFitInputs {
            design: design.view(),
            y: y.view(),
            link: logit_link(),
            offset: None,
            penalty: penalty.view(),
            lambdas: lambdas.view(),
            measure: gam_problem::SeparableCellMeasure::row_weighted(
                Array1::<f64>::ones(design.nrows()).view(),
            ),
            fisher_w_override: None,
            max_iter: 100,
            tol: 1.0e-12,
        })
        .expect("binomial fit must succeed");
        // First-order optimality: ∇F(β̂) = 0 (engine never used this gradient).
        let g = fd_grad(&fit.coefficients, |b| {
            binomial_objective(&design, &y, &penalty, &lambdas, b)
        });
        assert!(
            g < 1.0e-6,
            "binomial penalized gradient at β̂ must vanish (max |∂F| = {g})"
        );

        // Fitted probabilities reproduce σ(X β̂) and deviance = −2 log L.
        let (n, p) = design.dim();
        let k = y.ncols();
        let mut log_lik = 0.0_f64;
        for row in 0..n {
            for a in 0..k {
                let mut eta = 0.0_f64;
                for i in 0..p {
                    eta += design[[row, i]] * fit.coefficients[[i, a]];
                }
                let mu = logistic(eta);
                assert!(
                    (fit.fitted_probabilities[[row, a]] - mu).abs() < 1.0e-10,
                    "fitted probability must equal σ(X β̂)"
                );
                let muc = mu.clamp(1.0e-12, 1.0 - 1.0e-12);
                let yv = y[[row, a]];
                log_lik += yv * muc.ln() + (1.0 - yv) * (1.0 - muc).ln();
            }
        }
        assert!(
            (fit.deviance - (-2.0 * log_lik)).abs() < 1.0e-9,
            "deviance must equal −2 log L"
        );
    }

    #[test]
    fn binomial_joint_solve_decouples_into_single_column_solves() {
        // Parity: the row-diagonal Fisher block means the K-column joint solve
        // must reproduce, column for column, an independent single-column
        // penalized logistic Newton solve. This is the defining property the
        // shared engine preserves for the independent-binomial family.
        let (design, y, penalty, lambdas) = binomial_fixture();
        let joint = fit_penalized_binomial_multi(BinomialMultiFitInputs {
            design: design.view(),
            y: y.view(),
            link: logit_link(),
            offset: None,
            penalty: penalty.view(),
            lambdas: lambdas.view(),
            measure: gam_problem::SeparableCellMeasure::row_weighted(
                Array1::<f64>::ones(design.nrows()).view(),
            ),
            fisher_w_override: None,
            max_iter: 100,
            tol: 1.0e-12,
        })
        .expect("joint fit must succeed");

        let k = y.ncols();
        for a in 0..k {
            // Single-column problem: one binomial response, one λ.
            let y_col = y.column(a).to_owned().insert_axis(ndarray::Axis(1));
            let lam = Array1::from(vec![lambdas[a]]);
            let single = fit_penalized_binomial_multi(BinomialMultiFitInputs {
                design: design.view(),
                y: y_col.view(),
                link: logit_link(),
                offset: None,
                penalty: penalty.view(),
                lambdas: lam.view(),
                measure: gam_problem::SeparableCellMeasure::row_weighted(
                    Array1::<f64>::ones(design.nrows()).view(),
                ),
                fisher_w_override: None,
                max_iter: 100,
                tol: 1.0e-12,
            })
            .expect("single-column fit must succeed");
            for i in 0..design.ncols() {
                let dj = joint.coefficients[[i, a]];
                let ds = single.coefficients[[i, 0]];
                assert!(
                    (dj - ds).abs() < 1.0e-8,
                    "joint column {a} coef {i} ({dj}) must match single-column solve ({ds})"
                );
            }
        }
    }

    #[test]
    fn multinomial_engine_hits_optimum_and_is_self_consistent() {
        let (design, y, penalty, lambdas) = multinomial_fixture();
        let fit = fit_penalized_multinomial(MultinomialFitInputs {
            design: design.view(),
            y_one_hot: y.view(),
            penalty: penalty.view(),
            lambdas: lambdas.view(),
            row_weights: None,
            fisher_w_override: None,
            max_iter: 100,
            tol: 1.0e-12,
        })
        .expect("multinomial fit must succeed");
        // First-order optimality: ∇F(β̂) = 0.
        let g = fd_grad(&fit.coefficients_active, |b| {
            multinomial_objective(&design, &y, &penalty, &lambdas, b)
        });
        assert!(
            g < 1.0e-6,
            "multinomial penalized gradient at β̂ must vanish (max |∂F| = {g})"
        );

        // Fitted probabilities are a valid simplex per row and reproduce the
        // softmax of X β̂; deviance = −2 log L.
        let (n, p) = design.dim();
        let k = y.ncols();
        let m = k - 1;
        let mut log_lik = 0.0_f64;
        let mut eta_active = vec![0.0_f64; m];
        for row in 0..n {
            for a in 0..m {
                let mut eta = 0.0_f64;
                for i in 0..p {
                    eta += design[[row, i]] * fit.coefficients_active[[i, a]];
                }
                eta_active[a] = eta;
            }
            let probs = softmax_ref(&eta_active);
            let mut row_sum = 0.0_f64;
            for c in 0..k {
                assert!(
                    (fit.fitted_probabilities[[row, c]] - probs[c]).abs() < 1.0e-10,
                    "fitted probability must equal softmax(X β̂)"
                );
                row_sum += fit.fitted_probabilities[[row, c]];
                let yc = y[[row, c]];
                if yc != 0.0 {
                    log_lik += yc * probs[c].ln();
                }
            }
            assert!(
                (row_sum - 1.0).abs() < 1.0e-10,
                "fitted probabilities must sum to 1 per row"
            );
        }
        assert!(
            (fit.deviance - (-2.0 * log_lik)).abs() < 1.0e-9,
            "deviance must equal −2 log L"
        );
    }

    #[test]
    fn multinomial_rank_deficient_block_takes_the_minimum_norm_step_not_crash() {
        // Issue #557: a rank-deficient class block under a tiny per-class λ used
        // to make faer's Bunch–Kaufman fallback back-substitute through near-zero
        // pivots into a non-finite Newton step δ, and the solver aborted with
        // "Newton step is non-finite". The Newton step must instead be the
        // minimum-norm solution on the penalized Hessian's resolved positive
        // eigenspace: the null direction takes no step, δ stays finite, and the
        // backtracking line search converges to the penalized optimum.
        //
        // Construct an exactly rank-deficient design: column 2 is a perfect
        // duplicate of column 1, so XᵀWX is singular along (e₁ − e₂) for every
        // class, and we drive the corresponding λ to a tiny value so the penalty
        // cannot regularize that null direction. A non-robust solver crashes
        // here; the minimum-norm step must produce a finite, self-consistent fit.
        let n = 50;
        let p = 4;
        let k = 4;
        let design = Array2::<f64>::from_shape_fn((n, p), |(i, j)| match j {
            0 => 1.0,
            1 => ((i + 1) as f64 * 0.23).sin(),
            2 => ((i + 1) as f64 * 0.23).sin(), // exact duplicate of column 1
            _ => ((i + 1) as f64 * 0.19).cos(),
        });
        let mut y = Array2::<f64>::zeros((n, k));
        for i in 0..n {
            y[[i, (i * 5 + 2) % k]] = 1.0;
        }
        // Penalty touches only the smooth-ish columns 1..p; columns 0/1/2 share
        // the collinearity, and a near-zero λ leaves the (e₁ − e₂) null direction
        // unregularized — exactly the rank-deficient regime that triggered #557.
        let mut penalty = Array2::<f64>::zeros((p, p));
        penalty[[3, 3]] = 1.0;
        // #2344: K per-class lambdas (reference class included).
        let lambdas = Array1::from(vec![1.0e-10_f64, 1.0e-10, 1.0e-10, 1.0e-10]);

        let fit = fit_penalized_multinomial(MultinomialFitInputs {
            design: design.view(),
            y_one_hot: y.view(),
            penalty: penalty.view(),
            lambdas: lambdas.view(),
            row_weights: None,
            fisher_w_override: None,
            max_iter: 200,
            tol: 1.0e-10,
        })
        .expect("rank-deficient multinomial fit must NOT crash (#557): the minimum-norm step recovers it");

        // Every coefficient and fitted probability must be finite (no inf/NaN
        // leaked from the near-singular solve).
        for &c in fit.coefficients_active.iter() {
            assert!(c.is_finite(), "coefficient must be finite, got {c}");
        }
        for &pr in fit.fitted_probabilities.iter() {
            assert!(
                pr.is_finite() && (-1.0e-9..=1.0 + 1.0e-9).contains(&pr),
                "fitted probability must be a finite simplex entry, got {pr}"
            );
        }
        // Rows must remain on the simplex.
        let (nn, kk) = fit.fitted_probabilities.dim();
        for row in 0..nn {
            let s: f64 = (0..kk).map(|c| fit.fitted_probabilities[[row, c]]).sum();
            assert!(
                (s - 1.0).abs() < 1.0e-9,
                "row {row} probabilities must sum to 1, got {s}"
            );
        }

        // The recovered fit must satisfy first-order optimality of the penalized
        // objective along every NON-NULL coordinate. The (e₁ − e₂) null
        // direction is unidentified (the minimum-norm step never moves along it),
        // so the gradient is exactly zero along every identified direction; a
        // central finite difference of F over the full coefficient matrix is
        // dominated by the identified part and must be small.
        let g = fd_grad(&fit.coefficients_active, |b| {
            multinomial_objective(&design, &y, &penalty, &lambdas, b)
        });
        assert!(
            g < 1.0e-4,
            "penalized objective gradient at the recovered β̂ must (near-)vanish \
             along identified directions (max |∂F| = {g})"
        );
    }
}

#[cfg(test)]
mod covariance_decline_tests {
    use super::*;
    use ndarray::array;

    /// A singular positive-semidefinite penalized Hessian gets the positive-
    /// eigenspace pseudoinverse: the unidentified direction `(1, −1)/√2` carries
    /// no variance and the identified one carries `1/2`.
    #[test]
    fn singular_psd_hessian_covariance_is_the_positive_pseudoinverse() {
        let hessian = array![[1.0, 1.0], [1.0, 1.0]];
        let cov = PenalizedCurvature::factor(&hessian, "singular fixture")
            .and_then(|curvature| curvature.covariance(2, "singular fixture"))
            .expect("a singular positive-semidefinite Hessian has a pseudoinverse covariance");
        assert!(
            cov.iter().all(|value| (value - 0.25).abs() <= 1e-12),
            "covariance {cov:?} must be (1/2)·uuᵀ with u = (1, 1)/√2"
        );
    }

    /// An indefinite penalized Hessian at a mode is a typed decline carrying its
    /// inertia, not a pseudoinverse that drops the negative direction.
    #[test]
    fn indefinite_hessian_covariance_is_a_typed_decline_with_its_inertia() {
        let hessian = array![[3.0, 0.0], [0.0, -2.0]];
        let result = PenalizedCurvature::factor(&hessian, "indefinite fixture")
            .and_then(|curvature| curvature.covariance(2, "indefinite fixture"));
        assert!(
            matches!(
                &result,
                Err(EstimationError::LaplacePrecisionIndefinite { inertia, min_eigenvalue, .. })
                    if (inertia.positive(), inertia.zero(), inertia.negative()) == (1, 0, 1)
                        && (min_eigenvalue + 2.0).abs() <= 1e-12
            ),
            "expected the typed indefinite decline with inertia (1, 0, 1), got {result:?}"
        );
    }
}
