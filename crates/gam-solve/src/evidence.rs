//! Comparison of fitted models: predictive stacking weights, the ranked model
//! comparison, and the coupling structure of a Hessian.
//!
//! Evidence here is the **negative** log evidence, so lower wins.

use faer::Side;
use gam_runtime::warm_start::{Fingerprint, Fingerprinter};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::priority_selection::{PriorityCandidate, rank_priority_candidates};
use gam_linalg::faer_ndarray::FaerEigh;

/// Normalization applied before ranking topology candidates.
///
/// A negative log evidence is fixed only up to an additive constant carried by
/// the DATA — the unit the response is measured in contributes exactly such a
/// constant — so the divisor applied before ranking must be COMMON to the
/// candidates, or that shared constant lands on them unequally and can reverse
/// the race. The observation count of one race is common to it; a candidate's
/// own effective dimension is not, which is why there is no per-effective-
/// dimension scale (#4556): with costs 1 and 3 at effective dimensions 1 and 2
/// it ranked the first candidate first (1.0 vs 1.5) and, after adding the same
/// constant 4 to both, the second (5.0 vs 3.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopologyScoreScale {
    /// Compare negative log evidence per observation row.
    PerObservation,
}

/// Convergence controls for stacking retained topology predictive densities.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct StackingConfig {
    /// Exhaustion-escalation bound on solver iterations. It never selects the
    /// weights: exhausting it without the KKT certificate is an error, so an
    /// uncertified iterate can never feed model selection.
    pub max_iter: usize,
    /// Simplex-KKT residual the solution must certify before it is returned.
    /// The residual is scale-free: the KKT multiplier of the stacking problem
    /// is exactly 1, so `g_k − 1` is already a relative stationarity measure.
    pub kkt_tol: f64,
}

impl Default for StackingConfig {
    fn default() -> Self {
        Self {
            max_iter: 256,
            kkt_tol: f64::EPSILON.sqrt(),
        }
    }
}

/// Auditable global-optimality certificate for a stacking solution.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct StackingCertificate {
    /// Achieved held-out mean log predictive density.
    pub mean_log_score: f64,
    /// Frank-Wolfe/KKT duality gap `max_k g_k - w·g`. Concavity makes this
    /// an upper bound on objective suboptimality.
    pub duality_gap: f64,
    /// Absolute simplex mass residual `|Σw - 1|`.
    pub simplex_residual: f64,
    /// Error in the analytic multiplier identity `w·g = 1`.
    pub multiplier_residual: f64,
    /// Largest complementary-slackness residual `w_k |g_k - w·g|`.
    pub complementarity_residual: f64,
}

impl StackingCertificate {
    pub fn residual(&self) -> f64 {
        self.duality_gap
            .max(self.simplex_residual)
            .max(self.multiplier_residual)
            .max(self.complementarity_residual)
    }
}

/// Serializable work state carried by a stacking exhaustion error. Weights stay
/// aligned to the original input columns; no candidate is silently dropped.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StackingCheckpoint {
    pub weights: Array1<f64>,
    pub completed_iterations: usize,
    density_fingerprint: Fingerprint,
}

/// Typed stacking failure. In particular, exhaustion carries both its
/// certificate evidence and an exact checkpoint rather than returning weights.
#[derive(Debug, Clone)]
pub enum StackingError {
    InvalidInput {
        message: String,
    },
    NumericalFailure {
        message: String,
        certificate: Option<StackingCertificate>,
        checkpoint: Option<StackingCheckpoint>,
    },
    DidNotConverge {
        max_iterations: usize,
        tolerance: f64,
        certificate: StackingCertificate,
        checkpoint: StackingCheckpoint,
    },
}

impl std::fmt::Display for StackingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput { message } => write!(f, "invalid stacking problem: {message}"),
            Self::NumericalFailure {
                message,
                certificate,
                checkpoint,
            } => write!(
                f,
                "stacking numerical failure: {message} (certificate residual {}, checkpoint iterations {})",
                certificate.map_or(f64::NAN, |value| value.residual()),
                checkpoint
                    .as_ref()
                    .map_or(0, |value| value.completed_iterations)
            ),
            Self::DidNotConverge {
                max_iterations,
                tolerance,
                certificate,
                checkpoint,
            } => write!(
                f,
                "stacking did not certify after {max_iterations} additional iterations (total {}): KKT residual {:.6e} exceeds tolerance {:.3e}; resume from the carried weights checkpoint",
                checkpoint.completed_iterations,
                certificate.residual(),
                tolerance
            ),
        }
    }
}

impl std::error::Error for StackingError {}

/// Simplex weights for retained topology candidates plus their verified global
/// optimum certificate.
#[derive(Debug, Clone)]
pub struct StackingWeights {
    pub weights: Array1<f64>,
    pub iterations: usize,
    pub certificate: StackingCertificate,
}

impl StackingWeights {
    pub fn mean_log_score(&self) -> f64 {
        self.certificate.mean_log_score
    }
}

struct StackingProblem {
    scaled_density: Array2<f64>,
    row_log_scale: Array1<f64>,
}

impl StackingProblem {
    fn from_log_density(log_density: ArrayView2<'_, f64>) -> Result<Self, StackingError> {
        let n_obs = log_density.nrows();
        let n_cand = log_density.ncols();
        if n_cand == 0 || n_obs == 0 {
            return Err(StackingError::InvalidInput {
                message: "at least one candidate and one held-out row are required".to_string(),
            });
        }
        if let Some(((row, col), value)) = log_density
            .indexed_iter()
            .find(|(_, value)| value.is_nan() || **value == f64::INFINITY)
        {
            return Err(StackingError::InvalidInput {
                message: format!(
                    "log density at row {row}, candidate {col} is {value}; NaN and +infinity are not predictive densities"
                ),
            });
        }
        let mut scaled_density = Array2::<f64>::zeros((n_obs, n_cand));
        let mut row_log_scale = Array1::<f64>::zeros(n_obs);
        for row in 0..n_obs {
            let row_max = (0..n_cand)
                .map(|col| log_density[[row, col]])
                .fold(f64::NEG_INFINITY, f64::max);
            if !row_max.is_finite() {
                return Err(StackingError::InvalidInput {
                    message: format!(
                        "held-out row {row} has zero density under every candidate; deleting it would change the stacking target"
                    ),
                });
            }
            row_log_scale[row] = row_max;
            for col in 0..n_cand {
                let value = log_density[[row, col]];
                if value.is_finite() {
                    scaled_density[[row, col]] = (value - row_max).exp();
                }
            }
        }
        Ok(Self {
            scaled_density,
            row_log_scale,
        })
    }

    fn evaluate(
        &self,
        weights: ArrayView1<'_, f64>,
    ) -> Result<(Array1<f64>, StackingCertificate, f64), String> {
        let n = self.scaled_density.nrows();
        let k = self.scaled_density.ncols();
        let mass = weights.sum();
        if weights.len() != k
            || weights
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
            || !(mass.is_finite() && mass > 0.0)
        {
            return Err(
                "checkpoint weights are not a finite nonnegative simplex vector".to_string(),
            );
        }
        let mut gradient = Array1::<f64>::zeros(k);
        let mut centered_objective = 0.0_f64;
        let mut mean_log_score = 0.0_f64;
        for row in 0..n {
            let mut mixture = 0.0_f64;
            for col in 0..k {
                mixture += weights[col] * self.scaled_density[[row, col]];
            }
            if !(mixture.is_finite() && mixture > 0.0) {
                return Err(format!(
                    "candidate mixture lost held-out row {row} (scaled density {mixture})"
                ));
            }
            let log_mixture = mixture.ln();
            centered_objective += log_mixture / n as f64;
            let log_score = self.row_log_scale[row] + log_mixture;
            let count = (row + 1) as f64;
            mean_log_score = mean_log_score * ((count - 1.0) / count) + log_score / count;
            for col in 0..k {
                gradient[col] += self.scaled_density[[row, col]] / mixture / n as f64;
            }
        }
        if !centered_objective.is_finite()
            || !mean_log_score.is_finite()
            || gradient.iter().any(|value| !value.is_finite())
        {
            return Err("objective or analytic gradient became non-finite".to_string());
        }
        let multiplier = weights.dot(&gradient);
        let max_gradient = gradient.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let certificate = StackingCertificate {
            mean_log_score,
            duality_gap: (max_gradient - multiplier).max(0.0),
            simplex_residual: (mass - 1.0).abs(),
            multiplier_residual: (multiplier - 1.0).abs(),
            complementarity_residual: weights
                .iter()
                .zip(gradient.iter())
                .map(|(&weight, &gain)| weight * (gain - multiplier).abs())
                .fold(0.0_f64, f64::max),
        };
        Ok((gradient, certificate, centered_objective))
    }

    fn centered_objective(&self, weights: ArrayView1<'_, f64>) -> Option<f64> {
        let n = self.scaled_density.nrows();
        let mut objective = 0.0_f64;
        for row in 0..n {
            let mixture = self.scaled_density.row(row).dot(&weights);
            if !(mixture.is_finite() && mixture > 0.0) {
                return None;
            }
            objective += mixture.ln() / n as f64;
        }
        objective.is_finite().then_some(objective)
    }
}

/// Solve the stacking-of-predictive-distributions weight problem from a
/// per-observation held-out log-density table `log_density[i, k] = log p_k(y_i)`.
///
/// This belongs on the evidence surface rather than in a separate solver: it is
/// the topology/evidence consumer that replaces winner-take-all only when the
/// caller has retained candidate fits and per-point held-out densities.
///
/// ## Optimality certificate
///
/// The objective `f(w) = mean_i log Σ_k w_k p_ik` is concave on the simplex,
/// so first-order KKT conditions are necessary AND sufficient for the global
/// optimum. With `g_k = ∂f/∂w_k = mean_i p_ik / mix_i`, the simplex multiplier
/// is exactly `Σ_k w_k g_k = 1`, so the KKT system is `g_k ≤ 1` for every
/// candidate with `w_k · (1 − g_k) = 0` (complementary slackness). Iterates
/// use an analytic reduced-space Newton step on the current simplex face; an
/// exact concave line solve toward the most violated vertex activates a
/// candidate or globalizes a singular Newton system. The solve returns only
/// after the Frank-Wolfe duality gap and all primal/KKT residuals are verified
/// below `config.kkt_tol`. Exhaustion carries the full certificate and a
/// resumable weights checkpoint; uncertified weights never reach selection.
pub fn solve_stacking_weights(
    log_density: ArrayView2<'_, f64>,
    config: StackingConfig,
) -> Result<StackingWeights, StackingError> {
    solve_stacking_weights_impl(log_density, config, None)
}

fn solve_stacking_weights_impl(
    log_density: ArrayView2<'_, f64>,
    config: StackingConfig,
    checkpoint: Option<&StackingCheckpoint>,
) -> Result<StackingWeights, StackingError> {
    if config.max_iter == 0 {
        return Err(StackingError::InvalidInput {
            message: "max_iter must be positive".to_string(),
        });
    }
    let numerical_floor = f64::EPSILON.sqrt();
    if !config.kkt_tol.is_finite() || config.kkt_tol < numerical_floor {
        return Err(StackingError::InvalidInput {
            message: format!(
                "kkt_tol must be finite and at least the floating-point resolution floor {numerical_floor:.3e}"
            ),
        });
    }
    let density_fingerprint = evidence_matrix_fingerprint("stacking-log-density-v1", log_density);
    let problem = StackingProblem::from_log_density(log_density)?;
    let k = problem.scaled_density.ncols();
    let (mut weights, completed_before) = if let Some(checkpoint) = checkpoint {
        if checkpoint.density_fingerprint != density_fingerprint {
            return Err(StackingError::InvalidInput {
                message: "checkpoint belongs to a different held-out density table".to_string(),
            });
        }
        if checkpoint.weights.len() != k {
            return Err(StackingError::InvalidInput {
                message: format!(
                    "checkpoint has {} weights but the density table has {k} candidates",
                    checkpoint.weights.len()
                ),
            });
        }
        let mut weights = checkpoint.weights.clone();
        let mass = weights.sum();
        if weights
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
            || !mass.is_finite()
            || (mass - 1.0).abs() > config.kkt_tol
        {
            return Err(StackingError::InvalidInput {
                message: "checkpoint weights must be a finite nonnegative simplex vector"
                    .to_string(),
            });
        }
        weights.mapv_inplace(|value| value / mass);
        (weights, checkpoint.completed_iterations)
    } else {
        (Array1::<f64>::from_elem(k, 1.0 / k as f64), 0)
    };

    for additional_iterations in 0..=config.max_iter {
        let completed_iterations = completed_before + additional_iterations;
        let checkpoint = StackingCheckpoint {
            weights: weights.clone(),
            completed_iterations,
            density_fingerprint,
        };
        let (gradient, certificate, objective) =
            problem.evaluate(weights.view()).map_err(|message| {
                StackingError::NumericalFailure {
                    message,
                    certificate: None,
                    checkpoint: Some(checkpoint.clone()),
                }
            })?;
        if certificate.residual() <= config.kkt_tol {
            return Ok(StackingWeights {
                weights,
                iterations: completed_iterations,
                certificate,
            });
        }
        if additional_iterations == config.max_iter {
            return Err(StackingError::DidNotConverge {
                max_iterations: config.max_iter,
                tolerance: config.kkt_tol,
                certificate,
                checkpoint,
            });
        }

        let max_gradient_col = gradient
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index)
            .expect("stacking has at least one candidate");
        let candidate = stacking_newton_step(&problem, weights.view(), gradient.view(), objective)
            .or_else(|| {
                stacking_vertex_step(&problem, weights.view(), max_gradient_col, objective)
            })
            .ok_or_else(|| StackingError::NumericalFailure {
                message: "positive KKT gap remained but neither the analytic Newton direction nor the exact vertex line solve produced a representable ascent step".to_string(),
                certificate: Some(certificate),
                checkpoint: Some(checkpoint),
            })?;
        weights = candidate;
    }
    Err(StackingError::NumericalFailure {
        message: format!(
            "stacking solver exhausted its inclusive iteration budget ({}) without producing a \
             terminal verdict",
            config.max_iter
        ),
        certificate: None,
        checkpoint: None,
    })
}

fn stacking_newton_step(
    problem: &StackingProblem,
    weights: ArrayView1<'_, f64>,
    gradient: ArrayView1<'_, f64>,
    objective: f64,
) -> Option<Array1<f64>> {
    let active: Vec<usize> = weights
        .iter()
        .enumerate()
        .filter_map(|(index, &weight)| (weight > 0.0).then_some(index))
        .collect();
    if active.len() < 2 {
        return None;
    }
    let reference_position = active
        .iter()
        .enumerate()
        .max_by(|left, right| weights[*left.1].total_cmp(&weights[*right.1]))
        .map(|(position, _)| position)?;
    let reference = active[reference_position];
    let free: Vec<usize> = active
        .iter()
        .copied()
        .filter(|&index| index != reference)
        .collect();
    let dimension = free.len();
    let n = problem.scaled_density.nrows();
    let mut information = Array2::<f64>::zeros((dimension, dimension));
    for row in 0..n {
        let mixture = problem.scaled_density.row(row).dot(&weights);
        if !(mixture.is_finite() && mixture > 0.0) {
            return None;
        }
        let reference_density = problem.scaled_density[[row, reference]];
        let contrasts: Vec<f64> = free
            .iter()
            .map(|&col| (problem.scaled_density[[row, col]] - reference_density) / mixture)
            .collect();
        for left in 0..dimension {
            for right in 0..=left {
                information[[left, right]] += contrasts[left] * contrasts[right] / n as f64;
                information[[right, left]] = information[[left, right]];
            }
        }
    }
    let reduced_gradient =
        Array1::from_iter(free.iter().map(|&col| gradient[col] - gradient[reference]));
    let (eigenvalues, eigenvectors) = information.eigh(Side::Lower).ok()?;
    let spectral_scale = eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    if !(spectral_scale.is_finite() && spectral_scale > 0.0) {
        return None;
    }
    let rank_tolerance = f64::EPSILON * (dimension as f64) * spectral_scale;
    let projected = eigenvectors.t().dot(&reduced_gradient);
    let mut spectral_step = Array1::<f64>::zeros(dimension);
    for index in 0..dimension {
        if eigenvalues[index] > rank_tolerance {
            spectral_step[index] = projected[index] / eigenvalues[index];
        }
    }
    let reduced_step = eigenvectors.dot(&spectral_step);
    let ascent = reduced_gradient.dot(&reduced_step);
    if !(ascent.is_finite() && ascent > 0.0) {
        return None;
    }
    let mut direction = Array1::<f64>::zeros(weights.len());
    for (position, &col) in free.iter().enumerate() {
        direction[col] = reduced_step[position];
    }
    direction[reference] = -reduced_step.sum();
    let mut step = 1.0_f64;
    let mut boundary = None;
    for col in 0..weights.len() {
        if direction[col] < 0.0 {
            let candidate = -weights[col] / direction[col];
            if candidate < step {
                step = candidate;
                boundary = Some(col);
            }
        }
    }
    loop {
        let mut candidate = &weights + &(direction.mapv(|value| step * value));
        if let Some(col) = boundary {
            if step == -weights[col] / direction[col] {
                candidate[col] = 0.0;
            }
        }
        for value in candidate.iter_mut() {
            if *value < 0.0 && *value >= -f64::EPSILON {
                *value = 0.0;
            }
        }
        let mass = candidate.sum();
        if mass.is_finite() && mass > 0.0 {
            candidate.mapv_inplace(|value| value / mass);
            if problem
                .centered_objective(candidate.view())
                .is_some_and(|value| value > objective)
            {
                return Some(candidate);
            }
        }
        let next_step = 0.5 * step;
        if next_step == step || next_step == 0.0 {
            return None;
        }
        step = next_step;
        boundary = None;
    }
}

fn stacking_vertex_step(
    problem: &StackingProblem,
    weights: ArrayView1<'_, f64>,
    vertex: usize,
    objective: f64,
) -> Option<Array1<f64>> {
    let derivative = |step: f64| -> f64 {
        let mut value = 0.0_f64;
        let n = problem.scaled_density.nrows();
        for row in 0..n {
            let current = problem.scaled_density.row(row).dot(&weights);
            let target = problem.scaled_density[[row, vertex]];
            let mixture = (1.0 - step) * current + step * target;
            if mixture <= 0.0 {
                return f64::NEG_INFINITY;
            }
            value += (target - current) / mixture / n as f64;
        }
        value
    };
    if derivative(0.0) <= 0.0 {
        return None;
    }
    let mut step = if derivative(1.0) >= 0.0 {
        1.0
    } else {
        let mut lower = 0.0_f64;
        let mut upper = 1.0_f64;
        while upper - lower > f64::EPSILON.sqrt() {
            let middle = 0.5 * (lower + upper);
            if derivative(middle) > 0.0 {
                lower = middle;
            } else {
                upper = middle;
            }
        }
        0.5 * (lower + upper)
    };
    loop {
        let mut candidate = weights.mapv(|weight| (1.0 - step) * weight);
        candidate[vertex] += step;
        if problem
            .centered_objective(candidate.view())
            .is_some_and(|value| value > objective)
        {
            return Some(candidate);
        }
        let next_step = 0.5 * step;
        if next_step == step || next_step == 0.0 {
            return None;
        }
        step = next_step;
    }
}

fn evidence_matrix_fingerprint(namespace: &str, values: ArrayView2<'_, f64>) -> Fingerprint {
    let mut hasher = Fingerprinter::new();
    hasher.write_str(namespace);
    hasher.write_usize(values.nrows());
    hasher.write_usize(values.ncols());
    // Hash logical row-major iteration order rather than the backing storage,
    // so an equivalent strided view resumes the same mathematical problem.
    for &value in values {
        hasher.write_f64(value);
    }
    hasher.finalize()
}

/// Criterion `compare_models` ranks on. It is the one ranking estimand; the
/// REML/LAML `score_table` is a diagnostic beside it.
pub const COMPARISON_CRITERION: &str = "aic_corrected";

/// One fitted model in a model comparison, read from its fitted summary.
///
/// Every field is required: a model that cannot publish its corrected AIC is
/// refused before it becomes a candidate, with the summary's own reason.
///
/// # What the comparability checks establish (#4556 P3)
///
/// An AIC gap is an evidence ratio only between two fits of one experiment: the
/// same response, the same weights, the same base measure. `check_comparable`
/// establishes that from [`ComparisonCandidate::response_fingerprint`], the
/// value identity of the response and the prior weights, taken where the fit
/// read those rows and carried on the fit result, the saved payload and the
/// summary. Two candidates whose fingerprints disagree are refused: they read
/// different data.
///
/// A candidate that carries no fingerprint — a model saved before the fit
/// recorded one, or a route whose response is not a `(response, weights)` pair
/// — establishes no provenance, and the pair is then held to the NECESSARY
/// conditions the published summaries do carry: the family label, the training
/// row count, and the intercept-only deviance, which is a function of the
/// response, the weights and the family and of nothing the model chooses. Those
/// refuse a mismatch and do not establish a match, and the refusal text says
/// which of the two standards it applied.
#[derive(Clone, Debug)]
pub struct ComparisonCandidate {
    pub name: String,
    /// Response-family label. Candidates of different families are refused:
    /// their log-likelihoods live on different base measures (#1384).
    pub family: String,
    /// Training observations. Candidates fit on different `n` are refused:
    /// `−2ℓ` grows with `n`, so their AIC gap is not an evidence ratio.
    pub n_obs: usize,
    /// Value identity of the rows this fit was trained on — the response and
    /// the prior weights, by value
    /// ([`crate::model_types::training_response_fingerprint`], #4556 P3).
    ///
    /// This is the field that ESTABLISHES one experiment rather than failing to
    /// contradict it: two candidates whose fingerprints disagree read different
    /// data, whatever their row counts, families and null deviances say, and are
    /// refused. `None` is an absence of established provenance — a model saved
    /// before the fit recorded one, or a route whose response is not a
    /// `(response, weights)` pair — and the pair is then tested on the
    /// necessary conditions below, which is what the refusal says.
    pub response_fingerprint: Option<u64>,
    /// Deviance of the intercept-only model on the training data, when the fit
    /// publishes one.
    ///
    /// It is a function of the response, the prior weights and the family, and
    /// of nothing the candidate model chooses — no design, no smoothing, no
    /// basis. Two fits of one family on one response therefore compute it from
    /// the same inputs by the same code and agree; two that disagree were not
    /// fit to the same response, whatever their `n`. `None` for a fit with no
    /// single intercept, with an offset, or saved before the value was
    /// recorded, and that case is tested on `n` and the family alone.
    pub null_deviance: Option<f64>,
    /// Wood–Pya–Säfken smoothing-corrected AIC `−2ℓ + 2·(τ + p_scale)`, the
    /// ranking criterion.
    pub aic_corrected: f64,
    /// AIC conditional on `λ̂`, `−2ℓ + 2·(tr(F) + p_scale)`, reported beside
    /// the ranking for reference only.
    pub aic_conditional: f64,
    /// Corrected EDF `τ = tr(F) + tr(X'WX·C)/s`.
    pub edf_corrected: f64,
    /// Conditional EDF `tr(F)`.
    pub edf_conditional: f64,
    /// Comparable (Tierney-Kadane normalized) REML/LAML criterion, or `None`
    /// for a fit without one. Diagnostic only; never ranks.
    pub reml_score: Option<f64>,
}

/// Result of [`compare_models`], serialized verbatim by every frontend.
#[derive(Clone, Debug, Serialize)]
pub struct ModelComparison {
    /// Always [`COMPARISON_CRITERION`].
    pub criterion: &'static str,
    /// Rows ordered by ascending `aic_corrected`; the first row is the winner.
    pub ranking: Vec<RankedRow>,
    pub winner: String,
    pub evidence_summary: String,
    /// REML/LAML criterion per model, in ranking order. See [`ScoreRow`] for
    /// when its gaps are meaningful.
    pub score_table: Vec<ScoreRow>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RankedRow {
    pub name: String,
    pub aic_corrected: f64,
    /// `aic_corrected − min aic_corrected`, `>= 0` by construction, so it
    /// never contradicts the declared winner (#1465).
    pub delta_aic: f64,
    /// Akaike evidence ratio of the winner over this row, `exp(½·delta_aic)`
    /// (Burnham & Anderson; #2124). A relative likelihood, not a Bayes factor:
    /// it integrates over no prior. `None` when it exceeds `f64` range; the
    /// gap itself is `delta_aic`.
    pub evidence_ratio: Option<f64>,
    pub aic_conditional: f64,
    pub edf_corrected: f64,
    pub edf_conditional: f64,
}

/// One row of the diagnostic REML/LAML score table.
///
/// A REML/LAML gap between two fits is a log restricted-evidence ratio only
/// when the fits share the family, the data, and the unpenalized fixed-effect
/// space (identical parametric terms and penalty null spaces): REML integrates
/// the penalized coefficients but conditions on that space, so fits with
/// different fixed effects have restricted likelihoods on different
/// error contrasts. Nested smooths added to a common parametric part qualify;
/// a parametric term added or removed does not. The table is reported for that
/// case and never decides the winner.
#[derive(Clone, Debug, Serialize)]
pub struct ScoreRow {
    pub name: String,
    pub reml_score: Option<f64>,
    /// `reml_score − min reml_score` over the candidates that have one.
    pub delta_reml: Option<f64>,
    /// `exp(delta_reml)`: the restricted-evidence ratio of the best-scoring fit
    /// over this one, at plug-in `λ̂`, under the shared fixed-effect condition
    /// above. `None` without a `delta_reml` or when the ratio exceeds `f64`
    /// range.
    pub reml_criterion_ratio_best_over_model: Option<f64>,
    pub effective_dof: f64,
}

/// Refuse candidates that no information criterion can compare: different
/// response families or different observation counts.
fn check_comparable(candidates: &[&ComparisonCandidate]) -> Result<(), String> {
    let Some(first) = candidates.first() else {
        return Err("compare_models requires at least one fit".to_string());
    };
    for cand in candidates {
        // Provenance first: it is the only check that ESTABLISHES one
        // experiment, so a disagreement here is decided before the necessary
        // conditions, which cannot add to it (#4556 P3).
        if let (Some(first_print), Some(cand_print)) =
            (first.response_fingerprint, cand.response_fingerprint)
            && first_print != cand_print
        {
            return Err(format!(
                "compare_models: cannot compare fits trained on different data \
                 (response fingerprints {first_print:#018x} vs {cand_print:#018x}); an AIC gap \
                 is an evidence ratio only between two fits of one experiment. Compare models \
                 fit to the same response, with the same weights, on the same rows."
            ));
        }
        if cand.family != first.family {
            return Err(format!(
                "compare_models: cannot compare fits of different response families \
                 ('{}' vs '{}'); their log-likelihoods are on incomparable base measures. \
                 Compare models fit to the same response under the same family.",
                first.family, cand.family
            ));
        }
        if cand.n_obs != first.n_obs {
            return Err(format!(
                "compare_models: cannot compare fits made on a different number of \
                 observations (n={} vs n={}); AIC scales with the sample size, so their \
                 difference is not an evidence ratio. Compare models fit to the same \
                 response, with the same weights, on the same rows.",
                first.n_obs, cand.n_obs
            ));
        }
        // The intercept-only deviance is a function of the response, the weights
        // and the family alone, so two fits of one experiment compute it from
        // the same inputs by the same code. It is a sum of `n` non-negative
        // per-row contributions, so its own forward error is
        // `γ_n·null_deviance`; a difference wider than the two values' bands
        // together is not rounding, it is different data (#4556 P3).
        if let (Some(first_null), Some(cand_null)) = (first.null_deviance, cand.null_deviance) {
            let band = gam_linalg::roundoff::accumulation_growth(first.n_obs)
                * (first_null.abs() + cand_null.abs());
            if !((first_null - cand_null).abs() <= band) {
                return Err(format!(
                    "compare_models: cannot compare fits whose intercept-only deviances differ \
                     ({first_null} vs {cand_null}, beyond the {band} their own summation can \
                     explain); that deviance reads the response, the weights and the family and \
                     nothing the model chooses, so these fits were not made on the same data. \
                     Compare models fit to the same response, with the same weights, on the \
                     same rows."
                ));
            }
        }
        for (label, value) in [
            ("aic_corrected", cand.aic_corrected),
            ("aic_conditional", cand.aic_conditional),
            ("edf_corrected", cand.edf_corrected),
            ("edf_conditional", cand.edf_conditional),
        ] {
            if !value.is_finite() {
                return Err(format!(
                    "compare_models: candidate '{}' has non-finite {label} {value}",
                    cand.name
                ));
            }
        }
        if let Some(score) = cand.reml_score
            && !score.is_finite()
        {
            return Err(format!(
                "compare_models: candidate '{}' has non-finite REML/LAML score {score}",
                cand.name
            ));
        }
    }
    Ok(())
}

/// `exp(log_ratio)` when it is a finite `f64`. A ratio past `f64::MAX` is
/// reported as absent rather than `inf`, which JSON cannot carry; the finite
/// log-scale gap beside it remains the exact comparison.
fn representable_exp(log_ratio: f64) -> Option<f64> {
    Some(log_ratio.exp()).filter(|ratio| ratio.is_finite())
}

/// Log Akaike evidence ratio of `a` over `b`, `½·(AIC_c(b) − AIC_c(a))`, on
/// the same corrected AIC and under the same comparability guards as
/// [`compare_models`].
pub fn log_evidence_ratio(
    a: &ComparisonCandidate,
    b: &ComparisonCandidate,
) -> Result<f64, String> {
    check_comparable(&[a, b])?;
    Ok(0.5 * (b.aic_corrected - a.aic_corrected))
}

/// Rank fitted models on their smoothing-corrected AIC: lower wins, with
/// stable original-order tie handling.
///
/// The corrected AIC (Wood, Pya & Säfken 2016) prices the effective degrees
/// of freedom a smooth spends *including* those spent by estimating its
/// smoothing parameter. The conditional AIC `−2ℓ + 2·tr(F)` treats `λ̂` as
/// known and so under-penalises a null smooth whose `λ̂` is finite, and the
/// REML/LAML score collapses its Occam term for the same smooth (#1362).
pub fn compare_models(
    candidates: Vec<ComparisonCandidate>,
) -> Result<ModelComparison, String> {
    check_comparable(&candidates.iter().collect::<Vec<_>>())?;
    let priority_candidates = candidates
        .into_iter()
        .enumerate()
        .map(|(idx, row)| {
            let cost = row.aic_corrected;
            PriorityCandidate::new(row, idx, cost, 0)
        })
        .collect::<Vec<_>>();
    let candidates: Vec<ComparisonCandidate> = rank_priority_candidates(priority_candidates)
        .into_iter()
        .map(|row| row.item)
        .collect();

    let winner = candidates[0].name.clone();
    let best_aic = candidates[0].aic_corrected;
    // Referenced to the genuine minimum REML score so its factors are `>= 1`,
    // not to whichever row the AIC ordering puts first.
    let best_reml = candidates
        .iter()
        .filter_map(|c| c.reml_score)
        .reduce(f64::min);
    let ranking = candidates
        .iter()
        .map(|row| {
            let delta_aic = row.aic_corrected - best_aic;
            RankedRow {
                name: row.name.clone(),
                aic_corrected: row.aic_corrected,
                delta_aic,
                evidence_ratio: representable_exp(0.5 * delta_aic),
                aic_conditional: row.aic_conditional,
                edf_corrected: row.edf_corrected,
                edf_conditional: row.edf_conditional,
            }
        })
        .collect();
    let score_table = candidates
        .iter()
        .map(|row| {
            let delta_reml = best_reml
                .zip(row.reml_score)
                .map(|(best, score)| score - best);
            ScoreRow {
                name: row.name.clone(),
                reml_score: row.reml_score,
                delta_reml,
                reml_criterion_ratio_best_over_model: delta_reml.and_then(representable_exp),
                effective_dof: row.edf_conditional,
            }
        })
        .collect();
    let evidence_summary = match candidates.get(1) {
        // The AIC gap is on the −2·log scale; `format_exp_ratio` exponentiates
        // its argument, so pass the halved gap (#2124).
        Some(runner_up) => format!(
            "{winner} wins by evidence ratio {} over {} (aic_corrected)",
            format_exp_ratio(0.5 * (runner_up.aic_corrected - best_aic)),
            runner_up.name
        ),
        None => format!("{winner} (single fit; no comparison)"),
    };
    Ok(ModelComparison {
        criterion: COMPARISON_CRITERION,
        ranking,
        winner,
        evidence_summary,
        score_table,
    })
}

pub(crate) fn format_exp_ratio(log_ratio: f64) -> String {
    if !log_ratio.is_finite() {
        return "inf".to_string();
    }
    if log_ratio.abs() >= std::f64::consts::LN_10 * 3.0 {
        return format!("1e{:+.1}", log_ratio / std::f64::consts::LN_10);
    }
    format_three_significant(log_ratio.exp())
}

pub(crate) fn format_three_significant(value: f64) -> String {
    if value == 0.0 {
        return "0".to_string();
    }
    if !value.is_finite() {
        return format!("{value}");
    }
    let exponent = value.abs().log10().floor() as i32;
    if exponent >= 3 {
        return format!("{value:.2e}");
    }
    let decimals = (2 - exponent).max(0) as usize;
    let scale = 10f64.powi(decimals as i32);
    let rounded = (value * scale).abs().round() / scale * value.signum();
    format!("{rounded:.decimals$}")
}

// ---------------------------------------------------------------------------
// IFT cascade: ∂u*/∂β → ∂β*/∂ρ → ∂u*/∂ρ
// ---------------------------------------------------------------------------

/// Coupling components of a symmetric coefficient Hessian: the connected
/// components of the graph whose vertices are coefficient indices `0..p` and
/// whose edges are the structurally nonzero off-diagonal entries of `H` (#779).
///
/// Returns a length-`p` vector of component labels in `0..num_components`,
/// where two indices share a label iff they are connected through a chain of
/// nonzero `H[i,j]` couplings. This is the exact structural partition the
/// cone-of-influence sensitivity reuse is keyed on: a smoothing-parameter move
/// whose stationarity-gradient derivative `∂g/∂ρ` is supported only inside one
/// component can change `β = -H⁻¹ ∂g/∂ρ` only inside that same component, so
/// the sensitivity of every *other* component is provably unchanged and may be
/// reused unrecomputed (lazy/local propagation).
///
/// The nonzero test is exact (`!= 0.0`), matching the structural-coupling gate
/// used elsewhere for the joint inner Hessian: a tolerance would risk dropping a
/// genuine (small) coupling edge and silently biasing the propagated sensitivity
/// — the failure mode #779/#740 explicitly guard against. A block-diagonal `H`
/// yields the all-singletons partition (one component per block-decoupled
/// coordinate); a fully coupled `H` yields a single component (no shortcut, the
/// full joint solve is required — and is what the non-coned path performs).
pub(crate) fn coupling_components(hessian: ArrayView2<'_, f64>) -> Vec<usize> {
    let p = hessian.nrows();
    if p == 0 || hessian.ncols() != p {
        return Vec::new();
    }
    // Union-find with path compression and union by size.
    let mut parent: Vec<usize> = (0..p).collect();
    let mut size: Vec<usize> = vec![1; p];

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    for i in 0..p {
        for j in (i + 1)..p {
            // Symmetric structure: an edge exists if either triangle is nonzero,
            // so a numerically one-sided fill still couples the two indices.
            if hessian[[i, j]] != 0.0 || hessian[[j, i]] != 0.0 {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                if ri != rj {
                    let (small, large) = if size[ri] < size[rj] {
                        (ri, rj)
                    } else {
                        (rj, ri)
                    };
                    parent[small] = large;
                    size[large] += size[small];
                }
            }
        }
    }

    // Relabel roots to a dense `0..num_components` range, preserving
    // first-seen order so labels are deterministic.
    let mut label_of_root: Vec<Option<usize>> = vec![None; p];
    let mut next_label = 0usize;
    let mut labels = vec![0usize; p];
    for idx in 0..p {
        let root = find(&mut parent, idx);
        let label = match label_of_root[root] {
            Some(l) => l,
            None => {
                let l = next_label;
                label_of_root[root] = Some(l);
                next_label += 1;
                l
            }
        };
        labels[idx] = label;
    }
    labels
}

/// The cone of influence of a single stationarity-gradient derivative column
/// whose support (the coefficient indices where `∂g/∂ρ_k` is nonzero) lies in
/// `support`: the set of coefficient indices in the same coupling component(s)
/// as that support, given precomputed `labels` from `coupling_components`.
///
/// `β_k = -H⁻¹ ∂g/∂ρ_k` is exactly zero outside this cone, so a confined solve
/// (or reuse of a cached zero) is exact, not an approximation. An empty support
/// (a structurally inactive `ρ_k`, e.g. a rank-0 or out-of-range penalty block)
/// yields an empty cone: the sensitivity is identically zero and no solve is
/// needed at all.
pub(crate) fn cone_of_influence(labels: &[usize], support: &[usize]) -> Vec<usize> {
    if support.is_empty() {
        return Vec::new();
    }
    let mut in_cone_labels: Vec<usize> = support
        .iter()
        .filter_map(|&idx| labels.get(idx).copied())
        .collect();
    in_cone_labels.sort_unstable();
    in_cone_labels.dedup();
    if in_cone_labels.is_empty() {
        return Vec::new();
    }
    (0..labels.len())
        .filter(|idx| in_cone_labels.binary_search(&labels[*idx]).is_ok())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Dense `H⁻¹` apply via explicit inverse (test-only reference solver).
    fn dense_inverse(h: &Array2<f64>) -> Array2<f64> {
        let p = h.nrows();
        let mut aug = Array2::<f64>::zeros((p, 2 * p));
        for i in 0..p {
            for j in 0..p {
                aug[[i, j]] = h[[i, j]];
            }
            aug[[i, p + i]] = 1.0;
        }
        for col in 0..p {
            let mut pivot = col;
            for row in (col + 1)..p {
                if aug[[row, col]].abs() > aug[[pivot, col]].abs() {
                    pivot = row;
                }
            }
            if pivot != col {
                for j in 0..(2 * p) {
                    aug.swap([col, j], [pivot, j]);
                }
            }
            let d = aug[[col, col]];
            for j in 0..(2 * p) {
                aug[[col, j]] /= d;
            }
            for row in 0..p {
                if row == col {
                    continue;
                }
                let f = aug[[row, col]];
                if f != 0.0 {
                    for j in 0..(2 * p) {
                        aug[[row, j]] -= f * aug[[col, j]];
                    }
                }
            }
        }
        let mut inv = Array2::<f64>::zeros((p, p));
        for i in 0..p {
            for j in 0..p {
                inv[[i, j]] = aug[[i, p + j]];
            }
        }
        inv
    }

    #[test]
    fn coupling_components_block_diagonal_is_all_singletons_by_block() {
        // Two decoupled 2x2 blocks: {0,1} and {2,3}.
        let mut h = Array2::<f64>::eye(4);
        h[[0, 1]] = 0.3;
        h[[1, 0]] = 0.3;
        h[[2, 3]] = 0.7;
        h[[3, 2]] = 0.7;
        let labels = coupling_components(h.view());
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[2], labels[3]);
        assert_ne!(labels[0], labels[2]);
        // Exactly two components.
        let mut uniq = labels.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), 2);
    }

    #[test]
    fn coupling_components_fully_coupled_is_one_component() {
        let mut h = Array2::<f64>::eye(3);
        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    h[[i, j]] = 0.1;
                }
            }
        }
        let labels = coupling_components(h.view());
        assert!(labels.iter().all(|&l| l == labels[0]));
    }

    #[test]
    fn coupling_components_transitive_chain_merges() {
        // 0-1 and 1-2 coupled (but no direct 0-2 edge) must form one component.
        let mut h = Array2::<f64>::eye(3);
        h[[0, 1]] = 0.5;
        h[[1, 0]] = 0.5;
        h[[1, 2]] = 0.5;
        h[[2, 1]] = 0.5;
        let labels = coupling_components(h.view());
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[1], labels[2]);
    }

    #[test]
    fn compare_models_delta_and_evidence_ratio_never_contradict_winner_gh1465() {
        // Regression for #1465: the ranking `delta_aic` / `evidence_ratio` must be
        // measured on the SAME scale that orders the table (`aic_corrected`), so
        // every row's delta is >= 0 and its
        // evidence ratio >= 1 — the table must never claim a non-winner beats the
        // declared winner. The scenario is exactly the case the comparison
        // exists to handle: AIC and raw REML DISAGREE. `m1` is the AIC winner
        // but does NOT carry the minimum raw REML (`m2` does) — the noise
        // extra-term case from the issue.
        //
        // `aic_corrected` is set to 2*edf, so the AIC order is m1 < m2 < m3
        // while the REML order has m2 lowest.
        let cand = |name: &str, score: f64, edf: f64| ComparisonCandidate {
            name: name.to_string(),
            family: "gaussian".to_string(),
            n_obs: 100,
            // One experiment: every candidate reads the same response.
            response_fingerprint: Some(0x5eed_0000_0000_0001),
            null_deviance: Some(412.5),
            aic_corrected: 2.0 * edf,
            aic_conditional: 2.0 * edf,
            edf_corrected: edf,
            edf_conditional: edf,
            reml_score: Some(score),
        };
        // raw REML : m2 (41.605) < m1 (53.748) < m3 (120.011)
        // AIC=2*edf: m1 (100)    < m2 (102)    < m3 (130)
        let candidates = vec![
            cand("m1", 53.748, 50.0),
            cand("m2", 41.605, 51.0),
            cand("m3", 120.011, 65.0),
        ];
        let cmp = compare_models(candidates).expect("comparison");

        assert_eq!(cmp.winner, "m1", "AIC winner");
        // No ranking row may contradict the declared winner.
        for row in &cmp.ranking {
            assert!(
                row.delta_aic >= 0.0,
                "ranking delta for {} must be >= 0, got {}",
                row.name,
                row.delta_aic
            );
            assert!(
                row.evidence_ratio.is_some_and(|ratio| ratio >= 1.0 - 1e-12),
                "ranking evidence_ratio for {} must be >= 1, got {:?}",
                row.name,
                row.evidence_ratio
            );
        }
        let winner_row = cmp.ranking.iter().find(|r| r.name == "m1").unwrap();
        assert!(winner_row.delta_aic.abs() < 1e-12, "winner delta == 0");
        assert!(
            winner_row.evidence_ratio == Some(1.0),
            "winner evidence_ratio == 1"
        );

        // The raw-REML score table is referenced to the genuine minimum raw REML
        // (m2), so its best-over-model Bayes factors are also coherent (>= 1).
        for row in &cmp.score_table {
            assert!(
                row.delta_reml.is_some_and(|delta| delta >= 0.0),
                "score-table delta_reml for {} must be >= 0, got {:?}",
                row.name,
                row.delta_reml
            );
            assert!(
                row.reml_criterion_ratio_best_over_model
                    .is_some_and(|factor| factor >= 1.0 - 1e-12),
                "score-table reml_criterion_ratio_best_over_model for {} must be >= 1, got {:?}",
                row.name,
                row.reml_criterion_ratio_best_over_model
            );
        }
        // m2 carries the minimum raw REML, so its raw delta is exactly 0.
        let m2 = cmp.score_table.iter().find(|r| r.name == "m2").unwrap();
        assert!(
            m2.delta_reml.is_some_and(|delta| delta.abs() < 1e-12),
            "the minimum-raw-REML row has delta_reml 0"
        );
    }

    #[test]
    fn cone_of_influence_empty_support_is_empty() {
        let labels = vec![0usize, 0, 1, 1];
        assert!(cone_of_influence(&labels, &[]).is_empty());
    }

    #[test]
    fn cone_of_influence_returns_full_component() {
        let labels = vec![0usize, 0, 1, 1];
        // Support in component 0 -> cone is {0,1}.
        assert_eq!(cone_of_influence(&labels, &[0]), vec![0, 1]);
        // Support spanning both -> cone is everything.
        assert_eq!(cone_of_influence(&labels, &[1, 2]), vec![0, 1, 2, 3]);
    }

    #[test]
    fn coned_matches_full_solve_on_fully_coupled_hessian() {
        // Fully coupled SPD H: cone is the whole space, result must equal the
        // unconfined sensitivity-operator mode response bit-for-bit.
        let h = Array2::from_shape_vec((3, 3), vec![4.0, 1.0, 0.5, 1.0, 3.0, 0.8, 0.5, 0.8, 2.5])
            .unwrap();
        let inv = dense_inverse(&h);
        // Two ρ-columns, each supported on a single coefficient.
        let mut dg = Array2::<f64>::zeros((3, 2));
        dg[[0, 0]] = 1.3;
        dg[[2, 1]] = -0.7;
        let supports = vec![0..1usize, 2..3usize];

        let eye: Array2<f64> = Array2::eye(3);
        let op = crate::sensitivity::FitSensitivity::from_projected(&eye, &inv);
        let full = op.mode_response(dg.view()).unwrap();
        let coned = op
            .mode_response_coned(h.view(), dg.view(), &supports)
            .unwrap();
        for i in 0..3 {
            for a in 0..2 {
                assert!(
                    (full[[i, a]] - coned[[i, a]]).abs() < 1e-12,
                    "fully-coupled mismatch at ({i},{a}): {} vs {}",
                    full[[i, a]],
                    coned[[i, a]]
                );
            }
        }
    }

    #[test]
    fn coned_confines_to_component_on_decoupled_hessian() {
        // Block-decoupled H: blocks {0,1} and {2,3}. A column supported only in
        // block {0,1} must produce sensitivity zero in block {2,3}, and match
        // the exact solution within its own block.
        let mut h = Array2::<f64>::zeros((4, 4));
        // Block A.
        h[[0, 0]] = 4.0;
        h[[1, 1]] = 3.0;
        h[[0, 1]] = 1.0;
        h[[1, 0]] = 1.0;
        // Block B.
        h[[2, 2]] = 2.0;
        h[[3, 3]] = 5.0;
        h[[2, 3]] = 0.6;
        h[[3, 2]] = 0.6;
        let inv = dense_inverse(&h);

        let mut dg = Array2::<f64>::zeros((4, 1));
        dg[[0, 0]] = 0.9;
        dg[[1, 0]] = -0.4;
        let support_range = 0..2usize;
        let supports = std::slice::from_ref(&support_range);

        let eye: Array2<f64> = Array2::eye(4);
        let coned = crate::sensitivity::FitSensitivity::from_projected(&eye, &inv)
            .mode_response_coned(h.view(), dg.view(), supports)
            .unwrap();
        // Exact reference: -H⁻¹ q. Off-block entries are exactly zero already
        // (decoupled inverse), and the cone must preserve the in-block ones.
        let q = dg.column(0).to_owned();
        let exact = inv.dot(&q).mapv(|v| -v);
        for i in 0..4 {
            assert!(
                (coned[[i, 0]] - exact[[i]]).abs() < 1e-12,
                "decoupled mismatch at {i}: {} vs {}",
                coned[[i, 0]],
                exact[[i]]
            );
        }
        // Block B is outside the cone -> exactly zero.
        assert_eq!(coned[[2, 0]], 0.0);
        assert_eq!(coned[[3, 0]], 0.0);
    }

    #[test]
    fn coned_skips_inactive_column_with_empty_support() {
        let h = Array2::<f64>::eye(2);
        let dg = Array2::<f64>::zeros((2, 1));
        // Inactive ρ: empty support, must be skipped without solving.
        let empty_support = 0..0usize;
        let supports = std::slice::from_ref(&empty_support);
        // A NaN inverse: an empty-support column must be skipped WITHOUT
        // solving, so the operator's finite-check never sees the NaN and the
        // result is `Some(zeros)`. Were the inactive column ever solved, the
        // NaN would propagate and `mode_response_coned` would return `None`.
        let eye: Array2<f64> = Array2::eye(2);
        let nan_inv = Array2::<f64>::from_elem((2, 2), f64::NAN);
        let coned = crate::sensitivity::FitSensitivity::from_projected(&eye, &nan_inv)
            .mode_response_coned(h.view(), dg.view(), supports)
            .unwrap();
        assert_eq!(coned[[0, 0]], 0.0);
        assert_eq!(coned[[1, 0]], 0.0);
    }

    fn gaussian_logpdf(y: f64, mean: f64, sd: f64) -> f64 {
        let z = (y - mean) / sd;
        -0.5 * (2.0 * std::f64::consts::PI).ln() - sd.ln() - 0.5 * z * z
    }

    #[test]
    fn stacking_single_candidate_gets_full_weight() {
        let log_density = Array2::from_shape_vec((3, 1), vec![-1.0, -2.0, -0.5]).unwrap();
        let out = solve_stacking_weights(log_density.view(), StackingConfig::default()).unwrap();
        assert!((out.weights[0] - 1.0).abs() < 1e-12);
        assert_eq!(out.weights.len(), 1);
    }

    #[test]
    fn stacking_dominant_candidate_attracts_nearly_all_weight() {
        let mut log_density = Array2::<f64>::zeros((50, 2));
        for i in 0..50 {
            log_density[[i, 0]] = -0.1;
            log_density[[i, 1]] = -5.0;
        }
        let out = solve_stacking_weights(log_density.view(), StackingConfig::default()).unwrap();
        assert!(out.weights[0] > 0.99, "w0 = {}", out.weights[0]);
        assert!(out.weights[1] < 0.01, "w1 = {}", out.weights[1]);
    }

    #[test]
    fn stacking_complementary_candidates_share_weight() {
        // Each candidate is the better predictor on its own half of the data;
        // stacking keeps both, unlike winner-take-all.
        let n = 40;
        let mut log_density = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            if i < n / 2 {
                log_density[[i, 0]] = gaussian_logpdf(0.0, 0.0, 0.5);
                log_density[[i, 1]] = gaussian_logpdf(0.0, 1.5, 0.5);
            } else {
                log_density[[i, 0]] = gaussian_logpdf(0.0, 1.5, 0.5);
                log_density[[i, 1]] = gaussian_logpdf(0.0, 0.0, 0.5);
            }
        }
        let out = solve_stacking_weights(log_density.view(), StackingConfig::default()).unwrap();
        assert!(
            out.weights[0] > 0.2 && out.weights[0] < 0.8,
            "w0 = {}",
            out.weights[0]
        );
        assert!((out.weights.sum() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn stacking_weights_stay_on_the_simplex() {
        let log_density = Array2::from_shape_vec(
            (3, 3),
            vec![-1.0, -2.0, -3.0, -2.5, -1.0, -2.0, -3.0, -2.0, -1.0],
        )
        .unwrap();
        let out = solve_stacking_weights(log_density.view(), StackingConfig::default()).unwrap();
        assert!((out.weights.sum() - 1.0).abs() < 1e-9);
        assert!(out.weights.iter().all(|&w| w >= -1e-12));
    }

    #[test]
    fn stacking_solution_satisfies_the_simplex_kkt_certificate() {
        // Recompute the KKT residual from scratch at the returned weights:
        // g_k = mean_i p_ik / mix_i must satisfy g_k <= 1 (+tol) everywhere
        // and w_k * |g_k - 1| <= tol. The objective is concave, so this
        // certifies the GLOBAL optimum, not merely a stationary iterate.
        let log_density = Array2::from_shape_vec(
            (5, 2),
            vec![-0.2, -3.0, -3.0, -0.2, -0.5, -1.5, -1.5, -0.5, -0.1, -2.0],
        )
        .unwrap();
        let config = StackingConfig::default();
        let out = solve_stacking_weights(log_density.view(), config).unwrap();
        assert!(out.certificate.residual() <= config.kkt_tol);
        let n = log_density.nrows();
        for k in 0..2 {
            let mut g = 0.0_f64;
            for i in 0..n {
                let mix: f64 = (0..2)
                    .map(|c| out.weights[c] * log_density[[i, c]].exp())
                    .sum();
                g += log_density[[i, k]].exp() / mix;
            }
            g /= n as f64;
            assert!(
                g <= 1.0 + config.kkt_tol,
                "stationarity violated for candidate {k}: g = {g}"
            );
            assert!(
                out.weights[k] * (g - 1.0).abs() <= config.kkt_tol * (1.0 + 1e-6),
                "complementary slackness violated for candidate {k}: w = {}, g = {g}",
                out.weights[k]
            );
        }
    }

    #[test]
    fn stacking_near_tied_boundary_uses_newton_not_millions_of_em_steps() {
        let log_density =
            Array2::from_shape_fn(
                (64, 2),
                |(_, candidate)| {
                    if candidate == 0 { 0.0 } else { -1.0e-6 }
                },
            );
        let out = solve_stacking_weights(log_density.view(), StackingConfig::default()).unwrap();
        assert!(out.weights[0] >= 1.0 - StackingConfig::default().kkt_tol);
        assert!(out.iterations < 8, "iterations = {}", out.iterations);
    }

    #[test]
    fn stacking_dead_candidate_column_gets_zero_weight() {
        let log_density = Array2::from_shape_vec(
            (3, 2),
            vec![
                -1.0,
                f64::NEG_INFINITY,
                -2.0,
                f64::NEG_INFINITY,
                -0.5,
                f64::NEG_INFINITY,
            ],
        )
        .unwrap();
        let out = solve_stacking_weights(log_density.view(), StackingConfig::default()).unwrap();
        assert_eq!(out.weights[1], 0.0);
        assert!((out.weights[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn stacking_rejects_invalid_and_unscorable_rows() {
        let log_density = Array2::from_shape_vec(
            (3, 2),
            vec![-1.0, -2.0, f64::NAN, f64::NEG_INFINITY, -2.0, -1.0],
        )
        .unwrap();
        assert!(matches!(
            solve_stacking_weights(log_density.view(), StackingConfig::default()),
            Err(StackingError::InvalidInput { .. })
        ));
        let unscorable = Array2::from_shape_vec(
            (2, 2),
            vec![-1.0, -2.0, f64::NEG_INFINITY, f64::NEG_INFINITY],
        )
        .unwrap();
        assert!(matches!(
            solve_stacking_weights(unscorable.view(), StackingConfig::default()),
            Err(StackingError::InvalidInput { .. })
        ));
    }

    // -----------------------------------------------------------------------
    // #1026 hybrid curved + linear-tail split-selection
    // -----------------------------------------------------------------------

    // ── compare_models ranks on the smoothing-corrected AIC (#1362, slop G2) ──
    //
    // These tests pin the ranking contract on `compare_models` with controlled
    // inputs. They need no fitted GAM or Python wheel.

    fn cand(name: &str, reml: f64, aic_conditional: f64, aic_corrected: f64) -> ComparisonCandidate {
        ComparisonCandidate {
            name: name.to_string(),
            family: "Gaussian Identity".to_string(),
            n_obs: 200,
            // One experiment: every candidate reads the same response.
            response_fingerprint: Some(0x5eed_0000_0000_0002),
            null_deviance: Some(318.25),
            aic_corrected,
            aic_conditional,
            edf_corrected: 6.0,
            edf_conditional: 5.0,
            reml_score: Some(reml),
        }
    }

    /// #4556 P3. The fingerprint is what ESTABLISHES one experiment, so it
    /// refuses a pair the necessary conditions cannot: same family, same `n`,
    /// same intercept-only deviance, different data. A candidate carrying none
    /// establishes nothing and is held to those conditions instead, which is
    /// the only case where they still decide.
    #[test]
    fn compare_models_refuses_candidates_whose_response_fingerprints_disagree_4556() {
        let first = cand("first", 180.5, 100.0, 101.0);
        let mut second = cand("second", 177.4, 99.0, 103.0);
        // Everything a summary can publish about the data agrees.
        second.null_deviance = first.null_deviance;
        assert_eq!(first.n_obs, second.n_obs);
        assert_eq!(first.family, second.family);
        compare_models(vec![first.clone(), second.clone()])
            .expect("one experiment compares under matching fingerprints");

        let mut other_data = second.clone();
        other_data.response_fingerprint = Some(0x5eed_0000_0000_00ff);
        let refusal = compare_models(vec![first.clone(), other_data.clone()])
            .expect_err("two experiments must not be ranked against each other");
        assert!(
            refusal.contains("trained on different data"),
            "the refusal must name what it established: {refusal}"
        );

        // No fingerprint, no provenance: the pair falls back to the necessary
        // conditions, which this pair passes.
        other_data.response_fingerprint = None;
        compare_models(vec![first, other_data])
            .expect("a candidate with no fingerprint is held to the necessary conditions");
    }

    /// #4556 P3. Two fits of one family with the same `n` can still be two
    /// experiments. The intercept-only deviance reads the response, the weights
    /// and the family and nothing the model chooses, so a difference in it is a
    /// difference in the data and the comparison refuses rather than reporting
    /// an evidence ratio between datasets. A difference inside the band that
    /// deviance's own summation can explain is not one, and must still compare;
    /// a candidate that publishes none is tested on `n` and the family alone,
    /// which is what this check can establish and all it claims.
    #[test]
    fn compare_models_refuses_candidates_whose_null_deviance_disagrees_4556() {
        let mut first = cand("first", 180.5, 100.0, 101.0);
        let mut second = cand("second", 177.4, 99.0, 103.0);
        // The necessary-condition path: neither fit established its provenance,
        // which is the only case where the null deviance still decides.
        first.response_fingerprint = None;
        second.response_fingerprint = None;
        // Positive control: the pair compares while the two agree.
        compare_models(vec![first.clone(), second.clone()]).expect("one experiment compares");

        let null = first.null_deviance.expect("the fixture publishes one");
        let band = gam_linalg::roundoff::accumulation_growth(first.n_obs) * 2.0 * null;
        second.null_deviance = Some(null + 0.5 * band);
        compare_models(vec![first.clone(), second.clone()])
            .expect("a rounding-level difference is what one experiment can produce");

        second.null_deviance = Some(null * 1.05);
        let refusal = compare_models(vec![first.clone(), second.clone()])
            .expect_err("two experiments must not be ranked against each other");
        assert!(
            refusal.contains("intercept-only deviances differ"),
            "the refusal must name what it observed: {refusal}"
        );

        first.null_deviance = None;
        compare_models(vec![first, second])
            .expect("a fit publishing no null deviance is tested on n and the family alone");
    }

    #[test]
    fn compare_models_ranks_on_corrected_not_conditional_aic() {
        // The noise-augmented `big` has the lower REML score AND the lower
        // conditional AIC — the two criteria that treat λ̂ as known. Its
        // corrected AIC, which prices the EDF its smoothing-parameter
        // uncertainty spends, is higher, so the winner must be `small`.
        let small = cand("small", 180.5, 100.0, 101.0);
        let big = cand("big", 177.4, 99.0, 103.0);
        let cmp = compare_models(vec![big, small]).expect("compare");
        assert_eq!(cmp.criterion, "aic_corrected");
        assert_eq!(cmp.winner, "small");
        assert_eq!(cmp.ranking[0].name, "small");
        assert!((cmp.ranking[1].delta_aic - 2.0).abs() < 1e-12);
        assert!((cmp.ranking[1].aic_conditional - 99.0).abs() < 1e-12);
        // The REML table keeps its own ordering on its own labelled scale.
        let big_row = cmp.score_table.iter().find(|r| r.name == "big").unwrap();
        assert_eq!(big_row.delta_reml, Some(0.0));
    }

    #[test]
    fn ranking_evidence_ratio_is_akaike_evidence_ratio_not_its_square() {
        // #2124: for an AIC gap Δ the winner-over-loser evidence ratio is
        // `exp(½Δ)`, not `exp(Δ)`. The REML table stays `exp(Δreml)`.
        let delta_aic = 27.68_f64;
        let winner = cand("winner", 100.0, 0.0, 0.0);
        let loser = cand("loser", 110.0, delta_aic, delta_aic);
        let cmp = compare_models(vec![winner, loser]).expect("compare");
        assert_eq!(cmp.winner, "winner");
        let loser_row = cmp.ranking.iter().find(|r| r.name == "loser").unwrap();
        assert!((loser_row.delta_aic - delta_aic).abs() < 1e-9);
        let expected = (0.5 * delta_aic).exp();
        assert!(loser_row
            .evidence_ratio
            .is_some_and(|ratio| (ratio / expected - 1.0).abs() < 1e-9));
        let loser_score_row = cmp.score_table.iter().find(|r| r.name == "loser").unwrap();
        assert!(
            loser_score_row
                .reml_criterion_ratio_best_over_model
                .is_some_and(|factor| (factor / 10.0_f64.exp() - 1.0).abs() < 1e-9)
        );
        assert!(cmp.evidence_summary.contains("winner wins by evidence ratio 1e+6.0 over loser"));
    }

    #[test]
    fn log_evidence_ratio_agrees_with_compare_models_and_is_antisymmetric() {
        let a = cand("a", 100.0, 90.0, 92.0);
        let b = cand("b", 101.0, 91.0, 97.0);
        let cmp = compare_models(vec![a.clone(), b.clone()]).expect("compare");
        let b_row = cmp.ranking.iter().find(|r| r.name == "b").unwrap();
        let log_ratio = log_evidence_ratio(&a, &b).expect("comparable");
        assert!((log_ratio - 0.5 * b_row.delta_aic).abs() < 1e-12);
        assert!((log_evidence_ratio(&b, &a).unwrap() + log_ratio).abs() < 1e-12);
        assert_eq!(log_evidence_ratio(&a, &a).unwrap(), 0.0);
    }

    #[test]
    fn compare_models_rejects_pure_noise_smooth_despite_lower_evidence() {
        // Seed-3000 numbers from the #1362 reproduction. The noise-augmented
        // `big` has the lower raw REML score but spends ~7.5 extra EDF without
        // improving the likelihood; on the Gaussian scale-counted AICs
        // (`−2ℓ + 2(edf + 1)`) the small model wins.
        let small = cand("small", 180.526, 79.669, 81.2);
        let big = cand("big", 177.404, 94.742, 97.9);
        assert!(big.reml_score < small.reml_score);
        let cmp = compare_models(vec![small, big]).expect("compare");
        assert_eq!(cmp.winner, "small");
        let big_row = cmp.score_table.iter().find(|r| r.name == "big").unwrap();
        assert!(big_row
            .reml_score
            .is_some_and(|score| (score - 177.404).abs() < 1e-9));
    }

    #[test]
    fn compare_models_keeps_power_for_a_relevant_smooth() {
        // Seed-3000 relevant-z numbers: a genuinely relevant smooth lowers the
        // REML score and the AICs, so the bigger model must still win.
        let small = cand("small", 1025.067, 753.47, 755.0);
        let big = cand("big", 199.509, 96.83, 99.9);
        let cmp = compare_models(vec![small, big]).expect("compare");
        assert_eq!(cmp.winner, "big");
    }

    #[test]
    fn compare_models_rejects_mismatched_observation_counts() {
        let mut other_n = cand("big_n", 100.0, 50.0, 51.0);
        other_n.n_obs = 500;
        let err = compare_models(vec![cand("a", 100.0, 50.0, 51.0), other_n.clone()])
            .expect_err("cross-n comparison must be rejected");
        assert!(err.contains("number of observations") && err.contains("500"));
        assert!(log_evidence_ratio(&cand("a", 1.0, 1.0, 1.0), &other_n).is_err());
    }

    #[test]
    fn compare_models_rejects_mismatched_family() {
        let mut other_family = cand("pois", 100.0, 50.0, 51.0);
        other_family.family = "Poisson Log".to_string();
        let err = compare_models(vec![cand("a", 100.0, 50.0, 51.0), other_family])
            .expect_err("cross-family comparison must be rejected");
        assert!(err.contains("different response families"));
    }

    #[test]
    fn compare_models_refuses_non_finite_criterion() {
        let err = compare_models(vec![cand("a", 100.0, 50.0, f64::NAN)])
            .expect_err("a NaN corrected AIC cannot rank");
        assert!(err.contains("non-finite aic_corrected"));
    }

    #[test]
    fn a_candidate_without_a_comparable_criterion_ranks_and_reports_none_2627() {
        // #2627: a fit without null-space metadata has no comparable REML/LAML
        // criterion. It still ranks on the corrected AIC, and its score-table
        // row reports the absence. The other rows keep their factors,
        // referenced among themselves.
        let mut no_reml = cand("no_reml", 0.0, 86.0, 88.0);
        no_reml.reml_score = None;
        let standard = cand("standard", 120.0, 84.0, 86.0);
        let other = cand("other", 125.0, 86.0, 88.0);
        let cmp = compare_models(vec![no_reml, standard, other]).expect("compare");
        assert_eq!(cmp.winner, "standard");
        let no_reml_row = cmp.score_table.iter().find(|r| r.name == "no_reml").unwrap();
        assert_eq!(no_reml_row.reml_score, None);
        assert_eq!(no_reml_row.delta_reml, None);
        assert_eq!(no_reml_row.reml_criterion_ratio_best_over_model, None);
        let other_row = cmp.score_table.iter().find(|r| r.name == "other").unwrap();
        assert!(other_row
            .delta_reml
            .is_some_and(|delta| (delta - 5.0).abs() < 1e-12));
    }
}
