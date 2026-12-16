//! A joint latent law whose shape moves with the context (gam#2949).
//!
//! The location-scale maps and `Σ(a)` carry a law of the scores whose first two
//! moments move on the marginal-index span. What they leave is the law of the
//! whitened residual `ε`, and its shape can move as well. The joint law follows it
//! by its weights alone: at the span row `a`, node `ε_m` weighs
//!
//! ```text
//! w_m(a) ∝ w_m · exp( Σ_j Σ_{r=1..3} θ_jr(a) · He_r(ε_mj) ),   θ_jr(a) = [1 | a]·β_jr .
//! ```
//!
//! The nodes stay where they are, so a row costs what it costs on a law that does
//! not move, and a saved model replays the weights from the span it already
//! rebuilds.
//!
//! This is the family the shape test scores: at `β = 0` the log-likelihood's
//! derivative in the slopes of `β_j3` is the covariance of the residual's third
//! power with the span (`conditional_law_evidence`).
//! The first two powers belong to it because a tilt in the third alone would also
//! move the mean and the variance, which the maps before it have settled: at the
//! maximum of the likelihood the law has the sample's averages of all three powers
//! against the intercept and every column of the span.
//!
//! # Estimation
//!
//! `β` maximises the likelihood of the residuals under a Gaussian prior on the
//! slopes of each coordinate `j`, with covariance `g_j·I_j⁻¹` for `I_j` their
//! information at `β = 0`. The size `g_j` comes from the data: the efficient score
//! statistic `T_j` of the third power, of rank `r`, has mean `r·(1 + g_j)`, so
//! `g_j = max(0, T_j/r − 1)`, and a coordinate whose statistic does not exceed its
//! sampling error is not tilted. The prior keeps a rare level of a factor finite,
//! whose few residuals no tilt of the pooled law reproduces. The objective is
//! convex, and Newton's method runs on its exact Hessian.

use super::*;
use crate::bms::conditional_score_covariance::clamped_affine;
use crate::bms::preconditioned_normal_pseudoinverse;
use gam_linalg::faer_ndarray::fast_xt_diag_x;
use serde::{Deserialize, Serialize};

/// The powers `He_1, He_2, He_3` of a coordinate a tilt acts on.
const POWERS: usize = 3;
/// Newton stops when a step would gain less log-likelihood than this: the tilt is
/// then within a thousandth of its own standard error.
const NEWTON_GAIN: f64 = 1.0e-6;
const NEWTON_STEPS: usize = 100;

/// The tilt of one residual coordinate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoordinateTilt {
    pub coordinate: usize,
    /// `β_r` over `[1 | a]`, intercept first, for `r = 1, 2, 3`.
    pub coefficients: [Vec<f64>; POWERS],
    /// The range of each `θ_r(a)` over the training rows, which evaluation keeps to.
    pub ranges: [[f64; 2]; POWERS],
}

/// How the weights of a joint latent law move with the context.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointLawShape {
    /// Columns of the marginal-index span `a`.
    pub basis_ncols: usize,
    /// The coordinates that are tilted, in order.
    pub tilts: Vec<CoordinateTilt>,
}

/// The tilts of a law at a table of rows, `θ(a)` per row and the powers per node.
#[derive(Clone, Debug)]
pub(crate) struct JointShapeRows {
    width: usize,
    predictors: Vec<f64>,
    features: Vec<f64>,
}

pub(super) fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

/// The powers of the `coordinates` of `points` (`· × K`, row-major), one row each.
fn powers(points: &[f64], k: usize, coordinates: &[usize]) -> Array2<f64> {
    let mut features = Array2::zeros((points.len() / k, coordinates.len() * POWERS));
    for (point, mut row) in points.chunks_exact(k).zip(features.rows_mut()) {
        for (&j, mut cells) in coordinates.iter().zip(row.exact_chunks_mut(POWERS)) {
            let x = point[j];
            cells[0] = x;
            cells[1] = x * x - 1.0;
            cells[2] = x * (x * x - 3.0);
        }
    }
    features
}

/// `w_m·exp(θ·f_m)`, normalised, and its logarithm. Returns the logarithm of the
/// normaliser.
fn tilted_weights(
    predictor: &[f64],
    features: &[f64],
    pooled_log_weights: &[f64],
    weights: &mut [f64],
    log_weights: &mut [f64],
) -> f64 {
    let nodes = features.chunks_exact(predictor.len());
    for ((slot, base), node) in log_weights.iter_mut().zip(pooled_log_weights).zip(nodes) {
        *slot = base + dot(predictor, node);
    }
    let largest = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let log_total = largest + log_weights.iter().map(|w| (w - largest).exp()).sum::<f64>().ln();
    for (weight, slot) in weights.iter_mut().zip(log_weights) {
        *slot -= log_total;
        *weight = slot.exp();
    }
    log_total
}

/// The penalised negative log-likelihood of the tilts with its derivatives in `β`,
/// one coefficient column `[1 | a]` after another.
struct TiltObjective {
    value: f64,
    gradient: Array1<f64>,
    hessian: Array2<f64>,
}

struct TiltProblem<'a> {
    /// `[1 | a − ā]`, `n × P`.
    basis: Array2<f64>,
    row_weights: Array1<f64>,
    row_features: Array2<f64>,
    node_features: Array2<f64>,
    pooled_log_weights: &'a [f64],
    penalty: Array2<f64>,
}

impl TiltProblem<'_> {
    fn at(&self, beta: &Array1<f64>) -> Result<TiltObjective, String> {
        let (m, q) = self.node_features.dim();
        let p = self.basis.ncols();
        let columns = beta
            .view()
            .into_shape_with_order((q, p))
            .map_err(|error| format!("joint law shape coefficients: {error}"))?;
        let features = self.node_features.as_slice().ok_or("joint law shape: node powers are not contiguous")?;
        let sum = gam_linalg::pairwise_reduce::par_deterministic_block_fold(
            self.basis.nrows(),
            |rows| {
                let basis = self.basis.slice(s![rows.clone(), ..]);
                let predictors = basis.dot(&columns.t());
                let mut value = 0.0;
                let mut excess = Array2::<f64>::zeros((rows.len(), q));
                let mut spread = Array2::<f64>::zeros((q * q, rows.len()));
                let (mut weights, mut log_weights) = (vec![0.0; m], vec![0.0; m]);
                for (at, row) in rows.enumerate() {
                    let row_weight = self.row_weights[row];
                    if row_weight == 0.0 {
                        continue;
                    }
                    let predictor = predictors.row(at).to_vec();
                    let own = self.row_features.row(row);
                    let log_total =
                        tilted_weights(&predictor, features, self.pooled_log_weights, &mut weights, &mut log_weights);
                    value += row_weight * (log_total - own.dot(&ArrayView1::from(&predictor[..])));
                    let weights = ArrayView1::from(&weights[..]);
                    let mean = self.node_features.t().dot(&weights);
                    let second = fast_xt_diag_x(&self.node_features, &weights);
                    for r in 0..q {
                        excess[[at, r]] = row_weight * (mean[r] - own[r]);
                        for c in 0..q {
                            spread[[r * q + c, at]] = row_weight * (second[[r, c]] - mean[r] * mean[c]);
                        }
                    }
                }
                let mut hessian = Array2::<f64>::zeros((q * p, q * p));
                for r in 0..q {
                    for c in 0..q {
                        hessian
                            .slice_mut(s![r * p..(r + 1) * p, c * p..(c + 1) * p])
                            .assign(&fast_xt_diag_x(&basis, &spread.row(r * q + c)));
                    }
                }
                let gradient = excess.t().dot(&basis).into_iter().collect::<Array1<f64>>();
                (value, gradient, hessian)
            },
            |left, right| (left.0 + right.0, left.1 + right.1, left.2 + right.2),
        );
        let (value, gradient, hessian) = sum.ok_or("joint law shape: there are no rows to fit it on")?;
        let pull = self.penalty.dot(beta);
        let objective = TiltObjective {
            value: value + 0.5 * beta.dot(&pull),
            gradient: gradient + &pull,
            hessian: hessian + &self.penalty,
        };
        if objective.value.is_finite() && objective.hessian.iter().all(|cell| cell.is_finite()) {
            Ok(objective)
        } else {
            Err("joint law shape: the likelihood of the tilts is not finite".to_string())
        }
    }

    fn minimise(&self) -> Result<Array1<f64>, String> {
        let mut beta = Array1::<f64>::zeros(self.penalty.nrows());
        let mut at = self.at(&beta)?;
        for _ in 0..NEWTON_STEPS {
            let step = -preconditioned_normal_pseudoinverse(&at.hessian, self.basis.nrows())?.dot(&at.gradient);
            let gain = -at.gradient.dot(&step);
            if gain <= NEWTON_GAIN {
                return Ok(beta);
            }
            let mut length = 1.0;
            (beta, at) = loop {
                let trial = &beta + &(&step * length);
                match self.at(&trial) {
                    Ok(next) if next.value <= at.value - 0.25 * length * gain => break (trial, next),
                    _ if length > f64::EPSILON => length *= 0.5,
                    _ => return Err(format!("joint law shape: no step lowers the objective, with {gain:.3e} to gain")),
                }
            };
        }
        Err(format!("joint law shape: Newton's method did not converge in {NEWTON_STEPS} steps"))
    }
}

impl JointLawShape {
    /// The tilts of the pooled law `{nodes, weights}` over `span` that the whitened
    /// `residuals` (`n × K`, row-major) support, or `None` where no coordinate's shape
    /// moves beyond its sampling error.
    pub(crate) fn fit(
        k: usize,
        nodes: &[f64],
        weights: &[f64],
        residuals: &[f64],
        row_weights: &[f64],
        span: ArrayView2<'_, f64>,
    ) -> Result<Option<Self>, String> {
        let (n, basis_ncols) = span.dim();
        if row_weights.len() != n || residuals.len() != n * k {
            return Err(format!(
                "joint law shape: {} residuals and {} weights for {n} rows of the span and K={k}",
                residuals.len(),
                row_weights.len()
            ));
        }
        let sum: f64 = row_weights.iter().sum();
        let squares: f64 = row_weights.iter().map(|w| w * w).sum();
        if !(sum > 0.0 && squares > 0.0 && span.iter().all(|cell| cell.is_finite())) {
            return Err("joint law shape: needs a finite span and rows with positive weight".to_string());
        }
        // Weighted rows carry the information of their effective number.
        let row_weights = Array1::from_iter(row_weights.iter().map(|w| w * sum / squares));
        let rows = row_weights.sum();
        let span_mean = span.t().dot(&row_weights) / rows;
        let mut basis = crate::bms::build_intercept_basis(span);
        for (c, mean) in span_mean.iter().enumerate() {
            let mut column = basis.column_mut(c + 1);
            let raw = column.iter().zip(&row_weights).map(|(x, w)| w * x * x).sum::<f64>();
            column -= *mean;
            let centred = column.iter().zip(&row_weights).map(|(x, w)| w * x * x).sum::<f64>();
            // A constant column is the intercept, which the basis has already.
            if centred.sqrt() <= gam_linalg::roundoff::accumulation_growth(n + 2) * raw.sqrt() {
                column.fill(0.0);
            }
        }
        let slopes = basis.slice(s![.., 1..]);
        let gram = fast_xt_diag_x(&slopes, &row_weights);
        let gram_inverse = preconditioned_normal_pseudoinverse(&gram, n)?;
        let rank = (&gram_inverse * &gram).sum().round();
        if rank < 1.0 {
            return Ok(None);
        }

        let all: Vec<usize> = (0..k).collect();
        let node_features = powers(nodes, k, &all);
        let pooled = ArrayView1::from(weights);
        let mean = node_features.t().dot(&pooled);
        let covariance = fast_xt_diag_x(&(&node_features - &mean), &pooled);
        let row_features = powers(residuals, k, &all);
        let score = slopes.t().dot(&(&row_features * &row_weights.view().insert_axis(Axis(1))));
        // The coordinates that move, each with the information of its powers over g_j.
        let mut moving = Vec::new();
        for j in 0..k {
            let own = s![j * POWERS..(j + 1) * POWERS, j * POWERS..(j + 1) * POWERS];
            let information = covariance.slice(own).to_owned();
            let inverse = preconditioned_normal_pseudoinverse(&information, weights.len())?;
            let efficient = score.slice(s![.., j * POWERS..(j + 1) * POWERS]).dot(&inverse.column(POWERS - 1));
            let statistic = efficient.dot(&gram_inverse.dot(&efficient)) / inverse[[POWERS - 1, POWERS - 1]];
            let size = statistic / rank - 1.0;
            log::debug!(
                "[survival-marginal-slope latent-z] residual coordinate {j}: the statistic of a moving \
                 third power is {statistic:.1} on {rank} degrees of freedom (gam#2949)"
            );
            if size > 0.0 {
                moving.push((j, information / size));
            }
        }
        if moving.is_empty() {
            return Ok(None);
        }

        let p = basis_ncols + 1;
        let mut penalty = Array2::<f64>::zeros((moving.len() * POWERS * p, moving.len() * POWERS * p));
        for (t, (_, information)) in moving.iter().enumerate() {
            for ((r, c), scale) in information.indexed_iter() {
                let (top, left) = ((t * POWERS + r) * p, (t * POWERS + c) * p);
                penalty.slice_mut(s![top + 1..top + p, left + 1..left + p]).assign(&(&gram * *scale));
            }
        }
        let coordinates: Vec<usize> = moving.iter().map(|(j, _)| *j).collect();
        let pooled_log_weights: Vec<f64> = weights.iter().map(|w| w.ln()).collect();
        let problem = TiltProblem {
            basis,
            row_weights,
            row_features: powers(residuals, k, &coordinates),
            node_features: powers(nodes, k, &coordinates),
            pooled_log_weights: &pooled_log_weights,
            penalty,
        };
        let beta = problem.minimise()?;
        let tilts = coordinates
            .iter()
            .enumerate()
            .map(|(t, &coordinate)| {
                let column = |r: usize| beta.slice(s![(t * POWERS + r) * p..(t * POWERS + r + 1) * p]);
                CoordinateTilt {
                    coordinate,
                    coefficients: std::array::from_fn(|r| {
                        let mut raw = column(r).to_vec();
                        raw[0] -= dot(&raw[1..], &span_mean.to_vec());
                        raw
                    }),
                    ranges: std::array::from_fn(|r| {
                        let predictor = problem.basis.dot(&column(r));
                        let seen = predictor.iter().zip(&problem.row_weights).filter(|(_, w)| **w > 0.0);
                        seen.fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], (&x, _)| [low.min(x), high.max(x)])
                    }),
                }
            })
            .collect();
        Ok(Some(Self { basis_ncols, tilts }))
    }

    pub(crate) fn validate(&self, k: usize, context: &str) -> Result<(), String> {
        let mut next = 0;
        for tilt in &self.tilts {
            if tilt.coordinate < next || tilt.coordinate >= k {
                return Err(format!("{context}: joint law shape tilts coordinate {} of K={k} out of order", tilt.coordinate));
            }
            next = tilt.coordinate + 1;
            for (coefficients, [low, high]) in tilt.coefficients.iter().zip(&tilt.ranges) {
                if coefficients.len() != self.basis_ncols + 1
                    || coefficients.iter().chain([low, high]).any(|value| !value.is_finite())
                    || low > high
                {
                    return Err(format!(
                        "{context}: joint law shape of coordinate {} needs {} finite coefficients and an \
                         ordered finite range for every power",
                        tilt.coordinate,
                        self.basis_ncols + 1
                    ));
                }
            }
        }
        if self.tilts.is_empty() {
            return Err(format!("{context}: joint law shape tilts no coordinate"));
        }
        Ok(())
    }

    /// The tilts at every row of `span`, for a law on `nodes` (`M × K`, row-major).
    pub(crate) fn rows(&self, k: usize, nodes: &[f64], span: ArrayView2<'_, f64>) -> Result<JointShapeRows, String> {
        if span.ncols() != self.basis_ncols {
            return Err(format!("joint law shape expects {} span columns, got {}", self.basis_ncols, span.ncols()));
        }
        let coordinates: Vec<usize> = self.tilts.iter().map(|tilt| tilt.coordinate).collect();
        let width = coordinates.len() * POWERS;
        let mut predictors = Vec::with_capacity(span.nrows() * width);
        for a in span.rows() {
            for tilt in &self.tilts {
                for (coefficients, range) in tilt.coefficients.iter().zip(&tilt.ranges) {
                    predictors.push(clamped_affine(coefficients, range, a));
                }
            }
        }
        if predictors.iter().any(|value| !value.is_finite()) {
            return Err("joint law shape: the span has a value that is not finite".to_string());
        }
        Ok(JointShapeRows { width, predictors, features: powers(nodes, k, &coordinates).into_iter().collect() })
    }
}

impl JointShapeRows {
    pub(crate) fn fingerprint_into(&self, hasher: &mut gam_runtime::warm_start::Fingerprinter) {
        hasher.write_usize(self.width);
        hasher.write_f64_slice(&self.predictors);
        hasher.write_f64_slice(&self.features);
    }

    /// The node weights at `row`, and their logarithms.
    pub(crate) fn weights_into(
        &self,
        row: usize,
        pooled_log_weights: &[f64],
        weights: &mut [f64],
        log_weights: &mut [f64],
    ) -> Result<(), String> {
        let predictor = self
            .predictors
            .get(row * self.width..(row + 1) * self.width)
            .ok_or_else(|| format!("joint law shape was built for {} rows; row {row} is outside it", self.predictors.len() / self.width))?;
        tilted_weights(predictor, &self.features, pooled_log_weights, weights, log_weights);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic standard normals (Box–Muller over splitmix64).
    fn gaussians(n: usize, mut state: u64) -> Vec<f64> {
        let mut unit = || ((gam_linalg::utils::splitmix64(&mut state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        (0..n)
            .map(|_| (-2.0 * unit().ln()).sqrt() * (std::f64::consts::TAU * unit()).cos())
            .collect()
    }

    /// An exponential residual in standard units.
    fn skewed(g: f64) -> f64 {
        -gam_math::probability::normal_cdf(-g).ln() - 1.0
    }

    fn weighted_powers(law: &JointRowLaw, coordinate: usize) -> [f64; POWERS] {
        let features = powers(&law.nodes, 2, &[coordinate]);
        std::array::from_fn(|r| features.column(r).iter().zip(&law.weights).map(|(f, w)| f * w).sum())
    }

    /// Two uncorrelated scores, the first an exponential whose tail points to the sign
    /// of `x`. The pooled law of the first is symmetric, so everything the tilted law
    /// knows of its shape it reads from the span: averaged over the rows against `1` and
    /// `x`, its three moments are the sample's. And the anchor on it solves the marginal
    /// identity on the row's own weights.
    #[test]
    fn a_shape_that_turns_with_the_context_is_followed_2949() {
        let n = 6000;
        let x = gaussians(n, 0x2949_11);
        let (first, second) = (gaussians(n, 0x2949_12), gaussians(n, 0x2949_13));
        let scores = Array2::from_shape_fn((n, 2), |(row, col)| match col {
            0 => skewed(first[row]) * x[row].signum(),
            _ => second[row],
        });
        let weights = Array1::<f64>::ones(n);
        let span = Array2::from_shape_fn((n, 2), |(row, col)| if col == 0 { 1.0 } else { x[row] });
        let pooled = marginal_slope_covariance_from_scores(scores.view(), &weights).expect("covariance");
        let law = build_joint_latent_law(
            scores.view(),
            weights.view(),
            &pooled,
            None,
            Some(span.view()),
            &[LatentZNormalization { mean: 0.0, sd: 1.0 }; 2],
            &vec![crate::bms::LatentMeasureCalibration::None; 2],
            DEFAULT_JOINT_LATENT_NODES,
            true,
        )
        .expect("joint law");
        let shape = law.shape.as_ref().expect("the first score's shape moves");
        assert_eq!(shape.tilts[0].coordinate, 0);
        let runtime = law.runtime(Some(span.view()), n).expect("runtime");
        let mut at_row = JointRowLaw::new(runtime.node_count(), 2);
        let sample = powers(scores.as_slice().expect("contiguous scores"), 2, &[0]);
        let (mut gap, mut moved) = ([[0.0; 2]; POWERS], 0.0);
        for row in 0..n {
            runtime.read_row(row, &mut at_row).expect("row law");
            assert!((at_row.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            let model = weighted_powers(&at_row, 0);
            for r in 0..POWERS {
                gap[r][0] += (model[r] - sample[[row, r]]) / n as f64;
                gap[r][1] += x[row] * (model[r] - sample[[row, r]]) / n as f64;
            }
            moved += x[row] * sample[[row, 2]] / n as f64;
        }
        // The third moment moves by 2·E|x| = 1.6, of which the prior gives up `r/T`.
        assert!(moved > 1.2, "the fixture's skewness must turn: {moved}");
        assert!(gap.iter().flatten().all(|gap| gap.abs() < 0.05), "moments off by {gap:?}");

        for row in [0, 1, 2, 3] {
            let (q, slopes) = (0.4, [0.9, -0.5]);
            let alpha = runtime.anchor(row, q, &slopes).expect("anchor");
            runtime.read_row(row, &mut at_row).expect("row law");
            let survival: f64 = at_row
                .nodes
                .chunks_exact(2)
                .zip(&at_row.weights)
                .map(|(node, w)| w * gam_math::probability::normal_cdf(-(alpha + dot(&slopes, node))))
                .sum();
            let target = gam_math::probability::normal_cdf(-q);
            assert!((survival - target).abs() < 1e-12, "row {row}: {survival} for {target}");
        }
    }

    /// Every residual occurs once on either side of the context's mean, so the score of
    /// a tilt is zero and nothing is tilted. A level that a single, extreme residual fills
    /// has no finite maximum of the likelihood; the prior gives it one.
    #[test]
    fn a_shape_that_stays_is_not_tilted_and_a_rare_level_stays_finite_2949() {
        let half = gaussians(300, 0x2949_21);
        let nodes: Vec<f64> = half.iter().flat_map(|&g| [skewed(g), g]).collect();
        let node_weights = vec![1.0 / 300.0; 300];
        let residuals = [nodes.clone(), nodes.clone()].concat();
        let row_weights = vec![1.0; 600];
        let sides = Array2::from_shape_fn((600, 1), |(row, _)| if row < 300 { -1.0 } else { 1.0 });
        let fitted = JointLawShape::fit(2, &nodes, &node_weights, &residuals, &row_weights, sides.view());
        assert_eq!(fitted.expect("a fit"), None);

        let extreme = (0..300).max_by(|&a, &b| nodes[2 * a].total_cmp(&nodes[2 * b])).expect("a node");
        let turned: Vec<f64> = residuals.iter().enumerate().map(|(at, r)| if at < 600 { -r } else { *r }).collect();
        let level = Array2::from_shape_fn((600, 2), |(row, col)| match col {
            0 => sides[[row, 0]],
            _ => f64::from(row == 300 + extreme),
        });
        let shape = JointLawShape::fit(2, &turned, &[1.0 / 600.0; 600], &turned, &row_weights, level.view())
            .expect("a finite tilt")
            .expect("the shape turns");
        shape.validate(2, "test").expect("a valid shape");
        assert!(shape.tilts.iter().flat_map(|tilt| tilt.ranges.iter().flatten()).all(|theta| theta.abs() < 50.0), "{shape:?}");
    }

    /// The gradient and the Hessian of the tilts' objective are the derivatives of its
    /// value.
    #[test]
    fn the_tilt_objective_matches_its_differences_2949() {
        let (n, m) = (40, 25);
        let draws = gaussians(2 * (n + m) + n, 0x2949_31);
        let (residuals, rest) = draws.split_at(2 * n);
        let (nodes, x) = rest.split_at(2 * m);
        let pooled_log_weights = vec![-(m as f64).ln(); m];
        let width = 2 * POWERS * 2;
        let problem = TiltProblem {
            basis: Array2::from_shape_fn((n, 2), |(row, col)| if col == 0 { 1.0 } else { x[row] }),
            row_weights: Array1::from_shape_fn(n, |row| 0.5 + (row % 3) as f64),
            row_features: powers(residuals, 2, &[0, 1]),
            node_features: powers(nodes, 2, &[0, 1]),
            pooled_log_weights: &pooled_log_weights,
            penalty: Array2::from_diag(&Array1::from_elem(width, 0.7)),
        };
        let beta = Array1::from_iter(gaussians(width, 0x2949_32).into_iter().map(|g| 0.1 * g));
        let at = problem.at(&beta).expect("objective");
        let step = 1e-5;
        for axis in 0..width {
            let moved = |sign: f64| {
                let mut beta = beta.clone();
                beta[axis] += sign * step;
                problem.at(&beta).expect("objective")
            };
            let (above, below) = (moved(1.0), moved(-1.0));
            let slope = (above.value - below.value) / (2.0 * step);
            assert!((slope - at.gradient[axis]).abs() < 1e-6 * (1.0 + slope.abs()), "gradient {axis}: {slope} for {}", at.gradient[axis]);
            let curvature = (&above.gradient - &below.gradient) / (2.0 * step);
            for other in 0..width {
                let (measured, exact) = (curvature[other], at.hessian[[axis, other]]);
                assert!((measured - exact).abs() < 1e-6 * (1.0 + exact.abs()), "Hessian {axis}, {other}: {measured} for {exact}");
            }
        }
    }
}
