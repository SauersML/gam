//! A score warp and a link deviation in the predictor: every row meets its calibration
//! `E[Φ(η(Z))] = Φ(q)`, and the gradient is the derivative of the index.

use crate::bms::{DeviationRuntime, EmpiricalZGrid, LatentMeasureKind};
use crate::inference::model::SavedLatentZNormalization;
use crate::inference::predict_io::{
    BernoulliMarginalSlopePredictor, LatentConditioningSpan, PredictInput,
};
use crate::probability::normal_logcdf;
use gam_linalg::matrix::DesignMatrix;
use gam_problem::types::{InverseLink, StandardLink};
use ndarray::{Array1, Array2, array};

/// A deviation on simple knots one apart, enough of them for its degree. The coefficients keep
/// `|w'|` below 0.3.
fn deviation(degree: usize, sign: f64) -> (DeviationRuntime, Array1<f64>) {
    let end = degree as f64 + 1.5;
    let knots = Array1::linspace(-end, end, 2 * degree + 4);
    let runtime = DeviationRuntime::try_new(knots, degree, 0.0, degree).expect("deviation");
    let width = runtime.basis_dim();
    let beta = Array1::from_shape_fn(width, |k| sign * [0.25, -0.2, 0.1, 0.28, -0.15][k % 5]);
    (runtime, beta)
}

fn finite_law() -> LatentMeasureKind {
    LatentMeasureKind::GlobalEmpirical {
        grid: EmpiricalZGrid {
            nodes: vec![-2.3, -1.1, -0.4, 0.2, 0.9, 1.6, 2.8],
            weights: vec![0.05, 0.2, 0.25, 0.2, 0.15, 0.1, 0.05],
        },
    }
}

/// The predictors with a warp, a link deviation and both, under a normal and a finite law.
fn predictors(degree: usize) -> Vec<(String, BernoulliMarginalSlopePredictor)> {
    let mut all = Vec::new();
    for (law, measure) in [("normal", LatentMeasureKind::StandardNormal), ("finite", finite_law())]
    {
        for (blocks, warped, linked) in
            [("warp", true, false), ("link", false, true), ("warp and link", true, true)]
        {
            let (warp, beta_warp) = warped.then(|| deviation(degree, 1.0)).unzip();
            let (link, beta_link) = linked.then(|| deviation(degree, -1.0)).unzip();
            let predictor = BernoulliMarginalSlopePredictor {
                beta_marginal: array![0.1, -0.2],
                beta_slope: array![0.05, 0.1],
                beta_score_warp: beta_warp,
                beta_link_dev: beta_link,
                base_link: InverseLink::Standard(StandardLink::Probit),
                z_column: "z".to_string(),
                latent_z_normalization: SavedLatentZNormalization { mean: 0.0, sd: 1.0 },
                latent_measure: measure.clone(),
                baseline_marginal: 0.0,
                baseline_slope: 0.0,
                score_warp_runtime: warp,
                link_deviation_runtime: link,
                gaussian_frailty_sd: Some(0.6),
                latent_z_conditional_calibration: None,
                latent_conditioning_span: LatentConditioningSpan::PrimaryDesign,
                prepared_law: Default::default(),
                residual_repair: None,
                beta_residual: None,
            };
            all.push((format!("{blocks}, {law} law, degree {degree}"), predictor));
        }
    }
    all
}

/// Rows `(q, b, z)` at the predictor's own coefficients.
fn input(predictor: &BernoulliMarginalSlopePredictor, rows: &[(f64, f64, f64)]) -> PredictInput {
    let design = |bend: f64| {
        Array2::from_shape_fn((rows.len(), 2), |(i, j)| [1.0, (bend * i as f64).sin()][j])
    };
    let (marginal, slope) = (design(1.3), design(0.7));
    let q = Array1::from_iter(rows.iter().map(|row| row.0));
    let b = Array1::from_iter(rows.iter().map(|row| row.1));
    PredictInput {
        offset: q - marginal.dot(&predictor.beta_marginal),
        design: DesignMatrix::from(marginal),
        offset_noise: Some(b - slope.dot(&predictor.beta_slope)),
        design_noise: Some(DesignMatrix::from(slope)),
        auxiliary_scalar: Some(Array1::from_iter(rows.iter().map(|row| row.2))),
        auxiliary_matrix: None,
    }
}

/// The predicted rows of one `(q, b)` over the whole score axis are the nodes of the integral, so
/// the check reads nothing but predictions. On a normal law the rule is the trapezoid's, whose
/// error on an index that bends at its knots is of fourth order in the spacing.
fn assert_calibrated(degree: usize, marginals: &[f64]) {
    let spacing = 1.0 / 32.0;
    let normal: Vec<(f64, f64)> = (-1920..=1920)
        .map(|k| spacing * f64::from(k))
        .map(|z| (z, (spacing / std::f64::consts::TAU.sqrt()).ln() - 0.5 * z * z))
        .collect();
    for (label, predictor) in predictors(degree) {
        let nodes: Vec<(f64, f64)> = match &predictor.latent_measure {
            LatentMeasureKind::GlobalEmpirical { grid } => {
                grid.pairs().map(|(z, weight)| (z, weight.ln())).collect()
            }
            _ => normal.clone(),
        };
        for &q in marginals {
            for b in [0.0, 0.7, -1.3] {
                let rows: Vec<_> = nodes.iter().map(|&(z, _)| (q, b, z)).collect();
                let eta = predictor
                    .final_eta_from_theta(&input(&predictor, &rows), &predictor.theta())
                    .unwrap_or_else(|error| panic!("{label}, q={q}, b={b}: {error}"));
                let side = if q >= 0.0 { -1.0 } else { 1.0 };
                let terms: Vec<f64> = nodes
                    .iter()
                    .zip(&eta)
                    .map(|(&(_, log_weight), eta)| log_weight + normal_logcdf(side * eta))
                    .collect();
                let largest = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = terms.iter().map(|term| (term - largest).exp()).sum();
                let gap = largest + sum.ln() - normal_logcdf(side * q);
                assert!(gap.abs() < 1e-7, "{label}, q={q}, b={b}: calibration off by {gap:e}");
            }
        }
    }
}

/// The gradient in every coefficient, and the rate along primaries that move, against central
/// differences of the index.
fn assert_differentiated(degree: usize, marginals: &[f64]) {
    const STEP: f64 = 1e-5;
    let mut rows = Vec::new();
    for &q in marginals {
        for b in [0.0, 0.7, -1.3] {
            rows.extend([-1.4, 0.35, 2.2].map(|z| (q, b, z)));
        }
    }
    let q = Array1::from_iter(rows.iter().map(|row| row.0));
    let b = Array1::from_iter(rows.iter().map(|row| row.1));
    let (q_rate, b_rate) = (Array1::from_elem(q.len(), 0.8), Array1::from_elem(q.len(), -0.3));
    let close = |got: f64, wanted: f64, what: &str| {
        let gap = (got - wanted).abs();
        assert!(gap < 2e-6 * (1.0 + wanted.abs()), "{what}: {got:e} against {wanted:e}");
    };
    for (label, predictor) in predictors(degree) {
        let input = input(&predictor, &rows);
        let theta = predictor.theta();
        let (eta, gradient) = predictor
            .final_eta_and_gradient_from_theta(&input, &theta, true)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        let gradient = gradient.expect("gradient");
        for j in 0..theta.len() {
            let [above, below] = [STEP, -STEP].map(|step| {
                let mut moved = theta.clone();
                moved[j] += step;
                predictor.final_eta_from_theta(&input, &moved).expect("moved index")
            });
            for (row, at) in rows.iter().enumerate() {
                let wanted = (above[row] - below[row]) / (2.0 * STEP);
                close(gradient[[row, j]], wanted, &format!("{label}, {at:?}, coefficient {j}"));
            }
        }

        let flexible = predictor.flexible_rows(&input).expect("rows");
        let coefficients = [predictor.beta_score_warp.as_ref(), predictor.beta_link_dev.as_ref()];
        let at = |time: f64| {
            predictor
                .flexible_index_and_rate(
                    &flexible,
                    [&(&q + &(&q_rate * time)), &(&b + &(&b_rate * time))],
                    [&q_rate, &b_rate],
                    coefficients,
                )
                .unwrap_or_else(|error| panic!("{label}: {error}"))
        };
        let ((index, rate), (above, _), (below, _)) = (at(0.0), at(STEP), at(-STEP));
        for (row, place) in rows.iter().enumerate() {
            close(index[row], eta[row], &format!("{label}, {place:?}, index"));
            let wanted = (above[row] - below[row]) / (2.0 * STEP);
            close(rate[row], wanted, &format!("{label}, {place:?}, rate"));
        }
    }
}

#[test]
fn a_flexible_row_meets_its_calibration() {
    assert_calibrated(3, &[-40.0, -5.0, 0.3, 5.0, 40.0]);
}

#[test]
fn a_flexible_row_s_gradient_is_its_index_s_derivative() {
    assert_differentiated(3, &[-5.0, -1.0, 0.3, 5.0]);
}

/// Both `F_a` and `F_q` underflow at these marginals; their ratio does not.
#[test]
fn a_flexible_row_has_a_gradient_far_in_the_tail() {
    assert_differentiated(3, &[-40.0, 40.0]);
}

/// A link deviation of degree five has a continuous fourth derivative, which the fit needs.
#[test]
fn quintic_deviations_predict_like_cubic_ones() {
    assert_calibrated(5, &[-40.0, 0.3, 5.0]);
    assert_differentiated(5, &[-40.0, -1.0, 0.3, 5.0]);
}
