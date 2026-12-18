//! The probit index of a flexible row at fixed deviation coefficients,
//!
//! ```text
//! η(z) = s·(u + b·h(z) + w(u)),   u = a + b·z,
//! ```
//!
//! with its first two intercept derivatives, and its calibration `E[Φ(η(Z))]` over a law
//! of the score: what solving for the intercept and reading the likelihood need. The row
//! lowering (`flex_row`) also needs each deviation's columns.

use super::deviation_runtime::LocalPolynomial;
use super::family::BernoulliMarginalSlopeFamily;
use super::flex_row::TERMS;
use super::{DeviationRuntime, EmpiricalZGrid};
use crate::index_quadrature::{
    interval_probe_point, shifted_polynomial, visit_polynomial_log_quadrature,
};
use crate::latent_anchor::{CalibrationTail, sum_calibration_tail};
use gam_math::special::logaddexp;
use ndarray::Array1;

/// The degree of `η_aa − η·η_a²`, which the calibration's second intercept derivative
/// integrates against `φ(z)·φ(η)`.
const TAIL_DEGREE: usize = 3 * TERMS - 5;

/// One polynomial of a deviation.
type Span = LocalPolynomial<TERMS>;

fn constant(value: f64) -> Span {
    let mut coefficients = [0.0; TERMS];
    coefficients[0] = value;
    Span { left: 0.0, coefficients }
}

/// `span` in powers of `x' − x`.
fn about(span: &Span, x: f64) -> [f64; TERMS] {
    shifted_polynomial(span.coefficients, x - span.left)
}

/// The ends of the stretches of the score axis on which a row's index is one polynomial:
/// the score warp's breakpoints, and where `u = a + b·z` meets one of the link
/// deviation's.
pub(super) fn score_edges<'k>(
    warp: impl IntoIterator<Item = &'k f64>,
    link: impl IntoIterator<Item = &'k f64>,
    a: f64,
    b: f64,
) -> Vec<f64> {
    let mut edges = vec![f64::NEG_INFINITY, f64::INFINITY];
    edges.extend(warp);
    if b != 0.0 {
        let crossings = link.into_iter().map(|knot| (knot - a) / b);
        edges.extend(crossings.filter(|z| z.is_finite()));
    }
    edges.sort_by(f64::total_cmp);
    edges.dedup();
    edges
}

/// A law of the score that an index is averaged over.
#[derive(Clone, Copy)]
pub(super) enum ScoreLaw<'a> {
    Gaussian { mean: f64, sd: f64 },
    Finite(&'a EmpiricalZGrid),
}

impl<'a> ScoreLaw<'a> {
    /// The declared finite law, or the standard normal where none is declared.
    pub(super) fn declared(grid: Option<&'a EmpiricalZGrid>) -> Self {
        grid.map_or(Self::Gaussian { mean: 0.0, sd: 1.0 }, Self::Finite)
    }
}

/// A deviation at fixed coefficients.
struct Curve<'a> {
    breakpoints: &'a [f64],
    spans: Vec<Span>,
    /// The constants it saturates at on the left and right of its support.
    tails: [Span; 2],
}

impl<'a> Curve<'a> {
    fn new(runtime: &'a DeviationRuntime, beta: &Array1<f64>) -> Result<Self, String> {
        runtime.validate_beta_shape(beta.view(), "deviation curve")?;
        let breakpoints = runtime
            .breakpoints()
            .as_slice()
            .ok_or("deviation breakpoints are not contiguous")?;
        let spans = (0..runtime.span_count())
            .map(|span| Ok(runtime.rows_on_span::<TERMS>(span)?.read(|row| row.dot(beta))))
            .collect::<Result<Vec<_>, String>>()?;
        let tails = [runtime.left_tail_value(beta.view()), runtime.right_tail_value(beta.view())];
        Ok(Self { breakpoints, spans, tails: tails.map(constant) })
    }

    /// The polynomial around `value`. An interior breakpoint belongs to the span on its left.
    #[inline]
    fn span(&self, value: f64) -> &Span {
        let last = self.spans.len();
        if value < self.breakpoints[0] {
            &self.tails[0]
        } else if value > self.breakpoints[last] {
            &self.tails[1]
        } else {
            &self.spans[self.breakpoints[1..last].partition_point(|&edge| edge < value)]
        }
    }
}

pub(super) struct FlexIndex<'a> {
    scale: f64,
    warp: Option<Curve<'a>>,
    link: Option<Curve<'a>>,
}

impl FlexIndex<'_> {
    /// `w(u)` and its first two derivatives.
    #[inline]
    pub(super) fn link(&self, u: f64) -> [f64; 3] {
        self.link.as_ref().map_or([0.0; 3], |curve| curve.span(u).derivatives(u))
    }

    /// The polynomials of the score warp and of the link deviation around the score `z`.
    #[inline]
    fn spans(&self, a: f64, b: f64, z: f64) -> [Span; 2] {
        [(&self.warp, z), (&self.link, a + b * z)]
            .map(|(curve, x)| curve.as_ref().map_or(constant(0.0), |curve| *curve.span(x)))
    }

    /// `η`, `∂η/∂a` and `∂²η/∂a²` at the score `z` on those polynomials.
    #[inline]
    fn on_spans(&self, [warp, link]: &[Span; 2], a: f64, b: f64, z: f64) -> [f64; 3] {
        let u = a + b * z;
        let [value, slope, bend] = link.derivatives(u);
        let [warp] = warp.derivatives(z);
        [
            self.scale * (u + b * warp + value),
            self.scale * (1.0 + slope),
            self.scale * bend,
        ]
    }

    /// `η`, `∂η/∂a` and `∂²η/∂a²` at the score `z`.
    #[inline]
    pub(super) fn at(&self, a: f64, b: f64, z: f64) -> [f64; 3] {
        self.on_spans(&self.spans(a, b, z), a, b, z)
    }

    /// `η` on those polynomials in powers of `t`, `z = mean + sd·t`.
    fn polynomial(
        &self,
        [warp, link]: &[Span; 2],
        [a, b]: [f64; 2],
        [mean, sd]: [f64; 2],
    ) -> [f64; TERMS] {
        let u = a + b * mean;
        let (warp, link) = (about(warp, mean), about(link, u));
        let (mut score_power, mut index_power) = (1.0, 1.0);
        let mut index: [f64; TERMS] = std::array::from_fn(|k| {
            let term = b * warp[k] * score_power + link[k] * index_power;
            score_power *= sd;
            index_power *= b * sd;
            term
        });
        index[0] += u;
        index[1] += b * sd;
        index.map(|coefficient| self.scale * coefficient)
    }

    /// The calibration `E[Φ(η)]` under `law`, on one of its tails: a sum over the law's
    /// nodes. A Gaussian law's are the Gauss–Legendre nodes of the cells between the
    /// index's edges, and what their windows leave out of the tail is charged to its
    /// rounding.
    pub(super) fn tail(
        &self,
        a: f64,
        b: f64,
        law: ScoreLaw<'_>,
        survival_side: bool,
    ) -> Result<CalibrationTail, String> {
        let (mean, sd) = match law {
            ScoreLaw::Finite(grid) => {
                return sum_calibration_tail(survival_side, |sum| {
                    for (node, weight) in grid.pairs() {
                        let [eta, eta_a, eta_aa] = self.at(a, b, node);
                        sum.push(weight, eta, eta_a, eta_aa);
                    }
                    Ok(())
                });
            }
            ScoreLaw::Gaussian { mean, sd } => (mean, sd),
        };
        if !(mean.is_finite() && sd.is_finite() && sd > 0.0) {
            return Err(format!("N({mean}, {sd}²) is not a Gaussian law"));
        }
        let sign = if survival_side { -1.0 } else { 1.0 };
        let [warp, link] =
            [&self.warp, &self.link].map(|curve| curve.iter().flat_map(|curve| curve.breakpoints));
        let mut cells = Vec::new();
        for ends in score_edges(warp, link, a, b).windows(2) {
            let standard = [(ends[0] - mean) / sd, (ends[1] - mean) / sd];
            // Else narrower than one unit in the last place of the standard axis.
            if standard[0] < standard[1] {
                let inside = interval_probe_point(ends[0], ends[1])?;
                let spans = self.spans(a, b, inside);
                let index = self.polynomial(&spans, [a, b], [mean, sd]).map(|c| sign * c);
                cells.push((standard, spans, index));
            }
        }
        let mut log_dropped = f64::NEG_INFINITY;
        let tail = sum_calibration_tail(survival_side, |sum| {
            log_dropped = f64::NEG_INFINITY;
            for &(ends, spans, index) in &cells {
                let dropped = visit_polynomial_log_quadrature(
                    ends,
                    index,
                    TAIL_DEGREE,
                    |t, log_weight| {
                        let [eta, eta_a, eta_aa] = self.on_spans(&spans, a, b, mean + sd * t);
                        sum.push_log_weight(log_weight, eta, eta_a, eta_aa);
                    },
                )?;
                log_dropped = logaddexp(log_dropped, dropped);
            }
            Ok::<_, String>(())
        })?;
        Ok(CalibrationTail {
            tail_rounding_ratio: (log_dropped - tail.log_tail).exp(),
            ..tail
        })
    }

    /// `(ln P, ln(1 − P))` of `P = E[Φ(η)]` under `law`: the smaller of the two from its own
    /// positive terms, the larger as one less it.
    pub(super) fn log_probabilities(
        &self,
        a: f64,
        b: f64,
        law: ScoreLaw<'_>,
    ) -> Result<(f64, f64), String> {
        let event = self.tail(a, b, law, false)?.log_tail;
        let complement = self.tail(a, b, law, true)?.log_tail;
        Ok(if event <= complement {
            (event, (-event.exp()).ln_1p())
        } else {
            ((-complement.exp()).ln_1p(), complement)
        })
    }
}

impl BernoulliMarginalSlopeFamily {
    pub(super) fn flex_index(
        &self,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
    ) -> Result<FlexIndex<'_>, String> {
        let warp = self.score_warp.as_ref().zip(beta_h);
        let link = self.link_dev.as_ref().zip(beta_w);
        Ok(FlexIndex {
            scale: self.probit_frailty_scale(),
            warp: warp.map(|(runtime, beta)| Curve::new(runtime, beta)).transpose()?,
            link: link.map(|(runtime, beta)| Curve::new(runtime, beta)).transpose()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::moving_law_rule::tests::reference_gaussian_anchor;
    use super::*;

    /// The polynomial in `t` that fixes a cell's nodes is the index at the score `mean + sd·t`.
    #[test]
    fn the_index_polynomial_is_the_index_on_its_cell() {
        let curve = |left: f64, phase: f64| Curve {
            breakpoints: &[-9.0, 9.0],
            spans: vec![Span {
                left,
                coefficients: std::array::from_fn(|k| 0.2 * (phase + k as f64).sin()),
            }],
            tails: [constant(0.0); 2],
        };
        let index =
            FlexIndex { scale: 0.8, warp: Some(curve(0.3, 1.0)), link: Some(curve(-0.6, 2.5)) };
        let (a, b, mean, sd) = (0.4, -1.3, 0.2, 0.7);
        let polynomial = index.polynomial(&index.spans(a, b, mean), [a, b], [mean, sd]);
        for t in [-1.5, 0.0, 0.4, 2.0] {
            let value = polynomial.iter().rev().fold(0.0, |sum, &c| sum * t + c);
            let [eta, ..] = index.at(a, b, mean + sd * t);
            assert!((value - eta).abs() <= 1e-12 * (1.0 + eta.abs()), "t = {t}: {value} vs {eta}");
        }
    }

    /// gam#4028: the expectation over a Gaussian law is exact at steep slopes, whether the
    /// index is affine and only cut at the warp's breakpoints, or cubic between them.
    /// On `U ~ N(0.3, 0.8²)`, at the intercept that puts the affine `P` at `Φ(q)`, both
    /// `P` and `1 − P` match a composite Gauss–Legendre reference that shares nothing with
    /// the certified rule.
    #[test]
    fn a_gaussian_law_is_integrated_exactly_at_steep_slopes_4028() {
        let (mean, sd) = (0.3, 0.8);
        let law = ScoreLaw::Gaussian { mean, sd };
        let breakpoints = [-0.4, 0.9];
        let [k1, k2] = breakpoints;
        let k3 = 0.2;
        for slope in [5.0, 10.0, 20.0] {
            for q in [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0] {
                let intercept = q * (slope * sd).hypot(1.0) - slope * mean;
                // `b·h(u) = γ·(u − k1)(u − k2)(u − k3)` between the breakpoints, zero outside.
                for gamma in [0.0, 0.6 * slope] {
                    let mut warp = constant(0.0);
                    warp.left = k1;
                    let (second, third) = (k1 - k2, k1 - k3);
                    let coefficients = [0.0, second * third, second + third, 1.0];
                    for (c, value) in warp.coefficients.iter_mut().zip(coefficients) {
                        *c = gamma / slope * value;
                    }
                    let index = FlexIndex {
                        scale: 1.0,
                        warp: Some(Curve {
                            breakpoints: &breakpoints,
                            spans: vec![warp],
                            tails: [constant(0.0); 2],
                        }),
                        link: None,
                    };
                    let affine = [intercept, slope, 0.0, 0.0];
                    let cubic = [
                        intercept - gamma * k1 * k2 * k3,
                        slope + gamma * (k1 * k2 + k1 * k3 + k2 * k3),
                        -gamma * (k1 + k2 + k3),
                        gamma,
                    ];
                    let (event, complement) = reference_gaussian_anchor(
                        &[
                            (f64::NEG_INFINITY, k1, affine),
                            (k1, k2, cubic),
                            (k2, f64::INFINITY, affine),
                        ],
                        mean,
                        sd,
                    );
                    let (log_event, log_complement) =
                        index.log_probabilities(intercept, slope, law).expect("probabilities");
                    for (got, want) in [(log_event, event), (log_complement, complement)] {
                        assert!(
                            (got.exp() / want - 1.0).abs() < 1e-12,
                            "slope {slope}, q = {q}, γ = {gamma}: {} vs {want}",
                            got.exp()
                        );
                    }
                }
            }
        }
    }
}
