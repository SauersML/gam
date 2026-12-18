//! The probit index of a flexible row at fixed deviation coefficients,
//!
//! ```text
//! η(z) = s·(u + b·h(z) + w(u)),   u = a + b·z,
//! ```
//!
//! with its first two intercept derivatives: what solving for the intercept and
//! reading the likelihood need. The row lowering (`flex_row`) also needs each
//! deviation's columns.

use super::family::BernoulliMarginalSlopeFamily;
use super::flex_row::TERMS;
use super::{DeviationRuntime, EmpiricalZGrid};
use crate::latent_anchor::{CalibrationTail, sum_calibration_tail};
use ndarray::Array1;

/// The ends of the stretches of the score axis on which a row's index is one polynomial:
/// the score warp's breakpoints, and where `u = a + b·z` meets one of the link
/// deviation's.
pub(super) fn score_edges(
    [score_warp, link_dev]: [Option<&DeviationRuntime>; 2],
    a: f64,
    b: f64,
) -> Vec<f64> {
    let mut edges = vec![f64::NEG_INFINITY, f64::INFINITY];
    if let Some(runtime) = score_warp {
        edges.extend(runtime.breakpoints());
    }
    if let Some(runtime) = link_dev.filter(|_| b != 0.0) {
        let crossings = runtime.breakpoints().iter().map(|knot| (knot - a) / b);
        edges.extend(crossings.filter(|z| z.is_finite()));
    }
    edges.sort_by(f64::total_cmp);
    edges.dedup();
    edges
}

/// A deviation at fixed coefficients.
struct Curve<'a> {
    breakpoints: &'a [f64],
    /// Its polynomial on each span, in `value − left`.
    spans: Vec<[f64; TERMS]>,
    /// The constants it saturates at on the left and right of its support.
    tails: [f64; 2],
}

impl<'a> Curve<'a> {
    fn new(runtime: &'a DeviationRuntime, beta: &Array1<f64>) -> Result<Self, String> {
        runtime.validate_beta_shape(beta.view(), "deviation curve")?;
        let breakpoints = runtime
            .breakpoints()
            .as_slice()
            .ok_or("deviation breakpoints are not contiguous")?;
        let spans = (0..runtime.span_count())
            .map(|span| {
                let rows = runtime.rows_on_span::<TERMS>(span)?;
                Ok(rows.read(|row| row.dot(beta)).coefficients)
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            breakpoints,
            spans,
            tails: [
                runtime.left_tail_value(beta.view()),
                runtime.right_tail_value(beta.view()),
            ],
        })
    }

    /// The curve and its first two derivatives at `value`. An interior breakpoint
    /// belongs to the span on its left.
    #[inline]
    fn at(&self, value: f64) -> [f64; 3] {
        let last = self.spans.len();
        if value < self.breakpoints[0] {
            return [self.tails[0], 0.0, 0.0];
        }
        if value > self.breakpoints[last] {
            return [self.tails[1], 0.0, 0.0];
        }
        let span = self.breakpoints[1..last].partition_point(|&edge| edge < value);
        let coefficients = &self.spans[span];
        let x = value - self.breakpoints[span];
        let [mut curve, mut slope, mut bend] = [0.0; 3];
        for (power, &c) in coefficients.iter().enumerate().rev() {
            curve = curve * x + c;
            if power > 0 {
                slope = slope * x + power as f64 * c;
            }
            if power > 1 {
                bend = bend * x + (power * (power - 1)) as f64 * c;
            }
        }
        [curve, slope, bend]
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
        self.link.as_ref().map_or([0.0; 3], |curve| curve.at(u))
    }

    /// `η`, `∂η/∂a` and `∂²η/∂a²` at the score `z`.
    #[inline]
    pub(super) fn at(&self, a: f64, b: f64, z: f64) -> [f64; 3] {
        let u = a + b * z;
        let warp = self.warp.as_ref().map_or(0.0, |curve| curve.at(z)[0]);
        let [link, slope, bend] = self.link(u);
        [
            self.scale * (u + b * warp + link),
            self.scale * (1.0 + slope),
            self.scale * bend,
        ]
    }

    /// The calibration `E[Φ(η)]` under a finite law, on one of its tails.
    pub(super) fn grid_tail(
        &self,
        a: f64,
        b: f64,
        grid: &EmpiricalZGrid,
        survival_side: bool,
    ) -> CalibrationTail {
        let Ok(tail) = sum_calibration_tail(survival_side, grid.nodes.len(), |sum| {
            for (node, weight) in grid.pairs() {
                let [eta, eta_a, eta_aa] = self.at(a, b, node);
                sum.push(weight, eta, eta_a, eta_aa);
            }
            Ok::<_, std::convert::Infallible>(())
        });
        tail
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
