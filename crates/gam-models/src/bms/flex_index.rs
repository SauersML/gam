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
use super::{DeviationRuntime, EmpiricalZGrid};
use crate::latent_anchor::{CalibrationTail, sum_calibration_tail};
use ndarray::Array1;

/// A deviation at fixed coefficients.
struct Curve<'a> {
    breakpoints: &'a [f64],
    /// Its cubic on each span, in `value − left`.
    spans: Vec<[f64; 4]>,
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
        let mut spans = vec![[0.0; 4]; runtime.span_count()];
        let tables = [runtime.span_c0(), runtime.span_c1(), runtime.span_c2(), runtime.span_c3()];
        for (power, table) in tables.into_iter().enumerate() {
            for (span, columns) in spans.iter_mut().zip(table.rows()) {
                span[power] = columns.iter().zip(beta).map(|(column, beta)| column * beta).sum();
            }
        }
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
        let [c0, c1, c2, c3] = self.spans[span];
        let x = value - self.breakpoints[span];
        [
            ((c3 * x + c2) * x + c1) * x + c0,
            (3.0 * c3 * x + 2.0 * c2) * x + c1,
            6.0 * c3 * x + 2.0 * c2,
        ]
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
