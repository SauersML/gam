//! The index of a flexible row, `η(z) = s·(u + b·h(z) + w(u))` with `u = a + b·z`: the intercept
//! `a`, the slope `b`, the score warp `h`, the link deviation `w` and the probit frailty scale `s`.
//!
//! Its calibration `E[Φ(η(Z))]` is one finite sum, over the atoms of a declared law, or over the
//! Gauss–Legendre nodes of the cells of a Gaussian one. A cell ends at a breakpoint of `h` and
//! where `u` meets a breakpoint of `w`; between them `η` is one polynomial in `z`, and the cell's
//! own bound fixes its node count.

use super::*;
use crate::bms::deviation_runtime::LocalPolynomial;

/// The coefficients of a deviation's polynomial, whose degree is five at most.
pub(super) const TERMS: usize = 6;

/// The calibration's second derivative integrates `φ(z)·φ(η)·(∂χ/∂a − η·χ²)`, `χ = ∂η/∂a`, whose
/// polynomial has at most this degree.
const TAIL_DEGREE: usize = 13;

pub(super) type Span = LocalPolynomial<TERMS>;

/// The polynomial of `span` in powers of `x' − x`.
fn about(span: &Span, x: f64) -> [f64; TERMS] {
    exact_kernel::shifted_polynomial(span.coefficients, x - span.left)
}

/// The polynomial of `span` and its derivatives at `x`.
pub(super) fn derivatives(span: &Span, x: f64) -> [f64; TERMS] {
    const FACTORIAL: [f64; TERMS] = [1.0, 1.0, 2.0, 6.0, 24.0, 120.0];
    let c = about(span, x);
    std::array::from_fn(|k| FACTORIAL[k] * c[k])
}

/// The latent law a calibration sums over.
#[derive(Clone, Copy)]
pub(crate) enum CalibrationLaw<'a> {
    Gaussian { mean: f64, sd: f64 },
    Finite(AnchorGrid<'a>),
}

impl<'a> CalibrationLaw<'a> {
    /// The declared finite law, or `N(0, 1)` where none is declared.
    pub(crate) fn declared(law: Option<AnchorGrid<'a>>) -> Self {
        law.map_or(Self::Gaussian { mean: 0.0, sd: 1.0 }, Self::Finite)
    }
}

/// A stretch of the score axis on which `η` is one polynomial, or one atom of a finite law.
pub(super) struct Piece<'n> {
    /// A score inside, at which the deviations' polynomials are read.
    pub(super) probe: f64,
    pub(super) warp: Span,
    pub(super) link: Span,
    /// The edge it shares with the piece before it.
    pub(super) edge: Option<f64>,
    /// `(z, ln weight)`.
    pub(super) nodes: &'n [(f64, f64)],
}

/// A deviation and its coefficients.
type Deviation<'a> = (&'a DeviationRuntime, &'a Array1<f64>);

/// A row's index as a function of the intercept and the score.
#[derive(Clone, Copy)]
pub(crate) struct FlexIndex<'a> {
    pub(crate) scale: f64,
    pub(crate) slope: f64,
    pub(crate) warp: Option<Deviation<'a>>,
    pub(crate) link: Option<Deviation<'a>>,
}

impl SurvivalMarginalSlopeFamily {
    /// The index at the slope `slope` and the deviations' coefficients.
    pub(crate) fn flex_index<'a>(
        &'a self,
        slope: f64,
        beta_h: Option<&'a Array1<f64>>,
        beta_w: Option<&'a Array1<f64>>,
    ) -> Result<FlexIndex<'a>, String> {
        self.ensure_scalar_flex_exact_score_geometry("flexible index")?;
        Ok(FlexIndex {
            scale: self.probit_frailty_scale(),
            slope,
            warp: self.score_warp.as_ref().zip(beta_h),
            link: self.link_dev.as_ref().zip(beta_w),
        })
    }
}

/// The polynomial of every basis function of `deviation` at `x`.
fn basis(deviation: Option<Deviation<'_>>, x: f64) -> Result<Vec<Span>, String> {
    let Some((runtime, _)) = deviation else { return Ok(Vec::new()) };
    let mut spans = vec![Span { left: x, right: x, coefficients: [0.0; TERMS] }; runtime.basis_dim()];
    runtime.for_each_basis_polynomial_at::<TERMS>(x, |j, span| {
        spans[j] = span;
        Ok(())
    })?;
    Ok(spans)
}

impl FlexIndex<'_> {
    /// The coefficients of the score warp and of the link deviation.
    pub(super) fn widths(&self) -> [usize; 2] {
        [self.warp, self.link].map(|deviation| deviation.map_or(0, |(runtime, _)| runtime.basis_dim()))
    }

    /// The score warp's basis at the score `z` and the link deviation's at `u(z)`.
    pub(super) fn bases(&self, a: f64, z: f64) -> Result<[Vec<Span>; 2], String> {
        Ok([basis(self.warp, z)?, basis(self.link, a + self.slope * z)?])
    }

    /// Both deviations' polynomials at the score `z`.
    pub(super) fn spans(&self, a: f64, z: f64) -> Result<(Span, Span), String> {
        let span = |deviation: Option<Deviation<'_>>, x: f64| match deviation {
            Some((runtime, beta)) => runtime.local_polynomial_at(beta.view(), x),
            None => Ok(Span { left: x, right: x, coefficients: [0.0; TERMS] }),
        };
        Ok((span(self.warp, z)?, span(self.link, a + self.slope * z)?))
    }

    /// `[η, χ, ∂χ/∂a]` at the score `z`.
    fn on_spans(&self, a: f64, z: f64, warp: &Span, link: &Span) -> [f64; 3] {
        let u = a + self.slope * z;
        let w = about(link, u);
        [
            self.scale * (u + self.slope * about(warp, z)[0] + w[0]),
            self.scale * (1.0 + w[1]),
            self.scale * 2.0 * w[2],
        ]
    }

    /// `(η, χ)` at the score `z`.
    pub(crate) fn at(&self, a: f64, z: f64) -> Result<(f64, f64), String> {
        let (warp, link) = self.spans(a, z)?;
        let [eta, chi, _] = self.on_spans(a, z, &warp, &link);
        Ok((eta, chi))
    }

    /// `η` as a polynomial in `t`, `z = mean + sd·t`, on the spans `warp` and `link`.
    fn polynomial(&self, a: f64, mean: f64, sd: f64, warp: &Span, link: &Span) -> [f64; TERMS] {
        let u = a + self.slope * mean;
        let (h, w) = (about(warp, mean), about(link, u));
        let (mut score_power, mut index_power) = (1.0, 1.0);
        let mut c: [f64; TERMS] = std::array::from_fn(|k| {
            let term = self.slope * h[k] * score_power + w[k] * index_power;
            score_power *= sd;
            index_power *= self.slope * sd;
            term
        });
        c[0] += u;
        c[1] += self.slope * sd;
        c.map(|coefficient| self.scale * coefficient)
    }

    /// Visits the pieces of `E[Φ(sign·η(Z))]` at the intercept `a`, in the order of the score. A cell's
    /// nodes integrate `φ(z)·φ(η)` times a polynomial of degree `degree` at most.
    pub(super) fn for_each_piece(
        &self,
        law: CalibrationLaw<'_>,
        a: f64,
        sign: f64,
        degree: usize,
        mut visit: impl FnMut(Piece<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        let (mean, sd) = match law {
            CalibrationLaw::Finite(grid) => {
                for (&z, &log_weight) in grid.nodes.iter().zip(grid.log_weights) {
                    let (warp, link) = self.spans(a, z)?;
                    visit(Piece { probe: z, warp, link, edge: None, nodes: &[(z, log_weight)] })?;
                }
                return Ok(());
            }
            CalibrationLaw::Gaussian { mean, sd } => (mean, sd),
        };
        let mut edges = vec![f64::NEG_INFINITY, f64::INFINITY];
        if let Some((runtime, _)) = self.warp {
            edges.extend(runtime.breakpoints());
        }
        if let Some((runtime, _)) = self.link.filter(|_| self.slope != 0.0) {
            let crossings = runtime.breakpoints().iter().map(|knot| (knot - a) / self.slope);
            edges.extend(crossings.filter(|z| z.is_finite()));
        }
        edges.sort_by(f64::total_cmp);
        edges.dedup();
        let mut nodes = Vec::new();
        for cell in edges.windows(2) {
            let ends = [(cell[0] - mean) / sd, (cell[1] - mean) / sd];
            // Narrower than one unit in the last place of the standard axis.
            if ends[0] == ends[1] {
                continue;
            }
            let probe = exact_kernel::interval_probe_point(cell[0], cell[1])?;
            let (warp, link) = self.spans(a, probe)?;
            let index = self.polynomial(a, mean, sd, &warp, &link).map(|c| sign * c);
            nodes.clear();
            exact_kernel::visit_polynomial_log_quadrature(ends, index, degree, |t, weight| {
                nodes.push((mean + sd * t, weight));
            })?;
            let edge = cell[0].is_finite().then_some(cell[0]);
            visit(Piece { probe, warp, link, edge, nodes: &nodes })?;
        }
        Ok(())
    }

    /// The terms whose rounding a sum by pieces accumulates.
    pub(crate) fn summed_terms(&self, law: CalibrationLaw<'_>) -> usize {
        let breaks = |deviation: Option<Deviation<'_>>| {
            deviation.map_or(0, |(runtime, _)| runtime.breakpoints().len())
        };
        match law {
            CalibrationLaw::Finite(grid) => grid.len(),
            CalibrationLaw::Gaussian { .. } => {
                breaks(self.warp) + breaks(self.link) + 1 + exact_kernel::TERMINAL_GL_ORDER
            }
        }
    }

    /// `T = E[Φ(sign·η(Z))]` at the intercept `a` with `T′` and `T″`: the marginal failure for
    /// `sign = 1` and the marginal survival for `sign = −1`. Every term is a positive probability,
    /// so nothing subtracts probabilities near one, and nothing subtracts the calibration's target.
    pub(crate) fn tail(
        &self,
        law: CalibrationLaw<'_>,
        a: f64,
        sign: f64,
    ) -> Result<(f64, f64, f64), String> {
        let mut total = [0.0; 3];
        self.for_each_piece(law, a, sign, TAIL_DEGREE, |piece| {
            let mut sums = [0.0; 3];
            for &(z, log_weight) in piece.nodes {
                let [eta, chi, bend] = self.on_spans(a, z, &piece.warp, &piece.link);
                let (log_probability, mills) = signed_probit_logcdf_and_mills_ratio(sign * eta);
                let mass = (log_weight + log_probability).exp();
                let density = sign * mass * mills;
                sums[0] += mass;
                sums[1] += density * chi;
                sums[2] += density * (bend - eta * chi * chi);
            }
            for (total, sum) in total.iter_mut().zip(sums) {
                *total += sum;
            }
            Ok(())
        })?;
        Ok(total.into())
    }
}
