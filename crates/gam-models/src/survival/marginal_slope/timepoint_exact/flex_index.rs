//! The index of a flexible row, `η(z) = s·(u + b·h(z) + w(u))` with `u = a + b·z`: the intercept
//! `a`, the slope `b`, the score warp `h`, the link deviation `w` and the probit frailty scale `s`.
//!
//! Its calibration `E[Φ(η(Z))]` is one finite sum, over the atoms of a declared law, or over the
//! Gauss–Legendre nodes of the cells of a Gaussian one. A cell ends at a breakpoint of `h` and
//! where `u` meets a breakpoint of `w`; between them `η` is one polynomial in `z`, and the cell's
//! own bound fixes its node count.

use super::*;
use crate::bms::deviation_runtime::LocalPolynomial;
use gam_math::special::logaddexp;
use crate::latent_anchor::{
    LogTailResidual, anchor_residual_rounding, smaller_tail_log_target, solve_log_tail_root,
};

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
    /// The declared finite law the flexible program anchors on at `row`, or `None` on the Gaussian
    /// law (gam#2948).
    pub(crate) fn flex_law_grid(&self, row: Option<usize>) -> Result<Option<AnchorGrid<'_>>, String> {
        self.latent_law.as_deref().map(|law| law.scalar_grid(row)).transpose()
    }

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
    let mut spans = vec![Span { left: x, coefficients: [0.0; TERMS] }; runtime.basis_dim()];
    runtime.for_each_basis_polynomial_at::<TERMS>(x, |j, span| {
        spans[j] = span;
        Ok(())
    })?;
    Ok(spans)
}

/// `exp(log_unit)·sums`, a sum of terms in the unit of its largest one, so that nothing underflows
/// with the sum.
#[derive(Clone, Copy)]
struct ScaledSum {
    log_unit: f64,
    sums: [f64; 4],
}

impl ScaledSum {
    const ZERO: Self = Self { log_unit: f64::NEG_INFINITY, sums: [0.0; 4] };

    fn add(&mut self, mut other: Self) {
        if other.log_unit > self.log_unit {
            std::mem::swap(self, &mut other);
        }
        if other.log_unit != f64::NEG_INFINITY {
            let scale = (other.log_unit - self.log_unit).exp();
            for (sum, term) in self.sums.iter_mut().zip(other.sums) {
                *sum += scale * term;
            }
        }
    }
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
            None => Ok(Span { left: x, coefficients: [0.0; TERMS] }),
        };
        Ok((span(self.warp, z)?, span(self.link, a + self.slope * z)?))
    }

    /// `[η, η_a, η_b, η_aa]` at the score `z`.
    fn on_spans(&self, a: f64, z: f64, warp: &Span, link: &Span) -> [f64; 4] {
        let u = a + self.slope * z;
        let (h, w) = (about(warp, z)[0], about(link, u));
        let chi = self.scale * (1.0 + w[1]);
        [
            self.scale * (u + self.slope * h + w[0]),
            chi,
            z * chi + self.scale * h,
            self.scale * 2.0 * w[2],
        ]
    }

    /// `[η, η_a, η_b]` at the score `z`.
    pub(crate) fn at(&self, a: f64, z: f64) -> Result<[f64; 3], String> {
        let (warp, link) = self.spans(a, z)?;
        let [eta, eta_a, eta_b, _] = self.on_spans(a, z, &warp, &link);
        Ok([eta, eta_a, eta_b])
    }

    /// `η`'s derivatives at the score `z` in the coefficients of the score warp, then of the link
    /// deviation, on the polynomials `bases` of their basis functions there.
    fn on_bases(&self, a: f64, z: f64, [warp, link]: &[Vec<Span>; 2]) -> impl Iterator<Item = f64> {
        let (scale, slope) = (self.scale, self.slope);
        let u = a + slope * z;
        let warp = warp.iter().map(move |span| scale * slope * about(span, z)[0]);
        warp.chain(link.iter().map(move |span| scale * about(span, u)[0]))
    }

    /// `η`'s derivatives at the score `z` in the coefficients of the score warp, then of the link
    /// deviation.
    pub(crate) fn by_coefficients(&self, a: f64, z: f64) -> Result<Array1<f64>, String> {
        Ok(self.on_bases(a, z, &self.bases(a, z)?).collect())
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
    /// nodes integrate `φ(z)·φ(η)` times a polynomial of degree `degree` at most. Returns the log of
    /// a bound on the mass that the cells' windows leave out.
    pub(super) fn for_each_piece(
        &self,
        law: CalibrationLaw<'_>,
        a: f64,
        sign: f64,
        degree: usize,
        mut visit: impl FnMut(Piece<'_>) -> Result<(), String>,
    ) -> Result<f64, String> {
        let (mean, sd) = match law {
            CalibrationLaw::Finite(grid) => {
                for (&z, &log_weight) in grid.nodes.iter().zip(grid.log_weights) {
                    let (warp, link) = self.spans(a, z)?;
                    visit(Piece { probe: z, warp, link, edge: None, nodes: &[(z, log_weight)] })?;
                }
                return Ok(f64::NEG_INFINITY);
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
        let mut log_dropped = f64::NEG_INFINITY;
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
            let dropped =
                exact_kernel::visit_polynomial_log_quadrature(ends, index, degree, |t, weight| {
                    nodes.push((mean + sd * t, weight));
                })?;
            log_dropped = logaddexp(log_dropped, dropped);
            let edge = cell[0].is_finite().then_some(cell[0]);
            visit(Piece { probe, warp, link, edge, nodes: &nodes })?;
        }
        Ok(log_dropped)
    }

    /// `[ln T, T_a/T, T_aa/T, T_b/T, r]` of `T = E[Φ(sign·η(Z))]` at the intercept `a`: the marginal
    /// failure for `sign = 1` and the marginal survival for `sign = −1`. Every term is a positive
    /// probability, so nothing subtracts probabilities near one. `r` bounds the relative error of
    /// `T` as a sum: the rounding of the longest piece and of the pieces' sum, and the mass that the
    /// windows leave out.
    pub(crate) fn log_tail(
        &self,
        law: CalibrationLaw<'_>,
        a: f64,
        sign: f64,
    ) -> Result<[f64; 5], String> {
        let mut total = ScaledSum::ZERO;
        let (mut pieces, mut longest) = (0_usize, 0_usize);
        let log_dropped = self.for_each_piece(law, a, sign, TAIL_DEGREE, |piece| {
            (pieces, longest) = (pieces + 1, longest.max(piece.nodes.len()));
            let mut sum = ScaledSum::ZERO;
            for &(z, log_weight) in piece.nodes {
                let [eta, eta_a, eta_b, eta_aa] = self.on_spans(a, z, &piece.warp, &piece.link);
                let (log_probability, mills) = signed_probit_logcdf_and_mills_ratio(sign * eta);
                let density = sign * mills;
                let curvature = eta_aa - eta * eta_a * eta_a;
                sum.add(ScaledSum {
                    log_unit: log_weight + log_probability,
                    sums: [1.0, density * eta_a, density * curvature, density * eta_b],
                });
            }
            total.add(sum);
            Ok(())
        })?;
        let [tail, slopes @ ..] = total.sums;
        let log_tail = total.log_unit + tail.ln();
        if log_tail.is_nan() {
            return Err(format!(
                "a flexible row's calibration is not a number at intercept {a:.6e} and slope {:.6e}",
                self.slope
            ));
        }
        let [by_a, by_aa, by_b] = slopes.map(|slope| slope / tail);
        let dropped = if log_dropped == f64::NEG_INFINITY {
            0.0
        } else {
            (log_dropped - log_tail).exp()
        };
        Ok([log_tail, by_a, by_aa, by_b, f64::EPSILON * (pieces + longest) as f64 + dropped])
    }

    /// `T`'s derivatives over `T` at the fixed intercept `a`, in the coefficients of the score warp,
    /// then of the link deviation. `log_tail` is `ln T` there ([`Self::log_tail`]).
    pub(crate) fn log_tail_by_coefficients(
        &self,
        law: CalibrationLaw<'_>,
        a: f64,
        sign: f64,
        log_tail: f64,
    ) -> Result<Array1<f64>, String> {
        let [warps, links] = self.widths();
        let mut sums = Array1::zeros(warps + links);
        self.for_each_piece(law, a, sign, TAIL_DEGREE, |piece| {
            let bases = self.bases(a, piece.probe)?;
            for &(z, log_weight) in piece.nodes {
                let [eta, ..] = self.on_spans(a, z, &piece.warp, &piece.link);
                let (log_probability, mills) = signed_probit_logcdf_and_mills_ratio(sign * eta);
                let density = sign * mills * (log_weight + log_probability - log_tail).exp();
                for (sum, by) in sums.iter_mut().zip(self.on_bases(a, z, &bases)) {
                    *sum += density * by;
                }
            }
            Ok(())
        })?;
        Ok(sums)
    }

    /// The intercept `a` at which `E[Φ(η(Z))] = Φ(q)`, searched from `start`, and `T_a/T` there,
    /// `T` the smaller of the two tails: `E[Φ(−η)] = Φ(−q)` where `q ≥ 0`, `E[Φ(η)] = Φ(q)`
    /// otherwise. The residual is `ln T − ln Φ(−|q|)`, so the root is held to the relative accuracy
    /// of a probability of any size, whatever `start` is.
    pub(crate) fn solve(
        &self,
        law: CalibrationLaw<'_>,
        q: f64,
        start: f64,
    ) -> Result<(f64, f64), String> {
        let survival_side = q >= 0.0;
        let sign = if survival_side { -1.0 } else { 1.0 };
        let log_target = smaller_tail_log_target(q);
        let logarithms = anchor_residual_rounding(log_target, 0);
        // The last evaluation: the root is at most one step from it, short enough for the slope to
        // follow to rounding.
        let (mut last, mut slope, mut curvature) = (start, 0.0, 0.0);
        let (a, _) = solve_log_tail_root(
            start,
            survival_side,
            |a| {
                let [log_tail, by_a, by_aa, _, summed] = self.log_tail(law, a, sign)?;
                (last, slope, curvature) = (a, by_a, by_aa - by_a * by_a);
                let (value, rounding) = (log_tail - log_target, logarithms + summed);
                Ok(LogTailResidual { value, first: slope, second: curvature, rounding })
            },
            "a flexible row's intercept",
            || format!("q={q}, slope={}", self.slope),
        )?;
        let rate = slope + curvature * (a - last);
        if !(rate.is_finite() && rate * sign > 0.0) {
            return Err(format!(
                "a flexible row's calibration does not rise with its intercept: d ln T/da={rate:.3e} \
                 at intercept {a:.6e} (q={q:.6e}, slope={:.6e})",
                self.slope
            ));
        }
        Ok((a, rate))
    }
}
