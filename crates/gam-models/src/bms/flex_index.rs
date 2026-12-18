//! The index of a flexible marginal-slope row, yes/no or survival, at fixed coefficients:
//!
//! ```text
//! η(z) = s·(u + b·h(z) + w(u)),   u = a + b·z,
//! ```
//!
//! the intercept `a`, the slope `b`, the score warp `h`, the link deviation `w` and the probit frailty
//! scale `s`. Its calibration `E[Φ(±η(Z))]` is one finite sum, over the atoms of a finite law or over
//! the Gauss–Legendre nodes of the cells of a Gaussian one. A cell ends at a breakpoint of `h` and
//! where `u` meets a breakpoint of `w`; between them `η` is one polynomial in `z`, and the cell's own
//! bound fixes its node count.
//!
//! `TERMS` is one more than the highest degree of a deviation.

use super::deviation_runtime::LocalPolynomial;
use super::moving_law_rule::{MovingLawError, MovingLawRowLaw, log_grid_anchor_probabilities};
use super::DeviationRuntime;
use crate::index_quadrature::{
    interval_probe_point, shifted_polynomial, visit_polynomial_log_quadrature,
};
use crate::latent_anchor::{
    AnchorGrid, LINEAR_RESIDUAL_FLOOR, LogTailResidual, LogTailRoot, TOGETHER,
    anchor_residual_rounding, log_derivatives, smaller_tail_log_target, solve_log_tail_root,
};
use gam_math::probability::{normal_cdfs_and_pdfs, signed_probit_logcdf_and_mills_ratio};
use gam_math::special::logaddexp;
use ndarray::Array1;
use smallvec::SmallVec;

/// The law of the score that a calibration averages over.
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

fn constant<const TERMS: usize>(value: f64) -> LocalPolynomial<TERMS> {
    let mut coefficients = [0.0; TERMS];
    coefficients[0] = value;
    LocalPolynomial { left: 0.0, coefficients }
}

/// A deviation at fixed coefficients.
pub(crate) struct Curve<'a, const TERMS: usize> {
    pub(crate) runtime: &'a DeviationRuntime,
    pub(super) beta: &'a [f64],
    breakpoints: &'a [f64],
    spans: SmallVec<[LocalPolynomial<TERMS>; 12]>,
    /// The constants it saturates at on the left and right of its support.
    tails: [LocalPolynomial<TERMS>; 2],
}

impl<'a, const TERMS: usize> Curve<'a, TERMS> {
    fn new(runtime: &'a DeviationRuntime, beta: &'a Array1<f64>) -> Result<Self, String> {
        runtime.validate_beta_shape(beta.view(), "deviation")?;
        let contiguous = |values: &'a Array1<f64>| {
            values.as_slice().ok_or("a deviation's breakpoints or coefficients are not contiguous")
        };
        let spans = (0..runtime.span_count())
            .map(|span| Ok(runtime.rows_on_span::<TERMS>(span)?.read(|row| row.dot(beta))))
            .collect::<Result<_, String>>()?;
        let tails = [runtime.left_tail_value(beta.view()), runtime.right_tail_value(beta.view())];
        Ok(Self {
            runtime,
            beta: contiguous(beta)?,
            breakpoints: contiguous(runtime.breakpoints())?,
            spans,
            tails: tails.map(constant),
        })
    }

    /// The polynomial around `x`. An interior breakpoint belongs to the span on its left.
    #[inline]
    fn at(&self, x: f64) -> &LocalPolynomial<TERMS> {
        let last = self.spans.len();
        if x < self.breakpoints[0] {
            &self.tails[0]
        } else if x > self.breakpoints[last] {
            &self.tails[1]
        } else {
            &self.spans[self.breakpoints[1..last].partition_point(|&edge| edge < x)]
        }
    }

    /// The polynomial of every basis function around `x`.
    fn basis(&self, x: f64) -> Result<Vec<LocalPolynomial<TERMS>>, String> {
        let mut basis = vec![constant(0.0); self.runtime.basis_dim()];
        self.runtime.for_each_basis_polynomial_at::<TERMS>(x, |j, polynomial| {
            basis[j] = polynomial;
            Ok(())
        })?;
        Ok(basis)
    }
}

/// Both deviations at fixed coefficients, for every row of an evaluation.
pub(crate) struct Deviations<'a, const TERMS: usize> {
    scale: f64,
    warp: Option<Curve<'a, TERMS>>,
    link: Option<Curve<'a, TERMS>>,
}

impl<'a, const TERMS: usize> Deviations<'a, TERMS> {
    /// The score warp and the link deviation, each with its coefficients.
    pub(crate) fn new(
        scale: f64,
        warp: Option<(&'a DeviationRuntime, &'a Array1<f64>)>,
        link: Option<(&'a DeviationRuntime, &'a Array1<f64>)>,
    ) -> Result<Self, String> {
        Ok(Self {
            scale,
            warp: warp.map(|(runtime, beta)| Curve::new(runtime, beta)).transpose()?,
            link: link.map(|(runtime, beta)| Curve::new(runtime, beta)).transpose()?,
        })
    }

    /// The index of a row of slope `slope`.
    #[inline]
    pub(crate) fn at_slope(&self, slope: f64) -> FlexIndex<'_, TERMS> {
        FlexIndex { scale: self.scale, slope, warp: self.warp.as_ref(), link: self.link.as_ref() }
    }
}

/// A stretch of the score axis on which `η` is one polynomial, or one atom of a finite law.
pub(crate) struct Piece<'n, const TERMS: usize> {
    /// A score inside.
    pub(crate) probe: f64,
    /// The deviations' polynomials around it.
    pub(crate) warp: LocalPolynomial<TERMS>,
    pub(crate) link: LocalPolynomial<TERMS>,
    /// The edge it shares with the piece before it.
    pub(crate) edge: Option<f64>,
    /// `(z, ln weight)`.
    pub(crate) nodes: &'n [(f64, f64)],
}

/// `exp(log_unit)·sums`, a sum of terms in the unit of its largest one, so that nothing underflows
/// with the sum.
#[derive(Clone, Copy)]
struct ScaledSum {
    log_unit: f64,
    sums: [f64; 5],
}

impl ScaledSum {
    const ZERO: Self = Self { log_unit: f64::NEG_INFINITY, sums: [0.0; 5] };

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

/// `Σ w·[Φ(x), φ(x)·s]` over nodes `x` of weight `w`, whose `Φ` and `φ` are formed in groups.
#[derive(Default)]
struct TailNodes {
    /// The nodes that wait for their group to be full.
    waiting: usize,
    x: [f64; TOGETHER],
    weights: [f64; TOGETHER],
    slopes: [[f64; 4]; TOGETHER],
    /// The groups in `sums`.
    settled: usize,
    sums: [f64; 5],
}

impl TailNodes {
    #[inline]
    fn add(&mut self, x: f64, weight: f64, slopes: [f64; 4]) {
        if self.waiting == TOGETHER {
            self.settle();
        }
        self.x[self.waiting] = x;
        self.weights[self.waiting] = weight;
        self.slopes[self.waiting] = slopes;
        self.waiting += 1;
    }

    /// Adds the waiting nodes to the sums, as one group.
    fn settle(&mut self) {
        let [mut probabilities, mut densities] = [[0.0; TOGETHER]; 2];
        let waiting = ..self.waiting;
        normal_cdfs_and_pdfs(&self.x[waiting], &mut probabilities[waiting], &mut densities[waiting]);
        let mut own = [0.0; 5];
        for k in 0..self.waiting {
            own[0] += self.weights[k] * probabilities[k];
            let density = self.weights[k] * densities[k];
            for (sum, slope) in own[1..].iter_mut().zip(self.slopes[k]) {
                *sum += density * slope;
            }
        }
        for (sum, own) in self.sums.iter_mut().zip(own) {
            *sum += own;
        }
        (self.waiting, self.settled) = (0, self.settled + 1);
    }
}

/// `[∂_a, ∂_a², ∂_a³, ∂_b] Φ(η)` over `φ(η)` from `[η, η_a, η_b, η_aa, η_aaa]`.
#[inline]
fn probability_derivatives([eta, by_a, by_b, by_aa, by_aaa]: [f64; 5]) -> [f64; 4] {
    let square = by_a * by_a;
    [
        by_a,
        by_aa - eta * square,
        by_aaa - by_a * (3.0 * eta * by_aa - (eta * eta - 1.0) * square),
        by_b,
    ]
}

/// A row's index as a function of the intercept and the score.
#[derive(Clone, Copy)]
pub(crate) struct FlexIndex<'a, const TERMS: usize> {
    pub(crate) scale: f64,
    pub(crate) slope: f64,
    pub(crate) warp: Option<&'a Curve<'a, TERMS>>,
    pub(crate) link: Option<&'a Curve<'a, TERMS>>,
}

impl<const TERMS: usize> FlexIndex<'_, TERMS> {
    /// The degree of `η_aa − η·η_a²`, which the calibration's second derivative integrates against
    /// `φ(z)·φ(η)`. The third only sets the length of a search's step.
    const TAIL_DEGREE: usize = 3 * TERMS - 5;

    /// The coefficients of the score warp and of the link deviation.
    pub(crate) fn widths(&self) -> [usize; 2] {
        [self.warp, self.link].map(|curve| curve.map_or(0, |curve| curve.beta.len()))
    }

    /// The score warp's basis around the score `z` and the link deviation's around `u(z)`.
    pub(crate) fn bases(&self, a: f64, z: f64) -> Result<[Vec<LocalPolynomial<TERMS>>; 2], String> {
        let basis = |curve: Option<&Curve<'_, TERMS>>, x: f64| {
            curve.map_or_else(|| Ok(Vec::new()), |curve| curve.basis(x))
        };
        Ok([basis(self.warp, z)?, basis(self.link, a + self.slope * z)?])
    }

    /// Both deviations' polynomials around the score `z`.
    #[inline]
    pub(crate) fn spans(&self, a: f64, z: f64) -> [LocalPolynomial<TERMS>; 2] {
        [(self.warp, z), (self.link, a + self.slope * z)]
            .map(|(curve, x)| curve.map_or(constant(0.0), |curve| *curve.at(x)))
    }

    /// `[η, η_a, η_b, η_aa, η_aaa]` at the score `z` on the polynomials `warp` and `link`.
    #[inline]
    fn on_spans(
        &self,
        a: f64,
        z: f64,
        warp: &LocalPolynomial<TERMS>,
        link: &LocalPolynomial<TERMS>,
    ) -> [f64; 5] {
        let u = a + self.slope * z;
        let [h] = warp.derivatives(z);
        let [w, slope, bend, twist] = link.derivatives(u);
        let chi = self.scale * (1.0 + slope);
        [
            self.scale * (u + self.slope * h + w),
            chi,
            z * chi + self.scale * h,
            self.scale * bend,
            self.scale * twist,
        ]
    }

    /// `[η, η_a, η_b]` at the score `z`.
    #[inline]
    pub(crate) fn at(&self, a: f64, z: f64) -> [f64; 3] {
        let [warp, link] = self.spans(a, z);
        let [eta, eta_a, eta_b, ..] = self.on_spans(a, z, &warp, &link);
        [eta, eta_a, eta_b]
    }

    /// `η`'s derivatives at the score `z` in the coefficients of the score warp, then of the link
    /// deviation, on the polynomials `bases` of their basis functions there.
    fn on_bases(
        &self,
        a: f64,
        z: f64,
        [warp, link]: &[Vec<LocalPolynomial<TERMS>>; 2],
    ) -> impl Iterator<Item = f64> {
        let (scale, slope) = (self.scale, self.slope);
        let u = a + slope * z;
        let warp = warp.iter().map(move |basis| scale * slope * basis.derivatives::<1>(z)[0]);
        warp.chain(link.iter().map(move |basis| scale * basis.derivatives::<1>(u)[0]))
    }

    /// `η`'s derivatives at the score `z` in the coefficients of the score warp, then of the link
    /// deviation.
    pub(crate) fn by_coefficients(&self, a: f64, z: f64) -> Result<Array1<f64>, String> {
        Ok(self.on_bases(a, z, &self.bases(a, z)?).collect())
    }

    /// `η` as a polynomial in `t`, `z = mean + sd·t`, on the polynomials `warp` and `link`.
    fn polynomial(
        &self,
        a: f64,
        [mean, sd]: [f64; 2],
        [warp, link]: &[LocalPolynomial<TERMS>; 2],
    ) -> [f64; TERMS] {
        let about = |polynomial: &LocalPolynomial<TERMS>, x: f64| {
            shifted_polynomial(polynomial.coefficients, x - polynomial.left)
        };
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

    /// The ends of the stretches of the score axis on which the index is one polynomial: the score
    /// warp's breakpoints, and where `u` meets one of the link deviation's.
    pub(super) fn edges(&self, a: f64) -> SmallVec<[f64; 32]> {
        let mut edges: SmallVec<[f64; 32]> =
            SmallVec::from_slice(&[f64::NEG_INFINITY, f64::INFINITY]);
        if let Some(warp) = self.warp {
            edges.extend_from_slice(warp.breakpoints);
        }
        if let Some(link) = self.link.filter(|_| self.slope != 0.0) {
            let crossings = link.breakpoints.iter().map(|knot| (knot - a) / self.slope);
            edges.extend(crossings.filter(|z| z.is_finite()));
        }
        edges.sort_by(f64::total_cmp);
        edges.dedup();
        edges
    }

    /// Visits the pieces of `E[Φ(sign·η(Z))]` at the intercept `a`, in the order of the score. A cell's
    /// nodes integrate `φ(z)·φ(η)` times a polynomial of degree `degree` at most. Returns the log of
    /// a bound on the mass that the cells' windows leave out.
    pub(crate) fn for_each_piece(
        &self,
        law: CalibrationLaw<'_>,
        a: f64,
        sign: f64,
        degree: usize,
        mut visit: impl FnMut(Piece<'_, TERMS>) -> Result<(), String>,
    ) -> Result<f64, String> {
        let (mean, sd) = match law {
            CalibrationLaw::Finite(grid) => {
                for (&z, &log_weight) in grid.nodes.iter().zip(grid.log_weights) {
                    let [warp, link] = self.spans(a, z);
                    visit(Piece { probe: z, warp, link, edge: None, nodes: &[(z, log_weight)] })?;
                }
                return Ok(f64::NEG_INFINITY);
            }
            CalibrationLaw::Gaussian { mean, sd } => (mean, sd),
        };
        if !(mean.is_finite() && sd.is_finite() && sd > 0.0) {
            return Err(format!("N({mean}, {sd}²) is not a Gaussian law"));
        }
        let mut nodes: SmallVec<[(f64, f64); 64]> = SmallVec::new();
        let mut log_dropped = f64::NEG_INFINITY;
        for cell in self.edges(a).windows(2) {
            let ends = [(cell[0] - mean) / sd, (cell[1] - mean) / sd];
            // Narrower than one unit in the last place of the standard axis.
            if ends[0] == ends[1] {
                continue;
            }
            let probe = interval_probe_point(cell[0], cell[1])?;
            let spans = self.spans(a, probe);
            let index = self.polynomial(a, [mean, sd], &spans).map(|c| sign * c);
            nodes.clear();
            let dropped = visit_polynomial_log_quadrature(ends, index, degree, |t, log_weight| {
                nodes.push((mean + sd * t, log_weight));
            })?;
            log_dropped = logaddexp(log_dropped, dropped);
            let [warp, link] = spans;
            let edge = cell[0].is_finite().then_some(cell[0]);
            visit(Piece { probe, warp, link, edge, nodes: &nodes })?;
        }
        Ok(log_dropped)
    }

    /// `[ln T, T_a/T, T_aa/T, T_aaa/T, T_b/T, r]` of `T = E[Φ(sign·η(Z))]` at the intercept `a`: the event's
    /// probability for `sign = 1` and its complement's for `sign = −1`. Every term is a positive
    /// probability, so nothing subtracts probabilities near one. `r` bounds the relative error of
    /// `T` as a sum: the rounding of the groups of nodes and of their sum, and the mass that the
    /// windows leave out.
    ///
    /// The terms are summed as they are, for one exponential each beside their weight's, and in the
    /// unit of the largest one only where `T` is near the smallest number.
    pub(crate) fn log_tail(
        &self,
        law: CalibrationLaw<'_>,
        a: f64,
        sign: f64,
    ) -> Result<[f64; 6], String> {
        let mut nodes = TailNodes::default();
        let log_dropped = self.for_each_piece(law, a, sign, Self::TAIL_DEGREE, |piece| {
            for &(z, log_weight) in piece.nodes {
                let on_spans = self.on_spans(a, z, &piece.warp, &piece.link);
                let slopes = probability_derivatives(on_spans).map(|by| sign * by);
                nodes.add(sign * on_spans[0], log_weight.exp(), slopes);
            }
            Ok(())
        })?;
        nodes.settle();
        let TailNodes { settled, mut sums, .. } = nodes;
        let mut log_unit = 0.0;
        if sums[0] < LINEAR_RESIDUAL_FLOOR {
            let mut total = ScaledSum::ZERO;
            self.for_each_piece(law, a, sign, Self::TAIL_DEGREE, |piece| {
                let mut own = ScaledSum::ZERO;
                for &(z, log_weight) in piece.nodes {
                    let on_spans = self.on_spans(a, z, &piece.warp, &piece.link);
                    let (log_probability, mills) =
                        signed_probit_logcdf_and_mills_ratio(sign * on_spans[0]);
                    let [by_a, by_aa, by_aaa, by_b] =
                        probability_derivatives(on_spans).map(|by| sign * mills * by);
                    own.add(ScaledSum {
                        log_unit: log_weight + log_probability,
                        sums: [1.0, by_a, by_aa, by_aaa, by_b],
                    });
                }
                total.add(own);
                Ok(())
            })?;
            ScaledSum { log_unit, sums } = total;
        }
        let [tail, slopes @ ..] = sums;
        let log_tail = log_unit + tail.ln();
        if log_tail.is_nan() {
            return Err(format!(
                "a flexible row's calibration is not a number at intercept {a:.6e} and slope {:.6e}",
                self.slope
            ));
        }
        let [by_a, by_aa, by_aaa, by_b] = slopes.map(|slope| slope / tail);
        let dropped = if log_dropped == f64::NEG_INFINITY {
            0.0
        } else {
            (log_dropped - log_tail).exp()
        };
        let rounded = f64::EPSILON * (settled + TOGETHER) as f64;
        Ok([log_tail, by_a, by_aa, by_aaa, by_b, rounded + dropped])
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
        self.for_each_piece(law, a, sign, Self::TAIL_DEGREE, |piece| {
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

    /// Where a search for the intercept at the marginal index `q` starts without a nearby root: the
    /// root under a standard normal score and without deviations, corrected along the index's
    /// tangent there, which is exact for deviations that are affine around it.
    pub(crate) fn cold_start(&self, q: f64) -> f64 {
        let rigid = q * (self.scale * self.slope).hypot(1.0) / self.scale;
        let [value, stretch, _] = self.at(rigid, 0.0);
        let start = rigid + (q * (stretch * self.slope).hypot(1.0) - value) / stretch;
        if stretch > 0.0 && start.is_finite() { start } else { rigid }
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
        let LogTailRoot { root, slope, .. } = solve_log_tail_root(
            start,
            survival_side,
            |a| {
                let [log_tail, by_a, by_aa, by_aaa, _, summed] = self.log_tail(law, a, sign)?;
                Ok(LogTailResidual {
                    value: log_tail - log_target,
                    derivatives: log_derivatives([by_a, by_aa, by_aaa]),
                    rounding: logarithms + summed,
                })
            },
            "a flexible row's intercept",
            || format!("q={q}, slope={}", self.slope),
        )?;
        if !(slope.is_finite() && slope * sign > 0.0) {
            return Err(format!(
                "a flexible row's calibration does not rise with its intercept: d ln T/da={slope:.3e} \
                 at intercept {root:.6e} (q={q:.6e}, slope={:.6e})",
                self.slope
            ));
        }
        Ok((root, slope))
    }

    /// `(ln P, ln(1 − P))` of `P = E[Φ(sign·η(U))]` at the intercept `a` under one arm's law of the
    /// moving-law certificate (gam#2926, gam#4028). On a Gaussian law both tails are summed, each from
    /// positive terms, and the larger is one less the smaller.
    pub(crate) fn log_probabilities(
        &self,
        law: &MovingLawRowLaw,
        a: f64,
        sign: f64,
    ) -> Result<(f64, f64), MovingLawError> {
        match *law {
            MovingLawRowLaw::Finite(ref law) => {
                log_grid_anchor_probabilities(law, |u| Ok(sign * self.at(a, u)[0]))
            }
            MovingLawRowLaw::Gaussian { mean, sd } => {
                let tail = |sign: f64| {
                    self.log_tail(CalibrationLaw::Gaussian { mean, sd }, a, sign)
                        .map(|[log_tail, ..]| log_tail)
                        .map_err(|reason| MovingLawError::AnchorProgram { reason })
                };
                let (own, other) = (tail(sign)?, tail(-sign)?);
                Ok(if own <= other {
                    (own, (-own.exp()).ln_1p())
                } else {
                    ((-other.exp()).ln_1p(), other)
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::moving_law_rule::tests::reference_gaussian_anchor;
    use super::*;
    use ndarray::{Array2, array};

    /// One basis function with these coefficients in `x − left` between `left` and `right`.
    fn one_span([left, right]: [f64; 2], coefficients: &[f64]) -> DeviationRuntime {
        let tables = coefficients.iter().map(|&c| Array2::from_elem((1, 1), c)).collect();
        DeviationRuntime::from_tables(vec![left, right], 0.0, tables).expect("a deviation")
    }

    /// The polynomial in `t` that fixes a cell's nodes is the index at the score `mean + sd·t`.
    fn check_the_index_polynomial<const TERMS: usize>() {
        let wave = |phase: f64| (0..TERMS).map(|k| 0.02 * (phase + k as f64).sin()).collect::<Vec<_>>();
        let warp = one_span([-3.0, 4.0], &wave(1.0));
        let link = one_span([-4.0, 3.0], &wave(2.5));
        let beta = array![1.0];
        let deviations =
            Deviations::<TERMS>::new(0.8, Some((&warp, &beta)), Some((&link, &beta))).expect("curves");
        let index = deviations.at_slope(-1.3);
        let (a, mean, sd) = (0.4, 0.2, 0.7);
        let polynomial = index.polynomial(a, [mean, sd], &index.spans(a, mean));
        for t in [-1.5, 0.0, 0.4, 2.0] {
            let value = polynomial.iter().rev().fold(0.0, |sum, &c| sum * t + c);
            let [eta, ..] = index.at(a, mean + sd * t);
            assert!((value - eta).abs() <= 1e-12 * (1.0 + eta.abs()), "t = {t}: {value} vs {eta}");
        }
    }

    #[test]
    fn the_index_polynomial_is_the_index_on_its_cell() {
        check_the_index_polynomial::<4>();
        check_the_index_polynomial::<6>();
    }

    /// gam#4028: the expectation over a Gaussian law is exact at steep slopes, whether the
    /// index is affine and only cut at the warp's breakpoints, or cubic between them.
    /// On `U ~ N(0.3, 0.8²)`, at the intercept that puts the affine `P` at `Φ(q)`, both
    /// `P` and `1 − P` match a composite Gauss–Legendre reference that shares nothing with
    /// the certified rule.
    #[test]
    fn a_gaussian_law_is_integrated_exactly_at_steep_slopes_4028() {
        let (mean, sd) = (0.3, 0.8);
        let law = MovingLawRowLaw::Gaussian { mean, sd };
        let [k1, k2] = [-0.4, 0.9];
        let k3 = 0.2;
        // `(u − k1)(u − k2)(u − k3)` between the breakpoints, zero at both and outside.
        let (second, third) = (k1 - k2, k1 - k3);
        let warp = one_span([k1, k2], &[0.0, second * third, second + third, 1.0]);
        for slope in [5.0, 10.0, 20.0] {
            for q in [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0] {
                let intercept = q * (slope * sd).hypot(1.0) - slope * mean;
                for gamma in [0.0, 0.6 * slope] {
                    let beta = array![gamma / slope];
                    let deviations =
                        Deviations::<4>::new(1.0, Some((&warp, &beta)), None).expect("a warp");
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
                    let (log_event, log_complement) = deviations
                        .at_slope(slope)
                        .log_probabilities(&law, intercept, 1.0)
                        .expect("probabilities");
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
