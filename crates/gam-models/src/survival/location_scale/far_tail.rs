//! The entry and the exit term of a row in the far tail, added (#2342).
//!
//! A row that entered after the origin has an entry term `−log S(u0)` and an exit term,
//! `log f(u1)` for an event and `log S(u1)` for a survivor. Where both indices read one
//! coefficient, its gradient and Hessian take the sum of the two terms' derivatives. The
//! normal law's hazard is `r(u) = u + ρ(u)` with a small Mills residual `ρ`, so far out the
//! terms are huge and opposite: at `u ~ 1e150` their sum rounds to zero, and the second
//! derivative of the entry term to exactly the one that the exit term takes away. Without
//! the parts that cancel,
//!
//! ```text
//!   event       r(u0) − u1    = ρ(u0) − (u1 − u0)            r′(u0) − 1      = ρ′(u0)
//!   survivor    r(u0) − r(u1) = ρ(u0) − ρ(u1) − (u1 − u0)    r′(u0) − r′(u1) = ρ′(u0) − ρ′(u1)
//! ```
//!
//! where everything left is moderate. The logistic and the uniform law have bounded hazards
//! and lose nothing. The extreme-value law's `e^u` cancels in the same way, which isn't
//! repaired here.

use super::*;

/// Entry index above which the series of the Mills residual replaces the plain sum. The sum
/// is accurate up to here, and the series' first omitted term is below rounding from here
/// on. The entry index decides alone: the exit index is never below it, and a moderate
/// entry term can't cancel a huge exit term.
const FAR_TAIL_ENTRY: f64 = 1.0e3;

/// `ρ(u) = r(u) − u` and `ρ′(u)` for large `u`.
///
/// From `S(u) = φ(u)/u·C(u)` with `C(u) = 1 − u⁻² + 3u⁻⁴ − 15u⁻⁶ + 105u⁻⁸ − …`,
/// `ρ = 1/u − C′/C = u⁻¹ − 2u⁻³ + 10u⁻⁵ − 74u⁻⁷ + …`.
fn mills_residual(u: f64) -> [f64; 2] {
    let inv = u.recip();
    let p = inv * inv;
    [
        inv * (1.0 + p * (-2.0 + p * (10.0 + p * (-74.0)))),
        p * (-1.0 + p * (6.0 + p * (-50.0 + p * 518.0))),
    ]
}

/// The first and the second derivative of the row's two terms, added, for an event
/// indicator `d` and `apart = u1 − u0`.
fn index_sums(u0: f64, u1: f64, apart: f64, d: f64) -> [f64; 2] {
    let ([rho0, slope0], [rho1, slope1]) = (mills_residual(u0), mills_residual(u1));
    let survived = 1.0 - d;
    [
        d * (rho0 - apart) + survived * ((rho0 - rho1) - apart),
        d * slope0 + survived * (slope0 - slope1),
    ]
}

impl SurvivalLocationScaleFamily {
    /// The first and the second derivative of the row's log-likelihood in its entry and its
    /// exit index, added, for a row in the far tail; `None` for every other row, whose
    /// derivatives can be added as they are.
    ///
    /// The distance of the indices comes from their channels: at `u ~ 1e150` the
    /// difference of the indices themselves is zero.
    pub(crate) fn far_tail_index_sums(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        row: usize,
    ) -> Option<[f64; 2]> {
        let u0 = dynamic.hs_entry[row] + dynamic.q_entry[row];
        let far = matches!(self.inverse_link, InverseLink::Standard(StandardLink::Probit))
            && self.w[row] > 0.0
            && self.entry_active[row]
            && u0.is_finite()
            && u0 > FAR_TAIL_ENTRY;
        far.then(|| {
            let u1 = dynamic.hs_exit[row] + dynamic.q_exit[row];
            let apart = (dynamic.hs_exit[row] - dynamic.hs_entry[row])
                + (dynamic.q_exit[row] - dynamic.q_entry[row]);
            index_sums(u0, u1, apart, self.y[row]).map(|sum| self.w[row] * sum)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sums of the two terms' own derivatives.
    fn plain_sums(u0: f64, u1: f64, d: f64) -> [f64; 2] {
        let probit = InverseLink::Standard(StandardLink::Probit);
        let jet = |log: LinkLog, u: f64| log.jet(&probit, u).expect("a normal log jet");
        let (entry, survival, density) =
            (jet(LinkLog::Survival, u0), jet(LinkLog::Survival, u1), jet(LinkLog::Density, u1));
        [1, 2].map(|k| d * density[k] + (1.0 - d) * survival[k] - entry[k])
    }

    fn assert_close(actual: f64, expected: f64, band: f64, what: &str) {
        assert!((actual - expected).abs() <= band, "{what}: {actual:e} against {expected:e}");
    }

    #[test]
    fn the_series_continues_the_plain_sums() {
        for d in [0.0, 1.0, 0.37] {
            for apart in [0.0, 1.0e-3, 0.48] {
                let u0 = 1.1 * FAR_TAIL_ENTRY;
                let (series, plain) =
                    (index_sums(u0, u0 + apart, apart, d), plain_sums(u0, u0 + apart, d));
                // The plain first sum rounds at the size of the index, the second at one.
                assert_close(series[0], plain[0], 8.0 * f64::EPSILON * u0, "first");
                assert_close(series[1], plain[1], 8.0 * f64::EPSILON, "second");
            }
        }
    }

    #[test]
    fn the_sums_survive_where_the_plain_ones_vanish_2342() {
        for u0 in [1.0e4_f64, 1.0e8, 1.0e50, 1.0e150, 3.66e150] {
            let correction = 10.0 / (u0 * u0) + 4.0 * f64::EPSILON;
            let [first, second] = index_sums(u0, u0, 0.0, 1.0);
            assert_close(first, 1.0 / u0, correction / u0, "ρ");
            assert_close(second, -1.0 / (u0 * u0), correction / (u0 * u0), "ρ′");
            for apart in [1.0e-3, 0.48] {
                let [event, _] = index_sums(u0, u0 + apart, apart, 1.0);
                let [survivor, _] = index_sums(u0, u0 + apart, apart, 0.0);
                assert_close(event, -apart, 2.0 / u0, "event");
                assert_close(survivor, -apart, 2.0 * apart * correction, "survivor");
            }
        }
        let (u0, apart) = (3.6e150, 0.08);
        assert_eq!(plain_sums(u0, u0 + apart, 1.0), [0.0; 2]);
        assert_close(index_sums(u0, u0 + apart, apart, 1.0)[0], -apart, 1.0e-15, "event");
    }
}
