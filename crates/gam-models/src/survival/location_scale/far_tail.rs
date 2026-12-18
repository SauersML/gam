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
//! where everything left is moderate. A coefficient channel `c` that both indices read then has
//!
//! ```text
//!   gradient   S₁·∂u1 + E₁·∂(u0 − u1)
//!   Hessian    S₂·∂u1·∂u1 + E₂·(∂(u0 − u1)·∂u0 + ∂u1·∂(u0 − u1)) + S₁·∂²u1 + E₁·∂²(u0 − u1)
//! ```
//!
//! with `S` the sums above and `E` the derivatives of the entry term. Those are huge, and stand
//! by the distance of the two indices' derivatives, which is taken part by part: a huge location
//! that both ends share leaves it, and what is left is a large term of the row and no
//! cancelling pair. Third and higher derivatives take the plain sums.
//!
//! The logistic and the uniform law have bounded hazards and lose nothing. The extreme-value
//! law's `e^u` cancels in the same way, which isn't repaired here.

use super::channel_rows::Tied;
use super::wiggle_row::Bend;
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

/// The first and the second derivative of a row's log-likelihood in its entry and its exit
/// index, added, for a row in the far tail with the event indicator `d` and an entry term;
/// `None` for every other row, whose derivatives can be added as they are.
///
/// The distance of the indices comes from their parts: at `u ~ 1e150` the difference of the
/// indices themselves is zero.
pub(super) fn index_sums_at(
    link: &InverseLink,
    state: &SurvivalPredictorState,
    d: f64,
) -> Option<[f64; 2]> {
    let (u0, u1) = (state.h0 + state.q0, state.h1 + state.q1);
    let far = matches!(link, InverseLink::Standard(StandardLink::Probit))
        && u0.is_finite()
        && u0 > FAR_TAIL_ENTRY;
    far.then(|| index_sums(u0, u1, (state.h1 - state.h0) + (state.q1 - state.q0), d))
}

/// The two sums of [`index_sums_at`] for `apart = u1 − u0`.
fn index_sums(u0: f64, u1: f64, apart: f64, d: f64) -> [f64; 2] {
    let ([rho0, slope0], [rho1, slope1]) = (mills_residual(u0), mills_residual(u1));
    let survived = 1.0 - d;
    [
        d * (rho0 - apart) + survived * ((rho0 - rho1) - apart),
        d * slope0 + survived * (slope0 - slope1),
    ]
}

/// The first and the second derivatives of a part of an index, in the location and in log σ.
#[derive(Clone, Copy)]
struct Moves {
    first: [f64; 2],
    second: [[f64; 2]; 2],
}

impl Moves {
    fn with(self, other: Self, by: fn(f64, f64) -> f64) -> Self {
        Self {
            first: std::array::from_fn(|i| by(self.first[i], other.first[i])),
            second: std::array::from_fn(|i| {
                std::array::from_fn(|j| by(self.second[i][j], other.second[i][j]))
            }),
        }
    }
}

/// How the index at one end of a row's interval moves: through the location, which a wiggle
/// may bend, and through the scale of the time transform.
pub(super) struct End {
    location: Moves,
    time: Moves,
}

impl End {
    /// The entry and the exit of the row with these primaries, the time transform bent and
    /// the location's index to be bent by `link`.
    pub(super) fn both(primary: &[f64; SLS_ROW_K], link: &Bend) -> [Self; 2] {
        let [h0, h1, _, eta_t1, eta_t0, _, eta_ls1, eta_ls0, _] = *primary;
        let end = |h: f64, eta_t: f64, eta_ls: f64, slope: f64, curve: f64| {
            let inv_sigma = (-eta_ls).exp();
            let (q, scaled) = (-eta_t * inv_sigma, h * inv_sigma);
            let step = [-inv_sigma, -q];
            let turn = [[0.0, inv_sigma], [inv_sigma, q]];
            Self {
                location: Moves {
                    first: step.map(|step| slope * step),
                    second: std::array::from_fn(|i| {
                        std::array::from_fn(|j| curve * step[i] * step[j] + slope * turn[i][j])
                    }),
                },
                time: Moves { first: [0.0, -scaled], second: [[0.0, 0.0], [0.0, scaled]] },
            }
        };
        [
            end(h0, eta_t0, eta_ls0, link.entry[0], link.entry[1]),
            end(h1, eta_t1, eta_ls1, link.exit[0], link.exit[1]),
        ]
    }

    fn whole(&self) -> Moves {
        self.location.with(self.time, |location, time| location + time)
    }
}

/// The gradient and the Hessian of a row, which `at` adds up for the row's parts: as they are,
/// or for a row in the far tail with the entries of its tied channels taken as above.
pub(super) fn added<const K: usize>(
    kernel: &SurvivalExactRowKernel,
    tied: Tied,
    ends: impl FnOnce() -> [End; 2],
    at: impl Fn(&SurvivalExactRowKernel) -> ([f64; K], [[f64; K]; K]),
) -> ([f64; K], [[f64; K]; K]) {
    let (mut gradient, mut hessian) = at(kernel);
    let Some([sum_first, sum_second]) = kernel.far_tail else {
        return (gradient, hessian);
    };
    let (rate_gradient, rate_hessian) =
        at(&SurvivalExactRowKernel { u0: [0.0; 6], u1: [0.0; 6], ..*kernel });
    let [_, entry_first, entry_second, ..] = kernel.u0;
    let [entry, exit] = ends();
    let apart = entry
        .location
        .with(exit.location, |entry, exit| entry - exit)
        .with(entry.time.with(exit.time, |entry, exit| entry - exit), |location, time| {
            location + time
        });
    let (entry, exit) = (entry.whole(), exit.whole());
    let channels = tied.shared();
    let shared = |block: usize| channels[block].map(|channel| (block, channel));
    for (i, c) in [0, 1].into_iter().filter_map(shared) {
        gradient[c] =
            rate_gradient[c] + sum_first * exit.first[i] + entry_first * apart.first[i];
        for (j, d) in (i..2).filter_map(shared) {
            let entry_only = apart.first[i] * entry.first[j] + exit.first[i] * apart.first[j];
            let entries = rate_hessian[c][d]
                + sum_second * exit.first[i] * exit.first[j]
                + sum_first * exit.second[i][j]
                + entry_second * entry_only
                + entry_first * apart.second[i][j];
            hessian[c][d] = entries;
            hessian[d][c] = entries;
        }
    }
    (gradient, hessian)
}

#[cfg(test)]
mod tests {
    use super::super::wiggle_row::LOCATION;
    use super::*;
    use crate::gamlss::channel_rows::ChannelRow;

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

    /// Where the sums begin, a row's gradient and Hessian are still the plain ones: for an
    /// event and a survivor, with either block tied or both, and with and without wiggles.
    #[test]
    fn a_row_is_continuous_where_the_far_tail_begins() {
        let probit = InverseLink::Standard(StandardLink::Probit);
        let u0 = 1.1 * FAR_TAIL_ENTRY;
        let primary = [u0, u0 + 0.4, 1.3, 0.6, 0.4, 0.25, 0.02, 0.01, -1.0e-4];
        let [h0, h1, rate, t1, t0, t_rate, ls1, ls0, ls_rate] = primary;
        let state = survival_predictor_state(
            h0 * (-ls0).exp(),
            h1 * (-ls1).exp(),
            rate - h1 * ls_rate,
            -t0 * (-ls0).exp(),
            -t1 * (-ls1).exp(),
            t1 * ls_rate - t_rate,
            -ls1,
            true,
        );
        let time = Bend { exit: [1.1, 0.2, -0.1, 0.05, 0.3], entry: [0.9, -0.2, 0.1, 0.4] };
        let link = Bend { exit: [0.8, 0.3, 0.1, -0.2, 0.1], entry: [1.2, -0.1, 0.2, 0.3] };
        for (d, invariant) in [0.0, 1.0]
            .into_iter()
            .flat_map(|d| [[true, true], [true, false], [false, true]].map(|tied| (d, tied)))
        {
            let kernel = SurvivalLocationScaleFamily::exact_row_kernel_from_parts(
                &probit, 1.0e-6, 1.3, d, 0, state,
            )
            .expect("a row at a finite state")
            .expect("a row with a weight");
            assert!(kernel.far_tail.is_some(), "the row must be in the far tail");
            let summed = SurvivalExactRowKernel { far_tail: None, ..kernel };

            let tied = Tied::new(3, invariant);
            let at = |kernel: &SurvivalExactRowKernel| {
                let (_, gradient, hessian) = sls_row_vgh_generated(&primary, kernel);
                (tied.gather(gradient), tied.gather_both(hessian))
            };
            let [far, plain] = [kernel, summed]
                .map(|kernel| added(&kernel, tied, || End::both(&primary, &Bend::NONE), at));
            assert_same_row(far, plain, tied, u0, "without a wiggle");

            let tied = Tied::new(LOCATION, invariant);
            let [far, plain] = [kernel, summed].map(|kernel| {
                let likelihood = Some((primary, kernel));
                SurvivalLsWiggleRow { likelihood, time, link, tied }.gradient_hessian()
            });
            assert_same_row(far, plain, tied, u0, "with wiggles");
        }
    }

    /// An index near `u0` moves by about one with the location and by about `u0` with log σ,
    /// and the parts of the row have the slope `u0` and the curvature one.
    fn assert_same_row<const K: usize>(
        far: ([f64; K], [[f64; K]; K]),
        plain: ([f64; K], [[f64; K]; K]),
        tied: Tied,
        u0: f64,
        what: &str,
    ) {
        let [location, log_sigma] = tied.shared();
        let moves = |c: usize| match Some(c) {
            channel if channel == location => 1.0,
            channel if channel == log_sigma => u0,
            _ => 0.0,
        };
        let rounding = 256.0 * f64::EPSILON * u0;
        for c in 0..K {
            let at = format!("{what}, gradient {c}");
            assert_close(far.0[c], plain.0[c], rounding * moves(c), &at);
            for d in 0..K {
                let shared = if moves(c) * moves(d) == 0.0 { 0.0 } else { moves(c).max(moves(d)) };
                let at = format!("{what}, Hessian ({c}, {d})");
                assert_close(far.1[c][d], plain.1[c][d], rounding * shared, &at);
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
