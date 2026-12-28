//! The bases and the kernels that carry a density from one node's grid to the next.

use super::*;
use crate::chain::{
    AtomTransition, BackwardKernel, FactorMark, ForwardKernel, Grid, LogFactor, SourceGivenTarget, SplitDensity,
    axis_order, covariance_factor, observed_factor, product, transposed,
};
use crate::family::Directional;
use crate::scalar::exp;
use gam_math::jet_scalar::JetField;

/// `Σ_i basis_i f(node_i)` for the first `order` entries of a basis table.
fn read(gh: &GaussHermite, basis: &[f64], f: impl Fn(f64) -> f64) -> f64 {
    basis.iter().zip(&gh.nodes).map(|(b, &node)| b * f(node)).sum()
}

/// Every target of a kernel with its row of the conditional-expectation operator.
fn transfers(kernel: &ForwardKernel<'_, f64>) -> Vec<(usize, Vec<f64>)> {
    kernel
        .rows()
        .flat_map(|rows| {
            let (values, batch) = (rows.transfer(), rows.targets.len());
            let row = |at: usize| values[at..].iter().step_by(batch).copied().collect();
            rows.targets.clone().enumerate().map(|(at, target)| (target, row(at))).collect::<Vec<_>>()
        })
        .collect()
}

/// #2964: past an event with a large loading the filtered log density is a Gaussian plus the
/// node term `y η − Δ e^{η}`, whose compensator is a wall falling by millions across the hull.
/// Interpolated through the nodes it oscillates by as much, and `exp` of the overshoot is a
/// predicted density far above anything a Markov transition can produce. Carried as the explicit
/// factor it is, the prediction stays under the transition's ceiling
/// `p̂(z') = ∫ N(z'; φz, q) α(z) dz ≤ sup α / φ` at every target point, and what error remains is
/// the inner rule's quadrature of the wall, which shrinks as the order rises.
#[test]
fn a_forward_step_interpolates_no_node_factor_2964() {
    let (base, loading, exposure, count) = (0.2, 2.0, 0.3_f64, 1.0);
    let transition = AtomTransition::new(&0.4_f64);
    let (phi, q) = (transition.phi, transition.innovation);
    let unnormalised = |z: f64| {
        let eta: f64 = base + loading * z;
        gaussian(z, 0.0, 1.0) * (count * eta - exposure * eta.exp()).exp()
    };
    let over = |f: &dyn Fn(f64) -> f64| integral(12.0, 2e-3, |z| f(z) * unnormalised(z));
    let mass = over(&|_| 1.0);
    let mean = over(&|z| z) / mass;
    let variance = over(&|z| (z - mean).powi(2)) / mass;
    let highest = (-6000..=6000).map(|i| unnormalised(2e-3 * f64::from(i))).fold(0.0, f64::max);
    let ceiling = (highest / (mass * phi)).ln();
    let mut previous_error = f64::INFINITY;
    for order in [9, 15, 21] {
        let gh = GaussHermite::new(order).expect("rule");
        let from = Arc::new(Grid::standard(&gh, vec![0], &0.0));
        let to = from.at(&gh, vec![phi * mean], &[phi * phi * variance + q]);
        let mark = FactorMark { count, log_exposure: Some(exposure.ln()), base, loadings: vec![loading] };
        let density = SplitDensity {
            grid: Arc::clone(&from),
            envelope: from.envelope(),
            smooth: (0..from.size()).map(|i| (gaussian(*from.coordinate(i, 0), 0.0, 1.0) / mass).ln()).collect(),
            factor: LogFactor { marks: vec![mark], constant: 0.0 },
        };
        let predicted = ForwardKernel::new(&gh, &density, &to, std::slice::from_ref(&transition)).log_predicted();
        let mut error = 0.0_f64;
        for (j, log_p) in predicted.into_iter().enumerate() {
            let z = *to.coordinate(j, 0);
            assert!(log_p.is_finite() && log_p <= ceiling, "order {order} at {z}: {log_p} above the ceiling {ceiling}");
            let exact = over(&|from| gaussian(z, phi * from, q)) / mass;
            error = error.max((log_p - exact.ln()).abs());
        }
        assert!(error < previous_error, "order {order}: the worst log error {error} did not shrink from {previous_error}");
        previous_error = error;
    }
}

/// A Gaussian of a centre and width unrelated to either grid has a quadratic log density, which
/// the interpolant of degree 14 carries exactly, and the inner rule's remainder is below 1e-20.
/// So the prediction and the source's mean given each target are those of the normal law.
#[test]
fn the_forward_kernel_is_exact_on_a_gaussian() {
    let gh = GaussHermite::new(15).expect("rule");
    let from = Arc::new(Grid::new(&gh, vec![0.1], vec![0.9], vec![0], &0.0));
    let to = Grid::new(&gh, vec![0.4], vec![0.5], vec![0], &0.0);
    let transition = AtomTransition::new(&0.35_f64);
    let (phi, q) = (transition.phi, transition.innovation);
    let (mean, variance) = (0.3, 0.49);
    let next = phi * phi * variance + q;
    let log_alpha: Vec<f64> = (0..from.size()).map(|i| gaussian(*from.coordinate(i, 0), mean, variance).ln()).collect();
    let density = SplitDensity::whole(&from, &log_alpha);
    let kernel = ForwardKernel::new(&gh, &density, &to, std::slice::from_ref(&transition));
    let predicted = kernel.log_predicted();
    for (j, transfer) in transfers(&kernel) {
        let z = *to.coordinate(j, 0);
        assert_near(format_args!("log density at {z}"), predicted[j], gaussian(z, phi * mean, next).ln(), 1e-8);
        let carried: f64 = transfer.iter().enumerate().map(|(i, t)| t * from.coordinate(i, 0)).sum();
        let exact = mean + phi * variance * (z - phi * mean) / next;
        assert_near(format_args!("mean given {z}"), carried, exact, 1e-8);
    }
}

/// The same for two correlated atoms, one of which does not move.
#[test]
fn the_forward_kernel_is_exact_on_a_correlated_gaussian_with_a_static_atom() {
    let gh = GaussHermite::new(21).expect("rule");
    let transitions = [AtomTransition::new(&0.35_f64), AtomTransition::new(&0.0)];
    let from = Arc::new(
        Grid::standard(&gh, axis_order(&[0.35, 0.0]), &0.0).at(&gh, vec![0.1, -0.1], &[0.55, -0.15, -0.15, 0.45]),
    );
    assert_eq!(from.atoms, [1, 0], "the static atom's axis comes first");
    let (mean, cov) = ([0.3, -0.2], [0.5, -0.2, -0.2, 0.4]);
    let (phi, q) = (transitions[0].phi, transitions[0].innovation);
    let next_mean = [phi * mean[0], mean[1]];
    let next = [phi * phi * cov[0] + q, phi * cov[1], phi * cov[2], cov[3]];
    let to = from.at(&gh, next_mean.to_vec(), &next);
    // `v⁻¹ (z − m)` and `ln N(z; m, v)`.
    let solve = |z: [f64; 2], m: [f64; 2], v: [f64; 4]| {
        let (det, d) = (v[0] * v[3] - v[1] * v[2], [z[0] - m[0], z[1] - m[1]]);
        [(v[3] * d[0] - v[1] * d[1]) / det, (v[0] * d[1] - v[2] * d[0]) / det]
    };
    let log_normal = |z: [f64; 2], m: [f64; 2], v: [f64; 4]| {
        let s = solve(z, m, v);
        let square = s[0] * (z[0] - m[0]) + s[1] * (z[1] - m[1]);
        -0.5 * square - 0.5 * (v[0] * v[3] - v[1] * v[2]).ln() - (2.0 * PI).ln()
    };
    let point = |grid: &Grid<f64>, i: usize| [*grid.coordinate(i, 0), *grid.coordinate(i, 1)];
    let log_alpha: Vec<f64> = (0..from.size()).map(|i| log_normal(point(&from, i), mean, cov)).collect();
    let density = SplitDensity::whole(&from, &log_alpha);
    let kernel = ForwardKernel::new(&gh, &density, &to, &transitions);
    let predicted = kernel.log_predicted();
    for (j, transfer) in transfers(&kernel) {
        let target = point(&to, j);
        assert_near(format_args!("log density at {target:?}"), predicted[j], log_normal(target, next_mean, next), 1e-8);
        let s = solve(target, next_mean, next);
        for k in 0..2 {
            let exact = mean[k] + cov[2 * k] * phi * s[0] + cov[2 * k + 1] * s[1];
            let carried: f64 = transfer.iter().enumerate().map(|(i, t)| t * from.coordinate(i, k)).sum();
            assert_near(format_args!("atom {k} given {target:?}"), carried, exact, 1e-8);
        }
    }
}

/// The backward interpolation reproduces a constant at every inner point, and a straight line
/// wherever the inner point lies inside the hull.
#[test]
fn the_backward_kernel_carries_constants_and_straight_lines_exactly() {
    let gh = GaussHermite::new(15).expect("rule");
    let from = Grid::new(&gh, vec![0.1], vec![0.9], vec![0], &0.0);
    let to = Grid::new(&gh, vec![0.4], vec![0.5], vec![0], &0.0);
    let transitions = [AtomTransition::new(&0.35_f64)];
    let (phi, q) = (transitions[0].phi, transitions[0].innovation);
    let backward = BackwardKernel::new(&gh, &to, &transitions, None);
    let (inner, _) = gh.normal_rule(q.sqrt() / to.factor[0]);
    let zero = backward.around(&LogFactor::zero(&0.0));
    let carried = |start: &[f64], values: &[f64]| -> Vec<f64> {
        let starts = [start.to_vec()];
        let weights = backward.terms(&starts, &zero, &vec![0.0; to.size()]);
        backward.terms(&starts, &zero, values).iter().zip(weights).map(|(term, weight)| term - weight).collect()
    };
    let line = |z: f64| 0.5 + 0.3 * z;
    let ones = vec![1.0; to.size()];
    let on_line: Vec<f64> = (0..to.size()).map(|j| line(*to.coordinate(j, 0))).collect();
    let hull = gh.nodes[gh.order - 1] * SQRT_2 * to.factor[0];
    for i in 0..from.size() {
        let start = from.state(i);
        let (constant, linear) = (carried(&start, &ones), carried(&start, &on_line));
        assert_eq!((constant.len(), linear.len()), (inner.len(), inner.len()));
        for (l, &x) in inner.iter().enumerate() {
            assert_near(format_args!("a constant at ({i}, {l})"), constant[l], 1.0, 1e-9);
            let at = phi * start[0] + (2.0 * q).sqrt() * x;
            if (at - to.centre[0]).abs() < hull {
                assert_near(format_args!("a line at ({i}, {l})"), linear[l], line(at), 1e-9);
            }
        }
    }
}

/// `M` and `R = Mᵀ Aᵀ` for three atoms whose rows differ by a million, in every order: `M` is lower
/// triangular, `Mᵀ M + R Rᵀ = Mᵀ (I + AᵀA) M = I`, and `R` is what the two make it. All of it holds
/// along a direction that moves each row by its own amount.
#[test]
fn the_factor_of_three_unequal_rows_is_exact_with_its_slope_4636() {
    let shape = [0.9, 0.0, 0.0, -0.4, 0.7, 0.0, 0.3, 0.5, 0.8];
    for scales in [[1e6, 30.0, 1.0], [1e6, 1.0, 30.0], [30.0, 1e6, 1.0], [1.0, 1e6, 30.0], [30.0, 1.0, 1e6], [1.0, 30.0, 1e6]] {
        let a: Vec<OneSeed> = (0..9)
            .map(|at| shape[at] * scales[at / 3])
            .enumerate()
            .map(|(at, entry)| Rows::seed(entry, [entry * [0.6, -1.1, 0.4][at / 3]]))
            .collect();
        let (factor, reach) = observed_factor(&a, 3);
        let (own, seen) = (product(&transposed(&factor, 3), &factor, 3), product(&reach, &transposed(&reach, 3), 3));
        let formed = product(&transposed(&factor, 3), &transposed(&a, 3), 3);
        for at in 0..9 {
            let (row, column) = (at / 3, at % 3);
            let what = format!("rows of {scales:?}, row {row}, column {column}");
            assert!(column <= row || factor[at].value() == 0.0, "{what}: {} above the diagonal", factor[at].value());
            let one = f64::from(row == column);
            assert_near(format_args!("{what}: value"), own[at].value() + seen[at].value(), one, 1e-14);
            assert_near(format_args!("{what}: slope"), own[at].rows[0] + seen[at].rows[0], 0.0, 1e-14);
            assert_near(format_args!("{what}: reach"), reach[at].value(), formed[at].value(), 1e-9);
            assert_near(format_args!("{what}: its slope"), reach[at].rows[0], formed[at].rows[0], 1e-9);
        }
    }
}

/// The law of the state before a gap given the one after it, `N(C Φ Q⁻¹ z', C)` with
/// `C = (V⁻¹ + Φ Q⁻¹ Φ)⁻¹`, against the inverses written out for two atoms, where nothing
/// cancels. A slow atom's `q` is far below a fast one's, and must cost the fast one no digits
/// whichever of them the axes take first (gam#4636).
#[test]
fn a_slow_atom_beside_a_fast_one_costs_the_gap_no_digits_4636() {
    let inverse = |m: &[f64]| {
        let determinant = m[0] * m[3] - m[1] * m[2];
        [m[3], -m[1], -m[2], m[0]].map(|entry| entry / determinant)
    };
    let covariance = [0.7, -0.2, -0.2, 0.9];
    for slow in [1e-4, 1e-8, 1e-12, 1e-15] {
        for kappas in [[1e-3, slow], [slow, 1e-3]] {
            let transitions = kappas.map(|kappa| AtomTransition::new(&kappa));
            let seen = [0, 1].map(|k| transitions[k].phi / transitions[k].innovation);
            let mut precision = inverse(&covariance);
            precision[0] += transitions[0].phi * seen[0];
            precision[3] += transitions[1].phi * seen[1];
            let conditional = inverse(&precision);
            for order in [[0, 1], [1, 0]] {
                let factor = covariance_factor(&covariance, &order);
                let given = SourceGivenTarget::new(&factor, &order, &transitions);
                let whitened = product(&inverse(&factor), &conditional, 2);
                let exact = product(&whitened, &transposed(&inverse(&factor), 2), 2);
                let spread = product(&given.factor, &transposed(&given.factor, 2), 2);
                for at in 0..4 {
                    let (row, column) = (at / 2, at % 2);
                    let what = format!("κ = {kappas:?}, axes {order:?}, row {row}, column {column}");
                    let unit = (exact[3 * row] * exact[3 * column]).sqrt();
                    assert_near(format_args!("{what}: covariance"), spread[at] / unit, exact[at] / unit, 1e-12);
                    assert_near(format_args!("{what}: gain"), given.gain[at], whitened[at] * seen[column], 1e-12);
                }
            }
        }
    }
}

/// `e^{−κ}` keeps its value and slope where it is tiny, and at a rate that overflowed it is zero
/// with no slope, never `∞ · 0`.
#[test]
fn a_transition_at_an_extreme_rate_keeps_its_value_and_slope() {
    for k in [40.0_f64, 100.0, 700.0] {
        let phi = AtomTransition::new(&OneSeed::seeded(k, 1.0, 0.0)).phi;
        assert_eq!((phi.base, phi.eps()), ((-k).exp(), -(-k).exp()));
    }
    let kappa = exp(&OneSeed::seeded(800.0, 1.0, 0.0)).scale(0.7);
    let transition = AtomTransition::new(&kappa);
    assert_eq!((transition.phi.base, transition.phi.eps()), (0.0, 0.0));
    assert_eq!((transition.innovation.base, transition.innovation.eps()), (1.0, 0.0));
}

/// A point on a node, or within rounding of one, carries the same slope as a point a hair away,
/// where nothing is singular. Powers below the order are reproduced.
#[test]
fn the_lagrange_basis_keeps_its_slope_within_rounding_of_a_node() {
    let gh = GaussHermite::new(9).expect("rule");
    let step = 1e-6;
    for (hit, &x) in gh.nodes.iter().enumerate() {
        let (plus, minus) = (gh.lagrange_basis(&[x + step], 0), gh.lagrange_basis(&[x - step], 0));
        for offset in [0.0, 1e-17, -1e-17, 1e-13] {
            let on = gh.lagrange_basis(&[x + offset], 1);
            for i in 0..gh.order {
                let slope = (plus[i] - minus[i]) / (2.0 * step);
                let value = f64::from(i == hit) + slope * offset;
                assert_near(format_args!("basis {i} at node {hit} + {offset}"), on[i], value, 1e-12 + 1e-6 * offset.abs());
                let gap = apart(on[gh.order + i], slope);
                assert!(gap < 1e-6, "slope of basis {i} at node {hit} + {offset}: {gap:e} from {slope}");
            }
        }
    }
    let x: f64 = 0.371;
    for power in 0..gh.order as i32 {
        let reproduced = read(&gh, &gh.lagrange_basis(&[x], 0), |node| node.powi(power));
        assert_near(format_args!("x^{power}"), reproduced, x.powi(power), 2e-11);
    }
}

/// The forward basis keeps value, slope and curvature where it leaves the hull and where the end
/// quadratic has taken over, one node gap further out, and it carries every quadratic exactly on
/// the whole way. Coefficient `k` of a twice differentiable basis moves across a join by no more
/// than `k + 1` times the next coefficient on either side times the distance to it, plus its
/// rounding.
#[test]
fn the_forward_basis_joins_its_end_quadratic_smoothly_4594() {
    for order in [3, 5, 9, 21] {
        let gh = GaussHermite::new(order).expect("rule");
        let (edge, inner) = (gh.nodes[order - 1], gh.nodes[order - 2]);
        for side in [-1.0, 1.0] {
            for join in [edge, 2.0 * edge - inner] {
                let near = 1e-7;
                let [below, above] = [join - near, join + near].map(|x| gh.forward_basis(&[side * x], 3));
                for at in 0..3 * order {
                    let (k, i, next) = (at / order, at % order, at + order);
                    let size = (0..4).map(|k| below[k * order + i].abs()).fold(1.0, f64::max);
                    let bar = 1.01 * near * (k + 1) as f64 * (below[next].abs() + above[next].abs())
                        + 8.0 * f64::EPSILON * size;
                    let what = format!("order {order}, side {side}, join {join}, coefficient {k} of node {i}");
                    assert_near(what, below[at], above[at], bar);
                }
            }
            for share in [0.0, 0.3, 0.7, 1.0, 1.4] {
                let x = side * (edge + share * (edge - inner));
                let quadratic = |x: f64| 1.0 - 2.0 * x + 0.5 * x * x;
                let gap = apart(read(&gh, &gh.forward_basis(&[x], 0), quadratic), quadratic(x));
                assert!(gap < 1e-8, "order {order} at {x}: {gap:e} from the quadratic");
            }
        }
    }
}

/// The not-a-knot cubic spline through the nodes carries straight lines everywhere and cubics on
/// the hull, its Taylor table is that of the same piecewise cubic, and its operator norm
/// `max_x Σ_j |S_j(x)|` stays small, so it overshoots by no more than that. The norm of the
/// polynomial through the same nodes grows exponentially with the order.
#[test]
fn the_spline_basis_reproduces_cubics_with_a_small_norm() {
    let gh = GaussHermite::new(21).expect("rule");
    let g = gh.order;
    for x in [-9.0, -5.0, -1.3, 0.0, 0.27, 2.9, 5.6, 8.0] {
        let basis = gh.spline_basis(&[x], 0);
        assert_near(format_args!("a constant at {x}"), basis.iter().sum(), 1.0, 1e-12);
        assert_near(format_args!("a line at {x}"), read(&gh, &basis, |x| 0.4 - 0.7 * x), 0.4 - 0.7 * x, 1e-12);
    }
    for (j, &node) in gh.nodes.iter().enumerate() {
        for (i, value) in gh.spline_basis(&[node], 0).into_iter().enumerate() {
            assert_near(format_args!("spline {i} at node {j}"), value, f64::from(i == j), 1e-12);
        }
    }
    let cubic = |x: f64| 0.2 * x * x * x - x * x + 0.5 * x - 1.0;
    let mut norm = 0.0_f64;
    for step in 0..2000_i32 {
        let x = gh.nodes[0] + (gh.nodes[g - 1] - gh.nodes[0]) * f64::from(step) / 1999.0;
        let basis = gh.spline_basis(&[x], 0);
        norm = norm.max(basis.iter().map(|b| b.abs()).sum());
        let gap = apart(read(&gh, &basis, cubic), cubic(x));
        assert!(gap < 1e-9, "a cubic at {x}: {gap:e} off");
    }
    assert!(norm < 3.0, "the spline's norm is {norm}");
    // From the middle of a piece within it, and from beyond the hull.
    let inside = [0, 7, 12, g - 2].map(|m| {
        let (left, right) = (gh.nodes[m], gh.nodes[m + 1]);
        (0.5 * (left + right), 0.2 * (right - left))
    });
    for (x, step) in inside.into_iter().chain([(-9.0, 0.5), (8.0, 0.5)]) {
        let table = gh.spline_basis(&[x], 4);
        for (j, exact) in gh.spline_basis(&[x + step], 0).into_iter().enumerate() {
            let value: f64 = (0..5).map(|k| table[k * g + j] * step.powi(k as i32)).sum();
            assert_near(format_args!("spline {j} from {x} by {step}"), value, exact, 1e-12);
        }
    }
}

/// The shorter inner rule of a small spread, on the kind of function a gap integrates: an
/// exponential of the state inside a Poisson term. It is off by no more than the full rule is at
/// unit spread, and by a rounding where the spread is small. At a spread of 0.7 the full rule
/// itself is off by 6e-5 here, the shorter by 9e-5.
#[test]
fn a_small_spread_takes_fewer_points_and_loses_nothing() {
    let (gh, fine) = (GaussHermite::new(21).expect("rule"), GaussHermite::new(65).expect("rule"));
    let error = |(nodes, weights): (&[f64], &[f64]), spread: f64| -> f64 {
        let expectation = |nodes: &[f64], weights: &[f64]| -> f64 {
            let integrand = |x: f64| {
                let eta: f64 = 0.4 + 2.0 * spread * SQRT_2 * x;
                (eta - 0.1 * eta.exp()).exp()
            };
            nodes.iter().zip(weights).map(|(&x, w)| w * integrand(x)).sum()
        };
        let exact = &fine.normal_rules[fine.order - 1];
        (expectation(nodes, weights) / expectation(&exact.0, &exact.1) - 1.0).abs()
    };
    let full = &gh.normal_rules[gh.order - 1];
    let at_unit_spread = error((&full.0, &full.1), 1.0);
    for spread in [0.02, 0.1, 0.3, 0.7, 1.0] {
        let (off, allowed) = (error(gh.normal_rule(spread), spread), if spread <= 0.3 { 1e-10 } else { at_unit_spread });
        assert!(off <= allowed, "spread {spread}: off by {off:e}, allowed {allowed:e}");
    }
    let fewest = gh.normal_rule(0.02).0.len();
    assert!(fewest < gh.order / 2, "the smallest spread took {fewest} points");
}

/// Measured against the square root of the envelope, one interpolation on Hermite nodes amplifies
/// nodal errors by a small factor at every order, where its plain norm grows exponentially.
#[test]
fn the_weighted_interpolation_norm_stays_small_as_the_order_grows() {
    for order in [5, 9, 17, 33, 65] {
        let norm = GaussHermite::new(order).expect("rule").interpolation_norm;
        assert!(norm < 10.0, "order {order}: {norm}");
    }
}
