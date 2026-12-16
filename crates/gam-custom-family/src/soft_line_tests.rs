//! A fit with two coefficients whose inner solution splits in two as its first smoothing parameter
//! falls. Given the first coordinate the second is Gaussian, so its exact marginal likelihood is a
//! sum over one coordinate.

use super::*;
use ndarray::array;

const STRENGTH: f64 = 500.0;
const RESOLUTION: f64 = 1e-4;
/// The softest direction, and the one across it.
const ALONG: [f64; 2] = [0.6, 0.8];
const ACROSS: [f64; 2] = [-0.8, 0.6];
/// The log smoothing parameter at which the solution at 0 splits.
const SPLIT: f64 = std::f64::consts::LN_10;

/// `F = ½(e^{θ₀}x² + e^{θ₁}y²) + ¼·50x⁴ − ½·10x² + dx + ½·50(y − ½x²)²`, with its gradient and
/// curvature in `(x, y)`. `held` adds `½τ(x − c)²`, and `lean` adds `lean·x·(θ₀ + ½θ₁)` to the
/// determinants, so that they differ much along the line.
struct Toy {
    theta: [f64; 2],
    tilt: f64,
    lean: f64,
    held: Option<f64>,
}

impl Toy {
    fn at(&self, [x, y]: [f64; 2]) -> (f64, [f64; 2], [f64; 3]) {
        let [first, second] = self.theta.map(f64::exp);
        let (strength, place) = self.held.map_or((0.0, 0.0), |place| (STRENGTH, place));
        let bend = y - 0.5 * x * x;
        let value = 0.5 * (first * x * x + second * y * y) + 12.5 * x.powi(4) - 5.0 * x * x
            + self.tilt * x
            + 25.0 * bend * bend
            + 0.5 * strength * (x - place).powi(2);
        let gradient = [
            first * x + 50.0 * x.powi(3) - 10.0 * x + self.tilt - 50.0 * x * bend + strength * (x - place),
            second * y + 50.0 * bend,
        ];
        let curvature = [
            first + 150.0 * x * x - 10.0 - 50.0 * bend + 50.0 * x * x + strength,
            -50.0 * x,
            second + 50.0,
        ];
        (value, gradient, curvature)
    }

    /// The solution reached from `point`, with its objective and its Laplace criterion.
    fn solve(&self, mut point: [f64; 2]) -> ([f64; 2], [f64; 2]) {
        for _ in 0..200 {
            let (value, [g, h], [a, b, c]) = self.at(point);
            let a = a.max(b * b / c + 1e-6);
            let determinant = a * c - b * b;
            let step = [(c * g - b * h) / determinant, (a * h - b * g) / determinant];
            let mut size = 1.0;
            while size > 1e-12 && self.at([point[0] - size * step[0], point[1] - size * step[1]]).0 > value {
                size *= 0.5;
            }
            point = [point[0] - size * step[0], point[1] - size * step[1]];
            if step[0].abs().max(step[1].abs()) < 1e-13 {
                break;
            }
        }
        let (value, _, [a, b, c]) = self.at(point);
        let lean = self.lean * point[0] * (self.theta[0] + 0.5 * self.theta[1]);
        (point, [value, value + 0.5 * (a * c - b * b).ln() + lean])
    }

    /// The exact criterion, in the convention `F + ½log|H|`.
    fn exact(&self) -> f64 {
        let second = self.theta[1].exp() + 50.0;
        let step = 1e-3;
        let total: f64 = (-3000..=3000)
            .map(|at| {
                let x = f64::from(at) * step;
                let y = 25.0 * x * x / second;
                (-self.at([x, y]).0).exp()
            })
            .sum();
        0.5 * (second * std::f64::consts::TAU).ln() - (total * step).ln()
    }

    fn averaged(&self) -> Averaged<[f64; 2]> {
        let line = SoftLine {
            direction: Array1::from(ALONG.to_vec()),
            strength: STRENGTH,
        };
        let known = [-0.5, 0.5].map(|x| self.solve([x, 0.0]).0[0]);
        let reach = [known[0].min(known[1]), known[0].max(known[1])];
        average_along(&line, 0.0, 0.3, reach, RESOLUTION, |held, start: Option<&[f64; 2]>| {
            assert_eq!(held.direction, array![0.6, 0.8]);
            let start = start.copied().unwrap_or([held.place, 0.0]);
            let step = 1e-3;
            let moved = |i: usize, j: usize, s: f64, t: f64| {
                let mut theta = self.theta;
                theta[i] += s * step;
                theta[j] += t * step;
                Toy { theta, held: Some(held.place), ..*self }.solve(start)
            };
            let (point, here) = moved(0, 0, 0.0, 0.0);
            let priced = |which: usize| Priced {
                cost: here[which],
                gradient: Array1::from_shape_fn(2, |i| {
                    let at = |s: f64| moved(i, i, s, 0.0).1[which];
                    (8.0 * (at(1.0) - at(-1.0)) - at(2.0) + at(-2.0)) / (12.0 * step)
                }),
                hessian: Some(Array2::from_shape_fn((2, 2), |(i, j)| {
                    let at = |s: f64, t: f64| moved(i, j, s, t).1[which];
                    (at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0)) / (4.0 * step * step)
                })),
            };
            Ok(HeldFit {
                objective: priced(0),
                criterion: priced(1),
                components: [here[1] - 1.0, 0.5, 0.25, 0.25],
                rank: Some(2),
                coefficients: Array1::from_shape_fn(2, |i| point[0] * ALONG[i] + point[1] * ACROSS[i]),
                start: point,
            })
        })
        .expect("the toy has a fit at every place")
    }
}

/// The Laplace criterion falls into a hole where the solutions meet; the average does not see it.
#[test]
fn the_average_is_the_marginal_likelihood_through_a_split() {
    for tilt in [0.0, 0.3] {
        for off in [-1.5, -0.1, -1e-6, 1e-6, 0.1, 1.5] {
            let toy = Toy { theta: [SPLIT + off, 1.0], tilt, lean: 0.0, held: None };
            let exact = toy.exact();
            let averaged = toy.averaged();
            let gap = averaged.criterion.cost - exact;
            assert!(gap.abs() < 3e-3, "{off} from the split, tilt {tilt}: off by {gap:.2e}");
            assert!((averaged.components.iter().sum::<f64>() - averaged.criterion.cost).abs() < 1e-12);
            assert_eq!(averaged.rank, Some(2));
            if off == 1e-6 && tilt == 0.0 {
                let laplace = toy.solve([0.0, 0.0]).1[1];
                assert!(laplace < exact - 3.0, "no hole: {laplace} against {exact}");
            }
        }
    }
}

#[test]
fn the_derivatives_are_those_of_the_averaged_value() {
    for (off, lean) in [(-0.1, 0.0), (1e-6, 0.0), (0.5, 0.0), (-0.1, 1.0), (0.5, 1.0)] {
        let at = |first: f64, second: f64| {
            let theta = [SPLIT + off + first, 1.0 + second];
            Toy { theta, tilt: 0.3, lean, held: None }.averaged().criterion
        };
        let here = at(0.0, 0.0);
        let hessian = here.hessian.as_ref().expect("a Hessian from every place");
        let step = 1e-2;
        for i in 0..2 {
            let shifted = |s: f64| if i == 0 { at(s, 0.0) } else { at(0.0, s) };
            let (up, down) = (shifted(step), shifted(-step));
            let slope = (up.cost - down.cost) / (2.0 * step);
            let gradient = here.gradient[i];
            assert!((slope - gradient).abs() < 2e-3, "{off}, lean {lean}: T_{i} {gradient} against {slope}");
            for j in 0..2 {
                let bend = (up.gradient[j] - down.gradient[j]) / (2.0 * step);
                let found = hessian[[i, j]];
                assert!((bend - found).abs() < 5e-3, "{off}, lean {lean}: T_{i}{j} {found} against {bend}");
            }
        }
    }
}

/// An intercept with many events and other columns of ±1, balanced, each with a penalty of 1. The
/// columns separate once the intercept is integrated, so the marginal likelihood is a product of
/// integrals over one coordinate. Here `½Var(L)` cancels against the held fits' own Laplace error,
/// and an average that took it in would be ten times as far off as Laplace.
#[test]
fn an_ordinary_fit_is_nearer_to_its_marginal_likelihood_than_by_laplace() {
    for (events, others) in [(200.0_f64, 20.0_f64), (1000.0, 40.0)] {
        let deviation = (events + 1.0).sqrt().recip();
        let integral = |cost: &dyn Fn(f64) -> f64| {
            let step = 0.04 * deviation;
            (-250..=250).map(|at| (-cost(f64::from(at) * step)).exp()).sum::<f64>() * step
        };
        let intercept = integral(&|t| events * (t.exp_m1() - t));
        let column = integral(&|u| events * u.cosh().ln() + 0.5 * u * u);
        let exact = 0.5 * (1.0 + others) * std::f64::consts::TAU.ln() - intercept.ln() - others * column.ln();
        let laplace = 0.5 * events.ln() + 0.5 * others * (events + 1.0).ln();

        let line = SoftLine { direction: array![1.0], strength: 100.0 * events };
        let averaged = average_along(&line, 0.0, deviation, [0.0; 2], 1e-5, |held, _: Option<&()>| {
            let mut t = held.place;
            for _ in 0..50 {
                t -= (events * t.exp_m1() + held.strength * (t - held.place)) / (events * t.exp() + held.strength);
            }
            let objective = events * (t.exp_m1() - t) + 0.5 * held.strength * (t - held.place).powi(2);
            let level = events * t.exp();
            let determinants = 0.5 * (level + held.strength).ln() + 0.5 * others * (level + 1.0).ln();
            let priced = |cost: f64| Priced { cost, gradient: Array1::zeros(0), hessian: None };
            Ok(HeldFit {
                objective: priced(objective),
                criterion: priced(objective + determinants),
                components: [0.0; 4],
                rank: None,
                coefficients: array![t],
                start: (),
            })
        })
        .expect("a fit at every place");
        let [off, by_laplace] = [averaged.criterion.cost, laplace].map(|value| (value - exact).abs());
        assert!(off < 0.25 * by_laplace, "{events} events: off by {off:.2e}, Laplace by {by_laplace:.2e}");
    }
}

#[test]
fn one_deviation_is_where_the_objective_has_risen_by_a_half() {
    let quartic = |t: f64| 0.5 * 1e-5 * t * t + 12.5 * t.powi(4);
    let found = one_deviation(1e-5_f64.sqrt().recip(), quartic).expect("a quartic rises");
    assert!((0.44..0.90).contains(&found), "{found}");
    assert_eq!(one_deviation(1.0, |_| 0.0), None);
}

#[test]
fn a_place_without_a_fit_refuses_the_point() {
    let line = SoftLine { direction: array![1.0], strength: 1.0 };
    let fit = |place: f64, rank: usize| HeldFit {
        objective: Priced { cost: 0.5 * place * place, gradient: Array1::zeros(0), hessian: None },
        criterion: Priced { cost: 0.5 * place * place, gradient: Array1::zeros(0), hessian: None },
        components: [0.5 * place * place, 0.0, 0.0, 0.0],
        rank: Some(rank),
        coefficients: array![place],
        start: (),
    };
    let average = |fit_at: &dyn Fn(f64) -> Result<HeldFit<()>, CustomFamilyError>| {
        average_along(&line, 0.0, 1.0, [0.0; 2], RESOLUTION, |held, _| fit_at(held.place))
            .map(|averaged| (averaged.criterion, averaged.coefficients))
    };
    let (whole, mean) = average(&|place| Ok(fit(place, 1))).expect("a fit everywhere");
    assert!(whole.cost.abs() < RESOLUTION && whole.hessian.is_none() && mean[0].abs() < 1e-12);
    let missing = average(&|place| {
        if place > 2.0 { Err(CustomFamilyError::trial_point("no mode here")) } else { Ok(fit(place, 1)) }
    });
    let error = missing.err().expect("a place without a fit");
    assert!(error.is_trial_point_infeasible() && error.to_string().contains("no mode here"));
    assert!(average(&|place| Ok(fit(place, usize::from(place > 0.0)))).is_err());
}
