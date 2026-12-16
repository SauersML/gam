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
/// curvature in `(x, y)`. `held` adds `½τ(x − c)²`.
struct Toy {
    theta: [f64; 2],
    tilt: f64,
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

    /// The solution reached from `point`, and the Laplace criterion there.
    fn solve(&self, mut point: [f64; 2]) -> ([f64; 2], f64) {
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
        (point, value + 0.5 * (a * c - b * b).ln())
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

    fn averaged(&self) -> (Criterion, Array1<f64>) {
        let line = SoftLine {
            direction: Array1::from(ALONG.to_vec()),
            strength: STRENGTH,
        };
        let known = [-0.5, 0.5].map(|x| self.solve([x, 0.0]).0[0]);
        let reach = [known[0].min(known[1]), known[0].max(known[1])];
        let averaged = average_along(&line, 0.0, 0.3, reach, RESOLUTION, |held, start: Option<&[f64; 2]>| {
            assert_eq!(held.direction, array![0.6, 0.8]);
            let start = start.copied().unwrap_or([held.place, 0.0]);
            let cost = |shift: [f64; 2]| {
                let theta = [self.theta[0] + shift[0], self.theta[1] + shift[1]];
                Toy { theta, tilt: self.tilt, held: Some(held.place) }.solve(start)
            };
            let (point, here) = cost([0.0; 2]);
            let step = 1e-3;
            let moved = |i: usize, j: usize, s: f64, t: f64| {
                let mut shift = [0.0; 2];
                shift[i] += s * step;
                shift[j] += t * step;
                cost(shift).1
            };
            Ok(HeldFit {
                criterion: Criterion {
                    cost: here,
                    components: [here - 1.0, 0.5, 0.25, 0.25],
                    gradient: Array1::from_shape_fn(2, |i| {
                        (8.0 * (moved(i, i, 1.0, 0.0) - moved(i, i, -1.0, 0.0)) - moved(i, i, 2.0, 0.0)
                            + moved(i, i, -2.0, 0.0))
                            / (12.0 * step)
                    }),
                    hessian: Some(Array2::from_shape_fn((2, 2), |(i, j)| {
                        (moved(i, j, 1.0, 1.0) - moved(i, j, 1.0, -1.0) - moved(i, j, -1.0, 1.0)
                            + moved(i, j, -1.0, -1.0))
                            / (4.0 * step * step)
                    })),
                    rank: Some(2),
                },
                coefficients: Array1::from_shape_fn(2, |i| point[0] * ALONG[i] + point[1] * ACROSS[i]),
                start: point,
            })
        })
        .expect("the toy has a fit at every place");
        (averaged.criterion, averaged.coefficients)
    }
}

/// The Laplace criterion falls into a hole where the solutions meet; the average does not see it.
#[test]
fn the_average_is_the_marginal_likelihood_through_a_split() {
    for tilt in [0.0, 0.3] {
        for off in [-1.5, -0.1, -1e-6, 1e-6, 0.1, 1.5] {
            let toy = Toy { theta: [SPLIT + off, 1.0], tilt, held: None };
            let exact = toy.exact();
            let (criterion, _) = toy.averaged();
            let gap = criterion.cost - exact;
            assert!(gap.abs() < 3e-3, "{off} from the split, tilt {tilt}: off by {gap:.2e}");
            assert!((criterion.components.iter().sum::<f64>() - criterion.cost).abs() < 1e-12);
            assert_eq!(criterion.rank, Some(2));
            if off == 1e-6 && tilt == 0.0 {
                let laplace = toy.solve([0.0, 0.0]).1;
                assert!(laplace < exact - 3.0, "no hole: {laplace} against {exact}");
            }
        }
    }
}

#[test]
fn the_derivatives_are_those_of_the_averaged_value() {
    for off in [-0.1, 1e-6, 0.5] {
        let at = |first: f64, second: f64| {
            Toy { theta: [SPLIT + off + first, 1.0 + second], tilt: 0.3, held: None }.averaged().0
        };
        let here = at(0.0, 0.0);
        let hessian = here.hessian.as_ref().expect("a Hessian from every place");
        let step = 1e-2;
        for i in 0..2 {
            let shifted = |s: f64| if i == 0 { at(s, 0.0) } else { at(0.0, s) };
            let (up, down) = (shifted(step), shifted(-step));
            let slope = (up.cost - down.cost) / (2.0 * step);
            assert!((slope - here.gradient[i]).abs() < 2e-3, "{off}: T_{i} {} against {slope}", here.gradient[i]);
            for j in 0..2 {
                let bend = (up.gradient[j] - down.gradient[j]) / (2.0 * step);
                assert!((bend - hessian[[i, j]]).abs() < 5e-3, "{off}: T_{i}{j} {} against {bend}", hessian[[i, j]]);
            }
        }
    }
}

/// Values of the objective alone say how far the Laplace criterion is off: nothing for a Gaussian,
/// and the whole hole where the curvature vanishes.
#[test]
fn a_look_along_the_direction_measures_the_correction() {
    let gaussian = correction_along(4.0, 0.5, [0.0; 2], RESOLUTION, |t| Ok(2.0 * t * t)).expect("a Gaussian");
    assert!(gaussian.abs() < RESOLUTION, "{gaussian}");
    let curvature = 1e-5;
    let rise = |t: f64| 0.5 * curvature * t * t + 12.5 * t.powi(4);
    let scale = one_deviation(curvature.sqrt().recip(), rise).expect("a quartic rises");
    assert!((0.44..0.90).contains(&scale), "{scale}");
    let found = correction_along(curvature, scale, [0.0; 2], RESOLUTION, |t| Ok(rise(t))).expect("a quartic");
    // ∫ e^{−12.5t⁴} dt = ½Γ(¼)·12.5^{−1/4}.
    let exact = -(0.5 * 3.625_609_908_221_908 * 12.5_f64.powf(-0.25)).ln()
        - 0.5 * (curvature / std::f64::consts::TAU).ln();
    assert!((found - exact).abs() < 2.0 * RESOLUTION, "{found} against {exact}");
    assert_eq!(one_deviation(1.0, |_| 0.0), None);
}

#[test]
fn a_place_without_a_fit_refuses_the_point() {
    let line = SoftLine { direction: array![1.0], strength: 1.0 };
    let fit = |place: f64, rank: usize| HeldFit {
        criterion: Criterion {
            cost: 0.5 * place * place,
            components: [0.5 * place * place, 0.0, 0.0, 0.0],
            gradient: Array1::zeros(0),
            hessian: None,
            rank: Some(rank),
        },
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
