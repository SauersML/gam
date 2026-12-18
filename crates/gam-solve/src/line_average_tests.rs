//! The average over a line against integrals known in closed form.
use super::*;
use gam_math::probability::normal_cdf;
use ndarray::array;
use std::convert::Infallible;
use std::f64::consts::PI;

const RESOLUTIONS: [f64; 3] = [1e-2, 2.5e-3, 1e-4];

fn whole(centre: f64, scale: f64) -> Line {
    Line::Whole {
        centre,
        scale,
        reach: [centre; 2],
    }
}

/// The average of a cost and of one coefficient with the given mean and variance.
fn average(
    line: Line,
    resolution: f64,
    fit: impl Fn(f64) -> (f64, f64, f64),
) -> Result<LineAverage<()>, LineError<Infallible>> {
    average_over_line(line, resolution, |place, _| {
        let (cost, mean, variance) = fit(place);
        Ok(LinePoint {
            cost,
            mean: array![mean],
            variance: array![variance],
            carried: (),
        })
    })
}

/// Fails unless `T`, the mean and the variance are each within the resolution of the exact ones.
fn assert_matches(name: &str, resolution: f64, got: &LineAverage<()>, exact: (f64, f64, f64)) {
    let (cost, mean, variance) = exact;
    let off = [
        (got.cost - cost).abs(),
        (got.mean[0] - mean).abs() / variance.sqrt(),
        (got.variance[0] / variance - 1.0).abs(),
    ];
    assert!(off.iter().all(|error| *error <= resolution), "{name} at {resolution}: off by {off:?}");
    let shares: f64 = got.nodes.iter().map(|node| node.weight).sum();
    assert!((shares - 1.0).abs() < 1e-12, "{name}: the weights add up to {shares}");
}

#[test]
fn a_normal_density_is_found_from_a_poor_centre_and_scale() {
    let exact = (-(2.0 * (2.0 * PI).sqrt()).ln(), 3.0, 4.3);
    for resolution in RESOLUTIONS {
        for (centre, scale) in [(3.0, 2.0), (13.0, 0.5), (2.0, 8.0), (2.0, 500.0)] {
            let got = average(whole(centre, scale), resolution, |x| {
                (0.5 * ((x - 3.0) / 2.0).powi(2), x, 0.3)
            })
            .expect("a normal density has an average");
            assert_matches(&format!("centre {centre}, scale {scale}"), resolution, &got, exact);
        }
    }
}

#[test]
fn a_half_line_takes_a_density_with_a_slope_at_its_end() {
    for resolution in RESOLUTIONS {
        for (rate, scale) in [(1.0_f64, 1.0), (5.0, 1.0), (0.5, 0.2)] {
            let got = average(Line::Half { scale }, resolution, |x| (rate * x - rate.ln(), x, 0.0))
                .expect("an exponential density has an average");
            let exact = (0.0, rate.recip(), rate.powi(-2));
            assert_matches(&format!("rate {rate}, scale {scale}"), resolution, &got, exact);
        }
    }
}

/// Under the density `2x/(1 + x²)²` the share `x²/(1 + x²)` is uniform on `[0, 1]`.
#[test]
fn a_half_line_takes_a_density_that_falls_like_a_power() {
    for resolution in RESOLUTIONS {
        for scale in [1e-3, 0.2, 1.0, 5.0, 1e3] {
            let got = average(Line::Half { scale }, resolution, |x| {
                let square = x * x;
                (2.0 * square.ln_1p() - (2.0 * x).ln(), square / (1.0 + square), 0.0)
            })
            .expect("the density has an average");
            assert_matches(&format!("scale {scale}"), resolution, &got, (0.0, 0.5, 1.0 / 12.0));
        }
    }
}

/// The places include the ones midway between two points, where every second point says nothing.
#[test]
fn a_jump_in_the_slope_stays_within_the_stated_error() {
    for resolution in [1e-2, 2.5e-3] {
        for jump in [0.2_f64, 1.0, 3.0] {
            for eighth in -12..=12 {
                let bend = f64::from(eighth) / 8.0;
                let above = (0.5 * jump * jump + jump * bend).exp() * normal_cdf(-bend - jump);
                let below = (0.5 * jump * jump - jump * bend).exp() * normal_cdf(bend - jump);
                let exact = -((2.0 * PI).sqrt() * (above + below)).ln();
                let got = average_over_line(whole(0.0, 1.0), resolution, |x, _| {
                    Ok::<_, Infallible>(LinePoint {
                        cost: 0.5 * x * x + jump * (x - bend).abs(),
                        mean: array![],
                        variance: array![],
                        carried: (),
                    })
                })
                .expect("a kinked density has an average");
                let off = (got.cost - exact).abs();
                assert!(off <= resolution, "slope {jump} at {bend}, resolution {resolution}: off by {off:.2e}");
            }
        }
    }
}

/// Two equal normal densities 12 widths apart.
#[test]
fn a_part_behind_a_ridge_counts_once_it_is_known() {
    let pair = |x: f64| {
        let (near, far) = (-0.5 * x * x, -0.5 * (x - 12.0) * (x - 12.0));
        let top = near.max(far);
        (-top - ((near - top).exp() + (far - top).exp()).ln(), x, 0.0)
    };
    let exact = (-(2.0 * (2.0 * PI).sqrt()).ln(), 6.0, 37.0);
    for resolution in RESOLUTIONS {
        for (centre, reach) in [(0.0, [0.0, 12.0]), (0.0, [8.0, 12.0]), (12.0, [0.0, 4.0])] {
            let named = Line::Whole { centre, scale: 1.0, reach };
            let got = average(named, resolution, pair).expect("the pair has an average");
            assert_matches(&format!("from {centre} over {reach:?}"), resolution, &got, exact);
        }
        // Steps of 12 and 6 meet both parts; the finer ones put several points on the ridge.
        for scale in [6.0, 12.0] {
            let got = average(whole(0.0, scale), resolution, pair).expect("the pair has an average");
            assert_matches(&format!("found with scale {scale}"), resolution, &got, exact);
        }
    }
    let unnamed = average(whole(0.0, 1.0), 1e-2, pair).expect("one part has an average");
    assert!((unnamed.cost - exact.0 - 2.0_f64.ln()).abs() < 1e-2, "{}", unnamed.cost);
}

/// Two normal densities whose widths differ by up to ten thousand, with either one the first, and
/// with widths that are stated right, three times too large or 30 times too small.
#[test]
fn two_places_of_any_widths_take_few_points() {
    for resolution in [1e-2, 2.5e-3] {
        for ratio in [1.0_f64, 1e2, 1e4] {
            for (first, second) in [(ratio.recip(), 1.0), (1.0, ratio.recip())] {
                for wrong in [1.0, 3.0, 1.0 / 30.0] {
                    let places = [2.0, 2.0 + 5.0 * (first + second)];
                    let share = [0.3_f64, 0.7];
                    let widths = [first, second];
                    let pair = |x: f64| {
                        let logs = [0, 1].map(|k| {
                            let away = (x - places[k]) / widths[k];
                            share[k].ln() - widths[k].ln() - 0.5 * away * away
                        });
                        let top = logs[0].max(logs[1]);
                        (-top - logs.map(|log| (log - top).exp()).iter().sum::<f64>().ln(), x, 0.0)
                    };
                    let line = Line::Between { places, widths: widths.map(|width| wrong * width) };
                    let name = format!("widths {widths:?}, stated {wrong} times as large");
                    let got = average(line, resolution, pair).expect("the pair has an average");
                    let mean = share[0] * places[0] + share[1] * places[1];
                    let spread = |k: usize| share[k] * (widths[k].powi(2) + (places[k] - mean).powi(2));
                    let exact = (-0.5 * (2.0 * PI).ln(), mean, spread(0) + spread(1));
                    assert_matches(&name, resolution, &got, exact);
                    let most = if wrong == 1.0 { 150 } else { 600 };
                    assert!(got.nodes.len() <= most, "{name}: {} points", got.nodes.len());
                }
            }
        }
    }
}

/// `dx/dt` is the derivative of `x(t)`, and the places are the solutions of its equation.
#[test]
fn the_line_between_two_places_follows_its_equation() {
    for widths in [[1.0, 1.0], [1e-4, 0.3], [2.0, 1e-3]] {
        let line = Line::Between { places: [-1.0, 0.5], widths };
        for quarter in -160..=160 {
            let t = f64::from(quarter) / 4.0;
            let (x, stretch) = line.place(t);
            let sum = ((x + 1.0) / (8.0 * widths[0])).asinh() + ((x - 0.5) / (8.0 * widths[1])).asinh();
            assert!((32.0 / 3.0 * sum - t).abs() < 1e-9 * (1.0 + t.abs()), "{widths:?} at {t}: {sum}");
            let step = 1e-4;
            let slope = (line.place(t + step).0 - line.place(t - step).0) / (2.0 * step);
            assert!((slope / stretch.exp() - 1.0).abs() < 1e-6, "{widths:?} at {t}: {slope}");
        }
    }
}

/// Every halving finds the new points one higher than the last ones, so no step settles it.
#[test]
fn a_cost_that_no_step_resolves_is_refused() {
    let got = average(whole(0.0, 1.0), 1e-2, |x| {
        let mut halvings = 0.0;
        let mut scaled = x;
        while scaled.fract() != 0.0 {
            scaled *= 2.0;
            halvings += 1.0;
        }
        (0.5 * x * x + halvings, x, 0.0)
    });
    assert!(matches!(got, Err(LineError::Unresolved { .. })), "{got:?}");
}

#[test]
fn every_place_is_fitted_once_next_to_a_fitted_one() {
    let mut places: Vec<f64> = Vec::new();
    let got = average_over_line(whole(0.0, 3.0), 1e-3, |x, next: Option<&LinePoint<f64>>| {
        assert!(!places.contains(&x), "{x} was fitted twice");
        match next {
            None => assert!(places.is_empty(), "{x} came without a neighbour"),
            Some(next) => assert!((next.carried - x).abs() <= 3.0, "{x} came with {}", next.carried),
        }
        places.push(x);
        Ok::<_, Infallible>(LinePoint {
            cost: 0.5 * x * x,
            mean: array![],
            variance: array![],
            carried: x,
        })
    })
    .expect("a normal density has an average");
    assert!(got.nodes.iter().all(|node| node.place == node.point.carried));
    assert!(got.nodes.windows(2).all(|pair| pair[0].place < pair[1].place));
}

#[test]
fn a_failed_fit_and_an_unusable_one_are_refused() {
    let line = Line::Half { scale: 1.0 };
    let point = |cost: f64| LinePoint {
        cost,
        mean: array![],
        variance: array![],
        carried: (),
    };
    let failed = average_over_line(line, 1e-2, |x, _| if x > 1.0 { Err("no fit") } else { Ok(point(x)) });
    assert!(matches!(failed, Err(LineError::Point("no fit"))));
    let endless = average_over_line(line, 1e-2, |_, _| Ok::<_, Infallible>(point(f64::NAN)));
    assert!(matches!(endless, Err(LineError::Unusable { .. })));
}

#[test]
fn the_covariance_is_the_spread_between_the_nodes_plus_their_own() {
    let got = average_over_line(whole(0.0, 1.0), 1e-4, |x, _| {
        let own = array![[1.0 + x * x, 0.5], [0.5, 2.0]];
        Ok::<_, Infallible>(LinePoint {
            cost: 0.5 * x * x,
            mean: array![x, -2.0 * x],
            variance: own.diag().to_owned(),
            carried: own,
        })
    })
    .expect("a normal density has an average");
    let between = got.root_of_the_means();
    let mut covariance = between.dot(&between.t());
    for node in &got.nodes {
        covariance.scaled_add(node.weight, &node.point.carried);
    }
    let exact = array![[3.0, -1.5], [-1.5, 6.0]];
    let off = (&covariance - &exact).mapv(f64::abs).fold(0.0_f64, |top, value| top.max(*value));
    assert!(off < 1e-3, "{covariance}");
    let diagonal = (&covariance.diag() - &got.variance).mapv(f64::abs).sum();
    assert!(diagonal < 1e-12, "the variances and the covariance differ by {diagonal}");
}
