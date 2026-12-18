//! Every kind of smooth of one, two and three covariates recovers a known truth, whatever
//! the size of its basis.

use crate::common::recovery::{Truth, assert_best_fit, assert_recovery};
use crate::common::{
    config, dataset, eta_at, fit_standard, grid, noisy_curve, numbers, refusal, table, term_spec,
};
use gam::basis::{DuchonNullspaceOrder, MaternLengthScale};
use gam::data::EncodedDataset;
use gam::smooth::{SmoothBasisSpec, build_term_collection_design};
use gam::test_support::reference::rmse;
use gam::test_support::rng::TestRng;
use gam::{ErrorCategory, FitRequest, FitResult, fit_from_formula, fit_model, materialize};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};
use std::f64::consts::{PI, TAU};

/// `n` random rows in the unit cube of `d` dimensions.
fn cube(n: usize, d: usize) -> Vec<Vec<f64>> {
    let mut rng = TestRng::new(41);
    (0..n).map(|_| (0..d).map(|_| rng.unit()).collect()).collect()
}

/// The rows of `cube` with a response, and `x0, x1, ...` as a formula names them.
fn numbered(n: usize, d: usize) -> (EncodedDataset, String) {
    let rows = cube(n, d);
    let names: Vec<String> = (0..d).map(|j| format!("x{j}")).collect();
    let columns: Vec<Vec<f64>> = (0..d).map(|j| rows.iter().map(|row| row[j]).collect()).collect();
    let mut table: Vec<(&str, &[f64])> =
        names.iter().map(String::as_str).zip(columns.iter().map(Vec::as_slice)).collect();
    table.push(("y", &columns[0]));
    (dataset(&table), names.join(", "))
}

/// A square grid of `n` by `n` points inside the unit square.
fn lattice(n: usize) -> Vec<Vec<f64>> {
    let at = |i: usize| 0.02 + 0.96 * i as f64 / (n - 1) as f64;
    (0..n * n).map(|i| vec![at(i / n), at(i % n)]).collect()
}

/// New rows of one covariate.
fn probes() -> Vec<Vec<f64>> {
    grid(60).iter().map(|u| vec![0.01 + 0.98 * u]).collect()
}

const TWO_WAVES: Truth = |x| (2.0 * TAU * x[0]).sin();

#[test]
fn a_mean_and_a_line_without_a_penalty_are_least_squares() {
    let mut rng = TestRng::new(50);
    let x: Vec<f64> = (0..150).map(|_| 2.0 + 56.0 * rng.unit()).collect();
    let y: Vec<f64> = x.iter().map(|x| 5.0 + 0.3 * x + 5.0 * rng.normal()).collect();
    let average = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let (center, level) = (average(&x), average(&y));
    let along = |values: &[f64]| -> f64 {
        x.iter().zip(values).map(|(x, value)| (x - center) * value).sum()
    };
    let slope = along(&y) / along(&x);
    let data = dataset(&[("x", &x), ("y", &y)]);
    for (formula, slope) in [("y ~ 1", 0.0), ("y ~ linear(x, double_penalty=false)", slope)] {
        let fit = fit_standard(formula, &data, &config("gaussian"));
        for (x, fitted) in x.iter().zip(fit.design.design.dot(&fit.fit.beta)) {
            let expected = level + slope * (x - center);
            assert!((fitted - expected).abs() < 1e-9 * level, "{formula}: {fitted}, {expected}");
        }
    }
}

/// The means of the levels move towards the mean of all rows, by the share of the noise in the
/// variance between them. They meet there when that variance is no larger than the noise makes
/// it.
#[test]
fn the_means_of_levels_are_shrunk_by_the_share_of_the_noise() {
    const LEVELS: usize = 5;
    const ROWS: usize = 40;
    for (seed, step) in [(90, 0.0), (91, 0.0), (92, 0.0), (93, 0.3), (94, 3.0), (95, 30.0)] {
        let mut rng = TestRng::new(seed);
        let rows = 0..LEVELS * ROWS;
        let y: Vec<f64> =
            rows.clone().map(|i| step * (i % LEVELS) as f64 + rng.normal()).collect();
        let mean_of = |level| y.iter().skip(level).step_by(LEVELS).sum::<f64>() / ROWS as f64;
        let means: Vec<f64> = (0..LEVELS).map(mean_of).collect();
        let center = means.iter().sum::<f64>() / LEVELS as f64;
        let inside: f64 = y.iter().zip(means.iter().cycle()).map(|(y, m)| (y - m).powi(2)).sum();
        let between: f64 = means.iter().map(|m| (m - center).powi(2)).sum();
        let noise = inside / (LEVELS * (ROWS - 1)) as f64;
        let kept = (1.0 - noise * (LEVELS - 1) as f64 / (ROWS as f64 * between)).max(0.0);
        // The search for the ridge stops where a better one would move no mean by more.
        let limit = 0.05 * (noise / ROWS as f64).sqrt();
        let names = rows.map(|i| format!("level{}", i % LEVELS)).collect();
        let data = table(&[("g", names), ("y", numbers(&y))]);
        for term in ["group(g)", "factor(g)", "s(g, bs=re)"] {
            let fit = fit_standard(&format!("y ~ {term}"), &data, &config("gaussian"));
            let fitted = fit.design.design.dot(&fit.fit.beta);
            for (fitted, mean) in fitted.iter().zip(&means) {
                let expected = center + kept * (mean - center);
                assert!(
                    (fitted - expected).abs() < limit,
                    "{term}, seed {seed}: {fitted} for the mean {mean}, not {expected}"
                );
            }
        }
    }
}

/// Two or three functions are a line or a parabola, not an error (#1130).
#[test]
fn smooths_of_one_covariate_recover_the_truth() {
    let wave: Truth = |x| (TAU * x[0]).sin();
    let cubic: Truth = |x| x[0].powi(3);
    let line: Truth = |x| 2.0 * x[0] - 1.0;
    let bowl: Truth = |x| 9.0 * (x[0] - 0.5).powi(2);
    let cases: [(&str, Truth); 15] = [
        ("y ~ s(x, k=2)", line),
        ("y ~ s(x, k=3)", bowl),
        ("y ~ s(x, k=4)", cubic),
        ("y ~ s(x, k=6)", cubic),
        ("y ~ s(x, k=10)", wave),
        ("y ~ s(x, k=20)", wave),
        ("y ~ matern(x, nu=1/2, centers=40)", TWO_WAVES),
        ("y ~ matern(x, nu=3/2)", TWO_WAVES),
        ("y ~ matern(x, nu=5/2)", TWO_WAVES),
        ("y ~ matern(x, nu=7/2)", TWO_WAVES),
        ("y ~ matern(x, nu=9/2)", TWO_WAVES),
        ("y ~ matern(x, nu=3/2, centers=5)", cubic),
        ("y ~ matern(x, nu=3/2, centers=8)", cubic),
        ("y ~ matern(x, nu=3/2, centers=12)", cubic),
        ("y ~ matern(x, length_scale=0.2)", TWO_WAVES),
    ];
    assert_recovery(&["x"], &cube(300, 1), &probes(), 0.05, &cases);
}

/// Fifteen rows for each wave. The search for the range once ended short of its optimum.
#[test]
fn thirty_rows_are_enough_for_two_waves() {
    let mut rng = StdRng::seed_from_u64(127);
    let noise = Normal::new(0.0, 0.05).expect("a law");
    let [x, at] = [30, 400].map(|n| grid(n).iter().map(|u| 0.02 + 0.96 * u).collect::<Vec<f64>>());
    let wave = |x: &f64| (2.0 * TAU * x).sin();
    let y: Vec<f64> = x.iter().map(|x| wave(x) + noise.sample(&mut rng)).collect();
    let truth: Vec<f64> = at.iter().map(wave).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    for term in ["matern", "duchon", "s"] {
        let fit = fit_standard(&format!("y ~ {term}(x)"), &data, &config("gaussian"));
        let error = rmse(&eta_at(&fit, 2, &[(0, &at)]), &truth);
        assert!(error < 0.05, "{term}: an error of {error}, more than that of a row");
    }
}

/// A search for the range of a Matérn kernel that starts at 1 once gave a flat fit to the
/// eight waves. The first size of the default basis is too small for all of these.
#[test]
fn smooths_of_one_covariate_follow_fast_waves() {
    let eight: Truth = |x| (8.0 * TAU * x[0]).sin();
    let cases: [(&str, Truth); 6] = [
        ("y ~ matern(x, nu=1/2)", TWO_WAVES),
        ("y ~ matern(x, nu=3/2)", eight),
        ("y ~ matern(x, nu=5/2)", eight),
        ("y ~ matern(x, nu=7/2)", eight),
        ("y ~ matern(x, nu=9/2)", eight),
        ("y ~ duchon(x, centers=50)", eight),
    ];
    assert_recovery(&["x"], &cube(300, 1), &probes(), 0.05, &cases);
}

/// The search has two orders of magnitude to cross from the first start or from the last.
#[test]
fn the_range_of_a_matern_kernel_is_found_from_every_start() {
    let wave = |x: f64| (TAU * x).sin();
    let [x, y] = noisy_curve(240, 19, 0.1, wave);
    let data = dataset(&[("x", &x), ("y", &y)]);
    let at = grid(400);
    let truth: Vec<f64> = at.iter().map(|&x| wave(x)).collect();
    for start in [0.02, 0.05, 0.1, 0.25, 0.5, 1.0] {
        let model = materialize("y ~ matern(x, centers=20)", &data, &config("gaussian"));
        let FitRequest::Standard(mut request) = model.expect("a model").request else {
            panic!("not a standard model");
        };
        let SmoothBasisSpec::Matern { spec, .. } = &mut request.spec.smooth_terms[0].basis else {
            panic!("not a Matérn kernel");
        };
        spec.length_scale = MaternLengthScale::auto_resolved(start);
        let result = fit_model(FitRequest::Standard(request));
        let FitResult::Standard(fit) = result.expect("a fit") else { panic!("another fit") };
        let error = rmse(&eta_at(&fit, 2, &[(0, &at)]), &truth);
        assert!(error < 0.05, "from {start}: the error is {error}");
    }
}

/// The error falls with the number of rows, and the band has to become as narrow.
#[test]
fn a_duchon_spline_recovers_the_truth_from_thousands_of_rows() {
    let wave: Truth = |x| (TAU * x[0]).sin();
    let surface: Truth = |x| (TAU * x[0]).sin() * (TAU * x[1]).cos();
    for n in [2_000, 10_000, 40_000] {
        assert_recovery(&["x"], &cube(n, 1), &probes(), 0.05, &[("y ~ duchon(x, k=40)", wave)]);
    }
    let case = [("y ~ duchon(x, z, k=120)", surface)];
    assert_recovery(&["x", "z"], &cube(4_000, 2), &lattice(12), 0.05, &case);
}

/// Thirty-four functions are few for ten covariates.
#[test]
fn a_matern_surface_of_ten_covariates_does_what_its_basis_can() {
    let truth: Truth = |x| {
        let away = |j: usize| (x[j] - 0.25 + 0.06 * j as f64).powi(2);
        let bump = (-(0..10).map(away).sum::<f64>() / 0.605).exp();
        0.65 * x[0] - 0.4 * x[1] + 1.2 * bump + 0.35 * (1.7 * x[2]).sin()
    };
    let rows = |n: usize| -> Vec<Vec<f64>> {
        cube(n, 10).iter().map(|row| row.iter().map(|u| 2.0 * u - 1.0).collect()).collect()
    };
    let names = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9"];
    let formula = format!("y ~ matern({}, centers=34, length_scale=0.95)", names.join(", "));
    assert_best_fit(&names, &rows(850), &rows(60), 0.1, &[(&formula, truth)]);
}

/// From nearly separate points, which leave the mean, to nearly a line.
#[test]
fn matern_smooths_with_an_extreme_range_do_what_their_basis_can() {
    let formulas = [0.0001, 0.001, 0.01, 10.0, 100.0, 1000.0]
        .map(|range| format!("y ~ matern(x, length_scale={range})"));
    let cases: Vec<(&str, Truth)> = formulas.iter().map(|f| (f.as_str(), TWO_WAVES)).collect();
    assert_best_fit(&["x"], &cube(300, 1), &probes(), 0.05, &cases);
}

/// On most draws like these a redundant penalty got an infinite weight (#1379), or the search
/// for the range ended where the kernel is flat (#1357) or with an error (#1270). On one draw in
/// five the Duchon spline was the mean (#1355).
#[test]
fn radial_smooths_recover_the_truth_on_every_draw() {
    let wave: Truth = |x| (TAU * x[0]).sin();
    let surface: Truth = |x| {
        let [a, b] = [2.0 * x[0] - 1.0, 2.0 * x[1] - 1.0];
        (2.0 * a).sin() + (1.5 * b).cos() + 0.5 * a * b
    };
    let mut rng = TestRng::new(1357);
    for (formula, d, n, draws, truth) in [
        ("y ~ matern(x)", 1, 200, 5, wave),
        ("y ~ matern(x, z)", 2, 150, 5, surface),
        ("y ~ matern(x, z)", 2, 400, 5, surface),
        ("y ~ duchon(x, z)", 2, 300, 20, surface),
    ] {
        for (draw, rows) in cube(draws * n, d).chunks(n).enumerate() {
            let [x, z] = [0, d - 1].map(|j| rows.iter().map(|row| row[j]).collect::<Vec<f64>>());
            let signal: Vec<f64> = rows.iter().map(|row| truth(row)).collect();
            let y: Vec<f64> = signal.iter().map(|mean| mean + 0.1 * rng.normal()).collect();
            let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
            let fit = fit_standard(formula, &data, &config("gaussian"));
            let error = rmse(&fit.design.design.dot(&fit.fit.beta).to_vec(), &signal);
            assert!(error < 0.1, "`{formula}`, draw {draw} of {n} rows: the error is {error}");
        }
    }
}

/// The search for the range of a Matérn kernel once stopped early and gave the mean (#2122),
/// a thin plate was off by three times the noise (#1074), and an interaction once lost its
/// curvature unless the rows were on a grid (#1470).
#[test]
fn smooths_of_two_covariates_recover_the_truth() {
    let sum: Truth = |x| 0.7 * (TAU * x[0]).sin() + 0.5 * (x[1] - 0.5).powi(2);
    let waves: Truth = |x| (3.0 * TAU * x[0]).sin() * (3.0 * TAU * x[1]).cos();
    let ridge: Truth = |x| (-(x[0] - x[1]).powi(2) / 0.1).exp();
    let sharp: Truth = |x| (-(x[0] - x[1]).powi(2) / 0.01).exp();
    let dome: Truth = |x| (PI * x[0]).sin() * (PI * x[1]).cos();
    let slope: Truth = |x| (TAU * x[0]).sin() + 0.5 * x[1];
    let parts: Truth = |x| {
        let [a, b] = [TAU * x[0], TAU * x[1]];
        a.sin() + b.cos() + a.sin() * b.sin()
    };
    let cases: [(&str, Truth); 11] = [
        ("y ~ te(x, z, k=6)", sum),
        ("y ~ te(x, z, k=10)", sum),
        ("y ~ te(x, z, k=14)", sum),
        ("y ~ te(x, z, k=14)", waves),
        ("y ~ te(x, z, k=10)", ridge),
        ("y ~ duchon(x, z)", sharp),
        ("y ~ tps(x, z)", sharp),
        ("y ~ s(x, z, bs=\"tps\", k=30)", dome),
        ("y ~ duchon(x, z, power=0.5, centers=60)", dome),
        ("y ~ duchon(x, z, power=0, centers=49)", dome),
        ("y ~ s(x) + s(z) + ti(x, z)", parts),
    ];
    assert_recovery(&["x", "z"], &cube(500, 2), &lattice(12), 0.1, &cases);
    // This default basis does not grow, and its 16 functions are too few for the ridge.
    let case = [("y ~ matern(x, z)", ridge)];
    assert_best_fit(&["x", "z"], &cube(500, 2), &lattice(12), 0.1, &case);
    let cases: [(&str, Truth); 6] = [
        ("y ~ matern(x, z)", slope),
        ("y ~ matern(x, z, nu=1/2)", slope),
        ("y ~ matern(x, z, nu=3/2)", slope),
        ("y ~ matern(x, z, nu=7/2)", slope),
        ("y ~ tps(x, z)", slope),
        // Without any option this was once an unknown kind of smooth (#154).
        ("y ~ te(x, z)", slope),
    ];
    assert_recovery(&["x", "z"], &cube(400, 2), &lattice(12), 0.4, &cases);
}

/// The search for the curvature once ended at a covariance that is not a number (#2162).
#[test]
fn smooths_of_noise_in_the_plane_are_nearly_flat() {
    let rows = cube(400, 2);
    let mut rng = TestRng::new(2162);
    let [x, z] = [0, 1].map(|j| rows.iter().map(|row| row[j]).collect::<Vec<f64>>());
    let y: Vec<f64> = (0..400).map(|_| rng.normal()).collect();
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    for term in ["curv", "te", "duchon", "matern", "tps"] {
        let fit = fit_standard(&format!("y ~ {term}(x, z)"), &data, &config("gaussian"));
        let size = rmse(&fit.design.design.dot(&fit.fit.beta).to_vec(), &[0.0; 400]);
        eprintln!("{term}: {size:.3}");
        // As large as 25 free coefficients would make it.
        assert!(size < 0.25, "{term} of noise has the size {size}");
        let covariance = fit.fit.beta_covariance().expect("a covariance");
        assert!(covariance.iter().all(|value| value.is_finite()), "{term}: the covariance");
    }
}

/// The covariates are the cosine and the sine of an angle. A narrow rise in one place asks
/// for many centers, which once let the fit swing between the rows elsewhere.
#[test]
fn radial_smooths_on_a_circle_recover_the_truth() {
    let truth: Truth = |x| {
        let away = (x[1].atan2(x[0]) - TAU / 3.0) / 0.16;
        0.5 * (1.0 + 0.55 * (-0.5 * away * away).exp()) * x[1]
    };
    let cases: [(&str, Truth); 4] = [
        ("y ~ tps(x, z)", truth),
        ("y ~ matern(x, z, centers=80)", truth),
        ("y ~ duchon(x, z)", truth),
        ("y ~ duchon(x, z, centers=80)", truth),
    ];
    let circle = |turns: &[Vec<f64>]| -> Vec<Vec<f64>> {
        turns.iter().map(|turn| vec![(TAU * turn[0]).cos(), (TAU * turn[0]).sin()]).collect()
    };
    let probes: Vec<Vec<f64>> = grid(120).iter().map(|&u| vec![u]).collect();
    assert_recovery(&["x", "z"], &circle(&cube(260, 1)), &circle(&probes), 0.07, &cases);
}

/// Four B-splines are the cubics, and six on a circle are enough for one wave. The margins
/// that a formula does not name are natural splines, which hold every line.
#[test]
fn tensor_products_of_three_covariates_recover_the_truth() {
    fn bend(angle: f64) -> f64 {
        let t = angle / PI - 1.0;
        t * (3.0 * t * t - 2.0)
    }
    fn truth(a: f64, b: f64, w: f64) -> f64 {
        a + 0.3 * b + 0.2 * w + 0.1 * a * b
    }
    let cases: [(&str, Truth); 3] = [
        ("y ~ te(u, v, w, k=4, bs=c('ps','ps','ps'))", |x| {
            truth(bend(x[0]), bend(x[1]), x[2])
        }),
        ("y ~ te(u, v, w, period=[2*pi, None, None], k=[6, 4, 4])", |x| {
            truth(x[0].cos(), x[1] / PI - 1.0, x[2])
        }),
        ("y ~ te(u, v, w, period=[2*pi, 2*pi, None], k=[6, 6, 4])", |x| {
            truth(x[0].cos(), x[1].sin(), x[2])
        }),
    ];
    let rows = |n: usize| -> Vec<Vec<f64>> {
        cube(n, 3).iter().map(|x| vec![TAU * x[0], TAU * x[1], 2.0 * x[2] - 1.0]).collect()
    };
    assert_recovery(&["u", "v", "w"], &rows(500), &rows(60), 0.05, &cases);
}

/// Ten knots need ten places. The number of knots is now at most the number of places, where
/// it was once an error (#1541).
#[test]
fn a_cubic_spline_of_three_values_recovers_their_means() {
    let truth: Truth = |x| [0.0, 2.0, -1.0][x[0] as usize] + (TAU * x[1]).sin();
    let rows = |n: usize| -> Vec<Vec<f64>> {
        cube(n, 2).iter().map(|x| vec![(3.0 * x[0]).floor(), x[1]]).collect()
    };
    let cases = [("y ~ s(x, bs=\"cr\", k=10) + s(z)", truth)];
    assert_recovery(&["x", "z"], &rows(500), &rows(60), 0.3, &cases);
}

/// Each axis has a scale of its own, which removes a covariate without effect. The search for
/// them once followed a wrong gradient (#1376).
#[test]
fn a_smooth_with_scaled_axes_is_flat_along_an_irrelevant_axis() {
    let rows = cube(400, 2);
    let mut rng = TestRng::new(2024);
    let [x, z] = [0, 1].map(|j| rows.iter().map(|row| row[j]).collect::<Vec<f64>>());
    let y: Vec<f64> = x.iter().map(|x| (TAU * x).sin() + 0.05 * rng.normal()).collect();
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    for smooth in ["duchon(x, z, k=24", "matern(x, z, centers=30"] {
        let formula = format!("y ~ {smooth}, scale_dims=true)");
        let fit = fit_standard(&formula, &data, &config("gaussian"));
        let along = |axis: usize| {
            let values = eta_at(&fit, 3, &[(axis, &grid(101)), (1 - axis, &[0.5; 101])]);
            let mean = values.iter().sum::<f64>() / 101.0;
            (values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / 101.0).sqrt()
        };
        let [relevant, irrelevant] = [along(0), along(1)];
        assert!((relevant - 0.707).abs() < 0.1, "{formula}: the deviation along x is {relevant}");
        assert!(irrelevant < 0.05, "{formula}: the deviation along z is {irrelevant}");
    }
}

/// `b` and `c` have no effect, and may be nearly the same as `a`. Every default basis once had 24
/// functions, too many for 120 rows, and the error was four times that of mgcv, with or without
/// that likeness (#1680).
#[test]
fn four_smooths_find_the_two_effects_1680() {
    let truth = |a: &[f64], d: &[f64]| -> Vec<f64> {
        a.iter().zip(d).map(|(a, d)| (1.5 * a).sin() + 0.25 * d * d).collect()
    };
    for (likeness, n, most) in [(0.985_f64, 120, 0.18), (0.0, 120, 0.18), (0.985, 400, 0.09)] {
        let rest = (1.0 - likeness * likeness).sqrt();
        let mut error = 0.0;
        for seed in 0..4 {
            let mut rng = TestRng::new(seed);
            let mut sample = |n: usize| {
                let mut columns = [const { Vec::new() }; 4];
                for _ in 0..n {
                    let [a, b, c, d] = [(); 4].map(|()| 4.0 * rng.unit() - 2.0);
                    let row = [a, likeness * a + rest * b, likeness * a + rest * c, d];
                    columns.iter_mut().zip(row).for_each(|(column, value)| column.push(value));
                }
                columns
            };
            let ([a, b, c, d], new) = (sample(n), sample(600));
            let y: Vec<f64> =
                truth(&a, &d).iter().map(|mean| mean + 0.3 * rng.normal()).collect();
            let data = dataset(&[("a", &a), ("b", &b), ("c", &c), ("d", &d), ("y", &y)]);
            let fit = fit_standard("y ~ s(a) + s(b) + s(c) + s(d)", &data, &config("gaussian"));
            let at: Vec<(usize, &[f64])> = new.iter().map(Vec::as_slice).enumerate().collect();
            error += rmse(&eta_at(&fit, 5, &at), &truth(&new[0], &new[3])) / 4.0;
        }
        assert!(error <= most, "likeness {likeness}, {n} rows: the error is {error}");
    }
}

/// The null space stays linear, and the kernel is the cube of the distance: 2 (2 + s) - d = 3.
#[test]
fn a_duchon_spline_is_cubic_in_every_dimension() {
    let spec = |d: usize, options: &str| {
        let (data, names) = numbered(64 + 24 * d, d);
        let formula = format!("y ~ duchon({names}{options})");
        let spec = term_spec(&formula, &data).expect("a smooth");
        match &spec.smooth_terms[0].basis {
            SmoothBasisSpec::Duchon { spec, .. } => (spec.nullspace_order.clone(), spec.power),
            other => panic!("`{formula}` is {other:?}"),
        }
    };
    for d in [1, 2, 3, 8] {
        assert_eq!(spec(d, ""), (DuchonNullspaceOrder::Linear, (d as f64 - 1.0) / 2.0), "{d}");
    }
    for power in [0.0, 0.25] {
        let asked = spec(2, &format!(", power={power}"));
        assert_eq!(asked, (DuchonNullspaceOrder::Linear, power));
    }
}

/// With this power the kernel is r² ln r in three dimensions. The null space takes up r², so the
/// kernel changes little with the power, and so must the error.
#[test]
fn half_integer_power_in_three_dimensions_fits_as_well_as_its_neighbours() {
    let rows = cube(300, 3);
    let [a, b, c] = [0, 1, 2].map(|j| rows.iter().map(|x| 2.0 * x[j] - 1.0).collect::<Vec<f64>>());
    let wave = |x: f64| (PI * x).sin();
    let signal: Vec<f64> =
        (0..300).map(|i| 0.6 * wave(a[i]) + 0.7 * wave(b[i]) + 0.8 * wave(c[i])).collect();
    let mut rng = TestRng::new(78);
    let y: Vec<f64> = signal.iter().map(|mean| mean + 0.05 * rng.normal()).collect();
    let data = dataset(&[("a", &a), ("b", &b), ("c", &c), ("y", &y)]);
    let [below, at, above] = ["0.45", "0.5", "0.55"].map(|power| {
        let formula = format!("y ~ duchon(a, b, c, power={power})");
        let fit = fit_standard(&formula, &data, &config("gaussian"));
        rmse(&fit.design.design.dot(&fit.fit.beta).to_vec(), &signal)
    });
    assert!(at <= 1.1 * below.max(above), "the errors are {below}, {at} and {above}");
}

/// Many points of a regular grid are at the same distance from the centers chosen so far. The
/// choice was once refused when not all of them fitted into the basis.
#[test]
fn a_regular_grid_may_have_more_points_than_the_basis_has_centers_2319() {
    let [x, z] = [7, 1].map(|step| (0..49).map(|i| (i / step % 7) as f64).collect::<Vec<f64>>());
    let y: Vec<f64> = x.iter().zip(&z).map(|(x, z)| (0.3 * x).sin() + (0.2 * z).cos()).collect();
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    for term in ["tps", "duchon"] {
        for k in [8, 10, 12, 15, 20, 25, 30] {
            let formula = format!("y ~ {term}(x, z, k={k})");
            let fit = fit_standard(&formula, &data, &config("gaussian"));
            let error = rmse(&eta_at(&fit, 3, &[(0, &x), (1, &z)]), &y);
            assert!(error < 0.1, "{formula}: root mean squared error {error}");
        }
    }
}

/// With 2 (1 + 2) = 6 powers in ten dimensions the kernel has no value at its center. The
/// power of the formula was once raised without a word.
#[test]
fn a_duchon_power_that_is_too_small_is_refused_as_it_was_asked_for() {
    let (data, names) = numbered(200, 10);
    let options = "centers=40, order=0, power=2, length_scale=1";
    let error = refusal(&format!("y ~ duchon({names}, {options})"), &data);
    for part in ["pointwise kernel values", "p=1", "s=2"] {
        assert!(error.contains(part), "{error}");
    }
}

/// A kernel wider than the distance between centers once lost the columns of dense centers:
/// 54 were left of 75, and fewer of 150 (#1731). The kernel of a Duchon spline in 16 dimensions is
/// about 1e-16, which was taken for rounding.
#[test]
fn a_radial_smooth_has_as_many_columns_as_asked_for() {
    let columns = |formula: &str, data: &EncodedDataset| {
        let spec = term_spec(formula, data).expect("a smooth");
        let design = build_term_collection_design(data.values.view(), &spec).expect("a design");
        design.smooth.term_designs[0].ncols()
    };
    let rows = cube(500, 2);
    let [x, z] = [0, 1].map(|j| rows.iter().map(|row| 5.0 * row[j]).collect::<Vec<f64>>());
    let data = dataset(&[("x", &x), ("z", &z), ("y", &x)]);
    for k in [20, 50, 75, 100, 150] {
        let columns = columns(&format!("y ~ matern(x, z, k={k})"), &data);
        assert!(columns + 1 >= k && columns <= k, "k={k} gives {columns} columns");
    }
    let (data, names) = numbered(500, 16);
    let options = "centers=24, order=0, power=9, length_scale=1";
    // The constant is the intercept's.
    assert_eq!(columns(&format!("y ~ duchon({names}, {options})"), &data), 23);
}

#[test]
fn matern_options_are_checked_and_have_one_meaning() {
    let rows = cube(100, 2);
    let [x, z] = [0, 1].map(|j| rows.iter().map(|row| row[j]).collect::<Vec<f64>>());
    let data = dataset(&[("x", &x), ("z", &z), ("y", &x)]);
    let basis = |nu: &str| {
        let spec = term_spec(&format!("y ~ matern(x, nu={nu})"), &data).expect(nu);
        serde_json::to_string(&spec.smooth_terms[0].basis).expect("the basis as JSON")
    };
    for (one, other) in [("1/2", ".5"), ("3/2", "1.5"), ("5/2", "2.5")] {
        assert_eq!(basis(one), basis(other), "nu={one} is not nu={other}");
    }
    assert_ne!(basis("1/2"), basis("3/2"));
    for (term, reason) in [
        ("matern(x, length_scale=-1)", "positive"),
        ("matern(x, length_scale=0)", "positive"),
    ] {
        let result = fit_from_formula(&format!("y ~ {term}"), &data, &config("gaussian"));
        let error = result.err().expect(term);
        assert_eq!(error.error_category(), ErrorCategory::Formula, "{term}: {error}");
        assert!(error.to_string().contains(reason), "{term}: {error}");
    }
}
