//! `shape=` smooths of one covariate: the fit succeeds, has the shape, and still
//! follows the data (#509, #1191, #1380, #1786, #2601, #2705).

use crate::common::{
    SHAPES, assert_shape, config, dataset, design_at, eta_at, fit_standard, grid, noisy_curve,
    spectrum,
};
use gam::matrix::LinearOperator;
use gam::test_support::rng::{Distributions, TestRng};
use gam::{FitConfig, StandardFitResult};
use gam_math::special::logistic;
use ndarray::Array1;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};
use std::f64::consts::PI;

/// Fit `y ~ s(x, <options>)`; also the linear predictor on `points` even points.
fn fit(
    [x, y]: &[Vec<f64>; 2],
    options: &str,
    config: &FitConfig,
    points: usize,
) -> (StandardFitResult, Vec<f64>) {
    let formula = format!("y ~ s(x{options})");
    let fit = fit_standard(&formula, &dataset(&[("x", x), ("y", y)]), config);
    let curve = eta_at(&fit, 2, &[(0, &grid(points))]);
    assert!(curve.iter().all(|value| value.is_finite()), "`{formula}` is not finite");
    (fit, curve)
}

fn curve(data: &[Vec<f64>; 2], options: &str, config: &FitConfig, points: usize) -> Vec<f64> {
    fit(data, options, config, points).1
}

fn range(curve: &[f64]) -> f64 {
    curve.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - curve.iter().copied().fold(f64::INFINITY, f64::min)
}

/// The free fit goes up and down by its whole range. A monotone fit has to stay up
/// at the edge where the free one is down; a constraint that is dropped does not.
#[test]
fn monotone_shapes_bind_on_a_hump() {
    let data = noisy_curve(400, 11, 0.05, |x| (PI * x).sin());
    let gaussian = FitConfig::default();
    let free = curve(&data, ", k=12", &gaussian, 101);
    let size = range(&free);
    assert!(size > 0.5, "the free fit has range {size}");
    for (shape, sign, edge) in
        [("monotone_increasing", 1.0, 100), ("monotone_decreasing", -1.0, 0)]
    {
        let against: f64 = free.windows(2).map(|w| (sign * (w[0] - w[1])).max(0.0)).sum();
        assert!(against > 0.5 * size, "the free fit is already {shape}");
        let fit = curve(&data, &format!(", k=12, shape={shape}"), &gaussian, 101);
        assert_shape(shape, &fit, size);
        assert!(range(&fit) > 0.5, "{shape}: flat, range {}", range(&fit));
        let gap = fit[edge] - free[edge];
        assert!(gap > 0.25 * size, "{shape} did not bind: gap {gap} at the edge");
    }
}

/// The truth already has the shape, so the constrained fit is as close to it as the free
/// one. The search once took the fits to the parabolas to a straight line (#1380). The level
/// belongs to the intercept and is left out.
#[test]
fn a_shape_the_data_have_costs_no_accuracy() {
    type Truth = fn(f64) -> f64;
    let cases: [(u64, &str, &str, Truth); 4] = [
        (3, "monotone_increasing", ", k=12", |x| x * x),
        (7, "convex", ", k=12", |x| x * x),
        (0, "convex", "", |x| (x - 0.5).powi(2)),
        (0, "concave", "", |x| -(x - 0.5).powi(2)),
    ];
    for (seed, shape, basis, truth) in cases {
        let data = noisy_curve(400, seed, 0.05, truth);
        let wanted: Vec<f64> = grid(101).into_iter().map(truth).collect();
        let error = |curve: &[f64]| {
            let gaps: Vec<f64> = wanted.iter().zip(curve).map(|(f, y)| y - f).collect();
            let level = gaps.iter().sum::<f64>() / 101.0;
            (gaps.iter().map(|gap| (gap - level).powi(2)).sum::<f64>() / 101.0).sqrt()
        };
        let gaussian = FitConfig::default();
        let free = curve(&data, basis, &gaussian, 101);
        let fit = curve(&data, &format!("{basis}, shape={shape}"), &gaussian, 101);
        assert_shape(shape, &fit, range(&free));
        let (free, fit) = (error(&free), error(&fit));
        assert!(free < 0.05 * range(&wanted), "the free fit misses by {free}");
        assert!(fit <= 1.10 * free, "{shape}: misses by {fit}, the free fit by {free}");
    }
}

/// Of the two penalties only one was carried over to the coordinates of the constraint. For
/// some draws the fit was then a straight line, 0.31 from the truth (#1654).
#[test]
fn convex_shape_smooth_does_not_park_in_linear_corner_at_collapsing_k() {
    let truth = |x: f64| 4.0 * (x - 0.5).powi(2);
    let mut rng = StdRng::seed_from_u64(7);
    let unit = Uniform::new(0.0_f64, 1.0).expect("a law");
    let noise = Normal::new(0.0, 0.4).expect("a law");
    let mut draw = || {
        let x = unit.sample(&mut rng);
        (x, truth(x) + noise.sample(&mut rng))
    };
    let (x, y): (Vec<f64>, Vec<f64>) = (0..100).map(|_| draw()).unzip();
    let curve = curve(&[x, y], ", k=20, shape=convex", &config("gaussian"), 201);
    assert_shape("convex", &curve, range(&curve));
    let bend = curve[0] + curve[200] - 2.0 * curve[100];
    assert!(bend > 1.0, "the curve bends by {bend}, the truth by 2");
    let gaps = grid(201).into_iter().zip(&curve).map(|(x, value)| (value - truth(x)).powi(2));
    let error = (gaps.sum::<f64>() / 201.0).sqrt();
    assert!(error < 0.12, "the curve is {error} from the truth");
}

/// These fits once stopped at a leave-one-out score that was not finite (#1191), at the
/// moments of the constrained posterior and in the correction for the smoothing
/// parameters (#2601), and they published negative variances (#2705). A shaped term also held
/// a constant of its own, so the intercept was not the mean of the response.
#[test]
fn every_shape_fits_rising_data_with_the_default_basis() {
    let gaussian = FitConfig::default();
    let mut corrected = 0;
    for data in [
        noisy_curve(400, 11, 0.05, f64::sqrt),
        noisy_curve(300, 5, 0.1, |x| 2.0 * x),
    ] {
        let size = range(&curve(&data, "", &gaussian, 201));
        assert!(size > 0.5, "the free fit has range {size}");
        for shape in SHAPES {
            let (fit, curve) = fit(&data, &format!(", shape={shape}"), &gaussian, 201);
            assert_shape(shape, &curve, size);
            let (flat, own) = (shape == "monotone_decreasing", range(&curve));
            assert!(flat || own > 0.5 * size, "{shape}: range {own}, free {size}");
            let level = fit.fit.beta[fit.design.intercept_range.start];
            let term = fit.design.design.dot(&fit.fit.beta) - level;
            let term = term.mean().expect("rows");
            assert!(term.abs() <= 1e-8 * size, "{shape}: the term has the mean {term:e}");
            let gap = level - data[1].iter().sum::<f64>() / data[1].len() as f64;
            assert!(gap.abs() <= 1e-6 * size, "{shape}: the intercept is off by {gap:e}");
            let fit = &fit.fit;
            corrected += usize::from(fit.covariance_corrected.is_some());
            let conditional = fit.covariance_conditional.as_ref().expect("a covariance");
            for covariance in std::iter::once(conditional).chain(&fit.covariance_corrected) {
                let least = covariance.diag().iter().copied().fold(f64::INFINITY, f64::min);
                assert!(least >= 0.0, "{shape}: the variance {least}");
                let scale = covariance.iter().fold(1.0_f64, |a, v| a.max(v.abs()));
                let rounding = 64.0 * covariance.nrows() as f64 * f64::EPSILON * scale;
                let (least, _) = spectrum(covariance);
                assert!(least >= -rounding, "{shape}: a covariance has the eigenvalue {least:e}");
            }
        }
    }
    assert!(corrected > 0, "no fit has a covariance corrected for the smoothing parameters");
}

/// Many zero counts take the working weights of a log link to nothing. The fit then
/// stopped at coefficients that broke the constraint and returned them. The problem
/// has a finite optimum, so a refusal is no better. The Gaussian fits show that the
/// constraint itself is right.
#[test]
fn low_counts_keep_the_shape_1786() {
    let counts = |n: usize, log_mean: fn(f64) -> f64| {
        let mut rng = TestRng::new(0);
        let x = grid(n);
        let y: Vec<f64> = x.iter().map(|&x| rng.poisson(log_mean(x).exp()) as f64).collect();
        assert!(y.iter().filter(|&&y| y == 0.0).count() >= 20, "too few zero counts");
        [x, y]
    };
    let rising = counts(200, |x| -1.0 + 2.0 * x);
    let hump = counts(120, |x| -3.0 + 3.0 * (PI * x).sin());
    for (data, basis, family) in [
        (&rising, "", "poisson"),
        (&rising, "", "gaussian"),
        (&rising, ", k=10", "poisson"),
        (&rising, ", k=10", "gaussian"),
        (&hump, ", k=15", "poisson"),
    ] {
        let options = format!("{basis}, shape=monotone_increasing");
        let fit = curve(data, &options, &config(family), 600);
        assert_shape("monotone_increasing", &fit, range(&fit));
    }
}

/// The counts fall in one step. A free smooth rings around it, the shaped one does not, also
/// when the predictor has another smooth.
#[test]
fn a_shaped_term_keeps_its_shape_beside_a_free_one() {
    for seed in [31, 32] {
        let mut rng = TestRng::new(seed);
        let [mut t, mut z, mut y] = [(); 3].map(|()| Vec::new());
        for _ in 0..800 {
            let (at, level) = (rng.unit(), rng.unit());
            let step = logistic((level - 0.5) / 0.05);
            y.push(rng.poisson((1.0 + 0.8 * (4.0 * at).sin() - 1.5 * step).exp()) as f64);
            t.push(at);
            z.push(level);
        }
        let data = dataset(&[("t", &t), ("z", &z), ("y", &y)]);
        let [free, shaped] = ["", ", shape=monotone_decreasing"].map(|options| {
            let formula = format!("y ~ s(t) + s(z{options})");
            eta_at(&fit_standard(&formula, &data, &config("poisson")), 3, &[(1, &grid(121))])
        });
        let rise = free.windows(2).map(|w| w[1] - w[0]).fold(0.0, f64::max);
        assert!(rise > 1e-3, "seed {seed}: the free smooth rises by {rise} at most");
        assert_shape("monotone_decreasing", &shaped, range(&free));
        assert!(range(&shaped) > 1.0, "seed {seed}: the shaped smooth has lost the step");
    }
}

/// Against a falling trend a rising smooth is flat, and so is a slope that can't be negative. The
/// trend stays in the residuals, and the free smooth beside it has the errors of the fit without
/// that term. The slope has no penalty: without its limit it would follow the trend, and the
/// smooth's strength would be averaged with far smaller residuals.
///
/// The two fits can choose different strengths for the free smooth, and then up to one error in twenty
/// differs by more than a tenth. The median over eight data sets does not. At the chosen strength
/// alone, without the average over all of them, the errors would be a sixth smaller.
#[test]
fn a_free_term_beside_a_flat_one_has_the_errors_of_the_fit_without_it() {
    let flat = ["s(x, shape=monotone_increasing)", "linear(x, min=0, double_penalty=false)"];
    let mut ratios: [Vec<f64>; 2] = Default::default();
    for seed in 41..49 {
        let mut rng = TestRng::new(seed);
        let [mut x, mut z, mut y] = [(); 3].map(|()| Vec::new());
        for _ in 0..200 {
            let (across, along) = (rng.unit(), rng.unit());
            y.push(0.3 * (2.0 * PI * along).sin() - 3.0 * across + 0.4 * rng.normal());
            x.push(across);
            z.push(along);
        }
        let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
        let points = [0.5, 0.05, 0.25, 0.75, 0.95];
        let errors = |formula: &str| {
            let fit = fit_standard(formula, &data, &FitConfig::default());
            let design = design_at(&fit, 3, &[(1, &points)]);
            let covariance = fit.fit.beta_covariance_corrected().expect("a corrected covariance");
            [1, 2, 3, 4].map(|point| {
                let contrast = |vector: Array1<f64>| {
                    let eta = design.apply(&vector);
                    eta[point] - eta[0]
                };
                let half: Array1<f64> =
                    covariance.columns().into_iter().map(|column| contrast(column.to_owned())).collect();
                contrast(half).sqrt()
            })
        };
        let alone = errors("y ~ s(z)");
        for (term, ratios) in flat.iter().zip(&mut ratios) {
            let beside = errors(&format!("y ~ {term} + s(z)"));
            ratios.extend(beside.iter().zip(&alone).map(|(beside, alone)| beside / alone));
        }
    }
    for (term, mut ratios) in flat.into_iter().zip(ratios) {
        ratios.sort_by(f64::total_cmp);
        let median = 0.5 * (ratios[15] + ratios[16]);
        assert!((0.97..1.03).contains(&median), "`{term}`: median {median} of {ratios:?}");
    }
}

/// The wave has convex stretches, so the constraint binds hard. Such a fit once stopped before its
/// search began, because every start was too far from stationary.
#[test]
fn a_concave_fit_of_a_wave_completes() {
    let x = grid(800);
    let y = x.iter().map(|x| (3.0 * PI * x).sin()).collect();
    let values = curve(&[x, y], ", k=12, shape=concave", &FitConfig::default(), 401);
    assert_shape("concave", &values, 2.0);
}
