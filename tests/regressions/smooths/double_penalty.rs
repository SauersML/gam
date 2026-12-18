//! `s(x)` has a second penalty, on the line that its first one leaves free. It has to remove
//! what the data do not support, and to leave the rest as it is.

use crate::common::{config, dataset, eta_at, fit_standard, grid};
use gam::matrix::LinearOperator;
use gam::test_support::reference::rmse;
use gam::test_support::rng::{Distributions, TestRng};
use gam::StandardFitResult;
use gam_solve::estimate::{SummaryBlockOffset, smooth_term_summary_rows};
use ndarray::Axis;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, StandardNormal, Uniform};
use statrs::distribution::{ContinuousCDF, StudentsT};
use std::f64::consts::TAU;

/// Two uniform covariates, and `truth` of the first one with noise.
fn one_of_two(seed: u64, truth: fn(f64) -> f64) -> [Vec<f64>; 3] {
    let mut rng = StdRng::seed_from_u64(seed);
    let unit = Uniform::new(0.0_f64, 1.0).expect("a range");
    let noise = Normal::new(0.0, 0.3).expect("a deviation");
    let mut columns = [const { Vec::new() }; 3];
    for _ in 0..800 {
        let (x, z) = (unit.sample(&mut rng), unit.sample(&mut rng));
        let row = [x, z, truth(x) + noise.sample(&mut rng)];
        columns.iter_mut().zip(row).for_each(|(column, value)| column.push(value));
    }
    columns
}

/// The fits of `y ~ s(x) + s(z)` with and without the second penalties.
fn both([x, z, y]: &[Vec<f64>; 3]) -> [StandardFitResult; 2] {
    let data = dataset(&[("x", x), ("z", z), ("y", y)]);
    ["y ~ s(x) + s(z)", "y ~ s(x, double_penalty=False) + s(z, double_penalty=False)"]
        .map(|formula| fit_standard(formula, &data, &config("gaussian")))
}

/// The degrees of freedom of the smooth of `covariate`.
fn edf(fit: &StandardFitResult, covariate: &str) -> f64 {
    let rows = smooth_term_summary_rows(&fit.design, &fit.fit, SummaryBlockOffset::default());
    rows.iter().find(|row| row.name.contains(covariate)).expect("a smooth").edf
}

fn fitted(fit: &StandardFitResult) -> Vec<f64> {
    fit.design.design.apply(&fit.fit.beta).to_vec()
}

/// The slope of the straight line through the fit.
fn slope(fit: &StandardFitResult, x: &[f64]) -> f64 {
    let center = x.iter().sum::<f64>() / x.len() as f64;
    let sum = |values: &[f64]| x.iter().zip(values).map(|(x, v)| (x - center) * v).sum::<f64>();
    sum(&fitted(fit)) / sum(x)
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The mean and `sign` times the width of its one-sided confidence interval.
fn bound(values: &[f64], sign: f64) -> f64 {
    let (n, center) = (values.len() as f64, mean(values));
    let variance = values.iter().map(|v| (v - center).powi(2)).sum::<f64>() / (n - 1.0);
    let quantile = StudentsT::new(0.0, 1.0, n - 1.0).expect("two values").inverse_cdf(0.995);
    center + sign * quantile * (variance / n).sqrt()
}

/// Without the second penalty the line of `s(z)` is free, which is one degree of freedom. The
/// fit without `s(z)` is the limit for endless penalties, so its criterion is never lower.
/// The search once ended short of that limit (#1266).
#[test]
fn a_smooth_without_a_signal_is_removed_1266() {
    let (mut with, mut without, mut signal) = (Vec::new(), Vec::new(), Vec::new());
    let (mut removed, mut kept) = (0, 0);
    for seed in 200..241 {
        let columns = one_of_two(seed, |x| (6.0 * x).sin());
        let [full, single] = both(&columns);
        with.push(edf(&full, "z"));
        without.push(edf(&single, "z"));
        signal.push(edf(&full, "x"));
        if seed >= 220 {
            continue;
        }
        let data = dataset(&[("x", &columns[0]), ("y", &columns[2])]);
        let reduced = fit_standard("y ~ s(x)", &data, &config("gaussian"));
        let [a, b] = [&full, &reduced].map(|fit| {
            let gradient = fit.fit.outer_gradient_norm.expect("the gradient at the end");
            (fit.fit.reml_score().expect("the criterion"), gradient)
        });
        // Towards the limit the criterion falls like `exp(−ρ)`, so what is left of it is at
        // most its derivative, for each penalty.
        let left = (full.fit.log_lambdas.len() as f64).sqrt() * (a.1 + b.1);
        let band = left + f64::EPSILON.sqrt() * (1.0 + a.0.abs().max(b.0.abs()));
        assert!(a.0 - b.0 <= band, "seed {seed}: {} is above {} without s(z)", a.0, b.0);
        if a.0 - b.0 < -band { kept += 1 } else { removed += 1 }
    }
    assert!(removed > 0 && kept > 0, "{removed} removed, {kept} kept");
    assert!(mean(&signal) > 2.5, "the wave has {signal:?}");
    let less: Vec<f64> = without.iter().zip(&with).map(|(a, b)| a - b).collect();
    assert!(bound(&with, 1.0) < 1.0, "s(z) has {with:?}");
    assert!(bound(&without, 1.0) >= 1.0, "s(z) has {without:?} without the second penalty");
    assert!(bound(&less, -1.0) > 0.0, "the second penalty takes {less:?}");
}

/// The line of `s(x)` has a signal here and that of `s(z)` has none.
#[test]
fn only_the_line_without_a_signal_is_removed_1266() {
    let (mut slopes, mut less) = (Vec::new(), Vec::new());
    for seed in 300..305 {
        let columns = one_of_two(seed, |x| 2.0 + 3.0 * x);
        let [full, single] = both(&columns);
        slopes.push(slope(&full, &columns[0]));
        less.push(edf(&single, "z") - edf(&full, "z"));
    }
    assert!((mean(&slopes) - 3.0).abs() < 0.4, "the slopes are {slopes:?}, not 3");
    assert!(mean(&less) > 0.5, "the second penalty takes {less:?}");
}

/// The search once stopped on a flat shelf far from the optimum, in 5 of these 16 samples.
#[test]
fn a_clear_slope_is_kept_1371() {
    let unit = Uniform::new(0.0_f64, 1.0).expect("a range");
    let noise = Normal::new(0.0, 0.15).expect("a deviation");
    for seed in 7000..7016 {
        let mut rng = StdRng::seed_from_u64(seed);
        let (x, y): (Vec<f64>, Vec<f64>) = (0..800)
            .map(|_| {
                let x = unit.sample(&mut rng);
                (x, 2.0 + 3.0 * x + noise.sample(&mut rng))
            })
            .unzip();
        let fit = fit_standard("y ~ s(x)", &dataset(&[("x", &x), ("y", &y)]), &config("gaussian"));
        let slope = slope(&fit, &x);
        assert!((slope - 3.0).abs() < 0.3, "seed {seed}: the slope is {slope}, not 3");
    }
}

/// The fit of a line has its error, and is the one without the second penalty. A limit on that
/// penalty once kept the slope small, and the first one let waves in for it (#1266).
#[test]
fn a_line_is_fitted_as_without_the_second_penalty_1266() {
    let noise = Normal::new(0.0, 0.15).expect("a deviation");
    let x: Vec<f64> = (0..800).map(|i| f64::from(i) / 799.0).collect();
    // The values of the fit and their deviations.
    let curve = |fit: StandardFitResult| -> Vec<(f64, f64)> {
        let design = fit.design.design.to_dense();
        let covariance = fit.fit.covariance_conditional.as_ref().expect("a covariance");
        let variances = (design.dot(covariance) * &design).sum_axis(Axis(1));
        fitted(&fit).into_iter().zip(variances.mapv(f64::sqrt)).collect()
    };
    for seed in 0..5 {
        let mut rng = StdRng::seed_from_u64(seed);
        let y: Vec<f64> = x.iter().map(|x| 2.0 + 3.0 * x + noise.sample(&mut rng)).collect();
        let data = dataset(&[("x", &x), ("y", &y)]);
        let [with, without] = ["True", "False"].map(|value| {
            let formula = format!("y ~ s(x, k=20, bs=ps, double_penalty={value})");
            curve(fit_standard(&formula, &data, &config("gaussian")))
        });
        for ((x, (value, sd)), (other, _)) in x.iter().zip(with).zip(without) {
            let off = (value - 2.0 - 3.0 * x).abs() / sd;
            assert!(off <= 4.0, "seed {seed}: {off} deviations from the line at {x}");
            let apart = (value - other).abs() / sd;
            assert!(apart <= 1.0, "seed {seed}: {apart} deviations between the fits at {x}");
        }
    }
}

/// A thin plate once spent five degrees of freedom on a line (#1271).
#[test]
fn a_thin_plate_without_the_second_penalty_fits_a_line_by_a_line_1271() {
    let x = grid(800);
    let edfs = [0, 1, 2, 3, 4].map(|seed| {
        let mut rng = TestRng::new(seed);
        let y: Vec<f64> = x.iter().map(|x| 2.0 + 3.0 * x + 0.15 * rng.normal()).collect();
        let formula = "y ~ s(x, k=20, bs=tps, double_penalty=false)";
        let fit = fit_standard(formula, &dataset(&[("x", &x), ("y", &y)]), &config("gaussian"));
        fit.fit.edf_total().expect("the degrees of freedom")
    });
    assert!(mean(&edfs) <= 3.0, "a line has {edfs:?} degrees of freedom");
}

/// The ends of the wave are equal, so it has no mean slope to charge. The second penalty was
/// once on a line through the whole curve, and made the error a quarter larger.
#[test]
fn a_wave_between_equal_ends_keeps_its_height() {
    let at = grid(101);
    let rate = |x: f64| (1.5 * (2.0 * TAU * x).sin() - 1.5).exp();
    let mut squares = [0.0; 2];
    for seed in 0..5 {
        let mut rng = TestRng::new(seed);
        let x: Vec<f64> = (0..500).map(|_| rng.unit()).collect();
        let y: Vec<f64> = x.iter().map(|&x| rng.poisson(rate(x)) as f64).collect();
        let data = dataset(&[("x", &x), ("y", &y)]);
        for (sum, term) in squares.iter_mut().zip(["s(x)", "s(x, double_penalty=false)"]) {
            let fit = fit_standard(&format!("y ~ {term}"), &data, &config("poisson"));
            let found = eta_at(&fit, 2, &[(0, &at)]);
            let missed = found.iter().zip(&at).map(|(eta, &x)| (eta.exp() - rate(x)).powi(2));
            *sum += missed.sum::<f64>();
        }
    }
    eprintln!("the squared errors with and without the second penalty: {squares:?}");
    assert!(squares[0] < 1.1 * squares[1], "{squares:?}");
}

/// With a Tweedie law the fit was 2.4 times too high at the right end, and its error twice that of
/// a cubic regression spline or of the fit without the second penalty (#1477). Some fits used
/// nearly every function of the basis (#1426).
#[test]
fn a_tweedie_mean_is_recovered_up_to_its_ends_1477() {
    let truth = |x: f64| (0.9 * (TAU * x).sin() + 0.4).exp();
    let at = grid(101);
    let means: Vec<f64> = at.iter().map(|&x| truth(x)).collect();
    let mut errors = [const { Vec::new() }; 2];
    for seed in 481_001..=481_006 {
        let mut rng = TestRng::new(seed);
        let (x, y): (Vec<f64>, Vec<f64>) = (0..600)
            .map(|_| {
                let x = rng.unit();
                (x, rng.tweedie(truth(x), 1.5, 0.6))
            })
            .unzip();
        let data = dataset(&[("x", &x), ("y", &y)]);
        let [both, one, cubic] = ["bs=ps", "bs=ps, double_penalty=false", "bs=cr"].map(|basis| {
            let formula = format!("y ~ s(x, k=10, {basis})");
            let fit = fit_standard(&formula, &data, &config("tweedie(p=1.5)"));
            let found = eta_at(&fit, 2, &[(0, &at)]);
            let found: Vec<f64> = found.iter().map(|eta| eta.exp()).collect();
            let edf = fit.fit.edf_total().expect("the degrees of freedom");
            (rmse(&found, &means), found[100] / means[100], edf)
        });
        for (_, end, _) in [both, one] {
            assert!((0.55..1.6).contains(&end), "seed {seed}: {end} times the mean at the end");
        }
        let (error, _, edf) = both;
        let least = f64::min(1.8 * cubic.0, 1.5 * one.0);
        assert!(error <= least, "seed {seed}: an error of {error}, not {} or {}", cubic.0, one.0);
        assert!(edf < 8.5 && edf <= one.2 + 1.5, "seed {seed}: {edf} degrees, {} with one", one.2);
        errors[0].push(error);
        errors[1].push(cubic.0);
    }
    let worse = errors[0].iter().zip(&errors[1]).filter(|(both, cubic)| both > cubic).count();
    assert!(worse <= 3, "worse than the cubic regression spline in {worse} of 6: {errors:?}");
    let [middle, cubic] = errors.map(|mut errors| {
        errors.sort_by(f64::total_cmp);
        errors[3]
    });
    assert!(middle <= 1.4 * cubic, "a middle error of {middle}, not {cubic}");
    let height = truth(0.25) - truth(0.75);
    assert!(middle <= 0.3 * height, "a middle error of {middle} for a wave of {height}");
}

/// The ranks of the values, as even points from 0 to 1.
pub(crate) fn rank_to_unit(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    let mut ranks = vec![0.0; values.len()];
    for (rank, i) in order.into_iter().enumerate() {
        ranks[i] = (rank as f64 + 0.5) / values.len() as f64;
    }
    ranks
}

/// Two covariates with a correlation of 0.9 share their line, and the criterion is flat when
/// one smooth gives it to the other. The search once removed one of them, with an error of 2
/// to 5 times that without the second penalties. In the last two samples it had found the
/// optimum, and returned the flat corner when its steps ran out (#1476).
#[test]
fn two_correlated_smooths_both_stay_1476() {
    let (mut ratios, mut edfs) = (Vec::new(), [Vec::new(), Vec::new()]);
    let seeds = [11, 12, 13, 14, 15, 16, 20, 21].map(|k| 1_476_000 + k);
    for seed in seeds {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut normal = || -> f64 { StandardNormal.sample(&mut rng) };
        let (a, b): (Vec<f64>, Vec<f64>) = (0..400)
            .map(|_| (normal(), normal()))
            .map(|(a, b)| (a, 0.9 * a + (1.0 - 0.9_f64 * 0.9).sqrt() * b))
            .unzip();
        let (x, z) = (rank_to_unit(&a), rank_to_unit(&b));
        let center = z.iter().map(|z| z * z).sum::<f64>() / 400.0;
        let truth: Vec<f64> =
            x.iter().zip(&z).map(|(x, z)| (TAU * x).sin() + (z * z - center)).collect();
        let y = truth.iter().map(|truth| truth + 0.3 * normal()).collect();
        let fits = both(&[x, z, y]);
        let [with, without] = [&fits[0], &fits[1]].map(|fit| rmse(&fitted(fit), &truth));
        ratios.push(with / without);
        for (edfs, covariate) in edfs.iter_mut().zip(["x", "z"]) {
            edfs.push(edf(&fits[0], covariate));
        }
        let greatest = fits[0].fit.lambdas.iter().fold(0.0_f64, |a, b| a.max(*b));
        assert!(greatest < 1e10, "seed {seed}: a penalty has the factor {greatest:e}");
    }
    for edfs in &edfs {
        assert!(edfs.iter().all(|edf| *edf > 1.0) && mean(edfs) > 2.0, "{edfs:?}");
    }
    ratios.sort_by(f64::total_cmp);
    assert!(ratios[3] + ratios[4] <= 2.0 * 1.15, "the ratios of the errors are {ratios:?}");
    assert!(ratios[7] <= 1.35, "the ratios of the errors are {ratios:?}");
}

/// Ten penalties, and at 30 rows more functions than data. The search once took 850,000 steps
/// (#1089).
#[test]
fn five_smooths_of_thirty_rows_end_1089() {
    for n in [30, 120] {
        let mut rng = StdRng::seed_from_u64(1089);
        let unit = Uniform::new(0.0_f64, 1.0).expect("a range");
        let noise = Normal::new(0.0, 0.1).expect("a deviation");
        let mut columns = [const { Vec::new() }; 6];
        for _ in 0..n {
            let x = [(); 5].map(|()| unit.sample(&mut rng));
            let waves = (1.3 * x[0]).sin() + (0.4 * x[3]).cos();
            let truth = waves + 0.5 * x[1] * x[1] - 0.7 * x[2] + 0.2 * (x[4] - 0.5).abs();
            let y = truth + noise.sample(&mut rng);
            columns.iter_mut().zip(x.into_iter().chain([y])).for_each(|(c, v)| c.push(v));
        }
        let names = ["x0", "x1", "x2", "x3", "x4", "y"];
        let named: Vec<(&str, &[f64])> =
            names.into_iter().zip(columns.iter().map(Vec::as_slice)).collect();
        let smooth = |x| format!("s({x}, bs=ps, knots=7, double_penalty=true)");
        let smooths = names[..5].iter().map(smooth).collect::<Vec<_>>().join(" + ");
        let fit = fit_standard(&format!("y ~ {smooths}"), &dataset(&named), &config("gaussian"));
        let steps = fit.fit.outer_iterations;
        assert!(steps <= 200, "{n} rows: {steps} steps");
    }
}
