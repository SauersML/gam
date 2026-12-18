//! Ordinary models that the outer search once refused. A fit is only returned with a
//! certified optimum, so most cases ask for no more than a fit.

use crate::common::covariance::{assert_corrected, assert_covariance};
use crate::common::{
    config, dataset, eta_at, fit_standard, grid, numbers, prediction_input, saved, table,
};
use gam::data::EncodedDataset;
use gam::pirls::PirlsStatus;
use gam::predict::{FittedModelPredictExt, PredictOptions, predict_table};
use gam::test_support::reference::{pearson, rmse};
use gam::test_support::rng::{Distributions, TestRng};
use gam::{FitConfig, StandardFitResult, load_csvwith_inferred_schema};
use gam_math::special::logistic;
use ndarray::{Array1, ArrayView1, Axis};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Bernoulli, Distribution, Normal, Poisson, Uniform};
use std::f64::consts::{PI, TAU};
use std::path::Path;

#[track_caller]
fn certifies(formula: &str, data: &EncodedDataset, family: &str) -> StandardFitResult {
    eprintln!("{family}: {formula}");
    let fit = fit_standard(formula, data, &config(family));
    assert!(fit.fit.reml_score().is_some_and(f64::is_finite), "`{formula}` has no criterion");
    assert!(fit.fit.beta.iter().all(|value| value.is_finite()), "`{formula}`");
    fit
}

pub(super) fn load(file: &str) -> EncodedDataset {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(file);
    load_csvwith_inferred_schema(&path).unwrap_or_else(|error| panic!("{file}: {error}"))
}

/// Training folds of small samples. In the nearly separated ones the block correction
/// multiplied a rounding error by a huge penalty, so the criterion was noise. The odds of the
/// two lines have no curvature, so its penalty grows without a limit (#3305). In the blobs the
/// directions of the correction changed places, and the criterion jumped (#3113).
#[test]
fn small_binomial_samples_certify_3239() {
    let cancer = "y ~ s(age) + s(year) + s(nodes)";
    for (file, formula) in [
        ("binom_add4_n300_fold0", "y ~ s(x0) + s(x1) + s(x2) + s(x3)"),
        ("nearsep_n200_fold0", "y ~ s(x) + s(z)"),
        ("nearsep_n200_fold2", "y ~ s(x) + s(z)"),
        ("haberman_fold2", cancer),
        ("haberman_fold4", cancer),
        ("haberman_fold0", "y ~ s(age, k=20) + s(year, k=20) + s(nodes, k=20)"),
        ("line_slope2_n200", "y ~ s(x)"),
        ("line_slope2_5_n200", "y ~ s(x)"),
        ("blobs_n21", "y ~ x + z"),
    ] {
        eprintln!("{file}");
        certifies(formula, &load(&format!("pygam_outer_certify/{file}.csv")), "binomial");
    }
}

/// The mean of an inverse Gaussian response is `1/√η`, so its likelihood ends where a predictor
/// reaches zero. A rule for the whole line never resolved the block correction there. With
/// Student noise a row far from the curve has a negative curvature. Each accelerated step that
/// was refused for it made the later steps shorter, and the search ended on a slope of 31.
#[test]
fn small_inverse_gaussian_and_student_samples_certify() {
    for (file, formula, family) in [
        ("inverse_gaussian_n100", "y ~ s(x0)", "inverse-gaussian"),
        ("student_te_n100", "y ~ te(x0, x1)", "student-t"),
    ] {
        let fit = certifies(formula, &load(&format!("pygam_outer_certify/{file}.csv")), family);
        assert!(fit.fit.log_lambdas.iter().all(|rho| rho.is_finite()), "{file}");
        assert!(fit.fit.beta_covariance_corrected().is_some(), "{file}");
        assert_covariance(&fit.fit);
    }
}

/// Three of four patients. The criterion falls without an end along one penalty, and the search
/// was refused at the limit of its range (#1561).
#[test]
fn a_penalty_that_grows_without_a_limit_certifies_1561() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/datasets/prostate.csv");
    let mut data = load_csvwith_inferred_schema(&path).expect("the patients");
    let rows: Vec<usize> = (0..data.values.nrows()).filter(|row| row % 4 != 0).collect();
    data.values = data.values.select(Axis(0), &rows);
    certifies("y ~ s(pc1, k=5) + s(pc2, k=5)", &data, "binomial");
}

/// Two groups of places. The search for the range of the kernel started far from it and took
/// more steps than it had (#1066).
#[test]
fn surfaces_over_two_groups_of_places_certify_1066() {
    let mut rng = StdRng::seed_from_u64(0x1066_2026);
    let mut columns = [const { Vec::new() }; 3];
    for _ in 0..2000 {
        let west = rng.random::<f64>() < 0.5;
        let center: [f64; 2] = if west { [-1.0, -0.7] } else { [1.0, 0.8] };
        let [a, b] = center.map(|at| at + rng.random_range(-0.9_f64..0.9));
        let odds = 0.9 * (0.8 * a).sin() + 0.6 * (0.7 * b).cos() - 0.3 * a * b;
        let hit = f64::from(rng.random::<f64>() < logistic(odds));
        columns.iter_mut().zip([a, b, hit]).for_each(|(column, value)| column.push(value));
    }
    let [a, b, y] = &columns;
    let data = dataset(&[("a", a), ("b", b), ("y", y)]);
    for centers in [12, 24] {
        certifies(&format!("y ~ matern(a, b, centers={centers})"), &data, "binomial");
    }
}

/// 2,000 counts whose rate waves over the unit square.
pub(super) fn waves_of_counts() -> EncodedDataset {
    let mut rng = StdRng::seed_from_u64(0);
    let unit = Uniform::new(0.0_f64, 1.0).expect("uniform");
    let [mut x, mut z, mut count] = [const { Vec::new() }; 3];
    for i in 0..2000 {
        x.push(unit.sample(&mut rng));
        z.push(unit.sample(&mut rng));
        let rate = (0.5 + 0.7 * (TAU * x[i]).sin() * (TAU * z[i]).cos()).exp();
        count.push(Poisson::new(rate).expect("a rate").sample(&mut rng));
    }
    dataset(&[("x", &x), ("z", &z), ("y", &count)])
}

/// The criterion is corrected for skewness along several directions. That was once a sum over a
/// grid of all of them, and a fit like this one did not end in a quarter of an hour.
#[test]
fn a_tensor_product_of_counts_certifies() {
    let fit = certifies("y ~ te(x, z, k=7)", &waves_of_counts(), "poisson");
    assert!(fit.fit.beta_covariance_corrected().is_some());
    assert_covariance(&fit.fit);
}

/// One penalty for the trends along `x`, along `z` and of both together took most of the one
/// that is there, along `x`. The error was then 0.24, and 0.17 without that penalty (#1561).
#[test]
fn a_tensor_product_keeps_the_trend_that_is_there_1561() {
    let data = load("poisson_tensor_1561.csv");
    let fit = certifies("y ~ te(x, z, k=[6, 6])", &data, "poisson");
    let fitted = fit.design.design.dot(&fit.fit.beta).mapv(f64::exp);
    let truth = data.values.column(data.column_map()["truth"]).to_vec();
    let error = rmse(&fitted.to_vec(), &truth);
    assert!(error < 0.2, "the error is {error}");
}

/// A spline that is level at both ends. Every start of its search was once refused for a
/// rounding error in that condition, and later the fit was nearly flat (#500).
#[test]
fn a_clamped_spline_follows_a_wave_500() {
    let noise = Normal::new(0.0, 0.1).expect("normal");
    let data = curve(7, 300, true, |x, rng| (TAU * x).sin() + noise.sample(rng));
    let inside: Vec<f64> = grid(101).iter().map(|u| 0.1 + 0.8 * u).collect();
    let truth: Vec<f64> = inside.iter().map(|x| (TAU * x).sin()).collect();
    let [free, clamped] = ["", ", bc=clamped"].map(|ends| {
        let fit = certifies(&format!("y ~ s(x, k=12{ends})"), &data, "gaussian");
        rmse(&eta_at(&fit, 2, &[(0, &inside)]), &truth)
    });
    assert!(clamped <= 0.1 && clamped <= 5.0 * free, "the error is {clamped}, free ends {free}");
}

/// The directions that the block correction integrates were once chosen again at every
/// step, which made the criterion jump between two values here.
#[test]
fn eight_smooths_with_a_block_correction_certify() {
    let data = load("pygam_conv_fuzz_additive/case0_binomial_n1000.csv");
    let smooths = [0, 1, 2, 3, 4, 5, 6, 7].map(|j| format!("s(x{j})")).join(" + ");
    assert_corrected(&certifies(&format!("y ~ {smooths}"), &data, "binomial").fit);
}

/// The block correction, 0.03 here, was once switched on and off along the search. The
/// search went to the edge where it switches and stopped there.
#[test]
fn double_penalties_with_a_block_correction_certify_2748() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/datasets/haberman.csv");
    let mut reader =
        csv::ReaderBuilder::new().has_headers(false).from_path(path).expect("the patients");
    let rows: Vec<[f64; 4]> = reader.deserialize().map(|row| row.expect("numbers")).collect();
    assert_eq!(rows.len(), 306);
    let scaled = |j: usize| -> Vec<f64> {
        let values: Array1<f64> = rows.iter().map(|row| row[j]).collect();
        ((&values - values.mean().expect("a mean")) / values.std(0.0)).to_vec()
    };
    let died: Vec<f64> = rows.iter().map(|row| f64::from(row[3] == 2.0)).collect();
    let (age, year, nodes) = (scaled(0), scaled(1), scaled(2));
    let data = dataset(&[("age", &age), ("year", &year), ("nodes", &nodes), ("y", &died)]);
    let smooth = |name: &str| format!("s({name}, bs=ps, knots=8, double_penalty=true)");
    for names in [&["age", "nodes"][..], &["age", "year", "nodes"][..]] {
        let smooths: Vec<String> = names.iter().map(|name| smooth(name)).collect();
        certifies(&format!("y ~ {}", smooths.join(" + ")), &data, "binomial");
    }
}

/// 2,000 people with a debt and an income in dollars, of whom about 3% do not pay.
pub(super) fn defaults(seed: u64) -> EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let unit = Uniform::new(0.0_f64, 1.0).expect("uniform");
    let normal = |mean, sd| Normal::<f64>::new(mean, sd).expect("normal");
    let debts = normal(835.0, 480.0);
    let incomes = [normal(40_000.0, 10_000.0), normal(17_500.0, 4_500.0)];
    let [mut debt, mut income, mut default] = [const { Vec::new() }; 3];
    let mut student = Vec::new();
    for _ in 0..2000 {
        let studies = unit.sample(&mut rng) < 0.3;
        let owed = debts.sample(&mut rng).max(0.0);
        income.push(incomes[usize::from(studies)].sample(&mut rng).max(700.0));
        let odds = -10.8 + 0.0057 * owed - if studies { 0.65 } else { 0.0 };
        default.push(f64::from(unit.sample(&mut rng) < logistic(odds)));
        debt.push(owed);
        student.push(if studies { "Yes" } else { "No" }.to_string());
    }
    let rare = default.iter().sum::<f64>() / 2000.0;
    assert!((0.01..0.06).contains(&rare), "seed {seed}: {rare}");
    table(&[
        ("student", student),
        ("debt", numbers(&debt)),
        ("income", numbers(&income)),
        ("y", numbers(&default)),
    ])
}

/// The two classes meet at 0.5. This was once searched without an end.
#[test]
fn a_step_has_a_mean_and_a_band() {
    let x = grid(200);
    let y: Vec<f64> = x.iter().map(|&x| f64::from(x > 0.5)).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let places = dataset(&[("x", &grid(41)), ("y", &[0.0; 41])]);
    let options = PredictOptions { level: Some(0.95), ..PredictOptions::default() };
    for firth in [false, true] {
        let model = saved("y ~ s(x)", &data, &FitConfig { firth, ..config("binomial") });
        let table = predict_table(&model, &places, &options).expect("a band");
        let [mean, lower, upper] =
            ["posterior_mean", "posterior_mean_lower", "posterior_mean_upper"]
                .map(|name| table.column(name).expect("a column"));
        for ((mean, lower), upper) in mean.iter().zip(lower).zip(upper) {
            let ordered = 0.0 <= *lower && lower <= mean && mean <= upper && *upper <= 1.0;
            assert!(ordered && 0.0 < *mean && *mean < 1.0, "firth {firth}: {lower} {mean} {upper}");
        }
        assert!(mean[4] < 0.5 && 0.5 < mean[36], "firth {firth}: {} and {}", mean[4], mean[36]);
    }
}

/// One penalty is about 1e13 here. The directions of the block correction came from the
/// whole Hessian, whose rounding error is then as large as their own curvature. Later the
/// correction had no Hessian, and the covariance none for the smoothing parameters.
#[test]
fn rare_events_certify_with_a_corrected_covariance() {
    let (additive, with_factor) =
        ("y ~ s(debt) + s(income)", "y ~ factor(student) + s(debt) + s(income)");
    for (formula, seeds) in
        [(with_factor, &[1, 2, 7, 9][..]), (additive, &[1, 2, 5, 6, 7, 9, 10][..])]
    {
        for &seed in seeds {
            eprintln!("seed {seed}");
            assert_corrected(&certifies(formula, &defaults(seed), "binomial").fit);
        }
    }
}

/// The response goes up and down with each step of both covariates, so all four penalties grow
/// without a limit. The correction for them once looked along directions that leave the range of
/// the search on both sides, and failed.
#[test]
fn two_smooths_without_a_signal_certify_with_a_corrected_covariance() {
    let x = grid(200);
    let z: Vec<f64> = (0..200).map(|i| x[73 * i % 200]).collect();
    let data = dataset(&[("x", &x), ("z", &z), ("y", &[1.0, -1.0].repeat(100))]);
    let fit = certifies("y ~ s(x) + s(z)", &data, "gaussian");
    let edf = fit.fit.edf_total().expect("the degrees of freedom");
    eprintln!("{edf} degrees of freedom, gradient {:?}", fit.fit.outer_gradient_norm);
    assert!((edf - 1.0).abs() < 0.1, "{edf} degrees of freedom");
    for value in fit.design.design.dot(&fit.fit.beta) {
        assert!(value.abs() < 0.01, "{value} is not the mean, which is 0");
    }
    let covariance = fit.fit.beta_covariance_corrected().expect("a corrected covariance");
    assert!(covariance.iter().all(|value| value.is_finite()));
}

/// 800 pairs of trials. The 60 levels of `a`, many of them with few rows, and the 8 of `b` have
/// no effect.
fn pairs_of_trials(seed: u64) -> EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).expect("normal");
    let mut numeric = [const { Vec::new() }; 5];
    let mut groups = [const { Vec::new() }; 3];
    for _ in 0..800 {
        let x = [(); 3].map(|()| normal.sample(&mut rng));
        let t = rng.random::<f64>();
        let a = (60.0 * rng.random::<f64>().powi(3)) as usize;
        let [b, c] = [8, 5].map(|levels| rng.random_range(0..levels));
        let wave = [0.3, -0.2, 0.1, 0.0, -0.15][c] * (PI * t).cos();
        let level = [0.25, -0.3, 0.1, -0.1, 0.35][c];
        let line = 0.2 + 0.35 * x[0] - 0.25 * x[1] + 0.2 * x[2];
        let chance = logistic(line + 0.8 * (TAU * t).sin() + wave + level);
        let successes = (0..2).filter(|_| rng.random::<f64>() < chance).count();
        let row = [x[0], x[1], x[2], t, 0.5 * successes as f64];
        for (column, value) in numeric.iter_mut().zip(row) {
            column.push(value);
        }
        for (column, level) in groups.iter_mut().zip([a, b, c]) {
            column.push(format!("level{level}"));
        }
    }
    let [x1, x2, x3, t, y] = numeric.map(|column| numbers(&column));
    let [a, b, c] = groups;
    let trials = numbers(&[2.0; 800]);
    table(&[
        ("x1", x1),
        ("x2", x2),
        ("x3", x3),
        ("t", t),
        ("y", y),
        ("trials", trials),
        ("a", a),
        ("b", b),
        ("c", c),
    ])
}

/// The penalties of two groups grow without a limit. The criterion still falls a little along
/// them, which was taken for negative curvature, and the search used all of its 200 steps
/// (#2412).
#[test]
fn groups_without_an_effect_certify_2412() {
    let mut without_limit = 0;
    let formula = "y ~ x1 + x2 + x3 + group(a) + group(b) + group(c) + s(t, k=6) \
                   + s(t, c, bs=fs, k=4)";
    let weighted = FitConfig { weight_column: Some("trials".to_string()), ..config("binomial") };
    for seed in 0..3 {
        let fit = fit_standard(formula, &pairs_of_trials(seed), &weighted).fit;
        let evidence = fit.convergence_evidence();
        let certificate = evidence.outer_certificate().expect("a certificate");
        let (steps, railed) = (fit.outer_iterations, &certificate.lambdas_railed);
        eprintln!("seed {seed}: {steps} steps, at their limit {railed:?}, strengths {}", fit.lambdas);
        assert!(steps < 100, "seed {seed}: {steps} steps");
        assert_ne!(certificate.hessian_psd(), Some(false), "seed {seed}: {railed:?}");
        without_limit += fit.lambdas.iter().filter(|&&strength| strength > 1e5).count();
    }
    assert!(without_limit > 0, "no penalty grew without a limit");
}

/// `n` uniform points and `respond` at each, which draws after all points are drawn.
fn curve(
    seed: u64,
    n: usize,
    sorted: bool,
    respond: impl Fn(f64, &mut StdRng) -> f64,
) -> EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let unit = Uniform::new(0.0, 1.0).expect("uniform");
    let mut x: Vec<f64> = (0..n).map(|_| unit.sample(&mut rng)).collect();
    if sorted {
        x.sort_by(f64::total_cmp);
    }
    let y: Vec<f64> = x.iter().map(|&x| respond(x, &mut rng)).collect();
    dataset(&[("x", &x), ("y", &y)])
}

fn parabola(seed: u64, sign: f64) -> EncodedDataset {
    let noise = Normal::new(0.0, 0.05).expect("normal");
    curve(seed, 400, true, |x, rng| sign * (x - 0.5) * (x - 0.5) + noise.sample(rng))
}

fn rising_chance(seed: u64) -> EncodedDataset {
    curve(seed, 2000, false, |x, rng| {
        let chance = Bernoulli::new(logistic(2.0 * x - 0.5)).expect("a chance");
        f64::from(chance.sample(rng))
    })
}

/// A trend and a wave whose size depends on the level.
fn trend_and_deviations(seed: u64) -> EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let unit = Uniform::new(0.0, 1.0).expect("uniform");
    let level = Uniform::new(0_usize, 3).expect("levels");
    let noise = Normal::new(0.0, 0.2).expect("normal");
    let (mut x, mut g, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..600 {
        let (at, level) = (unit.sample(&mut rng), level.sample(&mut rng));
        let wave = [0.5, -0.5, 0.0][level] * (TAU * at).sin();
        y.push(2.0 * at + wave + noise.sample(&mut rng));
        g.push(["A", "B", "C"][level].to_string());
        x.push(at);
    }
    table(&[("x", numbers(&x)), ("g", g), ("y", numbers(&y))])
}

/// A wave of another frequency in each of four levels.
fn four_waves(seed: u64) -> EncodedDataset {
    let mut rng = StdRng::seed_from_u64(700 + seed);
    let unit = Uniform::new(0.0, 1.0).expect("uniform");
    let noise = Normal::new(0.0, 0.08).expect("normal");
    let (mut x, mut g, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..240 {
        let (level, at) = (i / 60, unit.sample(&mut rng));
        y.push(((level as f64 + 2.0) * PI * at).sin() + noise.sample(&mut rng));
        g.push(format!("grp{level}"));
        x.push(at);
    }
    table(&[("x", numbers(&x)), ("g", g), ("y", numbers(&y))])
}

/// Knots at quantiles once turned these into refusals, and even knots did for one of the
/// seeds of the last model.
#[test]
fn both_knot_placements_certify_4024() {
    type Data = fn(u64) -> EncodedDataset;
    let models: [(&str, &str, Data); 5] = [
        ("gaussian", "s(x, shape=convex, KNOTS)", |seed| parabola(seed, 1.0)),
        ("gaussian", "s(x, shape=concave, KNOTS)", |seed| parabola(seed, -1.0)),
        ("binomial", "s(x, KNOTS)", rising_chance),
        ("gaussian", "s(x, KNOTS) + s(x, g, bs=sz, KNOTS)", trend_and_deviations),
        ("gaussian", "s(g, x, bs=sz, KNOTS)", four_waves),
    ];
    for (family, terms, data) in models {
        for seed in 0..4 {
            let data = data(seed);
            for placement in ["uniform", "quantile"] {
                eprintln!("seed {seed}");
                let terms = terms.replace("KNOTS", &format!("knot_placement={placement}"));
                certifies(&format!("y ~ {terms}"), &data, family);
            }
        }
    }
}

/// The leverage of three points far from the others is near one. The criterion had a term for
/// that without a second derivative, and the search stopped (#574).
#[test]
fn a_curve_with_three_far_points_certifies_574() {
    let near = (0..200).map(|i| -2.0 + 4.0 * f64::from(i) / 199.0);
    let x: Vec<f64> = near.chain([6.0, 6.05, -6.0]).collect();
    let wiggle = |i: usize| 0.3 * (i as f64 * 2.399_96).sin();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, x)| x.sin() + 0.1 * (3.0 * x).cos() + wiggle(i))
        .collect();
    certifies("y ~ s(x)", &dataset(&[("x", &x), ("y", &y)]), "gaussian");
}

/// The dispersion of the counts was once estimated again at every step, so the search
/// followed a moving criterion for 200 steps (#1082). The other two took many inner steps
/// where the likelihood no longer changed.
#[test]
fn well_posed_models_take_few_steps_1082() {
    let mut rng = StdRng::seed_from_u64(20_260_530);
    let unit = Uniform::new(0.0_f64, 1.0).expect("uniform");
    let [mut x, mut z, mut count] = [const { Vec::new() }; 3];
    for i in 0..200 {
        x.push(unit.sample(&mut rng));
        z.push(unit.sample(&mut rng));
        let rate = ((PI * x[i]).sin() * (PI * z[i]).cos()).exp();
        count.push(Poisson::new(rate).expect("a rate").sample(&mut rng));
    }
    let data = dataset(&[("x", &x), ("z", &z), ("y", &count)]);
    let fit = certifies("y ~ te(x, z, k=5)", &data, "negative-binomial");
    let steps = fit.fit.outer_iterations;
    assert!(steps <= 30, "{steps} outer steps for the counts");

    let mut rng = StdRng::seed_from_u64(0xB10B_C0FFEE);
    let mut draw =
        |low: f64| -> Vec<f64> { (0..2000).map(|_| rng.random_range(low..1.0)).collect() };
    let (x, a, b) = (draw(0.0), draw(-1.0), draw(-1.0));
    let waves: Vec<f64> =
        x.iter().map(|x| (TAU * x).sin() + 0.5 * (2.0 * TAU * x).cos()).collect();
    let sums: Vec<f64> = a
        .iter()
        .zip(&b)
        .map(|(a, b)| -0.4 + 1.2 * (1.5 * a).sin() + 0.8 * b * b - 0.6 * b)
        .collect();
    for (formula, odds) in [("y ~ s(x, k=8)", waves), ("y ~ s(a, k=14) + s(b, k=15)", sums)] {
        let chance: Array1<f64> = odds.iter().copied().map(logistic).collect();
        let y: Vec<f64> = chance.iter().map(|&p| f64::from(rng.random::<f64>() < p)).collect();
        let data = dataset(&[("x", &x), ("a", &a), ("b", &b), ("y", &y)]);
        let fit = certifies(formula, &data, "binomial");
        let inner = fit.fit.artifacts.pirls.as_ref().expect("the inner solution").iteration;
        let outer = fit.fit.outer_iterations;
        let status = fit.fit.convergence_evidence().inner_status();
        let fitted = fit.design.design.dot(&fit.fit.beta).mapv(logistic);
        let error = (&fitted - &chance).mapv(|gap| gap * gap).mean().expect("rows");
        eprintln!("{outer} outer and {inner} inner steps, error {error:.1e}, {status:?}");
        assert!(matches!(status, PirlsStatus::Converged | PirlsStatus::StalledAtValidMinimum));
        assert!(outer <= 50 && inner < 60, "`{formula}`: {outer} outer, {inner} inner steps");
        // The variance of an estimated chance is about 0.25 * 15 / 2000.
        assert!(error < 0.004, "`{formula}`: mean squared error {error}");
    }
}

/// The search with the Matern surface once refused step after step (#3236). The responses are
/// gamma draws of shape 5.
#[test]
fn surfaces_of_a_gamma_mean_certify_3236() {
    let data = load("gamma_surface_3236.csv");
    let mean = |row: ArrayView1<f64>| (0.8 * (3.0 * row[1]).sin() + 0.5 * row[2]).exp();
    let truth: Vec<f64> = data.values.outer_iter().map(mean).collect();
    for (terms, least) in [("te(x, z)", 0.4), ("matern(x, z)", 0.5)] {
        let fit = certifies(&format!("y ~ {terms}"), &data, "gamma");
        let fitted = fit.design.design.dot(&fit.fit.beta).mapv(f64::exp);
        let likeness = pearson(&fitted.to_vec(), &truth);
        assert!(likeness > least, "{terms}: the correlation with the truth is {likeness}");
    }
}

/// Each start of the search once used all of its 200 steps, and the fit was refused (#2817).
/// The count is that of all starts together.
#[test]
fn fifty_thousand_rows_take_less_than_200_steps_2817() {
    let mut rng = StdRng::seed_from_u64(2817);
    let unit = Uniform::new(-1.0_f64, 1.0).expect("uniform");
    let noise = Normal::new(0.0, 0.3).expect("normal");
    let mut columns = [const { Vec::new() }; 7];
    for _ in 0..50_000 {
        let x: [f64; 6] = std::array::from_fn(|_| unit.sample(&mut rng));
        let smooth = (PI * x[0]).sin() + x[1] * x[1] + 0.5 * x[2].powi(3) + (2.0 * x[3]).cos();
        let y = smooth + (PI * x[4]).sin() * x[5] + noise.sample(&mut rng);
        columns.iter_mut().zip(x.into_iter().chain([y])).for_each(|(column, v)| column.push(v));
    }
    let names = ["x1", "x2", "x3", "x4", "x5", "x6", "y"];
    let data: Vec<(&str, &[f64])> =
        names.into_iter().zip(&columns).map(|(name, column)| (name, &column[..])).collect();
    let formula = "y ~ s(x1) + s(x2) + s(x3) + s(x4) + te(x5, x6)";
    let steps = certifies(formula, &dataset(&data), "gaussian").fit.outer_iterations;
    assert!(steps < 200, "{steps} steps");
}

/// Three levels with the same curve. At the end of the search the criterion is computed in two
/// ways. They differed where the penalties are huge, and half of such samples were refused.
#[test]
fn deviations_that_are_not_there_certify() {
    for seed in 0..12 {
        let mut rng = TestRng::new(seed);
        let x: Vec<f64> = (0..120).map(|_| rng.unit()).collect();
        let g = (0..120).map(|_| format!("g{}", rng.next_u64() % 3)).collect();
        let truth: Vec<f64> = x.iter().map(|x| (6.0 * x).sin()).collect();
        let y: Vec<f64> = truth.iter().map(|truth| truth + 0.3 * rng.normal()).collect();
        let data = table(&[("x", numbers(&x)), ("g", g), ("y", numbers(&y))]);
        let fit = certifies("y ~ s(x) + s(x, g, bs=fs)", &data, "gaussian");
        let error = rmse(&fit.design.design.dot(&fit.fit.beta).to_vec(), &truth);
        assert!(error < 0.2, "seed {seed}: the error is {error}");
    }
}

/// `n` uniform points in the plane.
fn plane(rng: &mut TestRng, n: usize) -> [Vec<f64>; 2] {
    [(); 2].map(|()| (0..n).map(|_| rng.unit()).collect())
}

/// With two penalties the gradient for this bias correction once lacked a part, and a third of
/// such samples were refused. Without the correction all of them were fitted.
#[test]
fn two_smooths_with_a_bias_correction_certify() {
    let firth = FitConfig { firth: true, ..config("binomial") };
    for seed in 0..12 {
        let mut rng = TestRng::new(seed);
        let [x, z] = plane(&mut rng, 120);
        let odds = |(x, z): (&f64, &f64)| 2.0 * (5.0 * x).sin() + 1.2 * (4.0 * z).cos();
        let chance: Vec<f64> = x.iter().zip(&z).map(odds).map(logistic).collect();
        let y: Vec<f64> = chance.iter().map(|&chance| f64::from(rng.unit() < chance)).collect();
        let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
        let fit = fit_standard("y ~ s(x, k=8) + s(z, k=8)", &data, &firth);
        let fitted = fit.design.design.dot(&fit.fit.beta).mapv(logistic);
        let error = rmse(&fitted.to_vec(), &chance);
        assert!(error < 0.2, "seed {seed}: the error is {error}");
    }
}

/// Some of these fits once held two versions of their covariance, and such a model refused every
/// use.
#[test]
fn every_gamma_model_predicts() {
    for seed in 0..20 {
        let mut rng = TestRng::new(seed);
        let [x, z] = plane(&mut rng, 150);
        let mean = |x: f64, z: f64| (0.5 + 1.5 * (TAU * x).sin() + (3.0 * z).cos()).exp();
        let y: Vec<f64> =
            x.iter().zip(&z).map(|(&x, &z)| rng.gamma(2.0, mean(x, z) / 2.0)).collect();
        let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
        let model = saved("y ~ s(x) + s(z)", &data, &config("gamma"));
        let predictor = model.predictor().unwrap_or_else(|error| panic!("seed {seed}: {error}"));
        let predicted = predictor.predict_plugin_response(&prediction_input(&model, &data));
        let predicted = predicted.unwrap_or_else(|error| panic!("seed {seed}: {error}")).mean;
        let positive = predicted.iter().all(|mean| mean.is_finite() && *mean > 0.0);
        assert!(positive, "seed {seed}: {predicted}");
    }
}
