//! Models of a response with three classes.

use crate::common::{Column, grid, numbers, table};
use gam::FitConfig;
use gam::families::multinomial::{
    MultinomialFitRequest, MultinomialSavedModel, fit_penalized_multinomial_formula,
    predict_multinomial_formula,
};
use gam::test_support::rng::TestRng;
use ndarray::{Array2, Axis, arr2};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Uniform};
use std::f64::consts::PI;

fn labels(classes: &[usize], names: [&str; 3]) -> Vec<String> {
    classes.iter().map(|&class| names[class].to_string()).collect()
}

fn fit(formula: &str, columns: &[Column]) -> MultinomialSavedModel {
    gam::init_parallelism();
    let (data, config) = (table(columns), FitConfig::default());
    fit_penalized_multinomial_formula(&MultinomialFitRequest::new(&data, formula, &config))
        .expect("a multinomial fit")
}

/// The probabilities of the classes for log odds against the last one.
fn softmax(odds: impl IntoIterator<Item = f64>) -> Vec<f64> {
    let weights: Vec<f64> = odds.into_iter().map(f64::exp).chain([1.0]).collect();
    let total: f64 = weights.iter().sum();
    weights.iter().map(|weight| weight / total).collect()
}

/// The intercepts and the slopes of the log odds.
const LINES: [[f64; 2]; 2] = [[0.5, -0.3], [1.2, -0.6]];

/// `n` places from -2 to 2 and a class at each.
fn sample(seed: u64, n: usize) -> (Vec<f64>, Vec<usize>) {
    let mut rng = TestRng::new(seed);
    let mut row = || {
        let x = 4.0 * rng.unit() - 2.0;
        let p = softmax([0, 1].map(|class| LINES[0][class] + LINES[1][class] * x));
        let u = rng.unit();
        (x, usize::from(u > p[0]) + usize::from(u > p[0] + p[1]))
    };
    (0..n).map(|_| row()).unzip()
}

fn farthest(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    (a - b).iter().fold(0.0, |most, gap| most.max(gap.abs()))
}

/// The model once held the places of its columns in the training table, so a table without
/// the response was read wrongly or not at all (#803).
#[test]
fn predictions_find_their_columns_by_name() {
    let (x, classes) = sample(803, 300);
    let (x, classes) = (numbers(&x), labels(&classes, ["a", "b", "c"]));
    let model = fit("y ~ x", &[("y", classes.clone()), ("x", x.clone())]);
    let predict = |columns: &[Column]| predict_multinomial_formula(&model, &table(columns));
    let alone = predict(&[("x", x.clone())]).expect("probabilities");
    assert_eq!(alone.dim(), (300, 3));
    assert!(alone.iter().all(|p| (0.0..=1.0).contains(p)));
    assert!(alone.sum_axis(Axis(1)).iter().all(|sum| (sum - 1.0).abs() < 1e-9));
    for columns in [
        [("x", x.clone()), ("y", classes.clone())],
        [("y", classes.clone()), ("x", x.clone())],
    ] {
        let other = predict(&columns).expect("probabilities");
        assert!(farthest(&alone, &other) < 1e-12, "{} first gives others", columns[0].0);
    }
    let error = predict(&[("z", x)]).expect_err("a table without x").to_string();
    assert!(error.contains("'x'"), "{error}");
}

/// The last name has the log odds 0. Each class once had smoothing of its own, and the
/// penalty was that of the log odds against the last one.
#[test]
fn the_fit_does_not_depend_on_the_names_of_the_classes_1587() {
    let new: Vec<f64> = grid(7).iter().map(|u| 3.0 * u - 1.5).collect();
    for seed in 0..4 {
        let (x, classes) = sample(seed, 900);
        let probabilities = |names: [&str; 3]| {
            let model = fit("y ~ s(x)", &[("x", numbers(&x)), ("y", labels(&classes, names))]);
            let new = table(&[("x", numbers(&new))]);
            let p = predict_multinomial_formula(&model, &new).expect("probabilities");
            // The columns are in the order of the names.
            p.select(Axis(1), &names.map(|name| usize::from(name.as_bytes()[0] - b'a')))
        };
        let first = probabilities(["a", "b", "c"]);
        for (names, limit) in
            [(["a", "b", "c"], 1e-9), (["b", "c", "a"], 1e-3), (["c", "a", "b"], 1e-3)]
        {
            let gap = farthest(&first, &probabilities(names));
            assert!(gap < limit, "seed {seed}, {names:?}: {gap}");
        }
    }
}

/// All classes have the same columns. Those of the second class once counted as copies of the
/// first and were dropped (#363). The deviance is that of the coefficients (#348).
#[test]
fn each_class_has_a_line_of_its_own() {
    let (x, classes) = sample(363, 2000);
    let names = labels(&classes, ["a", "b", "c"]);
    let model = fit("y ~ x", &[("x", numbers(&x)), ("y", names)]);
    let lines = model.coefficients_active().expect("coefficients");
    // The deviations of the estimates are about 0.07.
    assert!(farthest(&lines, &arr2(&LINES)) < 0.3, "{lines}");
    let odds = model.training_design().expect("the design").dot(&lines);
    let rows = odds.outer_iter().zip(&classes);
    let deviance: f64 = rows.map(|(odds, &class)| -2.0 * softmax(odds.to_vec())[class].ln()).sum();
    let gap = (model.deviance - deviance).abs();
    assert!(gap <= 1e-7 * deviance, "{} is not {deviance}", model.deviance);
}

/// A smooth has two penalties on the same coefficients. The degrees of freedom of a class were
/// once those of each penalty, and the names those of the terms, one for two strengths (#1544).
#[test]
fn classes_have_degrees_of_freedom_and_strengths_have_names() {
    let (x, classes) = sample(1544, 400);
    let mut rng = TestRng::new(1545);
    let z: Vec<f64> = x.iter().map(|_| rng.unit()).collect();
    let names = labels(&classes, ["a", "b", "c"]);
    let columns = [("x", numbers(&x)), ("z", numbers(&z)), ("y", names)];
    let model = fit("y ~ s(x, k=5) + s(z, k=5)", &columns);

    let strengths = &model.lambda_labels;
    for term in ["s(x, k=5)", "s(z, k=5)"] {
        let own: Vec<&String> = strengths.iter().filter(|name| name.contains(term)).collect();
        let lines = own.iter().filter(|name| name.contains("null space")).count();
        assert!(own.len() == 2 && lines == 1, "{term}: {strengths:?}");
    }
    assert_eq!(model.lambdas_per_block, [strengths.len(); 2]);
    assert_eq!(model.lambdas.len(), 2 * strengths.len());
    assert!(model.lambdas.iter().all(|value| value.is_finite() && *value >= 0.0));

    let p = model.p_per_class;
    let of_penalties = model.edf_per_penalty.as_ref().expect("degrees of freedom");
    assert_eq!(of_penalties.len(), model.lambdas.len());
    assert!(of_penalties.iter().all(|edf| (0.0..=p as f64).contains(edf)), "{of_penalties:?}");

    // The covariance times the information of the data, one block of `p` for each class.
    assert_eq!(model.separation_evidence, None, "a prior adds to the information");
    let coefficients = model.coefficients_active().expect("coefficients");
    let design = model.training_design().expect("the design");
    let mut information = Array2::<f64>::zeros((2 * p, 2 * p));
    for (row, odds) in design.outer_iter().zip(design.dot(&coefficients).outer_iter()) {
        let chance = softmax(odds.to_vec());
        for ((i, j), sum) in information.indexed_iter_mut() {
            let (a, b) = (i / p, j / p);
            let weight = chance[a] * (f64::from(u8::from(a == b)) - chance[b]);
            *sum += weight * row[i % p] * row[j % p];
        }
    }
    let influence = model.coefficient_covariance().expect("a covariance").dot(&information);
    let of_classes = model.edf_per_class.as_ref().expect("degrees of freedom");
    assert_eq!(of_classes.len(), 2);
    for (class, edf) in of_classes.iter().enumerate() {
        let expected: f64 = (class * p..(class + 1) * p).map(|i| influence[[i, i]]).sum();
        assert!((edf - expected).abs() < 1e-6, "class {class}: {edf}, not {expected}");
    }
}

/// One term is wavy and the other one straight. Each has smoothing of its own, and the wave
/// needs a larger basis than the line (#1373). The search once kept the strengths that it started
/// with, or found one for all terms (#561), so it runs from two starts here.
#[test]
fn a_wavy_and_a_straight_term_are_both_found_1373() {
    let mut rng = StdRng::seed_from_u64(0x5EED_C0DE);
    let between = |low: f64, high: f64| Uniform::new(low, high).expect("a range");
    let ranges = [between(-1.0, 1.0), between(0.0, 1.0), between(-1.5, 1.5)];
    let [mut x1, mut x2, mut x3] = [const { Vec::new() }; 3];
    let (mut classes, mut truth) = (Vec::new(), Vec::new());
    for _ in 0..200 {
        let [a, b, c] = ranges.map(|range| range.sample(&mut rng));
        let wave = 1.6 * (3.3 * PI * a).sin() + 0.8 * (2.0 * a).cos();
        let line = 1.4 * b;
        let p = softmax([0.4 + wave + 0.3 * line + 1.2 * c, -0.3 - 0.6 * wave + line - 0.7 * c]);
        let u = ranges[1].sample(&mut rng);
        classes.push(usize::from(u > p[0]) + usize::from(u > p[0] + p[1]));
        truth.extend(p);
        x1.push(a);
        x2.push(b);
        x3.push(c);
    }
    let columns = [
        ("x1", numbers(&x1)),
        ("x2", numbers(&x2)),
        ("x3", numbers(&x3)),
        ("y", labels(&classes, ["a", "b", "c"])),
    ];
    gam::init_parallelism();
    let (data, config) = (table(&columns), FitConfig::default());
    let request = MultinomialFitRequest::new(&data, "y ~ s(x1, k=12) + s(x2, k=6) + x3", &config);
    let [fitted, other] = [1.0, 50.0].map(|init_lambda| {
        let request = MultinomialFitRequest { init_lambda, ..request };
        let model = fit_penalized_multinomial_formula(&request).expect("a multinomial fit");
        let own = &model.lambdas[..model.lambdas_per_block[0]];
        let least = own.iter().copied().fold(f64::INFINITY, f64::min);
        let greatest = own.iter().copied().fold(0.0, f64::max);
        assert!(greatest > 5.0 * least, "from {init_lambda}: one strength for all, {own:?}");
        let edf = model.edf_per_class.as_ref().expect("degrees of freedom");
        let most = 0.9 * model.p_per_class as f64;
        assert!(edf.iter().all(|edf| *edf > 0.0 && *edf < most), "from {init_lambda}: {edf:?}");
        predict_multinomial_formula(&model, &data).expect("probabilities")
    });
    let gap = farthest(&fitted, &other);
    assert!(gap < 1e-3, "the two starts give probabilities that differ by {gap:e}");
    let truth = Array2::from_shape_vec((200, 3), truth).expect("three classes");
    let error = (fitted - truth).mapv(|gap| gap * gap).mean().expect("rows").sqrt();
    // With 6 functions for the wave the best possible fit misses by 0.19.
    assert!(error <= 0.10, "root mean squared error {error}");
}
