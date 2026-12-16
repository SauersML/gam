//! Models of a response with three classes.

use crate::common::grid;
use csv::StringRecord;
use gam::data::EncodedDataset;
use gam::families::multinomial::{
    MultinomialFitRequest, MultinomialSavedModel, fit_penalized_multinomial_formula,
    predict_multinomial_formula,
};
use gam::test_support::rng::TestRng;
use gam::{FitConfig, encode_recordswith_inferred_schema};
use ndarray::{Array2, Axis, arr2};

type Column<'a> = (&'a str, Vec<String>);

fn table(columns: &[Column]) -> EncodedDataset {
    let headers = columns.iter().map(|(name, _)| name.to_string()).collect();
    let rows = (0..columns[0].1.len())
        .map(|i| columns.iter().map(|(_, cells)| cells[i].as_str()).collect::<StringRecord>())
        .collect();
    encode_recordswith_inferred_schema(headers, rows).expect("a table")
}

fn numbers(values: &[f64]) -> Vec<String> {
    values.iter().map(|value| value.to_string()).collect()
}

fn labels(classes: &[usize], names: [&str; 3]) -> Vec<String> {
    classes.iter().map(|&class| names[class].to_string()).collect()
}

fn fit(formula: &str, columns: &[Column]) -> MultinomialSavedModel {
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
