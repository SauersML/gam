//! A multinomial fit takes the Jeffreys prior only where the classes separate, because the prior
//! pulls every probability towards `1/K` (#2612). A direction of a smooth about which the rows say
//! little is no separation: its penalty holds it. That was once read as one, for every smooth.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::FitConfig;
use gam_models::multinomial::{
    MultinomialFitRequest, MultinomialSavedModel, fit_penalized_multinomial_formula,
    predict_multinomial_formula,
};
use ndarray::{Array2, Axis};

const CLASSES: [&str; 3] = ["a", "b", "c"];

/// The covariates `x1` and `x2` of a row, and its class.
type Row = ([f64; 2], usize);

fn table(rows: &[Row]) -> EncodedDataset {
    let records = rows.iter().map(|([x1, x2], class)| {
        StringRecord::from(vec![x1.to_string(), x2.to_string(), CLASSES[*class].to_string()])
    });
    let names = ["x1", "x2", "y"].map(str::to_string).to_vec();
    encode_recordswith_inferred_schema(names, records.collect()).expect("a table")
}

/// The fit of `y ~ terms` to `rows`, and its probabilities of the three classes at `places`.
fn fit(terms: &str, rows: &[Row], places: &[Row]) -> (MultinomialSavedModel, Array2<f64>) {
    let (data, config) = (table(rows), FitConfig::default());
    let formula = format!("y ~ {terms}");
    let request = MultinomialFitRequest::new(&data, &formula, &config);
    let model = fit_penalized_multinomial_formula(&request)
        .unwrap_or_else(|error| panic!("{formula}: {error}"));
    let predicted = predict_multinomial_formula(&model, &table(places)).expect("probabilities");
    let columns = CLASSES.map(|class| {
        model.class_levels.iter().position(|level| level == class).expect("a class of the fit")
    });
    let predicted = predicted.select(Axis(1), &columns);
    for row in predicted.rows() {
        assert!((row.sum() - 1.0).abs() <= 1e-6, "{formula}: probabilities {row}");
        assert!(row.iter().all(|&p| 0.0 < p && p < 1.0), "{formula}: probabilities {row}");
    }
    (model, predicted)
}

/// The likeliest class and its probability.
fn likeliest(probabilities: impl IntoIterator<Item = f64>) -> (usize, f64) {
    let all = probabilities.into_iter().enumerate();
    all.max_by(|a, b| a.1.total_cmp(&b.1)).expect("three classes")
}

/// The share of `rows` whose class is the likeliest, and the average of its probability.
fn right_and_claimed(predicted: &Array2<f64>, rows: &[Row]) -> [f64; 2] {
    let (mut right, mut claimed) = (0.0, 0.0);
    for (probabilities, (_, class)) in predicted.rows().into_iter().zip(rows) {
        let (likeliest, probability) = likeliest(probabilities.iter().copied());
        right += f64::from(likeliest == *class) / rows.len() as f64;
        claimed += probability / rows.len() as f64;
    }
    [right, claimed]
}

/// The classes are drawn from probabilities between about 0.15 and 0.6. A prior here would take
/// from the likeliest class in every row, which the average of its error shows: that has a standard
/// error of 0.002, and the prior costs about 0.1 where it is taken.
#[test]
fn classes_that_do_not_separate_are_fitted_without_a_prior_2612() {
    let truth = |[x1, x2]: [f64; 2]| -> [f64; 3] {
        let size = [
            0.6 * x1 - 0.3 * x2,
            0.5 * x2 - 0.4 * x1,
            0.05 * (x1 * x1 - x2 * x2),
        ]
        .map(f64::exp);
        size.map(|one| one / size.iter().sum::<f64>())
    };
    let place = |index: usize| {
        [0.618_033_988_749_894_8, 0.414_213_562_373_095_1]
            .map(|stride| -2.0 + 4.0 * ((index as f64 * stride) % 1.0))
    };
    let mut state = 0x2612_2612_2612_2612_u64;
    let mut draw = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    let rows: Vec<Row> = (0..600)
        .map(|index| {
            let (x, draw) = (place(index), draw());
            let [a, b, _] = truth(x);
            (x, usize::from(draw >= a) + usize::from(draw >= a + b))
        })
        .collect();
    let places: Vec<Row> = (0..600).map(|index| (place(index + 100_000), 0)).collect();
    let (model, predicted) = fit("s(x1, k=6) + s(x2, k=6)", &rows, &places);
    assert_eq!(model.separation_evidence, None);

    let (mut squares, mut taken) = (0.0, 0.0);
    for (found, (x, _)) in predicted.rows().into_iter().zip(&places) {
        let truth = truth(*x);
        squares += found.iter().zip(&truth).map(|(p, q)| (p - q).powi(2)).sum::<f64>();
        let (class, probability) = likeliest(truth);
        taken += (probability - found[class]) / 600.0;
    }
    let error = (squares / 1800.0_f64).sqrt();
    eprintln!("off by {error:.4}, and {taken:+.4} taken from the likeliest class");
    assert!(error <= 0.05, "the probabilities are off by {error}");
    assert!(taken.abs() <= 0.02, "{taken} is taken from the likeliest class");
}

/// The class is a step of `x1`, but for one row in 23, so the coefficients have a maximum and it is
/// far out. Neither line has a penalty here, so nothing but the prior holds them.
#[test]
fn classes_that_nearly_separate_are_fitted_with_a_prior_2612() {
    let rows: Vec<Row> = (0..300)
        .map(|index| {
            let x1 = -3.0 + 6.0 * index as f64 / 299.0;
            let step = usize::from(x1 >= -1.0) + usize::from(x1 >= 1.0);
            ([x1, (2.7 * x1).sin()], (step + usize::from(index % 23 == 7)) % 3)
        })
        .collect();
    let lines = "linear(x1, double_penalty=false) + linear(x2, double_penalty=false)";
    let (model, predicted) = fit(lines, &rows, &rows);
    assert!(model.lambdas.is_empty(), "a penalty: {}", model.lambdas.len());
    assert!(model.separation_evidence.is_some(), "no prior");
    // The 13 rows on the wrong side can't be right.
    let [right, _] = right_and_claimed(&predicted, &rows);
    assert!(right >= 0.9, "{right} of the rows are right");
}

/// Three bands of `x1` whose edges overlap by a little. The prior once acted on the whole smooth,
/// and the fit was sure of 90 % and right in 98 % of new rows. With 120 of them the share has a
/// standard error of 0.013.
#[test]
fn a_smooth_of_classes_that_nearly_separate_is_as_right_as_it_claims_2612() {
    // The van der Corput sequence, whose next points fall between the ones before.
    let place = |index: usize| {
        let (mut left, mut share, mut half) = (index + 1, 0.0, 0.5);
        while left > 0 {
            share += half * (left % 2) as f64;
            half *= 0.5;
            left /= 2;
        }
        2.0 * share - 1.0
    };
    let rows: Vec<Row> = (0..300)
        .map(|index| {
            let x = place(index);
            let edge = if index % 7 == 0 { 0.06 } else { -0.06 };
            let class = usize::from(x >= edge - 1.0 / 3.0) + usize::from(x >= edge + 1.0 / 3.0);
            ([x, 0.0], class)
        })
        .collect();
    let (fitted, new) = rows.split_at(180);
    let (_, predicted) = fit("s(x1, k=8)", fitted, new);
    let [right, claimed] = right_and_claimed(&predicted, new);
    eprintln!("{right:.4} of the new rows are right, and {claimed:.4} is claimed");
    assert!(right >= 0.9, "{right} of the new rows are right");
    assert!((claimed - right).abs() <= 0.05, "{right} are right, and {claimed} is claimed");
}
