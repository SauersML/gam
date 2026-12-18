//! A saved multinomial model holds the coefficients, penalty, influence and covariances of its fit,
//! and every interval says which covariance it used.
//!
//! Each was once wrong without a word (#2612): a fit with four degrees of freedom was saved with
//! coefficients that were all 0; a model without a penalty was refused because it had none; and the
//! correction for the estimated smoothing parameters was computed and dropped, so that every band
//! was too narrow.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_math::special::logistic;
use gam_models::fit_orchestration::FitConfig;
use gam_models::multinomial::{
    InferenceCovarianceMode, MultinomialFitRequest, MultinomialIntervalDecline,
    MultinomialSavedModel, fit_penalized_multinomial_formula, predict_multinomial_formula,
    predict_multinomial_formula_with_intervals,
};
use gam_test_support::rng::TestRng;
use ndarray::{Array1, Array2};

const N: usize = 400;
const TWO: &str = "two ~ s(x1, bs='tps', k=8)";
const THREE: &str = "three ~ s(x1, bs='tps', k=8)";

/// The class probabilities for the logits of all classes but the last, whose logit is 0.
fn softmax(logits: &[f64]) -> Vec<f64> {
    let top = logits.iter().fold(0.0_f64, |top, logit| top.max(*logit));
    let mut parts: Vec<f64> = logits.iter().map(|logit| (logit - top).exp()).collect();
    parts.push((-top).exp());
    let total: f64 = parts.iter().sum();
    parts.iter().map(|part| part / total).collect()
}

/// Labels drawn from smooth probabilities, so that no class is separated: with two classes the
/// probability runs from 0.21 to 0.82 over `x1`.
fn cohort() -> EncodedDataset {
    let mut rng = TestRng::new(2612);
    let rows = (0..N).map(|_| {
        let x1 = 4.0 * rng.unit() - 2.0;
        let x2 = 4.0 * rng.unit() - 2.0;
        let odds = 0.1 + 1.4 * (std::f64::consts::TAU * (x1 / 4.0 + 0.65)).sin();
        let two = if rng.unit() < logistic(odds) { "hi" } else { "lo" };
        let logits = [0.9 * (x1 + 0.4).sin() + 0.3 * x2, 0.7 * x1.cos() - 0.3 * x2 - 0.4];
        let (p, u) = (softmax(&logits), rng.unit());
        let three = ["c0", "c1", "c2"][usize::from(u > p[0]) + usize::from(u > p[0] + p[1])];
        let coded = if two == "hi" { "0" } else { "1" };
        StringRecord::from(vec![x1.to_string(), x2.to_string(), two.into(), three.into(), coded.into()])
    });
    let names = ["x1", "x2", "two", "three", "coded"].map(str::to_string).to_vec();
    encode_recordswith_inferred_schema(names, rows.collect()).expect("the cohort")
}

fn fit(formula: &str) -> MultinomialSavedModel {
    let (data, config) = (cohort(), FitConfig::default());
    fit_penalized_multinomial_formula(&MultinomialFitRequest::new(&data, formula, &config))
        .unwrap_or_else(|error| panic!("`{formula}`: {error}"))
}

/// The probabilities of the training rows at the saved coefficients.
fn probabilities(model: &MultinomialSavedModel) -> Vec<Vec<f64>> {
    let design = model.training_design().expect("the design");
    let logits = design.dot(&model.coefficients_active().expect("the coefficients"));
    logits.rows().into_iter().map(|row| softmax(&row.to_vec())).collect()
}

#[test]
fn the_saved_coefficients_have_the_deviance_of_the_fit_2612() {
    for formula in [TWO, "two ~ x1", THREE, "three ~ x1"] {
        let model = fit(formula);
        let classes = model.training_class_index.iter().zip(&model.training_weights);
        let terms = probabilities(&model).into_iter().zip(classes);
        let implied: f64 = terms.map(|(p, (class, w))| -2.0 * w * p[*class as usize].ln()).sum();
        let reported = model.deviance;
        assert!(
            (reported - implied).abs() <= 1e-6 * reported,
            "`{formula}`: the fit reports {reported}, the saved coefficients give {implied}"
        );
    }
}

/// A model with nothing but intercepts passes the test above.
#[test]
fn a_smooth_follows_probabilities_that_change_2612() {
    for (formula, classes, least) in [(TWO, 2, 0.3), (THREE, 3, 0.2)] {
        let model = fit(formula);
        let fitted = probabilities(&model);
        let range = |class: usize| {
            let values = || fitted.iter().map(|p| p[class]);
            values().fold(0.0, f64::max) - values().fold(1.0, f64::min)
        };
        let widest = (0..classes).map(range).fold(0.0, f64::max);
        assert!(widest > least, "`{formula}`: the probabilities move by {widest} only");
        let even = 2.0 * N as f64 * f64::from(classes as u32).ln();
        assert!(model.deviance < even - 1.0, "`{formula}`: {} against {even}", model.deviance);
    }
}

/// `F = I − H⁻¹S`. The covariance is saved in the units of the data, the other two in those of the
/// fit; for these formulas that makes no difference. A smoothing parameter can run up to 1e12, so
/// each entry is held to the rounding of the products it is the sum of.
#[test]
fn the_saved_penalty_is_the_one_of_the_saved_influence_2612() {
    for (formula, penalized) in [
        ("three ~ linear(x1, double_penalty=false) + linear(x2, double_penalty=false)", false),
        ("three ~ s(x1, k=6) + s(x2, k=6)", true),
    ] {
        let model = fit(formula);
        let penalty = model.joint_penalty().expect("the penalty");
        assert_eq!(!model.lambdas.is_empty(), penalized, "`{formula}`");
        assert_eq!(penalty.iter().any(|value| *value != 0.0), penalized, "`{formula}`");
        let influence = model.coefficient_influence().expect("the influence");
        let covariance = model.coefficient_covariance().expect("the covariance");
        let gap = covariance.dot(&penalty) + influence - Array2::<f64>::eye(penalty.nrows());
        let size = covariance.mapv(f64::abs).dot(&penalty.mapv(f64::abs));
        let rounding = gap.iter().zip(&size).all(|(gap, size)| gap.abs() <= 1e-10 + 1e-14 * size);
        assert!(rounding, "`{formula}`: {gap:.2e}");
        let predicted = predict_multinomial_formula(&model, &cohort()).expect("a prediction");
        assert!(predicted.iter().all(|p| (0.0..=1.0).contains(p)), "`{formula}`");
        for row in predicted.rows() {
            assert!((row.sum() - 1.0).abs() <= 1e-6, "`{formula}`: {row}");
        }
    }
}

/// The correction adds `gᵀCg` to the variance of a probability with gradient `g`, and leaves the
/// mean as it is. The library never forms `g`.
#[test]
fn the_correction_for_smoothing_widens_the_bands_by_its_share_2612() {
    let model = fit(THREE);
    let correction = model.smoothing_correction().expect("a matrix").expect("the correction");
    let conditional = model.coefficient_covariance().expect("the covariance");
    assert_eq!(correction.dim(), conditional.dim());
    let largest = correction.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
    assert!(largest > 0.0);
    for ((i, j), value) in correction.indexed_iter() {
        assert!((value - correction[[j, i]]).abs() <= 1e-10 * largest, "({i}, {j})");
        // An average over a strength can leave a direction less variance than the optimum does, so
        // the correction alone may be negative. The corrected variance may not.
        let corrected = conditional[[i, j]] + value;
        assert!(i != j || corrected > 0.0, "the variance of coefficient {i}: {corrected}");
    }

    let design = model.training_design().expect("the design");
    let bands = |mode| {
        let shown = model.predict_probabilities_with_se_in_mode(design.view(), mode);
        let (mean, errors) = shown.expect("the bands");
        let errors: Vec<Array1<f64>> =
            errors.into_iter().collect::<Result<_, _>>().expect("a standard error in each row");
        (mean, errors)
    };
    let (mean, narrow) = bands(InferenceCovarianceMode::Conditional);
    let (same, wide) = bands(InferenceCovarianceMode::SmoothingCorrected);
    assert_eq!(mean, same);

    let width = model.p_per_class;
    let mut wider = 0;
    for (row, p) in probabilities(&model).iter().enumerate() {
        for class in 0..p.len() {
            let gradient = Array1::from_shape_fn(correction.nrows(), |at| {
                let (other, column) = (at / width, at % width);
                let own = f64::from(u8::from(class == other));
                p[class] * (own - p[other]) * design[[row, column]]
            });
            let share = gradient.dot(&correction.dot(&gradient));
            let (without, with) = (narrow[row][class].powi(2), wide[row][class].powi(2));
            assert!(
                (with - without - share).abs() <= 1e-11 * with,
                "row {row}, class {class}: {without} and {share} do not add up to {with}"
            );
            wider += usize::from(with > without);
        }
    }
    assert!(2 * wider > 3 * N, "the correction reached {wider} of {} bands", 3 * N);
}

#[test]
fn a_correction_that_a_model_does_not_have_is_refused_2612() {
    let mut model = fit(THREE);
    model.smoothing_correction_flat = None;
    let design = model.training_design().expect("the design");
    let mode = InferenceCovarianceMode::SmoothingCorrected;
    let error = model.predict_probabilities_with_se_in_mode(design.view(), mode);
    assert!(error.is_err(), "narrower bands than asked for, without a word");
    let shown = predict_multinomial_formula_with_intervals(&model, &cohort(), 0.95);
    let source = shown.expect("intervals without the correction").covariance_source;
    assert_eq!(source, InferenceCovarianceMode::Conditional);
}

/// The probabilities of a row are integrals whose sum misses 1 by a measured amount. A row has an
/// interval at level `1 − α` exactly when that amount is at most `α` (#1082).
#[test]
fn a_row_with_too_much_missing_mass_has_no_interval_1082() {
    let (model, data) = (fit(THREE), cohort());
    let means = predict_multinomial_formula(&model, &data).expect("the means");
    let intervals = |alpha: f64| {
        predict_multinomial_formula_with_intervals(&model, &data, 1.0 - alpha).expect("intervals")
    };
    let worst = intervals(0.05).mass_defect.iter().fold(0.0_f64, |most, gap| most.max(*gap));
    assert!(worst > 0.0 && worst < 0.5, "the largest missing mass is {worst}");
    for asked in [0.5 * worst, 2.0 * worst] {
        let shown = intervals(asked);
        assert_eq!(shown.mean, means);
        // The level is rounded, so this is not quite the number asked for.
        let alpha = 1.0 - shown.level;
        for (row, decline) in shown.declined.iter().enumerate() {
            let missing = shown.mass_defect[row];
            let ends = [shown.mean_lower.row(row), shown.mean_upper.row(row)];
            match decline {
                Some(MultinomialIntervalDecline::MassDefectExceedsAlpha {
                    mass_defect,
                    alpha: judged_at,
                }) => {
                    assert!(missing > alpha, "row {row}: {missing} is within {alpha}");
                    assert_eq!((*mass_defect, *judged_at), (missing, alpha));
                    assert!(ends.iter().all(|end| end.iter().all(|value| value.is_nan())));
                    assert!(shown.standard_error.row(row).iter().all(|value| value.is_nan()));
                }
                Some(other) => panic!("row {row} has another reason: {other:?}"),
                None => {
                    assert!(missing <= alpha, "row {row}: {missing} exceeds {alpha}");
                    assert!(ends.iter().all(|end| end.iter().all(|value| value.is_finite())));
                }
            }
        }
        let declined = shown.declined.iter().flatten().count();
        if asked < worst {
            assert!((1..N).contains(&declined), "{declined} rows without an interval");
        } else {
            assert_eq!(declined, 0);
        }
    }
}

/// A column of zeros and ones names the classes "0" and "1", and the fit is that of the same rows
/// with words for them.
#[test]
fn a_response_of_zeros_and_ones_has_two_classes() {
    let coded = fit(&TWO.replace("two", "coded"));
    assert_eq!(coded.class_levels, ["0", "1"]);
    assert_eq!(coded.coefficients_flat, fit(TWO).coefficients_flat);
}
