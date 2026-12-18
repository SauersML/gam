//! The law that a transformation fit gives a response beyond the ones it has seen, where 2 % of the
//! probability of this lognormal sample lies (#2600). The transformation once went on there with a
//! slope of 1e-8, and its inverse stopped at the end of the data, so all far quantiles were one
//! number. The tests hold the model to itself, and luck has no part in them.

use super::transformation_normal_scores::{lognormal, scores};
use crate::common::dataset;
use gam::data::EncodedDataset;
use gam::generative::sampleobservation_seeded_replicates;
use gam::inference::model::FittedModel;
use gam::predict::input::build_transformation_normal_quantile_grid;
use gam::predict::{
    InferenceCovarianceMode, PredictOptions, generative_spec_for_saved_model, predict_table,
};
use gam::transformation_normal::CtnTransformTable;
use gam_math::probability::{normal_cdf, normal_pdf, standard_normal_quantile};
use ndarray::{Array1, array};

fn responses(y: &[f64]) -> EncodedDataset {
    dataset(&[("y", y)])
}

/// The transformation, with its inverse. Without a covariate all rows have the same one.
fn law(model: &FittedModel) -> CtnTransformTable {
    let (row, headers) = (responses(&[1.0]), model.training_headers.as_ref());
    let columns = row.column_map();
    let zero = Array1::zeros(1);
    build_transformation_normal_quantile_grid(model, row.values.view(), &columns, headers, &zero)
        .expect("the transformation")
        .table
}

/// The first and the last knot. The data end there.
fn ends(law: &CtnTransformTable) -> [f64; 2] {
    let knots = law.knots();
    [knots[0], knots[knots.len() - 1]]
}

/// With a fixed floor of 1e-8 per unit under its slope, the transformation of a response with a
/// spread of 1e9 was mostly that floor.
#[test]
fn the_scores_do_not_depend_on_the_unit_of_the_response() {
    let in_units_of = |unit: f64| {
        let (_, data, model) = lognormal(unit);
        scores(&model, &data)
    };
    let reference = in_units_of(1.0);
    for unit in [1e-9, 1e9] {
        let gap = (in_units_of(unit) - &reference).iter().fold(0.0_f64, |m, d| m.max(d.abs()));
        assert!(gap < 1e-10, "in units of {unit:e} a score moves by {gap:e}");
    }
}

#[test]
fn a_quantile_beyond_the_data_has_its_level_2600() {
    let (_, _, model) = lognormal(1.0);
    let law = law(&model);
    let [below, above] = ends(&law).map(|end| law.evaluate(0, end));
    let outside = normal_cdf(below) + normal_cdf(-above);
    assert!(outside > 1e-3, "only {outside} of the probability is beyond the data");
    let levels: Vec<f64> = (-32..=32).map(|step| 0.125 * f64::from(step)).collect();
    let quantiles: Vec<f64> = levels.iter().map(|&level| law.invert(0, level)).collect();
    for (score, level) in scores(&model, &responses(&quantiles)).iter().zip(&levels) {
        assert!((score - level).abs() < 1e-10, "the quantile of {level} has the score {score}");
    }
}

/// So the last millionth is no further away than the data are wide. With the slope of 1e-8 it was
/// ten million times as far.
#[test]
fn the_transformation_goes_on_beyond_the_data_as_it_ended_2600() {
    let (_, _, model) = lognormal(1.0);
    let [first, last] = ends(&law(&model));
    let width = last - first;
    for (end, inward) in [(first, 1e-6 * width), (last, -1e-6 * width)] {
        let places = [2.0, 1.0, -1.0, -2.0].map(|steps| end + steps * inward);
        let s = scores(&model, &responses(&places));
        let [inside, outside] = [s[0] - s[1], s[2] - s[3]].map(|rise| rise / inward);
        assert!(inside > 1e-3, "at {end} the slope is {inside}");
        assert!((outside / inside - 1.0).abs() < 1e-3, "at {end}: {inside}, then {outside}");
    }
    let score = scores(&model, &responses(&[last + width]))[0];
    let millionth = -standard_normal_quantile(1e-6).expect("a level");
    assert!(score > millionth, "at {} the score is only {score}", last + width);
}

/// The scores of draws are standard normal. A draw beyond the data once became the end of the data,
/// which had 2 % of them.
#[test]
fn draws_have_the_law_of_the_model_2600() {
    let (_, data, model) = lognormal(1.0);
    let rows = responses(&data.values.column(0).to_vec()[..64]);
    let spec = generative_spec_for_saved_model(&model, &rows).expect("the law of each row");
    let draws = sampleobservation_seeded_replicates(&spec, 0, 400, 0x2600_D7A).expect("draws");
    assert_eq!(draws.dim(), (400, 64));
    let draws: Vec<f64> = draws.iter().copied().collect();
    let ends = ends(&law(&model));
    assert!(!draws.iter().any(|draw| ends.contains(draw)), "a draw is at an end of the data");

    let mut levels = scores(&model, &responses(&draws)).mapv(normal_cdf).to_vec();
    levels.sort_by(f64::total_cmp);
    let n = levels.len() as f64;
    let share = |rank: usize| (rank as f64 + 0.5) / n;
    let distance = levels.iter().enumerate().fold(0.5 / n, |most, (rank, level)| {
        most.max((level - share(rank)).abs() + 0.5 / n)
    });
    // The distance is larger than this in one of a thousand samples.
    let limit = 1.95 / n.sqrt();
    assert!(distance < limit, "the levels are {distance} from uniform, over {limit}");
}

/// The coefficients have an error, which widens the band: with the variance `s²` of the
/// transformation at its end, an end has the score `z √(1 + s²)`. Three levels have their ends
/// inside the data, beyond them, and beyond `z = 4`, where a table of quantiles once stopped.
#[test]
fn a_band_for_a_response_ends_at_the_quantiles_of_its_level_2600() {
    let (_, _, model) = lognormal(1.0);
    let law = law(&model);
    // Without a covariate the coordinates of a row are the coefficients.
    let chart = model.transformation_chart.as_ref().expect("the basis of the transformation");
    let fit = model.unified().expect("a fit");
    let covariance = fit.beta_covariance().expect("a covariance");
    let widened = |z: f64| {
        (0..2).fold(z, |score, _| {
            let (basis, _) = chart.bases_at(array![law.invert(0, score)].view()).expect("a row");
            z * (1.0 + basis.row(0).dot(&covariance.dot(&basis.row(0)))).sqrt()
        })
    };
    for level in [0.95, 0.9995, 0.999_999] {
        let options = PredictOptions {
            level: Some(level),
            observation_interval: true,
            ..PredictOptions::default()
        };
        let band = predict_table(&model, &responses(&[1.0]), &options).expect("a band");
        let z = standard_normal_quantile(0.5 * (1.0 + level)).expect("a level");
        for (name, z) in [("observation_lower", -z), ("observation_upper", z)] {
            let score = law.evaluate(0, band.column(name).expect("an end")[0]);
            let wanted = widened(z);
            assert!(wanted.abs() > z.abs(), "{name} at {level}: no error widens {z}");
            assert!((score - wanted).abs() <= 1e-9, "{name} at {level}: {score}, not {wanted}");
        }
    }
}

/// `mean_plugin` is the mean of the law at the fitted coefficients, and `mean` the one over their
/// posterior. The fit knows no error of the mean, so it reports none, and refuses a band for it.
#[test]
fn a_prediction_has_the_mean_of_the_law_and_a_band_for_a_response() {
    let (_, _, model) = lognormal(1.0);
    let rows = responses(&[1.0, 2.0, 3.0]);
    let predict = |level: Option<f64>, observation_interval: bool| {
        let options = PredictOptions { level, observation_interval, ..PredictOptions::default() };
        predict_table(&model, &rows, &options)
    };
    let point = predict(None, false).expect("a prediction");
    let [mean, at_the_fit] =
        ["mean", "mean_plugin"].map(|name| point.column(name).expect("a mean").to_vec());
    let (law, step) = (law(&model), 0.005);
    let part = |i: i32| {
        let z = step * f64::from(i);
        law.invert(0, z) * normal_pdf(z) * step
    };
    let wanted = (-2000..=2000).map(part).sum::<f64>();
    for (mean, at_the_fit) in mean.iter().zip(&at_the_fit) {
        assert!((at_the_fit / wanted - 1.0).abs() < 1e-6, "the mean {at_the_fit}, not {wanted}");
        assert!(mean != at_the_fit, "the error of the coefficients adds nothing");
    }

    let band = predict(Some(0.95), true).expect("a prediction with a band");
    assert_eq!(band.column("mean"), Some(&mean[..]), "the band moves the mean");
    let [lower, upper] =
        ["observation_lower", "observation_upper"].map(|name| band.column(name).expect("an end"));
    for ((lower, mean), upper) in lower.iter().zip(&mean).zip(upper) {
        assert!(lower.is_finite() && lower < mean, "{lower} is not below {mean}");
        assert!(upper.is_finite() && mean < upper, "{upper} is not above {mean}");
    }
    assert_eq!(band.uncertainty_covariance, Some(InferenceCovarianceMode::Conditional));
    assert!(band.column("std_error").is_none() && band.column("mean_lower").is_none());
    let refusal = predict(Some(0.95), false).err().expect("no band of the mean").to_string();
    assert!(refusal.contains("no interval for the mean"), "{refusal}");
}
