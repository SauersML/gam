//! The comparable REML score ranks models by a difference, so the difference
//! must not depend on the units the data are written in, also when the two
//! models leave a different number of directions unpenalized.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_model, materialize};
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::{
    StandardPayloadInputs, assemble_standard_payload, fit_formula_to_payload,
};
use gam_models::inference::saved_summary::saved_model_summary;
use gam_models::inference::summary_text::render_summary_text;
use gam_solve::estimate::UnifiedFitResult;
use gam_solve::model_types::SmoothingCorrectionMethod;

const ROWS: usize = 120;
/// One unpenalized direction, the intercept.
const SMALL: &str = "y ~ s(z)";
/// Three: the intercept, the smooth's straight line, and `x`.
const LARGE: &str = "y ~ s(z, double_penalty=false) + linear(x, double_penalty=false)";

/// Row `i` as `[x, z, y]`.
fn row(i: usize) -> [f64; 3] {
    let t = (i as f64 + 0.5) / ROWS as f64;
    let x = (0.618_033_988_75 * i as f64).fract();
    let noise = (12.9898 * i as f64 + 1.0).sin();
    [x, t, 0.5 + 0.8 * x + (5.0 * t).sin() + 0.4 * noise]
}

fn count(y: f64) -> f64 {
    (4.0 + 2.0 * y).round()
}

fn fit(formula: &str, x_unit: f64, y_unit: f64) -> UnifiedFitResult {
    fit_family("gaussian", formula, x_unit, |y| y * y_unit)
}

fn fit_family(
    family: &str,
    formula: &str,
    x_unit: f64,
    response: impl Fn(f64) -> f64,
) -> UnifiedFitResult {
    let rows = (0..ROWS).map(|i| {
        let [x, t, y] = row(i);
        [x * x_unit, t, response(y), 1.0]
    });
    fit_formula_to_payload(formula.to_string(), &encode(rows), &config(family))
        .expect("the fit certifies")
        .fit_result
        .expect("a standard payload carries its fit")
}

/// Rows of `[x, z, y, weight]`.
fn encode(rows: impl Iterator<Item = [f64; 4]>) -> EncodedDataset {
    let headers = ["x", "z", "y", "w"].map(str::to_string).to_vec();
    let records = rows
        .map(|row| StringRecord::from(row.map(|value| format!("{value:.17e}")).to_vec()))
        .collect();
    encode_recordswith_inferred_schema(headers, records).expect("encode the fixture")
}

fn config(family: &str) -> FitConfig {
    FitConfig {
        family: Some(family.to_string()),
        weight_column: Some("w".to_string()),
        ..FitConfig::default()
    }
}

fn score(fit: &UnifiedFitResult) -> f64 {
    fit.comparable_reml_score()
        .expect("the normalizer evaluates")
        .expect("a formula fit publishes its penalty null space")
}

#[test]
fn a_difference_of_comparable_scores_does_not_depend_on_units() {
    let gap = |x_unit: f64, y_unit: f64| {
        let small = fit(SMALL, x_unit, y_unit);
        let large = fit(LARGE, x_unit, y_unit);
        assert_eq!(small.artifacts.null_space_dim, Some(1));
        assert_eq!(large.artifacts.null_space_dim, Some(3));
        score(&large) - score(&small)
    };
    let reference = gap(1.0, 1.0);
    for (x_unit, y_unit) in [(1e3, 1.0), (1.0, 1e3), (1e-3, 1e-3)] {
        let other = gap(x_unit, y_unit);
        assert!(
            (other - reference).abs() <= 1e-5 * reference.abs().max(1.0),
            "units ({x_unit}, {y_unit}): the gap is {other}, and {reference} in units of one"
        );
    }
}

/// Each fit estimates its own scale, so the score must hold what the scale does to the density:
/// without that the noisier fit ranks first. A density per unit is `n·ln c` further for a
/// response in units of `1/c`.
#[test]
fn a_fit_that_explains_more_scores_better_where_the_scale_is_estimated() {
    for family in ["gamma", "inverse-gaussian(log)", "tweedie(1.5)"] {
        let scored = |formula: &str, unit: f64| {
            score(&fit_family(family, formula, 1.0, |y| unit * y.exp()))
        };
        let (curve, line) = (scored(SMALL, 1.0), scored("y ~ linear(x)", 1.0));
        assert!(curve < line, "{family}: {curve} with the signal, {line} without");
        let (moved, expected) = (scored(SMALL, 1e3) - curve, ROWS as f64 * 1e3_f64.ln());
        assert!((moved - expected).abs() < 1e-3, "{family}: {moved} instead of {expected}");
    }
}

/// The ridge of a penalized slope is its covariate's mean square, 1e16 for a position in base
/// pairs. The penalties of a smooth beside it count all the same: this score sizes its basis.
#[test]
fn a_ridge_in_large_units_hides_no_other_penalty() {
    let formula = "y ~ linear(x) + s(z)";
    let reference = fit(formula, 1.0, 1.0);
    for unit in [1e4, 1e8] {
        let other = fit(formula, unit, 1.0);
        assert_eq!(other.artifacts.null_space_dim, Some(1), "unit {unit}");
        assert_eq!(other.beta.len(), reference.beta.len(), "unit {unit}");
        let (found, expected) = (score(&other), score(&reference));
        assert!((found - expected).abs() <= 1e-5, "unit {unit}: {found}, and {expected} in ones");
    }
}

/// A smooth that estimates its length scale is searched and scored on another route.
#[test]
fn an_estimated_length_scale_keeps_the_score_in_the_units_of_the_response() {
    let gap = |unit: f64| {
        score(&fit("y ~ matern(z)", 1.0, unit)) - score(&fit(SMALL, 1.0, unit))
    };
    let (one, thousand) = (gap(1.0), gap(1e3));
    assert!(
        (thousand - one).abs() <= 1e-4 * one.abs().max(1.0),
        "the gap is {thousand} in units of a thousandth, and {one} in units of one"
    );
}

/// Only the intercept is unpenalized, and its curvature `H₀` is `n` for a
/// Gaussian fit and `Σμ = Σy` for a Poisson one. A criterion at a fixed
/// dispersion leaves out the `½·log 2π` that the profiled one holds.
#[test]
fn the_normalizer_of_an_unpenalized_intercept_has_its_closed_form() {
    let gaussian = fit(SMALL, 1.0, 1.0);
    let poisson = fit_family("poisson", SMALL, 1.0, count);
    let phi = gaussian.coefficient_covariance_scale().expect("a profiled scale");
    let mean_count = (0..ROWS).map(|i| count(row(i)[2])).sum::<f64>() / ROWS as f64;
    for (name, fit, expected) in [
        ("gaussian", &gaussian, 0.5 * (2.0 * std::f64::consts::PI * phi).ln()),
        ("poisson", &poisson, -0.5 * mean_count.ln()),
    ] {
        assert_eq!(fit.artifacts.null_space_dim, Some(1), "{name}");
        let normalizer = score(fit) - fit.reml_score().expect("a criterion");
        assert!(
            (normalizer - expected).abs() <= 1e-5,
            "{name}: the normalizer is {normalizer}, its closed form {expected}"
        );
    }
}

/// A row of weight zero is an absent row, whatever its response, also for a caller that
/// builds its own request and so keeps such rows.
#[test]
fn weightless_rows_change_no_statistic_of_the_fit() {
    let fit_rows = |rows: &mut dyn Iterator<Item = [f64; 4]>| {
        let (data, config) = (encode(rows), config("gaussian"));
        let formula = "y ~ linear(x) + linear(z, double_penalty=false)";
        let request = materialize(formula, &data, &config).expect("a request").request;
        let FitResult::Standard(result) = fit_model(request).expect("the fit certifies") else {
            panic!("a standard formula gave another kind of fit");
        };
        assemble_standard_payload(StandardPayloadInputs {
            formula: formula.to_string(),
            dataset: &data,
            fit_config: &config,
            result,
        })
        .expect("a payload")
        .fit_result
        .expect("a standard payload carries its fit")
    };
    let weighted = || (0..ROWS).map(|i| row(i)).map(|[x, z, y]| [x, z, y, 1.0]);
    let weightless = (0..ROWS).map(|i| row(i)).map(|[x, z, y]| [x, z, 9.0 - y, 0.0]);
    let alone = fit_rows(&mut weighted());
    let padded = fit_rows(&mut weighted().chain(weightless));
    assert_eq!(padded.training_sample_size(), ROWS);
    let statistics = |fit: &UnifiedFitResult| {
        [
            score(fit),
            fit.wald_residual_degrees_of_freedom().expect("residual degrees of freedom"),
            fit.standard_deviation,
        ]
    };
    for (expected, found) in statistics(&alone).into_iter().zip(statistics(&padded)) {
        assert!(
            (found - expected).abs() <= 1e-6 * expected.abs(),
            "{found} with the weightless rows, {expected} without"
        );
    }
}

/// #2627: without null-space metadata there is no comparable score, and the raw
/// criterion does not stand in for one.
#[test]
fn a_fit_without_null_space_metadata_has_no_comparable_score() {
    let mut fit = fit(SMALL, 1.0, 1.0);
    fit.artifacts.null_space_logdet = None;
    assert!(fit.reml_score().is_some());
    assert_eq!(fit.comparable_reml_score(), Ok(None));
}

/// The criterion leaves out what a shape rules out, so it ranks no models, and the
/// printed summary says so beside the raw number.
#[test]
fn a_constrained_fit_has_no_comparable_score_and_its_summary_says_why() {
    let rows = (0..ROWS).map(|i| {
        let [x, z, y] = row(i);
        [x, z, y, 1.0]
    });
    let formula = "y ~ s(z, shape=concave)".to_string();
    let payload = fit_formula_to_payload(formula, &encode(rows), &config("gaussian"))
        .expect("the constrained fit certifies");
    let fit = payload.fit_result.as_ref().expect("a standard payload carries its fit");
    assert!(fit.artifacts.null_space_dim.is_some());
    assert_eq!(fit.comparable_reml_score(), Ok(None));
    let summary = saved_model_summary(&FittedModel::from_payload(payload)).expect("summary");
    assert!(summary.raw_reml_score.is_some() && summary.reml_score.is_none());
    let reason = summary.reml_score_unavailable.expect("a reason for the absence");
    assert!(reason.contains("inequality constraints"), "{reason}");
    let text = render_summary_text(&summary);
    assert!(text.contains(&format!("({reason})")), "{text}");
}

/// Curved the way its shape forbids, a fit lies on the constraint; curved the way it asks for,
/// it never meets it. The noise is a wave of eight periods over `z`. Six columns can't follow it;
/// a basis that can bends back between its crests, and the constraint then holds it as well.
#[test]
fn the_summary_warns_of_narrow_intervals_only_where_a_constraint_holds_the_fit() {
    for (bend, held) in [(3.0, true), (-3.0, false)] {
        let rows = (0..ROWS).map(|i| {
            let [x, z, _] = row(i);
            let y = bend * (2.0 * z - 1.0).powi(2) + 0.02 * (12.9898 * i as f64).sin();
            [x, z, y, 1.0]
        });
        let formula = "y ~ s(z, k=6, shape=concave)".to_string();
        let payload = fit_formula_to_payload(formula, &encode(rows), &config("gaussian"))
            .expect("the constrained fit certifies");
        let summary = saved_model_summary(&FittedModel::from_payload(payload)).expect("summary");
        let warned = render_summary_text(&summary).contains("intervals can be far too narrow");
        assert_eq!(warned, held, "bend {bend}: {:?}", summary.notes);
    }
}

/// Intervals without an average over the smoothing parameters say what they lack.
#[test]
fn the_summary_says_where_intervals_have_only_the_first_order_correction() {
    let rows = (0..ROWS).map(|i| {
        let [x, z, y] = row(i);
        [x, z, y, 1.0]
    });
    let mut payload = fit_formula_to_payload("y ~ s(z)".to_string(), &encode(rows), &config("gaussian"))
        .expect("the fit certifies");
    let averaged = |first_order| {
        SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: 2, first_order, unbounded: 0 }
    };
    let first_order = SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace { active_rank: 1, rho_dimension: 2 };
    let unbounded =
        SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: 2, first_order: 0, unbounded: 1 };
    for (method, which) in [
        (averaged(0), None),
        (unbounded, None),
        (averaged(1), Some("for 1 of 2 smoothing parameters.")),
        (first_order, Some("for the smoothing parameters.")),
    ] {
        let fit = payload.fit_result.as_mut().expect("a standard payload carries its fit");
        let inference = fit.inference.as_mut().expect("the inference");
        inference.smoothing_correction_method = Some(method);
        if method == first_order {
            inference.smoothing_correction = inference.smoothing_correction_first_order.take();
        }
        let model = FittedModel::from_payload(payload.clone());
        let notes = saved_model_summary(&model).expect("summary").notes;
        let said = notes.iter().find(|note| note.contains("only the first-order correction"));
        assert_eq!(said.is_some(), which.is_some(), "{notes:?}");
        assert!(said.zip(which).is_none_or(|(said, which)| said.contains(which)), "{notes:?}");
        let said = notes.iter().any(|note| note.contains("no bound on how weak 1 of 2 smoothing parameters"));
        assert_eq!(said, method == unbounded, "{notes:?}");
    }
}
