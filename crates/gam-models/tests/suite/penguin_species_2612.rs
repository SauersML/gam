//! The species of a penguin from four measurements of its body, on birds that were held out.

use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_models::fit_orchestration::FitConfig;
use gam_models::multinomial::{
    MultinomialFitRequest, fit_penalized_multinomial_formula, predict_multinomial_formula,
};

const BIRDS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/datasets/penguins.csv");
const COLUMNS: [&str; 5] =
    ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g", "species"];
const FORMULA: &str = "species ~ s(bill_length_mm, k=10) + s(bill_depth_mm, k=10) \
                       + s(flipper_length_mm, k=10) + s(body_mass_g, k=10)";

/// What `nnet::multinom`, linear in the measurements, reaches on these held-out birds: 113 of
/// 114 right, and this mean log-loss (#2612). Curves may cost 0.05 of each.
const LINEAR_SHARE_RIGHT: f64 = 113.0 / 114.0;
const LINEAR_LOG_LOSS: f64 = 0.09494;

#[test]
fn penguin_species_are_told_as_well_as_by_a_linear_model_2612() {
    let mut file = csv::Reader::from_path(BIRDS).expect("the birds");
    let names = file.headers().expect("a header").clone();
    let columns = COLUMNS.map(|name| names.iter().position(|n| n == name).expect("a column"));
    let birds: Vec<StringRecord> = file
        .records()
        .map(|bird| {
            let bird = bird.expect("a bird");
            columns.iter().map(|&column| &bird[column]).collect::<StringRecord>()
        })
        .filter(|bird| bird.iter().all(|value| !matches!(value, "NA" | "")))
        .collect();
    let table = |held_out: bool| {
        let rows = birds.iter().enumerate().filter(|(row, _)| (row % 3 == 0) == held_out);
        let rows = rows.map(|(_, bird)| bird.clone()).collect();
        encode_recordswith_inferred_schema(COLUMNS.map(String::from).to_vec(), rows)
            .expect("a table")
    };
    let model = fit_penalized_multinomial_formula(&MultinomialFitRequest {
        data: &table(false),
        formula: FORMULA,
        config: &FitConfig::default(),
        init_lambda: 1.0,
        max_iter: usize::MAX,
        tol: 1e-8,
    })
    .expect("a fit");
    let found = predict_multinomial_formula(&model, &table(true)).expect("probabilities");
    let held_out: Vec<&StringRecord> = birds.iter().step_by(3).collect();
    assert_eq!((found.dim(), held_out.len()), ((114, 3), 114));

    let (mut seen, mut right, mut log_loss) = ([0.0_f64; 3], [0.0_f64; 3], 0.0_f64);
    for (row, bird) in found.rows().into_iter().zip(held_out) {
        assert!((row.sum() - 1.0).abs() < 1e-6 && row.iter().all(|&p| p >= 0.0), "{row}");
        let species = model.class_levels.iter().position(|level| *level == bird[4]);
        let species = species.expect("a species of the model");
        let told = (0..3).max_by(|&a, &b| row[a].total_cmp(&row[b])).expect("three species");
        seen[species] += 1.0;
        right[species] += f64::from(told == species);
        log_loss -= row[species].max(1e-15).ln() / 114.0;
    }
    let share = right.iter().sum::<f64>() / 114.0;
    eprintln!("{share:.4} right, {right:?} of {seen:?}, log-loss {log_loss:.5}");
    assert!(share >= LINEAR_SHARE_RIGHT - 0.05, "{share:.4} of the birds are right");
    assert!(log_loss <= LINEAR_LOG_LOSS + 0.05, "a log-loss of {log_loss:.5}");
    for (species, (right, seen)) in model.class_levels.iter().zip(right.iter().zip(&seen)) {
        assert!(right / seen >= 0.8, "{right} of {seen} {species} are right");
    }
}
