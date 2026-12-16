//! A new table numbers its factor levels by the ones it holds, so a row's prediction
//! must go by the level's label: the same alone as among rows of every level.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::FitConfig;
use gam_models::multinomial::{
    MultinomialFitRequest, MultinomialSavedModel, fit_penalized_multinomial_formula,
    predict_multinomial_formula,
};

const LEVELS: [&str; 3] = ["a", "b", "c"];

fn table(rows: &[(&str, f64, &str)]) -> EncodedDataset {
    let headers = ["group", "year", "x", "y"].map(String::from).to_vec();
    let records = rows
        .iter()
        .map(|(group, x, class)| {
            let year = match *group {
                "a" => 2001,
                "b" => 2002,
                "c" => 2003,
                _ => 2009,
            };
            StringRecord::from(vec![
                group.to_string(),
                year.to_string(),
                format!("{x:.6}"),
                class.to_string(),
            ])
        })
        .collect();
    encode_recordswith_inferred_schema(headers, records).expect("encode")
}

/// 240 rows in which the level `LEVELS[g]` favours class `g` three to one over each other
/// class, the more so the larger `x` is.
fn fit(formula: &str) -> MultinomialSavedModel {
    let rows: Vec<(&str, f64, &str)> = (0..240)
        .map(|i| {
            let (group, step) = (i % 3, i / 3);
            let x = step as f64 / 79.0;
            let favoured = (step * 37) % 100 < 45 + (30.0 * x) as usize;
            let class = if favoured { group } else { (group + 1 + step % 2) % 3 };
            (LEVELS[group], x, ["k0", "k1", "k2"][class])
        })
        .collect();
    let data = table(&rows);
    let config = FitConfig::default();
    fit_penalized_multinomial_formula(&MultinomialFitRequest::new(&data, formula, &config))
        .unwrap_or_else(|error| panic!("`{formula}`: {error}"))
}

#[test]
fn a_row_predicts_the_same_alone_as_in_a_full_table() {
    // The response of a new row is not read, so its label may be one the fit never saw.
    let rows = [("c", 0.3, "?"), ("a", 0.3, "?"), ("b", 0.3, "?"), ("c", 0.9, "?")];
    for formula in [
        "y ~ group + s(x, k=5)",
        "y ~ group + s(x, by=group, k=5)",
        "y ~ group(group) + x",
    ] {
        let model = fit(formula);
        let together = predict_multinomial_formula(&model, &table(&rows)).expect("full table");
        for (row, class) in [(0, 2), (1, 0), (2, 1)] {
            assert!(
                together[[row, class]] > 0.4,
                "`{formula}`: row {row} favours its own class: {:?}",
                together.row(row)
            );
        }
        for (index, row) in rows.iter().enumerate() {
            let alone = predict_multinomial_formula(&model, &table(&[*row])).expect("one row");
            for class in 0..3 {
                assert!(
                    (alone[[0, class]] - together[[index, class]]).abs() <= 1e-12,
                    "`{formula}`: {row:?} alone {:?}, in the table {:?}",
                    alone.row(0),
                    together.row(index)
                );
            }
        }
    }
}

#[test]
fn an_unseen_level_is_refused_unless_the_term_is_a_random_effect() {
    let unseen = table(&[("d", 0.3, "?")]);
    for (formula, level) in [
        ("y ~ group + x", "'d'"),
        ("y ~ s(x, by=group, k=5)", "'d'"),
        ("y ~ factor(year) + x", "2009"),
    ] {
        let error = predict_multinomial_formula(&fit(formula), &unseen)
            .expect_err("a level the fit has not seen")
            .to_string();
        assert!(error.contains(level), "`{formula}`: {error}");
    }
    let shrunk = predict_multinomial_formula(&fit("y ~ group(group) + x"), &unseen)
        .expect("a new group of a random effect sits at the population mean");
    assert!((shrunk.sum() - 1.0).abs() <= 1e-12);
    assert!(shrunk.iter().all(|p| *p > 0.15), "near the pooled probabilities: {shrunk}");
}
