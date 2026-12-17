# Use from Rust

The `gam` crate is the engine behind the command line and the Python package. A
request gives the same model from all three, and each can load the others' files.

```bash
cargo add gam --git https://github.com/SauersML/gam
cargo add csv
```

## Your first model

```rust
use csv::StringRecord;
use gam::data::{UnseenCategoryPolicy, encode_recordswith_schema};
use gam::families::inference::{saved_summary::saved_model_summary, summary_text::render_summary_text};
use gam::predict::{PredictOptions, predict_table};
use gam::{FitConfig, Model, encode_recordswith_inferred_schema};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A table is a list of column names and rows of text.
    let rows = (0..200)
        .map(|i| {
            let x = f64::from(i) / 199.0;
            let y = (6.0 * x).sin() + 0.1 * f64::from(i * 7 % 5);
            StringRecord::from(vec![x.to_string(), y.to_string()])
        })
        .collect();
    let data = encode_recordswith_inferred_schema(vec!["x".into(), "y".into()], rows)?;

    let model = Model::fit("y ~ s(x)", &data, &FitConfig::default())?; // fit

    let Model::Formula(fitted) = &model else {
        unreachable!("only a multinomial model is of the other kind")
    };
    println!("{}", render_summary_text(&saved_model_summary(fitted)?)); // check the terms

    // New rows are read with the columns and factor levels of the fitted model.
    let new = encode_recordswith_schema(
        vec!["x".into()],
        vec![StringRecord::from(vec!["0.25"]), StringRecord::from(vec!["0.75"])],
        fitted.require_data_schema()?,
        UnseenCategoryPolicy::Error,
    )?;
    let options = PredictOptions { level: Some(0.95), ..Default::default() };
    let prediction = predict_table(fitted, &new, &options)?; // predict, with a 95% band
    for (name, values) in &prediction.columns {
        println!("{name}: {values:?}");
    }

    let path = std::env::temp_dir().join("first.gam");
    model.save(&path)?;
    let again = Model::load(&path)?;
    assert_eq!(again.formula(), "y ~ s(x)");
    Ok(())
}
```

`gam::load_csvwith_inferred_schema` reads a CSV file into the same kind of table.
[Formulas](formulas.md) lists the terms.

## Settings

`FitConfig` holds what `gamfit.fit` takes as arguments. Name what you need and leave
the rest:

```rust
use gam::FitConfig;

let config = FitConfig {
    family: Some("poisson".to_owned()),
    weight_column: Some("w".to_owned()),
    ..FitConfig::default()
};
```

`model.notes()` says what the fit chose or changed by itself.

## Errors

A fit that does not reach an optimum is an error, never a model. The message says what
is wrong and what to do. A group that the training data did not hold can be predicted:
pass `UnseenCategoryPolicy::encode_unknown_for_columns(fitted.random_effect_group_columns())`.

## Below the formula

`gam::fit_from_formula` returns the fit itself instead of a model to save: the design,
the coefficients and the smoothing parameters. `cargo doc --open` lists the modules
for bases, solvers and families.
