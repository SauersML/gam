//! The basis check of a `by=` smooth asks about the curve that is fitted: the one on a level's
//! rows, or the coefficient of a numeric variable. A check over the covariate alone gives every
//! level the misfit of one, and hardly sees what `f(x)*z` lacks where `z` varies around zero.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

/// 800 rows. `y` is a wave in `x` for the level a and a line for the level b, and `v` is the
/// wave times `z`, which has mean zero. Four basis functions reach the line and not the wave.
fn table() -> EncodedDataset {
    let mut rng = StdRng::seed_from_u64(20_261_216);
    let mut normal = || -> f64 { StandardNormal.sample(&mut rng) };
    let rows = (0..800)
        .map(|i| {
            let x = ((f64::from(i) + 0.5) * 0.618_033_988_749_894_9) % 1.0;
            let wave = (6.0 * std::f64::consts::PI * x).sin();
            let (level, curve) = if i % 2 == 0 { ("a", wave) } else { ("b", x) };
            let z = normal();
            let y = curve + 0.3 * normal();
            let v = wave * z + 0.3 * normal();
            StringRecord::from(vec![
                x.to_string(),
                level.to_string(),
                z.to_string(),
                y.to_string(),
                v.to_string(),
            ])
        })
        .collect();
    let headers = ["x", "g", "z", "y", "v"].map(String::from).to_vec();
    encode_recordswith_inferred_schema(headers, rows).expect("encode")
}

fn p_values(formula: &str) -> Vec<(String, f64)> {
    let config = FitConfig { family: Some("gaussian".to_string()), ..FitConfig::default() };
    let fit = fit_from_formula(formula, &table(), &config)
        .unwrap_or_else(|error| panic!("`{formula}`: {error}"));
    let FitResult::Standard(fit) = fit else {
        panic!("`{formula}` is a standard fit");
    };
    fit.basis_adequacy
        .iter()
        .map(|row| {
            let p = row.p_value.unwrap_or_else(|| panic!("`{formula}`: {row:?}"));
            (row.name.clone(), p)
        })
        .collect()
}

#[test]
fn a_level_answers_for_its_own_misfit() {
    let rows = p_values("y ~ s(x, by=g, k=4)");
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert!(rows[0].0.contains("[a]") && rows[0].1 < 1e-10, "{rows:?}");
    assert!(rows[1].0.contains("[b]") && rows[1].1 > 1e-3, "{rows:?}");
}

#[test]
fn the_missing_part_of_a_varying_coefficient_is_seen() {
    let rows = p_values("v ~ s(x, by=z, k=4)");
    assert!(rows.len() == 1 && rows[0].1 < 1e-10, "{rows:?}");
}

#[test]
fn a_factor_smooth_is_tested_in_every_level() {
    let rows = p_values("y ~ s(x, g, bs=fs, k=4)");
    assert!(rows.len() == 1 && rows[0].1 < 1e-10, "{rows:?}");
}
