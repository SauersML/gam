//! A rigid Bernoulli marginal-slope fit keeps the surface its table was drawn from.
//!
//! The family once supplied an outer gradient of its own that did not belong to the
//! criterion's value. Searches that reached the drawn surface then never certified, and
//! the search that starts with every term smoothed away certified at once and was
//! published, with an outer criterion hundreds above theirs.
use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_linalg::utils::splitmix64;
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};

const PCS: usize = 6;

fn unit(state: &mut u64) -> f64 {
    (splitmix64(state) >> 11) as f64 / (1u64 << 53) as f64
}

fn gauss(state: &mut u64) -> f64 {
    let radius = (-2.0 * unit(state).max(f64::MIN_POSITIVE).ln()).sqrt();
    radius * (std::f64::consts::TAU * unit(state)).cos()
}

fn centred(values: &[f64]) -> Vec<f64> {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    values.iter().map(|value| value - mean).collect()
}

/// Fits `rows` people in five ancestry clusters and returns the root mean square distance
/// of the fitted marginal surface from the drawn one, in units of the drawn one's
/// standard deviation: one for a flat surface.
fn surface_error(rows: usize, seed: u64) -> Result<f64, String> {
    let mut state = seed;
    let centres: Vec<[f64; PCS]> = (0..5)
        .map(|_| std::array::from_fn(|_| 0.9 * gauss(&mut state)))
        .collect();
    let mut drawn = Vec::with_capacity(rows);
    let records = (0..rows)
        .map(|_| {
            let centre = &centres[(5.0 * unit(&mut state)) as usize];
            let pcs: [f64; PCS] = std::array::from_fn(|j| centre[j] + 0.45 * gauss(&mut state));
            let z = gauss(&mut state);
            let sex = f64::from(unit(&mut state) < 0.45);
            let index = -0.52 + 0.2 * (sex - 0.45) + 0.3 * pcs[0];
            let slope = 0.55 * (0.25 * pcs[1]).exp();
            let event = gauss(&mut state) < index * (1.0 + slope * slope).sqrt() + slope * z;
            drawn.push(index);
            let mut record = vec![u8::from(event).to_string(), z.to_string(), sex.to_string()];
            record.extend(pcs.iter().map(f64::to_string));
            StringRecord::from(record)
        })
        .collect();
    let names: Vec<String> = (1..=PCS).map(|j| format!("PC{j}")).collect();
    let mut headers: Vec<String> = ["y", "z", "sex"].map(str::to_string).to_vec();
    headers.extend(names.iter().cloned());
    let data = encode_recordswith_inferred_schema(headers, records)?;
    let smooth = |centers: usize| format!("s({}, bs=duchon, centers={centers})", names.join(", "));
    let config = FitConfig {
        family: Some("bernoulli-marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some(format!("1 + {}", smooth(8))),
        latent_measure: Some("global-empirical".to_string()),
        ..FitConfig::default()
    };
    let result = fit_from_formula(&format!("y ~ sex + {}", smooth(9)), &data, &config)
        .map_err(|error| error.to_string())?;
    let FitResult::BernoulliMarginalSlope(fit) = result else {
        panic!("a Bernoulli marginal-slope request returns its own result");
    };
    let fitted = &fit.fit.block_states[0].eta;
    let (drawn, fitted) = (centred(&drawn), centred(&fitted.to_vec()));
    let missed: f64 = fitted.iter().zip(&drawn).map(|(f, d)| (f - d).powi(2)).sum();
    let spread: f64 = drawn.iter().map(|d| d * d).sum();
    Ok((missed / spread).sqrt())
}

#[test]
fn a_rigid_fit_keeps_the_surface_its_table_was_drawn_from() {
    let error = surface_error(6_000, 1).expect("the table is drawn from the fitted model");
    assert!(error < 0.5, "the fitted marginal surface misses {error:.3} of the drawn one");
}
