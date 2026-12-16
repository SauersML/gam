//! #2569: a grouped binomial fit whose outer optimization failed to converge
//! for 17 of 32 recorded response draws, on synthetic data of the same shape.
//!
//! 13,897 rows; `y ∈ {0, ½, 1}` with prior weight 2; three `group(...)` ridges of
//! cardinality 174, 14 and 5; one `s(x, k=6)`; one 5-level factor smooth
//! (`bs='fs'`, `k=4`); eight linear terms.
use csv::StringRecord;
use gam::{FitConfig, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};

const N_ROWS: usize = 13_897;
const GROUP_CARDINALITIES: [usize; 3] = [174, 14, 5];
const FACTOR_LEVELS: usize = 5;
const N_LINEAR: usize = 8;
const N_TRIALS: usize = 2;

struct SweepRow {
    y: f64,
    w: f64,
    x: f64,
    z: f64,
    factor: usize,
    groups: [usize; 3],
    linear: [f64; N_LINEAR],
}

fn synthetic_rows(seed: u64) -> Vec<SweepRow> {
    let mut rng = StdRng::seed_from_u64(seed);
    let effect = Normal::new(0.0, 0.5).expect("finite scale");
    let slope = Normal::new(0.0, 0.3).expect("finite scale");
    let standard = Normal::new(0.0, 1.0).expect("finite scale");
    let group_effects: Vec<Vec<f64>> = GROUP_CARDINALITIES
        .iter()
        .map(|&cardinality| (0..cardinality).map(|_| effect.sample(&mut rng)).collect())
        .collect();
    let factor_amplitude: Vec<f64> = (0..FACTOR_LEVELS).map(|_| effect.sample(&mut rng)).collect();
    let factor_slope: Vec<f64> = (0..FACTOR_LEVELS).map(|_| effect.sample(&mut rng)).collect();
    let linear_beta: Vec<f64> = (0..N_LINEAR).map(|_| slope.sample(&mut rng)).collect();
    let unit = Uniform::new(0.0_f64, 1.0).expect("unit interval");
    let factor_draw = Uniform::new(0usize, FACTOR_LEVELS).expect("factor levels");
    let group_draws = [
        Uniform::new(0usize, GROUP_CARDINALITIES[0]).expect("group 1 levels"),
        Uniform::new(0usize, GROUP_CARDINALITIES[1]).expect("group 2 levels"),
        Uniform::new(0usize, GROUP_CARDINALITIES[2]).expect("group 3 levels"),
    ];
    (0..N_ROWS)
        .map(|_| {
            let x: f64 = unit.sample(&mut rng);
            let z: f64 = unit.sample(&mut rng);
            let factor = factor_draw.sample(&mut rng);
            let groups = [
                group_draws[0].sample(&mut rng),
                group_draws[1].sample(&mut rng),
                group_draws[2].sample(&mut rng),
            ];
            let mut linear = [0.0; N_LINEAR];
            for value in linear.iter_mut() {
                *value = standard.sample(&mut rng);
            }
            let mut eta = -0.5 + 1.5 * (2.0 * std::f64::consts::PI * x).sin();
            eta += factor_amplitude[factor] * (2.0 * std::f64::consts::PI * z).sin()
                + factor_slope[factor] * z;
            for (block, &level) in groups.iter().enumerate() {
                eta += group_effects[block][level];
            }
            for (value, beta) in linear.iter().zip(linear_beta.iter()) {
                eta += value * beta;
            }
            let p = 1.0 / (1.0 + (-eta).exp());
            let successes = (0..N_TRIALS)
                .filter(|_| unit.sample(&mut rng) < p)
                .count();
            SweepRow {
                y: successes as f64 / N_TRIALS as f64,
                w: N_TRIALS as f64,
                x,
                z,
                factor,
                groups,
                linear,
            }
        })
        .collect()
}

fn dataset(rows: &[SweepRow]) -> gam::data::EncodedDataset {
    let mut headers: Vec<String> = vec![
        "y".into(),
        "w".into(),
        "x".into(),
        "z".into(),
        "f".into(),
        "g1".into(),
        "g2".into(),
        "g3".into(),
    ];
    headers.extend((1..=N_LINEAR).map(|j| format!("x{j}")));
    let records: Vec<StringRecord> = rows
        .iter()
        .map(|row| {
            let mut fields: Vec<String> = vec![
                row.y.to_string(),
                row.w.to_string(),
                row.x.to_string(),
                row.z.to_string(),
                format!("f{}", row.factor),
                format!("a{}", row.groups[0]),
                format!("b{}", row.groups[1]),
                format!("c{}", row.groups[2]),
            ];
            fields.extend(row.linear.iter().map(|value| value.to_string()));
            StringRecord::from(fields)
        })
        .collect();
    encode_recordswith_inferred_schema(headers, records).expect("encode the synthetic sweep table")
}

fn formula() -> String {
    let linear = (1..=N_LINEAR)
        .map(|j| format!("x{j}"))
        .collect::<Vec<_>>()
        .join(" + ");
    format!("y ~ {linear} + s(x, k=6) + s(z, f, bs='fs', k=4) + group(g1) + group(g2) + group(g3)")
}

fn assert_fits(seed: u64) {
    init_parallelism();
    let config = FitConfig {
        family: Some("binomial-logit".to_string()),
        weight_column: Some("w".to_string()),
        ..FitConfig::default()
    };
    let data = dataset(&synthetic_rows(seed));
    if let Err(error) = fit_from_formula(&formula(), &data, &config) {
        panic!("draw {seed:#x}: the outer optimization must converge: {error}");
    }
}

// The failure came and went with the draw, so there are three, each a test of its own.
#[test]
fn grouped_binomial_fit_of_the_2569_shape_is_minted_for_draw_1() {
    assert_fits(0x2569_0001);
}

#[test]
fn grouped_binomial_fit_of_the_2569_shape_is_minted_for_draw_2() {
    assert_fits(0x2569_0002);
}

#[test]
fn grouped_binomial_fit_of_the_2569_shape_is_minted_for_draw_3() {
    assert_fits(0x2569_0003);
}
