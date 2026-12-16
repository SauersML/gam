//! A grouped binomial fit whose search failed for 17 of 32 recorded draws of the response
//! (#2569), on made-up data of the same shape.

use crate::common::{config, table};
use gam::{FitConfig, fit_from_formula};
use gam_math::special::logistic;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};
use std::f64::consts::TAU;

const NAMES: [&str; 16] = [
    "y", "w", "x", "z", "f", "g1", "g2", "g3", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8",
];

/// 13,897 rows with two trials each. Three groupings have 174, 14 and 5 levels, a curve in `z`
/// differs between five levels of `f`, and there is one more curve and eight linear effects.
fn assert_fits(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = |sd: f64| Normal::new(0.0, sd).expect("a law");
    let level = |count: usize| Uniform::new(0, count).expect("a law");
    let unit = Uniform::new(0.0_f64, 1.0).expect("a law");
    let mut effects = |count: usize, sd: f64| -> Vec<f64> {
        (0..count).map(|_| normal(sd).sample(&mut rng)).collect()
    };
    let groups = [174, 14, 5].map(|count| effects(count, 0.5));
    let (waves, trends, slopes) = (effects(5, 0.5), effects(5, 0.5), effects(8, 0.3));

    let mut columns = NAMES.map(|name| (name, Vec::new()));
    for _ in 0..13_897 {
        let (x, z) = (unit.sample(&mut rng), unit.sample(&mut rng));
        let f = level(5).sample(&mut rng);
        let group = [174, 14, 5].map(|count| level(count).sample(&mut rng));
        let linear: [f64; 8] = std::array::from_fn(|_| normal(1.0).sample(&mut rng));
        let eta = 1.5 * (TAU * x).sin() - 0.5
            + waves[f] * (TAU * z).sin()
            + trends[f] * z
            + groups.iter().zip(group).map(|(effects, level)| effects[level]).sum::<f64>()
            + linear.iter().zip(&slopes).map(|(value, slope)| value * slope).sum::<f64>();
        let hits = (0..2).filter(|_| unit.sample(&mut rng) < logistic(eta)).count();
        let share = hits as f64 / 2.0;
        let mut cells = [share, 2.0, x, z].map(|value| value.to_string()).to_vec();
        cells.push(format!("f{f}"));
        cells.extend(["a", "b", "c"].iter().zip(group).map(|(name, g)| format!("{name}{g}")));
        cells.extend(linear.iter().map(f64::to_string));
        columns.iter_mut().zip(cells).for_each(|((_, column), cell)| column.push(cell));
    }
    let formula = format!(
        "y ~ {} + s(x, k=6) + s(z, f, bs='fs', k=4) + group(g1) + group(g2) + group(g3)",
        NAMES[8..].join(" + ")
    );
    let weighted =
        FitConfig { weight_column: Some("w".to_string()), ..config("binomial-logit") };
    if let Err(error) = fit_from_formula(&formula, &table(&columns), &weighted) {
        panic!("draw {seed:#x}: {error}");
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
