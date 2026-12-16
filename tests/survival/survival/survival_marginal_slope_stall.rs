//! A survival marginal-slope fit of the size and shape at which one failed in use: the inner
//! solve gave up on every start, with nearly the whole gradient left in the block of the
//! baseline (#979). With fewer events a fit of this shape fails in another place.

use crate::common::dataset;
use gam::test_support::rng::{Distributions, TestRng};
use gam::{FitConfig, fit_from_formula};

const ROWS: usize = 195_780;

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / ROWS as f64
}

#[test]
fn survival_marginal_slope_pc_duchon_production_shape_fit_converges() {
    #[cfg(target_os = "macos")]
    gam::gpu::configure_global_policy(gam::gpu::GpuPolicy::Off);
    let mut rng = TestRng::new(0xA0B10B);
    let [mut a, mut b, mut c, mut sex, mut z, mut entry, mut exit] =
        [const { Vec::new() }; 7];
    for _ in 0..ROWS {
        a.push((0.0243522 + 0.042 * rng.normal()).clamp(-0.339466, 0.118391));
        b.push((0.0807963 + 0.030 * rng.normal()).clamp(-0.186896, 0.144561));
        c.push((-0.00891745 + 0.036 * rng.normal()).clamp(-0.313383, 0.0562003));
        sex.push(f64::from(rng.unit() < 0.391184));
        z.push(rng.normal());
        let start = (45.0827 + 18.0 * rng.normal()).clamp(1.54689, 121.963);
        let end = start + rng.gamma(1.7, 4.4) + 0.05;
        entry.push(start);
        exit.push(end.min(122.47).max(start + 1e-3));
    }
    let center = mean(&z);
    let sd = mean(&z.iter().map(|z| (z - center).powi(2)).collect::<Vec<_>>()).sqrt();
    z.iter_mut().for_each(|z| *z = (*z - center) / sd);

    // Half of the rows end with an event.
    let centers = [&a, &b, &c].map(|values| mean(values));
    let risk: Vec<f64> = (0..ROWS)
        .map(|i| {
            let place = 2.4 * (a[i] - centers[0]) - 1.6 * (b[i] - centers[1])
                + 1.9 * (c[i] - centers[2]);
            0.34 * z[i] + 0.15 * sex[i] + place + rng.normal()
        })
        .collect();
    let mut sorted = risk.clone();
    sorted.sort_by(f64::total_cmp);
    let event: Vec<f64> = risk.iter().map(|&risk| f64::from(risk >= sorted[ROWS / 2])).collect();

    let data = dataset(&[
        ("entry", &entry),
        ("exit", &exit),
        ("event", &event),
        ("sex", &sex),
        ("z", &z),
        ("a", &a),
        ("b", &b),
        ("c", &c),
    ]);
    let surface = "duchon(a, b, c, centers=10, order=1)";
    let config = FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some(surface.to_string()),
        baseline_target: "linear".to_string(),
        ..FitConfig::default()
    };
    let formula = format!("Surv(entry, exit, event) ~ {surface} + sex");
    if let Err(error) = fit_from_formula(&formula, &data, &config) {
        panic!("{ROWS} rows: {error}");
    }
}
