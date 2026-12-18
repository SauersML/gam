//! Where the best smoothing parameter flattens a weak curve to a line, the default interval is centred
//! on the average over the smoothing parameters, which keeps some of the bend. So it is also in a model
//! that is fitted block by block and in one whose baseline is constrained (#4631).

use crate::support::{Scratch, normal_draws};

const ROWS: usize = 120;

fn place(row: usize) -> f64 {
    (row as f64 + 0.5) / ROWS as f64
}

/// The length of what the best straight line leaves of a curve.
fn bend(curve: &[f64]) -> f64 {
    let level = curve.iter().sum::<f64>() / ROWS as f64;
    let from_line = |slope: f64| {
        curve.iter().enumerate().map(move |(row, value)| value - level - slope * (place(row) - 0.5))
    };
    let along: f64 = from_line(0.0).enumerate().map(|(row, value)| value * (place(row) - 0.5)).sum();
    let square: f64 = (0..ROWS).map(|row| (place(row) - 0.5).powi(2)).sum();
    from_line(along / square).map(|value| value * value).sum::<f64>().sqrt()
}

/// Fits twelve weak waves with a noise of variance one and compares two curves of each prediction, the
/// one at the coefficients and the middle of the default interval. `response` writes the columns beside
/// `x`.
fn assert_bends_stay(
    header: &str,
    response: impl Fn(f64) -> String,
    fit: &[&str],
    curves: impl Fn(&Scratch) -> [Vec<f64>; 2],
) {
    let scratch = Scratch::new();
    let wave = |row: usize| 0.3 * (std::f64::consts::TAU * place(row)).sin();
    let whole = bend(&(0..ROWS).map(wave).collect::<Vec<_>>());
    let mut flattened = 0;
    for seed in 0..12 {
        let mut normal = normal_draws(4631 + seed);
        let table = |of: &mut dyn FnMut(usize) -> f64| -> String {
            let rows = (0..ROWS).map(|row| format!("{},{}\n", place(row), response(of(row))));
            format!("{header}\n{}", rows.collect::<String>())
        };
        scratch.write("data.csv", &table(&mut |row| wave(row) + normal()));
        scratch.write("new.csv", &table(&mut |_| 0.0));
        scratch.gam(&[&["fit", "data.csv"][..], fit, &["--out", "model.gam"]].concat());
        let files = ["predict", "model.gam", "new.csv", "--out", "predicted.csv"];
        scratch.gam(&[&files[..], &["--uncertainty", "--level", "0.95"]].concat());
        let [at_coefficients, middle] = curves(&scratch).map(|curve| bend(&curve));
        if at_coefficients < 0.02 * whole {
            flattened += 1;
            assert!(
                middle > 2.0 * at_coefficients,
                "data set {seed}: a bend of {middle:e} beside {at_coefficients:e} at the coefficients"
            );
        }
    }
    assert!(flattened >= 3, "only {flattened} of 12 data sets have a line at their best strength");
}

#[test]
fn a_curve_beside_a_modelled_noise_keeps_its_bend() {
    let fit = ["y ~ s(x)", "--family", "gaussian", "--predict-noise", "1"];
    assert_bends_stay("x,y", |y| y.to_string(), &fit, |scratch| {
        let of = |name: &str| scratch.column("predicted.csv", name);
        let (lower, upper) = (of("posterior_mean_lower"), of("posterior_mean_upper"));
        let middle = lower.iter().zip(upper).map(|(lower, upper)| 0.5 * (lower + upper)).collect();
        [of("mean_plugin"), middle]
    });
}

#[test]
fn a_log_hazard_beside_a_constrained_baseline_keeps_its_bend() {
    let fit = ["Surv(time, event) ~ s(x)", "--survival-likelihood", "weibull"];
    let life = |y: f64| format!("{},1", y.exp());
    assert_bends_stay("x,time,event", life, &fit, |scratch| {
        let of = |name: &str| scratch.column("predicted.csv", name);
        let index = |survival: f64| (-survival.ln()).ln();
        let (lower, upper) = (of("mean_lower"), of("mean_upper"));
        let middle = lower.iter().zip(upper).map(|(l, u)| 0.5 * (index(*l) + index(u))).collect();
        [of("eta"), middle]
    });
}
