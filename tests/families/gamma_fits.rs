//! Gamma fits with a log link that once did not end, or ended with a wrong shape.

use crate::common::{config, dataset, fit_standard};
use gam::test_support::reference::rmse;
use gam::test_support::rng::{Distributions, TestRng};
use gam::{FitConfig, fit_from_formula};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Gamma, Uniform};
use std::f64::consts::{PI, TAU};

/// Noise of mean 1 without chance: means of exponential quantiles in several orders, one for
/// each unit of the shape. Its dispersion is 1 / shape within 2.5 %.
fn noise(n: usize, shape: usize) -> Vec<f64> {
    let quantile = |i: usize| -(-(i as f64 + 0.5) / n as f64).ln_1p();
    let draw = |i: usize| -> f64 {
        let strides = [7919_usize, 6311, 5003, 3571].iter().take(shape).enumerate();
        strides.map(|(k, stride)| quantile((i * stride + 101 * k) % n)).sum()
    };
    (0..n).map(|i| draw(i) / shape as f64).collect()
}

fn log_line(n: usize, [from, to]: [f64; 2], shape: usize, [a, b]: [f64; 2]) -> [Vec<f64>; 2] {
    let x: Vec<f64> =
        (0..n).map(|i| from + (to - from) * i as f64 / (n as f64 - 1.0)).collect();
    let y = x.iter().zip(noise(n, shape)).map(|(x, noise)| (a + b * x).exp() * noise).collect();
    [x, y]
}

/// The criterion was once infinite at each start of the search: for a line (#359), and for
/// smooths of data with little (#511) and with much noise (#2128). The shape once came from the
/// coefficients at the start, so the spread of the mean counted as noise (#678).
#[test]
fn the_shape_is_that_of_the_noise_for_any_mean() {
    for (n, range, shape, line, terms) in [
        (400, [-2.0, 2.0], 1, [0.3, 0.5], "x"),
        (200, [0.0, 1.0], 2, [0.2, 1.5], "s(x, k=10)"),
        (600, [-2.0, 2.0], 4, [0.3, 0.5], "s(x, k=10)"),
        (600, [-2.0, 2.0], 4, [0.5, 0.0], "s(x, k=10)"),
        (600, [-2.0, 2.0], 4, [0.0, 2.0], "s(x, k=10)"),
    ] {
        let [x, y] = log_line(n, range, shape, line);
        let data = dataset(&[("x", &x), ("y", &y)]);
        let fit = fit_standard(&format!("y ~ {terms}"), &data, &config("gamma"));
        assert!(fit.fit.beta.iter().all(|value| value.is_finite()));
        let found = fit.fit.dispersion_phi().expect("a dispersion") * shape as f64;
        let what = format!("{terms} of {n} rows with the mean exp({line:?})");
        assert!((found - 1.0).abs() < 0.1, "{what}: {found} times the dispersion of the noise");
    }
}

/// The mean of a Poisson law fits any positive response, but a count must be an integer.
#[test]
fn only_count_families_refuse_fractions() {
    let [x, y] = log_line(400, [-2.0, 2.0], 1, [0.3, 0.5]);
    let data = dataset(&[("x", &x), ("y", &y)]);
    for terms in ["x", "s(x, k=10)"] {
        let formula = format!("y ~ {terms}");
        let fit = fit_standard(&formula, &data, &config("poisson"));
        assert!(fit.fit.beta.iter().all(|value| value.is_finite()));
        let error = match fit_from_formula(&formula, &data, &config("negative-binomial")) {
            Ok(_) => panic!("fractions as counts"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains(gam_problem::COUNT_RESPONSE_SUPPORT_REQUIREMENT), "{error}");
    }
}

fn gamma_of_shape_4(mean: f64, rng: &mut StdRng) -> f64 {
    Gamma::new(4.0, mean / 4.0).expect("a gamma law").sample(rng)
}

/// Each step of the search once had its own shape, so the gradient was not that of the
/// criterion, and the search ended at the smoothest fit with four degrees of freedom. The search
/// for the range of the Matérn kernel took no gamma response at all.
#[test]
fn a_surface_is_recovered_with_its_degrees_of_freedom_1074() {
    let mut rng = StdRng::seed_from_u64(20260602);
    let unit = Uniform::new(0.0_f64, 1.0).expect("a range");
    let mut columns = [const { Vec::new() }; 4];
    for _ in 0..300 {
        let (x, z) = (unit.sample(&mut rng), unit.sample(&mut rng));
        let eta = 2.0 + (PI * x).sin() * (PI * z).cos();
        let y = gamma_of_shape_4(eta.exp(), &mut rng);
        columns.iter_mut().zip([x, z, y, eta]).for_each(|(column, value)| column.push(value));
    }
    let [x, z, y, eta] = &columns;
    let data = dataset(&[("x", x), ("z", z), ("y", y)]);
    for terms in ["te(x, z, k=7)", "matern(x, z)"] {
        let fit = fit_standard(&format!("y ~ {terms}"), &data, &config("gamma"));
        let edf = fit.fit.edf_total().expect("the degrees of freedom");
        assert!(edf > 6.0, "{terms}: {edf} degrees of freedom, not about 8");
        // Eight degrees of freedom and noise of 0.5 on the log scale leave 0.08.
        let miss = rmse(&fit.design.design.dot(&fit.fit.beta).to_vec(), eta);
        assert!(miss < 0.2, "{terms} misses the surface by {miss}");
    }
}

/// The shape for the search came from a fit that had not ended. It was 1.2 here, and the search
/// ended only on machines that had made this fit before.
#[test]
fn a_first_fit_finds_the_shape_2361() {
    let mut rng = StdRng::seed_from_u64(20260718);
    let unit = Uniform::new(0.0_f64, 1.0).expect("a range");
    let (x, y): (Vec<f64>, Vec<f64>) = (0..800)
        .map(|_| {
            let x = unit.sample(&mut rng);
            (x, gamma_of_shape_4((0.5 + 1.2 * (TAU * x).sin()).exp(), &mut rng))
        })
        .unzip();
    let fit = fit_standard("y ~ s(x)", &dataset(&[("x", &x), ("y", &y)]), &config("gamma"));
    let shape = 1.0 / fit.fit.dispersion_phi().expect("a dispersion");
    assert!((4.0 / 1.5..4.0 * 1.5).contains(&shape), "the shape is {shape}, not 4");
}

/// For a few samples in a hundred the search ended with all 24 degrees of freedom and a large
/// gradient. The first sample is from the report, and nine is right for most.
#[test]
fn no_sample_gets_all_degrees_of_freedom_1426() {
    let link = FitConfig { link: Some("log".to_string()), ..config("gamma") };
    let found = (770013..770023).chain(900000..900010).map(|seed| {
        let mut rng = TestRng::new(seed);
        let (x, y): (Vec<f64>, Vec<f64>) = (0..1500)
            .map(|_| {
                let x = rng.unit();
                let mean = (0.6 * (TAU * x).sin() + 0.6).exp();
                (x, mean / 2.0 * (rng.exponential() + rng.exponential()))
            })
            .unzip();
        let fit = fit_standard("y ~ s(x)", &dataset(&[("x", &x), ("y", &y)]), &link);
        let gradient = fit.fit.outer_gradient_norm;
        assert!(gradient.is_none_or(|g| g <= 1.0), "sample {seed}: the gradient is {gradient:?}");
        let edf = fit.fit.edf_total().expect("the degrees of freedom");
        assert!(edf <= 12.0, "sample {seed} has {edf} degrees of freedom");
        edf
    });
    let most = found.fold(0.0, f64::max);
    assert!(most >= 6.0, "all samples are too smooth, with at most {most} degrees of freedom");
}

/// Most small samples had no fit with a smooth shape while the search for the strengths started
/// from strengths of 1 (#4665).
#[test]
fn a_small_sample_with_a_smooth_shape_has_a_fit_4665() {
    let settings = FitConfig { noise_formula: Some("s(x)".to_string()), ..config("gamma") };
    let unit = Uniform::new(0.0_f64, 1.0).expect("a range");
    for seed in 0..10 {
        let mut rng = StdRng::seed_from_u64(seed);
        let x: Vec<f64> = (0..23).map(|_| unit.sample(&mut rng)).collect();
        let y: Vec<f64> = x.iter().map(|x| gamma_of_shape_4((0.5 * x).exp(), &mut rng)).collect();
        let data = dataset(&[("x", &x), ("y", &y)]);
        if let Err(error) = fit_from_formula("y ~ s(x)", &data, &settings) {
            panic!("seed {seed}: {error}");
        }
    }
}

/// The search looks at the likelihood where the blocks start before it solves anything. The
/// unconstrained start of this shape gives the last row a precision of zero.
#[test]
fn a_search_starts_inside_the_constraints_of_the_shape() {
    let mut y = [0.9, 1.1].repeat(500);
    y.push(20.0);
    let mut z = vec![0.0; 1000];
    z.push(1.0);
    let data = dataset(&[("y", &y), ("z", &z)]);
    for noise in ["linear(z, min=0)", "linear(z, min=0, double_penalty=false)"] {
        let settings = FitConfig { noise_formula: Some(noise.to_string()), ..config("gamma") };
        if let Err(error) = fit_from_formula("y ~ 1", &data, &settings) {
            panic!("`{noise}`: {error}");
        }
    }
}
