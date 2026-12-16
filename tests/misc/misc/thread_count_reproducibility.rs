//! A fit gives the same bits with every number of threads.

use crate::common::{config, dataset};
use gam::test_support::cli_harness::run_capture_or_panic;
use gam::test_support::rng::TestRng;
use gam::{FitConfig, FitResult, fit_from_formula};
use gam_math::probability::normal_cdf;
use gam_math::special::logistic;
use std::process::Command;

/// Rows enough for the sums over rows to be cut into several blocks.
const MANY: usize = 40_000;

/// Print the number of threads and every digit of some fits. The test below runs this one in
/// processes of its own, because a process has one pool of threads.
#[test]
fn fits_print_every_digit() {
    let mut curve = [(); 5].map(|()| Vec::new());
    for i in 0..240 {
        let x = -2.4 + 4.8 * f64::from(i) / 239.0;
        let wave = (2.1 * x).sin() + 0.15 * (5.3 * x).cos();
        let death = (1.3 - 0.45 * x + 0.12 * wave).exp();
        let end = 5.0 + f64::from(i * 29 % 31) / 5.0;
        let row = [
            x,
            wave + 0.07 * (f64::from(i * 37 % 17) - 8.0),
            f64::from(f64::from(i * 53 % 101) / 101.0 < logistic(wave)),
            death.min(end),
            f64::from(death <= end),
        ];
        curve.iter_mut().zip(row).for_each(|(column, value)| column.push(value));
    }
    let [x, y, hit, time, event] = &curve;
    let curve = dataset(&[("x", x), ("y", y), ("hit", hit), ("time", time), ("event", event)]);

    // The three covariates visit their values in different orders.
    let [x1, x2, x3] = [1, 7_919, 104_729].map(|stride| -> Vec<f64> {
        (0..MANY).map(|i| -2.4 + 4.8 * (i * stride % MANY) as f64 / MANY as f64).collect()
    });
    let y: Vec<f64> = (0..MANY)
        .map(|i| {
            let mean = (2.1 * x1[i]).sin() + 0.5 * x2[i] * x2[i] - 0.3 * (1.7 * x3[i]).cos();
            mean + 0.07 * ((i * 37 % 17) as f64 - 8.0)
        })
        .collect();
    let many = dataset(&[("x1", &x1), ("x2", &x2), ("x3", &x3), ("y", &y)]);

    let mut rng = TestRng::new(1045);
    let mut plane = [(); 4].map(|()| Vec::new());
    for _ in 0..1200 {
        let [x1, x2] = [(); 2].map(|()| 4.0 * rng.unit() - 2.0);
        let z = rng.normal();
        let eta = (0.8 * x1).sin() + 0.5 * (0.6 * x2).cos() + (0.3 + 0.2 * x1) * z;
        let row = [x1, x2, z, f64::from(rng.unit() < normal_cdf(eta))];
        plane.iter_mut().zip(row).for_each(|(column, value)| column.push(value));
    }
    let [x1, x2, z, y] = &plane;
    let plane = dataset(&[("x1", x1), ("x2", x2), ("z", z), ("y", y)]);

    let survival = FitConfig {
        survival_likelihood: Some("transformation".to_string()),
        time_basis: "ispline".to_string(),
        time_num_internal_knots: 2,
        ..FitConfig::default()
    };
    let surface = "matern(x1, x2, nu=1.5, centers=4, length_scale=1)";
    let slope = FitConfig {
        z_column: Some("z".to_string()),
        slope_formula: Some(surface.to_string()),
        ..config("bernoulli-marginal-slope")
    };
    let surface = format!("y ~ {surface}");
    println!("\nTHREADS {}", gam::parallel::install(rayon::current_num_threads));
    for (formula, data, settings) in [
        ("y ~ s(x, k=10)", &curve, config("gaussian")),
        ("hit ~ s(x, k=10)", &curve, config("binomial")),
        ("Surv(time, event) ~ s(x, k=8) + survmodel(spec=net)", &curve, survival),
        ("y ~ s(x1, k=12) + s(x2, k=12) + s(x3, k=12)", &many, config("gaussian")),
        ("y ~ te(x1, x2, k=5) + s(x3, bc=anchored)", &many, config("gaussian")),
        (surface.as_str(), &plane, slope),
    ] {
        let fit = match fit_from_formula(formula, data, &settings) {
            Ok(FitResult::Standard(fit)) => fit.fit,
            Ok(FitResult::SurvivalTransformation(fit)) => fit.fit,
            Ok(FitResult::BernoulliMarginalSlope(fit)) => fit.fit,
            Ok(_) => panic!("{formula}: another kind of fit"),
            Err(error) => panic!("{formula}: {error}"),
        };
        // This form of a number names one value only.
        let beta: Vec<f64> = fit.blocks.iter().flat_map(|block| block.beta.to_vec()).collect();
        let (score, steps) = (fit.reml_score(), fit.outer_iterations);
        let lambdas = fit.lambdas.to_vec();
        println!("FIT {formula}: {:?}", (beta, lambdas, fit.log_likelihood, score, steps));
    }
}

#[test]
fn a_fit_does_not_depend_on_the_number_of_threads() {
    let (_, module) = module_path!().split_once("::").expect("a module of the suite");
    let printer = format!("{module}::fits_print_every_digit");
    let run = |threads: &str| -> Vec<String> {
        let mut command = Command::new(std::env::current_exe().expect("this program"));
        command.args(["--exact", &printer, "--nocapture"]).env("RAYON_NUM_THREADS", threads);
        let text = run_capture_or_panic(command, &format!("the fits with {threads} threads"));
        assert!(text.lines().any(|line| line == format!("THREADS {threads}")), "{text}");
        text.lines().filter(|line| line.starts_with("FIT ")).map(str::to_string).collect()
    };
    let expected = run("1");
    assert_eq!(expected.len(), 6, "{expected:?}");
    for threads in ["1", "2", "2", "8", "8"] {
        for (fit, expected) in run(threads).iter().zip(&expected) {
            assert_eq!(fit, expected, "with {threads} threads");
        }
    }
}
