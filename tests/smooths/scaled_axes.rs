//! `scale_dims=true` lets a radial smooth be rough along one covariate and nearly straight
//! along another.

use crate::common::{config, dataset, eta_at, fit_standard, grid, term_spec};
use gam::basis::{DuchonBasisSpec, DuchonNullspaceOrder, PenaltySource};
use gam::smooth::SmoothBasisSpec;
use gam::test_support::rng::{Distributions, TestRng};
use gam::StandardFitResult;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};
use std::f64::consts::TAU;

/// The Duchon spline of a fit. The logarithms of its scales sum to zero.
fn duchon(fit: &StandardFitResult) -> &DuchonBasisSpec {
    let SmoothBasisSpec::Duchon { spec, .. } = &fit.resolvedspec.smooth_terms[0].basis else {
        panic!("not a Duchon spline: {:?}", fit.resolvedspec.smooth_terms[0].basis);
    };
    let scales = spec.aniso_log_scales.as_deref().expect("a scale for each covariate");
    assert!(scales.len() == 2 && scales.iter().sum::<f64>().abs() < 1e-6, "{scales:?}");
    spec
}

/// A thin-plate spline has one penalty for all directions, and once ignored the option
/// (#1676). It now becomes the Duchon spline with the same kernel, whose slopes along x and
/// z have a penalty each. A second version dropped those outside the Gaussian family.
#[test]
fn a_thin_plate_spline_gets_a_slope_penalty_for_each_covariate() {
    let slope = |family: &str| match family {
        "poisson" => 0.6,
        "binomial" => 1.2,
        _ => 1.0,
    };
    let u = grid(20);
    let at: [Vec<f64>; 2] =
        [0, 1].map(|j| (0..400).map(|i| if j == 0 { u[i / 20] } else { u[i % 20] }).collect());
    for family in ["gaussian", "poisson", "binomial"] {
        let truth = |x: f64, z: f64| 0.3 + slope(family) * ((TAU * x).sin() + 0.3 * z);
        let mut errors = [0.0; 2];
        for seed in 0..3 {
            let mut rng = TestRng::new(1676 + seed);
            let [x, z] = [0, 1].map(|_| (0..600).map(|_| rng.unit()).collect::<Vec<f64>>());
            let y: Vec<f64> = x
                .iter()
                .zip(&z)
                .map(|(&x, &z)| match (family, truth(x, z)) {
                    ("poisson", eta) => rng.poisson(eta.exp()) as f64,
                    ("binomial", eta) => f64::from(rng.unit() < 1.0 / (1.0 + (-eta).exp())),
                    (_, eta) => eta + 0.3 * rng.normal(),
                })
                .collect();
            let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
            let scaled = fit_standard("y ~ tps(x, z, scale_dims=true)", &data, &config(family));
            let spec = duchon(&scaled);
            assert_eq!((spec.power, &spec.length_scale), (0.0, &None), "{family}");
            assert_eq!(spec.nullspace_order, DuchonNullspaceOrder::Linear, "{family}");
            let penalties = &scaled.design.smooth.terms[0].active_penalties;
            let has = |source| penalties.iter().any(|penalty| penalty.info.source == source);
            assert!(has(PenaltySource::Primary), "{family}: no bending energy");
            assert!(has(PenaltySource::OperatorMass), "{family}: no penalty on the values");
            assert!((0..2).all(|axis| has(PenaltySource::OperatorRelevance { axis })), "{family}");
            assert!(!has(PenaltySource::OperatorTension), "{family}: a slope is counted twice");

            let plain = fit_standard("y ~ tps(x, z)", &data, &config(family));
            let basis = &plain.resolvedspec.smooth_terms[0].basis;
            assert!(matches!(basis, SmoothBasisSpec::ThinPlate { .. }), "{family}: {basis:?}");
            for (error, fit) in errors.iter_mut().zip([&scaled, &plain]) {
                let values = eta_at(fit, 3, &[(0, &at[0]), (1, &at[1])]);
                let squares = values
                    .iter()
                    .zip(at[0].iter().zip(&at[1]))
                    .map(|(value, (&x, &z))| (value - truth(x, z)).powi(2));
                *error += (squares.sum::<f64>() / 400.0).sqrt() / 3.0;
            }
        }
        let [scaled, plain] = errors;
        eprintln!("{family}: the mean error is {scaled:.4} with scales, {plain:.4} without");
        assert!(scaled <= plain, "{family}: {scaled:.4} with scales, {plain:.4} without");
    }
}

/// What a thin plate with scales cannot honour is refused by name.
#[test]
fn a_thin_plate_with_scales_refuses_what_it_would_drop() {
    let u = grid(50);
    let data = dataset(&[("x", &u), ("z", &u), ("y", &u)]);
    for (term, reason) in [
        ("s(x, bs='tps', scale_dims=true)", "at least two covariates"),
        ("tps(x, z, scale_dims=true, double_penalty=true)", "drop double_penalty="),
        ("tps(x, z, scale_dims=true, length_scale=1)", "drop one of the two"),
    ] {
        let error = term_spec(&format!("y ~ {term}"), &data).expect_err(term);
        assert!(error.contains(reason), "{term}: {error}");
    }
}

/// The search for the scales tries values at which the kernel does not exist. One such value
/// once ended the whole fit (#382).
#[test]
fn a_scale_without_a_kernel_does_not_end_the_search() {
    let mut rng = StdRng::seed_from_u64(13);
    let normal = Normal::new(0.0, 1.0).expect("a deviation");
    let [mut x, mut z, mut y] = [(); 3].map(|()| Vec::new());
    for _ in 0..500 {
        let [a, b, noise] = [(); 3].map(|()| normal.sample(&mut rng));
        x.push(a);
        z.push(b);
        y.push(a * a + 0.5 * b + 0.1 * noise);
    }
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    let mean = y.iter().sum::<f64>() / 500.0;
    let total: f64 = y.iter().map(|y| (y - mean).powi(2)).sum();
    for options in ["", ", power=1, length_scale=auto"] {
        let term = &format!("duchon(x, z, centers=15, scale_dims=true{options})");
        let fit = fit_standard(&format!("y ~ {term}"), &data, &config("gaussian"));
        let values = eta_at(&fit, 3, &[(0, &x), (1, &z)]);
        let left: f64 = values.iter().zip(&y).map(|(value, y)| (value - y).powi(2)).sum();
        eprintln!("{term}: {:?}, {:.4} is left", duchon(&fit).aniso_log_scales, left / total);
        assert!(left < 0.5 * total, "{term}: {left} of {total} is left");
    }
}
