//! Fits that were refused although the search for the smoothing parameters had found the best
//! point, since rounding made the criterion jump (#2644, #2671). They keep their first data.

use crate::common::{config, dataset, fit_standard};
use gam::{fit_from_formula, load_csvwith_inferred_schema};
use ndarray::Axis;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};
use std::f64::consts::PI;
use std::path::Path;

fn uniform(rng: &mut StdRng, to: f64) -> f64 {
    Uniform::new(0.0, to).expect("a range").sample(rng)
}

fn normal(rng: &mut StdRng, sd: f64) -> f64 {
    Normal::new(0.0, sd).expect("a standard deviation").sample(rng)
}

/// The penalties of the tensor product differ by a factor of 3.5e19. A Cholesky factor of
/// their sum exists for some smoothing parameters and not for others, and its determinant is
/// off by 20 in the logarithm.
#[test]
fn fits_with_badly_scaled_penalties_are_certified_2644() {
    let mut rng = StdRng::seed_from_u64(7);
    let [mut a, mut b, mut y] = [(); 3].map(|()| Vec::new());
    for i in 0..300 {
        a.push(uniform(&mut rng, 1.0));
        b.push(uniform(&mut rng, 1000.0));
        y.push(a[i] + b[i] + normal(&mut rng, 0.05));
    }
    let scales = dataset(&[("a", &a), ("b", &b), ("y", &y)]);

    let mut rng = StdRng::seed_from_u64(1_039);
    let [mut x0, mut x1, mut x2, mut y] = [(); 4].map(|()| Vec::new());
    for _ in 0..1_500 {
        let t = uniform(&mut rng, 1.0);
        for (x, value) in [(&mut x0, t), (&mut x1, 0.5 + 0.5 * (2.0 * PI * t).sin())] {
            x.push(value.clamp(1e-6, 1.0 - 1e-6));
        }
        x2.push((t * t).clamp(1e-6, 1.0 - 1e-6));
        let truth = (2.0 * PI * t).sin() + 0.5 * (4.0 * PI * t).cos();
        y.push(truth + normal(&mut rng, 0.1));
    }
    let curve = dataset(&[("x0", &x0), ("x1", &x1), ("x2", &x2), ("y", &y)]);

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/datasets/prostate.csv");
    let mut prostate = load_csvwith_inferred_schema(&path).expect("the prostate data");
    let kept: Vec<usize> = (0..prostate.values.nrows()).filter(|i| i % 4 != 0).collect();
    prostate.values = prostate.values.select(Axis(0), &kept);

    let refused: Vec<String> = [
        ("y ~ te(a, b, k=5)", "gaussian", &scales),
        ("y ~ matern(x0, x1, x2, k=16)", "gaussian", &curve),
        ("y ~ s(pc1, k=5) + s(pc2, k=5)", "binomial", &prostate),
    ]
    .into_iter()
    .filter_map(|(formula, family, data)| {
        let error = fit_from_formula(formula, data, &config(family)).err()?;
        Some(format!("{formula}: {error}"))
    })
    .collect();
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}

/// The search over the length scale once took the outcome as it is, and the other search took
/// off its mean. A fit was refused or not by the distance of the mean from 0 (#2671).
#[test]
fn joint_route_outer_criterion_is_invariant_to_the_origin_of_y() {
    let mut rng = StdRng::seed_from_u64(7);
    let mut x: Vec<f64> = (0..15).map(|_| uniform(&mut rng, 1.0)).collect();
    x.sort_by(f64::total_cmp);
    let y: Vec<f64> = x.iter().map(|x| x * x + normal(&mut rng, 0.05)).collect();
    let mean = y.iter().sum::<f64>() / 15.0;
    let [plain, centered, far] = [0.0, -mean, 10.0].map(|shift| {
        let y: Vec<f64> = y.iter().map(|y| y + shift).collect();
        let data = dataset(&[("x", &x), ("y", &y)]);
        fit_standard("y ~ matern(x, nu=5/2)", &data, &config("gaussian")).fit
    });
    let [score, others @ ..] =
        [&plain, &centered, &far].map(|fit| fit.reml_score().expect("a criterion"));
    for other in others {
        assert!((other - score).abs() < 1e-12 * score.abs(), "{other} is not {score}");
    }
    // One coefficient, the intercept, takes the shift.
    let moved = (&far.beta - &plain.beta).mapv(f64::abs);
    let most = moved.fold(0.0_f64, |a, &b| a.max(b));
    assert!((most - 10.0).abs() < 1e-4 && moved.sum() - most < 1e-4, "{moved}");
}
