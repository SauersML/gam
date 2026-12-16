//! The search for the smoothing parameters once took so many full fits that plain Gaussian
//! smooths were up to 24 times slower than with mgcv (#1689, #1757). A count does not
//! depend on the machine; each limit is about three times the count of a good search.

use crate::common::{config, dataset, eta_at, fit_standard, grid};
use gam::test_support::rng::TestRng;

struct Case {
    term: &'static str,
    truth: fn(f64, f64) -> f64,
    n: usize,
    sd: f64,
    error: f64,
    evaluations: usize,
    inner_fits: usize,
}

#[test]
fn gaussian_smooths_need_few_inner_fits() {
    for case in [
        Case {
            term: "smooth(x)",
            truth: |x, _| (5.0 * x).sin() + 0.5 * x,
            n: 400,
            sd: 0.2,
            error: 0.06,
            evaluations: 150,
            inner_fits: 200,
        },
        Case {
            term: "thinplate(x, z)",
            truth: |x, z| (-((x - 0.5).powi(2) + (z - 0.5).powi(2)) / 0.1).exp(),
            n: 1200,
            sd: 0.1,
            error: 0.05,
            evaluations: 180,
            inner_fits: 320,
        },
        Case {
            term: "duchon(x, z)",
            truth: |x, z| (4.0 * x - 2.0).sin() + (3.0 * z - 1.5).cos(),
            n: 500,
            sd: 0.1,
            error: 0.05,
            evaluations: 180,
            inner_fits: 320,
        },
    ] {
        let mut rng = TestRng::new(1689);
        let [x, z] = [0, 1].map(|_| (0..case.n).map(|_| rng.unit()).collect::<Vec<f64>>());
        let y: Vec<f64> =
            x.iter().zip(&z).map(|(&x, &z)| (case.truth)(x, z) + case.sd * rng.normal()).collect();
        let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
        let fit = fit_standard(&format!("y ~ {}", case.term), &data, &config("gaussian"));
        let (evaluations, inner_fits) = (fit.fit.outer_cost_evals, fit.fit.inner_pirls_solves);
        let what = format!("{}: {evaluations} evaluations, {inner_fits} inner fits", case.term);
        eprintln!("{what}, {:?}", fit.kappa_timing.map(|timing| timing.cost_calls));
        assert!(evaluations <= case.evaluations && inner_fits <= case.inner_fits, "{what}");
        let u = grid(30);
        let at: [Vec<f64>; 2] = [0, 1]
            .map(|j| (0..900).map(|i| if j == 0 { u[i / 30] } else { u[i % 30] }).collect());
        let squares = eta_at(&fit, 3, &[(0, &at[0]), (1, &at[1])])
            .into_iter()
            .zip(at[0].iter().zip(&at[1]))
            .map(|(value, (&x, &z))| (value - (case.truth)(x, z)).powi(2));
        let error = (squares.sum::<f64>() / 900.0).sqrt();
        assert!(error < case.error, "{}: the error is {error:.4}", case.term);
    }
}
