//! How much work the search for three smoothing parameters takes.

use gam::estimate::{FitOptions, fit_gamwith_heuristic_log_lambdas};
use gam::smooth::BlockwisePenalty;
use gam::types::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use gam_math::special::logistic;
use ndarray::{Array1, Array2};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// It once took about 150 evaluations of the criterion at every number of rows, and many hundred
/// fits for given parameters. With the Firth correction each of them costs more (#1575).
#[test]
fn a_logistic_fit_with_three_penalties_takes_few_steps_1575() {
    gam::init_parallelism();
    let (n, k) = (600, 5);
    let mut rng = StdRng::seed_from_u64(1575);
    let mut x = Array2::ones((n, 1 + 3 * k));
    let y = Array1::from_shape_fn(n, |i| {
        let turn = i as f64 / (n as f64 - 1.0);
        let [a, b, c] = [0, 1, 2].map(|j| -1.0 + 2.0 * ((turn + 0.21 * f64::from(j)) % 1.0));
        for (j, at) in [a, b, c].into_iter().enumerate() {
            for power in 1..=k {
                x[[i, j * k + power]] = at.powi(power as i32);
            }
        }
        let odds = 0.9 * a + 0.7 * (b * b - 0.33) + 0.5 * c * c * c - 0.4;
        f64::from(rng.random::<f64>() < logistic(odds))
    });
    // The first power of each covariate has no penalty.
    let penalty = Array2::from_diag(&Array1::from_shape_fn(k, |j| (j * j) as f64));
    let penalties =
        [0, 1, 2].map(|j| BlockwisePenalty::new(1 + j * k..1 + (j + 1) * k, penalty.clone()));
    let link = InverseLink::Standard(StandardLink::Logit);
    for (firth, evaluations, solves) in [(false, 60, 150), (true, 80, 200)] {
        let options = FitOptions {
            max_iter: 200,
            tol: 1e-7,
            nullspace_dims: vec![1; 3],
            firth_bias_reduction: firth,
            ..FitOptions::default()
        };
        let fit = fit_gamwith_heuristic_log_lambdas(
            x.view(),
            y.view(),
            Array1::ones(n).view(),
            Array1::zeros(n).view(),
            &penalties,
            None,
            LikelihoodSpec::new(ResponseFamily::Binomial, link.clone()),
            &options,
        )
        .expect("a fit");
        // Four coefficients have no penalty.
        let edf = fit.edf_total().expect("the degrees of freedom");
        assert!((4.0..=16.0).contains(&edf), "Firth {firth}: {edf} degrees of freedom");
        let took = (fit.outer_cost_evals, fit.inner_pirls_solves);
        eprintln!("Firth {firth}: {took:?} evaluations and fits, {edf} degrees of freedom");
        assert!((1..evaluations).contains(&took.0), "Firth {firth}: {took:?}");
        assert!((1..solves).contains(&took.1), "Firth {firth}: {took:?}");
    }
}
