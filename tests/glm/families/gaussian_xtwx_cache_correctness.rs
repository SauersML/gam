//! With the identity link, `X'WX` and `X'W(y - offset)` of a Gaussian fit do not change with the
//! smoothing parameter, so a search forms them once. A fit from these products and a fit that forms
//! them from the rows must both solve the penalized normal equations.

use faer::Side;
use gam::construction::canonicalize_penalty_spec;
use gam::estimate::PenaltySpec;
use gam::pirls::{
    GaussianFixedCache, GaussianReferenceFit, PenaltyConfig, PirlsConfig, PirlsCoordinateFrame,
    PirlsProblem, fit_model_for_fixed_rho,
};
use gam::types::{
    GlmLikelihoodSpec, InverseLink, LikelihoodSpec, LogSmoothingParamsView, StandardLink,
};
use gam_linalg::faer_ndarray::FaerCholesky;
use ndarray::{Array1, Array2, Axis, array};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const ROWS: usize = 10_000;
const COLUMNS: usize = 32;

#[test]
fn stored_products_and_rows_give_the_penalized_solution() {
    let mut rng = StdRng::seed_from_u64(0xCACE_1DEE_BEEF_F00D);
    let x = Array2::from_shape_fn((ROWS, COLUMNS), |(_, j)| {
        if j == 0 { 1.0 } else { rng.random_range(-1.0..1.0) }
    });
    let mut draws = |low: f64, high: f64| {
        Array1::from_shape_fn(ROWS, |_| rng.random_range(low..high))
    };
    let (weights, offset, noise) = (draws(0.2, 3.0), draws(-2.0, 2.0), draws(-0.1, 0.1));
    let centered = x.dot(&Array1::from_shape_fn(COLUMNS, |j| 0.7 / (j + 1) as f64)) + noise;
    let y = &centered + &offset;
    let centered = &y - &offset;
    let weighted = &x * &weights.view().insert_axis(Axis(1));
    let moment = weighted.t().dot(&centered);
    let products = GaussianFixedCache {
        xtwx_orig: x.t().dot(&weighted),
        xtwy_orig: moment.clone(),
        // The fit with every coefficient zero.
        reference: GaussianReferenceFit {
            beta: Array1::zeros(COLUMNS),
            score: moment,
            weighted_rss: (&weights * &centered).dot(&centered),
        },
        xtwx_sparse_orig: None,
    };
    // A ridge on every coefficient but the intercept.
    let mut ridge = Array2::<f64>::eye(COLUMNS);
    ridge[[0, 0]] = 0.0;
    let penalty =
        canonicalize_penalty_spec(&PenaltySpec::Dense(ridge.clone()), COLUMNS, 0, "a ridge")
            .expect("a penalty")
            .expect("a penalty that is not zero");
    let config = PirlsConfig {
        likelihood: GlmLikelihoodSpec::canonical(LikelihoodSpec::gaussian_identity()),
        link_kind: InverseLink::Standard(StandardLink::Identity),
        max_iterations: 200,
        convergence_tolerance: 1e-12,
        firth_bias_reduction: false,
        initial_lm_lambda: None,
    };
    for rho in [-3.0_f64, -1.0, 0.0, 0.3, 1.0, 3.0, 6.0] {
        let system = &products.xtwx_orig + &(&ridge * rho.exp());
        let factor = system.cholesky(Side::Lower).expect("a positive matrix");
        let exact = factor.solvevec(&products.xtwy_orig);
        for (from, cache) in [("rows", None), ("stored products", Some(&products))] {
            let fit = fit_model_for_fixed_rho(
                LogSmoothingParamsView::new(array![rho].view()).expect("a finite value"),
                PirlsProblem {
                    x: x.view(),
                    offset: offset.view(),
                    y: y.view(),
                    priorweights: weights.view(),
                    gaussian_fixed_cache: cache,
                    glm_first_step_gram: None,
                },
                PenaltyConfig {
                    canonical_penalties: std::slice::from_ref(&penalty),
                    reparam_invariant: None,
                    p: COLUMNS,
                    coefficient_lower_bounds: None,
                    linear_constraints_original: None,
                },
                &config,
                None,
            );
            let (fit, _) = fit.expect("a fit");
            let beta = match fit.coordinate_frame {
                PirlsCoordinateFrame::OriginalSparseNative => fit.beta_transformed.as_ref().clone(),
                PirlsCoordinateFrame::TransformedQs => {
                    fit.reparam_result.qs.dot(fit.beta_transformed.as_ref())
                }
            };
            let gap = &beta - &exact;
            let gap = (gap.dot(&gap) / exact.dot(&exact)).sqrt();
            assert!(gap < 1e-10, "from the {from} at rho {rho}: off by {gap:e} of the solution");
        }
    }
}
