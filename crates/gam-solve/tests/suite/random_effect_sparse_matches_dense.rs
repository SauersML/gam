//! A factor with many levels is fitted with a sparse design, whose penalized normal matrix gets a
//! sparse factorization. The same model with a dense design must have the same criterion and the
//! same optimum. The smooth block has two penalties on one range, as `s(x)` has.

use faer::sparse::{SparseColMat, Triplet};
use gam_linalg::matrix::DesignMatrix;
use gam_linalg_test_support::coefficient_difference_penalty;
use gam_problem::LikelihoodSpec;
use gam_solve::estimate::{
    ExternalOptimOptions, evaluate_externalcost, optimize_external_designwith_heuristic_log_lambdas,
};
use gam_terms::smooth::BlockwisePenalty;
use ndarray::{Array1, Array2};

const LEVELS: usize = 160;
const ROWS: usize = LEVELS * 15;
const SMOOTH: usize = 4;
const COLUMNS: usize = 1 + SMOOTH + LEVELS;

fn response_and_design() -> (Array1<f64>, Array2<f64>) {
    let mut y = Array1::zeros(ROWS);
    let mut design = Array2::zeros((ROWS, COLUMNS));
    for row in 0..ROWS {
        // Each level sees the whole range of the covariate.
        let level = row % LEVELS;
        let t = (row as f64 + 0.5) / ROWS as f64;
        let angle = std::f64::consts::TAU * t;
        let waves = [angle.sin(), angle.cos(), (2.0 * angle).sin(), (2.0 * angle).cos()];
        design[[row, 0]] = 1.0;
        for (j, wave) in waves.into_iter().enumerate() {
            design[[row, 1 + j]] = wave;
        }
        design[[row, 1 + SMOOTH + level]] = 1.0;
        let effect = 0.8 * (level as f64 * 2.399_963).sin();
        let noise = 0.3 * (row as f64 * 12.989_8).sin() * (row as f64 * 0.618_034).cos();
        y[row] = 1.0 + (6.0 * t).sin() + effect + noise;
    }
    (y, design)
}

/// Second differences of the four coefficients, the projector onto the sequences that have none,
/// and a ridge on the levels.
fn penalties() -> Vec<BlockwisePenalty> {
    let line = Array2::from_shape_fn((SMOOTH, SMOOTH), |(i, j)| {
        0.25 + (i as f64 - 1.5) * (j as f64 - 1.5) / 5.0
    });
    let smooth = 1..1 + SMOOTH;
    vec![
        BlockwisePenalty::new(smooth.clone(), coefficient_difference_penalty(SMOOTH, 2)),
        BlockwisePenalty::new(smooth, line),
        BlockwisePenalty::new(1 + SMOOTH..COLUMNS, Array2::eye(LEVELS)),
    ]
}

fn options() -> ExternalOptimOptions {
    ExternalOptimOptions {
        family: LikelihoodSpec::gaussian_identity(),
        latent_cloglog: None,
        mixture_link: None,
        optimize_mixture: false,
        sas_link: None,
        optimize_sas: false,
        compute_inference: false,
        skip_rho_posterior_inference: true,
        max_iter: 200,
        tol: 1e-9,
        nullspace_dims: vec![2, 2, 0],
        linear_constraints: None,
        firth_bias_reduction: None,
        rho_prior: Default::default(),
        persistent_warm_start_store: None,
    }
}

#[test]
fn many_level_random_effect_sparse_fit_matches_the_dense_fit() {
    let (y, dense) = response_and_design();
    let entries: Vec<_> = dense
        .indexed_iter()
        .filter(|&(_, &value)| value != 0.0)
        .map(|((row, column), &value)| Triplet::new(row, column, value))
        .collect();
    let sparse = SparseColMat::<usize, f64>::try_new_from_triplets(ROWS, COLUMNS, &entries);
    let designs: [DesignMatrix; 2] = [dense.into(), sparse.expect("a sparse design").into()];
    let (ones, zeros) = (Array1::ones(ROWS), Array1::zeros(ROWS));
    let (penalties, options) = (penalties(), options());
    let [dense, sparse] = designs.each_ref().map(|design| {
        let fit = optimize_external_designwith_heuristic_log_lambdas(
            y.view(),
            ones.view(),
            design.clone(),
            zeros.view(),
            penalties.clone(),
            None,
            &options,
        );
        let fit = fit.expect("a fit");
        assert!(fit.outer_converged);
        fit
    });
    let close = |what: &str, [dense, sparse]: [f64; 2], limit: f64| {
        assert!((sparse - dense).abs() <= limit, "{what}: sparse {sparse:e}, dense {dense:e}");
    };

    let rho = &dense.log_lambdas;
    let at_the_dense_optimum = designs.map(|design| {
        let (y, ones, zeros) = (y.view(), ones.view(), zeros.view());
        evaluate_externalcost(y, ones, design, zeros, &penalties, &options, rho)
            .expect("the criterion")
    });
    let limit = 1e-9 * at_the_dense_optimum[0].abs().max(1.0);
    close("criterion at one point", at_the_dense_optimum, limit);

    // Both searches stop on the same evidence (#3294).
    let best = [&dense, &sparse].map(|fit| fit.reml_score.expect("a criterion"));
    close("criterion at the optimum", best, 1e-9 * best[0].abs().max(1.0));
    assert_eq!(dense.log_lambdas.len(), sparse.log_lambdas.len());
    for (&dense, &sparse) in dense.log_lambdas.iter().zip(&sparse.log_lambdas) {
        close("logarithm of a smoothing parameter", [dense, sparse], 1e-4);
    }
    assert_eq!(dense.beta.len(), sparse.beta.len());
    let largest = dense.beta.iter().fold(1.0_f64, |most, value| most.max(value.abs()));
    for (&dense, &sparse) in dense.beta.iter().zip(&sparse.beta) {
        close("coefficient", [dense, sparse], 1e-6 * largest);
    }
}
