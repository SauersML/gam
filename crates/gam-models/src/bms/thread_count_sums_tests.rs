//! The log likelihood, gradient and Hessian of a flexible fit are sums over
//! all rows. The same state must give the same bits however many threads add
//! them.

use super::factored_link_block_3290_tests::empirical_flex_fixture;
use super::*;
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix};
use gam_problem::ParameterBlockState;
use ndarray::{Array1, Array2};
use std::sync::Arc;

/// Eight chunks of the dense sums, so that one thread and eight have different
/// groups to form.
const ROWS: usize = 8 * ROW_CHUNK_SIZE;

#[test]
fn row_sums_of_a_flexible_fit_keep_their_bits_on_any_number_of_threads() {
    let (mut family, fixture_states) = empirical_flex_fixture(3, 0.32);
    let unit = |row: usize, step: f64| ((row as f64 + 0.5) * step).fract();
    let design = |step: f64| {
        Array2::from_shape_fn((ROWS, 2), |(row, column)| {
            if column == 0 { 1.0 } else { unit(row, step) - 0.5 }
        })
    };
    let (marginal_x, slope_x) = (design(0.618_034), design(0.414_214));
    let marginal_beta = Array1::from_vec(vec![0.18, -0.3]);
    let slope_beta = Array1::from_vec(vec![0.32, 0.2]);
    let states = vec![
        ParameterBlockState {
            eta: marginal_x.dot(&marginal_beta),
            beta: marginal_beta,
        },
        ParameterBlockState {
            eta: slope_x.dot(&slope_beta),
            beta: slope_beta,
        },
        ParameterBlockState {
            eta: Array1::zeros(ROWS),
            beta: fixture_states[3].beta.clone(),
        },
    ];
    family.score_warp = None;
    family.y = Arc::new(Array1::from_shape_fn(ROWS, |row| {
        if unit(row, 0.732_051) < 0.4 { 1.0 } else { 0.0 }
    }));
    family.weights = Arc::new(Array1::from_shape_fn(ROWS, |row| 0.6 + 0.4 * unit(row, 0.236_068)));
    family.z = Arc::new(Array1::from_shape_fn(ROWS, |row| 3.6 * unit(row, 0.302_776) - 1.8));
    family.marginal_design = DesignMatrix::Dense(DenseDesignMatrix::from(marginal_x));
    family.slope_design = DesignMatrix::Dense(DenseDesignMatrix::from(slope_x));
    let cache = family
        .build_exact_eval_cache(&states)
        .expect("exact cache");

    let sums = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool")
            .install(|| {
                let log_likelihood = family
                    .log_likelihood_from_exact_cache(&states, &cache)
                    .expect("log likelihood");
                let dense = family
                    .exact_newton_joint_hessian_dense_from_cache(&states, &cache)
                    .expect("dense Hessian");
                let fused = family
                    .exact_newton_joint_fused_gradient_dense_from_cache(&states, &cache)
                    .expect("gradient and dense Hessian");
                let bits = |values: &mut dyn Iterator<Item = &f64>| -> Vec<u64> {
                    values.map(|value| value.to_bits()).collect()
                };
                [
                    ("log likelihood", vec![log_likelihood.to_bits()]),
                    ("dense Hessian", bits(&mut dense.iter())),
                    (
                        "fused log likelihood",
                        vec![fused.gradient.log_likelihood.to_bits()],
                    ),
                    ("fused gradient", bits(&mut fused.gradient.gradient.iter())),
                    ("fused Hessian", bits(&mut fused.hessian.iter())),
                ]
            })
    };
    for ((name, one), (_, eight)) in sums(1).into_iter().zip(sums(8)) {
        let moved = one.iter().zip(&eight).filter(|(a, b)| a != b).count();
        assert_eq!(moved, 0, "{name}: {moved} of {} entries depend on the threads", one.len());
    }
}
