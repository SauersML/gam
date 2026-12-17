//! A Gaussian identity fit forms `XᵀWX` once, because its weights never move, and
//! the sparse REML path adds each trial penalty to the kept product. The system it
//! factors has to be the one a fresh product gives, to the last bit, and the one
//! the dense design gives.

use faer::sparse::{SparseColMat, Triplet};
use gam::matrix::SparseDesignMatrix;
use gam::pirls::assemble_and_factor_sparse_penalized_system;
use ndarray::{Array1, Array2};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const N: usize = 10_000;
const SEED: u64 = 0xC0FFEE_5EED_1234;

fn build_cylinder_design(n: usize) -> SparseColMat<usize, f64> {
    // Cylinder-style sparse design: tensor product of a periodic θ basis
    // (m_theta marginal cells) with a height-h basis (m_h cells). Each row
    // is one observation with band support, so X is highly sparse and the
    // X'WX SpGEMM has a non-trivial fill pattern — matching the structural
    // shape of the production cylinder fits the cache targets.
    let m_theta: usize = 16;
    let m_h: usize = 12;
    let p = m_theta * m_h;

    let mut rng = StdRng::seed_from_u64(SEED);
    let mut triplets = Vec::<Triplet<usize, usize, f64>>::with_capacity(n * 4);
    for i in 0..n {
        // Sample a θ-cell index and an h-cell index; each row touches a
        // 2x2 cell window in the tensor (linear in both axes), giving 4
        // nonzeros per row.
        let t = rng.random_range(0..m_theta);
        let t1 = (t + 1) % m_theta;
        let h = rng.random_range(0..(m_h - 1));
        let h1 = h + 1;
        let alpha: f64 = rng.random_range(0.1..0.9);
        let beta: f64 = rng.random_range(0.1..0.9);
        for (jt, wt) in [(t, 1.0 - alpha), (t1, alpha)] {
            for (jh, wh) in [(h, 1.0 - beta), (h1, beta)] {
                let col = jh * m_theta + jt;
                triplets.push(Triplet::new(i, col, wt * wh));
            }
        }
    }
    SparseColMat::try_new_from_triplets(n, p, &triplets).expect("build cylinder sparse")
}

fn random_weights(n: usize, seed: u64) -> Array1<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    // Positive priorweights; in Gaussian-Identity production the cache is
    // built once at the user-supplied priorweights and reused, so we use
    // an irregular distribution to stress the cache pattern.
    Array1::from_shape_fn(n, |_| rng.random_range(0.25..2.0))
}

#[test]
fn sparse_system_from_a_kept_product_is_the_fresh_one_bitwise() {
    let x = SparseDesignMatrix::new(build_cylinder_design(N));
    let p = x.ncols();
    let weights = random_weights(N, SEED ^ 0xA5A5);
    let s_lambda = Array2::from_diag_elem(p, 1.5);

    let kept = x.xt_diag_x_upper(&weights).expect("kept product");
    let [fresh, from_kept] = [None, Some(&kept)].map(|kept| {
        assemble_and_factor_sparse_penalized_system(&x, &weights, &s_lambda, kept)
            .expect("sparse penalized system")
            .h_sparse
    });
    assert_eq!(fresh.symbolic().col_ptr(), from_kept.symbolic().col_ptr());
    assert_eq!(fresh.symbolic().row_idx(), from_kept.symbolic().row_idx());
    assert_eq!(fresh.val(), from_kept.val());

    let dense = x.to_dense_arc();
    let weighted = &*dense * &weights.insert_axis(ndarray::Axis(1));
    let expected = dense.t().dot(&weighted) + &s_lambda;
    let mut stored = Array2::<f64>::zeros((p, p));
    for col in 0..p {
        for index in fresh.symbolic().col_range(col) {
            stored[[fresh.symbolic().row_idx()[index], col]] = fresh.val()[index];
        }
    }
    for ((row, col), &value) in stored.indexed_iter() {
        let target = if row <= col { expected[[row, col]] } else { 0.0 };
        assert!((value - target).abs() <= 1e-9, "[{row}, {col}]: {value} for {target}");
    }
}
