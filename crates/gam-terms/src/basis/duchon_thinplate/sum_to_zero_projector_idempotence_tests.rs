#![cfg(test)]
use super::apply_sum_to_zero_constraint;
use ndarray::array;

#[test]
fn sum_to_zero_transform_acts_like_true_projector_under_zz_t() {
    let basis = array![
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    let (constrained, z) = apply_sum_to_zero_constraint(basis.view(), None)
        .expect("sum-to-zero transform should build");
    assert!((&constrained - &basis.dot(&z)).iter().all(|v| v.abs() <= 1e-15));

    let p = z.dot(&z.t());
    let p2 = p.dot(&p);
    let err = (&p2 - &p).mapv(|x| x * x).sum().sqrt();
    assert!(
        err <= 1e-12,
        "Expected ZZ^T to be idempotent to machine precision for a null-space projector, but ||P^2 - P||_F = {err:.3e}"
    );

    let projected = basis.dot(&p);
    let ctp = projected.t().dot(&ndarray::Array1::ones(projected.nrows()));
    let max_abs = ctp.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    assert!(
        max_abs <= 1e-12,
        "Projected basis should satisfy the sum-to-zero constraint column-wise, but max |1^T B P| = {max_abs:.3e}"
    );
}
