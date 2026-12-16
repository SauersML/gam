//! The bound for the curvature of this penalty was its Hessian, which is indefinite, and the
//! Hessian was the bound (#810). `analytic_penalties/tests.rs` compares the Hessian with
//! differences of the gradient.

use faer::Side;
use gam::faer_ndarray::FaerEigh;
use gam::terms::analytic_penalties::{AnalyticPenalty, DecoderIncoherencePenalty, PsiSlice};
use gam::test_support::rng::TestRng;
use ndarray::{Array1, Array2, array};

#[test]
fn the_bound_is_semidefinite_and_the_hessian_is_not_810() {
    // Two blocks with 2 and 3 rows and 2 columns.
    let size = (2 + 3) * 2;
    let together = array![[0.0, 1.0], [1.0, 0.0]];
    let all = PsiSlice::full(size, None);
    let penalty = DecoderIncoherencePenalty::new(all, vec![2, 3], 2, together, 1.0, false);
    let penalty = penalty.expect("a penalty");
    let mut rng = TestRng::new(810);
    let at: Array1<f64> = (0..size).map(|_| 2.0 * rng.unit() - 1.0).collect();
    let none = Array1::zeros(0);
    let least = |product: &dyn Fn(&Array1<f64>) -> Array1<f64>| {
        let mut matrix = Array2::eye(size);
        for mut column in matrix.columns_mut() {
            let image = product(&column.to_owned());
            column.assign(&image);
        }
        let skew = (&matrix - &matrix.t()).fold(0.0_f64, |most, value| most.max(value.abs()));
        assert!(skew < 1e-12, "not symmetric: {skew}");
        matrix.eigh(Side::Lower).expect("the eigenvalues").0[0]
    };
    let hessian = least(&|v| penalty.hvp(at.view(), none.view(), v.view()));
    let bound = least(&|v| penalty.psd_majorizer_hvp(at.view(), none.view(), v.view()));
    assert!(hessian < -1e-3, "the least eigenvalue of the Hessian is {hessian}");
    assert!(bound > -1e-12, "the least eigenvalue of the bound is {bound}");
}
