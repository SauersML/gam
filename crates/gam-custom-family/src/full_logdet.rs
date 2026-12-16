//! `log|M|` over every direction of a penalized joint Hessian
//! `M = B + Σ_k λ_k R_kᵀR_k`, where `B` holds everything but the penalties.
//!
//! A pseudo-log-determinant keeps the eigenvalues of `M` above `p·ε·λ_max(M)`. At a large
//! `λ_k` that cut passes the curvature of `B`, and directions the data determine well drop
//! out with the unresolved ones. The value then lacks `½·ln σ` for each eigenvalue `σ` it
//! lost, so two evaluations that lost different directions cannot be compared as they are.
//!
//! The directions are lost in the sum, not in its terms. In coordinates `T` that already
//! separate the heavy directions from the light ones, `TᵀMT` is formed from `R_k·T`, where
//! a direction `R_k` does not see stays small instead of cancelling, and with a unit
//! diagonal it is well conditioned.

use crate::blockwise_solve::symmetrize_dense_in_place;
use faer::Side;
use gam_linalg::faer_ndarray::FaerEigh;
use gam_linalg::roundoff::{accumulation_growth, symmetric_spectrum_rounding_band};
use ndarray::{Array1, Array2, s};

/// A penalty `λ·RᵀR` on the columns of the joint coefficient vector from `start` on.
pub(crate) struct WeightedRoot<'a> {
    pub(crate) lambda: f64,
    pub(crate) root: &'a Array2<f64>,
    pub(crate) start: usize,
}

impl WeightedRoot<'_> {
    /// `√λ·R·T`.
    fn through(&self, basis: &Array2<f64>) -> Array2<f64> {
        let columns = self.start..self.start + self.root.ncols();
        self.root.dot(&basis.slice(s![columns, ..])) * self.lambda.sqrt()
    }

    /// `√λ·|R|·|T|`, what the entries of [`Self::through`] are rounded against.
    fn magnitude(&self, basis: &Array2<f64>) -> Array2<f64> {
        let columns = self.start..self.start + self.root.ncols();
        let basis = basis.slice(s![columns, ..]).mapv(f64::abs);
        self.root.mapv(f64::abs).dot(&basis) * self.lambda.sqrt()
    }
}

/// `log|M|` and a bound on its rounding error.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FullLogdet {
    pub(crate) value: f64,
    pub(crate) error: f64,
}

/// `log|M|` over every direction, or `None` when `M` is not positive definite beyond
/// rounding: a direction neither `B` nor a penalty determines, or a saddle.
pub(crate) fn full_logdet(
    curvature: &Array2<f64>,
    roots: &[WeightedRoot<'_>],
) -> Option<FullLogdet> {
    let p = curvature.nrows();
    let mut basis = Array2::<f64>::eye(p);
    let mut value = 0.0;
    let mut spectrum = Array1::<f64>::zeros(p);
    let mut formation = 0.0;
    // The logarithms' sizes, which their sum is rounded against.
    let mut logs = 0.0;
    // The first round finds the coordinates, the second one measures in them.
    for _ in 0..2 {
        let mut congruent = basis.t().dot(curvature).dot(&basis);
        for root in roots {
            let half = root.through(&basis);
            congruent += &half.t().dot(&half);
        }
        let scales = congruent.diag().mapv(f64::sqrt);
        if !scales.iter().all(|&scale| scale.is_finite() && scale > 0.0) {
            return None;
        }
        basis /= &scales;
        congruent /= &scales;
        congruent = congruent.t().to_owned() / &scales;
        symmetrize_dense_in_place(&mut congruent);
        value += 2.0 * scales.mapv(f64::ln).sum();
        logs += 2.0 * scales.mapv(|scale| scale.ln().abs()).sum();
        formation = formation_band(curvature, roots, &basis);
        let (values, vectors) = congruent.eigh(Side::Lower).ok()?;
        basis = basis.dot(&vectors);
        spectrum = values;
    }
    let band = formation + symmetric_spectrum_rounding_band(spectrum.as_slice()?);
    if !spectrum.iter().all(|&sigma| sigma > band) {
        return None;
    }
    logs += spectrum.mapv(|sigma| sigma.ln().abs()).sum();
    Some(FullLogdet {
        value: value + spectrum.mapv(f64::ln).sum(),
        // An eigenvalue moves by at most the band. The rest is the sum of the logarithms and
        // what the computed eigenvectors' determinant misses of one.
        error: spectrum.mapv(|sigma| -(-band / sigma).ln_1p()).sum()
            + accumulation_growth(8 * p) * (p as f64 + logs),
    })
}

/// A bound on the spectral norm of the rounding error in `TᵀMT`: each entry is a sum of
/// inner products, rounded against the same sums of absolute values.
fn formation_band(
    curvature: &Array2<f64>,
    roots: &[WeightedRoot<'_>],
    basis: &Array2<f64>,
) -> f64 {
    let size = basis.mapv(f64::abs);
    let mut terms = size.t().dot(&curvature.mapv(f64::abs)).dot(&size);
    let mut rows = 0;
    for root in roots {
        // Both factors of `(R·T)ᵀ(R·T)` carry the error of `R·T`.
        let cross = root.through(basis).mapv(f64::abs).t().dot(&root.magnitude(basis));
        terms += &cross;
        terms += &cross.t();
        rows = rows.max(root.root.nrows());
    }
    let depth = 2 * (curvature.nrows() + 2) + rows + roots.len();
    accumulation_growth(depth) * terms.iter().map(|term| term * term).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_problem::PseudoLogdetMode;
    use gam_solve::estimate::reml::reml_outer_engine::{
        DenseSpectralOperator, HessianFactorization,
    };
    use ndarray::array;

    /// Tridiagonal with 2 and -1: its determinant is `n + 1`.
    fn second_differences(n: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, n), |(i, j)| match i.abs_diff(j) {
            0 => 2.0,
            1 => -1.0,
            _ => 0.0,
        })
    }

    /// One heavy penalty of rank one leaves three of four directions to the data. The
    /// matrix determinant lemma gives the determinant exactly:
    /// `|B + λrrᵀ| = |B|·(1 + λ·rᵀB⁻¹r)`, with `|B| = 5` and `rᵀB⁻¹r = 78.8`.
    #[test]
    fn directions_a_heavy_penalty_hides_are_counted() {
        let curvature = second_differences(4);
        let root = array![[1.0, 2.0, 3.0, 5.0]];
        for lambda in [1.0_f64, 1e8, 1e16, 1e20] {
            let exact = 5.0_f64.ln() + (78.8 * lambda).ln_1p();
            let full = full_logdet(&curvature, &[WeightedRoot { lambda, root: &root, start: 0 }])
                .expect("positive definite");
            assert!(
                (full.value - exact).abs() <= full.error + 4.0 * f64::EPSILON * exact,
                "lambda={lambda:e}: {full:?} against {exact}"
            );
            assert!(full.error < 1e-2, "lambda={lambda:e}: {full:?}");
        }
        // What the plain matrix keeps at such a penalty is one direction of the four.
        let plain = &curvature + &(root.t().dot(&root) * 1e16);
        let plain = DenseSpectralOperator::from_symmetric_with_mode(
            &plain,
            PseudoLogdetMode::HardPseudo,
        )
        .expect("spectrum");
        assert_eq!(plain.active_rank(), 1);
        let full = full_logdet(&curvature, &[WeightedRoot { lambda: 1e16, root: &root, start: 0 }])
            .expect("positive definite");
        assert!(full.value - plain.logdet() > 2.0);
    }

    /// Two penalties on neighbouring blocks, one heavy and one light: the block structure
    /// makes the determinant the product of the blocks'.
    #[test]
    fn each_penalty_acts_on_its_own_columns() {
        let mut curvature = Array2::<f64>::zeros((5, 5));
        curvature.slice_mut(s![..2, ..2]).assign(&second_differences(2));
        curvature.slice_mut(s![2.., 2..]).assign(&second_differences(3));
        let (heavy, light) = (array![[1.0, 1.0]], array![[1.0, 0.0, 1.0]]);
        let full = full_logdet(
            &curvature,
            &[
                WeightedRoot { lambda: 1e17, root: &heavy, start: 0 },
                WeightedRoot { lambda: 3.0, root: &light, start: 2 },
            ],
        )
        .expect("positive definite");
        // |B1| = 3, rᵀB1⁻¹r = 2; |B2| = 4, rᵀB2⁻¹r = 2.
        let exact = 3.0_f64.ln() + 2e17_f64.ln_1p() + 4.0_f64.ln() + 6.0_f64.ln_1p();
        assert!((full.value - exact).abs() <= full.error + 4.0 * f64::EPSILON * exact, "{full:?} {exact}");
    }

    #[test]
    fn a_direction_nothing_determines_and_a_saddle_have_no_value() {
        let root = array![[1.0, 1.0]];
        let penalty = || [WeightedRoot { lambda: 1e16, root: &root, start: 0 }];
        assert!(full_logdet(&Array2::zeros((2, 2)), &penalty()).is_none());
        assert!(full_logdet(&array![[1.0, 1.0], [1.0, 1.0]], &penalty()).is_none());
        assert!(full_logdet(&array![[1.0, 0.0], [0.0, -2.0]], &penalty()).is_none());
    }
}
