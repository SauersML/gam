//! Finite-difference check of the anisotropic Matérn derivatives in the
//! coordinate the κ search moves (#1376).
//!
//! The search moves a raw per-axis `ψ_a`, which sets the length scale
//! `ℓ = exp(-mean ψ)` and the contrast `η_a = ψ_a - mean ψ` together. In the
//! kernel argument the mean cancels,
//!
//! ```text
//!   r²/ℓ² = Σ_a exp(2 η_a) exp(2 mean ψ) h_a² = Σ_a exp(2 ψ_a) h_a²,
//! ```
//!
//! so the derivative wanted is the plain per-axis one. An earlier version
//! projected out the mean, which is right only at fixed ℓ, and the outer gradient
//! was wrong by about 85%. Each test therefore moves a single `ψ_a`, decodes it
//! into `(ℓ, η)` as the search does, and rebuilds.

use gam::terms::basis::{
    AnisoBasisPsiDerivatives, BasisBuildResult, CenterStrategy, MaternBasisSpec,
    MaternLengthScale, MaternNu, PsiDerivative, build_matern_basis,
    build_matern_basis_log_kappa_aniso_derivatives,
};
use ndarray::{Array2, array};

const PSI: [f64; 3] = [0.30, -0.15, 0.20];

/// Data that are their own centers, so the geometry is fixed while `ψ` moves.
struct Fixture {
    data: Array2<f64>,
}

impl Fixture {
    fn new() -> Self {
        let data = array![
            [-1.0, -0.6, 0.2],
            [-0.7, 0.1, -0.4],
            [-0.2, 0.9, 0.5],
            [0.3, -0.3, 0.8],
            [0.8, 0.5, -0.1],
            [1.1, -0.1, 0.4],
            [1.4, 0.8, -0.7],
            [0.55, -0.45, 0.15],
        ];
        Self { data }
    }

    fn spec(&self, psi: [f64; 3]) -> MaternBasisSpec {
        let mean = psi.iter().sum::<f64>() / 3.0;
        MaternBasisSpec {
            center_strategy: CenterStrategy::UserProvided(self.data.clone()),
            periodic: None,
            length_scale: MaternLengthScale::fixed((-mean).exp()),
            nu: MaternNu::ThreeHalves,
            include_intercept: false,
            identifiability: Default::default(),
            aniso_log_scales: Some(psi.iter().map(|v| v - mean).collect()),
        }
    }

    fn analytic(&self) -> AnisoBasisPsiDerivatives {
        build_matern_basis_log_kappa_aniso_derivatives(self.data.view(), &self.spec(PSI))
            .expect("anisotropic derivatives")
    }

    /// The basis with `ψ_axis` moved by `step`.
    fn moved(&self, axis: usize, step: f64) -> BasisBuildResult {
        let mut psi = PSI;
        psi[axis] += step;
        build_matern_basis(self.data.view(), &self.spec(psi)).expect("anisotropic basis")
    }
}

fn largest(m: &Array2<f64>) -> f64 {
    m.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()))
}

/// Hold the design derivative of `order` 1 or 2 to its central difference.
///
/// The bound is derived, not chosen. Both stencils are O(h²), so the truncation
/// error is about a third of the change from step `2h` to `h`. A design entry is
/// a kernel value of about 16 roundings contracted over 8 centers, at most 64 ε of
/// the largest entry with cancellation, and the stencil weights add up to `1/h` or
/// `4/h²`.
fn check_design(order: i32, h: f64) {
    let fixture = Fixture::new();
    let analytic = fixture.analytic().implicit_operator.expect("the derivatives of the design");
    assert_eq!(analytic.n_axes(), 3, "one coordinate per axis");
    let center = fixture.moved(0, 0.0).design.to_dense();
    for axis in 0..3 {
        let which = match order {
            1 => PsiDerivative::First(axis),
            _ => PsiDerivative::Second(axis, axis),
        };
        let exact = &analytic.matrix(which).expect("a derivative of the design");
        let difference = |h: f64| {
            let plus = fixture.moved(axis, h).design.to_dense();
            let minus = fixture.moved(axis, -h).design.to_dense();
            if order == 1 {
                (plus - minus) / (2.0 * h)
            } else {
                (plus - &center * 2.0 + minus) / (h * h)
            }
        };
        let (numeric, coarse) = (difference(h), difference(2.0 * h));
        assert_eq!(numeric.dim(), exact.dim());
        let weight = if order == 1 { 1.0 / h } else { 4.0 / (h * h) };
        let rounding = 64.0 * f64::EPSILON * largest(&center) * weight;
        let bound = largest(&(coarse - &numeric)) / 3.0 + rounding;
        let error = largest(&(numeric - exact));
        assert!(
            error <= bound,
            "axis {axis}, order {order}: the design derivative is off by {error:.3e}, more than \
             {bound:.3e} (#1376)"
        );
    }
}

#[test]
fn aniso_design_raw_psi_first_derivative_matches_single_axis_fd() {
    check_design(1, 1e-6);
}

#[test]
fn aniso_design_raw_psi_second_diagonal_matches_single_axis_fd() {
    check_design(2, 1e-4);
}

#[test]
fn aniso_penalty_raw_psi_derivatives_match_single_axis_fd() {
    let fixture = Fixture::new();
    let AnisoBasisPsiDerivatives { penalties_first, penalties_second_diag, .. } =
        fixture.analytic();
    let penalties = |axis: usize, step: f64| -> Vec<Array2<f64>> {
        fixture.moved(axis, step).active_penalties.into_iter().map(|p| p.matrix).collect()
    };
    let center = penalties(0, 0.0);
    assert!(!center.is_empty());
    let (coarse, h) = (1e-4, 1e-6);
    assert_eq!((penalties_first.len(), penalties_second_diag.len()), (3, 3));
    for (axis, (first, second)) in penalties_first.iter().zip(&penalties_second_diag).enumerate() {
        assert_eq!((first.len(), second.len()), (center.len(), center.len()));
        let (plus, minus) = (penalties(axis, h), penalties(axis, -h));
        let (far_plus, far_minus) = (penalties(axis, coarse), penalties(axis, -coarse));
        for block in 0..center.len() {
            let slope = (&plus[block] - &minus[block]) / (2.0 * h);
            let bend = (&far_plus[block] - &(&center[block] * 2.0) + &far_minus[block])
                / (coarse * coarse);
            // A second difference at this step resolves about 1e-3 of the scale.
            for (order, numeric, exact, share) in
                [(1, slope, &first[block].matrix, 1e-5), (2, bend, &second[block].matrix, 2e-3)]
            {
                assert_eq!(numeric.dim(), exact.dim());
                let error = largest(&(numeric - exact));
                assert!(
                    error < share * largest(exact).max(1.0),
                    "axis {axis} block {block}, order {order}: the penalty derivative is off by \
                     {error:.3e} (#1376)"
                );
            }
        }
    }
}
