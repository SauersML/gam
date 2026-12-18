//! The axes the #784 block correction integrates along, as a smooth function of ρ.
//!
//! The admission fixes `m` linear functionals `Gᵀβ` of the coefficients: `G = U√Λ`
//! for the eigenpairs `(Λ, U)` of the penalized Hessian `H` it flagged there. At
//! every ρ the block is the part of the Gaussian at the mode that moves them. With
//! `B = H^(−1/2)G`, on the space the criterion identifies, its axes are
//!
//! ```text
//!   D = H^(−1/2)·polar(B) = H⁻¹G·(GᵀH⁻¹G)^(−1/2),
//! ```
//!
//! the `H`-orthonormal frame nearest to `H⁻¹G`. So `DᵀHD = 1`, a direction that
//! moves no functional (`Gᵀv = 0`) is `H`-orthogonal to every axis, and at the
//! admission `D = U/√Λ`, the whitened eigenvectors.
//!
//! `D` is smooth in `H` wherever the functionals stay independent, whatever order
//! the curvatures sort into. An eigenvector chosen by its rank is not: where two
//! curvatures cross, the rank names another direction, and the criterion steps by
//! the difference of the two directions' corrections (#2748). The derivatives of
//! `D` divide by sums of singular values of `B`, never by a difference of
//! curvatures.

use super::*;
use gam_linalg::faer_ndarray::{FaerSvd, fast_ab, fast_atb};
use gam_problem::estimation_error::BlockQuadratureCorrectionStage;

/// `H⁻¹M` through the eigensystem of `H`, whose curvature is infinite along a
/// direction the criterion leaves out.
pub(super) fn inverse_columns(
    curvatures: &Array1<f64>,
    evecs: &Array2<f64>,
    m: &Array2<f64>,
) -> Array2<f64> {
    fast_ab(evecs, &scaled_coordinates(curvatures, evecs, m, f64::recip))
}

/// `diag(scale(σ))·VᵀM` for the eigensystem `(σ, V)`.
fn scaled_coordinates(
    curvatures: &Array1<f64>,
    evecs: &Array2<f64>,
    m: &Array2<f64>,
    scale: impl Fn(f64) -> f64,
) -> Array2<f64> {
    let mut coordinates = fast_atb(evecs, m);
    for (mut row, &curvature) in coordinates.rows_mut().into_iter().zip(curvatures) {
        row *= scale(curvature);
    }
    coordinates
}

/// The block's axes at one ρ.
pub(super) struct BlockAxes {
    /// `D`, one axis per column.
    pub(super) frame: Array2<f64>,
    /// `E = DW`, the same span along the principal directions of `B = (H^½E)·s·Wᵀ`.
    pub(super) principal: Array2<f64>,
    /// `W`.
    pub(super) rotation: Array2<f64>,
    /// `s`, the singular values of `B`: all one at the admission.
    spreads: Array1<f64>,
}

impl BlockAxes {
    /// The axes of the functionals `G` where `H` has the eigensystem
    /// `(curvatures, evecs)`, every curvature positive.
    pub(super) fn at(
        functionals: &Array2<f64>,
        curvatures: &Array1<f64>,
        evecs: &Array2<f64>,
    ) -> Result<Self, EstimationError> {
        let inverse_root = |curvature: f64| curvature.sqrt().recip();
        let whitened = scaled_coordinates(curvatures, evecs, functionals, inverse_root);
        let (Some(mut left), spreads, Some(right)) = whitened.svd(true, true).map_err(|error| {
            EstimationError::InvalidInput(format!("#784 block axes: {error}"))
        })?
        else {
            crate::bail_invalid_estim!("#784 block axes: the decomposition returned no vectors");
        };
        // Below this the functionals are not told apart at this ρ, and the frame that
        // spans them is not determined.
        let (p, m) = whitened.dim();
        let (largest, smallest) = (spreads[0], spreads[m - 1]);
        let resolution = gam_linalg::roundoff::factor_singular_band(p, m, largest);
        if !(smallest > resolution) {
            return Err(EstimationError::BlockQuadratureCorrectionRefused {
                stage: BlockQuadratureCorrectionStage::BlockFunctionalsDependent {
                    smallest_spread: smallest,
                    resolution,
                },
            });
        }
        for (mut row, &curvature) in left.rows_mut().into_iter().zip(curvatures) {
            row *= inverse_root(curvature);
        }
        let principal = fast_ab(evecs, &left);
        Ok(Self {
            frame: fast_ab(&principal, &right),
            principal,
            rotation: right.reversed_axes(),
            spreads,
        })
    }

    /// `s_a/(s_a + s_b)`: with `X = s·(sÂs)^(−1/2)` at `Â = 1`, `Ẋ_ab = −share(a, b)·Â'_ab`.
    pub(super) fn share(&self, a: usize, b: usize) -> f64 {
        self.spreads[a] / (self.spreads[a] + self.spreads[b])
    }

    /// `(M + M')/(s_a + s_b)` entrywise for `M = J·s·L`, `M' = L·s·J`: what two first
    /// motions `J`, `L` of the root leave of its second.
    pub(super) fn root_product(&self, j: &Array2<f64>, l: &Array2<f64>) -> Array2<f64> {
        let spread = |first: &Array2<f64>| first * &self.spreads;
        let mut product = spread(j).dot(l) + spread(l).dot(j);
        for ((a, b), value) in product.indexed_iter_mut() {
            *value /= self.spreads[a] + self.spreads[b];
        }
        product
    }

    /// The symmetric `Q` with `⟨R, Ḋ⟩ = tr(ḢQ)` for every motion `Ḣ` of `H`, where
    /// `R` holds the derivative of a scalar by `D`.
    ///
    /// With `L = RW` and `N = EᵀL`, `Q` is the symmetric part of
    /// `E·(E·Tᵀ − H⁻¹L)ᵀ` for `T_ab = share(a, b)·N_ab`.
    pub(super) fn curvature_weight(
        &self,
        r: &Array2<f64>,
        curvatures: &Array1<f64>,
        evecs: &Array2<f64>,
    ) -> Array2<f64> {
        let l = fast_ab(r, &self.rotation);
        let mut t = fast_atb(&self.principal, &l);
        for ((a, b), value) in t.indexed_iter_mut() {
            *value *= self.share(a, b);
        }
        let carried = self.principal.dot(&t.t()) - inverse_columns(curvatures, evecs, &l);
        let raw = self.principal.dot(&carried.t());
        (&raw + &raw.t()) * 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_linalg::faer_ndarray::FaerEigh;

    /// `H(t)`: two directions, the first `coupling` away from the axis, whose
    /// curvatures `1 + t` and `2 − t` cross at `t = ½`, and a third apart from them.
    fn crossing(t: f64, coupling: f64) -> Array2<f64> {
        ndarray::array![
            [1.0 + t, coupling, 0.1],
            [coupling, 2.0 - t, 0.2],
            [0.1, 0.2, 5.0]
        ]
    }

    const MOTION: [f64; 3] = [1.0, -1.0, 0.0];

    fn axes(h: &Array2<f64>, functionals: &Array2<f64>) -> (BlockAxes, Array1<f64>, Array2<f64>) {
        let (curvatures, evecs) = h.eigh(faer::Side::Lower).expect("a small symmetric matrix");
        let axes = BlockAxes::at(functionals, &curvatures, &evecs).expect("the axes");
        (axes, curvatures, evecs)
    }

    /// `U√Λ` for the first `m` eigenpairs of `h`.
    fn functionals(h: &Array2<f64>, m: usize) -> Array2<f64> {
        let (curvatures, evecs) = h.eigh(faer::Side::Lower).expect("a small symmetric matrix");
        Array2::from_shape_fn((h.nrows(), m), |(i, r)| evecs[(i, r)] * curvatures[r].sqrt())
    }

    /// The axes start as the whitened eigenvectors, stay `H`-orthonormal, and pass the
    /// crossing without a step: each interval's change is its length times the slope
    /// that `curvature_weight` gives, which the frame of the ranks misses by order one.
    #[test]
    fn axes_pass_a_crossing_of_two_curvatures_without_a_step() {
        const STEP: f64 = 1.0e-3;
        for (coupling, m) in [(0.0, 1), (1.0e-6, 1), (0.05, 1), (1.0e-6, 2), (0.05, 2)] {
            let start = crossing(0.0, coupling);
            let g = functionals(&start, m);
            let at_admission = axes(&start, &g).0.frame;
            let (curvatures, evecs) = start.eigh(faer::Side::Lower).expect("the start");
            for ((i, r), &value) in at_admission.indexed_iter() {
                let whitened = evecs[(i, r)] / curvatures[r].sqrt();
                assert!((value - whitened).abs() < 1.0e-13, "axis {r}: {value} against {whitened}");
            }
            // A scalar of the frame, `⟨R, D⟩`, and its slope along `t`.
            let weights = Array2::from_shape_fn((3, m), |(i, r)| 1.0 - 0.7 * i as f64 + 0.4 * r as f64);
            let reading = |t: f64| {
                let h = crossing(t, coupling);
                let (axes, curvatures, evecs) = axes(&h, &g);
                let gram = axes.frame.t().dot(&h).dot(&axes.frame);
                for ((a, b), &value) in gram.indexed_iter() {
                    let expected = f64::from(u8::from(a == b));
                    assert!((value - expected).abs() < 1.0e-12, "t={t}: {gram}");
                }
                let q = axes.curvature_weight(&weights, &curvatures, &evecs);
                let slope: f64 = (0..3).map(|i| q[(i, i)] * MOTION[i]).sum();
                ((&axes.frame * &weights).sum(), slope)
            };
            let (mut value, mut slope) = reading(0.0);
            for k in 1..=1000 {
                let (next, next_slope) = reading(k as f64 * STEP);
                let trapezoid = 0.5 * STEP * (slope + next_slope);
                assert!(
                    (next - value - trapezoid).abs() < 1.0e-8,
                    "coupling {coupling}, {m} axes, t={}: a change of {:.3e} against {trapezoid:.3e}",
                    k as f64 * STEP,
                    next - value,
                );
                (value, slope) = (next, next_slope);
            }
        }
    }

    /// Two functionals that agree leave no second axis, and the block says so.
    #[test]
    fn dependent_functionals_are_refused() {
        let h = crossing(0.0, 0.05);
        let one = functionals(&h, 1);
        let twice = ndarray::concatenate![ndarray::Axis(1), one, one];
        let (curvatures, evecs) = h.eigh(faer::Side::Lower).expect("a small symmetric matrix");
        assert!(matches!(
            BlockAxes::at(&twice, &curvatures, &evecs),
            Err(EstimationError::BlockQuadratureCorrectionRefused {
                stage: BlockQuadratureCorrectionStage::BlockFunctionalsDependent { .. },
            })
        ));
    }
}
