//! What a rank or a subspace has to be measured in before it is decided on.
//!
//! A rank or a span read off floating-point data is a discrete claim. It can be trusted only when
//! the quantity it is read from doesn't depend on the units of the columns ([`equilibrate_gram`])
//! and when the margin is wider than the error of computing that quantity
//! ([`projector_error_bar`]).

use ndarray::{Array1, Array2};

/// A symmetric Gram matrix in the scale of its own columns.
///
/// Returns `(C, s)` with `C = D^{-1/2}·G·D^{-1/2}`, `D = diag(G)` and `s_j = √G_jj`. A column with
/// `G_jj ≤ 0`, a null or numerically empty direction, keeps its scale: `s_j = 1`.
///
/// `C` is congruent to `G`, so by Sylvester's law it has the same rank and the same signs of the
/// eigenvalues. It doesn't change when `G` becomes `ΛGΛ` for a positive diagonal `Λ`, so one
/// column in small units can't push the others below a cutoff. And its spectral condition number
/// is within a factor `p` of the smallest that any diagonal scaling reaches (van der Sluis, 1969).
pub fn equilibrate_gram(g: &Array2<f64>) -> (Array2<f64>, Array1<f64>) {
    let scale = g.diag().mapv(|d| if d > 0.0 { d.sqrt() } else { 1.0 });
    let c = Array2::from_shape_fn(g.dim(), |(i, j)| g[[i, j]] / (scale[i] * scale[j]));
    (c, scale)
}

/// An upper bound on `‖P̂ − P‖₂`, the distance between the projector onto the kept eigenvectors of
/// a computed symmetric operator and that of the exact one (Davis–Kahan, #2448). It is `+∞` where
/// kept and dropped are not separated, which a caller must read as a refusal.
///
/// `gap` is the measured separation `λ_min(kept) − λ_max(dropped)` and `backward_error` a bound
/// `‖E‖₂` on the error of those eigenvalues, both in the operator's units.
///
/// # Why a rank isn't enough
///
/// How many directions clear a cutoff depends on the distance from `λ_r` to the cutoff; which
/// directions they are depends on the gap from `λ_r` down to `λ_{r+1}`. A spectrum that decays
/// smoothly through the cutoff, as those of kernel Grams do, can have a well decided rank and an
/// undetermined eigenspace. A comparison of two subspaces below this bound returns roundoff, and a
/// bisection over it has no crossing to find.
///
/// # Derivation
///
/// The `sinΘ` theorem in its mixed form (Stewart & Sun, Thm V.3.6) bounds the rotation by
/// `‖E‖₂/η`, where `η = λ̂_r − λ_{r+1}` separates the computed kept block from the exact dropped
/// one. Weyl gives `λ_{r+1} ≤ λ̂_{r+1} + ‖E‖₂`, hence `η ≥ gap − ‖E‖₂` and
/// `‖P̂ − P‖₂ ≤ ‖E‖₂/(gap − ‖E‖₂)`. One `‖E‖₂` is enough: the mixed form already accounts for the
/// measured gap not being the true one.
///
/// With `gap ≤ ‖E‖₂` the computed eigenvectors are an arbitrary rotation inside a cluster. An
/// argument that isn't finite refuses too: with a `NaN` the caller's verdict would depend on which
/// way round the comparison is written.
///
/// Two computed projectors at a measured distance are compared through
/// `measured + bar_a + bar_b`, by the triangle inequality.
pub fn projector_error_bar(gap: f64, backward_error: f64) -> f64 {
    let separation = gap - backward_error;
    if gap.is_finite() && backward_error.is_finite() && separation > 0.0 {
        backward_error / separation
    } else {
        f64::INFINITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::faer_ndarray::FaerEigh;
    use faer::Side;
    use ndarray::array;

    /// The leading eigenvector of `[[2, e], [e, 1]]` is that of `diag(2, 1)` turned by
    /// `½·atan(2e)`, and the two projectors are the sine of that angle apart.
    #[test]
    fn the_projector_bound_holds_and_is_tight() {
        for e in [1e-12_f64, 1e-8, 1e-4, 1e-2, 0.1, 0.4, 0.9] {
            let turned = (0.5 * (2.0 * e).atan()).sin();
            let bound = projector_error_bar(1.0, e);
            assert!(bound >= turned, "{e}: {bound} is below {turned}");
            assert!(e > 1e-2 || bound <= 1.05 * turned, "{e}: {bound} is far above {turned}");
        }
        for (gap, error) in [(1.0, 1.0), (1.0, 2.0), (0.0, 1e-30), (-1.0, 1e-30)] {
            assert_eq!(projector_error_bar(gap, error), f64::INFINITY, "{gap} against {error}");
        }
        for (gap, error) in [(f64::NAN, 1.0), (1.0, f64::NAN), (f64::INFINITY, 1.0)] {
            assert_eq!(projector_error_bar(gap, error), f64::INFINITY, "{gap} against {error}");
        }
    }

    /// Stretching the columns by up to 2.4e6 leaves the matrix, and with it the smallest
    /// eigenvalue, where they were.
    #[test]
    fn a_stiff_column_does_not_hide_the_others() {
        let gram = array![[1.0, 0.5, 0.0], [0.5, 1.0, 0.25], [0.0, 0.25, 0.0]];
        let units = array![2.4e6, 1.0, 1e-3];
        let stretched = Array2::from_shape_fn((3, 3), |(i, j)| gram[[i, j]] * units[i] * units[j]);
        let (plain, _) = equilibrate_gram(&gram);
        let (scaled, scale) = equilibrate_gram(&stretched);
        assert_eq!(scale[2], 1.0, "an empty column keeps its scale");
        for i in 0..2 {
            for j in 0..2 {
                assert!((plain[[i, j]] - scaled[[i, j]]).abs() < 1e-15);
            }
        }
        let head = scaled.slice(ndarray::s![..2, ..2]).to_owned();
        let (spectrum, _) = head.eigh(Side::Lower).expect("a finite matrix");
        assert!((spectrum[0] - 0.5).abs() < 1e-14, "{spectrum}");
    }
}
