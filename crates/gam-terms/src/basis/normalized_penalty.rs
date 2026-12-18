//! Penalties of norm 1, and what keeps them exact: factors, scales and derivatives.

use super::*;

pub(crate) fn symmetrize(matrix: &Array2<f64>) -> Array2<f64> {
    gam_linalg::matrix::symmetrize(matrix)
}

pub(crate) fn project_penalty_matrix(
    matrix: &Array2<f64>,
    transform: Option<&Array2<f64>>,
) -> Array2<f64> {
    let projected = if let Some(z) = transform {
        gam_problem::Gauge::from_block_transforms(&[z.clone()]).restrict_penalty(matrix)
    } else {
        matrix.clone()
    };
    symmetrize(&projected)
}

/// Frobenius-normalize a penalty and return it with its norm as the scale.
///
/// An exactly zero penalty has no scale, so it is returned as it is with scale
/// `1`. Any other finite penalty has a positive stable norm, and dividing each
/// entry by a norm at least as large as the entry cannot overflow.
pub(crate) fn normalize_penalty(matrix: &Array2<f64>) -> (Array2<f64>, f64) {
    let norm = stable_euclidean_norm(matrix.iter().copied());
    if norm == 0.0 {
        (matrix.clone(), 1.0)
    } else {
        (matrix.mapv(|v| v / norm), norm)
    }
}

pub(crate) fn normalize_penalty_candidate(
    matrix: Array2<f64>,
    source: PenaltySource,
) -> Result<PenaltyCandidate, BasisError> {
    let matrix = ConstructiveQuadratic::try_from_dense_psd(
        matrix,
        "function penalty candidate before normalization",
    )?;
    normalize_constructive_penalty_candidate(matrix, source)
}

/// Normalize a witnessed PSD quadratic without discarding its energy factor.
///
/// In particular, callers that have already restricted `A` as `A M` must not
/// materialize and re-factor `MᵀAᵀAM`: that would recreate the rounded dense
/// congruence boundary that caused #2318.
pub(crate) fn normalize_constructive_penalty_candidate(
    matrix: ConstructiveQuadratic,
    source: PenaltySource,
) -> Result<PenaltyCandidate, BasisError> {
    let (matrix, normalization_scale) = matrix.normalized();
    Ok(PenaltyCandidate {
        matrix,
        source,
        normalization_scale,
    })
}

/// The power of two that brings the largest of `entries` into `[1, 2)`, or `1` when none of
/// them is positive and finite.
///
/// The derivative operator `D` of a decaying kernel has entries like `exp(−κr)`. Its Gram
/// sums products of two of them and the Gram's norm products of four, so at a short length
/// scale both leave the range of `f64` long before `D` does. The penalty was then taken for a
/// zero matrix, or kept without its normalization (#3430, #979). `DᵀD/‖DᵀD‖_F` is the same
/// for `D` and for `s·D`, and a power of two multiplies exactly, so a penalty is formed from
/// `s·D` and its derivatives from `s·D`, `s·D'` and `s·D''`. Where the plain products are
/// representable, no bit of the result depends on `s`.
pub(crate) fn operator_chart_scale(entries: impl Iterator<Item = f64>) -> f64 {
    let largest = entries.fold(0.0_f64, |held, value| held.max(value.abs()));
    if !(largest > 0.0 && largest.is_finite()) {
        return 1.0;
    }
    // Both the power and its reciprocal stay normal.
    let exponent = (-largest.log2().floor()).clamp(-1022.0, 1022.0) as i64;
    f64::from_bits(((1023 + exponent) as u64) << 52)
}

/// A collocation operator penalty `S = DᵀD / c`, with `c = ‖DᵀD‖_F` the
/// normalization scale, built from its exact energy factor `D / √c`.
///
/// The quadratic keeps every direction `D` resolves, so the block's rank is the
/// operator's and not a cut on the rounded dense Gram's spectrum. Re-deriving a
/// factor from the eigenvalues above `dim·1e-10·max|ev|` made the rank a
/// function of κ: on the #3236 Gamma surface the mass block lost a direction
/// between ψ = 1.4398 and ψ − 1e-3, the frozen-rank canonicalization refused
/// that trial, and the outer search stalled against a descent direction it
/// could not take.
///
/// `D` is the operator times `exp(decay)`. The recorded scale is that of the operator itself, and
/// zero where `f64` cannot hold it.
pub(crate) fn collocation_operator_penalty_candidate(
    d: &Array2<f64>,
    source: PenaltySource,
    decay: f64,
    context: &str,
) -> Result<PenaltyCandidate, BasisError> {
    let chart = operator_chart_scale(d.iter().copied());
    let charted = d * chart;
    let (_, norm) = normalize_penalty(&symmetrize(&fast_ata(&charted)));
    let root = norm.sqrt();
    Ok(PenaltyCandidate {
        matrix: ConstructiveQuadratic::from_energy_factor(charted.mapv(|v| v / root), context)?,
        source,
        normalization_scale: norm / chart / chart * (-2.0 * decay).exp(),
    })
}

/// `D − 1μᵀ` with `μ` the means of the columns of `D`: the factor of the energy `Σ(f − f̄)²`, which
/// a constant does not have.
///
/// Its Gram is not negative however many digits the subtraction loses. `DᵀD − n·μμᵀ` is the same in
/// exact arithmetic, and lost twelve digits and its sign on nearly constant columns (#2627).
pub(crate) fn centered_columns(d: &Array2<f64>) -> Array2<f64> {
    match d.mean_axis(Axis(0)) {
        Some(means) => d - &means,
        None => d.clone(),
    }
}

pub(crate) fn centered_operator_gram_and_psi_derivatives(
    d: &Array2<f64>,
    d_psi: &Array2<f64>,
    d_psi_psi: &Array2<f64>,
) -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    gram_and_psi_derivatives_from_operator(
        &centered_columns(d),
        &centered_columns(d_psi),
        &centered_columns(d_psi_psi),
    )
}

pub(crate) fn gram_and_psi_derivatives_from_operator(
    d: &Array2<f64>,
    d_psi: &Array2<f64>,
    d_psi_psi: &Array2<f64>,
) -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    //   S = DᵀD,  S' = DᵀD' + (DᵀD')ᵀ,  S'' = P + Pᵀ with P = DᵀD'' + D'ᵀD'.
    let first = fast_atb(d, d_psi);
    let second = fast_atb(d, d_psi_psi) + fast_ata(d_psi);
    (fast_ata(d), &first + &first.t(), &second + &second.t())
}

/// `∂²(S/‖S‖_F)/∂ψ_a∂ψ_b` from the raw penalty `S` and its raw derivatives.
///
/// With `c = ‖S‖_F`, `u = S/c`, `u_a = S_a/c`, `u_b = S_b/c` and `u_ab = S_ab/c`:
///
///   u_ab − ⟨u,u_a⟩·u_b − ⟨u,u_b⟩·u_a + (3⟨u,u_a⟩⟨u,u_b⟩ − ⟨u_a,u_b⟩ − ⟨u,u_ab⟩)·u.
///
/// Only ratios to `c` enter. The Gram of a derivative operator decays like
/// `exp(−2κr)`, and the powers of `c` in the expanded quotient rule leave the range of
/// `f64` long before `S` does. An exactly zero penalty has no direction to follow.
pub(crate) fn normalize_penalty_cross_psi_derivative(
    s: &Array2<f64>,
    s_a: &Array2<f64>,
    s_b: &Array2<f64>,
    s_ab: &Array2<f64>,
) -> Array2<f64> {
    let c = stable_euclidean_norm(s.iter().copied());
    if c == 0.0 {
        return Array2::<f64>::zeros(s.raw_dim());
    }
    let [u, u_a, u_b, u_ab] = [s, s_a, s_b, s_ab].map(|m| m.mapv(|v| v / c));
    let (along_a, along_b) = ((&u * &u_a).sum(), (&u * &u_b).sum());
    let along = 3.0 * along_a * along_b - (&u_a * &u_b).sum() - (&u * &u_ab).sum();
    u_ab - u_b * along_a - u_a * along_b + u * along
}

/// The Frobenius-normalized penalty `S/c`, its first and second ψ-derivative, and `c`.
///
/// The value follows [`normalize_penalty`], so an exactly zero penalty keeps scale 1. Its
/// derivatives are zero.
pub(crate) fn normalize_penaltywith_psi_derivatives(
    s: &Array2<f64>,
    s_psi: &Array2<f64>,
    s_psi_psi: &Array2<f64>,
) -> (Array2<f64>, Array2<f64>, Array2<f64>, f64) {
    let (u, c) = normalize_penalty(s);
    if u.iter().all(|&v| v == 0.0) {
        let zero = Array2::<f64>::zeros(s.raw_dim());
        return (u, zero.clone(), zero, c);
    }
    let u_psi = s_psi.mapv(|v| v / c);
    let along = (&u * &u_psi).sum();
    let first = u_psi - &u * along;
    let second = normalize_penalty_cross_psi_derivative(s, s_psi, s_psi, s_psi_psi);
    (u, first, second, c)
}

#[cfg(test)]
mod operator_chart_tests {
    use super::*;

    /// The penalty of `D` and of `2^k·D` is one penalty, bit for bit, also where the Gram of
    /// the smaller one is zero in `f64`. The recorded scale is the one of the operator given.
    #[test]
    fn a_penalty_does_not_depend_on_the_size_of_its_operator() {
        let operator = Array2::from_shape_fn((5, 3), |(row, col)| {
            ((row + 1) as f64).sqrt() - 0.25 * col as f64
        });
        let candidate = |d: &Array2<f64>| {
            collocation_operator_penalty_candidate(d, PenaltySource::OperatorTension, 0.0, "test")
                .expect("a penalty")
        };
        let reference = candidate(&operator);
        for shift in [-1000, -600, -520, -300, -200, 0, 3, 200] {
            let scaled = &operator * 2.0_f64.powi(shift);
            let penalty = candidate(&scaled);
            assert!(
                penalty.matrix.dense() == reference.matrix.dense(),
                "2^{shift}: the penalty changed"
            );
            let expected = reference.normalization_scale * 2.0_f64.powi(shift) * 2.0_f64.powi(shift);
            assert_eq!(penalty.normalization_scale, expected, "2^{shift}: the recorded scale");
        }
        assert_eq!(operator_chart_scale([0.0, -0.0].into_iter()), 1.0);
        assert_eq!(operator_chart_scale([f64::INFINITY].into_iter()), 1.0);
        assert_eq!(operator_chart_scale([-3.0, 0.5].into_iter()), 0.5);
    }
}

#[cfg(test)]
mod penalty_normalization_tests {
    use super::*;
    use ndarray::array;

    /// The normalized penalty does not depend on the scale of the raw one, so neither do
    /// its derivatives, down to scales whose square and cube are not representable.
    #[test]
    fn normalized_penalty_derivatives_do_not_depend_on_the_raw_scale() {
        let s = array![[2.0, 0.3, 0.1], [0.3, 1.5, -0.4], [0.1, -0.4, 0.7]];
        let s_a = array![[-1.0, 0.2, 0.5], [0.2, 0.9, 0.3], [0.5, 0.3, -0.6]];
        let s_b = array![[0.4, -0.7, 0.2], [-0.7, 0.1, 0.8], [0.2, 0.8, 1.3]];
        let s_ab = array![[0.6, 0.1, -0.9], [0.1, -1.1, 0.2], [-0.9, 0.2, 0.5]];
        let jets = |scale: f64| {
            let [s, s_a, s_b, s_ab] = [&s, &s_a, &s_b, &s_ab].map(|m| m * scale);
            let (value, first, second, _) = normalize_penaltywith_psi_derivatives(&s, &s_a, &s_ab);
            let cross = normalize_penalty_cross_psi_derivative(&s, &s_a, &s_b, &s_ab);
            [value, first, second, cross]
        };
        let unit = jets(1.0);
        for scale in [1e-90, 1e-110, 1e-150, 1e-160, 1e-200, 1e150] {
            for (order, (scaled, unit)) in jets(scale).iter().zip(&unit).enumerate() {
                for (got, want) in scaled.iter().zip(unit) {
                    assert!(
                        (got - want).abs() <= 1e-12,
                        "scale {scale:e}, jet {order}: {got:e} against {want:e}"
                    );
                }
            }
        }
        let zero = Array2::<f64>::zeros((3, 3));
        let (_, first, second, scale) = normalize_penaltywith_psi_derivatives(&zero, &s_a, &s_ab);
        assert_eq!((first, second, scale), (zero.clone(), zero, 1.0));
    }
}
