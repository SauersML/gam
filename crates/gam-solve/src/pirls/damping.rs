use crate::estimate::EstimationError;
use gam_linalg::matrix::SymmetricMatrix;
use ndarray::Array1;

/// `H += delta·diag(d2)`. Sparse storage has to hold every diagonal entry, as the
/// penalized Hessian does.
pub(super) fn add_scaled_diagonal(
    h: &mut SymmetricMatrix,
    delta: f64,
    d2: &Array1<f64>,
) -> Result<(), EstimationError> {
    match h {
        SymmetricMatrix::Dense(dense) => dense.diag_mut().scaled_add(delta, d2),
        SymmetricMatrix::Sparse(upper) => {
            let (symbolic, values) = upper.parts_mut();
            for (col, &scale) in d2.iter().enumerate() {
                let Some(last) = symbolic
                    .col_range(col)
                    .next_back()
                    .filter(|&last| symbolic.row_idx()[last] == col)
                else {
                    crate::bail_invalid_estim!("sparse Hessian stores no diagonal entry {col}");
                };
                values[last] += delta * scale;
            }
        }
    }
    Ok(())
}

/// Compute the per-coordinate LM damping scale D²[i] from the penalized
/// Hessian diagonal (Moré scaling).
///
/// `D²[i] = |(X'WX + Sρ)_ii|`, so the damping reflects the curvature's magnitude
/// in each coordinate and is invariant to rescaling a coefficient. Moré's scale
/// is a magnitude: an observed-information diagonal entry of `−0.25` curves its
/// coordinate on the scale `0.25`, and flooring it as if it were flat (to the
/// rounding band, `2.8e−17` on the #3962 quartic at `β = −0.5`) left `λ·D²`
/// with no scale, so no damping short of the cap moved the step off `1.7e8` and
/// the step search exhausted. A flat or non-finite entry is raised to the
/// diagonal's own rounding band `u·max_j |H_jj|`, the smallest scale the
/// arithmetic distinguishes from zero. A Hessian whose diagonal is all zero has
/// no curvature scale at all and gets Levenberg's unscaled damping `λ·I`.
pub(super) fn compute_lm_d2(h: &SymmetricMatrix) -> Array1<f64> {
    let p = h.nrows();
    let mut d2 = match h {
        SymmetricMatrix::Dense(dense) => dense.diag().to_owned(),
        SymmetricMatrix::Sparse(upper) => Array1::from_shape_fn(p, |col| {
            let entries = upper.symbolic().col_range(col);
            entries
                .last()
                .filter(|&last| upper.symbolic().row_idx()[last] == col)
                .map_or(0.0, |last| upper.val()[last])
        }),
    };
    let scale = d2
        .iter()
        .filter(|value| value.is_finite())
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    if !(scale > 0.0) {
        d2.fill(1.0);
        return d2;
    }
    let resolvable = gam_linalg::roundoff::UNIT_ROUNDOFF * scale;
    d2.mapv_inplace(|value| if value.is_finite() { value.abs().max(resolvable) } else { resolvable });
    d2
}
