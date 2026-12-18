//! The roughness of B-splines as a matrix, exactly.
//!
//! For a spline `f(x) = Σ_i β_i B_i(x)` the roughness of the order `m` is
//!
//! ```text
//! J_m(f) = ∫ (f^{(m)}(x))² dx = βᵀ S β,   S_ij = ∫ B_i^{(m)}(x) B_j^{(m)}(x) dx.
//! ```
//!
//! The derivative of a spline of degree `p` is one of degree `p − m`. So on each span between knots
//! the integrand is a polynomial of degree `2(p − m)`, which Gauss–Legendre with `p − m + 1` points
//! integrates exactly.
//!
//! It charges the function and not its coefficients (SPEC rule 5), as the differences `Σ (Δᵐβ)²` of
//! a P-spline do. The same function has the same roughness on finer knots, and exactly the
//! polynomials of degree below `m` are free, or the constants for a periodic basis.
//!
//! The integral exists only for `m ≤ p` and derivatives that are continuous up to the order
//! `m − 1`, so an inner knot may be repeated `p − m + 1` times. Anything more is refused. The
//! integral over the spans alone would leave functions free that are not smooth.

use super::*;
use gam_math::special::gauss_legendre;

/// `S_ij = ∫ B_i^{(order)} B_j^{(order)} dx` over `[t_degree, t_{num_basis}]` for an open B-spline
/// basis of `num_basis = knots.len() − degree − 1` functions. It leaves `order` directions free.
pub fn bspline_derivative_penalty_matrix(
    knot_vector: ArrayView1<f64>,
    degree: usize,
    order: usize,
) -> Result<Array2<f64>, BasisError> {
    let (unit_factor, domain_scale) = bspline_unit_energy_factor(knot_vector, degree, order)?;
    let mut penalty = fast_ata(&unit_factor);
    gam_linalg::matrix::symmetrize_in_place(&mut penalty);
    // On the matrix and not on the factor (see [`scale_gram_by_coordinate_covariance`]).
    scale_gram_by_coordinate_covariance(penalty, domain_scale, order)
}

/// The factor `A` with `S = AᵀA` of [`bspline_derivative_penalty_matrix`]. Each row is a derivative
/// at one point of the integration.
pub(crate) fn bspline_derivative_penalty_factor(
    knot_vector: ArrayView1<f64>,
    degree: usize,
    order: usize,
) -> Result<Array2<f64>, BasisError> {
    let (mut factor, domain_scale) = bspline_unit_energy_factor(knot_vector, degree, order)?;
    rescale_derivative_factor(&mut factor, domain_scale, order)?;
    Ok(factor)
}

/// The factor for the knots mapped to `[0, 1]`, and the width `c = t_{num_basis} − t_degree` of the
/// real interval. The matrix takes `c^(1−2m)`, the factor its root.
fn bspline_unit_energy_factor(
    knot_vector: ArrayView1<f64>,
    degree: usize,
    order: usize,
) -> Result<(Array2<f64>, f64), BasisError> {
    validate_knots_for_degree(knot_vector, degree)?;
    let num_basis = knot_vector.len() - degree - 1;
    if order == 0 || order >= num_basis {
        return Err(BasisError::InvalidPenaltyOrder { order, num_basis });
    }
    if order > degree {
        return Err(BasisError::InsufficientDegreeForDerivative {
            degree,
            derivative_order: order,
            minimum_degree: order,
        });
    }

    validate_sobolev_knot_multiplicity(knot_vector, degree, order, num_basis)?;
    let (normalized_knots, domain_scale) =
        normalized_open_knot_vector(knot_vector, degree, num_basis)?;

    let spans: Vec<(f64, f64)> = (degree..num_basis)
        .map(|k| (normalized_knots[k], normalized_knots[k + 1]))
        .filter(|(start, end)| start < end)
        .collect();
    let rows = BsplineRows::new(normalized_knots.view(), degree, order)?;
    Ok((
        derivative_energy_factor(&rows, &spans, degree - order),
        domain_scale,
    ))
}

/// The penalties of an I-spline basis: `roughness` is that of the function, and
/// `nullspace_shrinkage`, where it is asked for and something is free, the square of the function
/// on what the roughness leaves free, with a strength of its own.
#[derive(Clone, Debug)]
pub struct IsplineFunctionPenalties {
    pub roughness: Array2<f64>,
    pub roughness_nullspace_dim: usize,
    pub nullspace_shrinkage: Option<Array2<f64>>,
}

/// The roughness of I-splines, and the ridge on what it leaves free.
///
/// As in [`BasisOptions::i_spline`], functions for `ispline_degree` have the degree
/// `q = ispline_degree + 1` on each span. With
///
/// ```text
/// I(x) = B_q(x) C - I(left), C[r,j] = 1{r >= j + 1},
/// ```
///
/// every derivative of the order `m > 0` has
///
/// ```text
/// ∫ I^(m)(x) I^(m)(x)ᵀ dx = Cᵀ [∫ B_q^(m)(x) B_q^(m)(x)ᵀ dx] C,
/// ```
///
/// where [`bspline_derivative_penalty_matrix`] gives the middle, for knots at any distance.
///
/// All of these functions are 0 at the left end, so the constant is not among them and `m − 1`
/// directions are free. The ridge charges those alone, by `G Z (Zᵀ G Z)⁻¹ Zᵀ G` with the matrix `G`
/// of the functions' own products.
pub fn ispline_function_penalties(
    knot_vector: ArrayView1<f64>,
    ispline_degree: usize,
    derivative_order: usize,
    include_nullspace_shrinkage: bool,
) -> Result<IsplineFunctionPenalties, BasisError> {
    if ispline_degree < 1 {
        return Err(BasisError::InvalidDegree(ispline_degree));
    }
    let value_degree = ispline_degree
        .checked_add(1)
        .ok_or_else(|| BasisError::InvalidInput("I-spline degree overflow".to_string()))?;
    if derivative_order == 0 {
        let num_basis = knot_vector.len().saturating_sub(value_degree + 2);
        return Err(BasisError::InvalidPenaltyOrder {
            order: derivative_order,
            num_basis,
        });
    }

    let bspline_roughness =
        bspline_derivative_penalty_matrix(knot_vector, value_degree, derivative_order)?;
    let num_bspline_basis = bspline_roughness.nrows();
    let num_ispline_basis = num_bspline_basis.checked_sub(1).ok_or_else(|| {
        BasisError::InvalidKnotVector(
            "I-spline roughness requires at least two value B-spline columns".to_string(),
        )
    })?;
    if num_ispline_basis == 0 {
        return Err(BasisError::InvalidKnotVector(
            "I-spline roughness has no represented columns".to_string(),
        ));
    }

    let mut cumulative = Array2::<f64>::zeros((num_bspline_basis, num_ispline_basis));
    for column in 0..num_ispline_basis {
        cumulative.slice_mut(s![column + 1.., column]).fill(1.0);
    }
    let mut roughness = cumulative.t().dot(&bspline_roughness).dot(&cumulative);
    gam_linalg::matrix::symmetrize_in_place(&mut roughness);

    let roughness_nullspace_dim = derivative_order - 1;
    let nullspace_shrinkage = if include_nullspace_shrinkage && roughness_nullspace_dim > 0 {
        let function_gram = ispline_function_gram(knot_vector, ispline_degree)?;
        Some(
            function_space_nullspace_shrinkage(&roughness, &function_gram)?.ok_or_else(|| {
                BasisError::InvalidInput(format!(
                    "order-{derivative_order} I-spline roughness has structural nullity {roughness_nullspace_dim}, but its function-space null frame was not resolved"
                ))
            })?,
        )
    } else {
        None
    };

    Ok(IsplineFunctionPenalties {
        roughness,
        roughness_nullspace_dim,
        nullspace_shrinkage,
    })
}

/// `G_ij = ∫ I_i(x) I_j(x) dx` of an I-spline basis. That is the basis of B-splines of degree
/// `ispline_degree + 1`, summed from the right and set to 0 at the left end.
pub fn ispline_function_gram(
    knot_vector: ArrayView1<f64>,
    ispline_degree: usize,
) -> Result<Array2<f64>, BasisError> {
    if ispline_degree < 1 {
        return Err(BasisError::InvalidDegree(ispline_degree));
    }
    let value_degree = ispline_degree
        .checked_add(1)
        .ok_or_else(|| BasisError::InvalidInput("I-spline degree overflow".to_string()))?;
    let mass = bspline_mass_factor(knot_vector, value_degree)?;
    // `I_j = Σ_{r > j} B_r`, less its value at the left end.
    let left = bspline_endpoint_row(&knot_vector.to_owned(), value_degree, 0, false)?;
    let columns = mass.ncols() - 1;
    let mut cumulative = Array2::<f64>::zeros((columns + 1, columns));
    for column in 0..columns {
        let anchor = left.slice(s![column + 1..]).sum();
        let mut entries = cumulative.column_mut(column);
        entries.slice_mut(s![column + 1..]).fill(1.0);
        entries -= anchor;
    }
    Ok(fast_ata(&fast_ab(&mass, &cumulative)))
}

/// Energy factor of `∫f²` over the interval where the B-splines sum to one.
pub(crate) fn bspline_mass_factor(
    knots: ArrayView1<f64>,
    degree: usize,
) -> Result<Array2<f64>, BasisError> {
    validate_knots_for_degree(knots, degree)?;
    validate_knot_spans_nondegenerate(knots, degree)?;
    let spans: Vec<(f64, f64)> = (degree..knots.len() - degree - 1)
        .map(|k| (knots[k], knots[k + 1]))
        .filter(|(start, end)| start < end)
        .collect();
    if spans.is_empty() {
        crate::bail_invalid_basis!("the B-spline basis has no interval to integrate over");
    }
    let rows = BsplineRows::new(knots, degree, 0)?;
    Ok(derivative_energy_factor(&rows, &spans, degree))
}

/// Energy factor of `∮f²` over one period of `num_basis` wrapped translates.
pub(crate) fn cyclic_mass_factor(
    degree: usize,
    num_basis: usize,
    period: f64,
) -> Result<Array2<f64>, BasisError> {
    let rows = PeriodicBsplineRows::new(0.0, 1.0, degree, num_basis, 0)?;
    let cells = unit_circle_cells(num_basis);
    Ok(derivative_energy_factor(&rows, &cells, degree) * period.sqrt())
}

/// `S_ab = ∮ B_a^{(order)}(θ) B_b^{(order)}(θ) dθ` over one period, for `num_basis` equal functions
/// at the distance `h = period / num_basis`. It leaves the constants free. Where the knots start
/// makes no difference on a circle.
pub fn cyclic_bspline_derivative_penalty_matrix(
    degree: usize,
    num_basis: usize,
    period: f64,
    order: usize,
) -> Result<Array2<f64>, BasisError> {
    let unit_factor = cyclic_unit_energy_factor(degree, num_basis, period, order)?;
    let mut penalty = fast_ata(&unit_factor);
    gam_linalg::matrix::symmetrize_in_place(&mut penalty);
    // On the matrix and not on the factor (see [`scale_gram_by_coordinate_covariance`]).
    scale_gram_by_coordinate_covariance(penalty, period, order)
}

/// Constructive energy factor for the exact cyclic B-spline roughness.
pub(crate) fn cyclic_bspline_derivative_penalty_factor(
    degree: usize,
    num_basis: usize,
    period: f64,
    order: usize,
) -> Result<Array2<f64>, BasisError> {
    let mut factor = cyclic_unit_energy_factor(degree, num_basis, period, order)?;
    rescale_derivative_factor(&mut factor, period, order)?;
    Ok(factor)
}

/// The factor for a period of 1. `period` is checked here and applied by the caller, to the matrix
/// or the factor.
fn cyclic_unit_energy_factor(
    degree: usize,
    num_basis: usize,
    period: f64,
    order: usize,
) -> Result<Array2<f64>, BasisError> {
    validate_cyclic_roughness(degree, num_basis, period, order)?;

    // The integral over the whole circle doesn't depend on the origin.
    let rows = PeriodicBsplineRows::new(0.0, 1.0, degree, num_basis, order)?;
    Ok(derivative_energy_factor(
        &rows,
        &unit_circle_cells(num_basis),
        degree - order,
    ))
}

/// The knot cells of `num_basis` uniform translates on the circle `[0, 1)`.
fn unit_circle_cells(num_basis: usize) -> Vec<(f64, f64)> {
    let cells = num_basis as f64;
    (0..num_basis)
        .map(|cell| (cell as f64 / cells, (cell + 1) as f64 / cells))
        .collect()
}

/// Validate a cyclic roughness request: more wrapped translates than the
/// degree, a finite positive period, and an order `1 ≤ m ≤ degree` below the
/// basis size.
fn validate_cyclic_roughness(
    degree: usize,
    num_basis: usize,
    period: f64,
    order: usize,
) -> Result<(), BasisError> {
    if degree < 1 {
        return Err(BasisError::InvalidDegree(degree));
    }
    if num_basis <= degree {
        crate::bail_invalid_basis!(
            "cyclic roughness penalty requires more basis functions ({num_basis}) than degree ({degree})"
        );
    }
    if !period.is_finite() || period <= 0.0 {
        crate::bail_invalid_basis!(
            "cyclic roughness penalty requires a finite positive period, got {period}"
        );
    }
    if order == 0 || order >= num_basis {
        return Err(BasisError::InvalidPenaltyOrder { order, num_basis });
    }
    if order > degree {
        return Err(BasisError::InsufficientDegreeForDerivative {
            degree,
            derivative_order: order,
            minimum_degree: order,
        });
    }
    Ok(())
}

/// The factor of the harmonic roughness over one period,
///
/// ```text
/// J_m(f) = ∮ ( f^{(m)}(θ) + ω² (f − f̄)^{(m−2)}(θ) )² dθ,   ω = 2π / period,  m ≥ 2,
/// ```
///
/// with the mean `f̄`, which matters for `m = 2` only. It leaves `{1, sin ωθ, cos ωθ}` free. For
/// `f = Σ_k c_k e^{ikωθ}`
///
/// ```text
/// J_m(f) = period · ω^{2m} Σ_{k≠0} k^{2(m−2)} (k² − 1)² |c_k|²,
/// ```
///
/// where `cyclic_bspline_derivative_penalty_factor` has `period · ω^{2m} Σ_k k^{2m} |c_k|²`. They
/// agree for large `k`. This one doesn't charge the first wave, which is on a circle what the
/// straight line is on an interval.
///
/// On each span the lower term is a polynomial of degree `p − m + 2`, so `p − m + 3` points
/// integrate the square exactly. All functions have the same integral, so
/// `f̄ = Σ_a β_a / num_basis`. With the period the roughness scales as the other one does,
/// `S_θ = period^{1−2m} S_u`.
pub(crate) fn cyclic_bspline_harmonic_penalty_factor(
    degree: usize,
    num_basis: usize,
    period: f64,
    order: usize,
) -> Result<Array2<f64>, BasisError> {
    validate_cyclic_roughness(degree, num_basis, period, order)?;
    if order < 2 {
        return Err(BasisError::InvalidPenaltyOrder { order, num_basis });
    }
    let highest = PeriodicBsplineRows::new(0.0, 1.0, degree, num_basis, order)?;
    let lower = PeriodicBsplineRows::new(0.0, 1.0, degree, num_basis, order - 2)?;
    let omega_squared = (2.0 * std::f64::consts::PI).powi(2);
    // `− ω² f̄` at order 2: the mean is a functional of the whole coefficient
    // vector, so it charges every translate equally.
    let mean_term = if order == 2 {
        omega_squared / num_basis as f64
    } else {
        0.0
    };
    let (nodes, weights) = gauss_legendre(degree - order + 3);
    let mut factor = Array2::<f64>::zeros((num_basis * nodes.len(), num_basis));
    let mut row = vec![0.0_f64; degree + 1];
    let mut lower_row = vec![0.0_f64; degree + 1];
    let mut factor_rows = factor.rows_mut().into_iter();
    for (start, end) in unit_circle_cells(num_basis) {
        let (mid, half) = (0.5 * (start + end), 0.5 * (end - start));
        for ((node, weight), mut entries) in nodes.iter().zip(&weights).zip(&mut factor_rows) {
            let x = mid + half * node;
            let root_weight = (weight * half).sqrt();
            entries.fill(-root_weight * mean_term);
            // Both orders have the same support at `x`.
            let first = highest.row(x, &mut row);
            lower.row(x, &mut lower_row);
            for (offset, (high, low)) in row.iter().zip(&lower_row).enumerate() {
                entries[highest.column(first, offset)] +=
                    root_weight * (high + omega_squared * low);
            }
        }
    }
    rescale_derivative_factor(&mut factor, period, order)?;
    Ok(factor)
}

/// The free functions `{1, sin ωθ, cos ωθ}` of [`cyclic_bspline_harmonic_penalty_factor`] as
/// orthonormal columns of coefficients.
///
/// A turn by one knot permutes the coefficients and changes neither the roughness nor any other
/// product of functions. So all of these matrices are circulant, and the three functions are the
/// coefficients `1, sin(2πa/K), cos(2πa/K)`. The splines nearest to the two waves keep a little
/// energy of the waves `1 ± K, 1 ± 2K, …`, which goes to 0 on finer knots.
pub(crate) fn cyclic_harmonic_null_frame(num_basis: usize) -> Result<Array2<f64>, BasisError> {
    // A frequency-one mode needs at least three translates to be distinct from
    // its own alias.
    if num_basis < 3 {
        crate::bail_invalid_basis!(
            "cyclic harmonic null frame requires at least 3 basis functions, got {num_basis}"
        );
    }
    let k = num_basis as f64;
    let constant = k.recip().sqrt();
    let harmonic = (2.0 / k).sqrt();
    let mut frame = Array2::<f64>::zeros((num_basis, 3));
    for a in 0..num_basis {
        let phase = 2.0 * std::f64::consts::PI * a as f64 / k;
        frame[[a, 0]] = constant;
        frame[[a, 1]] = harmonic * phase.sin();
        frame[[a, 2]] = harmonic * phase.cos();
    }
    Ok(frame)
}

/// The knots mapped to `[0, 1]`, so that the units of the covariate don't matter for the
/// integration.
fn normalized_open_knot_vector(
    knot_vector: ArrayView1<f64>,
    degree: usize,
    num_basis: usize,
) -> Result<(Array1<f64>, f64), BasisError> {
    let left = knot_vector[degree];
    let right = knot_vector[num_basis];
    let domain_scale = right - left;
    if !domain_scale.is_finite() || domain_scale <= 0.0 {
        return Err(BasisError::InvalidKnotVector(format!(
            "B-spline roughness domain [{left}, {right}] must have finite positive width"
        )));
    }
    let normalized = knot_vector.mapv(|knot| (knot - left) / domain_scale);
    validate_knot_spans_nondegenerate(normalized.view(), degree)?;
    Ok((normalized, domain_scale))
}

/// Refuse knots for which a derivative of the order `m` has no square integral. At an inner knot
/// that is there `r` times a spline of degree `p` has `p − r` continuous derivatives, so
/// `r ≤ p − m + 1`.
fn validate_sobolev_knot_multiplicity(
    knot_vector: ArrayView1<f64>,
    degree: usize,
    order: usize,
    num_basis: usize,
) -> Result<(), BasisError> {
    let left = knot_vector[degree];
    let right = knot_vector[num_basis];
    let max_multiplicity = degree - order + 1;
    let mut i = 0usize;
    while i < knot_vector.len() {
        let knot = knot_vector[i];
        let mut end = i + 1;
        while end < knot_vector.len() && knot_vector[end] == knot {
            end += 1;
        }
        let multiplicity = end - i;
        if knot > left && knot < right && multiplicity > max_multiplicity {
            return Err(BasisError::InvalidKnotVector(format!(
                "interior knot {knot} has multiplicity {multiplicity}, but an order-{order} L2 derivative of a degree-{degree} spline requires multiplicity <= {max_multiplicity}"
            )));
        }
        i = end;
    }
    Ok(())
}

/// Under `x = a + c·u`, an order-`m` derivative Gram transforms as
/// `S_x = c^(1-2m) S_u`.
fn derivative_gram_coordinate_scale(domain_scale: f64, order: usize) -> Result<f64, BasisError> {
    let twice_order = order
        .checked_mul(2)
        .and_then(|value| i32::try_from(value).ok())
        .ok_or_else(|| {
            BasisError::InvalidInput(format!(
                "derivative order {order} is too large to scale the roughness Gram"
            ))
        })?;
    let scale = domain_scale.powi(1 - twice_order);
    if !scale.is_finite() || scale <= 0.0 {
        return Err(BasisError::InvalidInput(format!(
            "order-{order} roughness scaling over domain width {domain_scale} is not representable"
        )));
    }
    Ok(scale)
}

/// `c^(1−2m)` times the roughness on the unit interval, or an error where the result has no use as
/// numbers.
///
/// The factor goes onto the matrix. One product for each entry scales all of them alike, also those
/// that are only rounding. A factor scaled by the root of it adds up in another order, which
/// changes such entries by all of their size at an extreme `c`. And it is the matrix that
/// overflows: at a tiny period `A` is finite and `AᵀA` isn't.
fn scale_gram_by_coordinate_covariance(
    mut gram: Array2<f64>,
    domain_scale: f64,
    order: usize,
) -> Result<Array2<f64>, BasisError> {
    let scale = derivative_gram_coordinate_scale(domain_scale, order)?;
    gram.mapv_inplace(|value| value * scale);
    if gram.iter().any(|value| !value.is_finite()) {
        return Err(BasisError::InvalidInput(format!(
            "order-{order} roughness Gram over domain width {domain_scale} is not representable"
        )));
    }
    // A function whose own energy underflows to 0 would be free.
    let lost_energy = gram.diag().iter().any(|value| *value <= 0.0);
    if lost_energy {
        return Err(BasisError::InvalidInput(format!(
            "order-{order} roughness Gram over domain width {domain_scale} lost a basis-function energy"
        )));
    }
    Ok(gram)
}

/// Apply exact coordinate covariance to the energy factor and reject a scale
/// whose floating representation would erase any basis-function energy.
fn rescale_derivative_factor(
    factor: &mut Array2<f64>,
    domain_scale: f64,
    order: usize,
) -> Result<(), BasisError> {
    let root_scale = derivative_gram_coordinate_scale(domain_scale, order)?.sqrt();
    factor.mapv_inplace(|value| value * root_scale);
    if factor.iter().any(|value| !value.is_finite()) {
        return Err(BasisError::InvalidInput(format!(
            "order-{order} roughness factor over domain width {domain_scale} is not representable"
        )));
    }
    let preserves_all_basis_energies =
        (0..factor.ncols()).all(|column| factor.column(column).iter().any(|value| *value != 0.0));
    if !preserves_all_basis_energies {
        return Err(BasisError::InvalidInput(format!(
            "order-{order} roughness factor over domain width {domain_scale} lost a basis-function energy"
        )));
    }
    Ok(())
}

/// `A` with `AᵀA = Σ_spans ∫ b(x) b(x)ᵀ dx` for functions `rows` that are polynomials of degree
/// `piece_degree` on every span. `piece_degree + 1` points of Gauss–Legendre integrate their
/// products exactly.
fn derivative_energy_factor(
    rows: &dyn BandedRows,
    spans: &[(f64, f64)],
    piece_degree: usize,
) -> Array2<f64> {
    let (nodes, weights) = gauss_legendre(piece_degree + 1);
    let mut factor = Array2::<f64>::zeros((spans.len() * nodes.len(), rows.ncols()));
    let mut row = vec![0.0_f64; rows.support()];
    let mut factor_rows = factor.rows_mut().into_iter();
    for &(start, end) in spans {
        let (mid, half) = (0.5 * (start + end), 0.5 * (end - start));
        for ((node, weight), mut entries) in nodes.iter().zip(&weights).zip(&mut factor_rows) {
            let root_weight = (weight * half).sqrt();
            let first = rows.row(mid + half * node, &mut row);
            for (offset, value) in row.iter().enumerate() {
                entries[rows.column(first, offset)] = root_weight * value;
            }
        }
    }
    factor
}

#[cfg(test)]
mod tests;
