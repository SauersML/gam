//! Whether a cone-truncated Laplace posterior is proper, decided exactly.
//!
//! A constrained mode need not have a positive definite Hessian `H`: the posterior
//! `exp(−½dᵀHd)` on `{d : Ad ≥ b}` is normalizable exactly when `dᵀHd > 0` for every
//! nonzero `d` of the recession cone `{Ad ≥ 0}`. In the coordinates `w = Ad` this
//! splits into positive definiteness on `null(A)` and strict copositivity of the
//! reduced precision `M` on `{w ≥ 0}`. `min wᵀMw` over the simplex is attained at a
//! stationary point in the relative interior of some face, so going through all
//! `2^q − 1` supports of the `q` retained constraint rows decides the second.

use gam_linalg::faer_ndarray::{FaerEigh, FaerSvd};
use gam_linalg::roundoff::{factor_singular_band, symmetric_spectrum_rounding_band};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use serde::{Deserialize, Serialize};

/// Inertia `(positive, zero, negative)` of a symmetric matrix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inertia {
    pub positive: usize,
    pub zero: usize,
    pub negative: usize,
}

impl Inertia {
    /// The signs of a symmetric spectrum. An eigenvalue inside its `band` counts as zero.
    fn of_spectrum(eigenvalues: &Array1<f64>, band: impl Fn(usize) -> f64) -> Self {
        let mut inertia = Self::default();
        for (index, &value) in eigenvalues.iter().enumerate() {
            let band = band(index);
            if value > band {
                inertia.positive += 1;
            } else if value < -band {
                inertia.negative += 1;
            } else {
                inertia.zero += 1;
            }
        }
        inertia
    }
}

/// What a cone-truncated posterior's properness was decided against.
///
/// Every field is a measured quantity rather than a summary, because the point
/// of this type is that a decline can name what it declined on.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConeProperness {
    /// The reduced precision `M` on the recession cone's normal coordinates
    /// `w = Ad`: `wᵀMw` is the STATIONARY value of `dᵀHd` on `{d : Ad = w}`, which
    /// is its minimum exactly when `H` is positive definite on `null(A)`.
    pub reduced: Array2<f64>,
    /// `In(M)`.
    pub reduced_inertia: Inertia,
    /// `In(ZᵀHZ)` for `Z` an orthonormal basis of `null(A)`, the recession cone's
    /// LINEALITY space: both `±d` are feasible there, so a negative direction is
    /// impropriety.
    pub lineality_inertia: Inertia,
    /// `min wᵀMw` over the unit simplex, each `w_i` in the unit that gives the direction
    /// of row `i` length one: the posterior is proper where it is above
    /// [`Self::minimum_rounding`]. `None` means the face is too wide for the exact `2^q`
    /// enumeration, so properness is undecided — never assumed.
    pub copositive_minimum: Option<f64>,
    /// Bound on the rounding error of `wᵀMw` everywhere on that simplex.
    pub minimum_rounding: f64,
    /// The simplex point attaining [`Self::copositive_minimum`]. Where that minimum
    /// is non-positive, its support names the constraint rows whose normal
    /// coordinates carry the feasible direction of non-positive curvature (#979).
    pub copositive_minimizer: Option<Array1<f64>>,
}

impl ConeProperness {
    /// `In(H) = In(ZᵀHZ) + In(M)`, Haynsworth's inertia additivity.
    pub fn ambient_inertia(&self) -> Inertia {
        let (reduced, lineality) = (self.reduced_inertia, self.lineality_inertia);
        Inertia {
            positive: reduced.positive + lineality.positive,
            zero: reduced.zero + lineality.zero,
            negative: reduced.negative + lineality.negative,
        }
    }

    /// `None` when the face is too wide for the exact enumeration and `null(A)` does
    /// not decide by itself. Curvature along a feasible ray that rounding does not
    /// resolve from zero counts as none.
    pub fn is_proper(&self) -> Option<bool> {
        if self.lineality_inertia.negative > 0 {
            return Some(false);
        }
        self.copositive_minimum.map(|minimum| minimum > self.minimum_rounding)
    }

    /// One line naming every quantity the verdict was decided against, for a
    /// refusal or a decline to carry.
    pub fn summary(&self) -> String {
        let verdict = match self.is_proper() {
            Some(true) => "PROPER".to_string(),
            Some(false) => "IMPROPER".to_string(),
            None => format!(
                "UNDECIDED (the exact enumeration is out of range at q = {})",
                self.reduced.nrows()
            ),
        };
        let copositive = match self.copositive_minimum {
            Some(minimum) => format!("{minimum:.6e} ± {:.1e}", self.minimum_rounding),
            None => "not enumerated".to_string(),
        };
        // Where the simplex minimum proves impropriety, name the constraint rows the
        // feasible direction of non-positive curvature moves along (#979).
        let support = match self.copositive_minimizer.as_ref() {
            Some(point)
                if self.lineality_inertia.negative == 0 && self.is_proper() == Some(false) =>
            {
                let rows: Vec<usize> = (0..point.len()).filter(|&row| point[row] > 0.0).collect();
                format!(", attained along constraint row(s) {rows:?}")
            }
            _ => String::new(),
        };
        let ambient = self.ambient_inertia();
        format!(
            "cone-truncated posterior is {verdict}: In(H) = ({}, {}, {}), \
             In(M) = ({}, {}, {}), In(ZᵀHZ) = ({}, {}, {}) on null(A), \
             min wᵀMw over the simplex = {copositive}{support}",
            ambient.positive,
            ambient.zero,
            ambient.negative,
            self.reduced_inertia.positive,
            self.reduced_inertia.zero,
            self.reduced_inertia.negative,
            self.lineality_inertia.positive,
            self.lineality_inertia.zero,
            self.lineality_inertia.negative,
        )
    }
}

/// A cone-truncated precision `H` on the coordinates `w = Ad` of its constraint rows.
#[derive(Debug)]
pub(crate) struct ConeReduction {
    /// `M`, with `wᵀMw = stat{ dᵀHd : Ad = w }`.
    pub(crate) precision: Array2<f64>,
    /// `In(ZᵀHZ)`.
    lineality_inertia: Inertia,
    /// `G`, with `Gw` the stationary `d`, in units that make every row of `H` at most one.
    lift: Array2<f64>,
    /// Rounding error of `dᵀHd` in those units, for a `d` of length one.
    band: f64,
}

/// Reduce `H` to the recession cone's normal coordinates.
///
/// For a feasible set `{d : Ad ≥ b}` the recession cone is `{d : Ad ≥ 0}`. Splitting
/// `d = Zt + Nw` with `Z` a basis of `null(A)` and `w = Ad` leaves
/// `wᵀMw = stat{ dᵀHd : Ad = w }`, the minimum exactly when `ZᵀHZ ≻ 0` and a Schur
/// complement either way. `H` is indefinite here, so `M = (AH⁻¹Aᵀ)⁻¹` is no route to it:
/// only `ZᵀHZ` is inverted.
///
/// `M` does not depend on the units of `d`, so `H` is first scaled to rows of at most
/// one (Bunch 1971). A strongly penalized block then does not hide the curvature of
/// another one.
///
/// The reduction exists exactly when `A` has full row rank and `H` is nonsingular on
/// `null(A)`, and a failure names which of the two the face broke:
///
/// * the thin SVD `A = UΣV₁ᵀ` must resolve all `q` singular values above its
///   backward-error band ([`factor_singular_band`]), or the rows are dependent;
/// * every eigenvalue of `ZᵀHZ` must lie outside its rounding band. One inside is a
///   lineality direction without resolved curvature, which is itself impropriety.
///
/// With `d = V₁u + Zt` the constraint values are `w = UΣu`, so the stationary `d` is
/// `Gw` for `G = (I − Z(ZᵀHZ)⁻¹ZᵀH)·V₁Σ⁻¹Uᵀ`, and `M = GᵀHG`.
pub(crate) fn reduced_cone_precision(
    hessian: ArrayView2<'_, f64>,
    constraints: ArrayView2<'_, f64>,
) -> Result<ConeReduction, String> {
    let p = hessian.nrows();
    if hessian.ncols() != p {
        return Err(format!(
            "cone reduction needs a square ambient precision, got {}x{}",
            hessian.nrows(),
            hessian.ncols()
        ));
    }
    let q = constraints.nrows();
    if constraints.ncols() != p {
        return Err(format!(
            "cone reduction: the ambient precision is {p}x{p} but the constraint rows have \
             {} columns",
            constraints.ncols()
        ));
    }
    if q == 0 {
        return Err(
            "cone reduction needs at least one inequality row; with none the recession cone \
             is all of R^p and properness is just positive definiteness of H"
                .to_string(),
        );
    }
    if q > p {
        return Err(format!(
            "cone reduction: {q} constraint rows in {p} dimensions cannot be independent, so \
             the reduction's coordinates are not well defined; canonicalize the face to an \
             independent row basis first"
        ));
    }
    if hessian
        .iter()
        .chain(constraints.iter())
        .any(|value| !value.is_finite())
    {
        return Err(
            "cone reduction: the ambient precision or the constraint rows carry a non-finite \
             entry, so neither can be trusted"
                .to_string(),
        );
    }
    let mut scaled = (&hessian + &hessian.t()) * 0.5;
    let mut units = Array1::<f64>::ones(p);
    for row in 0..p {
        let largest = (0..row).fold(scaled[[row, row]].abs().sqrt(), |largest, column| {
            largest.max(scaled[[row, column]].abs() * units[column])
        });
        if largest > 0.0 {
            units[row] = largest.recip();
        }
    }
    for ((row, column), value) in scaled.indexed_iter_mut() {
        *value *= units[row] * units[column];
    }
    // The formation of `H` and the two products of a congruence each round by at most
    // `p·ε·‖H‖_F`.
    let norm = scaled.iter().map(|value| value * value).sum::<f64>().sqrt();
    let band = 3.0 * p as f64 * f64::EPSILON * norm;

    let (left_vectors, singular, right_transposed) = (&constraints * &units)
        .svd(true, true)
        .map_err(|error| format!("cone reduction: the constraint rows' SVD failed: {error}"))?;
    let (Some(left_vectors), Some(right_transposed)) = (left_vectors, right_transposed) else {
        return Err(
            "cone reduction: the constraint rows' SVD returned no singular vectors".to_string(),
        );
    };
    let sigma_max = singular
        .iter()
        .fold(0.0f64, |worst, value| worst.max(value.abs()));
    let rank_band = factor_singular_band(q, p, sigma_max);
    let resolved = singular.iter().filter(|&&value| value > rank_band).count();
    if resolved < q {
        return Err(format!(
            "cone reduction: the {q} constraint rows are dependent: only {resolved} of their \
             singular values {singular:?} are resolved above the SVD's rounding band \
             {rank_band:.3e}, so the reduction's coordinates are not well defined; canonicalize \
             the face to an independent row basis first"
        ));
    }
    let mut row_coordinates = left_vectors.t().to_owned();
    for (index, mut row) in row_coordinates.rows_mut().into_iter().enumerate() {
        row /= singular[index];
    }
    let mut lift = right_transposed.t().dot(&row_coordinates);

    let mut lineality_inertia = Inertia::default();
    if p > q {
        // `I − V₁V₁ᵀ` is the orthogonal projector onto `null(A)`: its spectrum is
        // `q` zeros and `p − q` ones, so the eigenvectors of its `p − q` largest
        // eigenvalues are an orthonormal basis `Z` of the lineality space.
        let projector = Array2::<f64>::eye(p) - right_transposed.t().dot(&right_transposed);
        let (projector_values, projector_vectors) = projector
            .eigh(faer::Side::Lower)
            .map_err(|error| {
                format!(
                    "cone reduction: the null-space projector's eigendecomposition failed: \
                     {error}"
                )
            })?;
        let mut order: Vec<usize> = (0..p).collect();
        order.sort_by(|&first, &second| {
            projector_values[first].total_cmp(&projector_values[second])
        });
        let lineality_basis = projector_vectors.select(Axis(1), &order[q..]);
        let (lineality_values, lineality_vectors) = lineality_basis
            .t()
            .dot(&scaled)
            .dot(&lineality_basis)
            .eigh(faer::Side::Lower)
            .map_err(|error| {
                format!("cone reduction: ZᵀHZ's eigendecomposition failed: {error}")
            })?;
        if let Some(unresolved) = lineality_values.iter().find(|value| value.abs() <= band) {
            return Err(format!(
                "cone reduction: H is singular on null(A): with H scaled to unit rows, ZᵀHZ \
                 carries the eigenvalue {unresolved:.3e}, inside its rounding band {band:.3e}. \
                 null(A) is the recession cone's lineality space, so a direction there without \
                 resolved curvature is itself impropriety"
            ));
        }
        lineality_inertia = Inertia::of_spectrum(&lineality_values, |_| band);
        let principal = lineality_basis.dot(&lineality_vectors);
        let mut stationary = principal.t().dot(&scaled).dot(&lift);
        for (mut row, &value) in stationary.rows_mut().into_iter().zip(&lineality_values) {
            row /= -value;
        }
        lift += &principal.dot(&stationary);
    }
    let congruence = lift.t().dot(&scaled).dot(&lift);
    Ok(ConeReduction {
        precision: (&congruence + &congruence.t()) * 0.5,
        lineality_inertia,
        lift,
        band,
    })
}

/// Decide whether the Laplace posterior with precision `hessian`, truncated to
/// `{d : constraints·d ≥ b}`, is proper.
///
/// `Gw` is stationary, so to first order an error in `G` does not move `wᵀMw`, and what
/// remains is the rounding of `dᵀHd` at `d = Gw`. Neither the inertia of `M` nor its
/// copositivity depends on the units of `w`. With every column of `G` of length one,
/// `|Gw| ≤ 1` on the whole simplex, and a direction that rounding does not resolve cannot
/// hide behind a smaller value along another row.
pub(crate) fn cone_properness_certificate(
    hessian: ArrayView2<'_, f64>,
    constraints: ArrayView2<'_, f64>,
) -> Result<ConeProperness, String> {
    let reduction = reduced_cone_precision(hessian, constraints)?;
    let lengths = reduction.lift.map_axis(Axis(0), |column| column.dot(&column).sqrt());
    let mut precision = reduction.precision.clone();
    for ((row, column), value) in precision.indexed_iter_mut() {
        *value /= lengths[row] * lengths[column];
    }
    let (values, _) = precision
        .eigh(faer::Side::Lower)
        .map_err(|error| format!("reduced precision eigendecomposition failed: {error}"))?;
    // `|Gv|² ≤ q` for an eigenvector `v` of length one.
    let spectrum_band = symmetric_spectrum_rounding_band(&values.to_vec())
        .max(lengths.len() as f64 * reduction.band);
    let reduced_inertia = Inertia::of_spectrum(&values, |_| spectrum_band);
    // Only enumerate when the answer would be exact. `copositive_simplex_minimum`
    // owns that range, and an out-of-range face reports UNDECIDED rather than
    // borrowing a cheaper sufficient condition and calling it a proof.
    let (copositive_minimum, copositive_minimizer) =
        match copositive_simplex_minimum(precision.view()) {
            Ok((minimum, point)) => (Some(minimum), Some(point)),
            Err(out_of_range) => {
                log::trace!("[cone properness] exact copositivity not enumerated: {out_of_range}");
                (None, None)
            }
        };
    Ok(ConeProperness {
        minimum_rounding: reduction.band,
        reduced: reduction.precision,
        reduced_inertia,
        lineality_inertia: reduction.lineality_inertia,
        copositive_minimum,
        copositive_minimizer,
    })
}

/// Solve `A y = b` for a small dense `A` by Gaussian elimination with partial
/// pivoting. `None` when a pivot falls below `1e-12` of the largest entry.
fn small_solve(a: &Array2<f64>, b: &Array1<f64>) -> Option<Array1<f64>> {
    let floor = 1e-12 * a.iter().fold(0.0f64, |worst, value| worst.max(value.abs()));
    let n = a.nrows();
    let mut work = a.clone();
    let mut rhs = b.clone();
    for column in 0..n {
        let mut pivot_row = column;
        let mut best = work[[column, column]].abs();
        for row in (column + 1)..n {
            let candidate = work[[row, column]].abs();
            if candidate > best {
                best = candidate;
                pivot_row = row;
            }
        }
        if !best.is_finite() || best <= floor {
            return None;
        }
        if pivot_row != column {
            for j in 0..n {
                let swap = work[[column, j]];
                work[[column, j]] = work[[pivot_row, j]];
                work[[pivot_row, j]] = swap;
            }
            rhs.swap(column, pivot_row);
        }
        let pivot = work[[column, column]];
        for row in (column + 1)..n {
            let factor = work[[row, column]] / pivot;
            if factor == 0.0 {
                continue;
            }
            for j in column..n {
                work[[row, j]] -= factor * work[[column, j]];
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    let mut solution = Array1::<f64>::zeros(n);
    for row in (0..n).rev() {
        let mut total = rhs[row];
        for column in (row + 1)..n {
            total -= work[[row, column]] * solution[column];
        }
        solution[row] = total / work[[row, row]];
    }
    if solution.iter().any(|value| !value.is_finite()) {
        return None;
    }
    Some(solution)
}

/// Exact minimum of `wᵀMw` over the unit simplex `{w ≥ 0, 1ᵀw = 1}` and a point that
/// attains it. Strictly positive iff `M` is strictly copositive.
///
/// On the simplex `wᵀ(M/‖M‖_max + 2·11ᵀ)w` is the same function up to scale and
/// shift, and that matrix has every entry in `[1, 3]`. A stationary point of the face
/// with support `S` then solves `M'_SS w ∝ 1` with `w > 0`. Where `M'_SS` is singular,
/// a null vector sums to zero or has both signs, so the face either has no stationary
/// point or a line of them that ends on a smaller face.
pub(crate) fn copositive_simplex_minimum(
    matrix: ArrayView2<'_, f64>,
) -> Result<(f64, Array1<f64>), String> {
    let n = matrix.nrows();
    if matrix.ncols() != n {
        return Err(format!(
            "copositivity needs a square matrix, got {}x{}",
            matrix.nrows(),
            matrix.ncols()
        ));
    }
    if n == 0 || n > 20 {
        return Err(format!(
            "exact copositivity enumerates 2^n faces and is meant for a retained \
             constraint face; n = {n} is out of range"
        ));
    }
    let scale = matrix
        .iter()
        .fold(f64::MIN_POSITIVE, |worst, value| worst.max(value.abs()));
    let shifted = matrix.mapv(|value| value / scale + 2.0);
    let mut best = f64::INFINITY;
    let mut best_point = Array1::<f64>::zeros(n);
    for mask in 1u32..(1u32 << n) {
        let support: Vec<usize> = (0..n).filter(|j| mask & (1 << j) != 0).collect();
        let block = shifted.select(Axis(0), &support).select(Axis(1), &support);
        let Some(solution) = small_solve(&block, &Array1::ones(support.len())) else {
            continue;
        };
        if solution.iter().any(|&value| !(value > 0.0)) {
            continue;
        }
        let total = solution.sum();
        let mut point = Array1::<f64>::zeros(n);
        for (&row, &value) in support.iter().zip(solution.iter()) {
            point[row] = value / total;
        }
        let value = point.dot(&matrix.dot(&point));
        if value < best {
            best = value;
            best_point = point;
        }
    }
    if !best.is_finite() {
        return Err("copositivity enumeration produced no finite face value".to_string());
    }
    Ok((best, best_point))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, s};

    fn inertia(positive: usize, zero: usize, negative: usize) -> Inertia {
        Inertia { positive, zero, negative }
    }

    fn certified(hessian: &Array2<f64>, walls: &Array2<f64>) -> ConeProperness {
        cone_properness_certificate(hessian.view(), walls.view()).expect("a certificate")
    }

    /// `(A H⁻¹ Aᵀ)·M = I` when `H` is positive definite. The reduction never forms `H⁻¹`, because
    /// it has to work where there is none.
    #[test]
    fn the_reduced_precision_inverts_the_covariance_across_the_walls() {
        let curvature = array![1.0_f64, 2.0, 4.0, 8.0];
        let walls = array![[1.0, 0.0, -1.0, 0.0], [0.0, 2.0, 1.0, -0.5]];
        let reduced =
            reduced_cone_precision(Array2::from_diag(&curvature).view(), walls.view())
                .expect("independent walls")
                .precision;
        let covariance = Array2::from_diag(&curvature.mapv(f64::recip));
        let product = walls.dot(&covariance).dot(&walls.t()).dot(&reduced);
        let gap = &product - &Array2::<f64>::eye(2);
        assert!(gap.iter().all(|entry| entry.abs() < 1e-12), "{product}");
    }

    /// A survival fit's time block has a curvature of `4.29e6` here and is coupled so strongly to
    /// the free block that `H` is indefinite. `M = τI − C F⁻¹ Cᵀ` exists all the same. An
    /// elimination with one floor for all pivots refused it (#3008).
    #[test]
    fn a_large_curvature_face_reduces_in_its_own_units() {
        let (tau, free) = (4.29e6_f64, array![2.0_f64, 4.0]);
        let coupling = array![[3000.0_f64, 0.0], [0.0, 1000.0], [500.0, 0.0]];
        let mut hessian = Array2::<f64>::zeros((5, 5));
        hessian.slice_mut(s![..3, ..3]).assign(&(Array2::<f64>::eye(3) * tau));
        hessian.slice_mut(s![..3, 3..]).assign(&coupling);
        hessian.slice_mut(s![3.., ..3]).assign(&coupling.t());
        hessian.slice_mut(s![3.., 3..]).assign(&Array2::from_diag(&free));
        let expected = Array2::<f64>::eye(3) * tau - (&coupling / &free).dot(&coupling.t());
        assert!(expected[[0, 0]] < 0.0, "one direction of the face has negative curvature");

        let walls = Array2::<f64>::eye(5).slice(s![..3, ..]).to_owned();
        let reduced = reduced_cone_precision(hessian.view(), walls.view())
            .expect("a positive definite free block")
            .precision;
        // The blocks are formed in computed bases, each to `5ε·‖H‖`, and that moves `C F⁻¹ Cᵀ`
        // by `1 + 2·‖C‖‖F⁻¹‖ + (‖C‖‖F⁻¹‖)²` times as much.
        let ratio = 3000.0_f64 / 2.0;
        let allowed = 5.0 * f64::EPSILON * (tau + 3000.0) * (1.0 + ratio) * (1.0 + ratio);
        let gap = &reduced - &expected;
        assert!(gap.iter().all(|entry| entry.abs() <= allowed), "{reduced} against {expected}");
    }

    /// Curvature along the walls' own space decides first: both `±d` are feasible there. After it
    /// comes the least value of `wᵀMw` over the simplex, with `H` scaled to rows of one. It is found
    /// only for few walls.
    #[test]
    fn a_verdict_names_what_decided_it() {
        let wide = 21;
        let cases = [
            // `M = [1]` alone would say proper.
            (
                Array2::from_diag(&array![1.0, -1.0, 1.0]),
                array![[1.0, 0.0, 0.0]],
                inertia(1, 0, 1),
                Some(1.0),
                Some(false),
                "IMPROPER",
            ),
            // The eigenvector of −2 lies inside the orthant; the third row has no part in it (#979).
            (
                array![[1.0, -3.0, 0.0], [-3.0, 1.0, 0.0], [0.0, 0.0, 2.0]],
                Array2::eye(3),
                inertia(0, 0, 0),
                Some(-2.0 / 7.0),
                Some(false),
                "attained along constraint row(s) [0, 1]",
            ),
            // Twelve orders of magnitude apart, and each block is read in its own units.
            (
                Array2::from_diag(&array![1e12, 5.0, -3.0]),
                array![[0.0, 0.0, 1.0]],
                inertia(2, 0, 0),
                Some(-1.0),
                Some(false),
                "IMPROPER",
            ),
            (
                Array2::from_diag(&array![1e12, 5.0, -3.0]),
                array![[0.0, 1.0, 0.0]],
                inertia(1, 0, 1),
                Some(1.0),
                Some(false),
                "IMPROPER",
            ),
            // `M = 5/3`, along a direction of squared length `7/3`.
            (
                array![[1e18, 0.0, 0.0], [0.0, 3.0, 1.0], [0.0, 1.0, 2.0]],
                array![[0.0, 0.0, 1.0]],
                inertia(2, 0, 0),
                Some(5.0 / 7.0),
                Some(true),
                "PROPER",
            ),
            (Array2::eye(wide), Array2::eye(wide), inertia(0, 0, 0), None, None, "UNDECIDED"),
        ];
        for (hessian, walls, lineality, minimum, proper, words) in cases {
            let certificate = certified(&hessian, &walls);
            let summary = certificate.summary();
            assert_eq!(certificate.lineality_inertia, lineality, "{summary}");
            assert_eq!(certificate.is_proper(), proper, "{summary}");
            assert_eq!(certificate.copositive_minimum.is_some(), minimum.is_some(), "{summary}");
            for (got, want) in certificate.copositive_minimum.into_iter().zip(minimum) {
                assert!((got - want).abs() < 1e-12, "{got}, not {want}: {summary}");
            }
            assert!(summary.contains(words), "{words:?} is not in: {summary}");
            // A direction along the walls' own space touches no wall.
            assert!(lineality.negative == 0 || !summary.contains("attained along"), "{summary}");
        }
    }

    #[test]
    fn a_face_without_a_reduction_is_refused_by_its_reason() {
        let curved = Array2::from_diag(&array![4.0_f64, 3.0, 2.0]);
        let flat = Array2::from_diag(&array![4.0_f64, 0.0, 2.0]);
        for (hessian, walls, reason) in [
            (&curved, array![[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], "constraint rows are dependent"),
            (&curved, Array2::ones((4, 3)), "cannot be independent"),
            (&flat, array![[1.0, 0.0, 0.0]], "H is singular on null(A)"),
        ] {
            let message = reduced_cone_precision(hessian.view(), walls.view())
                .expect_err("no reduction exists");
            assert!(message.contains(reason), "{reason:?} is not in: {message}");
        }
    }

    /// The reduced precision of a location-scale fit, with one negative eigenvalue. The minimum is
    /// from an enumeration of the faces and a projected gradient from 4,000 starts (#2529).
    #[test]
    fn an_indefinite_matrix_can_be_copositive() {
        let matrix = array![
            [2144.265169679624, 1715.134178122592, 1747.5745584612605, 935.098928788, -2.7864165543774675, -0.20985105745649374],
            [1715.134178122592, 2085.4964662263064, 1875.9766836439958, 759.8968208234021, -39.68741458861115, -0.2501447114808116],
            [1747.5745584612605, 1875.9766836439958, 1822.1414523216163, 1123.054947333127, 109.2026621607369, -0.17598452900630168],
            [935.098928788, 759.8968208234021, 1123.054947333127, 938.363436676176, 106.59121181068619, -4.890252117554146],
            [-2.7864165543774675, -39.68741458861115, 109.2026621607369, 106.59121181068619, 23.64370794528972, -21.728482419069984],
            [-0.20985105745649374, -0.2501447114808116, -0.17598452900630168, -4.890252117554146, -21.728482419069984, 57.945174065326796],
        ];
        let certificate = certified(&matrix, &Array2::eye(6));
        assert_eq!(certificate.reduced_inertia, inertia(5, 0, 1));
        assert_eq!(certificate.is_proper(), Some(true), "{}", certificate.summary());
        let (minimum, point) = copositive_simplex_minimum(matrix.view()).expect("six walls");
        assert!((minimum - 6.683215003061817).abs() < 1e-9, "{minimum:.15e}");
        assert!((point.sum() - 1.0).abs() < 1e-9 && point.iter().all(|w| *w >= 0.0), "{point}");
    }

    /// The minimum lies inside the edge, at both vertices `M` is positive, and the verdict does not
    /// depend on the units of `M`.
    #[test]
    fn copositivity_is_decided_the_same_in_every_unit() {
        for scale in [1e-9, 1.0, 1e7, 1e12] {
            let improper = array![[1.0, -2.0], [-2.0, 1.0]] * scale;
            let (minimum, point) = copositive_simplex_minimum(improper.view()).expect("minimum");
            assert!((minimum + 0.5 * scale).abs() <= 1e-15 * scale, "{minimum:e} at {scale:e}");
            assert!((point[0] - 0.5).abs() <= 1e-15, "{point:?}");
            let flat = array![[1.0, -1.0], [-1.0, 1.0]] * scale;
            let (minimum, _) = copositive_simplex_minimum(flat.view()).expect("minimum");
            assert!(minimum.abs() <= 1e-15 * scale, "{minimum:e} at {scale:e}");
            assert_eq!(certified(&flat, &Array2::eye(2)).is_proper(), Some(false), "along (1, 1)");
        }
    }

    /// `H = λvvᵀ` is flat along a feasible direction. `M` is the difference of two numbers of size
    /// `λ`, and what rounding leaves of it is positive as often as not. A row of any curvature
    /// beside it changes nothing, and a curvature of `10⁻³` along the direction is seen.
    #[test]
    fn a_flat_feasible_direction_is_improper_at_every_curvature() {
        let block = |step: i32, scale: f64| {
            let v = array![[0.2 + 0.0437 * f64::from(step)], [1.9 - 0.0391 * f64::from(step)]];
            v.dot(&v.t()) * scale
        };
        for step in 1..40 {
            for scale in [1e-9, 1.0, 1e6, 1e12] {
                let certificate = certified(&block(step, scale), &array![[0.0, 1.0]]);
                let summary = certificate.summary();
                assert_eq!(certificate.is_proper(), Some(false), "{scale:e}, {step}: {summary}");
                assert_eq!(certificate.ambient_inertia(), inertia(1, 1, 0), "{scale:e}, {step}");
            }
            for (scale, floor, proper) in [(1e12, 0.0, false), (1e6, 0.0, false), (1e6, 1e-3, true)] {
                for beside in [1.0, 1e-6, 1e-12] {
                    let mut hessian = Array2::from_diag(&array![beside, floor, floor]);
                    hessian.slice_mut(s![1.., 1..]).scaled_add(1.0, &block(step, scale));
                    let walls = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
                    let certificate = certified(&hessian, &walls);
                    let summary = certificate.summary();
                    assert_eq!(
                        certificate.is_proper(),
                        Some(proper),
                        "{beside:e}, {scale:e}, {step}: {summary}"
                    );
                }
            }
        }
    }
}
