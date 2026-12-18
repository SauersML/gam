use crate::LinalgError;
use crate::faer_ndarray::{
    FaerCholesky, FaerCholeskyFactor, FaerEigh, array2_to_matmut, factorize_signed_symmetric,
    fast_ab, fast_abt, strict_symmetric_eigh,
};
use crate::matrix::symmetrize_in_place;
use crate::roundoff::{
    SymmetricAssembly, symmetric_assembly_band, symmetric_spectrum_rounding_band,
};
use faer::Side;
use ndarray::{
    Array1, Array2, Array3, ArrayBase, ArrayView1, ArrayView2, ArrayView3, Axis, Data, Dimension, s,
};

/// The SplitMix64 random stream: advances `state` and returns the next word.
/// [`splitmix64_hash`] is one step of it as a function of a seed.
#[inline]
pub const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// One [`splitmix64`] step from the state `x`: a hash of one word.
#[inline]
pub const fn splitmix64_hash(x: u64) -> u64 {
    let mut state = x;
    splitmix64(&mut state)
}

/// The blocks one below the other as one vector.
pub fn stack_offsets(blocks: &[&Array1<f64>]) -> Array1<f64> {
    blocks.iter().flat_map(|block| block.iter().copied()).collect()
}

/// Rows of an `n x p` matrix of `f64` to hold at once: about 8 MiB of them, at least 256 and at most
/// 65,536, and never more than `n`. Without columns a row has no size and one chunk holds all.
pub fn row_chunk_for_byte_budget(n: usize, p: usize) -> usize {
    if p == 0 {
        return n.max(1);
    }
    // The size is imported (#2704) and unmeasured, see its own doc. The bounds are deliberately not
    // shared: other row chunks have different ones for documented reasons.
    (gam_runtime::resource::LIBRARY_ROW_CHUNK_TARGET_BYTES / (p * 8))
        .clamp(256, 65_536)
        .min(n.max(1))
}

/// Whether every entry is finite.
#[inline]
pub fn array_is_finite<S, D>(values: &ArrayBase<S, D>) -> bool
where
    S: Data<Elem = f64>,
    D: Dimension,
{
    values.iter().all(|v| v.is_finite())
}

/// `max |x|`, zero for no values. A `NaN` among them is passed over.
#[inline]
pub fn inf_norm<I: IntoIterator<Item = f64>>(values: I) -> f64 {
    values.into_iter().fold(0.0_f64, |acc, x| acc.max(x.abs()))
}

/// Frobenius (entrywise Euclidean) norm `√Σ xᵢ²` of an array or view of any
/// dimension, with the squares accumulated by compensated summation.
pub fn frobenius_norm<'a, V, D>(values: V) -> f64
where
    V: ndarray::AsArray<'a, f64, D>,
    D: Dimension,
{
    let mut sum = gam_math::sparse_grid::CompensatedSum::default();
    for &value in values.into().iter() {
        sum.add(value * value);
    }
    sum.value().sqrt()
}

/// The largest magnitude of a matrix whose every entry is finite.
fn finite_max_abs(matrix: &Array2<f64>, what: &'static str) -> Result<f64, SolveRefusal> {
    let mut largest = 0.0_f64;
    for ((row, col), &value) in matrix.indexed_iter() {
        if !value.is_finite() {
            return Err(SolveRefusal::NonFinite { what, row, col, value });
        }
        largest = largest.max(value.abs());
    }
    Ok(largest)
}

/// Why an unperturbed symmetric solve could not be certified.
#[derive(Debug, thiserror::Error, PartialEq)]
#[error("{label}: {refusal}")]
pub struct CertifiedSymmetricSolveError {
    pub label: String,
    pub refusal: SolveRefusal,
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum SolveRefusal {
    #[error("{0}")]
    Shape(String),
    #[error("{what} entry ({row}, {col}) is non-finite: {value:?}")]
    NonFinite { what: &'static str, row: usize, col: usize, value: f64 },
    #[error(
        "matrix is not symmetric at ({row}, {col}): {lower:?} versus {upper:?} differ by more \
         than the {assembly:?} assembly band {band:.3e}"
    )]
    NotSymmetric {
        row: usize,
        col: usize,
        lower: f64,
        upper: f64,
        band: f64,
        assembly: SymmetricAssembly,
    },
    #[error(
        "diagonal entry {row} is {value:?}, but the matrix was declared a depth-{depth} \
         accumulation of PSD pieces, whose diagonal is a sum of non-negative terms"
    )]
    NegativePsdAccumulationDiagonal { row: usize, value: f64, depth: usize },
    #[error("unperturbed symmetric factorization failed: {0}")]
    Factorization(String),
    #[error("matrix is not strictly positive definite: {0}")]
    NotPositiveDefinite(String),
    #[error("the solve's backward error {found:.3e} exceeds the {allowed:.3e} its rounding explains")]
    BackwardErrorTooLarge { found: f64, allowed: f64 },
    #[error("the solve's derived backward-error band {allowed:?} is not a finite bound")]
    NoBackwardErrorBound { allowed: f64 },
}

impl SolveRefusal {
    fn of(self, label: &str) -> CertifiedSymmetricSolveError {
        CertifiedSymmetricSolveError { label: label.to_string(), refusal: self }
    }
}

/// Validate a non-empty finite square matrix and refuse any disagreement
/// between its triangles larger than the band its declared `assembly` can
/// produce ([`crate::roundoff::symmetric_assembly_band`], #4350). Returns its
/// exact max-entry norm.
///
/// The band is derived, per entry, from how the matrix was assembled, which
/// only the caller can see: exactly zero for a mirrored matrix, and
/// `2γ_d·√(A_ii·A_jj)/(1 − γ_d)` for a depth-`d` accumulation of PSD pieces.
/// A PSD accumulation cannot produce a negative diagonal entry — a sum of
/// non-negative floating-point terms is non-negative — so one is refused as a
/// contradiction of the declared provenance rather than scored against it.
pub fn validate_finite_symmetric_matrix(
    matrix: &Array2<f64>,
    assembly: SymmetricAssembly,
    label: &str,
) -> Result<f64, CertifiedSymmetricSolveError> {
    let (rows, cols) = matrix.dim();
    if rows == 0 || cols != rows {
        let shape = format!("a symmetric matrix is non-empty and square, not {rows}x{cols}");
        return Err(SolveRefusal::Shape(shape).of(label));
    }
    let max_abs = finite_max_abs(matrix, "matrix").map_err(|refusal| refusal.of(label))?;
    if let SymmetricAssembly::PsdAccumulation { depth } = assembly
        && let Some((row, &value)) = matrix.diag().iter().enumerate().find(|(_, value)| **value < 0.0)
    {
        return Err(SolveRefusal::NegativePsdAccumulationDiagonal { row, value, depth }.of(label));
    }
    for row in 0..rows {
        for col in 0..row {
            let (lower, upper) = (matrix[[row, col]], matrix[[col, row]]);
            let band = symmetric_assembly_band(assembly, matrix[[row, row]], matrix[[col, col]]);
            if (lower - upper).abs() > band {
                let refusal = SolveRefusal::NotSymmetric { row, col, lower, upper, band, assembly };
                return Err(refusal.of(label));
            }
        }
    }
    Ok(max_abs)
}

/// The backward error `‖R‖ / (n·‖A‖·‖X‖ + ‖B‖)` of a solve with residual `R = A·X − B`, in the
/// max-entry norm.
///
/// The denominator is the forward-error scale of a length-`n` dot product, so the ratio does not
/// change with the units of either side. It is taken in logarithms, because `‖A‖·‖X‖` can overflow
/// where every entry and the computed solution are representable.
fn max_norm_backward_error(
    dimension: usize,
    matrix: f64,
    solution: f64,
    rhs: f64,
    residual: f64,
) -> f64 {
    if residual == 0.0 {
        return 0.0;
    }
    let product_log = (dimension as f64).ln() + matrix.ln() + solution.ln();
    let rhs_log = rhs.ln();
    let largest = product_log.max(rhs_log);
    if largest == f64::NEG_INFINITY {
        return f64::INFINITY;
    }
    let denominator_log =
        largest + ((product_log - largest).exp() + (rhs_log - largest).exp()).ln();
    (residual.ln() - denominator_log).exp()
}

/// The η share of solving the symmetric matrix a factorization READ instead of
/// the stored `matrix` the residual is formed with (#4038).
///
/// A dense symmetric factorization reads one triangle, so it solves the exact
/// symmetric `A_L` mirrored from it, while the certificate forms `A·X̂ − B` with
/// the stored `A`. `A·x̂ − b = (A_L·x̂ − b) + (A − A_L)·x̂`, and each row of the
/// second term is at most `n·δ·‖x̂‖_max` for the largest mirrored-pair defect
/// `δ = max |a_ij − a_ji|`, i.e. `δ/‖A‖_max` against the certificate's
/// denominator. `A_L`'s entries are entries of `A`, so every band stated at
/// `‖A‖_max` also holds for `A_L`. The measured defect is inflated for its
/// subtraction and the division.
pub fn symmetric_part_defect_band(matrix: &Array2<f64>, matrix_max_abs: f64) -> f64 {
    let mut defect = 0.0_f64;
    for row in 0..matrix.nrows() {
        for col in 0..row {
            defect = defect.max((matrix[[row, col]] - matrix[[col, row]]).abs());
        }
    }
    if defect == 0.0 {
        return 0.0;
    }
    if !(matrix_max_abs > 0.0) {
        return f64::INFINITY;
    }
    gam_math::roundoff::inflated(defect / matrix_max_abs, 1)
}

/// Certify a solve performed by an exact dense or sparse factorization from
/// its residual `A X - B` and the exact matrix max-entry norm.
///
/// `allowed_backward_error` is the band of the algorithm that produced `X`:
/// an upper bound on the η it can reach in binary64, derived from that
/// algorithm's backward-error analysis and measured on its own factor (the
/// `*_backward_band` functions of [`crate::roundoff`]). The certificate is
/// therefore a proof that the residual is rounding and not a failed solve; a
/// band that is not finite proves nothing and is refused (#4038).
///
/// This is the shared certification boundary for operator-backed systems that
/// cannot materialize `A` merely to call [`certified_symmetric_solve`].  It does
/// not establish symmetry or positive-definiteness; callers must obtain those
/// from their exact matrix representation and strict factorization.
pub fn certify_linear_system_residual(
    dimension: usize,
    matrix_max_abs: f64,
    rhs: &Array2<f64>,
    solution: &Array2<f64>,
    residual: &Array2<f64>,
    allowed_backward_error: f64,
    label: &str,
) -> Result<(), CertifiedSymmetricSolveError> {
    let allowed = allowed_backward_error;
    if dimension == 0
        || !(matrix_max_abs.is_finite() && matrix_max_abs >= 0.0)
        || rhs.nrows() != dimension
        || solution.dim() != rhs.dim()
        || residual.dim() != rhs.dim()
    {
        let shape = format!(
            "no system of {dimension} rows with largest entry {matrix_max_abs:?} has right-hand \
             side {:?}, solution {:?} and residual {:?}",
            rhs.dim(),
            solution.dim(),
            residual.dim()
        );
        return Err(SolveRefusal::Shape(shape).of(label));
    }
    let max_abs = |matrix, what| finite_max_abs(matrix, what).map_err(|refusal| refusal.of(label));
    let rhs_max_abs = max_abs(rhs, "right-hand side")?;
    let solution_max_abs = max_abs(solution, "solution")?;
    let residual_max_abs = max_abs(residual, "residual")?;
    if !(allowed.is_finite() && allowed >= 0.0) {
        return Err(SolveRefusal::NoBackwardErrorBound { allowed }.of(label));
    }
    let found = max_norm_backward_error(
        dimension,
        matrix_max_abs,
        solution_max_abs,
        rhs_max_abs,
        residual_max_abs,
    );
    if !(found <= allowed) {
        return Err(SolveRefusal::BackwardErrorTooLarge { found, allowed }.of(label));
    }
    Ok(())
}

/// A symmetric matrix that passed [`validate_finite_symmetric_matrix`], with the band of the
/// solves against it.
struct CertifiedSystem<'a> {
    matrix: &'a Array2<f64>,
    max_abs: f64,
    solve_band: f64,
    label: String,
}

impl CertifiedSystem<'_> {
    /// `solve(rhs)`, certified by its residual against the unperturbed matrix.
    fn solution(
        &self,
        rhs: &Array2<f64>,
        solve: impl FnOnce(&Array2<f64>) -> Array2<f64>,
    ) -> Result<Array2<f64>, CertifiedSymmetricSolveError> {
        let dimension = self.matrix.nrows();
        if rhs.nrows() != dimension {
            let shape = format!("right-hand side has {} rows, the matrix {dimension}", rhs.nrows());
            return Err(SolveRefusal::Shape(shape).of(&self.label));
        }
        let solution = solve(rhs);
        let residual = fast_ab(self.matrix, &solution) - rhs;
        let (max_abs, band) = (self.max_abs, self.solve_band);
        certify_linear_system_residual(
            dimension, max_abs, rhs, &solution, &residual, band, &self.label,
        )?;
        Ok(solution)
    }
}

/// Solve `matrix * x = rhs` without adding a ridge, dropping a rank, or
/// changing the supplied estimand.  Singular and numerically unrepresentable
/// systems are errors; success carries an a posteriori backward-error proof.
/// `assembly` declares how `matrix` was built, which fixes the symmetry band
/// [`validate_finite_symmetric_matrix`] enforces.
pub fn certified_symmetric_solve(
    matrix: &Array2<f64>,
    assembly: SymmetricAssembly,
    rhs: &Array1<f64>,
    label: &str,
) -> Result<Array1<f64>, CertifiedSymmetricSolveError> {
    let max_abs = validate_finite_symmetric_matrix(matrix, assembly, label)?;
    let factor = factorize_signed_symmetric(matrix)
        .map_err(|error| SolveRefusal::Factorization(error.to_string()).of(label))?;
    let solve_band =
        factor.solve_backward_band(max_abs) + symmetric_part_defect_band(matrix, max_abs);
    let system = CertifiedSystem { matrix, max_abs, solve_band, label: label.to_string() };
    let rhs = rhs.view().insert_axis(Axis(1)).to_owned();
    let solution = system.solution(&rhs, |rhs| {
        let mut solution = rhs.clone();
        factor.solve_in_place(array2_to_matmut(&mut solution));
        solution
    })?;
    Ok(solution.column(0).to_owned())
}

/// Strict, unjittered Cholesky factor coupled to the exact matrix it
/// factorized, so every subsequent solve can be certified against that same
/// unperturbed matrix.
pub struct CertifiedSpdFactor<'a> {
    system: CertifiedSystem<'a>,
    factor: FaerCholeskyFactor,
}

/// Strictly factor a finite symmetric positive-definite matrix without
/// diagonal jitter, spectral repair, or an indefinite LDLT/LBLT route.
/// `assembly` declares how `matrix` was built, which fixes the symmetry band
/// [`validate_finite_symmetric_matrix`] enforces.
pub fn certified_spd_factorize<'a>(
    matrix: &'a Array2<f64>,
    assembly: SymmetricAssembly,
    label: &str,
) -> Result<CertifiedSpdFactor<'a>, CertifiedSymmetricSolveError> {
    let max_abs = validate_finite_symmetric_matrix(matrix, assembly, label)?;
    let factor = matrix
        .cholesky(Side::Lower)
        .map_err(|error| SolveRefusal::NotPositiveDefinite(error.to_string()).of(label))?;
    let solve_band = crate::roundoff::cholesky_solve_backward_band(matrix.nrows())
        + symmetric_part_defect_band(matrix, max_abs);
    let system = CertifiedSystem { matrix, max_abs, solve_band, label: label.to_string() };
    Ok(CertifiedSpdFactor { system, factor })
}

impl CertifiedSpdFactor<'_> {
    /// `A⁻¹·b`, certified against `A`.
    pub fn solve(&self, rhs: &Array1<f64>) -> Result<Array1<f64>, CertifiedSymmetricSolveError> {
        let rhs = rhs.view().insert_axis(Axis(1)).to_owned();
        Ok(self.solve_matrix(&rhs)?.column(0).to_owned())
    }

    /// `A⁻¹·B`, certified against `A`.
    pub fn solve_matrix(
        &self,
        rhs: &Array2<f64>,
    ) -> Result<Array2<f64>, CertifiedSymmetricSolveError> {
        self.system.solution(rhs, |rhs| self.factor.solve_mat(rhs))
    }

    /// `A⁻¹`, certified by `A·A⁻¹ = I`.
    pub fn inverse(&self) -> Result<Array2<f64>, CertifiedSymmetricSolveError> {
        // The band bounds the solve the factor performed, so the certificate
        // reads those columns as solved.
        let mut inverse = self.solve_matrix(&Array2::eye(self.system.matrix.nrows()))?;
        // Independent identity columns differ by solve-roundoff bits; project
        // them onto the analytic symmetry. The projection `X ↦ (X + Xᵀ)/2` fixes
        // the symmetric `A⁻¹`, so the projected error `(E + Eᵀ)/2` of
        // `E = X̂ − A⁻¹` is no larger than `E` entrywise-max or in Frobenius
        // norm: the returned inverse is at least as accurate as the certified
        // columns. Their residual is NOT a bound on the projection's (`A·Eᵀ`
        // carries `κ(A)`), which is why the certificate is taken first.
        symmetrize_in_place(&mut inverse);
        Ok(inverse)
    }

    /// `Z = L⁻ᵀ` of the factor `A = L·Lᵀ`, so that `Z·Zᵀ = A⁻¹`.
    pub fn inverse_root(&self) -> Array2<f64> {
        crate::faer_ndarray::inverse_of_upper(&self.factor.lower_triangular().reversed_axes())
    }
}

/// Invert a symmetric positive-definite matrix without an additive
/// perturbation or spectral truncation.
///
/// Strict, unjittered Cholesky is the positive-definiteness certificate.  The
/// inverse is then accepted only when `A * A^-1 = I` also satisfies the
/// scale-aware backward-error certificate.  In particular, this routine never
/// routes through the repaired eigendecomposition API or an LDLT/LBLT
/// factorization that could bless an indefinite covariance.
pub fn certified_spd_inverse(
    matrix: &Array2<f64>,
    assembly: SymmetricAssembly,
    label: &str,
) -> Result<Array2<f64>, CertifiedSymmetricSolveError> {
    certified_spd_factorize(matrix, assembly, label)?.inverse()
}

/// What is wrong when the rows of a response, its weights, its design and its offset differ.
pub fn row_mismatch_message(
    y_len: usize,
    w_len: usize,
    x_rows: usize,
    offset_len: usize,
) -> Option<String> {
    let rows = [y_len, w_len, x_rows, offset_len];
    rows.iter().any(|&count| count != y_len).then(|| {
        format!("Row mismatch: y={y_len}, w={w_len}, X.rows={x_rows}, offset={offset_len}")
    })
}

/// `λ_max / λ_min` of a matrix the caller knows to be positive definite, with no floor under
/// `λ_min`: a nearly singular matrix has a huge ratio, which is what callers ask for. `NaN` when
/// the spectrum is unavailable. [`symmetric_extremes`] serves a matrix of unknown signs.
pub fn symmetric_spectrum_condition_number(matrix: &Array2<f64>) -> f64 {
    symmetric_extremes(matrix).map_or(f64::NAN, |(min, max)| max / min)
}

/// `(λ_min, λ_max)` of a symmetric matrix, or `None` when it is empty or its eigensolve fails.
pub fn symmetric_extremes(matrix: &Array2<f64>) -> Option<(f64, f64)> {
    let (ascending, _) = matrix.eigh(Side::Lower).ok()?;
    Some((*ascending.first()?, *ascending.last()?))
}

/// The fraction of a step at which a constraint's `slack` reaches zero, when that comes before
/// `current_step_limit`.
pub fn boundary_hit_step_fraction(
    slack: f64,
    directional_slack_change: f64,
    current_step_limit: f64,
) -> Option<f64> {
    let inputs = [slack, directional_slack_change, current_step_limit];
    if inputs.iter().any(|value| !value.is_finite()) || current_step_limit <= 0.0 {
        return None;
    }
    // The multiplier is a stated policy value rather than a derived one: the Wilkinson band for
    // `directional_slack_change` needs the length of the accumulation that produced it (see
    // `crate::roundoff`), and this signature carries three scalars with no term count among them.
    let scale = inputs.iter().fold(1.0_f64, |scale, value| scale.max(value.abs()));
    if directional_slack_change >= -64.0 * f64::EPSILON * scale {
        return None;
    }
    let step = (slack / -directional_slack_change).max(0.0);
    (step < current_step_limit).then_some(step)
}

/// The weighted ridge fit of several Gaussian responses on one design: `β` solves
/// `(XᵀWX + λ·penalty)·β = XᵀWY` for the row weights `W`, and the second matrix is `X·β`. Rows and
/// penalty that leave a coefficient undetermined are refused.
pub fn gaussian_weighted_ridge(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    ridge_lambda: f64,
) -> Result<(Array2<f64>, Array2<f64>), String> {
    let (n, p) = x.dim();
    if n == 0 || p == 0 || y.ncols() == 0 {
        return Err(format!("X is {n}x{p} and Y has {} columns, but none may be empty", y.ncols()));
    }
    if y.nrows() != n || weights.len() != n || penalty.dim() != (p, p) {
        return Err(format!(
            "X is {n}x{p}, but Y has {} rows, the weights {} entries and the penalty shape {:?}",
            y.nrows(),
            weights.len(),
            penalty.dim()
        ));
    }
    if !(ridge_lambda.is_finite() && ridge_lambda >= 0.0) {
        return Err(format!("ridge_lambda must be finite and non-negative; got {ridge_lambda}"));
    }
    if ![x, y, penalty].iter().all(array_is_finite) || !array_is_finite(&weights) {
        return Err("weighted ridge inputs must be finite".to_string());
    }
    if weights.iter().any(|&weight| weight < 0.0) {
        return Err("weights must be non-negative likelihood row weights".to_string());
    }

    let weights = weights.insert_axis(Axis(1));
    let mut system = x.t().dot(&(x.to_owned() * weights));
    if ridge_lambda > 0.0 {
        system += &(penalty.to_owned() * ridge_lambda);
    }
    let factor = system.cholesky(Side::Lower).map_err(|error| {
        format!("the weighted rows and the penalty do not determine every coefficient: {error}")
    })?;
    let mut coefficients = x.t().dot(&(y.to_owned() * weights));
    factor.solve_mat_in_place(&mut coefficients);
    if !array_is_finite(&coefficients) {
        return Err("weighted ridge solve produced non-finite coefficients".to_string());
    }
    let fitted = x.dot(&coefficients);
    Ok((coefficients, fitted))
}

/// [`gaussian_weighted_ridge`] of every problem along the first axis of `x`, `y` and `weights`, in
/// parallel. `row_counts` gives how many rows each problem has; the rows after them are padding,
/// which is not read and whose fitted values are zero.
pub fn gaussian_weighted_ridge_batch(
    x: ArrayView3<'_, f64>,
    y: ArrayView3<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: ArrayView2<'_, f64>,
    ridge_lambda: f64,
    row_counts: Option<ArrayView1<'_, usize>>,
) -> Result<(Array3<f64>, Array3<f64>), String> {
    use rayon::iter::{IntoParallelIterator, ParallelIterator};

    let (batch, rows, p) = x.dim();
    let (y_batch, y_rows, responses) = y.dim();
    if (y_batch, y_rows) != (batch, rows) || weights.dim() != (batch, rows) {
        return Err(format!(
            "X holds {batch} problems of {rows} rows, but Y has shape {:?} and the weights {:?}",
            y.dim(),
            weights.dim()
        ));
    }
    let row_counts = row_counts.map_or_else(|| vec![rows; batch], |counts| counts.to_vec());
    if row_counts.len() != batch || row_counts.iter().any(|&count| count > rows) {
        return Err(format!(
            "row_counts must give each of the {batch} problems at most {rows} rows, got {row_counts:?}"
        ));
    }
    let fits: Vec<(Array2<f64>, Array2<f64>)> = (0..batch)
        .into_par_iter()
        .map(|problem| {
            let count = row_counts[problem];
            if count == 0 {
                return Ok((Array2::zeros((p, responses)), Array2::zeros((0, responses))));
            }
            gaussian_weighted_ridge(
                x.slice(s![problem, ..count, ..]),
                y.slice(s![problem, ..count, ..]),
                penalty,
                weights.slice(s![problem, ..count]),
                ridge_lambda,
            )
            .map_err(|error| format!("ridge problem {problem} of {batch}: {error}"))
        })
        .collect::<Result<_, String>>()?;

    let mut coefficients = Array3::<f64>::zeros((batch, p, responses));
    let mut fitted = Array3::<f64>::zeros((batch, rows, responses));
    for (problem, (fit_coefficients, fit_fitted)) in fits.iter().enumerate() {
        coefficients.slice_mut(s![problem, .., ..]).assign(fit_coefficients);
        fitted.slice_mut(s![problem, ..row_counts[problem], ..]).assign(fit_fitted);
    }
    Ok((coefficients, fitted))
}

/// The rank and the rank-truncated pseudoinverse of a finite symmetric PSD matrix, from one
/// strict, unjittered eigendecomposition.
///
/// Eigenvalues `lambda > relative_cutoff * lambda_max` define the certified
/// range. Values at or below that explicit cutoff define the discarded null
/// space. A negative eigenvalue is admitted only when it is unresolved from
/// zero: within the decomposition's own rounding band
/// ([`crate::roundoff::symmetric_spectrum_rounding_band`]) or within the
/// caller's declared null-space cutoff, whose sign carries no information by the
/// same resolution that discards it. Material indefiniteness beyond both is an
/// error. No absolute floor, repaired eigendecomposition, or fallback rank is
/// hidden here.
/// `assembly` declares how `penalty` was built, which fixes the symmetry band
/// [`validate_finite_symmetric_matrix`] enforces before the decomposition.
pub fn rank_certified_psd_pseudoinverse(
    penalty: &Array2<f64>,
    assembly: SymmetricAssembly,
    relative_cutoff: f64,
) -> Result<(usize, Array2<f64>), LinalgError> {
    if !(0.0..1.0).contains(&relative_cutoff) {
        return Err(LinalgError::InvalidInput(format!(
            "PSD pseudoinverse relative cutoff must be in [0, 1), got {relative_cutoff:?}"
        )));
    }
    let (values, vectors) = strict_symmetric_eigh(penalty, assembly, Side::Lower)
        .map_err(|error| LinalgError::InvalidInput(error.to_string()))?;
    let cutoff = relative_cutoff * values.iter().copied().fold(0.0_f64, f64::max);
    let spectrum = values.as_slice().expect("eigenvalues are contiguous");
    let band = symmetric_spectrum_rounding_band(spectrum).max(cutoff);
    if let Some(value) = values.iter().find(|value| **value < -band) {
        return Err(LinalgError::InvalidInput(format!(
            "PSD pseudoinverse input is indefinite: eigenvalue {value:.3e} < -{band:.3e}"
        )));
    }
    let kept: Vec<usize> = (0..values.len()).filter(|&index| values[index] > cutoff).collect();
    let range = vectors.select(Axis(1), &kept);
    let mut scaled = range.clone();
    for (mut column, &index) in scaled.columns_mut().into_iter().zip(&kept) {
        column *= 1.0 / values[index];
    }
    let mut pseudoinverse = fast_abt(&scaled, &range);
    symmetrize_in_place(&mut pseudoinverse);
    if !array_is_finite(&pseudoinverse) {
        return Err(LinalgError::InvalidInput(
            "PSD pseudoinverse is not representable at the declared rank cutoff".to_string(),
        ));
    }
    Ok((kept.len(), pseudoinverse))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::roundoff::cholesky_solve_backward_band;
    use ndarray::array;

    const MIRRORED: SymmetricAssembly = SymmetricAssembly::Mirrored;

    fn depth(depth: usize) -> SymmetricAssembly {
        SymmetricAssembly::PsdAccumulation { depth }
    }

    /// The first outputs of Vigna's reference program from state 0. Seeds all over the crates
    /// come from this stream.
    #[test]
    fn splitmix64_matches_its_reference_sequence() {
        let mut state = 0u64;
        for expected in [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F] {
            assert_eq!(splitmix64_hash(state), expected);
            assert_eq!(splitmix64(&mut state), expected);
        }
    }

    /// The two triangles may differ by the rounding of the block's own accumulation and by nothing
    /// else, in every unit.
    #[test]
    fn the_symmetry_band_follows_the_assembly_and_the_block() {
        // Both blocks carry the off-diagonal pair of one fit, which cancelled to 2e-11 and differs
        // by 8.5e-15: rounding beside diagonals of order 100, asymmetry beside diagonals of its own
        // size. A band at the global norm accepts both, one at the entry refuses both.
        let (lower, upper) = (2.062188620938984e-11, 2.0613368342631325e-11);
        let accumulated = array![[9.484713e1, upper], [lower, 1.253071e2]];
        let cancelled = array![[2.0e-11, upper], [lower, 3.0e-11]];
        // 8u is inside 2γ_4/(1 − γ_4) and outside 2γ_3/(1 − γ_3).
        let eight_units = array![[1.0, 0.5], [0.5 + 4.0 * f64::EPSILON, 1.0]];
        let hollow = array![[0.0, 2.0], [2.0, 0.0]];
        let hollow_off_by_one = array![[0.0, 2.0_f64.next_up()], [2.0, 0.0]];
        let indefinite = array![[-1.0, 0.0], [0.0, 1.0]];
        for exponent in [-200, 0, 200] {
            let unit = 2.0_f64.powi(exponent);
            for (matrix, assembly, symmetric) in [
                (&accumulated, depth(64), true),
                (&cancelled, depth(64), false),
                (&eight_units, depth(4), true),
                (&eight_units, depth(3), false),
                (&hollow, MIRRORED, true),
                (&hollow_off_by_one, MIRRORED, false),
                (&indefinite, MIRRORED, true),
            ] {
                match validate_finite_symmetric_matrix(&(matrix * unit), assembly, "block") {
                    Ok(_) => assert!(symmetric, "{matrix} passed as {assembly:?} at 2^{exponent}"),
                    Err(error) => {
                        assert!(!symmetric, "{error} at 2^{exponent}");
                        assert!(matches!(
                            error.refusal,
                            SolveRefusal::NotSymmetric { row: 1, col: 0, .. }
                        ));
                    }
                }
            }
        }
        // A sum of PSD pieces has no negative diagonal entry.
        let refused = validate_finite_symmetric_matrix(&indefinite, depth(64), "sum").unwrap_err();
        assert!(matches!(
            refused.refusal,
            SolveRefusal::NegativePsdAccumulationDiagonal { row: 0, .. }
        ));
        let not_finite = array![[1.0, f64::NAN], [f64::NAN, 1.0]];
        let refused = validate_finite_symmetric_matrix(&not_finite, MIRRORED, "nan").unwrap_err();
        assert!(matches!(refused.refusal, SolveRefusal::NonFinite { row: 0, col: 1, .. }));
        assert!(validate_finite_symmetric_matrix(&Array2::zeros((2, 3)), MIRRORED, "wide").is_err());
    }

    /// An ill-conditioned matrix solves at the band of its factorization, without a ridge, in every
    /// unit; a matrix that is not definite has no inverse.
    #[test]
    fn a_definite_matrix_is_solved_as_it_stands() {
        // κ₂ ≈ 1.5e10: the residual of a stable solve is small whatever κ is (#4038).
        let hilbert = Array2::from_shape_fn((8, 8), |(i, j)| 1.0 / (i + j + 1) as f64);
        for exponent in [-500, 0, 500] {
            let matrix = &hilbert * 2.0_f64.powi(exponent);
            let factor = certified_spd_factorize(&matrix, MIRRORED, "Hilbert").expect("definite");
            assert_eq!(factor.system.solve_band, cholesky_solve_backward_band(8));
            let inverse = factor.inverse().expect("certified");
            assert_eq!(inverse, inverse.t());
            // The inverse of the Hilbert matrix has integer entries; its first is 8² = 64.
            assert!((inverse[[0, 0]] * 2.0_f64.powi(exponent) - 64.0).abs() < 1e-2);
            let root = factor.inverse_root();
            assert!((root.dot(&root.t())[[0, 0]] / inverse[[0, 0]] - 1.0).abs() < 1e-3);
        }
        // A ridge of 2^-92 would move this entry: √2^-40 is exact.
        let tiny = array![[8.0, 0.0], [0.0, 2.0_f64.powi(-40)]];
        let inverse = certified_spd_inverse(&tiny, MIRRORED, "tiny").expect("definite");
        assert_eq!(inverse[[1, 1]], 2.0_f64.powi(40));
        assert_eq!(inverse[[0, 1]], 0.0);
        for refused in [array![[1.0, 2.0], [2.0, 1.0]], array![[1.0, 1.0], [1.0, 1.0]]] {
            let error = certified_spd_inverse(&refused, MIRRORED, "not definite").unwrap_err();
            assert!(matches!(error.refusal, SolveRefusal::NotPositiveDefinite(_)), "{error}");
        }
    }

    /// An indefinite system that needs 2×2 pivots certifies at the band of its own factor's growth.
    #[test]
    fn an_indefinite_system_is_solved_as_it_stands() {
        let hollow = array![[0.0, 2.0], [2.0, 0.0]];
        let solved = certified_symmetric_solve(&hollow, MIRRORED, &array![4.0, 6.0], "hollow");
        assert_eq!(solved.expect("nonsingular"), array![3.0, 2.0]);

        let matrix = Array2::from_shape_fn((12, 12), |(i, j)| match i == j {
            true if i % 2 == 0 => 1.0e-3,
            true => -2.0e-3,
            false => ((i * 7 + j * 7) % 11) as f64 / 11.0 - 0.5,
        });
        let rhs = Array1::from_shape_fn(12, |i| (i as f64 + 1.0).sin());
        let solved = certified_symmetric_solve(&matrix, MIRRORED, &rhs, "growth").expect("solved");
        assert!(inf_norm(matrix.dot(&solved) - &rhs) < 1e-9);
        assert!(certified_symmetric_solve(&matrix, MIRRORED, &array![1.0], "short").is_err());
    }

    /// Rounding passes, a wrong solution does not, and a band that is no bound passes nothing.
    #[test]
    fn a_residual_is_judged_by_the_band_of_its_solve() {
        let matrix = array![[4.0, 1.0], [1.0, 3.0]];
        let exact = array![[1.0], [2.0]];
        let rhs = matrix.dot(&exact);
        let judge = |solution: &Array2<f64>, band: f64| {
            let residual = matrix.dot(solution) - &rhs;
            certify_linear_system_residual(2, 4.0, &rhs, solution, &residual, band, "judged")
        };
        let band = cholesky_solve_backward_band(2);
        judge(&exact, band).expect("an exact solution");
        let error = judge(&(&exact * (1.0 + 1e-12)), band).unwrap_err();
        assert!(matches!(error.refusal, SolveRefusal::BackwardErrorTooLarge { .. }), "{error}");
        for band in [f64::INFINITY, f64::NAN, -1.0] {
            let error = judge(&exact, band).unwrap_err();
            assert!(matches!(error.refusal, SolveRefusal::NoBackwardErrorBound { .. }), "{error}");
        }
    }

    /// The declared cutoff discards `±1e-12` alike; without one only rounding is unresolved.
    #[test]
    fn a_pseudoinverse_refuses_what_its_cutoff_does_not_discard() {
        let nearly = array![[1.0, 0.0], [0.0, -1.0e-12]];
        let (rank, inverse) =
            rank_certified_psd_pseudoinverse(&nearly, MIRRORED, 1.0e-10).expect("one direction");
        assert_eq!(rank, 1);
        assert!(inf_norm(inverse - array![[1.0, 0.0], [0.0, 0.0]]) <= 4.0 * f64::EPSILON);
        assert!(rank_certified_psd_pseudoinverse(&nearly, MIRRORED, 0.0).is_err());
        let indefinite = array![[1.0, 0.0], [0.0, -1.0e-4]];
        assert!(rank_certified_psd_pseudoinverse(&indefinite, MIRRORED, 1.0e-10).is_err());
    }

    #[test]
    fn a_step_stops_at_the_constraint_it_meets_first() {
        assert_eq!(boundary_hit_step_fraction(0.25, -0.5, 1.0), Some(0.5));
        assert_eq!(boundary_hit_step_fraction(0.25, -0.5, 0.5), None);
        assert_eq!(boundary_hit_step_fraction(1.0, -1e-16, 1.0), None);
        assert_eq!(boundary_hit_step_fraction(1.0, f64::NEG_INFINITY, 1.0), None);
    }
}
