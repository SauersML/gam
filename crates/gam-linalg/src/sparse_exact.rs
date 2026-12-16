use crate::LinalgError;
use faer::Side;
use faer::sparse::{SparseColMat, SymbolicSparseColMat, Triplet};
use ndarray::{Array1, Array2, ArrayBase, ArrayView2, Data, Ix1, Ix2};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

macro_rules! bail_invalid_linalg {
    ($($arg:tt)*) => {
        return Err(LinalgError::InvalidInput(format!($($arg)*)))
    };
}

#[derive(Clone)]
pub struct SparseExactFactor {
    simplicial: Arc<SimplicialFactor>,
    n: usize,
    logdet: f64,
}

impl crate::matrix::FactorizedSystem for SparseExactFactor {
    fn solve(&self, rhs: &Array1<f64>) -> Result<Array1<f64>, String> {
        solve_sparse_spd(self, rhs).map_err(|e| e.to_string())
    }

    fn solvemulti(&self, rhs: &Array2<f64>) -> Result<Array2<f64>, String> {
        solve_sparse_spdmulti(self, rhs).map_err(|e| e.to_string())
    }

    fn logdet(&self) -> f64 {
        self.logdet
    }
}

impl SparseExactFactor {
    /// Stored nonzeros of the Cholesky factor `L`, which fixes the cost of
    /// one triangular solve pair (`≈ 4·nnz(L)` flops).
    pub fn factor_nnz(&self) -> usize {
        self.simplicial.l_values.len()
    }

    /// The most stored entries in any one row of `L`. The recurrence for
    /// `L_ij` (`j ≤ i`) sums `L_ik·L_jk` over `k < j`, and a product is nonzero
    /// only where row `j` of `L` stores `k`, so no inner product the numeric
    /// factorization forms has more terms than this. It is the length the
    /// factor's componentwise backward error is charged at.
    pub fn factor_max_row_nnz(&self) -> usize {
        let mut counts = vec![0usize; self.n];
        for &row in &self.simplicial.l_row_idx {
            counts[row] += 1;
        }
        counts.into_iter().max().unwrap_or(0)
    }

    /// Multiply-adds of the Takahashi recurrence on this factor: every pair of
    /// off-diagonal rows in a column of `L` costs one, so this is
    /// `Σ_j c_j²` over the off-diagonal counts `c_j`, the same order as the
    /// numeric factorization itself.
    pub fn selected_inverse_flops(&self) -> usize {
        self.simplicial
            .l_col_ptr
            .windows(2)
            .map(|w| {
                let off_diagonal = w[1] - w[0] - 1;
                off_diagonal * off_diagonal
            })
            .sum()
    }

    /// `H⁻¹` on the filled pattern of this factor (see [`TakahashiInverse`]).
    pub fn selected_inverse(&self) -> Result<TakahashiInverse, LinalgError> {
        TakahashiInverse::compute(&self.simplicial)
    }
}

/// The upper triangle of a dense symmetric matrix in CSC. Only exact zeros are left
/// out: a small entry still belongs to the matrix, and a `NaN` has to reach the
/// factorization's finiteness check.
pub fn dense_to_sparse_symmetric_upper(matrix: &Array2<f64>) -> SparseColMat<usize, f64> {
    let p = matrix.ncols();
    let (mut col_ptr, mut row_idx, mut values) = (vec![0], Vec::new(), Vec::new());
    for (col, entries) in matrix.rows().into_iter().enumerate() {
        for (row, &value) in entries.iter().take(col + 1).enumerate() {
            if value != 0.0 {
                row_idx.push(row);
                values.push(value);
            }
        }
        col_ptr.push(row_idx.len());
    }
    SparseColMat::new(SymbolicSparseColMat::new_checked(p, p, col_ptr, None, row_idx), values)
}

/// `A + B` for symmetric matrices stored as sorted upper triangles. The sum stores
/// every diagonal entry, zero or not, as the last one of its column.
pub fn add_symmetric_upper(
    a: &SparseColMat<usize, f64>,
    b: &SparseColMat<usize, f64>,
) -> SparseColMat<usize, f64> {
    let p = a.ncols();
    assert_eq!(p, b.ncols(), "symmetric matrices of different size");
    let stored = a.val().len().max(b.val().len()) + p;
    let mut col_ptr = Vec::with_capacity(p + 1);
    let (mut row_idx, mut values) = (Vec::with_capacity(stored), Vec::with_capacity(stored));
    col_ptr.push(0);
    for col in 0..p {
        let mut terms = [a, b].map(|matrix| {
            let entries = matrix.symbolic().col_range(col);
            let rows = &matrix.symbolic().row_idx()[entries.clone()];
            rows.iter().zip(&matrix.val()[entries]).peekable()
        });
        loop {
            let row = terms
                .iter_mut()
                .filter_map(|entries| entries.peek().map(|&(&row, _)| row))
                .fold(col, usize::min);
            let mut sum = 0.0;
            for entries in &mut terms {
                if let Some((_, &value)) = entries.next_if(|&(&next, _)| next == row) {
                    sum += value;
                }
            }
            row_idx.push(row);
            values.push(sum);
            if row == col {
                break;
            }
        }
        col_ptr.push(row_idx.len());
    }
    SparseColMat::new(SymbolicSparseColMat::new_checked(p, p, col_ptr, None, row_idx), values)
}

pub fn sparse_symmetric_upper_matvec_public<S: Data<Elem = f64>>(
    matrix: &SparseColMat<usize, f64>,
    vector: &ArrayBase<S, Ix1>,
) -> Array1<f64> {
    let mut out = Array1::<f64>::zeros(matrix.nrows());
    let (symbolic, values) = matrix.parts();
    let col_ptr = symbolic.col_ptr();
    let row_idx = symbolic.row_idx();
    for col in 0..matrix.ncols() {
        let x_col = vector[col];
        for idx in col_ptr[col]..col_ptr[col + 1] {
            let row = row_idx[idx];
            let value = values[idx];
            out[row] += value * x_col;
            if row != col {
                out[col] += value * vector[row];
            }
        }
    }
    out
}

pub fn factorize_sparse_spd(
    h: &SparseColMat<usize, f64>,
) -> Result<SparseExactFactor, LinalgError> {
    // Canonicalize to symmetric-upper storage before factorization.
    //
    // Math contract:
    // - If callers pass upper-only storage, values are preserved.
    // - If callers pass full symmetric storage, paired (i,j)/(j,i) entries are averaged.
    // - If callers pass lower-only storage, it is mirrored into upper.
    //
    // This prevents off-diagonal double counting in paths that interpret input as
    // symmetric-upper and makes the sparse factor path robust to caller encoding.
    let t_start = std::time::Instant::now();
    let n_input = h.ncols();
    let h_upper = canonicalize_sparse_symmetric_upper(h)?;
    // One explicit simplicial LLᵀ factor serves every solve, the log
    // determinant and the callers that must reconstruct H in a changed basis
    // (active-constraint tangent projection). Its numeric factorization and
    // triangular solves take no parallelism degree, so their words do not
    // depend on the pool width (#2627).
    let simplicial = factorize_simplicial_canonical_upper(&h_upper)?;
    let logdet = simplicial.logdet;
    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    if elapsed_ms > 100.0 {
        log::debug!(
            "[sparse-chol] factorize_sparse_spd | n={} | {:.1}ms",
            n_input,
            elapsed_ms
        );
    }
    Ok(SparseExactFactor {
        simplicial: Arc::new(simplicial),
        n: h_upper.ncols(),
        logdet,
    })
}

/// SPD factorization of symmetric CSC storage in any triangle convention,
/// certified pivot by pivot.
///
/// The input is canonicalized exactly as [`factorize_sparse_spd`] does, and the
/// canonical upper triangle then goes through [`factorize_sparse_spd_strict`],
/// so every Cholesky pivot must clear its own derived roundoff band. This is
/// the sparse arm of `SymmetricMatrix::factorize`, whose dense arm applies the
/// same certificate (gam#3696).
pub fn factorize_sparse_spd_certified(
    h: &SparseColMat<usize, f64>,
) -> Result<SparseExactFactor, LinalgError> {
    factorize_sparse_spd_strict(canonicalize_sparse_symmetric_upper(h)?.as_ref())
}

/// Strict SPD factorization of canonical symmetric-upper CSC storage.
///
/// Unlike [`factorize_sparse_spd`], this covariance/inference entrypoint does
/// not average triangles, combine duplicates, or drop small stored entries.
/// Callers must provide exactly one sorted upper-triangle entry per stored
/// coordinate. The matrix passed to sparse Cholesky is therefore bit-for-bit
/// the matrix whose residual downstream inference certifies.
pub fn factorize_sparse_spd_strict(
    h_upper: &SparseColMat<usize, f64>,
) -> Result<SparseExactFactor, LinalgError> {
    if h_upper.nrows() == 0 || h_upper.nrows() != h_upper.ncols() {
        bail_invalid_linalg!(
            "strict sparse SPD factorization requires a non-empty square matrix, got {}x{}",
            h_upper.nrows(),
            h_upper.ncols()
        );
    }
    let (symbolic, values) = h_upper.parts();
    let col_ptr = symbolic.col_ptr();
    let row_idx = symbolic.row_idx();
    for col in 0..h_upper.ncols() {
        let mut previous_row = None;
        for idx in col_ptr[col]..col_ptr[col + 1] {
            let row = row_idx[idx];
            let value = values[idx];
            if row > col {
                bail_invalid_linalg!(
                    "strict sparse SPD input must use upper-triangle storage; found lower entry ({row}, {col})"
                );
            }
            if !value.is_finite() {
                bail_invalid_linalg!(
                    "strict sparse SPD input contains non-finite entry ({row}, {col}) = {value:?}"
                );
            }
            if previous_row.is_some_and(|previous| row <= previous) {
                bail_invalid_linalg!(
                    "strict sparse SPD input column {col} has duplicate or unsorted row {row}"
                );
            }
            previous_row = Some(row);
        }
    }

    let simplicial = factorize_simplicial_canonical_upper(h_upper)?;
    // Each Schur-complement pivot forms a length-n dot product and subtracts
    // it: at most 2n rounded operations, hence Wilkinson's gamma_(2n). The
    // backward error is componentwise, so a pivot is roundoff only relative to
    // its OWN row's diagonal (see `SymmetricMatrix::factorize`). `L` factors
    // the AMD-permuted matrix: original row `r` is permuted pivot `perm_inv[r]`.
    let mut own_diagonal = vec![0.0_f64; simplicial.n];
    for column in 0..h_upper.ncols() {
        if let Some(index) =
            (col_ptr[column]..col_ptr[column + 1]).find(|&index| row_idx[index] == column)
        {
            own_diagonal[simplicial.perm_inv[column]] = values[index];
        }
    }
    let gamma = crate::roundoff::accumulation_growth(2 * h_upper.ncols());
    // The operator this factors is the PENALIZED Hessian on every production
    // route that reaches here, so a pivot that does not clear the accumulated
    // rounding is a fact about the current smoothing strength (#4468).
    if (0..simplicial.n).any(|permuted| {
        let pivot = simplicial.l_values[simplicial.l_col_ptr[permuted]];
        pivot * pivot <= gamma * own_diagonal[permuted]
    }) {
        return Err(LinalgError::PenalizedPivotUnresolvedAtRho {
            context: "sparse exact penalized Cholesky",
        });
    }
    let logdet = simplicial.logdet;
    Ok(SparseExactFactor {
        simplicial: Arc::new(simplicial),
        n: h_upper.ncols(),
        logdet,
    })
}

/// Canonicalize a symmetric CSC matrix (upper, lower, or full storage) to
/// symmetric-upper, averaging duplicate and mirrored entries.
///
/// # Which entries are dropped
///
/// An entry is omitted exactly when the average that produced it is
/// indistinguishable from zero **given the arithmetic that produced it**:
/// `|Σvᵢ / k| ≤ γ_k · Σ|vᵢ| / k`, Wilkinson's band for a `k`-operation
/// accumulation ([`crate::roundoff::accumulation_band`]). For the ordinary case
/// of one stored contribution this reduces to `|v| ≤ u·|v|`, i.e. only an exact
/// zero is dropped; a mirrored pair that cancels — `+δ` against `−δ` — is
/// dropped because the band is charged on `Σ|vᵢ|` rather than on the cancelling
/// sum.
///
/// Sorted upper storage is canonical as it is and comes back borrowed, its stored
/// zeros included, so that the ordering and the fill follow from the pattern alone.
///
/// The predicate must stay identical to the one [`SparseFactorPlan`] sees, since
/// its `nnz(L)` is what a memory budget is stated in; both reach it through this
/// function.
fn canonicalize_sparse_symmetric_upper(
    matrix: &SparseColMat<usize, f64>,
) -> Result<Cow<'_, SparseColMat<usize, f64>>, LinalgError> {
    if matrix.nrows() != matrix.ncols() {
        bail_invalid_linalg!(
            "sparse SPD factorization requires square matrix, got {}x{}",
            matrix.nrows(),
            matrix.ncols()
        );
    }
    let (symbolic, values) = matrix.parts();
    let col_ptr = symbolic.col_ptr();
    let row_idx = symbolic.row_idx();
    if values.iter().all(|value| value.is_finite())
        && (0..matrix.ncols()).all(|col| {
            let rows = &row_idx[col_ptr[col]..col_ptr[col + 1]];
            rows.is_sorted_by(|a, b| a < b) && rows.last().is_none_or(|&row| row <= col)
        })
    {
        return Ok(Cow::Borrowed(matrix));
    }

    #[derive(Default, Clone, Copy)]
    struct PairAccum {
        upper_sum: f64,
        upper_abs: f64,
        upper_count: usize,
        lower_sum: f64,
        lower_abs: f64,
        lower_count: usize,
    }

    let mut accum: BTreeMap<(usize, usize), PairAccum> = BTreeMap::new();

    for col in 0..matrix.ncols() {
        let start = col_ptr[col];
        let end = col_ptr[col + 1];
        for idx in start..end {
            let row = row_idx[idx];
            let value = values[idx];
            let (r, c, is_upper) = if row <= col {
                (row, col, true)
            } else {
                (col, row, false)
            };
            let slot = accum.entry((r, c)).or_default();
            if is_upper {
                slot.upper_sum += value;
                slot.upper_abs += value.abs();
                slot.upper_count += 1;
            } else {
                slot.lower_sum += value;
                slot.lower_abs += value.abs();
                slot.lower_count += 1;
            }
        }
    }

    let mut triplets = Vec::<Triplet<usize, usize, f64>>::new();
    for ((row, col), slot) in accum {
        // `value` is the canonical entry; `absolute` is the same average taken
        // over `|vᵢ|` instead of `vᵢ`, and `roundings` is the number of rounded
        // operations that produced both. Carrying all three is what lets the
        // drop test below be the accumulation's own error band rather than a
        // chosen magnitude.
        let (value, absolute, roundings) = if row == col {
            let count = slot.upper_count + slot.lower_count;
            if count == 0 {
                (0.0, 0.0, 0)
            } else {
                (
                    (slot.upper_sum + slot.lower_sum) / (count as f64),
                    (slot.upper_abs + slot.lower_abs) / (count as f64),
                    count,
                )
            }
        } else {
            let upper_avg = if slot.upper_count > 0 {
                Some((
                    slot.upper_sum / (slot.upper_count as f64),
                    slot.upper_abs / (slot.upper_count as f64),
                    slot.upper_count,
                ))
            } else {
                None
            };
            let lower_avg = if slot.lower_count > 0 {
                Some((
                    slot.lower_sum / (slot.lower_count as f64),
                    slot.lower_abs / (slot.lower_count as f64),
                    slot.lower_count,
                ))
            } else {
                None
            };
            match (upper_avg, lower_avg) {
                // Mirroring averages the two triangles, so the band covers both
                // accumulations plus the mirror average itself. Charging the
                // band on `0.5·(|u| + |l|)` is what makes a mirrored pair that
                // cancels exactly — `+δ` against `−δ`, the input encoding this
                // canonicalization exists to repair — read as the zero it is.
                (Some((u, ua, uk)), Some((l, la, lk))) => {
                    (0.5 * (u + l), 0.5 * (ua + la), uk + lk + 1)
                }
                (Some((u, ua, uk)), None) => (u, ua, uk),
                (None, Some((l, la, lk))) => (l, la, lk),
                (None, None) => (0.0, 0.0, 0),
            }
        };

        // `absolute` sums `|vᵢ|` over every stored contribution, so it is finite
        // exactly when every contribution is finite and their magnitudes do not
        // overflow. The drop test below cannot be trusted with anything else:
        // `NaN > band` and `∞ > ∞` are both false, so a non-finite entry would
        // be deleted from the matrix and the factor, solve and inertia would be
        // reported for a different matrix.
        if !(value.is_finite() && absolute.is_finite()) {
            bail_invalid_linalg!(
                "sparse symmetric matrix entry ({row}, {col}) is not finite: canonical value \
                 {value:?} from contributions of total magnitude {absolute:?}"
            );
        }
        if value.abs() > crate::roundoff::accumulation_band(roundings, absolute) {
            triplets.push(Triplet::new(row, col, value));
        }
    }

    SparseColMat::try_new_from_triplets(matrix.nrows(), matrix.ncols(), &triplets)
        .map(Cow::Owned)
        .map_err(|_| {
            LinalgError::InvalidInput(
                "failed to canonicalize sparse matrix to symmetric-upper CSC".to_string(),
            )
        })
}

fn solve_view<R, I, F>(
    factor: &SparseExactFactor,
    rhs: ArrayView2<'_, f64>,
    indices: I,
    mut result: R,
    non_finite_message: &'static str,
    mut consume: F,
) -> Result<R, LinalgError>
where
    I: IntoIterator<Item = (usize, usize)>,
    F: FnMut(&mut R, usize, usize, f64),
{
    let mut solved = rhs.to_owned();
    let mut column = vec![0.0; factor.n];
    for mut target in solved.columns_mut() {
        for (entry, value) in column.iter_mut().zip(target.iter()) {
            *entry = *value;
        }
        factor.simplicial.solve_in_place(&mut column);
        for (value, entry) in target.iter_mut().zip(column.iter()) {
            *value = *entry;
        }
    }
    for (row, col) in indices {
        let value = solved[[row, col]];
        if !value.is_finite() {
            bail_invalid_linalg!("{}", non_finite_message.to_string());
        }
        consume(&mut result, row, col, value);
    }
    Ok(result)
}

pub fn solve_sparse_spd<S>(
    factor: &SparseExactFactor,
    rhs: &ArrayBase<S, Ix1>,
) -> Result<Array1<f64>, LinalgError>
where
    S: Data<Elem = f64>,
{
    if rhs.len() != factor.n {
        bail_invalid_linalg!(
            "sparse SPD solve dimension mismatch: rhs has {}, factor has {}",
            rhs.len(),
            factor.n
        );
    }
    let mut result = Array1::<f64>::zeros(rhs.len());
    solve_sparse_spd_into(factor, rhs, &mut result)?;
    Ok(result)
}

/// In-place variant of [`solve_sparse_spd`]. Writes the solution directly into
/// `out`, avoiding the intermediate `Array1` allocation on the hot PIRLS path.
/// `out` must already be sized to match `factor.n` (typically the reused
/// Newton-direction buffer).
pub fn solve_sparse_spd_into<S>(
    factor: &SparseExactFactor,
    rhs: &ArrayBase<S, Ix1>,
    out: &mut Array1<f64>,
) -> Result<(), LinalgError>
where
    S: Data<Elem = f64>,
{
    if rhs.len() != factor.n {
        bail_invalid_linalg!(
            "sparse SPD solve dimension mismatch: rhs has {}, factor has {}",
            rhs.len(),
            factor.n
        );
    }
    if out.len() != factor.n {
        bail_invalid_linalg!(
            "sparse SPD solve output dimension mismatch: out has {}, factor has {}",
            out.len(),
            factor.n
        );
    }
    let mut solved = rhs.to_vec();
    factor.simplicial.solve_in_place(&mut solved);
    for i in 0..factor.n {
        let value = solved[i];
        if !value.is_finite() {
            bail_invalid_linalg!("sparse SPD solve produced non-finite values");
        }
        out[i] = value;
    }
    Ok(())
}

pub fn solve_sparse_spdmulti<S>(
    factor: &SparseExactFactor,
    rhs: &ArrayBase<S, Ix2>,
) -> Result<Array2<f64>, LinalgError>
where
    S: Data<Elem = f64>,
{
    if rhs.nrows() != factor.n {
        bail_invalid_linalg!(
            "sparse SPD multi-solve row mismatch: rhs has {}, factor has {}",
            rhs.nrows(),
            factor.n
        );
    }
    let indices = (0..rhs.nrows()).flat_map(|i| (0..rhs.ncols()).map(move |j| (i, j)));
    solve_view(
        factor,
        rhs.view(),
        indices,
        Array2::<f64>::zeros(rhs.raw_dim()),
        "sparse SPD multi-solve produced non-finite values",
        |result, row, col, value| {
            result[[row, col]] = value;
        },
    )
}

pub fn solve_sparse_spdmulti_rows<S>(
    factor: &SparseExactFactor,
    rhs: &ArrayBase<S, Ix2>,
    row_start: usize,
    row_end: usize,
) -> Result<Array2<f64>, LinalgError>
where
    S: Data<Elem = f64>,
{
    if rhs.nrows() != factor.n {
        bail_invalid_linalg!(
            "sparse SPD multi-solve row mismatch: rhs has {}, factor has {}",
            rhs.nrows(),
            factor.n
        );
    }
    if row_start > row_end || row_end > factor.n {
        bail_invalid_linalg!(
            "sparse SPD selected rows out of bounds: row_start={}, row_end={}, factor={}",
            row_start,
            row_end,
            factor.n
        );
    }
    let indices = (row_start..row_end).flat_map(|i| (0..rhs.ncols()).map(move |j| (i, j)));
    solve_view(
        factor,
        rhs.view(),
        indices,
        Array2::<f64>::zeros((row_end - row_start, rhs.ncols())),
        "sparse SPD selected-row solve produced non-finite values",
        |result, row, col, value| {
            result[[row - row_start, col]] = value;
        },
    )
}

pub fn solve_sparse_spdmulti_diagonal_sum<S>(
    factor: &SparseExactFactor,
    rhs: &ArrayBase<S, Ix2>,
    row_start: usize,
) -> Result<f64, LinalgError>
where
    S: Data<Elem = f64>,
{
    if row_start.saturating_add(rhs.ncols()) > rhs.nrows() {
        bail_invalid_linalg!(
            "sparse SPD selected diagonal out of bounds: row_start={}, rows={}, cols={}",
            row_start,
            rhs.nrows(),
            rhs.ncols()
        );
    }
    let indices = (0..rhs.ncols()).map(|col| (row_start + col, col));
    solve_view(
        factor,
        rhs.view(),
        indices,
        0.0,
        "sparse SPD selected diagonal solve produced non-finite values",
        |sum, _, _, value| {
            *sum += value;
        },
    )
}

pub fn logdet_from_factor(factor: &SparseExactFactor) -> Result<f64, LinalgError> {
    Ok(factor.logdet)
}

pub fn assemble_sparse_factor_h_dense(
    factor: &SparseExactFactor,
) -> Result<Array2<f64>, LinalgError> {
    factor.simplicial.assemble_h_dense_original_order()
}

// ---------------------------------------------------------------------------
// Takahashi selected inversion via simplicial Cholesky
// ---------------------------------------------------------------------------

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::ldlt::factor::LdltRegularization;
use faer::linalg::cholesky::llt::factor::LltRegularization;
use faer::sparse::linalg::amd;
use faer::sparse::linalg::cholesky::simplicial;

/// A simplicial Cholesky factorization with raw access to L's CSC pattern and
/// values, plus the AMD permutation.  Built using faer's low-level simplicial
/// API so that L's sparse structure is directly available for Takahashi
/// selected inversion.
pub struct SimplicialFactor {
    /// Column pointers of L (lower triangular, CSC), length n+1
    l_col_ptr: Vec<usize>,
    /// Row indices of L (lower triangular, CSC), length nnz(L)
    l_row_idx: Vec<usize>,
    /// Numeric values of L, length nnz(L)
    l_values: Vec<f64>,
    /// Inverse permutation returned by faer, used to map original coordinates
    /// into the permuted simplicial factor basis.
    perm_inv: Vec<usize>,
    /// Dimension
    n: usize,
    /// log|H| = 2 * sum(log(L_ii))
    pub logdet: f64,
}

/// Build a [`SimplicialFactor`] from a symmetric CSC matrix (upper, lower, or
/// full storage – it is canonicalized to symmetric-upper internally).
///
/// The factorization uses AMD fill-reducing ordering and faer's simplicial
/// LLᵀ numeric factorization.
pub fn factorize_simplicial(h: &SparseColMat<usize, f64>) -> Result<SimplicialFactor, LinalgError> {
    let h_upper = canonicalize_sparse_symmetric_upper(h)?;
    factorize_simplicial_canonical_upper(&h_upper)
}

/// The fill-reducing order of a sparse symmetric matrix and the column counts of
/// its Cholesky factor `L`.
///
/// `nnz(L)` is the fill-in: it does not follow from `nnz(H)`, and it is what a
/// memory budget has to be stated in. The counts give it before anything of `L`'s
/// size is allocated, and a factorization that fits the budget goes on from here
/// without ordering the matrix again.
pub struct SparseFactorPlan {
    perm_inv: Vec<usize>,
    a_perm_upper: SparseColMat<usize, f64>,
    etree: Vec<isize>,
    col_counts: Vec<usize>,
}

impl SparseFactorPlan {
    pub fn new(h: &SparseColMat<usize, f64>) -> Result<Self, LinalgError> {
        let h_upper = canonicalize_sparse_symmetric_upper(h)?;
        plan_canonical_upper(&h_upper)
    }

    /// `nnz(L)`, the diagonal included.
    pub fn factor_nnz(&self) -> usize {
        self.col_counts.iter().sum()
    }

    /// The sparsity structure of `L`.
    fn symbolic(&self) -> Result<simplicial::SymbolicSimplicialCholesky<usize>, LinalgError> {
        let n = self.col_counts.len();
        // SAFETY: `etree` was filled by `prefactorize_symbolic_cholesky` in
        // `plan_canonical_upper` for this very matrix and never written since.
        let etree = unsafe { simplicial::EliminationTreeRef::from_inner(&self.etree) };
        simplicial::factorize_simplicial_symbolic_cholesky(
            self.a_perm_upper.symbolic(),
            etree,
            &self.col_counts,
            MemStack::new(&mut MemBuffer::new(
                simplicial::factorize_simplicial_symbolic_cholesky_scratch::<usize>(n),
            )),
        )
        .map_err(|_| LinalgError::SymbolicFactorizationFailed {
            stage: "symbolic Cholesky",
        })
    }

    /// The inertia of a sparse symmetric matrix from its simplicial `LDLᵀ` factor, on the
    /// order and column counts of this plan (#2901).
    ///
    /// `P A Pᵀ = L D Lᵀ` with `L` unit lower triangular is a congruence, so by Sylvester's
    /// law of inertia `A` has as many negative, zero and positive eigenvalues as `D` has
    /// pivots of each sign. The factorization does not pivot, so an exactly zero pivot
    /// stops it before the inertia is known, and `None` is returned. `factor_magnitude` is
    /// `‖L̂‖_F²·max|D̂|`.
    pub fn inertia(&self) -> Result<Option<crate::faer_ndarray::SymmetricInertia>, LinalgError> {
        let n = self.col_counts.len();
        let mut inertia = crate::faer_ndarray::SymmetricInertia {
            negative: 0,
            zero: 0,
            positive: 0,
            smallest_pivot: f64::INFINITY,
            factor_magnitude: 0.0,
        };
        if n == 0 {
            return Ok(Some(inertia));
        }
        let symbolic = self.symbolic()?;
        let mut l_values = vec![0.0f64; symbolic.len_val()];
        let mut mem = MemBuffer::new(simplicial::factorize_simplicial_numeric_ldlt_scratch::<
            usize,
            f64,
        >(n));
        if simplicial::factorize_simplicial_numeric_ldlt::<usize, f64>(
            &mut l_values,
            self.a_perm_upper.as_ref(),
            LdltRegularization::default(),
            &symbolic,
            MemStack::new(&mut mem),
        )
        .is_err()
        {
            return Ok(None);
        }
        // Each column of `L` stores its pivot `D_jj` first, in place of the unit diagonal.
        let col_ptr = symbolic.col_ptr();
        let mut lower_frobenius_sq = 0.0_f64;
        let mut pivot_norm = 0.0_f64;
        let mut finite = true;
        for j in 0..n {
            let start = col_ptr[j];
            let pivot = l_values[start];
            if !pivot.is_finite() {
                finite = false;
            } else if pivot < 0.0 {
                inertia.negative += 1;
            } else if pivot > 0.0 {
                inertia.positive += 1;
            } else {
                inertia.zero += 1;
            }
            inertia.smallest_pivot = inertia.smallest_pivot.min(pivot);
            pivot_norm = pivot_norm.max(pivot.abs());
            lower_frobenius_sq += 1.0;
            for value in &l_values[start + 1..col_ptr[j + 1]] {
                lower_frobenius_sq += value * value;
            }
        }
        if !finite {
            return Ok(None);
        }
        inertia.factor_magnitude = lower_frobenius_sq * pivot_norm;
        Ok(Some(inertia))
    }
}

fn plan_canonical_upper(
    h_upper: &SparseColMat<usize, f64>,
) -> Result<SparseFactorPlan, LinalgError> {
    let n = h_upper.ncols();
    if n == 0 {
        return Ok(SparseFactorPlan {
            perm_inv: Vec::new(),
            a_perm_upper: h_upper.clone(),
            etree: Vec::new(),
            col_counts: Vec::new(),
        });
    }
    let a_nnz = h_upper.compute_nnz();

    // 1. AMD ordering
    let mut perm_fwd = vec![0usize; n];
    let mut perm_inv = vec![0usize; n];
    {
        let mut mem = MemBuffer::new(amd::order_scratch::<usize>(n, a_nnz));
        amd::order(
            &mut perm_fwd,
            &mut perm_inv,
            h_upper.symbolic(),
            amd::Control::default(),
            MemStack::new(&mut mem),
        )
        .map_err(|_| LinalgError::SymbolicFactorizationFailed {
            stage: "fill-reducing ordering",
        })?;
    }

    // perm_fwd and perm_inv have length n and were just populated by
    // amd::order above for a valid symmetric n×n CSC matrix. On success,
    // amd::order writes a valid permutation of 0..n into perm_fwd and its
    // exact inverse into perm_inv.
    // SAFETY: those are exactly the invariants required by PermRef::new_unchecked.
    let perm = unsafe { faer::perm::PermRef::new_unchecked(&perm_fwd, &perm_inv, n) };

    // 2. Permute to P A Pᵀ (upper-triangular, unsorted)
    let a_perm_upper = {
        let mut col_ptrs = vec![0usize; n + 1];
        let mut row_indices = vec![0usize; a_nnz];
        let mut values = vec![0.0f64; a_nnz];
        let mut mem = MemBuffer::new(faer::sparse::utils::permute_self_adjoint_scratch::<usize>(
            n,
        ));
        faer::sparse::utils::permute_self_adjoint_to_unsorted(
            &mut values,
            &mut col_ptrs,
            &mut row_indices,
            h_upper.as_ref(),
            perm,
            Side::Upper,
            Side::Upper,
            MemStack::new(&mut mem),
        );
        SparseColMat::<usize, f64>::new(
            // col_ptrs and row_indices were just produced into preallocated
            // buffers by permute_self_adjoint_to_unsorted from a valid n×n
            // symbolic CSC and a valid permutation. That routine writes an
            // unsorted CSC with col_ptrs length n + 1, monotone column ranges
            // within row_indices, and every row index in 0..n.
            // SAFETY: those are the hard SymbolicSparseColMat invariants; the
            // following faer symbolic Cholesky routines accept this unsorted
            // self-adjoint permutation.
            unsafe { SymbolicSparseColMat::new_unchecked(n, n, col_ptrs, None, row_indices) },
            values,
        )
    };

    // 3. Elimination tree and column counts
    let mut etree = vec![0isize; n];
    let mut col_counts = vec![0usize; n];
    simplicial::prefactorize_symbolic_cholesky(
        &mut etree,
        &mut col_counts,
        a_perm_upper.symbolic(),
        MemStack::new(&mut MemBuffer::new(
            simplicial::prefactorize_symbolic_cholesky_scratch::<usize>(n, a_nnz),
        )),
    );

    Ok(SparseFactorPlan {
        perm_inv,
        a_perm_upper,
        etree,
        col_counts,
    })
}

fn factorize_simplicial_canonical_upper(
    h_upper: &SparseColMat<usize, f64>,
) -> Result<SimplicialFactor, LinalgError> {
    let n = h_upper.ncols();
    if n == 0 {
        return Ok(SimplicialFactor {
            l_col_ptr: vec![0],
            l_row_idx: Vec::new(),
            l_values: Vec::new(),
            perm_inv: Vec::new(),
            n: 0,
            logdet: 0.0,
        });
    }

    let plan = plan_canonical_upper(h_upper)?;
    let symbolic = plan.symbolic()?;

    // 4. Numeric LLᵀ factorization
    let mut l_values = vec![0.0f64; symbolic.len_val()];
    {
        let mut mem = MemBuffer::new(simplicial::factorize_simplicial_numeric_llt_scratch::<
            usize,
            f64,
        >(n));
        simplicial::factorize_simplicial_numeric_llt::<usize, f64>(
            &mut l_values,
            plan.a_perm_upper.as_ref(),
            LltRegularization::default(),
            &symbolic,
            MemStack::new(&mut mem),
        )
        .map_err(|_| LinalgError::HessianNotPositiveDefinite {
            min_eigenvalue: f64::NAN,
        })?;
    }

    // 5. Extract col_ptr, row_idx from the symbolic structure
    let l_col_ptr: Vec<usize> = symbolic.col_ptr().to_vec();
    let l_row_idx: Vec<usize> = symbolic.row_idx().to_vec();

    // 6. Compute logdet from L diagonal: L[j,j] = l_values[l_col_ptr[j]]
    let mut logdet = 0.0f64;
    for j in 0..n {
        let diag = l_values[l_col_ptr[j]];
        // Negated so a `NaN` pivot is refused rather than summed into the
        // log-determinant.
        if !(diag.is_finite() && diag > 0.0) {
            return Err(LinalgError::HessianNotPositiveDefinite {
                min_eigenvalue: f64::NAN,
            });
        }
        logdet += diag.ln();
    }
    logdet *= 2.0;

    Ok(SimplicialFactor {
        l_col_ptr,
        l_row_idx,
        l_values,
        perm_inv: plan.perm_inv,
        n,
        logdet,
    })
}

impl SimplicialFactor {
    /// `rhs ← H⁻¹ rhs` through `P H Pᵀ = L Lᵀ` (`perm_inv[original] = permuted`,
    /// each column of `L` storing its diagonal first): a forward solve over the
    /// columns of `L`, then a backward solve over the same columns. Sequential
    /// by construction, so the words do not depend on the pool width.
    fn solve_in_place(&self, rhs: &mut [f64]) {
        let n = self.n;
        let mut permuted = vec![0.0; n];
        for (original, value) in rhs.iter().enumerate() {
            permuted[self.perm_inv[original]] = *value;
        }
        for j in 0..n {
            let start = self.l_col_ptr[j];
            permuted[j] /= self.l_values[start];
            let pivot = permuted[j];
            for idx in start + 1..self.l_col_ptr[j + 1] {
                permuted[self.l_row_idx[idx]] -= self.l_values[idx] * pivot;
            }
        }
        for j in (0..n).rev() {
            let start = self.l_col_ptr[j];
            let mut sum = permuted[j];
            for idx in start + 1..self.l_col_ptr[j + 1] {
                sum -= self.l_values[idx] * permuted[self.l_row_idx[idx]];
            }
            permuted[j] = sum / self.l_values[start];
        }
        for (original, value) in rhs.iter_mut().enumerate() {
            *value = permuted[self.perm_inv[original]];
        }
    }

    /// Reconstruct the original-order dense SPD matrix represented by this
    /// permuted sparse Cholesky factor.
    ///
    /// The simplicial factor stores `L` for `P H Pᵀ = L Lᵀ`, with
    /// `perm_inv[original] = permuted`. We first assemble the dense permuted
    /// product and then map rows/columns back to the caller's coordinate order.
    fn assemble_h_dense_original_order(&self) -> Result<Array2<f64>, LinalgError> {
        if self.perm_inv.len() != self.n {
            bail_invalid_linalg!(
                "simplicial factor permutation length {} does not match dimension {}",
                self.perm_inv.len(),
                self.n
            );
        }
        let mut h_permuted = Array2::<f64>::zeros((self.n, self.n));
        for col in 0..self.n {
            let start = self.l_col_ptr[col];
            let end = self.l_col_ptr[col + 1];
            for left_idx in start..end {
                let left_row = self.l_row_idx[left_idx];
                let left_value = self.l_values[left_idx];
                if !left_value.is_finite() {
                    bail_invalid_linalg!(
                        "simplicial factor has non-finite L entry at value index {left_idx}"
                    );
                }
                for right_idx in start..end {
                    let right_row = self.l_row_idx[right_idx];
                    let right_value = self.l_values[right_idx];
                    h_permuted[[left_row, right_row]] += left_value * right_value;
                }
            }
        }

        let mut h_original = Array2::<f64>::zeros((self.n, self.n));
        for i in 0..self.n {
            let pi = self.perm_inv[i];
            if pi >= self.n {
                bail_invalid_linalg!(
                    "simplicial factor permutation maps row {i} to out-of-bounds index {pi}"
                );
            }
            for j in 0..self.n {
                let pj = self.perm_inv[j];
                if pj >= self.n {
                    bail_invalid_linalg!(
                        "simplicial factor permutation maps column {j} to out-of-bounds index {pj}"
                    );
                }
                let value = h_permuted[[pi, pj]];
                if !value.is_finite() {
                    bail_invalid_linalg!(
                        "dense reconstruction from sparse Cholesky produced non-finite values"
                    );
                }
                h_original[[i, j]] = value;
            }
        }
        Ok(h_original)
    }
}

/// Result of the Takahashi selected inversion.
///
/// Z stores entries of H⁻¹ at positions corresponding to the filled sparsity
/// pattern of the Cholesky factor L. Off-pattern entries are recovered exactly
/// on demand by cached column solves against the same simplicial factor.
pub struct TakahashiInverse {
    /// Z values stored in the same CSC pattern as L (lower triangular)
    z_values: Vec<f64>,
    /// Column pointers (owned copy from L)
    col_ptr: Vec<usize>,
    /// Row indices (owned copy from L)
    row_idx: Vec<usize>,
    /// Numeric values of the simplicial Cholesky factor L.
    l_values: Vec<f64>,
    /// Row-oriented access to L for forward solves in the permuted basis.
    rows_lower: Arc<Vec<Vec<(usize, f64)>>>,
    /// Exact inverse columns solved on demand for entries outside the selected
    /// inverse pattern. Keys are permuted-basis column indices.
    exact_columns: Mutex<BTreeMap<usize, Arc<Vec<f64>>>>,
    /// Inverse permutation returned by faer.
    perm_inv: Vec<usize>,
    /// Dimension
    n: usize,
}

impl TakahashiInverse {
    /// Binary search for entry (row, col) in lower-triangular CSC.
    /// Returns the value-array index if the entry exists.
    fn find_entry(col_ptr: &[usize], row_idx: &[usize], row: usize, col: usize) -> Option<usize> {
        let start = col_ptr[col];
        let end = col_ptr[col + 1];
        let slice = &row_idx[start..end];
        slice.binary_search(&row).ok().map(|pos| start + pos)
    }

    fn solve_permuted_column_from_cholesky(
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        l_values: &[f64],
        rows_lower: &[Vec<(usize, f64)>],
        rhs_col: usize,
    ) -> Vec<f64> {
        let mut rhs = vec![0.0f64; n];
        rhs[rhs_col] = 1.0;
        let mut forward = vec![0.0f64; n];
        let mut solution = vec![0.0f64; n];

        for row in 0..n {
            let mut sum = rhs[row];
            let mut diag = None;
            for &(col, value) in &rows_lower[row] {
                if col < row {
                    sum -= value * forward[col];
                } else if col == row {
                    diag = Some(value);
                }
            }
            let l_rr = diag.expect("simplicial factor row should contain its diagonal");
            forward[row] = sum / l_rr;
        }

        for row in (0..n).rev() {
            let col_start = col_ptr[row];
            let col_end = col_ptr[row + 1];
            let mut sum = forward[row];
            let l_rr = l_values[col_start];
            for idx in (col_start + 1)..col_end {
                let lower_row = row_idx[idx];
                sum -= l_values[idx] * solution[lower_row];
            }
            solution[row] = sum / l_rr;
        }

        solution
    }

    fn exact_permuted_column(&self, col: usize) -> Arc<Vec<f64>> {
        {
            let cache = self
                .exact_columns
                .lock()
                .expect("exact Takahashi column cache mutex poisoned");
            if let Some(solution) = cache.get(&col) {
                return solution.clone();
            }
        }

        let solution = Arc::new(Self::solve_permuted_column_from_cholesky(
            self.n,
            &self.col_ptr,
            &self.row_idx,
            &self.l_values,
            self.rows_lower.as_ref(),
            col,
        ));

        let mut cache = self
            .exact_columns
            .lock()
            .expect("exact Takahashi column cache mutex poisoned");
        cache.entry(col).or_insert_with(|| solution.clone()).clone()
    }

    fn selected_value(
        z_values: &[f64],
        col_ptr: &[usize],
        row_idx: &[usize],
        row: usize,
        col: usize,
    ) -> Result<f64, LinalgError> {
        let (lower_row, lower_col) = if row >= col { (row, col) } else { (col, row) };
        Self::find_entry(col_ptr, row_idx, lower_row, lower_col)
            .map(|idx| z_values[idx])
            .ok_or_else(|| {
                LinalgError::InvalidInput(format!(
                    "simplicial selected-inverse pattern is missing entry ({lower_row},{lower_col})"
                ))
            })
    }

    /// Compute the selected inverse from a simplicial Cholesky factor.
    ///
    /// Given H = LLᵀ in the permuted basis, this applies the Takahashi
    /// recurrence on the filled Cholesky pattern. Off-pattern exact entries are
    /// recovered later by cached column solves from the same simplicial factor.
    pub fn compute(factor: &SimplicialFactor) -> Result<Self, LinalgError> {
        let n = factor.n;
        let col_ptr = factor.l_col_ptr.clone();
        let row_idx = factor.l_row_idx.clone();
        let nnz = factor.l_values.len();
        let mut z_values = vec![0.0f64; nnz];

        // Build row access for forward solves in the permuted basis.
        let mut rows_lower: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for col in 0..n {
            for idx in col_ptr[col]..col_ptr[col + 1] {
                let row = row_idx[idx];
                rows_lower[row].push((col, factor.l_values[idx]));
            }
        }

        for j in (0..n).rev() {
            let diag_idx = col_ptr[j];
            let col_end = col_ptr[j + 1];
            let diag = factor.l_values[diag_idx];
            if !(diag.is_finite() && diag > 0.0) {
                return Err(LinalgError::HessianNotPositiveDefinite {
                    min_eigenvalue: f64::NAN,
                });
            }
            for idx in (diag_idx + 1)..col_end {
                let i = row_idx[idx];
                let mut correction = 0.0;
                for off_idx in (diag_idx + 1)..col_end {
                    let k = row_idx[off_idx];
                    let l_kj = factor.l_values[off_idx];
                    let z_ik = Self::selected_value(&z_values, &col_ptr, &row_idx, i, k)?;
                    correction += l_kj * z_ik;
                }
                let value = -correction / diag;
                if !value.is_finite() {
                    bail_invalid_linalg!(
                        "Takahashi selected inverse produced non-finite entry ({i},{j})"
                    );
                }
                z_values[idx] = value;
            }
            let mut correction = 0.0;
            for off_idx in (diag_idx + 1)..col_end {
                correction += factor.l_values[off_idx] * z_values[off_idx];
            }
            let value = (1.0 / diag - correction) / diag;
            if !value.is_finite() {
                bail_invalid_linalg!(
                    "Takahashi selected inverse produced non-finite diagonal entry ({j},{j})"
                );
            }
            z_values[diag_idx] = value;
        }

        Ok(TakahashiInverse {
            z_values,
            col_ptr,
            row_idx,
            l_values: factor.l_values.clone(),
            rows_lower: Arc::new(rows_lower),
            exact_columns: Mutex::new(BTreeMap::new()),
            perm_inv: factor.perm_inv.clone(),
            n,
        })
    }

    /// Get H⁻¹\[i,j\] in ORIGINAL (unpermuted) coordinates.
    pub fn get(&self, i: usize, j: usize) -> f64 {
        let pi = self.perm_inv[i];
        let pj = self.perm_inv[j];
        self.get_permuted(pi, pj)
    }

    /// Get Z[pi,pj] in permuted coordinates.
    fn get_permuted(&self, pi: usize, pj: usize) -> f64 {
        // Z is symmetric and stored as lower-triangular CSC.
        // Ensure row >= col for lookup.
        let (row, col) = if pi >= pj { (pi, pj) } else { (pj, pi) };
        if let Some(pos) = Self::find_entry(&self.col_ptr, &self.row_idx, row, col) {
            self.z_values[pos]
        } else {
            self.exact_permuted_column(col)[row]
        }
    }

    /// `tr(H⁻¹ RᵀR)` for a root `R` whose columns are the coefficients
    /// `col_offset..col_offset + R.ncols()`, as `Σ_r r H⁻¹ rᵀ` over the rows
    /// `r` of `R`, each row contracted on its own support.
    ///
    /// A pair `(j, k)` inside one row's support is a nonzero of `RᵀR`; when
    /// `RᵀR` is a summand of `H` that pair is on `H`'s pattern and therefore on
    /// the selected-inverse pattern, so no column solve is needed. A
    /// random-effect ridge root (one nonzero per row) costs one lookup per level
    /// instead of forming `RᵀR` or solving against its rows.
    pub fn trace_root_gram(&self, root: ArrayView2<'_, f64>, col_offset: usize) -> f64 {
        let mut support: Vec<(usize, f64)> = Vec::new();
        let mut trace = 0.0;
        for row in root.outer_iter() {
            support.clear();
            support.extend(
                row.iter()
                    .enumerate()
                    .filter(|&(_, &value)| value != 0.0)
                    .map(|(col, &value)| (col_offset + col, value)),
            );
            for (a, &(j, r_j)) in support.iter().enumerate() {
                trace += r_j * r_j * self.get(j, j);
                for &(k, r_k) in &support[a + 1..] {
                    trace += 2.0 * r_j * r_k * self.get(j, k);
                }
            }
        }
        trace
    }

    /// Diagonal of H⁻¹ in original ordering.
    pub fn diagonal(&self) -> Array1<f64> {
        Array1::from_iter((0..self.n).map(|i| self.get(i, i)))
    }

    /// H⁻¹[start..end, start..end] block in original ordering.
    pub fn block(&self, start: usize, end: usize) -> Array2<f64> {
        let dim = end - start;
        let mut out = Array2::zeros((dim, dim));
        for j_local in 0..dim {
            let j = start + j_local;
            for i_local in 0..dim {
                let i = start + i_local;
                out[[i_local, j_local]] = self.get(i, j);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::faer_ndarray::FaerCholesky;
    use ndarray::{Array1, Array2, array};

    fn approx_eq(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol,
            "values differ: left={a:.12e}, right={b:.12e}, |diff|={:.12e}, tol={tol:.12e}",
            (a - b).abs()
        );
    }

    // ── dense_to_sparse_symmetric_upper ───────────────────────────────────

    #[test]
    fn dense_to_sparse_symmetric_upper_stores_only_upper_triangle() {
        // Full symmetric 3x3 matrix — only upper triangle (i<=j) should be stored.
        let m = array![[4.0, 1.0, 2.0], [1.0, 5.0, 3.0], [2.0, 3.0, 6.0]];
        let s = dense_to_sparse_symmetric_upper(&m);
        // Upper triangle has 3 diagonal + 3 off-diagonal = 6 entries.
        assert_eq!(s.compute_nnz(), 6);
    }

    // ── sparse_symmetric_upper_matvec_public ──────────────────────────────

    #[test]
    fn sparse_symmetric_upper_matvec_matches_dense_matvec() {
        // Symmetric matrix A; upper-sparse encodes only the upper triangle.
        // A * v must equal the result of the symmetric matvec.
        let a = array![[4.0, 2.0, 0.0], [2.0, 5.0, 3.0], [0.0, 3.0, 6.0]];
        let v = array![1.0, 2.0, 3.0];
        let expected = a.dot(&v); // dense reference
        let a_sparse = dense_to_sparse_symmetric_upper(&a);
        let got = sparse_symmetric_upper_matvec_public(&a_sparse, &v);
        for i in 0..3 {
            approx_eq(got[i], expected[i], 1e-13);
        }
    }

    #[test]
    fn sparse_symmetric_upper_matvec_diagonal_only() {
        // Pure diagonal matrix: matvec should scale each component.
        let a = array![[3.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 7.0]];
        let v = array![2.0, 4.0, 6.0];
        let a_sparse = dense_to_sparse_symmetric_upper(&a);
        let got = sparse_symmetric_upper_matvec_public(&a_sparse, &v);
        approx_eq(got[0], 6.0, 1e-14);
        approx_eq(got[1], 20.0, 1e-14);
        approx_eq(got[2], 42.0, 1e-14);
    }

    // ── solve_sparse_spd / logdet_from_factor ─────────────────────────────

    /// The sparse SPD solve's words do not depend on the pool width, and the
    /// solution meets its system to roundoff, on two 3D Laplacians and a
    /// penalized spline normal system. Before the solve went through the explicit
    /// simplicial factor, faer's high-level sparse LLT read the process-global
    /// degree, so pools of different width gave different words (#2627, job
    /// 1149501).
    #[test]
    fn sparse_spd_solve_words_do_not_depend_on_the_pool_width_2627() {
        let laplacian = |side: usize| {
            let index = |i: usize, j: usize, k: usize| (i * side + j) * side + k;
            let n = side * side * side;
            let mut triplets = Vec::new();
            for i in 0..side {
                for j in 0..side {
                    for k in 0..side {
                        let row = index(i, j, k);
                        triplets.push(Triplet::new(row, row, 6.1));
                        for neighbour in [
                            (i + 1 < side).then(|| index(i + 1, j, k)),
                            (j + 1 < side).then(|| index(i, j + 1, k)),
                            (k + 1 < side).then(|| index(i, j, k + 1)),
                        ]
                        .into_iter()
                        .flatten()
                        {
                            triplets.push(Triplet::new(row.min(neighbour), row.max(neighbour), -1.0));
                        }
                    }
                }
            }
            SparseColMat::try_new_from_triplets(n, n, &triplets).expect("laplacian")
        };
        // `XᵀWX + λDᵀD` for a cubic B-spline basis (four nonzeros per row) over
        // 400 coefficients and 5000 weighted rows, with a second-difference
        // penalty: the banded shape a penalized spline's PIRLS system has.
        let spline = {
            let (rows, p) = (5000usize, 400usize);
            let mut h = Array2::<f64>::zeros((p, p));
            for r in 0..rows {
                let position = r as f64 * (p - 3) as f64 / rows as f64;
                let knot = (position.floor() as usize).min(p - 4);
                let u = position - knot as f64;
                let basis = [
                    (1.0 - u).powi(3) / 6.0,
                    (3.0 * u.powi(3) - 6.0 * u * u + 4.0) / 6.0,
                    (-3.0 * u.powi(3) + 3.0 * u * u + 3.0 * u + 1.0) / 6.0,
                    u.powi(3) / 6.0,
                ];
                let weight = 0.5 + ((r % 7) as f64) / 7.0;
                for (k, bk) in basis.iter().enumerate() {
                    for (l, bl) in basis.iter().enumerate() {
                        h[[knot + k, knot + l]] += weight * bk * bl;
                    }
                }
            }
            for j in 0..p - 2 {
                let difference = [1.0, -2.0, 1.0];
                for (a, da) in difference.iter().enumerate() {
                    for (b, db) in difference.iter().enumerate() {
                        h[[j + a, j + b]] += 1e-2 * da * db;
                    }
                }
            }
            dense_to_sparse_symmetric_upper(&h)
        };
        for (label, h) in [("laplacian side 12", laplacian(12)), ("laplacian side 20", laplacian(20)), ("spline normal system", spline)] {
            let n = h.nrows();
            let rhs = Array1::from_iter((0..n).map(|i| ((i % 13) as f64) - 6.0));
            let words = |width: usize| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(width).build().expect("pool");
                pool.install(|| {
                    let factor = factorize_sparse_spd(&h).expect("factor");
                    solve_sparse_spd(&factor, &rhs).expect("solve")
                })
            };
            let single = words(1);
            let wide = words(4);
            assert!(
                single.iter().zip(wide.iter()).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{label}: pools of width 1 and 4 gave different words"
            );
            let upper = canonicalize_sparse_symmetric_upper(&h).expect("upper");
            let residual = sparse_symmetric_upper_matvec_public(&upper, &single) - &rhs;
            let worst = residual.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let (symbolic, values) = upper.parts();
            let mut row_sums = vec![0.0_f64; n];
            for col in 0..n {
                for idx in symbolic.col_ptr()[col]..symbolic.col_ptr()[col + 1] {
                    let row = symbolic.row_idx()[idx];
                    row_sums[row] += values[idx].abs();
                    if row != col {
                        row_sums[col] += values[idx].abs();
                    }
                }
            }
            let h_norm = row_sums.iter().copied().fold(0.0_f64, f64::max);
            let x_norm = single.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let scale = h_norm * x_norm + 6.0;
            assert!(worst <= 1e-12 * scale, "{label}: residual {worst} against scale {scale}");
        }
    }

    #[test]
    fn solve_sparse_spd_recovers_known_solution() {
        // A = [[4,2],[2,5]]; A^{-1} b = [0.5, 2.0] for b = [6, 11].
        let a = array![[4.0, 2.0], [2.0, 5.0]];
        let a_sparse = dense_to_sparse_symmetric_upper(&a);
        let factor = factorize_sparse_spd(&a_sparse).unwrap();
        let rhs = array![6.0, 11.0];
        let x = solve_sparse_spd(&factor, &rhs).unwrap();
        // A^-1 = (1/16)*[[5,-2],[-2,4]]; x = (1/16)*[5*6-2*11, -2*6+4*11] = [0.5, 2.0]
        approx_eq(x[0], 0.5, 1e-12);
        approx_eq(x[1], 2.0, 1e-12);
    }

    #[test]
    fn strict_sparse_spd_preserves_sub_threshold_stored_entries() {
        let tiny = 5.0e-13;
        let matrix = array![[1.0, tiny], [tiny, 1.0]];
        let sparse = dense_to_sparse_symmetric_upper(&matrix);
        let factor = factorize_sparse_spd_strict(&sparse).unwrap();
        let solution = solve_sparse_spd(&factor, &array![0.0, 1.0]).unwrap();
        assert!(solution[0] < 0.0, "tiny coupling must not be dropped");
        approx_eq(solution[0], -tiny / (1.0 - tiny * tiny), 1.0e-27);
    }

    /// A non-finite stored entry is an error in every entrypoint that
    /// canonicalizes, not a structural zero. Before the canonicalization checked
    /// finiteness, its drop test `|v| > band` was false for `NaN` and for `∞`
    /// (whose band is itself `∞`), so `[[4, x], [x, 5]]` with `x` non-finite
    /// was factorized, and its inertia and fill counted, as `diag(4, 5)`.
    #[test]
    fn non_finite_sparse_entries_are_rejected_not_dropped() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            // Full storage (both triangles) and upper-only storage of the same
            // off-diagonal, plus a non-finite diagonal.
            let full: SparseColMat<usize, f64> = SparseColMat::try_new_from_triplets(
                2,
                2,
                &[
                    Triplet::new(0, 0, 4.0),
                    Triplet::new(0, 1, bad),
                    Triplet::new(1, 0, bad),
                    Triplet::new(1, 1, 5.0),
                ],
            )
            .expect("full storage");
            let upper: SparseColMat<usize, f64> = SparseColMat::try_new_from_triplets(
                2,
                2,
                &[
                    Triplet::new(0, 0, 4.0),
                    Triplet::new(0, 1, bad),
                    Triplet::new(1, 1, 5.0),
                ],
            )
            .expect("upper storage");
            let diagonal: SparseColMat<usize, f64> = SparseColMat::try_new_from_triplets(
                2,
                2,
                &[Triplet::new(0, 0, bad), Triplet::new(1, 1, 5.0)],
            )
            .expect("diagonal storage");
            for (label, h) in [("full", &full), ("upper", &upper), ("diagonal", &diagonal)] {
                assert!(
                    canonicalize_sparse_symmetric_upper(h).is_err(),
                    "{label} {bad:?}: canonicalization kept going"
                );
                assert!(
                    factorize_sparse_spd(h).is_err(),
                    "{label} {bad:?}: factorized as a different matrix"
                );
                assert!(
                    SparseFactorPlan::new(h).is_err(),
                    "{label} {bad:?}: planned as a different matrix"
                );
            }
        }
    }

    /// Mirrored finite entries that cancel exactly are still dropped as the
    /// zero they are; the finiteness check does not change the drop test.
    #[test]
    fn cancelling_finite_mirror_pair_is_still_dropped() {
        let h: SparseColMat<usize, f64> = SparseColMat::try_new_from_triplets(
            2,
            2,
            &[
                Triplet::new(0, 0, 4.0),
                Triplet::new(0, 1, 1.0e-3),
                Triplet::new(1, 0, -1.0e-3),
                Triplet::new(1, 1, 5.0),
            ],
        )
        .expect("mirror pair");
        let upper = canonicalize_sparse_symmetric_upper(&h).expect("finite input");
        assert_eq!(upper.compute_nnz(), 2);
    }

    /// Every nonzero of a dense matrix is stored, however small (#2469), and so is a
    /// `NaN`, which the factorization then refuses.
    #[test]
    fn dense_to_sparse_leaves_out_only_exact_zeros() {
        let m = array![[4.0, f64::NAN, 0.0], [f64::NAN, 5.0, 1.0e-20], [0.0, 1.0e-20, 6.0]];
        let s = dense_to_sparse_symmetric_upper(&m);
        let (symbolic, values) = s.parts();
        assert_eq!(symbolic.col_ptr(), [0, 1, 3, 5]);
        assert_eq!(symbolic.row_idx(), [0, 0, 1, 1, 2]);
        assert!(values[1].is_nan());
        assert_eq!(values[3], 1.0e-20);
        assert!(factorize_sparse_spd(&s).is_err());
        assert!(SparseFactorPlan::new(&s).is_err());
    }

    /// The sum stores the union of both patterns and every diagonal entry, last in
    /// its column. It is canonical storage, so nothing rebuilds it.
    #[test]
    fn sum_of_upper_triangles_stores_the_whole_diagonal() {
        let a = array![[1.0, 2.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 7.0], [0.0, 0.0, 7.0, 3.0]];
        let b = array![[0.0, 0.0, 5.0, 0.0], [0.0, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, -7.0], [0.0, 0.0, -7.0, 1.0]];
        let sum = add_symmetric_upper(
            &dense_to_sparse_symmetric_upper(&a),
            &dense_to_sparse_symmetric_upper(&b),
        );
        assert_eq!(sum.symbolic().col_ptr(), [0, 1, 3, 5, 7]);
        assert_eq!(sum.symbolic().row_idx(), [0, 0, 1, 0, 2, 2, 3]);
        assert_eq!(sum.val(), [1.0, 2.0, 0.0, 5.0, 0.0, 0.0, 4.0]);
        let canonical = canonicalize_sparse_symmetric_upper(&sum).expect("finite sum");
        assert!(matches!(canonical, Cow::Borrowed(_)));
    }

    #[test]
    fn solve_sparse_spd_3x3_round_trip() {
        let a: Array2<f64> = array![[9.0, 3.0, 1.0], [3.0, 8.0, 2.0], [1.0, 2.0, 7.0]];
        let a_sparse = dense_to_sparse_symmetric_upper(&a);
        let factor = factorize_sparse_spd(&a_sparse).unwrap();
        for j in 0..3 {
            let mut ej = Array1::<f64>::zeros(3);
            ej[j] = 1.0;
            let col_j = solve_sparse_spd(&factor, &ej).unwrap();
            // A * x should equal ej.
            let ax = a.dot(&col_j);
            for i in 0..3 {
                approx_eq(ax[i], ej[i], 1e-12);
            }
        }
    }

    #[test]
    fn logdet_from_factor_matches_dense_logdet_diagonal() {
        // Diagonal matrix diag(4,9,16): log-det = log(4)+log(9)+log(16)
        let a: Array2<f64> = array![[4.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 16.0]];
        let a_sparse = dense_to_sparse_symmetric_upper(&a);
        let factor = factorize_sparse_spd(&a_sparse).unwrap();
        let logdet = logdet_from_factor(&factor).unwrap();
        let expected = 4.0_f64.ln() + 9.0_f64.ln() + 16.0_f64.ln();
        approx_eq(logdet, expected, 1e-12);
    }

    #[test]
    fn logdet_from_factor_matches_2x2_formula() {
        // A = [[4,2],[2,5]]; det(A) = 20-4 = 16; log-det = log(16)
        let a = array![[4.0, 2.0], [2.0, 5.0]];
        let a_sparse = dense_to_sparse_symmetric_upper(&a);
        let factor = factorize_sparse_spd(&a_sparse).unwrap();
        let logdet = logdet_from_factor(&factor).unwrap();
        approx_eq(logdet, 16.0_f64.ln(), 1e-12);
    }

    #[test]
    fn solve_sparse_spd_dimension_mismatch_returns_error() {
        let a = array![[4.0, 2.0], [2.0, 5.0]];
        let a_sparse = dense_to_sparse_symmetric_upper(&a);
        let factor = factorize_sparse_spd(&a_sparse).unwrap();
        let rhs = array![1.0, 2.0, 3.0]; // wrong length
        assert!(solve_sparse_spd(&factor, &rhs).is_err());
    }

    /// Eliminating a ring of `n` nodes adds `n − 3` entries in every order of
    /// smallest degree. The plan counts them before the factor exists.
    #[test]
    fn plan_counts_the_fill_of_the_factor() {
        let n = 8;
        let mut ring = Array2::<f64>::eye(n) * 3.0;
        for i in 0..n {
            ring[[i, (i + 1) % n]] = -1.0;
            ring[[(i + 1) % n, i]] = -1.0;
        }
        let ring = dense_to_sparse_symmetric_upper(&ring);
        let plan = SparseFactorPlan::new(&ring).unwrap();
        assert_eq!(plan.factor_nnz(), 2 * n + (n - 3));
        assert_eq!(factorize_simplicial(&ring).unwrap().l_values.len(), plan.factor_nnz());
        let inertia = plan.inertia().unwrap().unwrap();
        assert_eq!((inertia.negative, inertia.zero, inertia.positive), (0, 0, n));
    }

    #[test]
    fn takahashi_diagonal_matches_dense_inverse() {
        // 4x4 SPD matrix
        let h = array![
            [4.0, 0.2, 0.0, 0.0],
            [0.2, 3.0, 0.1, 0.0],
            [0.0, 0.1, 2.5, 0.3],
            [0.0, 0.0, 0.3, 2.0]
        ];
        let h_sparse = dense_to_sparse_symmetric_upper(&h);

        // Dense inverse for reference via column solves
        let chol = h.cholesky(Side::Lower).unwrap();
        let mut h_inv = Array2::<f64>::zeros((4, 4));
        for j in 0..4 {
            let mut rhs = Array1::<f64>::zeros(4);
            rhs[j] = 1.0;
            let col = chol.solvevec(&rhs);
            for i in 0..4 {
                h_inv[[i, j]] = col[i];
            }
        }

        let sfactor = factorize_simplicial(&h_sparse).unwrap();
        let taka = TakahashiInverse::compute(&sfactor).unwrap();
        let diag = taka.diagonal();

        // Diagonal of selected inverse should match dense inverse diagonal
        for i in 0..4 {
            approx_eq(diag[i], h_inv[[i, i]], 1e-10);
        }
    }

    #[test]
    fn takahashi_logdet_matches_dense() {
        let h = array![
            [4.0, 0.2, 0.0, 0.0],
            [0.2, 3.0, 0.1, 0.0],
            [0.0, 0.1, 2.5, 0.3],
            [0.0, 0.0, 0.3, 2.0]
        ];
        let h_sparse = dense_to_sparse_symmetric_upper(&h);

        // Genuinely DENSE reference: log det(H) = 2 · Σ_i log L_ii read off a
        // dense LLT (`FaerCholesky`), which shares no AMD ordering, no CSC
        // pattern and no logdet accumulator with the simplicial sparse
        // factorization under test. The previous "dense" baseline was
        // `factorize_sparse_spd` — a SECOND SPARSE factorization — so the test
        // compared the sparse path with itself and could not have detected a
        // shared logdet-accumulation defect.
        let chol = h.cholesky(Side::Lower).unwrap();
        let logdet_dense = 2.0 * chol.diag().iter().map(|l| l.ln()).sum::<f64>();

        let sfactor = factorize_simplicial(&h_sparse).unwrap();
        approx_eq(sfactor.logdet, logdet_dense, 1e-10);

        // Retain the original sparse-vs-sparse agreement as a secondary check:
        // it is weak as a reference but does pin the two sparse entry points
        // to each other.
        let existing = factorize_sparse_spd(&h_sparse).unwrap();
        approx_eq(existing.logdet, logdet_dense, 1e-10);
    }

    // ── solve_sparse_spdmulti / solve_sparse_spdmulti_rows ───────────────────

    #[test]
    fn solve_sparse_spdmulti_recovers_identity_inverse() {
        // A = diag(4,9): A^{-1} * A = I
        let a = array![[4.0, 0.0], [0.0, 9.0]];
        let a_sparse = dense_to_sparse_symmetric_upper(&a);
        let factor = factorize_sparse_spd(&a_sparse).unwrap();
        // Solve against the identity matrix
        let rhs = Array2::<f64>::eye(2);
        let inv = solve_sparse_spdmulti(&factor, &rhs).unwrap();
        approx_eq(inv[[0, 0]], 0.25, 1e-12);
        approx_eq(inv[[0, 1]], 0.0, 1e-12);
        approx_eq(inv[[1, 0]], 0.0, 1e-12);
        approx_eq(inv[[1, 1]], 1.0 / 9.0, 1e-12);
    }

    #[test]
    fn solve_sparse_spdmulti_3x3_matches_column_wise_solve() {
        let a: Array2<f64> = array![[9.0, 3.0, 1.0], [3.0, 8.0, 2.0], [1.0, 2.0, 7.0]];
        let a_sparse = dense_to_sparse_symmetric_upper(&a);
        let factor = factorize_sparse_spd(&a_sparse).unwrap();
        // multi-rhs: two distinct RHS vectors as columns
        let rhs = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
        let x = solve_sparse_spdmulti(&factor, &rhs).unwrap();
        // Each column of x should satisfy A*x_j = rhs_j
        for j in 0..2 {
            let xj = x.column(j);
            let ax = a.dot(&xj);
            for i in 0..3 {
                approx_eq(ax[i], rhs[[i, j]], 1e-11);
            }
        }
    }

    #[test]
    fn solve_sparse_spdmulti_rows_selects_subset_of_rows() {
        // A = [[4,2],[2,5]]; A^{-1} has known entries.
        let a = array![[4.0, 2.0], [2.0, 5.0]];
        let a_sparse = dense_to_sparse_symmetric_upper(&a);
        let factor = factorize_sparse_spd(&a_sparse).unwrap();
        // Solve against a 2x2 RHS, requesting only row 0..1 (first row only).
        let rhs = Array2::<f64>::eye(2);
        let row0 = solve_sparse_spdmulti_rows(&factor, &rhs, 0, 1).unwrap();
        // Should be a 1x2 matrix: first row of A^{-1}.
        // A^{-1} = (1/16)*[[5,-2],[-2,4]]
        assert_eq!(row0.dim(), (1, 2));
        approx_eq(row0[[0, 0]], 5.0 / 16.0, 1e-12);
        approx_eq(row0[[0, 1]], -2.0 / 16.0, 1e-12);
    }

    #[test]
    fn solve_sparse_spdmulti_diagonal_sum_matches_trace_of_partial_inverse() {
        // A = [[4,2],[2,5]]; A^{-1} diagonal = [5/16, 4/16] = [0.3125, 0.25].
        // diagonal_sum from row_start=0, rhs=I_2 sums diag(A^{-1})[0..2] = trace.
        let a = array![[4.0, 2.0], [2.0, 5.0]];
        let a_sparse = dense_to_sparse_symmetric_upper(&a);
        let factor = factorize_sparse_spd(&a_sparse).unwrap();
        let rhs = Array2::<f64>::eye(2);
        let diag_sum = solve_sparse_spdmulti_diagonal_sum(&factor, &rhs, 0).unwrap();
        // trace(A^{-1}) = 5/16 + 4/16 = 9/16
        approx_eq(diag_sum, 9.0 / 16.0, 1e-12);
    }

    #[test]
    fn takahashi_get_and_block_recover_off_pattern_inverse_entries() {
        let h = array![
            [4.0, 1.0, 0.0, 0.0],
            [1.0, 3.0, 1.0, 0.0],
            [0.0, 1.0, 2.5, 1.0],
            [0.0, 0.0, 1.0, 2.0]
        ];
        let h_sparse = dense_to_sparse_symmetric_upper(&h);

        let chol = h.cholesky(Side::Lower).unwrap();
        let mut h_inv = Array2::<f64>::zeros((4, 4));
        for j in 0..4 {
            let mut rhs = Array1::<f64>::zeros(4);
            rhs[j] = 1.0;
            let col = chol.solvevec(&rhs);
            for i in 0..4 {
                h_inv[[i, j]] = col[i];
            }
        }

        let sfactor = factorize_simplicial(&h_sparse).unwrap();
        let taka = TakahashiInverse::compute(&sfactor).unwrap();

        assert!(
            h_inv[[0, 2]].abs() > 1e-8,
            "reference off-pattern inverse entry should be nonzero"
        );
        approx_eq(taka.get(0, 2), h_inv[[0, 2]], 1e-10);

        let block = taka.block(0, 3);
        approx_eq(block[[0, 2]], h_inv[[0, 2]], 1e-10);
        approx_eq(block[[2, 0]], h_inv[[2, 0]], 1e-10);
    }

}
