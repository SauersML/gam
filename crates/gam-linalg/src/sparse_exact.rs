//! The Cholesky factor of a sparse symmetric matrix, stored as its upper triangle:
//! solves, log-determinant, inertia and the entries of the inverse on the factor's
//! pattern.

use crate::LinalgError;
use crate::faer_ndarray::SymmetricInertia;
use faer::Side;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::ldlt::factor::LdltRegularization;
use faer::linalg::cholesky::llt::factor::LltRegularization;
use faer::sparse::linalg::amd;
use faer::sparse::linalg::cholesky::simplicial;
use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use ndarray::{Array1, Array2, ArrayBase, ArrayView2, ArrayViewMut1, Data, Ix1, Ix2};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

macro_rules! bail_invalid_linalg {
    ($($arg:tt)*) => {
        return Err(LinalgError::InvalidInput(format!($($arg)*)))
    };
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

/// Refuses what is not the upper triangle of a finite square matrix with sorted columns, the one
/// form in which a symmetric matrix is stored here. Its zeros may be stored, so that the ordering
/// and the fill follow from the pattern alone.
fn require_upper_triangle(matrix: &SparseColMat<usize, f64>) -> Result<(), LinalgError> {
    if matrix.nrows() != matrix.ncols() {
        bail_invalid_linalg!(
            "a sparse symmetric matrix is square, not {} by {}",
            matrix.nrows(),
            matrix.ncols()
        );
    }
    for col in 0..matrix.ncols() {
        let entries = matrix.symbolic().col_range(col);
        let rows = &matrix.symbolic().row_idx()[entries.clone()];
        if !rows.is_sorted_by(|a, b| a < b) || rows.last().is_some_and(|&row| row > col) {
            bail_invalid_linalg!(
                "column {col} of a sparse symmetric matrix is not a sorted part of its upper triangle"
            );
        }
        let mut stored = rows.iter().zip(&matrix.val()[entries]);
        if let Some((row, value)) = stored.find(|(_, value)| !value.is_finite()) {
            bail_invalid_linalg!("entry ({row}, {col}) of a sparse symmetric matrix is {value}");
        }
    }
    Ok(())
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
    pub fn new(h_upper: &SparseColMat<usize, f64>) -> Result<Self, LinalgError> {
        require_upper_triangle(h_upper)?;
        let n = h_upper.ncols();
        if n == 0 {
            return Ok(Self {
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
        amd::order(
            &mut perm_fwd,
            &mut perm_inv,
            h_upper.symbolic(),
            amd::Control::default(),
            MemStack::new(&mut MemBuffer::new(amd::order_scratch::<usize>(n, a_nnz))),
        )
        .map_err(|_| LinalgError::SymbolicFactorizationFailed {
            stage: "fill-reducing ordering",
        })?;

        // SAFETY: on success `amd::order` has written a permutation of 0..n into the first and its
        // inverse into the second.
        let perm = unsafe { faer::perm::PermRef::new_unchecked(&perm_fwd, &perm_inv, n) };

        // 2. Permute to P A Pᵀ (upper-triangular, unsorted)
        let mut col_ptrs = vec![0usize; n + 1];
        let mut row_indices = vec![0usize; a_nnz];
        let mut values = vec![0.0f64; a_nnz];
        faer::sparse::utils::permute_self_adjoint_to_unsorted(
            &mut values,
            &mut col_ptrs,
            &mut row_indices,
            h_upper.as_ref(),
            perm,
            Side::Upper,
            Side::Upper,
            MemStack::new(&mut MemBuffer::new(
                faer::sparse::utils::permute_self_adjoint_scratch::<usize>(n),
            )),
        );
        let a_perm_upper = SparseColMat::<usize, f64>::new(
            // SAFETY: from a valid pattern and permutation, that call writes n + 1 increasing
            // column pointers into `row_indices` and row indices below n, all that this type
            // requires. The columns are not sorted, which the symbolic factorization accepts.
            unsafe { SymbolicSparseColMat::new_unchecked(n, n, col_ptrs, None, row_indices) },
            values,
        );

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
        Ok(Self { perm_inv, a_perm_upper, etree, col_counts })
    }

    /// `nnz(L)`, the diagonal included.
    pub fn factor_nnz(&self) -> usize {
        self.col_counts.iter().sum()
    }

    /// The sparsity structure of `L`.
    fn symbolic(&self) -> Result<simplicial::SymbolicSimplicialCholesky<usize>, LinalgError> {
        let n = self.col_counts.len();
        // SAFETY: `etree` was filled by `prefactorize_symbolic_cholesky` in `new` for this very
        // matrix and never written since.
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

    /// `P H Pᵀ = L Lᵀ`.
    ///
    /// The numeric factorization and the solves take no degree of parallelism, so their bits do
    /// not depend on the pool (#2627).
    fn factorize(self) -> Result<Factor, LinalgError> {
        let n = self.col_counts.len();
        if n == 0 {
            return Ok(Factor {
                col_ptr: vec![0],
                row_idx: Vec::new(),
                values: Vec::new(),
                perm_inv: Vec::new(),
                logdet: 0.0,
            });
        }
        let symbolic = self.symbolic()?;
        let not_definite =
            || LinalgError::HessianNotPositiveDefinite { min_eigenvalue: f64::NAN };
        let mut values = vec![0.0f64; symbolic.len_val()];
        simplicial::factorize_simplicial_numeric_llt::<usize, f64>(
            &mut values,
            self.a_perm_upper.as_ref(),
            LltRegularization::default(),
            &symbolic,
            MemStack::new(&mut MemBuffer::new(
                simplicial::factorize_simplicial_numeric_llt_scratch::<usize, f64>(n),
            )),
        )
        .map_err(|_| not_definite())?;
        let col_ptr = symbolic.col_ptr().to_vec();
        let mut logdet = 0.0f64;
        for &start in &col_ptr[..n] {
            let root = values[start];
            if !(root.is_finite() && root > 0.0) {
                return Err(not_definite());
            }
            logdet += root.ln();
        }
        Ok(Factor {
            col_ptr,
            row_idx: symbolic.row_idx().to_vec(),
            values,
            perm_inv: self.perm_inv,
            logdet: 2.0 * logdet,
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
    pub fn inertia(&self) -> Result<Option<SymmetricInertia>, LinalgError> {
        let n = self.col_counts.len();
        let mut inertia = SymmetricInertia::default();
        if n == 0 {
            return Ok(Some(inertia));
        }
        let symbolic = self.symbolic()?;
        let mut l_values = vec![0.0f64; symbolic.len_val()];
        if simplicial::factorize_simplicial_numeric_ldlt::<usize, f64>(
            &mut l_values,
            self.a_perm_upper.as_ref(),
            LdltRegularization::default(),
            &symbolic,
            MemStack::new(&mut MemBuffer::new(
                simplicial::factorize_simplicial_numeric_ldlt_scratch::<usize, f64>(n),
            )),
        )
        .is_err()
        {
            return Ok(None);
        }
        // Each column of `L` stores its pivot `D_jj` first, in place of the unit diagonal.
        let mut lower_frobenius_sq = 0.0_f64;
        let mut pivot_norm = 0.0_f64;
        for column in symbolic.col_ptr().windows(2) {
            let pivot = l_values[column[0]];
            if !pivot.is_finite() {
                return Ok(None);
            }
            inertia.count(pivot);
            pivot_norm = pivot_norm.max(pivot.abs());
            lower_frobenius_sq += 1.0;
            for value in &l_values[column[0] + 1..column[1]] {
                lower_frobenius_sq += value * value;
            }
        }
        inertia.factor_magnitude = lower_frobenius_sq * pivot_norm;
        Ok(Some(inertia))
    }
}

/// `L` of `P H Pᵀ = L Lᵀ` by columns, each with its diagonal entry first.
struct Factor {
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    values: Vec<f64>,
    /// The place of each original coordinate in the factor's order.
    perm_inv: Vec<usize>,
    /// `log|H|`.
    logdet: f64,
}

impl Factor {
    fn dim(&self) -> usize {
        self.perm_inv.len()
    }

    /// `x ← (L Lᵀ)⁻¹ x` in the factor's order.
    fn solve_permuted(&self, x: &mut [f64]) {
        for j in 0..self.dim() {
            let start = self.col_ptr[j];
            x[j] /= self.values[start];
            let pivot = x[j];
            for idx in start + 1..self.col_ptr[j + 1] {
                x[self.row_idx[idx]] -= self.values[idx] * pivot;
            }
        }
        for j in (0..self.dim()).rev() {
            let start = self.col_ptr[j];
            let mut sum = x[j];
            for idx in start + 1..self.col_ptr[j + 1] {
                sum -= self.values[idx] * x[self.row_idx[idx]];
            }
            x[j] = sum / self.values[start];
        }
    }

    /// `x ← H⁻¹ x`.
    fn solve_in_place(&self, mut x: ArrayViewMut1<'_, f64>) -> Result<(), LinalgError> {
        if x.len() != self.dim() {
            bail_invalid_linalg!(
                "a sparse factor of dimension {} cannot solve for {} rows",
                self.dim(),
                x.len()
            );
        }
        let mut permuted = vec![0.0; self.dim()];
        for (value, &place) in x.iter().zip(&self.perm_inv) {
            permuted[place] = *value;
        }
        self.solve_permuted(&mut permuted);
        for (value, &place) in x.iter_mut().zip(&self.perm_inv) {
            *value = permuted[place];
        }
        if x.iter().any(|value| !value.is_finite()) {
            bail_invalid_linalg!("sparse SPD solve produced non-finite values");
        }
        Ok(())
    }
}

#[derive(Clone)]
pub struct SparseExactFactor {
    factor: Arc<Factor>,
}

/// Factors a symmetric matrix stored as its sorted upper triangle.
pub fn factorize_sparse_spd(
    h_upper: &SparseColMat<usize, f64>,
) -> Result<SparseExactFactor, LinalgError> {
    let factor = SparseFactorPlan::new(h_upper)?.factorize()?;
    Ok(SparseExactFactor { factor: Arc::new(factor) })
}

/// [`factorize_sparse_spd`] of a matrix whose every pivot is told from zero, the sparse
/// arm of [`crate::matrix::SymmetricMatrix::factorize`] (gam#3696).
pub fn factorize_sparse_spd_certified(
    h_upper: &SparseColMat<usize, f64>,
) -> Result<SparseExactFactor, LinalgError> {
    let factored = factorize_sparse_spd(h_upper)?;
    let factor = &*factored.factor;
    // A pivot is a dot product of at most n terms and a subtraction: at most 2n rounded
    // operations, hence Wilkinson's gamma_(2n). The backward error is componentwise, so a pivot is
    // roundoff only relative to its OWN row's diagonal.
    let gamma = crate::roundoff::accumulation_growth(2 * factor.dim());
    for col in 0..factor.dim() {
        let entries = h_upper.symbolic().col_range(col);
        let diagonal = entries
            .last()
            .filter(|&last| h_upper.symbolic().row_idx()[last] == col)
            .map_or(0.0, |last| h_upper.val()[last]);
        let root = factor.values[factor.col_ptr[factor.perm_inv[col]]];
        if root * root <= gamma * diagonal {
            // The operator this factors is the PENALIZED Hessian on every production
            // route that reaches here, so a pivot that does not clear the accumulated
            // rounding is a fact about the current smoothing strength (#4468).
            return Err(LinalgError::PenalizedPivotUnresolvedAtRho {
                context: "sparse exact penalized Cholesky",
            });
        }
    }
    Ok(factored)
}

pub fn solve_sparse_spd<S: Data<Elem = f64>>(
    factor: &SparseExactFactor,
    rhs: &ArrayBase<S, Ix1>,
) -> Result<Array1<f64>, LinalgError> {
    let mut solved = rhs.to_owned();
    factor.factor.solve_in_place(solved.view_mut())?;
    Ok(solved)
}

pub fn solve_sparse_spdmulti<S: Data<Elem = f64>>(
    factor: &SparseExactFactor,
    rhs: &ArrayBase<S, Ix2>,
) -> Result<Array2<f64>, LinalgError> {
    let mut solved = rhs.to_owned();
    for column in solved.columns_mut() {
        factor.factor.solve_in_place(column)?;
    }
    Ok(solved)
}

impl crate::matrix::FactorizedSystem for SparseExactFactor {
    fn solve(&self, rhs: &Array1<f64>) -> Result<Array1<f64>, String> {
        solve_sparse_spd(self, rhs).map_err(|e| e.to_string())
    }

    fn solvemulti(&self, rhs: &Array2<f64>) -> Result<Array2<f64>, String> {
        solve_sparse_spdmulti(self, rhs).map_err(|e| e.to_string())
    }

    fn logdet(&self) -> f64 {
        self.factor.logdet
    }
}

impl SparseExactFactor {
    /// `log|H|`.
    pub fn logdet(&self) -> f64 {
        self.factor.logdet
    }

    /// Stored nonzeros of the Cholesky factor `L`, which fixes the cost of
    /// one triangular solve pair (`≈ 4·nnz(L)` flops).
    pub fn factor_nnz(&self) -> usize {
        self.factor.values.len()
    }

    /// The most stored entries in any one row of `L`. The recurrence for
    /// `L_ij` (`j ≤ i`) sums `L_ik·L_jk` over `k < j`, and a product is nonzero
    /// only where row `j` of `L` stores `k`, so no inner product the numeric
    /// factorization forms has more terms than this. It is the length the
    /// factor's componentwise backward error is charged at.
    pub fn factor_max_row_nnz(&self) -> usize {
        let mut counts = vec![0usize; self.factor.dim()];
        for &row in &self.factor.row_idx {
            counts[row] += 1;
        }
        counts.into_iter().max().unwrap_or(0)
    }

    /// Multiply-adds of the Takahashi recurrence on this factor: every pair of
    /// off-diagonal rows in a column of `L` costs one, so this is
    /// `Σ_j c_j²` over the off-diagonal counts `c_j`, the same order as the
    /// numeric factorization itself.
    pub fn selected_inverse_flops(&self) -> usize {
        self.factor.col_ptr.windows(2).map(|w| (w[1] - w[0] - 1).pow(2)).sum()
    }

    /// `H⁻¹` on the filled pattern of this factor (see [`TakahashiInverse`]).
    pub fn selected_inverse(&self) -> Result<TakahashiInverse, LinalgError> {
        TakahashiInverse::new(Arc::clone(&self.factor))
    }

    /// `H = Pᵀ L Lᵀ P` as a dense matrix.
    pub fn assemble_dense(&self) -> Array2<f64> {
        let factor = &*self.factor;
        let mut permuted = Array2::<f64>::zeros((factor.dim(), factor.dim()));
        for column in factor.col_ptr.windows(2) {
            for left in column[0]..column[1] {
                for right in column[0]..column[1] {
                    permuted[[factor.row_idx[left], factor.row_idx[right]]] +=
                        factor.values[left] * factor.values[right];
                }
            }
        }
        let place = &factor.perm_inv;
        Array2::from_shape_fn(permuted.dim(), |(i, j)| permuted[[place[i], place[j]]])
    }
}

/// `H⁻¹` on the pattern of the Cholesky factor of `H`, by the Takahashi recurrence. An entry
/// outside the pattern comes from a column solve against the same factor, which is kept.
pub struct TakahashiInverse {
    factor: Arc<Factor>,
    /// The lower triangle of `Z = P H⁻¹ Pᵀ`, on the pattern of `L`.
    values: Vec<f64>,
    solved_columns: Mutex<BTreeMap<usize, Arc<Vec<f64>>>>,
}

impl TakahashiInverse {
    fn new(factor: Arc<Factor>) -> Result<Self, LinalgError> {
        let (col_ptr, row_idx, l) = (&factor.col_ptr, &factor.row_idx, &factor.values);
        let mut z = vec![0.0f64; l.len()];
        let mut sums: Vec<f64> = Vec::new();
        for j in (0..factor.dim()).rev() {
            let (start, end) = (col_ptr[j], col_ptr[j + 1]);
            let (rows, below) = (&row_idx[start + 1..end], &l[start + 1..end]);
            // `Σ_k L_kj·Z_ik` for each row `i` of column `j`. The rows of a column of `L` below `k`
            // are rows of column `k` as well, so one pass over column `k` has every `Z_ik` with
            // `i ≥ k`, and each serves the two sums of its pair.
            sums.clear();
            sums.resize(rows.len(), 0.0);
            for (a, &k) in rows.iter().enumerate() {
                let mut at = col_ptr[k];
                for (b, &i) in rows.iter().enumerate().skip(a) {
                    if row_idx[at] != i {
                        at += row_idx[at..col_ptr[k + 1]].partition_point(|&row| row < i);
                    }
                    sums[b] += below[a] * z[at];
                    if b > a {
                        sums[a] += below[b] * z[at];
                    }
                    at += 1;
                }
            }
            let mut correction = 0.0;
            for (at, sum) in sums.iter().enumerate() {
                let value = -sum / l[start];
                z[start + 1 + at] = value;
                correction += below[at] * value;
            }
            z[start] = (1.0 / l[start] - correction) / l[start];
        }
        if z.iter().any(|value| !value.is_finite()) {
            bail_invalid_linalg!("Takahashi selected inverse produced non-finite entries");
        }
        Ok(Self { factor, values: z, solved_columns: Mutex::new(BTreeMap::new()) })
    }

    /// `(H⁻¹)_ij`.
    pub fn get(&self, i: usize, j: usize) -> f64 {
        let places = (self.factor.perm_inv[i], self.factor.perm_inv[j]);
        let (row, col) = (places.0.max(places.1), places.0.min(places.1));
        let entries = self.factor.col_ptr[col]..self.factor.col_ptr[col + 1];
        match self.factor.row_idx[entries.clone()].binary_search(&row) {
            Ok(at) => self.values[entries.start + at],
            Err(_) => self.solved_column(col)[row],
        }
    }

    /// Column `col` of `Z`.
    fn solved_column(&self, col: usize) -> Arc<Vec<f64>> {
        const POISONED: &str = "a thread that held the solved columns panicked";
        if let Some(column) = self.solved_columns.lock().expect(POISONED).get(&col) {
            return Arc::clone(column);
        }
        let mut column = vec![0.0f64; self.factor.dim()];
        column[col] = 1.0;
        self.factor.solve_permuted(&mut column);
        let mut solved = self.solved_columns.lock().expect(POISONED);
        solved.entry(col).or_insert_with(|| Arc::new(column)).clone()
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::faer_ndarray::FaerCholesky;
    use crate::roundoff::accumulation_growth;
    use ndarray::array;

    fn largest(a: &Array2<f64>) -> f64 {
        a.iter().fold(0.0, |largest, value| largest.max(value.abs()))
    }

    /// Ring, chain with two dense columns (levels beside smooth terms) and a grid in three
    /// dimensions: little, structured and much fill.
    fn matrices() -> Vec<Array2<f64>> {
        let ring = Array2::from_shape_fn((8, 8), |(i, j)| match (i + 8 - j) % 8 {
            0 => 3.0,
            1 | 7 => -1.0,
            _ => 0.0,
        });
        let levels = Array2::from_shape_fn((14, 14), |(i, j)| match (i.min(j), i.max(j)) {
            (i, j) if i == j => 9.0 + i as f64 * 0.25,
            (i, j) if j >= 12 => 0.5 + ((3 * i + j) as f64).sin(),
            _ => 0.0,
        });
        let node = |i: usize| [i / 25, i / 5 % 5, i % 5];
        let grid = Array2::from_shape_fn((125, 125), |(i, j)| {
            match node(i).iter().zip(node(j)).map(|(a, b)| a.abs_diff(b)).sum::<usize>() {
                0 => 6.1,
                1 => -1.0,
                _ => 0.0,
            }
        });
        vec![ring, levels, grid]
    }

    /// The solves, the log-determinant, the matrix itself and every entry of the inverse, on the
    /// pattern of the factor and beside it, against the dense factor.
    #[test]
    fn a_sparse_factor_agrees_with_the_dense_one() {
        for h in matrices() {
            let n = h.nrows();
            let factor = factorize_sparse_spd_certified(&dense_to_sparse_symmetric_upper(&h))
                .expect("definite");
            let dense = h.cholesky(Side::Lower).expect("definite");
            let inverse = dense.solve_mat(&Array2::eye(n));
            // The condition numbers are below 100.
            let near = 100.0 * accumulation_growth(4 * n) * largest(&inverse);
            let rebuilt = largest(&(factor.assemble_dense() - &h));
            assert!(rebuilt <= accumulation_growth(2 * n + 1) * largest(&h));
            let expected: f64 = 2.0 * dense.diag().iter().map(|root| root.ln()).sum::<f64>();
            let moved = (factor.logdet() - expected).abs();
            assert!(moved <= n as f64 * 100.0 * accumulation_growth(4 * n));
            let solved = solve_sparse_spdmulti(&factor, &Array2::eye(n)).expect("solve");
            assert!(largest(&(&solved - &inverse)) <= near);
            let selected = factor.selected_inverse().expect("selected inverse");
            assert!(selected.values.len() < n * (n + 1) / 2, "nothing is beside the pattern");
            let entries = Array2::from_shape_fn((n, n), |(i, j)| selected.get(i, j));
            assert!(largest(&(&entries - &inverse)) <= near);
            assert_eq!(entries, entries.t());

            // A root with one entry per row on the first levels, and one full row.
            let mut root = Array2::<f64>::zeros((3, 4));
            (root[[0, 2]], root[[1, 0]]) = (0.7, 1.3);
            root.row_mut(2).assign(&array![0.6, -0.4, 0.2, 0.9]);
            let block = inverse.slice(ndarray::s![2..6, 2..6]);
            let trace = root.dot(&block).dot(&root.t()).diag().sum();
            assert!((selected.trace_root_gram(root.view(), 2) - trace).abs() <= 10.0 * near);

            let rhs = Array1::from_shape_fn(n, |i| (i % 13) as f64 - 6.0);
            let one = solve_sparse_spd(&factor, &rhs).expect("solve");
            let many = solve_sparse_spdmulti(&factor, &rhs.view().insert_axis(ndarray::Axis(1)));
            assert_eq!(one, many.expect("solve").column(0));
            assert!(solve_sparse_spd(&factor, &Array1::zeros(n + 1)).is_err());
        }
    }

    /// Eliminating a ring of `n` nodes adds `n − 3` entries in every order of smallest degree,
    /// which the plan counts before the factor exists.
    #[test]
    fn a_plan_counts_the_fill_and_the_signs() {
        let ring = matrices().swap_remove(0);
        let upper = dense_to_sparse_symmetric_upper(&ring);
        let plan = SparseFactorPlan::new(&upper).expect("plan");
        assert_eq!(plan.factor_nnz(), 2 * 8 + (8 - 3));
        assert_eq!(factorize_sparse_spd(&upper).expect("definite").factor_nnz(), 21);
        // The eigenvalues of the ring are 3 − 2·cos(2πk/8), so three of them lie below 2.5.
        for (shift, below) in [(0.0, 0), (2.5, 3), (6.0, 8)] {
            let shifted = &ring - &(Array2::<f64>::eye(8) * shift);
            let shifted = dense_to_sparse_symmetric_upper(&shifted);
            let plan = SparseFactorPlan::new(&shifted).expect("plan");
            let inertia = plan.inertia().expect("pattern").expect("no zero pivot");
            let signs = (inertia.negative, inertia.zero, inertia.positive);
            assert_eq!(signs, (below, 0, 8 - below));
        }
    }

    /// Only exact zeros are left out (#2469), a sum stores its whole diagonal, and what is not a
    /// finite sorted upper triangle has no factor and no plan. A tiny entry is part of the matrix.
    #[test]
    fn a_symmetric_matrix_is_stored_as_its_upper_triangle() {
        let symmetric = |entries: &[(usize, usize, f64)]| {
            let mut matrix = Array2::<f64>::zeros((4, 4));
            for &(row, col, value) in entries {
                (matrix[[row, col]], matrix[[col, row]]) = (value, value);
            }
            dense_to_sparse_symmetric_upper(&matrix)
        };
        let sum = add_symmetric_upper(
            &symmetric(&[(0, 0, 1.0), (0, 1, 2.0), (2, 3, 7.0), (3, 3, 3.0)]),
            &symmetric(&[(0, 2, 5.0), (2, 3, -7.0), (3, 3, 1.0)]),
        );
        assert_eq!(sum.symbolic().col_ptr(), [0, 1, 3, 5, 7]);
        assert_eq!(sum.symbolic().row_idx(), [0, 0, 1, 0, 2, 2, 3]);
        assert_eq!(sum.val(), [1.0, 2.0, 0.0, 5.0, 0.0, 0.0, 4.0]);
        assert!(require_upper_triangle(&sum).is_ok());

        let tiny = 5.0e-20;
        let stored = dense_to_sparse_symmetric_upper(&array![[1.0, tiny], [tiny, 1.0]]);
        let factor = factorize_sparse_spd_certified(&stored).expect("definite");
        assert_eq!(solve_sparse_spd(&factor, &array![0.0, 1.0]).expect("solve")[0], -tiny);

        let pair = |rows: &[usize], ends: [usize; 3], values: &[f64]| {
            let pattern = SymbolicSparseColMat::new_checked(2, 2, ends.to_vec(), None, rows.to_vec());
            SparseColMat::new(pattern, values.to_vec())
        };
        for refused in [
            pair(&[0, 1, 0, 1], [0, 2, 4], &[4.0, 1.0, 1.0, 5.0]),
            pair(&[0, 0, 1], [0, 1, 3], &[4.0, f64::NAN, 5.0]),
            pair(&[0, 1], [0, 1, 2], &[f64::INFINITY, 5.0]),
        ] {
            assert!(factorize_sparse_spd(&refused).is_err());
            assert!(SparseFactorPlan::new(&refused).is_err());
        }
    }
}
