//! LAML/REML spectral operators from a root of `H = XᵀWX + S_λ`.
//! The root SVD supplies the value, inverse and derivative kernels together.
//! Updating only the scalar log determinant leaves outer Newton derivatives
//! with the assembled matrix's condition-dependent error (#2834).
//!
//! # Why the assembled matrix cannot answer this
//!
//! `H` is a sum of squares. Every backward-stable factorization of the
//! ASSEMBLED matrix — `eigh` and Cholesky alike — perturbs it by `O(ε‖H‖)`,
//! which moves `log|H| = Σ log σ_i` by `O(ε‖H‖·tr(H⁻¹)) = O(ε·κ(H))`. The
//! outer smoothing search drives `κ(H)` to whatever `λ_max/λ_min` it needs: on
//! `y ~ s(pc1,k=5) + s(pc2,k=5)` (binomial/logit, `bench/datasets/prostate.csv`)
//! it reaches `σ_max = 6.2e11` against `σ_min = 0.163`, and `log|H|` then
//! scatters by `6.6e-4` across evaluations at BIT-IDENTICAL `rho` — `σ_max` is
//! constant to every printed digit while `σ_min` moves by `6.2e-4` relative,
//! which is `ε·κ` exactly. The outer criterion's own relative cost floor there
//! is `1.8e-5`, so the line search is asked to resolve a decrease 15x smaller
//! than the noise on the function, reports `StepSizeTooSmall`, and the fit is
//! refused for non-stationarity at an interior PSD minimum (#2644).
//!
//! Perturbing a ROOT instead is a different error law. For `H = BᵀB`, a
//! backward error `‖ΔB‖ = O(ε‖B‖)` moves each singular value by
//! `Δσ_i(B) = O(ε·σ_max(B))`, so
//! `Δ log|H| = 2 Σ Δσ_i/σ_i = O(ε·σ_max(B)/σ_min(B)) = O(ε·√κ(H))`.
//! On the fixture above that is `2.2e-16 · 1.6e6 / 0.4 ≈ 9e-10` instead of
//! `6.6e-4`.
//!
//! # Why the root has to come from the rows
//!
//! `G = XᵀWX` cannot be recovered from `H` by subtracting the (exactly known)
//! penalty: `H` was already rounded when it was assembled, so `H − S_λ`
//! returns `G` with `O(ε‖H‖)` ABSOLUTE error — `1.4e-4` against a `‖G‖` of
//! `105` on the fixture above, i.e. `1.3e-6` relative, which reproduces the
//! same `O(ε·κ)` in the log-determinant. The information is destroyed at
//! assembly. So the data half of the root is built from `√W·X` directly, and
//! the penalty half from the per-component roots the penalties already carry.
//!
//! # What this refuses to do
//!
//! Everything here is a strict upgrade or nothing: every branch that cannot
//! establish that it is pricing the SAME `H` returns `None` and the caller
//! keeps the assembled value. In particular it declines on
//!
//! * any negative weight (the observed information of a non-canonical link has
//!   no real root),
//! * a reconstruction `‖(G + S_λ) − H‖` above roundoff (a Firth term, an
//!   active-constraint projection, or a frame mismatch — anything that means
//!   the caller's `H` is not the matrix assembled here),
//! * a disagreement with the assembled log-determinant larger than the
//!   assembled route's OWN error bound `p·ε·σ_max·tr(H⁻¹)` (the correction
//!   must be explicable as that route's error, not as a different quantity).
//!
//! The gate that decides whether to pay for it at all is the same
//! `√EPSILON` envelope the outer value-agreement audit is derived from
//! (`rho_optimizer::run::outer_value_agreement_bound`): pay when the assembled
//! route's error bound `p·ε·σ_max·tr(H⁻¹)` exceeds `√ε·(1+|log|H||)`, i.e. exactly when
//! the criterion cannot be reproduced to the tolerance its own consumers apply.

use gam_linalg::faer_ndarray::{FaerSvd, householder_r};
use gam_linalg::matrix::{DesignMatrix, SparseDesignMatrix};
use gam_linalg::pairwise_reduce::{
    deterministic_try_block_fold_by_work, par_deterministic_try_block_fold_by_work,
};
use gam_runtime::resource::MemoryGovernor;
use ndarray::{Array1, Array2, ArrayView1, ArrayViewMut2, ShapeBuilder, s};
use std::collections::BTreeSet;

use super::reml_outer_engine::{DenseSpectralOperator, HessianRoot, PseudoLogdetMode};
use gam_terms::construction::CanonicalPenalty;

/// The ingredients of `H = XᵀWX + Σ_k λ_k S_k`, in one frame.
/// Penalties must be the applied split-projected penalties used by the fit.
pub(crate) struct HessianRootInputs<'a> {
    pub design: &'a DesignMatrix,
    pub weights: ArrayView1<'a, f64>,
    pub penalties: &'a [CanonicalPenalty],
    pub lambdas: &'a [f64],
    /// Where the data half of the root is kept between evaluations on the
    /// same `design`, or `None` to form it afresh.
    pub data_root: Option<&'a DataRootCache>,
}

/// The data half of the root, `R_G` with `R_GᵀR_G = XᵀWX`, together with the
/// weights it was formed at.
///
/// `R_G` depends only on the design and the weights, never on `λ`. When the
/// weights repeat bit for bit across outer evaluations (Gaussian identity,
/// whose working weights are the prior weights), the Gram and its
/// eigendecomposition would be recomputed identically on every one of them.
pub(crate) struct DataRoot {
    weights: Array1<f64>,
    rows: Vec<Array1<f64>>,
    /// `‖(√W·X)_{:j}‖`, per column: the scale of both the caller's Gram formation error and the
    /// root's own backward error on column `j`.
    column_norms: Array1<f64>,
    /// The rows the root was formed from, `n`, which sets the Gram's accumulation length.
    source_rows: usize,
}

/// One design's memoized data root. It is keyed on the weights alone, so the
/// owner must clear it whenever the design it borrows is replaced.
#[derive(Default)]
pub(crate) struct DataRootCache(std::sync::Mutex<Option<std::sync::Arc<DataRoot>>>);

impl DataRootCache {
    pub(crate) fn clear(&self) {
        *self.0.lock().expect("data-root cache lock poisoned") = None;
    }

    fn lookup(&self, weights: ArrayView1<'_, f64>) -> Option<std::sync::Arc<DataRoot>> {
        let guard = self.0.lock().expect("data-root cache lock poisoned");
        guard
            .as_ref()
            .filter(|root| {
                root.weights.len() == weights.len()
                    && root
                        .weights
                        .iter()
                        .zip(weights.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits())
            })
            .map(std::sync::Arc::clone)
    }

    fn store(&self, root: std::sync::Arc<DataRoot>) {
        *self.0.lock().expect("data-root cache lock poisoned") = Some(root);
    }
}

/// `R_G` for `inputs`, served from `inputs.data_root` when it holds the root
/// for these exact weights. The lock is never held while the root is formed.
///
/// `R_G` is the triangular factor of a Householder QR of `√W·X`. Each block of the design's
/// rows is factored on its own and the factors are combined in pairs (`R ← qr([R_a; R_b])`) on
/// a tree that depends on the row count alone, so the design is streamed and never densified,
/// the blocks run in parallel as far as `governor` has the memory for them, and the root
/// depends neither on the thread count nor on the memory. The rows of a sparse design are taken
/// in the order of their rarest columns and factored on the columns they touch. It is
/// NOT a root of the formed Gram `XᵀWX`: forming the Gram costs `γ_n·‖x_i‖‖x_j‖` of absolute
/// error in every entry, and a design whose columns are nearly collinear (a Matérn basis at a
/// length scale beyond the data's range) has data curvature far below that. On the cycle-68
/// Matérn fixture (`n = 300`, `p = 14`, `‖XᵀX‖ = 300`) the Gram's six smallest modes lay between
/// `1e-12` and `1e-10`, under its `≈ 2e-11` formation error. The Gram root truncated them at
/// `100·p·ε·max` and priced `H` there as the penalty alone, while the outer ψ-gradient
/// differentiated the full `XᵀX + S_λ`: the analytic `½tr(H⁻¹∂H/∂ψ)` read `105.4` against the
/// criterion's own central difference `20.7`, and the iso-κ search stalled. QR is backward
/// stable on the rows, `R = Q̃ᵀ(√W·X + ΔB)` with `‖Δb_j‖ ≤ γ·‖b_j‖`, so each singular value of
/// the stacked root carries `O(ε·σ_max)` absolute error instead of the Gram's `O(ε·σ_max²)`.
fn data_root_rows(
    inputs: &HessianRootInputs<'_>,
    governor: &MemoryGovernor,
) -> Result<std::sync::Arc<DataRoot>, String> {
    if let Some(cached) = inputs.data_root.and_then(|cache| cache.lookup(inputs.weights)) {
        return Ok(cached);
    }
    let (r, column_sq) = weighted_row_root(inputs.design, inputs.weights, None, governor)?;
    let root = std::sync::Arc::new(DataRoot {
        weights: inputs.weights.to_owned(),
        rows: r.rows().into_iter().map(|row| row.to_owned()).collect(),
        column_norms: column_sq.mapv(f64::sqrt),
        source_rows: inputs.design.nrows(),
    });
    if let Some(cache) = inputs.data_root {
        cache.store(std::sync::Arc::clone(&root));
    }
    Ok(root)
}

/// The rows of a design with `p` columns that `weighted_row_root` factors at a time.
fn row_block(p: usize) -> usize {
    (4 * p).max(1024)
}

/// How far the rounding of the root's data rows can move `log|H|`.
///
/// Each Householder QR of an `m × p` block moves column `j` by at most `γ_(mp)·‖b_j‖` (Higham,
/// Theorem 19.4), and the tree of `weighted_row_root` applies one to a block of rows and one to
/// `2p` rows on each level above, on `p` columns or fewer. To first order
/// `Δ log|H| = 2·tr(B⁺ΔB)`. Row `j` of `B⁺` has the length `(H⁻¹)_jj^½`, given as `spread`, so that
/// is at most `2γ·Σ_j ‖b_j‖·(H⁻¹)_jj^½`, whatever the columns' units.
pub(crate) fn rows_logdet_error(
    column_norms: &Array1<f64>,
    source_rows: usize,
    spread: &Array1<f64>,
) -> f64 {
    let p = column_norms.len();
    let block = row_block(p);
    let levels = source_rows.div_ceil(block).next_power_of_two().ilog2() as usize;
    let growth = gam_math::roundoff::accumulation_growth(
        source_rows.min(block).max(1) * p + levels * 2 * p * p,
    );
    2.0 * growth * column_norms.dot(spread)
}

fn ascending(columns: impl Iterator<Item = usize>) -> Vec<usize> {
    columns.collect::<BTreeSet<_>>().into_iter().collect()
}

/// The rows of a sparse design, those with the same rarest column together: they share most of
/// their other columns too, as the rows of one group or of one stretch of a spline do.
fn rows_by_rarest_column(design: &SparseDesignMatrix) -> Vec<usize> {
    let stored = |column: usize| design.symbolic().col_range(column).len();
    let mut rows: Vec<usize> = (0..design.nrows()).collect();
    rows.sort_by_cached_key(|&row| {
        design.stored_row(row).0.iter().copied().min_by_key(|&column| stored(column))
    });
    rows
}

/// The triangular factor of some rows on the columns they touch, and the squared lengths of all
/// columns.
struct RowFactor {
    columns: Vec<usize>,
    upper: Array2<f64>,
    column_sq: Array1<f64>,
}

impl RowFactor {
    /// Writes the factor into the zeros `out`, whose columns are `columns`.
    fn write_on(&self, columns: &[usize], mut out: ArrayViewMut2<'_, f64>) {
        for (&column, values) in self.columns.iter().zip(self.upper.columns()) {
            out.column_mut(columns.partition_point(|&other| other < column)).assign(&values);
        }
    }
}

/// The triangular factor of `√W·X`, or of `√W·[X z]` with a response `z`, and the squared lengths
/// of its columns (see `data_root_rows`).
pub(crate) fn weighted_row_root(
    design: &DesignMatrix,
    weights: ArrayView1<'_, f64>,
    response: Option<ArrayView1<'_, f64>>,
    governor: &MemoryGovernor,
) -> Result<(Array2<f64>, Array1<f64>), String> {
    let n = design.nrows();
    let of_design = design.ncols();
    let p = of_design + usize::from(response.is_some());
    if weights.len() != n || response.is_some_and(|z| z.len() != n) {
        return Err(format!("{} weights against {n} design rows", weights.len()));
    }
    if weights.iter().any(|w| !(w.is_finite() && *w >= 0.0)) {
        return Err("the weights are not all finite and non-negative, so √W·X does not exist".to_string());
    }
    // The block's size is a memory choice, not a numerical one: every step of the tree is the
    // same backward-stable QR.
    let block_rows = row_block(p);
    let sparse = design.as_sparse().map(|sparse| (sparse, rows_by_rarest_column(sparse)));
    let factor_blocks = |blocks: std::ops::Range<usize>| -> Result<RowFactor, String> {
        let range = blocks.start * block_rows..(blocks.end * block_rows).min(n);
        let (rows, mut columns, mut block) = match &sparse {
            Some((design, order)) => {
                let rows = order[range].to_vec();
                let stored = rows.iter().flat_map(|&row| design.stored_row(row).0);
                let columns = ascending(stored.copied());
                let width = columns.len() + p - of_design;
                let mut block = Array2::zeros((rows.len(), width).f());
                for (mut out, &row) in block.rows_mut().into_iter().zip(&rows) {
                    let (stored, values) = design.stored_row(row);
                    for (&column, &value) in stored.iter().zip(values) {
                        out[columns.partition_point(|&other| other < column)] = value;
                    }
                }
                (rows, columns, block)
            }
            None => {
                let read = design.try_row_chunk(range.clone()).map_err(|e| {
                    format!("reading design rows {range:?} for the data root failed: {e}")
                })?;
                let mut block = Array2::zeros((read.nrows(), p).f());
                block.slice_mut(s![.., ..of_design]).assign(&read);
                (range.collect(), (0..of_design).collect(), block)
            }
        };
        if let Some(z) = response {
            block.column_mut(columns.len()).assign(&z.select(ndarray::Axis(0), &rows));
            columns.push(of_design);
        }
        let mut column_sq = Array1::<f64>::zeros(p);
        for (mut values, &row) in block.rows_mut().into_iter().zip(&rows) {
            values *= weights[row].sqrt();
            for (&column, v) in columns.iter().zip(&values) {
                column_sq[column] += v * v;
            }
        }
        Ok(RowFactor { columns, upper: householder_r(block), column_sq })
    };
    let combine = |first: RowFactor, second: RowFactor| {
        let columns = ascending(first.columns.iter().chain(&second.columns).copied());
        let above = first.upper.nrows();
        let mut stacked = Array2::zeros((above + second.upper.nrows(), columns.len()).f());
        first.write_on(&columns, stacked.slice_mut(s![..above, ..]));
        second.write_on(&columns, stacked.slice_mut(s![above.., ..]));
        let column_sq = first.column_sq + second.column_sq;
        Ok(RowFactor { columns, upper: householder_r(stacked), column_sq })
    };
    // A design is streamed because it may not fit, so the blocks that run side by side are
    // reserved. That happens once and before the fold: a leaf that waited for memory inside it
    // could hold up the very work it waits for. A running leaf holds its block twice while it
    // lays the rows out as columns, once after that. A finished root waits for its sibling: at
    // most one per block, and at most the tree's depth of them per running leaf. If the
    // reservation is refused, the same tree runs on this thread, one block at a time.
    let blocks = n.div_ceil(block_rows);
    let running = rayon::current_num_threads().min(blocks);
    let depth = blocks.next_power_of_two().ilog2() as usize + 1;
    let waiting = blocks.min(running * depth);
    let held_rows = 2 * running * block_rows + waiting * p;
    let reservation = (running > 1)
        .then(|| governor.try_reserve_dense_f64(held_rows, p, "data root row blocks"))
        .and_then(Result::ok);
    let folded = if reservation.is_some() {
        par_deterministic_try_block_fold_by_work(blocks, block_rows, factor_blocks, combine)
    } else {
        deterministic_try_block_fold_by_work(blocks, block_rows, factor_blocks, combine)
    }?;
    let Some(factor) = folded else {
        return Ok((Array2::zeros((0, p)), Array1::zeros(p)));
    };
    let every: Vec<usize> = (0..p).collect();
    let mut upper = Array2::zeros((factor.upper.nrows(), p));
    factor.write_on(&every, upper.view_mut());
    Ok((upper, factor.column_sq))
}

/// The upper triangular `T` with `TᵀT = XᵀWX + Σ_k λ_k S_k`, from the rows of the design and of
/// the penalties. The formed sum rounds away what the rows say about nearly collinear columns.
pub(crate) fn hessian_triangle(inputs: &HessianRootInputs<'_>) -> Result<Array2<f64>, String> {
    let data = data_root_rows(inputs, MemoryGovernor::global())?;
    let mut rows = data.rows.clone();
    for (penalty, &lambda) in inputs.penalties.iter().zip(inputs.lambdas) {
        for penalized in penalty.root.rows() {
            let mut row = Array1::zeros(inputs.design.ncols());
            row.slice_mut(s![penalty.col_range.clone()]).assign(&(&penalized * lambda.sqrt()));
            rows.push(row);
        }
    }
    // A penalty at its limit is longer than the data by many digits. With the longest rows first,
    // the reflections don't mix its rounding into the data.
    rows.sort_by(|a, b| b.dot(b).total_cmp(&a.dot(a)));
    let mut stacked = Array2::zeros((rows.len(), inputs.design.ncols()).f());
    for (mut target, row) in stacked.rows_mut().into_iter().zip(&rows) {
        target.assign(row);
    }
    Ok(householder_r(stacked))
}

/// How far `Σ log σ_i` off the assembled spectrum can be from the truth.
///
/// `eigh` perturbs `H` by `‖ΔH‖₂ = O(p·ε·σ_max)`, and to first order
/// `Δ log|H| = tr(H⁻¹ΔH)`, which for a positive definite `H` is at most
/// `‖ΔH‖₂·tr(H⁻¹)`. The bound is therefore `p·ε·σ_max/σ_i` SUMMED over the
/// modes. It is not `p·ε·κ`: every weak mode carries the full `ε·σ_max` of
/// absolute error, so a spectrum with many modes near `σ_min` (a wide design,
/// `p > n`, where the penalty alone holds up every direction the data do not
/// reach) is off by their count times `p·ε·κ`. This is the quantity the whole
/// module is about, so it is derived here once and used both to decide whether
/// to pay and to bound the accepted correction.
pub(crate) fn assembled_logdet_error_bound(spectrum: &[f64]) -> f64 {
    let p = spectrum.len();
    if p == 0 {
        return 0.0;
    }
    let mut max = 0.0_f64;
    let mut inverse_trace = 0.0_f64;
    for &s in spectrum {
        if !s.is_finite() || s <= 0.0 {
            return f64::INFINITY;
        }
        max = max.max(s);
        inverse_trace += s.recip();
    }
    (p as f64) * f64::EPSILON * max * inverse_trace
}

/// `true` when the assembled spectrum resolves `log|H|` more tightly than the
/// `√EPSILON` envelope its consumers compare criterion values against, so the
/// root-scale route would be pure cost.
pub(crate) fn assembled_logdet_is_resolved(spectrum: &[f64], assembled_logdet: f64) -> bool {
    let envelope = f64::EPSILON.sqrt() * (1.0 + assembled_logdet.abs());
    assembled_logdet_error_bound(spectrum) <= envelope
}

/// The full spectral operator from `B = [√W·X ; √λ_k R_k]`, or `None` in every
/// case listed in the module header: the caller keeps what the assembled matrix
/// gave it.
///
/// `assembled` is the assembled route's raw spectrum and log-determinant when it
/// priced every mode of this `H`. It is `None` when that route refused `H` as
/// materially indefinite or left a mode out as unresolved. `XᵀWX + Σ_k λ_k S_k` is
/// PSD by construction, so either verdict is curvature from a term outside that
/// sum, a direction no term reaches, or error in the assembled spectrum, and the
/// root settles which: if `B` reproduces the caller's `H` to roundoff and resolves
/// every singular value, `H = BᵀB` is positive definite and is priced from `B`.
///
/// Both verdicts are reached by assembly error alone. Measured on a Duchon smooth of six
/// variables and 50,000 rows (p = 500, λ₀ = 1.4e12,
/// ‖H‖₂ = 1.73e11): the refused eigenvalue was −3.69e1 against a band of 1.92e-2,
/// and `‖√W·X·v‖² + ‖E·Qsᵀ·v‖²` of its eigenvector was +8.82 (gam#2735). On
/// `large_scale_perf_mixed_three_smooths_n100k` (λ = 1.2e15, band 6.2) the sign of
/// the smallest eigenvalue is rounding noise: one neighbour of a point was priced
/// from the root and the next was refused as a fold.
pub(crate) fn root_scale_hessian_operator(
    inputs: &HessianRootInputs<'_>,
    h_assembled: &Array2<f64>,
    assembled: Option<(&[f64], f64)>,
) -> Option<DenseSpectralOperator> {
    root_scale_hessian_operator_inner(inputs, h_assembled, assembled)
        .inspect_err(|reason| log::trace!("[2644-logdet] declined: {reason}"))
        .ok()
}

fn root_scale_hessian_operator_inner(
    inputs: &HessianRootInputs<'_>,
    h_assembled: &Array2<f64>,
    assembled: Option<(&[f64], f64)>,
) -> Result<DenseSpectralOperator, String> {
    let p = h_assembled.nrows();
    if p == 0 || h_assembled.ncols() != p {
        return Err(format!(
            "shape mismatch: p={p}, H is {}x{}",
            h_assembled.nrows(),
            h_assembled.ncols(),
        ));
    }
    if let Some((spectrum, _)) = assembled
        && spectrum.len() != p
    {
        return Err(format!(
            "the assembled spectrum has {} entries for p={p}",
            spectrum.len()
        ));
    }
    if inputs.design.ncols() != p || inputs.design.nrows() != inputs.weights.len() {
        return Err(format!(
            "design is {}x{} against p={p} and {} weights",
            inputs.design.nrows(),
            inputs.design.ncols(),
            inputs.weights.len()
        ));
    }
    if inputs.lambdas.len() != inputs.penalties.len() {
        return Err(format!(
            "{} lambdas against {} penalties",
            inputs.lambdas.len(),
            inputs.penalties.len()
        ));
    }
    // A negative weight makes `XᵀWX` indefinite, so its root is complex and
    // `B` does not exist. Decline.
    if inputs.weights.iter().any(|w| !(w.is_finite() && *w >= 0.0)) {
        return Err(
            "the Hessian weights are not all finite and non-negative, so H has no real root"
                .to_string(),
        );
    }

    // ── The data half: `R_G` from a QR of `√W·X` on the rows (see `data_root_rows`), never a
    //    root of the formed Gram, whose formation error exceeds the data curvature of a
    //    nearly collinear design. `data_root_rows` forms it, or reuses the one formed at these
    //    exact weights on this design.
    let data_root = data_root_rows(inputs, MemoryGovernor::global())?;
    let mut rows: Vec<Array1<f64>> = Vec::with_capacity(3 * p);
    rows.extend(data_root.rows.iter().cloned());

    // ── The penalty half. `CanonicalPenalty::root` is `rank × block_dim` with
    //    `S_k = rootᵀroot`, so `√λ_k · root` is exactly the block of `B` that
    //    contributes `λ_k S_k`. Its rows are recorded so each penalty's leverage
    //    can be read off the root's left singular vectors below.
    let mut penalty_rows: Vec<Option<(std::ops::Range<usize>, f64)>> =
        Vec::with_capacity(inputs.penalties.len());
    for (k, penalty) in inputs.penalties.iter().enumerate() {
        let lambda = inputs.lambdas[k];
        if !(lambda.is_finite() && lambda >= 0.0) {
            return Err(format!("penalty {k} carries lambda={lambda}"));
        }
        if lambda == 0.0 {
            penalty_rows.push(None);
            continue;
        }
        let start = penalty.col_range.start;
        let end = penalty.col_range.end;
        if end > p || penalty.root.ncols() != end - start {
            return Err(format!(
                "penalty {k} root is {}x{} against col_range {start}..{end} in p={p}",
                penalty.root.nrows(),
                penalty.root.ncols()
            ));
        }
        let scale = lambda.sqrt();
        let first_row = rows.len();
        for r in 0..penalty.root.nrows() {
            let mut row = Array1::<f64>::zeros(p);
            for (local, global) in (start..end).enumerate() {
                row[global] = scale * penalty.root[[r, local]];
            }
            rows.push(row);
        }
        penalty_rows.push(Some((first_row..rows.len(), lambda)));
    }

    if rows.len() < p {
        // Fewer rows than columns: `BᵀB` is singular and `log|H|` is `-inf`
        // for this root, which disagrees with any finite assembled value.
        return Err(format!(
            "the root has {} rows for p={p} columns",
            rows.len()
        ));
    }

    let mut stacked = Array2::<f64>::zeros((rows.len(), p));
    for (i, row) in rows.iter().enumerate() {
        stacked.row_mut(i).assign(row);
    }

    // ── Self-verification: the root must reproduce the caller's `H`.
    //
    // This is what makes the substitution safe without knowing which inner
    // solver produced `H`, which weights it used, or whether a Firth term or an
    // active-constraint projection is in play. `BᵀB` is formed once, at the
    // same `O(n·p²)` the data root already cost.
    let reconstructed = stacked.t().dot(&stacked);
    let mut scale = 0.0_f64;
    for value in h_assembled.iter() {
        scale = scale.max(value.abs());
    }
    // `BᵀB` and the caller's `H` are two assemblies of the same sum, so they may differ by their
    // own roundoff and nothing more. That has two parts. The caller formed `XᵀWX` as a Gram, so
    // entry `(i, j)` carries up to `γ_n·‖b_i‖‖b_j‖` (`b = √W·X`), and the QR root's `RᵀR`
    // reproduces `BᵀB` to `2γ_{n·p}·‖b_i‖‖b_j‖` from its columnwise backward error; the rest is
    // the assembly roundoff of the penalty sum, `64·p·ε·max|H|`.
    let gram_growth = gam_math::roundoff::accumulation_growth(data_root.source_rows.max(1))
        + 2.0 * gam_math::roundoff::accumulation_growth(data_root.source_rows.max(1) * p.max(1));
    let assembly_band = 64.0 * (p as f64) * f64::EPSILON * scale.max(1.0);
    let mut worst = 0.0_f64;
    let mut reconstruction_tolerance = 0.0_f64;
    let mut reproduced = true;
    for i in 0..p {
        for j in 0..p {
            let gap = (reconstructed[[i, j]] - h_assembled[[i, j]]).abs();
            let band = gram_growth * data_root.column_norms[i] * data_root.column_norms[j]
                + assembly_band;
            if gap > band {
                reproduced = false;
            }
            if gap > worst {
                worst = gap;
                reconstruction_tolerance = band;
            }
        }
    }
    if !reproduced {
        return Err(format!(
            "the root reproduces H only to {worst:.3e} against a roundoff tolerance of \
             {reconstruction_tolerance:.3e} (max|H|={scale:.3e}); the caller's Hessian is not \
             XtWX + sum(lambda S)"
        ));
    }

    let (left, singular, vectors_t) = stacked
        .svd(true, true)
        .map_err(|_| "the stacked-root SVD did not converge".to_string())?;
    if singular.len() < p {
        return Err(format!(
            "SVD returned {} singular values for p={p}",
            singular.len()
        ));
    }
    // Every mode must be resolved from zero by the SVD that produced it. A
    // backward-stable SVD of the `m×p` root perturbs it by `O(max(m,p)·ε·σ_max)`,
    // so a singular value inside that band is roundoff. `2·log σ` would price it
    // as curvature, and the root would call an `H` positive definite when it
    // cannot tell that `H`'s smallest mode from zero.
    let sigma_max = singular.iter().fold(0.0_f64, |acc, &sigma| acc.max(sigma));
    let root_band = (rows.len().max(p) as f64) * f64::EPSILON * sigma_max;
    let mut logdet = 0.0_f64;
    for i in 0..p {
        let sigma = singular[i];
        if !(sigma.is_finite() && sigma > root_band) {
            return Err(format!(
                "singular value {i} of the root is {sigma:.3e}, not resolved above the root's \
                 rounding band {root_band:.3e}"
            ));
        }
        logdet += 2.0 * sigma.ln();
    }
    if !logdet.is_finite() {
        return Err(format!("the root log-determinant is {logdet}"));
    }

    // ── The correction must be explicable as the assembled route's own error.
    //    A route that did not price every mode has nothing to agree with.
    if let Some((spectrum, assembled_logdet)) = assembled {
        let bound = assembled_logdet_error_bound(spectrum);
        let allowed = 16.0 * bound.max(f64::EPSILON.sqrt() * (1.0 + assembled_logdet.abs()));
        if (logdet - assembled_logdet).abs() > allowed {
            return Err(format!(
                "root={logdet:.9e} vs assembled={assembled_logdet:.9e}, gap {:.3e} exceeds the \
                 assembled route's own error budget {allowed:.3e}; that is a different quantity, \
                 not a sharper one",
                (logdet - assembled_logdet).abs(),
            ));
        }
    }
    log::trace!("[2644-logdet] installed: {logdet:.12e} (root rounding band {root_band:.3e})");
    // ── The left factor (#2959 D2). With `B = UΣVᵀ` and `B_k = √λ_k·R_k` the
    //    penalty's rows, `B_k v_j = σ_j·U_k[:, j]`, so every trace of `H⁻¹·λ_k S_k`
    //    is a product of `U`'s rows, accurate to the SVD's own `ε·‖B‖/gap`. Formed
    //    from `v_j` it is not: `v_j`'s error enters through `√λ_k·R_k` and is
    //    divided by `σ_j`, so a railed `λ_k` beside a small `σ_j` amplifies it by
    //    `√λ_k·‖R_k‖/σ_j`, and by the square of that through the block `R_kᵀR_k`.
    let vectors_t =
        vectors_t.ok_or_else(|| "root SVD omitted requested right vectors".to_string())?;
    let spread = vectors_t.map_axis(ndarray::Axis(0), |v| {
        v.iter().zip(&singular).map(|(v, sigma)| (v / sigma).powi(2)).sum::<f64>().sqrt()
    });
    let rows_error = rows_logdet_error(&data_root.column_norms, data_root.source_rows, &spread);
    Ok(DenseSpectralOperator::from_eigenpairs(
        h_assembled,
        singular.mapv(|sigma| sigma * sigma),
        vectors_t.t().to_owned(),
        PseudoLogdetMode::PositiveDefinite,
        None,
    )?
    .with_root(HessianRoot {
        band: root_band,
        rows_error,
        left: left.ok_or_else(|| "root SVD omitted requested left vectors".to_string())?,
        penalties: penalty_rows,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;
    use gam_terms::construction::CanonicalPenalty;
    use ndarray::Array2;

    fn symmetric_spectrum(h: &Array2<f64>) -> Option<Vec<f64>> {
        h.eigh(Side::Lower).ok().map(|(evals, _)| evals.to_vec())
    }

    /// A fixed orthogonal matrix with no axis-aligned column, from a Givens
    /// product. Deterministic, no RNG. The rotation is the point: on an
    /// axis-aligned fixture the assembled routes are exact and the test would
    /// measure nothing.
    fn dense_orthogonal(p: usize) -> Array2<f64> {
        let mut q = Array2::<f64>::eye(p);
        for i in 0..p {
            for j in (i + 1)..p {
                let theta = 0.29 + 0.23 * (i as f64) + 0.07 * (j as f64);
                let (sin, cos) = theta.sin_cos();
                for row in 0..p {
                    let a = q[[row, i]];
                    let b = q[[row, j]];
                    q[[row, i]] = cos * a - sin * b;
                    q[[row, j]] = sin * a + cos * b;
                }
            }
        }
        q
    }

    /// #2959 D2: a root-priced operator reads its penalty trace `tr(H⁻¹·λS)` off the
    /// root's left singular vectors, and only at the `λ` the root was taken at. With a
    /// penalty railed at `λ = 3e7` beside two small data modes (3e-6, 3e-7) in its
    /// null space, the terms agree with the closed form `Σ_i λ·d_i / (g_i + λ·d_i)`
    /// (`H` and the penalty share one eigenbasis) to the SVD's own subspace error.
    /// The fixture where the eigenvector route fails is the real one, pinned by
    /// gam-models' `a_root_priced_rho_gradient_matches_its_value_2959`.
    #[test]
    fn a_root_priced_penalty_trace_is_read_off_the_left_singular_vectors_2959() {
        use super::super::reml_outer_engine::HessianFactorization;
        let p = 4usize;
        let q = dense_orthogonal(p);
        let rotate = |d: &[f64]| -> Array2<f64> {
            let mut m = Array2::<f64>::zeros((p, p));
            for (i, &di) in d.iter().enumerate() {
                for r in 0..p {
                    for c in 0..p {
                        m[[r, c]] += di * q[[r, i]] * q[[c, i]];
                    }
                }
            }
            let mt = m.t().to_owned();
            m += &mt;
            m *= 0.5;
            m
        };
        let d_pen: [f64; 4] = [1.0, 0.6, 0.0, 0.0];
        let d_data: [f64; 4] = [100.0, 30.0, 3.0e-6, 3.0e-7];
        let lambda = 3.0e7_f64;
        let mut x = Array2::<f64>::zeros((p, p));
        for i in 0..p {
            let scale = d_data[i].sqrt();
            for c in 0..p {
                x[[i, c]] = scale * q[[c, i]];
            }
        }
        let weights = Array1::<f64>::ones(p);
        let mut penalty_root = Array2::<f64>::zeros((2, p));
        for i in 0..2 {
            let scale = d_pen[i].sqrt();
            for c in 0..p {
                penalty_root[[i, c]] = scale * q[[c, i]];
            }
        }
        let penalty = CanonicalPenalty::from_dense_root(penalty_root.clone(), p);
        let h = rotate(&d_data) + rotate(&d_pen).mapv(|v| v * lambda);
        let exact: f64 = (0..p)
            .map(|i| lambda * d_pen[i] / (d_data[i] + lambda * d_pen[i]))
            .sum();
        let design = gam_linalg::matrix::DesignMatrix::from(x);
        let inputs = HessianRootInputs {
            design: &design,
            weights: weights.view(),
            penalties: std::slice::from_ref(&penalty),
            lambdas: &[lambda],
            data_root: None,
        };
        let operator = root_scale_hessian_operator(
            &inputs,
            &h,
            None,
        )
        .expect("the root reproduces H and resolves every mode");
        let from_left = operator
            .root_penalty_mode_terms(0, lambda)
            .expect("a root-priced operator carries the penalty's left-singular rows")
            .sum();
        let scaled_root = penalty_root.mapv(|v| v * lambda.sqrt());
        let from_eigenvectors = operator.trace_logdet_block_root(scaled_root.view(), 0, p);
        // Wedin: the SVD perturbs each singular subspace by at most
        // `max(m, p)·ε·σ_max / gap`, and the trace is a sum of `rank` squared
        // row norms of an orthonormal block.
        let sigma: Vec<f64> = (0..p)
            .map(|i| (d_data[i] + lambda * d_pen[i]).sqrt())
            .collect();
        let sigma_max = sigma.iter().fold(0.0_f64, |acc, &s| acc.max(s));
        let gap_min = (0..p)
            .flat_map(|i| (0..p).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| (sigma[i] - sigma[j]).abs())
            .fold(f64::INFINITY, f64::min);
        let rows = p + 2;
        let subspace = (rows.max(p) as f64) * f64::EPSILON * sigma_max / gap_min;
        let bound = 2.0 * 2.0_f64.sqrt() * (p as f64).sqrt() * subspace;
        assert!(
            (from_left - exact).abs() <= bound,
            "left-singular trace {from_left:.15e} against exact {exact:.15e}: gap {:.3e}, bound {bound:.3e}",
            (from_left - exact).abs()
        );
        assert!(
            (from_eigenvectors - exact).abs() <= bound,
            "the eigenvector route on this well-separated fixture: gap {:.3e}, bound {bound:.3e}",
            (from_eigenvectors - exact).abs()
        );
        // A different λ than the root was taken at reads no left-singular terms.
        assert!(operator.root_penalty_mode_terms(0, 2.0 * lambda).is_none());
    }


    /// #2644. `log|H|` must be priced from a ROOT of `XᵀWX + λS + δI`, not from
    /// the assembled matrix's spectrum, once `κ(H)` passes what `ε·κ` can
    /// resolve.
    ///
    /// The fixture reproduces the shape the `prostate` fit reaches: a rank-3
    /// penalty at `λ = 6.2e11` on three of six directions, against a data
    /// curvature of `O(1e2)` on all six. `H` and the penalty share one
    /// eigenbasis, so the exact `log|H|` is closed-form and the assertion is
    /// against arithmetic rather than against another route.
    ///
    /// `κ(H) = 3.8e12` here, so `p·ε·κ ≈ 9e-3`: the assembled spectrum's own
    /// error budget is four hundred times the `1.8e-5` relative cost floor the
    /// outer line search is asked to resolve on that fit.
    #[test]
    fn root_scale_hessian_logdet_beats_the_assembled_spectrum_at_prostate_conditioning() {
        let p = 6usize;
        let q = dense_orthogonal(p);
        let rotate = |d: &[f64]| -> Array2<f64> {
            let mut m = Array2::<f64>::zeros((p, p));
            for (i, &di) in d.iter().enumerate() {
                if di == 0.0 {
                    continue;
                }
                for r in 0..p {
                    for c in 0..p {
                        m[[r, c]] += di * q[[r, i]] * q[[c, i]];
                    }
                }
            }
            let mt = m.t().to_owned();
            m += &mt;
            m *= 0.5;
            m
        };

        let d_pen: [f64; 6] = [1.0, 0.7, 0.44, 0.0, 0.0, 0.0];
        let d_data: [f64; 6] = [105.0, 15.5, 8.1, 3.3, 1.03, 0.1627];
        let lambda = 6.193e11_f64;

        // The "design": `X = diag(√d_data)·Qᵀ` with unit weights reproduces
        // `XᵀWX = Q diag(d_data) Qᵀ` exactly, which is what a root-scale route
        // must be able to use and an assembled-`H` route cannot recover.
        let mut x = Array2::<f64>::zeros((p, p));
        for i in 0..p {
            let scale = d_data[i].sqrt();
            for c in 0..p {
                x[[i, c]] = scale * q[[c, i]];
            }
        }
        let weights = Array1::<f64>::ones(p);

        let mut penalty_root = Array2::<f64>::zeros((3, p));
        for i in 0..3 {
            let scale = d_pen[i].sqrt();
            for c in 0..p {
                penalty_root[[i, c]] = scale * q[[c, i]];
            }
        }
        let penalty = CanonicalPenalty::from_dense_root(penalty_root.clone(), p);

        let h = rotate(&d_data) + rotate(&d_pen).mapv(|v| v * lambda);
        let spectrum: Vec<f64> = (0..p).map(|i| d_data[i] + lambda * d_pen[i]).collect();
        let exact: f64 = spectrum.iter().map(|s| s.ln()).sum();

        // What the assembled route reports, from its own eigendecomposition of
        // the very matrix the fitter would hand it.
        let assembled: f64 = symmetric_spectrum(&h)
            .expect("SPD fixture")
            .iter()
            .map(|s| s.ln())
            .sum();

        let design = gam_linalg::matrix::DesignMatrix::from(x);
        let inputs = HessianRootInputs {
            design: &design,
            weights: weights.view(),
            penalties: std::slice::from_ref(&penalty),
            lambdas: &[lambda],
            data_root: None,
        };
        let sorted_spectrum = {
            let mut s = spectrum.clone();
            s.sort_by(f64::total_cmp);
            s
        };
        use super::super::reml_outer_engine::HessianFactorization;
        let operator = root_scale_hessian_operator(
            &inputs,
            &h,
            Some((&sorted_spectrum, assembled)),
        )
        .expect("the root reproduces H, so the upgrade must be taken");
        let from_root = operator.logdet();

        // A scalar-only root upgrade leaves the gradient and Newton step on
        // the inaccurate assembled spectrum. Test those on the weak modes,
        // whose curvature was lost when the large penalty was added to H.
        for i in 3..p {
            let rhs = q.column(i).to_owned();
            let solved = operator.solve(&rhs);
            let expected = &rhs / spectrum[i];
            let relative = (&solved - &expected).mapv(|v| v * v).sum().sqrt()
                / expected.mapv(|v| v * v).sum().sqrt();
            assert!(relative < 2.0e-8, "root inverse mode {i}: {relative:e}");
            let direction = Array2::from_shape_fn((p, p), |(a, b)| rhs[a] * rhs[b]);
            let gradient = operator.trace_logdet_gradient(&direction);
            let second = operator.trace_logdet_hessian_cross(&direction, &direction);
            assert!((gradient * spectrum[i] - 1.0).abs() < 2.0e-8);
            assert!((second * spectrum[i].powi(2) + 1.0).abs() < 4.0e-8);
        }

        assert!(
            (from_root - exact).abs() <= 1.0e-9 * exact.abs().max(1.0),
            "root-scale log|H|: got {from_root}, exact {exact}, assembled {assembled}"
        );
        // The bound this route is judged against — and the reason it exists.
        let budget = assembled_logdet_error_bound(&sorted_spectrum);
        assert!(
            budget > 1.0e-3,
            "the fixture must be in the regime where the assembled spectrum cannot \
             resolve the criterion; its error budget is {budget:.3e}"
        );
        assert!(
            !assembled_logdet_is_resolved(&sorted_spectrum, assembled),
            "the resolution gate must SELECT this fixture, or the upgrade never runs"
        );
    }

    /// The gate must decline a well-conditioned fit outright: the assembled
    /// spectrum resolves it, and the root-scale route would be pure cost.
    #[test]
    fn well_conditioned_hessians_are_declined_by_the_resolution_gate() {
        let spectrum = [1.0_f64, 2.0, 3.5, 10.0];
        let logdet: f64 = spectrum.iter().map(|s| s.ln()).sum();
        assert!(assembled_logdet_is_resolved(&spectrum, logdet));
        // Four modes at `κ = 10`: `4·ε·10·Σ 1/σ_i ≈ 76 ε`, a few dozen ulps.
        assert!(assembled_logdet_error_bound(&spectrum) < 1.0e2 * f64::EPSILON);
    }

    /// The bound must cover every backward error `eigh` is allowed, including
    /// the coherent one `ΔH = p·ε·σ_max·I` that moves all modes up together.
    /// That one shifts `log|H|` by `Σ_i log(1 + p·ε·σ_max/σ_i)`, one term per
    /// weak mode. A wide design (`p > n`) has a whole block of them: here 120
    /// penalized modes at `2e11` beside 60 modes held up by the data alone, at
    /// `0.2`–`0.4`, the spectrum of `20 × s(k = 10)` at `n = 100` near its REML
    /// optimum. `p·ε·κ` prices only the weakest mode, so it is short by the
    /// block's size. On that fit the root disagreed with the assembled value by
    /// `0.58` where `16·p·ε·κ` allowed `0.55`, so the root was declined, those
    /// probes fell back to the noisy assembled value, and the criterion jumped by
    /// `0.3` between neighbouring `ρ` as the route switched.
    #[test]
    fn the_assembled_error_bound_covers_a_coherent_shift_of_every_weak_mode() {
        let weak = 60usize;
        let strong = 120usize;
        let spectrum: Vec<f64> = (0..weak)
            .map(|i| 0.2 + 0.2 * (i as f64) / (weak as f64))
            .chain(std::iter::repeat(2.0e11).take(strong))
            .collect();
        let p = spectrum.len() as f64;
        let max = spectrum.iter().fold(0.0_f64, |acc, &s| acc.max(s));
        let min = spectrum.iter().fold(f64::INFINITY, |acc, &s| acc.min(s));
        let shift = p * f64::EPSILON * max;
        let moved: f64 = spectrum.iter().map(|s| (1.0 + shift / s).ln()).sum::<f64>();
        let weakest_mode_only = p * f64::EPSILON * max / min;
        assert!(
            moved > 16.0 * weakest_mode_only,
            "the fixture must be one where pricing only the weakest mode falls short: \
             moved {moved:.3e}, weakest-mode bound {weakest_mode_only:.3e}"
        );
        let bound = assembled_logdet_error_bound(&spectrum);
        assert!(
            moved <= bound,
            "a backward error eigh is allowed moved log|H| by {moved:.3e}, beyond the \
             assembled route's own error bound {bound:.3e}"
        );
    }

    /// `Q·diag(d)·Qᵀ` over the leading `d.len()` columns of `Q`, symmetrized.
    fn rotated_diagonal(q: &Array2<f64>, d: &[f64]) -> Array2<f64> {
        let p = q.nrows();
        let mut m = Array2::<f64>::zeros((p, p));
        for (i, &di) in d.iter().enumerate() {
            for r in 0..p {
                for c in 0..p {
                    m[[r, c]] += di * q[[r, i]] * q[[c, i]];
                }
            }
        }
        let mt = m.t().to_owned();
        m += &mt;
        m *= 0.5;
        m
    }

    /// Rows `√d_i·q_iᵀ`, whose Gram is `Q·diag(d)·Qᵀ` over the leading columns.
    fn scaled_mode_rows(q: &Array2<f64>, d: &[f64]) -> Array2<f64> {
        let p = q.nrows();
        let mut rows = Array2::<f64>::zeros((d.len(), p));
        for (i, &di) in d.iter().enumerate() {
            let scale = di.sqrt();
            for c in 0..p {
                rows[[i, c]] = scale * q[[c, i]];
            }
        }
        rows
    }

    /// gam#2735. The assembled identified-subspace route refuses an `H` whose
    /// spectrum shows a negative eigenvalue outside its rounding band. When a
    /// root reproduces that `H` to roundoff and resolves every mode, `H = BᵀB`
    /// is positive definite. The refusal then came from the assembly's error, and
    /// the operator must be priced from the root.
    ///
    /// The perturbation `E = −0.015·q₅q₅ᵀ` stands in for that assembly error. It
    /// moves the weak mode from `+0.005` to `−0.010`, twelve times the band
    /// `6·ε·‖H‖₂ ≈ 8.3e-4`. Every entry of `E` stays below the root's
    /// reconstruction tolerance `64·p·ε·max|H|`: `max|H| ≥ tr(H)/p ≈ 2.2e11`
    /// puts that tolerance at 1.9e-2 or more. At a thousand times that size, `E`
    /// is not roundoff, and the refusal must stand.
    #[test]
    fn a_refused_assembly_that_a_root_reproduces_is_priced_from_the_root_2735() {
        use super::super::reml_outer_engine::HessianFactorization;
        let p = 6usize;
        let q = dense_orthogonal(p);
        let d_pen = [1.0_f64, 0.7, 0.44];
        let d_data = [105.0_f64, 15.5, 8.1, 3.3, 1.03, 0.005];
        let lambda = 6.193e11_f64;
        let exact_h =
            rotated_diagonal(&q, &d_data) + rotated_diagonal(&q, &d_pen).mapv(|v| v * lambda);
        let exact_logdet: f64 = (0..p)
            .map(|i| (d_data[i] + lambda * d_pen.get(i).copied().unwrap_or(0.0)).ln())
            .sum();
        let weak = q.column(5).to_owned();
        let along_weak_mode =
            |scale: f64| Array2::from_shape_fn((p, p), |(a, b)| scale * weak[a] * weak[b]);

        let design = gam_linalg::matrix::DesignMatrix::from(scaled_mode_rows(&q, &d_data));
        let weights = Array1::<f64>::ones(p);
        let penalty = CanonicalPenalty::from_dense_root(scaled_mode_rows(&q, &d_pen), p);
        let inputs = HessianRootInputs {
            design: &design,
            weights: weights.view(),
            penalties: std::slice::from_ref(&penalty),
            lambdas: &[lambda],
            data_root: None,
        };

        let perturbed_h = &exact_h + &along_weak_mode(-0.015);
        let refusal =
            DenseSpectralOperator::from_symmetric_on_identified_subspace(&perturbed_h, d_pen.len())
                .err()
                .expect("the assembled route must refuse the perturbed H, or nothing is measured");
        assert!(
            refusal.contains("resolved curvature"),
            "unexpected refusal: {refusal}"
        );

        let operator = root_scale_hessian_operator(
            &inputs,
            &perturbed_h,
            None,
        )
        .expect("the root reproduces H to roundoff and resolves every mode");
        assert!(
            (operator.logdet() - exact_logdet).abs() <= 1.0e-9 * exact_logdet.abs(),
            "root-scale log|H| {} against exact {exact_logdet}",
            operator.logdet()
        );

        let different_h = &exact_h + &along_weak_mode(-15.0);
        assert!(
            root_scale_hessian_operator(
                &inputs,
                &different_h,
                None,
            )
            .is_none(),
            "a root that does not reproduce H must leave the refusal standing"
        );
    }

    /// The data root `R_G` is a function of the design and the weights only.
    /// Across evaluations at different `λ` with bit-identical weights (the
    /// Gaussian-identity outer loop) it is formed once and reused, and the
    /// operator priced from the reused root is bit-identical to one priced from
    /// a freshly formed root. A change in any weight forms a new root.
    #[test]
    fn the_data_root_is_formed_once_per_weight_vector_and_reused_exactly() {
        use super::super::reml_outer_engine::HessianFactorization;
        let p = 6usize;
        let q = dense_orthogonal(p);
        let d_pen = [1.0_f64, 0.7, 0.44];
        let d_data = [105.0_f64, 15.5, 8.1, 3.3, 1.03, 0.005];
        let design = gam_linalg::matrix::DesignMatrix::from(scaled_mode_rows(&q, &d_data));
        let penalty = CanonicalPenalty::from_dense_root(scaled_mode_rows(&q, &d_pen), p);
        let cache = DataRootCache::default();
        let price = |weights: &Array1<f64>, lambda: f64, cache: Option<&DataRootCache>| {
            let gram = {
                let rows = scaled_mode_rows(&q, &d_data);
                let weighted = &rows * &weights.view().insert_axis(ndarray::Axis(1));
                rows.t().dot(&weighted)
            };
            let h = gram + rotated_diagonal(&q, &d_pen).mapv(|v| v * lambda);
            let inputs = HessianRootInputs {
                design: &design,
                weights: weights.view(),
                penalties: std::slice::from_ref(&penalty),
                lambdas: &[lambda],
                data_root: cache,
            };
            root_scale_hessian_operator(
                &inputs,
                &h,
                None,
            )
            .expect("the root reproduces H and resolves every mode")
            .logdet()
        };
        let cached_root = |cache: &DataRootCache, weights: &Array1<f64>| {
            cache
                .lookup(weights.view())
                .expect("a root was stored for these weights")
        };

        let unit = Array1::<f64>::ones(p);
        for lambda in [3.0e2_f64, 6.193e11] {
            assert_eq!(
                price(&unit, lambda, Some(&cache)).to_bits(),
                price(&unit, lambda, None).to_bits(),
                "a reused data root must price exactly what a fresh one prices (lambda={lambda})"
            );
        }
        let first = cached_root(&cache, &unit);
        price(&unit, 7.0, Some(&cache));
        assert!(
            std::sync::Arc::ptr_eq(&first, &cached_root(&cache, &unit)),
            "an evaluation at the same weights must reuse the stored root"
        );

        let mut moved = unit.clone();
        moved[2] = 1.0 + f64::EPSILON;
        assert!(cache.lookup(moved.view()).is_none());
        assert_eq!(
            price(&moved, 3.0e2, Some(&cache)).to_bits(),
            price(&moved, 3.0e2, None).to_bits()
        );
        assert!(!std::sync::Arc::ptr_eq(&first, &cached_root(&cache, &moved)));

        cache.clear();
        assert!(cache.lookup(moved.view()).is_none());
    }

    /// A design of many row blocks gets the same bits on one thread as on four, also when the
    /// memory for four blocks at once is refused. Its root carries every singular value to
    /// `ε·σ_max`: the data curvature of the weak modes, 14 decades below the largest, is under
    /// the formation error of the Gram, so only a QR of the rows can show it.
    #[test]
    fn the_data_root_of_many_blocks_keeps_the_weak_modes_on_any_thread_count() {
        let (n, singular) = (9_000usize, [4.0_f64, 1.0, 3e-3, 2e-6, 4e-7]);
        let p = singular.len();
        let q = dense_orthogonal(p);
        // Cosines of distinct frequencies are orthogonal over the row midpoints.
        let left = Array2::from_shape_fn((n, p), |(i, j)| {
            let angle = std::f64::consts::PI * (j + 1) as f64 * (i as f64 + 0.5) / n as f64;
            angle.cos() * (2.0 / n as f64).sqrt()
        });
        let weights = Array1::from_shape_fn(n, |i| 0.25 + (i % 7) as f64);
        let rows = Array2::from_shape_fn((n, p), |(i, j)| {
            (0..p).map(|m| left[[i, m]] * singular[m] * q[[j, m]]).sum::<f64>()
                / weights[i].sqrt()
        });
        let design = gam_linalg::matrix::DesignMatrix::from(rows);
        let root_on = |threads: usize, governor: &MemoryGovernor| {
            let inputs = HessianRootInputs {
                design: &design,
                weights: weights.view(),
                penalties: &[],
                lambdas: &[],
                data_root: None,
            };
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("a thread pool")
                .install(|| data_root_rows(&inputs, governor))
                .expect("the data root")
        };
        let root = root_on(1, MemoryGovernor::global());
        assert_eq!(root.rows.len(), p);
        let ample = MemoryGovernor::with_budget_bytes(1 << 30);
        for governor in [&ample, &MemoryGovernor::with_budget_bytes(1)] {
            let other = root_on(4, governor);
            assert_eq!(root.rows, other.rows);
            assert_eq!(root.column_norms, other.column_norms);
        }

        let stacked = Array2::from_shape_fn((p, p), |(i, j)| root.rows[i][j]);
        let (_, got, _) = stacked.svd(false, false).expect("the root's SVD");
        for (got, expected) in got.iter().zip(singular) {
            assert!(
                (got - expected).abs() <= 64.0 * f64::EPSILON * singular[0],
                "singular value {got:e} against {expected:e}"
            );
        }
        for (j, norm) in root.column_norms.iter().enumerate() {
            let expected = (0..p).map(|m| (singular[m] * q[[j, m]]).powi(2)).sum::<f64>().sqrt();
            assert!((norm - expected).abs() <= 1e-13 * expected, "column {j}: {norm:e}");
        }
    }

    /// Groups with a line each beside a common line, a column that no row touches and a block of
    /// rows that touch no column: the factor has the products of the dense one.
    #[test]
    fn a_sparse_design_has_the_row_root_of_its_dense_twin() {
        let (n, untouched, groups) = (6_100usize, 1_100usize, 20usize);
        let p = 2 * groups + 3;
        let mut dense = Array2::<f64>::zeros((n, p));
        for i in untouched..n {
            let (group, x) = ((i * 7) % groups, (i as f64 * 0.618).fract() - 0.5);
            for (column, value) in [(0, 1.0), (1, x), (3 + 2 * group, 1.0), (4 + 2 * group, x)] {
                dense[[i, column]] = value;
            }
        }
        let triplets: Vec<_> = dense
            .indexed_iter()
            .filter(|(_, value)| **value != 0.0)
            .map(|((row, column), &value)| faer::sparse::Triplet::new(row, column, value))
            .collect();
        let sparse = faer::sparse::SparseColMat::try_new_from_triplets(n, p, &triplets)
            .expect("the sparse design");
        let weights = Array1::from_shape_fn(n, |i| 0.25 + (i % 7) as f64);
        let response = Array1::from_shape_fn(n, |i| (i as f64 * 0.37).sin());
        let sparse = DesignMatrix::Sparse(SparseDesignMatrix::new(sparse));
        let dense = DesignMatrix::from(dense);
        for response in [None, Some(response.view())] {
            let root = |design| {
                weighted_row_root(design, weights.view(), response, MemoryGovernor::global())
                    .expect("the row root")
            };
            let ((got, got_sq), (expected, expected_sq)) = (root(&sparse), root(&dense));
            for ((i, j), &value) in got.indexed_iter() {
                assert!(j >= i || value == 0.0, "({i}, {j}) below the diagonal: {value:e}");
            }
            let (products, twin) = (got.t().dot(&got), expected.t().dot(&expected));
            assert_eq!(products.dim(), twin.dim());
            for ((i, j), value) in products.indexed_iter() {
                let size = (expected_sq[i] * expected_sq[j]).sqrt();
                assert!((value - twin[[i, j]]).abs() <= 1e-13 * size, "({i}, {j}): {value:e}");
            }
            for (got, expected) in got_sq.iter().zip(&expected_sq) {
                assert!((got - expected).abs() <= 1e-13 * expected, "{got:e} against {expected:e}");
            }
        }
    }

    /// A mode the assembled spectrum cannot resolve but the root can is a mode, not
    /// a fold: one penalty at `λ = 6.2e11` puts the assembled band `p·ε·‖H‖₂` at
    /// 8.2e-4, above the data curvature 5e-5 of a direction that penalty does not
    /// touch, while the root resolves it to `2·band/√5e-5 ≈ 4e-7` relative. The
    /// forward error reported for `log|H|` is the root's too: the assembled one is
    /// about 16 here, which would leave the outer certificate no resolvable value.
    #[test]
    fn a_mode_only_the_root_resolves_is_not_a_fold() {
        use super::super::reml_outer_engine::{
            HessianFactorization, InvertedSpan, grade_inner_mode_fold,
        };
        let p = 6usize;
        let q = dense_orthogonal(p);
        let d_pen = [1.0_f64, 0.7, 0.44];
        let d_data = [105.0_f64, 15.5, 8.1, 3.3, 1.03, 5.0e-5];
        let lambda = 6.193e11_f64;
        let h = rotated_diagonal(&q, &d_data) + rotated_diagonal(&q, &d_pen).mapv(|v| v * lambda);
        let design = gam_linalg::matrix::DesignMatrix::from(scaled_mode_rows(&q, &d_data));
        let weights = Array1::<f64>::ones(p);
        let penalty = CanonicalPenalty::from_dense_root(scaled_mode_rows(&q, &d_pen), p);
        let root = root_scale_hessian_operator(
            &HessianRootInputs {
                design: &design,
                weights: weights.view(),
                penalties: std::slice::from_ref(&penalty),
                lambdas: &[lambda],
                data_root: None,
            },
            &h,
            None,
        )
        .expect("the root reproduces H and resolves every mode");
        let grade = |span: Option<InvertedSpan>| {
            grade_inner_mode_fold(&span.expect("a dense operator names its span"), 1.0, None)
                .expect("a non-empty span is graded")
        };
        let resolved = grade(InvertedSpan::from_dense_spectral(&root));
        assert!(resolved.is_valid(), "{resolved}");
        assert!((resolved.sigma / 5.0e-5 - 1.0).abs() < 1.0e-6, "{resolved}");
        let (values, vectors) = h.eigh(Side::Lower).expect("a finite symmetric matrix decomposes");
        let assembled = grade(Some(InvertedSpan::from_eigenpairs(vectors, values.to_vec())));
        assert!(!assembled.is_valid(), "{assembled}");
        let exact: f64 = (0..p)
            .map(|i| (d_data[i] + lambda * d_pen.get(i).copied().unwrap_or(0.0)).ln())
            .sum();
        let bound = root.logdet_forward_error().expect("a root derives its error");
        assert!((root.logdet() - exact).abs() <= bound, "{} vs {exact}: {bound}", root.logdet());
        assert!(bound < 1.0e-6, "{bound}");
    }

    /// The ρ-Hessian of `log|H|` at `λ = 1.2e15`, beside data modes no penalty reaches.
    /// `H` and both penalties share one eigenbasis, so with `h_i = g_i + Σ_k λ_k d_ki`
    /// the diagonal is `Σ_i λ_k d_ki (h_i − λ_k d_ki)/h_i²` and the cross term is
    /// `−Σ_i λ_k d_ki λ_l d_li/h_i²`. Read off the eigenvectors and the squared penalty
    /// block, the first penalty's diagonal is rounding noise over a soft mode's `σ²`: a
    /// Gaussian fit of 10⁵ rows returned `-5.96e4` for it and its search could not move.
    #[test]
    fn a_root_priced_logdet_hessian_is_exact_at_a_railed_penalty() {
        use super::super::reml_outer_engine::{BlockRootDrift, EigenbasisDrift};
        let p = 6usize;
        let q = dense_orthogonal(p);
        let d_data = [105.0_f64, 15.5, 8.1, 3.3, 1.03, 5.0e-3];
        let d_pen: [&[f64]; 2] = [&[1.0, 0.7], &[0.3, 0.0, 0.44]];
        let lambdas = [1.2e15_f64, 2.5];
        let mut h = rotated_diagonal(&q, &d_data);
        for (d, lambda) in d_pen.iter().zip(lambdas) {
            h += &rotated_diagonal(&q, d).mapv(|v| v * lambda);
        }
        let penalties: Vec<CanonicalPenalty> = d_pen
            .iter()
            .map(|d| CanonicalPenalty::from_dense_root(scaled_mode_rows(&q, d), p))
            .collect();
        let design = gam_linalg::matrix::DesignMatrix::from(scaled_mode_rows(&q, &d_data));
        let weights = Array1::<f64>::ones(p);
        let operator = root_scale_hessian_operator(
            &HessianRootInputs {
                design: &design,
                weights: weights.view(),
                penalties: &penalties,
                lambdas: &lambdas,
                data_root: None,
            },
            &h,
            None,
        )
        .expect("the root reproduces H and resolves every mode");
        let weight = |k: usize, i: usize| lambdas[k] * d_pen[k].get(i).copied().unwrap_or(0.0);
        let curvature = |i: usize| d_data[i] + weight(0, i) + weight(1, i);
        // What the root's SVD resolves of its softest mode, the largest relative error it
        // can leave in a singular vector's row.
        let softest = operator.raw_spectrum().iter().copied().fold(f64::INFINITY, f64::min);
        let resolution = operator.root.as_ref().expect("priced from a root").band / softest.sqrt();
        let assert_close = |what: &str, got: f64, exact: f64| {
            assert!(
                (got - exact).abs() <= resolution * exact.abs(),
                "{what}: {got:.9e} against {exact:.9e} at relative resolution {resolution:.1e}"
            );
        };
        let root = |k: usize| BlockRootDrift {
            root: penalties[k].root.view(),
            start: 0,
            end: p,
            scale: lambdas[k],
        };
        for k in 0..2 {
            let rest = |i: usize| d_data[i] + weight(1 - k, i);
            let exact: f64 = (0..p).map(|i| weight(k, i) * rest(i) / curvature(i).powi(2)).sum();
            let diagonal = operator.fused_logdet_hessian_diagonal_block(k, &root(k));
            assert_close("diagonal", diagonal, exact);
        }
        let drift = |k: usize| EigenbasisDrift::Root {
            penalty: Some(k),
            root: root(k),
        };
        let cross = operator.trace_logdet_hessian_crosses(vec![drift(0), drift(1)])[[0, 1]];
        let exact = -(0..p)
            .map(|i| weight(0, i) * weight(1, i) / curvature(i).powi(2))
            .sum::<f64>();
        assert_close("cross", cross, exact);
    }

    /// gam#2735. A root whose smallest singular value is inside its own rounding
    /// band cannot call `H` positive definite, so it must decline rather than
    /// price that roundoff as `2·log σ`. Here the sixth mode carries neither data
    /// nor penalty, so `B·q₅` is roundoff, of order `ε·√λ ≈ 1e-10` against a band of
    /// `8·ε·σ_max(B) ≈ 1.4e-9`.
    #[test]
    fn a_root_with_an_unresolved_mode_declines_2735() {
        let p = 6usize;
        let q = dense_orthogonal(p);
        let d_pen = [1.0_f64, 0.7, 0.44];
        let d_data = [105.0_f64, 15.5, 8.1, 3.3, 1.03];
        let lambda = 6.193e11_f64;
        let h = rotated_diagonal(&q, &d_data) + rotated_diagonal(&q, &d_pen).mapv(|v| v * lambda);
        let design = gam_linalg::matrix::DesignMatrix::from(scaled_mode_rows(&q, &d_data));
        let weights = Array1::<f64>::ones(d_data.len());
        let penalty = CanonicalPenalty::from_dense_root(scaled_mode_rows(&q, &d_pen), p);
        let inputs = HessianRootInputs {
            design: &design,
            weights: weights.view(),
            penalties: std::slice::from_ref(&penalty),
            lambdas: &[lambda],
            data_root: None,
        };
        assert!(
            root_scale_hessian_operator(
                &inputs,
                &h,
                None,
            )
            .is_none(),
            "a root with an unresolved mode must not install a positive-definite operator"
        );
    }
}
