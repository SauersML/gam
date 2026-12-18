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
    use super::super::reml_outer_engine::{
        BlockRootDrift, EigenbasisDrift, HessianFactorization, InvertedSpan, grade_inner_mode_fold,
    };
    use super::*;
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;

    /// An orthogonal matrix from plane rotations. On the axes the assembled matrix is exact.
    fn turned_axes(p: usize) -> Array2<f64> {
        let mut q = Array2::<f64>::eye(p);
        for i in 0..p {
            for j in (i + 1)..p {
                let (sin, cos) = (0.29 + 0.23 * (i as f64) + 0.07 * (j as f64)).sin_cos();
                for row in 0..p {
                    let (a, b) = (q[[row, i]], q[[row, j]]);
                    q[[row, i]] = cos * a - sin * b;
                    q[[row, j]] = sin * a + cos * b;
                }
            }
        }
        q
    }

    /// Rows `√d_i·q_iᵀ` over the leading columns of `q`: a root of `Q·diag(d)·Qᵀ`.
    fn mode_rows(q: &Array2<f64>, sizes: &[f64]) -> Array2<f64> {
        Array2::from_shape_fn((sizes.len(), q.nrows()), |(i, c)| sizes[i].sqrt() * q[[c, i]])
    }

    /// `H = Q·(diag(data) + Σ_k λ_k·diag(d_k))·Qᵀ` with its parts: every number about it is known.
    struct Known {
        axes: Array2<f64>,
        data: Vec<f64>,
        /// The leading entries of `d_k`, and `λ_k`.
        penalties: Vec<(Vec<f64>, f64)>,
        design: DesignMatrix,
        roots: Vec<CanonicalPenalty>,
    }

    /// The conditioning of a logistic fit to prostate cancers (#2644): three directions under a
    /// penalty at 6e11 beside data curvatures of 100 and less.
    const RAILED: ([f64; 3], f64) = ([1.0, 0.7, 0.44], 6.193e11);

    impl Known {
        fn new(p: usize, data: &[f64], penalties: &[(&[f64], f64)]) -> Self {
            let axes = turned_axes(p);
            let roots = penalties
                .iter()
                .map(|(sizes, _)| CanonicalPenalty::from_dense_root(mode_rows(&axes, sizes), p));
            Self {
                data: data.to_vec(),
                penalties: penalties.iter().map(|(d, lambda)| (d.to_vec(), *lambda)).collect(),
                design: DesignMatrix::from(mode_rows(&axes, data)),
                roots: roots.collect(),
                axes,
            }
        }

        fn railed(data: &[f64]) -> Self {
            Self::new(6, data, &[(&RAILED.0, RAILED.1)])
        }

        /// What penalty `k` adds to the curvature of mode `i`.
        fn share(&self, k: usize, i: usize) -> f64 {
            let (sizes, lambda) = &self.penalties[k];
            lambda * sizes.get(i).copied().unwrap_or(0.0)
        }

        fn curvatures(&self) -> Vec<f64> {
            let of_data = |i: usize| self.data.get(i).copied().unwrap_or(0.0);
            let of_penalties =
                |i: usize| (0..self.penalties.len()).map(|k| self.share(k, i)).sum::<f64>();
            (0..self.axes.nrows()).map(|i| of_data(i) + of_penalties(i)).collect()
        }

        fn logdet(&self) -> f64 {
            self.curvatures().iter().map(|size| size.ln()).sum()
        }

        fn hessian(&self) -> Array2<f64> {
            let turned = |sizes: &[f64]| {
                let rows = mode_rows(&self.axes, sizes);
                rows.t().dot(&rows)
            };
            let data = turned(&self.data);
            self.penalties.iter().fold(data, |sum, (sizes, lambda)| sum + turned(sizes) * *lambda)
        }

        fn operator(
            &self,
            hessian: &Array2<f64>,
            assembled: Option<(&[f64], f64)>,
        ) -> Option<DenseSpectralOperator> {
            let weights = Array1::<f64>::ones(self.data.len());
            let inputs = HessianRootInputs {
                design: &self.design,
                weights: weights.view(),
                penalties: &self.roots,
                lambdas: &self.penalties.iter().map(|own| own.1).collect::<Vec<_>>(),
                data_root: None,
            };
            root_scale_hessian_operator(&inputs, hessian, assembled)
        }
    }

    /// Where the assembled matrix has lost its weak modes (#2644), the root has their value, and
    /// their inverse and derivatives too (#2834): better values alone left the gradient and the
    /// Newton step with the assembled spectrum. The assembled error bound asks for the root there,
    /// and not for a matrix whose spectrum is good.
    #[test]
    fn a_root_has_the_weak_modes_that_the_assembled_matrix_has_lost() {
        let known = Known::railed(&[105.0, 15.5, 8.1, 3.3, 1.03, 0.1627]);
        let h = known.hessian();
        let (sizes, _) = h.eigh(Side::Lower).expect("a spectrum");
        let assembled: f64 = sizes.iter().map(|size| size.ln()).sum();
        let curvatures = known.curvatures();
        let mut spectrum = curvatures.clone();
        spectrum.sort_by(f64::total_cmp);
        assert!(assembled_logdet_error_bound(&spectrum) > 1.0e-3);
        assert!(!assembled_logdet_is_resolved(&spectrum, assembled));

        let root = known.operator(&h, Some((&spectrum, assembled))).expect("the root of H");
        let exact = known.logdet();
        assert!((root.logdet() - exact).abs() <= 1.0e-9 * exact, "{} and {exact}", root.logdet());
        for i in 3..6 {
            let mode = known.axes.column(i).to_owned();
            let off = &root.solve(&mode) * curvatures[i] - &mode;
            assert!(off.dot(&off).sqrt() < 2.0e-8, "the inverse of mode {i} is off by {off}");
            let along = Array2::from_shape_fn((6, 6), |(a, b)| mode[a] * mode[b]);
            let first = root.trace_logdet_gradient(&along) * curvatures[i];
            let second = root.trace_logdet_hessian_cross(&along, &along) * curvatures[i].powi(2);
            assert!((first - 1.0).abs() < 2.0e-8 && (second + 1.0).abs() < 4.0e-8);
        }

        let good = [1.0_f64, 2.0, 3.5, 10.0];
        assert!(assembled_logdet_is_resolved(&good, 70.0_f64.ln()));
        assert!(assembled_logdet_error_bound(&good) < 1.0e2 * f64::EPSILON);
    }

    /// The bound covers every error that an eigensolver may make, the shift of all modes by
    /// `p·ε·σ_max` too. A fit of twenty smooths to a hundred rows has sixty weak modes beside its
    /// penalized ones. With only the weakest one counted, the root was refused as too far away, and
    /// the criterion jumped by 0.3 between neighbours in `ρ`.
    #[test]
    fn the_assembled_error_bound_counts_every_weak_mode() {
        let weak = (0..60).map(|i| 0.2 + 0.2 * f64::from(i) / 60.0);
        let spectrum: Vec<f64> = weak.chain(std::iter::repeat_n(2.0e11, 120)).collect();
        let shift = 180.0 * f64::EPSILON * 2.0e11;
        let moved: f64 = spectrum.iter().map(|size| (1.0 + shift / size).ln()).sum();
        assert!(moved > 16.0 * shift / 0.2, "one mode is enough here: {moved}");
        assert!(moved <= assembled_logdet_error_bound(&spectrum), "{moved}");
    }

    /// An assembled matrix with a negative eigenvalue beyond its rounding is refused, and the root
    /// tells whether the assembly was at fault (#2735). If it reproduces the matrix to rounding and
    /// resolves every mode, it has the value. A matrix it doesn't reproduce stays refused, and so
    /// does one with a mode that nothing holds.
    #[test]
    fn a_root_decides_about_a_matrix_that_was_refused_2735() {
        let known = Known::railed(&[105.0, 15.5, 8.1, 3.3, 1.03, 0.005]);
        let weak = known.axes.column(5).to_owned();
        let shifted = |by: f64| {
            known.hessian() + Array2::from_shape_fn((6, 6), |(a, b)| by * weak[a] * weak[b])
        };
        // Twelve times the band of the spectrum, and within the rounding of the entries.
        let h = shifted(-0.015);
        let refusal = DenseSpectralOperator::from_symmetric_on_identified_subspace(&h, 3).err();
        assert!(refusal.is_some_and(|reason| reason.contains("resolved curvature")));
        let root = known.operator(&h, None).expect("the root of H");
        let exact = known.logdet();
        assert!((root.logdet() - exact).abs() <= 1.0e-9 * exact, "{} and {exact}", root.logdet());
        assert!(known.operator(&shifted(-15.0), None).is_none());

        let loose = Known::railed(&[105.0, 15.5, 8.1, 3.3, 1.03]);
        assert!(loose.operator(&loose.hessian(), None).is_none());
    }

    /// A mode that only the root resolves is a mode and not a fold of the inner solution, and the
    /// error it reports for `log|H|` is the root's: 16 would be the assembled matrix's.
    #[test]
    fn a_mode_only_the_root_resolves_is_not_a_fold() {
        let known = Known::railed(&[105.0, 15.5, 8.1, 3.3, 1.03, 5.0e-5]);
        let h = known.hessian();
        let root = known.operator(&h, None).expect("the root of H");
        let grade = |span: Option<InvertedSpan>| {
            grade_inner_mode_fold(&span.expect("a span"), 1.0, None).expect("a grade")
        };
        let resolved = grade(InvertedSpan::from_dense_spectral(&root));
        assert!(resolved.is_valid(), "{resolved}");
        assert!((resolved.sigma / 5.0e-5 - 1.0).abs() < 1.0e-6, "{resolved}");
        let (values, vectors) = h.eigh(Side::Lower).expect("a spectrum");
        let assembled = grade(Some(InvertedSpan::from_eigenpairs(vectors, values.to_vec())));
        assert!(!assembled.is_valid(), "{assembled}");
        let bound = root.logdet_forward_error().expect("the root's error");
        assert!((root.logdet() - known.logdet()).abs() <= bound && bound < 1.0e-6, "{bound}");
    }

    /// The derivatives of `log|H|` in `ρ` at a railed penalty beside weak modes in its null space,
    /// against `Σ_i s_ki/h_i` (#2959), `Σ_i s_ki(h_i − s_ki)/h_i²` and `−Σ_i s_kis_li/h_i²`. They come
    /// from the root's left singular vectors. From the eigenvectors the second derivative was
    /// rounding over the square of a weak mode: a fit of 10⁵ rows had −6e4 there and could not move.
    #[test]
    fn the_derivatives_in_rho_are_exact_at_a_railed_penalty() {
        let known = Known::new(4, &[100.0, 30.0, 3.0e-6, 3.0e-7], &[(&[1.0, 0.6], 3.0e7)]);
        let root = known.operator(&known.hessian(), None).expect("the root of H");
        let sizes = known.curvatures();
        let exact: f64 = (0..4).map(|i| known.share(0, i) / sizes[i]).sum();
        let from_left = root.root_penalty_mode_terms(0, 3.0e7).expect("the penalty's rows").sum();
        let scaled = &known.roots[0].root * 3.0e7_f64.sqrt();
        let from_vectors = root.trace_logdet_block_root(scaled.view(), 0, 4);
        // The rounding `6ε·σ_max` of the decomposition turns a singular vector by no more than its
        // ratio to the smallest gap (Wedin).
        let of_root: Vec<f64> = sizes.iter().map(|size| size.sqrt()).collect();
        let gap = (of_root[2] - of_root[3]).min(of_root[0] - of_root[1]);
        let bound = 32.0_f64.sqrt() * 6.0 * f64::EPSILON * of_root[0] / gap;
        assert!((from_left - exact).abs() <= bound, "{from_left} and {exact} within {bound:e}");
        assert!((from_vectors - exact).abs() <= bound, "{from_vectors} and {exact}");
        // They are those of the strength that the root was taken at.
        assert!(root.root_penalty_mode_terms(0, 6.0e7).is_none());

        let known = Known::new(
            6,
            &[105.0, 15.5, 8.1, 3.3, 1.03, 5.0e-3],
            &[(&[1.0, 0.7], 1.2e15), (&[0.3, 0.0, 0.44], 2.5)],
        );
        let root = known.operator(&known.hessian(), None).expect("the root of H");
        let sizes = known.curvatures();
        // What the decomposition resolves of the weakest mode.
        let softest = root.raw_spectrum().iter().copied().fold(f64::INFINITY, f64::min);
        let resolution = root.root.as_ref().expect("a root").band / softest.sqrt();
        let block = |k: usize| BlockRootDrift {
            root: known.roots[k].root.view(),
            start: 0,
            end: 6,
            scale: known.penalties[k].1,
        };
        let drift = |k: usize| EigenbasisDrift::Root { penalty: Some(k), root: block(k) };
        let cross = root.trace_logdet_hessian_crosses(vec![drift(0), drift(1)])[[0, 1]];
        let sum = |term: &dyn Fn(usize) -> f64| {
            (0..6).map(|i| term(i) / sizes[i].powi(2)).sum::<f64>()
        };
        let share = |k: usize, i: usize| known.share(k, i);
        for (name, found, exact) in [
            (
                "of the railed one",
                root.fused_logdet_hessian_diagonal_block(0, &block(0)),
                sum(&|i| share(0, i) * (known.data[i] + share(1, i))),
            ),
            (
                "of the other",
                root.fused_logdet_hessian_diagonal_block(1, &block(1)),
                sum(&|i| share(1, i) * (known.data[i] + share(0, i))),
            ),
            ("between them", cross, -sum(&|i| share(0, i) * share(1, i))),
        ] {
            let off: f64 = found - exact;
            assert!(off.abs() <= resolution * exact.abs(), "{name}: {found:e} and {exact:e}");
        }
    }

    /// The root of the data depends on the design and the weights alone. It is formed once for each
    /// vector of weights, to the bit, and gives the same value as a fresh one.
    #[test]
    fn the_data_root_is_formed_once_for_its_weights() {
        let known = Known::railed(&[105.0, 15.5, 8.1, 3.3, 1.03, 0.005]);
        let cache = DataRootCache::default();
        let penalty = &known.roots[0];
        let price = |weights: &Array1<f64>, lambda: f64, data_root: Option<&DataRootCache>| {
            let rows = mode_rows(&known.axes, &known.data);
            let weighted = &rows * &weights.view().insert_axis(ndarray::Axis(1));
            let mut hessian = rows.t().dot(&weighted);
            penalty.accumulate_weighted(&mut hessian, lambda);
            let inputs = HessianRootInputs {
                design: &known.design,
                weights: weights.view(),
                penalties: &known.roots,
                lambdas: &[lambda],
                data_root,
            };
            root_scale_hessian_operator(&inputs, &hessian, None).expect("the root of H").logdet()
        };
        let stored = |weights: &Array1<f64>| cache.lookup(weights.view()).expect("a stored root");
        let unit = Array1::<f64>::ones(6);
        let mut moved = unit.clone();
        moved[2] = 1.0 + f64::EPSILON;

        assert_eq!(price(&unit, 3.0e2, Some(&cache)), price(&unit, 3.0e2, None));
        let first = stored(&unit);
        assert_eq!(price(&unit, 6.193e11, Some(&cache)), price(&unit, 6.193e11, None));
        assert!(std::sync::Arc::ptr_eq(&first, &stored(&unit)));
        assert!(cache.lookup(moved.view()).is_none());
        assert_eq!(price(&moved, 3.0e2, Some(&cache)), price(&moved, 3.0e2, None));
        assert!(!std::sync::Arc::ptr_eq(&first, &stored(&moved)));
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
        let q = turned_axes(p);
        // Cosines of distinct frequencies are orthogonal over the row midpoints.
        let left = Array2::from_shape_fn((n, p), |(i, j)| {
            let angle = std::f64::consts::PI * (j + 1) as f64 * (i as f64 + 0.5) / n as f64;
            angle.cos() * (2.0 / n as f64).sqrt()
        });
        let weights = Array1::from_shape_fn(n, |i| 0.25 + (i % 7) as f64);
        let rows = Array2::from_shape_fn((n, p), |(i, j)| {
            (0..p).map(|m| left[[i, m]] * singular[m] * q[[j, m]]).sum::<f64>() / weights[i].sqrt()
        });
        let design = DesignMatrix::from(rows);
        let root_on = |threads: usize, governor: &MemoryGovernor| {
            let inputs = HessianRootInputs {
                design: &design,
                weights: weights.view(),
                penalties: &[],
                lambdas: &[],
                data_root: None,
            };
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
            let root = pool.expect("a thread pool").install(|| data_root_rows(&inputs, governor));
            root.expect("the data root")
        };
        let root = root_on(1, MemoryGovernor::global());
        assert_eq!(root.rows.len(), p);
        for memory in [1 << 30, 1] {
            let other = root_on(4, &MemoryGovernor::with_budget_bytes(memory));
            assert_eq!(root.rows, other.rows);
            assert_eq!(root.column_norms, other.column_norms);
        }

        let stacked = Array2::from_shape_fn((p, p), |(i, j)| root.rows[i][j]);
        let (_, found, _) = stacked.svd(false, false).expect("the root's singular values");
        for (found, expected) in found.iter().zip(singular) {
            let off = (found - expected).abs();
            assert!(off <= 64.0 * f64::EPSILON * singular[0], "{found:e} and {expected:e}");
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
}
