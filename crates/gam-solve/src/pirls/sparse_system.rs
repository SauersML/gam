//! Whether a fit solves in sparse storage, and the sparse penalized system
//! `XᵀWX + S_λ` it then works with.

use super::*;
use gam_linalg::matrix::SparseDesignMatrix;
use gam_linalg::sparse_exact::{
    SparseExactFactor, add_symmetric_upper, dense_to_sparse_symmetric_upper, factorize_sparse_spd,
};

pub(crate) struct SparsePirlsDecision {
    pub path: PirlsLinearSolvePath,
    pub reason: &'static str,
    pub p: usize,
    pub nnz_x: Option<usize>,
    pub nnz_xtwx_symbolic: Option<usize>,
    pub nnz_s_lambda: Option<usize>,
    pub nnz_h_est: Option<usize>,
    pub density_h_est: Option<f64>,
}

pub(crate) fn fmt_opt_usize(v: Option<usize>) -> String {
    v.map(|v| v.to_string()).unwrap_or_else(|| "na".to_string())
}

pub(crate) fn fmt_opt_f64(v: Option<f64>) -> String {
    v.map(|v| format!("{v:.4}"))
        .unwrap_or_else(|| "na".to_string())
}

impl SparsePirlsDecision {
    pub(crate) fn path_str(&self) -> &'static str {
        match self.path {
            PirlsLinearSolvePath::DenseTransformed => "dense_transformed",
            PirlsLinearSolvePath::SparseNative => "sparse_native",
        }
    }

    pub(crate) fn format_fields(&self, path: &str) -> String {
        format!(
            "path={path} reason={} p={} nnz_x={} nnz_xtwx_symbolic={} nnz_s_lambda={} nnz_h_est={} density_h_est={}",
            self.reason,
            self.p,
            fmt_opt_usize(self.nnz_x),
            fmt_opt_usize(self.nnz_xtwx_symbolic),
            fmt_opt_usize(self.nnz_s_lambda),
            fmt_opt_usize(self.nnz_h_est),
            fmt_opt_f64(self.density_h_est),
        )
    }

    /// Emit at `debug`, beside the `[reml-geometry]` verdict this is the twin
    /// of (#2569). Both gates ask "is this design's penalized Hessian sparse
    /// enough", and only this one measures a density — but it once sat a level
    /// below, so a `-v` trace showed the REML gate saying
    /// `density_h_est=na` on a route that decided before measuring, with the
    /// measurement that would have answered the question suppressed one gate
    /// away. Volume stays bounded by the dedup below: a distinct decision logs
    /// once, then only at repetition counts that are powers of two.
    pub(crate) fn log_once(&self) {
        let path = self.path_str();
        let key = self.format_fields(path);
        let repetition_count = pirls_decision_repetition_count(key.clone());
        if repetition_count == 1 {
            log::debug!("[pirls-path] {key}");
            return;
        }

        if should_log_pirls_decision_summary(repetition_count) {
            log::debug!(
                "[pirls-path] repeated path={} reason={} count={} (suppressing identical decisions)",
                path,
                self.reason,
                repetition_count,
            );
        }
    }
}

pub(crate) fn pirls_decision_repetition_count(log_key: String) -> usize {
    static PIRLS_DECISION_LOG_COUNTS: OnceLock<Mutex<HashMap<String, usize>>> = OnceLock::new();
    let counts = PIRLS_DECISION_LOG_COUNTS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut counts = counts.lock().expect("pirls decision log counter poisoned");
    let count = counts.entry(log_key).or_insert(0);
    *count += 1;
    *count
}

pub(crate) fn should_log_pirls_decision_summary(repetition_count: usize) -> bool {
    repetition_count > 1 && repetition_count.is_power_of_two()
}

pub(crate) const SPARSE_NATIVE_MAX_H_DENSITY: f64 = 0.30;

/// Stored entries of the upper triangles of `XᵀWX`, of `S_λ` and of their sum.
pub(crate) struct SparsePenalizedSystemStats {
    pub(crate) nnz_xtwx: usize,
    pub(crate) nnz_s_lambda: usize,
    pub(crate) nnz_h: usize,
    /// `nnz_h` as a share of a full upper triangle.
    pub(crate) density: f64,
}

impl SparsePenalizedSystemStats {
    pub(crate) fn new(
        x: &SparseDesignMatrix,
        s_lambda: &Array2<f64>,
    ) -> Result<Self, EstimationError> {
        let xtwx = x.gram_symbolic().map_err(EstimationError::InvalidInput)?;
        let p = x.ncols();
        let (mut nnz_s_lambda, mut nnz_h) = (0, 0);
        for (col, penalty) in s_lambda.rows().into_iter().enumerate() {
            let rows = &xtwx.row_idx()[xtwx.col_range(col)];
            nnz_h += rows.len();
            for (row, &value) in penalty.iter().take(col + 1).enumerate() {
                nnz_s_lambda += usize::from(value != 0.0);
                if (value != 0.0 || row == col) && rows.binary_search(&row).is_err() {
                    nnz_h += 1;
                }
            }
        }
        Ok(Self {
            nnz_xtwx: xtwx.row_idx().len(),
            nnz_s_lambda,
            nnz_h,
            density: nnz_h as f64 / (p * (p + 1) / 2).max(1) as f64,
        })
    }
}

/// `XᵀWX + S_λ` as an upper triangle that stores its whole diagonal. `kept_xtwx` is
/// the product itself, where the caller has it.
pub(super) fn sparse_penalized_hessian(
    x: &SparseDesignMatrix,
    weights: &Array1<f64>,
    s_lambda: &SparseColMat<usize, f64>,
    kept_xtwx: Option<&SparseColMat<usize, f64>>,
) -> Result<SparseColMat<usize, f64>, EstimationError> {
    match kept_xtwx {
        Some(xtwx) => Ok(add_symmetric_upper(xtwx, s_lambda)),
        None => x
            .xt_diag_x_upper(weights)
            .map(|xtwx| add_symmetric_upper(&xtwx, s_lambda))
            .map_err(EstimationError::InvalidInput),
    }
}

#[derive(Clone)]
pub struct SparsePenalizedSystem {
    pub h_sparse: SparseColMat<usize, f64>,
    pub factor: SparseExactFactor,
}

pub fn assemble_and_factor_sparse_penalized_system(
    x: &SparseDesignMatrix,
    weights: &Array1<f64>,
    s_lambda: &Array2<f64>,
    kept_xtwx: Option<&SparseColMat<usize, f64>>,
) -> Result<SparsePenalizedSystem, EstimationError> {
    let start = std::time::Instant::now();
    let s_lambda = dense_to_sparse_symmetric_upper(s_lambda);
    let h_sparse = sparse_penalized_hessian(x, weights, &s_lambda, kept_xtwx)?;
    let factor = factorize_sparse_spd(&h_sparse)?;
    log::debug!(
        "[STAGE] logdet H (sparse Cholesky) p={} elapsed={:.3}s",
        h_sparse.nrows(),
        start.elapsed().as_secs_f64(),
    );
    Ok(SparsePenalizedSystem { h_sparse, factor })
}
