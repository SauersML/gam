//! How the designs of a joint fit move with the hyperparameters `ψ`: the operators that embed one
//! term's derivatives among a block's columns or lift them over a time basis, the derivative of one
//! block's design as the fit reads it ([`PsiDesignMap`]), and the joint curvature it moves.

use super::*;
use gam_linalg::matrix::{EmbeddedColumnBlock, dense_rowwise_kronecker};
use gam_problem::BasisError;
use gam_runtime::resource::{DerivativeStorageMode, ResourcePolicy};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Weak;

/// The derivatives of one term's design among all columns of its block.
pub struct EmbeddedPsiDerivatives {
    term: Arc<dyn CustomFamilyPsiDerivativeOperator>,
    columns: Range<usize>,
    total_p: usize,
}

impl EmbeddedPsiDerivatives {
    pub fn new(
        term: Arc<dyn CustomFamilyPsiDerivativeOperator>,
        columns: Range<usize>,
        total_p: usize,
    ) -> Result<Self, CustomFamilyError> {
        if term.p_out() != columns.len() || columns.end > total_p {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "a design derivative of width {} does not fit columns {}..{} of {total_p}",
                    term.p_out(),
                    columns.start,
                    columns.end
                ),
            });
        }
        Ok(Self { term, columns, total_p })
    }

    fn among_all_columns(&self, term: &Array2<f64>) -> Array2<f64> {
        EmbeddedColumnBlock::new(term, self.columns.clone(), self.total_p).materialize()
    }
}

impl CustomFamilyPsiDerivativeOperator for EmbeddedPsiDerivatives {
    fn n_data(&self) -> usize {
        self.term.n_data()
    }

    fn p_out(&self) -> usize {
        self.total_p
    }

    fn forward(
        &self,
        derivative: PsiDerivative,
        u: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError> {
        assert_eq!(u.len(), self.total_p);
        self.term.forward(derivative, &u.slice(s![self.columns.clone()]))
    }

    fn transpose(
        &self,
        derivative: PsiDerivative,
        v: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError> {
        let mut out = Array1::zeros(self.total_p);
        out.slice_mut(s![self.columns.clone()]).assign(&self.term.transpose(derivative, v)?);
        Ok(out)
    }

    fn row_chunk(
        &self,
        derivative: PsiDerivative,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, BasisError> {
        Ok(self.among_all_columns(&self.term.row_chunk(derivative, rows)?))
    }

    fn row_into(
        &self,
        derivative: PsiDerivative,
        row: usize,
        mut out: ArrayViewMut1<'_, f64>,
    ) -> Result<(), BasisError> {
        out.fill(0.0);
        self.term.row_into(derivative, row, out.slice_mut(s![self.columns.clone()]))
    }

    fn matrix(&self, derivative: PsiDerivative) -> Result<Array2<f64>, BasisError> {
        Ok(self.among_all_columns(&self.term.matrix(derivative)?))
    }
}

/// The derivatives of a term's design in the coordinate `axis`, as matrices.
struct DensePsiDerivatives {
    axis: usize,
    first: Array2<f64>,
    /// The derivatives of `first` in each coordinate that has one, its own among them.
    second: HashMap<usize, Array2<f64>>,
}

impl DensePsiDerivatives {
    fn get(&self, derivative: PsiDerivative) -> Result<&Array2<f64>, BasisError> {
        let known = match derivative {
            PsiDerivative::First(axis) if axis == self.axis => Some(&self.first),
            PsiDerivative::Second(axis, other) if axis == self.axis => self.second.get(&other),
            _ => None,
        };
        known.ok_or_else(|| {
            BasisError::Other(format!("the matrices of axis {} have no {derivative:?}", self.axis))
        })
    }
}

impl CustomFamilyPsiDerivativeOperator for DensePsiDerivatives {
    fn n_data(&self) -> usize {
        self.first.nrows()
    }

    fn p_out(&self) -> usize {
        self.first.ncols()
    }

    fn forward(
        &self,
        derivative: PsiDerivative,
        u: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError> {
        Ok(self.get(derivative)?.dot(u))
    }

    fn transpose(
        &self,
        derivative: PsiDerivative,
        v: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError> {
        Ok(gam_linalg::faer_ndarray::fast_atv(self.get(derivative)?, v))
    }

    fn row_chunk(
        &self,
        derivative: PsiDerivative,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, BasisError> {
        Ok(self.get(derivative)?.slice(s![rows, ..]).to_owned())
    }

    fn row_into(
        &self,
        derivative: PsiDerivative,
        row: usize,
        mut out: ArrayViewMut1<'_, f64>,
    ) -> Result<(), BasisError> {
        out.assign(&self.get(derivative)?.row(row));
        Ok(())
    }
}

/// The derivatives of one term's design in the coordinate `axis`, given as matrices over the term's
/// own columns, among all columns of its block. `second_cross` has the derivatives of `first` in
/// other coordinates.
pub fn build_embedded_dense_psi_operator(
    first: &Array2<f64>,
    second_diag: &Array2<f64>,
    second_cross: Option<&Vec<(usize, Array2<f64>)>>,
    columns: Range<usize>,
    total_p: usize,
    axis: usize,
) -> Result<Arc<dyn CustomFamilyPsiDerivativeOperator>, CustomFamilyError> {
    let mut second: HashMap<usize, Array2<f64>> =
        second_cross.into_iter().flatten().cloned().collect();
    second.insert(axis, second_diag.clone());
    if let Some((other, matrix)) = second.iter().find(|(_, matrix)| matrix.dim() != first.dim()) {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "the derivative of a design in axes {axis} and {other} is {:?}, its first is {:?}",
                matrix.dim(),
                first.dim()
            ),
        });
    }
    let term = Arc::new(DensePsiDerivatives { axis, first: first.clone(), second });
    Ok(Arc::new(EmbeddedPsiDerivatives::new(term, columns, total_p)?))
}

/// The derivatives of a design whose row `i` is `x_i ⊗ t_i`, once for each time basis `t`, one below
/// the other. Only `x` moves.
struct RowwiseKroneckerPsiDerivatives {
    base: Arc<dyn CustomFamilyPsiDerivativeOperator>,
    time_bases: Vec<Arc<Array2<f64>>>,
    n_per_block: usize,
    p_time: usize,
}

impl RowwiseKroneckerPsiDerivatives {
    /// Each time basis with the rows of the whole design it stands for.
    fn blocks(&self) -> impl Iterator<Item = (Range<usize>, &Array2<f64>)> {
        let n = self.n_per_block;
        self.time_bases.iter().enumerate().map(move |(k, time)| (k * n..(k + 1) * n, time.as_ref()))
    }
}

impl CustomFamilyPsiDerivativeOperator for RowwiseKroneckerPsiDerivatives {
    fn n_data(&self) -> usize {
        self.n_per_block * self.time_bases.len()
    }

    fn p_out(&self) -> usize {
        self.base.p_out() * self.p_time
    }

    fn forward(
        &self,
        derivative: PsiDerivative,
        u: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError> {
        assert_eq!(u.len(), self.p_out());
        let mut out = Array1::zeros(self.n_data());
        let step = self.p_time as isize;
        for t in 0..self.p_time {
            let along = u.slice(s![t..;step]).to_owned();
            let moved = self.base.forward(derivative, &along.view())?;
            for (rows, time) in self.blocks() {
                let mut block = out.slice_mut(s![rows]);
                block += &(&moved * &time.column(t));
            }
        }
        Ok(out)
    }

    fn transpose(
        &self,
        derivative: PsiDerivative,
        v: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError> {
        assert_eq!(v.len(), self.n_data());
        let mut out = Array1::zeros(self.p_out());
        let step = self.p_time as isize;
        for t in 0..self.p_time {
            let mut column = out.slice_mut(s![t..;step]);
            for (rows, time) in self.blocks() {
                let weighted = &v.slice(s![rows]) * &time.column(t);
                column += &self.base.transpose(derivative, &weighted.view())?;
            }
        }
        Ok(out)
    }

    fn row_chunk(
        &self,
        derivative: PsiDerivative,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, BasisError> {
        assert!(rows.end <= self.n_data());
        let mut out = Array2::zeros((rows.len(), self.p_out()));
        for (block, time) in self.blocks() {
            let (start, end) = (rows.start.max(block.start), rows.end.min(block.end));
            if start < end {
                let local = start - block.start..end - block.start;
                let base = self.base.row_chunk(derivative, local.clone())?;
                out.slice_mut(s![start - rows.start..end - rows.start, ..])
                    .assign(&dense_rowwise_kronecker(base.view(), time.slice(s![local, ..])));
            }
        }
        Ok(out)
    }

    fn matrix(&self, derivative: PsiDerivative) -> Result<Array2<f64>, BasisError> {
        let base = self.base.matrix(derivative)?;
        let mut out = Array2::zeros((self.n_data(), self.p_out()));
        for (rows, time) in self.blocks() {
            let lifted = dense_rowwise_kronecker(base.view(), time.view());
            out.slice_mut(s![rows, ..]).assign(&lifted);
        }
        Ok(out)
    }
}

pub fn build_rowwise_kronecker_psi_operator(
    base: Arc<dyn CustomFamilyPsiDerivativeOperator>,
    time_bases: Vec<Arc<Array2<f64>>>,
) -> Result<Arc<dyn CustomFamilyPsiDerivativeOperator>, CustomFamilyError> {
    let (n_per_block, p_time) = time_bases.first().map_or((0, 0), |time| time.dim());
    if n_per_block != base.n_data()
        || time_bases.iter().any(|time| time.dim() != (n_per_block, p_time))
    {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "time bases of shapes {:?} do not lift a design derivative of {} rows",
                time_bases.iter().map(|time| time.dim()).collect::<Vec<_>>(),
                base.n_data()
            ),
        });
    }
    Ok(Arc::new(RowwiseKroneckerPsiDerivatives { base, time_bases, n_per_block, p_time }))
}

/// One derivative of a design, on a range of its rows.
#[derive(Clone)]
pub struct CustomFamilyPsiDesignAction {
    operator: Arc<dyn CustomFamilyPsiDerivativeOperator>,
    derivative: PsiDerivative,
    row_range: Range<usize>,
}

impl CustomFamilyPsiDesignAction {
    fn new(
        operator: &Arc<dyn CustomFamilyPsiDerivativeOperator>,
        derivative: PsiDerivative,
        (n, p): (usize, usize),
        row_range: Range<usize>,
        label: &str,
    ) -> Result<Self, CustomFamilyError> {
        // Another width is an error of the coordinate frame, not a design that stands still.
        if (operator.n_data(), operator.p_out()) != (n, p) {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "{label}: the design's derivative is {}x{}, the design {n}x{p}",
                    operator.n_data(),
                    operator.p_out(),
                ),
            });
        }
        Ok(Self { operator: Arc::clone(operator), derivative, row_range })
    }

    pub fn nrows(&self) -> usize {
        self.row_range.len()
    }

    pub fn ncols(&self) -> usize {
        self.operator.p_out()
    }

    /// The operator's rows behind `rows` of this action.
    fn absolute_rows(&self, rows: Range<usize>) -> Result<Range<usize>, CustomFamilyError> {
        check_psi_rows(&rows, self.nrows(), "design derivative")?;
        Ok(self.row_range.start + rows.start..self.row_range.start + rows.end)
    }

    pub fn forward_mul(&self, u: ArrayView1<'_, f64>) -> Array1<f64> {
        self.operator
            .forward(self.derivative, &u)
            .expect("radial scalar evaluation failed during implicit psi forward_mul")
            .slice(s![self.row_range.clone()])
            .to_owned()
    }

    pub fn transpose_mul(&self, v: ArrayView1<'_, f64>) -> Array1<f64> {
        assert_eq!(v.len(), self.nrows());
        let total_rows = self.operator.n_data();
        let expanded = (self.row_range != (0..total_rows)).then(|| {
            let mut expanded = Array1::<f64>::zeros(total_rows);
            expanded.slice_mut(s![self.row_range.clone()]).assign(&v);
            expanded
        });
        let v = expanded.as_ref().map_or(v, |expanded| expanded.view());
        self.operator
            .transpose(self.derivative, &v)
            .expect("radial scalar evaluation failed during implicit psi transpose_mul")
    }

    pub fn row_chunk(&self, rows: Range<usize>) -> Result<Array2<f64>, CustomFamilyError> {
        self.operator
            .row_chunk(self.derivative, self.absolute_rows(rows)?)
            .map_err(|e| CustomFamilyError::BasisDecompositionFailed { reason: e.to_string() })
    }

    pub fn row_vector(&self, row: usize) -> Result<Array1<f64>, CustomFamilyError> {
        let row = self.absolute_rows(row..row + 1)?.start;
        let mut out = Array1::<f64>::zeros(self.ncols());
        self.operator
            .row_into(self.derivative, row, out.view_mut())
            .map_err(|e| CustomFamilyError::BasisDecompositionFailed { reason: e.to_string() })?;
        Ok(out)
    }
}

/// The operator both ψ axes act on; `None` where they share none, and the design has no
/// derivative `∂²X/∂ψ_i∂ψ_j` across the pair.
///
/// The axes of one anisotropic group share an operator, and a coordinate shares its own with
/// itself (gam#1607). A smooth with a single length scale carries no group and numbers its axis
/// 0, so two such smooths of one block agree in both, and only their operators tell them apart.
pub fn shared_psi_operator<'a>(
    deriv_i: &'a CustomFamilyBlockPsiDerivative,
    deriv_j: &CustomFamilyBlockPsiDerivative,
) -> Option<&'a Arc<dyn CustomFamilyPsiDerivativeOperator>> {
    let operator = deriv_i.implicit_operator.as_ref()?;
    let shared = match (deriv_i.implicit_group_id, deriv_j.implicit_group_id) {
        (Some(group_i), Some(group_j)) => group_i == group_j,
        (None, None) => deriv_j
            .implicit_operator
            .as_ref()
            .is_some_and(|other| Arc::ptr_eq(operator, other)),
        _ => false,
    };
    shared.then_some(operator)
}

/// How the design of one block moves with one hyperparameter or with two, on a range of its rows.
#[derive(Clone)]
pub enum PsiDesignMap {
    /// It stands still.
    Zero {
        nrows: usize,
        ncols: usize,
    },
    Dense {
        matrix: Arc<Array2<f64>>,
    },
    Operator {
        action: CustomFamilyPsiDesignAction,
    },
}

impl PsiDesignMap {
    pub fn nrows(&self) -> usize {
        match self {
            Self::Zero { nrows, .. } => *nrows,
            Self::Dense { matrix } => matrix.nrows(),
            Self::Operator { action } => action.nrows(),
        }
    }

    pub fn ncols(&self) -> usize {
        match self {
            Self::Zero { ncols, .. } => *ncols,
            Self::Dense { matrix } => matrix.ncols(),
            Self::Operator { action } => action.ncols(),
        }
    }

    pub fn forward_mul(&self, u: ArrayView1<'_, f64>) -> Array1<f64> {
        match self {
            Self::Zero { nrows, .. } => Array1::zeros(*nrows),
            Self::Dense { matrix } => matrix.dot(&u),
            Self::Operator { action } => action.forward_mul(u),
        }
    }

    pub fn transpose_mul(&self, v: ArrayView1<'_, f64>) -> Array1<f64> {
        match self {
            Self::Zero { ncols, .. } => Array1::zeros(*ncols),
            Self::Dense { matrix } => gam_linalg::faer_ndarray::fast_atv(matrix, &v),
            Self::Operator { action } => action.transpose_mul(v),
        }
    }

    pub fn row_vector(&self, row: usize) -> Result<Array1<f64>, CustomFamilyError> {
        check_psi_rows(&(row..row + 1), self.nrows(), "design derivative")?;
        Ok(match self {
            Self::Zero { ncols, .. } => Array1::zeros(*ncols),
            Self::Dense { matrix } => matrix.row(row).to_owned(),
            Self::Operator { action } => action.row_vector(row)?,
        })
    }

    pub fn row_chunk(&self, rows: Range<usize>) -> Result<Array2<f64>, CustomFamilyError> {
        check_psi_rows(&rows, self.nrows(), "design derivative")?;
        Ok(match self {
            Self::Zero { ncols, .. } => Array2::zeros((rows.len(), *ncols)),
            Self::Dense { matrix } => matrix.slice(s![rows, ..]).to_owned(),
            Self::Operator { action } => action.row_chunk(rows)?,
        })
    }
}

pub(crate) fn is_zero_array(a: &Array2<f64>) -> bool {
    a.iter().all(|x| *x == 0.0)
}

pub struct CustomFamilyJointDesignChannel {
    pub(crate) range: Range<usize>,
    pub(crate) design: DesignMatrix,
    pub(crate) psi_derivative: Option<CustomFamilyPsiDesignAction>,
}

impl CustomFamilyJointDesignChannel {
    pub fn new<D>(
        range: Range<usize>,
        design: D,
        psi_derivative: Option<CustomFamilyPsiDesignAction>,
    ) -> Self
    where
        D: Into<DesignMatrix>,
    {
        Self {
            range,
            design: design.into(),
            psi_derivative,
        }
    }

    pub fn coefficients(&self, full: &Array1<f64>) -> Array1<f64> {
        full.slice(s![self.range.clone()]).to_owned()
    }

    pub fn apply(&self, full: &Array1<f64>) -> Array1<f64> {
        let coeffs = self.coefficients(full);
        self.design.matrixvectormultiply(&coeffs)
    }

    pub fn apply_transpose(&self, values: &Array1<f64>) -> Array1<f64> {
        self.design.transpose_vector_multiply(values)
    }
}

pub struct CustomFamilyJointDesignPairContribution {
    pub(crate) left_channel: usize,
    pub(crate) right_channel: usize,
    pub(crate) weights: Array1<f64>,
    pub(crate) drift_weights: Array1<f64>,
}

impl CustomFamilyJointDesignPairContribution {
    pub fn new(
        left_channel: usize,
        right_channel: usize,
        weights: Array1<f64>,
        drift_weights: Array1<f64>,
    ) -> Self {
        Self {
            left_channel,
            right_channel,
            weights,
            drift_weights,
        }
    }
}

pub struct CustomFamilyJointPsiOperator {
    pub(crate) total_dim: usize,
    pub(crate) channels: Vec<CustomFamilyJointDesignChannel>,
    pub(crate) pair_contributions: Vec<CustomFamilyJointDesignPairContribution>,
}

impl CustomFamilyJointPsiOperator {
    pub fn new(
        total_dim: usize,
        channels: Vec<CustomFamilyJointDesignChannel>,
        pair_contributions: Vec<CustomFamilyJointDesignPairContribution>,
    ) -> Self {
        Self {
            total_dim,
            channels,
            pair_contributions,
        }
    }

    /// Each channel's predictor at `v`, with that predictor's ψ derivative.
    fn predictors(&self, v: &Array1<f64>) -> Vec<(Array1<f64>, Option<Array1<f64>>)> {
        assert_eq!(v.len(), self.total_dim);
        self.channels
            .iter()
            .map(|channel| {
                let coefficients = v.slice(s![channel.range.clone()]);
                let moved = channel.psi_derivative.as_ref();
                (channel.apply(v), moved.map(|derivative| derivative.forward_mul(coefficients)))
            })
            .collect()
    }
}

impl HyperOperator for CustomFamilyJointPsiOperator {
    fn dim(&self) -> usize {
        self.total_dim
    }

    fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
        let predictors = self.predictors(v);
        let mut out = Array1::<f64>::zeros(self.total_dim);
        for pair in &self.pair_contributions {
            let left = &self.channels[pair.left_channel];
            let (right, right_moved) = &predictors[pair.right_channel];
            let mut contrib = left.apply_transpose(&(&pair.drift_weights * right));
            if let Some(left_derivative) = left.psi_derivative.as_ref() {
                contrib += &left_derivative.transpose_mul((&pair.weights * right).view());
            }
            if let Some(right_moved) = right_moved {
                contrib += &left.apply_transpose(&(&pair.weights * right_moved));
            }
            let mut out_slice = out.slice_mut(s![left.range.clone()]);
            out_slice += &contrib;
        }
        out
    }

    fn bilinear(&self, v: &Array1<f64>, u: &Array1<f64>) -> f64 {
        let (at_v, at_u) = (self.predictors(v), self.predictors(u));
        let mut total = 0.0;
        for pair in &self.pair_contributions {
            let (left, left_moved) = &at_u[pair.left_channel];
            let (right, right_moved) = &at_v[pair.right_channel];
            total += left.dot(&(&pair.drift_weights * right));
            if let Some(left_moved) = left_moved {
                total += left_moved.dot(&(&pair.weights * right));
            }
            if let Some(right_moved) = right_moved {
                total += left.dot(&(&pair.weights * right_moved));
            }
        }
        total
    }

    fn is_implicit(&self) -> bool {
        self.channels.iter().any(|channel| channel.psi_derivative.is_some())
    }
}

pub(crate) fn shared_dense_design_cache()
-> &'static Mutex<HashMap<(usize, usize, usize), Weak<Array2<f64>>>> {
    static CACHE: OnceLock<Mutex<HashMap<(usize, usize, usize), Weak<Array2<f64>>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Whether a cached clone still IS the caller's matrix: same shape, every
/// element bit-identical. The cache key is the source's heap address, and an
/// address is not an identity (gam#2515): a design freed at the end of one ψ
/// trial and a same-shaped design allocated for the next routinely land at the
/// same address, so a key hit only says "something of this shape once lived
/// here". The clone the cache hands back is consumed as THIS design's values,
/// so it has to be checked against them.
fn shared_dense_arc_matches(shared: &Array2<f64>, x: &Array2<f64>) -> bool {
    shared.dim() == x.dim()
        && shared
            .iter()
            .zip(x.iter())
            .all(|(cached, fresh)| cached.to_bits() == fresh.to_bits())
}

pub fn shared_dense_arc(x: &Array2<f64>) -> Arc<Array2<f64>> {
    let key = (x.as_ptr() as usize, x.nrows(), x.ncols());
    let cache = shared_dense_design_cache();
    if let Ok(mut guard) = cache.lock() {
        // A hit is a candidate, never an answer. Measured before this check
        // existed: whether a same-shaped later design reused a freed design's
        // address depended on the binary's heap layout, so promoting a set of
        // log lines that never fired changed which multinomial fits certified
        // and which refused at the same commit and seed — the stale clone was
        // being consumed as the new trial's design (gam#2515 class).
        if let Some(shared) = guard.get(&key).and_then(Weak::upgrade)
            && shared_dense_arc_matches(&shared, x)
        {
            return shared;
        }
        guard.retain(|_, shared| shared.strong_count() > 0);
        let shared = Arc::new(x.clone());
        guard.insert(key, Arc::downgrade(&shared));
        shared
    } else {
        Arc::new(x.clone())
    }
}

fn check_psi_rows(rows: &Range<usize>, n: usize, label: &str) -> Result<(), CustomFamilyError> {
    if rows.end > n {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "{label}: row range {}..{} exceeds total rows {n}",
                rows.start, rows.end
            ),
        });
    }
    Ok(())
}

/// The map of a dense derivative `slot`. An empty one says that the design stands still.
fn dense_psi_design_map(
    dense: &Array2<f64>,
    slot: &str,
    n: usize,
    p: usize,
    rows: Range<usize>,
    label: &str,
    policy: &ResourcePolicy,
) -> Result<PsiDesignMap, CustomFamilyError> {
    let still = PsiDesignMap::Zero { nrows: rows.len(), ncols: p };
    if dense.is_empty() {
        return Ok(still);
    }
    if dense.dim() != (n, p) {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!("{label}: {slot} shape {:?} does not match ({n}, {p})", dense.dim()),
        });
    }
    if matches!(
        policy.derivative_storage_mode,
        DerivativeStorageMode::AnalyticOperatorRequired
    ) {
        if is_zero_array(dense) {
            return Ok(still);
        }
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: format!(
                "{label}: dense {slot} fallback disabled by AnalyticOperatorRequired"
            ),
        });
    }
    Ok(PsiDesignMap::Dense {
        matrix: Arc::new(dense.slice(s![rows, ..]).to_owned()),
    })
}

pub fn resolve_custom_family_x_psi_map(
    deriv: &CustomFamilyBlockPsiDerivative,
    n: usize,
    p: usize,
    row_range: Range<usize>,
    label: &str,
    policy: &ResourcePolicy,
) -> Result<PsiDesignMap, CustomFamilyError> {
    check_psi_rows(&row_range, n, label)?;
    if let Some(operator) = deriv.implicit_operator.as_ref() {
        let first = PsiDerivative::First(deriv.implicit_axis);
        let action =
            CustomFamilyPsiDesignAction::new(operator, first, (n, p), row_range, label)?;
        return Ok(PsiDesignMap::Operator { action });
    }
    dense_psi_design_map(&deriv.x_psi, "x_psi", n, p, row_range, label, policy)
}

pub fn resolve_custom_family_x_psi_psi_map(
    deriv_i: &CustomFamilyBlockPsiDerivative,
    deriv_j: &CustomFamilyBlockPsiDerivative,
    local_j: usize,
    n: usize,
    p: usize,
    row_range: Range<usize>,
    label: &str,
    policy: &ResourcePolicy,
) -> Result<PsiDesignMap, CustomFamilyError> {
    check_psi_rows(&row_range, n, label)?;
    let still = PsiDesignMap::Zero { nrows: row_range.len(), ncols: p };
    if deriv_i.implicit_operator.is_some() {
        let Some(operator) = shared_psi_operator(deriv_i, deriv_j) else {
            return Ok(still);
        };
        let second = PsiDerivative::Second(deriv_i.implicit_axis, deriv_j.implicit_axis);
        let action =
            CustomFamilyPsiDesignAction::new(operator, second, (n, p), row_range, label)?;
        return Ok(PsiDesignMap::Operator { action });
    }

    match deriv_i.x_psi_psi.as_ref().and_then(|slots| slots.get(local_j)) {
        Some(dense) => dense_psi_design_map(dense, "x_psi_psi", n, p, row_range, label, policy),
        None => Ok(still),
    }
}
