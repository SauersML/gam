use super::*;
use crate::model_types::PosteriorCenter;

pub(crate) fn kahan_sum<I>(iter: I) -> f64
where
    I: IntoIterator<Item = f64>,
{
    let mut acc = CompensatedSum::default();
    for value in iter {
        acc.add(value);
    }
    acc.value()
}

/// The coordinates `γ = R·β` that a block of columns is solved in, where `RᵀR = Σ AₖᵀAₖ` sums the
/// penalties of the block that measure an energy, and is positive definite on it.
///
/// The basis of a smooth with a long length scale is nearly collinear: its coefficients are huge
/// and cancel. `XᵀWX + S` squares the condition of `[W^½X; A]`, and once that exceeds `ε^-½` the
/// determinants of the criterion have no digits left. An energy measures the function rather than
/// its coefficients, so in `γ` the columns are functions that differ, of unit energy in all, and
/// only the change to `γ` itself pays for the collinearity, once.
///
/// The model, the strengths and the criterion stay what they are: `ln|XᵀWX + S|` and `ln|S|₊` both
/// lose `2·ln|R|`.
#[derive(Clone, Debug)]
pub(crate) struct BlockChart {
    pub(crate) columns: std::ops::Range<usize>,
    /// `R`.
    to_internal: Array2<f64>,
    /// `R⁻¹`.
    to_original: Arc<Array2<f64>>,
}

impl BlockChart {
    /// The chart of a block whose energies have the stacked `factor`, or `None` when its columns
    /// are dependent to rounding: some factor within the error of the decomposition has a null
    /// direction.
    fn new(columns: std::ops::Range<usize>, factor: &Array2<f64>) -> Option<Self> {
        use gam_linalg::decompose::{QrMode, qr, solve};
        let p = columns.len();
        if factor.nrows() < p {
            return None;
        }
        let to_internal = qr(factor.view(), QrMode::R).ok()?.r;
        let to_original = solve(to_internal.view(), Array2::eye(p).view()).ok()?;
        let size = |matrix: &Array2<f64>| matrix.iter().map(|v| v * v).sum::<f64>().sqrt();
        let error = gam_linalg::roundoff::householder_qr_backward_band(
            factor.nrows(),
            p,
            size(&to_internal),
        );
        (error * size(&to_original) < 1.0).then(|| Self {
            columns,
            to_internal,
            to_original: Arc::new(to_original),
        })
    }

    /// The charts of the dense blocks of `x`, with `specs` put in their coordinates.
    ///
    /// A block has one when every penalty that touches it is given on exactly its columns, and
    /// those that come with a factor are together positive definite on it.
    fn of_design(x: &DesignMatrix, specs: &mut [PenaltySpec]) -> Vec<Self> {
        use gam_terms::smooth::PenaltyStructureHint::{EnergyFactor, Ridge};
        let p = x.ncols();
        let mut charts: Vec<Self> = Vec::new();
        for index in 0..specs.len() {
            let columns = specs[index].col_range(p);
            let is_apart = |spec: &PenaltySpec| match spec {
                PenaltySpec::Block { col_range: other, .. } => {
                    *other == columns || other.end <= columns.start || columns.end <= other.start
                }
                PenaltySpec::Dense(_) => false,
            };
            if columns.len() < 2
                || charts.iter().any(|chart| chart.columns == columns)
                || !specs.iter().all(is_apart)
                || !x.holds_dense_block(&columns)
            {
                continue;
            }
            let factors: Vec<_> = specs
                .iter()
                .filter_map(|spec| match spec {
                    PenaltySpec::Block {
                        col_range,
                        structure_hint: Some(EnergyFactor(factor)),
                        ..
                    } if *col_range == columns => Some(factor.view()),
                    _ => None,
                })
                .collect();
            let Some(chart) = ndarray::concatenate(Axis(0), &factors)
                .ok()
                .and_then(|factor| Self::new(columns, &factor))
            else {
                continue;
            };
            for spec in specs.iter_mut() {
                let PenaltySpec::Block { local, col_range, structure_hint } = spec else {
                    continue;
                };
                if *col_range != chart.columns {
                    continue;
                }
                let factor = match &*structure_hint {
                    Some(EnergyFactor(factor)) => factor.dot(&*chart.to_original),
                    Some(Ridge(scale)) => &*chart.to_original * scale.sqrt(),
                    None => {
                        *local = chart.congruence(local);
                        continue;
                    }
                };
                *local = gam_linalg::faer_ndarray::fast_atb(&factor, &factor);
                *structure_hint = Some(EnergyFactor(factor));
            }
            charts.push(chart);
        }
        charts
    }

    /// `R⁻ᵀ·matrix·R⁻¹`.
    fn congruence(&self, matrix: &Array2<f64>) -> Array2<f64> {
        let mut out = self.to_original.t().dot(&matrix.dot(&*self.to_original));
        gam_linalg::matrix::symmetrize_in_place(&mut out);
        out
    }

    /// The columns of this block in `matrix`, times `transform`.
    fn times(&self, matrix: &mut Array2<f64>, transform: &Array2<f64>) {
        let mut block = matrix.slice_mut(s![.., self.columns.clone()]);
        let product = gam_linalg::faer_ndarray::fast_ab(&block, transform);
        block.assign(&product);
    }

    /// `transform` times the rows of this block in `matrix`.
    fn left_times(&self, transform: ndarray::ArrayView2<'_, f64>, matrix: &mut Array2<f64>) {
        let mut block = matrix.slice_mut(s![self.columns.clone(), ..]);
        let product = gam_linalg::faer_ndarray::fast_ab(&transform, &block);
        block.assign(&product);
    }

    /// The derivative of a penalty of this block, in its coordinates. `None` for one of other
    /// columns.
    pub(crate) fn penalty_derivative(
        &self,
        derivative: &crate::estimate::reml::HyperPenaltyDerivative,
    ) -> Option<crate::estimate::reml::HyperPenaltyDerivative> {
        let own = &self.columns;
        let local = match derivative.embedded_block() {
            Some((columns, local)) if columns == own => self.congruence(local),
            Some((columns, _)) if columns.end <= own.start || own.end <= columns.start => {
                return None;
            }
            _ => {
                let whole = derivative.scaled_materialize(1.0);
                let local = whole.slice(s![own.clone(), own.clone()]).to_owned();
                if local.iter().all(|&value| value == 0.0) {
                    return None;
                }
                self.congruence(&local)
            }
        };
        Some(crate::estimate::reml::HyperPenaltyDerivative::from_embedded(
            local,
            own.clone(),
            derivative.ncols(),
        ))
    }

    /// The derivative of the columns of this block, in its coordinates.
    pub(crate) fn design_derivative(
        &self,
        derivative: crate::estimate::reml::HyperDesignDerivative,
    ) -> crate::estimate::reml::HyperDesignDerivative {
        derivative.in_coordinates(self.columns.clone(), Arc::clone(&self.to_original))
    }
}

/// Columns centred and scaled for the solve, and the way back. The intercept takes up the means;
/// without one the columns are only scaled.
#[derive(Clone, Debug)]
pub struct ParametricColumnConditioning {
    pub(crate) intercept_idx: Option<usize>,
    pub(crate) columns: Vec<(usize, f64, f64)>,
    /// Those of `columns` that have a penalty, which is scaled with them.
    pub(crate) penalized: Vec<usize>,
    /// The blocks of other columns that are solved in coordinates of their own.
    pub(crate) charts: Vec<BlockChart>,
}

impl ParametricColumnConditioning {
    /// Build conditioning from explicit unpenalized column indices.
    ///
    /// Reads only the specified columns from `x` (via `extract_column`) to
    /// compute per-column mean/variance — no full-design densification.
    pub fn from_column_indices(x: &DesignMatrix, unpenalized_cols: &[usize]) -> Self {
        Self::from_free_and_penalized(x, unpenalized_cols, Vec::new())
    }

    /// As [`Self::from_column_indices`], and `penalized` columns too. None of those can be the
    /// intercept: it takes up the means, and a penalty on it would change with them.
    fn from_free_and_penalized(
        x: &DesignMatrix,
        unpenalized_cols: &[usize],
        mut penalized: Vec<usize>,
    ) -> Self {
        let n = x.nrows();
        if n == 0 {
            return Self {
                intercept_idx: None,
                columns: Vec::new(),
                penalized: Vec::new(),
                charts: Vec::new(),
            };
        }
        let measured = [unpenalized_cols, penalized.as_slice()].concat();
        let mut intercept_idx = None;
        let mut columns = Vec::new();
        // Batched extract avoids per-column unit-vector dispatch when `x` is a
        // lazy operator (e.g. ReparamOperator): one GEMM versus
        // `measured.len()` separate matvecs.
        let block = x.extract_columns(&measured);
        for (k, &j) in measured.iter().enumerate() {
            let col = block.column(k);
            let first = col[0];
            // A column read through a lazily transformed design is a combination
            // of up to `p` stored columns, so values that differ by less than
            // `γ_p` relative to the column's magnitude differ by arithmetic.
            let column_resolution = gam_linalg::roundoff::accumulation_growth(x.ncols());
            let magnitude = col.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            let spread_band = column_resolution * magnitude;
            let is_constant = col.iter().all(|&v| (v - first).abs() <= spread_band);
            if is_constant {
                if (first - 1.0).abs() <= column_resolution
                    && intercept_idx.is_none()
                    && k < unpenalized_cols.len()
                {
                    intercept_idx = Some(j);
                }
                continue;
            }
            let mean = col.iter().copied().sum::<f64>() / n as f64;
            let var = col
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f64>()
                / n as f64;
            if !var.is_finite() || var.sqrt() <= spread_band {
                continue;
            }
            let spread = var.sqrt();
            // Dividing by a power of two rounds nothing, so a ridge and its strength come back to
            // the last digit.
            let scale = if k < unpenalized_cols.len() {
                spread
            } else {
                2.0_f64.powi(spread.log2().round() as i32)
            };
            columns.push((j, mean, scale));
        }
        // A shift fills a sparse design, which the sparse solver factors as it is. Unpenalized
        // columns are worth that, a ridge is not.
        let stays_sparse = x.as_sparse().is_some()
            && columns.iter().all(|(column, ..)| penalized.contains(column));
        if intercept_idx.is_none() || stays_sparse {
            for (_, mean, _) in &mut columns {
                *mean = 0.0;
            }
        }
        penalized.retain(|&column| columns.iter().any(|&(j, ..)| j == column));
        Self {
            intercept_idx,
            columns,
            penalized,
            charts: Vec::new(),
        }
    }

    /// The columns of a fit, with the penalties of `specs` put in their scale.
    ///
    /// A fit factors matrices over all coefficients in the units of their columns, and a covariate
    /// of size 1e8 makes them singular to rounding. So a column with penalties of its own is
    /// scaled like one without: `λ·s·β²` is `λ·(s/scale²)·(scale·β)²`, and the model, `λ` and the
    /// criterion stay what they are. A column that shares a penalty with others is left as given.
    pub(crate) fn for_fit(x: &DesignMatrix, specs: &mut [PenaltySpec]) -> Self {
        let p = x.ncols();
        let (mut shared, mut own) = (vec![false; p], vec![false; p]);
        for spec in specs.iter() {
            match spec {
                PenaltySpec::Block { local, col_range, .. } if col_range.len() == 1 => {
                    own[col_range.start] |= local[[0, 0]] != 0.0;
                }
                _ => shared[spec.col_range(p)].fill(true),
            }
        }
        let (penalized, free): (Vec<usize>, Vec<usize>) =
            (0..p).filter(|&j| !shared[j]).partition(|&j| own[j]);
        Self::from_free_and_penalized(x, &free, penalized).at_design(x, specs)
    }

    /// The coordinates of the same columns at another trial design, with the penalties of `specs`
    /// put in them. The centres and scales are those of the fit; a chart belongs to its design.
    pub(crate) fn at_design(&self, x: &DesignMatrix, specs: &mut [PenaltySpec]) -> Self {
        self.scale_penalties(specs);
        Self {
            charts: BlockChart::of_design(x, specs),
            ..self.clone()
        }
    }

    /// Whether coefficients in these coordinates can start a solve in those of `other`.
    pub(crate) fn has_blocks_of(&self, other: &Self) -> bool {
        self.charts.len() == other.charts.len()
            && self.charts.iter().zip(&other.charts).all(|(a, b)| a.columns == b.columns)
    }

    /// Put the penalties of the penalized columns in the scale of [`Self::apply_to_design`].
    fn scale_penalties(&self, specs: &mut [PenaltySpec]) {
        for spec in specs {
            if let PenaltySpec::Block {
                local,
                col_range,
                structure_hint,
            } = spec
                && col_range.len() == 1
                && self.penalized.contains(&col_range.start)
            {
                *local /= self.scale_of(col_range.start).powi(2);
                *structure_hint = None;
            }
        }
    }

    /// The divisor of `column`: 1 for a column that stays as it is.
    pub fn scale_of(&self, column: usize) -> f64 {
        self.columns.iter().find(|&&(j, ..)| j == column).map_or(1.0, |&(_, _, scale)| scale)
    }

    /// What the criterion of the design as given has over the one on
    /// [`Self::apply_to_design`]'s. A criterion is minus the log of an integral
    /// over the coefficients, and `β_orig = M·β_int` with `|M| = Π 1/scale_j`. The normal density
    /// that is the penalty of a penalized column takes its factor up.
    pub(crate) fn criterion_shift(&self) -> f64 {
        let free = self.columns.iter().filter(|(j, ..)| !self.penalized.contains(j));
        free.map(|&(_, _, scale)| scale.ln()).sum()
    }

    pub(crate) fn is_active(&self) -> bool {
        !self.columns.is_empty() || !self.charts.is_empty()
    }

    /// Whether [`Self::transform_matrix_columnswith_a_inplace`] leaves unchanged
    /// every matrix whose nonzero columns lie in `support`. The transform
    /// rewrites a conditioned column `j` from column `j` and, when `mean_j` is
    /// nonzero, the intercept column; both are zero outside `support`. A chart
    /// rewrites the columns of its block.
    pub(crate) fn leaves_matrix_supported_on(&self, support: &std::ops::Range<usize>) -> bool {
        let intercept_in_support = self.intercept_idx.is_some_and(|idx| support.contains(&idx));
        let is_apart = |chart: &BlockChart| {
            chart.columns.end <= support.start || support.end <= chart.columns.start
        };
        self.charts.iter().all(is_apart)
            && self.columns.iter().all(|&(j, mean, _)| {
                !support.contains(&j) && (mean == 0.0 || !intercept_in_support)
            })
    }

    /// The design in conditioned columns. A sparse one that is only scaled stays sparse. Any other
    /// is wrapped in a `ConditionedDesign`, which centres and scales in its products and forms no
    /// dense copy.
    pub(crate) fn apply_to_design(&self, x: &DesignMatrix) -> DesignMatrix {
        let x = self.charts.iter().fold(x.clone(), |x, chart| {
            x.with_coordinates(&chart.columns, &chart.to_original)
                .expect("a chart is made for a dense block of this design")
        });
        let conditioned = match x.as_sparse() {
            _ if self.columns.is_empty() => x,
            Some(sparse) if self.columns.iter().all(|&(_, mean, _)| mean == 0.0) => {
                DesignMatrix::Sparse(sparse.with_columns_divided(&self.columns))
            }
            _ => DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(
                gam_linalg::matrix::ConditionedDesign::new(x.clone(), self.columns.clone()),
            ))),
        };
        // Every row pass of the solve reads this design, so it is held in the
        // form whose weighted Gram is cheapest.
        conditioned.with_sparse_factor()
    }

    /// Map a constraint matrix from original (user-scale) coefficients to the
    /// internally-conditioned coordinates the solver actually optimizes.
    ///
    /// Constraints are authored on the *original* design-column coefficients:
    /// `A_orig · β_orig {≥,≤} b` (e.g. a `linear(x, min, max)` box pushes rows
    /// `β_col ≥ min` and `β_col ≤ max`). The inner solve works with the
    /// conditioned coefficients `β_int`, where the back-transform `β_orig = M·β_int`
    /// is exactly the one implemented by [`Self::backtransform_beta`]:
    ///
    /// ```text
    ///   β_orig[j]         = β_int[j] / scale_j                         (conditioned col j)
    ///   β_orig[intercept] = β_int[intercept] − Σ_j (mean_j / scale_j) · β_int[j]
    /// ```
    ///
    /// so `M[j][j] = 1/scale_j`, `M[intercept][j] = −mean_j/scale_j`, and `M` is
    /// the identity elsewhere. Substituting into `A_orig · β_orig` gives the
    /// equivalent internal constraint `A_int · β_int {≥,≤} b` with `A_int = A_orig·M`.
    /// Only the conditioned columns of `A_int` differ from `A_orig`:
    ///
    /// ```text
    ///   A_int[:, j] = (A_orig[:, j] − mean_j · A_orig[:, intercept]) / scale_j
    /// ```
    ///
    /// The RHS `b` is unchanged, so [`Self::transform_linear_constraints_to_internal`]
    /// carries it through verbatim. `A_orig · M` is precisely `M` applied to the
    /// columns of `A_orig`, which is the canonical column-conditioning primitive
    /// [`Self::transform_matrix_columnswith_a`] — so delegate to it rather than
    /// carry a second copy of the per-column algebra.
    pub(crate) fn transform_constraint_matrix_to_internal(
        &self,
        a_original: &Array2<f64>,
    ) -> Array2<f64> {
        self.transform_matrix_columnswith_a(a_original)
    }

    pub(crate) fn transform_linear_constraints_to_internal(
        &self,
        constraints: Option<crate::pirls::LinearInequalityConstraints>,
    ) -> Option<crate::pirls::LinearInequalityConstraints> {
        constraints.map(|constraints| crate::pirls::LinearInequalityConstraints {
            a: self.transform_constraint_matrix_to_internal(&constraints.a),
            b: constraints.b,
        })
    }

    pub fn backtransform_beta(&self, beta_internal: &Array1<f64>) -> Array1<f64> {
        let mut beta = beta_internal.clone();
        for &(j, mean, scale) in &self.columns {
            if let Some(intercept_idx) = self.intercept_idx {
                beta[intercept_idx] -= beta_internal[j] * mean / scale;
            }
            beta[j] = beta_internal[j] / scale;
        }
        for chart in &self.charts {
            let block = chart.to_original.dot(&beta_internal.slice(s![chart.columns.clone()]));
            beta.slice_mut(s![chart.columns.clone()]).assign(&block);
        }
        beta
    }

    pub fn transform_matrix_columnswith_a(&self, mat: &Array2<f64>) -> Array2<f64> {
        let mut out = mat.clone();
        self.transform_matrix_columnswith_a_inplace(&mut out);
        out
    }

    pub(crate) fn transform_matrix_columnswith_a_inplace(&self, mat: &mut Array2<f64>) {
        if !self.is_active() {
            return;
        }
        let intercept_col = self.intercept_idx.map(|idx| mat.column(idx).to_owned());
        for &(j, mean, scale) in &self.columns {
            let mut target = mat.column_mut(j);
            if mean != 0.0
                && let Some(intercept_col) = intercept_col.as_ref()
            {
                target -= &(intercept_col * mean);
            }
            if scale != 1.0 {
                target.mapv_inplace(|v| v / scale);
            }
        }
        for chart in &self.charts {
            chart.times(mat, &chart.to_original);
        }
    }

    /// Left-multiply `mat_internal` by `M`, where `M` is the coefficient
    /// back-transform: `β_orig = M · β_int` (the same map
    /// [`Self::backtransform_beta`] applies to a single vector).
    ///
    /// `M` has the structure
    /// ```text
    ///   M[intercept, intercept] = 1
    ///   M[intercept, j]        = −mean_j / scale_j     (conditioned column j)
    ///   M[j, j]                = 1 / scale_j           (conditioned column j)
    /// ```
    /// with `R⁻¹` on the block of a [`BlockChart`], and is the identity elsewhere. Acts on each
    /// column of `mat_internal` the same way `backtransform_beta` acts on a single vector.
    pub(crate) fn left_multiply_by_m(&self, mat_internal: &Array2<f64>) -> Array2<f64> {
        let mut out = mat_internal.clone();
        if !self.is_active() {
            return out;
        }
        if let Some(intercept_idx) = self.intercept_idx {
            // (M·X)[intercept, :] = X[intercept, :] − Σ_j (mean_j/scale_j) · X[j, :]
            // Each conditioned column reads from the ORIGINAL `mat_internal`
            // row j (snapshot), so the contributions accumulate independently
            // — identical semantics to `backtransform_beta`'s use of
            // `beta_internal[j]` rather than the running `beta[j]`.
            for &(j, mean, scale) in &self.columns {
                if mean != 0.0 {
                    let factor = mean / scale;
                    let row_j_snapshot = mat_internal.row(j).to_owned();
                    let mut interceptrow = out.row_mut(intercept_idx);
                    interceptrow -= &(&row_j_snapshot * factor);
                }
            }
        }
        // (M·X)[j, :] = X[j, :] / scale_j
        for &(j, _mean, scale) in &self.columns {
            if scale != 1.0 {
                out.row_mut(j).mapv_inplace(|v| v / scale);
            }
        }
        for chart in &self.charts {
            chart.left_times(chart.to_original.view(), &mut out);
        }
        out
    }

    /// Row `index` of [`Self::left_multiply_by_m`]`(mat_internal)`, written
    /// into `out` without forming the product. `M` moves only the intercept
    /// row, the conditioned rows and those of a chart, so every other row is
    /// `mat_internal`'s own.
    pub(crate) fn write_left_multiplied_row(
        &self,
        mat_internal: &Array2<f64>,
        index: usize,
        mut out: ndarray::ArrayViewMut1<'_, f64>,
    ) {
        if let Some(chart) = self.charts.iter().find(|chart| chart.columns.contains(&index)) {
            let row = chart.to_original.row(index - chart.columns.start);
            out.assign(&row.dot(&mat_internal.slice(s![chart.columns.clone(), ..])));
            return;
        }
        out.assign(&mat_internal.row(index));
        if self.intercept_idx == Some(index) {
            for &(j, mean, scale) in &self.columns {
                if mean != 0.0 {
                    out.scaled_add(-(mean / scale), &mat_internal.row(j));
                }
            }
        }
        if let Some(&(_, _, scale)) = self.columns.iter().find(|&&(j, _, _)| j == index)
            && scale != 1.0
        {
            out.mapv_inplace(|v| v / scale);
        }
    }

    /// Right-multiply `mat_internal` by `Mᵀ` (the transpose of the
    /// coefficient back-transform). Mirror of [`Self::left_multiply_by_m`]
    /// on columns.
    pub(crate) fn right_multiply_by_m_transpose(&self, mat_internal: &Array2<f64>) -> Array2<f64> {
        let mut out = mat_internal.clone();
        if !self.is_active() {
            return out;
        }
        if let Some(intercept_idx) = self.intercept_idx {
            // (X·Mᵀ)[:, intercept] = X[:, intercept] − Σ_j (mean_j/scale_j) · X[:, j]
            for &(j, mean, scale) in &self.columns {
                if mean != 0.0 {
                    let factor = mean / scale;
                    let col_j_snapshot = mat_internal.column(j).to_owned();
                    let mut intercept_col = out.column_mut(intercept_idx);
                    intercept_col -= &(&col_j_snapshot * factor);
                }
            }
        }
        // (X·Mᵀ)[:, j] = X[:, j] / scale_j
        for &(j, _mean, scale) in &self.columns {
            if scale != 1.0 {
                out.column_mut(j).mapv_inplace(|v| v / scale);
            }
        }
        for chart in &self.charts {
            chart.times(&mut out, &chart.to_original.t().to_owned());
        }
        out
    }

    /// Left-multiply `mat_internal` by `M⁻ᵀ`. The inverse basis map is
    /// ```text
    ///   M⁻¹[intercept, intercept] = 1
    ///   M⁻¹[intercept, j]         = mean_j     (conditioned column j)
    ///   M⁻¹[j, j]                 = scale_j    (conditioned column j)
    ///   M⁻¹[block, block]         = R          (a `BlockChart`)
    /// ```
    /// so `(M⁻ᵀ · X)[j, :] = scale_j · X[j, :] + mean_j · X[intercept, :]`
    /// and `(M⁻ᵀ · X)[intercept, :] = X[intercept, :]`.
    pub(crate) fn left_multiply_by_m_inv_transpose(
        &self,
        mat_internal: &Array2<f64>,
    ) -> Array2<f64> {
        let mut out = mat_internal.clone();
        if !self.is_active() {
            return out;
        }
        if let Some(intercept_idx) = self.intercept_idx {
            let interceptrow_snapshot = mat_internal.row(intercept_idx).to_owned();
            for &(j, mean, scale) in &self.columns {
                if scale != 1.0 {
                    out.row_mut(j).mapv_inplace(|v| v * scale);
                }
                if mean != 0.0 {
                    let mut row_j = out.row_mut(j);
                    row_j += &(&interceptrow_snapshot * mean);
                }
            }
        } else {
            for &(j, _mean, scale) in &self.columns {
                if scale != 1.0 {
                    out.row_mut(j).mapv_inplace(|v| v * scale);
                }
            }
        }
        for chart in &self.charts {
            chart.left_times(chart.to_internal.t(), &mut out);
        }
        out
    }

    /// Right-multiply `mat_internal` by `M⁻¹`. Mirror of
    /// [`Self::left_multiply_by_m_inv_transpose`] on columns.
    pub(crate) fn right_multiply_by_m_inv(&self, mat_internal: &Array2<f64>) -> Array2<f64> {
        let mut out = mat_internal.clone();
        if !self.is_active() {
            return out;
        }
        if let Some(intercept_idx) = self.intercept_idx {
            let intercept_col_snapshot = mat_internal.column(intercept_idx).to_owned();
            for &(j, mean, scale) in &self.columns {
                if scale != 1.0 {
                    out.column_mut(j).mapv_inplace(|v| v * scale);
                }
                if mean != 0.0 {
                    let mut col_j = out.column_mut(j);
                    col_j += &(&intercept_col_snapshot * mean);
                }
            }
        } else {
            for &(j, _mean, scale) in &self.columns {
                if scale != 1.0 {
                    out.column_mut(j).mapv_inplace(|v| v * scale);
                }
            }
        }
        for chart in &self.charts {
            chart.times(&mut out, &chart.to_internal);
        }
        out
    }

    /// `Cov(β_orig) = M · Cov(β_int) · Mᵀ`.
    ///
    /// Since `β_orig = M · β_int`, the covariance back-transform is the
    /// congruence `M · Σ · Mᵀ`, NOT `Mᵀ · Σ · M`. The latter (the prior
    /// implementation) silently swapped the variance of every conditioned
    /// parametric column with the variance of the intercept, off by exactly
    /// the basis change the intercept absorbs when columns are centered.
    pub fn backtransform_covariance(&self, cov_internal: &Array2<f64>) -> Array2<f64> {
        let right = self.right_multiply_by_m_transpose(cov_internal);
        self.left_multiply_by_m(&right)
    }

    /// `H_orig = M⁻ᵀ · H_int · M⁻¹`.
    ///
    /// Derived from `L_int(β_int) = L_orig(M · β_int)`: the chain rule gives
    /// `H_int = Mᵀ · H_orig · M`, so `H_orig = M⁻ᵀ · H_int · M⁻¹`. The prior
    /// implementation multiplied the intercept entry of `M⁻¹` by `scale_j`,
    /// silently scaling the Hessian by `scale_j²` along every conditioned
    /// column whenever scaling (not just centering) was active.
    pub fn backtransform_penalized_hessian(&self, h_internal: &Array2<f64>) -> Array2<f64> {
        let right = self.right_multiply_by_m_inv(h_internal);
        self.left_multiply_by_m_inv_transpose(&right)
    }

    pub(crate) fn backtransform_external_result(
        &self,
        mut result: ExternalOptimResult,
    ) -> Result<ExternalOptimResult, EstimationError> {
        if !self.is_active() {
            return Ok(result);
        }
        result.beta = self.backtransform_beta(&result.beta);
        if let PosteriorCenter::Shifted(shift) = &mut result.artifacts.posterior_center {
            *shift = self.backtransform_beta(shift);
        }
        result.covariance_conditional = result
            .covariance_conditional
            .take()
            .map(|cov| self.backtransform_covariance(&cov));
        result.covariance_corrected = result
            .covariance_corrected
            .take()
            .map(|cov| self.backtransform_covariance(&cov));
        if let Some(geometry) = result.geometry.as_mut() {
            geometry.penalized_hessian = self
                .backtransform_penalized_hessian(geometry.penalized_hessian.as_array())
                .into();
            if let Some(posterior) = geometry.constrained_posterior.as_mut() {
                posterior.rebase(self);
            }
        }
        if let Some(inf) = result.inference.as_mut() {
            inf.penalized_hessian = self
                .backtransform_penalized_hessian(inf.penalized_hessian.as_array())
                .into();
            // `factorized_standard_errors` is left as it is: a diagonal does not
            // survive the congruence, because `diag(M·Σ·Mᵀ)` reads the intercept
            // cross-covariances, so the factorized branch solves those standard
            // errors in the original coordinates directly (#2960). The corrected
            // standard errors beside them are solved the same way; the smoothing
            // correction's factor `B` maps like a coefficient displacement,
            // `C_orig = M·B·Bᵀ·Mᵀ = (M·B)(M·B)ᵀ` (#3283).
            if let Some(factorized) = inf.smoothing_correction_factorized.as_mut() {
                factorized.factor = self.left_multiply_by_m(&factorized.factor);
            }
            inf.beta_covariance_frequentist = inf
                .beta_covariance_frequentist
                .take()
                .map(|cov| self.backtransform_covariance(&cov));
            // The influence matrix `F = H⁻¹·X'WX` is a mixed linear operator: it
            // transforms by SIMILARITY, not congruence. From `X_int = X_orig·M`,
            //
            //     H_int    = Mᵀ·H_orig·M,      (X'WX)_int = Mᵀ·(X'WX)_orig·M
            //  ⇒  F_int    = H_int⁻¹(X'WX)_int = M⁻¹·F_orig·M
            //  ⇒  F_orig   = M·F_int·M⁻¹,
            //
            // which is exactly [`Self::left_multiply_by_m`] composed with
            // [`Self::right_multiply_by_m_inv`] — both primitives already exist on
            // this type (they are what `backtransform_covariance` and
            // `backtransform_penalized_hessian` are built from). This site used to
            // drop `F` with the note "we do not carry the similarity primitive
            // here"; that was not true, and the cost of the drop was invisible
            // because every fixture that reads `F` back is a `y ~ s(x)` model with
            // NO conditioned parametric column, i.e. `is_active() == false`, where
            // this whole function returns early (#2672).
            //
            // What the drop cost: `F` is the sole input to Wood's
            // smoothing-selection-corrected reference `edf1 = 2·tr(F_jj) −
            // tr(F_jj²)`, so `wood_reference_df` returned `None` for EVERY model
            // carrying a non-intercept parametric term and the smooth-term LR test
            // silently fell back to the raw conditional EDF — the anti-conservative
            // reference #1766 replaced, measured there at FPR ~0.15 against a
            // nominal 0.05. `per_term_edf` and the smooth summary lost their
            // primary channel the same way.
            //
            // The similarity map is exact, not an approximation: it preserves
            // `tr(F) = edf` and the consistency identity `H·F = X'WX` in the
            // original basis, because `H_orig·F_orig = M⁻ᵀH_int M⁻¹·M F_int M⁻¹ =
            // M⁻ᵀ(H_int F_int)M⁻¹ = M⁻ᵀ(X'WX)_int M⁻¹ = (X'WX)_orig`, the same
            // congruence the Gram gets below. `F` must NOT be symmetrized here for
            // the reasons `optimizer.rs` records at its assembly.
            inf.coefficient_influence = inf
                .coefficient_influence
                .take()
                .map(|f_int| self.left_multiply_by_m(&self.right_multiply_by_m_inv(&f_int)));
            // X'WX is a genuine congruence object under column-conditioning —
            // it transforms by EXACTLY the same map as the penalized Hessian
            // `H` (both are `Mᵀ·(·)_orig·M` internally, so `(·)_orig =
            // M⁻ᵀ·(·)_int·M⁻¹`): from `X_int = X_orig·M` we get
            // `X_intᵀ·W·X_int = Mᵀ·(X_orgᵀ·W·X_org)·M`. The Hessian is
            // back-transformed two lines above; back-transform the Gram with the
            // identical congruence so it survives in the original basis. This
            // keeps `X'WX = H − S(λ)` consistent (both factors mapped the same
            // way), restores the exact WPS corrected-EDF term `tr(X'WX·Σ_ρ)`
            // for every model carrying a parametric (non-intercept) term — that
            // trace is congruence-invariant, so it matches the internal-basis
            // value bit-for-bit — and lets the debiased-functional Riesz engine
            // recover `S(λ)·β` (issue #1622) instead of aborting on a missing
            // Gram. Previously this was unconditionally nulled, silently
            // degrading the corrected EDF to its conditional fallback and making
            // `debiased_functional` unavailable for the entire `y ~ x` /
            // `y ~ s(x) + z` class of Gaussian models.
            inf.weighted_gram = inf
                .weighted_gram
                .take()
                .map(|g| self.backtransform_penalized_hessian(&g));
            for correction in inf.smoothing_corrections_mut() {
                *correction = self.backtransform_covariance(correction);
            }
            // The unidentified directions are coefficient displacements, so they
            // map like β, `β_orig = M·β_int`: a direction `v` with `X_int·v = 0`
            // becomes `M·v`, and `X_orig·M·v = X_int·v = 0` (#2901 V22).
            if let Some(subspace) = inf.identified_subspace.as_mut() {
                subspace.unidentified_basis = self.left_multiply_by_m(&subspace.unidentified_basis);
            }
        }
        // `result.artifacts.pirls` is a self-consistent geometric bundle in the
        // PIRLS internal basis (`x_transformed`, `beta_transformed`,
        // `penalized_hessian_transformed`, and the per-observation
        // `final_eta`/`finalmu`/`solveworking_response`/weights, all paired in
        // that one frame). Observation-space quantities derived from it
        // — η̂_i, leverages a_ii, sandwich SEs — are invariant under the
        // invertible coefficient-space reparameterization that conditioning
        // introduces, so the bundle stays correct in its own coordinates and
        // we keep it instead of wiping `pirls: None`.
        Ok(result)
    }
}

pub(crate) fn map_hessian_to_original_basis(
    pirls: &crate::pirls::PirlsResult,
) -> Result<Array2<f64>, EstimationError> {
    let qs = &pirls.reparam_result.qs;
    // The accepted posterior precision is the penalized Hessian PIRLS minted.
    // Exporting any other matrix would make dense inference, factorized
    // prediction, and constrained-posterior moments describe different local
    // Gaussians.
    let h_t = &pirls.stabilizedhessian_transformed;
    // H_original = Qs * H_transformed * Qs'
    // left_dot_matrix avoids densification for sparse Hessians.
    let tmp = h_t.left_dot_matrix(qs);
    let mut h = tmp.dot(&qs.t());
    // Two non-self-adjoint matmuls accumulate ~p · ε rounding noise that
    // breaks bitwise symmetry even though the analytic result `Q H Qᵀ` is
    // symmetric whenever `H_transformed` is.  Average opposite entries
    // explicitly so downstream `validate_dense_hessian_export` doesn't
    // reject otherwise-valid fits over rounding-noise asymmetry.
    gam_linalg::matrix::symmetrize_in_place(&mut h);
    Ok(h)
}

/// Scale a posterior covariance `H^{-1}` by the coefficient-covariance scale.
///
/// `Vb = H^{-1} * scale`. The multiplier is supplied by
/// `GlmLikelihoodSpec::coefficient_covariance_scale`: it is the profiled
/// residual variance `sigma^2` for the scale-free profiled Gaussian, and `1.0`
/// for every family whose IRLS working weight already carries the dispersion /
/// full Fisher information (Gamma, Tweedie, Beta, Negative-Binomial, and the
/// fixed-scale Poisson/Binomial). For the latter the stored `H = X'WX + S_λ`
/// is already the true penalized Hessian, so no further dispersion multiply is
/// applied — multiplying again would double-count the dispersion (#679).
/// Centralizing the scaling here keeps the contract visible at every covariance
/// construction site instead of being inlined as a bare `cov * scale`.
#[inline]
pub(crate) fn scaled_covariance(cov: Array2<f64>, phi: f64) -> Array2<f64> {
    if (phi - 1.0).abs() <= f64::EPSILON {
        cov
    } else {
        cov * phi
    }
}

/// The solved diagonal behind the standard errors of the published
/// coefficients `β_orig = M·β_int` on the factorized inference branch, where
/// no dense covariance exists (#2960).
///
/// The published covariance is `M·Σ·Mᵀ` with `Σ = s·Qs·H_t⁻¹·Qsᵀ − G·Δ·Gᵀ`, so
/// its diagonal entry `i` is `s·r_iᵀ·H_t⁻¹·r_i − g_iᵀ·Δ·g_i`, with `r_i` row `i`
/// of `M·Qs` and `g_i` row `i` of `M·G`: one solve against the Hessian factor
/// per row, chunked under the governor exactly as `diag(H⁻¹)` is. `M` is the
/// identity except on the intercept row and the conditioned rows, so a moved
/// row replaces its own `Qs` row in the right-hand side and costs no extra
/// solve.
///
/// A diagonal solved in the internal coordinates cannot be carried across
/// afterwards, because `diag(M·Σ·Mᵀ)` reads the intercept cross-covariances.
/// That is why these standard errors used to be dropped on every conditioned
/// design.
///
/// This returns the unscaled solved diagonal `r_iᵀ·H_t⁻¹·r_i`, which the
/// conditional and the smoothing-corrected standard errors share
/// ([`factorized_standard_errors`]); `solve` returns `H_t⁻¹·rhs` for a
/// right-hand side holding the rows `range`.
pub(crate) fn factorized_published_inverse_diagonal(
    conditioning: &ParametricColumnConditioning,
    qs: &Array2<f64>,
    chunk_cols: usize,
    mut solve: impl FnMut(&Array2<f64>, std::ops::Range<usize>) -> Result<Array2<f64>, EstimationError>,
) -> Result<Array1<f64>, EstimationError> {
    let (p_cov, p_t) = qs.dim();
    if chunk_cols == 0 {
        return Err(EstimationError::RemlOptimizationFailed(
            "resource policy cannot admit even one exact factorized coefficient-SE column"
                .to_string(),
        ));
    }
    let governor = gam_runtime::resource::MemoryGovernor::global();
    let mut diag_inv = Array1::<f64>::zeros(p_cov);
    let mut col_start = 0usize;
    while col_start < p_cov {
        let col_end = (col_start + chunk_cols).min(p_cov);
        let chunk = col_end - col_start;
        let chunk_reservation = governor
            .try_reserve_dense_f64_copies(p_t, chunk, 2, "factorized coefficient-SE solve chunk")
            // The typed refusal carries the budget, what was already
            // reserved, and the availability observation the budget was
            // derived from. Discarding it left two runs that refused for
            // different reasons indistinguishable in the log, which is
            // half of why #2702 took a filed issue to diagnose: state the
            // measured quantities, not just the verdict.
            .map_err(|refusal| {
                EstimationError::RemlOptimizationFailed(format!(
                    "resource policy refused exact coefficient-SE columns \
                     {col_start}..{col_end} ({chunk} of {p_cov} columns, \
                     {p_t} transformed rows): {refusal}"
                ))
            })?;
        // Column `k` of the right-hand side is row `col_start + k` of `M·Qs`.
        // The reservation covers this buffer and the solution jointly.
        let mut mapped_rows = Array2::<f64>::zeros((p_t, chunk));
        for local_i in 0..chunk {
            conditioning.write_left_multiplied_row(
                qs,
                col_start + local_i,
                mapped_rows.column_mut(local_i),
            );
        }
        let rhs = chunk_reservation.bind(mapped_rows);
        let z_chunk = solve(&*rhs, col_start..col_end)?;
        for local_i in 0..chunk {
            diag_inv[col_start + local_i] = rhs.column(local_i).dot(&z_chunk.column(local_i));
        }
        col_start = col_end;
    }
    if let Some((index, variance_unscaled)) = diag_inv
        .iter()
        .copied()
        .enumerate()
        .find(|&(_, value)| !(value.is_finite() && value > 0.0))
    {
        return Err(EstimationError::RemlOptimizationFailed(format!(
            "exact factorized SPD inverse has invalid diagonal {index}: {variance_unscaled:?}"
        )));
    }
    Ok(diag_inv)
}

/// Standard errors of the published coefficients on the factorized inference
/// branch, from the solved diagonal [`factorized_published_inverse_diagonal`]
/// returns.
///
/// The published variance of coefficient `i` is `s·r_iᵀ·H_t⁻¹·r_i`, plus the
/// smoothing correction's `‖(M·B)_i‖²` when `smoothing_factor` carries its
/// square-root factor `B` (`C = B·Bᵀ`, #3283), minus the truncation's
/// `g_iᵀ·Δ·g_i` on a constrained fit. `B` and the correction's lift `G` are in
/// the internal coordinates, as `Σ` is, and `correction` must be the
/// truncation of the covariance the standard errors describe: the lift at `Σ`
/// for the conditional ones, and the lift at `Vp` for the corrected ones.
///
/// `zero_covariance_boundary` is the conditional law's zero-dispersion
/// Gaussian boundary, where `Σ = 0` exactly; it asserts nothing about a
/// corrected law.
pub(crate) fn factorized_standard_errors(
    conditioning: &ParametricColumnConditioning,
    inverse_diagonal: &Array1<f64>,
    cov_scale: f64,
    smoothing_factor: Option<&Array2<f64>>,
    correction: Option<&crate::constrained_posterior::ConstrainedPosteriorCorrection>,
    zero_covariance_boundary: bool,
) -> Result<Array1<f64>, EstimationError> {
    let p_cov = inverse_diagonal.len();
    let removed_variance = match correction {
        Some(correction) => {
            let mut mapped = correction.clone();
            mapped.lift = conditioning.left_multiply_by_m(&mapped.lift);
            mapped.removed_variance_diagonal()
        }
        None => Array1::<f64>::zeros(p_cov),
    };
    let smoothing_variance = match smoothing_factor {
        Some(factor) => {
            if factor.nrows() != p_cov {
                return Err(EstimationError::RemlOptimizationFailed(format!(
                    "smoothing correction factor has {} rows against {p_cov} published \
                     coefficients",
                    factor.nrows()
                )));
            }
            let mapped = conditioning.left_multiply_by_m(factor);
            Array1::from_iter(mapped.rows().into_iter().map(|row| row.dot(&row)))
        }
        None => Array1::<f64>::zeros(p_cov),
    };
    let mut se = Array1::<f64>::zeros(p_cov);
    for (index, &variance_unscaled) in inverse_diagonal.iter().enumerate() {
        let base = cov_scale * variance_unscaled + smoothing_variance[index];
        let removed = removed_variance[index];
        let variance = base - removed;
        // #2705 group A. The dense branch assembles this quantity as a
        // sum of squares and cannot produce a negative variance; here
        // there is no dense `Σ` to factor, so the subtraction stands —
        // and on a coordinate the constraint pins, `removed` cancels
        // `base` to the last digit and the residue carries a sign.
        //
        // The resolution of that residue is a MEASURED quantity, not a
        // chosen one: `base` and `removed` are each accurate to a
        // relative rounding error, so their difference is accurate to
        // `~ε·max(base, removed)` in ABSOLUTE terms — which is the whole
        // of the answer once the removal is complete. A residue inside
        // that band is the zero it is approximating (the λ → ∞ limit of
        // the truncation, the only value it can be). A residue outside
        // it is a real negative variance and is refused, with the
        // decomposition attached so the next reader does not have to
        // re-derive which producer overran.
        let subtraction_resolution = 16.0 * f64::EPSILON * base.abs().max(removed.abs());
        let variance = if variance < 0.0 && -variance <= subtraction_resolution {
            0.0
        } else {
            variance
        };
        let valid = if zero_covariance_boundary {
            variance == 0.0
        } else {
            variance.is_finite() && variance >= 0.0
        };
        if !valid {
            return Err(EstimationError::RemlOptimizationFailed(format!(
                "factorized posterior variance {index} is not positive and \
                 representable: {variance:?} [#2705 attribution: base={base:.6e} \
                 removed_variance_diag={removed:.6e} \
                 subtraction_resolution={subtraction_resolution:.6e}]"
            )));
        }
        se[index] = variance.sqrt();
    }
    Ok(se)
}

#[cfg(test)]
mod factorized_standard_errors_2960_tests {
    use super::*;
    use ndarray::{Array1, Array2, array};

    /// `I − 2vvᵀ/‖v‖²`, an orthogonal reparameterization.
    fn householder(v: &Array1<f64>) -> Array2<f64> {
        let p = v.len();
        let norm_sq = v.dot(v);
        let mut q = Array2::<f64>::eye(p);
        for i in 0..p {
            for j in 0..p {
                q[[i, j]] -= 2.0 * v[i] * v[j] / norm_sq;
            }
        }
        q
    }

    /// `sqrt(diag(M·Σ·Mᵀ))` from the dense `Σ = s·Qs·H_t⁻¹·Qsᵀ + B·Bᵀ − G·Δ·Gᵀ`
    /// (`B` absent for the conditional law).
    fn dense_standard_errors(
        conditioning: &ParametricColumnConditioning,
        qs: &Array2<f64>,
        inverse_hessian: &Array2<f64>,
        cov_scale: f64,
        smoothing_factor: Option<&Array2<f64>>,
        correction: Option<&crate::constrained_posterior::ConstrainedPosteriorCorrection>,
    ) -> Array1<f64> {
        let mut internal = qs.dot(inverse_hessian).dot(&qs.t()) * cov_scale;
        if let Some(factor) = smoothing_factor {
            internal += &factor.dot(&factor.t());
        }
        if let Some(correction) = correction {
            internal -= &correction
                .lift
                .dot(&correction.removed_normal_variance)
                .dot(&correction.lift.t());
        }
        conditioning
            .backtransform_covariance(&internal)
            .diag()
            .mapv(f64::sqrt)
    }

    /// #2960: on a column-conditioned design the factorized branch publishes
    /// the standard errors of the dense back-transformed covariance, with and
    /// without a constraint, across a chunk boundary.
    #[test]
    fn factorized_standard_errors_equal_the_dense_back_transformed_diagonal_2960() {
        let unconditioned = ParametricColumnConditioning {
            intercept_idx: None,
            columns: Vec::new(),
            penalized: Vec::new(),
            charts: Vec::new(),
        };
        let conditioned = ParametricColumnConditioning {
            intercept_idx: Some(0),
            columns: vec![(1, 2.5, 1.7), (3, -0.8, 0.6)],
            penalized: Vec::new(),
            charts: Vec::new(),
        };
        let qs = householder(&array![0.3, -1.1, 0.7, 0.4, 0.9]);
        let b = array![
            [1.0, 0.2, -0.3, 0.1, 0.0],
            [0.4, 1.3, 0.2, -0.2, 0.1],
            [-0.1, 0.3, 0.9, 0.5, -0.4],
            [0.2, -0.5, 0.1, 1.1, 0.3],
            [0.0, 0.1, -0.2, 0.3, 0.8],
        ];
        let inverse_hessian = b.dot(&b.t()) + Array2::<f64>::eye(5) * 0.5;
        let cov_scale = 1.3;
        let correction = crate::constrained_posterior::ConstrainedPosteriorCorrection {
            lift: array![[0.2], [-0.1], [0.3], [0.05], [0.1]],
            removed_normal_variance: array![[0.2]],
            normal_mean_shift: array![0.1],
            rows: vec![0],
            walls: gam_problem::LinearInequalityConstraints { a: Array2::zeros((0, 1)), b: Array1::zeros(0) },
        };

        // The fixture moves the intercept row: its internal-coordinate
        // standard error is not the published one.
        let internal =
            dense_standard_errors(&unconditioned, &qs, &inverse_hessian, cov_scale, None, None);
        let published =
            dense_standard_errors(&conditioned, &qs, &inverse_hessian, cov_scale, None, None);
        assert!(
            (internal[0] - published[0]).abs() > 1.0e-3 * published[0],
            "the conditioning must move the intercept standard error: internal {} published {}",
            internal[0],
            published[0]
        );

        // #3283: a rank-two smoothing-correction factor, moving the intercept
        // row as well, so the corrected standard errors read `(M·B)_i`.
        let smoothing_factor = array![
            [0.3, -0.2],
            [0.1, 0.4],
            [-0.2, 0.1],
            [0.25, 0.05],
            [0.0, -0.3],
        ];

        let solve = |rhs: &Array2<f64>, rows: std::ops::Range<usize>| {
            assert_eq!(
                rhs.ncols(),
                rows.len(),
                "one right-hand-side column per row"
            );
            Ok::<_, EstimationError>(inverse_hessian.dot(rhs))
        };
        for (label, conditioning, factor, constraint) in [
            ("unconditioned", &unconditioned, None, None),
            ("conditioned", &conditioned, None, None),
            (
                "conditioned and constrained",
                &conditioned,
                None,
                Some(&correction),
            ),
            (
                "conditioned, smoothing-corrected",
                &conditioned,
                Some(&smoothing_factor),
                None,
            ),
            (
                "conditioned, constrained and smoothing-corrected",
                &conditioned,
                Some(&smoothing_factor),
                Some(&correction),
            ),
        ] {
            let expected = dense_standard_errors(
                conditioning,
                &qs,
                &inverse_hessian,
                cov_scale,
                factor,
                constraint,
            );
            let inverse_diagonal =
                factorized_published_inverse_diagonal(conditioning, &qs, 3, solve)
                    .expect("the factorized diagonal solves");
            let factorized = factorized_standard_errors(
                conditioning,
                &inverse_diagonal,
                cov_scale,
                factor,
                constraint,
                false,
            )
            .expect("the factorized standard errors assemble");
            for (index, (&got, &want)) in factorized.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (got - want).abs() <= 1.0e-12 * want.max(1.0),
                    "{label}: factorized standard error {index} is {got:.17e}; the dense \
                     back-transformed diagonal gives {want:.17e}"
                );
            }
        }
    }
}

#[cfg(test)]
mod weighted_gram_backtransform_tests {
    use super::*;
    use ndarray::{Array1, Array2};

    /// Build the conditioned (internal-basis) design `X_int` from an
    /// original-basis design `X_orig` by applying the same per-column
    /// centering/scaling that `ParametricColumnConditioning` derived from
    /// `X_orig`. `X_int = X_orig · M` (so `η = X_orig·β_orig = X_int·β_int`).
    fn condition_design(cond: &ParametricColumnConditioning, x_orig: &Array2<f64>) -> Array2<f64> {
        let mut x_int = x_orig.clone();
        let intercept = cond.intercept_idx.map(|idx| x_orig.column(idx).to_owned());
        for &(j, mean, scale) in &cond.columns {
            let mut col = x_int.column_mut(j);
            if mean != 0.0
                && let Some(ic) = intercept.as_ref()
            {
                col -= &(ic * mean);
            }
            if scale != 1.0 {
                col.mapv_inplace(|v| v / scale);
            }
        }
        x_int
    }

    fn weighted_gram(x: &Array2<f64>, w: &Array1<f64>) -> Array2<f64> {
        // XᵀWX with W = diag(w).
        let xw = x * &w.view().insert_axis(ndarray::Axis(1));
        x.t().dot(&xw)
    }

    /// The crux of issue #1622: the weighted Gram `X'WX` is a genuine congruence
    /// object under column-conditioning, transforming by the SAME map as the
    /// penalized Hessian. Back-transforming the internal-basis Gram with
    /// `backtransform_penalized_hessian` (`M⁻ᵀ·(·)·M⁻¹`) must reproduce the
    /// original-basis Gram `X_origᵀ W X_orig` exactly — which is what lets
    /// `debiased_functional` recover `S(λ)·β` and the WPS correction recover
    /// `tr(X'WX·Σ_ρ)` for models carrying a parametric term. Before the fix the
    /// Gram was nulled here, so this identity could never be exercised.
    #[test]
    fn backtransformed_internal_gram_equals_original_basis_gram() {
        // p = 3: intercept (col 0) + two non-constant parametric covariates that
        // both get centered AND scaled (distinct means / spreads).
        let n = 40usize;
        let mut x_orig = Array2::<f64>::ones((n, 3));
        for i in 0..n {
            let t = i as f64;
            x_orig[[i, 1]] = 3.0 + 0.5 * t; // mean ≈ 12.75, nonzero spread
            x_orig[[i, 2]] = -7.0 + (t * 0.31).sin() * 4.0;
        }
        // Heteroscedastic positive weights so the test is not secretly W = I.
        let w = Array1::from_shape_fn(n, |i| 0.25 + (i as f64 * 0.137).cos().abs());

        let design = DesignMatrix::from(x_orig.clone());
        let cond = ParametricColumnConditioning::from_column_indices(&design, &[0, 1, 2]);
        assert!(
            cond.is_active(),
            "parametric columns must trigger conditioning"
        );
        assert_eq!(cond.intercept_idx, Some(0));
        assert_eq!(cond.columns.len(), 2, "cols 1 and 2 are conditioned");

        let x_int = condition_design(&cond, &x_orig);
        let gram_int = weighted_gram(&x_int, &w);
        let gram_orig_expected = weighted_gram(&x_orig, &w);

        let gram_orig_actual = cond.backtransform_penalized_hessian(&gram_int);

        let max_err = gram_orig_actual
            .iter()
            .zip(gram_orig_expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-9,
            "back-transformed internal Gram must equal X_origᵀWX_orig; max |Δ| = {max_err:e}\n\
             actual=\n{gram_orig_actual:?}\nexpected=\n{gram_orig_expected:?}"
        );
    }

    /// Dense inverse of a small square matrix by Gauss–Jordan with partial
    /// pivoting. Test-local so the identity below is checked against ordinary
    /// arithmetic rather than against the same factorization the production path
    /// uses.
    fn dense_inverse(a: &Array2<f64>) -> Array2<f64> {
        let n = a.nrows();
        let mut aug = Array2::<f64>::zeros((n, 2 * n));
        for i in 0..n {
            for j in 0..n {
                aug[[i, j]] = a[[i, j]];
            }
            aug[[i, n + i]] = 1.0;
        }
        for col in 0..n {
            let mut pivot = col;
            for row in (col + 1)..n {
                if aug[[row, col]].abs() > aug[[pivot, col]].abs() {
                    pivot = row;
                }
            }
            assert!(aug[[pivot, col]].abs() > 1e-12, "singular matrix in test");
            if pivot != col {
                for j in 0..(2 * n) {
                    let tmp = aug[[col, j]];
                    aug[[col, j]] = aug[[pivot, j]];
                    aug[[pivot, j]] = tmp;
                }
            }
            let d = aug[[col, col]];
            for j in 0..(2 * n) {
                aug[[col, j]] /= d;
            }
            for row in 0..n {
                if row == col {
                    continue;
                }
                let f = aug[[row, col]];
                if f == 0.0 {
                    continue;
                }
                for j in 0..(2 * n) {
                    aug[[row, j]] -= f * aug[[col, j]];
                }
            }
        }
        let mut inv = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                inv[[i, j]] = aug[[i, n + j]];
            }
        }
        inv
    }

    /// #2672: the coefficient influence `F = H⁻¹·X'WX` transforms by SIMILARITY
    /// under column-conditioning, `F_orig = M·F_int·M⁻¹`, and that map is exactly
    /// [`ParametricColumnConditioning::left_multiply_by_m`] composed with
    /// [`ParametricColumnConditioning::right_multiply_by_m_inv`].
    ///
    /// This site used to drop `F` on the stated ground that "we do not carry the
    /// similarity primitive here". Both halves of it are defined on this very
    /// type, and the drop silently disabled Wood's `edf1` reference — the entire
    /// #1766 smooth-term LR calibration — for every model carrying a conditioned
    /// parametric column. The identity is checked against a directly-assembled
    /// original-basis `F`, not against the production solve.
    #[test]
    fn backtransformed_influence_equals_original_basis_influence_2672() {
        let n = 32usize;
        let p = 3usize;
        let mut x_orig = Array2::<f64>::ones((n, p));
        for i in 0..n {
            let t = i as f64;
            x_orig[[i, 1]] = 4.0 + 0.9 * t;
            x_orig[[i, 2]] = -2.5 + (t * 0.27).sin() * 3.0;
        }
        let w = Array1::from_shape_fn(n, |i| 0.4 + (i as f64 * 0.11).cos().abs());

        let design = DesignMatrix::from(x_orig.clone());
        let cond = ParametricColumnConditioning::from_column_indices(&design, &[0, 1, 2]);
        assert!(cond.is_active(), "conditioning must be active");

        // `M` and `M⁻¹` materialized from the two primitives themselves, so the
        // composition below is checked rather than assumed to be inverse.
        let eye = Array2::<f64>::eye(p);
        let m = cond.left_multiply_by_m(&eye);
        let m_inv = cond.right_multiply_by_m_inv(&eye);
        let round_trip = m.dot(&m_inv);
        let round_trip_err = round_trip
            .iter()
            .zip(eye.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            round_trip_err < 1e-12,
            "left_multiply_by_m and right_multiply_by_m_inv must be mutually \
             inverse; max |M·M⁻¹ − I| = {round_trip_err:e}"
        );

        let x_int = condition_design(&cond, &x_orig);
        let gram_int = weighted_gram(&x_int, &w);
        let gram_orig = weighted_gram(&x_orig, &w);

        // A non-trivial symmetric PSD penalty in the ORIGINAL basis, pushed into
        // the internal basis by the congruence `S_int = Mᵀ·S_orig·M` that the
        // design change induces.
        let mut s_orig = Array2::<f64>::zeros((p, p));
        s_orig[[1, 1]] = 2.0;
        s_orig[[2, 2]] = 5.0;
        s_orig[[1, 2]] = -0.75;
        s_orig[[2, 1]] = -0.75;
        let s_int = m.t().dot(&s_orig).dot(&m);

        let h_orig = &gram_orig + &s_orig;
        let h_int = &gram_int + &s_int;
        let f_orig_expected = dense_inverse(&h_orig).dot(&gram_orig);
        let f_int = dense_inverse(&h_int).dot(&gram_int);

        let f_orig_actual = cond.left_multiply_by_m(&cond.right_multiply_by_m_inv(&f_int));

        let scale = f_orig_expected
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0_f64, f64::max)
            .max(1.0);
        let max_err = f_orig_actual
            .iter()
            .zip(f_orig_expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-9 * scale,
            "M·F_int·M⁻¹ must equal H_orig⁻¹·(X'WX)_orig; max |Δ| = {max_err:e} \
             (scale {scale:e})\nactual=\n{f_orig_actual:?}\nexpected=\n{f_orig_expected:?}"
        );

        // The EDF channel every downstream consumer reads: tr(F) is a similarity
        // invariant, so the back-transform cannot move it. This is also the
        // property that makes the restored `F` agree with `edf_total`.
        let tr = |a: &Array2<f64>| (0..a.nrows()).map(|i| a[[i, i]]).sum::<f64>();
        assert!(
            (tr(&f_orig_actual) - tr(&f_int)).abs() < 1e-9,
            "tr(F) is similarity-invariant: internal {} vs back-transformed {}",
            tr(&f_int),
            tr(&f_orig_actual)
        );

        // And the consistency identity the whole inference block is tied to,
        // asserted in the ORIGINAL basis where consumers read it.
        let hf = h_orig.dot(&f_orig_actual);
        let identity_err = hf
            .iter()
            .zip(gram_orig.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let gram_scale = gram_orig
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0_f64, f64::max)
            .max(1.0);
        assert!(
            identity_err < 1e-9 * gram_scale,
            "H·F = X'WX must survive the back-transform; max |Δ| = {identity_err:e} \
             (scale {gram_scale:e})"
        );
    }

    /// `tr(X'WX · Σ_ρ)` (the WPS corrected-EDF term) is congruence-invariant:
    /// computing it from the internal-basis Gram with the internal-basis
    /// covariance gives the identical value as from the back-transformed
    /// original-basis pair. This is why restoring the Gram cannot perturb the
    /// corrected EDF for pure-smooth models while finally making it correct for
    /// parametric ones.
    #[test]
    fn wps_trace_is_invariant_under_backtransform() {
        let n = 24usize;
        let mut x_orig = Array2::<f64>::ones((n, 3));
        for i in 0..n {
            let t = i as f64;
            x_orig[[i, 1]] = 1.0 + 0.7 * t;
            x_orig[[i, 2]] = (t * 0.21).cos() * 2.5 - 0.4 * t;
        }
        let w = Array1::from_shape_fn(n, |i| 0.5 + (i as f64 * 0.09).sin().abs());

        let design = DesignMatrix::from(x_orig.clone());
        let cond = ParametricColumnConditioning::from_column_indices(&design, &[0, 1, 2]);

        let x_int = condition_design(&cond, &x_orig);
        let gram_int = weighted_gram(&x_int, &w);

        // Arbitrary SPD smoothing-uncertainty covariance Σ in the internal
        // basis; back-transform as a COVARIANCE (M·Σ·Mᵀ) — the companion map to
        // the Gram's congruence — via left_multiply_by_m / right_multiply_by_m_transpose.
        let mut sigma_int = Array2::<f64>::eye(3) * 0.3;
        sigma_int[[1, 2]] = 0.05;
        sigma_int[[2, 1]] = 0.05;

        let gram_orig = cond.backtransform_penalized_hessian(&gram_int);
        let sigma_orig = cond.right_multiply_by_m_transpose(&cond.left_multiply_by_m(&sigma_int));

        let trace = |a: &Array2<f64>, b: &Array2<f64>| -> f64 {
            let k = a.nrows();
            (0..k)
                .map(|i| (0..k).map(|j| a[[i, j]] * b[[j, i]]).sum::<f64>())
                .sum()
        };
        let t_int = trace(&gram_int, &sigma_int);
        let t_orig = trace(&gram_orig, &sigma_orig);
        assert!(
            (t_int - t_orig).abs() < 1e-9,
            "tr(X'WX·Σ) must be congruence-invariant: internal={t_int} original={t_orig}"
        );
    }
}
