//! The derivatives of a radial design in the logarithms `ψ` of its scales, as an operator.
//!
//! The matrices of all of them would be large: for 400,000 rows, 2,000 columns and 16 scales, 100
//! GB for the first ones alone. All of them come from the few numbers per pair of a row and a
//! center that [`RadialPairs`] has. With the components `s_a` of `r²`
//!
//! ```text
//! ∂φ/∂ψ_a       = q s_a + g_a φ
//! ∂²φ/∂ψ_a∂ψ_b  = t s_a s_b + 2 q s_a [a = b] + q (g_b s_a + g_a s_b) + (g_a g_b + Λ_ab) φ
//! ```
//!
//! where `g_a` and `Λ_ab` belong to a factor of the kernel that depends on the scales. One is
//! `κ^δ` of a hybrid Duchon kernel, whose share for each of `d` axes is `δ/d`. The other is the
//! amplitude `α` of a [`DesignKernelChart`], which adds `∂ln α/∂ψ_a` to `g_a` and is
//! `Λ_ab = ∂²ln α/∂ψ_a∂ψ_b`.
//!
//! `ψ_a` moves the scale of axis `a` and, through the mean of all, the length scale. In `r²/ℓ²`
//! the mean cancels, so these are the derivatives in `ψ_a` as the optimizer has it (#1376).

use super::*;

/// Rows that one task takes in a product.
const PRODUCT_ROWS: usize = 1000;

/// Fewer rows are one task.
const PARALLEL_PRODUCT_MIN_ROWS: usize = 10_000;

include!("duchon_logarithmic_psi.rs");

/// A derivative of the design in the logarithms of its scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PsiDerivative {
    First(usize),
    /// In two scales, or twice in one.
    Second(usize, usize),
}

/// `q s + g φ`, or `q + g φ` where the kernel has no `q s`.
pub(crate) fn first_kernel_value(phi: f64, q: f64, s: f64, g: f64) -> f64 {
    if s == ALGEBRAIC_PER_AXIS_COMPONENT { q + g * phi } else { q * s + g * phi }
}

/// `t s_a s_b + 2 q s_a [a = b] + q (g_b s_a + g_a s_b) + (g_a g_b + Λ) φ`, or
/// `t + (g_a + g_b) q + (g_a g_b + Λ) φ` where the kernel has no `q s`.
pub(crate) fn second_kernel_value(
    [phi, q, t]: RadialJet,
    [s_a, s_b]: [f64; 2],
    twice_in_one: bool,
    [g_a, g_b]: [f64; 2],
    lambda: f64,
) -> f64 {
    if s_a == ALGEBRAIC_PER_AXIS_COMPONENT && s_b == ALGEBRAIC_PER_AXIS_COMPONENT {
        return t + (g_a + g_b) * q + (g_a * g_b + lambda) * phi;
    }
    let overlap = if twice_in_one { s_a } else { 0.0 };
    t * s_a * s_b
        + 2.0 * q * overlap
        + q * (g_b * s_a + g_a * s_b)
        + (g_a * g_b + lambda) * phi
}

/// The columns of other terms that are taken out of the design, with `Qᵀ` times each derivative
/// that was asked for by rows.
#[derive(Debug)]
struct RowProjection {
    projector: FixedRowSpaceProjector,
    coordinates: std::sync::Mutex<HashMap<PsiDerivative, Arc<Array2<f64>>>>,
}

/// The derivatives of a radial design in the logarithms of its scales.
#[derive(Debug, Clone)]
pub struct ImplicitDesignPsiDerivative {
    pairs: RadialPairs,
    rows: usize,
    centers: usize,
    /// The columns are the kernel times this, then `polynomials` columns that no scale moves, all
    /// of it times `transform`. `None` is the identity.
    kernel_transform: Option<Array2<f64>>,
    polynomials: usize,
    transform: Option<Array2<f64>>,
    /// The amplitude `α`, `g_a` and `Λ_ab`.
    amplitude: f64,
    share: Vec<f64>,
    lambda: Array2<f64>,
    /// Whether a matrix larger than the memory budget is an error of whoever asks for it.
    refuses_large_matrices: bool,
    logarithmic_correction: Option<Arc<DuchonLogarithmicPsiCorrection>>,
    projection: Option<Arc<RowProjection>>,
}

impl ImplicitDesignPsiDerivative {
    /// From `φ`, `q`, `t` (`rows × centers`, row by row) and the components of each pair.
    pub fn new(
        phi: Array1<f64>,
        q: Array1<f64>,
        t: Array1<f64>,
        components: Array2<f64>,
        kernel_transform: Option<Array2<f64>>,
        transform: Option<Array2<f64>>,
        rows: usize,
        centers: usize,
        polynomials: usize,
        axes: usize,
    ) -> Self {
        assert_eq!(phi.len(), rows * centers);
        assert_eq!((q.len(), t.len()), (phi.len(), phi.len()));
        assert_eq!(components.dim(), (phi.len(), axes));
        let jets = phi.iter().zip(&q).zip(&t).map(|((&phi, &q), &t)| [phi, q, t]).collect();
        let pairs = RadialPairs::Stored { jets, components: components.iter().copied().collect() };
        Self {
            pairs,
            rows,
            centers,
            kernel_transform,
            polynomials,
            transform,
            amplitude: 1.0,
            share: vec![0.0; axes],
            lambda: Array2::zeros((axes, axes)),
            refuses_large_matrices: false,
            logarithmic_correction: None,
            projection: None,
        }
    }

    pub fn n_data(&self) -> usize {
        self.rows
    }

    pub fn n_axes(&self) -> usize {
        self.share.len()
    }

    /// The number of columns.
    pub fn p_out(&self) -> usize {
        let kernel_columns = self.kernel_transform.as_ref().map_or(self.centers, Array2::ncols);
        self.transform.as_ref().map_or(kernel_columns + self.polynomials, Array2::ncols)
    }

    /// The same derivatives of the design with some columns taken out of it.
    pub fn with_fixed_row_space_projection(
        mut self,
        projector: FixedRowSpaceProjector,
    ) -> Result<Self, BasisError> {
        if projector.nrows() != self.rows {
            crate::bail_dim_basis!(
                "the columns to project out have {} rows and the design {}",
                projector.nrows(),
                self.rows
            );
        }
        if projector.rank() > 0 {
            self.projection =
                Some(Arc::new(RowProjection { projector, coordinates: Default::default() }));
        }
        Ok(self)
    }

    /// The entries of row `i` with the centers. `components` has room for those of a pair.
    fn fill_row(
        &self,
        derivative: PsiDerivative,
        i: usize,
        kept_jets: Option<&[RadialJet]>,
        components: &mut [f64],
        row: &mut [f64],
    ) -> Result<(), BasisError> {
        let scale = self.amplitude;
        match derivative {
            PsiDerivative::First(a) => {
                let g = self.share[a];
                self.pairs.fill_row(i, kept_jets, components, row, |[phi, q, _], s| {
                    scale * first_kernel_value(phi, q, s[a], g)
                })
            }
            PsiDerivative::Second(a, b) => {
                let (g, lambda) = ([self.share[a], self.share[b]], self.lambda[[a, b]]);
                self.pairs.fill_row(i, kept_jets, components, row, |jet, s| {
                    scale * second_kernel_value(jet, [s[a], s[b]], a == b, g, lambda)
                })
            }
        }
    }

    /// The rows that one task takes.
    fn tasks(&self) -> Vec<std::ops::Range<usize>> {
        let size =
            if self.rows < PARALLEL_PRODUCT_MIN_ROWS { self.rows.max(1) } else { PRODUCT_ROWS };
        (0..self.rows).step_by(size).map(|start| start..(start + size).min(self.rows)).collect()
    }

    /// `rows × centers`.
    fn rows_at_centers(
        &self,
        derivative: PsiDerivative,
        rows: std::ops::Range<usize>,
        kept_jets: Option<&[RadialJet]>,
    ) -> Result<Array2<f64>, BasisError> {
        let mut out = Array2::<f64>::zeros((rows.len(), self.centers));
        out.as_slice_mut()
            .expect("a new matrix is contiguous")
            .par_chunks_mut(self.centers.max(1))
            .zip(rows)
            .try_for_each_init(
                || vec![0.0; self.n_axes()],
                |components, (row, i)| self.fill_row(derivative, i, kept_jets, components, row),
            )?;
        Ok(out)
    }

    /// `vᵀ` times the derivative, for each center.
    fn transpose_at_centers(
        &self,
        derivative: PsiDerivative,
        v: &ArrayView1<f64>,
    ) -> Result<Array1<f64>, BasisError> {
        assert_eq!(v.len(), self.rows);
        let parts = self
            .tasks()
            .into_par_iter()
            .map(|rows| -> Result<Array1<f64>, BasisError> {
                let mut components = vec![0.0; self.n_axes()];
                let mut row = vec![0.0; self.centers];
                let mut sum = Array1::<f64>::zeros(self.centers);
                for i in rows.filter(|&i| v[i] != 0.0) {
                    self.fill_row(derivative, i, None, &mut components, &mut row)?;
                    for (sum, value) in sum.iter_mut().zip(&row) {
                        *sum += v[i] * value;
                    }
                }
                Ok(sum)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(parts.iter().fold(Array1::zeros(self.centers), |total, part| total + part))
    }

    /// The columns of the design from those of the centers.
    fn to_columns(&self, at_centers: Array2<f64>) -> Array2<f64> {
        let kernel = match &self.kernel_transform {
            Some(transform) => fast_ab(&at_centers, transform),
            None => at_centers,
        };
        let padded = if self.polynomials > 0 {
            let mut padded = Array2::zeros((kernel.nrows(), kernel.ncols() + self.polynomials));
            padded.slice_mut(s![.., ..kernel.ncols()]).assign(&kernel);
            padded
        } else {
            kernel
        };
        match &self.transform {
            Some(transform) => fast_ab(&padded, transform),
            None => padded,
        }
    }

    /// [`Self::to_columns`] of one row.
    fn row_to_columns(&self, at_centers: Array1<f64>) -> Array1<f64> {
        let kernel = match &self.kernel_transform {
            Some(transform) => transform.t().dot(&at_centers),
            None => at_centers,
        };
        let mut padded = Array1::zeros(kernel.len() + self.polynomials);
        padded.slice_mut(s![..kernel.len()]).assign(&kernel);
        match &self.transform {
            Some(transform) => transform.t().dot(&padded),
            None => padded,
        }
    }

    /// The coefficients of the kernels from those of the columns.
    fn to_centers(&self, u: &ArrayView1<f64>) -> Array1<f64> {
        let padded = match &self.transform {
            Some(transform) => transform.dot(u),
            None => u.to_owned(),
        };
        let kernel = padded.slice(s![..padded.len() - self.polynomials]);
        match &self.kernel_transform {
            Some(transform) => transform.dot(&kernel),
            None => kernel.to_owned(),
        }
    }

    /// `(∂X)ᵀv`.
    pub fn transpose(
        &self,
        derivative: PsiDerivative,
        v: &ArrayView1<f64>,
    ) -> Result<Array1<f64>, BasisError> {
        if self.logarithmic_correction.is_some() {
            return self.logarithmic_transpose(derivative, v);
        }
        let at_centers = match &self.projection {
            Some(projection) => {
                let projected = projection.projector.project_vector_owned(v.to_owned());
                self.transpose_at_centers(derivative, &projected.view())?
            }
            None => self.transpose_at_centers(derivative, v)?,
        };
        Ok(self.row_to_columns(at_centers))
    }

    /// `(∂X)u`.
    pub fn forward(
        &self,
        derivative: PsiDerivative,
        u: &ArrayView1<f64>,
    ) -> Result<Array1<f64>, BasisError> {
        assert_eq!(u.len(), self.p_out());
        if self.logarithmic_correction.is_some() {
            return self.logarithmic_forward(derivative, u);
        }
        let at_centers = self.to_centers(u);
        let parts = self
            .tasks()
            .into_par_iter()
            .map(|rows| -> Result<Vec<f64>, BasisError> {
                let mut components = vec![0.0; self.n_axes()];
                let mut row = vec![0.0; self.centers];
                rows.map(|i| {
                    self.fill_row(derivative, i, None, &mut components, &mut row)?;
                    Ok(row.iter().zip(&at_centers).fold(0.0, |sum, (value, u)| sum + value * u))
                })
                .collect()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let values = Array1::from_vec(parts.concat());
        Ok(match &self.projection {
            Some(projection) => projection.projector.project_vector_owned(values),
            None => values,
        })
    }

    /// `∂X` as a matrix.
    pub fn matrix(&self, derivative: PsiDerivative) -> Result<Array2<f64>, BasisError> {
        if self.refuses_large_matrices {
            assert_no_dense_derivative_materialization(self.rows, self.p_out(), self.n_axes());
        }
        if self.logarithmic_correction.is_some() {
            return self.row_chunk(derivative, 0..self.rows);
        }
        let mut matrix =
            self.to_columns(self.rows_at_centers(derivative, 0..self.rows, None)?);
        if let Some(projection) = &self.projection {
            projection.projector.project_matrix_in_place(&mut matrix)?;
        }
        Ok(matrix)
    }

    /// Some rows of `∂X`.
    pub fn row_chunk(
        &self,
        derivative: PsiDerivative,
        rows: std::ops::Range<usize>,
    ) -> Result<Array2<f64>, BasisError> {
        let chunk = self.corrected_rows(derivative, rows)?;
        Ok(match derivative {
            PsiDerivative::First(_) => self.to_columns(chunk),
            PsiDerivative::Second(..) => chunk,
        })
    }

    /// Some rows with everything that is added to the kernel's and taken out of them: of a first
    /// derivative for the centers, of a second one for the columns.
    fn corrected_rows(
        &self,
        derivative: PsiDerivative,
        rows: std::ops::Range<usize>,
    ) -> Result<Array2<f64>, BasisError> {
        let mut chunk = self.rows_at_centers(derivative, rows.clone(), self.pairs.kept_jets())?;
        if let PsiDerivative::Second(..) = derivative {
            chunk = self.to_columns(chunk);
        }
        self.add_logarithmic_correction(derivative, rows.clone(), &mut chunk);
        if let Some(projection) = &self.projection {
            let coordinates = self.projected_coordinates(projection, derivative)?;
            chunk -= &fast_ab(&projection.projector.range_rows(rows), coordinates.as_ref());
        }
        Ok(chunk)
    }

    /// `Qᵀ` times what [`Self::corrected_rows`] has before `Q` is taken out.
    fn projected_coordinates(
        &self,
        projection: &RowProjection,
        derivative: PsiDerivative,
    ) -> Result<Arc<Array2<f64>>, BasisError> {
        let derivative = match derivative {
            PsiDerivative::Second(a, b) => PsiDerivative::Second(a.min(b), a.max(b)),
            first => first,
        };
        let known = || projection.coordinates.lock().unwrap_or_else(|poison| poison.into_inner());
        if let Some(coordinates) = known().get(&derivative) {
            return Ok(Arc::clone(coordinates));
        }
        let range = projection.projector.range_rows(0..self.rows);
        let width = match derivative {
            PsiDerivative::First(_) => self.centers,
            PsiDerivative::Second(..) => self.p_out(),
        };
        let mut coordinates = Array2::<f64>::zeros((range.ncols(), width));
        for (direction, mut row) in range.columns().into_iter().zip(coordinates.rows_mut()) {
            let mut values = self.transpose_at_centers(derivative, &direction)?;
            if let PsiDerivative::Second(..) = derivative {
                values = self.row_to_columns(values);
            }
            if self.logarithmic_correction.is_some() {
                for start in (0..self.rows).step_by(PRODUCT_ROWS) {
                    let end = (start + PRODUCT_ROWS).min(self.rows);
                    let mut chunk = Array2::<f64>::zeros((end - start, width));
                    self.add_logarithmic_correction(derivative, start..end, &mut chunk);
                    values += &chunk.t().dot(&direction.slice(s![start..end]));
                }
            }
            row.assign(&values);
        }
        let coordinates = Arc::new(coordinates);
        known().insert(derivative, Arc::clone(&coordinates));
        Ok(coordinates)
    }

    pub fn transpose_mul(
        &self,
        axis: usize,
        v: &ArrayView1<f64>,
    ) -> Result<Array1<f64>, BasisError> {
        self.transpose(PsiDerivative::First(axis), v)
    }

    pub fn transpose_mul_second_diag(
        &self,
        axis: usize,
        v: &ArrayView1<f64>,
    ) -> Result<Array1<f64>, BasisError> {
        self.transpose(PsiDerivative::Second(axis, axis), v)
    }

    pub fn transpose_mul_second_cross(
        &self,
        axis_d: usize,
        axis_e: usize,
        v: &ArrayView1<f64>,
    ) -> Result<Array1<f64>, BasisError> {
        self.transpose(PsiDerivative::Second(axis_d, axis_e), v)
    }

    pub fn forward_mul(&self, axis: usize, u: &ArrayView1<f64>) -> Result<Array1<f64>, BasisError> {
        self.forward(PsiDerivative::First(axis), u)
    }

    pub fn forward_mul_second_diag(
        &self,
        axis: usize,
        u: &ArrayView1<f64>,
    ) -> Result<Array1<f64>, BasisError> {
        self.forward(PsiDerivative::Second(axis, axis), u)
    }

    pub fn forward_mul_second_cross(
        &self,
        axis_d: usize,
        axis_e: usize,
        u: &ArrayView1<f64>,
    ) -> Result<Array1<f64>, BasisError> {
        self.forward(PsiDerivative::Second(axis_d, axis_e), u)
    }

    pub fn materialize_first(&self, axis: usize) -> Result<Array2<f64>, BasisError> {
        self.matrix(PsiDerivative::First(axis))
    }

    pub fn materialize_second_diag(&self, axis: usize) -> Result<Array2<f64>, BasisError> {
        self.matrix(PsiDerivative::Second(axis, axis))
    }

    pub fn materialize_second_cross(
        &self,
        axis_d: usize,
        axis_e: usize,
    ) -> Result<Array2<f64>, BasisError> {
        self.matrix(PsiDerivative::Second(axis_d, axis_e))
    }

    pub fn row_chunk_first(
        &self,
        axis: usize,
        rows: std::ops::Range<usize>,
    ) -> Result<Array2<f64>, BasisError> {
        self.row_chunk(PsiDerivative::First(axis), rows)
    }

    pub fn row_chunk_second_diag(
        &self,
        axis: usize,
        rows: std::ops::Range<usize>,
    ) -> Result<Array2<f64>, BasisError> {
        self.row_chunk(PsiDerivative::Second(axis, axis), rows)
    }

    pub fn row_chunk_second_cross(
        &self,
        axis_d: usize,
        axis_e: usize,
        rows: std::ops::Range<usize>,
    ) -> Result<Array2<f64>, BasisError> {
        self.row_chunk(PsiDerivative::Second(axis_d, axis_e), rows)
    }

    pub fn row_vector_first_into(
        &self,
        axis: usize,
        row: usize,
        mut out: ArrayViewMut1<'_, f64>,
    ) -> Result<(), BasisError> {
        out.assign(&self.row_chunk_first(axis, row..row + 1)?.row(0));
        Ok(())
    }
}

/// The amplitude `scale` that a design multiplies its kernels with, so that they are no smaller
/// than what `f64` holds, and the two centers whose kernel is 1 with it. A kernel without a pair
/// has the amplitude 1 at all scales.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DesignKernelChart {
    pub scale: f64,
    pub reference_pair: Option<(usize, usize)>,
}

impl DesignKernelChart {
    pub(crate) const IDENTITY: Self = Self { scale: 1.0, reference_pair: None };
}

/// `∂ln α/∂ψ_a` and `∂²ln α/∂ψ_a∂ψ_b` of the amplitude `α = 1/|K|` with `K` the kernel at the
/// reference pair: `−K_a/K` and `−K_ab/K + (K_a/K)(K_b/K)`. `share` is `g_a` without `α`.
///
/// They come from the same values that every pair of the design has, also at a collision, where a
/// kernel with logarithms has other derivatives than its homogeneous part (#979). `α` can be 1 at
/// one scale and still move with it (#2735).
pub(crate) fn design_chart_jets(
    chart: DesignKernelChart,
    centers: ArrayView2<'_, f64>,
    eta: Option<&[f64]>,
    kind: &RadialScalarKind,
    per_axis: bool,
    share: f64,
) -> Result<(Vec<f64>, Array2<f64>), BasisError> {
    let dim = centers.ncols();
    let axes = if per_axis { dim } else { 1 };
    let (mut first, mut second) = (vec![0.0; axes], Array2::<f64>::zeros((axes, axes)));
    let Some((i, j)) = chart.reference_pair else {
        if chart.scale != 1.0 {
            crate::bail_invalid_basis!(
                "the kernel has the amplitude {} without a pair of centers that defines it",
                chart.scale
            );
        }
        return Ok((first, second));
    };
    let weights = eta.map_or_else(|| vec![1.0; dim], centered_aniso_metric_weights);
    let mut components: Vec<f64> = weights
        .iter()
        .enumerate()
        .map(|(axis, weight)| {
            let step = centers[[i, axis]] - centers[[j, axis]];
            weight * step * step
        })
        .collect();
    let r2: f64 = components.iter().sum();
    let r = r2.sqrt();
    let (phi, q, t) = if per_axis {
        kind.eval_design_triplet(r)?
    } else {
        let (phi, q, t, component) = kind.eval_scalar_total_psi_carriers(r)?;
        components = vec![component];
        (phi, q, t)
    };
    if !(phi.is_finite() && phi != 0.0) {
        crate::bail_invalid_basis!(
            "the kernel between the centers {i} and {j} at the distance {r:.6e} is {phi:e}, so an \
             amplitude from it has no derivative"
        );
    }
    let (log_value, log_radial) = DuchonLogarithmicPsiCorrection::coefficients(kind)
        .filter(|_| per_axis)
        .map_or((0.0, 0.0), |terms| DuchonLogarithmicPsiCorrection::evaluate(&terms, r2));
    for (first, &s) in first.iter_mut().zip(&components) {
        *first = -(first_kernel_value(phi, q, s, share) + log_value / dim as f64) / phi;
    }
    for ((a, b), second) in second.indexed_iter_mut() {
        let s = [components[a], components[b]];
        let kernel = second_kernel_value([phi, q, t], s, a == b, [share, share], 0.0)
            + (log_radial * (s[0] + s[1]) + 2.0 * share * log_value) / dim as f64;
        *second = -kernel / phi + first[a] * first[b];
    }
    Ok((first, second))
}

/// The derivatives of a radial design in the logarithm of its one scale, or with `per_axis` in
/// those of all axes. `eta` are the logarithms of the scales of the axes.
pub(crate) fn build_design_psi_derivatives(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    eta: Option<&[f64]>,
    per_axis: bool,
    kernel_transform: Option<Array2<f64>>,
    transform: Option<Array2<f64>>,
    polynomials: usize,
    kind: &RadialScalarKind,
    chart: DesignKernelChart,
) -> Result<ImplicitDesignPsiDerivative, BasisError> {
    let pairs = RadialPairs::new(data, centers, eta, kind, per_axis)?;
    let exponent = kind.scaling_exponent();
    let share = if per_axis { exponent / data.ncols() as f64 } else { exponent };
    let (first, lambda) = design_chart_jets(chart, centers, eta, kind, per_axis, share)?;
    let is_formed = matches!(pairs, RadialPairs::Formed(_));
    Ok(ImplicitDesignPsiDerivative {
        pairs,
        rows: data.nrows(),
        centers: centers.nrows(),
        kernel_transform,
        polynomials,
        transform,
        amplitude: chart.scale,
        share: first.iter().map(|first| share + first).collect(),
        lambda,
        refuses_large_matrices: share != 0.0
            || (is_formed && !matches!(kind, RadialScalarKind::Matern { .. })),
        logarithmic_correction: eta
            .filter(|_| per_axis)
            .and_then(|eta| DuchonLogarithmicPsiCorrection::new(data, centers, eta, kind)),
        projection: None,
    })
}

/// [`build_design_psi_derivatives`] in all axes. A Matérn design also has its first and its
/// second derivatives in each axis as matrices, if they fit in memory.
pub(crate) fn build_aniso_design_psi_derivatives(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    eta: &[f64],
    kernel_transform: Option<Array2<f64>>,
    transform: Option<Array2<f64>>,
    polynomials: usize,
    kind: &RadialScalarKind,
    chart: DesignKernelChart,
) -> Result<AnisoBasisPsiDerivatives, BasisError> {
    let operator = build_design_psi_derivatives(
        data,
        centers,
        Some(eta),
        true,
        kernel_transform,
        transform,
        polynomials,
        kind,
        chart,
    )?;
    let dim = data.ncols();
    let policy = gam_runtime::resource::ResourcePolicy::default_library();
    let has_matrices = matches!(kind, RadialScalarKind::Matern { .. })
        && !should_use_implicit_operators_with_policy(
            data.nrows(),
            operator.p_out(),
            dim,
            &policy,
        );
    let matrices = |derivative: fn(usize) -> PsiDerivative| {
        (0..if has_matrices { dim } else { 0 })
            .map(|axis| operator.matrix(derivative(axis)))
            .collect::<Result<Vec<_>, _>>()
    };
    Ok(AnisoBasisPsiDerivatives {
        design_first: matrices(PsiDerivative::First)?,
        design_second_diag: matrices(|axis| PsiDerivative::Second(axis, axis))?,
        penalties_first: vec![Vec::new(); dim],
        penalties_second_diag: vec![Vec::new(); dim],
        penalties_cross_pairs: Vec::new(),
        penalties_cross_provider: None,
        implicit_operator: Some(operator),
    })
}
