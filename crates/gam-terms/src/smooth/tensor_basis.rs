//! The product smooths `te()`, `ti()` and `t2()`.
//!
//! A [`TensorMargin`] is one variable: its columns, the roughness `S` and the Gram `G` of its
//! functions, and the knots the fit saves. The columns of the product, the chart that makes them
//! identifiable and every penalty are derived from the margins.
//!
//! Every penalty is a functional of the fitted function and never of its coefficients (SPEC
//! rule 5, #1561, #2901). Where a penalty leaves a margin alone, it integrates over that margin
//! with `G`. An identity there would agree with the integral only for an orthonormal basis, and
//! B-splines and natural cubic splines are none.

use super::*;
use crate::basis::{
    CanonicalPenaltyBlock, OneDimensionalBoundary, analyze_penalty_block, bspline_function_gram,
    charted_design, constructive_ridge_from_null_metric_factor, cubic_regression_function_gram,
    cyclic_bspline_derivative_penalty_factor, periodic_bspline_function_gram,
    sum_to_zero_transform,
};
use faer::Side;
use faer::sparse::SparseRowMat;
use gam_linalg::faer_ndarray::{FaerEigh, FaerSvd, rrqr_nullspace_basis};
use gam_linalg::matrix::{SparseDesignMatrix, tensor_product_design};
use gam_problem::penalty_matrix::kronecker_product;
use rayon::prelude::*;

/// One variable of a product smooth.
struct TensorMargin {
    design: DesignMatrix,
    /// `S / ‖S‖_F`. A product has one smoothing parameter for each margin, so the roughness gets
    /// its unit in the margin's own coordinates. With a unit for the product only, the smoothing
    /// along one variable would depend on how many functions the others have.
    roughness: ConstructiveQuadratic,
    /// `‖S‖_F`.
    roughness_scale: f64,
    /// `G = ∫ b(t) b(t)ᵀ dt`.
    gram: Array2<f64>,
    /// The knots of a B-spline, the places whose values are the coefficients of a natural cubic
    /// spline (#1074), or the first and last place and all between them on a circle.
    knots: Array1<f64>,
    degree: usize,
    is_cr: bool,
    /// Set for every margin on a circle, so that a prediction wraps as the fit did.
    period: Option<f64>,
}

impl TensorMargin {
    fn build(
        dim: usize,
        x: ArrayView1<'_, f64>,
        spec: &BSplineBasisSpec,
        declared_period: Option<f64>,
    ) -> Result<Self, BasisError> {
        let mut spec = spec.clone();
        // The chart of the product decides what is identifiable. A margin keeps all its columns.
        spec.identifiability = BSplineIdentifiability::None;
        let circle = match spec.knotspec {
            BSplineKnotSpec::PeriodicUniform { data_range, num_basis, .. } => {
                Some((data_range, num_basis))
            }
            _ => None,
        };
        if let Some(period) = declared_period
            && circle.is_none()
            && spec.boundary.period().is_none()
        {
            let BSplineKnotSpec::Generate { data_range: (start, _), .. } = spec.knotspec else {
                crate::bail_invalid_basis!(
                    "TensorBSpline margin {dim} declares period {period} but its knot \
                     specification has no generated range to anchor the period on; use a \
                     PeriodicUniform marginal knotspec"
                );
            };
            if !(period.is_finite() && period > 0.0) {
                crate::bail_invalid_basis!(
                    "TensorBSpline margin {dim} period must be positive and finite, got {period}"
                );
            }
            spec.boundary = OneDimensionalBoundary::Cyclic { start, end: start + period };
        }

        let built = build_bspline_basis_1d(x, &spec)?;
        let (knots, degree, is_cr, periodic) = match built.metadata {
            BasisMetadata::BSpline1D { knots, periodic, degree, .. } => {
                (knots, degree.unwrap_or(spec.degree), false, periodic)
            }
            BasisMetadata::CubicRegression1D { knots, .. } => (knots, spec.degree, true, None),
            _ => crate::bail_invalid_basis!(
                "internal: margin {dim} of a tensor smooth is neither a B-spline nor a natural \
                 cubic spline"
            ),
        };
        let gram = match periodic {
            Some((start, period, sites)) => {
                periodic_bspline_function_gram(start, start + period, degree, sites)?
            }
            None if is_cr => cubic_regression_function_gram(&knots)?,
            None => bspline_function_gram(&knots, degree)?,
        };
        let roughness = match periodic {
            // The plain `∮ (f^(m))²`, and not the harmonic roughness of a smooth on a circle.
            // That one leaves the fundamental wave free and says so in a structural frame. A
            // product reads what is free from the matrix, so the wave times what the other
            // margins leave free would be held by the error of the spline alone.
            Some((_, period, sites)) => ConstructiveQuadratic::from_energy_factor(
                cyclic_bspline_derivative_penalty_factor(
                    degree,
                    sites,
                    period,
                    spec.penalty_order,
                )?,
                "roughness of a periodic tensor margin",
            )?,
            None => built
                .active_penalties
                .first()
                .ok_or_else(|| {
                    BasisError::InvalidInput(format!(
                        "internal: margin {dim} of a tensor smooth has no roughness"
                    ))
                })?
                .quadratic("roughness of a tensor margin")?,
        };
        let width = built.design.ncols();
        if gram.dim() != (width, width) || roughness.dim() != (width, width) {
            crate::bail_dim_basis!(
                "internal: margin {dim} of a tensor smooth has {width} columns, a Gram of {:?} \
                 and a roughness of {:?}",
                gram.dim(),
                roughness.dim()
            );
        }
        let (roughness, roughness_scale) = roughness.normalized();

        let (knots, period) = match (circle, periodic) {
            (Some(((start, end), sites)), _) => {
                (Array1::linspace(start, end, sites), Some(end - start))
            }
            (None, Some((start, period, sites))) if declared_period.is_some() => {
                (Array1::linspace(start, start + period, sites), declared_period)
            }
            _ => (knots, declared_period),
        };
        Ok(Self {
            design: built.design,
            roughness,
            roughness_scale,
            gram,
            knots,
            degree,
            is_cr,
            period,
        })
    }

    /// Split the margin's functions into those its roughness leaves free and the rest.
    fn split(&self) -> Result<MarginSplit, BasisError> {
        let CanonicalPenaltyBlock { eigenvalues, eigenvectors, rank_tol, .. } =
            analyze_penalty_block(&self.roughness)?;
        let measure = self.gram.sum();
        if !(measure.is_finite() && measure > 0.0) {
            crate::bail_invalid_basis!(
                "internal: the functions of a tensor margin have the measure {measure}"
            );
        }
        let (bent, free): (Vec<usize>, Vec<usize>) =
            (0..eigenvalues.len()).partition(|&mode| eigenvalues[mode] > rank_tol);
        let width = self.roughness.nrows();

        // G U₀ (U₀ᵀ G U₀)⁻¹ U₀ᵀ G.
        let null_basis = eigenvectors.select(Axis(1), &free);
        let null_mass = if free.is_empty() {
            ConstructiveQuadratic::zero(width)
        } else {
            let image = self.gram.dot(&null_basis);
            let metric = null_basis.t().dot(&image);
            mass(&image, &metric, measure, "mass of a tensor margin's null functions")?
        };
        // U₁ (U₁ᵀ G⁻¹ U₁)⁻¹ U₁ᵀ. The columns of G⁻¹ U₁ are the functions orthogonal to the free
        // ones, since U₀ᵀ G G⁻¹ U₁ = 0, and this is the mass of the projection onto them.
        // `G` minus the mass above is the same matrix, but as a difference it could be
        // indefinite by rounding.
        let other_mass = if bent.is_empty() {
            ConstructiveQuadratic::zero(width)
        } else {
            let basis = eigenvectors.select(Axis(1), &bent);
            let (values, vectors) = positive_modes(&self.gram, "Gram of a tensor margin")?;
            let mut root = vectors.t().dot(&basis);
            for (mut row, value) in root.rows_mut().into_iter().zip(&values) {
                let scale = value.sqrt().recip();
                row.mapv_inplace(|entry| entry * scale);
            }
            let metric = root.t().dot(&root);
            mass(&basis, &metric, measure, "mass of a tensor margin's other functions")?
        };
        Ok(MarginSplit { null_basis, rank_tol, rank: bent.len(), null_mass, other_mass, measure })
    }

    /// The constant and the trends among the functions the roughness leaves free, orthogonal
    /// under `G`. Each frame is orthonormal in the coefficients.
    fn free_frames(&self, split: &MarginSplit) -> Result<[Array2<f64>; 2], BasisError> {
        let null = &split.null_basis;
        let width = self.roughness.nrows();
        let ones = Array1::<f64>::from_elem(width, 1.0);
        let roughness_of_one = ones.dot(&self.roughness.dot(&ones)) / width as f64;
        if null.ncols() == 0 || roughness_of_one > split.rank_tol {
            return Ok([Array2::zeros((width, 0)), null.clone()]);
        }
        let constant = null.t().dot(&ones);
        let constant = &constant / constant.dot(&constant).sqrt();
        let normal = null.t().dot(&self.gram.dot(null)).dot(&constant);
        let normal = &normal / normal.dot(&normal).sqrt();
        // The trends are the modes of `I − n nᵀ` with eigenvalue one.
        let mut projector = Array2::<f64>::eye(null.ncols());
        projector -= &normal.view().insert_axis(Axis(1)).dot(&normal.view().insert_axis(Axis(0)));
        let (values, vectors) = projector.eigh(Side::Lower).map_err(BasisError::LinalgError)?;
        let mut order: Vec<usize> = (0..values.len()).collect();
        order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
        let trends = vectors.select(Axis(1), &order[..null.ncols() - 1]);
        Ok([null.dot(&constant).insert_axis(Axis(1)), null.dot(&trends)])
    }
}

/// The functions of a margin, split by what its roughness leaves free.
///
/// With `P` the `G`-orthogonal projection onto the free functions, `∫ f²` is the mass of `P f`
/// and that of `f − P f`. Both are averages over the margin's domain, that is, divided by its
/// measure. Otherwise the unit of this variable would enter the smoothing of the others (#2315).
struct MarginSplit {
    /// `U₀`, orthonormal coefficients of the free functions.
    null_basis: Array2<f64>,
    /// An eigenvalue of the roughness up to here counts as zero.
    rank_tol: f64,
    /// The number of directions that are not free.
    rank: usize,
    null_mass: ConstructiveQuadratic,
    other_mass: ConstructiveQuadratic,
    /// `1ᵀ G 1 = ∫ (Σ bᵢ)²`, the length of the domain where the functions sum to one.
    measure: f64,
}

/// Eigenvalues and eigenvectors of a matrix that has to be positive definite.
fn positive_modes(
    matrix: &Array2<f64>,
    what: &str,
) -> Result<(Array1<f64>, Array2<f64>), BasisError> {
    let (values, vectors) = matrix.eigh(Side::Lower).map_err(BasisError::LinalgError)?;
    if let Some(smallest) = values.iter().copied().find(|value| !(*value > 0.0)) {
        crate::bail_invalid_basis!("{what}: not positive definite, it has the mode {smallest:.3e}");
    }
    Ok((values, vectors))
}

/// `X M⁻¹ Xᵀ / measure`, from its factor and so positive semidefinite by construction.
fn mass(
    x: &Array2<f64>,
    metric: &Array2<f64>,
    measure: f64,
    what: &str,
) -> Result<ConstructiveQuadratic, BasisError> {
    let (values, vectors) = positive_modes(metric, what)?;
    let mut factor = x.dot(&vectors);
    for (mut column, value) in factor.columns_mut().into_iter().zip(&values) {
        let scale = (value * measure).sqrt().recip();
        column.mapv_inplace(|entry| entry * scale);
    }
    ConstructiveQuadratic::from_energy_factor(factor.reversed_axes(), what)
}

/// `Xᵀ1`.
fn column_sums(design: &DesignMatrix) -> Array1<f64> {
    design.transpose_vector_multiply(&Array1::ones(design.nrows()))
}

/// Whether margin `dim` belongs to a set of margins.
fn holds(set: usize, dim: usize) -> bool {
    (set >> dim) & 1 == 1
}

/// `S₀ ⊗ S₁ ⊗ …`, one factor for each margin.
fn product<'a>(
    mut factors: impl Iterator<Item = &'a ConstructiveQuadratic>,
) -> ConstructiveQuadratic {
    let first = factors.next().expect("a product smooth has margins").clone();
    factors.fold(first, |product, factor| product.kronecker(factor))
}

/// The columns of the product: in every row the Kronecker product of the margins' rows.
fn product_design(margins: &[TensorMargin]) -> Result<DesignMatrix, BasisError> {
    let sparse: Option<Vec<&SparseColMat<usize, f64>>> =
        margins.iter().map(|margin| margin.design.as_sparse().map(|sparse| &**sparse)).collect();
    if let Some(sparse) = sparse {
        return Ok(DesignMatrix::Sparse(SparseDesignMatrix::new(sparse_product(&sparse)?)));
    }
    tensor_product_design(margins.iter().map(|margin| margin.design.clone()).collect())
        .map_err(|error| BasisError::InvalidInput(format!("tensor product design: {error}")))
}

fn sparse_product(
    margins: &[&SparseColMat<usize, f64>],
) -> Result<SparseColMat<usize, f64>, BasisError> {
    const CHUNK: usize = 1024;
    let rows = margins[0].nrows();
    let width = margins
        .iter()
        .try_fold(1usize, |width, margin| width.checked_mul(margin.ncols()))
        .ok_or_else(|| BasisError::DimensionMismatch("tensor basis too large".to_string()))?;
    let by_row: Vec<SparseRowMat<usize, f64>> = margins
        .iter()
        .map(|margin| margin.as_ref().to_row_major())
        .collect::<Result<_, _>>()
        .map_err(|error| {
            BasisError::SparseCreation(format!("a tensor margin by rows: {error:?}"))
        })?;
    let views: Vec<(usize, &[usize], &[usize], &[f64])> = margins
        .iter()
        .zip(&by_row)
        .map(|(margin, by_row)| {
            let symbolic = by_row.symbolic();
            (margin.ncols(), symbolic.row_ptr(), symbolic.col_idx(), by_row.val())
        })
        .collect();
    let chunks: Vec<Vec<Triplet<usize, usize, f64>>> = (0..rows.div_ceil(CHUNK))
        .into_par_iter()
        .map(|chunk| {
            let mut triplets = Vec::new();
            let mut entries = Vec::<(usize, f64)>::with_capacity(64);
            let mut next = Vec::<(usize, f64)>::with_capacity(64);
            for row in chunk * CHUNK..((chunk + 1) * CHUNK).min(rows) {
                entries.clear();
                entries.push((0, 1.0));
                for &(width, starts, columns, values) in &views {
                    next.clear();
                    for &(column, value) in &entries {
                        for at in starts[row]..starts[row + 1] {
                            next.push((column * width + columns[at], value * values[at]));
                        }
                    }
                    std::mem::swap(&mut entries, &mut next);
                }
                triplets.extend(
                    entries.iter().map(|&(column, value)| Triplet::new(row, column, value)),
                );
            }
            triplets
        })
        .collect();
    let mut triplets = Vec::with_capacity(chunks.iter().map(Vec::len).sum());
    for chunk in chunks {
        triplets.extend(chunk);
    }
    SparseColMat::try_new_from_triplets(rows, width, &triplets).map_err(|error| {
        BasisError::SparseCreation(format!("sparse tensor product design: {error:?}"))
    })
}

/// The chart `Z` whose columns are the coefficients a fit may choose.
fn identifiability_chart(
    identifiability: &TensorBSplineIdentifiability,
    margins: &[TensorMargin],
    design: &DesignMatrix,
) -> Result<Option<Array2<f64>>, BasisError> {
    Ok(match identifiability {
        TensorBSplineIdentifiability::None => None,
        TensorBSplineIdentifiability::SumToZero => {
            if design.ncols() < 2 {
                crate::bail_invalid_basis!(
                    "TensorBSpline requires at least 2 basis coefficients to enforce sum-to-zero \
                     identifiability"
                );
            }
            Some(sum_to_zero_transform(&column_sums(design))?)
        }
        // `ti()` leaves the main effects out. `Z = Z₀ ⊗ Z₁ ⊗ …` with each `Zⱼ` centring its own
        // margin gives `B Z = (B₀ Z₀) ⊗ (B₁ Z₁) ⊗ …`, a product of margins without a constant.
        TensorBSplineIdentifiability::MarginalSumToZero => {
            if margins.len() < 2 {
                crate::bail_invalid_basis!(
                    "tensor interaction (ti) identifiability requires at least 2 margins"
                );
            }
            let mut chart = Array2::<f64>::eye(1);
            for (dim, margin) in margins.iter().enumerate() {
                if margin.design.ncols() < 2 {
                    crate::bail_invalid_basis!(
                        "tensor interaction (ti) margin {dim} has fewer than 2 basis functions; \
                         cannot remove its marginal main effect"
                    );
                }
                let centred = sum_to_zero_transform(&column_sums(&margin.design))?;
                chart = kronecker_product(&chart, &centred);
            }
            Some(chart)
        }
        TensorBSplineIdentifiability::FrozenTransform { transform } => {
            if transform.nrows() != design.ncols() {
                crate::bail_dim_basis!(
                    "frozen tensor identifiability transform mismatch: design has {} columns but \
                     transform has {} rows",
                    design.ncols(),
                    transform.nrows()
                );
            }
            Some(transform.clone())
        }
    })
}

/// The roughness of a `te()` or `ti()`, in the raw columns.
///
/// Along margin `d` it is `∫ (∂ᵐ_d f)²`, averaged over the other margins. Each of those splits
/// its functions into the free ones and the rest, and `P` acts on its own variable alone, so the
/// integral is a sum over the sets `A` of other margins,
///
/// `∫ (∂ᵐ_d f)² = Σ_A ∫ (∂ᵐ_d Π_{j∈A} (I − Pⱼ) Π_{j∉A} Pⱼ f)²`,
///
/// and each part gets a smoothing parameter of its own (#3951). For `te(x, z)` the two parts
/// along `x` are the bends of the main effect with its trend in `z`, and those of the
/// interaction. One parameter for both would smooth the main effect as hard as the interaction,
/// and an additive truth would pay for an interaction it doesn't have. The parts add up to the
/// whole, so they leave the same functions free, and equal parameters give the undivided penalty.
/// A part without functions is a zero matrix and is dropped with the others.
fn penalties_along_margins(
    margins: &[TensorMargin],
    splits: &[MarginSplit],
) -> Vec<PenaltyCandidate> {
    let count = margins.len();
    let mut penalties = Vec::new();
    for (dim, margin) in margins.iter().enumerate() {
        let others = (0..count).filter(|&j| j != dim);
        let scale = others.fold(margin.roughness_scale, |scale, j| scale * splits[j].measure);
        for set in (0..1usize << count).filter(|&set| !holds(set, dim)) {
            penalties.push(PenaltyCandidate {
                matrix: product((0..count).map(|j| {
                    if j == dim {
                        &margin.roughness
                    } else if holds(set, j) {
                        &splits[j].other_mass
                    } else {
                        &splits[j].null_mass
                    }
                })),
                source: PenaltySource::TensorMarginal {
                    dim,
                    range_margins: (0..count).filter(|&j| holds(set, j)).collect(),
                },
                normalization_scale: scale,
            });
        }
    }
    penalties
}

/// The roughness of a `t2()`, in the raw columns: one penalty for every set of margins but the
/// empty one. It takes the roughness of the margins in the set and the mass of the free functions
/// of the others.
fn penalties_of_blocks(
    margins: &[TensorMargin],
    splits: &[MarginSplit],
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    if let Some(dim) = splits.iter().position(|split| split.rank == 0) {
        crate::bail_invalid_basis!(
            "t2 separable tensor penalty margin {dim} has rank-zero penalty; \
             cannot split penalized and null subspaces"
        );
    }
    let count = margins.len();
    let penalty = |set: usize| PenaltyCandidate {
        matrix: product((0..count).map(|j| {
            if holds(set, j) { &margins[j].roughness } else { &splits[j].null_mass }
        })),
        source: PenaltySource::TensorSeparable {
            penalized_margins: (0..count).filter(|&j| holds(set, j)).collect(),
        },
        normalization_scale: (0..count).fold(1.0, |scale, j| {
            scale * if holds(set, j) { margins[j].roughness_scale } else { splits[j].measure }
        }),
    };
    Ok((1..1usize << count).map(penalty).collect())
}

/// Every penalty of the product, in the chart of the fit.
fn penalties(
    spec: &TensorBSplineSpec,
    margins: &[TensorMargin],
    chart: Option<&Array2<f64>>,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    let splits = margins.iter().map(TensorMargin::split).collect::<Result<Vec<_>, _>>()?;
    let mut penalties = match spec.penalty_decomposition {
        TensorBSplinePenaltyDecomposition::MarginalKroneckerSum => {
            penalties_along_margins(margins, &splits)
        }
        TensorBSplinePenaltyDecomposition::Separable => penalties_of_blocks(margins, &splits)?,
    };
    if let Some(chart) = chart {
        // The chart doesn't keep norms, so each penalty gets its unit again in the chart. With
        // the unit of the raw columns the parts would weigh differently for the optimizer.
        let gauge = gam_problem::Gauge::from_block_transforms(&[chart.clone()]);
        for penalty in &mut penalties {
            let (matrix, scale) = penalty
                .matrix
                .restricted(&gauge, "tensor identifiability restriction")?
                .normalized();
            penalty.matrix = matrix;
            penalty.normalization_scale *= scale;
        }
    }
    if spec.double_penalty {
        for ridge in ridges_of_free_blocks(margins, &splits, chart)? {
            let (matrix, normalization_scale) = ridge.normalized();
            penalties.push(PenaltyCandidate {
                matrix,
                source: PenaltySource::TensorGlobalRidge,
                normalization_scale,
            });
        }
    }
    Ok(penalties)
}

fn numerical_rank(matrix: &Array2<f64>) -> Result<usize, BasisError> {
    if matrix.nrows() == 0 || matrix.ncols() == 0 {
        return Ok(0);
    }
    let (_, singular, _) = matrix.svd(false, false).map_err(BasisError::LinalgError)?;
    let largest = singular.iter().copied().fold(0.0_f64, f64::max);
    let tol = gam_linalg::roundoff::factor_singular_band(matrix.nrows(), matrix.ncols(), largest);
    Ok(singular.iter().filter(|&&sigma| sigma > tol).count())
}

/// Orthonormal basis of `{γ : Zγ ∈ span(F)}` for an injective chart `Z` and an
/// orthonormal frame `F`.
///
/// `Z = UΣVᵀ` moves the question onto the orthonormal `U`, where the singular
/// values of `(I − FFᵀ)U` are sines of principal angles between two subspaces.
/// A direction the chart keeps inside `span(F)` has angle zero up to roundoff,
/// so a machine-precision rank cutoff decides it however the chart scales its
/// coordinates. `γ = VΣ⁻¹u` maps each such `u` back to the chart.
fn chart_preimage_of_span(
    chart: &Array2<f64>,
    frame: &Array2<f64>,
) -> Result<Array2<f64>, BasisError> {
    let width = chart.ncols();
    if frame.ncols() == 0 || width == 0 {
        return Ok(Array2::zeros((width, 0)));
    }
    let (left, singular, right_t) = chart.svd(true, true).map_err(BasisError::LinalgError)?;
    let (Some(left), Some(right_t)) = (left, right_t) else {
        crate::bail_invalid_basis!("tensor chart SVD returned no singular vectors");
    };
    if singular.len() < width || singular.iter().take(width).any(|&s| !(s > 0.0)) {
        crate::bail_invalid_basis!(
            "tensor identifiability chart is not injective ({width} columns)"
        );
    }
    let left = left.slice(s![.., ..width]).to_owned();
    let projected = &left - &frame.dot(&frame.t().dot(&left));
    // `rrqr_nullspace_basis(a)` spans `null(aᵀ)`.
    let (angle_null, _) =
        rrqr_nullspace_basis(&projected.t().to_owned()).map_err(BasisError::LinalgError)?;
    if angle_null.ncols() == 0 {
        return Ok(Array2::zeros((width, 0)));
    }
    let scaled = Array2::from_shape_fn(angle_null.dim(), |(row, col)| {
        angle_null[[row, col]] / singular[row]
    });
    let preimage = right_t.slice(s![..width, ..]).t().dot(&scaled);
    let (basis, _, _) = preimage.svd(true, false).map_err(BasisError::LinalgError)?;
    let Some(basis) = basis else {
        crate::bail_invalid_basis!("tensor chart null SVD returned no singular vectors");
    };
    Ok(basis.slice(s![.., ..preimage.ncols()]).to_owned())
}

/// The products of the trends of the margins in a set and the constants of the others.
struct Block {
    set: usize,
    frame: Array2<f64>,
    /// `(⊗ Gⱼ) frame`.
    image: Array2<f64>,
}

/// The ridges on what the roughness leaves free: one for each block of functions the chart keeps.
///
/// The free functions of the product are the products of the margins' free functions. In each
/// margin the constant and the trends are orthogonal, so these fall into orthogonal blocks: the
/// constant, one block of trends for each margin, and every interaction of trends.
///
/// One ridge for all of them would shrink a trend that the data support together with trends that
/// aren't there: in the Poisson `te` of #1561 a fifth of the trend in `x` was left. With one for
/// each block, `te(x, z)` shrinks its trends as `s(x) + s(z) + ti(x, z)` does. The ridges add up
/// to the single one, so equal parameters give that, and infinite ones the zero function.
///
/// The chart takes blocks away: centring the product removes the constant, and centring each
/// margin (`ti`) every block with a constant in it. So the blocks are taken from the highest
/// interaction down, as long as they are independent on what the chart leaves free. That finds
/// both cases, and a frozen chart need not say where it came from.
fn ridges_of_free_blocks(
    margins: &[TensorMargin],
    splits: &[MarginSplit],
    chart: Option<&Array2<f64>>,
) -> Result<Vec<ConstructiveQuadratic>, BasisError> {
    // What is free in the chart is what it maps into the products of the margins' free functions.
    // The spectrum of a penalty in the chart doesn't tell: a chart that isn't orthonormal spreads
    // the eigenvalues until a cutoff takes penalized directions for free ones.
    let joint_null = splits
        .iter()
        .fold(Array2::<f64>::eye(1), |joint, split| kronecker_product(&joint, &split.null_basis));
    let width = joint_null.nrows();
    let chart_null = match chart {
        Some(chart) => chart_preimage_of_span(chart, &joint_null)?,
        None => joint_null,
    };
    if chart_null.ncols() == 0 {
        return Ok(Vec::new());
    }

    let frames = margins
        .iter()
        .zip(splits)
        .map(|(margin, split)| margin.free_frames(split))
        .collect::<Result<Vec<_>, _>>()?;
    let mut blocks = Vec::<Block>::new();
    for set in 0..1usize << margins.len() {
        let mut frame = Array2::<f64>::eye(1);
        let mut image = Array2::<f64>::eye(1);
        for (dim, (frames, margin)) in frames.iter().zip(margins).enumerate() {
            let factor = &frames[usize::from(holds(set, dim))];
            frame = kronecker_product(&frame, factor);
            image = kronecker_product(&image, &margin.gram.dot(factor));
        }
        if frame.ncols() > 0 {
            blocks.push(Block { set, frame, image });
        }
    }

    // The dual frame `W` with `W F = I`. It is zero on every penalized direction.
    let free_functions: usize = blocks.iter().map(|block| block.frame.ncols()).sum();
    let mut all = Array2::<f64>::zeros((width, free_functions));
    let mut offset = 0;
    for Block { frame, .. } in &blocks {
        all.slice_mut(s![.., offset..offset + frame.ncols()]).assign(frame);
        offset += frame.ncols();
    }
    let (values, vectors) =
        positive_modes(&all.t().dot(&all), "Gram of a tensor's free functions")?;
    let dual = vectors
        .dot(&Array2::from_diag(&values.mapv(f64::recip)))
        .dot(&vectors.t())
        .dot(&all.t());

    // The factor `M^{1/2} W` of each ridge in the chart, with `M` the Gram of the block.
    let mut offset = 0;
    let mut factors = Vec::<(usize, Array2<f64>)>::with_capacity(blocks.len());
    for Block { set, frame, image } in &blocks {
        let own = dual.slice(s![offset..offset + frame.ncols(), ..]).to_owned();
        offset += frame.ncols();
        let metric = frame.t().dot(image);
        let metric = (&metric + &metric.t()) * 0.5;
        let (values, vectors) = metric.eigh(Side::Lower).map_err(BasisError::LinalgError)?;
        let root = Array2::from_diag(&values.mapv(|value| value.max(0.0).sqrt())).dot(&vectors.t());
        let factor = root.dot(&own);
        let factor = match chart {
            Some(chart) => fast_ab(&factor, chart),
            None => factor,
        };
        factors.push((*set, factor));
    }

    let mut by_order: Vec<usize> = (0..factors.len()).collect();
    by_order.sort_by_key(|&at| (std::cmp::Reverse(factors[at].0.count_ones()), factors[at].0));
    let free = chart_null.ncols();
    let mut kept = Vec::<usize>::new();
    let mut coordinates = Array2::<f64>::zeros((0, free));
    for at in by_order {
        if coordinates.nrows() == free {
            break;
        }
        let own = fast_ab(&factors[at].1, &chart_null);
        let joined = ndarray::concatenate(Axis(0), &[coordinates.view(), own.view()])
            .map_err(|error| BasisError::InvalidInput(format!("tensor null blocks: {error}")))?;
        if numerical_rank(&joined)? == joined.nrows() {
            kept.push(at);
            coordinates = joined;
        }
    }
    if coordinates.nrows() != free {
        crate::bail_invalid_basis!(
            "tensor null blocks span {} of the chart's {free} null directions",
            coordinates.nrows()
        );
    }
    kept.sort_by_key(|&at| factors[at].0);
    kept.into_iter()
        .map(|at| {
            constructive_ridge_from_null_metric_factor(
                &chart_null,
                &factors[at].1,
                "tensor null-function block ridge",
            )
        })
        .collect()
}

/// Build a product smooth. Its penalties are left out unless `realize_penalties` is set: the
/// design and the metadata never read them, and they are most of the work when a fitted smooth
/// is evaluated on new rows.
pub(super) fn build_tensor_bspline_basis(
    data: ArrayView2<'_, f64>,
    feature_cols: &[usize],
    spec: &TensorBSplineSpec,
    realize_penalties: bool,
) -> Result<BasisBuildResult, BasisError> {
    let count = feature_cols.len();
    if count == 0 {
        crate::bail_invalid_basis!("TensorBSpline requires at least one feature column");
    }
    if count != spec.marginalspecs.len() {
        crate::bail_dim_basis!(
            "TensorBSpline feature/spec mismatch: feature_cols={count}, marginalspecs={}",
            spec.marginalspecs.len()
        );
    }
    if !spec.periods.is_empty() && spec.periods.len() != count {
        crate::bail_dim_basis!(
            "TensorBSpline periods length {} does not match feature count {count}",
            spec.periods.len()
        );
    }
    let anchored = |margin: &BSplineBasisSpec| margin.boundary_conditions.has_nonzero_anchor();
    if let Some(margin) = spec.marginalspecs.iter().position(anchored) {
        crate::bail_invalid_basis!(
            "TensorBSpline margin {margin} has a non-zero endpoint anchor. An inhomogeneous \
             marginal constraint cannot be represented by the tensor's homogeneous coefficient \
             chart plus one scalar row offset; use a separate anchored 1-D smooth or an explicit \
             model offset"
        );
    }
    if let Some(column) = feature_cols.iter().find(|&&column| column >= data.ncols()) {
        crate::bail_dim_basis!(
            "tensor feature column {column} is out of bounds for data with {} columns",
            data.ncols()
        );
    }

    let margins = feature_cols
        .iter()
        .zip(&spec.marginalspecs)
        .enumerate()
        .map(|(dim, (&column, margin))| {
            let declared_period = spec.periods.get(dim).copied().flatten();
            TensorMargin::build(dim, data.column(column), margin, declared_period)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let design = product_design(&margins)?;
    let chart = identifiability_chart(&spec.identifiability, &margins, &design)?;
    let candidates = if realize_penalties {
        penalties(spec, &margins, chart.as_ref())?
    } else {
        Vec::new()
    };
    let filtered = filter_penalty_candidates(candidates)?;
    Ok(BasisBuildResult {
        design: match &chart {
            Some(chart) => charted_design(design, chart)?,
            None => design,
        },
        affine_offset: None,
        active_penalties: filtered.active,
        dropped_penalties: filtered.dropped,
        metadata: BasisMetadata::TensorBSpline {
            feature_cols: feature_cols.to_vec(),
            degrees: margins.iter().map(|margin| margin.degree).collect(),
            periods: margins.iter().map(|margin| margin.period).collect(),
            is_cr: margins.iter().map(|margin| margin.is_cr).collect(),
            knots: margins.into_iter().map(|margin| margin.knots).collect(),
            identifiability_transform: chart,
        },
    })
}
