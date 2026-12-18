//! A thin plate or a Duchon spline read from its kernel, for the score of its size.
//!
//! Such a smooth is `Σ bⱼ K(x, cⱼ) + Σ aᵢ Pᵢ(x)`, with kernel coefficients `b` that are orthogonal
//! to the free polynomials `P` at the centers, and its penalty is `bᵀ K(c, c) b`. The columns of a
//! fit are turned until that penalty is diagonal, which multiplies all rows by several `k × k`
//! matrices. A score ([`super::size_score`]) is the same in all coefficients and needs none of it.
//!
//! So here as many centers as there are polynomials carry the side conditions for all others. With
//! `Lᵢ` the polynomial that is one at the `i`-th of these and zero at the rest of them,
//!
//! `R(x, c) = K(x, c) − Σᵢ Lᵢ(c) K(x, cᵢ) − Σᵢ Lᵢ(x) (K(cᵢ, c) − Σₗ Lₗ(c) K(cᵢ, cₗ))`
//!
//! is a function of the smooth for each other center `c`. These functions and `P` span it, and the
//! penalty of `R(·, c)` with `R(·, c′)` is `R(c, c′) = L Lᵀ`.
//!
//! Neighboring centers give nearly the same function, and a Gram matrix of these columns would lose
//! what tells them apart. The rows of `Q = R L⁻ᵀ` keep it, and the penalty of `Q` is the identity.
//! One Gram matrix of `[P | Q]` says all that a score has to know of the rows, a block of rows at a
//! time, and the columns are never held.

use super::{
    SmoothBasisSpec, SmoothTermSpec, select_columns, standardize_euclidean_frame,
    standardized_length,
};
use crate::basis::{
    BasisError, BasisWorkspace, DuchonKernel, DuchonOperatorPenaltySpec, OneDimensionalBoundary,
    SpatialIdentifiability, ThinPlateKernel, ThinPlateOrder, center_strategy_spectral_basis,
    centered_aniso_contrasts, from_mean_of, select_centers_by_strategy, thin_plate_side_conditions,
};
use faer::Side;
use gam_linalg::faer_ndarray::{
    FaerArrayView, FaerCholesky, col_piv_qr_solve_lstsq, fast_ab, fast_atv, fast_xt_diag_x,
    rrqr_with_permutation, with_nested_parallel,
};
use gam_linalg::matrix::symmetrize;
use gam_linalg::pairwise_reduce::par_deterministic_try_block_fold_by_work;
use gam_linalg::triangular::forward_substitution_lower_matrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, concatenate, s};
use std::ops::Range;

enum Kernel {
    ThinPlate { radial: ThinPlateKernel, order: ThinPlateOrder, length_scale: f64 },
    Duchon(DuchonKernel),
}

impl Kernel {
    fn value(&self, x: ArrayView1<'_, f64>, center: ArrayView1<'_, f64>) -> Result<f64, BasisError> {
        match self {
            Self::ThinPlate { radial, length_scale, .. } => {
                let steps = x.iter().zip(&center).map(|(x, center)| (x - center).powi(2));
                radial.eval(steps.sum::<f64>() / (length_scale * length_scale))
            }
            Self::Duchon(kernel) => kernel.value(x, center),
        }
    }

    fn polynomials(&self, points: ArrayView2<'_, f64>) -> Array2<f64> {
        match self {
            Self::ThinPlate { order, .. } => order.polynomial_block(points),
            Self::Duchon(kernel) => kernel.polynomials(points),
        }
    }

    /// How many times the values of the kernel its penalty is. A Duchon spline scales its columns.
    fn penalty_scale(&self) -> f64 {
        match self {
            Self::ThinPlate { .. } => 1.0,
            Self::Duchon(kernel) => kernel.chart.scale,
        }
    }
}

/// A smooth in the columns `[P | Q]`.
pub(super) struct KernelSmooth {
    kernel: Kernel,
    points: Array2<f64>,
    /// The centers, those that carry the side conditions first.
    centers: Array2<f64>,
    /// How many polynomials are free.
    free: usize,
    /// `C` in `R = K₂ − [K₁ | P] C`, where `K₁` holds the first centers and `K₂` the others.
    carried: Array2<f64>,
    /// The Cholesky factor `L` of the penalty of `R`.
    bending: Array2<f64>,
}

impl KernelSmooth {
    /// The smooth of `term` beside a constant. `None` for one that is more than its kernel: closed,
    /// with a length scale, with several penalties or in the frame of a fit, and
    /// for centers too close to each other for the penalty to tell them apart.
    pub(super) fn of(
        data: ArrayView2<'_, f64>,
        term: &SmoothTermSpec,
    ) -> Result<Option<Self>, BasisError> {
        let framed = |identifiability: &SpatialIdentifiability| {
            matches!(identifiability, SpatialIdentifiability::FrozenTransform { .. })
        };
        let closed = |periods: &Option<Vec<Option<f64>>>| periods.iter().flatten().any(Option::is_some);
        let (kernel, points, centers) = match &term.basis {
            SmoothBasisSpec::ThinPlate { feature_cols, spec, input_scale }
                if !closed(&spec.periodic)
                    && !framed(&spec.identifiability)
                    && spec.radial_reparam.is_none() =>
            {
                let mut strategy = spec.center_strategy.clone();
                let columns = select_columns(data, feature_cols)?;
                let (x, scale) = standardize_euclidean_frame(columns, *input_scale, &mut strategy)?;
                let centers = select_centers_by_strategy(x.view(), &strategy)?;
                let mut workspace = BasisWorkspace::default();
                let (order, _) = thin_plate_side_conditions(centers.view(), &mut workspace.cache)?;
                let kernel = Kernel::ThinPlate {
                    radial: order.kernel(),
                    order,
                    length_scale: standardized_length(scale, spec.length_scale),
                };
                let points = from_mean_of(centers.view(), x.view());
                (kernel, points, from_mean_of(centers.view(), centers.view()))
            }
            SmoothBasisSpec::Duchon { feature_cols, spec, input_scale }
                if !closed(&spec.periodic)
                    && matches!(spec.boundary, OneDimensionalBoundary::Open)
                    && !framed(&spec.identifiability)
                    && spec.radial_reparam.is_none()
                    && spec.length_scale.is_none()
                    && spec.operator_penalties == DuchonOperatorPenaltySpec::Disabled
                    && center_strategy_spectral_basis(&spec.center_strategy).is_none() =>
            {
                let mut strategy = spec.center_strategy.clone();
                let columns = select_columns(data, feature_cols)?;
                let (x, _) = standardize_euclidean_frame(columns, *input_scale, &mut strategy)?;
                let centers = select_centers_by_strategy(x.view(), &strategy)?;
                let contrasts = centered_aniso_contrasts(spec.aniso_log_scales.as_deref());
                let kernel = DuchonKernel::new(
                    centers.view(),
                    None,
                    spec.power,
                    spec.nullspace_order,
                    contrasts.as_deref(),
                )?;
                (Kernel::Duchon(kernel), x, centers)
            }
            _ => return Ok(None),
        };
        Self::on_centers(kernel, points, centers)
    }

    fn on_centers(
        kernel: Kernel,
        points: Array2<f64>,
        centers: Array2<f64>,
    ) -> Result<Option<Self>, BasisError> {
        let polynomials = kernel.polynomials(centers.view());
        let free = polynomials.ncols();
        // The pivots are centers far apart, on which the polynomials differ most.
        let pivots = rrqr_with_permutation(&polynomials.t()).map_err(BasisError::LinalgError)?;
        if pivots.rank < free || free >= centers.nrows() {
            return Ok(None);
        }
        let mut order = pivots.column_permutation;
        order[free..].sort_unstable();
        let centers = centers.select(Axis(0), &order);
        let polynomials = polynomials.select(Axis(0), &order);
        let mut values = Array2::zeros((free, centers.nrows()));
        for ((row, column), value) in values.indexed_iter_mut() {
            *value = kernel.value(centers.row(row), centers.row(column))?;
        }
        let (carriers, others) = polynomials.view().split_at(Axis(0), free);
        // `L(c)` for every other center, and then the kernel's values that `P` takes out.
        let shares = solved(carriers.t(), others.t());
        let left = &values.slice(s![.., free..]) - &values.slice(s![.., ..free]).dot(&shares);
        let taken = solved(carriers, left.view());
        let carried = concatenate![Axis(0), shares, taken];
        let mut smooth =
            Self { kernel, points, centers, free, carried, bending: Array2::zeros((0, 0)) };
        let penalty = smooth.bare_columns(smooth.centers.slice(s![free.., ..]))?;
        let penalty = symmetrize(&penalty.slice(s![.., free..])) * smooth.kernel.penalty_scale();
        let Ok(factor) = penalty.cholesky(Side::Lower) else {
            return Ok(None);
        };
        smooth.bending = factor.lower_triangular();
        Ok(Some(smooth))
    }

    /// The number of columns, and of the first ones, which have no penalty. That of the others is
    /// the identity.
    pub(super) fn size(&self) -> (usize, usize) {
        (self.centers.nrows(), self.free)
    }

    /// `[P | Q]` at `points`.
    fn columns(&self, points: ArrayView2<'_, f64>) -> Result<Array2<f64>, BasisError> {
        let mut out = self.bare_columns(points)?;
        let mut bent = out.slice_mut(s![.., self.free..]);
        let turned = forward_substitution_lower_matrix(&self.bending, bent.t());
        bent.assign(&turned.t());
        Ok(out)
    }

    /// `[P | R]` at `points`.
    fn bare_columns(&self, points: ArrayView2<'_, f64>) -> Result<Array2<f64>, BasisError> {
        let polynomials = self.kernel.polynomials(points);
        let mut out = Array2::zeros((points.nrows(), self.centers.nrows()));
        let mut low = Array2::zeros((points.nrows(), 2 * self.free));
        out.slice_mut(s![.., ..self.free]).assign(&polynomials);
        low.slice_mut(s![.., self.free..]).assign(&polynomials);
        for ((point, mut out), mut low) in
            points.rows().into_iter().zip(out.rows_mut()).zip(low.rows_mut())
        {
            for (at, center) in self.centers.rows().into_iter().enumerate() {
                let value = self.kernel.value(point, center)?;
                if at < self.free {
                    low[at] = value;
                } else {
                    out[at] = value;
                }
            }
        }
        let mut bent = out.slice_mut(s![.., self.free..]);
        bent -= &fast_ab(&low, &self.carried);
        Ok(out)
    }

    /// The Gram matrix of the columns under `weights`, and their products with `weighted`, the
    /// response times its weight.
    pub(super) fn sums(
        &self,
        weights: ArrayView1<'_, f64>,
        weighted: ArrayView1<'_, f64>,
    ) -> Result<(Array2<f64>, Array1<f64>), BasisError> {
        /// The rows of a block, whose columns stay in the cache. Its product takes far longer than
        /// adding its Gram matrix to the others.
        const ROWS: usize = 1024;
        let count = self.points.nrows();
        let block = |blocks: Range<usize>| -> Result<(Array2<f64>, Array1<f64>), BasisError> {
            let rows = blocks.start * ROWS..(blocks.end * ROWS).min(count);
            with_nested_parallel(|| {
                let columns = self.columns(self.points.slice(s![rows.clone(), ..]))?;
                let gram = fast_xt_diag_x(&columns, &weights.slice(s![rows.clone()]));
                Ok((gram, fast_atv(&columns, &weighted.slice(s![rows]))))
            })
        };
        let add = |(mut gram, mut moments): (Array2<f64>, Array1<f64>), (more, others)| {
            gram += &more;
            moments += &others;
            Ok((gram, moments))
        };
        let blocks = count.div_ceil(ROWS);
        let sums = par_deterministic_try_block_fold_by_work(blocks, ROWS, block, add)?;
        sums.ok_or_else(|| BasisError::InvalidInput("a smooth needs at least one row".to_string()))
    }
}

/// `X` with `A X = B` for a square `A` of full rank.
fn solved(a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>) -> Array2<f64> {
    let x = col_piv_qr_solve_lstsq(FaerArrayView::new(&a).as_ref(), FaerArrayView::new(&b).as_ref());
    Array2::from_shape_fn(b.dim(), |(row, column)| x[(row, column)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::{
        CenterStrategy, DuchonBasisSpec, ThinPlateBasisSpec, duchon_cubic_default,
    };
    use crate::smooth::{
        LoneSmooth, ModelLevel, Scale, ShapeConstraint, TermCollectionSpec, WorkingData,
        score_alone, smooth_score,
    };

    fn thin_plate(dimension: usize, num_centers: usize) -> SmoothBasisSpec {
        SmoothBasisSpec::ThinPlate {
            feature_cols: (0..dimension).collect(),
            spec: ThinPlateBasisSpec {
                center_strategy: CenterStrategy::FarthestPoint { num_centers },
                periodic: None,
                length_scale: 0.7,
                double_penalty: false,
                identifiability: SpatialIdentifiability::OrthogonalToParametric,
                radial_reparam: None,
            },
            input_scale: None,
        }
    }

    fn duchon(dimension: usize, num_centers: usize) -> SmoothBasisSpec {
        let (nullspace_order, power) = duchon_cubic_default(dimension);
        SmoothBasisSpec::Duchon {
            feature_cols: (0..dimension).collect(),
            spec: DuchonBasisSpec {
                center_strategy: CenterStrategy::FarthestPoint { num_centers },
                periodic: None,
                length_scale: None,
                power,
                nullspace_order,
                identifiability: SpatialIdentifiability::OrthogonalToParametric,
                aniso_log_scales: None,
                operator_penalties: DuchonOperatorPenaltySpec::all_disabled(),
                boundary: OneDimensionalBoundary::Open,
                radial_reparam: None,
            },
            input_scale: None,
        }
    }

    /// The columns of a fit and the kernel describe one smooth. With 300 centers on a line the
    /// functions of neighbors are the hardest to tell apart.
    #[test]
    fn a_kernel_has_the_score_of_the_columns_built_from_it() {
        let part = |row: usize, step: f64| (row as f64 * step).fract();
        let values = Array2::from_shape_fn((1500, 3), |(row, axis)| {
            part(row + 1, [0.618_034, 0.414_214, 0.732_051][axis]).powi(axis as i32 + 1) * 3.0
        });
        let response = Array1::from_shape_fn(1500, |row| {
            let x = values.row(row);
            (4.0 * x[0]).sin() * (2.0 * x[1]).cos() + x[2] + 0.6 * (part(row, 0.324_718) - 0.5)
        });
        let weights = Array1::from_shape_fn(1500, |row| [1.0, 0.5, 2.0, 0.0][row % 4]);
        let working = WorkingData {
            response: response.view(),
            weights: weights.view(),
            scale: Scale::PROFILED,
            copies: None,
        };
        let smooths: [(&str, fn(usize, usize) -> SmoothBasisSpec); 2] =
            [("thin plate", thin_plate), ("duchon", duchon)];
        let mut apart = Vec::new();
        for (name, basis) in smooths {
            for (dimension, centers) in [(1, 40), (1, 300), (2, 40), (2, 300), (3, 40), (3, 300)] {
                let term = SmoothTermSpec {
                    name: name.to_string(),
                    basis: basis(dimension, centers),
                    shape: ShapeConstraint::None.into(),
                    frozen_parametric_residualization: None,
                };
                let kernel = KernelSmooth::of(values.view(), &term).expect("a valid smooth");
                let model = TermCollectionSpec {
                    linear_terms: Vec::new(),
                    random_effect_terms: Vec::new(),
                    smooth_terms: vec![term],
                    level: ModelLevel::default(),
                };
                let built = LoneSmooth::build(values.view(), &model).expect("a valid smooth");
                let columns = smooth_score(&built, &working).expect("finite rows");
                let own = score_alone(values.view(), &model, &working).expect("finite rows");
                let same = matches!((&own, &columns), (Some(own), Some(columns)) if {
                    let near = 1e-6 + 4.0 * own.resolution.max(columns.resolution);
                    (own.value - columns.value).abs() < near
                        && (own.edf - columns.edf).abs() < 1e-3
                        && (own.log_strength - columns.log_strength).abs() < 1e-3
                });
                if kernel.is_none() || !same {
                    let read = if kernel.is_some() { "read" } else { "not read" };
                    apart.push(format!(
                        "{name} of {dimension} with {centers} centers, {read} from its kernel: \
                         {own:?} against {columns:?}"
                    ));
                }
            }
        }
        assert!(apart.is_empty(), "{}", apart.join("\n"));
    }
}
