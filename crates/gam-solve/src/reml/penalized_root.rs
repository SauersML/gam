//! One orthogonal factorization of a penalized curvature, for the fit and for the criterion.
//!
//! The curvature is `H = BᵀB` with `B = [R; √λ₁·R₁; …; √λ_K·R_K]`, where `R` is the triangle of the
//! weighted rows and `R_k` the root of penalty `k`. With orthonormal columns in `Q`, `B = Q·Nᵀ`
//! gives
//!
//! - for a least-squares fit, which minimizes `‖B·β − b‖`, the coefficients, the deviance and the
//!   penalty from `Qᵀb`, without the rounding of `β`,
//! - `log|H|₊` from the pivots, and `H₊⁻¹ = W·Wᵀ` with `B·W = Q`,
//! - `λ_k·tr(H₊⁻¹S_k) = ‖Q_k‖²` from penalty `k`'s rows of `Q`, and the second derivatives from the
//!   products of those rows. Through `W` they would carry its error times `√λ_k`.
//!
//! The formed sum `XᵀWX + S_λ` gives none of this at a large strength: it is rounded at its largest
//! entry, which is above the curvature of the directions that only the data see.
//!
//! The observed curvature of a likelihood also has rows of negative weight, `H = BᵀB − CᵀC`. With
//! `C = VᵀNᵀ` and `1 − V·Vᵀ = L·Lᵀ` it is `NL·(NL)ᵀ`. So `NL` takes the place of `N` and `Q·L⁻ᵀ`
//! that of `Q`, and `C·W = VᵀL⁻ᵀ`. Without an `L` the curvature is not positive definite, and no
//! mode is there.

use super::laml_logdet::{rows_logdet_error, weighted_row_root};
use super::reml_outer_engine::{
    DenseSpectralOperator, HessianFactorization, HessianRoot, InverseRoot, InvertedSpan,
    PseudoLogdetMode, RootRange, SignedRows,
};
use crate::estimate::EstimationError;
use gam_linalg::faer_ndarray::{
    FaerCholesky, FaerQr, FaerSvd, RowRounding, fast_ab, fast_abt, fast_ata, fast_atb,
    inverse_of_upper, rows_over_upper, shortest_least_squares,
};
use gam_linalg::matrix::DesignMatrix;
use gam_math::roundoff::accumulation_growth;
use gam_runtime::resource::MemoryGovernor;
use gam_terms::construction::CanonicalPenalty;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, concatenate, s};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

fn length(line: ArrayView1<'_, f64>) -> f64 {
    line.dot(&line).sqrt()
}

fn row_lengths(rows: &Array2<f64>) -> Array1<f64> {
    rows.map_axis(Axis(1), length)
}

fn refused(reason: String) -> EstimationError {
    EstimationError::InvalidInput(format!("the penalized curvature at the mode {reason}"))
}

/// `√W·[X z] = Q·[R q; 0 ρ]` with orthonormal columns in `Q`: all that a penalized fit needs of the
/// rows, at their own rounding and not at that of `XᵀWX`.
#[derive(Debug)]
pub(crate) struct RowTriangle {
    /// `R`.
    root: Array2<f64>,
    /// The same for the rows of negative weight, each with the absolute value of its weight.
    against: Array2<f64>,
    /// `q`.
    response: Array1<f64>,
    /// `ρ²`, the weighted sum of squares that no coefficients reach.
    unreachable: f64,
    source_rows: usize,
}

impl RowTriangle {
    pub(crate) fn new(
        design: &DesignMatrix,
        weights: ArrayView1<'_, f64>,
        response: ArrayView1<'_, f64>,
    ) -> Result<Self, EstimationError> {
        let factor = weighted_row_root(design, weights, Some(response), MemoryGovernor::global())
            .map_err(EstimationError::InvalidInput)?;
        let p = design.ncols();
        let kept = factor.nrows().min(p);
        Ok(Self {
            root: factor.slice(s![..kept, ..p]).to_owned(),
            against: Array2::zeros((0, p)),
            response: factor.slice(s![..kept, p]).to_owned(),
            unreachable: factor.slice(s![kept.., p]).iter().map(|v| v * v).sum(),
            source_rows: design.nrows(),
        })
    }

    /// The triangle of `source_rows` rows that is there already.
    pub(crate) fn of_triangle(root: Array2<f64>, source_rows: usize) -> Self {
        Self {
            against: Array2::zeros((0, root.ncols())),
            response: Array1::zeros(root.nrows()),
            root,
            unreachable: 0.0,
            source_rows,
        }
    }

    /// The rows of `XᵀWX` alone, with weights of either sign.
    pub(crate) fn of_curvature(
        design: &DesignMatrix,
        weights: ArrayView1<'_, f64>,
    ) -> Result<Self, EstimationError> {
        if let Some(row) = weights.iter().position(|weight| !weight.is_finite()) {
            return Err(refused(format!("has the weight {} in row {row}", weights[row])));
        }
        let triangle = |sign: f64| {
            let held = weights.mapv(|weight| (sign * weight).max(0.0));
            weighted_row_root(design, held.view(), None, MemoryGovernor::global())
                .map_err(EstimationError::InvalidInput)
        };
        let root = triangle(1.0)?;
        let against = if weights.iter().any(|&weight| weight < 0.0) {
            triangle(-1.0)?
        } else {
            Array2::zeros((0, design.ncols()))
        };
        Ok(Self {
            response: Array1::zeros(root.nrows()),
            root,
            against,
            unreachable: 0.0,
            source_rows: design.nrows(),
        })
    }
}

/// The penalties of a fit in the original basis, each with its strength.
pub(crate) struct PenaltyComponents<'a> {
    pub(crate) canonical: &'a [CanonicalPenalty],
    /// The penalties the fit applies, where its reparameterization projects them.
    pub(crate) projected: Option<Arc<Vec<CanonicalPenalty>>>,
    pub(crate) lambdas: &'a [f64],
}

/// A penalized least-squares fit, read off `Q·Qᵀb`. Only `beta` carries the rounding of the
/// coefficients, which grows with the condition of `H`.
#[derive(Clone)]
pub(crate) struct PenalizedFit {
    /// In the original basis.
    pub(crate) beta: Array1<f64>,
    /// `‖√W·(z − Xβ)‖²`.
    pub(crate) weighted_rss: f64,
    /// `βᵀS_λβ`.
    pub(crate) penalty: f64,
    /// `XᵀW(Xβ − z)`.
    pub(crate) data_score: Array1<f64>,
    /// `XᵀWz`.
    pub(crate) response_score: Array1<f64>,
    /// `S_λβ`.
    pub(crate) penalty_score: Array1<f64>,
    pub(crate) edf: f64,
}

/// The rows of `H = BᵀB − CᵀC`.
#[derive(Clone)]
struct CurvatureRows {
    /// `B` and `C`.
    signed: SignedRows,
    /// How many rows of `B` are those of the triangle `R`. They come first.
    of_design: usize,
    /// The length of each column of the weighted design, that of its rows of negative weight added.
    column_norms: Array1<f64>,
    source_rows: usize,
    /// Each penalty's rows of `B` and its strength.
    penalties: Vec<Option<(Range<usize>, f64)>>,
}

impl CurvatureRows {
    fn new(rows: &RowTriangle, components: &PenaltyComponents<'_>) -> Self {
        let (of_design, p) = rows.root.dim();
        let applied = components.projected.as_deref().map_or(components.canonical, Vec::as_slice);
        let mut end = of_design;
        let penalties: Vec<_> = applied
            .iter()
            .zip(components.lambdas)
            .map(|(penalty, &lambda)| {
                let start = end;
                end += penalty.root.nrows();
                Some((start..end, lambda))
            })
            .collect();
        let mut with = Array2::<f64>::zeros((end, p));
        with.slice_mut(s![..of_design, ..]).assign(&rows.root);
        for (penalty, (own, lambda)) in applied.iter().zip(penalties.iter().flatten()) {
            with.slice_mut(s![own.clone(), penalty.col_range.clone()])
                .assign(&(&penalty.root * lambda.sqrt()));
        }
        Self {
            signed: SignedRows { with, against: rows.against.clone() },
            of_design,
            column_norms: rows.root.map_axis(Axis(0), length)
                + rows.against.map_axis(Axis(0), length),
            source_rows: rows.source_rows,
            penalties,
        }
    }

    /// What each column is measured by: what it has in the triangle, so that what is left of one the
    /// data don't see is no direction of its own. A column that the triangle doesn't touch is
    /// measured by the other rows.
    fn column_sizes(&self) -> Array1<f64> {
        let with = &self.signed.with;
        let of_design = with.slice(s![..self.of_design, ..]);
        Array1::from_shape_fn(with.ncols(), |column| {
            [length(of_design.column(column)), length(with.column(column)), 1.0]
                .into_iter()
                .find(|&own| own > 0.0)
                .unwrap_or(1.0)
        })
    }

    /// The length that each row of `B` is rounded at: one of the triangle in units of the columns'
    /// sizes, and any other as it is. Behind an outlier the data leave a column of a spline `1e-18`
    /// long. In its units a penalty's row is `1e18` long, and that is not what the rest of it carries.
    fn lengths(&self, size: &Array1<f64>) -> RowRounding {
        let with = &self.signed.with;
        let mut by_column = row_lengths(&(with / size));
        let mut by_row = row_lengths(with);
        by_column.slice_mut(s![self.of_design..]).fill(0.0);
        by_row.slice_mut(s![..self.of_design]).fill(0.0);
        RowRounding { by_column, by_row }
    }
}

/// `B = Q·Nᵀ`, the penalized root and its factors.
pub(crate) struct PenalizedRoot {
    rows: CurvatureRows,
    /// `B·W`, a row for each row of `B` and a column for each unit of its rank.
    range: Array2<f64>,
    /// `C·W`.
    against: Array2<f64>,
    /// The pivoted triangle of `H` with its columns divided by `size`, upper trapezoidal.
    factor: Array2<f64>,
    order: Vec<usize>,
    size: Array1<f64>,
    /// An orthonormal basis of the coefficients that neither the rows nor a penalty see.
    unseen: Array2<f64>,
    /// `N = V·L` with orthonormal `V` and upper triangular `L`, where `B` has not full rank.
    turned: Option<(Array2<f64>, Array2<f64>)>,
    logdet: f64,
    /// How far the rounding of `1 − V·Vᵀ` can move `log|H|₊`.
    middle_error: f64,
    /// Of a least-squares fit. Its objective is the quadratic that is integrated.
    deviance_rounding: Option<f64>,
    projected: Option<Arc<Vec<CanonicalPenalty>>>,
    inverse: OnceLock<InverseRoot>,
}

impl PenalizedRoot {
    pub(crate) fn new(
        rows: &RowTriangle,
        components: &PenaltyComponents<'_>,
    ) -> Result<(Self, PenalizedFit), EstimationError> {
        let stacked = CurvatureRows::new(rows, components);
        let seen = stacked.of_design;
        let mut target = Array1::<f64>::zeros(stacked.signed.with.nrows());
        target.slice_mut(s![..seen]).assign(&rows.response);
        let (mut root, solution) =
            Self::factored(stacked, &target, components.projected.clone())?;

        let fitted = root.range.dot(&root.range.t().dot(&target));
        let (of_rows, of_penalty) = fitted.view().split_at(Axis(0), seen);
        let miss = &of_rows - &rows.response;
        let penalized = root.rows.signed.with.slice(s![seen.., ..]);
        let solved = PenalizedFit {
            weighted_rss: rows.unreachable + miss.dot(&miss),
            penalty: of_penalty.dot(&of_penalty),
            data_score: rows.root.t().dot(&miss),
            response_score: rows.root.t().dot(&rows.response),
            penalty_score: penalized.t().dot(&of_penalty),
            edf: root.range.slice(s![..seen, ..]).iter().map(|v| v * v).sum(),
            beta: solution,
        };
        // Rounding `ΔB` moves the least sum of squares by `2·(Bβ − b)ᵀΔB·β` to first order. Each of
        // the `p` reflections rounds an entry of the design once, by either sign, and the row's
        // residual is taken to have nothing to do with it. The rows of `B` are rounded at their own
        // lengths. A bound that adds up the largest rounding of every step is a thousand times larger
        // and would hide what the search still has to gain.
        let of_design =
            (root.dim() as f64 / rows.source_rows.max(1) as f64 * solved.weighted_rss).sqrt();
        let left = &fitted - &target;
        let RowRounding { by_column, by_row } = root.rows.lengths(&root.size);
        let of_triangle = of_design.hypot(length((&left * &by_column).view()))
            * length((&solved.beta * &root.size).view());
        let of_penalties = length((&left * &by_row).view()) * length(solved.beta.view());
        root.deviance_rounding =
            Some(2.0 * gam_math::roundoff::UNIT_ROUNDOFF * of_triangle.hypot(of_penalties));
        Ok((root, solved))
    }

    /// The factorization of `XᵀWX + S_λ`, or an error where that is not positive definite on what the
    /// rows and the penalties see.
    pub(crate) fn of_curvature(
        rows: &RowTriangle,
        components: &PenaltyComponents<'_>,
    ) -> Result<Self, EstimationError> {
        Self::of_rows(CurvatureRows::new(rows, components), components.projected.clone())
    }

    /// The least `‖Bβ − b‖²` for the columns `b` of `responses` in the triangle's rows, added up with
    /// what no coefficients reach, and its rounding as [`Self::new`] takes it for one response. The
    /// rows have no negative weights.
    pub(crate) fn least_squares(
        &self,
        responses: ArrayView2<'_, f64>,
        unreachable: f64,
    ) -> (f64, f64) {
        let size = |matrix: &Array2<f64>| matrix.iter().map(|v| v * v).sum::<f64>().sqrt();
        let scaled = |matrix: &Array2<f64>, by: &Array1<f64>| {
            size(&(matrix * &by.view().insert_axis(Axis(1))))
        };
        let seen = self.rows.of_design;
        let mut target = Array2::zeros((self.range.nrows(), responses.ncols()));
        target.slice_mut(s![..seen, ..]).assign(&responses);
        let reached = fast_atb(&self.range, &target);
        let left = fast_ab(&self.range, &reached) - &target;
        let coefficients = fast_ab(&self.inverse().factor, &reached);

        let of_rows = left.slice(s![..seen, ..]).iter().map(|v| v * v).sum::<f64>() + unreachable;
        let of_design = (self.dim() as f64 / self.rows.source_rows.max(1) as f64 * of_rows).sqrt();
        let RowRounding { by_column, by_row } = self.rows.lengths(&self.size);
        let of_triangle =
            of_design.hypot(scaled(&left, &by_column)) * scaled(&coefficients, &self.size);
        let of_penalties = scaled(&left, &by_row) * size(&coefficients);
        let rounding =
            2.0 * gam_math::roundoff::UNIT_ROUNDOFF * of_triangle.hypot(of_penalties);
        (size(&left).powi(2) + unreachable, rounding)
    }

    fn of_rows(
        rows: CurvatureRows,
        projected: Option<Arc<Vec<CanonicalPenalty>>>,
    ) -> Result<Self, EstimationError> {
        let nothing = Array1::zeros(rows.signed.with.nrows());
        Self::factored(rows, &nothing, projected).map(|(root, _)| root)
    }

    /// The factorization, and the shortest `β` that minimizes `‖Bβ − target‖`.
    fn factored(
        rows: CurvatureRows,
        target: &Array1<f64>,
        projected: Option<Arc<Vec<CanonicalPenalty>>>,
    ) -> Result<(Self, Array1<f64>), EstimationError> {
        let with = &rows.signed.with;
        let size = rows.column_sizes();
        // `R` was rounded at the lengths of the design's columns, which are one in these units. Its
        // short rows carry that too, and it is no direction that the rows see.
        let mut rounded_at = rows.lengths(&size);
        rounded_at.by_column.slice_mut(s![..rows.of_design]).mapv_inplace(|own| own.max(1.0));
        let fit = shortest_least_squares(with, target, &size, &rounded_at)
            .map_err(EstimationError::LinearSystemSolveFailed)?;
        let growth = accumulation_growth(with.len().max(1));
        let mut root = Self {
            against: Array2::zeros((0, fit.factor.nrows())),
            range: fit.range,
            factor: fit.factor,
            order: fit.order,
            size,
            unseen: fit.unseen,
            turned: None,
            logdet: 0.0,
            middle_error: 0.0,
            deviance_rounding: None,
            projected,
            inverse: OnceLock::new(),
            rows,
        };
        if root.rows.signed.against.iter().any(|&value| value != 0.0) {
            root.take_away(growth, &rounded_at)?;
        }
        root.price()?;
        Ok((root, fit.solution))
    }

    /// Goes from `BᵀB` to `BᵀB − CᵀC`.
    ///
    /// `C = VᵀNᵀ` over the pivots, one after the other. A row of `C` of which only the rounding of all
    /// rows is left is used up, and has no share in the pivots that follow. One of these can be a
    /// direction that a weak penalty alone holds, and the rounding divided by it is a share of any size.
    /// What is left behind the last pivot is a direction that no row of `B` sees.
    ///
    /// A difference that is not positive belongs to these strengths, not to the data: a search refuses
    /// the trial point and takes a shorter step.
    fn take_away(&mut self, growth: f64, rounded_at: &RowRounding) -> Result<(), EstimationError> {
        let not_positive =
            || EstimationError::HessianNotPositiveDefinite { min_eigenvalue: f64::NAN };
        let rank = self.rank();
        let against = &self.rows.signed.against;
        let taken = Array2::from_shape_fn(against.dim(), |(row, pivot)| {
            let column = self.order[pivot];
            against[[row, column]] / self.size[column]
        });
        let whole = length(row_lengths(&taken).view());
        // Rounding moves `1 − V·Vᵀ` by the square of its share. Over the first pivots that is below the
        // last digit, whether a row is used up or not.
        let clear = (0..rank)
            .take_while(|&k| growth * whole <= f64::EPSILON.sqrt() * self.factor[[k, k]].abs())
            .count();
        let mut shares = Array2::<f64>::zeros((taken.nrows(), rank));
        if clear > 0 {
            shares.slice_mut(s![.., ..clear]).assign(&rows_over_upper(
                &taken.slice(s![.., ..clear]).to_owned(),
                &self.factor.slice(s![..clear, ..clear]).to_owned(),
            ));
        }
        let mut left = &taken.slice(s![.., clear..])
            - &shares.slice(s![.., ..clear]).dot(&self.factor.slice(s![..clear, clear..]));
        for (mut share, mut left) in shares.rows_mut().into_iter().zip(left.rows_mut()) {
            let mut made_of = self.range.dot(&share.view());
            for pivot in clear..=rank {
                let parts = made_of.mapv(f64::abs);
                let by_column = whole + parts.dot(&rounded_at.by_column);
                let by_row = parts.dot(&rounded_at.by_row);
                // In units of its rounding.
                let held = (pivot..self.order.len()).fold(0.0_f64, |held, at| {
                    let rounding = by_column + by_row / self.size[self.order[at]];
                    held.hypot(left[at - clear] / rounding)
                });
                if held <= growth {
                    break;
                }
                if pivot == rank {
                    // Only rows of negative weight see this direction.
                    return Err(not_positive());
                }
                let part = left[pivot - clear] / self.factor[[pivot, pivot]];
                share[pivot] = part;
                left.scaled_add(-part, &self.factor.slice(s![pivot, clear..]));
                made_of.scaled_add(part, &self.range.column(pivot));
            }
        }
        let mut middle = -fast_ata(&shares);
        middle.diag_mut().mapv_inplace(|value| value + 1.0);
        let lower = middle.cholesky(faer::Side::Lower).map_err(|_| not_positive())?;
        let upper = lower.lower_triangular().reversed_axes();
        let undo = inverse_of_upper(&upper);
        // An entry of `1 − V·Vᵀ` is a sum of products that are at most one, and so is one of `L·Lᵀ`.
        // To first order the rounding `Δ` moves the logarithm by `tr((L·Lᵀ)⁻¹Δ)`.
        let inverse_trace: f64 = undo.iter().map(|value| value * value).sum();
        self.middle_error = 2.0
            * accumulation_growth(taken.nrows() + rank + 2)
            * rank as f64
            * inverse_trace;
        if !(self.middle_error < 1.0) {
            return Err(not_positive());
        }
        self.factor = fast_ab(&upper, &self.factor);
        self.range = fast_ab(&self.range, &undo);
        self.against = fast_ab(&shares, &undo);
        Ok(())
    }

    /// `log|H|₊` from the pivots.
    fn price(&mut self) -> Result<(), EstimationError> {
        let (p, rank) = (self.dim(), self.rank());
        let log_sum =
            |triangle: &Array2<f64>| triangle.diag().iter().map(|v| v.abs().ln()).sum::<f64>();
        self.logdet = if rank == p {
            2.0 * (log_sum(&self.factor) + self.size.iter().map(|v| v.ln()).sum::<f64>())
        } else if rank == 0 {
            self.turned = Some((Array2::zeros((p, 0)), Array2::zeros((0, 0))));
            0.0
        } else {
            let turned = self
                .coefficients_of_the_range()
                .qr()
                .map_err(EstimationError::LinearSystemSolveFailed)?;
            2.0 * log_sum(&self.turned.insert(turned).1)
        };
        Ok(())
    }

    /// How many directions the rows and the penalties see.
    pub(crate) fn rank(&self) -> usize {
        self.factor.nrows()
    }

    /// The penalties the fit applied where its reparameterization projects them.
    pub(crate) fn projected_penalties(&self) -> Option<Arc<Vec<CanonicalPenalty>>> {
        self.projected.clone()
    }

    /// `N`, with `H = N·Nᵀ`. Without rows of negative weight, row `j` holds column `j` of `B` in the
    /// basis `Q`.
    fn coefficients_of_the_range(&self) -> Array2<f64> {
        let mut coefficients = Array2::<f64>::zeros((self.dim(), self.rank()));
        for (pivot, &column) in self.factor.columns().into_iter().zip(&self.order) {
            coefficients.row_mut(column).assign(&(&pivot * self.size[column]));
        }
        coefficients
    }

    /// `W`. It is formed outside the cell: the products run on the pool, and a thread that waits
    /// there may take up work that asks for `W` itself.
    fn inverse(&self) -> &InverseRoot {
        if let Some(inverse) = self.inverse.get() {
            return inverse;
        }
        let factor = match &self.turned {
            Some((basis, triangle)) => fast_abt(basis, &inverse_of_upper(triangle)),
            None => {
                let mut factor = Array2::<f64>::zeros((self.dim(), self.dim()));
                let solved = inverse_of_upper(&self.factor);
                for (pivot, &column) in solved.rows().into_iter().zip(&self.order) {
                    factor.row_mut(column).assign(&(&pivot / self.size[column]));
                }
                factor
            }
        };
        self.inverse.get_or_init(|| InverseRoot::new(factor))
    }

    /// `W`, with `W·Wᵀ = H⁻¹` on what the rows and the penalties see.
    pub(crate) fn coefficients_of_the_basis(&self) -> &Array2<f64> {
        &self.inverse().factor
    }

    /// `√λ_k·R_k·W` of penalty `k`.
    pub(crate) fn penalized_rows(&self, index: usize) -> ArrayView2<'_, f64> {
        let rows = self.rows.penalties[index].as_ref().map_or(0..0, |(rows, _)| rows.clone());
        self.range.slice(s![rows, ..])
    }

    /// `R` and `C` with `XᵀWX = RᵀR − CᵀC`, each with its product with `W`.
    pub(crate) fn of_the_data(&self) -> [(ArrayView2<'_, f64>, ArrayView2<'_, f64>); 2] {
        let SignedRows { with, against } = &self.rows.signed;
        let seen = self.rows.of_design;
        [
            (with.slice(s![..seen, ..]), self.range.slice(s![..seen, ..])),
            (against.view(), self.against.view()),
        ]
    }

    /// The eigenpairs of `H`, for the readers of single directions, and `h`, the matrix they are
    /// asked to give back. Those left out have an eigenvalue of zero.
    ///
    /// They come from `W = U·S·Zᵀ`, so the softest directions are the exact ones, and those are what
    /// is divided by. The value and the penalties' rows stay those of this factorization, the rows as
    /// `B·U·S = B·W·Z`.
    pub(crate) fn spectral(&self, h: &Array2<f64>) -> Result<DenseSpectralOperator, String> {
        let (p, rank) = (self.dim(), self.rank());
        // With columns of zeros the left factor is complete.
        let mut square = Array2::<f64>::zeros((p, p));
        square.slice_mut(s![.., ..rank]).assign(&self.inverse().factor);
        let (vectors, singular, turned) = square
            .svd(true, true)
            .map_err(|error| format!("the singular values of the inverse root: {error}"))?;
        let (vectors, turned) =
            vectors.zip(turned).ok_or("the inverse root came back without its directions")?;
        let eigenvalues = singular
            .indexed_iter()
            .map(|(index, size)| if index < rank { (size * size).recip() } else { 0.0 })
            .collect();
        let modes = turned.slice(s![.., ..rank]);
        let operator = DenseSpectralOperator::from_eigenpairs(
            h,
            eigenvalues,
            vectors,
            PseudoLogdetMode::PositiveDefinite,
            Some(rank),
        )?;
        Ok(operator.with_root(HessianRoot {
            left: fast_abt(&self.range, &modes),
            against: fast_abt(&self.against, &modes),
            penalties: self.rows.penalties.clone(),
            logdet: self.logdet,
            logdet_error: self.logdet_error(),
        }))
    }

    /// To first order `Δ log|H| = 2·tr(W·(B·W)ᵀΔB) − 2·tr(W·(C·W)ᵀΔC)`. With the longest rows first
    /// and the columns pivoted, each row carries rounding of its own length (Cox and Higham, 1998),
    /// as [`CurvatureRows::lengths`] measures it.
    /// The triangles of the design carry besides that the rounding of the design's. Which directions
    /// they see is taken as found: along one that a penalty alone holds, `W` is as long as the
    /// penalty is weak, and no row of the design has a share in that.
    fn logdet_error(&self) -> f64 {
        let inverse = &self.inverse().factor;
        let sized = inverse * &self.size.view().insert_axis(Axis(1));
        let SignedRows { with, against } = &self.rows.signed;
        let seen = self.rows.of_design;
        let of_design = fast_abt(&sized, &self.range.slice(s![..seen, ..]));
        let of_penalties = fast_abt(inverse, &self.range.slice(s![seen.., ..]));
        let taken = fast_abt(&sized, &self.against);
        let RowRounding { by_column, by_row } = self.rows.lengths(&self.size);
        let charge = |lengths: ArrayView1<'_, f64>, reach: &Array2<f64>| {
            let charges = reach.columns().into_iter().zip(lengths);
            charges.map(|(column, own)| own * length(column)).sum::<f64>()
        };
        let spread = Array1::from_shape_fn(self.dim(), |column| {
            length(of_design.row(column)).hypot(length(taken.row(column))) / self.size[column]
        });
        2.0 * accumulation_growth((with.len() + against.len()).max(1))
            * (charge(by_column.slice(s![..seen]), &of_design)
                + charge(by_row.slice(s![seen..]), &of_penalties)
                + charge(row_lengths(&(against / &self.size)).view(), &taken))
            + rows_logdet_error(&self.rows.column_norms, self.rows.source_rows, &spread)
            + self.middle_error
    }

    /// What the caches that hold this fit are charged for it.
    pub(crate) fn resident_bytes(&self) -> usize {
        let inverse = self.dim() * self.rank();
        let rows = self.rows.signed.with.len() + self.rows.signed.against.len();
        let ranges = self.range.len() + self.against.len();
        let numbers = rows + ranges + self.factor.len() + self.unseen.len() + inverse;
        numbers * std::mem::size_of::<f64>()
    }
}

impl HessianFactorization for PenalizedRoot {
    fn logdet(&self) -> f64 {
        self.logdet
    }

    fn inverse_root(&self) -> Option<&InverseRoot> {
        Some(self.inverse())
    }

    fn solve(&self, rhs: &Array1<f64>) -> Array1<f64> {
        let root = &self.inverse().factor;
        root.dot(&root.t().dot(rhs))
    }

    fn solve_multi(&self, rhs: &Array2<f64>) -> Array2<f64> {
        let root = &self.inverse().factor;
        fast_ab(root, &fast_atb(root, rhs))
    }

    fn root_range(&self) -> Option<RootRange<'_>> {
        Some(RootRange {
            basis: &self.range,
            against: &self.against,
            penalties: &self.rows.penalties,
        })
    }

    fn left_out(&self) -> Option<&Array2<f64>> {
        (self.unseen.ncols() > 0).then_some(&self.unseen)
    }

    /// `None` for a least-squares fit: a quadratic has one mode, and that is at no fold.
    fn inverted_span(&self) -> Option<InvertedSpan> {
        match self.deviance_rounding {
            Some(_) => None,
            None => self.inverse().span(self.logdet_error()),
        }
    }

    fn assemble_h_dense_for_tangent_projection(&self) -> Result<Array2<f64>, String> {
        let coefficients = self.coefficients_of_the_range();
        Ok(fast_abt(&coefficients, &coefficients))
    }

    fn with_added(
        &self,
        scale: f64,
        added: &SignedRows,
    ) -> Result<Arc<dyn HessianFactorization>, String> {
        let mut rows = self.rows.clone();
        let below = |above: &Array2<f64>, added: &Array2<f64>| {
            concatenate![Axis(0), above.view(), (added * scale.sqrt()).view()]
        };
        rows.signed = SignedRows {
            with: below(&rows.signed.with, &added.with),
            against: below(&rows.signed.against, &added.against),
        };
        let root = Self::of_rows(rows, self.projected.clone()).map_err(|error| error.to_string())?;
        if root.rank() < root.dim() {
            return Err(format!("it has rank {} of {}", root.rank(), root.dim()));
        }
        Ok(Arc::new(root))
    }

    fn active_rank(&self) -> usize {
        self.rank()
    }

    fn dim(&self) -> usize {
        self.size.len()
    }

    fn deviance_rounding(&self) -> f64 {
        self.deviance_rounding.unwrap_or(0.0)
    }

    fn logdet_forward_error(&self) -> Option<f64> {
        Some(self.logdet_error()).filter(|error| error.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::super::reml_outer_engine::{
        BlockRootDrift, DriftDerivResult, EigenbasisDrift, factor_cross_traces, grade_inner_mode_fold,
    };
    use super::*;
    use ndarray::array;

    const DATA: [f64; 6] = [105.0, 15.5, 8.1, 3.3, 1.03, 5.0e-3];
    const PENALTIES: [&[f64]; 2] = [&[1.0, 0.7], &[0.3, 0.0, 0.44]];
    const STRENGTHS: [f64; 2] = [1.2e15, 2.5];

    /// An orthogonal matrix without a column along an axis.
    fn turn(p: usize) -> Array2<f64> {
        let mut turn = Array2::<f64>::eye(p);
        for i in 0..p {
            for j in i + 1..p {
                let (sin, cos) = (0.29 + 0.23 * i as f64 + 0.07 * j as f64).sin_cos();
                for mut row in turn.rows_mut() {
                    let (a, b) = (row[i], row[j]);
                    row[i] = cos * a - sin * b;
                    row[j] = sin * a + cos * b;
                }
            }
        }
        turn
    }

    /// Rows `√d_i·q_iᵀ`.
    fn waves(turn: &Array2<f64>, curvature: &[f64]) -> Array2<f64> {
        Array2::from_shape_fn((curvature.len(), turn.nrows()), |(i, column)| {
            curvature[i].sqrt() * turn[[column, i]]
        })
    }

    /// The rows and both penalties share the directions `turn`, so every number has a closed form.
    fn factored(turn: &Array2<f64>, data: &[f64]) -> (PenalizedRoot, PenalizedFit, Array1<f64>) {
        let p = turn.nrows();
        let response = Array1::from_shape_fn(data.len(), |i| 1.0 + 0.5 * i as f64);
        let design = DesignMatrix::from(waves(turn, data));
        let weights = Array1::ones(data.len());
        let rows = RowTriangle::new(&design, weights.view(), response.view()).expect("the rows");
        let canonical: Vec<CanonicalPenalty> = PENALTIES
            .iter()
            .map(|penalty| CanonicalPenalty::from_dense_root(waves(turn, penalty), p))
            .collect();
        let components =
            PenaltyComponents { canonical: &canonical, projected: None, lambdas: &STRENGTHS };
        let (root, fit) = PenalizedRoot::new(&rows, &components).expect("the factorization");
        (root, fit, response)
    }

    /// `Σ_i curvature_i·t_i·t_iᵀ` over the columns of `turn`.
    fn formed(turn: &Array2<f64>, curvature: &[f64]) -> Array2<f64> {
        let mut sum = Array2::<f64>::zeros(turn.dim());
        for (direction, &curvature) in turn.columns().into_iter().zip(curvature) {
            let direction = direction.insert_axis(Axis(1));
            sum.scaled_add(curvature, &direction.dot(&direction.t()));
        }
        sum
    }

    /// The curvature with the rows `√|data_i|·t_iᵀ` and the penalties, without a response.
    fn curved(turn: &Array2<f64>, data: &[f64]) -> Result<PenalizedRoot, EstimationError> {
        let p = turn.nrows();
        let sizes: Vec<f64> = data.iter().map(|own| own.abs()).collect();
        let signs = data.iter().map(|own| own.signum()).collect::<Array1<f64>>();
        let design = DesignMatrix::from(waves(turn, &sizes));
        let canonical: Vec<CanonicalPenalty> = PENALTIES
            .iter()
            .map(|penalty| CanonicalPenalty::from_dense_root(waves(turn, penalty), p))
            .collect();
        PenalizedRoot::of_curvature(
            &RowTriangle::of_curvature(&design, signs.view())?,
            &PenaltyComponents { canonical: &canonical, projected: None, lambdas: &STRENGTHS },
        )
    }

    fn share(penalty: usize, i: usize) -> f64 {
        STRENGTHS[penalty] * PENALTIES[penalty].get(i).copied().unwrap_or(0.0)
    }

    fn assert_close(what: &str, found: f64, exact: f64, relative: f64) {
        let gap = (found - exact).abs();
        assert!(gap <= relative * exact.abs(), "{what}: {found:.15e} against {exact:.15e}");
    }

    /// A strength of `1.2e15` beside a curvature of `5e-3`: the assembled matrix is rounded at 0.1.
    #[test]
    fn one_factor_gives_the_fit_and_the_criterion() {
        let turn = turn(DATA.len());
        let (root, fit, response) = factored(&turn, &DATA);
        let p = DATA.len();
        let held = |i: usize| share(0, i) + share(1, i);
        let total = |i: usize| DATA[i] + held(i);
        let sum = |term: &dyn Fn(usize) -> f64| (0..p).map(term).sum::<f64>();

        let square = |i: usize| response[i] * response[i];
        let rss = sum(&|i| square(i) * (held(i) / total(i)).powi(2));
        assert_close("deviance", fit.weighted_rss, rss, 1e-12);
        let penalty = sum(&|i| square(i) * DATA[i] * held(i) / total(i).powi(2));
        assert_close("penalty", fit.penalty, penalty, 1e-12);
        assert_close("edf", fit.edf, sum(&|i| DATA[i] / total(i)), 1e-12);
        for i in 0..p {
            let exact = DATA[i].sqrt() * response[i] / total(i);
            assert!((turn.column(i).dot(&fit.beta) - exact).abs() < 1e-10, "coefficient {i}");
        }

        let logdet = sum(&|i| total(i).ln());
        let error = root.logdet_forward_error().expect("a stated error");
        assert!(error < 1e-9, "{error:e}");
        assert!((root.logdet() - logdet).abs() <= error, "{} for {logdet}", root.logdet());

        for i in 0..p {
            let direction = turn.column(i).to_owned();
            let solved = root.solve(&direction);
            let gap = length((&solved - &(&direction / total(i))).view());
            assert!(gap < 1e-9, "direction {i}: {gap:e}");
        }
        for k in 0..2 {
            let range = root.penalty_range(k, STRENGTHS[k]).expect("the penalty's rows");
            assert_close("trace", range.trace(), sum(&|i| share(k, i) / total(i)), 1e-12);
            let curvature = sum(&|i| share(k, i) * (total(i) - share(k, i)) / total(i).powi(2));
            assert_close("curvature", range.curvature(), curvature, 1e-6);
            assert!(root.penalty_range(k, 2.0 * STRENGTHS[k]).is_none());
        }
        let rows = |k: usize| {
            root.penalty_range(k, STRENGTHS[k]).expect("the penalty's rows").rows().to_owned()
        };
        let cross = rows(0).dot(&rows(1).t()).iter().map(|v| v * v).sum::<f64>();
        assert_close("cross", cross, sum(&|i| share(0, i) * share(1, i) / total(i).powi(2)), 1e-6);
    }

    /// Neither the rows nor a penalty reach the last direction: it is left out of the coefficients,
    /// of the determinant and of the inverse alike.
    #[test]
    fn a_direction_that_nothing_reaches_is_left_out() {
        let turn = turn(DATA.len());
        let (root, fit, _) = factored(&turn, &DATA[..5]);
        let free = turn.column(5);
        assert_eq!((root.active_rank(), root.dim()), (5, 6));
        assert!(free.dot(&fit.beta).abs() < 1e-12);
        let total = |i: usize| DATA[i] + share(0, i) + share(1, i);
        let logdet: f64 = (0..5).map(|i| total(i).ln()).sum();
        assert!((root.logdet() - logdet).abs() < 1e-9, "{} for {logdet}", root.logdet());
        assert!(length(root.solve(&free.to_owned()).view()) < 1e-7);
        let left_out = root.left_out().expect("one direction");
        assert!((left_out.column(0).dot(&free).abs() - 1.0).abs() < 1e-7);

        let h = formed(&turn, &(0..5).map(total).collect::<Vec<_>>());
        let spectral = root.spectral(&h).expect("the eigenpairs");
        assert_eq!(spectral.active_rank(), 5);
        assert_eq!(spectral.logdet(), root.logdet());
    }

    /// Rows of negative weight in the directions that a penalty holds at `2.5·0.44` and at
    /// `1.2e15·0.7`, and one that a row of the same size and the other sign leaves at `0.4`. The
    /// formed sum is rounded at 0.1, which hides the last direction, `5e-3`.
    #[test]
    fn rows_of_negative_weight_are_taken_from_the_factor() {
        let turn = turn(6);
        let with = [105.0, 0.0, 0.0, 3.3, 1.03, 5.0e-3];
        let against = [0.0, 15.5, 0.6, 2.9, 0.0, 0.0];
        let rows = concatenate![Axis(0), waves(&turn, &with), waves(&turn, &against)];
        let weights = Array1::from_shape_fn(12, |row| if row < 6 { 1.0 } else { -1.0 });
        let rows = RowTriangle::of_curvature(&DesignMatrix::from(rows), weights.view())
            .expect("the rows");
        let canonical: Vec<CanonicalPenalty> = PENALTIES
            .iter()
            .map(|penalty| CanonicalPenalty::from_dense_root(waves(&turn, penalty), 6))
            .collect();
        let components =
            PenaltyComponents { canonical: &canonical, projected: None, lambdas: &STRENGTHS };
        let root = PenalizedRoot::of_curvature(&rows, &components).expect("a mode");

        let total = |i: usize| with[i] - against[i] + share(0, i) + share(1, i);
        let sum = |term: &dyn Fn(usize) -> f64| (0..6).map(term).sum::<f64>();
        let logdet = sum(&|i| total(i).ln());
        let error = root.logdet_forward_error().expect("a stated error");
        assert!(error < 1e-8, "{error:e}");
        assert!((root.logdet() - logdet).abs() <= error, "{} for {logdet}", root.logdet());
        for i in 0..6 {
            let direction = turn.column(i).to_owned();
            let solved = root.solve(&direction);
            let gap = length((&solved - &(&direction / total(i))).view());
            assert!(gap < 1e-9 / total(i).min(1.0), "direction {i}: {gap:e}");
        }

        let h = formed(&turn, &(0..6).map(total).collect::<Vec<_>>());
        let spectral = root.spectral(&h).expect("the eigenpairs");
        assert_eq!(spectral.logdet(), root.logdet());
        let drift = |k: usize| BlockRootDrift {
            root: canonical[k].root.view(),
            start: 0,
            end: 6,
            scale: STRENGTHS[k],
        };
        for k in 0..2 {
            let trace = sum(&|i| share(k, i) / total(i));
            let curvature = sum(&|i| share(k, i) * (total(i) - share(k, i)) / total(i).powi(2));
            for (what, range) in [
                ("factor", root.penalty_range(k, STRENGTHS[k])),
                ("eigenpairs", spectral.penalty_range(k, STRENGTHS[k])),
            ] {
                let range = range.expect("the penalty's rows");
                assert_close(what, range.trace(), trace, 1e-9);
                let gap = (range.curvature() - curvature).abs();
                assert!(gap <= 1e-9, "{what}: {:e} against {curvature:e}", range.curvature());
            }
            let fused = spectral.fused_logdet_hessian_diagonal_block(k, &drift(k));
            assert!((fused - curvature).abs() <= 1e-9, "{fused:e} against {curvature:e}");
        }
        let crosses = [0, 1].map(|k| EigenbasisDrift::Root { penalty: Some(k), root: drift(k) });
        let cross = spectral.trace_logdet_hessian_crosses(crosses.into())[[0, 1]];
        assert_close("cross", cross, -sum(&|i| share(0, i) * share(1, i) / total(i).powi(2)), 1e-6);
    }

    /// A curvature that is negative along one direction, whether other rows see it or none do.
    #[test]
    fn a_curvature_that_is_not_positive_is_refused() {
        let turn = turn(DATA.len());
        for (third, sixth) in [(-1.2, 5.0e-3), (8.1, -1.0e-4)] {
            match curved(&turn, &[105.0, 15.5, third, 3.3, 1.03, sixth]) {
                Ok(root) => panic!("priced at {}", root.logdet()),
                Err(EstimationError::HessianNotPositiveDefinite { .. }) => {}
                Err(error) => panic!("{third} and {sixth} end the search: {error}"),
            }
        }
    }

    /// The constraint term adds rows of either sign after the fit. The factorization with them is
    /// that of all rows at once.
    #[test]
    fn rows_can_be_added_later() {
        let turn = turn(DATA.len());
        let root = curved(&turn, &DATA).expect("a mode");
        let added = [0.0, 0.0, -0.4, 7.0, 0.0, 2.0e-3];
        let rows = SignedRows::of(&Array1::from_vec(added.to_vec()), &turn.t().to_owned());
        assert_eq!((rows.with.nrows(), rows.against.nrows()), (2, 1));
        let scale = 0.5;
        let total = |i: usize| DATA[i] + share(0, i) + share(1, i) + scale * added[i];
        let sum = root.with_added(scale, &rows).expect("still positive definite");
        let logdet: f64 = (0..DATA.len()).map(|i| total(i).ln()).sum();
        let error = sum.logdet_forward_error().expect("a stated error");
        assert!(error < 1e-8, "{error:e}");
        assert!((sum.logdet() - logdet).abs() <= error, "{} for {logdet}", sum.logdet());
        let unmoved = root.assemble_h_dense_for_tangent_projection().expect("the matrix");
        let exact = formed(&turn, &(0..6).map(|i| total(i) - scale * added[i]).collect::<Vec<_>>());
        let gap = (&unmoved - &exact).mapv(f64::abs).sum();
        assert!(gap <= 1e-13 * exact.mapv(f64::abs).sum(), "{gap:e}");
        let fourth = turn.column(3).to_owned().insert_axis(Axis(0));
        let too_much = SignedRows::of(&Array1::from_elem(1, -3.4), &fourth);
        assert!(root.with_added(1.0, &too_much).is_err());
    }

    /// A strength of `1.2e15` puts the rounding of the formed sum above one, and a direction that no
    /// penalty reaches has the curvature 5e-5. It is a mode and no fold.
    #[test]
    fn a_direction_below_the_rounding_of_the_sum_is_no_fold() {
        let turn = turn(DATA.len());
        let data = [105.0, 15.5, 8.1, 3.3, 1.03, 5.0e-5];
        let root = curved(&turn, &data).expect("a mode");
        let total = |i: usize| data[i] + share(0, i) + share(1, i);
        let h = formed(&turn, &(0..6).map(total).collect::<Vec<_>>());
        let spectral = root.spectral(&h).expect("the eigenpairs");
        for (what, span) in
            [("factor", root.inverted_span()), ("eigenpairs", spectral.inverted_span())]
        {
            let grade = grade_inner_mode_fold(&span.expect("the span"), 1.0, None)
                .expect("a span that is not empty");
            assert!(grade.is_valid(), "{what}: {grade}");
            assert_close(what, grade.sigma, 5.0e-5, 1e-6);
        }
        let (fitted, ..) = factored(&turn, &data);
        assert!(fitted.inverted_span().is_none(), "a least-squares fit has one mode");
    }

    /// Several responses at once have the least squares that each has in a fit of its own. Their rounding
    /// is within a factor of two of the sum, also where a direction is left out.
    #[test]
    fn responses_share_a_factor() {
        let turn = turn(DATA.len());
        let p = DATA.len();
        let canonical: Vec<CanonicalPenalty> = PENALTIES
            .iter()
            .map(|penalty| CanonicalPenalty::from_dense_root(waves(&turn, penalty), p))
            .collect();
        let components =
            PenaltyComponents { canonical: &canonical, projected: None, lambdas: &STRENGTHS };
        let (unreachable, source_rows) = (0.75, 40);
        for seen in [p, p - 1] {
            let rows = || RowTriangle::of_triangle(waves(&turn, &DATA[..seen]), source_rows);
            let responses =
                Array2::from_shape_fn((seen, 3), |(i, c)| (1.0 + i as f64 + 2.3 * c as f64).sin());
            let root = PenalizedRoot::of_curvature(&rows(), &components).expect("the factorization");
            assert_eq!(root.active_rank(), seen);
            let (mut least, mut rounding) = (0.0, 0.0);
            for (column, response) in responses.columns().into_iter().enumerate() {
                let mut rows = rows();
                rows.response = response.to_owned();
                rows.unreachable = unreachable;
                let (alone, fit) = PenalizedRoot::new(&rows, &components).expect("a fit");
                let own = fit.weighted_rss + fit.penalty;
                let one = responses.slice(s![.., column..column + 1]);
                let (found, stated) = root.least_squares(one, unreachable);
                assert_close("one response", found, own, 1e-12);
                assert_close("its rounding", stated, alone.deviance_rounding(), 1e-6);
                least += own;
                rounding += alone.deviance_rounding();
            }
            let (found, stated) = root.least_squares(responses.view(), 3.0 * unreachable);
            assert_close("all responses", found, least, 1e-12);
            // By Cauchy and Schwarz the rounding of all is at least `1/√2` of the sum.
            assert!(stated >= 0.7 * rounding, "{stated:e} for {rounding:e}");
            assert!(stated <= 2.0 * rounding, "{stated:e} for {rounding:e}");
        }
    }

    /// A constant beside a column that is `2^26` larger than it varies: the deviance is that of a line
    /// through the centred column, which carries no such rounding.
    #[test]
    fn the_rounding_of_a_deviance_is_stated() {
        let n = 200;
        let x = |i: usize| i as f64 - 0.5 * (n - 1) as f64;
        let response = Array1::from_shape_fn(n, |i| 0.1 * i as f64 + 10.0 * (2.3 * i as f64).cos());
        let design =
            Array2::from_shape_fn((n, 2), |(i, j)| if j == 0 { 1.0 } else { 2f64.powi(26) + i as f64 });
        let rows =
            RowTriangle::new(&DesignMatrix::from(design), Array1::ones(n).view(), response.view())
                .expect("the rows");
        let components = PenaltyComponents { canonical: &[], projected: None, lambdas: &[] };
        let (root, fit) = PenalizedRoot::new(&rows, &components).expect("the factorization");
        let slope = (0..n).map(|i| x(i) * response[i]).sum::<f64>()
            / (0..n).map(|i| x(i) * x(i)).sum::<f64>();
        let mean = response.sum() / n as f64;
        let exact = (0..n).map(|i| (response[i] - mean - slope * x(i)).powi(2)).sum::<f64>();
        let stated = root.deviance_rounding();
        assert!((fit.weighted_rss - exact).abs() <= stated, "{} for {exact}", fit.weighted_rss);
        assert!(stated < 1e-9 * exact, "{stated:e} of {exact}");
    }

    /// Rows of either sign see five directions, and a penalty alone holds the sixth, far below the
    /// rounding of those rows. That rounding takes nothing from it.
    #[test]
    fn rows_of_negative_weight_leave_a_weak_penalty_its_direction() {
        let turn = turn(DATA.len());
        let (with, against) = ([105.0, 15.5, 8.1, 3.3, 1.03], [0.0, 2.5, 0.6, 0.0, 0.4]);
        let rows = concatenate![Axis(0), waves(&turn, &with), waves(&turn, &against)];
        let weights = Array1::from_shape_fn(10, |row| if row < 5 { 1.0 } else { -1.0 });
        let rows = RowTriangle::of_curvature(&DesignMatrix::from(rows), weights.view())
            .expect("the rows");
        let sixth = turn.column(5).to_owned().insert_axis(Axis(0));
        let alone = [CanonicalPenalty::from_dense_root(sixth, DATA.len())];
        let seen: f64 = with.iter().zip(&against).map(|(with, against)| (with - against).ln()).sum();
        for strength in [1e-6_f64, 1e-34, 1e-60, 1e-200] {
            let components =
                PenaltyComponents { canonical: &alone, projected: None, lambdas: &[strength] };
            let root = PenalizedRoot::of_curvature(&rows, &components)
                .unwrap_or_else(|error| panic!("at {strength:e}: {error}"));
            assert_eq!(root.rank(), DATA.len(), "at {strength:e}");
            let gap = root.logdet() - (seen + strength.ln());
            assert!(gap.abs() < 1e-9, "at {strength:e}: off by {gap:e}");
            let error = root.logdet_error();
            assert!(error < 1e-8, "at {strength:e}: states {error:e}");
        }
    }

    /// A third penalty counts at any strength where nothing else sees its direction, also far below the
    /// rounding of the rows. Where the rows see it, it only adds to them.
    #[test]
    fn a_penalty_counts_at_any_strength() {
        let turn = turn(DATA.len());
        let ones = Array1::ones(5);
        for (weakest, direction, strength, rank) in [
            (DATA[4], 5, 1e-6, 6),
            (DATA[4], 5, 1e-34, 6),
            (DATA[4], 5, 1e-60, 6),
            (DATA[4], 4, 1e-34, 5),
            (1e-10, 4, 1e-10, 5),
            (1e-10, 4, 1e-20, 5),
            (1e-10, 5, 1e-30, 6),
        ] {
            let design = [&DATA[..4], &[weakest]].concat();
            let design = DesignMatrix::from(waves(&turn, &design));
            let rows = RowTriangle::new(&design, ones.view(), ones.view()).expect("the rows");
            let alone = turn.column(direction).to_owned().insert_axis(Axis(0));
            let canonical: Vec<CanonicalPenalty> = PENALTIES
                .iter()
                .map(|penalty| waves(&turn, penalty))
                .chain([alone])
                .map(|root| CanonicalPenalty::from_dense_root(root, DATA.len()))
                .collect();
            let lambdas = [STRENGTHS[0], STRENGTHS[1], strength];
            let components =
                PenaltyComponents { canonical: &canonical, projected: None, lambdas: &lambdas };
            let (root, _) = PenalizedRoot::new(&rows, &components).expect("the factorization");
            let case =
                format!("direction {direction} at {strength:e}, the rows' weakest {weakest:e}");
            assert_eq!(root.rank(), rank, "{case}, pivots {}", root.factor.diag());
            let total = |i: usize| {
                let of_rows = [&DATA[..4], &[weakest, 0.0]].concat()[i];
                let alone = if i == direction { strength } else { 0.0 };
                of_rows + share(0, i) + share(1, i) + alone
            };
            let logdet: f64 = (0..rank).map(|i| total(i).ln()).sum();
            let error = root.logdet_forward_error().expect("a stated error");
            assert!(error < 1e-3, "{case}: {error:e}");
            assert!((root.logdet() - logdet).abs() <= error, "{case}: {} for {logdet}", root.logdet());
            let held = root.penalty_range(2, strength).expect("the penalty's row").trace();
            assert_close(&case, held, strength / total(direction), 1e-6);
        }
    }

    /// Behind an outlier at `1e6` the splines of the last piece are up to `1e-18` long in the data. Their
    /// penalty then has entries of any size in the columns' units, and still all of its directions. The
    /// row of the outlier alone sees the last column.
    #[test]
    fn a_penalty_keeps_its_directions_beside_columns_that_the_data_hardly_touch() {
        let n = 40;
        for far in [1e2_f64, 1e4, 1e6, 1e9] {
            // Powers of the distance, as those splines have them, beside a constant and a line.
            let design = Array2::from_shape_fn((n + 1, 6), |(i, j)| {
                if i == n {
                    return [1.0, 0.5, 0.0, 0.0, 0.0, 1.0][j];
                }
                let x = (i as f64 + 0.5) / n as f64;
                if j < 2 { [1.0, x - 0.5][j] } else { (x / far).powi(j as i32 - 1) }
            });
            let mut turned = Array2::<f64>::zeros((4, 6));
            turned.slice_mut(s![.., 2..]).assign(&turn(4));
            let canonical = [CanonicalPenalty::from_dense_root(turned.clone(), 6)];
            let ones = Array1::ones(n + 1);
            let response = Array1::from_shape_fn(n + 1, |i| (0.9 * i as f64).sin());
            let rows = RowTriangle::new(
                &DesignMatrix::from(design.clone()),
                ones.view(),
                response.view(),
            )
            .expect("the rows");
            for strength in [1e-9_f64, 1.0, 60.0, 1e9] {
                let components =
                    PenaltyComponents { canonical: &canonical, projected: None, lambdas: &[strength] };
                let (root, fit) = PenalizedRoot::new(&rows, &components).expect("the factorization");
                assert_eq!(root.rank(), 6, "{far:e}, {strength:e}");
                let held = length(turned.dot(&fit.beta).view()).powi(2) * strength;
                assert!(
                    (held - fit.penalty).abs() <= 1e-6 * response.dot(&response),
                    "{far:e}, {strength:e}: {held:e} beside {:e}",
                    fit.penalty
                );
                // The penalty is the last four squares, so Cholesky of the sum sees it at every size.
                let mut sum = design.t().dot(&design);
                sum.diag_mut().slice_mut(s![2..]).mapv_inplace(|own| own + strength);
                let triangle = sum.cholesky(faer::Side::Lower).expect("positive").lower_triangular();
                let exact = 2.0 * triangle.diag().mapv(f64::ln).sum();
                let error = root.logdet_forward_error().expect("a stated error");
                assert!(error < 1e-7, "{far:e}, {strength:e}: states {error:e}");
                let gap = root.logdet() - exact;
                assert!(gap.abs() < 1e-8, "{far:e}, {strength:e}: off by {gap:e}");
                assert!(root.deviance_rounding() < 1e-9, "{:e}", root.deviance_rounding());
            }
        }
    }

    /// Rows of length `1e8` see one direction and a penalty of size one alone the other, so `log|H|` is a
    /// constant and `ln λ`. On the way down the penalty goes through the rounding of the rows.
    #[test]
    fn the_criterion_follows_a_strength_that_nothing_else_sees() {
        let (sin, cos) = 0.7_f64.sin_cos();
        let design = Array2::from_shape_fn((5, 2), |(i, j)| {
            1e8 * (0.3 * i as f64).cos() * [cos, sin][j]
        });
        let whole: f64 = (0..5).map(|i| (1e8 * (0.3 * i as f64).cos()).powi(2)).sum();
        let ones = Array1::ones(5);
        let rows = RowTriangle::new(&DesignMatrix::from(design), ones.view(), ones.view())
            .expect("the rows");
        let canonical = [CanonicalPenalty::from_dense_root(array![[-sin, cos]], 2)];
        for log_strength in -80..=0 {
            let lambdas = [f64::from(log_strength).exp()];
            let components =
                PenaltyComponents { canonical: &canonical, projected: None, lambdas: &lambdas };
            let (root, _) = PenalizedRoot::new(&rows, &components).expect("the factorization");
            let gap = root.logdet() - whole.ln() - f64::from(log_strength);
            assert!(gap.abs() < 1e-7, "{gap:e} at ln λ = {log_strength}");
            let slope = root.penalty_range(0, lambdas[0]).expect("the penalty's row").trace();
            assert!((slope - 1.0).abs() < 1e-7, "{slope} at ln λ = {log_strength}");
        }
    }

    /// `H = v·vᵀ` with `v = (cos t, sin t)` turns and keeps its determinant. Its own curvature gives
    /// −2 for the second derivative of `log|H|₊`, and what moves into the direction left out gives 2.
    #[test]
    fn a_turning_direction_keeps_its_determinant() {
        let design = DesignMatrix::from(array![[1.0, 0.0]]);
        let one = Array1::ones(1);
        let rows = RowTriangle::new(&design, one.view(), one.view()).expect("the row");
        let components = PenaltyComponents { canonical: &[], projected: None, lambdas: &[] };
        let (root, _) = PenalizedRoot::new(&rows, &components).expect("the factorization");
        let turning = DriftDerivResult::Dense(array![[0.0, 1.0], [1.0, 0.0]]);
        let own = root.trace_logdet_gradient(&array![[-2.0, 0.0], [0.0, 2.0]]);
        let through = root.trace_factor().expect("an inverse root");
        let cross = factor_cross_traces(&root, through, &[(None, Some(&turning))], &[(0, 0)]);
        assert!((own + 2.0).abs() < 1e-14, "{own}");
        assert!((cross[0] - 2.0).abs() < 1e-14, "{}", cross[0]);
    }
}
