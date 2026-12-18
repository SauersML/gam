//! One orthogonal factorization of a penalized least-squares problem, for the fit and for the
//! criterion.
//!
//! The coefficients minimize `‖B·β − b‖` with `B = [R; √λ₁·R₁; …; √λ_K·R_K]`, where `R` is the
//! triangle of the weighted rows and `R_k` the root of penalty `k`. The criterion prices `log|H|`
//! of `H = BᵀB`. With orthonormal columns in `Q`, `B = Q·Nᵀ` gives both:
//!
//! - the coefficients, the deviance and the penalty from `Qᵀb`, without the rounding of `β`,
//! - `log|H|₊` from the pivots, and `H₊⁻¹ = W·Wᵀ` with `B·W = Q`,
//! - `λ_k·tr(H₊⁻¹S_k) = ‖Q_k‖²` from penalty `k`'s rows of `Q`, and the second derivatives from the
//!   products of those rows. Through `W` they would carry its error times `√λ_k`.

use super::laml_logdet::{rows_logdet_error, weighted_row_root};
use super::reml_outer_engine::{
    DenseSpectralOperator, HessianFactorization, InverseRoot, PseudoLogdetMode, RootRange,
};
use crate::estimate::EstimationError;
use gam_linalg::faer_ndarray::{
    FaerQr, FaerSvd, fast_ab, fast_abt, fast_atb, inverse_of_upper, shortest_least_squares,
};
use gam_linalg::matrix::DesignMatrix;
use gam_terms::construction::CanonicalPenalty;
use ndarray::{Array1, Array2, ArrayView1, Axis, s};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

fn length(line: ArrayView1<'_, f64>) -> f64 {
    line.dot(&line).sqrt()
}

/// `√W·[X z] = Q·[R q; 0 ρ]` with orthonormal columns in `Q`: all that a penalized Gaussian fit
/// needs of the rows, at their own rounding and not at that of `XᵀWX`.
#[derive(Debug)]
pub(crate) struct RowTriangle {
    /// `R`.
    root: Array2<f64>,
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
        let (factor, _) = weighted_row_root(
            design,
            weights,
            Some(response),
            gam_runtime::resource::MemoryGovernor::global(),
        )
        .map_err(EstimationError::InvalidInput)?;
        let p = design.ncols();
        let kept = factor.nrows().min(p);
        Ok(Self {
            root: factor.slice(s![..kept, ..p]).to_owned(),
            response: factor.slice(s![..kept, p]).to_owned(),
            unreachable: factor.slice(s![kept.., p]).iter().map(|v| v * v).sum(),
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

/// `B = Q·Nᵀ`, the penalized root and its factors.
pub(crate) struct PenalizedRoot {
    /// `Q`, a row for each row of `B` and a column for each unit of its rank.
    range: Array2<f64>,
    /// The pivoted triangle of `B` with its columns divided by `size`, upper trapezoidal.
    factor: Array2<f64>,
    order: Vec<usize>,
    size: Array1<f64>,
    /// An orthonormal basis of the coefficients that neither the rows nor a penalty see.
    unseen: Array2<f64>,
    /// `N = V·L` with orthonormal `V` and upper triangular `L`, where `B` has not full rank.
    turned: Option<(Array2<f64>, Array2<f64>)>,
    logdet: f64,
    /// The length of each row of `B`, its columns divided by `size`.
    row_lengths: Array1<f64>,
    /// The length of each column of `R`, which is that of the weighted design.
    column_norms: Array1<f64>,
    deviance_rounding: f64,
    source_rows: usize,
    /// Each penalty's rows of `B` and its strength.
    penalties: Vec<Option<(Range<usize>, f64)>>,
    projected: Option<Arc<Vec<CanonicalPenalty>>>,
    /// The first penalty that acts on a direction left out.
    lost_penalty: Option<usize>,
    inverse: OnceLock<InverseRoot>,
}

impl PenalizedRoot {
    pub(crate) fn new(
        rows: &RowTriangle,
        components: &PenaltyComponents<'_>,
    ) -> Result<(Self, PenalizedFit), EstimationError> {
        let (seen, p) = rows.root.dim();
        let applied = components.projected.as_deref().map_or(components.canonical, Vec::as_slice);
        let mut end = seen;
        let penalties: Vec<_> = applied
            .iter()
            .zip(components.lambdas)
            .map(|(penalty, &lambda)| {
                let start = end;
                end += penalty.root.nrows();
                Some((start..end, lambda))
            })
            .collect();
        let mut stacked = Array2::<f64>::zeros((end, p));
        stacked.slice_mut(s![..seen, ..]).assign(&rows.root);
        for (penalty, (own, lambda)) in applied.iter().zip(penalties.iter().flatten()) {
            stacked
                .slice_mut(s![own.clone(), penalty.col_range.clone()])
                .assign(&(&penalty.root * lambda.sqrt()));
        }
        let mut target = Array1::<f64>::zeros(end);
        target.slice_mut(s![..seen]).assign(&rows.response);
        // A column is measured by what it has in the rows, so that what is left of one the rows
        // don't see is no direction of its own. A column that no row touches is measured by its
        // penalties.
        let column_norms = rows.root.map_axis(Axis(0), length);
        let size = Array1::from_shape_fn(p, |column| {
            [column_norms[column], length(stacked.column(column)), 1.0]
                .into_iter()
                .find(|&own| own > 0.0)
                .unwrap_or(1.0)
        });
        let row_lengths = (&stacked / &size).map_axis(Axis(1), length);
        // `R` was rounded at the lengths of the design's columns, which are one in these units. Its
        // short rows carry that too, and it is no direction that the rows see.
        let mut rounded_at = row_lengths.clone();
        rounded_at.slice_mut(s![..seen]).mapv_inplace(|own| own.max(1.0));
        let fit = shortest_least_squares(&stacked, &target, &size, &rounded_at)
            .map_err(EstimationError::LinearSystemSolveFailed)?;

        let fitted = fit.range.dot(&fit.range.t().dot(&target));
        let (of_rows, of_penalty) = fitted.view().split_at(Axis(0), seen);
        let miss = &of_rows - &rows.response;
        let solved = PenalizedFit {
            weighted_rss: rows.unreachable + miss.dot(&miss),
            penalty: of_penalty.dot(&of_penalty),
            data_score: rows.root.t().dot(&miss),
            response_score: rows.root.t().dot(&rows.response),
            penalty_score: stacked.slice(s![seen.., ..]).t().dot(&of_penalty),
            edf: fit.range.slice(s![..seen, ..]).iter().map(|v| v * v).sum(),
            beta: fit.solution,
        };
        // Rounding `ΔB` moves the least sum of squares by `2·(Bβ − b)ᵀΔB·β` to first order. Each of
        // the `p` reflections rounds an entry of the design once, by either sign, and the row's
        // residual is taken to have nothing to do with it. The rows of `B` are rounded at their own
        // lengths. A bound that adds up the largest rounding of every step is a thousand times larger
        // and would hide what the search still has to gain.
        let of_design = (p as f64 / rows.source_rows.max(1) as f64 * solved.weighted_rss).sqrt();
        let left = &fitted - &target;
        let deviance_rounding = 2.0
            * gam_math::roundoff::UNIT_ROUNDOFF
            * length((&solved.beta * &size).view())
            * of_design.hypot(length((&left * &row_lengths).view()));
        let growth = gam_math::roundoff::accumulation_growth(end.max(1) * p);
        // Row `s` of `B` is rounded by `γ·l_s`, with `l_s` in `rounded_at`. The directions left out
        // are off by `B⁺` times that, so a row `r` that acts on none of them still reaches
        // `γ·Σ_s |Q_r·Q_s|·l_s` along them.
        let lost_penalty = penalties.iter().flatten().position(|(own, _)| {
            own.clone().any(|row| {
                let reach = fit.reach[row] - growth * row_lengths[row];
                reach > 0.0 && {
                    let shared = fit.range.dot(&fit.range.row(row)).mapv(f64::abs);
                    reach > growth * shared.dot(&rounded_at)
                }
            })
        });
        let mut root = Self {
            range: fit.range,
            factor: fit.factor,
            order: fit.order,
            size,
            unseen: fit.unseen,
            turned: None,
            logdet: 0.0,
            row_lengths,
            column_norms,
            deviance_rounding,
            source_rows: rows.source_rows,
            penalties,
            projected: components.projected.clone(),
            lost_penalty,
            inverse: OnceLock::new(),
        };
        let rank = root.rank();
        let log_sum =
            |triangle: &Array2<f64>| triangle.diag().iter().map(|v| v.abs().ln()).sum::<f64>();
        root.logdet = if rank == p {
            2.0 * (log_sum(&root.factor) + root.size.iter().map(|v| v.ln()).sum::<f64>())
        } else if rank == 0 {
            root.turned = Some((Array2::zeros((p, 0)), Array2::zeros((0, 0))));
            0.0
        } else {
            let turned = root
                .coefficients_of_the_range()
                .qr()
                .map_err(EstimationError::LinearSystemSolveFailed)?;
            2.0 * log_sum(&root.turned.insert(turned).1)
        };
        Ok((root, solved))
    }

    /// How many directions the rows and the penalties see.
    pub(crate) fn rank(&self) -> usize {
        self.factor.nrows()
    }

    /// The first penalty that acts on a direction left out. `log|S|₊` counts that direction and
    /// `log|H|₊` doesn't, so no criterion can be read off this factorization.
    pub(crate) fn lost_penalty(&self) -> Option<usize> {
        self.lost_penalty
    }

    /// The penalties the fit applied where its reparameterization projects them.
    pub(crate) fn projected_penalties(&self) -> Option<Arc<Vec<CanonicalPenalty>>> {
        self.projected.clone()
    }

    /// `N`, whose row `j` holds column `j` of `B` in the basis `Q`.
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

    /// The eigenpairs of `h = BᵀB`, for the readers of single directions. Those left out have an
    /// eigenvalue of zero.
    pub(crate) fn spectral(&self, h: &Array2<f64>) -> Result<DenseSpectralOperator, String> {
        let (p, rank) = (self.dim(), self.rank());
        // With columns of zeros the left factor is complete.
        let mut square = Array2::<f64>::zeros((p, p));
        square.slice_mut(s![.., ..rank]).assign(&self.coefficients_of_the_range());
        let (vectors, singular, _) = square
            .svd(true, false)
            .map_err(|error| format!("the singular values of the penalized root: {error}"))?;
        let vectors = vectors.ok_or("the penalized root came back without its directions")?;
        let eigenvalues = singular
            .indexed_iter()
            .map(|(index, sigma)| if index < rank { sigma * sigma } else { 0.0 })
            .collect();
        DenseSpectralOperator::from_eigenpairs(
            h,
            eigenvalues,
            vectors,
            PseudoLogdetMode::PositiveDefinite,
            Some(rank),
        )
    }

    /// What the caches that hold this fit are charged for it.
    pub(crate) fn resident_bytes(&self) -> usize {
        let inverse = self.dim() * self.rank();
        let numbers = self.range.len() + self.factor.len() + self.unseen.len() + inverse;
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

    fn trace_hinv_product(&self, a: &Array2<f64>) -> f64 {
        self.inverse().trace(a)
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
        Some((&self.range, self.penalties.as_slice()))
    }

    fn left_out(&self) -> Option<&Array2<f64>> {
        (self.unseen.ncols() > 0).then_some(&self.unseen)
    }

    fn active_rank(&self) -> usize {
        self.rank()
    }

    fn dim(&self) -> usize {
        self.size.len()
    }

    fn deviance_rounding(&self) -> f64 {
        self.deviance_rounding
    }

    /// To first order `Δ log|H| = 2·tr(B⁺ΔB)` with `B⁺ = W·Qᵀ`. With the longest rows first and
    /// the columns pivoted, each row of `B` carries rounding of its own length (Cox and Higham,
    /// 1998). The rows of `R` carry besides that the rounding of the design's.
    fn logdet_forward_error(&self) -> Option<f64> {
        let root = &self.inverse().factor;
        let reach = fast_abt(&(root * &self.size.view().insert_axis(Axis(1))), &self.range);
        let charge: f64 = reach
            .columns()
            .into_iter()
            .zip(&self.row_lengths)
            .map(|(column, own)| own * length(column))
            .sum();
        let growth =
            gam_math::roundoff::accumulation_growth(self.range.nrows().max(1) * self.dim());
        let spread = root.map_axis(Axis(1), length);
        let bound = 2.0 * growth * charge
            + rows_logdet_error(&self.column_norms, self.source_rows, &spread);
        bound.is_finite().then_some(bound)
    }
}

#[cfg(test)]
mod tests {
    use super::super::reml_outer_engine::{DriftDerivResult, factor_cross_traces};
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
        assert_eq!(root.lost_penalty(), None);
        let left_out = root.left_out().expect("one direction");
        assert!((left_out.column(0).dot(&free).abs() - 1.0).abs() < 1e-7);

        let mut h = Array2::<f64>::zeros((6, 6));
        for i in 0..5 {
            let direction = turn.column(i).to_owned().insert_axis(Axis(1));
            h.scaled_add(total(i), &direction.dot(&direction.t()));
        }
        let spectral = root.spectral(&h).expect("the eigenpairs");
        assert_eq!(spectral.active_rank(), 5);
        assert!((spectral.logdet() - root.logdet()).abs() < 1e-6);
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

    /// At a strength far below the rounding of the rows, a third penalty is lost where nothing else
    /// sees its direction, and only there. In the last case it shares a direction the rows hardly
    /// see, along which the one left out is known to `1e-10` only.
    #[test]
    fn a_penalty_too_weak_to_be_kept_is_named() {
        let turn = turn(DATA.len());
        let ones = Array1::ones(5);
        for (weakest, direction, strength, rank, lost) in [
            (DATA[4], 5, 1e-6, 6, None),
            (DATA[4], 5, 1e-34, 5, Some(2)),
            (DATA[4], 4, 1e-34, 5, None),
            (1e-10, 4, 1e-10, 5, None),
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
            assert_eq!(
                (root.rank(), root.lost_penalty()),
                (rank, lost),
                "direction {direction} at {strength:e}, the rows' weakest {weakest:e}, pivots {}",
                root.factor.diag()
            );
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
        let own = root.trace_hinv_product(&array![[-2.0, 0.0], [0.0, 2.0]]);
        let through = root.trace_factor().expect("an inverse root");
        let cross = factor_cross_traces(&root, through, &[(None, Some(&turning))], &[(0, 0)]);
        assert!((own + 2.0).abs() < 1e-14, "{own}");
        assert!((cross[0] - 2.0).abs() < 1e-14, "{}", cross[0]);
    }
}
